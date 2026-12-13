"""Reflected-core extension of the two-step validation campaign (continuous-energy OpenMC).

The colorset campaign (run_core_campaign.py) uses reflective outer boundaries, where the two-step method error is
small. Real cores end at a reflector, where the lattice-environment error (reflective single-assembly spectrum
versus the softened spectrum next to water) and the diffusion error at the fuel/reflector interface are largest.
Each configuration here is an n x n fuel core (same 7x7 assemblies, same state variables as the campaign)
surrounded by R assembly pitches of borated water, with VACUUM outer boundaries in x-y (2-D, reflective in z).

Per configuration, with continuous-energy OpenMC:
  * direct Monte Carlo k_eff and assembly fission-power map of the reflected core (the reference);
  * reference two-group constants of every fuel type from the infinite single-assembly lattice (as in the campaign);
  * classical REFLECTOR constants from a 1-D supercell: one fuel assembly (reflective at the inner face) followed
    by R reflector nodes and vacuum, homogenised node by node (ring 1 = next to the fuel, ring 2 = outer);
    the fuel type used is the most frequent type on the core periphery;
  * constants of every node of the core (fuel AND reflector) homogenised inside the core calculation itself
    (mesh-domain MGXS), which isolates the spatial-diffusion error from the environment error.

The ML surrogate is used only for the fuel constants; reflector constants are shared by the reference and the
ML pipelines, so the ML-added term keeps its meaning. Analysis: analyze_reflected_cores.py.

Resumable: data/processed/reflected_cores/rcfg_XXX.json, skipped when present.
Usage:  python 03_core_closure/run_reflected_cores.py [--shard i/N] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs as mgxs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import DEFAULT_CROSS_SECTIONS, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import THERMAL_CUTOFF_EV, E_MAX_EV, build_assembly_model, build_pin_universe
from run_core_campaign import (GLOBAL_RANGES, LATTICE_MC, LATTICE_N, draw_types, gt_positions, make_layout,
                               run_reference_type, type_state)

OUT_DIR = PROCESSED_DATA_DIR / "reflected_cores"
R = 2                                   # reflector width in assembly pitches
REFL_PLAN = [                           # (core_n, n_types, pattern, count)
    (3, 2, "checkerboard", 1),
    (3, 3, "center_high", 1),
    (3, 3, "edge_high", 1),
    (3, 3, "random", 1),
    (4, 3, "random", 1),
    (4, 2, "checkerboard", 1),
    (5, 3, "center_high", 1),
    (5, 3, "random", 1),
    (5, 2, "checkerboard", 1),
]
CORE_MC = {3: (40000, 130, 30), 4: (60000, 130, 30), 5: (100000, 130, 30)}
SUPERCELL_MC = (30000, 80, 20)
GROUPS = [0.0, THERMAL_CUTOFF_EV, E_MAX_EV]
MGXS_TYPES = ["transport", "absorption", "nu-fission", "fission", "nu-scatter matrix"]


def make_refl_configs(seed=20261209):
    rng = np.random.default_rng(seed)
    cfgs = []
    for n, k, pattern, count in REFL_PLAN:
        for _ in range(count):
            types = draw_types(rng, k)
            lay = make_layout(n, k, pattern, rng)
            glob = {name: float(rng.uniform(*r)) for name, r in GLOBAL_RANGES.items()}
            cfgs.append({"core_n": n, "n_types": k, "pattern": pattern, "types": types, "global": glob,
                         "layout": lay.tolist(), "reflector_nodes": R})
    for i, c in enumerate(cfgs):
        c["id"] = i
        c["seed"] = 5000 + 17 * i
    return cfgs


def water_material(g, name):
    w = openmc.Material(name=name)
    w.set_density("g/cm3", g["moderator_density_g_cm3"])
    w.add_element("H", 2.0)
    w.add_element("O", 1.0)
    if g["boron_ppm"] > 0:
        w.add_element("B", g["boron_ppm"] * 1.0e-6)
    w.add_s_alpha_beta("c_H_in_H2O")
    w.temperature = g["moderator_temperature_K"]
    return w


def fuel_lattice(cfg, lattice_n, layout, n_x, n_y, x0, y0):
    """RectLattice of n_x x n_y assemblies (layout[j][i], y-up) with lower-left corner (x0, y0)."""
    g = cfg["global"]
    pins = []
    for t in range(cfg["n_types"]):
        s = type_state(cfg, t)
        u, _ = build_pin_universe(f"pin{t}", s["fuel_temperature_K"], s["enrichment_wt"],
                                  g["moderator_density_g_cm3"], g["moderator_temperature_K"], g["boron_ppm"],
                                  g["fuel_radius_cm"], g["cladding_thickness_cm"])
        pins.append(u)
    s0 = type_state(cfg, 0)
    gt, _ = build_pin_universe("gt", s0["fuel_temperature_K"], s0["enrichment_wt"], g["moderator_density_g_cm3"],
                               g["moderator_temperature_K"], g["boron_ppm"], g["fuel_radius_cm"],
                               g["cladding_thickness_cm"], is_guide_tube=True)
    gts = gt_positions(lattice_n)
    p = g["pin_pitch_cm"]
    lat = openmc.RectLattice()
    lat.lower_left = (x0, y0)
    lat.pitch = (p, p)
    rows = []
    for r in range(n_y * lattice_n):                 # OpenMC row 0 is the top
        J = n_y * lattice_n - 1 - r
        row = []
        for I in range(n_x * lattice_n):
            aI, aJ = I // lattice_n, J // lattice_n
            li, lj = I % lattice_n, J % lattice_n
            row.append(gt if (li, lj) in gts else pins[layout[aJ][aI]])
        rows.append(row)
    lat.universes = rows
    return lat


def mgxs_lib(geometry, mesh):
    lib = mgxs.Library(geometry)
    lib.energy_groups = mgxs.EnergyGroups(GROUPS)
    lib.mgxs_types = MGXS_TYPES
    lib.domain_type = "mesh"
    lib.domains = [mesh]
    lib.by_nuclide = False
    lib.build_library()
    return lib


def settings_for(seed, particles, batches, inactive, src_lo, src_hi):
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.batches, s.inactive, s.particles = batches, inactive, particles
    s.seed = seed
    s.temperature = {"method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box(src_lo, src_hi), constraints={"fissionable": True})
    return s


def build_reflected_core(cfg, particles, batches, inactive, lattice_n=LATTICE_N):
    n, g = cfg["core_n"], cfg["global"]
    A = lattice_n * g["pin_pitch_cm"]
    half, H = n * A / 2.0, (n + 2 * R) * A / 2.0
    lat = fuel_lattice(cfg, lattice_n, cfg["layout"], n, n, -half, -half)
    water = water_material(g, "reflector")
    cx = [openmc.XPlane(-half), openmc.XPlane(half)]
    cy = [openmc.YPlane(-half), openmc.YPlane(half)]
    ox = [openmc.XPlane(-H, boundary_type="vacuum"), openmc.XPlane(H, boundary_type="vacuum")]
    oy = [openmc.YPlane(-H, boundary_type="vacuum"), openmc.YPlane(H, boundary_type="vacuum")]
    z = [openmc.ZPlane(-1.0, boundary_type="reflective"), openmc.ZPlane(1.0, boundary_type="reflective")]
    core_box = +cx[0] & -cx[1] & +cy[0] & -cy[1]
    outer = +ox[0] & -ox[1] & +oy[0] & -oy[1] & +z[0] & -z[1]
    cells = [openmc.Cell(name="core", fill=lat, region=core_box & +z[0] & -z[1]),
             openmc.Cell(name="reflector", fill=water, region=outer & ~core_box)]
    geometry = openmc.Geometry(openmc.Universe(cells=cells))
    materials = openmc.Materials(geometry.get_all_materials().values())
    settings = settings_for(cfg["seed"], particles, batches, inactive, [-half, -half, -1.0], [half, half, 1.0])

    m = n + 2 * R
    mesh = openmc.RegularMesh()
    mesh.dimension = [m, m]
    mesh.lower_left = [-H, -H]
    mesh.upper_right = [H, H]
    tal = openmc.Tally(name="asm_fission")
    tal.filters = [openmc.MeshFilter(mesh)]
    tal.scores = ["fission", "nu-fission"]
    tallies = openmc.Tallies([tal])
    lib = mgxs_lib(geometry, mesh)
    lib.add_to_tallies_file(tallies, merge=True)
    return openmc.Model(geometry, materials, settings, tallies), lib, mesh, m


def build_supercell(cfg, t, particles, batches, inactive, lattice_n=LATTICE_N):
    """One fuel assembly of type t at x in [-A, 0] (reflective inner face), R reflector nodes, vacuum."""
    g = cfg["global"]
    A = lattice_n * g["pin_pitch_cm"]
    lat = fuel_lattice(cfg, lattice_n, [[t]], 1, 1, -A, -A / 2)
    water = water_material(g, "reflector_sc")
    x_in, x_f, x_out = (openmc.XPlane(-A, boundary_type="reflective"), openmc.XPlane(0.0),
                        openmc.XPlane(R * A, boundary_type="vacuum"))
    y = [openmc.YPlane(-A / 2, boundary_type="reflective"), openmc.YPlane(A / 2, boundary_type="reflective")]
    z = [openmc.ZPlane(-1.0, boundary_type="reflective"), openmc.ZPlane(1.0, boundary_type="reflective")]
    yz = +y[0] & -y[1] & +z[0] & -z[1]
    cells = [openmc.Cell(name="sc_fuel", fill=lat, region=+x_in & -x_f & yz),
             openmc.Cell(name="sc_refl", fill=water, region=+x_f & -x_out & yz)]
    geometry = openmc.Geometry(openmc.Universe(cells=cells))
    materials = openmc.Materials(geometry.get_all_materials().values())
    settings = settings_for(cfg["seed"] + 101, particles, batches, inactive, [-A, -A / 2, -1.0], [0.0, A / 2, 1.0])
    mesh = openmc.RegularMesh()
    mesh.dimension = [1 + R, 1]
    mesh.lower_left = [-A, -A / 2]
    mesh.upper_right = [R * A, A / 2]
    tallies = openmc.Tallies()
    lib = mgxs_lib(geometry, mesh)
    lib.add_to_tallies_file(tallies, merge=True)
    return openmc.Model(geometry, materials, settings, tallies), lib, mesh


def node_constants(lib, mesh, n_nodes):
    """mesh_group_constants for a flat list of nodes (any mesh shape)."""
    def arr(t):
        return np.asarray(lib.get_mgxs(mesh, t).get_xs())
    tr, ab, nf, fi = arr("transport"), arr("absorption"), arr("nu-fission"), arr("fission")
    sc = arr("nu-scatter matrix").reshape(-1, 2, 2)
    D = 1.0 / (3.0 * np.clip(tr, 1e-30, None))
    out = {"D1": D[:, 0], "D2": D[:, 1], "Sa1": ab[:, 0], "Sa2": ab[:, 1], "nuSf1": nf[:, 0], "nuSf2": nf[:, 1],
           "Sf1": fi[:, 0], "Sf2": fi[:, 1], "Ss1to1": sc[:, 0, 0], "Ss1to2": sc[:, 0, 1],
           "Ss2to1": sc[:, 1, 0], "Ss2to2": sc[:, 1, 1]}
    return [{k: float(np.nan_to_num(v[i])) for k, v in out.items()} for i in range(n_nodes)], None


def periphery_type(cfg):
    lay = np.array(cfg["layout"])
    edge = np.concatenate([lay[0, :], lay[-1, :], lay[1:-1, 0], lay[1:-1, -1]])
    return int(Counter(edge.tolist()).most_common(1)[0][0])


def run_one(cfg, smoke=False):
    n = cfg["core_n"]
    tag = f"rcfg_{cfg['id']:03d}"
    rdir = RUNS_DIR / "reflected_cores" / tag
    lattice_n = 3 if smoke else LATTICE_N
    lattice_mc = (1500, 16, 6) if smoke else LATTICE_MC
    sc_mc = (1500, 16, 6) if smoke else SUPERCELL_MC
    core_mc = (3000, 20, 8) if smoke else CORE_MC[n]
    out = {"cfg": cfg, "lattice_mc": lattice_mc, "supercell_mc": sc_mc, "core_mc": core_mc, "ref_types": {}}

    for t in range(cfg["n_types"]):
        print(f"  [{tag}] reference lattice type {t} (enr={cfg['types'][t]['enrichment_wt']:.2f}%)", flush=True)
        if smoke:
            s = type_state(cfg, t)
            model, lib, ru = build_assembly_model(
                s["fuel_temperature_K"], s["enrichment_wt"], s["moderator_density_g_cm3"],
                s["moderator_temperature_K"], s["boron_ppm"], s["fuel_radius_cm"], s["cladding_thickness_cm"],
                s["pin_pitch_cm"], lattice_n, batches=lattice_mc[1], inactive=lattice_mc[2],
                particles=lattice_mc[0], seed=cfg["seed"] + 1 + t)
            from run_assembly_sweep import extract_group_constants
            (rdir / f"t{t}").mkdir(parents=True, exist_ok=True)
            sp_path = model.run(cwd=str(rdir / f"t{t}"), output=False)
            with openmc.StatePoint(sp_path) as sp:
                lib.load_from_statepoint(sp)
                gc = {k: float(v) for k, v in extract_group_constants(lib, ru).items()}
                gc["k_inf"], gc["k_inf_std"] = float(sp.keff.nominal_value), float(sp.keff.std_dev)
            gc["elapsed_s"], gc["state"] = 0.0, s
        else:
            gc = run_reference_type(cfg, t, lattice_mc, rdir / f"t{t}")
        out["ref_types"][str(t)] = gc

    tp = periphery_type(cfg)
    print(f"  [{tag}] reflector supercell (fuel type {tp})", flush=True)
    model, lib, mesh = build_supercell(cfg, tp, *sc_mc, lattice_n=lattice_n)
    (rdir / "supercell").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir / "supercell"), output=False)
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        nodes, _ = node_constants(lib, mesh, 1 + R)
        k_sc = float(sp.keff.nominal_value)
    out["reflector"] = {"fuel_type": tp, "R": R, "ring_constants": nodes[1:], "supercell_fuel_node": nodes[0],
                        "k_supercell": k_sc, "elapsed_s": time.perf_counter() - t0}

    print(f"  [{tag}] reflected core MC {n}x{n}+{R} ({core_mc[0]}x{core_mc[1]})", flush=True)
    model, lib, mesh, m = build_reflected_core(cfg, *core_mc, lattice_n=lattice_n)
    (rdir / "core").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir / "core"), output=False)
    el = time.perf_counter() - t0
    with openmc.StatePoint(sp_path) as sp:
        keff = sp.keff
        tal = sp.get_tally(name="asm_fission")
        fis = tal.get_values(scores=["fission"]).reshape(m, m)
        fis_std = tal.get_values(scores=["fission"], value="std_dev").reshape(m, m)
        lib.load_from_statepoint(sp)
        flat, _ = node_constants(lib, mesh, m * m)
    fuel = np.zeros((m, m), bool)
    fuel[R:R + n, R:R + n] = True
    P = fis / fis[fuel].mean()
    rel = np.where(fis > 0, fis_std / np.where(fis > 0, fis, 1.0), 0.0)
    mgc = {k: np.array([d[k] for d in flat]).reshape(m, m).tolist() for k in flat[0]}
    out["core"] = {"k_eff": float(keff.nominal_value), "k_eff_std": float(keff.std_dev),
                   "power_map_mean1": P.tolist(), "power_rel_std": rel.tolist(), "elapsed_s": el,
                   "nodes": m, "mesh_group_constants": mgc}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--shard", default=None, help="i/N: run configurations with id %% N == i")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check, writes nothing permanent")
    args = ap.parse_args()
    ensure_project_dirs()
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = make_refl_configs()
    (OUT_DIR / "configs.json").write_text(json.dumps(cfgs, indent=1))

    if args.smoke:
        res = run_one(dict(cfgs[0]), smoke=True)
        c = res["core"]
        print("smoke OK: k_eff", round(c["k_eff"], 5), "+-", round(c["k_eff_std"] * 1e5), "pcm")
        print("power map\n", np.array(c["power_map_mean1"]).round(3))
        print("reflector ring-1 D1,D2,Sa2:", [round(res["reflector"]["ring_constants"][0][k], 5) for k in ("D1", "D2", "Sa2")])
        print("in-core reflector node (0,0) Sa2:", round(c["mesh_group_constants"]["Sa2"][0][0], 5),
              " nuSf2 corner:", c["mesh_group_constants"]["nuSf2"][0][0])
        return

    si, sn = (0, 1)
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
    for cfg in cfgs:
        if cfg["id"] % sn != si:
            continue
        path = OUT_DIR / f"rcfg_{cfg['id']:03d}.json"
        if path.exists():
            print(f"rcfg {cfg['id']:03d} exists, skipping", flush=True)
            continue
        print(f"=== rcfg {cfg['id']:03d}: {cfg['core_n']}x{cfg['core_n']}+{R} {cfg['pattern']} K={cfg['n_types']} ===",
              flush=True)
        t0 = time.perf_counter()
        try:
            res = run_one(cfg)
        except Exception as e:
            print(f"  rcfg {cfg['id']:03d} FAILED: {e!r}", flush=True)
            continue
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"  done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} (±{c['k_eff_std']*1e5:.0f} pcm)", flush=True)


if __name__ == "__main__":
    main()
