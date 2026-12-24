"""Fast-reactor (SFR) core pilot: direct Monte Carlo references for the multigroup two-step pipeline.

Pilot of the closed fast-core validation (separate study from the LWR paper). Four 2-D configurations built from
square assemblies of 15x15 MOX/HT9/sodium pins (14.3 cm) (no duct or inter-assembly gap; a simplification: real SFR
assemblies are hexagonal and ducted), reflective in z:

    f0  3x3 colorset, 2 fuel types, checkerboard                    reflective x-y
    f1  4x4 colorset, 3 fuel types incl. a reduced-sodium type, random reflective x-y
    f2  5x5 core, inner/outer Pu zoning, 1 ring of steel-sodium reflector, vacuum x-y
    f3  5x5 core, 3 types (centre at reduced sodium density), 1 reflector ring, vacuum x-y

Per configuration, with continuous-energy OpenMC (ENDF/B-VIII.0), six energy groups as run_sfr_mg_sweep.py:
  * direct Monte Carlo k_eff and node fission-power map (reference);
  * reference constants of every fuel type from the infinite pin-cell lattice (= the infinite lattice of the
    duct-free assembly), at higher statistics than the training set;
  * reflector constants from a 1-D supercell (one fuel assembly with a reflective inner face, the reflector
    ring, vacuum), homogenised node by node: the classical reflector model;
  * constants of every node homogenised inside the core calculation (mesh-domain MGXS), which separates the
    spatial-diffusion error from the lattice-environment error.

All states lie inside the training box of the 6-group surrogate. Resumable: data/processed/sfr_mg/cores/fX.json.
Usage:  python 04_sfr_gen_iv/run_sfr_mg_cores.py [--only f0,f2] [--smoke]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from openmc_api import openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, RUNS_DIR, ensure_project_dirs
from run_sfr_mg_sweep import G, OUT_DIR, mg_constants, mg_library, run_lattice
from run_sfr_pincell_sweep import build_sfr_materials

CORE_DIR = OUT_DIR / "cores"
LAT_N = 15                                    # pins per assembly side (14.3 cm assemblies)
GLOBAL = {"coolant_temperature_K": 720.0, "fuel_radius_cm": 0.315, "cladding_thickness_cm": 0.045,
          "pin_pitch_cm": 0.955}
NA_NOM = 0.86
CONFIGS = [
    {"id": "f0", "core_n": 3, "refl": 0,
     "types": [{"pu_fraction": 0.19, "fuel_temperature_K": 1050.0, "sodium_density_g_cm3": NA_NOM},
               {"pu_fraction": 0.26, "fuel_temperature_K": 1250.0, "sodium_density_g_cm3": NA_NOM}],
     "layout": [[0, 1, 0], [1, 0, 1], [0, 1, 0]]},
    {"id": "f1", "core_n": 4, "refl": 0,
     "types": [{"pu_fraction": 0.18, "fuel_temperature_K": 900.0, "sodium_density_g_cm3": 0.90},
               {"pu_fraction": 0.24, "fuel_temperature_K": 1200.0, "sodium_density_g_cm3": NA_NOM},
               {"pu_fraction": 0.22, "fuel_temperature_K": 1100.0, "sodium_density_g_cm3": 0.78}],
     "layout": [[0, 2, 1, 0], [1, 0, 2, 2], [2, 1, 0, 1], [0, 2, 1, 0]]},
    {"id": "f2", "core_n": 5, "refl": 1,
     "types": [{"pu_fraction": 0.20, "fuel_temperature_K": 1150.0, "sodium_density_g_cm3": NA_NOM},
               {"pu_fraction": 0.27, "fuel_temperature_K": 1050.0, "sodium_density_g_cm3": NA_NOM}],
     "layout": [[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]]},
    {"id": "f3", "core_n": 5, "refl": 1,
     "types": [{"pu_fraction": 0.21, "fuel_temperature_K": 1200.0, "sodium_density_g_cm3": 0.78},
               {"pu_fraction": 0.23, "fuel_temperature_K": 1000.0, "sodium_density_g_cm3": NA_NOM},
               {"pu_fraction": 0.28, "fuel_temperature_K": 950.0, "sodium_density_g_cm3": 0.90}],
     "layout": [[2, 2, 1, 2, 2], [2, 1, 1, 1, 2], [1, 1, 0, 1, 1], [2, 1, 1, 1, 2], [2, 2, 1, 2, 2]]},
]
LATTICE_MC = dict(particles=20000, batches=70, inactive=15)
CORE_MC = {3: (25000, 120, 25), 4: (25000, 120, 25), 5: (30000, 120, 25)}
SUPERCELL_MC = (20000, 90, 25)
REFL_VOL = {"steel": 0.70, "sodium": 0.30}          # steel-sodium radial reflector, volume fractions


def type_state(cfg, t):
    return {**GLOBAL, **cfg["types"][t]}


def reflector_material(name):
    _, clad, cool = build_sfr_materials(0.2, 900.0, NA_NOM, GLOBAL["coolant_temperature_K"])
    m = openmc.Material.mix_materials([clad, cool], [REFL_VOL["steel"], REFL_VOL["sodium"]], "vo", name=name)
    m.temperature = GLOBAL["coolant_temperature_K"]
    return m


def pin_universe(state, name):
    fuel, clad, cool = build_sfr_materials(state["pu_fraction"], state["fuel_temperature_K"],
                                           state["sodium_density_g_cm3"], state["coolant_temperature_K"])
    fuel.name, clad.name, cool.name = f"{name}_fuel", f"{name}_clad", f"{name}_na"
    rf = openmc.ZCylinder(r=state["fuel_radius_cm"])
    rc = openmc.ZCylinder(r=state["fuel_radius_cm"] + state["cladding_thickness_cm"])
    return openmc.Universe(name=name, cells=[openmc.Cell(fill=fuel, region=-rf),
                                             openmc.Cell(fill=clad, region=+rf & -rc),
                                             openmc.Cell(fill=cool, region=+rc)])


def settings_for(seed, particles, batches, inactive, lo, hi):
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.particles, s.batches, s.inactive, s.seed = particles, batches, inactive, seed
    s.temperature = {"method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box(lo, hi), constraints={"fissionable": True})
    return s


def node_mesh(n_x, n_y, x0, y0, A):
    mesh = openmc.RegularMesh()
    mesh.dimension = [n_x, n_y]
    mesh.lower_left = [x0, y0]
    mesh.upper_right = [x0 + n_x * A, y0 + n_y * A]
    return mesh


def build_core(cfg, particles, batches, inactive, lat_n=LAT_N):
    n, R = cfg["core_n"], cfg["refl"]
    p = GLOBAL["pin_pitch_cm"]
    A = lat_n * p
    nt = n + 2 * R                                   # nodes per side incl. reflector
    half = nt * A / 2.0
    pins = [pin_universe(type_state(cfg, t), f"t{t}") for t in range(len(cfg["types"]))]
    layout = np.array(cfg["layout"])                 # [j][i], y-up
    npins = n * lat_n
    lat = openmc.RectLattice()
    lat.lower_left = (-n * A / 2.0, -n * A / 2.0)
    lat.pitch = (p, p)
    lat.universes = [[pins[layout[(npins - 1 - r) // lat_n, I // lat_n]] for I in range(npins)]
                     for r in range(npins)]          # lattice row 0 is the top
    bt = "vacuum" if R else "reflective"
    xmin, xmax = openmc.XPlane(-half, boundary_type=bt), openmc.XPlane(half, boundary_type=bt)
    ymin, ymax = openmc.YPlane(-half, boundary_type=bt), openmc.YPlane(half, boundary_type=bt)
    zmin, zmax = openmc.ZPlane(-1.0, boundary_type="reflective"), openmc.ZPlane(1.0, boundary_type="reflective")
    outer = +xmin & -xmax & +ymin & -ymax & +zmin & -zmax
    if R:
        c = n * A / 2.0
        cx0, cx1 = openmc.XPlane(-c), openmc.XPlane(c)
        cy0, cy1 = openmc.YPlane(-c), openmc.YPlane(c)
        core_box = +cx0 & -cx1 & +cy0 & -cy1
        cells = [openmc.Cell(fill=lat, region=core_box & +zmin & -zmax),
                 openmc.Cell(fill=reflector_material("reflector"), region=outer & ~core_box)]
    else:
        cells = [openmc.Cell(fill=lat, region=outer)]
    geometry = openmc.Geometry(openmc.Universe(cells=cells))
    mesh = node_mesh(nt, nt, -half, -half, A)
    lib = mg_library(geometry, "mesh", [mesh])
    tal = openmc.Tally(name="node_fission")
    tal.filters = [openmc.MeshFilter(mesh)]
    tal.scores = ["fission"]
    tallies = openmc.Tallies([tal])
    lib.add_to_tallies_file(tallies, merge=True)
    c = n * A / 2.0
    settings = settings_for(cfg.get("seed", 4242), particles, batches, inactive, [-c, -c, -1.0], [c, c, 1.0])
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    return model, lib, mesh, nt


def build_supercell(cfg, t, particles, batches, inactive, lat_n=LAT_N):
    """One fuel assembly of type t at x in [-A, 0] (reflective at -A), R reflector nodes, vacuum; reflective y."""
    R = cfg["refl"]
    p = GLOBAL["pin_pitch_cm"]
    A = lat_n * p
    pin = pin_universe(type_state(cfg, t), "sc")
    lat = openmc.RectLattice()
    lat.lower_left = (-A, -A / 2.0)
    lat.pitch = (p, p)
    lat.universes = [[pin] * lat_n for _ in range(lat_n)]
    x0 = openmc.XPlane(-A, boundary_type="reflective")
    xf = openmc.XPlane(0.0)
    x1 = openmc.XPlane(R * A, boundary_type="vacuum")
    y0, y1 = openmc.YPlane(-A / 2.0, boundary_type="reflective"), openmc.YPlane(A / 2.0, boundary_type="reflective")
    z0, z1 = openmc.ZPlane(-1.0, boundary_type="reflective"), openmc.ZPlane(1.0, boundary_type="reflective")
    slab = +y0 & -y1 & +z0 & -z1
    geometry = openmc.Geometry(openmc.Universe(cells=[
        openmc.Cell(fill=lat, region=+x0 & -xf & slab),
        openmc.Cell(fill=reflector_material("reflector_sc"), region=+xf & -x1 & slab)]))
    mesh = node_mesh(1 + R, 1, -A, -A / 2.0, A)
    lib = mg_library(geometry, "mesh", [mesh])
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    settings = settings_for(cfg.get("seed", 4242) + 77, particles, batches, inactive, [-A, -A / 2, -1.0], [0, A / 2, 1.0])
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    return model, lib, mesh


def as_lists(c):
    """mg_constants arrays (nbins, ...) -> list of per-node dicts of lists (JSON-able), bins in mesh order."""
    nb = c["D"].shape[0]
    return [{k: np.asarray(v[b]).tolist() for k, v in c.items()} for b in range(nb)]


def periphery_type(cfg):
    lay = np.array(cfg["layout"])
    edge = np.concatenate([lay[0], lay[-1], lay[1:-1, 0], lay[1:-1, -1]])
    return int(Counter(edge.tolist()).most_common(1)[0][0])


def run_config(cfg, smoke=False):
    tag = cfg["id"]
    rdir = RUNS_DIR / "sfr_mg_cores" / tag
    lat_n = 3 if smoke else LAT_N
    out = {"cfg": cfg, "global": GLOBAL, "lat_n": lat_n, "groups": G, "ref_types": {}}
    lmc = dict(particles=2000, batches=20, inactive=5) if smoke else LATTICE_MC
    for t in range(len(cfg["types"])):
        print(f"  [{tag}] reference lattice type {t}", flush=True)
        out["ref_types"][str(t)] = run_lattice(type_state(cfg, t), seed=31000 + 10 * int(tag[1:]) + t,
                                               rdir=rdir / f"t{t}", **lmc)
    if cfg["refl"]:
        tp = periphery_type(cfg)
        sp_, sb, si = (3000, 20, 5) if smoke else SUPERCELL_MC
        print(f"  [{tag}] reflector supercell (fuel type {tp})", flush=True)
        model, lib, mesh = build_supercell(cfg, tp, sp_, sb, si, lat_n)
        (rdir / "supercell").mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        sp_path = model.run(cwd=str(rdir / "supercell"), output=False)
        with openmc.StatePoint(sp_path) as sp:
            lib.load_from_statepoint(sp)
            nodes = as_lists(mg_constants(lib, mesh))
        out["reflector"] = {"fuel_type": tp, "nodes": nodes, "elapsed_s": time.perf_counter() - t0}

    particles, batches, inactive = (4000, 25, 8) if smoke else CORE_MC[cfg["core_n"]]
    print(f"  [{tag}] core MC ({particles} x {batches})", flush=True)
    model, lib, mesh, nt = build_core(cfg, particles, batches, inactive, lat_n)
    (rdir / "core").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir / "core"), output=False)
    el = time.perf_counter() - t0
    with openmc.StatePoint(sp_path) as sp:
        keff = sp.keff
        tal = sp.get_tally(name="node_fission")
        fis = tal.get_values(scores=["fission"]).reshape(nt, nt)
        fstd = tal.get_values(scores=["fission"], value="std_dev").reshape(nt, nt)
        lib.load_from_statepoint(sp)
        mesh_nodes = as_lists(mg_constants(lib, mesh))
    out["core"] = {"k_eff": float(keff.nominal_value), "k_eff_std": float(keff.std_dev),
                   "fission_map": fis.tolist(), "fission_rel_std": np.where(fis > 0, fstd / np.where(fis > 0, fis, 1), 0).tolist(),
                   "mesh_nodes": mesh_nodes, "n_nodes": nt, "elapsed_s": el,
                   "mc": [particles, batches, inactive]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", default=None, help="comma-separated ids, e.g. f0,f2")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ensure_project_dirs()
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [c for c in CONFIGS if not a.only or c["id"] in a.only.split(",")]
    for cfg in todo:
        if a.smoke:
            t0 = time.perf_counter()
            res = run_config(cfg, smoke=True)
            print(f"smoke {cfg['id']}: k_eff {res['core']['k_eff']:.5f}, {time.perf_counter()-t0:.0f}s; "
                  "nuSf sum per node (mesh order):",
                  np.round([sum(nd["nuSf"]) for nd in res["core"]["mesh_nodes"]], 4))
            continue
        path = CORE_DIR / f"{cfg['id']}.json"
        if path.exists():
            print(f"{cfg['id']} exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        res = run_config(cfg)
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"{cfg['id']} done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} +-{c['k_eff_std']*1e5:.0f} pcm "
              f"(core MC {c['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
