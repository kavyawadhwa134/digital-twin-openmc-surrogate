"""Multi-configuration reference campaign for the two-step pipeline validation.

Generalises run_core_colorset.py (one hardcoded 3x3 checkerboard) to a campaign of
reflective assembly COLORSETS with varied size, loading pattern, enrichment/fuel-temperature
per assembly type, and shared coolant/geometry state. For each configuration it produces,
with continuous-energy OpenMC:

    * direct Monte Carlo k_eff and assembly-wise fission-power map (the reference)
    * reference 2-group constants for each distinct assembly type (single-assembly lattice,
      reflective): what a classical lattice code would hand to the core solver
    * 2-group constants homogenised over every core assembly by tallying INSIDE the core
      calculation (mesh-domain MGXS): the "ideal environment-aware" constants, which let the
      method error be split into lattice-environment error and diffusion-approximation error

Downstream, analyze_core_campaign.py runs the diffusion solver and the ML surrogate against
these references. This script is the expensive part (OpenMC) and is resumable: a finished
configuration is stored as data/processed/core_campaign/cfg_XXX.json and skipped on rerun.

Usage:
    python 03_core_closure/run_core_campaign.py                # all configurations
    python 03_core_closure/run_core_campaign.py --only 0:3     # configuration index range
    python 03_core_closure/run_core_campaign.py --smoke        # tiny end-to-end check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs as mgxs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import DEFAULT_CROSS_SECTIONS, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import (THERMAL_CUTOFF_EV, E_MAX_EV, build_assembly_model,
                                build_pin_universe, extract_group_constants)

CAMPAIGN_DIR = PROCESSED_DATA_DIR / "core_campaign"
LATTICE_N = 7

# Sampling window for configuration states: the interior of the surrogate's training box, so the
# campaign tests interpolation inside the training domain (extrapolation is tested separately).
GLOBAL_RANGES = {
    "moderator_density_g_cm3": (0.665, 0.775),
    "moderator_temperature_K": (564.0, 596.0),
    "boron_ppm": (90.0, 1710.0),
    "fuel_radius_cm": (0.3935, 0.4155),
    "pin_pitch_cm": (1.2430, 1.2970),
    "cladding_thickness_cm": (0.0513, 0.0617),
}
ENRICH_RANGE = (2.65, 4.90)
FUELT_RANGE = (640.0, 1160.0)
MIN_ENRICH_GAP = 0.45

# (core_n, n_types, pattern, how many configurations)
CAMPAIGN_PLAN = [
    (3, 2, "checkerboard", 4),
    (3, 3, "random", 6),
    (3, 2, "random", 2),
    (3, 3, "center_high", 3),
    (3, 2, "center_high", 1),
    (3, 3, "edge_high", 3),
    (3, 3, "stripes", 3),
    (3, 2, "stripes", 2),
    (4, 3, "random", 4),
    (4, 2, "checkerboard", 2),
    (4, 3, "center_high", 2),
    (5, 3, "random", 1),
    (5, 3, "center_high", 1),
    (5, 2, "checkerboard", 1),
]

MC_SETTINGS = {  # core Monte Carlo: particles, batches, inactive
    3: (40000, 100, 25),
    4: (60000, 100, 25),
    5: (100000, 100, 25),
}
LATTICE_MC = (50000, 60, 15)   # reference single-assembly lattice runs


# ------------------------------------------------------------------ configuration sampling
def draw_types(rng, k):
    """k enrichment values in ENRICH_RANGE separated by at least MIN_ENRICH_GAP."""
    for _ in range(10000):
        e = np.sort(rng.uniform(*ENRICH_RANGE, size=k))
        if np.all(np.diff(e) >= MIN_ENRICH_GAP):
            break
    ft = rng.uniform(*FUELT_RANGE, size=k)
    return [{"enrichment_wt": float(a), "fuel_temperature_K": float(b)} for a, b in zip(e, ft)]


def make_layout(n, k, pattern, rng):
    """Type index per assembly, y-up convention: layout[j][i] with j the row from the bottom.
    Types are ordered by increasing enrichment (index k-1 = highest)."""
    c = (n - 1) / 2.0
    lay = np.zeros((n, n), dtype=int)
    for j in range(n):
        for i in range(n):
            if pattern == "checkerboard":
                lay[j, i] = (i + j) % 2 * (k - 1)
            elif pattern == "stripes":
                lay[j, i] = i % k
            elif pattern in ("center_high", "edge_high"):
                ring = int(max(abs(i - c), abs(j - c)) + 0.5)
                maxr = int(c + 0.5)
                frac = ring / max(maxr, 1)
                t = int(round(frac * (k - 1)))        # 0 at centre, k-1 at the rim
                lay[j, i] = (k - 1 - t) if pattern == "center_high" else t
            elif pattern == "random":
                lay[j, i] = rng.integers(0, k)
            else:
                raise ValueError(pattern)
    if pattern == "random":                            # every type must appear
        flat = lay.ravel()
        for t in range(k):
            if t not in flat:
                flat[rng.integers(0, flat.size)] = t
        lay = flat.reshape(n, n)
    return lay


def make_configs(seed=20260701):
    rng = np.random.default_rng(seed)
    cfgs = []
    for n, k, pattern, count in CAMPAIGN_PLAN:
        for _ in range(count):
            types = draw_types(rng, k)
            lay = make_layout(n, k, pattern, rng)
            glob = {name: float(rng.uniform(*r)) for name, r in GLOBAL_RANGES.items()}
            cfgs.append({"core_n": n, "n_types": k, "pattern": pattern,
                         "types": types, "global": glob, "layout": lay.tolist()})
    for i, c in enumerate(cfgs):
        c["id"] = i
        c["seed"] = 1000 + 17 * i
    return cfgs


# ------------------------------------------------------------------ model construction
def type_state(cfg, t):
    g, ty = cfg["global"], cfg["types"][t]
    return {**g, **ty}


def gt_positions(n=LATTICE_N):
    c, span = n // 2, max(1, n // 4)
    return {(c + dx * span, c + dy * span) for dx, dy in
            [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]}


def build_core_model(cfg, particles, batches, inactive, mesh_mgxs=True, lattice_n=LATTICE_N):
    n = cfg["core_n"]
    g = cfg["global"]
    layout = np.array(cfg["layout"])
    pins = []
    for t in range(cfg["n_types"]):
        s = type_state(cfg, t)
        u, _ = build_pin_universe(f"pin{t}", s["fuel_temperature_K"], s["enrichment_wt"],
                                  s["moderator_density_g_cm3"], s["moderator_temperature_K"],
                                  s["boron_ppm"], s["fuel_radius_cm"], s["cladding_thickness_cm"])
        pins.append(u)
    s0 = type_state(cfg, 0)
    gt, _ = build_pin_universe("gt", s0["fuel_temperature_K"], s0["enrichment_wt"],
                               g["moderator_density_g_cm3"], g["moderator_temperature_K"],
                               g["boron_ppm"], g["fuel_radius_cm"], g["cladding_thickness_cm"],
                               is_guide_tube=True)
    gts = gt_positions(lattice_n)
    npins = n * lattice_n
    pitch = g["pin_pitch_cm"]
    half = npins * pitch / 2.0

    lat = openmc.RectLattice()
    lat.lower_left = (-half, -half)
    lat.pitch = (pitch, pitch)
    rows = []                                    # OpenMC lattice row 0 is the TOP (max y)
    for r in range(npins):
        J = npins - 1 - r                        # y index from the bottom
        row = []
        for I in range(npins):
            aI, aJ = I // lattice_n, J // lattice_n
            li, lj = I % lattice_n, J % lattice_n
            row.append(gt if (li, lj) in gts else pins[layout[aJ, aI]])
        rows.append(row)
    lat.universes = rows

    def refl(cls, v):
        return cls(v, boundary_type="reflective")
    xmin, xmax = refl(openmc.XPlane, -half), refl(openmc.XPlane, half)
    ymin, ymax = refl(openmc.YPlane, -half), refl(openmc.YPlane, half)
    zmin, zmax = refl(openmc.ZPlane, -1.0), refl(openmc.ZPlane, 1.0)
    root = openmc.Cell(fill=lat, region=+xmin & -xmax & +ymin & -ymax & +zmin & -zmax)
    geometry = openmc.Geometry(openmc.Universe(cells=[root]))
    materials = openmc.Materials(geometry.get_all_materials().values())

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches, settings.inactive, settings.particles = batches, inactive, particles
    settings.seed = cfg["seed"]
    settings.temperature = {"method": "interpolation"}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box([-half, -half, -1.0], [half, half, 1.0]),
        constraints={"fissionable": True})

    mesh = openmc.RegularMesh()
    mesh.dimension = [n, n]
    mesh.lower_left = [-half, -half]
    mesh.upper_right = [half, half]
    tal = openmc.Tally(name="asm_fission")
    tal.filters = [openmc.MeshFilter(mesh)]
    tal.scores = ["fission", "nu-fission"]
    tallies = openmc.Tallies([tal])

    lib = None
    if mesh_mgxs:
        lib = mgxs.Library(geometry)
        lib.energy_groups = mgxs.EnergyGroups([0.0, THERMAL_CUTOFF_EV, E_MAX_EV])
        lib.mgxs_types = ["transport", "absorption", "nu-fission", "fission",
                          "nu-scatter matrix", "chi"]
        lib.domain_type = "mesh"
        lib.domains = [mesh]
        lib.by_nuclide = False
        lib.build_library()
        lib.add_to_tallies_file(tallies, merge=True)

    return openmc.Model(geometry, materials, settings, tallies), lib, mesh, half


def mesh_group_constants(lib, mesh, n):
    """Flattened [j][i] arrays of 2-group constants homogenised per core assembly."""
    def arr(t):
        return np.asarray(lib.get_mgxs(mesh, t).get_xs())
    tr, ab = arr("transport"), arr("absorption")
    nf, fi = arr("nu-fission"), arr("fission")
    sc = arr("nu-scatter matrix").reshape(-1, 2, 2)
    D = 1.0 / (3.0 * np.clip(tr, 1e-30, None))
    out = {"D1": D[:, 0], "D2": D[:, 1], "Sa1": ab[:, 0], "Sa2": ab[:, 1],
           "nuSf1": nf[:, 0], "nuSf2": nf[:, 1], "Sf1": fi[:, 0], "Sf2": fi[:, 1],
           "Ss1to1": sc[:, 0, 0], "Ss1to2": sc[:, 0, 1],
           "Ss2to1": sc[:, 1, 0], "Ss2to2": sc[:, 1, 1]}
    return {k: np.asarray(v, dtype=float).reshape(n, n).tolist() for k, v in out.items()}


# ------------------------------------------------------------------ runs
def run_reference_type(cfg, t, lattice_mc, rdir):
    s = type_state(cfg, t)
    particles, batches, inactive = lattice_mc
    model, lib, root_univ = build_assembly_model(
        s["fuel_temperature_K"], s["enrichment_wt"], s["moderator_density_g_cm3"],
        s["moderator_temperature_K"], s["boron_ppm"], s["fuel_radius_cm"],
        s["cladding_thickness_cm"], s["pin_pitch_cm"], LATTICE_N,
        batches=batches, inactive=inactive, particles=particles, seed=cfg["seed"] + 1 + t)
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir), output=False)
    el = time.perf_counter() - t0
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        gc = {k: float(v) for k, v in extract_group_constants(lib, root_univ).items()}
        gc["k_inf"] = float(sp.keff.nominal_value)
        gc["k_inf_std"] = float(sp.keff.std_dev)
    gc["elapsed_s"] = el
    gc["state"] = s
    return gc


def run_config(cfg, smoke=False):
    n = cfg["core_n"]
    tag = f"cfg_{cfg['id']:03d}"
    rdir = RUNS_DIR / "core_campaign" / tag
    lattice_mc = (1500, 18, 6) if smoke else LATTICE_MC
    particles, batches, inactive = (2000, 20, 6) if smoke else MC_SETTINGS[n]
    lattice_n = 3 if smoke else LATTICE_N

    out = {"cfg": cfg, "lattice_mc": lattice_mc, "core_mc": [particles, batches, inactive],
           "ref_types": {}}
    for t in range(cfg["n_types"]):
        print(f"  [{tag}] reference lattice type {t} "
              f"(enr={cfg['types'][t]['enrichment_wt']:.2f}%)", flush=True)
        if smoke:
            s = type_state(cfg, t)
            model, lib, ru = build_assembly_model(
                s["fuel_temperature_K"], s["enrichment_wt"], s["moderator_density_g_cm3"],
                s["moderator_temperature_K"], s["boron_ppm"], s["fuel_radius_cm"],
                s["cladding_thickness_cm"], s["pin_pitch_cm"], lattice_n,
                batches=lattice_mc[1], inactive=lattice_mc[2], particles=lattice_mc[0],
                seed=cfg["seed"] + 1 + t)
            (rdir / f"t{t}").mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            sp_path = model.run(cwd=str(rdir / f"t{t}"), output=False)
            el = time.perf_counter() - t0
            with openmc.StatePoint(sp_path) as sp:
                lib.load_from_statepoint(sp)
                gc = {k: float(v) for k, v in extract_group_constants(lib, ru).items()}
                gc["k_inf"] = float(sp.keff.nominal_value)
                gc["k_inf_std"] = float(sp.keff.std_dev)
            gc["elapsed_s"], gc["state"] = el, s
        else:
            gc = run_reference_type(cfg, t, lattice_mc, rdir / f"t{t}")
        out["ref_types"][str(t)] = gc

    print(f"  [{tag}] core MC {n}x{n} ({particles}x{batches})", flush=True)
    model, lib, mesh, half = build_core_model(cfg, particles, batches, inactive,
                                              mesh_mgxs=True, lattice_n=lattice_n)
    (rdir / "core").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir / "core"), output=False)
    el = time.perf_counter() - t0
    with openmc.StatePoint(sp_path) as sp:
        keff = sp.keff
        tal = sp.get_tally(name="asm_fission")
        fis = tal.get_values(scores=["fission"]).reshape(n, n)
        fis_std = tal.get_values(scores=["fission"], value="std_dev").reshape(n, n)
        lib.load_from_statepoint(sp)
        mgc = mesh_group_constants(lib, mesh, n)
    out["core"] = {"k_eff": float(keff.nominal_value), "k_eff_std": float(keff.std_dev),
                   "power_map_mean1": (fis / fis.mean()).tolist(),
                   "power_rel_std": (fis_std / fis).tolist(),
                   "elapsed_s": el, "half_width_cm": float(half),
                   "mesh_group_constants": mgc}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", default=None, help="configuration index range, e.g. 0:5")
    ap.add_argument("--shard", default=None, help="i/N: run only configurations with id %% N == i (parallel workers)")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check, writes nothing permanent")
    args = ap.parse_args()

    ensure_project_dirs()
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)

    cfgs = make_configs()
    (CAMPAIGN_DIR / "configs.json").write_text(json.dumps(cfgs, indent=1))
    lo, hi = 0, len(cfgs)
    if args.only:
        a, b = args.only.split(":")
        lo, hi = int(a or 0), int(b or len(cfgs))
    print(f"{len(cfgs)} configurations defined; running [{lo}:{hi})", flush=True)

    if args.smoke:
        c = dict(cfgs[0]); c["core_n"] = 3
        res = run_config(c, smoke=True)
        k = res["core"]["k_eff"]
        print("smoke OK: k_eff", k, "power map\n", np.array(res["core"]["power_map_mean1"]).round(3))
        return

    shard_i, shard_n = (0, 1)
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    for cfg in cfgs[lo:hi]:
        if cfg["id"] % shard_n != shard_i:
            continue
        path = CAMPAIGN_DIR / f"cfg_{cfg['id']:03d}.json"
        if path.exists():
            print(f"cfg {cfg['id']:03d} exists, skipping", flush=True)
            continue
        print(f"=== cfg {cfg['id']:03d}: {cfg['core_n']}x{cfg['core_n']} {cfg['pattern']} "
              f"K={cfg['n_types']} ===", flush=True)
        t0 = time.perf_counter()
        try:
            res = run_config(cfg)
        except Exception as e:  # keep the campaign going; the failure is recorded
            print(f"  cfg {cfg['id']:03d} FAILED: {e!r}", flush=True)
            continue
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"  done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} "
              f"(±{c['k_eff_std']*1e5:.0f} pcm), core MC {c['elapsed_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
