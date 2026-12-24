"""SFR (MOX) FULL-SIZE cores for the six-group two-step pipeline: the same square MOX assemblies, a large core.

The campaign cores (run_sfr_mg_campaign.py) are 3x3 to 5x5 assemblies. These two cores are 15x15 fuel assemblies
(214 cm) plus one steel-sodium reflector ring (243 cm across), vacuum outside, so the spatial and environment terms
and the ML-added term are measured at full-core size with the frozen v3 surrogate (no new lattice data needed).
Configurations are generated ONCE from a fixed seed and written to data/processed/sfr_mg/fullcore_configs.json
before any run (pre-registered, as the campaign sets); the analysis is analyze_sfr_mg_cores.py --cores-dir.

    m01  three radial Pu zones (0.19 / 0.23 / 0.27), fuel hotter inside             (fixed by hand)
    m02  four drawn types: inner zone, middle zone mixed at random, outer zone        (drawn, seed 20261223)

Per core the measurement is the campaign's (run_sfr_mg_cores.py): reference lattice constants per fuel type,
1-D supercell reflector constants, direct MC k_eff, node fission map and mesh-homogenised constants. Differences
for the large core: larger MC population, 200 inactive batches, and a Shannon-entropy mesh written to the JSON so
fission-source convergence can be checked (dominance ratio is high in a 2.4 m fast core).

Threads: one process per core, OMP_NUM_THREADS = all physical cores of the node, no pinning (owner's rule).
    python 04_sfr_gen_iv/run_sfr_mg_fullcore.py generate
    python 04_sfr_gen_iv/run_sfr_mg_fullcore.py run [--only m01] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from openmc_api import openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, RUNS_DIR, ensure_project_dirs
from run_sfr_mg_cores import (GLOBAL, LATTICE_MC, LAT_N, SUPERCELL_MC, as_lists, build_core, build_supercell,
                              periphery_type, type_state)
from run_sfr_mg_campaign import DRAW, draw_types
from run_sfr_mg_sweep import G, OUT_DIR, mg_constants, run_lattice

FULL_DIR = OUT_DIR / "cores_fullcore"
CONFIG_FILE = OUT_DIR / "fullcore_configs.json"
GEN_SEED = 20261223
N_CORE = 15
CORE_MC = (200000, 600, 200)          # particles, batches, inactive (1.2e8 histories)


def zone_of(j, i, n=N_CORE):
    r = np.hypot(j - (n - 1) / 2.0, i - (n - 1) / 2.0)
    return 0 if r < 4.0 else (1 if r < 6.0 else 2)


def generate():
    rng = np.random.default_rng(GEN_SEED)
    m01_types = [{"pu_fraction": 0.19, "fuel_temperature_K": 1250.0, "sodium_density_g_cm3": 0.86},
                 {"pu_fraction": 0.23, "fuel_temperature_K": 1100.0, "sodium_density_g_cm3": 0.86},
                 {"pu_fraction": 0.27, "fuel_temperature_K": 950.0, "sodium_density_g_cm3": 0.87}]
    m01_layout = [[zone_of(j, i) for i in range(N_CORE)] for j in range(N_CORE)]
    types = sorted(draw_types(rng, 4), key=lambda t: t["pu_fraction"])      # low Pu inside, high Pu outside
    m02_layout = []
    for j in range(N_CORE):
        row = []
        for i in range(N_CORE):
            z = zone_of(j, i)
            row.append(0 if z == 0 else (int(rng.integers(1, 3)) if z == 1 else 3))
        m02_layout.append(row)
    return [{"id": "m01", "core_n": N_CORE, "refl": 1, "family": "15x15_reflected", "layout_kind": "zoned3",
             "types": m01_types, "layout": m01_layout, "seed": 7101},
            {"id": "m02", "core_n": N_CORE, "refl": 1, "family": "15x15_reflected", "layout_kind": "zoned_mixed",
             "types": types, "layout": m02_layout, "seed": 7102}]


def run_fullcore(cfg, smoke=False):
    tag = cfg["id"]
    rdir = RUNS_DIR / "sfr_mg_fullcore" / tag
    lat_n = 3 if smoke else LAT_N
    out = {"cfg": cfg, "global": GLOBAL, "lat_n": lat_n, "groups": G, "ref_types": {}}
    lmc = dict(particles=2000, batches=20, inactive=5) if smoke else LATTICE_MC
    for t in range(len(cfg["types"])):
        print(f"  [{tag}] reference lattice type {t}", flush=True)
        out["ref_types"][str(t)] = run_lattice(type_state(cfg, t), seed=41000 + 10 * int(tag[1:]) + t,
                                               rdir=rdir / f"t{t}", **lmc)
    tp = periphery_type(cfg)
    sp_, sb, si = (3000, 20, 5) if smoke else SUPERCELL_MC
    print(f"  [{tag}] reflector supercell (fuel type {tp})", flush=True)
    model, lib, mesh = build_supercell(cfg, tp, sp_, sb, si, lat_n)
    (rdir / "supercell").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir / "supercell"), output=False)
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        out["reflector"] = {"fuel_type": tp, "nodes": as_lists(mg_constants(lib, mesh)),
                            "elapsed_s": time.perf_counter() - t0}

    particles, batches, inactive = (4000, 30, 10) if smoke else CORE_MC
    print(f"  [{tag}] core MC ({particles} x {batches}, {inactive} inactive)", flush=True)
    model, lib, mesh, nt = build_core(cfg, particles, batches, inactive, lat_n)
    half = cfg["core_n"] * lat_n * GLOBAL["pin_pitch_cm"] / 2.0
    emesh = openmc.RegularMesh()
    emesh.dimension, emesh.lower_left, emesh.upper_right = [15, 15], [-half, -half], [half, half]
    model.settings.entropy_mesh = emesh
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
        entropy = np.asarray(sp.entropy, float).tolist()
    out["core"] = {"k_eff": float(keff.nominal_value), "k_eff_std": float(keff.std_dev), "fission_map": fis.tolist(),
                   "fission_rel_std": np.where(fis > 0, fstd / np.where(fis > 0, fis, 1), 0).tolist(),
                   "mesh_nodes": mesh_nodes, "n_nodes": nt, "elapsed_s": el, "mc": [particles, batches, inactive],
                   "entropy": entropy, "threads": os.environ.get("OMP_NUM_THREADS")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["generate", "run"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.mode == "generate":
        if CONFIG_FILE.exists() and not a.force:
            sys.exit(f"{CONFIG_FILE} exists; the full cores are pre-registered. Use --force only on purpose.")
        cfgs = generate()
        CONFIG_FILE.write_text(json.dumps({"gen_seed": GEN_SEED, "draw": DRAW, "configs": cfgs}, indent=1))
        for c in cfgs:
            lay = np.array(c["layout"])
            print(c["id"], c["layout_kind"], [t["pu_fraction"] for t in c["types"]],
                  "assemblies per type:", np.bincount(lay.ravel()).tolist())
        return
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = json.loads(CONFIG_FILE.read_text())["configs"]
    for cfg in cfgs:
        if a.only and cfg["id"] not in a.only.split(","):
            continue
        if a.smoke:
            t0 = time.perf_counter()
            res = run_fullcore(cfg, smoke=True)
            print(f"smoke {cfg['id']}: k_eff {res['core']['k_eff']:.5f} ({time.perf_counter()-t0:.0f}s), "
                  f"entropy last 5 {np.round(res['core']['entropy'][-5:], 3)}", flush=True)
            continue
        path = FULL_DIR / f"{cfg['id']}.json"
        if path.exists():
            print(f"{cfg['id']} exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        res = run_fullcore(cfg)
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"{cfg['id']} done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} +-{c['k_eff_std']*1e5:.0f} pcm "
              f"(core MC {c['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
