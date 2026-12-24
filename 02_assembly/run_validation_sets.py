"""Extra OpenMC lattice data sets that turn the assembly surrogate into a defensible result.

All sets use the same assembly model and group-constant extraction as the training sweep
(run_assembly_sweep.run_case), so they are directly comparable with data/processed/assembly_groupconst_500.csv.

    noise      30 repeat-seed runs at three fixed states: a check of the Monte Carlo label noise of every
               group constant, which label_noise.py takes from the scatter of the training lattices.
    highstat   40 fresh 8-parameter LHS cases at ~8x the training statistics: a low-noise test set
               on which the surrogate error is resolved instead of being hidden by label noise.
    ood        Out-of-distribution cases: extrapolation in single parameters (hot fuel, high boron,
               voided moderator, high enrichment, wide geometry) and a different assembly DESIGN
               (9x9 lattice, other guide-tube layout). Documents the domain of validity.
    table      Classical branch-table baseline: a 3-level full grid over four state variables
               (fuel T, moderator density, moderator T, boron) at nominal geometry and enrichment
               (81 nodes), plus 30 high-statistics random test points inside the same 4-D box.

Every set appends one row per case to data/processed/<name>.csv and is resumable.

Usage:  python 02_assembly/run_validation_sets.py {noise,highstat,ood,table} [--limit N]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from openmc_api import openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, PROCESSED_DATA_DIR, ensure_project_dirs
from run_assembly_sweep import latin_hypercube, run_case

BASE_RANGES = {
    "fuel_temperature_K": (600.0, 1200.0),
    "enrichment_wt": (2.5, 5.0),
    "moderator_density_g_cm3": (0.65, 0.78),
    "moderator_temperature_K": (560.0, 600.0),
    "boron_ppm": (0.0, 1800.0),
    "fuel_radius_cm": (0.39, 0.42),
    "pin_pitch_cm": (1.24, 1.30),
    "cladding_thickness_cm": (0.05, 0.063),
}
NOMINAL = {
    "fuel_temperature_K": 900.0, "enrichment_wt": 3.75, "moderator_density_g_cm3": 0.715,
    "moderator_temperature_K": 580.0, "boron_ppm": 900.0, "fuel_radius_cm": 0.405,
    "pin_pitch_cm": 1.27, "cladding_thickness_cm": 0.0565,
}
TRAIN_MC = dict(batches=40, inactive=10, particles=16000)   # identical to the 500-case sweep


def _append(path, row):
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _done(name):
    ids = set()
    for f in PROCESSED_DATA_DIR.glob(f"{name}*.csv"):
        ids |= set(pd.read_csv(f)["case_id"].astype(str))
    return ids


SHARD = (0, 1)   # (i, N): this worker handles the pending cases with position % N == i


def _run_cases(name, cases, lattice_n=7, mc=None, extra=None, limit=None, seed0=9000):
    """cases: list of (case_id, state, extra_dict)."""
    suffix = f".shard{SHARD[0]}" if SHARD[1] > 1 else ""
    out = PROCESSED_DATA_DIR / f"{name}{suffix}.csv"
    done = _done(name)
    todo = [c for c in cases if c[0] not in done]
    todo = [c for i, c in enumerate(cases) if c[0] not in done and i % SHARD[1] == SHARD[0]]
    if limit:
        todo = todo[:limit]
    print(f"[{name}] {len(cases)} cases, {len(done)} done, running {len(todo)}", flush=True)
    for k, (cid, state, ext) in enumerate(todo):
        m = mc or TRAIN_MC
        t0 = time.perf_counter()
        try:
            row = run_case(state, lattice_n, m["batches"], m["inactive"], m["particles"],
                           seed0 + zlib.crc32(cid.encode()) % 100000, f"validation/{name}", cid)
        except Exception as e:
            print(f"  {cid} FAILED: {e!r}", flush=True)
            continue
        row.update(ext or {})
        row["batches"], row["inactive"] = m["batches"], m["inactive"]
        _append(out, row)
        print(f"  {cid} done [{time.perf_counter()-t0:.0f}s] k_inf={row['k_inf']:.5f} "
              f"(±{row['k_inf_std']*1e5:.0f} pcm)", flush=True)


# ------------------------------------------------------------------ the four sets
def set_noise(limit):
    lo = {k: v[0] + 0.1 * (v[1] - v[0]) for k, v in BASE_RANGES.items()}
    hi = {k: v[0] + 0.9 * (v[1] - v[0]) for k, v in BASE_RANGES.items()}
    mid = {k: 0.5 * (v[0] + v[1]) for k, v in BASE_RANGES.items()}
    cases = []
    for sname, st in (("lo", lo), ("mid", mid), ("hi", hi)):
        for r in range(10):
            cases.append((f"noise_{sname}_{r:02d}", dict(st), {"state_tag": sname, "rep": r}))
    _run_cases("assembly_label_noise", cases, limit=limit)


def set_highstat(limit):
    hs = dict(batches=50, inactive=10, particles=100000)
    samples = latin_hypercube(40, BASE_RANGES, seed=777)
    cases = [(f"hs_{i:03d}", s, {}) for i, s in enumerate(samples)]
    _run_cases("assembly_highstat_test", cases, mc=hs, limit=limit)


def set_ood(limit):
    cases = []
    fam = {
        "hot_fuel": {"fuel_temperature_K": (1200.0, 1800.0)},
        "high_boron": {"boron_ppm": (1800.0, 2600.0)},
        "low_density": {"moderator_density_g_cm3": (0.55, 0.65)},
        "high_enrichment": {"enrichment_wt": (5.0, 6.0)},
        "wide_geometry": {"pin_pitch_cm": (1.30, 1.36), "fuel_radius_cm": (0.42, 0.44)},
    }
    for fi, (fname, change) in enumerate(fam.items()):
        rng = {**BASE_RANGES, **change}
        for i, s in enumerate(latin_hypercube(10, rng, seed=500 + fi)):
            cases.append((f"ood_{fname}_{i:02d}", s, {"family": fname, "lattice_n": 7}))
    _run_cases("assembly_ood", [(c, s, e) for c, s, e in cases if e["lattice_n"] == 7], limit=limit)
    d9 = [(f"ood_design9x9_{i:02d}", s, {"family": "design_9x9", "lattice_n": 9})
          for i, s in enumerate(latin_hypercube(30, BASE_RANGES, seed=600))]
    _run_cases("assembly_ood", d9, lattice_n=9, limit=limit)


def set_table(limit):
    levels = {
        "fuel_temperature_K": (600.0, 900.0, 1200.0),
        "moderator_density_g_cm3": (0.65, 0.715, 0.78),
        "moderator_temperature_K": (560.0, 580.0, 600.0),
        "boron_ppm": (0.0, 900.0, 1800.0),
    }
    names = list(levels)
    node_mc = dict(batches=40, inactive=10, particles=32000)
    nodes = []
    for idx in itertools.product(range(3), repeat=len(names)):
        st = dict(NOMINAL)
        for n, i in zip(names, idx):
            st[n] = levels[n][i]
        nodes.append(("tbl_node_" + "".join(map(str, idx)), st, {"role": "node", "idx": "".join(map(str, idx))}))
    _run_cases("assembly_branch_table", nodes, mc=node_mc, limit=limit)
    rng = {n: (levels[n][0], levels[n][-1]) for n in names}
    test = []
    for i, s in enumerate(latin_hypercube(30, rng, seed=888)):
        st = dict(NOMINAL); st.update(s)
        test.append((f"tbl_test_{i:03d}", st, {"role": "test"}))
    _run_cases("assembly_branch_table", test, mc=dict(batches=40, inactive=10, particles=100000), limit=limit)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("which", choices=["noise", "highstat", "ood", "table"])
    ap.add_argument("--limit", type=int, default=None, help="run at most N pending cases (smoke test)")
    ap.add_argument("--shard", default=None, help="i/N: parallel worker, handles cases with index %% N == i")
    args = ap.parse_args()
    global SHARD
    if args.shard:
        SHARD = tuple(int(x) for x in args.shard.split("/"))
    ensure_project_dirs()
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    {"noise": set_noise, "highstat": set_highstat, "ood": set_ood, "table": set_table}[args.which](args.limit)


if __name__ == "__main__":
    main()
