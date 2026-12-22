"""Rerun the lattice calculations of an existing assembly data set at the SAME input states.

Used for the nuclear-data / code-version replication of the LWR paper (ENDF/B-VIII.1, OpenMC 0.15.3): the
500 training/test states of assembly_groupconst_500.csv are recomputed one by one with fresh seeds and
the original statistics, and written back in the original row order with the original case ids, so the
seed-42 train/test split of train_assembly_surrogate.py selects exactly the same cases.

The lattice model and the group-constant extraction are run_assembly_sweep.run_case, unchanged.

Usage (from the project root):
    python 02_assembly/rerun_assembly_states.py items --states data/inputs/assembly_states_500.csv > items.txt
    python 02_assembly/rerun_assembly_states.py run --states data/inputs/assembly_states_500.csv --index 17
    python 02_assembly/rerun_assembly_states.py combine --states data/inputs/assembly_states_500.csv \
        --output data/processed/assembly_groupconst_500.csv
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402
from run_assembly_sweep import run_case  # noqa: E402

STATE_COLS = ["fuel_temperature_K", "enrichment_wt", "moderator_density_g_cm3", "moderator_temperature_K",
              "boron_ppm", "fuel_radius_cm", "pin_pitch_cm", "cladding_thickness_cm"]
CASE_DIR = PROCESSED_DATA_DIR / "assembly_rerun_cases"
SEED_BASE = 700000          # fresh seeds: SEED_BASE + row index
BATCHES, INACTIVE = 40, 10  # training statistics of the original data set (particles read from the file)


def cmd_items(a):
    n = len(pd.read_csv(a.states))
    for i in range(n):
        print(f"{a.python} 02_assembly/rerun_assembly_states.py run --states {a.states} --index {i}")


def cmd_run(a):
    df = pd.read_csv(a.states)
    row = df.iloc[a.index]
    out = CASE_DIR / f"{row.case_id}.json"
    if out.exists() and not a.force:
        print(f"exists, skipped: {out}")
        return
    state = {c: float(row[c]) for c in STATE_COLS}
    res = run_case(state, int(row.lattice_n), BATCHES, INACTIVE, int(row.particles), SEED_BASE + a.index,
                   "assembly_rerun", row.case_id)
    res["seed"] = SEED_BASE + a.index
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    shutil.rmtree(RUNS_DIR / "assembly_rerun" / row.case_id, ignore_errors=True)
    print(f"{row.case_id}: k_inf {res['k_inf']:.5f} +- {res['k_inf_std']*1e5:.0f} pcm in {res['openmc_elapsed_seconds']:.0f} s")


def cmd_combine(a):
    df = pd.read_csv(a.states)
    rows, missing = [], []
    for _, r in df.iterrows():
        f = CASE_DIR / f"{r.case_id}.json"
        if not f.exists():
            missing.append(r.case_id)
            continue
        d = json.loads(f.read_text())
        for c in STATE_COLS:  # the rerun must be at the identical state
            assert abs(d[c] - r[c]) < 1e-12, (r.case_id, c)
        rows.append({k: v for k, v in d.items() if k != "seed"})
    if missing:
        raise SystemExit(f"{len(missing)} cases missing, e.g. {missing[:5]}")
    out = pd.DataFrame(rows)[list(df.columns)]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"wrote {len(out)} rows (original order and case ids) to {a.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("items"); i.add_argument("--states", required=True); i.add_argument("--python", default="python")
    r = sub.add_parser("run"); r.add_argument("--states", required=True); r.add_argument("--index", type=int, required=True)
    r.add_argument("--force", action="store_true")
    c = sub.add_parser("combine"); c.add_argument("--states", required=True); c.add_argument("--output", required=True)
    a = ap.parse_args()
    ensure_project_dirs()
    {"items": cmd_items, "run": cmd_run, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    main()
