"""Repeat parts of the LWR study with new random seeds and a second training set (LWR paper, appendix on the repetition).

    rep     60 repeat-seed lattices: 20 seeds at each of the three states of run_validation_sets.py noise
    train   a second set of 500 lattices at new Latin-hypercube states (design seed 8000), training statistics
    core    12 of the 35 campaign colorsets (ids 0, 3, ..., 33): core Monte Carlo, mesh constants, single-run references
    hs      the 33 high-statistics reference lattices of those 12 colorsets

Models, statistics and tallies are those of the original scripts; only the seeds, and the states of the training set, are new.
One item is one lattice or one colorset, so the items can be spread over many cores; a finished item is skipped.

    python 03_core_closure/run_replication.py items > items.txt        # one item per line, longest first
    python 03_core_closure/run_replication.py run hs 3 0               # one item -> data/processed/replication/runs/
    python 03_core_closure/run_replication.py combine [--runs DIR]     # -> data/processed/assembly_groupconst_500_set2.csv,
                                                                       #    assembly_label_noise_set2.csv, replication/core_campaign/,
                                                                       #    replication/core_campaign_hs/
The published runs used the OpenMC 0.15.3 release and ENDF/B-VIII.0, one serial process per core (34 core-hours).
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
from openmc_api import openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402
from run_assembly_sweep import latin_hypercube, run_case  # noqa: E402
from run_validation_sets import BASE_RANGES, TRAIN_MC  # noqa: E402

OUT = PROCESSED_DATA_DIR / "replication"
CORES, N_REP, N_TRAIN = list(range(0, 35, 3)), 20, 500
STATES = {s: {k: lo + f * (hi - lo) for k, (lo, hi) in BASE_RANGES.items()} for s, f in (("lo", 0.1), ("mid", 0.5), ("hi", 0.9))}
HS_MC = (250000, 105, 15)
# new seeds: repeats 3,000,000 + 1000 state + run; cores 2,000,000 + original; HS references 4,000,000 + original; training 5,000,001 + case
SEED = {"rep": 3_000_000, "core": 2_000_000, "hs": 4_000_000, "train": 5_000_001}


def configs():
    from run_core_campaign import make_configs                       # needs OpenMC
    return make_configs()


def items() -> list:
    c = configs()
    return ([f"hs {i} {t}" for i in CORES for t in range(c[i]["n_types"])]
            + [f"core {i}" for i in sorted(CORES, key=lambda i: -c[i]["core_n"])]
            + [f"rep {s} {r}" for s in STATES for r in range(N_REP)] + [f"train {i}" for i in range(N_TRAIN)])


def run(kind: str, a: list) -> None:
    name = "_".join([kind, *(x.zfill(3) if x.isdigit() else x for x in a)])
    f = OUT / "runs" / f"{name}.json"
    if f.exists():
        print("exists, skipped:", f)
        return
    mc, work = (7, TRAIN_MC["batches"], TRAIN_MC["inactive"], TRAIN_MC["particles"]), f"replication/{kind}"
    if kind == "rep":
        seed = SEED["rep"] + 1000 * list(STATES).index(a[0]) + int(a[1])
        d = run_case(STATES[a[0]], *mc, seed, work, name)
        d.update(seed=seed, state_tag=a[0], rep=int(a[1]))
    elif kind == "train":
        i = int(a[0])
        d = run_case(list(latin_hypercube(N_TRAIN, BASE_RANGES, 8000))[i], *mc, SEED["train"] + i, work, f"asm_{i + 1:04d}")
        d.update(seed=SEED["train"] + i)
    else:
        import run_core_campaign as rc
        rc.RUNS_DIR = RUNS_DIR / "replication" / kind                 # never touch the run folders of the original campaign
        cfg = dict(configs()[int(a[0])])
        cfg["seed"] += SEED[kind]
        if kind == "core":
            d = rc.run_config(cfg)
        else:
            t = int(a[1])
            d = rc.run_reference_type(cfg, t, HS_MC, rc.RUNS_DIR / name)
            d.update(cfg_id=cfg["id"], type=t, seed=cfg["seed"] + 1 + t)
        own = rc.RUNS_DIR / (f"core_campaign/cfg_{cfg['id']:03d}" if kind == "core" else name)
    d.update(openmc_version=openmc.__version__, library=Path(str(openmc.config["cross_sections"])).parent.name)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, f)
    if kind in ("core", "hs"):
        shutil.rmtree(own, ignore_errors=True)                        # only this item: others may still be running
    print("done", name)


def combine(runs: Path) -> None:
    load = lambda k: [json.loads(f.read_text()) for f in sorted(runs.glob(f"{k}_*.json"))]  # noqa: E731
    first = pd.read_csv(PROCESSED_DATA_DIR / "assembly_groupconst_500.csv", nrows=1)
    train, rep, core, hs = (load(k) for k in ("train", "rep", "core", "hs"))
    assert (len(train), len(rep), len(core)) == (N_TRAIN, 3 * N_REP, len(CORES)), "items missing"
    assert len(hs) == sum(d["cfg"]["n_types"] for d in core), "high-statistics lattices missing"
    versions = {(d["openmc_version"], d["library"]) for d in train + rep + core + hs}
    assert len(versions) == 1, versions
    pd.DataFrame(train)[[*first.columns, "seed"]].to_csv(PROCESSED_DATA_DIR / "assembly_groupconst_500_set2.csv", index=False)
    rep.sort(key=lambda d: (list(STATES).index(d["state_tag"]), d["rep"]))
    r = pd.DataFrame(rep).assign(batches=TRAIN_MC["batches"], inactive=TRAIN_MC["inactive"])
    r[[*first.columns, "state_tag", "rep", "batches", "inactive", "seed"]].to_csv(PROCESSED_DATA_DIR / "assembly_label_noise_set2.csv", index=False)
    for sub in ("core_campaign", "core_campaign_hs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for d in core:
        (OUT / "core_campaign" / f"cfg_{d['cfg']['id']:03d}.json").write_text(json.dumps(d, indent=1))
    for d in hs:
        (OUT / "core_campaign_hs" / f"cfg_{d['cfg_id']:03d}_t{d['type']}.json").write_text(json.dumps(d, indent=1))
    print(f"combined {len(train)} training lattices, {len(rep)} repeats, {len(core)} colorsets, {len(hs)} HS lattices; {versions}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    r = sub.add_parser("run")
    r.add_argument("kind", choices=["rep", "train", "core", "hs"])
    r.add_argument("args", nargs="+")
    c = sub.add_parser("combine")
    c.add_argument("--runs", type=Path, default=OUT / "runs")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.cmd == "combine":
        combine(a.runs)
        return
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    print("\n".join(items())) if a.cmd == "items" else run(a.kind, a.args)


if __name__ == "__main__":
    main()
