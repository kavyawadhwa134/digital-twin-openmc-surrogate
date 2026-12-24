"""Repeat the Monte Carlo runs behind the main SFR results with new random seeds and new training sets.

    train   second training set of surrogate S3: 640 lattices of a new Latin hypercube, 24,000 x 40 (10)
    small   second training set of surrogate S2: 200 lattices of a new Latin hypercube, 6,000 x 40 (10)
    hs      the 50 fuel types of core set 2 at ten times the histories of the published references
    core    the 20 cores of set 2: core, references and reflector supercells
    full    MOX-1 (m01) and VTR-1 (v01), core with references and supercells; meant for one threaded process

Models, statistics and tallies are those of the original scripts; only the seeds, and the states of the training sets, are new.
One item is one lattice or one core. A finished item is skipped, so items can be spread over many serial processes.

    python 04_sfr_gen_iv/run_sfr_replication.py items            # one item per line, longest first (without full)
    python 04_sfr_gen_iv/run_sfr_replication.py run core c213    # one item -> data/processed/sfr_replication/runs/
    python 04_sfr_gen_iv/run_sfr_replication.py combine          # -> sfr_mg/sweep_r2.shard0.csv, sweep_r3.shard0.csv,
                                                                 #    sfr_replication/cores/, refs_hs/, full/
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
from project_config import PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402
import run_sfr_mg_cores as rc  # noqa: E402
import run_sfr_mg_sweep as sw  # noqa: E402
from run_assembly_sweep import latin_hypercube  # noqa: E402

OUT = PROCESSED_DATA_DIR / "sfr_replication"
WORK = RUNS_DIR / "sfr_replication"
HS_MC = dict(particles=200000, batches=70, inactive=15)                 # as run_fullcore_refs.py
SETS = {"train": dict(n=640, design=8031, seed=5_000_001, scale=4, tag="r3"), "small": dict(n=200, design=8027, seed=6_000_001, scale=1, tag="r2")}
CORE_SHIFT, REF_SHIFT, HS_SEED = 2_000_000, 3_000_000, 4_000_000


def set2() -> dict:
    return {c["id"]: c for c in json.loads((sw.OUT_DIR / "campaign2_configs.json").read_text())["configs"]}


def items() -> list:
    c = set2()
    return ([f"hs {i} {t}" for i, d in c.items() for t in range(len(d["types"]))]
            + [f"core {i}" for i in sorted(c, key=lambda i: (-c[i]["core_n"], -c[i]["refl"]))]
            + [f"{k} {i}" for k in ("train", "small") for i in range(SETS[k]["n"])])


def shifted(module, attribute="run_lattice"):
    """The module's lattice run with new seeds; the original scripts fix the seeds of their references inside."""
    original = getattr(module, attribute)

    def run(*a, **k):
        k["seed"] += REF_SHIFT
        return original(*a, **k)
    setattr(module, attribute, run)


def run(kind: str, a: list) -> None:
    name = "_".join([kind, *(x.zfill(4) if x.isdigit() and kind in SETS else x for x in a)])
    f = OUT / "runs" / f"{name}.json"
    if f.exists():
        print("exists, skipped:", f)
        return
    if kind in SETS:
        s, i = SETS[kind], int(a[0])
        state = list(latin_hypercube(s["n"], sw.RANGES, s["design"]))[i]
        d = sw.run_lattice(state, seed=s["seed"] + i, rdir=WORK / name, **{**sw.TRAIN_MC, "particles": sw.TRAIN_MC["particles"] * s["scale"]})
        d["case_id"] = f"sfrmg_{s['tag']}_{i + 1:04d}"
    elif kind == "hs":
        cfg, t = set2()[a[0]], int(a[1])
        d = sw.run_lattice(rc.type_state(cfg, t), seed=HS_SEED + 10 * int(a[0][1:]) + t, rdir=WORK / name, **HS_MC)
    elif kind == "core":
        rc.RUNS_DIR = WORK / name
        shifted(rc)
        cfg = dict(set2()[a[0]])
        d = rc.run_config({**cfg, "seed": cfg["seed"] + CORE_SHIFT})
    else:
        if a[0][0] == "m":
            import run_sfr_mg_fullcore as m
            work = m.run_fullcore
        else:
            import run_vtr_cores as m
            work = m.run_core
        m.RUNS_DIR = WORK / name
        shifted(m)
        cfg = next(c for c in json.loads(m.CONFIG_FILE.read_text())["configs"] if c["id"] == a[0])
        d = work({**cfg, "seed": cfg["seed"] + CORE_SHIFT})
    d.update(openmc_version=openmc.__version__, library=Path(str(openmc.config["cross_sections"])).parent.name)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, f)
    shutil.rmtree(WORK / name, ignore_errors=True)                       # only this item: others may still be running
    print("done", name, "k", d.get("k_inf") or d["core"]["k_eff"])


def combine(runs: Path) -> None:
    load = lambda k: {f.stem.split("_", 1)[1]: json.loads(f.read_text()) for f in sorted(runs.glob(f"{k}_*.json"))}  # noqa: E731
    got, c = {k: load(k) for k in ("train", "small", "hs", "core", "full")}, set2()
    assert [len(got[k]) for k in got] == [640, 200, sum(len(d["types"]) for d in c.values()), len(c), 2], {k: len(v) for k, v in got.items()}
    versions = {(d["openmc_version"], d["library"]) for v in got.values() for d in v.values()}
    assert len(versions) == 1, versions
    for k, s in SETS.items():
        first = pd.read_csv(next(sw.OUT_DIR.glob("sweep_v3.shard0.csv")), nrows=1).columns
        t = pd.DataFrame(list(got[k].values())).sort_values("case_id")
        t[[x for x in first if x in t.columns]].to_csv(sw.OUT_DIR / f"sweep_{s['tag']}.shard0.csv", index=False)
    for k, sub in (("hs", "refs_hs"), ("core", "cores"), ("full", "full")):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for n, d in got[k].items():
            (OUT / sub / (n.replace("_", "_t") + ".json" if k == "hs" else f"{n}.json")).write_text(json.dumps(d))
    print("combined", {k: len(v) for k, v in got.items()}, versions)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    r = sub.add_parser("run")
    r.add_argument("kind", choices=["train", "small", "hs", "core", "full"])
    r.add_argument("args", nargs="+")
    c = sub.add_parser("combine")
    c.add_argument("--runs", type=Path, default=OUT / "runs")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.cmd == "items":
        print("\n".join(items()))
    elif a.cmd == "combine":
        combine(a.runs)
    else:
        sw._set_xs()
        run(a.kind, a.args)


if __name__ == "__main__":
    main()
