"""High-statistics reruns of the reference lattice calculations of the core campaign.

The ML-added term of the core campaign (k_ML - k_ref) is measured against reference constants
that are themselves single Monte Carlo lattice runs; their noise (26 pcm r.m.s. in k_eff) is nearly as
large as the ML-added term (30 pcm r.m.s.), so the surrogate's own contribution is unresolved.
This script reruns every reference lattice of the 35 campaign configurations (93 lattices) with
10x the active histories and an independent seed, so the comparison can be repeated against
references whose noise is ~sqrt(10) smaller. Nothing is refitted or tuned: the surrogate, the
configurations and the lattice model are unchanged (run_core_campaign.run_reference_type is
reused as is; only the statistics and the seed differ).

One item = one (configuration, assembly type); results are written atomically to
data/processed/core_campaign_hs/<stats>/cfg_XXX_tT.json and an existing result is skipped, so
items are resumable.

Usage (from the project root):
    python 03_core_closure/run_campaign_refs_highstat.py items > items.txt    # one command per lattice
    python 03_core_closure/run_campaign_refs_highstat.py run --cfg 0 --type 1  # one lattice, 10x stats
    python 03_core_closure/run_campaign_refs_highstat.py gate                  # original stats+seed of
        cfg 0 type 0 on this machine, compared with the stored reference (exit 1 if > 3 combined sigma)
    python 03_core_closure/run_campaign_refs_highstat.py run --cfg 0 --type 0 --stats smoke   # code-path test
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import openmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402
from run_core_campaign import CAMPAIGN_DIR, LATTICE_MC, run_reference_type  # noqa: E402

OUT_ROOT = PROCESSED_DATA_DIR / "core_campaign_hs"
# (particles, batches, inactive). Original references: 50,000 x 60 (15 inactive) = 2.25e6 active
# histories. High statistics: 250,000 x 105 (15 inactive) = 2.25e7 active histories (10x).
STATS = {"hs": (250000, 105, 15), "orig": LATTICE_MC, "smoke": (1500, 18, 6)}
HS_SEED_BASE = 900000  # independent of the original seeds (1000 + 17 i + 1 + t)
CONSTANTS = ["D1", "D2", "Sa1", "Sa2", "Sf1", "Sf2", "Ss1to1", "Ss1to2", "Ss2to1", "Ss2to2",
             "nuSf1", "nuSf2", "k_inf"]


# Where the configuration files are read from; --cfg-dir overrides it (e.g. the original campaign's files when
# the references are recomputed in a separate project root with another nuclear-data library).
CFG_DIR = CAMPAIGN_DIR


def load_cfg(cid: int) -> dict:
    return json.loads((CFG_DIR / f"cfg_{cid:03d}.json").read_text())


def out_path(stats: str, cid: int, t: int) -> Path:
    return OUT_ROOT / stats / f"cfg_{cid:03d}_t{t}.json"


def run_one(cid: int, t: int, stats: str, original_seed: bool = False, keep_run: bool = False) -> dict:
    rec = load_cfg(cid)
    cfg = dict(rec["cfg"])
    if not original_seed:
        cfg["seed"] = HS_SEED_BASE + 10 * cid  # run_reference_type uses seed + 1 + t
    rdir = RUNS_DIR / "core_campaign_hs" / stats / f"cfg_{cid:03d}" / f"t{t}"
    if rdir.exists():
        shutil.rmtree(rdir)
    gc = run_reference_type(cfg, t, STATS[stats], rdir)
    gc.update({"cfg_id": cid, "type": t, "stats_name": stats, "lattice_mc": list(STATS[stats]),
               "seed": cfg["seed"] + 1 + t, "openmc_version": openmc.__version__,
               "cross_sections": str(openmc.config.get("cross_sections", os.environ.get("OPENMC_CROSS_SECTIONS", ""))),
               "host": platform.node()})
    if not keep_run:
        shutil.rmtree(rdir, ignore_errors=True)  # results are in the JSON; statepoints are large
    return gc


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def cmd_items(args) -> None:
    py = args.python
    extra = f" --cfg-dir {args.cfg_dir}" if args.cfg_dir else ""
    for f in sorted(CFG_DIR.glob("cfg_*.json")):
        rec = json.loads(f.read_text())
        cid = rec["cfg"]["id"]
        for t in sorted(int(k) for k in rec["ref_types"]):
            print(f"{py} 03_core_closure/run_campaign_refs_highstat.py{extra} run --cfg {cid} --type {t}")


def cmd_run(args) -> None:
    p = out_path(args.stats, args.cfg, args.type)
    if p.exists() and not args.force:
        print(f"exists, skipped: {p}")
        return
    gc = run_one(args.cfg, args.type, args.stats, keep_run=args.keep_run)
    write_atomic(p, gc)
    print(f"cfg {args.cfg} t{args.type} [{args.stats}] k_inf {gc['k_inf']:.5f} +- {gc['k_inf_std']*1e5:.0f} pcm "
          f"in {gc['elapsed_s']:.0f} s -> {p}")


def cmd_gate(args) -> None:
    """Rerun cfg 0 type 0 with the ORIGINAL statistics and seed and compare with the stored reference.
    Different OpenMC builds do not reproduce bit for bit, so the test is statistical."""
    stored = load_cfg(0)["ref_types"]["0"]
    gc = run_one(0, 0, "orig", original_seed=True)
    write_atomic(OUT_ROOT / "gate" / "cfg_000_t0.json", gc)
    sig = np.hypot(stored["k_inf_std"], gc["k_inf_std"])
    dk = gc["k_inf"] - stored["k_inf"]
    rel = {c: (gc[c] - stored[c]) / stored[c] for c in CONSTANTS if c in stored and stored[c] != 0}
    print(f"gate: k_inf here {gc['k_inf']:.5f} +- {gc['k_inf_std']*1e5:.0f}, stored {stored['k_inf']:.5f} "
          f"+- {stored['k_inf_std']*1e5:.0f} pcm; diff {dk*1e5:+.0f} pcm = {dk/sig:+.2f} combined sigma; "
          f"OpenMC {gc['openmc_version']}, {gc['elapsed_s']:.0f} s")
    print("gate: relative constant differences (%): " + ", ".join(f"{c} {100*v:+.3f}" for c, v in rel.items()))
    # Single-run noise of the constants is <= ~0.2 % (1 sigma), so 1 % on a difference of two runs is
    # > 3 sigma; the tiny upscatter Ss2to1 (~2 % noise) is reported but not gated.
    if abs(dk) > 3 * sig or max(abs(v) for c, v in rel.items() if c not in ("Ss2to1", "k_inf")) > 0.01:
        print("GATE FAILED")
        sys.exit(1)
    print("GATE PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cfg-dir", default=None, help="read cfg_XXX.json from here instead of the campaign directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("items"); a.add_argument("--python", default="python")
    r = sub.add_parser("run")
    r.add_argument("--cfg", type=int, required=True); r.add_argument("--type", type=int, required=True)
    r.add_argument("--stats", choices=sorted(STATS), default="hs")
    r.add_argument("--force", action="store_true"); r.add_argument("--keep-run", action="store_true")
    sub.add_parser("gate")
    args = ap.parse_args()
    global CFG_DIR
    if args.cfg_dir:
        CFG_DIR = Path(args.cfg_dir)
    ensure_project_dirs()
    {"items": cmd_items, "run": cmd_run, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
