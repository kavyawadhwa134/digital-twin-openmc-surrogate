"""SFR multigroup core CAMPAIGN: 20 randomly generated cores, a fresh test set for the six-group two-step pipeline.

Extends the 4-core pilot (run_sfr_mg_cores.py, kept unchanged; its results are frozen in
backups/sfr_mg_pilot_4core_2112) to a distribution. The v2 surrogate pool was chosen after a test-set look at the
pilot, so these cores are the untouched test: configurations are generated ONCE from a fixed seed, written to
data/processed/sfr_mg/campaign_configs.json BEFORE any run, and not edited afterwards.

Generator (fuel types drawn inside the surrogate's training box; coolant temperature, pin radius, clad thickness
and pitch are the pilot's fixed values; 2-3 fuel types per core, Pu fractions at least 0.03 apart):
    6 x 3x3 colorsets, reflective x-y        6 x 4x4 colorsets, reflective x-y
    4 x 4x4 cores, one steel-sodium reflector ring, vacuum   (2 zoned, 2 random)
    4 x 5x5 cores, one steel-sodium reflector ring, vacuum   (2 zoned, 2 random)
Per core the measurement is identical to the pilot (run_sfr_mg_cores.run_config): direct MC k_eff and node
fission map, reference lattice constants per fuel type, supercell reflector constants, mesh-homogenised constants.

Modes:
    generate                       write campaign_configs.json (refuses to overwrite unless --force)
    run --task i/N                 run configs with index % N == i (Slurm array: N = 20, one core per task, serial)
    --set 2                        fresh 20-core test set for the v3 surrogate (c201-c220, cores_campaign2/)
    run --task i/N --smoke         tiny statistics, 3x3 pins per assembly; checks the plumbing only
Resumable: one JSON per core in data/processed/sfr_mg/cores_campaign/.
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
from project_config import DEFAULT_CROSS_SECTIONS, ensure_project_dirs
from run_sfr_mg_cores import run_config
from run_sfr_mg_sweep import OUT_DIR

CAMPAIGN_DIR = OUT_DIR / "cores_campaign"
CONFIG_FILE = OUT_DIR / "campaign_configs.json"
GEN_SEED = 20261221
# set 1: first campaign (seen). set 2: fresh test set for the v3 surrogate, generated 22 Dec 2026 before any run.
SETS = {"1": dict(dir=CAMPAIGN_DIR, cfg=CONFIG_FILE, gen_seed=GEN_SEED, id_base=101, seed_base=5000),
        "2": dict(dir=OUT_DIR / "cores_campaign2", cfg=OUT_DIR / "campaign2_configs.json", gen_seed=20261222,
                  id_base=201, seed_base=6000)}
FAMILIES = [(3, 0, "reflective", 6), (4, 0, "reflective", 6), (4, 1, "reflected", 4), (5, 1, "reflected", 4)]
DRAW = {"pu_fraction": (0.16, 0.29), "fuel_temperature_K": (700.0, 1400.0), "sodium_density_g_cm3": (0.77, 0.93)}
MIN_PU_GAP = 0.03


def draw_types(rng, k):
    while True:
        ts = [{"pu_fraction": round(float(rng.uniform(*DRAW["pu_fraction"])), 3),
               "fuel_temperature_K": round(float(rng.uniform(*DRAW["fuel_temperature_K"])), 0),
               "sodium_density_g_cm3": round(float(rng.uniform(*DRAW["sodium_density_g_cm3"])), 3)} for _ in range(k)]
        pu = sorted(t["pu_fraction"] for t in ts)
        if all(b - a >= MIN_PU_GAP for a, b in zip(pu, pu[1:])):
            return ts


def random_layout(rng, n, k):
    while True:
        lay = rng.integers(0, k, size=(n, n))
        if len(set(lay.ravel().tolist())) == k:
            return lay.tolist()


def zoned_layout(rng, n, k):
    """Type 0 inside (all but the outer ring of the core), types 1..k-1 mixed on the outer ring."""
    while True:
        lay = np.zeros((n, n), int)
        ring = [(j, i) for j in range(n) for i in range(n) if j in (0, n - 1) or i in (0, n - 1)]
        for j, i in ring:
            lay[j, i] = rng.integers(1, k)
        if len(set(lay.ravel().tolist())) == k:
            return lay.tolist()


def generate(gen_seed=GEN_SEED, id_base=101, seed_base=5000):
    rng = np.random.default_rng(gen_seed)
    cfgs = []
    for n, refl, bc, count in FAMILIES:
        for m in range(count):
            k = int(rng.choice([2, 3]))
            zoned = bool(refl) and m < count // 2
            idx = len(cfgs)
            cfgs.append({"id": f"c{id_base + idx}", "core_n": n, "refl": refl, "family": f"{n}x{n}_{bc}",
                         "layout_kind": "zoned" if zoned else ("random" if k > 1 else "uniform"),
                         "types": draw_types(rng, k),
                         "layout": zoned_layout(rng, n, k) if zoned else random_layout(rng, n, k),
                         "seed": seed_base + idx})
    return cfgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["generate", "run"])
    ap.add_argument("--task", default="0/1", help="i/N: run configs with index %% N == i")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", default="1", choices=sorted(SETS), help="1: first campaign; 2: fresh v3 test set")
    a = ap.parse_args()
    S = SETS[a.set]
    config_file, campaign_dir = S["cfg"], S["dir"]
    ensure_project_dirs()
    if a.mode == "generate":
        if config_file.exists() and not a.force:
            sys.exit(f"{config_file} exists; the campaign is pre-registered. Use --force only on purpose.")
        cfgs = generate(S["gen_seed"], S["id_base"], S["seed_base"])
        config_file.write_text(json.dumps({"gen_seed": S["gen_seed"], "configs": cfgs}, indent=1))
        for c in cfgs:
            print(c["id"], c["family"], c["layout_kind"], [t["pu_fraction"] for t in c["types"]])
        return
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    cfgs = json.loads(config_file.read_text())["configs"]
    i, N = (int(x) for x in a.task.split("/"))
    campaign_dir.mkdir(parents=True, exist_ok=True)
    for idx, cfg in enumerate(cfgs):
        if idx % N != i:
            continue
        path = campaign_dir / f"{cfg['id']}.json"
        if a.smoke:
            res = run_config(cfg, smoke=True)
            print(f"smoke {cfg['id']}: k_eff {res['core']['k_eff']:.5f}", flush=True)
            continue
        if path.exists():
            print(f"{cfg['id']} exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        res = run_config(cfg)
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"{cfg['id']} done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} +-{c['k_eff_std']*1e5:.0f} pcm",
              flush=True)


if __name__ == "__main__":
    main()
