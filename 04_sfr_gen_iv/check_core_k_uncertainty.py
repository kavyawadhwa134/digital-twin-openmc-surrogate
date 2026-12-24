"""Is the standard deviation OpenMC reports for k of the small cores right? Three extra runs of each core of set 2 with new seeds.

Follow-up of the limit G3 that analyze_sfr_replication.py reports as missed. The test uses only the 60 extra runs: the spread of k within a core
(40 degrees of freedom) over the reported standard deviation. All five runs per core are given as well, but the first two were the reason for the follow-up.

    python 04_sfr_gen_iv/check_core_k_uncertainty.py run c213 1      # repeat 1, 2 or 3 -> data/processed/sfr_replication/core_repeats/ (OpenMC)
    python 04_sfr_gen_iv/check_core_k_uncertainty.py summary         # -> models/sfr_core_k_uncertainty.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from label_noise import ratio_ci  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR  # noqa: E402

SETS = PROCESSED_DATA_DIR / "sfr_replication"
FIRST = PROCESSED_DATA_DIR / "sfr_mg" / "cores_campaign2"
REPEATS = SETS / "core_repeats"


def run(cid: str, rep: int) -> None:
    import run_sfr_mg_cores as rc
    from openmc_api import openmc
    from run_sfr_replication import set2
    f = REPEATS / f"{cid}_r{rep}.json"
    if f.exists():
        print("exists, skipped:", f)
        return
    cfg = dict(set2()[cid])
    cfg["seed"] += (6 + rep) * 1_000_000
    model, *_ = rc.build_core(cfg, *rc.CORE_MC[cfg["core_n"]], rc.LAT_N)
    work = RUNS_DIR / "sfr_replication" / f"rep_{cid}_{rep}"
    work.mkdir(parents=True, exist_ok=True)
    with openmc.StatePoint(model.run(cwd=str(work), output=False)) as sp:
        d = dict(id=cid, repeat=rep, seed=cfg["seed"], k_eff=float(sp.keff.nominal_value), k_eff_std=float(sp.keff.std_dev), particles=int(sp.n_particles),
                 batches=int(sp.n_batches), inactive=int(sp.n_inactive), k_generation=sp.k_generation.tolist(), openmc_version=openmc.__version__)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, f)
    shutil.rmtree(work)


def spread(k: np.ndarray, s: np.ndarray) -> dict:
    """k and reported standard deviations as [core, run]: pooled spread within cores over the rms reported value."""
    dof = k.shape[0] * (k.shape[1] - 1)
    r2 = float(np.sum((k - k.mean(1, keepdims=True)) ** 2 / np.mean(s**2, axis=1, keepdims=True)) / dof)
    return {**ratio_ci(r2, dof), "p_two_sided": float(2 * min(stats.chi2.cdf(r2 * dof, dof), stats.chi2.sf(r2 * dof, dof))),
            "spread_pcm": float(np.sqrt(np.mean(k.var(axis=1, ddof=1))) * 1e5), "reported_rms_pcm": float(np.sqrt(np.mean(s**2)) * 1e5), "runs_per_core": k.shape[1]}


def summary() -> None:
    ids = sorted(p.stem for p in FIRST.glob("c2*.json"))
    rep = [[json.loads((REPEATS / f"{c}_r{r}.json").read_text()) for r in (1, 2, 3)] for c in ids]
    two = [[json.loads((d / f"{c}.json").read_text())["core"] for d in (FIRST, SETS / "cores")] for c in ids]
    a = lambda rows, key: np.array([[x[key] for x in r] for r in rows])                                                    # noqa: E731
    k, s, k2, s2 = a(rep, "k_eff"), a(rep, "k_eff_std"), a(two, "k_eff"), a(two, "k_eff_std")
    lag = []
    for x in (np.array(d["k_generation"][d["inactive"]:]) for r in rep for d in r):
        x = x - x.mean()
        lag.append([np.sum(x[:-j] * x[j:]) / np.sum(x * x) + 1 / len(x) for j in (1, 2, 3)])                              # + 1/n: bias for uncorrelated batches
    lag, shift = np.array(lag), (k.mean(1) - k2[:, 0]) * 1e5
    out = {"ids": ids, "extra_runs": spread(k, s), "first_two_runs": spread(k2, s2), "all_five_runs_not_independent": spread(np.hstack([k2, k]), np.hstack([s2, s])),
           "batch_correlation": {"lag1_to_3": lag.mean(0).tolist(), "standard_error": (lag.std(0, ddof=1) / np.sqrt(len(lag))).tolist()},
           "extra_mean_minus_first_run_pcm": {"mean": float(shift.mean()), "expected_se": float(np.sqrt(np.sum(s2[:, 0] ** 2 + np.sum(s**2, 1) / 9)) / len(ids) * 1e5)},
           "k_eff_extra": k.tolist(), "k_eff_std_extra": s.tolist()}
    (MODEL_DIR / "sfr_core_k_uncertainty.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({x: out[x] for x in list(out)[1:6]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("core")
    r.add_argument("repeat", type=int, choices=[1, 2, 3])
    sub.add_parser("summary")
    a = ap.parse_args()
    run(a.core, a.repeat) if a.cmd == "run" else summary()


if __name__ == "__main__":
    main()
