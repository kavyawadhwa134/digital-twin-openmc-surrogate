"""Paired comparison of routes to k_inf, including the stronger direct baseline (LWR paper, review response).

Routes, all fitted on the same 375 training cases (no refitting choices are made here):
    composite   k_inf from the CV-selected constant surrogates (AssemblyUQ), (n,xn)-consistent removal
    quad        direct quadratic-ridge regression of k_inf (the pre-specified direct model)
    gp_het      direct ARD Matern-5/2 GP with each case's Monte Carlo variance as fixed noise
                (post-hoc: the best direct model of surrogate_variants.py on the high-statistics set)
    gp_white    direct ARD Matern-5/2 GP with a learned homoscedastic noise term

Evaluated on the 40-case high-statistics set (paired bootstrap of MAE differences, 95 % intervals) and on the six
extrapolation families of run_validation_sets.py ood. The high-statistics set has been seen before
(surrogate_variants.py), so every number here is a post-hoc comparison, not a model choice.

    python 02_assembly/compare_kinf_routes.py        # -> models/kinf_routes_paired.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from analyze_core_campaign import xn_excess_from_training  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR  # noqa: E402
from surrogate_uq import INPUTS, AssemblyUQ, load_split  # noqa: E402
from surrogate_variants import fit_variant, kinf_formula  # noqa: E402

N_BOOT = 10000
DIRECT = ["quad", "gp_het", "gp_white"]
KEYS6 = ("Sa1", "Sa2", "Ss1to2", "Ss2to1", "nuSf1", "nuSf2")


def predict_all(models, uq, xbar, d):
    X = d[INPUTS].values.astype(float)
    out = {v: models[v].predict(X) for v in DIRECT}
    p = uq.predict(d[INPUTS].to_dict("records"))
    out["composite"] = kinf_formula({k: np.asarray(p[k]) for k in KEYS6}, xbar)
    return {k: (np.asarray(v) - d["k_inf"].values) * 1e5 for k, v in out.items()}


def five_family_mean(fam):
    """Mean MAE of every route over the five families outside the training box (the 9x9 design is not one of them)."""
    f5 = [f for f in fam if f != "design_9x9"]
    assert len(f5) == 5
    return {k: float(np.mean([fam[f][k]["mae_pcm"] for f in f5])) for k in [*DIRECT, "composite"]}


def main():
    tr, _ = load_split()
    hs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(PROCESSED_DATA_DIR / "assembly_highstat_test*.csv")))],
                   ignore_index=True)
    ood = pd.read_csv(PROCESSED_DATA_DIR / "assembly_ood.csv")
    xbar, _ = xn_excess_from_training()
    X, y, nv = tr[INPUTS].values.astype(float), tr["k_inf"].values.astype(float), tr["k_inf_std"].values ** 2
    models = {v: fit_variant(v, X, y, nv) for v in DIRECT}
    uq = AssemblyUQ()

    out = {"n_train": len(tr), "n_highstat": len(hs), "xn_excess_cm": xbar}
    e = predict_all(models, uq, xbar, hs)
    out["highstat_mae_pcm"] = {k: float(np.mean(np.abs(v))) for k, v in e.items()}
    out["highstat_bias_pcm"] = {k: float(np.mean(v)) for k, v in e.items()}
    out["highstat_label_noise_rms_pcm"] = float(np.sqrt(np.mean(hs["k_inf_std"].values ** 2)) * 1e5)
    rng = np.random.default_rng(20261223)
    n = len(hs)
    idx = rng.integers(n, size=(N_BOOT, n))
    paired = {}
    for v in DIRECT:
        diff = np.abs(e[v]) - np.abs(e["composite"])                 # > 0: composite better
        b = diff[idx].mean(axis=1)
        paired[v] = {"mae_difference_pcm": float(diff.mean()), "ci95": [float(x) for x in np.quantile(b, [0.025, 0.975])],
                     "frac_boot_le0": float(np.mean(b <= 0)),
                     "cases_composite_better": int(np.sum(diff > 0))}
    out["highstat_paired_direct_minus_composite"] = paired

    fam = {}
    for f, g in ood.groupby("family"):
        e = predict_all(models, uq, xbar, g)
        fam[f] = {k: {"mae_pcm": float(np.mean(np.abs(v))), "bias_pcm": float(np.mean(v))} for k, v in e.items()}
        fam[f]["n"] = int(len(g))
        fam[f]["label_noise_rms_pcm"] = float(np.sqrt(np.mean(g["k_inf_std"].values ** 2)) * 1e5)
    out["ood"] = fam
    out["ood_five_family_mean_mae_pcm"] = five_family_mean(fam)
    (MODEL_DIR / "kinf_routes_paired.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("highstat_mae_pcm", "highstat_paired_direct_minus_composite")}, indent=1))
    for f, r in fam.items():
        print(f"{f:16s} n={r['n']:2d} " + "  ".join(f"{k} {r[k]['mae_pcm']:.0f} ({r[k]['bias_pcm']:+.0f})"
                                                     for k in ("composite", "quad", "gp_het", "gp_white")))


if __name__ == "__main__":
    main()
