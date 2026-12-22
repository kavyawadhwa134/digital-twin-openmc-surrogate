"""Sensitivity of the surrogate's own k_eff term to the reference-noise model (LWR paper, review response).

The surrogate's own term is estimated as  s_int^2 = <ML_HS^2> - <sigma_HS^2>,  where ML_HS = k_ML - k_ref(HS) per
configuration and sigma_HS is the k_eff noise of the high-statistics (HS) reference constants, propagated from the
repeat-seed noise vectors. This script checks how far that estimate depends on the noise model:

  1. joint bootstrap over configurations AND over the 30 repeat-seed noise vectors (stratified by the three states),
     so the interval also carries the sampling error of the noise estimate (analyze_campaign_highstat.py resamples
     configurations only);
  2. a sweep of a scale factor on the propagated noise, and the factors at which the point estimate and the lower
     95 % bound reach zero;
  3. an empirical noise level from the single-run minus HS reference differences (no repeat-seed vectors):
     <d^2> = (1 + R) <sigma_HS^2>, R = HS/single-run active-history ratio = 10;
  4. the zero-mean and independence assumptions: mean of d, mean of ML_HS, and cross-correlations.

The noise propagation is linearised per assembly type (one perturbed solve per type and noise vector) and checked
against the sampled noise stored by analyze_campaign_highstat.py.

    python 03_core_closure/noise_model_sensitivity.py           # -> models/noise_model_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from analyze_campaign_highstat import HS_ACTIVE, HS_DIR, load_hs  # noqa: E402
from analyze_core_campaign import (CELLS, LATTICE_N, REF_ACTIVE, load_results, noise_bank, pcm,  # noqa: E402
                                   with_xn, xn_excess_from_training)
from project_config import MODEL_DIR, PROCESSED_DATA_DIR  # noqa: E402

N_BOOT = 4000
SCALES = [0.0, 0.5, 0.75, 1.0, 1.28, 1.5, 2.0]


def q(a, p=(0.025, 0.975)):
    return [float(x) for x in np.quantile(a, p)]


def main() -> None:
    xn, _ = xn_excess_from_training()
    bank = noise_bank() * np.sqrt(REF_ACTIVE / HS_ACTIVE)          # HS-level relative noise vectors
    import pandas as pd
    tags = pd.read_csv(PROCESSED_DATA_DIR / "assembly_label_noise.csv").groupby("state_tag").size()
    strata, start = [], 0
    for m in tags.values:                                            # noise_bank stacks groups in groupby order
        strata.append(np.arange(start, start + m)); start += m
    assert start == len(bank)
    R = HS_ACTIVE / REF_ACTIVE

    summ = json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())
    per = {p["id"]: p for p in summ["per_config"]}
    ml, d, sig_sampled, D = [], [], [], []                          # D[c]: (n_types, n_vectors) linear k responses
    for rec in load_results():
        cfg = rec["cfg"]
        K, layout = cfg["n_types"], np.array(cfg["layout"])
        pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
        hs = load_hs(HS_DIR, rec, False)
        gc_hs = {t: {k: hs[t][k] for k in d2.KEYS} for t in range(K)}
        solve = lambda gc: d2.solve(with_xn(d2.gc_from_types(layout, gc), xn), CELLS, pitch)[0]
        k0 = solve(gc_hs)
        resp = np.zeros((K, len(bank)))
        for t in range(K):
            for j, e in enumerate(bank):
                gc = dict(gc_hs)
                gc[t] = {k: gc_hs[t][k] * (1.0 + e[i]) for i, k in enumerate(d2.KEYS)}
                resp[t, j] = pcm(solve(gc), k0)
        D.append(resp)
        p = per[cfg["id"]]
        ml.append(p["ml_added_hs_pcm"]); d.append(p["ref_orig_minus_hs_pcm"]); sig_sampled.append(p["ref_noise_hs_pcm"])
    ml, d, sig_sampled = map(np.array, (ml, d, sig_sampled))
    n = len(ml)

    def noise_var(vec_idx):
        return np.array([np.sum(np.mean(r[:, vec_idx] ** 2, axis=1)) for r in D])

    allv = np.arange(len(bank))
    v_lin = noise_var(allv)
    out = {"n_configs": n, "n_noise_vectors": len(bank),
           "linear_vs_sampled_noise_rms_pcm": [float(np.sqrt(v_lin.mean())), float(np.sqrt(np.mean(sig_sampled ** 2)))],
           "ml_added_hs_rms_pcm": float(np.sqrt(np.mean(ml ** 2))), "ml_added_hs_mean_pcm": float(ml.mean()),
           "ml_added_hs_sd_pcm": float(ml.std(ddof=1))}
    s_int = lambda m2, v, s=1.0: np.sqrt(max(m2 - s ** 2 * v, 0.0))
    out["intrinsic_point_pcm"] = float(s_int(np.mean(ml ** 2), v_lin.mean()))

    rng = np.random.default_rng(20261223)
    b_cfg, b_joint, b_emp, b_scale_emp = [], [], [], []
    for _ in range(N_BOOT):
        i = rng.integers(n, size=n)
        vi = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        m2 = np.mean(ml[i] ** 2)
        b_cfg.append(m2 - v_lin[i].mean())
        b_joint.append(m2 - noise_var(vi)[i].mean())
        se2 = np.mean(d[i] ** 2) / ((1 + R) * v_lin[i].mean())        # empirical scale^2 on the propagated noise
        b_scale_emp.append(np.sqrt(se2))
        b_emp.append(m2 - np.mean(d[i] ** 2) / (1 + R))
    sq = lambda a: [float(np.sqrt(max(x, 0.0))) for x in np.quantile(a, [0.025, 0.975])]
    out["intrinsic_95ci_configs_only_pcm"] = sq(b_cfg)
    out["intrinsic_95ci_configs_and_noise_vectors_pcm"] = sq(b_joint)
    out["intrinsic_le0_fraction_joint"] = float(np.mean(np.array(b_joint) <= 0))

    out["scale_sweep"] = {f"{s:g}": float(s_int(np.mean(ml ** 2), v_lin.mean(), s)) for s in SCALES}
    out["scale_for_zero_point_estimate"] = float(np.sqrt(np.mean(ml ** 2) / v_lin.mean()))
    joint_m2 = []
    for _ in range(N_BOOT):                                           # lower 95 % bound of <ML^2> for the zero-bound scale
        i = rng.integers(n, size=n); joint_m2.append(np.mean(ml[i] ** 2))
    out["scale_for_zero_lower_bound"] = float(np.sqrt(np.quantile(joint_m2, 0.025) / v_lin.mean()))

    scale_emp = float(np.sqrt(np.mean(d ** 2) / ((1 + R) * v_lin.mean())))
    out["empirical_noise"] = {
        "orig_minus_hs_rms_pcm": float(np.sqrt(np.mean(d ** 2))),
        "predicted_orig_minus_hs_rms_pcm": float(np.sqrt((1 + R) * v_lin.mean())),
        "scale_factor": scale_emp, "scale_factor_95ci": q(b_scale_emp),
        "hs_noise_rms_pcm": float(np.sqrt(np.mean(d ** 2) / (1 + R))),
        "intrinsic_pcm": float(s_int(np.mean(ml ** 2), np.mean(d ** 2) / (1 + R))),
        "intrinsic_95ci_pcm": sq(b_emp)}

    out["assumptions"] = {
        "mean_orig_minus_hs_pcm": float(d.mean()), "mean_orig_minus_hs_se_pcm": float(d.std(ddof=1) / np.sqrt(n)),
        "mean_ml_added_hs_pcm": float(ml.mean()), "mean_ml_added_hs_se_pcm": float(ml.std(ddof=1) / np.sqrt(n)),
        "corr_ml_added_hs_vs_orig_minus_hs": float(np.corrcoef(ml, d)[0, 1]),
        "corr_ml_added_hs_sq_vs_noise_var": float(np.corrcoef(ml ** 2, v_lin)[0, 1]),
        "bias_share_of_ml_added_hs_ms": float(ml.mean() ** 2 / np.mean(ml ** 2))}

    (MODEL_DIR / "noise_model_sensitivity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
