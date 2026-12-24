"""Sensitivity of the surrogate's own k_eff term to the reference-noise model (LWR paper).

The surrogate's own term is estimated as  s_int^2 = <ML_HS^2> - <sigma_HS^2>,  where ML_HS = k_ML - k_ref(HS) per
configuration and sigma_HS is the k_eff noise of the high-statistics (HS) reference constants, propagated from the noise
vectors of label_noise.py (scatter of the training lattices about a cubic response surface). This script checks how far that
estimate depends on the noise model:

  1. joint bootstrap over configurations AND over the noise vectors (resampled within each lattice data set), so the
     interval also carries the sampling error of the noise estimate (analyze_campaign_highstat.py resamples
     configurations only);
  2. a sweep of a scale factor on the propagated noise, and the factors at which the point estimate and the lower
     95 % bound reach zero;
  3. an empirical noise level from the single-run minus HS reference differences (no noise vectors):
     <d^2> = (1 + R) <sigma_HS^2>, R = HS/single-run active-history ratio = 10;
  4. the zero-mean and independence assumptions: mean of d, mean of ML_HS, and cross-correlations;
  5. the own term with every other noise estimate of label_noise.py (single data sets, quartic surface, repeat-seed runs).

The propagation is first order; it is checked against direct solves with whole perturbed sets of constants.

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
from analyze_core_campaign import CELLS, LATTICE_N, REF_ACTIVE, load_results, pcm, with_xn, xn_excess_from_training  # noqa: E402
from label_noise import TRAIN_ACTIVE, alternative_covariances, lattice_sets, noise_vectors, sensitivities  # noqa: E402
from project_config import MODEL_DIR  # noqa: E402

N_BOOT = 4000
SCALES = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def q(a, p=(0.025, 0.975)):
    return [float(x) for x in np.quantile(a, p)]


def main() -> None:
    xn, _ = xn_excess_from_training()
    vec = noise_vectors(d2.KEYS) * np.sqrt(TRAIN_ACTIVE / HS_ACTIVE)            # HS-level relative noise vectors
    ends = np.cumsum([0] + [len(d) for d in lattice_sets()])
    strata = [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:])]
    assert ends[-1] == len(vec)
    R = HS_ACTIVE / REF_ACTIVE

    per = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    other = {k: c * TRAIN_ACTIVE / HS_ACTIVE * 1e10 for k, c in alternative_covariances(d2.KEYS).items()}      # pcm^2
    v_other = {k: [] for k in other}
    ml, d, V, lin_err = [], [], [], []                              # V[c, v]: variance contribution of noise vector v (pcm^2)
    for rec in load_results():
        cfg = rec["cfg"]
        K, layout = cfg["n_types"], np.array(cfg["layout"])
        pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
        hs = load_hs(HS_DIR, rec, False)
        gc_hs = {t: {k: hs[t][k] for k in d2.KEYS} for t in range(K)}
        solve = lambda gc: float(d2.solve(with_xn(d2.gc_from_types(layout, gc), xn), CELLS, pitch)[0])  # noqa: E731
        S = sensitivities(solve, gc_hs, d2.KEYS)
        resp = np.array([vec @ S[t][:, 0] for t in range(K)]) * 1e5                # (types, vectors), pcm
        V.append((resp ** 2).sum(0))
        for k, c in other.items():
            v_other[k].append(sum(S[t][:, 0] @ c @ S[t][:, 0] for t in range(K)))
        k0 = solve(gc_hs)
        for v in range(3):                                          # whole vectors, solved directly
            direct = pcm(solve({**gc_hs, 0: {k: gc_hs[0][k] * (1.0 + vec[v, i]) for i, k in enumerate(d2.KEYS)}}), k0)
            lin_err.append(abs(direct - resp[0, v]))
        p = per[cfg["id"]]
        ml.append(p["ml_added_hs_pcm"]); d.append(p["ref_orig_minus_hs_pcm"])
    ml, d, V = map(np.array, (ml, d, V))
    n = len(ml)
    v_lin = V.mean(1)
    out = {"n_configs": n, "n_noise_vectors": len(vec), "hs_noise_rms_pcm": float(np.sqrt(v_lin.mean())),
           "max_linearisation_error_pcm": float(max(lin_err)),
           "ml_added_hs_rms_pcm": float(np.sqrt(np.mean(ml ** 2))), "ml_added_hs_mean_pcm": float(ml.mean()),
           "ml_added_hs_sd_pcm": float(ml.std(ddof=1))}
    s_int = lambda m2, v, s=1.0: np.sqrt(max(m2 - s ** 2 * v, 0.0))  # noqa: E731
    out["intrinsic_point_pcm"] = float(s_int(np.mean(ml ** 2), v_lin.mean()))

    out["own_term_with_other_noise_estimates_pcm"] = {k: float(s_int(np.mean(ml ** 2), np.mean(v))) for k, v in v_other.items()}

    rng = np.random.default_rng(20261223)
    b_cfg, b_joint, b_emp, b_scale_emp = [], [], [], []
    for _ in range(N_BOOT):
        i = rng.integers(n, size=n)
        vi = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        m2, v_i = np.mean(ml[i] ** 2), v_lin[i].mean()
        b_cfg.append(m2 - v_i)
        b_joint.append(m2 - V[:, vi].mean(1)[i].mean())
        b_scale_emp.append(np.sqrt(np.mean(d[i] ** 2) / ((1 + R) * v_i)))         # empirical scale on the propagated noise
        b_emp.append(m2 - np.mean(d[i] ** 2) / (1 + R))
    sq = lambda a: [float(np.sqrt(max(x, 0.0))) for x in np.quantile(a, [0.025, 0.975])]  # noqa: E731
    out["intrinsic_95ci_configs_only_pcm"] = sq(b_cfg)
    out["intrinsic_95ci_configs_and_noise_vectors_pcm"] = sq(b_joint)
    out["intrinsic_le0_fraction_joint"] = float(np.mean(np.array(b_joint) <= 0))

    out["scale_sweep"] = {f"{s:g}": float(s_int(np.mean(ml ** 2), v_lin.mean(), s)) for s in SCALES}
    out["scale_for_zero_point_estimate"] = float(np.sqrt(np.mean(ml ** 2) / v_lin.mean()))
    joint_m2 = []
    for _ in range(N_BOOT):                                           # lower 95 % bound of <ML^2> for the zero-bound scale
        i = rng.integers(n, size=n); joint_m2.append(np.mean(ml[i] ** 2))
    out["scale_for_zero_lower_bound"] = float(np.sqrt(np.quantile(joint_m2, 0.025) / v_lin.mean()))

    out["empirical_noise"] = {
        "orig_minus_hs_rms_pcm": float(np.sqrt(np.mean(d ** 2))),
        "predicted_orig_minus_hs_rms_pcm": float(np.sqrt((1 + R) * v_lin.mean())),
        "scale_factor": float(np.sqrt(np.mean(d ** 2) / ((1 + R) * v_lin.mean()))), "scale_factor_95ci": q(b_scale_emp),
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
