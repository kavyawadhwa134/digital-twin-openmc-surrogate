"""Two follow-up analyses of the assembly surrogate that need no new Monte Carlo.

A. Which route to k_inf?  Direct regression of k_inf versus k_inf recomputed from the predicted
   two-group constants (infinite-medium formula, with and without the in-group (n,xn) correction of
   analyze_core_campaign.xn_excess_from_training).  Every route is compared with the SAME references:
     * the Monte Carlo k_inf of the lattice (what Sebesteny et al., ANE 204 (2024) 110560 compare with), and
     * the formula k_inf of the Monte Carlo constants (like for like: isolates the regression error).
   Evaluated on the 125-case noisy test split and on the 40-case high-statistics set.

B. Does knowing the label noise help?  Variants fitted on the 375 training cases only:
     quad      quadratic ridge (the selected model for 12 of 13 targets)
     gp_white  full GP, ARD Matern-5/2 + learned homoscedastic WhiteKernel
     gp_het    full GP, ARD Matern-5/2, per-case noise variance FIXED to the Monte Carlo variance
               (stochastic kriging: k_inf uses each case's k_inf_std; constants use the relative
               run-to-run noise measured by run_validation_sets.py noise, if available)
     quad_gp   quadratic ridge trend + GP on its residuals with the same fixed noise
     quad_w    (k_inf only) quadratic ridge weighted by 1/sigma_i^2
   Ranking uses 5-fold CV on the training pool ONLY; the high-statistics set is then evaluated once
   for every variant and reported as a post-hoc comparison (it is not used to choose anything).

Output: models/assembly_surrogate_variants.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import glob
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import INPUTS, UQ_TARGETS, AssemblyUQ, load_split
from train_assembly_surrogate import build_models
from analyze_core_campaign import xn_excess_from_training
from report_assembly_surrogate import label_noise_rel

SEED = 0


def kinf_formula(g, x=0.0):
    """Infinite-medium two-group eigenvalue with up-scatter; x = in-group (n,xn) gain of group 1."""
    r1 = g["Sa1"] - x + g["Ss1to2"]
    r2 = g["Sa2"] + g["Ss2to1"]
    return (g["nuSf1"] * r2 + g["nuSf2"] * g["Ss1to2"]) / (r1 * r2 - g["Ss1to2"] * g["Ss2to1"])


def stats_pcm(pred, ref, sigma=None):
    d = (np.asarray(pred) - np.asarray(ref)) * 1e5
    out = {"mae": float(np.mean(np.abs(d))), "rmse": float(np.sqrt(np.mean(d ** 2))), "bias": float(np.mean(d)),
           "max_abs": float(np.max(np.abs(d)))}
    if sigma is not None:
        s2 = float(np.mean(np.asarray(sigma) ** 2)) * 1e10
        out["label_noise_rms"] = float(np.sqrt(s2))
        out["intrinsic_rmse"] = float(np.sqrt(max(out["rmse"] ** 2 - s2, 0.0)))
    return out


# ----------------------------------------------------------------------------- models
class NoiseGP(BaseEstimator, RegressorMixin):
    """GP on standardised inputs/targets. noise=None -> learned WhiteKernel; else fixed per-case variance
    (same units as y), passed through fit(..., noise_var=...)."""

    def __init__(self, fixed_noise=True, trend=False):
        self.fixed_noise = fixed_noise
        self.trend = trend

    def fit(self, X, y, noise_var=None):
        self.sx_ = StandardScaler().fit(X)
        Z = self.sx_.transform(X)
        y = np.asarray(y, float)
        if self.trend:
            self.quad_ = clone(build_models()["quad_ridge"]).fit(X, y)
            y = y - self.quad_.predict(X)
        self.mu_, self.sd_ = float(y.mean()), float(y.std() or 1.0)
        ys = (y - self.mu_) / self.sd_
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(Z.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5)
        if self.fixed_noise and noise_var is not None:
            alpha = np.asarray(noise_var, float) / self.sd_ ** 2 + 1e-10
        else:
            k = k + WhiteKernel(1e-2, (1e-8, 1e1))
            alpha = 1e-10
        self.gp_ = GaussianProcessRegressor(kernel=k, alpha=alpha, normalize_y=False, n_restarts_optimizer=1,
                                            random_state=SEED).fit(Z, ys)
        return self

    def predict(self, X):
        p = self.gp_.predict(self.sx_.transform(X)) * self.sd_ + self.mu_
        return p + self.quad_.predict(X) if self.trend else p


def fit_variant(name, X, y, nv):
    if name == "quad":
        return clone(build_models()["quad_ridge"]).fit(X, y)
    if name == "quad_w":
        w = 1.0 / nv
        return clone(build_models()["quad_ridge"]).fit(X, y, reg__sample_weight=w / w.mean())
    if name == "gp_white":
        return NoiseGP(fixed_noise=False).fit(X, y)
    if name == "gp_het":
        return NoiseGP(fixed_noise=True).fit(X, y, noise_var=nv)
    if name == "quad_gp":
        return NoiseGP(fixed_noise=True, trend=True).fit(X, y, noise_var=nv)
    raise ValueError(name)


def cv_mae(name, X, y, nv, k=5):
    err = []
    for tr, va in KFold(k, shuffle=True, random_state=SEED).split(X):
        m = fit_variant(name, X[tr], y[tr], nv[tr])
        err.append(np.abs(m.predict(X[va]) - y[va]))
    return float(np.mean(np.concatenate(err)))


def main():
    ensure_project_dirs()
    t0 = time.time()
    tr, te = load_split()
    hs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(PROCESSED_DATA_DIR / "assembly_highstat_test*.csv")))],
                   ignore_index=True)
    xbar, xse = xn_excess_from_training()
    uq = AssemblyUQ()
    out = {"n_train": len(tr), "n_test": len(te), "n_highstat": len(hs), "xn_excess_cm": [xbar, xse]}

    # ---------------- A. routes to k_inf
    routes = {}
    for setname, d in (("test125", te), ("highstat", hs)):
        pred = uq.predict(d[INPUTS].to_dict("records"))
        mc_g = {t: d[t].values for t in UQ_TARGETS}
        k_mc, s_mc = d["k_inf"].values, d["k_inf_std"].values
        k_form_mc, k_form_mc_x = kinf_formula(mc_g), kinf_formula(mc_g, xbar)
        k_form_ml, k_form_ml_x = kinf_formula(pred), kinf_formula(pred, xbar)
        routes[setname] = {
            "direct_vs_mc_kinf": stats_pcm(pred["k_inf"], k_mc, s_mc),
            "constants_stored_vs_mc_kinf": stats_pcm(k_form_ml, k_mc, s_mc),
            "constants_xn_vs_mc_kinf": stats_pcm(k_form_ml_x, k_mc, s_mc),
            "formula_of_mc_constants_vs_mc_kinf_stored": stats_pcm(k_form_mc, k_mc),
            "formula_of_mc_constants_vs_mc_kinf_xn": stats_pcm(k_form_mc_x, k_mc),
            "constants_vs_formula_of_mc_constants (like for like)": stats_pcm(k_form_ml, k_form_mc),
        }
    out["kinf_routes_pcm"] = routes

    # ---------------- B. noise-aware variants
    noise = label_noise_rel()
    X, Xh = tr[INPUTS].values.astype(float), hs[INPUTS].values.astype(float)
    per = {}
    for t in UQ_TARGETS:
        y, yh = tr[t].values.astype(float), hs[t].values.astype(float)
        if t == "k_inf":
            nv = tr["k_inf_std"].values ** 2
            variants = ["quad", "quad_w", "gp_white", "gp_het", "quad_gp"]
        elif noise and noise.get(t):
            nv = (noise[t] * y) ** 2
            variants = ["quad", "gp_white", "gp_het", "quad_gp"]
        else:
            nv = None
            variants = ["quad", "gp_white"]
        r = {"noise_source": "per-case k_inf_std" if t == "k_inf" else ("repeat-seed relative" if nv is not None else "none")}
        for v in variants:
            cv = cv_mae(v, X, y, nv if nv is not None else np.ones_like(y))
            m = fit_variant(v, X, y, nv if nv is not None else np.ones_like(y))
            ph = m.predict(Xh)
            sc = float(np.mean(np.abs(yh)))
            r[v] = {"cv_rel_mae_pct": cv / float(np.mean(np.abs(y))) * 100,
                    "hs_rel_mae_pct": float(np.mean(np.abs(ph - yh))) / sc * 100,
                    "hs_rel_rmse_pct": float(np.sqrt(np.mean((ph - yh) ** 2))) / sc * 100}
            if t == "k_inf":
                r[v]["hs_pcm"] = stats_pcm(ph, yh, hs["k_inf_std"].values)
        r["cv_selected"] = min(variants, key=lambda v: r[v]["cv_rel_mae_pct"])
        per[t] = r
        print(f"{t:7s} " + "  ".join(f"{v}: cv {r[v]['cv_rel_mae_pct']:.3f} hs {r[v]['hs_rel_mae_pct']:.3f}" for v in variants)
              + f"   -> CV picks {r['cv_selected']}", flush=True)
    out["variants"] = per
    out["note"] = ("Variant ranking by 5-fold CV on the training pool only; HS columns are a post-hoc comparison. "
                   "Constants' fixed noise needs assembly_label_noise.csv (>=3 runs per state).")
    out["elapsed_s"] = time.time() - t0
    (MODEL_DIR / "assembly_surrogate_variants.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["kinf_routes_pcm"], indent=1))


if __name__ == "__main__":
    main()
