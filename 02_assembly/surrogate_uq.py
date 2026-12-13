"""Distribution-free uncertainty for the assembly group-constant surrogate (CV+ conformal).

The per-target winner of the model-selection pool is quadratic ridge for most group constants,
which has no variance output, so GPR posterior variance cannot cover the whole surrogate. CV+
(Barber, Candes, Ramdas, Tibshirani, Ann. Stat. 2021) is model agnostic and gives a finite-sample
marginal coverage guarantee of at least 1 - 2*alpha under exchangeability:

    C(x) = [ q-_alpha{ mu_{-k(i)}(x) - R_i },  q+_alpha{ mu_{-k(i)}(x) + R_i } ]

where mu_{-k(i)} is the model fitted without the fold containing training point i and
R_i = |y_i - mu_{-k(i)}(x_i)| is its out-of-fold residual. The interval is for a NEW LATTICE
CALCULATION OF THE SAME KIND AS THE TRAINING LABELS, i.e. it includes the Monte Carlo label
noise of one run.

Besides intervals this module builds the joint bank of relative out-of-fold residual vectors
(one row per training case, all targets together) that analyze_core_campaign.py uses to
propagate surrogate uncertainty through the diffusion solve while keeping the correlation
between group constants.

CLI:  python 02_assembly/surrogate_uq.py     -> models/assembly_uq_bundle.joblib,
                                            models/assembly_uq_evaluation.json,
                                            figures/assembly_uq_coverage.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import FIGURE_DIR, MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from train_assembly_surrogate import GC_TARGETS, INPUTS, SubsampledGPR, build_models  # noqa: F401

# chi1 is identically 1 (fission neutrons are born in the fast group): not a learning target.
UQ_TARGETS = [t for t in GC_TARGETS if t != "chi1"]
ALPHAS = (0.05, 0.10, 0.20, 0.32)
BUNDLE_PATH = MODEL_DIR / "assembly_uq_bundle.joblib"


def load_split(csv=None, seed=42, test_frac=0.25):
    """Reproduce the train/test split used by train_assembly_surrogate.py exactly."""
    df = pd.read_csv(csv or PROCESSED_DATA_DIR / "assembly_groupconst_500.csv")
    rng = np.random.default_rng(seed)
    n_test = max(1, int(len(df) * test_frac))
    test_idx = rng.choice(len(df), size=n_test, replace=False)
    mask = np.ones(len(df), dtype=bool)
    mask[test_idx] = False
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)


def selected_models():
    ev = json.loads((MODEL_DIR / "assembly_groupconst_evaluation.json").read_text())
    return {t: ev["targets"][t]["selected_model"] for t in UQ_TARGETS}


def cv_plus_fit(model_name, X, y, k=10, seed=0):
    """Fit the k fold models of CV+. Returns (fold_models, fold_of, oof_pred)."""
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    fold_of = np.empty(len(X), dtype=int)
    oof = np.empty(len(X))
    models = []
    for f, (tr, va) in enumerate(kf.split(X)):
        m = build_models(random_state=0)[model_name]
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        fold_of[va] = f
        models.append(m)
    return models, fold_of, oof


def cv_plus_interval(fold_models, fold_of, resid_abs, X, alpha):
    """CV+ interval (lo, hi) for each row of X."""
    n = len(fold_of)
    mu_fold = np.stack([m.predict(X) for m in fold_models])      # (k, n_new)
    mu = mu_fold[fold_of].T                                       # (n_new, n)
    lo_mat, hi_mat = mu - resid_abs[None, :], mu + resid_abs[None, :]
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    k_lo = int(np.floor(alpha * (n + 1)))
    hi_sorted = np.sort(hi_mat, axis=1)
    lo_sorted = np.sort(lo_mat, axis=1)
    hi = hi_sorted[:, min(k_hi, n) - 1] if k_hi <= n else np.full(len(X), np.inf)
    lo = lo_sorted[:, k_lo - 1] if k_lo >= 1 else np.full(len(X), -np.inf)
    return lo, hi


class AssemblyUQ:
    """Central surrogate + CV+ intervals + joint residual bank, loaded from the saved bundles."""

    def __init__(self, bundle_path=BUNDLE_PATH):
        import __main__
        __main__.SubsampledGPR = SubsampledGPR            # for the pickled central surrogate
        self.uq = joblib.load(bundle_path)
        self.central = joblib.load(MODEL_DIR / "assembly_groupconst_surrogate.joblib")
        self.inputs = self.central["inputs"]
        self.targets = self.uq["targets"]

    def x(self, states):
        return np.array([[s[k] for k in self.inputs] for s in states], dtype=float)

    def predict(self, states):
        X = self.x(states)
        return {t: self.central[t].predict(X) for t in self.targets}

    def interval(self, states, alpha=0.10):
        X = self.x(states)
        out = {}
        for t in self.targets:
            e = self.uq["per_target"][t]
            out[t] = cv_plus_interval(e["fold_models"], e["fold_of"], e["resid_abs"], X, alpha)
        return out

    def sample(self, state, n, rng):
        """n joint draws of all targets: central prediction x (1 + relative out-of-fold residual
        vector of a random training case). Correlation across targets is kept."""
        mu = {t: float(self.central[t].predict(self.x([state]))[0]) for t in self.targets}
        rows = rng.integers(0, self.uq["rel_resid"].shape[0], size=n)
        R = self.uq["rel_resid"][rows]                             # (n, n_targets)
        return {t: np.array([mu[t]]) * (1.0 + R[:, j]) for j, t in enumerate(self.targets)}


def build_bundle(k=10, seed=0):
    ensure_project_dirs()
    df_tr, df_te = load_split()
    X_tr = df_tr[INPUTS].values.astype(float)
    X_te = df_te[INPUTS].values.astype(float)
    names = selected_models()
    per_target, rel_cols = {}, []
    t0 = time.perf_counter()
    for t in UQ_TARGETS:
        y = df_tr[t].values.astype(float)
        models, fold_of, oof = cv_plus_fit(names[t], X_tr, y, k=k, seed=seed)
        per_target[t] = {"name": names[t], "fold_models": models, "fold_of": fold_of,
                         "resid_abs": np.abs(y - oof)}
        rel_cols.append((y - oof) / y)
        print(f"  {t:8s} {names[t]:11s} cv+ fitted ({time.perf_counter()-t0:.0f}s)", flush=True)
    bundle = {"targets": UQ_TARGETS, "inputs": INPUTS, "k": k, "per_target": per_target,
              "rel_resid": np.stack(rel_cols, axis=1), "n_train": len(df_tr)}
    joblib.dump(bundle, BUNDLE_PATH)
    return bundle, df_tr, df_te, X_te


def evaluate(bundle, df_te, X_te):
    """Coverage and width on the held-out test set, per target and alpha."""
    res = {}
    for t in UQ_TARGETS:
        y = df_te[t].values.astype(float)
        e = bundle["per_target"][t]
        res[t] = {"model": e["name"], "mean_abs_y": float(np.mean(np.abs(y)))}
        for a in ALPHAS:
            lo, hi = cv_plus_interval(e["fold_models"], e["fold_of"], e["resid_abs"], X_te, a)
            res[t][f"alpha_{a}"] = {
                "coverage": float(np.mean((y >= lo) & (y <= hi))),
                "mean_rel_halfwidth_pct": float(np.mean((hi - lo) / 2) / np.mean(np.abs(y)) * 100),
            }
    return res


def make_figure(res, outpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    nominal = [1 - a for a in ALPHAS]
    for t in UQ_TARGETS:
        cov = [res[t][f"alpha_{a}"]["coverage"] for a in ALPHAS]
        axes[0].plot(nominal, cov, "o-", ms=3, lw=0.9, alpha=0.8, label=t)
    axes[0].plot([0.6, 1.0], [0.6, 1.0], "k--", lw=1)
    axes[0].set_xlabel("nominal coverage 1 - alpha")
    axes[0].set_ylabel("empirical coverage on held-out test set")
    axes[0].set_title("CV+ calibration, 13 group-constant targets")
    axes[0].legend(fontsize=6, ncol=2)
    labels = UQ_TARGETS
    w90 = [res[t]["alpha_0.1"]["mean_rel_halfwidth_pct"] for t in labels]
    axes[1].barh(labels, w90, color="#1e6091")
    axes[1].set_xlabel("mean 90% half-width (% of mean |value|)")
    axes[1].set_title("Interval width")
    axes[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(outpath, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    bundle, df_tr, df_te, X_te = build_bundle()
    res = evaluate(bundle, df_te, X_te)
    covs = [res[t]["alpha_0.1"]["coverage"] for t in UQ_TARGETS]
    out = {"method": "CV+ (K=10), finite-sample coverage >= 1-2*alpha; interval covers a new "
                     "single-run MC label (includes label noise)",
           "n_train": len(df_tr), "n_test": len(df_te), "targets": res,
           "summary_90": {"mean_coverage": float(np.mean(covs)), "min_coverage": float(np.min(covs)),
                          "max_coverage": float(np.max(covs))}}
    (MODEL_DIR / "assembly_uq_evaluation.json").write_text(json.dumps(out, indent=2))
    make_figure(res, FIGURE_DIR / "assembly_uq_coverage.png")
    print(f"90% intervals: mean coverage {np.mean(covs):.3f} (min {np.min(covs):.3f})")
    for t in UQ_TARGETS:
        r = res[t]["alpha_0.1"]
        print(f"  {t:8s} cov={r['coverage']:.3f}  half-width={r['mean_rel_halfwidth_pct']:.3f}%")


if __name__ == "__main__":
    main()
