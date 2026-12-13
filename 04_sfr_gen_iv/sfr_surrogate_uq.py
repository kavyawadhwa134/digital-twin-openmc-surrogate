"""CV+ conformal intervals and learning curve for the SFR pin-cell group-constant surrogate.

Same construction as surrogate_uq.py (assembly): the per-target model selected by the leakage-free
evaluation of train_sfr_pincell_surrogate.py is refitted in K=10 CV+ folds on the SAME training pool
(seed 42, 25 % test), and the interval is scored once on the held-out test set. The interval covers a new
single-run Monte Carlo label (it includes label noise).

Also: k_inf learning curve (linear vs quadratic ridge vs selected model) with the perfect-model MAE implied
by the per-case Monte Carlo uncertainty, so the SFR extension is reported with the same honesty tools as
the LWR assembly.

Outputs: models/sfr_pincell_uq_evaluation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import cv_plus_fit, cv_plus_interval
from train_sfr_pincell_surrogate import GC_TARGETS, INPUTS
from train_assembly_surrogate import build_models

# chi1 ~ 1 and Ss2to1 == 0 identically in the fast spectrum (0.1 MeV boundary): not learning targets
TARGETS = [t for t in GC_TARGETS if t not in ("chi1", "Ss2to1")]
ALPHAS = (0.10, 0.32)
SIZES = [15, 30, 60, 90]


def split(df, seed=42, test_frac=0.25):
    rng = np.random.default_rng(seed)
    test_idx = rng.choice(len(df), size=max(1, int(len(df) * test_frac)), replace=False)
    mask = np.ones(len(df), dtype=bool)
    mask[test_idx] = False
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)


def main():
    ensure_project_dirs()
    df = pd.read_csv(PROCESSED_DATA_DIR / "sfr_pincell_groupconst.csv")
    tr, te = split(df)
    ev = json.loads((MODEL_DIR / "sfr_pincell_evaluation.json").read_text())
    Xtr, Xte = tr[INPUTS].values.astype(float), te[INPUTS].values.astype(float)
    res = {}
    for t in TARGETS:
        name = ev["targets"][t]["selected_model"]
        y, yte = tr[t].values.astype(float), te[t].values.astype(float)
        models, fold_of, oof = cv_plus_fit(name, Xtr, y, k=10, seed=0)
        r = {"model": name}
        for a in ALPHAS:
            lo, hi = cv_plus_interval(models, fold_of, np.abs(y - oof), Xte, a)
            r[f"coverage_{1 - a:.2f}"] = float(np.mean((yte >= lo) & (yte <= hi)))
            r[f"rel_halfwidth_pct_{1 - a:.2f}"] = float(np.mean((hi - lo) / 2) / np.mean(np.abs(yte)) * 100)
        if t == "k_inf":
            lo, hi = cv_plus_interval(models, fold_of, np.abs(y - oof), Xte, 0.10)
            r["halfwidth_pcm_90"] = float(np.mean((hi - lo) / 2) * 1e5)
        res[t] = r
        print(f"  {t:8s} {name:11s} cov90={r['coverage_0.90']:.2f}  hw90={r['rel_halfwidth_pct_0.90']:.3f}%", flush=True)

    # k_inf learning curve
    lc = {}
    y, yte = tr["k_inf"].values, te["k_inf"].values
    sel = ev["targets"]["k_inf"]["selected_model"]
    for name in dict.fromkeys(["linear", "quad_ridge", sel]):
        pts = []
        for n in SIZES + [len(tr)]:
            errs = []
            for rep in range(5 if n < len(tr) else 1):
                idx = np.random.default_rng(100 * rep + n).choice(len(tr), n, replace=False)
                if name == "linear":
                    from sklearn.linear_model import Ridge
                    from sklearn.pipeline import Pipeline
                    from sklearn.preprocessing import StandardScaler
                    m = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1e-3))])
                else:
                    m = build_models(random_state=0)[name]
                m.fit(Xtr[idx], y[idx])
                errs.append(np.mean(np.abs(m.predict(Xte) - yte)) * 1e5)
            pts.append({"n": n, "mae_pcm_mean": float(np.mean(errs)), "mae_pcm_std": float(np.std(errs))})
        lc[name] = pts
        print(name, [(p["n"], round(p["mae_pcm_mean"])) for p in pts], flush=True)
    covs = [res[t]["coverage_0.90"] for t in TARGETS]
    out = {"method": "CV+ (K=10) on the train_sfr_pincell_surrogate split; interval covers a new single-run MC label",
           "n_train": len(tr), "n_test": len(te), "targets": res,
           "summary_90": {"mean_coverage": float(np.mean(covs)), "min_coverage": float(np.min(covs))},
           "k_inf_learning_curve_pcm": lc,
           "k_inf_perfect_model_mae_pcm": float(np.mean(np.sqrt(2 / np.pi) * te["k_inf_std"].values) * 1e5),
           "note": f"With n_test={len(te)}, a coverage estimate has binomial std ~{np.sqrt(0.09/len(te)):.2f}."}
    (MODEL_DIR / "sfr_pincell_uq_evaluation.json").write_text(json.dumps(out, indent=2))
    print(f"90% coverage mean {np.mean(covs):.3f} min {np.min(covs):.3f}; perfect-model MAE "
          f"{out['k_inf_perfect_model_mae_pcm']:.0f} pcm")


if __name__ == "__main__":
    main()
