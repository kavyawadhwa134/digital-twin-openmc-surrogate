"""Six-group SFR constant surrogate (fast-core pilot), with the LWR paper protocol.

Data: data/processed/sfr_mg/sweep.shard*.csv (LHS over the seven pin-cell inputs, run_sfr_mg_sweep.py) and the
label noise measured by sfr_label_noise.py. Split 75/25 with a fixed seed; per-target model selection by
repeated K-fold CV on the training pool only (train_assembly_surrogate.evaluate_target, same six-model pool);
the test set is evaluated once.

Reported per target: relative MAE, linear-baseline relative MAE, and the label noise (relative std);
for k_inf from the predicted constants (multigroup infinite-medium eigenvalue, diffusion_mg.kinf): MAE in pcm vs
the Monte Carlo k_inf of the test lattices, and against k_inf from their own constants, each with the perfect-model
floor sqrt(2/pi) * sigma.

Model pool: the LWR paper six-model pool PLUS one physics-feature quadratic ridge (volume fractions: fuel, fuel x Pu,
clad, sodium x density; sqrt(T_fuel), T_coolant, Pu, pitch). Added after the first run (LWR paper pool only, kept as
models/sfr_mg_surrogate_v1_paperpool.*) showed nu-Sigma_f fitted at 0.31 % against 0.05 % label noise; the candidate
was chosen by CV on the training pool only, but the test set had been seen once, so the v2 test-set numbers are
post-hoc. The fast cores (analyze_sfr_mg_cores.py) had not been used for any ML evaluation and remain a clean test.

--pool lwr repeats the first run (surrogate S1). --noise-only renews the label-noise entries of a stored result.

Outputs: models/sfr_mg_surrogate.joblib, models/sfr_mg_surrogate.json (v2, default).

v3 (fixed 22 Dec 2026 BEFORE any v3 result or any look at campaign set 2): identical pool, split and CV selection,
trained ONLY on a new 640-lattice LHS (run_sfr_mg_sweep.py sweep --tag _v3 --mc-scale 4 --seed 3031 --n-cases 640,
24000 x 40 batches) with label noise from noise --tag _v3 --mc-scale 4:
    python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --data-tag _v3 --out sfr_mg_surrogate_v3
Motivation: on campaign set 1 the v2 ML-added k_eff error was rms 40 pcm vs 17 pcm reference-constant noise, with a
per-type k_inf error correlated with Pu (-0.76). Clean test of v3: campaign set 2 (run_sfr_mg_campaign.py --set 2).

VTR family (fixed 22 Dec 2026 BEFORE any VTR sweep data existed): --family vtr trains on data/processed/vtr/
(run_vtr_assembly_sweep.py sweep --n-cases 640 --mc-scale 4, 24000 x 40; label noise from its noise set) with the
SAME pool, split seed, 75/25 split and CV selection as v3; quad_phys uses the VTR assembly features
(run_vtr_assembly_sweep.phys_features). Clean test: the three pre-registered VTR cores (run_vtr_cores.py).
    python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --family vtr --out vtr_mg_surrogate
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import MODEL_DIR, ensure_project_dirs
from run_sfr_mg_sweep import G, INPUTS, OUT_DIR, node_from_row, phys_features, target_names
from train_assembly_surrogate import build_models
import diffusion_mg as dmg

SPLIT_SEED = 0
TEST_FRAC = 0.25


def family(name):
    """(data dir, inputs, physics-feature function) of a lattice family."""
    if name == "vtr":
        import run_vtr_assembly_sweep as v
        return v.OUT_DIR, v.INPUTS, v.phys_features
    return OUT_DIR, INPUTS, phys_features


def load(kind, out_dir=OUT_DIR):
    files = sorted(out_dir.glob(f"{kind}.shard*.csv"))
    if not files:
        raise SystemExit(f"no {kind} data in {out_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values("case_id").reset_index(drop=True)


def active_targets(df):
    """Drop targets that are identically zero (e.g. absent up-scatter); keep everything else."""
    return [t for t in target_names() if df[t].abs().max() > 0]


def model_pool(random_state=0, phys=phys_features):
    pool = build_models(random_state=random_state)
    if phys is None:                            # surrogate S1: the LWR paper pool only
        return pool
    pool["quad_phys"] = make_pipeline(FunctionTransformer(phys), StandardScaler(),
                                      PolynomialFeatures(2), Ridge(alpha=0.1))
    return pool


def evaluate_target_ext(X_train, y_train, X_test, y_test, n_folds=3, n_repeats=3, phys=phys_features, published=None):
    """train_assembly_surrogate.evaluate_target with the extended pool (same CV scheme, test used once).

    published: the model chosen in the stored result. It is kept if its new score is within 1 % of the best one (a tie)."""
    scores = {}
    for rep in range(n_repeats):
        for name, pipe in model_pool(random_state=rep * 17, phys=phys).items():
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=rep * 100)
            s = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error", n_jobs=1)
            scores.setdefault(name, []).append(float(-s.mean()))
    best = min(scores, key=lambda k: np.mean(scores[k]))
    tie = None
    if published in scores and published != best and np.mean(scores[published]) < 1.01 * np.mean(scores[best]):
        best, tie = published, best
    pipe = model_pool(random_state=0, phys=phys)[best].fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mae = float(np.mean(np.abs(pred - y_test)))
    return best, pipe, pred, {"selected_model": best, "mae": mae,
                              "rel_mae_pct": mae / (np.mean(np.abs(y_test)) + 1e-30) * 100,
                              "cv_scores": {k: float(np.mean(v)) for k, v in scores.items()}, **({"tie_with": tie} if tie else {})}


def fit_one(t, Xtr, ytr, Xte, yte, phys=phys_features, published=None):
    t0 = time.perf_counter()
    name, pipe, pred, met = evaluate_target_ext(Xtr, ytr, Xte, yte, phys=phys, published=published)
    lin = make_pipeline(StandardScaler(), Ridge(alpha=1e-3)).fit(Xtr, ytr)
    lp = lin.predict(Xte)
    met["linear_rel_mae_pct"] = float(np.mean(np.abs(lp - yte)) / np.mean(np.abs(yte)) * 100)
    met["fit_seconds"] = time.perf_counter() - t0
    return t, pipe, pred, met


def predict_rows(models, X, targets_all):
    """Predicted flat rows (dicts) for inputs X; chi renormalised; inactive targets = 0."""
    P = {t: (models[t].predict(X) if t in models else np.zeros(len(X))) for t in targets_all}
    rows = []
    for i in range(len(X)):
        r = {t: float(P[t][i]) for t in targets_all}
        chi = np.clip([r[f"chi{g}"] for g in range(G)], 0, None)
        for g in range(G):
            r[f"chi{g}"] = float(chi[g] / chi.sum())
        rows.append(r)
    return rows


def add_label_noise(out):
    """Label noise of the training set and the errors a perfect model would show against it (sfr_label_noise.py)."""
    from sfr_label_noise import set_noise
    noise = set_noise(out["family"], f"sweep{out['data_tag']}")
    for t, m in out["targets"].items():
        m["label_rel_std_pct"] = noise["target_rel_std"][t] * 100
    out["label_noise"] = noise
    out["k_inf_test"]["perfect_model_mae_vs_mc_pcm"] = float(np.sqrt(2 / np.pi) * noise["k_const_minus_mc_std_pcm"])
    out["k_inf_test"]["perfect_model_mae_vs_mcconstants_pcm"] = float(np.sqrt(2 / np.pi) * noise["k_const_std_pcm"])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-tag", default="", help="e.g. _v3: train on sweep_v3.shard*.csv")
    ap.add_argument("--out", default="sfr_mg_surrogate", help="models/<out>.joblib/.json (never overwrite v2 by accident)")
    ap.add_argument("--family", default="mox", choices=["mox", "vtr"], help="lattice family (data dir, inputs, features)")
    ap.add_argument("--pool", default="full", choices=["full", "lwr"], help="lwr: without the physics-feature ridge (surrogate S1)")
    ap.add_argument("--jobs", type=int, default=4, help="constants fitted at the same time")
    ap.add_argument("--ties-from", type=Path, metavar="JSON",
                    help="stored result whose model choice is kept where the cross-validation is a tie (within 1 %%)")
    ap.add_argument("--noise-only", action="store_true", help="renew only the label-noise entries of the stored models/<out>.json")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.noise_only:
        f = MODEL_DIR / f"{a.out}.json"
        old = json.loads(f.read_text())
        f.write_text(json.dumps(add_label_noise({**old, "data_tag": a.data_tag, "family": a.family}), indent=1))
        return
    out_dir, INPUTS, phys = family(a.family)
    if a.pool == "lwr":
        phys = None
    df = load(f"sweep{a.data_tag}", out_dir)
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(df))
    n_te = int(round(TEST_FRAC * len(df)))
    te, tr = np.sort(idx[:n_te]), np.sort(idx[n_te:])
    X = df[INPUTS].to_numpy()
    targets = active_targets(df)
    print(f"{len(df)} lattices ({len(tr)} train / {len(te)} test), {len(targets)} active targets", flush=True)

    published = {t: m["selected_model"] for t, m in json.loads(a.ties_from.read_text())["targets"].items()} if a.ties_from else {}
    t0 = time.perf_counter()
    res = Parallel(n_jobs=a.jobs)(delayed(fit_one)(t, X[tr], df[t].to_numpy()[tr], X[te], df[t].to_numpy()[te], phys, published.get(t))
                             for t in targets)
    wall = time.perf_counter() - t0
    models = {t: p for t, p, _, _ in res}
    metrics = {t: m for t, _, _, m in res}

    # k_inf from predicted constants vs MC (test set), and from the MC constants themselves
    dte = df.iloc[te]
    pred_rows = predict_rows(models, X[te], target_names())
    k_pred = np.array([dmg.kinf(node_from_row(r)) for r in pred_rows])
    k_mcgc = np.array([dmg.kinf(node_from_row(r)) for _, r in dte.iterrows()])
    k_mc = dte["k_inf"].to_numpy()
    kres = {"mae_pred_vs_mc_pcm": float(np.mean(np.abs(k_pred - k_mc)) * 1e5),
            "bias_pred_vs_mc_pcm": float(np.mean(k_pred - k_mc) * 1e5),
            "mae_pred_vs_mcconstants_pcm": float(np.mean(np.abs(k_pred - k_mcgc)) * 1e5),
            "mae_mcconstants_vs_mc_pcm": float(np.mean(np.abs(k_mcgc - k_mc)) * 1e5),
            "bias_mcconstants_vs_mc_pcm": float(np.mean(k_mcgc - k_mc) * 1e5),
            "k_inf_range": [float(k_mc.min()), float(k_mc.max())]}

    groups = {}
    for f in ("D", "Sr", "nuSf", "Sf", "chi"):
        groups[f] = float(np.mean([metrics[f"{f}{g}"]["rel_mae_pct"] for g in range(G) if f"{f}{g}" in metrics]))
    out = {"n_lattices": int(len(df)), "n_train": int(len(tr)), "n_test": int(len(te)), "split_seed": SPLIT_SEED,
           "groups_eV": None, "inputs": INPUTS, "targets": metrics, "rel_mae_by_family_pct": groups,
           "k_inf_test": kres, "selection_and_fit_wall_s_4jobs": wall}
    from run_sfr_mg_sweep import GROUP_EDGES_EV
    out["groups_eV"] = GROUP_EDGES_EV
    joblib.dump({"models": models, "inputs": INPUTS, "targets": targets, "all_targets": target_names(),
                 "test_index": te.tolist(), "data_tag": a.data_tag, "family": a.family}, MODEL_DIR / f"{a.out}.joblib")
    out["data_tag"], out["family"] = a.data_tag, a.family
    add_label_noise(out)
    (MODEL_DIR / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"rel_mae_by_family_pct": groups, "k_inf_test": kres}, indent=1))
    worst = sorted(metrics.items(), key=lambda kv: -kv[1]["rel_mae_pct"])[:6]
    for t, m in worst:
        print(f"  {t:7s} {m['selected_model']:16s} relMAE {m['rel_mae_pct']:.3f}%  linear {m['linear_rel_mae_pct']:.3f}%"
              f"  noise {m.get('label_rel_std_pct', float('nan')):.3f}%")


if __name__ == "__main__":
    main()
