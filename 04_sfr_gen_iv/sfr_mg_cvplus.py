"""CV+ conformal intervals for the six-group SFR surrogates (v2, v3), at lattice level and propagated to the cores.

Same construction as the LWR paper (02_assembly/surrogate_uq.py, 03_core_closure/analyze_core_campaign.py), recipe fixed
before any SFR result was looked at: for every target the model SELECTED in the surrogate bundle is refitted in
K = 10 folds (KFold shuffle, seed 0) on the bundle's own training lattices (split seed 0, 75/25, as
train_sfr_mg_surrogate.py); out-of-fold residuals give (i) per-target CV+ intervals (Barber et al. 2021) and
(ii) a bank of JOINT relative residual vectors, one per training lattice, all 45 targets together.

    lattice level  per-target 90 % / 95 % CV+ coverage on the held-out test lattices (used once);
                   k_inf: 200 joint draws (central prediction x (1 + residual vector of a random training lattice),
                   chi renormalised) -> 90 % interval; coverage of k_inf from the test lattice's MC constants and
                   of its MC k_inf.
    core level     per core, 200 draws with an independent residual vector per fuel type, six-group diffusion
                   (20 cells per node, reflector constants unchanged) -> 90 % interval of k_ML; is k_ref inside?
                   Also the fraction of fuel-node powers of the reference solution inside the 90 % power interval.

The intervals cover a new single-run label at TRAINING statistics (they include that label noise), as in the LWR paper;
core-level intervals are empirical (joint residual sampling), not conformal guarantees.

Usage:  python 04_sfr_gen_iv/sfr_mg_cvplus.py --bundle sfr_mg_surrogate_v3 --data-tag _v3
        python 04_sfr_gen_iv/sfr_mg_cvplus.py --bundle sfr_mg_surrogate
Output: models/<bundle>_cvplus.json, models/<bundle>_cvplus.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR
from run_sfr_mg_sweep import G, INPUTS, OUT_DIR, node_from_row, target_names
from train_sfr_mg_surrogate import SPLIT_SEED, TEST_FRAC, load, model_pool, phys_features, predict_rows
from analyze_sfr_mg_cores import N_CELL, node_from_list, pipeline_nodes, type_inputs
from run_sfr_mg_cores import GLOBAL
import diffusion_mg as dmg

K, CV_SEED, ALPHAS, N_DRAWS, DRAW_SEED = 10, 0, (0.10, 0.05), 200, 2026
CORE_SETS = {"set1": (OUT_DIR / "cores_campaign", "c1*.json"), "set2": (OUT_DIR / "cores_campaign2", "c2*.json")}


def cv_plus_fit(name, X, y, phys=phys_features):
    kf = KFold(n_splits=K, shuffle=True, random_state=CV_SEED)
    fold_of, oof, models = np.empty(len(X), int), np.empty(len(X)), []
    for f, (tr, va) in enumerate(kf.split(X)):
        m = model_pool(random_state=0, phys=phys)[name].fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        fold_of[va] = f
        models.append(m)
    return models, fold_of, oof


def cv_plus_interval(models, fold_of, resid_abs, X, alpha):
    n = len(fold_of)
    mu = np.stack([m.predict(X) for m in models])[fold_of].T            # (n_new, n)
    k_hi, k_lo = int(np.ceil((1 - alpha) * (n + 1))), int(np.floor(alpha * (n + 1)))
    hi = np.sort(mu + resid_abs[None, :], axis=1)[:, min(k_hi, n) - 1]
    lo = np.sort(mu - resid_abs[None, :], axis=1)[:, max(k_lo, 1) - 1]
    return lo, hi


def draw_rows(central_row, targets, R, rows):
    """Joint draws: central x (1 + relative residual vector), chi renormalised; returns list of flat rows."""
    out = []
    for i in rows:
        r = dict(central_row)
        for j, t in enumerate(targets):
            r[t] = central_row[t] * (1.0 + R[i, j])
        chi = np.clip([r[f"chi{g}"] for g in range(G)], 0, None)
        for g in range(G):
            r[f"chi{g}"] = float(chi[g] / chi.sum())
        out.append(r)
    return out


def core_interval(path, central_models, targets, R, seed):
    res = json.loads(path.read_text())
    cfg, core = res["cfg"], res["core"]
    bc = "vacuum" if cfg["refl"] else "reflective"
    A = res["lat_n"] * GLOBAL["pin_pitch_cm"]
    nt = core["n_nodes"]
    types = sorted(int(t) for t in res["ref_types"])
    rng = np.random.default_rng(seed)
    allt = target_names()
    central = {t: predict_rows(central_models, type_inputs(cfg, t), allt)[0] for t in types}
    ref_nodes = {t: node_from_row(res["ref_types"][str(t)]) for t in types}
    k_ref, P_ref, _ = dmg.solve(pipeline_nodes(res, ref_nodes)[0], N_CELL, A, bc=bc)
    k_ml, P_ml, _ = dmg.solve(pipeline_nodes(res, {t: node_from_row(central[t]) for t in types})[0], N_CELL, A, bc=bc)
    ks, Ps = np.empty(N_DRAWS), []
    rows = {t: rng.integers(0, R.shape[0], size=N_DRAWS) for t in types}
    drawn = {t: draw_rows(central[t], targets, R, rows[t]) for t in types}
    for m in range(N_DRAWS):
        k, P, _ = dmg.solve(pipeline_nodes(res, {t: node_from_row(drawn[t][m]) for t in types})[0], N_CELL, A, bc=bc)
        ks[m] = k
        Ps.append(P)
    Ps = np.array(Ps)
    k_lo, k_hi = np.quantile(ks, [0.05, 0.95])
    P_lo, P_hi = np.quantile(Ps, [0.05, 0.95], axis=0)
    R_ = cfg["refl"]
    fuel = np.zeros((nt, nt), bool)
    fuel[R_:R_ + cfg["core_n"], R_:R_ + cfg["core_n"]] = True
    return {"id": cfg["id"], "reflector": bool(R_), "k_ref": k_ref, "k_ml": k_ml,
            "ml_added_pcm": (k_ml - k_ref) * 1e5,
            "lo_pcm_vs_ml": (k_lo - k_ml) * 1e5, "hi_pcm_vs_ml": (k_hi - k_ml) * 1e5,
            "halfwidth_pcm": (k_hi - k_lo) / 2 * 1e5, "ref_in_90": bool(k_lo <= k_ref <= k_hi),
            "power_ref_in_90_frac": float(np.mean(((P_ref >= P_lo) & (P_ref <= P_hi))[fuel])),
            "power_halfwidth_pct_mean": float(np.mean(((P_hi - P_lo) / 2 / P_ml)[fuel]) * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="sfr_mg_surrogate")
    ap.add_argument("--data-tag", default="")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t_start = time.perf_counter()
    bundle = joblib.load(MODEL_DIR / f"{a.bundle}.joblib")
    meta = json.loads((MODEL_DIR / f"{a.bundle}.json").read_text())
    central_models = bundle["models"]
    targets = sorted(central_models, key=target_names().index)
    names = {t: meta["targets"][t]["selected_model"] for t in targets}

    df = load(f"sweep{a.data_tag}")
    idx = np.random.default_rng(SPLIT_SEED).permutation(len(df))
    n_te = int(round(TEST_FRAC * len(df)))
    te, tr = np.sort(idx[:n_te]), np.sort(idx[n_te:])
    assert len(tr) == meta["n_train"] and len(te) == meta["n_test"], "split does not match the bundle"
    X = df[INPUTS].to_numpy()

    fits = Parallel(n_jobs=a.jobs)(delayed(cv_plus_fit)(names[t], X[tr], df[t].to_numpy()[tr]) for t in targets)
    per_t, R = {}, []
    out = {"bundle": a.bundle, "k": K, "cv_seed": CV_SEED, "n_train": int(len(tr)), "n_test": int(len(te)),
           "per_target": {}, "notes": ["intervals cover a new single-run label at training statistics",
                                       "core intervals: empirical joint residual sampling, not a conformal guarantee"]}
    for t, (models, fold_of, oof) in zip(targets, fits):
        y_tr, y_te = df[t].to_numpy()[tr], df[t].to_numpy()[te]
        resid = np.abs(y_tr - oof)
        R.append((y_tr - oof) / y_tr)
        per_t[t] = {"models": models, "fold_of": fold_of, "resid_abs": resid}
        e = {"model": names[t]}
        for al in ALPHAS:
            lo, hi = cv_plus_interval(models, fold_of, resid, X[te], al)
            e[f"coverage_{int(round((1-al)*100))}"] = float(np.mean((y_te >= lo) & (y_te <= hi)))
            e[f"rel_halfwidth_pct_{int(round((1-al)*100))}"] = float(np.mean((hi - lo) / 2) / np.mean(np.abs(y_te)) * 100)
        out["per_target"][t] = e
    R = np.stack(R, axis=1)
    cov90 = np.array([out["per_target"][t]["coverage_90"] for t in targets])
    cov95 = np.array([out["per_target"][t]["coverage_95"] for t in targets])
    out["target_coverage_90"] = {"mean": float(cov90.mean()), "min": float(cov90.min()), "max": float(cov90.max()),
                                 "pooled_n": int(len(te) * len(targets))}
    out["target_coverage_95"] = {"mean": float(cov95.mean()), "min": float(cov95.min()), "max": float(cov95.max())}
    out["target_coverage_90_by_family"] = {f: float(np.mean([out["per_target"][t]["coverage_90"] for t in targets
                                                              if t.rstrip("0123456789_") == f]))
                                           for f in ("D", "Sr", "nuSf", "Sf", "chi", "S")}

    # lattice-level k_inf intervals on the test lattices
    rng = np.random.default_rng(DRAW_SEED)
    allt = target_names()
    cent = predict_rows(central_models, X[te], allt)
    in_c, in_mc, hw = [], [], []
    for i, j in enumerate(te):
        rows = rng.integers(0, R.shape[0], size=N_DRAWS)
        kk = np.array([dmg.kinf(node_from_row(r)) for r in draw_rows(cent[i], targets, R, rows)])
        lo, hi = np.quantile(kk, [0.05, 0.95])
        k_const = dmg.kinf(node_from_row(df.iloc[j]))
        in_c.append(lo <= k_const <= hi)
        in_mc.append(lo <= df["k_inf"].iloc[j] <= hi)
        hw.append((hi - lo) / 2 * 1e5)
    out["k_inf_test"] = {"coverage_90_vs_mc_constants": float(np.mean(in_c)), "coverage_90_vs_mc": float(np.mean(in_mc)),
                         "halfwidth_pcm_mean": float(np.mean(hw)), "halfwidth_pcm_range": [float(min(hw)), float(max(hw))]}
    print(f"{a.bundle}: per-target 90% coverage mean {cov90.mean():.3f} (min {cov90.min():.2f}); "
          f"k_inf 90% half-width {np.mean(hw):.0f} pcm, covers MC-constants k_inf {np.mean(in_c):.2f}, MC k_inf {np.mean(in_mc):.2f}",
          flush=True)

    # core level
    for s, (d, pat) in CORE_SETS.items():
        paths = sorted(d.glob(pat))
        rows = Parallel(n_jobs=a.jobs)(delayed(core_interval)(p, central_models, targets, R, DRAW_SEED + 7 * n)
                                       for n, p in enumerate(paths))
        hw = np.array([r["halfwidth_pcm"] for r in rows])
        out[s] = {"cores": rows, "n": len(rows), "coverage_k_ref_in_90": float(np.mean([r["ref_in_90"] for r in rows])),
                  "n_outside": int(sum(not r["ref_in_90"] for r in rows)),
                  "outside_ids": [r["id"] for r in rows if not r["ref_in_90"]],
                  "halfwidth_pcm_mean": float(hw.mean()), "halfwidth_pcm_range": [float(hw.min()), float(hw.max())],
                  "power_ref_in_90_frac_mean": float(np.mean([r["power_ref_in_90_frac"] for r in rows])),
                  "power_halfwidth_pct_mean": float(np.mean([r["power_halfwidth_pct_mean"] for r in rows]))}
        print(f"  {s}: k_ref inside 90% interval in {sum(r['ref_in_90'] for r in rows)}/{len(rows)} cores "
              f"(outside: {out[s]['outside_ids']}); half-width {hw.mean():.0f} pcm ({hw.min():.0f}-{hw.max():.0f}); "
              f"power: {out[s]['power_ref_in_90_frac_mean']*100:.0f}% of node powers inside", flush=True)
    out["wall_s"] = time.perf_counter() - t_start
    (MODEL_DIR / f"{a.bundle}_cvplus.json").write_text(json.dumps(out, indent=1))
    joblib.dump({"targets": targets, "per_target": per_t, "rel_resid": R}, MODEL_DIR / f"{a.bundle}_cvplus.joblib")


if __name__ == "__main__":
    main()
