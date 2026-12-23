"""CV+ intervals for the VTR surrogate, and interval propagation to the five full-size cores.

Same recipe as sfr_mg_cvplus.py, nothing re-tuned: 10 folds (seed 0) with the model selected in the bundle, joint relative
out-of-fold residual vectors, 200 draws (seed 2026), an independent vector per fuel type, 5th-95th percentile of k.
MOX-1/MOX-2 (m01, m02) use the stored residual vectors of surrogate v3 (sfr_mg_surrogate_v3_cvplus.joblib).
k_ref: 10x-history references (run_fullcore_refs.py). Meshes for the draws: 10 cells per square node, 4 triangles per hex
side; an interval relative to k_ML is insensitive to the mesh. The core intervals are empirical, not a conformal guarantee.

    python 04_sfr_gen_iv/fullcore_cvplus.py [--jobs 3]        # -> models/sfr_fullcore_cvplus.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import analyze_sfr_mg_cores as sq
import analyze_vtr_cores as vt
import diffusion_hex as dh
import diffusion_mg as dmg
import run_vtr_cores as vc
from project_config import MODEL_DIR
from run_sfr_mg_sweep import OUT_DIR, node_from_row, target_names
from sfr_mg_cvplus import ALPHAS, CV_SEED, DRAW_SEED, K, N_DRAWS, cv_plus_fit, cv_plus_interval, draw_rows
from train_sfr_mg_surrogate import SPLIT_SEED, TEST_FRAC, family, load, predict_rows

SQ_CELLS, HEX_SUB = 10, 4


def vtr_lattice(jobs):
    """Fold fits, per-target coverage and k_inf coverage on the test lattices."""
    bundle = joblib.load(MODEL_DIR / "vtr_mg_surrogate.joblib")
    meta = json.loads((MODEL_DIR / "vtr_mg_surrogate.json").read_text())
    models, allt = bundle["models"], target_names()
    targets = sorted(models, key=allt.index)
    out_dir, inputs, phys = family("vtr")
    df = load("sweep", out_dir)
    idx = np.random.default_rng(SPLIT_SEED).permutation(len(df))
    n_te = int(round(TEST_FRAC * len(df)))
    te, tr = np.sort(idx[:n_te]), np.sort(idx[n_te:])
    assert len(tr) == meta["n_train"] and te.tolist() == list(bundle["test_index"]), "split does not match the bundle"
    X = df[inputs].to_numpy()
    fits = Parallel(n_jobs=jobs)(delayed(cv_plus_fit)(meta["targets"][t]["selected_model"], X[tr], df[t].to_numpy()[tr], phys)
                                 for t in targets)
    cov, R = {al: [] for al in ALPHAS}, []
    for t, (fold_models, fold_of, oof) in zip(targets, fits):
        y_tr, y_te = df[t].to_numpy()[tr], df[t].to_numpy()[te]
        R.append((y_tr - oof) / y_tr)
        for al in ALPHAS:
            lo, hi = cv_plus_interval(fold_models, fold_of, np.abs(y_tr - oof), X[te], al)
            cov[al].append(float(np.mean((y_te >= lo) & (y_te <= hi))))
    R = np.stack(R, axis=1)
    rng = np.random.default_rng(DRAW_SEED)
    cent, in_c, in_mc, hw = predict_rows(models, X[te], allt), [], [], []
    for i, j in enumerate(te):
        kk = [dmg.kinf(node_from_row(r)) for r in draw_rows(cent[i], targets, R, rng.integers(0, len(R), N_DRAWS))]
        lo, hi = np.quantile(kk, [0.05, 0.95])
        in_c.append(lo <= dmg.kinf(node_from_row(df.iloc[j])) <= hi)
        in_mc.append(lo <= df["k_inf"].iloc[j] <= hi)
        hw.append((hi - lo) / 2 * 1e5)
    lat = {"n_train": len(tr), "n_test": len(te),
           **{f"target_coverage_{round((1 - al) * 100)}": {"mean": float(np.mean(c)), "min": float(min(c)), "max": float(max(c))}
              for al, c in cov.items()},
           "k_inf_coverage_90_vs_mc_constants": float(np.mean(in_c)), "k_inf_coverage_90_vs_mc": float(np.mean(in_mc)),
           "k_inf_halfwidth_pcm": {"mean": float(np.mean(hw)), "min": float(min(hw)), "max": float(max(hw))}}
    return lat, models, targets, R


def setup(cid):
    """(reference rows by type, inputs by type, solver nodes-by-type -> (k, powers of the fuel nodes))."""
    if cid[0] == "m":
        res = json.loads((OUT_DIR / "cores_fullcore" / f"{cid}.json").read_text())
        cfg, A = res["cfg"], res["lat_n"] * sq.GLOBAL["pin_pitch_cm"]
        ref = {int(t): json.loads((OUT_DIR / "fullcore_refs_hs" / f"{cid}_t{t}.json").read_text()) for t in res["ref_types"]}
        n, R = cfg["core_n"], cfg["refl"]

        def solve(fuel):
            k, P, _ = dmg.solve(sq.pipeline_nodes(res, fuel)[0], SQ_CELLS, A, bc="vacuum")
            return k, np.asarray(P)[R:R + n, R:R + n].ravel()
        return ref, {t: sq.type_inputs(cfg, t) for t in ref}, solve
    res = json.loads((vc.CORE_DIR / f"{cid}.json").read_text())
    ref, inner = vt.load_references(res, "hs")
    fuel_pos = [p for p, ch in vc.layout().items() if ch == "F"]
    mesh = dh.build_mesh(list(vc.layout()), HEX_SUB, vt.ASSEMBLY_PITCH)

    def solve(fuel):
        k, P = dh.solve(vt.pipeline_nodes(res, fuel, inner), HEX_SUB, vt.ASSEMBLY_PITCH, bc="vacuum", mesh=mesh)[:2]
        return k, np.array([P[p] for p in fuel_pos])
    return ref, {t: np.array([[res["cfg"]["types"][t][q] for q in vt.INPUTS]]) for t in ref}, solve


def core_interval(cid, models, targets, R, seed):
    ref, X, solve = setup(cid)
    allt, rng = target_names(), np.random.default_rng(seed)
    cent = {t: predict_rows(models, X[t], allt)[0] for t in sorted(ref)}
    k_ref, P_ref = solve({t: node_from_row(ref[t]) for t in ref})
    k_ml, P_ml = solve({t: node_from_row(cent[t]) for t in ref})
    drawn = {t: draw_rows(cent[t], targets, R, rng.integers(0, len(R), N_DRAWS)) for t in cent}
    out = [solve({t: node_from_row(drawn[t][m]) for t in drawn}) for m in range(N_DRAWS)]
    lo, hi = np.quantile([o[0] for o in out], [0.05, 0.95])
    Plo, Phi = np.quantile(np.array([o[1] for o in out]), [0.05, 0.95], axis=0)
    return {"id": cid, "ml_added_pcm": (k_ml - k_ref) * 1e5, "lo_pcm_vs_ml": (lo - k_ml) * 1e5, "hi_pcm_vs_ml": (hi - k_ml) * 1e5,
            "halfwidth_pcm": (hi - lo) / 2 * 1e5, "ref_in_90": bool(lo <= k_ref <= hi),
            "power_ref_in_90_frac": float(np.mean((P_ref >= Plo) & (P_ref <= Phi))),
            "power_halfwidth_pct_mean": float(np.mean((Phi - Plo) / 2 / P_ml) * 100)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    lat, models, targets, R = vtr_lattice(a.jobs)
    print("VTR lattice level:", json.dumps(lat), flush=True)
    mox = joblib.load(MODEL_DIR / "sfr_mg_surrogate_v3.joblib")["models"]
    st = joblib.load(MODEL_DIR / "sfr_mg_surrogate_v3_cvplus.joblib")
    jobs = [("m01", mox, st["targets"], st["rel_resid"]), ("m02", mox, st["targets"], st["rel_resid"])]
    jobs += [(v, models, targets, R) for v in ("v01", "v02", "v03")]
    rows = Parallel(n_jobs=a.jobs)(delayed(core_interval)(*j, DRAW_SEED + 7 * n) for n, j in enumerate(jobs))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    (MODEL_DIR / "sfr_fullcore_cvplus.json").write_text(json.dumps(
        {"k": K, "cv_seed": CV_SEED, "draws": N_DRAWS, "vtr_lattice": lat, "cores": rows}, indent=1))


if __name__ == "__main__":
    main()
