"""Publication-grade accuracy report for the assembly group-constant surrogate.

Fixes three presentation problems of the in-trainer evaluation:
  1. all learnable targets are reported (chi1 is identically 1 and is excluded; Ss2to1 is shown, not hidden);
  2. the comparison floor is the MEASURED Monte Carlo noise of every constant (repeat-seed study,
     run_validation_sets.py noise) and the expected MAE of a perfect model on noisy labels
     (sqrt(2/pi) * sigma), not the mean per-case sigma of k_inf;
  3. the surrogate is also scored on a HIGH-STATISTICS test set (run_validation_sets.py highstat) where
     the label noise is small enough for the surrogate's own error to be resolved.

Inputs : data/processed/assembly_groupconst_500.csv, assembly_label_noise.csv, assembly_highstat_test*.csv,
         models/assembly_groupconst_surrogate.joblib, models/assembly_groupconst_evaluation.json
Outputs: models/assembly_report.json, paper/tables/assembly_targets.tex (if paper/ exists)
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import INPUTS, UQ_TARGETS, AssemblyUQ, load_split

TRAIN_ACTIVE = 16000 * 30           # active histories of one training lattice run
HS_ACTIVE = 100000 * 40
ROOT = Path(__file__).resolve().parents[1]


def label_noise_rel():
    """Relative std (fraction of the value) of one training-quality run, per target, pooled over states."""
    f = PROCESSED_DATA_DIR / "assembly_label_noise.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    out = {}
    for t in UQ_TARGETS:
        v = []
        for _, g in d.groupby("state_tag"):
            if len(g) >= 3:
                v.append((g[t].std(ddof=1) / abs(g[t].mean())) ** 2)
        out[t] = float(np.sqrt(np.mean(v))) if v else None
    out["_n_runs"] = int(len(d))
    return out


def main():
    ensure_project_dirs()
    uq = AssemblyUQ()
    df_tr, df_te = load_split()
    X_tr, X_te = df_tr[INPUTS].values.astype(float), df_te[INPUTS].values.astype(float)
    noise = label_noise_rel()
    ev = json.loads((MODEL_DIR / "assembly_groupconst_evaluation.json").read_text())

    hs_files = sorted(glob.glob(str(PROCESSED_DATA_DIR / "assembly_highstat_test*.csv")))
    hs = pd.concat([pd.read_csv(f) for f in hs_files], ignore_index=True) if hs_files else None
    hs_pred = uq.predict([r for r in hs[INPUTS].to_dict("records")]) if hs is not None else None

    rows = {}
    for t in UQ_TARGETS:
        y = df_te[t].values.astype(float)
        yhat = uq.central[t].predict(X_te)
        lin = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1e-3))]).fit(X_tr, df_tr[t].values.astype(float))
        scale = float(np.mean(np.abs(y)))
        r = {"model": ev["targets"][t]["selected_model"],
             "test_rel_mae_pct": float(np.mean(np.abs(yhat - y)) / scale * 100),
             "test_rel_rmse_pct": float(np.sqrt(np.mean((yhat - y) ** 2)) / scale * 100),
             "test_r2": float(1 - np.sum((yhat - y) ** 2) / np.sum((y - y.mean()) ** 2)),
             "linear_rel_mae_pct": float(np.mean(np.abs(lin.predict(X_te) - y)) / scale * 100)}
        r["gain_over_linear"] = r["linear_rel_mae_pct"] / r["test_rel_mae_pct"]
        if noise and noise.get(t) is not None:
            s = noise[t] * 100
            r["label_noise_rel_std_pct"] = s
            r["perfect_model_expected_rel_mae_pct"] = float(np.sqrt(2 / np.pi) * s)
            r["intrinsic_rel_rmse_pct"] = float(np.sqrt(max(r["test_rel_rmse_pct"] ** 2 - s ** 2, 0.0)))
        if hs is not None:
            yh = hs[t].values.astype(float)
            ph = hs_pred[t]
            sc = float(np.mean(np.abs(yh)))
            r["hs_rel_mae_pct"] = float(np.mean(np.abs(ph - yh)) / sc * 100)
            r["hs_rel_rmse_pct"] = float(np.sqrt(np.mean((ph - yh) ** 2)) / sc * 100)
            r["hs_rel_bias_pct"] = float(np.mean(ph - yh) / sc * 100)
            if noise and noise.get(t) is not None:
                s_hs = noise[t] * 100 * np.sqrt(TRAIN_ACTIVE / HS_ACTIVE)
                r["hs_label_noise_rel_std_pct"] = float(s_hs)
                r["hs_intrinsic_rel_rmse_pct"] = float(np.sqrt(max(r["hs_rel_rmse_pct"] ** 2 - s_hs ** 2, 0.0)))
        rows[t] = r

    # k_inf in pcm, using per-case sigma where it is known
    y = df_te["k_inf"].values
    yhat = uq.central["k_inf"].predict(X_te)
    kinf = {"test_mae_pcm": float(np.mean(np.abs(yhat - y)) * 1e5),
            "test_rmse_pcm": float(np.sqrt(np.mean((yhat - y) ** 2)) * 1e5),
            "label_noise_rms_pcm": float(np.sqrt(np.mean(df_te["k_inf_std"].values ** 2)) * 1e5),
            "perfect_model_expected_mae_pcm": float(np.mean(np.sqrt(2 / np.pi) * df_te["k_inf_std"].values) * 1e5)}
    kinf["intrinsic_rmse_pcm"] = float(np.sqrt(max(kinf["test_rmse_pcm"] ** 2 - kinf["label_noise_rms_pcm"] ** 2, 0)))
    if hs is not None:
        p = hs_pred["k_inf"]
        kinf.update({"hs_n": int(len(hs)), "hs_mae_pcm": float(np.mean(np.abs(p - hs.k_inf)) * 1e5),
                     "hs_rmse_pcm": float(np.sqrt(np.mean((p - hs.k_inf) ** 2)) * 1e5),
                     "hs_bias_pcm": float(np.mean(p - hs.k_inf) * 1e5),
                     "hs_label_noise_rms_pcm": float(np.sqrt(np.mean(hs.k_inf_std.values ** 2)) * 1e5)})
        kinf["hs_intrinsic_rmse_pcm"] = float(np.sqrt(max(kinf["hs_rmse_pcm"] ** 2 - kinf["hs_label_noise_rms_pcm"] ** 2, 0)))
    # Repeat-seed check of OpenMC's reported k_inf sigma (inter-generation correlation makes the batch
    # estimate optimistic). The empirical spread is the honest noise level; both are reported.
    f_noise = PROCESSED_DATA_DIR / "assembly_label_noise.csv"
    if f_noise.exists():
        dn = pd.read_csv(f_noise)
        grp = [g for _, g in dn.groupby("state_tag") if len(g) >= 3]
        if grp:
            from scipy import stats as _st
            ss = sum(float(((g.k_inf - g.k_inf.mean()) ** 2).sum()) for g in grp)
            dof = sum(len(g) - 1 for g in grp)
            s_obs = np.sqrt(ss / dof)
            s_rep = float(np.sqrt(np.mean(np.concatenate([g.k_inf_std.values for g in grp]) ** 2)))
            ratio = s_obs / s_rep
            ci = np.sqrt(dof / _st.chi2.ppf([0.975, 0.025], dof)) * ratio
            kinf["repeat_seed_sigma_pcm"] = float(s_obs * 1e5)
            kinf["reported_sigma_same_runs_pcm"] = float(s_rep * 1e5)
            kinf["sigma_ratio_repeat_over_reported"] = float(ratio)
            kinf["sigma_ratio_95ci"] = [float(ci[0]), float(ci[1])]
            kinf["sigma_ratio_chi2_p_one_sided"] = float(_st.chi2.sf(ss / s_rep ** 2, dof))
            sig_t = np.sqrt(np.mean(df_te["k_inf_std"].values ** 2)) * ratio
            kinf["perfect_model_expected_mae_pcm_repeat_sigma"] = float(np.sqrt(2 / np.pi) * sig_t * 1e5)
            kinf["intrinsic_rmse_pcm_repeat_sigma"] = float(np.sqrt(max(kinf["test_rmse_pcm"] ** 2 - (sig_t * 1e5) ** 2, 0)))
            if hs is not None:
                sig_h = kinf["hs_label_noise_rms_pcm"] * ratio
                kinf["hs_label_noise_rms_pcm_repeat_sigma"] = float(sig_h)
                kinf["hs_intrinsic_rmse_pcm_repeat_sigma"] = float(np.sqrt(max(kinf["hs_rmse_pcm"] ** 2 - sig_h ** 2, 0)))
    out = {"n_train": len(df_tr), "n_test": len(df_te), "n_highstat": 0 if hs is None else int(len(hs)),
           "label_noise_runs": None if noise is None else noise["_n_runs"],
           "per_target": rows, "k_inf_pcm": kinf,
           "note": "chi1 excluded (identically 1). Noise columns need assembly_label_noise.csv; hs_* need "
                   "assembly_highstat_test*.csv. intrinsic = sqrt(max(RMSE^2 - noise^2, 0))."}
    (MODEL_DIR / "assembly_report.json").write_text(json.dumps(out, indent=2))

    print(f"{'target':8s} {'model':11s} {'testMAE%':>9s} {'lin%':>7s} {'gain':>5s} {'noise%':>8s} {'perf%':>7s} {'HS MAE%':>8s}")
    for t, r in rows.items():
        print(f"{t:8s} {r['model']:11s} {r['test_rel_mae_pct']:9.3f} {r['linear_rel_mae_pct']:7.3f} "
              f"{r['gain_over_linear']:5.1f} {r.get('label_noise_rel_std_pct', float('nan')):8.3f} "
              f"{r.get('perfect_model_expected_rel_mae_pct', float('nan')):7.3f} {r.get('hs_rel_mae_pct', float('nan')):8.3f}")
    print("k_inf:", json.dumps(kinf, indent=1))

    tdir = ROOT / "paper" / "tables"
    if (ROOT / "paper").exists():
        tdir.mkdir(exist_ok=True)
        lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
                 r"Target & Model & Test relMAE (\%) & Linear (\%) & MC noise (\%) & HS relMAE (\%) & HS intrinsic (\%) \\",
                 r"\midrule"]
        for t, r in rows.items():
            f = lambda k: ("--" if k not in r else f"{r[k]:.3f}")
            lines.append(f"{t.replace('_', r'\_')} & {r['model'].replace('_', ' ')} & {r['test_rel_mae_pct']:.3f} & "
                         f"{r['linear_rel_mae_pct']:.3f} & {f('label_noise_rel_std_pct')} & {f('hs_rel_mae_pct')} & "
                         f"{f('hs_intrinsic_rel_rmse_pct')} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "assembly_targets.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
