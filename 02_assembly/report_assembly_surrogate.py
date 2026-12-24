"""Publication-grade accuracy report for the assembly group-constant surrogate.

Fixes three presentation problems of the in-trainer evaluation:
  1. all learnable targets are reported (chi1 is identically 1 and is excluded; Ss2to1 is shown, not hidden);
  2. the comparison floor is the MEASURED Monte Carlo noise of every constant (scatter of the single-run
     lattices about a response surface, label_noise.py) and the expected MAE of a perfect model on noisy
     labels (sqrt(2/pi) * sigma), not the mean per-case sigma of k_inf;
  3. the surrogate is also scored on a HIGH-STATISTICS test set (run_validation_sets.py highstat) where
     the label noise is small enough for the surrogate's own error to be resolved.

Inputs : data/processed/assembly_groupconst_500*.csv, assembly_highstat_test*.csv,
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
from label_noise import TRAIN_ACTIVE, noise_vectors, relative_sd
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import INPUTS, UQ_TARGETS, AssemblyUQ, load_split

HS_ACTIVE = 100000 * 40
ROOT = Path(__file__).resolve().parents[1]


def main():
    ensure_project_dirs()
    uq = AssemblyUQ()
    df_tr, df_te = load_split()
    X_tr, X_te = df_tr[INPUTS].values.astype(float), df_te[INPUTS].values.astype(float)
    noise = relative_sd(UQ_TARGETS)                 # one training-statistics run, fraction of the value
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
            s_hs = noise[t] * 100 * np.sqrt(TRAIN_ACTIVE / HS_ACTIVE)
            r["hs_label_noise_rel_std_pct"] = float(s_hs)
            r["hs_intrinsic_rel_rmse_pct"] = float(np.sqrt(max(r["hs_rel_rmse_pct"] ** 2 - s_hs ** 2, 0.0)))
        rows[t] = r

    # k_inf in pcm, with the uncertainty OpenMC reports (label_noise.py finds it right within 5 %)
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
    out = {"n_train": len(df_tr), "n_test": len(df_te), "n_highstat": 0 if hs is None else int(len(hs)),
           "label_noise_lattices": len(noise_vectors(UQ_TARGETS)),
           "per_target": rows, "k_inf_pcm": kinf,
           "note": "chi1 excluded (identically 1). Noise: label_noise.py; hs_* need "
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
