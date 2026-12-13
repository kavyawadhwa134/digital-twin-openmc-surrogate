"""Learning curves: how many lattice calculations does the assembly surrogate need?

Trains linear ridge, quadratic ridge and GPR (Matern 5/2 + white noise) on random subsets of the training
pool of increasing size and evaluates each on the SAME held-out test cases as the headline evaluation
(train_assembly_surrogate.py split). This gives the error-versus-budget comparison that decides
whether the machine-learned map beats the simplest classical parameterisation (a first-order
branch/response-surface model) at equal cost, and how fast it converges to the Monte Carlo label noise.

Outputs: models/assembly_learning_curves.json, figures/assembly_learning_curves.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import FIGURE_DIR, MODEL_DIR, ensure_project_dirs
from surrogate_uq import INPUTS, UQ_TARGETS, load_split
from train_assembly_surrogate import SubsampledGPR

SIZES = [20, 40, 80, 160, 280, 375]
REPEATS = 5
GPR_TARGETS = ["k_inf", "D1", "Sa2", "nuSf2"]


def make(name):
    if name == "linear":
        return Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1e-3))])
    if name == "quad_ridge":
        return Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                         ("reg", Ridge(alpha=0.1))])
    return Pipeline([("sc", StandardScaler()),
                     ("m", SubsampledGPR(kernel=Matern(nu=2.5) + WhiteKernel(), cap=300, random_state=0))])


def main():
    ensure_project_dirs()
    df_tr, df_te = load_split()
    X_tr, X_te = df_tr[INPUTS].values.astype(float), df_te[INPUTS].values.astype(float)
    out = {"sizes": SIZES, "repeats": REPEATS, "targets": {}}
    t0 = time.perf_counter()
    for tgt in UQ_TARGETS:
        y_tr, y_te = df_tr[tgt].values.astype(float), df_te[tgt].values.astype(float)
        scale = np.mean(np.abs(y_te))
        out["targets"][tgt] = {}
        for name in ("linear", "quad_ridge", "gpr_matern"):
            if name == "gpr_matern" and tgt not in GPR_TARGETS:
                continue
            curve = []
            for n in SIZES:
                errs = []
                for rep in range(REPEATS if n < len(X_tr) else 1):
                    idx = np.random.default_rng(100 * rep + n).choice(len(X_tr), n, replace=False)
                    m = make(name).fit(X_tr[idx], y_tr[idx])
                    errs.append(np.mean(np.abs(m.predict(X_te) - y_te)) / scale * 100)
                curve.append({"n": n, "rel_mae_pct_mean": float(np.mean(errs)),
                              "rel_mae_pct_std": float(np.std(errs))})
            out["targets"][tgt][name] = curve
        print(f"  {tgt:8s} done ({time.perf_counter()-t0:.0f}s)", flush=True)
    out["k_inf_mae_pcm"] = {}
    y_tr, y_te = df_tr["k_inf"].values, df_te["k_inf"].values
    for name in ("linear", "quad_ridge", "gpr_matern"):
        c = []
        for n in SIZES:
            e = []
            for rep in range(REPEATS if n < len(X_tr) else 1):
                idx = np.random.default_rng(100 * rep + n).choice(len(X_tr), n, replace=False)
                m = make(name).fit(X_tr[idx], y_tr[idx])
                e.append(np.mean(np.abs(m.predict(X_te) - y_te)) * 1e5)
            c.append({"n": n, "mae_pcm_mean": float(np.mean(e)), "mae_pcm_std": float(np.std(e))})
        out["k_inf_mae_pcm"][name] = c
    out["k_inf_label_noise_expected_mae_pcm"] = float(np.mean(np.sqrt(2 / np.pi) * df_te["k_inf_std"].values) * 1e5)
    (MODEL_DIR / "assembly_learning_curves.json").write_text(json.dumps(out, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    colors = {"linear": "#8a8a8a", "quad_ridge": "#1e6091", "gpr_matern": "#c0392b"}
    for name, c in out["k_inf_mae_pcm"].items():
        n = [p["n"] for p in c]
        ax[0].errorbar(n, [p["mae_pcm_mean"] for p in c], yerr=[p["mae_pcm_std"] for p in c],
                       marker="o", ms=4, lw=1, color=colors[name], label=name.replace("_", " "))
    ax[0].axhline(out["k_inf_label_noise_expected_mae_pcm"], color="k", ls="--", lw=1,
                  label="expected MAE of a perfect model (label noise)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("lattice calculations used for training"); ax[0].set_ylabel("k_inf test MAE (pcm)")
    ax[0].set_title("k_inf: error versus training budget"); ax[0].legend(fontsize=7)
    for name in ("linear", "quad_ridge"):
        n = SIZES
        mean_curve = [np.mean([out["targets"][t][name][i]["rel_mae_pct_mean"]
                               for t in UQ_TARGETS if t != "Ss2to1"]) for i in range(len(n))]
        ax[1].plot(n, mean_curve, "o-", ms=4, color=colors[name], label=name.replace("_", " "))
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("lattice calculations used for training")
    ax[1].set_ylabel("mean relative MAE over 12 group constants (%)")
    ax[1].set_title("group constants: error versus training budget"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assembly_learning_curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    for name, c in out["k_inf_mae_pcm"].items():
        print(name, [(p["n"], round(p["mae_pcm_mean"])) for p in c])
    print("expected MAE of a perfect model:", round(out["k_inf_label_noise_expected_mae_pcm"]), "pcm")


if __name__ == "__main__":
    main()
