"""Analyse the extra validation sets produced by run_validation_sets.py.

  1. label noise        (assembly_label_noise*.csv)    -> label_noise.py
  2. high-statistics    (assembly_highstat_test*.csv)  -> report_assembly_surrogate.py
  3. out-of-distribution (assembly_ood*.csv)           -> per-family error, CV+ coverage, distance outside box
  4. branch-table baseline (assembly_branch_table*.csv) -> 3-level 4-parameter table (81 nodes) versus the
     surrogate on 30 independent test points, with the classical alternatives:
        * full multilinear interpolation of the 81-node table,
        * one-at-a-time (OAT) piecewise-linear table (9 nodes), the classical "branch" approximation,
        * quadratic ridge fitted to the 81 nodes,
        * the 8-D surrogate trained on 375 cases (evaluated at the nominal values of the other 4 inputs).

Outputs: models/validation_sets_analysis.json, figures/assembly_ood.png, figures/assembly_branch_baseline.png,
         paper/tables/assembly_ood.tex, paper/tables/assembly_branch.tex (if paper/ exists)
"""
from __future__ import annotations

import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import FIGURE_DIR, MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from run_validation_sets import BASE_RANGES, NOMINAL
from surrogate_uq import INPUTS, UQ_TARGETS, AssemblyUQ
from analyze_core_campaign import xn_excess_from_training
from surrogate_variants import kinf_formula

XN = None   # in-group (n,xn) excess, set in main()

ROOT = Path(__file__).resolve().parents[1]
GC12 = [t for t in UQ_TARGETS if t not in ("k_inf", "Ss2to1")]      # Ss2to1 reported separately (noisy)
TABLE_VARS = ["fuel_temperature_K", "moderator_density_g_cm3", "moderator_temperature_K", "boron_ppm"]
LEVELS = {"fuel_temperature_K": (600.0, 900.0, 1200.0), "moderator_density_g_cm3": (0.65, 0.715, 0.78),
          "moderator_temperature_K": (560.0, 580.0, 600.0), "boron_ppm": (0.0, 900.0, 1800.0)}


def load(name):
    files = sorted(glob.glob(str(PROCESSED_DATA_DIR / f"{name}*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def metrics(pred, df):
    """k_inf MAE (pcm), mean relMAE (%) over the 11 group constants, Ss2to1 relMAE (%)."""
    out = {"n": int(len(df)),
           "k_inf_mae_pcm": float(np.mean(np.abs(pred["k_inf"] - df["k_inf"].values)) * 1e5),
           "k_inf_bias_pcm": float(np.mean(pred["k_inf"] - df["k_inf"].values) * 1e5),
           "gc_mean_rel_mae_pct": float(np.mean([np.mean(np.abs(pred[t] - df[t].values)) / np.mean(np.abs(df[t].values))
                                                 for t in GC12]) * 100),
           "Ss2to1_rel_mae_pct": float(np.mean(np.abs(pred["Ss2to1"] - df["Ss2to1"].values)) /
                                       np.mean(np.abs(df["Ss2to1"].values)) * 100)}
    if XN is not None and all(t in pred for t in ("Sa1", "Sa2", "Ss1to2", "Ss2to1", "nuSf1", "nuSf2")):
        # composite route: k_inf from the predicted constants with the (n,xn)-consistent removal
        kc = kinf_formula({t: np.asarray(pred[t]) for t in ("Sa1", "Sa2", "Ss1to2", "Ss2to1", "nuSf1", "nuSf2")},
                          pred.get("x1", XN))                       # a gain per state (tallied_gain_results.py) or the constant
        dc = (kc - df["k_inf"].values) * 1e5
        out["k_inf_composite_xn_mae_pcm"] = float(np.mean(np.abs(dc)))
        out["k_inf_composite_xn_bias_pcm"] = float(np.mean(dc))
    if "k_inf_std" in df:
        out["label_noise_rms_pcm"] = float(np.sqrt(np.mean(df["k_inf_std"].values ** 2)) * 1e5)
    return out


def box_excess(df):
    """Largest fractional excursion outside the training box over the 8 inputs (0 inside)."""
    ex = np.zeros(len(df))
    for k, (lo, hi) in BASE_RANGES.items():
        v = df[k].values
        ex = np.maximum(ex, np.maximum((lo - v) / (hi - lo), (v - hi) / (hi - lo)))
    return np.maximum(ex, 0.0)


def analyse_ood(uq):
    d = load("assembly_ood")
    if d is None:
        return None
    res = {}
    for fam, g in d.groupby("family"):
        pred = uq.predict(g[INPUTS].to_dict("records"))
        m = metrics(pred, g)
        m["box_excess_mean_fraction"] = float(box_excess(g).mean())
        for alpha in (0.10,):
            iv = uq.interval(g[INPUTS].to_dict("records"), alpha)
            cov = [np.mean((g[t].values >= iv[t][0]) & (g[t].values <= iv[t][1])) for t in UQ_TARGETS]
            m[f"coverage_{int((1 - alpha) * 100)}"] = float(np.mean(cov))
        res[fam] = m
    return res


def analyse_table(uq):
    d = load("assembly_branch_table")
    if d is None:
        return None
    nodes = d[d["role"] == "node"].copy()
    test = d[d["role"] == "test"].copy()
    if len(nodes) < 81 or len(test) < 5:
        return {"status": f"incomplete ({len(nodes)} nodes, {len(test)} test points)"}
    # order nodes on the 3^4 grid
    shape = (3, 3, 3, 3)
    grids = {}
    for t in UQ_TARGETS:
        G = np.zeros(shape)
        for _, r in nodes.iterrows():
            idx = tuple(int(c) for c in str(r["idx"]).zfill(4))
            G[idx] = r[t]
        grids[t] = G
    axes = tuple(np.array(LEVELS[v]) for v in TABLE_VARS)
    Xt = test[TABLE_VARS].values.astype(float)
    centre = (1, 1, 1, 1)

    def multilinear(t):
        return RegularGridInterpolator(axes, grids[t])(Xt)

    def oat(t):
        base = grids[t][centre]
        out = np.full(len(Xt), base)
        for a in range(4):
            ids = [1, 1, 1, 1]
            line = []
            for lv in range(3):
                ids[a] = lv
                line.append(grids[t][tuple(ids)])
            out = out + (np.interp(Xt[:, a], axes[a], line) - base)
        return out

    nodes_X = nodes[TABLE_VARS].values.astype(float)

    def quad(t):
        m = Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                      ("reg", Ridge(alpha=1e-6))]).fit(nodes_X, nodes[t].values)
        return m.predict(Xt)

    states = []
    for _, r in test.iterrows():
        s = dict(NOMINAL)
        s.update({k: float(r[k]) for k in TABLE_VARS})
        states.append(s)
    sur = uq.predict(states)

    approaches = {"surrogate_8D_375_cases": sur,
                  "multilinear_table_81_nodes": {t: multilinear(t) for t in UQ_TARGETS},
                  "OAT_linear_table_9_nodes": {t: oat(t) for t in UQ_TARGETS},
                  "quadratic_fit_81_nodes": {t: quad(t) for t in UQ_TARGETS}}
    res = {"n_nodes": int(len(nodes)), "n_test": int(len(test)),
           "node_label_noise_rms_pcm": float(np.sqrt(np.mean(nodes["k_inf_std"].values ** 2)) * 1e5)}
    for name, p in approaches.items():
        res[name] = metrics(p, test)
    res["note"] = ("Test points are 30 independent high-statistics runs inside the 4-parameter table range at "
                   "nominal enrichment and geometry. The 8-D surrogate was trained on 375 cases spanning all 8 "
                   "inputs, i.e. it is NOT a specialised 4-D model; table nodes are 32000-particle runs.")
    return res


def figures(ood, tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if ood:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        fams = list(ood)
        ax[0].bar(fams, [ood[f]["k_inf_mae_pcm"] for f in fams], color="#1e6091")
        ax[0].set_ylabel("k_inf MAE (pcm)"); ax[0].tick_params(axis="x", rotation=40)
        ax[1].bar(fams, [ood[f]["gc_mean_rel_mae_pct"] for f in fams], color="#c0392b")
        ax[1].set_ylabel("mean group-constant relMAE (%)"); ax[1].tick_params(axis="x", rotation=40)
        fig.tight_layout(); fig.savefig(FIGURE_DIR / "assembly_ood.png", dpi=170); plt.close(fig)
    if tab and "surrogate_8D_375_cases" in tab:
        names = [k for k in tab if isinstance(tab[k], dict) and "k_inf_mae_pcm" in tab[k]]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].bar(names, [tab[n]["k_inf_mae_pcm"] for n in names], color="#1e6091")
        ax[0].axhline(tab["surrogate_8D_375_cases"].get("label_noise_rms_pcm", 0) * np.sqrt(2 / np.pi),
                      color="k", ls="--", lw=1, label="perfect-model MAE (label noise)")
        ax[0].set_ylabel("k_inf MAE (pcm)"); ax[0].tick_params(axis="x", rotation=30); ax[0].legend(fontsize=7)
        ax[1].bar(names, [tab[n]["gc_mean_rel_mae_pct"] for n in names], color="#c0392b")
        ax[1].set_ylabel("mean group-constant relMAE (%)"); ax[1].tick_params(axis="x", rotation=30)
        fig.tight_layout(); fig.savefig(FIGURE_DIR / "assembly_branch_baseline.png", dpi=170); plt.close(fig)


def tables(ood, tab):
    if not (ROOT / "paper").exists():
        return
    tdir = ROOT / "paper" / "tables"
    tdir.mkdir(exist_ok=True)
    if ood:
        L = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Family & $n$ & $k_\infty$ MAE (pcm) & GC relMAE (\%) & 90\% coverage \\", r"\midrule"]
        for f, m in ood.items():
            L.append(f"{f.replace('_', ' ')} & {m['n']} & {m['k_inf_mae_pcm']:.0f} & "
                     f"{m['gc_mean_rel_mae_pct']:.3f} & {m['coverage_90']:.2f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "assembly_ood.tex").write_text("\n".join(L))
    if tab and "surrogate_8D_375_cases" in tab:
        L = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Approach & $k_\infty$ MAE (pcm) & GC relMAE (\%) & $\Sigma_{s,2\to1}$ relMAE (\%) \\", r"\midrule"]
        for n, m in tab.items():
            if isinstance(m, dict) and "k_inf_mae_pcm" in m:
                L.append(f"{n.replace('_', ' ')} & {m['k_inf_mae_pcm']:.0f} & {m['gc_mean_rel_mae_pct']:.3f} & "
                         f"{m['Ss2to1_rel_mae_pct']:.2f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "assembly_branch.tex").write_text("\n".join(L))


def main():
    global XN
    ensure_project_dirs()
    XN = xn_excess_from_training()[0]
    uq = AssemblyUQ()
    ood, tab = analyse_ood(uq), analyse_table(uq)
    out = {"ood": ood, "branch_table": tab}
    (MODEL_DIR / "validation_sets_analysis.json").write_text(json.dumps(out, indent=2))
    figures(ood, tab)
    tables(ood, tab)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
