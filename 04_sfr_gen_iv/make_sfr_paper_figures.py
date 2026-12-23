"""Numbers and figures for the fast-reactor (SFR) multigroup paper. Reads models/*.json (and the stored lattice CSVs
for the removal-form figure) only; runs no transport.

Bootstrap over cores (10,000 resamples, seed 11) for: rms of the ML-added k_eff term (v2, v3), rms of the
reference-constant noise effect, the paired v3/v2 rms ratio, and the surrogate's own term by quadrature,
sqrt(rms_ML^2 - rms_noise^2), with the fraction of resamples where that variance is <= 0 and a one-sided 95 % upper bound.

Also the CV+ intervals (models/<bundle>_cvplus.json, sfr_mg_cvplus.py).\n\nOutputs: models/sfr_paper_numbers.json, figures/sfr_paper_fig_{removal,layouts,decomposition,ml_added,types,cvplus}.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import FIGURE_DIR, MODEL_DIR
from run_sfr_mg_sweep import OUT_DIR
from check_sfr_removal_forms import forms

B, SEED = 10_000, 11
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
J = lambda n: json.loads((MODEL_DIR / f"{n}.json").read_text())


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def boot(ml, noise, ml_ref=None, rng=None):
    ml, noise = np.asarray(ml, float), np.asarray(noise, float)
    idx = rng.integers(0, len(ml), size=(B, len(ml)))
    r_ml, r_no = rms(ml[idx], 1), rms(noise[idx], 1)
    var = r_ml ** 2 - r_no ** 2
    out = {"n": len(ml), "rms_ml": float(rms(ml)), "rms_ml_ci95": np.percentile(r_ml, [2.5, 97.5]).tolist(),
           "mean_ml": float(ml.mean()), "max_abs_ml": float(np.abs(ml).max()),
           "rms_noise": float(rms(noise)), "rms_noise_ci95": np.percentile(r_no, [2.5, 97.5]).tolist(),
           "intrinsic_rms": float(np.sqrt(max(rms(ml) ** 2 - rms(noise) ** 2, 0.0))),
           "intrinsic_var_le0_frac": float(np.mean(var <= 0)),
           "intrinsic_upper95": float(np.percentile(np.sqrt(np.clip(var, 0, None)), 95)),
           "intrinsic_ci95": np.percentile(np.sqrt(np.clip(var, 0, None)), [2.5, 97.5]).tolist()}
    if ml_ref is not None:
        ratio = r_ml / rms(np.asarray(ml_ref, float)[idx], 1)
        out["ratio_to_ref_rms"] = float(rms(ml) / rms(ml_ref))
        out["ratio_ci95"] = np.percentile(ratio, [2.5, 97.5]).tolist()
        out["ratio_lt1_frac"] = float(np.mean(ratio < 1))
    return out


def terms(d):
    c = d["configs"]
    g = lambda k: np.array([r[k] for r in c])
    return {k: g(k) for k in ("spatial_pcm", "environment_pcm", "classical_total_pcm", "xn_balance_term_pcm",
                             "ml_added_pcm", "ref_constant_noise_pcm", "k_mc_std_pcm")}, c


def main():
    rng = np.random.default_rng(SEED)
    s1v2, s1v3, s2v2, s2v3 = (J(n) for n in ("sfr_mg_core_campaign", "sfr_mg_core_campaign_v3_posthoc",
                                              "sfr_mg_core_campaign2_v2", "sfr_mg_core_campaign2_v3"))
    T = {k: terms(d)[0] for k, d in {"s1v2": s1v2, "s1v3": s1v3, "s2v2": s2v2, "s2v3": s2v3}.items()}
    num = {"set1_v2": boot(T["s1v2"]["ml_added_pcm"], T["s1v2"]["ref_constant_noise_pcm"], rng=rng),
           "set1_v3_posthoc": boot(T["s1v3"]["ml_added_pcm"], T["s1v3"]["ref_constant_noise_pcm"], rng=rng),
           "set2_v2": boot(T["s2v2"]["ml_added_pcm"], T["s2v2"]["ref_constant_noise_pcm"], rng=rng),
           "set2_v3": boot(T["s2v3"]["ml_added_pcm"], T["s2v3"]["ref_constant_noise_pcm"],
                           ml_ref=T["s2v2"]["ml_added_pcm"], rng=rng)}
    for k, d in {"set1": s1v2, "set2": s2v2}.items():
        t, c = terms(d)
        refl = np.array([r["reflector"] for r in c])
        num[f"{k}_classical"] = {
            g: {kk: {"mean": float(v[m].mean()), "rms": float(rms(v[m])), "min": float(v[m].min()), "max": float(v[m].max())}
                for kk, v in t.items() if kk not in ("ml_added_pcm",)}
            for g, m in {"all": np.ones_like(refl), "reflective": ~refl, "reflected": refl}.items()}
        num[f"{k}_cancel_count"] = int(np.sum((t["spatial_pcm"] > 0) & (t["environment_pcm"] < 0) & refl))
        num[f"{k}_k_mc_range"] = [float(min(r["k_mc"] for r in c)), float(max(r["k_mc"] for r in c))]
        num[f"{k}_power_ref_max_pct"] = float(max(r["power_max_err_pct"]["ref"] for r in c))
        num[f"{k}_power_mesh_max_pct"] = float(max(r["power_max_err_pct"]["mesh"] for r in c))
        num[f"{k}_mc_power_relstd_max_pct"] = float(max(r["mc_power_rel_std_max_pct"] for r in c))
        num[f"{k}_mesh_conv_20v30_max_pcm"] = float(max(abs(r["mesh_convergence_k"]["20"] - r["mesh_convergence_k"]["30"]) * 1e5 for r in c))
        num[f"{k}_core_mc_seconds"] = [float(min(r["core_mc_seconds"] for r in c)), float(max(r["core_mc_seconds"] for r in c))]
    for k, d in {"set1_v2": s1v2, "set1_v3": s1v3, "set2_v2": s2v2, "set2_v3": s2v3}.items():
        num[f"{k}_power_ml_vs_ref_max_pct"] = float(max(r["power_ml_vs_ref_max_pct"] for r in d["configs"]))
    for tag, b_ in (("v2", "sfr_mg_surrogate"), ("v3", "sfr_mg_surrogate_v3")):
        cp = J(f"{b_}_cvplus")
        num[f"cvplus_{tag}"] = {k: cp[k] for k in ("target_coverage_90", "target_coverage_95", "target_coverage_90_by_family", "k_inf_test")}
        for s_ in ("set1", "set2"):
            num[f"cvplus_{tag}"][s_] = {k: v for k, v in cp[s_].items() if k != "cores"}
    (MODEL_DIR / "sfr_paper_numbers.json").write_text(json.dumps(num, indent=1))
    for k in ("set1_v2", "set1_v3_posthoc", "set2_v2", "set2_v3"):
        v = num[k]
        print(f"{k:16s} ML rms {v['rms_ml']:5.1f} {np.round(v['rms_ml_ci95'],1)} mean {v['mean_ml']:+.1f} max {v['max_abs_ml']:.0f} | "
              f"noise {v['rms_noise']:.1f} {np.round(v['rms_noise_ci95'],1)} | intrinsic {v['intrinsic_rms']:.1f} "
              f"P(var<=0) {v['intrinsic_var_le0_frac']:.2f} up95 {v['intrinsic_upper95']:.1f}"
              + (f" | ratio {v['ratio_to_ref_rms']:.2f} {np.round(v['ratio_ci95'],2)} P<1 {v['ratio_lt1_frac']:.3f}" if "ratio_ci95" in v else ""))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    # --- removal forms (640-lattice v3 sweep) ---
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT_DIR.glob("sweep_v3.shard*.csv"))], ignore_index=True)
    dk = {k: [] for k in ("adopted", "nu_out", "tot_diag")}
    for _, r in df.iterrows():
        ks = forms(r)
        for k in dk:
            dk[k].append((ks[k] - r["k_inf"]) * 1e5)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    bins = np.linspace(-800, 400, 49)
    ax[0].hist(dk["adopted"], bins, color="#1f4e79", alpha=0.85, label="adopted")
    ax[0].hist(dk["nu_out"], bins, color="#c55a11", alpha=0.75, label=r"$\nu$-weighted out-scatter")
    ax[0].axvline(0, color="k", lw=0.6)
    ax[0].set_xlabel(r"$k_\infty$(constants) $-$ $k_\infty$(MC) [pcm]"); ax[0].set_ylabel("lattices")
    ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a)", loc="left", fontsize=9)
    ax[1].hist(dk["tot_diag"], np.linspace(-3000, 3000, 61), color="#7f7f7f")
    ax[1].hist(dk["adopted"], np.linspace(-3000, 3000, 61), color="#1f4e79", alpha=0.85)
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set_xlabel(r"$k_\infty$(constants) $-$ $k_\infty$(MC) [pcm]")
    ax[1].set_title(r"(b) $\Sigma_t-\nu\Sigma_{s,gg}$ (grey) vs adopted", loc="left", fontsize=9)
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_removal.png"); plt.close(fig)

    # --- set-2 layouts ---
    c2 = s2v3["configs"]
    cfgs = {c["id"]: c for c in json.loads((OUT_DIR / "campaign2_configs.json").read_text())["configs"]}
    fig, axs = plt.subplots(2, 10, figsize=(7.2, 1.7))
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(0.16, 0.29)
    for a, r in zip(axs.ravel(), c2):
        cfg = cfgs[r["id"]]
        n, R = cfg["core_n"], cfg["refl"]
        nt = n + 2 * R
        img = np.full((nt, nt, 4), [0.75, 0.75, 0.75, 1.0])
        lay = np.array(cfg["layout"])
        for j in range(n):
            for i in range(n):
                img[nt - 1 - (j + R), i + R] = cmap(norm(cfg["types"][lay[j, i]]["pu_fraction"]))
        a.imshow(img, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        a.set_title(r["id"], fontsize=6, pad=1)
        for s in a.spines.values():
            s.set_linewidth(0.3)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, fraction=0.015, pad=0.01)
    cb.set_label("Pu fraction", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_layouts.png"); plt.close(fig)

    # --- decomposition per core (set 2) ---
    t = T["s2v3"]; ids = [r["id"] for r in c2]; x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for k, lab, m, col in (("spatial_pcm", "core-model", "^", "#c00000"),
                           ("environment_pcm", "lattice environment", "v", "#2e75b6"),
                           ("xn_balance_term_pcm", r"(n,xn) balance (not in total)", "s", "#7f7f7f"),
                           ("classical_total_pcm", "conventional total", "o", "k")):
        ax.plot(x, t[k], m, ms=4 if k != "classical_total_pcm" else 5, color=col, label=lab,
                mfc="none" if k == "xn_balance_term_pcm" else col)
    ax.errorbar(x, t["classical_total_pcm"], yerr=2 * t["k_mc_std_pcm"], fmt="none", ecolor="k", lw=0.6, capsize=1.5)
    ax.axhline(0, color="k", lw=0.5); ax.axvline(11.5, color="k", lw=0.5, ls=":")
    ax.text(5.5, 780, "reflective boundary", ha="center", fontsize=7); ax.text(15.5, 780, "steel-sodium reflector, vacuum", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(ids, rotation=90, fontsize=6); ax.set_ylabel(r"$\Delta k$ [pcm]")
    ax.set_ylim(-620, 860); ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_decomposition.png"); plt.close(fig)

    # --- ML-added per core ---
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for a, (title, series, noise, ids_) in zip(axs, (
            ("(a) set 1 (S2 independent; S3 post hoc)", (("S2", T["s1v2"]["ml_added_pcm"], "#c55a11", "o"), ("S3 (post hoc)", T["s1v3"]["ml_added_pcm"], "#1f4e79", "s")),
             T["s1v2"]["ref_constant_noise_pcm"], [r["id"] for r in s1v2["configs"]]),
            ("(b) set 2 (both independent)", (("S2", T["s2v2"]["ml_added_pcm"], "#c55a11", "o"), ("S3", T["s2v3"]["ml_added_pcm"], "#1f4e79", "s")),
             T["s2v3"]["ref_constant_noise_pcm"], ids))):
        xx = np.arange(len(ids_))
        a.fill_between(xx, -2 * noise, 2 * noise, step="mid", color="0.85", lw=0, label=r"$\pm2\sigma$ reference-constant noise")
        for lab, v, col, m in series:
            a.plot(xx, v, m, ms=3.5, color=col, label=lab, mfc=col if lab == "S2" else "none")
        a.axhline(0, color="k", lw=0.5); a.axvline(11.5, color="k", lw=0.5, ls=":")
        a.set_xticks(xx); a.set_xticklabels(ids_, rotation=90, fontsize=5.5); a.set_title(title, loc="left", fontsize=8.5)
    axs[0].set_ylabel(r"surrogate-induced $\Delta k$ [pcm]"); axs[1].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_ml_added.png"); plt.close(fig)

    # --- per fuel type, set 2 ---
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for n_, lab, col, m in (("sfr_mg_core_campaign2_types_v2", "S2", "#c55a11", "o"), ("sfr_mg_core_campaign2_types_v3", "S3", "#1f4e79", "s")):
        ty = J(n_)["types"]
        ax.plot([q["pu_fraction"] for q in ty], [q["dk_ml_minus_ref_pcm"] for q in ty], m, ms=3.5, color=col,
                mfc=col if lab == "S2" else "none", label=f"{lab} (r = {J(n_)['corr_with_inputs']['pu_fraction']:+.2f})")
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("Pu fraction of the fuel type")
    ax.set_ylabel(r"$k_\infty$(ML) $-$ $k_\infty$(ref.) [pcm]"); ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_types.png"); plt.close(fig)


def cvplus_figure():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for a, (tag, b_) in zip(axs, (("v2", "sfr_mg_surrogate"), ("v3", "sfr_mg_surrogate_v3"))):
        cores = J(f"{b_}_cvplus")["set2"]["cores"]
        x = np.arange(len(cores))
        a.vlines(x, [c["lo_pcm_vs_ml"] for c in cores], [c["hi_pcm_vs_ml"] for c in cores], color="#9dc3e6", lw=4,
                 label="90 % CV+ interval")
        a.plot(x, [-c["ml_added_pcm"] for c in cores], "o", ms=3.5, color="k", label=r"$k_\mathrm{ref}-k_\mathrm{ML}$")
        a.axhline(0, color="k", lw=0.5); a.axvline(11.5, color="k", lw=0.5, ls=":")
        a.set_xticks(x); a.set_xticklabels([c["id"] for c in cores], rotation=90, fontsize=5.5)
        a.set_title(f"({'a' if tag == 'v2' else 'b'}) {tag.replace('v', 'S')}, set 2", loc="left", fontsize=8.5)
    axs[0].set_ylabel(r"relative to $k_\mathrm{ML}$ [pcm]"); axs[1].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_cvplus.png"); plt.close(fig)


if __name__ == "__main__":
    main()
    cvplus_figure()
