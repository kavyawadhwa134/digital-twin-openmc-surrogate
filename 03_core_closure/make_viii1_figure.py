"""Appendix C figure: per-configuration comparison of the ENDF/B-VIII.0 and ENDF/B-VIII.1 core chains.

Reads only the two analysis outputs of analyze_campaign_highstat.py:
    models/core_campaign_highstat.json                (ENDF/B-VIII.0, OpenMC 0.15.1 + 0.15.3 HS refs)
    <viii1-root>/models/core_campaign_highstat.json   (ENDF/B-VIII.1, OpenMC 0.15.3)
and writes figures/paper_fig_viii1.png plus the per-panel statistics quoted in the text.

    python 03_core_closure/make_viii1_figure.py [--viii1-root output/viii1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: F401,E402
from project_config import FIGURE_DIR, MODEL_DIR, PROJECT_ROOT  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300, "font.family": "serif"})
SIZE_STYLE = {3: ("o", "#1f5f99", r"3$\times$3"), 4: ("s", "#c0392b", r"4$\times$4"), 5: ("^", "#555555", r"5$\times$5")}


def tag(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def per_config(path: Path) -> dict[int, dict]:
    return {p["id"]: p for p in json.loads(path.read_text())["per_config"]}


def paired_scatter(ax, a, b, key, sizes, lim):
    x = np.array([a[i][key] for i in sorted(a)])
    y = np.array([b[i][key] for i in sorted(a)])
    for n, (m, c, lab) in SIZE_STYLE.items():
        sel = sizes == n
        ax.scatter(x[sel], y[sel], marker=m, s=18, facecolor="none" if n != 3 else c, edgecolor=c, lw=0.9, label=lab)
    ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8, ls="--", zorder=0)
    ax.axhline(0, color="0.85", lw=0.6, zorder=0); ax.axvline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    r = float(np.corrcoef(x, y)[0, 1])
    stats = {"pearson_r": r, "rms_viii0": float(np.sqrt(np.mean(x ** 2))), "rms_viii1": float(np.sqrt(np.mean(y ** 2))),
             "rms_difference": float(np.sqrt(np.mean((y - x) ** 2)))}
    ax.text(0.04, 0.96, f"$r = {r:.2f}$", transform=ax.transAxes, va="top", fontsize=8)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--viii1-root", type=Path, default=PROJECT_ROOT / "output" / "viii1")
    args = ap.parse_args()
    a = per_config(MODEL_DIR / "core_campaign_highstat.json")
    b = per_config(args.viii1_root / "models" / "core_campaign_highstat.json")
    assert sorted(a) == sorted(b), "configuration ids differ"
    ids = sorted(a)
    assert all(a[i]["core_n"] == b[i]["core_n"] for i in ids)
    sizes = np.array([a[i]["core_n"] for i in ids])

    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.25]}, layout="constrained")
    out = {}
    out["ml_added_hs"] = paired_scatter(ax[0], a, b, "ml_added_hs_pcm", sizes, 70)
    ax[0].set_xlabel("ENDF/B-VIII.0 (pcm)"); ax[0].set_ylabel("ENDF/B-VIII.1 (pcm)")
    ax[0].set_title("(a) ML-added, HS refs", loc="left", pad=4)
    out["classical_hs_vs_mc"] = paired_scatter(ax[1], a, b, "ref_hs_vs_mc_pcm", sizes, 200)
    ax[1].set_xlabel("ENDF/B-VIII.0 (pcm)")
    ax[1].set_title("(b) classical vs MC, HS refs", loc="left", pad=4)
    ax[1].legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.2)

    # (c) reference-noise check: single-run minus HS reference k, per configuration, with the predicted 1-sigma
    c = ax[2]
    pos = np.arange(len(ids))
    pred = np.array([np.hypot(a[i]["ref_noise_orig_pcm"], a[i]["ref_noise_hs_pcm"]) for i in ids])
    c.fill_between(pos, -pred, pred, step="mid", color="0.88", lw=0, label=r"predicted $\pm1\sigma$")
    d0 = np.array([a[i]["ref_orig_minus_hs_pcm"] for i in ids])
    d1 = np.array([b[i]["ref_orig_minus_hs_pcm"] for i in ids])
    c.plot(pos - 0.15, d0, "o", ms=3.2, mfc="none", mec="#1f5f99", mew=0.9, label="ENDF/B-VIII.0")
    c.plot(pos + 0.15, d1, "D", ms=3.0, color="#c0392b", label="ENDF/B-VIII.1")
    c.axhline(0, color="k", lw=0.6)
    for edge in np.flatnonzero(np.diff(sizes)) + 0.5:
        c.axvline(edge, color="0.5", lw=0.6, ls=":")
    c.set_xlim(-0.8, len(ids) - 0.2); c.set_ylim(-95, 125); c.set_xticks([])
    c.set_xlabel("configuration"); c.set_ylabel("single-run $-$ HS ref. (pcm)")
    c.set_title("(c) reference noise check", loc="left", pad=4)
    c.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.5, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
    out["reference_noise_check"] = {"rms_predicted": float(np.sqrt(np.mean(pred ** 2))),
                                    "rms_viii0": float(np.sqrt(np.mean(d0 ** 2))), "rms_viii1": float(np.sqrt(np.mean(d1 ** 2))),
                                    "frac_within_1sigma_viii0": float(np.mean(np.abs(d0) <= pred)),
                                    "frac_within_1sigma_viii1": float(np.mean(np.abs(d1) <= pred))}

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "paper_fig_viii1.png", bbox_inches="tight")
    (MODEL_DIR / "viii1_comparison_figure.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("wrote", FIGURE_DIR / "paper_fig_viii1.png")


if __name__ == "__main__":
    main()
