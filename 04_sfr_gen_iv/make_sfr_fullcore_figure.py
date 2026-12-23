"""Figure of the full-size cores for the fast-reactor paper: VTR layout, MOX layout, and the k_eff terms of all five.
Reads models/vtr_core_validation.json, models/sfr_mg_fullcore_hs.json and the pre-registered configurations; no transport.
Output: figures/sfr_paper_fig_fullcores.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle, RegularPolygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import FIGURE_DIR, MODEL_DIR
import diffusion_hex as dh
from run_vtr_cores import fuel_group, layout
from run_sfr_mg_fullcore import CONFIG_FILE as MOX_CONFIG

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight"})
FUEL = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]
OTHER = {"R": ("#a6a6a6", "reflector"), "H": ("#595959", "shield"), "T": ("#fdd0a2", "test location"), "C": ("#e6550d", "control/safety, withdrawn")}
KIND = {"R": "R", "H": "H", "I": "T", "N": "T", "C": "C", "S": "C"}


def main():
    J = lambda n: json.loads((MODEL_DIR / f"{n}.json").read_text())["configs"]
    cores = {c["id"]: c for c in J("sfr_mg_fullcore_hs") + J("vtr_core_validation")}
    fig = plt.figure(figsize=(7.3, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.28, wspace=0.05)

    ax = fig.add_subplot(gs[0, 0])
    P = 12.076
    for (q, r), ch in layout().items():
        # OpenMC frame of the core (assembly rows along x): the solver's frame turned by -30 degrees
        x, y = dh.node_centre(q, r, P)
        c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
        x, y = c * x + s * y, -s * x + c * y
        col = FUEL[fuel_group(q, r)] if ch == "F" else OTHER[KIND[ch]][0]
        ax.add_patch(RegularPolygon((x, y), 6, radius=P / np.sqrt(3), orientation=0.0, fc=col, ec="w", lw=0.3))
    ax.set_xlim(-122, 122); ax.set_ylim(-122, 122); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) VTR layout (VTR-1 to VTR-3)", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    cfg = json.loads(MOX_CONFIG.read_text())["configs"][0]
    lay = np.array(cfg["layout"]); n = len(lay); R = cfg["refl"]
    for j in range(-R, n + R):
        for i in range(-R, n + R):
            inside = 0 <= i < n and 0 <= j < n
            ax.add_patch(Rectangle((i, j), 1, 1, fc=FUEL[lay[j, i]] if inside else OTHER["R"][0], ec="w", lw=0.3))
    ax.set_xlim(-R - 0.3, n + R + 0.3); ax.set_ylim(-R - 0.3, n + R + 0.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(b) MOX-1", fontsize=9)
    h = [Patch(fc=c, label=f"fuel type {k + 1}") for k, c in enumerate(FUEL)] + [Patch(fc=c, label=l) for c, l in OTHER.values()]
    fig.legend(handles=h, ncol=4, fontsize=7.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.475))

    ax = fig.add_subplot(gs[1, :])
    ids = ["m01", "m02", "v01", "v02", "v03"]
    x = np.arange(len(ids))
    bars = [("spatial_pcm", "core-model", "#2171b5"), ("environment_pcm", "lattice environment", "#e6550d"),
            ("classical_total_pcm", "conventional total", "k"), ("ml_added_pcm", "surrogate-induced", "#31a354")]
    for b, (key, lab, col) in enumerate(bars):
        v = [cores[i][key] for i in ids]
        xx = x + (b - 1.5) * 0.2
        ax.bar(xx, v, 0.18, color=col, label=lab)
        for a, w in zip(xx, v):
            ax.annotate(f"{w:+.0f}", (a, w), ha="center", va="bottom" if w >= 0 else "top", fontsize=7,
                        xytext=(0, 1.5 if w >= 0 else -1.5), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, [{"m": "MOX-", "v": "VTR-"}[i[0]] + i[2] for i in ids]); ax.set_ylabel(r"$\Delta k_\mathrm{eff}$ (pcm)"); ax.set_ylim(-980, 1550)
    ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper left"); ax.set_title("(c)", fontsize=9, loc="left")
    fig.savefig(FIGURE_DIR / "sfr_paper_fig_fullcores.png")


if __name__ == "__main__":
    main()
