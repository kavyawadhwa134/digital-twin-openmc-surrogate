"""Publication figures for the LWR paper, drawn from the stored result files only (no recomputation).

Reads models/assembly_learning_curves.json, models/core_campaign_validation.json,
models/reflected_cores_validation.json and models/assembly_report.json, and writes
figures/paper_fig_*.png sized for a 7-inch text width (fonts 8-9 pt at print size).
The assembly cross section is drawn with OpenMC's plotter from the same model builder as the sweep.

    python 03_core_closure/make_paper_figures.py            # all figures
    python 03_core_closure/make_paper_figures.py --no-geometry
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import FIGURE_DIR, MODEL_DIR, ensure_project_dirs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

W = 7.0  # inches, full text width
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300, "font.family": "serif"})
GREY, DARK, LIGHT, BLUE, RED = "#8a8a8a", "#4a4a4a", "#c4c4c4", "#1e6091", "#c0392b"


def tag(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def load(name):
    return json.loads((MODEL_DIR / name).read_text())


def draw_lattice(ax, root, colour_of):
    """Draw the lattice cross section as vector patches, read from the model itself: for every lattice cell the
    concentric cylinders of its universe, coloured by the material that OpenMC's Python geometry finds between them
    (Universe.find, no openmc.lib). Same picture as OpenMC's raster plotter, but resolution-free."""
    import openmc
    lat = next(c.fill for c in root.cells.values() if isinstance(c.fill, openmc.RectLattice))
    p = lat.pitch[0]
    n_rows, n_cols = lat.universes.shape
    x0, y0 = lat.lower_left[0], lat.lower_left[1]

    def colour_at(x, y):
        return colour_of(root.find((x, y, 0.0))[-1].fill)

    centres = [(x0 + (i + 0.5) * p, y0 + (j + 0.5) * p) for j in range(n_rows) for i in range(n_cols)]
    background = colour_at(centres[0][0] + 0.49 * p, centres[0][1] + 0.49 * p)
    ax.add_patch(mpatches.Rectangle((x0, y0), n_cols * p, n_rows * p, fc=background, ec="none", lw=0))
    for cx, cy in centres:
        corner = colour_at(cx + 0.49 * p, cy + 0.49 * p)
        if corner != background:  # e.g. a water hole fills its whole lattice cell
            ax.add_patch(mpatches.Rectangle((cx - p / 2, cy - p / 2), p, p, fc=corner, ec="none", lw=0))
        universe = root.find((cx, cy, 0.0))[-2]
        radii = sorted({s.r for c in universe.cells.values() if c.region is not None
                        for s in c.region.get_surfaces().values() if isinstance(s, openmc.ZCylinder)}, reverse=True)
        for r, r_in in zip(radii, radii[1:] + [0.0]):
            ax.add_patch(mpatches.Circle((cx, cy), r, fc=colour_at(cx + 0.5 * (r + r_in), cy), ec="none", lw=0))
    ax.set_xlim(x0, x0 + n_cols * p); ax.set_ylim(y0, y0 + n_rows * p); ax.set_aspect("equal")


def fig_geometry():
    import os
    from project_config import DEFAULT_CROSS_SECTIONS
    import openmc
    xs = os.environ.get("OPENMC_CROSS_SECTIONS", "")
    openmc.config["cross_sections"] = xs if xs and Path(xs).exists() else str(DEFAULT_CROSS_SECTIONS)
    from run_assembly_sweep import build_assembly_model
    st = dict(fuel_temp=900.0, enrichment=3.75, mod_density=0.72, mod_temp=580.0, boron_ppm=900.0,
              fuel_radius=0.41, clad_thickness=0.057, pin_pitch=1.27, lattice_n=7, batches=10, inactive=5,
              particles=100, seed=1)
    model, _, root = build_assembly_model(**st)

    def colour_of(m):
        nm = m.name.lower()
        rgb = ((199, 51, 46) if "fuel" in nm else (90, 94, 102) if "clad" in nm
               else (39, 110, 140) if "gt" in nm else (170, 210, 242))
        return tuple(v / 255 for v in rgb)

    fig = plt.figure(figsize=(W, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.35)
    a = fig.add_subplot(gs[0])
    draw_lattice(a, root, colour_of)
    a.set_xlabel("x (cm)"); a.set_ylabel("y (cm)")
    a.set_title("(a) 7$\\times$7 lattice, reflective")
    a.legend(handles=[mpatches.Patch(color=np.array(c) / 255, label=l) for c, l in
                      (((199, 51, 46), "UO$_2$"), ((90, 94, 102), "Zr clad"),
                       ((170, 210, 242), "borated water"), ((39, 110, 140), "water hole"))],
             loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7,
             handlelength=1.0, columnspacing=0.8)

    def core(ax, n, refl, title, label):
        typ = [["#e8a33d", "#6a9fd4"], ["#6a9fd4", "#e8a33d"]]
        r = 2 if refl else 0
        for i in range(-r, n + r):
            for j in range(-r, n + r):
                inside = 0 <= i < n and 0 <= j < n
                fc = typ[(i + j) % 2][0] if inside else "#d8ecfa"
                ax.add_patch(mpatches.Rectangle((i, j), 1, 1, fc=fc, ec="k" if inside else "#9bbcd6", lw=0.6))
        ax.set_xlim(-r - 0.3, n + r + 0.3); ax.set_ylim(-r - 0.3, n + r + 0.3)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if refl:
            ax.add_patch(mpatches.Rectangle((-r, -r), n + 2 * r, n + 2 * r, fill=False, ec="k", lw=1.6))
            ax.text(n / 2, -r - 0.15, "vacuum", ha="center", va="top", fontsize=7)
        else:
            ax.add_patch(mpatches.Rectangle((0, 0), n, n, fill=False, ec="k", lw=1.6, ls="--"))
            ax.text(n / 2, -0.15, "reflective", ha="center", va="top", fontsize=7)
        ax.set_title(f"{label} {title}")

    core(fig.add_subplot(gs[1]), 3, False, "reflective colorset", "(b)")
    c = fig.add_subplot(gs[2])
    core(c, 3, True, "reflected core (9)", "(c)")
    c.legend(handles=[mpatches.Patch(color="#e8a33d", label="type A"), mpatches.Patch(color="#6a9fd4", label="type B"),
                      mpatches.Patch(color="#d8ecfa", label="water reflector")],
             loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7, handlelength=1.0)
    fig.savefig(FIGURE_DIR / "paper_fig_geometry.png", bbox_inches="tight")
    plt.close(fig)


def fig_learning():
    L = load("assembly_learning_curves.json")
    rep = load("assembly_report.json")["k_inf_pcm"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.8))
    colors = {"linear": GREY, "quad_ridge": BLUE, "gpr_matern": RED}
    names = {"linear": "linear ridge", "quad_ridge": "quadratic ridge", "gpr_matern": "GP (Mat\\'ern)"}
    names["gpr_matern"] = "GP (Matérn)"
    for name, c in L["k_inf_mae_pcm"].items():
        ax[0].errorbar([p["n"] for p in c], [p["mae_pcm_mean"] for p in c], yerr=[p["mae_pcm_std"] for p in c],
                       marker="o", ms=3.5, lw=1, capsize=2, color=colors[name], label=names[name])
    ax[0].axhline(L["k_inf_label_noise_expected_mae_pcm"], color="k", ls="--", lw=0.9,
                  label="perfect model, reported $\\sigma$")
    ax[0].axhline(rep["perfect_model_expected_mae_pcm_repeat_sigma"], color="k", ls=":", lw=0.9,
                  label="perfect model, repeat-seed $\\sigma$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xticks(L["sizes"], [str(v) for v in L["sizes"]]); ax[0].minorticks_off()
    ax[0].set_xlabel("training lattice calculations"); ax[0].set_ylabel("$k_\\infty$ test MAE (pcm)")
    ax[0].legend(frameon=False, fontsize=7); tag(ax[0], "(a)")
    t11 = [t for t in L["targets"] if t not in ("Ss2to1", "k_inf")]
    for name in ("linear", "quad_ridge"):
        n = L["sizes"]
        mean_curve = [np.mean([L["targets"][t][name][i]["rel_mae_pct_mean"] for t in t11]) for i in range(len(n))]
        ax[1].plot(n, mean_curve, "o-", ms=3.5, lw=1, color=colors[name], label=names[name])
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xticks(L["sizes"], [str(v) for v in L["sizes"]])
    ax[1].set_xlabel("training lattice calculations")
    ax[1].set_ylabel("mean relative MAE, 11 constants (%)")
    ax[1].legend(frameon=False); tag(ax[1], "(b)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "paper_fig_learning_curves.png", bbox_inches="tight")
    plt.close(fig)
    return {name: float(np.mean([L["targets"][t][name][-1]["rel_mae_pct_mean"] for t in t11]))
            for name in ("linear", "quad_ridge")}


def fig_campaign():
    C = load("core_campaign_validation.json")
    pc = sorted(C["per_config"], key=lambda p: (p["core_n"], p["pattern"], p["id"]))
    g = lambda k: np.array([p[k] for p in pc], dtype=float)
    x = np.arange(len(pc)); n = g("core_n")
    fig = plt.figure(figsize=(W, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.45], hspace=0.45, wspace=0.28)
    a = fig.add_subplot(gs[0, :])
    a.axhline(0, color="k", lw=0.6)
    a.errorbar(x, np.zeros(len(x)), yerr=g("k_mc_std_pcm"), fmt="none", ecolor="k", alpha=0.3, lw=1.2,
               label="Monte Carlo $\\pm1\\sigma$")
    a.plot(x, g("dk_ref_vs_mc_pcm"), "s", mfc="none", color=GREY, ms=4, label="lattice constants, as stored")
    a.plot(x, g("dk_ml_vs_mc_pcm"), "o", mfc="none", color=BLUE, ms=4, label="ML constants, as stored")
    a.plot(x, g("dk_ref_xn_vs_mc_pcm"), "s", color=DARK, ms=4, label="lattice constants, $(n,xn)$-consistent")
    a.plot(x, g("dk_ml_xn_vs_mc_pcm"), "o", color=BLUE, ms=4, label="ML constants, $(n,xn)$-consistent")
    for s in (3, 4):
        a.axvline(np.max(x[n == s]) + 0.5, color=GREY, lw=0.6, ls=":")
    for s in (3, 4, 5):
        a.text(np.mean(x[n == s]), 0.97, f"{s}$\\times${s}", transform=a.get_xaxis_transform(), ha="center",
               va="top", fontsize=8)
    a.set_xlim(-0.8, len(x) - 0.2); a.set_xticks([])
    a.set_xlabel("configuration (grouped by size, then loading pattern)")
    a.set_ylabel("$k_\\mathrm{diff}-k_\\mathrm{MC}$ (pcm)")
    a.legend(ncol=3, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.07))
    tag(a, "(a)")

    b = fig.add_subplot(gs[1, 0])
    comp = ["err_xn_balance_pcm", "err_spatial_diffusion_pcm", "err_environment_xn_pcm", "err_ml_added_xn_pcm"]
    vals = [np.mean(np.abs(g(c))) for c in comp]
    bars = b.bar([0, 1, 2, 3], vals, color=[DARK, GREY, LIGHT, RED], width=0.7)
    for r, v in zip(bars, vals):
        b.text(r.get_x() + r.get_width() / 2, v * 1.15, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    b.set_xticks([0, 1, 2, 3], ["balance", "spatial", "environ.", "ML"])
    b.set_yscale("log"); b.set_ylim(5, 2000)
    mc = np.mean(np.sqrt(2 / np.pi) * g("k_mc_std_pcm"))
    rn = np.mean(np.sqrt(2 / np.pi) * g("k_ref_noise_from_constants_pcm"))
    b.axhline(mc, color="k", ls="--", lw=0.8, label="core MC noise")
    b.axhline(rn, color=RED, ls=":", lw=1.0, label="ref.-constant noise")
    b.legend(frameon=False, fontsize=7, loc="upper right")
    b.set_ylabel("mean $|$term$|$ (pcm)"); tag(b, "(b)")

    c = fig.add_subplot(gs[1, 1])
    c.axhline(0, color="k", lw=0.6)
    c.vlines(x, g("uq_k_lo_pcm_vs_ml"), g("uq_k_hi_pcm_vs_ml"), color="#e6a6a0", lw=3, label="propagated 90 % interval")
    c.plot(x, -g("err_ml_added_pcm"), "d", color=RED, ms=3.5, label="$k_\\mathrm{ref}-k_\\mathrm{ML}$")
    for s in (3, 4):
        c.axvline(np.max(x[n == s]) + 0.5, color=GREY, lw=0.6, ls=":")
    c.set_xlim(-0.8, len(x) - 0.2); c.set_xticks([])
    c.set_xlabel("configuration"); c.set_ylabel("pcm")
    c.legend(frameon=False, fontsize=7, loc="upper left", ncol=2); c.set_ylim(-230, 260)
    tag(c, "(c)")
    fig.savefig(FIGURE_DIR / "paper_fig_campaign.png", bbox_inches="tight")
    plt.close(fig)
    return {"mc_noise_mean_abs": float(mc), "ref_noise_mean_abs": float(rn)}


def fig_reflected():
    R = load("reflected_cores_validation.json")
    pc = sorted(R["per_config"], key=lambda p: (p["core_n"], p["pattern"], p["id"]))
    g = lambda k: np.array([p[k] for p in pc], dtype=float)
    x = np.arange(len(pc))
    abbr = {"center_high": "ctr-high", "checkerboard": "checker", "edge_high": "edge-high", "random": "random"}
    lab = [f"{p['core_n']}$\\times${p['core_n']}\n{abbr.get(p['pattern'], p['pattern'])}" for p in pc]
    fig = plt.figure(figsize=(W, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.0], hspace=0.55, wspace=0.3)
    a = fig.add_subplot(gs[0, :])
    terms = [("err_spatial_diffusion_pcm", "spatial diffusion", GREY), ("err_reflector_model_pcm", "reflector model", "#5b8cb8"),
             ("err_fuel_environment_pcm", "fuel environment", LIGHT), ("err_ml_added_xn_pcm", "ML added", RED)]
    w = 0.2
    for i, (k, l, col) in enumerate(terms):
        a.bar(x + (i - 1.5) * w, g(k), w, color=col, label=l)
    a.plot(x, g("dk_ml_xn_vs_mc_pcm"), "ko", ms=4, label="ML pipeline $-$ MC (total)")
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x, lab, fontsize=7); a.set_ylabel("pcm, $(n,xn)$-consistent")
    a.legend(ncol=3, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.06))
    tag(a, "(a)")
    b = fig.add_subplot(gs[1, 0])
    s = g("k_ref_noise_from_constants_pcm")
    b.fill_between(x, -s, s, color=RED, alpha=0.15, step="mid", label="ref.-constant noise $\\pm1\\sigma$")
    b.plot(x, g("err_ml_added_xn_pcm"), "d", color=RED, ms=4, label="ML-added term")
    b.axhline(0, color="k", lw=0.6)
    b.set_xticks(x, [f"{p['core_n']}" for p in pc]); b.set_xlabel("core (fuel assemblies per side)")
    b.set_ylabel("$k_\\mathrm{ML}-k_\\mathrm{ref}$ (pcm)"); b.set_ylim(-60, 60)
    b.legend(frameon=False, fontsize=7, loc="upper left"); tag(b, "(b)")
    c = fig.add_subplot(gs[1, 1])
    pm = np.concatenate([np.array(p["P_mc"])[np.array(p["P_mc"]) > 0] for p in pc])
    for key, l, col, mk in (("P_ref_xn", "lattice constants", GREY, "s"), ("P_ml_xn", "ML constants", BLUE, ".")):
        pp = np.concatenate([np.array(p[key])[np.array(p["P_mc"]) > 0] for p in pc])
        c.plot(pm, (pp - pm) / pm * 100, mk, color=col, ms=3.5 if mk == "s" else 4, mfc="none" if mk == "s" else col,
               label=l)
    c.axhline(0, color="k", lw=0.6)
    c.set_xlabel("assembly power, direct Monte Carlo"); c.set_ylabel("diffusion $-$ MC (%)")
    c.legend(frameon=False, fontsize=7); tag(c, "(c)")
    fig.savefig(FIGURE_DIR / "paper_fig_reflected.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-geometry", action="store_true")
    a = p.parse_args()
    ensure_project_dirs()
    if not a.no_geometry:
        fig_geometry()
    print("learning-curve means at 375 cases (11 constants):", fig_learning())
    print("campaign noise levels:", fig_campaign())
    fig_reflected()
    print("written to", FIGURE_DIR)


if __name__ == "__main__":
    main()
