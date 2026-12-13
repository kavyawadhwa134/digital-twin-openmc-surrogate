"""Error decomposition for the reflected-core extension (run_reflected_cores.py results).

Per configuration, all with the two-group FD diffusion solver and a vacuum (Marshak) outer boundary:
  k_ref    fuel: infinite-lattice reference constants   reflector: 1-D supercell constants
  k_ml     fuel: ML surrogate constants                  reflector: 1-D supercell constants
  k_mfsc   fuel: constants homogenised in the core MC    reflector: 1-D supercell constants
  k_mesh   every node (fuel and reflector) homogenised in the core MC
and the same with the (n,xn)-consistent fuel removal (superscript x; reflector nodes untouched).

  k_ml^x - k_MC =  (k_mesh^x - k_MC)        spatial diffusion (incl. fuel/reflector interface, no ADFs)
                 + (k_mfsc^x - k_mesh^x)    reflector model (supercell vs in-core reflector constants)
                 + (k_ref^x - k_mfsc^x)     fuel lattice environment (infinite lattice vs in-core spectrum)
                 + (k_ml^x - k_ref^x)       machine learning
  and the (n,xn) balance term k_mesh - k_mesh^x is reported separately, as in analyze_core_campaign.py.

Surrogate uncertainty: CV+ joint residual draws for every fuel type propagated through the solver (reflector fixed).
Output: models/reflected_cores_validation.json, figures/reflected_cores_error_budget.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
import diffusion2g as d2
from analyze_core_campaign import CELLS, LATTICE_N, N_DRAWS, N_NOISE_DRAWS, noise_bank, pcm, type_state, \
    xn_excess_from_training
from project_config import FIGURE_DIR, MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import AssemblyUQ

IN_DIR = PROCESSED_DATA_DIR / "reflected_cores"


def node_layout(n, R):
    """(m,m) int array: >=0 fuel type index placeholder (-1 = fuel position), -ring for reflector nodes."""
    m = n + 2 * R
    lab = np.zeros((m, m), int)
    for j in range(m):
        for i in range(m):
            d = max(R - i, i - (R + n - 1), R - j, j - (R + n - 1), 0)
            lab[j, i] = -d if d > 0 else 1
    return lab


def assemble(cfg, fuel_by_type, refl_rings):
    n, R = cfg["core_n"], cfg["reflector_nodes"]
    lab, lay = node_layout(n, R), np.array(cfg["layout"])
    m = n + 2 * R
    out = {k: np.zeros((m, m)) for k in d2.KEYS}
    for j in range(m):
        for i in range(m):
            src = fuel_by_type[int(lay[j - R, i - R])] if lab[j, i] > 0 else refl_rings[-lab[j, i] - 1]
            for k in d2.KEYS:
                out[k][j, i] = src[k]
    return out


def fuel_mask(cfg):
    n, R = cfg["core_n"], cfg["reflector_nodes"]
    return node_layout(n, R) > 0


def xn_fuel(gc, x, mask):
    g = {k: np.array(v, float) for k, v in gc.items()}
    g["Sa1"] = g["Sa1"] - x * mask
    return g


def mesh_fuel_screfl(mesh, cfg, refl_rings):
    n, R = cfg["core_n"], cfg["reflector_nodes"]
    lab = node_layout(n, R)
    g = {k: np.array(mesh[k], float) for k in d2.KEYS}
    for j, i in zip(*np.where(lab <= 0)):
        for k in d2.KEYS:
            g[k][j, i] = refl_rings[-lab[j, i] - 1][k]
    return g


def solve(gc, pitch):
    return d2.solve(gc, CELLS, pitch, bc="vacuum")


def analyze_one(r, uq, rng, bank, xn):
    cfg = r["cfg"]
    n, K, R = cfg["core_n"], cfg["n_types"], cfg["reflector_nodes"]
    pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
    fm = fuel_mask(cfg)
    core = r["core"]
    k_mc, P_mc = core["k_eff"], np.array(core["power_map_mean1"])
    rings = r["reflector"]["ring_constants"]
    states = [type_state(cfg, t) for t in range(K)]
    gc_ref_t = {t: {k: r["ref_types"][str(t)][k] for k in d2.KEYS} for t in range(K)}
    pred = uq.predict(states)
    gc_ml_t = {t: {k: float(pred[k][t]) for k in d2.KEYS} for t in range(K)}
    mesh = {k: np.array(core["mesh_group_constants"][k]) for k in d2.KEYS}

    G = {"ref": assemble(cfg, gc_ref_t, rings), "ml": assemble(cfg, gc_ml_t, rings),
         "mfsc": mesh_fuel_screfl(mesh, cfg, rings), "mesh": mesh}
    k, P, kx, Px = {}, {}, {}, {}
    for name, g in G.items():
        k[name], P[name], _ = solve(g, pitch)
        kx[name], Px[name], _ = solve(xn_fuel(g, xn, fm), pitch)

    # CV+ propagation (fuel types only) and reference-constant MC noise
    draws = [uq.sample(s, N_DRAWS, rng) for s in states]
    ks = np.empty(N_DRAWS)
    Ps = np.empty((N_DRAWS,) + P_mc.shape)
    for d in range(N_DRAWS):
        g = assemble(cfg, {t: {kk: float(draws[t][kk][d]) for kk in d2.KEYS} for t in range(K)}, rings)
        ks[d], Ps[d], _ = solve(xn_fuel(g, xn, fm), pitch)
    k_lo, k_hi = np.quantile(ks, [0.05, 0.95])
    P_lo, P_hi = np.quantile(Ps, [0.05, 0.95], axis=0)
    sig_k = np.nan
    if bank is not None:
        kk = []
        for _ in range(N_NOISE_DRAWS):
            gt = {t: {key: gc_ref_t[t][key] * (1.0 + e) for key, e in zip(d2.KEYS, bank[rng.integers(len(bank))])}
                  for t in range(K)}
            kk.append(solve(xn_fuel(assemble(cfg, gt, rings), xn, fm), pitch)[0])
        sig_k = float(np.std(kk, ddof=1) * 1e5)

    def perr(Pm):
        return (Pm[fm] - P_mc[fm]) / P_mc[fm] * 100.0
    lab = node_layout(n, R)
    periph = np.zeros_like(fm)
    periph[R, R:R + n] = periph[R + n - 1, R:R + n] = periph[R:R + n, R] = periph[R:R + n, R + n - 1] = True

    def perr_periph(Pm):
        return np.abs((Pm[periph] - P_mc[periph]) / P_mc[periph] * 100.0)
    return {
        "id": cfg["id"], "core_n": n, "pattern": cfg["pattern"], "n_types": K,
        "k_mc": k_mc, "k_mc_std_pcm": core["k_eff_std"] * 1e5,
        **{f"k_{a}": k[a] for a in k}, **{f"k_{a}_xn": kx[a] for a in kx},
        "dk_ref_vs_mc_pcm": pcm(k["ref"], k_mc), "dk_ml_vs_mc_pcm": pcm(k["ml"], k_mc),
        "dk_ref_xn_vs_mc_pcm": pcm(kx["ref"], k_mc), "dk_ml_xn_vs_mc_pcm": pcm(kx["ml"], k_mc),
        "err_xn_balance_pcm": pcm(k["mesh"], kx["mesh"]),
        "err_spatial_diffusion_pcm": pcm(kx["mesh"], k_mc),
        "err_reflector_model_pcm": pcm(kx["mfsc"], kx["mesh"]),
        "err_fuel_environment_pcm": pcm(kx["ref"], kx["mfsc"]),
        "err_ml_added_xn_pcm": pcm(kx["ml"], kx["ref"]),
        "k_ref_noise_from_constants_pcm": sig_k,
        "power_err_ref_xn_max_pct": float(np.max(np.abs(perr(Px["ref"])))),
        "power_err_ml_xn_max_pct": float(np.max(np.abs(perr(Px["ml"])))),
        "power_err_mesh_xn_max_pct": float(np.max(np.abs(perr(Px["mesh"])))),
        "power_err_mfsc_xn_max_pct": float(np.max(np.abs(perr(Px["mfsc"])))),
        "power_err_ref_xn_periph_mean_pct": float(np.mean(perr_periph(Px["ref"]))),
        "power_err_ml_xn_periph_mean_pct": float(np.mean(perr_periph(Px["ml"]))),
        "power_ml_added_max_pct": float(np.max(np.abs((Px["ml"][fm] - Px["ref"][fm]) / Px["ref"][fm] * 100))),
        "power_mc_noise_max_pct": float(np.max(np.array(core["power_rel_std"])[fm]) * 100.0),
        "uq_k_halfwidth_pcm": float(pcm(k_hi, k_lo) / 2),
        "uq_ref_in_k_interval": bool(k_lo <= kx["ref"] <= k_hi),
        "uq_ref_in_power_interval_frac": float(np.mean((Px["ref"][fm] >= P_lo[fm]) & (Px["ref"][fm] <= P_hi[fm]))),
        "uq_mc_in_k_interval": bool(k_lo <= k_mc <= k_hi),
        "P_mc": P_mc.tolist(), "P_ml_xn": Px["ml"].tolist(), "P_ref_xn": Px["ref"].tolist(),
        "P_mesh_xn": Px["mesh"].tolist(), "P_mc_rel_std": core["power_rel_std"],
    }


def make_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.sort_values(["core_n", "pattern", "id"]).reset_index(drop=True)
    x = np.arange(len(d))
    terms = [("err_spatial_diffusion_pcm", "spatial diffusion", "#8a8a8a"),
             ("err_reflector_model_pcm", "reflector model", "#5b8cb8"),
             ("err_fuel_environment_pcm", "fuel environment", "#b9b9b9"),
             ("err_ml_added_xn_pcm", "ML added", "#c0392b")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1.0]})
    a = ax[0]
    w = 0.2
    for i, (c, lbl, col) in enumerate(terms):
        a.bar(x + (i - 1.5) * w, d[c], w, color=col, label=lbl)
    a.errorbar(x, d.dk_ml_xn_vs_mc_pcm, yerr=d.k_mc_std_pcm, fmt="ko", ms=4, label="ML pipeline - MC (total)")
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x)
    a.set_xticklabels([f"{r.core_n}x{r.core_n}\n{r.pattern[:6]}" for r in d.itertuples()], fontsize=7)
    a.set_ylabel("pcm ((n,xn)-consistent)")
    a.set_title("reflected cores: k_eff error by source")
    a.legend(fontsize=7)
    b = ax[1]
    pm = np.concatenate([np.array(p)[np.array(p) > 0] for p in d.P_mc])
    for key, lbl, col in (("P_ref_xn", "lattice constants", "#8a8a8a"), ("P_ml_xn", "ML constants", "#1e6091")):
        pp = np.concatenate([np.array(q)[np.array(p) > 0] for q, p in zip(d[key], d.P_mc)])
        b.plot(pm, (pp - pm) / pm * 100, ".", color=col, ms=5, label=lbl)
    b.axhline(0, color="k", lw=0.6)
    b.set_xlabel("assembly power, direct Monte Carlo")
    b.set_ylabel("diffusion - MC (%)")
    b.set_title("assembly power error")
    b.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "reflected_cores_error_budget.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ensure_project_dirs()
    res = [json.loads(f.read_text()) for f in sorted(IN_DIR.glob("rcfg_*.json"))]
    if not res:
        print("no reflected-core results yet")
        return
    uq = AssemblyUQ()
    rng = np.random.default_rng(777)
    bank = noise_bank()
    xn, xn_se = xn_excess_from_training()
    rows = [analyze_one(r, uq, rng, bank, xn) for r in res]
    df = pd.DataFrame(rows)
    cols = ["dk_ref_vs_mc_pcm", "dk_ml_vs_mc_pcm", "dk_ref_xn_vs_mc_pcm", "dk_ml_xn_vs_mc_pcm",
            "err_xn_balance_pcm", "err_spatial_diffusion_pcm", "err_reflector_model_pcm", "err_fuel_environment_pcm",
            "err_ml_added_xn_pcm", "k_ref_noise_from_constants_pcm", "k_mc_std_pcm", "uq_k_halfwidth_pcm",
            "power_err_ref_xn_max_pct", "power_err_ml_xn_max_pct", "power_err_mesh_xn_max_pct",
            "power_err_mfsc_xn_max_pct", "power_err_ref_xn_periph_mean_pct", "power_err_ml_xn_periph_mean_pct",
            "power_ml_added_max_pct", "power_mc_noise_max_pct"]
    S = {"n_configs": len(df), "xn_excess_per_cm": [xn, xn_se]}
    for c in cols:
        v = df[c].astype(float).values
        S[c] = {"mean": float(np.nanmean(v)), "mean_abs": float(np.nanmean(np.abs(v))),
                "max_abs": float(np.nanmax(np.abs(v)))}
    S["uq_coverage_k_ref_in_90"] = float(df.uq_ref_in_k_interval.mean())
    S["uq_coverage_power_ref_in_90_mean"] = float(df.uq_ref_in_power_interval_frac.mean())
    S["uq_mc_in_k_interval_frac"] = float(df.uq_mc_in_k_interval.mean())
    (MODEL_DIR / "reflected_cores_validation.json").write_text(json.dumps({"summary": S, "per_config": rows}, indent=1))
    make_figure(df)
    show = ["id", "core_n", "pattern", "k_mc", "k_mc_std_pcm", "dk_ref_xn_vs_mc_pcm", "err_xn_balance_pcm",
            "err_spatial_diffusion_pcm", "err_reflector_model_pcm", "err_fuel_environment_pcm", "err_ml_added_xn_pcm",
            "power_err_ref_xn_max_pct", "power_err_ml_xn_max_pct", "power_ml_added_max_pct"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 1):
        print(df[show])
    print(json.dumps({c: S[c] for c in cols[:9]}, indent=1))


if __name__ == "__main__":
    main()
