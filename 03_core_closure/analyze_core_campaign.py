"""Validate the ML two-step pipeline against direct Monte Carlo over the whole colorset campaign.

For every configuration produced by run_core_campaign.py this script runs the same 2-group diffusion
solver three times, changing only where the group constants come from:

    ref   constants from the single-assembly lattice Monte Carlo of each assembly type
          (what a classical lattice code hands to the core solver)
    ML    constants predicted by the assembly surrogate, no lattice run at all
    mesh  constants homogenised per assembly INSIDE the core Monte Carlo (flux of the real core
          environment): an idealised upper bound on what any 2-group diffusion treatment can do

and compares k_eff and the assembly power map with the direct continuous-energy Monte Carlo. The
k_eff error is split exactly into three additive parts:

    k_ML - k_MC  =  (k_mesh - k_MC)   2-group FD diffusion approximation (no ADF, no SPH)
                  + (k_ref  - k_mesh) lattice-environment error (infinite-lattice spectrum vs in-core)
                  + (k_ML   - k_ref ) error ADDED BY THE ML SURROGATE

Surrogate uncertainty is propagated through the solver by drawing joint relative out-of-fold residual
vectors (see surrogate_uq.py) for every assembly type, and the resulting 90 % interval is checked
against the reference-constant result.

Outputs: models/core_campaign_validation.json, data/processed/core_campaign_table.csv,
         figures/core_campaign_error_budget.png, figures/core_campaign_power.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
import diffusion2g as d2
from project_config import FIGURE_DIR, MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs
from surrogate_uq import AssemblyUQ, load_split

CAMPAIGN_DIR = PROCESSED_DATA_DIR / "core_campaign"
TRAIN_ACTIVE = 16000 * 30          # active histories of one label-noise / training lattice run
REF_ACTIVE = 50000 * 45            # active histories of one campaign reference lattice run
N_NOISE_DRAWS = 100
CELLS = 10
N_DRAWS = 200
LATTICE_N = 7


def pcm(a, b):
    return (a - b) * 1e5


def type_state(cfg, t):
    return {**cfg["global"], **cfg["types"][t]}


def load_results():
    out = []
    for f in sorted(CAMPAIGN_DIR.glob("cfg_*.json")):
        out.append(json.loads(f.read_text()))
    return out


def xn_excess_from_training():
    """In-group (n,xn) neutron gain of the fast group, x = nuSs11 - Ss11 (1/cm).

    The stored scattering constants are multiplicity-weighted, and the 2-group balance of the solver drops
    the in-group excess, which biases every k computed from these constants low by ~190 pcm
    (diagnose_gc_consistency.py: -195 pcm -> -13 pcm when the tallied excess is added back). Per training case,
    x follows from the infinite-medium balance with the case's own Monte Carlo k_inf:
        (Sr1 - x) Sr2 - S12 S21 = (nuSf1 Sr2 + nuSf2 S12) / k_inf.
    It shows no learnable dependence on the inputs beyond noise, so the training-pool mean is used (training split only)."""
    tr, _ = load_split()
    r1 = tr["Sa1"] + tr["Ss1to2"]
    r2 = tr["Sa2"] + tr["Ss2to1"]
    N = tr["nuSf1"] * r2 + tr["nuSf2"] * tr["Ss1to2"]
    x = r1 - (N / tr["k_inf"] + tr["Ss1to2"] * tr["Ss2to1"]) / r2
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def with_xn(gc_arr, x):
    out = dict(gc_arr)
    out["Sa1"] = np.asarray(gc_arr["Sa1"], dtype=float) - x
    return out


def noise_bank():
    """Joint relative MC-noise vectors of all diffusion constants, from the repeat-seed study
    (run_validation_sets.py noise), rescaled from training to REFERENCE statistics. Deviations from each
    state's sample mean are inflated by sqrt(m/(m-1)). Returns (n, len(KEYS)) array or None."""
    f = PROCESSED_DATA_DIR / "assembly_label_noise.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    rows = []
    for _, g in d.groupby("state_tag"):
        m = len(g)
        if m < 3:
            continue
        v = g[d2.KEYS].values.astype(float)
        rows.append((v / v.mean(axis=0) - 1.0) * np.sqrt(m / (m - 1)))
    if not rows:
        return None
    return np.vstack(rows) * np.sqrt(TRAIN_ACTIVE / REF_ACTIVE)


def ref_noise_sigma(gc_ref, layout, pitch, bank, rng):
    """Std of k_ref and of assembly power caused by MC noise of the reference lattice constants
    (independent noise per assembly type, correlated across constants within a type)."""
    K = len(gc_ref)
    ks, Ps = [], []
    for _ in range(N_NOISE_DRAWS):
        gc = {}
        for t in range(K):
            e = bank[rng.integers(len(bank))]
            gc[t] = {k: gc_ref[t][k] * (1.0 + e[j]) for j, k in enumerate(d2.KEYS)}
        k, P, _ = d2.solve(d2.gc_from_types(layout, gc), CELLS, pitch)
        ks.append(k); Ps.append(P)
    return float(np.std(ks, ddof=1) * 1e5), float(np.max(np.std(Ps, axis=0, ddof=1) / np.mean(Ps, axis=0)) * 100)


def analyze_one(r, uq, rng, bank=None, xn=0.0):
    cfg = r["cfg"]
    n, K = cfg["core_n"], cfg["n_types"]
    layout = np.array(cfg["layout"])
    pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
    core = r["core"]
    k_mc = core["k_eff"]
    P_mc = np.array(core["power_map_mean1"])
    states = [type_state(cfg, t) for t in range(K)]

    gc_ref = {t: {k: r["ref_types"][str(t)][k] for k in d2.KEYS} for t in range(K)}
    k_ref, P_ref, _ = d2.solve(d2.gc_from_types(layout, gc_ref), CELLS, pitch)

    t0 = time.perf_counter()
    pred = uq.predict(states)
    gc_ml = {t: {k: float(pred[k][t]) for k in d2.KEYS} for t in range(K)}
    t_pred = time.perf_counter() - t0
    t0 = time.perf_counter()
    k_ml, P_ml, _ = d2.solve(d2.gc_from_types(layout, gc_ml), CELLS, pitch)
    t_solve = time.perf_counter() - t0

    mesh = {k: np.array(core["mesh_group_constants"][k]) for k in d2.KEYS}
    k_mesh, P_mesh, _ = d2.solve(mesh, CELLS, pitch)

    # the same three solves with the (n,xn)-consistent removal
    k_ref_x, P_ref_x, _ = d2.solve(with_xn(d2.gc_from_types(layout, gc_ref), xn), CELLS, pitch)
    k_ml_x, P_ml_x, _ = d2.solve(with_xn(d2.gc_from_types(layout, gc_ml), xn), CELLS, pitch)
    k_mesh_x, P_mesh_x, _ = d2.solve(with_xn(mesh, xn), CELLS, pitch)

    # surrogate uncertainty propagated through the solver (independent draws per assembly type)
    draws = [uq.sample(s, N_DRAWS, rng) for s in states]
    ks, Ps = np.empty(N_DRAWS), np.empty((N_DRAWS, n, n))
    for m in range(N_DRAWS):
        gc = {t: {k: float(draws[t][k][m]) for k in d2.KEYS} for t in range(K)}
        ks[m], Ps[m], _ = d2.solve(d2.gc_from_types(layout, gc), CELLS, pitch)
    k_lo, k_hi = np.quantile(ks, [0.05, 0.95])
    P_lo, P_hi = np.quantile(Ps, [0.05, 0.95], axis=0)

    sig_ref_k, sig_ref_P = ref_noise_sigma(gc_ref, layout, pitch, bank, rng) if bank is not None else (np.nan, np.nan)

    dP = lambda P: (P - P_mc) / P_mc * 100.0
    ml_vs_ref_P = (P_ml - P_ref) / P_ref * 100.0
    return {
        "id": cfg["id"], "core_n": n, "pattern": cfg["pattern"], "n_types": K,
        "enrichments": [round(t["enrichment_wt"], 3) for t in cfg["types"]],
        "k_mc": k_mc, "k_mc_std_pcm": core["k_eff_std"] * 1e5,
        "k_ref": k_ref, "k_ml": k_ml, "k_mesh": k_mesh,
        "dk_ref_vs_mc_pcm": pcm(k_ref, k_mc), "dk_ml_vs_mc_pcm": pcm(k_ml, k_mc),
        "dk_mesh_vs_mc_pcm": pcm(k_mesh, k_mc),
        "err_diffusion_pcm": pcm(k_mesh, k_mc),
        "err_environment_pcm": pcm(k_ref, k_mesh),
        "err_ml_added_pcm": pcm(k_ml, k_ref),
        "k_ref_xn": k_ref_x, "k_ml_xn": k_ml_x, "k_mesh_xn": k_mesh_x,
        "err_xn_balance_pcm": pcm(k_mesh, k_mesh_x),
        "err_spatial_diffusion_pcm": pcm(k_mesh_x, k_mc),
        "err_environment_xn_pcm": pcm(k_ref_x, k_mesh_x),
        "err_ml_added_xn_pcm": pcm(k_ml_x, k_ref_x),
        "dk_ref_xn_vs_mc_pcm": pcm(k_ref_x, k_mc), "dk_ml_xn_vs_mc_pcm": pcm(k_ml_x, k_mc),
        "power_err_ml_xn_max_pct": float(np.max(np.abs(dP(P_ml_x)))),
        "power_err_mesh_xn_max_pct": float(np.max(np.abs(dP(P_mesh_x)))),
        "power_err_ref_max_pct": float(np.max(np.abs(dP(P_ref)))),
        "power_err_ml_max_pct": float(np.max(np.abs(dP(P_ml)))),
        "power_err_ml_mean_pct": float(np.mean(np.abs(dP(P_ml)))),
        "power_err_mesh_max_pct": float(np.max(np.abs(dP(P_mesh)))),
        "power_ml_added_max_pct": float(np.max(np.abs(ml_vs_ref_P))),
        "power_mc_noise_max_pct": float(np.max(np.array(core["power_rel_std"])) * 100.0),
        "k_ref_noise_from_constants_pcm": sig_ref_k,
        "power_ref_noise_from_constants_max_pct": sig_ref_P,
        "k_ref_type_noise_pcm": [r["ref_types"][str(t)]["k_inf_std"] * 1e5 for t in range(K)],
        "uq_k_lo_pcm_vs_ml": pcm(k_lo, k_ml), "uq_k_hi_pcm_vs_ml": pcm(k_hi, k_ml),
        "uq_k_halfwidth_pcm": float(pcm(k_hi, k_lo) / 2),
        "uq_ref_in_k_interval": bool(k_lo <= k_ref <= k_hi),
        "uq_ref_in_power_interval_frac": float(np.mean((P_ref >= P_lo) & (P_ref <= P_hi))),
        "uq_power_halfwidth_pct_mean": float(np.mean((P_hi - P_lo) / 2 / P_ml) * 100.0),
        "t_mc_core_s": core["elapsed_s"],
        "t_lattice_runs_s": [r["ref_types"][str(t)]["elapsed_s"] for t in range(K)],
        "t_ml_predict_s": t_pred, "t_ml_solve_s": t_solve,
        "P_mc": P_mc.tolist(), "P_ml": P_ml.tolist(), "P_ref": P_ref.tolist(),
        "P_mesh": P_mesh.tolist(), "P_mc_rel_std": core["power_rel_std"],
    }


def summarise(df):
    def stats(x):
        x = np.asarray(x, dtype=float)
        return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                "mean_abs": float(np.abs(x).mean()), "median_abs": float(np.median(np.abs(x))),
                "rms": float(np.sqrt(np.mean(x ** 2))), "max_abs": float(np.abs(x).max()),
                "min": float(x.min()), "max": float(x.max())}
    S = {"n_configs": int(len(df))}
    for c in ["dk_ref_vs_mc_pcm", "dk_ml_vs_mc_pcm", "dk_mesh_vs_mc_pcm", "err_diffusion_pcm",
              "err_environment_pcm", "err_ml_added_pcm", "uq_k_halfwidth_pcm",
              "power_err_ref_max_pct", "power_err_ml_max_pct", "power_err_ml_mean_pct",
              "power_ml_added_max_pct", "power_mc_noise_max_pct", "k_mc_std_pcm",
              "err_xn_balance_pcm", "err_spatial_diffusion_pcm", "err_environment_xn_pcm", "err_ml_added_xn_pcm",
              "dk_ref_xn_vs_mc_pcm", "dk_ml_xn_vs_mc_pcm", "power_err_ml_xn_max_pct", "power_err_mesh_xn_max_pct"]:
        S[c] = stats(df[c])
    S["uq_coverage_k_ref_in_90"] = float(df["uq_ref_in_k_interval"].mean())
    sig = df["k_ref_noise_from_constants_pcm"].astype(float)
    if np.isfinite(sig).all():
        # ML-added error net of the MC noise carried by the reference constants (quadrature subtraction)
        S["k_ref_noise_from_constants_pcm"] = stats(sig)
        rms = S["err_ml_added_pcm"]["rms"]
        S["err_ml_added_intrinsic_rms_pcm"] = float(np.sqrt(max(rms ** 2 - np.mean(sig ** 2), 0.0)))
        S["power_ref_noise_from_constants_max_pct"] = stats(df["power_ref_noise_from_constants_max_pct"])
    S["uq_coverage_power_ref_in_90_mean"] = float(df["uq_ref_in_power_interval_frac"].mean())
    S["by_size"] = {}
    for n, g in df.groupby("core_n"):
        S["by_size"][int(n)] = {"n": int(len(g)),
                                "err_ml_added_pcm_mean_abs": float(g.err_ml_added_pcm.abs().mean()),
                                "dk_ml_vs_mc_pcm_mean": float(g.dk_ml_vs_mc_pcm.mean()),
                                "power_err_ml_max_pct_mean": float(g.power_err_ml_max_pct.mean())}
    S["by_pattern"] = {}
    for p, g in df.groupby("pattern"):
        S["by_pattern"][p] = {"n": int(len(g)),
                              "err_ml_added_pcm_mean_abs": float(g.err_ml_added_pcm.abs().mean()),
                              "dk_ref_vs_mc_pcm_mean": float(g.dk_ref_vs_mc_pcm.mean()),
                              "power_err_ml_max_pct_mean": float(g.power_err_ml_max_pct.mean())}
    return S


def make_figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.sort_values(["core_n", "pattern", "id"]).reset_index(drop=True)
    x = np.arange(len(d))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [2.0, 0.9, 1.6]})
    a = ax[0]
    a.axhline(0, color="k", lw=0.6)
    a.plot(x, d.dk_ref_vs_mc_pcm, "s", mfc="none", color="#8a8a8a", ms=4, label="lattice constants, as stored")
    a.plot(x, d.dk_ml_vs_mc_pcm, "o", mfc="none", color="#1e6091", ms=4, label="ML constants, as stored")
    a.plot(x, d.dk_ref_xn_vs_mc_pcm, "s", color="#5a5a5a", ms=4, label="lattice constants, (n,xn)-consistent")
    a.plot(x, d.dk_ml_xn_vs_mc_pcm, "o", color="#1e6091", ms=4, label="ML constants, (n,xn)-consistent")
    a.errorbar(x, np.zeros(len(x)), yerr=d.k_mc_std_pcm, fmt="none", ecolor="k", alpha=0.35, lw=1,
               label="Monte Carlo 1-sigma")
    a.set_xlabel("configuration (sorted by core size, pattern)")
    a.set_ylabel("k_eff (diffusion) - k_eff (Monte Carlo), pcm")
    a.set_title(f"k_eff error budget over {len(d)} colorsets")
    a.legend(fontsize=7, loc="best")
    b = ax[1]
    comp = ["err_xn_balance_pcm", "err_spatial_diffusion_pcm", "err_environment_xn_pcm", "err_ml_added_xn_pcm"]
    vals = [d[c].abs().mean() for c in comp]
    b.bar(["(n,xn)\nbalance", "spatial\ndiffusion", "lattice\nenviron.", "ML\nadded"], vals,
          color=["#4a4a4a", "#8a8a8a", "#b9b9b9", "#c0392b"])
    b.axhline(d.k_mc_std_pcm.mean() * np.sqrt(2 / np.pi), color="k", ls="--", lw=0.8)
    b.text(3.4, d.k_mc_std_pcm.mean() * np.sqrt(2 / np.pi), "MC noise", fontsize=6, ha="right", va="bottom")
    b.set_ylabel("mean |error| (pcm)")
    b.set_title("where the error comes from")
    c = ax[2]
    c.axhline(0, color="k", lw=0.6)
    c.vlines(x, d.uq_k_lo_pcm_vs_ml, d.uq_k_hi_pcm_vs_ml, color="#e6a6a0", lw=3,
             label="propagated 90% interval")
    c.plot(x, -d.err_ml_added_pcm, "d", color="#c0392b", ms=4, label="lattice-constant result minus ML")
    c.set_xlabel("configuration")
    c.set_ylabel("k_ref - k_ML (pcm)")
    c.set_title("error added by ML vs its propagated uncertainty")
    c.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "core_campaign_error_budget.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    colors = {3: "#1e6091", 4: "#2e8b57", 5: "#d98324"}
    for n, g in d.groupby("core_n"):
        pm = np.concatenate([np.ravel(p) for p in g.P_mc])
        pl = np.concatenate([np.ravel(p) for p in g.P_ml])
        ax[0].plot(pm, pl, ".", ms=5, color=colors[n], label=f"{n}x{n} ({len(g)} cores)")
    lo, hi = 0.6, 1.5
    ax[0].plot([lo, hi], [lo, hi], "k-", lw=0.8)
    ax[0].set_xlabel("assembly power, direct Monte Carlo")
    ax[0].set_ylabel("assembly power, ML pipeline")
    ax[0].legend(fontsize=8)
    ax[0].set_title("assembly power parity")
    err = np.concatenate([((np.array(pl) - np.array(pm)) / np.array(pm) * 100).ravel()
                          for pl, pm in zip(d.P_ml, d.P_mc)])
    ax[1].hist(err, bins=30, color="#1e6091", alpha=0.85)
    ax[1].set_xlabel("assembly power error, ML pipeline vs Monte Carlo (%)")
    ax[1].set_ylabel("assemblies")
    ax[1].set_title(f"{len(err)} assemblies, max |err| {np.abs(err).max():.2f}%")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "core_campaign_power.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ensure_project_dirs()
    res = load_results()
    if not res:
        print("no campaign results yet")
        return
    uq = AssemblyUQ()
    rng = np.random.default_rng(12345)
    bank = noise_bank()
    print("reference-constant noise bank:", "none (needs >= 3 repeat runs per state)" if bank is None
          else f"{len(bank)} joint vectors, rescaled to reference statistics")
    xn, xn_se = xn_excess_from_training()
    print(f"in-group (n,xn) excess from the training pool: {xn:.3e} +- {xn_se:.1e} 1/cm")
    rows = [analyze_one(r, uq, rng, bank, xn) for r in res]
    df = pd.DataFrame(rows)
    keep = [c for c in df.columns if not c.startswith("P_") and c not in ("t_lattice_runs_s",
            "k_ref_type_noise_pcm", "enrichments")]
    df[keep].to_csv(PROCESSED_DATA_DIR / "core_campaign_table.csv", index=False)
    S = summarise(df)
    S["xn_excess_per_cm"] = {"mean": xn, "standard_error": xn_se}
    out = {"summary": S, "per_config": rows,
           "protocol": "2-group FD diffusion, 10 cells/assembly side; ML constants from the CV-selected "
                       "assembly surrogate; 200 joint-residual draws per assembly type for the 90% interval"}
    (MODEL_DIR / "core_campaign_validation.json").write_text(json.dumps(out, indent=1))
    make_figures(df)
    s = S
    print(f"{s['n_configs']} configurations")
    for c in ["dk_ref_vs_mc_pcm", "dk_ml_vs_mc_pcm", "err_diffusion_pcm", "err_environment_pcm",
              "err_ml_added_pcm", "uq_k_halfwidth_pcm"]:
        v = s[c]
        print(f"  {c:24s} mean {v['mean']:+8.1f}  mean|.| {v['mean_abs']:7.1f}  std {v['std']:6.1f}  max|.| {v['max_abs']:7.1f}")
    for c in ["power_err_ref_max_pct", "power_err_ml_max_pct", "power_ml_added_max_pct", "power_mc_noise_max_pct"]:
        v = s[c]
        print(f"  {c:24s} mean {v['mean']:6.2f}  max {v['max']:6.2f}")
    print(f"  UQ: 90% interval covers lattice-constant result in k for {s['uq_coverage_k_ref_in_90']*100:.0f}% of configs; "
          f"power for {s['uq_coverage_power_ref_in_90_mean']*100:.0f}% of assemblies")
    print("  -- with (n,xn)-consistent removal --")
    for c in ["err_xn_balance_pcm", "err_spatial_diffusion_pcm", "err_environment_xn_pcm", "err_ml_added_xn_pcm",
              "dk_ref_xn_vs_mc_pcm", "dk_ml_xn_vs_mc_pcm"]:
        v = s[c]
        print(f"  {c:24s} mean {v['mean']:+8.1f}  mean|.| {v['mean_abs']:7.1f}  std {v['std']:6.1f}  max|.| {v['max_abs']:7.1f}")
    for c in ["power_err_ml_xn_max_pct", "power_err_mesh_xn_max_pct"]:
        print(f"  {c:24s} mean {s[c]['mean']:6.2f}  max {s[c]['max']:6.2f}")
    if "k_ref_noise_from_constants_pcm" in s:
        print(f"  k_ref noise from reference-constant MC noise: rms {s['k_ref_noise_from_constants_pcm']['rms']:.1f} pcm; "
              f"ML-added intrinsic rms {s['err_ml_added_intrinsic_rms_pcm']:.1f} pcm")
    print("  by size:", json.dumps(s["by_size"]))


if __name__ == "__main__":
    main()
