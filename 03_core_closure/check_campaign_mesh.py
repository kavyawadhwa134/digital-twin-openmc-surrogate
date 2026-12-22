"""Mesh-convergence check of the core-campaign k_eff error decomposition (LWR paper, Eq. 1).

Every diffusion solve behind the campaign error budget (analyze_core_campaign.py,
analyze_campaign_highstat.py) uses CELLS = 10 finite-difference cells per assembly side. This script
measures how much the decomposition

    k_ML - k_MC = (k_ML    - kx_ML  )   (n,xn) balance convention
                + (kx_mesh - k_MC   )   spatial diffusion (constants tallied per assembly in the core MC)
                + (kx_ref  - kx_mesh)   lattice environment (high-statistics, HS, reference constants)
                + (kx_ML   - kx_ref )   added by the ML surrogate (against the HS reference constants)

and the classical error kx_ref - k_MC depend on that choice (x = (n,xn)-consistent removal). Every term
is solved for all 35 reflective colorsets at n_cell = 2, 5, 10, 20, 40. Environment, ML-added and
balance are differences of two solves on the SAME mesh, so most of the finite-difference error cancels
in them. The spatial and classical terms compare one diffusion solve with Monte Carlo and carry the full
discretisation error of the mesh. That error is estimated by h^2 Richardson extrapolation of the 20- and
40-cell solves. The scheme is second order: cell-centred, harmonic-mean face coupling, assembly
boundaries on cell faces. The observed successive-difference ratios are reported as a check (4 for h^2).

Step 1 reproduces the published terms at n_cell = CELLS = 10 with the same inputs, functions and solver
call as the two analysis scripts. It compares them, configuration by configuration, with the stored
values in models/core_campaign_validation.json and models/core_campaign_highstat.json. Any difference
above 1e-6 pcm (1e-6 % for powers) stops the script before anything is written. Step 2 repeats every
solve on the other meshes with the solver defaults unchanged (only n_cell varies). Step 3 repeats them
all with an outer tolerance of 1e-12, to bound the iteration error in the mesh differences. The solver's
source criterion is an absolute change of the normalised per-cell source, so it loosens as the mesh is
refined. The convergence ratios use the tight-tolerance solves. For the configurations in the
convergence table, one more solve on 80 cells checks the Richardson limit itself.

Inputs (read only): data/processed/core_campaign/cfg_*.json, data/processed/core_campaign_hs/hs/*.json,
the assembly surrogate bundles, the training split (for the (n,xn) excess) and the two JSONs above.
Output: models/campaign_mesh_convergence.json (nothing else is written).

Usage:  python 03_core_closure/check_campaign_mesh.py
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
import diffusion2g as d2  # noqa: E402
from analyze_campaign_highstat import HS_DIR, load_hs  # noqa: E402
from analyze_core_campaign import (CELLS, LATTICE_N, load_results, pcm, type_state, with_xn,  # noqa: E402
                                   xn_excess_from_training)
from project_config import MODEL_DIR  # noqa: E402
from surrogate_uq import AssemblyUQ  # noqa: E402

MESHES = (2, 5, 10, 20, 40)          # cells per assembly side; CELLS (= 10) is the paper's mesh
CHECK_MESH = 80                      # extra mesh for the configurations of the convergence table only
CHECK_PIPES = ("mesh_x", "hs_x")     # the pipelines whose terms carry the discretisation error
TIGHT_TOL = 1e-12                    # outer tolerance of the iteration-error check
REPRO_TOL_PCM = 1e-6                 # allowed |this script - stored| at CELLS, k terms (pcm)
REPRO_TOL_PCT = 1e-6                 # same for assembly powers (%)
OUT_PATH = MODEL_DIR / "campaign_mesh_convergence.json"
DEFAULT_TOL = inspect.signature(d2.solve).parameters["tol"].default
MAX_OUTER = inspect.signature(d2.solve).parameters["max_outer"].default

# Diffusion pipelines solved on every mesh (constants source, removal convention):
#   ref, ref_x    original campaign lattice references, as stored / (n,xn)-consistent
#   hs_x          high-statistics lattice references, (n,xn)-consistent     (kx_ref of Eq. 1)
#   ml, ml_x      surrogate-predicted constants                              (k_ML, kx_ML)
#   mesh, mesh_x  constants tallied per assembly in the core Monte Carlo     (kx_mesh)
PIPES = ("ref", "ref_x", "hs_x", "ml", "ml_x", "mesh", "mesh_x")

# k_eff terms in pcm as (minuend, subtrahend); "mc" is the direct Monte Carlo k_eff of the core.
TERMS = {
    "spatial": ("mesh_x", "mc"),              # Eq. 1 spatial diffusion (carries the FD mesh error)
    "environment_hs": ("hs_x", "mesh_x"),     # Eq. 1 lattice environment, HS references
    "ml_added_hs": ("ml_x", "hs_x"),          # Eq. 1 ML-added, against HS references
    "balance": ("ml", "ml_x"),                # Eq. 1 (n,xn) balance convention
    "classical_hs": ("hs_x", "mc"),           # classical two-step error, HS references
    "ml_total": ("ml", "mc"),                 # = balance + spatial + environment_hs + ml_added_hs
    "environment_orig": ("ref_x", "mesh_x"),  # the same terms with the original references, as in
    "ml_added_orig": ("ml_x", "ref_x"),       # core_campaign_validation.json
    "classical_orig": ("ref_x", "mc"),
    "balance_mesh": ("mesh", "mesh_x"),       # balance as defined in core_campaign_validation.json
}
MAIN_TERMS = ("spatial", "environment_hs", "ml_added_hs", "classical_hs", "balance")
EQ1_TERMS = ("balance", "spatial", "environment_hs", "ml_added_hs")
POWER_PIPES = ("ref", "hs_x", "ml_x", "mesh_x")
RATIO_PIPES = ("mesh_x", "hs_x", "ml_x")

# stored per-configuration quantity -> what this script recomputes at CELLS
VALIDATION_K = {"k_ref": "ref", "k_ml": "ml", "k_mesh": "mesh",
                "k_ref_xn": "ref_x", "k_ml_xn": "ml_x", "k_mesh_xn": "mesh_x"}
VALIDATION_TERMS = {"err_spatial_diffusion_pcm": "spatial", "err_environment_xn_pcm": "environment_orig",
                    "err_ml_added_xn_pcm": "ml_added_orig", "dk_ref_xn_vs_mc_pcm": "classical_orig",
                    "err_xn_balance_pcm": "balance_mesh", "dk_ml_vs_mc_pcm": "ml_total"}
VALIDATION_POWER_ERR = {"power_err_ref_max_pct": "ref", "power_err_ml_max_pct": "ml",
                        "power_err_mesh_max_pct": "mesh", "power_err_ml_xn_max_pct": "ml_x",
                        "power_err_mesh_xn_max_pct": "mesh_x"}
VALIDATION_POWER_MAP = {"P_ref": "ref", "P_ml": "ml", "P_mesh": "mesh"}
HIGHSTAT_TERMS = {"ml_added_hs_pcm": "ml_added_hs", "env_hs_pcm": "environment_hs",
                  "ref_hs_vs_mc_pcm": "classical_hs", "ml_added_orig_pcm": "ml_added_orig",
                  "env_orig_pcm": "environment_orig"}
SUMMARY_PAIRS = [("core_campaign_validation.json", "err_spatial_diffusion_pcm", "spatial"),
                 ("core_campaign_validation.json", "err_environment_xn_pcm", "environment_orig"),
                 ("core_campaign_validation.json", "err_ml_added_xn_pcm", "ml_added_orig"),
                 ("core_campaign_validation.json", "dk_ref_xn_vs_mc_pcm", "classical_orig"),
                 ("core_campaign_validation.json", "err_xn_balance_pcm", "balance_mesh"),
                 ("core_campaign_highstat.json", "ml_added_hs_pcm", "ml_added_hs"),
                 ("core_campaign_highstat.json", "env_hs_pcm", "environment_hs"),
                 ("core_campaign_highstat.json", "ref_hs_vs_mc_pcm", "classical_hs")]


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "mean_abs": float(np.abs(v).mean()), "rms": float(np.sqrt(np.mean(v ** 2))),
            "max_abs": float(np.abs(v).max()), "std": float(v.std(ddof=1)), "min": float(v.min()),
            "max": float(v.max()), "n": int(len(v))}


def richardson(k_coarse, k_fine):
    """h^2 Richardson extrapolation from the solutions on meshes h and h/2."""
    return k_fine + (k_fine - k_coarse) / 3.0


def ratio(a, b):
    return float(a / b) if abs(b) > 1e-14 else None


def max_rel_pct(P, P0):
    return float(np.max(np.abs((P - P0) / P0)) * 100.0)


def constants(rec, uq, xn):
    """Per-assembly constant arrays of every pipeline, built as in the two analysis scripts."""
    cfg = rec["cfg"]
    K, layout = cfg["n_types"], np.array(cfg["layout"])
    hs = load_hs(HS_DIR, rec, False)
    pred = uq.predict([type_state(cfg, t) for t in range(K)])
    gc_ref = {t: {k: rec["ref_types"][str(t)][k] for k in d2.KEYS} for t in range(K)}
    gc_hs = {t: {k: hs[t][k] for k in d2.KEYS} for t in range(K)}
    gc_ml = {t: {k: float(pred[k][t]) for k in d2.KEYS} for t in range(K)}
    ref, hsa, ml = (d2.gc_from_types(layout, g) for g in (gc_ref, gc_hs, gc_ml))
    mesh = {k: np.array(rec["core"]["mesh_group_constants"][k]) for k in d2.KEYS}
    return {"ref": ref, "ref_x": with_xn(ref, xn), "hs_x": with_xn(hsa, xn),
            "ml": ml, "ml_x": with_xn(ml, xn), "mesh": mesh, "mesh_x": with_xn(mesh, xn)}


def solve_all(gcs, pitch, tol=None):
    """{(pipe, n_cell): (k, P, outer iterations)}. tol=None makes the analysis scripts' call (solver default)."""
    kw = {} if tol is None else {"tol": tol}
    return {(p, n): d2.solve(gcs[p], n, pitch, **kw) for p in PIPES for n in MESHES}


def terms_of(sol, k_mc):
    def k(name, n):
        return k_mc if name == "mc" else sol[name, n][0]
    return {t: {n: pcm(k(a, n), k(b, n)) for n in MESHES} for t, (a, b) in TERMS.items()}


def analyze_config(rec, uq, xn):
    cfg, core = rec["cfg"], rec["core"]
    pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
    k_mc = core["k_eff"]
    P_mc = np.array(core["power_map_mean1"])
    gcs = constants(rec, uq, xn)
    sol = solve_all(gcs, pitch)
    tight = solve_all(gcs, pitch, TIGHT_TOL)
    T, T_tight = terms_of(sol, k_mc), terms_of(tight, k_mc)
    its = [sol[key][2] for key in sol] + [tight[key][2] for key in tight]
    if max(its) >= MAX_OUTER:
        raise RuntimeError(f"cfg {cfg['id']}: outer iteration limit reached")

    kR = {p: richardson(sol[p, 20][0], sol[p, 40][0]) for p in PIPES}
    kR_1020 = {p: richardson(sol[p, 10][0], sol[p, 20][0]) for p in PIPES}
    rich = {"spatial_20_40": pcm(kR["mesh_x"], k_mc), "spatial_10_20": pcm(kR_1020["mesh_x"], k_mc),
            "classical_hs_20_40": pcm(kR["hs_x"], k_mc), "classical_hs_10_20": pcm(kR_1020["hs_x"], k_mc),
            "environment_hs_20_40": pcm(kR["hs_x"], kR["mesh_x"]), "ml_added_hs_20_40": pcm(kR["ml_x"], kR["hs_x"])}
    # discretisation error of each mesh = solve on that mesh minus the Richardson (20, 40) limit
    mesh_err = {name: {n: pcm(sol[p, n][0], kR[p]) for n in MESHES}
                for name, p in (("spatial", "mesh_x"), ("classical_hs", "hs_x"), ("ml_x", "ml_x"))}

    conv = {}
    for p in RATIO_PIPES:
        kt = {n: tight[p, n][0] for n in MESHES}
        r_10_20_40 = ratio(kt[10] - kt[20], kt[20] - kt[40])
        conv[p] = {"k": {str(n): kt[n] for n in MESHES},
                   "diff_pcm": {"5_10": pcm(kt[10], kt[5]), "10_20": pcm(kt[20], kt[10]), "20_40": pcm(kt[40], kt[20])},
                   "ratio_2_5_10": ratio(kt[2] - kt[5], kt[5] - kt[10]),       # h^2 -> 7
                   "ratio_5_10_20": ratio(kt[5] - kt[10], kt[10] - kt[20]),    # h^2 -> 4
                   "ratio_10_20_40": r_10_20_40,                               # h^2 -> 4
                   "order_10_20_40": float(np.log2(r_10_20_40)) if r_10_20_40 and r_10_20_40 > 0 else None}

    P = {key: v[1] for key, v in sol.items()}
    row = {
        "id": cfg["id"], "core_n": cfg["core_n"], "pattern": cfg["pattern"], "n_types": cfg["n_types"],
        "k_mc": k_mc, "k_mc_std_pcm": core["k_eff_std"] * 1e5,
        "k": {p: {str(n): sol[p, n][0] for n in MESHES} for p in PIPES},
        "outer_iterations": {p: {str(n): int(sol[p, n][2]) for n in MESHES} for p in PIPES},
        "terms_pcm": {t: {str(n): v for n, v in T[t].items()} for t in TERMS},
        "eq1_closure_residual_pcm": max(abs(sum(T[t][n] for t in EQ1_TERMS) - T["ml_total"][n]) for n in MESHES),
        "richardson_pcm": rich,
        "mesh_error_vs_richardson_pcm": {name: {str(n): v for n, v in d.items()} for name, d in mesh_err.items()},
        "power_err_vs_mc_max_pct": {p: {str(n): max_rel_pct(P[p, n], P_mc) for n in MESHES} for p in POWER_PIPES},
        "power_change_vs_10_max_pct": {p: {str(n): max_rel_pct(P[p, n], P[p, CELLS]) for n in MESHES if n != CELLS}
                                       for p in POWER_PIPES},
        "power_ml_added_hs_max_pct": {str(n): max_rel_pct(P["ml_x", n], P["hs_x", n]) for n in MESHES},
        "iteration_error": {"max_abs_k_pcm": max(abs(pcm(sol[key][0], tight[key][0])) for key in sol),
                            "max_abs_term_pcm": max(abs(T[t][n] - T_tight[t][n]) for t in TERMS for n in MESHES),
                            "max_abs_richardson_spatial_pcm": abs(rich["spatial_20_40"] - pcm(
                                richardson(tight["mesh_x", 20][0], tight["mesh_x", 40][0]), k_mc))},
        "convergence": conv,
    }
    # quantities compared with the stored JSONs (paper mesh only; dropped before writing)
    row["_repro"] = {"k": {p: sol[p, CELLS][0] for p in PIPES},
                     "terms": {t: T[t][CELLS] for t in TERMS},
                     "ref_orig_minus_hs_pcm": pcm(sol["ref_x", CELLS][0], sol["hs_x", CELLS][0]),
                     "P": {p: P[p, CELLS] for p in PIPES}, "P_mc": P_mc}
    return row


def reproduction(rows, validation, highstat):
    """Max over configurations of |this script - stored| at CELLS, per stored quantity; plus summary stats."""
    val = {r["id"]: r for r in validation["per_config"]}
    hst = {r["id"]: r for r in highstat["per_config"]}
    assert set(val) == set(hst) == {r["id"] for r in rows}, "configuration sets differ"
    dv, dh = {}, {}

    def upd(d, key, x):
        d[key] = max(d.get(key, 0.0), float(x))

    for r in rows:
        R, v, h = r["_repro"], val[r["id"]], hst[r["id"]]
        for key, p in VALIDATION_K.items():
            upd(dv, key + " (pcm)", abs(pcm(R["k"][p], v[key])))
        for key, t in VALIDATION_TERMS.items():
            upd(dv, key, abs(R["terms"][t] - v[key]))
        for key, p in VALIDATION_POWER_ERR.items():
            upd(dv, key, abs(max_rel_pct(R["P"][p], R["P_mc"]) - v[key]))
        for key, p in VALIDATION_POWER_MAP.items():
            upd(dv, key + " (x100)", np.max(np.abs(R["P"][p] - np.array(v[key]))) * 100.0)
        for key, t in HIGHSTAT_TERMS.items():
            upd(dh, key, abs(R["terms"][t] - h[key]))
        upd(dh, "ref_orig_minus_hs_pcm", abs(R["ref_orig_minus_hs_pcm"] - h["ref_orig_minus_hs_pcm"]))
        upd(dh, "power_ml_added_hs_max_pct",
            abs(max_rel_pct(R["P"]["ml_x"], R["P"]["hs_x"]) - h["power_ml_added_hs_max_pct"]))

    stored = {"core_campaign_validation.json": validation["summary"], "core_campaign_highstat.json": highstat["summary"]}
    summary = {}
    for src, key, t in SUMMARY_PAIRS:
        mine = stats([r["_repro"]["terms"][t] for r in rows])
        summary[f"{src}:{key}"] = {"term": t, **{s: {"stored": stored[src][key][s], "this_script": mine[s]}
                                                 for s in ("mean", "mean_abs", "rms", "max_abs")}}
    worst_pcm = max([x for k, x in dv.items() if "pct" not in k and "x100" not in k] +
                    [x for k, x in dh.items() if "pct" not in k])
    worst_pct = max([x for k, x in dv.items() if "pct" in k or "x100" in k] +
                    [x for k, x in dh.items() if "pct" in k])
    worst_summary = max(abs(e[s]["stored"] - e[s]["this_script"]) for e in summary.values()
                        for s in ("mean", "mean_abs", "rms", "max_abs"))
    return {"n_cell": CELLS, "tolerance_pcm": REPRO_TOL_PCM, "tolerance_pct": REPRO_TOL_PCT,
            "max_abs_diff_per_config": {"core_campaign_validation.json": dv, "core_campaign_highstat.json": dh},
            "max_abs_diff_k_terms_pcm": worst_pcm, "max_abs_diff_powers_pct": worst_pct,
            "max_abs_diff_summary_stats_pcm": worst_summary, "summary_stats": summary,
            "passed": bool(worst_pcm <= REPRO_TOL_PCM and worst_pct <= REPRO_TOL_PCT
                           and worst_summary <= REPRO_TOL_PCM)}


def summarise(rows):
    S = {"n_configs": len(rows), "by_size": {str(c): sum(r["core_n"] == c for r in rows) for c in (3, 4, 5)},
         "k_mc_std_pcm_mean": float(np.mean([r["k_mc_std_pcm"] for r in rows]))}
    S["by_mesh"] = {str(n): {t: stats([r["terms_pcm"][t][str(n)] for r in rows]) for t in TERMS} for n in MESHES}
    S["change_vs_10"] = {
        str(n): {t: stats([r["terms_pcm"][t][str(n)] - r["terms_pcm"][t][str(CELLS)] for r in rows]) for t in TERMS}
        for n in MESHES if n != CELLS}
    rich = {key: stats([r["richardson_pcm"][key] for r in rows]) for key in rows[0]["richardson_pcm"]}
    rich["spatial_mesh_error_by_mesh"] = {
        str(n): stats([r["mesh_error_vs_richardson_pcm"]["spatial"][str(n)] for r in rows]) for n in MESHES}
    rich["classical_hs_mesh_error_by_mesh"] = {
        str(n): stats([r["mesh_error_vs_richardson_pcm"]["classical_hs"][str(n)] for r in rows]) for n in MESHES}
    rich["spatial_estimate_10_20_minus_20_40"] = stats(
        [r["richardson_pcm"]["spatial_10_20"] - r["richardson_pcm"]["spatial_20_40"] for r in rows])
    rich["spatial_change_10_to_richardson"] = stats(
        [r["richardson_pcm"]["spatial_20_40"] - r["terms_pcm"]["spatial"][str(CELLS)] for r in rows])
    S["richardson_h2_20_40"] = rich

    def mm(v):
        v = np.asarray(v, dtype=float)
        return {"mean": float(v.mean()), "max": float(v.max())}
    S["power"] = {
        "change_vs_10_max_pct": {str(n): {p: mm([r["power_change_vs_10_max_pct"][p][str(n)] for r in rows])
                                          for p in POWER_PIPES} for n in MESHES if n != CELLS},
        "err_vs_mc_max_pct": {str(n): {p: mm([r["power_err_vs_mc_max_pct"][p][str(n)] for r in rows])
                                       for p in POWER_PIPES} for n in MESHES},
        "ml_added_hs_max_pct": {str(n): mm([r["power_ml_added_hs_max_pct"][str(n)] for r in rows]) for n in MESHES},
    }
    S["convergence_ratio_all_configs"] = {}
    for p in RATIO_PIPES:
        d = {}
        for key in ("ratio_2_5_10", "ratio_5_10_20", "ratio_10_20_40", "order_10_20_40"):
            v = np.array([r["convergence"][p][key] for r in rows], dtype=float)
            d[key] = {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                      "n_undefined": int(np.isnan(v).sum())}
        d["monotone_configs"] = int(sum(
            len({np.sign(x) for x in r["convergence"][p]["diff_pcm"].values()}) == 1 for r in rows))
        S["convergence_ratio_all_configs"][p] = d
    S["iteration_error_default_vs_tight_tol"] = {
        key: float(max(r["iteration_error"][key] for r in rows))
        for key in ("max_abs_k_pcm", "max_abs_term_pcm", "max_abs_richardson_spatial_pcm")}
    S["eq1_closure_residual_max_pcm"] = float(max(r["eq1_closure_residual_pcm"] for r in rows))
    S["max_outer_iterations_default_tol"] = int(max(max(v.values()) for r in rows for v in r["outer_iterations"].values()))
    return S


def selected_for_order(rows):
    """First configuration of each core size plus the one with the largest spatial mesh error at CELLS."""
    ids = [min(r["id"] for r in rows if r["core_n"] == c) for c in (3, 4, 5)]
    worst = max(rows, key=lambda r: abs(r["mesh_error_vs_richardson_pcm"]["spatial"][str(CELLS)]))["id"]
    return ids + ([worst] if worst not in ids else [])


def richardson_check(rec, row, uq, xn):
    """One more solve on CHECK_MESH (tight tolerance): compares the h^2 Richardson limits from (20, 40) and
    (40, 80), which bounds the extrapolation error of the mesh-converged spatial and classical terms."""
    pitch = LATTICE_N * rec["cfg"]["global"]["pin_pitch_cm"]
    gcs = constants(rec, uq, xn)
    out = {}
    for p in CHECK_PIPES:
        kt = {int(n): v for n, v in row["convergence"][p]["k"].items()}     # tight-tolerance solves
        k80, _, it = d2.solve(gcs[p], CHECK_MESH, pitch, tol=TIGHT_TOL)
        if it >= MAX_OUTER:
            raise RuntimeError(f"cfg {row['id']}: outer iteration limit reached on {CHECK_MESH} cells")
        r_20_40, r_40_80 = richardson(kt[20], kt[40]), richardson(kt[40], k80)
        out[p] = {"k_80": k80, "ratio_20_40_80": ratio(kt[20] - kt[40], kt[40] - k80),
                  "richardson_40_80_minus_20_40_pcm": pcm(r_40_80, r_20_40),
                  "k_80_minus_richardson_20_40_pcm": pcm(k80, r_20_40)}
    return out


def print_report(S, rep, sel_rows, xn, elapsed):
    print(f"in-group (n,xn) excess {xn:.4e} 1/cm; {S['n_configs']} reflective colorsets {S['by_size']}; "
          f"meshes {list(MESHES)} cells/assembly side; {elapsed:.0f} s")
    dv, dh = rep["max_abs_diff_per_config"].values()
    print(f"CELLS = {CELLS} reproduction, max |this - stored| per config: k/terms {rep['max_abs_diff_k_terms_pcm']:.1e} pcm, "
          f"powers {rep['max_abs_diff_powers_pct']:.1e} %, summary stats {rep['max_abs_diff_summary_stats_pcm']:.1e} pcm "
          f"({len(dv)} + {len(dh)} quantities) -> {'PASSED' if rep['passed'] else 'FAILED'}")
    print(f"\n{'term (pcm)':16s}{'cells':>6s}{'mean':>9s}{'mean|.|':>9s}{'rms':>8s}{'max|.|':>8s}"
          f"{'d10 mean|.|':>13s}{'d10 max|.|':>12s}")
    for t in MAIN_TERMS:
        for n in MESHES:
            s = S["by_mesh"][str(n)][t]
            d = "" if n == CELLS else (f"{S['change_vs_10'][str(n)][t]['mean_abs']:13.3f}"
                                       f"{S['change_vs_10'][str(n)][t]['max_abs']:12.3f}")
            print(f"{t:16s}{n:6d}{s['mean']:+9.2f}{s['mean_abs']:9.2f}{s['rms']:8.2f}{s['max_abs']:8.2f}{d}")
        key = {"spatial": "spatial_20_40", "classical_hs": "classical_hs_20_40",
               "environment_hs": "environment_hs_20_40", "ml_added_hs": "ml_added_hs_20_40"}.get(t)
        if key:
            s = S["richardson_h2_20_40"][key]
            print(f"{t:16s}{'R':>6s}{s['mean']:+9.2f}{s['mean_abs']:9.2f}{s['rms']:8.2f}{s['max_abs']:8.2f}"
                  "   (h^2 Richardson, 20/40)")
    e = S["richardson_h2_20_40"]["spatial_mesh_error_by_mesh"][str(CELLS)]
    c = S["richardson_h2_20_40"]["spatial_estimate_10_20_minus_20_40"]
    print(f"\nFD error of the spatial term at {CELLS} cells (kx_mesh(10) - Richardson): mean {e['mean']:+.2f}, "
          f"mean|.| {e['mean_abs']:.2f}, max|.| {e['max_abs']:.2f} pcm; Richardson (10,20) vs (20,40) "
          f"max|.| {c['max_abs']:.3f} pcm")
    pw = S["power"]["change_vs_10_max_pct"]["40"]
    print("max assembly-power change 10 -> 40 cells (mean / max over configs): " +
          ", ".join(f"{p} {pw[p]['mean']:.3f}/{pw[p]['max']:.3f} %" for p in POWER_PIPES))
    pe = S["power"]["err_vs_mc_max_pct"]
    print("max power error vs MC, reference as stored (mean / max): " +
          ", ".join(f"{n}: {pe[str(n)]['ref']['mean']:.2f}/{pe[str(n)]['ref']['max']:.2f}" for n in MESHES) + " %")
    it = S["iteration_error_default_vs_tight_tol"]
    print(f"iteration error (default tol {DEFAULT_TOL:g} vs {TIGHT_TOL:g}): k {it['max_abs_k_pcm']:.1e}, "
          f"terms {it['max_abs_term_pcm']:.1e}, Richardson spatial {it['max_abs_richardson_spatial_pcm']:.1e} pcm; "
          f"Eq. 1 closure residual {S['eq1_closure_residual_max_pcm']:.1e} pcm")
    print(f"\nconvergence of k (tol {TIGHT_TOL:g}); successive-difference ratio, h^2 -> 4 (2-5-10: 7)")
    print(f"{'id':>4s}{'size':>5s} {'pattern':14s}{'pipe':>7s}{'dk 5-10':>9s}{'dk 10-20':>9s}{'dk 20-40':>9s}"
          f"{'r 2-5-10':>9s}{'r 5-10-20':>10s}{'r 10-20-40':>11s}{'p':>6s}")
    for r in sel_rows:
        for p in RATIO_PIPES:
            q = r["convergence"][p]
            f = lambda x, w: f"{x:{w}.2f}" if x is not None else f"{'-':>{w}s}"
            print(f"{r['id']:4d}{r['core_n']:5d} {r['pattern']:14s}{p:>7s}{q['diff_pcm']['5_10']:9.3f}"
                  f"{q['diff_pcm']['10_20']:9.3f}{q['diff_pcm']['20_40']:9.3f}{f(q['ratio_2_5_10'], 9)}"
                  f"{f(q['ratio_5_10_20'], 10)}{f(q['ratio_10_20_40'], 11)}{f(q['order_10_20_40'], 6)}")
    for p in RATIO_PIPES:
        a = S["convergence_ratio_all_configs"][p]
        print(f"all {S['n_configs']} configs, {p}: ratio 10-20-40 median {a['ratio_10_20_40']['median']:.2f} "
              f"[{a['ratio_10_20_40']['min']:.2f}, {a['ratio_10_20_40']['max']:.2f}], 5-10-20 median "
              f"{a['ratio_5_10_20']['median']:.2f}; monotone in {a['monotone_configs']}/{S['n_configs']}")
    c = S[f"richardson_check_{CHECK_MESH}_selected"]
    print(f"{CHECK_MESH}-cell check (configs {c['configs']}; {', '.join(CHECK_PIPES)}): ratio 20-40-80 "
          f"{c['ratio_20_40_80_min']:.2f}-{c['ratio_20_40_80_max']:.2f}, |Richardson(40,80) - Richardson(20,40)| "
          f"<= {c['max_abs_richardson_40_80_minus_20_40_pcm']:.3f} pcm")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter).parse_args()
    # The pickled Ss2to1 pipeline (StandardScaler + custom SubsampledGPR) fails sklearn's post-hoc
    # check_is_fitted, so sklearn 1.6/1.7 warns on every predict although the prediction itself works.
    # The predictions are verified against the stored JSONs below.
    warnings.filterwarnings("ignore", message="This Pipeline instance is not fitted yet", category=FutureWarning)
    t0 = time.perf_counter()
    recs = load_results()
    uq = AssemblyUQ()
    xn, xn_se = xn_excess_from_training()
    rows = [analyze_config(rec, uq, xn) for rec in recs]

    validation = json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())
    highstat = json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())
    rep = reproduction(rows, validation, highstat)
    if not rep["passed"]:
        print(json.dumps(rep["max_abs_diff_per_config"], indent=1))
        raise SystemExit(f"CELLS = {CELLS} reproduction FAILED (k/terms {rep['max_abs_diff_k_terms_pcm']:.2e} pcm, "
                         f"powers {rep['max_abs_diff_powers_pct']:.2e} %); nothing written")
    for r in rows:
        del r["_repro"]

    S = summarise(rows)
    sel = selected_for_order(rows)
    sel_rows = [r for r in rows if r["id"] in sel]
    check = {r["id"]: richardson_check(next(rec for rec in recs if rec["cfg"]["id"] == r["id"]), r, uq, xn)
             for r in sel_rows}
    S["convergence_order_selected"] = [
        {"id": r["id"], "core_n": r["core_n"], "pattern": r["pattern"], **r["convergence"],
         f"richardson_check_{CHECK_MESH}": check[r["id"]]} for r in sel_rows]
    S[f"richardson_check_{CHECK_MESH}_selected"] = {
        "configs": sel, "pipelines": list(CHECK_PIPES),
        "max_abs_richardson_40_80_minus_20_40_pcm": float(max(
            abs(c[p]["richardson_40_80_minus_20_40_pcm"]) for c in check.values() for p in CHECK_PIPES)),
        "ratio_20_40_80_min": float(min(c[p]["ratio_20_40_80"] for c in check.values() for p in CHECK_PIPES)),
        "ratio_20_40_80_max": float(max(c[p]["ratio_20_40_80"] for c in check.values() for p in CHECK_PIPES))}
    elapsed = time.perf_counter() - t0
    out = {
        "summary": S, "reproduction_at_paper_mesh": rep, "per_config": rows,
        "meshes_cells_per_assembly_side": list(MESHES), "paper_mesh": CELLS,
        "xn_excess_per_cm": {"mean": xn, "standard_error": xn_se},
        "solver": {"module": "common/diffusion2g.py", "bc": "reflective", "default_tol": DEFAULT_TOL,
                   "tight_tol": TIGHT_TOL, "max_outer": MAX_OUTER},
        "definitions": {
            "terms_pcm": {t: f"k[{a}] - k[{b}]" for t, (a, b) in TERMS.items()},
            "pipelines": {"ref": "original lattice references, as stored", "ref_x": "original references, (n,xn)",
                          "hs_x": "high-statistics references, (n,xn) (kx_ref of Eq. 1)",
                          "ml": "surrogate constants, as stored", "ml_x": "surrogate constants, (n,xn)",
                          "mesh": "core-MC tallied constants, as stored", "mesh_x": "core-MC tallied, (n,xn)",
                          "mc": "direct Monte Carlo k_eff of the core"},
            "richardson": "k_R = k(40) + (k(40) - k(20)) / 3 (h^2); spatial_R = k_R[mesh_x] - k_mc; "
                          "_10_20 variants use meshes 10 and 20",
            "mesh_error_vs_richardson_pcm": "k(n) - k_R for the pipeline of the term (spatial: mesh_x, "
                                            "classical_hs: hs_x)",
            "change_vs_10": "per-config term(n) - term(10), statistics over configurations",
            "power": "max over assemblies of |P - P0| / P0 in %, assembly power normalised to mean 1",
            "convergence_ratio": "(k(h) - k(h/2)) / (k(h/2) - k(h/4)) with tol 1e-12 solves; 4 for h^2 "
                                 "(2-5-10: (1/4 - 1/25) / (1/25 - 1/100) = 7)",
            f"richardson_check_{CHECK_MESH}": f"configurations of the convergence table only: one more tol 1e-12 "
                                              f"solve on {CHECK_MESH} cells; Richardson(40, {CHECK_MESH}) minus "
                                              "Richardson(20, 40) bounds the extrapolation error",
        },
        "software": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                     "diffusion2g_sha256": hashlib.sha256(Path(d2.__file__).read_bytes()).hexdigest()},
        "protocol": f"{len(rows)} reflective colorsets of the core campaign; 2-group cell-centred FD diffusion "
                    f"(common/diffusion2g.py) with n_cell = {', '.join(map(str, MESHES))} cells per assembly side, "
                    "everything else as in analyze_core_campaign.py / analyze_campaign_highstat.py; the "
                    f"n_cell = {CELLS} values reproduce the stored JSONs (see reproduction_at_paper_mesh).",
        "elapsed_s": elapsed,
    }
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print_report(S, rep, sel_rows, xn, elapsed)
    print(f"\nwrote {OUT_PATH.relative_to(MODEL_DIR.parent)}")


if __name__ == "__main__":
    main()
