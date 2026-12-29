"""Reanalysis of stored data for the major comments of 27 December 2026 on the LWR paper. No transport run.

  training    comment 3: ML-added term for random training sets of 375 lattices, before and after subtracting the reference
              noise, with the variation from the sample of 35 colorsets included
  xn          comment 4: every error term of the colorsets with the tallied (n,xn) gain (02_assembly/tally_xn_gain.py) instead of the
              constant inferred from k_inf. In-core constants use the gain tallied in the core, reference constants the one tallied in the
              reference lattice, ML constants the linear fit to the training lattices
  kinf        comment 7: ML-added term predicted from the k_inf errors of the assembly types alone; the same for the reflected cores
  breakeven   comment 8: break-even at several definitions of equal cost, and an example in which the assembly types change
  intervals   comment 9: core intervals with the label noise removed
  routes      comment 9: paired intervals per extrapolation family, both training sets

    python 03_core_closure/review_reanalysis.py PART [--tallied]    # -> models/review_PART[_tallied].json; the parts are independent

Without --tallied the parts other than xn use the constant of the published analysis. With it, reference constants take the gain tallied in the
reference lattice, surrogate constants the linear fit, and the counting noise of the tallied reference gain is added to the reference noise.
(breakeven reads review_training.json of the same variant.)
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from analyze_campaign_highstat import HS_ACTIVE, HS_DIR, load_hs, stats  # noqa: E402
from analyze_core_campaign import CELLS, LATTICE_N, REF_ACTIVE, load_results, pcm, type_state, with_xn, xn_excess_from_training  # noqa: E402
from label_noise import TRAIN_ACTIVE, lattice_sets, noise_vectors, sensitivities  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs  # noqa: E402
from surrogate_uq import INPUTS, AssemblyUQ, load_split  # noqa: E402
from surrogate_variants import fit_variant, kinf_formula  # noqa: E402
from train_assembly_surrogate import build_models  # noqa: E402

SEED = 20261229
TALLIED = False
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
q95 = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]  # noqa: E731
root = lambda v: float(np.sqrt(max(v, 0.0)))  # noqa: E731


def keys(d):
    return {k: d[k] for k in d2.KEYS}


def gain_of_states(states):
    """(n,xn) gain that goes with predicted constants, one value per state."""
    if not TALLIED:
        return np.full(len(states), xn_excess_from_training()[0])
    from tally_xn_gain import GainFit
    return GainFit()(states)


def reference_gain(section, name, K):
    """Gain of the K reference lattices of one core."""
    if not TALLIED:
        return np.full(K, xn_excess_from_training()[0])
    from tally_xn_gain import table
    return np.array([table()[section][f"{name}/t{t}"][0] for t in range(K)])


def gain_noise(active):
    """Relative counting noise of a tallied gain at the given active histories (0 for the constant, which is common to all cores)."""
    return _fit_scatter() * np.sqrt(TRAIN_ACTIVE / active) if TALLIED else 0.0


@lru_cache(maxsize=None)
def _fit_scatter():
    from tally_xn_gain import GainFit
    f = GainFit()
    return f.resid_sd / f.mean


def gain_noise_k(c, gc):
    """Variance (pcm^2) that the counting noise of the reference gains adds to k of one colorset."""
    if not TALLIED:
        return 0.0
    k0, v, d = solve(c, gc, per_node(c, c.x_ref))[0], 0.0, 0.01
    for t in range(c.K):
        x = c.x_ref.copy()
        x[t] *= 1 + d
        v += (pcm(solve(c, gc, per_node(c, x))[0], k0) / d * gain_noise(REF_ACTIVE)) ** 2
    return v


def campaign():
    """Per colorset: configuration, layout, pitch, states and the constants of every type from each source."""
    uq, out = AssemblyUQ(), []
    for r in load_results():
        c, K = r["cfg"], r["cfg"]["n_types"]
        s = [type_state(c, t) for t in range(K)]
        p = uq.predict(s)
        out.append(SimpleNamespace(x_ref=reference_gain("campaign", f"cfg_{c['id']:03d}", K), x_ml=gain_of_states(s), id=c["id"], n=c["core_n"], K=K, layout=np.array(c["layout"]), pitch=LATTICE_N * c["global"]["pin_pitch_cm"], states=s,
                                   k_mc=r["core"]["k_eff"], k_mc_std=r["core"]["k_eff_std"] * 1e5,
                                   mesh={k: np.array(r["core"]["mesh_group_constants"][k]) for k in d2.KEYS},
                                   ref={t: keys(r["ref_types"][str(t)]) for t in range(K)}, hs={t: keys(v) for t, v in load_hs(HS_DIR, r, False).items()},
                                   ml={t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(K)}))
    return out, uq


def solve(c, gc, x):
    """gc by type, x a number or an array per node."""
    return d2.solve(with_xn(d2.gc_from_types(c.layout, gc), x), CELLS, c.pitch)[:2]


def per_node(c, x_by_type):
    return np.asarray(x_by_type, float)[c.layout]


def sens(cs):
    """Sensitivity of k (pcm per relative change) of every type of every colorset at the HS constants, and the HS constants."""
    S, ref, owner, states = [], [], [], []
    for i, c in enumerate(cs):
        s = sensitivities(lambda g, c=c: float(solve(c, g, per_node(c, c.x_ref))[0]), c.hs, d2.KEYS)
        for t in range(c.K):
            S.append(s[t][:, 0] * 1e5); ref.append([c.hs[t][k] for k in d2.KEYS]); owner.append(i); states.append(c.states[t])
    return np.array(S), np.array(ref), np.array(owner), np.array([[s[k] for k in INPUTS] for s in states], float)


# ------------------------------------------------------------------ comment 3
def training(n_draws=1000, n_boot=20):
    cs, _ = campaign()
    S, ref, owner, Xq = sens(cs)
    own = np.eye(len(cs))[owner]
    # gain of the surrogate constants (one fit for all training sets) against that of the references
    offset = np.array([pcm(solve(c, c.hs, per_node(c, c.x_ml))[0], solve(c, c.hs, per_node(c, c.x_ref))[0]) for c in cs])
    hs = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    noise2 = np.array([hs[c.id]["ref_noise_hs_pcm"] for c in cs]) ** 2 + np.array([gain_noise_k(c, c.hs) for c in cs])
    pool = pd.concat(lattice_sets(), ignore_index=True)
    X, Y, ridge = pool[INPUTS].values.astype(float), pool[d2.KEYS].values.astype(float), build_models()["quad_ridge"]
    rng = np.random.default_rng(SEED)
    E2 = []
    for _ in range(n_draws):
        j = rng.permutation(len(pool))[:375]
        E2.append((offset + own.T @ ((ridge.fit(X[j], Y[j]).predict(Xq) / ref - 1) * S).sum(1)) ** 2)
    E2 = np.array(E2)                                                              # (training sets, colorsets)
    ms, i = E2.mean(1), rng.integers(len(cs), size=(n_draws, n_boot, len(cs)))
    both = np.take_along_axis(E2[:, None, :].repeat(n_boot, 1), i, 2).mean(2)       # colorsets resampled as well
    nb = noise2[i].mean(2)
    f = lambda m, n: np.sqrt(np.maximum(m - n, 0))  # noqa: E731
    own_, obs = f(ms, noise2.mean()), np.sqrt(ms)
    return {"n_training_sets": n_draws, "n_training_cases": 375, "n_pool": len(pool), "reference_noise_rms_pcm": root(noise2.mean()),
            "observed_rms_pcm": {"mean": float(obs.mean()), "median": float(np.median(obs)), "range95": q95(obs)},
            "after_noise_subtraction_pcm": {"mean": float(own_.mean()), "median": float(np.median(own_)), "range95": q95(own_),
                                            "rms_over_sets": root(ms.mean() - noise2.mean())},
            "after_noise_subtraction_colorsets_resampled_too_pcm": {"range95": q95(f(both, nb))},
            "observed_colorsets_resampled_too_pcm": {"range95": q95(np.sqrt(both))},
            "note": "quadratic ridge for every constant; sets drawn from the same 1000 lattices, so they overlap and the range is, if anything, too narrow"}


# ------------------------------------------------------------------ comment 4
def xn():
    from tally_xn_gain import GainFit, table
    cs, _ = campaign()
    T, fit, (xc, _) = table()["campaign"], GainFit(), xn_excess_from_training()
    rows = []
    for c in cs:
        x_core = np.array(T[f"cfg_{c.id:03d}/core"]).reshape(c.n, c.n)
        x_ref = per_node(c, [T[f"cfg_{c.id:03d}/t{t}"][0] for t in range(c.K)])
        x_ml = per_node(c, fit(c.states))
        r = {"id": c.id, "core_n": c.n, "x1_core_over_fit": float(x_core.mean() / x_ml.mean()), "x1_ref_over_fit": float(x_ref.mean() / x_ml.mean())}
        for lab, xm, xr, xs in (("constant", xc, xc, xc), ("tallied", x_core, x_ref, x_ml)):
            k0 = d2.solve(c.mesh, CELLS, c.pitch)[0]
            km = d2.solve(with_xn(c.mesh, xm), CELLS, c.pitch)[0]
            kr, kh, kl = solve(c, c.ref, xr)[0], solve(c, c.hs, xr)[0], solve(c, c.ml, xs)[0]
            r[lab] = {"balance": pcm(k0, km), "spatial": pcm(km, c.k_mc), "environment": pcm(kr, km), "environment_hs": pcm(kh, km), "ml_added": pcm(kl, kr),
                      "ml_added_hs": pcm(kl, kh), "classical": pcm(kr, c.k_mc), "classical_hs": pcm(kh, c.k_mc), "ml_pipeline": pcm(kl, c.k_mc)}
        rows.append(r)
    out = {"summary": {lab: {t: stats([r[lab][t] for r in rows]) for t in rows[0][lab]} for lab in ("constant", "tallied")}}
    for lab in ("constant", "tallied"):
        for t in rows[0][lab]:
            v = np.array([r[lab][t] for r in rows])
            out["summary"][lab][t]["se_mean"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    for k in ("x1_core_over_fit", "x1_ref_over_fit"):
        v = np.array([r[k] for r in rows])
        out[k] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "sd": float(v.std(ddof=1))}
    stored = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["per_config"]}
    out["max_difference_from_stored_constant_pcm"] = max(abs(r["constant"][a] - stored[r["id"]][b]) for r in rows for a, b in (
        ("balance", "err_xn_balance_pcm"), ("spatial", "err_spatial_diffusion_pcm"), ("environment", "err_environment_xn_pcm"), ("ml_added", "err_ml_added_xn_pcm")))
    return {**out, "per_config": rows}


# ------------------------------------------------------------------ comment 7
def agreement(pred, obs):
    pred, obs = np.array(pred), np.array(obs)
    return {"observed_rms_pcm": rms(obs), "predicted_rms_pcm": rms(pred), "correlation": float(np.corrcoef(pred, obs)[0, 1]),
            "residual_rms_pcm": rms(obs - pred), "residual_max_abs_pcm": float(np.abs(obs - pred).max())}


def kinf():
    from analyze_reflected_cores import IN_DIR, assemble, fuel_mask, xn_fuel
    from analyze_reflected_cores import solve as solve_vac
    cs, uq = campaign()
    kf = lambda gc, x: np.array([kinf_formula(gc[t], x[t]) for t in range(len(gc))])  # noqa: E731
    rows, one = [], []
    for c in cs:
        (kh, P), (kl, Q) = solve(c, c.hs, per_node(c, c.x_ref)), solve(c, c.ml, per_node(c, c.x_ml))
        kih, kil = kf(c.hs, c.x_ref), kf(c.ml, c.x_ml)
        dk = (kil - kih) * 1e5
        rows.append({"id": c.id, "core_n": c.n, "ml_added_hs": pcm(kl, kh), "count_weighted": float(dk[c.layout].mean()), "power_weighted": float((P * dk[c.layout]).sum() / P.sum()),
                     "k_core_minus_count_mean_kinf": float((kh - kih[c.layout].mean()) * 1e5), "power_ml_added_max_pct": float(np.abs(Q / P - 1).max() * 100),
                     "power_spread_pct": float((P.max() / P.min() - 1) * 100)})
        one += dk.tolist()
    D = pd.DataFrame(rows)
    out = {"colorsets": {"n": len(D), "type_kinf_error_rms_pcm": rms(one), "count_weighted": agreement(D.count_weighted, D.ml_added_hs),
                         "power_weighted": agreement(D.power_weighted, D.ml_added_hs), "power_ml_added_max_pct": float(D.power_ml_added_max_pct.max()),
                         "power_spread_pct_mean": float(D.power_spread_pct.mean()), "k_core_minus_count_mean_kinf_pcm": stats(D.k_core_minus_count_mean_kinf)}}
    # reflected cores: the same prediction, against the single-run references, plus the part of the ML-added term carried by D
    ref = []
    for f in sorted(IN_DIR.glob("rcfg_*.json")):
        r = json.loads(f.read_text())
        c, K = r["cfg"], r["cfg"]["n_types"]
        pitch, fm, rings, L = LATTICE_N * c["global"]["pin_pitch_cm"], fuel_mask(c), r["reflector"]["ring_constants"], np.array(c["layout"])
        a = {t: keys(r["ref_types"][str(t)]) for t in range(K)}
        states = [type_state(c, t) for t in range(K)]
        p, xa, xb = uq.predict(states), reference_gain("reflected", f.stem, K), gain_of_states(states)
        b = {t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(K)}

        def run(g, x):
            m = np.zeros(fm.shape)
            m[fm] = x[L].ravel()                                                   # noqa: B023  gain of the water nodes: zero
            return solve_vac(xn_fuel(assemble(c, g, rings), m, fm), pitch)[:2]     # noqa: B023
        (ka, P), (kb, _) = run(a, xa), run(b, xb)
        kd = run({t: {**a[t], "D1": b[t]["D1"], "D2": b[t]["D2"]} for t in range(K)}, xa)[0]
        dk, w = (kf(b, xb) - kf(a, xa)) * 1e5, P[fm].reshape(L.shape)
        ref.append({"id": c["id"], "ml_added": pcm(kb, ka), "power_weighted": float((w * dk[L]).sum() / w.sum()), "from_diffusion_coefficients": pcm(kd, ka)})
    R = pd.DataFrame(ref)
    out["reflected"] = {"n": len(R), "power_weighted": agreement(R.power_weighted, R.ml_added), "from_diffusion_coefficients_rms_pcm": rms(R.from_diffusion_coefficients),
                        "power_weighted_times_k_ratio": None}
    ratio = (R.ml_added * R.power_weighted).sum() / (R.power_weighted ** 2).sum()
    out["reflected"]["power_weighted_times_k_ratio"] = {"slope": float(ratio), "residual_rms_pcm": rms(R.ml_added - ratio * R.power_weighted)}
    return {**out, "per_config": rows, "per_reflected": ref}


# ------------------------------------------------------------------ comment 8
def breakeven():
    T = json.loads((MODEL_DIR / "pipeline_timing.json").read_text())["seconds"]
    tr, ref, core, ml = T["lattice_train_stats"], T["lattice_reference_stats"], T["core_direct_mc"], T["ml_pipeline_total"]
    sur = json.loads((MODEL_DIR / f"review_training{'_tallied' if TALLIED else ''}.json").read_text())["after_noise_subtraction_pcm"]["rms_over_sets"]
    hs = json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["summary"]
    s_ref = hs["ref_noise_orig_pcm_rms"]                                           # k noise of the cores with reference-statistics lattices
    if TALLIED:
        s_ref = float(np.sqrt(s_ref ** 2 + np.mean([gain_noise_k(c, c.hs) for c in campaign()[0]])))
    n_eq = REF_ACTIVE * (s_ref / sur) ** 2                                         # histories at which this noise equals the surrogate's own term
    per_active = (ref - tr) / (50000 * 60 - 16000 * 40)                            # s per history from the two timed runs
    fixed = tr - per_active * 16000 * 40
    t_eq = fixed + per_active * n_eq * 60 / 45                                     # same share of inactive batches as the reference runs
    routes = {"training_statistics": tr, "equal_accuracy": t_eq, "reference_statistics": ref}
    data500, data375 = 500 * tr, 375 * tr
    grids = {(np.array(b).reshape(3, 3)).tobytes(): np.array(b).reshape(3, 3) for b in np.ndindex(*(2,) * 9)}
    distinct = {min(np.rot90(m, r).astype(np.int8).tobytes() for m in (a, a.T) for r in range(4)) for a in grids.values()}
    out = {"seconds_per_lattice": routes, "histories_for_equal_accuracy": float(n_eq), "k_noise_of_cores_pcm": {
               "training_statistics": float(s_ref * np.sqrt(REF_ACTIVE / TRAIN_ACTIVE)), "reference_statistics": s_ref, "surrogate_own_term": sur},
           "break_even_new_lattice_states": {f"{lab}_{n}": float(d / t) for lab, t in routes.items() for n, d in (("500_runs", data500), ("375_runs", data375))},
           "break_even_cores_with_two_new_types": {f"{lab}_{n}": float(d / (2 * t)) for lab, t in routes.items() for n, d in (("500_runs", data500), ("375_runs", data375))},
           "break_even_vs_direct_core_mc": float(data500 / (core - ml)),
           "old_example": {"loadings_two_types_3x3": len(grids), "distinct_under_symmetry": len(distinct), "lattice_runs_needed": 2,
                           "lattice_seconds": 2 * ref, "surrogate_data_seconds": data500},
           "new_example_1000_cores_two_new_types_each_hours": {"surrogate": float((data500 + 1000 * ml) / 3600), **{lab: float(2000 * t / 3600) for lab, t in routes.items()},
                                                                "direct_core_mc": float(1000 * core / 3600)},
           "table_81_nodes_hours_at_training_statistics": float(81 * tr / 3600),
           "no_advantage": ["fewer distinct lattice states than the break-even number, for example any reshuffling of a fixed set of assembly types",
                            "up to about four varying inputs: an 81-node table is as accurate and needs fewer lattice runs",
                            "a new assembly design or states outside the training range: the training runs must be repeated",
                            "a fast deterministic lattice code: the times above are for Monte Carlo lattices"],
           "note": "single-core seconds of models/pipeline_timing.json (idle Apple M2). Equal accuracy: the Monte Carlo noise of k from the lattice route equals the "
                   "mean-square own term of random training sets (review_training.json)."}
    return out


# ------------------------------------------------------------------ comment 9
def intervals(n_boot=2000):
    cs, uq = campaign()
    S, ref, owner, _ = sens(cs)
    j = [uq.targets.index(k) for k in d2.KEYS]
    R, E = uq.uq["rel_resid"][:, j], noise_vectors(d2.KEYS)
    z = st.norm.ppf(0.95)
    err = np.array([pcm(solve(c, c.ml, per_node(c, c.x_ml))[0], solve(c, c.hs, per_node(c, c.x_ref))[0]) for c in cs])
    err1 = np.array([pcm(solve(c, c.ml, per_node(c, c.x_ml))[0], solve(c, c.ref, per_node(c, c.x_ref))[0]) for c in cs])
    own = np.eye(len(cs))[owner]
    var = lambda A: own.T @ np.mean((S @ A.T) ** 2, axis=1)                         # noqa: E731  variance of k per colorset, types independent
    v_res, v_noise = var(R), var(E)
    xvar = np.array([gain_noise_k(c, c.hs) for c in cs])
    hsn, refn = v_noise * TRAIN_ACTIVE / HS_ACTIVE + xvar, v_noise * TRAIN_ACTIVE / REF_ACTIVE + xvar
    own_var = v_res - v_noise
    rng, b = np.random.default_rng(SEED), []
    PR, PE = (S @ R.T) ** 2, (S @ E.T) ** 2
    for _ in range(n_boot):
        a, e = rng.integers(len(R), size=len(R)), rng.integers(len(E), size=len(E))
        b.append(float(np.mean(own.T @ (PR[:, a].mean(1) - PE[:, e].mean(1)))))
    cover = lambda v, d: float(np.mean(np.abs(d) <= z * np.sqrt(np.maximum(v, 0))))  # noqa: E731
    stored = json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["summary"]["uq_k_halfwidth_pcm"]["mean"]
    hw = lambda v: float(np.mean(z * np.sqrt(np.maximum(v, 0))))  # noqa: E731
    k = lambda v, d: int(np.sum(np.abs(d) <= z * np.sqrt(np.maximum(v, 0))))  # noqa: E731
    lo = lambda x, n: [float(st.beta.ppf(0.025, x, n - x + 1)) if x else 0.0, float(st.beta.ppf(0.975, x + 1, n - x)) if x < n else 1.0]  # noqa: E731
    out = {"mean_half_width_90_pcm": {"published_sampled": stored, "first_order_with_label_noise": hw(v_res), "label_noise_alone": hw(v_noise), "label_noise_removed": hw(own_var),
                                      "label_noise_removed_plus_hs_reference_noise": hw(own_var + hsn)},
           "own_sd_pcm": {"from_residuals": root(own_var.mean()), "ci95": [root(v) for v in np.quantile(b, [0.025, 0.975])], "fraction_boot_le0": float(np.mean(np.array(b) <= 0)),
                          "observed_ml_added_hs_after_noise": root(np.mean(err ** 2) - hsn.mean())},
           "colorsets_with_non_positive_variance": int(np.sum(own_var <= 0)), "coverage": {}}
    for lab, v, d in (("published_width_vs_hs", v_res, err), ("noise_removed_vs_hs", own_var + hsn, err), ("noise_removed_vs_single_run", own_var + refn, err1)):
        n = k(v, d)
        out["coverage"][lab] = {"covered": n, "of": len(d), "fraction": cover(v, d), "ci95": lo(n, len(d))}
    return out


def routes(n_boot=20000):
    from compare_kinf_routes import DIRECT, predict_all
    from surrogate_uq import UQ_TARGETS
    ood, out = pd.read_csv(PROCESSED_DATA_DIR / "assembly_ood.csv"), {}
    sel = json.loads((MODEL_DIR / "replication.json").read_text())["surrogate"]["second_selected_models"]
    errs = {}
    for lab, csv in (("first", "assembly_groupconst_500.csv"), ("second", "assembly_groupconst_500_set2.csv")):
        tr, _ = load_split(PROCESSED_DATA_DIR / csv)
        X, y, nv = tr[INPUTS].values.astype(float), tr["k_inf"].values.astype(float), tr["k_inf_std"].values ** 2
        direct = {v: fit_variant(v, X, y, nv) for v in DIRECT}
        if lab == "first":
            comp, x = AssemblyUQ(), xn_excess_from_training()[0]
        else:
            m = {t: build_models()[sel[t]].fit(X, tr[t].values.astype(float)) for t in UQ_TARGETS}
            comp, x = SimpleNamespace(predict=lambda s, m=m: {t: f.predict(np.array([[r[k] for k in INPUTS] for r in s], float)) for t, f in m.items()}), None
            r2 = tr["Sa2"] + tr["Ss2to1"]
            x = float((tr["Sa1"] + tr["Ss1to2"] - ((tr["nuSf1"] * r2 + tr["nuSf2"] * tr["Ss1to2"]) / tr["k_inf"] + tr["Ss1to2"] * tr["Ss2to1"]) / r2).mean())
        errs[lab] = {f: predict_all(direct, comp, gain_of_states(g[INPUTS].to_dict("records")) if TALLIED else x, g) for f, g in ood.groupby("family")}
    rng = np.random.default_rng(SEED)
    fams = [f for f in errs["first"] if f != "design_9x9"]
    idx = {f: rng.integers(len(errs["first"][f]["composite"]), size=(n_boot, len(errs["first"][f]["composite"]))) for f in errs["first"]}
    errs["mean_of_both_sets"] = None
    diff = lambda lab, f, v: np.abs(errs[lab][f][v]) - np.abs(errs[lab][f]["composite"])  # noqa: E731
    for lab in ("first", "second", "mean_of_both_sets"):
        out[lab] = {}
        for v in DIRECT:
            r, bs = {}, []
            for f in [*fams, "design_9x9"]:
                d = diff(lab, f, v) if lab != "mean_of_both_sets" else (diff("first", f, v) + diff("second", f, v)) / 2
                b, n = d[idx[f]].mean(1), len(d)
                h = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                r[f] = {"direct_minus_composite_mae_pcm": float(d.mean()), "bootstrap_ci95": q95(b), "t_ci95": [float(d.mean() - h), float(d.mean() + h)], "n": n}
                if f != "design_9x9":
                    bs.append(b)
            b = np.mean(bs, axis=0)
            r["five_family_mean"] = {"direct_minus_composite_mae_pcm": float(np.mean([r[f]["direct_minus_composite_mae_pcm"] for f in fams])), "bootstrap_ci95": q95(b)}
            sign = lambda e, s: s * e["bootstrap_ci95"][0 if s > 0 else 1] > 0 and s * e["t_ci95"][0 if s > 0 else 1] > 0  # noqa: E731
            r["families_composite_better"] = [f for f in fams if sign(r[f], 1)]
            r["families_direct_better"] = [f for f in fams if sign(r[f], -1)]
            out[lab][v] = r
    out["note"] = "positive: the route through the constants is better. A family counts only if both intervals exclude zero. The intervals carry the choice of the ten test " \
                  "states, not that of the training set; the two sets share the test labels."
    return out


PARTS = {f.__name__: f for f in (training, xn, kinf, breakeven, intervals, routes)}


def main() -> None:
    global TALLIED
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in PARTS or sys.argv[2:] not in ([], ["--tallied"]) or (sys.argv[1] == "xn" and sys.argv[2:]):
        raise SystemExit(f"usage: review_reanalysis.py {{{'|'.join(PARTS)}}} [--tallied]   (xn always compares both)")
    TALLIED = bool(sys.argv[2:])
    ensure_project_dirs()
    out = PARTS[sys.argv[1]]()
    (MODEL_DIR / f"review_{sys.argv[1]}{'_tallied' if TALLIED else ''}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("per_")}, indent=1))


if __name__ == "__main__":
    main()
