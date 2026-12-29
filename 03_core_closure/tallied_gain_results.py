"""The remaining results of the LWR paper with the tallied (n,xn) gain (major comment 4). Stored data only, no transport run.

  validation   extrapolation families and branch table (k_inf from constants). Every table interpolates or fits the gain tallied in its own nodes
               as it does the other constants; the surrogate uses the linear fit to the 375 training lattices
  reflected    all terms of the reflected cores, the fast-D factor and the propagated intervals. In-core constants use the gain tallied in the
               core, in fuel and water nodes; lattice and supercell constants the one tallied there
  pairs        differences between cores and fuel worth (Sec. 5.3)
  own          own term of the surrogate with its interval, ENDF/B-VIII.0
  viii1        campaign terms and own term with ENDF/B-VIII.1. Core and reference gains are tallied; no tallies were kept for the training lattices of
               this library, so the surrogate uses the ENDF/B-VIII.0 fit times the mean ratio of the 93 reference lattices of the two libraries
  secondary    mesh convergence, k_inf routes on the 40 high-statistics lattices (paired), correlations between the libraries and between the two surrogates,
               and the error common to all training sets; run after own and viii1
  replication  the twelve repeated colorsets and the second training set. No tallies were kept for them, so all constants use the fit of the first set

Every part first repeats the published numbers with the constant and stops if they differ.
    python 03_core_closure/tallied_gain_results.py PART      # -> models/tallied_PART.json; the parts are independent
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import project_config  # noqa: E402

ROOT_MODELS, ROOT_DATA = project_config.MODEL_DIR, project_config.PROCESSED_DATA_DIR
VIII1 = Path(os.environ.get("REVIEW_VIII1_ROOT") or Path(__file__).resolve().parents[1] / "output" / "viii1")   # reproduce_lwr.py sets it
if __name__ == "__main__" and sys.argv[1:] == ["viii1"]:                          # before the analysis modules read the folders
    project_config.MODEL_DIR, project_config.PROCESSED_DATA_DIR = VIII1 / "models", VIII1 / "data" / "processed"

import diffusion2g as d2  # noqa: E402
import review_reanalysis as rr  # noqa: E402
from analyze_campaign_highstat import HS_ACTIVE, HS_DIR, load_hs, stats  # noqa: E402
from analyze_core_campaign import CELLS, LATTICE_N, REF_ACTIVE, load_results, pcm, type_state, with_xn, xn_excess_from_training  # noqa: E402
from label_noise import TRAIN_ACTIVE, alternative_covariances, lattice_sets, noise_vectors, sensitivities  # noqa: E402
from surrogate_uq import INPUTS, AssemblyUQ, load_split  # noqa: E402
from surrogate_variants import kinf_formula  # noqa: E402
from tally_xn_gain import table  # noqa: E402

N_BOOT, SEED, JOBS = 4000, 20261229, int(os.environ.get("REVIEW_JOBS", 4))
TERMS = ("balance", "spatial", "environment", "environment_hs", "ml_added", "ml_added_hs", "classical", "classical_hs", "ml_pipeline")


def J(path):
    return json.loads(Path(path).read_text())


def same(got, want, tol, what):
    d = float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float))))
    if not d <= tol:
        raise SystemExit(f"{what}: the constant does not reproduce the published value (difference {d:.3g})")
    return d


def fit_viii0():
    """Linear fit of the gain to the ENDF/B-VIII.0 training lattices, whatever data folder is active."""
    import surrogate_uq
    import tally_xn_gain as tg
    keep = tg.TABLE, tg.load_split
    tg.TABLE = ROOT_DATA / "xn_gain_tallied.json"
    tg.load_split = lambda: surrogate_uq.load_split(ROOT_DATA / "assembly_groupconst_500.csv")
    try:
        return tg.GainFit()
    finally:
        tg.load_split = keep[1]                                                   # TABLE stays: there is only one


# ------------------------------------------------------------------ colorsets: terms and own term
def terms(c, xm, xr, xl):
    k0, km = d2.solve(c.mesh, CELLS, c.pitch)[0], d2.solve(with_xn(c.mesh, xm), CELLS, c.pitch)[0]
    kr, kh = (rr.solve(c, g, rr.per_node(c, xr))[0] for g in (c.ref, c.hs))
    kl, P = rr.solve(c, c.ml, rr.per_node(c, xl))
    Ph = rr.solve(c, c.hs, rr.per_node(c, xr))[1]
    return dict(zip(TERMS, (pcm(k0, km), pcm(km, c.k_mc), pcm(kr, km), pcm(kh, km), pcm(kl, kr), pcm(kl, kh), pcm(kr, c.k_mc), pcm(kh, c.k_mc), pcm(kl, c.k_mc))),
                power_share_hs=float(np.abs(P / Ph - 1).max() * 100), single_minus_hs=pcm(kr, kh),
                balance_reference=pcm(rr.solve(c, c.hs, 0.0)[0], kh), balance_surrogate=pcm(rr.solve(c, c.ml, 0.0)[0], kl),
                type_kinf_errors=[(float(kinf_formula(c.ml[t], xl[t])) - float(kinf_formula(c.hs[t], xr[t]))) * 1e5 for t in range(c.K)])


def reference_variance(job):
    """k variance (pcm^2) of one colorset from every noise vector of the reference constants and from the counting noise of the reference gains."""
    c, vec, x_sd = job
    s = sensitivities(lambda g: float(rr.solve(c, g, rr.per_node(c, c.x_ref))[0]), c.hs, d2.KEYS)
    k0 = rr.solve(c, c.hs, rr.per_node(c, c.x_ref))[0]
    x = sum((pcm(rr.solve(c, c.hs, rr.per_node(c, np.where(np.arange(c.K) == t, 1.01, 1.0) * c.x_ref))[0], k0) / 0.01 * x_sd) ** 2 for t in range(c.K))
    return sum((vec @ s[t][:, 0] * 1e5) ** 2 for t in range(c.K)), x, [s[t][:, 0] * 1e5 for t in range(c.K)]


def own_term(cs, ml, x_sd, single_minus_hs=None):
    """Own term with a joint bootstrap over colorsets and noise vectors (noise_model_sensitivity.py); x_sd: relative noise of the reference gain."""
    vec = noise_vectors(d2.KEYS) * np.sqrt(TRAIN_ACTIVE / HS_ACTIVE)
    ends = np.cumsum([0] + [len(d) for d in lattice_sets()])
    with ProcessPoolExecutor(JOBS) as ex:
        V, X, S = zip(*ex.map(reference_variance, [(c, vec, x_sd) for c in cs]))
    V, X, ml = np.array(V), np.array(X), np.array(ml)
    rng, b = np.random.default_rng(SEED), []
    for _ in range(N_BOOT):
        i = rng.integers(len(ml), size=len(ml))
        vi = np.concatenate([rng.integers(a, z, size=z - a) for a, z in zip(ends[:-1], ends[1:])])
        b.append(np.mean(ml[i] ** 2) - np.mean(V[:, vi].mean(1)[i] + X[i]))
    out = {"observed_rms_pcm": rr.rms(ml), "max_abs_pcm": float(np.abs(ml).max()), "reference_noise_pcm": float(np.sqrt(np.mean(V.mean(1) + X))),
            "of_which_gain_noise_pcm": float(np.sqrt(X.mean())), "own_term_pcm": rr.root(np.mean(ml ** 2) - np.mean(V.mean(1) + X)), "ci95_pcm": [rr.root(v) for v in np.quantile(b, [0.025, 0.975])]}
    if single_minus_hs is not None:                                                # the checks of noise_model_sensitivity.py
        m2, v, x, d2_, R = np.mean(ml ** 2), V.mean(), X.mean(), np.square(single_minus_hs), HS_ACTIVE / REF_ACTIVE
        out["noise_scaled_pcm"] = {f"{q:g}": rr.root(m2 - q ** 2 * v - x) for q in (0.5, 1.5, 2.0)}
        out["other_noise_estimates_pcm"] = {k: rr.root(m2 - x - np.mean([sum(q @ C @ q for q in sc) for sc in S]) * TRAIN_ACTIVE / HS_ACTIVE) for k, C in alternative_covariances(d2.KEYS).items()}
        i = rng.integers(len(ml), size=(N_BOOT, len(ml)))
        e = (ml[i] ** 2).mean(1) - d2_[i].mean(1) / (1 + R) - X[i].mean(1)
        out["empirical_noise"] = {"single_minus_hs_rms_pcm": float(np.sqrt(d2_.mean())), "predicted_rms_pcm": float(np.sqrt((1 + R) * v)), "own_term_pcm": rr.root(m2 - d2_.mean() / (1 + R) - x),
                                  "ci95_pcm": [rr.root(q) for q in np.quantile(e, [0.025, 0.975])]}
    return out


def colorsets(section, scale_ml):
    cs, _ = rr.campaign()                                                          # x_ref, x_ml: the constant of this library
    xc, fit, T = xn_excess_from_training()[0], fit_viii0(), table()[section]
    const = [terms(c, xc, c.x_ref, c.x_ml) for c in cs]
    own_const = own_term(cs, [r["ml_added_hs"] for r in const], 0.0, [r["single_minus_hs"] for r in const])
    hs = J(project_config.MODEL_DIR / "core_campaign_highstat.json")
    st = {p["id"]: p for p in hs["per_config"]}
    same([r["ml_added_hs"] for r in const], [st[c.id]["ml_added_hs_pcm"] for c in cs], 1e-6, "surrogate-added term")
    same([r["classical_hs"] for r in const], [st[c.id]["ref_hs_vs_mc_pcm"] for c in cs], 1e-6, "classical error")
    same(own_const["own_term_pcm"], J(project_config.MODEL_DIR / "noise_model_sensitivity.json")["intrinsic_point_pcm"], 1e-3, "own term")
    for c in cs:
        c.x_ref = np.array([T[f"cfg_{c.id:03d}/t{t}"][0] for t in range(c.K)])
        c.x_fit = fit(c.states)
    ratio = np.concatenate([c.x_ref / c.x_fit for c in cs])
    for c in cs:
        c.x_ml = c.x_fit * (ratio.mean() if scale_ml else 1.0)
    new = [terms(c, np.array(T[f"cfg_{c.id:03d}/core"]).reshape(c.n, c.n), c.x_ref, c.x_ml) for c in cs]
    x_sd = fit.resid_sd / fit.mean * np.sqrt(TRAIN_ACTIVE / REF_ACTIVE)
    out = {"constant_per_cm": xc, "reference_gain_over_viii0_fit": {"mean": float(ratio.mean()), "se": float(ratio.std(ddof=1) / np.sqrt(len(ratio))), "sd": float(ratio.std(ddof=1)), "counting_noise": float(x_sd)},
           "mean_reference_gain_per_cm": float(np.mean(np.concatenate([c.x_ref for c in cs])))}
    for lab, rows in (("constant", const), ("tallied", new)):
        out[lab] = {t: {**stats([r[t] for r in rows]), "se_mean": float(np.std([r[t] for r in rows], ddof=1) / np.sqrt(len(rows)))} for t in TERMS}
        out[lab]["power_share_hs_max_pct"] = max(r["power_share_hs"] for r in rows)
    out["constant"]["own"], out["tallied"]["own"] = own_const, own_term(cs, [r["ml_added_hs"] for r in new], x_sd, [r["single_minus_hs"] for r in new])
    for lab, rows in (("constant", const), ("tallied", new)):
        b = np.array([[r["balance"], r["balance_reference"], r["balance_surrogate"]] for r in rows])
        out[lab]["balance_by_constants"] = {"mean_in_core_reference_surrogate": b.mean(0).tolist(), "max_spread_pcm": float((b.max(1) - b.min(1)).max())}
    sens_pub = J(project_config.MODEL_DIR / "noise_model_sensitivity.json")
    same(own_const["empirical_noise"]["own_term_pcm"], sens_pub["empirical_noise"]["intrinsic_pcm"], 1e-2, "own term, empirical noise")
    out["per_config"] = {"constant": const, "tallied": new}
    for c in cs:                                                                   # the fit in the references as well: no counting noise of single gains
        c.x_ref = c.x_ml
    out["tallied"]["own_with_fitted_gain_in_references"] = own_term(cs, [terms(c, xc, c.x_ref, c.x_ml)["ml_added_hs"] for c in cs], 0.0)
    return out


def own():
    return colorsets("campaign", False)


def viii1():
    return colorsets("campaign_viii1", True)


# ------------------------------------------------------------------ Tables 5 and 6
def validation():
    import analyze_validation_sets as av
    pub, T, fit = J(ROOT_MODELS / "validation_sets_analysis.json"), table(), fit_viii0()
    uq = AssemblyUQ()
    av.XN = xn_excess_from_training()[0]
    keys = ("k_inf_composite_xn_mae_pcm", "k_inf_composite_xn_bias_pcm")
    pick = lambda d: {k: {q.replace("k_inf_composite_xn_", ""): v[q] for q in keys} for k, v in d.items() if isinstance(v, dict) and keys[0] in v}  # noqa: E731
    const = {"extrapolation": pick(av.analyse_ood(uq)), "branch_table": pick(av.analyse_table(uq))}
    for a, b in (("extrapolation", "ood"), ("branch_table", "branch_table")):
        want = pick(pub[b])
        same([v[q] for v in const[a].values() for q in v], [want[k][q] for k, v in const[a].items() for q in v], 1e-6, a)
    # the gain becomes one more constant of every state
    predict = lambda s: {**uq.predict(s), "x1": fit(s)}  # noqa: E731
    new_uq = SimpleNamespace(predict=predict, interval=uq.interval)
    load, targets = av.load, av.UQ_TARGETS
    av.load = lambda name: load(name).assign(x1=lambda d: [T[{"assembly_ood": "ood", "assembly_branch_table": "branch_table"}[name]][c][0] for c in d.case_id])
    tallied = {"extrapolation": pick(av.analyse_ood(new_uq))}
    av.UQ_TARGETS = [*targets, "x1"]
    tallied["branch_table"] = pick(av.analyse_table(new_uq))
    # balance of the Monte Carlo constants themselves, with the gain of each lattice, and the fit outside its range
    from surrogate_variants import kinf_formula
    d = av.load("assembly_ood")
    d["e_tallied"] = (kinf_formula({k: d[k].values for k in d2.KEYS}, d.x1.values) - d.k_inf.values) * 1e5
    d["e_constant"] = (kinf_formula({k: d[k].values for k in d2.KEYS}, av.XN) - d.k_inf.values) * 1e5
    d["ratio"] = d.x1 / fit(d)
    fam = {f: {"mc_constants_bias_tallied_pcm": float(g.e_tallied.mean()), "mc_constants_bias_constant_pcm": float(g.e_constant.mean()), "se_pcm": float(g.e_tallied.std(ddof=1) / np.sqrt(len(g))),
               "tallied_over_fit": float(g.ratio.mean()), "tallied_over_fit_se": float(g.ratio.std(ddof=1) / np.sqrt(len(g)))} for f, g in d.groupby("family")}
    five = [f for f in tallied["extrapolation"] if f != "design_9x9"]
    mean5 = {lab: float(np.mean([r["extrapolation"][f]["mae_pcm"] for f in five])) for lab, r in (("constant", const), ("tallied", tallied))}
    return {"constant": const, "tallied": tallied, "five_family_mean_mae_pcm": mean5, "families": fam}


# ------------------------------------------------------------------ reflected cores
def reflected_core(f, n_draws=200):
    import analyze_reflected_cores as ar
    from scipy.optimize import brentq
    from analyze_core_campaign import reference_noise
    from label_noise import propagate
    uq, xc, fit, T = AssemblyUQ(), xn_excess_from_training()[0], fit_viii0(), table()["reflected"]
    pub = {p["id"]: p for p in J(ROOT_MODELS / "reflected_cores_validation.json")["per_config"]}
    mult = {p["id"]: p["fast_D_multiplier"] for p in J(ROOT_MODELS / "reflected_term_checks.json")["per_config"]}
    x_sd, cov, rng = fit.resid_sd / fit.mean * np.sqrt(TRAIN_ACTIVE / REF_ACTIVE), reference_noise(REF_ACTIVE), np.random.default_rng([777, int(f.stem[-3:])])
    r = J(f)
    c, K = r["cfg"], r["cfg"]["n_types"]
    n, R, lay, fm = c["core_n"], c["reflector_nodes"], np.array(c["layout"]), ar.fuel_mask(c)
    lab, pitch, rings, k_mc = ar.node_layout(n, R), LATTICE_N * c["global"]["pin_pitch_cm"], r["reflector"]["ring_constants"], r["core"]["k_eff"]
    states = [type_state(c, t) for t in range(K)]
    ref, p = {t: rr.keys(r["ref_types"][str(t)]) for t in range(K)}, uq.predict(states)
    ml = {t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(K)}
    mesh = {k: np.array(r["core"]["mesh_group_constants"][k]) for k in d2.KEYS}
    G = {"ref": ar.assemble(c, ref, rings), "ml": ar.assemble(c, ml, rings), "mfsc": ar.mesh_fuel_screfl(mesh, c, rings), "mesh": mesh}

    def nodes(by_type, ring):                                                  # gain map of a lattice/supercell set
        m = np.zeros(lab.shape)
        m[fm] = np.asarray(by_type)[lay].ravel()                               # noqa: B023
        for q in range(R):                                                     # noqa: B023
            m[lab == -(q + 1)] = ring[q]                                       # noqa: B023
        return m
    core = np.array(T[f"{f.stem}/core"]).reshape(lab.shape)
    sc, xr, xl = T[f"{f.stem}/supercell"][1:], np.array([T[f"{f.stem}/t{t}"][0] for t in range(K)]), fit(states)
    const = {k: xc * fm for k in G}
    X = {"ref": nodes(xr, sc), "ml": nodes(xl, sc), "mfsc": np.where(fm, core, nodes(xr, sc)), "mesh": core}
    sv = lambda g, x: ar.solve({**g, "Sa1": np.asarray(g["Sa1"], float) - x}, pitch)[:2]  # noqa: B023,E731
    row = {"id": c["id"], "core_n": n, "k_mc_std_pcm": r["core"]["k_eff_std"] * 1e5, "core_gain_over_lattice": float(core[fm].mean() / X["ref"][fm].mean())}
    P_mc = np.array(r["core"]["power_map_mean1"])
    k_stored = ar.solve(mesh, pitch)[0]
    for name, x in (("constant", const), ("tallied", X)):
        s = {k: sv(G[k], x[k]) for k in G}
        k = {q: v[0] for q, v in s.items()}
        row[name] = {"classical": pcm(k["ref"], k_mc), "ml_pipeline": pcm(k["ml"], k_mc), "balance": pcm(k_stored, k["mesh"]), "spatial": pcm(k["mesh"], k_mc),
                     "reflector_model": pcm(k["mfsc"], k["mesh"]), "fuel_environment": pcm(k["ref"], k["mfsc"]), "ml_added": pcm(k["ml"], k["ref"]),
                     "power_share_pct": float(np.abs(s["ml"][1][fm] / s["ref"][1][fm] - 1).max() * 100),
                     "power_error_classical_pct": float(np.abs(s["ref"][1][fm] / P_mc[fm] - 1).max() * 100)}
        row[name]["fast_D_factor"] = brentq(lambda q: sv({**mesh, "D1": mesh["D1"] * q}, x["mesh"])[0] - k_mc, 1.0, 2.0, xtol=1e-5)  # noqa: B023
    w = pub[c["id"]]
    for a, b in (("classical", "dk_ref_xn_vs_mc_pcm"), ("balance", "err_xn_balance_pcm"), ("spatial", "err_spatial_diffusion_pcm"), ("reflector_model", "err_reflector_model_pcm"),
                 ("fuel_environment", "err_fuel_environment_pcm"), ("ml_added", "err_ml_added_xn_pcm")):
        same(row["constant"][a], w[b], 1e-6, f"reflected core {c['id']} {a}")
    same(row["constant"]["fast_D_factor"], mult[c["id"]], 1e-4, "fast-D factor")
    # noise of the references and the propagated 90 % interval, as published but with the gains of this part
    k0 = sv(G["ref"], X["ref"])[0]
    v = (float(propagate(lambda g: float(sv(ar.assemble(c, g, rings), X["ref"])[0]), ref, d2.KEYS, cov)[0]) * 1e5) ** 2  # noqa: B023
    v += sum((pcm(sv(G["ref"], nodes(np.where(np.arange(K) == t, 1.01, 1.0) * xr, sc))[0], k0) / 0.01 * x_sd) ** 2 for t in range(K))
    draw = [uq.sample(s, n_draws, rng) for s in states]
    ks = [sv(ar.assemble(c, {t: {q: float(draw[t][q][d]) for q in d2.KEYS} for t in range(K)}, rings), X["ml"])[0] for d in range(n_draws)]
    lo, hi = np.quantile(ks, [0.05, 0.95])
    row["reference_noise_pcm"], row["half_width_pcm"], row["covered"] = float(np.sqrt(v)), float(pcm(hi, lo) / 2), bool(lo <= k0 <= hi)
    return row


def reflected():
    from analyze_reflected_cores import IN_DIR
    with ProcessPoolExecutor(JOBS) as ex:
        rows = list(ex.map(reflected_core, sorted(IN_DIR.glob("rcfg_*.json"))))
    out = {name: {t: {"mean": float(np.mean([r[name][t] for r in rows])), "mean_abs": float(np.mean(np.abs([r[name][t] for r in rows]))),
                      "min": min(r[name][t] for r in rows), "max": max(r[name][t] for r in rows), "max_abs": float(np.max(np.abs([r[name][t] for r in rows])))} for t in rows[0][name]}
           for name in ("constant", "tallied")}
    q = np.array([r["core_gain_over_lattice"] for r in rows])
    env = {str(n): {name: float(np.mean([r[name]["fuel_environment"] for r in rows if r["core_n"] == n])) for name in ("constant", "tallied")} for n in (3, 4, 5)}
    return {**out, "fuel_environment_by_size_pcm": env, "core_gain_over_lattice": {"mean": float(q.mean()), "min": float(q.min()), "max": float(q.max())}, "reference_noise_rms_pcm": rr.rms([r["reference_noise_pcm"] for r in rows]),
            "half_width_mean_pcm": float(np.mean([r["half_width_pcm"] for r in rows])), "covered": int(sum(r["covered"] for r in rows)), "per_config": rows}


# ------------------------------------------------------------------ Sec. 5.3
def pairs():
    from check_design_comparisons import STEP_LWR, pairs as compare, worth_summary
    cs, uq = rr.campaign()
    xc, fit, T, pub = xn_excess_from_training()[0], fit_viii0(), table()["campaign"], J(ROOT_MODELS / "design_comparisons.json")["lwr"]
    tr, _ = load_split()
    lo, hi, out = tr["enrichment_wt"].min(), tr["enrichment_wt"].max(), {}
    for lab in ("constant", "tallied"):
        gain = (lambda s: np.full(len(s), xc)) if lab == "constant" else fit
        cores, worth, skipped = [], [], 0
        for c in cs:
            xr = np.full(c.K, xc) if lab == "constant" else np.array([T[f"cfg_{c.id:03d}/t{t}"][0] for t in range(c.K)])

            def k_of(de):
                s = [{**q, "enrichment_wt": q["enrichment_wt"] + de} for q in c.states]    # noqa: B023
                p = uq.predict(s)
                return rr.solve(c, {t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(c.K)}, rr.per_node(c, gain(s)))[0]  # noqa: B023
            cores.append({"group": c.n, "k_mc": c.k_mc, "s_mc": c.k_mc_std, "k_ml": k_of(0.0), "k_ref": rr.solve(c, c.hs, rr.per_node(c, xr))[0]})
            e = [q["enrichment_wt"] for q in c.states]
            if min(e) - STEP_LWR < lo or max(e) + STEP_LWR > hi:
                skipped += 1
                continue
            worth.append((k_of(STEP_LWR) - k_of(-STEP_LWR)) * 1e5 / (2 * STEP_LWR))
        out[lab] = {"pairs": compare(cores), "worth_per_wt_u235": worth_summary(worth, skipped)}
    for part in ("pairs", "worth_per_wt_u235"):
        same([out["constant"][part][k] for k in pub[part]], list(pub[part].values()), 1e-3, part)
    return out


# ------------------------------------------------------------------ secondary results
def mesh_terms(job):
    c, x_core, cells = job
    out = {}
    for n in cells:
        s = lambda g, x: d2.solve(with_xn(g, x), n, c.pitch, tol=1e-10)[0]         # noqa: B023,E731
        g = lambda a: d2.gc_from_types(c.layout, a)  # noqa: E731
        km, kh, kl = s(c.mesh, x_core), s(g(c.hs), rr.per_node(c, c.x_ref)), s(g(c.ml), rr.per_node(c, c.x_ml))
        out[n] = {"spatial": pcm(km, c.k_mc), "environment_hs": pcm(kh, km), "ml_added_hs": pcm(kl, kh)}
    return out


def secondary():
    import pandas as pd
    from compare_kinf_routes import predict_all
    from surrogate_variants import fit_variant
    from train_assembly_surrogate import build_models
    out, fit, T, xc = {}, fit_viii0(), table()["campaign"], xn_excess_from_training()[0]
    cs, uq = rr.campaign()
    pub_mesh = J(ROOT_MODELS / "campaign_mesh_convergence.json")
    for lab in ("constant", "tallied"):
        cores = []
        for c in cs:
            if lab == "tallied":
                c.x_ref, c.x_ml = np.array([T[f"cfg_{c.id:03d}/t{t}"][0] for t in range(c.K)]), fit(c.states)
            cores.append(np.full((c.n, c.n), xc) if lab == "constant" else np.array(T[f"cfg_{c.id:03d}/core"]).reshape(c.n, c.n))
        with ProcessPoolExecutor(JOBS) as ex:
            R = list(ex.map(mesh_terms, [(c, x, (10, 20, 40)) for c, x in zip(cs, cores)]))
        g = lambda n, t: np.array([r[n][t] for r in R])  # noqa: B023,E731
        limit = g(40, "spatial") + (g(40, "spatial") - g(20, "spatial")) / 3
        out[f"mesh_{lab}"] = {"spatial_mean_abs_10_cells": float(np.abs(g(10, "spatial")).mean()), "spatial_mean_abs_converged": float(np.abs(limit).mean()),
                              "k_underestimate_mean_pcm": float((limit - g(10, "spatial")).mean()), "k_underestimate_max_pcm": float((limit - g(10, "spatial")).max()),
                              **{f"{t}_max_change_10_to_40_pcm": float(np.abs(g(40, t) - g(10, t)).max()) for t in ("environment_hs", "ml_added_hs")}}
    out["published_mesh_file_keys"] = list(pub_mesh)[:8]
    # paired comparison of the k_inf routes on the high-statistics lattices
    hs = pd.concat([pd.read_csv(f) for f in sorted(ROOT_DATA.glob("assembly_highstat_test*.csv"))], ignore_index=True)
    tr, _ = load_split()
    X, y, nv = tr[INPUTS].values.astype(float), tr["k_inf"].values.astype(float), tr["k_inf_std"].values ** 2
    direct = {v: fit_variant(v, X, y, nv) for v in ("quad", "gp_het", "gp_white")}
    j = np.random.default_rng(20261223).integers(len(hs), size=(10000, len(hs)))
    for lab, x in (("constant", xc), ("tallied", fit(hs))):
        e = predict_all(direct, uq, x, hs)
        out[f"kinf_routes_{lab}"] = {v: (lambda d: {"mae_difference_pcm": float(d.mean()), "ci95": rr.q95(d[j].mean(1)), "cases_constants_better": int((d > 0).sum())})(np.abs(e[v]) - np.abs(e["composite"])) for v in direct}
    w = J(ROOT_MODELS / "kinf_routes_paired.json")["highstat_paired_direct_minus_composite"]
    same([out["kinf_routes_constant"][v]["mae_difference_pcm"] for v in w], [w[v]["mae_difference_pcm"] for v in w], 1e-3, "k_inf routes")
    # libraries
    a, b = (J(ROOT_MODELS / f"tallied_{q}.json")["per_config"] for q in ("own", "viii1"))
    i = np.random.default_rng(SEED).integers(35, size=(N_BOOT, 35))

    def corr(x, y, idx=i):
        x, y = np.array(x), np.array(y)
        return {"r": float(np.corrcoef(x, y)[0, 1]), "ci95": rr.q95([np.corrcoef(x[q], y[q])[0, 1] for q in idx])}
    for lab in ("constant", "tallied"):
        p, q = a[lab], b[lab]
        u, v = (np.concatenate([r["type_kinf_errors"] for r in z]) for z in (p, q))
        d = np.array([r["environment_hs"] for r in p]) - np.array([r["environment_hs"] for r in q])
        out[f"libraries_{lab}"] = {**{t: corr([r[t] for r in p], [r[t] for r in q]) for t in ("ml_added_hs", "classical_hs")},
                                   "type_kinf": corr(u, v, np.random.default_rng(SEED).integers(len(u), size=(N_BOOT, len(u)))), "type_kinf_rms_viii0_pcm": rr.rms(u), "type_kinf_max_viii0_pcm": float(np.abs(u).max()),
                                   "environment_hs_difference": {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}}
    # first and second surrogate, and the part common to disjoint training sets (first order, as analyze_replication.py)
    from label_noise import lattice_sets as sets
    S, ref, owner, Xq = rr.sens(cs)                                                # cs holds the tallied gains here
    own_, pool, ridge = np.eye(len(cs))[owner], pd.concat(sets(), ignore_index=True), build_models()["quad_ridge"]
    off = np.array([pcm(rr.solve(c, c.hs, rr.per_node(c, c.x_ml))[0], rr.solve(c, c.hs, rr.per_node(c, c.x_ref))[0]) for c in cs])
    Xp, Yp, rng, prod = pool[INPUTS].values.astype(float), pool[d2.KEYS].values.astype(float), np.random.default_rng(SEED), []
    term = lambda q: off + own_.T @ ((ridge.fit(Xp[q], Yp[q]).predict(Xq) / ref - 1) * S).sum(1)  # noqa: E731
    for _ in range(1000):
        m = rng.permutation(len(pool))
        prod.append((term(m[:375]) * term(m[375:750])).mean())
    second = J(ROOT_MODELS / "tallied_replication.json")["second_surrogate"]
    out["common_to_all_training_sets_rms_pcm"] = rr.root(float(np.mean(prod)))
    out["first_and_second_surrogate"] = {lab: corr([r["ml_added_hs"] for r in a[k]], second[lab]["per_core_pcm"]) for lab, k in (("constant", "constant"), ("tallied_fit", "tallied"))}
    s2 = J(ROOT_MODELS / "replication.json")["surrogate"]
    same(out["first_and_second_surrogate"]["constant"]["r"], s2["correlation_first_second"], 1e-4, "correlation of the two surrogates")
    return out


# ------------------------------------------------------------------ Appendix D
def replication():
    import pandas as pd
    from analyze_replication import REP, constants
    from surrogate_uq import UQ_TARGETS
    from surrogate_variants import kinf_formula
    from train_assembly_surrogate import build_models
    pub, fit, xc = J(ROOT_MODELS / "replication.json"), fit_viii0(), xn_excess_from_training()[0]
    uq, old = AssemblyUQ(), {r["cfg"]["id"]: r for r in load_results()}

    def core(rec, hs_dir):
        c, K = rec["cfg"], rec["cfg"]["n_types"]
        s = [type_state(c, t) for t in range(K)]
        return SimpleNamespace(K=K, n=c["core_n"], layout=np.array(c["layout"]), pitch=LATTICE_N * c["global"]["pin_pitch_cm"], states=s, k_mc=rec["core"]["k_eff"],
                               mesh={k: np.array(rec["core"]["mesh_group_constants"][k]) for k in d2.KEYS}, ref={t: rr.keys(rec["ref_types"][str(t)]) for t in range(K)},
                               hs={t: rr.keys(v) for t, v in load_hs(hs_dir, rec, False).items()}, ml=constants(uq.predict, c))
    new = [J(f) for f in sorted((REP / "core_campaign").glob("cfg_*.json"))]
    runs = {"first": [core(old[r["cfg"]["id"]], HS_DIR) for r in new], "second": [core(r, REP / "core_campaign_hs") for r in new]}
    out = {"cores": {}}
    for lab in ("constant", "tallied_fit"):
        g = (lambda c: np.full(c.K, xc)) if lab == "constant" else (lambda c: fit(c.states))
        a, b = ([terms(c, rr.per_node(c, g(c)), g(c), g(c)) for c in runs[k]] for k in ("first", "second"))
        out["cores"][lab] = {t: {"first_mean": float(np.mean([r[t] for r in a])), "second_mean": float(np.mean([r[t] for r in b])), "first_rms": rr.rms([r[t] for r in a]), "second_rms": rr.rms([r[t] for r in b]),
                                 "difference_se": float(np.std([y[t] - x[t] for x, y in zip(a, b)], ddof=1) / np.sqrt(len(a)))} for t in TERMS}
    w = pub["cores"]["terms_pcm"]
    for t in ("balance", "spatial", "environment_hs", "ml_added_hs", "classical"):
        same([out["cores"]["constant"][t][k] for k in ("first_mean", "second_mean")], [w[t][k] for k in ("first_mean", "second_mean")], 1e-6, f"repeated cores {t}")
    # the second surrogate over the 35 colorsets
    tr, _ = load_split(ROOT_DATA / "assembly_groupconst_500_set2.csv")
    X, sel = tr[INPUTS].values.astype(float), pub["surrogate"]["second_selected_models"]
    m = {t: build_models()[sel[t]].fit(X, tr[t].values.astype(float)) for t in UQ_TARGETS}
    predict = lambda s: {t: f.predict(np.array([[r[k] for k in INPUTS] for r in s], float)) for t, f in m.items()}  # noqa: E731
    cs, _ = rr.campaign()
    x2, T = pub["surrogate"]["second_xn_excess_per_cm"]["mean"], table()["campaign"]
    lat = pd.concat([pd.read_csv(f) for f in sorted(ROOT_DATA.glob("assembly_highstat_test*.csv"))], ignore_index=True)
    out["second_surrogate"] = {}
    for lab in ("constant", "tallied_fit"):
        ml = []
        for c in cs:
            c.ml = constants(predict, config_of(c))
            c.x_ref, c.x_ml = (np.full(c.K, x2),) * 2 if lab == "constant" else (np.array([T[f"cfg_{c.id:03d}/t{t}"][0] for t in range(c.K)]), fit(c.states))
            ml.append(pcm(rr.solve(c, c.ml, rr.per_node(c, c.x_ml))[0], rr.solve(c, c.hs, rr.per_node(c, c.x_ref))[0]))
        s = lat[INPUTS].to_dict("records")
        e = (kinf_formula(predict(s), x2 if lab == "constant" else fit(s)) - lat.k_inf.values) * 1e5
        out["second_surrogate"][lab] = {"per_core_pcm": ml, **own_term(cs, ml, 0.0 if lab == "constant" else fit.resid_sd / fit.mean * np.sqrt(TRAIN_ACTIVE / REF_ACTIVE)),
                                        "kinf_from_constants_highstat_mae_pcm": float(np.abs(e).mean()), "kinf_from_constants_highstat_bias_pcm": float(e.mean())}
    s2 = pub["surrogate"]
    same(out["second_surrogate"]["constant"]["observed_rms_pcm"], s2["second"]["ml_added_hs_pcm"]["rms"], 1e-3, "second surrogate")
    same(out["second_surrogate"]["constant"]["kinf_from_constants_highstat_mae_pcm"], s2["second_kinf_from_constants_highstat_mae_pcm"], 1e-3, "second surrogate, k_inf")
    out["note"] = "No tallies of the repeated colorsets or the second training set were kept. tallied_fit: the fit to the first training set in all constants, except the references of the 35 colorsets (tallied)."
    return out


def config_of(c):
    """Configuration in the form analyze_replication.constants expects."""
    keep = {**c.states[0]}
    return {"n_types": c.K, "global": {k: v for k, v in keep.items() if all(s[k] == v for s in c.states)},
            "types": [dict(s) for s in c.states]}


PARTS = {f.__name__: f for f in (validation, reflected, pairs, own, viii1, replication, secondary)}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in PARTS:
        raise SystemExit(f"usage: tallied_gain_results.py {{{'|'.join(PARTS)}}}")
    out = PARTS[sys.argv[1]]()
    (ROOT_MODELS / f"tallied_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_config"}, indent=None))


if __name__ == "__main__":
    main()
