"""Evaluate the repetition with new random seeds and a second training set (run_replication.py; LWR paper, appendix).

  cores       the 12 repeated colorsets: every error term of the new runs against the same terms of the main campaign, with the
              surrogate of the paper
  surrogate   a second surrogate, trained on the second set of 500 lattices with the unchanged selection and split: its ML-added
              term over the 35 colorsets against the stored high-statistics (HS) references, in k_eff and in the assembly powers,
              k_inf from its constants on the 40 HS lattices, the coverage of its CV+ intervals, and the routes to k_inf outside
              the training box (compare_kinf_routes.py)
  training    how much the ML-added term depends on the training set: random training sets of 375 cases from all 1,000 lattices,
              quadratic ridge for every constant (the model selected for all constants but the small up-scatter). Two disjoint
              sets per draw separate the error common to all training sets from the part that changes with the set; fitting
              pure label noise (label_noise.py) at the same states gives the share of that part caused by the labels

    python 03_core_closure/analyze_replication.py            # -> models/replication.json (about 2 min)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from analyze_campaign_highstat import HS_DIR, load_hs, stats  # noqa: E402
from analyze_core_campaign import CELLS, LATTICE_N, load_results, pcm, type_state, with_xn, xn_excess_from_training  # noqa: E402
from compare_kinf_routes import DIRECT, five_family_mean, predict_all  # noqa: E402
from label_noise import lattice_sets, noise_vectors, ratio_ci, sensitivities  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs  # noqa: E402
from surrogate_uq import INPUTS, UQ_TARGETS, AssemblyUQ, cv_plus_fit, cv_plus_interval, load_split  # noqa: E402
from surrogate_variants import fit_variant, kinf_formula  # noqa: E402
from train_assembly_surrogate import build_models, evaluate_target  # noqa: E402

REP = PROCESSED_DATA_DIR / "replication"
N_BOOT, N_DRAWS = 4000, 1000
TERMS = ["classical_as_stored", "balance", "classical", "spatial", "environment", "environment_hs", "ml_added", "ml_added_hs",
         "single_run_minus_hs"]


def solve(cfg, gc_by_type, xn):
    return d2.solve(with_xn(d2.gc_from_types(np.array(cfg["layout"]), gc_by_type), xn), CELLS, LATTICE_N * cfg["global"]["pin_pitch_cm"])[:2]


def keys(d):
    return {k: d[k] for k in d2.KEYS}


def constants(predict, cfg):
    p = predict([type_state(cfg, t) for t in range(cfg["n_types"])])
    return {t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(cfg["n_types"])}


def core_terms(rec, hs, gc_ml, xn):
    """All error terms of one colorset in pcm (paper, equation for the decomposition)."""
    cfg, k_mc = rec["cfg"], rec["core"]["k_eff"]
    ref = {t: keys(rec["ref_types"][str(t)]) for t in range(cfg["n_types"])}
    mesh = {k: np.array(rec["core"]["mesh_group_constants"][k]) for k in d2.KEYS}
    pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
    k_mesh, k_mesh_x = (d2.solve(with_xn(mesh, x), CELLS, pitch)[0] for x in (0.0, xn))
    k_ref, k_ref_x, k_hs_x, k_ml_x = solve(cfg, ref, 0.0)[0], solve(cfg, ref, xn)[0], solve(cfg, hs, xn)[0], solve(cfg, gc_ml, xn)[0]
    return dict(zip(TERMS, (pcm(a, b) for a, b in ((k_ref, k_mc), (k_mesh, k_mesh_x), (k_ref_x, k_mc), (k_mesh_x, k_mc), (k_ref_x, k_mesh_x),
                                                   (k_hs_x, k_mesh_x), (k_ml_x, k_ref_x), (k_ml_x, k_hs_x), (k_ref_x, k_hs_x)))))


def cores():
    uq, (xn, _) = AssemblyUQ(), xn_excess_from_training()
    new = [json.loads(f.read_text()) for f in sorted((REP / "core_campaign").glob("cfg_*.json"))]
    old = {r["cfg"]["id"]: r for r in load_results()}
    rows = {"first": [], "second": []}
    for r in new:
        i = r["cfg"]["id"]
        o, ml = old[i], constants(uq.predict, r["cfg"])
        assert r["cfg"]["layout"] == o["cfg"]["layout"] and r["cfg"]["seed"] != o["cfg"]["seed"]
        rows["first"].append(core_terms(o, {t: keys(v) for t, v in load_hs(HS_DIR, o, False).items()}, ml, xn))
        rows["second"].append(core_terms(r, {t: keys(v) for t, v in load_hs(REP / "core_campaign_hs", r, False).items()}, ml, xn))
    a, b = (pd.DataFrame(rows[k]) for k in ("first", "second"))
    out = {"ids": [r["cfg"]["id"] for r in new], "n": len(new), "terms_pcm": {}, "second_per_core_pcm": {t: b[t].tolist() for t in TERMS}}
    for t in TERMS:
        d = b[t] - a[t]
        out["terms_pcm"][t] = {"first_mean": float(a[t].mean()), "second_mean": float(b[t].mean()), "difference": float(d.mean()),
                               "difference_se": float(d.std(ddof=1) / np.sqrt(len(d))), "max_abs_difference": float(d.abs().max()),
                               "first_rms": float(np.sqrt((a[t] ** 2).mean())), "second_rms": float(np.sqrt((b[t] ** 2).mean())),
                               "noise_of_one_run": float(d.std(ddof=1) / np.sqrt(2)), "correlation": float(np.corrcoef(a[t], b[t])[0, 1])}
    o = [old[i]["core"] for i in out["ids"]]
    z = [(r["core"]["k_eff"] - c["k_eff"]) / np.hypot(r["core"]["k_eff_std"], c["k_eff_std"]) for r, c in zip(new, o)]
    out["k_mc_shift_over_sigma"] = {"max_abs": float(np.max(np.abs(z))), "chi2": float(np.sum(np.square(z)))}
    out["k_mc_spread_over_reported"] = ratio_ci(float(np.mean(np.square(z))), len(z))
    # run-to-run spread of the assembly powers (maps with mean 1, hence n/(n-1)) against the uncertainty OpenMC reports
    num, den = [], []
    for r, c in zip(new, o):
        (p, s), (q, t) = ((np.array(x["power_map_mean1"]), np.array(x["power_rel_std"])) for x in (r["core"], c))
        num.append((((p - q) / ((p + q) / 2)) ** 2).sum() * p.size / (p.size - 1)); den.append((s ** 2 + t ** 2).sum())
    num, den = np.array(num), np.array(den)
    j = np.random.default_rng(31).integers(len(num), size=(20000, len(num)))
    out["power_spread_over_reported"] = {"ratio": float(np.sqrt(num.sum() / den.sum())), "ci95": [
        float(x) for x in np.quantile(np.sqrt(num[j].sum(1) / den[j].sum(1)), [0.025, 0.975])]}
    stored = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    assert max(abs(a["ml_added_hs"][j] - stored[i]["ml_added_hs_pcm"]) for j, i in enumerate(out["ids"])) < 1e-3, "not the stored surrogate"
    return out


def own_term(ml, noise, rng):
    """Observed ML-added term and the part left after subtracting the reference noise, with a bootstrap over the colorsets."""
    i = rng.integers(len(ml), size=(N_BOOT, len(ml)))
    v = (ml[i] ** 2).mean(1) - (noise[i] ** 2).mean(1)
    return {"ml_added_hs_pcm": stats(ml), "rms_95ci_pcm": [float(x) for x in np.sqrt(np.quantile((ml[i] ** 2).mean(1), [0.025, 0.975]))],
            "own_term_pcm": float(np.sqrt(max(np.mean(ml ** 2) - np.mean(noise ** 2), 0.0))),
            "own_term_95ci_pcm": [float(np.sqrt(max(x, 0.0))) for x in np.quantile(v, [0.025, 0.975])]}


def surrogates_and_training():
    recs = load_results()
    hs = [{t: keys(v) for t, v in load_hs(HS_DIR, r, False).items()} for r in recs]
    hs_out = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    noise = np.array([hs_out[r["cfg"]["id"]]["ref_noise_hs_pcm"] for r in recs])
    first = np.array([hs_out[r["cfg"]["id"]]["ml_added_hs_pcm"] for r in recs])

    # the second surrogate: same pool, selection, split and correction constant as train_assembly_surrogate.py, new data
    tr, te = load_split(PROCESSED_DATA_DIR / "assembly_groupconst_500_set2.csv")
    X, Xt = tr[INPUTS].values.astype(float), te[INPUTS].values.astype(float)
    model, name, mae, cover = {}, {}, {}, {}
    for t in UQ_TARGETS:
        y, yt = tr[t].values.astype(float), te[t].values.astype(float)
        name[t], model[t], _, m = evaluate_target(X, y, Xt, yt)
        mae[t] = m["rel_mae_pct"]
        folds, fold_of, oof = cv_plus_fit(name[t], X, y)
        lo, hi = cv_plus_interval(folds, fold_of, np.abs(y - oof), Xt, 0.10)
        cover[t] = float(np.mean((yt >= lo) & (yt <= hi)))
        print(f"  {t:7s} {name[t]:11s} test relMAE {mae[t]:.3f} %", flush=True)
    predict = lambda s: {t: m.predict(np.array([[r[k] for k in INPUTS] for r in s], dtype=float)) for t, m in model.items()}  # noqa: E731
    r2 = tr["Sa2"] + tr["Ss2to1"]                                   # (n,xn) constant of this training pool, as xn_excess_from_training
    x_case = tr["Sa1"] + tr["Ss1to2"] - ((tr["nuSf1"] * r2 + tr["nuSf2"] * tr["Ss1to2"]) / tr["k_inf"] + tr["Ss1to2"] * tr["Ss2to1"]) / r2
    x2 = float(x_case.mean())
    pair = [(solve(r["cfg"], constants(predict, r["cfg"]), x2), solve(r["cfg"], h, x2)) for r, h in zip(recs, hs)]
    second = np.array([pcm(a[0], b[0]) for a, b in pair])
    power = [float(np.max(np.abs(a[1] / b[1] - 1)) * 100) for a, b in pair]
    lat = pd.concat([pd.read_csv(f) for f in sorted(PROCESSED_DATA_DIR.glob("assembly_highstat_test*.csv"))], ignore_index=True)
    d = (kinf_formula(predict(lat[INPUTS].to_dict("records")), x2) - lat["k_inf"].values) * 1e5
    mesh = [{k: np.array(r["core"]["mesh_group_constants"][k]) for k in d2.KEYS} for r in recs]
    bal = [pcm(*(d2.solve(with_xn(g, x), CELLS, LATTICE_N * r["cfg"]["global"]["pin_pitch_cm"])[0] for x in (0.0, x2))) for r, g in zip(recs, mesh)]
    rng = np.random.default_rng(20261224)
    sur = {"first": own_term(first, noise, rng), "second": own_term(second, noise, rng),
           "second_power_ml_added_hs_max_pct": max(power), "second_selected_models": name, "second_test_rel_mae_pct": mae, "second_cv_plus_90_coverage_mean": float(np.mean(list(cover.values()))),
           "second_kinf_from_constants_highstat_mae_pcm": float(np.mean(np.abs(d))), "second_kinf_from_constants_highstat_bias_pcm": float(d.mean()),
           "second_xn_excess_per_cm": {"mean": x2, "standard_error": float(x_case.std(ddof=1) / np.sqrt(len(x_case)))},
           "second_balance_term_mean_pcm": float(np.mean(bal)), "correlation_first_second": float(np.corrcoef(first, second)[0, 1])}
    i = rng.integers(len(first), size=(N_BOOT, len(first)))
    sur["correlation_95ci"] = [float(x) for x in np.quantile([np.corrcoef(first[j], second[j])[0, 1] for j in i], [0.025, 0.975])]

    # routes to k_inf outside the training box, all fitted on the second training set
    y, nv = tr["k_inf"].values.astype(float), tr["k_inf_std"].values ** 2
    direct = {v: fit_variant(v, X, y, nv) for v in DIRECT}
    fam = {f: {k: {"mae_pcm": float(np.mean(np.abs(e))), "bias_pcm": float(np.mean(e))}
               for k, e in predict_all(direct, SimpleNamespace(predict=predict), x2, g).items()}
           for f, g in pd.read_csv(PROCESSED_DATA_DIR / "assembly_ood.csv").groupby("family")}
    sur["second_ood"], sur["second_ood_five_family_mean_mae_pcm"] = fam, five_family_mean(fam)

    # spread over training sets, first order in the deviation from the HS constants
    uq, (xn, _) = AssemblyUQ(), xn_excess_from_training()
    S, states, ref, owner = [], [], [], []
    for c, (r, h) in enumerate(zip(recs, hs)):
        s = sensitivities(lambda g, r=r: float(solve(r["cfg"], g, xn)[0]), h, d2.KEYS)
        for t in h:
            S.append(s[t][:, 0] * 1e5); states.append(type_state(r["cfg"], t)); ref.append([h[t][k] for k in d2.KEYS]); owner.append(c)
    S, ref, own = np.array(S), np.array(ref), np.eye(len(recs))[owner]
    Xq = np.array([[s[k] for k in INPUTS] for s in states], dtype=float)
    linear = lambda P: own.T @ ((P / ref - 1.0) * S).sum(1)  # noqa: E731
    lin1, lin2 = (linear(np.column_stack([p(states)[k] for k in d2.KEYS])) for p in (uq.predict, predict))
    pool = pd.concat(lattice_sets(), ignore_index=True)
    Xp, Yp, ridge = pool[INPUTS].values.astype(float), pool[d2.KEYS].values.astype(float), build_models()["quad_ridge"]
    E, n_tr, draws, noise_only = noise_vectors(d2.KEYS), len(tr), [], []
    for _ in range(N_DRAWS):
        perm = rng.permutation(len(pool))
        draws.append([linear(ridge.fit(Xp[j], Yp[j]).predict(Xq)) for j in (perm[:n_tr], perm[n_tr:2 * n_tr])])
        e = E[rng.integers(len(E), size=n_tr)] * Yp[perm[:n_tr]]                              # labels of pure noise; ridge is linear in them
        noise_only.append(linear(ref + ridge.fit(Xp[perm[:n_tr]], e).predict(Xq)))
    A = np.array(draws)                                                                     # (draws, 2 disjoint sets, colorsets)
    rms = np.sqrt((A ** 2).mean(2))
    common = float((A[:, 0] * A[:, 1]).mean())
    q = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.5, 0.975])]  # noqa: E731
    trn = {"n_draws": N_DRAWS, "n_training_cases": n_tr, "n_pool": len(pool), "ml_added_rms_pcm": {
               "mean": float(rms.mean()), "sd": float(rms.std(ddof=1)), "q025_q50_q975": q(rms)},
           "fraction_of_sets_below_first": float(np.mean(rms < np.sqrt(np.mean(first ** 2)))),
           "fraction_of_sets_below_second": float(np.mean(rms < np.sqrt(np.mean(second ** 2)))),
           "own_term_of_mean_square_pcm": float(np.sqrt(max((A ** 2).mean() - np.mean(noise ** 2), 0.0))),
           "common_to_all_sets_rms_pcm": float(np.sqrt(max(common, 0.0))), "changing_with_set_rms_pcm": float(np.sqrt((A ** 2).mean() - common)),
           "label_noise_alone_rms_pcm": float(np.sqrt(np.mean(np.square(noise_only)))),
           "reference_noise_rms_pcm": float(np.sqrt(np.mean(noise ** 2))),
           "max_first_order_error_pcm": float(max(np.abs(lin1 - first).max(), np.abs(lin2 - second).max()))}
    return sur, trn


def main() -> None:
    ensure_project_dirs()
    out = {"cores": cores()}
    out["surrogate"], out["training"] = surrogates_and_training()
    (MODEL_DIR / "replication.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
