"""Score the repetition of the SFR Monte Carlo runs (run_sfr_replication.py) against limits that were fixed before the runs.

cores        20 cores of set 2, first against second run: conventional error, its two parts, spread of k_MC over the reported sigma
reference    k_ref with the published and with ten times more precise references: a direct test of the noise estimate
surrogates   published S3 and S2, and new ones (S3b, S2b) trained by the same recipe on new lattices, against the precise references
noise        scatter of the new 640 lattices
full         k_MC of MOX-1 and VTR-1
limits       every limit, the value found, and whether it was met

Needs the combined data and the two new surrogates:
    python 04_sfr_gen_iv/run_sfr_replication.py combine
    python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --data-tag _r3 --out sfr_mg_surrogate_r3
    python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --data-tag _r2 --out sfr_mg_surrogate_r2
    python 04_sfr_gen_iv/analyze_sfr_replication.py [--jobs 6]          # -> models/sfr_replication.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from analyze_sfr_mg_cores import analyse  # noqa: E402
from label_noise import ratio_ci  # noqa: E402
from project_config import MODEL_DIR  # noqa: E402
from run_sfr_mg_sweep import INPUTS, OUT_DIR  # noqa: E402
from run_sfr_replication import OUT  # noqa: E402
from run_vtr_cores import CORE_DIR as VTR_DIR  # noqa: E402
from sfr_label_noise import ESTIMATES, k_ratio_surface, load, scatter  # noqa: E402
from sfr_paper_statistics import own_term, rms  # noqa: E402

SEED = 11
BUNDLES = {"S3": "sfr_mg_surrogate_v3", "S2": "sfr_mg_surrogate", "S3b": "sfr_mg_surrogate_r3", "S2b": "sfr_mg_surrogate_r2"}


def pair(a, b, noise):
    """Second minus first run of one term: mean difference with the scatter-based standard error and the expected one."""
    d = b - a
    return {"first_mean": float(a.mean()), "second_mean": float(b.mean()), "difference": float(d.mean()), "difference_se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "expected_se": float(rms(noise) / np.sqrt(len(d))), "max_abs_difference": float(np.abs(d).max()), "first": a.tolist(), "second": b.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    models = {k: joblib.load(MODEL_DIR / f"{b}.joblib")["models"] for k, b in BUNDLES.items()}
    first, second = (sorted(d.glob("c2*.json")) for d in (OUT_DIR / "cores_campaign2", OUT / "cores"))
    assert [p.name for p in first] == [p.name for p in second] and len(first) == 20
    cfg = {p.stem: json.loads(p.read_text())["cfg"] for p in first}
    jobs = [("old", p, "S3", None) for p in first] + [("new", p, "S3", None) for p in second]
    jobs += [(s, p, s, str(OUT / "refs_hs")) for s in BUNDLES for p in first]
    res = {}
    for (tag, p, *_), r in zip(jobs, Parallel(n_jobs=a.jobs)(delayed(analyse)(p, models[s], refs) for _, p, s, refs in jobs)):
        res.setdefault(tag, []).append(r)
    g = lambda tag, key: np.array([r[key] for r in res[tag]])                                                             # noqa: E731
    refl, ids = g("old", "reflector"), list(cfg)

    # ---- the same cores with new seeds
    s_mc, s_ref = np.hypot(g("old", "k_mc_std_pcm"), g("new", "k_mc_std_pcm")), np.hypot(g("old", "ref_constant_noise_pcm"), g("new", "ref_constant_noise_pcm"))
    noise = {"classical_total_pcm": np.hypot(s_mc, s_ref), "spatial_pcm": s_mc, "environment_pcm": s_ref}
    dk = (g("new", "k_mc") - g("old", "k_mc")) * 1e5
    cores = {"ids": ids, "terms": {k: pair(g("old", k), g("new", k), n) for k, n in noise.items()},
             "k_mc_difference_pcm": dk.tolist(), "k_mc_spread_over_reported": ratio_ci(float(np.mean((dk / s_mc) ** 2)), len(dk)),
             "reflected_second_run": {k: [float(g("new", k)[refl].min()), float(g("new", k)[refl].max())] for k in noise},
             "power_max_err_ref_pct": [float(max(r["power_max_err_pct"]["ref"] for r in res[t])) for t in ("old", "new")]}

    # ---- published references against precise ones: is the noise estimate right?
    d = (g("old", "k_ref") - g("S3", "k_ref")) * 1e5
    e = {n: np.array([np.hypot(x["ref_constant_noise_by_estimate_pcm"][n], y["ref_constant_noise_by_estimate_pcm"][n]) for x, y in zip(res["old"], res["S3"])])
         for n in res["old"][0]["ref_constant_noise_by_estimate_pcm"]}
    chi2 = float(np.sum((d / e["log_cubic"]) ** 2))
    reference = {"difference_pcm": d.tolist(), "mean_pcm": float(d.mean()), "rms_pcm": float(rms(d)), "expected_rms_pcm": {n: float(rms(v)) for n, v in e.items()},
                 "observed_over_expected": ratio_ci(chi2 / len(d), len(d)), "p_two_sided": float(2 * min(stats.chi2.cdf(chi2, len(d)), stats.chi2.sf(chi2, len(d)))),
                 "noise_hs_rms_pcm": float(rms(g("S3", "ref_constant_noise_pcm")))}

    # ---- surrogates against the precise references
    pu = np.array([t["pu_fraction"] for c in cfg.values() for t in c["types"]])
    sur = {}
    for s, b in BUNDLES.items():
        ml, meta = g(s, "ml_added_pcm"), json.loads((MODEL_DIR / f"{b}.json").read_text())
        types = np.array([v for r in res[s] for _, v in sorted(r["type_k_inf_ml_minus_ref_pcm"].items(), key=lambda x: int(x[0]))])
        old = (g(s, "k_ml") - g("old", "k_ref")) * 1e5
        sur[s] = {"ml_added_pcm": ml.tolist(), "mean_pcm": float(ml.mean()), "rms_pcm": float(rms(ml)), "max_abs_pcm": float(np.abs(ml).max()),
                  "rms_against_published_references_pcm": float(rms(old)), "own_term": own_term(ml, g(s, "ref_constant_noise_pcm"), np.random.default_rng(SEED)),
                  "power_ml_vs_ref_max_pct": float(max(r["power_ml_vs_ref_max_pct"] for r in res[s])), "type_k_inf_rms_pcm": float(rms(types)),
                  "type_k_inf_corr_with_pu": float(np.corrcoef(pu, types)[0, 1]), "type_k_inf_slope_pcm_per_pu_point": float(np.polyfit(pu * 100, types, 1)[0]),
                  "k_inf_test_mae_vs_constants_pcm": meta["k_inf_test"]["mae_pred_vs_mcconstants_pcm"]}
    x, y = np.array(sur["S3"]["ml_added_pcm"]), np.array(sur["S3b"]["ml_added_pcm"])
    i = np.random.default_rng(SEED).integers(0, 20, size=(10_000, 20))
    common = {"correlation_S3_S3b": float(np.corrcoef(x, y)[0, 1]),
              "ci95": np.percentile([np.corrcoef(x[j], y[j])[0, 1] for j in i], [2.5, 97.5]).tolist()}

    # ---- noise of the new lattices, full-size cores
    new = load("mox", "sweep_r3")
    ks = {n: float(np.sqrt(np.mean((scatter(new, INPUTS, ["k_const"], *v)[0][:, 0] * new.k_const.to_numpy()) ** 2)) * 1e5) for n, v in ESTIMATES.items()}
    lattices = {"k_inf_scatter_over_reported": k_ratio_surface(new, INPUTS, *ESTIMATES["log_cubic"]), "k_const_std_pcm": ks}
    full = {}
    for c, p in (("m01", OUT_DIR / "cores_fullcore"), ("v01", VTR_DIR)):
        o, q = (json.loads((f / f"{c}.json").read_text())["core"] for f in (p, OUT / "full"))
        s = float(np.hypot(o["k_eff_std"], q["k_eff_std"]) * 1e5)
        full[c] = {"k_mc": [o["k_eff"], q["k_eff"]], "difference_pcm": (q["k_eff"] - o["k_eff"]) * 1e5, "combined_sigma_pcm": s, "z": (q["k_eff"] - o["k_eff"]) * 1e5 / s}

    t, own = cores["terms"], {s: v["own_term"]["own_pcm"] for s, v in sur.items()}
    ci = lambda r: r["ci95"][0] <= 1 <= r["ci95"][1]                                                                       # noqa: E731
    lim = {
        "G1 mean conventional error within 31 pcm of the first run": (t["classical_total_pcm"]["difference"], abs(t["classical_total_pcm"]["difference"]) <= 31),
        "G2 opposite signs in all 8 reflected cores": (int(np.sum((g("new", "spatial_pcm") > 0) & (g("new", "environment_pcm") < 0) & refl)),
                                                      bool(np.all((g("new", "spatial_pcm") > 0)[refl] & (g("new", "environment_pcm") < 0)[refl]))),
        "G3 spread of k_MC over reported sigma, interval includes 1": (cores["k_mc_spread_over_reported"]["ratio"], ci(cores["k_mc_spread_over_reported"])),
        "G4 noise estimate, p > 0.05": (reference["p_two_sided"], reference["p_two_sided"] > 0.05),
        "G5 own term of S3 at most 16 pcm": (own["S3"], own["S3"] <= 16),
        "G6 own term of S2 between 20 and 42 pcm": (own["S2"], 20 <= own["S2"] <= 42),
        "G7a own term of S3b at most 16 pcm": (own["S3b"], own["S3b"] <= 16),
        "G7b k_inf test error of S3b between 29 and 43 pcm": (sur["S3b"]["k_inf_test_mae_vs_constants_pcm"], 29 <= sur["S3b"]["k_inf_test_mae_vs_constants_pcm"] <= 43),
        "G8a own term of S2b between 20 and 42 pcm": (own["S2b"], 20 <= own["S2b"] <= 42),
        "G8b own term of S2b larger than that of S3b": (own["S2b"] - own["S3b"], own["S2b"] > own["S3b"]),
        "G8c error of S2b anticorrelated with plutonium": (sur["S2b"]["type_k_inf_corr_with_pu"], sur["S2b"]["type_k_inf_corr_with_pu"] < 0),
        "G9a k_inf scatter over reported sigma, interval includes 1": (lattices["k_inf_scatter_over_reported"]["ratio"], ci(lattices["k_inf_scatter_over_reported"])),
        "G9b noise of k_inf from the constants 34 to 41 pcm": (ks["log_cubic"], 34 <= ks["log_cubic"] <= 41),
        "G10 k_MC of both full-size cores within 2.6 sigma": (max(abs(v["z"]) for v in full.values()), all(abs(v["z"]) <= 2.6 for v in full.values())),
    }
    out = {"limits": {k: {"value": float(v), "met": bool(m)} for k, (v, m) in lim.items()}, "cores": cores, "reference": reference, "surrogates": sur,
           "common_part": common, "lattices": lattices, "full": full}
    (MODEL_DIR / "sfr_replication.json").write_text(json.dumps(out, indent=1))
    for k, v in out["limits"].items():
        print(f"{'met   ' if v['met'] else 'MISSED'} {k}: {v['value']:.3g}")


if __name__ == "__main__":
    main()
