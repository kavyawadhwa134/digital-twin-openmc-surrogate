"""Statistics quoted in the LWR paper that no other script stores (no new Monte Carlo, only the stored results).

  campaign     bootstrap intervals of the campaign means; every error term by core size; the balance term evaluated with
               mesh, reference and ML constants, and its uncertainty from the (n,xn) constant; how often the surrogate's own variance is <= 0 with single-run references
  versions     OpenMC 0.15.1 (single-run) minus 0.15.3 (high-statistics) reference lattices, and their scatter against
               the reported uncertainties
  reference_noise_check  single-run minus high-statistics reference k_eff against the propagated noise (needs replication.json)
  gp_variants  cross-validation gain of the Gaussian processes over quadratic ridge, per constant
  library      ENDF/B-VIII.1 against VIII.0: shifts, per-configuration correlations with intervals, reference-noise check
               (needs output/viii1; skipped with a message if absent)

    python 03_core_closure/paper_statistics.py [--viii1-root DIR]      # -> models/paper_statistics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from label_noise import scatter  # noqa: E402
from project_config import MODEL_DIR, PROJECT_ROOT  # noqa: E402

N_BOOT = 20000
CONSTANTS = ["D1", "D2", "Sa1", "Sa2", "nuSf1", "nuSf2", "Sf1", "Sf2", "Ss1to1", "Ss1to2", "Ss2to2", "Ss2to1"]
TERMS = {"balance": "err_xn_balance_pcm", "spatial": "err_spatial_diffusion_pcm", "environment": "err_environment_xn_pcm",
         "ml_added": "err_ml_added_xn_pcm", "ml_pipeline_vs_mc": "dk_ml_xn_vs_mc_pcm",
         "reference_vs_mc": "dk_ref_xn_vs_mc_pcm", "reference_vs_mc_as_stored": "dk_ref_vs_mc_pcm"}
HS_TERMS = {"environment_hs": "env_hs_pcm", "ml_added_hs": "ml_added_hs_pcm", "reference_hs_vs_mc": "ref_hs_vs_mc_pcm"}


def boot(stat, n, seed):
    """Percentile 95 % interval of stat(index array) over resampled rows; one fixed seed per quantity."""
    rng = np.random.default_rng(seed)
    v = np.array([stat(rng.integers(n, size=n)) for _ in range(N_BOOT)])
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}


def cell(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "mean_abs": float(np.abs(x).mean()),
            "max_abs": float(np.abs(x).max()), "rms": float(np.sqrt(np.mean(x ** 2)))}


def corr(x, y, seed):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return {"r": float(np.corrcoef(x, y)[0, 1]),
            "ci95": boot(lambda i: np.corrcoef(x[i], y[i])[0, 1], len(x), seed), "n": len(x)}


def table(root, name, key):
    return pd.DataFrame(json.loads((root / "models" / name).read_text())[key])


def campaign():
    c = table(PROJECT_ROOT, "core_campaign_validation.json", "per_config").sort_values("id").reset_index(drop=True)
    h = table(PROJECT_ROOT, "core_campaign_highstat.json", "per_config").sort_values("id").reset_index(drop=True)
    assert (c.id == h.id).all()
    bal = {k: ((c[f"k_{k}"] - c[f"k_{k}_xn"]) * 1e5).values for k in ("mesh", "ref", "ml")}
    out = {"mean_ci95_pcm": {k: boot(lambda i, v=c[TERMS[k]].values: v[i].mean(), len(c), 11)
                             for k in ("reference_vs_mc_as_stored", "reference_vs_mc", "ml_added")},
           "balance_mean_pcm": {k: float(v.mean()) for k, v in bal.items()},
           "balance_max_difference_pcm": float(max(np.abs(bal["mesh"] - bal["ref"]).max(), np.abs(bal["mesh"] - bal["ml"]).max(),
                                                   np.abs(bal["ref"] - bal["ml"]).max())),
           "as_stored_minus_xn_max_pcm": {
               "environment": float(np.abs(c.err_environment_pcm - c.err_environment_xn_pcm).max()),
               "ml_added": float(np.abs(c.err_ml_added_pcm - c.err_ml_added_xn_pcm).max())}}
    # the balance term is proportional to the (n,xn) constant, whose standard error is common to all cores
    x = json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["summary"]["xn_excess_per_cm"]
    out["balance_se_from_xn_constant_pcm"] = float(abs(bal["mesh"].mean()) * x["standard_error"] / x["mean"])
    # variance of the surrogate's own term with single-run references: configurations resampled, and the noise variance
    # estimate given the chi-square sampling error of its degrees of freedom
    ml, nz = c[TERMS["ml_added"]].values, c.k_ref_noise_from_constants_pcm.values
    rng = np.random.default_rng(12)
    dof = scatter(["k_inf"])[1]
    i, chi = rng.integers(len(ml), size=(N_BOOT, len(ml))), rng.chisquare(dof, N_BOOT) / dof
    out["single_run_own_variance_le0_fraction"] = float(np.mean((ml[i] ** 2).mean(1) - (nz[i] ** 2).mean(1) * chi <= 0))
    out["noise_expected_mean_abs_pcm"] = float(np.mean(np.sqrt(2 / np.pi) * nz))
    by = {}
    for label, sel in [("all", c.id >= 0)] + [(f"{n}x{n}", c.core_n == n) for n in (3, 4, 5)]:
        by[label] = {"n": int(sel.sum()), **{k: cell(c.loc[sel, v]) for k, v in TERMS.items()},
                     **{k: cell(h.loc[sel, v]) for k, v in HS_TERMS.items()},
                     "mc_sigma_mean_pcm": float(c.loc[sel, "k_mc_std_pcm"].mean()),
                     "max_power_error_pct": {"mean": float(c.loc[sel, "power_err_ml_xn_max_pct"].mean()),
                                             "worst": float(c.loc[sel, "power_err_ml_xn_max_pct"].max())}}
    out["by_size"] = by
    return out


def lattice_pairs(root):
    """Single-run minus high-statistics reference lattices of one library."""
    P, rows = root / "data" / "processed", []
    for f in sorted((P / "core_campaign_hs" / "hs").glob("cfg_*_t*.json")):
        h = json.loads(f.read_text())
        o = json.loads((P / "core_campaign" / f"cfg_{h['cfg_id']:03d}.json").read_text())["ref_types"][str(h["type"])]
        rows.append({"dk": (o["k_inf"] - h["k_inf"]) * 1e5, "sigma": np.hypot(o["k_inf_std"], h["k_inf_std"]) * 1e5,
                     **{c: (o[c] / h[c] - 1) * 100 for c in CONSTANTS}})
    d = pd.DataFrame(rows)
    r, dof = float(d.dk.std(ddof=1) / np.sqrt((d.sigma ** 2).mean())), len(d) - 1
    return {"k_inf_pcm": mean_se(d.dk), "sd_over_reported_sigma": r,
            "sd_over_reported_sigma_ci95": [float(r * np.sqrt(dof / stats.chi2.ppf(q, dof))) for q in (0.975, 0.025)],
            "constants_mean_pct": {c: mean_se(d[c]) for c in CONSTANTS}}


def gp_variants():
    v, out = json.loads((MODEL_DIR / "assembly_surrogate_variants.json").read_text())["variants"], {}
    for t in CONSTANTS + ["k_inf"]:
        q, w, h = (v[t][m]["cv_rel_mae_pct"] for m in ("quad", "gp_white", "gp_het"))
        out[t] = {"gain_learned_noise_pct": (1 - w / q) * 100, "gain_fixed_noise_pct": (1 - h / q) * 100,
                  "fixed_over_learned_change_pct": (h / w - 1) * 100}
    return out


def library(root):
    a, b = (pd.read_csv(r / "data" / "processed" / "assembly_groupconst_500.csv") for r in (PROJECT_ROOT, root))
    m = a.merge(b, on="case_id", suffixes=("", "_1"))
    assert len(m) == len(a) == len(b)
    c0, c1 = (table(r, "core_campaign_validation.json", "per_config").set_index("id").sort_index() for r in (PROJECT_ROOT, root))
    h0, h1 = (table(r, "core_campaign_highstat.json", "per_config").set_index("id").sort_index() for r in (PROJECT_ROOT, root))
    t0, t1 = (table(r, "core_campaign_highstat.json", "per_type").sort_values(["id", "type"]) for r in (PROJECT_ROOT, root))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    d = [x.ref_orig_minus_hs_pcm.values for x in (h0, h1)]
    return {"k_inf_shift_pcm": mean_se((m.k_inf_1 - m.k_inf) * 1e5), "k_mc_shift_pcm": mean_se((c1.k_mc - c0.k_mc) * 1e5),
            "constants_shift_pct": {c: mean_se((m[c + "_1"] / m[c] - 1) * 100) for c in CONSTANTS},
            "corr_ml_added_hs": corr(h0.ml_added_hs_pcm, h1.ml_added_hs_pcm, 21),
            "corr_reference_hs_vs_mc": corr(h0.ref_hs_vs_mc_pcm, h1.ref_hs_vs_mc_pcm, 22),
            "corr_type_k_inf": corr(t0.kinf_ml_minus_hs_pcm, t1.kinf_ml_minus_hs_pcm, 23),
            "corr_type_constants": {c: float(np.corrcoef(t0[f"rel_{c}_pct"], t1[f"rel_{c}_pct"])[0, 1])
                                    for c in CONSTANTS if f"rel_{c}_pct" in t0},
            "single_run_minus_hs_rms_pcm": {n: {"rms": rms(v), "ci95": boot(lambda i, v=v: rms(v[i]), len(v), 24)}
                                            for n, v in zip(("viii0", "viii1"), d)},
            "reference_lattices_viii1": lattice_pairs(root)}


def reference_noise_check(viii1_root):
    """Single-run minus high-statistics reference k_eff of every colorset against its predicted noise: chi-square with one term per
    core, for the campaign, the ENDF/B-VIII.1 chain and the 12 repeated colorsets."""
    load = lambda root: table(root, "core_campaign_highstat.json", "per_config").set_index("id")  # noqa: E731
    pairs = lambda h, d: (np.asarray(d, float), h.ref_noise_orig_pcm.values ** 2 + h.ref_noise_hs_pcm.values ** 2)  # noqa: E731
    h = load(PROJECT_ROOT)
    sets = {"viii0": pairs(h, h.ref_orig_minus_hs_pcm)}
    if (viii1_root / "models" / "core_campaign_highstat.json").exists():
        v = load(viii1_root)
        sets["viii1"] = pairs(v, v.ref_orig_minus_hs_pcm)
    rep = json.loads((MODEL_DIR / "replication.json").read_text())["cores"]
    sets["repeated"] = pairs(h.loc[rep["ids"]], rep["second_per_core_pcm"]["single_run_minus_hs"])
    sets["all"] = tuple(np.concatenate(x) for x in zip(*sets.values()))
    out = {}
    for k, (d, s2) in sets.items():
        c = float(np.sum(d ** 2 / s2))
        out[k] = {"rms_pcm": float(np.sqrt(np.mean(d ** 2))), "predicted_rms_pcm": float(np.sqrt(s2.mean())), "chi2": c, "n": len(d),
                  "p_two_sided": float(2 * min(stats.chi2.cdf(c, len(d)), stats.chi2.sf(c, len(d))))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--viii1-root", type=Path, default=PROJECT_ROOT / "output" / "viii1")
    args = ap.parse_args()
    out = {"campaign": campaign(), "versions": lattice_pairs(PROJECT_ROOT),
           "reference_noise_check": reference_noise_check(args.viii1_root),
           "gp_variants": gp_variants()}
    if (args.viii1_root / "models" / "core_campaign_highstat.json").exists():
        out["library"] = library(args.viii1_root)
    else:
        print(f"no ENDF/B-VIII.1 results in {args.viii1_root}: section 'library' skipped")
    (MODEL_DIR / "paper_statistics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
