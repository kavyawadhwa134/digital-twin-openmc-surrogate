"""Numbers quoted in the SFR paper that no other script stores. Reads models/*.json and the stored lattices; no transport.

lattice        selected models, error over label noise, error of a linear model, offsets of the repeat-seed states
own_term       the surrogate's own k_eff term sqrt(rms_ML^2 - rms_noise^2) with every available noise estimate. Two one-sided
               95 % upper bounds: the bootstrap over cores used in the paper, and one from normal theory (the smallest own term
               that would give an rms as low as the observed one in only 5 % of repetitions with independent normal errors).
               Percentile bootstrap bounds of a variance from 20 cores are known to be too low; the second bound does not have this defect.
full_cores     surrogate-induced term over the reference noise, core by core
size           conventional total of the reflected cores by core size
groups         change of the error terms from 6 to 24 groups
design         differences between cores and plutonium worth (check_design_comparisons.sfr)

    python 04_sfr_gen_iv/sfr_paper_statistics.py          # -> models/sfr_paper_statistics.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR  # noqa: E402
from sfr_label_noise import FAMILIES, load  # noqa: E402

B, SEED = 10_000, 11
SETS = {"set1_S2": "sfr_mg_core_campaign", "set1_S3": "sfr_mg_core_campaign_v3_posthoc", "set2_S2": "sfr_mg_core_campaign2_v2",
        "set2_S3": "sfr_mg_core_campaign2_v3"}


def J(name):
    return json.loads((MODEL_DIR / f"{name}.json").read_text())


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def lattice(name):
    t = J(name)["targets"]
    return {"selected_models": dict(Counter(m["selected_model"] for m in t.values())),
            "median_error_over_label_noise": float(np.median([m["rel_mae_pct"] / m["label_rel_std_pct"] for m in t.values()])),
            "median_linear_over_selected_error": float(np.median([m["linear_rel_mae_pct"] / m["rel_mae_pct"] for m in t.values()]))}


def own_term(ml, noise, rng):
    """Point estimate, bootstrap over cores, and the normal-theory upper bound."""
    idx = rng.integers(0, len(ml), size=(B, len(ml)))
    var = np.mean(ml[idx] ** 2, 1) - np.mean(noise[idx] ** 2, 1)
    z2 = rng.standard_normal((B, len(ml))) ** 2
    lo, hi = 0.0, 1000.0
    if np.mean(np.mean(noise ** 2 * z2, 1) <= np.mean(ml ** 2)) > 0.05:
        for _ in range(60):                                     # the fraction of lower rms values falls as the own term grows
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.mean(np.mean((noise ** 2 + mid ** 2) * z2, 1) <= np.mean(ml ** 2)) > 0.05 else (lo, mid)
    return {"rms_noise_pcm": float(rms(noise)), "own_pcm": float(np.sqrt(max(rms(ml) ** 2 - rms(noise) ** 2, 0.0))),
            "variance_le0_frac": float(np.mean(var <= 0)), "upper95_bootstrap_pcm": float(np.sqrt(max(np.percentile(var, 95), 0.0))),
            "upper95_normal_theory_pcm": float(lo)}


def main() -> None:
    out = {"lattice": {k: lattice(n) for k, n in (("S1", "sfr_mg_surrogate_v1_paperpool"), ("S2", "sfr_mg_surrogate"),
                                                  ("S3", "sfr_mg_surrogate_v3"), ("S-VTR", "vtr_mg_surrogate"))}}
    out["repeat_state_offsets_pcm"] = {f"{fam}{kind.removeprefix('noise')}": {s: float((g.k_const - g.k_inf).mean() * 1e5) for s, g in
                                                                            load(fam, kind).groupby("state_tag")}
                                       for fam, v in FAMILIES.items() for kind in v[3]}
    out["own_term"] = {}
    for key, name in SETS.items():
        c = J(name)["configs"]
        ml = np.array([r["ml_added_pcm"] for r in c])
        out["own_term"][key] = {"rms_ml_pcm": float(rms(ml)), "by_noise_estimate": {
            e: own_term(ml, np.array([r["ref_constant_noise_by_estimate_pcm"][e] for r in c]), np.random.default_rng(SEED))
            for e in c[0]["ref_constant_noise_by_estimate_pcm"]}}
    full = J("sfr_mg_fullcore_hs")["configs"] + J("vtr_core_validation")["configs"]
    out["full_cores"] = {r["id"]: {"ml_added_pcm": r["ml_added_pcm"], "noise_pcm": r["ref_constant_noise_pcm"],
                                   "ratio": abs(r["ml_added_pcm"]) / r["ref_constant_noise_pcm"]} for r in full}
    refl = [r for n in ("sfr_mg_core_campaign", "sfr_mg_core_campaign2_v2") for r in J(n)["configs"] if r["reflector"]]
    out["size"] = {f"{n}x{n}": {"n": len(v), "min_pcm": min(v), "max_pcm": max(v)} for n in (4, 5)
                   for v in [[r["classical_total_pcm"] for r in refl if r["core_n"] == n]]}
    g = {r["id"]: r["groups"] for r in J("sfr_group_number")["configs"]}
    out["groups"] = {i: {k: {"six": v["6"][k], "twentyfour": v["24"][k], "change_pct": 100 * (v["24"][k] / v["6"][k] - 1)}
                         for k in ("spatial_pcm", "environment_pcm", "node_constants_pcm", "diffusion_approx_pcm", "classical_total_pcm")}
                     for i, v in g.items()}
    from check_design_comparisons import sfr
    out["design"] = sfr()
    (MODEL_DIR / "sfr_paper_statistics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "groups"}, indent=1))


if __name__ == "__main__":
    main()
