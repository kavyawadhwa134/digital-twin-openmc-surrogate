"""How well the ML two-step chain supports design comparisons, from the cores already run (no new Monte Carlo).

1. Differences between cores. For every pair of cores of the same size and boundary, the error of dk = k_i - k_j:
       surrogate-induced   dk_ML  - dk_ref
       conventional        dk_ref - dk_MC     (contains the core Monte Carlo noise of both cores)
       ML chain            dk_ML  - dk_MC
   and the fraction of pairs that the ML chain puts in the same order as Monte Carlo, among pairs whose Monte Carlo
   difference is above 3 combined sigma. Pairs share cores, so they are not independent samples.
2. Fuel worth. dk/d(enrichment) or dk/d(Pu fraction) from the ML chain, all fuel types of a core moved together by
   +-STEP (types that would leave the training box: the core is skipped and counted). It converts pcm to wt%.

LWR: 35 reflective colorsets, high-statistics references. SFR: core set 2, surrogates v2 (paper: S2) and v3 (S3).
Output: models/design_comparisons.json. --lwr-only skips the SFR part (its inputs belong to the SFR paper); an SFR
section already in the output file is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2
import diffusion_mg as dmg
from project_config import MODEL_DIR, PROCESSED_DATA_DIR
from surrogate_uq import AssemblyUQ, load_split
from analyze_core_campaign import CELLS, LATTICE_N, load_results, type_state, with_xn, xn_excess_from_training

STEP_LWR = 0.05       # wt% 235U
STEP_SFR = 0.002      # Pu fraction (0.2 wt%)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def pairs(cores):
    """cores: dicts with group, k_mc, s_mc (pcm), k_ref, k_ml."""
    ml, conv, chain, same, dks = [], [], [], [], []
    for a, b in combinations(cores, 2):
        if a["group"] != b["group"]:
            continue
        d = {k: (a[k] - b[k]) * 1e5 for k in ("k_mc", "k_ref", "k_ml")}
        ml.append(d["k_ml"] - d["k_ref"]); conv.append(d["k_ref"] - d["k_mc"]); chain.append(d["k_ml"] - d["k_mc"])
        s = np.hypot(a["s_mc"], b["s_mc"])
        dks.append(abs(d["k_mc"]))
        if abs(d["k_mc"]) > 3 * s:
            same.append(d["k_ml"] * d["k_mc"] > 0)
    return {"n_pairs": len(ml), "surrogate_rms_pcm": rms(ml), "surrogate_max_pcm": float(np.max(np.abs(ml))),
            "conventional_rms_pcm": rms(conv), "ml_chain_rms_pcm": rms(chain),
            "mc_noise_rms_pcm": rms([np.hypot(a["s_mc"], b["s_mc"]) for a, b in combinations(cores, 2)
                                     if a["group"] == b["group"]]),
            "n_resolved": len(same), "n_same_order": int(np.sum(same)),
            "median_abs_dk_mc_pcm": float(np.median(dks))}


def worth_summary(w, skipped):
    return {"n_cores": len(w), "n_skipped_outside_box": skipped, "mean_pcm_per_wt": float(np.mean(w)),
            "min_pcm_per_wt": float(np.min(w)), "max_pcm_per_wt": float(np.max(w))}


def lwr():
    v = json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["per_config"]
    h = {r["id"]: r for r in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    cores = [{"id": r["id"], "group": r["core_n"], "k_mc": r["k_mc"], "s_mc": r["k_mc_std_pcm"], "k_ml": r["k_ml_xn"],
              "k_ref": r["k_ml_xn"] - h[r["id"]]["ml_added_hs_pcm"] * 1e-5} for r in v]
    uq, (xn, _) = AssemblyUQ(), xn_excess_from_training()
    tr, _ = load_split()
    lo, hi = tr["enrichment_wt"].min(), tr["enrichment_wt"].max()

    def k_of(cfg, de):
        p = uq.predict([{**type_state(cfg, t), "enrichment_wt": cfg["types"][t]["enrichment_wt"] + de}
                        for t in range(cfg["n_types"])])
        gc = {t: {k: float(p[k][t]) for k in d2.KEYS} for t in range(cfg["n_types"])}
        return d2.solve(with_xn(d2.gc_from_types(np.array(cfg["layout"]), gc), xn), CELLS,
                        LATTICE_N * cfg["global"]["pin_pitch_cm"])[0]
    w, skipped = [], 0
    kml = {c["id"]: c["k_ml"] for c in cores}
    for r in load_results():
        cfg = r["cfg"]
        assert abs(k_of(cfg, 0.0) - kml[cfg["id"]]) < 1e-7, cfg["id"]       # same chain as the published one
        e = [t["enrichment_wt"] for t in cfg["types"]]
        if min(e) - STEP_LWR < lo or max(e) + STEP_LWR > hi:
            skipped += 1
            continue
        w.append((k_of(cfg, STEP_LWR) - k_of(cfg, -STEP_LWR)) * 1e5 / (2 * STEP_LWR))
    return {"pairs": pairs(cores), "worth_per_wt_u235": worth_summary(w, skipped)}


def sfr():
    from analyze_sfr_mg_cores import N_CELL, pipeline_nodes, type_inputs
    from run_sfr_mg_cores import GLOBAL
    from run_sfr_mg_sweep import RANGES, node_from_row, target_names
    from train_sfr_mg_surrogate import predict_rows
    out = {}
    for tag in ("v2", "v3"):
        c = json.loads((MODEL_DIR / f"sfr_mg_core_campaign2_{tag}.json").read_text())["configs"]
        cores = [{"group": (r["core_n"], r["reflector"]), "k_mc": r["k_mc"], "s_mc": r["k_mc_std_pcm"],
                  "k_ref": r["k_ref"], "k_ml": r["k_ml"]} for r in c]
        out[f"pairs_{tag}"] = {"all": pairs(cores),
                               "reflective": pairs([x for x in cores if not x["group"][1]]),
                               "reflected": pairs([x for x in cores if x["group"][1]])}
    kml = {r["id"]: r for r in c}
    models = joblib.load(MODEL_DIR / "sfr_mg_surrogate_v3.joblib")["models"]
    lo, hi = RANGES["pu_fraction"]
    w, skipped = {"reflective": [], "reflected": []}, 0
    for path in sorted((PROCESSED_DATA_DIR / "sfr_mg" / "cores_campaign2").glob("c*.json")):
        res = json.loads(path.read_text())
        cfg = res["cfg"]

        def k_of(dp):
            c2 = {**cfg, "types": [{**t, "pu_fraction": t["pu_fraction"] + dp} for t in cfg["types"]]}
            nodes = {int(t): node_from_row(predict_rows(models, type_inputs(c2, int(t)), target_names())[0])
                     for t in res["ref_types"]}
            return dmg.solve(pipeline_nodes(res, nodes)[0], N_CELL, res["lat_n"] * GLOBAL["pin_pitch_cm"],
                             bc="vacuum" if cfg["refl"] else "reflective")[0]
        assert abs(k_of(0.0) - kml[cfg["id"]]["k_ml"]) < 1e-7, cfg["id"]
        p = [t["pu_fraction"] for t in cfg["types"]]
        if min(p) - STEP_SFR < lo - 1e-12 or max(p) + STEP_SFR > hi + 1e-12:
            skipped += 1
            continue
        w["reflected" if cfg["refl"] else "reflective"].append(
            (k_of(STEP_SFR) - k_of(-STEP_SFR)) * 1e5 / (2 * STEP_SFR * 100))
    out["worth_per_wt_pu"] = {g: worth_summary(x, skipped) for g, x in w.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--lwr-only", action="store_true")
    args = ap.parse_args()
    f = MODEL_DIR / "design_comparisons.json"
    out = {"note": __doc__, "lwr": lwr()}
    if not args.lwr_only:
        out["sfr"] = sfr()
    elif f.exists() and "sfr" in json.loads(f.read_text()):
        out["sfr"] = json.loads(f.read_text())["sfr"]
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("lwr", "sfr") if k in out}, indent=1))
