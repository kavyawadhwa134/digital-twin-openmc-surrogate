"""Per-fuel-type diagnosis of the ML-added error in the SFR core campaign (no refit, no tuning).

For every fuel type of every campaign core: k_inf from the surrogate's predicted six-group constants minus k_inf from
the reference lattice constants (both through diffusion_mg.kinf, i.e. the same removal definition), and its
correlation with the three per-type inputs. Explains where the core-level ML-added term comes from.
Usage: python 04_sfr_gen_iv/diagnose_sfr_mg_campaign_types.py  -> models/sfr_mg_core_campaign_types.json
       [--bundle sfr_mg_surrogate_v3] [--cores-dir data/processed/sfr_mg/cores_campaign2] [--out <name>]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR
from analyze_sfr_mg_cores import type_inputs
from run_sfr_mg_campaign import CAMPAIGN_DIR
from run_sfr_mg_sweep import node_from_row, target_names
from train_sfr_mg_surrogate import predict_rows
import diffusion_mg as dmg


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="sfr_mg_surrogate")
    ap.add_argument("--cores-dir", default=None, help="default: campaign set 1")
    ap.add_argument("--out", default="sfr_mg_core_campaign_types")
    a = ap.parse_args()
    models = joblib.load(MODEL_DIR / f"{a.bundle}.joblib")["models"]
    cores_dir = Path(a.cores_dir) if a.cores_dir else CAMPAIGN_DIR
    rows = []
    for p in sorted(cores_dir.glob("c*.json")):
        res = json.loads(p.read_text())
        cfg = res["cfg"]
        for t, r in res["ref_types"].items():
            ml = predict_rows(models, type_inputs(cfg, int(t)), target_names())[0]
            k_ref, k_ml = dmg.kinf(node_from_row(r)), dmg.kinf(node_from_row(ml))
            rows.append({"core": cfg["id"], "type": int(t), **cfg["types"][int(t)], "k_inf_mc": r["k_inf"],
                         "k_inf_mc_std_pcm": r["k_inf_std"] * 1e5, "dk_ml_minus_ref_pcm": (k_ml - k_ref) * 1e5,
                         "dk_refconst_minus_mc_pcm": (k_ref - r["k_inf"]) * 1e5})
    d = np.array([r["dk_ml_minus_ref_pcm"] for r in rows])
    corr = {k: float(np.corrcoef([r[k] for r in rows], d)[0, 1])
            for k in ("pu_fraction", "fuel_temperature_K", "sodium_density_g_cm3")}
    slope = float(np.polyfit([r["pu_fraction"] for r in rows], d, 1)[0])
    e = np.array([r["dk_refconst_minus_mc_pcm"] for r in rows])
    out = {"bundle": a.bundle, "cores_dir": str(cores_dir), "n_types": len(rows), "dk_ml_minus_ref": {"mean": float(d.mean()), "rms": float(np.sqrt(np.mean(d ** 2))),
                                                      "max_abs": float(np.abs(d).max())},
           "corr_with_inputs": corr, "slope_pcm_per_unit_pu": slope,
           "refconst_vs_mc_k_inf": {"mean": float(e.mean()), "rms": float(np.sqrt(np.mean(e ** 2)))},
           "types": rows}
    (MODEL_DIR / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "types"}, indent=1))


if __name__ == "__main__":
    main()
