"""Core campaign re-measured against high-statistics reference constants.

In the original campaign the ML-added term (k_ML - k_ref, (n,xn)-consistent removal) had 30 pcm r.m.s.
against 29 pcm r.m.s. of propagated reference-constant noise, so the surrogate's own contribution was not
resolved. run_campaign_refs_highstat.py reran all 93 reference lattices with 10x the active histories and
independent seeds. This script repeats the comparison against those references. Nothing in the surrogate,
the configurations, the solver or the (n,xn) correction changes; only the reference constants do.

Outputs models/core_campaign_highstat.json with, per configuration and summarised:
  * ML-added term against the HS references, and the HS reference-noise effect (noise bank rescaled to HS
    statistics) -> intrinsic surrogate term by quadrature, with a bootstrap over configurations;
  * lattice-environment term with HS references (spatial and balance terms do not use reference lattices);
  * original-minus-HS reference k (a check of the reference-noise model: expected r.m.s. ~ sqrt(29^2 + 9^2));
  * per assembly type: k_inf of ML vs HS constants (composite formula, (n,xn)-consistent) and relative
    constant errors, with correlations against enrichment and fuel temperature.

Usage:  python 03_core_closure/analyze_campaign_highstat.py [--hs-dir DIR] [--selftest]
  --selftest uses the ORIGINAL references in place of the HS ones and checks that the ML-added term
  reproduces models/core_campaign_validation.json (validates the plumbing before the HS data exist).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from analyze_core_campaign import (CELLS, LATTICE_N, REF_ACTIVE, load_results, noise_bank, pcm,  # noqa: E402
                                   ref_noise_sigma, type_state, with_xn, xn_excess_from_training)
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs  # noqa: E402
from surrogate_uq import AssemblyUQ  # noqa: E402
from surrogate_variants import kinf_formula  # noqa: E402

HS_DIR = PROCESSED_DATA_DIR / "core_campaign_hs" / "hs"
HS_ACTIVE = 250000 * 90
N_BOOT = 4000


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "mean_abs": float(np.abs(v).mean()), "rms": float(np.sqrt(np.mean(v ** 2))),
            "max_abs": float(np.abs(v).max()), "std": float(v.std(ddof=1)), "n": int(len(v))}


def load_hs(hs_dir: Path, rec: dict, selftest: bool) -> dict:
    cid, K = rec["cfg"]["id"], rec["cfg"]["n_types"]
    if selftest:
        return {t: rec["ref_types"][str(t)] for t in range(K)}
    out = {}
    for t in range(K):
        d = json.loads((hs_dir / f"cfg_{cid:03d}_t{t}.json").read_text())
        assert d["cfg_id"] == cid and d["type"] == t
        ref_state = rec["ref_types"][str(t)]["state"]  # equal up to last-bit float noise between machines
        assert d["state"].keys() == ref_state.keys() and all(
            abs(d["state"][k] - ref_state[k]) <= 1e-12 * max(1.0, abs(ref_state[k])) for k in ref_state), \
            f"state mismatch cfg {cid} t{t}"
        out[t] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hs-dir", type=Path, default=HS_DIR)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    ensure_project_dirs()

    recs = load_results()
    uq = AssemblyUQ()
    xn, _ = xn_excess_from_training()
    bank_ref = noise_bank()
    bank_hs = bank_ref * np.sqrt(REF_ACTIVE / HS_ACTIVE)
    rng = np.random.default_rng(20261222)

    rows, types = [], []
    for rec in recs:
        cfg = rec["cfg"]
        K, layout = cfg["n_types"], np.array(cfg["layout"])
        pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
        hs = load_hs(args.hs_dir, rec, args.selftest)
        states = [type_state(cfg, t) for t in range(K)]
        gc_orig = {t: {k: rec["ref_types"][str(t)][k] for k in d2.KEYS} for t in range(K)}
        gc_hs = {t: {k: hs[t][k] for k in d2.KEYS} for t in range(K)}
        pred = uq.predict(states)
        gc_ml = {t: {k: float(pred[k][t]) for k in d2.KEYS} for t in range(K)}
        mesh = {k: np.array(rec["core"]["mesh_group_constants"][k]) for k in d2.KEYS}

        solve = lambda gc: d2.solve(with_xn(d2.gc_from_types(layout, gc), xn), CELLS, pitch)
        k_orig, P_orig, _ = solve(gc_orig)
        k_hs, P_hs, _ = solve(gc_hs)
        k_ml, P_ml, _ = solve(gc_ml)
        k_mesh, _, _ = d2.solve(with_xn(mesh, xn), CELLS, pitch)
        sig_hs, _ = ref_noise_sigma(gc_hs, layout, pitch, bank_hs, rng)
        sig_orig, _ = ref_noise_sigma(gc_orig, layout, pitch, bank_ref, rng)
        rows.append({
            "id": cfg["id"], "core_n": cfg["core_n"], "k_mc": rec["core"]["k_eff"],
            "ml_added_hs_pcm": pcm(k_ml, k_hs), "ml_added_orig_pcm": pcm(k_ml, k_orig),
            "env_hs_pcm": pcm(k_hs, k_mesh), "env_orig_pcm": pcm(k_orig, k_mesh),
            "ref_orig_minus_hs_pcm": pcm(k_orig, k_hs),
            "ref_hs_vs_mc_pcm": pcm(k_hs, rec["core"]["k_eff"]),
            "ref_noise_hs_pcm": sig_hs, "ref_noise_orig_pcm": sig_orig,
            "power_ml_added_hs_max_pct": float(np.max(np.abs((P_ml - P_hs) / P_hs)) * 100),
            "power_orig_minus_hs_max_pct": float(np.max(np.abs((P_orig - P_hs) / P_hs)) * 100),
            "hs_k_inf_std_pcm": [hs[t]["k_inf_std"] * 1e5 for t in range(K)],
        })
        for t in range(K):
            kml = kinf_formula({k: gc_ml[t][k] for k in d2.KEYS}, xn)
            khs = kinf_formula({k: gc_hs[t][k] for k in d2.KEYS}, xn)
            types.append({"id": cfg["id"], "type": t, **{k: states[t][k] for k in ("enrichment_wt", "fuel_temperature_K")},
                          "kinf_ml_minus_hs_pcm": (kml - khs) * 1e5,
                          "kinf_mc_hs": hs[t]["k_inf"], "kinf_mc_hs_std_pcm": hs[t]["k_inf_std"] * 1e5,
                          "kinf_formula_hs_minus_mc_pcm": (khs - hs[t]["k_inf"]) * 1e5,
                          **{f"rel_{k}_pct": (gc_ml[t][k] / gc_hs[t][k] - 1) * 100 for k in d2.KEYS}})

    ml = np.array([r["ml_added_hs_pcm"] for r in rows])
    sig = np.array([r["ref_noise_hs_pcm"] for r in rows])
    boot_var, boot_rms = [], []
    n = len(ml)
    for _ in range(N_BOOT):
        i = rng.integers(n, size=n)
        boot_var.append(np.mean(ml[i] ** 2) - np.mean(sig[i] ** 2)); boot_rms.append(np.sqrt(np.mean(ml[i] ** 2)))
    boot_var = np.array(boot_var)
    v = float(np.mean(ml ** 2) - np.mean(sig ** 2))
    S = {
        "n_configs": n, "selftest": args.selftest, "hs_active_histories": HS_ACTIVE, "ref_active_histories": REF_ACTIVE,
        "ml_added_hs_pcm": stats(ml), "ml_added_orig_pcm": stats([r["ml_added_orig_pcm"] for r in rows]),
        "ref_noise_hs_pcm_rms": float(np.sqrt(np.mean(sig ** 2))),
        "ref_noise_orig_pcm_rms": float(np.sqrt(np.mean(np.array([r["ref_noise_orig_pcm"] for r in rows]) ** 2))),
        "ml_added_hs_bootstrap_rms_95ci": [float(x) for x in np.quantile(boot_rms, [0.025, 0.975])],
        "intrinsic_ml_rms_pcm": float(np.sqrt(max(v, 0.0))),
        "intrinsic_ml_rms_95ci_pcm": [float(np.sqrt(max(x, 0.0))) for x in np.quantile(boot_var, [0.025, 0.975])],
        "intrinsic_variance_le0_fraction": float(np.mean(boot_var <= 0)),
        "env_hs_pcm": stats([r["env_hs_pcm"] for r in rows]), "env_orig_pcm": stats([r["env_orig_pcm"] for r in rows]),
        "ref_orig_minus_hs_pcm": stats([r["ref_orig_minus_hs_pcm"] for r in rows]),
        "expected_orig_minus_hs_rms_pcm": float(np.sqrt(np.mean(np.array([r["ref_noise_orig_pcm"] ** 2 + r["ref_noise_hs_pcm"] ** 2 for r in rows])))),
        "ref_hs_vs_mc_pcm": stats([r["ref_hs_vs_mc_pcm"] for r in rows]),
        "power_ml_added_hs_max_pct": stats([r["power_ml_added_hs_max_pct"] for r in rows]),
        "power_orig_minus_hs_max_pct": stats([r["power_orig_minus_hs_max_pct"] for r in rows]),
        "by_size": {str(c): stats([r["ml_added_hs_pcm"] for r in rows if r["core_n"] == c]) for c in (3, 4, 5)},
    }
    dk = np.array([t["kinf_ml_minus_hs_pcm"] for t in types])
    S["types"] = {"n": len(types), "kinf_ml_minus_hs_pcm": stats(dk),
                  "corr_with_enrichment": float(np.corrcoef(dk, [t["enrichment_wt"] for t in types])[0, 1]),
                  "corr_with_fuel_temperature": float(np.corrcoef(dk, [t["fuel_temperature_K"] for t in types])[0, 1]),
                  "kinf_formula_hs_minus_mc_pcm": stats([t["kinf_formula_hs_minus_mc_pcm"] for t in types]),
                  "hs_k_inf_std_pcm_mean": float(np.mean([t["kinf_mc_hs_std_pcm"] for t in types])),
                  "rel_constant_mae_pct": {k: float(np.mean(np.abs([t[f"rel_{k}_pct"] for t in types]))) for k in d2.KEYS}}

    if args.selftest:
        orig = json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["per_config"]
        ref = {r["id"]: r["err_ml_added_xn_pcm"] for r in orig}
        diff = max(abs(r["ml_added_hs_pcm"] - ref[r["id"]]) for r in rows)
        print(f"selftest: max |ML-added (this script, original refs) - stored| = {diff:.2e} pcm")
        assert diff < 1e-6, "selftest failed"
        print("SELFTEST PASSED (nothing written)")
        return

    out = {"summary": S, "per_config": rows, "per_type": types,
           "protocol": "same surrogate, configurations, solver and (n,xn) correction as core_campaign_validation.json; "
                       "only the reference lattice constants are replaced by 10x-statistics reruns (OpenMC 0.15.3, "
                       "independent seeds). Reference noise: repeat-seed bank rescaled by sqrt(active histories). "
                       "Bootstrap over configurations only (noise-bank sampling error not included)."}
    (MODEL_DIR / "core_campaign_highstat.json").write_text(json.dumps(out, indent=1))
    s = S
    print(f"{n} configurations, {len(types)} assembly types")
    print(f"ML-added vs HS refs: mean {s['ml_added_hs_pcm']['mean']:+.1f}, mean|.| {s['ml_added_hs_pcm']['mean_abs']:.1f}, "
          f"rms {s['ml_added_hs_pcm']['rms']:.1f}, max {s['ml_added_hs_pcm']['max_abs']:.1f} pcm "
          f"(vs original refs: rms {s['ml_added_orig_pcm']['rms']:.1f})")
    print(f"HS reference noise rms {s['ref_noise_hs_pcm_rms']:.1f} pcm (original {s['ref_noise_orig_pcm_rms']:.1f}); "
          f"intrinsic ML rms {s['intrinsic_ml_rms_pcm']:.1f} pcm, 95% CI {s['intrinsic_ml_rms_95ci_pcm']}")
    print(f"orig - HS reference k: rms {s['ref_orig_minus_hs_pcm']['rms']:.1f} pcm, expected {s['expected_orig_minus_hs_rms_pcm']:.1f}")
    print(f"environment term: HS mean|.| {s['env_hs_pcm']['mean_abs']:.1f} (orig {s['env_orig_pcm']['mean_abs']:.1f}) pcm")
    print(f"per type k_inf ML-HS: rms {s['types']['kinf_ml_minus_hs_pcm']['rms']:.1f}, max {s['types']['kinf_ml_minus_hs_pcm']['max_abs']:.1f} pcm; "
          f"corr enrichment {s['types']['corr_with_enrichment']:+.2f}, fuel T {s['types']['corr_with_fuel_temperature']:+.2f}")


if __name__ == "__main__":
    main()
