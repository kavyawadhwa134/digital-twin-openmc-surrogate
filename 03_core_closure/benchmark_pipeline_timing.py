"""Quiet-machine timing and cost accounting for the two-step pipeline (run ONLY on an idle machine).

Measures, on one machine with nothing else running (single-core OpenMC build):

    t_lattice_train   one lattice calculation at the surrogate TRAINING statistics (16000 x 40)
    t_lattice_ref     one lattice calculation at REFERENCE statistics (campaign setting, 50000 x 60)
    t_core_mc         one direct Monte Carlo of a 3x3 colorset (campaign setting) WITHOUT mesh MGXS tallies
    t_ml_query        surrogate prediction of the group constants of K assembly types (latency, median)
    t_diffusion       2-group diffusion solve of the colorset (median)

and turns them into honest cost statements:

    * speedup of the ML pipeline over a direct Monte Carlo of the same colorset,
    * speedup over the classical two-step route that re-runs the lattice code for every assembly type,
    * break-even number of core evaluations after which generating the surrogate's training set
      (and, for comparison, a 3-level 8-parameter table) has paid for itself.

Output: models/pipeline_timing.json
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import openmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
import diffusion2g as d2
from project_config import DEFAULT_CROSS_SECTIONS, MODEL_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import build_assembly_model
from run_core_campaign import LATTICE_MC, MC_SETTINGS, build_core_model, make_configs, type_state
from surrogate_uq import AssemblyUQ

N_TRAIN_CASES = 500


def timed_run(model, rdir):
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model.run(cwd=str(rdir), output=False)
    return time.perf_counter() - t0


def median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ensure_project_dirs()
    os.environ.setdefault("OPENMC_CROSS_SECTIONS", str(DEFAULT_CROSS_SECTIONS))
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    cfg = make_configs()[0]
    n = cfg["core_n"]
    K = cfg["n_types"]
    st = type_state(cfg, 0)

    def lattice(particles, batches, inactive, tag):
        m, _, _ = build_assembly_model(st["fuel_temperature_K"], st["enrichment_wt"],
                                       st["moderator_density_g_cm3"], st["moderator_temperature_K"],
                                       st["boron_ppm"], st["fuel_radius_cm"], st["cladding_thickness_cm"],
                                       st["pin_pitch_cm"], 7, batches=batches, inactive=inactive,
                                       particles=particles, seed=7)
        return timed_run(m, RUNS_DIR / "timing" / tag)

    print("lattice at training statistics ...", flush=True)
    t_train = lattice(16000, 40, 10, "lat_train")
    print(f"  {t_train:.1f} s", flush=True)
    print("lattice at reference statistics ...", flush=True)
    t_ref = lattice(*LATTICE_MC[:1], LATTICE_MC[1], LATTICE_MC[2], "lat_ref")
    print(f"  {t_ref:.1f} s", flush=True)
    print("direct core Monte Carlo (no mesh MGXS) ...", flush=True)
    p, b, i = MC_SETTINGS[n]
    model, _, _, _ = build_core_model(cfg, p, b, i, mesh_mgxs=False)
    t_core = timed_run(model, RUNS_DIR / "timing" / "core")
    print(f"  {t_core:.1f} s", flush=True)

    uq = AssemblyUQ()
    states = [type_state(cfg, t) for t in range(K)]
    uq.predict(states)
    t_pred = median_time(lambda: uq.predict(states), 500)
    pred = uq.predict(states)
    layout = np.array(cfg["layout"])
    gc = {t: {k: float(pred[k][t]) for k in d2.KEYS} for t in range(K)}
    pitch = 7 * cfg["global"]["pin_pitch_cm"]
    arr = d2.gc_from_types(layout, gc)
    t_diff = median_time(lambda: d2.solve(arr, 10, pitch), 100)
    t_ml = t_pred + t_diff

    classical = K * t_ref
    be_vs_lattice = N_TRAIN_CASES * t_train / max(classical - t_ml, 1e-9)
    be_vs_mc = N_TRAIN_CASES * t_train / max(t_core - t_ml, 1e-9)
    out = {
        "machine": {"platform": platform.platform(), "python": platform.python_version(),
                    "openmc": openmc.__version__, "note": "single-core OpenMC build; run on an idle machine"},
        "configuration": {"core_n": n, "n_types": K, "core_mc": [p, b, i], "lattice_ref_mc": list(LATTICE_MC)},
        "seconds": {"lattice_train_stats": t_train, "lattice_reference_stats": t_ref,
                    "core_direct_mc": t_core, "ml_group_constant_query": t_pred,
                    "diffusion_solve": t_diff, "ml_pipeline_total": t_ml},
        "speedup": {"ml_vs_direct_core_mc": t_core / t_ml,
                    "ml_vs_classical_two_step_lattice_reruns": classical / t_ml},
        "training_set": {"n_cases": N_TRAIN_CASES, "cost_s": N_TRAIN_CASES * t_train,
                        "table_3level_8param_runs": 3 ** 8,
                        "table_3level_8param_cost_s": 3 ** 8 * t_train,
                        "table_5level_8param_runs": 5 ** 8,
                        "table_5level_8param_cost_s": 5 ** 8 * t_train},
        "break_even_core_evaluations": {"vs_rerunning_lattice_per_evaluation": be_vs_lattice,
                                        "vs_direct_core_mc": be_vs_mc},
        "caveat": "Speedups compare the surrogate+diffusion route with Monte Carlo routes; they do not "
                  "include any accuracy loss (see core_campaign_validation.json) and the diffusion solver "
                  "itself is the same in the classical and ML routes.",
    }
    (MODEL_DIR / "pipeline_timing.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["seconds"], indent=2))
    print(json.dumps(out["speedup"], indent=2))
    print("break-even evaluations:", json.dumps(out["break_even_core_evaluations"]))


if __name__ == "__main__":
    main()
