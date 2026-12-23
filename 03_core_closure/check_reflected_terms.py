"""Two checks on the spatial term of the reflected cores (diffusion only, no transport run).

For each core of run_reflected_cores.py, with the constants homogenised in the core Monte Carlo and the
(n,xn)-consistent fuel removal:
  * the change of k when every node is refined from 10x10 to 20x20 cells;
  * the multiplier on the fast-group diffusion coefficient of every node that makes the diffusion k equal the
    Monte Carlo k, i.e. that removes the spatial term.

Usage: python 03_core_closure/check_reflected_terms.py     -> models/reflected_term_checks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
import diffusion2g as d2
from analyze_core_campaign import CELLS, LATTICE_N, pcm, xn_excess_from_training
from analyze_reflected_cores import IN_DIR, fuel_mask, xn_fuel
from project_config import MODEL_DIR


def main():
    xn, _ = xn_excess_from_training()
    rows = []
    for f in sorted(IN_DIR.glob("rcfg_*.json")):
        r = json.loads(f.read_text())
        cfg, core = r["cfg"], r["core"]
        pitch = LATTICE_N * cfg["global"]["pin_pitch_cm"]
        g = xn_fuel({k: np.array(core["mesh_group_constants"][k]) for k in d2.KEYS}, xn, fuel_mask(cfg))

        def k_of(mult=1.0, cells=CELLS):
            return d2.solve({**g, "D1": g["D1"] * mult}, cells, pitch, bc="vacuum")[0]

        k10, k20 = k_of(), k_of(cells=2 * CELLS)
        m = brentq(lambda s: k_of(s) - core["k_eff"], 1.0, 2.0, xtol=1e-5)
        rows.append({"id": cfg["id"], "core_n": cfg["core_n"], "pattern": cfg["pattern"], "k_mc": core["k_eff"],
                     "spatial_term_pcm": pcm(k10, core["k_eff"]), "mesh_change_10_to_20_pcm": pcm(k20, k10),
                     "fast_D_multiplier": m})
        print(f"core {cfg['id']} {cfg['core_n']}x{cfg['core_n']}: spatial {rows[-1]['spatial_term_pcm']:+.0f} pcm, "
              f"10->20 cells {rows[-1]['mesh_change_10_to_20_pcm']:+.1f} pcm, fast-D multiplier {m:.4f}")
    mult = [x["fast_D_multiplier"] for x in rows]
    out = {"summary": {"n_configs": len(rows), "fast_D_multiplier_min": min(mult), "fast_D_multiplier_max": max(mult),
                       "mesh_change_max_abs_pcm": max(abs(x["mesh_change_10_to_20_pcm"]) for x in rows)},
           "per_config": rows}
    (MODEL_DIR / "reflected_term_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
