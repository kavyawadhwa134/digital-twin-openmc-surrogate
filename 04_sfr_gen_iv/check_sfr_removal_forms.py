"""Balance check of the six-group removal definition: k_inf from the constants vs the Monte Carlo k_inf.

For every stored SFR lattice (repeat-seed sets and LHS sweeps) the infinite-medium eigenvalue of the six-group
constants (diffusion_mg.kinf: off-diagonal nu-scatter in-scatter source, chi, nu-Sigma_f) is computed with
three removal forms rebuilt from the stored, UNCORRECTED tallies:

    adopted   Sigma_a + sum_{h!=g} Sigma_s,g->h (event count) - (nuSigma_s,gg - Sigma_s,gg)       [stored Sr]
    nu_out    Sigma_a + sum_{h!=g} nuSigma_s,g->h            (nu-weighted out-scatter, no in-group term)
    tot_diag  Sigma_t - nuSigma_s,gg                          (total minus nu-weighted self-scatter)

and compared with the MC k_inf of the same run. OpenMC's default P0 transport correction is not rebuilt here
(it changes the stored diagonal); it was rejected during development.

Output: models/sfr_mg_removal_forms.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR
from run_sfr_mg_sweep import G, OUT_DIR, node_from_row
import diffusion_mg as dmg

SETS = {"noise": "noise.shard*.csv", "sweep": "sweep.shard*.csv", "noise_v3": "noise_v3.shard*.csv",
        "sweep_v3": "sweep_v3.shard*.csv"}


def forms(row):
    v = lambda f: np.array([float(row[f"{f}{g}"]) for g in range(G)])
    node = node_from_row(row)
    nuS = np.array([[float(row[f"S{g}_{h}"]) for h in range(G)] for g in range(G)])
    off = ~np.eye(G, dtype=bool)
    out = {"adopted": node["Sr"],
           "nu_out": v("Sa") + (nuS * off).sum(axis=1),
           "tot_diag": v("St") - np.diag(nuS)}
    return {k: dmg.kinf({**node, "Sr": sr}) for k, sr in out.items()}


def main():
    res = {}
    for name, pat in SETS.items():
        files = sorted(OUT_DIR.glob(pat))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d = {k: [] for k in ("adopted", "nu_out", "tot_diag")}
        z = []
        for _, r in df.iterrows():
            ks = forms(r)
            for k in d:
                d[k].append((ks[k] - r["k_inf"]) * 1e5)
            z.append((ks["adopted"] - r["k_inf"]) / r["k_inf_std"])
        res[name] = {"n": len(df), "mc_k_inf_std_mean_pcm": float(df["k_inf_std"].mean() * 1e5),
                     "adopted_z_mean": float(np.mean(z)), "adopted_z_std": float(np.std(z, ddof=1))}
        for k, v in d.items():
            v = np.array(v)
            res[name][k] = {"mean_pcm": float(v.mean()), "sem_pcm": float(v.std(ddof=1) / np.sqrt(len(v))),
                            "std_pcm": float(v.std(ddof=1)), "min_pcm": float(v.min()), "max_pcm": float(v.max())}
        print(name, res[name]["n"], {k: (round(res[name][k]["mean_pcm"]), round(res[name][k]["min_pcm"]),
                                         round(res[name][k]["max_pcm"])) for k in d})
    (MODEL_DIR / "sfr_mg_removal_forms.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
