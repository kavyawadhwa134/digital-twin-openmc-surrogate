"""Error decomposition of the fast-reactor (SFR) core pilot: six-group diffusion with reference / ML constants vs MC.

For each configuration in data/processed/sfr_mg/cores/f*.json (run_sfr_mg_cores.py), or with
--cores-dir data/processed/sfr_mg/cores_campaign --pattern 'c*.json' --out sfr_mg_core_campaign the 20-core campaign
(run_sfr_mg_campaign.py); a "summary" block gives each term's distribution (all / reflective / reflected):

    k_MC     direct continuous-energy Monte Carlo
    k_mesh   six-group diffusion with constants homogenised inside the core MC (every node, fuel and reflector)
    k_ref    six-group diffusion with lattice (infinite pin-cell) fuel constants + supercell reflector constants
    k_ML     as k_ref, fuel constants predicted by the surrogate (models/sfr_mg_surrogate.joblib)

    spatial diffusion      = k_mesh - k_MC
    lattice environment    = k_ref  - k_mesh   (fuel spectrum + reflector model)
    ML-added               = k_ML   - k_ref
    classical total        = k_ref  - k_MC

Also: the in-group (n,xn) balance term (k_ref without the xn correction minus k_ref), mesh convergence of the
diffusion solve, assembly power errors, and the effect of the Monte Carlo noise in the reference constants on
k_ref (joint repeat-seed deviation vectors from the noise set, scaled to the reference-lattice statistics),
which is the yardstick for the ML-added term.

Output: models/sfr_mg_core_pilot.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import MODEL_DIR
from run_sfr_mg_cores import CORE_DIR, GLOBAL, LATTICE_MC
from run_sfr_mg_sweep import G, INPUTS, OUT_DIR, TRAIN_MC, node_from_row, target_names
from train_sfr_mg_surrogate import predict_rows
import diffusion_mg as dmg

N_CELL = 20                     # reflected cores: 10 cells/assembly is ~20 pcm from the mesh limit, 20 is ~5
N_NOISE_DRAWS = 200


def node_from_list(d, add_xn=False):
    n = {k: np.asarray(d[k], float) for k in ("D", "Sr", "nuSf", "Sf", "chi", "S")}
    if add_xn:
        n["Sr"] = n["Sr"] + np.asarray(d["xn"], float)
    return n


def grid(nodes_flat, nt):
    return [[nodes_flat[j * nt + i] for i in range(nt)] for j in range(nt)]


def type_inputs(cfg, t):
    s = {**GLOBAL, **cfg["types"][t]}
    return np.array([[s[k] for k in INPUTS]])


def pipeline_nodes(res, fuel_nodes_by_type):
    """Node grid [j][i] for the classical / ML pipeline: fuel from types, reflector from the supercell."""
    cfg = res["cfg"]
    n, R = cfg["core_n"], cfg["refl"]
    nt = n + 2 * R
    lay = np.array(cfg["layout"])
    refl = node_from_list(res["reflector"]["nodes"][1]) if R else None
    out = []
    for j in range(nt):
        row = []
        for i in range(nt):
            jj, ii = j - R, i - R
            if 0 <= jj < n and 0 <= ii < n:
                row.append(fuel_nodes_by_type[int(lay[jj, ii])])
            else:
                row.append(refl)
        out.append(row)
    return out, nt


def power_err(P, fis_mc, fuel_mask):
    mc = np.asarray(fis_mc, float)
    mc = mc / mc[fuel_mask].mean()
    e = (P - mc)[fuel_mask] / mc[fuel_mask]
    return float(np.max(np.abs(e)) * 100), float(np.sqrt(np.mean(e ** 2)) * 100)


def noise_vectors():
    """Relative joint deviations of every target from its state mean (repeat-seed set)."""
    files = sorted(OUT_DIR.glob("noise.shard*.csv"))
    nz = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = [c for c in target_names() + [f"xn{g}" for g in range(G)] if c in nz.columns]
    devs = []
    for _, d in nz.groupby("state_tag"):
        m = d[cols].mean()
        rel = (d[cols] - m) / m.replace(0, np.nan)
        rel = rel.fillna(0.0) * np.sqrt(len(d) / (len(d) - 1))     # unbiased spread around the state mean
        devs.append(rel.to_numpy())
    return cols, np.vstack(devs)


def symmetric_map(fmap, fuel, lay):
    """MC fission map averaged over the square symmetries that leave the type layout unchanged, with the orbit scatter."""
    ops = [(k, f) for k in range(4) for f in (False, True)]
    act = lambda m, o: np.rot90(m[::-1] if o[1] else m, o[0])
    ops = [o for o in ops if np.array_equal(act(lay, o), lay)]
    F = np.asarray(fmap, float)
    idx = np.arange(F.size).reshape(F.shape)
    orb = np.stack([act(idx, o) for o in ops])
    avg = np.mean([act(F, o) for o in ops], axis=0)
    var, dof = 0.0, 0
    for i in idx[fuel]:
        members = np.unique(orb[:, idx == i])
        if members[0] == i and len(members) > 1:
            v = F.ravel()[members]
            var += float(np.sum((v / v.mean() - 1) ** 2)); dof += len(members) - 1
    return avg, (float(np.sqrt(var / dof)) if dof else None), len(ops)


def perturb(row, cols, dev, scale):
    r = dict(row)
    for c, v in zip(cols, dev):
        r[c] = row[c] * (1.0 + scale * v)
    return r


TERMS = ["classical_total_pcm", "spatial_pcm", "environment_pcm", "ml_added_pcm", "ml_total_pcm",
         "xn_balance_term_pcm", "ref_constant_noise_pcm"]


def _stats(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": float(v.mean()), "mean_abs": float(np.abs(v).mean()),
            "rms": float(np.sqrt(np.mean(v ** 2))), "max_abs": float(np.abs(v).max())}


def summarise(results):
    """Distribution of every term over all cores, and split by reflective / reflected boundary."""
    groups = {"all": results, "reflective": [r for r in results if not r["reflector"]],
              "reflected": [r for r in results if r["reflector"]]}
    out = {}
    for g, rs in groups.items():
        if not rs:
            continue
        out[g] = {t: _stats([r[t] for r in rs]) for t in TERMS}
        out[g]["power_max_err_ref_pct"] = _stats([r["power_max_err_pct"]["ref"] for r in rs])
        out[g]["power_ml_vs_ref_max_pct"] = _stats([r["power_ml_vs_ref_max_pct"] for r in rs])
        out[g]["k_mc_std_pcm"] = _stats([r["k_mc_std_pcm"] for r in rs])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="sfr_mg_surrogate", help="models/<name>.joblib")
    ap.add_argument("--out", default="sfr_mg_core_pilot", help="models/<name>.json")
    ap.add_argument("--cores-dir", default=None, help="folder of core JSONs (default: the pilot's cores/)")
    ap.add_argument("--pattern", default="f*.json", help="glob inside --cores-dir (campaign: c*.json)")
    ap.add_argument("--noise-cells", type=int, default=N_CELL,
                    help="cells per assembly for the reference-noise draws only (full cores: 10; a spread, mesh-insensitive)")
    ap.add_argument("--refs-dir", default=None,
                    help="folder with <core>_t<type>.json high-statistics reference lattices (run_fullcore_refs.py)")
    a = ap.parse_args()
    cores_dir = Path(a.cores_dir) if a.cores_dir else CORE_DIR
    bundle = joblib.load(MODEL_DIR / f"{a.bundle}.joblib")
    models = bundle["models"]
    cols, devs = noise_vectors()
    hist_train = TRAIN_MC["particles"] * (TRAIN_MC["batches"] - TRAIN_MC["inactive"])
    hist_ref = LATTICE_MC["particles"] * (LATTICE_MC["batches"] - LATTICE_MC["inactive"])
    scale = float(np.sqrt(hist_train / hist_ref))
    rng = np.random.default_rng(7)

    results = []
    for path in sorted(cores_dir.glob(a.pattern)):
        res = json.loads(path.read_text())
        cfg, core = res["cfg"], res["core"]
        bc = "vacuum" if cfg["refl"] else "reflective"
        A = res["lat_n"] * GLOBAL["pin_pitch_cm"]
        nt = core["n_nodes"]
        types = sorted(res["ref_types"], key=int)
        ref_rows = {int(t): res["ref_types"][t] for t in types}
        if a.refs_dir:
            ref_rows = {t: json.loads((Path(a.refs_dir) / f"{cfg['id']}_t{t}.json").read_text()) for t in ref_rows}
            h = {int(r["particles"]) * (int(r["batches"]) - int(r["inactive"])) for r in ref_rows.values()}
            assert len(h) == 1, h
            scale = float(np.sqrt(hist_train / h.pop()))

        ref_nodes = {t: node_from_row(r) for t, r in ref_rows.items()}
        ref_nodes_noxn = {t: {**n, "Sr": n["Sr"] + np.array([r[f"xn{g}"] for g in range(G)])}
                          for (t, n), r in zip(ref_nodes.items(), ref_rows.values())}
        ml_nodes = {t: node_from_row(predict_rows(models, type_inputs(cfg, t), target_names())[0]) for t in ref_rows}

        mesh_grid = grid([node_from_list(d) for d in core["mesh_nodes"]], nt)
        k_mesh, P_mesh, _ = dmg.solve(mesh_grid, N_CELL, A, bc=bc)
        g_ref, _ = pipeline_nodes(res, ref_nodes)
        k_ref, P_ref, _ = dmg.solve(g_ref, N_CELL, A, bc=bc)
        k_ref_noxn, _, _ = dmg.solve(pipeline_nodes(res, ref_nodes_noxn)[0], N_CELL, A, bc=bc)
        k_ml, P_ml, _ = dmg.solve(pipeline_nodes(res, ml_nodes)[0], N_CELL, A, bc=bc)
        conv = {nc: dmg.solve(g_ref, nc, A, bc=bc)[0] for nc in (5, 10, 20, 30)}

        # noise of the reference constants -> k_ref spread
        ks = []
        for _ in range(N_NOISE_DRAWS):
            pert = {t: node_from_row(perturb(r, cols, devs[rng.integers(len(devs))], scale)) for t, r in ref_rows.items()}
            ks.append(dmg.solve(pipeline_nodes(res, pert)[0], a.noise_cells, A, bc=bc)[0])
        noise_pcm = float(np.std(ks, ddof=1) * 1e5)

        lay = np.array(cfg["layout"])
        R = cfg["refl"]
        fuel = np.zeros((nt, nt), bool)
        fuel[R:R + cfg["core_n"], R:R + cfg["core_n"]] = True
        k_mc, s_mc = core["k_eff"], core["k_eff_std"]
        pe_ref, pe_ref_rms = power_err(P_ref, core["fission_map"], fuel)
        pe_ml, _ = power_err(P_ml, core["fission_map"], fuel)
        pe_mesh, _ = power_err(P_mesh, core["fission_map"], fuel)
        fsym, mc_orbit, n_ops = symmetric_map(core["fission_map"], fuel, lay)
        mc_rel = np.asarray(core["fission_rel_std"])[fuel]
        r = {"id": cfg["id"], "core_n": cfg["core_n"], "reflector": bool(R), "n_types": len(ref_rows),
             "k_mc": k_mc, "k_mc_std_pcm": s_mc * 1e5, "k_mesh": k_mesh, "k_ref": k_ref, "k_ml": k_ml,
             "spatial_pcm": (k_mesh - k_mc) * 1e5, "environment_pcm": (k_ref - k_mesh) * 1e5,
             "ml_added_pcm": (k_ml - k_ref) * 1e5, "classical_total_pcm": (k_ref - k_mc) * 1e5,
             "ml_total_pcm": (k_ml - k_mc) * 1e5, "xn_balance_term_pcm": (k_ref_noxn - k_ref) * 1e5,
             "ref_constant_noise_pcm": noise_pcm,
             "mesh_convergence_k": {str(k): v for k, v in conv.items()},
             "power_max_err_pct": {"mesh": pe_mesh, "ref": pe_ref, "ml": pe_ml}, "power_rms_err_ref_pct": pe_ref_rms,
             "power_ml_vs_ref_max_pct": float(np.max(np.abs(P_ml - P_ref)[fuel] / P_ref[fuel]) * 100),
             "mc_power_rel_std_max_pct": float(mc_rel.max() * 100),
             "power_symmetrised": {"n_ops": n_ops, "mc_rel_std_orbit_pct": None if mc_orbit is None else mc_orbit * 100,
                                   **{n: dict(zip(("max_pct", "rms_pct"), power_err(P, fsym, fuel)))
                                      for n, P in (("ref", P_ref), ("ml", P_ml), ("mesh", P_mesh))}},
             "type_k_inf_ml_minus_ref_pcm": {str(t): (dmg.kinf(ml_nodes[t]) - dmg.kinf(ref_nodes[t])) * 1e5 for t in ref_rows},
             "lattice_k_inf": {str(t): ref_rows[t]["k_inf"] for t in ref_rows},
             "core_mc_seconds": core["elapsed_s"]}
        results.append(r)
        print(f"{r['id']}: k_MC {k_mc:.5f}+-{s_mc*1e5:.0f} | spatial {r['spatial_pcm']:+.0f} env {r['environment_pcm']:+.0f} "
              f"ML {r['ml_added_pcm']:+.0f} (ref-noise {noise_pcm:.0f}) | classical {r['classical_total_pcm']:+.0f} "
              f"| xn {r['xn_balance_term_pcm']:+.0f} | power ref {pe_ref:.2f}% ML {pe_ml:.2f}% mesh {pe_mesh:.2f}% "
              f"| conv {[round((v - conv[30]) * 1e5, 1) for v in conv.values()]} pcm", flush=True)

    out = {"surrogate": a.bundle, "cores_dir": str(cores_dir.relative_to(OUT_DIR.parents[2])) if cores_dir.is_relative_to(OUT_DIR.parents[2]) else str(cores_dir),
           "summary": summarise(results), "n_cell": N_CELL, "groups": G, "ref_noise_scale": scale, "noise_draws": N_NOISE_DRAWS,
           "noise_cells": a.noise_cells, "refs_dir": a.refs_dir,
           "configs": results,
           "notes": ["2-D square assemblies of 15x15 pins, no duct: a simplification of hexagonal SFR cores",
                     "pilot of a separate fast-reactor study, not part of the LWR paper"]}
    (MODEL_DIR / f"{a.out}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
