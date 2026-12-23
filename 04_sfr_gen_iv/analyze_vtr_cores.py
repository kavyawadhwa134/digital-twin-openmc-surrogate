"""Error decomposition of the VTR full cores (run_vtr_cores.py): hexagonal six-group diffusion vs direct MC.

Same terms as analyze_sfr_mg_cores.py, on hexagonal nodes (diffusion_hex):
    k_MC     direct continuous-energy Monte Carlo of the 2-D ANL CD-1 layout
    k_mesh   diffusion, every node's constants homogenised inside the core MC (distribcell, per assembly)
    k_ref    diffusion, fuel from the infinite-lattice reference runs, non-fuel from the cylindrical supercells
    k_ML     as k_ref, fuel constants predicted by the VTR surrogate (models/<bundle>.joblib), if present
    spatial = k_mesh - k_MC;  environment = k_ref - k_mesh;  ML-added = k_ML - k_ref;  classical = k_ref - k_MC
The environment term is split into its fuel part (fuel from lattices, non-fuel from the core MC, minus k_mesh)
and its non-fuel-model part (the rest). Also: (n,xn) balance term, mesh convergence, assembly power errors, and the
spread of k_ref from the Monte Carlo noise of the reference lattice constants (joint repeat-seed deviation vectors
of the VTR noise set, scaled to the reference statistics): the yardstick for the ML-added term.

References: --refs hs (default) takes the 10x-history lattices and, for v02/v03, the neighbour-weighted test / control
supercells of run_fullcore_refs.py; --refs orig reproduces the original pipeline. k values are h^2-extrapolated from
n_sub 2, 4, 8. "spatial" is the error of diffusion theory WITH six-group flux-weighted node constants: its sign must not be
attributed to the diffusion approximation alone. The Monte Carlo power map is averaged over the exact symmetries of the
core, and its noise is taken from the scatter within the symmetry orbits (OpenMC's sigma ignores source correlation).
Reference-constant noise also enters environment and classical, not only ML-added.

    python 04_sfr_gen_iv/analyze_vtr_cores.py [--refs hs|orig] [--bundle vtr_mg_surrogate] [--out vtr_core_validation]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR
from run_sfr_mg_sweep import G, node_from_row, target_names
from run_vtr_assembly_sweep import ASSEMBLY_PITCH, INPUTS, OUT_DIR
from run_vtr_cores import CORE_DIR, KIND, fuel_group, layout, ring
from train_sfr_mg_surrogate import predict_rows
import diffusion_hex as dh
import diffusion_mg as dmg

MESHES = (2, 4, 8)             # triangles per hex side; k is extrapolated from these three
N_SUB = MESHES[-1]
NOISE_SUB = 4                  # the reference-noise spread is insensitive to the mesh
N_NOISE_DRAWS = 200
FIELDS = ("D", "Sr", "nuSf", "Sf", "chi", "S")


def node_from_list(d):
    return {k: np.asarray(d[k], float) for k in FIELDS}


def noise_vectors():
    files = sorted(OUT_DIR.glob("noise.shard*.csv"))
    if not files:
        return None, None, None
    nz = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = [c for c in target_names() + [f"xn{g}" for g in range(G)] if c in nz.columns]
    devs = []
    for _, d in nz.groupby("state_tag"):
        m = d[cols].mean()
        rel = (d[cols] - m) / m.replace(0, np.nan)
        devs.append(rel.fillna(0.0).to_numpy() * np.sqrt(len(d) / (len(d) - 1)))
    return cols, np.vstack(devs), histories(nz.to_dict("records"))


def histories(rows):
    """Active histories recorded with the data; they must agree within the set."""
    h = {int(r["particles"]) * (int(r["batches"]) - int(r["inactive"])) for r in rows}
    if len(h) != 1:
        raise ValueError(f"mixed history counts {h}")
    return h.pop()


def perturb(row, cols, dev, scale):
    r = dict(row)
    for c, v in zip(cols, dev):
        r[c] = row[c] * (1.0 + scale * v)
    return r


def load_references(res, refs):
    """Reference rows by type, and the interior node constants {(kind, ring) or kind: node}."""
    rows = {int(t): r for t, r in res["ref_types"].items()}
    inner = {k: node_from_list(v["node"]) for k, v in res["interior"].items()}
    if refs == "hs":
        rows = {t: json.loads((OUT_DIR / "refs_hs" / f"{res['cfg']['id']}_t{t}.json").read_text()) for t in rows}
        for t, r in rows.items():
            assert all(np.isclose(r[k], res["cfg"]["types"][t][k]) for k in INPUTS), (res["cfg"]["id"], t)
        nb = [json.loads(p.read_text()) for p in sorted((OUT_DIR / "interior_nb").glob(f"{res['cfg']['id']}_*.json"))]
        if len(rows) > 1 and not nb:
            raise FileNotFoundError("neighbour-weighted interior supercells missing")
        if nb:
            inner = {(d["kind"], d["ring"]): node_from_list(d["node"]) for d in nb}
    return rows, inner


def pipeline_nodes(res, fuel_by_type, inner, nonfuel_from_core=False):
    """Node dict for the classical / ML pipeline: fuel by type, non-fuel from the supercells (or the core MC)."""
    cfg, lay = res["cfg"], layout()
    rad = {(z["type"], z["ring"]): node_from_list(z["node"]) for z in res["radial"]["zones"]}
    out = {}
    for (i, j), ch in lay.items():
        if ch == "F":
            out[(i, j)] = fuel_by_type[cfg["group_type"][fuel_group(i, j)]]
        elif nonfuel_from_core:
            out[(i, j)] = node_from_list(res["core"]["nodes"][f"{i},{j}"])
        elif ch in ("R", "H"):
            out[(i, j)] = rad[(ch, ring(i, j))]
        else:
            key = (KIND[ch], ring(i, j))
            out[(i, j)] = inner[key] if key in inner else inner[KIND[ch]]
    return out


def symmetric_power(cfg, fission):
    """MC power averaged over the core's exact symmetry operations; (map, orbit-based rel. sigma of one position, n ops)."""
    lay = layout()
    label = {k: (KIND.get(c, c), cfg["group_type"][fuel_group(*k)] if c == "F" else None) for k, c in lay.items()}
    ops = []
    for mirror in (False, True):
        for n in range(6):
            def op(k, n=n, mirror=mirror):
                q, r = (k[1], k[0]) if mirror else k
                for _ in range(n):
                    q, r = dh.rotate60(q, r)
                return q, r
            if all(label.get(op(k)) == v for k, v in label.items()):
                ops.append(op)
    raw = {tuple(map(int, k.split(","))): v[0] for k, v in fission.items()}
    m = np.mean(list(raw.values()))
    avg, var, dof = {}, 0.0, 0
    for k in raw:
        orbit = sorted({op(k) for op in ops})
        v = np.array([raw[o] for o in orbit]) / m
        avg[k] = float(v.mean())
        if k == orbit[0] and len(orbit) > 1:
            var += float(np.sum((v / v.mean() - 1) ** 2)); dof += len(orbit) - 1
    return {f"{k[0]},{k[1]}": (v, 0.0) for k, v in avg.items()}, (float(np.sqrt(var / dof)) if dof else None), len(ops)


def extrapolate(ks):
    """Limit of k over MESHES (halving h) with the observed convergence ratio."""
    a, b, c = ks
    return c + (c - b) / ((b - a) / (c - b) - 1.0)


def power_errors(P, fission):
    keys = list(fission)
    mc = np.array([fission[k][0] for k in keys])
    mc = mc / mc.mean()
    p = np.array([P[tuple(map(int, k.split(",")))] for k in keys])
    e = (p - mc) / mc
    return float(np.max(np.abs(e)) * 100), float(np.sqrt(np.mean(e ** 2)) * 100), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bundle", default="vtr_mg_surrogate")
    ap.add_argument("--pattern", default="v0?.json")
    ap.add_argument("--out", default="vtr_core_validation")
    ap.add_argument("--noise-draws", type=int, default=N_NOISE_DRAWS)
    ap.add_argument("--refs", choices=["hs", "orig"], default="hs")
    a = ap.parse_args()
    bpath = MODEL_DIR / f"{a.bundle}.joblib"
    models = joblib.load(bpath)["models"] if bpath.exists() else None
    if models is None:
        print(f"no surrogate {bpath.name}: ML terms skipped", flush=True)
    cols, devs, hist_noise = noise_vectors()
    rng = np.random.default_rng(7)
    P = ASSEMBLY_PITCH

    results = []
    for path in sorted(CORE_DIR.glob(a.pattern)):
        res = json.loads(path.read_text())
        cfg, core = res["cfg"], res["core"]
        ref_rows, inner = load_references(res, a.refs)
        scale = float(np.sqrt(hist_noise / histories(ref_rows.values()))) if cols is not None else None
        ref_nodes = {t: node_from_row(r) for t, r in ref_rows.items()}
        ref_noxn = {t: {**n, "Sr": n["Sr"] + np.array([ref_rows[t][f"xn{g}"] for g in range(G)])} for t, n in ref_nodes.items()}
        order = list(layout())                       # every node dict below is built in this key order
        mesh = {key: node_from_list(core["nodes"][f"{key[0]},{key[1]}"]) for key in order}
        meshes = {n: dh.build_mesh(order, n, P) for n in MESHES}

        def solve(nodes, n=N_SUB):
            assert list(nodes) == order
            return dh.solve(nodes, n, P, bc="vacuum", mesh=meshes.get(n))

        def limit(nodes):
            out = [solve(nodes, n) for n in MESHES]
            return extrapolate([o[0] for o in out]), out[-1][1], [o[0] for o in out]

        k_mesh, P_mesh, _ = limit(mesh)
        k_ref, P_ref, kconv = limit(pipeline_nodes(res, ref_nodes, inner))
        k_fuelenv, _, _ = limit(pipeline_nodes(res, ref_nodes, inner, nonfuel_from_core=True))
        k_noxn, _, _ = limit(pipeline_nodes(res, ref_noxn, inner))
        conv = dict(zip(MESHES, kconv))
        k_ml = P_ml = None
        if models is not None:
            ml_nodes = {t: node_from_row(predict_rows(models, np.array([[cfg["types"][t][k] for k in INPUTS]]),
                                                     target_names())[0]) for t in ref_rows}
            k_ml, P_ml, _ = limit(pipeline_nodes(res, ml_nodes, inner))
        noise_pcm = None
        if cols is not None and a.noise_draws:
            ks = []
            for _ in range(a.noise_draws):
                pert = {t: node_from_row(perturb(r, cols, devs[rng.integers(len(devs))], scale)) for t, r in ref_rows.items()}
                ks.append(solve(pipeline_nodes(res, pert, inner), NOISE_SUB)[0])
            noise_pcm = float(np.std(ks, ddof=1) * 1e5)

        k_mc, s_mc = core["k_eff"], core["k_eff_std"]
        fis, mc_sig, n_ops = symmetric_power(cfg, core["fission"])
        pe_ref, pe_ref_rms, p_ref = power_errors(P_ref, fis)
        pe_mesh, pe_mesh_rms, _ = power_errors(P_mesh, fis)
        pe_ref_raw = power_errors(P_ref, core["fission"])[0]
        r = {"id": cfg["id"], "kind": cfg["kind"], "n_types": len(ref_rows), "k_mc": k_mc, "k_mc_std_pcm": s_mc * 1e5,
             "k_mesh": k_mesh, "k_ref": k_ref, "k_ml": k_ml,
             "spatial_pcm": (k_mesh - k_mc) * 1e5, "environment_pcm": (k_ref - k_mesh) * 1e5,
             "environment_fuel_pcm": (k_fuelenv - k_mesh) * 1e5, "environment_nonfuel_model_pcm": (k_ref - k_fuelenv) * 1e5,
             "classical_total_pcm": (k_ref - k_mc) * 1e5, "xn_balance_term_pcm": (k_noxn - k_ref) * 1e5,
             "ref_constant_noise_pcm": noise_pcm, "mesh_convergence_k": {str(n): v for n, v in conv.items()},
             "power_max_err_pct": {"mesh": pe_mesh, "ref": pe_ref}, "power_rms_err_ref_pct": pe_ref_rms,
             "power_rms_err_mesh_pct": pe_mesh_rms, "power_max_err_ref_unsymmetrised_pct": pe_ref_raw,
             "n_symmetry_ops": n_ops, "mc_power_rel_std_orbit_pct": None if mc_sig is None else mc_sig * 100,
             "refs": a.refs, "ref_noise_scale": scale,
             "mc_power_rel_std_max_pct": float(max(v[1] / v[0] for v in core["fission"].values()) * 100),
             "lattice_k_inf": {str(t): ref_rows[t]["k_inf"] for t in ref_rows},
             "entropy_last50_rel_std": float(np.std(core["entropy"][-50:]) / np.mean(core["entropy"][-50:])),
             "core_mc_seconds": core["elapsed_s"], "core_mc": core["mc"]}
        if k_ml is not None:
            pe_ml, _, p_ml = power_errors(P_ml, fis)
            r["type_k_inf_ml_minus_ref_pcm"] = {str(t): (dmg.kinf(ml_nodes[t]) - dmg.kinf(ref_nodes[t])) * 1e5 for t in ref_rows}
            r.update({"ml_added_pcm": (k_ml - k_ref) * 1e5, "ml_total_pcm": (k_ml - k_mc) * 1e5,
                      "power_max_err_pct": {**r["power_max_err_pct"], "ml": pe_ml},
                      "power_ml_vs_ref_max_pct": float(np.max(np.abs(p_ml - p_ref) / p_ref) * 100)})
        results.append(r)
        ml = f"ML {r['ml_added_pcm']:+.0f}" if k_ml is not None else "ML n/a"
        print(f"{r['id']}: k_MC {k_mc:.5f}+-{s_mc*1e5:.0f} | spatial {r['spatial_pcm']:+.0f} env {r['environment_pcm']:+.0f} "
              f"(fuel {r['environment_fuel_pcm']:+.0f}, non-fuel {r['environment_nonfuel_model_pcm']:+.0f}) {ml} "
              f"(ref-noise {noise_pcm if noise_pcm is None else round(noise_pcm)}) | classical {r['classical_total_pcm']:+.0f} "
              f"| xn {r['xn_balance_term_pcm']:+.0f} | power ref {pe_ref:.2f}% mesh {pe_mesh:.2f}% "
              f"| conv {[round((v - k_ref) * 1e5, 1) for v in conv.values()]} pcm", flush=True)

    out = {"surrogate": a.bundle if models is not None else None, "refs": a.refs, "n_sub": MESHES, "noise_sub": NOISE_SUB, "groups": G,
           "noise_draws": a.noise_draws, "configs": results,
           "notes": ["2-D (reflective z) ANL CD-1 VTR layout, fresh fuel, control rods withdrawn",
                     "non-fuel constants: cylindrical supercells; shield B4C density assumed 2.52 g/cm3"]}
    (MODEL_DIR / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print("wrote", MODEL_DIR / f"{a.out}.json")


if __name__ == "__main__":
    main()
