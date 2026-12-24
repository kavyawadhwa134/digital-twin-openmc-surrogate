"""Split the "spatial" term k_mesh - k_MC of every fast core into its two causes (22 Dec 2026).

The spatial term compares six-group DIFFUSION with node constants homogenised in the core against continuous-energy
Monte Carlo. A six-group TRANSPORT calculation with exactly the same constants (total 1/(3D), in-group scatter 1/(3D) -
removal, nu-scatter off the diagonal, isotropic; OpenMC multigroup mode) separates
    diffusion approximation = k_mesh - k_transport
    node constants          = k_transport - k_MC   (six groups, flux weighting, node homogenisation, isotropic scatter)
Check: a single node with reflective boundaries must return the infinite-medium eigenvalue of its constants.

    python 04_sfr_gen_iv/check_spatial_term_transport.py check
    python 04_sfr_gen_iv/check_spatial_term_transport.py run --shard i/N      # one JSON per core, resumable
    python 04_sfr_gen_iv/check_spatial_term_transport.py summary              # -> models/sfr_spatial_term_transport.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from openmc_api import openmc  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR
from analyze_sfr_mg_cores import GLOBAL, node_from_list
from run_sfr_mg_sweep import G
from run_vtr_assembly_sweep import ASSEMBLY_PITCH, run_executable
import diffusion_hex as dh
import diffusion_mg as dmg

EDGES = [0.0, 9.1188e3, 6.7379e4, 1.8316e5, 4.9787e5, 1.3534e6, 2.0e7]
OUT = PROCESSED_DATA_DIR / "sfr_mg" / "spatial_transport"
SQ3 = np.sqrt(3.0)


def core_files():
    base = PROCESSED_DATA_DIR / "sfr_mg"
    files = sorted(base.glob("cores_campaign*/c[12]??.json")) + sorted((base / "cores_fullcore").glob("m0?.json"))
    return files + sorted((PROCESSED_DATA_DIR / "vtr" / "cores").glob("v0?.json"))


def library(nodes, path, repair=False):
    """repair (narrow groups, check_group_number.py): a total below the removal is raised to it (in-group scatter 0; the
    caller gives diffusion the same D), and where (n,xn) production exceeds absorption, absorption is set to 0 and the
    excess carried by the scattering multiplicity, which leaves the neutron balance unchanged."""
    groups = openmc.mgxs.EnergyGroups(EDGES)
    lib = openmc.MGXSLibrary(groups)
    low = np.inf
    for name, n in nodes.items():
        tot = 1.0 / (3.0 * n["D"])
        tot = np.maximum(tot, n["Sr"]) if repair else tot
        S = np.array(n["S"], float) * (1.0 - np.eye(G)) + np.diag(tot - n["Sr"])
        absn = tot - S.sum(1)
        mult = np.maximum(S.sum(1) / tot, 1.0) if repair else np.ones(G)
        S, absn = S / mult[:, None], np.maximum(absn, 0.0) if repair else absn
        if repair:
            S[(S < 0) & (S > -1e-12)] = 0.0
        low = min(low, absn.min(), S.min())
        x = openmc.XSdata(name, groups)
        x.order = 0
        x.set_total(tot)
        x.set_absorption(absn)
        x.set_scatter_matrix(S[:, :, None])
        if repair:
            x.set_multiplicity_matrix(np.repeat(mult[:, None], G, axis=1))
        if n["nuSf"].sum() > 0:
            x.set_nu_fission(n["nuSf"]); x.set_fission(n["Sf"]); x.set_chi(n["chi"] / n["chi"].sum())
        else:
            x.set_nu_fission(np.zeros(G)); x.set_fission(np.zeros(G)); x.set_chi(np.zeros(G))
        lib.add_xsdata(x)
    if low < 0:
        raise ValueError(f"negative absorption or in-group scatter ({low:.3g})")
    lib.export_to_hdf5(str(path))


def fill(name, mats):
    m = openmc.Material(name=name)
    m.set_density("macro", 1.0)
    m.add_macroscopic(name)
    mats.append(m)
    return openmc.Universe(cells=[openmc.Cell(fill=m)])


def transport(nodes, geom, mc, seed, rdir, bc="vacuum", repair=False):
    """nodes: {name: constants}; geom: ('single',), ('square', nt, A, names[j][i]) or ('hex', {(i,j): name})."""
    rdir.mkdir(parents=True, exist_ok=True)
    library(nodes, rdir / "mgxs.h5", repair)
    mats, u = openmc.Materials(), {}
    for k in nodes:
        u[k] = fill(k, mats)
    z = +openmc.ZPlane(-0.5, boundary_type="reflective") & -openmc.ZPlane(0.5, boundary_type="reflective")
    if geom[0] == "hex":
        R = max(dh.ring_of(*k) for k in geom[1]) + 1
        lat = openmc.HexLattice()
        lat.orientation, lat.center, lat.pitch = "x", (0.0, 0.0), (ASSEMBLY_PITCH,)
        void = openmc.Universe(cells=[openmc.Cell()])
        rings = [[void] * (6 * r if r else 1) for r in range(R - 1, -1, -1)]
        lat.universes, lat.outer = rings, void
        for key in dh.hex_rings(R):
            ri, pos = lat.get_universe_index(key)
            rings[ri][pos] = u[geom[1][key]] if key in geom[1] else void
        lat.universes = rings
        half = (R + 0.5) * ASSEMBLY_PITCH
        region = -openmc.ZCylinder(r=half, boundary_type="vacuum") & z
        src = 4.0 * ASSEMBLY_PITCH
        box = [-src, -src, -0.5], [src, src, 0.5]
    else:
        nt, A = (1, 10.0) if geom[0] == "single" else (geom[1], geom[2])
        names = [[next(iter(nodes))]] if geom[0] == "single" else geom[3]
        lat = openmc.RectLattice()
        lat.lower_left, lat.pitch = (0.0, 0.0), (A, A)
        lat.universes = [[u[n] for n in row] for row in names[::-1]]           # names[j][i] is y-up
        L = nt * A
        region = (+openmc.XPlane(0.0, boundary_type=bc) & -openmc.XPlane(L, boundary_type=bc)
                  & +openmc.YPlane(0.0, boundary_type=bc) & -openmc.YPlane(L, boundary_type=bc) & z)
        box = [0.0, 0.0, -0.5], [L, L, 0.5]
    geometry = openmc.Geometry([openmc.Cell(fill=lat, region=region)])
    mats.cross_sections = str(rdir / "mgxs.h5")
    s = openmc.Settings()
    s.energy_mode, s.seed = "multi-group", seed
    s.particles, s.batches, s.inactive = mc
    s.output = {"tallies": False, "summary": False}
    s.source = openmc.IndependentSource(space=openmc.stats.Box(*box), constraints={"fissionable": True})
    with openmc.StatePoint(run_executable(openmc.Model(geometry, mats, s), rdir)) as sp:
        k = np.array(sp.k_generation)[mc[2]:]
        keff = sp.keff
    b = k[: len(k) // 10 * 10].reshape(-1, 10).mean(1)                        # batch blocks: source correlation
    if repair:         # track-length estimate only: the absorption estimator is wrong where absorption was set to 0
        return float(b.mean()), float(b.std(ddof=1) / np.sqrt(len(b)))
    return float(keff.nominal_value), float(max(keff.std_dev, b.std(ddof=1) / np.sqrt(len(b))))


def run_core(path):
    res = json.loads(path.read_text())
    cfg, core = res["cfg"], res["core"]
    cid, seed = cfg["id"], 710000 + 1000 * "cmv".index(cfg["id"][0]) + int(cfg["id"][1:])
    if cid[0] == "v":
        keys = [tuple(map(int, k.split(","))) for k in core["nodes"]]
        nodes = {f"n{a}": node_from_list(core["nodes"][f"{i},{j}"]) for a, (i, j) in enumerate(keys)}
        geom, bc, mc = ("hex", {k: f"n{a}" for a, k in enumerate(keys)}), "vacuum", (40000, 250, 100)
        ks = [dh.solve(dict(zip(keys, nodes.values())), n, ASSEMBLY_PITCH, bc="vacuum")[0] for n in (2, 4, 8)]
        k_diff = ks[2] + (ks[2] - ks[1]) / ((ks[1] - ks[0]) / (ks[2] - ks[1]) - 1.0)
    else:
        nt, A = core["n_nodes"], res["lat_n"] * GLOBAL["pin_pitch_cm"]
        lst = [node_from_list(d) for d in core["mesh_nodes"]]
        nodes = {f"n{a}": n for a, n in enumerate(lst)}
        geom = ("square", nt, A, [[f"n{j * nt + i}" for i in range(nt)] for j in range(nt)])
        bc = "vacuum" if cfg["refl"] else "reflective"
        mc = (40000, 250, 100) if cid[0] == "m" else (40000, 130, 30)
        k_diff = dmg.solve([[lst[j * nt + i] for i in range(nt)] for j in range(nt)], 20, A, bc=bc)[0]
    t0 = time.perf_counter()
    kt, st = transport(nodes, geom, mc, seed, RUNS_DIR / "spatial_transport" / cid, bc)
    kmc, smc = core["k_eff"], core["k_eff_std"]
    return {"id": cid, "bc": bc, "n_nodes": len(nodes), "k_mc": kmc, "k_mc_std_pcm": smc * 1e5, "k_transport": kt,
            "k_transport_std_pcm": st * 1e5, "k_diffusion": k_diff, "spatial_pcm": (k_diff - kmc) * 1e5,
            "diffusion_approx_pcm": (k_diff - kt) * 1e5, "node_constants_pcm": (kt - kmc) * 1e5,
            "mc": mc, "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["check", "run", "summary"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.mode == "check":
        for path in (core_files()[0], core_files()[-1]):
            res = json.loads(path.read_text())
            c = res["core"]
            n = node_from_list(c["mesh_nodes"][len(c["mesh_nodes"]) // 2] if "mesh_nodes" in c else next(v for v in c["nodes"].values() if sum(v["nuSf"]) > 0))
            k, s = transport({"n0": n}, ("single",), (20000, 120, 20), 1, RUNS_DIR / "spatial_transport" / "check", "reflective")
            print(f"{path.stem}: transport k_inf {k:.5f} +- {s*1e5:.0f} pcm, from constants {dmg.kinf(n):.5f}, z = {(k-dmg.kinf(n))/s:+.1f}")
    elif a.mode == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        i, n = map(int, a.shard.split("/"))
        for path in core_files()[i::n]:
            out = OUT / path.name
            if out.exists() or (a.only and path.stem != a.only):
                continue
            r = run_core(path)
            out.write_text(json.dumps(r, indent=1))
            print(f"{r['id']} {r['bc']}: spatial {r['spatial_pcm']:+.0f} = diffusion approx {r['diffusion_approx_pcm']:+.0f} "
                  f"+ node constants {r['node_constants_pcm']:+.0f} pcm (transport +-{r['k_transport_std_pcm']:.0f}) {r['seconds']:.0f}s", flush=True)
    else:
        rs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
        gr = {"set1_reflective": lambda r: r["id"][:2] == "c1" and r["bc"] == "reflective", "set1_reflected": lambda r: r["id"][:2] == "c1" and r["bc"] == "vacuum",
              "set2_reflective": lambda r: r["id"][:2] == "c2" and r["bc"] == "reflective", "set2_reflected": lambda r: r["id"][:2] == "c2" and r["bc"] == "vacuum",
              "mox_full": lambda r: r["id"][0] == "m", "vtr": lambda r: r["id"][0] == "v"}
        summ = {}
        for g, f in gr.items():
            s = [r for r in rs if f(r)]
            if s:
                summ[g] = {"n": len(s), **{t: {"mean": float(np.mean([r[t] for r in s])), "min": min(r[t] for r in s), "max": max(r[t] for r in s)}
                                           for t in ("spatial_pcm", "diffusion_approx_pcm", "node_constants_pcm", "k_transport_std_pcm")}}
                print(g, len(s), {t: tuple(round(v) for v in d.values()) for t, d in summ[g].items() if t != "n"})
        (MODEL_DIR / "sfr_spatial_term_transport.json").write_text(json.dumps({"summary": summ, "configs": rs}, indent=1))


if __name__ == "__main__":
    main()
