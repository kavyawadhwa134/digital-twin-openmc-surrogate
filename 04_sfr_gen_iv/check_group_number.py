"""Does the error of the six-group constants shrink with more groups? 24 against 6 groups on three cores (22 Dec 2026).

Cores, fixed before any result: the first 4x4 and the first 5x5 reflected core of set 2 (c213, c217) and the nominal VTR
core (v01). Every Monte Carlo run is tallied in 24 groups and condensed to the paper's 6 with openmc.mgxs, so both sets
of constants come from the SAME histories and the 24-minus-6 differences are nearly free of Monte Carlo noise.
24 groups: the ECCO-33 boundaries down to 148.6 eV, everything below in one group; the 6-group edges are a subset.
Same constants convention (uncorrected P0, event-count removal), same solvers, same terms as the paper.
No surrogate is involved. OpenMC executable, serial.

    python 04_sfr_gen_iv/check_group_number.py run --core c213 [--smoke]
    python 04_sfr_gen_iv/check_group_number.py split --core c213      # 24-group transport split, from the saved statepoints
    python 04_sfr_gen_iv/check_group_number.py summary        # -> models/sfr_group_number.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from openmc_api import openmc  # noqa: E402
import run_sfr_mg_sweep as sw

EDGES6 = list(sw.GROUP_EDGES_EV)
EDGES24 = [0.0, 1.4863e2, 3.0433e2, 4.5400e2, 7.4852e2, 1.2341e3, 2.0347e3, 3.3546e3, 5.5308e3, 9.1188e3, 1.5034e4, 2.4788e4,
           4.0868e4, 6.7379e4, 1.1109e5, 1.8316e5, 3.0197e5, 4.9787e5, 8.2085e5, 1.3534e6, 2.2313e6, 3.6788e6, 6.0653e6,
           1.0e7, 2.0e7]
assert len(EDGES24) == 25 and set(EDGES6) <= set(EDGES24)
# every module below copies the group structure at import: switch it first, in this process only
sw.GROUP_EDGES_EV, sw.G = EDGES24, 24
import check_spatial_term_transport as tr   # noqa: E402
import diffusion_hex as dh                  # noqa: E402
import diffusion_mg as dmg                  # noqa: E402
import run_sfr_mg_cores as mc               # noqa: E402
import run_vtr_assembly_sweep as va         # noqa: E402
import run_vtr_cores as vc                  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR  # noqa: E402

OUT = PROCESSED_DATA_DIR / "sfr_mg" / "group_number"
LATTICE, SUPER, CORE = (20000, 70, 15), (20000, 90, 25), (40000, 130, 30)
FIELDS = ("D", "Sr", "nuSf", "Sf", "chi", "S")


def execute(model, lib, domains, rdir):
    """Run and return {6: [constants per domain], 24: [...]}, k, sigma."""
    with openmc.StatePoint(va.run_executable(model, rdir)) as sp:
        lib.load_from_statepoint(sp)
        k = sp.keff
        out = {24: [sw.mg_constants(lib, d) for d in domains]}
        coarse = lib.get_condensed_library(openmc.mgxs.EnergyGroups(EDGES6))
        sw.G = 6
        try:
            out[6] = [sw.mg_constants(coarse, d) for d in domains]
        finally:
            sw.G = 24
    return out, float(k.nominal_value), float(k.std_dev)


def pick(c, b=0):
    n = {f: np.array(c[f][b], float) for f in FIELDS}
    empty = np.asarray(c["St"][b], float) <= 0.0        # group never visited in this node: harmless placeholder, no source
    n["D"][empty], n["Sr"][empty] = 1.0, 1.0
    return n


def solve_square(grid, A):
    return dmg.solve(grid, 20, A, bc="vacuum")[0]


def solve_hex(nodes):
    ks = [dh.solve(nodes, n, vc.ASSEMBLY_PITCH, bc="vacuum")[0] for n in (2, 4, 8)]
    return ks[2] + (ks[2] - ks[1]) / ((ks[1] - ks[0]) / (ks[2] - ks[1]) - 1.0)


def transport(nodes, geom, g, rdir, smoke):
    tr.EDGES, tr.G = (EDGES24, 24) if g == 24 else (EDGES6, 6)
    try:
        return tr.transport(nodes, geom, (2000, 30, 10) if smoke else (40000, 180, 60), 720000 + g, rdir)
    except ValueError as e:          # 1/(3D) below the removal in a narrow group: no isotropic transport equivalent
        print(f"  {g} groups: transport split not possible, {e}", flush=True)
        return np.nan, np.nan


def run_square(cid, smoke):
    cfg = json.loads(next((PROCESSED_DATA_DIR / "sfr_mg").glob(f"cores_campaign*/{cid}.json")).read_text())["cfg"]
    r = RUNS_DIR / "group_number" / cid
    lmc, smc, cmc = [(1000, 12, 4)] * 3 if smoke else (LATTICE, SUPER, CORE)
    ref, kl = {}, {}
    for t in range(len(cfg["types"])):
        m, lib, root = sw.build_pin_model(mc.type_state(cfg, t), *lmc, 730000 + t)
        ref[t], kl[t], _ = execute(m, lib, [root], r / f"t{t}")
    m, lib, mesh = mc.build_supercell(cfg, mc.periphery_type(cfg), *smc)
    sc, _, _ = execute(m, lib, [mesh], r / "sc")
    m, lib, mesh, nt = mc.build_core(cfg, *cmc)
    core, k, s = execute(m, lib, [mesh], r / "core")
    A, R, lay = mc.LAT_N * mc.GLOBAL["pin_pitch_cm"], cfg["refl"], cfg["layout"]
    res = {}
    for g in (6, 24):
        cn = [[pick(core[g][0], j * nt + i) for i in range(nt)] for j in range(nt)]
        fuel = {t: pick(ref[t][g][0]) for t in ref}
        rn = [[fuel[lay[j - R][i - R]] if R <= i < nt - R and R <= j < nt - R else pick(sc[g][0], 1) for i in range(nt)] for j in range(nt)]
        names = [[f"n{j * nt + i}" for i in range(nt)] for j in range(nt)]
        kt = transport({names[j][i]: cn[j][i] for j in range(nt) for i in range(nt)}, ("square", nt, A, names), g, r / f"tr{g}", smoke)
        res[g] = (solve_square(cn, A), solve_square(rn, A), kt, [dmg.kinf(fuel[t]) for t in fuel])
    return res, k, s, list(kl.values())


def run_vtr(cid, smoke):
    cfg = next(c for c in json.loads(vc.CONFIG_FILE.read_text())["configs"] if c["id"] == cid)
    assert len(cfg["types"]) == 1, "only the single-type VTR core is supported"
    r = RUNS_DIR / "group_number" / cid
    lmc, smc, cmc = [(1000, 12, 4)] * 3 if smoke else (LATTICE, SUPER, CORE)
    m, lib, root = va.build_assembly_model(cfg["types"][0], *lmc, 730100)
    ref, kl, _ = execute(m, lib, [root], r / "t0")
    na, ts = vc.core_state_na_t(cfg)
    inner = {}
    for n, kind in enumerate(("T", "C")):
        m, lib, cell = vc.build_interior_supercell(kind, cfg["types"][0], na, ts, *smc, seed=730110 + n)
        inner[kind], _, _ = execute(m, lib, [cell], r / f"sc_{kind}")
    m, lib, zc = vc.build_radial_supercell(cfg["types"][0], na, ts, *smc, seed=730120)
    rad, _, _ = execute(m, lib, [c for _, c in zc], r / "sc_radial")
    m, lib, wr, pos = vc.build_core(cfg, *cmc)
    keys = sorted(wr)
    core, k, s = execute(m, lib, [wr[q][0] for q in keys], r / "core")
    lay, res = vc.layout(), {}
    for g in (6, 24):
        cn = {p: pick(core[g][a], b) for a, q in enumerate(keys) for b, p in enumerate(pos[q])}
        cn = {p: cn[p] for p in lay}
        zone = {z: pick(rad[g][a]) for a, (z, _) in enumerate(zc)}
        rn = {p: pick(ref[g][0]) if ch == "F" else zone[(vc.ring(*p), ch)] if ch in "RH" else pick(inner[vc.KIND[ch]][g][0])
              for p, ch in lay.items()}
        name = {p: f"n{a}" for a, p in enumerate(lay)}
        kt = transport({name[p]: cn[p] for p in lay}, ("hex", name), g, r / f"tr{g}", smoke)
        res[g] = (solve_hex(cn), solve_hex(rn), kt, [dmg.kinf(pick(ref[g][0]))])
    return res, k, s, [kl]


def split(cid):
    """24-group transport split. Narrow, rarely visited groups can have 1/(3D) below the removal or (n,xn) production above
    absorption; check_spatial_term_transport.library(repair=True) handles both. Diffusion is re-solved with the same D, and
    the change of k_mesh this causes is recorded. Constants are re-read from the statepoints of `run`; no core is re-run."""
    def reuse(model, rdir, plot=False):
        p = Path(rdir) / f"statepoint.{model.settings.batches}.h5"
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    kept, run_exe, tr_fun = {}, va.run_executable, globals()["transport"]
    va.run_executable = reuse
    globals()["transport"] = lambda nodes, geom, g, rdir, smoke: (kept.__setitem__(g, (nodes, geom, rdir)), (np.nan, np.nan))[1]
    try:
        res, k, s, _ = (run_vtr if cid[0] == "v" else run_square)(cid, False)
    finally:
        va.run_executable = run_exe
        globals()["transport"] = tr_fun
    path = OUT / f"{cid}.json"
    out = json.loads(path.read_text())
    assert abs(out["k_mc"] - k) < 1e-9 and abs(out["groups"]["24"]["spatial_pcm"] - (res[24][0] - k) * 1e5) < 1e-3
    nodes, geom, rdir = kept[24]
    fixed = {q: {**n, "D": 1.0 / (3.0 * np.maximum(1.0 / (3.0 * n["D"]), n["Sr"]))} for q, n in nodes.items()}
    if geom[0] == "square":
        km = solve_square([[fixed[q] for q in row] for row in geom[3]], geom[2])
    else:
        km = solve_hex({p: fixed[q] for p, q in geom[1].items()})
    tr.EDGES, tr.G = EDGES24, 24
    kt, st = tr.transport(fixed, geom, (40000, 180, 60), 720024, rdir, repair=True)
    out["groups"]["24"].update({"diffusion_approx_pcm": (km - kt) * 1e5, "node_constants_pcm": (kt - k) * 1e5,
                                "k_transport_std_pcm": st * 1e5, "k_mesh_shift_from_D_floor_pcm": (km - res[24][0]) * 1e5})
    path.write_text(json.dumps(out, indent=1))
    print(cid, {q: round(v, 1) for q, v in out["groups"]["24"].items() if np.isscalar(v)}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["run", "split", "summary"])
    ap.add_argument("--core", choices=["c213", "c217", "v01"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.mode == "run":
        sw._set_xs()
        t0 = time.perf_counter()
        res, k, s, kl = (run_vtr if a.core[0] == "v" else run_square)(a.core, a.smoke)
        out = {"id": a.core, "k_mc": k, "k_mc_std_pcm": s * 1e5, "seconds": time.perf_counter() - t0, "groups": {}}
        for g, (km, kr, (kt, st), kinf) in res.items():
            d = {"spatial_pcm": (km - k) * 1e5, "environment_pcm": (kr - km) * 1e5, "classical_total_pcm": (kr - k) * 1e5,
                 "diffusion_approx_pcm": (km - kt) * 1e5, "node_constants_pcm": (kt - k) * 1e5, "k_transport_std_pcm": st * 1e5,
                 "lattice_kinf_minus_mc_pcm": [(x - y) * 1e5 for x, y in zip(kinf, kl)]}
            out["groups"][str(g)] = d
            print(a.core, g, {q: (round(v, 1) if np.isscalar(v) else [round(x) for x in v]) for q, v in d.items()}, flush=True)
        print(f"k_MC {k:.5f} +- {s*1e5:.0f}, {out['seconds']:.0f}s")
        if not a.smoke:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{a.core}.json").write_text(json.dumps(out, indent=1))
    elif a.mode == "split":
        sw._set_xs()
        split(a.core)
    else:
        rs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
        (MODEL_DIR / "sfr_group_number.json").write_text(json.dumps({"edges_24_eV": EDGES24, "edges_6_eV": EDGES6, "configs": rs}, indent=1))
        for r in rs:
            for g, d in r["groups"].items():
                print(r["id"], g, {q: round(v, 1) for q, v in d.items() if np.isscalar(v)})


if __name__ == "__main__":
    main()
