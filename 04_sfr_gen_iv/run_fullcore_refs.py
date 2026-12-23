"""Follow-up runs for the full cores (no core Monte Carlo is repeated):

  refs      every reference lattice of m01, m02, v01-v03 at 10x the active histories, new seeds. The original
            references (1.1e6 active histories) leave about 8-25 pcm of noise per core on the ML-added term.
  interior  test (T) and control (C) supercells of v02 and v03 inside NEIGHBOUR-WEIGHTED fuel, one per (kind, ring).
            run_vtr_cores.py put all of them in ring 1-2 fuel, which most of these positions do not touch
            (found in review, before v02 and v03 were available). v01 has one fuel type and is unaffected.

Fixed 22 Dec 2026. m01 ML-added (+36 pcm with the original references) had been seen; m02 and v01-v03 had not.
Resumable, one JSON per run:
  data/processed/sfr_mg/fullcore_refs_hs/, data/processed/vtr/refs_hs/, data/processed/vtr/interior_nb/

    python 04_sfr_gen_iv/run_fullcore_refs.py {refs|interior|all} [--smoke] [--only v03]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import openmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import RUNS_DIR, ensure_project_dirs
import run_sfr_mg_fullcore as mox
import run_sfr_mg_sweep as mox_sweep
import run_vtr_assembly_sweep as vtr_sweep
import run_vtr_cores as vtr
from run_sfr_mg_sweep import _set_xs, mg_constants

HS_MC = dict(particles=200000, batches=70, inactive=15)          # 1.1e7 active histories
SMOKE_MC = dict(particles=1000, batches=12, inactive=4)
SEED = 610000
AXIAL_NB = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def neighbour_weights(cfg):
    """{(kind, ring): {fuel type: weight}} from the fuel assemblies adjacent to the T and C positions."""
    lay, count = vtr.layout(), {}
    for (i, j), ch in lay.items():
        kind = vtr.KIND.get(ch)
        if kind not in ("T", "C"):
            continue
        c = count.setdefault((kind, vtr.ring(i, j)), Counter())
        for di, dj in AXIAL_NB:
            p = (i + di, j + dj)
            if lay.get(p) == "F":
                c[cfg["group_type"][vtr.fuel_group(*p)]] += 1
    return {k: {t: n / sum(c.values()) for t, n in sorted(c.items())} for k, c in sorted(count.items())}


def mixed_fuel(cfg, weights):
    mats = [vtr.homogenised_fuel(cfg["types"][t], f"nb_fuel{t}") for t in weights]
    m = openmc.Material.mix_materials(mats, list(weights.values()), "vo", name="nb_fuel")
    m.temperature = float(sum(w * cfg["types"][t]["fuel_temperature_K"] for t, w in weights.items()))
    return m


def run_interior(cfg, kind, ring, weights, mc, seed, rdir):
    na_rho, t_struct = vtr.core_state_na_t(cfg)
    A = vtr.SQ3 / 2.0 * vtr.ASSEMBLY_PITCH ** 2
    r0, r1 = np.sqrt(A / np.pi), np.sqrt(19 * A / np.pi)
    c0, c1 = openmc.ZCylinder(r=r0), openmc.ZCylinder(r=r1, boundary_type="reflective")
    slab = +openmc.ZPlane(-0.5, boundary_type="reflective") & -openmc.ZPlane(0.5, boundary_type="reflective")
    centre = openmc.Cell(fill=vtr.nonfuel_material(kind, na_rho, t_struct, f"sc_{kind}"), region=-c0 & slab)
    fuel = openmc.Cell(fill=mixed_fuel(cfg, weights), region=+c0 & -c1 & slab)
    geometry = openmc.Geometry(openmc.Universe(cells=[centre, fuel]))
    lib = vtr.mg_library(geometry, "cell", [centre])
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    settings = vtr.settings_for(seed, *mc, [-r1, -r1, -0.5], [r1, r1, 0.5])
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    with openmc.StatePoint(vtr.run_executable(model, rdir)) as sp:
        lib.load_from_statepoint(sp)
        return {"core": cfg["id"], "kind": kind, "ring": ring, "weights": {str(t): w for t, w in weights.items()},
                "node": vtr.as_list(mg_constants(lib, centre), 0), "k": float(sp.keff.nominal_value),
                "mc": list(mc), "seed": seed}


def jobs(mode, only, smoke):
    mcfg = json.loads(mox.CONFIG_FILE.read_text())["configs"]
    vcfg = json.loads(vtr.CONFIG_FILE.read_text())["configs"]
    mc = SMOKE_MC if smoke else HS_MC
    if mode in ("refs", "all"):
        for fam, cfgs in (("m", mcfg), ("v", vcfg)):
            for cfg in cfgs:
                if only and cfg["id"] != only:
                    continue
                for t in range(len(cfg["types"])):
                    name = f"{cfg['id']}_t{t}"
                    seed = SEED + (0 if fam == "m" else 1000) + 10 * int(cfg["id"][1:]) + t
                    state = mox.type_state(cfg, t) if fam == "m" else cfg["types"][t]
                    run = (mox_sweep if fam == "m" else vtr_sweep).run_lattice
                    out = (mox_sweep.OUT_DIR / "fullcore_refs_hs") if fam == "m" else (vtr_sweep.OUT_DIR / "refs_hs")
                    yield out / f"{name}.json", (lambda r=run, s=state, sd=seed, n=name:
                                                 r(s, seed=sd, rdir=RUNS_DIR / "fullcore_refs" / n, **mc))
    if mode in ("interior", "all"):
        smc = (3000, 20, 5) if smoke else vtr.SUPERCELL_MC
        for cfg in vcfg:
            if len(cfg["types"]) == 1 or (only and cfg["id"] != only):
                continue
            for n, ((kind, ring), w) in enumerate(neighbour_weights(cfg).items()):
                seed = SEED + 2000 + 10 * int(cfg["id"][1:]) + n
                name = f"{cfg['id']}_{kind}{ring}"
                yield vtr_sweep.OUT_DIR / "interior_nb" / f"{name}.json", (
                    lambda c=cfg, k=kind, r=ring, ww=w, sd=seed, nm=name:
                    run_interior(c, k, r, ww, smc, sd, RUNS_DIR / "fullcore_refs" / f"sc_{nm}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["refs", "interior", "all", "list"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny statistics; prints, writes no result JSON")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.mode == "list":
        for path, _ in jobs("all", a.only, False):
            print(path.relative_to(path.parents[3]))
        for cfg in json.loads(vtr.CONFIG_FILE.read_text())["configs"][1:]:
            print(cfg["id"], {f"{k}{r}": {t: round(x, 3) for t, x in w.items()} for (k, r), w in neighbour_weights(cfg).items()})
        return
    _set_xs()
    failed = 0
    for path, fn in jobs(a.mode, a.only, a.smoke):
        if path.exists() and not a.smoke:
            print(f"{path.stem} exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            res = fn()
        except Exception as e:                      # keep going; a non-zero exit code reports it
            failed += 1
            print(f"{path.stem} FAILED: {e!r}", flush=True)
            continue
        if not a.smoke:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res))
        k = res["k_inf"] if "k_inf" in res else res["k"]
        print(f"{path.stem}{' smoke' if a.smoke else ''}: k={k:.5f} {time.perf_counter()-t0:.0f}s", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
