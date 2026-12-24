"""Multigroup (6-group) homogenised constants of a sodium-cooled fast-reactor (SFR) pin-cell lattice.

Fast-reactor core pilot, step 1. Same MOX / HT9 / sodium pin cell and the same seven inputs as
run_sfr_pincell_sweep.py, but the constants are condensed to six groups (boundaries at 10 MeV * e^-n:
1.353 MeV, 498 keV, 183 keV, 67.4 keV, 9.12 keV) and the total cross section is tallied as well, so that the
core solver gets a balance-consistent removal:

    Sigma_r,g = Sigma_a,g + sum_{h != g} Sigma_s,g->h  -  (nuSigma_s,g->g - Sigma_s,g->g)

with out-scatter counted in EVENTS (plain scatter matrix) and the multiplicity of (n,xn) kept only where the
neutrons appear (the nu-scatter in-scatter source, and the in-group excess subtracted above). Rejected forms,
checked against the Monte Carlo k_inf: Sigma_t - nuSigma_s,gg (a small difference of two large, separately
estimated tallies in a fast spectrum: +800..+3,600 pcm), and Sigma_a + nu-weighted out-scatter (counts the
(n,2n) excess twice: about -280 pcm). The scattering matrices are tallied WITHOUT OpenMC's default P0 transport
correction, which lowers the diagonal.
An infinite lattice of identical pins is also the infinite lattice of a pin assembly without ducts, so the
pin cell is the lattice calculation for the core pilot.

Modes (all resumable per shard; OpenMC is serial here, parallelise with --shard i/N):
    sweep   LHS training/test set               -> data/processed/sfr_mg/sweep.shard{i}.csv
    noise   repeat-seed runs at three states     -> data/processed/sfr_mg/noise.shard{i}.csv

    python 04_sfr_gen_iv/run_sfr_mg_sweep.py sweep --shard 0/4
    python 04_sfr_gen_iv/run_sfr_mg_sweep.py noise --shard 0/2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from openmc_api import mgxs, openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import latin_hypercube
from run_sfr_pincell_sweep import build_sfr_materials

GROUP_EDGES_EV = [0.0, 9.1188e3, 6.7379e4, 1.8316e5, 4.9787e5, 1.3534e6, 2.0e7]
G = len(GROUP_EDGES_EV) - 1          # group 0 = highest energy (OpenMC ordering)
MG_TYPES = ["total", "transport", "absorption", "nu-fission", "fission", "nu-scatter matrix", "scatter matrix", "chi"]
OUT_DIR = PROCESSED_DATA_DIR / "sfr_mg"
INPUTS = ["pu_fraction", "fuel_temperature_K", "sodium_density_g_cm3", "coolant_temperature_K",
          "fuel_radius_cm", "cladding_thickness_cm", "pin_pitch_cm"]
RANGES = {"pu_fraction": (0.15, 0.30), "fuel_temperature_K": (600.0, 1500.0),
          "sodium_density_g_cm3": (0.75, 0.95), "coolant_temperature_K": (600.0, 900.0),
          "fuel_radius_cm": (0.28, 0.35), "cladding_thickness_cm": (0.035, 0.055),
          "pin_pitch_cm": (0.86, 1.05)}
TRAIN_MC = dict(particles=6000, batches=40, inactive=10)
NOISE_STATES = {"lo": dict(pu_fraction=0.17, fuel_temperature_K=800.0, sodium_density_g_cm3=0.90,
                           coolant_temperature_K=650.0, fuel_radius_cm=0.30, cladding_thickness_cm=0.040,
                           pin_pitch_cm=0.90),
                "mid": {k: 0.5 * (a + b) for k, (a, b) in RANGES.items()},
                "hi": dict(pu_fraction=0.28, fuel_temperature_K=1300.0, sodium_density_g_cm3=0.80,
                           coolant_temperature_K=850.0, fuel_radius_cm=0.33, cladding_thickness_cm=0.050,
                           pin_pitch_cm=1.00)}
N_REPEAT = 6


def target_names():
    names = []
    for f in ("D", "Sr", "nuSf", "Sf", "chi"):
        names += [f"{f}{g}" for g in range(G)]
    names += [f"S{g}_{h}" for g in range(G) for h in range(G) if h != g]
    return names


# lives here (an importable module) so surrogate pipelines that use it can be unpickled anywhere
def phys_features(X):
    """Homogenised constants are volume-weighted: features linear in the region volume fractions."""
    pu, tf, rho, tc, r, c, p = np.asarray(X, float).T          # INPUTS order
    vf = np.pi * r ** 2 / p ** 2
    vc = np.pi * ((r + c) ** 2 - r ** 2) / p ** 2
    vn = 1.0 - np.pi * (r + c) ** 2 / p ** 2
    return np.column_stack([vf, vf * pu, vc, vn * rho, np.sqrt(tf), tc, pu, p])


def mg_library(geometry, domain_type, domains):
    lib = mgxs.Library(geometry)
    lib.energy_groups = mgxs.EnergyGroups(GROUP_EDGES_EV)
    lib.mgxs_types = MG_TYPES
    lib.domain_type = domain_type
    lib.domains = domains
    lib.by_nuclide = False
    lib.correction = None     # uncorrected P0 matrix: removal = Sigma_t - nuSigma_s,gg is then balance-consistent
    lib.build_library()
    return lib


def mg_constants(lib, domain):
    """Arrays over the domain's bins: D, St, Sa, nuSf, Sf, chi (nbins, G) and S (nbins, G, G)."""
    def arr(t):
        return np.nan_to_num(np.asarray(lib.get_mgxs(domain, t).get_xs(), dtype=float))
    tr = arr("transport").reshape(-1, G)
    S = arr("nu-scatter matrix").reshape(-1, G, G)
    S0 = arr("scatter matrix").reshape(-1, G, G)
    Sa = arr("absorption").reshape(-1, G)
    eye = np.eye(G, dtype=bool)
    xn = S[:, eye] - S0[:, eye]                                   # in-group (n,xn) excess, >= 0
    xo = ((S - S0) * ~eye).sum(axis=2)                            # out-of-group (n,xn) excess (diagnostic)
    Sr = Sa + (S0 * ~eye).sum(axis=2) - xn
    out = {"D": 1.0 / (3.0 * np.clip(tr, 1e-30, None)), "St": arr("total").reshape(-1, G), "Sr": Sr, "xn": xn, "xo": xo,
           "Sa": arr("absorption").reshape(-1, G), "nuSf": arr("nu-fission").reshape(-1, G),
           "Sf": arr("fission").reshape(-1, G), "chi": arr("chi").reshape(-1, G),
           "S": S}
    return out


def flat_row(c, b=0):
    row = {}
    for f in ("D", "St", "Sr", "xn", "xo", "Sa", "nuSf", "Sf", "chi"):
        for g in range(G):
            row[f"{f}{g}"] = float(c[f][b, g])
    for g in range(G):
        for h in range(G):
            row[f"S{g}_{h}"] = float(c["S"][b, g, h])
    return row


def node_from_row(row):
    """Constants dict for diffusion_mg from a flat row (dict or pandas Series)."""
    v = lambda f: np.array([float(row[f"{f}{g}"]) for g in range(G)])
    return {"D": v("D"), "Sr": v("Sr"), "nuSf": v("nuSf"), "Sf": v("Sf"), "chi": v("chi"),
            "S": np.array([[float(row.get(f"S{g}_{h}", 0.0)) for h in range(G)] for g in range(G)])}  # diagonal unused


def build_pin_model(state, particles, batches, inactive, seed):
    fuel, clad, cool = build_sfr_materials(state["pu_fraction"], state["fuel_temperature_K"],
                                           state["sodium_density_g_cm3"], state["coolant_temperature_K"])
    r_f = state["fuel_radius_cm"]
    r_c = r_f + state["cladding_thickness_cm"]
    half = state["pin_pitch_cm"] / 2.0
    rf, rc = openmc.ZCylinder(r=r_f), openmc.ZCylinder(r=r_c)
    planes = [openmc.XPlane(-half, boundary_type="reflective"), openmc.XPlane(half, boundary_type="reflective"),
              openmc.YPlane(-half, boundary_type="reflective"), openmc.YPlane(half, boundary_type="reflective"),
              openmc.ZPlane(-0.5, boundary_type="reflective"), openmc.ZPlane(0.5, boundary_type="reflective")]
    box = +planes[0] & -planes[1] & +planes[2] & -planes[3] & +planes[4] & -planes[5]
    root = openmc.Universe(cells=[openmc.Cell(fill=fuel, region=-rf & +planes[4] & -planes[5]),
                                  openmc.Cell(fill=clad, region=+rf & -rc & +planes[4] & -planes[5]),
                                  openmc.Cell(fill=cool, region=+rc & box)])
    geometry = openmc.Geometry(root)
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles, settings.batches, settings.inactive, settings.seed = particles, batches, inactive, seed
    settings.temperature = {"method": "interpolation"}
    settings.source = openmc.IndependentSource(space=openmc.stats.Box([-half, -half, -0.5], [half, half, 0.5]),
                                               constraints={"fissionable": True})
    lib = mg_library(geometry, "universe", [root])
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    return model, lib, root


def run_lattice(state, particles, batches, inactive, seed, rdir):
    model, lib, root = build_pin_model(state, particles, batches, inactive, seed)
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp_path = model.run(cwd=str(rdir), output=False)
    el = time.perf_counter() - t0
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        row = flat_row(mg_constants(lib, root))
        row["k_inf"], row["k_inf_std"] = float(sp.keff.nominal_value), float(sp.keff.std_dev)
    for p in rdir.glob("*.h5"):
        if p.name.startswith(("statepoint", "summary")):
            p.unlink()
    row.update({**state, "particles": particles, "batches": batches, "inactive": inactive, "seed": seed,
                "openmc_elapsed_seconds": el})
    return row


def _set_xs():
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["sweep", "noise", "smoke"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--tag", default="", help="data-set tag, e.g. _v3: files {mode}{tag}.shard*.csv, distinct case ids/seeds")
    ap.add_argument("--mc-scale", type=int, default=1, help="multiply TRAIN_MC particles (4 -> 24000 x 40)")
    a = ap.parse_args()
    mc = {**TRAIN_MC, "particles": TRAIN_MC["particles"] * a.mc_scale}
    ensure_project_dirs(); _set_xs(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    si, sn = (int(x) for x in a.shard.split("/"))

    if a.mode == "smoke":
        row = run_lattice(NOISE_STATES["mid"], 1000, 12, 4, 1, RUNS_DIR / "sfr_mg" / "smoke")
        node = node_from_row(row)
        import diffusion_mg as dmg
        print(f"smoke: k_inf MC {row['k_inf']:.5f} +- {row['k_inf_std']*1e5:.0f} pcm, from constants "
              f"{dmg.kinf(node):.5f}, {row['openmc_elapsed_seconds']:.0f} s")
        print("chi", node["chi"].round(4), "\nD", node["D"].round(3), "\nSr", node["Sr"].round(5))
        print("S\n", node["S"].round(5))
        return

    if a.mode == "sweep":
        jobs = [(f"sfrmg{a.tag}_{i+1:04d}", s, a.seed + 1000 + i) for i, s in enumerate(latin_hypercube(a.n_cases, RANGES, a.seed))]
    else:
        jobs = [(f"noise{a.tag}_{tag}_{r}", st, (190000 if a.tag else 90000) + 100 * j + r) for j, (tag, st) in enumerate(NOISE_STATES.items())
                for r in range(N_REPEAT)]
    out = OUT_DIR / f"{a.mode}{a.tag}.shard{si}.csv"
    done = set(pd.read_csv(out).case_id) if out.exists() else set()
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    for idx, (cid, st, seed) in enumerate(jobs):
        if idx % sn != si or cid in done:
            continue
        t0 = time.perf_counter()
        try:
            row = run_lattice(st, seed=seed, rdir=RUNS_DIR / "sfr_mg" / cid, **mc)
        except Exception as e:
            print(f"{cid} FAILED: {e!r}", flush=True)
            continue
        row["case_id"] = cid
        if a.mode == "noise":
            row["state_tag"] = cid.split("_")[-2]
        row["mc_particles"], row["mc_batches"], row["mc_inactive"] = mc["particles"], mc["batches"], mc["inactive"]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{cid}: k_inf={row['k_inf']:.5f} +-{row['k_inf_std']*1e5:.0f} pcm  {time.perf_counter()-t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
