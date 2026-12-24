"""VTR-type hexagonal fuel assembly: six-group constants for the hexagonal core study (SFR paper, VTR extension).

Lattice calculation for the hexagonal cores: one 217-pin metallic-fuel assembly of the Versatile Test Reactor,
explicit pins (U-Pu-Zr slug, sodium bond, HT9 clad, wire wrap smeared into the coolant), HT9 duct and the
inter-assembly sodium gap, in an infinite hexagonal lattice (reflective hexagonal boundary, reflective z, 2-D).
Constants are homogenised over the whole assembly cell, in the same six groups and with the same balance-consistent
removal as the square MOX study (mg_library / mg_constants from run_sfr_mg_sweep.py).

Design data (paper/sfr/vtr_design_data.md, all "as modeled" = full power, irradiated):
    [A] Heidet & Fei, ANL-VTR-43 Rev. 2 (2022), Tables 1, 2, 4.   [B] Heidet & Roglans-Ribas, NSE 196 (2022).
    fuel U-20Pu-10Zr, 15.77 g/cm3 fabricated, 11.12 g/cm3 smeared over the clad ID as modeled; U 5 at.% U-235;
    Pu wt% 0.10/68.70/26.40/3.40/1.40 (238..242); rod OD 6.282 mm, clad 0.503 mm, pitch 7.432 mm, wire 1.100 mm;
    assembly pitch 12.076 cm, duct 11.757 / 11.154 cm flat-to-flat; HT9 7.683 g/cm3.
    HT9 composition: the VTR's own is unpublished ([A] ref. 14); a public heat analysis is used instead
    (INL NSUF sample library record 4833).

Seven inputs (Latin hypercube) about the ANL nominal state:
    pu_fraction          Pu weight fraction of the alloy (Zr fixed at 10 wt %, U takes the rest)    nominal 0.20
    fuel_temperature_K                                                                              nominal 873
    sodium_density_g_cm3 coolant and bond                                    nominal 0.852 (425 C, Fink-Leibowitz)
    structure_temperature_K  clad, duct, wire, coolant, bond                                       nominal 723
    smear_fraction       slug area / clad-ID area; density 11.12 / f keeps the as-modeled fuel mass   nominal 1.00
    pu_fissile_quality   (Pu239 + Pu241) / Pu by weight; fissile and fertile parts scaled          nominal 0.721
    pitch_to_diameter    pin pitch fixed by the duct (7.432 mm); rod OD = pitch / (P/D), clad 0.503 mm  nominal 1.183

Modes (resumable per shard; serial OpenMC, parallelise with --shard i/N):
    smoke   nominal state, short run, timing and k_inf from constants
    plot    geometry slice -> figures/vtr_assembly_geometry.png
    sweep   LHS set              -> data/processed/vtr/sweep{tag}.shard{i}.csv
    noise   repeat-seed runs at three states -> data/processed/vtr/noise{tag}.shard{i}.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from openmc_api import openmc  # noqa: E402
from project_config import FIGURE_DIR, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import latin_hypercube
from run_sfr_mg_sweep import _set_xs, flat_row, mg_constants, mg_library, node_from_row

SQ3 = np.sqrt(3.0)
OUT_DIR = PROCESSED_DATA_DIR / "vtr"

# ---- ANL "as modeled" design values ([A] Table 2) ----
N_RINGS = 9                       # 1 + 3*8*9 = 217 pins
PIN_PITCH = 0.7432                # cm
CLAD_T = 0.0503                   # cm
WIRE_D_NOM = 0.1100               # cm; wire-to-gap clearance kept at its nominal value when P/D changes
ROD_OD_NOM = 0.6282               # cm
ASSEMBLY_PITCH = 12.076           # cm flat-to-flat (duct outer 11.757 + gap 0.318)
DUCT_OUT_F2F = 11.757
DUCT_IN_F2F = 11.154
FUEL_RHO_AS_MODELED = 11.12       # g/cm3, smeared over the clad inner diameter
HT9_RHO = 7.683
U235_AT = 0.05
ZR_WT = 0.10
PU_VECTOR_WT = {"Pu238": 0.0010, "Pu239": 0.6870, "Pu240": 0.2640, "Pu241": 0.0340, "Pu242": 0.0140}
PU_Q_NOM = PU_VECTOR_WT["Pu239"] + PU_VECTOR_WT["Pu241"]
# HT9 heat analysis, wt % (INL NSUF sample record 4833); Fe balance
HT9_WT = {"Cr": 12.2, "Mo": 1.1, "Ni": 0.57, "W": 0.51, "Mn": 0.32, "V": 0.30, "Si": 0.29, "C": 0.21}

INPUTS = ["pu_fraction", "fuel_temperature_K", "sodium_density_g_cm3", "structure_temperature_K",
          "smear_fraction", "pu_fissile_quality", "pitch_to_diameter"]
RANGES = {"pu_fraction": (0.15, 0.25), "fuel_temperature_K": (600.0, 1200.0),
          "sodium_density_g_cm3": (0.75, 0.90), "structure_temperature_K": (600.0, 900.0),
          "smear_fraction": (0.75, 1.00), "pu_fissile_quality": (0.60, 0.75), "pitch_to_diameter": (1.15, 1.22)}
NOMINAL = {"pu_fraction": 0.20, "fuel_temperature_K": 873.0, "sodium_density_g_cm3": 0.852,
           "structure_temperature_K": 723.0, "smear_fraction": 1.00, "pu_fissile_quality": PU_Q_NOM,
           "pitch_to_diameter": PIN_PITCH / ROD_OD_NOM}
TRAIN_MC = dict(particles=6000, batches=40, inactive=10)
NOISE_STATES = {"lo": dict(pu_fraction=0.17, fuel_temperature_K=700.0, sodium_density_g_cm3=0.88,
                           structure_temperature_K=650.0, smear_fraction=0.80, pu_fissile_quality=0.64,
                           pitch_to_diameter=1.16),
                "mid": {k: 0.5 * (a + b) for k, (a, b) in RANGES.items()},
                "hi": dict(pu_fraction=0.24, fuel_temperature_K=1100.0, sodium_density_g_cm3=0.78,
                           structure_temperature_K=850.0, smear_fraction=0.97, pu_fissile_quality=0.73,
                           pitch_to_diameter=1.21)}
N_REPEAT = 6



def phys_features(X):
    """Physics features for the quad_phys surrogate (VTR family), INPUTS order: assembly-homogenised constants are
    volume weighted, so features linear in the region fractions. Fuel mass per assembly does not depend on the smear
    fraction (density 11.12 / f), only on the clad inner radius; the slug area does."""
    pu, tf, rho, ts, sf, q, pd = np.asarray(X, float).T
    A = SQ3 / 2.0 * ASSEMBLY_PITCH ** 2
    n = 1 + 3 * N_RINGS * (N_RINGS - 1)
    r_co = PIN_PITCH / pd / 2.0
    r_ci = r_co - CLAD_T
    wire = WIRE_D_NOM + ROD_OD_NOM - 2.0 * r_co
    m_fuel = n * np.pi * r_ci ** 2 / A
    v_steel = (n * np.pi * (r_co ** 2 - r_ci ** 2) + n * np.pi / 4.0 * wire ** 2
               + SQ3 / 2.0 * (DUCT_OUT_F2F ** 2 - DUCT_IN_F2F ** 2)) / A
    v_na = 1.0 - m_fuel * sf - v_steel
    return np.column_stack([m_fuel, m_fuel * pu, m_fuel * pu * q, v_steel, v_na * rho, np.sqrt(tf), ts, sf])

def pu_vector(q):
    """Pu weight fractions with fissile quality q: fissile (239, 241) and the rest scaled, shapes kept."""
    fis = {k: v for k, v in PU_VECTOR_WT.items() if k in ("Pu239", "Pu241")}
    rest = {k: v for k, v in PU_VECTOR_WT.items() if k not in fis}
    out = {k: v * q / PU_Q_NOM for k, v in fis.items()}
    out.update({k: v * (1.0 - q) / (1.0 - PU_Q_NOM) for k, v in rest.items()})
    return out


def build_materials(state):
    pu = state["pu_fraction"]
    u_wt = 1.0 - ZR_WT - pu
    m235, m238 = openmc.data.atomic_mass("U235"), openmc.data.atomic_mass("U238")
    w235 = U235_AT * m235 / (U235_AT * m235 + (1.0 - U235_AT) * m238)
    fuel = openmc.Material(name="U-Pu-Zr")
    fuel.add_nuclide("U235", u_wt * w235, "wo")
    fuel.add_nuclide("U238", u_wt * (1.0 - w235), "wo")
    for iso, fr in pu_vector(state["pu_fissile_quality"]).items():
        fuel.add_nuclide(iso, pu * fr, "wo")
    fuel.add_element("Zr", ZR_WT, "wo")
    fuel.set_density("g/cm3", FUEL_RHO_AS_MODELED / state["smear_fraction"])
    fuel.temperature = state["fuel_temperature_K"]

    ts = state["structure_temperature_K"]
    ht9 = openmc.Material(name="HT9")
    for el, w in HT9_WT.items():
        ht9.add_element(el, w / 100.0, "wo")
    ht9.add_element("Fe", 1.0 - sum(HT9_WT.values()) / 100.0, "wo")
    ht9.set_density("g/cm3", HT9_RHO)
    ht9.temperature = ts

    na = openmc.Material(name="sodium")
    na.add_element("Na", 1.0)
    na.set_density("g/cm3", state["sodium_density_g_cm3"])
    na.temperature = ts
    bond = na.clone()
    bond.name = "bond sodium"
    return fuel, ht9, na, bond


def pin_geometry(state):
    rod_od = PIN_PITCH / state["pitch_to_diameter"]
    r_co = rod_od / 2.0
    r_ci = r_co - CLAD_T
    r_slug = r_ci * np.sqrt(state["smear_fraction"])
    wire_d = WIRE_D_NOM + (PIN_PITCH - rod_od) - (PIN_PITCH - ROD_OD_NOM)   # keeps the nominal clearance
    return r_slug, r_ci, r_co, wire_d


def assembly_universe(state, tag=""):
    """One VTR fuel assembly (pins, duct, inter-assembly sodium) as an infinite universe: the duct-outer region is
    gap sodium, so a hexagonal lattice cell of pitch ASSEMBLY_PITCH clips it to the assembly cell. Used by the
    lattice model below and by the full-core model (run_vtr_cores.py)."""
    fuel, ht9, na, bond = build_materials(state)
    for m in (fuel, ht9, na, bond):
        m.name = f"{tag}{m.name}"
    r_slug, r_ci, r_co, wire_d = pin_geometry(state)
    cell_area = SQ3 / 2.0 * PIN_PITCH ** 2
    f_wire = (np.pi / 4.0 * wire_d ** 2) / (cell_area - np.pi * r_co ** 2)   # wire inside the pin's coolant
    cool = openmc.Material.mix_materials([na, ht9], [1.0 - f_wire, f_wire], "vo", name=f"{tag}coolant+wire")
    cool.temperature = state["structure_temperature_K"]

    s_slug, s_ci, s_co = openmc.ZCylinder(r=r_slug), openmc.ZCylinder(r=r_ci), openmc.ZCylinder(r=r_co)
    pin_cells = [openmc.Cell(fill=fuel, region=-s_slug)]
    if state["smear_fraction"] < 0.9999:
        pin_cells.append(openmc.Cell(fill=bond, region=+s_slug & -s_ci))
        clad_region = +s_ci & -s_co
    else:
        clad_region = +s_slug & -s_co                 # slug fills the clad inner diameter
    pin_cells += [openmc.Cell(fill=ht9, region=clad_region), openmc.Cell(fill=cool, region=+s_co)]
    pin = openmc.Universe(cells=pin_cells)
    outer = openmc.Universe(cells=[openmc.Cell(fill=na)])

    lat = openmc.HexLattice()
    lat.orientation = "y"
    lat.center = (0.0, 0.0)
    lat.pitch = (PIN_PITCH,)
    lat.universes = [[pin] * (6 * r if r else 1) for r in range(N_RINGS - 1, -1, -1)]
    lat.outer = outer

    duct_in = openmc.model.HexagonalPrism(edge_length=DUCT_IN_F2F / SQ3, orientation="y")
    duct_out = openmc.model.HexagonalPrism(edge_length=DUCT_OUT_F2F / SQ3, orientation="y")
    return openmc.Universe(name=f"{tag}assembly", cells=[openmc.Cell(fill=lat, region=-duct_in),
                                                       openmc.Cell(fill=ht9, region=+duct_in & -duct_out),
                                                       openmc.Cell(fill=na, region=+duct_out)])


def build_assembly_model(state, particles, batches, inactive, seed):
    zlo = openmc.ZPlane(-0.5, boundary_type="reflective")
    zhi = openmc.ZPlane(0.5, boundary_type="reflective")
    boundary = openmc.model.HexagonalPrism(edge_length=ASSEMBLY_PITCH / SQ3, orientation="y",
                                           boundary_type="reflective")
    root = openmc.Universe(cells=[openmc.Cell(fill=assembly_universe(state), region=-boundary & +zlo & -zhi)])
    geometry = openmc.Geometry(root)
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles, settings.batches, settings.inactive, settings.seed = particles, batches, inactive, seed
    settings.temperature = {"method": "interpolation"}
    h = DUCT_IN_F2F / 2.0
    settings.source = openmc.IndependentSource(space=openmc.stats.Box([-h, -h, -0.5], [h, h, 0.5]),
                                               constraints={"fissionable": True})
    lib = mg_library(geometry, "universe", [root])
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    return model, lib, root


def check_fit(state):
    """Outer pins (with wire) must sit inside the duct: flat-to-flat of the bundle vs the duct inner F2F."""
    _, _, r_co, wire_d = pin_geometry(state)
    bundle = 2 * (N_RINGS - 1) * PIN_PITCH * SQ3 / 2.0 + 2 * r_co + 2 * wire_d
    return bundle, DUCT_IN_F2F


def volume_fractions(state):
    r_slug, r_ci, r_co, wire_d = pin_geometry(state)
    A = SQ3 / 2.0 * ASSEMBLY_PITCH ** 2
    n = 1 + 3 * N_RINGS * (N_RINGS - 1)
    fuel = n * np.pi * r_slug ** 2
    steel = n * np.pi * (r_co ** 2 - r_ci ** 2) + n * np.pi / 4 * wire_d ** 2 + SQ3 / 2.0 * (DUCT_OUT_F2F ** 2 - DUCT_IN_F2F ** 2)
    return {"fuel": fuel / A, "HT9": steel / A, "Na+bond": 1.0 - (fuel + steel) / A, "pins": n}


def run_executable(model, rdir, plot=False):
    """Export model.xml and call the openmc executable directly. model.run()/plot_geometry() first import
    openmc.lib (the shared library in the Python package), which a Homebrew fmt upgrade broke on this machine;
    the executable does not need it. Same transport either way."""
    rdir = Path(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    model.export_to_model_xml(str(rdir / "model.xml"))
    if plot:
        openmc.plot_geometry(output=False, cwd=str(rdir))
        return None
    openmc.run(output=False, cwd=str(rdir))
    return rdir / f"statepoint.{model.settings.batches}.h5"


def run_lattice(state, particles, batches, inactive, seed, rdir):
    model, lib, root = build_assembly_model(state, particles, batches, inactive, seed)
    t0 = time.perf_counter()
    sp_path = run_executable(model, rdir)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["smoke", "plot", "sweep", "noise"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-cases", type=int, default=480)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mc-scale", type=int, default=1)
    ap.add_argument("--particles", type=int, default=1000, help="smoke only")
    ap.add_argument("--batches", type=int, default=12, help="smoke only")
    a = ap.parse_args()
    ensure_project_dirs(); _set_xs(); OUT_DIR.mkdir(parents=True, exist_ok=True)

    if a.mode in ("smoke", "plot"):
        for nm, st in (("nominal", NOMINAL), *NOISE_STATES.items()):
            b, d = check_fit(st)
            vf = volume_fractions(st)
            print(f"{nm:8s} bundle {b:.3f} cm vs duct {d:.3f} cm; fuel {vf['fuel']:.4f} HT9 {vf['HT9']:.4f} "
                  f"Na {vf['Na+bond']:.4f} ({vf['pins']} pins)")
    if a.mode == "plot":
        model, _, _ = build_assembly_model(NOMINAL, 100, 3, 1, 1)
        rdir = RUNS_DIR / "vtr" / "plot"
        rdir.mkdir(parents=True, exist_ok=True)
        for name, width, origin in (("full", 12.4, (0.0, 0.0, 0.0)), ("corner", 2.2, (0.0, 5.5, 0.0))):
            plot = openmc.Plot(name=f"vtr_{name}")
            plot.basis, plot.origin, plot.width, plot.pixels = "xy", origin, (width, width), (1200, 1200)
            plot.color_by = "material"
            plot.filename = f"vtr_assembly_{name}"
            model.plots.append(plot)
        run_executable(model, rdir, plot=True)
        for name in ("full", "corner"):
            src = rdir / f"vtr_assembly_{name}.png"
            if src.exists():
                (FIGURE_DIR / f"vtr_assembly_geometry_{name}.png").write_bytes(src.read_bytes())
                print("wrote", FIGURE_DIR / f"vtr_assembly_geometry_{name}.png")
        return
    if a.mode == "smoke":
        import diffusion_mg as dmg
        row = run_lattice(NOMINAL, a.particles, a.batches, 4, 1, RUNS_DIR / "vtr" / "smoke")
        node = node_from_row(row)
        print(f"smoke: k_inf MC {row['k_inf']:.5f} +- {row['k_inf_std']*1e5:.0f} pcm, from constants "
              f"{dmg.kinf(node):.5f}; {row['openmc_elapsed_seconds']:.0f} s for {a.particles} x {a.batches}")
        print("chi", node["chi"].round(4), "\nD", node["D"].round(3), "\nSr", node["Sr"].round(5),
              "\nnuSf", node["nuSf"].round(5))
        return

    si, sn = (int(x) for x in a.shard.split("/"))
    mc = {**TRAIN_MC, "particles": TRAIN_MC["particles"] * a.mc_scale}
    if a.mode == "sweep":
        jobs = [(f"vtr{a.tag}_{i+1:04d}", s, a.seed + 1000 + i)
                for i, s in enumerate(latin_hypercube(a.n_cases, RANGES, a.seed))]
    else:
        jobs = [(f"vtrnoise{a.tag}_{tag}_{r}", st, 290000 + 100 * j + r)
                for j, (tag, st) in enumerate(NOISE_STATES.items()) for r in range(N_REPEAT)]
    out = OUT_DIR / f"{a.mode}{a.tag}.shard{si}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["case_id"] for r in rows}
    for idx, (cid, st, seed) in enumerate(jobs):
        if idx % sn != si or cid in done:
            continue
        t0 = time.perf_counter()
        try:
            row = run_lattice(st, seed=seed, rdir=RUNS_DIR / "vtr" / cid, **mc)
        except Exception as e:                       # keep the shard going; the case is retried on resume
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
