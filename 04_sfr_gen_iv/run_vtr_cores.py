"""VTR full cores (ANL CD-1 reference layout) for the hexagonal six-group two-step pipeline.

Layout. ANL-VTR-43 Rev. 2, Fig. 2 (CD-1 reference core): 66 driver fuel, 6 control, 3 safety, 5 instrumented and
5 non-instrumented test locations, 114 reflector and 114 shield assemblies (313). Transcribed by sampling the colour
at every lattice point of the published figure; the counts per type reproduce ANL's legend exactly, and the fuel
per ring (6+6 / 18 / 12 / 24) reproduces ANL's fuel-management rows (12 / 18 / 12 / 24 assemblies, Fig. 7).
Axial coordinates (i, j): neighbours at 0 and 60 degrees, i.e. OpenMC HexLattice orientation "x" indices (x, alpha).
The same keys are used by diffusion_hex (its frame is rotated by 30 degrees; adjacency is identical).

2-D, reflective z, as-modeled ANL state. Fuel assemblies explicit (run_vtr_assembly_sweep.assembly_universe:
217 pins, duct, gap). Non-fuel assemblies homogenised with ANL Table 4 volume fractions (HT9 at 7.8 g/cm3,
the fabricated density, which Table 4 fits for the FUEL region; whether it also applies to the non-fuel rows is our reading, not
stated by ANL. With the as-modeled 7.683 g/cm3 k_eff would be ~75 pcm lower and no error term changes by more than 3 pcm;
sodium at the operating density):
    reflector R          Na 20.000 %  HT9 80.000 %
    shield H             Na 20.423 %  HT9 28.247 %  B4C 40.933 % (natural B, 2.52 g/cm3: assumed, not given by ANL)
    test I, N            Na 90.500 %  HT9  9.483 %   (ANL models test locations as sodium-filled ducts)
    control C, safety S  Na 70.000 %  HT9 30.000 %   ("empty CR": rods withdrawn above the plane)
Outside the 313 assemblies: void, vacuum boundary.

Per core:
  * direct MC: k_eff, fission per fuel assembly, constants homogenised per assembly (distribcell MGXS);
  * reference lattice constants per fuel type (infinite assembly lattice, higher statistics than training);
  * classical non-fuel constants from two cylindrical supercells:
      - interior: one test / control assembly (equal-area cylinder) inside two rings of homogenised fuel, reflective;
      - radial:   the fuelled zone (equal area of the 85 inner positions, homogenised periphery fuel), then one
                  annulus per (type, ring) of reflector and shield in ring order, vacuum outside.

Fuel types are assigned by ANL fuel-management group (ring 1-2: 3-cycle, ring 3: 4-cycle, ring 4: 5-cycle,
ring 5: 6-cycle). Configurations are written to data/processed/vtr/core_configs.json before any run.
    v01  ANL nominal everywhere (one fuel type)
    v02  by group, physically ordered (hotter, lower-density sodium inside; outer group less swollen)
    v03  by group, drawn inside the training box (seed 20261224)

    python 04_sfr_gen_iv/run_vtr_cores.py generate
    python 04_sfr_gen_iv/run_vtr_cores.py run [--only v01] [--smoke]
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
from project_config import RUNS_DIR, ensure_project_dirs
from openmc_api import mgxs, openmc  # noqa: E402

from run_sfr_mg_sweep import G, GROUP_EDGES_EV, MG_TYPES, _set_xs, mg_constants, mg_library
from run_vtr_assembly_sweep import (ASSEMBLY_PITCH, NOMINAL, OUT_DIR, RANGES, SQ3, assembly_universe,
                                    build_materials, run_executable, run_lattice, volume_fractions)

CORE_DIR = OUT_DIR / "cores"
CONFIG_FILE = OUT_DIR / "core_configs.json"
GEN_SEED = 20261224

# ANL-VTR-43 Rev. 2, Fig. 2: rows j = 10 .. -10, first i of the row, then the types along +i.
# F fuel, C control, S safety, I instrumented test, N non-instrumented test, R reflector, H shield.
LAYOUT_ROWS = """
 10  -8 HHHHHHH
  9  -9 HHHHHHHHHH
  8 -10 HHHHRRRRRHHHH
  7 -10 HHHRRRRRRRRHHH
  6 -10 HHRRRRRRRRRRRHH
  5 -10 HHRRRRFFFFRRRRHH
  4 -10 HHRRRFIFCFSFRRRHH
  3 -10 HHRRRFFFFFFFFRRRHH
  2 -10 HHRRRFCFIFIFCFRRRHH
  1  -9 HHRRFFFFFFFFFFRRHH
  0  -9 HHRRRSFNFNFNFNRRRHH
 -1  -8 HHRRFFFFFFFFFFRRHH
 -2  -8 HHRRRFCFIFIFCFRRRHH
 -3  -7 HHRRRFFFFFFFFRRRHH
 -4  -6 HHRRRFNFCFSFRRRHH
 -5  -5 HHRRRRFFFFRRRRHH
 -6  -4 HHRRRRRRRRRRRHH
 -7  -3 HHHRRRRRRRRHHH
 -8  -2 HHHHRRRRRHHHH
 -9   0 HHHHHHHHHH
-10   2 HHHHHHH
"""
ANL_COUNTS = {"F": 66, "C": 6, "S": 3, "I": 5, "N": 5, "R": 114, "H": 114}
NONFUEL_VF = {"R": {"Na": 0.20000, "HT9": 0.80000},
              "H": {"Na": 0.20423, "HT9": 0.28247, "B4C": 0.40933},
              "T": {"Na": 0.90500, "HT9": 0.09483},
              "C": {"Na": 0.70000, "HT9": 0.30000}}
KIND = {"R": "R", "H": "H", "I": "T", "N": "T", "C": "C", "S": "C"}
HT9_RHO_FAB = 7.80
B4C_RHO = 2.52
N_RINGS_CORE = 11
FUEL_GROUP_RINGS = {0: (1, 2), 1: (3,), 2: (4,), 3: (5,)}

LATTICE_MC = dict(particles=20000, batches=70, inactive=15)
CORE_MC = (200000, 550, 150)
SUPERCELL_MC = (50000, 120, 30)


def distribcell_library(geometry, cells):
    """mg_library with domain_type distribcell on lattice-filled cells. openmc.mgxs.Library only admits
    material-filled cells as distribcell domains (its validator), although the DistribcellFilter it builds works
    on any cell; the domains are therefore set directly. Same groups, types and (absent) correction as mg_library."""
    lib = mgxs.Library(geometry)
    lib.energy_groups = mgxs.EnergyGroups(GROUP_EDGES_EV)
    lib.mgxs_types = MG_TYPES
    lib.domain_type = "distribcell"
    lib._domains = list(cells)
    lib.by_nuclide = False
    lib.correction = None
    lib.build_library()
    return lib


def ring(i, j):
    return max(abs(i), abs(j), abs(i + j))


def layout():
    lay = {}
    for line in LAYOUT_ROWS.strip("\n").splitlines():
        j, i0, s = line.split()
        for k, ch in enumerate(s):
            lay[(int(i0) + k, int(j))] = ch
    counts = {t: sum(1 for v in lay.values() if v == t) for t in ANL_COUNTS}
    assert counts == ANL_COUNTS, counts
    return lay


def fuel_group(i, j):
    r = ring(i, j)
    return next(g for g, rs in FUEL_GROUP_RINGS.items() if r in rs)


def generate():
    rng = np.random.default_rng(GEN_SEED)
    nom = dict(NOMINAL)
    v02 = [dict(nom, fuel_temperature_K=1000.0, sodium_density_g_cm3=0.838, structure_temperature_K=750.0),
           dict(nom, fuel_temperature_K=950.0, sodium_density_g_cm3=0.845, structure_temperature_K=735.0),
           dict(nom, fuel_temperature_K=900.0, sodium_density_g_cm3=0.852, structure_temperature_K=720.0, smear_fraction=0.92),
           dict(nom, fuel_temperature_K=820.0, sodium_density_g_cm3=0.860, structure_temperature_K=705.0, smear_fraction=0.85)]
    shrink = {k: (lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)) for k, (lo, hi) in RANGES.items()}
    v03 = [{k: round(float(rng.uniform(*shrink[k])), 4) for k in RANGES} for _ in range(4)]
    return [{"id": "v01", "kind": "anl_nominal", "types": [nom], "group_type": [0, 0, 0, 0], "seed": 8101},
            {"id": "v02", "kind": "by_group_ordered", "types": v02, "group_type": [0, 1, 2, 3], "seed": 8102},
            {"id": "v03", "kind": "by_group_drawn", "types": v03, "group_type": [0, 1, 2, 3], "seed": 8103}]


def nonfuel_material(kind, na_density, temperature, name):
    vf = NONFUEL_VF[kind]
    _, ht9, na, _ = build_materials(dict(NOMINAL, sodium_density_g_cm3=na_density, structure_temperature_K=temperature))
    ht9.set_density("g/cm3", HT9_RHO_FAB)
    mats, fr = [na, ht9], [vf["Na"], vf["HT9"]]
    if "B4C" in vf:
        b4c = openmc.Material(name="B4C")
        b4c.add_element("B", 4.0)
        b4c.add_element("C", 1.0)
        b4c.set_density("g/cm3", B4C_RHO)
        mats.append(b4c)
        fr.append(vf["B4C"])
    void = 1.0 - sum(fr)                      # bond/fill gas remainder: left as a density reduction
    m = openmc.Material.mix_materials(mats, [f / (1.0 - void) for f in fr], "vo", name=name)
    m.set_density("g/cm3", m.get_mass_density() * (1.0 - void))
    m.temperature = temperature
    return m


def homogenised_fuel(state, name):
    """Volume-weighted homogenised fuel assembly (as-modeled fractions), for the supercells."""
    fuel, ht9, na, _ = build_materials(state)
    vf = volume_fractions(state)
    m = openmc.Material.mix_materials([fuel, ht9, na], [vf["fuel"], vf["HT9"], vf["Na+bond"]], "vo", name=name)
    m.temperature = state["fuel_temperature_K"]
    return m


def settings_for(seed, particles, batches, inactive, lo, hi):
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.particles, s.batches, s.inactive, s.seed = particles, batches, inactive, seed
    s.temperature = {"method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box(lo, hi), constraints={"fissionable": True})
    return s


def core_state_na_t(cfg):
    """Sodium density and structure temperature for the non-fuel assemblies: mean over the fuel types used."""
    ts = [cfg["types"][t] for t in sorted(set(cfg["group_type"]))]
    return float(np.mean([t["sodium_density_g_cm3"] for t in ts])), float(np.mean([t["structure_temperature_K"] for t in ts]))


def build_core(cfg, particles, batches, inactive):
    lay = layout()
    na_rho, t_struct = core_state_na_t(cfg)
    wrappers = {}                               # type key -> (wrapper cell, wrapper universe)
    for t in sorted(set(cfg["group_type"])):
        c = openmc.Cell(name=f"fuel{t}", fill=assembly_universe(cfg["types"][t], tag=f"t{t}_"))
        wrappers[f"F{t}"] = (c, openmc.Universe(cells=[c]))
    for kind in NONFUEL_VF:
        c = openmc.Cell(name=f"nf_{kind}", fill=nonfuel_material(kind, na_rho, t_struct, f"nf_{kind}"))
        wrappers[kind] = (c, openmc.Universe(cells=[c]))
    void_u = openmc.Universe(cells=[openmc.Cell(name="void")])

    lat = openmc.HexLattice()
    lat.orientation = "x"
    lat.center = (0.0, 0.0)
    lat.pitch = (ASSEMBLY_PITCH,)
    rings = [[void_u] * (6 * r if r else 1) for r in range(N_RINGS_CORE - 1, -1, -1)]
    lat.universes = rings
    for (i, j), ch in lay.items():
        key = f"F{cfg['group_type'][fuel_group(i, j)]}" if ch == "F" else KIND[ch]
        ri, pos = lat.get_universe_index((i, j))
        rings[ri][pos] = wrappers[key][1]
    lat.universes = rings
    lat.outer = void_u
    R_out = (N_RINGS_CORE + 0.5) * ASSEMBLY_PITCH
    cyl = openmc.ZCylinder(r=R_out, boundary_type="vacuum")
    z0, z1 = openmc.ZPlane(-0.5, boundary_type="reflective"), openmc.ZPlane(0.5, boundary_type="reflective")
    geometry = openmc.Geometry(openmc.Universe(cells=[openmc.Cell(fill=lat, region=-cyl & +z0 & -z1)]))
    geometry.determine_paths()

    domains = [wrappers[k][0] for k in sorted(wrappers)]
    lib = distribcell_library(geometry, domains)
    tallies = openmc.Tallies()
    for k in sorted(wrappers):
        if k.startswith("F"):
            tal = openmc.Tally(name=f"fission_{k}")
            tal.filters = [openmc.DistribcellFilter(wrappers[k][0])]
            tal.scores = ["fission"]
            tallies.append(tal)
    lib.add_to_tallies_file(tallies, merge=True)
    h = 6.0 * ASSEMBLY_PITCH
    settings = settings_for(cfg["seed"], particles, batches, inactive, [-h, -h, -0.5], [h, h, 0.5])
    emesh = openmc.RegularMesh()
    emesh.dimension, emesh.lower_left, emesh.upper_right = [16, 16], [-h, -h], [h, h]
    settings.entropy_mesh = emesh
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    # distribcell instance -> lattice position, from the cell paths ('...->l<id>(x,alpha)->...')
    instance_pos = {}
    for k, (c, _) in wrappers.items():
        pos = []
        for p in c.paths:
            seg = p.split(f"l{lat.id}(")[1].split(")")[0]
            pos.append(tuple(int(v) for v in seg.split(",")[:2]))
        instance_pos[k] = pos
    return model, lib, wrappers, instance_pos


def build_interior_supercell(kind, fuel_state, na_rho, t_struct, particles, batches, inactive, seed):
    A = SQ3 / 2.0 * ASSEMBLY_PITCH ** 2
    r0, r1 = np.sqrt(A / np.pi), np.sqrt(19 * A / np.pi)
    c0, c1 = openmc.ZCylinder(r=r0), openmc.ZCylinder(r=r1, boundary_type="reflective")
    z0, z1 = openmc.ZPlane(-0.5, boundary_type="reflective"), openmc.ZPlane(0.5, boundary_type="reflective")
    centre = openmc.Cell(name=f"sc_{kind}", fill=nonfuel_material(kind, na_rho, t_struct, f"sc_{kind}"), region=-c0 & +z0 & -z1)
    ring_c = openmc.Cell(fill=homogenised_fuel(fuel_state, "sc_fuel"), region=+c0 & -c1 & +z0 & -z1)
    geometry = openmc.Geometry(openmc.Universe(cells=[centre, ring_c]))
    lib = mg_library(geometry, "cell", [centre])
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    settings = settings_for(seed, particles, batches, inactive, [-r1, -r1, -0.5], [r1, r1, 0.5])
    return openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies), lib, centre


def radial_zones(lay):
    """(type, ring) annuli of reflector and shield in ring order, and the number of inner (fuelled-zone) positions."""
    inner = sum(1 for ch in lay.values() if ch not in ("R", "H"))
    zones = sorted({(ring(i, j), ch) for (i, j), ch in lay.items() if ch in ("R", "H")}, key=lambda z: (z[0], z[1] == "H"))
    counts = {z: sum(1 for (i, j), ch in lay.items() if (ring(i, j), ch) == z) for z in zones}
    return inner, zones, counts


def build_radial_supercell(fuel_state, na_rho, t_struct, particles, batches, inactive, seed):
    lay = layout()
    A = SQ3 / 2.0 * ASSEMBLY_PITCH ** 2
    inner, zones, counts = radial_zones(lay)
    z0, z1 = openmc.ZPlane(-0.5, boundary_type="reflective"), openmc.ZPlane(0.5, boundary_type="reflective")
    slab = +z0 & -z1
    area = inner * A
    r_prev = openmc.ZCylinder(r=np.sqrt(area / np.pi))
    cells = [openmc.Cell(fill=homogenised_fuel(fuel_state, "rad_fuel"), region=-r_prev & slab)]
    mats = {k: nonfuel_material(k, na_rho, t_struct, f"rad_{k}") for k in ("R", "H")}
    zone_cells = []
    for n, z in enumerate(zones):
        area += counts[z] * A
        last = n == len(zones) - 1
        r_next = openmc.ZCylinder(r=np.sqrt(area / np.pi), boundary_type="vacuum" if last else "transmission")
        c = openmc.Cell(name=f"rad_{z[1]}{z[0]}", fill=mats[z[1]], region=+r_prev & -r_next & slab)
        cells.append(c)
        zone_cells.append(c)
        r_prev = r_next
    geometry = openmc.Geometry(openmc.Universe(cells=cells))
    lib = mg_library(geometry, "cell", zone_cells)
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    rf = np.sqrt(inner * A / np.pi)
    settings = settings_for(seed, particles, batches, inactive, [-rf, -rf, -0.5], [rf, rf, 0.5])
    model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, tallies)
    return model, lib, list(zip(zones, zone_cells))


def as_list(c, b):
    return {k: np.asarray(v[b]).tolist() for k, v in c.items()}


def run_core(cfg, smoke=False):
    tag = cfg["id"]
    rdir = RUNS_DIR / "vtr_cores" / tag
    out = {"cfg": cfg, "groups": G, "layout_rows": LAYOUT_ROWS, "ref_types": {}}
    lmc = dict(particles=2000, batches=20, inactive=5) if smoke else LATTICE_MC
    used = sorted(set(cfg["group_type"]))
    for t in used:
        print(f"  [{tag}] reference lattice type {t}", flush=True)
        out["ref_types"][str(t)] = run_lattice(cfg["types"][t], seed=51000 + 10 * int(tag[1:]) + t,
                                               rdir=rdir / f"t{t}", **lmc)
    na_rho, t_struct = core_state_na_t(cfg)
    scmc = (3000, 20, 5) if smoke else SUPERCELL_MC
    centre_type = cfg["group_type"][0]
    out["interior"] = {}
    for kind in ("T", "C"):
        print(f"  [{tag}] interior supercell {kind}", flush=True)
        model, lib, cell = build_interior_supercell(kind, cfg["types"][centre_type], na_rho, t_struct, *scmc,
                                                    seed=cfg["seed"] + 11 + (kind == "C"))
        t0 = time.perf_counter()
        sp_path = run_executable(model, rdir / f"sc_{kind}")
        with openmc.StatePoint(sp_path) as sp:
            lib.load_from_statepoint(sp)
            out["interior"][kind] = {"node": as_list(mg_constants(lib, cell), 0), "k": float(sp.keff.nominal_value),
                                     "fuel_type": centre_type, "elapsed_s": time.perf_counter() - t0}
    periph = cfg["group_type"][3]
    print(f"  [{tag}] radial supercell (periphery fuel type {periph})", flush=True)
    model, lib, zcells = build_radial_supercell(cfg["types"][periph], na_rho, t_struct, *scmc, seed=cfg["seed"] + 21)
    t0 = time.perf_counter()
    sp_path = run_executable(model, rdir / "sc_radial")
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        out["radial"] = {"zones": [{"ring": z[0], "type": z[1], "node": as_list(mg_constants(lib, c), 0)}
                                   for z, c in zcells],
                         "k": float(sp.keff.nominal_value), "fuel_type": periph, "elapsed_s": time.perf_counter() - t0}

    particles, batches, inactive = (3000, 30, 10) if smoke else CORE_MC
    print(f"  [{tag}] core MC ({particles} x {batches}, {inactive} inactive)", flush=True)
    model, lib, wrappers, instance_pos = build_core(cfg, particles, batches, inactive)
    t0 = time.perf_counter()
    sp_path = run_executable(model, rdir / "core")
    el = time.perf_counter() - t0
    nodes, fission = {}, {}
    with openmc.StatePoint(sp_path) as sp:
        keff = sp.keff
        lib.load_from_statepoint(sp)
        for k, (c, _) in wrappers.items():
            cons = mg_constants(lib, c)
            for b, pos in enumerate(instance_pos[k]):
                nodes[f"{pos[0]},{pos[1]}"] = {"type": k, **as_list(cons, b)}
            if k.startswith("F"):
                tal = sp.get_tally(name=f"fission_{k}")
                v = tal.get_values(scores=["fission"]).ravel()
                s = tal.get_values(scores=["fission"], value="std_dev").ravel()
                for b, pos in enumerate(instance_pos[k]):
                    fission[f"{pos[0]},{pos[1]}"] = [float(v[b]), float(s[b])]
        entropy = np.asarray(sp.entropy, float).tolist()
    out["core"] = {"k_eff": float(keff.nominal_value), "k_eff_std": float(keff.std_dev), "nodes": nodes,
                   "fission": fission, "elapsed_s": el, "mc": [particles, batches, inactive], "entropy": entropy,
                   "threads": os.environ.get("OMP_NUM_THREADS")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["generate", "run", "check"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ensure_project_dirs()
    if a.mode == "check":
        lay = layout()
        inner, zones, counts = radial_zones(lay)
        print("layout OK:", ANL_COUNTS, "| inner positions", inner, "| radial zones", [(z, counts[z]) for z in zones])
        print("fuel per group:", {g: sum(1 for (i, j), ch in lay.items() if ch == "F" and fuel_group(i, j) == g)
                                  for g in FUEL_GROUP_RINGS})
        return
    if a.mode == "generate":
        if CONFIG_FILE.exists() and not a.force:
            sys.exit(f"{CONFIG_FILE} exists; the VTR cores are pre-registered. Use --force only on purpose.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cfgs = generate()
        CONFIG_FILE.write_text(json.dumps({"gen_seed": GEN_SEED, "configs": cfgs}, indent=1))
        for c in cfgs:
            print(c["id"], c["kind"], [round(t["pu_fraction"], 3) for t in c["types"]])
        return
    _set_xs()
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = json.loads(CONFIG_FILE.read_text())["configs"]
    for cfg in cfgs:
        if a.only and cfg["id"] not in a.only.split(","):
            continue
        path = CORE_DIR / (f"{cfg['id']}_smoke.json" if a.smoke else f"{cfg['id']}.json")
        if path.exists() and not a.smoke:
            print(f"{cfg['id']} exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        res = run_core(cfg, smoke=a.smoke)
        path.write_text(json.dumps(res))
        c = res["core"]
        print(f"{cfg['id']}{' smoke' if a.smoke else ''} done in {time.perf_counter()-t0:.0f}s: k_eff={c['k_eff']:.5f} "
              f"+-{c['k_eff_std']*1e5:.0f} pcm (core MC {c['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
