"""VERA Core Physics Benchmark Problem 1 (2-D HZP pin cell, cases 1A-1D) with this project's OpenMC set-up.

Two models per case:
  spec     the benchmark as specified (Godfrey, CASL-U-2012-0131-004 Rev. 4, Table P1-4 / Appendix A number
           densities: UO2 10.257 g/cc with U-234/U-236, helium gap, Zircaloy-4, 1300 wppm boron at 19.9 at% B-10)
           -> checks OpenMC, the nuclear-data library and this project's run settings (S(a,b), no
           resonance-scattering correction) against published KENO results;
  builder  the same state built with the project's own lattice builder (run_assembly_sweep.build_pin_universe)
           -> measures how far the simplified project model is from the benchmark model. Pitch, fuel radius, outer
           clad radius, temperatures, S(a,b) and run settings are identical; the differences are listed in
           BUILDER_DIFFERENCES below (no gap, pure-Zr clad, 10.4 g/cc fuel, OpenMC's U-234/U-236 correlation,
           natural O and H, natural boron at 19.82 at% B-10 with the B/H2O ratio matched).

Reference for "spec": SCALE/KENO with ENDF/B-VIII.0 without DBRC (OpenMC applies no resonance-scattering
correction by default), Kim & Wieselquist, J. Nucl. Eng. 2 (2021) 318, Table 5 (max sigma 13 pcm). The original
benchmark values (KENO, ENDF/B-VII.0) are kept for context. Only ENDF/B-VIII.0 "spec" runs are a like-for-like
check; ENDF/B-VIII.1 runs differ from that reference by the library change as well.

Temperatures: the ENDF/B-VIII.0 and VIII.1 HDF5 libraries tabulate neutron data at 250, 293.6, 600, 900, 1200 and
2500 K. Cases 1B-1D sit on that grid; 1A (565 K) does not, so OpenMC (interpolation method) samples 293.6 K or 600 K
data stochastically and 1A carries an interpolation effect (about +20 pcm by a narrow-resonance estimate, not
computed). Each run records which temperatures are off the library grid, and the summary bases the code/library
check on the on-grid cases.

    python 02_assembly/benchmark_vera_pincell.py run --case 1B --model spec      # one run -> data/processed/benchmarks/
    (the library is whatever OPENMC_CROSS_SECTIONS points to and is tagged viii0 / viii1 from its path; the openmc
    executable next to this Python interpreter is used, and its version, read back from the statepoint, must match
    the Python API's)
    python 02_assembly/benchmark_vera_pincell.py summary                         # -> models/benchmark_vera_pincell.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import h5py  # noqa: E402
import openmc  # noqa: E402
import openmc.data  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR  # noqa: E402
from run_assembly_sweep import build_pin_universe  # noqa: E402

OUT = PROCESSED_DATA_DIR / "benchmarks"
K_BOLTZMANN_EV = 8.617333262e-5
PITCH, R_FUEL, R_CLAD_IN, R_CLAD_OUT = 1.26, 0.4096, 0.418, 0.475
CASES = {  # T_mod = T_clad (K), T_fuel (K), moderator density (g/cc), moderator number densities (1/b-cm)
    "1A": dict(t_mod=565.0, t_fuel=565.0, rho=0.743, mod={"H1": 4.96224e-2, "O16": 2.48112e-2, "B10": 1.07070e-5, "B11": 4.30971e-5}),
    "1B": dict(t_mod=600.0, t_fuel=600.0, rho=0.661, mod={"H1": 4.41459e-2, "O16": 2.20729e-2, "B10": 9.52537e-6, "B11": 3.83408e-5}),
    "1C": dict(t_mod=600.0, t_fuel=900.0, rho=0.661, mod={"H1": 4.41459e-2, "O16": 2.20729e-2, "B10": 9.52537e-6, "B11": 3.83408e-5}),
    "1D": dict(t_mod=600.0, t_fuel=1200.0, rho=0.661, mod={"H1": 4.41459e-2, "O16": 2.20729e-2, "B10": 9.52537e-6, "B11": 3.83408e-5}),
}
FUEL = {"U234": 6.11864e-06, "U235": 7.18132e-04, "U236": 3.29861e-06, "U238": 2.21546e-02, "O16": 4.57642e-02}
GAP = {"He4": 2.68714e-05}
ZIRC4 = {"Cr50": 3.30121e-06, "Cr52": 6.36606e-05, "Cr53": 7.21860e-06, "Cr54": 1.79686e-06,
         "Fe54": 8.68307e-06, "Fe56": 1.36306e-04, "Fe57": 3.14789e-06, "Fe58": 4.18926e-07,
         "Zr90": 2.18865e-02, "Zr91": 4.77292e-03, "Zr92": 7.29551e-03, "Zr94": 7.39335e-03, "Zr96": 1.19110e-03,
         "Sn112": 4.68066e-06, "Sn114": 3.18478e-06, "Sn115": 1.64064e-06, "Sn116": 7.01616e-05, "Sn117": 3.70592e-05,
         "Sn118": 1.16872e-04, "Sn119": 4.14504e-05, "Sn120": 1.57212e-04, "Sn122": 2.23417e-05, "Sn124": 2.79392e-05,
         "Hf174": 3.54138e-09, "Hf176": 1.16423e-07, "Hf177": 4.11686e-07, "Hf178": 6.03806e-07, "Hf179": 3.01460e-07,
         "Hf180": 7.76449e-07}
# Kim & Wieselquist (2021) Table 5, SCALE/KENO, no DBRC (max sigma 0.00013); Godfrey Rev. 4 Table P1-5 (KENO, VII.0)
REF_VIII0_NODBRC = {"1A": 1.18667, "1B": 1.18126, "1C": 1.17116, "1D": 1.16249}
REF_VIII0_SIGMA = 0.00013
REF_VII0 = {"1A": (1.187038, 0.000054), "1B": (1.182149, 0.000068), "1C": (1.171722, 0.000072), "1D": (1.162603, 0.000071)}
BUILDER_DIFFERENCES = [  # builder model vs spec model (everything else identical)
    "no helium gap: the 0.4096-0.418 cm annulus is clad material (clad area +13.7 %)",
    "clad is natural Zr at 6.55 g/cc (Zircaloy-4 Sn, Fe, Cr, Hf absent; Zr atoms +1.65 %)",
    "UO2 at 10.4 g/cc instead of 10.257 (U-235, U-238 and O +1.39 %)",
    "U-234/U-236 from OpenMC's enrichment correlation: 0.0276/0.0143 wt% against 0.0263/0.0143",
    "natural O (O-17, O-18) in fuel and water, natural H (H-2) in water; the benchmark lists O-16 and H-1 only",
    "natural boron from OpenMC (19.82 at% B-10) against 19.9 at%; total B/H2O ratio matched exactly (B-10 -0.43 %)",
]


def library_tag(xs) -> str:
    """'viii1', 'viii0' or 'other' from the resolved path of a cross_sections.xml."""
    s = str(Path(str(xs)).resolve()).lower()
    for tag, keys in (("viii1", ("viii.1", "viii1", "viii_1")), ("viii0", ("viii.0", "viii0", "viii_0"))):
        if any(k in s for k in keys):
            return tag
    return "other"


def library_temperatures(name, xs, thermal=False):
    """Temperatures (K) at which the library `xs` tabulates `name` (a nuclide, or an S(a,b) table if thermal)."""
    lib = openmc.data.DataLibrary.from_xml(xs)
    entry = lib.get_by_material(name, data_type="thermal" if thermal else "neutron")
    with h5py.File(entry["path"], "r") as f:
        return sorted(float(ds[()]) / K_BOLTZMANN_EV for ds in f[name]["kTs"].values())


def off_grid(case, xs):
    """Which of a case's temperatures the library does not tabulate (OpenMC then samples the bounding pair)."""
    c = CASES[case]
    near = lambda t, grid: any(abs(t - g) < 1.0 for g in grid)  # noqa: E731
    return {"fuel_neutron": not near(c["t_fuel"], library_temperatures("U238", xs)),
            "moderator_neutron": not near(c["t_mod"], library_temperatures("H1", xs)),
            "moderator_sab": not near(c["t_mod"], library_temperatures("c_H_in_H2O", xs, thermal=True))}


def material(name, dens, temp):
    m = openmc.Material(name=name)
    for nuc, n in dens.items():
        m.add_nuclide(nuc, n)
    m.set_density("sum")
    m.temperature = temp
    return m


def spec_model(case):
    c = CASES[case]
    fuel = material("fuel", FUEL, c["t_fuel"])
    gap = material("gap", GAP, c["t_fuel"])  # gap temperature is not specified for 1B-1D; He-4 is inert here
    clad = material("clad", ZIRC4, c["t_mod"])
    mod = material("moderator", c["mod"], c["t_mod"])
    mod.add_s_alpha_beta("c_H_in_H2O")
    r1, r2, r3 = (openmc.ZCylinder(r=r) for r in (R_FUEL, R_CLAD_IN, R_CLAD_OUT))
    box = openmc.model.RectangularPrism(PITCH, PITCH, boundary_type="reflective")
    cells = [openmc.Cell(fill=fuel, region=-r1), openmc.Cell(fill=gap, region=+r1 & -r2),
             openmc.Cell(fill=clad, region=+r2 & -r3), openmc.Cell(fill=mod, region=+r3 & -box)]
    return openmc.Geometry(cells), openmc.Materials([fuel, gap, clad, mod])


def builder_model(case):
    """The project's builder at the VERA state: same outer clad radius, boron as B atoms per 1e6 H2O molecules
    chosen to give the benchmark's B/H2O atom ratio (see BUILDER_DIFFERENCES)."""
    c = CASES[case]
    b_per_h2o = (c["mod"]["B10"] + c["mod"]["B11"]) / (c["mod"]["H1"] / 2.0)
    univ, mats = build_pin_universe("vera", c["t_fuel"], 3.1, c["rho"], c["t_mod"], b_per_h2o * 1e6,
                                    R_FUEL, R_CLAD_OUT - R_FUEL)
    box = openmc.model.RectangularPrism(PITCH, PITCH, boundary_type="reflective")
    root = openmc.Cell(fill=univ, region=-box)
    return openmc.Geometry([root]), openmc.Materials(mats)


def run(case, which, particles, batches, inactive, seed, out_dir=OUT):
    xs = openmc.config.get("cross_sections")
    if not xs:
        raise SystemExit("set OPENMC_CROSS_SECTIONS to the library's cross_sections.xml")
    xs = Path(str(xs)).resolve()
    tag = library_tag(xs)
    exe = Path(sys.executable).with_name("openmc")  # the executable of this environment, not the first on PATH
    exe = str(exe) if exe.exists() else (shutil.which("openmc") or "openmc")
    geom, mats = (spec_model if which == "spec" else builder_model)(case)
    s = openmc.Settings()
    s.particles, s.batches, s.inactive, s.seed = particles, batches, inactive, seed
    s.temperature = {"method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-0.4, -0.4, -1), (0.4, 0.4, 1)))
    s.output = {"tallies": False}
    base = RUNS_DIR / "benchmark_vera"
    base.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix=f"{tag}_{which}_{case}_s{seed}_", dir=base))  # unique: concurrent runs are safe
    model = openmc.model.Model(geom, mats, s)
    t0 = time.time()
    sp = model.run(cwd=wd, output=True, openmc_exec=exe)
    with openmc.StatePoint(sp) as f:
        k = f.keff
        k_gen = [float(x) for x in f.k_generation]
        exec_version = ".".join(str(v) for v in f.version)  # version of the executable that ran
    api_version = ".".join(openmc.__version__.split(".")[:3])
    if exec_version != api_version:
        raise RuntimeError(f"{exe} is OpenMC {exec_version} but the Python API is {openmc.__version__}; "
                           f"result not saved (run directory kept: {wd})")
    rec = {"case": case, "model": which, "library": tag, "k": float(k.nominal_value), "k_std": float(k.std_dev),
           "particles": particles, "batches": batches, "inactive": inactive, "seed": seed,
           "wall_s": time.time() - t0, "openmc_python_version": openmc.__version__,
           "openmc_exec_version": exec_version, "openmc_exec": exe, "cross_sections": str(xs),
           "temperatures_K": {"fuel": CASES[case]["t_fuel"], "moderator_and_clad": CASES[case]["t_mod"]},
           "off_grid_temperatures": off_grid(case, xs), "k_generation": k_gen}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"vera_{tag}_{which}_{case}.json").write_text(json.dumps(rec, indent=2))
    shutil.rmtree(wd, ignore_errors=True)
    print(f"{tag} {which} {case}: k = {rec['k']:.5f} +- {rec['k_std'] * 1e5:.0f} pcm ({rec['wall_s']:.0f} s, "
          f"OpenMC {exec_version})")


def _interpolated(rec):
    """True if any of the run's temperatures is off the library grid (older records: recomputed from their xs)."""
    flags = rec.get("off_grid_temperatures")
    if flags is None:
        flags = off_grid(rec["case"], rec["cross_sections"])
    return any(flags.values())


def load_records(out_dir=OUT):
    recs = {}
    for f in sorted(Path(out_dir).glob("vera_*.json")):
        r = json.loads(f.read_text())
        tag = r.get("library") or library_tag(r.get("cross_sections", ""))
        if tag not in ("viii0", "viii1"):
            print(f"warning: {f.name} used an unrecognised library ({r.get('cross_sections')}); not summarised")
            continue
        recs.setdefault(tag, {}).setdefault(r["case"], {})[r["model"]] = r
    return recs


def summary(out_dir=OUT, model_dir=MODEL_DIR):
    recs = load_records(out_dir)
    libraries = {}
    for tag, cases in recs.items():
        rows = {}
        for case in CASES:
            r = cases.get(case)
            if not r:
                continue
            row = dict(r)
            if "spec" in r:
                k, s = r["spec"]["k"], r["spec"]["k_std"]
                ref = REF_VIII0_NODBRC[case]
                sig = math.hypot(s, REF_VIII0_SIGMA)
                row["spec_vs_kenoVIII0"] = {
                    "dk_pcm": (k - ref) * 1e5, "drho_pcm": (1.0 / ref - 1.0 / k) * 1e5, "sigma_dk_pcm": sig * 1e5,
                    "z": (k - ref) / sig, "like_for_like": tag == "viii0",
                    "temperature_interpolated": _interpolated(r["spec"])}
                row["spec_vs_kenoVII0_dk_pcm"] = (k - REF_VII0[case][0]) * 1e5
            if "spec" in r and "builder" in r:
                row["builder_minus_spec"] = {"dk_pcm": (r["builder"]["k"] - r["spec"]["k"]) * 1e5,
                                             "sigma_pcm": math.hypot(r["builder"]["k_std"], r["spec"]["k_std"]) * 1e5}
            rows[case] = row
        libraries[tag] = rows

    def agg(tag, on_grid_only):
        rows = [v["spec_vs_kenoVIII0"] for v in libraries.get(tag, {}).values() if "spec_vs_kenoVIII0" in v
                and not (on_grid_only and v["spec_vs_kenoVIII0"]["temperature_interpolated"])]
        if not rows:
            return None
        n = len(rows)
        return {"n_cases": n, "mean_dk_pcm": sum(x["dk_pcm"] for x in rows) / n,
                "sigma_mean_pcm": math.sqrt(sum(x["sigma_dk_pcm"] ** 2 for x in rows)) / n,
                "chi2": sum(x["z"] ** 2 for x in rows), "max_abs_z": max(abs(x["z"]) for x in rows)}

    out = {"reference": "Kim & Wieselquist, J. Nucl. Eng. 2 (2021) 318, Table 5: SCALE/KENO, ENDF/B-VIII.0, no DBRC "
                        "(max sigma 13 pcm, used for every case); benchmark: Godfrey CASL-U-2012-0131-004 Rev. 4",
           "notes": ["dk_pcm = (k_OpenMC - k_ref) * 1e5 (a k difference); drho_pcm = (1/k_ref - 1/k_OpenMC) * 1e5, "
                     "the reactivity difference that Kim & Wieselquist tabulate",
                     "only ENDF/B-VIII.0 spec runs are like for like; VIII.1 runs also contain the library change",
                     "1A (565 K) is off the library temperature grid: OpenMC samples 293.6/600 K data, so the "
                     "code/library check rests on the on-grid cases 1B-1D",
                     "builder - spec measures the project's simplified pin model at the benchmark state"],
           "reference_k_viii0_nodbrc": REF_VIII0_NODBRC, "reference_k_vii0": REF_VII0,
           "builder_differences": BUILDER_DIFFERENCES, "libraries": libraries,
           "check_vs_kenoVIII0": {tag: {"on_grid_cases": agg(tag, True), "all_cases": agg(tag, False)}
                                  for tag in libraries}}
    if "viii1" in libraries and "viii0" in libraries:
        out["viii1_minus_viii0_spec"] = {
            c: {"dk_pcm": (libraries["viii1"][c]["spec"]["k"] - libraries["viii0"][c]["spec"]["k"]) * 1e5,
                "sigma_pcm": math.hypot(libraries["viii1"][c]["spec"]["k_std"],
                                        libraries["viii0"][c]["spec"]["k_std"]) * 1e5}
            for c in CASES if "spec" in libraries["viii1"].get(c, {}) and "spec" in libraries["viii0"].get(c, {})}
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "benchmark_vera_pincell.json").write_text(json.dumps(out, indent=2))

    for tag in ("viii0", "viii1"):
        for case, row in libraries.get(tag, {}).items():
            if "spec_vs_kenoVIII0" not in row:
                continue
            v = row["spec_vs_kenoVIII0"]
            line = (f"{tag} {case}: OpenMC {row['spec']['openmc_exec_version']} k {row['spec']['k']:.5f} +- "
                    f"{row['spec']['k_std'] * 1e5:.0f} pcm | KENO VIII.0 {REF_VIII0_NODBRC[case]:.5f} | dk "
                    f"{v['dk_pcm']:+.0f} +- {v['sigma_dk_pcm']:.0f} pcm (drho {v['drho_pcm']:+.0f}, z {v['z']:+.1f})"
                    f"{'' if v['like_for_like'] else ' [library differs]'}"
                    f"{' [1A: interpolated temperature]' if v['temperature_interpolated'] else ''}")
            if "builder_minus_spec" in row:
                b = row["builder_minus_spec"]
                line += f" | builder - spec {b['dk_pcm']:+.0f} +- {b['sigma_pcm']:.0f} pcm"
            print(line)
        a = out["check_vs_kenoVIII0"].get(tag, {}).get("on_grid_cases")
        if a:
            print(f"{tag} on-grid cases: mean dk {a['mean_dk_pcm']:+.0f} +- {a['sigma_mean_pcm']:.0f} pcm, "
                  f"chi2 {a['chi2']:.1f} for {a['n_cases']} cases")
    for c, v in out.get("viii1_minus_viii0_spec", {}).items():
        print(f"VIII.1 - VIII.0 (spec) {c}: {v['dk_pcm']:+.0f} +- {v['sigma_pcm']:.0f} pcm")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # OpenMC's batch lines reach redirected logs as they happen
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", choices=list(CASES), required=True)
    r.add_argument("--model", choices=["spec", "builder"], required=True)
    r.add_argument("--particles", type=int, default=100000)
    r.add_argument("--batches", type=int, default=250)
    r.add_argument("--inactive", type=int, default=50)
    r.add_argument("--seed", type=int, default=20261222)
    r.add_argument("--out-dir", type=Path, default=OUT, help="where the result JSON goes (default %(default)s)")
    sub.add_parser("summary")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.case, a.model, a.particles, a.batches, a.inactive, a.seed, a.out_dir)
    else:
        summary()


if __name__ == "__main__":
    main()
