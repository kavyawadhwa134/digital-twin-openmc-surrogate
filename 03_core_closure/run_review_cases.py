"""New Monte Carlo runs for the major comments of 27 December 2026 on the LWR paper (comments 4, 5 and 6).

    xabs i      comment 4: the nominal lattice with OpenMC's (n,xn) reaction rates, from which the reduced absorption follows (i = 0)
    core i r    comment 5: colorset i of the campaign (0-34), independent repeat r (0-3); four repeats bring the k_eff uncertainty to about 10 pcm
    conv i s    comment 5: source-convergence test of colorsets 0, 24 and 33 with 200 instead of 50 inactive batches; s = 0 uniform source,
                s = 1 all source neutrons in one corner assembly
    refl i r    comment 6: reflected core i (0-8), repeat r (0-1), with fine-group tallies in every fuel and water node
    rlat i t    comment 6: reference lattice of fuel type t of reflected core i, fine-group tallies
    rsc i       comment 6: reflector supercell of reflected core i, fine-group tallies

Geometry, materials and two-group tallies come from the builders of the original studies; only seeds, statistics and extra tallies differ. All
runs score the (n,2n), (n,3n) and (n,4n) rates, and the core runs the Shannon entropy of the fission source. The fine groups are the 172 XMAS groups, extended to 0-20 MeV; coarser
sets follow by summation in analyze_review_cases.py, so the number of groups needs no further runs.

    python 03_core_closure/run_review_cases.py items               # one item per line, longest first
    python 03_core_closure/run_review_cases.py plan                # histories and estimated core-hours; runs nothing
    python 03_core_closure/run_review_cases.py check               # builds every model and writes it to a temporary folder; runs nothing
    python 03_core_closure/run_review_cases.py smoke               # STARTS OpenMC: one tiny run of every kind, results in review_runs_smoke/ only
    python 03_core_closure/run_review_cases.py run core 0 1        # STARTS OpenMC for one item
A finished item (data/processed/review_runs/NAME.json, with NAME.npz for fine-group rates) is skipped. The statepoints stay in runs/review/NAME.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from openmc_api import mgxs, openmc  # noqa: E402
from project_config import DEFAULT_CROSS_SECTIONS, MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402

OUT = PROCESSED_DATA_DIR / "review_runs"
N_CORES, N_REFL, REPEATS, REFL_REPEATS = 35, 9, 4, 2
CONV_CORES = (0, 24, 33)                                       # one colorset of 3x3, 4x4 and 5x5 assemblies
# neutrons per batch, batches, inactive batches
MC = {"xabs": (100000, 120, 20), "core": (100000, 270, 50), "conv": (100000, 420, 200), "refl": (100000, 200, 50), "rlat": (100000, 70, 20), "rsc": (100000, 70, 20)}
# offsets of the seeds; the earlier studies used seeds below 6,000,000
SEED = {"xabs": 6_000_000, "core": 6_100_000, "conv": 6_300_000, "refl": 6_400_000, "rlat": 6_500_000, "rsc": 6_600_000}
XN_SCORES = ["(n,2n)", "(n,3n)", "(n,4n)"]


def fine_edges() -> np.ndarray:
    """XMAS-172 edges with the ends moved to 0 and 20 MeV, so that no neutron of the two-group tallies is lost. Contains 0.625 eV."""
    e = np.array(mgxs.GROUP_STRUCTURES["XMAS-172"], float)
    e[0], e[-1] = 0.0, 2.0e7
    assert np.any(np.isclose(e, 0.625, rtol=1e-12)) and np.all(np.diff(e) > 0)
    return e


def configs():
    from run_core_campaign import make_configs
    return make_configs()


def refl_configs():
    from run_reflected_cores import make_refl_configs
    return make_refl_configs()


def items() -> list:
    r = refl_configs()
    return ([("conv", i, s) for i in reversed(CONV_CORES) for s in (0, 1)] + [("core", i, q) for q in range(REPEATS) for i in range(N_CORES)]
            + [("refl", i, q) for q in range(REFL_REPEATS) for i in range(N_REFL)] + [("xabs", 0)] + [("rsc", i) for i in range(N_REFL)]
            + [("rlat", i, t) for i in range(N_REFL) for t in range(r[i]["n_types"])])


def seed_of(kind, a) -> int:
    return SEED[kind] + 100 * a[0] + (a[1] if len(a) > 1 else 0)


def name_of(kind, a) -> str:
    return "_".join([kind, f"{a[0]:03d}", *(str(x) for x in a[1:])])


# ------------------------------------------------------------------ models
def lattice(s, mc, seed):
    from run_assembly_sweep import build_assembly_model
    from run_core_campaign import LATTICE_N
    model, lib, root = build_assembly_model(s["fuel_temperature_K"], s["enrichment_wt"], s["moderator_density_g_cm3"], s["moderator_temperature_K"], s["boron_ppm"], s["fuel_radius_cm"],
                                            s["cladding_thickness_cm"], s["pin_pitch_cm"], LATTICE_N, batches=mc[1], inactive=mc[2], particles=mc[0], seed=seed)
    return model, lib, root, openmc.UniverseFilter([root])


def add_xn(model, domain):
    from run_assembly_sweep import E_MAX_EV, THERMAL_CUTOFF_EV
    t = openmc.Tally(name="xn_rates")
    t.filters, t.scores, t.estimator = [domain, openmc.EnergyFilter([0.0, THERMAL_CUTOFF_EV, E_MAX_EV])], XN_SCORES, "tracklength"
    model.tallies.append(t)


def add_fine(model, domain):
    e = fine_edges()
    ein, eout = openmc.EnergyFilter(e), openmc.EnergyoutFilter(e)
    for name, filters, scores, est in (("fine_rates", [domain, ein], ["flux", "total", "absorption", "nu-fission"], "tracklength"), ("fine_flux_analog", [domain, ein], ["flux"], "analog"),
                                       ("fine_chi", [domain, eout], ["nu-fission"], "analog"),
                                       ("fine_scatter", [domain, ein, eout, openmc.LegendreFilter(1)], ["scatter"], "analog")):
        t = openmc.Tally(name=name)
        t.filters, t.scores, t.estimator = filters, scores, est
        model.tallies.append(t)


def add_entropy(model, half, bins):
    m = openmc.RegularMesh()
    m.dimension, m.lower_left, m.upper_right = [bins, bins, 1], [-half, -half, -1.0], [half, half, 1.0]
    model.settings.entropy_mesh = m


def build(kind, a):
    """(model, context) of one item. context: what extract() needs."""
    model, ctx = _build(kind, a)
    model.settings.sourcepoint = {"write": False}                                     # keep the statepoint small: tallies, k and entropy only
    model.settings.output = {"tallies": False}                                        # no tallies.out: a text copy of the statepoint, 0.4 GB for one 3x3 reflected core
    return model, ctx


def _build(kind, a):
    mc, seed = MC[kind], seed_of(kind, a)
    if kind == "xabs":
        from diagnose_gc_consistency import NOMINAL
        model, lib, root, dom = lattice(NOMINAL, mc, seed)
        add_xn(model, dom)
        return model, {"lib": lib, "root": root, "regions": 1, "state": NOMINAL}
    if kind in ("core", "conv"):
        from run_core_campaign import LATTICE_N, build_core_model
        cfg = {**configs()[a[0]], "seed": seed}
        model, lib, mesh, half = build_core_model(cfg, *mc)
        add_xn(model, openmc.MeshFilter(mesh))
        add_entropy(model, half, cfg["core_n"] * LATTICE_N)                          # one bin per pin cell
        if kind == "conv" and a[1] == 1:
            A = LATTICE_N * cfg["global"]["pin_pitch_cm"]
            model.settings.source = openmc.IndependentSource(space=openmc.stats.Box([-half, -half, -1.0], [-half + A, -half + A, 1.0]), constraints={"fissionable": True})
        return model, {"lib": lib, "mesh": mesh, "regions": cfg["core_n"] ** 2, "n": cfg["core_n"], "cfg": cfg}
    from run_core_campaign import LATTICE_N, type_state
    from run_reflected_cores import R, build_reflected_core, build_supercell, periphery_type
    cfg = {**refl_configs()[a[0]], "seed": seed}
    if kind == "rlat":
        s = type_state(cfg, a[1])
        model, lib, root, dom = lattice(s, mc, seed)
        ctx = {"lib": lib, "root": root, "regions": 1, "state": s, "cfg": cfg}
    elif kind == "rsc":
        t = periphery_type(cfg)
        model, lib, mesh = build_supercell(cfg, t, *mc)
        model.settings.seed = seed                                                    # the builder adds an offset of its own
        dom, ctx = openmc.MeshFilter(mesh), {"lib": lib, "mesh": mesh, "regions": 1 + R, "cfg": cfg, "fuel_type": t}
    else:
        model, lib, mesh, m = build_reflected_core(cfg, *mc)
        n, A = cfg["core_n"], LATTICE_N * cfg["global"]["pin_pitch_cm"]
        add_entropy(model, n * A / 2, n * LATTICE_N)                                  # the fuel region only
        dom, ctx = openmc.MeshFilter(mesh), {"lib": lib, "mesh": mesh, "regions": m * m, "n": m, "cfg": cfg}
    add_xn(model, dom)
    add_fine(model, dom)
    return model, ctx


# ------------------------------------------------------------------ results
def array(tally, regions) -> np.ndarray:
    """Tally means as (region, filter bins ..., score), energies descending like the two-group constants (group 1 = fast)."""
    bins = [int(f.num_bins) for f in tally.filters]
    assert bins[0] == regions, (bins, regions)
    v = np.asarray(tally.mean).reshape(*bins, len(tally.scores))
    for i, f in enumerate(tally.filters):
        if type(f).__name__ in ("EnergyFilter", "EnergyoutFilter"):
            v = np.flip(v, axis=i)
    return v


def fine_rates(sp, regions) -> dict:
    rates = array(sp.get_tally(name="fine_rates"), regions)
    s = array(sp.get_tally(name="fine_scatter"), regions)                             # region, in, out, Legendre, 1
    return {"flux": rates[..., 0], "total": rates[..., 1], "flux_analog": array(sp.get_tally(name="fine_flux_analog"), regions)[..., 0], "scatter_p1": s[..., 1, 0],
            # not needed for the diffusion coefficients; kept for a later study of the lattice spectrum
            "scatter_p0": s[..., 0, 0], "absorption": rates[..., 2], "nu_fission": rates[..., 3], "chi": array(sp.get_tally(name="fine_chi"), regions)[..., 0],
            "edges_ascending": fine_edges()}


def constants(lib, domain, regions) -> list:
    """Two-group constants of every region, as in the original studies."""
    g = lambda t: np.asarray(lib.get_mgxs(domain, t).get_xs())  # noqa: E731
    tr, ab, nf, fi, sc = g("transport").reshape(-1, 2), g("absorption").reshape(-1, 2), g("nu-fission").reshape(-1, 2), g("fission").reshape(-1, 2), g("nu-scatter matrix").reshape(-1, 2, 2)
    D = 1.0 / (3.0 * np.clip(tr, 1e-30, None))
    out = {"D1": D[:, 0], "D2": D[:, 1], "Sa1": ab[:, 0], "Sa2": ab[:, 1], "nuSf1": nf[:, 0], "nuSf2": nf[:, 1], "Sf1": fi[:, 0], "Sf2": fi[:, 1], "Ss1to2": sc[:, 0, 1], "Ss2to1": sc[:, 1, 0]}
    assert all(len(v) == regions for v in out.values())
    return [{k: float(np.nan_to_num(v[i])) for k, v in out.items()} for i in range(regions)]


def extract(kind, sp_path, ctx) -> tuple:
    from tally_xn_gain import gain
    n = ctx["regions"]
    out = {"x1_collision": gain(Path(sp_path))}
    fine = None
    with openmc.StatePoint(sp_path) as sp:
        ctx["lib"].load_from_statepoint(sp)
        dom = ctx.get("root", ctx.get("mesh"))
        out["constants"] = constants(ctx["lib"], dom, n)
        xn = array(sp.get_tally(name="xn_rates"), n)                                  # region, group, (n,2n) (n,3n) (n,4n)
        flux = np.asarray(ctx["lib"].get_mgxs(dom, "absorption").tallies["flux"].mean).reshape(n, 2)[:, ::-1]
        out["x1_tracklength"] = ((xn[:, 0] @ np.array([1.0, 2.0, 3.0])) / flux[:, 0]).tolist()
        out["x2_tracklength"] = ((xn[:, 1] @ np.array([1.0, 2.0, 3.0])) / flux[:, 1]).tolist()
        out["k_eff"], out["k_eff_std"] = float(sp.keff.nominal_value), float(sp.keff.std_dev)
        out["k_generation"] = np.asarray(sp.k_generation, float).tolist()
        if kind in ("core", "conv", "refl"):
            out["entropy"] = np.asarray(sp.entropy, float).tolist()
            t = sp.get_tally(name="asm_fission")
            f, e = (t.get_values(scores=["fission"], value=v).reshape(ctx["n"], ctx["n"]) for v in ("mean", "std_dev"))
            out["fission"], out["fission_rel_std"] = f.tolist(), np.divide(e, f, out=np.zeros_like(f), where=f > 0).tolist()
        if kind in ("refl", "rlat", "rsc"):
            fine = fine_rates(sp, n)
    return out, fine


def run(kind, a, folder="review") -> None:
    name = name_of(kind, a)
    f = OUT / f"{name}.json"
    if f.exists():
        print("exists, skipped:", f)
        return
    model, ctx = build(kind, a)
    work = RUNS_DIR / folder / name
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sp = model.run(cwd=str(work), output=False)
    dt = time.perf_counter() - t0
    out, fine = extract(kind, sp, ctx)
    mc = MC[kind]
    out.update(kind=kind, args=list(a), mc=list(mc), seed=seed_of(kind, a), elapsed_s=dt, particles_per_s=mc[0] * mc[1] / dt, openmc_version=openmc.__version__,
               library=Path(str(openmc.config["cross_sections"])).parent.name, **{k: ctx[k] for k in ("cfg", "state", "fuel_type") if k in ctx})
    f.parent.mkdir(parents=True, exist_ok=True)
    if fine is not None:                                                              # before the JSON, which marks the item as finished
        np.savez_compressed(f.with_suffix(".tmp.npz"), **fine)
        os.replace(f.with_suffix(".tmp.npz"), f.with_suffix(".npz"))
    f.with_suffix(".tmp").write_text(json.dumps(out))
    os.replace(f.with_suffix(".tmp"), f)
    print(f"done {name}: k = {out['k_eff']:.5f} +- {out['k_eff_std'] * 1e5:.0f} pcm, {out['particles_per_s']:.0f} neutrons/s", flush=True)


def smoke() -> None:
    """One tiny run of every kind through the whole chain, apart from the results. Checks what does not depend on statistics."""
    global OUT, MC
    from analyze_review_cases import LIMITS, coefficients
    OUT, MC = OUT.with_name("review_runs_smoke"), {k: (2000, 40, 10) for k in MC}
    for f in (OUT.glob("*") if OUT.exists() else []):                                 # results of an earlier smoke run only
        f.unlink()
    for kind, a in (("xabs", (0,)), ("core", (0, 0)), ("conv", (0, 1)), ("rlat", (0, 0)), ("rsc", (0,)), ("refl", (0, 0))):
        run(kind, a, "review_smoke")
        d = json.loads((OUT / f"{name_of(kind, a)}.json").read_text())
        assert np.isfinite([v for c in d["constants"] for v in c.values()]).all() and len(d.get("entropy", [0] * 40)) == 40
        assert max(np.abs(d["x2_tracklength"])) < 1e-12, "(n,xn) in the thermal group"
        if kind in ("refl", "rlat", "rsc"):
            two, D = np.array([[c["D1"], c["D2"]] for c in d["constants"]]), coefficients(np.load(OUT / f"{name_of(kind, a)}.npz"))["present"]
            assert np.abs(D / two - 1).max() < LIMITS["identity_D1"], "fine-group rates do not give the two-group D"
    print("SMOKE PASSED")


# ------------------------------------------------------------------ without transport
def plan() -> None:
    s = json.loads((MODEL_DIR / "pipeline_timing.json").read_text())["seconds"]["core_direct_mc"] / (40000 * 100)
    total = 0.0
    print(f"at {1 / s:.0f} neutrons/s per core (idle Apple M2, two-group tallies; the fine-group tallies cost extra, to be measured in the gate)")
    for k in MC:
        n = sum(i[0] == k for i in items())
        h = n * MC[k][0] * MC[k][1] * s / 3600
        total += h
        print(f"  {k:5s} {n:4d} items, {MC[k][0]} neutrons x {MC[k][1]} batches ({MC[k][2]} inactive): {h:6.1f} core-hours, {h / n:4.2f} each")
    old = {p["id"]: p["k_mc_std_pcm"] for p in json.loads((MODEL_DIR / "core_campaign_validation.json").read_text())["per_config"]}
    act = {3: 40000 * 75, 4: 60000 * 75, 5: 100000 * 75}
    new = [old[c["id"]] * (act[c["core_n"]] / (REPEATS * MC["core"][0] * (MC["core"][1] - MC["core"][2]))) ** 0.5 for c in configs()]
    print(f"  total {total:.0f} core-hours, {len(items())} items; expected k_eff uncertainty of the colorsets {np.mean(new):.1f} pcm on average, {min(new):.1f}-{max(new):.1f}")


def check() -> None:
    """Build every model and write its XML; no particle is transported."""
    seeds, kinds = set(), set()
    for kind, *a in items():
        model, ctx = build(kind, a)
        assert model.settings.seed == seed_of(kind, a) and model.settings.seed not in seeds, "seed"
        seeds.add(model.settings.seed)
        assert (model.settings.particles, model.settings.batches, model.settings.inactive) == MC[kind]
        assert model.settings.temperature["method"] == "interpolation"
        names = [t.name for t in model.tallies]
        assert "xn_rates" in names and (("fine_scatter" in names) == (kind in ("refl", "rlat", "rsc")))
        if kind not in kinds or kind == "conv":
            kinds.add(kind)
            with tempfile.TemporaryDirectory() as d:
                model.export_to_model_xml(Path(d) / "model.xml")
                size = (Path(d) / "model.xml").stat().st_size
            bins = sum(int(np.prod([f.num_bins for f in t.filters])) * len(t.scores) for t in model.tallies)
            print(f"{name_of(kind, a):12s} seed {model.settings.seed}, {len(model.tallies)} tallies, {bins:,} bins (about {bins * 24 / 1e6:.0f} MB in memory), model file {size / 1e3:.0f} kB")
    print(f"{len(seeds)} models built, all seeds different; nothing was run")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("items", "plan", "check", "smoke"):
        sub.add_parser(c)
    r = sub.add_parser("run")
    r.add_argument("kind", choices=list(MC))
    r.add_argument("args", nargs="+", type=int)
    a = ap.parse_args()
    ensure_project_dirs()
    cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cs or not Path(cs).exists():
        os.environ["OPENMC_CROSS_SECTIONS"] = str(DEFAULT_CROSS_SECTIONS)
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    if a.cmd == "items":
        print("\n".join(" ".join(str(x) for x in i) for i in items()))
    elif a.cmd == "run":
        if (a.kind, *a.args) not in items():
            raise SystemExit(f"unknown item: {a.kind} {a.args}")
        run(a.kind, tuple(a.args))
    else:
        {"plan": plan, "check": check, "smoke": smoke}[a.cmd]()


if __name__ == "__main__":
    main()
