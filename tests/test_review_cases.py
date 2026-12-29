"""Run and analysis scripts for the new calculations of the review (run_review_cases.py, analyze_review_cases.py), without any transport run.

Statepoints are written by hand in OpenMC's format from the real models, with a synthetic but consistent set of rates, so that every
step after the run is tested: reading, order of energies and regions, two-group constants, diffusion coefficients and error terms."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diffusion_coefficients import METHODS, broad, collapse

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ definitions of the diffusion coefficient
def rates(phi, st, s1):
    """Rates of one region from cross sections; s1[h_in, h_out]."""
    phi, st, s1 = (np.asarray(v, float) for v in (phi, st, s1))
    return {"flux": phi, "total": phi * st, "flux_analog": phi.copy(), "scatter_p1": s1 * phi[:, None]}


def test_all_definitions_agree_when_they_must():
    one = broad(**rates([2.0], [0.5], [[0.1]]), group=[0])                    # one group
    iso = broad(**rates([1.0, 3.0], [0.4, 0.4], np.zeros((2, 2))), group=[0, 0])  # equal groups, isotropic scattering
    for m in METHODS:
        assert one[m][0] == pytest.approx(1 / (3 * 0.4)) and iso[m][0] == pytest.approx(1 / 1.2)


def test_inverse_is_the_flux_average_of_fine_d_and_never_below_present():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rates(rng.uniform(0.1, 2, 12), rng.uniform(0.3, 3, 12), rng.uniform(0, 0.001, (12, 12)))
        d = broad(**r, group=[0] * 7 + [1] * 5)
        assert d["non_positive_transport_groups"] == 0 and np.all(d["inverse"] >= d["present"] * (1 - 1e-12))
        whole, w = broad(**r, group=[0] * 12), [r["flux"][:7].sum(), r["flux"][7:].sum()]
        for m in ("inverse", "current"):                                       # averages of D: the split into broad groups does not matter
            assert whole[m][0] == pytest.approx(np.average(d[m], weights=w))


def test_current_solves_the_p1_equations_and_reduces_to_inverse_without_group_transfer():
    phi, st = np.array([1.0, 2.0, 0.5]), np.array([0.3, 0.6, 1.5])
    within = np.diag([0.05, 0.2, 0.7])
    d = broad(**rates(phi, st, within), group=[0, 0, 0])
    assert d["current"][0] == pytest.approx(d["inverse"][0])
    s1 = np.array([[0.05, 0.06, 0.01], [0, 0.2, 0.1], [0, 0, 0.7]])            # down-scatter
    j0 = phi[0] / 3 / (0.3 - 0.05)                                            # forward substitution by hand
    j1 = (phi[1] / 3 + 0.06 * j0) / (0.6 - 0.2)
    j2 = (phi[2] / 3 + 0.01 * j0 + 0.1 * j1) / (1.5 - 0.7)
    assert broad(**rates(phi, st, s1), group=[0, 0, 1])["current"] == pytest.approx([(j0 + j1) / 3.0, j2 / 0.5])


def test_present_keeps_groups_without_a_collision():
    """A fine group with track-length flux but no collision is part of the two-group tally, so it must stay in the present definition."""
    r = rates([1.0, 0.02, 2.0], [0.4, 0.3, 0.7], [[0.1, 0.05, 0.0], [0.0, 0.05, 0.1], [0.0, 0.0, 0.2]])
    r["flux_analog"][1] = 0.0
    r["scatter_p1"][1] = 0.0                                                   # no collision in this group, but scattering into it
    d = broad(**r, group=[0, 0, 0])
    assert d["present"][0] == pytest.approx(1 / (3 * (r["total"].sum() / r["flux"].sum() - r["scatter_p1"].sum() / r["flux_analog"].sum())), rel=1e-12)
    assert np.isfinite(d["inverse"][0]) and np.isfinite(d["current"][0]) and d["dropped_flux_fraction"] == pytest.approx(0.02 / 3.02)


def test_collapse_keeps_the_present_definition():
    rng = np.random.default_rng(1)
    r = rates(rng.uniform(0.1, 2, 8), rng.uniform(0.5, 3, 8), rng.uniform(0, 0.03, (8, 8)))
    two = collapse({k: v[None] for k, v in r.items()}, np.array([0, 0, 0, 0, 0, 1, 1, 1]))
    a, b = broad(**r, group=[0] * 5 + [1] * 3), broad(**{k: v[0] for k, v in two.items()}, group=[0, 1])
    assert a["present"] == pytest.approx(b["present"], rel=1e-12) and b["inverse"] == pytest.approx(b["present"], rel=1e-12)


def test_coarse_groups_never_cross_the_thermal_edge():
    from analyze_review_cases import coarse_groups
    e = np.array([0, 0.1, 0.3, 0.625, 1, 10, 1e3, 1e5, 2e7])                  # 3 thermal and 5 fast groups
    lab, group = coarse_groups(e, 2)
    assert lab.tolist() == [0, 0, 1, 1, 2, 3, 3, 4] and group.tolist() == [0, 0, 0, 1, 1]
    lab, group = coarse_groups(e, 1)
    assert lab.tolist() == list(range(8)) and group.tolist() == [0] * 5 + [1] * 3


def test_entropy_criterion():
    from analyze_review_cases import entropy_converged_at
    rng = np.random.default_rng(2)
    h = 5 + 0.01 * rng.standard_normal(270)
    assert entropy_converged_at(h, 50) == 0
    late = h + 0.5 * np.exp(-np.arange(270) / 10)
    assert 20 < entropy_converged_at(late, 50) < 50
    drift = h + 0.2 * np.exp(-np.arange(270) / 60)
    assert entropy_converged_at(drift, 50) > 50


# ------------------------------------------------------------------ statepoints written by hand
PHI2 = np.array([30.0, 6.0])


def synthetic(regions, e):
    """Fine-group rates per region (energies ascending, as in a statepoint) and the two-group rates that follow from them."""
    G, rng = len(e) - 1, np.random.default_rng(7)
    lo = e[:-1]
    fast = lo >= 0.625 * (1 - 1e-9)
    phi = rng.uniform(0.5, 1.5, (regions, G))
    for b, tot in ((fast, PHI2[0]), (~fast, PHI2[1])):
        phi[:, b] *= tot / phi[:, b].sum(1, keepdims=True)
    st = np.where(fast, 0.55, 1.3) * rng.uniform(0.8, 1.2, (regions, G))
    p0, p1 = np.zeros((regions, G, G)), np.zeros((regions, G, G))
    for h in range(G):
        p0[:, h, h] = 0.6 * st[:, h] * phi[:, h]
        p1[:, h, h] = 0.25 * st[:, h] * phi[:, h]
        if h:
            p0[:, h, h - 1] = 0.35 * st[:, h] * phi[:, h]                      # down one group
            p1[:, h, h - 1] = 0.15 * st[:, h] * phi[:, h]
    phi_a = phi * rng.uniform(0.99, 1.01, (regions, G))
    phi_a[:, G - 1], p0[:, G - 1], p1[:, G - 1] = 0.0, 0.0, 0.0                 # no collision in the highest group
    return {"phi": phi, "tot": st * phi, "phi_a": phi_a, "p0": p0, "p1": p1, "fast": fast, "xn": 4e-5 * PHI2[0] * (1 + 0.01 * np.arange(regions))}


def write_statepoint(path, model, s, k=1.2):
    """Statepoint with the tallies of `model`; the values come from `s` by filter and score."""
    import h5py
    import openmc
    M = np.stack([~s["fast"], s["fast"]], 1).astype(float)                     # fine -> two groups, ascending
    n = len(s["phi"])
    two = {q: s[q] @ M for q in ("phi", "tot", "phi_a")}
    ab, nuf, fi = np.array([0.09, 0.0098]), np.array([0.15, 0.0073]), np.array([0.06, 0.0029])   # ascending

    def value(name, est, score, kinds, fine):
        q = "fine" if fine else "two"
        if name == "asm_fission":
            return (1.0 + np.arange(n)) * (2.5 if score == "nu-fission" else 1.0)
        if score in ("(n,2n)", "(n,3n)", "(n,4n)"):
            v = np.zeros((n, 2))
            v[:, 1] = s["xn"] * {"(n,2n)": 0.6, "(n,3n)": 0.2, "(n,4n)": 0.0}[score]
            return v
        if score in ("scatter", "nu-scatter"):
            P = np.stack([s["p0"], s["p1"]], -1)
            if q == "two":
                P = np.einsum("rhkl,ha,kb->rabl", P, M, M)
            if score == "nu-scatter":
                P = P.copy()
                P[:, 1, 1, 0] += s["xn"]
            return P if "energy" in kinds else P.sum(1)
        if name in ("fine_rates", "fine_chi") and score in ("absorption", "nu-fission"):
            return 0.01 * s["phi"] if score == "absorption" else 0.02 * s["phi"]
        if score == "nu-fission" and kinds in (["energy"], ["energyout"]) and est == "analog":
            return np.ones((n, fine_bins[-1])) if kinds == ["energy"] else np.stack([np.zeros(n), np.ones(n)], 1)
        src = {"flux": "phi_a" if est == "analog" else "phi", "total": "tot"}.get(score)
        if src:
            return s[src] if q == "fine" else two[src]
        return {"absorption": ab, "nu-fission": nuf, "fission": fi}[score] * two["phi"]

    with h5py.File(path, "w") as h:
        h.attrs["filetype"], h.attrs["version"], h.attrs["openmc_version"] = np.bytes_("statepoint"), np.array([18, 1], "i4"), np.array([0, 15, 1], "i4")
        h.attrs["date_and_time"], h.attrs["tallies_present"], h.attrs["source_present"], h.attrs["photon_transport"] = np.bytes_("2026-12-30 00:00:00"), 1, 0, 0
        N, act = model.settings.batches, model.settings.batches - model.settings.inactive
        for key, v in (("current_batch", N), ("n_batches", N), ("n_inactive", model.settings.inactive), ("generations_per_batch", 1), ("n_particles", model.settings.particles), ("n_realizations", act), ("seed", 1),
                       ("k_combined", np.array([k, 1e-4])), ("k_generation", np.full(N, k)), ("entropy", np.linspace(5, 6, N)), ("run_mode", np.bytes_("eigenvalue")), ("energy_mode", np.bytes_("continuous-energy")),
                       ("global_tallies", np.zeros((4, 3))), ("k_col_abs", 0.0), ("k_col_tra", 0.0), ("k_abs_tra", 0.0)):
            h[key] = v
        for key in ("reading cross sections", "simulation", "total"):                  # OpenMC 0.15.3 opens this group when it looks up a tally
            h[f"runtime/{key}"] = 1.0
        T, filters, meshes = h.create_group("tallies"), {}, {}
        for t in model.tallies:
            for f in t.filters:
                filters[f.id] = f
                if isinstance(f, openmc.MeshFilter):
                    meshes[f.mesh.id] = f.mesh
        T.attrs["n_tallies"], T.attrs["ids"] = len(model.tallies), np.array([t.id for t in model.tallies], "i4")
        g = T.create_group("meshes")
        g.attrs["n_meshes"], g.attrs["ids"] = len(meshes), np.array(list(meshes), "i4")
        for i, m in meshes.items():
            q = g.create_group(f"mesh {i}")
            q["type"], q["dimension"] = np.bytes_("regular"), np.array(m.dimension, "i4")
            q["lower_left"], q["upper_right"] = np.array(m.lower_left, float), np.array(m.upper_right, float)
            q["width"] = (q["upper_right"][()] - q["lower_left"][()]) / q["dimension"][()]
        g = T.create_group("filters")
        g.attrs["n_filters"], g.attrs["ids"] = len(filters), np.array(list(filters), "i4")
        for i, f in filters.items():
            q, kind = g.create_group(f"filter {i}"), type(f).__name__[:-6].lower()
            q["type"], q["n_bins"] = np.bytes_(kind), int(f.num_bins)
            if kind == "legendre":
                q["order"] = f.order
            elif kind == "mesh":
                q["bins"] = f.mesh.id
            else:
                q["bins"] = np.asarray(f.values if hasattr(f, "values") else f.bins)
        for t in model.tallies:
            q = T.create_group(f"tally {t.id}")
            q.attrs["internal"], q.attrs["multiply_density"] = 0, 1
            if t.name:
                q["name"] = np.bytes_(t.name)
            est = t.estimator or "tracklength"
            fine_bins = [int(f.num_bins) for f in t.filters]
            kinds = [type(f).__name__[:-6].lower() for f in t.filters if type(f).__name__[:-6].lower() in ("energy", "energyout")]
            v = np.stack([np.asarray(value(t.name, est, sc, kinds, (t.name or "").startswith("fine_")), float).reshape(-1) for sc in t.scores], -1)
            assert len(v) == np.prod(fine_bins), (t.name, t.scores, fine_bins, v.shape)
            q["estimator"], q["n_realizations"], q["n_filters"], q["filters"] = np.bytes_(est), act, len(t.filters), np.array([f.id for f in t.filters], "i4")
            q["nuclides"], q["n_score_bins"], q["score_bins"] = np.array([b"total"]), len(t.scores), np.array([sc.encode() for sc in t.scores])
            q["results"] = np.stack([v * act, v ** 2 * act], -1)[:, :, :]
        T.create_group("derivatives").attrs["n_derivatives"] = 0
    return path


@pytest.fixture
def openmc_data(monkeypatch):
    pytest.importorskip("openmc")
    import openmc
    from project_config import DEFAULT_CROSS_SECTIONS
    if not DEFAULT_CROSS_SECTIONS.exists():
        pytest.skip("nuclear data library not available")
    monkeypatch.setitem(openmc.config, "cross_sections", str(DEFAULT_CROSS_SECTIONS))


@pytest.mark.parametrize("item", [("xabs", 0), ("core", 0, 1), ("rlat", 1, 2), ("rsc", 1), ("refl", 0, 0)])
def test_extraction_from_a_synthetic_statepoint(tmp_path, monkeypatch, openmc_data, item):
    import run_review_cases as rc
    kind, *a = item
    model, ctx = rc.build(kind, a)
    assert model.settings.output == {"tallies": False} and model.settings.sourcepoint == {"write": False}
    s = synthetic(ctx["regions"], rc.fine_edges())
    import openmc
    monkeypatch.setattr(openmc.StatePoint, "summary", property(lambda self: SimpleNamespace(geometry=model.geometry, nuclides={}, _fast_universes=model.geometry.get_all_universes())))   # a real run writes summary.h5
    out, fine = rc.extract(kind, write_statepoint(tmp_path / "statepoint.1.h5", model, s), ctx)
    assert np.allclose(out["x1_collision"], s["xn"] / PHI2[0], rtol=1e-6) and np.allclose(out["x1_tracklength"], s["xn"] / PHI2[0], rtol=1e-12)
    assert np.allclose(out["x2_tracklength"], 0)
    c = out["constants"]
    assert len(c) == ctx["regions"] and np.allclose([q["Sa1"] for q in c], 0.0098) and np.allclose([q["Sa2"] for q in c], 0.09)
    F = s["fast"]
    s12 = s["p0"][:, F][:, :, ~F].sum((1, 2)) / s["phi_a"][:, F].sum(1)
    assert np.allclose([q["Ss1to2"] for q in c], s12)
    if kind in ("core", "refl"):
        assert len(out["entropy"]) == rc.MC[kind][1] and np.ravel(out["fission"]).tolist() == list(range(1, ctx["regions"] + 1))
    assert (fine is not None) == (kind in ("refl", "rlat", "rsc"))
    if fine is not None:
        assert np.allclose(fine["flux"], s["phi"][:, ::-1]) and np.allclose(fine["scatter_p1"], s["p1"][:, ::-1, ::-1]) and np.allclose(fine["scatter_p0"], s["p0"][:, ::-1, ::-1])
        assert np.allclose(fine["absorption"], 0.01 * fine["flux"]) and fine["chi"].shape == fine["nu_fission"].shape == fine["flux"].shape
        from analyze_review_cases import coefficients
        d = coefficients(fine)
        assert np.allclose(d["present"], [[q["D1"], q["D2"]] for q in c], rtol=1e-12)
        assert d["n_groups"] == 172 and not np.allclose(d["current"], d["present"], rtol=1e-3)


def test_items_plan_and_seeds(openmc_data):
    import run_review_cases as rc
    it = rc.items()
    assert len(it) == len(set(it)) == 198
    assert len({rc.seed_of(k, a) for k, *a in it}) == len(it) and min(rc.seed_of(k, a) for k, *a in it) >= 6_000_000
    assert len({rc.name_of(k, a) for k, *a in it}) == len(it)


# ------------------------------------------------------------------ analysis with a known answer
def campaign_or_skip():
    for p in ("data/processed/xn_gain_tallied.json", "data/processed/core_campaign/cfg_034.json", "data/processed/core_campaign_hs/hs/cfg_000_t0.json", "models/core_campaign_highstat.json", "models/assembly_uq_bundle.joblib"):
        if not (ROOT / p).exists():
            pytest.skip(p)


def test_core_analysis_recovers_the_stored_terms(tmp_path, monkeypatch):
    """Repeats made from the stored campaign plus known noise: the terms must be those of the campaign and the noise the one put in."""
    campaign_or_skip()
    import analyze_review_cases as ac
    import diffusion2g as d2
    import review_reanalysis as rr
    monkeypatch.setattr(ac, "RUNS", tmp_path)
    monkeypatch.setattr(rr, "TALLIED", False)
    T, rng, dk = json.loads((ROOT / "data/processed/xn_gain_tallied.json").read_text())["campaign"], np.random.default_rng(3), []
    for f in sorted((ROOT / "data/processed/core_campaign").glob("cfg_*.json")):
        r = json.loads(f.read_text())
        i, n, e = r["cfg"]["id"], r["cfg"]["core_n"], rng.normal(0, 20e-5, 4)
        e -= e.mean()                                                          # the mean stays that of the campaign
        dk.append(e)
        cons = [{k: float(np.ravel(r["core"]["mesh_group_constants"][k])[q]) for k in d2.KEYS} for q in range(n * n)]
        for q in range(4):
            (tmp_path / f"core_{i:03d}_{q}.json").write_text(json.dumps({"args": [i, q], "mc": [100000, 270, 50], "openmc_version": "t", "library": "t", "cfg": r["cfg"], "constants": cons, "x1_tracklength": T[f"cfg_{i:03d}/core"],
                                                                         "k_eff": r["core"]["k_eff"] + e[q], "k_eff_std": 20e-5, "fission": r["core"]["power_map_mean1"]}))
    out, ref = ac.cores(), json.loads((ROOT / "models/tallied_own.json").read_text())["tallied"]
    for t in ("spatial", "environment", "ml_added", "environment_hs", "ml_added_hs", "classical_hs", "ml_pipeline"):
        assert out["terms_pcm"][t]["rms"] == pytest.approx(ref[t]["rms"], abs=1e-6), t
    assert out["table7"]["all"]["balance_in_core"][0] == pytest.approx(ref["balance"]["mean"], abs=1e-6) and out["table7"]["3x3"]["sigma_k_mc"] == pytest.approx(10.0)
    assert out["table7"]["all"]["power_error_ml_max_pct"][0] == pytest.approx(1.27, abs=0.02)          # Table 7 of the paper
    assert 20 < out["terms_pcm"]["ml_added"]["noise_rms"] < 30
    want = np.sqrt(np.mean(np.var(dk, axis=1, ddof=1)) / 4) * 1e5
    assert out["terms_pcm"]["spatial"]["noise_rms"] == pytest.approx(want, rel=1e-6)
    assert out["terms_pcm"]["ml_added_hs"]["noise_rms"] == pytest.approx(ref["own"]["reference_noise_pcm"], abs=0.02)
    assert out["k_against_previous_runs"]["max_abs_sigma"] < 1e-6 and out["k_spread_over_reported"] == pytest.approx(want * 2 / 20, rel=1e-6)


def test_missing_runs_stop_the_analysis(tmp_path, monkeypatch):
    import analyze_review_cases as ac
    monkeypatch.setattr(ac, "RUNS", tmp_path)
    for part in (ac.absorption, ac.convergence, ac.cores, ac.diffusion):
        with pytest.raises(SystemExit):
            part()
    (tmp_path / "core_000_0.json").write_text(json.dumps({"openmc_version": "t", "library": "t"}))
    with pytest.raises(SystemExit, match="1 of 140"):                          # an incomplete set never passes
        ac.convergence()


def test_convergence_report(tmp_path, monkeypatch):
    import analyze_review_cases as ac
    import run_review_cases as rc
    monkeypatch.setattr(ac, "RUNS", tmp_path)
    rng = np.random.default_rng(11)
    for kind, args in ([("core", (i, q)) for i in range(35) for q in range(4)] + [("conv", (i, q)) for i in rc.CONV_CORES for q in (0, 1)] + [("refl", (i, q)) for i in range(9) for q in range(2)]):
        n = rc.MC[kind][1]
        h = 6 + 0.01 * rng.standard_normal(n) - 0.5 * np.exp(-np.arange(n) / (60 if (kind, args) == ("core", (7, 1)) else 5))
        k = 1.3 + 1e-4 * rng.standard_normal() + (0.002 if (kind, args) == ("conv", (24, 1)) else 0)
        (tmp_path / f"{rc.name_of(kind, args)}.json").write_text(json.dumps({"kind": kind, "args": list(args), "mc": list(rc.MC[kind]), "openmc_version": "t", "library": "t", "entropy": h.tolist(), "k_eff": k, "k_eff_std": 1e-4,
                                                                             "fission": [[1.0, 2.0], [2.0, 1.0]]}))
    d = ac.convergence()
    assert d["n_runs"] == 164 and d["not_converged_before_active_batches"] == [["core", 7, 1]]           # the one run made to converge late
    assert not d["tests_pass"] and [t["args"] for t in d["tests"] if abs(t["sigma"]) > 3] == [[24, 1]]    # the one test run made to disagree


def test_diffusion_analysis_on_synthetic_runs(tmp_path, monkeypatch, openmc_data):
    """All nine cores with constants of the stored runs and fine rates that reproduce their two-group D: 'present' must give the stored spatial and total errors."""
    import analyze_review_cases as ac
    import diffusion2g as d2
    import run_review_cases as rc
    from analyze_reflected_cores import IN_DIR
    if not (IN_DIR / "rcfg_008.json").exists() or not (ROOT / "models/tallied_reflected.json").exists():
        pytest.skip("stored reflected cores")
    monkeypatch.setattr(ac, "RUNS", tmp_path)
    T, e, rng = json.loads((ROOT / "data/processed/xn_gain_tallied.json").read_text())["reflected"], rc.fine_edges(), np.random.default_rng(5)
    fast = e[:-1][::-1] >= 0.625 * (1 - 1e-9)
    G = len(fast)

    def save(kind, a, cons, x, k, cfg):
        phi, D = rng.uniform(0.5, 1.5, (len(cons), G)), np.array([[c["D1"], c["D2"]] for c in cons])
        tr = np.where(fast, 1 / (3 * D[:, :1]), 1 / (3 * D[:, 1:])) * rng.uniform(0.6, 1.4, (len(cons), G))
        for b in (fast, ~fast):                                                # the flux average of Str gives the two-group D
            tr[:, b] *= (1 / (3 * D[:, 0 if b is fast else 1]) / ((phi * tr)[:, b].sum(1) / phi[:, b].sum(1)))[:, None]
        s1 = np.zeros((len(cons), G, G))
        s1[:, np.arange(G), np.arange(G)] = 0.3 * tr * phi
        f = tmp_path / f"{rc.name_of(kind, a)}.json"
        np.savez(f.with_suffix(".npz"), flux=phi, total=1.3 * tr * phi, flux_analog=phi, scatter_p1=s1, edges_ascending=e)
        f.write_text(json.dumps({"kind": kind, "args": list(a), "mc": list(rc.MC[kind]), "openmc_version": "t", "library": "t", "cfg": cfg, "constants": cons, "x1_tracklength": x, "k_eff": k, "k_eff_std": 3e-4}))
    for f in sorted(IN_DIR.glob("rcfg_*.json")):
        r, i = json.loads(f.read_text()), int(f.stem[-3:])
        m, pick = r["core"]["nodes"], lambda c: {k: float(c[k]) for k in d2.KEYS}
        cons = [{k: float(np.ravel(r["core"]["mesh_group_constants"][k])[q]) for k in d2.KEYS} for q in range(m * m)]
        for q in (0, 1):
            save("refl", (i, q), cons, T[f"{f.stem}/core"], r["core"]["k_eff"], r["cfg"])
        for t in range(r["cfg"]["n_types"]):
            save("rlat", (i, t), [pick(r["ref_types"][str(t)])], T[f"{f.stem}/t{t}"], 1.3, r["cfg"])
        save("rsc", (i,), [pick(r["reflector"]["supercell_fuel_node"])] + [pick(c) for c in r["reflector"]["ring_constants"]], T[f"{f.stem}/supercell"], 1.0, r["cfg"])
    out = ac.diffusion(merges=(1, 8))
    ref = {p["id"]: p["tallied"] for p in json.loads((ROOT / "models/tallied_reflected.json").read_text())["per_config"]}
    for row in out["per_core"]:
        q = row["results"]["present/fast_only"]
        assert q["spatial"] == pytest.approx(ref[row["id"]]["spatial"], abs=1e-5) and q["total"] == pytest.approx(ref[row["id"]]["classical"], abs=1e-5)
        inv, cur = row["results"]["inverse/fast_only"], row["results"]["current/fast_only"]
        assert inv["mean_D1_over_present_fuel"] > 1 and inv["spatial"] < q["spatial"]                                  # larger D, more leakage
        assert cur["spatial"] == pytest.approx(inv["spatial"], abs=1e-6)                                              # no transfer between groups in these rates
        assert 0 < inv["share_of_spatial_removed"] < 1
    g = out["mean_spatial_term_by_number_of_groups_pcm"]
    assert "172" in g and len(g) == 2
    a, b = g["172"], next(v for k, v in g.items() if k != "172")
    assert a["present/fast_only"] == pytest.approx(b["present/fast_only"], abs=1e-6) and a["inverse/fast_only"] < b["inverse/fast_only"]
