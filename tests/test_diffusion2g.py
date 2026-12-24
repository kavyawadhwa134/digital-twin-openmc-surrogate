"""The 2-group diffusion solver must reproduce analytic limits and the original implementation."""
import json
from pathlib import Path

import numpy as np
import pytest

import diffusion2g as d2

ROOT = Path(__file__).resolve().parents[1]


def uniform_gc(nA, gc):
    return {k: np.full((nA, nA), gc[k]) for k in d2.KEYS}


GC = dict(D1=1.4, D2=0.4, Sa1=0.010, Sa2=0.080, nuSf1=0.006, nuSf2=0.12, Sf1=0.0025, Sf2=0.048,
          Ss1to2=0.018, Ss2to1=0.0)


def k_inf_analytic(g):
    r1 = g["Sa1"] + g["Ss1to2"]
    r2 = g["Sa2"] + g["Ss2to1"]
    return (g["nuSf1"] + g["nuSf2"] * g["Ss1to2"] / r2) / (r1 - g["Ss2to1"] * g["Ss1to2"] / r2)


@pytest.mark.parametrize("nA", [2, 3, 5])
def test_uniform_core_equals_infinite_medium(nA):
    k, P, _ = d2.solve(uniform_gc(nA, GC), 4, 8.89)
    assert abs(k - k_inf_analytic(GC)) < 1e-9
    assert np.allclose(P, 1.0, atol=1e-9)


def test_power_map_is_normalised_and_symmetric():
    A = {k: np.full((3, 3), v) for k, v in GC.items()}
    B = {k: v * 1.15 for k, v in GC.items()}
    gc = {k: np.where(np.indices((3, 3)).sum(0) % 2 == 0, A[k], B[k]) for k in d2.KEYS}
    k, P, _ = d2.solve(gc, 6, 8.89)
    assert abs(P.mean() - 1.0) < 1e-12
    assert np.allclose(P, P.T, atol=1e-9) and np.allclose(P, P[::-1, ::-1], atol=1e-9)


@pytest.mark.skipif(not (ROOT / "data/processed/core_colorset_reference.json").exists(),
                    reason="reference data not generated")
def test_matches_original_solver_on_headline_case():
    from solve_core_pipeline import gc_subset, solve_two_group
    ref = json.loads((ROOT / "data/processed/core_colorset_reference.json").read_text())
    types = np.array([["A" if (i + j) % 2 == 0 else "B" for i in range(3)] for j in range(3)])
    gcs = {l: gc_subset(ref["gc_" + l]) for l in "AB"}
    pitch = ref["lattice_n"] * ref["state_common"]["pin_pitch_cm"]
    k0, P0, _ = solve_two_group(types, gcs, pitch)
    layout = np.array([[0 if types[j, i] == "A" else 1 for i in range(3)] for j in range(3)])
    k1, P1, _ = d2.solve(d2.gc_from_types(layout, {0: gcs["A"], 1: gcs["B"]}), 10, pitch)
    assert abs(k1 - k0) * 1e5 < 1e-6
    assert np.max(np.abs(P1 - P0)) < 1e-10


def test_ref_noise_sigma_zero_and_positive():
    """Reference-constant noise propagation: zero noise -> zero spread; positive noise -> positive spread."""
    import numpy as np
    import analyze_core_campaign as acc
    gc = {k: 0.0 for k in d2.KEYS}
    gc.update(D1=1.4, D2=0.4, Sa1=0.009, Sa2=0.08, nuSf1=0.006, nuSf2=0.11, Sf1=0.0024, Sf2=0.045,
              Ss1to2=0.017, Ss2to1=0.001)
    layout = np.array([[0, 1], [1, 0]])
    n = len(d2.KEYS)
    sk, sp = acc.ref_noise_sigma({0: gc, 1: gc}, layout, 8.9, np.zeros((n, n)))
    assert sk < 1e-6 and sp < 1e-9
    sk, sp = acc.ref_noise_sigma({0: gc, 1: gc}, layout, 8.9, np.eye(n) * 1e-6)
    assert 1 < sk < 500 and sp > 0
    # the first-order result must agree with random perturbed solves
    rng = np.random.default_rng(0)
    ks = [d2.solve(d2.gc_from_types(layout, {t: {k: v * (1 + rng.normal(0, 1e-3)) for k, v in gc.items()} for t in (0, 1)}),
                   acc.CELLS, 8.9)[0] for _ in range(400)]
    assert abs(np.std(ks, ddof=1) * 1e5 / sk - 1) < 0.12


def _bare(nA, D=1.0):
    one = np.ones((nA, nA))
    return {"D1": D * one, "D2": D * one, "Sa1": 0.010 * one, "Sa2": 0.080 * one,
            "nuSf1": 0.006 * one, "nuSf2": 0.110 * one, "Sf1": 0.0025 * one, "Sf2": 0.045 * one,
            "Ss1to2": 0.017 * one, "Ss2to1": 0.0 * one}


def test_vacuum_bare_square_matches_buckling_formula():
    """Equal D in both groups -> separable cosine mode; Marshak BC ~ extrapolation distance 2D per side."""
    nA, pitch, D = 5, 30.0, 1.0
    gc = _bare(nA, D)
    k, P, _ = d2.solve(gc, 40, pitch, bc="vacuum")
    a_e = nA * pitch + 4.0 * D
    B2 = 2.0 * (np.pi / a_e) ** 2
    r2 = 0.080 + D * B2
    k_an = (0.006 * r2 + 0.110 * 0.017) / ((0.010 + 0.017 + D * B2) * r2)
    assert abs(k - k_an) * 1e5 < 30
    k_refl, _, _ = d2.solve(gc, 10, pitch)
    assert k < k_refl
    assert np.allclose(P, P.T) and np.allclose(P, P[::-1, ::-1])


def test_vacuum_reflector_nodes_and_fuel_normalisation():
    nA = 5
    gc = _bare(nA)
    refl = np.ones((nA, nA), bool)
    refl[1:-1, 1:-1] = False                      # 3x3 fuel inside a one-node water ring
    for k_ in ("nuSf1", "nuSf2", "Sf1", "Sf2"):
        gc[k_] = np.where(refl, 0.0, gc[k_])
    gc["Sa2"] = np.where(refl, 0.02, gc["Sa2"])
    k, P, _ = d2.solve(gc, 8, 20.0, bc="vacuum")
    assert np.all(P[refl] == 0)
    assert abs(P[~refl].mean() - 1.0) < 1e-12
    assert P[2, 2] > P[1, 1]                      # centre peaks, corners lowest
