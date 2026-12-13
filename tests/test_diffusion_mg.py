"""Verification of the multigroup diffusion solver (fast-reactor pilot)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
import diffusion_mg as dmg  # noqa: E402


def _two_group(seed):
    r = np.random.default_rng(seed)
    return {"D1": 1.4 + 0.1 * r.random(), "D2": 0.40 + 0.05 * r.random(), "Sa1": 0.010 + 0.002 * r.random(),
            "Sa2": 0.08 + 0.02 * r.random(), "nuSf1": 0.006 + 0.002 * r.random(), "nuSf2": 0.12 + 0.03 * r.random(),
            "Sf1": 0.0025, "Sf2": 0.05, "Ss1to2": 0.017 + 0.002 * r.random(), "Ss2to1": 0.001 * r.random()}


def _as_mg(c):
    # in-group entries are arbitrary (ignored by the solver): removal carries them
    S = np.array([[0.3, c["Ss1to2"]], [c["Ss2to1"], 0.9]])
    Sr = np.array([c["Sa1"] + c["Ss1to2"], c["Sa2"] + c["Ss2to1"]])
    return {"D": np.array([c["D1"], c["D2"]]), "Sr": Sr, "nuSf": np.array([c["nuSf1"], c["nuSf2"]]),
            "Sf": np.array([c["Sf1"], c["Sf2"]]), "chi": np.array([1.0, 0.0]), "S": S}


def test_two_group_equivalence_reflective_and_vacuum():
    types = {0: _two_group(1), 1: _two_group(2), 2: _two_group(3)}
    layout = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    for bc in ("reflective", "vacuum"):
        k2, P2, _ = d2.solve(d2.gc_from_types(layout, types), 6, 21.0, tol=1e-11, bc=bc)
        nodes = [[_as_mg(types[int(t)]) for t in row] for row in layout]
        km, Pm, _ = dmg.solve(nodes, 6, 21.0, bc=bc, tol=1e-11)
        assert abs(km - k2) * 1e5 < 1e-4, (bc, km, k2)
        assert np.max(np.abs(Pm - P2)) < 1e-7


def _six_group():
    G = 6
    r = np.random.default_rng(7)
    S = np.zeros((G, G))
    for g in range(G):
        S[g, g] = 0.15 + 0.05 * r.random()
        for h in range(g + 1, min(G, g + 3)):
            S[g, h] = 0.01 * r.random()
    S[5, 4] = 2e-4                                   # a little up-scatter
    Sr = S.sum(axis=1) - np.diag(S) + 0.003 + 0.004 * r.random(G)   # out-scatter + absorption
    return {"D": 1.2 + 0.8 * r.random(G), "Sr": Sr, "nuSf": 0.004 + 0.006 * r.random(G),
            "Sf": 0.002 + 0.002 * r.random(G), "chi": np.array([0.2, 0.35, 0.25, 0.15, 0.05, 0.0]), "S": S}


def test_infinite_medium_matches_matrix_eigenvalue():
    node = _six_group()
    k, P, _ = dmg.solve([[node] * 3] * 3, 4, 15.0, bc="reflective", tol=1e-11)
    assert abs(k - dmg.kinf(node)) * 1e5 < 1e-3
    assert np.max(np.abs(P - 1.0)) < 1e-9


def test_bare_square_converges_to_buckling_solution():
    node = _six_group()
    nA, pitch = 5, 14.0
    L = nA * pitch
    ks = []
    for n_cell in (4, 8, 16):
        k, _, _ = dmg.solve([[node] * nA] * nA, n_cell, pitch, bc="vacuum", tol=1e-10)
        ks.append(k)
    # mesh convergence: differences shrink ~4x per refinement (second order)
    d1, d2_ = abs(ks[1] - ks[0]), abs(ks[2] - ks[1])
    assert d2_ < 0.4 * d1
    # Marshak boundary ~ extrapolation distance 2D per group; compare with the buckling eigenvalue using
    # a group-averaged extrapolation (loose tolerance: the analytic model is itself approximate)
    Dm = float(np.mean(node["D"]))
    B2 = 2 * (np.pi / (L + 4 * Dm)) ** 2
    assert abs(ks[2] - dmg.k_buckling(node, B2)) * 1e5 < 300
