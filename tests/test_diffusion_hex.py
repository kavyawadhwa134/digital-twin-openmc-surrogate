"""Verification of the hexagonal (triangular-mesh) multigroup diffusion solver used for the VTR-type cores."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion_hex as dh  # noqa: E402
import diffusion_mg as dmg  # noqa: E402


def _six_group(seed=7, fissile=True):
    G = 6
    r = np.random.default_rng(seed)
    S = np.zeros((G, G))
    for g in range(G):
        S[g, g] = 0.15 + 0.05 * r.random()
        for h in range(g + 1, min(G, g + 3)):
            S[g, h] = 0.01 * r.random()
    S[5, 4] = 2e-4
    Sr = S.sum(axis=1) - np.diag(S) + 0.003 + 0.004 * r.random(G)
    f = 1.0 if fissile else 0.0
    return {"D": 1.2 + 0.8 * r.random(G), "Sr": Sr, "nuSf": f * (0.004 + 0.006 * r.random(G)),
            "Sf": f * (0.002 + 0.002 * r.random(G)), "chi": np.array([0.2, 0.35, 0.25, 0.15, 0.05, 0.0]), "S": S}


def test_mesh_counts_and_rings():
    keys = dh.hex_rings(4)
    assert len(keys) == 1 + 6 + 12 + 18 and len(set(keys)) == len(keys)
    assert [dh.ring_of(*k) for k in keys] == sorted(dh.ring_of(*k) for k in keys)
    mesh = dh.build_mesh(keys, 3, 12.0)
    assert len(mesh["tri_node"]) == 6 * 9 * len(keys)
    # every exposed hex side carries n_sub triangle edges
    exposed = sum(1 for (q, r) in keys for dq, dr in dh.NEIGHBOURS if (q + dq, r + dr) not in set(keys))
    assert mesh["n_outer"].sum() == exposed * 3


def test_uniform_reflective_is_infinite_medium():
    node = _six_group()
    nodes = {k: node for k in dh.hex_rings(3)}
    k, P, _ = dh.solve(nodes, 2, 12.0, bc="reflective", tol=1e-12)
    assert abs(k - dmg.kinf(node)) * 1e5 < 1e-4
    assert max(abs(v - 1.0) for v in P.values()) < 1e-9


def test_dirichlet_hexagon_eigenvalue():
    # one group, D = Sa = nuSf = 1 on a unit-side hexagon: 1/k - 1 = lambda_1 of the Dirichlet Laplacian.
    # Reference 7.15534 (unit side): Richardson limit of this scheme, consistent with an independent masked
    # square-grid finite-difference solve (first-order, 7.129 at h = 0.005, rising toward ~7.16).
    node = {"D": [1.0], "Sr": [1.0], "nuSf": [1.0], "Sf": [1.0], "chi": [1.0], "S": [[0.0]]}
    lam = []
    for n in (8, 16, 32):
        k, _, _ = dh.solve({(0, 0): node}, n, np.sqrt(3.0), bc="zero", tol=1e-12)
        lam.append(1.0 / k - 1.0)
    ratio = (lam[1] - lam[0]) / (lam[2] - lam[1])
    assert 3.4 < ratio < 4.3                          # second order
    rich = lam[2] + (lam[2] - lam[1]) / (ratio - 1.0)
    assert abs(rich / 7.15534 - 1.0) < 1e-4


def test_sixfold_symmetry_vacuum():
    fuel_a, fuel_b, refl = _six_group(7), _six_group(11), _six_group(3, fissile=False)
    nodes = {}
    for q, r in dh.hex_rings(5):
        ring = dh.ring_of(q, r)
        nodes[(q, r)] = fuel_a if ring <= 1 else fuel_b if ring <= 3 else refl
    k, P, _ = dh.solve(nodes, 2, 12.0, bc="vacuum", tol=1e-12)
    for key, v in P.items():
        assert abs(P[dh.rotate60(*key)] - v) < 1e-8
    assert 0.0 < k < 5.0


def test_heterogeneous_mesh_convergence_second_order():
    fuel, refl = _six_group(7), _six_group(3, fissile=False)
    nodes = {key: (fuel if dh.ring_of(*key) <= 2 else refl) for key in dh.hex_rings(4)}
    ks = [dh.solve(nodes, n, 12.0, bc="vacuum", tol=1e-11)[0] for n in (2, 4, 8)]
    assert abs(ks[2] - ks[1]) < 0.4 * abs(ks[1] - ks[0])


def test_neutron_balance_closes():
    # production / k = absorption-type removal + leakage through Marshak outer edges (scatter terms cancel)
    fuel, refl = _six_group(7), _six_group(3, fissile=False)
    nodes = {key: (fuel if dh.ring_of(*key) <= 1 else refl) for key in dh.hex_rings(3)}
    k, _, _, phi, mesh = dh.solve(nodes, 3, 12.0, bc="vacuum", tol=1e-12, return_flux=True)
    keys = mesh["keys"]
    tn = mesh["tri_node"]
    area = np.sqrt(3) / 4 * mesh["a"] ** 2
    st = lambda f: np.array([np.asarray(nodes[key][f], float) for key in keys])[tn]
    S = np.array([np.asarray(nodes[key]["S"], float) * (1 - np.eye(6)) for key in keys])[tn]
    prod = (st("nuSf") * phi).sum() * area
    # net loss from each group = removal - in-scatter from other groups; summed over groups
    rem = (st("Sr") * phi).sum() * area - np.einsum("ngh,ng->", S, phi) * area
    D = st("D")
    delta = mesh["a"] / (2 * np.sqrt(3))
    leak = (mesh["n_outer"][:, None] * D * mesh["a"] / (delta + 2 * D) * phi).sum()
    assert abs(prod / k - (rem + leak)) / (prod / k) < 1e-9


def test_against_independent_finite_elements():
    # Reference: quadratic finite elements on triangles, converged, written independently of this module (code review,
    # 22 Dec 2026). A strong check of the interface average of D and of the node power (Sf-weighted, fissile mean 1).
    fuel, refl = _six_group(7), _six_group(3, fissile=False)
    nodes = {key: (fuel if dh.ring_of(*key) <= 2 else refl) for key in dh.hex_rings(4)}
    out = [dh.solve(nodes, n, 12.0, bc="vacuum", tol=1e-11)[:2] for n in (4, 8, 16)]

    def limit(a, b, c):
        return c + (c - b) / ((b - a) / (c - b) - 1.0)

    assert abs(limit(*[o[0] for o in out]) - 0.5471558) < 3e-6
    assert abs(limit(*[o[1][(0, 0)] for o in out]) / 1.55504 - 1.0) < 2e-4
    assert abs(limit(*[o[1][(-2, 2)] for o in out]) / 0.71382 - 1.0) < 2e-4


def test_mesh_of_another_layout_is_rejected():
    node = _six_group()
    keys = dh.hex_rings(2)
    mesh = dh.build_mesh(keys, 2, 12.0)
    dh.solve({k: node for k in keys}, 2, 12.0, mesh=mesh)
    for args in (({k: node for k in keys[::-1]}, 2, 12.0), ({k: node for k in keys}, 3, 12.0), ({k: node for k in keys}, 2, 11.0)):
        with pytest.raises(ValueError):
            dh.solve(*args, mesh=mesh)
