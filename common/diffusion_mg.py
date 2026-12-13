"""Multigroup finite-difference diffusion solver for 2-D Cartesian cores (fast-reactor pilot).

Same spatial discretisation as diffusion2g.py (cell-centred, harmonic-mean face diffusion coefficients,
reflective or Marshak vacuum outer boundary, one sparse LU per group), generalised to G groups with a full
scattering matrix and a fission spectrum chi.

Neutron balance in group g:

    -div D_g grad phi_g + Sigma_r,g phi_g
        = sum_{g' != g} nuSigma_s,g'->g phi_g' + chi_g / k * sum_g' nuSigma_f,g' phi_g'

Constants for one node (dict of numpy arrays, group index 0 = highest energy):
    D (G,), Sr (G,) removal, nuSf (G,), Sf (G,), chi (G,), S (G, G) nu-scatter matrix S[g_from, g_to]
    (only its off-diagonal part is used). Non-fissile nodes (reflector) have nuSf = Sf = 0.

Removal is supplied, not formed as Sigma_t - Sigma_s,gg: in a fast spectrum scattering is ~30x absorption,
so that difference of two separately estimated Monte Carlo tallies amplifies a 0.1 % estimator mismatch
into a percent-level removal error. The pilot uses Sigma_r = Sigma_a + sum_{h!=g} Sigma_s,g->h
- (nuSigma_s,g->g - Sigma_s,g->g): absorption + out-scatter counted in events, minus the in-group (n,xn) excess;
the (n,xn) multiplicity enters through the nu-scatter in-scatter source (see run_sfr_mg_sweep.py).

solve(nodes, n_cell, pitch_cm, bc)
    nodes: (nA, nA) nested list/array of node constant dicts, indexed [j][i] (y-up).
    returns k_eff, node fission-power map (mean 1 over fissile nodes), outer iterations.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu

from diffusion2g import _matrix

FIELDS = ("D", "Sr", "nuSf", "Sf", "chi", "S")


def _stack(nodes):
    nodes = np.asarray(nodes, dtype=object)
    nA = nodes.shape[0]
    G = len(nodes[0, 0]["D"])
    out = {}
    for f in ("D", "Sr", "nuSf", "Sf", "chi"):
        out[f] = np.array([[np.asarray(nodes[j, i][f], float) for i in range(nA)] for j in range(nA)])  # (nA,nA,G)
    out["S"] = np.array([[np.asarray(nodes[j, i]["S"], float) for i in range(nA)] for j in range(nA)])  # (nA,nA,G,G)
    return out, nA, G


def _expand(a, n_cell):
    """(nA, nA, ...) node array -> (N, N, ...) cell array."""
    a = np.repeat(a, n_cell, axis=0)
    return np.repeat(a, n_cell, axis=1)


def solve(nodes, n_cell, pitch_cm, bc="reflective", tol=1e-8, max_outer=5000):
    c, nA, G = _stack(nodes)
    N = nA * n_cell
    h = pitch_cm / n_cell
    h2 = h * h
    cell = {f: _expand(v, n_cell) for f, v in c.items()}
    S = cell["S"].reshape(N * N, G, G)
    removal = cell["Sr"].reshape(N * N, G)
    S = S * (1.0 - np.eye(G))                    # in-group term is already inside the removal
    D = cell["D"]
    lu = [splu(_matrix(D[:, :, g], removal[:, g].reshape(N, N), h, bc)) for g in range(G)]
    nuSf = cell["nuSf"].reshape(N * N, G)
    chi = cell["chi"].reshape(N * N, G)
    fissile = nuSf.sum(axis=1) > 0
    # nodes without fission get chi = 0 (no source there anyway)
    chi = np.where(fissile[:, None], chi, 0.0)

    phi = np.ones((N * N, G))
    k = 1.0
    F = (nuSf * phi).sum(axis=1) * h2
    it = 0
    for it in range(1, max_outer + 1):
        for g in range(G):                      # Gauss-Seidel over groups (up-scatter uses latest flux)
            src = chi[:, g] * F / k
            ins = np.einsum("ng,ng->n", S[:, :, g], phi)
            phi[:, g] = lu[g].solve(src + ins * h2)
        Fn = (nuSf * phi).sum(axis=1) * h2
        kn = k * Fn.sum() / F.sum()
        err_k = abs(kn - k)
        err_s = np.max(np.abs(Fn / Fn.sum() - F / F.sum()))
        k, F = kn, Fn
        if err_k < tol and err_s < tol:
            break
    fis = ((cell["Sf"].reshape(N * N, G) * phi).sum(axis=1) * h2).reshape(N, N)
    P = fis.reshape(nA, n_cell, nA, n_cell).sum(axis=(1, 3))
    fuel = c["nuSf"].sum(axis=2) > 0
    return float(k), P / P[fuel].mean(), it


def kinf(node):
    """Infinite-medium multigroup eigenvalue of one node's constants (same balance as solve())."""
    S = np.asarray(node["S"], float) * (1.0 - np.eye(len(node["D"])))
    A = np.diag(np.asarray(node["Sr"], float)) - S.T          # A phi = chi nuSf.phi / k
    M = np.outer(np.asarray(node["chi"], float), np.asarray(node["nuSf"], float))
    return float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(A, M)))))


def k_buckling(node, B2):
    """Fundamental-mode eigenvalue of a homogeneous medium with geometric buckling B2 (cm^-2)."""
    S = np.asarray(node["S"], float) * (1.0 - np.eye(len(node["D"])))
    A = np.diag(np.asarray(node["Sr"], float) + np.asarray(node["D"], float) * B2) - S.T
    M = np.outer(np.asarray(node["chi"], float), np.asarray(node["nuSf"], float))
    return float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(A, M)))))
