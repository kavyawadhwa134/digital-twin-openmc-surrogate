"""Two-group finite-difference diffusion solver for a 2-D assembly colorset.

Same discretisation as the original solve_core_pipeline.solve_two_group (cell-centred, harmonic-mean
face diffusion coefficients, reflective (default) or vacuum/Marshak outer boundary, chi = [1, 0], power iteration with one sparse
LU per group), but with a vectorised matrix assembly so that thousands of solves (uncertainty
ensembles, campaigns) are cheap.

solve(gc, n_cell, pitch_cm)
    gc: per-assembly constants, a dict name -> (nA, nA) array indexed [j][i] (y-up), for
        D1, D2, Sa1, Sa2, nuSf1, nuSf2, Sf1, Sf2, Ss1to2, Ss2to1.
        Non-fissile nodes (reflector) have nuSf = Sf = 0.
    bc: "reflective" (colorsets) or "vacuum" (zero incoming partial current; reflected cores).
    returns k_eff, assembly fission-power map (mean 1 over fissile nodes), outer iterations.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

KEYS = ["D1", "D2", "Sa1", "Sa2", "nuSf1", "nuSf2", "Sf1", "Sf2", "Ss1to2", "Ss2to1"]


def _expand(a, n_cell):
    return np.kron(np.asarray(a, dtype=float), np.ones((n_cell, n_cell)))


def _matrix(D, removal, h, bc="reflective"):
    N = D.shape[0]
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    diag = np.ascontiguousarray(removal * h * h)
    d = diag.reshape(-1)
    # horizontal faces (j,i)-(j,i+1) and vertical faces (j,i)-(j+1,i)
    for a, b, Da, Db in (
        (idx[:, :-1], idx[:, 1:], D[:, :-1], D[:, 1:]),
        (idx[:-1, :], idx[1:, :], D[:-1, :], D[1:, :]),
    ):
        Df = 2.0 * Da * Db / (Da + Db)
        a, b, Df = a.ravel(), b.ravel(), Df.ravel()
        rows += [a, b]
        cols += [b, a]
        vals += [-Df, -Df]
        d[a] += Df
        d[b] += Df
    if bc == "vacuum":
        # Marshak (zero incoming partial current) at every outer face: J*h = 2 D h / (4 D + h) * phi_c
        Db = 2.0 * D * h / (4.0 * D + h)
        for sl in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
            d[idx[sl].ravel()] += Db[sl].ravel()
    elif bc != "reflective":
        raise ValueError(bc)
    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(d)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(N * N, N * N))
    return csc_matrix(A)


def solve(gc, n_cell, pitch_cm, tol=1e-8, max_outer=2000, bc="reflective"):
    nA = np.asarray(gc["D1"]).shape[0]
    N = nA * n_cell
    h = pitch_cm / n_cell
    cm = {k: _expand(gc[k], n_cell) for k in KEYS}
    lu = [splu(_matrix(cm["D1"], cm["Sa1"] + cm["Ss1to2"], h, bc)),
          splu(_matrix(cm["D2"], cm["Sa2"] + cm["Ss2to1"], h, bc))]
    nSf1, nSf2 = cm["nuSf1"].ravel(), cm["nuSf2"].ravel()
    S12, S21 = cm["Ss1to2"].ravel(), cm["Ss2to1"].ravel()
    h2 = h * h
    phi1 = np.ones(N * N)
    phi2 = np.ones(N * N)
    k = 1.0
    F = (nSf1 * phi1 + nSf2 * phi2) * h2
    it = 0
    for it in range(1, max_outer + 1):
        phi1 = lu[0].solve(F / k + S21 * phi2 * h2)
        phi2 = lu[1].solve(S12 * phi1 * h2)
        Fn = (nSf1 * phi1 + nSf2 * phi2) * h2
        kn = k * Fn.sum() / F.sum()
        err_k = abs(kn - k)
        err_s = np.max(np.abs(Fn / Fn.sum() - F / F.sum()))
        k, F = kn, Fn
        if err_k < tol and err_s < tol:
            break
    fis = ((cm["Sf1"].ravel() * phi1 + cm["Sf2"].ravel() * phi2) * h2).reshape(N, N)
    P = fis.reshape(nA, n_cell, nA, n_cell).sum(axis=(1, 3))
    fuel = (np.asarray(gc["nuSf1"]) + np.asarray(gc["nuSf2"])) > 0   # normalise over fissile nodes only
    return float(k), P / P[fuel].mean(), it


def gc_from_types(layout, gc_by_type):
    """Per-assembly arrays from a type layout (y-up) and {type_index: constants dict}."""
    layout = np.asarray(layout)
    return {k: np.vectorize(lambda t, k=k: gc_by_type[int(t)][k])(layout) for k in KEYS}
