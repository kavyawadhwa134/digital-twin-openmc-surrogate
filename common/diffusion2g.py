"""Two-group finite-difference diffusion solver for a 2-D assembly colorset.

Same discretisation as the original solve_core_pipeline.solve_two_group (cell-centred, harmonic-mean
face diffusion coefficients, reflective (default) or vacuum outer boundary, chi = [1, 0], power iteration with one sparse
LU per group), but with a vectorised matrix assembly so that thousands of solves (uncertainty
ensembles, campaigns) are cheap.

solve(gc, n_cell, pitch_cm)
    gc: per-assembly constants, a dict name -> (nA, nA) array indexed [j][i] (y-up), for
        D1, D2, Sa1, Sa2, nuSf1, nuSf2, Sf1, Sf2, Ss1to2, Ss2to1. Every constant must be finite.
        Non-fissile nodes (reflector) have nuSf = Sf = 0.
    bc: "reflective" (colorsets) or "vacuum": -D dphi/dn = gamma*phi on every outer face (reflected cores).
    gamma: coefficient of the vacuum condition; gamma = 0.5 (the default) is Marshak, zero incoming partial current.
        The IAEA benchmarks use 0.4692. gamma != 0.5 is accepted only with bc="vacuum".
    Void nodes (D1 = D2 = 0 and every other constant 0) are allowed with bc="vacuum": they carry no flux, and every face
        between a non-void node and a void node gets the vacuum condition (staircase core boundaries, used only by
        the IAEA-2D verification test; production calculations have no void nodes). Any other node with D1 <= 0 or
        D2 <= 0, a non-finite constant, or a void node with bc="reflective" raises ValueError.
    return_flux: if True, also return the cell fluxes phi1, phi2 as (nA*n_cell, nA*n_cell) arrays [j][i] (y-up), in the
        arbitrary normalisation of the power iteration.
    returns k_eff, assembly fission-power map (mean 1 over fissile nodes), outer iterations[, phi1, phi2].

Without void nodes and with gamma = 0.5 (every production calculation) solve() builds the operator with
_matrix_marshak, the original expressions unchanged, so those results are bitwise identical to the original solver's.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

KEYS = ["D1", "D2", "Sa1", "Sa2", "nuSf1", "nuSf2", "Sf1", "Sf2", "Ss1to2", "Ss2to1"]


def _expand(a, n_cell):
    return np.kron(np.asarray(a, dtype=float), np.ones((n_cell, n_cell)))


def _check_boundary(bc, gamma):
    if bc not in ("reflective", "vacuum"):
        raise ValueError(f"bc must be 'reflective' or 'vacuum', not {bc!r}")
    if gamma != 0.5:
        if bc != "vacuum":
            raise ValueError(f"gamma = {gamma!r} with bc={bc!r}: gamma applies to bc='vacuum' only")
        if not 0.0 < gamma < np.inf:
            raise ValueError(f"gamma must be positive and finite, not {gamma!r}")


def _void_nodes(gc, bc):
    """Validate the constants; return the (nA, nA) mask of void nodes, or None when there is none."""
    c = np.array([gc[k] for k in KEYS], dtype=float)                       # (10, nA, nA)
    if not np.isfinite(c).all():
        raise ValueError("non-finite group constants: "
                         + ", ".join(k for k, v in zip(KEYS, c) if not np.isfinite(v).all()))
    D = c[:2]
    if (D > 0.0).all():
        return None
    if (D < 0.0).any():
        raise ValueError("negative diffusion coefficient")
    void = D[0] == 0.0
    if (void != (D[1] == 0.0)).any():
        raise ValueError("D1 = 0 and D2 = 0 must coincide: a void node has both zero, every other node neither")
    if (c[2:, void] != 0.0).any():
        raise ValueError("a void node (D1 = D2 = 0) must have every other constant 0")
    if bc != "vacuum":
        raise ValueError("void nodes (D1 = D2 = 0) need bc='vacuum'")
    return void


def _matrix_marshak(D, removal, h, bc):
    """The original operator (no void cells; Marshak vacuum condition), expression for expression, so that every
    production result stays bitwise identical."""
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


def _vacuum_face(D, h, gamma):
    """Leakage coefficient J*h/phi_c of a cell face with -D dphi/dn = gamma*phi on it. The face is h/2 from the cell
    centre: J = 2 D (phi_c - phi_s) / h = gamma phi_s, so J*h = 2 gamma D h / (2 D + gamma h) * phi_c. At gamma = 0.5
    this is bitwise the Marshak form 2 D h / (4 D + h) (the two differ by exact factors of 2); it is 0 where D = 0."""
    return gamma * 2.0 * D * h / (2.0 * D + gamma * h)


def _matrix(D, removal, h, bc="reflective", gamma=0.5, allow_void=False):
    """Sparse one-group operator (cell balance times h^2) on an N x N mesh of diffusion coefficients D and removal.

    D must be finite and positive. D = 0 marks a void cell (identity row, no coupling, and the vacuum condition on its
    faces to non-void cells); it is accepted only with allow_void=True, which solve() passes after checking that its
    void nodes have D1 = D2 = 0 and no other constant. Direct callers (diffusion_mg) thus fail loudly on D <= 0.
    """
    _check_boundary(bc, gamma)
    if not np.isfinite(D).all():
        raise ValueError("non-finite diffusion coefficient")
    void = D <= 0.0
    if not void.any():
        if gamma == 0.5:
            return _matrix_marshak(D, removal, h, bc)
    elif not allow_void:
        raise ValueError("diffusion coefficient <= 0: void cells (D = 0) are accepted only via solve()")
    elif (D < 0.0).any():
        raise ValueError("negative diffusion coefficient")
    elif bc != "vacuum":
        raise ValueError("void cells (D = 0) need bc='vacuum'")
    # general operator: vacuum coefficient gamma != 0.5 and/or void cells
    N = D.shape[0]
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    d = np.ascontiguousarray(removal * h * h).reshape(-1)
    v = void.ravel()
    Dc = np.ravel(D)
    face = _vacuum_face(Dc, h, gamma) if bc == "vacuum" else None
    for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])):
        a, b = a.ravel(), b.ravel()
        live = ~(v[a] | v[b])                                  # face between two non-void cells
        Da, Db = Dc[a], Dc[b]
        Df = np.where(live, 2.0 * Da * Db / np.where(live, Da + Db, 1.0), 0.0)
        rows += [a, b]
        cols += [b, a]
        vals += [-Df, -Df]
        d[a] += Df
        d[b] += Df
        if face is not None:                                   # staircase edge: vacuum condition towards a void cell
            m = a[v[b] & ~v[a]]
            d[m] += face[m]
            m = b[v[a] & ~v[b]]
            d[m] += face[m]
    if face is not None:                                       # every outer face of the mesh
        for sl in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
            e = idx[sl].ravel()
            d[e] += face[e]
    d[v] = 1.0                                                 # void cells: phi = 0 (no source, no coupling)
    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(d)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(N * N, N * N))
    return csc_matrix(A)


def solve(gc, n_cell, pitch_cm, tol=1e-8, max_outer=2000, bc="reflective", gamma=0.5, return_flux=False):
    _check_boundary(bc, gamma)
    void = _void_nodes(gc, bc)
    nA = np.asarray(gc["D1"]).shape[0]
    N = nA * n_cell
    h = pitch_cm / n_cell
    cm = {k: _expand(gc[k], n_cell) for k in KEYS}
    if void is None and gamma == 0.5:                          # every production calculation: original operator
        lu = [splu(_matrix_marshak(cm["D1"], cm["Sa1"] + cm["Ss1to2"], h, bc)),
              splu(_matrix_marshak(cm["D2"], cm["Sa2"] + cm["Ss2to1"], h, bc))]
    else:
        lu = [splu(_matrix(cm["D1"], cm["Sa1"] + cm["Ss1to2"], h, bc, gamma, allow_void=True)),
              splu(_matrix(cm["D2"], cm["Sa2"] + cm["Ss2to1"], h, bc, gamma, allow_void=True))]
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
    if return_flux:
        return float(k), P / P[fuel].mean(), it, phi1.reshape(N, N), phi2.reshape(N, N)
    return float(k), P / P[fuel].mean(), it


def gc_from_types(layout, gc_by_type):
    """Per-assembly arrays from a type layout (y-up) and {type_index: constants dict}."""
    layout = np.asarray(layout)
    return {k: np.vectorize(lambda t, k=k: gc_by_type[int(t)][k])(layout) for k in KEYS}
