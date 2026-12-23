"""Multigroup finite-difference diffusion on hexagonal assemblies (triangular mesh), for the VTR-type cores.

Same neutron balance and constants format as diffusion_mg.py (removal supplied, nu-scatter matrix with the
in-group term inside the removal, chi, nuSf, Sf, D), on a hexagonal layout instead of a square one.

Mesh. Each hexagonal node (flat-to-flat pitch P, side s = P / sqrt(3)) is split into 6 n^2 equilateral triangles
of side a = s / n. All triangles lie on ONE global triangular lattice (basis e1 = (a, 0), e2 = (a/2, a sqrt3/2)),
so the triangles of neighbouring nodes match edge to edge. Cell-centred finite differences: the centroids of two
triangles sharing an edge are a / sqrt(3) apart, so the face coupling is

    D_f * a / (a / sqrt3) = sqrt(3) * 2 D_1 D_2 / (D_1 + D_2)          (harmonic mean over equal half-distances)

Outer edges (no neighbour triangle in the core): delta = a / (2 sqrt3) is the centroid-to-edge distance and
    vacuum      Marshak, zero incoming partial current: J a = D a / (delta + 2 D) phi_c
    zero        phi = 0 on the edge (verification only): J a = D a / delta phi_c
    reflective  J = 0
This is the cell-centred triangular scheme of the DIF3D finite-difference option; it converges at second order.

Hex orientation: vertices at 0, 60, ... deg (flats at top and bottom); neighbour centres lie at 30, 90, 150, ...
deg, a distance P away. Axial node coordinates (q, r): centre = q * P (cos 30, sin 30) + r * P (0, 1); the six
neighbours are (+-1, 0), (0, +-1), (1, -1), (-1, 1).

solve(nodes, n_sub, pitch_cm, bc)
    nodes: dict {(q, r): constants dict}; positions not in the dict are outside the core.
    returns k_eff, {(q, r): node fission power (mean 1 over fissile nodes)}, outer iterations.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

SQ3 = np.sqrt(3.0)
NEIGHBOURS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def hex_rings(n_rings):
    """Axial coordinates of a hexagonal core of n_rings rings (ring 0 = centre), in ring order."""
    out = [(0, 0)]
    for ring in range(1, n_rings):
        q, r = -ring, ring                      # start at a corner, walk the six sides
        for dq, dr in ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)):
            for _ in range(ring):
                out.append((q, r))
                q, r = q + dq, r + dr
    return out


def ring_of(q, r):
    return max(abs(q), abs(r), abs(q + r))


def node_centre(q, r, pitch):
    return np.array([q * pitch * SQ3 / 2.0, q * pitch / 2.0 + r * pitch])


def rotate60(q, r):
    """Axial coordinates rotated by +60 degrees about the core centre."""
    return -r, q + r


def build_mesh(keys, n_sub, pitch):
    """Triangles of the nodes in `keys`: node index per triangle, interior edge pairs, outer-edge counts."""
    keys = list(keys)
    a = pitch / SQ3 / n_sub
    e1, e2 = np.array([a, 0.0]), np.array([a / 2.0, a * SQ3 / 2.0])
    centres = np.array([node_centre(q, r, pitch) for q, r in keys])
    # lattice coordinates (i, j) of every node centre; a hex centre is a lattice vertex
    M = np.column_stack([e1, e2])
    ij_c = np.rint(np.linalg.solve(M, centres.T).T).astype(int)
    m = n_sub + 1
    di, dj = np.meshgrid(np.arange(-2 * m, 2 * m + 1), np.arange(-2 * m, 2 * m + 1), indexing="ij")
    normals = np.array([[np.cos(t), np.sin(t)] for t in np.deg2rad([30.0, 90.0, 150.0])])
    tri_index, tri_node = {}, []
    for n, (ci, cj) in enumerate(ij_c):
        I, J = (ci + di).ravel(), (cj + dj).ravel()
        for t, off in ((0, (e1 + e2) / 3.0), (1, (2 * e1 + 2 * e2) / 3.0)):     # up, down triangle centroids
            cen = np.outer(I, e1) + np.outer(J, e2) + off
            d = cen - centres[n]
            inside = np.all(np.abs(d @ normals.T) < pitch / 2.0 - 1e-9 * pitch, axis=1)
            for i, j in zip(I[inside], J[inside]):
                tri_index[(int(i), int(j), t)] = len(tri_node)
                tri_node.append(n)
    tri_node = np.array(tri_node)
    expected = 6 * n_sub * n_sub * len(keys)
    if len(tri_node) != expected:
        raise RuntimeError(f"mesh built {len(tri_node)} triangles, expected {expected}")
    pairs = []
    for (i, j, t), idx in tri_index.items():
        if t == 0:                                  # every interior edge joins an up and a down triangle
            for nb in ((i, j, 1), (i, j - 1, 1), (i - 1, j, 1)):
                k = tri_index.get(nb)
                if k is not None:
                    pairs.append((idx, k))
    pairs = np.array(pairs, dtype=int).reshape(-1, 2)
    n_nb = np.bincount(pairs.ravel(), minlength=len(tri_node))
    return {"a": a, "tri_node": tri_node, "pairs": pairs, "n_outer": 3 - n_nb, "keys": keys}


def _matrix(D, removal, mesh, bc):
    a = mesh["a"]
    area = SQ3 / 4.0 * a * a
    p, q = mesh["pairs"][:, 0], mesh["pairs"][:, 1]
    c = SQ3 * 2.0 * D[p] * D[q] / (D[p] + D[q])
    diag = removal * area
    np.add.at(diag, p, c)
    np.add.at(diag, q, c)
    delta = a / (2.0 * SQ3)
    if bc == "vacuum":
        diag = diag + mesh["n_outer"] * D * a / (delta + 2.0 * D)
    elif bc == "zero":
        diag = diag + mesh["n_outer"] * D * a / delta
    elif bc != "reflective":
        raise ValueError(bc)
    n = len(D)
    rows = np.concatenate([p, q, np.arange(n)])
    cols = np.concatenate([q, p, np.arange(n)])
    vals = np.concatenate([-c, -c, diag])
    return csc_matrix(coo_matrix((vals, (rows, cols)), shape=(n, n)))


def solve(nodes, n_sub, pitch_cm, bc="vacuum", tol=1e-8, max_outer=5000, mesh=None, return_flux=False):
    keys = list(nodes)
    if mesh is None:
        mesh = build_mesh(keys, n_sub, pitch_cm)
    elif mesh["keys"] != keys or not np.isclose(mesh["a"], pitch_cm / SQ3 / n_sub, rtol=1e-12):
        raise ValueError("mesh was built for another node order, n_sub or pitch")     # constants go in by position
    G = len(nodes[keys[0]]["D"])
    stack = {f: np.array([np.asarray(nodes[k][f], float) for k in keys]) for f in ("D", "Sr", "nuSf", "Sf", "chi")}
    Snode = np.array([np.asarray(nodes[k]["S"], float) for k in keys]) * (1.0 - np.eye(G))
    tn = mesh["tri_node"]
    area = SQ3 / 4.0 * mesh["a"] ** 2
    lu = [splu(_matrix(stack["D"][tn, g], stack["Sr"][tn, g], mesh, bc)) for g in range(G)]
    nuSf, Sf = stack["nuSf"][tn], stack["Sf"][tn]
    fissile_node = stack["nuSf"].sum(axis=1) > 0
    chi = np.where(fissile_node[:, None], stack["chi"], 0.0)[tn]
    S = Snode[tn]
    phi = np.ones((len(tn), G))
    k = 1.0
    F = (nuSf * phi).sum(axis=1) * area
    it = 0
    for it in range(1, max_outer + 1):
        for g in range(G):
            ins = np.einsum("ng,ng->n", S[:, :, g], phi)
            phi[:, g] = lu[g].solve(chi[:, g] * F / k + ins * area)
        Fn = (nuSf * phi).sum(axis=1) * area
        kn = k * Fn.sum() / F.sum()
        err = max(abs(kn - k), np.max(np.abs(Fn / Fn.sum() - F / F.sum())))
        k, F = kn, Fn
        if err < tol:
            break
    P = np.bincount(tn, weights=(Sf * phi).sum(axis=1) * area, minlength=len(keys))
    P = P / P[fissile_node].mean()
    power = {key: float(P[i]) for i, key in enumerate(keys)}
    if return_flux:
        return float(k), power, it, phi, mesh
    return float(k), power, it
