"""Vacuum coefficient, void nodes and input checks of the 2-group diffusion solver (common/diffusion2g.py).

Every production calculation takes the default path (no void nodes; reflective or Marshak vacuum boundary). These
tests cover the other branches, used by the IAEA-2D verification (benchmark_iaea2d.py): a vacuum condition
-D dphi/dn = gamma*phi with gamma != 0.5, void nodes outside a staircase core edge, and the ValueErrors that stop
invalid constants from producing a plausible-looking k.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

import diffusion2g as d2
import diffusion_mg as dmg

XS = dict(Sa1=0.010, Sa2=0.080, nuSf1=0.006, nuSf2=0.110, Sf1=0.0025, Sf2=0.045, Ss1to2=0.017, Ss2to1=0.001)
GC = dict(XS, D1=1.4, D2=0.4)


def _uniform(nA, c):
    return {k: np.full((nA, nA), float(c[k])) for k in d2.KEYS}


def _heterogeneous(nA, seed):
    """Different constants in every node; node (0, 0) is non-fissile (reflector-like)."""
    r = np.random.default_rng(seed)
    gc = {k: np.empty((nA, nA)) for k in d2.KEYS}
    for j in range(nA):
        for i in range(nA):
            nf1, nf2 = 0.004 + 0.004 * r.random(), 0.08 + 0.08 * r.random()
            node = {"D1": 1.2 + 0.4 * r.random(), "D2": 0.35 + 0.10 * r.random(), "Sa1": 0.008 + 0.004 * r.random(),
                    "Sa2": 0.06 + 0.06 * r.random(), "nuSf1": nf1, "nuSf2": nf2, "Sf1": nf1 / 2.45,
                    "Sf2": nf2 / 2.43, "Ss1to2": 0.015 + 0.005 * r.random(), "Ss2to1": 0.002 * r.random()}
            for k in d2.KEYS:
                gc[k][j, i] = node[k]
    for k in ("nuSf1", "nuSf2", "Sf1", "Sf2"):
        gc[k][0, 0] = 0.0
    return gc


def _void_corner_core():
    """3x3 core whose corner node (2, 2) is a proper void (D1 = D2 = 0, every other constant 0)."""
    gc = _uniform(3, GC)
    for k in d2.KEYS:
        gc[k][2, 2] = 0.0
    return gc


# ---------------------------------------------------------------- (a) void padding = vacuum boundary
@pytest.mark.parametrize("gamma", [0.5, 0.4692])
def test_void_padding_reproduces_the_unpadded_vacuum_core(gamma):
    """Void assemblies on three sides of a heterogeneous core (two rows on one side, one column on each of two others,
    none on the fourth) change nothing: a face towards a void node gets the same vacuum condition as an outer face.
    For gamma = 0.5 the unpadded core takes the original operator and the padded core the general one, so this also
    ties the two code paths together."""
    nA, n_cell, rows, left, M = 3, 4, 2, 1, 5
    gc = _heterogeneous(nA, seed=4)
    gp = {k: np.zeros((M, M)) for k in d2.KEYS}
    for k in d2.KEYS:
        gp[k][rows:rows + nA, left:left + nA] = gc[k]
    k0, P0, _ = d2.solve(gc, n_cell, 20.0, tol=1e-12, bc="vacuum", gamma=gamma)
    k1, P1, _, phi1, phi2 = d2.solve(gp, n_cell, 20.0, tol=1e-12, bc="vacuum", gamma=gamma, return_flux=True)
    assert abs(k1 - k0) < 1e-12
    assert np.max(np.abs(P1[rows:rows + nA, left:left + nA] - P0)) < 1e-11
    void = gp["D1"] == 0.0
    void_cells = np.kron(void, np.ones((n_cell, n_cell))).astype(bool)
    assert void.sum() == 16 and np.all(P1[void] == 0.0)
    assert np.all(phi1[void_cells] == 0.0) and np.all(phi2[void_cells] == 0.0)


# ---------------------------------------------------------------- (b) exact Robin eigenvalue, O(h^2)
def _robin_k(c, L, gamma):
    """Exact fundamental eigenvalue of a bare homogeneous L x L square with -D dphi/dn = gamma*phi on its edges.

    Each group's mode is cos(B x) cos(B y) (x, y from the centre) with B tan(B L / 2) = gamma / D, B < pi / L, so its
    leakage is D B_g^2 phi with B_g^2 = 2 B^2. With D1 = D2 both groups share that mode exactly, and the two-group
    problem reduces to the infinite-medium one with D B_g^2 added to each removal (closed form below). With D1 != D2
    the groups would need different modes, so that case is used only without feedback from group 2 (nuSf2 = Ss2to1 = 0),
    where k = nuSf1 / (Sa1 + Ss1to2 + D1 B_1^2) depends on group 1 alone (one-group equivalent)."""
    if c["D1"] != c["D2"]:
        assert c["nuSf2"] == 0.0 and c["Ss2to1"] == 0.0

    def leak(D):
        B = brentq(lambda b: b * np.tan(b * L / 2.0) - gamma / D, 1e-12, np.pi / L * (1.0 - 1e-12), xtol=1e-15)
        return 2.0 * D * B * B

    a11 = c["Sa1"] + c["Ss1to2"] + leak(c["D1"])
    a22 = c["Sa2"] + c["Ss2to1"] + leak(c["D2"])
    return (c["nuSf1"] * a22 + c["nuSf2"] * c["Ss1to2"]) / (a11 * a22 - c["Ss1to2"] * c["Ss2to1"])


ROBIN_CASES = ([pytest.param(dict(XS, D1=1.3, D2=1.3), g, id=f"two-group-D1=D2-gamma={g}") for g in (0.3, 0.4692, 0.5, 1.0)]
               + [pytest.param(dict(XS, D1=0.6, D2=1.6, nuSf1=0.028, nuSf2=0.0, Ss2to1=0.0), g, id=f"one-group-equivalent-gamma={g}")
                  for g in (0.3, 0.4692, 1.0)])


@pytest.mark.parametrize("c, gamma", ROBIN_CASES)
def test_bare_square_converges_at_second_order_to_the_exact_robin_eigenvalue(c, gamma):
    """Errors fall 4x per halving of h, and the h^2 extrapolation lands on the exact eigenvalue to 0.1 pcm. (For
    comparison, gamma = 0.4692 instead of 0.5 changes the exact k of these cores by 205 pcm (two-group case) and
    47 pcm (one-group equivalent).)"""
    nA, pitch = 2, 30.0                                           # L = 60 cm
    k_exact = _robin_k(c, nA * pitch, gamma)
    ks = [d2.solve(_uniform(nA, c), n, pitch, tol=1e-13, max_outer=5000, bc="vacuum", gamma=gamma)[0]
          for n in (4, 8, 16)]                                    # h = 7.5, 3.75, 1.875 cm
    e = [k - k_exact for k in ks]
    assert 3.9 < e[0] / e[1] < 4.1 and 3.9 < e[1] / e[2] < 4.1
    assert abs((4.0 * ks[2] - ks[1]) / 3.0 - k_exact) < 1e-6


def test_general_vacuum_coefficient_equals_the_marshak_expression_at_one_half():
    r = np.random.default_rng(5)
    D, h = 10.0 ** r.uniform(-3, 2, 100_000), 10.0 ** r.uniform(-2, 2, 100_000)
    assert np.array_equal(d2._vacuum_face(D, h, 0.5), 2.0 * D * h / (4.0 * D + h))


# ---------------------------------------------------------------- (c)-(f) ValueErrors from solve()
def test_void_node_needs_the_vacuum_bc():
    gc = _void_corner_core()
    k, P, _ = d2.solve(gc, 2, 20.0, bc="vacuum")
    assert 0.0 < k < 2.0 and P[2, 2] == 0.0
    with pytest.raises(ValueError, match="vacuum"):
        d2.solve(gc, 2, 20.0)
    with pytest.raises(ValueError, match="vacuum"):
        d2.solve(gc, 2, 20.0, bc="reflective")


@pytest.mark.parametrize("key", d2.KEYS)
def test_non_finite_constant_raises(key):
    for bad in (np.nan, np.inf, -np.inf):
        for bc in ("reflective", "vacuum"):
            gc = _uniform(3, GC)
            gc[key][1, 2] = bad
            with pytest.raises(ValueError, match="non-finite"):
                d2.solve(gc, 2, 20.0, bc=bc)


@pytest.mark.parametrize("change, message", [({"D1": 0.0}, "coincide"), ({"D2": 0.0}, "coincide"),
                                             ({"D1": -0.1}, "negative"), ({"D2": -1e-9}, "negative"),
                                             ({"D1": -0.1, "D2": 0.0}, "negative")],
                         ids=["D1=0-only", "D2=0-only", "D1<0", "D2<0", "D1<0-D2=0"])
def test_inconsistent_void_or_negative_diffusion_coefficient_raises(change, message):
    for bc in ("reflective", "vacuum"):
        gc = _uniform(3, GC)
        for k, v in change.items():
            gc[k][1, 1] = v
        with pytest.raises(ValueError, match=message):      # raised by solve()'s own check, not later by _matrix
            d2.solve(gc, 2, 20.0, bc=bc)


def test_void_node_check_itself_rejects_the_reflective_bc():
    assert d2._void_nodes(_void_corner_core(), "vacuum").sum() == 1
    with pytest.raises(ValueError, match="void nodes"):
        d2._void_nodes(_void_corner_core(), "reflective")


@pytest.mark.parametrize("key", [k for k in d2.KEYS if k not in ("D1", "D2")])
def test_void_node_with_a_nonzero_constant_raises(key):
    gc = _void_corner_core()
    gc[key][2, 2] = 1e-3
    with pytest.raises(ValueError, match="every other constant"):
        d2.solve(gc, 2, 20.0, bc="vacuum")


@pytest.mark.parametrize("gamma", [0.3, 0.4692, 1.0])
def test_gamma_other_than_marshak_needs_the_vacuum_bc(gamma):
    gc = _uniform(3, GC)
    for kw in ({}, {"bc": "reflective"}):
        with pytest.raises(ValueError, match="gamma"):
            d2.solve(gc, 2, 20.0, gamma=gamma, **kw)
    k_vac = d2.solve(gc, 2, 20.0, bc="vacuum", gamma=gamma)[0]
    assert k_vac < d2.solve(gc, 2, 20.0)[0]                       # leakage lowers k
    assert d2.solve(gc, 2, 20.0, gamma=0.5)[0] == d2.solve(gc, 2, 20.0)[0]   # the default value is accepted


@pytest.mark.parametrize("gamma", [0.0, -0.4692, np.nan, np.inf])
def test_vacuum_gamma_must_be_positive_and_finite(gamma):
    with pytest.raises(ValueError, match="gamma"):
        d2.solve(_uniform(3, GC), 2, 20.0, bc="vacuum", gamma=gamma)


def test_unknown_bc_raises():
    with pytest.raises(ValueError, match="bc"):
        d2.solve(_uniform(3, GC), 2, 20.0, bc="Vacuum")


# ---------------------------------------------------------------- (g) _matrix and its direct callers
def test_matrix_rejects_nonpositive_D_unless_voids_are_allowed():
    N, h = 6, 2.5
    D, rem = np.full((N, N), 1.2), np.full((N, N), 0.03)
    for bad in (0.0, -0.5, np.nan, np.inf):
        Db = D.copy()
        Db[2, 3] = bad
        for bc in ("reflective", "vacuum"):
            with pytest.raises(ValueError):
                d2._matrix(Db, rem, h, bc)
    Dv, remv = D.copy(), rem.copy()
    Dv[:, 0] = remv[:, 0] = 0.0                                   # a void column
    A = d2._matrix(Dv, remv, h, "vacuum", 0.4692, allow_void=True).toarray()
    vi = np.flatnonzero(Dv.ravel() == 0.0)
    assert np.array_equal(A, A.T) and np.all(A[vi, vi] == 1.0)
    assert np.count_nonzero(A[vi]) == vi.size and np.count_nonzero(A[:, vi]) == vi.size   # decoupled identity rows
    with pytest.raises(ValueError):
        d2._matrix(Dv, remv, h, "reflective", allow_void=True)    # voids still need the vacuum bc
    Dn = Dv.copy()
    Dn[3, 3] = -0.1
    with pytest.raises(ValueError):
        d2._matrix(Dn, remv, h, "vacuum", allow_void=True)        # negative D is never a void


@pytest.mark.parametrize("bad", [0.0, -0.2, np.nan])
def test_multigroup_solver_fails_loudly_on_a_bad_diffusion_coefficient(bad):
    """diffusion_mg builds its operators with diffusion2g._matrix(allow_void=False)."""
    node = {"D": np.array([1.4, 0.4]), "Sr": np.array([0.027, 0.081]), "nuSf": np.array([0.006, 0.11]),
            "Sf": np.array([0.0025, 0.045]), "chi": np.array([1.0, 0.0]), "S": np.array([[0.3, 0.017], [0.001, 0.9]])}
    other = {**node, "D": np.array([1.4, bad])}
    for bc in ("reflective", "vacuum"):
        with pytest.raises(ValueError):
            dmg.solve([[node, node], [node, other]], 2, 20.0, bc=bc)


def test_return_flux_leaves_the_default_outputs_unchanged():
    gc = _heterogeneous(3, seed=9)
    for bc in ("reflective", "vacuum"):
        k, P, it = d2.solve(gc, 5, 20.0, bc=bc)
        k2, P2, it2, phi1, phi2 = d2.solve(gc, 5, 20.0, bc=bc, return_flux=True)
        assert k2 == k and np.array_equal(P2, P) and it2 == it
        assert phi1.shape == phi2.shape == (15, 15) and np.all(phi1 > 0.0) and np.all(phi2 > 0.0)
        Sf1, Sf2 = d2._expand(gc["Sf1"], 5), d2._expand(gc["Sf2"], 5)
        Pf = (Sf1 * phi1 + Sf2 * phi2).reshape(3, 5, 3, 5).sum(axis=(1, 3))
        fuel = (gc["nuSf1"] + gc["nuSf2"]) > 0
        assert np.max(np.abs(Pf / Pf[fuel].mean() - P)) < 1e-12
