"""IAEA 2-D PWR benchmark (ANL-7416 Suppl. 2, problem 11-A2) through the 2-group solver.

1. On VENTURE's own 34x34 quarter-core mesh (h = 5 cm, solution 11-A2-1) the solver must reproduce VENTURE's k to its
   printed rounding and all 76 octant zone-average fluxes (both groups) to 0.1 % after one common factor. This pins
   the non-Marshak vacuum coefficient gamma = 0.4692: with the Marshak value 0.5 the outer-reflector fluxes come out
   up to 0.53 % low relative to the core and no common factor gets all 76 within 0.29 % (k alone cannot tell the two
   apart: they differ by 0.3 pcm).
2. On VENTURE's 136x136 mesh (h = 1.25 cm): k = 1.02954, and octant powers within 2 % of the nodal reference 11-A2-3
   (a loose bound: it mostly measures the finite-difference mesh error at that h)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from benchmark_iaea2d import (K_VENTURE, K_VENTURE_34, P_REF, PITCH, QUARTER, ZONES,  # noqa: E402
                              full_core_layout, octant_powers, solve, venture_same_mesh)


def test_zone_map_matches_the_core_layout():
    """BSS-11 Fig. 1 numbering: the 38 zones are exactly the non-void octant positions (x >= y); the 29 fuel zones and
    their copies make up the 177 fuel assemblies of the full core."""
    assert len(ZONES) == 38 and ZONES[0] == (0, 0) and ZONES[8] == (0, 8) and ZONES[9] == (1, 1)
    assert ZONES[29] == (3, 8) and ZONES[33] == (4, 7) and ZONES[37] == (6, 6)
    assert set(ZONES) == {(j, i) for j in range(9) for i in range(j, 9) if QUARTER[j, i] != 0}
    fuel = [(j, i) for j, i in ZONES if QUARTER[j, i] in (1, 2, 3)]
    copies = [1 if j == i == 0 else 4 if j == 0 or j == i else 8 for j, i in fuel]
    assert len(fuel) == 29 and sum(copies) == int(np.isin(full_core_layout(), (1, 2, 3)).sum()) == 177


@pytest.mark.parametrize("n_cell", [2, 4, 8, 16])           # quarter-core 17^2, 34^2, 68^2, 136^2; 272^2 is slow
def test_eigenvalue_on_every_uniform_venture_mesh(n_cell):
    """VENTURE's k is not monotonic in h (1.02965, 1.02924, 1.02944, 1.02954); the solver must follow it mesh by mesh."""
    assert abs(solve(n_cell)[0] - K_VENTURE[PITCH / n_cell]) < 0.6e-5   # printed to 5 decimals


def test_iaea2d_same_mesh_as_venture_34x34():
    r = venture_same_mesh()                                  # gamma = 0.4692, n_cell = 4
    assert abs(r["k"] - K_VENTURE_34) < 0.6e-5               # VENTURE k printed to 5 decimals (rounding 0.5 pcm)
    assert r["flux_max_rel_dev"] < 1e-3                      # 4 significant figures printed (rounding <= 0.05 %)
    assert r["power_max_rel_dev"] < 1e-3                     # fuel-zone powers, core average 1
    marshak = venture_same_mesh(gamma=0.5)                   # the check must reject the Marshak coefficient
    assert abs(marshak["k"] - K_VENTURE_34) < 0.6e-5         # ... which k alone would accept
    assert marshak["flux_max_rel_dev"] > 2e-3                # ... but the reflector fluxes do not


def test_iaea2d_eigenvalue_and_powers_at_venture_mesh():
    k, P, _, _ = solve(16)                                   # h = 20/16 = 1.25 cm
    assert abs(k - 1.02954) < 2e-5                           # same discretisation as the reference code
    po = octant_powers(P)
    assert max(abs(po[key] / P_REF[key] - 1) for key in P_REF) < 0.02   # vs nodal reference powers
