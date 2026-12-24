"""The noise estimate from the scatter of lattices about a response surface, on synthetic data with known noise."""
import numpy as np
import pandas as pd
import pytest

import label_noise as ln


def _synthetic(n, seed, offset=0.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 8))
    d = pd.DataFrame(X * [600, 2.5, 0.13, 40, 1800, 0.03, 0.06, 0.013] + [600, 2.5, 0.65, 560, 0, 0.39, 1.24, 0.05], columns=ln.INPUTS)
    e = rng.multivariate_normal([0, 0], [[1e-6, 0.6e-6], [0.6e-6, 4e-6]], size=n)          # sd 0.1 % and 0.2 %, correlation 0.3
    d["a"] = (1 + X[:, 0] + X[:, 1] ** 2 * X[:, 2] + 0.3 * X[:, 3] * X[:, 4] * X[:, 5]) * (1 + e[:, 0]) + offset
    d["b"] = (2 - X[:, 6] * X[:, 7] + X[:, 1] ** 3) * (1 + e[:, 1])
    return d


def test_known_noise_is_recovered():
    E, dof = ln.scatter(["a", "b"], 3, [_synthetic(500, 1), _synthetic(500, 2, offset=0.01)])
    assert dof == 1000 - 166                                                                # cubic in 8 inputs + one offset
    C = E.T @ E / len(E)
    assert np.sqrt(C[0, 0]) == pytest.approx(1e-3, rel=0.08) and np.sqrt(C[1, 1]) == pytest.approx(2e-3, rel=0.08)
    assert C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]) == pytest.approx(0.3, abs=0.1)


def test_too_few_lattices_are_refused():
    with pytest.raises(ValueError):
        ln.scatter(["a"], 3, [_synthetic(200, 3)])


def test_propagation_matches_the_analytic_result():
    gc = {0: {"a": 2.0, "b": 3.0}, 1: {"a": 1.0, "b": 5.0}}
    solve = lambda g: (g[0]["a"] * g[0]["b"] + g[1]["a"], np.array([g[1]["b"]]))            # noqa: E731
    C = np.array([[1e-6, 0.5e-6], [0.5e-6, 4e-6]])
    s = ln.propagate(solve, gc, ["a", "b"], C)
    assert s[0] == pytest.approx(np.sqrt(36 * (C[0, 0] + 2 * C[0, 1] + C[1, 1]) + C[0, 0]), rel=1e-6)
    assert s[1] == pytest.approx(5 * np.sqrt(C[1, 1]), rel=1e-6)
