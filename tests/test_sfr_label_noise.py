"""The noise estimate of the SFR constants, on synthetic lattices with known noise."""
import numpy as np
import pandas as pd
import pytest

import sfr_label_noise as sn

IN = [f"x{i}" for i in range(7)]


def _lattices(n, seed, sd=(1e-3, 3e-3), corr=0.4):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.8, 1.2, size=(n, 7))
    e = rng.multivariate_normal([0, 0], [[sd[0] ** 2, corr * sd[0] * sd[1]], [corr * sd[0] * sd[1], sd[1] ** 2]], size=n)
    d = pd.DataFrame(X, columns=IN)
    d["a"] = X[:, 0] ** 2 / X[:, 1] ** 2 * X[:, 2] ** 0.5 * np.exp(e[:, 0])          # a power law, like nu-Sigma_f
    d["b"] = (1 + X[:, 3] * X[:, 4]) / X[:, 5] * np.exp(e[:, 1])
    return d


def test_known_noise_and_correlation_are_recovered():
    E, dof = sn.scatter(_lattices(640, 1), IN, ["a", "b"])
    C = E.T @ E / len(E)
    assert dof == 520
    assert np.sqrt(C[0, 0]) == pytest.approx(1e-3, rel=0.08) and np.sqrt(C[1, 1]) == pytest.approx(3e-3, rel=0.08)
    assert C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]) == pytest.approx(0.4, abs=0.12)


def test_a_surface_that_does_not_fit_overestimates_the_noise():
    d = _lattices(640, 2, sd=(1e-5, 1e-5))
    plain, log = (np.sqrt(np.mean(sn.scatter(d, IN, ["a"], use_log)[0] ** 2)) for use_log in (False, True))
    assert plain > 10 * log and log == pytest.approx(1e-5, rel=0.1)


def test_too_few_lattices_and_negative_constants_are_refused():
    with pytest.raises(ValueError, match="too few"):
        sn.scatter(_lattices(200, 3), IN, ["a"])
    with pytest.raises(ValueError, match="positive"):
        sn.scatter(_lattices(640, 4).assign(a=lambda d: d.a - 1.0), IN, ["a"])


def test_repeat_runs_have_an_unbiased_variance():
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"state_tag": np.repeat(np.arange(400), 6), "a": 2.0 * (1 + 1e-3 * rng.standard_normal(2400))})
    E, dof = sn.repeats(d, ["a"])
    assert dof == 2000 and np.sqrt(np.mean(E ** 2)) == pytest.approx(1e-3, rel=0.05)
