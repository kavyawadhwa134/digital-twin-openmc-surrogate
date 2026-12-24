"""CV+ conformal intervals must achieve their finite-sample coverage guarantee."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import surrogate_uq as uq
from conftest import need_data


def _data(n, rng):
    X = rng.uniform(-1, 1, size=(n, 3))
    y = 1.0 + X[:, 0] ** 2 - 0.5 * X[:, 1] + 0.05 * rng.standard_normal(n)
    return X, y


def test_cv_plus_coverage_on_synthetic_problem(monkeypatch):
    rng = np.random.default_rng(0)
    X, y = _data(300, rng)
    Xt, yt = _data(3000, rng)
    monkeypatch.setattr(uq, "build_models", lambda random_state=0: {"quad_ridge": Pipeline([
        ("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)), ("reg", Ridge(0.1))])})
    models, fold_of, oof = uq.cv_plus_fit("quad_ridge", X, y, k=10)
    resid = np.abs(y - oof)
    for alpha in (0.1, 0.2):
        lo, hi = uq.cv_plus_interval(models, fold_of, resid, Xt, alpha)
        cov = np.mean((yt >= lo) & (yt <= hi))
        assert cov >= 1 - 2 * alpha          # theoretical guarantee
        assert cov >= 1 - alpha - 0.03       # and in practice close to nominal
        assert np.all(hi >= lo)


def test_split_is_disjoint_and_matches_training_script_rule():
    if not (uq.PROCESSED_DATA_DIR / "assembly_groupconst_500.csv").exists():
        need_data("data/processed/assembly_groupconst_500.csv")
    df_tr, df_te = uq.load_split()
    assert len(df_tr) == 375 and len(df_te) == 125
    assert not set(df_tr.case_id) & set(df_te.case_id)
