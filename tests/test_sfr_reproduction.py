"""Rules of the SFR reproduction: ties between candidate models, and what the comparison accepts."""
import numpy as np
import pytest

import reproduce_sfr as rs
import train_sfr_mg_surrogate as tr


@pytest.mark.parametrize("gap,kept", [(0.005, True), (0.02, False)])
def test_the_published_model_is_kept_only_in_a_tie(monkeypatch, gap, kept):
    pool = {"a": 1.0, "b": 1.0 + gap}                                      # cross-validation errors of two candidates; b is published
    monkeypatch.setattr(tr, "model_pool", lambda random_state=0, phys=None: {k: _Constant(k) for k in pool})
    monkeypatch.setattr(tr, "cross_val_score", lambda pipe, *a, **k: np.array([-pool[pipe.name]]))
    X, y = np.zeros((6, 1)), np.ones(6)
    best, _, _, m = tr.evaluate_target_ext(X, y, X, y, published="b")
    assert (best, m.get("tie_with")) == (("b", "a") if kept else ("a", None))
    assert tr.evaluate_target_ext(X, y, X, y)[0] == "a"                    # without a published result the best score wins


class _Constant:
    def __init__(self, name):
        self.name = name

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.ones(len(X))


def _compare(ref, new):
    out = {"n": 0, "max_pcm": 0.0, "max_rel": 0.0, "max_score_rel": 0.0, "bad": [], "note": []}
    rs.compare(ref, new, "", (0.1, 1e-3), out)
    return len(out["bad"])


def test_core_terms_have_no_wider_limit():
    assert _compare({"configs": [{"ml_added_pcm": 5.0}]}, {"configs": [{"ml_added_pcm": 5.09}]}) == 0
    assert _compare({"configs": [{"ml_added_pcm": 5.0}]}, {"configs": [{"ml_added_pcm": 5.11}]}) == 1
    assert _compare({"configs": [{"k_ml": 1.2}]}, {"configs": [{"k_ml": 1.200002}]}) == 1


def test_missing_extra_and_shorter_results_fail():
    assert _compare({"a": 1.0, "b": 2.0}, {"a": 1.0}) == 1
    assert _compare({"a": 1.0}, {"a": 1.0, "b": 2.0}) == 1
    assert _compare({"a": [1.0, 2.0]}, {"a": [1.0]}) == 1
