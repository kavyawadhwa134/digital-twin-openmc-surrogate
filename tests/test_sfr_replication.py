"""Repetition of the SFR Monte Carlo runs with new seeds: seeds, the spread test, and the stored outcome including the missed limit."""
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import need_data

import reproduce_sfr as rs
from check_core_k_uncertainty import spread

ROOT = Path(__file__).resolve().parents[1]


def _result(name):
    f = ROOT / "models" / f"{name}.json"
    if not f.exists():
        need_data(f"models/{name}.json")
    return json.loads(f.read_text())


def test_spread_ratio_is_one_for_a_correct_sigma_and_scales_with_it():
    rng, s = np.random.default_rng(3), np.full((20, 3), 5e-4)
    r = np.array([spread(1 + rng.normal(0, 5e-4, (20, 3)), s)["ratio"] ** 2 for _ in range(2000)])
    assert r.mean() == pytest.approx(1, abs=0.02)
    k = 1 + rng.normal(0, 5e-4, (20, 3))
    assert spread(k, 2 * s)["ratio"] == pytest.approx(spread(k, s)["ratio"] / 2)
    assert spread(k, s)["dof"] == 40


def test_a_constant_shift_of_a_core_does_not_change_the_spread():
    rng, s = np.random.default_rng(4), np.full((20, 3), 5e-4)
    k = 1 + rng.normal(0, 5e-4, (20, 3))
    assert spread(k + rng.normal(0, 0.1, (20, 1)), s)["ratio"] == pytest.approx(spread(k, s)["ratio"], rel=1e-6)


def test_all_seeds_of_the_repetition_are_new():
    data = ROOT / "data" / "processed"
    runs = sorted((data / "sfr_replication" / "core_repeats").glob("*.json"))
    if not runs:
        need_data("data/processed/sfr_replication")
    core = lambda d: [json.loads(p.read_text())["cfg"]["seed"] for p in sorted(d.glob("c2*.json"))]                       # noqa: E731
    seeds = [json.loads(p.read_text())["seed"] for p in runs] + core(data / "sfr_mg" / "cores_campaign2") + core(data / "sfr_replication" / "cores")
    assert len(runs) == 60 and len(set(seeds)) == 100
    pd = pytest.importorskip("pandas")
    lattices = pd.concat([pd.read_csv(f) for p in ("sweep.shard*", "sweep_v3.shard*", "sweep_r2*", "sweep_r3*") for f in (data / "sfr_mg").glob(p + ".csv")])
    assert len(lattices) == 1680 and lattices.seed[lattices.seed > 5_000_000].is_unique and (lattices.seed > 5_000_000).sum() == 840


def test_only_the_limit_on_the_core_uncertainty_is_missed():
    lim = _result("sfr_replication")["limits"]
    assert len(lim) == 14 and [k[:2] for k, v in lim.items() if not v["met"]] == ["G3"]


@pytest.mark.parametrize("path,value,tol", [
    ("cores/terms/classical_total_pcm/second_mean", -46.2, 0.05), ("cores/k_mc_spread_over_reported/ratio", 0.67, 0.005),
    ("reference/rms_pcm", 19.3, 0.05), ("reference/expected_rms_pcm/log_cubic", 18.3, 0.05),
    ("surrogates/S3/rms_pcm", 7.2, 0.05), ("surrogates/S3/own_term/upper95_normal_theory_pcm", 8.0, 0.05),
    ("surrogates/S3b/rms_pcm", 7.0, 0.05), ("surrogates/S3b/own_term/upper95_normal_theory_pcm", 7.8, 0.05),
    ("surrogates/S2/rms_pcm", 37.7, 0.05), ("surrogates/S2b/rms_pcm", 37.6, 0.05), ("surrogates/S2b/type_k_inf_corr_with_pu", -0.94, 0.005)])
def test_numbers_quoted_in_the_guide(path, value, tol):
    v = _result("sfr_replication")
    for p in path.split("/"):
        v = v[p]
    assert v == pytest.approx(value, abs=tol)


def test_extra_runs_confirm_the_reported_core_uncertainty():
    r = _result("sfr_core_k_uncertainty")["extra_runs"]
    assert (r["ratio"], *r["ci95"]) == pytest.approx((0.98, 0.81, 1.26), abs=0.005) and r["dof"] == 40


def test_only_values_of_the_retrained_surrogates_have_the_wider_limit():
    def differs(path, ref, new):
        out = {"n": 0, "max_pcm": 0.0, "max_rel": 0.0, "max_score_rel": 0.0, "bad": [], "note": []}
        rs.compare(ref, new, path, (0.1, 1e-3), out)
        return bool(out["bad"])
    assert not differs("/repeat/surrogates/S3b/ml_added_pcm/0", 5.0, 6.9) and differs("/repeat/surrogates/S3b/ml_added_pcm/0", 5.0, 7.1)
    assert differs("/repeat/cores/terms/classical_total_pcm/second_mean", 5.0, 5.2) and differs("/repeat/reference/rms_pcm", 5.0, 5.2)
    assert differs("/configs/0/ml_added_pcm", 5.0, 5.2)                                      # published results
    assert differs("/repeat/limits/G7a own term of S3b at most 16 pcm/met", True, False)
