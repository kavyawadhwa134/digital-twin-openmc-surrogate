"""Reanalysis for the major comments of 27 Dec 2026 (tally_xn_gain.py, review_reanalysis.py, tallied_gain_results.py): definitions and pinned results."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

MODELS = Path(__file__).resolve().parents[1] / "models"


def load(name):
    p = MODELS / name
    if not p.exists():
        pytest.skip(f"models/{name}: not part of the published data archive; made by the scripts named above")   # also with REPRO_STRICT=1
    return json.loads(p.read_text())


@pytest.mark.parametrize("regions", [1, 4])
def test_gain_from_a_synthetic_statepoint(tmp_path, regions):
    """Known multiplicities in, known gain out, for any order of the filters and one or several regions."""
    from tally_xn_gain import gain
    rng = np.random.default_rng(0)
    flux = rng.uniform(1, 2, (regions, 2))                                  # energies ascend: thermal, fast
    ev = rng.uniform(1, 2, (regions, 2, 2, 2))                              # region, in, out, Legendre
    x = rng.uniform(1e-5, 5e-5, regions)
    nu = ev.copy()
    nu[:, 1, 1, 0] += x * flux[:, 1]
    path = tmp_path / "statepoint.h5"
    with h5py.File(path, "w") as h:
        for i, (kind, n) in enumerate((("mesh", regions), ("energy", 2), ("energyout", 2), ("legendre", 2)), 1):
            g = h.create_group(f"tallies/filters/filter {i}")
            g["type"], g["n_bins"] = np.bytes_(kind), n
        for i, (est, score, flt, v) in enumerate((("tracklength", ["flux", "total"], [1, 2], np.stack([flux, 9 * flux], -1)),
                                                  ("analog", ["scatter"], [1, 3, 4], ev.sum(1)[..., None]),
                                                  ("analog", ["nu-scatter"], [1, 2, 3, 4], nu[..., None])), 1):
            t = h.create_group(f"tallies/tally {i}")
            t["estimator"], t["score_bins"], t["filters"] = np.bytes_(est), np.array(score, "S"), flt
            t["results"] = np.repeat(v.reshape(-1, len(score))[..., None], 2, -1)
    assert np.allclose(gain(path), x, rtol=1e-8)


def test_tallied_gain_closes_the_balance():
    d = load("xn_gain_tallied.json")
    assert abs(d["x1_per_cm"]["all_500"]["mean"] - 3.9104e-5) < 1e-9
    b = d["k_inf_from_monte_carlo_constants"]["highstat_40"]                # lattices that played no part in the fit
    assert b["as_stored"]["bias_pcm"] < -170
    for k in ("tallied_each_case", "tallied_linear_fit"):
        assert abs(b[k]["bias_pcm"]) < 2 * b[k]["se_pcm"]


def test_error_terms_with_tallied_gain():
    d = load("review_xn.json")
    assert d["max_difference_from_stored_constant_pcm"] < 1e-6              # the published terms come out of the same code
    for r in d["per_config"]:
        t = r["tallied"]
        assert abs(t["spatial"] + t["environment_hs"] + t["ml_added_hs"] - t["ml_pipeline"]) < 1e-6
    assert abs(d["summary"]["tallied"]["balance"]["mean"] + 187.2) < 0.5
    assert abs(d["summary"]["tallied"]["ml_added_hs"]["rms"] - 20.8) < 0.2


def test_random_training_sets_agree_with_the_replication():
    a, b = load("review_training.json"), load("replication.json")["training"]
    assert abs(a["observed_rms_pcm"]["mean"] - b["ml_added_rms_pcm"]["mean"]) < 0.5       # another seed, 1000 sets each
    assert abs(a["after_noise_subtraction_pcm"]["rms_over_sets"] - b["own_term_of_mean_square_pcm"]) < 0.5


def test_type_errors_explain_the_colorsets_but_not_the_reflected_cores():
    d = load("review_kinf.json")
    assert d["colorsets"]["power_weighted"]["residual_rms_pcm"] < 1.0 < 5.0 < d["reflected"]["power_weighted"]["residual_rms_pcm"]


def test_break_even():
    d = load("review_breakeven.json")
    assert d["old_example"]["loadings_two_types_3x3"] == 512 and d["old_example"]["distinct_under_symmetry"] == 102    # Burnside: 102
    assert d["break_even_cores_with_two_new_types"]["training_statistics_500_runs"] == pytest.approx(250)
    assert d["break_even_cores_with_two_new_types"]["reference_statistics_500_runs"] == pytest.approx(55.45, abs=0.01)


def test_intervals_and_routes():
    d, r = load("review_intervals.json"), load("review_routes.json")
    h = d["mean_half_width_90_pcm"]
    assert abs(h["first_order_with_label_noise"] - h["published_sampled"]) < 3
    assert h["label_noise_removed"] < h["label_noise_alone"]
    p = load("kinf_routes_paired.json")["ood"]
    for f, e in p.items():
        got = r["first"]["gp_het"][f]["direct_minus_composite_mae_pcm"]
        assert abs(got - (e["gp_het"]["mae_pcm"] - e["composite"]["mae_pcm"])) < 1.0


# ------------------------------------------------------------------ remaining results with the tallied gain (tallied_gain_results.py)
def test_statepoint_with_most_batches_is_read(tmp_path):
    from tally_xn_gain import statepoint
    for n in (16, 100, 60):
        (tmp_path / f"statepoint.{n}.h5").touch()
    assert statepoint(tmp_path).name == "statepoint.100.h5"


@pytest.mark.parametrize("lib", ["own", "viii1"])
def test_own_term_is_stable_and_gain_scatter_is_counting_noise(lib):
    d = load(f"tallied_{lib}.json")
    g = d["reference_gain_over_viii0_fit"]
    assert abs(g["sd"] / g["counting_noise"] - 1) < 0.15                    # nothing left for the fit to explain
    a, b = d["constant"]["own"], d["tallied"]["own"]
    assert abs(a["own_term_pcm"] - b["own_term_pcm"]) < 0.5
    assert b["ci95_pcm"][0] < b["own_term_pcm"] < b["ci95_pcm"][1]
    assert abs(d["tallied"]["balance"]["mean"] - {"own": -187.2, "viii1": -189.0}[lib]) < 0.1


def test_tallied_terms_agree_between_the_two_scripts():
    a, b = load("tallied_own.json")["tallied"], load("review_xn.json")["summary"]["tallied"]
    for t in b:
        assert abs(a[t]["rms"] - b[t]["rms"]) < 1e-6, t


def test_reflected_cores_with_tallied_gain():
    d = load("tallied_reflected.json")
    assert d["covered"] == 9 and 1.0 < d["core_gain_over_lattice"]["min"]
    for r in d["per_config"]:
        t = r["tallied"]
        assert abs(t["spatial"] + t["reflector_model"] + t["fuel_environment"] - t["classical"]) < 1e-6
        assert abs(t["ml_added"] - r["constant"]["ml_added"]) < 3
        assert abs(t["fast_D_factor"] - r["constant"]["fast_D_factor"]) < 1e-3


def test_validation_pairs_and_second_surrogate():
    v, p, r = load("tallied_validation.json"), load("tallied_pairs.json"), load("tallied_replication.json")
    assert all(abs(v["tallied"]["extrapolation"][f]["mae_pcm"] - e["mae_pcm"]) < 10 for f, e in v["constant"]["extrapolation"].items())
    assert p["tallied"]["pairs"]["n_same_order"] == p["tallied"]["pairs"]["n_resolved"] == 297
    assert abs(r["second_surrogate"]["tallied_fit"]["own_term_pcm"] - 18.2) < 0.1


def test_tallied_variants_of_the_reanalysis():
    a, b = load("review_training.json"), load("review_training_tallied.json")
    assert abs(a["after_noise_subtraction_pcm"]["mean"] - b["after_noise_subtraction_pcm"]["mean"]) < 0.3
    assert b["reference_noise_rms_pcm"] > a["reference_noise_rms_pcm"]
    assert load("review_kinf_tallied.json")["colorsets"]["power_weighted"]["residual_rms_pcm"] < 1.0
    r = load("review_routes_tallied.json")
    both = set(r["first"]["gp_het"]["families_composite_better"]) & set(r["second"]["gp_het"]["families_composite_better"])
    assert both == {"hot_fuel"} and not r["second"]["gp_white"]["families_composite_better"]


def test_secondary_results_with_tallied_gain():
    d, o = load("tallied_secondary.json"), load("tallied_own.json")
    assert d["mesh_tallied"]["k_underestimate_max_pcm"] < 7 and abs(d["mesh_tallied"]["spatial_mean_abs_converged"] - 40.8) < 0.1
    for t in ("ml_added_hs", "classical_hs", "type_kinf"):
        assert abs(d["libraries_tallied"][t]["r"] - d["libraries_constant"][t]["r"]) < 0.02
    assert d["kinf_routes_tallied"]["gp_het"]["ci95"][0] > 0
    a, b = o["constant"]["balance_by_constants"], o["tallied"]["balance_by_constants"]
    assert a["max_spread_pcm"] < 0.3 < 5 < b["max_spread_pcm"]              # the balance term no longer cancels between the sets of constants
    for r in o["per_config"]["tallied"]:
        assert abs(r["spatial"] + r["environment_hs"] + r["ml_added_hs"] - r["ml_pipeline"]) < 1e-6
