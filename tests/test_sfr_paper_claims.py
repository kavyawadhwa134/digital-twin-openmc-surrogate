"""Numbers quoted in the SFR paper, checked against the stored results at the printed rounding.

Each entry: result file, key path, printed value, half a unit of the last printed digit. A failure means either the
analysis changed or the paper needs an update. Without the data archive the tests skip (REPRO_STRICT=1: they fail).
"""
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import need_data

ROOT = Path(__file__).resolve().parents[1]
N, ST, LN, RM = "sfr_paper_numbers", "sfr_paper_statistics", "sfr_label_noise", "sfr_mg_removal_forms"
S1, S2, S3, SV = "sfr_mg_surrogate_v1_paperpool", "sfr_mg_surrogate", "sfr_mg_surrogate_v3", "vtr_mg_surrogate"
RP, KU = "sfr_replication", "sfr_core_k_uncertainty"
T2, T3, FC, TR = "sfr_mg_core_campaign2_types_v2", "sfr_mg_core_campaign2_types_v3", "sfr_fullcore_cvplus", "sfr_spatial_term_transport"

CLAIMS = [
    # repetition with new seeds
    (RP, "surrogates/S3/rms_pcm", 7.2, 0.05), (RP, "surrogates/S3/max_abs_pcm", 15, 0.5), (RP, "surrogates/S3/mean_pcm", 4.6, 0.05),
    (RP, "surrogates/S3/own_term/own_pcm", 4.6, 0.05), (RP, "surrogates/S3/own_term/upper95_normal_theory_pcm", 8, 0.5), (RP, "surrogates/S3/own_term/variance_le0_frac", 0.09, 0.005),
    (RP, "surrogates/S3b/rms_pcm", 7.0, 0.05), (RP, "surrogates/S3b/own_term/own_pcm", 4.4, 0.05), (RP, "surrogates/S3b/own_term/upper95_normal_theory_pcm", 8, 0.5),
    (RP, "surrogates/S2/rms_pcm", 37.7, 0.05), (RP, "surrogates/S2b/rms_pcm", 37.6, 0.05), (RP, "surrogates/S3/own_term/rms_noise_pcm", 5.5, 0.05),
    (RP, "surrogates/S3/type_k_inf_slope_pcm_per_pu_point", -2.3, 0.05), (RP, "surrogates/S3b/type_k_inf_slope_pcm_per_pu_point", -2.5, 0.05),
    (RP, "surrogates/S2/type_k_inf_slope_pcm_per_pu_point", -16, 0.5), (RP, "surrogates/S2b/type_k_inf_slope_pcm_per_pu_point", -22, 0.5),
    (RP, "reference/rms_pcm", 19.3, 0.05), (RP, "reference/expected_rms_pcm/log_cubic", 18.3, 0.05), (RP, "cores/terms/classical_total_pcm/difference", -6, 0.5),
    (RP, "cores/k_mc_spread_over_reported/ratio", 0.67, 0.005), (RP, "cores/k_mc_spread_over_reported/ci95/0", 0.51, 0.005), (RP, "cores/k_mc_spread_over_reported/ci95/1", 0.96, 0.005),
    (KU, "extra_runs/ratio", 0.98, 0.005), (KU, "extra_runs/ci95/0", 0.81, 0.005), (KU, "extra_runs/ci95/1", 1.26, 0.005),
    # surrogate-induced error of the two core sets
    (N, "set1_v2/rms_ml", 40.4, 0.05), (N, "set1_v2/rms_ml_ci95/0", 23.3, 0.05), (N, "set1_v2/rms_ml_ci95/1", 56.1, 0.05),
    (N, "set1_v2/mean_ml", -15.9, 0.05), (N, "set1_v2/max_abs_ml", 113, 0.5), (N, "set1_v2/rms_noise", 17.8, 0.05),
    (N, "set1_v2/intrinsic_rms", 36.3, 0.05), (ST, "own_term/set1_S2/by_noise_estimate/log_cubic/upper95_normal_theory_pcm", 52, 0.5), (N, "set1_v2/intrinsic_var_le0_frac", 0, 0.005),
    (N, "set1_v3_posthoc/rms_ml", 16.4, 0.05), (N, "set1_v3_posthoc/rms_ml_ci95/0", 11.4, 0.05), (N, "set1_v3_posthoc/rms_ml_ci95/1", 20.4, 0.05),
    (N, "set1_v3_posthoc/mean_ml", 6.4, 0.05), (N, "set1_v3_posthoc/max_abs_ml", 32, 0.5), (N, "set1_v3_posthoc/intrinsic_rms", 0, 0),
    (ST, "own_term/set1_S3/by_noise_estimate/log_cubic/upper95_normal_theory_pcm", 14, 0.5), (N, "set1_v3_posthoc/intrinsic_var_le0_frac", 0.78, 0.005),
    (N, "set2_v2/rms_ml", 33.9, 0.05), (N, "set2_v2/rms_ml_ci95/0", 24.4, 0.05), (N, "set2_v2/rms_ml_ci95/1", 42.5, 0.05),
    (N, "set2_v2/mean_ml", -20.6, 0.05), (N, "set2_v2/max_abs_ml", 73, 0.5), (N, "set2_v2/intrinsic_rms", 29.0, 0.05),
    (ST, "own_term/set2_S2/by_noise_estimate/log_cubic/upper95_normal_theory_pcm", 42, 0.5), (N, "set2_v2/intrinsic_var_le0_frac", 0, 0.005),
    (N, "set2_v3/rms_ml", 17.4, 0.05), (N, "set2_v3/rms_ml_ci95/0", 12.7, 0.05), (N, "set2_v3/rms_ml_ci95/1", 21.7, 0.05),
    (N, "set2_v3/mean_ml", 7.2, 0.05), (N, "set2_v3/max_abs_ml", 35, 0.5), (N, "set2_v3/rms_noise", 17.5, 0.05),
    (N, "set2_v3/rms_noise_ci95/0", 15.4, 0.05), (N, "set2_v3/rms_noise_ci95/1", 19.4, 0.05), (N, "set2_v3/intrinsic_rms", 0, 0),
    (ST, "own_term/set2_S3/by_noise_estimate/log_cubic/upper95_normal_theory_pcm", 16, 0.5), (N, "set2_v3/intrinsic_var_le0_frac", 0.53, 0.005),
    (N, "set2_v3/ratio_to_ref_rms", 0.51, 0.005), (N, "set2_v3/ratio_ci95/0", 0.38, 0.005), (N, "set2_v3/ratio_ci95/1", 0.74, 0.005),
    (N, "set2_v3/ratio_lt1_frac", 0.999, 0.0005), (N, "set2_v2_power_ml_vs_ref_max_pct", 0.11, 0.005), (N, "set2_v3_power_ml_vs_ref_max_pct", 0.06, 0.005),
    (N, "set2_power_ref_max_pct", 2.9, 0.05), (N, "set2_power_mesh_max_pct", 2.5, 0.05),
    # noise of the constants
    (LN, "families/mox/estimates/log_cubic/dof", 520, 0), (LN, "families/mox/k_inf_scatter_over_reported/log_cubic/ratio", 0.99, 0.005),
    (LN, "families/mox/k_inf_scatter_over_reported/log_cubic/ci95/0", 0.93, 0.005),
    (LN, "families/mox/k_inf_scatter_over_reported/log_cubic/ci95/1", 1.05, 0.005),
    (LN, "families/mox/k_inf_scatter_over_reported/log_cubic/scatter_pcm", 84, 0.5),
    (LN, "families/mox/k_inf_repeat_runs_over_reported/noise/ratio", 0.81, 0.005), (LN, "families/mox/k_inf_repeat_runs_over_reported/noise_v3/ratio", 0.81, 0.005),
    (LN, "families/mox/k_inf_repeat_runs_over_reported/noise/ci95/0", 0.60, 0.005), (LN, "families/mox/k_inf_repeat_runs_over_reported/noise_v3/ci95/1", 1.25, 0.005),
    # lattice level
    (S2, "k_inf_test/mae_pred_vs_mcconstants_pcm", 136, 0.5), (S2, "k_inf_test/perfect_model_mae_vs_mcconstants_pcm", 60, 0.5),
    (S2, "k_inf_test/mae_pred_vs_mc_pcm", 179, 0.5), (S2, "k_inf_test/perfect_model_mae_vs_mc_pcm", 120, 0.5),
    (S3, "k_inf_test/mae_pred_vs_mcconstants_pcm", 36, 0.5), (S3, "k_inf_test/perfect_model_mae_vs_mcconstants_pcm", 30, 0.5),
    (S3, "k_inf_test/mae_pred_vs_mc_pcm", 66, 0.5), (S3, "k_inf_test/perfect_model_mae_vs_mc_pcm", 62, 0.5),
    (SV, "k_inf_test/mae_pred_vs_mcconstants_pcm", 37, 0.5), (SV, "k_inf_test/perfect_model_mae_vs_mcconstants_pcm", 29, 0.5),
    (SV, "k_inf_test/mae_pred_vs_mc_pcm", 75, 0.5), (SV, "k_inf_test/perfect_model_mae_vs_mc_pcm", 69, 0.5),
    (S1, "k_inf_test/mae_pred_vs_mcconstants_pcm", 256, 0.5), (S1, "k_inf_test/mae_pred_vs_mc_pcm", 267, 0.5),
    (S1, "rel_mae_by_family_pct/nuSf", 0.29, 0.005), (S1, "rel_mae_by_family_pct/Sr", 0.19, 0.005), (S1, "rel_mae_by_family_pct/D", 0.08, 0.005),
    (ST, "lattice/S2/median_error_over_label_noise", 0.95, 0.005), (ST, "lattice/S3/median_error_over_label_noise", 0.85, 0.005),
    (ST, "lattice/S2/median_linear_over_selected_error", 4.4, 0.05), (ST, "lattice/S3/median_linear_over_selected_error", 9.3, 0.05),
    (ST, "lattice/S3/selected_models/quad_phys", 24, 0), (ST, "lattice/S3/selected_models/quad_ridge", 8, 0),
    # removal cross section
    (RM, "sweep/adopted/mean_pcm", 4, 0.5), (RM, "sweep/adopted/sem_pcm", 11, 0.5), (RM, "sweep_v3/adopted/mean_pcm", -4, 0.5),
    (RM, "sweep_v3/adopted/sem_pcm", 3, 0.5), (RM, "sweep/adopted_z_std", 0.93, 0.005), (RM, "sweep_v3/adopted_z_std", 0.95, 0.005),
    (RM, "sweep_v3/nu_out/mean_pcm", -352, 0.5), (RM, "sweep_v3/tot_diag/std_pcm", 792, 0.5), (ST, "repeat_state_offsets_pcm/mox_v3/hi", -61, 0.5),
    # conventional error
    (N, "set2_classical/reflective/classical_total_pcm/mean", -55, 0.5), (N, "set2_classical/reflective/classical_total_pcm/rms", 84, 0.5),
    (N, "set2_classical/reflected/spatial_pcm/min", 277, 0.5), (N, "set1_classical/reflected/spatial_pcm/max", 700, 0.5),
    (N, "set1_classical/reflected/environment_pcm/max", -385, 0.5), (N, "set2_classical/reflected/environment_pcm/min", -528, 0.5),
    (N, "set1_cancel_count", 8, 0), (N, "set2_cancel_count", 8, 0), (ST, "size/4x4/min_pcm", -209, 0.5), (ST, "size/4x4/max_pcm", -14, 0.5),
    (ST, "size/5x5/min_pcm", 4, 0.5), (ST, "size/5x5/max_pcm", 239, 0.5), (N, "set2_mesh_conv_20v30_max_pcm", 4.2, 0.05),
    # six-group transport, 24 groups
    (TR, "summary/set1_reflected/node_constants_pcm/max", 1993, 0.5), (TR, "summary/set2_reflected/diffusion_approx_pcm/min", -1610, 0.5),
    (TR, "summary/mox_full/diffusion_approx_pcm/max", -175, 0.5), (TR, "summary/mox_full/node_constants_pcm/min", 545, 0.5),
    (ST, "groups/c213/spatial_pcm/twentyfour", 80, 0.5), (ST, "groups/c217/spatial_pcm/twentyfour", 162, 0.5), (ST, "groups/v01/spatial_pcm/twentyfour", 761, 0.5),
    (ST, "groups/c213/classical_total_pcm/twentyfour", -68, 0.5), (ST, "groups/v01/classical_total_pcm/twentyfour", 304, 0.5),
    # origin of the S2 error
    (T2, "dk_ml_minus_ref/rms", 79, 0.5), (T2, "corr_with_inputs/pu_fraction", -0.77, 0.005), (T2, "slope_pcm_per_unit_pu", -1400, 50),
    (T3, "dk_ml_minus_ref/rms", 36, 0.5), (T3, "corr_with_inputs/pu_fraction", -0.02, 0.005), (T3, "refconst_vs_mc_k_inf/rms", 72, 0.5),
    ("sfr_mg_core_campaign_types", "dk_ml_minus_ref/rms", 74, 0.5), ("sfr_mg_core_campaign_types", "corr_with_inputs/pu_fraction", -0.76, 0.005),
    # prediction intervals
    (N, "cvplus_v3/target_coverage_90/mean", 0.904, 0.0005), (N, "cvplus_v2/target_coverage_90/mean", 0.927, 0.0005),
    (N, "cvplus_v3/k_inf_test/halfwidth_pcm_mean", 70, 0.5), (N, "cvplus_v2/k_inf_test/halfwidth_pcm_mean", 354, 0.5),
    (N, "cvplus_v3/k_inf_test/coverage_90_vs_mc_constants", 0.82, 0.0051), (N, "cvplus_v2/k_inf_test/coverage_90_vs_mc_constants", 0.92, 0.005),
    (N, "cvplus_v3/set2/halfwidth_pcm_mean", 38, 0.5), (N, "cvplus_v2/set2/halfwidth_pcm_mean", 181, 0.5),
    (N, "cvplus_v3/set1/coverage_k_ref_in_90", 1, 0), (N, "cvplus_v3/set2/coverage_k_ref_in_90", 1, 0), (N, "cvplus_v2/set2/coverage_k_ref_in_90", 1, 0),
    (FC, "vtr_lattice/target_coverage_90/mean", 0.908, 0.0005), (FC, "vtr_lattice/target_coverage_95/mean", 0.955, 0.0005),
    (FC, "vtr_lattice/k_inf_halfwidth_pcm/mean", 84, 0.5), (FC, "vtr_lattice/k_inf_coverage_90_vs_mc_constants", 0.93, 0.005),
    # full-size cores
    (ST, "full_cores/m01/ml_added_pcm", 2.4, 0.05), (ST, "full_cores/m02/ml_added_pcm", 9.7, 0.05), (ST, "full_cores/v01/ml_added_pcm", 1.3, 0.05),
    (ST, "full_cores/v02/ml_added_pcm", -4.3, 0.05), (ST, "full_cores/v03/ml_added_pcm", 5.9, 0.05), (ST, "full_cores/m01/noise_pcm", 4.9, 0.05),
    (ST, "full_cores/m02/noise_pcm", 4.4, 0.05), (ST, "full_cores/v01/noise_pcm", 5.9, 0.05), (ST, "full_cores/v02/noise_pcm", 3.1, 0.05),
    (ST, "full_cores/v03/noise_pcm", 3.1, 0.0501), (ST, "full_cores/v02/ratio", 1.4, 0.05), (ST, "full_cores/v03/ratio", 1.9, 0.05),
    (ST, "full_cores/m02/ratio", 2.2, 0.05), ("sfr_mg_fullcore", "configs/0/ref_constant_noise_pcm", 16, 0.5),
    ("sfr_mg_fullcore", "configs/1/ref_constant_noise_pcm", 14, 0.5), ("sfr_mg_fullcore", "configs/0/ml_added_pcm", 36, 0.5),
    ("sfr_mg_fullcore_hs", "configs/0/classical_total_pcm", 111, 0.5), ("sfr_mg_fullcore_hs", "configs/1/classical_total_pcm", 52, 0.5),
    ("vtr_core_validation", "configs/0/classical_total_pcm", 413, 0.5), ("vtr_core_validation", "configs/2/classical_total_pcm", 178, 0.5),
    # practical use
    (ST, "design/worth_per_wt_pu/reflected/min_pcm_per_wt", 2100, 50), (ST, "design/worth_per_wt_pu/reflected/max_pcm_per_wt", 2400, 50),
    (ST, "design/pairs_v3/reflected/n_pairs", 12, 0), (ST, "design/pairs_v3/reflected/surrogate_rms_pcm", 18, 0.5),
    (ST, "design/pairs_v3/reflected/surrogate_max_pcm", 28, 0.5), (ST, "design/pairs_v2/reflected/surrogate_rms_pcm", 27, 0.5),
    (ST, "design/pairs_v2/reflected/surrogate_max_pcm", 52, 0.5), (ST, "design/pairs_v3/reflected/conventional_rms_pcm", 59, 0.5),
    (ST, "design/pairs_v3/reflected/mc_noise_rms_pcm", 60, 0.5), (ST, "design/pairs_v3/all/n_same_order", 42, 0),
    (ST, "design/pairs_v3/all/surrogate_rms_pcm", 26, 0.5), (ST, "design/pairs_v3/all/median_abs_dk_mc_pcm", 6900, 50),
]


def _load(name):
    f = ROOT / "models" / f"{name}.json"
    if not f.exists():
        need_data(f"models/{f.name}")
    return json.loads(f.read_text())


@pytest.mark.parametrize("name,path,printed,half_unit", CLAIMS, ids=[f"{c[0]}:{c[1]}" for c in CLAIMS])
def test_printed_number(name, path, printed, half_unit):
    v = _load(name)
    for k in path.split("/"):
        v = v[int(k)] if isinstance(v, list) else v[k]
    assert abs(v - printed) <= half_unit * 1.0001 + 1e-12, f"stored {v}, printed {printed}"


def test_s3_conclusion_does_not_depend_on_the_noise_estimate():
    """Noise effect 16.4-18.1 pcm on set 2, upper bound 16-17 pcm, and never more than 6 pcm of its own."""
    v = _load(ST)["own_term"]["set2_S3"]["by_noise_estimate"].values()
    assert len(v) == 5 and 16.35 <= min(x["rms_noise_pcm"] for x in v) and max(x["rms_noise_pcm"] for x in v) < 18.15
    assert 15.5 <= min(x["upper95_normal_theory_pcm"] for x in v) and max(x["upper95_normal_theory_pcm"] for x in v) < 17.5
    assert max(x["own_pcm"] for x in v) < 6


@pytest.mark.parametrize("own", [6.0, 14.0])
def test_coverage_of_the_two_upper_bounds(own):
    """With 20 cores the percentile bootstrap bound holds in about 87 % of simulated cases, the normal-theory bound in 95 %."""
    from sfr_paper_statistics import own_term
    rng, noise, boot, normal, n = np.random.default_rng(3), np.full(20, 17.5), 0, 0, 1000
    z2 = np.mean(np.random.default_rng(4).standard_normal((40000, 20)) ** 2, 1)
    low = np.quantile(z2, 0.05)                                    # equal noise in every core: the bound has a closed form
    for _ in range(n):
        ml = rng.normal(0.0, np.hypot(own, 17.5), 20)
        i = rng.integers(0, 20, size=(1000, 20))
        boot += np.sqrt(max(np.percentile(np.mean(ml[i] ** 2, 1) - 17.5 ** 2, 95), 0.0)) >= own
        normal += np.sqrt(max(np.mean(ml ** 2) / low - 17.5 ** 2, 0.0)) >= own
    assert 0.84 < boot / n < 0.90 and 0.935 < normal / n < 0.965
    ml = rng.normal(0.0, 30.0, 20)                                 # the closed form is what the script computes
    assert own_term(ml, noise, np.random.default_rng(5))["upper95_normal_theory_pcm"] == pytest.approx(np.sqrt(np.mean(ml ** 2) / low - 17.5 ** 2), rel=0.03)


def test_noise_surfaces_agree():
    """The surface in use has the scatter of a quartic one for every constant; the rejected plain cubic does not."""
    for fam in _load(LN)["families"].values():
        e = fam["estimates"]["log_cubic"]["constants_sd_over_plain_quartic"]
        assert 0.9 < e["min"] and e["max"] < 1.06
    assert _load(LN)["families"]["mox"]["rejected_plain_cubic_sd_over_quartic_max"]["ratio"] > 1.9


def test_intervals_contain_the_reference_in_every_full_size_core():
    assert [c["ref_in_90"] for c in _load(FC)["cores"]] == [True] * 5


@pytest.mark.parametrize("term,printed", [("spatial_pcm", 43), ("environment_pcm", 45)])
def test_change_of_single_core_terms_between_the_two_runs(term, printed):
    f = ROOT / "models" / f"{RP}.json"
    if not f.exists():
        need_data(f"models/{RP}.json")
    t = json.loads(f.read_text())["cores"]["terms"][term]
    assert np.sqrt(np.mean((np.array(t["second"]) - np.array(t["first"])) ** 2)) == pytest.approx(printed, abs=0.5)
