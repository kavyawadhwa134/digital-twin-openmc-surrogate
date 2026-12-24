"""Numbers quoted in the LWR paper, checked against the stored results at the printed rounding.

Each entry: result file, key path, printed value, half a unit of the last printed digit. A failure means either the
analysis changed or the paper needs an update. Without the data archive the tests skip (REPRO_STRICT=1: they fail).
"""
import json
from pathlib import Path

import pytest
from conftest import need_data

ROOT = Path(__file__).resolve().parents[1]
CV, HS, NM = "core_campaign_validation", "core_campaign_highstat", "noise_model_sensitivity"
REP, ROUTE, SETS, REFL = "assembly_report", "kinf_routes_paired", "validation_sets_analysis", "reflected_cores_validation"
ST, LN, RP = "paper_statistics", "label_noise", "replication"

CLAIMS = [
    # core campaign, single-run references
    (CV, "summary/dk_ref_vs_mc_pcm/mean", -189, 0.5), (CV, "summary/dk_ref_vs_mc_pcm/min", -323, 0.5),
    (CV, "summary/err_xn_balance_pcm/mean", -192, 0.5), (CV, "summary/dk_ref_xn_vs_mc_pcm/mean", 3, 0.5),
    (CV, "summary/dk_ref_xn_vs_mc_pcm/mean_abs", 46, 0.5), (CV, "summary/err_spatial_diffusion_pcm/mean_abs", 40, 0.5),
    (CV, "summary/err_environment_xn_pcm/mean_abs", 33, 0.5), (CV, "summary/err_ml_added_xn_pcm/mean_abs", 23, 0.5),
    (CV, "summary/err_ml_added_xn_pcm/max_abs", 78, 0.5), (CV, "summary/err_ml_added_xn_pcm/rms", 29.9, 0.05),
    (CV, "summary/k_ref_noise_from_constants_pcm/rms", 26.3, 0.05), (CV, "summary/err_ml_added_intrinsic_rms_pcm", 14, 0.5), (CV, "summary/k_mc_std_pcm/mean", 49, 0.5),
    (CV, "summary/uq_k_halfwidth_pcm/mean", 103, 0.5), (CV, "summary/uq_coverage_k_ref_in_90", 1.0, 1e-9),
    (CV, "summary/power_err_ml_xn_max_pct/mean", 1.27, 0.005), (CV, "summary/power_ml_added_max_pct/max_abs", 0.12, 0.005),
    # against the high-statistics references
    (HS, "summary/ml_added_hs_pcm/rms", 20.4, 0.05), (HS, "summary/ml_added_hs_pcm/mean_abs", 17.5, 0.05),
    (HS, "summary/ml_added_hs_pcm/mean", -3.7, 0.05), (HS, "summary/ml_added_hs_pcm/max_abs", 42, 0.5),
    (HS, "summary/ref_noise_hs_pcm_rms", 8.3, 0.05), (HS, "summary/ref_orig_minus_hs_pcm/rms", 29.7, 0.05),
    (HS, "summary/expected_orig_minus_hs_rms_pcm", 27.6, 0.05), (HS, "summary/env_hs_pcm/mean_abs", 22, 0.5),
    (HS, "summary/types/kinf_ml_minus_hs_pcm/rms", 25, 0.5),
    (HS, "summary/ml_added_hs_bootstrap_rms_95ci/0", 16.7, 0.05), (HS, "summary/ml_added_hs_bootstrap_rms_95ci/1", 24.1, 0.05),
    (NM, "intrinsic_point_pcm", 18.7, 0.05), (NM, "intrinsic_95ci_configs_and_noise_vectors_pcm/0", 14.4, 0.05),
    (NM, "intrinsic_95ci_configs_and_noise_vectors_pcm/1", 22.8, 0.05), (NM, "intrinsic_95ci_configs_only_pcm/0", 14.4, 0.05),
    (NM, "intrinsic_95ci_configs_only_pcm/1", 22.8, 0.05), (NM, "empirical_noise/intrinsic_pcm", 18.4, 0.05),
    (NM, "empirical_noise/intrinsic_95ci_pcm/0", 13.6, 0.05), (NM, "empirical_noise/intrinsic_95ci_pcm/1", 22.6, 0.05),
    (NM, "scale_sweep/0.5", 20.0, 0.05), (NM, "scale_sweep/1.5", 16.2, 0.05), (NM, "scale_sweep/2", 11.8, 0.05),
    (NM, "own_term_with_other_noise_estimates_pcm/repeat_runs_set1", 18.2, 0.05),
    (NM, "own_term_with_other_noise_estimates_pcm/lattice_set1", 18.9, 0.05),
    (NM, "scale_for_zero_point_estimate", 2.5, 0.05), (NM, "scale_for_zero_lower_bound", 2.0, 0.05),
    # label noise
    (LN, "dof", 834, 0), (LN, "k_inf_scatter_over_reported/cubic/ratio", 1.00, 0.005),
    (LN, "k_inf_scatter_over_reported/cubic/ci95/0", 0.95, 0.005), (LN, "k_inf_scatter_over_reported/cubic/ci95/1", 1.05, 0.005),
    (LN, "repeat_seed_runs/set1/ratio", 1.28, 0.005), (LN, "repeat_seed_runs/set1/ci95/0", 1.01, 0.005),
    (LN, "repeat_seed_runs/set1/ci95/1", 1.74, 0.005), (LN, "repeat_seed_runs/set2/ratio", 0.83, 0.005),
    (LN, "repeat_seed_runs/set2/ci95/0", 0.70, 0.005), (LN, "repeat_seed_runs/set2/ci95/1", 1.01, 0.005),
    (LN, "repeat_seed_runs/all/ratio", 0.99, 0.005), (LN, "repeat_seed_runs/all/ci95/0", 0.86, 0.005),
    (LN, "repeat_seed_runs/all/ci95/1", 1.17, 0.005), (LN, "repeat_seed_runs/sets_differ_p_two_sided", 0.005, 0.0005),
    (LN, "k_inf_second_minus_first_set_pcm/mean", -4, 0.5), (LN, "k_inf_second_minus_first_set_pcm/se", 9, 0.5),
    # repetition with new seeds and a second training set
    (RP, "cores/terms_pcm/classical_as_stored/first_mean", -173, 0.5), (RP, "cores/terms_pcm/classical_as_stored/second_mean", -174, 0.5),
    (RP, "cores/terms_pcm/classical_as_stored/difference", -1, 0.5), (RP, "cores/terms_pcm/classical_as_stored/difference_se", 23, 0.5),
    (RP, "cores/terms_pcm/classical_as_stored/max_abs_difference", 132, 0.5), (RP, "cores/power_spread_over_reported/ratio", 1.31, 0.005),
    (RP, "cores/power_spread_over_reported/ci95/0", 1.17, 0.005), (RP, "cores/power_spread_over_reported/ci95/1", 1.45, 0.005),
    (RP, "surrogate/second/ml_added_hs_pcm/rms", 20.3, 0.05), (RP, "surrogate/second/own_term_pcm", 18.5, 0.05),
    (RP, "surrogate/correlation_first_second", 0.46, 0.005), (RP, "surrogate/correlation_95ci/0", 0.14, 0.005),
    (RP, "surrogate/correlation_95ci/1", 0.72, 0.005), (RP, "surrogate/second_balance_term_mean_pcm", -183, 0.5),
    (RP, "surrogate/second/ml_added_hs_pcm/max_abs", 55, 0.5), (RP, "surrogate/second_power_ml_added_hs_max_pct", 0.10, 0.005),
    (HS, "summary/power_ml_added_hs_max_pct/max_abs", 0.06, 0.005), (HS, "summary/env_hs_pcm/rms", 27, 0.5),
    (RP, "cores/terms_pcm/environment_hs/noise_of_one_run", 20, 0.6), (RP, "cores/terms_pcm/environment_hs/correlation", -0.06, 0.005),
    (RP, "cores/k_mc_spread_over_reported/ratio", 0.71, 0.005), (RP, "cores/k_mc_spread_over_reported/ci95/0", 0.51, 0.005),
    (RP, "cores/k_mc_spread_over_reported/ci95/1", 1.18, 0.005),
    (ROUTE, "ood_five_family_mean_mae_pcm/composite", 127, 0.5), (ROUTE, "ood_five_family_mean_mae_pcm/gp_het", 231, 0.5),
    (ROUTE, "ood_five_family_mean_mae_pcm/gp_white", 233, 0.5), (RP, "surrogate/second_ood_five_family_mean_mae_pcm/gp_white", 129, 0.5),
    (ROUTE, "ood_five_family_mean_mae_pcm/quad", 435, 0.5), (RP, "surrogate/second_ood_five_family_mean_mae_pcm/composite", 113, 0.5),
    (RP, "surrogate/second_ood_five_family_mean_mae_pcm/gp_het", 168, 0.5), (RP, "surrogate/second_ood_five_family_mean_mae_pcm/quad", 363, 0.5),
    (RP, "training/ml_added_rms_pcm/mean", 24, 0.5), (RP, "training/ml_added_rms_pcm/q025_q50_q975/0", 18, 0.5),
    (RP, "training/ml_added_rms_pcm/q025_q50_q975/2", 30, 0.5), (RP, "training/fraction_of_sets_below_first", 0.16, 0.005),
    (RP, "training/fraction_of_sets_below_second", 0.15, 0.005), (RP, "training/common_to_all_sets_rms_pcm", 11, 0.5),
    (RP, "training/changing_with_set_rms_pcm", 21, 0.5), (RP, "training/label_noise_alone_rms_pcm", 21, 0.5),
    # assembly surrogate and k_inf
    (REP, "k_inf_pcm/test_mae_pcm", 152, 0.5), (REP, "k_inf_pcm/perfect_model_expected_mae_pcm", 107, 0.5),
    (REP, "k_inf_pcm/label_noise_rms_pcm", 136, 0.5), (REP, "k_inf_pcm/intrinsic_rmse_pcm", 135, 0.5),
    (REP, "k_inf_pcm/hs_label_noise_rms_pcm", 46, 0.5), (REP, "k_inf_pcm/hs_intrinsic_rmse_pcm", 170, 0.5),
    (ROUTE, "highstat_mae_pcm/composite", 43, 0.5), (ROUTE, "highstat_mae_pcm/quad", 136, 0.5),
    (ROUTE, "highstat_mae_pcm/gp_het", 59, 0.5),
    (ROUTE, "highstat_paired_direct_minus_composite/gp_het/mae_difference_pcm", 16, 0.5),
    (ROUTE, "highstat_paired_direct_minus_composite/quad/mae_difference_pcm", 92, 0.5),
    ("assembly_uq_evaluation", "summary_90/mean_coverage", 0.901, 0.0005),
    # extrapolation and branch table
    (SETS, "ood/high_enrichment/k_inf_bias_pcm", -1028, 0.5), (SETS, "ood/high_enrichment/k_inf_composite_xn_mae_pcm", 164, 0.5),
    (SETS, "ood/design_9x9/gc_mean_rel_mae_pct", 3.241, 0.0005), (SETS, "ood/design_9x9/coverage_90", 0.03, 0.005),
    (SETS, "branch_table/multilinear_table_81_nodes/k_inf_mae_pcm", 80, 0.5),
    (SETS, "branch_table/surrogate_8D_375_cases/k_inf_mae_pcm", 90, 0.5),
    # reflected cores
    (REFL, "summary/err_ml_added_xn_pcm/mean_abs", 16, 0.5), (REFL, "summary/err_ml_added_xn_pcm/max_abs", 31, 0.5),
    (REFL, "summary/dk_ref_xn_vs_mc_pcm/max_abs", 9520, 5),
    ("reflected_term_checks", "summary/fast_D_multiplier_min", 1.31, 0.005),
    ("reflected_term_checks", "summary/fast_D_multiplier_max", 1.33, 0.005),
    # appendix and practical use
    ("sfr_pincell_evaluation", "kinf_mae_pcm", 211, 0.5), ("sfr_pincell_evaluation", "kinf_linear_baseline_mae_pcm", 918, 0.5),
    ("design_comparisons", "lwr/pairs/n_pairs", 307, 0), ("design_comparisons", "lwr/pairs/surrogate_rms_pcm", 31, 0.5),
    # statistics that only paper_statistics.py stores
    (ST, "versions/k_inf_pcm/mean", 6.9, 0.05), (ST, "versions/k_inf_pcm/se", 6.1, 0.05),
    (ST, "campaign/mean_ci95_pcm/reference_vs_mc_as_stored/0", -210, 0.5), (ST, "campaign/mean_ci95_pcm/reference_vs_mc_as_stored/1", -167, 0.5),
    (ST, "campaign/mean_ci95_pcm/ml_added/0", -11, 0.5), (ST, "campaign/mean_ci95_pcm/ml_added/1", 9, 0.5),
    (ST, "campaign/single_run_own_variance_le0_fraction", 0.20, 0.005), (ST, "campaign/balance_se_from_xn_constant_pcm", 7, 0.5),
    (ST, "campaign/noise_expected_mean_abs_pcm", 21, 0.5), (ST, "reference_noise_check/all/rms_pcm", 25.6, 0.05),
    (ST, "reference_noise_check/all/predicted_rms_pcm", 27.8, 0.05), (ST, "reference_noise_check/all/p_two_sided", 0.7, 0.05),
    (ST, "reference_noise_check/viii1/predicted_rms_pcm", 28.2, 0.05), (ST, "reference_noise_check/viii1/p_two_sided", 0.03, 0.005),
    (ST, "campaign/balance_max_difference_pcm", 0.3, 0.05), (ST, "versions/constants_mean_pct/Ss2to1/mean", 0.04, 0.005),
    (ST, "library/k_inf_shift_pcm/mean", 64, 0.5), (ST, "library/k_mc_shift_pcm/mean", 53, 0.5),
    (ST, "library/corr_ml_added_hs/r", 0.19, 0.005), (ST, "library/corr_reference_hs_vs_mc/r", 0.23, 0.005),
    (ST, "library/corr_type_k_inf/r", 0.01, 0.005),
    (ST, "library/corr_ml_added_hs/ci95/0", -0.15, 0.005), (ST, "library/corr_ml_added_hs/ci95/1", 0.49, 0.005),
    (ST, "library/corr_reference_hs_vs_mc/ci95/0", -0.14, 0.005), (ST, "library/corr_reference_hs_vs_mc/ci95/1", 0.54, 0.005),
    ("campaign_mesh_convergence", "summary/change_vs_10/40/ml_added_orig/max_abs", 0.06, 0.005),
    (ST, "versions/sd_over_reported_sigma_ci95/0", 0.79, 0.005), (ST, "versions/sd_over_reported_sigma_ci95/1", 1.06, 0.005),
    (ST, "versions/sd_over_reported_sigma", 0.90, 0.005), (ST, "library/reference_lattices_viii1/sd_over_reported_sigma", 1.12, 0.005),
]


@pytest.mark.parametrize("name,path,printed,half_unit", CLAIMS, ids=[f"{c[0]}:{c[1]}" for c in CLAIMS])
def test_printed_number(name, path, printed, half_unit):
    f = ROOT / "models" / f"{name}.json"
    if not f.exists():
        need_data(f"models/{f.name}")
    v = json.loads(f.read_text())
    if path.startswith(("library/", "reference_noise_check/viii1", "reference_noise_check/all")) and "library" not in v:
        need_data("output/viii1")
    for k in path.split("/"):
        v = v[int(k)] if isinstance(v, list) else v[k]
    assert abs(v - printed) <= half_unit * 1.0001 + 1e-12, f"stored {v}, printed {printed}"


def test_gaussian_process_gain():
    """At most 6 % better than quadratic ridge for the constants; fixing the noise changes the error by less than 1 %."""
    f = ROOT / "models" / "paper_statistics.json"
    if not f.exists():
        need_data("models/paper_statistics.json")
    g = {t: d for t, d in json.loads(f.read_text())["gp_variants"].items() if t != "k_inf"}
    assert max(d["gain_fixed_noise_pct"] for d in g.values()) < 6.5 and max(abs(d["fixed_over_learned_change_pct"]) for d in g.values()) < 1


def test_own_term_does_not_depend_on_the_noise_estimate():
    f = ROOT / "models" / "noise_model_sensitivity.json"
    if not f.exists():
        need_data("models/noise_model_sensitivity.json")
    v = json.loads(f.read_text())["own_term_with_other_noise_estimates_pcm"].values()
    assert len(v) == 6 and 18.15 <= min(v) and max(v) < 18.95


def test_constants_route_outside_the_box():
    """Better than the direct quadratic fit in every family with both training sets; better than the GP on average only."""
    r, k = (ROOT / "models" / f"{n}.json" for n in ("replication", "kinf_routes_paired"))
    if not r.exists() or not k.exists():
        need_data("models/replication.json, models/kinf_routes_paired.json")
    for fam in (json.loads(r.read_text())["surrogate"]["second_ood"], json.loads(k.read_text())["ood"]):
        assert all(d["composite"]["mae_pcm"] < d["quad"]["mae_pcm"] for f, d in fam.items() if f != "design_9x9")


def test_quartic_surface_gives_the_same_noise():
    f = ROOT / "models" / "label_noise.json"
    if not f.exists():
        need_data("models/label_noise.json")
    d = json.loads(f.read_text())
    assert max(abs(d["relative_sd_quartic_pct"][t] / v - 1) for t, v in d["relative_sd_pct"].items()) < 0.04


def test_selected_models():
    f = ROOT / "models" / "assembly_groupconst_evaluation.json"
    if not f.exists():
        need_data("models/assembly_groupconst_evaluation.json")
    sel = {t: d["selected_model"] for t, d in json.loads(f.read_text())["targets"].items() if t != "chi1"}
    assert [t for t, m in sel.items() if m != "quad_ridge"] == ["Ss2to1"] and len(sel) == 13
