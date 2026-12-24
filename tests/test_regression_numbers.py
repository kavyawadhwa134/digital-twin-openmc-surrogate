"""Pin the headline numbers to the metrics JSONs so silent drift is caught."""
import json
from pathlib import Path

import pytest
from conftest import need_data

MODELS = Path(__file__).resolve().parents[1] / "models"


def _load(name):
    p = MODELS / name
    if not p.exists():
        need_data(f"models/{name}")
    return json.loads(p.read_text())


def test_pincell_keff():
    if not (MODELS / "pincell_lhs700_rigorous_evaluation.json").exists():
        pytest.skip("water pin-cell study: not part of the LWR paper or its data archive")
    a = _load("pincell_lhs700_rigorous_evaluation.json")["aggregate"]["keff"]
    assert abs(a["mae_pcm_mean"] - 235.55) < 0.5


def test_sfr_pincell_keff():
    d = _load("sfr_pincell_evaluation.json")
    assert abs(d["kinf_mae_pcm"] - 211.2) < 0.5


def test_original_headline_core_case():
    d = _load("core_pipeline_validation.json")
    assert abs(d["surrogate_added_error"]["dk_pcm"] - 94.25) < 0.5
    assert abs(d["diffusion_openmc_GC"]["dk_vs_MC_pcm"] - (-306)) < 3


def test_assembly_k_inf_and_trivial_target():
    d = _load("assembly_groupconst_evaluation.json")
    assert abs(d["targets"]["k_inf"]["mae"] * 1e5 - 152.3) < 1.0
    assert d["targets"]["chi1"]["rel_mae_pct"] < 1e-6      # chi1 is identically 1
