"""Neutron-balance consistency of the homogenised 2-group constants.

The infinite-medium 2-group eigenvalue built from the stored constants,

    k_2g = (nuSf1*Sr2 + nuSf2*Ss1to2) / (Sr1*Sr2 - Ss1to2*Ss2to1),  Sr1 = Sa1 + Ss1to2, Sr2 = Sa2 + Ss2to1,

is ~190 pcm BELOW OpenMC's k_inf over the whole training set (same offset in the high-statistics set). The
scattering constants are NU-scatter (multiplicity-weighted) matrix elements, so the in-group excess
(nu-1)*Sigma_(n,xn) never enters the diffusion balance: the out-of-group removal uses nuSs1to2 consistently,
but the in-group gain nuSs_gg - Ss_gg is dropped. This script runs ONE lattice calculation that tallies both
the scatter and nu-scatter matrices and tests that hypothesis:

    k_2g            as above (what the core solver effectively uses)
    k_2g_xn         removal reduced by the in-group (n,xn) excess, Sr_g -> Sr_g - (nuSs_gg - Ss_gg)

Output: models/gc_consistency_check.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs as mgxs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from project_config import DEFAULT_CROSS_SECTIONS, MODEL_DIR, RUNS_DIR, ensure_project_dirs
from run_assembly_sweep import E_MAX_EV, THERMAL_CUTOFF_EV, build_assembly_model

NOMINAL = {"fuel_temperature_K": 900.0, "enrichment_wt": 3.75, "moderator_density_g_cm3": 0.715,
           "moderator_temperature_K": 580.0, "boron_ppm": 900.0, "fuel_radius_cm": 0.405,
           "pin_pitch_cm": 1.27, "cladding_thickness_cm": 0.0565}


def k_two_group(Sa, nuSf, S):
    """S[g_in, g_out] scattering used for removal/transfer, chi = (1, 0)."""
    Sr1, Sr2 = Sa[0] + S[0, 1], Sa[1] + S[1, 0]
    return (nuSf[0] * Sr2 + nuSf[1] * S[0, 1]) / (Sr1 * Sr2 - S[0, 1] * S[1, 0])


def main(particles=40000, batches=60, inactive=15):
    ensure_project_dirs()
    os.environ.setdefault("OPENMC_CROSS_SECTIONS", str(DEFAULT_CROSS_SECTIONS))
    openmc.config["cross_sections"] = os.environ["OPENMC_CROSS_SECTIONS"]
    s = NOMINAL
    model, _, root = build_assembly_model(s["fuel_temperature_K"], s["enrichment_wt"], s["moderator_density_g_cm3"],
                                          s["moderator_temperature_K"], s["boron_ppm"], s["fuel_radius_cm"],
                                          s["cladding_thickness_cm"], s["pin_pitch_cm"], 7,
                                          batches=batches, inactive=inactive, particles=particles, seed=2024)
    lib = mgxs.Library(model.geometry)
    lib.energy_groups = mgxs.EnergyGroups([0.0, THERMAL_CUTOFF_EV, E_MAX_EV])
    lib.mgxs_types = ["absorption", "nu-fission", "nu-scatter matrix", "scatter matrix", "total"]
    lib.domain_type = "universe"
    lib.domains = [root]
    lib.by_nuclide = False
    lib.build_library()
    model.tallies = openmc.Tallies()
    lib.add_to_tallies_file(model.tallies, merge=True)
    rdir = RUNS_DIR / "diagnostics" / "gc_consistency"
    rdir.mkdir(parents=True, exist_ok=True)
    sp_path = model.run(cwd=str(rdir), output=False)
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        k_mc, k_std = float(sp.keff.nominal_value), float(sp.keff.std_dev)
    g = lambda t: np.asarray(lib.get_mgxs(root, t).get_xs())
    Sa, nuSf, Stot = g("absorption"), g("nu-fission"), g("total")
    nuS, S = g("nu-scatter matrix").reshape(2, 2), g("scatter matrix").reshape(2, 2)
    k2g = k_two_group(Sa, nuSf, nuS)
    excess = np.diag(nuS - S)                       # in-group (n,xn) neutron gain per unit flux
    Sa_eff = Sa - excess
    k2g_xn = k_two_group(Sa_eff, nuSf, nuS)
    out = {"state": s, "mc": [particles, batches, inactive], "k_inf_mc": k_mc, "k_inf_mc_std_pcm": k_std * 1e5,
           "k_2g_pcm_vs_mc": (k2g - k_mc) * 1e5, "k_2g_xn_corrected_pcm_vs_mc": (k2g_xn - k_mc) * 1e5,
           "in_group_xn_excess": excess.tolist(), "absorption": Sa.tolist(),
           "nu_scatter": nuS.tolist(), "scatter": S.tolist(),
           "balance_check_total_minus_abs_minus_scatter": (Stot - Sa - S.sum(axis=1)).tolist()}
    (MODEL_DIR / "gc_consistency_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("state",)}, indent=1))


if __name__ == "__main__":
    main()
