"""Verification of the two-group diffusion solver (common/diffusion2g.py) on the IAEA 2-D PWR benchmark.

Specification: Argonne Code Center Benchmark Problem Book, ANL-7416 Supplement 2 (1977), problem 11-A2
(two groups, 20 cm assemblies, quarter core to 170 cm, axial buckling Bz^2 = 0.8e-4 added as D_g*Bz^2 to the
removal of both groups in every region, outer boundary dphi/dn = -0.4692 phi / D). Reference eigenvalue 1.02959
(extrapolated mesh-centred finite differences, solution 11-A2-1; VENTURE 136^2 / 272^2 quarter-core meshes give
1.02954 / 1.02958). Reference octant assembly powers: nodal solution 11-A2-3 (Table 3, core average 1).

Same-mesh check: on VENTURE's 34^2 quarter-core mesh (h = 5 cm, n_cell = 4) the solver must reproduce VENTURE's k
and its 38 octant zone-average fluxes in both groups (11-A2-1 Tables 1-3). This is the check that pins the boundary
coefficient: with the Marshak value 0.5 instead of 0.4692, k moves by only 0.3 pcm, but the outer-reflector fluxes
come out up to 0.53 % low relative to the core, so no single normalisation factor matches all 76 values to better than
0.29 % (0.04 % with 0.4692).

The quarter-core map is unfolded to the full 17x17-assembly core (the half assemblies on the symmetry axes become
whole assemblies), which the solver handles with its vacuum boundary, a non-Marshak coefficient (gamma = 0.4692)
and void nodes outside the staircase core edge. The production calculations use neither (gamma = 0.5, no voids);
the interior finite-difference operator is the same.

    python 03_core_closure/benchmark_iaea2d.py        # -> models/benchmark_iaea2d.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402

PITCH = 20.0
BZ2 = 0.8e-4
GAMMA = 0.4692
K_REF = 1.02959
# VENTURE k on its uniform quarter-core meshes 17^2, 34^2, 68^2, 136^2, 272^2 (h in cm; our n_cell = 2, 4, 8, 16, 32):
# 11-A2-1 Table 1, book p. 441. Its 9^2 mesh (1.03208) has half-width cells on the axes and no uniform counterpart.
K_VENTURE = {10.0: 1.02965, 5.0: 1.02924, 2.5: 1.02944, 1.25: 1.02954, 0.625: 1.02958}
K_VENTURE_34 = K_VENTURE[5.0]
# quarter core, row index = y interval from the centre (0-10, 10-30, ..., 150-170), column = x interval
QUARTER = np.array([
    [3, 2, 2, 2, 3, 2, 2, 1, 4],
    [2, 2, 2, 2, 2, 2, 2, 1, 4],
    [2, 2, 2, 2, 2, 2, 1, 1, 4],
    [2, 2, 2, 2, 2, 2, 1, 4, 4],
    [3, 2, 2, 2, 3, 1, 1, 4, 0],
    [2, 2, 2, 2, 1, 1, 4, 4, 0],
    [2, 2, 1, 1, 1, 4, 4, 0, 0],
    [1, 1, 1, 4, 4, 4, 0, 0, 0],
    [4, 4, 4, 4, 0, 0, 0, 0, 0],
])
XS = {  # D1, D2, Sigma_1->2, Sigma_a1, Sigma_a2, nuSigma_f2
    1: (1.5, 0.4, 0.02, 0.01, 0.080, 0.135),
    2: (1.5, 0.4, 0.02, 0.01, 0.085, 0.135),
    3: (1.5, 0.4, 0.02, 0.01, 0.130, 0.135),
    4: (2.0, 0.3, 0.04, 0.00, 0.010, 0.0),
}
# octant assembly powers, solution 11-A2-3 (nodal, h = 3 1/3 cm), [y][x] for x >= y, core average 1
P_REF = {(0, 0): 0.746, (0, 1): 1.310, (0, 2): 1.454, (0, 3): 1.211, (0, 4): 0.610, (0, 5): 0.935, (0, 6): 0.934,
         (0, 7): 0.755, (1, 1): 1.435, (1, 2): 1.480, (1, 3): 1.315, (1, 4): 1.070, (1, 5): 1.036, (1, 6): 0.950,
         (1, 7): 0.736, (2, 2): 1.469, (2, 3): 1.345, (2, 4): 1.179, (2, 5): 1.070, (2, 6): 0.975, (2, 7): 0.692,
         (3, 3): 1.193, (3, 4): 0.967, (3, 5): 0.906, (3, 6): 0.846, (4, 4): 0.471, (4, 5): 0.686, (4, 6): 0.597,
         (5, 5): 0.585}
# Octant zones of the VENTURE flux tables, numbered as the lower-octant "Fuel Assembly Identification" of BSS-11
# Fig. 1 (ANL-7416 Suppl. 2, book p. 277): row by row from the core centre, each row starting on the diagonal; rows
# j = 0..6 (y = 0-10, 10-30, ..., 110-130 cm) hold 9, 8, 7, 6, 4, 3, 1 zones. Zone n is ZONES[n - 1] = (j, i), the
# (y, x) interval of QUARTER: zone 1 = (0, 0), 9 = (0, 8), 10 = (1, 1), 30 = (3, 8), 34 = (4, 7), 38 = (6, 6).
ZONES = [(j, j + m) for j, n in enumerate((9, 8, 7, 6, 4, 3, 1)) for m in range(n)]
# Zone-average fluxes of VENTURE (mesh-centred finite differences), solution 11-A2-1, column "34x34", zones 1-38 in
# order: fast group = Table 2 (book p. 443), thermal group = Table 3 (book p. 444). Arbitrary common normalisation
# (the printed factor 1.78 is not needed). Every entry of these two columns is printed to 4 significant figures.
VENTURE_34_FAST = np.array([
    19.37, 25.30, 27.46, 23.06, 15.32, 17.01, 16.15, 10.76, 1.531,          # zones 1-9
    27.28, 27.90, 24.63, 19.96, 18.54, 16.34, 10.46, 1.458,                 # zones 10-17
    27.53, 24.96, 21.50, 18.93, 15.80, 8.616, 1.088,                        # zones 18-24
    22.00, 17.75, 15.83, 12.01, 2.686, 0.3136,                              # zones 25-30
    11.32, 11.31, 7.482, 1.080,                                             # zones 31-34
    7.320, 1.789, 0.2511,                                                   # zones 35-37
    0.2844,                                                                 # zone 38
])
VENTURE_34_THERMAL = np.array([
    3.202, 5.891, 6.446, 5.372, 2.531, 3.957, 3.797, 2.863, 4.105,          # zones 1-9
    6.401, 6.548, 5.779, 4.647, 4.351, 3.848, 2.781, 3.891,                 # zones 10-17
    6.462, 5.860, 5.047, 4.450, 3.918, 2.494, 2.944,                        # zones 18-24
    5.162, 4.138, 3.726, 3.224, 6.518, 1.336,                               # zones 25-30
    1.878, 2.780, 2.156, 3.041,                                             # zones 31-34
    2.129, 4.330, 1.059,                                                    # zones 35-37
    1.222,                                                                  # zone 38
])


def full_core_layout():
    idx = np.abs(np.arange(-8, 9))
    return QUARTER[np.ix_(idx, idx)]


def constants(layout):
    gc = {k: np.zeros(layout.shape) for k in d2.KEYS}
    for reg, (D1, D2, s12, a1, a2, nf2) in XS.items():
        m = layout == reg
        gc["D1"][m], gc["D2"][m] = D1, D2
        gc["Sa1"][m], gc["Sa2"][m] = a1 + D1 * BZ2, a2 + D2 * BZ2
        gc["Ss1to2"][m] = s12
        gc["nuSf2"][m] = nf2
        gc["Sf2"][m] = nf2            # power is proportional to nu*Sigma_f2 (single fissile group, same nu)
    return gc


def solve(n_cell, gamma=GAMMA):
    layout = full_core_layout()
    t0 = time.time()
    k, P, it = d2.solve(constants(layout), n_cell, PITCH, tol=1e-10, max_outer=20000, bc="vacuum", gamma=gamma)
    return k, P, time.time() - t0, layout


def octant_powers(P):
    c = 8                                                   # centre assembly index in the 17x17 core
    return {(j, i): float(P[c + j, c + i]) for (j, i) in P_REF}


def zone_fluxes(n_cell, gamma=GAMMA):
    """k, the zone-average fast and thermal fluxes of the 38 octant zones (ZONES order) and the 17x17 power map.
    A zone average over a whole assembly equals VENTURE's average over its quarter-core part (symmetry)."""
    layout = full_core_layout()
    k, P, _, phi1, phi2 = d2.solve(constants(layout), n_cell, PITCH, tol=1e-10, max_outer=20000, bc="vacuum",
                                   gamma=gamma, return_flux=True)
    n, c = layout.shape[0], layout.shape[0] // 2
    avg = [phi.reshape(n, n_cell, n, n_cell).mean(axis=(1, 3)) for phi in (phi1, phi2)]
    fast, thermal = (np.array([a[c + j, c + i] for j, i in ZONES]) for a in avg)
    return k, fast, thermal, P


def max_dev_one_factor(ours, ref):
    """Smallest achievable max |s * ours / ref - 1| over one common normalisation factor s. With r = ours / ref the
    optimum is s = 2 / (r_max + r_min), where the deviation is (r_max - r_min) / (r_max + r_min)."""
    r = np.asarray(ours, dtype=float) / np.asarray(ref, dtype=float)
    return float((r.max() - r.min()) / (r.max() + r.min()))


def venture_same_mesh(gamma=GAMMA):
    """Comparison with VENTURE on its own 34^2 quarter-core mesh (n_cell = 4, h = 5 cm): k, the 76 zone-average fluxes
    after one common factor, and the 29 fuel-zone assembly powers (nuSigma_f2 = 0.135 in every fuel region, so the
    power is proportional to the thermal flux; core average 1 over the 177 fuel assemblies of the full core)."""
    k, fast, thermal, P = zone_fluxes(4, gamma)
    flux_dev = max_dev_one_factor(np.concatenate([fast, thermal]),
                                  np.concatenate([VENTURE_34_FAST, VENTURE_34_THERMAL]))
    fuel = np.array([QUARTER[z] in (1, 2, 3) for z in ZONES])
    mult = np.array([1 if j == i == 0 else 4 if j == 0 or j == i else 8 for j, i in ZONES])   # copies in the full core
    p_venture = VENTURE_34_THERMAL[fuel] * mult[fuel].sum() / (mult[fuel] * VENTURE_34_THERMAL[fuel]).sum()
    c = P.shape[0] // 2
    p_ours = np.array([P[c + j, c + i] for j, i in np.array(ZONES)[fuel]])
    return {"k": k, "k_minus_venture_pcm": (k - K_VENTURE_34) * 1e5, "flux_max_rel_dev": flux_dev,
            "power_max_rel_dev": float(np.max(np.abs(p_ours / p_venture - 1)))}


def main():
    res, ks = {}, {}
    for n_cell in (2, 4, 5, 8, 10, 16, 20, 32):
        k, P, t, _ = solve(n_cell)
        h = PITCH / n_cell
        po = octant_powers(P)
        err = [po[key] / P_REF[key] - 1 for key in P_REF]
        ks[h] = k
        res[f"h={h:g}cm"] = {"k": k, "k_minus_ref_pcm": (k - K_REF) * 1e5, "seconds": t,
                             "power_max_rel_err_pct": float(np.max(np.abs(err)) * 100),
                             "power_rms_rel_err_pct": float(np.sqrt(np.mean(np.square(err))) * 100),
                             "power_max": float(max(po.values()))}
        print(f"h = {h:5.3f} cm: k = {k:.6f} ({(k - K_REF) * 1e5:+6.1f} pcm vs 1.02959), "
              f"octant power max |err| {res[f'h={h:g}cm']['power_max_rel_err_pct']:.2f} %, {t:.1f} s", flush=True)
    h1, h2 = 1.25, 0.625
    k_ext = ks[h2] + (ks[h2] - ks[h1]) / 3.0                # h^2 Richardson extrapolation from 1.25 and 0.625 cm
    vm, vm_marshak = venture_same_mesh(), venture_same_mesh(gamma=0.5)
    out = {"reference": "ANL-7416 Suppl. 2 (1977) problem 11-A2: k = 1.02959 (extrapolated FD, 11-A2-1); "
                        "powers from nodal solution 11-A2-3", "k_ref": K_REF, "gamma": GAMMA, "bz2": BZ2,
           "meshes": res, "k_extrapolated_h2": k_ext, "k_extrapolated_minus_ref_pcm": (k_ext - K_REF) * 1e5,
           "venture_same_mesh": {f"h={h:g}cm": {"venture": kv, "ours": ks[h], "diff_pcm": (ks[h] - kv) * 1e5}
                                 for h, kv in K_VENTURE.items()},
           "venture_34x34_same_mesh": {
               "source": "11-A2-1 (VENTURE, 34x34 quarter-core mesh): k Table 1 (book p. 441), zone-average fluxes "
                         "Tables 2-3 (book pp. 443-444); ours at n_cell = 4 (h = 5 cm)",
               "k": vm["k"], "venture": K_VENTURE_34, "diff_pcm": vm["k_minus_venture_pcm"],
               "zone_flux_max_rel_dev_pct_one_factor": vm["flux_max_rel_dev"] * 100,
               "fuel_power_max_rel_dev_pct": vm["power_max_rel_dev"] * 100,
               "with_gamma_0.5": {"diff_pcm": vm_marshak["k_minus_venture_pcm"],
                                  "zone_flux_max_rel_dev_pct_one_factor": vm_marshak["flux_max_rel_dev"] * 100}}}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from project_config import MODEL_DIR
    (MODEL_DIR / "benchmark_iaea2d.json").write_text(json.dumps(out, indent=2))
    print(f"h^2-extrapolated k = {k_ext:.6f} ({out['k_extrapolated_minus_ref_pcm']:+.1f} pcm vs 1.02959); "
          f"VENTURE same mesh: " + ", ".join(f"{h}: {v['diff_pcm']:+.1f} pcm" for h, v in out["venture_same_mesh"].items()))
    print(f"VENTURE 34x34 same mesh: k {vm['k_minus_venture_pcm']:+.2f} pcm, 76 zone fluxes within "
          f"{vm['flux_max_rel_dev'] * 100:.3f} % after one factor (gamma = 0.5 would give "
          f"{vm_marshak['flux_max_rel_dev'] * 100:.3f} %), fuel powers within {vm['power_max_rel_dev'] * 100:.3f} %")


if __name__ == "__main__":
    main()
