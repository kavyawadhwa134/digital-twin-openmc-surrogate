"""Three definitions of a broad-group diffusion coefficient from fine-group reaction rates (LWR paper, comment 6; derivation note, Sec. 10).

Input, per region, fine groups h ordered from high to low energy: track-length flux phi_h and total rate T_h, analog flux, and the first Legendre
moment of the scattering rate S1[h_in, h_out].

  present   D = 1 / (3 <Str>), <Str> the flux average of Str_h = T_h/phi_h - S1_in,h/phi_h,  S1_in,h = sum_h' S1[h', h].
            With the analog flux in the scattering term, as in OpenMC, it is the diffusion coefficient of the present two-group tallies.
  inverse   D = sum_h phi_h / (3 Str_h) / sum_h phi_h : invert in fine groups, then average
  current   D = sum_h j_h / sum_h phi_h, with j from the fine-group P1 equations  (T_h/phi_h) j_h - sum_h' (S1[h', h]/phi_h') j_h' = phi_h / 3,
            i.e. all fine groups have the same spatial shape; no in-scatter or out-scatter approximation
"""
from __future__ import annotations

import numpy as np

METHODS = ("present", "inverse", "current")


def collapse(rates: dict, groups: np.ndarray) -> dict:
    """Sum fine groups; groups[h] is the coarse group (0, 1, ...) of fine group h."""
    M = np.eye(int(groups.max()) + 1)[groups]                                   # (fine, coarse)
    out = {k: rates[k] @ M for k in ("flux", "total", "flux_analog")}
    out["scatter_p1"] = np.einsum("...hk,ha,kb->...ab", rates["scatter_p1"], M, M)
    return out


def broad(flux, total, flux_analog, scatter_p1, group) -> dict:
    """D of every broad group and method for one region. group[h]: broad group of fine group h.

    "present" uses every fine group, so that it equals the two-group tally exactly. A fine group that neutrons cross without a collision in the region has no
    analog flux and no usable transport cross section; the other two definitions leave it out, and its share of the flux is reported."""
    group = np.asarray(group)
    n = int(group.max()) + 1
    out = {m: np.full(n, np.nan) for m in METHODS}
    s_all = scatter_p1.sum(0)
    for b in range(n):
        q = group == b
        w, wa = flux[q].sum(), flux_analog[q].sum()
        if w > 0 and wa > 0:
            out["present"][b] = 1.0 / (3.0 * (total[q].sum() / w - s_all[q].sum() / wa))
    ok = (flux > 0) & (flux_analog > 0)
    phi, T, phi_a, S, g = flux[ok], total[ok], flux_analog[ok], scatter_p1[np.ix_(ok, ok)], group[ok]
    s_in = S.sum(0)
    str_h = T / phi - s_in / phi_a
    j = np.linalg.solve(np.diag(T / phi) - (S / phi_a[:, None]).T, phi / 3.0)
    for b in range(n):
        q = g == b
        if not q.any():
            continue
        w = phi[q].sum()
        out["inverse"][b] = (phi[q] / (3.0 * str_h[q])).sum() / w
        out["current"][b] = j[q].sum() / w
    out["non_positive_transport_groups"] = int((str_h <= 0).sum())
    out["dropped_flux_fraction"] = float(1 - phi.sum() / flux.sum()) if flux.sum() > 0 else 0.0
    return out
