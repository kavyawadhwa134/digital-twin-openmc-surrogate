"""Monte Carlo noise of one training-statistics lattice calculation, measured on the lattices themselves (LWR paper).

The two-group constants are smooth functions of the eight inputs, so the scatter of single-run lattices about a flexible
response surface is their Monte Carlo noise. A cubic polynomial in the inputs (165 terms, plus one offset per additional data
set) is fitted to every constant by least squares; the relative residuals, scaled by sqrt(n/(n-p)), then have the variance of
one run. Any remaining lack of fit would make this estimate too large, which the quartic surface and the repeat-seed runs
check. Whole residual vectors keep the correlations between the constants of one run.

Data: every assembly_groupconst_500*.csv of this data root (single runs, 16,000 neutrons x 30 active batches).
Checks, where the files exist: repeat-seed runs at three states (assembly_label_noise*.csv).

    python 02_assembly/label_noise.py          # -> models/label_noise.json
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs  # noqa: E402

INPUTS = ["fuel_temperature_K", "enrichment_wt", "moderator_density_g_cm3", "moderator_temperature_K", "boron_ppm",
          "fuel_radius_cm", "pin_pitch_cm", "cladding_thickness_cm"]
TARGETS = ["D1", "D2", "Sa1", "Sa2", "nuSf1", "nuSf2", "Sf1", "Sf2", "Ss1to1", "Ss1to2", "Ss2to1", "Ss2to2", "k_inf"]
TRAIN_ACTIVE = 16000 * 30           # active histories of one training lattice
DEGREE = 3


def lattice_sets() -> list:
    return [pd.read_csv(f) for f in sorted(PROCESSED_DATA_DIR.glob("assembly_groupconst_500*.csv"))]


def surface_basis(sets: list, degree: int) -> np.ndarray:
    """Orthonormal basis of all monomials up to `degree` in the scaled inputs, with one offset per additional data set."""
    X = np.vstack([d[INPUTS].values.astype(float) for d in sets])
    z = 2.0 * (X - X.min(0)) / (X.max(0) - X.min(0)) - 1.0
    cols = [np.ones(len(z))] + [np.prod(z[:, list(c)], axis=1) for q in range(1, degree + 1)
                                for c in combinations_with_replacement(range(z.shape[1]), q)]
    which = np.repeat(np.arange(len(sets)), [len(d) for d in sets])
    cols += [(which == i).astype(float) for i in range(1, len(sets))]
    return np.linalg.qr(np.column_stack(cols))[0]


def scatter(targets, degree: int = DEGREE, sets: list | None = None):
    """Relative residuals (lattices x targets) about the surface, scaled to an unbiased variance, and their degrees of freedom."""
    sets = lattice_sets() if sets is None else sets
    Q = surface_basis(sets, degree)
    y = np.vstack([d[list(targets)].values.astype(float) for d in sets])
    n, p = Q.shape
    if n - p < 100:
        raise ValueError(f"{n} lattices are too few for a surface with {p} terms")
    fit = Q @ (Q.T @ y)
    return (y - fit) / fit * np.sqrt(n / (n - p)), n - p


@lru_cache(maxsize=None)
def _cached(targets: tuple):
    return scatter(targets)


def noise_vectors(targets) -> np.ndarray:
    """Joint relative noise vectors of one training-statistics run, one row per lattice."""
    return _cached(tuple(targets))[0]


def covariance(targets) -> np.ndarray:
    """Relative covariance matrix of the given constants for one training-statistics run."""
    E = noise_vectors(targets)
    return E.T @ E / len(E)


def alternative_covariances(targets) -> dict:
    """The same covariance from every other estimate the data allow: single data sets, a quartic surface, repeat-seed runs."""
    sets, out = lattice_sets(), {}
    if len(sets) > 1:
        for i, d in enumerate(sets):
            E = scatter(targets, DEGREE, [d])[0]
            out[f"lattice_set{i + 1}"] = E.T @ E / len(E)
    if sum(map(len, sets)) - 495 >= 100:
        E = scatter(targets, 4)[0]
        out["quartic_surface"] = E.T @ E / len(E)
    reps = [pd.read_csv(f).assign(run_set=i) for i, f in enumerate(sorted(PROCESSED_DATA_DIR.glob("assembly_label_noise*.csv")))]
    for name, d in [(f"repeat_runs_set{i + 1}", d) for i, d in enumerate(reps)] + ([("repeat_runs_all", pd.concat(reps, ignore_index=True))] if len(reps) > 1 else []):
        g = d.groupby(["run_set", "state_tag"])[list(targets)]
        e = (d[list(targets)] / g.transform("mean") - 1.0).values
        out[name] = e.T @ e / (len(d) - g.ngroups)
    return out


def relative_sd(targets) -> dict:
    return {t: float(s) for t, s in zip(targets, np.sqrt(np.diag(covariance(targets))))}


def sensitivities(solve, gc_by_type: dict, keys, step: float = 0.004):
    """d(result)/d(ln constant) for every assembly type, by central differences. solve(gc_by_type) returns k or (k, powers, ...)."""
    def f(t, key, s):
        r = solve({**gc_by_type, t: {**gc_by_type[t], key: gc_by_type[t][key] * (1.0 + s)}})
        k, P = (r[0], r[1]) if isinstance(r, tuple) else (r, 0.0)
        return np.concatenate([[k], np.ravel(P)])
    return {t: np.array([(f(t, k, step) - f(t, k, -step)) / (2.0 * step) for k in keys]) for t in gc_by_type}   # (keys, 1 + powers)


def propagate(solve, gc_by_type: dict, keys, cov: np.ndarray) -> np.ndarray:
    """First-order standard deviation of (k, powers...) for noise with relative covariance `cov`, independent between assembly types."""
    return np.sqrt(sum(np.einsum("ia,ij,ja->a", s, cov, s) for s in sensitivities(solve, gc_by_type, keys).values()))


# ------------------------------------------------------------------ checks and output
def ratio_ci(ratio_sq: float, dof: int) -> dict:
    r = float(np.sqrt(ratio_sq))
    return {"ratio": r, "ci95": [float(r * np.sqrt(dof / stats.chi2.ppf(q, dof))) for q in (0.975, 0.025)], "dof": int(dof)}


def k_ratio_surface(sets: list, degree: int) -> dict:
    """Scatter of k_inf about the surface divided by the uncertainty OpenMC reports."""
    e, dof = scatter(["k_inf"], degree, sets)
    k, s = (np.concatenate([d[c].values for d in sets]) for c in ("k_inf", "k_inf_std"))
    Q = surface_basis(sets, degree)
    r = k - Q @ (Q.T @ k)
    return {**ratio_ci(float((r ** 2).sum() / dof / np.mean(s ** 2)), dof), "scatter_pcm": float(np.sqrt((r ** 2).sum() / dof) * 1e5),
            "reported_rms_pcm": float(np.sqrt(np.mean(s ** 2)) * 1e5)}


def within(d: pd.DataFrame, by: list, cols) -> tuple:
    """Squared deviations from the group means (relative) and their degrees of freedom."""
    m = d.groupby(by)[list(cols)].transform("mean")
    return ((d[list(cols)] / m - 1.0) ** 2).sum(), len(d) - d.groupby(by).ngroups


def k_ratio_repeats(d: pd.DataFrame, by: list) -> dict:
    ss = float(((d.k_inf - d.groupby(by).k_inf.transform("mean")) ** 2).sum())
    dof = len(d) - d.groupby(by).ngroups
    return {**ratio_ci(ss / dof / float((d.k_inf_std ** 2).mean()), dof), "n": len(d), "spread_pcm": float(np.sqrt(ss / dof) * 1e5),
            "reported_rms_pcm": float(np.sqrt((d.k_inf_std ** 2).mean()) * 1e5)}


def main() -> None:
    ensure_project_dirs()
    sets = lattice_sets()
    n = sum(map(len, sets))
    out = {"n_lattices": n, "n_sets": len(sets), "active_histories_per_run": TRAIN_ACTIVE, "degree": DEGREE, "dof": scatter(TARGETS)[1],
           "relative_sd_pct": {t: 100 * s for t, s in relative_sd(TARGETS).items()},
           "k_inf_scatter_over_reported": {"cubic": k_ratio_surface(sets, 3), "cubic_first_set_only": k_ratio_surface(sets[:1], 3)}}
    if n - 495 >= 100:                                              # a quartic surface has 495 terms
        out["k_inf_scatter_over_reported"]["quartic"] = k_ratio_surface(sets, 4)
        E = scatter(TARGETS, 4)[0]
        out["relative_sd_quartic_pct"] = {t: float(100 * s) for t, s in zip(TARGETS, np.sqrt((E ** 2).mean(0)))}
    if len(sets) == 2:                                              # offset between the two sets (code build), from the cubic fit
        y, first = np.concatenate([d.k_inf.values for d in sets]), np.r_[np.zeros(len(sets[0])), np.ones(len(sets[1]))]
        B = surface_basis([pd.concat(sets, ignore_index=True)], 3)  # the same monomials without the offset column
        f = first - B @ (B.T @ first)
        r = y - B @ (B.T @ y)
        off = float(f @ r / (f @ f))
        s2 = float(((r - off * f) ** 2).sum() / (n - B.shape[1] - 1))
        out["k_inf_second_minus_first_set_pcm"] = {"mean": off * 1e5, "se": float(np.sqrt(s2 / (f @ f)) * 1e5)}
    reps = [pd.read_csv(f).assign(run_set=i) for i, f in enumerate(sorted(PROCESSED_DATA_DIR.glob("assembly_label_noise*.csv")))]
    if reps:
        out["repeat_seed_runs"] = {f"set{i + 1}": {**k_ratio_repeats(d, ["state_tag"]), "by_state": {
            s: float(np.sqrt(g.k_inf.var(ddof=1) / (g.k_inf_std ** 2).mean())) for s, g in d.groupby("state_tag", sort=False)}}
            for i, d in enumerate(reps)}
        both = pd.concat(reps, ignore_index=True)
        out["repeat_seed_runs"]["all"] = k_ratio_repeats(both, ["run_set", "state_tag"])
        ss, dof = within(both, ["run_set", "state_tag"], TARGETS)
        out["relative_sd_repeat_runs_pct"] = {t: float(100 * np.sqrt(v / dof)) for t, v in ss.items()}
        if len(reps) == 2:
            a, b = (out["repeat_seed_runs"][k] for k in ("set1", "set2"))
            p = stats.f.sf((a["ratio"] / b["ratio"]) ** 2, a["dof"], b["dof"])
            out["repeat_seed_runs"]["sets_differ_p_two_sided"] = float(2 * min(p, 1 - p))
            out["repeat_seed_runs"]["mean_k_inf_set2_minus_set1_pcm"] = {
                s: [float((g[g.run_set == 1].k_inf.mean() - g[g.run_set == 0].k_inf.mean()) * 1e5),
                    float(np.hypot(*(np.sqrt((x.k_inf_std ** 2).mean() / len(x)) for _, x in g.groupby("run_set"))) * 1e5)]
                for s, g in both.groupby("state_tag", sort=False)}
    (MODEL_DIR / "label_noise.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
