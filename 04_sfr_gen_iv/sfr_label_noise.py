"""Monte Carlo noise of the six-group lattice constants, measured on the training lattices themselves (SFR paper).

The constants are positive, smooth functions of the seven lattice inputs and close to power laws in them, so the scatter of
single-run lattices about a fitted surface is their Monte Carlo noise. ln(constant) is fitted by least squares with a cubic
polynomial in the logarithms of the inputs (120 terms, 520 degrees of freedom for 640 lattices). The residuals, scaled by
sqrt(n/(n-p)), have the variance of one run, and whole residual vectors keep the correlations between the constants of one run.

A surface that does not fit makes the noise too large. A cubic in the plain inputs does this for nu-Sigma_f and Sigma_f, whose
scatter it doubles. Every use of the noise therefore also reports three other estimates: quartic surfaces in plain and in
logarithmic inputs, and the repeat-seed runs (18 runs at three states, 15 degrees of freedom).

The first version of the paper used only the 18 repeat-seed runs at 1.8e5 histories, the lowest of these estimates.

    python 04_sfr_gen_iv/sfr_label_noise.py          # -> models/sfr_label_noise.json
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion_mg as dmg  # noqa: E402
import run_sfr_mg_sweep as mox  # noqa: E402
import run_vtr_assembly_sweep as vtr  # noqa: E402
from label_noise import k_ratio_repeats, propagate, ratio_ci, sensitivities  # noqa: E402,F401
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, ensure_project_dirs  # noqa: E402

# family: (data folder, inputs, lattice set that defines the noise, repeat-seed sets at the same and at other statistics)
FAMILIES = {"mox": (mox.OUT_DIR, mox.INPUTS, "sweep_v3", ("noise_v3", "noise")),
            "vtr": (vtr.OUT_DIR, vtr.INPUTS, "sweep", ("noise",))}
ESTIMATES = {"log_cubic": (True, 3), "log_quartic": (True, 4), "plain_quartic": (False, 4)}        # the first one is used
MAIN = "log_cubic"


def histories(d: pd.DataFrame) -> int:
    """Active histories per run; they must agree within the set."""
    h = (d.particles * (d.batches - d.inactive)).unique()
    if len(h) != 1:
        raise ValueError(f"mixed history counts {h}")
    return int(h[0])


@lru_cache(maxsize=None)
def load(family: str, kind: str) -> pd.DataFrame:
    """One stored lattice set with k_inf from its own six-group constants added as k_const."""
    files = sorted(FAMILIES[family][0].glob(f"{kind}.shard*.csv"))
    if not files:
        raise FileNotFoundError(f"no {kind} data in {FAMILIES[family][0]}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values("case_id").reset_index(drop=True)
    return d.assign(k_const=[dmg.kinf(mox.node_from_row(r)) for r in d.to_dict("records")])


def targets(family: str) -> list:
    d = load(family, FAMILIES[family][2])
    return [t for t in mox.target_names() if d[t].abs().max() > 0]


def basis(X: np.ndarray, degree: int) -> np.ndarray:
    """Orthonormal basis of all monomials up to `degree` in the inputs scaled to [-1, 1]."""
    z = 2.0 * (X - X.min(0)) / (X.max(0) - X.min(0)) - 1.0
    return np.linalg.qr(np.column_stack([np.ones(len(z))] + [np.prod(z[:, list(c)], axis=1) for q in range(1, degree + 1)
                                                            for c in combinations_with_replacement(range(z.shape[1]), q)]))[0]


def scatter(d: pd.DataFrame, inputs, cols, log: bool = True, degree: int = 3):
    """Relative residuals (lattices x constants) about the surface, scaled to an unbiased variance, and their degrees of freedom."""
    X, y = d[list(inputs)].to_numpy(float), d[list(cols)].to_numpy(float)
    if log and not (y > 0).all():
        raise ValueError("a logarithmic surface needs positive constants")
    Q = basis(np.log(X) if log else X, degree)
    n, p = Q.shape
    if n - p < 100:
        raise ValueError(f"{n} lattices are too few for a surface with {p} terms")
    if log:
        r = np.log(y) - Q @ (Q.T @ np.log(y))
    else:
        f = Q @ (Q.T @ y)
        r = (y - f) / f
    return r * np.sqrt(n / (n - p)), n - p


def repeats(d: pd.DataFrame, cols):
    """The same from repeat-seed runs: deviations from the state means."""
    g = d.groupby("state_tag")[list(cols)]
    dof = len(d) - g.ngroups
    return (d[list(cols)] / g.transform("mean") - 1.0).to_numpy() * np.sqrt(len(d) / dof), dof


@lru_cache(maxsize=None)
def covariances(family: str) -> dict:
    """{estimate: relative covariance matrix of targets(family) for ONE active history}; divide by the histories of a run."""
    _, inputs, kind, reps = FAMILIES[family]
    d, cols, out = load(family, kind), targets(family), {}
    for name, (log, degree) in ESTIMATES.items():
        E = scatter(d, inputs, cols, log, degree)[0]
        out[name] = E.T @ E / len(E) * histories(d)
    for r in reps:
        nz = load(family, r)
        E = repeats(nz, cols)[0]
        out["repeat_runs" + r.removeprefix("noise")] = E.T @ E / len(E) * histories(nz)
    return out


def reference_noise_pcm(solve_k, rows_by_type: dict, family: str, n_histories: float) -> dict:
    """{estimate: sd of k in pcm} from the noise of the reference constants (first order, independent between fuel types).

    solve_k(rows_by_type) returns k. rows_by_type: flat rows of constants computed with n_histories active histories."""
    cols = targets(family)
    s = [x[:, 0] for x in sensitivities(solve_k, rows_by_type, cols).values()]
    return {name: float(np.sqrt(sum(v @ C @ v for v in s) / n_histories) * 1e5) for name, C in covariances(family).items()}


def set_noise(family: str, kind: str) -> dict:
    """Noise of the labels of one training set, scaled from the defining set of the family by the histories."""
    base, d = load(family, FAMILIES[family][2]), load(family, kind)
    scale = np.sqrt(histories(base) / histories(d))
    sd = np.sqrt(np.diag(covariances(family)[MAIN]) / histories(d))
    e, _ = scatter(base, FAMILIES[family][1], ["k_const"])
    k_sd = float(np.sqrt(np.mean((e[:, 0] * base.k_const.to_numpy()) ** 2)) * scale * 1e5)
    dk = (d.k_const - d.k_inf).to_numpy() * 1e5
    return {"active_histories": histories(d), "target_rel_std": dict(zip(targets(family), map(float, sd))),
            "k_const_std_pcm": k_sd, "k_const_minus_mc_std_pcm": float(dk.std(ddof=1)),
            "k_inf_reported_std_pcm_mean": float(d.k_inf_std.mean() * 1e5)}


def k_ratio_surface(d: pd.DataFrame, inputs, log: bool, degree: int) -> dict:
    """Scatter of the Monte Carlo k_inf about a surface, divided by the uncertainty OpenMC reports."""
    e, dof = scatter(d, inputs, ["k_inf"], log, degree)
    ms, rep = float(np.mean((e[:, 0] * d.k_inf.to_numpy()) ** 2)), float(np.mean(d.k_inf_std ** 2))
    return {**ratio_ci(ms / rep, dof), "scatter_pcm": float(np.sqrt(ms) * 1e5), "reported_rms_pcm": float(np.sqrt(rep) * 1e5)}


def twice_run_lattices(family: str) -> dict:
    """Independent check: fuel types of the full-size cores that were run at 1.1e6 and again, with new seeds, at 1.1e7 histories."""
    pairs = []
    if family == "mox":
        for f in sorted((mox.OUT_DIR / "cores_fullcore").glob("m*.json")):
            pairs += [(r, mox.OUT_DIR / "fullcore_refs_hs" / f"{f.stem}_t{t}.json") for t, r in json.loads(f.read_text())["ref_types"].items()]
    else:
        for f in sorted((vtr.OUT_DIR / "cores").glob("v0?.json")):
            pairs += [(r, vtr.OUT_DIR / "refs_hs" / f"{f.stem}_t{t}.json") for t, r in json.loads(f.read_text())["ref_types"].items()]
    diff, pred = [], []
    for one, path in pairs:
        two = json.loads(path.read_text())
        diff.append((dmg.kinf(mox.node_from_row(one)) - dmg.kinf(mox.node_from_row(two))) * 1e5)
        h = [r["particles"] * (r["batches"] - r["inactive"]) if "particles" in r else 20000 * 55 for r in (one, two)]
        pred.append(reference_noise_pcm(lambda g: dmg.kinf(mox.node_from_row(g[0])), {0: two}, family, 1.0 / (1.0 / h[0] + 1.0 / h[1])))
    return {"n": len(diff), "k_const_difference_pcm": diff, "rms_pcm": float(np.sqrt(np.mean(np.square(diff)))),
            "expected_rms_pcm": {e: float(np.sqrt(np.mean([p[e] ** 2 for p in pred]))) for e in pred[0]}}


def main() -> None:
    ensure_project_dirs()
    out = {"used": MAIN, "families": {}}
    for fam, (_, inputs, kind, reps) in FAMILIES.items():
        d, cols, C = load(fam, kind), targets(fam), covariances(fam)
        ref = np.sqrt(np.diag(C["plain_quartic"]))
        sd = {}
        for name, (log, degree) in ESTIMATES.items():
            e, dof = scatter(d, inputs, ["k_const"], log, degree)
            sd[name] = {"dof": dof, "k_const_std_pcm": float(np.sqrt(np.mean((e[:, 0] * d.k_const.to_numpy()) ** 2)) * 1e5)}
        for r in reps:
            nz = load(fam, r)
            e, dof = repeats(nz, ["k_const"])
            sd["repeat_runs" + r.removeprefix("noise")] = {"dof": dof, "k_const_std_pcm": float(
                np.sqrt(np.mean((e[:, 0] * nz.k_const.to_numpy()) ** 2) * histories(nz) / histories(d)) * 1e5)}
        for name in sd:
            q = np.sqrt(np.diag(C[name])) / ref
            sd[name]["constants_sd_over_plain_quartic"] = {"min": float(q.min()), "median": float(np.median(q)), "max": float(q.max())}
        plain = np.sqrt(np.mean(scatter(d, inputs, cols, False, 3)[0] ** 2, axis=0) * histories(d)) / ref
        out["families"][fam] = {
            "n_lattices": len(d), "active_histories": histories(d), "estimates": sd,
            "rejected_plain_cubic_sd_over_quartic_max": {"constant": cols[int(plain.argmax())], "ratio": float(plain.max())},
            "k_inf_scatter_over_reported": {n: k_ratio_surface(d, inputs, *v) for n, v in ESTIMATES.items()},
            "k_inf_repeat_runs_over_reported": {r: k_ratio_repeats(load(fam, r), ["state_tag"]) for r in reps},
            "twice_run_lattices": twice_run_lattices(fam)}
    (MODEL_DIR / "sfr_label_noise.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
