"""Fast-group (n,xn) neutron gain x1 taken directly from stored tallies (LWR paper, major comment 4).

Every saved statepoint holds the P0 moment of the scattering events (score "scatter", by outgoing group) and of the emerging
neutrons (score "nu-scatter", by incoming and outgoing group), scored on the same collisions. Their difference, summed over the
groups and divided by the fast flux, is
    x1 = sum_g' (nuSs_1->g' - Ss_1->g')        (1/cm)
without any use of k_inf. (n,xn) reactions have thresholds of MeV order, so the whole gain belongs to the fast group.
The former constant was inferred from the k_inf of the training cases (xn_excess_from_training).

Reads   runs/assembly_sweep_500, runs/validation/{assembly_highstat_test,assembly_ood,assembly_branch_table},
        runs/core_campaign/cfg_*/{core,t*}, runs/reflected_cores/rcfg_*/{core,supercell,t*} and, from the cluster backup, the
        ENDF/B-VIII.1 colorsets. No tallies were kept for the second training set, the repeated colorsets, the ten-times-longer
        references and the ENDF/B-VIII.1 training lattices.
Writes  data/processed/xn_gain_tallied.json   every value (the runs/ folder is needed only to make this file)
        models/xn_gain_tallied.json           dependence on the inputs and test of the k_inf balance

    python 02_assembly/tally_xn_gain.py [--from-table]       # --from-table: use the stored values, no statepoints
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR, RUNS_DIR, ensure_project_dirs  # noqa: E402
from surrogate_uq import INPUTS, load_split  # noqa: E402
from surrogate_variants import kinf_formula  # noqa: E402

TABLE = PROCESSED_DATA_DIR / "xn_gain_tallied.json"


def gain(path: Path) -> list:
    """x1 of every homogenised region of one statepoint (one value for a lattice, one per assembly, row by row, for a core)."""
    with h5py.File(path) as h:
        flt = {int(k.split()[1]): v for k, v in h["tallies/filters"].items() if k.startswith("filter ")}
        found = {}
        for name, t in h["tallies"].items():
            if not name.startswith("tally "):
                continue
            if "name" in t and t["name"][()].decode().startswith("fine_"):       # fine-group tallies of run_review_cases.py
                continue
            scores = [s.decode() for s in t["score_bins"][()]]
            f = [flt[int(i)] for i in t["filters"][()]]
            kind, bins = [x["type"][()].decode() for x in f], [int(x["n_bins"][()]) for x in f]
            est = t["estimator"][()].decode()
            key = ("flux" if est == "tracklength" and "flux" in scores and "energy" in kind else
                   scores[0] if scores in (["scatter"], ["nu-scatter"]) and "legendre" in kind else None)
            if key is None:
                continue
            if key in found:
                raise ValueError(f"{path}: two candidate tallies for {key}")
            v = t["results"][:, :, 0]
            v = v[:, scores.index("flux")] if key == "flux" else v[:, 0]
            v = v.reshape(bins)
            region = [i for i, k in enumerate(kind) if k in ("universe", "mesh")]
            assert len(region) == 1, kind
            v = np.moveaxis(v, region[0], 0)
            kind = [k for k in kind if k not in ("universe", "mesh")]
            if key == "flux":
                v = v[:, 1]                                                      # energy bins ascend: 0 thermal, 1 fast
            else:
                v = np.take(v, 0, axis=1 + kind.index("legendre"))               # P0 moment
                v = v.reshape(len(v), -1).sum(1)                                 # all groups
            found[key] = v
        return ((found["nu-scatter"] - found["scatter"]) / found["flux"]).tolist()


VIII1_RUNS = Path(__file__).resolve().parents[1] / "backups/hpc_ictp26_viii1_2212/ictp26_viii1/runs/core_campaign"


def statepoint(d: Path) -> Path:
    """The run with the most batches: some folders also hold the statepoint of a short trial run."""
    return max(d.glob("statepoint.*.h5"), key=lambda f: int(f.name.split(".")[1]))


def read_all() -> dict:
    sp = statepoint
    jobs = {}
    for sec, folder in (("training", "assembly_sweep_500"), ("highstat", "validation/assembly_highstat_test"),
                        ("ood", "validation/assembly_ood"), ("branch_table", "validation/assembly_branch_table")):
        jobs[sec] = {d.name: sp(d) for d in sorted((RUNS_DIR / folder).iterdir()) if d.is_dir()}
    for sec, folder, pat in (("campaign", RUNS_DIR / "core_campaign", "cfg_*"), ("reflected", RUNS_DIR / "reflected_cores", "rcfg_*"),
                             ("campaign_viii1", VIII1_RUNS, "cfg_*")):
        jobs[sec] = {f"{c.name}/{d.name}": sp(d) for c in sorted(folder.glob(pat)) for d in sorted(c.iterdir()) if d.is_dir()}
    with ThreadPoolExecutor(4) as ex:
        return {sec: dict(zip(j, ex.map(gain, j.values()))) for sec, j in jobs.items()}


def table() -> dict:
    return json.loads(TABLE.read_text())


class GainFit:
    """x1 as a linear function of the eight inputs, fitted to the 375 training cases only."""

    def __init__(self):
        tr, _ = load_split()
        x = np.array([table()["training"][c][0] for c in tr.case_id])
        X = tr[INPUTS].values.astype(float)
        self.lo, self.hi = X.min(0), X.max(0)
        A = self._basis(X)
        self.b = np.linalg.lstsq(A, x, rcond=None)[0]
        r = x - A @ self.b
        self.resid_sd = float(np.sqrt(r @ r / (len(x) - A.shape[1])))
        self.cov = self.resid_sd ** 2 * np.linalg.inv(A.T @ A)
        self.mean, self.sd = float(x.mean()), float(x.std(ddof=1))

    def _basis(self, X):
        return np.column_stack([np.ones(len(X)), (2 * X - self.lo - self.hi) / (self.hi - self.lo)])

    def __call__(self, states) -> np.ndarray:
        X = states[INPUTS].values.astype(float) if isinstance(states, pd.DataFrame) else np.array([[s[k] for k in INPUTS] for s in states], float)
        return self._basis(X) @ self.b


def balance(d: pd.DataFrame, x) -> dict:
    e = (kinf_formula({k: d[k].values for k in d2.KEYS}, x) - d["k_inf"].values) * 1e5
    return {"bias_pcm": float(e.mean()), "se_pcm": float(e.std(ddof=1) / np.sqrt(len(e))), "mae_pcm": float(np.abs(e).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--from-table", action="store_true")
    args = ap.parse_args()
    ensure_project_dirs()
    if not args.from_table:
        TABLE.write_text(json.dumps(read_all(), indent=0))
    from analyze_core_campaign import xn_excess_from_training
    T, fit, (xc, xc_se) = table(), GainFit(), xn_excess_from_training()
    tr, te = load_split()
    hs = pd.concat([pd.read_csv(f) for f in sorted(PROCESSED_DATA_DIR.glob("assembly_highstat_test*.csv"))], ignore_index=True)
    get = lambda d, sec: np.array([T[sec][c][0] for c in d.case_id])  # noqa: E731
    x_all = np.array([v[0] for v in T["training"].values()])
    scale = 100 / fit.mean
    out = {"n": {k: len(v) for k, v in T.items()},
           "x1_per_cm": {"all_500": {"mean": float(x_all.mean()), "se": float(x_all.std(ddof=1) / np.sqrt(len(x_all))), "min": float(x_all.min()), "max": float(x_all.max())},
                         "inferred_from_k_inf": {"mean": xc, "se": xc_se}},
           "linear_fit_375": {"mean": fit.mean, "total_sd_pct": fit.sd * scale, "residual_sd_pct": fit.resid_sd * scale,
                              "sd_explained_by_inputs_pct": float(np.std(fit(tr), ddof=1) * scale),
                              "change_centre_to_edge_pct": {k: [float(b * scale), float(s * scale)] for k, b, s in zip(INPUTS, fit.b[1:], np.sqrt(np.diag(fit.cov))[1:])}},
           "k_inf_from_monte_carlo_constants": {}}
    for name, d, sec in (("training_375", tr, "training"), ("held_out_125", te, "training"), ("highstat_40", hs, "highstat")):
        out["k_inf_from_monte_carlo_constants"][name] = {"as_stored": balance(d, 0.0), "tallied_each_case": balance(d, get(d, sec)),
                                                         "tallied_linear_fit": balance(d, fit(d)), "constant_inferred": balance(d, xc)}
    r = get(hs, "highstat") / fit(hs) - 1
    out["fit_on_highstat_pct"] = {"mean": float(100 * r.mean()), "sd": float(100 * r.std(ddof=1))}
    (MODEL_DIR / "xn_gain_tallied.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
