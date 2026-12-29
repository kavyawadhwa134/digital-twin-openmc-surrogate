"""Analysis of the runs of run_review_cases.py (LWR paper, major comments 4, 5 and 6 of 27 December 2026).

  absorption   comment 4: reduced absorption against absorption minus the tallied (n,xn) gain, in every new run
  convergence  comment 5: Shannon entropy and k of the fission source, and the test runs with a longer inactive phase and another source
  cores        comment 5: the error terms of Table 7 with the longer core runs. The noise of every term is measured from the independent repeats
  diffusion    comment 6: the nine reflected cores with three definitions of the fast diffusion coefficient, and the effect of the number of fine groups

    python 03_core_closure/analyze_review_cases.py PART        # -> models/review_cases_PART.json; needs the finished runs
The limits used here (LIMITS) were fixed before any run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401
import diffusion2g as d2  # noqa: E402
from diffusion_coefficients import METHODS, broad, collapse  # noqa: E402
from project_config import MODEL_DIR, PROCESSED_DATA_DIR  # noqa: E402

RUNS = PROCESSED_DATA_DIR / "review_runs"
SEED, N_BOOT = 20261230, 4000
LIMITS = {"entropy_sd": 2.0,             # the block means of the entropy stay within this many standard deviations of one batch ...
          "entropy_block": 10,           # ... for blocks of this many batches
          "k_shift_sigma": 3.0,          # k of the test runs against the four regular repeats
          "gain_sigma": 3.0,             # collision against track-length (n,xn) gain, mean over all runs
          "identity_D1": 1e-9}           # fine-group rates collapsed to two groups against the two-group tally (relative)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def root(v):
    return float(np.sqrt(max(float(v), 0.0)))


def load(kind) -> list:
    out = []
    for f in sorted(RUNS.glob(f"{kind}_*.json")):
        d = json.loads(f.read_text())
        d["file"] = f
        out.append(d)
    return out


def need(rows, n, kind):
    if len(rows) != n:
        raise SystemExit(f"{kind}: {len(rows)} of {n} runs are finished")
    v = {(r["openmc_version"], r["library"]) for r in rows}
    if len(v) != 1:
        raise SystemExit(f"{kind}: mixed codes or libraries {v}")
    return rows


def fuel_regions(r) -> np.ndarray:
    """Mask of the fuel regions of one run."""
    return np.array([c["nuSf2"] > 0 for c in r["constants"]])


# ------------------------------------------------------------------ comment 4
def absorption() -> dict:
    from surrogate_variants import kinf_formula
    rows, z, w = [], [], []
    for kind in ("xabs", "core", "conv", "refl", "rlat", "rsc"):
        for r in load(kind):
            q = fuel_regions(r)
            a, b = np.array(r["x1_collision"])[q].mean(), np.array(r["x1_tracklength"])[q].mean()
            events = a * 30 * r["mc"][0] * (r["mc"][1] - r["mc"][2])                 # about 30 cm of fast flux per source neutron
            rows.append({"kind": kind, "args": r["args"], "x1_collision": float(a), "x1_tracklength": float(b), "ratio": float(a / b)})
            z.append(a / b - 1); w.append(events)
    if not rows:
        raise SystemExit("no run is finished")
    z, w = np.array(z), np.array(w)
    mean = float((w * z).sum() / w.sum())
    chi = float(np.sqrt(np.sum(w * (z - mean) ** 2) / max(len(z) - 1, 1)))               # scatter in units of the counting noise
    se = max(chi, 1.0) / np.sqrt(w.sum())
    out = {"n_runs": len(rows), "collision_over_tracklength_minus_1": {"mean": mean, "se": float(se)}, "scatter_over_counting_noise": chi, "agree": bool(abs(mean) <= LIMITS["gain_sigma"] * se)}
    x = [r for r in load("xabs")]
    if x:
        r, c = x[0], x[0]["constants"][0]
        g = {"collision": r["x1_collision"][0], "reduced_absorption": r["x1_tracklength"][0]}
        out["nominal_lattice"] = {"Sa1": c["Sa1"], "reduced_absorption_1": c["Sa1"] - g["reduced_absorption"], "Sa1_minus_x1": c["Sa1"] - g["collision"], "k_inf": r["k_eff"], "k_inf_std_pcm": r["k_eff_std"] * 1e5,
                                  "k_from_constants_minus_mc_pcm": {"as_stored": float((kinf_formula(c) - r["k_eff"]) * 1e5), **{k: float((kinf_formula(c, v) - r["k_eff"]) * 1e5) for k, v in g.items()}}}
    return {**out, "runs": rows}


# ------------------------------------------------------------------ comment 5: source convergence
def entropy_converged_at(h, inactive) -> int:
    """First batch from which every block mean of the entropy stays within the limit around the mean of the last half of the active batches."""
    h, n = np.asarray(h, float), LIMITS["entropy_block"]
    ref = h[inactive + (len(h) - inactive) // 2:]
    lim = LIMITS["entropy_sd"] * ref.std(ddof=1)
    blocks = np.convolve(h, np.ones(n) / n, mode="valid")                            # blocks[i]: mean of batches i ... i+n-1
    bad = np.flatnonzero(np.abs(blocks - ref.mean()) > lim)
    return int(bad[-1] + 1) if len(bad) else 0


def convergence() -> dict:
    from run_review_cases import CONV_CORES, N_CORES, N_REFL, REFL_REPEATS, REPEATS
    core, conv, refl = need(load("core"), N_CORES * REPEATS, "core"), need(load("conv"), 2 * len(CONV_CORES), "conv"), need(load("refl"), N_REFL * REFL_REPEATS, "refl")
    rows, tests = [], []
    for r in core + conv + refl:
        h, n = np.array(r["entropy"]), r["mc"][2]
        rows.append({"kind": r["kind"], "args": r["args"], "inactive": n, "converged_at": entropy_converged_at(h, n), "plateau": float(h[n + (len(h) - n) // 2:].mean()), "sd": float(h[n:].std(ddof=1))})
    for r in conv:
        reg = [q for q in core if q["args"][0] == r["args"][0]]
        k, s = np.mean([q["k_eff"] for q in reg]), np.sqrt(np.sum([q["k_eff_std"] ** 2 for q in reg])) / len(reg)
        d = r["k_eff"] - k
        P, Q = np.mean([np.array(q["fission"]) / np.mean(q["fission"]) for q in reg], axis=0), np.array(r["fission"]) / np.mean(r["fission"])
        tests.append({"args": r["args"], "k_minus_regular_pcm": float(d * 1e5), "sigma": float(d / np.hypot(s, r["k_eff_std"])), "power_max_difference_pct": float(np.abs(Q / P - 1).max() * 100),
                      "plateau_minus_regular_sd": float((next(x["plateau"] for x in rows if x["kind"] == "conv" and x["args"] == r["args"]) - np.mean([x["plateau"] for x in rows if x["kind"] == "core" and x["args"][0] == r["args"][0]])) / np.mean([x["sd"] for x in rows if x["kind"] == "core" and x["args"][0] == r["args"][0]]))})
    late = [r for r in rows if r["converged_at"] > r["inactive"]]
    return {"n_runs": len(rows), "latest_convergence_batch": {k: max(r["converged_at"] for r in rows if r["kind"] == k) for k in {r["kind"] for r in rows}}, "not_converged_before_active_batches": [[r["kind"], *r["args"]] for r in late],
            "tests": tests, "tests_pass": all(abs(t["sigma"]) <= LIMITS["k_shift_sigma"] for t in tests), "runs": rows}


# ------------------------------------------------------------------ comment 5: error terms
def cores() -> dict:
    import review_reanalysis as rr
    from analyze_core_campaign import CELLS, pcm, with_xn
    from run_review_cases import N_CORES, REPEATS
    runs = need(load("core"), N_CORES * REPEATS, "core")
    rr.TALLIED = True                                                                # gains tallied in the reference lattices, fit for the surrogate
    cs, _ = rr.campaign()
    terms, rows = ("spatial", "environment", "ml_added", "environment_hs", "ml_added_hs", "classical_hs", "ml_pipeline"), []
    for c in cs:
        rep = [r for r in runs if r["args"][0] == c.id]
        assert len(rep) == REPEATS and all(r["cfg"]["layout"] == c.layout.tolist() for r in rep)
        k_hs, P_hs = rr.solve(c, c.hs, rr.per_node(c, c.x_ref))
        k_ml, P_ml = rr.solve(c, c.ml, rr.per_node(c, c.x_ml))
        k_ref = rr.solve(c, c.ref, rr.per_node(c, c.x_ref))[0]
        node = lambda r, k: np.array([q[k] for q in r["constants"]]).reshape(c.n, c.n)  # noqa: B023,E731
        gain = lambda r: np.array(r["x1_tracklength"]).reshape(c.n, c.n)                 # noqa: B023,E731
        k_of = lambda g, x: d2.solve(with_xn(g, x), CELLS, c.pitch)[0]                    # noqa: B023,E731

        def split(k_mc, k_mesh):
            return dict(zip(terms, (pcm(k_mesh, k_mc), pcm(k_ref, k_mesh), pcm(k_ml, k_ref), pcm(k_hs, k_mesh), pcm(k_ml, k_hs),  # noqa: B023
                                     pcm(k_hs, k_mc), pcm(k_ml, k_mc))))  # noqa: B023
        each = [split(r["k_eff"], k_of({k: node(r, k) for k in d2.KEYS}, gain(r))) for r in rep]
        k_mc = float(np.mean([r["k_eff"] for r in rep]))
        g_mean, x_mean = {k: np.mean([node(r, k) for r in rep], axis=0) for k in d2.KEYS}, np.mean([gain(r) for r in rep], axis=0)
        k_mesh = k_of(g_mean, x_mean)
        mean = split(k_mc, k_mesh)
        P = np.mean([np.array(r["fission"]) / np.mean(r["fission"]) for r in rep], axis=0)
        rows.append({"id": c.id, "core_n": c.n, "k_mc": k_mc, "sigma_reported_pcm": float(np.sqrt(np.sum([r["k_eff_std"] ** 2 for r in rep])) / len(rep) * 1e5), "k_minus_previous_pcm": pcm(k_mc, c.k_mc), "previous_sigma_pcm": c.k_mc_std,
                     "balance_in_core": pcm(k_of(g_mean, 0.0), k_mesh), **mean, "variance_of_mean": {t: float(np.var([e[t] for e in each], ddof=1) / len(rep)) for t in terms}, "k_spread_over_reported": float(np.std([r["k_eff"] for r in rep], ddof=1) / np.sqrt(np.mean([r["k_eff_std"] ** 2 for r in rep]))),
                     "power_error_ml_max_pct": float(np.abs(P_ml / P - 1).max() * 100), "power_error_classical_max_pct": float(np.abs(P_hs / P - 1).max() * 100)})
    noise = {p["id"]: p for p in json.loads((MODEL_DIR / "core_campaign_highstat.json").read_text())["per_config"]}
    # noise of the references, common to all repeats of a core: single-run and high-statistics (HS) lattices
    single, hs = (np.array([noise[c.id][q] ** 2 + rr.gain_noise_k(c, g) for c, g in zip(cs, gs)]) for q, gs in (("ref_noise_orig_pcm", [c.ref for c in cs]), ("ref_noise_hs_pcm", [c.hs for c in cs])))
    ref2 = {"environment": single, "ml_added": single, "environment_hs": hs, "ml_added_hs": hs, "classical_hs": hs}
    rng, out = np.random.default_rng(SEED), {}
    i = rng.integers(len(rows), size=(N_BOOT, len(rows)))
    for t in terms:
        v, e = np.array([r[t] for r in rows]), np.array([r["variance_of_mean"][t] for r in rows]) + ref2.get(t, 0.0)
        b = (v[i] ** 2).mean(1) - e[i].mean(1)
        out[t] = {"mean": float(v.mean()), "se_mean": float(v.std(ddof=1) / np.sqrt(len(v))), "mean_abs": float(np.abs(v).mean()), "mean_abs_from_noise_alone": float(np.sqrt(2 / np.pi) * np.sqrt(e).mean()), "max_abs": float(np.abs(v).max()), "rms": rms(v), "noise_rms": root(e.mean()),
                  "rms_without_noise": root((v ** 2).mean() - e.mean()), "ci95": [root(q) for q in np.quantile(b, [0.025, 0.975])], "resolved": bool(np.quantile(b, 0.025) > 0)}
    # Table 7: mean / mean absolute / maximum absolute; sigma of k_MC; power error of the surrogate pipeline, mean and worst
    size, table = np.array([r["core_n"] for r in rows]), {}
    for lab, q in (("all", size > 0), ("3x3", size == 3), ("4x4", size == 4), ("5x5", size == 5)):
        col = lambda k: np.array([r[k] for r in rows])[q]  # noqa: B023,E731
        table[lab] = {**{t: [float(col(t).mean()), float(np.abs(col(t)).mean()), float(np.abs(col(t)).max())] for t in (*terms, "balance_in_core")}, "sigma_k_mc": float(col("sigma_reported_pcm").mean()),
                      **{p: [float(col(p).mean()), float(col(p).max())] for p in ("power_error_ml_max_pct", "power_error_classical_max_pct")}}
    z = np.array([r["k_minus_previous_pcm"] / np.hypot(r["previous_sigma_pcm"], r["sigma_reported_pcm"]) for r in rows])
    return {"table7": table, "terms_pcm": out, "k_sigma_reported_mean_pcm": float(np.mean([r["sigma_reported_pcm"] for r in rows])), "k_spread_over_reported": rms([r["k_spread_over_reported"] for r in rows]), "dof": len(rows) * (REPEATS - 1),
            "k_against_previous_runs": {"chi2": float((z ** 2).sum()), "n": len(z), "max_abs_sigma": float(np.abs(z).max()), "mean_pcm": float(np.mean([r["k_minus_previous_pcm"] for r in rows]))}, "per_config": rows}


# ------------------------------------------------------------------ comment 6
def coarse_groups(edges_ascending, merge) -> tuple:
    """(coarse group of every fine group, broad group of every coarse group), high to low energy; `merge` fine groups at a time, never across 0.625 eV."""
    lower = edges_ascending[:-1][::-1]
    b = (lower < 0.625 * (1 - 1e-9)).astype(int)
    lab, cur = np.empty(len(b), int), -1
    for g in (0, 1):
        idx = np.flatnonzero(b == g)
        for q in range(0, len(idx), merge):
            cur += 1
            lab[idx[q:q + merge]] = cur
    return lab, np.array([b[lab == c][0] for c in range(cur + 1)])


def coefficients(npz, merge=1) -> dict:
    """D[method] as (region, broad group), and the diagnostics, from the fine-group rates of one run."""
    r = {k: np.asarray(npz[k], float) for k in ("flux", "total", "flux_analog", "scatter_p1")}
    lab, group = coarse_groups(np.asarray(npz["edges_ascending"]), merge)
    r = collapse(r, lab) if merge > 1 else r
    res = [broad(r["flux"][i], r["total"][i], r["flux_analog"][i], r["scatter_p1"][i], group) for i in range(len(r["flux"]))]
    return {**{m: np.array([q[m] for q in res]) for m in METHODS}, "non_positive": int(sum(q["non_positive_transport_groups"] for q in res)), "dropped": float(max(q["dropped_flux_fraction"] for q in res)), "n_groups": len(group)}


def average(files) -> dict:
    """Rates of independent repeats, averaged (each is per source neutron and all have the same length)."""
    z = [np.load(f) for f in files]
    return {**{k: np.mean([q[k] for q in z], axis=0) for k in ("flux", "total", "flux_analog", "scatter_p1")}, "edges_ascending": z[0]["edges_ascending"]}


def diffusion(merges=(1, 2, 4, 8)) -> dict:
    from analyze_core_campaign import CELLS, LATTICE_N, pcm
    from analyze_reflected_cores import node_layout
    from run_review_cases import N_REFL, REFL_REPEATS
    core = need(load("refl"), N_REFL * REFL_REPEATS, "refl")
    cfgs = [next(r["cfg"] for r in core if r["args"][0] == i) for i in range(N_REFL)]
    lat, sc = need(load("rlat"), sum(c["n_types"] for c in cfgs), "rlat"), need(load("rsc"), N_REFL, "rsc")
    npz = lambda r: r["file"].with_suffix(".npz")  # noqa: E731
    worst = 0.0
    for r in core + lat + sc:                                                            # the fine rates must give the two-group coefficients exactly
        D = coefficients(np.load(npz(r)))["present"]
        two = np.array([[c["D1"], c["D2"]] for c in r["constants"]])
        q = two[:, 1] < 1e20
        worst = max(worst, float(np.abs(D[q] / two[q] - 1).max()))
    if worst > LIMITS["identity_D1"]:
        raise SystemExit(f"fine-group rates do not reproduce the two-group diffusion coefficients (relative difference {worst:.2g})")
    rows, sens = [], {m: {} for m in merges}
    for c in cfgs:
        i, n, R = c["id"], c["core_n"], c["reflector_nodes"]
        rep = [r for r in core if r["args"][0] == i]
        types, cell = sorted((r for r in lat if r["args"][0] == i), key=lambda r: r["args"][1]), next(r for r in sc if r["args"][0] == i)
        labn, lay, m, pitch = node_layout(n, R), np.array(c["layout"]), n + 2 * R, LATTICE_N * c["global"]["pin_pitch_cm"]
        k_mc, s_mc = float(np.mean([r["k_eff"] for r in rep])), float(np.sqrt(np.sum([r["k_eff_std"] ** 2 for r in rep])) / len(rep) * 1e5)

        def in_core(runs, D=None):
            g = {k: np.mean([[q[k] for q in r["constants"]] for r in runs], axis=0).reshape(m, m) for k in d2.KEYS}  # noqa: B023
            g["Sa1"] = g["Sa1"] - np.mean([r["x1_tracklength"] for r in runs], axis=0).reshape(m, m)  # noqa: B023
            return g if D is None else {**g, **D}

        def from_lattices(field):
            """field(run, region) -> value; fuel nodes from the lattices, water nodes from the supercell."""
            v = np.empty((m, m))                                                         # noqa: B023
            for y in range(m):                                                           # noqa: B023
                for x in range(m):                                                       # noqa: B023
                    v[y, x] = field(types[lay[y - R, x - R]], 0) if labn[y, x] > 0 else field(cell, -labn[y, x])  # noqa: B023
            return v
        lattice = {k: from_lattices(lambda r, q, k=k: r["constants"][q][k]) for k in d2.KEYS}
        lattice["Sa1"] = lattice["Sa1"] - from_lattices(lambda r, q: r["x1_tracklength"][q])
        k_of = lambda g: d2.solve(g, CELLS, pitch, bc="vacuum")[0]                       # noqa: B023,E731
        row = {"id": i, "core_n": n, "k_mc": k_mc, "k_mc_std_pcm": s_mc}
        for merge in merges:
            Dc = coefficients(average([npz(r) for r in rep]), merge)
            Dl = {id(r): coefficients(np.load(npz(r)), merge) for r in [*types, cell]}
            res = {}
            for meth in METHODS:
                core_D = {k: Dc[meth][:, b].reshape(m, m) for b, k in enumerate(("D1", "D2"))}
                lat_D = {k: from_lattices(lambda r, q, b=b: Dl[id(r)][meth][q, b]) for b, k in enumerate(("D1", "D2"))}  # noqa: B023
                for lab, use in (("fast_only", ("D1",)), ("both_groups", ("D1", "D2"))):
                    km, kl = k_of(in_core(rep, {k: core_D[k] for k in use})), k_of({**lattice, **{k: lat_D[k] for k in use}})
                    res[f"{meth}/{lab}"] = {"spatial": pcm(km, k_mc), "total": pcm(kl, k_mc), "fuel_environment_and_reflector": pcm(kl, km)}
                fuel = labn.ravel() > 0
                res[f"{meth}/fast_only"]["mean_D1_over_present_fuel"] = float(np.mean(Dc[meth][fuel, 0] / Dc["present"][fuel, 0]))
                res[f"{meth}/fast_only"]["mean_D1_over_present_water"] = float(np.mean(Dc[meth][~fuel, 0] / Dc["present"][~fuel, 0]))
            sens[merge][i] = {"n_groups": Dc["n_groups"], **{q: v["spatial"] for q, v in res.items()}}
            if merge == merges[0]:
                row.update(results=res, non_positive_transport_groups=Dc["non_positive"], dropped_flux_fraction=Dc["dropped"])
                one = [{meth: k_of(in_core([r], {"D1": coefficients(np.load(npz(r)))[meth][:, 0].reshape(m, m)})) - r["k_eff"] for meth in METHODS} for r in rep]
                row["spatial_noise_pcm"] = {meth: float(np.std([o[meth] for o in one], ddof=1) / np.sqrt(len(one)) * 1e5) for meth in METHODS}
        base = row["results"]["present/fast_only"]
        for v in row["results"].values():                                                # 1: the whole error is removed, > 1: overcorrected
            v["share_of_spatial_removed"], v["share_of_total_removed"] = 1 - v["spatial"] / base["spatial"], 1 - v["total"] / base["total"]
        rows.append(row)
    keys = list(rows[0]["results"])
    summary = {q: {f: {"mean": float(np.mean([r["results"][q][f] for r in rows])), "min": float(min(r["results"][q][f] for r in rows)), "max": float(max(r["results"][q][f] for r in rows))} for f in rows[0]["results"][q]} for q in keys}
    return {"summary": summary, "two_group_identity_max_relative_difference": worst,
            "mean_spatial_term_by_number_of_groups_pcm": {str(next(iter(v.values()))["n_groups"]): {q: float(np.mean([x[q] for x in v.values()])) for q in keys} for v in sens.values()}, "per_core": rows}


PARTS = {f.__name__: f for f in (absorption, convergence, cores, diffusion)}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in PARTS:
        raise SystemExit(f"usage: analyze_review_cases.py {{{'|'.join(PARTS)}}}")
    out = {**PARTS[sys.argv[1]](), "limits_fixed_before_the_runs": LIMITS}
    (MODEL_DIR / f"review_cases_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "per_config", "per_core")}, indent=1))


if __name__ == "__main__":
    main()
