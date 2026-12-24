"""Repeat the whole analysis of the SFR paper from the stored Monte Carlo results and compare it with models/*.json.

    python reproduce_sfr.py                          # about half an hour on a laptop with 8 cores
    python reproduce_sfr.py --work DIR --cores 4     # keep the work folder; use fewer processor cores
    python reproduce_sfr.py --compare-only DIR       # repeat the comparison only

The code and the Monte Carlo inputs are copied to a work folder and every script runs there, starting without any trained
model, so nothing in this repository is overwritten. No OpenMC and no nuclear data are needed. The six-group transport runs
(spatial_transport) and the 24-group runs (group_number) are Monte Carlo results themselves: their stored output is read and
only the statistics are repeated. See REPRODUCE_SFR.md.

Comparison: a number in pcm or a k value passes if it agrees within --tol-pcm (0.1 pcm), any other number within --tol-rel (relative) or 1e-12
absolute. Every expected file and figure must exist. Wall times are left out. Some model fits (Gaussian processes) are not
reproducible to the last digits, between two runs or two processor types, so these have their own limits:
    cross-validation scores of the candidate models        10 %
    test errors of the single constants                    0.5 %
    prediction intervals (ten refits, 200 random draws)    2 pcm, 3 %
    coverage of the intervals                              0.02 (3 of 160 test lattices)
    change of a power by the surrogate                     0.0005 percentage points
    surrogate term over noise, full-size cores             0.01
    fraction of 10,000 bootstrap resamples                 5 resamples
Ties: the optimiser of the Gaussian processes stops at slightly different points, on macOS even in two identical runs. Where the best
candidate beats the model of the stored result by less than 1 % in the cross-validation, the stored choice is kept and the tie is reported.
The published result contains one such coin toss that reaches the cores (S3, chi5): the other choice changes a core by up to 1.5 pcm.
The k values and error terms of the cores have no exception. The limits other than 10 % and 1 % for ties were set after the
first runs (REPRODUCE_SFR.md). An edge of a prediction interval from 200 draws has a sampling error of about 9 % of the half-width, above
its limit.
Exit code 0 = all passed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from reproduce_lwr import FONT_CACHE, in_pcm, run_steps

ROOT = Path(__file__).resolve().parent
CODE = ["common", "02_assembly", "03_core_closure", "04_sfr_gen_iv"]
F, D = "04_sfr_gen_iv/", "data/processed/sfr_mg/"
CORES = F + "analyze_sfr_mg_cores.py --jobs {j} "
SET1, SET2, FULL = (f"--cores-dir {D}{d} --pattern {p} " for d, p in (("cores_campaign", "c*.json"), ("cores_campaign2", "c*.json"),
                                                                    ("cores_fullcore", "m*.json")))
S3 = "--bundle sfr_mg_surrogate_v3 "
# step: (command, steps that must finish first, result file in models/). {j}: processes inside one step
STEPS = {
    "train_S3": (F + "train_sfr_mg_surrogate.py --jobs {j} --data-tag _v3 --out sfr_mg_surrogate_v3 --ties-from stored/sfr_mg_surrogate_v3.json", [], "sfr_mg_surrogate_v3"),
    "train_S2": (F + "train_sfr_mg_surrogate.py --jobs {j} --out sfr_mg_surrogate --ties-from stored/sfr_mg_surrogate.json", [], "sfr_mg_surrogate"),
    "train_VTR": (F + "train_sfr_mg_surrogate.py --jobs {j} --family vtr --out vtr_mg_surrogate --ties-from stored/vtr_mg_surrogate.json", [], "vtr_mg_surrogate"),
    "train_S1": (F + "train_sfr_mg_surrogate.py --jobs {j} --pool lwr --out sfr_mg_surrogate_v1_paperpool --ties-from stored/sfr_mg_surrogate_v1_paperpool.json", [], "sfr_mg_surrogate_v1_paperpool"),
    "label_noise": (F + "sfr_label_noise.py", [], "sfr_label_noise"),
    "removal": (F + "check_sfr_removal_forms.py", [], "sfr_mg_removal_forms"),
    "transport": (F + "check_spatial_term_transport.py summary", [], "sfr_spatial_term_transport"),
    "groups": (F + "check_group_number.py summary", [], "sfr_group_number"),
    "cvplus_S3": (F + "sfr_mg_cvplus.py --jobs {j} --data-tag _v3 " + S3, ["train_S3"], "sfr_mg_surrogate_v3_cvplus"),
    "cvplus_S2": (F + "sfr_mg_cvplus.py --jobs {j} --bundle sfr_mg_surrogate", ["train_S2"], "sfr_mg_surrogate_cvplus"),
    "cvplus_full": (F + "fullcore_cvplus.py --jobs {j}", ["train_VTR", "cvplus_S3"], "sfr_fullcore_cvplus"),
    "vtr_cores": (F + "analyze_vtr_cores.py --jobs {j}", ["train_VTR"], "vtr_core_validation"),
    "mox_full": (CORES + S3 + FULL + f"--noise-cells 2 --refs-dir {D}fullcore_refs_hs --out sfr_mg_fullcore_hs", ["train_S3"], "sfr_mg_fullcore_hs"),
    "mox_full_first": (CORES + S3 + FULL + "--noise-cells 2 --out sfr_mg_fullcore", ["train_S3"], "sfr_mg_fullcore"),
    "development": (CORES + "--out sfr_mg_core_pilot", ["train_S2"], "sfr_mg_core_pilot"),
    "set1_S2": (CORES + SET1 + "--out sfr_mg_core_campaign", ["train_S2"], "sfr_mg_core_campaign"),
    "set1_S3": (CORES + S3 + SET1 + "--out sfr_mg_core_campaign_v3_posthoc", ["train_S3"], "sfr_mg_core_campaign_v3_posthoc"),
    "set2_S2": (CORES + SET2 + "--out sfr_mg_core_campaign2_v2", ["train_S2"], "sfr_mg_core_campaign2_v2"),
    "set2_S3": (CORES + S3 + SET2 + "--out sfr_mg_core_campaign2_v3", ["train_S3"], "sfr_mg_core_campaign2_v3"),
    "types1_S2": (F + f"diagnose_sfr_mg_campaign_types.py --cores-dir {D}cores_campaign --out sfr_mg_core_campaign_types", ["train_S2"],
                  "sfr_mg_core_campaign_types"),
    "types2_S2": (F + f"diagnose_sfr_mg_campaign_types.py --cores-dir {D}cores_campaign2 --out sfr_mg_core_campaign2_types_v2", ["train_S2"],
                  "sfr_mg_core_campaign2_types_v2"),
    "types2_S3": (F + f"diagnose_sfr_mg_campaign_types.py {S3}--cores-dir {D}cores_campaign2 --out sfr_mg_core_campaign2_types_v3",
                  ["train_S3"], "sfr_mg_core_campaign2_types_v3"),
}
SMALL = ["set1_S2", "set1_S3", "set2_S2", "set2_S3"]
STEPS["figures"] = (F + "make_sfr_paper_figures.py", SMALL + ["types2_S2", "types2_S3", "cvplus_S2", "cvplus_S3"], "sfr_paper_numbers")
STEPS["figure_full"] = (F + "make_sfr_fullcore_figure.py", ["mox_full", "vtr_cores"], None)
STEPS["statistics"] = (F + "sfr_paper_statistics.py", SMALL + ["train_S1", "mox_full", "vtr_cores", "groups"], "sfr_paper_statistics")
if (ROOT / "data" / "processed" / "sfr_replication" / "cores").exists():          # repetition of the Monte Carlo runs with new seeds
    STEPS["train_S3b"] = (F + "train_sfr_mg_surrogate.py --jobs {j} --data-tag _r3 --out sfr_mg_surrogate_r3 --ties-from stored/sfr_mg_surrogate_r3.json", [], "sfr_mg_surrogate_r3")
    STEPS["train_S2b"] = (F + "train_sfr_mg_surrogate.py --jobs {j} --data-tag _r2 --out sfr_mg_surrogate_r2 --ties-from stored/sfr_mg_surrogate_r2.json", [], "sfr_mg_surrogate_r2")
    STEPS["replication"] = (F + "analyze_sfr_replication.py --jobs {j}", ["train_S2", "train_S3", "train_S2b", "train_S3b"], "sfr_replication")
    if (ROOT / "data" / "processed" / "sfr_replication" / "core_repeats").exists():
        STEPS["core_k"] = (F + "check_core_k_uncertainty.py summary", [], "sfr_core_k_uncertainty")
FIGURES = ["removal", "layouts", "decomposition", "ml_added", "types", "cvplus", "fullcores"]
# selected_models only counts the choices that are compared one by one in the surrogate files
SKIP = re.compile(r"(seconds|_wall_s|^wall_s|^notes?$|^cores_dir$|^refs_dir$|^selected_models$|^tie_with$)")
K_VALUE = re.compile(r"/(k_(mc|mesh|ref|ml|transport|diffusion|inf_mc)|(mesh_convergence_k|lattice_k_inf)/\d+|k_inf_range/\d)$")   # compared in pcm
LIMITS = [  # (path, limit in pcm or None, relative limit, absolute limit)
    # repetition with new seeds: only what depends on the retrained S2b and S3b (or on S2, S3 against the precise references); met or missed must agree
    (re.compile(r"^/repeat_model/(k_inf_test|rel_mae_by_family_pct)/|^/repeat/(surrogates|common_part|limits/G[5-8])"), 2.0, 3e-2, 5e-2),
    (re.compile(r"^/repeat_model/targets/\w+/(mae|rel_mae_pct)$"), None, 3e-2, 0.0),
    (re.compile(r"/cv_scores/"), None, 0.1, 0.0),
    (re.compile(r"/targets/\w+/(mae|rel_mae_pct)$"), None, 5e-3, 0.0),
    (re.compile(r"cvplus.*coverage"), None, 0.0, 0.02),
    (re.compile(r"cvplus"), 2.0, 3e-2, 0.0),
    (re.compile(r"/power_ml_vs_ref_max_pct|_power_ml_vs_ref_max_pct$"), None, 0.0, 5e-4),
    (re.compile(r"_(le0|lt1)_frac$"), None, 0.0, 5e-4),
    (re.compile(r"/full_cores/\w+/ratio$"), None, 0.0, 1e-2),
]
PREFIX = {"sfr_replication": "/repeat", "sfr_mg_surrogate_r2": "/repeat_model", "sfr_mg_surrogate_r3": "/repeat_model"}


def compare(ref, new, path, tol, out, scores=None):
    key = path.rsplit("/", 1)[-1]
    if SKIP.search(key):
        return
    if isinstance(ref, dict) and isinstance(new, dict):
        if "tie_with" in new:
            out["note"].append((path, new["selected_model"], "kept,", new["tie_with"], "scored within 1 %"))
        for k in sorted(set(ref) | set(new)):
            if SKIP.search(k):
                continue
            if k not in ref or k not in new:
                out["bad"].append((f"{path}/{k}", "missing in " + ("the stored file" if k not in ref else "the rerun")))
            else:
                compare(ref[k], new[k], f"{path}/{k}", tol, out, ref.get("cv_scores"))
    elif isinstance(ref, list) and isinstance(new, list) and len(ref) == len(new):
        for i, (x, y) in enumerate(zip(ref, new)):
            compare(x, y, f"{path}/{i}", tol, out)
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)) and not isinstance(ref, bool) and not isinstance(new, bool):
        if ref != ref and new != new:
            return
        d = abs(ref - new)
        rel, pcm = d / max(abs(ref), abs(new), 1e-300), in_pcm(path)
        t_pcm, t_rel, t_abs = next((x[1:] for x in LIMITS if x[0].search(path)), (tol[0], tol[1], 0.0))
        t_pcm, t_rel = tol[0] if t_pcm is None else t_pcm, max(t_rel, tol[1])
        if K_VALUE.search(path):
            d, pcm, t_pcm = d * 1e5, True, tol[0]
        out["n"] += 1
        which = "max_score_rel" if "/cv_scores/" in path else "max_pcm" if pcm else "max_rel"
        if pcm or d > 1e-12:
            out[which] = max(out[which], d if pcm else rel)
        ok = d <= t_pcm if pcm else (rel <= t_rel or d <= max(t_abs, 1e-12))
        if not ok:
            out["bad"].append((path, ref, new))
    elif ref != new:
        tie = key == "selected_model" and scores and ref in scores and new in scores and abs(scores[new] / scores[ref] - 1) < 0.01
        out["note" if tie else "bad"].append((path, ref, new))


def compare_all(ref_dir: Path, new_dir: Path, tol) -> dict:
    res = {}
    for name in [r for _, _, r in STEPS.values() if r]:
        f, g = ref_dir / f"{name}.json", new_dir / f"{name}.json"
        out = res[name] = {"n": 0, "max_pcm": 0.0, "max_rel": 0.0, "max_score_rel": 0.0, "bad": [], "note": []}
        if f.exists() and g.exists():
            compare(json.loads(f.read_text()), json.loads(g.read_text()), "/cvplus" if name.endswith("cvplus") else PREFIX.get(name, ""), tol, out)
            if not out["n"]:
                out["bad"].append((name, "nothing compared"))
        else:
            out["bad"].append((name, "missing in " + ("models/" if not f.exists() else "the rerun")))
        print(f"  {'ok  ' if not out['bad'] else 'DIFF'} {name:34s} {out['n']:6d} numbers, max {out['max_pcm']:.1e} pcm, {out['max_rel']:.1e} relative"
              + (f", scores {out['max_score_rel']:.1e}" if out["max_score_rel"] else "") + (f", {len(out['bad'])} outside tolerance" if out["bad"] else ""))
        for x in out["bad"][:5]:
            print("        ", *x)
        for x in out["note"]:
            print("         tie:", *x)
    return res


def make_root(dst: Path) -> None:
    dst.mkdir(parents=True)
    for d in CODE:
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "mc1", "._*"))
    for d in ("sfr_mg", "vtr", *(["sfr_replication"] if "replication" in STEPS else [])):
        shutil.copytree(ROOT / "data" / "processed" / d, dst / "data" / "processed" / d, ignore=shutil.ignore_patterns("._*", "runs"))
    (dst / "models").mkdir()
    (dst / "stored").mkdir()                        # only read to settle ties between candidate models
    for n in [r for k, (_, _, r) in STEPS.items() if k.startswith("train")]:
        shutil.copy(ROOT / "models" / f"{n}.json", dst / "stored")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, help="new folder for the rerun (default: a temporary folder, kept)")
    ap.add_argument("--cores", type=int, default=6, help="processor cores to use (default 6)")
    ap.add_argument("--compare-only", type=Path, metavar="DIR", help="compare an existing work folder")
    ap.add_argument("--tol-pcm", type=float, default=0.1)
    ap.add_argument("--tol-rel", type=float, default=1e-3)
    a = ap.parse_args()
    if a.compare_only:
        work = a.compare_only.resolve()
        if not (work / "report.json").exists():
            sys.exit(f"{work} has no report.json: that run did not finish")
        steps = json.loads((work / "report.json").read_text())["steps"]
    else:
        if not list((ROOT / "data" / "processed" / "sfr_mg").glob("sweep_v3.shard*.csv")):
            sys.exit("data/processed/sfr_mg is empty: unpack the data archive here first (REPRODUCE_SFR.md)")
        work = (a.work or Path(tempfile.mkdtemp(prefix="sfr_repro_")) / "run").resolve()
        if work.exists():
            sys.exit(f"{work} already exists: choose a new folder")
        env = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")},
               "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(work / "mplcache"), "PYTHONWARNINGS": "ignore"}
        make_root(work)
        subprocess.run([sys.executable, "-c", FONT_CACHE], env=env, check=True)
        inner = max(2, a.cores // 4) if a.cores > 1 else 1
        jobs = [(k, work, c.format(j=inner).split(), dep) for k, (c, dep, _) in STEPS.items()]
        print(f"work folder: {work}\n{len(jobs)} steps, {max(a.cores // inner, 1)} at a time")
        steps = run_steps(jobs, max(a.cores // inner, 1), env)
    print("rerun against models/")
    report = compare_all(ROOT / "models", work / "models", (a.tol_pcm, a.tol_rel))
    no_fig = [f for f in FIGURES if not (work / "figures" / f"sfr_paper_fig_{f}.png").exists()]
    failed = [s["step"] for s in steps if s["exit"] != 0]
    diff = [n for n, o in report.items() if o["bad"]]
    passed = not (failed or diff or no_fig)
    import numpy, pandas, scipy, sklearn  # noqa: E401
    out_file = work / ("report_compare_only.json" if a.compare_only else "report.json")
    out_file.write_text(json.dumps(
        {"passed": passed, "failed_steps": failed, "files_with_differences": diff, "missing_figures": no_fig, "tolerance_pcm_rel": (a.tol_pcm, a.tol_rel),
         "steps": steps, "platform": platform.platform(), "python": platform.python_version(), "numpy": numpy.__version__,
         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pandas": pandas.__version__, "comparison": report}, indent=1, default=str))
    print(f"\n{'PASSED' if passed else 'NOT PASSED'}: {sum(o['n'] for o in report.values())} numbers in {len(report)} files; failed steps: "
          f"{failed or 'none'}; files with differences: {diff or 'none'}; missing figures: {no_fig or 'none'}\nreport: {out_file}")
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
