"""Repeat the whole analysis of the LWR paper from the stored Monte Carlo results and compare it with models/*.json.

    python reproduce_lwr.py                       # both libraries, 10-20 min on a laptop
    python reproduce_lwr.py --work DIR --jobs 2   # keep the work folder; fewer parallel steps
    python reproduce_lwr.py --compare-only DIR    # repeat the comparison only

The code and the Monte Carlo inputs are copied to a work folder and every script runs there, starting without any
trained model, so nothing in this repository is overwritten. No OpenMC and no nuclear data are needed. Not repeated,
because they need transport runs: pipeline_timing.json and gc_consistency_check.json; the VERA summary
(02_assembly/benchmark_vera_pincell.py summary) needs both nuclear-data libraries. See REPRODUCE.md.

Comparison: a number in pcm or a k value passes if it agrees within --tol-pcm (a tenth of that for the mesh check, whose results are
small); a percentage change between two fits (gp_variants) within 0.001 percentage points, because it can be close to zero;
the cross-validation score of the gradient-boosting candidate (hgb, never selected) within 2 %, because it is not bit-reproducible
between processor types; any other number within --tol-rel (relative) or 1e-9 absolute. Every expected result file must exist on both sides.
Wall times and the constant target chi1 are left out. Selected models must be the same (Ss2to1 is a
near tie between two Gaussian processes, so a change there is reported but does not fail). Exit code 0 = all passed.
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
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ["common", "02_assembly", "03_core_closure", "04_sfr_gen_iv", "tests"]
A, C, F = "02_assembly/", "03_core_closure/", "04_sfr_gen_iv/"
# step: (command, steps that must finish first)
MAIN = {
    "label_noise": (A + "label_noise.py", []),
    "train": (A + "train_assembly_surrogate.py", []),
    "uq": (A + "surrogate_uq.py", ["train"]),
    "variants": (A + "surrogate_variants.py", ["uq"]),
    "nested": (A + "check_nested_cvplus.py", ["uq"]),
    "report": (A + "report_assembly_surrogate.py", ["uq"]),
    "campaign": (C + "analyze_core_campaign.py", ["uq"]),
    "highstat": (C + "analyze_campaign_highstat.py", ["campaign"]),
    "noise": (C + "noise_model_sensitivity.py", ["highstat"]),
    "replication": (C + "analyze_replication.py", ["highstat"]),
    "mesh": (C + "check_campaign_mesh.py", ["highstat"]),
    "reflected": (C + "analyze_reflected_cores.py", ["uq"]),
    "reflected_terms": (C + "check_reflected_terms.py", ["uq"]),
    "design": (C + "check_design_comparisons.py --lwr-only", ["highstat"]),
    "validation_sets": (A + "analyze_validation_sets.py", ["uq"]),
    "kinf_routes": (A + "compare_kinf_routes.py", ["uq"]),
    "learning": (A + "surrogate_learning_curves.py", ["uq"]),
    "colorset": (C + "solve_core_pipeline.py", ["train"]),
    "iaea2d": (C + "benchmark_iaea2d.py", []),
    "sfr_train": (F + "train_sfr_pincell_surrogate.py", []),
    "sfr_uq": (F + "sfr_surrogate_uq.py", ["sfr_train"]),
    "figures": (C + "make_paper_figures.py --no-geometry", ["report", "learning", "campaign", "reflected"]),
}
# reanalysis for the review comments of 27 December 2026. It starts from the tallied gains stored in data/processed/xn_gain_tallied.json;
# the statepoints they were read from are not part of the data archive (tally_xn_gain.py --from-table)
R, T = C + "review_reanalysis.py ", C + "tallied_gain_results.py "
REVIEW = {
    "gain": (A + "tally_xn_gain.py --from-table", []),
    "review_xn": (R + "xn", ["gain", "campaign", "highstat"]),
    **{f"review_{p}{s}": (R + p + o, ["gain", *dep]) for p, dep in (("training", ["highstat"]), ("kinf", ["highstat"]), ("intervals", ["campaign", "highstat"]),
                                                                   ("routes", ["replication"])) for s, o in (("", ""), ("_tallied", " --tallied"))},
    **{f"review_breakeven{s}": (R + "breakeven" + o, [f"review_training{s}"]) for s, o in (("", ""), ("_tallied", " --tallied"))},
    "tallied_validation": (T + "validation", ["gain", "validation_sets"]),
    "tallied_reflected": (T + "reflected", ["gain", "reflected", "reflected_terms"]),
    "tallied_pairs": (T + "pairs", ["gain", "design"]),
    "tallied_own": (T + "own", ["gain", "noise"]),
    "tallied_replication": (T + "replication", ["gain", "replication"]),
}
REVIEW_VIII1 = {"tallied_viii1": (T + "viii1", ["gain"]), "tallied_secondary": (T + "secondary", ["tallied_own", "tallied_viii1", "tallied_replication", "kinf_routes", "mesh"])}
VIII1 = {k: MAIN[k] for k in ("label_noise", "train", "uq", "campaign", "highstat", "noise")}
LAST = {"viii1_figure": C + "make_viii1_figure.py --viii1-root {v1}", "statistics": C + "paper_statistics.py --viii1-root {v1}"}
# matplotlib 3.9 stops with KeyError '_items' if macOS returns no font list; build its font cache without that call
FONT_CACHE = """
import subprocess
real = subprocess.check_output
def no_profiler(cmd, *a, **k):
    if cmd[0] == "system_profiler":
        raise OSError("skipped")
    return real(cmd, *a, **k)
subprocess.check_output = no_profiler
import matplotlib.font_manager
"""
SKIP_KEY = re.compile(r"(elapsed|seconds|_s$|latency_ms$|^timing|speedup|latency|^t_|_sha256$|^note$|^protocol$|openmc_s_per)", re.I)
NO_UNIT = re.compile(r"(ratio|share|frac|coverage|corr|pct|_p_|_p$|scale|^n$|^n_|^r$)", re.I)      # not in pcm, whatever the parent key says
# the files of the review reanalysis do not all name the unit in their keys: their error terms are in pcm
REVIEW_PCM = re.compile(r"/(balance|spatial|environment(_hs)?|ml_added(_hs)?|classical(_hs)?|ml_pipeline|reflector_model|fuel_environment)(_in_core)?(/|$)")
CHANGE = re.compile(r"/gp_variants/.*_pct$")      # (a/b - 1) in percent: absolute limit, 0.001 points = 1e-5 of the ratio
K_VALUE = re.compile(r"/(k_(mc|ref|ml|mesh|mfsc)(_xn)?|k_eff|kinf_mc_hs|k_extrapolated_h2|k_inf_check/\w+/(ML_pred|openmc))$")   # compared in pcm
HGB = re.compile(r"/cv_scores/hgb$")            # differs by up to 0.7 % between Apple Silicon and x86-64
# every result file the steps must produce; a missing one is a failure
EXPECTED = {
    "viii0": ["assembly_groupconst_evaluation", "assembly_uq_evaluation", "assembly_surrogate_variants", "assembly_uq_nested_check",
              "assembly_report", "label_noise", "core_campaign_validation", "core_campaign_highstat", "noise_model_sensitivity",
              "replication",
              "campaign_mesh_convergence", "reflected_cores_validation", "reflected_term_checks", "design_comparisons",
              "validation_sets_analysis", "kinf_routes_paired", "assembly_learning_curves", "core_pipeline_validation",
              "benchmark_iaea2d", "sfr_pincell_evaluation", "sfr_pincell_uq_evaluation", "paper_statistics"],
    "viii1": ["label_noise", "assembly_groupconst_evaluation", "assembly_uq_evaluation", "core_campaign_validation", "core_campaign_highstat",
              "noise_model_sensitivity"],
}


def make_root(dst: Path, src: Path) -> None:
    dst.mkdir(parents=True)
    for d in CODE:
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "mc1", "._*"))
    names = ("assembly_*.csv", "sfr_pincell_groupconst.csv", "core_colorset_reference.json", "core_campaign", "core_campaign_hs",
             "replication", "reflected_cores", "benchmarks")
    out = dst / "data" / "processed"
    out.mkdir(parents=True)
    for pat in names:
        for f in (src / "data" / "processed").glob(pat):
            if f.name.startswith("._"):
                continue
            shutil.copytree(f, out / f.name, ignore=shutil.ignore_patterns("._*", "runs")) if f.is_dir() else shutil.copy(f, out)
    for f in (src / "data" / "processed").glob("xn_gain_tallied.json"):
        shutil.copy(f, out)
    (dst / "models").mkdir()


def run_steps(jobs: list, n: int, env: dict) -> list:
    """jobs: (label, root, command, labels to wait for). Runs independent steps at the same time."""
    def one(label, root, cmd):
        t, log = time.time(), root / "logs" / f"{label.split('/')[-1]}.log"
        log.parent.mkdir(exist_ok=True)
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable] + cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        return label, rc, time.time() - t, log

    todo, done, running, res = list(jobs), set(), {}, []
    with ThreadPoolExecutor(n) as ex:
        while todo or running:
            for j in [j for j in todo if set(j[3]) <= done][: n - len(running)]:
                todo.remove(j)
                running[ex.submit(one, *j[:3])] = j[0]
            if not running:
                break
            for f in wait(running, return_when=FIRST_COMPLETED)[0]:
                running.pop(f)
                label, rc, s, log = f.result()
                res.append({"step": label, "exit": rc, "seconds": round(s, 1)})
                print(f"  {'ok    ' if rc == 0 else 'FAILED'} {label:24s} {s:6.0f} s" + ("" if rc == 0 else f"   see {log}"), flush=True)
                if rc == 0:
                    done.add(label)
    for j in todo:
        print(f"  NOT RUN {j[0]} (an earlier step failed)")
        res.append({"step": j[0], "exit": None, "seconds": 0})
    return res


def in_pcm(path: str) -> bool:
    """Decided by the innermost key that names a unit or marks a dimensionless number."""
    for k in reversed(path.split("/")):
        if NO_UNIT.search(k):
            return False
        if "pcm" in k:
            return True
    return False


def compare(ref, new, path, tol, out, review=False):
    key = path.rsplit("/", 1)[-1]
    if SKIP_KEY.search(key) or "/chi1" in path:
        return
    if isinstance(ref, dict) and isinstance(new, dict):
        for k in ref:
            if k in new:
                compare(ref[k], new[k], f"{path}/{k}", tol, out, review)
            elif not SKIP_KEY.search(k):
                out["bad"].append((f"{path}/{k}", "missing in the rerun"))
    elif isinstance(ref, list) and isinstance(new, list) and len(ref) == len(new):
        for i, (x, y) in enumerate(zip(ref, new)):
            compare(x, y, f"{path}/{i}", tol, out, review)
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)) and not isinstance(ref, bool):
        if ref != ref and new != new:
            return
        d = abs(ref - new)
        rel, pcm = d / max(abs(ref), abs(new), 1e-300), in_pcm(path) or bool(review and REVIEW_PCM.search(path) and not NO_UNIT.search(key))
        if K_VALUE.search(path):
            d, pcm = d * 1e5, True
        out["n"] += 1
        if pcm:
            out["max_pcm"] = max(out["max_pcm"], d)
        elif d > 1e-9:
            out["max_rel"] = max(out["max_rel"], rel)
        if not (d <= tol[0] if pcm else rel <= (2e-2 if HGB.search(path) else tol[1]) or d <= (1e-3 if CHANGE.search(path) else 1e-9)):
            out["bad"].append((path, ref, new))
    elif ref != new:
        out["note" if "Ss2to1" in path else "bad"].append((path, ref, new))


def compare_dir(ref_dir: Path, new_dir: Path, names: list, tol, drop_library: bool = False) -> dict:
    res = {}
    for f in (ref_dir / f"{n}.json" for n in names):
        g = new_dir / f.name
        out = res[f.name] = {"n": 0, "max_pcm": 0.0, "max_rel": 0.0, "bad": [], "note": []}
        if not f.exists() or not g.exists():
            out["bad"].append((f.name, "missing in " + (str(ref_dir) if not f.exists() else "the rerun")))
            print(f"  MISSING {out['bad'][0]}")
            continue
        a, b = json.loads(f.read_text()), json.loads(g.read_text())
        if f.name == "design_comparisons.json":
            a = {"lwr": a["lwr"]}                          # the SFR part belongs to another paper
        if drop_library:
            a.pop("library", None)
            for k in ("viii1", "all"):                  # these two need the ENDF/B-VIII.1 chain as well
                a.get("reference_noise_check", {}).pop(k, None)
        compare(a, b, "", (tol[0] / 10, tol[1]) if "mesh" in f.name else tol, out, f.name.startswith(("review_", "tallied_")))
        if not out["n"]:
            out["bad"].append((f.name, "nothing compared"))
        print(f"  {'ok  ' if not out['bad'] else 'DIFF'} {f.name:40s} {out['n']:6d} numbers, max {out['max_pcm']:.1e} pcm, "
              f"{out['max_rel']:.1e} relative" + (f", {len(out['bad'])} outside tolerance" if out["bad"] else ""))
        for x in out["bad"][:5] + out["note"][:3]:
            print("        ", *x)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, help="new folder for the rerun (default: a temporary folder, kept)")
    ap.add_argument("--jobs", type=int, default=4, help="steps run at the same time (default 4)")
    ap.add_argument("--skip-viii1", action="store_true", help="leave out the ENDF/B-VIII.1 replication")
    ap.add_argument("--compare-only", type=Path, metavar="DIR", help="compare an existing work folder")
    ap.add_argument("--tol-pcm", type=float, default=0.1)
    ap.add_argument("--tol-rel", type=float, default=1e-3)
    a = ap.parse_args()
    v1_src = ROOT / "output" / "viii1"
    with_v1 = not a.skip_viii1
    if with_v1 and not v1_src.exists():
        sys.exit("output/viii1 not found: unpack the whole data archive, or use --skip-viii1")
    if a.compare_only:
        work = a.compare_only.resolve()
        if not (work / "report.json").exists():
            sys.exit(f"{work} has no report.json: that run did not finish")
        steps = json.loads((work / "report.json").read_text())["steps"]
    else:
        if not (ROOT / "data" / "processed" / "assembly_groupconst_500.csv").exists():
            sys.exit("data/processed is empty: unpack the data archive here first (REPRODUCE.md)")
        work = (a.work or Path(tempfile.mkdtemp(prefix="lwr_repro_")) / "run").resolve()
        if work.exists():
            sys.exit(f"{work} already exists: choose a new folder")
        env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2", "MPLBACKEND": "Agg",
               "MPLCONFIGDIR": str(work / "mplcache"), "REVIEW_JOBS": "2", "REVIEW_VIII1_ROOT": str(work / "viii1")}
        make_root(work / "viii0", ROOT)
        shutil.copy(ROOT / "models" / "pipeline_timing.json", work / "viii0" / "models")   # measured on an idle machine: an input of the break-even numbers
        subprocess.run([sys.executable, "-c", FONT_CACHE], env=env, check=True)
        jobs = [(f"viii0/{k}", work / "viii0", c.split(), [f"viii0/{d}" for d in dep]) for k, (c, dep) in MAIN.items()]
        end = ["viii0/highstat", "viii0/variants", "viii0/replication"]
        if with_v1:
            make_root(work / "viii1", v1_src)
            jobs += [(f"viii1/{k}", work / "viii1", c.split(), [f"viii1/{d}" for d in dep]) for k, (c, dep) in VIII1.items()]
            end += ["viii1/highstat"]
        for k, (c, dep) in {**REVIEW, **(REVIEW_VIII1 if with_v1 else {})}.items():
            waits = [f"viii0/{d}" for d in dep] + (["viii1/highstat", "viii1/noise"] if k == "tallied_viii1" else [])
            jobs.append((f"viii0/{k}", work / "viii0", c.split(), waits))
        for k, c in LAST.items():
            if with_v1 or k == "statistics":
                jobs.append((f"viii0/{k}", work / "viii0", [x.format(v1=work / "viii1") for x in c.split()], end))
        print(f"work folder: {work}\n{len(jobs)} steps, {a.jobs} at a time")
        steps = run_steps(jobs, a.jobs, env)
    tol, report = (a.tol_pcm, a.tol_rel), {}
    print("ENDF/B-VIII.0 against models/")
    report["viii0"] = compare_dir(ROOT / "models", work / "viii0" / "models", EXPECTED["viii0"] + (["viii1_comparison_figure"] if with_v1 else [])
                                  + ["xn_gain_tallied" if k == "gain" else k for k in [*REVIEW, *(REVIEW_VIII1 if with_v1 else {})]],
                                  tol, drop_library=not with_v1)
    if not with_v1:
        print("ENDF/B-VIII.1 replication NOT checked (--skip-viii1)")
    else:
        print("ENDF/B-VIII.1 against output/viii1/models/")
        report["viii1"] = compare_dir(v1_src / "models", work / "viii1" / "models", EXPECTED["viii1"], tol)
    failed = [s["step"] for s in steps if s["exit"] != 0]
    diff = [f"{lib}/{n}" for lib, r in report.items() for n, o in r.items() if o["bad"]]
    import numpy, scipy, sklearn, pandas  # noqa: E401
    out_file = work / ("report_compare_only.json" if a.compare_only else "report.json")
    out_file.write_text(json.dumps(
        {"passed": not failed and not diff, "failed_steps": failed, "files_with_differences": diff, "tolerance_pcm_rel": tol, "steps": steps,
         "platform": platform.platform(), "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
         "scikit-learn": sklearn.__version__, "pandas": pandas.__version__, "comparison": report}, indent=1, default=str))
    n = sum(o["n"] for r in report.values() for o in r.values())
    print(f"\n{'PASSED' if not failed and not diff else 'NOT PASSED'}: {n} numbers in {sum(map(len, report.values()))} files; "
          f"failed steps: {failed or 'none'}; files with differences: {diff or 'none'}\nreport: {out_file}")
    return int(bool(failed or diff))


if __name__ == "__main__":
    sys.exit(main())
