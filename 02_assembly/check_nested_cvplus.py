"""Review response: (A) serial wall time of model selection + final fit + CV+ fold models;
(B) fully nested CV+ (model selection repeated inside every CV+ fold) -> coverage on the 125 held-out cases.
Result JSON: models/assembly_uq_nested_check.json.  Run from the project root."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import __main__
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
from train_assembly_surrogate import INPUTS, SubsampledGPR, build_models, evaluate_target  # noqa
__main__.SubsampledGPR = SubsampledGPR
from surrogate_uq import UQ_TARGETS, cv_plus_fit, cv_plus_interval, load_split, selected_models
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

OUT = ROOT / "models" / "assembly_uq_nested_check.json"


def select(X, y):
    name, _, _, _ = evaluate_target(X, y, X[:1], y[:1])   # selection by 3x3 CV on X only
    return name


def nested_target(t, X_tr, y, X_te, y_te, k=10, seed=0):
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    fold_of = np.empty(len(X_tr), dtype=int); oof = np.empty(len(X_tr)); models = []; names = []
    for f, (tr, va) in enumerate(kf.split(X_tr)):
        nm = select(X_tr[tr], y[tr])
        m = build_models(random_state=0)[nm]; m.fit(X_tr[tr], y[tr])
        oof[va] = m.predict(X_tr[va]); fold_of[va] = f; models.append(m); names.append(nm)
    lo, hi = cv_plus_interval(models, fold_of, np.abs(y - oof), X_te, 0.10)
    return t, names, float(np.mean((y_te >= lo) & (y_te <= hi)))


def main():
    df_tr, df_te = load_split()
    X_tr = df_tr[INPUTS].values.astype(float); X_te = df_te[INPUTS].values.astype(float)
    sel_json = selected_models()
    res = {"timing_serial_s": {}, "selected_full_pool": {}}

    # (A) serial timing, one target after another
    t_all = time.perf_counter()
    for t in UQ_TARGETS:
        y = df_tr[t].values.astype(float)
        t0 = time.perf_counter(); nm = select(X_tr, y)
        m = build_models(random_state=0)[nm]; m.fit(X_tr, y)
        t1 = time.perf_counter(); cv_plus_fit(nm, X_tr, y, k=10, seed=0); t2 = time.perf_counter()
        res["timing_serial_s"][t] = {"selection_and_fit": t1 - t0, "cvplus_folds": t2 - t1}
        res["selected_full_pool"][t] = nm
        assert nm == sel_json[t], (t, nm, sel_json[t])
        print(f"{t:8s} {nm:11s} select+fit {t1-t0:6.1f}s  cv+ {t2-t1:6.1f}s", flush=True)
    res["timing_serial_total_s"] = time.perf_counter() - t_all
    print("total serial", res["timing_serial_total_s"], flush=True)

    # (B) nested CV+, parallel over targets (no timing claims from this part)
    out = Parallel(n_jobs=7)(delayed(nested_target)(t, X_tr, df_tr[t].values.astype(float), X_te,
                                                    df_te[t].values.astype(float)) for t in UQ_TARGETS)
    res["nested"] = {t: {"fold_selections": names, "coverage_90": cov,
                         "same_as_full_pool": sum(n == sel_json[t] for n in names)} for t, names, cov in out}
    covs = [v["coverage_90"] for v in res["nested"].values()]
    res["nested_mean_coverage_90"] = float(np.mean(covs)); res["nested_range"] = [min(covs), max(covs)]
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({t: (v["same_as_full_pool"], v["coverage_90"]) for t, v in res["nested"].items()}))
    print("nested mean coverage", res["nested_mean_coverage_90"], res["nested_range"])


if __name__ == "__main__":
    main()
