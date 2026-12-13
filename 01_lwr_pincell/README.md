# 1. LWR pin cell: the protocol testbed

A UO₂ pin cell in borated water, swept over eight state parameters with OpenMC, is used to
build and stress-test the evaluation protocol that every later component reuses.

**Result.** 700 Latin-hypercube cases; k-eff MAE **236 ± 3 pcm** on repeated held-out test sets,
which is at the Monte Carlo label-noise floor (the model may be better; the data cannot show it).
About 2,360× faster than an OpenMC run per query, with the training-set cost amortised.

<p align="center"><img src="../docs/img/pincell_lhs700_rigorous_keff_parity.png" width="420"></p>

## Scripts (run order)

| Script | Purpose |
|---|---|
| `make_pincell_smoke.py` | OpenMC pin-cell model builder (also a quick smoke run). |
| `run_pincell_sweep.py` | Latin-hypercube sweep → `data/processed/pincell_*.csv`. |
| `train_pincell_surrogate.py` | Fits the model pool (k-eff and reaction-rate outputs). |
| `evaluate_pincell_surrogate.py` | **Source of the published numbers.** Repeated holdout, CV-only model selection, linear / quadratic / kNN baselines, label-noise deconvolution, physics monotonicity checks, honest speedup with break-even count. |
| `make_pincell_improvement_figures.py`, `make_cross_section_figures.py` | Figures. |
| `make_bundle_model.py`, `run_bundle_sweep.py` | Small pin-bundle variant used during development. |

## Why the separate evaluator

The trainer's built-in evaluation selected the best model on the same split it then reported,
which is optimistically biased. `evaluate_pincell_surrogate.py` measures that bias directly and
replaces it with selection by k-fold CV on the training pool, the test set touched exactly once.
