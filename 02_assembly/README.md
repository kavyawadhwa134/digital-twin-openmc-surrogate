# 2. Assembly group-constant surrogate: the industrial insertion point

In the two-step method a lattice code produces homogenised two-group constants for each assembly
state, and the core simulator interpolates them. Here a surrogate replaces that table: 8 state
inputs → 14 two-group constants + k∞ for a heterogeneous 7×7 UO₂ lattice with water holes.

<p align="center"><img src="../docs/img/assembly_groupconst_parity_top.png" width="820"></p>

**Results** (500 lattices, held-out test set):

- 11 constants at **0.04–0.12 % relMAE**; the thermal up-scatter Σs,2→1 at 1.4 %; χ₁ trivial.
- Direct k∞ regression: MAE 152 pcm vs a perfect-model MAE of 107 pcm. On a high-statistics test set
  the direct k∞ route has intrinsic error ~170 pcm, so it is **not** at the noise floor; k∞ **from the predicted constants** with the
  (n,xn)-consistent removal reaches 43 pcm, at label noise.
- CV+ (jackknife+) 90 % intervals for every constant; fully nested check selects the same model in
  130/130 folds with 90.1 % coverage.
- Out of the training box constants degrade gracefully (0.09–0.13 %); a different lattice design
  (9×9) is 3.2 % off, so the surrogate must be retrained per design.
- A 4-D, 81-node branch table is as accurate as the surrogate; the surrogate's advantage is
  dimensional (8 inputs, 375 runs vs 3⁸ = 6,561 nodes).

## Scripts

| Script | Purpose |
|---|---|
| `run_assembly_sweep.py` | OpenMC 7×7 lattice sweep → two-group constants (`--n-cases`, `--particles`, `--seed`; overwrites its output file). |
| `combine_assembly_datasets.py` | Merge sweep batches with unique case IDs. |
| `train_assembly_surrogate.py` | 6-model pool, CV selection per target; `evaluate_target` is the reference protocol reused by the SFR. |
| `label_noise.py` | Monte Carlo noise of every constant from the scatter of the lattices about a cubic response surface, checked against repeat-seed runs. |
| `surrogate_uq.py` | CV+ conformal intervals and the joint residual bank used for core propagation. |
| `check_nested_cvplus.py` | Fully nested CV+ (selection redone inside every fold). |
| `surrogate_learning_curves.py` | Error vs number of lattice calculations. |
| `run_validation_sets.py` | Repeat-seed lattices (check of the label noise), high-statistics test set, out-of-distribution families, branch table. |
| `analyze_validation_sets.py` | OOD errors and the branch-table baseline. |
| `report_assembly_surrogate.py` | Per-target report against the measured label noise. |
| `surrogate_variants.py` | k∞ routes compared (direct vs from constants). |
| `compare_kinf_routes.py` | The same routes compared case by case (paired bootstrap), in and out of the training box. |
| `rerun_assembly_states.py` | Reruns the stored 500 states with another library or OpenMC version (ENDF/B-VIII.1 replication). |
| `benchmark_vera_pincell.py` | CASL VERA Problem 1 pin cell with this project's OpenMC set-up. |
| `diagnose_gc_consistency.py` | Neutron-balance check that exposed the in-group (n,xn) term (~−190 pcm). |
| `tally_xn_gain.py` | Fast-group (n,xn) gain read from the saved tallies (no use of k∞), its dependence on the inputs and the k∞ balance with it. |
| `diagnose_assembly_overfit.py` | Train/test gap and noise-floor diagnostic. |
| `plot_assembly_geometry.py` | Geometry figure. |

Loading a stored bundle outside its training script needs the `SubsampledGPR` class injected
into `__main__` first; see the top of `03_core_closure/solve_core_pipeline.py`.
