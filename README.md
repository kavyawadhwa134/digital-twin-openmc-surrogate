# Machine-Learned Surrogates in the Two-Step Reactor Core Method

**How much error does machine learning actually add to reactor core analysis, measured against
the error the classical method already has?**

This repository inserts machine-learning surrogates into the standard **two-step method** of
reactor physics (lattice transport → homogenized group constants → fast core diffusion solve)
and validates the complete pipeline end-to-end against direct continuous-energy **OpenMC Monte
Carlo**. It extends the pipeline to a **Generation IV sodium-cooled fast reactor (SFR)**, and adds
two independent accelerants: **HUX**, a bit-exact hash-indexed cross-section lookup, and a
**digital-twin** state estimator with calibrated uncertainty.

The contribution is the *rigor of the evaluation*, not a new ML algorithm: every accuracy is
reported on a held-out test set touched once, against the Monte Carlo label-noise floor and a
linear baseline (not R²), and the ML error is decomposed against the classical method's own
biases.

*Kavya Wadhwa, Pandit Deendayal Energy University. Poster for the Second Joint ICTP-IAEA
ONCORE Workshop (2026).*

<p align="center"><img src="docs/img/surrogate_methodology_schematic.png" width="820"
alt="Surrogate pipeline and leakage-free evaluation protocol"></p>

---

## Results at a glance

| Component | Data | Result (held-out, honest protocol) |
|---|---|---|
| [1. LWR pin cell](01_lwr_pincell/) | 700 OpenMC cases | k-eff MAE 236 ± 3 pcm, at the Monte Carlo label-noise floor |
| [2. Assembly group constants](02_assembly/) | 500 7×7 lattices | 11 constants at 0.04–0.12 % relMAE; k∞ from predicted constants reproduces k∞ from MC constants to ~31 pcm |
| [3. Core closure vs Monte Carlo](03_core_closure/) | 35 reflective colorsets (3×3 / 4×4 / 5×5) | ML-added k error 17.5 pcm mean-abs (rms 20.4) against references at 10× the histories; 23 pcm (rms 30, reference noise 26) against single-run references; max power error 1.27 % mean, surrogate share ≤ 0.12 % |
| [4. SFR (Gen IV)](04_sfr_gen_iv/) | 150 MOX pin cells; 6-group study on 40 small and 5 full-size cores | k∞ MAE 211 pcm vs 203 pcm label σ, 4.3× better than linear; 6 groups: surrogate adds 17 pcm rms, the same as the noise of the reference constants ([repeat it](REPRODUCE_SFR.md)) |
| [5. HUX XS lookup](05_hux_xs_lookup/) | ENDF/B-VIII.0 grids, 6–30 nuclides | bit-exact (max rel. error 0); 3.5–5.0× vs per-nuclide binary search on CPU |
| [6. Digital twin](06_digital_twin/) | simulated transients | LSTM + MC-dropout, recalibrated coverage 77 % (1σ) / 94 % (2σ) |

**Speed.** Surrogate query + vectorised two-group diffusion solve: **4.0 ms** vs **214 s** for
direct Monte Carlo of the same 3×3 core (≈53,000×, idle Apple M2, serial OpenMC). That compares
against Monte Carlo, not against a deterministic lattice code. The 500-lattice training set
(5.1 h) is repaid after ~85 core evaluations.

<p align="center"><img src="docs/img/paper_fig_campaign.png" width="680"
alt="Core campaign: diffusion vs Monte Carlo for 35 configurations, and the error budget"></p>

*35-core campaign. (a) Diffusion k minus Monte Carlo k with lattice and ML constants, as stored
and with the (n,xn)-consistent removal. (b) Mean absolute size of each error term: the neutron
balance convention dominates; the ML-added term is close to the noise of the reference constants
(23 against 21 pcm), and the spatial term to that of the core Monte Carlo (40 against 39 pcm). (c) Propagated 90 % interval covers ML-vs-reference differences in 35/35 cores.*

---

## What the results do and do not show

These caveats are part of the result, not footnotes.

- **ML does not beat the reference constants.** On the original single 3×3 benchmark the
  ML-driven solve landed *closer* to Monte Carlo (−212 pcm) than the reference-constant solve
  (−306 pcm); that is fortuitous cancellation of a +94 pcm surrogate bias against the method
  bias. The 35-core campaign replaces that point estimate with a distribution.
- **Most of the "classical error" was a balance convention.** About −190 pcm of every diffusion k
  came from dropping the in-group (n,xn) excess from nu-scatter constants. With an (n,xn)-
  consistent removal the classical error is +3 pcm mean / 46 pcm mean-abs (MC 1σ = 49 pcm).
- **Accuracies sit at the label-noise floor.** The models may be better; the training data
  cannot show it. Against references at ten times the histories, the surrogate's own k
  contribution is about 19 pcm r.m.s.; 95 % of random training sets of the same size give 18–30 pcm observed.
- **A 4-D branch table is as accurate as the surrogate.** The surrogate's case is
  dimensionality (8 inputs from 375 runs vs 3⁸ = 6,561 table nodes), not accuracy.
- **Reflected cores are a stress test the classical method fails** (+5,650 to +9,520 pcm). They
  are presented as a decomposition of that failure, not as an accuracy result; the ML-added part
  stays at 16 pcm mean-abs.
- **HUX's speedup is against a per-nuclide binary search, not OpenMC.** OpenMC already log-maps
  its per-nuclide search; HUX's real gain there is unionization, and any end-to-end transport
  speedup is Amdahl-limited (~2.7× ceiling) and unmeasured until integrated.
- **The digital twin uses simulated data only** and is decoupled from the neutronics surrogates.
  A plain MLP baseline beats the LSTM on endpoint RMSE; the LSTM is kept for its uncertainty.
- **Negative results are kept**: a value-predicting neural network for cross sections was
  rejected (5–80 % error in the resonance region; code in
  [`05_hux_xs_lookup/rejected_value_mlp/`](05_hux_xs_lookup/rejected_value_mlp/)), and the GPU
  method ranking flips relative to CPU.

---

## Repository layout

```
.
├── common/                  shared config, path bootstrap, 2-group and G-group diffusion solvers
├── 01_lwr_pincell/          LWR pin-cell sweep + surrogate (protocol testbed)
├── 02_assembly/             7x7 assembly group-constant surrogate, CV+ intervals, validation sets
├── 03_core_closure/         core solve vs direct Monte Carlo: 35-core campaign, reflected cores, timing
├── 04_sfr_gen_iv/           sodium-cooled fast reactor: pin-cell surrogate + 6-group cores
├── 05_hux_xs_lookup/        HUX hash-indexed unionized XS lookup (CPU harness, GPU, CUDA kit)
│   ├── cuda/                self-contained CUDA benchmark (no OpenMC needed, grids baked in)
│   └── rejected_value_mlp/  the rejected value-predicting network, kept as a negative result
├── 06_digital_twin/         reactor dynamics simulator + LSTM state estimator with calibrated UQ
├── tests/                   pytest: solver limits, CV+ coverage, protocol rules, regression pins
├── docs/img/                figures used in the READMEs
├── REPRODUCE.md, reproduce_lwr.py   how to repeat the LWR paper, and the one-command check
├── environment-analysis.yml, environment-openmc.yml, environment.yml
└── LICENSE                  MIT
```

Each component folder has its own README with the scripts in run order and their outputs.
Generated directories (`data/`, `models/`, `figures/`, `runs/`, `nuclear_data/`) are not tracked;
the scripts regenerate all of them except `nuclear_data/`, which is downloaded from https://openmc.org.
**To reproduce the LWR paper, see [REPRODUCE.md](REPRODUCE.md).**

---

## Getting started

```bash
conda env create -f environment-analysis.yml    # analysis of the stored results, pinned versions, no OpenMC
conda activate lwr-analysis
python -m pytest tests                          # under a minute; tests that need the data archive skip without it
```

Monte Carlo runs use `environment-openmc.yml` (OpenMC 0.15.3, linux-64) or an own OpenMC build, and need
`OPENMC_CROSS_SECTIONS` set to the library. `environment.yml` is the older, unpinned environment for the CUDA (HUX) and PyTorch
(digital twin) parts; it does not install on Apple Silicon.

The full study requires OpenMC (0.15.1 and 0.15.3 were used, see Methods) with the ENDF/B-VIII.0 HDF5 library, plus NumPy, SciPy, scikit-learn,
PyTorch and matplotlib. CuPy is optional (GPU HUX only). Run every script from the repository
root; each one adds `common/` to the path and imports `repo_paths`, which makes all component
folders importable.

### Reproducing the pipeline

```bash
# 1. pin cell
python 01_lwr_pincell/run_pincell_sweep.py
python 01_lwr_pincell/train_pincell_surrogate.py
python 01_lwr_pincell/evaluate_pincell_surrogate.py

# 2. assembly (~5 h serial for 500 lattices)
python 02_assembly/run_assembly_sweep.py --n-cases 500 --particles 16000 --seed 7000 \
    --output data/processed/assembly_groupconst_500.csv
python 02_assembly/train_assembly_surrogate.py
python 02_assembly/surrogate_uq.py

# 3. core closure
python 03_core_closure/run_core_colorset.py
python 03_core_closure/solve_core_pipeline.py
python 03_core_closure/run_core_campaign.py --shard 0/4     # run shards 0..3 in parallel processes
python 03_core_closure/analyze_core_campaign.py

# 4. SFR
python 04_sfr_gen_iv/run_sfr_pincell_sweep.py --n-cases 150
python 04_sfr_gen_iv/train_sfr_pincell_surrogate.py

# 5. HUX
python 05_hux_xs_lookup/xs_lookup_harness.py build
python 05_hux_xs_lookup/xs_lookup_harness.py bench --material assembly

# 6. digital twin
python 06_digital_twin/simulate_reactor_dynamics.py
python 06_digital_twin/train_lstm_forecaster.py
python 06_digital_twin/evaluate_digital_twin_robustness.py
```

The local OpenMC build is serial: parallelise sweeps with `--shard i/N` processes, never OpenMP
threads. Timings used for speedup claims come only from
`03_core_closure/benchmark_pipeline_timing.py` on an idle machine.

## Methods in brief

- **Data:** ENDF/B-VIII.0 with OpenMC 0.15.3 for the 500-lattice data set and the high-statistics
  reference reruns, and 0.15.1 for the other sets (the versions agree to 7 ± 6 pcm in k∞); Latin-hypercube sampling over 8 state parameters
  (enrichment, boron, fuel/moderator temperature, moderator density, pellet radius, clad, pitch),
  temperature interpolation enabled, fixed seeds.
- **Surrogates:** scikit-learn; per-target winner chosen by k-fold CV on the training pool from a
  6-model pool (quadratic ridge, Matérn and RBF Gaussian processes, kNN, gradient boosting,
  random forest). Quadratic ridge usually wins, as expected for smooth maps.
- **Uncertainty:** CV+ (jackknife+) intervals per group constant, fully nested check (same model
  selected in 130/130 folds, 90.1 % coverage); core-level intervals by joint residual sampling.
- **Core solver:** vectorised two-group finite-difference diffusion; six-group solver for the SFR.
- **HUX:** a learned index (uniform-log hash over the unionized grid plus bounded correction),
  not a trained network.
- **Digital twin:** PyTorch LSTM (2 layers, hidden 96), MC-dropout at inference, per-signal
  variance recalibration, 99th-percentile anomaly threshold.

## Development notes

AI coding assistants were used for some code scaffolding, debugging and
documentation drafting. The physics modelling, simulation setup, validation
and interpretation of results are the author's own.

## Citation

If you use this code, please cite the ONCORE workshop poster:

> K. Wadhwa, "Machine-Learned Surrogate Modelling for Digital Twin Applications and Accelerated
> Monte Carlo Neutron Transport in Generation IV Reactors," Second Joint ICTP-IAEA ONCORE
> Workshop, 2026.

## License

Released under the [MIT License](LICENSE). The ENDF/B-VIII.0 nuclear data are not
redistributed here (except the energy grids baked into `05_hux_xs_lookup/cuda/`) and remain
under their own terms.
