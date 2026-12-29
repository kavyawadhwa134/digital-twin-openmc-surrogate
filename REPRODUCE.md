# Reproducing the LWR paper

"Quantifying Surrogate-Induced Error in Two-Step Reactor Core Calculations: A Monte Carlo-Based Validation"

There are two levels. Level 1 repeats everything after the Monte Carlo runs and takes minutes. Level 2 repeats the Monte
Carlo runs and takes roughly 200 core-hours in full (sum of the stored wall times, some from a loaded machine).

## Level 1: repeat the analysis from the stored Monte Carlo results

Git holds the code only. The Monte Carlo results, trained surrogates and stored statistics are in the separate data archive.
Unpack it into the root of this repository, so that `data/`, `models/` and `output/viii1/` sit next to this file. Then:

```bash
conda env create -f environment-analysis.yml
conda activate lwr-analysis
shasum -a 256 -c MANIFEST.sha256          # files of the data archive
REPRO_STRICT=1 python -m pytest tests --ignore-glob='*test_sfr_*'   # solver tests, and the numbers printed in the paper
                                          # (the SFR tests need the SFR archive: REPRODUCE_SFR.md)
python reproduce_lwr.py                   # retrain and rerun every analysis, then compare
```

No OpenMC, nuclear data or GPU is needed. `reproduce_lwr.py` works in a separate folder, starts without any trained model
and overwrites nothing here. It takes 10 to 20 minutes on a laptop. It retrains the surrogates, repeats the core,
reflected-core, extrapolation, noise, mesh and ENDF/B-VIII.1 analyses, and compares every number with the stored one. The
limits are 0.1 pcm, 0.1 % for quantities not in pcm, 0.001 points for percentage changes close to zero, and 2 % for the
cross-validation score of one candidate model (gradient boosting) that is never selected and differs between processor types. Wall times are
left out, and a missing result counts as a failure. The script ends with PASSED or NOT PASSED and writes `report.json`.
Figures show the same data, but their pixels can shift slightly with another matplotlib build.

The script also repeats the reanalysis made for the review of December 2026 (19 result files, see below). That part needs
files that are **not in data archive v1.0.0**: it works only with an archive that contains them.

If conda asks you to accept the terms of the Anaconda channels, which are not used here, install the same pinned packages with
`conda create -n lwr-analysis --override-channels -c conda-forge` followed by the package list of the `.yml` file.

Without the data archive the data-dependent tests skip; with `REPRO_STRICT=1` they fail instead.

If a script run on its own stops in matplotlib with `KeyError: '_items'` (macOS returned no font list to matplotlib 3.9),
use `reproduce_lwr.py`, which avoids that call, or run the script from a normal Terminal window.

Not covered by level 1, because they need transport runs or nuclear data: `pipeline_timing.json`,
`gc_consistency_check.json`, `02_assembly/benchmark_vera_pincell.py summary` and the geometry figure.

### Which script gives which result

| Result in the paper | Script | Output in `models/` |
|---|---|---|
| Monte Carlo noise of the lattice constants | `02_assembly/label_noise.py` | `label_noise.json` |
| Surrogate selection and test errors | `02_assembly/train_assembly_surrogate.py`, `report_assembly_surrogate.py` | `assembly_groupconst_evaluation.json`, `assembly_report.json` |
| CV+ intervals, nested check | `02_assembly/surrogate_uq.py`, `check_nested_cvplus.py` | `assembly_uq_evaluation.json`, `assembly_uq_nested_check.json` |
| Routes to k-infinity | `02_assembly/surrogate_variants.py`, `compare_kinf_routes.py` | `assembly_surrogate_variants.json`, `kinf_routes_paired.json` |
| Learning curves | `02_assembly/surrogate_learning_curves.py` | `assembly_learning_curves.json` |
| Extrapolation, branch table | `02_assembly/analyze_validation_sets.py` | `validation_sets_analysis.json` |
| 35-core campaign | `03_core_closure/analyze_core_campaign.py` | `core_campaign_validation.json` |
| High-statistics references, surrogate's own term | `03_core_closure/analyze_campaign_highstat.py`, `noise_model_sensitivity.py` | `core_campaign_highstat.json`, `noise_model_sensitivity.json` |
| Repetition: 12 cores, second surrogate, spread over training sets | `03_core_closure/analyze_replication.py` | `replication.json` |
| Mesh check | `03_core_closure/check_campaign_mesh.py` | `campaign_mesh_convergence.json` |
| Reflected cores | `03_core_closure/analyze_reflected_cores.py`, `check_reflected_terms.py` | `reflected_cores_validation.json`, `reflected_term_checks.json` |
| Practical use | `03_core_closure/check_design_comparisons.py --lwr-only` | `design_comparisons.json` |
| Bootstrap intervals of means, values by core size, version offset, library shifts and correlations | `03_core_closure/paper_statistics.py` | `paper_statistics.json` |
| Fast-reactor pin cell (appendix) | `04_sfr_gen_iv/train_sfr_pincell_surrogate.py`, `sfr_surrogate_uq.py` | `sfr_pincell_evaluation.json`, `sfr_pincell_uq_evaluation.json` |
| Solver and OpenMC benchmarks | `03_core_closure/benchmark_iaea2d.py`, `02_assembly/benchmark_vera_pincell.py` | `benchmark_iaea2d.json`, `benchmark_vera_pincell.json` |
| Figures | `03_core_closure/make_paper_figures.py`, `make_viii1_figure.py` | `figures/paper_fig_*.png` |
| Review: tallied (n,xn) gain | `02_assembly/tally_xn_gain.py --from-table` | `xn_gain_tallied.json` |
| Review: reanalysis, with the constant and with the tallied gain | `03_core_closure/review_reanalysis.py PART [--tallied]` | `review_*.json` |
| Review: other results with the tallied gain | `03_core_closure/tallied_gain_results.py PART` | `tallied_*.json` |

### Files the reanalysis needs in the data archive

Beyond v1.0.0:

- `data/processed/xn_gain_tallied.json`: the gain read from the saved statepoints, which are not in the archive. This is the
  one new input; without it the reanalysis cannot be repeated.
- the stored results it is compared with, in `models/`: `xn_gain_tallied.json`; `review_xn.json`;
  `review_{training,kinf,breakeven,intervals,routes}.json` and each also as `_tallied.json`;
  `tallied_{validation,reflected,pairs,own,replication,viii1,secondary}.json`.

`models/pipeline_timing.json`, already in v1.0.0, is an input of the break-even numbers and is copied to the work folder.

`label_noise.py` measures the noise from every `assembly_groupconst_500*.csv` in `data/processed/`. The campaign, reflected-core and
sensitivity scripts use the same function, so removing or adding a data set changes their noise terms.

## Level 2: repeat the Monte Carlo runs

**Use a fresh copy of the repository.** Most run scripts skip a case whose result file exists, so a rerun next to the stored
results does nothing. Others overwrite their output file: `run_assembly_sweep.py`, `run_sfr_pincell_sweep.py`, `run_core_colorset.py`,
`benchmark_vera_pincell.py run` and `benchmark_pipeline_timing.py`.

Set the library explicitly and check which executable runs. The Python API and the executable on `PATH` can be different
versions, and `run_campaign_refs_highstat.py` records only the Python version:

```bash
export OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml
which openmc && openmc --version && python -c "import openmc; print(openmc.__version__)"
```

`environment-openmc.yml` gives the OpenMC 0.15.3 release on linux-64. Both libraries come from https://openmc.org;
`nuclear_data_sha256.txt` lists the SHA-256 of the files used here (paths relative to the library folders).

| Data set | Command (from the repository root) | Neutrons x batches (inactive) | OpenMC used |
|---|---|---|---|
| 500 lattices | `python 02_assembly/run_assembly_sweep.py --n-cases 500 --particles 16000 --seed 7000 --output data/processed/assembly_groupconst_500.csv` | 16,000 x 40 (10) | 0.15.3, development build |
| Repeat-seed lattices, 30 | `python 02_assembly/run_validation_sets.py noise` | 16,000 x 40 (10) | 0.15.1 |
| High-statistics test, 40 | `python 02_assembly/run_validation_sets.py highstat` | 100,000 x 50 (10) | 0.15.1 |
| Extrapolation, 80 | `python 02_assembly/run_validation_sets.py ood` | 16,000 x 40 (10) | 0.15.1 |
| Branch table, 81 + 30 | `python 02_assembly/run_validation_sets.py table` | nodes 32,000 x 40 (10); test points 100,000 x 40 (10) | 0.15.1 |
| First 3x3 colorset | `python 03_core_closure/run_core_colorset.py` | lattices 16,000 x 60 (15); core 40,000 x 100 (25) | 0.15.1 |
| 35 colorsets and 93 reference lattices | `python 03_core_closure/run_core_campaign.py --shard i/N` | lattices 50,000 x 60 (15); 3x3 / 4x4 / 5x5 cores 40,000 / 60,000 / 100,000 x 100 (25) | 0.15.1 |
| 9 reflected cores | `python 03_core_closure/run_reflected_cores.py --shard i/N` | cores 40,000 / 60,000 / 100,000 x 130 (30); supercells 30,000 x 80 (20) | 0.15.1 |
| 93 high-statistics references | `python 03_core_closure/run_campaign_refs_highstat.py items` prints one command per lattice; needs the campaign `cfg_*.json` files | 250,000 x 105 (15) | 0.15.3 release |
| Repetition: 60 repeats, 500 lattices, 12 colorsets, 33 references | `python 03_core_closure/run_replication.py items` prints one item per line; `run ITEM`; then `combine` | as the original sets | 0.15.3 release |
| 150 fast-reactor pin cells | `python 04_sfr_gen_iv/run_sfr_pincell_sweep.py --n-cases 150` | 4,500 x 40 (12) | 0.15.1 |
| VERA Problem 1, 12 runs | `python 02_assembly/benchmark_vera_pincell.py run --case C --model M --particles P --batches 220 --inactive 20 --seed S` | M = spec: P = 80,000; builder: 50,000 | 0.15.3 release |
| Timing (idle machine only) | `python 03_core_closure/benchmark_pipeline_timing.py` | | 0.15.1, serial |

VERA seeds for cases 1A, 1B, 1C, 1D: 301-304 (spec, ENDF/B-VIII.0), 101-104 (spec, VIII.1), 201-204 (builder, VIII.1). The
library is read from `OPENMC_CROSS_SECTIONS`.

The executable of the 500-lattice set reports version 0.15.3, but its summary files have the format of a build made before
the 0.15.3 release. The version comparison in the paper (7 +- 6 pcm) used the release.

Run several cases at once with `--shard i/N` processes and `OMP_NUM_THREADS=1`; `run_assembly_sweep.py` has no `--shard`.
Run the `noise` and `ood` sets without `--shard`, or join their `.shardN.csv` files afterwards into `assembly_label_noise.csv` and
`assembly_ood.csv` (one header line): the analysis reads those exact names. The timing script needs the trained surrogate
(`train_assembly_surrogate.py`, `surrogate_uq.py`) first.

**ENDF/B-VIII.1 replication.** Use a second copy of the repository with `OPENMC_CROSS_SECTIONS` set to the VIII.1 library.
Copy the first copy's `assembly_groupconst_500.csv` to `data/inputs/assembly_states_500.csv`. Then run `rerun_assembly_states.py` (`items`, `run`, `combine`), `run_core_campaign.py`,
`run_campaign_refs_highstat.py`, and the six analysis steps `label_noise`, `train_assembly_surrogate`, `surrogate_uq`,
`analyze_core_campaign`, `analyze_campaign_highstat` and `noise_model_sensitivity`. The core and reference seeds are the same
as with VIII.0; only the 500 lattices have new seeds.

**What to expect.** The scripts fix the seeds, but a rerun with another OpenMC build or thread count agrees only statistically.
The surrogate's own 19 pcm (95 % interval 14-23) belongs to the one trained surrogate. A new 500-lattice training set gives
another surrogate: the second set of the paper gives an r.m.s. ML-added term of 20.3 pcm against the high-statistics
references (20.4 for the first), and 95 % of random training sets of 375 cases lie between 18 and 30 pcm.
