# Reproducing the SFR paper

Fast-reactor paper: six-group constants, 40 small MOX cores, two full-size MOX cores and three cores with the VTR layout. The guide of the
LWR paper is `REPRODUCE.md`; environments and nuclear data are the same.

## Level 1: repeat the analysis from the stored Monte Carlo results

Needed: this repository, `data/processed/sfr_mg/`, `data/processed/vtr/`, `data/processed/sfr_replication/` and the stored results `models/*.json`. The data are not in git.

```bash
conda env create -f environment-analysis.yml
conda activate lwr-analysis
REPRO_STRICT=1 python -m pytest tests/test_sfr_paper_claims.py tests/test_sfr_label_noise.py tests/test_sfr_replication.py tests/test_diffusion_mg.py tests/test_diffusion_hex.py
python reproduce_sfr.py --cores 6
```

No OpenMC, nuclear data or GPU is needed. `reproduce_sfr.py` works in a separate folder and starts without any trained model. It retrains the
four surrogates, repeats every core analysis, interval, check, statistic and figure (25 steps, and four more for the repetition with new seeds), and compares every number with the stored
one: 0.1 pcm, or 0.1 % for other quantities. It ends with PASSED or NOT PASSED and writes `report.json`. The Linux run took 21 minutes on 32 cores. On an Apple M2 with `--cores 6` it takes about 47 minutes.

On another processor type a fitted model can differ slightly, so quantities that depend directly on the fits have wider limits, listed at the top of `reproduce_sfr.py`: cross-validation
scores, test errors of single constants, prediction intervals and their coverage, the change of a power by the surrogate, ratios of small numbers and bootstrap fractions. The k values
and error terms of the cores have no exception.

**Seed of the Gaussian processes.** Until 24 Dec 2026 the restarts of the Gaussian-process optimiser had no seed (`SubsampledGPR` in `02_assembly/train_assembly_surrogate.py`), so a refit could
stop at another solution. A complete rerun failed for this reason: one constant of S3 (chi5) changed, single cores moved by up to 0.15 pcm and the k-infinity of single fuel types by up to 1.2 pcm. An earlier version of this
guide wrongly blamed the arithmetic of macOS. With the seed, S1, S2, S3, S-VTR and the surrogate of the LWR paper are the same as before. What changed is one constant of the second S3
(last section) and a few of the refits behind the prediction intervals.

**Ties.** Where the best candidate model beats the published choice by less than 1 % in the cross-validation, the published choice is kept and the tie is reported. This happens for constants
of S1, S2, S-VTR and the surrogates of the repetition, not for S3.

**Runs of the seeded version (25 Dec 2026).** A run on Linux (Intel Xeon, pinned environment) and one on macOS (Apple M2) both pass: 12,418 numbers in 28 files. Apart from the cross-validation scores,
9 numbers on Linux and none on macOS need one of the wider limits. The largest differences:

| Quantity | Linux | macOS |
|---|---|---|
| k values and error terms of all cores | 0.08 pcm (S2), below 0.001 pcm (S3, S-VTR) | 0.006 pcm (S2), below 0.001 pcm (S3, S-VTR) |
| Results of the repetition with new seeds | 0.07 pcm | below 0.001 pcm |
| Half-width of the interval of one near-zero scattering constant | 0.2 % of its value | none |
| Test error of one near-zero scattering constant | 0.1 % of its value | none |

Not repeated, because they are Monte Carlo results themselves: the six-group transport runs (`sfr_mg/spatial_transport/`) and the 24-group runs
(`sfr_mg/group_number/`). Their stored output is read and only the statistics are repeated.

| Result in the paper | Script in `04_sfr_gen_iv/` | Output in `models/` |
|---|---|---|
| Noise of the constants, check of the reported uncertainty | `sfr_label_noise.py` | `sfr_label_noise.json` |
| Surrogates S1, S2, S3, S-VTR | `train_sfr_mg_surrogate.py` | `sfr_mg_surrogate_v1_paperpool`, `sfr_mg_surrogate`, `sfr_mg_surrogate_v3`, `vtr_mg_surrogate` |
| Removal cross section | `check_sfr_removal_forms.py` | `sfr_mg_removal_forms.json` |
| Error terms, sets 1 and 2 (S2, S3) | `analyze_sfr_mg_cores.py` | `sfr_mg_core_campaign`, `..._v3_posthoc`, `sfr_mg_core_campaign2_v2`, `..._v3` |
| Error terms, MOX-1 and MOX-2 | `analyze_sfr_mg_cores.py --refs-dir` | `sfr_mg_fullcore_hs.json` (first references: `sfr_mg_fullcore.json`) |
| Error terms, VTR-1 to VTR-3 | `analyze_vtr_cores.py` | `vtr_core_validation.json` |
| Origin of the S2 error | `diagnose_sfr_mg_campaign_types.py` | `sfr_mg_core_campaign_types`, `sfr_mg_core_campaign2_types_v2`, `..._v3` |
| Prediction intervals | `sfr_mg_cvplus.py`, `fullcore_cvplus.py` | `*_cvplus.json` |
| Parts of the core-model term | `check_spatial_term_transport.py summary` | `sfr_spatial_term_transport.json` |
| 6 against 24 groups | `check_group_number.py summary` | `sfr_group_number.json` |
| Bootstrap intervals, figures | `make_sfr_paper_figures.py`, `make_sfr_fullcore_figure.py` | `sfr_paper_numbers.json`, `figures/sfr_paper_fig_*.png` |
| Other quoted numbers, practical use | `sfr_paper_statistics.py` | `sfr_paper_statistics.json` |

Names: v1, v2, v3 in the files are S1, S2, S3 in the paper; m01, m02 are MOX-1, MOX-2; v01 to v03 are VTR-1 to VTR-3.

## Level 2: repeat the Monte Carlo runs

The main runs were repeated with new seeds on 24 Dec 2026 (next section). Not repeated: core set 1, MOX-2, VTR-2, VTR-3, the VTR training set, the six-group
transport runs and the 24-group runs. Use a fresh copy of the repository, because the run scripts skip a case whose result file exists.

| Data set | Command (from the repository root) | Neutrons x batches (inactive) | OpenMC used |
|---|---|---|---|
| 200 lattices | `python 04_sfr_gen_iv/run_sfr_mg_sweep.py sweep --shard i/N` | 6,000 x 40 (10) | 0.15.1 |
| 640 lattices | `python 04_sfr_gen_iv/run_sfr_mg_sweep.py sweep --tag _v3 --mc-scale 4 --seed 3031 --n-cases 640 --shard i/N` | 24,000 x 40 (10) | 0.15.3 |
| Repeat-seed lattices, 18 + 18 | the same script, mode `noise`, without and with `--tag _v3 --mc-scale 4` | as above | 0.15.1, 0.15.3 |
| 640 VTR assemblies and repeats | `python 04_sfr_gen_iv/run_vtr_assembly_sweep.py sweep --n-cases 640 --mc-scale 4 --shard i/N` | 24,000 x 40 (10) | 0.15.3 |
| Core sets 1 and 2 | `python 04_sfr_gen_iv/run_sfr_mg_campaign.py run --set 1 --task i/N`, then `--set 2` | cores 25,000 (3x3, 4x4) or 30,000 (5x5) x 120 (25) | 0.15.3 |
| MOX-1, MOX-2 | `python 04_sfr_gen_iv/run_sfr_mg_fullcore.py run` | 200,000 x 600 (200) | 0.15.3 |
| VTR-1 to VTR-3 | `python 04_sfr_gen_iv/run_vtr_cores.py run` | 200,000 x 550 (150) | 0.15.3 |
| References of the full-size cores, supercells | `python 04_sfr_gen_iv/run_fullcore_refs.py all` | ten times the histories of the first references | 0.15.3 |
| Six-group transport, 45 cores | `python 04_sfr_gen_iv/check_spatial_term_transport.py run --shard i/N` | 40,000 x 130 (30) or 250 (100) | 0.15.1 |
| 24 groups, 3 cores | `python 04_sfr_gen_iv/check_group_number.py run --core c213` (c217, v01), then `split` | cores 40,000 x 130 (30) | 0.15.1 |

The core configurations are stored in `data/processed/sfr_mg/*_configs.json` and `data/processed/vtr/core_configs.json`. The `generate` modes write
them from fixed seeds and refuse to overwrite an existing file.

**What to expect.** A rerun with another OpenMC build agrees only statistically. The noise of a new set of reference constants alone changes the
surrogate-induced error by about 17 pcm rms on the small cores, which is all of the 17 pcm found for S3.

## Repetition with new seeds

Models, statistics and tallies are those of the original scripts. The seeds are new, and so are the states of the two training sets. OpenMC 0.15.3 on Linux, 912 runs.

```bash
python 04_sfr_gen_iv/run_sfr_replication.py items                        # one item per line; run each with: run KIND ARGS
python 04_sfr_gen_iv/run_sfr_replication.py run full m01                 # and v01; use a threaded OpenMC
python 04_sfr_gen_iv/run_sfr_replication.py combine
python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --data-tag _r3 --out sfr_mg_surrogate_r3
python 04_sfr_gen_iv/train_sfr_mg_surrogate.py --data-tag _r2 --out sfr_mg_surrogate_r2
python 04_sfr_gen_iv/analyze_sfr_replication.py                          # -> models/sfr_replication.json
```

The limits were written down before the runs. 13 of 14 are met, G3 is missed.

| | Quantity | First run | Repetition | Limit | |
|---|---|---|---|---|---|
| G1 | Mean conventional error, 20 cores of set 2 (pcm) | -39.7 | -46.2 | within 31 | met |
| G2 | Core-model term positive and environment term negative | 8 of 8 reflected cores | 8 of 8 | 8 of 8 | met |
| G3 | Spread of the core k between the two runs over the reported standard deviation | | 0.67 (0.51 to 0.96) | interval includes 1 | **missed** |
| G4 | Reference k with published against ten times more histories, rms (pcm) | 18.3 expected | 19.3 | p > 0.05 | met (0.56) |
| G5 | Own error of S3 against the precise references (pcm) | at most 16 | 4.6, at most 8.0 | at most 16 | met |
| G6 | Own error of S2 against the precise references (pcm) | 29 | 37 | 20 to 42 | met |
| G7 | S3 trained again on 640 new lattices: own error (pcm); k-infinity test error (pcm) | 4.6; 36 | 4.0, at most 7.5; 32 | at most 16; 29 to 43 | met |
| G8 | S2 trained again on 200 new lattices: own error (pcm); correlation of its error with the plutonium fraction | 37; -0.89 | 37; -0.94 | 20 to 42 and above S3; negative | met |
| G9 | Scatter of k-infinity of the new 640 lattices over the reported value; noise of k-infinity from the constants (pcm) | 0.99; 37.7 | 1.00 (0.94 to 1.06); 39.2 | includes 1; 34 to 41 | met |
| G10 | Core k of MOX-1 and VTR-1, second minus first run (pcm) | | +0.6, -18.0 | 2.6 standard deviations | met (0.1, 1.5) |

"At most" is a one-sided 95 % bound. In G7 and G8 the first-run values are for the published surrogates against the same precise references.

**A correction.** The second S3 was first trained before the seed was fixed (see Level 1). Its rms error was then 7.0 pcm, its own part 4.4 pcm and its bound 7.8 pcm. The table has the values with the seed. No limit changed
its outcome.

**The missed limit.** The core k agreed better than its reported uncertainty allows. `check_core_k_uncertainty.py` followed this up with three more runs of each core and a test
fixed before they started. From these 60 runs alone the ratio is 0.98 (0.81 to 1.26), and successive batches are uncorrelated. The reported uncertainty is right and the 0.67 was chance.

**Not covered by a limit.** The mean of S3's error over the 20 cores is +4.6 pcm with the published training set and -1.4 pcm with the new one. The environment term of a single core moves by up to
96 pcm between the runs. That is more than the reference noise explains, because the constants tallied inside the core have noise of their own.
