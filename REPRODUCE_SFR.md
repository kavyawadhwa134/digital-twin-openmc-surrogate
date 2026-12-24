# Reproducing the SFR paper

Fast-reactor paper: six-group constants, 40 small MOX cores, two full-size MOX cores and three cores with the VTR layout. The guide of the
LWR paper is `REPRODUCE.md`; environments and nuclear data are the same.

## Level 1: repeat the analysis from the stored Monte Carlo results

Needed: this repository, `data/processed/sfr_mg/`, `data/processed/vtr/` and the stored results `models/*.json`. The data are not in git.

```bash
conda env create -f environment-analysis.yml
conda activate lwr-analysis
REPRO_STRICT=1 python -m pytest tests/test_sfr_paper_claims.py tests/test_sfr_label_noise.py tests/test_diffusion_mg.py tests/test_diffusion_hex.py
python reproduce_sfr.py --cores 6
```

No OpenMC, nuclear data or GPU is needed. `reproduce_sfr.py` works in a separate folder and starts without any trained model. It retrains the
four surrogates, repeats every core analysis, interval, check, statistic and figure (25 steps), and compares every number with the stored
one: 0.1 pcm, or 0.1 % for other quantities. It ends with PASSED or NOT PASSED and writes `report.json`. The Linux run took 21 minutes on 32 cores. On an Apple M2 with `--cores 6` it takes about 47 minutes.

Some fits, mainly Gaussian processes, are not reproducible to the last digits, because their optimiser stops at slightly different points. On macOS this happens even
in two identical runs. The quantities that depend on them have wider limits, listed at the top of `reproduce_sfr.py`: cross-validation scores, test errors of single
constants, prediction intervals and their coverage, the change of a power by the surrogate, ratios of small numbers and bootstrap fractions. The k values and
error terms of the cores have no exception.

**Ties.** Where the best candidate model beats the published choice by less than 1 % in the cross-validation, the published choice is kept and the tie is reported. For one constant of
S3 (chi5) the choice is a coin toss. With the other model single small cores change by up to 1.5 pcm and the S3 rms on set 2 stays 17.4 pcm.

**Runs so far (24 Dec 2026).** With the limits as they are now, a run on Linux (Intel Xeon, pinned environment) and one on macOS (Apple M2) both pass: 10,753 numbers in
24 files. Most of the wider limits and the tie rule were set after seeing the first runs, which failed with 0.1 pcm and 0.1 % for everything. The largest differences:

| Quantity | Linux | macOS |
|---|---|---|
| k values and error terms of all cores | 0.08 pcm (S2), 0.025 (S-VTR), below 0.001 (S3) | below 0.001 pcm |
| Edges and half-widths of the prediction intervals (sampling error of an edge: 1.6 to 5 pcm) | 0.9 pcm | 1.5 pcm |
| Coverage of the S-VTR interval for k-infinity | 151 instead of 149 of 160 test lattices | none |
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

Not done as a whole. What has been checked: one lattice repeated with the same seed on another computer (+15 pcm, 0.07 combined standard deviations), and
the 16 fuel types of the full-size cores, run twice with different seeds (`twice_run_lattices` in `sfr_label_noise.json`). Use a fresh copy of the
repository, because the run scripts skip a case whose result file exists.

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
