# 4. Generation IV extension: sodium-cooled fast reactor (SFR)

The same surrogate protocol applied to a MOX pin cell in sodium. A fast spectrum has essentially
no thermal flux, so the two-group boundary moves from 0.625 eV to **0.1 MeV**.

<p align="center"><img src="../docs/img/sfr_pincell_kinf_parity.png" width="380"></p>

## Pin-cell surrogate (two-group)

150 OpenMC cases. k∞ MAE **211 pcm** against a label σ of 203 pcm (perfect-model MAE
√(2/π)·σ ≈ 166 pcm), **4.3× better than a linear baseline**, on the identical leakage-free
protocol as the LWR assembly. CV+ intervals in `sfr_surrogate_uq.py`.

## Six-group cores (SFR paper)

Two-group diffusion is wrong for a fast core, so the core study uses six groups. How to repeat it: [REPRODUCE_SFR.md](../REPRODUCE_SFR.md),
`python reproduce_sfr.py`.

| Cores | Conventional error (pcm) | Surrogate-induced error (pcm) | Noise of the reference constants (pcm) |
|---|---|---|---|
| Set 2, 12 reflective + 8 reflected, S2 (150 lattices) | rms 107 | rms 33.9 | rms 17.5 |
| Set 2, S3 (480 lattices, four times the histories) | rms 107 | rms 17.4 | rms 17.5 |
| MOX-1, MOX-2 | +111, +52 | +2.4, +9.7 | 4.9, 4.4 |
| VTR-1, VTR-2, VTR-3 | +413, +409, +178 | +1.3, -4.3, +5.9 | 5.9, 3.1, 3.1 |

The conventional error of the reflected cores is the remainder of two large opposite terms, so its size is not a measure of accuracy. The error
of S3 cannot be told apart from the noise. All cores are two-dimensional with fresh fuel.

**Repeated with new seeds.** Against references with ten times the histories, the error of S3 is 7.2 pcm rms, its own part at most 8 pcm, and a second S3 trained on 640 new lattices gives
6.8 pcm rms. S2 has 38 pcm, and so does a second S2. 13 of 14 limits fixed beforehand are met; the miss and its follow-up are in [REPRODUCE_SFR.md](../REPRODUCE_SFR.md).

Removal must be built from Σa + event-count out-scatter − in-group (n,xn) excess, from an **uncorrected** scatter matrix; OpenMC's default
P0-corrected matrix biases k∞ badly.

**Noise of the constants.** `sfr_label_noise.py` measures it from the scatter of the 640 training lattices about a cubic surface in the
logarithms of the inputs. A cubic in the plain inputs does not fit the fission constants and doubles their apparent noise.

## Scripts

| Script | Purpose |
|---|---|
| `run_sfr_pincell_sweep.py`, `train_sfr_pincell_surrogate.py`, `sfr_surrogate_uq.py` | Two-group pin cell: sweep, surrogate, CV+ intervals. |
| `run_sfr_mg_sweep.py`, `run_vtr_assembly_sweep.py` | Six-group lattice constants, MOX pin cell and VTR assembly (Monte Carlo). |
| `run_sfr_mg_cores.py`, `run_sfr_mg_campaign.py` | Development cores; core sets 1 and 2 (Monte Carlo). |
| `run_sfr_mg_fullcore.py`, `run_vtr_cores.py`, `run_fullcore_refs.py` | Full-size cores and their references (Monte Carlo). |
| `sfr_label_noise.py` | Noise of the lattice constants and its effect on k. |
| `train_sfr_mg_surrogate.py` | Surrogates S1, S2, S3 and S-VTR. |
| `analyze_sfr_mg_cores.py`, `analyze_vtr_cores.py` | Error terms of every core. |
| `diagnose_sfr_mg_campaign_types.py` | Error per fuel type. |
| `sfr_mg_cvplus.py`, `fullcore_cvplus.py` | CV+ intervals of constants, k and powers. |
| `check_sfr_removal_forms.py`, `check_spatial_term_transport.py`, `check_group_number.py` | Removal definition, transport split, 24 groups. |
| `run_sfr_replication.py`, `analyze_sfr_replication.py` | Main runs repeated with new seeds and new training sets, scored against limits fixed before the runs. |
| `check_core_k_uncertainty.py` | Follow-up of the one missed limit: is the reported uncertainty of the core k right? |
| `make_sfr_paper_figures.py`, `make_sfr_fullcore_figure.py`, `sfr_paper_statistics.py` | Figures and quoted numbers. |
