# 4. Generation IV extension: sodium-cooled fast reactor (SFR)

The same surrogate protocol applied to a MOX pin cell in sodium. A fast spectrum has essentially
no thermal flux, so the two-group boundary moves from 0.625 eV to **0.1 MeV**.

<p align="center"><img src="../docs/img/sfr_pincell_kinf_parity.png" width="380"></p>

## Pin-cell surrogate (two-group)

150 OpenMC cases. k∞ MAE **211 pcm** against a label σ of 203 pcm (perfect-model MAE
√(2/π)·σ ≈ 166 pcm), **4.3× better than a linear baseline**, on the identical leakage-free
protocol as the LWR assembly. CV+ intervals in `sfr_surrogate_uq.py`.

## Six-group core pilot (separate study)

Two-group diffusion is wrong for a fast core, so a six-group pilot was built: 200 Latin-hypercube
pin-cell lattices, a G-group diffusion solver (`common/diffusion_mg.py`, unit-tested), and four
cores (3×3 and 4×4 colorsets, two 5×5 steel-and-sodium-reflected cores; square 15×15-pin
assemblies without a duct, a simplification of hexagonal SFR cores).

| | 3×3 | 4×4 | 5×5 (a) | 5×5 (b) |
|---|---|---|---|---|
| Classical error (reference constants vs MC) | −113 | −72 | +117 | +77 pcm |
| ML-added | −15 | −8 | −40 | −19 pcm |

Reference-constant noise is 12–21 pcm; power error ≤ 2.0 %, of which the ML adds ≤ 0.05 %.
Removal must be built from Σa + event-count out-scatter − in-group (n,xn) excess, from an
**uncorrected** scatter matrix; OpenMC's default P0-corrected matrix biases k∞ badly. Four cores
are a pilot, not a distribution, and the v2 surrogate's feature set was chosen after a look at
the v1 test set (its test numbers are post hoc; the cores were a clean test).

## Scripts

| Script | Purpose |
|---|---|
| `run_sfr_pincell_sweep.py` | Two-group SFR pin-cell sweep (~90 s/case). |
| `train_sfr_pincell_surrogate.py` | Surrogate with the assembly protocol (`evaluate_target`). |
| `sfr_surrogate_uq.py` | CV+ intervals and learning curve. |
| `run_sfr_mg_sweep.py` | Six-group lattice constants (`sweep` / `noise` modes, `--shard i/N`). |
| `train_sfr_mg_surrogate.py` | Six-group surrogate. |
| `run_sfr_mg_cores.py` | Direct MC references for the four pilot cores. |
| `analyze_sfr_mg_cores.py` | Error decomposition → `models/sfr_mg_core_pilot.json`. |
