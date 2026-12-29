# 3. Core closure against direct Monte Carlo: the headline

The surrogate's constants drive a two-group finite-difference diffusion solve of a small core,
and the result is compared with a direct continuous-energy OpenMC simulation of the same core.
Because the classical route (reference lattice constants + diffusion) is solved alongside, the
error can be split exactly into what the method already gets wrong and what the ML adds.

<p align="center"><img src="../docs/img/paper_fig_geometry.png" width="700"></p>

## Results

**35 reflective colorsets** (24 × 3×3, 8 × 4×4, 3 × 5×5; five loading patterns):

| Error term (k_diffusion − k_MC) | mean-abs |
|---|---|
| Neutron-balance convention (in-group (n,xn) dropped from nu-scatter) | 192 pcm |
| Spatial diffusion approximation (the MC uncertainty of core k alone gives 39 pcm) | 40 pcm |
| Lattice environment (constants from infinite lattice, used in a core) | 33 pcm |
| **Added by the ML surrogate** | **23 pcm** (max 78, mean −2) |
| Monte Carlo 1σ on core k | 49 pcm |

The ML-added rms (30 pcm) is hardly larger than the propagated noise of these reference constants (26 pcm), so this
comparison cannot resolve the surrogate's own contribution. Rerunning all 93 reference lattices at ten
times the histories does: against them the ML-added term is 17.5 pcm mean-abs (rms 20.4, max 42), the
environment term 22 pcm, and the surrogate's own contribution about 19 pcm rms (95 % CI 14–23) after
the remaining reference noise is removed. A second surrogate (375 of 500 new lattices)
gives 20.3 pcm rms observed, and random training sets of 375 give 24 pcm on average (95 % of them 18–30). Max assembly power error is 1.27 %
mean (worst 3.7 %), of which the surrogate's share is ≤ 0.12 %. The propagated 90 % k interval
(half-width 103 pcm) covers 35/35 cores (conservative; empirical, not a conformal guarantee).

**Original single benchmark** (3×3 checkerboard): direct MC k = 1.30930 ± 52 pcm; reference
constants −306 pcm, ML constants −212 pcm, ML-added +94 pcm. The ML landing closer is
fortuitous cancellation, and ~190 pcm of the −306 is the balance convention above.

**Reflected cores (stress test, 9 cores with a water reflector and vacuum boundary).** The
classical method fails here (+5,650 to +9,520 pcm), mostly because flux-weighted fast-group D
under-predicts leakage. This is reported as a decomposition of a failure, not as accuracy; the
ML-added part stays at 16 pcm mean-abs and ≤ 0.13 % in power.

<p align="center"><img src="../docs/img/paper_fig_reflected.png" width="600"></p>

**Timing** (idle Apple M2, serial OpenMC): ML pipeline 4.0 ms (1.2 ms prediction + 2.8 ms
diffusion) vs 214 s direct core MC (~53,000×). That is against Monte Carlo, not against a
deterministic lattice code. The 500-case training set (5.1 h) is repaid after ~85 core
evaluations. The poster's earlier 7,760× (27 ms) used the older, non-vectorised solver.

## Verification

- **Diffusion solver, IAEA 2-D PWR benchmark:** matches the published VENTURE eigenvalues within 0.6 pcm on all five
  uniform meshes; extrapolated k = 1.029588 against 1.02959.
- **OpenMC set-up, CASL VERA Problem 1:** with ENDF/B-VIII.0, −16 ± 15 pcm on average against published KENO results
  for the three cases on the library's temperature grid (`02_assembly/benchmark_vera_pincell.py`).
- **Mesh:** the 10×10 cells per assembly used here underestimate k by 2.3 pcm on average (6.9 at most) over the 35 cores.

## Scripts

| Script | Purpose |
|---|---|
| `run_core_colorset.py` | Direct MC reference for the 3×3 checkerboard (~210 s). |
| `solve_core_pipeline.py` | Surrogate → diffusion → power map and the single-case decomposition. |
| `run_core_campaign.py` | 35-configuration campaign: core MC, reference lattice constants, in-core mesh constants (`--shard i/N`, resumable). |
| `analyze_core_campaign.py` | Exact split of k_ML − k_MC, both balance conventions, UQ propagation. |
| `run_campaign_refs_highstat.py`, `analyze_campaign_highstat.py` | Reference lattices rerun at 10× the histories, and the decomposition against them. |
| `noise_model_sensitivity.py` | How far the ~19 pcm surrogate term depends on the noise model. |
| `run_replication.py`, `analyze_replication.py` | Repetition with new seeds: 12 colorsets, a second 500-lattice training set, 60 repeat-seed lattices; spread of the ML-added term over training sets. |
| `review_reanalysis.py PART [--tallied]` | Reanalysis of stored data for the review comments of 27 Dec 2026 (`training`, `xn`, `kinf`, `breakeven`, `intervals`, `routes`); run `02_assembly/tally_xn_gain.py` before `xn` and `training` before `breakeven`. |
| `tallied_gain_results.py PART` | The other results that contain the (n,xn) gain, with the tallied values (`validation`, `reflected`, `pairs`, `own`, `viii1`, `replication`, and `secondary` after these); each part first reproduces the published numbers with the constant. |
| `run_review_cases.py`, `analyze_review_cases.py PART` | New runs for the review comments (longer colorsets, 172-group tallies of the reflected cores, reduced absorption) and their analysis. `items`, `plan` and `check` run nothing; `smoke` and `run` start OpenMC. **Not run yet.** The three definitions of the diffusion coefficient are in `common/diffusion_coefficients.py`. |
| `run_reflected_cores.py`, `analyze_reflected_cores.py` | Reflected-core stress test and its decomposition. |
| `benchmark_iaea2d.py` | IAEA 2-D PWR benchmark (ANL-7416 Suppl. 2, 11-A2) of the diffusion solver. |
| `check_campaign_mesh.py` | Mesh refinement (2 to 40 cells per assembly) of every term over the 35 cores. |
| `check_reflected_terms.py` | Reflected cores: mesh refinement, and the fast-D multiplier that removes the spatial term. |
| `check_design_comparisons.py` | Errors of k differences between pairs of cores and the fuel worth in pcm per wt%, LWR and SFR (Practical use sections). |
| `paper_statistics.py` | Intervals of the campaign means, values by core size, OpenMC version offset, library shifts and correlations. |
| `make_viii1_figure.py` | ENDF/B-VIII.1 against VIII.0, core by core (Appendix C figure). |
| `benchmark_pipeline_timing.py` | Idle-machine timings and break-even accounting. **Run only on an idle machine.** |
| `make_paper_figures.py` | Publication figures from stored JSON results (the geometry figure also needs OpenMC and the library; `--no-geometry` skips it). |

The diffusion solvers live in `common/diffusion2g.py` (verified against the original solver to
3e-9 pcm) and `common/diffusion_mg.py`.
