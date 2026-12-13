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
| Spatial diffusion approximation | 40 pcm |
| Lattice environment (constants from infinite lattice, used in a core) | 33 pcm |
| **Added by the ML surrogate** | **23 pcm** (max 78, mean −2) |
| Monte Carlo 1σ on core k | 49 pcm |

The ML-added rms (30 pcm) equals the propagated noise of the reference constants (29 pcm), so the
surrogate's own contribution is unresolved below ~25–30 pcm. Max assembly power error is 1.27 %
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

## Scripts

| Script | Purpose |
|---|---|
| `run_core_colorset.py` | Direct MC reference for the 3×3 checkerboard (~210 s). |
| `solve_core_pipeline.py` | Surrogate → diffusion → power map and the single-case decomposition. |
| `run_core_campaign.py` | 35-configuration campaign: core MC, reference lattice constants, in-core mesh constants (`--shard i/N`, resumable). |
| `analyze_core_campaign.py` | Exact split of k_ML − k_MC, both balance conventions, UQ propagation. |
| `run_reflected_cores.py`, `analyze_reflected_cores.py` | Reflected-core stress test and its decomposition. |
| `benchmark_pipeline_timing.py` | Idle-machine timings and break-even accounting. **Run only on an idle machine.** |
| `make_paper_figures.py` | Publication figures from stored JSON results only. |

The diffusion solvers live in `common/diffusion2g.py` (verified against the original solver to
3e-9 pcm) and `common/diffusion_mg.py`.
