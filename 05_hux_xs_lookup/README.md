# 5. HUX: hash-indexed unionized cross-section lookup

Monte Carlo transport spends much of its time finding where a neutron's energy falls on each
nuclide's cross-section grid (the XSBench kernel). HUX combines a unionized energy grid with a
uniform-log hash table that gives a start index plus a bounded correction, so a lookup costs a
fixed, small number of steps. It is a **learned index, not a trained network**, and it is
**bit-exact** (maximum relative error 0 against the reference lookup).

<p align="center"><img src="../docs/img/xs_lookup_speedup.png" width="820"></p>

## Results

- CPU, real ENDF/B-VIII.0 grids, serial timing: **3.5× (6 nuclides) to 5.0× (30 nuclides)** vs a
  per-nuclide binary search. Most of the gain is unionization (a known technique); the hash index
  adds 1.3–1.5× on top, for a fixed 67 MB.
- GPU: the method ranking flips relative to CPU (reported, not hidden).

**What this is not.** The baseline is a per-nuclide binary search, not OpenMC. OpenMC already
log-maps its per-nuclide search, so HUX's real gain there would be unionization, and any
end-to-end transport speedup is Amdahl-limited (~2.7× ceiling) and unmeasured until HUX is
integrated into a transport code.

## Contents

| Path | Purpose |
|---|---|
| `xs_lookup_harness.py` | `build` pre-extracts materials from the nuclear-data library; `bench` runs the fair CPU benchmark with a bit-exactness gate. Timings must be single-threaded. |
| `xs_lookup_gpu.py` | Same three methods on GPU via CuPy (fp64 and fp32). |
| `cuda/` | Self-contained CUDA benchmark kit: real grids baked into small `.npz` files, no OpenMC needed. See [`cuda/README.md`](cuda/README.md). |
| `rejected_value_mlp/` | A neural network that predicts cross-section *values*. **Rejected**: 5–80 % error in the resonance region. Kept as a documented negative result; it is why HUX accelerates the lookup instead of approximating the data. |
