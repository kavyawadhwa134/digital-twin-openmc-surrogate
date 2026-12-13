# CUDA XS-lookup benchmark: self-contained handoff

Benchmarks the macroscopic cross-section lookup kernel (the XSBench bottleneck) on an NVIDIA
GPU, comparing three **bit-exact** methods that all return identical numbers:

1. **baseline**: per-nuclide binary search over each nuclide's own energy grid;
2. **unionized**: one binary search in the sorted union of all nuclide grids, then O(1)
   per-nuclide index-map gathers;
3. **hash_union (HUX)**: uniform-log-energy hash table (K = 2^bits buckets) giving a start index
   in the union grid, a bounded correction of at most W steps forward and W backward (fixed trip
   count, no data-dependent long loops), then the same gathers.

No OpenMC and no nuclear-data library are needed: the real ENDF/B-VIII.0 energy grids are baked
into the small `.npz` files.

> **Honesty note.** All speedups reported here are *lookup-kernel microbenchmarks* against a
> *per-nuclide binary-search baseline*. They are **not** OpenMC end-to-end speedups (OpenMC already
> log-maps its per-nuclide search, and the lookup is only part of a transport step).

## Contents
| file | purpose |
|---|---|
| `xs_lookup_cuda.py` | **the benchmark** (fused CUDA kernels via CuPy `RawKernel`/NVRTC; `--impl cupy_ops` = legacy version) |
| `run_all_gpu.sh` | runs the whole matrix, writes `results/*.json`, `results/run_all.log`, `results/env.txt` |
| `summarize_gpu_results.py` | CPU-only: JSON -> Markdown + LaTeX booktabs tables, flags failed gates |
| `test_cuda_kernels_cpu.py` | GPU-free test (clang host shim of the same CUDA source); not needed on the GPU box |
| `xs_lookup_gpu.py` | **legacy** array-ops version, superseded, kept for reference |
| `xslookup_{pincell,assembly,nuc30}.npz` (+ `.names.json`) | 6 / 16 / 30 nuclides; 190k / 373k / 682k grid pts. Each `.npz` must stay paired with its `.names.json` |

## Setup on the CUDA machine
```bash
python -m pip install numpy
python -m pip install cupy-cuda12x      # CUDA 12.x   (use cupy-cuda11x for CUDA 11.x)
```
Only an NVIDIA driver is required (kernels are compiled at run time by NVRTC, shipped inside the
CuPy wheel); `nvcc` is not needed. If CuPy is missing, `xs_lookup_cuda.py` exits with status 2 and
a clear message; the fused implementation never falls back to the CPU.

## Run (exact commands)
```bash
cd 05_hux_xs_lookup/cuda
bash run_all_gpu.sh                                   # full matrix; takes a while, log in results/run_all.log
python summarize_gpu_results.py results/ > summary.md  # tables (Markdown + LaTeX)
```
The script first does a 1M-query smoke test (aborts early if the NVRTC build fails), then runs
materials {pincell, assembly, nuc30} x {fp64, fp32} x patterns {random, sorted, spectrum} with the
fused kernels (20M queries each), the legacy `cupy_ops` implementation for the random pattern, and
one 50M-query fused fp64 assembly run. Overrides: `PYTHON=python3 OUT=results N=20000000 N_BIG=50000000 REPEATS=15`.

A single run, for example:
```bash
python xs_lookup_cuda.py --material assembly --pattern random --n-queries 20000000 --out results/
python xs_lookup_cuda.py --material nuc30 --fp32 --pattern spectrum --block-sizes 128,256,512
```
Key options: `--impl {fused,cupy_ops}`, `--pattern {random,sorted,spectrum}`, `--fp32`,
`--block-sizes`, `--bits 24 --W 8` (hash parameters), `--repeats 15 --warmup 3`,
`--verify-n 1000000`. If the requested query count does not fit in free GPU memory it is reduced and a
warning is printed (also stored in the JSON as `n_queries_warning`).

## What to send back
The **whole `results/` folder** (JSON files, `run_all.log`, `env.txt`, `summary.tex`) **and
`summary.md`**. Exit status: `run_all_gpu.sh` returns non-zero if any run failed a gate; JSON is
written regardless, so send everything even on failure.

## How to interpret the numbers
* **Correctness gates** (the run is only meaningful if all pass; each is printed and stored):
  * *fp64*: the three methods are bit-identical for **all** queries (compared on device) and have
    max relative error **exactly 0** against an independent host NumPy ground truth on a
    deterministic verify subset (`--fp64-tol` defaults to 0).
  * *hash*: the number of queries whose final hash-derived union index differs from the
    binary-search index must be 0; a separate (untimed) verification kernel also reports the
    largest number of forward/backward correction steps actually used (must be <= W).
  * *fp32*: the three methods must again be bit-identical to each other, and the max relative
    error must be < 5e-6 against an fp64 evaluation **of the same fp32-rounded grids, densities and
    queries**. That isolates arithmetic error. The error against the *original* fp64 grids is also
    stored (`fp32_data_rounding_rel_err_vs_fp64_grids_INFO`, about 1e-4 on CPU checks): it is dominated
    by rounding the energy grids/cross sections to fp32 and is informational, not a gate.
* **Timing**: CUDA events around the kernel launch only (no host-device transfers, no table
  building); median, min, p10 and p90 over `--repeats`, after `--warmup` launches. The three methods
  are interleaved round-robin inside each block-size sweep so clock/thermal drift hits them equally.
  lookups/s uses the median. The block-size sweep is reported per size; the headline uses the best
  block size **per method** (stored as `best_block`).
* **Ratios** to look at: `union/base` (unionized vs baseline) and `hash/union` (HUX vs unionized).
  The earlier array-ops measurement suggested a GPU "ranking flip"; this benchmark tests whether that
  survives with fused kernels (compare the `fused` and `cupy_ops` rows in the contrast table).
* **Patterns**: `random` = log-uniform 1e-3..2e7 eV; `sorted` = the same values ascending (the usual
  XSBench optimisation, strongly improves cache/warp coherence); `spectrum` = reactor-like mixture
  (25% thermal lognormal around 0.05 eV, 45% 1/E from 1 eV to 100 keV, 30% Watt-like fast).
* **Footprints**: device bytes per method are in the JSON (`memory`) and the summary. The hash start
  table (K+1 int32, 64 MiB at bits=24) is larger than most L2 caches; on GPUs with a large L2
  (>= 40 MB) the small materials' union grid and index map can be L2-resident, which favours the
  unionized/hash methods relative to a DRAM-bound large problem. Interpret `pincell` results with that
  in mind (L2 size is recorded in the JSON).

## How the fused kernels differ from the old array-ops version
| | `xs_lookup_gpu.py` / `--impl cupy_ops` | `--impl fused` (default) |
|---|---|---|
| execution | dozens of separate CuPy elementwise/gather kernels per lookup batch | **one** kernel per method, one thread per lookup |
| temporaries | several full-length arrays per nuclide (e.g. int64 index lists, e0/e1/s0/s1) | none; everything in registers |
| memory traffic | every intermediate is written to and re-read from DRAM | only the query, the table reads and one output |
| hash correction | many launches of `where` over whole arrays | fixed 2W-iteration loop in registers |
| layout | per-nuclide arrays, SoA index maps | flat per-nuclide grids + offsets; AoS map `maps[u*M + m]` (one contiguous row per union point), identical for all methods |
| arithmetic | CuPy ufuncs | same expression/order as the NumPy truth; NVRTC `--fmad=false` so fp64 results are bit-identical |
| baseline search | `searchsorted` | standard upper-bound bisection, same code as used for the union grid |

## Verification done without a GPU
`python test_cuda_kernels_cpu.py` (not needed on the GPU box; needs `clang` or `cc`, run with
`nice` on a busy machine) compiles the *same* CUDA C source string with a host shim and checks,
for all three materials and patterns random/sorted/spectrum/edge-cases: fp64 outputs bit-identical
to a pure-NumPy ground truth, hash index never wrong, fp32 inside tolerance, a negative control
(W=0 must fail the hash gate), and the complete `xs_lookup_cuda.main()` orchestration through a
numpy-backed fake CuPy. **Not verified without a GPU:** NVRTC compilation itself (the NVRTC branch is
checked only to parse with no system headers), actual launch behaviour/occupancy, CUDA-event timing,
real CuPy API details, and fp64/fp32 bit-exactness of the *device* `log10`/`log10f` (this cannot
affect correctness, only which hash bucket is hit; any resulting error is caught by the hash gate).

## Reference CPU numbers (Apple M-series, NumPy, same kernel)
| material | nuclides | unionized/baseline | hash/baseline | exact |
|---|---|---|---|---|
| pincell  | 6  | 2.40x | 3.52x | yes (0.0) |
| assembly | 16 | 3.49x | 4.57x | yes (0.0) |
| nuc30    | 30 | 4.18x | 5.03x | yes (0.0) |
