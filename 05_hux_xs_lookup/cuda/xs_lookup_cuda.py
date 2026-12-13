#!/usr/bin/env python3
"""Fused-kernel CUDA benchmark of the macroscopic cross-section lookup (HUX study).

Compares three EXACT lookup methods, each implemented as ONE fused CUDA kernel with one
thread per lookup (XSBench style), reading IDENTICAL data layouts:

  baseline    per-nuclide binary search over each nuclide's own energy grid
  unionized   one binary search in the union grid, then O(1) per-nuclide index-map gathers
  hash_union  HUX: uniform-log-energy hash table start[K+1] + fixed-W bounded local
              correction (W steps forward, W steps backward, no early exit), then the
              same gathers

All three evaluate  Sigma(E) = sum_m  nd_m * ( s0 + (E-e0)/(e1-e0) * (s1-s0) )  with the
same arithmetic in the same order, so fp64 results are bit-identical (kernels are built
with --fmad=false so no fused multiply-add changes the rounding).

This is a LOOKUP-KERNEL MICROBENCHMARK against a per-nuclide binary-search baseline. It is
not an OpenMC end-to-end measurement.

Implementations (--impl):
  fused      (default) CuPy RawKernel / NVRTC fused kernels, the publication-grade path
  cupy_ops   the legacy CuPy array-operation version (many small kernels, big temporaries),
             kept only so the two can be contrasted

The CUDA C lives in KERNEL_TEMPLATE below. test_cuda_kernels_cpu.py compiles the very same
string with a host shim (selected by #ifdef __CUDACC_RTC__) and checks it on a machine
without a GPU.

Exit status: 0 all correctness gates passed, 1 a gate failed (JSON is still written),
2 CuPy missing / no usable CUDA device.

Example:
    python xs_lookup_cuda.py --material assembly --pattern random --n-queries 20000000
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

try:  # CuPy is optional at import time so the CPU test can import this module
    import cupy as cp
    _CUPY_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover - depends on the machine
    cp = None
    _CUPY_IMPORT_ERROR = repr(_exc)

HERE = Path(__file__).resolve().parent
E_MIN, E_MAX = 1.0e-3, 2.0e7
METHODS = ("baseline", "unionized", "hash_union")
KERNEL_NAMES = ("xs_baseline", "xs_unionized", "xs_hash", "xs_verify_hash")
NVRTC_OPTIONS = ("--fmad=false",)
FP32_TOL = 5.0e-6
SCHEMA = "xs_lookup_cuda/1"

# =============================================================================
# CUDA C source (single string; precision and W are substituted textually)
# =============================================================================
KERNEL_TEMPLATE = r"""
/* ---- prelude: the ONLY part that differs between NVRTC and the host shim ---- */
#ifdef __CUDACC_RTC__
/* NVRTC provides blockIdx/blockDim/threadIdx, __global__, __device__, __forceinline__,
   __restrict__, long long, log10 and log10f. No headers are available or needed. */
#else
#include <math.h>
typedef struct { unsigned int x, y, z; } xs_dim3_t;
static __thread xs_dim3_t blockIdx, blockDim, gridDim, threadIdx;
#define __global__
#define __device__
#define __forceinline__ inline
#endif

/* ---- precision / hash-window substitution (done by Python str.replace) ---- */
#define REAL @REAL@
#define XS_LOG10(x) @LOG10@(x)
#define HUX_W @W@

/* Largest i in [0, n-1] with a[i] <= q, or -1 if none:
   equals numpy.searchsorted(a, q, side='right') - 1.  Standard upper-bound bisection. */
static __device__ __forceinline__ long long xs_bsearch(const REAL* __restrict__ a,
                                                       long long n, REAL q)
{
    long long lo = 0, hi = n;            /* invariant: a[0..lo) <= q < a[hi..n) */
    while (lo < hi) {
        long long mid = lo + ((hi - lo) >> 1);
        if (a[mid] <= q) lo = mid + 1; else hi = mid;
    }
    return lo - 1;
}

/* One nuclide's contribution; identical expression/order to the NumPy ground truth. */
static __device__ __forceinline__ REAL xs_term(const REAL* __restrict__ E,
                                               const REAL* __restrict__ S,
                                               long long i, REAL q, REAL nd)
{
    REAL e0 = E[i], e1 = E[i + 1], s0 = S[i], s1 = S[i + 1];
    return nd * (s0 + (q - e0) / (e1 - e0) * (s1 - s0));
}

/* HUX index on the union grid: hash start + fixed-trip forward/backward correction.
   Returns the union lower-bracket index; *nfwd / *nbwd = correction steps actually taken
   (dead code, hence free, in the timed kernel; used by the verification kernel). */
static __device__ __forceinline__ long long hux_index(REAL x,
        const REAL* __restrict__ U, long long Nu, const int* __restrict__ start,
        REAL lmin, REAL span, int K, int* nfwd, int* nbwd)
{
    REAL lg = XS_LOG10(x);
    REAL t = (lg - lmin) / span * (REAL)K;
    if (!(t > (REAL)0)) t = (REAL)0;                    /* also catches NaN */
    if (t > (REAL)(K - 1)) t = (REAL)(K - 1);
    long long k = (long long)t;                          /* 0 <= k <= K (start has K+1) */
    long long u = (long long)start[k];
    int nf = 0, nb = 0;
    for (int w = 0; w < HUX_W; ++w) {                    /* forward: while U[u+1] <= x */
        long long nxt = (u + 1 < Nu - 1) ? (u + 1) : (Nu - 1);
        int adv = (U[nxt] <= x) && (u < Nu - 1);
        u = adv ? (u + 1) : u;
        nf += adv;
    }
    for (int w = 0; w < HUX_W; ++w) {                    /* backward: while U[u] > x */
        int ret = (U[u] > x) && (u > 0);
        u = ret ? (u - 1) : u;
        nb += ret;
    }
    *nfwd = nf; *nbwd = nb;
    return u;
}

/* ------------------------------ kernel 1: baseline ------------------------------ */
extern "C" __global__ void xs_baseline(
    const REAL* __restrict__ q, REAL* __restrict__ out, long long nq,
    const REAL* __restrict__ Eflat, const REAL* __restrict__ Sflat,
    const long long* __restrict__ off, const REAL* __restrict__ dens, int M)
{
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= nq) return;
    REAL x = q[gid];
    REAL acc = (REAL)0;
    for (int m = 0; m < M; ++m) {
        long long b = off[m];
        long long n = off[m + 1] - b;
        long long i = xs_bsearch(Eflat + b, n, x);
        if (i < 0) i = 0;
        if (i > n - 2) i = n - 2;
        acc += xs_term(Eflat + b, Sflat + b, i, x, dens[m]);
    }
    out[gid] = acc;
}

/* ----------------------------- kernel 2: unionized ------------------------------ */
extern "C" __global__ void xs_unionized(
    const REAL* __restrict__ q, REAL* __restrict__ out, long long nq,
    const REAL* __restrict__ U, long long Nu, const int* __restrict__ maps,
    const REAL* __restrict__ Eflat, const REAL* __restrict__ Sflat,
    const long long* __restrict__ off, const REAL* __restrict__ dens, int M)
{
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= nq) return;
    REAL x = q[gid];
    long long u = xs_bsearch(U, Nu, x);
    if (u < 0) u = 0;
    if (u > Nu - 1) u = Nu - 1;
    const int* __restrict__ row = maps + u * (long long)M;
    REAL acc = (REAL)0;
    for (int m = 0; m < M; ++m) {
        long long b = off[m];
        acc += xs_term(Eflat + b, Sflat + b, (long long)row[m], x, dens[m]);
    }
    out[gid] = acc;
}

/* ---------------------------- kernel 3: HUX hash_union --------------------------- */
extern "C" __global__ void xs_hash(
    const REAL* __restrict__ q, REAL* __restrict__ out, long long nq,
    const REAL* __restrict__ U, long long Nu, const int* __restrict__ maps,
    const int* __restrict__ start, REAL lmin, REAL span, int K,
    const REAL* __restrict__ Eflat, const REAL* __restrict__ Sflat,
    const long long* __restrict__ off, const REAL* __restrict__ dens, int M)
{
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= nq) return;
    REAL x = q[gid];
    int nf, nb;
    long long u = hux_index(x, U, Nu, start, lmin, span, K, &nf, &nb);
    const int* __restrict__ row = maps + u * (long long)M;
    REAL acc = (REAL)0;
    for (int m = 0; m < M; ++m) {
        long long b = off[m];
        acc += xs_term(Eflat + b, Sflat + b, (long long)row[m], x, dens[m]);
    }
    out[gid] = acc;
}

/* ------- kernel 4 (NOT timed): hash index vs binary-search index + diagnostics ---- */
extern "C" __global__ void xs_verify_hash(
    const REAL* __restrict__ q, long long nq,
    const REAL* __restrict__ U, long long Nu, const int* __restrict__ start,
    REAL lmin, REAL span, int K,
    unsigned char* __restrict__ mism, unsigned char* __restrict__ nfw,
    unsigned char* __restrict__ nbw)
{
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= nq) return;
    REAL x = q[gid];
    int nf, nb;
    long long uh = hux_index(x, U, Nu, start, lmin, span, K, &nf, &nb);
    long long ub = xs_bsearch(U, Nu, x);
    if (ub < 0) ub = 0;
    if (ub > Nu - 1) ub = Nu - 1;
    mism[gid] = (unsigned char)(uh != ub);
    nfw[gid] = (unsigned char)nf;
    nbw[gid] = (unsigned char)nb;
}
"""


def kernel_source(precision: str = "fp64", W: int = 8) -> str:
    """Return the complete CUDA C source for a precision ('fp64'/'fp32') and window W."""
    if precision not in ("fp64", "fp32"):
        raise ValueError(f"precision must be fp64 or fp32, got {precision!r}")
    if not (0 <= int(W) <= 255):
        raise ValueError("W must be in [0, 255]")
    real, log10 = ("double", "log10") if precision == "fp64" else ("float", "log10f")
    src = (KERNEL_TEMPLATE.replace("@REAL@", real)
           .replace("@LOG10@", log10).replace("@W@", str(int(W))))
    assert "@" not in src
    return src


# =============================================================================
# Host-side data preparation (NumPy only; shared with the CPU test)
# =============================================================================
def np_dtype(precision: str):
    return np.float32 if precision == "fp32" else np.float64


def load_material_host(data_dir, material: str) -> dict:
    npz = Path(data_dir) / f"xslookup_{material}.npz"
    names = json.loads(npz.with_suffix(".names.json").read_text())
    d = np.load(npz)
    grids = [(np.asarray(d[f"E_{i}"], np.float64), np.asarray(d[f"S_{i}"], np.float64))
             for i in range(len(names))]
    return {"names": names, "grids": grids,
            "densities": np.asarray(d["densities"], np.float64)}


def prepare_tables(mat: dict, precision: str, bits: int = 24) -> dict:
    """Flat layouts + union grid + AoS index map + hash start table, with build timings."""
    if not (1 <= bits <= 30):
        raise ValueError("--bits must be in [1, 30]")
    dt = np_dtype(precision)
    t = {}
    t0 = time.perf_counter()
    grids = [(np.ascontiguousarray(E, dtype=dt), np.ascontiguousarray(S, dtype=dt))
             for E, S in mat["grids"]]
    for i, (E, _) in enumerate(grids):
        if E.size < 2 or np.any(np.diff(E) <= 0):
            raise ValueError(f"nuclide {i}: grid not strictly increasing in {precision}")
    M = len(grids)
    off = np.zeros(M + 1, np.int64)
    off[1:] = np.cumsum([E.size for E, _ in grids])
    Eflat = np.concatenate([E for E, _ in grids])
    Sflat = np.concatenate([S for _, S in grids])
    dens = np.asarray(mat["densities"], dtype=dt)
    t["flat_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    union = np.unique(np.concatenate([E for E, _ in grids]))
    Nu = int(union.size)
    t["union_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    maps = np.empty((Nu, M), np.int32)               # AoS: one contiguous row per union pt
    for m, (E, _) in enumerate(grids):
        maps[:, m] = np.clip(np.searchsorted(E, union, side="right") - 1, 0, E.size - 2)
    t["maps_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    logU = np.log10(union.astype(np.float64))
    lmin = float(logU[0])
    span = max(float(logU[-1]) - lmin, 1e-12)
    K = 1 << bits
    edges = lmin + (np.arange(K + 1, dtype=np.float64) / K) * span
    start = np.clip(np.searchsorted(logU, edges, side="left"), 0, Nu - 1).astype(np.int32)
    del edges
    t["hash_s"] = time.perf_counter() - t0
    return {"precision": precision, "dtype": dt, "M": M, "Nu": Nu, "K": K, "bits": bits,
            "off": off, "Eflat": Eflat, "Sflat": Sflat, "dens": dens, "union": union,
            "maps": maps, "start": start, "lmin": lmin, "span": span, "build_times": t}


def footprints(tb: dict) -> dict:
    """Device bytes needed by each method (cumulative: each includes the shared tables)."""
    base = sum(tb[k].nbytes for k in ("Eflat", "Sflat", "off", "dens"))
    uni = base + tb["union"].nbytes + tb["maps"].nbytes
    hsh = uni + tb["start"].nbytes
    return {"baseline_bytes": int(base), "unionized_bytes": int(uni),
            "hash_union_bytes": int(hsh), "union_grid_bytes": int(tb["union"].nbytes),
            "maps_bytes": int(tb["maps"].nbytes), "hash_start_bytes": int(tb["start"].nbytes)}


# ---------------------------------------------------------------- query patterns
PATTERNS = ("random", "sorted", "spectrum")


def make_queries(pattern: str, n: int, seed: int = 11) -> np.ndarray:
    """Host float64 query energies [eV], all inside [E_MIN, E_MAX], deterministic in seed.

    random   : log-uniform 1e-3 eV .. 2e7 eV
    sorted   : the same values as `random`, sorted ascending
    spectrum : reactor-like mixture, shuffled:
               25% thermal lognormal (median 0.05 eV, sigma_ln = 1)
               45% 1/E (log-uniform) 1 eV .. 1e5 eV
               30% fast Watt fission spectrum (U-235 parameters, mean ~2 MeV)
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}")
    rng = np.random.default_rng(seed)
    if pattern in ("random", "sorted"):
        q = E_MIN * (E_MAX / E_MIN) ** rng.random(n)
        if pattern == "sorted":
            q.sort()
    else:
        n_th = int(round(0.25 * n))
        n_epi = int(round(0.45 * n))
        n_fast = n - n_th - n_epi
        thermal = 0.05 * np.exp(rng.standard_normal(n_th))
        epi = 1.0 * (1.0e5 / 1.0) ** rng.random(n_epi)
        a, b = 0.988e6, 2.249e-6                      # eV, 1/eV  (Watt, U-235 thermal)
        w = a * rng.gamma(1.5, size=n_fast)           # Maxwellian in the moving frame
        fast = w + a * a * b / 4.0 + (2.0 * rng.random(n_fast) - 1.0) * np.sqrt(a * a * b * w)
        q = np.concatenate([thermal, epi, fast])
        rng.shuffle(q)
    return np.clip(q, E_MIN, E_MAX)


# ---------------------------------------------------------------- memory guard
def per_query_bytes(impl: str, real_bytes: int, n_nuclides: int) -> int:
    """Conservative device bytes needed per query (inputs + outputs + temporaries)."""
    if impl == "fused":
        # q + 3 output arrays + 3 uint8 diagnostic arrays + bool/compare temporaries
        return 4 * real_bytes + 3 + 2
    # cupy_ops: q + 3 outputs + per-nuclide int64 index lists + large transient arrays
    return 4 * real_bytes + 8 * n_nuclides + 12 * real_bytes + 48


def plan_query_count(n_requested: int, free_bytes: int, per_query: int,
                     headroom: float = 0.85, reserve_bytes: int = 256 << 20):
    """Reduce n so n*per_query fits in the free device memory. Returns (n, warning|None).

    Raises MemoryError if not even one query fits."""
    usable = int(free_bytes * headroom) - int(reserve_bytes)
    n_max = usable // per_query if usable > 0 else 0
    if n_max < 1:
        raise MemoryError(f"only {free_bytes} bytes free on the device: cannot run")
    if n_requested <= n_max:
        return int(n_requested), None
    msg = (f"WARNING: {n_requested:,} queries need ~{n_requested * per_query / 2**30:.2f} GiB "
           f"but only ~{usable / 2**30:.2f} GiB is usable; reducing to {int(n_max):,}")
    return int(n_max), msg


# ---------------------------------------------------------------- ground truth / stats
def host_truth(grids64, dens64, q64, precision="fp64", round_inputs=True) -> np.ndarray:
    """Independent fp64 NumPy evaluation (per-nuclide np.searchsorted).

    round_inputs=True evaluates at the values the device actually stores: grids, densities
    and queries rounded to `precision` then upcast, so for fp32 it isolates ARITHMETIC
    error. round_inputs=False uses the original fp64 grids (queries still rounded to the
    device precision since that is what the device receives)."""
    dt = np_dtype(precision)
    q = q64.astype(dt).astype(np.float64)
    out = np.zeros_like(q)
    for (E, S), nd in zip(grids64, dens64):
        if round_inputs:
            E = E.astype(dt).astype(np.float64)
            S = S.astype(dt).astype(np.float64)
            nd = float(dt(nd))
        idx = np.clip(np.searchsorted(E, q, side="right") - 1, 0, E.size - 2)
        e0 = E[idx]; e1 = E[idx + 1]; s0 = S[idx]; s1 = S[idx + 1]
        out += nd * (s0 + (q - e0) / (e1 - e0) * (s1 - s0))
    return out


def max_rel_err(v, t) -> float:
    v = np.asarray(v, np.float64)
    r = np.abs(v - t) / np.maximum(np.abs(t), 1e-300)
    return float(np.max(r)) if not np.any(np.isnan(r)) else float("nan")


def time_stats(times_s, n_queries: int) -> dict:
    a = np.asarray(times_s, np.float64)
    med = float(np.median(a))
    return {"median_s": med, "min_s": float(a.min()), "p10_s": float(np.percentile(a, 10)),
            "p90_s": float(np.percentile(a, 90)), "lookups_per_s": n_queries / med,
            "n_repeats": int(a.size), "times_s": [float(x) for x in a]}


def add_speedups(stats: dict) -> dict:
    """stats: method -> time_stats dict. Adds speedups in place and returns the same dict."""
    b = stats["baseline"]["lookups_per_s"]
    u = stats["unionized"]["lookups_per_s"]
    for m in METHODS:
        stats[m]["speedup_vs_baseline"] = stats[m]["lookups_per_s"] / b
        stats[m]["speedup_vs_unionized"] = stats[m]["lookups_per_s"] / u
    return stats


def time_round_robin(launchers: dict, warmup: int, repeats: int, cpmod) -> dict:
    """Time several launch callables with CUDA events, interleaved to cancel drift.

    Only the launch (kernel or sequence of kernels) is inside the event pair: no host-device
    transfers, no table building. Returns name -> list of seconds."""
    names = list(launchers)
    for _ in range(warmup):
        for n in names:
            launchers[n]()
    cpmod.cuda.runtime.deviceSynchronize()
    ev0, ev1 = cpmod.cuda.Event(), cpmod.cuda.Event()
    times = {n: [] for n in names}
    for r in range(repeats):
        k = r % len(names)
        for n in names[k:] + names[:k]:
            ev0.record()
            launchers[n]()
            ev1.record()
            ev1.synchronize()
            times[n].append(cpmod.cuda.get_elapsed_time(ev0, ev1) / 1.0e3)
    return times


# ---------------------------------------------------------------- environment capture
def capture_env(cpmod) -> dict:
    env = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "hostname": socket.gethostname(), "platform": platform.platform(),
           "python": sys.version.split()[0], "numpy": np.__version__,
           "cupy": None, "cuda_runtime_version": None, "cuda_driver_version": None,
           "device": {}}
    if cpmod is None:
        return env
    def tryit(f, default=None):
        try:
            return f()
        except Exception:
            return default
    env["cupy"] = tryit(lambda: cpmod.__version__)
    env["cuda_runtime_version"] = tryit(lambda: cpmod.cuda.runtime.runtimeGetVersion())
    env["cuda_driver_version"] = tryit(lambda: cpmod.cuda.runtime.driverGetVersion())
    rt = cpmod.cuda.runtime
    dev = tryit(lambda: rt.getDevice(), 0)
    props = tryit(lambda: rt.getDeviceProperties(dev), {}) or {}
    def attr(aid):
        return tryit(lambda: rt.deviceGetAttribute(aid, dev))
    name = props.get("name", b"")
    d = {"index": dev,
         "name": name.decode() if isinstance(name, bytes) else str(name),
         "compute_capability": f"{props.get('major', '?')}.{props.get('minor', '?')}",
         "multiprocessor_count": props.get("multiProcessorCount", attr(16)),
         "total_memory_bytes": props.get("totalGlobalMem"),
         "l2_cache_bytes": props.get("l2CacheSize", attr(38)),
         "memory_clock_khz": props.get("memoryClockRate", attr(36)),
         "memory_bus_width_bits": props.get("memoryBusWidth", attr(37)),
         "core_clock_khz": props.get("clockRate", attr(13))}
    mi = tryit(lambda: rt.memGetInfo())
    if mi:
        d["free_memory_bytes"], d["total_memory_bytes"] = int(mi[0]), int(mi[1])
    env["device"] = d
    return env


# =============================================================================
# Legacy array-operation implementation (xp = cupy on the GPU, numpy in the CPU test)
# =============================================================================
def ops_state(xp, tb: dict) -> dict:
    off = tb["off"]
    grids = [(xp.asarray(tb["Eflat"][off[m]:off[m + 1]]), xp.asarray(tb["Sflat"][off[m]:off[m + 1]]))
             for m in range(tb["M"])]
    maps_list = [xp.asarray(np.ascontiguousarray(tb["maps"][:, m])) for m in range(tb["M"])]
    return {"grids": grids, "dens": xp.asarray(tb["dens"]), "union": xp.asarray(tb["union"]),
            "maps": maps_list, "start": xp.asarray(tb["start"]), "lmin": tb["lmin"],
            "span": tb["span"], "K": tb["K"], "Nu": tb["Nu"], "W": tb.get("W", 8)}


def ops_bytes(st: dict) -> dict:
    g = sum(int(E.nbytes + S.nbytes) for E, S in st["grids"]) + int(st["dens"].nbytes)
    mp = sum(int(m.nbytes) for m in st["maps"])
    return {"baseline_bytes": g, "unionized_bytes": g + int(st["union"].nbytes) + mp,
            "hash_union_bytes": g + int(st["union"].nbytes) + mp + int(st["start"].nbytes)}


def _ops_accumulate(xp, Eq, grids, dens, idx_list):
    out = xp.zeros_like(Eq)
    for (E, S), nd, idx in zip(grids, dens, idx_list):
        e0 = E[idx]; e1 = E[idx + 1]; s0 = S[idx]; s1 = S[idx + 1]
        out = out + nd * (s0 + (Eq - e0) / (e1 - e0) * (s1 - s0))
    return out


def ops_baseline(xp, Eq, st):
    idxs = [xp.clip(xp.searchsorted(E, Eq, side="right") - 1, 0, E.size - 2)
            for (E, S) in st["grids"]]
    return _ops_accumulate(xp, Eq, st["grids"], st["dens"], idxs)


def ops_unionized(xp, Eq, st):
    u = xp.clip(xp.searchsorted(st["union"], Eq, side="right") - 1, 0, st["union"].size - 1)
    return _ops_accumulate(xp, Eq, st["grids"], st["dens"], [mp[u] for mp in st["maps"]])


def ops_hash(xp, Eq, st):
    Nu, W, K = st["Nu"], st["W"], st["K"]
    lg = xp.log10(Eq)
    k = xp.clip(((lg - st["lmin"]) / st["span"] * K).astype(xp.int64), 0, K - 1)
    u = st["start"][k].astype(xp.int64)
    union = st["union"]
    for _ in range(W):                                  # fixed-W forward correction
        nxt = xp.minimum(u + 1, Nu - 1)
        adv = (union[nxt] <= Eq) & (u < Nu - 1)
        u = xp.minimum(xp.where(adv, u + 1, u), Nu - 1)
    for _ in range(W):                                  # fixed-W backward correction
        ret = (union[u] > Eq) & (u > 0)
        u = xp.where(ret, u - 1, u)
    return _ops_accumulate(xp, Eq, st["grids"], st["dens"], [mp[u] for mp in st["maps"]])


OPS_FUNCS = {"baseline": ops_baseline, "unionized": ops_unionized, "hash_union": ops_hash}


# =============================================================================
# Fused-kernel runner
# =============================================================================
class FusedRunner:
    """Owns the compiled module and the device copies of all tables."""

    def __init__(self, cpmod, tb: dict, precision: str, W: int):
        self.cp = cpmod
        self.real = np_dtype(precision)
        self.precision = precision
        self.W = W
        t0 = time.perf_counter()
        self.module = cpmod.RawModule(code=kernel_source(precision, W), options=NVRTC_OPTIONS)
        self.kern = {n: self.module.get_function(n) for n in KERNEL_NAMES}  # forces NVRTC
        self.compile_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        a = cpmod.asarray
        self.d = {"Eflat": a(tb["Eflat"]), "Sflat": a(tb["Sflat"]), "off": a(tb["off"]),
                  "dens": a(tb["dens"]), "U": a(tb["union"]),
                  "maps": a(np.ascontiguousarray(tb["maps"].reshape(-1))), "start": a(tb["start"])}
        cpmod.cuda.runtime.deviceSynchronize()
        self.upload_s = time.perf_counter() - t0
        self.M = np.int32(tb["M"]); self.Nu = np.int64(tb["Nu"]); self.K = np.int32(tb["K"])
        self.lmin = self.real(tb["lmin"]); self.span = self.real(tb["span"])

    def args(self, method: str, q, out, nq):
        d, nq = self.d, np.int64(nq)
        if method == "baseline":
            return (q, out, nq, d["Eflat"], d["Sflat"], d["off"], d["dens"], self.M)
        if method == "unionized":
            return (q, out, nq, d["U"], self.Nu, d["maps"], d["Eflat"], d["Sflat"],
                    d["off"], d["dens"], self.M)
        if method == "hash_union":
            return (q, out, nq, d["U"], self.Nu, d["maps"], d["start"], self.lmin, self.span,
                    self.K, d["Eflat"], d["Sflat"], d["off"], d["dens"], self.M)
        raise KeyError(method)

    KERNEL_OF = {"baseline": "xs_baseline", "unionized": "xs_unionized", "hash_union": "xs_hash"}

    def launch(self, method, block, q, out, nq):
        grid = (int(nq) + block - 1) // block
        if grid > 2**31 - 1:
            raise ValueError("grid too large")
        self.kern[self.KERNEL_OF[method]]((grid,), (block,), self.args(method, q, out, nq))

    def verify_hash(self, block, q, nq):
        c = self.cp
        mism = c.zeros(nq, dtype=np.uint8)
        nfw = c.zeros(nq, dtype=np.uint8)
        nbw = c.zeros(nq, dtype=np.uint8)
        d = self.d
        grid = (int(nq) + block - 1) // block
        self.kern["xs_verify_hash"]((grid,), (block,),
            (q, np.int64(nq), d["U"], self.Nu, d["start"], self.lmin, self.span, self.K,
             mism, nfw, nbw))
        c.cuda.runtime.deviceSynchronize()
        return int(mism.sum()), int(nfw.max()), int(nbw.max())


# =============================================================================
# Gates
# =============================================================================
def bit_mismatches(cpmod, a, b) -> int:
    u = np.uint64 if a.dtype == np.float64 else np.uint32
    return int((a.view(u) != b.view(u)).sum())


def evaluate_gates(g: dict, precision: str, fp64_tol: float) -> list:
    """Return the list of failed-gate descriptions (empty = all pass)."""
    fails = []
    for k in ("unionized_vs_baseline", "hash_union_vs_baseline"):
        if g["bit_mismatches"][k] != 0:
            fails.append(f"bit-identity {k}: {g['bit_mismatches'][k]} mismatching outputs")
    tol = FP32_TOL if precision == "fp32" else fp64_tol
    for m in METHODS:
        e = g["max_rel_err_vs_host"][m]
        ok = (e < tol) if precision == "fp32" else (e <= tol)
        if not ok:
            fails.append(f"{m}: max rel err vs host truth {e:.3e} violates tol {tol:g}")
    hm = g.get("hash_index_mismatches")
    if hm is not None and hm != 0:
        fails.append(f"hash index != binary-search index for {hm} queries")
    g["tolerance_used"] = tol
    return fails


# =============================================================================
# Drivers
# =============================================================================
def verify_outputs(cpmod, outs: dict, vidx_dev, grids64, dens64, q64_sub, precision, g):
    """Fill gate dict `g` with bit-identity and host-truth comparisons."""
    g["bit_mismatches"] = {
        "unionized_vs_baseline": bit_mismatches(cpmod, outs["unionized"], outs["baseline"]),
        "hash_union_vs_baseline": bit_mismatches(cpmod, outs["hash_union"], outs["baseline"])}
    t_same = host_truth(grids64, dens64, q64_sub, precision, round_inputs=True)
    g["max_rel_err_vs_host"] = {}
    for m in METHODS:
        v = cpmod.asnumpy(outs[m][vidx_dev]).astype(np.float64)
        g["max_rel_err_vs_host"][m] = max_rel_err(v, t_same)
    if precision == "fp32":
        t_full = host_truth(grids64, dens64, q64_sub, precision, round_inputs=False)
        g["fp32_data_rounding_rel_err_vs_fp64_grids_INFO"] = {
            m: max_rel_err(cpmod.asnumpy(outs[m][vidx_dev]).astype(np.float64), t_full)
            for m in METHODS}


def run_fused(args, cpmod, tb, mat, precision, q64, blocks, result) -> list:
    runner = FusedRunner(cpmod, tb, precision, args.W)
    result["build"]["nvrtc_compile_s"] = runner.compile_s
    result["build"]["upload_s"] = runner.upload_s
    n = len(q64)
    real = np_dtype(precision)
    q = cpmod.asarray(q64.astype(real))
    outs = {m: cpmod.empty(n, dtype=real) for m in METHODS}
    vidx = np.unique(np.linspace(0, n - 1, min(args.verify_n, n)).astype(np.int64))
    vidx_dev = cpmod.asarray(vidx)
    g = {"verify_subset_size": int(vidx.size)}

    # ---- correctness (before timing; NaN-filled outputs expose unwritten entries)
    for m in METHODS:
        outs[m].fill(np.nan)
        runner.launch(m, blocks[0], q, outs[m], n)
    cpmod.cuda.runtime.deviceSynchronize()
    verify_outputs(cpmod, outs, vidx_dev, mat["grids"], mat["densities"], q64[vidx], precision, g)
    hm, nf, nb = runner.verify_hash(blocks[0], q, n)
    g["hash_index_mismatches"] = hm
    g["hash_max_forward_steps"] = nf
    g["hash_max_backward_steps"] = nb
    g["hash_W"] = args.W
    fails = evaluate_gates(g, precision, args.fp64_tol)
    result["gates"] = g

    # ---- timing: block-size sweep, methods interleaved
    sweep, best = {}, {}
    for b in blocks:
        launchers = {m: (lambda m=m, b=b: runner.launch(m, b, q, outs[m], n)) for m in METHODS}
        times = time_round_robin(launchers, args.warmup, args.repeats, cpmod)
        sweep[str(b)] = add_speedups({m: time_stats(times[m], n) for m in METHODS})
    for m in METHODS:
        best[m] = int(min(blocks, key=lambda b: sweep[str(b)][m]["median_s"]))
    headline = add_speedups({m: dict(time_stats(
        sweep[str(best[m])][m]["times_s"], n), block_size=best[m]) for m in METHODS})
    result["timings_by_block"] = sweep
    result["best_block"] = best
    result["headline"] = headline
    return fails


def run_cupy_ops(args, cpmod, tb, mat, precision, q64, result) -> list:
    tb = dict(tb, W=args.W)
    st = ops_state(cpmod, tb)
    result["memory"].update(ops_bytes(st))
    n = len(q64)
    real = np_dtype(precision)
    q = cpmod.asarray(q64.astype(real))
    vidx = np.unique(np.linspace(0, n - 1, min(args.verify_n, n)).astype(np.int64))
    vidx_dev = cpmod.asarray(vidx)
    g = {"verify_subset_size": int(vidx.size), "hash_index_mismatches": None,
         "hash_max_forward_steps": None, "hash_max_backward_steps": None, "hash_W": args.W}
    outs = {m: OPS_FUNCS[m](cpmod, q, st) for m in METHODS}
    cpmod.cuda.runtime.deviceSynchronize()
    verify_outputs(cpmod, outs, vidx_dev, mat["grids"], mat["densities"], q64[vidx], precision, g)
    fails = evaluate_gates(g, precision, args.fp64_tol)
    result["gates"] = g
    del outs
    launchers = {m: (lambda m=m: OPS_FUNCS[m](cpmod, q, st)) for m in METHODS}
    times = time_round_robin(launchers, args.warmup, args.repeats, cpmod)
    stats = add_speedups({m: dict(time_stats(times[m], n), block_size=None) for m in METHODS})
    result["timings_by_block"] = {"n/a": stats}
    result["best_block"] = {m: None for m in METHODS}
    result["headline"] = stats
    return fails


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def result_filename(args, precision) -> str:
    n = args.n_queries
    nlab = f"{n // 1_000_000}M" if n % 1_000_000 == 0 else str(n)
    return f"{args.material}_{precision}_{args.pattern}_{args.impl}_n{nlab}.json"


def print_report(result: dict):
    h = result["headline"]
    print(f"\n{'method':<12}{'block':>7}{'median ms':>12}{'min ms':>10}{'p10 ms':>10}{'p90 ms':>10}"
          f"{'Glookups/s':>12}{'x base':>9}{'x union':>9}")
    for m in METHODS:
        s = h[m]
        print(f"{m:<12}{str(s['block_size']):>7}{s['median_s']*1e3:>12.3f}{s['min_s']*1e3:>10.3f}"
              f"{s['p10_s']*1e3:>10.3f}{s['p90_s']*1e3:>10.3f}{s['lookups_per_s']/1e9:>12.4f}"
              f"{s['speedup_vs_baseline']:>9.2f}{s['speedup_vs_unionized']:>9.2f}")
    print(f"hash_union / unionized = {h['hash_union']['lookups_per_s']/h['unionized']['lookups_per_s']:.3f}x   "
          f"unionized / baseline = {h['unionized']['lookups_per_s']/h['baseline']['lookups_per_s']:.3f}x")


def main(argv=None, cpmod=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", choices=("fused", "cupy_ops"), default="fused")
    p.add_argument("--pattern", choices=PATTERNS, default="random")
    p.add_argument("--material", default="assembly", choices=("pincell", "assembly", "nuc30"))
    p.add_argument("--data-dir", default=str(HERE))
    p.add_argument("--n-queries", type=int, default=20_000_000)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--block-sizes", default="128,256,512")
    p.add_argument("--bits", type=int, default=24)
    p.add_argument("--W", type=int, default=8)
    p.add_argument("--out", default="results")
    p.add_argument("--verify-n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--fp64-tol", type=float, default=0.0,
                   help="max allowed relative error vs host truth in fp64 (default 0 = exact)")
    args = p.parse_args(argv)

    cpmod = cpmod if cpmod is not None else cp
    if cpmod is None:
        print("ERROR: CuPy is not importable "
              f"({_CUPY_IMPORT_ERROR}).\nInstall it (pip install cupy-cuda12x, or cupy-cuda11x) "
              "on a machine with an NVIDIA GPU. The fused implementation never falls back to CPU.",
              file=sys.stderr)
        return 2
    try:
        cpmod.cuda.runtime.getDeviceCount()
    except Exception as exc:
        print(f"ERROR: CuPy imported but no usable CUDA device: {exc!r}", file=sys.stderr)
        return 2

    precision = "fp32" if args.fp32 else "fp64"
    blocks = [int(b) for b in args.block_sizes.split(",") if b.strip()]
    if args.impl == "cupy_ops":
        blocks = [0]
    env = capture_env(cpmod)
    print(f"device : {env['device'].get('name')}  (cc {env['device'].get('compute_capability')}, "
          f"{env['device'].get('multiprocessor_count')} SMs, L2 {env['device'].get('l2_cache_bytes')} B)")
    print(f"impl={args.impl} material={args.material} precision={precision} pattern={args.pattern} "
          f"bits={args.bits} W={args.W} blocks={blocks}")

    mat = load_material_host(args.data_dir, args.material)
    tb = prepare_tables(mat, precision, args.bits)
    M = tb["M"]
    print(f"material '{args.material}': {M} nuclides, {int(tb['off'][-1]):,} grid pts, "
          f"union {tb['Nu']:,} pts; build union {tb['build_times']['union_s']:.2f}s "
          f"maps {tb['build_times']['maps_s']:.2f}s hash {tb['build_times']['hash_s']:.2f}s (host NumPy)")

    result = {"schema": SCHEMA, "impl": args.impl, "material": args.material,
              "precision": precision, "pattern": args.pattern, "env": env,
              "params": vars(args).copy(), "materials_info": {
                  "n_nuclides": M, "grid_points": int(tb["off"][-1]), "union_points": tb["Nu"],
                  "hash_buckets": tb["K"]},
              "build": dict(tb["build_times"]), "memory": footprints(tb), "gates": {},
              "gates_passed": False, "failures": []}
    exit_code = 1
    try:
        # memory guard: the tables are uploaded later (inside the runner), so subtract their
        # footprint from the currently free memory, then size the query batch from the rest
        rb = int(np.dtype(tb["dtype"]).itemsize)
        free_b = int(cpmod.cuda.runtime.memGetInfo()[0]) - result["memory"]["hash_union_bytes"]
        n, warn = plan_query_count(args.n_queries, free_b, per_query_bytes(args.impl, rb, M))
        if warn:
            print(warn)
        result["params"]["n_queries_effective"] = n
        result["params"]["n_queries_warning"] = warn
        result["memory"]["query_batch_bytes_est"] = n * per_query_bytes(args.impl, rb, M)
        q64 = make_queries(args.pattern, n, args.seed)
        if args.impl == "fused":
            fails = run_fused(args, cpmod, tb, mat, precision, q64, blocks, result)
        else:
            fails = run_cupy_ops(args, cpmod, tb, mat, precision, q64, result)
        result["failures"] = fails
        result["gates_passed"] = not fails
        g = result["gates"]
        print("\ncorrectness gates:")
        print(f"  bit mismatches   unionized-vs-baseline={g['bit_mismatches']['unionized_vs_baseline']}"
              f"  hash-vs-baseline={g['bit_mismatches']['hash_union_vs_baseline']}")
        print(f"  max rel err vs host truth ({g['verify_subset_size']:,} q): "
              + ", ".join(f"{m}={g['max_rel_err_vs_host'][m]:.3e}" for m in METHODS)
              + f"  (tol {g['tolerance_used']:g})")
        if g.get("hash_index_mismatches") is not None:
            print(f"  hash index mismatches={g['hash_index_mismatches']}  max fwd steps="
                  f"{g['hash_max_forward_steps']}  max bwd steps={g['hash_max_backward_steps']} (W={args.W})")
        if args.impl == "fused":
            print("  best block per method:", result["best_block"])
        print_report(result)
        print("GATES:", "PASS" if not fails else "FAIL")
        for f in fails:
            print("  FAILED:", f)
        exit_code = 0 if not fails else 1
    except Exception as exc:  # still write a JSON so the failure is visible
        import traceback
        result["failures"] = [f"exception: {exc!r}"]
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], file=sys.stderr)
        exit_code = 1
    finally:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / result_filename(args, precision)
        path.write_text(json.dumps(result, indent=1, default=_json_default))
        print(f"wrote {path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
