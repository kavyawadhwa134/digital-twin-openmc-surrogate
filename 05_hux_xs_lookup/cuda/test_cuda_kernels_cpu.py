#!/usr/bin/env python3
"""GPU-free verification of xs_lookup_cuda.py.

What this proves without a GPU
  1. The *same* CUDA C string that NVRTC compiles (xs_lookup_cuda.kernel_source) is compiled
     here with the system clang through a tiny host shim (selected by #ifdef __CUDACC_RTC__)
     and executed by looping grid x block in a C driver (one ctypes call per kernel launch).
  2. For pincell/assembly/nuc30 and patterns random/sorted/spectrum/edge, the three fused
     methods are bit-identical to a pure-NumPy fp64 ground truth (fp64), the hash correction
     never fails, and fp32 variants are inside tolerance and mutually bit-identical.
  3. The verification kernel really detects a broken hash (negative control, W=0).
  4. The whole xs_lookup_cuda.main() orchestration (memory guard, verification, timing loop,
     JSON, exit codes, cupy_ops path) runs against a numpy-backed FAKE cupy whose RawModule
     executes the shim-compiled kernels, and checks every kernel call's argument types/order
     against the C signatures.
  5. The NVRTC branch of the source parses with no system headers (-nostdinc).

Run:   nice -n 15 python test_cuda_kernels_cpu.py        (needs clang or cc; ~1-3 minutes)
Env:   XS_TEST_N=<queries per case, default 400000, keep <= 1e6>   CC=<compiler>
"""
from __future__ import annotations

import ctypes
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xs_lookup_cuda as X  # noqa: E402

N_TEST = int(os.environ.get("XS_TEST_N", "400000"))
MATERIALS = ("pincell", "assembly", "nuc30")
CC = os.environ.get("CC", "clang")
_WORK = tempfile.mkdtemp(prefix="xs_cuda_shim_")

# ----------------------------------------------------------------------------- C drivers
# Each driver loops the CUDA grid/block on the host and calls the kernel once per thread.
_DRIVER = r"""
extern "C" {
#define XS_LOOP(CALL) \
    blockDim.x = (unsigned)block; gridDim.x = (unsigned)grid; \
    for (int b_ = 0; b_ < grid; ++b_) { blockIdx.x = (unsigned)b_; \
        for (int t_ = 0; t_ < block; ++t_) { threadIdx.x = (unsigned)t_; CALL; } }

void drv_xs_baseline(int grid, int block, const REAL* q, REAL* out, long long nq,
    const REAL* E, const REAL* S, const long long* off, const REAL* dens, int M)
{ XS_LOOP(xs_baseline(q, out, nq, E, S, off, dens, M)) }

void drv_xs_unionized(int grid, int block, const REAL* q, REAL* out, long long nq,
    const REAL* U, long long Nu, const int* maps, const REAL* E, const REAL* S,
    const long long* off, const REAL* dens, int M)
{ XS_LOOP(xs_unionized(q, out, nq, U, Nu, maps, E, S, off, dens, M)) }

void drv_xs_hash(int grid, int block, const REAL* q, REAL* out, long long nq,
    const REAL* U, long long Nu, const int* maps, const int* start, double lmin, double span,
    int K, const REAL* E, const REAL* S, const long long* off, const REAL* dens, int M)
{ XS_LOOP(xs_hash(q, out, nq, U, Nu, maps, start, (REAL)lmin, (REAL)span, K, E, S, off, dens, M)) }

void drv_xs_verify_hash(int grid, int block, const REAL* q, long long nq, const REAL* U,
    long long Nu, const int* start, double lmin, double span, int K,
    unsigned char* mism, unsigned char* nfw, unsigned char* nbw)
{ XS_LOOP(xs_verify_hash(q, nq, U, Nu, start, (REAL)lmin, (REAL)span, K, mism, nfw, nbw)) }
}
"""

# Signature codes: R*=REAL array, i4*=int32 array, L*=int64 array, u1*=uint8 array,
#                  L=np.int64, i=np.int32, r=REAL scalar
_SIGS = {
    "xs_baseline": ["R*", "R*", "L", "R*", "R*", "L*", "R*", "i"],
    "xs_unionized": ["R*", "R*", "L", "R*", "L", "i4*", "R*", "R*", "L*", "R*", "i"],
    "xs_hash": ["R*", "R*", "L", "R*", "L", "i4*", "i4*", "r", "r", "i", "R*", "R*", "L*", "R*", "i"],
    "xs_verify_hash": ["R*", "L", "R*", "L", "i4*", "r", "r", "i", "u1*", "u1*", "u1*"],
}


class ShimLib:
    """clang-compiled host build of the CUDA source for one (precision, W)."""

    def __init__(self, source: str, precision: str, tag: str):
        self.precision = precision
        self.real = np.float32 if precision == "fp32" else np.float64
        src = Path(_WORK) / f"k_{tag}.cpp"
        so = Path(_WORK) / f"k_{tag}.so"
        src.write_text(source + _DRIVER)
        cmd = [CC, "-x", "c++", "-O2", "-ffp-contract=off", "-fno-fast-math", "-w",
               "-fPIC", "-shared", str(src), "-o", str(so)]
        subprocess.run(cmd, check=True)
        self.lib = ctypes.CDLL(str(so))

    def _check_and_convert(self, name, args):
        sig = _SIGS[name]
        assert len(args) == len(sig), f"{name}: {len(args)} args, expected {len(sig)}"
        conv = []
        for i, (a, code) in enumerate(zip(args, sig)):
            where = f"{name} arg {i}"
            if code.endswith("*"):
                want = {"R*": self.real, "i4*": np.int32, "L*": np.int64, "u1*": np.uint8}[code]
                assert isinstance(a, np.ndarray) and a.dtype == want, f"{where}: need {code}, got {type(a)} {getattr(a, 'dtype', '')}"
                assert a.flags.c_contiguous, f"{where}: not contiguous"
                conv.append(ctypes.c_void_p(a.ctypes.data))
            elif code == "L":
                assert type(a) is np.int64, f"{where}: need np.int64, got {type(a)}"
                conv.append(ctypes.c_longlong(int(a)))
            elif code == "i":
                assert type(a) is np.int32, f"{where}: need np.int32, got {type(a)}"
                conv.append(ctypes.c_int(int(a)))
            elif code == "r":
                assert type(a) is self.real, f"{where}: need {self.real.__name__} scalar, got {type(a)}"
                conv.append(ctypes.c_double(float(a)))
            else:
                raise AssertionError(code)
        return conv

    def launch(self, name, grid, block, args):
        fn = getattr(self.lib, "drv_" + name)
        fn(ctypes.c_int(int(grid)), ctypes.c_int(int(block)), *self._check_and_convert(name, args))


@functools.lru_cache(maxsize=None)
def get_lib(precision: str, W: int) -> ShimLib:
    return ShimLib(X.kernel_source(precision, W), precision, f"{precision}_W{W}")


# ----------------------------------------------------------------------------- fake cupy
class _FakeEvent:
    def record(self):
        self.t = time.perf_counter()

    def synchronize(self):
        pass


class _FakeKernel:
    def __init__(self, lib, name):
        self.lib, self.name = lib, name

    def __call__(self, grid, block, args):
        assert len(grid) == 1 and len(block) == 1
        self.lib.launch(self.name, grid[0], block[0], args)


class _FakeRawModule:
    def __init__(self, code, options=()):
        assert "--fmad=false" in options, "NVRTC options must disable fma"
        prec = "fp64" if "#define REAL double" in code else "fp32"
        W = int(re.search(r"#define HUX_W (\d+)", code).group(1))
        assert code == X.kernel_source(prec, W), "RawModule got a different source string"
        self.lib = get_lib(prec, W)

    def get_function(self, name):
        return _FakeKernel(self.lib, name)


class FakeCupy(types.ModuleType):
    """Just enough of the cupy API used by xs_lookup_cuda, backed by numpy + the shim."""
    __version__ = "fake-0"

    def __init__(self):
        super().__init__("fakecupy")
        rt = types.SimpleNamespace(
            deviceSynchronize=lambda: None, getDeviceCount=lambda: 1, getDevice=lambda: 0,
            getDeviceProperties=lambda d: {"name": b"FakeGPU", "major": 0, "minor": 0,
                                           "multiProcessorCount": 1, "totalGlobalMem": 16 << 30,
                                           "l2CacheSize": 1 << 20},
            memGetInfo=lambda: (8 << 30, 16 << 30), runtimeGetVersion=lambda: 12000,
            driverGetVersion=lambda: 12000, deviceGetAttribute=lambda a, d: 0)
        self.cuda = types.SimpleNamespace(
            runtime=rt, Event=_FakeEvent,
            get_elapsed_time=lambda a, b: (b.t - a.t) * 1e3)
        self.RawModule = _FakeRawModule

    def __getattr__(self, name):
        return getattr(np, name)

    def asarray(self, x, dtype=None):
        return np.ascontiguousarray(x, dtype=dtype).copy()

    def asnumpy(self, x):
        return np.asarray(x)


# ----------------------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def get_mat(material):
    return X.load_material_host(HERE, material)


@functools.lru_cache(maxsize=None)
def get_tables(material, precision):
    return X.prepare_tables(get_mat(material), precision, 24)


def edge_queries(tb):
    """Union points themselves, their floating-point neighbours, and out-of-range values."""
    dt = tb["dtype"]
    U = tb["union"]
    pts = U[:: max(1, U.size // 20000)]
    lo = np.nextafter(pts, dt(0))
    hi = np.nextafter(pts, dt(np.inf))
    extra = np.array([1e-5, 1e-3, 2e7, 5e7, 1e9, U[0], U[-1]], dtype=dt)
    return np.concatenate([pts, lo, hi, extra]).astype(np.float64)


def make_case_queries(pattern, tb, n):
    if pattern == "edge":
        return edge_queries(tb)
    return X.make_queries(pattern, n, 11)


def run_kernels(lib, tb, q64, W=8, block=128):
    real = lib.real
    q = np.ascontiguousarray(q64.astype(real))
    n = q.size
    grid = (n + block - 1) // block
    off, E, S, dens = tb["off"], tb["Eflat"], tb["Sflat"], tb["dens"]
    U, maps, start = tb["union"], np.ascontiguousarray(tb["maps"].reshape(-1)), tb["start"]
    M, Nu, K = np.int32(tb["M"]), np.int64(tb["Nu"]), np.int32(tb["K"])
    lmin, span = real(tb["lmin"]), real(tb["span"])
    nq = np.int64(n)
    outs = {m: np.full(n, np.nan, real) for m in X.METHODS}
    lib.launch("xs_baseline", grid, block, (q, outs["baseline"], nq, E, S, off, dens, M))
    lib.launch("xs_unionized", grid, block, (q, outs["unionized"], nq, U, Nu, maps, E, S, off, dens, M))
    lib.launch("xs_hash", grid, block, (q, outs["hash_union"], nq, U, Nu, maps, start, lmin, span, K, E, S, off, dens, M))
    mism, nfw, nbw = (np.zeros(n, np.uint8) for _ in range(3))
    lib.launch("xs_verify_hash", grid, block, (q, nq, U, Nu, start, lmin, span, K, mism, nfw, nbw))
    return outs, int(mism.sum()), int(nfw.max()), int(nbw.max())


# ----------------------------------------------------------------------------- tests
class TestPatterns(unittest.TestCase):
    def test_range_determinism_shape(self):
        for pat in X.PATTERNS:
            a = X.make_queries(pat, 50_000, 5)
            b = X.make_queries(pat, 50_000, 5)
            c = X.make_queries(pat, 50_000, 6)
            self.assertEqual(a.shape, (50_000,))
            self.assertTrue(np.array_equal(a, b), pat)
            self.assertFalse(np.array_equal(a, c), pat)
            self.assertTrue(a.min() >= X.E_MIN and a.max() <= X.E_MAX, pat)
            self.assertTrue(np.all(np.isfinite(a)))

    def test_sorted_is_sorted_random(self):
        r = X.make_queries("random", 50_000, 5)
        s = X.make_queries("sorted", 50_000, 5)
        self.assertTrue(np.all(np.diff(s) >= 0))
        self.assertTrue(np.array_equal(np.sort(r), s))
        self.assertFalse(np.all(np.diff(r) >= 0))

    def test_random_is_loguniform(self):
        r = X.make_queries("random", 400_000, 1)
        dec = np.log10(r)
        hist, _ = np.histogram(dec, bins=10, range=(-3, np.log10(2e7)))
        # 10 bins of equal log width -> each ~10%
        self.assertTrue(np.all(np.abs(hist / hist.sum() - 0.1) < 0.01))

    def test_spectrum_mixture(self):
        q = X.make_queries("spectrum", 400_000, 3)
        thermal = np.mean(q < 1.0)
        fast = np.mean(q >= 1.0e5)
        epi = np.mean((q >= 1.0) & (q < 1.0e5))
        self.assertTrue(0.23 < thermal < 0.27, thermal)
        self.assertTrue(0.26 < fast < 0.33, fast)
        self.assertTrue(0.40 < epi < 0.48, epi)
        mean_fast = q[q >= 1e5].mean()
        self.assertTrue(1.5e6 < mean_fast < 2.6e6, mean_fast)
        self.assertFalse(np.all(np.diff(q) >= 0))        # shuffled, not sorted by component

    def test_bad_pattern(self):
        with self.assertRaises(ValueError):
            X.make_queries("nope", 10)


class TestMemoryGuard(unittest.TestCase):
    def test_fits_unchanged(self):
        n, w = X.plan_query_count(1_000_000, 8 << 30, 100)
        self.assertEqual((n, w), (1_000_000, None))

    def test_reduces_and_warns(self):
        free, pq = 2 << 30, 100
        n, w = X.plan_query_count(100_000_000, free, pq)
        self.assertLess(n, 100_000_000)
        self.assertIsNotNone(w)
        self.assertIn("reducing", w)
        self.assertLessEqual(n * pq, int(free * 0.85))
        n2, w2 = X.plan_query_count(n, free, pq)             # the reduced n now fits
        self.assertEqual((n2, w2), (n, None))

    def test_impossible_raises(self):
        with self.assertRaises(MemoryError):
            X.plan_query_count(10, 100 << 20, 100)           # below the 256 MiB reserve

    def test_per_query_bytes_ordering(self):
        self.assertGreater(X.per_query_bytes("cupy_ops", 8, 30), X.per_query_bytes("fused", 8, 30))
        self.assertGreater(X.per_query_bytes("fused", 8, 6), X.per_query_bytes("fused", 4, 6))


class TestSourceAndStats(unittest.TestCase):
    def test_substitution(self):
        s64, s32 = X.kernel_source("fp64", 8), X.kernel_source("fp32", 5)
        self.assertIn("#define REAL double", s64)
        self.assertIn("#define XS_LOG10(x) log10(x)", s64)
        self.assertIn("#define REAL float", s32)
        self.assertIn("#define XS_LOG10(x) log10f(x)", s32)
        self.assertIn("#define HUX_W 5", s32)
        self.assertNotIn("@", s64 + s32)

    def test_rtc_branch_has_no_includes(self):
        s = X.kernel_source("fp64", 8)
        rtc = s.split("#ifdef __CUDACC_RTC__")[1].split("#else")[0]
        self.assertNotIn("#include", rtc)

    def test_nvrtc_branch_parses_without_system_headers(self):
        wrapper = ("#define __CUDACC_RTC__ 1\n#define __global__\n#define __device__\n"
                   "#define __forceinline__ inline\nstruct d3_{unsigned x,y,z;};\n"
                   "static d3_ blockIdx, blockDim, threadIdx;\n"
                   'extern "C" double log10(double); extern "C" float log10f(float);\n')
        for prec in ("fp64", "fp32"):
            f = Path(_WORK) / f"rtc_{prec}.cpp"
            f.write_text(wrapper + X.kernel_source(prec, 8))
            subprocess.run([CC, "-x", "c++", "-fsyntax-only", "-nostdinc", "-nostdinc++", "-w", str(f)],
                           check=True)

    def test_time_stats(self):
        s = X.time_stats([0.01, 0.02, 0.03, 0.04, 0.05], 1000)
        self.assertAlmostEqual(s["median_s"], 0.03)
        self.assertAlmostEqual(s["lookups_per_s"], 1000 / 0.03)
        self.assertAlmostEqual(s["min_s"], 0.01)
        self.assertTrue(s["p10_s"] < s["median_s"] < s["p90_s"])
        d = X.add_speedups({"baseline": X.time_stats([1.0], 10), "unionized": X.time_stats([0.5], 10),
                            "hash_union": X.time_stats([0.25], 10)})
        self.assertAlmostEqual(d["hash_union"]["speedup_vs_baseline"], 4.0)
        self.assertAlmostEqual(d["hash_union"]["speedup_vs_unionized"], 2.0)

    def test_gate_logic(self):
        ok = {"bit_mismatches": {"unionized_vs_baseline": 0, "hash_union_vs_baseline": 0},
              "max_rel_err_vs_host": {m: 0.0 for m in X.METHODS}, "hash_index_mismatches": 0}
        self.assertEqual(X.evaluate_gates(dict(ok), "fp64", 0.0), [])
        bad = json.loads(json.dumps(ok)); bad["hash_index_mismatches"] = 3
        self.assertEqual(len(X.evaluate_gates(bad, "fp64", 0.0)), 1)
        bad = json.loads(json.dumps(ok)); bad["max_rel_err_vs_host"]["baseline"] = 1e-12
        self.assertEqual(len(X.evaluate_gates(bad, "fp64", 0.0)), 1)
        bad["max_rel_err_vs_host"]["baseline"] = float("nan")
        self.assertEqual(len(X.evaluate_gates(bad, "fp32", 0.0)), 1)
        ok32 = json.loads(json.dumps(ok)); ok32["max_rel_err_vs_host"]["baseline"] = 4e-6
        self.assertEqual(X.evaluate_gates(ok32, "fp32", 0.0), [])


class TestKernelsVsNumpy(unittest.TestCase):
    """Fused kernels (clang shim build of the NVRTC source) against pure NumPy."""

    summary = []

    def _case(self, material, precision, pattern):
        tb = get_tables(material, precision)
        mat = get_mat(material)
        lib = get_lib(precision, 8)
        q64 = make_case_queries(pattern, tb, N_TEST)
        outs, mism, nf, nb = run_kernels(lib, tb, q64)
        truth = X.host_truth(mat["grids"], mat["densities"], q64, precision, round_inputs=True)
        u = np.uint64 if precision == "fp64" else np.uint32
        self.assertEqual(mism, 0, "hash index != binary-search index")
        self.assertLessEqual(nf, 8)
        self.assertLessEqual(nb, 8)
        for m in ("unionized", "hash_union"):
            self.assertTrue(np.array_equal(outs[m].view(u), outs["baseline"].view(u)),
                            f"{m} not bit-identical to baseline")
        errs = {m: X.max_rel_err(outs[m].astype(np.float64), truth) for m in X.METHODS}
        if precision == "fp64":
            for m in X.METHODS:
                self.assertEqual(errs[m], 0.0, f"{m} max rel err {errs[m]}")
                self.assertTrue(np.array_equal(outs[m].view(np.uint64), truth.view(np.uint64)))
        else:
            for m in X.METHODS:
                self.assertTrue(errs[m] < X.FP32_TOL, f"{m} fp32 err {errs[m]}")
        info = ""
        if precision == "fp32":
            full = X.host_truth(mat["grids"], mat["densities"], q64, precision, round_inputs=False)
            info = f" (vs fp64 grids: {X.max_rel_err(outs['baseline'].astype(np.float64), full):.1e})"
        self.summary.append(f"{material:<9}{precision:<5}{pattern:<9}n={len(q64):>8,} "
                            f"max_rel={max(errs.values()):.1e} hash_mismatch={mism} "
                            f"max_fwd={nf} max_bwd={nb}{info}")

    def test_all(self):
        for material in MATERIALS:
            for precision in ("fp64", "fp32"):
                for pattern in ("random", "sorted", "spectrum", "edge"):
                    with self.subTest(material=material, precision=precision, pattern=pattern):
                        self._case(material, precision, pattern)

    @classmethod
    def tearDownClass(cls):
        print("\n--- kernel-vs-NumPy matrix ---")
        for line in cls.summary:
            print(line)

    def test_negative_control_hash_detector(self):
        """With W=0 the hash cannot correct its start index: the verification kernel and the
        hash kernel's output must expose that (proves the detector is not vacuous)."""
        tb = get_tables("pincell", "fp64")
        mat = get_mat("pincell")
        lib = get_lib("fp64", 0)
        q64 = X.make_queries("random", 100_000, 2)
        outs, mism, nf, nb = run_kernels(lib, tb, q64)
        self.assertGreater(mism, 0)
        self.assertEqual((nf, nb) == (0, 0), True)
        self.assertGreater(X.bit_mismatches(np, outs["hash_union"], outs["baseline"]), 0)

    def test_hash_window_statistics_are_bounded(self):
        tb = get_tables("nuc30", "fp64")
        lib = get_lib("fp64", 8)
        q64 = X.make_queries("random", 200_000, 9)
        _, mism, nf, nb = run_kernels(lib, tb, q64)
        self.assertEqual(mism, 0)
        print(f"\nnuc30 fp64 random: max forward steps {nf}, max backward steps {nb} (W=8)")


class TestEndToEndFakeCupy(unittest.TestCase):
    """xs_lookup_cuda.main() driven by a numpy/shim fake of cupy."""

    def _run(self, extra):
        out = tempfile.mkdtemp(prefix="xs_cuda_out_")
        argv = ["--material", "pincell", "--n-queries", "150000", "--repeats", "3",
                "--warmup", "1", "--verify-n", "40000", "--out", out, "--block-sizes", "64,128"] + extra
        rc = X.main(argv, cpmod=FakeCupy())
        files = sorted(Path(out).glob("*.json"))
        self.assertEqual(len(files), 1)
        return rc, json.loads(files[0].read_text()), files[0].name

    def test_fused_fp64(self):
        rc, r, name = self._run(["--pattern", "spectrum"])
        self.assertEqual(rc, 0, r.get("failures"))
        self.assertTrue(r["gates_passed"])
        self.assertEqual(r["gates"]["hash_index_mismatches"], 0)
        self.assertEqual(r["gates"]["max_rel_err_vs_host"]["hash_union"], 0.0)
        self.assertEqual(set(r["timings_by_block"]), {"64", "128"})
        self.assertIn(r["best_block"]["baseline"], (64, 128))
        for m in X.METHODS:
            self.assertGreater(r["headline"][m]["lookups_per_s"], 0)
        self.assertIn("hash_union_bytes", r["memory"])
        self.assertTrue(name.startswith("pincell_fp64_spectrum_fused_n"))
        json.dumps(r)

    def test_fused_fp32_sorted(self):
        rc, r, name = self._run(["--pattern", "sorted", "--fp32"])
        self.assertEqual(rc, 0, r.get("failures"))
        self.assertEqual(r["precision"], "fp32")
        self.assertLess(r["gates"]["tolerance_used"], 1e-5)

    def test_cupy_ops_path(self):
        rc, r, name = self._run(["--impl", "cupy_ops"])
        self.assertEqual(rc, 0, r.get("failures"))
        self.assertIsNone(r["gates"]["hash_index_mismatches"])
        self.assertEqual(r["gates"]["max_rel_err_vs_host"]["baseline"], 0.0)
        self.assertEqual(r["gates"]["bit_mismatches"]["hash_union_vs_baseline"], 0)

    def test_failing_gate_gives_nonzero_exit_but_writes_json(self):
        rc, r, _ = self._run(["--W", "0"])
        self.assertEqual(rc, 1)
        self.assertFalse(r["gates_passed"])
        self.assertTrue(any("hash" in f for f in r["failures"]))

    def test_memory_guard_in_main(self):
        fc = FakeCupy()
        fc.cuda.runtime.memGetInfo = lambda: (400 << 20, 16 << 30)   # leaves ~20 MB beyond the reserve
        out = tempfile.mkdtemp(prefix="xs_cuda_out_")
        rc = X.main(["--material", "pincell", "--n-queries", "2000000", "--repeats", "2",
                     "--warmup", "1", "--verify-n", "10000", "--out", out, "--block-sizes", "128"],
                    cpmod=fc)
        r = json.loads(next(Path(out).glob("*.json")).read_text())
        self.assertLess(r["params"]["n_queries_effective"], 2_000_000)
        self.assertIsNotNone(r["params"]["n_queries_warning"])

    def test_missing_cupy_exit_code_2(self):
        saved = X.cp
        X.cp = None
        try:
            self.assertEqual(X.main(["--out", tempfile.mkdtemp()]), 2)
        finally:
            X.cp = saved


if __name__ == "__main__":
    t0 = time.time()
    res = unittest.main(exit=False, verbosity=2)
    print(f"\nelapsed {time.time() - t0:.1f}s  ->",
          "ALL PASSED" if res.result.wasSuccessful() else "FAILURES")
    sys.exit(0 if res.result.wasSuccessful() else 1)
