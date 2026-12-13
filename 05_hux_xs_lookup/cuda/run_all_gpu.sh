#!/usr/bin/env bash
# Full GPU benchmark matrix for xs_lookup_cuda.py.  Usage:  bash run_all_gpu.sh
#
#   fused:    {pincell, assembly, nuc30} x {fp64, fp32} x {random, sorted, spectrum}   (18 runs)
#   cupy_ops: {pincell, assembly, nuc30} x {fp64, fp32} x random                       ( 6 runs)
#   plus fused fp64 random assembly at 50M queries (skipped by the memory guard if too big)
#
# Environment overrides:  PYTHON=python3  OUT=results  N=20000000  N_BIG=50000000  REPEATS=15
# Every run writes results/<material>_<prec>_<pattern>_<impl>_n<N>.json even if a gate fails.
set -u
cd "$(dirname "$0")" || exit 1

PYTHON="${PYTHON:-python}"
OUT="${OUT:-results}"
N="${N:-20000000}"
N_BIG="${N_BIG:-50000000}"
REPEATS="${REPEATS:-15}"
mkdir -p "$OUT"
LOG="$OUT/run_all.log"
: > "$LOG"

log() { echo "$@" | tee -a "$LOG"; }

# ---- environment capture -----------------------------------------------------------------
{
  echo "# date: $(date -u +%Y-%m-%dT%H:%M:%SZ)   host: $(hostname)"
  echo "# ---- nvidia-smi ----"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
    echo; echo "# ---- nvidia-smi -q (clocks, memory, ECC, power) ----"
    nvidia-smi -q
  else
    echo "nvidia-smi NOT FOUND"
  fi
  echo; echo "# ---- nvcc ----"; (nvcc --version 2>&1 || echo "nvcc not found (not required: NVRTC is used)")
  echo; echo "# ---- python packages ----"
  "$PYTHON" -m pip list 2>/dev/null | grep -i -E "^(cupy|numpy|nvidia|cuda)" || true
} > "$OUT/env.txt" 2>&1
log "environment written to $OUT/env.txt"

# ---- cupy import check -------------------------------------------------------------------
if ! "$PYTHON" -c "import cupy; cupy.cuda.runtime.getDeviceCount()" >/dev/null 2>&1; then
  log "ERROR: cupy is not importable or no CUDA device is visible. Install with:"
  log "         python -m pip install numpy cupy-cuda12x    (or cupy-cuda11x)"
  exit 2
fi
"$PYTHON" -c "import cupy, numpy; p = cupy.cuda.runtime.getDeviceProperties(0); print('cupy', cupy.__version__, '| numpy', numpy.__version__, '| device', p['name'])" 2>&1 | tee -a "$LOG"

# ---- smoke test: fail fast on an NVRTC compile problem -------------------------------------
log "== smoke test (pincell, fp64, 1M queries) =="
"$PYTHON" xs_lookup_cuda.py --material pincell --n-queries 1000000 --repeats 3 --warmup 1 \
    --out "$OUT/smoke" >> "$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  log "ERROR: smoke test failed (exit $rc). See $LOG and $OUT/smoke/. Send both back."
  exit $rc
fi
log "smoke test passed"

fail=0
total=0
run() {   # run <label> <args...>
  local label="$1"; shift
  total=$((total + 1))
  log ""; log "=== [$total] $label ==="
  "$PYTHON" xs_lookup_cuda.py "$@" --repeats "$REPEATS" --out "$OUT" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    fail=$((fail + 1)); log "!!! $label exited with $rc (see log; the JSON is still written)"
  else
    log "ok"
  fi
}

for mat in pincell assembly nuc30; do
  for prec in fp64 fp32; do
    fp=""; [ "$prec" = "fp32" ] && fp="--fp32"
    for pat in random sorted spectrum; do
      run "fused $mat $prec $pat" --impl fused --material "$mat" --pattern "$pat" \
          --n-queries "$N" $fp
    done
    run "cupy_ops $mat $prec random" --impl cupy_ops --material "$mat" --pattern random \
        --n-queries "$N" $fp
  done
done

# larger batch (the script reduces n itself, with a warning, if device memory is too small)
run "fused assembly fp64 random ${N_BIG} queries" --impl fused --material assembly \
    --pattern random --n-queries "$N_BIG"

log ""
log "finished: $total runs, $fail with a non-zero exit (failed gate or error)."
log "next:  python summarize_gpu_results.py $OUT/ > summary.md"
[ "$fail" -eq 0 ] || exit 1
exit 0
