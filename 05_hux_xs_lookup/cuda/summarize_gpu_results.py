#!/usr/bin/env python3
"""Summarise results/*.json from xs_lookup_cuda.py (CPU only; standard library only).

    python summarize_gpu_results.py results/ > summary.md

Prints a Markdown report (environment, throughput/speedup table, fused-vs-cupy_ops contrast,
memory footprints, FAILED gates) followed by the same tables as LaTeX booktabs inside a
```latex fence, and also writes <results>/summary.tex.  Missing combinations are shown as
'--'; the script never needs cupy.

Speedups are LOOKUP-KERNEL microbenchmark ratios against a per-nuclide binary-search
baseline. They are not OpenMC end-to-end speedups.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METHODS = ("baseline", "unionized", "hash_union")
MAT_ORDER = {"pincell": 0, "assembly": 1, "nuc30": 2}
PAT_ORDER = {"random": 0, "sorted": 1, "spectrum": 2}
PREC_ORDER = {"fp64": 0, "fp32": 1}
DASH = "--"


def load_results(folder: Path):
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except Exception as exc:
            print(f"warning: cannot read {f}: {exc}", file=sys.stderr)
            continue
        if not isinstance(r, dict) or r.get("schema", "").split("/")[0] != "xs_lookup_cuda":
            continue
        r["_file"] = f.name
        out.append(r)
    return out


def key(r):
    return (MAT_ORDER.get(r.get("material"), 9), PREC_ORDER.get(r.get("precision"), 9),
            PAT_ORDER.get(r.get("pattern"), 9), r.get("impl", ""),
            r.get("params", {}).get("n_queries_effective") or 0)


def g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def fmt_rate(x):
    return DASH if x is None else f"{x / 1e9:.3f}"


def fmt_x(x):
    return DASH if x is None else f"{x:.2f}"


def fmt_n(n):
    if n is None:
        return DASH
    return f"{n / 1e6:g}M" if n >= 1e6 else str(n)


def row_core(r):
    """Common numbers of one result; None for anything missing (e.g. a crashed run)."""
    h = r.get("headline") or {}
    lps = {m: g(h, m, "lookups_per_s") for m in METHODS}
    def ratio(a, b):
        return None if lps[a] is None or lps[b] in (None, 0) else lps[a] / lps[b]
    blocks = r.get("best_block") or {}
    blk = "/".join(str(blocks.get(m)) if blocks.get(m) is not None else DASH for m in METHODS)
    status = "PASS" if r.get("gates_passed") else "FAIL"
    return {"lps": lps, "u_b": ratio("unionized", "baseline"), "h_b": ratio("hash_union", "baseline"),
            "h_u": ratio("hash_union", "unionized"), "blk": blk, "status": status}


def md_table(headers, rows, align):
    def cell(a, s):
        return {"l": ":--", "r": "--:"}[a]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(cell(a, h) for a, h in zip(align, headers)) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def tex_escape(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def tex_table(headers, rows, align, caption, label):
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             r"\begin{tabular}{" + "".join(align) + "}", r"\toprule",
             " & ".join(tex_escape(h) for h in headers) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(c).replace(DASH, "--") for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table}"]
    return "\n".join(lines)


def build_tables(results):
    fused = sorted((r for r in results if r.get("impl") == "fused"), key=key)
    ops = [r for r in results if r.get("impl") == "cupy_ops"]
    tables = {}

    # ---- (1) main throughput / speedup table (fused)
    hdr = ["material", "prec", "pattern", "n", "baseline [G/s]", "unionized [G/s]", "hash [G/s]",
           "union/base", "hash/base", "hash/union", "block b/u/h", "gates"]
    al_md = ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r", "l", "l"]
    al_tex = ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r", "l", "l"]
    rows = []
    for r in fused:
        c = row_core(r)
        rows.append([r.get("material"), r.get("precision"), r.get("pattern"),
                     fmt_n(g(r, "params", "n_queries_effective")),
                     *[fmt_rate(c["lps"][m]) for m in METHODS],
                     fmt_x(c["u_b"]), fmt_x(c["h_b"]), fmt_x(c["h_u"]), c["blk"], c["status"]])
    tables["main"] = (hdr, rows, al_md, al_tex,
                      "Fused-kernel lookup throughput (Glookups/s, median of repeats) and "
                      "speedups. Microbenchmark vs a per-nuclide binary-search baseline, "
                      "not OpenMC end-to-end.", "tab:gpu_fused")

    # ---- (2) fused vs cupy_ops (random pattern)
    hdr2 = ["material", "prec", "impl", "baseline [G/s]", "unionized [G/s]", "hash [G/s]",
            "union/base", "hash/base", "hash/union"]
    al2 = ["l", "l", "l", "r", "r", "r", "r", "r", "r"]
    rows2 = []
    for r in sorted(fused + ops, key=key):
        if r.get("pattern") != "random":
            continue
        n = g(r, "params", "n_queries_effective")
        if r.get("impl") == "fused" and n is not None and n > 25_000_000:
            continue    # keep the like-for-like 20M batch in the contrast table
        c = row_core(r)
        rows2.append([r.get("material"), r.get("precision"), r.get("impl"),
                      *[fmt_rate(c["lps"][m]) for m in METHODS],
                      fmt_x(c["u_b"]), fmt_x(c["h_b"]), fmt_x(c["h_u"])])
    tables["contrast"] = (hdr2, rows2, al2, al2,
                          "Fused kernels vs legacy CuPy array operations (random pattern). "
                          "If the ranking of hash vs unionized differs between the two "
                          "implementations, the legacy ranking is an implementation artifact.",
                          "tab:gpu_contrast")

    # ---- (3) memory footprints
    hdr3 = ["material", "prec", "baseline [MiB]", "unionized [MiB]", "hash [MiB]", "L2 [MiB]"]
    al3 = ["l", "l", "r", "r", "r", "r"]
    seen, rows3 = set(), []
    for r in fused:
        k = (r.get("material"), r.get("precision"))
        if k in seen:
            continue
        seen.add(k)
        mem = r.get("memory") or {}
        l2 = g(r, "env", "device", "l2_cache_bytes")
        mib = lambda b: DASH if b is None else f"{b / 2**20:.1f}"
        rows3.append([k[0], k[1], mib(mem.get("baseline_bytes")), mib(mem.get("unionized_bytes")),
                      mib(mem.get("hash_union_bytes")), mib(l2)])
    tables["memory"] = (hdr3, rows3, al3, al3,
                        "Device memory footprint of the lookup tables per method "
                        "(cumulative; queries and outputs excluded) next to the GPU L2 size.",
                        "tab:gpu_memory")
    return tables


def failures(results):
    out = []
    for r in sorted(results, key=key):
        if r.get("gates_passed"):
            continue
        tag = f"{r.get('material')}/{r.get('precision')}/{r.get('pattern')}/{r.get('impl')} ({r['_file']})"
        for f in r.get("failures") or ["unknown failure (no failure message recorded)"]:
            out.append(f"- **{tag}**: {f}")
    return out


def env_block(results):
    r0 = next((r for r in results if g(r, "env", "device", "name")), None)
    if r0 is None:
        return "Environment: not recorded."
    e, d = r0["env"], r0["env"]["device"]
    lines = [f"- Device: **{d.get('name')}**, compute capability {d.get('compute_capability')}, "
             f"{d.get('multiprocessor_count')} SMs",
             f"- Memory: {fmt_gib(d.get('total_memory_bytes'))} total, L2 {fmt_mib(d.get('l2_cache_bytes'))}, "
             f"bus {d.get('memory_bus_width_bits')} bit, mem clock {d.get('memory_clock_khz')} kHz",
             f"- CUDA runtime {e.get('cuda_runtime_version')}, driver {e.get('cuda_driver_version')}, "
             f"CuPy {e.get('cupy')}, NumPy {e.get('numpy')}, Python {e.get('python')}",
             f"- Host: {e.get('hostname')}  ({e.get('timestamp_utc')})"]
    return "\n".join(lines)


def fmt_gib(b):
    return DASH if b is None else f"{b / 2**30:.1f} GiB"


def fmt_mib(b):
    return DASH if b is None else f"{b / 2**20:.1f} MiB"


def hash_diag(results):
    mx = [(g(r, "gates", "hash_max_forward_steps"), g(r, "gates", "hash_max_backward_steps"),
           g(r, "gates", "hash_W")) for r in results if r.get("impl") == "fused"]
    mx = [m for m in mx if m[0] is not None]
    if not mx:
        return None
    return (f"HUX correction steps actually needed: max forward {max(m[0] for m in mx)}, "
            f"max backward {max(m[1] for m in mx)} (window W = {mx[0][2]}); all hash-index mismatches: "
            f"{sum(g(r, 'gates', 'hash_index_mismatches', default=0) or 0 for r in results)}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", default="results")
    ap.add_argument("--no-write-tex", action="store_true")
    args = ap.parse_args()
    folder = Path(args.folder)
    results = load_results(folder)
    if not results:
        print(f"No xs_lookup_cuda result JSON found in {folder}/", file=sys.stderr)
        return 1

    tables = build_tables(results)
    n_fail = sum(1 for r in results if not r.get("gates_passed"))
    md = ["# GPU lookup benchmark summary", "",
          f"{len(results)} result files, **{n_fail} with failed gates or errors**.", "",
          "## Environment", "", env_block(results), "",
          "## Honesty note", "",
          "Speedups are lookup-kernel microbenchmarks (fused CUDA kernels, one thread per "
          "lookup) against a per-nuclide binary-search baseline. They are NOT OpenMC "
          "end-to-end speedups. 'G/s' = 10^9 macroscopic lookups per second (median of the "
          "repeats, CUDA-event timing of the kernel launch only).", ""]
    for k, title in (("main", "Fused kernels: throughput and speedups"),
                     ("contrast", "Fused vs legacy CuPy array operations"),
                     ("memory", "Device memory footprints")):
        hdr, rows, al_md, _, cap, _ = tables[k]
        md += [f"## {title}", "", md_table(hdr, rows, al_md) if rows else "_no data_", "", f"_{cap}_", ""]
    hd = hash_diag(results)
    if hd:
        md += ["## HUX diagnostics", "", hd, ""]
    fl = failures(results)
    md += ["## Failed gates", ""] + (fl if fl else ["None: every gate passed in every file."]) + [""]

    tex = []
    for k in ("main", "contrast", "memory"):
        hdr, rows, _, al_tex, cap, label = tables[k]
        if rows:
            tex.append(tex_table(hdr, rows, al_tex, tex_escape(cap), label))
    tex_s = "% requires \\usepackage{booktabs}\n" + "\n\n".join(tex) + "\n"
    md += ["## LaTeX (booktabs)", "", "```latex", tex_s.rstrip(), "```", ""]
    print("\n".join(md))
    if not args.no_write_tex:
        try:
            (folder / "summary.tex").write_text(tex_s)
        except OSError as exc:
            print(f"warning: could not write summary.tex: {exc}", file=sys.stderr)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
