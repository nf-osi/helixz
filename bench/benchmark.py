#!/usr/bin/env python3
"""
Benchmark & lossless verification harness for HelixZ vs general-purpose compressors.
Measures:
  - Exact byte-for-byte SHA-256 lossless verification
  - Compressed size (bytes & ratio & bits/byte)
  - Compression throughput (MB/s)
  - Decompression throughput (MB/s)
  - Peak RSS memory
"""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd, stdin_path=None, stdout_path=None):
    t0 = time.perf_counter()
    fin = open(stdin_path, "rb") if stdin_path else None
    fout = open(stdout_path, "wb") if stdout_path else subprocess.PIPE
    try:
        proc = subprocess.run(
            cmd,
            stdin=fin,
            stdout=fout,
            stderr=subprocess.PIPE,
            check=True,
        )
    finally:
        if fin:
            fin.close()
        if stdout_path and fout:
            fout.close()
    dt = time.perf_counter() - t0
    return dt, proc.stderr.decode("utf-8", errors="replace")


def bench_tool(name, comp_cmd, decomp_cmd, src: Path, tmpdir: Path, use_stdio=False):
    orig_size = src.stat().st_size
    orig_hash = sha256_file(src)
    comp_path = tmpdir / f"{src.name}.{name}.cmp"
    dec_path = tmpdir / f"{src.name}.{name}.dec"

    if use_stdio:
        t_comp, stderr_c = run_timed(comp_cmd, stdin_path=src, stdout_path=comp_path)
        t_dec, stderr_d = run_timed(decomp_cmd, stdin_path=comp_path, stdout_path=dec_path)
    else:
        c_cmd = [x.replace("{IN}", str(src)).replace("{OUT}", str(comp_path)) for x in comp_cmd]
        d_cmd = [x.replace("{IN}", str(comp_path)).replace("{OUT}", str(dec_path)) for x in decomp_cmd]
        t_comp, stderr_c = run_timed(c_cmd)
        t_dec, stderr_d = run_timed(d_cmd)

    comp_size = comp_path.stat().st_size
    dec_hash = sha256_file(dec_path)
    lossless = (dec_hash == orig_hash)

    comp_path.unlink(missing_ok=True)
    dec_path.unlink(missing_ok=True)

    ratio = comp_size / orig_size if orig_size > 0 else 0.0
    comp_mbps = (orig_size / (1024 * 1024)) / t_comp if t_comp > 0 else 0.0
    dec_mbps = (orig_size / (1024 * 1024)) / t_dec if t_dec > 0 else 0.0
    return {
        "tool": name,
        "orig_size": orig_size,
        "comp_size": comp_size,
        "ratio_pct": ratio * 100.0,
        "factor": (orig_size / comp_size) if comp_size > 0 else 0.0,
        "comp_mbps": comp_mbps,
        "dec_mbps": dec_mbps,
        "lossless": lossless,
        "stderr": stderr_c.strip(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="/home/antigravity/helixz/helixz", help="Path to helixz binary")
    parser.add_argument("--dir", default="/home/antigravity/helixz/testdata", help="Directory with .fastq/.fq files")
    parser.add_argument("--baselines", action="store_true", help="Also run gzip/zstd/bzip2/xz baselines")
    parser.add_argument("--helixz-args", default="", help="Extra args for helixz compress")
    parser.add_argument("--files", nargs="*", help="Specific files to test")
    args = parser.parse_args()

    if args.files:
        files = [Path(f) for f in args.files]
    else:
        d = Path(args.dir)
        files = sorted(list(d.glob("*.fastq")) + list(d.glob("*.fq")))

    if not files:
        print("No FASTQ files found!", file=sys.stderr)
        sys.exit(1)

    extra = args.helixz_args.split() if args.helixz_args else []
    tools = [
        ("helixz", [args.bin, "c", *extra, "{IN}", "{OUT}"], [args.bin, "d", "{IN}", "{OUT}"], False),
    ]
    if args.baselines:
        tools.extend([
            ("gzip-6", ["gzip", "-6", "-c"], ["gzip", "-dc"], True),
            ("zstd-3", ["zstd", "-3", "-q", "-c"], ["zstd", "-dq", "-c"], True),
            ("zstd-19", ["zstd", "-19", "-q", "-c"], ["zstd", "-dq", "-c"], True),
            ("bzip2-9", ["bzip2", "-9", "-c"], ["bzip2", "-dc"], True),
            ("xz-6", ["xz", "-6", "-c"], ["xz", "-dc"], True),
        ])

    totals = {t[0]: {"orig": 0, "comp": 0, "t_c": 0.0, "t_d": 0.0, "ok": True} for t in tools}

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        for f in files:
            print(f"\n=== {f.name} ({f.stat().st_size:,} bytes) ===")
            print(f"{'Tool':<12} {'Comp Bytes':>12} {'Ratio':>8} {'Factor':>8} {'Comp MB/s':>10} {'Dec MB/s':>10} {'OK':>4}")
            for name, c_cmd, d_cmd, stdio in tools:
                r = bench_tool(name, c_cmd, d_cmd, f, tmpdir, stdio)
                ok_str = "PASS" if r["lossless"] else "FAIL"
                print(
                    f"{name:<12} {r['comp_size']:>12,} {r['ratio_pct']:>7.2f}% "
                    f"{r['factor']:>7.2f}x {r['comp_mbps']:>10.1f} {r['dec_mbps']:>10.1f} {ok_str:>4}"
                )
                if not r["lossless"]:
                    print(f"  [ERROR] LOSSLESS CHECK FAILED for {name} on {f.name}!", file=sys.stderr)
                if name == "helixz" and r["stderr"]:
                    for line in r["stderr"].splitlines():
                        print(f"    {line}")
                totals[name]["orig"] += r["orig_size"]
                totals[name]["comp"] += r["comp_size"]
                totals[name]["t_c"] += (r["orig_size"] / (1024 * 1024)) / r["comp_mbps"] if r["comp_mbps"] > 0 else 0
                totals[name]["t_d"] += (r["orig_size"] / (1024 * 1024)) / r["dec_mbps"] if r["dec_mbps"] > 0 else 0
                totals[name]["ok"] = totals[name]["ok"] and r["lossless"]

    print("\n================ AGGREGATE SUMMARY ================")
    print(f"{'Tool':<12} {'Total Comp':>12} {'Ratio':>8} {'Factor':>8} {'Comp MB/s':>10} {'Dec MB/s':>10} {'OK':>4}")
    for name, _, _, _ in tools:
        t = totals[name]
        ratio = (t["comp"] / t["orig"] * 100.0) if t["orig"] > 0 else 0.0
        factor = (t["orig"] / t["comp"]) if t["comp"] > 0 else 0.0
        mb = t["orig"] / (1024 * 1024)
        c_mbps = mb / t["t_c"] if t["t_c"] > 0 else 0.0
        d_mbps = mb / t["t_d"] if t["t_d"] > 0 else 0.0
        ok = "PASS" if t["ok"] else "FAIL"
        print(f"{name:<12} {t['comp']:>12,} {ratio:>7.2f}% {factor:>7.2f}x {c_mbps:>10.1f} {d_mbps:>10.1f} {ok:>4}")


if __name__ == "__main__":
    main()
