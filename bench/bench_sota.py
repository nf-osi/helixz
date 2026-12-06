#!/usr/bin/env python3
"""
Head-to-head SOTA Genomic FASTQ Compression Benchmark Suite.
Compares HelixZ against:
  - FQZComp5 (Sanger/htslib)
  - SPRING (Stanford, order-preserving lossless + long-read -l)
  - DSRC 2 (-m2 max compression)
  - ENANO (Nanopore/long-read SOTA)
  - CoLoRd (Nature Methods, lossless quality mode)
  - Genozip (universal genomic compressor)
  - NAF (Nucleotide Archival Format)
  - General baselines: gzip-6, zstd-19, xz-6

Verifies EXACT byte-for-byte SHA-256 losslessness (and semantic FASTQ equivalence
if a tool alters '+' lines or line endings).
"""

import hashlib
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BIN_DIR = Path("/tmp/sota_bench/bin")
HELIXZ = Path("/home/antigravity/helixz/helixz")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def canonical_fastq_sha256(path: Path) -> str:
    """Hash ignoring '+' repeat text and CRLF->LF normalization (to diagnose semantic vs byte-exact)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        idx = 0
        for line in f:
            line = line.rstrip(b"\r\n")
            if idx % 4 == 2:
                h.update(b"+\n")
            else:
                h.update(line + b"\n")
            idx += 1
    return h.hexdigest()


def is_long_read(path: Path) -> bool:
    name = path.name.lower()
    return ("ont" in name) or ("pacbio" in name) or ("minion" in name) or ("sequel" in name)


def run_cmd(cmd, stdin_path=None, stdout_path=None, timeout=180, env=None):
    t0 = time.perf_counter()
    fin = open(stdin_path, "rb") if stdin_path else None
    fout = open(stdout_path, "wb") if stdout_path else subprocess.DEVNULL
    try:
        proc = subprocess.run(
            cmd,
            stdin=fin,
            stdout=fout,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return None, False, "TIMEOUT"
    except Exception as e:
        return None, False, str(e)
    finally:
        if fin:
            fin.close()
        if stdout_path and fout:
            fout.close()
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = err[-1] if err else f"rc={proc.returncode}"
        return dt, False, msg[:60]
    return dt, True, ""


def make_tools():
    tools = []

    tools.append({
        "name": "HelixZ -2",
        "path": HELIXZ,
        "run": lambda src, cmp_p, dec_p, td: (
            run_cmd([str(HELIXZ), "c", "-2", "-t", "2", str(src), str(cmp_p)]),
            lambda: run_cmd([str(HELIXZ), "d", "-t", "2", str(cmp_p), str(dec_p)]),
            cmp_p,
        ),
    })

    tools.append({
        "name": "HelixZ -1",
        "path": HELIXZ,
        "run": lambda src, cmp_p, dec_p, td: (
            run_cmd([str(HELIXZ), "c", "-1", "-t", "2", str(src), str(cmp_p)]),
            lambda: run_cmd([str(HELIXZ), "d", "-t", "2", str(cmp_p), str(dec_p)]),
            cmp_p,
        ),
    })

    # FQZComp5 (-5 default and -9 max)
    fqz = BIN_DIR / "fqzcomp5"
    if fqz.exists():
        fqz_env = os.environ.copy()
        fqz_env["LD_LIBRARY_PATH"] = "/tmp/sota_bench/fqzcomp5/htscodecs/htscodecs/.libs:" + fqz_env.get("LD_LIBRARY_PATH", "")
        tools.append({
            "name": "FQZComp5 -5",
            "path": fqz,
            "run": lambda src, cmp_p, dec_p, td: (
                run_cmd([str(fqz), "-5", "-t", "2", str(src), str(cmp_p)], env=fqz_env),
                lambda: run_cmd([str(fqz), "-d", "-t", "2", str(cmp_p), str(dec_p)], env=fqz_env),
                cmp_p,
            ),
        })
        tools.append({
            "name": "FQZComp5 -9",
            "path": fqz,
            "run": lambda src, cmp_p, dec_p, td: (
                run_cmd([str(fqz), "-9", "-t", "2", str(src), str(cmp_p)], env=fqz_env),
                lambda: run_cmd([str(fqz), "-d", "-t", "2", str(cmp_p), str(dec_p)], env=fqz_env),
                cmp_p,
            ),
        })

    # SPRING (lossless order-preserving mode! -l for long reads)
    spring = BIN_DIR / "spring"
    if spring.exists():
        def run_spring(src, cmp_p, dec_p, td):
            sp_out = td / "out.spring"
            extra = ["-l"] if is_long_read(src) else []
            c_res = run_cmd([str(spring), "-c", "-t", "2", "-w", str(td), *extra, "-i", str(src), "-o", str(sp_out)])
            return c_res, lambda: run_cmd([str(spring), "-d", "-t", "2", "-w", str(td), "-i", str(sp_out), "-o", str(dec_p)]), sp_out
        tools.append({"name": "SPRING", "path": spring, "run": run_spring})

    # DSRC 2 (-m2 max compression)
    dsrc = BIN_DIR / "dsrc"
    if dsrc.exists():
        tools.append({
            "name": "DSRC2 -m2",
            "path": dsrc,
            "run": lambda src, cmp_p, dec_p, td: (
                run_cmd([str(dsrc), "c", "-m2", "-t2", str(src), str(cmp_p)]),
                lambda: run_cmd([str(dsrc), "d", "-t2", str(cmp_p), str(dec_p)]),
                cmp_p,
            ),
        })

    # ENANO (long-read + general FASTQ)
    enano = BIN_DIR / "enano"
    if enano.exists():
        tools.append({
            "name": "ENANO -c",
            "path": enano,
            "run": lambda src, cmp_p, dec_p, td: (
                run_cmd([str(enano), "-c", "-t", "2", str(src), str(cmp_p)]),
                lambda: run_cmd([str(enano), "-d", "-t", "2", str(cmp_p), str(dec_p)]),
                cmp_p,
            ),
        })

    # CoLoRd (lossless quality mode: -q org)
    colord = BIN_DIR / "colord"
    if colord.exists():
        def run_colord(src, cmp_p, dec_p, td):
            # CoLoRd supports compress-ont / compress-pbhifi / compress-pbraw
            mode = "compress-pbhifi" if "pacbio" in src.name.lower() else "compress-ont"
            c_res = run_cmd([str(colord), mode, "-q", "org", "-p", "ratio", "-t", "2", str(src), str(cmp_p)])
            return c_res, lambda: run_cmd([str(colord), "decompress", str(cmp_p), str(dec_p)]), cmp_p
        tools.append({"name": "CoLoRd -q org", "path": colord, "run": run_colord})

    # NAF (ennaf / unnaf)
    ennaf = BIN_DIR / "ennaf"
    unnaf = BIN_DIR / "unnaf"
    if ennaf.exists() and unnaf.exists():
        tools.append({
            "name": "NAF -22",
            "path": ennaf,
            "run": lambda src, cmp_p, dec_p, td: (
                run_cmd([str(ennaf), "--fastq", "-22", "--temp-dir", str(td), "-o", str(cmp_p), str(src)]),
                lambda: run_cmd([str(unnaf), "--fastq", "-o", str(dec_p), str(cmp_p)]),
                cmp_p,
            ),
        })

    return tools


def main():
    import json

    files = sorted(Path("/home/antigravity/helixz/testdata").glob("*.fastq"))
    scale = Path("/home/antigravity/helixz/testdata_scale/ecoli_50mb_ERR022075.fastq")
    if scale.exists():
        files.append(scale)

    tools = make_tools()
    print("Active SOTA tools:", [t["name"] for t in tools], flush=True)

    # Results matrix: results[file_name][tool_name] = dict
    results = {}
    for f in files:
        orig_sz = f.stat().st_size
        orig_sha = sha256_file(f)
        orig_canon = canonical_fastq_sha256(f)
        mb = orig_sz / (1024 * 1024)
        print(f"\n=== {f.name} ({orig_sz:,} B) ===", flush=True)
        print(f"{'Tool':<14} {'Comp Bytes':>12} {'Ratio':>8} {'Factor':>7} {'C MB/s':>8} {'D MB/s':>8} {'Status'}", flush=True)
        results[f.name] = {}

        for t in tools:
            tname = t["name"]
            with tempfile.TemporaryDirectory() as td_str:
                td = Path(td_str)
                cmp_p = td / "comp.bin"
                dec_p = td / "dec.fastq"
                (tc, ok_c, err_c), dec_fn, actual_cmp = t["run"](f, cmp_p, dec_p, td)
                if not ok_c or not actual_cmp.exists():
                    print(f"{tname:<14} {'-':>12} {'-':>8} {'-':>7} {'-':>8} {'-':>8} FAIL_C: {err_c}", flush=True)
                    results[f.name][tname] = {"ok": False, "exact": False, "status": f"FAIL_C: {err_c}"}
                    continue

                csz = actual_cmp.stat().st_size
                td_s, ok_d, err_d = dec_fn()
                if not ok_d or not dec_p.exists():
                    print(f"{tname:<14} {csz:>12,} {csz/orig_sz*100:>7.2f}% {orig_sz/csz:>6.2f}x {mb/tc:>8.1f} {'-':>8} FAIL_D: {err_d}", flush=True)
                    results[f.name][tname] = {"ok": False, "exact": False, "status": f"FAIL_D: {err_d}"}
                    continue

                dec_sha = sha256_file(dec_p)
                if dec_sha == orig_sha:
                    status = "EXACT"
                elif canonical_fastq_sha256(dec_p) == orig_canon:
                    status = "CANON*"
                else:
                    status = "MISMATCH!"

                print(
                    f"{tname:<14} {csz:>12,} {csz/orig_sz*100:>7.2f}% {orig_sz/csz:>6.2f}x "
                    f"{mb/tc:>8.1f} {mb/td_s:>8.1f} {status}",
                    flush=True,
                )
                results[f.name][tname] = {
                    "ok": (status in ("EXACT", "CANON*")),
                    "exact": (status == "EXACT"),
                    "status": status,
                    "orig": orig_sz,
                    "comp": csz,
                    "tc": tc,
                    "td": td_s,
                }

    out_json = Path("/home/antigravity/helixz/bench/sota_results.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved JSON results to {out_json}", flush=True)

    # Aggregate over subsets
    all10 = [f.name for f in files if f.name[:2].isdigit()]
    real8 = [f.name for f in files if f.name[:2] in ("01", "02", "03", "04", "05", "06", "07", "08")]
    short6 = [f.name for f in files if f.name[:2] in ("01", "02", "03", "06", "07", "08")]
    long2 = [f.name for f in files if f.name[:2] in ("04", "05")]

    for label, subset in [("6 REAL ILLUMINA DATASETS (87.1 MB)", short6),
                          ("2 REAL LONG-READ DATASETS (ONT + PacBio HiFi, 30.0 MB)", long2),
                          ("ALL 8 REAL ENA DATASETS (117.1 MB)", real8),
                          ("ALL 10 CORPUS DATASETS incl. Edge+CRLF (118.2 MB)", all10)]:
        print(f"\n================ {label} ================", flush=True)
        print(f"{'Tool':<14} {'Exact':>7} {'Total Comp':>12} {'Ratio':>8} {'Factor':>7} {'C MB/s':>8} {'D MB/s':>8}", flush=True)
        for t in tools:
            tn = t["name"]
            passed = [results[fn][tn] for fn in subset if results[fn][tn].get("ok")]
            if len(passed) == len(subset):
                tot_o = sum(r["orig"] for r in passed)
                tot_c = sum(r["comp"] for r in passed)
                tot_tc = sum(r["tc"] for r in passed)
                tot_td = sum(r["td"] for r in passed)
                mb = tot_o / (1024 * 1024)
                exact_n = sum(1 for r in passed if r["exact"])
                pstr = f"{exact_n}/{len(subset)}" + ("*" if exact_n < len(subset) else "")
                print(
                    f"{tn:<14} {pstr:>7} {tot_c:>12,} {tot_c/tot_o*100:>7.2f}% {tot_o/tot_c:>6.2f}x "
                    f"{mb/tot_tc:>8.1f} {mb/tot_td:>8.1f}",
                    flush=True,
                )
            else:
                print(f"{tn:<14} {len(passed):>2}/{len(subset):<4} {'(incomplete)':>12}", flush=True)


if __name__ == "__main__":
    main()
