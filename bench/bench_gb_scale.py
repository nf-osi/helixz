#!/usr/bin/env python3
"""
Extensive GB-scale benchmark & integrity verification suite for HelixZ.
Tests 6 real ~1 GiB multi-platform FASTQ files (~6 GiB total) across:
  - Lossless baselines: pigz -6 (fastq.gz), zstd -3 (fastq.zst)
  - HelixZ Lossless: -1 (fast), -2 (default), -2 -r <ref> (pangenome/ref lossless)
  - HelixZ Biologically-Lossless: --bio and --bio-max (ref-free & -r <ref>)
Verifies:
  - 100% streaming SHA-256 byte-for-byte identity for ALL lossless modes
  - 100% streaming 256-bit DNA multiset identity + valid FASTQ structure for ALL bio modes
  - Kernel-measured Peak RSS (MB) via os.wait4() ru_maxrss on every compress & decompress run
  - Multi-GB (6 GiB) single-file O(1) memory scalability test
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELIXZ = str(ROOT / "helixz")
DATA_DIR = Path("/tmp/gb_testdata")
WORK_DIR = Path("/tmp/gb_bench_work")
REF_K12 = str(ROOT / "experiments/refs/ecoli_K12_MG1655.fa")
REF_BL21 = str(ROOT / "experiments/refs/ecoli_BL21.fa")
REF_PAN4 = ",".join([
    str(ROOT / "experiments/refs/ecoli_K12_MG1655.fa"),
    str(ROOT / "experiments/refs/ecoli_BL21.fa"),
    str(ROOT / "experiments/refs/ecoli_CFT073.fa"),
    str(ROOT / "experiments/refs/ecoli_O157_Sakai.fa"),
])

DATASETS = [
    ("gb01_illumina_wgs_ERR022075_1gb.fastq",  "Illumina GAIIx WGS (E.coli, 40-Q)",      REF_K12,  REF_BL21),
    ("gb02_novaseq_DRR1089230_1gb.fastq",      "Illumina NovaSeq WGS (E.coli, 4-bin)",   REF_K12,  None),
    ("gb03_human_rnaseq_DRR015204_1gb.fastq",  "Human HiSeq 2500 RNA-Seq",               None,     None),
    ("gb04_ont_minion_DRR1077572_1gb.fastq",   "Oxford Nanopore MinION (E.coli, 50-Q)",  REF_K12,  None),
    ("gb05_pacbio_hifi_SRR23036722_1gb.fastq", "PacBio Sequel II HiFi (E.coli, 92-Q)",   REF_K12,  REF_BL21),
    ("gb06_human_wgs_DRR016833_1gb.fastq",     "Human HiSeq 2500 WGS",                   None,     None),
]


def run_measured(cmd, stdout_path=None):
    """Run command, returning (elapsed_s, peak_rss_mb, exit_code)."""
    t0 = time.perf_counter()
    if stdout_path is not None:
        fout = open(stdout_path, "wb")
        p = subprocess.Popen(cmd, stdout=fout, stderr=subprocess.PIPE)
    else:
        fout = None
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, rusage = os.wait4(p.pid, 0)
    elapsed = time.perf_counter() - t0
    stderr_txt = p.stderr.read().decode(errors="replace")
    p.stderr.close()
    if fout is not None:
        fout.close()
    code = os.waitstatus_to_exitcode(status)
    # On Linux ru_maxrss is in KiB
    rss_mb = rusage.ru_maxrss / 1024.0
    if code != 0:
        raise RuntimeError(f"Command failed ({code}): {' '.join(cmd)}\n{stderr_txt}")
    return elapsed, rss_mb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def dna_multiset_fingerprint(path: Path, check_canonical_hdr: bool = False):
    """
    O(1)-RAM exact multiset fingerprint of all DNA sequences in a FASTQ file.
    Returns (read_count, total_bases, sum_mod_256, xor_256).
    Also asserts valid 4-line FASTQ structure and len(seq)==len(qual) on every read.
    """
    MOD = 1 << 256
    reads = 0
    bases = 0
    s_mod = 0
    x_256 = 0
    with open(path, "rb", buffering=4 * 1024 * 1024) as f:
        while True:
            l1 = f.readline()
            if not l1:
                break
            l2 = f.readline()
            l3 = f.readline()
            l4 = f.readline()
            if not l4:
                raise AssertionError(f"Truncated FASTQ record at read {reads+1} in {path}")
            if not l1.startswith(b"@") or not l3.startswith(b"+"):
                raise AssertionError(f"Invalid FASTQ prefix at read {reads+1} in {path}")
            seq = l2.rstrip(b"\r\n")
            qual = l4.rstrip(b"\r\n")
            if len(seq) != len(qual):
                raise AssertionError(f"Seq/Qual len mismatch at read {reads+1}: {len(seq)} vs {len(qual)}")
            reads += 1
            if check_canonical_hdr:
                expected_h = f"@{reads}".encode()
                if l1.rstrip(b"\r\n") != expected_h:
                    raise AssertionError(f"Canonical hdr mismatch at read {reads}: got {l1[:32]!r}")
            bases += len(seq)
            hv = int.from_bytes(hashlib.blake2b(seq, digest_size=32).digest(), "little")
            s_mod = (s_mod + hv) % MOD
            x_256 ^= hv
    return (reads, bases, s_mod, x_256)


def run_concat_6gb_test(threads: int):
    """Concatenate all 6 GB-scale datasets into a single ~6 GiB FASTQ and prove O(1) bounded Peak RSS + exact SHA-256."""
    files = [DATA_DIR / d[0] for d in DATASETS if (DATA_DIR / d[0]).exists() and (DATA_DIR / d[0]).stat().st_size > 100_000_000]
    if len(files) < 2:
        print("Need at least 2 GB-scale files for multi-GB concat test.", flush=True)
        return None
    cat_fq = WORK_DIR / "combined_6gb.fastq"
    hxz_path = WORK_DIR / "combined_6gb.hxz"
    dec_fq = WORK_DIR / "combined_6gb.dec.fastq"

    print("\n" + "=" * 118, flush=True)
    print(f"MULTI-GB SINGLE-FILE SCALABILITY STRESS TEST ({len(files)} platforms concatenated into 1 file)", flush=True)
    print("=" * 118, flush=True)

    # Concatenate while computing streaming SHA-256 on the fly
    h = hashlib.sha256()
    total_bytes = 0
    with open(cat_fq, "wb", buffering=4 * 1024 * 1024) as fout:
        for fp in files:
            with open(fp, "rb") as fin:
                while True:
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
                    h.update(buf)
                    total_bytes += len(buf)
    orig_sha = h.hexdigest()
    raw_mb = total_bytes / (1024 * 1024)
    print(f"    Created {cat_fq.name}: {total_bytes:,} B ({total_bytes/1073741824:.2f} GiB), sha256={orig_sha[:16]}...", flush=True)

    res = []
    for mode_name, flags in [("HelixZ -1 (fast lossless)", ["-1"])]:
        tc, rc = run_measured([HELIXZ, "c", "-t", str(threads)] + flags + [str(cat_fq), str(hxz_path)])
        csz = hxz_path.stat().st_size
        td, rd = run_measured([HELIXZ, "d", "-t", str(threads), str(hxz_path), str(dec_fq)])
        dec_sha = sha256_file(dec_fq)
        assert dec_sha == orig_sha, f"6GB CONCAT SHA-256 MISMATCH on {mode_name}!"
        ratio = 100.0 * csz / total_bytes
        factor = total_bytes / csz
        print(
            f"    {mode_name:<28} {csz/(1024*1024):>10.2f} MB  {ratio:>6.2f}% ({factor:>5.2f}x)  "
            f"C={raw_mb/tc:>5.1f} MB/s  D={raw_mb/td:>5.1f} MB/s  C_RSS={rc:>5.0f} MB  D_RSS={rd:>5.0f} MB  SHA256-EXACT",
            flush=True,
        )
        res.append({
            "file": f"combined_{len(files)}files_{total_bytes/1073741824:.2f}GiB",
            "raw_bytes": total_bytes, "mode": mode_name, "comp_bytes": csz,
            "ratio_pct": round(ratio, 3), "factor": round(factor, 3),
            "c_mbs": round(raw_mb / tc, 2), "d_mbs": round(raw_mb / td, 2),
            "c_rss_mb": round(rc, 1), "d_rss_mb": round(rd, 1), "integrity": "SHA256-EXACT",
        })
        hxz_path.unlink(missing_ok=True)
        dec_fq.unlink(missing_ok=True)

    cat_fq.unlink(missing_ok=True)
    return res


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    threads = 2
    args = sys.argv[1:]
    only_concat = "--only-concat" in args
    do_concat = ("--concat-6gb" in args) or only_concat
    filt = [a for a in args if not a.startswith("--")]

    out_json = ROOT / "bench/gb_scale_results.json"
    results = []
    if out_json.exists():
        try:
            results = json.loads(out_json.read_text())
        except Exception:
            results = []
    done_keys = {(r["file"], r["mode"]) for r in results}

    if not only_concat:
        print("=" * 118, flush=True)
        print(f"HELIXZ GB-SCALE BENCHMARK & INTEGRITY SUITE (threads={threads}, block=64MB, streaming O(1)-RAM I/O)", flush=True)
        print("=" * 118, flush=True)

        for fname, label, ref_match, ref_div in DATASETS:
            if filt and not any(fname.startswith(p) for p in filt):
                continue
            fpath = DATA_DIR / fname
            if not fpath.exists() or fpath.stat().st_size < 100_000_000:
                print(f"SKIP {fname}: missing or too small", flush=True)
                continue

            raw_bytes = fpath.stat().st_size
            raw_mb = raw_bytes / (1024 * 1024)
            print(f"\n>>> {fname} | {label} | {raw_bytes:,} B ({raw_bytes/1073741824:.2f} GiB)", flush=True)

            t_h = time.perf_counter()
            orig_sha = sha256_file(fpath)
            orig_dna_fp = dna_multiset_fingerprint(fpath, check_canonical_hdr=False)
            print(f"    Orig verified: {orig_dna_fp[0]:,} reads, {orig_dna_fp[1]:,} bp, sha256={orig_sha[:16]}... ({time.perf_counter()-t_h:.1f}s)", flush=True)

            header = f"    {'Mode':<28} {'Comp (MB)':>10} {'Ratio':>7} {'Factor':>7} {'C MB/s':>8} {'D MB/s':>8} {'C RSS':>8} {'D RSS':>8} {'Integrity':>14}"
            print(header, flush=True)
            print("    " + "-" * 106, flush=True)

            def record_row(mode_name, comp_bytes, tc, td, rss_c, rss_d, integrity):
                ratio = 100.0 * comp_bytes / raw_bytes
                factor = raw_bytes / comp_bytes
                cmbs = raw_mb / tc
                dmbs = raw_mb / td
                print(
                    f"    {mode_name:<28} {comp_bytes/(1024*1024):>10.2f} {ratio:>6.2f}% {factor:>6.2f}x "
                    f"{cmbs:>8.1f} {dmbs:>8.1f} {rss_c:>6.0f}MB {rss_d:>6.0f}MB {integrity:>14}",
                    flush=True,
                )
                results.append({
                    "file": fname, "label": label, "raw_bytes": raw_bytes,
                    "reads": orig_dna_fp[0], "bases": orig_dna_fp[1],
                    "mode": mode_name, "comp_bytes": comp_bytes,
                    "ratio_pct": round(ratio, 3), "factor": round(factor, 3),
                    "c_mbs": round(cmbs, 2), "d_mbs": round(dmbs, 2),
                    "c_rss_mb": round(rss_c, 1), "d_rss_mb": round(rss_d, 1),
                    "integrity": integrity,
                })
                done_keys.add((fname, mode_name))
                out_json.write_text(json.dumps(results, indent=2))

            dec_path = WORK_DIR / "tmp.dec.fq"

            if (fname, "pigz -6 (.fastq.gz)") not in done_keys:
                gz_path = WORK_DIR / "tmp.fq.gz"
                tc, rc = run_measured(["pigz", "-6", "-p", str(threads), "-c", str(fpath)], stdout_path=gz_path)
                csz = gz_path.stat().st_size
                td, rd = run_measured(["pigz", "-d", "-p", str(threads), "-c", str(gz_path)], stdout_path=dec_path)
                assert sha256_file(dec_path) == orig_sha, "pigz SHA-256 mismatch!"
                record_row("pigz -6 (.fastq.gz)", csz, tc, td, rc, rd, "SHA256-EXACT")
                gz_path.unlink(missing_ok=True); dec_path.unlink(missing_ok=True)

            if (fname, "zstd -3 (.fastq.zst)") not in done_keys:
                zst_path = WORK_DIR / "tmp.fq.zst"
                tc, rc = run_measured(["zstd", "-3", f"-T{threads}", "-q", "-f", str(fpath), "-o", str(zst_path)])
                csz = zst_path.stat().st_size
                td, rd = run_measured(["zstd", "-d", f"-T{threads}", "-q", "-f", str(zst_path), "-o", str(dec_path)])
                assert sha256_file(dec_path) == orig_sha, "zstd SHA-256 mismatch!"
                record_row("zstd -3 (.fastq.zst)", csz, tc, td, rc, rd, "SHA256-EXACT")
                zst_path.unlink(missing_ok=True); dec_path.unlink(missing_ok=True)

            def run_hxz(mode_name, c_flags, d_flags, is_lossless=True, check_canon=False):
                if (fname, mode_name) in done_keys:
                    return
                hxz_path = WORK_DIR / "tmp.hxz"
                tc, rc = run_measured([HELIXZ, "c", "-t", str(threads)] + c_flags + [str(fpath), str(hxz_path)])
                csz = hxz_path.stat().st_size
                td, rd = run_measured([HELIXZ, "d", "-t", str(threads)] + d_flags + [str(hxz_path), str(dec_path)])
                if is_lossless:
                    dec_sha = sha256_file(dec_path)
                    assert dec_sha == orig_sha, f"LOSSLESS SHA-256 MISMATCH on {fname} {mode_name}!"
                    integ = "SHA256-EXACT"
                else:
                    dec_fp = dna_multiset_fingerprint(dec_path, check_canonical_hdr=check_canon)
                    assert dec_fp == orig_dna_fp, f"DNA MULTISET MISMATCH on {fname} {mode_name}!"
                    integ = "DNA-BIT-EXACT"
                record_row(mode_name, csz, tc, td, rc, rd, integ)
                hxz_path.unlink(missing_ok=True); dec_path.unlink(missing_ok=True)

            run_hxz("HelixZ -1 (fast lossless)", ["-1"], [], is_lossless=True)
            run_hxz("HelixZ -2 (default lossless)", ["-2"], [], is_lossless=True)

            if ref_match is not None:
                run_hxz("HelixZ -2 -r K12 (lossless)", ["-2", "-r", ref_match], ["-r", ref_match], is_lossless=True)
                run_hxz("HelixZ -2 -r K12 --bio", ["-2", "-r", ref_match, "--bio"], ["-r", ref_match], is_lossless=False, check_canon=True)
                run_hxz("HelixZ -2 -r K12 --bio-max", ["-2", "-r", ref_match, "--bio-max"], ["-r", ref_match], is_lossless=False, check_canon=True)

            if ref_div is not None:
                run_hxz("HelixZ -2 -r Pan4 (lossless)", ["-2", "-r", REF_PAN4], ["-r", REF_PAN4], is_lossless=True)

            if ref_match is None:
                run_hxz("HelixZ -2 --bio (ref-free)", ["-2", "--bio"], [], is_lossless=False, check_canon=True)

    if do_concat:
        cres = run_concat_6gb_test(threads)
        if cres:
            results = [r for r in results if not str(r.get("file", "")).startswith("combined_")]
            results.extend(cres)
            out_json.write_text(json.dumps(results, indent=2))

    print(f"\nSaved GB-scale results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

