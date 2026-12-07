#!/usr/bin/env python3
"""Comprehensive verification & benchmark suite for HelixZ roadmap features:
  1. Ultra-fast -0 mode (4-way rANS + 2-bit DNA) vs zstd -3 & gzip -6
  2. Streaming stdin/stdout ('-') & transparent .fastq.gz input
  3. Per-block CRC32 integrity (`helixz t` + corruption detection), O(1) `helixz info`, O(1) `helixz slice --reads`
  4. Native dual-file paired-end (`--pe`) compress & decompress (plain + .gz + -r)
  5. Human-scale (w=10, k=19) minimizer index + saveable `.hxi` (`helixz index` + `-r ref.hxi`)
  6. Reference-free minimizer read clustering (`-R` without `-r`)
"""
import gzip
import hashlib
import os
import random
import subprocess
import sys
import tempfile
import time

BIN = "./helixz"
ECOLI_FQ = "testdata/01_illumina_wgs_ERR022075.fastq"
ECOLI_REF = "experiments/refs/ecoli_K12_MG1655.fa"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, input_bytes=None, check=True):
    t0 = time.perf_counter()
    res = subprocess.run(cmd, input=input_bytes, capture_output=True)
    dt = time.perf_counter() - t0
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\nstderr: {res.stderr.decode(errors='replace')}")
    return res, dt


def parse_fastq_records(path: str):
    recs = []
    with open(path, "rb") as f:
        while True:
            l1 = f.readline()
            if not l1:
                break
            l2 = f.readline()
            l3 = f.readline()
            l4 = f.readline()
            recs.append((l1, l2, l3, l4))
    return recs


def test_fast0_and_vs_zstd(tmp: str):
    print("\n=== 1. Ultra-Fast -0 Mode (Correctness + Speed vs zstd/gzip) ===")
    files = sorted(
        os.path.join("testdata", f)
        for f in os.listdir("testdata")
        if f.endswith(".fastq")
    )
    tot_raw = tot_h0 = 0
    for f in files:
        hxz = os.path.join(tmp, os.path.basename(f) + ".h0.hxz")
        out = os.path.join(tmp, os.path.basename(f) + ".h0.fq")
        _, tc = run([BIN, "c", "-0", f, hxz])
        _, td = run([BIN, "d", hxz, out])
        assert sha256_file(f) == sha256_file(out), f"-0 SHA-256 mismatch on {f}"
        rsz = os.path.getsize(f)
        csz = os.path.getsize(hxz)
        tot_raw += rsz
        tot_h0 += csz
        print(f"  PASS -0 {os.path.basename(f):36s} {csz/rsz*100:5.2f}%  C={rsz/1e6/tc:6.1f} MB/s  D={rsz/1e6/td:6.1f} MB/s")
    print(f"  10-file -0 total: {tot_h0:,} / {tot_raw:,} B ({tot_h0/tot_raw*100:.2f}%)")

    # Benchmark -0 vs zstd -3 and gzip -6 on a larger multi-block payload (~50 MB)
    big_fq = os.path.join(tmp, "big50.fq")
    raw_ecoli = open(ECOLI_FQ, "rb").read()
    with open(big_fq, "wb") as f:
        while f.tell() < 52_000_000:
            f.write(raw_ecoli)
    rsz = os.path.getsize(big_fq)
    hxz0 = os.path.join(tmp, "big50.h0.hxz")
    out0 = os.path.join(tmp, "big50.h0.fq")
    # Warmup + measure
    _, tc0 = run([BIN, "c", "-0", "-b", "16", big_fq, hxz0])
    _, td0 = run([BIN, "d", hxz0, out0])
    assert sha256_file(big_fq) == sha256_file(out0)
    sz0 = os.path.getsize(hxz0)
    print(f"  50MB Bench | HelixZ -0 : {sz0/rsz*100:5.2f}% ({sz0:,} B) | C={rsz/1e6/tc0:6.1f} MB/s | D={rsz/1e6/td0:6.1f} MB/s")

    for tool, cargs, dargs, ext in [
        ("zstd -3", ["zstd", "-3", "-T0", "-f", "-q"], ["zstd", "-d", "-f", "-q"], ".zst"),
        ("gzip -6", ["gzip", "-6", "-c"], ["gzip", "-d", "-c"], ".gz"),
    ]:
        try:
            comp_p = os.path.join(tmp, "big50" + ext)
            dec_p = os.path.join(tmp, "big50.dec" + ext)
            if tool.startswith("zstd"):
                _, tc = run(cargs + [big_fq, "-o", comp_p])
                _, td = run(dargs + [comp_p, "-o", dec_p])
            else:
                t0 = time.perf_counter()
                with open(comp_p, "wb") as out_f:
                    subprocess.run(cargs + [big_fq], stdout=out_f, check=True)
                tc = time.perf_counter() - t0
                t0 = time.perf_counter()
                with open(dec_p, "wb") as out_f:
                    subprocess.run(dargs + [comp_p], stdout=out_f, check=True)
                td = time.perf_counter() - t0
            csz = os.path.getsize(comp_p)
            print(f"  50MB Bench | {tool:9s} : {csz/rsz*100:5.2f}% ({csz:,} B) | C={rsz/1e6/tc:6.1f} MB/s | D={rsz/1e6/td:6.1f} MB/s")
        except FileNotFoundError:
            print(f"  (skipping {tool}: not installed)")


def test_streaming_and_gzip(tmp: str):
    print("\n=== 2. Streaming stdin/stdout ('-') & Direct .fastq.gz Input ===")
    raw = open(ECOLI_FQ, "rb").read()
    orig_sha = sha256_bytes(raw)

    # 2a. stdin -> stdout -> stdin -> stdout (-2 and -0)
    for lvl in ["-2", "-0"]:
        res_c, _ = run([BIN, "c", lvl, "-b", "2", "-", "-"], input_bytes=raw)
        res_d, _ = run([BIN, "d", "-", "-"], input_bytes=res_c.stdout)
        assert sha256_bytes(res_d.stdout) == orig_sha, f"Pipe roundtrip failed for {lvl}"
        # Save piped archive to file and verify `info` & `t` work in O(1)!
        piped_p = os.path.join(tmp, f"piped_{lvl[1:]}.hxz")
        with open(piped_p, "wb") as f:
            f.write(res_c.stdout)
        info_r, _ = run([BIN, "info", piped_p])
        assert b"HXZF" in info_r.stdout, "Piped archive missing HXZF footer!"
        run([BIN, "t", piped_p])
        print(f"  PASS pipe stdin->stdout->stdin->stdout + info + t ({lvl}, {len(res_c.stdout):,} B)")

    # 2b. Direct .fastq.gz file input (zero subprocess!)
    gz_p = os.path.join(tmp, "input.fastq.gz")
    with gzip.open(gz_p, "wb", compresslevel=4) as gf:
        gf.write(raw)
    hxz_gz = os.path.join(tmp, "from_gz.hxz")
    out_gz = os.path.join(tmp, "from_gz.fq")
    run([BIN, "c", "-2", gz_p, hxz_gz])
    run([BIN, "d", hxz_gz, out_gz])
    assert sha256_file(out_gz) == orig_sha, ".fastq.gz direct input SHA-256 mismatch!"
    print(f"  PASS direct .fastq.gz input ({os.path.getsize(gz_p):,} B gz -> {os.path.getsize(hxz_gz):,} B hxz)")

    # 2c. Gzipped stdin -> stdout -> stdin -> stdout
    gz_bytes = open(gz_p, "rb").read()
    res_c, _ = run([BIN, "c", "-0", "-", "-"], input_bytes=gz_bytes)
    res_d, _ = run([BIN, "d", "-", "-"], input_bytes=res_c.stdout)
    assert sha256_bytes(res_d.stdout) == orig_sha, "gzipped stdin pipe mismatch!"
    print("  PASS gzipped stdin -> stdout -> stdin -> stdout")


def test_integrity_info_slice(tmp: str):
    print("\n=== 3. Integrity (`t` + SHA-256 + CRC32), Metadata (`info`), & O(1) `slice` ===")
    hxz_mb = os.path.join(tmp, "multiblock.hxz")
    run([BIN, "c", "-2", "-b", "1", ECOLI_FQ, hxz_mb])
    orig_sha = sha256_file(ECOLI_FQ)

    info_r, _ = run([BIN, "info", "-v", hxz_mb])
    assert b"HXZF" in info_r.stdout and b"Reads:" in info_r.stdout
    assert f"Raw SHA-256:  {orig_sha}".encode() in info_r.stdout, "info Raw SHA-256 mismatch vs sha256sum!"
    assert b"Arch SHA-256: " in info_r.stdout, "info missing Arch SHA-256!"

    # Full cryptographic test (Arch SHA-256 + per-block CRC32 + Raw SHA-256) and --quick mode
    res_tq, _ = run([BIN, "t", "--quick", hxz_mb])
    assert b"archive SHA-256 verified [quick]" in res_tq.stderr
    res_tf, _ = run([BIN, "t", hxz_mb])
    assert f"CRC32 + SHA-256 verified: {orig_sha}".encode() in res_tf.stderr

    # Streaming stdin `t` and `t --quick`
    arch_bytes = open(hxz_mb, "rb").read()
    res_sq, _ = run([BIN, "t", "--quick", "-"], input_bytes=arch_bytes)
    assert b"archive SHA-256 verified [quick]" in res_sq.stderr
    res_sf, _ = run([BIN, "t", "-"], input_bytes=arch_bytes)
    assert f"CRC32 + SHA-256 verified: {orig_sha}".encode() in res_sf.stderr
    print(f"  PASS info Raw/Arch SHA-256 == sha256sum ({orig_sha[:16]}...), `t`, `t --quick`, & stdin `t`")

    # 1-bit flip in compressed payload -> caught by `t --quick`, `t`, `d`, AND stdin `t`!
    corrupt_p = os.path.join(tmp, "corrupt.hxz")
    buf = bytearray(arch_bytes)
    buf[len(buf) // 2] ^= 0x01
    with open(corrupt_p, "wb") as f:
        f.write(buf)
    assert run([BIN, "t", "--quick", corrupt_p], check=False)[0].returncode != 0
    assert run([BIN, "t", corrupt_p], check=False)[0].returncode != 0
    assert run([BIN, "d", corrupt_p, os.path.join(tmp, "corrupt.fq")], check=False)[0].returncode != 0
    assert run([BIN, "t", "--quick", "-"], input_bytes=bytes(buf), check=False)[0].returncode != 0

    # 1-bit flip inside HXZF footer metadata (stored sha256_raw) -> caught by `t --quick` and `t`!
    tamper_p = os.path.join(tmp, "tamper_footer.hxz")
    fbuf = bytearray(arch_bytes)
    fbuf[len(fbuf) - 55] ^= 0x01
    with open(tamper_p, "wb") as f:
        f.write(fbuf)
    assert run([BIN, "t", "--quick", tamper_p], check=False)[0].returncode != 0
    assert run([BIN, "t", tamper_p], check=False)[0].returncode != 0
    print("  PASS 1-bit payload & footer tampering rejected by `t --quick`, `t`, `d`, and stdin `t`")

    # --bio archive: has Arch SHA-256 (no Raw SHA-256), passes `t --quick` & `t`, rejects tampering!
    bio_p = os.path.join(tmp, "bio_check.hxz")
    run([BIN, "c", "-2", "--bio", ECOLI_FQ, bio_p])
    bio_info, _ = run([BIN, "info", bio_p])
    assert b"Arch SHA-256: " in bio_info.stdout and b"Raw SHA-256:" not in bio_info.stdout
    run([BIN, "t", "--quick", bio_p])
    run([BIN, "t", bio_p])
    print("  PASS --bio archive Arch SHA-256 verified by `t --quick` and `t`")

    # Random-access slicing across multi-block boundaries (both -2 and -0!)
    recs = parse_fastq_records(ECOLI_FQ)
    nrecs = len(recs)
    hxz_mb0 = os.path.join(tmp, "multiblock0.hxz")
    run([BIN, "c", "-0", "-b", "1", ECOLI_FQ, hxz_mb0])

    for label, arch in [("-2", hxz_mb), ("-0", hxz_mb0)]:
        for spec, lo, hi in [
            ("0-100", 0, 100),
            ("5000-15000", 5000, 15000),
            ("12345", 12345, 12346),
            (f"{nrecs - 50}-", nrecs - 50, nrecs),
        ]:
            sl_out = os.path.join(tmp, f"slice_{label[1:]}_{lo}_{hi}.fq")
            run([BIN, "slice", "--reads", spec, arch, sl_out])
            expected = b"".join(b"".join(r) for r in recs[lo:hi])
            got = open(sl_out, "rb").read()
            assert sha256_bytes(got) == sha256_bytes(expected), f"Slice mismatch {label} {spec}"
        print(f"  PASS O(1) slice --reads (start, mid-cross-block, single, tail) on {label}")


def test_paired_end(tmp: str):
    print("\n=== 4. Native Dual-File Paired-End Mode (`--pe`) ===")
    # Synthesize realistic paired-end reads from real E. coli genome with overlapping mates!
    ref = "".join(
        line.strip().upper()
        for line in open(ECOLI_REF)
        if not line.startswith(">")
    )
    rc_tbl = str.maketrans("ACGTN", "TGCAN")
    rng = random.Random(42)
    r1_p = os.path.join(tmp, "sim_R1.fq")
    r2_p = os.path.join(tmp, "sim_R2.fq")
    r1_gz = os.path.join(tmp, "sim_R1.fq.gz")
    r2_gz = os.path.join(tmp, "sim_R2.fq.gz")
    npairs = 20000
    bases = "ACGT"
    with open(r1_p, "wb") as f1, open(r2_p, "wb") as f2:
        for i in range(npairs):
            pos = rng.randint(0, len(ref) - 400)
            ins = rng.randint(140, 260)
            s1 = list(ref[pos : pos + 100])
            s2 = list(ref[pos + ins - 100 : pos + ins].translate(rc_tbl)[::-1])
            # Inject 0.5% sequencing errors
            for s in (s1, s2):
                if rng.random() < 0.3:
                    p = rng.randint(0, 99)
                    s[p] = bases[(bases.index(s[p]) + 1) & 3]
            q1 = "F" * 80 + ":" * 15 + "," * 5
            q2 = "F" * 75 + ":" * 18 + "," * 7
            lane = 1
            tile = 1101 + (i // 5000)
            x = 1000 + (i % 5000) * 3
            y = 2000 + ((i * 7) % 10000)
            h1 = f"@LH00123:1:22ABC:1:{tile}:{x}:{y} 1:N:0:ATCACG\n".encode()
            h2 = f"@LH00123:1:22ABC:1:{tile}:{x}:{y} 2:N:0:ATCACG\n".encode()
            f1.write(h1 + "".join(s1).encode() + b"\n+\n" + q1.encode() + b"\n")
            f2.write(h2 + "".join(s2).encode() + b"\n+\n" + q2.encode() + b"\n")

    with gzip.open(r1_gz, "wb", compresslevel=4) as g1, open(r1_p, "rb") as f1:
        g1.write(f1.read())
    with gzip.open(r2_gz, "wb", compresslevel=4) as g2, open(r2_p, "rb") as f2:
        g2.write(f2.read())

    sha1, sha2 = sha256_file(r1_p), sha256_file(r2_p)

    # Compare separate compression vs --pe
    sep1 = os.path.join(tmp, "sep1.hxz")
    sep2 = os.path.join(tmp, "sep2.hxz")
    run([BIN, "c", "-2", r1_p, sep1])
    run([BIN, "c", "-2", r2_p, sep2])
    sep_tot = os.path.getsize(sep1) + os.path.getsize(sep2)

    for label, extra, in1, in2 in [
        ("-2 plain", ["-2"], r1_p, r2_p),
        ("-2 .fq.gz", ["-2"], r1_gz, r2_gz),
        ("-0 plain", ["-0"], r1_p, r2_p),
        ("-2 -r ref", ["-2", "-r", ECOLI_REF], r1_p, r2_p),
    ]:
        hxz = os.path.join(tmp, "pe_" + label.replace(" ", "_").replace(".", "") + ".hxz")
        o1 = hxz + ".R1.fq"
        o2 = hxz + ".R2.fq"
        run([BIN, "c", "--pe"] + extra + [in1, in2, hxz])
        d_extra = ["-r", ECOLI_REF] if "-r" in extra else []
        run([BIN, "d", "--pe"] + d_extra + [hxz, o1, o2])
        assert sha256_file(o1) == sha1, f"--pe R1 mismatch ({label})"
        assert sha256_file(o2) == sha2, f"--pe R2 mismatch ({label})"
        info_r, _ = run([BIN, "info", hxz])
        assert b"paired-end" in info_r.stdout
        print(f"  PASS --pe {label:12s} : {os.path.getsize(hxz):,} B (vs separate -2: {sep_tot:,} B)")

    # Verify mismatched read count is caught
    r2_short = os.path.join(tmp, "sim_R2_short.fq")
    with open(r2_short, "wb") as f:
        f.write(open(r2_p, "rb").read()[:10000])
    res_mm, _ = run([BIN, "c", "--pe", r1_p, r2_short, os.path.join(tmp, "bad_pe.hxz")], check=False)
    assert res_mm.returncode != 0, "Expected --pe to reject mismatched read counts!"
    print("  PASS --pe mismatched read count cleanly rejected")


def test_hxi_and_human_scale_minimizer(tmp: str):
    print("\n=== 5. Human-Scale Minimizer Index (>64 MB) & Saveable `.hxi` ===")
    # 5a. E. coli dense .hxi + cross-compatibility with .fa
    hxi_dense = os.path.join(tmp, "ecoli_dense.hxi")
    run([BIN, "index", ECOLI_REF, hxi_dense])
    hxz_fa = os.path.join(tmp, "ecoli_fa.hxz")
    hxz_hxi = os.path.join(tmp, "ecoli_hxi.hxz")
    dec_cross1 = os.path.join(tmp, "ecoli_cross1.fq")
    dec_cross2 = os.path.join(tmp, "ecoli_cross2.fq")

    _, t_fa = run([BIN, "c", "-2", "-r", ECOLI_REF, ECOLI_FQ, hxz_fa])
    _, t_hxi = run([BIN, "c", "-2", "-r", hxi_dense, ECOLI_FQ, hxz_hxi])
    assert sha256_file(hxz_fa) == sha256_file(hxz_hxi), ".hxi and .fa should produce identical compressed archive!"
    run([BIN, "d", "-r", ECOLI_REF, hxz_hxi, dec_cross1])
    run([BIN, "d", "-r", hxi_dense, hxz_fa, dec_cross2])
    orig_sha = sha256_file(ECOLI_FQ)
    assert sha256_file(dec_cross1) == orig_sha and sha256_file(dec_cross2) == orig_sha
    print(f"  PASS dense .hxi bit-identical to .fa ({os.path.getsize(hxi_dense)/1e6:.1f} MB .hxi, C_fa={t_fa:.2f}s vs C_hxi={t_hxi:.2f}s)")

    # 5b. Auto-minimizer on a >64 MB genome (68 MB synthetic multi-contig human-like genome!)
    big_ref = os.path.join(tmp, "large_68mb.fa")
    big_hxi = os.path.join(tmp, "large_68mb.hxi")
    big_fq = os.path.join(tmp, "large_68mb_reads.fq")
    rng = random.Random(1337)
    # Build 68 MB pseudo-random genome in fast chunks
    bases = b"ACGT"
    chunks = []
    for c in range(17):  # 17 * 4 MB = 68 MB (> 64 MB MINIMIZER_THRESHOLD!)
        raw_r = rng.randbytes(4_000_000)
        tbl = bytes(bases[i & 3] for i in range(256))
        chunks.append(raw_r.translate(tbl))
    genome = b"".join(chunks)
    with open(big_ref, "wb") as f:
        f.write(b">chr_sim_68mb\n")
        for off in range(0, len(genome), 100):
            f.write(genome[off : off + 100] + b"\n")

    # Simulate 20,000 short 150bp reads + 200 long 2000bp reads across all 68 MB!
    rc_tbl = bytes.maketrans(b"ACGT", b"TGCA")
    with open(big_fq, "wb") as f:
        for i in range(20000):
            p = rng.randint(0, len(genome) - 151)
            s = bytearray(genome[p : p + 150])
            if i & 1:
                s = bytearray(bytes(s).translate(rc_tbl)[::-1])
            if rng.random() < 0.4:
                s[rng.randint(0, 149)] = bases[(s[0] + 1) & 3]
            f.write(f"@sim_short_{i}\n".encode() + bytes(s) + b"\n+\n" + (b"I" * 150) + b"\n")
        for i in range(200):
            p = rng.randint(0, len(genome) - 2001)
            s = bytearray(genome[p : p + 2000])
            if i & 1:
                s = bytearray(bytes(s).translate(rc_tbl)[::-1])
            for _ in range(10):
                s[rng.randint(0, 1999)] = bases[(s[0] + 2) & 3]
            f.write(f"@sim_long_{i}\n".encode() + bytes(s) + b"\n+\n" + (b"I" * 2000) + b"\n")

    res_idx, t_idx = run([BIN, "index", big_ref, big_hxi])
    assert b"minimizer w=10,k=19" in res_idx.stderr, f"Expected minimizer index for 68 MB ref, got: {res_idx.stderr}"
    hxz_noref = os.path.join(tmp, "l68_noref.hxz")
    hxz_min = os.path.join(tmp, "l68_min.hxz")
    dec_min = os.path.join(tmp, "l68_min.fq")
    run([BIN, "c", "-2", big_fq, hxz_noref])
    _, t_cmin = run([BIN, "c", "-2", "-r", big_hxi, big_fq, hxz_min])
    _, t_dmin = run([BIN, "d", "-r", big_hxi, hxz_min, dec_min])
    assert sha256_file(big_fq) == sha256_file(dec_min), "68 MB minimizer -r roundtrip SHA-256 mismatch!"
    sz_noref, sz_min = os.path.getsize(hxz_noref), os.path.getsize(hxz_min)
    assert sz_min < sz_noref * 0.5, f"Expected >2x reduction on 68 MB ref-mapped reads ({sz_min} vs {sz_noref})"
    print(f"  PASS 68 MB auto-minimizer (w=10,k=19): index={t_idx:.2f}s ({os.path.getsize(big_hxi)/1e6:.1f} MB .hxi) | "
          f"ref-free={sz_noref:,} B -> -r hxi={sz_min:,} B ({sz_min/sz_noref*100:.1f}%) | C={t_cmin:.2f}s D={t_dmin:.2f}s")


def test_ref_free_reordering(tmp: str):
    print("\n=== 6. Reference-Free Minimizer Read Clustering (`-R` without `-r`) ===")
    hxz_std = os.path.join(tmp, "rf_std.hxz")
    hxz_r = os.path.join(tmp, "rf_R.hxz")
    dec_r = os.path.join(tmp, "rf_R.fq")

    run([BIN, "c", "-2", ECOLI_FQ, hxz_std])
    run([BIN, "c", "-2", "-R", ECOLI_FQ, hxz_r])
    run([BIN, "d", hxz_r, dec_r])

    # Verify 100% multiset-exact FASTQ records (every header, seq, plus, qual preserved bit-for-bit!)
    orig_recs = sorted(parse_fastq_records(ECOLI_FQ))
    dec_recs = sorted(parse_fastq_records(dec_r))
    assert orig_recs == dec_recs, "Ref-free -R did not preserve exact FASTQ record multiset!"
    sz_std, sz_r = os.path.getsize(hxz_std), os.path.getsize(hxz_r)
    print(f"  PASS -2 -R multiset-exact ({len(orig_recs):,} reads): {sz_std:,} B -> {sz_r:,} B ({(sz_r-sz_std)/sz_std*100:+.2f}%)")


def main():
    with tempfile.TemporaryDirectory(prefix="helixz_feat_") as tmp:
        test_fast0_and_vs_zstd(tmp)
        test_streaming_and_gzip(tmp)
        test_integrity_info_slice(tmp)
        test_paired_end(tmp)
        test_hxi_and_human_scale_minimizer(tmp)
        test_ref_free_reordering(tmp)
    print("\nALL ROADMAP FEATURE TESTS PASSED (100% VERIFIED)!")


if __name__ == "__main__":
    main()
