#!/usr/bin/env python3
"""Self-contained verification suite for HelixZ CLI file-type naming, gzip FASTQ output,
BAM vs CRAM metadata distinction, and source-file preservation / overwrite safety guards.
"""
import gzip
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

BIN = os.environ.get("HELIXZ_BIN", "./helixz")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_gzip_content(p: str) -> str:
    h = hashlib.sha256()
    with gzip.open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run(cmd, input_bytes=None, check=True):
    res = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {cmd}\n"
            f"stdout: {res.stdout.decode(errors='replace')}\n"
            f"stderr: {res.stderr.decode(errors='replace')}"
        )
    return res


def make_bgzf(raw: bytes) -> bytes:
    """Wrap raw bytes into minimal valid BGZF (RFC 1952 + BC extra subfield + EOF block)."""
    out = bytearray()
    for off in range(0, max(1, len(raw)), 65280):
        chunk = raw[off : off + 65280]
        if not chunk and off > 0:
            break
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        cdata = co.compress(chunk) + co.flush()
        bsize = 18 + len(cdata) + 8 - 1
        hdr = struct.pack(
            "<BBBBIBBHBBHH",
            31, 139, 8, 4, 0, 0, 255, 6, ord("B"), ord("C"), 2, bsize
        )
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        ftr = struct.pack("<II", crc, len(chunk) & 0xFFFFFFFF)
        out.extend(hdr + cdata + ftr)
    # Empty BGZF EOF block
    out.extend(
        b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    )
    return bytes(out)


def make_minimal_bam_raw() -> bytes:
    """Construct a valid uncompressed BAM stream (header + 2 alignments)."""
    sam_hdr = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n"
    buf = bytearray()
    buf.extend(b"BAM\x01")
    buf.extend(struct.pack("<I", len(sam_hdr)))
    buf.extend(sam_hdr)
    buf.extend(struct.pack("<I", 1))  # n_ref = 1
    ref_name = b"chr1\x00"
    buf.extend(struct.pack("<I", len(ref_name)))
    buf.extend(ref_name)
    buf.extend(struct.pack("<I", 1000))

    # Add 2 minimal mapped alignments (10M ACGTACGTAC)
    # BAM seq encoding: A=1, C=2, G=4, T=8
    seq_nibbles = bytes([0x12, 0x48, 0x12, 0x48, 0x12])  # ACGTACGTAC (10 bases)
    qual = bytes([30] * 10)
    cigar = struct.pack("<I", (10 << 4) | 0)  # 10M
    for idx in range(2):
        qname = f"read{idx + 1}\x00".encode()
        pos = 10 + idx * 5
        bin_mq_nl = (4681 << 16) | (60 << 8) | len(qname)
        flag_nc = (0 << 16) | 1
        rec = (
            struct.pack("<iiIIiiii", 0, pos, bin_mq_nl, flag_nc, 10, -1, -1, 0)
            + qname
            + cigar
            + seq_nibbles
            + qual
        )
        buf.extend(struct.pack("<I", len(rec)))
        buf.extend(rec)
    return bytes(buf)


def main():
    with tempfile.TemporaryDirectory(prefix="helixz_cli_safety_") as tmp:
        fq_raw = (
            b"@INST:1:FC:1:1101:1000:2000 1:N:0:ATCACG\n"
            b"ACGTACGTACGTACGTACGTACGTACGTACGT\n+\n"
            b"IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n"
            b"@INST:1:FC:1:1101:1003:2007 1:N:0:ATCACG\n"
            b"TGCATGCATGCATGCATGCATGCATGCATGCA\n+\n"
            b"HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH\n"
            b"@INST:1:FC:1:1101:1006:2014 1:N:0:ATCACG\n"
            b"GGGGCCCCAAAATTTTGGGGCCCCAAAATTTT\n+\n"
            b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\n"
        )
        fq_r2_raw = (
            b"@INST:1:FC:1:1101:1000:2000 2:N:0:ATCACG\n"
            b"TGCATGCATGCATGCATGCATGCATGCATGCA\n+\n"
            b"IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n"
            b"@INST:1:FC:1:1101:1003:2007 2:N:0:ATCACG\n"
            b"ACGTACGTACGTACGTACGTACGTACGTACGT\n+\n"
            b"HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH\n"
            b"@INST:1:FC:1:1101:1006:2014 2:N:0:ATCACG\n"
            b"AAAATTTTGGGGCCCCAAAATTTTGGGGCCCC\n+\n"
            b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\n"
        )
        vcf_raw = (
            b"##fileformat=VCFv4.2\n"
            b"##contig=<ID=chr1,length=1000>\n"
            b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            b"chr1\t10\t.\tA\tG\t99\tPASS\tDP=30\n"
            b"chr1\t50\trs1\tC\tT\t99\tPASS\tDP=45\n"
        )
        bam_raw = make_minimal_bam_raw()
        bam_bgzf = make_bgzf(bam_raw)

        # ------------------------------------------------------------------
        # 1. Auto-generated typed compound extensions on compress
        # ------------------------------------------------------------------
        print("=== 1. Auto-generated compound extensions on compress ===")
        cases = [
            ("sample.fastq", fq_raw, "sample.fastq.hxz", b"Format:       FASTQ\n"),
            ("sample_gz.fastq.gz", gzip.compress(fq_raw), "sample_gz.fastq.hxz", b"Format:       FASTQ\n"),
            ("short.fq", fq_raw, "short.fq.hxz", b"Format:       FASTQ\n"),
            ("short_gz.fq.gz", gzip.compress(fq_raw), "short_gz.fq.hxz", b"Format:       FASTQ\n"),
            ("noext_reads", fq_raw, "noext_reads.fastq.hxz", b"Format:       FASTQ\n"),
            ("variants.vcf", vcf_raw, "variants.vcf.hxz", b"Format:       VCF\n"),
            ("variants_gz.vcf.gz", make_bgzf(vcf_raw), "variants_gz.vcf.hxz", b"Format:       VCF\n"),
            ("noext_vars", vcf_raw, "noext_vars.vcf.hxz", b"Format:       VCF\n"),
            ("aligned.bam", bam_bgzf, "aligned.bam.hxz", b"Format:       BAM\n"),
            ("noext_aln", bam_bgzf, "noext_aln.bam.hxz", b"Format:       BAM\n"),
        ]
        for in_name, payload, exp_out_name, exp_fmt_line in cases:
            in_p = os.path.join(tmp, in_name)
            exp_out_p = os.path.join(tmp, exp_out_name)
            with open(in_p, "wb") as f:
                f.write(payload)
            orig_in_sha = sha256_file(in_p)
            run([BIN, "c", in_p])
            assert os.path.exists(exp_out_p), f"Expected auto-named archive {exp_out_p}"
            assert os.path.exists(in_p) and sha256_file(in_p) == orig_in_sha, f"Source file altered: {in_p}"
            info_r = run([BIN, "info", exp_out_p])
            assert exp_fmt_line in info_r.stdout, f"Unexpected info for {exp_out_name}:\n{info_r.stdout.decode()}"
            print(f"  PASS {in_name:20s} -> {exp_out_name}")

        # Paired-end auto-naming (.pe.fastq.hxz / .pe.fq.hxz)
        pe_r1 = os.path.join(tmp, "study_R1.fastq.gz")
        pe_r2 = os.path.join(tmp, "study_R2.fastq.gz")
        with gzip.open(pe_r1, "wb") as f:
            f.write(fq_raw)
        with gzip.open(pe_r2, "wb") as f:
            f.write(fq_r2_raw)
        run([BIN, "c", "--pe", pe_r1, pe_r2])
        pe_hxz = os.path.join(tmp, "study.pe.fastq.hxz")
        assert os.path.exists(pe_hxz), f"Expected {pe_hxz}"
        pe_info = run([BIN, "info", pe_hxz])
        assert b"Format:       FASTQ (paired-end)\n" in pe_info.stdout, pe_info.stdout.decode()
        print("  PASS study_R1.fastq.gz + study_R2.fastq.gz -> study.pe.fastq.hxz")

        pe2_r1 = os.path.join(tmp, "lane_S1_L001_R1_001.fq.gz")
        pe2_r2 = os.path.join(tmp, "lane_S1_L001_R2_001.fq.gz")
        with gzip.open(pe2_r1, "wb") as f:
            f.write(fq_raw)
        with gzip.open(pe2_r2, "wb") as f:
            f.write(fq_r2_raw)
        run([BIN, "c", "--pe", pe2_r1, pe2_r2])
        pe2_hxz = os.path.join(tmp, "lane_S1_L001_001.pe.fq.hxz")
        assert os.path.exists(pe2_hxz), f"Expected {pe2_hxz}"
        print("  PASS lane_S1_L001_R1_001.fq.gz -> lane_S1_L001_001.pe.fq.hxz")

        # Reference index auto-naming
        ref_fa = os.path.join(tmp, "mini_ref.fa")
        with open(ref_fa, "wb") as f:
            f.write(b">chr1\n" + (b"ACGTACGTAC" * 100) + b"\n")
        run([BIN, "index", ref_fa])
        assert os.path.exists(os.path.join(tmp, "mini_ref.hxi")), "Expected mini_ref.hxi"
        print("  PASS mini_ref.fa -> mini_ref.hxi")

        # ------------------------------------------------------------------
        # 2. Auto-derived decompression names (including renamed .hxz archives!)
        # ------------------------------------------------------------------
        print("\n=== 2. Auto-derived decompression names (compound & renamed .hxz) ===")
        dec_dir = os.path.join(tmp, "dec_auto")
        os.makedirs(dec_dir)

        # Compound names: copy archives into fresh dir and run `helixz d <arch>`
        for arch_src, expected_dec, expected_sha, is_bam in [
            (os.path.join(tmp, "sample.fastq.hxz"), "sample.fastq", sha256_bytes(fq_raw), False),
            (os.path.join(tmp, "short.fq.hxz"), "short.fq", sha256_bytes(fq_raw), False),
            (os.path.join(tmp, "variants.vcf.hxz"), "variants.vcf", sha256_bytes(vcf_raw), False),
            (os.path.join(tmp, "aligned.bam.hxz"), "aligned.bam", sha256_bytes(bam_raw), True),
        ]:
            dst_arch = os.path.join(dec_dir, os.path.basename(arch_src))
            shutil.copyfile(arch_src, dst_arch)
            run([BIN, "d", dst_arch])
            out_p = os.path.join(dec_dir, expected_dec)
            assert os.path.exists(out_p), f"Expected auto-decompressed {out_p}"
            got_sha = sha256_gzip_content(out_p) if is_bam else sha256_file(out_p)
            assert got_sha == expected_sha, f"SHA mismatch on auto-decompressed {expected_dec}"
            print(f"  PASS d {os.path.basename(arch_src):20s} -> {expected_dec}")

        # Renamed plain .hxz files: footer tells `helixz d` the right format extension!
        for arch_src, renamed, expected_dec, expected_sha, is_bam in [
            (os.path.join(tmp, "sample.fastq.hxz"), "mystery_a.hxz", "mystery_a.fastq", sha256_bytes(fq_raw), False),
            (os.path.join(tmp, "variants.vcf.hxz"), "mystery_b.hxz", "mystery_b.vcf", sha256_bytes(vcf_raw), False),
            (os.path.join(tmp, "aligned.bam.hxz"), "mystery_c.hxz", "mystery_c.bam", sha256_bytes(bam_raw), True),
        ]:
            dst_arch = os.path.join(dec_dir, renamed)
            shutil.copyfile(arch_src, dst_arch)
            run([BIN, "d", dst_arch])
            out_p = os.path.join(dec_dir, expected_dec)
            assert os.path.exists(out_p), f"Expected footer-typed {out_p}"
            got_sha = sha256_gzip_content(out_p) if is_bam else sha256_file(out_p)
            assert got_sha == expected_sha
            print(f"  PASS d {renamed:20s} -> {expected_dec} (inferred from footer)")

        # Paired-end auto-decompress (`helixz d --pe study.pe.fastq.hxz`)
        pe_copy = os.path.join(dec_dir, "study.pe.fastq.hxz")
        shutil.copyfile(pe_hxz, pe_copy)
        run([BIN, "d", "--pe", pe_copy])
        r1_auto = os.path.join(dec_dir, "study_R1.fastq")
        r2_auto = os.path.join(dec_dir, "study_R2.fastq")
        assert os.path.exists(r1_auto) and os.path.exists(r2_auto)
        assert sha256_file(r1_auto) == sha256_bytes(fq_raw)
        assert sha256_file(r2_auto) == sha256_bytes(fq_r2_raw)
        print("  PASS d --pe study.pe.fastq.hxz -> study_R1.fastq + study_R2.fastq")

        # Optional CRAM check if samtools is available
        if shutil.which("samtools"):
            cram_in = os.path.join(tmp, "aligned.cram")
            run(["samtools", "view", "-C", "-T", ref_fa, "-o", cram_in, os.path.join(tmp, "aligned.bam")])
            run([BIN, "c", "-r", ref_fa, cram_in])
            cram_hxz = os.path.join(tmp, "aligned.cram.hxz")
            assert os.path.exists(cram_hxz), f"Expected {cram_hxz}"
            cram_info = run([BIN, "info", cram_hxz])
            assert b"Format:       CRAM\n" in cram_info.stdout, cram_info.stdout.decode()
            assert b"lossless" in cram_info.stdout, cram_info.stdout.decode()
            # Renamed CRAM archive still auto-decompresses to .cram!
            cram_renamed = os.path.join(dec_dir, "mystery_d.hxz")
            shutil.copyfile(cram_hxz, cram_renamed)
            run([BIN, "d", "-r", ref_fa, cram_renamed])
            cram_out = os.path.join(dec_dir, "mystery_d.cram")
            assert os.path.exists(cram_out)
            with open(cram_out, "rb") as f:
                assert f.read(4) == b"CRAM", "Decompressed mystery_d.cram is not CRAM!"
            print("  PASS CRAM auto-naming (.cram.hxz), info Format=CRAM, and renamed .hxz -> .cram")
        else:
            print("  (skipping CRAM test: samtools not installed)")

        # ------------------------------------------------------------------
        # 3. FASTQ .gz decompression output (single-file, slice, and --pe)
        # ------------------------------------------------------------------
        print("\n=== 3. FASTQ .gz output on d, slice, and d --pe ===")
        fq_gz_out = os.path.join(tmp, "restored.fastq.gz")
        run([BIN, "d", os.path.join(tmp, "sample.fastq.hxz"), fq_gz_out])
        with open(fq_gz_out, "rb") as f:
            assert f.read(2) == b"\x1f\x8b", "restored.fastq.gz is not gzip compressed!"
        assert sha256_gzip_content(fq_gz_out) == sha256_bytes(fq_raw)
        print("  PASS d sample.fastq.hxz restored.fastq.gz (valid gzip, SHA-256 exact)")

        sl_gz_out = os.path.join(tmp, "sliced.fq.gz")
        run([BIN, "slice", "--reads", "0-2", os.path.join(tmp, "sample.fastq.hxz"), sl_gz_out])
        with open(sl_gz_out, "rb") as f:
            assert f.read(2) == b"\x1f\x8b", "sliced.fq.gz is not gzip compressed!"
        expected_2 = b"".join(fq_raw.splitlines(keepends=True)[:8])
        assert sha256_gzip_content(sl_gz_out) == sha256_bytes(expected_2)
        print("  PASS slice --reads 0-2 sample.fastq.hxz sliced.fq.gz (valid gzip)")

        pe_r1_gz = os.path.join(tmp, "pe_out_R1.fq.gz")
        pe_r2_gz = os.path.join(tmp, "pe_out_R2.fq.gz")
        run([BIN, "d", "--pe", pe_hxz, pe_r1_gz, pe_r2_gz])
        with open(pe_r1_gz, "rb") as f1, open(pe_r2_gz, "rb") as f2:
            assert f1.read(2) == b"\x1f\x8b" and f2.read(2) == b"\x1f\x8b"
        assert sha256_gzip_content(pe_r1_gz) == sha256_bytes(fq_raw)
        assert sha256_gzip_content(pe_r2_gz) == sha256_bytes(fq_r2_raw)
        print("  PASS d --pe study.pe.fastq.hxz pe_out_R1.fq.gz pe_out_R2.fq.gz (both valid gzip)")

        # ------------------------------------------------------------------
        # 4. Source preservation & overwrite safety guards (#2)
        # ------------------------------------------------------------------
        print("\n=== 4. Source preservation, same-file guard, and -f / --force ===")
        src_fq = os.path.join(tmp, "sample.fastq")
        src_fq_sha = sha256_file(src_fq)
        src_hxz = os.path.join(tmp, "sample.fastq.hxz")
        src_hxz_sha = sha256_file(src_hxz)

        # 4a. Same-file guard (even WITH -f!) on direct path and via symlink
        sym_fq = os.path.join(tmp, "sample_link.fastq")
        os.symlink(src_fq, sym_fq)
        for bad_cmd in [
            [BIN, "c", src_fq, src_fq],
            [BIN, "c", "-f", src_fq, src_fq],
            [BIN, "c", "-f", src_fq, sym_fq],
            [BIN, "d", "-f", src_hxz, src_hxz],
            [BIN, "index", "-f", ref_fa, ref_fa],
            [BIN, "d", "--pe", "-f", pe_hxz, os.path.join(tmp, "dup.fq"), os.path.join(tmp, "dup.fq")],
        ]:
            r = run(bad_cmd, check=False)
            assert r.returncode != 0, f"Expected same-file refusal for {bad_cmd}"
        assert sha256_file(src_fq) == src_fq_sha, "Source FASTQ was modified!"
        assert sha256_file(src_hxz) == src_hxz_sha, "Source HXZ was modified!"
        print("  PASS same-file guard blocks in-place overwrite (direct, symlink, --pe, even with -f)")

        # 4b. Overwrite protection without -f, and allowed with -f / --force
        sentinel = b"DO_NOT_CLOBBER_ME"
        existing = os.path.join(tmp, "existing.hxz")
        with open(existing, "wb") as f:
            f.write(sentinel)

        r_no_f = run([BIN, "c", src_fq, existing], check=False)
        assert r_no_f.returncode != 0 and b"-f" in r_no_f.stderr
        assert open(existing, "rb").read() == sentinel, "Existing file was overwritten without -f!"

        # Auto-named compress refuses when target already exists
        r_auto_dup = run([BIN, "c", src_fq], check=False)
        assert r_auto_dup.returncode != 0 and b"already exists" in r_auto_dup.stderr

        # With -f and --force, overwriting a distinct existing file succeeds
        run([BIN, "c", "-f", src_fq, existing])
        assert open(existing, "rb").read()[:4] == b"HXZ1"
        run([BIN, "c", "--force", src_fq, existing])
        assert open(existing, "rb").read()[:4] == b"HXZ1"

        # Decompress overwrite protection without -f, allowed with -f
        existing_dec = os.path.join(tmp, "existing.fq")
        with open(existing_dec, "wb") as f:
            f.write(sentinel)
        assert run([BIN, "d", src_hxz, existing_dec], check=False).returncode != 0
        assert open(existing_dec, "rb").read() == sentinel
        run([BIN, "d", "-f", src_hxz, existing_dec])
        assert sha256_file(existing_dec) == src_fq_sha

        # /dev/null allowed without -f
        run([BIN, "c", src_fq, "/dev/null"])
        run([BIN, "d", src_hxz, "/dev/null"])

        # Stdin '-' without explicit output is rejected
        assert run([BIN, "c", "-"], input_bytes=fq_raw, check=False).returncode != 0
        assert run([BIN, "d", "-"], input_bytes=open(src_hxz, "rb").read(), check=False).returncode != 0
        print("  PASS overwrite protection (-f/--force), /dev/null allowance, and stdin explicit-out guard")

    print("\nALL CLI EXTENSION, GZIP-OUTPUT, AND SAFETY GUARD TESTS PASSED!")


if __name__ == "__main__":
    main()
