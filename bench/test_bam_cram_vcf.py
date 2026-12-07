#!/usr/bin/env python3
"""Comprehensive verification & head-to-head benchmark suite for HelixZ BAM, CRAM, and VCF codecs:
  1. Real BAM & CRAM (Illumina WGS, NovaSeq 4-bin, PacBio HiFi, ONT MinION via minimap2+samtools):
     - 100% SHA-256 bit-exact uncompressed BAM stream verification + samtools quickcheck
     - Head-to-head size & speed vs BAM, CRAM 3.0, and CRAM 3.1
     - Direct CRAM -> .hxz -> CRAM & BAM roundtrips (100% exact `samtools view -h` SHA-256)
     - Multi-block BAM `info`, `t` (CRC32 + 1-bit corruption detection), & O(1) `slice --reads`
     - Edge cases: header-only BAM (0 alignments), missing qualities (*), B-type array aux tags
  2. Real bcftools VCF (Illumina & PacBio HiFi vs divergent BL21) + 100-Sample Cohort VCF (PBWT):
     - 100% SHA-256 byte-exact roundtrip (.vcf, .vcf.gz direct input & BGZF output, stdin/stdout pipe)
     - Head-to-head vs bgzip (.vcf.gz), BCF (bcftools view -Ob), and zstd -3
     - Multi-block VCF `info`, `t` (CRC32 + 1-bit corruption), & O(1) `slice --reads` (header preserved!)
"""
import gzip
import hashlib
import os
import random
import subprocess
import tempfile
import time

BIN = "./helixz"
REF_K12 = "experiments/refs/ecoli_K12_MG1655.fa"
REF_BL21 = "experiments/refs/ecoli_BL21.fa"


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
    t0 = time.perf_counter()
    res = subprocess.run(cmd, input=input_bytes, capture_output=True)
    dt = time.perf_counter() - t0
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {cmd}\nstderr: {res.stderr.decode(errors='replace')}"
        )
    return res, dt


def build_real_bam(fq: str, ref: str, preset: str, out_bam: str):
    p1 = subprocess.Popen(
        ["minimap2", "-a", "-x", preset, "-t", "2", ref, fq],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p2 = subprocess.Popen(
        ["samtools", "sort", "-@", "2", "-o", out_bam, "-"],
        stdin=p1.stdout,
        stderr=subprocess.PIPE,
    )
    p1.stdout.close()
    _, err = p2.communicate()
    p1.wait()
    assert p1.returncode == 0 and p2.returncode == 0, f"minimap2/samtools failed: {err.decode()}"


def test_bam_and_cram(tmp: str):
    print("\n=== 1. Native BAM & CRAM Compression (Real ENA Datasets via minimap2 + samtools) ===")
    datasets = [
        ("Illumina WGS (ERR022075)", "testdata/01_illumina_wgs_ERR022075.fastq", REF_K12, "sr"),
        ("NovaSeq 4-bin (DRR1089230)", "testdata/02_illumina_novaseq_DRR1089230.fastq", REF_K12, "sr"),
        ("PacBio HiFi (SRR23036722)", "testdata/05_pacbio_sequel2_SRR23036722.fastq", REF_K12, "map-hifi"),
        ("ONT MinION (DRR1077572)", "testdata/04_ont_minion_DRR1077572.fastq", REF_K12, "map-ont"),
    ]

    print(f"  {'Dataset':28s} | {'BAM KB':>8s} | {'CRAM3.0':>8s} | {'CRAM3.1':>8s} | {'HZ -2':>8s} | {'HZ -2 -r':>8s} | {'HZ -0':>8s} | {'vs CRAM3.1':>10s} | {'C/D MB/s':>10s}")
    print("  " + "-" * 117)

    first_bam = None
    first_cram = None
    for label, fq, ref, preset in datasets:
        slug = label.split()[0].lower()
        bam = os.path.join(tmp, f"{slug}.bam")
        cram30 = os.path.join(tmp, f"{slug}.30.cram")
        cram31 = os.path.join(tmp, f"{slug}.31.cram")
        build_real_bam(fq, ref, preset, bam)

        run(["samtools", "view", "-C", "-T", ref, "--output-fmt-option", "version=3.0", "-@", "2", "-o", cram30, bam])
        run(["samtools", "view", "-C", "-T", ref, "--output-fmt-option", "version=3.1", "-@", "2", "-o", cram31, bam])

        with gzip.open(bam, "rb") as gf:
            raw_bam_bytes = gf.read()
        orig_raw_sha = sha256_bytes(raw_bam_bytes)
        raw_bam_sz = len(raw_bam_bytes)
        if first_bam is None:
            first_bam = bam
            first_cram = cram30

        sizes = {}
        times = {}
        for tag, cargs, dargs in [
            ("hz2", ["-2"], []),
            ("hz2r", ["-2", "-r", ref], ["-r", ref]),
            ("hz0", ["-0"], []),
        ]:
            hxz = os.path.join(tmp, f"{slug}.{tag}.hxz")
            rest = os.path.join(tmp, f"{slug}.{tag}.rest.bam")
            _, tc = run([BIN, "c"] + cargs + [bam, hxz])
            _, td = run([BIN, "d"] + dargs + [hxz, rest])
            run(["samtools", "quickcheck", rest])
            assert sha256_gzip_content(rest) == orig_raw_sha, f"Raw BAM SHA-256 mismatch on {label} ({tag})!"
            sizes[tag] = os.path.getsize(hxz)
            times[tag] = (tc, td)

        b_sz = os.path.getsize(bam)
        c30_sz = os.path.getsize(cram30)
        c31_sz = os.path.getsize(cram31)
        gain = (sizes["hz2r"] - c31_sz) / c31_sz * 100.0
        tc_r, td_r = times["hz2r"]
        print(
            f"  {label:28s} | {b_sz/1024:8.1f} | {c30_sz/1024:8.1f} | {c31_sz/1024:8.1f} | "
            f"{sizes['hz2']/1024:8.1f} | {sizes['hz2r']/1024:8.1f} | {sizes['hz0']/1024:8.1f} | "
            f"{gain:+9.1f}% | {raw_bam_sz/1e6/tc_r:4.1f}/{raw_bam_sz/1e6/td_r:4.1f}"
        )

    # CRAM -> .hxz -> CRAM & BAM exact alignment roundtrip
    hxz_from_cram = os.path.join(tmp, "from_cram.hxz")
    rest_cram = os.path.join(tmp, "restored.cram")
    rest_bam_from_cram = os.path.join(tmp, "restored_from_cram.bam")
    run([BIN, "c", "-2", "-r", REF_K12, first_cram, hxz_from_cram])
    cram_info_r, _ = run([BIN, "info", hxz_from_cram])
    assert b"Format:       CRAM" in cram_info_r.stdout, f"Expected CRAM format in info, got: {cram_info_r.stdout}"
    run([BIN, "d", "-r", REF_K12, hxz_from_cram, rest_cram])
    run([BIN, "d", "-r", REF_K12, hxz_from_cram, rest_bam_from_cram])
    sam_orig, _ = run(["samtools", "view", "--no-PG", "-h", "-T", REF_K12, first_cram])
    sam_rest_cram, _ = run(["samtools", "view", "--no-PG", "-h", "-T", REF_K12, rest_cram])
    sam_rest_bam, _ = run(["samtools", "view", "--no-PG", "-h", rest_bam_from_cram])
    assert sha256_bytes(sam_orig.stdout) == sha256_bytes(sam_rest_cram.stdout), "CRAM->hxz->CRAM SAM mismatch!"
    assert sha256_bytes(sam_orig.stdout) == sha256_bytes(sam_rest_bam.stdout), "CRAM->hxz->BAM SAM mismatch!"
    print(f"  PASS CRAM -> .hxz ({os.path.getsize(hxz_from_cram)/1024:.1f} KB vs {os.path.getsize(first_cram)/1024:.1f} KB CRAM) -> CRAM & BAM (100% SAM SHA-256 exact!)")

    # Multi-block BAM: info (Raw & Arch SHA-256), t --quick, t, and O(1) slice --reads!
    hxz_mb = os.path.join(tmp, "bam_mb.hxz")
    run([BIN, "c", "-2", "-b", "2", "-r", REF_K12, first_bam, hxz_mb])
    bam_raw_sha = sha256_gzip_content(first_bam)
    info_r, _ = run([BIN, "info", "-v", hxz_mb])
    assert b"Format:       BAM" in info_r.stdout and b"Alignments:" in info_r.stdout
    assert f"Raw SHA-256:  {bam_raw_sha}".encode() in info_r.stdout, "BAM info Raw SHA-256 mismatch!"
    run([BIN, "t", "--quick", hxz_mb])  # Note: --quick verifies archive SHA-256 without even needing -r ref.fa!
    run([BIN, "t", "-r", REF_K12, hxz_mb])

    # 1-bit corruption check
    bad_bam_hxz = os.path.join(tmp, "bam_corrupt.hxz")
    buf = bytearray(open(hxz_mb, "rb").read())
    buf[len(buf) // 2] ^= 0x01
    open(bad_bam_hxz, "wb").write(buf)
    assert run([BIN, "t", "--quick", bad_bam_hxz], check=False)[0].returncode != 0
    res_bad, _ = run([BIN, "t", "-r", REF_K12, bad_bam_hxz], check=False)
    assert res_bad.returncode != 0, "Expected BAM `helixz t` to reject 1-bit corruption!"

    # O(1) BAM alignment range slicing across block boundary!
    sl_bam = os.path.join(tmp, "bam_slice.bam")
    run([BIN, "slice", "--reads", "5000-12000", "-r", REF_K12, hxz_mb, sl_bam])
    run(["samtools", "quickcheck", sl_bam])
    all_lines = run(["samtools", "view", first_bam])[0].stdout.splitlines()
    sl_lines = run(["samtools", "view", sl_bam])[0].stdout.splitlines()
    assert sl_lines == all_lines[5000:12000], f"BAM slice mismatch ({len(sl_lines)} vs 7000)"
    print("  PASS multi-block BAM info, t (CRC32 + corruption detection), & O(1) slice --reads 5000-12000")

    # Edge cases: header-only BAM (0 alignments) + missing qual (*) + B-type array aux tags (ML:B:C)
    sam_edge = os.path.join(tmp, "edge.sam")
    bam_edge = os.path.join(tmp, "edge.bam")
    bam_empty = os.path.join(tmp, "empty.bam")
    with open(sam_edge, "w") as f:
        f.write("@HD\tVN:1.6\tSO:coordinate\n")
        f.write("@SQ\tSN:chr1\tLN:1000\n")
        f.write("r1\t4\t*\t0\t0\t*\t*\t0\t0\tACGTN=MRSVWYHKDB\t*\tMM:Z:C+m,0;\tML:B:C,200,12,255\tXI:i:-42\tXF:f:3.14\n")
        f.write("r2\t16\tchr1\t10\t60\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tRG:Z:lane1\tNM:i:0\n")
    run(["samtools", "view", "-b", "-o", bam_edge, sam_edge])
    run(["samtools", "view", "-H", "-b", "-o", bam_empty, sam_edge])
    for name, bp in [("edge_aux_B_noqual", bam_edge), ("header_only_0recs", bam_empty)]:
        h = os.path.join(tmp, name + ".hxz")
        o = os.path.join(tmp, name + ".out.bam")
        run([BIN, "c", "-2", bp, h])
        run([BIN, "d", h, o])
        run(["samtools", "quickcheck", o])
        assert sha256_gzip_content(bp) == sha256_gzip_content(o), f"BAM edge case {name} mismatch!"
    print("  PASS BAM edge cases (header-only 0-rec BAM, unmapped IUPAC, '*' qual, ML:B:C array + float aux)")


def test_vcf(tmp: str):
    print("\n=== 2. Native VCF Compression (Real bcftools Calls + 100-Sample Cohort PBWT) ===")

    # 2a. Real variant calling VCF (Illumina aligned to divergent BL21 strain -> thousands of real variants!)
    bam_bl21 = os.path.join(tmp, "ill_bl21.bam")
    build_real_bam("testdata/01_illumina_wgs_ERR022075.fastq", REF_BL21, "sr", bam_bl21)
    real_vcf = os.path.join(tmp, "real_ecoli_bl21.vcf")
    real_vcf_gz = os.path.join(tmp, "real_ecoli_bl21.vcf.gz")
    real_bcf = os.path.join(tmp, "real_ecoli_bl21.bcf")

    p1 = subprocess.Popen(
        ["bcftools", "mpileup", "-Ou", "-f", REF_BL21, bam_bl21],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p2 = subprocess.Popen(
        ["bcftools", "call", "-mv", "--ploidy", "1", "-Ov", "-o", real_vcf],
        stdin=p1.stdout,
        stderr=subprocess.PIPE,
    )
    p1.stdout.close()
    _, err = p2.communicate()
    p1.wait()
    assert p1.returncode == 0 and p2.returncode == 0, f"bcftools call failed: {err.decode()}"
    run(["bcftools", "view", "--no-version", "-Oz", "-o", real_vcf_gz, real_vcf])
    run(["bcftools", "view", "--no-version", "-Ob", "-o", real_bcf, real_vcf])

    # 2b. Realistic 100-sample phased/unphased cohort VCF (10,000 variants with LD structure + GT:AD:DP:GQ:PL!)
    #     plus a phased GT-only imputation panel (like 1000G/UKB) to isolate Durbin PBWT compression!
    cohort_vcf = os.path.join(tmp, "cohort_100s_10k.vcf")
    cohort_vcf_gz = os.path.join(tmp, "cohort_100s_10k.vcf.gz")
    cohort_bcf = os.path.join(tmp, "cohort_100s_10k.bcf")
    gt_vcf = os.path.join(tmp, "cohort_100s_10k_gt.vcf")
    gt_vcf_gz = os.path.join(tmp, "cohort_100s_10k_gt.vcf.gz")
    gt_bcf = os.path.join(tmp, "cohort_100s_10k_gt.bcf")
    rng = random.Random(2026)
    nsamp = 100
    nvars = 10000
    bases = "ACGT"
    # 8 founder haplotypes with occasional recombination -> realistic LD!
    nhap = nsamp * 2
    hap_origin = [rng.randint(0, 7) for _ in range(nhap)]

    with open(cohort_vcf, "w") as f, open(gt_vcf, "w") as fg:
        hdr_common = (
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=chr1,length=250000000>\n"
            '##FILTER=<ID=PASS,Description="All filters passed">\n'
            '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total Depth">\n'
            '##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency">\n'
            '##INFO=<ID=MQ,Number=1,Type=Integer,Description="RMS Mapping Quality">\n'
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        )
        f.write(hdr_common)
        f.write('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic Depths">\n')
        f.write('##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read Depth">\n')
        f.write('##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">\n')
        f.write('##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred Likelihoods">\n')
        samp_hdr = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(f"S{i:03d}" for i in range(nsamp)) + "\n"
        f.write(samp_hdr)
        fg.write(hdr_common)
        fg.write(samp_hdr)

        pos = 10000
        for vi in range(nvars):
            pos += rng.randint(5, 400)
            if rng.random() < 0.05:
                hap_origin[rng.randint(0, nhap - 1)] = rng.randint(0, 7)
            f_alleles = [1 if rng.random() < 0.25 else 0 for _ in range(8)]
            if sum(f_alleles) == 0:
                f_alleles[rng.randint(0, 7)] = 1
            rb = bases[rng.randint(0, 3)]
            ab = bases[(bases.index(rb) + (2 if rng.random() < 0.67 else 1)) & 3]
            if vi % 50 == 0:
                ab = rb + bases[rng.randint(0, 3)]  # 2% indels
            cells = []
            gt_cells = []
            ac = 0
            tot_dp = 0
            for si in range(nsamp):
                a0 = f_alleles[hap_origin[si * 2]]
                a1 = f_alleles[hap_origin[si * 2 + 1]]
                if rng.random() < 0.002:
                    a0 ^= 1  # rare mutation
                ac += a0 + a1
                dp = rng.randint(25, 38)
                tot_dp += dp
                if vi % 200 == 0 and si == 0:
                    cells.append("./.:0,0:0:0:0,0,0")
                    gt_cells.append("./.")
                elif a0 == 0 and a1 == 0:
                    cells.append(f"0|0:{dp},0:{dp}:99:0,{dp*3},{dp*35}")
                    gt_cells.append("0|0")
                elif a0 == 1 and a1 == 1:
                    cells.append(f"1|1:0,{dp}:{dp}:99:{dp*35},{dp*3},0")
                    gt_cells.append("1|1")
                else:
                    r0 = dp // 2
                    r1 = dp - r0
                    gt = "0|1" if a0 == 0 else "1|0"
                    cells.append(f"{gt}:{r0},{r1}:{dp}:99:{r1*30},0,{r0*30}")
                    gt_cells.append(gt)
            af = ac / float(nhap)
            vid = f"rs{100000 + vi * 7}" if (vi % 3 == 0) else "."
            f.write(f"chr1\t{pos}\t{vid}\t{rb}\t{ab}\t99\tPASS\tDP={tot_dp};AF={af:.4f};MQ=60\tGT:AD:DP:GQ:PL\t" + "\t".join(cells) + "\n")
            fg.write(f"chr1\t{pos}\t{vid}\t{rb}\t{ab}\t99\tPASS\tDP={tot_dp};AF={af:.4f};MQ=60\tGT\t" + "\t".join(gt_cells) + "\n")

    run(["bcftools", "view", "--no-version", "-Oz", "-o", cohort_vcf_gz, cohort_vcf])
    run(["bcftools", "view", "--no-version", "-Ob", "-o", cohort_bcf, cohort_vcf])
    run(["bcftools", "view", "--no-version", "-Oz", "-o", gt_vcf_gz, gt_vcf])
    run(["bcftools", "view", "--no-version", "-Ob", "-o", gt_bcf, gt_vcf])

    print(f"  {'VCF Dataset':28s} | {'Raw KB':>8s} | {'vcf.gz':>8s} | {'BCF':>8s} | {'zstd -3':>8s} | {'HelixZ':>8s} | {'vs vcf.gz':>9s} | {'vs BCF':>8s} | {'C/D MB/s':>10s}")
    print("  " + "-" * 117)

    for label, vcf_p, gz_p, bcf_p in [
        ("Real E.coli BL21 (1 samp)", real_vcf, real_vcf_gz, real_bcf),
        ("Cohort 100s x 10k (GT:AD:PL)", cohort_vcf, cohort_vcf_gz, cohort_bcf),
        ("Cohort 100s x 10k (GT PBWT)", gt_vcf, gt_vcf_gz, gt_bcf),
    ]:
        slug = label.split()[0].lower() + "_" + str(abs(hash(label)) % 1000)
        orig_sha = sha256_file(vcf_p)
        hxz = os.path.join(tmp, f"{slug}.vcf.hxz")
        rest = os.path.join(tmp, f"{slug}.rest.vcf")
        rest_gz = os.path.join(tmp, f"{slug}.rest.vcf.gz")
        hxz_from_gz = os.path.join(tmp, f"{slug}.from_gz.hxz")
        rest_from_gz = os.path.join(tmp, f"{slug}.from_gz.vcf")

        _, tc = run([BIN, "c", vcf_p, hxz])
        _, td = run([BIN, "d", hxz, rest])
        assert sha256_file(rest) == orig_sha, f"VCF SHA-256 mismatch on {label}!"

        # Direct .vcf.gz input + BGZF .vcf.gz output!
        run([BIN, "c", gz_p, hxz_from_gz])
        run([BIN, "d", hxz_from_gz, rest_from_gz])
        assert sha256_file(rest_from_gz) == sha256_gzip_content(gz_p), f".vcf.gz input SHA-256 mismatch on {label}!"
        run([BIN, "d", hxz, rest_gz])
        assert sha256_gzip_content(rest_gz) == orig_sha, f"BGZF .vcf.gz output mismatch on {label}!"
        run(["bcftools", "view", "--no-version", "-H", rest_gz])

        # zstd -3 reference size
        zst_p = os.path.join(tmp, f"{slug}.vcf.zst")
        run(["zstd", "-3", "-T0", "-f", "-q", vcf_p, "-o", zst_p])

        r_sz = os.path.getsize(vcf_p)
        g_sz = os.path.getsize(gz_p)
        b_sz = os.path.getsize(bcf_p)
        z_sz = os.path.getsize(zst_p)
        h_sz = os.path.getsize(hxz)
        print(
            f"  {label:28s} | {r_sz/1024:8.1f} | {g_sz/1024:8.1f} | {b_sz/1024:8.1f} | "
            f"{z_sz/1024:8.1f} | {h_sz/1024:8.1f} | {g_sz/h_sz:8.2f}x | {b_sz/h_sz:7.2f}x | "
            f"{r_sz/1e6/tc:4.1f}/{r_sz/1e6/td:4.1f}"
        )

    # Multi-block VCF: stdin/stdout pipe, info (Raw & Arch SHA-256), t --quick, t, O(1) slice --reads (with header!)
    hxz_mb = os.path.join(tmp, "cohort_mb.hxz")
    run([BIN, "c", "-b", "2", cohort_vcf, hxz_mb])
    cohort_sha = sha256_file(cohort_vcf)
    info_r, _ = run([BIN, "info", "-v", hxz_mb])
    assert b"Format:       VCF" in info_r.stdout and b"Variants:     10000" in info_r.stdout and b"Samples:      100" in info_r.stdout
    assert f"Raw SHA-256:  {cohort_sha}".encode() in info_r.stdout, "VCF info Raw SHA-256 mismatch!"
    run([BIN, "t", "--quick", hxz_mb])
    run([BIN, "t", hxz_mb])

    # Pipe stdin -> stdout -> stdin -> stdout on VCF
    raw_vcf = open(real_vcf, "rb").read()
    rc_pipe, _ = run([BIN, "c", "-", "-"], input_bytes=raw_vcf)
    rd_pipe, _ = run([BIN, "d", "-", "-"], input_bytes=rc_pipe.stdout)
    assert sha256_bytes(rd_pipe.stdout) == sha256_bytes(raw_vcf), "VCF pipe roundtrip mismatch!"

    # 1-bit corruption detection
    bad_vcf_hxz = os.path.join(tmp, "vcf_corrupt.hxz")
    buf = bytearray(open(hxz_mb, "rb").read())
    buf[len(buf) // 2] ^= 0x01
    open(bad_vcf_hxz, "wb").write(buf)
    assert run([BIN, "t", "--quick", bad_vcf_hxz], check=False)[0].returncode != 0
    res_bad, _ = run([BIN, "t", bad_vcf_hxz], check=False)
    assert res_bad.returncode != 0, "Expected VCF `helixz t` to reject 1-bit corruption!"

    # O(1) VCF slice across block boundaries (must preserve complete '#' header + exact variants!)
    sl_vcf = os.path.join(tmp, "cohort_slice.vcf")
    run([BIN, "slice", "--reads", "3500-6500", hxz_mb, sl_vcf])
    orig_lines = open(cohort_vcf, "rb").readlines()
    hdr_lines = [l for l in orig_lines if l.startswith(b"#")]
    var_lines = [l for l in orig_lines if not l.startswith(b"#")]
    expected_sl = b"".join(hdr_lines + var_lines[3500:6500])
    assert sha256_bytes(open(sl_vcf, "rb").read()) == sha256_bytes(expected_sl), "VCF slice mismatch!"
    print("  PASS multi-block VCF pipe, info, t (CRC32 + corruption detection), & O(1) slice --reads 3500-6500")


def main():
    with tempfile.TemporaryDirectory(prefix="helixz_bcv_") as tmp:
        test_bam_and_cram(tmp)
        test_vcf(tmp)
    print("\nALL BAM, CRAM, AND VCF TESTS PASSED (100% VERIFIED)!")


if __name__ == "__main__":
    main()
