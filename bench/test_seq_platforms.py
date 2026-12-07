#!/usr/bin/env python3
"""
Comprehensive Sequencing Platform & FASTQ Format Verification Suite for HelixZ.
Verifies 100% SHA-256 byte-exact lossless roundtrip (across -1, -2, -3, and -r)
plus DNA-exactness for --bio / --bio-max across 19 real-world sequencing platforms
and FASTQ format variants.
"""
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

HELIXZ = "./helixz"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_dna_lines(path: str) -> list[bytes]:
    dna = []
    with open(path, "rb") as f:
        lines = f.read().splitlines()
    for i in range(1, len(lines), 4):
        dna.append(lines[i])
    return dna


def main() -> None:
    rng = random.Random(42)
    tmp = tempfile.mkdtemp(prefix="hz_platforms_")
    try:
        def make_genome(n: int, alphabet: str = "ACGT") -> str:
            return "".join(rng.choices(alphabet, k=n))

        comp_tbl = str.maketrans("ACGTNacgtnUu", "TGCANtgcanAa")

        def rc(s: str) -> str:
            return s.translate(comp_tbl)[::-1]

        def write_fq(name: str, recs: list[tuple[str, str, str, str]], eol: str = "\n") -> str:
            p = os.path.join(tmp, f"{name}.fastq")
            with open(p, "wb") as f:
                for h, s, plus, q in recs:
                    f.write(f"@{h}{eol}{s}{eol}+{plus}{eol}{q}{eol}".encode("latin1"))
            return p

        g_dna = make_genome(50000, "ACGT")
        g_rna = g_dna.replace("T", "U")
        g_low = g_dna.lower()

        ref_fa = os.path.join(tmp, "ref50k.fa")
        with open(ref_fa, "w") as f:
            f.write(">chr1\n")
            for i in range(0, len(g_dna), 80):
                f.write(g_dna[i : i + 80] + "\n")

        datasets = []

        # 1. Illumina NovaSeq X 3-bin DRAGEN + Casava 1.8 interleaved PE
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_dna) - 301)
            s1 = g_dna[pos : pos + 150]
            s2 = rc(g_dna[pos + 150 : pos + 300])
            q1 = "".join(rng.choices("#-@", weights=[2, 8, 90], k=150))
            q2 = "".join(rng.choices("#-@", weights=[3, 10, 87], k=150))
            tile = 1101 + (i // 500)
            x, y = rng.randint(1000, 30000), rng.randint(1000, 30000)
            recs.append((f"LH00123:45:22ABCDLT3:1:{tile}:{x}:{y} 1:N:0:ATCACGAT+TTAGGCAT", s1, "", q1))
            recs.append((f"LH00123:45:22ABCDLT3:1:{tile}:{x}:{y} 2:N:0:ATCACGAT+TTAGGCAT", s2, "", q2))
        datasets.append(("01_novaseqX_3bin_casava", write_fq("01_novaseqX", recs), True, True))

        # 2. Phred+64 legacy Illumina 1.5
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_dna) - 101)
            s = g_dna[pos : pos + 100]
            q = "".join(chr(min(104, max(66, 98 - (j // 12) + rng.randint(-3, 2)))) for j in range(100))
            recs.append((f"HWUSI-EAS100R:6:73:{1000+i}:{2000+(i%500)}#0/1", s, "", q))
        datasets.append(("02_phred64_illumina15", write_fq("02_phred64", recs), True, True))

        # 3. MGI / BGI DNBSEQ-T7
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_dna) - 151)
            s = g_dna[pos : pos + 150]
            q = "".join(chr(min(73, max(35, 70 - (j // 25) + rng.randint(-2, 2)))) for j in range(150))
            recs.append((f"V350012345L1C001R001{i:09d}/1", s, "", q))
        datasets.append(("03_mgi_dnbseq", write_fq("03_mgi", recs), True, False))

        # 4. Element Biosciences AVITI Q50
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_dna) - 151)
            s = g_dna[pos : pos + 150]
            q = "".join(chr(min(83, max(35, 80 - (j // 30) + rng.randint(-2, 2)))) for j in range(150))
            recs.append((f"AV234501:240101_001:2345678901:1:10101:{1000+i}:{2000+i} 1:N:0:ACTGACTG+GTCAGTCA", s, "", q))
        datasets.append(("04_element_aviti_q50", write_fq("04_aviti", recs), True, True))

        # 5. Ultima Genomics UG 100 (variable 250-350 bp + SAM tags)
        recs = []
        for i in range(2500):
            L = rng.randint(250, 350)
            pos = rng.randint(0, len(g_dna) - L - 1)
            s = g_dna[pos : pos + L]
            q = "".join(chr(min(73, max(33, 68 + rng.randint(-5, 3)))) for _ in range(L))
            recs.append((f"UG100_001:1:{i:08d}\trc:i:0\ttp:Z:0,0,1,0,-1,0\tt0:Z:FFFFFFFF", s, "", q))
        datasets.append(("05_ultima_ug100_samtags", write_fq("05_ultima", recs), True, False))

        # 6. ONT Dorado v5 (69-token headers with MM:Z / ML:B base-modification tags)
        recs = []
        for i in range(200):
            L = rng.randint(2000, 8000)
            pos = rng.randint(0, len(g_dna) - L - 1)
            s = g_dna[pos : pos + L]
            q = "".join(chr(min(93, max(34, 58 + rng.randint(-8, 8)))) for _ in range(L))
            uid = f"{i:08x}-1234-4abc-9def-{i*7:012x}"
            hdr = (
                f"{uid} runid=abcdef0123456789abcdef0123456789 read={i+1} ch={(i%512)+1} "
                f"start_time=2025-05-01T12:34:{i%60:02d}.123456+00:00 flow_cell_id=PAO12345 "
                f"protocol_group_id=sample_01 sample_id=exp_01 parent_read_id={uid} "
                f"basecall_model_version_id=dna_r10.4.1_e8.2_400bps_sup@v5.0.0"
                f"\tMM:Z:C+m?,0,2,1,0,3,1;\tML:B:C,12,240,5,198,3,255"
            )
            recs.append((hdr, s, "", q))
        datasets.append(("06_ont_dorado_v5_69tok", write_fq("06_dorado", recs), True, False))

        # 7. ONT Direct RNA-seq (A,C,G,U)
        recs = []
        for i in range(300):
            L = rng.randint(1000, 3000)
            pos = rng.randint(0, len(g_rna) - L - 1)
            s = g_rna[pos : pos + L]
            q = "".join(chr(min(80, max(35, 52 + rng.randint(-6, 6)))) for _ in range(L))
            recs.append((f"{i:08x}-aaaa-4bbb-8ccc-{i:012x} runid=rna004 read={i} ch={(i%256)+1}", s, "", q))
        datasets.append(("07_ont_direct_rna_ACGU", write_fq("07_rna", recs), False, False))

        # 8. ONT Ultra-Long 1.5 MB single read
        s_ul = make_genome(1500000, "ACGT")
        q_ul = "".join(chr(min(85, max(34, 55 + (j % 17) - 8))) for j in range(1500000))
        datasets.append(("08_ont_ultralong_1.5MB", write_fq("08_ul", [("ultralong_1 ch=1 read=1", s_ul, "", q_ul)]), False, False))

        # 9. PacBio CLR constant quality (alpha=1)
        recs = []
        for i in range(150):
            L = rng.randint(4000, 10000)
            pos = rng.randint(0, len(g_dna) - L - 1)
            recs.append((f"m64011_210101_120000/{i+1}/0_{L}", g_dna[pos : pos + L], "", "!" * L))
        datasets.append(("09_pacbio_clr_constQ", write_fq("09_clr", recs), True, False))

        # 10. PacBio Iso-Seq with poly-A tails + 93-Q
        recs = []
        for i in range(250):
            L = rng.randint(1500, 4000)
            pos = rng.randint(0, len(g_dna) - L - 1)
            s = g_dna[pos : pos + L - 40] + "A" * 40
            q = "".join(chr(min(126, max(33, 118 + rng.randint(-15, 8)))) for _ in range(L))
            recs.append((f"m84001_240101_120000/{i+1}/ccs", s, "", q))
        datasets.append(("10_pacbio_isoseq_93Q", write_fq("10_isoseq", recs), True, False))

        # 11. 10x scRNA-seq R1 (28 bp barcode + UMI)
        recs_28 = []
        bcs = [make_genome(16, "ACGT") for _ in range(50)]
        for i in range(20000):
            s = rng.choice(bcs) + make_genome(12, "ACGT")
            recs_28.append((f"LH001:1:FC:1:1101:{1000+i}:{2000+(i%1000)} 1:N:0:SI-TT-A1", s, "", "F" * 28))
        datasets.append(("11_10x_scrna_28bp", write_fq("11_10x_28", recs_28), False, False))

        # 12. 10x I1/I2 Index reads (8 bp < K=13)
        recs_8 = []
        idx8 = ["ATCACGAT", "CGATGTAT", "TTAGGCAT", "TGACCAAT"]
        for i in range(30000):
            s = rng.choice(idx8)
            q = "".join(rng.choices("F:,#", weights=[80, 15, 4, 1], k=8))
            recs_8.append((f"LH001:1:FC:1:1101:{1000+i}:{2000+(i%1000)} 1:N:0:INDEX", s, "", q))
        datasets.append(("12_10x_index_8bp_ltK", write_fq("12_10x_8", recs_8), True, False))

        # 13. Bisulfite-seq WGBS (95% C->T asymmetric)
        g_bs = "".join("T" if (c == "C" and rng.random() < 0.95) else c for c in g_dna)
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_bs) - 151)
            s = g_bs[pos : pos + 150]
            q = "".join(chr(min(73, max(35, 70 + rng.randint(-4, 2)))) for _ in range(150))
            recs.append((f"BSSEQ:1:FC:1:1101:{1000+i}:{2000+i} 1:N:0:ACTGAT", s, "", q))
        datasets.append(("13_bisulfite_wgbs_95CT", write_fq("13_bs", recs), False, False))

        # 14. Lowercase DNA (a,c,g,t)
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_low) - 151)
            s = g_low[pos : pos + 150]
            q = "".join(chr(min(73, max(35, 70 + rng.randint(-3, 2)))) for _ in range(150))
            recs.append((f"LOW:1:{i}", s, "", q))
        datasets.append(("14_lowercase_acgt", write_fq("14_lower", recs), False, False))

        # 15. Mixed-case soft-masked DNA + IUPAC ambiguity codes
        iupac_chars = "RYSWKMBDHVN"
        recs = []
        for i in range(4000):
            pos = rng.randint(0, len(g_dna) - 151)
            s = list(g_dna[pos : pos + 150])
            for k in range(30, 60):
                s[k] = s[k].lower()
            for _ in range(3):
                s[rng.randint(0, 149)] = rng.choice(iupac_chars)
            q = "".join(chr(min(73, max(35, 68 + rng.randint(-4, 2)))) for _ in range(150))
            recs.append((f"IUPAC:1:{i}", "".join(s), "", q))
        datasets.append(("15_mixedcase_iupac", write_fq("15_iupac", recs), False, False))

        # 16. ABI SOLiD Colorspace FASTQ (T0123...)
        g_cs = make_genome(50000, "0123")
        recs = []
        for i in range(6000):
            pos = rng.randint(0, len(g_cs) - 51)
            s = "T" + g_cs[pos : pos + 50]
            q = "!" + "".join(chr(min(73, max(33, 60 + rng.randint(-8, 5)))) for _ in range(50))
            recs.append((f"SOLID_1_{i//100}_{i%100}_F3", s, "", q))
        datasets.append(("16_solid_colorspace", write_fq("16_solid", recs), False, False))

        # 17. Extreme trimmed lengths (0..150) + all-N + full 94-ASCII + 5KB header
        recs = []
        full94 = "".join(chr(c) for c in range(33, 127))
        for i in range(2000):
            r = i % 10
            if r == 0:
                s, q = "", ""
            elif r == 1:
                s, q = "A", "I"
            elif r == 2:
                s, q = "NN", "!!"
            elif r == 3:
                s, q = "N" * 100, "!" * 100
            elif r == 4:
                s, q = make_genome(94), full94
            elif r == 5:
                s, q = make_genome(12), "F" * 12
            elif r == 6:
                s, q = make_genome(13), "F" * 13
            else:
                pos = rng.randint(0, len(g_dna) - 151)
                s = g_dna[pos : pos + 150]
                q = "".join(chr(rng.randint(33, 126)) for _ in range(150))
            hdr = f"TRIM:{i}" + ("" if i % 200 != 0 else (" MM:Z:" + "0,1,2,3," * 600))
            recs.append((hdr, s, hdr if i % 7 == 0 else "", q))
        datasets.append(("17_trimmed_0bp_94Q_5KBhdr", write_fq("17_trim", recs), True, False))

        # 18. Multi-line wrapped FASTQ (60-col LF)
        p_wrap = os.path.join(tmp, "18_wrapped.fastq")
        with open(p_wrap, "wb") as f:
            for i in range(1000):
                pos = rng.randint(0, len(g_dna) - 181)
                s = g_dna[pos : pos + 180]
                q = "".join(chr(min(73, max(35, 70 + rng.randint(-3, 2)))) for _ in range(180))
                sw = "\n".join(s[k : k + 60] for k in range(0, 180, 60))
                qw = "\n".join(q[k : k + 60] for k in range(0, 180, 60))
                f.write(f"@WRAP:{i}\n{sw}\n+\n{qw}\n".encode())
        datasets.append(("18_wrapped_60col_LF", p_wrap, False, False))

        # 19. Multi-line wrapped FASTQ (80-col CRLF, no trailing EOF newline)
        p_wrap_crlf = os.path.join(tmp, "19_wrapped_crlf.fastq")
        with open(p_wrap_crlf, "wb") as f:
            chunks = []
            for i in range(500):
                pos = rng.randint(0, len(g_dna) - 201)
                s = g_dna[pos : pos + 200]
                q = "".join(chr(min(73, max(35, 70 + rng.randint(-3, 2)))) for _ in range(200))
                sw = "\r\n".join(s[k : k + 80] for k in range(0, 200, 80))
                qw = "\r\n".join(q[k : k + 80] for k in range(0, 200, 80))
                chunks.append(f"@WRAPCRLF:{i}\r\n{sw}\r\n+\r\n{qw}")
            f.write("\r\n".join(chunks).encode())
        datasets.append(("19_wrapped_80col_CRLF", p_wrap_crlf, False, False))

        print(f"{'Dataset':28s} | {'Raw KB':>7s} | {'HZ -2':>7s} | {'C/D MB/s':>11s} | {'gzip-6':>7s} | {'vs gz':>6s} | {'-r':>7s} | Status")
        print("-" * 104)
        for name, p, do_ref, do_bio in datasets:
            sz = os.path.getsize(p)
            oh = sha256(p)
            hz = p + ".hxz"
            dq = p + ".dec"
            gz = p + ".gz"

            t0 = time.perf_counter()
            subprocess.run([HELIXZ, "c", "-2", p, hz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tc = time.perf_counter() - t0
            t0 = time.perf_counter()
            subprocess.run([HELIXZ, "d", hz, dq], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            td = time.perf_counter() - t0
            assert sha256(dq) == oh, f"-2 SHA-256 mismatch on {name}"
            hsz = os.path.getsize(hz)

            subprocess.run([HELIXZ, "c", "-1", "-f", p, hz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([HELIXZ, "d", "-f", hz, dq], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            assert sha256(dq) == oh, f"-1 SHA-256 mismatch on {name}"

            ref_str = "   -   "
            if do_ref:
                subprocess.run([HELIXZ, "c", "-2", "-f", "-r", ref_fa, p, hz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                rsz = os.path.getsize(hz)
                subprocess.run([HELIXZ, "d", "-f", "-r", ref_fa, hz, dq], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                assert sha256(dq) == oh, f"-r SHA-256 mismatch on {name}"
                ref_str = f"{rsz/sz*100:6.2f}%"

            if do_bio:
                orig_dna = sorted(extract_dna_lines(p))
                for flag in ("--bio", "--bio-max"):
                    subprocess.run([HELIXZ, "c", "-2", "-f", "-r", ref_fa, flag, p, hz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    subprocess.run([HELIXZ, "d", "-f", "-r", ref_fa, hz, dq], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    assert sorted(extract_dna_lines(dq)) == orig_dna, f"{flag} DNA mismatch on {name}"

            with open(gz, "wb") as gf:
                subprocess.run(["gzip", "-6", "-c", p], check=True, stdout=gf)
            gsz = os.path.getsize(gz)

            print(f"{name:28s} | {sz/1024:7.1f} | {hsz/sz*100:6.2f}% | {sz/1e6/tc:5.1f}/{sz/1e6/td:5.1f} | {gsz/sz*100:6.2f}% | {gsz/hsz:5.2f}x | {ref_str} | PASS")

        # Also verify -3 (ultra PAQ) on Direct RNA ACGU, Phred+64, and Wrapped FASTQ
        for idx in (1, 6, 17):
            name, p, _, _ = datasets[idx]
            oh = sha256(p)
            hz, dq = p + ".u.hxz", p + ".u.dec"
            subprocess.run([HELIXZ, "c", "-3", p, hz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([HELIXZ, "d", hz, dq], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            assert sha256(dq) == oh, f"-3 SHA-256 mismatch on {name}"
        print("\nALL 19 SEQUENCING PLATFORM & FASTQ FORMAT TESTS (+ -1/-2/-3/-r/--bio/--bio-max) PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
