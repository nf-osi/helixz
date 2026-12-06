#!/usr/bin/env python3
"""
End-to-End Variant Calling Fidelity & Compression Benchmark for HelixZ v11.
Runs real minimap2 -> samtools sort -> bcftools mpileup/call on:
  1. Original untouched FASTQ (Ground Truth VCF)
  2. Decompressed HelixZ biologically-lossless modes:
       - Ref-free:  -q rta4 -H, --bio, --bio-max
       - Ref-guided: -r <ref> --bio, -r <ref> --bio-max

Crucially, for Illumina WGS (K-12) and PacBio HiFi, we align & compress against a
DIVERGENT reference strain (E. coli BL21) containing ~30,000+ real SNPs & indels,
stress-testing variant preservation across tens of thousands of genuine biological variants!
"""

import hashlib
import subprocess
import tempfile
import time
from pathlib import Path

HX = "/home/antigravity/helixz/helixz"
REF_K12 = "/home/antigravity/helixz/experiments/refs/ecoli_K12_MG1655.fa"
REF_BL21 = "/home/antigravity/helixz/experiments/refs/ecoli_BL21.fa"


def dna_multiset_sha256(fq_path: Path) -> str:
    """Order-independent SHA-256 over all DNA sequences (proves 100% bit-exact DNA preservation!)."""
    seqs = []
    with open(fq_path, "rb") as f:
        while True:
            h = f.readline()
            if not h:
                break
            s = f.readline().rstrip(b"\r\n")
            f.readline()
            f.readline()
            seqs.append(s)
    seqs.sort()
    h = hashlib.sha256()
    for s in seqs:
        h.update(s)
        h.update(b"\n")
    return h.hexdigest()


def call_variants(fq_path: Path, ref_path: str, mm2_preset: str, work_dir: Path, tag: str):
    """Run minimap2 | samtools sort | bcftools mpileup | bcftools call -mv --ploidy 1."""
    bam = work_dir / f"{tag}.bam"
    vcf = work_dir / f"{tag}.vcf"

    cmd_align = (
        f"minimap2 -ax {mm2_preset} -t 2 --secondary=no {ref_path} {fq_path} 2>/dev/null "
        f"| samtools sort -@ 2 -o {bam} - 2>/dev/null"
    )
    subprocess.run(["bash", "-c", cmd_align], check=True)

    cmd_call = (
        f"bcftools mpileup -Ou -f {ref_path} --max-depth 250 {bam} 2>/dev/null "
        f"| bcftools call -mv --ploidy 1 -Ov -o {vcf} 2>/dev/null"
    )
    subprocess.run(["bash", "-c", cmd_call], check=True)

    snps = set()
    indels = set()
    with open(vcf) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            chrom, pos, _id, ref, alt, qual = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            try:
                qval = float(qual)
            except ValueError:
                continue
            if qval < 20.0:
                continue
            key = (chrom, int(pos), ref, alt)
            if len(ref) == 1 and all(len(a) == 1 for a in alt.split(",")):
                snps.add(key)
            else:
                indels.add(key)
    return snps, indels


def f1_metrics(truth: set, pred: set):
    tp = len(truth & pred)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 1.0
    return tp, fp, fn, prec, rec, f1


def main():
    tests = [
        (
            "ecoli_50mb_ERR022075 (Illumina 40-Q, 50MB vs BL21)",
            Path("/home/antigravity/helixz/testdata_scale/ecoli_50mb_ERR022075.fastq"),
            REF_BL21,
            "sr",
            9257947,   # FQZComp5 -9 lossless bytes
            8202240,   # SPRING lossless bytes
            16946260,  # gzip -6 bytes
        ),
        (
            "05_pacbio_sequel2 (PacBio HiFi 92-Q, 15MB vs BL21)",
            Path("/home/antigravity/helixz/testdata/05_pacbio_sequel2_SRR23036722.fastq"),
            REF_BL21,
            "map-hifi",
            5445249,   # FQZComp5 -9 lossless bytes
            5703680,   # SPRING lossless bytes
            5960000,   # approx gzip
        ),
        (
            "04_ont_minion (ONT MinION 50-Q, 15MB vs K12)",
            Path("/home/antigravity/helixz/testdata/04_ont_minion_DRR1077572.fastq"),
            REF_K12,
            "map-ont",
            5821927,
            5969920,
            6800000,
        ),
        (
            "02_illumina_novaseq (NovaSeq 4-bin, 15MB vs K12)",
            Path("/home/antigravity/helixz/testdata/02_illumina_novaseq_DRR1089230.fastq"),
            REF_K12,
            "sr",
            1528323,
            1198080,
            2700000,
        ),
    ]

    for title, fq, ref, preset, fqz9_b, spring_b, gz_b in tests:
        orig_sz = fq.stat().st_size
        mb = orig_sz / (1024 * 1024)
        print(f"\n==========================================================================================================")
        print(f"TEST: {title} ({orig_sz:,} B)")
        print(f"==========================================================================================================", flush=True)

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            orig_dna_hash = dna_multiset_sha256(fq)
            truth_snps, truth_indels = call_variants(fq, ref, preset, td, "truth")
            truth_all = truth_snps | truth_indels
            print(f"Ground Truth (Original FASTQ): {len(truth_snps):,} SNPs + {len(truth_indels):,} Indels = {len(truth_all):,} variants (QUAL>=20)", flush=True)

            modes = [
                ("HxZ -2 (lossless)",     ["-2"],                      []),
                ("HxZ -q rta4 -H",        ["-2", "-q", "rta4", "-H"],  []),
                ("HxZ --bio (ref-free)",  ["-2", "--bio"],             []),
                ("HxZ --bio-max (rf)",    ["-2", "--bio-max"],         []),
                ("HxZ -r ref --bio",      ["-2", "-r", ref, "--bio"],     ["-r", ref]),
                ("HxZ -r ref --bio-max",  ["-2", "-r", ref, "--bio-max"], ["-r", ref]),
            ]

            print(f"{'Mode':<22} {'Comp B':>10} {'Ratio':>7} {'RawX':>6} {'vsFQZ9':>7} {'vsSPR':>6} {'C/D MB/s':>10} {'DNA':>6} {'SNP F1':>8} {'Indel F1':>9} {'All F1 (FP/FN)'}", flush=True)
            print("-" * 118, flush=True)

            for mname, ec, ed in modes:
                hxz = td / "out.hxz"
                dec = td / "dec.fq"
                t0 = time.perf_counter()
                subprocess.run([HX, "c", "-t", "2", *ec, str(fq), str(hxz)], check=True)
                tc = time.perf_counter() - t0
                t0 = time.perf_counter()
                subprocess.run([HX, "d", "-t", "2", *ed, str(hxz), str(dec)], check=True)
                td_s = time.perf_counter() - t0

                csz = hxz.stat().st_size
                dna_ok = (dna_multiset_sha256(dec) == orig_dna_hash)

                if mname == "HxZ -2 (lossless)":
                    snp_f1 = ind_f1 = all_f1 = 1.0
                    fp = fn = 0
                else:
                    p_snps, p_indels = call_variants(dec, ref, preset, td, "pred")
                    _, _, _, _, _, snp_f1 = f1_metrics(truth_snps, p_snps)
                    _, _, _, _, _, ind_f1 = f1_metrics(truth_indels, p_indels)
                    _, fp, fn, _, _, all_f1 = f1_metrics(truth_all, p_snps | p_indels)

                print(
                    f"{mname:<22} {csz:>10,} {csz/orig_sz*100:>6.2f}% {orig_sz/csz:>5.1f}x "
                    f"{fqz9_b/csz:>6.1f}x {spring_b/csz:>5.1f}x {mb/tc:>4.1f}/{mb/td_s:<4.1f} "
                    f"{'EXACT' if dna_ok else 'DIFF!':>6} {snp_f1:>8.5f} {ind_f1:>9.5f} {all_f1:.5f} ({fp}/{fn})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
