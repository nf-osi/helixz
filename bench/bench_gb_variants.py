#!/usr/bin/env python3
"""
GB-Scale End-to-End Variant Calling Fidelity Benchmark for HelixZ.
Runs real minimap2 -> samtools sort -> bcftools mpileup/call on full 1.0 GiB
real sequencing datasets (~80x-108x genome depth) across 4 distinct platforms:
  1. 1.0 GiB Illumina GAIIx 40-Q WGS vs divergent BL21 (~87x depth, ~30k+ variants)
  2. 1.0 GiB Illumina NovaSeq 4-bin WGS vs K-12 (~90x depth)
  3. 1.0 GiB PacBio Sequel II HiFi 92-Q WGS vs divergent BL21 (~108x depth)
  4. 1.0 GiB Oxford Nanopore MinION 50-Q WGS vs K-12 (~80x depth)
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HX = str(ROOT / "helixz")
DATA_DIR = Path("/tmp/gb_testdata")
WORK_DIR = Path("/tmp/gb_vcf_work")
REF_K12 = str(ROOT / "experiments/refs/ecoli_K12_MG1655.fa")
REF_BL21 = str(ROOT / "experiments/refs/ecoli_BL21.fa")


def call_variants(fq_path: Path, ref_path: str, mm2_preset: str, tag: str):
    bam = WORK_DIR / f"{tag}.bam"
    vcf = WORK_DIR / f"{tag}.vcf"
    t0 = time.perf_counter()

    cmd_align = (
        f"minimap2 -ax {mm2_preset} -t 2 --secondary=no {ref_path} {fq_path} 2>/dev/null "
        f"| samtools sort -@ 2 -m 512M -o {bam} - 2>/dev/null"
    )
    subprocess.run(["bash", "-c", cmd_align], check=True)

    if mm2_preset == "map-hifi":
        extra_mp = "-B -X pacbio-ccs -d 100 -L 50"
    elif mm2_preset == "map-ont":
        extra_mp = "-B -X ont -d 100 -L 50"
    else:
        extra_mp = "--max-depth 250"
    cmd_call = (
        f"bcftools mpileup -Ou {extra_mp} -f {ref_path} {bam} 2>/dev/null "
        f"| bcftools call -mv --ploidy 1 -Ov -o {vcf} 2>/dev/null"
    )
    subprocess.run(["bash", "-c", cmd_call], check=True)
    bam.unlink(missing_ok=True)
    dt = time.perf_counter() - t0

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
    vcf.unlink(missing_ok=True)
    return snps, indels, dt


def f1_metrics(truth: set, pred: set):
    tp = len(truth & pred)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 1.0
    return tp, fp, fn, prec, rec, f1


def main():
    import sys
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    filt = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = ROOT / "bench/gb_variant_results.json"
    all_res = []
    if out_json.exists():
        try:
            all_res = json.loads(out_json.read_text())
        except Exception:
            all_res = []
    done_keys = {(r["file"], r["mode"]) for r in all_res}

    tests = [
        ("gb01_illumina_wgs_ERR022075_1gb.fastq",  "1 GiB Illumina GAIIx 40-Q WGS vs BL21",  REF_BL21, "sr",       ["--bio", "--bio-max"]),
        ("gb02_novaseq_DRR1089230_1gb.fastq",      "1 GiB Illumina NovaSeq 4-bin vs K-12",   REF_K12,  "sr",       ["--bio", "--bio-max"]),
        ("gb05_pacbio_hifi_SRR23036722_1gb.fastq", "1 GiB PacBio HiFi 92-Q WGS vs BL21",     REF_BL21, "map-hifi", ["--bio", "--bio-max"]),
        ("gb04_ont_minion_DRR1077572_1gb.fastq",   "1 GiB ONT MinION 50-Q WGS vs K-12",      REF_K12,  "map-ont",  ["--bio", "--bio-max"]),
    ]

    print("=" * 116, flush=True)
    print("HELIXZ GB-SCALE END-TO-END VARIANT CALLING FIDELITY BENCHMARK (minimap2 + samtools + bcftools)", flush=True)
    print("=" * 116, flush=True)

    for fname, label, ref_path, preset, modes in tests:
        if filt and not any(fname.startswith(p) for p in filt):
            continue
        fpath = DATA_DIR / fname
        if not fpath.exists() or fpath.stat().st_size < 100_000_000:
            print(f"SKIP {fname}", flush=True)
            continue
        todo_modes = [m for m in modes if (fname, m) not in done_keys]
        if not todo_modes:
            print(f"ALREADY DONE {fname}", flush=True)
            continue

        raw_bytes = fpath.stat().st_size
        print(f"\n>>> {label} ({raw_bytes/1073741824:.2f} GiB)", flush=True)
        truth_cache = WORK_DIR / f"truth_{fname}.json"
        if truth_cache.exists():
            tc_data = json.loads(truth_cache.read_text())
            t_snps = {tuple(x) for x in tc_data["snps"]}
            t_indels = {tuple(x) for x in tc_data["indels"]}
            dt_orig = 0.0
        else:
            t_snps, t_indels, dt_orig = call_variants(fpath, ref_path, preset, "orig")
            truth_cache.write_text(json.dumps({"snps": [list(x) for x in t_snps], "indels": [list(x) for x in t_indels]}))
        t_all = t_snps | t_indels
        print(f"    Truth (Original FASTQ): {len(t_all):,} variants ({len(t_snps):,} SNPs, {len(t_indels):,} indels) [{dt_orig:.1f}s]", flush=True)
        print(f"    {'Mode':<22} {'Comp (MB)':>10} {'Factor':>8} {'All F1':>9} {'SNP F1':>9} {'Indel F1':>9} {'TP':>7} {'FP':>5} {'FN':>5}", flush=True)
        print("    " + "-" * 96, flush=True)

        for mode in todo_modes:
            hxz = WORK_DIR / "tmp.hxz"
            dec = WORK_DIR / "tmp.dec.fq"
            subprocess.run([HX, "c", "-2", "-t", "2", "-r", ref_path, mode, str(fpath), str(hxz)], check=True)
            comp_bytes = hxz.stat().st_size
            subprocess.run([HX, "d", "-t", "2", "-r", ref_path, str(hxz), str(dec)], check=True)
            hxz.unlink(missing_ok=True)

            p_snps, p_indels, dt_p = call_variants(dec, ref_path, preset, "pred")
            dec.unlink(missing_ok=True)

            p_all = p_snps | p_indels
            tp, fp, fn, prec, rec, f1_all = f1_metrics(t_all, p_all)
            _, _, _, _, _, f1_snp = f1_metrics(t_snps, p_snps)
            _, _, _, _, _, f1_ind = f1_metrics(t_indels, p_indels)
            factor = raw_bytes / comp_bytes

            print(
                f"    {f'-r {mode}':<22} {comp_bytes/(1024*1024):>10.2f} {factor:>7.2f}x "
                f"{f1_all:>9.5f} {f1_snp:>9.5f} {f1_ind:>9.5f} {tp:>7,} {fp:>5,} {fn:>5,}",
                flush=True,
            )
            all_res.append({
                "file": fname, "label": label, "mode": mode,
                "raw_bytes": raw_bytes, "comp_bytes": comp_bytes, "factor": round(factor, 3),
                "truth_all": len(t_all), "truth_snps": len(t_snps), "truth_indels": len(t_indels),
                "tp": tp, "fp": fp, "fn": fn,
                "f1_all": round(f1_all, 6), "f1_snp": round(f1_snp, 6), "f1_indel": round(f1_ind, 6),
            })
            done_keys.add((fname, mode))
            out_json.write_text(json.dumps(all_res, indent=2))

    print(f"\nSaved GB-scale variant results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

