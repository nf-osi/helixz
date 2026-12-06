#!/usr/bin/env python3
"""Standardized branch evaluation harness for HelixZ experiments."""
import glob, hashlib, json, os, subprocess, sys, time

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def bench_one(path, c_flags, d_flags=None):
    if d_flags is None:
        d_flags = []
    sz = os.path.getsize(path)
    out = "/tmp/hz_eval.hz"
    dec = "/tmp/hz_eval.fq"
    t0 = time.perf_counter()
    subprocess.run(["./helixz", "c"] + c_flags + [path, out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tc = time.perf_counter() - t0
    csz = os.path.getsize(out)
    t0 = time.perf_counter()
    subprocess.run(["./helixz", "d"] + d_flags + [out, dec],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    td = time.perf_counter() - t0
    if sha256(path) != sha256(dec):
        raise RuntimeError(f"SHA-256 MISMATCH on {path} flags={c_flags}")
    os.remove(out)
    os.remove(dec)
    return {"raw": sz, "comp": csz, "tc": tc, "td": td,
            "c_mbs": sz / 1e6 / tc, "d_mbs": sz / 1e6 / td}

def run_eval(tag, modes=("-2", "-1"), run_ref=True, run_ultra=False):
    os.makedirs("bench/results", exist_ok=True)
    subprocess.run(["make", "-B"], check=True)
    subprocess.run(["python3", "bench/test_edge_cases.py"], check=True)

    files = sorted(glob.glob("testdata/*.fastq"))
    res = {"tag": tag, "modes": {}, "ecoli50": {}, "ref": {}, "ultra": {}}

    for m in modes:
        tot_sz = tot_csz = ena_csz = ill_csz = lr_csz = 0
        tot_tc = tot_td = 0.0
        per_file = {}
        for i, f in enumerate(files):
            r = bench_one(f, [m])
            bn = os.path.basename(f)
            per_file[bn] = r
            tot_sz += r["raw"]; tot_csz += r["comp"]
            tot_tc += r["tc"]; tot_td += r["td"]
            if i < 8: ena_csz += r["comp"]
            if i in (0, 1, 2, 5, 6, 7): ill_csz += r["comp"]
            if i in (3, 4): lr_csz += r["comp"]
        res["modes"][m] = {
            "total_10": tot_csz, "total_8ena": ena_csz,
            "illumina_6": ill_csz, "longread_2": lr_csz,
            "c_mbs": tot_sz / 1e6 / tot_tc, "d_mbs": tot_sz / 1e6 / tot_td,
            "tc": tot_tc, "td": tot_td, "files": per_file,
        }
        print(f"[{tag} {m}] 10-file: {tot_csz:,d} B | 8-ENA: {ena_csz:,d} B | "
              f"Ill6: {ill_csz:,d} | LR2: {lr_csz:,d} | "
              f"C: {tot_sz/1e6/tot_tc:.2f} MB/s | D: {tot_sz/1e6/tot_td:.2f} MB/s")

    ec = "testdata_scale/ecoli_50mb_ERR022075.fastq"
    ref = "experiments/refs/ecoli_K12_MG1655.fa"
    for m in modes:
        r = bench_one(ec, [m])
        res["ecoli50"][m] = r
        print(f"[{tag} ecoli50 {m}] {r['comp']:,d} B | C: {r['c_mbs']:.1f} MB/s | D: {r['d_mbs']:.1f} MB/s")

    if run_ref:
        for label, f in [("ecoli50", ec), ("01_illumina", files[0]), ("02_novaseq", files[1]), ("05_pacbio", files[4])]:
            r = bench_one(f, ["-2", "-r", ref], ["-r", ref])
            res["ref"][label] = r
            print(f"[{tag} ref {label}] {r['comp']:,d} B | C: {r['c_mbs']:.1f} MB/s | D: {r['d_mbs']:.1f} MB/s")

    if run_ultra:
        for label, f in [("01_illumina", files[0]), ("04_ont", files[3]), ("05_pacbio", files[4])]:
            r = bench_one(f, ["-3"])
            res["ultra"][label] = r
            print(f"[{tag} -3 {label}] {r['comp']:,d} B | C: {r['c_mbs']:.2f} MB/s | D: {r['d_mbs']:.2f} MB/s")

    out_json = f"bench/results/{tag.replace('/', '_')}.json"
    with open(out_json, "w") as jf:
        json.dump(res, jf, indent=2)
    print(f"Saved {out_json}")

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    modes = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("-2", "-1")
    run_ref = ("--no-ref" not in sys.argv)
    run_ultra = ("--ultra" in sys.argv)
    run_eval(tag, modes=modes, run_ref=run_ref, run_ultra=run_ultra)
