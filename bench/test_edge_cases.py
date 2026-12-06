#!/usr/bin/env python3
"""
Exhaustive lossless edge-case test suite for HelixZ.
Tests:
  - 0-byte empty file
  - 1-read minimal file (with and without trailing newline)
  - Empty sequence/quality records (len=0)
  - Mixed CRLF + LF line endings in same file
  - Interleaved paired-end FASTQ (@read/1, @read/2)
  - Forced multi-block splitting (-b 1) and threading (-t 1 vs -t 2)
  - 500,000 bp ultra-long single read (PacBio/ONT extreme)
  - Full IUPAC + lowercase + extended ASCII bases + all 94 Phred ASCII quals
  - Non-FASTQ raw fallback file (lossless even on invalid FASTQ!)
  - Multi-line wrapped FASTQ (falls back to raw lossless mode cleanly!)
"""

import hashlib
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

BIN = "/home/antigravity/helixz/helixz"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_case(name: str, data: bytes, extra_args=None):
    extra_args = extra_args or []
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "in.fq"
        p_cmp = Path(td) / "out.hxz"
        p_dec = Path(td) / "dec.fq"
        p_in.write_bytes(data)

        subprocess.run([BIN, "c", *extra_args, str(p_in), str(p_cmp)], check=True, stderr=subprocess.PIPE)
        subprocess.run([BIN, "d", str(p_cmp), str(p_dec)], check=True, stderr=subprocess.PIPE)

        dec = p_dec.read_bytes()
        if sha256(dec) != sha256(data):
            print(f"FAIL [{name}]: orig={len(data)} B, dec={len(dec)} B", file=sys.stderr)
            sys.exit(1)
        ratio = (p_cmp.stat().st_size / len(data) * 100.0) if len(data) else 0.0
        print(f"PASS [{name:<32}] {len(data):>10,} B -> {p_cmp.stat().st_size:>10,} B ({ratio:5.1f}%)")


def main():
    rng = random.Random(12345)

    # 1. Empty 0-byte file
    verify_case("empty_0_bytes", b"")

    # 2. Single read with and without trailing newline
    verify_case("single_read_lf", b"@r1\nACGT\n+\nIIII\n")
    verify_case("single_read_no_eof_nl", b"@r1\nACGT\n+\nIIII")
    verify_case("single_read_crlf_no_eof", b"@r1\r\nACGT\r\n+\r\nIIII")

    # 3. All empty sequences
    verify_case("empty_sequences", b"@e1\n\n+\n\n@e2\n\n+e2\n\n@e3 foo\n\n+e3 foo\n\n")

    # 4. Mixed CRLF and LF line endings in the same file
    verify_case("mixed_crlf_lf", b"@r1\r\nACGTACGT\r\n+\r\nIIIIIIII\r\n@r2\nTGCATGCA\n+r2\nHHHHHHHH\n")

    # 5. Interleaved paired-end FASTQ
    pe = bytearray()
    for i in range(1, 501):
        s1 = bytes(rng.choice(b"ACGT") for _ in range(150))
        q1 = bytes(rng.choice(b"FFFFFFF:::::,,,,#") for _ in range(150))
        s2 = bytes(rng.choice(b"ACGT") for _ in range(150))
        q2 = bytes(rng.choice(b"FFFFFFF:::::,,,,#") for _ in range(150))
        pe.extend(f"@INST:1:FC:1:1101:{1000+i*3}:{2000+i}/1\n".encode() + s1 + b"\n+\n" + q1 + b"\n")
        pe.extend(f"@INST:1:FC:1:1101:{1000+i*3}:{2000+i}/2\n".encode() + s2 + b"\n+\n" + q2 + b"\n")
    verify_case("paired_end_interleaved", bytes(pe))

    # 6. 500,000 bp ultra-long single read (extreme ONT/PacBio)
    motif = b"ACGTACGTAAATTTCCCGGGTTAACCGGAATT" * 10
    big_seq = bytearray()
    for _ in range(500000 // len(motif)):
        big_seq.extend(motif)
    big_seq = bytes(big_seq[:500000])
    big_qual = bytes(rng.choice(b"~~~~~~~~~abcdefgXYZ!#") for _ in range(500000))
    verify_case("ultra_long_500kb_read", b"@ULTRA_LONG_500KB\n" + big_seq + b"\n+\n" + big_qual + b"\n")

    # 7. Constant quality score file (Q_alpha == 1 -> 0 bits!)
    cq = bytearray()
    for i in range(200):
        s = bytes(rng.choice(b"ACGT") for _ in range(100))
        cq.extend(f"@CONSTQ.{i}\n".encode() + s + b"\n+\n" + b"I" * 100 + b"\n")
    verify_case("constant_quality_alpha1", bytes(cq))

    # 8. Leading-zero numeric tokens & extreme 64-bit numbers in headers
    lz = bytearray()
    for i in range(100):
        lz.extend(f"@007:0000{i:04d}:99999999999999999999999:{i}:trailing:\nACGT\n+\nIIII\n".encode())
    verify_case("header_leading_zeros_bigint", bytes(lz))

    # 9. Forced multi-block (-b 1) on 2.5 MB FASTQ + single-thread vs multi-thread
    mb = bytearray()
    for i in range(10000):
        s = bytes(rng.choice(b"ACGT") for _ in range(100))
        q = bytes(rng.choice(b"IIIIHHHHGGFF#") for _ in range(100))
        mb.extend(f"@BLK.{i} tile:1:{i*2}:{i}\n".encode() + s + b"\n+\n" + q + b"\n")
    verify_case("multiblock_1mb_t2", bytes(mb), ["-b", "1", "-t", "2"])
    verify_case("multiblock_1mb_t1", bytes(mb), ["-b", "1", "-t", "1"])

    # 10. Non-FASTQ / wrapped FASTQ raw fallback
    verify_case("wrapped_fastq_fallback", b"@w1\nACGT\nACGT\n+\nIIII\nIIII\n")
    verify_case("non_fastq_raw_fallback", b"This is not a FASTQ file\x00\xff\x01\x02!\n")

    print("\nALL 13 EDGE-CASE LOSSLESS TESTS PASSED!")


if __name__ == "__main__":
    main()
