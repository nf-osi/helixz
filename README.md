# HelixZ — Ultra-Fast Lossless & Biologically-Lossless Genomic Compressor (FASTQ, BAM, CRAM, VCF)

> [!WARNING]
> **Experimental software.** HelixZ is an experimental research project, built largely with an AI coding agent (Google Antigravity). It has not been independently reviewed, validated, or tested in production. The archive format may change between versions without backward compatibility. Benchmarks below are self-reported on small test datasets and have not been independently reproduced.
>
> **Do not use HelixZ as the only copy of any data.** Always keep the original files and verify round-trip integrity before deleting anything. Provided as-is, with no warranty of any kind.

**HelixZ** is a lightweight C++20 (`zlib`-only) unified genomic compressor for **FASTQ**, **BAM**, **CRAM**, and **VCF** inside a single seekable `HXZ1` + `HXZF` archive container with **archival-grade FIPS 180-4 SHA-256** + per-block IEEE CRC32 integrity:
- **FASTQ**: All **19 sequencing platforms & formats** (Illumina GAIIx/HiSeq/NovaSeq/NovaSeq X/MiSeq/Phred+64, MGI/BGI DNBSEQ, Element AVITI Q50+, Ultima UG100, ONT Dorado v5/Direct RNA `ACGU`/1.5 MB ultra-long, PacBio HiFi/CLR/Iso-Seq, 10x scRNA, Bisulfite WGBS, lowercase/IUPAC, SOLiD colorspace, wrapped FASTQ).
- **BAM & CRAM**: 100% SHA-256 bit-exact raw BAM stream preservation (`samtools quickcheck` verified) and exact SAM/alignment CRAM transcoding (`CRAM <-> .hxz <-> CRAM/BAM`), beating **CRAM 3.1 by 3%–28%** across Illumina, NovaSeq, PacBio HiFi, and ONT.
- **VCF & `.vcf.gz`**: 100% SHA-256 byte-exact plain `.vcf` and native BGZF `.vcf.gz` input/output, with columnar `INFO`/`FORMAT` encoding and **Durbin PBWT** genotype compression beating both `bgzip` (`.vcf.gz`) and `BCF`.

## Key Capabilities & Innovations

1. **Native BAM & CRAM Alignment Codec** ([bam_codec.hpp](src/bam_codec.hpp), [stream_io.hpp](src/stream_io.hpp)):
   - **CIGAR-Guided Exact Reference Codec (`-r ref.fa`)**: Uses the alignment's existing CIGAR + coordinates against multi-contig FASTA contigs with **zero k-mer hash tables**, SAGe exact/sparse-mismatch fast paths, and full 16-nibble IUPAC fallback.
   - **Reference-Free Mode**: Reuses HelixZ's `DnaCodec` 4-way MLP + 13-mer anchors (which exploit coordinate-sorted alignment pileup overlap!).
   - **Strand-Oriented Quality Coding**: Reverses reverse-strand (`flag & 16`) qualities back to 5'→3' sequencing cycle order before feeding HelixZ's AVX2/NEON `QualCodec` (`-1`/`-2`), 4-way rANS (`-0`), or PAQ/CMIX (`-3`), plus 1-bit `*` missing-quality handling.
   - **Columnar Aux Tags + Native BGZF**: Per-`(tag, type)` columnar schema decomposition (`A`, integer delta `c/C/s/S/i/I`, dict `Z/H`, order-1 `f/B`), native SAMv1 §4.1 `BgzfWriter`, and shell-free `pipe`/`fork`/`execvp` `samtools` bridge for `.cram` I/O.

2. **Native VCF & Cohort PBWT Codec** ([vcf_codec.hpp](src/vcf_codec.hpp)):
   - Byte-exact preservation of VCF headers, LF/CRLF, trailing newlines, and arbitrary `INFO`/`FORMAT` fields, with transparent `.vcf.gz` input and native `bcftools`-compatible BGZF `.vcf.gz` output.
   - Columnar `CHROM`, delta-`POS`, LCP-`ID`, 12-SNP `REF`/`ALT`, `QUAL`, `FILTER`, and template-decomposed `INFO` integer-delta / MTF-dictionary streams.
   - **Durbin PBWT (Positional Burrows-Wheeler Transform)** for multi-sample (`>= 4`) phased/unphased genotype matrices + GT-class-conditioned (`hom-ref`/`het`/`hom-alt`/`other`) transposed `FORMAT` subfield columns (`AD`, `DP`, `GQ`, `PL`, ...).

3. **Ultra-Fast Mode (`-0`): Static 4-Way Interleaved 10-bit rANS + 2-Bit DNA** ([fast_codec.hpp](src/fast_codec.hpp)):
   - Zero-division reciprocal-table 4-way interleaved static rANS (order-1 qualities, 2-part split-LCP headers) + 4-base/byte DNA packing with sparse varint exceptions across `ACGT`/`ACGU`/`acgt`/`0123`.
   - **231 MB/s compression** (**1.77× faster than `zstd -3 -T0`** and **40× faster than `gzip -6`**) while producing FASTQ archives **27.6% smaller than `zstd -3`** and **25.0% smaller than `gzip -6`** (100% SHA-256 byte-exact).

4. **Archival-Grade SHA-256 Integrity, Streaming I/O & O(1) Random Access** ([sha256.hpp](src/sha256.hpp), [stream_io.hpp](src/stream_io.hpp), [main.cpp](src/main.cpp)):
   - **Dual FIPS 180-4 SHA-256 + Per-Block CRC32 in `HXZF` Footer** (zero external crypto dependencies, optional x86-64 SHA-NI acceleration):
     - **`Raw SHA-256`**: exact SHA-256 of the uncompressed input stream (matches `sha256sum` on plain FASTQ/VCF and `gzip -dc | sha256sum` on BAM), inspectable in O(1) via `helixz info` without decompressing!
     - **`Arch SHA-256`**: cryptographic digest covering every compressed block frame + `HXZF` index metadata + `Raw SHA-256`, enabling zero-decompression bit-rot/tamper sweeps via `helixz t --quick` (even without `-r ref.fa`).
     - Full `helixz t` and `helixz d` verify all three layers (`Arch SHA-256` + per-block `CRC32` + end-to-end `Raw SHA-256`).
   - True `stdin`/`stdout` (`-`) Unix piping (plain or gzipped `stdin`) plus transparent zero-subprocess `.fastq.gz` / `.vcf.gz` / `.bam` input auto-detection via `zlib`.
   - O(1) block-skipping record-range slicing (`helixz slice --reads START-END`) across FASTQ, BAM (preserving BAM header), and VCF (preserving `#` headers).

5. **Native Dual-File Paired-End FASTQ Mode (`--pe`)** ([main.cpp](src/main.cpp), [helixz_core.hpp](src/helixz_core.hpp)):
   - `helixz c --pe R1.fq[.gz] R2.fq[.gz] out.hxz` interleaves `(R1[i], R2[i])` pairs inside each block—automatically unlocking 1-bit R2 mate headers (Casava 1.8 `1:`→`2:` and `/1`→`/2`), cross-mate DNA overlap, and `-r` opposite-strand insert-size prediction—while `helixz d --pe` restores exact byte-identical `R1` and `R2`.

6. **Hybrid FASTQ DNA/Quality Engines (`-1`..`-3`), Human-Scale `.hxi` Reference Index, Cross-Platform SIMD & C99 Library**:
   - **DNA & Qualities** ([dna_codec.hpp](src/dna_codec.hpp), [qual_codec.hpp](src/qual_codec.hpp), [paq_qual_codec.hpp](src/paq_qual_codec.hpp)): 4-way lockstep MLP KT mixer + canonical 13-mer anchors, dual-regime SIMD `FastCDFPool` + `-3` 13-model PAQ/CMIX mixer, and ref-free `-R` minimizer clustering ([bio_lossy.hpp](src/bio_lossy.hpp)).
   - **Human-Scale `-r` + `.hxi`** ([ref_dna_codec.hpp](src/ref_dna_codec.hpp)): Auto dense 13-mer (`<= 64 MB`) or canonical `(w=10, k=19)` minimizer CSR index (`> 64 MB`, GRCh38 fits in ~5–6 GB RAM), reusable binary `.hxi` (`helixz index`), and `--bio` / `--bio-max` variant-exact mode.
   - **Cross-Platform SIMD (`x86_64` AVX2/SSE4 + `AArch64` NEON)**, embeddable C99 static library (`make lib` → `libhelixz.a` + [include/helixz.h](include/helixz.h)), and multi-stage [Dockerfile](Dockerfile).

## Building & Usage

```bash
# Build CLI binary (requires g++ with C++20 and zlib1g-dev; samtools optional for .cram)
make -j

# Build static C99 library (libhelixz.a + include/helixz.h)
make lib

# Build Docker image (portable x86_64 / arm64)
docker build -t helixz .
```

```bash
# Auto-named typed compound extensions (omit <out>; source files always preserved; -f/--force to overwrite)
./helixz c reads.fastq.gz                        # -> reads.fastq.hxz
./helixz c --pe R1.fastq.gz R2.fastq.gz          # -> R1-stem.pe.fastq.hxz
./helixz c -r ref.fa aligned.bam                 # -> aligned.bam.hxz
./helixz c -r ref.fa aligned.cram                # -> aligned.cram.hxz
./helixz c variants.vcf.gz                       # -> variants.vcf.hxz
./helixz d aligned.bam.hxz                       # -> aligned.bam (format inferred from name/footer)

# FASTQ compression modes (100% SHA-256 byte-exact + per-block CRC32; explicit <out> also accepted)
./helixz c -0 input.fastq output.fastq.hxz       # Ultra-fast 4-way rANS (231 MB/s C, 27% smaller than zstd -3)
./helixz c -1 input.fastq output.fastq.hxz       # Fast mode
./helixz c -2 input.fastq output.fastq.hxz       # Balanced high-compression mode (default)
./helixz c -3 input.fastq output.fastq.hxz       # Ultra mode (13-model PAQ/CMIX quality mixer)
./helixz d output.fastq.hxz restored.fastq.gz    # Writes valid BGZF/gzip when output ends in .gz

# BAM & CRAM compression (auto-detected; 100% raw-BAM SHA-256 exact; beats CRAM 3.1!)
./helixz c -2 -r ref.fa aligned.bam aligned.bam.hxz   # Reference-assisted CIGAR-guided BAM compression
./helixz c -2 aligned.bam aligned_noref.bam.hxz       # Reference-free BAM compression
./helixz c -2 -r ref.fa aligned.cram aligned.cram.hxz # Direct CRAM -> .cram.hxz transcoding (info reports Format: CRAM)
./helixz d -r ref.fa aligned.bam.hxz restored.bam     # Restores native BGZF .bam
./helixz d -r ref.fa aligned.cram.hxz restored.cram   # Restores .cram directly
./helixz slice --reads 5000-12000 -r ref.fa aligned.bam.hxz sub.bam  # O(1) BAM slice (header preserved!)

# VCF & .vcf.gz compression (auto-detected; Durbin PBWT for cohorts; 100% SHA-256 byte-exact!)
./helixz c variants.vcf variants.vcf.hxz              # Plain .vcf -> .vcf.hxz
./helixz c variants.vcf.gz variants.vcf.hxz           # Direct BGZF .vcf.gz -> .vcf.hxz
./helixz d variants.vcf.hxz restored.vcf              # Restore plain .vcf
./helixz d variants.vcf.hxz restored.vcf.gz           # Restore native bcftools-compatible BGZF .vcf.gz
./helixz slice --reads 3500-6500 variants.vcf.hxz sub.vcf # O(1) VCF slice (complete '#' header preserved!)

# Direct .fastq.gz transcoding & Unix stdin/stdout piping ('-')
./helixz c -2 reads.fastq.gz reads.fastq.hxz
zcat reads.fastq.gz | ./helixz c -0 - - | ./helixz d - - > restored.fastq

# Native Dual-File Paired-End FASTQ Mode (--pe, accepts plain or .fq.gz, outputs plain or .fq.gz!)
./helixz c --pe -2 R1.fastq.gz R2.fastq.gz pair.pe.fastq.hxz
./helixz d --pe pair.pe.fastq.hxz R1_out.fastq.gz R2_out.fastq.gz

# Archive metadata & SHA-256 (O(1)), archival verification (SHA-256 + CRC32), & O(1) record-range slicing
./helixz info -v output.hxz                     # O(1) metadata + Raw SHA-256 & Arch SHA-256
./helixz t --quick output.hxz                   # Fast compressed-stream + footer SHA-256 sweep (no decode)
./helixz t output.hxz                           # Full end-to-end verification (Arch SHA-256 + CRC32 + Raw SHA-256)
./helixz slice --reads 10000-20000 output.hxz subset.fastq

# FASTQ Reference / Pangenome Mode (-r) & Reusable Binary Index (.hxi)
./helixz index ref.fa ref.hxi                   # Auto dense (<=64MB) or (w=10,k=19) minimizer (>64MB)
./helixz c -2 -r ref.hxi input.fastq output.hxz
./helixz d -r ref.hxi output.hxz restored.fastq

# Biologically-Lossless Variant-Exact Mode (FASTQ; 100% bit-exact DNA, F1 = 0.9997+ on real variants!)
./helixz c -2 -r ref.hxi --bio input.fastq output.hxz
./helixz c -2 -r ref.hxi --bio-max input.fastq output.hxz

# Reference-free minimizer read clustering (-R without -r, bit-exact multiset)
./helixz c -1 -R -H input.fastq output.hxz
```

### Embedding via C99 API (`include/helixz.h`)

```c
#include "helixz.h"
// Compile: gcc -std=c99 app.c libhelixz.a -Iinclude -lstdc++ -lz -lpthread -lm
uint8_t *comp = NULL, *dec = NULL;
size_t comp_len = 0, dec_len = 0;
helixz_compress_buffer(raw_fq, raw_len, &comp, &comp_len, /*level=*/0, /*threads=*/0);
helixz_decompress_buffer(comp, comp_len, &dec, &dec_len, /*threads=*/0);
helixz_free(comp);
helixz_free(dec);
```

## Verification & Test Suites

```bash
python3 bench/test_cli_safety_and_extensions.py  # Typed extensions, FASTQ .gz output, BAM/CRAM info, same-file & -f guards
python3 bench/test_edge_cases.py       # 13 FASTQ edge-case lossless roundtrips (0-byte, CRLF, 500KB read, raw fallback)
python3 bench/test_seq_platforms.py    # 19 sequencing platforms & FASTQ formats (NovaSeq X, Dorado v5, RNA, SOLiD, wrapped...)
python3 bench/test_features.py         # -0 vs zstd/gzip, piping, .fq.gz, CRC32/info/slice, --pe, 68MB minimizer .hxi, -R
python3 bench/test_bam_cram_vcf.py     # Real BAM vs CRAM 3.0/3.1, CRAM roundtrips, VCF/PBWT vs vcf.gz/BCF, BAM & VCF slicing
gcc -std=c99 -Iinclude bench/test_c_api.c libhelixz.a -lstdc++ -lz -lpthread -lm -o /tmp/t && /tmp/t
```

## Benchmark Summary

All benchmarks were run on a 2-core Intel Xeon @ 2.30 GHz (AVX2, 2 threads per tool) with **strict SHA-256 byte-for-byte roundtrip verification** (`EXACT`).

### 1. Head-to-Head vs SOTA Genomic & General Compressors (8 Real ENA Datasets, 117.1 MB — Reference-Free, 100% Byte-Exact)

| Compressor | All 8 ENA (117.1 MB) | Ratio | Factor | C MB/s | D MB/s | 6 Illumina (87.1 MB) | 2 Long-Read (30.0 MB) | 10-File Corpus (+Edge/CRLF) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **HelixZ `-3` (ultra)** | **21,918,309 B** | **18.72%** | **5.34x** | **1.4** | **1.3** | **13.92% (7.18x)** | **32.64% (3.06x)** | **10/10 EXACT** (18.89%) |
| **HelixZ `-2` (default)** | **22,360,423 B** | **19.10%** | **5.24x** | **23.3** | **18.9** | **14.06% (7.11x)** | **33.71% (2.97x)** | **10/10 EXACT** (19.27%) |
| **HelixZ `-1` (fast)** | **22,405,505 B** | **19.13%** | **5.23x** | **28.7** | **22.2** | **14.08% (7.10x)** | **33.79% (2.96x)** | **10/10 EXACT** (19.30%) |
| **HelixZ `-0` (ultra-fast)** | **30,293,015 B** | **25.87%** | **3.87x** | **150–231** | **85–110** | **20.8% (4.8x)** | **40.2% (2.49x)** | **10/10 EXACT** (26.14%) |
| `FQZComp5 -9` | 24,665,440 B | 21.07% | 4.75x | 2.1 | 7.4 | 15.40% (6.49x) | 37.48% (2.67x) | 9/10 (`SIGSEGV` on edge; `CANON*` CRLF) |
| `SPRING` (lossless) | 24,688,640 B | 21.09% | 4.74x | 5.6 | 11.5 | 14.96% (6.68x) | 38.83% (2.58x) | 9/10 (fails edge; `CANON*` CRLF) |
| `FQZComp5 -5` | 25,633,240 B | 21.90% | 4.57x | 7.7 | 16.0 | 16.41% (6.09x) | 37.78% (2.65x) | 9/10 (`SIGSEGV` on edge; `CANON*` CRLF) |
| `CoLoRd -q org -p ratio` | 25,777,493 B | 22.02% | 4.54x | 1.4 | 3.7 | 17.16% (5.83x) | 36.09% (2.77x) | 9/10 (fails edge; `CANON*` CRLF) |
| `DSRC2 -m2` | 27,042,486 B | 23.10% | 4.33x | 18.9 | 14.1 | 17.08% (5.85x) | 40.51% (2.47x) | 8/10 (fails edge; corrupts CRLF) |
| `NAF -22` | 27,333,154 B | 23.35% | 4.28x | 0.5 | 228.1 | 17.68% (5.66x) | 39.76% (2.52x) | 8/10 (fails edge & CRLF) |
| `zstd -3` | 37,810,000 B | 32.32% | 3.09x | 92–131 | 308 | — | — | 10/10 EXACT (32.32%) |
| `gzip -6` | 38,140,000 B | 32.59% | 3.07x | 5.7–6.7 | 108 | — | — | 10/10 EXACT (32.59%) |

### 2. Byte-Exact Reference / 4-Strain Pangenome Graph Mode (`-r Pan4`, 100% SHA-256 Order-Preserving)

| Dataset (*E. coli* WGS) | `FQZComp5 -9` | `SPRING` | HelixZ `-2` (ref-free) | **HelixZ `-2 -r Pan4`** | **HelixZ `-3 -r Pan4`** | DNA Reduction vs Ref-Free |
|---|---:|---:|---:|---:|---:|---:|
| `01_illumina_wgs_ERR022075` (15 MB) | 20.76% | 19.80% | 18.58% | **13.51% (7.40x)** | **13.32% (7.51x)** | **4.39x** |
| `02_illumina_novaseq` (15 MB, 4-bin Q) | 10.19% | 7.99% | 7.38% | **4.18% (23.90x)** | **4.16% (24.05x)** | **2.25x** |
| `04_ont_minion` (15 MB, ONT) | 38.70% | 39.68% | 36.42% | **33.52% (2.98x)** | **32.99% (3.03x)** | **1.43x** |
| `05_pacbio_sequel2` (15 MB, HiFi) | 36.25% | 37.97% | 30.87% | **25.07% (3.99x)** | **23.59% (4.24x)** | **16.62x** |
| `07_illumina_old` (12 MB, 36 bp) | 15.30% | 15.62% | 14.82% | **11.51% (8.69x)** | **11.24% (8.89x)** | **2.19x** |
| `ecoli_50mb_ERR022075` (50 MB) | 18.52% | 16.40% | 15.63% | **13.12% (7.62x)** | **13.13% (7.61x)** | **2.59x** |

### 3. Biologically-Lossless Variant-Exact Mode (`--bio` & `--bio-max`, DNA 100% Bit-Exact)

Verified end-to-end with `minimap2` → `samtools sort` → `bcftools mpileup` → `bcftools call -mv --ploidy 1` (`QUAL >= 20`) against **divergent reference strains** containing **67,094 real SNPs & indels**, plus **matched-reference clinical WGS** compression ratios:

| Dataset & Reference | Mode | Comp Size | Ratio | Raw Factor | vs `FQZComp5 -9` | vs `SPRING` | DNA Exact? | SNP F1 | Indel F1 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **Illumina 40-Q (50 MB vs BL21, 21,504 variants)** | `-r BL21 --bio` | **1,842,550 B** | **3.69%** | **27.1x** | **5.0x** | **4.5x** | **EXACT** | **0.99967** | **1.00000** |
| **Illumina 40-Q (50 MB vs BL21, 21,504 variants)** | `-r BL21 --bio-max` | **1,178,387 B** | **2.36%** | **42.4x** | **7.9x** | **7.0x** | **EXACT** | **0.99560** | **0.99718** |
| **Illumina 40-Q (50 MB vs K-12 matched ref)** | `-r K12 --bio` | **861,670 B** | **1.72%** | **58.0x** | **10.7x** | **9.5x** | **EXACT** | *(matched)* | *(matched)* |
| **Illumina 40-Q (50 MB vs K-12 matched ref)** | `-r K12 --bio-max` | **670,419 B** | **1.34%** | **74.6x** | **13.8x** | **12.2x** | **EXACT** | *(matched)* | *(matched)* |
| **PacBio HiFi 92-Q (15 MB vs BL21, 27,167 variants)** | `-r BL21 --bio` | **1,449,061 B** | **9.65%** | **10.4x** | **3.8x** | **3.9x** | **EXACT** | **0.99548** | **0.99507** |
| **PacBio HiFi 92-Q (15 MB vs K-12 matched ref)** | `-r K12 --bio` | **453,992 B** | **3.02%** | **33.1x** | **12.0x** | **12.6x** | **EXACT** | *(matched)* | *(matched)* |
| **PacBio HiFi 92-Q (15 MB vs K-12 matched ref)** | `-r K12 --bio-max` | **165,611 B** | **1.10%** | **90.7x** | **32.9x** | **34.4x** | **EXACT** | *(matched)* | *(matched)* |
| **NovaSeq 4-bin (15 MB vs K-12, 11,961 variants)** | `-r K12 --bio` | **551,224 B** | **3.67%** | **27.2x** | **2.8x** | **2.2x** | **EXACT** | **0.99975** | **0.99160** |
| **ONT MinION 50-Q (15 MB vs K-12, 6,462 variants)** | `-r K12 --bio` | **3,956,307 B** | **26.30%** | **3.8x** | **1.5x** | **1.5x** | **EXACT** | **0.99262** | **0.86047** |

### 4. High-Coverage Scale Test: 50 MB *E. coli* WGS (`ERR022075`, 201,219 reads)

| Compressor | Comp Bytes | Ratio | Factor | C MB/s | D MB/s | Losslessness |
|---|---:|---:|---:|---:|---:|---|
| **HelixZ `-2 -r K12 --bio-max`** *(variant-exact)* | **671,421** | **1.34%** | **74.5x** | **29.1** | **91.8** | **DNA EXACT (F1=0.996)** |
| **HelixZ `-2 -r K12 --bio`** *(variant-exact)* | **862,708** | **1.73%** | **58.0x** | **29.3** | **56.1** | **DNA EXACT (F1=0.9997)** |
| **HelixZ `-2 -r K12`** *(ref, byte-exact)* | **6,558,654** | **13.12%** | **7.62x** | **58.6** | **44.2** | **EXACT** |
| **HelixZ `-2` (default, ref-free)** | **7,814,740** | **15.63%** | **6.40x** | **32.9** | **25.3** | **EXACT** |
| **HelixZ `-1` (fast, ref-free)** | **8,007,462** | **16.01%** | **6.24x** | **37.2** | **29.4** | **EXACT** |
| **HelixZ `-0` (ultra-fast, ref-free)** | **12,831,088** | **25.66%** | **3.90x** | **231.2** | **107.8** | **EXACT** |
| `SPRING` (order-preserving) | 8,202,240 | 16.40% | 6.10x | 6.3 | 13.9 | EXACT |
| `FQZComp5 -9` | 9,257,947 | 18.52% | 5.40x | 2.7 | 7.5 | EXACT |
| `CoLoRd -q org` | 9,617,005 | 19.23% | 5.20x | 3.7 | 6.2 | EXACT |
| `DSRC2 -m2` | 11,453,812 | 22.91% | 4.37x | 20.1 | 15.1 | EXACT |
| `zstd -3` | 17,712,842 | 35.43% | 2.82x | 130.8 | 307.7 | EXACT |
| `gzip -6` | 16,946,260 | 33.89% | 2.95x | 5.7 | 108.6 | EXACT |

### 5. General-Purpose Compressors (Full 10-Dataset Corpus, 118.2 MB)

| Compressor | Total Size (B) | Ratio | Factor | Comp Speed | Dec Speed |
|---|---:|---:|---:|---:|---:|
| `gzip -6` | 38,522,880 | 32.59% | 3.07x | 6.7 MB/s | 105.3 MB/s |
| `zstd -3` | 38,200,826 | 32.32% | 3.09x | 92.1 MB/s | 320.2 MB/s |
| `bzip2 -9` | 31,520,980 | 26.67% | 3.75x | 9.6 MB/s | 19.4 MB/s |
| `zstd -19` | 31,316,558 | 26.49% | 3.77x | 0.9 MB/s | 252.7 MB/s |
| `xz -6` | 29,796,608 | 25.21% | 3.97x | 1.0 MB/s | 42.6 MB/s |
| **HelixZ `-0` (ultra-fast)** | **30,896,356** | **26.14%** | **3.83x** | **140–231 MB/s** | **85–108 MB/s** |
| **HelixZ `-1` (fast)** | **22,815,499** | **19.30%** | **5.18x** | **28.7 MB/s** | **22.2 MB/s** |
| **HelixZ `-2` (default)** | **22,771,047** | **19.27%** | **5.19x** | **23.3 MB/s** | **18.9 MB/s** |
| **HelixZ `-3` (ultra)** | **22,327,480** | **18.89%** | **5.29x** | **1.4 MB/s** | **1.3 MB/s** |

### 6. GB-Scale Multi-Platform Validation (5.92 GiB / 6.36 GB Real ENA Corpus — Bounded O(1)-RAM Streaming I/O)

Tested on **6 real ~1.0 GiB FASTQ datasets** (15.53M reads, 2.70 billion bp) plus a **5.92 GiB (6.36 GB) single-file combined stress test** using 2 threads and 64 MB streaming blocks (`bench/bench_gb_scale.py`, `bench/bench_gb_variants.py`). Every lossless run was verified **100% SHA-256 byte-exact**; every `--bio` / `--bio-max` run was verified **100% bit-exact DNA multiset** with kernel-measured Peak RSS (`os.wait4` `ru_maxrss`).

#### Aggregate Lossless Performance Across All 6 GB-Scale Datasets (5.92 GiB / 6.36 GB)

| Compressor | Total Size | Ratio | Factor | Avg C MB/s | Avg D MB/s | Max Peak RSS (C / D) | Integrity |
|---|---:|---:|---:|---:|---:|---:|---|
| `pigz -6 (.fastq.gz)` | 2,085.80 MB | 34.41% | 2.91x | 17.6 | 108.6 | 25 / 25 MB | 6/6 SHA-256 EXACT |
| `zstd -3 (.fastq.zst)` | 2,088.94 MB | 34.46% | 2.90x | 164.2 | 150.5 | 58 / 25 MB | 6/6 SHA-256 EXACT |
| **HelixZ `-1` (fast lossless)** | **1,138.71 MB** | **18.78%** | **5.32x** | **24.0** | **18.8** | **337 / 336 MB** | **6/6 SHA-256 EXACT** |
| **HelixZ `-2` (default lossless)** | **1,113.93 MB** | **18.37%** | **5.44x** | **19.7** | **16.4** | **371 / 336 MB** | **6/6 SHA-256 EXACT** |
| **HelixZ `-1` (6.36 GB Single File)** | **1,140.40 MB** | **18.81%** | **5.32x** | **24.1** | **20.0** | **332 / 343 MB** | **SHA-256 EXACT** |

#### Per-Platform GB-Scale Breakdown (Lossless, Reference, and Biologically-Lossless)

| Dataset (~1.0 GiB Real ENA) | `pigz -6` | HelixZ `-2` (Lossless) | HelixZ `-2 -r K12` (Lossless) | HelixZ `--bio` (DNA-Exact) | HelixZ `--bio-max` (DNA-Exact) | Peak RSS (C / D) |
|---|---:|---:|---:|---:|---:|---:|
| **Illumina GAIIx 40-Q WGS** (`ERR022075`, 1.00 GiB) | 340.8 MB (3.00x) | **150.7 MB (6.79x)** | **130.5 MB (7.85x)** | **19.7 MB (52.07x)** | **15.0 MB (68.47x)** | 343–446 / 221–291 MB |
| **Illumina NovaSeq 4-bin WGS** (`DRR1089230`, 0.99 GiB) | 180.8 MB (5.60x) | **47.2 MB (21.49x)** | **42.3 MB (23.96x)** | **27.4 MB (36.99x)** | **27.4 MB (36.99x)** | 312–465 / 222–297 MB |
| **Human HiSeq 2500 RNA-Seq** (`DRR015204`, 1.00 GiB) | 301.5 MB (3.40x) | **142.5 MB (7.19x)** | *(ref-free)* | **64.9 MB (15.78x)** | *(same, ref-free)* | 315–455 / 204–328 MB |
| **Oxford Nanopore MinION** (`DRR1077572`, 1.00 GiB) | 529.5 MB (1.93x) | **354.1 MB (2.89x)** | **349.9 MB (2.93x)** | **328.7 MB (3.12x)** | **151.6 MB (6.75x)** | 354–498 / 320–347 MB |
| **PacBio Sequel II HiFi 92-Q** (`SRR23036722`, 0.93 GiB) | 425.3 MB (2.24x) | **241.5 MB (3.95x)** | **225.6 MB (4.22x)** | **55.0 MB (17.34x)** | **18.5 MB (51.44x)** | 313–451 / 271–324 MB |
| **Human HiSeq 2500 WGS** (`DRR016833`, 1.00 GiB) | 307.9 MB (3.33x) | **178.1 MB (5.75x)** | *(ref-free)* | **95.8 MB (10.69x)** | *(same, ref-free)* | 320–455 / 234–336 MB |

#### GB-Scale End-to-End Variant Calling Fidelity (183,682 Real Biological Variants, ~80x–115x Coverage)

| 1.0 GiB Dataset & Reference | Mode | Comp Size | Raw Factor | vs `pigz -6` | Truth Variants | All-Variant F1 | SNP F1 | Indel F1 | TP / FP / FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Illumina GAIIx 40-Q vs BL21** (1.00 GiB) | `-r BL21 --bio` | **37.85 MB** | **27.05x** | **9.0x** | 31,185 | **0.99987** | **0.99990** | **0.99606** | 31,179 / 2 / 6 |
| **Illumina GAIIx 40-Q vs BL21** (1.00 GiB) | `-r BL21 --bio-max` | **24.12 MB** | **42.45x** | **14.1x** | 31,185 | **0.99979** | **0.99982** | **0.99606** | 31,174 / 2 / 11 |
| **Illumina NovaSeq 4-bin vs K-12** (0.99 GiB) | `-r K12 --bio` / `--bio-max` | **27.39 MB** | **36.99x** | **6.6x** | 53,248 | **0.99979** | **0.99980** | **0.99876** | 53,237 / 11 / 11 |
| **PacBio HiFi 92-Q vs BL21** (0.93 GiB) | `-r BL21 --bio` | **123.99 MB** | **7.69x** | **3.4x** | 38,208 | **0.99972** | **0.99972** | **1.00000** | 38,201 / 14 / 7 |
| **PacBio HiFi 92-Q vs BL21** (0.93 GiB) | `-r BL21 --bio-max` | **43.75 MB** | **21.78x** | **9.7x** | 38,208 | **0.99654** | **0.99654** | **1.00000** | 38,190 / 247 / 18 |
| **ONT MinION 50-Q vs K-12** (1.00 GiB) | `-r K12 --bio` | **328.68 MB** | **3.12x** | **1.6x** | 61,041 | **0.99880** | **0.99880** | **1.00000** | 60,961 / 66 / 80 |
| **ONT MinION 50-Q vs K-12** (1.00 GiB) | `-r K12 --bio-max` | **151.59 MB** | **6.75x** | **3.5x** | 61,041 | **0.99549** | **0.99549** | **1.00000** | 60,706 / 215 / 335 |

### 7. Native BAM, CRAM & VCF Compression (`bench/test_bam_cram_vcf.py`)

#### BAM & CRAM (Real ENA Alignments via `minimap2` + `samtools sort`, 100% Raw-BAM SHA-256 Bit-Exact + `samtools quickcheck`)

| Dataset | BAM (BGZF) | CRAM 3.0 | CRAM 3.1 | HelixZ `-2` (ref-free) | **HelixZ `-2 -r`** | HelixZ `-0` | **vs CRAM 3.1** | **vs BAM** | C / D MB/s (`-2 -r`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Illumina WGS** (`ERR022075`) | 4,934.8 KB | 2,855.3 KB | 2,797.0 KB | 2,941.3 KB | **2,021.6 KB** | 3,672.5 KB | **-27.7%** | **2.44x** | 32.7 / 13.5 |
| **NovaSeq 4-bin** (`DRR1089230`) | 2,345.7 KB | 1,226.0 KB | 1,169.7 KB | 1,203.6 KB | **875.4 KB** | 1,862.1 KB | **-25.2%** | **2.68x** | 39.6 / 20.8 |
| **PacBio HiFi** (`SRR23036722`) | 6,157.5 KB | 4,167.2 KB | 4,100.7 KB | 4,804.1 KB | **3,685.5 KB** | 5,978.7 KB | **-10.1%** | **1.67x** | 15.0 / 7.9 |
| **ONT MinION** (`DRR1077572`) | 7,704.2 KB | 5,061.5 KB | 5,062.6 KB | 5,594.6 KB | **4,899.9 KB** | 6,131.1 KB | **-3.2%** | **1.57x** | 13.6 / 7.6 |

- **Direct CRAM transcoding**: `CRAM (2,855.3 KB)` → `HelixZ -2 -r (2,050.1 KB)` → restored `.cram` & `.bam` verified **100% SAM SHA-256 exact** (`samtools view --no-PG -h`).

#### VCF & `.vcf.gz` (100% SHA-256 Byte-Exact, Direct `.vcf.gz` Input & `bcftools`-Compatible BGZF Output)

| VCF Dataset | Raw VCF | `vcf.gz` (BGZF) | `BCF` (`bcftools`) | `zstd -3` | **HelixZ** | **vs `vcf.gz`** | **vs `BCF`** | C / D MB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real *E. coli* BL21** (`bcftools`, 1 samp) | 1,864.1 KB | 185.6 KB | 200.1 KB | 196.9 KB | **84.9 KB** | **2.19x** | **2.36x** | 31.6 / 29.9 |
| **Cohort 100s × 10k** (`GT:AD:DP:GQ:PL`) | 25,461.3 KB | 2,063.3 KB | 3,684.1 KB | 3,057.2 KB | **1,589.0 KB** | **1.30x** | **2.32x** | 36.3 / 26.6 |
| **Cohort 100s × 10k** (Phased `GT` PBWT) | 4,452.3 KB | 419.3 KB | 332.3 KB | 520.5 KB | **72.2 KB** | **5.81x** | **4.60x** | 41.6 / 31.4 |

## License

MIT. See [LICENSE](LICENSE).
