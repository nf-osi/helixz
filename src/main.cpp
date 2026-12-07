#include "helixz_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <thread>
#include <future>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <memory>
#include <algorithm>

using namespace helixz;

static constexpr size_t DEFAULT_BLOCK_SIZE = 64 * 1024 * 1024; // 64 MB per block

static void print_usage(const char* prog) {
    std::cerr << "HelixZ - Ultra-Fast Lossless & Biologically-Lossless Genomic Compressor (FASTQ, BAM, CRAM, VCF)\n"
              << "Usage:\n"
              << "  " << prog << " c [-0|-1|-2|-3] [-r ref.fa|.hxi] [-q mode] [-H] [-R] [--bio|--bio-max] [-f] [-t N] [-b MB] [-v] <in.fq[.gz]|.bam|.cram|.vcf[.gz]|-> [<out.hxz|->]\n"
              << "  " << prog << " c --pe [options] <R1.fq[.gz]> <R2.fq[.gz]> [<out.pe.fq.hxz|->]\n"
              << "  " << prog << " d [-r ref.fa|.hxi] [--reads START-END] [-f] [-t N] [-v] <in.hxz|-> [<out.fq[.gz]|.bam|.cram|.vcf[.gz]|->]\n"
              << "  " << prog << " d --pe [-r ref.fa|.hxi] [-f] [-t N] [-v] <in.hxz|-> [<R1_out.fq[.gz]> <R2_out.fq[.gz]>]\n"
              << "  " << prog << " t [--quick] [-r ref.fa|.hxi] [-t N] <in.hxz|->          Verify integrity (SHA-256 + CRC32; --quick skips decode)\n"
              << "  " << prog << " info [-v] <in.hxz>                                      Inspect metadata & SHA-256 digests in O(1)\n"
              << "  " << prog << " slice --reads START-END [-r ref] [-f] [-t N] <in.hxz> <out>  Extract 0-based record range [START,END)\n"
              << "  " << prog << " index [--minimizer] [-f] <ref.fa[,ref2.fa,...]> [<out.hxi>]  Build reusable binary reference index\n"
              << "\nOutput Naming & Safety:\n"
              << "  When <out> is omitted on 'c', typed compound extensions are auto-generated\n"
              << "  (.fastq.hxz/.fq.hxz, .pe.fastq.hxz, .bam.hxz, .cram.hxz, .vcf.hxz) so file\n"
              << "  types are distinguishable without decompressing. Source files are always\n"
              << "  preserved; existing outputs are never overwritten unless -f / --force is set.\n"
              << "\nLossless Options (100% SHA-256 byte-exact by default):\n"
              << "  -0            Ultra-fast mode (static 4-way rANS + 2-bit DNA; zstd-class speed)\n"
              << "  -1            Fast mode (higher speed, slightly lower compression)\n"
              << "  -2            High compression mode (default)\n"
              << "  -3            Ultra mode (13-model PAQ/CMIX logistic quality mixer + K-Means + DNA 5-mer)\n"
              << "  -r <REF>      Reference/pangenome FASTA(s) (comma-separated) or pre-built .hxi index\n"
              << "  --pe          Native dual-file paired-end FASTQ mode (interleaves R1+R2 on c, splits on d)\n"
              << "\nBiologically-Lossless & Reordering Options (FASTQ; DNA stays 100% bit-exact!):\n"
              << "  -q <mode>     Quality mode: lossless (default), rta4, bio, bio-max\n"
              << "  -H            Canonical sequential read headers (@1, @2, ... and +; 0 header bytes)\n"
              << "  -R            Reorder reads (coordinate-order with -r; minimizer-cluster ref-free)\n"
              << "  --bio         Preset: -q bio -H (plus -R when -r is provided)\n"
              << "  --bio-max     Preset: -q bio-max -H (plus -R when -r is provided)\n"
              << "\nGeneral Options:\n"
              << "  -f, --force   Overwrite existing output file(s) (never overwrites an input file in place)\n"
              << "  --reads S-E   Extract 0-based half-open record range [S, E) (use S- for open end)\n"
              << "  -t <N>        Number of threads (default: hardware concurrency)\n"
              << "  -b <MB>       Block size in MB (default: 64)\n"
              << "  -v            Verbose diagnostics / per-block table\n";
}

// Buffered reader over TransparentReader (handles plain files, .gz/.bam BGZF, and stdin)
struct StreamFastqReader {
    TransparentReader tr;
    std::vector<uint8_t> buf;
    size_t pos = 0;
    bool eof = false;

    bool open(const std::string& path) {
        buf.clear();
        pos = 0;
        eof = false;
        return tr.open(path);
    }

    bool open_fd(int fd) {
        buf.clear();
        pos = 0;
        eof = false;
        return tr.open_fd(fd);
    }

    void refill(size_t min_bytes = 4 * 1024 * 1024) {
        if (eof) return;
        if (pos > 0 && (pos >= buf.size() || pos >= 4 * 1024 * 1024)) {
            size_t rem = buf.size() - pos;
            if (rem > 0) std::memmove(buf.data(), buf.data() + pos, rem);
            buf.resize(rem);
            pos = 0;
        }
        size_t old_sz = buf.size();
        buf.resize(old_sz + min_bytes);
        size_t got = tr.read(buf.data() + old_sz, min_bytes);
        buf.resize(old_sz + got);
        if (got < min_bytes) eof = true;
    }

    std::pair<const uint8_t*, size_t> peek_initial(size_t min_bytes = 65536) {
        if (buf.size() - pos < min_bytes && !eof) refill(min_bytes);
        return {buf.data() + pos, buf.size() - pos};
    }

    // Read exact n bytes (used for binary BAM stream)
    size_t read_bytes(uint8_t* dst, size_t n) {
        size_t got = 0;
        while (got < n) {
            if (pos < buf.size()) {
                size_t take = std::min(n - got, buf.size() - pos);
                std::memcpy(dst + got, buf.data() + pos, take);
                pos += take;
                got += take;
            } else {
                if (eof) break;
                refill(std::max<size_t>(4 * 1024 * 1024, n - got));
            }
        }
        return got;
    }

    // Read one 4-line FASTQ record into dst; returns false at clean EOF
    bool read_record(std::vector<uint8_t>& dst, bool ensure_trailing_nl = false) {
        if (pos >= buf.size()) refill();
        if (pos >= buf.size()) return false;
        size_t start_dst = dst.size();
        for (int line = 0; line < 4; ++line) {
            while (true) {
                if (pos < buf.size()) {
                    const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(buf.data() + pos, '\n', buf.size() - pos));
                    if (nl) {
                        size_t next_p = static_cast<size_t>((nl + 1) - buf.data());
                        dst.insert(dst.end(), buf.data() + pos, buf.data() + next_p);
                        pos = next_p;
                        break;
                    }
                    dst.insert(dst.end(), buf.data() + pos, buf.data() + buf.size());
                    pos = buf.size();
                }
                if (eof) {
                    if (dst.size() == start_dst) return false;
                    if (ensure_trailing_nl && dst.back() != '\n') dst.push_back('\n');
                    return true;
                }
                refill();
            }
        }
        return true;
    }

    // Read a line-aligned chunk (used for streaming VCF / VCF.gz; ensures block 0 includes complete '#' header!)
    bool read_line_chunk(size_t target_size, std::vector<uint8_t>& chunk_out, bool ensure_past_vcf_header = false) {
        chunk_out.clear();
        if (pos >= buf.size()) refill(std::max<size_t>(4 * 1024 * 1024, std::min<size_t>(target_size + 65536, 16 * 1024 * 1024)));
        if (pos >= buf.size()) return false;

        constexpr size_t IO_STEP = 4 * 1024 * 1024;
        while (!eof && (buf.size() - pos) <= target_size) {
            size_t need = std::max(IO_STEP, target_size - (buf.size() - pos) + 65536);
            refill(need);
        }
        if (pos >= buf.size()) return false;
        if (eof && (buf.size() - pos) <= target_size) {
            chunk_out.assign(buf.data() + pos, buf.data() + buf.size());
            pos = buf.size();
            return !chunk_out.empty();
        }

        size_t cur = pos;
        size_t target_abs = pos + target_size;
        bool in_hdr = ensure_past_vcf_header;
        while (cur < target_abs || in_hdr) {
            while (true) {
                if (cur < buf.size()) {
                    const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(buf.data() + cur, '\n', buf.size() - cur));
                    if (nl) {
                        if (in_hdr && buf[cur] != '#') in_hdr = false;
                        cur = static_cast<size_t>((nl + 1) - buf.data());
                        break;
                    }
                }
                if (eof) {
                    chunk_out.assign(buf.data() + pos, buf.data() + buf.size());
                    pos = buf.size();
                    return !chunk_out.empty();
                }
                size_t rel_cur = cur - pos;
                refill(IO_STEP);
                cur = pos + rel_cur;
                target_abs = pos + target_size;
            }
            if (cur >= target_abs && !in_hdr) break;
        }
        chunk_out.assign(buf.data() + pos, buf.data() + cur);
        pos = cur;
        return !chunk_out.empty();
    }

    // Read a chunk of ~target_size bytes aligned to 4-line FASTQ record boundaries
    bool read_chunk(size_t target_size, std::vector<uint8_t>& chunk_out) {
        chunk_out.clear();
        if (pos >= buf.size()) refill(std::max<size_t>(4 * 1024 * 1024, std::min<size_t>(target_size + 65536, 16 * 1024 * 1024)));
        if (pos >= buf.size()) return false;

        constexpr size_t IO_STEP = 4 * 1024 * 1024;
        while (!eof && (buf.size() - pos) <= target_size) {
            size_t need = std::max(IO_STEP, target_size - (buf.size() - pos) + 65536);
            refill(need);
        }

        if (pos >= buf.size()) return false;
        size_t avail = buf.size() - pos;
        if (eof && avail <= target_size) {
            chunk_out.assign(buf.data() + pos, buf.data() + buf.size());
            pos = buf.size();
            return !chunk_out.empty();
        }

        size_t cur = pos;
        size_t target_abs = pos + target_size;
        while (cur < target_abs) {
            bool forced_split = false;
            for (int l = 0; l < 4; ++l) {
                while (true) {
                    if (cur < buf.size()) {
                        const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(buf.data() + cur, '\n', buf.size() - cur));
                        if (nl) {
                            cur = static_cast<size_t>((nl + 1) - buf.data());
                            break;
                        }
                    }
                    if (eof) {
                        chunk_out.assign(buf.data() + pos, buf.data() + buf.size());
                        pos = buf.size();
                        return !chunk_out.empty();
                    }
                    if ((buf.size() - pos) >= target_size * 2) {
                        cur = target_abs;
                        forced_split = true;
                        break;
                    }
                    size_t rel_cur = cur - pos;
                    refill(IO_STEP);
                    cur = pos + rel_cur;
                    target_abs = pos + target_size;
                }
                if (forced_split) break;
            }
            if (forced_split) break;
        }

        chunk_out.assign(buf.data() + pos, buf.data() + cur);
        pos = cur;
        return !chunk_out.empty();
    }
};

// Unified uncompressed BAM stream reader (reads from TransparentReader on .bam, MMapFile, or FILE* pipe from samtools on .cram!)
struct RawBamStreamReader {
    StreamFastqReader* sr = nullptr;
    std::FILE* fp = nullptr;
    const uint8_t* mm_ptr = nullptr;
    size_t mm_size = 0;
    size_t mm_pos = 0;

    bool read_exact(void* dst, size_t n) {
        if (n == 0) return true;
        if (sr) return sr->read_bytes(static_cast<uint8_t*>(dst), n) == n;
        if (fp) return std::fread(dst, 1, n, fp) == n;
        if (mm_ptr) {
            if (mm_pos + n > mm_size) return false;
            std::memcpy(dst, mm_ptr + mm_pos, n);
            mm_pos += n;
            return true;
        }
        return false;
    }

    bool read_header(BamHeaderInfo& out) {
        out = BamHeaderInfo{};
        uint8_t magic[4] = {};
        if (!read_exact(magic, 4) || !is_bam_magic(magic, 4)) return false;
        uint32_t l_text = 0;
        if (!read_exact(&l_text, 4)) return false;
        std::vector<uint8_t> raw;
        raw.reserve(12 + l_text + 1024);
        raw.insert(raw.end(), magic, magic + 4);
        auto app = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            raw.insert(raw.end(), b, b + n);
        };
        app(&l_text, 4);
        if (l_text > 0) {
            size_t o = raw.size();
            raw.resize(o + l_text);
            if (!read_exact(raw.data() + o, l_text)) return false;
        }
        uint32_t n_ref = 0;
        if (!read_exact(&n_ref, 4)) return false;
        app(&n_ref, 4);
        out.ref_names.reserve(n_ref);
        out.ref_lens.reserve(n_ref);
        for (uint32_t i = 0; i < n_ref; ++i) {
            uint32_t l_name = 0;
            if (!read_exact(&l_name, 4) || l_name == 0) return false;
            app(&l_name, 4);
            size_t o = raw.size();
            raw.resize(o + l_name);
            if (!read_exact(raw.data() + o, l_name)) return false;
            out.ref_names.emplace_back(reinterpret_cast<const char*>(raw.data() + o), l_name - 1);
            uint32_t l_ref = 0;
            if (!read_exact(&l_ref, 4)) return false;
            app(&l_ref, 4);
            out.ref_lens.push_back(l_ref);
        }
        out.raw_bytes = std::move(raw);
        out.valid = true;
        return true;
    }

    // Read complete [uint32_t bsz][record] entries until >= target_size or EOF
    bool read_records_chunk(size_t target_size, std::vector<uint8_t>& out, bool& bad_trunc) {
        out.clear();
        bad_trunc = false;
        out.reserve(std::min<size_t>(target_size + 65536, 68 * 1024 * 1024));
        while (out.size() < target_size) {
            uint32_t bsz = 0;
            size_t got = 0;
            if (sr) got = sr->read_bytes(reinterpret_cast<uint8_t*>(&bsz), 4);
            else if (fp) got = std::fread(&bsz, 1, 4, fp);
            else if (mm_ptr) {
                got = std::min<size_t>(4, mm_size - mm_pos);
                if (got > 0) { std::memcpy(&bsz, mm_ptr + mm_pos, got); mm_pos += got; }
            }
            if (got == 0) break; // clean EOF
            if (got != 4 || bsz < 32) { bad_trunc = true; return false; }
            size_t o = out.size();
            out.resize(o + 4 + bsz);
            std::memcpy(out.data() + o, &bsz, 4);
            if (!read_exact(out.data() + o + 4, bsz)) { bad_trunc = true; return false; }
        }
        return !out.empty();
    }
};

// Interleave complete (R1[i], R2[i]) FASTQ record pairs into a ~target_size block
static bool read_next_pe_chunk(
    StreamFastqReader& r1, StreamFastqReader& r2,
    size_t target_size, std::vector<uint8_t>& chunk_out, bool& pe_mismatch)
{
    chunk_out.clear();
    chunk_out.reserve(target_size + 65536);
    while (chunk_out.size() < target_size) {
        bool ok1 = r1.read_record(chunk_out, true);
        size_t after1 = chunk_out.size();
        bool ok2 = r2.read_record(chunk_out, false);
        if (ok1 != ok2) {
            pe_mismatch = true;
            return false;
        }
        if (!ok1) break;
        if (chunk_out.size() > after1 && chunk_out.back() != '\n') {
            chunk_out.push_back('\n');
        }
    }
    return !chunk_out.empty();
}

static bool parse_reads_range(const std::string& spec, uint64_t& start_out, uint64_t& end_out) {
    if (spec.empty()) return false;
    size_t dash = spec.find('-');
    auto parse_u64 = [](const std::string& s, uint64_t& v) -> bool {
        if (s.empty()) return false;
        char* ep = nullptr;
        unsigned long long x = std::strtoull(s.c_str(), &ep, 10);
        if (!ep || *ep != '\0') return false;
        v = static_cast<uint64_t>(x);
        return true;
    };
    if (dash == std::string::npos) {
        uint64_t v = 0;
        if (!parse_u64(spec, v)) return false;
        start_out = v;
        end_out = v + 1;
        return true;
    }
    std::string a = spec.substr(0, dash);
    std::string b = spec.substr(dash + 1);
    if (a.empty()) start_out = 0;
    else if (!parse_u64(a, start_out)) return false;
    if (b.empty()) end_out = UINT64_MAX;
    else if (!parse_u64(b, end_out)) return false;
    return start_out <= end_out;
}

static uint32_t peek_block_num_reads(const uint8_t* ptr, uint32_t bsz) {
    if (bsz < 6) return 0;
    uint8_t bt = ptr[0];
    if (bt == 0 || bt == 2 || bt == 3) {
        size_t nr_off = 2 + ((ptr[1] & 128u) ? 8 : 0) + (bt == 3 ? 4 : 0);
        if (bsz >= nr_off + 4) {
            uint32_t nr = 0;
            std::memcpy(&nr, ptr + nr_off, 4);
            return nr;
        }
    } else if (bt == 4 || bt == 5) {
        uint32_t nr = 0;
        std::memcpy(&nr, ptr + 2, 4);
        return nr;
    } else if (bt == 6) {
        size_t nr_off = 2 + ((ptr[1] & 1u) ? 8 : 0);
        if (bsz >= nr_off + 4) {
            uint32_t nr = 0;
            std::memcpy(&nr, ptr + nr_off, 4);
            return nr;
        }
    }
    return 0;
}

static std::vector<std::string> split_comma_paths(const std::string& spec) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < spec.size()) {
        size_t comma = spec.find(',', start);
        std::string item = (comma == std::string::npos) ? spec.substr(start) : spec.substr(start, comma - start);
        if (!item.empty()) out.push_back(std::move(item));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

static bool validate_output_path(
    const std::string& out_path,
    const std::vector<std::string>& protected_inputs,
    bool force_overwrite,
    std::string& err_out)
{
    if (out_path.empty() || out_path == "-") return true;
    for (const auto& in : protected_inputs) {
        if (paths_refer_to_same_file(in, out_path)) {
            err_out = "Error: refusing to overwrite input file '" + out_path + "' in place";
            return false;
        }
    }
    if (!force_overwrite && output_path_exists_regular(out_path)) {
        err_out = "Error: output file '" + out_path + "' already exists (use -f / --force to overwrite)";
        return false;
    }
    return true;
}

static std::string strip_gz_suffix(const std::string& path) {
    if (ends_with_ci(path, ".gz")) return path.substr(0, path.size() - 3);
    if (ends_with_ci(path, ".bgz")) return path.substr(0, path.size() - 4);
    return path;
}

static std::string derive_compress_output_path(const std::string& in_path, InputFormat fmt) {
    std::string base = strip_gz_suffix(in_path);
    switch (fmt) {
        case InputFormat::BAM:
            return ends_with_ci(base, ".bam") ? (base + ".hxz") : (base + ".bam.hxz");
        case InputFormat::CRAM:
            return ends_with_ci(base, ".cram") ? (base + ".hxz") : (base + ".cram.hxz");
        case InputFormat::VCF:
            return ends_with_ci(base, ".vcf") ? (base + ".hxz") : (base + ".vcf.hxz");
        case InputFormat::FASTQ:
        default:
            if (ends_with_ci(base, ".fastq") || ends_with_ci(base, ".fq")) return base + ".hxz";
            return base + ".fastq.hxz";
    }
}

static std::string derive_pe_compress_output_path(const std::string& r1_path) {
    std::string base = strip_gz_suffix(r1_path);
    std::string ext = ".fastq";
    if (ends_with_ci(base, ".fastq")) {
        ext = base.substr(base.size() - 6);
        base.resize(base.size() - 6);
    } else if (ends_with_ci(base, ".fq")) {
        ext = base.substr(base.size() - 3);
        base.resize(base.size() - 3);
    }
    size_t slash = base.find_last_of("/\\");
    std::string dir = (slash == std::string::npos) ? "" : base.substr(0, slash + 1);
    std::string name = (slash == std::string::npos) ? base : base.substr(slash + 1);
    if (name.size() > 7 && ends_with_ci(name, "_R1_001")) {
        name = name.substr(0, name.size() - 7) + "_001";
    } else {
        for (const char* suf : {"_R1", ".R1", "-R1", "_1", ".1", "-1"}) {
            std::string s(suf);
            if (name.size() > s.size() && ends_with_ci(name, s)) {
                name.resize(name.size() - s.size());
                break;
            }
        }
    }
    return dir + name + ".pe" + ext + ".hxz";
}

static std::string derive_decompress_output_path(
    const std::string& in_path, bool is_vcf, bool is_bam, bool is_cram)
{
    bool had_hxz = ends_with_ci(in_path, ".hxz");
    std::string stem = had_hxz ? in_path.substr(0, in_path.size() - 4) : in_path;
    if (is_vcf) {
        if (had_hxz && (ends_with_ci(stem, ".vcf") || ends_with_ci(stem, ".vcf.gz"))) return stem;
        return stem + ".vcf";
    }
    if (is_cram) {
        if (had_hxz && ends_with_ci(stem, ".cram")) return stem;
        return stem + ".cram";
    }
    if (is_bam) {
        if (had_hxz && (ends_with_ci(stem, ".bam") || ends_with_ci(stem, ".cram"))) return stem;
        return stem + ".bam";
    }
    if (had_hxz && (ends_with_ci(stem, ".fastq") || ends_with_ci(stem, ".fq"))) return stem;
    return stem + ".fastq";
}

static std::pair<std::string, std::string> derive_pe_decompress_output_paths(const std::string& in_path) {
    std::string stem = ends_with_ci(in_path, ".hxz") ? in_path.substr(0, in_path.size() - 4) : in_path;
    std::string ext = ".fastq";
    if (ends_with_ci(stem, ".fastq")) {
        ext = stem.substr(stem.size() - 6);
        stem.resize(stem.size() - 6);
    } else if (ends_with_ci(stem, ".fq")) {
        ext = stem.substr(stem.size() - 3);
        stem.resize(stem.size() - 3);
    }
    for (const char* suf : {".pe", "_pe", "-pe"}) {
        std::string s(suf);
        if (stem.size() > s.size() && ends_with_ci(stem, s)) {
            stem.resize(stem.size() - s.size());
            break;
        }
    }
    return {stem + "_R1" + ext, stem + "_R2" + ext};
}

static std::string derive_index_output_path(const std::string& ref_spec) {
    auto refs = split_comma_paths(ref_spec);
    std::string first = refs.empty() ? ref_spec : refs[0];
    std::string base = strip_gz_suffix(first);
    for (const char* suf : {".fasta", ".fa", ".fna"}) {
        std::string s(suf);
        if (base.size() > s.size() && ends_with_ci(base, s)) {
            base.resize(base.size() - s.size());
            break;
        }
    }
    return base + ".hxi";
}

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;
    size_t block_size = DEFAULT_BLOCK_SIZE;
    bool verbose = false;
    bool force_overwrite = false;
    int level = 2;
    std::string ref_arg;
    QualLossyMode qmode = QualLossyMode::LOSSLESS;
    bool canonical_hdr = false;
    bool reorder_by_coord = false;
    bool preset_bio = false;
    bool pe_mode = false;
    bool force_minimizer = false;
    bool quick_verify = false;
    bool slice_active = false;
    uint64_t slice_start = 0, slice_end = UINT64_MAX;

    std::vector<std::string> pos_args;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-t" && i + 1 < argc) {
            threads = std::max(1, std::atoi(argv[++i]));
        } else if (a == "-b" && i + 1 < argc) {
            block_size = static_cast<size_t>(std::max(1, std::atoi(argv[++i]))) * 1024 * 1024;
        } else if (a == "-r" && i + 1 < argc) {
            ref_arg = argv[++i];
        } else if (a == "-q" && i + 1 < argc) {
            std::string qv = argv[++i];
            if (qv == "lossless") qmode = QualLossyMode::LOSSLESS;
            else if (qv == "rta4") qmode = QualLossyMode::RTA4;
            else if (qv == "bio") qmode = QualLossyMode::BIO;
            else if (qv == "bio-max") qmode = QualLossyMode::BIO_MAX;
            else { std::cerr << "Error: unknown -q mode: " << qv << "\n"; return 1; }
        } else if (a == "-H") {
            canonical_hdr = true;
        } else if (a == "-R") {
            reorder_by_coord = true;
        } else if (a == "--bio") {
            qmode = QualLossyMode::BIO;
            canonical_hdr = true;
            preset_bio = true;
        } else if (a == "--bio-max") {
            qmode = QualLossyMode::BIO_MAX;
            canonical_hdr = true;
            preset_bio = true;
        } else if (a == "--pe") {
            pe_mode = true;
        } else if (a == "--minimizer") {
            force_minimizer = true;
        } else if (a == "--quick") {
            quick_verify = true;
        } else if (a == "-f" || a == "--force") {
            force_overwrite = true;
        } else if (a == "--reads" && i + 1 < argc) {
            if (!parse_reads_range(argv[++i], slice_start, slice_end)) {
                std::cerr << "Error: invalid --reads range (expected START-END)\n";
                return 1;
            }
            slice_active = true;
        } else if (a == "-0") {
            level = 0;
        } else if (a == "-1") {
            level = 1;
        } else if (a == "-2") {
            level = 2;
        } else if (a == "-3") {
            level = 3;
        } else if (a == "-v") {
            verbose = true;
        } else {
            pos_args.push_back(a);
        }
    }

    if (preset_bio && !ref_arg.empty()) {
        reorder_by_coord = true;
    }

    // =========================================================================
    // Subcommand: index <ref.fa[,ref2.fa,...]> [<out.hxi>]
    // =========================================================================
    if (mode == "index") {
        if (pos_args.size() != 1 && pos_args.size() != 2) {
            print_usage(argv[0]);
            return 1;
        }
        std::string out_hxi = (pos_args.size() == 2) ? pos_args[1] : derive_index_output_path(pos_args[0]);
        std::string path_err;
        if (!validate_output_path(out_hxi, split_comma_paths(pos_args[0]), force_overwrite, path_err)) {
            std::cerr << path_err << "\n";
            return 1;
        }
        auto t0 = std::chrono::steady_clock::now();
        std::string ref_graph;
        uint64_t ref_hash = 0;
        if (!RefPanGraphCodec::load_pangenome_paths(pos_args[0], ref_graph, ref_hash)) {
            std::cerr << "Error: failed loading reference/pangenome FASTA(s): " << pos_args[0] << "\n";
            return 1;
        }
        RefPanGraphCodec::BaseRefIndex idx;
        idx.force_minimizer = force_minimizer;
        idx.build(ref_graph);
        if (!idx.save_hxi(out_hxi, ref_hash)) {
            std::cerr << "Error: failed writing index file: " << out_hxi << "\n";
            return 1;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "Indexed %llu bp (%s) -> %s in %.2fs (hash=%016llx)\n",
            (unsigned long long)ref_graph.size(),
            idx.is_minimizer ? "minimizer w=10,k=19" : "dense k=13",
            out_hxi.c_str(), secs, (unsigned long long)ref_hash);
        return 0;
    }

    // =========================================================================
    // Subcommand: info <in.hxz>
    // =========================================================================
    if (mode == "info") {
        if (pos_args.size() != 1) {
            print_usage(argv[0]);
            return 1;
        }
        const std::string& in_path = pos_args[0];
        uint64_t file_sz = 0;
        ArchiveFooter footer = ArchiveFooter::parse_from_file(in_path, &file_sz);
        if (!footer.valid) {
            MMapFile mm;
            if (!mm.open_ro(in_path) || mm.size < 8 || std::memcmp(mm.data, ARCHIVE_MAGIC, 4) != 0) {
                std::cerr << "Error: invalid or unreadable HelixZ archive: " << in_path << "\n";
                return 1;
            }
            file_sz = mm.size;
            uint32_t nb = 0;
            std::memcpy(&nb, mm.data + 4, 4);
            size_t pos = 8;
            uint64_t tot_reads = 0;
            for (uint32_t i = 0; i < nb && pos + 4 <= mm.size; ++i) {
                uint32_t bsz = 0;
                std::memcpy(&bsz, mm.data + pos, 4); pos += 4;
                if (pos + bsz > mm.size) break;
                tot_reads += peek_block_num_reads(mm.data + pos, bsz);
                pos += bsz;
            }
            std::printf("Archive:    %s (legacy HXZ1 without HXZF footer)\n", in_path.c_str());
            std::printf("File size:  %llu bytes\n", (unsigned long long)file_sz);
            std::printf("Blocks:     %u\n", nb);
            std::printf("Records:    %llu\n", (unsigned long long)tot_reads);
            return 0;
        }

        uint64_t tot_raw = 0, tot_reads = 0, tot_bases = 0;
        for (const auto& e : footer.blocks) {
            tot_raw += e.raw_bytes;
            tot_reads += e.num_reads;
            tot_bases += e.total_bases;
        }
        bool is_vcf = (footer.flags & FFLAG_FMT_VCF) != 0;
        bool is_cram = (footer.flags & FFLAG_FMT_CRAM) != 0;
        bool is_bam = (footer.flags & FFLAG_FMT_BAM) != 0;
        bool is_pe = (footer.flags & FFLAG_PE_INTERLEAVED) != 0;
        const char* fmt_name = is_vcf ? "VCF"
                             : (is_cram ? "CRAM"
                             : (is_bam ? "BAM"
                             : (is_pe ? "FASTQ (paired-end)" : "FASTQ")));
        double ratio = tot_raw > 0 ? (100.0 * static_cast<double>(file_sz) / static_cast<double>(tot_raw)) : 0.0;
        std::printf("Archive:      %s (HXZ1 + HXZF seekable index)\n", in_path.c_str());
        std::printf("Format:       %s\n", fmt_name);
        std::printf("File size:    %llu bytes (%.2f MB)\n", (unsigned long long)file_sz, file_sz / (1024.0 * 1024.0));
        std::printf("Raw size:     %llu bytes (%.2f MB)\n", (unsigned long long)tot_raw, tot_raw / (1024.0 * 1024.0));
        std::printf("Ratio:        %.2f%% (%.2fx)\n", ratio, file_sz > 0 ? (static_cast<double>(tot_raw) / file_sz) : 0.0);
        std::printf("Blocks:       %zu\n", footer.blocks.size());
        if (is_vcf) {
            uint64_t nsamp = footer.blocks.empty() ? 0 : footer.blocks[0].total_bases;
            std::printf("Variants:     %llu\n", (unsigned long long)tot_reads);
            std::printf("Samples:      %llu\n", (unsigned long long)nsamp);
        } else if (is_bam) {
            std::printf("Alignments:   %llu\n", (unsigned long long)tot_reads);
            std::printf("Bases:        %llu\n", (unsigned long long)tot_bases);
        } else {
            std::printf("Reads:        %llu\n", (unsigned long long)tot_reads);
            std::printf("Bases:        %llu\n", (unsigned long long)tot_bases);
        }
        std::printf("Flags:       ");
        const uint32_t non_lossless_mask = ~(FFLAG_FMT_VCF | FFLAG_FMT_BAM | FFLAG_FMT_CRAM | FFLAG_HAS_SHA256_RAW | FFLAG_HAS_SHA256_COMP);
        if ((footer.flags & non_lossless_mask) == 0) std::printf(" lossless");
        if (footer.flags & FFLAG_FAST0) std::printf(" fast-0");
        if (footer.flags & FFLAG_PE_INTERLEAVED) std::printf(" paired-end");
        if (footer.flags & FFLAG_HAS_REF) std::printf(" reference");
        if (footer.flags & FFLAG_LOSSY_BIO) std::printf(" bio/reordered");
        if (footer.has_sha256_raw() || footer.has_sha256_comp()) std::printf(" sha256");
        std::printf("\n");
        if (footer.has_sha256_raw()) {
            std::printf("Raw SHA-256:  %s\n", Sha256::hex(footer.sha256_raw).c_str());
        }
        if (footer.has_sha256_comp()) {
            std::printf("Arch SHA-256: %s\n", Sha256::hex(footer.sha256_comp).c_str());
        }

        if (verbose) {
            std::printf("\nBlock  Offset        CompBytes    RawBytes     Records     Bases/Samp   CRC32\n");
            for (size_t i = 0; i < footer.blocks.size(); ++i) {
                const auto& e = footer.blocks[i];
                std::printf("%-6zu %-13llu %-12u %-12llu %-11llu %-12llu %08x\n",
                    i,
                    (unsigned long long)e.comp_off,
                    e.comp_sz,
                    (unsigned long long)e.raw_bytes,
                    (unsigned long long)e.num_reads,
                    (unsigned long long)e.total_bases,
                    e.crc32_raw);
            }
        }
        return 0;
    }

    // Lazy reference loaders (FASTQ uses RefPanGraphCodec/.hxi; BAM/CRAM uses named RefContigSet)
    std::string ref_graph;
    uint64_t ref_hash = 0;
    const std::string* ref_ptr = nullptr;
    RefPanGraphCodec::BaseRefIndex base_ref_idx;
    const RefPanGraphCodec::BaseRefIndex* base_idx_ptr = nullptr;
    RefContigSet ref_contigs;

    auto ensure_fastq_ref = [&](bool for_compress) -> bool {
        if (ref_arg.empty() || ref_ptr != nullptr) return true;
        bool is_hxi = (ref_arg.find(',') == std::string::npos) && RefPanGraphCodec::BaseRefIndex::is_hxi_file(ref_arg);
        if (is_hxi) {
            if (!base_ref_idx.load_hxi(ref_arg, ref_graph, ref_hash, /*load_index=*/for_compress)) {
                std::cerr << "Error: failed loading HelixZ reference index (.hxi): " << ref_arg << "\n";
                return false;
            }
            ref_ptr = &ref_graph;
            if (for_compress) base_idx_ptr = &base_ref_idx;
        } else {
            if (!RefPanGraphCodec::load_pangenome_paths(ref_arg, ref_graph, ref_hash)) {
                std::cerr << "Error: failed loading reference/pangenome FASTA(s): " << ref_arg << "\n";
                return false;
            }
            ref_ptr = &ref_graph;
            if (for_compress) {
                base_ref_idx.force_minimizer = force_minimizer;
                base_ref_idx.bind(*ref_ptr);
                base_idx_ptr = &base_ref_idx;
            }
        }
        return true;
    };

    auto ensure_bam_ref = [&]() -> bool {
        if (ref_arg.empty() || ref_contigs.loaded) return true;
        if (!ref_contigs.load_fasta_paths(ref_arg)) {
            std::cerr << "Error: failed loading reference FASTA(s) for BAM/CRAM: " << ref_arg << "\n";
            return false;
        }
        return true;
    };

    auto accum_stats = [](BlockStats& tot, const BlockStats& st) {
        tot.raw_bytes += st.raw_bytes;
        tot.num_reads += st.num_reads;
        tot.total_bases += st.total_bases;
        tot.len_bytes += st.len_bytes;
        tot.hdr_bytes += st.hdr_bytes;
        tot.dna_bytes += st.dna_bytes;
        tot.qual_bytes += st.qual_bytes;
        tot.meta_bytes += st.meta_bytes;
        tot.dna_ms += st.dna_ms;
        tot.qual_ms += st.qual_ms;
        tot.hdr_ms += st.hdr_ms;
    };

    // =========================================================================
    // Subcommand: c (Compress FASTQ / BAM / CRAM / VCF)
    // =========================================================================
    if (mode == "c") {
        bool valid_arity = pe_mode
            ? (pos_args.size() == 2 || pos_args.size() == 3)
            : (pos_args.size() == 1 || pos_args.size() == 2);
        if (!valid_arity) {
            print_usage(argv[0]);
            return 1;
        }
        const std::string& in_path = pos_args[0];
        const std::string& in_path2 = pe_mode ? pos_args[1] : pos_args[0];
        bool auto_out = pe_mode ? (pos_args.size() == 2) : (pos_args.size() == 1);
        std::string out_path = auto_out ? "" : (pe_mode ? pos_args[2] : pos_args[1]);

        if (auto_out && (in_path == "-" || (pe_mode && in_path2 == "-"))) {
            std::cerr << "Error: explicit output path (or '-') is required when reading from stdin\n";
            return 1;
        }

        std::vector<std::string> protected_inputs = split_comma_paths(ref_arg);
        protected_inputs.push_back(in_path);
        if (pe_mode) protected_inputs.push_back(in_path2);

        if (!auto_out) {
            std::string path_err;
            if (!validate_output_path(out_path, protected_inputs, force_overwrite, path_err)) {
                std::cerr << path_err << "\n";
                return 1;
            }
        }

        // 1. Open input & detect format (FASTQ / VCF / BAM / CRAM)
        InputFormat fmt = InputFormat::FASTQ;
        MMapFile mm;
        bool use_mmap = false;
        StreamFastqReader sr1, sr2;
        SafeSubprocessPipe cram_in;

        if (!pe_mode && in_path != "-" && is_cram_file(in_path)) {
            fmt = InputFormat::CRAM;
            if (auto_out) {
                out_path = derive_compress_output_path(in_path, fmt);
                std::string path_err;
                if (!validate_output_path(out_path, protected_inputs, force_overwrite, path_err)) {
                    std::cerr << path_err << "\n";
                    return 1;
                }
            }
            std::vector<std::string> args = {"samtools", "view", "--no-PG", "-u", "-@", std::to_string(std::max(1, threads))};
            if (!ref_arg.empty()) { args.push_back("-T"); args.push_back(ref_arg); }
            args.push_back(in_path);
            if (!cram_in.open_read(args)) {
                std::cerr << "Error: failed spawning 'samtools view -u' to read CRAM input " << in_path << "\n";
                return 1;
            }
        } else {
            if (!pe_mode && in_path != "-") {
                if (mm.open_ro(in_path)) {
                    if (mm.is_gzip()) {
                        mm.close_now(); // Transparently inflate .fastq.gz / .vcf.gz / .bam (BGZF) via zlib!
                    } else {
                        use_mmap = true;
                        if (is_bam_magic(mm.data, mm.size)) fmt = InputFormat::BAM;
                        else if (is_vcf_magic(mm.data, mm.size)) fmt = InputFormat::VCF;
                    }
                }
            }
            if (!use_mmap) {
                if (!sr1.open(in_path)) {
                    std::cerr << "Error: cannot open input file " << in_path << "\n";
                    return 1;
                }
                if (pe_mode) {
                    if (!sr2.open(in_path2)) {
                        std::cerr << "Error: cannot open R2 input file " << in_path2 << "\n";
                        return 1;
                    }
                } else {
                    auto [pk, pk_n] = sr1.peek_initial();
                    if (is_bam_magic(pk, pk_n)) fmt = InputFormat::BAM;
                    else if (is_vcf_magic(pk, pk_n)) fmt = InputFormat::VCF;
                }
            }
            if (auto_out) {
                out_path = pe_mode
                    ? derive_pe_compress_output_path(in_path)
                    : derive_compress_output_path(in_path, fmt);
                std::string path_err;
                if (!validate_output_path(out_path, protected_inputs, force_overwrite, path_err)) {
                    std::cerr << path_err << "\n";
                    return 1;
                }
            }
        }

        // Load appropriate reference representation for detected format
        if (fmt == InputFormat::BAM || fmt == InputFormat::CRAM) {
            if (!ensure_bam_ref()) {
                if (fmt == InputFormat::CRAM) cram_in.close_and_wait();
                return 1;
            }
        } else if (fmt == InputFormat::FASTQ) {
            if (!ensure_fastq_ref(true)) return 1;
        }

        bool out_is_stdout = (out_path == "-");
        std::FILE* fout = out_is_stdout ? stdout : std::fopen(out_path.c_str(), "wb");
        if (!fout) {
            std::cerr << "Error: cannot open output file " << out_path << "\n";
            if (fmt == InputFormat::CRAM) cram_in.close_and_wait();
            return 1;
        }
        if (!out_is_stdout) std::setvbuf(fout, nullptr, _IOFBF, 1 << 20);

        uint32_t hdr_nblocks = out_is_stdout ? STREAMING_NBLOCKS : 0u;
        bool io_ok = write_all_fp(fout, ARCHIVE_MAGIC, 4) && write_all_fp(fout, &hdr_nblocks, sizeof(hdr_nblocks));
        uint64_t cur_off = 8;
        uint32_t nblocks = 0;
        BlockStats tot{};

        ArchiveFooter footer;
        footer.flags = 0;
        if (fmt == InputFormat::VCF) footer.flags |= FFLAG_FMT_VCF;
        if (fmt == InputFormat::BAM) footer.flags |= FFLAG_FMT_BAM;
        if (fmt == InputFormat::CRAM) footer.flags |= (FFLAG_FMT_BAM | FFLAG_FMT_CRAM);
        if (pe_mode) footer.flags |= FFLAG_PE_INTERLEAVED;
        if ((fmt == InputFormat::FASTQ && ref_ptr && !ref_ptr->empty()) ||
            ((fmt == InputFormat::BAM || fmt == InputFormat::CRAM) && ref_contigs.loaded)) {
            footer.flags |= FFLAG_HAS_REF;
        }
        if (fmt == InputFormat::FASTQ && (qmode != QualLossyMode::LOSSLESS || canonical_hdr || reorder_by_coord)) {
            footer.flags |= FFLAG_LOSSY_BIO;
        }
        if (level == 0 && !(footer.flags & FFLAG_HAS_REF) && !canonical_hdr && fmt != InputFormat::VCF) {
            footer.flags |= FFLAG_FAST0;
        }

        const bool want_sha_raw = ((footer.flags & FFLAG_LOSSY_BIO) == 0);
        Sha256 sha_raw, sha_comp;
        std::future<void> sha_raw_fut;
        bool sha_raw_async = false;

        auto emit_block = [&](const std::vector<uint8_t>& cb, const BlockStats& st) -> bool {
            uint32_t bsz = static_cast<uint32_t>(cb.size());
            if (!write_all_fp(fout, &bsz, sizeof(bsz)) || !write_all_fp(fout, cb.data(), bsz)) {
                return false;
            }
            sha_comp.update(&bsz, sizeof(bsz));
            sha_comp.update(cb.data(), bsz);
            FooterBlockEntry fe;
            fe.comp_off = cur_off + 4;
            fe.comp_sz = bsz;
            fe.crc32_raw = st.crc32_raw;
            fe.raw_bytes = st.raw_bytes;
            fe.num_reads = st.num_reads;
            fe.total_bases = st.total_bases;
            footer.blocks.push_back(fe);
            cur_off += 4 + static_cast<uint64_t>(bsz);
            ++nblocks;
            accum_stats(tot, st);
            return true;
        };

        // ---------------------------------------------------------------------
        // Pipeline A: Native BAM / CRAM Compression
        // ---------------------------------------------------------------------
        if (fmt == InputFormat::BAM || fmt == InputFormat::CRAM) {
            RawBamStreamReader bam_r;
            if (fmt == InputFormat::CRAM) {
                if (!sr1.open_fd(fileno(cram_in.fp))) {
                    std::cerr << "Error: failed opening BGZF reader on CRAM stream\n";
                    if (!out_is_stdout) std::fclose(fout);
                    return 1;
                }
                bam_r.sr = &sr1;
            }
            else if (use_mmap) { bam_r.mm_ptr = mm.data; bam_r.mm_size = mm.size; }
            else bam_r.sr = &sr1;

            BamHeaderInfo bam_hdr;
            if (!bam_r.read_header(bam_hdr)) {
                std::cerr << "Error: invalid or truncated BAM/CRAM header\n";
                if (!out_is_stdout) std::fclose(fout);
                return 1;
            }
            if (want_sha_raw) {
                sha_raw.update(bam_hdr.raw_bytes.data(), bam_hdr.raw_bytes.size());
            }

            const size_t bam_blk_target = std::min<size_t>(block_size, 32 * 1024 * 1024);
            const int batch_cap = std::max(1, threads);
            bool first_block = true;
            bool bad_trunc = false;
            const RefContigSet* rcs_ptr = ref_contigs.loaded ? &ref_contigs : nullptr;

            while (io_ok) {
                std::vector<std::vector<uint8_t>> raw_batch;
                raw_batch.reserve(batch_cap);
                for (int b = 0; b < batch_cap; ++b) {
                    std::vector<uint8_t> chunk;
                    bool got = bam_r.read_records_chunk(bam_blk_target, chunk, bad_trunc);
                    if (bad_trunc) { io_ok = false; break; }
                    if (!got) break;
                    if (want_sha_raw) sha_raw.update(chunk.data(), chunk.size());
                    raw_batch.push_back(std::move(chunk));
                }
                if (!io_ok) break;
                if (raw_batch.empty()) {
                    if (first_block) {
                        // Header-only BAM (0 alignments): emit block 0 with header!
                        raw_batch.emplace_back();
                    } else {
                        break;
                    }
                }

                size_t nb = raw_batch.size();
                std::vector<std::vector<uint8_t>> comp_batch(nb);
                std::vector<BlockStats> st_batch(nb);
                std::atomic<bool> blk_ok{true};

                auto run_bam_blk = [&](size_t i, int sub_t, bool include_hdr) {
                    const uint8_t* hptr = include_hdr ? bam_hdr.raw_bytes.data() : nullptr;
                    size_t hlen = include_hdr ? bam_hdr.raw_bytes.size() : 0;
                    uint64_t nrecs = 0, tbases = 0;
                    if (!BamCodec::compress_block(
                            hptr, hlen, bam_hdr.ref_names,
                            raw_batch[i].data(), raw_batch[i].size(),
                            sub_t, level, rcs_ptr, comp_batch[i], nrecs, tbases)) {
                        blk_ok = false;
                        return;
                    }
                    st_batch[i].raw_bytes = hlen + raw_batch[i].size();
                    st_batch[i].num_reads = nrecs;
                    st_batch[i].total_bases = tbases;
                    uLong c = ::crc32(0L, Z_NULL, 0);
                    if (hlen > 0) c = ::crc32(c, hptr, static_cast<uInt>(hlen));
                    if (!raw_batch[i].empty()) {
                        const uint8_t* rp = raw_batch[i].data();
                        size_t rem = raw_batch[i].size();
                        while (rem > 0) {
                            uInt step = static_cast<uInt>(std::min<size_t>(rem, 1u << 30));
                            c = ::crc32(c, rp, step);
                            rp += step; rem -= step;
                        }
                    }
                    st_batch[i].crc32_raw = static_cast<uint32_t>(c);
                };

                if (nb == 1 || threads == 1) {
                    for (size_t i = 0; i < nb; ++i) {
                        run_bam_blk(i, threads, first_block && i == 0);
                    }
                } else {
                    int sub_t = std::max(1, threads / static_cast<int>(nb));
                    std::vector<std::future<void>> futs;
                    futs.reserve(nb);
                    for (size_t i = 0; i < nb; ++i) {
                        bool inc_h = (first_block && i == 0);
                        futs.push_back(std::async(std::launch::async, [&, i, inc_h]() {
                            run_bam_blk(i, sub_t, inc_h);
                        }));
                    }
                    for (auto& f : futs) f.get();
                }

                first_block = false;
                if (!blk_ok) { io_ok = false; break; }
                for (size_t i = 0; i < nb; ++i) {
                    if (!emit_block(comp_batch[i], st_batch[i])) { io_ok = false; break; }
                }
            }

            if (fmt == InputFormat::CRAM) {
                sr1.tr.close();
                if (!cram_in.close_and_wait()) {
                    std::cerr << "Error: samtools CRAM decoding failed (pass -r <ref.fa> if CRAM requires reference)\n";
                    if (!out_is_stdout) std::fclose(fout);
                    return 1;
                }
            }
            if (bad_trunc) {
                std::cerr << "Error: truncated BAM alignment record in input\n";
                if (!out_is_stdout) std::fclose(fout);
                return 1;
            }
        }
        // ---------------------------------------------------------------------
        // Pipeline B: Native VCF Compression (PBWT + Columnar INFO/FORMAT)
        // ---------------------------------------------------------------------
        else if (fmt == InputFormat::VCF) {
            if (use_mmap) {
                if (want_sha_raw) {
                    if (threads > 1) {
                        sha_raw_fut = std::async(std::launch::async, [&]() { sha_raw.update(mm.data, mm.size); });
                        sha_raw_async = true;
                    } else {
                        sha_raw.update(mm.data, mm.size);
                    }
                }
                // Split uncompressed VCF cleanly on '\n' boundaries (block 0 always past '#' header)
                std::vector<std::pair<size_t, size_t>> slices;
                size_t pos = 0;
                bool first = true;
                while (pos < mm.size) {
                    size_t target = std::min(mm.size, pos + block_size);
                    size_t end_p = pos;
                    bool in_hdr = first;
                    while (end_p < mm.size) {
                        const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(mm.data + end_p, '\n', mm.size - end_p));
                        if (in_hdr && mm.data[end_p] != '#') in_hdr = false;
                        end_p = nl ? static_cast<size_t>((nl + 1) - mm.data) : mm.size;
                        if (end_p >= target && !in_hdr) break;
                    }
                    slices.emplace_back(pos, end_p - pos);
                    pos = end_p;
                    first = false;
                }
                const size_t total_blks = slices.size();
                if (total_blks == 1 || threads == 1) {
                    for (size_t i = 0; i < total_blks && io_ok; ++i) {
                        BlockStats st{};
                        auto cb = compress_vcf_block(mm.data + slices[i].first, slices[i].second, st);
                        if (!emit_block(cb, st)) { io_ok = false; break; }
                    }
                } else {
                    const size_t batch_cap = static_cast<size_t>(std::max(1, threads));
                    for (size_t base = 0; base < total_blks && io_ok; base += batch_cap) {
                        size_t nb = std::min(batch_cap, total_blks - base);
                        std::vector<std::vector<uint8_t>> cbs(nb);
                        std::vector<BlockStats> sts(nb);
                        std::vector<std::future<void>> futs;
                        futs.reserve(nb);
                        for (size_t i = 0; i < nb; ++i) {
                            futs.push_back(std::async(std::launch::async, [&, i]() {
                                cbs[i] = compress_vcf_block(mm.data + slices[base + i].first, slices[base + i].second, sts[i]);
                            }));
                        }
                        for (auto& f : futs) f.get();
                        for (size_t i = 0; i < nb; ++i) {
                            if (!emit_block(cbs[i], sts[i])) { io_ok = false; break; }
                        }
                    }
                }
            } else {
                const int batch_cap = std::max(1, threads);
                bool first = true;
                while (io_ok) {
                    std::vector<std::vector<uint8_t>> raw_batch;
                    raw_batch.reserve(batch_cap);
                    for (int b = 0; b < batch_cap; ++b) {
                        std::vector<uint8_t> chunk;
                        if (!sr1.read_line_chunk(block_size, chunk, first)) break;
                        first = false;
                        if (want_sha_raw) sha_raw.update(chunk.data(), chunk.size());
                        raw_batch.push_back(std::move(chunk));
                    }
                    if (raw_batch.empty()) break;
                    size_t nb = raw_batch.size();
                    std::vector<std::vector<uint8_t>> cbs(nb);
                    std::vector<BlockStats> sts(nb);
                    if (nb == 1 || threads == 1) {
                        for (size_t i = 0; i < nb; ++i) cbs[i] = compress_vcf_block(raw_batch[i].data(), raw_batch[i].size(), sts[i]);
                    } else {
                        std::vector<std::future<void>> futs;
                        futs.reserve(nb);
                        for (size_t i = 0; i < nb; ++i) {
                            futs.push_back(std::async(std::launch::async, [&, i]() {
                                cbs[i] = compress_vcf_block(raw_batch[i].data(), raw_batch[i].size(), sts[i]);
                            }));
                        }
                        for (auto& f : futs) f.get();
                    }
                    for (size_t i = 0; i < nb; ++i) {
                        if (!emit_block(cbs[i], sts[i])) { io_ok = false; break; }
                    }
                }
            }
        }
        // ---------------------------------------------------------------------
        // Pipeline C: Native FASTQ Compression (100% existing high-speed path!)
        // ---------------------------------------------------------------------
        else if (use_mmap) {
            if (want_sha_raw) {
                if (threads > 1) {
                    sha_raw_fut = std::async(std::launch::async, [&]() { sha_raw.update(mm.data, mm.size); });
                    sha_raw_async = true;
                } else {
                    sha_raw.update(mm.data, mm.size);
                }
            }
            std::vector<std::pair<size_t, size_t>> slices;
            if (mm.size <= block_size) {
                slices.emplace_back(0, mm.size);
            } else {
                size_t pos = 0;
                while (pos < mm.size) {
                    size_t end_pos = find_fastq_split_boundary(mm.data, mm.size, pos, block_size);
                    slices.emplace_back(pos, end_pos - pos);
                    pos = end_pos;
                }
            }
            const size_t total_blks = slices.size();
            if (total_blks == 1 || threads == 1) {
                auto ws = std::make_unique<WorkerScratch>();
                for (size_t i = 0; i < total_blks && io_ok; ++i) {
                    BlockStats st{};
                    auto cb = compress_block(
                        mm.data + slices[i].first, slices[i].second, threads, level,
                        ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st, *ws);
                    if (!emit_block(cb, st)) { io_ok = false; break; }
                }
            } else {
                const int nworkers = std::min<int>(threads, static_cast<int>(total_blks));
                const int sub_threads = std::max(1, threads / nworkers);
                const size_t max_inflight = static_cast<size_t>(nworkers) + 2;

                std::mutex mtx;
                std::condition_variable cv_writer, cv_worker;
                size_t next_claim = 0;
                size_t next_write = 0;
                bool write_err = !io_ok;
                std::vector<std::vector<uint8_t>> ready_buf(total_blks);
                std::vector<BlockStats> ready_st(total_blks);
                std::vector<uint8_t> ready_flag(total_blks, 0);

                std::thread writer_thr([&]() {
                    while (true) {
                        std::vector<uint8_t> buf;
                        BlockStats st{};
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_writer.wait(lk, [&]() {
                                return write_err || next_write >= total_blks || ready_flag[next_write] != 0;
                            });
                            if (write_err || next_write >= total_blks) break;
                            buf = std::move(ready_buf[next_write]);
                            st = ready_st[next_write];
                            ready_flag[next_write] = 2;
                            ++next_write;
                        }
                        cv_worker.notify_all();
                        if (!emit_block(buf, st)) {
                            std::lock_guard<std::mutex> lk(mtx);
                            write_err = true;
                            cv_worker.notify_all();
                            break;
                        }
                    }
                });

                std::vector<std::thread> workers;
                workers.reserve(nworkers);
                for (int w = 0; w < nworkers; ++w) {
                    workers.emplace_back([&]() {
                        auto ws = std::make_unique<WorkerScratch>();
                        while (true) {
                            size_t idx = 0;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv_worker.wait(lk, [&]() {
                                    return write_err || next_claim >= total_blks || (next_claim - next_write) < max_inflight;
                                });
                                if (write_err || next_claim >= total_blks) break;
                                idx = next_claim++;
                            }
                            BlockStats st{};
                            auto cb = compress_block(
                                mm.data + slices[idx].first, slices[idx].second, sub_threads, level,
                                ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st, *ws);
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                ready_buf[idx] = std::move(cb);
                                ready_st[idx] = st;
                                ready_flag[idx] = 1;
                            }
                            cv_writer.notify_one();
                        }
                    });
                }

                for (auto& t : workers) t.join();
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cv_writer.notify_all();
                }
                writer_thr.join();
                if (write_err) io_ok = false;
            }
        } else {
            const int batch_cap = std::max(1, threads);
            std::vector<std::unique_ptr<WorkerScratch>> scratch(batch_cap);
            bool pe_mismatch = false;

            while (io_ok) {
                std::vector<std::vector<uint8_t>> raw_batch;
                raw_batch.reserve(batch_cap);
                for (int b = 0; b < batch_cap; ++b) {
                    std::vector<uint8_t> chunk;
                    bool got = pe_mode
                        ? read_next_pe_chunk(sr1, sr2, block_size, chunk, pe_mismatch)
                        : sr1.read_chunk(block_size, chunk);
                    if (pe_mismatch) {
                        std::cerr << "Error: --pe input files R1 and R2 have mismatched read counts!\n";
                        if (!out_is_stdout) std::fclose(fout);
                        return 1;
                    }
                    if (!got) break;
                    if (want_sha_raw) sha_raw.update(chunk.data(), chunk.size());
                    raw_batch.push_back(std::move(chunk));
                }
                if (raw_batch.empty()) break;

                size_t nb = raw_batch.size();
                std::vector<std::vector<uint8_t>> comp_batch(nb);
                std::vector<BlockStats> st_batch(nb);
                for (size_t i = 0; i < nb; ++i) {
                    if (!scratch[i]) scratch[i] = std::make_unique<WorkerScratch>();
                }
                if (nb == 1 || threads == 1) {
                    for (size_t i = 0; i < nb; ++i) {
                        comp_batch[i] = compress_block(
                            raw_batch[i].data(), raw_batch[i].size(), threads, level,
                            ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st_batch[i], *scratch[0]);
                    }
                } else {
                    int sub_threads = std::max(1, threads / static_cast<int>(nb));
                    std::vector<std::future<void>> futs;
                    futs.reserve(nb);
                    for (size_t i = 0; i < nb; ++i) {
                        futs.push_back(std::async(std::launch::async, [&, i]() {
                            comp_batch[i] = compress_block(
                                raw_batch[i].data(), raw_batch[i].size(), sub_threads, level,
                                ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st_batch[i], *scratch[i]);
                        }));
                    }
                    for (auto& f : futs) f.get();
                }
                for (size_t i = 0; i < nb; ++i) {
                    if (!emit_block(comp_batch[i], st_batch[i])) {
                        io_ok = false;
                        break;
                    }
                }
            }
        }

        if (sha_raw_async) {
            sha_raw_fut.get();
            sha_raw_async = false;
        }

        // Preserve empty 0-byte file support (1 empty block)
        if (io_ok && nblocks == 0) {
            BlockStats st{};
            auto ws = std::make_unique<WorkerScratch>();
            auto cb = compress_block(nullptr, 0, threads, level,
                ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st, *ws);
            io_ok = emit_block(cb, st);
        }

        if (io_ok && out_is_stdout) {
            uint32_t zero_sentinel = 0;
            io_ok = write_all_fp(fout, &zero_sentinel, sizeof(zero_sentinel));
        }
        if (io_ok) {
            if (want_sha_raw) {
                footer.flags |= FFLAG_HAS_SHA256_RAW;
                sha_raw.finalize(footer.sha256_raw);
            }
            footer.finalize_archive_sha256(sha_comp);
            std::vector<uint8_t> fbytes;
            footer.serialize_to(fbytes);
            io_ok = write_all_fp(fout, fbytes.data(), fbytes.size());
        }

        if (io_ok && !out_is_stdout) {
            if (std::fseek(fout, 4, SEEK_SET) != 0 || !write_all_fp(fout, &nblocks, sizeof(nblocks))) {
                io_ok = false;
            }
        }
        if (out_is_stdout) {
            if (std::fflush(fout) != 0) io_ok = false;
        } else {
            if (std::fclose(fout) != 0) io_ok = false;
        }
        if (!io_ok) {
            std::cerr << "Error: failed writing output " << out_path << "\n";
            return 1;
        }

        if (verbose) {
            if (fmt == InputFormat::VCF) {
                std::fprintf(stderr, "[stats] VCF blocks=%u variants=%llu raw=%.2fMB comp=%.2fMB (%.2f%%)\n",
                    nblocks, (unsigned long long)tot.num_reads,
                    tot.raw_bytes / 1e6, cur_off / 1e6,
                    tot.raw_bytes > 0 ? (100.0 * cur_off / tot.raw_bytes) : 0.0);
            } else if (fmt == InputFormat::BAM || fmt == InputFormat::CRAM) {
                std::fprintf(stderr, "[stats] BAM/CRAM blocks=%u alignments=%llu bases=%llu raw=%.2fMB comp=%.2fMB (%.2f%%)\n",
                    nblocks, (unsigned long long)tot.num_reads, (unsigned long long)tot.total_bases,
                    tot.raw_bytes / 1e6, cur_off / 1e6,
                    tot.raw_bytes > 0 ? (100.0 * cur_off / tot.raw_bytes) : 0.0);
            } else if (tot.total_bases > 0) {
                double tb = static_cast<double>(tot.total_bases);
                std::fprintf(stderr,
                    "[stats] blocks=%u reads=%llu bases=%llu | hdr=%.1fKB (%.3f b/bp, %.0fms) dna=%.1fKB (%.3f b/bp, %.0fms) qual=%.1fKB (%.3f b/bp, %.0fms)\n",
                    nblocks,
                    (unsigned long long)tot.num_reads,
                    (unsigned long long)tot.total_bases,
                    tot.hdr_bytes / 1024.0, (tot.hdr_bytes * 8.0) / tb, tot.hdr_ms,
                    tot.dna_bytes / 1024.0, (tot.dna_bytes * 8.0) / tb, tot.dna_ms,
                    tot.qual_bytes / 1024.0, (tot.qual_bytes * 8.0) / tb, tot.qual_ms);
            }
        }
        return 0;
    }

    // =========================================================================
    // Subcommands: d (Decompress), t (Integrity Test), slice (Range Extract)
    // =========================================================================
    if (mode == "d" || mode == "t" || mode == "slice") {
        bool test_only = (mode == "t");
        if (mode == "slice" && !slice_active) {
            std::cerr << "Error: 'slice' requires --reads START-END\n";
            return 1;
        }
        if (test_only) {
            if (pos_args.size() != 1) { print_usage(argv[0]); return 1; }
        } else if (mode == "slice") {
            if ((pe_mode && pos_args.size() != 3) || (!pe_mode && pos_args.size() != 2)) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (pe_mode) {
            if (pos_args.size() != 1 && pos_args.size() != 3) { print_usage(argv[0]); return 1; }
        } else {
            if (pos_args.size() != 1 && pos_args.size() != 2) { print_usage(argv[0]); return 1; }
        }

        const std::string& in_path = pos_args[0];
        bool auto_out = (!test_only && pos_args.size() == 1);
        std::string out_path1 = (!test_only && !auto_out) ? pos_args[1] : "";
        std::string out_path2 = (!test_only && !auto_out && pe_mode) ? pos_args[2] : "";
        if (auto_out && in_path == "-") {
            std::cerr << "Error: explicit output path (or '-') is required when reading from stdin\n";
            return 1;
        }

        std::vector<std::string> protected_inputs = split_comma_paths(ref_arg);
        protected_inputs.push_back(in_path);

        auto validate_dec_outputs = [&]() -> bool {
            if (test_only) return true;
            std::string path_err;
            if (!validate_output_path(out_path1, protected_inputs, force_overwrite, path_err)) {
                std::cerr << path_err << "\n";
                return false;
            }
            if (pe_mode) {
                if (paths_refer_to_same_file(out_path1, out_path2)) {
                    std::cerr << "Error: --pe output files R1 and R2 cannot refer to the same file '" << out_path1 << "'\n";
                    return false;
                }
                if (!validate_output_path(out_path2, protected_inputs, force_overwrite, path_err)) {
                    std::cerr << path_err << "\n";
                    return false;
                }
            }
            return true;
        };

        if (!test_only && !auto_out && !validate_dec_outputs()) {
            return 1;
        }

        bool out_is_stdout = (!test_only && !pe_mode && !auto_out && out_path1 == "-");

        // Output sink (supports plain file, stdout, --pe dual files, BGZF .bam/.vcf.gz/.fq.gz, and CRAM pipe!)
        std::FILE* fout1 = nullptr;
        std::FILE* fout2 = nullptr;
        BgzfWriter bgzf_out;
        BgzfWriter bgzf_out2;
        bool use_bgzf_out = false;
        bool use_bgzf_out2 = false;
        SafeSubprocessPipe cram_out;
        bool use_cram_out = false;
        bool out_opened = false;

        auto open_output_for_format = [&](bool is_bam_arch, bool is_cram_arch, bool is_vcf_arch) -> bool {
            if (test_only || out_opened) return true;
            out_opened = true;
            if (auto_out) {
                if (pe_mode) {
                    auto [p1, p2] = derive_pe_decompress_output_paths(in_path);
                    out_path1 = std::move(p1);
                    out_path2 = std::move(p2);
                } else {
                    out_path1 = derive_decompress_output_path(in_path, is_vcf_arch, is_bam_arch, is_cram_arch);
                }
                if (!validate_dec_outputs()) return false;
            }
            out_is_stdout = (!pe_mode && out_path1 == "-");

            if (is_bam_arch && !pe_mode && !out_is_stdout && ends_with_ci(out_path1, ".cram")) {
                std::vector<std::string> args = {"samtools", "view", "--no-PG", "-C", "-@", std::to_string(std::max(1, threads))};
                if (!ref_arg.empty()) { args.push_back("-T"); args.push_back(ref_arg); }
                else { args.push_back("--output-fmt-option"); args.push_back("no_ref"); }
                args.push_back("-o"); args.push_back(out_path1);
                args.push_back("-");
                if (!cram_out.open_write(args)) {
                    std::cerr << "Error: failed spawning 'samtools view -C' to write CRAM " << out_path1 << "\n";
                    return false;
                }
                if (!bgzf_out.init(cram_out.fp, false, 0)) {
                    std::cerr << "Error: failed initializing level-0 BGZF framing for CRAM output\n";
                    return false;
                }
                use_cram_out = true;
                use_bgzf_out = true;
                return true;
            }
            fout1 = out_is_stdout ? stdout : std::fopen(out_path1.c_str(), "wb");
            if (!fout1) {
                std::cerr << "Error: cannot open output file " << out_path1 << "\n";
                return false;
            }
            if (!out_is_stdout) std::setvbuf(fout1, nullptr, _IOFBF, 1 << 20);
            if (is_bam_arch || (!out_is_stdout && ends_with_ci(out_path1, ".gz"))) {
                if (!bgzf_out.init(fout1, !out_is_stdout, 4)) {
                    std::cerr << "Error: failed initializing BGZF writer\n";
                    return false;
                }
                use_bgzf_out = true;
                fout1 = nullptr; // owned/flushed by bgzf_out
            }
            if (pe_mode) {
                fout2 = std::fopen(out_path2.c_str(), "wb");
                if (!fout2) {
                    std::cerr << "Error: cannot open R2 output file " << out_path2 << "\n";
                    return false;
                }
                std::setvbuf(fout2, nullptr, _IOFBF, 1 << 20);
                if (ends_with_ci(out_path2, ".gz")) {
                    if (!bgzf_out2.init(fout2, true, 4)) {
                        std::cerr << "Error: failed initializing BGZF writer for R2 output\n";
                        return false;
                    }
                    use_bgzf_out2 = true;
                    fout2 = nullptr; // owned/flushed by bgzf_out2
                }
            }
            return true;
        };

        auto close_outputs = [&]() -> bool {
            bool ok = true;
            if (use_bgzf_out) {
                if (!bgzf_out.finish()) ok = false;
                use_bgzf_out = false;
            }
            if (use_bgzf_out2) {
                if (!bgzf_out2.finish()) ok = false;
                use_bgzf_out2 = false;
            }
            if (use_cram_out) {
                if (!cram_out.close_and_wait()) ok = false;
                use_cram_out = false;
            }
            if (fout1) {
                if (out_is_stdout) { if (std::fflush(fout1) != 0) ok = false; }
                else { if (std::fclose(fout1) != 0) ok = false; }
                fout1 = nullptr;
            }
            if (fout2) {
                if (std::fclose(fout2) != 0) ok = false;
                fout2 = nullptr;
            }
            return ok;
        };

        std::vector<uint8_t> pe_buf1, pe_buf2;
        auto write_raw_bytes = [&](const uint8_t* ptr, size_t len) -> bool {
            if (test_only || len == 0) return true;
            if (pe_mode) {
                if (!deinterleave_fastq_buffer(ptr, len, pe_buf1, pe_buf2)) {
                    std::cerr << "Error: archive does not contain an even number of paired FASTQ records for --pe\n";
                    return false;
                }
                bool ok1 = use_bgzf_out
                    ? bgzf_out.write(pe_buf1.data(), pe_buf1.size())
                    : write_all_fp(fout1, pe_buf1.data(), pe_buf1.size());
                bool ok2 = use_bgzf_out2
                    ? bgzf_out2.write(pe_buf2.data(), pe_buf2.size())
                    : write_all_fp(fout2, pe_buf2.data(), pe_buf2.size());
                return ok1 && ok2;
            }
            if (use_bgzf_out) return bgzf_out.write(ptr, len);
            if (use_cram_out) return write_all_fp(cram_out.fp, ptr, len);
            return write_all_fp(fout1, ptr, len);
        };

        MMapFile mm;
        bool use_mmap = (in_path != "-") && mm.open_ro(in_path);

        if (use_mmap) {
            if (mm.size < 8 || std::memcmp(mm.data, ARCHIVE_MAGIC, 4) != 0) {
                std::cerr << "Error: invalid HelixZ file\n";
                return 1;
            }
            uint32_t hdr_nb = 0;
            std::memcpy(&hdr_nb, mm.data + 4, 4);

            struct BlkDesc {
                uint32_t orig_idx;
                size_t off;
                uint32_t sz;
                uint64_t read_off;
                uint64_t num_reads;
                uint32_t expected_crc;
                uint32_t local_lo;
                uint32_t local_hi;
            };
            std::vector<BlkDesc> blks;
            ArchiveFooter footer = ArchiveFooter::parse_from_buffer(mm.data, mm.size);
            uint64_t total_reads_all = 0, total_bases_all = 0;
            uint32_t total_blks_all = 0;
            size_t blk0_off = 0;
            uint32_t blk0_sz = 0;

            if (footer.valid) {
                uint64_t cum_reads = 0;
                total_blks_all = static_cast<uint32_t>(footer.blocks.size());
                if (total_blks_all > 0) {
                    blk0_off = static_cast<size_t>(footer.blocks[0].comp_off);
                    blk0_sz = footer.blocks[0].comp_sz;
                }
                for (uint32_t i = 0; i < total_blks_all; ++i) {
                    const auto& fe = footer.blocks[i];
                    if (fe.comp_off + fe.comp_sz > mm.size) {
                        std::cerr << "Error: truncated block " << i << " in footer\n";
                        return 1;
                    }
                    uint64_t r0 = cum_reads;
                    uint64_t r1 = cum_reads + fe.num_reads;
                    cum_reads = r1;
                    total_bases_all += fe.total_bases;

                    if (slice_active) {
                        if (r1 <= slice_start || r0 >= slice_end) continue;
                        uint32_t llo = (slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                        uint32_t lhi = (slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : static_cast<uint32_t>(fe.num_reads);
                        blks.push_back({i, static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.num_reads, fe.crc32_raw, llo, lhi});
                    } else {
                        blks.push_back({i, static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.num_reads, fe.crc32_raw, 0u, UINT32_MAX});
                    }
                }
                total_reads_all = cum_reads;
            } else {
                size_t pos = 8;
                uint64_t cum_reads = 0;
                uint32_t bi = 0;
                while (hdr_nb == STREAMING_NBLOCKS ? (pos + 4 <= mm.size) : (bi < hdr_nb)) {
                    if (pos + 4 > mm.size) { std::cerr << "Error: truncated block header " << bi << "\n"; return 1; }
                    uint32_t bsz = 0;
                    std::memcpy(&bsz, mm.data + pos, 4); pos += 4;
                    if (hdr_nb == STREAMING_NBLOCKS && bsz == 0) break;
                    if (pos + bsz > mm.size) { std::cerr << "Error: truncated block " << bi << "\n"; return 1; }
                    if (bi == 0) { blk0_off = pos; blk0_sz = bsz; }
                    uint32_t nr = peek_block_num_reads(mm.data + pos, bsz);
                    uint64_t r0 = cum_reads, r1 = cum_reads + nr;
                    cum_reads = r1;
                    if (!slice_active || (r1 > slice_start && r0 < slice_end)) {
                        uint32_t llo = (slice_active && slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                        uint32_t lhi = (slice_active && slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : UINT32_MAX;
                        blks.push_back({bi, pos, bsz, r0, nr, 0u, llo, lhi});
                    }
                    pos += bsz;
                    ++bi;
                }
                total_blks_all = bi;
                total_reads_all = cum_reads;
            }

            uint8_t blk0_type = (blk0_sz > 0 && blk0_off < mm.size) ? mm.data[blk0_off] : 0;
            bool is_vcf_arch = (blk0_type == 5) || ((footer.flags & FFLAG_FMT_VCF) != 0);
            bool is_cram_arch = (footer.flags & FFLAG_FMT_CRAM) != 0;
            bool is_bam_arch = (blk0_type == 6) || ((footer.flags & FFLAG_FMT_BAM) != 0) || is_cram_arch;

            // Archival-grade cryptographic verification of compressed blocks + footer metadata
            if (!slice_active && footer.valid && footer.has_sha256_comp()) {
                if (!footer.verify_archive_sha256_buffer(mm.data, mm.size)) {
                    std::cerr << "Error: SHA-256 archive integrity mismatch (archive is corrupted or tampered!)\n";
                    return 1;
                }
                if (test_only && quick_verify) {
                    const char* rec_lbl = is_vcf_arch ? "variants" : (is_bam_arch ? "alignments" : "reads");
                    std::fprintf(stderr, "OK: %s (%u blocks, %llu %s, archive SHA-256 verified [quick]: %s)\n",
                        in_path.c_str(), total_blks_all,
                        (unsigned long long)total_reads_all, rec_lbl,
                        Sha256::hex(footer.sha256_comp).c_str());
                    return 0;
                }
            } else if (test_only && quick_verify) {
                std::cerr << "Error: --quick requires an archive with SHA-256 metadata (run full 'helixz t' instead)\n";
                return 1;
            }

            BamHeaderInfo bam_hdr;
            if (is_bam_arch) {
                if (!ensure_bam_ref()) return 1;
                if (blk0_sz > 0 && !BamCodec::extract_bam_header_from_block(mm.data + blk0_off, blk0_sz, bam_hdr)) {
                    std::cerr << "Error: failed reading BAM header from block 0\n";
                    return 1;
                }
            } else if (!is_vcf_arch) {
                if (!ensure_fastq_ref(false)) return 1;
            }

            if (!open_output_for_format(is_bam_arch, is_cram_arch, is_vcf_arch)) {
                close_outputs();
                return 1;
            }

            // When slicing past block 0 on BAM or VCF, always emit the file header first so output is valid!
            bool blk0_included = (!blks.empty() && blks[0].orig_idx == 0);
            if (slice_active && !blk0_included && blk0_sz > 0 && !test_only) {
                if (is_bam_arch) {
                    if (!write_raw_bytes(bam_hdr.raw_bytes.data(), bam_hdr.raw_bytes.size())) { close_outputs(); return 1; }
                } else if (is_vcf_arch) {
                    RawBuffer hdr_rb;
                    if (!VcfCodec::decompress_block(mm.data + blk0_off, blk0_sz, hdr_rb, UINT32_MAX, UINT32_MAX, true) ||
                        !write_raw_bytes(hdr_rb.data(), hdr_rb.size())) {
                        close_outputs(); return 1;
                    }
                }
            }

            const RefContigSet* rcs_ptr = ref_contigs.loaded ? &ref_contigs : nullptr;
            const size_t nrun = blks.size();
            bool ok = true;
            std::atomic<bool> crc_err{false};
            std::atomic<uint32_t> crc_bad_blk{0};
            const bool verify_sha_raw = (!slice_active && footer.valid && footer.has_sha256_raw());
            Sha256 sha_raw;

            auto decode_and_verify = [&](const BlkDesc& bd, int nthr, RawBuffer& out_buf, WorkerScratch& ws) -> bool {
                const uint8_t* bp = mm.data + bd.off;
                bool dec_ok = false;
                if (bd.sz > 0 && bp[0] == 6) {
                    dec_ok = BamCodec::decompress_block(bp, bd.sz, nthr, bam_hdr.ref_names, rcs_ptr, out_buf, bd.local_lo, bd.local_hi, bd.orig_idx == 0);
                } else if (bd.sz > 0 && bp[0] == 5) {
                    dec_ok = VcfCodec::decompress_block(bp, bd.sz, out_buf, bd.local_lo, bd.local_hi, bd.orig_idx == 0);
                } else {
                    dec_ok = decompress_block(bp, bd.sz, nthr, ref_ptr, ref_hash, bd.read_off, out_buf, ws, bd.local_lo, bd.local_hi);
                }
                if (!dec_ok) return false;
                if (!slice_active && bd.expected_crc != 0) {
                    uint32_t got_crc = crc32_buf(out_buf.data(), out_buf.size());
                    if (got_crc != bd.expected_crc) {
                        crc_err = true;
                        crc_bad_blk = bd.orig_idx;
                        return false;
                    }
                }
                return true;
            };

            if (nrun <= 1 || threads == 1) {
                auto ws = std::make_unique<WorkerScratch>();
                RawBuffer out_buf;
                for (size_t i = 0; i < nrun; ++i) {
                    if (!decode_and_verify(blks[i], threads, out_buf, *ws)) { ok = false; break; }
                    if (verify_sha_raw) sha_raw.update(out_buf.data(), out_buf.size());
                    if (!write_raw_bytes(out_buf.data(), out_buf.size())) { close_outputs(); return 1; }
                }
            } else {
                const int nworkers = std::min<int>(threads, static_cast<int>(nrun));
                const int sub_threads = std::max(1, threads / nworkers);
                const size_t max_inflight = static_cast<size_t>(nworkers) + 2;

                std::mutex mtx;
                std::condition_variable cv_writer, cv_worker;
                size_t next_claim = 0, next_write = 0;
                bool dec_err = false, write_err = false;
                std::vector<RawBuffer> ready_buf(nrun);
                std::vector<uint8_t> ready_flag(nrun, 0);

                std::thread writer_thr([&]() {
                    while (true) {
                        RawBuffer buf;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_writer.wait(lk, [&]() {
                                return dec_err || write_err || next_write >= nrun || ready_flag[next_write] != 0;
                            });
                            if (dec_err || write_err || next_write >= nrun) break;
                            buf = std::move(ready_buf[next_write]);
                            ready_flag[next_write] = 2;
                            ++next_write;
                        }
                        cv_worker.notify_all();
                        if (verify_sha_raw) sha_raw.update(buf.data(), buf.size());
                        if (!write_raw_bytes(buf.data(), buf.size())) {
                            std::lock_guard<std::mutex> lk(mtx);
                            write_err = true;
                            cv_worker.notify_all();
                            break;
                        }
                        buf.reset();
                    }
                });

                std::vector<std::thread> workers;
                workers.reserve(nworkers);
                for (int w = 0; w < nworkers; ++w) {
                    workers.emplace_back([&]() {
                        auto ws = std::make_unique<WorkerScratch>();
                        while (true) {
                            size_t idx = 0;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv_worker.wait(lk, [&]() {
                                    return dec_err || write_err || next_claim >= nrun || (next_claim - next_write) < max_inflight;
                                });
                                if (dec_err || write_err || next_claim >= nrun) break;
                                idx = next_claim++;
                            }
                            RawBuffer buf;
                            if (!decode_and_verify(blks[idx], sub_threads, buf, *ws)) {
                                std::lock_guard<std::mutex> lk(mtx);
                                dec_err = true;
                                cv_writer.notify_all();
                                cv_worker.notify_all();
                                break;
                            }
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                ready_buf[idx] = std::move(buf);
                                ready_flag[idx] = 1;
                            }
                            cv_writer.notify_one();
                        }
                    });
                }

                for (auto& t : workers) t.join();
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cv_writer.notify_all();
                }
                writer_thr.join();
                if (dec_err) ok = false;
                if (write_err) {
                    std::cerr << "Error: failed writing output\n";
                    close_outputs();
                    return 1;
                }
            }

            if (!ok) {
                if (crc_err) {
                    std::cerr << "Error: CRC32 integrity mismatch in block " << crc_bad_blk.load() << " (archive is corrupted!)\n";
                } else {
                    std::cerr << "Error: decompression failed\n";
                }
                close_outputs();
                return 1;
            }
            if (verify_sha_raw) {
                uint8_t got_raw[32];
                sha_raw.finalize(got_raw);
                if (!Sha256::equal(got_raw, footer.sha256_raw)) {
                    std::cerr << "Error: SHA-256 raw payload integrity mismatch! expected="
                              << Sha256::hex(footer.sha256_raw) << " got=" << Sha256::hex(got_raw) << "\n";
                    close_outputs();
                    return 1;
                }
            }
            if (!close_outputs()) {
                std::cerr << "Error: failed flushing/closing output\n";
                return 1;
            }
            if (test_only) {
                const char* rec_lbl = is_vcf_arch ? "variants" : (is_bam_arch ? "alignments" : "reads");
                if (verify_sha_raw) {
                    std::fprintf(stderr, "OK: %s (%u blocks, %llu %s, CRC32 + SHA-256 verified: %s)\n",
                        in_path.c_str(), total_blks_all,
                        (unsigned long long)total_reads_all, rec_lbl,
                        Sha256::hex(footer.sha256_raw).c_str());
                } else if (footer.valid && footer.has_sha256_comp()) {
                    std::fprintf(stderr, "OK: %s (%u blocks, %llu %s, archive SHA-256 verified: %s)\n",
                        in_path.c_str(), total_blks_all,
                        (unsigned long long)total_reads_all, rec_lbl,
                        Sha256::hex(footer.sha256_comp).c_str());
                } else {
                    std::fprintf(stderr, "OK: %s (%u blocks, %llu %s, %s)\n",
                        in_path.c_str(), total_blks_all,
                        (unsigned long long)total_reads_all, rec_lbl,
                        footer.valid ? "CRC32 verified" : "decoded cleanly");
                }
            }
            return 0;
        }

        // Streaming decompression path (stdin "-" or pipe/FIFO)
        bool in_is_stdin = (in_path == "-");
        std::FILE* fin = in_is_stdin ? stdin : std::fopen(in_path.c_str(), "rb");
        if (!fin) {
            std::cerr << "Error: cannot open input " << in_path << "\n";
            return 1;
        }
        char magic_buf[4] = {};
        uint32_t hdr_nb = 0;
        if (!read_exact_fp(fin, magic_buf, 4) || std::memcmp(magic_buf, ARCHIVE_MAGIC, 4) != 0 ||
            !read_exact_fp(fin, &hdr_nb, sizeof(hdr_nb))) {
            std::cerr << "Error: invalid HelixZ stream\n";
            if (!in_is_stdin) std::fclose(fin);
            return 1;
        }

        const bool streaming_eof = (hdr_nb == STREAMING_NBLOCKS);
        const bool skip_decode_quick = (test_only && quick_verify);
        const uint32_t batch_cap = static_cast<uint32_t>(std::max(1, threads));
        std::vector<std::unique_ptr<WorkerScratch>> scratch(batch_cap);
        uint64_t cum_reads = 0;
        uint32_t done_blocks = 0;
        std::vector<uint32_t> computed_crcs;
        Sha256 sha_comp, sha_raw;
        bool reached_end = false;
        bool format_initialized = false;
        bool is_vcf_arch = false, is_bam_arch = false;
        BamHeaderInfo bam_hdr;

        while (!reached_end && (streaming_eof || done_blocks < hdr_nb)) {
            std::vector<std::vector<uint8_t>> comp_batch;
            std::vector<uint64_t> off_batch;
            std::vector<uint32_t> llo_batch, lhi_batch;
            std::vector<uint8_t> keep_batch;

            uint32_t limit = streaming_eof ? batch_cap : std::min(batch_cap, hdr_nb - done_blocks);
            for (uint32_t i = 0; i < limit; ++i) {
                uint32_t bsz = 0;
                if (!read_exact_fp(fin, &bsz, sizeof(bsz))) {
                    std::cerr << "Error: truncated block header " << (done_blocks + i) << "\n";
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
                if (streaming_eof && bsz == 0) { reached_end = true; break; }
                std::vector<uint8_t> blk_data(bsz);
                if (bsz > 0 && !read_exact_fp(fin, blk_data.data(), bsz)) {
                    std::cerr << "Error: truncated block " << (done_blocks + i) << "\n";
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
                sha_comp.update(&bsz, sizeof(bsz));
                sha_comp.update(blk_data.data(), bsz);
                if (!format_initialized) {
                    format_initialized = true;
                    uint8_t bt = bsz > 0 ? blk_data[0] : 0;
                    is_vcf_arch = (bt == 5);
                    is_bam_arch = (bt == 6);
                    if (!skip_decode_quick) {
                        if (is_bam_arch) {
                            if (!ensure_bam_ref() || !BamCodec::extract_bam_header_from_block(blk_data.data(), bsz, bam_hdr)) {
                                std::cerr << "Error: failed initializing BAM stream decompression\n";
                                if (!in_is_stdin) std::fclose(fin);
                                return 1;
                            }
                        } else if (!is_vcf_arch) {
                            if (!ensure_fastq_ref(false)) { if (!in_is_stdin) std::fclose(fin); return 1; }
                        }
                        if (!open_output_for_format(is_bam_arch, false, is_vcf_arch)) {
                            if (!in_is_stdin) std::fclose(fin);
                            close_outputs();
                            return 1;
                        }
                    }
                }
                uint32_t nr = peek_block_num_reads(blk_data.data(), bsz);
                uint64_t r0 = cum_reads, r1 = cum_reads + nr;
                cum_reads = r1;
                bool keep = !skip_decode_quick && (!slice_active || (r1 > slice_start && r0 < slice_end) || ((done_blocks + i) == 0 && (is_bam_arch || is_vcf_arch)));
                uint32_t llo = (slice_active && slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                uint32_t lhi = (slice_active && slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : UINT32_MAX;

                comp_batch.push_back(std::move(blk_data));
                off_batch.push_back(r0);
                llo_batch.push_back(llo);
                lhi_batch.push_back(lhi);
                keep_batch.push_back(keep ? 1u : 0u);
            }
            if (comp_batch.empty()) break;

            const RefContigSet* rcs_ptr = ref_contigs.loaded ? &ref_contigs : nullptr;
            size_t nb = comp_batch.size();
            for (size_t i = 0; i < nb; ++i) {
                if (!scratch[i]) scratch[i] = std::make_unique<WorkerScratch>();
            }
            std::vector<RawBuffer> dec_batch(nb);
            std::vector<uint32_t> crc_batch(nb, 0);
            std::atomic<bool> ok{true};

            auto run_one = [&](size_t i, int nthr, WorkerScratch& ws) {
                if (!keep_batch[i]) return;
                const auto& cb = comp_batch[i];
                bool dec_ok = false;
                if (!cb.empty() && cb[0] == 6) {
                    dec_ok = BamCodec::decompress_block(cb.data(), cb.size(), nthr, bam_hdr.ref_names, rcs_ptr, dec_batch[i], llo_batch[i], lhi_batch[i], (done_blocks + i) == 0);
                } else if (!cb.empty() && cb[0] == 5) {
                    dec_ok = VcfCodec::decompress_block(cb.data(), cb.size(), dec_batch[i], llo_batch[i], lhi_batch[i], (done_blocks + i) == 0);
                } else {
                    dec_ok = decompress_block(cb.data(), cb.size(), nthr, ref_ptr, ref_hash, off_batch[i], dec_batch[i], ws, llo_batch[i], lhi_batch[i]);
                }
                if (!dec_ok) { ok = false; return; }
                if (!slice_active && dec_batch[i].size() > 0) {
                    crc_batch[i] = crc32_buf(dec_batch[i].data(), dec_batch[i].size());
                }
            };

            if (!skip_decode_quick) {
                if (nb == 1 || threads == 1) {
                    for (size_t i = 0; i < nb; ++i) run_one(i, threads, *scratch[0]);
                } else {
                    int sub_threads = std::max(1, threads / static_cast<int>(nb));
                    std::vector<std::future<void>> futs;
                    futs.reserve(nb);
                    for (size_t i = 0; i < nb; ++i) {
                        futs.push_back(std::async(std::launch::async, [&, i]() { run_one(i, sub_threads, *scratch[i]); }));
                    }
                    for (auto& f : futs) f.get();
                }
            }

            if (!ok) {
                std::cerr << "Error: decompression failed\n";
                if (!in_is_stdin) std::fclose(fin);
                close_outputs();
                return 1;
            }
            for (size_t i = 0; i < nb; ++i) {
                computed_crcs.push_back(crc_batch[i]);
                if (!slice_active && !skip_decode_quick) {
                    sha_raw.update(dec_batch[i].data(), dec_batch[i].size());
                }
                if (keep_batch[i] && !write_raw_bytes(dec_batch[i].data(), dec_batch[i].size())) {
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
            }
            done_blocks += static_cast<uint32_t>(nb);
        }

        bool stream_sha_raw_ok = false;
        bool stream_sha_comp_ok = false;
        std::string stream_sha_hex;

        if (!slice_active) {
            std::vector<uint8_t> tail_buf;
            uint8_t tmp[4096];
            while (true) {
                size_t got = std::fread(tmp, 1, sizeof(tmp), fin);
                if (got == 0) break;
                tail_buf.insert(tail_buf.end(), tmp, tmp + got);
                if (tail_buf.size() > 64 * 1024 * 1024) break;
            }
            ArchiveFooter footer;
            if (!tail_buf.empty()) {
                footer = ArchiveFooter::parse_from_buffer(tail_buf.data(), tail_buf.size());
            }
            if (skip_decode_quick && (!footer.valid || !footer.has_sha256_comp())) {
                std::cerr << "Error: --quick requires an archive with SHA-256 footer metadata\n";
                if (!in_is_stdin) std::fclose(fin);
                close_outputs();
                return 1;
            }
            if (footer.valid) {
                if (footer.blocks.size() != computed_crcs.size()) {
                    std::cerr << "Error: block count mismatch between stream and HXZF footer!\n";
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
                if (footer.has_sha256_comp()) {
                    footer.update_archive_metadata_hash(sha_comp);
                    uint8_t got_comp[32];
                    sha_comp.finalize(got_comp);
                    if (!Sha256::equal(got_comp, footer.sha256_comp)) {
                        std::cerr << "Error: SHA-256 archive integrity mismatch on stream!\n";
                        if (!in_is_stdin) std::fclose(fin);
                        close_outputs();
                        return 1;
                    }
                    stream_sha_comp_ok = true;
                    stream_sha_hex = Sha256::hex(footer.sha256_comp);
                }
                if (!skip_decode_quick) {
                    for (size_t i = 0; i < footer.blocks.size(); ++i) {
                        if (footer.blocks[i].crc32_raw != 0 && footer.blocks[i].crc32_raw != computed_crcs[i]) {
                            std::cerr << "Error: CRC32 integrity mismatch in streamed block " << i << "!\n";
                            if (!in_is_stdin) std::fclose(fin);
                            close_outputs();
                            return 1;
                        }
                    }
                    if (footer.has_sha256_raw()) {
                        uint8_t got_raw[32];
                        sha_raw.finalize(got_raw);
                        if (!Sha256::equal(got_raw, footer.sha256_raw)) {
                            std::cerr << "Error: SHA-256 raw payload integrity mismatch on stream!\n";
                            if (!in_is_stdin) std::fclose(fin);
                            close_outputs();
                            return 1;
                        }
                        stream_sha_raw_ok = true;
                        stream_sha_hex = Sha256::hex(footer.sha256_raw);
                    }
                }
            }
        }

        if (!in_is_stdin) std::fclose(fin);
        if (!close_outputs()) {
            std::cerr << "Error: failed flushing/closing output\n";
            return 1;
        }
        if (test_only) {
            if (skip_decode_quick) {
                std::fprintf(stderr, "OK: %s (%u blocks, %llu records, archive SHA-256 verified [quick]: %s)\n",
                    in_path.c_str(), done_blocks, (unsigned long long)cum_reads, stream_sha_hex.c_str());
            } else if (stream_sha_raw_ok) {
                std::fprintf(stderr, "OK: %s (%u blocks, %llu records, CRC32 + SHA-256 verified: %s)\n",
                    in_path.c_str(), done_blocks, (unsigned long long)cum_reads, stream_sha_hex.c_str());
            } else if (stream_sha_comp_ok) {
                std::fprintf(stderr, "OK: %s (%u blocks, %llu records, archive SHA-256 verified: %s)\n",
                    in_path.c_str(), done_blocks, (unsigned long long)cum_reads, stream_sha_hex.c_str());
            } else {
                std::fprintf(stderr, "OK: %s (%u blocks, %llu records, CRC32 verified)\n",
                    in_path.c_str(), done_blocks, (unsigned long long)cum_reads);
            }
        }
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
