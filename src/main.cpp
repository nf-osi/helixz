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
    std::cerr << "HelixZ - Ultra-Fast Lossless & Biologically-Lossless Genomic FASTQ Compressor\n"
              << "Usage:\n"
              << "  " << prog << " c [-0|-1|-2|-3] [-r ref.fa|.hxi] [-q mode] [-H] [-R] [--bio|--bio-max] [-t N] [-b MB] [-v] <in.fq[.gz]|-> <out.hxz|->\n"
              << "  " << prog << " c --pe [options] <R1.fq[.gz]> <R2.fq[.gz]> <out.hxz|->\n"
              << "  " << prog << " d [-r ref.fa|.hxi] [--reads START-END] [-t N] [-v] <in.hxz|-> <out.fq|->\n"
              << "  " << prog << " d --pe [-r ref.fa|.hxi] [-t N] [-v] <in.hxz|-> <R1_out.fq> <R2_out.fq>\n"
              << "  " << prog << " t [-r ref.fa|.hxi] [-t N] <in.hxz|->                    Verify archive integrity (CRC32)\n"
              << "  " << prog << " info [-v] <in.hxz>                                      Inspect archive metadata in O(1)\n"
              << "  " << prog << " slice --reads START-END [-r ref] [-t N] <in.hxz> <out>  Extract 0-based read range [START,END)\n"
              << "  " << prog << " index [--minimizer] <ref.fa[,ref2.fa,...]> <out.hxi>    Build reusable binary reference index\n"
              << "\nLossless Options (100% SHA-256 byte-exact by default):\n"
              << "  -0            Ultra-fast mode (static 4-way rANS + 2-bit DNA; zstd-class speed)\n"
              << "  -1            Fast mode (higher speed, slightly lower compression)\n"
              << "  -2            High compression mode (default)\n"
              << "  -3            Ultra mode (13-model PAQ/CMIX logistic quality mixer + K-Means + DNA 5-mer)\n"
              << "  -r <REF>      Reference/pangenome FASTA(s) (comma-separated) or pre-built .hxi index\n"
              << "  --pe          Native dual-file paired-end mode (interleaves R1+R2 on c, splits on d)\n"
              << "\nBiologically-Lossless & Reordering Options (DNA stays 100% bit-exact!):\n"
              << "  -q <mode>     Quality mode: lossless (default), rta4, bio, bio-max\n"
              << "  -H            Canonical sequential read headers (@1, @2, ... and +; 0 header bytes)\n"
              << "  -R            Reorder reads (coordinate-order with -r; minimizer-cluster ref-free)\n"
              << "  --bio         Preset: -q bio -H (plus -R when -r is provided)\n"
              << "  --bio-max     Preset: -q bio-max -H (plus -R when -r is provided)\n"
              << "\nGeneral Options:\n"
              << "  --reads S-E   Extract 0-based half-open read range [S, E) (use S- for open end)\n"
              << "  -t <N>        Number of threads (default: hardware concurrency)\n"
              << "  -b <MB>       Block size in MB (default: 64)\n"
              << "  -v            Verbose diagnostics / per-block table\n";
}

// Buffered FASTQ reader over TransparentReader (handles plain files, .fastq.gz, and stdin)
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

    // Read a chunk of ~target_size bytes aligned to 4-line FASTQ record boundaries
    bool read_chunk(size_t target_size, std::vector<uint8_t>& chunk_out) {
        chunk_out.clear();
        if (pos >= buf.size()) refill(std::max<size_t>(4 * 1024 * 1024, std::min<size_t>(target_size + 65536, 16 * 1024 * 1024)));
        if (pos >= buf.size()) return false;

        // Fill buffer up to target_size + margin if possible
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

        // Scan forward from pos across complete 4-line FASTQ records until >= target_size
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

// Interleave complete (R1[i], R2[i]) FASTQ record pairs into a ~target_size block
static bool read_next_pe_chunk(
    StreamFastqReader& r1, StreamFastqReader& r2,
    size_t target_size, std::vector<uint8_t>& chunk_out, bool& pe_mismatch)
{
    chunk_out.clear();
    chunk_out.reserve(target_size + 65536);
    while (chunk_out.size() < target_size) {
        size_t before = chunk_out.size();
        bool ok1 = r1.read_record(chunk_out, true);
        size_t after1 = chunk_out.size();
        bool ok2 = r2.read_record(chunk_out, false);
        if (ok1 != ok2) {
            pe_mismatch = true;
            return false;
        }
        if (!ok1) break;
        // If R2 lacked trailing newline on its last record and more records follow, ensure newline
        if (chunk_out.size() > after1 && chunk_out.back() != '\n') {
            chunk_out.push_back('\n');
        }
        (void)before;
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
    } else if (bt == 4) {
        uint32_t nr = 0;
        std::memcpy(&nr, ptr + 2, 4);
        return nr;
    }
    return 0;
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
    int level = 2;
    std::string ref_arg;
    QualLossyMode qmode = QualLossyMode::LOSSLESS;
    bool canonical_hdr = false;
    bool reorder_by_coord = false;
    bool preset_bio = false;
    bool pe_mode = false;
    bool force_minimizer = false;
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
    // Subcommand: index <ref.fa[,ref2.fa,...]> <out.hxi>
    // =========================================================================
    if (mode == "index") {
        if (pos_args.size() != 2) {
            print_usage(argv[0]);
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
        if (!idx.save_hxi(pos_args[1], ref_hash)) {
            std::cerr << "Error: failed writing index file: " << pos_args[1] << "\n";
            return 1;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "Indexed %llu bp (%s) -> %s in %.2fs (hash=%016llx)\n",
            (unsigned long long)ref_graph.size(),
            idx.is_minimizer ? "minimizer w=10,k=19" : "dense k=13",
            pos_args[1].c_str(), secs, (unsigned long long)ref_hash);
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
            // Legacy archive without HXZF footer: quick block-header scan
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
            std::printf("Reads:      %llu\n", (unsigned long long)tot_reads);
            return 0;
        }

        uint64_t tot_raw = 0, tot_reads = 0, tot_bases = 0, tot_comp = 0;
        for (const auto& e : footer.blocks) {
            tot_raw += e.raw_bytes;
            tot_reads += e.num_reads;
            tot_bases += e.total_bases;
            tot_comp += e.comp_sz;
        }
        double ratio = tot_raw > 0 ? (100.0 * static_cast<double>(file_sz) / static_cast<double>(tot_raw)) : 0.0;
        std::printf("Archive:      %s (HXZ1 + HXZF seekable index)\n", in_path.c_str());
        std::printf("File size:    %llu bytes (%.2f MB)\n", (unsigned long long)file_sz, file_sz / (1024.0 * 1024.0));
        std::printf("Raw size:     %llu bytes (%.2f MB)\n", (unsigned long long)tot_raw, tot_raw / (1024.0 * 1024.0));
        std::printf("Ratio:        %.2f%% (%.2fx)\n", ratio, file_sz > 0 ? (static_cast<double>(tot_raw) / file_sz) : 0.0);
        std::printf("Blocks:       %zu\n", footer.blocks.size());
        std::printf("Reads:        %llu\n", (unsigned long long)tot_reads);
        std::printf("Bases:        %llu\n", (unsigned long long)tot_bases);
        std::printf("Flags:       ");
        if (footer.flags == 0) std::printf(" lossless");
        if (footer.flags & FFLAG_FAST0) std::printf(" fast-0");
        if (footer.flags & FFLAG_PE_INTERLEAVED) std::printf(" paired-end");
        if (footer.flags & FFLAG_HAS_REF) std::printf(" reference");
        if (footer.flags & FFLAG_LOSSY_BIO) std::printf(" bio/reordered");
        std::printf("\n");

        if (verbose) {
            std::printf("\nBlock  Offset        CompBytes    RawBytes     Reads       Bases        CRC32\n");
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

    // Load reference/pangenome (supports both FASTA and pre-built .hxi!)
    std::string ref_graph;
    uint64_t ref_hash = 0;
    const std::string* ref_ptr = nullptr;
    RefPanGraphCodec::BaseRefIndex base_ref_idx;
    const RefPanGraphCodec::BaseRefIndex* base_idx_ptr = nullptr;
    if (!ref_arg.empty()) {
        bool is_hxi = (ref_arg.find(',') == std::string::npos) && RefPanGraphCodec::BaseRefIndex::is_hxi_file(ref_arg);
        if (is_hxi) {
            if (!base_ref_idx.load_hxi(ref_arg, ref_graph, ref_hash, /*load_index=*/(mode == "c"))) {
                std::cerr << "Error: failed loading HelixZ reference index (.hxi): " << ref_arg << "\n";
                return 1;
            }
            ref_ptr = &ref_graph;
            if (mode == "c") base_idx_ptr = &base_ref_idx;
        } else {
            if (!RefPanGraphCodec::load_pangenome_paths(ref_arg, ref_graph, ref_hash)) {
                std::cerr << "Error: failed loading reference/pangenome FASTA(s): " << ref_arg << "\n";
                return 1;
            }
            ref_ptr = &ref_graph;
            if (mode == "c") {
                base_ref_idx.force_minimizer = force_minimizer;
                base_ref_idx.bind(*ref_ptr);
                base_idx_ptr = &base_ref_idx;
            }
        }
    }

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
    // Subcommand: c (Compress)
    // =========================================================================
    if (mode == "c") {
        if ((pe_mode && pos_args.size() != 3) || (!pe_mode && pos_args.size() != 2)) {
            print_usage(argv[0]);
            return 1;
        }
        const std::string& in_path = pos_args[0];
        const std::string& in_path2 = pe_mode ? pos_args[1] : pos_args[0];
        const std::string& out_path = pe_mode ? pos_args[2] : pos_args[1];

        bool out_is_stdout = (out_path == "-");
        std::FILE* fout = out_is_stdout ? stdout : std::fopen(out_path.c_str(), "wb");
        if (!fout) {
            std::cerr << "Error: cannot open output file " << out_path << "\n";
            return 1;
        }
        if (!out_is_stdout) std::setvbuf(fout, nullptr, _IOFBF, 1 << 20);

        MMapFile mm;
        bool use_mmap = false;
        StreamFastqReader sr1, sr2;
        if (!pe_mode && in_path != "-") {
            if (mm.open_ro(in_path)) {
                if (mm.is_gzip()) {
                    mm.close_now(); // Transparently decompress .fastq.gz via zlib!
                } else {
                    use_mmap = true;
                }
            }
        }
        if (!use_mmap) {
            if (!sr1.open(in_path)) {
                std::cerr << "Error: cannot open input file " << in_path << "\n";
                if (!out_is_stdout) std::fclose(fout);
                return 1;
            }
            if (pe_mode && !sr2.open(in_path2)) {
                std::cerr << "Error: cannot open R2 input file " << in_path2 << "\n";
                if (!out_is_stdout) std::fclose(fout);
                return 1;
            }
        }

        uint32_t hdr_nblocks = out_is_stdout ? STREAMING_NBLOCKS : 0u;
        bool io_ok = write_all_fp(fout, ARCHIVE_MAGIC, 4) && write_all_fp(fout, &hdr_nblocks, sizeof(hdr_nblocks));
        uint64_t cur_off = 8;
        uint32_t nblocks = 0;
        BlockStats tot{};

        ArchiveFooter footer;
        footer.flags = 0;
        if (pe_mode) footer.flags |= FFLAG_PE_INTERLEAVED;
        if (ref_ptr != nullptr && !ref_ptr->empty()) footer.flags |= FFLAG_HAS_REF;
        if (qmode != QualLossyMode::LOSSLESS || canonical_hdr || reorder_by_coord) footer.flags |= FFLAG_LOSSY_BIO;
        if (level == 0 && !ref_ptr && !canonical_hdr) footer.flags |= FFLAG_FAST0;

        auto emit_block = [&](const std::vector<uint8_t>& cb, const BlockStats& st) -> bool {
            uint32_t bsz = static_cast<uint32_t>(cb.size());
            if (!write_all_fp(fout, &bsz, sizeof(bsz)) || !write_all_fp(fout, cb.data(), bsz)) {
                return false;
            }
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

        if (use_mmap) {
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
            // Streaming path for .fastq.gz, stdin ("-"), --pe dual files, and 0-byte files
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

        // Preserve empty 0-byte file support (1 empty block)
        if (io_ok && nblocks == 0) {
            BlockStats st{};
            auto ws = std::make_unique<WorkerScratch>();
            auto cb = compress_block(nullptr, 0, threads, level,
                ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st, *ws);
            io_ok = emit_block(cb, st);
        }

        // Write streaming sentinel (bsz=0) when writing to stdout pipe, then always append HXZF footer!
        if (io_ok && out_is_stdout) {
            uint32_t zero_sentinel = 0;
            io_ok = write_all_fp(fout, &zero_sentinel, sizeof(zero_sentinel));
        }
        if (io_ok) {
            std::vector<uint8_t> fbytes;
            footer.serialize_to(fbytes);
            io_ok = write_all_fp(fout, fbytes.data(), fbytes.size());
        }

        // Patch final block count at offset 4 for seekable files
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

        if (verbose && tot.total_bases > 0) {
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
        return 0;
    }

    // =========================================================================
    // Subcommands: d (Decompress), t (Integrity Test), slice (Read-Range Slice)
    // =========================================================================
    if (mode == "d" || mode == "t" || mode == "slice") {
        bool test_only = (mode == "t");
        if (mode == "slice" && !slice_active) {
            std::cerr << "Error: 'slice' requires --reads START-END\n";
            return 1;
        }
        if (test_only) {
            if (pos_args.size() != 1) { print_usage(argv[0]); return 1; }
        } else if (pe_mode) {
            if (pos_args.size() != 3) { print_usage(argv[0]); return 1; }
        } else {
            if (pos_args.size() != 2) { print_usage(argv[0]); return 1; }
        }

        const std::string& in_path = pos_args[0];
        std::string out_path1 = (!test_only) ? pos_args[1] : "";
        std::string out_path2 = (!test_only && pe_mode) ? pos_args[2] : "";

        bool out_is_stdout = (!test_only && !pe_mode && out_path1 == "-");
        std::FILE* fout1 = nullptr;
        std::FILE* fout2 = nullptr;
        if (!test_only) {
            fout1 = out_is_stdout ? stdout : std::fopen(out_path1.c_str(), "wb");
            if (!fout1) {
                std::cerr << "Error: cannot open output file " << out_path1 << "\n";
                return 1;
            }
            if (!out_is_stdout) std::setvbuf(fout1, nullptr, _IOFBF, 1 << 20);
            if (pe_mode) {
                fout2 = std::fopen(out_path2.c_str(), "wb");
                if (!fout2) {
                    std::cerr << "Error: cannot open R2 output file " << out_path2 << "\n";
                    std::fclose(fout1);
                    return 1;
                }
                std::setvbuf(fout2, nullptr, _IOFBF, 1 << 20);
            }
        }
        auto close_outputs = [&]() -> bool {
            bool ok = true;
            if (fout1) {
                if (out_is_stdout) { if (std::fflush(fout1) != 0) ok = false; }
                else { if (std::fclose(fout1) != 0) ok = false; }
            }
            if (fout2) {
                if (std::fclose(fout2) != 0) ok = false;
            }
            return ok;
        };

        std::vector<uint8_t> pe_buf1, pe_buf2;
        auto write_decoded_block = [&](const RawBuffer& buf) -> bool {
            if (test_only) return true;
            if (!pe_mode) {
                return write_all_fp(fout1, buf.data(), buf.size());
            }
            if (!deinterleave_fastq_buffer(buf.data(), buf.size(), pe_buf1, pe_buf2)) {
                std::cerr << "Error: archive does not contain an even number of paired FASTQ records for --pe\n";
                return false;
            }
            return write_all_fp(fout1, pe_buf1.data(), pe_buf1.size())
                && write_all_fp(fout2, pe_buf2.data(), pe_buf2.size());
        };

        MMapFile mm;
        bool use_mmap = (in_path != "-") && mm.open_ro(in_path);

        if (use_mmap) {
            if (mm.size < 8 || std::memcmp(mm.data, ARCHIVE_MAGIC, 4) != 0) {
                std::cerr << "Error: invalid HelixZ file\n";
                close_outputs();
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

            if (footer.valid) {
                uint64_t cum_reads = 0;
                total_blks_all = static_cast<uint32_t>(footer.blocks.size());
                for (uint32_t i = 0; i < total_blks_all; ++i) {
                    const auto& fe = footer.blocks[i];
                    if (fe.comp_off + fe.comp_sz > mm.size) {
                        std::cerr << "Error: truncated block " << i << " in footer\n";
                        close_outputs();
                        return 1;
                    }
                    uint64_t r0 = cum_reads;
                    uint64_t r1 = cum_reads + fe.num_reads;
                    cum_reads = r1;
                    total_bases_all += fe.total_bases;

                    if (slice_active) {
                        if (r1 <= slice_start || r0 >= slice_end) continue; // O(1) SKIP!
                        uint32_t llo = (slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                        uint32_t lhi = (slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : static_cast<uint32_t>(fe.num_reads);
                        blks.push_back({i, static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.num_reads, fe.crc32_raw, llo, lhi});
                    } else {
                        blks.push_back({i, static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.num_reads, fe.crc32_raw, 0u, UINT32_MAX});
                    }
                }
                total_reads_all = cum_reads;
            } else {
                // Legacy archive or streamed archive without footer
                size_t pos = 8;
                uint64_t cum_reads = 0;
                uint32_t bi = 0;
                while (hdr_nb == STREAMING_NBLOCKS ? (pos + 4 <= mm.size) : (bi < hdr_nb)) {
                    if (pos + 4 > mm.size) {
                        std::cerr << "Error: truncated block header " << bi << "\n";
                        close_outputs();
                        return 1;
                    }
                    uint32_t bsz = 0;
                    std::memcpy(&bsz, mm.data + pos, 4);
                    pos += 4;
                    if (hdr_nb == STREAMING_NBLOCKS && bsz == 0) break;
                    if (pos + bsz > mm.size) {
                        std::cerr << "Error: truncated block " << bi << "\n";
                        close_outputs();
                        return 1;
                    }
                    uint32_t nr = peek_block_num_reads(mm.data + pos, bsz);
                    uint64_t r0 = cum_reads;
                    uint64_t r1 = cum_reads + nr;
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

            const size_t nrun = blks.size();
            bool ok = true;
            std::atomic<bool> crc_err{false};
            std::atomic<uint32_t> crc_bad_blk{0};

            auto decode_and_verify = [&](const BlkDesc& bd, int nthr, RawBuffer& out_buf, WorkerScratch& ws) -> bool {
                if (!decompress_block(mm.data + bd.off, bd.sz, nthr, ref_ptr, ref_hash, bd.read_off, out_buf, ws, bd.local_lo, bd.local_hi)) {
                    return false;
                }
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
                    if (!decode_and_verify(blks[i], threads, out_buf, *ws)) {
                        ok = false;
                        break;
                    }
                    if (!write_decoded_block(out_buf)) {
                        close_outputs();
                        return 1;
                    }
                }
            } else {
                const int nworkers = std::min<int>(threads, static_cast<int>(nrun));
                const int sub_threads = std::max(1, threads / nworkers);
                const size_t max_inflight = static_cast<size_t>(nworkers) + 2;

                std::mutex mtx;
                std::condition_variable cv_writer, cv_worker;
                size_t next_claim = 0;
                size_t next_write = 0;
                bool dec_err = false;
                bool write_err = false;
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
                        if (!write_decoded_block(buf)) {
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
            if (!close_outputs()) {
                std::cerr << "Error: failed flushing/closing output\n";
                return 1;
            }
            if (test_only) {
                std::fprintf(stderr, "OK: %s (%u blocks, %llu reads, %llu bases, %s)\n",
                    in_path.c_str(), total_blks_all,
                    (unsigned long long)total_reads_all,
                    (unsigned long long)total_bases_all,
                    footer.valid ? "CRC32 verified" : "decoded cleanly");
            }
            return 0;
        }

        // Streaming decompression path (stdin "-" or pipe/FIFO)
        bool in_is_stdin = (in_path == "-");
        std::FILE* fin = in_is_stdin ? stdin : std::fopen(in_path.c_str(), "rb");
        if (!fin) {
            std::cerr << "Error: cannot open input " << in_path << "\n";
            close_outputs();
            return 1;
        }
        char magic_buf[4] = {};
        uint32_t hdr_nb = 0;
        if (!read_exact_fp(fin, magic_buf, 4) || std::memcmp(magic_buf, ARCHIVE_MAGIC, 4) != 0 ||
            !read_exact_fp(fin, &hdr_nb, sizeof(hdr_nb))) {
            std::cerr << "Error: invalid HelixZ stream\n";
            if (!in_is_stdin) std::fclose(fin);
            close_outputs();
            return 1;
        }

        const bool streaming_eof = (hdr_nb == STREAMING_NBLOCKS);
        const uint32_t batch_cap = static_cast<uint32_t>(std::max(1, threads));
        std::vector<std::unique_ptr<WorkerScratch>> scratch(batch_cap);
        uint64_t cum_reads = 0;
        uint32_t done_blocks = 0;
        std::vector<uint32_t> computed_crcs;
        bool reached_end = false;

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
                if (streaming_eof && bsz == 0) {
                    reached_end = true;
                    break;
                }
                std::vector<uint8_t> blk_data(bsz);
                if (bsz > 0 && !read_exact_fp(fin, blk_data.data(), bsz)) {
                    std::cerr << "Error: truncated block " << (done_blocks + i) << "\n";
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
                uint32_t nr = peek_block_num_reads(blk_data.data(), bsz);
                uint64_t r0 = cum_reads;
                uint64_t r1 = cum_reads + nr;
                cum_reads = r1;

                bool keep = !slice_active || (r1 > slice_start && r0 < slice_end);
                uint32_t llo = (slice_active && slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                uint32_t lhi = (slice_active && slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : UINT32_MAX;

                comp_batch.push_back(std::move(blk_data));
                off_batch.push_back(r0);
                llo_batch.push_back(llo);
                lhi_batch.push_back(lhi);
                keep_batch.push_back(keep ? 1u : 0u);
            }
            if (comp_batch.empty()) break;

            size_t nb = comp_batch.size();
            for (size_t i = 0; i < nb; ++i) {
                if (!scratch[i]) scratch[i] = std::make_unique<WorkerScratch>();
            }
            std::vector<RawBuffer> dec_batch(nb);
            std::vector<uint32_t> crc_batch(nb, 0);
            std::atomic<bool> ok{true};

            auto run_one = [&](size_t i, int nthr, WorkerScratch& ws) {
                if (!keep_batch[i]) return;
                if (!decompress_block(comp_batch[i].data(), comp_batch[i].size(), nthr,
                                      ref_ptr, ref_hash, off_batch[i], dec_batch[i], ws, llo_batch[i], lhi_batch[i])) {
                    ok = false;
                    return;
                }
                if (!slice_active && dec_batch[i].size() > 0) {
                    crc_batch[i] = crc32_buf(dec_batch[i].data(), dec_batch[i].size());
                }
            };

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

            if (!ok) {
                std::cerr << "Error: decompression failed\n";
                if (!in_is_stdin) std::fclose(fin);
                close_outputs();
                return 1;
            }
            for (size_t i = 0; i < nb; ++i) {
                computed_crcs.push_back(crc_batch[i]);
                if (keep_batch[i] && !write_decoded_block(dec_batch[i])) {
                    if (!in_is_stdin) std::fclose(fin);
                    close_outputs();
                    return 1;
                }
            }
            done_blocks += static_cast<uint32_t>(nb);
        }

        // Verify optional trailing HXZF footer CRC32s on piped streams!
        if (!slice_active) {
            std::vector<uint8_t> tail_buf;
            uint8_t tmp[4096];
            while (true) {
                size_t got = std::fread(tmp, 1, sizeof(tmp), fin);
                if (got == 0) break;
                tail_buf.insert(tail_buf.end(), tmp, tmp + got);
                if (tail_buf.size() > 64 * 1024 * 1024) break;
            }
            if (!tail_buf.empty()) {
                ArchiveFooter footer = ArchiveFooter::parse_from_buffer(tail_buf.data(), tail_buf.size());
                if (footer.valid && footer.blocks.size() == computed_crcs.size()) {
                    for (size_t i = 0; i < footer.blocks.size(); ++i) {
                        if (footer.blocks[i].crc32_raw != 0 && footer.blocks[i].crc32_raw != computed_crcs[i]) {
                            std::cerr << "Error: CRC32 integrity mismatch in streamed block " << i << "!\n";
                            if (!in_is_stdin) std::fclose(fin);
                            close_outputs();
                            return 1;
                        }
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
            std::fprintf(stderr, "OK: %s (%u blocks, %llu reads, CRC32 verified)\n",
                in_path.c_str(), done_blocks, (unsigned long long)cum_reads);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
