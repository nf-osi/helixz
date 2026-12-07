#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include "header_codec.hpp"
#include "dna_codec.hpp"
#include "qual_codec.hpp"
#include "paq_qual_codec.hpp"
#include "ref_dna_codec.hpp"
#include "bio_lossy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <thread>
#include <future>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <memory>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace helixz;

static constexpr char MAGIC[4] = {'H', 'X', 'Z', '1'};
static constexpr size_t DEFAULT_BLOCK_SIZE = 64 * 1024 * 1024; // 64 MB per block

struct MMapFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int fd = -1;

    bool open_ro(const std::string& path) {
#if defined(__unix__) || defined(__APPLE__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            size = 0;
            return false;
        }
        ::madvise(p, size, MADV_SEQUENTIAL);
        data = static_cast<const uint8_t*>(p);
        return true;
#else
        (void)path;
        return false;
#endif
    }

    ~MMapFile() {
#if defined(__unix__) || defined(__APPLE__)
        if (data && size > 0) ::munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
#endif
    }
};

// Non-zero-initializing output buffer for FASTQ decompression (avoids 50+ MB redundant memset(0)!)
struct RawBuffer {
    std::unique_ptr<uint8_t[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            ptr = std::make_unique_for_overwrite<uint8_t[]>(n);
            cap = n;
        }
        sz = n;
    }
    void shrink_len(size_t n) { sz = n; }
    uint8_t* data() { return ptr.get(); }
    const uint8_t* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
    void reset() { ptr.reset(); sz = 0; cap = 0; }
};

static inline bool write_all_fp(std::FILE* fp, const void* buf, size_t n) {
    return n == 0 || std::fwrite(buf, 1, n, fp) == n;
}

template <typename T>
static void write_pod(std::vector<uint8_t>& dst, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    dst.insert(dst.end(), p, p + sizeof(T));
}

template <typename T>
static bool read_pod(const uint8_t*& ptr, const uint8_t* end, T& v) {
    if (static_cast<size_t>(end - ptr) < sizeof(T)) return false;
    std::memcpy(&v, ptr, sizeof(T));
    ptr += sizeof(T);
    return true;
}

struct BlockStats {
    uint64_t raw_bytes = 0;
    uint64_t num_reads = 0;
    uint64_t total_bases = 0;
    uint64_t len_bytes = 0;
    uint64_t hdr_bytes = 0;
    uint64_t dna_bytes = 0;
    uint64_t qual_bytes = 0;
    uint64_t meta_bytes = 0;
    double dna_ms = 0;
    double qual_ms = 0;
    double hdr_ms = 0;
};

struct WorkerScratch {
    DnaCodec dcodec;
    QualCodec qcodec;
    std::vector<uint8_t> seqs;
    std::vector<uint8_t> quals;
};

static std::vector<uint8_t> compress_block(
    const uint8_t* data, size_t size, int threads, int level,
    const std::string* ref_graph, uint64_t ref_hash,
    const RefPanGraphCodec::BaseRefIndex* base_idx,
    QualLossyMode qmode, bool canonical_hdr, bool reorder_by_coord,
    BlockStats& stats, WorkerScratch& ws)
{
    stats = {};
    stats.raw_bytes = size;
    bool fast_mode = (level == 1);
    bool ultra_mode = (level >= 3);
    bool use_ref = (ref_graph != nullptr && !ref_graph->empty());

    FastqBlock blk = parse_fastq_buffer(data, size);
    std::vector<uint8_t> wrap_flat_buf;
    uint32_t wrap_width = 0;
    const uint8_t* active_data = data;
    std::vector<uint8_t> out;

    if (!blk.valid_fastq && size > 0) {
        if (parse_wrapped_fastq_buffer(data, size, wrap_flat_buf, blk, wrap_width)) {
            active_data = wrap_flat_buf.data();
        }
    }

    if (!blk.valid_fastq) {
        // Lossless raw fallback (order-1 range coded)
        out.push_back(1); // RAW_FALLBACK
        uint64_t raw_len = size;
        write_pod(out, raw_len);
        RangeEncoder rc(size / 2 + 1024);
        std::vector<BitTreeModel<8>> o1(256);
        uint8_t prev = 0;
        for (size_t i = 0; i < size; ++i) {
            o1[prev].encode(rc, data[i], 5);
            prev = data[i];
        }
        rc.finish();
        uint32_t clen = static_cast<uint32_t>(rc.out.size());
        write_pod(out, clen);
        out.insert(out.end(), rc.out.begin(), rc.out.end());
        return out;
    }

    // Optional biologically-lossless preprocessing (DNA stays 100% bit-exact!)
    std::vector<uint8_t> work_buf;
    bool do_reorder = (reorder_by_coord && use_ref);
    if (qmode != QualLossyMode::LOSSLESS || do_reorder) {
        BioTransformResult bt = use_ref
            ? transform_ref_pileup_bio(active_data, blk, *ref_graph, qmode, do_reorder, base_idx)
            : transform_qual_ref_free(active_data, blk, qmode);

        // Materialize contiguous working buffer for transformed quals / reordered records
        size_t est = blk.total_bases * 2 + (canonical_hdr ? 0 : blk.total_header_bytes + blk.records.size() * 8) + 64;
        work_buf.reserve(est);
        std::vector<FastqRecordView> new_recs;
        new_recs.reserve(blk.records.size());
        for (uint32_t orig_i : bt.read_order) {
            const auto& r = blk.records[orig_i];
            FastqRecordView nr{};
            if (!canonical_hdr) {
                nr.header.off = work_buf.size();
                nr.header.len = r.header.len;
                if (r.header.len) work_buf.insert(work_buf.end(), active_data + r.header.off, active_data + r.header.off + r.header.len);
                nr.plus.off = work_buf.size();
                nr.plus.len = r.plus.len;
                if (r.plus.len) work_buf.insert(work_buf.end(), active_data + r.plus.off, active_data + r.plus.off + r.plus.len);
            }
            nr.seq.off = work_buf.size();
            nr.seq.len = r.seq.len;
            if (r.seq.len) work_buf.insert(work_buf.end(), active_data + r.seq.off, active_data + r.seq.off + r.seq.len);

            nr.qual.off = work_buf.size();
            nr.qual.len = r.qual.len;
            uint64_t qoff = bt.qual_offsets[orig_i];
            if (r.qual.len) work_buf.insert(work_buf.end(), bt.transformed_quals.data() + qoff, bt.transformed_quals.data() + qoff + r.qual.len);

            new_recs.push_back(nr);
        }
        blk.records = std::move(new_recs);
        active_data = work_buf.data();
    }

    uint32_t num_reads = static_cast<uint32_t>(blk.records.size());
    stats.num_reads = num_reads;
    stats.total_bases = blk.total_bases;

    // Find mode read length (sampling first 4096 reads)
    uint32_t mode_len = 0;
    {
        std::unordered_map<uint32_t, uint32_t> lcnt;
        uint32_t lim = std::min<uint32_t>(num_reads, 4096);
        uint32_t best = 0;
        for (uint32_t i = 0; i < lim; ++i) {
            uint32_t l = blk.records[i].seq.len;
            uint32_t c = ++lcnt[l];
            if (c > best) { best = c; mode_len = l; }
        }
    }

    // 1. Lengths stream (tiny, super fast)
    RangeEncoder rc_len(std::max<size_t>(1024, num_reads / 4));
    {
        HeaderCodecState lstate;
        lstate.mode_len = mode_len;
        lstate.prev_len = mode_len;
        for (const auto& rec : blk.records) {
            lstate.encode_length(rc_len, rec.seq.len);
        }
        rc_len.finish();
    }

    // Launch Header + Quality encoding in parallel with DNA when threads >= 2!
    double hdr_ms_local = 0;
    double qual_ms_local = 0;
    std::vector<uint8_t> qual_alpha;
    uint8_t qual_mode_sym = 0;
    std::vector<uint8_t> hdr_out;
    std::vector<uint8_t> qual_out;

    uint64_t avg_len = blk.records.empty() ? 0 : (blk.total_bases / blk.records.size());
    bool qual_first = false;
    if (use_ref && !ultra_mode && avg_len <= 300 && blk.total_bases > 0) {
        uint8_t qseen[256]{};
        for (const auto& rec : blk.records) {
            const uint8_t* qp = active_data + rec.qual.off;
            uint32_t n = rec.qual.len;
            for (uint32_t i = 0; i < n; ++i) qseen[qp[i]] = 1;
        }
        int qcnt = 0;
        for (int i = 0; i < 256; ++i) qcnt += qseen[i];
        qual_first = (qcnt > 1 && qcnt <= 64);
    }

    std::vector<uint8_t> is_mate_r2;
    auto encode_hdr_fn = [&]() {
        if (!canonical_hdr) {
            auto t0 = std::chrono::steady_clock::now();
            RangeEncoder rc_hdr(blk.total_header_bytes / 4 + 4096);
            HeaderCodecState hstate;
            is_mate_r2.assign(blk.records.size(), 0);
            for (size_t ri = 0; ri < blk.records.size(); ++ri) {
                const auto& rec = blk.records[ri];
                const uint8_t* hp = active_data + rec.header.off;
                const uint8_t* pp = active_data + rec.plus.off;
                bool is_r2 = false;
                hstate.encode_header(rc_hdr, hp, rec.header.len, rec.seq.len, &is_r2);
                is_mate_r2[ri] = is_r2 ? 1u : 0u;
                hstate.encode_plus(rc_hdr, pp, rec.plus.len, hp, rec.header.len);
            }
            rc_hdr.finish();
            hdr_ms_local = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            hdr_out = std::move(rc_hdr.out);
        }
    };

    auto encode_qual_fn = [&]() {
        auto t0 = std::chrono::steady_clock::now();
        RangeEncoder rc_qual(blk.total_bases / 3 + 4096);
        if (ultra_mode) {
            PaqQualCodec::encode_block(rc_qual, active_data, blk, qual_alpha, qual_mode_sym);
        } else {
            std::vector<uint8_t> empty_mm;
            ws.qcodec.encode_block(rc_qual, active_data, blk.records, empty_mm, qual_alpha, qual_mode_sym, qual_first);
        }
        rc_qual.finish();
        qual_ms_local = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        qual_out = std::move(rc_qual.out);
    };

    std::future<void> h_fut, q_fut;
    if (threads >= 3 && !use_ref) {
        h_fut = std::async(std::launch::async, encode_hdr_fn);
        q_fut = std::async(std::launch::async, encode_qual_fn);
    } else if (threads >= 2) {
        if (use_ref) {
            q_fut = std::async(std::launch::async, encode_qual_fn);
            encode_hdr_fn();
        } else {
            q_fut = std::async(std::launch::async, [&]() {
                encode_hdr_fn();
                encode_qual_fn();
            });
        }
    } else if (use_ref) {
        encode_hdr_fn();
    }

    // 2. DNA stream on main thread (Reference/Pangenome Graph or Reference-Free)
    uint8_t dna_flags = 0;
    std::vector<uint8_t> mismatch_flags;
    std::vector<uint8_t> dna_out;
    {
        auto t0 = std::chrono::steady_clock::now();
        if (use_ref) {
            RangeEncoder rc_dna(blk.total_bases / 4 + 4096);
            const uint8_t* mate_ptr = is_mate_r2.empty() ? nullptr : is_mate_r2.data();
            RefPanGraphCodec::encode_block(rc_dna, active_data, blk, *ref_graph, base_idx, qual_first, mate_ptr);
            rc_dna.finish();
            dna_out = std::move(rc_dna.out);
        } else {
            ws.dcodec.encode_block_streams(dna_out, active_data, blk.records, blk.total_bases, dna_flags, mismatch_flags, fast_mode);
        }
        stats.dna_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    if (threads >= 3 && !use_ref) {
        h_fut.get();
        q_fut.get();
    } else if (threads >= 2) {
        q_fut.get();
    } else {
        if (!use_ref) encode_hdr_fn();
        encode_qual_fn();
    }
    stats.hdr_ms = hdr_ms_local;
    stats.qual_ms = qual_ms_local;

    // Serialize block: blk_type 0 = standard FASTQ, 2 = canonical-header FASTQ, 3 = wrapped FASTQ
    out.reserve(84 + qual_alpha.size() + rc_len.out.size() + hdr_out.size() + dna_out.size() + qual_out.size());
    uint8_t blk_type_out = canonical_hdr ? 2 : (wrap_width > 0 ? 3 : 0);
    out.push_back(blk_type_out);
    uint8_t flags = (blk.use_crlf ? 1u : 0u)
                  | (blk.has_trailing_eol ? 2u : 0u)
                  | ((dna_flags & 15u) << 2)
                  | (ultra_mode ? 64u : 0u)
                  | (use_ref ? 128u : 0u);
    out.push_back(flags);
    if (use_ref) {
        write_pod(out, ref_hash);
    }
    if (blk_type_out == 3) {
        write_pod(out, wrap_width);
    }
    write_pod(out, num_reads);
    write_pod(out, blk.total_bases);
    write_pod(out, mode_len);
    uint16_t qa_sz = static_cast<uint16_t>(qual_alpha.size());
    write_pod(out, qa_sz);
    out.push_back(qual_mode_sym);
    out.insert(out.end(), qual_alpha.begin(), qual_alpha.end());

    uint32_t len_sz = static_cast<uint32_t>(rc_len.out.size());
    uint32_t hdr_sz = static_cast<uint32_t>(hdr_out.size());
    uint32_t dna_sz = static_cast<uint32_t>(dna_out.size());
    uint32_t qual_sz = static_cast<uint32_t>(qual_out.size());
    write_pod(out, len_sz);
    write_pod(out, hdr_sz);
    write_pod(out, dna_sz);
    write_pod(out, qual_sz);

    stats.meta_bytes = out.size();
    stats.len_bytes = len_sz;
    stats.hdr_bytes = hdr_sz;
    stats.dna_bytes = dna_sz;
    stats.qual_bytes = qual_sz;

    out.insert(out.end(), rc_len.out.begin(), rc_len.out.end());
    out.insert(out.end(), hdr_out.begin(), hdr_out.end());
    out.insert(out.end(), dna_out.begin(), dna_out.end());
    out.insert(out.end(), qual_out.begin(), qual_out.end());
    return out;
}

static bool decompress_block(
    const uint8_t* data, size_t size, int threads,
    const std::string* ref_graph, uint64_t ref_hash,
    uint64_t block_read_offset, RawBuffer& out,
    WorkerScratch& ws)
{
    const uint8_t* ptr = data;
    const uint8_t* end = data + size;

    uint8_t blk_type = 0;
    if (!read_pod(ptr, end, blk_type)) return false;

    if (blk_type == 1) {
        uint64_t raw_len = 0;
        uint32_t clen = 0;
        if (!read_pod(ptr, end, raw_len) || !read_pod(ptr, end, clen)) return false;
        if (static_cast<size_t>(end - ptr) < clen) return false;
        RangeDecoder rc(ptr, clen);
        std::vector<BitTreeModel<8>> o1(256);
        out.alloc_uninit(raw_len);
        uint8_t* odst = out.data();
        uint8_t prev = 0;
        for (uint64_t i = 0; i < raw_len; ++i) {
            uint8_t b = static_cast<uint8_t>(o1[prev].decode(rc, 5));
            odst[i] = b;
            prev = b;
        }
        return true;
    }

    if (blk_type != 0 && blk_type != 2 && blk_type != 3) return false;
    bool canonical_hdr = (blk_type == 2);

    uint8_t flags = 0;
    if (!read_pod(ptr, end, flags)) return false;

    bool use_crlf = (flags & 1u) != 0;
    bool has_trailing_eol = (flags & 2u) != 0;
    uint8_t dna_flags = (flags >> 2) & 15u;
    bool ultra_mode = (flags & 64u) != 0;
    bool use_ref = (flags & 128u) != 0;

    if (use_ref) {
        uint64_t expected_hash = 0;
        if (!read_pod(ptr, end, expected_hash)) return false;
        if (!ref_graph || ref_graph->empty()) {
            std::cerr << "Error: archive was compressed with -r reference/pangenome; pass the same -r <ref.fa> to decompress\n";
            return false;
        }
        if (expected_hash != ref_hash) {
            std::cerr << "Error: reference/pangenome checksum mismatch! Pass the exact same -r FASTA file(s) used for compression\n";
            return false;
        }
    }

    uint32_t wrap_width = 0;
    if (blk_type == 3) {
        if (!read_pod(ptr, end, wrap_width) || wrap_width == 0) return false;
    }

    uint32_t num_reads = 0;
    uint64_t total_bases = 0;
    uint32_t mode_len = 0;
    uint16_t qa_sz = 0;
    uint8_t qual_mode_sym = 0;

    if (!read_pod(ptr, end, num_reads) ||
        !read_pod(ptr, end, total_bases) ||
        !read_pod(ptr, end, mode_len) ||
        !read_pod(ptr, end, qa_sz) ||
        !read_pod(ptr, end, qual_mode_sym)) {
        return false;
    }
    if (static_cast<size_t>(end - ptr) < qa_sz) return false;
    std::vector<uint8_t> qual_alpha(ptr, ptr + qa_sz);
    ptr += qa_sz;

    uint32_t len_sz = 0, hdr_sz = 0, dna_sz = 0, qual_sz = 0;
    if (!read_pod(ptr, end, len_sz) ||
        !read_pod(ptr, end, hdr_sz) ||
        !read_pod(ptr, end, dna_sz) ||
        !read_pod(ptr, end, qual_sz)) {
        return false;
    }
    if (static_cast<size_t>(end - ptr) < uint64_t(len_sz) + hdr_sz + dna_sz + qual_sz) {
        return false;
    }

    const uint8_t* len_ptr = ptr; ptr += len_sz;
    const uint8_t* hdr_ptr = ptr; ptr += hdr_sz;
    const uint8_t* dna_ptr = ptr; ptr += dna_sz;
    const uint8_t* qual_ptr = ptr; ptr += qual_sz;

    // 1. Decode lengths
    std::vector<uint32_t> lengths(num_reads);
    {
        RangeDecoder rc_len(len_ptr, len_sz);
        HeaderCodecState lstate;
        lstate.mode_len = mode_len;
        lstate.prev_len = mode_len;
        for (uint32_t i = 0; i < num_reads; ++i) {
            lengths[i] = lstate.decode_length(rc_len);
        }
    }

    // 2. Decode DNA + Headers + Qualities with Lock-Free Streaming Pipeline when threads >= 2!
    struct DecodedHeaders {
        std::vector<uint8_t> hdr_buf;
        std::vector<uint64_t> hdr_off;
        std::vector<uint8_t> plus_buf;
        std::vector<uint64_t> plus_off;
    };

    std::vector<uint8_t>& seqs = ws.seqs;
    seqs.resize(total_bases); // pre-allocated so pointer is immutable during streaming!
    std::vector<uint8_t> mismatch_flags;
    std::vector<uint8_t>& quals = ws.quals;
    quals.resize(total_bases); // pre-allocated so pointer is immutable during qual_first streaming!
    DecodedHeaders dh;
    std::atomic<uint32_t> dna_reads_done{0};
    std::atomic<uint32_t> qual_reads_done{0};

    uint64_t avg_len = lengths.empty() ? 0 : (total_bases / lengths.size());
    bool qual_first = (use_ref && !ultra_mode && avg_len <= 300 && total_bases > 0 && qa_sz > 1 && qa_sz <= 64);

    std::vector<uint8_t> is_mate_r2;
    auto decode_hdr_fn = [&]() {
        if (!canonical_hdr) {
            dh.hdr_buf.reserve(static_cast<size_t>(num_reads) * 48);
            dh.hdr_off.reserve(static_cast<size_t>(num_reads) + 1);
            dh.plus_buf.reserve(static_cast<size_t>(num_reads) * 4);
            dh.plus_off.reserve(static_cast<size_t>(num_reads) + 1);
            is_mate_r2.assign(num_reads, 0);
            RangeDecoder rc_hdr(hdr_ptr, hdr_sz);
            HeaderCodecState hstate;
            for (uint32_t i = 0; i < num_reads; ++i) {
                dh.hdr_off.push_back(dh.hdr_buf.size());
                bool is_r2 = false;
                hstate.decode_header(rc_hdr, dh.hdr_buf, lengths[i], &is_r2);
                is_mate_r2[i] = is_r2 ? 1u : 0u;
                uint64_t hs = dh.hdr_off.back();
                uint32_t hl = static_cast<uint32_t>(dh.hdr_buf.size() - hs);

                dh.plus_off.push_back(dh.plus_buf.size());
                hstate.decode_plus(rc_hdr, dh.plus_buf, dh.hdr_buf.data() + hs, hl);
            }
            dh.hdr_off.push_back(dh.hdr_buf.size());
            dh.plus_off.push_back(dh.plus_buf.size());
        }
    };

    auto decode_qual_fn = [&](const std::atomic<uint32_t>* dna_done_ptr, std::atomic<uint32_t>* qual_done_ptr) {
        RangeDecoder rc_qual(qual_ptr, qual_sz);
        if (ultra_mode) {
            PaqQualCodec::decode_block(rc_qual, lengths, seqs.data(), qual_alpha, quals, dna_done_ptr);
        } else {
            std::vector<uint8_t> empty_mm;
            ws.qcodec.decode_block(rc_qual, lengths, seqs, empty_mm, qual_alpha, qual_mode_sym, quals,
                                   qual_first ? nullptr : dna_done_ptr,
                                   qual_first,
                                   qual_first ? qual_done_ptr : nullptr);
        }
    };

    std::atomic<bool> dna_ok{true};
    auto decode_dna_fn = [&](std::atomic<uint32_t>* dna_done_ptr, const std::atomic<uint32_t>* qual_done_ptr) {
        if (use_ref) {
            RangeDecoder rc_dna(dna_ptr, dna_sz);
            const uint8_t* mate_ptr = is_mate_r2.empty() ? nullptr : is_mate_r2.data();
            RefPanGraphCodec::decode_block(rc_dna, lengths, *ref_graph, seqs,
                                           qual_first ? nullptr : dna_done_ptr,
                                           qual_first ? quals.data() : nullptr,
                                           qual_first ? qual_done_ptr : nullptr,
                                           mate_ptr);
        } else {
            if (!ws.dcodec.decode_block_streams(dna_ptr, dna_sz, lengths, total_bases, dna_flags, seqs, mismatch_flags, dna_done_ptr)) {
                dna_ok = false;
                if (dna_done_ptr) dna_done_ptr->store(num_reads, std::memory_order_release);
            }
        }
    };

    if (threads >= 3 && !use_ref) {
        auto h_fut = std::async(std::launch::async, decode_hdr_fn);
        auto q_fut = std::async(std::launch::async, decode_qual_fn, &dna_reads_done, nullptr);
        decode_dna_fn(&dna_reads_done, nullptr);
        h_fut.get();
        q_fut.get();
    } else if (threads >= 2) {
        if (use_ref && qual_first) {
            auto q_fut = std::async(std::launch::async, decode_qual_fn, nullptr, &qual_reads_done);
            decode_hdr_fn();
            decode_dna_fn(nullptr, &qual_reads_done);
            q_fut.get();
        } else if (use_ref) {
            decode_hdr_fn();
            auto q_fut = std::async(std::launch::async, decode_qual_fn, &dna_reads_done, nullptr);
            decode_dna_fn(&dna_reads_done, nullptr);
            q_fut.get();
        } else {
            auto hq_fut = std::async(std::launch::async, [&]() {
                decode_hdr_fn();
                decode_qual_fn(&dna_reads_done, nullptr);
            });
            decode_dna_fn(&dna_reads_done, nullptr);
            hq_fut.get();
        }
    } else if (qual_first) {
        decode_hdr_fn();
        decode_qual_fn(nullptr, nullptr);
        decode_dna_fn(nullptr, nullptr);
    } else {
        if (use_ref) decode_hdr_fn();
        decode_dna_fn(nullptr, nullptr);
        if (!use_ref) decode_hdr_fn();
        decode_qual_fn(nullptr, nullptr);
    }
    if (!dna_ok) return false;

    // 3. Direct memcpy FASTQ reassembly (zero-fill-free!)
    size_t eol_len = use_crlf ? 2 : 1;
    size_t num_eols = (num_reads == 0) ? 0 : (static_cast<size_t>(num_reads) * 4 - (has_trailing_eol ? 0 : 1));
    const uint8_t* sbase = seqs.data();
    const uint8_t* qbase = quals.data();

    if (canonical_hdr) {
        size_t max_sz = 2 * static_cast<size_t>(total_bases) + static_cast<size_t>(num_reads) * (24 + 4 * eol_len);
        out.alloc_uninit(max_sz);
        uint8_t* dst = out.data();
        auto write_eol = [&]() {
            if (use_crlf) *dst++ = '\r';
            *dst++ = '\n';
        };
        uint8_t rev[24];
        uint64_t g_base = 0;
        for (uint32_t i = 0; i < num_reads; ++i) {
            *dst++ = '@';
            uint64_t v = block_read_offset + i + 1;
            int nd = 0;
            do { rev[nd++] = static_cast<uint8_t>('0' + (v % 10u)); v /= 10u; } while (v != 0);
            while (nd > 0) *dst++ = rev[--nd];
            write_eol();

            uint32_t rlen = lengths[i];
            if (rlen) { std::memcpy(dst, sbase + g_base, rlen); dst += rlen; }
            write_eol();

            *dst++ = '+';
            write_eol();

            if (rlen) { std::memcpy(dst, qbase + g_base, rlen); dst += rlen; }
            if (i + 1 < num_reads || has_trailing_eol) {
                write_eol();
            }
            g_base += rlen;
        }
        out.shrink_len(static_cast<size_t>(dst - out.data()));
        return true;
    }

    size_t extra_eols = 0;
    if (wrap_width > 0) {
        for (uint32_t i = 0; i < num_reads; ++i) {
            uint32_t rlen = lengths[i];
            if (rlen > wrap_width) extra_eols += static_cast<size_t>((rlen - 1) / wrap_width) * 2;
        }
    }
    size_t exact_size = dh.hdr_buf.size() + dh.plus_buf.size() + 2 * static_cast<size_t>(total_bases)
                      + static_cast<size_t>(num_reads) * 2 + (num_eols + extra_eols) * eol_len;
    out.alloc_uninit(exact_size);
    uint8_t* dst = out.data();

    auto write_eol = [&]() {
        if (use_crlf) *dst++ = '\r';
        *dst++ = '\n';
    };

    const uint8_t* hbase = dh.hdr_buf.data();
    const uint8_t* pbase = dh.plus_buf.data();

    uint64_t g_base = 0;
    if (wrap_width == 0) {
        for (uint32_t i = 0; i < num_reads; ++i) {
            *dst++ = '@';
            uint64_t h0 = dh.hdr_off[i], hlen = dh.hdr_off[i + 1] - h0;
            if (hlen) { std::memcpy(dst, hbase + h0, hlen); dst += hlen; }
            write_eol();

            uint32_t rlen = lengths[i];
            if (rlen) { std::memcpy(dst, sbase + g_base, rlen); dst += rlen; }
            write_eol();

            *dst++ = '+';
            uint64_t p0 = dh.plus_off[i], plen = dh.plus_off[i + 1] - p0;
            if (plen) { std::memcpy(dst, pbase + p0, plen); dst += plen; }
            write_eol();

            if (rlen) { std::memcpy(dst, qbase + g_base, rlen); dst += rlen; }
            if (i + 1 < num_reads || has_trailing_eol) {
                write_eol();
            }
            g_base += rlen;
        }
    } else {
        auto write_wrapped = [&](const uint8_t* src, uint32_t rlen, bool trail_eol) {
            uint32_t pos = 0;
            while (pos < rlen) {
                uint32_t chunk = std::min(wrap_width, rlen - pos);
                std::memcpy(dst, src + pos, chunk);
                dst += chunk;
                pos += chunk;
                if (pos < rlen || trail_eol) write_eol();
            }
            if (rlen == 0 && trail_eol) write_eol();
        };
        for (uint32_t i = 0; i < num_reads; ++i) {
            *dst++ = '@';
            uint64_t h0 = dh.hdr_off[i], hlen = dh.hdr_off[i + 1] - h0;
            if (hlen) { std::memcpy(dst, hbase + h0, hlen); dst += hlen; }
            write_eol();

            uint32_t rlen = lengths[i];
            write_wrapped(sbase + g_base, rlen, true);

            *dst++ = '+';
            uint64_t p0 = dh.plus_off[i], plen = dh.plus_off[i + 1] - p0;
            if (plen) { std::memcpy(dst, pbase + p0, plen); dst += plen; }
            write_eol();

            write_wrapped(qbase + g_base, rlen, (i + 1 < num_reads || has_trailing_eol));
            g_base += rlen;
        }
    }

    return true;
}

static void print_usage(const char* prog) {
    std::cerr << "HelixZ - Ultra-fast Lossless & Biologically-Lossless Genomic FASTQ Compressor\n"
              << "Usage:\n"
              << "  " << prog << " c [-1|-2|-3] [-r ref.fa[,ref2.fa,...]] [-q mode] [-H] [-R] [--bio|--bio-max] [-t N] [-b MB] [-v] <in.fastq> <out.hxz>\n"
              << "  " << prog << " d [-r ref.fa[,ref2.fa,...]] [-t N] [-v] <in.hxz> <out.fastq>\n"
              << "Lossless Options (100% SHA-256 byte-exact by default):\n"
              << "  -1            Fast mode (higher speed, slightly lower compression)\n"
              << "  -2            High compression mode (default)\n"
              << "  -3            Ultra mode (13-model PAQ/CMIX logistic quality mixer + K-Means + DNA 5-mer)\n"
              << "  -r <FASTA>    Reference genome or comma-separated multi-strain pangenome FASTA(s)\n"
              << "Biologically-Lossless (Variant-Exact) Options (DNA stays 100% bit-exact!):\n"
              << "  -q <mode>     Quality mode: lossless (default), rta4 (Illumina 4-bin),\n"
              << "                bio (pileup-gated variant-exact), bio-max (pileup-gated + RTA4)\n"
              << "  -H            Canonical sequential read headers (@1, @2, ... and +; 0 header bytes)\n"
              << "  -R            Coordinate-reorder reads along -r reference/pangenome graph\n"
              << "  --bio         Preset: -q bio -H (plus -R when -r is provided)\n"
              << "  --bio-max     Preset: -q bio-max -H (plus -R when -r is provided)\n"
              << "General Options:\n"
              << "  -t <N>        Number of threads (default: hardware concurrency)\n"
              << "  -b <MB>       Block size in MB (default: 64)\n"
              << "  -v            Print per-stream compression diagnostics\n";
}

static bool read_next_chunk(
    std::ifstream& fin, size_t target_size,
    std::vector<uint8_t>& carry, std::vector<uint8_t>& chunk_out,
    bool& eof_reached)
{
    chunk_out.clear();
    if (carry.empty() && eof_reached) return false;

    chunk_out.swap(carry);
    constexpr size_t IO_STEP = 4 * 1024 * 1024;
    while (!eof_reached && chunk_out.size() <= target_size) {
        size_t need = std::max(IO_STEP, target_size - chunk_out.size() + 65536);
        size_t old_sz = chunk_out.size();
        chunk_out.resize(old_sz + need);
        fin.read(reinterpret_cast<char*>(chunk_out.data() + old_sz), static_cast<std::streamsize>(need));
        std::streamsize got = fin.gcount();
        chunk_out.resize(old_sz + static_cast<size_t>(got));
        if (got < static_cast<std::streamsize>(need)) {
            eof_reached = true;
            break;
        }
    }

    if (chunk_out.empty()) return false;
    if (eof_reached && chunk_out.size() <= target_size) return true;

    // Split cleanly between 4-line FASTQ records once >= target_size bytes are scanned
    size_t pos = 0;
    while (pos < target_size) {
        bool forced_raw_split = false;
        for (int l = 0; l < 4; ++l) {
            while (true) {
                const uint8_t* nl = (pos < chunk_out.size())
                    ? static_cast<const uint8_t*>(std::memchr(chunk_out.data() + pos, '\n', chunk_out.size() - pos))
                    : nullptr;
                if (nl) {
                    pos = static_cast<size_t>((nl + 1) - chunk_out.data());
                    break;
                }
                if (eof_reached) {
                    return true;
                }
                // Guard against non-FASTQ binary files with no newlines
                if (chunk_out.size() >= target_size * 2) {
                    pos = target_size;
                    forced_raw_split = true;
                    break;
                }
                size_t old_sz = chunk_out.size();
                chunk_out.resize(old_sz + IO_STEP);
                fin.read(reinterpret_cast<char*>(chunk_out.data() + old_sz), static_cast<std::streamsize>(IO_STEP));
                std::streamsize got = fin.gcount();
                chunk_out.resize(old_sz + static_cast<size_t>(got));
                if (got < static_cast<std::streamsize>(IO_STEP)) {
                    eof_reached = true;
                }
            }
            if (forced_raw_split) break;
        }
        if (forced_raw_split) break;
    }

    if (pos < chunk_out.size()) {
        carry.assign(chunk_out.begin() + pos, chunk_out.end());
        chunk_out.resize(pos);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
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

    if (pos_args.size() != 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string ref_graph;
    uint64_t ref_hash = 0;
    const std::string* ref_ptr = nullptr;
    if (!ref_arg.empty()) {
        if (!RefPanGraphCodec::load_pangenome_paths(ref_arg, ref_graph, ref_hash)) {
            std::cerr << "Error: failed loading reference/pangenome FASTA(s): " << ref_arg << "\n";
            return 1;
        }
        ref_ptr = &ref_graph;
    }

    const std::string& in_path = pos_args[0];
    const std::string& out_path = pos_args[1];

    auto accum_stats = [](BlockStats& tot, const BlockStats& st) {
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

    if (mode == "c") {
        MMapFile mm;
        bool use_mmap = mm.open_ro(in_path);
        std::ifstream fin;
        if (!use_mmap) {
            fin.open(in_path, std::ios::binary);
            if (!fin) {
                std::cerr << "Error: cannot open input file " << in_path << "\n";
                return 1;
            }
        }
        std::FILE* fout = std::fopen(out_path.c_str(), "wb");
        if (!fout) {
            std::cerr << "Error: cannot open output file " << out_path << "\n";
            return 1;
        }
        std::setvbuf(fout, nullptr, _IOFBF, 1 << 20);

        // Lazily build read-only base reference k-mer index ONCE (overlapped with async quality encoding!)
        RefPanGraphCodec::BaseRefIndex base_ref_idx;
        const RefPanGraphCodec::BaseRefIndex* base_idx_ptr = nullptr;
        if (ref_ptr != nullptr && !ref_ptr->empty()) {
            base_ref_idx.bind(*ref_ptr);
            base_idx_ptr = &base_ref_idx;
        }

        // Write header with placeholder nblocks (patched at EOF)
        uint32_t nblocks = 0;
        bool io_ok = write_all_fp(fout, MAGIC, 4) && write_all_fp(fout, &nblocks, sizeof(nblocks));
        BlockStats tot{};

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
                    uint32_t bsz = static_cast<uint32_t>(cb.size());
                    if (!write_all_fp(fout, &bsz, sizeof(bsz)) || !write_all_fp(fout, cb.data(), bsz)) {
                        io_ok = false;
                        break;
                    }
                    ++nblocks;
                    accum_stats(tot, st);
                }
            } else {
                // Streaming lock-free-claim worker pool + async ordered writer thread (zero batch barriers!)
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
                        uint32_t bsz = static_cast<uint32_t>(buf.size());
                        if (!write_all_fp(fout, &bsz, sizeof(bsz)) || !write_all_fp(fout, buf.data(), bsz)) {
                            std::lock_guard<std::mutex> lk(mtx);
                            write_err = true;
                            cv_worker.notify_all();
                            break;
                        }
                        ++nblocks;
                        accum_stats(tot, st);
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
            // Streaming fallback for 0-byte files / non-regular inputs (pipes, FIFOs)
            std::vector<uint8_t> carry;
            bool eof_reached = false;
            const int batch_cap = std::max(1, threads);
            std::vector<std::unique_ptr<WorkerScratch>> scratch(batch_cap);

            while (io_ok) {
                std::vector<std::vector<uint8_t>> raw_batch;
                raw_batch.reserve(batch_cap);
                for (int b = 0; b < batch_cap; ++b) {
                    std::vector<uint8_t> chunk;
                    if (!read_next_chunk(fin, block_size, carry, chunk, eof_reached)) break;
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
                    uint32_t bsz = static_cast<uint32_t>(comp_batch[i].size());
                    if (!write_all_fp(fout, &bsz, sizeof(bsz)) || !write_all_fp(fout, comp_batch[i].data(), bsz)) {
                        io_ok = false;
                        break;
                    }
                    ++nblocks;
                    accum_stats(tot, st_batch[i]);
                }
            }
        }

        // Preserve empty 0-byte file support (1 empty block)
        if (io_ok && nblocks == 0) {
            BlockStats st{};
            auto ws = std::make_unique<WorkerScratch>();
            auto cb = compress_block(nullptr, 0, threads, level,
                ref_ptr, ref_hash, base_idx_ptr, qmode, canonical_hdr, reorder_by_coord, st, *ws);
            uint32_t bsz = static_cast<uint32_t>(cb.size());
            io_ok = write_all_fp(fout, &bsz, sizeof(bsz)) && write_all_fp(fout, cb.data(), bsz);
            nblocks = 1;
        }

        // Patch final block count at offset 4
        if (io_ok) {
            if (std::fseek(fout, 4, SEEK_SET) != 0 || !write_all_fp(fout, &nblocks, sizeof(nblocks))) {
                io_ok = false;
            }
        }
        if (std::fclose(fout) != 0) io_ok = false;
        if (!io_ok) {
            std::cerr << "Error: failed writing output file " << out_path << "\n";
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
    } else if (mode == "d") {
        MMapFile mm;
        bool use_mmap = mm.open_ro(in_path);
        std::ifstream fin;
        uint32_t nblocks = 0;

        if (use_mmap) {
            if (mm.size < 8 || std::memcmp(mm.data, MAGIC, 4) != 0) {
                std::cerr << "Error: invalid HelixZ file\n";
                return 1;
            }
            std::memcpy(&nblocks, mm.data + 4, sizeof(nblocks));
        } else {
            fin.open(in_path, std::ios::binary);
            if (!fin) {
                std::cerr << "Error: cannot open input file " << in_path << "\n";
                return 1;
            }
            char magic_buf[4] = {};
            if (!fin.read(magic_buf, 4) || std::memcmp(magic_buf, MAGIC, 4) != 0 ||
                !fin.read(reinterpret_cast<char*>(&nblocks), sizeof(nblocks))) {
                std::cerr << "Error: invalid HelixZ file\n";
                return 1;
            }
        }

        std::FILE* fout = std::fopen(out_path.c_str(), "wb");
        if (!fout) {
            std::cerr << "Error: cannot open output file " << out_path << "\n";
            return 1;
        }
        std::setvbuf(fout, nullptr, _IOFBF, 1 << 20);

        if (use_mmap) {
            struct BlkDesc { size_t off; uint32_t sz; uint64_t read_off; };
            std::vector<BlkDesc> blks;
            blks.reserve(nblocks);
            size_t pos = 8;
            uint64_t cum_reads = 0;
            for (uint32_t i = 0; i < nblocks; ++i) {
                if (pos + 4 > mm.size) {
                    std::cerr << "Error: truncated block header " << i << "\n";
                    std::fclose(fout);
                    return 1;
                }
                uint32_t bsz = 0;
                std::memcpy(&bsz, mm.data + pos, 4);
                pos += 4;
                if (pos + bsz > mm.size) {
                    std::cerr << "Error: truncated block " << i << "\n";
                    std::fclose(fout);
                    return 1;
                }
                blks.push_back({pos, bsz, cum_reads});
                const uint8_t* ptr = mm.data + pos;
                if (bsz >= 6 && (ptr[0] == 0 || ptr[0] == 2 || ptr[0] == 3)) {
                    size_t nr_off = 2 + ((ptr[1] & 128u) ? 8 : 0) + (ptr[0] == 3 ? 4 : 0);
                    if (bsz >= nr_off + 4) {
                        uint32_t nr = 0;
                        std::memcpy(&nr, ptr + nr_off, 4);
                        cum_reads += nr;
                    }
                }
                pos += bsz;
            }

            bool ok = true;
            if (nblocks <= 1 || threads == 1) {
                auto ws = std::make_unique<WorkerScratch>();
                RawBuffer out_buf;
                for (uint32_t i = 0; i < nblocks; ++i) {
                    if (!decompress_block(mm.data + blks[i].off, blks[i].sz, threads,
                                          ref_ptr, ref_hash, blks[i].read_off, out_buf, *ws)) {
                        ok = false;
                        break;
                    }
                    if (!write_all_fp(fout, out_buf.data(), out_buf.size())) {
                        std::cerr << "Error: failed writing output file " << out_path << "\n";
                        std::fclose(fout);
                        return 1;
                    }
                }
            } else {
                // Streaming lock-free-claim worker pool + async ordered writer thread (zero batch barriers!)
                const int nworkers = std::min<int>(threads, static_cast<int>(nblocks));
                const int sub_threads = std::max(1, threads / nworkers);
                const uint32_t max_inflight = static_cast<uint32_t>(nworkers) + 2;

                std::mutex mtx;
                std::condition_variable cv_writer, cv_worker;
                uint32_t next_claim = 0;
                uint32_t next_write = 0;
                bool dec_err = false;
                bool write_err = false;
                std::vector<RawBuffer> ready_buf(nblocks);
                std::vector<uint8_t> ready_flag(nblocks, 0);

                std::thread writer_thr([&]() {
                    while (true) {
                        RawBuffer buf;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_writer.wait(lk, [&]() {
                                return dec_err || write_err || next_write >= nblocks || ready_flag[next_write] != 0;
                            });
                            if (dec_err || write_err || next_write >= nblocks) break;
                            buf = std::move(ready_buf[next_write]);
                            ready_flag[next_write] = 2;
                            ++next_write;
                        }
                        cv_worker.notify_all();
                        if (!write_all_fp(fout, buf.data(), buf.size())) {
                            std::lock_guard<std::mutex> lk(mtx);
                            write_err = true;
                            cv_worker.notify_all();
                            break;
                        }
                        buf.reset(); // Release memory immediately after write!
                    }
                });

                std::vector<std::thread> workers;
                workers.reserve(nworkers);
                for (int w = 0; w < nworkers; ++w) {
                    workers.emplace_back([&]() {
                        auto ws = std::make_unique<WorkerScratch>();
                        while (true) {
                            uint32_t idx = 0;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv_worker.wait(lk, [&]() {
                                    return dec_err || write_err || next_claim >= nblocks || (next_claim - next_write) < max_inflight;
                                });
                                if (dec_err || write_err || next_claim >= nblocks) break;
                                idx = next_claim++;
                            }
                            RawBuffer buf;
                            if (!decompress_block(mm.data + blks[idx].off, blks[idx].sz, sub_threads,
                                                  ref_ptr, ref_hash, blks[idx].read_off, buf, *ws)) {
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
                    std::cerr << "Error: failed writing output file " << out_path << "\n";
                    std::fclose(fout);
                    return 1;
                }
            }

            if (!ok) {
                std::cerr << "Error: decompression failed\n";
                std::fclose(fout);
                return 1;
            }
            if (std::fclose(fout) != 0) {
                std::cerr << "Error: failed writing output file " << out_path << "\n";
                return 1;
            }
            return 0;
        }

        // Streaming fallback when input is non-regular (pipe/FIFO)
        const uint32_t batch_cap = static_cast<uint32_t>(std::max(1, threads));
        std::vector<std::unique_ptr<WorkerScratch>> scratch(batch_cap);
        uint64_t cum_reads = 0;
        uint32_t done_blocks = 0;

        while (done_blocks < nblocks) {
            uint32_t nb = std::min(batch_cap, nblocks - done_blocks);
            std::vector<std::vector<uint8_t>> comp_batch(nb);
            std::vector<uint64_t> off_batch(nb, 0);

            for (uint32_t i = 0; i < nb; ++i) {
                uint32_t bsz = 0;
                if (!fin.read(reinterpret_cast<char*>(&bsz), sizeof(bsz))) {
                    std::cerr << "Error: truncated block header " << (done_blocks + i) << "\n";
                    std::fclose(fout);
                    return 1;
                }
                comp_batch[i].resize(bsz);
                if (bsz > 0 && !fin.read(reinterpret_cast<char*>(comp_batch[i].data()), bsz)) {
                    std::cerr << "Error: truncated block " << (done_blocks + i) << "\n";
                    std::fclose(fout);
                    return 1;
                }
                off_batch[i] = cum_reads;
                const uint8_t* ptr = comp_batch[i].data();
                if (bsz >= 6 && (ptr[0] == 0 || ptr[0] == 2 || ptr[0] == 3)) {
                    size_t nr_off = 2 + ((ptr[1] & 128u) ? 8 : 0) + (ptr[0] == 3 ? 4 : 0);
                    if (bsz >= nr_off + 4) {
                        uint32_t nr = 0;
                        std::memcpy(&nr, ptr + nr_off, 4);
                        cum_reads += nr;
                    }
                }
            }

            for (uint32_t i = 0; i < nb; ++i) {
                if (!scratch[i]) scratch[i] = std::make_unique<WorkerScratch>();
            }

            std::vector<RawBuffer> dec_batch(nb);
            std::atomic<bool> ok{true};
            if (nb == 1 || threads == 1) {
                for (uint32_t i = 0; i < nb; ++i) {
                    if (!decompress_block(comp_batch[i].data(), comp_batch[i].size(), threads,
                                          ref_ptr, ref_hash, off_batch[i], dec_batch[i], *scratch[0])) {
                        ok = false;
                    }
                }
            } else {
                int sub_threads = std::max(1, threads / static_cast<int>(nb));
                std::vector<std::future<void>> futs;
                futs.reserve(nb);
                for (uint32_t i = 0; i < nb; ++i) {
                    futs.push_back(std::async(std::launch::async, [&, i]() {
                        if (!decompress_block(comp_batch[i].data(), comp_batch[i].size(), sub_threads,
                                              ref_ptr, ref_hash, off_batch[i], dec_batch[i], *scratch[i])) {
                            ok = false;
                        }
                    }));
                }
                for (auto& f : futs) f.get();
            }

            if (!ok) {
                std::cerr << "Error: decompression failed\n";
                std::fclose(fout);
                return 1;
            }
            for (uint32_t i = 0; i < nb; ++i) {
                if (!write_all_fp(fout, dec_batch[i].data(), dec_batch[i].size())) {
                    std::cerr << "Error: failed writing output file " << out_path << "\n";
                    std::fclose(fout);
                    return 1;
                }
            }
            done_blocks += nb;
        }

        if (std::fclose(fout) != 0) {
            std::cerr << "Error: failed writing output file " << out_path << "\n";
            return 1;
        }
        return 0;
    } else {
        print_usage(argv[0]);
        return 1;
    }
}

