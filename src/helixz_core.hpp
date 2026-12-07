#pragma once

#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include "header_codec.hpp"
#include "dna_codec.hpp"
#include "qual_codec.hpp"
#include "paq_qual_codec.hpp"
#include "ref_dna_codec.hpp"
#include "bio_lossy.hpp"
#include "stream_io.hpp"
#include "fast_codec.hpp"
#include "vcf_codec.hpp"
#include "bam_codec.hpp"

#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <unordered_map>
#include <future>
#include <atomic>
#include <chrono>
#include <iostream>
#include <algorithm>

namespace helixz {

template <typename T>
static inline void write_pod(std::vector<uint8_t>& dst, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    dst.insert(dst.end(), p, p + sizeof(T));
}

template <typename T>
static inline bool read_pod(const uint8_t*& ptr, const uint8_t* end, T& v) {
    if (static_cast<size_t>(end - ptr) < sizeof(T)) return false;
    std::memcpy(&v, ptr, sizeof(T));
    ptr += sizeof(T);
    return true;
}

struct BlockStats {
    uint64_t raw_bytes = 0;
    uint64_t num_reads = 0;
    uint64_t total_bases = 0;
    uint32_t crc32_raw = 0;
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

static inline std::vector<uint8_t> compress_block(
    const uint8_t* data, size_t size, int threads, int level,
    const std::string* ref_graph, uint64_t ref_hash,
    const RefPanGraphCodec::BaseRefIndex* base_idx,
    QualLossyMode qmode, bool canonical_hdr, bool reorder_by_coord,
    BlockStats& stats, WorkerScratch& ws)
{
    stats = {};
    stats.raw_bytes = size;
    const bool exact_lossless = (qmode == QualLossyMode::LOSSLESS && !canonical_hdr && !reorder_by_coord);
    if (exact_lossless && size > 0) {
        stats.crc32_raw = crc32_buf(data, size);
    }

    bool fast_mode = (level <= 1);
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
        if (size > 0) stats.crc32_raw = crc32_buf(data, size);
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

    // Optional biologically-lossless preprocessing or reference-free minimizer read clustering (-R)
    std::vector<uint8_t> work_buf;
    if (qmode != QualLossyMode::LOSSLESS || reorder_by_coord) {
        BioTransformResult bt;
        bool has_transformed_quals = false;
        if (use_ref) {
            bt = transform_ref_pileup_bio(active_data, blk, *ref_graph, qmode, reorder_by_coord, base_idx);
            has_transformed_quals = true;
        } else {
            if (qmode != QualLossyMode::LOSSLESS) {
                bt = transform_qual_ref_free(active_data, blk, qmode);
                has_transformed_quals = true;
            }
            if (reorder_by_coord) {
                bt.read_order = cluster_reads_minimizer(active_data, blk);
            }
        }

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
            if (r.qual.len) {
                if (has_transformed_quals) {
                    uint64_t qoff = bt.qual_offsets[orig_i];
                    work_buf.insert(work_buf.end(), bt.transformed_quals.data() + qoff, bt.transformed_quals.data() + qoff + r.qual.len);
                } else {
                    work_buf.insert(work_buf.end(), active_data + r.qual.off, active_data + r.qual.off + r.qual.len);
                }
            }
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

    // =========================================================================
    // Ultra-Fast Mode (-0): blk_type == 4 (static 4-way 10-bit rANS + 2-bit DNA)
    // =========================================================================
    if (level == 0 && !use_ref && !canonical_hdr && wrap_width == 0) {
        bool all_const_len = true;
        for (const auto& rec : blk.records) {
            if (rec.seq.len != mode_len) { all_const_len = false; break; }
        }

        std::vector<uint8_t> len_out;
        if (!all_const_len && num_reads > 0) {
            std::vector<uint8_t> lraw;
            lraw.reserve(static_cast<size_t>(num_reads) * 2 + 16);
            int64_t prev_l = static_cast<int64_t>(mode_len);
            for (const auto& rec : blk.records) {
                int64_t d = static_cast<int64_t>(rec.seq.len) - prev_l;
                uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                fast_rans::put_varint(lraw, zz);
                prev_l = static_cast<int64_t>(rec.seq.len);
            }
            std::vector<uint8_t> lcmp;
            fast_rans::encode_o0(lraw.data(), lraw.size(), lcmp);
            uint32_t lraw_sz = static_cast<uint32_t>(lraw.size());
            len_out.reserve(4 + lcmp.size());
            write_pod(len_out, lraw_sz);
            len_out.insert(len_out.end(), lcmp.begin(), lcmp.end());
        }

        std::vector<uint8_t> hdr_out, dna_out, qual_out, qual_alpha;
        double hdr_ms_l = 0, dna_ms_l = 0, qual_ms_l = 0;

        auto do_hdr = [&]() {
            auto t0 = std::chrono::steady_clock::now();
            fast_rans::encode_headers_fast(active_data, blk.records, hdr_out);
            hdr_ms_l = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        auto do_dna = [&]() {
            auto t0 = std::chrono::steady_clock::now();
            fast_rans::encode_dna_2bit(active_data, blk.records, blk.total_bases, dna_out);
            dna_ms_l = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        auto do_qual = [&]() {
            auto t0 = std::chrono::steady_clock::now();
            fast_rans::encode_qual_o1(active_data, blk.records, blk.total_bases, qual_alpha, qual_out);
            qual_ms_l = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        if (threads >= 3) {
            auto hf = std::async(std::launch::async, do_hdr);
            auto qf = std::async(std::launch::async, do_qual);
            do_dna();
            hf.get(); qf.get();
        } else if (threads >= 2) {
            auto qf = std::async(std::launch::async, do_qual);
            do_hdr();
            do_dna();
            qf.get();
        } else {
            do_hdr();
            do_dna();
            do_qual();
        }
        stats.hdr_ms = hdr_ms_l;
        stats.dna_ms = dna_ms_l;
        stats.qual_ms = qual_ms_l;

        out.reserve(48 + qual_alpha.size() + len_out.size() + hdr_out.size() + dna_out.size() + qual_out.size());
        out.push_back(4); // blk_type == 4: FAST0 static 4-way rANS + 2-bit DNA
        uint8_t flags = (blk.use_crlf ? 1u : 0u)
                      | (blk.has_trailing_eol ? 2u : 0u)
                      | (all_const_len ? 4u : 0u);
        out.push_back(flags);
        write_pod(out, num_reads);
        write_pod(out, blk.total_bases);
        write_pod(out, mode_len);
        uint16_t qa_sz = static_cast<uint16_t>(qual_alpha.size());
        write_pod(out, qa_sz);
        out.insert(out.end(), qual_alpha.begin(), qual_alpha.end());

        uint32_t len_sz = static_cast<uint32_t>(len_out.size());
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

        out.insert(out.end(), len_out.begin(), len_out.end());
        out.insert(out.end(), hdr_out.begin(), hdr_out.end());
        out.insert(out.end(), dna_out.begin(), dna_out.end());
        out.insert(out.end(), qual_out.begin(), qual_out.end());
        return out;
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

static inline bool decompress_block(
    const uint8_t* data, size_t size, int threads,
    const std::string* ref_graph, uint64_t ref_hash,
    uint64_t block_read_offset, RawBuffer& out,
    WorkerScratch& ws,
    uint32_t slice_lo = 0, uint32_t slice_hi = UINT32_MAX)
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

    if (blk_type == 5) {
        return VcfCodec::decompress_block(data, size, out, slice_lo, slice_hi, false);
    }

    // Shared FASTQ reassembly helper supporting full-block and [slice_lo, slice_hi) read slicing!
    auto reassemble_fastq = [&](
        uint32_t num_reads, uint64_t total_bases,
        bool use_crlf, bool has_trailing_eol, bool canonical_hdr, uint32_t wrap_width,
        const std::vector<uint32_t>& lengths,
        const uint8_t* sbase, const uint8_t* qbase,
        const std::vector<uint8_t>& hdr_buf, const std::vector<uint64_t>& hdr_off,
        const std::vector<uint8_t>& plus_buf, const std::vector<uint64_t>& plus_off)
    {
        uint32_t r_lo = std::min(slice_lo, num_reads);
        uint32_t r_hi = std::min(slice_hi, num_reads);
        if (r_lo >= r_hi) {
            out.alloc_uninit(0);
            return;
        }
        uint32_t emit_reads = r_hi - r_lo;
        bool emit_trailing_eol = (r_hi < num_reads) ? true : has_trailing_eol;
        size_t eol_len = use_crlf ? 2 : 1;
        size_t num_eols = static_cast<size_t>(emit_reads) * 4 - (emit_trailing_eol ? 0 : 1);

        uint64_t start_base = 0;
        uint64_t emit_bases = total_bases;
        if (r_lo > 0 || r_hi < num_reads) {
            emit_bases = 0;
            for (uint32_t i = 0; i < r_lo; ++i) start_base += lengths[i];
            for (uint32_t i = r_lo; i < r_hi; ++i) emit_bases += lengths[i];
        }

        if (canonical_hdr) {
            size_t max_sz = 2 * static_cast<size_t>(emit_bases) + static_cast<size_t>(emit_reads) * (24 + 4 * eol_len);
            out.alloc_uninit(max_sz);
            uint8_t* dst = out.data();
            auto write_eol = [&]() {
                if (use_crlf) *dst++ = '\r';
                *dst++ = '\n';
            };
            uint8_t rev[24];
            uint64_t g_base = start_base;
            for (uint32_t i = r_lo; i < r_hi; ++i) {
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
                if (i + 1 < r_hi || emit_trailing_eol) write_eol();
                g_base += rlen;
            }
            out.shrink_len(static_cast<size_t>(dst - out.data()));
            return;
        }

        size_t hdr_bytes_emit = static_cast<size_t>(hdr_off[r_hi] - hdr_off[r_lo]);
        size_t plus_bytes_emit = static_cast<size_t>(plus_off[r_hi] - plus_off[r_lo]);
        size_t extra_eols = 0;
        if (wrap_width > 0) {
            for (uint32_t i = r_lo; i < r_hi; ++i) {
                uint32_t rlen = lengths[i];
                if (rlen > wrap_width) extra_eols += static_cast<size_t>((rlen - 1) / wrap_width) * 2;
            }
        }
        size_t exact_size = hdr_bytes_emit + plus_bytes_emit + 2 * static_cast<size_t>(emit_bases)
                          + static_cast<size_t>(emit_reads) * 2 + (num_eols + extra_eols) * eol_len;
        out.alloc_uninit(exact_size);
        uint8_t* dst = out.data();
        auto write_eol = [&]() {
            if (use_crlf) *dst++ = '\r';
            *dst++ = '\n';
        };
        const uint8_t* hbase = hdr_buf.data();
        const uint8_t* pbase = plus_buf.data();
        uint64_t g_base = start_base;

        if (wrap_width == 0) {
            for (uint32_t i = r_lo; i < r_hi; ++i) {
                *dst++ = '@';
                uint64_t h0 = hdr_off[i], hlen = hdr_off[i + 1] - h0;
                if (hlen) { std::memcpy(dst, hbase + h0, hlen); dst += hlen; }
                write_eol();

                uint32_t rlen = lengths[i];
                if (rlen) { std::memcpy(dst, sbase + g_base, rlen); dst += rlen; }
                write_eol();

                *dst++ = '+';
                uint64_t p0 = plus_off[i], plen = plus_off[i + 1] - p0;
                if (plen) { std::memcpy(dst, pbase + p0, plen); dst += plen; }
                write_eol();

                if (rlen) { std::memcpy(dst, qbase + g_base, rlen); dst += rlen; }
                if (i + 1 < r_hi || emit_trailing_eol) write_eol();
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
            for (uint32_t i = r_lo; i < r_hi; ++i) {
                *dst++ = '@';
                uint64_t h0 = hdr_off[i], hlen = hdr_off[i + 1] - h0;
                if (hlen) { std::memcpy(dst, hbase + h0, hlen); dst += hlen; }
                write_eol();

                uint32_t rlen = lengths[i];
                write_wrapped(sbase + g_base, rlen, true);

                *dst++ = '+';
                uint64_t p0 = plus_off[i], plen = plus_off[i + 1] - p0;
                if (plen) { std::memcpy(dst, pbase + p0, plen); dst += plen; }
                write_eol();

                write_wrapped(qbase + g_base, rlen, (i + 1 < r_hi || emit_trailing_eol));
                g_base += rlen;
            }
        }
    };

    // =========================================================================
    // Ultra-Fast Mode (-0) Decompression: blk_type == 4
    // =========================================================================
    if (blk_type == 4) {
        uint8_t flags = 0;
        uint32_t num_reads = 0, mode_len = 0;
        uint64_t total_bases = 0;
        uint16_t qa_sz = 0;
        if (!read_pod(ptr, end, flags) ||
            !read_pod(ptr, end, num_reads) ||
            !read_pod(ptr, end, total_bases) ||
            !read_pod(ptr, end, mode_len) ||
            !read_pod(ptr, end, qa_sz)) {
            return false;
        }
        bool use_crlf = (flags & 1u) != 0;
        bool has_trailing_eol = (flags & 2u) != 0;
        bool all_const_len = (flags & 4u) != 0;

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
        if (static_cast<size_t>(end - ptr) < uint64_t(len_sz) + hdr_sz + dna_sz + qual_sz) return false;
        const uint8_t* len_ptr = ptr; ptr += len_sz;
        const uint8_t* hdr_ptr = ptr; ptr += hdr_sz;
        const uint8_t* dna_ptr = ptr; ptr += dna_sz;
        const uint8_t* qual_ptr = ptr; ptr += qual_sz;

        std::vector<uint32_t> lengths;
        if (all_const_len) {
            lengths.assign(num_reads, mode_len);
        } else if (num_reads > 0) {
            if (len_sz < 4) return false;
            uint32_t lraw_sz = 0;
            std::memcpy(&lraw_sz, len_ptr, 4);
            std::vector<uint8_t> lraw(lraw_sz);
            if (!fast_rans::decode_o0(len_ptr + 4, len_sz - 4, lraw.data(), lraw_sz)) return false;
            lengths.resize(num_reads);
            const uint8_t* lp = lraw.data();
            const uint8_t* lend = lp + lraw.size();
            int64_t prev_l = static_cast<int64_t>(mode_len);
            for (uint32_t i = 0; i < num_reads; ++i) {
                uint64_t zz = 0;
                if (!fast_rans::get_varint(lp, lend, zz)) return false;
                int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                prev_l += d;
                if (prev_l < 0) return false;
                lengths[i] = static_cast<uint32_t>(prev_l);
            }
        }
        uint64_t sum_b = 0;
        for (uint32_t l : lengths) sum_b += l;
        if (sum_b != total_bases) return false;

        std::vector<uint8_t>& seqs = ws.seqs;
        std::vector<uint8_t>& quals = ws.quals;
        seqs.resize(total_bases);
        quals.resize(total_bases);
        std::vector<uint8_t> hdr_buf, plus_buf;
        std::vector<uint64_t> hdr_off, plus_off;

        std::atomic<bool> ok_h{true}, ok_d{true}, ok_q{true};
        auto dec_h = [&]() {
            if (!fast_rans::decode_headers_fast(hdr_ptr, hdr_sz, num_reads, hdr_buf, hdr_off, plus_buf, plus_off)) ok_h = false;
        };
        auto dec_d = [&]() {
            if (!fast_rans::decode_dna_2bit(dna_ptr, dna_sz, total_bases, seqs.data())) ok_d = false;
        };
        auto dec_q = [&]() {
            if (!fast_rans::decode_qual_o1(qual_ptr, qual_sz, qual_alpha, total_bases, quals.data())) ok_q = false;
        };

        if (threads >= 3) {
            auto hf = std::async(std::launch::async, dec_h);
            auto qf = std::async(std::launch::async, dec_q);
            dec_d();
            hf.get(); qf.get();
        } else if (threads >= 2) {
            auto qf = std::async(std::launch::async, dec_q);
            dec_h();
            dec_d();
            qf.get();
        } else {
            dec_h();
            dec_d();
            dec_q();
        }
        if (!ok_h || !ok_d || !ok_q) return false;

        reassemble_fastq(num_reads, total_bases, use_crlf, has_trailing_eol, false, 0,
                         lengths, seqs.data(), quals.data(), hdr_buf, hdr_off, plus_buf, plus_off);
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
            std::cerr << "Error: archive was compressed with -r reference/pangenome; pass the same -r <ref.fa|.hxi> to decompress\n";
            return false;
        }
        if (expected_hash != ref_hash) {
            std::cerr << "Error: reference/pangenome checksum mismatch! Pass the exact same -r FASTA/HXI file(s) used for compression\n";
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
    seqs.resize(total_bases);
    std::vector<uint8_t> mismatch_flags;
    std::vector<uint8_t>& quals = ws.quals;
    quals.resize(total_bases);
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

    reassemble_fastq(num_reads, total_bases, use_crlf, has_trailing_eol, canonical_hdr, wrap_width,
                     lengths, seqs.data(), quals.data(), dh.hdr_buf, dh.hdr_off, dh.plus_buf, dh.plus_off);
    return true;
}

// Fast single-pass de-interleaver for --pe decompression: even records -> out1, odd records -> out2
static inline bool deinterleave_fastq_buffer(
    const uint8_t* data, size_t size,
    std::vector<uint8_t>& out1, std::vector<uint8_t>& out2)
{
    out1.clear();
    out2.clear();
    if (size == 0) return true;
    out1.reserve(size / 2 + 4096);
    out2.reserve(size / 2 + 4096);
    size_t pos = 0;
    size_t rec_idx = 0;
    while (pos < size) {
        size_t rec_start = pos;
        for (int line = 0; line < 4; ++line) {
            if (pos >= size) {
                if (line == 3) break; // Allow last record without trailing LF
                return false;
            }
            const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(data + pos, '\n', size - pos));
            if (nl) {
                pos = static_cast<size_t>((nl + 1) - data);
            } else {
                pos = size;
            }
        }
        auto& dst = ((rec_idx & 1u) == 0) ? out1 : out2;
        dst.insert(dst.end(), data + rec_start, data + pos);
        ++rec_idx;
    }
    return (rec_idx & 1u) == 0;
}

static inline std::vector<uint8_t> compress_vcf_block(
    const uint8_t* data, size_t size, BlockStats& stats)
{
    stats = {};
    stats.raw_bytes = size;
    if (size > 0) stats.crc32_raw = crc32_buf(data, size);

    std::vector<uint8_t> out;
    uint64_t nvars = 0, nsamp = 0;
    if (VcfCodec::compress_block(data, size, out, nvars, nsamp)) {
        stats.num_reads = nvars;
        stats.total_bases = nsamp;
        return out;
    }

    // Lossless raw fallback (order-1 range coded)
    out.clear();
    out.push_back(1);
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

} // namespace helixz
