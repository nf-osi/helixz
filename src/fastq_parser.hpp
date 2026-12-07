#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <string_view>
#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace helixz {

struct Slice {
    uint64_t off = 0;
    uint32_t len = 0;
};

struct FastqRecordView {
    Slice header; // excluding leading '@' and excluding line ending
    Slice seq;    // excluding line ending
    Slice plus;   // excluding leading '+' and excluding line ending
    Slice qual;   // excluding line ending
};

struct FastqBlock {
    std::vector<FastqRecordView> records;
    bool use_crlf = false;
    bool has_trailing_eol = true;
    uint64_t total_bases = 0;
    uint64_t total_header_bytes = 0;
    uint64_t total_plus_bytes = 0;
    uint64_t raw_bytes = 0;
    bool valid_fastq = true;
};

static inline const uint8_t* find_nl_simd(const uint8_t* p, const uint8_t* end) {
#ifdef __AVX2__
    const __m256i vnl = _mm256_set1_epi8('\n');
    while (p + 32 <= end) {
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), vnl)));
        if (m != 0) return p + __builtin_ctz(m);
        p += 32;
    }
#elif defined(__aarch64__)
    const uint8x16_t vnl = vdupq_n_u8('\n');
    while (p + 16 <= end) {
        uint8x16_t eq = vceqq_u8(vld1q_u8(p), vnl);
        if (vmaxvq_u8(eq) != 0) {
            uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
            return p + (__builtin_ctzll(m) >> 2);
        }
        p += 16;
    }
#endif
    return static_cast<const uint8_t*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
}

// Parse a contiguous buffer of complete FASTQ records (from [data, data + size))
inline FastqBlock parse_fastq_buffer(const uint8_t* data, size_t size, bool allow_crlf = true) {
    FastqBlock blk;
    blk.raw_bytes = size;
    if (size == 0) return blk;

    const uint8_t* end = data + size;

    // Detect dominant line ending from first line
    if (allow_crlf) {
        const uint8_t* nl0 = find_nl_simd(data, end);
        if (nl0 && nl0 > data && nl0[-1] == '\r') {
            blk.use_crlf = true;
        }
    }

    // Reserve heuristic (~250 bytes per Illumina read)
    blk.records.reserve(std::max<size_t>(64, size / 250));

    const uint8_t* cur = data;

    auto read_line = [&](uint64_t& out_off, uint32_t& out_len, bool& saw_eol) -> bool {
        if (cur >= end) return false;
        const uint8_t* start = cur;
        const uint8_t* nl = find_nl_simd(start, end);
        size_t line_len;
        if (nl) {
            saw_eol = true;
            line_len = static_cast<size_t>(nl - start);
            cur = nl + 1;
            if (blk.use_crlf) {
                if (line_len > 0 && start[line_len - 1] == '\r') {
                    --line_len;
                } else {
                    return false;
                }
            }
        } else {
            saw_eol = false;
            line_len = static_cast<size_t>(end - start);
            cur = end;
        }
        out_off = static_cast<uint64_t>(start - data);
        out_len = static_cast<uint32_t>(line_len);
        return true;
    };

    while (cur < end) {
        FastqRecordView rec{};
        bool e1 = false, e2 = false, e3 = false, e4 = false;

        uint64_t h_off = 0, s_off = 0, p_off = 0, q_off = 0;
        uint32_t h_len = 0, s_len = 0, p_len = 0, q_len = 0;

        if (!read_line(h_off, h_len, e1) || !e1 || h_len == 0 || data[h_off] != '@') {
            if (blk.use_crlf) return parse_fastq_buffer(data, size, false);
            blk.valid_fastq = false;
            return blk;
        }
        if (!read_line(s_off, s_len, e2) || !e2) {
            if (blk.use_crlf) return parse_fastq_buffer(data, size, false);
            blk.valid_fastq = false;
            return blk;
        }
        // Fast path for standard "+\n" (or "+\r\n") separator line (avoids AVX2 call on 99% of reads!)
        if (!blk.use_crlf && cur + 2 <= end && cur[0] == '+' && cur[1] == '\n') {
            p_off = static_cast<uint64_t>(cur - data);
            p_len = 1;
            e3 = true;
            cur += 2;
        } else if (blk.use_crlf && cur + 3 <= end && cur[0] == '+' && cur[1] == '\r' && cur[2] == '\n') {
            p_off = static_cast<uint64_t>(cur - data);
            p_len = 1;
            e3 = true;
            cur += 3;
        } else if (!read_line(p_off, p_len, e3) || !e3 || p_len == 0 || data[p_off] != '+') {
            if (blk.use_crlf) return parse_fastq_buffer(data, size, false);
            blk.valid_fastq = false;
            return blk;
        }
        if (!read_line(q_off, q_len, e4)) {
            if (blk.use_crlf) return parse_fastq_buffer(data, size, false);
            blk.valid_fastq = false;
            return blk;
        }
        if (s_len != q_len) {
            blk.valid_fastq = false;
            return blk;
        }
        if (!e4 && cur < end) {
            blk.valid_fastq = false;
            return blk;
        }
        if (cur == end) {
            blk.has_trailing_eol = e4;
        }

        rec.header = {h_off + 1, h_len - 1};
        rec.seq    = {s_off, s_len};
        rec.plus   = {p_off + 1, p_len - 1};
        rec.qual   = {q_off, q_len};

        blk.total_bases += s_len;
        blk.total_header_bytes += rec.header.len;
        blk.total_plus_bytes += rec.plus.len;
        blk.records.push_back(rec);
    }

    return blk;
}

// Find exact 4-line FASTQ record boundary at or after start_pos + target_block_bytes (bit-identical to streaming split!)
inline size_t find_fastq_split_boundary(const uint8_t* data, size_t size, size_t start_pos, size_t target_block_bytes) {
    if (start_pos + target_block_bytes >= size) return size;
    const size_t limit = start_pos + target_block_bytes;
    const uint8_t* p = data + start_pos;
    const uint8_t* lim_ptr = data + limit;
    size_t nl_count = 0;

#ifdef __AVX2__
    const __m256i vnl = _mm256_set1_epi8('\n');
    while (p + 32 <= lim_ptr) {
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), vnl)));
        nl_count += static_cast<size_t>(__builtin_popcount(m));
        p += 32;
    }
#elif defined(__aarch64__)
    const uint8x16_t vnl = vdupq_n_u8('\n');
    const uint8x16_t v1 = vdupq_n_u8(1);
    while (p + 16 <= lim_ptr) {
        uint8x16_t eq = vceqq_u8(vld1q_u8(p), vnl);
        nl_count += static_cast<size_t>(vaddvq_u8(vandq_u8(eq, v1)));
        p += 16;
    }
#endif
    while (p < lim_ptr) {
        nl_count += (*p == '\n') ? 1u : 0u;
        ++p;
    }

    if ((nl_count & 3u) == 0 && limit > start_pos && data[limit - 1] == '\n') {
        return limit;
    }

    size_t rem = 4u - (nl_count & 3u);
    const size_t guard_end = std::min(size, start_pos + target_block_bytes * 2);
    const uint8_t* end_ptr = data + guard_end;
    const uint8_t* cur = lim_ptr;
    for (size_t k = 0; k < rem; ++k) {
        const uint8_t* nl = find_nl_simd(cur, end_ptr);
        if (!nl) {
            return (guard_end < size) ? limit : size;
        }
        cur = nl + 1;
    }
    return static_cast<size_t>(cur - data);
}

// Parse constant-width multi-line wrapped FASTQ (e.g. 60/80-col wrapped seq & qual, valid per Cock et al. 2010).
// Returns true iff every non-final wrapped seq/qual line has exact width wrap_width_out > 0 (100% byte-exact roundtrip).
inline bool parse_wrapped_fastq_buffer(
    const uint8_t* data, size_t size,
    std::vector<uint8_t>& flat_out,
    FastqBlock& blk_out,
    uint32_t& wrap_width_out,
    bool allow_crlf = true)
{
    flat_out.clear();
    blk_out = FastqBlock{};
    blk_out.valid_fastq = false;
    blk_out.raw_bytes = size;
    wrap_width_out = 0;
    if (size == 0) return false;

    const uint8_t* end = data + size;
    if (allow_crlf) {
        const uint8_t* nl0 = find_nl_simd(data, end);
        if (nl0 && nl0 > data && nl0[-1] == '\r') blk_out.use_crlf = true;
    }

    flat_out.reserve(size);
    blk_out.records.reserve(std::max<size_t>(64, size / 250));
    const uint8_t* cur = data;

    auto read_line = [&](const uint8_t*& lptr, uint32_t& llen, bool& saw_eol) -> bool {
        if (cur >= end) return false;
        lptr = cur;
        const uint8_t* nl = find_nl_simd(cur, end);
        if (nl) {
            saw_eol = true;
            size_t n = static_cast<size_t>(nl - cur);
            cur = nl + 1;
            if (blk_out.use_crlf) {
                if (n > 0 && lptr[n - 1] == '\r') --n;
                else return false;
            }
            llen = static_cast<uint32_t>(n);
        } else {
            saw_eol = false;
            llen = static_cast<uint32_t>(end - cur);
            cur = end;
        }
        return true;
    };

    uint32_t wrap_w = 0;
    uint32_t max_single_len = 0;
    while (cur < end) {
        const uint8_t* lp = nullptr;
        uint32_t ll = 0;
        bool eol = false;

        // 1. Header line
        if (!read_line(lp, ll, eol) || !eol || ll == 0 || lp[0] != '@') {
            if (blk_out.use_crlf) return parse_wrapped_fastq_buffer(data, size, flat_out, blk_out, wrap_width_out, false);
            return false;
        }
        FastqRecordView rec{};
        rec.header.off = flat_out.size();
        rec.header.len = ll - 1;
        flat_out.insert(flat_out.end(), lp + 1, lp + ll);

        // 2. One or more sequence lines until '+' line
        rec.seq.off = flat_out.size();
        uint32_t seq_lines = 0;
        uint32_t prev_sl = 0;
        uint32_t s_total = 0;
        const uint8_t* plus_p = nullptr;
        uint32_t plus_l = 0;
        bool plus_eol = false;
        while (true) {
            if (!read_line(lp, ll, eol) || !eol) {
                if (blk_out.use_crlf) return parse_wrapped_fastq_buffer(data, size, flat_out, blk_out, wrap_width_out, false);
                return false;
            }
            if (seq_lines > 0 && ll > 0 && lp[0] == '+') {
                plus_p = lp; plus_l = ll; plus_eol = eol;
                break;
            }
            if (seq_lines > 0) {
                if (prev_sl == 0) return false;
                if (wrap_w == 0) wrap_w = prev_sl;
                else if (prev_sl != wrap_w) return false;
                if (ll == 0) return false;
            }
            flat_out.insert(flat_out.end(), lp, lp + ll);
            s_total += ll;
            prev_sl = ll;
            ++seq_lines;
        }
        if (seq_lines == 1) max_single_len = std::max(max_single_len, s_total);
        if (wrap_w > 0 && prev_sl > wrap_w) return false;
        rec.seq.len = s_total;

        // 3. Plus line
        if (!plus_eol || plus_l == 0 || plus_p[0] != '+') return false;
        rec.plus.off = flat_out.size();
        rec.plus.len = plus_l - 1;
        flat_out.insert(flat_out.end(), plus_p + 1, plus_p + plus_l);

        // 4. One or more quality lines matching s_total
        rec.qual.off = flat_out.size();
        uint32_t q_total = 0;
        uint32_t q_lines = 0;
        uint32_t prev_ql = 0;
        bool last_eol = false;
        while (true) {
            if (!read_line(lp, ll, eol)) {
                if (blk_out.use_crlf) return parse_wrapped_fastq_buffer(data, size, flat_out, blk_out, wrap_width_out, false);
                return false;
            }
            if (q_lines > 0) {
                if (prev_ql == 0) return false;
                if (wrap_w == 0) wrap_w = prev_ql;
                else if (prev_ql != wrap_w) return false;
                if (ll == 0) return false;
            }
            flat_out.insert(flat_out.end(), lp, lp + ll);
            q_total += ll;
            prev_ql = ll;
            last_eol = eol;
            ++q_lines;
            if (q_total >= s_total) break;
            if (!eol) return false;
        }
        if (q_total != s_total) return false;
        if (q_lines == 1) max_single_len = std::max(max_single_len, q_total);
        if (wrap_w > 0 && prev_ql > wrap_w) return false;
        if (!last_eol && cur < end) return false;
        if (cur == end) blk_out.has_trailing_eol = last_eol;
        rec.qual.len = q_total;

        blk_out.total_bases += s_total;
        blk_out.total_header_bytes += rec.header.len;
        blk_out.total_plus_bytes += rec.plus.len;
        blk_out.records.push_back(rec);
    }

    if (wrap_w == 0 || blk_out.records.empty() || max_single_len > wrap_w) return false;
    blk_out.valid_fastq = true;
    wrap_width_out = wrap_w;
    return true;
}

} // namespace helixz
