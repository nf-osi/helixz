#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <string_view>
#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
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

} // namespace helixz
