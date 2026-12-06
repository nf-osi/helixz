#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <string_view>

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

// Parse a contiguous buffer of complete FASTQ records (from [data, data + size))
inline FastqBlock parse_fastq_buffer(const uint8_t* data, size_t size, bool allow_crlf = true) {
    FastqBlock blk;
    blk.raw_bytes = size;
    if (size == 0) return blk;

    // Detect dominant line ending from first line
    if (allow_crlf) {
        const uint8_t* nl0 = static_cast<const uint8_t*>(std::memchr(data, '\n', size));
        if (nl0 && nl0 > data && nl0[-1] == '\r') {
            blk.use_crlf = true;
        }
    }

    // Reserve heuristic (~250 bytes per Illumina read)
    blk.records.reserve(std::max<size_t>(64, size / 250));

    size_t pos = 0;
    const uint8_t* end = data + size;

    auto read_line = [&](uint64_t& out_off, uint32_t& out_len, bool& saw_eol) -> bool {
        if (pos >= size) return false;
        const uint8_t* start = data + pos;
        const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(start, '\n', size - pos));
        size_t line_len;
        if (nl) {
            saw_eol = true;
            line_len = static_cast<size_t>(nl - start);
            pos = static_cast<size_t>((nl + 1) - data);
            if (blk.use_crlf) {
                if (line_len > 0 && start[line_len - 1] == '\r') {
                    --line_len;
                } else {
                    // Mixed line endings: fall back to LF mode by reparsing or invalidating
                    return false;
                }
            }
        } else {
            saw_eol = false;
            line_len = size - pos;
            pos = size;
        }
        out_off = static_cast<uint64_t>(start - data);
        out_len = static_cast<uint32_t>(line_len);
        return true;
    };

    while (pos < size) {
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
        if (!read_line(p_off, p_len, e3) || !e3 || p_len == 0 || data[p_off] != '+') {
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
        if (!e4 && pos < size) {
            blk.valid_fastq = false;
            return blk;
        }
        if (pos == size) {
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

// Find a clean FASTQ record boundary near target_pos (returns offset of start of next '@' record)
inline size_t find_fastq_split_boundary(const uint8_t* data, size_t size, size_t start_pos, size_t target_block_bytes) {
    if (start_pos + target_block_bytes >= size) return size;
    // Scan cleanly from start_pos counting 4-line records until >= target_block_bytes
    size_t pos = start_pos;
    size_t limit = start_pos + target_block_bytes;
    while (pos < limit) {
        for (int l = 0; l < 4; ++l) {
            const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(data + pos, '\n', size - pos));
            if (!nl) return size;
            pos = static_cast<size_t>((nl + 1) - data);
        }
    }
    return pos;
}

} // namespace helixz
