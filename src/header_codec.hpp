#pragma once
#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <array>

namespace helixz {

struct HeaderToken {
    const uint8_t* ptr = nullptr;
    uint32_t len = 0;
    uint8_t delim = 0;     // delimiter immediately following this token (0 for last token)
    uint8_t is_uint = 0;   // 1 if pure canonical uint64 (no leading zero unless "0", len <= 18)
    uint64_t uval = 0;
};

static inline bool is_header_delim(uint8_t c) {
    switch (c) {
        case ' ': case ':': case '.': case '/': case '-':
        case '_': case '=': case ';': case ',': case '#': case '\t':
            return true;
        default:
            return false;
    }
}

static inline bool is_lower_hex_str(const uint8_t* p, uint32_t n) {
    if (n < 4) return false;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t c = p[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static inline int hex_to_nib(uint8_t c) {
    return (c <= '9') ? (c - '0') : (c - 'a' + 10);
}

static inline uint8_t nib_to_hex(int v) {
    return static_cast<uint8_t>((v < 10) ? ('0' + v) : ('a' + v - 10));
}

static constexpr int MAX_HDR_COLS = 96;

inline int tokenize_header(const uint8_t* data, uint32_t len, HeaderToken out[MAX_HDR_COLS]) {
    if (len == 0) return 0;
    int nt = 0;
    uint32_t i = 0;
    while (i <= len) {
        if (nt >= MAX_HDR_COLS) return -1; // fallback to raw
        uint32_t start = i;
        while (i < len && !is_header_delim(data[i])) ++i;
        uint32_t tlen = i - start;
        uint8_t delim = (i < len) ? data[i] : 0;

        HeaderToken& tk = out[nt++];
        tk.ptr = data + start;
        tk.len = tlen;
        tk.delim = delim;
        tk.is_uint = 0;
        tk.uval = 0;

        if (tlen >= 1 && tlen <= 18 && !(tlen > 1 && data[start] == '0')) {
            uint64_t val = 0;
            bool ok = true;
            for (uint32_t j = 0; j < tlen; ++j) {
                uint8_t c = data[start + j];
                if (c < '0' || c > '9') { ok = false; break; }
                val = val * 10 + (c - '0');
            }
            if (ok) {
                tk.is_uint = 1;
                tk.uval = val;
            }
        }

        if (i < len) {
            ++i; // consume delimiter
            // If delimiter is the very last character, loop once more for empty trailing token
        } else {
            break;
        }
    }
    return nt;
}

// Columnar state for header compression / decompression
struct HeaderColState {
    BitModel same_val;
    BitModel same_delta;
    BitModel eq_seq_len;
    BitModel is_hex;
    CleanIntCoder delta_coder;
    CleanIntCoder direct_coder;
    CleanIntCoder lcp_coder;
    CleanIntCoder rem_len_coder;

    uint64_t prev_uval = 0;
    int64_t prev_delta = 1;
    bool prev_matched_seq_len = false;
    int32_t ema_val_bits = 160;   // scaled by 16
    int32_t ema_delta_bits = 144; // scaled by 16 (slight default preference for delta)
    std::string prev_str;

    static inline int32_t bit_cost16(uint64_t v) {
        if (v == 0) return 16;
        return (64 - __builtin_clzll(v)) * 16;
    }

    inline bool prefer_direct() const {
        return ema_val_bits + 8 < ema_delta_bits;
    }

    inline void update_mode_ema(uint64_t uval, int64_t delta) {
        uint64_t dmag = (delta < 0) ? (static_cast<uint64_t>(-(delta + 1)) + 1ULL) : static_cast<uint64_t>(delta);
        int32_t vb = bit_cost16(uval);
        int32_t db = bit_cost16(dmag) + 16; // +1 bit for sign
        ema_val_bits += (vb - ema_val_bits) >> 4;
        ema_delta_bits += (db - ema_delta_bits) >> 4;
    }
};

struct HeaderCodecState {
    BitModel same_struct_bm;
    BitModel mate_r2_bm;
    CleanIntCoder raw_len_coder;
    std::vector<BitTreeModel<8>> byte_o1; // 256 contexts
    FastCDF hex_cdf;

    std::array<HeaderColState, MAX_HDR_COLS> cols;
    int prev_nt = -1;
    uint8_t prev_delims[MAX_HDR_COLS]{};
    uint8_t prev_is_uint[MAX_HDR_COLS]{};
    std::string prev_r1_hdr;
    int r1_mate_pos = -1;

    // Plus-line model
    Model4 plus_mode_model[4];
    int prev_plus_mode = 0;
    CleanIntCoder plus_len_coder;

    // Read-length model
    BitModel len_same_prev;
    BitModel len_same_mode;
    CleanIntCoder len_delta_coder;
    uint32_t prev_len = 0;
    uint32_t mode_len = 0;

    HeaderCodecState() : byte_o1(256) {
        hex_cdf.init(16, 16, 4096);
    }

    inline void encode_raw_bytes(RangeEncoder& rc, const uint8_t* p, uint32_t n) {
        uint8_t prev = 0;
        for (uint32_t i = 0; i < n; ++i) {
            byte_o1[prev].encode(rc, p[i], 5);
            prev = p[i];
        }
    }

    inline void decode_raw_bytes(RangeDecoder& rc, std::vector<uint8_t>& out, uint32_t n) {
        uint8_t prev = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t b = static_cast<uint8_t>(byte_o1[prev].decode(rc, 5));
            out.push_back(b);
            prev = b;
        }
    }

    void set_prev_from_tokens(const HeaderToken toks[MAX_HDR_COLS], int nt, uint32_t seq_len = 0) {
        prev_nt = nt;
        for (int c = 0; c < nt; ++c) {
            prev_delims[c] = toks[c].delim;
            prev_is_uint[c] = toks[c].is_uint;
            if (toks[c].is_uint) {
                cols[c].prev_uval = toks[c].uval;
                cols[c].prev_delta = 1;
                cols[c].prev_matched_seq_len = (seq_len > 0 && toks[c].uval == seq_len);
            } else {
                cols[c].prev_str.assign(reinterpret_cast<const char*>(toks[c].ptr), toks[c].len);
                cols[c].prev_matched_seq_len = false;
            }
        }
    }

    inline void update_r1_cache(const uint8_t* data, uint32_t len) {
        if (len >= 2 && data[len - 2] == '/' && data[len - 1] == '1') {
            r1_mate_pos = static_cast<int>(len - 1);
            prev_r1_hdr.assign(reinterpret_cast<const char*>(data), len);
            return;
        }
        // Illumina Casava 1.8+ / Element AVITI / NovaSeq X: "... 1:N:0:INDEX"
        const uint8_t* sp = static_cast<const uint8_t*>(std::memchr(data, ' ', len));
        if (sp != nullptr) {
            size_t pos = static_cast<size_t>(sp - data) + 1;
            if (pos + 1 < len && data[pos] == '1' && data[pos + 1] == ':') {
                r1_mate_pos = static_cast<int>(pos);
                prev_r1_hdr.assign(reinterpret_cast<const char*>(data), len);
                return;
            }
        }
        r1_mate_pos = -1;
    }

    void encode_header(RangeEncoder& rc, const uint8_t* data, uint32_t len,
                       uint32_t seq_len = 0, bool* out_is_mate_r2 = nullptr) {
        if (out_is_mate_r2) *out_is_mate_r2 = false;
        if (r1_mate_pos >= 0) {
            size_t mp = static_cast<size_t>(r1_mate_pos);
            bool is_r2 = (len == prev_r1_hdr.size() && mp < len &&
                          data[mp] == '2' &&
                          std::memcmp(data, prev_r1_hdr.data(), mp) == 0 &&
                          (mp + 1 == len || std::memcmp(data + mp + 1, prev_r1_hdr.data() + mp + 1, len - mp - 1) == 0));
            mate_r2_bm.encode(rc, is_r2 ? 1 : 0, 5);
            if (is_r2) {
                r1_mate_pos = -1;
                if (out_is_mate_r2) *out_is_mate_r2 = true;
                return; // Keep cols at R1 state for smooth R1->R1 deltas!
            }
        }

        HeaderToken toks[MAX_HDR_COLS];
        int nt = tokenize_header(data, len, toks);

        bool match_struct = (nt > 0 && nt == prev_nt);
        if (match_struct) {
            for (int c = 0; c < nt; ++c) {
                if (toks[c].delim != prev_delims[c] || toks[c].is_uint != prev_is_uint[c]) {
                    match_struct = false;
                    break;
                }
            }
        }

        same_struct_bm.encode(rc, match_struct ? 1 : 0, 5);
        if (!match_struct) {
            raw_len_coder.encode_uint(rc, len);
            encode_raw_bytes(rc, data, len);
            if (nt > 0) {
                set_prev_from_tokens(toks, nt, seq_len);
            } else {
                prev_nt = -1;
            }
            update_r1_cache(data, len);
            return;
        }

        for (int c = 0; c < nt; ++c) {
            auto& col = cols[c];
            if (toks[c].is_uint) {
                if (col.prev_matched_seq_len && seq_len > 0) {
                    bool is_sl = (toks[c].uval == seq_len);
                    col.eq_seq_len.encode(rc, is_sl ? 1 : 0, 5);
                    if (is_sl) {
                        col.prev_uval = toks[c].uval;
                        col.prev_matched_seq_len = true;
                        continue;
                    }
                }
                int64_t delta = static_cast<int64_t>(toks[c].uval) - static_cast<int64_t>(col.prev_uval);
                if (delta == 0) {
                    col.same_val.encode(rc, 1, 5);
                } else {
                    col.same_val.encode(rc, 0, 5);
                    if (col.prefer_direct()) {
                        col.direct_coder.encode_uint(rc, toks[c].uval);
                    } else if (delta == col.prev_delta) {
                        col.same_delta.encode(rc, 1, 5);
                    } else {
                        col.same_delta.encode(rc, 0, 5);
                        col.delta_coder.encode_int(rc, delta);
                        col.prev_delta = delta;
                    }
                    col.update_mode_ema(toks[c].uval, delta);
                    col.prev_uval = toks[c].uval;
                }
                col.prev_matched_seq_len = (seq_len > 0 && toks[c].uval == seq_len);
            } else {
                uint32_t cur_len = toks[c].len;
                const uint8_t* p = toks[c].ptr;
                if (cur_len == col.prev_str.size() &&
                    (cur_len == 0 || std::memcmp(p, col.prev_str.data(), cur_len) == 0)) {
                    col.same_val.encode(rc, 1, 5);
                } else {
                    col.same_val.encode(rc, 0, 5);
                    uint32_t max_lcp = std::min<uint32_t>(cur_len, static_cast<uint32_t>(col.prev_str.size()));
                    uint32_t lcp = 0;
                    while (lcp < max_lcp && p[lcp] == static_cast<uint8_t>(col.prev_str[lcp])) ++lcp;
                    uint32_t rem = cur_len - lcp;
                    col.lcp_coder.encode_uint(rc, lcp);
                    col.rem_len_coder.encode_uint(rc, rem);
                    if (rem > 0) {
                        bool hex = is_lower_hex_str(p + lcp, rem);
                        col.is_hex.encode(rc, hex ? 1 : 0, 5);
                        if (hex) {
                            for (uint32_t j = 0; j < rem; ++j) {
                                hex_cdf.encode(rc, hex_to_nib(p[lcp + j]));
                            }
                        } else {
                            uint8_t prev = (lcp > 0) ? p[lcp - 1] : 0;
                            for (uint32_t j = 0; j < rem; ++j) {
                                byte_o1[prev].encode(rc, p[lcp + j], 5);
                                prev = p[lcp + j];
                            }
                        }
                    }
                    col.prev_str.assign(reinterpret_cast<const char*>(p), cur_len);
                }
            }
        }
        update_r1_cache(data, len);
    }

    void decode_header(RangeDecoder& rc, std::vector<uint8_t>& out,
                       uint32_t seq_len = 0, bool* out_is_mate_r2 = nullptr) {
        if (out_is_mate_r2) *out_is_mate_r2 = false;
        if (r1_mate_pos >= 0) {
            if (mate_r2_bm.decode(rc, 5)) {
                size_t base_off = out.size();
                out.insert(out.end(), prev_r1_hdr.begin(), prev_r1_hdr.end());
                out[base_off + static_cast<size_t>(r1_mate_pos)] = '2';
                r1_mate_pos = -1;
                if (out_is_mate_r2) *out_is_mate_r2 = true;
                return;
            }
        }

        size_t start_off = out.size();
        int match_struct = same_struct_bm.decode(rc, 5);
        if (!match_struct) {
            uint32_t len = static_cast<uint32_t>(raw_len_coder.decode_uint(rc));
            decode_raw_bytes(rc, out, len);
            HeaderToken toks[MAX_HDR_COLS];
            int nt = tokenize_header(out.data() + start_off, len, toks);
            if (nt > 0) {
                set_prev_from_tokens(toks, nt, seq_len);
            } else {
                prev_nt = -1;
            }
            update_r1_cache(out.data() + start_off, len);
            return;
        }

        char num_buf[32];
        for (int c = 0; c < prev_nt; ++c) {
            auto& col = cols[c];
            if (prev_is_uint[c]) {
                bool deduced_sl = false;
                if (col.prev_matched_seq_len && seq_len > 0) {
                    if (col.eq_seq_len.decode(rc, 5)) {
                        col.prev_uval = seq_len;
                        col.prev_matched_seq_len = true;
                        deduced_sl = true;
                    }
                }
                if (!deduced_sl) {
                    if (!col.same_val.decode(rc, 5)) {
                        uint64_t new_val;
                        int64_t delta;
                        if (col.prefer_direct()) {
                            new_val = col.direct_coder.decode_uint(rc);
                            delta = static_cast<int64_t>(new_val) - static_cast<int64_t>(col.prev_uval);
                        } else {
                            if (col.same_delta.decode(rc, 5)) {
                                delta = col.prev_delta;
                            } else {
                                delta = col.delta_coder.decode_int(rc);
                                col.prev_delta = delta;
                            }
                            new_val = static_cast<uint64_t>(static_cast<int64_t>(col.prev_uval) + delta);
                        }
                        col.update_mode_ema(new_val, delta);
                        col.prev_uval = new_val;
                    }
                    col.prev_matched_seq_len = (seq_len > 0 && col.prev_uval == seq_len);
                }
                // Fast uint64 to decimal
                uint64_t v = col.prev_uval;
                int pos = 0;
                if (v == 0) {
                    num_buf[pos++] = '0';
                } else {
                    while (v > 0) {
                        num_buf[pos++] = static_cast<char>('0' + (v % 10));
                        v /= 10;
                    }
                }
                for (int j = pos - 1; j >= 0; --j) {
                    out.push_back(static_cast<uint8_t>(num_buf[j]));
                }
            } else {
                if (!col.same_val.decode(rc, 5)) {
                    uint32_t lcp = static_cast<uint32_t>(col.lcp_coder.decode_uint(rc));
                    uint32_t rem = static_cast<uint32_t>(col.rem_len_coder.decode_uint(rc));
                    std::string next_s;
                    next_s.reserve(lcp + rem);
                    next_s.append(col.prev_str.data(), lcp);
                    if (rem > 0) {
                        int hex = col.is_hex.decode(rc, 5);
                        if (hex) {
                            for (uint32_t j = 0; j < rem; ++j) {
                                next_s.push_back(static_cast<char>(nib_to_hex(hex_cdf.decode(rc))));
                            }
                        } else {
                            uint8_t prev = (lcp > 0) ? static_cast<uint8_t>(next_s[lcp - 1]) : 0;
                            for (uint32_t j = 0; j < rem; ++j) {
                                uint8_t b = static_cast<uint8_t>(byte_o1[prev].decode(rc, 5));
                                next_s.push_back(static_cast<char>(b));
                                prev = b;
                            }
                        }
                    }
                    col.prev_str.swap(next_s);
                }
                out.insert(out.end(), col.prev_str.begin(), col.prev_str.end());
            }
            if (prev_delims[c] != 0) {
                out.push_back(prev_delims[c]);
            }
        }
        update_r1_cache(out.data() + start_off, static_cast<uint32_t>(out.size() - start_off));
    }

    void encode_plus(RangeEncoder& rc, const uint8_t* plus, uint32_t plen,
                     const uint8_t* hdr, uint32_t hlen) {
        int mode = 3;
        if (plen == 0) {
            mode = 0;
        } else if (plen == hlen && std::memcmp(plus, hdr, plen) == 0) {
            mode = 1;
        } else {
            // Check header ID up to first space/tab
            uint32_t id_len = 0;
            while (id_len < hlen && hdr[id_len] != ' ' && hdr[id_len] != '\t') ++id_len;
            if (plen == id_len && std::memcmp(plus, hdr, plen) == 0) {
                mode = 2;
            }
        }
        plus_mode_model[prev_plus_mode].encode(rc, mode);
        prev_plus_mode = mode;
        if (mode == 3) {
            plus_len_coder.encode_uint(rc, plen);
            encode_raw_bytes(rc, plus, plen);
        }
    }

    void decode_plus(RangeDecoder& rc, std::vector<uint8_t>& out,
                     const uint8_t* hdr, uint32_t hlen) {
        int mode = plus_mode_model[prev_plus_mode].decode(rc);
        prev_plus_mode = mode;
        if (mode == 0) {
            return;
        } else if (mode == 1) {
            out.insert(out.end(), hdr, hdr + hlen);
        } else if (mode == 2) {
            uint32_t id_len = 0;
            while (id_len < hlen && hdr[id_len] != ' ' && hdr[id_len] != '\t') ++id_len;
            out.insert(out.end(), hdr, hdr + id_len);
        } else {
            uint32_t plen = static_cast<uint32_t>(plus_len_coder.decode_uint(rc));
            decode_raw_bytes(rc, out, plen);
        }
    }

    void encode_length(RangeEncoder& rc, uint32_t len) {
        if (len == prev_len) {
            len_same_prev.encode(rc, 1, 5);
            return;
        }
        len_same_prev.encode(rc, 0, 5);
        if (len == mode_len) {
            len_same_mode.encode(rc, 1, 5);
            prev_len = len;
            return;
        }
        len_same_mode.encode(rc, 0, 5);
        int64_t delta = static_cast<int64_t>(len) - static_cast<int64_t>(prev_len);
        len_delta_coder.encode_int(rc, delta);
        prev_len = len;
    }

    uint32_t decode_length(RangeDecoder& rc) {
        if (len_same_prev.decode(rc, 5)) {
            return prev_len;
        }
        if (len_same_mode.decode(rc, 5)) {
            prev_len = mode_len;
            return mode_len;
        }
        int64_t delta = len_delta_coder.decode_int(rc);
        prev_len = static_cast<uint32_t>(static_cast<int64_t>(prev_len) + delta);
        return prev_len;
    }
};

} // namespace helixz
