#pragma once

#include "range_coder.hpp"
#include "stream_io.hpp"
#include "fast_codec.hpp"

#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <algorithm>
#include <array>

namespace helixz {

// ============================================================================
// HelixZ Native VCF Codec (blk_type == 5): 100% SHA-256 Byte-Exact Lossless
//   - Byte-exact preservation of VCF headers, CRLF/LF, trailing EOL, INFO/FORMAT
//   - Columnar decomposition: CHROM, delta-POS, ID, 12-SNP REF/ALT, QUAL, FILTER
//   - INFO key-schema template + per-key dedicated numeric/string columns
//   - Multi-sample Cohort Durbin PBWT (Positional Burrows-Wheeler Transform) for GT
//   - GT-class-conditioned transposed per-subfield FORMAT columns (AD/DP/GQ/PL/...)
// ============================================================================

struct VcfCodec {
    // Move-to-front / indexed string dictionary with adaptive order-1 literal coding
    struct DictEncoder {
        std::unordered_map<std::string, uint32_t> str2id;
        std::vector<uint32_t> mtf; // MRU order of dict IDs
        uint32_t prev_id = UINT32_MAX;
        BitModel bm_same, bm_in_dict;
        CleanIntCoder ic_idx, ic_len;
        std::vector<BitTreeModel<8>> o1;

        DictEncoder() : o1(256) {}

        void encode(RangeEncoder& rc, std::string_view s) {
            auto it = str2id.find(std::string(s));
            if (it != str2id.end()) {
                uint32_t id = it->second;
                if (id == prev_id) {
                    bm_same.encode(rc, 1, 5);
                    return;
                }
                bm_same.encode(rc, 0, 5);
                bm_in_dict.encode(rc, 1, 5);
                // Find MTF position
                uint32_t pos = 0;
                for (; pos < mtf.size(); ++pos) {
                    if (mtf[pos] == id) break;
                }
                ic_idx.encode_int(rc, pos);
                if (pos > 0) {
                    std::memmove(mtf.data() + 1, mtf.data(), pos * sizeof(uint32_t));
                    mtf[0] = id;
                }
                prev_id = id;
                return;
            }
            if (prev_id != UINT32_MAX) bm_same.encode(rc, 0, 5);
            bm_in_dict.encode(rc, 0, 5);
            ic_len.encode_int(rc, s.size());
            uint8_t prev = 0;
            for (unsigned char c : s) {
                o1[prev].encode(rc, c, 5);
                prev = c;
            }
            if (mtf.size() < 4096) {
                uint32_t id = static_cast<uint32_t>(str2id.size());
                str2id.emplace(std::string(s), id);
                mtf.insert(mtf.begin(), id);
                prev_id = id;
            } else {
                prev_id = UINT32_MAX;
            }
        }
    };

    struct DictDecoder {
        std::vector<std::string> dict;
        std::vector<uint32_t> mtf;
        uint32_t prev_id = UINT32_MAX;
        BitModel bm_same, bm_in_dict;
        CleanIntCoder ic_idx, ic_len;
        std::vector<BitTreeModel<8>> o1;

        DictDecoder() : o1(256) {}

        std::string decode(RangeDecoder& rd) {
            if (prev_id != UINT32_MAX) {
                if (bm_same.decode(rd, 5)) return dict[prev_id];
            }
            if (bm_in_dict.decode(rd, 5)) {
                uint32_t pos = static_cast<uint32_t>(ic_idx.decode_int(rd));
                if (pos >= mtf.size()) return {};
                uint32_t id = mtf[pos];
                if (pos > 0) {
                    std::memmove(mtf.data() + 1, mtf.data(), pos * sizeof(uint32_t));
                    mtf[0] = id;
                }
                prev_id = id;
                return dict[id];
            }
            uint64_t len = ic_len.decode_int(rd);
            std::string s(static_cast<size_t>(len), '\0');
            uint8_t prev = 0;
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = static_cast<uint8_t>(o1[prev].decode(rd, 5));
                s[i] = static_cast<char>(c);
                prev = c;
            }
            if (mtf.size() < 4096) {
                uint32_t id = static_cast<uint32_t>(dict.size());
                dict.push_back(s);
                mtf.insert(mtf.begin(), id);
                prev_id = id;
            } else {
                prev_id = UINT32_MAX;
            }
            return s;
        }
    };

    static inline int base4(char c) {
        switch (c) {
            case 'A': return 0;
            case 'C': return 1;
            case 'G': return 2;
            case 'T': return 3;
            default:  return -1;
        }
    }

    static inline char b4char(int b) {
        static constexpr char T[4] = {'A', 'C', 'G', 'T'};
        return T[b & 3];
    }

    // Canonical GT code table (12 common GTs + 12=escape)
    static constexpr int GT_ESC = 12;
    static inline int classify_gt(std::string_view gt) {
        if (gt.size() == 3) {
            char a = gt[0], sep = gt[1], b = gt[2];
            if (sep == '|') {
                if (a == '0' && b == '0') return 0;
                if (a == '0' && b == '1') return 1;
                if (a == '1' && b == '0') return 2;
                if (a == '1' && b == '1') return 3;
                if (a == '.' && b == '.') return 9;
            } else if (sep == '/') {
                if (a == '0' && b == '0') return 4;
                if (a == '0' && b == '1') return 5;
                if (a == '1' && b == '1') return 6;
                if (a == '1' && b == '0') return 7;
                if (a == '.' && b == '.') return 8;
            }
        } else if (gt.size() == 1) {
            if (gt[0] == '0') return 10;
            if (gt[0] == '1') return 11;
        }
        return GT_ESC;
    }

    static inline const char* gt_code_str(int code) {
        static constexpr const char* T[12] = {
            "0|0", "0|1", "1|0", "1|1",
            "0/0", "0/1", "1/1", "1/0",
            "./.", ".|.", "0", "1"
        };
        return (code >= 0 && code < 12) ? T[code] : "";
    }

    static inline uint8_t gt_class4(int code) {
        // 0=hom-ref, 1=het, 2=hom-alt, 3=missing/other
        if (code == 0 || code == 4 || code == 10) return 0;
        if (code == 1 || code == 2 || code == 5 || code == 7) return 1;
        if (code == 3 || code == 6 || code == 11) return 2;
        return 3;
    }

    // Strict canonical non-negative integer parser (rejects leading zeros like "01" so roundtrip is 100% byte-exact!)
    static inline bool parse_canon_u64(std::string_view s, uint64_t& out) {
        if (s.empty() || s.size() > 19) return false;
        if (s.size() > 1 && s[0] == '0') return false;
        uint64_t v = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            v = v * 10u + static_cast<uint64_t>(c - '0');
        }
        out = v;
        return true;
    }

    static inline void append_u64(std::vector<uint8_t>& dst, uint64_t v) {
        char buf[24];
        int n = 0;
        do { buf[n++] = static_cast<char>('0' + (v % 10u)); v /= 10u; } while (v != 0);
        while (n > 0) dst.push_back(static_cast<uint8_t>(buf[--n]));
    }

    static inline void encode_o1_bytes(RangeEncoder& rc, const uint8_t* p, size_t n) {
        std::vector<BitTreeModel<8>> o1(256);
        uint8_t prev = 0;
        for (size_t i = 0; i < n; ++i) {
            o1[prev].encode(rc, p[i], 5);
            prev = p[i];
        }
    }

    static inline void decode_o1_bytes(RangeDecoder& rd, uint8_t* dst, size_t n) {
        std::vector<BitTreeModel<8>> o1(256);
        uint8_t prev = 0;
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = static_cast<uint8_t>(o1[prev].decode(rd, 5));
            dst[i] = b;
            prev = b;
        }
    }

    struct ParsedLine {
        std::string_view cols[9]; // 0..7 fixed, 8 = FORMAT (if has_samples)
        const char* samples_ptr = nullptr;
        size_t samples_len = 0;
        uint32_t n_samples = 0;
    };

    // Compress a VCF buffer (header lines + variant lines) into blk_type == 5 payload.
    // Returns false if input is not valid canonical VCF (caller falls back to RAW_FALLBACK).
    static bool compress_block(
        const uint8_t* data, size_t size,
        std::vector<uint8_t>& out,
        uint64_t& out_num_variants,
        uint64_t& out_num_samples)
    {
        out.clear();
        out_num_variants = 0;
        out_num_samples = 0;
        if (size == 0) return false;

        const char* base = reinterpret_cast<const char*>(data);
        const char* end = base + size;

        // Detect line ending from first line
        const char* nl0 = static_cast<const char*>(std::memchr(base, '\n', size));
        bool use_crlf = (nl0 && nl0 > base && nl0[-1] == '\r');
        bool has_trailing_eol = (data[size - 1] == '\n');

        // Split header lines ('#') vs variant lines
        const char* p = base;
        const char* hdr_end = base;
        std::vector<std::string_view> vlines;
        vlines.reserve(size / 80 + 16);
        bool in_hdr = true;

        while (p < end) {
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
            const char* lend = nl ? nl : end;
            size_t llen = static_cast<size_t>(lend - p);
            if (use_crlf) {
                if (nl) {
                    if (llen == 0 || p[llen - 1] != '\r') return false; // Mixed CRLF/LF -> raw fallback
                    --llen;
                }
            } else if (llen > 0 && p[llen - 1] == '\r') {
                return false; // Mixed LF/CRLF -> raw fallback
            }
            const char* next_p = nl ? (nl + 1) : end;
            if (in_hdr && llen > 0 && p[0] == '#') {
                hdr_end = next_p;
            } else {
                in_hdr = false;
                if (llen == 0) return false; // Blank line inside VCF -> raw fallback
                vlines.emplace_back(p, llen);
            }
            p = next_p;
        }

        size_t hdr_len = static_cast<size_t>(hdr_end - base);
        if (hdr_len == 0 && vlines.empty()) return false;

        // Parse every variant line into tab-separated fields and verify uniform sample count
        std::vector<ParsedLine> recs;
        recs.reserve(vlines.size());
        int32_t expected_samples = -1;

        for (std::string_view line : vlines) {
            ParsedLine pl{};
            const char* lp = line.data();
            const char* lend = lp + line.size();
            int ci = 0;
            while (ci < 8) {
                const char* tab = static_cast<const char*>(std::memchr(lp, '\t', static_cast<size_t>(lend - lp)));
                if (ci < 7) {
                    if (!tab) return false;
                    pl.cols[ci++] = std::string_view(lp, static_cast<size_t>(tab - lp));
                    lp = tab + 1;
                } else {
                    if (tab) {
                        pl.cols[7] = std::string_view(lp, static_cast<size_t>(tab - lp));
                        lp = tab + 1;
                    } else {
                        pl.cols[7] = std::string_view(lp, static_cast<size_t>(lend - lp));
                        lp = lend;
                    }
                    ++ci;
                }
            }
            uint32_t nsamp = 0;
            if (lp < lend) {
                const char* tab = static_cast<const char*>(std::memchr(lp, '\t', static_cast<size_t>(lend - lp)));
                if (!tab) return false; // FORMAT without any samples -> raw fallback
                pl.cols[8] = std::string_view(lp, static_cast<size_t>(tab - lp));
                lp = tab + 1;
                pl.samples_ptr = lp;
                pl.samples_len = static_cast<size_t>(lend - lp);
                // Count samples = 1 + number of tabs
                nsamp = 1;
                const char* sp = lp;
                while (sp < lend) {
                    const char* t = static_cast<const char*>(std::memchr(sp, '\t', static_cast<size_t>(lend - sp)));
                    if (!t) break;
                    ++nsamp;
                    sp = t + 1;
                }
            }
            pl.n_samples = nsamp;
            if (expected_samples < 0) expected_samples = static_cast<int32_t>(nsamp);
            else if (static_cast<int32_t>(nsamp) != expected_samples) return false;
            recs.push_back(pl);
        }

        uint32_t num_recs = static_cast<uint32_t>(recs.size());
        uint32_t num_samples = (expected_samples > 0) ? static_cast<uint32_t>(expected_samples) : 0u;
        out_num_variants = num_recs;
        out_num_samples = num_samples;

        // 1. Compress header (if any)
        std::vector<uint8_t> hdr_comp;
        if (hdr_len > 0) {
            RangeEncoder rc_h(hdr_len / 3 + 256);
            encode_o1_bytes(rc_h, data, hdr_len);
            rc_h.finish();
            hdr_comp = std::move(rc_h.out);
        }

        // 2. Compress fixed site columns + collect per-key INFO columns
        RangeEncoder rc_sites(num_recs * 12 + 1024);
        DictEncoder d_chrom, d_ref, d_alt, d_qual, d_filter, d_info_schema;
        CleanIntCoder ic_pos_d, ic_id_lcp, ic_id_rem, ic_raw_len;
        BitModel bm_pos_int, bm_id_dot, bm_snp, bm_qual_dot, bm_info_dot;
        Model4 m_ref4, m_alt4[4];
        std::vector<BitTreeModel<8>> o1_id(256), o1_pos(256);

        // INFO columnar storage: unique key names -> column of value strings
        std::unordered_map<std::string, uint32_t> info_key2id;
        std::vector<std::string> info_keys;
        std::vector<std::vector<std::string_view>> info_cols;

        std::string prev_chrom, prev_id;
        uint64_t prev_pos = 0;

        for (uint32_t i = 0; i < num_recs; ++i) {
            const auto& r = recs[i];
            // CHROM
            d_chrom.encode(rc_sites, r.cols[0]);
            if (r.cols[0] != prev_chrom) {
                prev_chrom.assign(r.cols[0].data(), r.cols[0].size());
                prev_pos = 0;
            }
            // POS
            uint64_t pos_v = 0;
            if (parse_canon_u64(r.cols[1], pos_v)) {
                bm_pos_int.encode(rc_sites, 1, 5);
                int64_t d = static_cast<int64_t>(pos_v) - static_cast<int64_t>(prev_pos);
                uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                ic_pos_d.encode_int(rc_sites, zz);
                prev_pos = pos_v;
            } else {
                bm_pos_int.encode(rc_sites, 0, 5);
                ic_raw_len.encode_int(rc_sites, r.cols[1].size());
                uint8_t prev = 0;
                for (unsigned char c : r.cols[1]) { o1_pos[prev].encode(rc_sites, c, 5); prev = c; }
            }
            // ID
            if (r.cols[2] == ".") {
                bm_id_dot.encode(rc_sites, 1, 5);
            } else {
                bm_id_dot.encode(rc_sites, 0, 5);
                size_t lcp = 0, lim = std::min(prev_id.size(), r.cols[2].size());
                while (lcp < lim && prev_id[lcp] == r.cols[2][lcp]) ++lcp;
                ic_id_lcp.encode_int(rc_sites, lcp);
                ic_id_rem.encode_int(rc_sites, r.cols[2].size() - lcp);
                uint8_t prev = (lcp > 0) ? static_cast<uint8_t>(r.cols[2][lcp - 1]) : 0;
                for (size_t k = lcp; k < r.cols[2].size(); ++k) {
                    uint8_t c = static_cast<uint8_t>(r.cols[2][k]);
                    o1_id[prev].encode(rc_sites, c, 5);
                    prev = c;
                }
                prev_id.assign(r.cols[2].data(), r.cols[2].size());
            }
            // REF & ALT
            int rb = (r.cols[3].size() == 1) ? base4(r.cols[3][0]) : -1;
            int ab = (r.cols[4].size() == 1) ? base4(r.cols[4][0]) : -1;
            if (rb >= 0 && ab >= 0) {
                bm_snp.encode(rc_sites, 1, 5);
                m_ref4.encode(rc_sites, rb);
                m_alt4[rb].encode(rc_sites, ab);
            } else {
                bm_snp.encode(rc_sites, 0, 5);
                d_ref.encode(rc_sites, r.cols[3]);
                d_alt.encode(rc_sites, r.cols[4]);
            }
            // QUAL
            if (r.cols[5] == ".") {
                bm_qual_dot.encode(rc_sites, 1, 5);
            } else {
                bm_qual_dot.encode(rc_sites, 0, 5);
                d_qual.encode(rc_sites, r.cols[5]);
            }
            // FILTER
            d_filter.encode(rc_sites, r.cols[6]);
            // INFO: decompose into key schema + per-key value columns
            std::string_view info = r.cols[7];
            if (info == ".") {
                bm_info_dot.encode(rc_sites, 1, 5);
            } else {
                bm_info_dot.encode(rc_sites, 0, 5);
                std::string schema;
                schema.reserve(info.size());
                size_t ip = 0;
                while (ip <= info.size()) {
                    size_t sc = info.find(';', ip);
                    std::string_view item = (sc == std::string_view::npos) ? info.substr(ip) : info.substr(ip, sc - ip);
                    if (!schema.empty()) schema.push_back(';');
                    size_t eq = item.find('=');
                    if (eq == std::string_view::npos) {
                        schema.append(item.data(), item.size());
                    } else {
                        std::string_view key = item.substr(0, eq);
                        std::string_view val = item.substr(eq + 1);
                        schema.append(key.data(), key.size());
                        schema.push_back('=');
                        std::string ks(key.data(), key.size());
                        auto it = info_key2id.find(ks);
                        uint32_t kid = 0;
                        if (it == info_key2id.end()) {
                            kid = static_cast<uint32_t>(info_keys.size());
                            info_key2id.emplace(ks, kid);
                            info_keys.push_back(std::move(ks));
                            info_cols.emplace_back();
                        } else {
                            kid = it->second;
                        }
                        info_cols[kid].push_back(val);
                    }
                    if (sc == std::string_view::npos) break;
                    ip = sc + 1;
                }
                d_info_schema.encode(rc_sites, schema);
            }
        }
        rc_sites.finish();

        // 3. Compress INFO value columns independently (dedicated per-key statistics!)
        RangeEncoder rc_info(size / 8 + 512);
        {
            CleanIntCoder ic_nkeys;
            ic_nkeys.encode_int(rc_info, info_keys.size());
            std::vector<BitTreeModel<8>> o1_kname(256);
            for (size_t k = 0; k < info_keys.size(); ++k) {
                ic_nkeys.encode_int(rc_info, info_keys[k].size());
                uint8_t prev = 0;
                for (unsigned char c : info_keys[k]) { o1_kname[prev].encode(rc_info, c, 5); prev = c; }
                const auto& col = info_cols[k];
                ic_nkeys.encode_int(rc_info, col.size());

                // Check if column is pure canonical unsigned integers (e.g. DP, AN, AC, MQ)
                bool all_int = !col.empty();
                uint64_t tmp = 0;
                for (size_t j = 0; j < col.size(); ++j) {
                    if (!parse_canon_u64(col[j], tmp)) { all_int = false; break; }
                }
                BitModel bm_int_col;
                bm_int_col.encode(rc_info, all_int ? 1 : 0, 5);
                if (all_int) {
                    CleanIntCoder ic_v;
                    int64_t prev_v = 0;
                    for (std::string_view sv : col) {
                        uint64_t v = 0;
                        parse_canon_u64(sv, v);
                        int64_t d = static_cast<int64_t>(v) - prev_v;
                        uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                        ic_v.encode_int(rc_info, zz);
                        prev_v = static_cast<int64_t>(v);
                    }
                } else {
                    DictEncoder de_col;
                    for (std::string_view sv : col) de_col.encode(rc_info, sv);
                }
            }
            rc_info.finish();
        }

        // 4. Compress Sample Matrix (FORMAT + Durbin PBWT GT + GT-conditioned transposed subfields!)
        std::vector<uint8_t> samp_comp;
        if (num_samples > 0 && num_recs > 0) {
            RangeEncoder rc_s(size / 4 + 1024);
            DictEncoder d_fmt, d_gt_esc;
            BitModel bm_full_fields;
            CleanIntCoder ic_nfields;

            // PBWT state for multi-sample cohorts (num_samples >= 4)
            const bool use_pbwt = (num_samples >= 4);
            const size_t nhaps = static_cast<size_t>(num_samples) * 2;
            std::vector<uint32_t> pbwt_a(nhaps), pbwt_zeros, pbwt_ones;
            std::vector<uint8_t> prev_hap_bit(nhaps, 0);
            if (use_pbwt) {
                for (size_t h = 0; h < nhaps; ++h) pbwt_a[h] = static_cast<uint32_t>(h);
                pbwt_zeros.reserve(nhaps);
                pbwt_ones.reserve(nhaps);
            }
            // PBWT adaptive models: [prev_pbwt_bit][run_bin 0..7][prev_site_hap_bit]
            BitModel bm_pbwt[2][8][2];
            BitModel bm_site_mode[2]; // 0=all phased, 1=all unphased, 2=general
            BitModel bm_gen_std, bm_gen_phased;
            BitTreeModel<4> bt_gt_small[4]; // for num_samples < 4 or general non-biallelic codes

            // Transposed non-GT FORMAT subfield streams: field_name -> list of (gt_class4, value)
            std::unordered_map<std::string, uint32_t> fmt_key2id;
            std::vector<std::string> fmt_keys;
            struct FmtVal { uint8_t gt_cls; std::string_view val; };
            std::vector<std::vector<FmtVal>> fmt_cols;

            std::vector<uint8_t> row_gt_codes(num_samples);
            std::vector<uint8_t> row_hap_bits(nhaps);
            std::vector<std::string_view> row_gt_escs;
            std::vector<uint32_t> row_fids;
            std::vector<std::string_view> svals;

            auto get_fmt_fid = [&](std::string_view fn) -> uint32_t {
                std::string s(fn.data(), fn.size());
                auto it = fmt_key2id.find(s);
                if (it != fmt_key2id.end()) return it->second;
                uint32_t id = static_cast<uint32_t>(fmt_keys.size());
                fmt_key2id.emplace(s, id);
                fmt_keys.push_back(std::move(s));
                fmt_cols.emplace_back();
                return id;
            };

            uint8_t prev_small_gt = 0;

            for (uint32_t ri = 0; ri < num_recs; ++ri) {
                const auto& r = recs[ri];
                d_fmt.encode(rc_s, r.cols[8]);

                // Parse FORMAT field IDs
                row_fids.clear();
                bool first_is_gt = false;
                {
                    std::string_view fmt = r.cols[8];
                    size_t fp = 0;
                    int fi = 0;
                    while (fp <= fmt.size()) {
                        size_t c = fmt.find(':', fp);
                        std::string_view fn = (c == std::string_view::npos) ? fmt.substr(fp) : fmt.substr(fp, c - fp);
                        if (fi == 0 && fn == "GT") {
                            first_is_gt = true;
                            row_fids.push_back(UINT32_MAX);
                        } else {
                            row_fids.push_back(get_fmt_fid(fn));
                        }
                        ++fi;
                        if (c == std::string_view::npos) break;
                        fp = c + 1;
                    }
                }
                const uint32_t kfields = static_cast<uint32_t>(row_fids.size());

                // Parse all M samples for this site
                row_gt_escs.clear();
                bool all_phased_bi = first_is_gt;
                bool all_unphased_bi = first_is_gt;

                const char* sp = r.samples_ptr;
                const char* send = sp + r.samples_len;
                for (uint32_t si = 0; si < num_samples; ++si) {
                    const char* tab = (si + 1 < num_samples)
                        ? static_cast<const char*>(std::memchr(sp, '\t', static_cast<size_t>(send - sp)))
                        : nullptr;
                    std::string_view cell = tab ? std::string_view(sp, static_cast<size_t>(tab - sp))
                                                : std::string_view(sp, static_cast<size_t>(send - sp));
                    sp = tab ? (tab + 1) : send;

                    svals.clear();
                    size_t cp = 0;
                    while (cp <= cell.size()) {
                        size_t c = cell.find(':', cp);
                        svals.push_back((c == std::string_view::npos) ? cell.substr(cp) : cell.substr(cp, c - cp));
                        if (c == std::string_view::npos) break;
                        cp = c + 1;
                    }

                    if (svals.size() == kfields) {
                        bm_full_fields.encode(rc_s, 1, 5);
                    } else {
                        bm_full_fields.encode(rc_s, 0, 5);
                        ic_nfields.encode_int(rc_s, svals.size());
                    }

                    uint8_t gt_cls = 3;
                    uint32_t start_f = 0;
                    if (first_is_gt && !svals.empty()) {
                        int gc = classify_gt(svals[0]);
                        row_gt_codes[si] = static_cast<uint8_t>(gc);
                        gt_cls = gt_class4(gc);
                        if (gc == GT_ESC) row_gt_escs.push_back(svals[0]);
                        if (gc > 3) all_phased_bi = false;
                        if (gc < 4 || gc > 7) all_unphased_bi = false;
                        start_f = 1;
                    } else if (first_is_gt) {
                        row_gt_codes[si] = GT_ESC;
                        row_gt_escs.push_back("");
                        all_phased_bi = false;
                        all_unphased_bi = false;
                    }

                    uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(svals.size()), kfields);
                    for (uint32_t fi = start_f; fi < lim; ++fi) {
                        fmt_cols[row_fids[fi]].push_back({gt_cls, svals[fi]});
                    }
                    // Rare extra colon fields beyond FORMAT count -> store in special overflow column
                    if (svals.size() > kfields) {
                        uint32_t ov = get_fmt_fid("__EXTRA__");
                        for (size_t fi = kfields; fi < svals.size(); ++fi) {
                            fmt_cols[ov].push_back({gt_cls, svals[fi]});
                        }
                    }
                }

                // Encode GT row (PBWT when num_samples >= 4!)
                if (first_is_gt) {
                    if (use_pbwt) {
                        int mode = all_phased_bi ? 0 : (all_unphased_bi ? 1 : 2);
                        bm_site_mode[0].encode(rc_s, mode == 0 ? 1 : 0, 5);
                        if (mode != 0) bm_site_mode[1].encode(rc_s, mode == 1 ? 1 : 0, 5);

                        if (mode == 0 || mode == 1) {
                            for (uint32_t si = 0; si < num_samples; ++si) {
                                uint8_t gc = row_gt_codes[si];
                                uint8_t b0 = 0, b1 = 0;
                                if (mode == 0) {
                                    // 0=0|0, 1=0|1, 2=1|0, 3=1|1
                                    b0 = (gc >> 1) & 1u;
                                    b1 = gc & 1u;
                                } else {
                                    // 4=0/0, 5=0/1, 6=1/1, 7=1/0
                                    b0 = (gc == 6 || gc == 7) ? 1u : 0u;
                                    b1 = (gc == 5 || gc == 6) ? 1u : 0u;
                                }
                                row_hap_bits[si * 2 + 0] = b0;
                                row_hap_bits[si * 2 + 1] = b1;
                            }
                            // Encode allele bits in PBWT order & update Durbin PBWT permutation a[]!
                            pbwt_zeros.clear(); pbwt_ones.clear();
                            uint8_t prev_b = 0;
                            uint32_t run = 0;
                            for (size_t k = 0; k < nhaps; ++k) {
                                uint32_t h = pbwt_a[k];
                                uint8_t b = row_hap_bits[h];
                                int rbin = (run == 0) ? 0 : (run < 2 ? 1 : (run < 4 ? 2 : (run < 8 ? 3 : (run < 16 ? 4 : (run < 32 ? 5 : (run < 64 ? 6 : 7))))));
                                bm_pbwt[prev_b][rbin][prev_hap_bit[h]].encode(rc_s, b, 5);
                                if (b == prev_b) ++run; else { prev_b = b; run = 1; }
                                prev_hap_bit[h] = b;
                                if (b == 0) pbwt_zeros.push_back(h);
                                else        pbwt_ones.push_back(h);
                            }
                            std::memcpy(pbwt_a.data(), pbwt_zeros.data(), pbwt_zeros.size() * sizeof(uint32_t));
                            std::memcpy(pbwt_a.data() + pbwt_zeros.size(), pbwt_ones.data(), pbwt_ones.size() * sizeof(uint32_t));
                        } else {
                            // General site: encode per-sample std/phase + PBWT allele bits + rare codes
                            size_t esc_i = 0;
                            for (uint32_t si = 0; si < num_samples; ++si) {
                                uint8_t gc = row_gt_codes[si];
                                if (gc < 8) {
                                    bm_gen_std.encode(rc_s, 1, 5);
                                    bool ph = (gc < 4);
                                    bm_gen_phased.encode(rc_s, ph ? 1 : 0, 5);
                                    uint8_t b0 = ph ? ((gc >> 1) & 1u) : ((gc == 6 || gc == 7) ? 1u : 0u);
                                    uint8_t b1 = ph ? (gc & 1u) : ((gc == 5 || gc == 6) ? 1u : 0u);
                                    row_hap_bits[si * 2 + 0] = b0;
                                    row_hap_bits[si * 2 + 1] = b1;
                                } else {
                                    bm_gen_std.encode(rc_s, 0, 5);
                                    bt_gt_small[0].encode(rc_s, gc, 5);
                                    if (gc == GT_ESC) d_gt_esc.encode(rc_s, row_gt_escs[esc_i++]);
                                    row_hap_bits[si * 2 + 0] = 0;
                                    row_hap_bits[si * 2 + 1] = 0;
                                }
                            }
                            pbwt_zeros.clear(); pbwt_ones.clear();
                            uint8_t prev_b = 0; uint32_t run = 0;
                            for (size_t k = 0; k < nhaps; ++k) {
                                uint32_t h = pbwt_a[k];
                                uint8_t b = row_hap_bits[h];
                                int rbin = (run == 0) ? 0 : (run < 2 ? 1 : (run < 4 ? 2 : (run < 8 ? 3 : (run < 16 ? 4 : (run < 32 ? 5 : (run < 64 ? 6 : 7))))));
                                bm_pbwt[prev_b][rbin][prev_hap_bit[h]].encode(rc_s, b, 5);
                                if (b == prev_b) ++run; else { prev_b = b; run = 1; }
                                prev_hap_bit[h] = b;
                                if (b == 0) pbwt_zeros.push_back(h);
                                else        pbwt_ones.push_back(h);
                            }
                            std::memcpy(pbwt_a.data(), pbwt_zeros.data(), pbwt_zeros.size() * sizeof(uint32_t));
                            std::memcpy(pbwt_a.data() + pbwt_zeros.size(), pbwt_ones.data(), pbwt_ones.size() * sizeof(uint32_t));
                        }
                    } else {
                        size_t esc_i = 0;
                        for (uint32_t si = 0; si < num_samples; ++si) {
                            uint8_t gc = row_gt_codes[si];
                            bt_gt_small[gt_class4(prev_small_gt)].encode(rc_s, gc, 5);
                            if (gc == GT_ESC) d_gt_esc.encode(rc_s, row_gt_escs[esc_i++]);
                            prev_small_gt = gc;
                        }
                    }
                }
            }

            // Encode transposed FORMAT subfield columns conditioned on GT class (0..3)!
            CleanIntCoder ic_fc;
            ic_fc.encode_int(rc_s, fmt_keys.size());
            std::vector<BitTreeModel<8>> o1_fname(256);
            for (size_t fi = 0; fi < fmt_keys.size(); ++fi) {
                ic_fc.encode_int(rc_s, fmt_keys[fi].size());
                uint8_t prev = 0;
                for (unsigned char c : fmt_keys[fi]) { o1_fname[prev].encode(rc_s, c, 5); prev = c; }
                const auto& col = fmt_cols[fi];
                ic_fc.encode_int(rc_s, col.size());

                bool all_int = !col.empty();
                uint64_t tmp = 0;
                for (const auto& fv : col) {
                    if (!parse_canon_u64(fv.val, tmp)) { all_int = false; break; }
                }
                BitModel bm_fint;
                bm_fint.encode(rc_s, all_int ? 1 : 0, 5);
                if (all_int) {
                    CleanIntCoder ic_gv[4];
                    int64_t prev_v[4] = {0, 0, 0, 0};
                    for (const auto& fv : col) {
                        uint64_t v = 0;
                        parse_canon_u64(fv.val, v);
                        int c = fv.gt_cls & 3;
                        int64_t d = static_cast<int64_t>(v) - prev_v[c];
                        uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                        ic_gv[c].encode_int(rc_s, zz);
                        prev_v[c] = static_cast<int64_t>(v);
                    }
                } else {
                    std::array<DictEncoder, 4> de_gt;
                    for (const auto& fv : col) {
                        de_gt[fv.gt_cls & 3].encode(rc_s, fv.val);
                    }
                }
            }
            rc_s.finish();
            samp_comp = std::move(rc_s.out);
        }

        // Serialize blk_type == 5
        // [blk_type=5 (1B)][flags (1B)][num_recs (4B)][num_samples (4B)][hdr_raw_len (4B)]
        // [hdr_cmp_sz (4B)][site_cmp_sz (4B)][info_cmp_sz (4B)][samp_cmp_sz (4B)][payloads...]
        out.reserve(32 + hdr_comp.size() + rc_sites.out.size() + rc_info.out.size() + samp_comp.size());
        auto wr = [&](const void* ptr, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(ptr);
            out.insert(out.end(), b, b + n);
        };
        uint8_t bt = 5;
        uint8_t flags = (use_crlf ? 1u : 0u) | (has_trailing_eol ? 2u : 0u);
        uint32_t hdr_raw32 = static_cast<uint32_t>(hdr_len);
        uint32_t hcs = static_cast<uint32_t>(hdr_comp.size());
        uint32_t scs = static_cast<uint32_t>(rc_sites.out.size());
        uint32_t ics = static_cast<uint32_t>(rc_info.out.size());
        uint32_t mcs = static_cast<uint32_t>(samp_comp.size());
        wr(&bt, 1); wr(&flags, 1);
        wr(&num_recs, 4); wr(&num_samples, 4); wr(&hdr_raw32, 4);
        wr(&hcs, 4); wr(&scs, 4); wr(&ics, 4); wr(&mcs, 4);
        out.insert(out.end(), hdr_comp.begin(), hdr_comp.end());
        out.insert(out.end(), rc_sites.out.begin(), rc_sites.out.end());
        out.insert(out.end(), rc_info.out.begin(), rc_info.out.end());
        out.insert(out.end(), samp_comp.begin(), samp_comp.end());
        return true;
    }

    static bool decompress_block(
        const uint8_t* data, size_t size,
        RawBuffer& out_buf,
        uint32_t slice_lo = 0, uint32_t slice_hi = UINT32_MAX,
        bool emit_header_even_if_empty_slice = false)
    {
        if (size < 30 || data[0] != 5) return false;
        const uint8_t* p = data + 1;
        uint8_t flags = *p++;
        bool use_crlf = (flags & 1u) != 0;
        bool has_trailing_eol = (flags & 2u) != 0;

        uint32_t num_recs = 0, num_samples = 0, hdr_raw_len = 0;
        uint32_t hcs = 0, scs = 0, ics = 0, mcs = 0;
        std::memcpy(&num_recs, p, 4); p += 4;
        std::memcpy(&num_samples, p, 4); p += 4;
        std::memcpy(&hdr_raw_len, p, 4); p += 4;
        std::memcpy(&hcs, p, 4); p += 4;
        std::memcpy(&scs, p, 4); p += 4;
        std::memcpy(&ics, p, 4); p += 4;
        std::memcpy(&mcs, p, 4); p += 4;

        if (static_cast<size_t>(data + size - p) < uint64_t(hcs) + scs + ics + mcs) return false;
        const uint8_t* h_ptr = p; p += hcs;
        const uint8_t* s_ptr = p; p += scs;
        const uint8_t* i_ptr = p; p += ics;
        const uint8_t* m_ptr = p; p += mcs;

        std::vector<uint8_t> out;
        out.reserve(static_cast<size_t>(hdr_raw_len) + static_cast<size_t>(num_recs) * (64 + num_samples * 12));

        // 1. Decode header (if present)
        if (hdr_raw_len > 0) {
            RangeDecoder rd_h(h_ptr, hcs);
            out.resize(hdr_raw_len);
            decode_o1_bytes(rd_h, out.data(), hdr_raw_len);
        }

        uint32_t r_lo = std::min(slice_lo, num_recs);
        uint32_t r_hi = std::min(slice_hi, num_recs);
        if (r_lo >= r_hi) {
            if (!emit_header_even_if_empty_slice && hdr_raw_len == 0) out.clear();
            out_buf.alloc_uninit(out.size());
            if (!out.empty()) std::memcpy(out_buf.data(), out.data(), out.size());
            return true;
        }

        // 2. Decode INFO value columns first so we can stitch them directly during site assembly!
        std::unordered_map<std::string, uint32_t> info_key2id;
        std::vector<std::vector<std::string>> info_cols;
        std::vector<size_t> info_cur;
        {
            RangeDecoder rd_i(i_ptr, ics);
            CleanIntCoder ic_nkeys;
            uint64_t nkeys = ic_nkeys.decode_int(rd_i);
            info_cols.resize(static_cast<size_t>(nkeys));
            info_cur.assign(static_cast<size_t>(nkeys), 0);
            std::vector<BitTreeModel<8>> o1_kname(256);
            for (size_t k = 0; k < nkeys; ++k) {
                uint64_t kl = ic_nkeys.decode_int(rd_i);
                std::string kname(static_cast<size_t>(kl), '\0');
                uint8_t prev = 0;
                for (size_t j = 0; j < kl; ++j) {
                    uint8_t c = static_cast<uint8_t>(o1_kname[prev].decode(rd_i, 5));
                    kname[j] = static_cast<char>(c);
                    prev = c;
                }
                info_key2id.emplace(std::move(kname), static_cast<uint32_t>(k));
                uint64_t nvals = ic_nkeys.decode_int(rd_i);
                info_cols[k].resize(static_cast<size_t>(nvals));

                BitModel bm_int_col;
                bool all_int = bm_int_col.decode(rd_i, 5) != 0;
                if (all_int) {
                    CleanIntCoder ic_v;
                    int64_t prev_v = 0;
                    for (size_t j = 0; j < nvals; ++j) {
                        uint64_t zz = ic_v.decode_int(rd_i);
                        int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                        prev_v += d;
                        info_cols[k][j] = std::to_string(prev_v);
                    }
                } else {
                    DictDecoder dd_col;
                    for (size_t j = 0; j < nvals; ++j) {
                        info_cols[k][j] = dd_col.decode(rd_i);
                    }
                }
            }
        }

        // 3. Decode fixed sites
        struct DecSite {
            std::string chrom, pos, id, ref, alt, qual, filter, info;
        };
        std::vector<DecSite> sites(num_recs);
        {
            RangeDecoder rd_s(s_ptr, scs);
            DictDecoder d_chrom, d_ref, d_alt, d_qual, d_filter, d_info_schema;
            CleanIntCoder ic_pos_d, ic_id_lcp, ic_id_rem, ic_raw_len;
            BitModel bm_pos_int, bm_id_dot, bm_snp, bm_qual_dot, bm_info_dot;
            Model4 m_ref4, m_alt4[4];
            std::vector<BitTreeModel<8>> o1_id(256), o1_pos(256);

            std::string prev_chrom, prev_id;
            uint64_t prev_pos = 0;

            for (uint32_t i = 0; i < num_recs; ++i) {
                auto& st = sites[i];
                st.chrom = d_chrom.decode(rd_s);
                if (st.chrom != prev_chrom) { prev_chrom = st.chrom; prev_pos = 0; }
                if (bm_pos_int.decode(rd_s, 5)) {
                    uint64_t zz = ic_pos_d.decode_int(rd_s);
                    int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                    prev_pos = static_cast<uint64_t>(static_cast<int64_t>(prev_pos) + d);
                    st.pos = std::to_string(prev_pos);
                } else {
                    uint64_t l = ic_raw_len.decode_int(rd_s);
                    st.pos.resize(static_cast<size_t>(l));
                    uint8_t prev = 0;
                    for (size_t k = 0; k < l; ++k) {
                        uint8_t c = static_cast<uint8_t>(o1_pos[prev].decode(rd_s, 5));
                        st.pos[k] = static_cast<char>(c);
                        prev = c;
                    }
                }
                if (bm_id_dot.decode(rd_s, 5)) {
                    st.id = ".";
                } else {
                    uint64_t lcp = ic_id_lcp.decode_int(rd_s);
                    uint64_t rem = ic_id_rem.decode_int(rd_s);
                    st.id.resize(static_cast<size_t>(lcp + rem));
                    if (lcp > 0 && lcp <= prev_id.size()) std::memcpy(st.id.data(), prev_id.data(), static_cast<size_t>(lcp));
                    uint8_t prev = (lcp > 0) ? static_cast<uint8_t>(st.id[static_cast<size_t>(lcp - 1)]) : 0;
                    for (size_t k = 0; k < rem; ++k) {
                        uint8_t c = static_cast<uint8_t>(o1_id[prev].decode(rd_s, 5));
                        st.id[static_cast<size_t>(lcp + k)] = static_cast<char>(c);
                        prev = c;
                    }
                    prev_id = st.id;
                }
                if (bm_snp.decode(rd_s, 5)) {
                    int rb = m_ref4.decode(rd_s);
                    int ab = m_alt4[rb].decode(rd_s);
                    st.ref.assign(1, b4char(rb));
                    st.alt.assign(1, b4char(ab));
                } else {
                    st.ref = d_ref.decode(rd_s);
                    st.alt = d_alt.decode(rd_s);
                }
                if (bm_qual_dot.decode(rd_s, 5)) st.qual = ".";
                else st.qual = d_qual.decode(rd_s);

                st.filter = d_filter.decode(rd_s);

                if (bm_info_dot.decode(rd_s, 5)) {
                    st.info = ".";
                } else {
                    std::string schema = d_info_schema.decode(rd_s);
                    st.info.reserve(schema.size() * 2);
                    size_t ip = 0;
                    while (ip <= schema.size()) {
                        size_t sc = schema.find(';', ip);
                        std::string_view item = (sc == std::string_view::npos) ? std::string_view(schema).substr(ip) : std::string_view(schema).substr(ip, sc - ip);
                        if (!st.info.empty()) st.info.push_back(';');
                        if (!item.empty() && item.back() == '=') {
                            std::string key(item.data(), item.size() - 1);
                            st.info.append(key);
                            st.info.push_back('=');
                            auto it = info_key2id.find(key);
                            if (it == info_key2id.end()) return false;
                            uint32_t kid = it->second;
                            if (info_cur[kid] >= info_cols[kid].size()) return false;
                            st.info.append(info_cols[kid][info_cur[kid]++]);
                        } else {
                            st.info.append(item.data(), item.size());
                        }
                        if (sc == std::string_view::npos) break;
                        ip = sc + 1;
                    }
                }
            }
        }

        // 4. Decode Sample Matrix (if num_samples > 0)
        struct RowSampMeta {
            std::string fmt;
            std::vector<uint32_t> fids;
            bool first_is_gt = false;
            std::vector<uint32_t> cell_nfields;
            std::vector<uint8_t> gt_codes;
            std::vector<std::string> gt_escs;
        };
        std::vector<RowSampMeta> row_samps;
        std::unordered_map<std::string, uint32_t> fmt_key2id;
        std::vector<std::vector<std::string>> fmt_cols;
        std::vector<size_t> fmt_cur;

        if (num_samples > 0 && num_recs > 0) {
            RangeDecoder rd_m(m_ptr, mcs);
            DictDecoder d_fmt, d_gt_esc;
            BitModel bm_full_fields;
            CleanIntCoder ic_nfields;

            const bool use_pbwt = (num_samples >= 4);
            const size_t nhaps = static_cast<size_t>(num_samples) * 2;
            std::vector<uint32_t> pbwt_a(nhaps), pbwt_zeros, pbwt_ones;
            std::vector<uint8_t> prev_hap_bit(nhaps, 0);
            if (use_pbwt) {
                for (size_t h = 0; h < nhaps; ++h) pbwt_a[h] = static_cast<uint32_t>(h);
                pbwt_zeros.reserve(nhaps);
                pbwt_ones.reserve(nhaps);
            }
            BitModel bm_pbwt[2][8][2];
            BitModel bm_site_mode[2];
            BitModel bm_gen_std, bm_gen_phased;
            BitTreeModel<4> bt_gt_small[4];

            row_samps.resize(num_recs);
            std::vector<uint8_t> row_hap_bits(nhaps);
            std::vector<uint8_t> gen_is_std(num_samples), gen_is_phased(num_samples);

            // Track key order identically to encoder!
            std::vector<std::string> seen_fkeys;
            auto get_fid = [&](std::string_view fn) -> uint32_t {
                std::string s(fn.data(), fn.size());
                auto it = fmt_key2id.find(s);
                if (it != fmt_key2id.end()) return it->second;
                uint32_t id = static_cast<uint32_t>(seen_fkeys.size());
                fmt_key2id.emplace(s, id);
                seen_fkeys.push_back(std::move(s));
                return id;
            };

            uint8_t prev_small_gt = 0;

            for (uint32_t ri = 0; ri < num_recs; ++ri) {
                auto& rm = row_samps[ri];
                rm.fmt = d_fmt.decode(rd_m);
                size_t fp = 0; int fi = 0;
                while (fp <= rm.fmt.size()) {
                    size_t c = rm.fmt.find(':', fp);
                    std::string_view fn = (c == std::string_view::npos) ? std::string_view(rm.fmt).substr(fp) : std::string_view(rm.fmt).substr(fp, c - fp);
                    if (fi == 0 && fn == "GT") {
                        rm.first_is_gt = true;
                        rm.fids.push_back(UINT32_MAX);
                    } else {
                        rm.fids.push_back(get_fid(fn));
                    }
                    ++fi;
                    if (c == std::string_view::npos) break;
                    fp = c + 1;
                }
                const uint32_t kfields = static_cast<uint32_t>(rm.fids.size());
                rm.cell_nfields.resize(num_samples);
                for (uint32_t si = 0; si < num_samples; ++si) {
                    if (bm_full_fields.decode(rd_m, 5)) {
                        rm.cell_nfields[si] = kfields;
                    } else {
                        rm.cell_nfields[si] = static_cast<uint32_t>(ic_nfields.decode_int(rd_m));
                    }
                    if (rm.cell_nfields[si] > kfields) (void)get_fid("__EXTRA__");
                }

                if (rm.first_is_gt) {
                    rm.gt_codes.resize(num_samples);
                    if (use_pbwt) {
                        int mode = bm_site_mode[0].decode(rd_m, 5) ? 0 : (bm_site_mode[1].decode(rd_m, 5) ? 1 : 2);
                        if (mode == 2) {
                            for (uint32_t si = 0; si < num_samples; ++si) {
                                if (bm_gen_std.decode(rd_m, 5)) {
                                    gen_is_std[si] = 1;
                                    gen_is_phased[si] = static_cast<uint8_t>(bm_gen_phased.decode(rd_m, 5));
                                } else {
                                    gen_is_std[si] = 0;
                                    uint8_t gc = static_cast<uint8_t>(bt_gt_small[0].decode(rd_m, 5));
                                    rm.gt_codes[si] = gc;
                                    if (gc == GT_ESC) rm.gt_escs.push_back(d_gt_esc.decode(rd_m));
                                }
                            }
                        }
                        pbwt_zeros.clear(); pbwt_ones.clear();
                        uint8_t prev_b = 0; uint32_t run = 0;
                        for (size_t k = 0; k < nhaps; ++k) {
                            uint32_t h = pbwt_a[k];
                            int rbin = (run == 0) ? 0 : (run < 2 ? 1 : (run < 4 ? 2 : (run < 8 ? 3 : (run < 16 ? 4 : (run < 32 ? 5 : (run < 64 ? 6 : 7))))));
                            uint8_t b = static_cast<uint8_t>(bm_pbwt[prev_b][rbin][prev_hap_bit[h]].decode(rd_m, 5));
                            row_hap_bits[h] = b;
                            if (b == prev_b) ++run; else { prev_b = b; run = 1; }
                            prev_hap_bit[h] = b;
                            if (b == 0) pbwt_zeros.push_back(h);
                            else        pbwt_ones.push_back(h);
                        }
                        std::memcpy(pbwt_a.data(), pbwt_zeros.data(), pbwt_zeros.size() * sizeof(uint32_t));
                        std::memcpy(pbwt_a.data() + pbwt_zeros.size(), pbwt_ones.data(), pbwt_ones.size() * sizeof(uint32_t));

                        for (uint32_t si = 0; si < num_samples; ++si) {
                            if (mode == 2 && !gen_is_std[si]) continue;
                            bool ph = (mode == 0) || (mode == 2 && gen_is_phased[si]);
                            uint8_t b0 = row_hap_bits[si * 2 + 0];
                            uint8_t b1 = row_hap_bits[si * 2 + 1];
                            if (ph) {
                                rm.gt_codes[si] = static_cast<uint8_t>((b0 << 1) | b1);
                            } else {
                                // (0,0)->4, (0,1)->5, (1,1)->6, (1,0)->7
                                static constexpr uint8_t UNPH[4] = {4, 5, 7, 6};
                                rm.gt_codes[si] = UNPH[(b0 << 1) | b1];
                            }
                        }
                    } else {
                        for (uint32_t si = 0; si < num_samples; ++si) {
                            uint8_t gc = static_cast<uint8_t>(bt_gt_small[gt_class4(prev_small_gt)].decode(rd_m, 5));
                            rm.gt_codes[si] = gc;
                            if (gc == GT_ESC) rm.gt_escs.push_back(d_gt_esc.decode(rd_m));
                            prev_small_gt = gc;
                        }
                    }
                }
            }

            // Build per-column GT-class schedule so we decode each transposed FORMAT column with exact GT class!
            std::vector<std::vector<uint8_t>> col_gt_sched(seen_fkeys.size());
            uint32_t extra_fid = fmt_key2id.count("__EXTRA__") ? fmt_key2id["__EXTRA__"] : UINT32_MAX;
            for (uint32_t ri = 0; ri < num_recs; ++ri) {
                const auto& rm = row_samps[ri];
                const uint32_t kfields = static_cast<uint32_t>(rm.fids.size());
                for (uint32_t si = 0; si < num_samples; ++si) {
                    uint8_t gt_cls = (rm.first_is_gt && rm.cell_nfields[si] > 0) ? gt_class4(rm.gt_codes[si]) : 3u;
                    uint32_t start_f = (rm.first_is_gt && rm.cell_nfields[si] > 0) ? 1u : 0u;
                    uint32_t lim = std::min(rm.cell_nfields[si], kfields);
                    for (uint32_t fi = start_f; fi < lim; ++fi) {
                        col_gt_sched[rm.fids[fi]].push_back(gt_cls);
                    }
                    if (rm.cell_nfields[si] > kfields && extra_fid != UINT32_MAX) {
                        for (uint32_t fi = kfields; fi < rm.cell_nfields[si]; ++fi) {
                            col_gt_sched[extra_fid].push_back(gt_cls);
                        }
                    }
                }
            }

            // Decode transposed FORMAT subfield columns
            CleanIntCoder ic_fc;
            uint64_t nfkeys = ic_fc.decode_int(rd_m);
            if (nfkeys != seen_fkeys.size()) return false;
            fmt_cols.resize(static_cast<size_t>(nfkeys));
            fmt_cur.assign(static_cast<size_t>(nfkeys), 0);
            std::vector<BitTreeModel<8>> o1_fname(256);

            for (size_t fi = 0; fi < nfkeys; ++fi) {
                uint64_t fl = ic_fc.decode_int(rd_m);
                uint8_t prev = 0;
                for (size_t j = 0; j < fl; ++j) prev = static_cast<uint8_t>(o1_fname[prev].decode(rd_m, 5));
                uint64_t nvals = ic_fc.decode_int(rd_m);
                if (nvals != col_gt_sched[fi].size()) return false;
                fmt_cols[fi].resize(static_cast<size_t>(nvals));

                BitModel bm_fint;
                bool all_int = bm_fint.decode(rd_m, 5) != 0;
                if (all_int) {
                    CleanIntCoder ic_gv[4];
                    int64_t prev_v[4] = {0, 0, 0, 0};
                    for (size_t j = 0; j < nvals; ++j) {
                        int c = col_gt_sched[fi][j] & 3;
                        uint64_t zz = ic_gv[c].decode_int(rd_m);
                        int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                        prev_v[c] += d;
                        fmt_cols[fi][j] = std::to_string(prev_v[c]);
                    }
                } else {
                    std::array<DictDecoder, 4> dd_gt;
                    for (size_t j = 0; j < nvals; ++j) {
                        int c = col_gt_sched[fi][j] & 3;
                        fmt_cols[fi][j] = dd_gt[c].decode(rd_m);
                    }
                }
            }
        }

        // 5. Reassemble exact VCF lines for [r_lo, r_hi)
        auto app_str = [&](const std::string& s) {
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(s.data()), reinterpret_cast<const uint8_t*>(s.data() + s.size()));
        };
        auto app_cstr = [&](const char* s) {
            size_t l = std::strlen(s);
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s + l));
        };
        auto app_eol = [&]() {
            if (use_crlf) out.push_back('\r');
            out.push_back('\n');
        };

        uint32_t extra_fid = fmt_key2id.count("__EXTRA__") ? fmt_key2id["__EXTRA__"] : UINT32_MAX;
        bool emit_trailing_eol = (r_hi < num_recs) ? true : has_trailing_eol;

        for (uint32_t ri = 0; ri < r_hi; ++ri) {
            bool emit = (ri >= r_lo);
            if (emit) {
                const auto& st = sites[ri];
                app_str(st.chrom);  out.push_back('\t');
                app_str(st.pos);    out.push_back('\t');
                app_str(st.id);     out.push_back('\t');
                app_str(st.ref);    out.push_back('\t');
                app_str(st.alt);    out.push_back('\t');
                app_str(st.qual);   out.push_back('\t');
                app_str(st.filter); out.push_back('\t');
                app_str(st.info);
            }
            if (num_samples > 0) {
                const auto& rm = row_samps[ri];
                if (emit) { out.push_back('\t'); app_str(rm.fmt); }
                const uint32_t kfields = static_cast<uint32_t>(rm.fids.size());
                size_t esc_i = 0;
                for (uint32_t si = 0; si < num_samples; ++si) {
                    if (emit) out.push_back('\t');
                    uint32_t nf = rm.cell_nfields[si];
                    uint32_t start_f = 0;
                    if (rm.first_is_gt && nf > 0) {
                        uint8_t gc = rm.gt_codes[si];
                        if (gc == GT_ESC) {
                            if (emit) app_str(rm.gt_escs[esc_i]);
                            ++esc_i;
                        } else if (emit) {
                            app_cstr(gt_code_str(gc));
                        }
                        start_f = 1;
                    }
                    uint32_t lim = std::min(nf, kfields);
                    for (uint32_t fi = start_f; fi < lim; ++fi) {
                        uint32_t cid = rm.fids[fi];
                        if (emit) {
                            if (fi > 0) out.push_back(':');
                            app_str(fmt_cols[cid][fmt_cur[cid]]);
                        }
                        ++fmt_cur[cid];
                    }
                    if (nf > kfields && extra_fid != UINT32_MAX) {
                        for (uint32_t fi = kfields; fi < nf; ++fi) {
                            if (emit) {
                                if (fi > 0) out.push_back(':');
                                app_str(fmt_cols[extra_fid][fmt_cur[extra_fid]]);
                            }
                            ++fmt_cur[extra_fid];
                        }
                    }
                }
            }
            if (emit && (ri + 1 < r_hi || emit_trailing_eol)) app_eol();
        }

        out_buf.alloc_uninit(out.size());
        if (!out.empty()) std::memcpy(out_buf.data(), out.data(), out.size());
        return true;
    }
};

} // namespace helixz
