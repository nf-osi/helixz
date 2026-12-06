#pragma once
#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <immintrin.h>

namespace helixz {

// Base mapping: A=0, C=1, G=2, T=3 (complement is b ^ 3)
// N=4, extended/other=5
static constexpr uint8_t BASE_TO_CODE[256] = {
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,0,5,1,5,5,5,2,5,5,5,5,5,5,4,5, 5,5,5,5,3,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5
};
static constexpr uint8_t CODE_TO_BASE[5] = {'A', 'C', 'G', 'T', 'N'};

// Maps 5-bit valid_mask -> 10-bit movemask_epi8 mask (2 bits per uint16_t slot)
static constexpr uint16_t VM_TO_MASK16[32] = {
    0x000, 0x003, 0x00C, 0x00F, 0x030, 0x033, 0x03C, 0x03F,
    0x0C0, 0x0C3, 0x0CC, 0x0CF, 0x0F0, 0x0F3, 0x0FC, 0x0FF,
    0x300, 0x303, 0x30C, 0x30F, 0x330, 0x333, 0x33C, 0x33F,
    0x3C0, 0x3C3, 0x3CC, 0x3CF, 0x3F0, 0x3F3, 0x3FC, 0x3FF,
};

struct alignas(4) Count4 {
    uint8_t c[4] = {0, 0, 0, 0};

    inline uint32_t sum() const {
        return uint32_t(c[0]) + c[1] + c[2] + c[3];
    }

    inline void update(int sym) {
        ++c[sym];
        if (__builtin_expect(sum() >= 240, 0)) {
            uint32_t v;
            std::memcpy(&v, c, 4);
            // All bytes <= 240 so +1 never carries across byte lanes!
            v = ((v + 0x01010101u) >> 1) & 0x7F7F7F7Fu;
            std::memcpy(c, &v, 4);
        }
    }

    inline void update_known_sum(int sym, uint32_t prev_sum) {
        ++c[sym];
        if (__builtin_expect(prev_sum >= 239, 0)) {
            uint32_t v;
            std::memcpy(&v, c, 4);
            v = ((v + 0x01010101u) >> 1) & 0x7F7F7F7Fu;
            std::memcpy(c, &v, 4);
        }
    }
};

// ============================================================================
// Cache-Line-Optimized 32-Byte 5-Slot Anchor Bucket!
// Since hash_kmer(canon) is a 32-bit bijection and hash_bits >= 16,
// (bucket_idx = h & mask, tag = h >> 16) uniquely determines all 32 bits of h
// -> ZERO false positives with 5 slots in just 32 bytes (6.4 bytes/slot)!
// ============================================================================
struct alignas(32) CompactBucket {
    static constexpr int SLOTS = 5;
    uint16_t tag[SLOTS] = {0, 0, 0, 0, 0};
    uint8_t  valid_mask = 0; // bit i = 1 iff slot i is occupied
    uint8_t  pad = 0;
    uint32_t ps[SLOTS] = {0, 0, 0, 0, 0}; // (hist_pos << 1) | stored_is_rc
};

// ============================================================================
// HelixZ DNA Codec v9 (SIMD Mix + SSE2 Bucket Probe + Deep Look-Ahead Prefetch):
// - Minimax-optimal 4-Order KT Context Mixer (O2+PosO2+O5+O8+O11) with ZERO
//   divisions, branchless SSE4.1 channel mixing, and RC Markov Symmetry!
// - 32-byte 5-Slot Bijective CompactBucket with 3-instruction SSE2 tag match,
//   lazy hashing during anchor streaks, raw-pointer hist, and 8-base look-ahead
//   write-intent prefetching on encode hiding L3/DRAM latency!
// ============================================================================
struct DnaCodec {
    static constexpr int K = 13;
    static constexpr uint32_t KMER_MASK = (1u << (2 * K)) - 1u; // 26 bits

    static constexpr uint32_t O2_MASK  = (1u << 4) - 1u;
    static constexpr uint32_t O5_MASK  = (1u << 10) - 1u;
    static constexpr uint32_t O8_MASK  = (1u << 16) - 1u;
    static constexpr uint32_t O11_MASK = (1u << 22) - 1u; // 4M * 4B = 16 MB

    std::array<Count4, 16> o2{};
    std::array<std::array<Count4, 16>, 16> pos_o2{};
    std::vector<Count4> o5;
    std::vector<Count4> o8;
    std::vector<Count4> o11;
    std::vector<CompactBucket> htab;
    uint32_t hash_mask = 0;
    std::vector<CompactBucket> strobe_htab;
    uint32_t strobe_mask = 0;

    uint32_t kt_scale[5][260]{};

    BitModel is_ext_bm[2];
    BitTreeModel<8> ext_byte_model;
    BitModel is_N_bm[16];

    BitModel use_anchor_bm[10];
    BitModel slot_bm[8];
    BitModel strobe_slot_bm[4];
    BitModel anchor_match_bm[64];
    Model3 sub_model[16];
    Model3 err_type_model[4];

    DnaCodec()
        : o5(1u << 10),
          o8(1u << 16)
    {
        static constexpr uint32_t BASE_W[5] = {128, 512, 384, 896, 2048};
        for (int ord = 0; ord < 5; ++ord) {
            kt_scale[ord][0] = 0;
            for (int s = 1; s < 260; ++s) {
                uint32_t eff_w = (BASE_W[ord] * static_cast<uint32_t>(s)) / static_cast<uint32_t>(s + 2);
                uint32_t r = (1u << 16) / static_cast<uint32_t>(2 * s + 4);
                uint32_t sc = (eff_w * r) >> 12;
                kt_scale[ord][s] = (sc == 0) ? 1u : sc;
            }
        }
    }

    std::vector<uint8_t> hist_buf;
    bool initialized_once = false;

    void init_tables(uint64_t total_bases, uint32_t sample_mask, bool& use_o11, bool fast_mode) {
        if (initialized_once) {
            o2.fill(Count4{});
            for (auto& row : pos_o2) row.fill(Count4{});
            std::fill(o5.begin(), o5.end(), Count4{});
            std::fill(o8.begin(), o8.end(), Count4{});
            for (auto& m : is_ext_bm) m = BitModel{};
            ext_byte_model = BitTreeModel<8>{};
            for (auto& m : is_N_bm) m = BitModel{};
            for (auto& m : use_anchor_bm) m = BitModel{};
            for (auto& m : slot_bm) m = BitModel{};
            for (auto& m : strobe_slot_bm) m = BitModel{};
            for (auto& m : anchor_match_bm) m = BitModel{};
            for (auto& m : sub_model) m = Model3{};
            for (auto& m : err_type_model) m = Model3{};
        }
        initialized_once = true;
        use_o11 = (!fast_mode && total_bases >= 500000);
        if (use_o11) {
            o11.resize(1u << 22);
            std::fill(o11.begin(), o11.end(), Count4{});
        }
        uint64_t est_inserts = total_bases / (sample_mask + 1) + 4096;
        uint64_t target_buckets = est_inserts / 3;
        uint32_t max_bits = fast_mode ? 19u : 20u;
        uint32_t bits = 16;
        while ((1ULL << bits) < target_buckets && bits < max_bits) ++bits;
        htab.resize(1u << bits);
        std::fill(htab.begin(), htab.end(), CompactBucket{});
        hash_mask = (1u << bits) - 1u;
    }

    void init_strobe_table(uint64_t total_bases) {
        uint64_t est_inserts = total_bases / 4 + 4096;
        uint64_t target_buckets = est_inserts / 3;
        uint32_t bits = 16;
        while ((1ULL << bits) < target_buckets && bits < 19u) ++bits;
        strobe_htab.resize(1u << bits);
        std::fill(strobe_htab.begin(), strobe_htab.end(), CompactBucket{});
        strobe_mask = (1u << bits) - 1u;
    }

    inline void insert_strobe_htab(uint32_t h, uint32_t hist_pos, uint32_t is_rc,
                                   const uint8_t* hptr = nullptr, size_t hcap = 0) {
        auto& bkt = strobe_htab[h & strobe_mask];
        uint16_t tg = static_cast<uint16_t>(h >> 16);
        insert_bucket_known_hit(bkt, tg, hist_pos, is_rc, match_bucket_tags(bkt, tg), hptr, hcap);
    }

    static inline uint32_t hash_kmer(uint32_t kmer) {
        uint32_t x = kmer;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline int pos_bin8(uint32_t pos, uint32_t len) {
        if (pos < 4) return 0;
        if (pos < 16) return 1;
        if (len > 0 && pos + 4 >= len) return 7;
        if (len > 0 && pos + 16 >= len) return 6;
        if (pos < 64) return 2;
        if (pos < 128) return 3;
        if (pos < 256) return 4;
        return 5;
    }

    static bool detect_double_stranded(const uint8_t* raw_data, const std::vector<FastqRecordView>& records) {
        uint64_t checked = 0;
        std::array<uint32_t, 4096> k6{};
        for (const auto& rec : records) {
            const uint8_t* s = raw_data + rec.seq.off;
            uint32_t n = rec.seq.len;
            uint32_t fk = 0;
            int vk = 0;
            for (uint32_t i = 0; i < n; ++i) {
                uint8_t c = BASE_TO_CODE[s[i]];
                if (c < 4) {
                    fk = ((fk << 2) | c) & 4095u;
                    if (++vk >= 6) ++k6[fk];
                } else {
                    vk = 0;
                }
                if (++checked >= 200000) break;
            }
            if (checked >= 200000) break;
        }
        if (checked < 50000) return false;
        auto rc6 = [](uint32_t k) -> uint32_t {
            uint32_t r = 0;
            for (int i = 0; i < 6; ++i) {
                r = (r << 2) | ((k & 3u) ^ 3u);
                k >>= 2;
            }
            return r;
        };
        double num = 0, den1 = 0, den2 = 0;
        for (uint32_t k = 0; k < 4096; ++k) {
            double a = k6[k], b = k6[rc6(k)];
            num += a * b;
            den1 += a * a;
            den2 += b * b;
        }
        double cos_sim = (den1 > 0 && den2 > 0) ? (num / std::sqrt(den1 * den2)) : 0.0;
        return cos_sim > 0.96;
    }

    template <bool USE_O11>
    inline void mix_probs(uint32_t ctx_bases, int valid_k, uint32_t p, uint32_t rlen, uint32_t out_f[4]) const {
#ifdef __SSE4_1__
        __m128i acc = _mm_set1_epi32(16);
        const __m128i vones = _mm_set1_epi32(1);
        auto add_order = [&](const Count4& cnt, int ord) {
            uint32_t v;
            std::memcpy(&v, cnt.c, 4);
            uint32_t s = (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
            uint32_t sc = kt_scale[ord][s]; // 0 when s == 0 -> branchless!
            __m128i vc = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(v)));
            __m128i v2c1 = _mm_or_si128(_mm_slli_epi32(vc, 1), vones);
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(v2c1, _mm_set1_epi32(static_cast<int>(sc))));
        };

        uint32_t c2 = ctx_bases & O2_MASK;
        add_order(o2[c2], 0);
        if (p < 16 && rlen <= 300) {
            add_order(pos_o2[p][c2], 1);
        }
        if (valid_k >= 5)  add_order(o5[ctx_bases & O5_MASK], 2);
        if (valid_k >= 8)  add_order(o8[ctx_bases & O8_MASK], 3);
        if constexpr (USE_O11) {
            if (valid_k >= 11) add_order(o11[ctx_bases & O11_MASK], 4);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_f), acc);
#else
        out_f[0] = 16; out_f[1] = 16; out_f[2] = 16; out_f[3] = 16;
        auto add_order = [&](const Count4& cnt, int ord) {
            uint32_t sc = kt_scale[ord][cnt.sum()];
            out_f[0] += (2u * cnt.c[0] + 1u) * sc;
            out_f[1] += (2u * cnt.c[1] + 1u) * sc;
            out_f[2] += (2u * cnt.c[2] + 1u) * sc;
            out_f[3] += (2u * cnt.c[3] + 1u) * sc;
        };
        uint32_t c2 = ctx_bases & O2_MASK;
        add_order(o2[c2], 0);
        if (p < 16 && rlen <= 300) add_order(pos_o2[p][c2], 1);
        if (valid_k >= 5)  add_order(o5[ctx_bases & O5_MASK], 2);
        if (valid_k >= 8)  add_order(o8[ctx_bases & O8_MASK], 3);
        if constexpr (USE_O11) {
            if (valid_k >= 11) add_order(o11[ctx_bases & O11_MASK], 4);
        }
#endif
    }

    template <bool USE_O11, bool RC_SYM>
    inline void update_markov(uint32_t ctx_bases, uint32_t new_rc_kmer, int valid_k, uint32_t p, uint32_t rlen, int code) {
        uint32_t c2 = ctx_bases & O2_MASK;
        o2[c2].update(code);
        if (p < 16 && rlen <= 300) pos_o2[p][c2].update(code);
        if (valid_k >= 5)  o5[ctx_bases & O5_MASK].update(code);
        if (valid_k >= 8)  o8[ctx_bases & O8_MASK].update(code);
        if constexpr (USE_O11) {
            if (valid_k >= 11) o11[ctx_bases & O11_MASK].update(code);
        }
        if constexpr (RC_SYM) {
            if (valid_k >= 5) {
                uint32_t rc_ctx5 = (new_rc_kmer >> 16) & O5_MASK;
                int rc_b5 = static_cast<int>((new_rc_kmer >> 14) & 3u);
                o5[rc_ctx5].update(rc_b5);
            }
            if (valid_k >= 8) {
                uint32_t rc_ctx8 = (new_rc_kmer >> 10) & O8_MASK;
                int rc_b8 = static_cast<int>((new_rc_kmer >> 8) & 3u);
                o8[rc_ctx8].update(rc_b8);
            }
        }
    }

    inline void update_markov_l1(uint32_t ctx_bases, int valid_k, uint32_t p, uint32_t rlen, int code, Count4* o2_tbl = nullptr) {
        uint32_t c2 = ctx_bases & O2_MASK;
        (o2_tbl ? o2_tbl : o2.data())[c2].update(code);
        if (p < 16 && rlen <= 300) pos_o2[p][c2].update(code);
        if (valid_k >= 5) o5[ctx_bases & O5_MASK].update(code);
    }

    template <bool USE_O11, bool RC_SYM>
    inline void encode_and_update_mixed(RangeEncoder& rc, uint32_t ctx_bases, uint32_t new_rc_kmer, int valid_k, uint32_t p, uint32_t rlen, int code, Count4* o2_tbl = nullptr) {
        Count4& r2 = (o2_tbl ? o2_tbl : o2.data())[ctx_bases & O2_MASK];
        const bool use_pos = (p < 16 && rlen <= 300);
        Count4* rpos = use_pos ? &pos_o2[p][ctx_bases & O2_MASK] : nullptr;
        Count4* r5 = (valid_k >= 5) ? &o5[ctx_bases & O5_MASK] : nullptr;
        Count4* r8 = (valid_k >= 8) ? &o8[ctx_bases & O8_MASK] : nullptr;
        Count4* r11 = nullptr;
        if constexpr (USE_O11) {
            if (valid_k >= 11) r11 = &o11[ctx_bases & O11_MASK];
        }

        uint32_t f[4];
        uint32_t s2 = 0, spos = 0, s5 = 0, s8 = 0, s11 = 0;
#ifdef __SSE4_1__
        __m128i acc = _mm_set1_epi32(16);
        const __m128i vones = _mm_set1_epi32(1);
        auto add_order = [&](const Count4& cnt, int ord) -> uint32_t {
            uint32_t v;
            std::memcpy(&v, cnt.c, 4);
            uint32_t s = (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
            uint32_t sc = kt_scale[ord][s];
            __m128i vc = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(v)));
            __m128i v2c1 = _mm_or_si128(_mm_slli_epi32(vc, 1), vones);
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(v2c1, _mm_set1_epi32(static_cast<int>(sc))));
            return s;
        };
        s2 = add_order(r2, 0);
        if (rpos) spos = add_order(*rpos, 1);
        if (r5)   s5 = add_order(*r5, 2);
        if (r8)   s8 = add_order(*r8, 3);
        if constexpr (USE_O11) { if (r11) s11 = add_order(*r11, 4); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(f), acc);
#else
        mix_probs<USE_O11>(ctx_bases, valid_k, p, rlen, f);
        s2 = r2.sum();
        if (rpos) spos = rpos->sum();
        if (r5)   s5 = r5->sum();
        if (r8)   s8 = r8->sum();
        if constexpr (USE_O11) { if (r11) s11 = r11->sum(); }
#endif
        uint32_t total = f[0] + f[1] + f[2] + f[3];
        uint32_t cum = 0;
        if (code == 1) cum = f[0];
        else if (code == 2) cum = f[0] + f[1];
        else if (code == 3) cum = f[0] + f[1] + f[2];
        rc.encode_freq(cum, f[code], total);

        r2.update_known_sum(code, s2);
        if (rpos) rpos->update_known_sum(code, spos);
        if (r5)   r5->update_known_sum(code, s5);
        if (r8)   r8->update_known_sum(code, s8);
        if constexpr (USE_O11) { if (r11) r11->update_known_sum(code, s11); }
        if constexpr (RC_SYM) {
            if (valid_k >= 5) {
                o5[(new_rc_kmer >> 16) & O5_MASK].update(static_cast<int>((new_rc_kmer >> 14) & 3u));
            }
            if (valid_k >= 8) {
                o8[(new_rc_kmer >> 10) & O8_MASK].update(static_cast<int>((new_rc_kmer >> 8) & 3u));
            }
        }
    }

    template <bool USE_O11, bool RC_SYM>
    inline uint8_t decode_and_update_mixed(RangeDecoder& rc, uint32_t ctx_bases, uint32_t rc_kmer, int valid_k, uint32_t p, uint32_t rlen, Count4* o2_tbl = nullptr) {
        Count4& r2 = (o2_tbl ? o2_tbl : o2.data())[ctx_bases & O2_MASK];
        const bool use_pos = (p < 16 && rlen <= 300);
        Count4* rpos = use_pos ? &pos_o2[p][ctx_bases & O2_MASK] : nullptr;
        Count4* r5 = (valid_k >= 5) ? &o5[ctx_bases & O5_MASK] : nullptr;
        Count4* r8 = (valid_k >= 8) ? &o8[ctx_bases & O8_MASK] : nullptr;
        Count4* r11 = nullptr;
        if constexpr (USE_O11) {
            if (valid_k >= 11) r11 = &o11[ctx_bases & O11_MASK];
        }

        uint32_t f[4];
        uint32_t s2 = 0, spos = 0, s5 = 0, s8 = 0, s11 = 0;
#ifdef __SSE4_1__
        __m128i acc = _mm_set1_epi32(16);
        const __m128i vones = _mm_set1_epi32(1);
        auto add_order = [&](const Count4& cnt, int ord) -> uint32_t {
            uint32_t v;
            std::memcpy(&v, cnt.c, 4);
            uint32_t s = (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
            uint32_t sc = kt_scale[ord][s];
            __m128i vc = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(v)));
            __m128i v2c1 = _mm_or_si128(_mm_slli_epi32(vc, 1), vones);
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(v2c1, _mm_set1_epi32(static_cast<int>(sc))));
            return s;
        };
        s2 = add_order(r2, 0);
        if (rpos) spos = add_order(*rpos, 1);
        if (r5)   s5 = add_order(*r5, 2);
        if (r8)   s8 = add_order(*r8, 3);
        if constexpr (USE_O11) { if (r11) s11 = add_order(*r11, 4); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(f), acc);
#else
        mix_probs<USE_O11>(ctx_bases, valid_k, p, rlen, f);
        s2 = r2.sum();
        if (rpos) spos = rpos->sum();
        if (r5)   s5 = r5->sum();
        if (r8)   s8 = r8->sum();
        if constexpr (USE_O11) { if (r11) s11 = r11->sum(); }
#endif
        uint32_t f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
        uint32_t r = rc.scale_range(f0 + f1 + f2 + f3);
        uint32_t code_val = rc.code;
        int sym;
        uint32_t cum;
        if (code_val < f0 * r) {
            sym = 0; cum = 0;
        } else {
            uint32_t s01 = f0 + f1;
            if (code_val < s01 * r) {
                sym = 1; cum = f0;
            } else {
                uint32_t s012 = s01 + f2;
                if (code_val < s012 * r) { sym = 2; cum = s01; }
                else                     { sym = 3; cum = s012; }
            }
        }
        rc.update_freq(cum, f[sym]);

        r2.update_known_sum(sym, s2);
        if (rpos) rpos->update_known_sum(sym, spos);
        if (r5)   r5->update_known_sum(sym, s5);
        if (r8)   r8->update_known_sum(sym, s8);
        if constexpr (USE_O11) { if (r11) r11->update_known_sum(sym, s11); }
        if constexpr (RC_SYM) {
            uint32_t new_rc_kmer = (rc_kmer >> 2) | (static_cast<uint32_t>(sym ^ 3u) << (2 * (K - 1)));
            if (valid_k >= 5) {
                o5[(new_rc_kmer >> 16) & O5_MASK].update(static_cast<int>((new_rc_kmer >> 14) & 3u));
            }
            if (valid_k >= 8) {
                o8[(new_rc_kmer >> 10) & O8_MASK].update(static_cast<int>((new_rc_kmer >> 8) & 3u));
            }
        }
        return static_cast<uint8_t>(sym);
    }

    // 3-instruction SSE2 tag match returning 10-bit hit mask (bits 2*s, 2*s+1 for each matching valid slot s)
    static inline uint32_t match_bucket_tags(const CompactBucket& bkt, uint16_t tg) {
#ifdef __SSE2__
        __m128i vtags = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bkt.tag));
        __m128i vtg = _mm_set1_epi16(static_cast<short>(tg));
        uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi16(vtags, vtg)));
        return eq & VM_TO_MASK16[bkt.valid_mask];
#else
        uint32_t hit = 0;
        uint8_t vm = bkt.valid_mask;
        for (int s = 0; s < CompactBucket::SLOTS; ++s) {
            if ((vm & (1u << s)) && bkt.tag[s] == tg) hit |= (3u << (2 * s));
        }
        return hit;
#endif
    }

    // Fast SIMD-shift bucket insert when tag match mask `hit` is already known!
    static inline void insert_bucket_known_hit(
        CompactBucket& bkt, uint16_t tg, uint32_t hist_pos, uint32_t is_rc, uint32_t hit,
        const uint8_t* hptr = nullptr, size_t hcap = 0)
    {
        uint8_t vm = bkt.valid_mask;
        uint32_t ps = (hist_pos << 1) | is_rc;
        if (__builtin_expect(hit == 0, 1)) {
            // Fast path (90%+ of inserts): no existing copy -> single 64-bit + 128-bit shift!
            uint64_t t03;
            std::memcpy(&t03, bkt.tag, 8);
            std::memcpy(bkt.tag + 1, &t03, 8);
#ifdef __SSE2__
            __m128i p03 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bkt.ps));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(bkt.ps + 1), p03);
#else
            std::memmove(bkt.ps + 1, bkt.ps, 16);
#endif
            bkt.tag[0] = tg;
            bkt.ps[0] = ps;
            bkt.valid_mask = static_cast<uint8_t>(((vm << 1) | 1u) & 0x1Fu);
            return;
        }
        if ((hit & 1u) && static_cast<uint32_t>(hist_pos - (bkt.ps[0] >> 1)) <= 4u) {
            return;
        }
        int first = __builtin_ctz(hit) >> 1;
        // In interleaved mode, if the newest copy of this k-mer is still in-flight (tail not yet written),
        // overwrite it in-place rather than evicting a completed read in found2!
        if (hptr != nullptr) {
            uint32_t fp = bkt.ps[first] >> 1;
            if (fp + 3 < hcap && hptr[fp + 3] >= 4) {
                bkt.ps[first] = ps;
                return;
            }
        }
        uint32_t h2 = hit & ~(3u << (2 * first));
        int found2 = (h2 != 0) ? (__builtin_ctz(h2) >> 1) : -1;
        int evict = (found2 >= 0) ? found2 : (CompactBucket::SLOTS - 1);
        for (int i = evict; i > 0; --i) {
            bkt.tag[i] = bkt.tag[i - 1];
            bkt.ps[i] = bkt.ps[i - 1];
        }
        bkt.tag[0] = tg;
        bkt.ps[0] = ps;
        if (found2 < 0) {
            bkt.valid_mask = static_cast<uint8_t>(((vm << 1) | 1u) & 0x1Fu);
        }
    }

    // Smart 5-slot bucket insert: max 2 copies of the same canonical k-mer per bucket!
    inline void insert_htab(uint32_t h, uint32_t hist_pos, uint32_t is_rc,
                            const uint8_t* hptr = nullptr, size_t hcap = 0) {
        auto& bkt = htab[h & hash_mask];
        uint16_t tg = static_cast<uint16_t>(h >> 16);
        insert_bucket_known_hit(bkt, tg, hist_pos, is_rc, match_bucket_tags(bkt, tg), hptr, hcap);
    }

    static inline int score_exact_codes(
        const uint8_t* codes, uint32_t p, uint32_t rlen,
        const uint8_t* hptr, size_t hlen, int64_t rpos, int rdir, int rxor,
        int lookahead)
    {
        int matches = 0;
        int checked = 0;
        int64_t hp = rpos;
        uint32_t limit = std::min<uint32_t>(rlen, p + static_cast<uint32_t>(lookahead));
        for (uint32_t i = p; i < limit; ++i) {
            if (hp <= 0 || hp >= static_cast<int64_t>(hlen)) break;
            uint8_t hb = hptr[hp];
            if (hb >= 4) break;
            uint8_t sb = codes[i];
            if (sb >= 4) break;
            if ((hb ^ rxor) == sb) ++matches;
            ++checked;
            hp += rdir;
        }
        if (checked < 4) return -1;
        if (matches * 4 < checked * 3) return -1;
        return matches * 16 - (checked - matches) * 24;
    }

    static inline int score_long_candidate_codes(
        const uint8_t* codes, uint32_t p, uint32_t rlen,
        const uint8_t* hptr, size_t hlen, int64_t rpos, int rdir, int rxor)
    {
        int best = score_exact_codes(codes, p, rlen, hptr, hlen, rpos, rdir, rxor, 14);
        if (best >= 120) return best;
        int sc8 = score_exact_codes(codes, p, rlen, hptr, hlen, rpos, rdir, rxor, 8);
        if (sc8 > best) best = sc8;
        if (best <= 0 && p + 10 < rlen) {
            int sc_d = score_exact_codes(codes, p + 2, rlen, hptr, hlen, rpos + 3 * rdir, rdir, rxor, 10);
            int sc_i = score_exact_codes(codes, p + 3, rlen, hptr, hlen, rpos + 2 * rdir, rdir, rxor, 10);
            int m = std::max(sc_d, sc_i);
            if (m >= 100) best = m - 32;
        }
        return best;
    }

    template <bool HAS_N, bool HAS_EXT, bool USE_O11, bool RC_SYM>
    void encode_block_impl(
        RangeEncoder& rc,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        uint64_t total_bases,
        uint32_t sample_mask)
    {
        hist_buf.resize(total_bases + records.size() + 32);
        uint8_t* const hptr = hist_buf.data();
        size_t hlen = 0;
        hptr[hlen++] = 4;

        std::vector<uint8_t> code_buf;
        constexpr uint32_t PF_DIST = 8;

        for (const auto& rec : records) {
            const uint8_t* seq = raw_data + rec.seq.off;
            const uint32_t rlen = rec.seq.len;
            const bool long_read = (rlen >= 300);
            const size_t cur_read_start = hlen;

            code_buf.resize(rlen);
            uint8_t* codes = code_buf.data();
            for (uint32_t i = 0; i < rlen; ++i) codes[i] = BASE_TO_CODE[seq[i]];

            uint32_t fwd_kmer = 0;
            uint32_t rc_kmer = 0;
            int valid_k = 0;
            uint32_t ctx_bases = 0;
            int prev_was_N = 0;
            int prev_was_ext = 0;

            // Shadow look-ahead k-mer state for PF_DIST-ahead prefetching!
            uint32_t pf_fwd = 0;
            uint32_t pf_rc = 0;
            uint32_t pf_ctx = 0;
            int pf_vk = 0;
            uint32_t warm = std::min<uint32_t>(rlen, PF_DIST);
            for (uint32_t q = 0; q < warm; ++q) {
                uint8_t c = codes[q];
                if (c < 4) {
                    pf_ctx = (pf_ctx << 2) | c;
                    pf_fwd = ((pf_fwd << 2) | c) & KMER_MASK;
                    pf_rc = (pf_rc >> 2) | (static_cast<uint32_t>(c ^ 3u) << (2 * (K - 1)));
                    ++pf_vk;
                } else {
                    pf_vk = 0;
                }
            }

            bool active = false;
            int64_t ref_pos = 0;
            int ref_dir = 1;
            int ref_xor = 0;
            int streak = 0;
            uint32_t err_win = 0;

            uint32_t cur_h = 0;
            uint32_t cur_ins_pos = 0;
            uint32_t cur_is_rc_val = 0;
            bool cur_h_valid = false;
            bool pending_insert = false;

            auto flush_pending = [&]() {
                if (pending_insert) {
                    insert_htab(cur_h, cur_ins_pos, cur_is_rc_val);
                    pending_insert = false;
                }
            };

            for (uint32_t p = 0; p < rlen; ++p) {
                // Advance 8-base look-ahead shadow state & prefetch o11 + htab while unanchored!
                uint32_t pf_p = p + PF_DIST;
                if (pf_p < rlen) {
                    uint8_t fc = codes[pf_p];
                    if (__builtin_expect(fc < 4, 1)) {
                        if (!active) {
                            if constexpr (USE_O11) {
                                if (pf_vk >= 11) __builtin_prefetch(&o11[pf_ctx & O11_MASK], 1, 1);
                            }
                        }
                        pf_ctx = (pf_ctx << 2) | fc;
                        pf_fwd = ((pf_fwd << 2) | fc) & KMER_MASK;
                        pf_rc = (pf_rc >> 2) | (static_cast<uint32_t>(fc ^ 3u) << (2 * (K - 1)));
                        ++pf_vk;
                        if (!active && pf_vk >= K) {
                            uint32_t pfc = (pf_fwd <= pf_rc) ? pf_fwd : pf_rc;
                            uint32_t pfh = hash_kmer(pfc);
                            if ((pfh & sample_mask) == 0) {
                                __builtin_prefetch(&htab[pfh & hash_mask], 1, 1);
                            }
                        }
                    } else {
                        pf_vk = 0;
                    }
                }

                uint8_t code = codes[p];

                if constexpr (HAS_EXT) {
                    int is_e = (code == 5) ? 1 : 0;
                    is_ext_bm[prev_was_ext].encode(rc, is_e, 5);
                    prev_was_ext = is_e;
                    if (__builtin_expect(is_e != 0, 0)) {
                        flush_pending();
                        ext_byte_model.encode(rc, seq[p], 5);
                        hptr[hlen++] = 4;
                        valid_k = 0; active = false; prev_was_N = 0; cur_h_valid = false;
                        continue;
                    }
                }

                if constexpr (HAS_N) {
                    int is_n = (code == 4) ? 1 : 0;
                    int nctx = (prev_was_N << 3) | pos_bin8(p, rlen);
                    is_N_bm[nctx].encode(rc, is_n, 5);
                    prev_was_N = is_n;
                    if (__builtin_expect(is_n != 0, 0)) {
                        flush_pending();
                        hptr[hlen++] = 4;
                        valid_k = 0; active = false; cur_h_valid = false;
                        continue;
                    }
                }

                if (active) {
                    if (__builtin_expect(ref_pos <= 0 || ref_pos >= static_cast<int64_t>(hlen) || hptr[ref_pos] >= 4, 0)) {
                        active = false;
                    }
                }

                if (!active && cur_h_valid && p + 4 <= rlen) {
                    if ((cur_h & sample_mask) == 0) {
                        auto& bkt = htab[cur_h & hash_mask];
                        uint16_t tg = static_cast<uint16_t>(cur_h >> 16);
                        uint32_t orig_hit = match_bucket_tags(bkt, tg);
                        uint32_t hit = orig_hit;

                        if (hit != 0) {
                            int64_t c_pos[CompactBucket::SLOTS];
                            int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                            int ncand = 0;
                            size_t hsz = hlen;

                            while (hit != 0) {
                                int s = __builtin_ctz(hit) >> 1;
                                hit &= ~(3u << (2 * s));
                                uint32_t stored_p = bkt.ps[s] >> 1;
                                uint32_t stored_rc = bkt.ps[s] & 1u;
                                if (stored_p < cur_read_start || stored_p + 32 < hsz) {
                                    int64_t rp;
                                    int rd, rx;
                                    if (stored_rc == cur_is_rc_val) {
                                        rp = static_cast<int64_t>(stored_p);
                                        rd = 1; rx = 0;
                                    } else {
                                        rp = static_cast<int64_t>(stored_p) - K - 1;
                                        rd = -1; rx = 3;
                                    }
                                    int64_t rp3 = rp + 3 * rd;
                                    if (rp > 0 && rp < static_cast<int64_t>(hsz) &&
                                        rp3 > 0 && rp3 < static_cast<int64_t>(hsz) &&
                                        hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                        c_pos[ncand] = rp;
                                        c_dir[ncand] = rd;
                                        c_xor[ncand] = rx;
                                        ++ncand;
                                    }
                                }
                            }

                            if (ncand > 0) {
                                int best = -1;
                                int best_score = 0;
                                for (int ci = 0; ci < ncand; ++ci) {
                                    int sc = long_read
                                        ? score_long_candidate_codes(codes, p, rlen, hptr, hlen, c_pos[ci], c_dir[ci], c_xor[ci])
                                        : score_exact_codes(codes, p, rlen, hptr, hlen, c_pos[ci], c_dir[ci], c_xor[ci], 16);
                                    if (sc > best_score) {
                                        best_score = sc;
                                        best = ci;
                                    }
                                }
                                int uctx = (ncand - 1) + (long_read ? 5 : 0);
                                if (best >= 0) {
                                    use_anchor_bm[uctx].encode(rc, 1, 5);
                                    for (int ci = 0; ci < ncand - 1; ++ci) {
                                        int is_this = (best == ci) ? 1 : 0;
                                        slot_bm[ci + (long_read ? 4 : 0)].encode(rc, is_this, 5);
                                        if (is_this) break;
                                    }
                                    active = true;
                                    ref_pos = c_pos[best];
                                    ref_dir = c_dir[best];
                                    ref_xor = c_xor[best];
                                    streak = 0;
                                    err_win = 0;
                                } else {
                                    use_anchor_bm[uctx].encode(rc, 0, 5);
                                }
                            }
                        }
                        if (pending_insert) {
                            insert_bucket_known_hit(bkt, tg, cur_ins_pos, cur_is_rc_val, orig_hit);
                            pending_insert = false;
                        }
                    }
                }
                flush_pending();

                uint32_t new_rc_kmer = (rc_kmer >> 2) | (static_cast<uint32_t>(code ^ 3u) << (2 * (K - 1)));
                uint32_t new_ctx = (ctx_bases << 2) | code;
                uint32_t new_fwd = ((fwd_kmer << 2) | code) & KMER_MASK;

                bool anchor_matched = false;
                if (active) {
                    uint8_t pred = hptr[ref_pos] ^ static_cast<uint8_t>(ref_xor);
                    int ecnt = __builtin_popcount(err_win);
                    int mctx = (std::min(streak, 7) << 3) | std::min(ecnt, 7);
                    int is_match = (code == pred) ? 1 : 0;
                    anchor_match_bm[mctx].encode(rc, is_match, 5);

                    if (__builtin_expect(is_match != 0, 1)) {
                        anchor_matched = true;
                        streak = std::min(streak + 1, 63);
                        err_win = (err_win << 1) & (long_read ? 0x3FFu : 0xFFu);
                        ref_pos += ref_dir;
                    } else {
                        int err_type = 0;
                        if (long_read) {
                            bool can_del = false;
                            int64_t del_p = ref_pos + ref_dir;
                            if (del_p > 0 && del_p < static_cast<int64_t>(hlen) && hptr[del_p] < 4) {
                                uint8_t del_b = hptr[del_p] ^ static_cast<uint8_t>(ref_xor);
                                if (del_b == code) {
                                    int sc_del = score_exact_codes(codes, p + 1, rlen, hptr, hlen, del_p + ref_dir, ref_dir, ref_xor, 6);
                                    int sc_sub = score_exact_codes(codes, p + 1, rlen, hptr, hlen, ref_pos + ref_dir, ref_dir, ref_xor, 6);
                                    if (sc_del > sc_sub && sc_del > 0) can_del = true;
                                }
                            }
                            bool can_ins = false;
                            if (!can_del) {
                                int sc_ins = score_exact_codes(codes, p + 1, rlen, hptr, hlen, ref_pos, ref_dir, ref_xor, 6);
                                int sc_sub = score_exact_codes(codes, p + 1, rlen, hptr, hlen, ref_pos + ref_dir, ref_dir, ref_xor, 6);
                                if (sc_ins > sc_sub && sc_ins > 0) can_ins = true;
                            }
                            if (can_del) err_type = 1;
                            else if (can_ins) err_type = 2;
                            err_type_model[std::min(ecnt, 3)].encode(rc, err_type);
                        }

                        if (err_type == 1) {
                            ref_pos += 2 * ref_dir;
                        } else {
                            int sub_idx = code - (code > pred ? 1 : 0);
                            int sctx = (pred << 2) | (ctx_bases & 3u);
                            sub_model[sctx].encode(rc, sub_idx);
                            if (err_type == 0) ref_pos += ref_dir;
                        }
                        streak = 0;
                        err_win = ((err_win << 1) | 1u) & (long_read ? 0x3FFu : 0xFFu);
                        int max_err = long_read ? 5 : 4;
                        if (__builtin_popcount(err_win) >= max_err) active = false;
                    }
                    update_markov_l1(ctx_bases, valid_k, p, rlen, code);
                } else {
                    encode_and_update_mixed<USE_O11, RC_SYM>(rc, ctx_bases, new_rc_kmer, valid_k, p, rlen, code);
                }

                hptr[hlen++] = code;
                ctx_bases = new_ctx;
                fwd_kmer = new_fwd;
                rc_kmer = new_rc_kmer;
                ++valid_k;

                bool next_active = active && (ref_pos > 0 && ref_pos < static_cast<int64_t>(hlen) && hptr[ref_pos] < 4);
                if (next_active) {
                    int64_t pf_rp = ref_pos + 32 * ref_dir;
                    if (pf_rp > 0 && pf_rp < static_cast<int64_t>(hlen)) {
                        __builtin_prefetch(&hptr[pf_rp], 0, 1);
                    }
                }
                if (valid_k >= K && (!next_active || !anchor_matched)) {
                    uint32_t canon = (fwd_kmer <= rc_kmer) ? fwd_kmer : rc_kmer;
                    cur_h = hash_kmer(canon);
                    cur_is_rc_val = (rc_kmer < fwd_kmer) ? 1u : 0u;
                    cur_ins_pos = static_cast<uint32_t>(hlen);
                    cur_h_valid = true;
                    pending_insert = (!anchor_matched && (cur_h & sample_mask) == 0);
                } else {
                    cur_h_valid = false;
                    pending_insert = false;
                }
            }
            flush_pending();
            hptr[hlen++] = 4;
        }
    }

    void encode_block(
        RangeEncoder& rc,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        uint64_t total_bases,
        uint8_t& out_dna_flags,
        std::vector<uint8_t>& out_mismatch_flags,
        bool fast_mode = false)
    {
        bool has_N = false;
        bool has_ext = false;
        for (const auto& rec : records) {
            const uint8_t* s = raw_data + rec.seq.off;
            uint32_t n = rec.seq.len;
            for (uint32_t i = 0; i < n; ++i) {
                uint8_t c = BASE_TO_CODE[s[i]];
                if (c == 4) has_N = true;
                else if (c == 5) { has_ext = true; break; }
            }
            if (has_ext && has_N) break;
        }
        bool rc_sym = detect_double_stranded(raw_data, records);
        out_dna_flags = (has_N ? 1u : 0u) | (has_ext ? 2u : 0u) | (rc_sym ? 4u : 0u) | (fast_mode ? 8u : 0u);

        uint64_t avg_len = records.empty() ? 0 : (total_bases / records.size());
        uint32_t sample_mask = fast_mode ? ((avg_len >= 300) ? 3u : 1u)
                                         : ((avg_len >= 300) ? 1u : 0u);
        bool use_o11 = false;
        init_tables(total_bases, sample_mask, use_o11, fast_mode);
        out_mismatch_flags.clear();

        auto dispatch_o11_rc = [&](auto has_n_tag, auto has_ext_tag) {
            constexpr bool HN = decltype(has_n_tag)::value;
            constexpr bool HE = decltype(has_ext_tag)::value;
            if (use_o11) {
                if (rc_sym) encode_block_impl<HN, HE, true, true>(rc, raw_data, records, total_bases, sample_mask);
                else        encode_block_impl<HN, HE, true, false>(rc, raw_data, records, total_bases, sample_mask);
            } else {
                if (rc_sym) encode_block_impl<HN, HE, false, true>(rc, raw_data, records, total_bases, sample_mask);
                else        encode_block_impl<HN, HE, false, false>(rc, raw_data, records, total_bases, sample_mask);
            }
        };

        if (!has_ext) {
            if (has_N) dispatch_o11_rc(std::true_type{}, std::false_type{});
            else       dispatch_o11_rc(std::false_type{}, std::false_type{});
        } else {
            if (has_N) dispatch_o11_rc(std::true_type{}, std::true_type{});
            else       dispatch_o11_rc(std::false_type{}, std::true_type{});
        }
    }

    template <bool HAS_N, bool HAS_EXT, bool USE_O11, bool RC_SYM>
    void decode_block_impl(
        RangeDecoder& rc,
        const std::vector<uint32_t>& lengths,
        uint64_t total_bases,
        uint32_t sample_mask,
        uint32_t pub_step,
        std::vector<uint8_t>& out_seqs,
        std::atomic<uint32_t>* reads_done_ptr)
    {
        hist_buf.resize(total_bases + lengths.size() + 32);
        uint8_t* const hptr = hist_buf.data();
        size_t hlen = 0;
        hptr[hlen++] = 4;

        uint8_t* const out_ptr = out_seqs.data();
        uint64_t g_base = 0;
        const uint32_t nreads = static_cast<uint32_t>(lengths.size());

        for (uint32_t ri = 0; ri < nreads; ++ri) {
            const uint32_t rlen = lengths[ri];
            const bool long_read = (rlen >= 300);
            const size_t cur_read_start = hlen;

            uint32_t fwd_kmer = 0;
            uint32_t rc_kmer = 0;
            int valid_k = 0;
            uint32_t ctx_bases = 0;
            int prev_was_N = 0;
            int prev_was_ext = 0;

            bool active = false;
            int64_t ref_pos = 0;
            int ref_dir = 1;
            int ref_xor = 0;
            int streak = 0;
            uint32_t err_win = 0;

            uint32_t cur_h = 0;
            uint32_t cur_ins_pos = 0;
            uint32_t cur_is_rc_val = 0;
            bool cur_h_valid = false;
            bool pending_insert = false;

            auto flush_pending = [&]() {
                if (pending_insert) {
                    insert_htab(cur_h, cur_ins_pos, cur_is_rc_val);
                    pending_insert = false;
                }
            };

            for (uint32_t p = 0; p < rlen; ++p, ++g_base) {
                if constexpr (HAS_EXT) {
                    int is_e = is_ext_bm[prev_was_ext].decode(rc, 5);
                    prev_was_ext = is_e;
                    if (__builtin_expect(is_e != 0, 0)) {
                        flush_pending();
                        out_ptr[g_base] = static_cast<uint8_t>(ext_byte_model.decode(rc, 5));
                        hptr[hlen++] = 4;
                        valid_k = 0; active = false; prev_was_N = 0; cur_h_valid = false;
                        continue;
                    }
                }

                if constexpr (HAS_N) {
                    int nctx = (prev_was_N << 3) | pos_bin8(p, rlen);
                    int is_n = is_N_bm[nctx].decode(rc, 5);
                    prev_was_N = is_n;
                    if (__builtin_expect(is_n != 0, 0)) {
                        flush_pending();
                        out_ptr[g_base] = 'N';
                        hptr[hlen++] = 4;
                        valid_k = 0; active = false; cur_h_valid = false;
                        continue;
                    }
                }

                if (active) {
                    if (__builtin_expect(ref_pos <= 0 || ref_pos >= static_cast<int64_t>(hlen) || hptr[ref_pos] >= 4, 0)) {
                        active = false;
                    }
                }

                if (!active && cur_h_valid && p + 4 <= rlen) {
                    if ((cur_h & sample_mask) == 0) {
                        auto& bkt = htab[cur_h & hash_mask];
                        uint16_t tg = static_cast<uint16_t>(cur_h >> 16);
                        uint32_t orig_hit = match_bucket_tags(bkt, tg);
                        uint32_t hit = orig_hit;

                        if (hit != 0) {
                            int64_t c_pos[CompactBucket::SLOTS];
                            int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                            int ncand = 0;
                            size_t hsz = hlen;

                            while (hit != 0) {
                                int s = __builtin_ctz(hit) >> 1;
                                hit &= ~(3u << (2 * s));
                                uint32_t stored_p = bkt.ps[s] >> 1;
                                uint32_t stored_rc = bkt.ps[s] & 1u;
                                if (stored_p < cur_read_start || stored_p + 32 < hsz) {
                                    int64_t rp;
                                    int rd, rx;
                                    if (stored_rc == cur_is_rc_val) {
                                        rp = static_cast<int64_t>(stored_p);
                                        rd = 1; rx = 0;
                                    } else {
                                        rp = static_cast<int64_t>(stored_p) - K - 1;
                                        rd = -1; rx = 3;
                                    }
                                    int64_t rp3 = rp + 3 * rd;
                                    if (rp > 0 && rp < static_cast<int64_t>(hsz) &&
                                        rp3 > 0 && rp3 < static_cast<int64_t>(hsz) &&
                                        hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                        c_pos[ncand] = rp;
                                        c_dir[ncand] = rd;
                                        c_xor[ncand] = rx;
                                        ++ncand;
                                    }
                                }
                            }

                            if (ncand > 0) {
                                int uctx = (ncand - 1) + (long_read ? 5 : 0);
                                if (use_anchor_bm[uctx].decode(rc, 5)) {
                                    int chosen = ncand - 1;
                                    for (int ci = 0; ci < ncand - 1; ++ci) {
                                        if (slot_bm[ci + (long_read ? 4 : 0)].decode(rc, 5)) {
                                            chosen = ci;
                                            break;
                                        }
                                    }
                                    active = true;
                                    ref_pos = c_pos[chosen];
                                    ref_dir = c_dir[chosen];
                                    ref_xor = c_xor[chosen];
                                    streak = 0;
                                    err_win = 0;
                                }
                            }
                        }
                        if (pending_insert) {
                            insert_bucket_known_hit(bkt, tg, cur_ins_pos, cur_is_rc_val, orig_hit);
                            pending_insert = false;
                        }
                    }
                }
                flush_pending();

                bool anchor_matched = false;
                uint8_t code = 0;
                if (active) {
                    uint8_t pred = hptr[ref_pos] ^ static_cast<uint8_t>(ref_xor);
                    int ecnt = __builtin_popcount(err_win);
                    int mctx = (std::min(streak, 7) << 3) | std::min(ecnt, 7);
                    int is_match = anchor_match_bm[mctx].decode(rc, 5);

                    if (__builtin_expect(is_match != 0, 1)) {
                        anchor_matched = true;
                        code = pred;
                        streak = std::min(streak + 1, 63);
                        err_win = (err_win << 1) & (long_read ? 0x3FFu : 0xFFu);
                        ref_pos += ref_dir;
                    } else {
                        int err_type = 0;
                        if (long_read) {
                            err_type = err_type_model[std::min(ecnt, 3)].decode(rc);
                        }
                        if (err_type == 1) {
                            code = hptr[ref_pos + ref_dir] ^ static_cast<uint8_t>(ref_xor);
                            ref_pos += 2 * ref_dir;
                        } else {
                            int sctx = (pred << 2) | (ctx_bases & 3u);
                            int sub_idx = sub_model[sctx].decode(rc);
                            code = static_cast<uint8_t>(sub_idx + (sub_idx >= pred ? 1 : 0));
                            if (err_type == 0) ref_pos += ref_dir;
                        }
                        streak = 0;
                        err_win = ((err_win << 1) | 1u) & (long_read ? 0x3FFu : 0xFFu);
                        int max_err = long_read ? 5 : 4;
                        if (__builtin_popcount(err_win) >= max_err) active = false;
                    }
                    update_markov_l1(ctx_bases, valid_k, p, rlen, code);
                } else {
                    code = decode_and_update_mixed<USE_O11, RC_SYM>(rc, ctx_bases, rc_kmer, valid_k, p, rlen);
                }

                uint32_t new_rc_kmer = (rc_kmer >> 2) | (static_cast<uint32_t>(code ^ 3u) << (2 * (K - 1)));
                uint32_t new_ctx = (ctx_bases << 2) | code;
                uint32_t new_fwd = ((fwd_kmer << 2) | code) & KMER_MASK;

                if constexpr (USE_O11) {
                    if (!active && valid_k >= 10) {
                        __builtin_prefetch(&o11[new_ctx & O11_MASK], 1, 1);
                    }
                }

                out_ptr[g_base] = CODE_TO_BASE[code];
                hptr[hlen++] = code;
                ctx_bases = new_ctx;
                fwd_kmer = new_fwd;
                rc_kmer = new_rc_kmer;
                ++valid_k;

                bool next_active = active && (ref_pos > 0 && ref_pos < static_cast<int64_t>(hlen) && hptr[ref_pos] < 4);
                if (next_active) {
                    int64_t pf_rp = ref_pos + 32 * ref_dir;
                    if (pf_rp > 0 && pf_rp < static_cast<int64_t>(hlen)) {
                        __builtin_prefetch(&hptr[pf_rp], 0, 1);
                    }
                }
                if (valid_k >= K && (!next_active || !anchor_matched)) {
                    uint32_t canon = (fwd_kmer <= rc_kmer) ? fwd_kmer : rc_kmer;
                    cur_h = hash_kmer(canon);
                    cur_is_rc_val = (rc_kmer < fwd_kmer) ? 1u : 0u;
                    cur_ins_pos = static_cast<uint32_t>(hlen);
                    cur_h_valid = true;
                    pending_insert = (!anchor_matched && (cur_h & sample_mask) == 0);
                    if ((!next_active || pending_insert) && (cur_h & sample_mask) == 0) {
                        __builtin_prefetch(&htab[cur_h & hash_mask], 1, 1);
                    }
                } else {
                    cur_h_valid = false;
                    pending_insert = false;
                }
            }
            flush_pending();
            hptr[hlen++] = 4;
            if (reads_done_ptr && ((ri + 1) & (pub_step - 1u)) == 0) {
                reads_done_ptr->store(ri + 1, std::memory_order_release);
            }
        }
        if (reads_done_ptr) {
            reads_done_ptr->store(nreads, std::memory_order_release);
        }
    }

    void decode_block(
        RangeDecoder& rc,
        const std::vector<uint32_t>& lengths,
        uint64_t total_bases,
        uint8_t dna_flags,
        std::vector<uint8_t>& out_seqs,
        std::vector<uint8_t>& out_mismatch_flags,
        std::atomic<uint32_t>* reads_done_ptr = nullptr)
    {
        const bool has_N = (dna_flags & 1u) != 0;
        const bool has_ext = (dna_flags & 2u) != 0;
        const bool rc_sym = (dna_flags & 4u) != 0;
        const bool fast_mode = (dna_flags & 8u) != 0;

        uint64_t avg_len = lengths.empty() ? 0 : (total_bases / lengths.size());
        uint32_t sample_mask = fast_mode ? ((avg_len >= 300) ? 3u : 1u)
                                         : ((avg_len >= 300) ? 1u : 0u);
        bool use_o11 = false;
        init_tables(total_bases, sample_mask, use_o11, fast_mode);

        if (out_seqs.size() != total_bases) out_seqs.resize(total_bases);
        out_mismatch_flags.clear();
        const uint32_t pub_step = (avg_len >= 300) ? 4u : 64u;

        auto dispatch_o11_rc = [&](auto has_n_tag, auto has_ext_tag) {
            constexpr bool HN = decltype(has_n_tag)::value;
            constexpr bool HE = decltype(has_ext_tag)::value;
            if (use_o11) {
                if (rc_sym) decode_block_impl<HN, HE, true, true>(rc, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
                else        decode_block_impl<HN, HE, true, false>(rc, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
            } else {
                if (rc_sym) decode_block_impl<HN, HE, false, true>(rc, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
                else        decode_block_impl<HN, HE, false, false>(rc, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
            }
        };

        if (!has_ext) {
            if (has_N) dispatch_o11_rc(std::true_type{}, std::false_type{});
            else       dispatch_o11_rc(std::false_type{}, std::false_type{});
        } else {
            if (has_N) dispatch_o11_rc(std::true_type{}, std::true_type{});
            else       dispatch_o11_rc(std::false_type{}, std::true_type{});
        }
    }

#ifndef HELIXZ_DNA_LANES
#define HELIXZ_DNA_LANES 4
#endif
    static constexpr int DEFAULT_MLP_LANES = HELIXZ_DNA_LANES;

    struct alignas(64) DnaLane {
        uint32_t ri = 0;
        uint32_t rlen = 0;
        uint32_t p = 0;
        uint32_t chunk_cur = 0;
        uint32_t chunk_end = 0;
        bool long_read = false;
        bool active_lane = false;

        size_t hist_base = 0;
        const uint8_t* seq = nullptr;
        uint8_t* out_seq = nullptr;

        uint32_t fwd_kmer = 0;
        uint32_t rc_kmer = 0;
        int valid_k = 0;
        uint32_t ctx_bases = 0;
        int prev_was_N = 0;
        int prev_was_ext = 0;

        bool active = false;
        int64_t ref_pos = 0;
        int ref_dir = 1;
        int ref_xor = 0;
        int streak = 0;
        uint32_t err_win = 0;

        uint32_t cur_h = 0;
        uint32_t cur_ins_pos = 0;
        uint32_t cur_is_rc_val = 0;
        bool cur_h_valid = false;
        bool pending_insert = false;

        // Consecutive-syncmer 2-strobe state for long reads (rlen >= 300)
        uint16_t prev_sync_f = 0;
        uint16_t prev_sync_r = 0;
        size_t   prev_sync_pos = 0;
        bool     prev_sync_valid = false;
        uint32_t strobe_hf = 0;
        uint32_t strobe_hr = 0;
        uint32_t strobe_fpos = 0;
        uint32_t strobe_rpos = 0;
        bool     strobe_valid = false;
        bool     strobe_pending_ins = false;
    };

    static inline int score_exact_raw(
        const uint8_t* seq, uint32_t p, uint32_t rlen,
        const uint8_t* hptr, size_t hcap, int64_t rpos, int rdir, int rxor,
        int lookahead)
    {
        int matches = 0;
        int checked = 0;
        int64_t hp = rpos;
        uint32_t limit = std::min<uint32_t>(rlen, p + static_cast<uint32_t>(lookahead));
        for (uint32_t i = p; i < limit; ++i) {
            if (hp <= 0 || hp >= static_cast<int64_t>(hcap)) break;
            uint8_t hb = hptr[hp];
            if (hb >= 4) break;
            uint8_t sb = BASE_TO_CODE[seq[i]];
            if (sb >= 4) break;
            if ((hb ^ rxor) == sb) ++matches;
            ++checked;
            hp += rdir;
        }
        if (checked < 4) return -1;
        if (matches * 4 < checked * 3) return -1;
        return matches * 16 - (checked - matches) * 24;
    }

    static inline int score_long_candidate_raw(
        const uint8_t* seq, uint32_t p, uint32_t rlen,
        const uint8_t* hptr, size_t hcap, int64_t rpos, int rdir, int rxor)
    {
        int best = score_exact_raw(seq, p, rlen, hptr, hcap, rpos, rdir, rxor, 14);
        if (best >= 120) return best;
        int sc8 = score_exact_raw(seq, p, rlen, hptr, hcap, rpos, rdir, rxor, 8);
        if (sc8 > best) best = sc8;
        if (best <= 0 && p + 10 < rlen) {
            int sc_d = score_exact_raw(seq, p + 2, rlen, hptr, hcap, rpos + 3 * rdir, rdir, rxor, 10);
            int sc_i = score_exact_raw(seq, p + 3, rlen, hptr, hcap, rpos + 2 * rdir, rdir, rxor, 10);
            int m = std::max(sc_d, sc_i);
            if (m >= 100) best = m - 32;
        }
        return best;
    }

    template <int LANES, bool HAS_N, bool HAS_EXT, bool USE_O11, bool RC_SYM>
    void encode_block_interleaved(
        std::array<RangeEncoder, LANES>& rcs,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        uint64_t total_bases,
        uint32_t sample_mask)
    {
        const uint32_t nreads = static_cast<uint32_t>(records.size());
        const size_t hcap = static_cast<size_t>(total_bases) + nreads + 32;
        hist_buf.resize(hcap);
        std::memset(hist_buf.data(), 4, hcap);
        uint8_t* const hptr = hist_buf.data();

        std::vector<size_t> hist_off(nreads + 1);
        hist_off[0] = 1;
        bool has_long = false;
        for (uint32_t i = 0; i < nreads; ++i) {
            hist_off[i + 1] = hist_off[i] + records[i].seq.len + 1;
            if (records[i].seq.len >= 300) has_long = true;
        }
        if (has_long) init_strobe_table(total_bases);

        const uint64_t avg_len = nreads ? (total_bases / nreads) : 0;
        const uint32_t chunk_sz = (avg_len < 300 && nreads >= 256) ? 16u : 1u;
        const uint32_t stagger = (avg_len >= 64) ? std::min<uint32_t>(64u, static_cast<uint32_t>(avg_len / LANES)) : 16u;

        std::array<DnaLane, LANES> lanes{};
        std::array<std::array<BitModel, 64>, LANES> lane_anchor_bm{};
        std::array<std::array<Model3, 4>, LANES> lane_err_type{};
        std::array<std::array<BitModel, 10>, LANES> lane_use_anchor{};
        std::array<std::array<BitModel, 5>, LANES> lane_use_strobe{};
        std::array<std::array<Count4, 16>, LANES> lane_o2{};
        uint32_t next_ri = 0;
        int live = 0;

        auto load_next = [&](DnaLane& L) {
            while (true) {
                if (L.chunk_cur >= L.chunk_end) {
                    if (next_ri >= nreads) {
                        L.active_lane = false;
                        return false;
                    }
                    L.chunk_cur = next_ri;
                    L.chunk_end = std::min<uint32_t>(nreads, next_ri + chunk_sz);
                    next_ri = L.chunk_end;
                }
                uint32_t ri = L.chunk_cur++;
                if (records[ri].seq.len == 0) continue;
                uint32_t c_cur = L.chunk_cur;
                uint32_t c_end = L.chunk_end;
                L = DnaLane{};
                L.chunk_cur = c_cur;
                L.chunk_end = c_end;
                L.ri = ri;
                L.rlen = records[ri].seq.len;
                L.p = 0;
                L.long_read = (L.rlen >= 300);
                L.active_lane = true;
                L.hist_base = hist_off[ri];
                L.seq = raw_data + records[ri].seq.off;
                return true;
            }
        };

        if (load_next(lanes[0])) ++live;
        int pending_lanes = LANES - 1;
        uint32_t step_cnt = 0;
        uint32_t next_activate = stagger;

        while (live > 0 || pending_lanes > 0) {
            if (__builtin_expect(pending_lanes > 0, 0)) {
                if (step_cnt >= next_activate) {
                    int idx = LANES - pending_lanes;
                    --pending_lanes;
                    if (load_next(lanes[idx])) ++live;
                    next_activate += stagger;
                }
                ++step_cnt;
            }
            for (int k = 0; k < LANES; ++k) {
                DnaLane& L = lanes[k];
                if (__builtin_expect(!L.active_lane, 0)) continue;
                RangeEncoder& rc = rcs[k];

                const uint32_t p = L.p;
                const uint32_t rlen = L.rlen;
                const bool long_read = L.long_read;
                const size_t cur_hpos = L.hist_base + p;
                uint8_t raw_c = L.seq[p];
                uint8_t code = BASE_TO_CODE[raw_c];

                auto flush_pending = [&]() {
                    if (L.pending_insert) {
                        insert_htab(L.cur_h, L.cur_ins_pos, L.cur_is_rc_val, hptr, hcap);
                        L.pending_insert = false;
                    }
                    if (L.strobe_pending_ins) {
                        insert_strobe_htab(L.strobe_hf, L.strobe_fpos, 0u, hptr, hcap);
                        if (L.strobe_rpos > 0) insert_strobe_htab(L.strobe_hr, L.strobe_rpos, 1u, hptr, hcap);
                        L.strobe_pending_ins = false;
                    }
                };

                bool skipped = false;
                if constexpr (HAS_EXT) {
                    int is_e = (code == 5) ? 1 : 0;
                    is_ext_bm[L.prev_was_ext].encode(rc, is_e, 5);
                    L.prev_was_ext = is_e;
                    if (__builtin_expect(is_e != 0, 0)) {
                        flush_pending();
                        ext_byte_model.encode(rc, raw_c, 5);
                        L.valid_k = 0; L.active = false; L.prev_was_N = 0; L.cur_h_valid = false;
                        L.prev_sync_valid = false; L.strobe_valid = false;
                        skipped = true;
                    }
                }
                if constexpr (HAS_N) {
                    if (!skipped) {
                        int is_n = (code == 4) ? 1 : 0;
                        int nctx = (L.prev_was_N << 3) | pos_bin8(p, rlen);
                        is_N_bm[nctx].encode(rc, is_n, 5);
                        L.prev_was_N = is_n;
                        if (__builtin_expect(is_n != 0, 0)) {
                            flush_pending();
                            L.valid_k = 0; L.active = false; L.cur_h_valid = false;
                            L.prev_sync_valid = false; L.strobe_valid = false;
                            skipped = true;
                        }
                    }
                }

                if (!skipped) {
                    if (L.active) {
                        if (__builtin_expect(L.ref_pos <= 0 || L.ref_pos >= static_cast<int64_t>(hcap) || hptr[L.ref_pos] >= 4, 0)) {
                            L.active = false;
                        }
                    }

                    if (!L.active && L.cur_h_valid && p + 4 <= rlen) {
                        if ((L.cur_h & sample_mask) == 0) {
                            auto& bkt = htab[L.cur_h & hash_mask];
                            uint16_t tg = static_cast<uint16_t>(L.cur_h >> 16);
                            uint32_t orig_hit = match_bucket_tags(bkt, tg);
                            uint32_t hit = orig_hit;

                            if (hit != 0) {
                                int64_t c_pos[CompactBucket::SLOTS];
                                int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                                int ncand = 0;

                                while (hit != 0) {
                                    int s = __builtin_ctz(hit) >> 1;
                                    hit &= ~(3u << (2 * s));
                                    uint32_t stored_p = bkt.ps[s] >> 1;
                                    uint32_t stored_rc = bkt.ps[s] & 1u;
                                    if (stored_p < L.hist_base || stored_p >= L.hist_base + rlen || stored_p + 32 < cur_hpos) {
                                        int64_t rp;
                                        int rd, rx;
                                        if (stored_rc == L.cur_is_rc_val) {
                                            rp = static_cast<int64_t>(stored_p);
                                            rd = 1; rx = 0;
                                        } else {
                                            rp = static_cast<int64_t>(stored_p) - K - 1;
                                            rd = -1; rx = 3;
                                        }
                                        int64_t rp3 = rp + 3 * rd;
                                        if (rp > 0 && rp < static_cast<int64_t>(hcap) &&
                                            rp3 > 0 && rp3 < static_cast<int64_t>(hcap) &&
                                            hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                            c_pos[ncand] = rp;
                                            c_dir[ncand] = rd;
                                            c_xor[ncand] = rx;
                                            ++ncand;
                                        }
                                    }
                                }

                                if (ncand > 0) {
                                    int best = -1;
                                    int best_score = 0;
                                    for (int ci = 0; ci < ncand; ++ci) {
                                        int sc = long_read
                                            ? score_long_candidate_raw(L.seq, p, rlen, hptr, hcap, c_pos[ci], c_dir[ci], c_xor[ci])
                                            : score_exact_raw(L.seq, p, rlen, hptr, hcap, c_pos[ci], c_dir[ci], c_xor[ci], 16);
                                        if (sc > best_score) {
                                            best_score = sc;
                                            best = ci;
                                        }
                                    }
                                    int uctx = (ncand - 1) + (long_read ? 5 : 0);
                                    if (best >= 0) {
                                        lane_use_anchor[k][uctx].encode(rc, 1, 5);
                                        for (int ci = 0; ci < ncand - 1; ++ci) {
                                            int is_this = (best == ci) ? 1 : 0;
                                            slot_bm[ci + (long_read ? 4 : 0)].encode(rc, is_this, 5);
                                            if (is_this) break;
                                        }
                                        L.active = true;
                                        L.ref_pos = c_pos[best];
                                        L.ref_dir = c_dir[best];
                                        L.ref_xor = c_xor[best];
                                        L.streak = 0;
                                        L.err_win = 0;
                                    } else {
                                        lane_use_anchor[k][uctx].encode(rc, 0, 5);
                                    }
                                }
                            }
                            if (L.pending_insert) {
                                insert_bucket_known_hit(bkt, tg, L.cur_ins_pos, L.cur_is_rc_val, orig_hit, hptr, hcap);
                                L.pending_insert = false;
                            }
                        }
                    }
                    if (long_read && !L.active && L.strobe_valid && p + 4 <= rlen) {
                        auto& sbkt = strobe_htab[L.strobe_hf & strobe_mask];
                        uint16_t stg = static_cast<uint16_t>(L.strobe_hf >> 16);
                        uint32_t s_orig_hit = match_bucket_tags(sbkt, stg);
                        uint32_t shit = s_orig_hit;
                        if (shit != 0) {
                            int64_t c_pos[CompactBucket::SLOTS];
                            int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                            int ncand = 0;
                            while (shit != 0) {
                                int s = __builtin_ctz(shit) >> 1;
                                shit &= ~(3u << (2 * s));
                                uint32_t stored_p = sbkt.ps[s] >> 1;
                                uint32_t stored_rc = sbkt.ps[s] & 1u;
                                if (stored_p < L.hist_base || stored_p >= L.hist_base + rlen || stored_p + 32 < cur_hpos) {
                                    int64_t rp = static_cast<int64_t>(stored_p);
                                    int rd = stored_rc ? -1 : 1;
                                    int rx = stored_rc ? 3 : 0;
                                    int64_t rp3 = rp + 3 * rd;
                                    if (rp > 0 && rp < static_cast<int64_t>(hcap) &&
                                        rp3 > 0 && rp3 < static_cast<int64_t>(hcap) &&
                                        hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                        c_pos[ncand] = rp;
                                        c_dir[ncand] = rd;
                                        c_xor[ncand] = rx;
                                        ++ncand;
                                    }
                                }
                            }
                            if (ncand > 0) {
                                int best = -1;
                                int best_score = 0;
                                for (int ci = 0; ci < ncand; ++ci) {
                                    int sc = score_long_candidate_raw(L.seq, p, rlen, hptr, hcap, c_pos[ci], c_dir[ci], c_xor[ci]);
                                    if (sc > best_score) {
                                        best_score = sc;
                                        best = ci;
                                    }
                                }
                                if (best >= 0) {
                                    lane_use_strobe[k][ncand - 1].encode(rc, 1, 5);
                                    for (int ci = 0; ci < ncand - 1; ++ci) {
                                        int is_this = (best == ci) ? 1 : 0;
                                        strobe_slot_bm[ci].encode(rc, is_this, 5);
                                        if (is_this) break;
                                    }
                                    L.active = true;
                                    L.ref_pos = c_pos[best];
                                    L.ref_dir = c_dir[best];
                                    L.ref_xor = c_xor[best];
                                    L.streak = 0;
                                    L.err_win = 0;
                                } else {
                                    lane_use_strobe[k][ncand - 1].encode(rc, 0, 5);
                                }
                            }
                        }
                        if (L.strobe_pending_ins) {
                            insert_bucket_known_hit(sbkt, stg, L.strobe_fpos, 0u, s_orig_hit, hptr, hcap);
                            if (L.strobe_rpos > 0) insert_strobe_htab(L.strobe_hr, L.strobe_rpos, 1u, hptr, hcap);
                            L.strobe_pending_ins = false;
                        }
                    }
                    L.strobe_valid = false;
                    flush_pending();

                    uint32_t new_rc_kmer = (L.rc_kmer >> 2) | (static_cast<uint32_t>(code ^ 3u) << (2 * (K - 1)));
                    uint32_t new_ctx = (L.ctx_bases << 2) | code;
                    uint32_t new_fwd = ((L.fwd_kmer << 2) | code) & KMER_MASK;

                    bool anchor_matched = false;
                    if (L.active) {
                        uint8_t pred = hptr[L.ref_pos] ^ static_cast<uint8_t>(L.ref_xor);
                        int ecnt = __builtin_popcount(L.err_win);
                        int mctx = (std::min(L.streak, 7) << 3) | std::min(ecnt, 7);
                        int is_match = (code == pred) ? 1 : 0;
                        lane_anchor_bm[k][mctx].encode(rc, is_match, 5);

                        if (__builtin_expect(is_match != 0, 1)) {
                            anchor_matched = true;
                            L.streak = std::min(L.streak + 1, 63);
                            L.err_win = (L.err_win << 1) & (long_read ? 0x3FFu : 0xFFu);
                            L.ref_pos += L.ref_dir;
                        } else {
                            int err_type = 0;
                            if (long_read) {
                                bool can_del = false;
                                int64_t del_p = L.ref_pos + L.ref_dir;
                                if (del_p > 0 && del_p < static_cast<int64_t>(hcap) && hptr[del_p] < 4) {
                                    uint8_t del_b = hptr[del_p] ^ static_cast<uint8_t>(L.ref_xor);
                                    if (del_b == code) {
                                        int sc_del = score_exact_raw(L.seq, p + 1, rlen, hptr, hcap, del_p + L.ref_dir, L.ref_dir, L.ref_xor, 6);
                                        int sc_sub = score_exact_raw(L.seq, p + 1, rlen, hptr, hcap, L.ref_pos + L.ref_dir, L.ref_dir, L.ref_xor, 6);
                                        if (sc_del > sc_sub && sc_del > 0) can_del = true;
                                    }
                                }
                                bool can_ins = false;
                                if (!can_del) {
                                    int sc_ins = score_exact_raw(L.seq, p + 1, rlen, hptr, hcap, L.ref_pos, L.ref_dir, L.ref_xor, 6);
                                    int sc_sub = score_exact_raw(L.seq, p + 1, rlen, hptr, hcap, L.ref_pos + L.ref_dir, L.ref_dir, L.ref_xor, 6);
                                    if (sc_ins > sc_sub && sc_ins > 0) can_ins = true;
                                }
                                if (can_del) err_type = 1;
                                else if (can_ins) err_type = 2;
                                lane_err_type[k][std::min(ecnt, 3)].encode(rc, err_type);
                            }

                            if (err_type == 1) {
                                L.ref_pos += 2 * L.ref_dir;
                            } else {
                                int sub_idx = code - (code > pred ? 1 : 0);
                                int sctx = (pred << 2) | (L.ctx_bases & 3u);
                                sub_model[sctx].encode(rc, sub_idx);
                                if (err_type == 0) L.ref_pos += L.ref_dir;
                            }
                            L.streak = 0;
                            L.err_win = ((L.err_win << 1) | 1u) & (long_read ? 0x3FFu : 0xFFu);
                            int max_err = long_read ? 5 : 4;
                            if (__builtin_popcount(L.err_win) >= max_err) L.active = false;
                        }
                        update_markov_l1(L.ctx_bases, L.valid_k, p, rlen, code, lane_o2[k].data());
                    } else {
                        encode_and_update_mixed<USE_O11, RC_SYM>(rc, L.ctx_bases, new_rc_kmer, L.valid_k, p, rlen, code, lane_o2[k].data());
                    }

                    hptr[cur_hpos] = code;
                    L.ctx_bases = new_ctx;
                    L.fwd_kmer = new_fwd;
                    L.rc_kmer = new_rc_kmer;
                    ++L.valid_k;

                    bool next_active = L.active && (L.ref_pos > 0 && L.ref_pos < static_cast<int64_t>(hcap) && hptr[L.ref_pos] < 4);
                    if (next_active) {
                        int64_t pf_rp = L.ref_pos + 32 * L.ref_dir;
                        if (pf_rp > 0 && pf_rp < static_cast<int64_t>(hcap)) {
                            __builtin_prefetch(&hptr[pf_rp], 0, 1);
                        }
                    } else {
                        if (L.valid_k >= 8) __builtin_prefetch(&o8[new_ctx & O8_MASK], 1, 1);
                        if constexpr (USE_O11) {
                            if (L.valid_k >= 11) __builtin_prefetch(&o11[new_ctx & O11_MASK], 1, 1);
                        }
                    }
                    if (L.valid_k >= K && (!next_active || !anchor_matched)) {
                        uint32_t canon = (L.fwd_kmer <= L.rc_kmer) ? L.fwd_kmer : L.rc_kmer;
                        L.cur_h = hash_kmer(canon);
                        L.cur_is_rc_val = (L.rc_kmer < L.fwd_kmer) ? 1u : 0u;
                        L.cur_ins_pos = static_cast<uint32_t>(cur_hpos + 1);
                        L.cur_h_valid = true;
                        L.pending_insert = (!anchor_matched && (L.cur_h & sample_mask) == 0);
                        if ((!next_active || L.pending_insert) && (L.cur_h & sample_mask) == 0) {
                            __builtin_prefetch(&htab[L.cur_h & hash_mask], 1, 1);
                        }
                    } else {
                        L.cur_h_valid = false;
                        L.pending_insert = false;
                    }
                    if (long_read && L.valid_k >= 7) {
                        uint16_t k7_f = static_cast<uint16_t>(L.fwd_kmer & 0x3FFFu);
                        uint16_t k7_r = static_cast<uint16_t>(L.rc_kmer >> 12);
                        uint32_t c7 = (k7_f <= k7_r) ? k7_f : k7_r;
                        if ((hash_kmer(c7) & 7u) == 0u) {
                            if (L.prev_sync_valid) {
                                size_t gap = cur_hpos - L.prev_sync_pos;
                                if (gap >= 4 && gap <= 32) {
                                    uint32_t fwd_st = (static_cast<uint32_t>(L.prev_sync_f) << 14) | k7_f;
                                    uint32_t rc_st  = (static_cast<uint32_t>(k7_r) << 14) | L.prev_sync_r;
                                    L.strobe_hf = hash_kmer(fwd_st);
                                    L.strobe_hr = hash_kmer(rc_st);
                                    L.strobe_fpos = static_cast<uint32_t>(cur_hpos + 1);
                                    L.strobe_rpos = (L.prev_sync_pos >= L.hist_base + 7)
                                        ? static_cast<uint32_t>(L.prev_sync_pos - 7) : 0u;
                                    L.strobe_valid = true;
                                    L.strobe_pending_ins = true;
                                    if (!next_active) {
                                        __builtin_prefetch(&strobe_htab[L.strobe_hf & strobe_mask], 1, 1);
                                    }
                                }
                            }
                            L.prev_sync_f = k7_f;
                            L.prev_sync_r = k7_r;
                            L.prev_sync_pos = cur_hpos;
                            L.prev_sync_valid = true;
                        }
                    }
                }

                if (++L.p >= rlen) {
                    flush_pending();
                    if (!load_next(L)) --live;
                }
            }
        }
    }

    template <int LANES, bool HAS_N, bool HAS_EXT, bool USE_O11, bool RC_SYM>
    void decode_block_interleaved(
        std::array<RangeDecoder*, LANES>& rds,
        const std::vector<uint32_t>& lengths,
        uint64_t total_bases,
        uint32_t sample_mask,
        uint32_t pub_step,
        std::vector<uint8_t>& out_seqs,
        std::atomic<uint32_t>* reads_done_ptr)
    {
        const uint32_t nreads = static_cast<uint32_t>(lengths.size());
        const size_t hcap = static_cast<size_t>(total_bases) + nreads + 32;
        hist_buf.resize(hcap);
        std::memset(hist_buf.data(), 4, hcap);
        uint8_t* const hptr = hist_buf.data();

        std::vector<size_t> hist_off(nreads + 1);
        std::vector<uint64_t> seq_off(nreads + 1);
        hist_off[0] = 1;
        seq_off[0] = 0;
        bool has_long = false;
        for (uint32_t i = 0; i < nreads; ++i) {
            hist_off[i + 1] = hist_off[i] + lengths[i] + 1;
            seq_off[i + 1] = seq_off[i] + lengths[i];
            if (lengths[i] >= 300) has_long = true;
        }
        if (has_long) init_strobe_table(total_bases);

        const uint64_t avg_len = nreads ? (total_bases / nreads) : 0;
        const uint32_t chunk_sz = (avg_len < 300 && nreads >= 256) ? 16u : 1u;
        const uint32_t stagger = (avg_len >= 64) ? std::min<uint32_t>(64u, static_cast<uint32_t>(avg_len / LANES)) : 16u;

        uint8_t* const out_base = out_seqs.data();
        std::array<DnaLane, LANES> lanes{};
        std::array<std::array<BitModel, 64>, LANES> lane_anchor_bm{};
        std::array<std::array<Model3, 4>, LANES> lane_err_type{};
        std::array<std::array<BitModel, 10>, LANES> lane_use_anchor{};
        std::array<std::array<BitModel, 5>, LANES> lane_use_strobe{};
        std::array<std::array<Count4, 16>, LANES> lane_o2{};
        uint32_t next_ri = 0;
        int live = 0;
        uint32_t completed_reads = 0;

        auto load_next = [&](DnaLane& L) {
            while (true) {
                if (L.chunk_cur >= L.chunk_end) {
                    if (next_ri >= nreads) {
                        L.active_lane = false;
                        return false;
                    }
                    L.chunk_cur = next_ri;
                    L.chunk_end = std::min<uint32_t>(nreads, next_ri + chunk_sz);
                    next_ri = L.chunk_end;
                }
                uint32_t ri = L.chunk_cur++;
                if (lengths[ri] == 0) continue;
                uint32_t c_cur = L.chunk_cur;
                uint32_t c_end = L.chunk_end;
                L = DnaLane{};
                L.chunk_cur = c_cur;
                L.chunk_end = c_end;
                L.ri = ri;
                L.rlen = lengths[ri];
                L.p = 0;
                L.long_read = (L.rlen >= 300);
                L.active_lane = true;
                L.hist_base = hist_off[ri];
                L.out_seq = out_base + seq_off[ri];
                return true;
            }
        };

        if (load_next(lanes[0])) ++live;
        int pending_lanes = LANES - 1;
        uint32_t step_cnt = 0;
        uint32_t next_activate = stagger;

        while (live > 0 || pending_lanes > 0) {
            if (__builtin_expect(pending_lanes > 0, 0)) {
                if (step_cnt >= next_activate) {
                    int idx = LANES - pending_lanes;
                    --pending_lanes;
                    if (load_next(lanes[idx])) ++live;
                    next_activate += stagger;
                }
                ++step_cnt;
            }
            for (int k = 0; k < LANES; ++k) {
                DnaLane& L = lanes[k];
                if (__builtin_expect(!L.active_lane, 0)) continue;
                RangeDecoder& rc = *rds[k];

                const uint32_t p = L.p;
                const uint32_t rlen = L.rlen;
                const bool long_read = L.long_read;
                const size_t cur_hpos = L.hist_base + p;

                auto flush_pending = [&]() {
                    if (L.pending_insert) {
                        insert_htab(L.cur_h, L.cur_ins_pos, L.cur_is_rc_val, hptr, hcap);
                        L.pending_insert = false;
                    }
                    if (L.strobe_pending_ins) {
                        insert_strobe_htab(L.strobe_hf, L.strobe_fpos, 0u, hptr, hcap);
                        if (L.strobe_rpos > 0) insert_strobe_htab(L.strobe_hr, L.strobe_rpos, 1u, hptr, hcap);
                        L.strobe_pending_ins = false;
                    }
                };

                bool skipped = false;
                if constexpr (HAS_EXT) {
                    int is_e = is_ext_bm[L.prev_was_ext].decode(rc, 5);
                    L.prev_was_ext = is_e;
                    if (__builtin_expect(is_e != 0, 0)) {
                        flush_pending();
                        L.out_seq[p] = static_cast<uint8_t>(ext_byte_model.decode(rc, 5));
                        L.valid_k = 0; L.active = false; L.prev_was_N = 0; L.cur_h_valid = false;
                        L.prev_sync_valid = false; L.strobe_valid = false;
                        skipped = true;
                    }
                }
                if constexpr (HAS_N) {
                    if (!skipped) {
                        int nctx = (L.prev_was_N << 3) | pos_bin8(p, rlen);
                        int is_n = is_N_bm[nctx].decode(rc, 5);
                        L.prev_was_N = is_n;
                        if (__builtin_expect(is_n != 0, 0)) {
                            flush_pending();
                            L.out_seq[p] = 'N';
                            L.valid_k = 0; L.active = false; L.cur_h_valid = false;
                            L.prev_sync_valid = false; L.strobe_valid = false;
                            skipped = true;
                        }
                    }
                }

                if (!skipped) {
                    if (L.active) {
                        if (__builtin_expect(L.ref_pos <= 0 || L.ref_pos >= static_cast<int64_t>(hcap) || hptr[L.ref_pos] >= 4, 0)) {
                            L.active = false;
                        }
                    }

                    if (!L.active && L.cur_h_valid && p + 4 <= rlen) {
                        if ((L.cur_h & sample_mask) == 0) {
                            auto& bkt = htab[L.cur_h & hash_mask];
                            uint16_t tg = static_cast<uint16_t>(L.cur_h >> 16);
                            uint32_t orig_hit = match_bucket_tags(bkt, tg);
                            uint32_t hit = orig_hit;

                            if (hit != 0) {
                                int64_t c_pos[CompactBucket::SLOTS];
                                int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                                int ncand = 0;

                                while (hit != 0) {
                                    int s = __builtin_ctz(hit) >> 1;
                                    hit &= ~(3u << (2 * s));
                                    uint32_t stored_p = bkt.ps[s] >> 1;
                                    uint32_t stored_rc = bkt.ps[s] & 1u;
                                    if (stored_p < L.hist_base || stored_p >= L.hist_base + rlen || stored_p + 32 < cur_hpos) {
                                        int64_t rp;
                                        int rd, rx;
                                        if (stored_rc == L.cur_is_rc_val) {
                                            rp = static_cast<int64_t>(stored_p);
                                            rd = 1; rx = 0;
                                        } else {
                                            rp = static_cast<int64_t>(stored_p) - K - 1;
                                            rd = -1; rx = 3;
                                        }
                                        int64_t rp3 = rp + 3 * rd;
                                        if (rp > 0 && rp < static_cast<int64_t>(hcap) &&
                                            rp3 > 0 && rp3 < static_cast<int64_t>(hcap) &&
                                            hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                            c_pos[ncand] = rp;
                                            c_dir[ncand] = rd;
                                            c_xor[ncand] = rx;
                                            ++ncand;
                                        }
                                    }
                                }

                                if (ncand > 0) {
                                    int uctx = (ncand - 1) + (long_read ? 5 : 0);
                                    if (lane_use_anchor[k][uctx].decode(rc, 5)) {
                                        int chosen = ncand - 1;
                                        for (int ci = 0; ci < ncand - 1; ++ci) {
                                            if (slot_bm[ci + (long_read ? 4 : 0)].decode(rc, 5)) {
                                                chosen = ci;
                                                break;
                                            }
                                        }
                                        L.active = true;
                                        L.ref_pos = c_pos[chosen];
                                        L.ref_dir = c_dir[chosen];
                                        L.ref_xor = c_xor[chosen];
                                        L.streak = 0;
                                        L.err_win = 0;
                                    }
                                }
                            }
                            if (L.pending_insert) {
                                insert_bucket_known_hit(bkt, tg, L.cur_ins_pos, L.cur_is_rc_val, orig_hit, hptr, hcap);
                                L.pending_insert = false;
                            }
                        }
                    }
                    if (long_read && !L.active && L.strobe_valid && p + 4 <= rlen) {
                        auto& sbkt = strobe_htab[L.strobe_hf & strobe_mask];
                        uint16_t stg = static_cast<uint16_t>(L.strobe_hf >> 16);
                        uint32_t s_orig_hit = match_bucket_tags(sbkt, stg);
                        uint32_t shit = s_orig_hit;
                        if (shit != 0) {
                            int64_t c_pos[CompactBucket::SLOTS];
                            int c_dir[CompactBucket::SLOTS], c_xor[CompactBucket::SLOTS];
                            int ncand = 0;
                            while (shit != 0) {
                                int s = __builtin_ctz(shit) >> 1;
                                shit &= ~(3u << (2 * s));
                                uint32_t stored_p = sbkt.ps[s] >> 1;
                                uint32_t stored_rc = sbkt.ps[s] & 1u;
                                if (stored_p < L.hist_base || stored_p >= L.hist_base + rlen || stored_p + 32 < cur_hpos) {
                                    int64_t rp = static_cast<int64_t>(stored_p);
                                    int rd = stored_rc ? -1 : 1;
                                    int rx = stored_rc ? 3 : 0;
                                    int64_t rp3 = rp + 3 * rd;
                                    if (rp > 0 && rp < static_cast<int64_t>(hcap) &&
                                        rp3 > 0 && rp3 < static_cast<int64_t>(hcap) &&
                                        hptr[rp] < 4 && hptr[rp + rd] < 4 && hptr[rp + 2 * rd] < 4 && hptr[rp3] < 4) {
                                        c_pos[ncand] = rp;
                                        c_dir[ncand] = rd;
                                        c_xor[ncand] = rx;
                                        ++ncand;
                                    }
                                }
                            }
                            if (ncand > 0) {
                                if (lane_use_strobe[k][ncand - 1].decode(rc, 5)) {
                                    int chosen = ncand - 1;
                                    for (int ci = 0; ci < ncand - 1; ++ci) {
                                        if (strobe_slot_bm[ci].decode(rc, 5)) {
                                            chosen = ci;
                                            break;
                                        }
                                    }
                                    L.active = true;
                                    L.ref_pos = c_pos[chosen];
                                    L.ref_dir = c_dir[chosen];
                                    L.ref_xor = c_xor[chosen];
                                    L.streak = 0;
                                    L.err_win = 0;
                                }
                            }
                        }
                        if (L.strobe_pending_ins) {
                            insert_bucket_known_hit(sbkt, stg, L.strobe_fpos, 0u, s_orig_hit, hptr, hcap);
                            if (L.strobe_rpos > 0) insert_strobe_htab(L.strobe_hr, L.strobe_rpos, 1u, hptr, hcap);
                            L.strobe_pending_ins = false;
                        }
                    }
                    L.strobe_valid = false;
                    flush_pending();

                    bool anchor_matched = false;
                    uint8_t code = 0;
                    if (L.active) {
                        uint8_t pred = hptr[L.ref_pos] ^ static_cast<uint8_t>(L.ref_xor);
                        int ecnt = __builtin_popcount(L.err_win);
                        int mctx = (std::min(L.streak, 7) << 3) | std::min(ecnt, 7);
                        int is_match = lane_anchor_bm[k][mctx].decode(rc, 5);

                        if (__builtin_expect(is_match != 0, 1)) {
                            anchor_matched = true;
                            code = pred;
                            L.streak = std::min(L.streak + 1, 63);
                            L.err_win = (L.err_win << 1) & (long_read ? 0x3FFu : 0xFFu);
                            L.ref_pos += L.ref_dir;
                        } else {
                            int err_type = 0;
                            if (long_read) {
                                err_type = lane_err_type[k][std::min(ecnt, 3)].decode(rc);
                            }
                            if (err_type == 1) {
                                code = hptr[L.ref_pos + L.ref_dir] ^ static_cast<uint8_t>(L.ref_xor);
                                L.ref_pos += 2 * L.ref_dir;
                            } else {
                                int sctx = (pred << 2) | (L.ctx_bases & 3u);
                                int sub_idx = sub_model[sctx].decode(rc);
                                code = static_cast<uint8_t>(sub_idx + (sub_idx >= pred ? 1 : 0));
                                if (err_type == 0) L.ref_pos += L.ref_dir;
                            }
                            L.streak = 0;
                            L.err_win = ((L.err_win << 1) | 1u) & (long_read ? 0x3FFu : 0xFFu);
                            int max_err = long_read ? 5 : 4;
                            if (__builtin_popcount(L.err_win) >= max_err) L.active = false;
                        }
                        update_markov_l1(L.ctx_bases, L.valid_k, p, rlen, code, lane_o2[k].data());
                    } else {
                        code = decode_and_update_mixed<USE_O11, RC_SYM>(rc, L.ctx_bases, L.rc_kmer, L.valid_k, p, rlen, lane_o2[k].data());
                    }

                    uint32_t new_rc_kmer = (L.rc_kmer >> 2) | (static_cast<uint32_t>(code ^ 3u) << (2 * (K - 1)));
                    uint32_t new_ctx = (L.ctx_bases << 2) | code;
                    uint32_t new_fwd = ((L.fwd_kmer << 2) | code) & KMER_MASK;

                    L.out_seq[p] = CODE_TO_BASE[code];
                    hptr[cur_hpos] = code;
                    L.ctx_bases = new_ctx;
                    L.fwd_kmer = new_fwd;
                    L.rc_kmer = new_rc_kmer;
                    ++L.valid_k;

                    bool next_active = L.active && (L.ref_pos > 0 && L.ref_pos < static_cast<int64_t>(hcap) && hptr[L.ref_pos] < 4);
                    if (next_active) {
                        int64_t pf_rp = L.ref_pos + 32 * L.ref_dir;
                        if (pf_rp > 0 && pf_rp < static_cast<int64_t>(hcap)) {
                            __builtin_prefetch(&hptr[pf_rp], 0, 1);
                        }
                    } else {
                        if (L.valid_k >= 8) __builtin_prefetch(&o8[new_ctx & O8_MASK], 1, 1);
                        if constexpr (USE_O11) {
                            if (L.valid_k >= 11) __builtin_prefetch(&o11[new_ctx & O11_MASK], 1, 1);
                        }
                    }
                    if (L.valid_k >= K && (!next_active || !anchor_matched)) {
                        uint32_t canon = (L.fwd_kmer <= L.rc_kmer) ? L.fwd_kmer : L.rc_kmer;
                        L.cur_h = hash_kmer(canon);
                        L.cur_is_rc_val = (L.rc_kmer < L.fwd_kmer) ? 1u : 0u;
                        L.cur_ins_pos = static_cast<uint32_t>(cur_hpos + 1);
                        L.cur_h_valid = true;
                        L.pending_insert = (!anchor_matched && (L.cur_h & sample_mask) == 0);
                        if ((!next_active || L.pending_insert) && (L.cur_h & sample_mask) == 0) {
                            __builtin_prefetch(&htab[L.cur_h & hash_mask], 1, 1);
                        }
                    } else {
                        L.cur_h_valid = false;
                        L.pending_insert = false;
                    }
                    if (long_read && L.valid_k >= 7) {
                        uint16_t k7_f = static_cast<uint16_t>(L.fwd_kmer & 0x3FFFu);
                        uint16_t k7_r = static_cast<uint16_t>(L.rc_kmer >> 12);
                        uint32_t c7 = (k7_f <= k7_r) ? k7_f : k7_r;
                        if ((hash_kmer(c7) & 7u) == 0u) {
                            if (L.prev_sync_valid) {
                                size_t gap = cur_hpos - L.prev_sync_pos;
                                if (gap >= 4 && gap <= 32) {
                                    uint32_t fwd_st = (static_cast<uint32_t>(L.prev_sync_f) << 14) | k7_f;
                                    uint32_t rc_st  = (static_cast<uint32_t>(k7_r) << 14) | L.prev_sync_r;
                                    L.strobe_hf = hash_kmer(fwd_st);
                                    L.strobe_hr = hash_kmer(rc_st);
                                    L.strobe_fpos = static_cast<uint32_t>(cur_hpos + 1);
                                    L.strobe_rpos = (L.prev_sync_pos >= L.hist_base + 7)
                                        ? static_cast<uint32_t>(L.prev_sync_pos - 7) : 0u;
                                    L.strobe_valid = true;
                                    L.strobe_pending_ins = true;
                                    if (!next_active) {
                                        __builtin_prefetch(&strobe_htab[L.strobe_hf & strobe_mask], 1, 1);
                                    }
                                }
                            }
                            L.prev_sync_f = k7_f;
                            L.prev_sync_r = k7_r;
                            L.prev_sync_pos = cur_hpos;
                            L.prev_sync_valid = true;
                        }
                    }
                }

                if (++L.p >= rlen) {
                    flush_pending();
                    if (!load_next(L)) --live;
                    if (reads_done_ptr && pending_lanes == 0 && ((++completed_reads) & (pub_step - 1u)) == 0) {
                        uint32_t min_ri = next_ri;
                        for (int j = 0; j < LANES; ++j) {
                            if (lanes[j].active_lane && lanes[j].ri < min_ri) min_ri = lanes[j].ri;
                        }
                        reads_done_ptr->store(min_ri, std::memory_order_release);
                    }
                }
            }
        }
        if (reads_done_ptr) {
            reads_done_ptr->store(nreads, std::memory_order_release);
        }
    }

    // High-level multi-stream entry point: uses 4-way MLP interleaving on standard genomic blocks
    void encode_block_streams(
        std::vector<uint8_t>& out_buf,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        uint64_t total_bases,
        uint8_t& out_dna_flags,
        std::vector<uint8_t>& out_mismatch_flags,
        bool fast_mode = false)
    {
        bool has_N = false;
        bool has_ext = false;
        for (const auto& rec : records) {
            const uint8_t* s = raw_data + rec.seq.off;
            uint32_t n = rec.seq.len;
            for (uint32_t i = 0; i < n; ++i) {
                uint8_t c = BASE_TO_CODE[s[i]];
                if (c == 4) has_N = true;
                else if (c == 5) { has_ext = true; break; }
            }
            if (has_ext && has_N) break;
        }
        bool rc_sym = detect_double_stranded(raw_data, records);
        out_dna_flags = (has_N ? 1u : 0u) | (has_ext ? 2u : 0u) | (rc_sym ? 4u : 0u) | (fast_mode ? 8u : 0u);

        uint64_t avg_len = records.empty() ? 0 : (total_bases / records.size());
        uint32_t sample_mask = fast_mode ? ((avg_len >= 300) ? 3u : 1u)
                                         : ((avg_len >= 300) ? 1u : 0u);
        bool use_o11 = false;
        init_tables(total_bases, sample_mask, use_o11, fast_mode);
        out_mismatch_flags.clear();

        if (has_ext || records.size() < 16 || total_bases < 500000) {
            RangeEncoder rc(total_bases / 4 + 4096);
            auto dispatch1 = [&](auto has_n_tag, auto has_ext_tag) {
                constexpr bool HN = decltype(has_n_tag)::value;
                constexpr bool HE = decltype(has_ext_tag)::value;
                if (use_o11) {
                    if (rc_sym) encode_block_impl<HN, HE, true, true>(rc, raw_data, records, total_bases, sample_mask);
                    else        encode_block_impl<HN, HE, true, false>(rc, raw_data, records, total_bases, sample_mask);
                } else {
                    if (rc_sym) encode_block_impl<HN, HE, false, true>(rc, raw_data, records, total_bases, sample_mask);
                    else        encode_block_impl<HN, HE, false, false>(rc, raw_data, records, total_bases, sample_mask);
                }
            };
            if (!has_ext) {
                if (has_N) dispatch1(std::true_type{}, std::false_type{});
                else       dispatch1(std::false_type{}, std::false_type{});
            } else {
                if (has_N) dispatch1(std::true_type{}, std::true_type{});
                else       dispatch1(std::false_type{}, std::true_type{});
            }
            rc.finish();
            out_buf.clear();
            out_buf.reserve(1 + rc.out.size());
            out_buf.push_back(1); // 1 stream
            out_buf.insert(out_buf.end(), rc.out.begin(), rc.out.end());
            return;
        }

        constexpr int LANES = DEFAULT_MLP_LANES;
        std::array<RangeEncoder, LANES> rcs;
        size_t est_each = static_cast<size_t>(total_bases / (4 * LANES)) + 4096;
        for (int k = 0; k < LANES; ++k) rcs[k] = RangeEncoder(est_each);

        auto dispatch = [&](auto has_n_tag, auto has_ext_tag) {
            constexpr bool HN = decltype(has_n_tag)::value;
            constexpr bool HE = decltype(has_ext_tag)::value;
            if (use_o11) {
                if (rc_sym) encode_block_interleaved<LANES, HN, HE, true, true>(rcs, raw_data, records, total_bases, sample_mask);
                else        encode_block_interleaved<LANES, HN, HE, true, false>(rcs, raw_data, records, total_bases, sample_mask);
            } else {
                if (rc_sym) encode_block_interleaved<LANES, HN, HE, false, true>(rcs, raw_data, records, total_bases, sample_mask);
                else        encode_block_interleaved<LANES, HN, HE, false, false>(rcs, raw_data, records, total_bases, sample_mask);
            }
        };
        if (!has_ext) {
            if (has_N) dispatch(std::true_type{}, std::false_type{});
            else       dispatch(std::false_type{}, std::false_type{});
        } else {
            if (has_N) dispatch(std::true_type{}, std::true_type{});
            else       dispatch(std::false_type{}, std::true_type{});
        }

        size_t total_sz = 1 + LANES * 4;
        for (int k = 0; k < LANES; ++k) {
            rcs[k].finish();
            total_sz += rcs[k].out.size();
        }
        out_buf.clear();
        out_buf.reserve(total_sz);
        out_buf.push_back(static_cast<uint8_t>(LANES));
        for (int k = 0; k < LANES; ++k) {
            uint32_t ssz = static_cast<uint32_t>(rcs[k].out.size());
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&ssz);
            out_buf.insert(out_buf.end(), p, p + 4);
        }
        for (int k = 0; k < LANES; ++k) {
            out_buf.insert(out_buf.end(), rcs[k].out.begin(), rcs[k].out.end());
        }
    }

    bool decode_block_streams(
        const uint8_t* data, size_t size,
        const std::vector<uint32_t>& lengths,
        uint64_t total_bases,
        uint8_t dna_flags,
        std::vector<uint8_t>& out_seqs,
        std::vector<uint8_t>& out_mismatch_flags,
        std::atomic<uint32_t>* reads_done_ptr = nullptr)
    {
        if (size < 1) return false;
        uint8_t nstreams = data[0];
        if (nstreams == 1) {
            RangeDecoder rc(data + 1, size - 1);
            decode_block(rc, lengths, total_bases, dna_flags, out_seqs, out_mismatch_flags, reads_done_ptr);
            return true;
        }
        if (nstreams != DEFAULT_MLP_LANES) return false;
        constexpr int LANES = DEFAULT_MLP_LANES;
        if (size < 1 + LANES * 4) return false;

        uint32_t ssz[LANES];
        std::memcpy(ssz, data + 1, LANES * 4);
        const uint8_t* ptr = data + 1 + LANES * 4;
        const uint8_t* end = data + size;
        std::vector<RangeDecoder> rd_storage;
        rd_storage.reserve(LANES);
        std::array<RangeDecoder*, LANES> rds{};
        for (int k = 0; k < LANES; ++k) {
            if (static_cast<size_t>(end - ptr) < ssz[k]) return false;
            rd_storage.emplace_back(ptr, ssz[k]);
            rds[k] = &rd_storage.back();
            ptr += ssz[k];
        }

        const bool has_N = (dna_flags & 1u) != 0;
        const bool has_ext = (dna_flags & 2u) != 0;
        const bool rc_sym = (dna_flags & 4u) != 0;
        const bool fast_mode = (dna_flags & 8u) != 0;

        uint64_t avg_len = lengths.empty() ? 0 : (total_bases / lengths.size());
        uint32_t sample_mask = fast_mode ? ((avg_len >= 300) ? 3u : 1u)
                                         : ((avg_len >= 300) ? 1u : 0u);
        bool use_o11 = false;
        init_tables(total_bases, sample_mask, use_o11, fast_mode);

        if (out_seqs.size() != total_bases) out_seqs.resize(total_bases);
        out_mismatch_flags.clear();
        const uint32_t pub_step = (avg_len >= 300) ? 4u : 64u;

        auto dispatch = [&](auto has_n_tag, auto has_ext_tag) {
            constexpr bool HN = decltype(has_n_tag)::value;
            constexpr bool HE = decltype(has_ext_tag)::value;
            if (use_o11) {
                if (rc_sym) decode_block_interleaved<LANES, HN, HE, true, true>(rds, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
                else        decode_block_interleaved<LANES, HN, HE, true, false>(rds, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
            } else {
                if (rc_sym) decode_block_interleaved<LANES, HN, HE, false, true>(rds, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
                else        decode_block_interleaved<LANES, HN, HE, false, false>(rds, lengths, total_bases, sample_mask, pub_step, out_seqs, reads_done_ptr);
            }
        };
        if (!has_ext) {
            if (has_N) dispatch(std::true_type{}, std::false_type{});
            else       dispatch(std::false_type{}, std::false_type{});
        } else {
            if (has_N) dispatch(std::true_type{}, std::true_type{});
            else       dispatch(std::false_type{}, std::true_type{});
        }
        return true;
    }
};

} // namespace helixz
