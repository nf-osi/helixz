#pragma once
#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <immintrin.h>

namespace helixz {

// 32-byte aligned mask table: lane k is 0xFFFF iff k >= rem (for rem in 0..15)
alignas(32) static constexpr uint16_t CDF_ADD_MASK[16][16] = {
    {0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF,0xFFFF},
    {0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0xFFFF},
};

struct FastCDFPool {
    int nsym = 0;
    int stride = 16; // multiple of 16 uint16_t (32 bytes!)
    uint32_t num_ctx = 0;
    int shift_bits = 12; // total = 1 << shift_bits (4096 short-read, 2048 long-read)
    uint16_t total_val = 4096;
    int base_rate = 6;   // steady-state EMA shift (1/64)

    alignas(32) uint16_t lo_bound[112]{};
    alignas(32) uint16_t hi_bound[112]{};
    std::vector<uint16_t> raw_buf;
    uint16_t* aligned_ptr = nullptr;
    std::vector<uint16_t> obs;
    std::vector<uint8_t> para_cnt; // AV2 PARA per-context observation counter (0..64)

    void init(int n, uint32_t contexts, int shift_b = 12, int steady_rate = 6, bool track_obs = false) {
        nsym = n;
        stride = (n + 16) & ~15;
        num_ctx = contexts;
        shift_bits = shift_b;
        total_val = static_cast<uint16_t>(1u << shift_b);
        base_rate = steady_rate;
        for (int i = 0; i < stride; ++i) {
            lo_bound[i] = static_cast<uint16_t>(std::min(i, nsym));
            hi_bound[i] = (i >= nsym) ? total_val : static_cast<uint16_t>(total_val - (nsym - i));
        }
        size_t total_elems = static_cast<size_t>(contexts) * stride + 16;
        raw_buf.assign(total_elems, 0);
        uintptr_t addr = reinterpret_cast<uintptr_t>(raw_buf.data());
        uintptr_t aligned_addr = (addr + 31u) & ~static_cast<uintptr_t>(31u);
        aligned_ptr = reinterpret_cast<uint16_t*>(aligned_addr);
        para_cnt.assign(contexts, 0);
        if (track_obs) obs.assign(contexts, 0);
        else obs.clear();
    }

    inline uint16_t* ptr_of(uint32_t ctx) {
        return aligned_ptr + static_cast<size_t>(ctx) * stride;
    }

    inline uint16_t* init_laplace(uint32_t ctx, int center_sym) {
        uint16_t* cdf = ptr_of(ctx);
        uint32_t w[112];
        uint32_t wsum = 0;
        for (int i = 0; i < nsym; ++i) {
            int d = std::abs(i - center_sym);
            w[i] = (d == 0) ? 8u : static_cast<uint32_t>(std::max(1, 8 >> std::min(3, d)));
            wsum += w[i];
        }
        // Strictly positive frequencies summing to exact total_val
        uint32_t spare = static_cast<uint32_t>(total_val) - static_cast<uint32_t>(nsym);
        uint32_t acc = 0;
        cdf[0] = 0;
        for (int i = 0; i < nsym; ++i) {
            uint32_t f = 1u + (w[i] * spare) / wsum;
            acc += f;
            cdf[i + 1] = static_cast<uint16_t>(acc);
        }
        uint32_t rem = static_cast<uint32_t>(total_val) - acc;
        if (rem > 0) {
            for (int i = center_sym + 1; i <= nsym; ++i) cdf[i] = static_cast<uint16_t>(cdf[i] + rem);
        }
        for (int i = nsym + 1; i < stride; ++i) cdf[i] = total_val;
        para_cnt[ctx] = 0;
        if (!obs.empty()) obs[ctx] = 1;
        return cdf;
    }

    inline uint16_t* init_from_prior(uint32_t ctx, const uint16_t* prior_cdf) {
        uint16_t* cdf = ptr_of(ctx);
        std::memcpy(cdf, prior_cdf, static_cast<size_t>(stride) * sizeof(uint16_t));
        para_cnt[ctx] = 8; // start moderately warmed via prior inheritance
        if (!obs.empty()) obs[ctx] = 1;
        return cdf;
    }

    // AV2 PARA rate schedule: fast early adaptation -> slow high-precision steady state
    inline int next_para_rate(uint32_t ctx) {
        uint8_t c = para_cnt[ctx];
        if (c < 64) para_cnt[ctx] = static_cast<uint8_t>(c + 1);
        if (c < 4)  return std::min(3, base_rate);
        if (c < 14) return std::min(4, base_rate);
        if (c < 36) return std::min(5, base_rate);
        return base_rate;
    }

    inline void update_av2_rate(uint16_t* cdf, int sym, int rate) const {
#ifdef __AVX2__
        __m128i vr = _mm_cvtsi32_si128(rate);
        int start = sym + 1;
        int vec_idx = start & ~15;
        int rem = start & 15;
        for (int i = 0; i < vec_idx; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
            __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo_bound + i));
            __m256i d = _mm256_srl_epi16(_mm256_sub_epi16(v, lo), vr);
            _mm256_store_si256(reinterpret_cast<__m256i*>(cdf + i), _mm256_sub_epi16(v, d));
        }
        if (rem != 0) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + vec_idx));
            __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo_bound + vec_idx));
            __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi_bound + vec_idx));
            __m256i v_lo = _mm256_sub_epi16(v, _mm256_srl_epi16(_mm256_sub_epi16(v, lo), vr));
            __m256i v_hi = _mm256_add_epi16(v, _mm256_srl_epi16(_mm256_sub_epi16(hi, v), vr));
            __m256i m = _mm256_load_si256(reinterpret_cast<const __m256i*>(CDF_ADD_MASK[rem]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(cdf + vec_idx), _mm256_blendv_epi8(v_lo, v_hi, m));
            vec_idx += 16;
        }
        for (int i = vec_idx; i < stride; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
            __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi_bound + i));
            __m256i d = _mm256_srl_epi16(_mm256_sub_epi16(hi, v), vr);
            _mm256_store_si256(reinterpret_cast<__m256i*>(cdf + i), _mm256_add_epi16(v, d));
        }
#else
        for (int i = 1; i <= sym; ++i) {
            cdf[i] = static_cast<uint16_t>(cdf[i] - ((cdf[i] - lo_bound[i]) >> rate));
        }
        for (int i = sym + 1; i < nsym; ++i) {
            cdf[i] = static_cast<uint16_t>(cdf[i] + ((hi_bound[i] - cdf[i]) >> rate));
        }
#endif
    }

    inline void update_ptr(uint16_t* cdf, uint32_t ctx, int sym) {
        if (!obs.empty() && obs[ctx] < 65535) ++obs[ctx];
        update_av2_rate(cdf, sym, next_para_rate(ctx));
    }

    inline void update_cdf_only(uint16_t* cdf, uint32_t ctx, int sym) {
        update_av2_rate(cdf, sym, next_para_rate(ctx));
    }

    inline void encode_ptr(RangeEncoder& rc, uint16_t* cdf, uint32_t ctx, int sym) {
        uint32_t lo = cdf[sym];
        uint32_t freq = cdf[sym + 1] - lo;
        rc.encode_freq_shift(lo, freq, shift_bits);
        update_ptr(cdf, ctx, sym);
    }

    inline void encode_cdf_only(RangeEncoder& rc, uint16_t* cdf, uint32_t ctx, int sym) {
        uint32_t lo = cdf[sym];
        uint32_t freq = cdf[sym + 1] - lo;
        rc.encode_freq_shift(lo, freq, shift_bits);
        update_cdf_only(cdf, ctx, sym);
    }

    inline int decode_cdf_hint(RangeDecoder& rc, const uint16_t* cdf, int hint) const {
        uint32_t r = (rc.range >>= shift_bits);
        uint32_t h_lo = cdf[hint];
        uint32_t h_hi = cdf[hint + 1];
        uint32_t lo_b = h_lo * r;
        uint32_t hi_b = h_hi * r;
        uint32_t code = rc.code;
        if (__builtin_expect(code >= lo_b && (hint == nsym - 1 || code < hi_b), 1)) {
            rc.code = code - lo_b;
            rc.range = (h_hi - h_lo) * r;
            rc.normalize();
            return hint;
        }
        uint32_t target = rc.get_freq_scaled(total_val);
        int sym = 0;
#ifdef __AVX2__
        __m256i vtarget = _mm256_set1_epi16(static_cast<short>(target));
        if (code < lo_b) {
            for (int i = (hint - 1) & ~15; i >= 0; i -= 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
                uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(v, vtarget)));
                if (__builtin_expect(mask != 0xFFFFFFFFu, 1)) {
                    sym = i + 15 - (__builtin_popcount(mask) >> 1);
                    break;
                }
            }
        } else {
            for (int i = (hint + 1) & ~15; i < stride; i += 16) {
                __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
                uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(v, vtarget)));
                if (__builtin_expect(mask != 0, 1)) {
                    sym = i + (__builtin_ctz(mask) >> 1) - 1;
                    break;
                }
            }
        }
        if (sym >= nsym) sym = nsym - 1;
        if (sym < 0) sym = 0;
#else
        int lo = (code < lo_b) ? 0 : (hint + 1);
        int hi = (code < lo_b) ? hint : nsym;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (cdf[mid] <= target) lo = mid;
            else hi = mid;
        }
        sym = lo;
#endif
        uint32_t clo = cdf[sym];
        uint32_t freq = cdf[sym + 1] - clo;
        rc.update_freq(clo, freq);
        return sym;
    }

    inline int decode_ptr_hint(RangeDecoder& rc, uint16_t* cdf, uint32_t ctx, int hint) {
        int sym = decode_cdf_hint(rc, cdf, hint);
        update_ptr(cdf, ctx, sym);
        return sym;
    }

    inline int decode_cdf_only_hint(RangeDecoder& rc, uint16_t* cdf, uint32_t ctx, int hint) {
        int sym = decode_cdf_hint(rc, cdf, hint);
        update_cdf_only(cdf, ctx, sym);
        return sym;
    }

    // Division-free 3-model mixer: cdfA/B/C all have fixed total 2048 (1<<11), wA+wB+wC == 8 => total == 16384 (1<<14)!
    static inline void encode_mix3_pow2(
        RangeEncoder& rc,
        const uint16_t* cdfA, uint16_t wA,
        const uint16_t* cdfB, uint16_t wB,
        const uint16_t* cdfC, uint16_t wC,
        int sym)
    {
        uint32_t lo = uint32_t(wA) * cdfA[sym]     + uint32_t(wB) * cdfB[sym]     + uint32_t(wC) * cdfC[sym];
        uint32_t hi = uint32_t(wA) * cdfA[sym + 1] + uint32_t(wB) * cdfB[sym + 1] + uint32_t(wC) * cdfC[sym + 1];
        rc.encode_freq_shift(lo, hi - lo, 14);
    }

    static inline int decode_mix3_pow2_hint(
        RangeDecoder& rc, int nsym, int stride,
        const uint16_t* cdfA, uint16_t wA,
        const uint16_t* cdfB, uint16_t wB,
        const uint16_t* cdfC, uint16_t wC,
        int hint)
    {
        uint32_t r = (rc.range >>= 14);
        uint32_t h_lo = uint32_t(wA) * cdfA[hint]     + uint32_t(wB) * cdfB[hint]     + uint32_t(wC) * cdfC[hint];
        uint32_t h_hi = uint32_t(wA) * cdfA[hint + 1] + uint32_t(wB) * cdfB[hint + 1] + uint32_t(wC) * cdfC[hint + 1];
        uint32_t lo_b = h_lo * r;
        uint32_t hi_b = h_hi * r;
        uint32_t code = rc.code;
        if (code >= lo_b && (hint == nsym - 1 || code < hi_b)) {
            rc.code = code - lo_b;
            rc.range = (h_hi - h_lo) * r;
            rc.normalize();
            return hint;
        }
        uint32_t target = rc.get_freq_scaled(16384u);
        int sym = 0;
#ifdef __AVX2__
        __m256i vt = _mm256_set1_epi16(static_cast<short>(target));
        __m256i vwA = _mm256_set1_epi16(static_cast<short>(wA));
        __m256i vwB = _mm256_set1_epi16(static_cast<short>(wB));
        __m256i vwC = _mm256_set1_epi16(static_cast<short>(wC));
        auto lane_gt = [&](int off) -> uint32_t {
            __m256i vA = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdfA + off));
            __m256i vB = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdfB + off));
            __m256i vC = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdfC + off));
            __m256i vm = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(vA, vwA), _mm256_mullo_epi16(vB, vwB)),
                _mm256_mullo_epi16(vC, vwC));
            return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vm, vt)));
        };
        if (code < lo_b) {
            for (int i = (hint - 1) & ~15; i >= 0; i -= 16) {
                uint32_t mask = lane_gt(i);
                if (__builtin_expect(mask != 0xFFFFFFFFu, 1)) {
                    sym = i + 15 - (__builtin_popcount(mask) >> 1);
                    break;
                }
            }
        } else {
            for (int i = (hint + 1) & ~15; i < stride; i += 16) {
                uint32_t mask = lane_gt(i);
                if (__builtin_expect(mask != 0, 1)) {
                    sym = i + (__builtin_ctz(mask) >> 1) - 1;
                    break;
                }
            }
        }
        if (sym >= nsym) sym = nsym - 1;
        if (sym < 0) sym = 0;
#else
        int lo = (code < lo_b) ? 0 : (hint + 1);
        int hi = (code < lo_b) ? hint : nsym;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            uint32_t val = uint32_t(wA) * cdfA[mid] + uint32_t(wB) * cdfB[mid] + uint32_t(wC) * cdfC[mid];
            if (val <= target) lo = mid;
            else hi = mid;
        }
        sym = lo;
#endif
        uint32_t clo = uint32_t(wA) * cdfA[sym]     + uint32_t(wB) * cdfB[sym]     + uint32_t(wC) * cdfC[sym];
        uint32_t chi = uint32_t(wA) * cdfA[sym + 1] + uint32_t(wB) * cdfB[sym + 1] + uint32_t(wC) * cdfC[sym + 1];
        rc.update_freq(clo, chi - clo);
        return sym;
    }
};

// ============================================================================
// HelixZ Quality Score Codec v8 (Aligned AVX2, Zero-Div, Fused 3-Table Update):
// ============================================================================
struct QualCodec {
    FastCDFPool cdf_o1;
    FastCDFPool cdf_A;
    FastCDFPool cdf_B;
    FastCDFPool cdf_C;
    FastCDFPool cdf_N;
    FastCDF rclass_cdf;

    uint16_t scale_lut[13][2060]{};
    int16_t log2_q8[2060]{};

    static constexpr uint8_t BASE2_LUT[256] = {
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,0,3,1,3,3,3,2,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,0,3,1,3,3,3,2,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3
    };

    QualCodec() {
        rclass_cdf.init(8, 16, 4096);
        for (int wm = 1; wm <= 12; ++wm) {
            scale_lut[wm][0] = static_cast<uint16_t>(wm);
            for (int t = 1; t < 2060; ++t) {
                uint32_t v = (static_cast<uint32_t>(wm) * 2048u) / static_cast<uint32_t>(t);
                if (v == 0) v = 1;
                if (v * static_cast<uint32_t>(t) > static_cast<uint32_t>(wm) * 2048u && v > 1) --v;
                scale_lut[wm][t] = static_cast<uint16_t>(v);
            }
        }
        log2_q8[0] = -2816;
        for (int i = 1; i < 2060; ++i) {
            double lp = std::log2(static_cast<double>(i) / 2048.0);
            log2_q8[i] = static_cast<int16_t>(std::clamp(static_cast<int>(std::round(lp * 256.0)), -2816, 0));
        }
    }

    static inline uint8_t base2(uint8_t c) { return BASE2_LUT[c]; }

    // Single-pass 68-state Exact DNA 3-mer (for ONT Nanopore!)
    static inline void compute_dna_3mer68(const uint8_t* seq, uint32_t rlen, std::vector<uint8_t>& dctx) {
        dctx.resize(rlen);
        if (rlen == 0) return;
        uint8_t* dst = dctx.data();
        uint32_t i = 0;
        uint8_t prev_b2 = 0;
        while (i < rlen) {
            uint8_t raw = seq[i];
            uint8_t b2 = BASE2_LUT[raw];
            uint32_t j = i + 1;
            while (j < rlen && seq[j] == raw) ++j;
            uint32_t len = j - i;
            uint8_t nxt_b2 = (j < rlen) ? BASE2_LUT[seq[j]] : 0;
            if (len == 1) {
                dst[i] = static_cast<uint8_t>((prev_b2 << 4) | (b2 << 2) | nxt_b2);
            } else if (len >= 4) {
                dst[i] = static_cast<uint8_t>((prev_b2 << 4) | (b2 << 2) | b2);
                uint8_t tag = static_cast<uint8_t>(64 + b2);
                std::memset(dst + i + 1, tag, len - 1);
            } else {
                dst[i] = static_cast<uint8_t>((prev_b2 << 4) | (b2 << 2) | b2);
                uint8_t mid = static_cast<uint8_t>((b2 << 4) | (b2 << 2) | b2);
                for (uint32_t k = i + 1; k + 1 < j; ++k) dst[k] = mid;
                dst[j - 1] = static_cast<uint8_t>((b2 << 4) | (b2 << 2) | nxt_b2);
            }
            prev_b2 = b2;
            i = j;
        }
    }

    // 64-state Bidirectional Homopolymer+Pos (for PacBio HiFi!)
    static inline void compute_dna_hp64(const uint8_t* seq, uint32_t rlen, std::vector<uint8_t>& dctx) {
        dctx.resize(rlen);
        uint8_t* dst = dctx.data();
        uint32_t i = 0;
        uint32_t prev_run_len = 0;
        while (i < rlen) {
            uint8_t b = seq[i];
            uint32_t j = i + 1;
            while (j < rlen && seq[j] == b) ++j;
            uint32_t len = j - i;
            uint8_t b2 = BASE2_LUT[b];
            if (len == 1) {
                uint8_t nxt = (j < rlen) ? BASE2_LUT[seq[j]] : 0;
                uint8_t nxt_gc = (nxt == 1 || nxt == 2) ? 1 : 0;
                uint8_t p_hp = (prev_run_len >= 3) ? 1 : 0;
                dst[i] = static_cast<uint8_t>((b2 << 2) | (nxt_gc << 1) | p_hp);
            } else if (len == 2) {
                uint8_t p_hp = (prev_run_len >= 3) ? 1 : 0;
                dst[i]     = static_cast<uint8_t>(16 + (b2 << 2) + p_hp);
                dst[i + 1] = static_cast<uint8_t>(16 + (b2 << 2) + 2 + p_hp);
            } else {
                uint8_t base_off = static_cast<uint8_t>((len == 3 ? 32 : 48) + (b2 << 2));
                dst[i] = base_off;
                if (len > 3) std::memset(dst + i + 1, static_cast<uint8_t>(base_off + 1), len - 3);
                dst[j - 2] = static_cast<uint8_t>(base_off + 2);
                dst[j - 1] = static_cast<uint8_t>(base_off + 3);
            }
            prev_run_len = len;
            i = j;
        }
    }

    static inline int q2_rel4(int q1, int q2, uint32_t run_len) {
        if (q1 == q2) return (run_len >= 2) ? 0 : 1;
        return (q2 > q1) ? 2 : 3;
    }

    // Zero-division exact equivalence of (p * 100) / rlen < {35, 65, 85}
    static inline int pos_bin8_fast(uint32_t p, uint32_t t35, uint32_t t65, uint32_t t85) {
        if (p < 13) {
            if (p < 2) return static_cast<int>(p);
            return (p < 5) ? 2 : 3;
        }
        if (p < t35) return 4;
        if (p < t65) return 5;
        if (p < t85) return 6;
        return 7;
    }

    static inline int q2_detail16(int q1, int q2, int q3, int mode_id, uint32_t run_len, uint32_t p) {
        if (p == 0) return 15;
        if (q1 == q2) {
            if (run_len == 1) return 0;
            if (run_len < 4)  return 1;
            if (run_len < 8)  return 2;
            return 3;
        }
        if (q2 > q1) {
            int d = q2 - q1;
            if (q2 == mode_id) return (d <= 3) ? 4 : 5;
            if (d == 1) return 6;
            if (d <= 3) return 7;
            if (d <= 7) return 8;
            return (q3 == q2) ? 9 : 10;
        } else {
            int d = q1 - q2;
            if (d == 1) return 11;
            if (d <= 3) return 12;
            if (d <= 7) return 13;
            return 14;
        }
    }

    // 8-bin non-linear rclass (stretched at high Q for PacBio HiFi!)
    static inline int compute_rclass8(uint64_t qsum, uint32_t rlen, int q_alpha) {
        double frac = static_cast<double>(qsum) / (static_cast<double>(rlen) * static_cast<double>(std::max(1, q_alpha - 1)));
        if (q_alpha > 64) {
            // PacBio HiFi: stretch [0.6..1.0] across bins 3..7!
            if (frac < 0.60) return std::clamp(static_cast<int>(frac * 5.0), 0, 2);
            return std::clamp(3 + static_cast<int>((frac - 0.60) * (5.0 / 0.40)), 3, 7);
        }
        return std::clamp(static_cast<int>(frac * 8.0), 0, 7);
    }

    // True cross-entropy Hedge weight update using EMA log2-likelihoods (scaled by 256)
    static inline void update_hedge_weights(int32_t lpA, int32_t lpB, int32_t lpC,
                                            int& wmA, int& wmB, int& wmC)
    {
        int32_t m = std::max({lpA, lpB, lpC});
        // Convert relative log-likelihood difference into softmax weights (temp = 1.5 bits -> ~exp2(diff/96))
        auto exp_w = [&](int32_t lp) -> double {
            double diff_bits = static_cast<double>(lp - m) / 256.0;
            return std::exp2(std::max(-6.0, diff_bits * 2.5));
        };
        double eA = exp_w(lpA), eB = exp_w(lpB), eC = exp_w(lpC);
        double s = eA + eB + eC;
        if (s <= 0.0) { wmA = 3; wmB = 3; wmC = 2; return; }
        int dA = static_cast<int>(std::round(eA / s * 5.0));
        int dB = static_cast<int>(std::round(eB / s * 5.0));
        int dC = 5 - dA - dB;
        if (dC < 0) {
            if (dA >= dB) dA += dC; else dB += dC;
            dC = 0;
        }
        wmA = std::clamp(1 + dA, 1, 6);
        wmB = std::clamp(1 + dB, 1, 6);
        wmC = std::clamp(1 + dC, 1, 6);
        while (wmA + wmB + wmC > 8) {
            if (wmA >= wmB && wmA >= wmC && wmA > 1) --wmA;
            else if (wmB >= wmC && wmB > 1) --wmB;
            else --wmC;
        }
        while (wmA + wmB + wmC < 8) {
            if (wmA <= wmB && wmA <= wmC) ++wmA;
            else if (wmB <= wmC) ++wmB;
            else ++wmC;
        }
    }

    static inline void prefetch_cdf(const uint16_t* p, int stride) {
        __builtin_prefetch(p, 1, 1);
        if (stride > 32) __builtin_prefetch(p + 32, 1, 1);
        if (stride > 64) __builtin_prefetch(p + 64, 1, 1);
    }

    template <int SUB_MODE>
    static inline void compute_short_ctx(
        int q1, int q2, int q3, int mode_id, uint32_t run_len, int ewma_d,
        uint32_t p, uint32_t t35, uint32_t t65, uint32_t t85,
        uint32_t& out_cctx, uint32_t& out_fctx)
    {
        constexpr int sub_cnt = (SUB_MODE == 0) ? 512 : ((SUB_MODE == 1) ? 256 : 64);
        int q2d = q2_detail16(q1, q2, q3, mode_id, run_len, p);
        int pb8 = pos_bin8_fast(p, t35, t65, t85);
        out_cctx = static_cast<uint32_t>(q1 * 16 + q2d);
        uint32_t sub;
        if constexpr (SUB_MODE == 0) {
            int rb = (run_len == 0) ? 0 : ((run_len < 3) ? 1 : ((run_len < 10) ? 2 : 3));
            sub = static_cast<uint32_t>(((q2 & 3) << 7) | ((q3 & 3) << 5) | (rb << 3) | pb8);
        } else if constexpr (SUB_MODE == 1) {
            int vol = (ewma_d >= 16) ? 1 : 0;
            sub = static_cast<uint32_t>((q2d << 4) | (pb8 << 1) | vol);
        } else {
            sub = static_cast<uint32_t>(((q2d >> 1) << 3) | pb8);
        }
        out_fctx = static_cast<uint32_t>(q1 * sub_cnt) + sub;
    }

    template <bool IS_HIFI>
    static inline void compute_long_ctx(
        int q1, int q2, int q3, int mode_id, uint32_t run_len, int ewma_q,
        int rclass, uint32_t p, uint32_t rlen, uint8_t dctx_p,
        int eq_t1, int eq_t2, int eq_t3,
        uint32_t& out_cctx, uint32_t& out_ctxA, uint32_t& out_ctxB, uint32_t& out_ctxC)
    {
        constexpr int subA = IS_HIFI ? 32 : 64;
        constexpr int subB = IS_HIFI ? 32 : 64;
        constexpr int subC = IS_HIFI ? 64 : 68;
        int q2r = q2_rel4(q1, q2, run_len);
        out_cctx = static_cast<uint32_t>(q1 * 4 + q2r);
        int eq4 = (ewma_q >= eq_t2) ? ((ewma_q >= eq_t3) ? 3 : 2) : ((ewma_q >= eq_t1) ? 1 : 0);
        int sA, sB;
        if constexpr (!IS_HIFI) {
            int q2s = (q1 == q2) ? (run_len >= 2 ? 0 : 1)
                    : ((q2 > q1) ? (q2 - q1 <= 2 ? 2 : 3)
                                 : (q1 - q2 <= 2 ? 4 : (q1 - q2 <= 5 ? 5 : 6)));
            if (p < 8 || p + 8 >= rlen) q2s = 7;
            sA = (q2s << 3) | rclass;
            int q3r = (q2 == q3) ? 0 : ((q3 > q2) ? ((q3 - q2 <= 2) ? 1 : 2) : 3);
            sB = (eq4 << 4) | (q2r << 2) | q3r;
        } else {
            int q2m = (q1 == q2) ? 0 : ((q2 == mode_id) ? 1 : ((q2 > q1) ? 2 : 3));
            sA = (q2m << 3) | rclass;
            sB = (eq4 << 3) | (q2m << 1) | (q3 == mode_id ? 1 : 0);
        }
        out_ctxA = static_cast<uint32_t>(q1 * subA + sA);
        out_ctxB = static_cast<uint32_t>(q1 * subB + sB);
        out_ctxC = static_cast<uint32_t>(q1 * subC + dctx_p);
    }

    template <int SUB_MODE>
    void encode_short_impl(
        RangeEncoder& rc, const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        const uint8_t* char_to_id, int q_alpha, int mode_id)
    {
        for (const auto& rec : records) {
            const uint8_t* seq = raw_data + rec.seq.off;
            const uint8_t* qual = raw_data + rec.qual.off;
            const uint32_t rlen = rec.qual.len;
            if (rlen == 0) continue;
            const uint32_t eff_len = std::max<uint32_t>(1, rlen);
            const uint32_t t35 = (35u * eff_len + 99u) / 100u;
            const uint32_t t65 = (65u * eff_len + 99u) / 100u;
            const uint32_t t85 = (85u * eff_len + 99u) / 100u;
            int q1 = mode_id, q2 = mode_id, q3 = mode_id;
            uint32_t run_len = 0;
            int ewma_d = 0;

            for (uint32_t p = 0; p < rlen; ++p) {
                int q = char_to_id[qual[p]];
                if (__builtin_expect(seq[p] == 'N' || seq[p] == 'n', 0)) {
                    uint32_t nctx = (p == 0) ? 0u : 1u;
                    uint16_t* ncdf = cdf_N.ptr_of(nctx);
                    if (__builtin_expect(ncdf[q_alpha] == 0, 0)) ncdf = cdf_N.init_laplace(nctx, 0);
                    cdf_N.encode_cdf_only(rc, ncdf, nctx, q);
                } else {
                    uint32_t cctx, fctx;
                    compute_short_ctx<SUB_MODE>(q1, q2, q3, mode_id, run_len, ewma_d, p, t35, t65, t85, cctx, fctx);
                    uint16_t cobs = cdf_o1.obs[cctx];
                    if (__builtin_expect(cobs >= 20, 1)) {
                        uint16_t* fcdf = cdf_A.ptr_of(fctx);
                        if (__builtin_expect(fcdf[q_alpha] == 0, 0)) {
                            fcdf = cdf_A.init_from_prior(fctx, cdf_o1.ptr_of(cctx));
                        }
                        cdf_A.encode_cdf_only(rc, fcdf, fctx, q);
                        if (__builtin_expect(cobs < 256, 0)) {
                            cdf_o1.update_ptr(cdf_o1.ptr_of(cctx), cctx, q);
                        }
                    } else {
                        uint16_t* ccdf = (cobs != 0) ? cdf_o1.ptr_of(cctx) : cdf_o1.init_laplace(cctx, q1);
                        cdf_o1.encode_ptr(rc, ccdf, cctx, q);
                    }
                }

                int diff = std::abs(q - q1);
                if (q == q1) ++run_len;
                else run_len = 0;
                ewma_d += ((diff * 16) - ewma_d) >> 3;
                q3 = q2; q2 = q1; q1 = q;
            }
        }
    }

    template <bool IS_HIFI>
    void encode_long_impl(
        RangeEncoder& rc, const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        const uint8_t* char_to_id, int q_alpha, int mode_id)
    {
        constexpr int subC = IS_HIFI ? 64 : 68;
        const int eq_t1 = q_alpha * 4;
        const int eq_t2 = q_alpha * 8;
        const int eq_t3 = q_alpha * 12;

        int wmA = 3, wmB = 3, wmC = 2;
        int32_t lpA = -1024, lpB = -1024, lpC = -1024;
        uint64_t step_ctr = 0;
        std::vector<uint8_t> dctx_buf;

        for (const auto& rec : records) {
            const uint8_t* seq = raw_data + rec.seq.off;
            const uint8_t* qual = raw_data + rec.qual.off;
            const uint32_t rlen = rec.qual.len;
            if (rlen == 0) continue;

            int rclass = 4;
            if (rlen >= 24) {
                uint64_t qsum = 0;
                for (uint32_t i = 0; i < rlen; ++i) qsum += char_to_id[qual[i]];
                rclass = compute_rclass8(qsum, rlen, q_alpha);
                rclass_cdf.encode(rc, rclass);
            }

            if constexpr (IS_HIFI) compute_dna_hp64(seq, rlen, dctx_buf);
            else compute_dna_3mer68(seq, rlen, dctx_buf);
            const uint8_t* dctx_ptr = dctx_buf.data();

            int q1 = mode_id, q2 = mode_id, q3 = mode_id;
            uint32_t run_len = 0;
            int ewma_q = (rclass * 2 + 1) * q_alpha;

            for (uint32_t p = 0; p < rlen; ++p) {
                int q = char_to_id[qual[p]];
                if (__builtin_expect(p + 1 < rlen, 1)) {
                    uint32_t next_ctxC = static_cast<uint32_t>(q * subC + dctx_ptr[p + 1]);
                    __builtin_prefetch(cdf_C.ptr_of(next_ctxC), 1, 1);
                }

                if (__builtin_expect(seq[p] == 'N' || seq[p] == 'n', 0)) {
                    uint32_t nctx = (p == 0) ? 0u : 1u;
                    uint16_t* ncdf = cdf_N.ptr_of(nctx);
                    if (__builtin_expect(ncdf[q_alpha] == 0, 0)) ncdf = cdf_N.init_laplace(nctx, 0);
                    cdf_N.encode_cdf_only(rc, ncdf, nctx, q);
                } else {
                    uint32_t cctx, ctxA, ctxB, ctxC;
                    compute_long_ctx<IS_HIFI>(q1, q2, q3, mode_id, run_len, ewma_q, rclass, p, rlen, dctx_ptr[p],
                                              eq_t1, eq_t2, eq_t3, cctx, ctxA, ctxB, ctxC);
                    uint16_t cobs = cdf_o1.obs[cctx];
                    if (__builtin_expect(cobs < 20, 0)) {
                        uint16_t* ccdf = (cobs != 0) ? cdf_o1.ptr_of(cctx) : cdf_o1.init_laplace(cctx, q1);
                        cdf_o1.encode_ptr(rc, ccdf, cctx, q);
                    } else {
                        uint16_t* pA = cdf_A.ptr_of(ctxA);
                        uint16_t* pB = cdf_B.ptr_of(ctxB);
                        uint16_t* pC = cdf_C.ptr_of(ctxC);
                        if (__builtin_expect(pA[q_alpha] == 0, 0)) pA = cdf_A.init_from_prior(ctxA, cdf_o1.ptr_of(cctx));
                        if (__builtin_expect(pB[q_alpha] == 0, 0)) pB = cdf_B.init_from_prior(ctxB, cdf_o1.ptr_of(cctx));
                        if (__builtin_expect(pC[q_alpha] == 0, 0)) pC = cdf_C.init_from_prior(ctxC, cdf_o1.ptr_of(cctx));

                        FastCDFPool::encode_mix3_pow2(rc, pA, static_cast<uint16_t>(wmA),
                                                          pB, static_cast<uint16_t>(wmB),
                                                          pC, static_cast<uint16_t>(wmC), q);

                        uint32_t prA = static_cast<uint32_t>(pA[q + 1] - pA[q]);
                        uint32_t prB = static_cast<uint32_t>(pB[q + 1] - pB[q]);
                        uint32_t prC = static_cast<uint32_t>(pC[q + 1] - pC[q]);
                        lpA += (log2_q8[prA] - lpA) >> 6;
                        lpB += (log2_q8[prB] - lpB) >> 6;
                        lpC += (log2_q8[prC] - lpC) >> 6;

                        cdf_A.update_cdf_only(pA, ctxA, q);
                        cdf_B.update_cdf_only(pB, ctxB, q);
                        cdf_C.update_cdf_only(pC, ctxC, q);
                        if (__builtin_expect(cobs < 256, 0)) cdf_o1.update_ptr(cdf_o1.ptr_of(cctx), cctx, q);

                        if (__builtin_expect((++step_ctr & 63u) == 0, 0)) {
                            update_hedge_weights(lpA, lpB, lpC, wmA, wmB, wmC);
                        }
                    }
                }

                if (q == q1) ++run_len;
                else run_len = 0;
                ewma_q += ((q * 16) - ewma_q) >> 4;
                q3 = q2; q2 = q1; q1 = q;
            }
        }
    }

    void encode_block(
        RangeEncoder& rc,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        const std::vector<uint8_t>& /*mismatch_flags*/,
        std::vector<uint8_t>& out_alphabet,
        uint8_t& out_mode_sym)
    {
        uint64_t counts[256]{};
        uint64_t total_bases = 0;
        for (const auto& rec : records) {
            const uint8_t* q = raw_data + rec.qual.off;
            uint32_t n = rec.qual.len;
            total_bases += n;
            for (uint32_t i = 0; i < n; ++i) ++counts[q[i]];
        }

        uint8_t char_to_id[256]{};
        out_alphabet.clear();
        uint64_t best_cnt = 0;
        int mode_id = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] > 0) {
                int id = static_cast<int>(out_alphabet.size());
                char_to_id[c] = static_cast<uint8_t>(id);
                out_alphabet.push_back(static_cast<uint8_t>(c));
                if (counts[c] > best_cnt) {
                    best_cnt = counts[c];
                    mode_id = id;
                }
            }
        }
        out_mode_sym = static_cast<uint8_t>(mode_id);
        int q_alpha = static_cast<int>(out_alphabet.size());
        if (q_alpha <= 1) return;

        uint64_t avg_len = records.empty() ? 0 : (total_bases / records.size());
        const bool long_mode = (avg_len > 300 || q_alpha > 64);

        cdf_N.init(q_alpha, 2, 12, 5, false);

        if (!long_mode) {
            int sub_cnt = (q_alpha <= 8) ? 512 : ((q_alpha <= 56) ? 256 : 64);
            int rateO1 = (q_alpha <= 8) ? 6 : 6;
            int rateF  = (q_alpha <= 8) ? 6 : 6;

            cdf_o1.init(q_alpha, static_cast<uint32_t>(q_alpha * 16), 12, rateO1, true);
            cdf_A.init(q_alpha, static_cast<uint32_t>(q_alpha * sub_cnt), 12, rateF, false);

            if (sub_cnt == 512)      encode_short_impl<0>(rc, raw_data, records, char_to_id, q_alpha, mode_id);
            else if (sub_cnt == 256) encode_short_impl<1>(rc, raw_data, records, char_to_id, q_alpha, mode_id);
            else                     encode_short_impl<2>(rc, raw_data, records, char_to_id, q_alpha, mode_id);
            return;
        }

        const bool is_hifi = (q_alpha > 64);
        int subA = is_hifi ? 32 : 64;
        int subB = is_hifi ? 32 : 64;
        int subC = is_hifi ? 64 : 68;

        rclass_cdf.init(8, 16, 4096);
        cdf_o1.init(q_alpha, static_cast<uint32_t>(q_alpha * 4), 11, 6, true);
        cdf_A.init(q_alpha, static_cast<uint32_t>(q_alpha * subA), 11, 6, false);
        cdf_B.init(q_alpha, static_cast<uint32_t>(q_alpha * subB), 11, 6, false);
        cdf_C.init(q_alpha, static_cast<uint32_t>(q_alpha * subC), 11, 6, false);

        if (is_hifi) encode_long_impl<true>(rc, raw_data, records, char_to_id, q_alpha, mode_id);
        else         encode_long_impl<false>(rc, raw_data, records, char_to_id, q_alpha, mode_id);
    }

    static inline void wait_for_read(const std::atomic<uint32_t>* done_ptr, uint32_t ri) {
        if (!done_ptr) return;
        if (__builtin_expect(done_ptr->load(std::memory_order_acquire) > ri, 1)) return;
        for (int spins = 0; spins < 256; ++spins) {
            if (done_ptr->load(std::memory_order_acquire) > ri) return;
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        while (done_ptr->load(std::memory_order_acquire) <= ri) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    template <int SUB_MODE>
    void decode_short_impl(
        RangeDecoder& rc, const std::vector<uint32_t>& lengths,
        const std::vector<uint8_t>& seqs, const uint8_t* alpha_ptr,
        int q_alpha, int mode_id, uint8_t* out_qptr,
        const std::atomic<uint32_t>* dna_reads_done)
    {
        const uint32_t nreads = static_cast<uint32_t>(lengths.size());
        uint64_t g_base = 0;

        for (uint32_t ri = 0; ri < nreads; ++ri) {
            wait_for_read(dna_reads_done, ri);
            uint32_t rlen = lengths[ri];
            if (rlen == 0) continue;
            const uint8_t* seq = seqs.data() + g_base;
            const uint32_t eff_len = std::max<uint32_t>(1, rlen);
            const uint32_t t35 = (35u * eff_len + 99u) / 100u;
            const uint32_t t65 = (65u * eff_len + 99u) / 100u;
            const uint32_t t85 = (85u * eff_len + 99u) / 100u;
            int q1 = mode_id, q2 = mode_id, q3 = mode_id;
            uint32_t run_len = 0;
            int ewma_d = 0;

            for (uint32_t p = 0; p < rlen; ++p, ++g_base) {
                int q = 0;
                if (__builtin_expect(seq[p] == 'N' || seq[p] == 'n', 0)) {
                    uint32_t nctx = (p == 0) ? 0u : 1u;
                    uint16_t* ncdf = cdf_N.ptr_of(nctx);
                    if (__builtin_expect(ncdf[q_alpha] == 0, 0)) ncdf = cdf_N.init_laplace(nctx, 0);
                    q = cdf_N.decode_cdf_only_hint(rc, ncdf, nctx, 0);
                } else {
                    uint32_t cctx, fctx;
                    compute_short_ctx<SUB_MODE>(q1, q2, q3, mode_id, run_len, ewma_d, p, t35, t65, t85, cctx, fctx);
                    uint16_t cobs = cdf_o1.obs[cctx];
                    if (__builtin_expect(cobs >= 20, 1)) {
                        uint16_t* fcdf = cdf_A.ptr_of(fctx);
                        if (__builtin_expect(fcdf[q_alpha] == 0, 0)) {
                            fcdf = cdf_A.init_from_prior(fctx, cdf_o1.ptr_of(cctx));
                        }
                        q = cdf_A.decode_cdf_only_hint(rc, fcdf, fctx, q1);
                        if (__builtin_expect(cobs < 256, 0)) {
                            cdf_o1.update_ptr(cdf_o1.ptr_of(cctx), cctx, q);
                        }
                    } else {
                        uint16_t* ccdf = (cobs != 0) ? cdf_o1.ptr_of(cctx) : cdf_o1.init_laplace(cctx, q1);
                        q = cdf_o1.decode_ptr_hint(rc, ccdf, cctx, q1);
                    }
                }

                out_qptr[g_base] = alpha_ptr[q];
                int diff = std::abs(q - q1);
                if (q == q1) ++run_len;
                else run_len = 0;
                ewma_d += ((diff * 16) - ewma_d) >> 3;
                q3 = q2; q2 = q1; q1 = q;
            }
        }
    }

    template <bool IS_HIFI>
    void decode_long_impl(
        RangeDecoder& rc, const std::vector<uint32_t>& lengths,
        const std::vector<uint8_t>& seqs, const uint8_t* alpha_ptr,
        int q_alpha, int mode_id, uint8_t* out_qptr,
        const std::atomic<uint32_t>* dna_reads_done)
    {
        constexpr int subC = IS_HIFI ? 64 : 68;
        const uint32_t nreads = static_cast<uint32_t>(lengths.size());
        const int stride = cdf_A.stride;
        const int eq_t1 = q_alpha * 4;
        const int eq_t2 = q_alpha * 8;
        const int eq_t3 = q_alpha * 12;

        int wmA = 3, wmB = 3, wmC = 2;
        int32_t lpA = -1024, lpB = -1024, lpC = -1024;
        uint64_t step_ctr = 0;
        std::vector<uint8_t> dctx_buf;
        uint64_t g_base = 0;

        for (uint32_t ri = 0; ri < nreads; ++ri) {
            wait_for_read(dna_reads_done, ri);
            uint32_t rlen = lengths[ri];
            if (rlen == 0) continue;
            const uint8_t* seq = seqs.data() + g_base;

            int rclass = 4;
            if (rlen >= 24) rclass = rclass_cdf.decode(rc);

            if constexpr (IS_HIFI) compute_dna_hp64(seq, rlen, dctx_buf);
            else compute_dna_3mer68(seq, rlen, dctx_buf);
            const uint8_t* dctx_ptr = dctx_buf.data();

            int q1 = mode_id, q2 = mode_id, q3 = mode_id;
            uint32_t run_len = 0;
            int ewma_q = (rclass * 2 + 1) * q_alpha;

            for (uint32_t p = 0; p < rlen; ++p, ++g_base) {
                int q = 0;
                if (__builtin_expect(seq[p] == 'N' || seq[p] == 'n', 0)) {
                    uint32_t nctx = (p == 0) ? 0u : 1u;
                    uint16_t* ncdf = cdf_N.ptr_of(nctx);
                    if (__builtin_expect(ncdf[q_alpha] == 0, 0)) ncdf = cdf_N.init_laplace(nctx, 0);
                    q = cdf_N.decode_cdf_only_hint(rc, ncdf, nctx, 0);
                } else {
                    uint32_t cctx, ctxA, ctxB, ctxC;
                    compute_long_ctx<IS_HIFI>(q1, q2, q3, mode_id, run_len, ewma_q, rclass, p, rlen, dctx_ptr[p],
                                              eq_t1, eq_t2, eq_t3, cctx, ctxA, ctxB, ctxC);
                    uint16_t cobs = cdf_o1.obs[cctx];
                    if (__builtin_expect(cobs < 20, 0)) {
                        uint16_t* ccdf = (cobs != 0) ? cdf_o1.ptr_of(cctx) : cdf_o1.init_laplace(cctx, q1);
                        q = cdf_o1.decode_ptr_hint(rc, ccdf, cctx, q1);
                    } else {
                        uint16_t* pA = cdf_A.ptr_of(ctxA);
                        uint16_t* pB = cdf_B.ptr_of(ctxB);
                        uint16_t* pC = cdf_C.ptr_of(ctxC);
                        if (__builtin_expect(pA[q_alpha] == 0, 0)) pA = cdf_A.init_from_prior(ctxA, cdf_o1.ptr_of(cctx));
                        if (__builtin_expect(pB[q_alpha] == 0, 0)) pB = cdf_B.init_from_prior(ctxB, cdf_o1.ptr_of(cctx));
                        if (__builtin_expect(pC[q_alpha] == 0, 0)) pC = cdf_C.init_from_prior(ctxC, cdf_o1.ptr_of(cctx));

                        q = FastCDFPool::decode_mix3_pow2_hint(rc, q_alpha, stride,
                                                               pA, static_cast<uint16_t>(wmA),
                                                               pB, static_cast<uint16_t>(wmB),
                                                               pC, static_cast<uint16_t>(wmC), q1);

                        if (__builtin_expect(p + 1 < rlen, 1)) {
                            uint32_t next_ctxC = static_cast<uint32_t>(q * subC + dctx_ptr[p + 1]);
                            __builtin_prefetch(cdf_C.ptr_of(next_ctxC), 1, 1);
                        }

                        uint32_t prA = static_cast<uint32_t>(pA[q + 1] - pA[q]);
                        uint32_t prB = static_cast<uint32_t>(pB[q + 1] - pB[q]);
                        uint32_t prC = static_cast<uint32_t>(pC[q + 1] - pC[q]);
                        lpA += (log2_q8[prA] - lpA) >> 6;
                        lpB += (log2_q8[prB] - lpB) >> 6;
                        lpC += (log2_q8[prC] - lpC) >> 6;

                        cdf_A.update_cdf_only(pA, ctxA, q);
                        cdf_B.update_cdf_only(pB, ctxB, q);
                        cdf_C.update_cdf_only(pC, ctxC, q);
                        if (__builtin_expect(cobs < 256, 0)) cdf_o1.update_ptr(cdf_o1.ptr_of(cctx), cctx, q);

                        if (__builtin_expect((++step_ctr & 63u) == 0, 0)) {
                            update_hedge_weights(lpA, lpB, lpC, wmA, wmB, wmC);
                        }
                    }
                }

                out_qptr[g_base] = alpha_ptr[q];
                if (q == q1) ++run_len;
                else run_len = 0;
                ewma_q += ((q * 16) - ewma_q) >> 4;
                q3 = q2; q2 = q1; q1 = q;
            }
        }
    }

    void decode_block(
        RangeDecoder& rc,
        const std::vector<uint32_t>& lengths,
        const std::vector<uint8_t>& seqs,
        const std::vector<uint8_t>& /*mismatch_flags*/,
        const std::vector<uint8_t>& alphabet,
        uint8_t mode_sym,
        std::vector<uint8_t>& out_quals,
        const std::atomic<uint32_t>* dna_reads_done = nullptr)
    {
        uint64_t total_bases = seqs.size();
        out_quals.resize(total_bases);
        int q_alpha = static_cast<int>(alphabet.size());
        if (q_alpha == 0 || total_bases == 0) return;
        if (q_alpha == 1) {
            std::memset(out_quals.data(), alphabet[0], total_bases);
            return;
        }

        int mode_id = static_cast<int>(mode_sym);
        uint64_t avg_len = lengths.empty() ? 0 : (total_bases / lengths.size());
        const bool long_mode = (avg_len > 300 || q_alpha > 64);

        cdf_N.init(q_alpha, 2, 12, 5, false);

        if (!long_mode) {
            int sub_cnt = (q_alpha <= 8) ? 512 : ((q_alpha <= 56) ? 256 : 64);
            int rateO1 = 6;
            int rateF  = 6;

            cdf_o1.init(q_alpha, static_cast<uint32_t>(q_alpha * 16), 12, rateO1, true);
            cdf_A.init(q_alpha, static_cast<uint32_t>(q_alpha * sub_cnt), 12, rateF, false);

            if (sub_cnt == 512)      decode_short_impl<0>(rc, lengths, seqs, alphabet.data(), q_alpha, mode_id, out_quals.data(), dna_reads_done);
            else if (sub_cnt == 256) decode_short_impl<1>(rc, lengths, seqs, alphabet.data(), q_alpha, mode_id, out_quals.data(), dna_reads_done);
            else                     decode_short_impl<2>(rc, lengths, seqs, alphabet.data(), q_alpha, mode_id, out_quals.data(), dna_reads_done);
            return;
        }

        const bool is_hifi = (q_alpha > 64);
        int subA = is_hifi ? 32 : 64;
        int subB = is_hifi ? 32 : 64;
        int subC = is_hifi ? 64 : 68;

        rclass_cdf.init(8, 16, 4096);
        cdf_o1.init(q_alpha, static_cast<uint32_t>(q_alpha * 4), 11, 6, true);
        cdf_A.init(q_alpha, static_cast<uint32_t>(q_alpha * subA), 11, 6, false);
        cdf_B.init(q_alpha, static_cast<uint32_t>(q_alpha * subB), 11, 6, false);
        cdf_C.init(q_alpha, static_cast<uint32_t>(q_alpha * subC), 11, 6, false);

        if (is_hifi) decode_long_impl<true>(rc, lengths, seqs, alphabet.data(), q_alpha, mode_id, out_quals.data(), dna_reads_done);
        else         decode_long_impl<false>(rc, lengths, seqs, alphabet.data(), q_alpha, mode_id, out_quals.data(), dna_reads_done);
    }
};

} // namespace helixz

