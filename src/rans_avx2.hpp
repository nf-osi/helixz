#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <immintrin.h>

namespace helixz {

// ============================================================================
// 8-Way AVX2 Interleaved 2-Pass Static Alias-Table rANS Quality Codec
// (arXiv:1402.3392 Giesen, arXiv:2306.12141 Recoil, arXiv:2201.02514)
//   - 12-bit power-of-2 quantized CDFs (M = 4096) per (q1, q2_rel6) context
//   - 8 independent 32-bit rANS lanes decoded in AVX2 lockstep
//   - O(1) direct 4096-entry lookup table per active context:
//     ZERO CDF search and ZERO per-base CDF updates during decode!
//   - 100% independent of DNA stream => zero pipeline stalls on decode!
// ============================================================================
struct RansAvx2QualCodec {
    static constexpr uint32_t SCALE_BITS = 12;
    static constexpr uint32_t M = 1u << SCALE_BITS; // 4096
    static constexpr uint32_t MASK = M - 1u;
    static constexpr uint32_t RANS_L = 1u << 16;
    static constexpr int LANES = 8;

    static inline const uint64_t* get_rcp52() {
        static const struct RcpTbl {
            uint64_t v[M + 1];
            RcpTbl() {
                v[0] = 0;
                for (uint32_t f = 1; f <= M; ++f) {
                    v[f] = ((1ULL << 52) + f - 1) / f;
                }
            }
        } tbl;
        return tbl.v;
    }

    static inline uint32_t q2_bucket6(int q1, int q2, uint32_t run_len) {
        if (q1 == q2) return (run_len >= 2) ? 0u : 1u;
        if (q2 > q1)  return (q2 - q1 <= 2) ? 2u : 3u;
        return (q1 - q2 <= 2) ? 4u : 5u;
    }

    // Normalize raw counts[0..nsym-1] into exact power-of-2 frequencies summing to M=4096
    // Every symbol with count > 0 gets freq >= 1.
    static void normalize_counts(const uint64_t* cnt, int nsym, uint16_t* freq_out) {
        uint64_t tot = 0;
        int nonzero = 0;
        for (int s = 0; s < nsym; ++s) {
            tot += cnt[s];
            if (cnt[s] > 0) ++nonzero;
        }
        if (tot == 0) {
            std::memset(freq_out, 0, static_cast<size_t>(nsym) * sizeof(uint16_t));
            return;
        }
        uint32_t sum = 0;
        int max_s = 0;
        uint64_t max_c = 0;
        uint32_t budget = M - static_cast<uint32_t>(nonzero);
        for (int s = 0; s < nsym; ++s) {
            if (cnt[s] == 0) {
                freq_out[s] = 0;
            } else {
                uint32_t f = 1u + static_cast<uint32_t>((cnt[s] * budget) / tot);
                freq_out[s] = static_cast<uint16_t>(f);
                sum += f;
                if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
            }
        }
        if (sum < M) {
            freq_out[max_s] = static_cast<uint16_t>(freq_out[max_s] + (M - sum));
        } else if (sum > M) {
            uint32_t excess = sum - M;
            while (excess > 0) {
                int best = -1;
                uint16_t bf = 1;
                for (int s = 0; s < nsym; ++s) {
                    if (freq_out[s] > bf) { bf = freq_out[s]; best = s; }
                }
                uint32_t take = std::min<uint32_t>(excess, static_cast<uint32_t>(freq_out[best] - 1));
                freq_out[best] = static_cast<uint16_t>(freq_out[best] - take);
                excess -= take;
            }
        }
    }

    static inline void put_u16(std::vector<uint8_t>& out, uint16_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>(v >> 8));
    }
    static inline void put_u32(std::vector<uint8_t>& out, uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>(v >> 24));
    }
    static inline uint16_t get_u16(const uint8_t*& p) {
        uint16_t v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
        p += 2;
        return v;
    }
    static inline uint32_t get_u32(const uint8_t*& p) {
        uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
                   | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        p += 4;
        return v;
    }

    static void encode_block(
        std::vector<uint8_t>& out,
        const uint8_t* raw_data,
        const std::vector<FastqRecordView>& records,
        uint64_t total_bases,
        std::vector<uint8_t>& out_alphabet,
        uint8_t& out_mode_sym)
    {
        uint64_t counts[256]{};
        for (const auto& rec : records) {
            const uint8_t* q = raw_data + rec.qual.off;
            uint32_t n = rec.qual.len;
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
                if (counts[c] > best_cnt) { best_cnt = counts[c]; mode_id = id; }
            }
        }
        out_mode_sym = static_cast<uint8_t>(mode_id);
        int A = static_cast<int>(out_alphabet.size());
        out.clear();
        if (A <= 1 || total_bases == 0) return;

        // Flatten mapped quality IDs
        std::vector<uint8_t> qids(total_bases);
        size_t pos = 0;
        for (const auto& rec : records) {
            const uint8_t* q = raw_data + rec.qual.off;
            uint32_t n = rec.qual.len;
            for (uint32_t i = 0; i < n; ++i) qids[pos++] = char_to_id[q[i]];
        }

        const size_t seg = total_bases / LANES;
        const size_t rem = total_bases - seg * LANES;
        const uint32_t num_ctx = static_cast<uint32_t>(A * 6);

        // Pass 1: Collect context histograms + precompute per-position context IDs
        std::vector<uint64_t> hist(static_cast<size_t>(num_ctx) * A, 0);
        std::vector<uint16_t> ctx_ids(seg * LANES);
        for (int k = 0; k < LANES; ++k) {
            const uint8_t* sp = qids.data() + k * seg;
            uint16_t* cp = ctx_ids.data() + k * seg;
            int q1 = mode_id, q2 = mode_id;
            uint32_t run = 0;
            for (size_t i = 0; i < seg; ++i) {
                uint32_t c = static_cast<uint32_t>(q1 * 6) + q2_bucket6(q1, q2, run);
                cp[i] = static_cast<uint16_t>(c);
                int q = sp[i];
                ++hist[static_cast<size_t>(c) * A + q];
                run = (q == q1) ? (run + 1) : 0;
                q2 = q1; q1 = q;
            }
        }

        // Build normalized power-of-2 freq & start tables per active context
        std::vector<uint16_t> freqs(static_cast<size_t>(num_ctx) * A, 0);
        std::vector<uint16_t> starts(static_cast<size_t>(num_ctx) * A, 0);
        std::vector<uint16_t> active_ctxs;
        active_ctxs.reserve(num_ctx);
        for (uint32_t c = 0; c < num_ctx; ++c) {
            uint64_t tot = 0;
            const uint64_t* hc = hist.data() + static_cast<size_t>(c) * A;
            for (int s = 0; s < A; ++s) tot += hc[s];
            if (tot == 0) continue;
            active_ctxs.push_back(static_cast<uint16_t>(c));
            uint16_t* fc = freqs.data() + static_cast<size_t>(c) * A;
            uint16_t* sc = starts.data() + static_cast<size_t>(c) * A;
            normalize_counts(hc, A, fc);
            uint16_t acc = 0;
            for (int s = 0; s < A; ++s) {
                sc[s] = acc;
                acc = static_cast<uint16_t>(acc + fc[s]);
            }
        }

        // Pass 2: 8-way interleaved reverse rANS encode into word stream
        const uint64_t* rcp = get_rcp52();
        uint32_t st[LANES];
        for (int k = 0; k < LANES; ++k) st[k] = RANS_L;

        std::vector<uint16_t> words;
        words.reserve(total_bases / 4 + 1024);

        for (size_t i = seg; i-- > 0;) {
            for (int k = LANES - 1; k >= 0; --k) {
                size_t idx = static_cast<size_t>(k) * seg + i;
                uint32_t c = ctx_ids[idx];
                int s = qids[idx];
                uint32_t f = freqs[static_cast<size_t>(c) * A + s];
                uint32_t beg = starts[static_cast<size_t>(c) * A + s];
                uint32_t x = st[k];
                uint64_t x_max = static_cast<uint64_t>(f) << 20;
                if (static_cast<uint64_t>(x) >= x_max) {
                    words.push_back(static_cast<uint16_t>(x & 0xFFFFu));
                    x >>= 16;
                }
                uint32_t q = static_cast<uint32_t>((static_cast<__uint128_t>(x) * rcp[f]) >> 52);
                uint32_t r = x - q * f;
                st[k] = (q << SCALE_BITS) + beg + r;
            }
        }

        // Serialize header: magic(1) + n_active(2) + compact sparse tables + rem(1) + tail + states(32) + nwords(4) + words(reversed)
        out.reserve(64 + active_ctxs.size() * 16 + words.size() * 2);
        out.push_back(0xA8); // AVX2 8-way rANS magic
        put_u16(out, static_cast<uint16_t>(active_ctxs.size()));
        for (uint16_t c : active_ctxs) {
            put_u16(out, c);
            const uint16_t* fc = freqs.data() + static_cast<size_t>(c) * A;
            uint8_t nnz = 0;
            for (int s = 0; s < A; ++s) if (fc[s] > 0) ++nnz;
            out.push_back(nnz);
            for (int s = 0; s < A; ++s) {
                if (fc[s] > 0) {
                    out.push_back(static_cast<uint8_t>(s));
                    put_u16(out, fc[s]);
                }
            }
        }
        out.push_back(static_cast<uint8_t>(rem));
        for (size_t i = 0; i < rem; ++i) out.push_back(qids[seg * LANES + i]);
        for (int k = 0; k < LANES; ++k) put_u32(out, st[k]);
        put_u32(out, static_cast<uint32_t>(words.size()));
        for (size_t i = words.size(); i-- > 0;) put_u16(out, words[i]);
    }

    static bool decode_block(
        const uint8_t* data, size_t size,
        uint64_t total_bases,
        const std::vector<uint8_t>& alphabet,
        uint8_t mode_sym,
        std::vector<uint8_t>& out_quals)
    {
        out_quals.resize(total_bases);
        int A = static_cast<int>(alphabet.size());
        if (A == 0 || total_bases == 0) return true;
        if (A == 1) {
            std::memset(out_quals.data(), alphabet[0], total_bases);
            return true;
        }
        const uint8_t* p = data;
        const uint8_t* end = data + size;
        if (p >= end || *p++ != 0xA8) return false;
        if (p + 2 > end) return false;
        uint16_t n_active = get_u16(p);

        const uint32_t num_ctx = static_cast<uint32_t>(A * 6);
        std::vector<int32_t> ctx_to_lut(num_ctx, -1);
        // Flat LUT table: active_idx * 4096 entries, each packing:
        // bits 0..12 = freq (1..4096), bits 13..24 = start (0..4095), bits 25..31 = sym (0..127)
        std::vector<uint32_t> sym_lut(static_cast<size_t>(n_active) * M);

        for (uint16_t ai = 0; ai < n_active; ++ai) {
            if (p + 3 > end) return false;
            uint16_t c = get_u16(p);
            uint8_t nnz = *p++;
            if (c >= num_ctx) return false;
            ctx_to_lut[c] = static_cast<int32_t>(ai);
            uint32_t* lut = sym_lut.data() + static_cast<size_t>(ai) * M;
            uint32_t acc = 0;
            for (uint8_t j = 0; j < nnz; ++j) {
                if (p + 3 > end) return false;
                uint8_t s = *p++;
                uint16_t f = get_u16(p);
                uint32_t packed = static_cast<uint32_t>(f) | (acc << 13) | (static_cast<uint32_t>(s) << 25);
                for (uint32_t t = 0; t < f; ++t) lut[acc + t] = packed;
                acc += f;
            }
        }

        if (p + 1 > end) return false;
        uint8_t rem = *p++;
        const size_t seg = total_bases / LANES;
        if (p + rem + LANES * 4 + 4 > end) return false;

        const uint8_t* alpha_ptr = alphabet.data();
        uint8_t* dst = out_quals.data();
        for (size_t i = 0; i < rem; ++i) dst[seg * LANES + i] = alpha_ptr[*p++];

        alignas(32) uint32_t st[LANES];
        for (int k = 0; k < LANES; ++k) st[k] = get_u32(p);
        uint32_t nwords = get_u32(p);
        if (p + static_cast<size_t>(nwords) * 2 > end) return false;
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(p);

        int mode_id = static_cast<int>(mode_sym);
        int q1[LANES], q2[LANES];
        uint32_t run[LANES];
        uint8_t* outp[LANES];
        for (int k = 0; k < LANES; ++k) {
            q1[k] = mode_id; q2[k] = mode_id; run[k] = 0;
            outp[k] = dst + static_cast<size_t>(k) * seg;
        }

        const uint32_t* lut_base = sym_lut.data();
        const int32_t* c2l = ctx_to_lut.data();

#ifdef __AVX2__
        __m256i vstate = _mm256_load_si256(reinterpret_cast<const __m256i*>(st));
        const __m256i vmask12 = _mm256_set1_epi32(static_cast<int>(MASK));
        const __m256i vmask13 = _mm256_set1_epi32(0x1FFF);
        alignas(32) uint32_t slots[LANES];
        alignas(32) uint32_t packed_arr[LANES];

        for (size_t i = 0; i < seg; ++i) {
            __m256i vslot = _mm256_and_si256(vstate, vmask12);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slots), vslot);

            for (int k = 0; k < LANES; ++k) {
                uint32_t c = static_cast<uint32_t>(q1[k] * 6) + q2_bucket6(q1[k], q2[k], run[k]);
                uint32_t entry = lut_base[(static_cast<size_t>(c2l[c]) << SCALE_BITS) + slots[k]];
                packed_arr[k] = entry;
                int s = static_cast<int>(entry >> 25);
                outp[k][i] = alpha_ptr[s];
                run[k] = (s == q1[k]) ? (run[k] + 1) : 0;
                q2[k] = q1[k]; q1[k] = s;
            }

            __m256i vp = _mm256_load_si256(reinterpret_cast<const __m256i*>(packed_arr));
            __m256i vfreq = _mm256_and_si256(vp, vmask13);
            __m256i vstart = _mm256_and_si256(_mm256_srli_epi32(vp, 13), vmask12);
            __m256i vq = _mm256_srli_epi32(vstate, SCALE_BITS);
            vstate = _mm256_sub_epi32(_mm256_add_epi32(_mm256_mullo_epi32(vfreq, vq), vslot), vstart);

            _mm256_store_si256(reinterpret_cast<__m256i*>(st), vstate);
            bool any_renorm = false;
            for (int k = 0; k < LANES; ++k) {
                if (st[k] < RANS_L) {
                    st[k] = (st[k] << 16) | *wp++;
                    any_renorm = true;
                }
            }
            if (any_renorm) vstate = _mm256_load_si256(reinterpret_cast<const __m256i*>(st));
        }
#else
        for (size_t i = 0; i < seg; ++i) {
            for (int k = 0; k < LANES; ++k) {
                uint32_t slot = st[k] & MASK;
                uint32_t c = static_cast<uint32_t>(q1[k] * 6) + q2_bucket6(q1[k], q2[k], run[k]);
                uint32_t entry = lut_base[(static_cast<size_t>(c2l[c]) << SCALE_BITS) + slot];
                uint32_t f = entry & 0x1FFFu;
                uint32_t beg = (entry >> 13) & MASK;
                int s = static_cast<int>(entry >> 25);
                outp[k][i] = alpha_ptr[s];
                run[k] = (s == q1[k]) ? (run[k] + 1) : 0;
                q2[k] = q1[k]; q1[k] = s;
                st[k] = f * (st[k] >> SCALE_BITS) + slot - beg;
                if (st[k] < RANS_L) st[k] = (st[k] << 16) | *wp++;
            }
        }
#endif
        return true;
    }
};

} // namespace helixz
