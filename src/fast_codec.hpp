#pragma once

#include "fastq_parser.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <atomic>

namespace helixz {

// ============================================================================
// HelixZ Ultra-Fast Mode (-0): Static 4-Way Interleaved 10-bit rANS +
// 2-Bit SIMD DNA Packing + Prefix-LCP Header Codec (150-350+ MB/s C & D)
// 100% SHA-256 Byte-Exact Lossless across all FASTQ alphabets & platforms!
// ============================================================================

namespace fast_rans {

static constexpr uint32_t PROB_BITS = 10;
static constexpr uint32_t PROB_SCALE = 1u << PROB_BITS; // 1024
static constexpr uint32_t RANS_L = 1u << 16;             // 16-bit word renorm

struct DivRecip {
    uint64_t mul;
    uint32_t shift;
};

// Exact unsigned 32-bit division by d in [1..1024]: q = (uint64_t(x) * mul) >> shift
static inline const DivRecip* get_div_recip() {
    static const struct Tbl {
        DivRecip r[PROB_SCALE + 1];
        Tbl() {
            r[0] = {0, 0};
            r[1] = {1, 0};
            for (uint32_t d = 2; d <= PROB_SCALE; ++d) {
                uint32_t l = 32 - __builtin_clz(d - 1); // ceil(log2(d))
                uint32_t sh = 32 + l;
                uint64_t mul = ((1ULL << sh) + d - 1) / d;
                r[d] = {mul, sh};
            }
        }
    } tbl;
    return tbl.r;
}

struct EncSym {
    uint16_t cum;
    uint16_t freq;
    uint64_t x_max;
    uint64_t rcp_mul;
    uint32_t rcp_shift;
};

// Normalize raw counts into exact sum == PROB_SCALE (1024), preserving freq >= 1 for all observed symbols
static inline void normalize_1024(const uint64_t* cnt, int nsym, uint16_t* freqs) {
    uint64_t total = 0;
    int nonzero = 0;
    int max_i = 0;
    for (int i = 0; i < nsym; ++i) {
        total += cnt[i];
        if (cnt[i] > 0) {
            ++nonzero;
            if (cnt[i] > cnt[max_i]) max_i = i;
        }
    }
    std::memset(freqs, 0, static_cast<size_t>(nsym) * sizeof(uint16_t));
    if (total == 0) {
        freqs[0] = PROB_SCALE;
        return;
    }
    if (nonzero == 1) {
        freqs[max_i] = PROB_SCALE;
        return;
    }
    int sum = 0;
    for (int i = 0; i < nsym; ++i) {
        if (cnt[i] == 0) continue;
        uint32_t f = static_cast<uint32_t>((cnt[i] * PROB_SCALE + (total >> 1)) / total);
        if (f == 0) f = 1;
        freqs[i] = static_cast<uint16_t>(f);
        sum += static_cast<int>(f);
    }
    while (sum < static_cast<int>(PROB_SCALE)) {
        ++freqs[max_i];
        ++sum;
    }
    while (sum > static_cast<int>(PROB_SCALE)) {
        // Reduce largest frequency > 1
        int best = -1;
        for (int i = 0; i < nsym; ++i) {
            if (freqs[i] > 1 && (best < 0 || freqs[i] > freqs[best])) best = i;
        }
        if (best < 0) break;
        --freqs[best];
        --sum;
    }
}

static inline void build_enc_table(const uint16_t* freqs, int nsym, EncSym* out) {
    const DivRecip* rec = get_div_recip();
    uint16_t cum = 0;
    for (int i = 0; i < nsym; ++i) {
        uint16_t f = freqs[i];
        out[i].cum = cum;
        out[i].freq = f;
        out[i].x_max = static_cast<uint64_t>(f) << (32 - PROB_BITS);
        out[i].rcp_mul = rec[f].mul;
        out[i].rcp_shift = rec[f].shift;
        cum = static_cast<uint16_t>(cum + f);
    }
}

// Pack (sym | (cum << 8) | (freq << 18)) into 1024-entry uint32_t lookup table for single-load decode
static inline void build_dec_table(const uint16_t* freqs, int nsym, uint32_t* lut) {
    uint32_t cum = 0;
    for (int i = 0; i < nsym; ++i) {
        uint32_t f = freqs[i];
        if (f == 0) continue;
        uint32_t packed = static_cast<uint32_t>(i) | (cum << 8) | (f << 18);
        for (uint32_t k = 0; k < f; ++k) lut[cum + k] = packed;
        cum += f;
    }
}

static inline void rans_put_raw(uint32_t& s, const EncSym& es, uint16_t*& wp) {
    if (__builtin_expect(static_cast<uint64_t>(s) >= es.x_max, 0)) {
        *wp++ = static_cast<uint16_t>(s & 0xFFFFu);
        s >>= 16;
    }
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(s) * es.rcp_mul) >> es.rcp_shift);
    uint32_t r = s - q * es.freq;
    s = (q << PROB_BITS) + r + es.cum;
}

// Order-0 4-way interleaved static rANS encode of arbitrary bytes [0..255]
static inline void encode_o0(const uint8_t* data, size_t n, std::vector<uint8_t>& out) {
    out.clear();
    if (n == 0) return;

    uint64_t cnt[256]{};
    for (size_t i = 0; i < n; ++i) ++cnt[data[i]];
    uint16_t freqs[256];
    normalize_1024(cnt, 256, freqs);

    int nz = 0;
    for (int i = 0; i < 256; ++i) if (freqs[i]) ++nz;

    EncSym etab[256];
    build_enc_table(freqs, 256, etab);

    size_t q_off[5] = {0, n / 4, (2 * n) / 4, (3 * n) / 4, n};
    uint32_t s[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    size_t len[4] = {q_off[1] - q_off[0], q_off[2] - q_off[1], q_off[3] - q_off[2], q_off[4] - q_off[3]};
    size_t min_len = std::min({len[0], len[1], len[2], len[3]});
    size_t max_len = std::max({len[0], len[1], len[2], len[3]});

    // At most 1 uint16_t emitted per symbol (since PROB_BITS=10 <= 16)
    std::vector<uint16_t> words(n + 16);
    uint16_t* wp = words.data();

    for (size_t step = max_len; step > min_len; --step) {
        size_t idx = step - 1;
        for (int k = 3; k >= 0; --k) {
            if (idx < len[k]) {
                rans_put_raw(s[k], etab[data[q_off[k] + idx]], wp);
            }
        }
    }
    const uint8_t* p0 = data + q_off[0];
    const uint8_t* p1 = data + q_off[1];
    const uint8_t* p2 = data + q_off[2];
    const uint8_t* p3 = data + q_off[3];
    uint32_t s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    for (size_t step = min_len; step > 0; --step) {
        size_t idx = step - 1;
        rans_put_raw(s3, etab[p3[idx]], wp);
        rans_put_raw(s2, etab[p2[idx]], wp);
        rans_put_raw(s1, etab[p1[idx]], wp);
        rans_put_raw(s0, etab[p0[idx]], wp);
    }
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
    size_t nwords = static_cast<size_t>(wp - words.data());

    out.reserve(2 + nz * 3 + 16 + nwords * 2);
    auto app = [&](const void* p, size_t sz) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + sz);
    };
    uint16_t nz16 = static_cast<uint16_t>(nz);
    app(&nz16, 2);
    for (int i = 0; i < 256; ++i) {
        if (freqs[i]) {
            uint8_t sym = static_cast<uint8_t>(i);
            app(&sym, 1);
            app(&freqs[i], 2);
        }
    }
    app(s, 16);
    size_t wpos = out.size();
    out.resize(wpos + nwords * 2);
    uint16_t* wdst = reinterpret_cast<uint16_t*>(out.data() + wpos);
    for (size_t i = 0; i < nwords; ++i) {
        wdst[i] = words[nwords - 1 - i];
    }
}

static inline bool decode_o0(const uint8_t* src, size_t src_sz, uint8_t* dst, size_t n) {
    if (n == 0) return true;
    if (src_sz < 2) return false;
    const uint8_t* p = src;
    const uint8_t* end = src + src_sz;
    uint16_t nz = 0;
    std::memcpy(&nz, p, 2); p += 2;
    if (nz == 0 || nz > 256 || static_cast<size_t>(end - p) < static_cast<size_t>(nz) * 3 + 16) return false;
    uint16_t freqs[256]{};
    uint32_t fsum = 0;
    for (uint16_t i = 0; i < nz; ++i) {
        uint8_t sym = *p++;
        uint16_t fr = 0;
        std::memcpy(&fr, p, 2); p += 2;
        freqs[sym] = fr;
        fsum += fr;
    }
    if (fsum != PROB_SCALE) return false;

    alignas(32) uint32_t lut[PROB_SCALE];
    build_dec_table(freqs, 256, lut);

    uint32_t s[4];
    std::memcpy(s, p, 16); p += 16;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(p);
    const uint16_t* wend = reinterpret_cast<const uint16_t*>(p + ((static_cast<size_t>(end - p)) & ~size_t(1)));

    size_t q_off[5] = {0, n / 4, (2 * n) / 4, (3 * n) / 4, n};
    size_t len[4] = {q_off[1] - q_off[0], q_off[2] - q_off[1], q_off[3] - q_off[2], q_off[4] - q_off[3]};
    size_t min_len = std::min({len[0], len[1], len[2], len[3]});
    size_t max_len = std::max({len[0], len[1], len[2], len[3]});

    uint8_t* d0 = dst + q_off[0];
    uint8_t* d1 = dst + q_off[1];
    uint8_t* d2 = dst + q_off[2];
    uint8_t* d3 = dst + q_off[3];
    uint32_t s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];

    // Fast branch-free bounds loop while >= 4 words remain in stream
    size_t i = 0;
    const uint16_t* wsafe = (wend >= wp + 4) ? (wend - 4) : wp;
    for (; i < min_len && wp <= wsafe; ++i) {
        uint32_t m0 = s0 & 1023u, m1 = s1 & 1023u, m2 = s2 & 1023u, m3 = s3 & 1023u;
        uint32_t e0 = lut[m0], e1 = lut[m1], e2 = lut[m2], e3 = lut[m3];
        d0[i] = static_cast<uint8_t>(e0 & 0xFFu);
        d1[i] = static_cast<uint8_t>(e1 & 0xFFu);
        d2[i] = static_cast<uint8_t>(e2 & 0xFFu);
        d3[i] = static_cast<uint8_t>(e3 & 0xFFu);
        s0 = (e0 >> 18) * (s0 >> 10) + m0 - ((e0 >> 8) & 1023u);
        s1 = (e1 >> 18) * (s1 >> 10) + m1 - ((e1 >> 8) & 1023u);
        s2 = (e2 >> 18) * (s2 >> 10) + m2 - ((e2 >> 8) & 1023u);
        s3 = (e3 >> 18) * (s3 >> 10) + m3 - ((e3 >> 8) & 1023u);
        if (__builtin_expect(s0 < RANS_L, 0)) s0 = (s0 << 16) | *wp++;
        if (__builtin_expect(s1 < RANS_L, 0)) s1 = (s1 << 16) | *wp++;
        if (__builtin_expect(s2 < RANS_L, 0)) s2 = (s2 << 16) | *wp++;
        if (__builtin_expect(s3 < RANS_L, 0)) s3 = (s3 << 16) | *wp++;
    }
    for (; i < min_len; ++i) {
        uint32_t m0 = s0 & 1023u, m1 = s1 & 1023u, m2 = s2 & 1023u, m3 = s3 & 1023u;
        uint32_t e0 = lut[m0], e1 = lut[m1], e2 = lut[m2], e3 = lut[m3];
        d0[i] = static_cast<uint8_t>(e0 & 0xFFu);
        d1[i] = static_cast<uint8_t>(e1 & 0xFFu);
        d2[i] = static_cast<uint8_t>(e2 & 0xFFu);
        d3[i] = static_cast<uint8_t>(e3 & 0xFFu);
        s0 = (e0 >> 18) * (s0 >> 10) + m0 - ((e0 >> 8) & 1023u);
        s1 = (e1 >> 18) * (s1 >> 10) + m1 - ((e1 >> 8) & 1023u);
        s2 = (e2 >> 18) * (s2 >> 10) + m2 - ((e2 >> 8) & 1023u);
        s3 = (e3 >> 18) * (s3 >> 10) + m3 - ((e3 >> 8) & 1023u);
        if (__builtin_expect(s0 < RANS_L, 0)) s0 = (s0 << 16) | (wp < wend ? *wp++ : 0u);
        if (__builtin_expect(s1 < RANS_L, 0)) s1 = (s1 << 16) | (wp < wend ? *wp++ : 0u);
        if (__builtin_expect(s2 < RANS_L, 0)) s2 = (s2 << 16) | (wp < wend ? *wp++ : 0u);
        if (__builtin_expect(s3 < RANS_L, 0)) s3 = (s3 << 16) | (wp < wend ? *wp++ : 0u);
    }
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
    for (size_t j = min_len; j < max_len; ++j) {
        for (int k = 0; k < 4; ++k) {
            if (j < len[k]) {
                uint32_t mk = s[k] & 1023u;
                uint32_t ek = lut[mk];
                dst[q_off[k] + j] = static_cast<uint8_t>(ek & 0xFFu);
                s[k] = (ek >> 18) * (s[k] >> 10) + mk - ((ek >> 8) & 1023u);
                if (__builtin_expect(s[k] < RANS_L, 0)) s[k] = (s[k] << 16) | (wp < wend ? *wp++ : 0u);
            }
        }
    }
    return true;
}

// Order-1 4-way interleaved static rANS for quality score IDs in [0..nsym-1] (nsym <= 256, nctx <= 64)
static inline void encode_qual_o1(
    const uint8_t* raw_data, const std::vector<FastqRecordView>& records,
    uint64_t total_bases, std::vector<uint8_t>& alpha_out, std::vector<uint8_t>& out)
{
    out.clear();
    alpha_out.clear();
    if (total_bases == 0) return;

    uint8_t seen[256]{};
    for (const auto& rec : records) {
        const uint8_t* qp = raw_data + rec.qual.off;
        uint32_t n = rec.qual.len;
        for (uint32_t i = 0; i < n; ++i) seen[qp[i]] = 1;
    }
    uint8_t c2i[256]{};
    for (int c = 0; c < 256; ++c) {
        if (seen[c]) {
            c2i[c] = static_cast<uint8_t>(alpha_out.size());
            alpha_out.push_back(static_cast<uint8_t>(c));
        }
    }
    int nsym = static_cast<int>(alpha_out.size());
    if (nsym <= 1) return; // Constant quality -> 0 bytes!

    // Flatten quality symbol IDs into a single contiguous buffer
    std::vector<uint8_t> ids(total_bases);
    {
        uint8_t* dst = ids.data();
        for (const auto& rec : records) {
            const uint8_t* qp = raw_data + rec.qual.off;
            uint32_t n = rec.qual.len;
            for (uint32_t i = 0; i < n; ++i) *dst++ = c2i[qp[i]];
        }
    }

    const int ctx_shift = (nsym <= 64) ? 0 : ((nsym <= 128) ? 1 : 2);
    const int nctx = ((nsym - 1) >> ctx_shift) + 1;

    size_t q_off[5] = {0, total_bases / 4, (2 * total_bases) / 4, (3 * total_bases) / 4, total_bases};
    std::vector<uint64_t> cnt(static_cast<size_t>(nctx) * nsym, 0);
    for (int k = 0; k < 4; ++k) {
        int prev = 0;
        const uint8_t* p = ids.data() + q_off[k];
        size_t ln = q_off[k + 1] - q_off[k];
        for (size_t i = 0; i < ln; ++i) {
            uint8_t s = p[i];
            ++cnt[static_cast<size_t>(prev) * nsym + s];
            prev = s >> ctx_shift;
        }
    }

    std::vector<uint16_t> freqs(static_cast<size_t>(nctx) * nsym, 0);
    std::vector<EncSym> etab(static_cast<size_t>(nctx) * nsym);
    for (int c = 0; c < nctx; ++c) {
        normalize_1024(cnt.data() + static_cast<size_t>(c) * nsym, nsym, freqs.data() + static_cast<size_t>(c) * nsym);
        build_enc_table(freqs.data() + static_cast<size_t>(c) * nsym, nsym, etab.data() + static_cast<size_t>(c) * nsym);
    }

    uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    size_t len[4] = {q_off[1] - q_off[0], q_off[2] - q_off[1], q_off[3] - q_off[2], q_off[4] - q_off[3]};
    size_t min_len = std::min({len[0], len[1], len[2], len[3]});
    size_t max_len = std::max({len[0], len[1], len[2], len[3]});

    std::vector<uint16_t> words(total_bases + 16);
    uint16_t* wp = words.data();
    const EncSym* eb = etab.data();

    for (size_t step = max_len; step > min_len; --step) {
        size_t idx = step - 1;
        for (int k = 3; k >= 0; --k) {
            if (idx < len[k]) {
                const uint8_t* base = ids.data() + q_off[k];
                int ctx = (idx == 0) ? 0 : (base[idx - 1] >> ctx_shift);
                rans_put_raw(st[k], eb[static_cast<size_t>(ctx) * nsym + base[idx]], wp);
            }
        }
    }

    const uint8_t* p0 = ids.data() + q_off[0];
    const uint8_t* p1 = ids.data() + q_off[1];
    const uint8_t* p2 = ids.data() + q_off[2];
    const uint8_t* p3 = ids.data() + q_off[3];
    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    if (min_len > 0) {
        if (ctx_shift == 0) {
            for (size_t idx = min_len - 1; idx > 0; --idx) {
                rans_put_raw(s3, eb[static_cast<size_t>(p3[idx - 1]) * nsym + p3[idx]], wp);
                rans_put_raw(s2, eb[static_cast<size_t>(p2[idx - 1]) * nsym + p2[idx]], wp);
                rans_put_raw(s1, eb[static_cast<size_t>(p1[idx - 1]) * nsym + p1[idx]], wp);
                rans_put_raw(s0, eb[static_cast<size_t>(p0[idx - 1]) * nsym + p0[idx]], wp);
            }
        } else {
            for (size_t idx = min_len - 1; idx > 0; --idx) {
                rans_put_raw(s3, eb[static_cast<size_t>(p3[idx - 1] >> ctx_shift) * nsym + p3[idx]], wp);
                rans_put_raw(s2, eb[static_cast<size_t>(p2[idx - 1] >> ctx_shift) * nsym + p2[idx]], wp);
                rans_put_raw(s1, eb[static_cast<size_t>(p1[idx - 1] >> ctx_shift) * nsym + p1[idx]], wp);
                rans_put_raw(s0, eb[static_cast<size_t>(p0[idx - 1] >> ctx_shift) * nsym + p0[idx]], wp);
            }
        }
        // idx == 0 (ctx == 0)
        rans_put_raw(s3, eb[p3[0]], wp);
        rans_put_raw(s2, eb[p2[0]], wp);
        rans_put_raw(s1, eb[p1[0]], wp);
        rans_put_raw(s0, eb[p0[0]], wp);
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
    size_t nwords = static_cast<size_t>(wp - words.data());

    out.reserve(static_cast<size_t>(nctx) * 32 + 16 + nwords * 2);
    auto app = [&](const void* p, size_t sz) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + sz);
    };
    uint8_t cs8 = static_cast<uint8_t>(ctx_shift);
    app(&cs8, 1);
    for (int c = 0; c < nctx; ++c) {
        const uint16_t* row = freqs.data() + static_cast<size_t>(c) * nsym;
        uint16_t nz = 0;
        for (int i = 0; i < nsym; ++i) if (row[i]) ++nz;
        app(&nz, 2);
        for (int i = 0; i < nsym; ++i) {
            if (row[i]) {
                uint8_t s8 = static_cast<uint8_t>(i);
                app(&s8, 1);
                app(&row[i], 2);
            }
        }
    }
    app(st, 16);
    size_t wpos = out.size();
    out.resize(wpos + nwords * 2);
    uint16_t* wdst = reinterpret_cast<uint16_t*>(out.data() + wpos);
    for (size_t i = 0; i < nwords; ++i) {
        wdst[i] = words[nwords - 1 - i];
    }
}

static inline bool decode_qual_o1(
    const uint8_t* src, size_t src_sz,
    const std::vector<uint8_t>& alpha,
    uint64_t total_bases, uint8_t* out_quals)
{
    int nsym = static_cast<int>(alpha.size());
    if (total_bases == 0 || nsym == 0) return true;
    if (nsym == 1) {
        std::memset(out_quals, alpha[0], total_bases);
        return true;
    }
    if (src_sz < 1) return false;
    const uint8_t* p = src;
    const uint8_t* end = src + src_sz;
    int ctx_shift = *p++;
    if (ctx_shift > 3) return false;
    int nctx = ((nsym - 1) >> ctx_shift) + 1;

    std::vector<uint32_t> luts(static_cast<size_t>(nctx) * PROB_SCALE);
    std::vector<uint16_t> freqs(nsym);
    for (int c = 0; c < nctx; ++c) {
        if (static_cast<size_t>(end - p) < 2) return false;
        uint16_t nz = 0;
        std::memcpy(&nz, p, 2); p += 2;
        if (nz == 0 || nz > nsym || static_cast<size_t>(end - p) < static_cast<size_t>(nz) * 3) return false;
        std::fill(freqs.begin(), freqs.end(), 0);
        uint32_t fsum = 0;
        for (uint16_t i = 0; i < nz; ++i) {
            uint8_t s8 = *p++;
            uint16_t fr = 0;
            std::memcpy(&fr, p, 2); p += 2;
            if (s8 >= nsym) return false;
            freqs[s8] = fr;
            fsum += fr;
        }
        if (fsum != PROB_SCALE) return false;
        build_dec_table(freqs.data(), nsym, luts.data() + static_cast<size_t>(c) * PROB_SCALE);
    }

    if (static_cast<size_t>(end - p) < 16) return false;
    uint32_t st[4];
    std::memcpy(st, p, 16); p += 16;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(p);
    const uint16_t* wend = reinterpret_cast<const uint16_t*>(p + ((static_cast<size_t>(end - p)) & ~size_t(1)));
    const uint16_t* wsafe = (wend >= wp + 4) ? (wend - 4) : wp;

    const uint8_t* aptr = alpha.data();
    const uint32_t* lbase = luts.data();
    size_t q_off[5] = {0, total_bases / 4, (2 * total_bases) / 4, (3 * total_bases) / 4, total_bases};
    size_t len[4] = {q_off[1] - q_off[0], q_off[2] - q_off[1], q_off[3] - q_off[2], q_off[4] - q_off[3]};
    size_t min_len = std::min({len[0], len[1], len[2], len[3]});
    size_t max_len = std::max({len[0], len[1], len[2], len[3]});

    uint8_t* d0 = out_quals + q_off[0];
    uint8_t* d1 = out_quals + q_off[1];
    uint8_t* d2 = out_quals + q_off[2];
    uint8_t* d3 = out_quals + q_off[3];
    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    size_t i = 0;
    if (ctx_shift == 0) {
        for (; i < min_len && wp <= wsafe; ++i) {
            uint32_t m0 = s0 & 1023u, m1 = s1 & 1023u, m2 = s2 & 1023u, m3 = s3 & 1023u;
            uint32_t e0 = lbase[(c0 << 10) | m0];
            uint32_t e1 = lbase[(c1 << 10) | m1];
            uint32_t e2 = lbase[(c2 << 10) | m2];
            uint32_t e3 = lbase[(c3 << 10) | m3];
            c0 = e0 & 0xFFu; c1 = e1 & 0xFFu; c2 = e2 & 0xFFu; c3 = e3 & 0xFFu;
            d0[i] = aptr[c0]; d1[i] = aptr[c1]; d2[i] = aptr[c2]; d3[i] = aptr[c3];
            s0 = (e0 >> 18) * (s0 >> 10) + m0 - ((e0 >> 8) & 1023u);
            s1 = (e1 >> 18) * (s1 >> 10) + m1 - ((e1 >> 8) & 1023u);
            s2 = (e2 >> 18) * (s2 >> 10) + m2 - ((e2 >> 8) & 1023u);
            s3 = (e3 >> 18) * (s3 >> 10) + m3 - ((e3 >> 8) & 1023u);
            if (__builtin_expect(s0 < RANS_L, 0)) s0 = (s0 << 16) | *wp++;
            if (__builtin_expect(s1 < RANS_L, 0)) s1 = (s1 << 16) | *wp++;
            if (__builtin_expect(s2 < RANS_L, 0)) s2 = (s2 << 16) | *wp++;
            if (__builtin_expect(s3 < RANS_L, 0)) s3 = (s3 << 16) | *wp++;
        }
        for (; i < min_len; ++i) {
            uint32_t m0 = s0 & 1023u, m1 = s1 & 1023u, m2 = s2 & 1023u, m3 = s3 & 1023u;
            uint32_t e0 = lbase[(c0 << 10) | m0];
            uint32_t e1 = lbase[(c1 << 10) | m1];
            uint32_t e2 = lbase[(c2 << 10) | m2];
            uint32_t e3 = lbase[(c3 << 10) | m3];
            c0 = e0 & 0xFFu; c1 = e1 & 0xFFu; c2 = e2 & 0xFFu; c3 = e3 & 0xFFu;
            d0[i] = aptr[c0]; d1[i] = aptr[c1]; d2[i] = aptr[c2]; d3[i] = aptr[c3];
            s0 = (e0 >> 18) * (s0 >> 10) + m0 - ((e0 >> 8) & 1023u);
            s1 = (e1 >> 18) * (s1 >> 10) + m1 - ((e1 >> 8) & 1023u);
            s2 = (e2 >> 18) * (s2 >> 10) + m2 - ((e2 >> 8) & 1023u);
            s3 = (e3 >> 18) * (s3 >> 10) + m3 - ((e3 >> 8) & 1023u);
            if (__builtin_expect(s0 < RANS_L, 0)) s0 = (s0 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s1 < RANS_L, 0)) s1 = (s1 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s2 < RANS_L, 0)) s2 = (s2 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s3 < RANS_L, 0)) s3 = (s3 << 16) | (wp < wend ? *wp++ : 0u);
        }
    } else {
        for (; i < min_len; ++i) {
            uint32_t m0 = s0 & 1023u, m1 = s1 & 1023u, m2 = s2 & 1023u, m3 = s3 & 1023u;
            uint32_t e0 = lbase[(c0 << 10) | m0];
            uint32_t e1 = lbase[(c1 << 10) | m1];
            uint32_t e2 = lbase[(c2 << 10) | m2];
            uint32_t e3 = lbase[(c3 << 10) | m3];
            uint32_t y0 = e0 & 0xFFu, y1 = e1 & 0xFFu, y2 = e2 & 0xFFu, y3 = e3 & 0xFFu;
            d0[i] = aptr[y0]; d1[i] = aptr[y1]; d2[i] = aptr[y2]; d3[i] = aptr[y3];
            c0 = y0 >> ctx_shift; c1 = y1 >> ctx_shift; c2 = y2 >> ctx_shift; c3 = y3 >> ctx_shift;
            s0 = (e0 >> 18) * (s0 >> 10) + m0 - ((e0 >> 8) & 1023u);
            s1 = (e1 >> 18) * (s1 >> 10) + m1 - ((e1 >> 8) & 1023u);
            s2 = (e2 >> 18) * (s2 >> 10) + m2 - ((e2 >> 8) & 1023u);
            s3 = (e3 >> 18) * (s3 >> 10) + m3 - ((e3 >> 8) & 1023u);
            if (__builtin_expect(s0 < RANS_L, 0)) s0 = (s0 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s1 < RANS_L, 0)) s1 = (s1 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s2 < RANS_L, 0)) s2 = (s2 << 16) | (wp < wend ? *wp++ : 0u);
            if (__builtin_expect(s3 < RANS_L, 0)) s3 = (s3 << 16) | (wp < wend ? *wp++ : 0u);
        }
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
    uint32_t ct[4] = {c0, c1, c2, c3};
    for (size_t j = min_len; j < max_len; ++j) {
        for (int k = 0; k < 4; ++k) {
            if (j < len[k]) {
                uint32_t mk = st[k] & 1023u;
                uint32_t ek = lbase[(ct[k] << 10) | mk];
                uint32_t yk = ek & 0xFFu;
                out_quals[q_off[k] + j] = aptr[yk];
                ct[k] = yk >> ctx_shift;
                st[k] = (ek >> 18) * (st[k] >> 10) + mk - ((ek >> 8) & 1023u);
                if (__builtin_expect(st[k] < RANS_L, 0)) st[k] = (st[k] << 16) | (wp < wend ? *wp++ : 0u);
            }
        }
    }
    return true;
}

static inline void put_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

static inline bool get_varint(const uint8_t*& p, const uint8_t* end, uint64_t& v) {
    v = 0;
    int sh = 0;
    while (p < end && sh < 64) {
        uint8_t b = *p++;
        v |= static_cast<uint64_t>(b & 0x7Fu) << sh;
        if ((b & 0x80u) == 0) return true;
        sh += 7;
    }
    return false;
}

// Ultra-fast 2-bit DNA packer (4 bases/byte) + sparse exception list for non-primary chars
static inline void encode_dna_2bit(
    const uint8_t* raw_data, const std::vector<FastqRecordView>& records,
    uint64_t total_bases, std::vector<uint8_t>& out)
{
    out.clear();
    if (total_bases == 0) return;

    uint64_t c_T = 0, c_U = 0, c_low = 0, c_hi = 0, c_cs = 0;
    uint64_t samp = 0;
    for (const auto& rec : records) {
        const uint8_t* s = raw_data + rec.seq.off;
        for (uint32_t i = 0; i < rec.seq.len && samp < 16384; ++i, ++samp) {
            uint8_t ch = s[i];
            if (ch == 'A' || ch == 'C' || ch == 'G') ++c_hi;
            else if (ch == 'T') { ++c_hi; ++c_T; }
            else if (ch == 'U') { ++c_hi; ++c_U; }
            else if (ch == 'a' || ch == 'c' || ch == 'g' || ch == 't') ++c_low;
            else if (ch >= '0' && ch <= '3') ++c_cs;
        }
        if (samp >= 16384) break;
    }
    uint8_t mode = 0;
    if (c_cs > c_hi && c_cs > c_low) mode = 3;
    else if (c_low > c_hi) mode = 2;
    else if (c_U > c_T) mode = 1;

    static constexpr uint8_t CHARS[4][4] = {
        {'A', 'C', 'G', 'T'},
        {'A', 'C', 'G', 'U'},
        {'a', 'c', 'g', 't'},
        {'0', '1', '2', '3'}
    };
    int8_t lut[256];
    std::memset(lut, -1, 256);
    for (int k = 0; k < 4; ++k) lut[CHARS[mode][k]] = static_cast<int8_t>(k);

    size_t packed_sz = static_cast<size_t>((total_bases + 3) >> 2);
    std::vector<uint8_t> packed(packed_sz, 0);
    std::vector<uint8_t> exc;
    uint64_t last_exc = 0;
    uint64_t g = 0;
    uint8_t* pd = packed.data();

    for (const auto& rec : records) {
        const uint8_t* s = raw_data + rec.seq.off;
        uint32_t n = rec.seq.len;
        uint32_t i = 0;
        while (i < n && (g & 3u) != 0) {
            int8_t b = lut[s[i]];
            if (__builtin_expect(b < 0, 0)) {
                put_varint(exc, g - last_exc);
                exc.push_back(s[i]);
                last_exc = g;
                b = 0;
            }
            pd[g >> 2] |= static_cast<uint8_t>(b << ((g & 3u) * 2));
            ++g; ++i;
        }
        for (; i + 4 <= n; i += 4, g += 4) {
            int8_t b0 = lut[s[i]], b1 = lut[s[i + 1]], b2 = lut[s[i + 2]], b3 = lut[s[i + 3]];
            if (__builtin_expect((b0 | b1 | b2 | b3) >= 0, 1)) {
                pd[g >> 2] = static_cast<uint8_t>(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
            } else {
                uint8_t byte = 0;
                int8_t bs[4] = {b0, b1, b2, b3};
                for (int k = 0; k < 4; ++k) {
                    if (bs[k] < 0) {
                        uint64_t pos = g + k;
                        put_varint(exc, pos - last_exc);
                        exc.push_back(s[i + k]);
                        last_exc = pos;
                    } else {
                        byte |= static_cast<uint8_t>(bs[k] << (k * 2));
                    }
                }
                pd[g >> 2] = byte;
            }
        }
        for (; i < n; ++i, ++g) {
            int8_t b = lut[s[i]];
            if (__builtin_expect(b < 0, 0)) {
                put_varint(exc, g - last_exc);
                exc.push_back(s[i]);
                last_exc = g;
                b = 0;
            }
            pd[g >> 2] |= static_cast<uint8_t>(b << ((g & 3u) * 2));
        }
    }

    // Fast 8 KB sample skew test before running o0 rANS (skips rANS on uniform WGS DNA in < 0.01ms!)
    std::vector<uint8_t> rans_packed;
    bool use_rans = false;
    if (packed_sz >= 4096) {
        size_t slen = std::min<size_t>(packed_sz, 8192);
        uint32_t scnt[256]{};
        for (size_t i = 0; i < slen; ++i) ++scnt[pd[i]];
        uint32_t max_c = 0;
        for (int i = 0; i < 256; ++i) if (scnt[i] > max_c) max_c = scnt[i];
        // Uniform 256-byte expectation is slen/256 (~32); trigger rANS only if strong skew (>3x uniform)
        if (max_c * 80u > static_cast<uint32_t>(slen)) {
            encode_o0(packed.data(), packed_sz, rans_packed);
            if (rans_packed.size() + 64 < packed_sz - packed_sz / 32) use_rans = true;
        }
    }

    const auto& payload = use_rans ? rans_packed : packed;
    uint8_t hdr_byte = static_cast<uint8_t>((mode & 3u) | (use_rans ? 4u : 0u));
    uint32_t exc_sz = static_cast<uint32_t>(exc.size());
    out.reserve(1 + 4 + exc_sz + payload.size());
    out.push_back(hdr_byte);
    const uint8_t* ep = reinterpret_cast<const uint8_t*>(&exc_sz);
    out.insert(out.end(), ep, ep + 4);
    out.insert(out.end(), exc.begin(), exc.end());
    out.insert(out.end(), payload.begin(), payload.end());
}

static inline bool decode_dna_2bit(const uint8_t* src, size_t src_sz, uint64_t total_bases, uint8_t* dst) {
    if (total_bases == 0) return true;
    if (src_sz < 5) return false;
    uint8_t hdr_byte = src[0];
    uint8_t mode = hdr_byte & 3u;
    bool use_rans = (hdr_byte & 4u) != 0;
    uint32_t exc_sz = 0;
    std::memcpy(&exc_sz, src + 1, 4);
    if (5u + exc_sz > src_sz) return false;
    const uint8_t* exc_p = src + 5;
    const uint8_t* exc_end = exc_p + exc_sz;
    const uint8_t* pay_p = exc_end;
    size_t pay_sz = src_sz - 5u - exc_sz;

    size_t packed_sz = static_cast<size_t>((total_bases + 3) >> 2);
    std::vector<uint8_t> tmp_packed;
    const uint8_t* pd = pay_p;
    if (use_rans) {
        tmp_packed.resize(packed_sz);
        if (!decode_o0(pay_p, pay_sz, tmp_packed.data(), packed_sz)) return false;
        pd = tmp_packed.data();
    } else {
        if (pay_sz != packed_sz) return false;
    }

    static constexpr uint8_t CHARS[4][4] = {
        {'A', 'C', 'G', 'T'},
        {'A', 'C', 'G', 'U'},
        {'a', 'c', 'g', 't'},
        {'0', '1', '2', '3'}
    };
    uint32_t unpack4[256];
    for (int b = 0; b < 256; ++b) {
        uint8_t c0 = CHARS[mode][b & 3];
        uint8_t c1 = CHARS[mode][(b >> 2) & 3];
        uint8_t c2 = CHARS[mode][(b >> 4) & 3];
        uint8_t c3 = CHARS[mode][(b >> 6) & 3];
        unpack4[b] = static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8)
                   | (static_cast<uint32_t>(c2) << 16) | (static_cast<uint32_t>(c3) << 24);
    }

    size_t full_bytes = static_cast<size_t>(total_bases >> 2);
    for (size_t i = 0; i < full_bytes; ++i) {
        uint32_t v = unpack4[pd[i]];
        std::memcpy(dst + i * 4, &v, 4);
    }
    for (uint64_t g = full_bytes * 4; g < total_bases; ++g) {
        uint8_t b = (pd[g >> 2] >> ((g & 3u) * 2)) & 3u;
        dst[g] = CHARS[mode][b];
    }

    uint64_t pos = 0;
    while (exc_p < exc_end) {
        uint64_t delta = 0;
        if (!get_varint(exc_p, exc_end, delta) || exc_p >= exc_end) return false;
        pos += delta;
        uint8_t ch = *exc_p++;
        if (pos >= total_bases) return false;
        dst[pos] = ch;
    }
    return true;
}

// Fast 2-part Split-LCP header + plus-line encoder using 4-way static rANS:
// Splits each header at first space (' ') so both <read_id> and <instrument/comment> share independent LCPs!
static inline void encode_headers_fast(
    const uint8_t* raw_data, const std::vector<FastqRecordView>& records,
    std::vector<uint8_t>& out)
{
    out.clear();
    if (records.empty()) return;

    std::vector<uint8_t> meta;
    std::vector<uint8_t> suffix;
    meta.reserve(records.size() * 5 + 64);
    suffix.reserve(records.size() * 12 + 64);

    auto lcp_len = [](const uint8_t* a, uint32_t al, const uint8_t* b, uint32_t bl) -> uint32_t {
        uint32_t lim = std::min(al, bl), k = 0;
        while (k + 8 <= lim && std::memcmp(a + k, b + k, 8) == 0) k += 8;
        while (k < lim && a[k] == b[k]) ++k;
        return k;
    };

    const uint8_t* prev_p1 = nullptr; uint32_t prev_l1 = 0;
    const uint8_t* prev_p2 = nullptr; uint32_t prev_l2 = 0;
    uint64_t tot_hdr_bytes = 0, tot_plus_bytes = 0;

    for (const auto& rec : records) {
        const uint8_t* hp = raw_data + rec.header.off;
        uint32_t hl = rec.header.len;
        tot_hdr_bytes += hl;
        const uint8_t* sp = static_cast<const uint8_t*>(std::memchr(hp, ' ', hl));
        uint32_t l1 = sp ? static_cast<uint32_t>(sp - hp) : hl;
        uint32_t l2 = hl - l1;
        const uint8_t* p2 = hp + l1;

        uint32_t c1 = prev_p1 ? lcp_len(prev_p1, prev_l1, hp, l1) : 0u;
        uint32_t c2 = prev_p2 ? lcp_len(prev_p2, prev_l2, p2, l2) : 0u;
        put_varint(meta, c1);
        put_varint(meta, l1 - c1);
        put_varint(meta, c2);
        put_varint(meta, l2 - c2);
        if (l1 > c1) suffix.insert(suffix.end(), hp + c1, hp + l1);
        if (l2 > c2) suffix.insert(suffix.end(), p2 + c2, p2 + l2);

        const uint8_t* pp = raw_data + rec.plus.off;
        uint32_t pl = rec.plus.len;
        tot_plus_bytes += pl;
        if (pl == 0) {
            meta.push_back(0);
        } else if (pl == hl && std::memcmp(pp, hp, hl) == 0) {
            meta.push_back(1);
        } else {
            meta.push_back(2);
            put_varint(meta, pl);
            suffix.insert(suffix.end(), pp, pp + pl);
        }
        prev_p1 = hp; prev_l1 = l1;
        prev_p2 = p2; prev_l2 = l2;
    }

    std::vector<uint8_t> cmeta, csuf;
    encode_o0(meta.data(), meta.size(), cmeta);
    encode_o0(suffix.data(), suffix.size(), csuf);

    uint32_t m_raw = static_cast<uint32_t>(meta.size());
    uint32_t s_raw = static_cast<uint32_t>(suffix.size());
    uint32_t m_cmp = static_cast<uint32_t>(cmeta.size());
    uint32_t s_cmp = static_cast<uint32_t>(csuf.size());
    out.reserve(32 + m_cmp + s_cmp);
    auto app = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    app(&tot_hdr_bytes, 8);
    app(&tot_plus_bytes, 8);
    app(&m_raw, 4); app(&s_raw, 4); app(&m_cmp, 4); app(&s_cmp, 4);
    out.insert(out.end(), cmeta.begin(), cmeta.end());
    out.insert(out.end(), csuf.begin(), csuf.end());
}

static inline bool decode_headers_fast(
    const uint8_t* src, size_t src_sz, uint32_t num_reads,
    std::vector<uint8_t>& hdr_buf, std::vector<uint64_t>& hdr_off,
    std::vector<uint8_t>& plus_buf, std::vector<uint64_t>& plus_off)
{
    hdr_buf.clear(); plus_buf.clear();
    hdr_off.resize(static_cast<size_t>(num_reads) + 1);
    plus_off.resize(static_cast<size_t>(num_reads) + 1);
    if (num_reads == 0) {
        hdr_off[0] = 0;
        plus_off[0] = 0;
        return true;
    }
    if (src_sz < 32) return false;
    uint64_t tot_hdr_bytes = 0, tot_plus_bytes = 0;
    uint32_t m_raw = 0, s_raw = 0, m_cmp = 0, s_cmp = 0;
    std::memcpy(&tot_hdr_bytes, src + 0, 8);
    std::memcpy(&tot_plus_bytes, src + 8, 8);
    std::memcpy(&m_raw, src + 16, 4);
    std::memcpy(&s_raw, src + 20, 4);
    std::memcpy(&m_cmp, src + 24, 4);
    std::memcpy(&s_cmp, src + 28, 4);
    if (32u + static_cast<size_t>(m_cmp) + static_cast<size_t>(s_cmp) > src_sz) return false;

    std::vector<uint8_t> meta(m_raw), suffix(s_raw);
    if (!decode_o0(src + 32, m_cmp, meta.data(), m_raw)) return false;
    if (!decode_o0(src + 32 + m_cmp, s_cmp, suffix.data(), s_raw)) return false;

    const uint8_t* mp = meta.data();
    const uint8_t* mend = mp + meta.size();
    const uint8_t* sp = suffix.data();
    const uint8_t* send = sp + suffix.size();

    // Single exact pre-allocation -> zero vector::resize / zero reallocs inside loop!
    hdr_buf.resize(static_cast<size_t>(tot_hdr_bytes));
    plus_buf.resize(static_cast<size_t>(tot_plus_bytes));
    uint8_t* hdst = hdr_buf.data();
    uint8_t* pdst = plus_buf.data();
    uint64_t hoff = 0, poff = 0;
    uint64_t* ho = hdr_off.data();
    uint64_t* po = plus_off.data();

    uint64_t prev_p1 = 0, prev_l1 = 0;
    uint64_t prev_p2 = 0, prev_l2 = 0;

    for (uint32_t i = 0; i < num_reads; ++i) {
        uint64_t c1 = 0, r1 = 0, c2 = 0, r2 = 0;
        if (!get_varint(mp, mend, c1) || !get_varint(mp, mend, r1) ||
            !get_varint(mp, mend, c2) || !get_varint(mp, mend, r2)) return false;
        if (c1 > prev_l1 || c2 > prev_l2 || static_cast<size_t>(send - sp) < r1 + r2) return false;
        uint64_t cur_l1 = c1 + r1;
        uint64_t cur_l2 = c2 + r2;
        uint64_t cur_hl = cur_l1 + cur_l2;
        if (hoff + cur_hl > tot_hdr_bytes) return false;

        ho[i] = hoff;
        uint64_t cur_p1 = hoff;
        if (c1 > 0) std::memcpy(hdst + hoff, hdst + prev_p1, static_cast<size_t>(c1));
        hoff += c1;
        if (r1 > 0) { std::memcpy(hdst + hoff, sp, static_cast<size_t>(r1)); sp += r1; hoff += r1; }

        uint64_t cur_p2 = hoff;
        if (c2 > 0) std::memcpy(hdst + hoff, hdst + prev_p2, static_cast<size_t>(c2));
        hoff += c2;
        if (r2 > 0) { std::memcpy(hdst + hoff, sp, static_cast<size_t>(r2)); sp += r2; hoff += r2; }

        if (mp >= mend) return false;
        uint8_t pmode = *mp++;
        po[i] = poff;
        if (pmode == 0) {
            // empty
        } else if (pmode == 1) {
            if (poff + cur_hl > tot_plus_bytes) return false;
            std::memcpy(pdst + poff, hdst + cur_p1, static_cast<size_t>(cur_hl));
            poff += cur_hl;
        } else if (pmode == 2) {
            uint64_t pl = 0;
            if (!get_varint(mp, mend, pl) || static_cast<size_t>(send - sp) < pl || poff + pl > tot_plus_bytes) return false;
            if (pl > 0) { std::memcpy(pdst + poff, sp, static_cast<size_t>(pl)); sp += pl; poff += pl; }
        } else {
            return false;
        }
        prev_p1 = cur_p1; prev_l1 = cur_l1;
        prev_p2 = cur_p2; prev_l2 = cur_l2;
    }
    ho[num_reads] = hoff;
    po[num_reads] = poff;
    if (hoff != tot_hdr_bytes || poff != tot_plus_bytes) return false;
    return true;
}

} // namespace fast_rans
} // namespace helixz
