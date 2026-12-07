#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace helixz {

// ============================================================================
// High-precision 48-bit Carry-Propagating Range Coder with 16-bit Word Renorm
// Plain uint64_t low/range (no uint128_t!), 128 KB RECIP32 (fits in L2!),
// 1-uop imulq reciprocal scaling, 2x fewer renormalizations, single-if renorm.
// ============================================================================
// Precomputed 32-bit floor reciprocals RECIP32[t] = floor(2^32 / t) for t in [2..32767].
// With 2^32 <= range < 2^48: r = ((range >> 16) * RECIP32[t]) >> 16 satisfies
// r * t <= range and r >= 2^17 for all t in [1..32767] (single-if 16-bit renorm!).
static inline const uint32_t* get_recip32() {
    static const struct RecipTable {
        uint32_t v[32768];
        RecipTable() {
            v[0] = 0xFFFFFFFFu;
            v[1] = 0xFFFFFFFFu;
            for (uint32_t t = 2; t < 32768u; ++t) {
                v[t] = static_cast<uint32_t>((1ULL << 32) / t);
            }
        }
    } tbl;
    return tbl.v;
}

class RangeEncoder {
public:
    static constexpr uint64_t TOP = 1ULL << 32;
    static constexpr uint64_t LOW_MASK = (1ULL << 48) - 1ULL;

    std::vector<uint8_t> out;
    uint8_t* op = nullptr;
    uint8_t* op_end = nullptr;
    uint64_t low = 0; // bottom 48 bits = window, bit 48 = carry
    uint64_t range = LOW_MASK;
    uint16_t cache = 0;
    // Bit 63 marks the initial 1-byte cache word; cleared on first flush (zero hot-path branches!)
    uint64_t cache_size = 0x8000000000000001ULL;

    explicit RangeEncoder(size_t reserve_bytes = 65536) {
        size_t cap = std::max<size_t>(reserve_bytes, 4096);
        out.resize(cap);
        op = out.data();
        op_end = out.data() + cap;
    }

    inline void grow(size_t need) {
        size_t used = static_cast<size_t>(op - out.data());
        size_t new_cap = std::max(out.size() * 2, used + need + 65536);
        out.resize(new_cap);
        op = out.data() + used;
        op_end = out.data() + new_cap;
    }

    inline void shift_low() {
        uint32_t low_hi = static_cast<uint32_t>(low >> 48);
        uint32_t top16 = static_cast<uint32_t>((low >> 32) & 0xFFFFu);
        if (__builtin_expect(low_hi != 0 || top16 < 0xFFFFu, 1)) {
            uint16_t temp = cache;
            if (__builtin_expect(cache_size == 1, 1)) {
                if (__builtin_expect(op + 2 > op_end, 0)) grow(64);
                uint16_t be = __builtin_bswap16(static_cast<uint16_t>(temp + low_hi));
                std::memcpy(op, &be, 2);
                op += 2;
            } else {
                bool is_init = (cache_size >> 63) != 0;
                size_t cs = static_cast<size_t>(cache_size & 0x7FFFFFFFFFFFFFFFULL);
                size_t bytes_need = (is_init ? 1u : 2u) + (cs - 1u) * 2u;
                if (__builtin_expect(static_cast<size_t>(op_end - op) < bytes_need + 8, 0)) grow(bytes_need + 64);
                if (is_init) {
                    *op++ = static_cast<uint8_t>(low_hi);
                } else {
                    uint16_t be = __builtin_bswap16(static_cast<uint16_t>(temp + low_hi));
                    std::memcpy(op, &be, 2);
                    op += 2;
                }
                if (cs > 1) {
                    uint8_t fill = (low_hi != 0) ? 0x00u : 0xFFu;
                    std::memset(op, fill, (cs - 1u) * 2u);
                    op += (cs - 1u) * 2u;
                }
            }
            cache = static_cast<uint16_t>(top16);
            cache_size = 1;
        } else {
            ++cache_size;
        }
        low = (low & 0xFFFFFFFFULL) << 16;
    }

    inline void normalize() {
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            shift_low();
        }
    }

    // Branchless binary bit coding with 12-bit probability prob = P(bit == 1) in [1..4095]
    inline void encode_bit(uint32_t prob, int bit) {
        uint64_t bound = (range >> 12) * prob;
        uint64_t mask = -static_cast<uint64_t>(bit);
        low += bound & ~mask;
        range = (bound & mask) | ((range - bound) & ~mask);
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            shift_low();
        }
    }

    // Encode uniform bits (1..16 bits)
    inline void encode_direct(uint32_t val, int nbits) {
        range >>= nbits;
        low += range * static_cast<uint64_t>(val);
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            shift_low();
        }
    }

    // Zero-division symbol encoding via 128 KB RECIP32 table + single 1-uop imulq
    inline void encode_freq(uint32_t cum_low, uint32_t freq, uint32_t total) {
        if (__builtin_expect(total < 32768u, 1)) {
            range = ((range >> 16) * static_cast<uint64_t>(get_recip32()[total])) >> 16;
        } else {
            range /= total;
        }
        low += static_cast<uint64_t>(cum_low) * range;
        range *= freq;
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            shift_low();
        }
    }

    // Fast power-of-2 / shift total encoding: total == (1 << shift)
    inline void encode_freq_shift(uint32_t cum_low, uint32_t freq, int shift) {
        range >>= shift;
        low += static_cast<uint64_t>(cum_low) * range;
        range *= freq;
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            shift_low();
        }
    }

    void finish() {
        for (int i = 0; i < 4; ++i) {
            shift_low();
        }
        size_t used = static_cast<size_t>(op - out.data());
        while (used > 0 && out[used - 1] == 0) --used;
        out.resize(used);
    }
};

class RangeDecoder {
public:
    static constexpr uint64_t TOP = 1ULL << 32;
    static constexpr uint64_t LOW_MASK = (1ULL << 48) - 1ULL;

    const uint8_t* ptr = nullptr;
    const uint8_t* end = nullptr;
    uint64_t range = LOW_MASK;
    uint64_t code = 0;

    RangeDecoder(const uint8_t* data, size_t size) : ptr(data), end(data + size) {
        // Skip leading 0 byte emitted by initial 1-byte cache
        (void)next_byte();
        for (int i = 0; i < 6; ++i) {
            code = (code << 8) | next_byte();
        }
    }

    inline uint8_t next_byte() {
        return __builtin_expect(ptr < end, 1) ? *ptr++ : 0;
    }

    inline uint16_t next_u16() {
        if (__builtin_expect(ptr + 2 <= end, 1)) {
            uint16_t v;
            std::memcpy(&v, ptr, 2);
            ptr += 2;
            return __builtin_bswap16(v);
        }
        uint16_t hi = next_byte();
        uint16_t lo = next_byte();
        return static_cast<uint16_t>((hi << 8) | lo);
    }

    inline void normalize() {
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            code = (code << 16) | next_u16();
        }
    }

    inline int decode_bit(uint32_t prob) {
        uint64_t bound = (range >> 12) * prob;
        int bit = (code < bound) ? 1 : 0;
        uint64_t mask = -static_cast<uint64_t>(bit);
        code -= bound & ~mask;
        range = (bound & mask) | ((range - bound) & ~mask);
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            code = (code << 16) | next_u16();
        }
        return bit;
    }

    inline uint32_t decode_direct(int nbits) {
        range >>= nbits;
        uint32_t val = static_cast<uint32_t>(code / range);
        uint32_t lim = (1u << nbits) - 1u;
        if (val > lim) val = lim;
        code -= static_cast<uint64_t>(val) * range;
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            code = (code << 16) | next_u16();
        }
        return val;
    }

    // Scale range by 1/total with ZERO hardware division and ZERO 128-bit mulq
    inline uint64_t scale_range(uint32_t total) {
        if (__builtin_expect(total < 32768u, 1)) {
            range = ((range >> 16) * static_cast<uint64_t>(get_recip32()[total])) >> 16;
        } else {
            range /= total;
        }
        return range;
    }

    // Compute target = code / range assuming scale_range(total) was already called
    inline uint32_t get_freq_scaled(uint32_t total) const {
        uint64_t r = range;
#if defined(__FMA__) && defined(__x86_64__)
        __m128 vf = _mm_cvtsi64_ss(_mm_setzero_ps(), static_cast<int64_t>(r));
        __m128 x0 = _mm_rcp_ss(vf);
        __m128 x1 = _mm_mul_ss(x0, _mm_fnmadd_ss(vf, x0, _mm_set_ss(2.0f)));
        __m128 vc = _mm_cvtsi64_ss(_mm_setzero_ps(), static_cast<int64_t>(code));
        uint32_t f = static_cast<uint32_t>(_mm_cvttss_si32(_mm_mul_ss(vc, x1)));
        if (__builtin_expect(f >= total, 0)) f = total - 1;
        uint64_t prod = static_cast<uint64_t>(f) * r;
        if (__builtin_expect(prod > code, 0)) {
            do { --f; prod -= r; } while (prod > code);
        } else {
            while (__builtin_expect(prod + r <= code && f + 1 < total, 0)) { ++f; prod += r; }
        }
        return f;
#else
        uint64_t f = code / r;
        return (f < total) ? static_cast<uint32_t>(f) : (total - 1);
#endif
    }

    // Zero-hardware-division get_freq: reciprocal multiply + SSE rcp+NR exact small-quotient division
    inline uint32_t get_freq(uint32_t total) {
        (void)scale_range(total);
        return get_freq_scaled(total);
    }

    inline void update_freq(uint32_t cum_low, uint32_t freq) {
        code -= static_cast<uint64_t>(cum_low) * range;
        range *= freq;
        if (__builtin_expect(range < TOP, 0)) {
            range <<= 16;
            code = (code << 16) | next_u16();
        }
    }
};

// ============================================================================
// Adaptive 12-bit Binary Probability Model (2 bytes per context)
// ============================================================================
struct BitModel {
    uint16_t prob = 2048;

    inline void encode(RangeEncoder& rc, int bit, int rate = 5) {
        uint32_t p = prob;
        rc.encode_bit(p, bit);
        prob = static_cast<uint16_t>(bit ? (p + ((4096u - p) >> rate)) : (p - (p >> rate)));
    }

    inline int decode(RangeDecoder& rc, int rate = 5) {
        uint32_t p = prob;
        int bit = rc.decode_bit(p);
        prob = static_cast<uint16_t>(bit ? (p + ((4096u - p) >> rate)) : (p - (p >> rate)));
        return bit;
    }
};

// ============================================================================
// Compact 4-symbol Adaptive Model for DNA (A, C, G, T) - 8 bytes per context!
// ============================================================================
struct Model4 {
    uint16_t freq[4] = {1, 1, 1, 1};

    static constexpr uint32_t MAX_SUM = 4096;
    static constexpr uint16_t STEP = 16;

    inline void update(int sym) {
        freq[sym] += STEP;
        uint32_t s = uint32_t(freq[0]) + freq[1] + freq[2] + freq[3];
        if (__builtin_expect(s >= MAX_SUM, 0)) {
            freq[0] = (freq[0] + 1) >> 1;
            freq[1] = (freq[1] + 1) >> 1;
            freq[2] = (freq[2] + 1) >> 1;
            freq[3] = (freq[3] + 1) >> 1;
        }
    }

    inline void encode(RangeEncoder& rc, int sym) {
        uint32_t f0 = freq[0], f1 = freq[1], f2 = freq[2], f3 = freq[3];
        uint32_t total = f0 + f1 + f2 + f3;
        uint32_t cum = 0;
        if (sym == 1) cum = f0;
        else if (sym == 2) cum = f0 + f1;
        else if (sym == 3) cum = f0 + f1 + f2;
        rc.encode_freq(cum, freq[sym], total);
        update(sym);
    }

    inline int decode(RangeDecoder& rc) {
        uint32_t f0 = freq[0], f1 = freq[1], f2 = freq[2], f3 = freq[3];
        uint64_t r = rc.scale_range(f0 + f1 + f2 + f3);
        uint64_t code = rc.code;
        int sym;
        uint32_t cum;
        uint64_t c0 = f0 * r;
        if (code < c0) {
            sym = 0; cum = 0;
        } else {
            uint64_t c1 = (f0 + f1) * r;
            if (code < c1) {
                sym = 1; cum = f0;
            } else {
                uint64_t c2 = (f0 + f1 + f2) * r;
                if (code < c2) { sym = 2; cum = f0 + f1; }
                else           { sym = 3; cum = f0 + f1 + f2; }
            }
        }
        rc.update_freq(cum, freq[sym]);
        update(sym);
        return sym;
    }
};

// ============================================================================
// Compact 3-symbol Adaptive Model for DNA Substitutions (6 bytes per context)
// ============================================================================
struct Model3 {
    uint16_t freq[3] = {1, 1, 1};
    static constexpr uint32_t MAX_SUM = 4096;
    static constexpr uint16_t STEP = 16;

    inline void update(int sym) {
        freq[sym] += STEP;
        uint32_t s = uint32_t(freq[0]) + freq[1] + freq[2];
        if (__builtin_expect(s >= MAX_SUM, 0)) {
            freq[0] = (freq[0] + 1) >> 1;
            freq[1] = (freq[1] + 1) >> 1;
            freq[2] = (freq[2] + 1) >> 1;
        }
    }

    inline void encode(RangeEncoder& rc, int sym) {
        uint32_t f0 = freq[0], f1 = freq[1], f2 = freq[2];
        uint32_t total = f0 + f1 + f2;
        uint32_t cum = (sym == 0) ? 0 : (sym == 1 ? f0 : f0 + f1);
        rc.encode_freq(cum, freq[sym], total);
        update(sym);
    }

    inline int decode(RangeDecoder& rc) {
        uint32_t f0 = freq[0], f1 = freq[1], f2 = freq[2];
        uint64_t r = rc.scale_range(f0 + f1 + f2);
        uint64_t code = rc.code;
        int sym;
        uint32_t cum;
        if (code < f0 * r) { sym = 0; cum = 0; }
        else if (code < (f0 + f1) * r) { sym = 1; cum = f0; }
        else { sym = 2; cum = f0 + f1; }
        rc.update_freq(cum, freq[sym]);
        update(sym);
        return sym;
    }
};

// ============================================================================
// AVX2-Accelerated Adaptive Multi-Symbol CDF Model (up to 128 or 256 symbols)
// Stores cumulative frequencies cdf[0..N] where cdf[0] == 0 and cdf[N] == total.
// Uses SIMD for branchless search and O(N/16) vectorized update!
// ============================================================================
struct FastCDF {
    int nsym = 0;
    int padded = 0;
    uint16_t max_total = 8192;
    uint16_t step = 16;
    // cdf[0] = 0, cdf[i] = sum_{j < i} freq[j], cdf[nsym] = total
    // Padded to multiple of 16 for AVX2, up to 272 entries
    alignas(32) uint16_t cdf[272];

    FastCDF() = default;

    void init(int n, uint16_t step_val = 16, uint16_t max_tot = 8192) {
        nsym = n;
        step = step_val;
        max_total = max_tot;
        padded = (n + 16) & ~15;
        for (int i = 0; i <= n; ++i) cdf[i] = static_cast<uint16_t>(i);
        for (int i = n + 1; i < padded; ++i) cdf[i] = static_cast<uint16_t>(n);
    }

    inline void rescale() {
        uint16_t prev = 0;
        uint16_t cur_sum = 0;
        for (int i = 1; i <= nsym; ++i) {
            uint16_t f = cdf[i] - prev;
            prev = cdf[i];
            f = static_cast<uint16_t>((f + 1) >> 1);
            cur_sum += f;
            cdf[i] = cur_sum;
        }
        for (int i = nsym + 1; i < padded; ++i) cdf[i] = cur_sum;
    }

    inline void update(int sym) {
        int start = sym + 1;
#ifdef __AVX2__
        __m256i vstep = _mm256_set1_epi16(static_cast<short>(step));
        int vec_start = start & ~15;
        // Handle partial first vector
        if (start != vec_start) {
            for (int i = start; i < vec_start + 16 && i <= nsym; ++i) {
                cdf[i] += step;
            }
            vec_start += 16;
        }
        for (int i = vec_start; i < padded; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
            v = _mm256_add_epi16(v, vstep);
            _mm256_store_si256(reinterpret_cast<__m256i*>(cdf + i), v);
        }
#else
        for (int i = start; i <= nsym; ++i) cdf[i] += step;
#endif
        if (cdf[nsym] >= max_total) {
            rescale();
        }
    }

    inline void encode(RangeEncoder& rc, int sym) {
        uint32_t total = cdf[nsym];
        uint32_t lo = cdf[sym];
        uint32_t freq = cdf[sym + 1] - lo;
        rc.encode_freq(lo, freq, total);
        update(sym);
    }

    inline int decode(RangeDecoder& rc) {
        uint32_t total = cdf[nsym];
        uint32_t target = rc.get_freq(total);
        int sym = 0;
#ifdef __AVX2__
        // All cdf entries < 32768 (signed int16 safe!)
        __m256i vtarget = _mm256_set1_epi16(static_cast<short>(target));
        // Find first index i >= 1 where cdf[i] > target -> sym = i - 1
        int i = 0;
        for (; i < padded; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(cdf + i));
            __m256i cmp = _mm256_cmpgt_epi16(v, vtarget);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
            if (mask != 0) {
                int idx = i + (__builtin_ctz(mask) >> 1);
                sym = idx - 1;
                break;
            }
        }
        if (sym >= nsym) sym = nsym - 1;
        if (sym < 0) sym = 0;
#else
        int lo = 0, hi = nsym;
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
        update(sym);
        return sym;
    }
};

// ============================================================================
// Binary Tree Adaptive Model (for arbitrary alphabet or compact memory!)
// Only 2 * (next_pow2) bytes per context! Great for huge context tables!
// ============================================================================
template <int BITS>
struct BitTreeModel {
    static constexpr int SIZE = 1 << BITS;
    BitModel nodes[SIZE]; // 1-indexed binary tree [1 .. SIZE-1]

    inline void encode(RangeEncoder& rc, uint32_t sym, int rate = 5) {
        uint32_t ctx = 1;
        for (int i = BITS - 1; i >= 0; --i) {
            int bit = (sym >> i) & 1u;
            nodes[ctx].encode(rc, bit, rate);
            ctx = (ctx << 1) | bit;
        }
    }

    inline uint32_t decode(RangeDecoder& rc, int rate = 5) {
        uint32_t ctx = 1;
        for (int i = 0; i < BITS; ++i) {
            int bit = nodes[ctx].decode(rc, rate);
            ctx = (ctx << 1) | bit;
        }
        return ctx - SIZE;
    }
};

// Clean, bug-free signed/unsigned integer coder with BitTree exponent model
struct CleanIntCoder {
    BitModel is_zero;
    BitModel sign;
    BitModel small_flag; // |val| <= 15
    BitTreeModel<4> small_mag;
    BitTreeModel<6> exp_tree;
    BitModel mant_bits[32];

    inline void encode_uint(RangeEncoder& rc, uint64_t mag) {
        if (mag == 0) {
            is_zero.encode(rc, 1, 5);
            return;
        }
        is_zero.encode(rc, 0, 5);
        if (mag <= 15) {
            small_flag.encode(rc, 1, 5);
            small_mag.encode(rc, static_cast<uint32_t>(mag - 1), 5);
            return;
        }
        small_flag.encode(rc, 0, 5);
        uint64_t adj = mag - 15; // >= 1
        int k = 63 - __builtin_clzll(adj); // 0..63
        exp_tree.encode(rc, static_cast<uint32_t>(k), 5);
        for (int i = k - 1; i >= 0; --i) {
            int b = static_cast<int>((adj >> i) & 1ULL);
            if (i < 32) mant_bits[i].encode(rc, b, 5);
            else rc.encode_bit(2048, b);
        }
    }

    inline uint64_t decode_uint(RangeDecoder& rc) {
        if (is_zero.decode(rc, 5)) return 0;
        if (small_flag.decode(rc, 5)) {
            return static_cast<uint64_t>(small_mag.decode(rc, 5)) + 1;
        }
        int k = static_cast<int>(exp_tree.decode(rc, 5));
        uint64_t adj = 1ULL << k;
        for (int i = k - 1; i >= 0; --i) {
            int b = (i < 32) ? mant_bits[i].decode(rc, 5) : rc.decode_bit(2048);
            if (b) adj |= (1ULL << i);
        }
        return adj + 15;
    }

    inline void encode_int(RangeEncoder& rc, int64_t val) {
        if (val == 0) {
            is_zero.encode(rc, 1, 5);
            return;
        }
        is_zero.encode(rc, 0, 5);
        int neg = (val < 0) ? 1 : 0;
        sign.encode(rc, neg, 5);
        uint64_t mag = neg ? static_cast<uint64_t>(-(val + 1)) + 1ULL : static_cast<uint64_t>(val);
        if (mag <= 15) {
            small_flag.encode(rc, 1, 5);
            small_mag.encode(rc, static_cast<uint32_t>(mag - 1), 5);
            return;
        }
        small_flag.encode(rc, 0, 5);
        uint64_t adj = mag - 15;
        int k = 63 - __builtin_clzll(adj);
        exp_tree.encode(rc, static_cast<uint32_t>(k), 5);
        for (int i = k - 1; i >= 0; --i) {
            int b = static_cast<int>((adj >> i) & 1ULL);
            if (i < 32) mant_bits[i].encode(rc, b, 5);
            else rc.encode_bit(2048, b);
        }
    }

    inline int64_t decode_int(RangeDecoder& rc) {
        if (is_zero.decode(rc, 5)) return 0;
        int neg = sign.decode(rc, 5);
        uint64_t mag;
        if (small_flag.decode(rc, 5)) {
            mag = static_cast<uint64_t>(small_mag.decode(rc, 5)) + 1;
        } else {
            int k = static_cast<int>(exp_tree.decode(rc, 5));
            uint64_t adj = 1ULL << k;
            for (int i = k - 1; i >= 0; --i) {
                int b = (i < 32) ? mant_bits[i].decode(rc, 5) : rc.decode_bit(2048);
                if (b) adj |= (1ULL << i);
            }
            mag = adj + 15;
        }
        return neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
    }
};

} // namespace helixz
