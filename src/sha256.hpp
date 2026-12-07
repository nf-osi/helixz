#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <array>
#include <bit>

#if defined(__SHA__) && defined(__SSSE3__)
#include <immintrin.h>
#endif

namespace helixz {

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (zero external dependencies)
//   - Optional x86-64 SHA-NI acceleration when compiled with -msha / -march=native
//   - Fast unrolled portable C++20 scalar fallback
//   - Streaming arbitrary-length (>4 GB) hashing + constant-time digest comparison
// ============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t total_bytes = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    Sha256() { reset(); }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bytes = 0;
        buf_len = 0;
    }

    static inline uint32_t load_be32(const uint8_t* p) {
        uint32_t v;
        std::memcpy(&v, p, 4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        return v;
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_bswap32(v);
#else
        return (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8)  |
                static_cast<uint32_t>(p[3]);
#endif
    }

    static inline void store_be32(uint8_t* p, uint32_t v) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        std::memcpy(p, &v, 4);
#elif defined(__GNUC__) || defined(__clang__)
        v = __builtin_bswap32(v);
        std::memcpy(p, &v, 4);
#else
        p[0] = static_cast<uint8_t>(v >> 24);
        p[1] = static_cast<uint8_t>(v >> 16);
        p[2] = static_cast<uint8_t>(v >> 8);
        p[3] = static_cast<uint8_t>(v);
#endif
    }

    void process_blocks(const uint8_t* data, size_t nblocks) {
#if defined(__SHA__) && defined(__SSSE3__)
        const __m128i SHUF_MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
        __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[0])), 0xB1);
        __m128i state1 = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[4])), 0x1B);
        __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
        state1 = _mm_blend_epi16(state1, tmp, 0xF0);

        for (size_t bi = 0; bi < nblocks; ++bi, data += 64) {
            __m128i abef_save = state0;
            __m128i cdgh_save = state1;

            __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data +  0)), SHUF_MASK);
            __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16)), SHUF_MASK);
            __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32)), SHUF_MASK);
            __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48)), SHUF_MASK);

            auto rnd4 = [&](__m128i m, int k_off) {
                __m128i msg = _mm_add_epi32(m, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&K[k_off])));
                state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                msg = _mm_shuffle_epi32(msg, 0x0E);
                state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            };
            auto sched = [&](__m128i& m0, __m128i m1, __m128i m2, __m128i m3) {
                __m128i t = _mm_sha256msg1_epu32(m0, m1);
                t = _mm_add_epi32(t, _mm_alignr_epi8(m3, m2, 4));
                m0 = _mm_sha256msg2_epu32(t, m3);
            };

            rnd4(msg0,  0);
            rnd4(msg1,  4); sched(msg0, msg1, msg2, msg3);
            rnd4(msg2,  8); sched(msg1, msg2, msg3, msg0);
            rnd4(msg3, 12); sched(msg2, msg3, msg0, msg1);
            rnd4(msg0, 16); sched(msg3, msg0, msg1, msg2);
            rnd4(msg1, 20); sched(msg0, msg1, msg2, msg3);
            rnd4(msg2, 24); sched(msg1, msg2, msg3, msg0);
            rnd4(msg3, 28); sched(msg2, msg3, msg0, msg1);
            rnd4(msg0, 32); sched(msg3, msg0, msg1, msg2);
            rnd4(msg1, 36); sched(msg0, msg1, msg2, msg3);
            rnd4(msg2, 40); sched(msg1, msg2, msg3, msg0);
            rnd4(msg3, 44); sched(msg2, msg3, msg0, msg1);
            rnd4(msg0, 48); sched(msg3, msg0, msg1, msg2);
            rnd4(msg1, 52);
            rnd4(msg2, 56);
            rnd4(msg3, 60);

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        tmp = _mm_shuffle_epi32(state0, 0x1B);
        state1 = _mm_shuffle_epi32(state1, 0xB1);
        state0 = _mm_blend_epi16(tmp, state1, 0xF0);
        state1 = _mm_alignr_epi8(state1, tmp, 8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), state0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), state1);
#else
        auto rnd = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t& d,
                       uint32_t e, uint32_t f, uint32_t g, uint32_t& h,
                       uint32_t kw) {
            uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + kw;
            uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            d += t1;
            h = t1 + S0 + maj;
        };
        auto step_w = [](uint32_t w[16], int i) -> uint32_t {
            uint32_t w15 = w[(i + 1) & 15];
            uint32_t w2  = w[(i + 14) & 15];
            uint32_t s0 = std::rotr(w15, 7) ^ std::rotr(w15, 18) ^ (w15 >> 3);
            uint32_t s1 = std::rotr(w2, 17) ^ std::rotr(w2, 19) ^ (w2 >> 10);
            return w[i & 15] = w[i & 15] + s0 + w[(i + 9) & 15] + s1;
        };

        for (size_t bi = 0; bi < nblocks; ++bi, data += 64) {
            uint32_t w[16];
            for (int i = 0; i < 16; ++i) w[i] = load_be32(data + i * 4);

            uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
            uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

            // Rounds 0..15
            rnd(a,b,c,d,e,f,g,h, K[ 0] + w[ 0]); rnd(h,a,b,c,d,e,f,g, K[ 1] + w[ 1]);
            rnd(g,h,a,b,c,d,e,f, K[ 2] + w[ 2]); rnd(f,g,h,a,b,c,d,e, K[ 3] + w[ 3]);
            rnd(e,f,g,h,a,b,c,d, K[ 4] + w[ 4]); rnd(d,e,f,g,h,a,b,c, K[ 5] + w[ 5]);
            rnd(c,d,e,f,g,h,a,b, K[ 6] + w[ 6]); rnd(b,c,d,e,f,g,h,a, K[ 7] + w[ 7]);
            rnd(a,b,c,d,e,f,g,h, K[ 8] + w[ 8]); rnd(h,a,b,c,d,e,f,g, K[ 9] + w[ 9]);
            rnd(g,h,a,b,c,d,e,f, K[10] + w[10]); rnd(f,g,h,a,b,c,d,e, K[11] + w[11]);
            rnd(e,f,g,h,a,b,c,d, K[12] + w[12]); rnd(d,e,f,g,h,a,b,c, K[13] + w[13]);
            rnd(c,d,e,f,g,h,a,b, K[14] + w[14]); rnd(b,c,d,e,f,g,h,a, K[15] + w[15]);

            // Rounds 16..63 (rolling 16-word schedule, 8 rounds unrolled per iteration)
            for (int r = 16; r < 64; r += 8) {
                rnd(a,b,c,d,e,f,g,h, K[r + 0] + step_w(w, r + 0));
                rnd(h,a,b,c,d,e,f,g, K[r + 1] + step_w(w, r + 1));
                rnd(g,h,a,b,c,d,e,f, K[r + 2] + step_w(w, r + 2));
                rnd(f,g,h,a,b,c,d,e, K[r + 3] + step_w(w, r + 3));
                rnd(e,f,g,h,a,b,c,d, K[r + 4] + step_w(w, r + 4));
                rnd(d,e,f,g,h,a,b,c, K[r + 5] + step_w(w, r + 5));
                rnd(c,d,e,f,g,h,a,b, K[r + 6] + step_w(w, r + 6));
                rnd(b,c,d,e,f,g,h,a, K[r + 7] + step_w(w, r + 7));
            }

            state[0] += a; state[1] += b; state[2] += c; state[3] += d;
            state[4] += e; state[5] += f; state[6] += g; state[7] += h;
        }
#endif
    }

    void update(const void* ptr, size_t len) {
        if (len == 0) return;
        const uint8_t* data = static_cast<const uint8_t*>(ptr);
        total_bytes += len;

        if (buf_len > 0) {
            size_t need = 64 - buf_len;
            if (len < need) {
                std::memcpy(buf + buf_len, data, len);
                buf_len += len;
                return;
            }
            std::memcpy(buf + buf_len, data, need);
            process_blocks(buf, 1);
            data += need;
            len -= need;
            buf_len = 0;
        }

        size_t full_blocks = len >> 6;
        if (full_blocks > 0) {
            process_blocks(data, full_blocks);
            data += (full_blocks << 6);
            len &= 63u;
        }

        if (len > 0) {
            std::memcpy(buf, data, len);
            buf_len = len;
        }
    }

    void finalize(uint8_t out[32]) {
        uint64_t total_bits = total_bytes * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            process_blocks(buf, 1);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        store_be32(buf + 56, static_cast<uint32_t>(total_bits >> 32));
        store_be32(buf + 60, static_cast<uint32_t>(total_bits & 0xFFFFFFFFu));
        process_blocks(buf, 1);
        buf_len = 0;
        for (int i = 0; i < 8; ++i) store_be32(out + i * 4, state[i]);
    }

    static void hash_buf(const void* data, size_t len, uint8_t out[32]) {
        Sha256 s;
        s.update(data, len);
        s.finalize(out);
    }

    static bool equal(const uint8_t a[32], const uint8_t b[32]) {
        uint8_t diff = 0;
        for (int i = 0; i < 32; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
        return diff == 0;
    }

    static std::string hex(const uint8_t digest[32]) {
        static constexpr char H[17] = "0123456789abcdef";
        std::string s(64, '0');
        for (int i = 0; i < 32; ++i) {
            s[i * 2 + 0] = H[(digest[i] >> 4) & 0xFu];
            s[i * 2 + 1] = H[digest[i] & 0xFu];
        }
        return s;
    }
};

} // namespace helixz
