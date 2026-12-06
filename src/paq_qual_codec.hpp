#pragma once

#include "range_coder.hpp"
#include "fastq_parser.hpp"
#include "qual_codec.hpp"

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <atomic>

namespace helixz {

// ============================================================================
// HelixZ Ultra Mode (-3): Delta-Decomposed 13-Model PAQ/CMIX Logistic Quality
// Mixer + 2-Stage APM/SSE + Quality LZ77 + DNA 5-mer + Spatial K-Means Profile
// 100% Symmetric, Bit-Exact Lossless Encoder & Decoder
// ============================================================================

struct PaqLogitTables {
    int16_t stretch_tbl[4096];
    uint16_t squash_tbl[4096];
    int16_t tanh_tbl[4096]; // Q8 tanh in [-256, +256] for Q8 input in [-2048, +2047]

    PaqLogitTables() {
        for (int i = 0; i < 4096; ++i) {
            double p = (i + 0.5) / 4096.0;
            double s = std::log(p / (1.0 - p)) * 256.0;
            stretch_tbl[i] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lround(s)), -2047, 2047));
        }
        for (int i = 0; i < 4096; ++i) {
            double x = (i - 2048) / 256.0;
            double p = 1.0 / (1.0 + std::exp(-x));
            squash_tbl[i] = static_cast<uint16_t>(std::clamp(static_cast<int>(std::lround(p * 4096.0)), 1, 4095));
            double t = std::tanh(x);
            tanh_tbl[i] = static_cast<int16_t>(std::clamp(static_cast<int>(std::lround(t * 256.0)), -256, 256));
        }
    }
    inline int stretch(int p) const { return stretch_tbl[std::clamp(p, 0, 4095)]; }
    inline int squash(int x) const { return squash_tbl[std::clamp(x + 2048, 0, 4095)]; }
    inline int tanh_q8(int x) const { return tanh_tbl[std::clamp(x + 2048, 0, 4095)]; }
};

inline const PaqLogitTables& paq_logit_tables() {
    static const PaqLogitTables tbl;
    return tbl;
}

struct PaqBitMap {
    std::vector<uint32_t> tab;
    uint32_t mask = 0;

    void init(uint32_t size_pow2) {
        tab.assign(size_pow2, (32768u << 16));
        mask = size_pow2 - 1;
    }
    inline int pred(uint32_t h) const {
        return static_cast<int>(tab[h & mask] >> 20);
    }
    inline void update(uint32_t h, int bit) {
        uint32_t& cell = tab[h & mask];
        uint32_t p = cell >> 16;
        uint32_t c = cell & 0xFFFFu;
        uint32_t n = std::min<uint32_t>(c + 1, 255);
        int err = (bit ? 65535 : 0) - static_cast<int>(p);
        int sh = (c < 4) ? 2 : (c < 12 ? 3 : (c < 32 ? 4 : (c < 96 ? 5 : 6)));
        int np = std::clamp(static_cast<int>(p) + (err >> sh), 16, 65519);
        cell = (static_cast<uint32_t>(np) << 16) | n;
    }
};

struct PaqAPM {
    static constexpr int BINS = 33;
    std::vector<uint16_t> tab;
    uint32_t nctx = 0;
    int last_idx = 0;
    int last_w = 0;

    void init(uint32_t contexts) {
        nctx = contexts;
        tab.resize(static_cast<size_t>(contexts) * BINS);
        for (uint32_t c = 0; c < contexts; ++c) {
            for (int b = 0; b < BINS; ++b) {
                double x = ((b - 16) / 16.0) * 6.0;
                double p = 1.0 / (1.0 + std::exp(-x));
                tab[c * BINS + b] = static_cast<uint16_t>(std::clamp(static_cast<int>(p * 65536.0), 16, 65519));
            }
        }
    }
    inline int map(uint32_t ctx, int logit) {
        int x = std::clamp(logit + 2048, 0, 4095);
        int scaled = (x * (BINS - 1) * 256) >> 12;
        int bin = std::min(BINS - 2, scaled >> 8);
        int w = scaled & 255;
        last_idx = static_cast<int>((ctx % nctx) * BINS + bin);
        last_w = w;
        return ((tab[last_idx] * (256 - w) + tab[last_idx + 1] * w) >> 12);
    }
    inline void update(int bit) {
        int target = bit ? 65535 : 0;
        int p0 = tab[last_idx], p1 = tab[last_idx + 1];
        tab[last_idx]     = static_cast<uint16_t>(p0 + (((target - p0) * (256 - last_w)) >> 13));
        tab[last_idx + 1] = static_cast<uint16_t>(p1 + (((target - p1) * last_w) >> 13));
    }
};

struct PaqQualCodec {
    static constexpr int NM = 13;
    static constexpr int NH = 8;
    static constexpr uint32_t MIX_CTX = 4096;
    static constexpr uint32_t MLP_CTX = 64;

    static inline uint32_t h32(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<uint32_t>(x);
    }

    static inline int base_to_2b(uint8_t c) {
        switch (c) {
            case 'A': case 'a': return 0;
            case 'C': case 'c': return 1;
            case 'G': case 'g': return 2;
            case 'T': case 't': return 3;
            default: return 0;
        }
    }

    static inline int qdelta_bin(int d) {
        if (d == 0) return 4;
        if (d > 0) return std::min(8, 4 + ((d + 1) >> 1));
        return std::max(0, 4 - ((-d + 1) >> 1));
    }

    struct MixerState {
        PaqBitMap m[NM];
        std::vector<std::array<int32_t, NM>> W;
        // 64-bank fixed-point Residual MLP: NM(13) -> NH(8) tanh -> 1 logit residual
        struct MlpBank {
            int32_t w1[NH][NM];
            int32_t b1[NH];
            int32_t w2[NH];
        };
        std::vector<MlpBank> mlp;
        uint32_t last_hctx = 0;
        int last_h[NH]{};

        PaqAPM apm1, apm2;
        std::vector<uint8_t> qhist;
        std::vector<uint32_t> lz_head;

        void init(size_t total_bases) {
            m[0].init(1 << 16);
            m[1].init(1 << 19);
            m[2].init(1 << 20);
            m[3].init(1 << 19);
            m[4].init(1 << 19);
            m[5].init(1 << 18);
            m[6].init(1 << 19);
            m[7].init(1 << 19);
            m[8].init(1 << 19);
            m[9].init(1 << 20);
            m[10].init(1 << 19);
            m[11].init(1 << 18);
            m[12].init(1 << 18);
            W.resize(MIX_CTX);
            for (auto& w : W) w.fill(65536 / NM);
            mlp.resize(MLP_CTX);
            for (auto& bank : mlp) {
                for (int j = 0; j < NH; ++j) {
                    bank.b1[j] = 0;
                    bank.w2[j] = 0; // zero-init output weights -> zero cold-start regression!
                    for (int i = 0; i < NM; ++i) {
                        // Deterministic orthogonal-like symmetry-breaking init (Q12)
                        uint32_t r = h32(static_cast<uint64_t>(j * 31 + i * 7 + 13));
                        bank.w1[j][i] = ((r & 1u) ? 1 : -1) * static_cast<int32_t>(128 + (r & 127u));
                    }
                }
            }
            apm1.init(2048);
            apm2.init(2048);
            qhist.clear();
            qhist.reserve(total_bases);
            lz_head.assign(1 << 20, 0xFFFFFFFFu);
        }

        struct StepCtx {
            int q1, q2, q1_q, q2_q, q3_q;
            int d1_q, d2_q, pb, pb8, rl_bin, ew_bin, trend;
            int rc_id, dna3, dna5, hp_ctx, lz_lb, top_flags;
        };

        inline int predict_bit(const StepCtx& sc, int bctx, int lz_bit,
                               uint32_t k_out[NM], int x_out[NM],
                               uint32_t& mctx_out, int& p_mix_out) {
            const auto& LT = paq_logit_tables();
            k_out[0]  = h32((static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[1]  = h32((static_cast<uint64_t>(sc.q1) << 18) | (static_cast<uint64_t>(sc.q2) << 10) | bctx);
            k_out[2]  = h32((static_cast<uint64_t>(sc.q1) << 22) | (static_cast<uint64_t>(sc.q2_q) << 16) | (static_cast<uint64_t>(sc.q3_q) << 10) | bctx);
            k_out[3]  = h32((static_cast<uint64_t>(sc.d1_q) << 20) | (static_cast<uint64_t>(sc.d2_q) << 16) | (static_cast<uint64_t>(sc.q1_q) << 10) | bctx);
            k_out[4]  = h32((static_cast<uint64_t>(sc.pb) << 22) | (static_cast<uint64_t>(sc.q1) << 14) | (static_cast<uint64_t>(sc.q2_q) << 8) | bctx);
            k_out[5]  = h32((static_cast<uint64_t>(sc.rl_bin) << 18) | (static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[6]  = h32((static_cast<uint64_t>(sc.ew_bin) << 21) | (static_cast<uint64_t>(sc.trend) << 18) | (static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[7]  = h32((static_cast<uint64_t>(sc.rc_id) << 22) | (static_cast<uint64_t>(sc.pb8) << 18) | (static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[8]  = h32((static_cast<uint64_t>(sc.dna3) << 18) | (static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[9]  = h32((static_cast<uint64_t>(sc.dna5) << 16) | (static_cast<uint64_t>(sc.q1_q) << 10) | bctx);
            k_out[10] = h32((static_cast<uint64_t>(sc.hp_ctx) << 18) | (static_cast<uint64_t>(sc.q1) << 10) | bctx);
            k_out[11] = h32((static_cast<uint64_t>(sc.lz_lb) << 14) | (static_cast<uint64_t>(lz_bit) << 12) | (static_cast<uint64_t>(sc.q1_q) << 7) | (bctx & 127));
            k_out[12] = h32((static_cast<uint64_t>(sc.top_flags) << 14) | (static_cast<uint64_t>(sc.rl_bin) << 10) | bctx);

            mctx_out = (((sc.q1_q & 15) << 8) | ((sc.ew_bin & 3) << 6) | (bctx & 63)) & (MIX_CTX - 1);
            const auto& w = W[mctx_out];
            int64_t z_lin = 0;
            for (int i = 0; i < NM; ++i) {
                x_out[i] = LT.stretch(m[i].pred(k_out[i]));
                z_lin += static_cast<int64_t>(w[i]) * x_out[i];
            }

            // Residual 2-layer tanh MLP over all 13 stretched logits
            last_hctx = (((sc.ew_bin & 3) << 4) | (bctx & 15)) & (MLP_CTX - 1);
            const auto& bank = mlp[last_hctx];
            int64_t z_mlp = 0;
            for (int j = 0; j < NH; ++j) {
                int64_t acc = static_cast<int64_t>(bank.b1[j]) << 8;
                const int32_t* w1j = bank.w1[j];
                for (int i = 0; i < NM; ++i) {
                    acc += static_cast<int64_t>(w1j[i]) * x_out[i];
                }
                int h = LT.tanh_q8(static_cast<int>(acc >> 12));
                last_h[j] = h;
                z_mlp += static_cast<int64_t>(bank.w2[j]) * h;
            }

            int logit = std::clamp(static_cast<int>(z_lin >> 16) + static_cast<int>(z_mlp >> 12), -2047, 2047);
            p_mix_out = LT.squash(logit);
            int p_a1 = apm1.map(((sc.q1_q & 15) << 7) | (bctx & 127), logit);
            int p_a2 = apm2.map(((sc.pb8 & 7) << 8) | ((sc.ew_bin & 3) << 6) | (bctx & 63), logit);
            return std::clamp((p_mix_out * 2 + p_a1 + p_a2 + 2) >> 2, 1, 4095);
        }

        inline void update_bit(const uint32_t k[NM], const int x[NM], uint32_t mctx, int p_mix, int bit) {
            int err = (bit ? 4096 : 0) - p_mix;
            auto& w = W[mctx];
            for (int i = 0; i < NM; ++i) {
                int32_t dw = static_cast<int32_t>((static_cast<int64_t>(err) * x[i]) >> 16);
                w[i] = std::clamp(w[i] + dw, -262144, 524288);
                m[i].update(k[i], bit);
            }
            // Online fixed-point SGD backprop for Residual MLP
            auto& bank = mlp[last_hctx];
            for (int j = 0; j < NH; ++j) {
                int h = last_h[j];
                int32_t w2_old = bank.w2[j];
                int32_t dw2 = static_cast<int32_t>((static_cast<int64_t>(err) * h) >> 13);
                bank.w2[j] = std::clamp(w2_old + dw2, -16384, 16384);
                int dtanh = 256 - ((h * h) >> 8);
                int32_t g = static_cast<int32_t>((((static_cast<int64_t>(err) * w2_old) >> 12) * dtanh) >> 8);
                if (g != 0) {
                    bank.b1[j] = std::clamp(bank.b1[j] + (g >> 5), -32768, 32768);
                    int32_t* w1j = bank.w1[j];
                    for (int i = 0; i < NM; ++i) {
                        int32_t dw1 = static_cast<int32_t>((static_cast<int64_t>(g) * x[i]) >> 17);
                        w1j[i] = std::clamp(w1j[i] + dw1, -16384, 16384);
                    }
                }
            }
            apm1.update(bit);
            apm2.update(bit);
        }
    };

    static std::vector<int> cluster_read_profiles(
        const uint8_t* raw_buf, const FastqBlock& blk, const uint8_t c2i[256], int K)
    {
        size_t N = blk.records.size();
        std::vector<std::array<float, 8>> feat(N);
        for (size_t i = 0; i < N; ++i) {
            const auto& r = blk.records[i];
            const uint8_t* qp = raw_buf + r.qual.off;
            uint32_t L = r.qual.len;
            float sum[8] = {};
            int cnt[8] = {};
            for (uint32_t j = 0; j < L; ++j) {
                int b = std::min<int>(7, (j * 8) / std::max<uint32_t>(1, L));
                sum[b] += c2i[qp[j]];
                cnt[b]++;
            }
            for (int b = 0; b < 8; ++b) feat[i][b] = cnt[b] ? (sum[b] / cnt[b]) : 0.0f;
        }
        std::vector<std::array<float, 8>> cent(K);
        for (int k = 0; k < K; ++k) cent[k] = feat[(k * N) / K];
        std::vector<int> assign(N, 0);
        for (int it = 0; it < 10; ++it) {
            std::vector<std::array<double, 8>> acc(K);
            for (auto& a : acc) a.fill(0.0);
            std::vector<int> ccnt(K, 0);
            for (size_t i = 0; i < N; ++i) {
                int bk = 0; float bd = 1e30f;
                for (int k = 0; k < K; ++k) {
                    float d = 0;
                    for (int b = 0; b < 8; ++b) { float df = feat[i][b] - cent[k][b]; d += df * df; }
                    if (d < bd) { bd = d; bk = k; }
                }
                assign[i] = bk;
                ccnt[bk]++;
                for (int b = 0; b < 8; ++b) acc[bk][b] += feat[i][b];
            }
            for (int k = 0; k < K; ++k)
                if (ccnt[k] > 0) for (int b = 0; b < 8; ++b) cent[k][b] = static_cast<float>(acc[k][b] / ccnt[k]);
        }
        return assign;
    }

    static void encode_block(
        RangeEncoder& rc,
        const uint8_t* raw_buf,
        const FastqBlock& blk,
        std::vector<uint8_t>& alphabet_out,
        uint8_t& mode_sym_out)
    {
        bool seen[256] = {};
        uint64_t freq[256] = {};
        for (const auto& rec : blk.records) {
            const uint8_t* qp = raw_buf + rec.qual.off;
            for (uint32_t j = 0; j < rec.qual.len; ++j) {
                seen[qp[j]] = true;
                freq[qp[j]]++;
            }
        }
        alphabet_out.clear();
        uint8_t c2i[256];
        std::memset(c2i, 0, sizeof(c2i));
        uint64_t best_f = 0;
        mode_sym_out = 0;
        for (int c = 0; c < 256; ++c) {
            if (seen[c]) {
                uint8_t idx = static_cast<uint8_t>(alphabet_out.size());
                c2i[c] = idx;
                alphabet_out.push_back(static_cast<uint8_t>(c));
                if (freq[c] > best_f) { best_f = freq[c]; mode_sym_out = idx; }
            }
        }
        int A = static_cast<int>(alphabet_out.size());
        if (A <= 1 || blk.total_bases == 0) return;

        size_t N = blk.records.size();
        double avg_len = N ? (static_cast<double>(blk.total_bases) / N) : 0.0;
        bool use_km = (N > 2000 && avg_len >= 60.0);
        int num_cl = use_km ? 16 : 8;

        std::vector<int> rclass(N, 0);
        if (use_km) {
            rclass = cluster_read_profiles(raw_buf, blk, c2i, num_cl);
        } else {
            for (size_t i = 0; i < N; ++i) {
                const auto& r = blk.records[i];
                const uint8_t* qp = raw_buf + r.qual.off;
                uint64_t sum = 0;
                for (uint32_t j = 0; j < r.qual.len; ++j) sum += c2i[qp[j]];
                double mean = r.qual.len ? static_cast<double>(sum) / r.qual.len : 0.0;
                rclass[i] = std::clamp(static_cast<int>(mean * 8.0 / A), 0, 7);
            }
        }

        // Write 1-bit flag for num_cl (16 vs 8), then encode rclass[i] conditioned on prev_rclass
        rc.encode_bit(2048, use_km ? 1 : 0);
        {
            FastCDFPool rc_pool;
            rc_pool.init(num_cl, num_cl, 8, 2048, false);
            int prev_rc = 0;
            for (size_t i = 0; i < N; ++i) {
                uint16_t* cdf = rc_pool.ptr_of(prev_rc);
                if (cdf[num_cl] == 0) cdf = rc_pool.init_laplace(prev_rc, prev_rc);
                rc_pool.encode_cdf_only(rc, cdf, rclass[i]);
                prev_rc = rclass[i];
            }
        }

        MixerState st;
        st.init(blk.total_bases);
        int q_shift = (A > 64) ? 2 : (A > 32 ? 1 : 0);

        std::vector<uint8_t> rrun;
        for (size_t ri = 0; ri < N; ++ri) {
            const auto& rec = blk.records[ri];
            uint32_t L = rec.qual.len;
            const uint8_t* qp = raw_buf + rec.qual.off;
            const uint8_t* sp = raw_buf + rec.seq.off;
            int rc_id = rclass[ri];

            rrun.assign(L, 1);
            for (int j = static_cast<int>(L) - 2; j >= 0; --j) {
                rrun[j] = (sp[j] == sp[j + 1]) ? static_cast<uint8_t>(std::min<int>(15, rrun[j + 1] + 1)) : 1;
            }

            int q1 = A - 1, q2 = A - 1, q3 = A - 1, q4 = A - 1;
            int d1 = 0, d2 = 0, run_len = 0, ewma = 0, lrun = 1;
            uint32_t match_pos = 0xFFFFFFFFu;
            int match_len = 0;

            for (uint32_t j = 0; j < L; ++j) {
                int sym = c2i[qp[j]];
                if (j > 0 && sp[j] == sp[j - 1]) lrun = std::min(15, lrun + 1);
                else lrun = 1;

                auto gb = [&](int idx) -> int {
                    if (idx < 0 || idx >= static_cast<int>(L)) return 0;
                    return base_to_2b(sp[idx]);
                };
                int dna3 = (gb(j - 1) << 4) | (gb(j) << 2) | gb(j + 1);
                int dna5 = (gb(j - 2) << 8) | (dna3 << 2) | gb(j + 2);

                int lz_pred = -1, lz_lb = 0;
                if (match_pos != 0xFFFFFFFFu && match_pos < st.qhist.size()) {
                    lz_pred = st.qhist[match_pos];
                    lz_lb = std::min(7, match_len);
                } else if (st.qhist.size() >= 4) {
                    uint32_t g4 = (static_cast<uint32_t>(q1) << 21) ^ (static_cast<uint32_t>(q2) << 14) ^
                                  (static_cast<uint32_t>(q3) << 7) ^ static_cast<uint32_t>(q4);
                    uint32_t hp = st.lz_head[h32(g4) & ((1 << 20) - 1)];
                    if (hp != 0xFFFFFFFFu && hp < st.qhist.size()) {
                        match_pos = hp; match_len = 1;
                        lz_pred = st.qhist[match_pos]; lz_lb = 1;
                    }
                }

                MixerState::StepCtx sc;
                sc.q1 = q1; sc.q2 = q2;
                sc.q1_q = q1 >> q_shift;
                sc.q2_q = q2 >> q_shift;
                sc.q3_q = q3 >> (q_shift + 1);
                sc.d1_q = qdelta_bin(d1);
                sc.d2_q = qdelta_bin(d2);
                sc.pb = std::min<int>(15, (j * 16) / std::max<uint32_t>(1, L));
                sc.pb8 = sc.pb >> 1;
                sc.rl_bin = (run_len == 0) ? 0 : (run_len < 3 ? 1 : (run_len < 7 ? 2 : (run_len < 16 ? 3 : (run_len < 40 ? 4 : 5))));
                sc.ew_bin = std::min(7, ewma >> (q_shift + 2));
                sc.trend = (d1 == 0) ? 0 : (d1 > 0 ? (d1 > 3 ? 2 : 1) : (d1 < -3 ? 4 : 3));
                sc.rc_id = rc_id;
                sc.dna3 = dna3;
                sc.dna5 = dna5;
                sc.hp_ctx = (std::min(7, lrun) << 3) | std::min(7, static_cast<int>(rrun[j]));
                sc.lz_lb = lz_lb;
                sc.top_flags = ((q1 == A - 1) ? 4 : 0) | ((q2 == A - 1) ? 2 : 0) | ((run_len > 0) ? 1 : 0);

                auto code_bit = [&](int bctx, int bit, int lz_bit) {
                    uint32_t k[NM], mctx;
                    int x[NM], p_mix;
                    int p_fin = st.predict_bit(sc, bctx, lz_bit, k, x, mctx, p_mix);
                    rc.encode_bit(p_fin, bit);
                    st.update_bit(k, x, mctx, p_mix, bit);
                };

                int is_eq = (sym == q1) ? 1 : 0;
                code_bit(1, is_eq, (lz_pred < 0) ? 2 : ((lz_pred == q1) ? 1 : 0));
                if (!is_eq) {
                    bool can_up = (q1 < A - 1);
                    bool can_dn = (q1 > 0);
                    bool up = (can_up && can_dn) ? (sym > q1) : can_up;
                    if (can_up && can_dn) {
                        code_bit(2, up ? 1 : 0, (lz_pred < 0 || lz_pred == q1) ? 2 : ((lz_pred > q1) ? 1 : 0));
                    }
                    int mag = up ? (sym - q1 - 1) : (q1 - sym - 1);
                    int max_mag = up ? (A - 1 - q1 - 1) : (q1 - 1);
                    int lz_mag = (lz_pred >= 0 && lz_pred != q1 && ((lz_pred > q1) == up))
                                     ? (up ? (lz_pred - q1 - 1) : (q1 - lz_pred - 1)) : -1;
                    int lo = 0, hi = max_mag + 1;
                    int bbase = up ? 3 : 200;
                    int ustep = 0;
                    while (lo + 1 < hi && ustep < 4) {
                        int is_lo = (mag == lo) ? 1 : 0;
                        code_bit(bbase + ustep, is_lo, (lz_mag < 0) ? 2 : ((lz_mag == lo) ? 1 : 0));
                        if (is_lo) { hi = lo + 1; break; }
                        lo++; ustep++;
                    }
                    int tnode = 1;
                    while (lo + 1 < hi) {
                        int mid = (lo + hi) >> 1;
                        int bit = (mag >= mid) ? 1 : 0;
                        code_bit(bbase + 8 + (tnode & 127), bit, (lz_mag < 0) ? 2 : ((lz_mag >= mid) ? 1 : 0));
                        if (bit) { lo = mid; tnode = (tnode << 1) | 1; }
                        else     { hi = mid; tnode = (tnode << 1); }
                    }
                }

                if (match_pos != 0xFFFFFFFFu) {
                    if (match_pos < st.qhist.size() && st.qhist[match_pos] == sym) {
                        match_pos++;
                        match_len = std::min(64, match_len + 1);
                    } else {
                        match_pos = 0xFFFFFFFFu;
                        match_len = 0;
                    }
                }
                if (st.qhist.size() >= 4) {
                    uint32_t g4 = (static_cast<uint32_t>(q1) << 21) ^ (static_cast<uint32_t>(q2) << 14) ^
                                  (static_cast<uint32_t>(q3) << 7) ^ static_cast<uint32_t>(q4);
                    st.lz_head[h32(g4) & ((1 << 20) - 1)] = static_cast<uint32_t>(st.qhist.size());
                }
                st.qhist.push_back(static_cast<uint8_t>(sym));

                if (sym == q1) run_len++; else run_len = 0;
                int nd = sym - q1;
                ewma = (ewma * 3 + (std::abs(nd) << 2) + 2) >> 2;
                d2 = d1; d1 = nd;
                q4 = q3; q3 = q2; q2 = q1; q1 = sym;
            }
        }
    }

    static void decode_block(
        RangeDecoder& rd,
        const std::vector<uint32_t>& lengths,
        const uint8_t* dna_flat,
        const std::vector<uint8_t>& alphabet,
        std::vector<uint8_t>& qual_out,
        const std::atomic<uint32_t>* dna_ready_reads = nullptr)
    {
        uint64_t total_bases = 0;
        for (uint32_t l : lengths) total_bases += l;
        qual_out.resize(total_bases);
        int A = static_cast<int>(alphabet.size());
        if (A == 0 || total_bases == 0) return;
        if (A == 1) {
            std::memset(qual_out.data(), alphabet[0], total_bases);
            return;
        }

        size_t N = lengths.size();
        bool use_km = (rd.decode_bit(2048) != 0);
        int num_cl = use_km ? 16 : 8;

        std::vector<int> rclass(N, 0);
        {
            FastCDFPool rc_pool;
            rc_pool.init(num_cl, num_cl, 8, 2048, false);
            int prev_rc = 0;
            for (size_t i = 0; i < N; ++i) {
                uint16_t* cdf = rc_pool.ptr_of(prev_rc);
                if (cdf[num_cl] == 0) cdf = rc_pool.init_laplace(prev_rc, prev_rc);
                int c = rc_pool.decode_cdf_only(rd, cdf);
                rclass[i] = c;
                prev_rc = c;
            }
        }

        MixerState st;
        st.init(total_bases);
        int q_shift = (A > 64) ? 2 : (A > 32 ? 1 : 0);

        uint64_t base_off = 0;
        std::vector<uint8_t> rrun;
        for (size_t ri = 0; ri < N; ++ri) {
            if (dna_ready_reads) {
                while (dna_ready_reads->load(std::memory_order_acquire) <= ri) {
                    // Brief spin/yield while DNA thread catches up
                }
            }
            uint32_t L = lengths[ri];
            const uint8_t* sp = dna_flat + base_off;
            uint8_t* qdst = qual_out.data() + base_off;
            int rc_id = rclass[ri];

            rrun.assign(L, 1);
            for (int j = static_cast<int>(L) - 2; j >= 0; --j) {
                rrun[j] = (sp[j] == sp[j + 1]) ? static_cast<uint8_t>(std::min<int>(15, rrun[j + 1] + 1)) : 1;
            }

            int q1 = A - 1, q2 = A - 1, q3 = A - 1, q4 = A - 1;
            int d1 = 0, d2 = 0, run_len = 0, ewma = 0, lrun = 1;
            uint32_t match_pos = 0xFFFFFFFFu;
            int match_len = 0;

            for (uint32_t j = 0; j < L; ++j) {
                if (j > 0 && sp[j] == sp[j - 1]) lrun = std::min(15, lrun + 1);
                else lrun = 1;

                auto gb = [&](int idx) -> int {
                    if (idx < 0 || idx >= static_cast<int>(L)) return 0;
                    return base_to_2b(sp[idx]);
                };
                int dna3 = (gb(j - 1) << 4) | (gb(j) << 2) | gb(j + 1);
                int dna5 = (gb(j - 2) << 8) | (dna3 << 2) | gb(j + 2);

                int lz_pred = -1, lz_lb = 0;
                if (match_pos != 0xFFFFFFFFu && match_pos < st.qhist.size()) {
                    lz_pred = st.qhist[match_pos];
                    lz_lb = std::min(7, match_len);
                } else if (st.qhist.size() >= 4) {
                    uint32_t g4 = (static_cast<uint32_t>(q1) << 21) ^ (static_cast<uint32_t>(q2) << 14) ^
                                  (static_cast<uint32_t>(q3) << 7) ^ static_cast<uint32_t>(q4);
                    uint32_t hp = st.lz_head[h32(g4) & ((1 << 20) - 1)];
                    if (hp != 0xFFFFFFFFu && hp < st.qhist.size()) {
                        match_pos = hp; match_len = 1;
                        lz_pred = st.qhist[match_pos]; lz_lb = 1;
                    }
                }

                MixerState::StepCtx sc;
                sc.q1 = q1; sc.q2 = q2;
                sc.q1_q = q1 >> q_shift;
                sc.q2_q = q2 >> q_shift;
                sc.q3_q = q3 >> (q_shift + 1);
                sc.d1_q = qdelta_bin(d1);
                sc.d2_q = qdelta_bin(d2);
                sc.pb = std::min<int>(15, (j * 16) / std::max<uint32_t>(1, L));
                sc.pb8 = sc.pb >> 1;
                sc.rl_bin = (run_len == 0) ? 0 : (run_len < 3 ? 1 : (run_len < 7 ? 2 : (run_len < 16 ? 3 : (run_len < 40 ? 4 : 5))));
                sc.ew_bin = std::min(7, ewma >> (q_shift + 2));
                sc.trend = (d1 == 0) ? 0 : (d1 > 0 ? (d1 > 3 ? 2 : 1) : (d1 < -3 ? 4 : 3));
                sc.rc_id = rc_id;
                sc.dna3 = dna3;
                sc.dna5 = dna5;
                sc.hp_ctx = (std::min(7, lrun) << 3) | std::min(7, static_cast<int>(rrun[j]));
                sc.lz_lb = lz_lb;
                sc.top_flags = ((q1 == A - 1) ? 4 : 0) | ((q2 == A - 1) ? 2 : 0) | ((run_len > 0) ? 1 : 0);

                auto dec_bit = [&](int bctx, int lz_bit) -> int {
                    uint32_t k[NM], mctx;
                    int x[NM], p_mix;
                    int p_fin = st.predict_bit(sc, bctx, lz_bit, k, x, mctx, p_mix);
                    int bit = rd.decode_bit(p_fin);
                    st.update_bit(k, x, mctx, p_mix, bit);
                    return bit;
                };

                int sym = q1;
                int is_eq = dec_bit(1, (lz_pred < 0) ? 2 : ((lz_pred == q1) ? 1 : 0));
                if (!is_eq) {
                    bool can_up = (q1 < A - 1);
                    bool can_dn = (q1 > 0);
                    bool up;
                    if (can_up && can_dn) {
                        up = (dec_bit(2, (lz_pred < 0 || lz_pred == q1) ? 2 : ((lz_pred > q1) ? 1 : 0)) != 0);
                    } else {
                        up = can_up;
                    }
                    int max_mag = up ? (A - 1 - q1 - 1) : (q1 - 1);
                    int lz_mag = (lz_pred >= 0 && lz_pred != q1 && ((lz_pred > q1) == up))
                                     ? (up ? (lz_pred - q1 - 1) : (q1 - lz_pred - 1)) : -1;
                    int lo = 0, hi = max_mag + 1;
                    int bbase = up ? 3 : 200;
                    int ustep = 0;
                    while (lo + 1 < hi && ustep < 4) {
                        int is_lo = dec_bit(bbase + ustep, (lz_mag < 0) ? 2 : ((lz_mag == lo) ? 1 : 0));
                        if (is_lo) { hi = lo + 1; break; }
                        lo++; ustep++;
                    }
                    int tnode = 1;
                    while (lo + 1 < hi) {
                        int mid = (lo + hi) >> 1;
                        int bit = dec_bit(bbase + 8 + (tnode & 127), (lz_mag < 0) ? 2 : ((lz_mag >= mid) ? 1 : 0));
                        if (bit) { lo = mid; tnode = (tnode << 1) | 1; }
                        else     { hi = mid; tnode = (tnode << 1); }
                    }
                    int mag = lo;
                    sym = up ? (q1 + 1 + mag) : (q1 - 1 - mag);
                }

                qdst[j] = alphabet[sym];

                if (match_pos != 0xFFFFFFFFu) {
                    if (match_pos < st.qhist.size() && st.qhist[match_pos] == sym) {
                        match_pos++;
                        match_len = std::min(64, match_len + 1);
                    } else {
                        match_pos = 0xFFFFFFFFu;
                        match_len = 0;
                    }
                }
                if (st.qhist.size() >= 4) {
                    uint32_t g4 = (static_cast<uint32_t>(q1) << 21) ^ (static_cast<uint32_t>(q2) << 14) ^
                                  (static_cast<uint32_t>(q3) << 7) ^ static_cast<uint32_t>(q4);
                    st.lz_head[h32(g4) & ((1 << 20) - 1)] = static_cast<uint32_t>(st.qhist.size());
                }
                st.qhist.push_back(static_cast<uint8_t>(sym));

                if (sym == q1) run_len++; else run_len = 0;
                int nd = sym - q1;
                ewma = (ewma * 3 + (std::abs(nd) << 2) + 2) >> 2;
                d2 = d1; d1 = nd;
                q4 = q3; q3 = q2; q2 = q1; q1 = sym;
            }
            base_off += L;
        }
    }
};

} // namespace helixz
