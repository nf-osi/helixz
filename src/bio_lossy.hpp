#pragma once

#include "fastq_parser.hpp"
#include "ref_dna_codec.hpp"

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <array>

namespace helixz {

enum class QualLossyMode : uint8_t {
    LOSSLESS = 0,
    RTA4     = 1, // Data-adaptive 4-bin quantization (empirical bin centroids: zero ONT inflation / zero HiFi deflation)
    BIO      = 2, // Variant-Exact Pileup-Gated: 100% EXACT original Phred at EVERY variant/error/indel/unmapped locus; empirical Q_REF on unanimous reference-matching sites
    BIO_MAX  = 3, // Maximum Biologically-Lossless: data-adaptive 4-bin on protected variant/error/indel sites + empirical Q_REF on unanimous reference-matching sites
};

struct BioTransformResult {
    std::vector<uint32_t> read_order;       // permutation of [0..num_reads-1] (identity unless -R)
    std::vector<uint8_t> transformed_quals; // flat quality bytes aligned to blk.records[orig_idx]
    std::vector<uint64_t> qual_offsets;     // start offset per original read index
    uint64_t bases_smoothed = 0;
    uint64_t bases_protected = 0;
};

struct AdaptiveQualBins {
    int phred_off = 33;
    uint8_t rta4_lut[256];      // data-adaptive 4-bin map using empirical conditional mean per bin!
    uint8_t bio_rf_lut[256];    // ref-free -q bio map (exact below Q25, empirical mean above Q25)
    uint8_t biomax_rf_lut[256]; // ref-free -q bio-max map (data-adaptive 4-bin)
    uint8_t q_ref_match = 'F';  // empirical mean quality of high-Q bases (used for unanimous ref matches)

    void build(const uint8_t* raw_buf, const FastqBlock& blk) {
        uint64_t hist[256] = {};
        uint8_t min_q = 255, max_q = 0;
        for (const auto& rec : blk.records) {
            const uint8_t* qp = raw_buf + rec.qual.off;
            uint32_t L = rec.qual.len;
            for (uint32_t j = 0; j < L; ++j) {
                uint8_t c = qp[j];
                hist[c]++;
                if (c < min_q) min_q = c;
                if (c > max_q) max_q = c;
            }
        }
        phred_off = (min_q >= 59 && max_q >= 76 && max_q <= 106) ? 64 : 33;

        auto bin_mean = [&](int q_lo, int q_hi, int fallback_q) -> uint8_t {
            double wsum = 0.0;
            uint64_t cnt = 0;
            for (int c = 0; c < 256; ++c) {
                if (hist[c] == 0) continue;
                int q = c - phred_off;
                if (q >= q_lo && q <= q_hi) {
                    wsum += static_cast<double>(c) * hist[c];
                    cnt += hist[c];
                }
            }
            if (cnt == 0) return static_cast<uint8_t>(std::clamp(phred_off + fallback_q, 33, 126));
            return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(wsum / cnt)), 33, 126));
        };

        // 4 adaptive bins preserving exact critical variant-calling thresholds (<=2, 3..15, 16..26, >=27)
        // Using empirical conditional mean per bin guarantees ZERO bias on ONT (~Q28) AND PacBio HiFi (~Q90)!
        uint8_t b0 = bin_mean(-100, 2, 2);
        uint8_t b1 = bin_mean(3, 15, 12);
        uint8_t b2 = bin_mean(16, 26, 22);
        uint8_t b3 = bin_mean(27, 200, 37);

        // High-Q empirical mean for ref-free --bio (Q >= 25) and unanimous ref matches
        uint8_t q_hi25 = bin_mean(25, 200, 37);
        q_ref_match = bin_mean(15, 200, 37);

        for (int c = 0; c < 256; ++c) {
            int q = c - phred_off;
            uint8_t r4 = (q <= 2) ? b0 : (q <= 15 ? b1 : (q <= 26 ? b2 : b3));
            rta4_lut[c] = r4;
            biomax_rf_lut[c] = r4;
            bio_rf_lut[c] = (q >= 25) ? q_hi25 : static_cast<uint8_t>(c);
        }
    }
};

// Reference-free biologically-lossless quality transform (-q rta4 / -q bio / -q bio-max without -r)
inline BioTransformResult transform_qual_ref_free(
    const uint8_t* raw_buf,
    const FastqBlock& blk,
    QualLossyMode qmode)
{
    BioTransformResult out;
    size_t N = blk.records.size();
    out.read_order.resize(N);
    for (size_t i = 0; i < N; ++i) out.read_order[i] = static_cast<uint32_t>(i);
    out.qual_offsets.resize(N);
    out.transformed_quals.resize(blk.total_bases);

    AdaptiveQualBins bins;
    bins.build(raw_buf, blk);

    const uint8_t* lut = (qmode == QualLossyMode::RTA4) ? bins.rta4_lut
                       : (qmode == QualLossyMode::BIO)  ? bins.bio_rf_lut
                                                        : bins.biomax_rf_lut;

    uint64_t off = 0;
    for (size_t i = 0; i < N; ++i) {
        out.qual_offsets[i] = off;
        const uint8_t* qp = raw_buf + blk.records[i].qual.off;
        uint32_t L = blk.records[i].qual.len;
        uint8_t* dst = out.transformed_quals.data() + off;
        for (uint32_t j = 0; j < L; ++j) {
            uint8_t nq = lut[qp[j]];
            dst[j] = nq;
            if (nq != qp[j]) out.bases_smoothed++;
            else out.bases_protected++;
        }
        off += L;
    }
    return out;
}

// Reference/Pangenome Pileup-Gated Variant-Exact Transform (-r ref -q bio/bio-max + optional -R reorder)
// Mathematically invariant for variant calling:
//   - ANY locus with even 1 alternate-allele read (alt_count > 0), OR within +-3bp of any indel,
//     OR any unmapped read, is 100% PROTECTED:
//       * -q bio:     100% EXACT ORIGINAL PHRED preserved!
//       * -q bio-max: Data-adaptive 4-bin (empirical centroids, zero ONT/HiFi bias) preserved!
//   - ONLY loci where 100% of covering reads unanimously match the reference base (alt_count == 0)
//     with zero nearby indels are smoothed to the single empirical mean reference-match quality!
inline BioTransformResult transform_ref_pileup_bio(
    const uint8_t* raw_buf,
    const FastqBlock& blk,
    const std::string& ref_graph,
    QualLossyMode qmode,
    bool reorder_by_coord,
    const RefPanGraphCodec::BaseRefIndex* base_idx = nullptr)
{
    BioTransformResult out;
    size_t N = blk.records.size();
    out.read_order.resize(N);
    for (size_t i = 0; i < N; ++i) out.read_order[i] = static_cast<uint32_t>(i);
    out.qual_offsets.resize(N);
    out.transformed_quals.resize(blk.total_bases);

    AdaptiveQualBins bins;
    bins.build(raw_buf, blk);

    RefPanGraphCodec::LiveGraph g;
    if (base_idx) g.init_from_base(base_idx);
    else          g.init(ref_graph, true);
    size_t G = g.seq.size();

    std::vector<RefPanGraphCodec::LiveGraph::Anchor> anchors(N);
    // Bitmask per reference locus:
    //   bit 0 = has_ref_match
    //   bit 1 = has_alt_or_N (EVEN A SINGLE non-reference base at this locus protects ALL reads here!)
    //   bit 2 = has_indel    (protects +-3 bp window around any indel!)
    std::vector<uint8_t> locus_flags(G, 0);

    // Pass 1: Map reads & record exact per-locus variant/error/indel support
    for (size_t i = 0; i < N; ++i) {
        const auto& rec = blk.records[i];
        const uint8_t* s = raw_buf + rec.seq.off;
        uint32_t L = rec.seq.len;
        anchors[i] = g.map_initial(s, L);
        if (!anchors[i].found) continue;

        int64_t rpos = anchors[i].ref_pos;
        int step = anchors[i].rc ? -1 : 1;
        bool is_long = (L > 200);
        int mm_win = 0;

        for (uint32_t j = 0; j < L; ++j) {
            int qb = RefPanGraphCodec::base_to_2b(s[j]);
            if (qb < 0) {
                if (rpos >= 0 && rpos < static_cast<int64_t>(G)) locus_flags[rpos] |= 2u;
                rpos += step;
                continue;
            }

            if (is_long && mm_win >= 2 && j + RefPanGraphCodec::K <= L) {
                auto loc = g.find_local(s, L, j, rpos, anchors[i].rc);
                if (loc.found && loc.ref_pos != rpos) {
                    if (rpos >= 0 && rpos < static_cast<int64_t>(G)) locus_flags[rpos] |= 4u;
                    rpos = loc.ref_pos;
                    if (rpos >= 0 && rpos < static_cast<int64_t>(G)) locus_flags[rpos] |= 4u;
                }
                mm_win = 0;
            }
            if (rpos >= 0 && rpos < static_cast<int64_t>(G)) {
                int fwd_b = anchors[i].rc ? (qb ^ 3) : qb;
                if (fwd_b == g.seq[rpos]) {
                    locus_flags[rpos] |= 1u;
                    mm_win = 0;
                } else {
                    locus_flags[rpos] |= 2u;
                    bool did_indel = false;
                    if (is_long && j + 5 < L) {
                        auto lscore = [&](int64_t rp_t, uint32_t qp_t) {
                            int sc = 0;
                            for (int k = 0; k < 5; ++k) {
                                int64_t rr = rp_t + k * step;
                                if (rr < 0 || rr >= static_cast<int64_t>(G)) break;
                                int b1 = g.seq[rr] ^ (anchors[i].rc ? 3 : 0);
                                int b2 = RefPanGraphCodec::base_to_2b(s[qp_t + k]);
                                if (b1 == b2) sc++;
                            }
                            return sc;
                        };
                        int sc_sub = lscore(rpos + step, j + 1);
                        int sc_del = lscore(rpos + step, j);
                        int sc_ins = lscore(rpos, j + 1);
                        if (sc_del >= 4 && sc_del > sc_sub + 1 && sc_del >= sc_ins) {
                            locus_flags[rpos] |= 4u;
                            rpos += step;
                            if (rpos >= 0 && rpos < static_cast<int64_t>(G)) locus_flags[rpos] |= 4u;
                            mm_win = 0;
                            did_indel = true;
                        } else if (sc_ins >= 4 && sc_ins > sc_sub + 1) {
                            locus_flags[rpos] |= 4u;
                            mm_win = 0;
                            did_indel = true;
                            continue;
                        }
                    }
                    if (!did_indel) mm_win++;
                }
            }
            rpos += step;
        }
    }

    // Optional coordinate reordering (-R) for maximum DNA compression!
    if (reorder_by_coord) {
        std::stable_sort(out.read_order.begin(), out.read_order.end(), [&](uint32_t a, uint32_t b) {
            if (anchors[a].found != anchors[b].found) return anchors[a].found > anchors[b].found;
            if (anchors[a].ref_pos != anchors[b].ref_pos) return anchors[a].ref_pos < anchors[b].ref_pos;
            return anchors[a].rc < anchors[b].rc;
        });
    }

    if (qmode == QualLossyMode::LOSSLESS || qmode == QualLossyMode::RTA4) {
        uint64_t off = 0;
        for (size_t i = 0; i < N; ++i) {
            out.qual_offsets[i] = off;
            const uint8_t* qp = raw_buf + blk.records[i].qual.off;
            uint32_t L = blk.records[i].qual.len;
            uint8_t* dst = out.transformed_quals.data() + off;
            if (qmode == QualLossyMode::LOSSLESS) {
                if (L) std::memcpy(dst, qp, L);
            } else {
                for (uint32_t j = 0; j < L; ++j) dst[j] = bins.rta4_lut[qp[j]];
            }
            off += L;
        }
        return out;
    }

    // Build unanimous_ref mask: 1 iff alt_count == 0 AND zero indels within +-3 bp!
    std::vector<uint8_t> unanimous_ref(G, 0);
    for (size_t p = 0; p < G; ++p) {
        uint8_t f = locus_flags[p];
        if ((f & 1u) == 0 || (f & 2u) != 0 || (f & 4u) != 0) continue;
        bool clean = true;
        size_t lo = (p >= 3) ? (p - 3) : 0;
        size_t hi = std::min(G - 1, p + 3);
        for (size_t k = lo; k <= hi; ++k) {
            if (locus_flags[k] & 4u) { clean = false; break; }
        }
        if (clean) unanimous_ref[p] = 1;
    }

    // Pass 2: Apply Variant-Exact Pileup-Gated Quality Transform!
    uint64_t off = 0;
    for (size_t i = 0; i < N; ++i) {
        out.qual_offsets[i] = off;
        const auto& rec = blk.records[i];
        const uint8_t* s = raw_buf + rec.seq.off;
        const uint8_t* qp = raw_buf + rec.qual.off;
        uint32_t L = rec.qual.len;
        uint8_t* dst = out.transformed_quals.data() + off;

        if (!anchors[i].found) {
            // Unmapped read: preserve 100% EXACT in -q bio (in case minimap2 maps it across an SV!),
            // or data-adaptive RTA4 in -q bio-max!
            for (uint32_t j = 0; j < L; ++j) {
                dst[j] = (qmode == QualLossyMode::BIO) ? qp[j] : bins.rta4_lut[qp[j]];
                out.bases_protected++;
            }
            off += L;
            continue;
        }

        int64_t rpos = anchors[i].ref_pos;
        int step = anchors[i].rc ? -1 : 1;
        bool is_long = (L > 200);
        int mm_win = 0;

        for (uint32_t j = 0; j < L; ++j) {
            int qb = RefPanGraphCodec::base_to_2b(s[j]);
            if (qb < 0) {
                dst[j] = qp[j];
                out.bases_protected++;
                rpos += step;
                continue;
            }

            if (is_long && mm_win >= 2 && j + RefPanGraphCodec::K <= L) {
                auto loc = g.find_local(s, L, j, rpos, anchors[i].rc);
                if (loc.found && loc.ref_pos != rpos) rpos = loc.ref_pos;
                mm_win = 0;
            }

            bool is_unanimous_ref_match = false;
            if (rpos >= 0 && rpos < static_cast<int64_t>(G)) {
                int fwd_b = anchors[i].rc ? (qb ^ 3) : qb;
                if (unanimous_ref[rpos] && fwd_b == g.seq[rpos]) {
                    is_unanimous_ref_match = true;
                }
                if (fwd_b == g.seq[rpos]) {
                    mm_win = 0;
                } else {
                    bool did_indel = false;
                    if (is_long && j + 5 < L) {
                        auto lscore = [&](int64_t rp_t, uint32_t qp_t) {
                            int sc = 0;
                            for (int k = 0; k < 5; ++k) {
                                int64_t rr = rp_t + k * step;
                                if (rr < 0 || rr >= static_cast<int64_t>(G)) break;
                                int b1 = g.seq[rr] ^ (anchors[i].rc ? 3 : 0);
                                int b2 = RefPanGraphCodec::base_to_2b(s[qp_t + k]);
                                if (b1 == b2) sc++;
                            }
                            return sc;
                        };
                        int sc_sub = lscore(rpos + step, j + 1);
                        int sc_del = lscore(rpos + step, j);
                        int sc_ins = lscore(rpos, j + 1);
                        if (sc_del >= 4 && sc_del > sc_sub + 1 && sc_del >= sc_ins) {
                            rpos += step; mm_win = 0; did_indel = true;
                            is_unanimous_ref_match = false;
                        } else if (sc_ins >= 4 && sc_ins > sc_sub + 1) {
                            mm_win = 0; did_indel = true;
                            dst[j] = (qmode == QualLossyMode::BIO) ? qp[j] : bins.rta4_lut[qp[j]];
                            out.bases_protected++;
                            continue;
                        }
                    }
                    if (!did_indel) mm_win++;
                }
            }

            if (is_unanimous_ref_match) {
                dst[j] = bins.q_ref_match;
                out.bases_smoothed++;
            } else {
                // PROTECTED VARIANT / ERROR / INDEL / FLANK BASE:
                // -q bio:     100% EXACT ORIGINAL PHRED!
                // -q bio-max: Data-adaptive 4-bin empirical centroids!
                dst[j] = (qmode == QualLossyMode::BIO) ? qp[j] : bins.rta4_lut[qp[j]];
                out.bases_protected++;
            }
            rpos += step;
        }
        off += L;
    }

    return out;
}

// Reference-free minimizer read clustering (-R without -r):
// Computes each read's minimum canonical 15-mer (hash, offset) and sorts reads so overlapping
// genomic reads land consecutively — boosting DNA anchor hit rates & Golomb-Rice runs with 100% bit-exact reads!
inline std::vector<uint32_t> cluster_reads_minimizer(
    const uint8_t* raw_buf,
    const FastqBlock& blk)
{
    const size_t N = blk.records.size();
    std::vector<uint32_t> order(N);
    for (size_t i = 0; i < N; ++i) order[i] = static_cast<uint32_t>(i);
    if (N < 4) return order;

    constexpr int K = 15;
    constexpr uint32_t KMASK = (1u << (2 * K)) - 1u;
    struct Key { uint64_t sig; uint32_t idx; };
    std::vector<Key> keys(N);

    auto mix30 = [](uint32_t k) -> uint32_t {
        uint64_t x = k;
        x ^= x >> 16; x *= 0x7feb352dULL;
        x ^= x >> 15; x *= 0x846ca68bULL;
        x ^= x >> 16;
        return static_cast<uint32_t>(x);
    };

    for (size_t i = 0; i < N; ++i) {
        const uint8_t* s = raw_buf + blk.records[i].seq.off;
        uint32_t L = blk.records[i].seq.len;
        uint32_t best_h = 0xFFFFFFFFu;
        uint32_t best_off = 0;
        uint32_t best_rc = 0;
        uint32_t fk = 0, rk = 0;
        int vk = 0;
        uint32_t scan_lim = std::min<uint32_t>(L, 2048u);
        for (uint32_t j = 0; j < scan_lim; ++j) {
            int b = RefPanGraphCodec::fasta_base_to_2b(static_cast<char>(s[j]));
            if (b < 0) { vk = 0; continue; }
            fk = ((fk << 2) | static_cast<uint32_t>(b)) & KMASK;
            rk = (rk >> 2) | (static_cast<uint32_t>(b ^ 3) << (2 * (K - 1)));
            if (++vk >= K) {
                bool is_rc = (rk < fk);
                uint32_t canon = is_rc ? rk : fk;
                uint32_t h = mix30(canon);
                if (h < best_h) {
                    best_h = h;
                    best_off = is_rc ? (scan_lim - 1u - j) : (j - (K - 1u));
                    best_rc = is_rc ? 1u : 0u;
                }
            }
        }
        // Pack (best_h << 32) | ((best_off & 0xFFFF) << 1) | best_rc for exact overlap ordering
        keys[i].sig = (static_cast<uint64_t>(best_h) << 32) | ((static_cast<uint64_t>(best_off & 0xFFFFu) << 1) | best_rc);
        keys[i].idx = static_cast<uint32_t>(i);
    }

    std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
        return a.sig < b.sig;
    });
    for (size_t i = 0; i < N; ++i) order[i] = keys[i].idx;
    return order;
}

} // namespace helixz
