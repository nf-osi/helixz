#pragma once

#include "range_coder.hpp"
#include "fastq_parser.hpp"

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <unordered_map>
#include <atomic>
#include <array>
#include <mutex>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace helixz {

// ============================================================================
// HelixZ Reference & Pangenome Variation Graph DNA Engine (-r ref1.fa[,ref2.fa,...])
//   - Deterministic multi-strain variation graph construction (bubbles + islands)
//   - Causal Live Graph Expansion (dynamically absorbs plasmids / novel islands)
//   - Online Causal Sample-Consensus Variant Patching (0 bits for strain SNPs)
//   - 1-bp Indel Fast Op + Piecewise Seed-Chain Re-Anchoring (PacBio HiFi / ONT)
//   - Near-Prev-Pos Delta Coordinate Coding (automatic extra win on sorted/PE FASTQ)
//   - Zero-Hash-Table Decoder (ultra-fast bit-exact decompression)
//   - 64-bit FNV-1a Reference Checksum Verification
// ============================================================================

namespace ref_detail {
static constexpr std::array<int8_t, 256> make_base2_lut() {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = -1;
    t['A'] = 0; t['C'] = 1; t['G'] = 2; t['T'] = 3;
    return t;
}
static constexpr std::array<int8_t, 256> make_fasta2_lut() {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = -1;
    t['A'] = 0; t['a'] = 0;
    t['C'] = 1; t['c'] = 1;
    t['G'] = 2; t['g'] = 2;
    t['T'] = 3; t['t'] = 3;
    return t;
}
static constexpr std::array<uint8_t, 256> make_rc4_lut() {
    std::array<uint8_t, 256> t{};
    for (uint32_t x = 0; x < 256; ++x) {
        uint32_t a0 = x & 3u;
        uint32_t a1 = (x >> 2) & 3u;
        uint32_t a2 = (x >> 4) & 3u;
        uint32_t a3 = (x >> 6) & 3u;
        t[x] = static_cast<uint8_t>(((3u ^ a0) << 6) | ((3u ^ a1) << 4) | ((3u ^ a2) << 2) | (3u ^ a3));
    }
    return t;
}
} // namespace ref_detail

struct RefPanGraphCodec {
    static constexpr int K = 13;
    static constexpr uint32_t KMASK = (1u << (2 * K)) - 1;
    static constexpr uint32_t HBITS = 23;
    static constexpr uint32_t HMASK = (1u << HBITS) - 1;

    static inline constexpr auto BASE2_LUT = ref_detail::make_base2_lut();
    static inline constexpr auto FASTA2_LUT = ref_detail::make_fasta2_lut();
    static inline constexpr auto RC4_LUT = ref_detail::make_rc4_lut();

    static inline int base_to_2b(uint8_t c) {
        return static_cast<int>(BASE2_LUT[c]);
    }
    static inline int fasta_base_to_2b(char c) {
        return static_cast<int>(FASTA2_LUT[static_cast<uint8_t>(c)]);
    }
    static inline uint8_t b2c(int b) {
        static constexpr uint8_t T[4] = {'A', 'C', 'G', 'T'};
        return T[b & 3];
    }

    static std::string load_fasta_seq(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return {};
        std::streamsize fsz = f.tellg();
        if (fsz <= 0) return {};
        f.seekg(0, std::ios::beg);
        std::string raw(static_cast<size_t>(fsz), '\0');
        if (!f.read(&raw[0], fsz)) return {};
        std::string seq;
        seq.resize(static_cast<size_t>(fsz));
        const char* p = raw.data();
        const char* end = p + raw.size();
        char* dst = &seq[0];
        bool at_bol = true;
        while (p < end) {
            if (at_bol && *p == '>') {
                const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                if (!nl) break;
                p = nl + 1;
                continue;
            }
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
            const char* lend = nl ? nl : end;
            for (; p < lend; ++p) {
                char c = *p;
                int b = fasta_base_to_2b(c);
                if (__builtin_expect(b >= 0, 1)) *dst++ = static_cast<char>(b2c(b));
                else if (c == 'N' || c == 'n') *dst++ = 'A';
            }
            if (nl) p = nl + 1;
            at_bol = true;
        }
        seq.resize(static_cast<size_t>(dst - seq.data()));
        return seq;
    }

    static uint64_t hash_ref_string(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (char c : s) {
            h ^= static_cast<uint8_t>(c);
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Build deterministic compact variation graph from comma-separated FASTA paths
    static bool load_pangenome_paths(const std::string& comma_paths, std::string& graph_out, uint64_t& hash_out) {
        std::vector<std::string> paths;
        size_t start = 0;
        while (start < comma_paths.size()) {
            size_t comma = comma_paths.find(',', start);
            std::string p = (comma == std::string::npos) ? comma_paths.substr(start) : comma_paths.substr(start, comma - start);
            if (!p.empty()) paths.push_back(p);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (paths.empty()) return false;

        std::vector<std::string> strains;
        for (const auto& p : paths) {
            std::string s = load_fasta_seq(p);
            if (s.empty()) return false;
            strains.push_back(std::move(s));
        }

        if (strains.size() == 1) {
            graph_out = std::move(strains[0]);
            hash_out = hash_ref_string(graph_out);
            return true;
        }

        // Deduplicated variation-graph builder (extracts only novel 19-mer bubbles & islands + 40bp flanks)
        std::string graph = strains[0];
        std::unordered_map<uint64_t, uint8_t> seen;
        seen.reserve(std::min<size_t>(16000000, strains[0].size() * 2));
        const uint64_t M19 = (1ULL << 38) - 1;
        auto add_k19 = [&](const std::string& s) {
            uint64_t k = 0; int v = 0;
            for (char c : s) {
                int b = fasta_base_to_2b(c);
                if (b < 0) { v = 0; continue; }
                k = ((k << 2) | b) & M19;
                if (++v >= 19) {
                    uint64_t rk = 0, t = k;
                    for (int j = 0; j < 19; ++j) { rk = (rk << 2) | (3ULL ^ (t & 3ULL)); t >>= 2; }
                    seen[std::min(k, rk)] = 1;
                }
            }
        };
        add_k19(graph);

        for (size_t si = 1; si < strains.size(); ++si) {
            const std::string& s = strains[si];
            std::vector<uint8_t> novel(s.size(), 0);
            uint64_t k = 0; int v = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                int b = fasta_base_to_2b(s[i]);
                if (b < 0) { v = 0; continue; }
                k = ((k << 2) | b) & M19;
                if (++v >= 19) {
                    uint64_t rk = 0, t = k;
                    for (int j = 0; j < 19; ++j) { rk = (rk << 2) | (3ULL ^ (t & 3ULL)); t >>= 2; }
                    if (seen.find(std::min(k, rk)) == seen.end()) novel[i - 18] = 1;
                }
            }
            size_t i = 0;
            while (i < s.size()) {
                if (!novel[i]) { ++i; continue; }
                size_t st = (i > 40) ? (i - 40) : 0;
                size_t en = i + 19;
                while (en < s.size()) {
                    size_t nx = en;
                    while (nx < s.size() && nx < en + 60 && !novel[nx]) ++nx;
                    if (nx < s.size() && novel[nx]) en = nx + 19; else break;
                }
                en = std::min(s.size(), en + 40);
                std::string node = s.substr(st, en - st);
                graph.append(node);
                add_k19(node);
                i = en;
            }
        }
        graph_out = std::move(graph);
        hash_out = hash_ref_string(graph_out);
        return true;
    }

    // Immutable base reference index built ONCE lazily (thread-safe) and shared read-only across all blocks/threads!
    // Dual-regime architecture:
    //   - Genomes <= 64 MB: dense 13-mer inline-hit index (fastest + highest sensitivity for microbial/organelle refs)
    //   - Genomes >  64 MB: canonical (w=10, k=19) minimizer flat CSR index with 24-bit hash fingerprints
    //                       (fits GRCh38 3.1 GB human genome cleanly in ~5-6 GB RAM)
    // Both regimes support instant save/load via binary .hxi (HXI1) files.
    struct BaseRefIndex {
        static constexpr size_t MINIMIZER_THRESHOLD = 64ULL * 1024 * 1024;
        static constexpr int MK = 19;
        static constexpr int MW = 10;
        static constexpr uint64_t MKMASK = (1ULL << (2 * MK)) - 1ULL;
        static constexpr uint32_t MAX_MIN_BUCKET = 256u;
        static constexpr char HXI_MAGIC[4] = {'H', 'X', 'I', '1'};

        struct Node { uint32_t val; uint32_t next; };
        const std::string* bound_ref = nullptr;
        std::vector<uint8_t> seq;

        // Regime 0: Dense 13-mer inline-hit index (<= 64 MB)
        std::vector<uint32_t> head;
        std::vector<Node> nodes;

        // Regime 1: Canonical (w=10, k=19) minimizer CSR index (> 64 MB)
        bool is_minimizer = false;
        bool force_minimizer = false;
        bool prebuilt = false;
        uint8_t min_hbits = 22;
        uint32_t min_hmask = (1u << 22) - 1u;
        std::vector<uint32_t> min_offsets;
        std::vector<uint64_t> min_pos; // [63:40]=24-bit hash fp, [39:1]=ref_pos, [0]=is_rc

        mutable std::once_flag build_once;

        static inline uint32_t hash_k(uint32_t k) {
            uint64_t x = k;
            x ^= x >> 16; x *= 0x7feb352dULL;
            x ^= x >> 15; x *= 0x846ca68bULL;
            x ^= x >> 16;
            return static_cast<uint32_t>(x) & HMASK;
        }
        static inline uint32_t rc_k(uint32_t k) {
            return (static_cast<uint32_t>(RC4_LUT[k & 0xFFu]) << 18) |
                   (static_cast<uint32_t>(RC4_LUT[(k >> 8) & 0xFFu]) << 10) |
                   (static_cast<uint32_t>(RC4_LUT[(k >> 16) & 0xFFu]) << 2) |
                   (3u ^ ((k >> 24) & 3u));
        }
        static inline uint64_t hash_k19(uint64_t k) {
            uint64_t x = k;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            return x;
        }

        template <typename EmitFn>
        static void scan_minimizers_2b(const uint8_t* sq, size_t n, EmitFn&& emit) {
            if (n < static_cast<size_t>(MK)) return;
            struct WItem { uint64_t h; uint64_t pos; uint8_t rc; };
            WItem dq[16]; // power-of-2 ring buffer (MW=10 < 16)
            uint32_t dhead = 0, dtail = 0;
            uint64_t fk = 0, rk = 0;
            size_t valid = 0;
            uint64_t last_pos = UINT64_MAX;
            for (size_t i = 0; i < n; ++i) {
                uint64_t b = sq[i] & 3u;
                fk = ((fk << 2) | b) & MKMASK;
                rk = (rk >> 2) | ((b ^ 3ULL) << (2 * (MK - 1)));
                if (++valid >= static_cast<size_t>(MK)) {
                    uint64_t pos = static_cast<uint64_t>(i - (MK - 1));
                    bool is_rc = (rk < fk);
                    uint64_t h = hash_k19(is_rc ? rk : fk);
                    while (dtail != dhead && dq[(dtail - 1u) & 15u].h > h) --dtail;
                    dq[dtail & 15u] = {h, pos, static_cast<uint8_t>(is_rc ? 1u : 0u)};
                    ++dtail;
                    while (dtail != dhead && dq[dhead & 15u].pos + MW <= pos) ++dhead;
                    if (valid >= static_cast<size_t>(MK + MW - 1)) {
                        const WItem& best = dq[dhead & 15u];
                        if (best.pos != last_pos) {
                            last_pos = best.pos;
                            emit(best.h, best.pos, best.rc != 0);
                        }
                    }
                }
            }
            // Also emit last window minimizer if sequence shorter than MK+MW-1
            if (valid >= static_cast<size_t>(MK) && valid < static_cast<size_t>(MK + MW - 1) && dtail != dhead) {
                const WItem& best = dq[dhead & 15u];
                emit(best.h, best.pos, best.rc != 0);
            }
        }

        template <typename Fn>
        inline void for_each_min_hit(uint64_t h64, int max_hits, Fn&& fn) const {
            uint32_t h = static_cast<uint32_t>(h64) & min_hmask;
            uint64_t fp = h64 & 0xFFFFFF0000000000ULL;
            uint32_t lo = min_offsets[h];
            uint32_t hi = min_offsets[h + 1];
            const uint64_t* mp = min_pos.data();
            int chk = 0;
            for (uint32_t i = lo; i < hi && chk < max_hits; ++i) {
                uint64_t e = mp[i];
                if ((e & 0xFFFFFF0000000000ULL) == fp) {
                    uint64_t rpos = (e & 0x000000FFFFFFFFFFULL) >> 1;
                    bool r_rc = (e & 1ULL) != 0;
                    fn(rpos, r_rc);
                    ++chk;
                }
            }
        }

        void bind(const std::string& s) { bound_ref = &s; }

        void ensure_built() const {
            if (prebuilt || !bound_ref) return;
            std::call_once(build_once, [&]() {
                const_cast<BaseRefIndex*>(this)->build(*bound_ref);
            });
        }

        void build_minimizer_from_seq() {
            is_minimizer = true;
            head.clear(); head.shrink_to_fit();
            nodes.clear(); nodes.shrink_to_fit();

            // Select hash bits to keep average bucket occupancy small while bounding table RAM <= 64 MB
            if (seq.size() >= (1ULL << 30))      min_hbits = 24;
            else if (seq.size() >= (256ULL << 20)) min_hbits = 23;
            else if (seq.size() >= (64ULL << 20))  min_hbits = 22;
            else                                   min_hbits = 20;
            min_hmask = (1u << min_hbits) - 1u;

            const size_t nbuckets = size_t(1) << min_hbits;
            std::vector<uint32_t> counts(nbuckets, 0);
            scan_minimizers_2b(seq.data(), seq.size(), [&](uint64_t h64, uint64_t, bool) {
                uint32_t h = static_cast<uint32_t>(h64) & min_hmask;
                if (counts[h] < MAX_MIN_BUCKET) ++counts[h];
            });

            min_offsets.resize(nbuckets + 1);
            uint64_t total = 0;
            for (size_t i = 0; i < nbuckets; ++i) {
                min_offsets[i] = static_cast<uint32_t>(total);
                total += counts[i];
            }
            min_offsets[nbuckets] = static_cast<uint32_t>(total);
            min_pos.resize(static_cast<size_t>(total));

            // Pass 2: scatter into flat CSR array (zero temporary vector memory!)
            std::vector<uint32_t> cur(min_offsets.begin(), min_offsets.begin() + nbuckets);
            scan_minimizers_2b(seq.data(), seq.size(), [&](uint64_t h64, uint64_t pos, bool is_rc) {
                uint32_t h = static_cast<uint32_t>(h64) & min_hmask;
                uint32_t idx = cur[h];
                if (idx < min_offsets[h + 1]) {
                    uint64_t packed = (h64 & 0xFFFFFF0000000000ULL)
                                    | ((pos & 0x0000007FFFFFFFFFULL) << 1)
                                    | (is_rc ? 1ULL : 0ULL);
                    min_pos[idx] = packed;
                    cur[h] = idx + 1;
                }
            });
        }

        void build(const std::string& s) {
            seq.resize(s.size());
            const char* sp_in = s.data();
            uint8_t* sq_out = seq.data();
            for (size_t i = 0; i < s.size(); ++i) sq_out[i] = static_cast<uint8_t>(fasta_base_to_2b(sp_in[i]) & 3);

            if (force_minimizer || seq.size() > MINIMIZER_THRESHOLD) {
                build_minimizer_from_seq();
                prebuilt = true;
                return;
            }

            is_minimizer = false;
            min_offsets.clear(); min_pos.clear();
            head.assign(1u << HBITS, 0xFFFFFFFFu);
            nodes.clear();
            if (seq.size() < K) { prebuilt = true; return; }
            nodes.reserve(seq.size() / 2);

            uint32_t* hptr = head.data();
            auto insert_one = [&](uint32_t h, uint32_t packed) {
                uint32_t cur = hptr[h];
                if (__builtin_expect(cur == 0xFFFFFFFFu, 1)) {
                    if (__builtin_expect((packed & 0x80000000u) == 0, 1)) {
                        hptr[h] = packed;
                    } else {
                        uint32_t id = static_cast<uint32_t>(nodes.size());
                        nodes.push_back({packed, 0xFFFFFFFFu});
                        hptr[h] = 0x80000000u | id;
                    }
                } else if ((cur & 0x80000000u) == 0) {
                    uint32_t id0 = static_cast<uint32_t>(nodes.size());
                    nodes.push_back({cur, 0xFFFFFFFFu});
                    nodes.push_back({packed, id0});
                    hptr[h] = 0x80000000u | (id0 + 1u);
                } else {
                    uint32_t id = static_cast<uint32_t>(nodes.size());
                    nodes.push_back({packed, cur & 0x7FFFFFFFu});
                    hptr[h] = 0x80000000u | id;
                }
            };

            constexpr uint32_t PF = 32;
            constexpr uint32_t PFMASK = PF - 1;
            uint32_t ring_h[PF];
            uint32_t ring_v[PF];
            uint32_t rcount = 0;

            uint32_t kmer = 0; int valid = 0;
            const size_t n = seq.size();
            for (size_t i = 0; i < n; ++i) {
                kmer = ((kmer << 2) | sq_out[i]) & KMASK;
                if (++valid >= K) {
                    uint32_t sp = static_cast<uint32_t>(i - (K - 1));
                    uint32_t rk = rc_k(kmer);
                    bool is_rc = rk < kmer;
                    uint32_t h = hash_k(is_rc ? rk : kmer);
                    uint32_t packed = (sp << 1) | (is_rc ? 1u : 0u);
                    __builtin_prefetch(&hptr[h], 1, 0);
                    uint32_t slot = rcount & PFMASK;
                    if (__builtin_expect(rcount >= PF, 1)) {
                        insert_one(ring_h[slot], ring_v[slot]);
                    }
                    ring_h[slot] = h;
                    ring_v[slot] = packed;
                    ++rcount;
                }
            }
            uint32_t rem = (rcount < PF) ? rcount : PF;
            uint32_t start_idx = rcount - rem;
            for (uint32_t k = 0; k < rem; ++k) {
                uint32_t slot = (start_idx + k) & PFMASK;
                insert_one(ring_h[slot], ring_v[slot]);
            }
            prebuilt = true;
        }

        static bool is_hxi_file(const std::string& path) {
            std::FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) return false;
            char m[4] = {};
            bool ok = (std::fread(m, 1, 4, fp) == 4 && std::memcmp(m, HXI_MAGIC, 4) == 0);
            std::fclose(fp);
            return ok;
        }

        bool save_hxi(const std::string& path, uint64_t ref_hash) const {
            std::FILE* fp = std::fopen(path.c_str(), "wb");
            if (!fp) return false;
            std::setvbuf(fp, nullptr, _IOFBF, 1 << 20);
            auto wr = [&](const void* p, size_t n) -> bool {
                return n == 0 || std::fwrite(p, 1, n, fp) == n;
            };

            uint32_t ver = 1;
            uint64_t slen = seq.size();
            uint8_t idx_type = is_minimizer ? 1u : 0u;
            uint8_t mh = is_minimizer ? min_hbits : 0u;
            uint16_t resv = 0;

            bool ok = wr(HXI_MAGIC, 4) && wr(&ver, 4) && wr(&ref_hash, 8) && wr(&slen, 8)
                   && wr(&idx_type, 1) && wr(&mh, 1) && wr(&resv, 2);

            // Write 2-bit packed reference sequence (4x smaller on disk!)
            if (ok && slen > 0) {
                size_t psz = static_cast<size_t>((slen + 3) >> 2);
                std::vector<uint8_t> packed(psz, 0);
                uint8_t* pd = packed.data();
                const uint8_t* sq = seq.data();
                size_t i = 0;
                for (; i + 4 <= slen; i += 4) {
                    pd[i >> 2] = static_cast<uint8_t>(sq[i] | (sq[i + 1] << 2) | (sq[i + 2] << 4) | (sq[i + 3] << 6));
                }
                for (; i < slen; ++i) {
                    pd[i >> 2] |= static_cast<uint8_t>(sq[i] << ((i & 3u) * 2));
                }
                ok = wr(packed.data(), packed.size());
            }

            if (ok) {
                if (!is_minimizer) {
                    uint32_t hsz = static_cast<uint32_t>(head.size());
                    uint32_t nsz = static_cast<uint32_t>(nodes.size());
                    ok = wr(&hsz, 4) && wr(&nsz, 4)
                      && wr(head.data(), static_cast<size_t>(hsz) * sizeof(uint32_t))
                      && wr(nodes.data(), static_cast<size_t>(nsz) * sizeof(Node));
                } else {
                    uint64_t osz = min_offsets.size();
                    uint64_t psz = min_pos.size();
                    ok = wr(&osz, 8) && wr(&psz, 8)
                      && wr(min_offsets.data(), static_cast<size_t>(osz) * sizeof(uint32_t))
                      && wr(min_pos.data(), static_cast<size_t>(psz) * sizeof(uint64_t));
                }
            }
            if (std::fclose(fp) != 0) ok = false;
            return ok;
        }

        bool load_hxi(const std::string& path, std::string& ref_graph_out, uint64_t& ref_hash_out, bool load_index) {
            std::FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) return false;
            std::setvbuf(fp, nullptr, _IOFBF, 1 << 20);
            auto rd = [&](void* p, size_t n) -> bool {
                return n == 0 || std::fread(p, 1, n, fp) == n;
            };

            char magic[4] = {};
            uint32_t ver = 0;
            uint64_t slen = 0;
            uint8_t idx_type = 0, mh = 0;
            uint16_t resv = 0;
            if (!rd(magic, 4) || std::memcmp(magic, HXI_MAGIC, 4) != 0 ||
                !rd(&ver, 4) || ver != 1 ||
                !rd(&ref_hash_out, 8) || !rd(&slen, 8) ||
                !rd(&idx_type, 1) || !rd(&mh, 1) || !rd(&resv, 2)) {
                std::fclose(fp);
                return false;
            }

            size_t psz = static_cast<size_t>((slen + 3) >> 2);
            std::vector<uint8_t> packed(psz);
            if (!rd(packed.data(), psz)) {
                std::fclose(fp);
                return false;
            }

            // Unpack 2-bit packed sequence into ref_graph_out (and seq if load_index)
            ref_graph_out.resize(static_cast<size_t>(slen));
            if (load_index) seq.resize(static_cast<size_t>(slen));
            static constexpr uint8_t C4[4] = {'A', 'C', 'G', 'T'};
            char* gdst = ref_graph_out.data();
            uint8_t* sdst = load_index ? seq.data() : nullptr;
            size_t full = static_cast<size_t>(slen >> 2);
            for (size_t i = 0; i < full; ++i) {
                uint8_t b = packed[i];
                uint8_t b0 = b & 3u, b1 = (b >> 2) & 3u, b2 = (b >> 4) & 3u, b3 = (b >> 6) & 3u;
                size_t o = i * 4;
                gdst[o + 0] = static_cast<char>(C4[b0]);
                gdst[o + 1] = static_cast<char>(C4[b1]);
                gdst[o + 2] = static_cast<char>(C4[b2]);
                gdst[o + 3] = static_cast<char>(C4[b3]);
                if (sdst) {
                    sdst[o + 0] = b0; sdst[o + 1] = b1; sdst[o + 2] = b2; sdst[o + 3] = b3;
                }
            }
            for (size_t i = full * 4; i < static_cast<size_t>(slen); ++i) {
                uint8_t bi = (packed[i >> 2] >> ((i & 3u) * 2)) & 3u;
                gdst[i] = static_cast<char>(C4[bi]);
                if (sdst) sdst[i] = bi;
            }

            if (!load_index) {
                std::fclose(fp);
                return true;
            }

            bool ok = true;
            if (idx_type == 0) {
                is_minimizer = false;
                uint32_t hsz = 0, nsz = 0;
                ok = rd(&hsz, 4) && rd(&nsz, 4);
                if (ok) {
                    head.resize(hsz);
                    nodes.resize(nsz);
                    ok = rd(head.data(), static_cast<size_t>(hsz) * sizeof(uint32_t))
                      && rd(nodes.data(), static_cast<size_t>(nsz) * sizeof(Node));
                }
            } else if (idx_type == 1) {
                is_minimizer = true;
                min_hbits = mh;
                min_hmask = (1u << min_hbits) - 1u;
                uint64_t osz = 0, mpsz = 0;
                ok = rd(&osz, 8) && rd(&mpsz, 8);
                if (ok) {
                    min_offsets.resize(static_cast<size_t>(osz));
                    min_pos.resize(static_cast<size_t>(mpsz));
                    ok = rd(min_offsets.data(), static_cast<size_t>(osz) * sizeof(uint32_t))
                      && rd(min_pos.data(), static_cast<size_t>(mpsz) * sizeof(uint64_t));
                }
            } else {
                ok = false;
            }
            std::fclose(fp);
            if (ok) prebuilt = true;
            return ok;
        }
    };

    struct LiveGraph {
        static constexpr uint32_t EBITS = 20; // 1M buckets = 4 MB block-local novel-read index
        static constexpr uint32_t EMASK = (1u << EBITS) - 1;

        std::vector<uint8_t> seq;
        std::vector<uint8_t> alt_vote;
        const BaseRefIndex* base_idx = nullptr;
        // Fallback owned index (if init(s, true) called without BaseRefIndex) OR block-local novel index!
        std::vector<uint32_t> head, pos, next;

        static inline uint32_t hash_k(uint32_t k) { return BaseRefIndex::hash_k(k); }
        static inline uint32_t rc_k(uint32_t k) { return BaseRefIndex::rc_k(k); }

        void init_from_base(const BaseRefIndex* base) {
            base->ensure_built();
            base_idx = base;
            seq = base->seq;
            alt_vote.assign(seq.size(), 0);
            head.clear(); pos.clear(); next.clear();
        }

        void init(const std::string& s, bool build_idx) {
            base_idx = nullptr;
            seq.resize(s.size());
            for (size_t i = 0; i < s.size(); ++i) seq[i] = static_cast<uint8_t>(fasta_base_to_2b(s[i]) & 3);
            alt_vote.assign(s.size(), 0);
            if (build_idx) {
                head.assign(1u << HBITS, 0xFFFFFFFFu);
                pos.clear(); next.clear();
                pos.reserve(s.size() + 1000000);
                next.reserve(s.size() + 1000000);
                index_range(0, seq.size(), 1);
            }
        }

        void index_range(size_t start, size_t end, int stride) {
            if (end < start + K) return;
            // Avoid 32-bit position truncation if graph ever exceeds 2 GB
            if (end >= (1ULL << 31)) return;
            uint32_t mask = base_idx ? EMASK : HMASK;
            if (base_idx && head.empty()) {
                head.assign(1u << EBITS, 0xFFFFFFFFu);
            }
            uint32_t kmer = 0; int valid = 0;
            for (size_t i = start; i < end; ++i) {
                kmer = ((kmer << 2) | seq[i]) & KMASK;
                if (++valid >= K && ((i - (K - 1) - start) % stride == 0)) {
                    uint32_t sp = static_cast<uint32_t>(i - (K - 1));
                    uint32_t rk = rc_k(kmer);
                    bool is_rc = rk < kmer;
                    uint32_t h = hash_k(is_rc ? rk : kmer) & mask;
                    uint32_t id = static_cast<uint32_t>(pos.size());
                    pos.push_back((sp << 1) | (is_rc ? 1u : 0u));
                    next.push_back(head[h]);
                    head[h] = id;
                }
            }
        }

        void append_novel(const uint8_t* b2, uint32_t len, bool build_idx) {
            size_t old_sz = seq.size();
            seq.insert(seq.end(), b2, b2 + len);
            alt_vote.insert(alt_vote.end(), len, 0);
            if (build_idx) index_range(old_sz, seq.size(), 2);
        }

        void vote(int64_t rpos, uint8_t fwd_qb) {
            if (rpos < 0 || rpos >= static_cast<int64_t>(seq.size())) return;
            uint8_t v = alt_vote[rpos];
            uint8_t vb = v >> 6, vc = v & 63;
            if (vc == 0) alt_vote[rpos] = static_cast<uint8_t>((fwd_qb << 6) | 1);
            else if (vb == fwd_qb) {
                if (vc + 1 >= 2) { seq[rpos] = fwd_qb; alt_vote[rpos] = 0; }
                else alt_vote[rpos] = static_cast<uint8_t>((fwd_qb << 6) | (vc + 1));
            } else alt_vote[rpos] = static_cast<uint8_t>((fwd_qb << 6) | 1);
        }

        struct Anchor { bool found = false; int64_t ref_pos = 0; bool rc = false; };

        template <typename Fn>
        inline void for_each_hit(uint32_t canon, int max_hits, Fn&& fn) const {
            uint32_t h = hash_k(canon);
            int chk = 0;
            if (base_idx) {
                if (!base_idx->is_minimizer) {
                    uint32_t v = base_idx->head[h];
                    if (v != 0xFFFFFFFFu) {
                        if (__builtin_expect((v & 0x80000000u) == 0, 1)) {
                            fn(v);
                            ++chk;
                        } else {
                            uint32_t cur = v & 0x7FFFFFFFu;
                            const auto* nd = base_idx->nodes.data();
                            while (cur != 0xFFFFFFFFu && chk < max_hits) {
                                fn(nd[cur].val);
                                cur = nd[cur].next;
                                ++chk;
                            }
                        }
                    }
                }
                if (!head.empty() && chk < max_hits) {
                    uint32_t cur2 = head[h & EMASK];
                    while (cur2 != 0xFFFFFFFFu && chk < max_hits) {
                        fn(pos[cur2]);
                        cur2 = next[cur2];
                        ++chk;
                    }
                }
            } else {
                uint32_t cur = head[h];
                while (cur != 0xFFFFFFFFu && chk < max_hits) {
                    fn(pos[cur]);
                    cur = next[cur];
                    ++chk;
                }
            }
        }

        // Fast candidate diagonal verification using 4-point pre-filter + SSSE3 16-byte compare
        inline void verify_candidate_short(
            const uint8_t* s, uint32_t L, int64_t diag, bool st_rc,
            int& best_mm, int& best_tested, int64_t& best_diag, bool& best_rc) const
        {
            const uint8_t* gseq = seq.data();
            const int64_t gsz = static_cast<int64_t>(seq.size());
            int qm = 0;
            const uint32_t pts[4] = {0u, L / 3, (2 * L) / 3, L - 1};
            const uint8_t rx = st_rc ? 3u : 0u;
            for (int t = 0; t < 4; ++t) {
                uint32_t jj = pts[t];
                int64_t rp = st_rc ? (diag - jj) : (diag + jj);
                if (rp >= 0 && rp < gsz) {
                    int qb = base_to_2b(s[jj]);
                    if (qb >= 0 && qb == (gseq[rp] ^ rx)) ++qm;
                }
            }
            if (qm < 2) return;
            int mm = 0, tested = 0;
            if (!st_rc && diag >= 0 && diag + static_cast<int64_t>(L) <= gsz) {
                const uint8_t* gp = gseq + diag;
                uint32_t j = 0;
#ifdef __SSSE3__
                const __m128i lut_f = _mm_setr_epi8('A','C','G','T', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                for (; j + 16 <= L; j += 16) {
                    __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + j));
                    __m128i sv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + j));
                    uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_shuffle_epi8(lut_f, hv), sv)));
                    if (__builtin_expect(eq == 0xFFFFu, 1)) {
                        mm += 16; tested += 16;
                    } else {
                        for (uint32_t k = 0; k < 16; ++k) {
                            int qb = base_to_2b(s[j + k]);
                            if (qb >= 0) { ++tested; if (qb == gp[j + k]) ++mm; }
                        }
                    }
                }
#endif
                for (; j < L; ++j) {
                    int qb = base_to_2b(s[j]);
                    if (qb >= 0) { ++tested; if (qb == gp[j]) ++mm; }
                }
            } else if (st_rc && diag < gsz && diag + 1 >= static_cast<int64_t>(L)) {
                const uint8_t* gp = gseq + diag;
                uint32_t j = 0;
#ifdef __SSSE3__
                const __m128i lut_r = _mm_setr_epi8('T','G','C','A', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                const __m128i rev_s = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
                for (; j + 16 <= L; j += 16) {
                    __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp - static_cast<int64_t>(j) - 15));
                    __m128i sv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + j));
                    uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_shuffle_epi8(lut_r, _mm_shuffle_epi8(hv, rev_s)), sv)));
                    if (__builtin_expect(eq == 0xFFFFu, 1)) {
                        mm += 16; tested += 16;
                    } else {
                        for (uint32_t k = 0; k < 16; ++k) {
                            int qb = base_to_2b(s[j + k]);
                            if (qb >= 0) { ++tested; if (qb == (gp[-static_cast<int64_t>(j + k)] ^ 3)) ++mm; }
                        }
                    }
                }
#endif
                for (; j < L; ++j) {
                    int qb = base_to_2b(s[j]);
                    if (qb >= 0) { ++tested; if (qb == (gp[-static_cast<int64_t>(j)] ^ 3)) ++mm; }
                }
            } else {
                for (uint32_t j = 0; j < L; ++j) {
                    int64_t rp = st_rc ? (diag - j) : (diag + j);
                    if (rp < 0 || rp >= gsz) continue;
                    int qb = base_to_2b(s[j]);
                    if (qb >= 0) { ++tested; if (qb == (gseq[rp] ^ rx)) ++mm; }
                }
            }
            if (tested >= 20 && mm > best_mm) {
                best_mm = mm; best_tested = tested; best_diag = diag; best_rc = st_rc;
            }
        }

        Anchor find_local(const uint8_t* s, uint32_t L, uint32_t q_off, int64_t exp_rp, bool st_rc) const {
            Anchor res;
            if (base_idx && base_idx->is_minimizer) {
                constexpr int MK = BaseRefIndex::MK;
                constexpr uint64_t MKMASK = BaseRefIndex::MKMASK;
                if (q_off + MK > L) return res;
                uint64_t fk = 0, rk = 0;
                int vk = 0;
                uint32_t lim = std::min<uint32_t>(L, q_off + 64 + MK);
                int64_t best_d = INT64_MAX, best_rp = 0;
                for (uint32_t j = q_off; j < lim; ++j) {
                    int b = base_to_2b(s[j]);
                    if (b < 0) { vk = 0; continue; }
                    fk = ((fk << 2) | static_cast<uint64_t>(b)) & MKMASK;
                    rk = (rk >> 2) | (static_cast<uint64_t>(b ^ 3) << (2 * (MK - 1)));
                    if (++vk >= MK) {
                        uint32_t dq = (j - (MK - 1)) - q_off;
                        bool q_rc = (rk < fk);
                        uint64_t h64 = BaseRefIndex::hash_k19(q_rc ? rk : fk);
                        base_idx->for_each_min_hit(h64, 24, [&](uint64_t rpos, bool r_rc) {
                            if ((q_rc != r_rc) == st_rc) {
                                int64_t rp0 = st_rc ? (static_cast<int64_t>(rpos) + (MK - 1) + dq)
                                                    : (static_cast<int64_t>(rpos) - static_cast<int64_t>(dq));
                                int64_t d = std::abs(rp0 - exp_rp);
                                if (d <= 4096 && d < best_d) { best_d = d; best_rp = rp0; }
                            }
                        });
                    }
                }
                if (best_d <= 4096) { res.found = true; res.ref_pos = best_rp; res.rc = st_rc; }
                return res;
            }
            if (q_off + K > L) return res;
            for (uint32_t dq = 0; dq <= 24 && q_off + dq + K <= L; dq += 2) {
                uint32_t kmer = 0; bool ok = true;
                for (int j = 0; j < K; ++j) {
                    int b = base_to_2b(s[q_off + dq + j]);
                    if (b < 0) { ok = false; break; }
                    kmer = (kmer << 2) | b;
                }
                if (!ok) continue;
                uint32_t rk = rc_k(kmer);
                bool q_rc = rk < kmer;
                int64_t best_d = INT64_MAX, best_rp = 0;
                for_each_hit(q_rc ? rk : kmer, 24, [&](uint32_t entry) {
                    uint32_t rpos = entry >> 1;
                    bool r_rc = (entry & 1u) != 0;
                    if ((q_rc != r_rc) == st_rc) {
                        int64_t rp0 = st_rc ? (static_cast<int64_t>(rpos) + (K - 1) + dq)
                                            : (static_cast<int64_t>(rpos) - static_cast<int64_t>(dq));
                        int64_t d = std::abs(rp0 - exp_rp);
                        if (d <= 4096 && d < best_d) { best_d = d; best_rp = rp0; }
                    }
                });
                if (best_d <= 4096) { res.found = true; res.ref_pos = best_rp; res.rc = st_rc; return res; }
            }
            return res;
        }

        Anchor map_initial_minimizer(const uint8_t* s, uint32_t L) const {
            Anchor best;
            constexpr int MK = BaseRefIndex::MK;
            constexpr int MW = BaseRefIndex::MW;
            constexpr uint64_t MKMASK = BaseRefIndex::MKMASK;
            if (L < static_cast<uint32_t>(MK) || seq.empty()) return best;

            const int64_t gsz = static_cast<int64_t>(seq.size());
            uint32_t scan_L = (L <= 400) ? L : std::min<uint32_t>(L, 4096u);

            // Extract read minimizers (exact same (w=10, k=19) scheme as BaseRefIndex!)
            struct QMin { uint64_t h; uint32_t pos; uint8_t rc; };
            QMin qmins[512];
            int nq = 0;
            {
                struct WItem { uint64_t h; uint32_t pos; uint8_t rc; };
                WItem dq[16];
                uint32_t dhead = 0, dtail = 0;
                uint64_t fk = 0, rk = 0;
                int vk = 0;
                uint32_t last_pos = UINT32_MAX;
                for (uint32_t j = 0; j < scan_L; ++j) {
                    int b = base_to_2b(s[j]);
                    if (b < 0) { vk = 0; dhead = dtail = 0; continue; }
                    fk = ((fk << 2) | static_cast<uint64_t>(b)) & MKMASK;
                    rk = (rk >> 2) | (static_cast<uint64_t>(b ^ 3) << (2 * (MK - 1)));
                    if (++vk >= MK) {
                        uint32_t pos = j - (MK - 1);
                        bool is_rc = (rk < fk);
                        uint64_t h = BaseRefIndex::hash_k19(is_rc ? rk : fk);
                        while (dtail != dhead && dq[(dtail - 1u) & 15u].h > h) --dtail;
                        dq[dtail & 15u] = {h, pos, static_cast<uint8_t>(is_rc ? 1u : 0u)};
                        ++dtail;
                        while (dtail != dhead && dq[dhead & 15u].pos + MW <= pos) ++dhead;
                        if (vk >= MK + MW - 1) {
                            const WItem& cur = dq[dhead & 15u];
                            if (cur.pos != last_pos && nq < 512) {
                                last_pos = cur.pos;
                                qmins[nq++] = {cur.h, cur.pos, cur.rc};
                            }
                        }
                    }
                }
                if (nq == 0 && dtail != dhead) {
                    const WItem& cur = dq[dhead & 15u];
                    qmins[nq++] = {cur.h, cur.pos, cur.rc};
                }
            }

            if (L <= 400) {
                int best_mm = 0, best_tested = 0;
                int64_t best_diag = 0;
                bool best_rc = false;
                for (int qi = 0; qi < nq; ++qi) {
                    uint32_t p = qmins[qi].pos;
                    bool q_rc = qmins[qi].rc != 0;
                    base_idx->for_each_min_hit(qmins[qi].h, 16, [&](uint64_t rpos, bool r_rc) {
                        bool st_rc = (q_rc != r_rc);
                        int64_t diag = st_rc ? (static_cast<int64_t>(rpos) + (MK - 1) + p)
                                             : (static_cast<int64_t>(rpos) - static_cast<int64_t>(p));
                        verify_candidate_short(s, L, diag, st_rc, best_mm, best_tested, best_diag, best_rc);
                    });
                    if (best_tested >= 20 && best_mm * 100 >= best_tested * 90) {
                        best.found = true;
                        best.ref_pos = std::clamp<int64_t>(best_diag, 0, gsz - 1);
                        best.rc = best_rc;
                        return best;
                    }
                }
                if (best_tested >= 20 && best_mm * 100 >= best_tested * 68) {
                    best.found = true;
                    best.ref_pos = std::clamp<int64_t>(best_diag, 0, gsz - 1);
                    best.rc = best_rc;
                    return best;
                }
                return best;
            }

            // Long read diagonal voting via minimizers
            struct Vote { int64_t key; int cnt; };
            Vote vtab[512];
            for (int i = 0; i < 512; ++i) vtab[i] = {INT64_MIN, 0};
            int best_v = 0; int64_t best_k = 0;
            for (int qi = 0; qi < nq; ++qi) {
                uint32_t p = qmins[qi].pos;
                bool q_rc = qmins[qi].rc != 0;
                base_idx->for_each_min_hit(qmins[qi].h, 16, [&](uint64_t rpos, bool r_rc) {
                    bool st_rc = (q_rc != r_rc);
                    int64_t diag = st_rc ? (static_cast<int64_t>(rpos) + (MK - 1) + p)
                                         : (static_cast<int64_t>(rpos) - static_cast<int64_t>(p));
                    int64_t qdiag = diag >> 6;
                    int64_t key = (qdiag << 1) | (st_rc ? 1 : 0);
                    uint32_t slot = static_cast<uint32_t>((key * 0x9e3779b97f4a7c15ULL) >> 55);
                    for (int pr = 0; pr < 8; ++pr) {
                        uint32_t idx = (slot + pr) & 511;
                        if (vtab[idx].key == INT64_MIN) {
                            vtab[idx] = {key, 1};
                            if (1 > best_v) { best_v = 1; best_k = key; }
                            break;
                        } else if (vtab[idx].key == key) {
                            if (++vtab[idx].cnt > best_v) { best_v = vtab[idx].cnt; best_k = key; }
                            break;
                        }
                    }
                });
            }
            if (best_v < 2) return best;
            bool st_rc = (best_k & 1) != 0;
            int64_t diag = (best_k >> 1) << 6;
            auto loc = find_local(s, L, 0, diag, st_rc);
            if (loc.found) diag = loc.ref_pos;
            best.found = true;
            best.ref_pos = std::clamp<int64_t>(diag, 0, gsz - 1);
            best.rc = st_rc;
            return best;
        }

        Anchor map_initial(const uint8_t* s, uint32_t L) const {
            if (base_idx && base_idx->is_minimizer) {
                return map_initial_minimizer(s, L);
            }
            Anchor best;
            if (L < K || seq.empty()) return best;

            // Fast 3-seed early-exit path for short reads: avoids 22 DRAM misses + 8KB stack init on 95%+ of reads!
            if (L <= 400) {
                const int64_t gsz = static_cast<int64_t>(seq.size());
                uint32_t seeds[3];
                int nseeds = 0;
                uint32_t p0 = (L > K + 16) ? 8u : 0u;
                seeds[nseeds++] = p0;
                if (L >= 2 * K + 16) seeds[nseeds++] = (L - K) / 2;
                if (L >= 3 * K + 16) seeds[nseeds++] = L - K - 8;

                int best_mm = 0, best_tested = 0;
                int64_t best_diag = 0;
                bool best_rc = false;

                for (int si = 0; si < nseeds; ++si) {
                    uint32_t p = seeds[si];
                    uint32_t kmer = 0; bool ok = true;
                    for (int j = 0; j < K; ++j) {
                        int b = base_to_2b(s[p + j]);
                        if (b < 0) { ok = false; break; }
                        kmer = (kmer << 2) | b;
                    }
                    if (!ok) continue;
                    uint32_t rk = rc_k(kmer);
                    bool q_rc = rk < kmer;
                    for_each_hit(q_rc ? rk : kmer, 8, [&](uint32_t entry) {
                        uint32_t rpos = entry >> 1;
                        bool r_rc = (entry & 1u) != 0;
                        bool st_rc = (q_rc != r_rc);
                        int64_t diag = st_rc ? (static_cast<int64_t>(rpos) + (K - 1) + p)
                                             : (static_cast<int64_t>(rpos) - static_cast<int64_t>(p));
                        verify_candidate_short(s, L, diag, st_rc, best_mm, best_tested, best_diag, best_rc);
                    });
                    if (best_tested >= 20 && best_mm * 100 >= best_tested * 90) {
                        best.found = true;
                        best.ref_pos = std::clamp<int64_t>(best_diag, 0, gsz - 1);
                        best.rc = best_rc;
                        return best;
                    }
                }
            }

            uint32_t scan_L = (L <= 400) ? L : std::min<uint32_t>(L, 2400);
            int step = (L <= 160) ? 4 : 12;

            struct Vote { int64_t key; int cnt; };
            Vote vtab[512];
            for (int i = 0; i < 512; ++i) vtab[i] = {INT64_MIN, 0};
            int best_v = 0; int64_t best_k = 0;

            for (uint32_t p = 0; p + K <= scan_L; p += step) {
                uint32_t kmer = 0; bool ok = true;
                for (int j = 0; j < K; ++j) {
                    int b = base_to_2b(s[p + j]);
                    if (b < 0) { ok = false; break; }
                    kmer = (kmer << 2) | b;
                }
                if (!ok) continue;
                uint32_t rk = rc_k(kmer);
                bool q_rc = rk < kmer;
                for_each_hit(q_rc ? rk : kmer, 16, [&](uint32_t entry) {
                    uint32_t rpos = entry >> 1;
                    bool r_rc = (entry & 1u) != 0;
                    bool st_rc = (q_rc != r_rc);
                    int64_t diag = st_rc ? (static_cast<int64_t>(rpos) + (K - 1) + p)
                                         : (static_cast<int64_t>(rpos) - static_cast<int64_t>(p));
                    int64_t qdiag = (L > 400) ? (diag >> 6) : diag;
                    int64_t key = (qdiag << 1) | (st_rc ? 1 : 0);
                    uint32_t slot = static_cast<uint32_t>((key * 0x9e3779b97f4a7c15ULL) >> 55);
                    for (int pr = 0; pr < 8; ++pr) {
                        uint32_t idx = (slot + pr) & 511;
                        if (vtab[idx].key == INT64_MIN) {
                            vtab[idx] = {key, 1};
                            if (1 > best_v) { best_v = 1; best_k = key; }
                            break;
                        } else if (vtab[idx].key == key) {
                            if (++vtab[idx].cnt > best_v) { best_v = vtab[idx].cnt; best_k = key; }
                            break;
                        }
                    }
                });
            }
            if (best_v == 0) return best;
            bool st_rc = (best_k & 1) != 0;
            int64_t diag = (L > 400) ? ((best_k >> 1) << 6) : (best_k >> 1);
            if (L > 400) {
                if (best_v < 3) return best;
                auto loc = find_local(s, L, 0, diag, st_rc);
                if (loc.found) diag = loc.ref_pos;
            } else {
                int mm = 0, tested = 0;
                for (uint32_t j = 0; j < L; ++j) {
                    int64_t rp = st_rc ? (diag - j) : (diag + j);
                    if (rp < 0 || rp >= static_cast<int64_t>(seq.size())) continue;
                    int rb = seq[rp] ^ (st_rc ? 3 : 0);
                    int qb = base_to_2b(s[j]);
                    if (qb >= 0) { tested++; if (qb == rb) mm++; }
                }
                if (tested < 20 || mm * 100 < tested * 68) return best;
            }
            best.found = true;
            best.ref_pos = std::clamp<int64_t>(diag, 0, static_cast<int64_t>(seq.size()) - 1);
            best.rc = st_rc;
            return best;
        }
    };

    static inline int qual_bin4(uint8_t qch) {
        int qp = static_cast<int>(qch) - 33;
        if (qp <= 5) return 0;
        if (qp <= 15) return 1;
        if (qp <= 27) return 2;
        return 3;
    }

    static inline void scan_qual_summary_simd(const uint8_t* q, uint32_t L, int& out_min_qb, int& out_last_lowq) {
        if (!q) { out_min_qb = 3; out_last_lowq = -1; return; }
        uint8_t min_ch = 255;
        int last_lq = -1;
        uint32_t j = 0;
#ifdef __SSE2__
        __m128i vmin = _mm_set1_epi8(static_cast<char>(255));
        const __m128i v48 = _mm_set1_epi8(48);
        for (; j + 16 <= L; j += 16) {
            __m128i vq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j));
            vmin = _mm_min_epu8(vmin, vq);
            uint32_t m = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(vq, v48), vq)));
            if (__builtin_expect(m != 0, 0)) {
                last_lq = static_cast<int>(j) + (31 - __builtin_clz(m));
            }
        }
        // Horizontal unsigned byte minimum across 16 lanes
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 8));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 4));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 2));
        vmin = _mm_min_epu8(vmin, _mm_srli_si128(vmin, 1));
        min_ch = static_cast<uint8_t>(_mm_cvtsi128_si32(vmin) & 0xFF);
#elif defined(__aarch64__)
        uint8x16_t vmin = vdupq_n_u8(255);
        const uint8x16_t v48 = vdupq_n_u8(48);
        for (; j + 16 <= L; j += 16) {
            uint8x16_t vq = vld1q_u8(q + j);
            vmin = vminq_u8(vmin, vq);
            uint8x16_t le = vcleq_u8(vq, v48);
            if (__builtin_expect(vmaxvq_u8(le) != 0, 0)) {
                uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(le), 4)), 0);
                last_lq = static_cast<int>(j) + ((63 - __builtin_clzll(m)) >> 2);
            }
        }
        min_ch = vminvq_u8(vmin);
#endif
        for (; j < L; ++j) {
            uint8_t c = q[j];
            if (c < min_ch) min_ch = c;
            if (c <= 48) last_lq = static_cast<int>(j);
        }
        out_min_qb = qual_bin4(min_ch);
        out_last_lowq = last_lq;
    }

    static inline void wait_qual_read(const std::atomic<uint32_t>* ready_ptr, uint32_t ri) {
        if (!ready_ptr) return;
        if (__builtin_expect(ready_ptr->load(std::memory_order_acquire) > ri, 1)) return;
        for (int spins = 0; spins < 256; ++spins) {
            if (ready_ptr->load(std::memory_order_acquire) > ri) return;
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        while (ready_ptr->load(std::memory_order_acquire) <= ri) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }

    static void encode_block(
        RangeEncoder& rc,
        const uint8_t* raw_buf,
        const FastqBlock& blk,
        const std::string& ref_graph,
        const BaseRefIndex* base_idx = nullptr,
        bool use_qual_ctx = false,
        const uint8_t* is_mate_r2 = nullptr)
    {
        LiveGraph g;
        if (base_idx) g.init_from_base(base_idx);
        else          g.init(ref_graph, true);

        BitModel bm_mapped, bm_strand, bm_near_pos;
        BitModel bm_pe_opp_strand, bm_pe_near_pos;
        BitModel bm_non_acgt[4];
        BitModel bm_sage_fast[4], bm_sage_exact[4], bm_sage_more[4][2];
        BitModel bm_match[4][8][4];
        BitModel bm_indel_try, bm_indel_dir, bm_indel_del_m;
        BitModel bm_reanchor;
        Model3 m_sub[4][4];
        std::vector<Model4> m_unmapped(65536);
        BitTreeModel<8> bt_raw;
        CleanIntCoder delta_coder, pos_delta_coder, pe_ins_coder, mm_gap_coder;

        int64_t prev_mapped_pos = 0;
        bool prev_was_mapped = false;
        bool prev_rc = false;
        int64_t ema_ins = 300;
        bool has_ins = false;
        std::vector<uint8_t> nov;

        for (size_t ri = 0; ri < blk.records.size(); ++ri) {
            const auto& rec = blk.records[ri];
            const uint8_t* s = raw_buf + rec.seq.off;
            const uint8_t* q = use_qual_ctx ? (raw_buf + rec.qual.off) : nullptr;
            uint32_t L = rec.seq.len;

            auto anc = g.map_initial(s, L);
            bm_mapped.encode(rc, anc.found ? 1 : 0, 5);
            if (!anc.found) {
                uint32_t ctx = 0;
                nov.assign(L, 0);
                for (uint32_t j = 0; j < L; ++j) {
                    int qb4 = q ? qual_bin4(q[j]) : 3;
                    int b = base_to_2b(s[j]);
                    if (b < 0) {
                        bm_non_acgt[qb4].encode(rc, 1, 5);
                        bt_raw.encode(rc, s[j], 5);
                    } else {
                        bm_non_acgt[qb4].encode(rc, 0, 5);
                        m_unmapped[ctx & 65535].encode(rc, b);
                        ctx = (ctx << 2) | b;
                        nov[j] = static_cast<uint8_t>(b);
                    }
                }
                g.append_novel(nov.data(), L, true);
                prev_was_mapped = false;
                continue;
            }

            bool is_pe = (is_mate_r2 != nullptr && is_mate_r2[ri] != 0 && prev_was_mapped);
            if (is_pe) {
                bool opp = (anc.rc != prev_rc);
                bm_pe_opp_strand.encode(rc, opp ? 1 : 0, 5);
                int64_t ins = prev_rc ? (prev_mapped_pos - anc.ref_pos) : (anc.ref_pos - prev_mapped_pos);
                int64_t d_ins = ins - ema_ins;
                bool is_pe_near = (std::abs(d_ins) < 8192);
                bm_pe_near_pos.encode(rc, is_pe_near ? 1 : 0, 5);
                if (is_pe_near) {
                    uint64_t zz = (d_ins >= 0) ? (static_cast<uint64_t>(d_ins) << 1) : ((static_cast<uint64_t>(-d_ins) << 1) - 1);
                    pe_ins_coder.encode_int(rc, zz);
                    ema_ins = has_ins ? (ema_ins + ((ins - ema_ins) >> 4)) : ins;
                    has_ins = true;
                } else {
                    int pbits = 1;
                    while ((1ULL << pbits) < g.seq.size()) ++pbits;
                    uint64_t u = static_cast<uint64_t>(anc.ref_pos);
                    for (int b = pbits - 1; b >= 0; --b) rc.encode_bit(2048, (u >> b) & 1);
                }
            } else {
                bm_strand.encode(rc, anc.rc ? 1 : 0, 5);

                // Near-prev-pos delta coding (automatic massive boost on coordinate-sorted / PE / optical-dup FASTQ!)
                int64_t dp = anc.ref_pos - prev_mapped_pos;
                bool is_near = (std::abs(dp) < 8192);
                bm_near_pos.encode(rc, is_near ? 1 : 0, 5);
                if (is_near) {
                    uint64_t zz = (dp >= 0) ? (static_cast<uint64_t>(dp) << 1) : ((static_cast<uint64_t>(-dp) << 1) - 1);
                    pos_delta_coder.encode_int(rc, zz);
                } else {
                    int pbits = 1;
                    while ((1ULL << pbits) < g.seq.size()) ++pbits;
                    uint64_t u = static_cast<uint64_t>(anc.ref_pos);
                    for (int b = pbits - 1; b >= 0; --b) rc.encode_bit(2048, (u >> b) & 1);
                }
            }
            prev_mapped_pos = anc.ref_pos;
            prev_rc = anc.rc;
            prev_was_mapped = true;

            int64_t rpos = anc.ref_pos;
            int step = anc.rc ? -1 : 1;
            int prev_b = 0, streak = 0, mm_win = 0;
            bool is_long = (L > 200);
            const uint32_t eff_L = std::max<uint32_t>(1u, L);
            const int64_t gsz = static_cast<int64_t>(g.seq.size());
            const uint8_t* gseq = g.seq.data();
            const uint8_t rc_xor = anc.rc ? 3u : 0u;
            int pbin = 0;
            uint32_t pbin_acc = 0;
            if (rpos >= 0 && rpos < gsz) __builtin_prefetch(gseq + rpos, 0, 1);

            // SAGe streaming fast path for short mapped reads, enhanced with Phred quality conditioning
            if (!is_long && L > 0) {
                int min_qb = 3, last_lowq = -1;
                scan_qual_summary_simd(q, L, min_qb, last_lowq);
                int64_t end_rp = rpos + static_cast<int64_t>(L - 1) * step;
                bool clean = (rpos >= 0 && rpos < gsz && end_rp >= 0 && end_rp < gsz);
                uint16_t mm_pos[16];
                uint8_t mm_qb[16], mm_rb[16], mm_pb[16];
                int nmm = 0;
                if (clean) {
                    uint32_t j = 0;
#ifdef __SSSE3__
                    if (!anc.rc) {
                        const __m128i lut_f = _mm_setr_epi8('A','C','G','T', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                        const uint8_t* gp = gseq + rpos;
                        for (; j + 16 <= L; j += 16) {
                            __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + j));
                            __m128i sv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + j));
                            uint32_t mm = static_cast<uint32_t>(~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_shuffle_epi8(lut_f, hv), sv))) & 0xFFFFu;
                            if (__builtin_expect(mm != 0, 0)) {
                                while (mm != 0) {
                                    uint32_t pj = j + static_cast<uint32_t>(__builtin_ctz(mm));
                                    mm &= mm - 1u;
                                    int qb = base_to_2b(s[pj]);
                                    if (__builtin_expect(qb < 0 || nmm >= 16, 0)) { clean = false; break; }
                                    int rb = gp[pj];
                                    mm_pos[nmm] = static_cast<uint16_t>(pj);
                                    mm_qb[nmm] = static_cast<uint8_t>(qb);
                                    mm_rb[nmm] = static_cast<uint8_t>(rb);
                                    mm_pb[nmm] = static_cast<uint8_t>((pj == 0) ? 0 : base_to_2b(s[pj - 1]));
                                    ++nmm;
                                }
                                if (!clean) break;
                            }
                        }
                    } else {
                        const __m128i lut_r = _mm_setr_epi8('T','G','C','A', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                        const __m128i rev_s = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
                        const uint8_t* gp = gseq + rpos;
                        for (; j + 16 <= L; j += 16) {
                            __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp - static_cast<int64_t>(j) - 15));
                            __m128i sv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + j));
                            uint32_t mm = static_cast<uint32_t>(~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_shuffle_epi8(lut_r, _mm_shuffle_epi8(hv, rev_s)), sv))) & 0xFFFFu;
                            if (__builtin_expect(mm != 0, 0)) {
                                while (mm != 0) {
                                    uint32_t pj = j + static_cast<uint32_t>(__builtin_ctz(mm));
                                    mm &= mm - 1u;
                                    int qb = base_to_2b(s[pj]);
                                    if (__builtin_expect(qb < 0 || nmm >= 16, 0)) { clean = false; break; }
                                    int rb = gp[-static_cast<int64_t>(pj)] ^ 3;
                                    mm_pos[nmm] = static_cast<uint16_t>(pj);
                                    mm_qb[nmm] = static_cast<uint8_t>(qb);
                                    mm_rb[nmm] = static_cast<uint8_t>(rb);
                                    mm_pb[nmm] = static_cast<uint8_t>((pj == 0) ? 0 : base_to_2b(s[pj - 1]));
                                    ++nmm;
                                }
                                if (!clean) break;
                            }
                        }
                    }
#endif
                    if (clean) {
                        int pb = (j == 0) ? 0 : base_to_2b(s[j - 1]);
                        for (; j < L; ++j) {
                            int qb = base_to_2b(s[j]);
                            if (__builtin_expect(qb < 0, 0)) { clean = false; break; }
                            int rb = gseq[rpos + static_cast<int64_t>(j) * step] ^ rc_xor;
                            if (__builtin_expect(qb != rb, 0)) {
                                if (nmm >= 16) { clean = false; break; }
                                mm_pos[nmm] = static_cast<uint16_t>(j);
                                mm_qb[nmm] = static_cast<uint8_t>(qb);
                                mm_rb[nmm] = static_cast<uint8_t>(rb);
                                mm_pb[nmm] = static_cast<uint8_t>(pb);
                                ++nmm;
                            }
                            pb = qb;
                        }
                    }
                }
                bm_sage_fast[min_qb].encode(rc, clean ? 1 : 0, 5);
                if (__builtin_expect(clean, 1)) {
                    bm_sage_exact[min_qb].encode(rc, (nmm == 0) ? 1 : 0, 5);
                    if (nmm > 0) {
                        uint32_t prev_p = 0;
                        for (int m = 0; m < nmm; ++m) {
                            uint32_t gap = static_cast<uint32_t>(mm_pos[m]) - prev_p;
                            mm_gap_coder.encode_int(rc, gap);
                            int sym = (mm_qb[m] > mm_rb[m]) ? (mm_qb[m] - 1) : mm_qb[m];
                            m_sub[mm_rb[m]][mm_pb[m]].encode(rc, sym);
                            int64_t mrp = rpos + static_cast<int64_t>(mm_pos[m]) * step;
                            g.vote(mrp, static_cast<uint8_t>(anc.rc ? (mm_qb[m] ^ 3u) : mm_qb[m]));
                            prev_p = static_cast<uint32_t>(mm_pos[m]) + 1u;
                            int has_lowq_rem = (last_lowq > static_cast<int>(mm_pos[m])) ? 1 : 0;
                            bm_sage_more[std::min(m, 3)][has_lowq_rem].encode(rc, (m + 1 < nmm) ? 1 : 0, 5);
                        }
                    }
                    continue;
                }
            }

            for (uint32_t j = 0; j < L; ++j) {
                if (j > 0) {
                    pbin_acc += 8;
                    while (__builtin_expect(pbin_acc >= eff_L, 0)) { pbin_acc -= eff_L; if (pbin < 7) ++pbin; }
                }
                int qb4 = q ? qual_bin4(q[j]) : 3;
                int qb = base_to_2b(s[j]);
                if (__builtin_expect(qb < 0, 0)) {
                    bm_non_acgt[qb4].encode(rc, 1, 5);
                    bt_raw.encode(rc, s[j], 5);
                    rpos += step; streak = 0;
                    continue;
                }
                bm_non_acgt[qb4].encode(rc, 0, 5);

                if (__builtin_expect(is_long && mm_win >= 2 && j + K <= L, 0)) {
                    auto loc = g.find_local(s, L, j, rpos, anc.rc);
                    if (loc.found && loc.ref_pos != rpos) {
                        bm_reanchor.encode(rc, 1, 5);
                        int64_t d = loc.ref_pos - rpos;
                        uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                        delta_coder.encode_int(rc, zz);
                        rpos = loc.ref_pos;
                        mm_win = 0;
                    } else {
                        bm_reanchor.encode(rc, 0, 5);
                        mm_win = 0;
                    }
                }

                bool in_b = (rpos >= 0 && rpos < gsz);
                int rb = in_b ? (gseq[rpos] ^ rc_xor) : 0;
                int mbin = (streak == 0) ? 0 : (streak < 4 ? 1 : (streak < 16 ? 2 : 3));
                bool is_m = (qb == rb);
                bm_match[mbin][pbin][qb4].encode(rc, is_m ? 1 : 0, 5);

                if (is_m) {
                    streak++; mm_win = 0; prev_b = qb; rpos += step;
                } else {
                    streak = 0;
                    bool did_indel = false;
                    if (is_long && j + 5 < L && in_b) {
                        auto lscore = [&](int64_t rp_t, uint32_t qp_t) {
                            int sc = 0;
                            for (int k = 0; k < 5; ++k) {
                                int64_t rr = rp_t + k * step;
                                if (rr < 0 || rr >= static_cast<int64_t>(g.seq.size())) break;
                                int b1 = g.seq[rr] ^ (anc.rc ? 3 : 0);
                                int b2 = base_to_2b(s[qp_t + k]);
                                if (b1 == b2) sc++;
                            }
                            return sc;
                        };
                        int sc_sub = lscore(rpos + step, j + 1);
                        int sc_del = lscore(rpos + step, j);
                        int sc_ins = lscore(rpos, j + 1);
                        if (sc_del >= 4 && sc_del > sc_sub + 1 && sc_del >= sc_ins) {
                            bm_indel_try.encode(rc, 1, 5);
                            bm_indel_dir.encode(rc, 0, 5);
                            rpos += step;
                            int rb2 = (rpos >= 0 && rpos < static_cast<int64_t>(g.seq.size()))
                                      ? (g.seq[rpos] ^ (anc.rc ? 3 : 0)) : 0;
                            if (qb == rb2) {
                                bm_indel_del_m.encode(rc, 1, 5);
                            } else {
                                bm_indel_del_m.encode(rc, 0, 5);
                                int sym = (qb > rb2) ? (qb - 1) : qb;
                                m_sub[rb2][prev_b].encode(rc, sym);
                            }
                            prev_b = qb; rpos += step; mm_win = 0; did_indel = true;
                        } else if (sc_ins >= 4 && sc_ins > sc_sub + 1) {
                            bm_indel_try.encode(rc, 1, 5);
                            bm_indel_dir.encode(rc, 1, 5);
                            int sym = (qb > rb) ? (qb - 1) : qb;
                            m_sub[rb][prev_b].encode(rc, sym);
                            prev_b = qb; mm_win = 0; did_indel = true;
                        } else {
                            bm_indel_try.encode(rc, 0, 5);
                        }
                    }

                    if (!did_indel) {
                        mm_win++;
                        int sym = (qb > rb) ? (qb - 1) : qb;
                        m_sub[rb][prev_b].encode(rc, sym);
                        if (in_b) g.vote(rpos, static_cast<uint8_t>(anc.rc ? (qb ^ 3) : qb));
                        prev_b = qb; rpos += step;
                    }
                }
            }
        }
    }

    static void decode_block(
        RangeDecoder& rd,
        const std::vector<uint32_t>& lengths,
        const std::string& ref_graph,
        std::vector<uint8_t>& dna_out,
        std::atomic<uint32_t>* ready_reads = nullptr,
        const uint8_t* qual_flat = nullptr,
        const std::atomic<uint32_t>* qual_ready = nullptr,
        const uint8_t* is_mate_r2 = nullptr)
    {
        uint64_t total_bases = 0;
        for (uint32_t l : lengths) total_bases += l;
        if (dna_out.size() != total_bases) dna_out.resize(total_bases);

        LiveGraph g;
        g.init(ref_graph, false); // ZERO hash table on decoder!

        BitModel bm_mapped, bm_strand, bm_near_pos;
        BitModel bm_pe_opp_strand, bm_pe_near_pos;
        BitModel bm_non_acgt[4];
        BitModel bm_sage_fast[4], bm_sage_exact[4], bm_sage_more[4][2];
        BitModel bm_match[4][8][4];
        BitModel bm_indel_try, bm_indel_dir, bm_indel_del_m;
        BitModel bm_reanchor;
        Model3 m_sub[4][4];
        std::vector<Model4> m_unmapped(65536);
        BitTreeModel<8> bt_raw;
        CleanIntCoder delta_coder, pos_delta_coder, pe_ins_coder, mm_gap_coder;

        int64_t prev_mapped_pos = 0;
        bool prev_was_mapped = false;
        bool prev_rc = false;
        int64_t ema_ins = 300;
        bool has_ins = false;
        uint64_t base_off = 0;
        std::vector<uint8_t> nov;

        for (size_t ri = 0; ri < lengths.size(); ++ri) {
            if (qual_flat) wait_qual_read(qual_ready, static_cast<uint32_t>(ri));
            uint32_t L = lengths[ri];
            uint8_t* dst = dna_out.data() + base_off;
            const uint8_t* q = qual_flat ? (qual_flat + base_off) : nullptr;

            if (!bm_mapped.decode(rd, 5)) {
                uint32_t ctx = 0;
                nov.assign(L, 0);
                for (uint32_t j = 0; j < L; ++j) {
                    int qb4 = q ? qual_bin4(q[j]) : 3;
                    if (bm_non_acgt[qb4].decode(rd, 5)) {
                        dst[j] = static_cast<uint8_t>(bt_raw.decode(rd, 5));
                    } else {
                        int b = m_unmapped[ctx & 65535].decode(rd);
                        ctx = (ctx << 2) | b;
                        dst[j] = b2c(b);
                        nov[j] = static_cast<uint8_t>(b);
                    }
                }
                g.append_novel(nov.data(), L, false);
                base_off += L;
                prev_was_mapped = false;
                if (ready_reads) ready_reads->store(static_cast<uint32_t>(ri + 1), std::memory_order_release);
                continue;
            }

            bool st_rc = false;
            int64_t start_pos = 0;
            bool is_pe = (is_mate_r2 != nullptr && is_mate_r2[ri] != 0 && prev_was_mapped);
            if (is_pe) {
                bool opp = bm_pe_opp_strand.decode(rd, 5) != 0;
                st_rc = opp ? (!prev_rc) : prev_rc;
                if (bm_pe_near_pos.decode(rd, 5)) {
                    uint64_t zz = pe_ins_coder.decode_int(rd);
                    int64_t d_ins = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                    int64_t ins = ema_ins + d_ins;
                    start_pos = prev_rc ? (prev_mapped_pos - ins) : (prev_mapped_pos + ins);
                    ema_ins = has_ins ? (ema_ins + ((ins - ema_ins) >> 4)) : ins;
                    has_ins = true;
                } else {
                    int pbits = 1;
                    while ((1ULL << pbits) < g.seq.size()) ++pbits;
                    uint64_t u = 0;
                    for (int b = pbits - 1; b >= 0; --b) u = (u << 1) | rd.decode_bit(2048);
                    start_pos = static_cast<int64_t>(u);
                }
            } else {
                st_rc = bm_strand.decode(rd, 5) != 0;
                if (bm_near_pos.decode(rd, 5)) {
                    uint64_t zz = pos_delta_coder.decode_int(rd);
                    int64_t dp = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                    start_pos = prev_mapped_pos + dp;
                } else {
                    int pbits = 1;
                    while ((1ULL << pbits) < g.seq.size()) ++pbits;
                    uint64_t u = 0;
                    for (int b = pbits - 1; b >= 0; --b) u = (u << 1) | rd.decode_bit(2048);
                    start_pos = static_cast<int64_t>(u);
                }
            }
            prev_mapped_pos = start_pos;
            prev_rc = st_rc;
            prev_was_mapped = true;

            int64_t rpos = start_pos;
            int step = st_rc ? -1 : 1;
            int prev_b = 0, streak = 0, mm_win = 0;
            bool is_long = (L > 200);
            const uint32_t eff_L = std::max<uint32_t>(1u, L);
            const int64_t gsz = static_cast<int64_t>(g.seq.size());
            const uint8_t* gseq = g.seq.data();
            const uint8_t rc_xor = st_rc ? 3u : 0u;
            int pbin = 0;
            uint32_t pbin_acc = 0;
            if (rpos >= 0 && rpos < gsz) __builtin_prefetch(gseq + rpos, 0, 1);

            if (!is_long && L > 0) {
                int min_qb = 3, last_lowq = -1;
                scan_qual_summary_simd(q, L, min_qb, last_lowq);
                if (__builtin_expect(bm_sage_fast[min_qb].decode(rd, 5) != 0, 1)) {
                    // Bulk-copy read directly from reference with 16-byte SSSE3 shuffle (zero per-base range coding!)
                    uint32_t j = 0;
                    if (!st_rc) {
                        const uint8_t* gp = gseq + rpos;
#ifdef __SSSE3__
                        const __m128i lut_f = _mm_setr_epi8('A','C','G','T', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                        for (; j + 16 <= L; j += 16) {
                            __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + j));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm_shuffle_epi8(lut_f, hv));
                        }
#elif defined(__aarch64__)
                        static constexpr uint8_t LUT_F[16] = {'A','C','G','T', 0,0,0,0, 0,0,0,0, 0,0,0,0};
                        const uint8x16_t lut_f = vld1q_u8(LUT_F);
                        for (; j + 16 <= L; j += 16) {
                            vst1q_u8(dst + j, vqtbl1q_u8(lut_f, vld1q_u8(gp + j)));
                        }
#endif
                        for (; j < L; ++j) dst[j] = b2c(gp[j]);
                    } else {
                        const uint8_t* gp = gseq + rpos;
#ifdef __SSSE3__
                        const __m128i lut_r = _mm_setr_epi8('T','G','C','A', 0,0,0,0, 0,0,0,0, 0,0,0,0);
                        const __m128i rev_s = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
                        for (; j + 16 <= L; j += 16) {
                            __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp - static_cast<int64_t>(j) - 15));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm_shuffle_epi8(lut_r, _mm_shuffle_epi8(hv, rev_s)));
                        }
#elif defined(__aarch64__)
                        static constexpr uint8_t LUT_R[16] = {'T','G','C','A', 0,0,0,0, 0,0,0,0, 0,0,0,0};
                        static constexpr uint8_t REV_S[16] = {15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
                        const uint8x16_t lut_r = vld1q_u8(LUT_R);
                        const uint8x16_t rev_s = vld1q_u8(REV_S);
                        for (; j + 16 <= L; j += 16) {
                            uint8x16_t hv = vld1q_u8(gp - static_cast<int64_t>(j) - 15);
                            vst1q_u8(dst + j, vqtbl1q_u8(lut_r, vqtbl1q_u8(hv, rev_s)));
                        }
#endif
                        for (; j < L; ++j) dst[j] = b2c(gp[-static_cast<int64_t>(j)] ^ 3u);
                    }
                    if (!bm_sage_exact[min_qb].decode(rd, 5)) {
                        uint32_t prev_p = 0;
                        int m = 0;
                        while (true) {
                            uint32_t gap = static_cast<uint32_t>(mm_gap_coder.decode_int(rd));
                            uint32_t j = prev_p + gap;
                            int rb = gseq[rpos + static_cast<int64_t>(j) * step] ^ rc_xor;
                            int pb = (j == 0) ? 0 : base_to_2b(dst[j - 1]);
                            int sym = m_sub[rb][pb].decode(rd);
                            int qb = (sym >= rb) ? (sym + 1) : sym;
                            dst[j] = b2c(qb);
                            g.vote(rpos + static_cast<int64_t>(j) * step, static_cast<uint8_t>(st_rc ? (qb ^ 3u) : qb));
                            prev_p = j + 1u;
                            int has_lowq_rem = (last_lowq > static_cast<int>(j)) ? 1 : 0;
                            if (!bm_sage_more[std::min(m, 3)][has_lowq_rem].decode(rd, 5)) break;
                            ++m;
                        }
                    }
                    base_off += L;
                    if (ready_reads && (((ri + 1) & 31u) == 0 || ri + 1 == lengths.size())) {
                        ready_reads->store(static_cast<uint32_t>(ri + 1), std::memory_order_release);
                    }
                    continue;
                }
            }

            for (uint32_t j = 0; j < L; ++j) {
                if (j > 0) {
                    pbin_acc += 8;
                    while (__builtin_expect(pbin_acc >= eff_L, 0)) { pbin_acc -= eff_L; if (pbin < 7) ++pbin; }
                }
                int qb4 = q ? qual_bin4(q[j]) : 3;
                if (__builtin_expect(bm_non_acgt[qb4].decode(rd, 5) != 0, 0)) {
                    dst[j] = static_cast<uint8_t>(bt_raw.decode(rd, 5));
                    rpos += step; streak = 0;
                    continue;
                }
                if (__builtin_expect(is_long && mm_win >= 2 && j + K <= L, 0)) {
                    if (bm_reanchor.decode(rd, 5)) {
                        uint64_t zz = delta_coder.decode_int(rd);
                        int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                        rpos += d;
                    }
                    mm_win = 0;
                }

                bool in_b = (rpos >= 0 && rpos < gsz);
                int rb = in_b ? (gseq[rpos] ^ rc_xor) : 0;
                int mbin = (streak == 0) ? 0 : (streak < 4 ? 1 : (streak < 16 ? 2 : 3));
                int qb;
                if (__builtin_expect(bm_match[mbin][pbin][qb4].decode(rd, 5) != 0, 1)) {
                    qb = rb; streak++; mm_win = 0; prev_b = qb; rpos += step;
                } else {
                    streak = 0;
                    bool did_indel = false;
                    if (is_long && j + 5 < L && in_b) {
                        if (bm_indel_try.decode(rd, 5)) {
                            int dir = bm_indel_dir.decode(rd, 5);
                            if (dir == 0) {
                                rpos += step;
                                int rb2 = (rpos >= 0 && rpos < gsz)
                                          ? (gseq[rpos] ^ rc_xor) : 0;
                                if (bm_indel_del_m.decode(rd, 5)) qb = rb2;
                                else { int sym = m_sub[rb2][prev_b].decode(rd); qb = (sym >= rb2) ? (sym + 1) : sym; }
                                prev_b = qb; rpos += step; mm_win = 0; did_indel = true;
                            } else {
                                int sym = m_sub[rb][prev_b].decode(rd);
                                qb = (sym >= rb) ? (sym + 1) : sym;
                                prev_b = qb; mm_win = 0; did_indel = true;
                            }
                        }
                    }
                    if (!did_indel) {
                        mm_win++;
                        int sym = m_sub[rb][prev_b].decode(rd);
                        qb = (sym >= rb) ? (sym + 1) : sym;
                        if (in_b) g.vote(rpos, static_cast<uint8_t>(st_rc ? (qb ^ 3) : qb));
                        prev_b = qb; rpos += step;
                    }
                }
                dst[j] = b2c(qb);
            }
            base_off += L;
            if (ready_reads && (((ri + 1) & 31u) == 0 || ri + 1 == lengths.size())) {
                ready_reads->store(static_cast<uint32_t>(ri + 1), std::memory_order_release);
            }
        }
        if (ready_reads) ready_reads->store(static_cast<uint32_t>(lengths.size()), std::memory_order_release);
    }
};

} // namespace helixz
