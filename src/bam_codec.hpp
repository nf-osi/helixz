#pragma once

#include "range_coder.hpp"
#include "header_codec.hpp"
#include "dna_codec.hpp"
#include "qual_codec.hpp"
#include "paq_qual_codec.hpp"
#include "fast_codec.hpp"
#include "vcf_codec.hpp"
#include "stream_io.hpp"

#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <fstream>
#include <algorithm>
#include <future>
#include <atomic>
#include <iostream>

namespace helixz {

// ============================================================================
// HelixZ Native BAM / CRAM Alignment Codec (blk_type == 6)
//   - 100% SHA-256 bit-exact raw BAM stream preservation (header + all records + aux tags)
//   - CIGAR-guided exact reference compression (-r ref.fa): ZERO hash table, ~0.05-0.15 b/bp DNA!
//   - Reference-free mode: reuses DnaCodec 4-way MLP + 13-mer anchors (massive gain on sorted BAM!)
//   - Reverse-strand orientation normalization + AVX2/NEON QualCodec (or -0 rANS / -3 PAQ)
//   - HeaderCodecState for read names + Columnar tag-schema decomposition for aux tags
// ============================================================================

struct RefContigSet {
    std::unordered_map<std::string, std::vector<uint8_t>> contigs; // contig_name -> 2-bit (0..3) or 4 (non-ACGT)
    bool loaded = false;

    static inline uint8_t char_to_b2(char c) {
        switch (c) {
            case 'A': case 'a': return 0;
            case 'C': case 'c': return 1;
            case 'G': case 'g': return 2;
            case 'T': case 't': return 3;
            default:            return 4;
        }
    }

    bool load_fasta_paths(const std::string& comma_paths) {
        contigs.clear();
        loaded = false;
        size_t start = 0;
        while (start < comma_paths.size()) {
            size_t comma = comma_paths.find(',', start);
            std::string path = (comma == std::string::npos) ? comma_paths.substr(start) : comma_paths.substr(start, comma - start);
            if (!path.empty()) {
                std::ifstream f(path, std::ios::binary | std::ios::ate);
                if (!f) return false;
                std::streamsize fsz = f.tellg();
                if (fsz <= 0) return false;
                f.seekg(0, std::ios::beg);
                std::string raw(static_cast<size_t>(fsz), '\0');
                if (!f.read(&raw[0], fsz)) return false;

                const char* p = raw.data();
                const char* end = p + raw.size();
                std::vector<uint8_t>* cur = nullptr;
                while (p < end) {
                    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                    const char* lend = nl ? nl : end;
                    if (p < lend && *p == '>') {
                        const char* ns = p + 1;
                        const char* ne = ns;
                        while (ne < lend && *ne != ' ' && *ne != '\t' && *ne != '\r') ++ne;
                        std::string cname(ns, static_cast<size_t>(ne - ns));
                        auto& vec = contigs[cname];
                        vec.clear();
                        cur = &vec;
                    } else if (cur) {
                        for (const char* q = p; q < lend; ++q) {
                            char c = *q;
                            if (c == '\r' || c == ' ' || c == '\t') continue;
                            cur->push_back(char_to_b2(c));
                        }
                    }
                    p = nl ? (nl + 1) : end;
                }
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        loaded = !contigs.empty();
        return loaded;
    }

    uint64_t hash_matched_contigs(const std::vector<std::string>& ref_names) const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* ptr, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        };
        for (const auto& name : ref_names) {
            auto it = contigs.find(name);
            if (it != contigs.end()) {
                mix(name.data(), name.size());
                uint64_t sz = it->second.size();
                mix(&sz, 8);
                mix(it->second.data(), it->second.size());
            } else {
                uint8_t z = 0xFF;
                mix(&z, 1);
            }
        }
        return h;
    }
};

struct BamHeaderInfo {
    std::vector<uint8_t> raw_bytes;     // Exact uncompressed BAM header bytes ("BAM\1" ... end of ref dict)
    std::vector<std::string> ref_names; // Contig names indexed by refID
    std::vector<uint32_t> ref_lens;
    bool valid = false;

    static bool parse_from_buffer(const uint8_t* data, size_t size, BamHeaderInfo& out, size_t& hdr_size_out) {
        out = BamHeaderInfo{};
        hdr_size_out = 0;
        if (size < 12 || !is_bam_magic(data, size)) return false;
        size_t pos = 4;
        uint32_t l_text = 0;
        std::memcpy(&l_text, data + pos, 4); pos += 4;
        if (pos + l_text + 4 > size) return false;
        pos += l_text;
        uint32_t n_ref = 0;
        std::memcpy(&n_ref, data + pos, 4); pos += 4;
        out.ref_names.reserve(n_ref);
        out.ref_lens.reserve(n_ref);
        for (uint32_t i = 0; i < n_ref; ++i) {
            if (pos + 4 > size) return false;
            uint32_t l_name = 0;
            std::memcpy(&l_name, data + pos, 4); pos += 4;
            if (l_name == 0 || pos + l_name + 4 > size) return false;
            out.ref_names.emplace_back(reinterpret_cast<const char*>(data + pos), l_name - 1); // strip NUL
            pos += l_name;
            uint32_t l_ref = 0;
            std::memcpy(&l_ref, data + pos, 4); pos += 4;
            out.ref_lens.push_back(l_ref);
        }
        out.raw_bytes.assign(data, data + pos);
        out.valid = true;
        hdr_size_out = pos;
        return true;
    }
};

namespace bam_detail {
static constexpr std::array<uint8_t, 256> make_char_to_nib() {
    std::array<uint8_t, 256> t{};
    t.fill(15);
    t['='] = 0;  t['A'] = 1;  t['C'] = 2;  t['M'] = 3;
    t['G'] = 4;  t['R'] = 5;  t['S'] = 6;  t['V'] = 7;
    t['T'] = 8;  t['W'] = 9;  t['Y'] = 10; t['H'] = 11;
    t['K'] = 12; t['D'] = 13; t['B'] = 14; t['N'] = 15;
    return t;
}
} // namespace bam_detail

struct BamCodec {
    static constexpr char BAM_NIB_TO_CHAR[17] = "=ACMGRSVTWYHKDBN";
    static inline constexpr auto CHAR_TO_NIB = bam_detail::make_char_to_nib();

    static inline int nib_to_b2(uint8_t nib) {
        switch (nib) {
            case 1: return 0; // A
            case 2: return 1; // C
            case 4: return 2; // G
            case 8: return 3; // T
            default: return -1;
        }
    }
    static inline uint8_t b2_to_nib(int b2) {
        static constexpr uint8_t T[4] = {1, 2, 4, 8};
        return T[b2 & 3];
    }

    // SAMv1 §5.3 reg2bin formula
    static inline uint16_t reg2bin(int32_t beg, int32_t end) {
        --end;
        if ((beg >> 14) == (end >> 14)) return static_cast<uint16_t>(((1 << 15) - 1) / 7 + (beg >> 14));
        if ((beg >> 17) == (end >> 17)) return static_cast<uint16_t>(((1 << 12) - 1) / 7 + (beg >> 17));
        if ((beg >> 20) == (end >> 20)) return static_cast<uint16_t>(((1 << 9)  - 1) / 7 + (beg >> 20));
        if ((beg >> 23) == (end >> 23)) return static_cast<uint16_t>(((1 << 6)  - 1) / 7 + (beg >> 23));
        if ((beg >> 26) == (end >> 26)) return static_cast<uint16_t>(((1 << 3)  - 1) / 7 + (beg >> 26));
        return 0;
    }

    static inline int32_t cigar_ref_len(const uint32_t* cig, uint16_t n_op) {
        int32_t rlen = 0;
        for (uint16_t i = 0; i < n_op; ++i) {
            uint32_t op = cig[i] & 0xFu;
            if (op == 0 || op == 2 || op == 3 || op == 7 || op == 8) {
                rlen += static_cast<int32_t>(cig[i] >> 4);
            }
        }
        return rlen;
    }

    static inline size_t aux_sub_size(uint8_t st) {
        switch (st) {
            case 'c': case 'C': case 'A': return 1;
            case 's': case 'S': return 2;
            case 'i': case 'I': case 'f': return 4;
            default: return 0;
        }
    }

    struct BamRecView {
        int32_t refID, pos;
        uint8_t l_read_name, mapq;
        uint16_t bin, n_cigar_op, flag;
        uint32_t l_seq;
        int32_t next_refID, next_pos, tlen;
        const uint8_t* rname_ptr;
        const uint32_t* cigar_ptr; // raw unaligned pointer (read via memcpy!)
        const uint8_t* seq_ptr;
        const uint8_t* qual_ptr;
        const uint8_t* aux_ptr;
        uint32_t aux_len;
    };

    static inline uint32_t read_u32_unaligned(const void* p) {
        uint32_t v; std::memcpy(&v, p, 4); return v;
    }
    static inline int32_t read_i32_unaligned(const void* p) {
        int32_t v; std::memcpy(&v, p, 4); return v;
    }
    static inline uint16_t read_u16_unaligned(const void* p) {
        uint16_t v; std::memcpy(&v, p, 2); return v;
    }

    static inline bool parse_bam_records(
        const uint8_t* data, size_t size,
        std::vector<BamRecView>& recs,
        uint64_t& total_bases_out)
    {
        recs.clear();
        total_bases_out = 0;
        size_t pos = 0;
        while (pos < size) {
            if (pos + 4 > size) return false;
            uint32_t bsz = read_u32_unaligned(data + pos);
            pos += 4;
            if (bsz < 32 || pos + bsz > size) return false;
            const uint8_t* rp = data + pos;
            BamRecView rv{};
            rv.refID = read_i32_unaligned(rp + 0);
            rv.pos   = read_i32_unaligned(rp + 4);
            rv.l_read_name = rp[8];
            rv.mapq        = rp[9];
            rv.bin         = read_u16_unaligned(rp + 10);
            rv.n_cigar_op  = read_u16_unaligned(rp + 12);
            rv.flag        = read_u16_unaligned(rp + 14);
            rv.l_seq       = read_u32_unaligned(rp + 16);
            rv.next_refID  = read_i32_unaligned(rp + 20);
            rv.next_pos    = read_i32_unaligned(rp + 24);
            rv.tlen        = read_i32_unaligned(rp + 28);

            size_t seq_bytes = (static_cast<size_t>(rv.l_seq) + 1) >> 1;
            size_t fixed = 32u + rv.l_read_name + static_cast<size_t>(rv.n_cigar_op) * 4u + seq_bytes + rv.l_seq;
            if (fixed > bsz) return false;
            const uint8_t* vp = rp + 32;
            rv.rname_ptr = vp; vp += rv.l_read_name;
            rv.cigar_ptr = reinterpret_cast<const uint32_t*>(vp); vp += static_cast<size_t>(rv.n_cigar_op) * 4u;
            rv.seq_ptr   = vp; vp += seq_bytes;
            rv.qual_ptr  = vp; vp += rv.l_seq;
            rv.aux_ptr   = vp;
            rv.aux_len   = static_cast<uint32_t>(bsz - fixed);

            recs.push_back(rv);
            total_bases_out += rv.l_seq;
            pos += bsz;
        }
        return true;
    }

    // Compress one BAM block (optional raw BAM header on block 0 + sequence of raw BAM records)
    static bool compress_block(
        const uint8_t* bam_hdr_raw, size_t bam_hdr_len,
        const std::vector<std::string>& ref_names,
        const uint8_t* rec_data, size_t rec_size,
        int threads, int level,
        const RefContigSet* ref_set,
        std::vector<uint8_t>& out,
        uint64_t& out_num_recs,
        uint64_t& out_total_bases)
    {
        out.clear();
        std::vector<BamRecView> recs;
        uint64_t total_bases = 0;
        if (!parse_bam_records(rec_data, rec_size, recs, total_bases)) return false;

        const uint32_t nrecs = static_cast<uint32_t>(recs.size());
        out_num_recs = nrecs;
        out_total_bases = total_bases;

        const bool use_ref = (ref_set != nullptr && ref_set->loaded && !ref_names.empty());
        const bool fast0 = (level == 0);
        const bool fast_mode = (level <= 1);
        const bool ultra_mode = (level >= 3);

        // Map refID -> matched contig pointer (if -r provided)
        std::vector<const std::vector<uint8_t>*> id2contig;
        uint64_t ref_hash = 0;
        if (use_ref) {
            id2contig.resize(ref_names.size(), nullptr);
            for (size_t i = 0; i < ref_names.size(); ++i) {
                auto it = ref_set->contigs.find(ref_names[i]);
                if (it != ref_set->contigs.end()) id2contig[i] = &it->second;
            }
            ref_hash = ref_set->hash_matched_contigs(ref_names);
        }

        // 0. Compress raw BAM header (block 0 only)
        std::vector<uint8_t> hdr_comp;
        if (bam_hdr_len > 0) {
            RangeEncoder rc_bh(bam_hdr_len / 3 + 256);
            VcfCodec::encode_o1_bytes(rc_bh, bam_hdr_raw, bam_hdr_len);
            rc_bh.finish();
            hdr_comp = std::move(rc_bh.out);
        }

        // Mode read length
        uint32_t mode_len = 0;
        {
            std::unordered_map<uint32_t, uint32_t> lcnt;
            uint32_t lim = std::min<uint32_t>(nrecs, 4096), best = 0;
            for (uint32_t i = 0; i < lim; ++i) {
                uint32_t c = ++lcnt[recs[i].l_seq];
                if (c > best) { best = c; mode_len = recs[i].l_seq; }
            }
        }

        // 1. Core metadata stream (refID, pos, bin, flag, mapq, next_refID, next_pos, tlen, l_seq, cigar)
        std::vector<uint8_t> core_out;
        auto do_core = [&]() {
            RangeEncoder rc(nrecs * 8 + 1024);
            HeaderCodecState lstate;
            lstate.mode_len = mode_len;
            lstate.prev_len = mode_len;

            BitModel bm_ref_same, bm_bin_ok, bm_mapq_same, bm_nref_same, bm_nref_neg1, bm_tlen_zero, bm_cig_zero, bm_cig_fullm;
            CleanIntCoder ic_ref_d, ic_pos_d, ic_flag_mtf, ic_nref_d, ic_npos_d, ic_tlen_d, ic_ncig, ic_clen_m, ic_clen_other;
            BitTreeModel<8> bt_mapq[2][8];
            BitTreeModel<4> bt_cop[10];
            BitModel bm_flag_new;

            std::vector<uint16_t> flag_mtf;
            int32_t prev_ref = 0, prev_pos = 0;
            uint8_t prev_mapq = 60;
            std::vector<uint32_t> cig_tmp;

            for (uint32_t i = 0; i < nrecs; ++i) {
                const auto& r = recs[i];
                // l_seq
                lstate.encode_length(rc, r.l_seq);
                // refID
                if (i > 0 && r.refID == prev_ref) {
                    bm_ref_same.encode(rc, 1, 5);
                } else {
                    if (i > 0) bm_ref_same.encode(rc, 0, 5);
                    int64_t dr = static_cast<int64_t>(r.refID) - static_cast<int64_t>(prev_ref);
                    uint64_t zz = (dr >= 0) ? (static_cast<uint64_t>(dr) << 1) : ((static_cast<uint64_t>(-dr) << 1) - 1);
                    ic_ref_d.encode_int(rc, zz);
                    prev_ref = r.refID;
                    prev_pos = 0;
                }
                // pos
                int64_t dp = static_cast<int64_t>(r.pos) - static_cast<int64_t>(prev_pos);
                uint64_t zzp = (dp >= 0) ? (static_cast<uint64_t>(dp) << 1) : ((static_cast<uint64_t>(-dp) << 1) - 1);
                ic_pos_d.encode_int(rc, zzp);
                prev_pos = r.pos;

                // flag (MTF over distinct flags)
                {
                    size_t fpos = flag_mtf.size();
                    for (size_t k = 0; k < flag_mtf.size(); ++k) {
                        if (flag_mtf[k] == r.flag) { fpos = k; break; }
                    }
                    if (fpos < flag_mtf.size()) {
                        bm_flag_new.encode(rc, 0, 5);
                        ic_flag_mtf.encode_int(rc, fpos);
                        if (fpos > 0) {
                            uint16_t fv = flag_mtf[fpos];
                            std::memmove(flag_mtf.data() + 1, flag_mtf.data(), fpos * sizeof(uint16_t));
                            flag_mtf[0] = fv;
                        }
                    } else {
                        bm_flag_new.encode(rc, 1, 5);
                        for (int b = 15; b >= 0; --b) rc.encode_bit(2048, (r.flag >> b) & 1);
                        flag_mtf.insert(flag_mtf.begin(), r.flag);
                    }
                }

                // mapq
                if (r.mapq == prev_mapq) {
                    bm_mapq_same.encode(rc, 1, 5);
                } else {
                    bm_mapq_same.encode(rc, 0, 5);
                    int unm = (r.flag & 4u) ? 1 : 0;
                    int pbin = std::min<int>(7, prev_mapq >> 3);
                    bt_mapq[unm][pbin].encode(rc, r.mapq, 5);
                    prev_mapq = r.mapq;
                }

                // cigar
                cig_tmp.resize(r.n_cigar_op);
                if (r.n_cigar_op > 0) std::memcpy(cig_tmp.data(), r.cigar_ptr, static_cast<size_t>(r.n_cigar_op) * 4u);

                if (r.n_cigar_op == 0) {
                    bm_cig_zero.encode(rc, 1, 5);
                } else {
                    bm_cig_zero.encode(rc, 0, 5);
                    if (r.n_cigar_op == 1 && (cig_tmp[0] & 0xFu) == 0u && (cig_tmp[0] >> 4) == r.l_seq) {
                        bm_cig_fullm.encode(rc, 1, 5);
                    } else {
                        bm_cig_fullm.encode(rc, 0, 5);
                        ic_ncig.encode_int(rc, r.n_cigar_op);
                        uint32_t prev_op = 9;
                        for (uint16_t ci = 0; ci < r.n_cigar_op; ++ci) {
                            uint32_t op = cig_tmp[ci] & 0xFu;
                            uint32_t ol = cig_tmp[ci] >> 4;
                            bt_cop[std::min<uint32_t>(prev_op, 9u)].encode(rc, op, 5);
                            if (op == 0) ic_clen_m.encode_int(rc, ol);
                            else         ic_clen_other.encode_int(rc, ol);
                            prev_op = op;
                        }
                    }
                }

                // bin: compare against SAMv1 reg2bin(pos, end)
                int32_t rlen = ((r.flag & 4u) == 0 && r.n_cigar_op > 0) ? cigar_ref_len(cig_tmp.data(), r.n_cigar_op) : 1;
                if (rlen <= 0) rlen = 1;
                uint16_t exp_bin = reg2bin(r.pos, r.pos + rlen);
                if (r.bin == exp_bin) {
                    bm_bin_ok.encode(rc, 1, 5);
                } else {
                    bm_bin_ok.encode(rc, 0, 5);
                    for (int b = 15; b >= 0; --b) rc.encode_bit(2048, (r.bin >> b) & 1);
                }

                // next_refID
                if (r.next_refID == r.refID) {
                    bm_nref_same.encode(rc, 1, 5);
                } else {
                    bm_nref_same.encode(rc, 0, 5);
                    if (r.next_refID == -1) {
                        bm_nref_neg1.encode(rc, 1, 5);
                    } else {
                        bm_nref_neg1.encode(rc, 0, 5);
                        int64_t dnr = static_cast<int64_t>(r.next_refID) - static_cast<int64_t>(r.refID);
                        uint64_t zz = (dnr >= 0) ? (static_cast<uint64_t>(dnr) << 1) : ((static_cast<uint64_t>(-dnr) << 1) - 1);
                        ic_nref_d.encode_int(rc, zz);
                    }
                }

                // next_pos
                int64_t dnp = (r.next_refID == r.refID)
                    ? (static_cast<int64_t>(r.next_pos) - static_cast<int64_t>(r.pos))
                    : static_cast<int64_t>(r.next_pos);
                uint64_t znp = (dnp >= 0) ? (static_cast<uint64_t>(dnp) << 1) : ((static_cast<uint64_t>(-dnp) << 1) - 1);
                ic_npos_d.encode_int(rc, znp);

                // tlen
                if (r.tlen == 0) {
                    bm_tlen_zero.encode(rc, 1, 5);
                } else {
                    bm_tlen_zero.encode(rc, 0, 5);
                    int64_t pred = 0;
                    if (r.next_refID == r.refID && r.next_pos >= 0 && r.pos >= 0) {
                        pred = (r.next_pos >= r.pos)
                            ? (static_cast<int64_t>(r.next_pos) - static_cast<int64_t>(r.pos) + static_cast<int64_t>(r.l_seq))
                            : -(static_cast<int64_t>(r.pos) - static_cast<int64_t>(r.next_pos) + static_cast<int64_t>(r.l_seq));
                    }
                    int64_t dt = static_cast<int64_t>(r.tlen) - pred;
                    uint64_t zt = (dt >= 0) ? (static_cast<uint64_t>(dt) << 1) : ((static_cast<uint64_t>(-dt) << 1) - 1);
                    ic_tlen_d.encode_int(rc, zt);
                }
            }
            rc.finish();
            core_out = std::move(rc.out);
        };

        // 2. Read names stream (reuse HeaderCodecState!)
        std::vector<uint8_t> rname_out;
        auto do_rnames = [&]() {
            RangeEncoder rc(nrecs * 8 + 1024);
            HeaderCodecState hstate;
            BitModel bm_has_nul;
            for (uint32_t i = 0; i < nrecs; ++i) {
                const auto& r = recs[i];
                bool has_nul = (r.l_read_name > 0 && r.rname_ptr[r.l_read_name - 1] == 0);
                bm_has_nul.encode(rc, has_nul ? 1 : 0, 5);
                uint32_t slen = has_nul ? static_cast<uint32_t>(r.l_read_name - 1) : static_cast<uint32_t>(r.l_read_name);
                hstate.encode_header(rc, r.rname_ptr, slen, r.l_seq);
            }
            rc.finish();
            rname_out = std::move(rc.out);
        };

        // 3. Auxiliary tags stream (columnar tag-schema decomposition!)
        std::vector<uint8_t> aux_out;
        auto do_aux = [&]() {
            RangeEncoder rc(rec_size / 8 + 1024);
            VcfCodec::DictEncoder d_schema;
            BitModel bm_has_aux, bm_aux_parsed;
            CleanIntCoder ic_raw_len;
            std::vector<BitTreeModel<8>> o1_raw(256);

            struct AuxCol {
                char tag[2];
                char type;
                std::vector<std::pair<const uint8_t*, uint32_t>> items;
            };
            std::unordered_map<uint32_t, uint32_t> key2col;
            std::vector<AuxCol> cols;

            for (uint32_t i = 0; i < nrecs; ++i) {
                const auto& r = recs[i];
                if (r.aux_len == 0) {
                    bm_has_aux.encode(rc, 0, 5);
                    continue;
                }
                bm_has_aux.encode(rc, 1, 5);
                // Try parsing all aux tags cleanly
                const uint8_t* ap = r.aux_ptr;
                const uint8_t* aend = ap + r.aux_len;
                std::string schema;
                std::vector<std::tuple<uint32_t, const uint8_t*, uint32_t>> parsed;
                bool ok = true;
                while (ap < aend) {
                    if (aend - ap < 3) { ok = false; break; }
                    uint8_t t0 = ap[0], t1 = ap[1], vt = ap[2];
                    ap += 3;
                    const uint8_t* vstart = ap;
                    uint32_t vlen = 0;
                    if (vt == 'A' || vt == 'c' || vt == 'C') {
                        if (aend - ap < 1) { ok = false; break; }
                        vlen = 1; ap += 1;
                    } else if (vt == 's' || vt == 'S') {
                        if (aend - ap < 2) { ok = false; break; }
                        vlen = 2; ap += 2;
                    } else if (vt == 'i' || vt == 'I' || vt == 'f') {
                        if (aend - ap < 4) { ok = false; break; }
                        vlen = 4; ap += 4;
                    } else if (vt == 'Z' || vt == 'H') {
                        const uint8_t* z = static_cast<const uint8_t*>(std::memchr(ap, 0, static_cast<size_t>(aend - ap)));
                        if (!z) { ok = false; break; }
                        vlen = static_cast<uint32_t>((z + 1) - ap);
                        ap = z + 1;
                    } else if (vt == 'B') {
                        if (aend - ap < 5) { ok = false; break; }
                        size_t esz = aux_sub_size(ap[0]);
                        uint32_t cnt = read_u32_unaligned(ap + 1);
                        if (esz == 0 || static_cast<uint64_t>(cnt) * esz + 5ULL > static_cast<uint64_t>(aend - ap)) {
                            ok = false; break;
                        }
                        vlen = static_cast<uint32_t>(5u + cnt * esz);
                        ap += vlen;
                    } else {
                        ok = false; break;
                    }
                    schema.push_back(static_cast<char>(t0));
                    schema.push_back(static_cast<char>(t1));
                    schema.push_back(static_cast<char>(vt));
                    uint32_t k32 = (uint32_t(t0) << 16) | (uint32_t(t1) << 8) | uint32_t(vt);
                    parsed.emplace_back(k32, vstart, vlen);
                }

                if (ok) {
                    bm_aux_parsed.encode(rc, 1, 5);
                    d_schema.encode(rc, schema);
                    for (const auto& [k32, vp, vl] : parsed) {
                        auto it = key2col.find(k32);
                        uint32_t cid = 0;
                        if (it == key2col.end()) {
                            cid = static_cast<uint32_t>(cols.size());
                            key2col.emplace(k32, cid);
                            AuxCol ac{};
                            ac.tag[0] = static_cast<char>((k32 >> 16) & 0xFFu);
                            ac.tag[1] = static_cast<char>((k32 >> 8) & 0xFFu);
                            ac.type = static_cast<char>(k32 & 0xFFu);
                            cols.push_back(std::move(ac));
                        } else {
                            cid = it->second;
                        }
                        cols[cid].items.emplace_back(vp, vl);
                    }
                } else {
                    bm_aux_parsed.encode(rc, 0, 5);
                    ic_raw_len.encode_int(rc, r.aux_len);
                    uint8_t prev = 0;
                    for (uint32_t j = 0; j < r.aux_len; ++j) {
                        o1_raw[prev].encode(rc, r.aux_ptr[j], 5);
                        prev = r.aux_ptr[j];
                    }
                }
            }

            // Encode each distinct (tag, type) column with type-specialized models!
            CleanIntCoder ic_meta;
            ic_meta.encode_int(rc, cols.size());
            for (const auto& col : cols) {
                rc.encode_freq(static_cast<uint8_t>(col.tag[0]), 1, 256);
                rc.encode_freq(static_cast<uint8_t>(col.tag[1]), 1, 256);
                rc.encode_freq(static_cast<uint8_t>(col.type), 1, 256);
                ic_meta.encode_int(rc, col.items.size());

                char vt = col.type;
                if (vt == 'A') {
                    BitTreeModel<8> bt_a;
                    for (const auto& [vp, vl] : col.items) bt_a.encode(rc, vp[0], 5);
                } else if (vt == 'c' || vt == 'C' || vt == 's' || vt == 'S' || vt == 'i' || vt == 'I') {
                    CleanIntCoder ic_v;
                    int64_t prev_v = 0;
                    for (const auto& [vp, vl] : col.items) {
                        int64_t v = 0;
                        if (vt == 'c') v = static_cast<int8_t>(vp[0]);
                        else if (vt == 'C') v = vp[0];
                        else if (vt == 's') { int16_t x; std::memcpy(&x, vp, 2); v = x; }
                        else if (vt == 'S') { uint16_t x; std::memcpy(&x, vp, 2); v = x; }
                        else if (vt == 'i') { int32_t x; std::memcpy(&x, vp, 4); v = x; }
                        else { uint32_t x; std::memcpy(&x, vp, 4); v = x; }
                        int64_t d = v - prev_v;
                        uint64_t zz = (d >= 0) ? (static_cast<uint64_t>(d) << 1) : ((static_cast<uint64_t>(-d) << 1) - 1);
                        ic_v.encode_int(rc, zz);
                        prev_v = v;
                    }
                } else if (vt == 'Z' || vt == 'H') {
                    VcfCodec::DictEncoder de;
                    for (const auto& [vp, vl] : col.items) {
                        // Exclude trailing NUL when encoding string
                        de.encode(rc, std::string_view(reinterpret_cast<const char*>(vp), vl > 0 ? vl - 1 : 0));
                    }
                } else {
                    // 'f' or 'B'
                    CleanIntCoder ic_bl;
                    std::vector<BitTreeModel<8>> o1(256);
                    for (const auto& [vp, vl] : col.items) {
                        if (vt == 'B') ic_bl.encode_int(rc, vl);
                        uint8_t prev = 0;
                        for (uint32_t j = 0; j < vl; ++j) {
                            o1[prev].encode(rc, vp[j], 5);
                            prev = vp[j];
                        }
                    }
                }
            }
            rc.finish();
            aux_out = std::move(rc.out);
        };

        // 4. Prepare flattened DNA + Quality buffers (with strand-aligned quality orientation!)
        //    For QualCodec / PaqQualCodec / fast_rans: we align reverse-strand (flag&16) reads back to 5'->3'!
        std::vector<uint8_t> flat_seq(total_bases);
        std::vector<uint8_t> flat_qual_oriented;
        std::vector<uint8_t> flat_seq_oriented;
        std::vector<FastqRecordView> fq_views;
        fq_views.reserve(nrecs);
        std::vector<uint8_t> has_qual_flags(nrecs, 0);
        bool all_valid_phred93 = true;
        uint64_t valid_qual_bases = 0;

        {
            uint64_t soff = 0;
            for (uint32_t i = 0; i < nrecs; ++i) {
                const auto& r = recs[i];
                uint32_t L = r.l_seq;
                uint8_t* sd = flat_seq.data() + soff;
                for (uint32_t j = 0; j < L; ++j) {
                    uint8_t nib = (r.seq_ptr[j >> 1] >> ((j & 1u) ? 0 : 4)) & 0xFu;
                    sd[j] = static_cast<uint8_t>(BAM_NIB_TO_CHAR[nib]);
                }
                // Check missing quality (all 0xFF)
                bool is_miss = (L > 0 && r.qual_ptr[0] == 0xFFu);
                if (is_miss) {
                    for (uint32_t j = 1; j < L; ++j) {
                        if (r.qual_ptr[j] != 0xFFu) { is_miss = false; break; }
                    }
                }
                if (!is_miss && L > 0) {
                    has_qual_flags[i] = 1;
                    valid_qual_bases += L;
                    for (uint32_t j = 0; j < L; ++j) {
                        if (r.qual_ptr[j] > 93u) { all_valid_phred93 = false; break; }
                    }
                }
                FastqRecordView fv{};
                fv.seq = {soff, L};
                fv.qual = {soff, L};
                fq_views.push_back(fv);
                soff += L;
            }
        }

        // Build oriented (5'->3') valid-quality records for QualCodec!
        std::vector<FastqRecordView> q_views;
        if (all_valid_phred93 && valid_qual_bases > 0) {
            flat_qual_oriented.resize(valid_qual_bases * 2); // [seq_oriented | qual_oriented]
            uint8_t* qseq_dst = flat_qual_oriented.data();
            uint8_t* qval_dst = flat_qual_oriented.data() + valid_qual_bases;
            uint64_t qoff = 0;
            q_views.reserve(nrecs);
            static constexpr uint8_t RC_ASCII[256] = {
                0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                0,'T',0,'G',0,0,0,'C',0,0,0,0,0,0,'N',0, 0,0,0,0,'A',0,0,0,0,0,0,0,0,0,0,0
            };
            for (uint32_t i = 0; i < nrecs; ++i) {
                if (!has_qual_flags[i]) continue;
                const auto& r = recs[i];
                uint32_t L = r.l_seq;
                const uint8_t* sp = flat_seq.data() + fq_views[i].seq.off;
                const uint8_t* qp = r.qual_ptr;
                bool is_rev = (r.flag & 16u) != 0;
                if (!is_rev) {
                    std::memcpy(qseq_dst + qoff, sp, L);
                    for (uint32_t j = 0; j < L; ++j) qval_dst[qoff + j] = static_cast<uint8_t>(qp[j] + 33u);
                } else {
                    for (uint32_t j = 0; j < L; ++j) {
                        uint8_t c = sp[L - 1 - j];
                        uint8_t rc = (c < 96 && RC_ASCII[c]) ? RC_ASCII[c] : c;
                        qseq_dst[qoff + j] = rc;
                        qval_dst[qoff + j] = static_cast<uint8_t>(qp[L - 1 - j] + 33u);
                    }
                }
                FastqRecordView qv{};
                qv.seq = {qoff, L};
                qv.qual = {valid_qual_bases + qoff, L};
                q_views.push_back(qv);
                qoff += L;
            }
        }

        // 5. Encode DNA (CIGAR-guided Reference Codec OR Ref-Free DnaCodec!) + Qualities + Metadata in parallel!
        std::vector<uint8_t> dna_out, qual_out, qual_alpha;
        uint8_t dna_flags = 0, qual_mode_sym = 0;
        uint8_t qual_codec_kind = 0; // 0=QualCodec, 1=fast0 rANS, 2=PaqQualCodec, 3=raw o1

        auto do_dna = [&]() {
            if (use_ref) {
                RangeEncoder rc(total_bases / 8 + 1024);
                BitModel bm_ref_fast, bm_sage_exact, bm_sage_more[4], bm_match[4];
                Model3 m_sub[4][4];
                Model4 m_ins[256];
                BitModel bm_raw_acgt;
                Model4 m_raw4[256];
                BitTreeModel<4> bt_nib;
                CleanIntCoder ic_mm_gap;

                std::vector<uint32_t> cig_tmp;
                uint16_t mm_pos[16];
                uint8_t mm_qb[16], mm_rb[16], mm_pb[16];

                for (uint32_t i = 0; i < nrecs; ++i) {
                    const auto& r = recs[i];
                    uint32_t L = r.l_seq;
                    if (L == 0) continue;

                    const std::vector<uint8_t>* ctg = (r.refID >= 0 && static_cast<size_t>(r.refID) < id2contig.size())
                        ? id2contig[static_cast<size_t>(r.refID)] : nullptr;
                    bool mapped = ((r.flag & 4u) == 0 && ctg != nullptr && r.n_cigar_op > 0 && r.pos >= 0);

                    // Check if all bases are clean A/C/G/T
                    bool clean_acgt = mapped;
                    if (clean_acgt) {
                        for (uint32_t j = 0; j < L; ++j) {
                            uint8_t nib = (r.seq_ptr[j >> 1] >> ((j & 1u) ? 0 : 4)) & 0xFu;
                            if (nib_to_b2(nib) < 0) { clean_acgt = false; break; }
                        }
                    }

                    bm_ref_fast.encode(rc, clean_acgt ? 1 : 0, 5);
                    if (!clean_acgt) {
                        uint32_t ctx = 0;
                        for (uint32_t j = 0; j < L; ++j) {
                            uint8_t nib = (r.seq_ptr[j >> 1] >> ((j & 1u) ? 0 : 4)) & 0xFu;
                            int b2 = nib_to_b2(nib);
                            if (b2 >= 0) {
                                bm_raw_acgt.encode(rc, 1, 5);
                                m_raw4[ctx & 255u].encode(rc, b2);
                                ctx = (ctx << 2) | static_cast<uint32_t>(b2);
                            } else {
                                bm_raw_acgt.encode(rc, 0, 5);
                                bt_nib.encode(rc, nib, 5);
                            }
                        }
                        continue;
                    }

                    // Walk CIGAR ops deterministically!
                    cig_tmp.resize(r.n_cigar_op);
                    std::memcpy(cig_tmp.data(), r.cigar_ptr, static_cast<size_t>(r.n_cigar_op) * 4u);
                    const uint8_t* rseq = ctg->data();
                    const size_t rsz = ctg->size();

                    // Short-read SAGe fast path (pure M/=/X without S/I, L <= 400, <= 16 mismatches)
                    bool pure_aligned = (L <= 400);
                    if (pure_aligned) {
                        for (uint32_t c : cig_tmp) {
                            uint32_t op = c & 0xFu;
                            if (op == 1 || op == 4) { pure_aligned = false; break; }
                        }
                    }
                    if (pure_aligned) {
                        int nmm = 0;
                        uint32_t qj = 0;
                        int64_t rpos = r.pos;
                        int pb = 0;
                        bool sage_ok = true;
                        for (uint32_t c : cig_tmp) {
                            uint32_t op = c & 0xFu, ol = c >> 4;
                            if (op == 0 || op == 7 || op == 8) {
                                for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj, ++rpos) {
                                    uint8_t nib = (r.seq_ptr[qj >> 1] >> ((qj & 1u) ? 0 : 4)) & 0xFu;
                                    int qb = nib_to_b2(nib);
                                    int rb = (rpos >= 0 && static_cast<size_t>(rpos) < rsz && rseq[rpos] < 4) ? rseq[rpos] : 0;
                                    if (qb != rb) {
                                        if (nmm < 16) {
                                            mm_pos[nmm] = static_cast<uint16_t>(qj);
                                            mm_qb[nmm] = static_cast<uint8_t>(qb);
                                            mm_rb[nmm] = static_cast<uint8_t>(rb);
                                            mm_pb[nmm] = static_cast<uint8_t>(pb);
                                            ++nmm;
                                        } else {
                                            sage_ok = false; break;
                                        }
                                    }
                                    pb = qb;
                                }
                            } else if (op == 2 || op == 3) {
                                rpos += ol;
                            }
                            if (!sage_ok) break;
                        }
                        if (qj != L) sage_ok = false;
                        if (sage_ok && nmm == 0) {
                            bm_sage_exact.encode(rc, 1, 5);
                            continue;
                        }
                        bm_sage_exact.encode(rc, 0, 5);
                        if (sage_ok) {
                            // Signal sparse SAGe mismatch list (1 bit)
                            bm_match[0].encode(rc, 1, 5);
                            uint32_t prev_p = 0;
                            for (int m = 0; m < nmm; ++m) {
                                ic_mm_gap.encode_int(rc, static_cast<uint32_t>(mm_pos[m]) - prev_p);
                                int sym = (mm_qb[m] > mm_rb[m]) ? (mm_qb[m] - 1) : mm_qb[m];
                                m_sub[mm_rb[m]][mm_pb[m]].encode(rc, sym);
                                prev_p = static_cast<uint32_t>(mm_pos[m]) + 1u;
                                bm_sage_more[std::min(m, 3)].encode(rc, (m + 1 < nmm) ? 1 : 0, 5);
                            }
                            continue;
                        }
                        bm_match[0].encode(rc, 0, 5);
                    }

                    // General CIGAR-guided per-base encoding (handles indels, soft-clips, HiFi/ONT long reads!)
                    uint32_t qj = 0;
                    int64_t rpos = r.pos;
                    int pb = 0, streak = 0;
                    uint32_t ictx = 0;
                    for (uint32_t c : cig_tmp) {
                        uint32_t op = c & 0xFu, ol = c >> 4;
                        if (op == 0 || op == 7 || op == 8) {
                            for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj, ++rpos) {
                                uint8_t nib = (r.seq_ptr[qj >> 1] >> ((qj & 1u) ? 0 : 4)) & 0xFu;
                                int qb = nib_to_b2(nib);
                                int rb = (rpos >= 0 && static_cast<size_t>(rpos) < rsz && rseq[rpos] < 4) ? rseq[rpos] : 0;
                                int sbin = (streak == 0) ? 0 : (streak < 4 ? 1 : (streak < 16 ? 2 : 3));
                                if (qb == rb) {
                                    bm_match[sbin].encode(rc, 1, 5);
                                    ++streak;
                                } else {
                                    bm_match[sbin].encode(rc, 0, 5);
                                    int sym = (qb > rb) ? (qb - 1) : qb;
                                    m_sub[rb][pb].encode(rc, sym);
                                    streak = 0;
                                }
                                pb = qb;
                                ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                            }
                        } else if (op == 1 || op == 4) {
                            for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj) {
                                uint8_t nib = (r.seq_ptr[qj >> 1] >> ((qj & 1u) ? 0 : 4)) & 0xFu;
                                int qb = nib_to_b2(nib);
                                m_ins[ictx & 255u].encode(rc, qb);
                                pb = qb;
                                ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                            }
                        } else if (op == 2 || op == 3) {
                            rpos += ol;
                        }
                    }
                    // Safety tail if CIGAR query length < L
                    for (; qj < L; ++qj) {
                        uint8_t nib = (r.seq_ptr[qj >> 1] >> ((qj & 1u) ? 0 : 4)) & 0xFu;
                        int qb = nib_to_b2(nib);
                        m_ins[ictx & 255u].encode(rc, qb);
                        ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                    }
                }
                rc.finish();
                dna_out = std::move(rc.out);
            } else if (fast0) {
                fast_rans::encode_dna_2bit(flat_seq.data(), fq_views, total_bases, dna_out);
            } else {
                DnaCodec dcodec;
                std::vector<uint8_t> mm;
                dcodec.encode_block_streams(dna_out, flat_seq.data(), fq_views, total_bases, dna_flags, mm, fast_mode);
            }
        };

        auto do_qual = [&]() {
            // Prefix has_qual bitmask (1 bit/read)
            RangeEncoder rc_hq(nrecs / 8 + 64);
            BitModel bm_hq;
            for (uint32_t i = 0; i < nrecs; ++i) bm_hq.encode(rc_hq, has_qual_flags[i], 5);
            rc_hq.finish();

            std::vector<uint8_t> qbody;
            if (valid_qual_bases == 0) {
                qual_codec_kind = 0;
            } else if (!all_valid_phred93) {
                qual_codec_kind = 3;
                RangeEncoder rc_q(valid_qual_bases / 2 + 1024);
                std::vector<BitTreeModel<8>> o1(256);
                uint8_t prev = 0;
                for (uint32_t i = 0; i < nrecs; ++i) {
                    if (!has_qual_flags[i]) continue;
                    const auto& r = recs[i];
                    for (uint32_t j = 0; j < r.l_seq; ++j) {
                        o1[prev].encode(rc_q, r.qual_ptr[j], 5);
                        prev = r.qual_ptr[j];
                    }
                }
                rc_q.finish();
                qbody = std::move(rc_q.out);
            } else if (fast0) {
                qual_codec_kind = 1;
                fast_rans::encode_qual_o1(flat_qual_oriented.data(), q_views, valid_qual_bases, qual_alpha, qbody);
            } else if (ultra_mode) {
                qual_codec_kind = 2;
                FastqBlock qblk;
                qblk.records = q_views;
                qblk.total_bases = valid_qual_bases;
                RangeEncoder rc_q(valid_qual_bases / 3 + 4096);
                PaqQualCodec::encode_block(rc_q, flat_qual_oriented.data(), qblk, qual_alpha, qual_mode_sym);
                rc_q.finish();
                qbody = std::move(rc_q.out);
            } else {
                qual_codec_kind = 0;
                QualCodec qcodec;
                std::vector<uint8_t> empty_mm;
                RangeEncoder rc_q(valid_qual_bases / 3 + 4096);
                qcodec.encode_block(rc_q, flat_qual_oriented.data(), q_views, empty_mm, qual_alpha, qual_mode_sym, false);
                rc_q.finish();
                qbody = std::move(rc_q.out);
            }

            uint32_t hq_sz = static_cast<uint32_t>(rc_hq.out.size());
            qual_out.reserve(4 + hq_sz + qbody.size());
            const uint8_t* hp = reinterpret_cast<const uint8_t*>(&hq_sz);
            qual_out.insert(qual_out.end(), hp, hp + 4);
            qual_out.insert(qual_out.end(), rc_hq.out.begin(), rc_hq.out.end());
            qual_out.insert(qual_out.end(), qbody.begin(), qbody.end());
        };

        if (threads >= 2) {
            auto f_q = std::async(std::launch::async, do_qual);
            auto f_meta = std::async(std::launch::async, [&]() {
                do_core();
                do_rnames();
                do_aux();
            });
            do_dna();
            f_meta.get();
            f_q.get();
        } else {
            do_core();
            do_rnames();
            do_aux();
            do_dna();
            do_qual();
        }

        // Serialize blk_type == 6
        // [blk_type=6 (1B)][flags (1B): bit0=use_ref, bit1=fast0, bit2..5=dna_flags, bit6..7=qual_codec_kind]
        // [if use_ref: ref_hash (8B)]
        // [nrecs (4B)][total_bases (8B)][valid_qual_bases (8B)][mode_len (4B)][bam_hdr_raw_len (4B)]
        // [qa_sz (2B)][qual_mode_sym (1B)][qual_alpha[qa_sz]]
        // [hdr_cmp_sz (4B)][core_sz (4B)][rname_sz (4B)][dna_sz (4B)][qual_sz (4B)][aux_sz (4B)]
        // [payloads...]
        out.reserve(80 + qual_alpha.size() + hdr_comp.size() + core_out.size() + rname_out.size() + dna_out.size() + qual_out.size() + aux_out.size());
        auto wr = [&](const void* ptr, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(ptr);
            out.insert(out.end(), b, b + n);
        };
        uint8_t bt = 6;
        uint8_t flags = (use_ref ? 1u : 0u)
                      | (fast0 ? 2u : 0u)
                      | ((dna_flags & 15u) << 2)
                      | ((qual_codec_kind & 3u) << 6);
        wr(&bt, 1); wr(&flags, 1);
        if (use_ref) wr(&ref_hash, 8);
        uint32_t bh_raw32 = static_cast<uint32_t>(bam_hdr_len);
        uint16_t qa_sz = static_cast<uint16_t>(qual_alpha.size());
        wr(&nrecs, 4); wr(&total_bases, 8); wr(&valid_qual_bases, 8); wr(&mode_len, 4); wr(&bh_raw32, 4);
        wr(&qa_sz, 2); wr(&qual_mode_sym, 1);
        out.insert(out.end(), qual_alpha.begin(), qual_alpha.end());

        uint32_t hcs = static_cast<uint32_t>(hdr_comp.size());
        uint32_t cs  = static_cast<uint32_t>(core_out.size());
        uint32_t rns = static_cast<uint32_t>(rname_out.size());
        uint32_t ds  = static_cast<uint32_t>(dna_out.size());
        uint32_t qs  = static_cast<uint32_t>(qual_out.size());
        uint32_t as  = static_cast<uint32_t>(aux_out.size());
        wr(&hcs, 4); wr(&cs, 4); wr(&rns, 4); wr(&ds, 4); wr(&qs, 4); wr(&as, 4);
        out.insert(out.end(), hdr_comp.begin(), hdr_comp.end());
        out.insert(out.end(), core_out.begin(), core_out.end());
        out.insert(out.end(), rname_out.begin(), rname_out.end());
        out.insert(out.end(), dna_out.begin(), dna_out.end());
        out.insert(out.end(), qual_out.begin(), qual_out.end());
        out.insert(out.end(), aux_out.begin(), aux_out.end());
        return true;
    }

    // Peek & decode ONLY the BAM header from block 0 (used to obtain ref_names for multi-block -r decode and slice!)
    static bool extract_bam_header_from_block(const uint8_t* data, size_t size, BamHeaderInfo& out_hdr) {
        if (size < 36 || data[0] != 6) return false;
        const uint8_t* p = data + 1;
        const uint8_t* end = data + size;
        uint8_t flags = *p++;
        bool use_ref = (flags & 1u) != 0;
        if (use_ref) { if (end - p < 8) return false; p += 8; }
        if (end - p < 24) return false;
        uint32_t nrecs = 0, mode_len = 0, bh_raw = 0;
        uint64_t tb = 0, vqb = 0;
        std::memcpy(&nrecs, p, 4); p += 4;
        std::memcpy(&tb, p, 8); p += 8;
        std::memcpy(&vqb, p, 8); p += 8;
        std::memcpy(&mode_len, p, 4); p += 4;
        std::memcpy(&bh_raw, p, 4); p += 4;
        if (end - p < 3) return false;
        uint16_t qa_sz = 0;
        std::memcpy(&qa_sz, p, 2); p += 3;
        if (static_cast<size_t>(end - p) < static_cast<size_t>(qa_sz) + 24u) return false;
        p += qa_sz;
        uint32_t hcs = 0;
        std::memcpy(&hcs, p, 4); p += 24;
        if (bh_raw == 0 || static_cast<size_t>(end - p) < hcs) return false;
        std::vector<uint8_t> raw(bh_raw);
        RangeDecoder rd(p, hcs);
        VcfCodec::decode_o1_bytes(rd, raw.data(), bh_raw);
        size_t consumed = 0;
        return BamHeaderInfo::parse_from_buffer(raw.data(), raw.size(), out_hdr, consumed);
    }

    static bool decompress_block(
        const uint8_t* data, size_t size, int threads,
        const std::vector<std::string>& ref_names,
        const RefContigSet* ref_set,
        RawBuffer& out_buf,
        uint32_t slice_lo = 0, uint32_t slice_hi = UINT32_MAX,
        bool emit_header_even_if_empty_slice = false)
    {
        if (size < 40 || data[0] != 6) return false;
        const uint8_t* p = data + 1;
        const uint8_t* end = data + size;

        uint8_t flags = *p++;
        bool use_ref = (flags & 1u) != 0;
        bool fast0 = (flags & 2u) != 0;
        uint8_t dna_flags = (flags >> 2) & 15u;
        uint8_t qual_codec_kind = (flags >> 6) & 3u;

        uint64_t expected_ref_hash = 0;
        if (use_ref) {
            if (end - p < 8) return false;
            std::memcpy(&expected_ref_hash, p, 8); p += 8;
        }
        if (end - p < 27) return false;
        uint32_t nrecs = 0, mode_len = 0, bh_raw = 0;
        uint64_t total_bases = 0, valid_qual_bases = 0;
        uint16_t qa_sz = 0;
        uint8_t qual_mode_sym = 0;
        std::memcpy(&nrecs, p, 4); p += 4;
        std::memcpy(&total_bases, p, 8); p += 8;
        std::memcpy(&valid_qual_bases, p, 8); p += 8;
        std::memcpy(&mode_len, p, 4); p += 4;
        std::memcpy(&bh_raw, p, 4); p += 4;
        std::memcpy(&qa_sz, p, 2); p += 2;
        qual_mode_sym = *p++;

        if (static_cast<size_t>(end - p) < static_cast<size_t>(qa_sz) + 24u) return false;
        std::vector<uint8_t> qual_alpha(p, p + qa_sz);
        p += qa_sz;

        uint32_t hcs = 0, cs = 0, rns = 0, ds = 0, qs = 0, as = 0;
        std::memcpy(&hcs, p, 4); p += 4;
        std::memcpy(&cs,  p, 4); p += 4;
        std::memcpy(&rns, p, 4); p += 4;
        std::memcpy(&ds,  p, 4); p += 4;
        std::memcpy(&qs,  p, 4); p += 4;
        std::memcpy(&as,  p, 4); p += 4;

        if (static_cast<size_t>(end - p) < uint64_t(hcs) + cs + rns + ds + qs + as) return false;
        const uint8_t* h_ptr  = p; p += hcs;
        const uint8_t* c_ptr  = p; p += cs;
        const uint8_t* rn_ptr = p; p += rns;
        const uint8_t* d_ptr  = p; p += ds;
        const uint8_t* q_ptr  = p; p += qs;
        const uint8_t* a_ptr  = p; p += as;

        std::vector<uint8_t> out;
        if (bh_raw > 0) {
            out.resize(bh_raw);
            RangeDecoder rd_bh(h_ptr, hcs);
            VcfCodec::decode_o1_bytes(rd_bh, out.data(), bh_raw);
        }

        uint32_t r_lo = std::min(slice_lo, nrecs);
        uint32_t r_hi = std::min(slice_hi, nrecs);
        if (r_lo >= r_hi) {
            if (!emit_header_even_if_empty_slice && bh_raw == 0) out.clear();
            out_buf.alloc_uninit(out.size());
            if (!out.empty()) std::memcpy(out_buf.data(), out.data(), out.size());
            return true;
        }

        // Resolve ref contigs if use_ref
        std::vector<const std::vector<uint8_t>*> id2contig;
        if (use_ref) {
            if (!ref_set || !ref_set->loaded) {
                std::cerr << "Error: BAM archive was compressed with -r reference FASTA; pass the same -r <ref.fa> to decompress\n";
                return false;
            }
            if (ref_set->hash_matched_contigs(ref_names) != expected_ref_hash) {
                std::cerr << "Error: BAM reference FASTA checksum mismatch! Pass the exact same -r <ref.fa> used for compression\n";
                return false;
            }
            id2contig.resize(ref_names.size(), nullptr);
            for (size_t i = 0; i < ref_names.size(); ++i) {
                auto it = ref_set->contigs.find(ref_names[i]);
                if (it != ref_set->contigs.end()) id2contig[i] = &it->second;
            }
        }

        // 1. Decode core metadata
        struct DecCore {
            int32_t refID, pos;
            uint8_t mapq;
            uint16_t bin, n_cigar_op, flag;
            uint32_t l_seq;
            int32_t next_refID, next_pos, tlen;
            uint32_t cig_off;
        };
        std::vector<DecCore> cores(nrecs);
        std::vector<uint32_t> all_cigars;
        std::vector<uint32_t> lengths(nrecs);
        all_cigars.reserve(nrecs * 2);

        {
            RangeDecoder rd(c_ptr, cs);
            HeaderCodecState lstate;
            lstate.mode_len = mode_len;
            lstate.prev_len = mode_len;

            BitModel bm_ref_same, bm_bin_ok, bm_mapq_same, bm_nref_same, bm_nref_neg1, bm_tlen_zero, bm_cig_zero, bm_cig_fullm;
            CleanIntCoder ic_ref_d, ic_pos_d, ic_flag_mtf, ic_nref_d, ic_npos_d, ic_tlen_d, ic_ncig, ic_clen_m, ic_clen_other;
            BitTreeModel<8> bt_mapq[2][8];
            BitTreeModel<4> bt_cop[10];
            BitModel bm_flag_new;

            std::vector<uint16_t> flag_mtf;
            int32_t prev_ref = 0, prev_pos = 0;
            uint8_t prev_mapq = 60;

            for (uint32_t i = 0; i < nrecs; ++i) {
                auto& dc = cores[i];
                dc.l_seq = lstate.decode_length(rd);
                lengths[i] = dc.l_seq;

                if (i > 0 && bm_ref_same.decode(rd, 5)) {
                    dc.refID = prev_ref;
                } else {
                    uint64_t zz = ic_ref_d.decode_int(rd);
                    int64_t dr = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                    dc.refID = static_cast<int32_t>(static_cast<int64_t>(prev_ref) + dr);
                    prev_ref = dc.refID;
                    prev_pos = 0;
                }
                {
                    uint64_t zzp = ic_pos_d.decode_int(rd);
                    int64_t dp = (zzp & 1) ? -static_cast<int64_t>((zzp + 1) >> 1) : static_cast<int64_t>(zzp >> 1);
                    dc.pos = static_cast<int32_t>(static_cast<int64_t>(prev_pos) + dp);
                    prev_pos = dc.pos;
                }
                if (bm_flag_new.decode(rd, 5) == 0) {
                    uint32_t fpos = static_cast<uint32_t>(ic_flag_mtf.decode_int(rd));
                    if (fpos >= flag_mtf.size()) return false;
                    uint16_t fv = flag_mtf[fpos];
                    if (fpos > 0) {
                        std::memmove(flag_mtf.data() + 1, flag_mtf.data(), fpos * sizeof(uint16_t));
                        flag_mtf[0] = fv;
                    }
                    dc.flag = fv;
                } else {
                    uint16_t fv = 0;
                    for (int b = 15; b >= 0; --b) fv = static_cast<uint16_t>((fv << 1) | rd.decode_bit(2048));
                    flag_mtf.insert(flag_mtf.begin(), fv);
                    dc.flag = fv;
                }
                if (bm_mapq_same.decode(rd, 5)) {
                    dc.mapq = prev_mapq;
                } else {
                    int unm = (dc.flag & 4u) ? 1 : 0;
                    int pbin = std::min<int>(7, prev_mapq >> 3);
                    dc.mapq = static_cast<uint8_t>(bt_mapq[unm][pbin].decode(rd, 5));
                    prev_mapq = dc.mapq;
                }

                dc.cig_off = static_cast<uint32_t>(all_cigars.size());
                if (bm_cig_zero.decode(rd, 5)) {
                    dc.n_cigar_op = 0;
                } else if (bm_cig_fullm.decode(rd, 5)) {
                    dc.n_cigar_op = 1;
                    all_cigars.push_back(dc.l_seq << 4);
                } else {
                    dc.n_cigar_op = static_cast<uint16_t>(ic_ncig.decode_int(rd));
                    uint32_t prev_op = 9;
                    for (uint16_t ci = 0; ci < dc.n_cigar_op; ++ci) {
                        uint32_t op = static_cast<uint32_t>(bt_cop[std::min<uint32_t>(prev_op, 9u)].decode(rd, 5));
                        uint32_t ol = static_cast<uint32_t>((op == 0) ? ic_clen_m.decode_int(rd) : ic_clen_other.decode_int(rd));
                        all_cigars.push_back((ol << 4) | op);
                        prev_op = op;
                    }
                }

                int32_t rlen = ((dc.flag & 4u) == 0 && dc.n_cigar_op > 0) ? cigar_ref_len(all_cigars.data() + dc.cig_off, dc.n_cigar_op) : 1;
                if (rlen <= 0) rlen = 1;
                if (bm_bin_ok.decode(rd, 5)) {
                    dc.bin = reg2bin(dc.pos, dc.pos + rlen);
                } else {
                    uint16_t bv = 0;
                    for (int b = 15; b >= 0; --b) bv = static_cast<uint16_t>((bv << 1) | rd.decode_bit(2048));
                    dc.bin = bv;
                }

                if (bm_nref_same.decode(rd, 5)) {
                    dc.next_refID = dc.refID;
                } else if (bm_nref_neg1.decode(rd, 5)) {
                    dc.next_refID = -1;
                } else {
                    uint64_t zz = ic_nref_d.decode_int(rd);
                    int64_t dnr = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                    dc.next_refID = static_cast<int32_t>(static_cast<int64_t>(dc.refID) + dnr);
                }
                {
                    uint64_t znp = ic_npos_d.decode_int(rd);
                    int64_t dnp = (znp & 1) ? -static_cast<int64_t>((znp + 1) >> 1) : static_cast<int64_t>(znp >> 1);
                    dc.next_pos = (dc.next_refID == dc.refID)
                        ? static_cast<int32_t>(static_cast<int64_t>(dc.pos) + dnp)
                        : static_cast<int32_t>(dnp);
                }
                if (bm_tlen_zero.decode(rd, 5)) {
                    dc.tlen = 0;
                } else {
                    int64_t pred = 0;
                    if (dc.next_refID == dc.refID && dc.next_pos >= 0 && dc.pos >= 0) {
                        pred = (dc.next_pos >= dc.pos)
                            ? (static_cast<int64_t>(dc.next_pos) - static_cast<int64_t>(dc.pos) + static_cast<int64_t>(dc.l_seq))
                            : -(static_cast<int64_t>(dc.pos) - static_cast<int64_t>(dc.next_pos) + static_cast<int64_t>(dc.l_seq));
                    }
                    uint64_t zt = ic_tlen_d.decode_int(rd);
                    int64_t dt = (zt & 1) ? -static_cast<int64_t>((zt + 1) >> 1) : static_cast<int64_t>(zt >> 1);
                    dc.tlen = static_cast<int32_t>(pred + dt);
                }
            }
        }

        // 2. Decode Read Names, Aux Tags, DNA, and Qualities
        std::vector<uint8_t> rname_buf;
        std::vector<uint64_t> rname_off;
        auto dec_rnames = [&]() {
            rname_buf.reserve(static_cast<size_t>(nrecs) * 32);
            rname_off.reserve(static_cast<size_t>(nrecs) + 1);
            RangeDecoder rd(rn_ptr, rns);
            HeaderCodecState hstate;
            BitModel bm_has_nul;
            for (uint32_t i = 0; i < nrecs; ++i) {
                rname_off.push_back(rname_buf.size());
                bool has_nul = bm_has_nul.decode(rd, 5) != 0;
                hstate.decode_header(rd, rname_buf, lengths[i]);
                if (has_nul) rname_buf.push_back(0);
            }
            rname_off.push_back(rname_buf.size());
        };

        std::vector<uint8_t> aux_buf;
        std::vector<uint64_t> aux_off;
        std::atomic<bool> aux_ok{true};
        auto dec_aux = [&]() {
            RangeDecoder rd(a_ptr, as);
            VcfCodec::DictDecoder d_schema;
            BitModel bm_has_aux, bm_aux_parsed;
            CleanIntCoder ic_raw_len;
            std::vector<BitTreeModel<8>> o1_raw(256);

            struct RecAuxMeta {
                uint8_t kind = 0; // 0=none, 1=parsed, 2=raw
                std::string schema;
                std::vector<uint8_t> raw;
            };
            std::vector<RecAuxMeta> rmeta(nrecs);
            for (uint32_t i = 0; i < nrecs; ++i) {
                if (!bm_has_aux.decode(rd, 5)) continue;
                if (bm_aux_parsed.decode(rd, 5)) {
                    rmeta[i].kind = 1;
                    rmeta[i].schema = d_schema.decode(rd);
                } else {
                    rmeta[i].kind = 2;
                    uint64_t rl = ic_raw_len.decode_int(rd);
                    rmeta[i].raw.resize(static_cast<size_t>(rl));
                    uint8_t prev = 0;
                    for (size_t j = 0; j < rl; ++j) {
                        uint8_t b = static_cast<uint8_t>(o1_raw[prev].decode(rd, 5));
                        rmeta[i].raw[j] = b;
                        prev = b;
                    }
                }
            }

            CleanIntCoder ic_meta;
            uint64_t ncols = ic_meta.decode_int(rd);
            std::unordered_map<uint32_t, uint32_t> key2col;
            std::vector<std::vector<std::vector<uint8_t>>> cols(static_cast<size_t>(ncols));
            std::vector<size_t> col_cur(static_cast<size_t>(ncols), 0);

            for (size_t ci = 0; ci < ncols; ++ci) {
                uint8_t t0 = static_cast<uint8_t>(rd.get_freq(256)); rd.update_freq(t0, 1);
                uint8_t t1 = static_cast<uint8_t>(rd.get_freq(256)); rd.update_freq(t1, 1);
                uint8_t vt = static_cast<uint8_t>(rd.get_freq(256)); rd.update_freq(vt, 1);
                uint32_t k32 = (uint32_t(t0) << 16) | (uint32_t(t1) << 8) | uint32_t(vt);
                key2col.emplace(k32, static_cast<uint32_t>(ci));
                uint64_t nitems = ic_meta.decode_int(rd);
                cols[ci].resize(static_cast<size_t>(nitems));

                if (vt == 'A') {
                    BitTreeModel<8> bt_a;
                    for (size_t j = 0; j < nitems; ++j) cols[ci][j] = {static_cast<uint8_t>(bt_a.decode(rd, 5))};
                } else if (vt == 'c' || vt == 'C' || vt == 's' || vt == 'S' || vt == 'i' || vt == 'I') {
                    CleanIntCoder ic_v;
                    int64_t prev_v = 0;
                    for (size_t j = 0; j < nitems; ++j) {
                        uint64_t zz = ic_v.decode_int(rd);
                        int64_t d = (zz & 1) ? -static_cast<int64_t>((zz + 1) >> 1) : static_cast<int64_t>(zz >> 1);
                        prev_v += d;
                        if (vt == 'c') { int8_t x = static_cast<int8_t>(prev_v); cols[ci][j].assign(reinterpret_cast<uint8_t*>(&x), reinterpret_cast<uint8_t*>(&x) + 1); }
                        else if (vt == 'C') { uint8_t x = static_cast<uint8_t>(prev_v); cols[ci][j] = {x}; }
                        else if (vt == 's') { int16_t x = static_cast<int16_t>(prev_v); cols[ci][j].assign(reinterpret_cast<uint8_t*>(&x), reinterpret_cast<uint8_t*>(&x) + 2); }
                        else if (vt == 'S') { uint16_t x = static_cast<uint16_t>(prev_v); cols[ci][j].assign(reinterpret_cast<uint8_t*>(&x), reinterpret_cast<uint8_t*>(&x) + 2); }
                        else if (vt == 'i') { int32_t x = static_cast<int32_t>(prev_v); cols[ci][j].assign(reinterpret_cast<uint8_t*>(&x), reinterpret_cast<uint8_t*>(&x) + 4); }
                        else { uint32_t x = static_cast<uint32_t>(prev_v); cols[ci][j].assign(reinterpret_cast<uint8_t*>(&x), reinterpret_cast<uint8_t*>(&x) + 4); }
                    }
                } else if (vt == 'Z' || vt == 'H') {
                    VcfCodec::DictDecoder dd;
                    for (size_t j = 0; j < nitems; ++j) {
                        std::string s = dd.decode(rd);
                        cols[ci][j].assign(reinterpret_cast<const uint8_t*>(s.data()), reinterpret_cast<const uint8_t*>(s.data() + s.size()));
                        cols[ci][j].push_back(0);
                    }
                } else {
                    CleanIntCoder ic_bl;
                    std::vector<BitTreeModel<8>> o1(256);
                    for (size_t j = 0; j < nitems; ++j) {
                        uint64_t vl = (vt == 'B') ? ic_bl.decode_int(rd) : 4u;
                        cols[ci][j].resize(static_cast<size_t>(vl));
                        uint8_t prev = 0;
                        for (size_t k = 0; k < vl; ++k) {
                            uint8_t b = static_cast<uint8_t>(o1[prev].decode(rd, 5));
                            cols[ci][j][k] = b;
                            prev = b;
                        }
                    }
                }
            }

            aux_off.reserve(static_cast<size_t>(nrecs) + 1);
            for (uint32_t i = 0; i < nrecs; ++i) {
                aux_off.push_back(aux_buf.size());
                if (rmeta[i].kind == 2) {
                    aux_buf.insert(aux_buf.end(), rmeta[i].raw.begin(), rmeta[i].raw.end());
                } else if (rmeta[i].kind == 1) {
                    const std::string& sc = rmeta[i].schema;
                    for (size_t k = 0; k + 3 <= sc.size(); k += 3) {
                        uint8_t t0 = static_cast<uint8_t>(sc[k]), t1 = static_cast<uint8_t>(sc[k + 1]), vt = static_cast<uint8_t>(sc[k + 2]);
                        uint32_t k32 = (uint32_t(t0) << 16) | (uint32_t(t1) << 8) | uint32_t(vt);
                        auto it = key2col.find(k32);
                        if (it == key2col.end()) { aux_ok = false; return; }
                        uint32_t cid = it->second;
                        if (col_cur[cid] >= cols[cid].size()) { aux_ok = false; return; }
                        aux_buf.push_back(t0); aux_buf.push_back(t1); aux_buf.push_back(vt);
                        const auto& item = cols[cid][col_cur[cid]++];
                        aux_buf.insert(aux_buf.end(), item.begin(), item.end());
                    }
                }
            }
            aux_off.push_back(aux_buf.size());
        };

        // Decode DNA -> ASCII flat_seq
        std::vector<uint8_t> flat_seq(total_bases);
        std::atomic<bool> dna_ok{true};
        auto dec_dna = [&]() {
            if (total_bases == 0) return;
            if (use_ref) {
                RangeDecoder rd(d_ptr, ds);
                BitModel bm_ref_fast, bm_sage_exact, bm_sage_more[4], bm_match[4];
                Model3 m_sub[4][4];
                Model4 m_ins[256];
                BitModel bm_raw_acgt;
                Model4 m_raw4[256];
                BitTreeModel<4> bt_nib;
                CleanIntCoder ic_mm_gap;

                uint64_t boff = 0;
                for (uint32_t i = 0; i < nrecs; ++i) {
                    const auto& dc = cores[i];
                    uint32_t L = dc.l_seq;
                    if (L == 0) continue;
                    uint8_t* dst = flat_seq.data() + boff;
                    boff += L;

                    if (!bm_ref_fast.decode(rd, 5)) {
                        uint32_t ctx = 0;
                        for (uint32_t j = 0; j < L; ++j) {
                            if (bm_raw_acgt.decode(rd, 5)) {
                                int b2 = m_raw4[ctx & 255u].decode(rd);
                                ctx = (ctx << 2) | static_cast<uint32_t>(b2);
                                dst[j] = static_cast<uint8_t>(BAM_NIB_TO_CHAR[b2_to_nib(b2)]);
                            } else {
                                uint8_t nib = static_cast<uint8_t>(bt_nib.decode(rd, 5));
                                dst[j] = static_cast<uint8_t>(BAM_NIB_TO_CHAR[nib & 15u]);
                            }
                        }
                        continue;
                    }

                    const std::vector<uint8_t>* ctg = id2contig[static_cast<size_t>(dc.refID)];
                    const uint8_t* rseq = ctg->data();
                    const size_t rsz = ctg->size();
                    const uint32_t* cig = all_cigars.data() + dc.cig_off;

                    bool pure_aligned = (L <= 400);
                    if (pure_aligned) {
                        for (uint16_t ci = 0; ci < dc.n_cigar_op; ++ci) {
                            uint32_t op = cig[ci] & 0xFu;
                            if (op == 1 || op == 4) { pure_aligned = false; break; }
                        }
                    }

                    static constexpr uint8_t B2C[4] = {'A', 'C', 'G', 'T'};
                    if (pure_aligned) {
                        // Fill reference bases along CIGAR
                        uint8_t rb_arr[400];
                        uint32_t qj = 0;
                        int64_t rpos = dc.pos;
                        for (uint16_t ci = 0; ci < dc.n_cigar_op; ++ci) {
                            uint32_t op = cig[ci] & 0xFu, ol = cig[ci] >> 4;
                            if (op == 0 || op == 7 || op == 8) {
                                for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj, ++rpos) {
                                    uint8_t rb = (rpos >= 0 && static_cast<size_t>(rpos) < rsz && rseq[rpos] < 4) ? rseq[rpos] : 0;
                                    rb_arr[qj] = rb;
                                    dst[qj] = B2C[rb];
                                }
                            } else if (op == 2 || op == 3) {
                                rpos += ol;
                            }
                        }
                        if (bm_sage_exact.decode(rd, 5)) continue;
                        if (bm_match[0].decode(rd, 5)) {
                            uint32_t prev_p = 0;
                            int m = 0;
                            while (true) {
                                uint32_t gap = static_cast<uint32_t>(ic_mm_gap.decode_int(rd));
                                uint32_t pos = prev_p + gap;
                                if (pos >= L) { dna_ok = false; return; }
                                int rb = rb_arr[pos];
                                int pb = (pos == 0) ? 0 : nib_to_b2(CHAR_TO_NIB[dst[pos - 1]]);
                                if (pb < 0) pb = 0;
                                int sym = m_sub[rb][pb].decode(rd);
                                int qb = (sym >= rb) ? (sym + 1) : sym;
                                dst[pos] = B2C[qb & 3];
                                prev_p = pos + 1u;
                                if (!bm_sage_more[std::min(m, 3)].decode(rd, 5)) break;
                                ++m;
                            }
                            continue;
                        }
                    }

                    uint32_t qj = 0;
                    int64_t rpos = dc.pos;
                    int pb = 0, streak = 0;
                    uint32_t ictx = 0;
                    for (uint16_t ci = 0; ci < dc.n_cigar_op; ++ci) {
                        uint32_t op = cig[ci] & 0xFu, ol = cig[ci] >> 4;
                        if (op == 0 || op == 7 || op == 8) {
                            for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj, ++rpos) {
                                int rb = (rpos >= 0 && static_cast<size_t>(rpos) < rsz && rseq[rpos] < 4) ? rseq[rpos] : 0;
                                int sbin = (streak == 0) ? 0 : (streak < 4 ? 1 : (streak < 16 ? 2 : 3));
                                int qb = rb;
                                if (bm_match[sbin].decode(rd, 5)) {
                                    ++streak;
                                } else {
                                    int sym = m_sub[rb][pb].decode(rd);
                                    qb = (sym >= rb) ? (sym + 1) : sym;
                                    streak = 0;
                                }
                                dst[qj] = B2C[qb & 3];
                                pb = qb;
                                ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                            }
                        } else if (op == 1 || op == 4) {
                            for (uint32_t k = 0; k < ol && qj < L; ++k, ++qj) {
                                int qb = m_ins[ictx & 255u].decode(rd);
                                dst[qj] = B2C[qb & 3];
                                pb = qb;
                                ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                            }
                        } else if (op == 2 || op == 3) {
                            rpos += ol;
                        }
                    }
                    for (; qj < L; ++qj) {
                        int qb = m_ins[ictx & 255u].decode(rd);
                        dst[qj] = B2C[qb & 3];
                        ictx = (ictx << 2) | static_cast<uint32_t>(qb);
                    }
                }
            } else if (fast0) {
                if (!fast_rans::decode_dna_2bit(d_ptr, ds, total_bases, flat_seq.data())) dna_ok = false;
            } else {
                DnaCodec dcodec;
                std::vector<uint8_t> mm;
                if (!dcodec.decode_block_streams(d_ptr, ds, lengths, total_bases, dna_flags, flat_seq, mm, nullptr)) dna_ok = false;
            }
        };

        // Run DNA + read names + aux in parallel first (QualCodec uses decoded oriented DNA!)
        if (threads >= 2) {
            auto f_ma = std::async(std::launch::async, [&]() {
                dec_rnames();
                dec_aux();
            });
            dec_dna();
            f_ma.get();
        } else {
            dec_dna();
            dec_rnames();
            dec_aux();
        }
        if (!dna_ok || !aux_ok) return false;

        // 3. Decode Qualities
        if (qs < 4) return false;
        uint32_t hq_sz = read_u32_unaligned(q_ptr);
        if (4u + hq_sz > qs) return false;
        std::vector<uint8_t> has_qual_flags(nrecs, 0);
        {
            RangeDecoder rd_hq(q_ptr + 4, hq_sz);
            BitModel bm_hq;
            for (uint32_t i = 0; i < nrecs; ++i) has_qual_flags[i] = static_cast<uint8_t>(bm_hq.decode(rd_hq, 5));
        }

        const uint8_t* qbody_ptr = q_ptr + 4 + hq_sz;
        size_t qbody_sz = qs - 4u - hq_sz;
        std::vector<uint8_t> decoded_quals(valid_qual_bases);

        if (valid_qual_bases > 0) {
            if (qual_codec_kind == 3) {
                RangeDecoder rd_q(qbody_ptr, qbody_sz);
                std::vector<BitTreeModel<8>> o1(256);
                uint8_t prev = 0;
                for (uint64_t j = 0; j < valid_qual_bases; ++j) {
                    uint8_t b = static_cast<uint8_t>(o1[prev].decode(rd_q, 5));
                    decoded_quals[j] = b;
                    prev = b;
                }
            } else if (qual_codec_kind == 1) {
                if (!fast_rans::decode_qual_o1(qbody_ptr, qbody_sz, qual_alpha, valid_qual_bases, decoded_quals.data())) return false;
            } else {
                // Build oriented valid-qual DNA sequence buffer for QualCodec / PaqQualCodec!
                std::vector<uint32_t> q_lens;
                std::vector<uint8_t> q_seqs(valid_qual_bases);
                q_lens.reserve(nrecs);
                static constexpr uint8_t RC_ASCII[256] = {
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,'T',0,'G',0,0,0,'C',0,0,0,0,0,0,'N',0, 0,0,0,0,'A',0,0,0,0,0,0,0,0,0,0,0
                };
                uint64_t soff = 0, qoff = 0;
                for (uint32_t i = 0; i < nrecs; ++i) {
                    uint32_t L = lengths[i];
                    if (has_qual_flags[i]) {
                        q_lens.push_back(L);
                        const uint8_t* sp = flat_seq.data() + soff;
                        if ((cores[i].flag & 16u) == 0) {
                            std::memcpy(q_seqs.data() + qoff, sp, L);
                        } else {
                            for (uint32_t j = 0; j < L; ++j) {
                                uint8_t c = sp[L - 1 - j];
                                q_seqs[qoff + j] = (c < 96 && RC_ASCII[c]) ? RC_ASCII[c] : c;
                            }
                        }
                        qoff += L;
                    }
                    soff += L;
                }
                RangeDecoder rd_q(qbody_ptr, qbody_sz);
                if (qual_codec_kind == 2) {
                    PaqQualCodec::decode_block(rd_q, q_lens, q_seqs.data(), qual_alpha, decoded_quals, nullptr);
                } else {
                    QualCodec qcodec;
                    std::vector<uint8_t> empty_mm;
                    qcodec.decode_block(rd_q, q_lens, q_seqs, empty_mm, qual_alpha, qual_mode_sym, decoded_quals, nullptr, false, nullptr);
                }
            }
        }

        // 4. Reassemble exact raw BAM records for [r_lo, r_hi)!
        uint64_t soff = 0, qoff = 0;
        for (uint32_t i = 0; i < r_lo; ++i) {
            soff += lengths[i];
            if (has_qual_flags[i]) qoff += lengths[i];
        }
        out.reserve(out.size() + static_cast<size_t>(total_bases) * 2 + static_cast<size_t>(r_hi - r_lo) * 64);

        auto app = [&](const void* ptr, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(ptr);
            out.insert(out.end(), b, b + n);
        };

        for (uint32_t i = r_lo; i < r_hi; ++i) {
            const auto& dc = cores[i];
            uint32_t L = dc.l_seq;
            uint32_t rnl = static_cast<uint32_t>(rname_off[i + 1] - rname_off[i]);
            uint32_t al  = static_cast<uint32_t>(aux_off[i + 1] - aux_off[i]);
            uint32_t seq_bytes = (L + 1u) >> 1;
            uint32_t bsz = 32u + rnl + static_cast<uint32_t>(dc.n_cigar_op) * 4u + seq_bytes + L + al;

            app(&bsz, 4);
            app(&dc.refID, 4);
            app(&dc.pos, 4);
            uint8_t l_rn8 = static_cast<uint8_t>(rnl);
            app(&l_rn8, 1);
            app(&dc.mapq, 1);
            app(&dc.bin, 2);
            app(&dc.n_cigar_op, 2);
            app(&dc.flag, 2);
            app(&dc.l_seq, 4);
            app(&dc.next_refID, 4);
            app(&dc.next_pos, 4);
            app(&dc.tlen, 4);

            if (rnl > 0) app(rname_buf.data() + rname_off[i], rnl);
            if (dc.n_cigar_op > 0) app(all_cigars.data() + dc.cig_off, static_cast<size_t>(dc.n_cigar_op) * 4u);

            // Pack ASCII sequence into 4-bit BAM nibbles
            size_t sp_out = out.size();
            out.resize(sp_out + seq_bytes, 0);
            const uint8_t* sp = flat_seq.data() + soff;
            uint8_t* ndst = out.data() + sp_out;
            uint32_t j = 0;
            for (; j + 1 < L; j += 2) {
                ndst[j >> 1] = static_cast<uint8_t>((CHAR_TO_NIB[sp[j]] << 4) | CHAR_TO_NIB[sp[j + 1]]);
            }
            if (j < L) {
                ndst[j >> 1] = static_cast<uint8_t>(CHAR_TO_NIB[sp[j]] << 4);
            }
            soff += L;

            // Un-orient & un-shift qualities (or emit 0xFF if missing)
            size_t qp_out = out.size();
            out.resize(qp_out + L);
            uint8_t* qdst = out.data() + qp_out;
            if (!has_qual_flags[i]) {
                if (L > 0) std::memset(qdst, 0xFF, L);
            } else {
                const uint8_t* qp = decoded_quals.data() + qoff;
                if (qual_codec_kind == 3) {
                    if (L > 0) std::memcpy(qdst, qp, L);
                } else if ((dc.flag & 16u) == 0) {
                    for (uint32_t k = 0; k < L; ++k) qdst[k] = static_cast<uint8_t>(qp[k] - 33u);
                } else {
                    for (uint32_t k = 0; k < L; ++k) qdst[k] = static_cast<uint8_t>(qp[L - 1 - k] - 33u);
                }
                qoff += L;
            }

            if (al > 0) app(aux_buf.data() + aux_off[i], al);
        }

        out_buf.alloc_uninit(out.size());
        if (!out.empty()) std::memcpy(out_buf.data(), out.data(), out.size());
        return true;
    }
};

} // namespace helixz
