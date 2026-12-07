#include "../include/helixz.h"
#include "helixz_core.hpp"

#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <memory>

using namespace helixz;

static constexpr size_t LIB_DEFAULT_BLOCK_SIZE = 64 * 1024 * 1024;

static int resolve_threads(int threads) {
    if (threads > 0) return threads;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    return hw > 0 ? hw : 1;
}

extern "C" {

const char* helixz_version(void) {
    return HELIXZ_VERSION_STRING;
}

void helixz_free(void* ptr) {
    std::free(ptr);
}

int helixz_get_archive_info(
    const uint8_t* src, size_t src_len,
    helixz_archive_info_t* info_out)
{
    if (!src || !info_out || src_len < 8) return HELIXZ_ERR_INVALID_ARG;
    if (std::memcmp(src, ARCHIVE_MAGIC, 4) != 0) return HELIXZ_ERR_CORRUPT;

    ArchiveFooter footer = ArchiveFooter::parse_from_buffer(src, src_len);
    if (!footer.valid) return HELIXZ_ERR_CORRUPT;

    std::memset(info_out, 0, sizeof(*info_out));
    info_out->comp_bytes = src_len;
    info_out->num_blocks = static_cast<uint32_t>(footer.blocks.size());
    info_out->flags = footer.flags;
    if (footer.has_sha256_raw()) std::memcpy(info_out->sha256_raw, footer.sha256_raw, 32);
    if (footer.has_sha256_comp()) std::memcpy(info_out->sha256_comp, footer.sha256_comp, 32);
    for (const auto& e : footer.blocks) {
        info_out->raw_bytes += e.raw_bytes;
        info_out->num_reads += e.num_reads;
        info_out->total_bases += e.total_bases;
    }
    return HELIXZ_OK;
}

int helixz_compress_buffer(
    const uint8_t* src, size_t src_len,
    uint8_t** dst_out, size_t* dst_len_out,
    int level, int threads)
{
    if (!dst_out || !dst_len_out || (src_len > 0 && !src)) return HELIXZ_ERR_INVALID_ARG;
    if (level < 0 || level > 3) return HELIXZ_ERR_INVALID_ARG;
    *dst_out = nullptr;
    *dst_len_out = 0;

    int nthr = resolve_threads(threads);
    std::vector<std::pair<size_t, size_t>> slices;
    if (src_len == 0) {
        slices.emplace_back(0, 0);
    } else if (src_len <= LIB_DEFAULT_BLOCK_SIZE) {
        slices.emplace_back(0, src_len);
    } else {
        size_t pos = 0;
        while (pos < src_len) {
            size_t end_pos = find_fastq_split_boundary(src, src_len, pos, LIB_DEFAULT_BLOCK_SIZE);
            slices.emplace_back(pos, end_pos - pos);
            pos = end_pos;
        }
    }

    std::vector<uint8_t> out;
    out.reserve(src_len / 3 + 1024);
    uint32_t nblocks = static_cast<uint32_t>(slices.size());
    out.insert(out.end(), ARCHIVE_MAGIC, ARCHIVE_MAGIC + 4);
    write_pod(out, nblocks);

    ArchiveFooter footer;
    if (level == 0) footer.flags |= FFLAG_FAST0;
    Sha256 sha_comp;

    auto ws = std::make_unique<WorkerScratch>();
    for (const auto& sl : slices) {
        BlockStats st{};
        auto cb = compress_block(
            sl.second ? (src + sl.first) : nullptr, sl.second, nthr, level,
            nullptr, 0, nullptr, QualLossyMode::LOSSLESS, false, false, st, *ws);
        uint32_t bsz = static_cast<uint32_t>(cb.size());
        uint64_t comp_off = out.size() + 4;
        write_pod(out, bsz);
        out.insert(out.end(), cb.begin(), cb.end());
        sha_comp.update(&bsz, sizeof(bsz));
        sha_comp.update(cb.data(), bsz);

        FooterBlockEntry fe;
        fe.comp_off = comp_off;
        fe.comp_sz = bsz;
        fe.crc32_raw = st.crc32_raw;
        fe.raw_bytes = st.raw_bytes;
        fe.num_reads = st.num_reads;
        fe.total_bases = st.total_bases;
        footer.blocks.push_back(fe);
    }

    footer.flags |= FFLAG_HAS_SHA256_RAW;
    Sha256::hash_buf(src, src_len, footer.sha256_raw);
    footer.finalize_archive_sha256(sha_comp);

    std::vector<uint8_t> fbytes;
    footer.serialize_to(fbytes);
    out.insert(out.end(), fbytes.begin(), fbytes.end());

    uint8_t* ret = static_cast<uint8_t*>(std::malloc(out.size() ? out.size() : 1));
    if (!ret) return HELIXZ_ERR_NOMEM;
    if (!out.empty()) std::memcpy(ret, out.data(), out.size());
    *dst_out = ret;
    *dst_len_out = out.size();
    return HELIXZ_OK;
}

static int decompress_or_slice_impl(
    const uint8_t* src, size_t src_len,
    bool slice_active, uint64_t slice_start, uint64_t slice_end,
    bool discard_out,
    uint8_t** dst_out, size_t* dst_len_out,
    int threads)
{
    if (!src || src_len < 8) return HELIXZ_ERR_INVALID_ARG;
    if (!discard_out && (!dst_out || !dst_len_out)) return HELIXZ_ERR_INVALID_ARG;
    if (std::memcmp(src, ARCHIVE_MAGIC, 4) != 0) return HELIXZ_ERR_CORRUPT;
    if (!discard_out) {
        *dst_out = nullptr;
        *dst_len_out = 0;
    }

    int nthr = resolve_threads(threads);
    ArchiveFooter footer = ArchiveFooter::parse_from_buffer(src, src_len);

    // Whole-archive cryptographic check before decompressing (when not slicing)
    if (!slice_active && footer.valid && footer.has_sha256_comp()) {
        if (!footer.verify_archive_sha256_buffer(src, src_len)) return HELIXZ_ERR_SHA256;
    }

    struct Blk { size_t off; uint32_t sz; uint64_t read_off; uint32_t crc; uint32_t llo; uint32_t lhi; };
    std::vector<Blk> blks;
    if (footer.valid) {
        uint64_t cum = 0;
        for (const auto& fe : footer.blocks) {
            if (fe.comp_off + fe.comp_sz > src_len) return HELIXZ_ERR_CORRUPT;
            uint64_t r0 = cum, r1 = cum + fe.num_reads;
            cum = r1;
            if (!slice_active) {
                blks.push_back({static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.crc32_raw, 0u, UINT32_MAX});
            } else if (r1 > slice_start && r0 < slice_end) {
                uint32_t llo = (slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                uint32_t lhi = (slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : static_cast<uint32_t>(fe.num_reads);
                blks.push_back({static_cast<size_t>(fe.comp_off), fe.comp_sz, r0, fe.crc32_raw, llo, lhi});
            }
        }
    } else {
        uint32_t nb = 0;
        std::memcpy(&nb, src + 4, 4);
        size_t pos = 8;
        uint64_t cum = 0;
        for (uint32_t i = 0; (nb == STREAMING_NBLOCKS ? (pos + 4 <= src_len) : (i < nb)); ++i) {
            if (pos + 4 > src_len) return HELIXZ_ERR_CORRUPT;
            uint32_t bsz = 0;
            std::memcpy(&bsz, src + pos, 4); pos += 4;
            if (nb == STREAMING_NBLOCKS && bsz == 0) break;
            if (pos + bsz > src_len) return HELIXZ_ERR_CORRUPT;
            uint32_t nr = 0;
            if (bsz >= 6) {
                uint8_t bt = src[pos];
                if (bt == 0 || bt == 2 || bt == 3) {
                    size_t nr_off = 2 + ((src[pos + 1] & 128u) ? 8 : 0) + (bt == 3 ? 4 : 0);
                    if (bsz >= nr_off + 4) std::memcpy(&nr, src + pos + nr_off, 4);
                } else if (bt == 4) {
                    std::memcpy(&nr, src + pos + 2, 4);
                }
            }
            uint64_t r0 = cum, r1 = cum + nr;
            cum = r1;
            if (!slice_active || (r1 > slice_start && r0 < slice_end)) {
                uint32_t llo = (slice_active && slice_start > r0) ? static_cast<uint32_t>(slice_start - r0) : 0u;
                uint32_t lhi = (slice_active && slice_end < r1) ? static_cast<uint32_t>(slice_end - r0) : UINT32_MAX;
                blks.push_back({pos, bsz, r0, 0u, llo, lhi});
            }
            pos += bsz;
        }
    }

    std::vector<uint8_t> out;
    auto ws = std::make_unique<WorkerScratch>();
    RawBuffer rb;
    Sha256 sha_raw;
    const bool check_sha_raw = (!slice_active && footer.valid && footer.has_sha256_raw());
    for (const auto& b : blks) {
        if (!decompress_block(src + b.off, b.sz, nthr, nullptr, 0, b.read_off, rb, *ws, b.llo, b.lhi)) {
            return HELIXZ_ERR_CORRUPT;
        }
        if (!slice_active && b.crc != 0) {
            if (crc32_buf(rb.data(), rb.size()) != b.crc) return HELIXZ_ERR_CRC;
        }
        if (check_sha_raw) sha_raw.update(rb.data(), rb.size());
        if (!discard_out) out.insert(out.end(), rb.data(), rb.data() + rb.size());
    }
    if (check_sha_raw) {
        uint8_t got[32];
        sha_raw.finalize(got);
        if (!Sha256::equal(got, footer.sha256_raw)) return HELIXZ_ERR_SHA256;
    }

    if (!discard_out) {
        uint8_t* ret = static_cast<uint8_t*>(std::malloc(out.size() ? out.size() : 1));
        if (!ret) return HELIXZ_ERR_NOMEM;
        if (!out.empty()) std::memcpy(ret, out.data(), out.size());
        *dst_out = ret;
        *dst_len_out = out.size();
    }
    return HELIXZ_OK;
}

int helixz_decompress_buffer(
    const uint8_t* src, size_t src_len,
    uint8_t** dst_out, size_t* dst_len_out,
    int threads)
{
    return decompress_or_slice_impl(src, src_len, false, 0, UINT64_MAX, false, dst_out, dst_len_out, threads);
}

int helixz_verify_buffer(
    const uint8_t* src, size_t src_len,
    int quick, int threads)
{
    if (!src || src_len < 8) return HELIXZ_ERR_INVALID_ARG;
    if (std::memcmp(src, ARCHIVE_MAGIC, 4) != 0) return HELIXZ_ERR_CORRUPT;
    if (quick) {
        ArchiveFooter footer = ArchiveFooter::parse_from_buffer(src, src_len);
        if (!footer.valid || !footer.has_sha256_comp()) return HELIXZ_ERR_CORRUPT;
        return footer.verify_archive_sha256_buffer(src, src_len) ? HELIXZ_OK : HELIXZ_ERR_SHA256;
    }
    return decompress_or_slice_impl(src, src_len, false, 0, UINT64_MAX, true, nullptr, nullptr, threads);
}

int helixz_slice_buffer(
    const uint8_t* src, size_t src_len,
    uint64_t read_start, uint64_t read_end,
    uint8_t** dst_out, size_t* dst_len_out,
    int threads)
{
    if (read_start > read_end) return HELIXZ_ERR_INVALID_ARG;
    return decompress_or_slice_impl(src, src_len, true, read_start, read_end, false, dst_out, dst_len_out, threads);
}

} // extern "C"
