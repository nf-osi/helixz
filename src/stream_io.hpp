#pragma once

#include "sha256.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <zlib.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace helixz {

static constexpr char ARCHIVE_MAGIC[4] = {'H', 'X', 'Z', '1'};
static constexpr char FOOTER_MAGIC[4]  = {'H', 'X', 'Z', 'F'};
static constexpr uint32_t STREAMING_NBLOCKS = 0xFFFFFFFFu;

// Footer flags bitmask
static constexpr uint32_t FFLAG_PE_INTERLEAVED  = 1u << 0;
static constexpr uint32_t FFLAG_HAS_REF         = 1u << 1;
static constexpr uint32_t FFLAG_LOSSY_BIO       = 1u << 2;
static constexpr uint32_t FFLAG_FAST0           = 1u << 3;
static constexpr uint32_t FFLAG_FMT_VCF         = 1u << 4;
static constexpr uint32_t FFLAG_FMT_BAM         = 1u << 5;
static constexpr uint32_t FFLAG_HAS_SHA256_RAW  = 1u << 6; // 32-byte FIPS 180-4 SHA-256 of uncompressed payload
static constexpr uint32_t FFLAG_HAS_SHA256_COMP = 1u << 7; // 32-byte FIPS 180-4 SHA-256 of compressed blocks + footer metadata
static constexpr uint32_t FFLAG_FMT_CRAM        = 1u << 8; // Original alignment input was CRAM (paired with FFLAG_FMT_BAM)

enum class InputFormat : uint8_t {
    FASTQ = 0,
    VCF   = 1,
    BAM   = 2,
    CRAM  = 3
};

static inline bool ends_with_ci(const std::string& s, const std::string& suf) {
    if (s.size() < suf.size()) return false;
    size_t off = s.size() - suf.size();
    for (size_t i = 0; i < suf.size(); ++i) {
        char a = s[off + i], b = suf[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

static inline bool paths_refer_to_same_file(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty() || a == "-" || b == "-") return false;
    if (a == b) return true;
#if defined(__unix__) || defined(__APPLE__)
    struct stat sa{}, sb{};
    if (::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0) {
        if (sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) return true;
    }
    if (::lstat(a.c_str(), &sa) == 0 && ::lstat(b.c_str(), &sb) == 0) {
        if (sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) return true;
    }
#endif
    return false;
}

static inline bool output_path_exists_regular(const std::string& path) {
    if (path.empty() || path == "-") return false;
#if defined(__unix__) || defined(__APPLE__)
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0) {
        if (S_ISCHR(st.st_mode) || S_ISFIFO(st.st_mode)) return false;
        return true;
    }
    if (::lstat(path.c_str(), &st) == 0) {
        return true;
    }
    return false;
#else
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp) {
        std::fclose(fp);
        return true;
    }
    return false;
#endif
}

static inline bool is_cram_magic(const uint8_t* p, size_t n) {
    return p && n >= 4 && p[0] == 'C' && p[1] == 'R' && p[2] == 'A' && p[3] == 'M';
}

static inline bool is_bam_magic(const uint8_t* p, size_t n) {
    return p && n >= 4 && p[0] == 'B' && p[1] == 'A' && p[2] == 'M' && p[3] == 1;
}

static inline bool is_vcf_magic(const uint8_t* p, size_t n) {
    if (!p || n < 6) return false;
    if (n >= 16 && std::memcmp(p, "##fileformat=VCF", 16) == 0) return true;
    if (n >= 7 && std::memcmp(p, "#CHROM\t", 7) == 0) return true;
    if (n >= 2 && p[0] == '#' && p[1] == '#') {
        // Scan first 4 KB for #CHROM\t header line
        size_t lim = std::min<size_t>(n, 4096);
        for (size_t i = 0; i + 7 <= lim; ++i) {
            if (p[i] == '#' && (i == 0 || p[i - 1] == '\n') && std::memcmp(p + i, "#CHROM\t", 7) == 0) return true;
        }
    }
    return false;
}

static inline bool is_cram_file(const std::string& path) {
    if (path == "-") return false;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint8_t m[4] = {};
    bool ok = (std::fread(m, 1, 4, fp) == 4) && is_cram_magic(m, 4);
    std::fclose(fp);
    return ok;
}

// Fast chunked IEEE CRC32 via zlib (handles buffers > 4 GB safely)
static inline uint32_t crc32_buf(const uint8_t* data, size_t len) {
    uLong c = ::crc32(0L, Z_NULL, 0);
    constexpr size_t STEP = 1u << 30; // 1 GiB chunks
    while (len > 0) {
        uInt n = static_cast<uInt>(std::min(len, STEP));
        c = ::crc32(c, data, n);
        data += n;
        len -= n;
    }
    return static_cast<uint32_t>(c);
}

struct FooterBlockEntry {
    uint64_t comp_off = 0;    // byte offset in archive of compressed block payload (after 4-byte bsz)
    uint32_t comp_sz = 0;     // compressed block payload bytes
    uint32_t crc32_raw = 0;   // IEEE CRC32 of decompressed block bytes (0 if unchecked)
    uint64_t raw_bytes = 0;   // uncompressed block bytes
    uint64_t num_reads = 0;   // records (reads / alignments / variants) in this block
    uint64_t total_bases = 0; // DNA bases in this block
};

struct ArchiveFooter {
    std::vector<FooterBlockEntry> blocks;
    uint32_t flags = 0;
    uint8_t sha256_raw[32] = {};
    uint8_t sha256_comp[32] = {};
    size_t footer_bytes = 0; // total serialized footer bytes on disk (payload_sz + 8)
    bool valid = false;

    bool has_sha256_raw() const { return (flags & FFLAG_HAS_SHA256_RAW) != 0; }
    bool has_sha256_comp() const { return (flags & FFLAG_HAS_SHA256_COMP) != 0; }

    // Hash all footer metadata (everything except sha256_comp itself) into sha_comp
    // so sha256_comp cryptographically authenticates the ENTIRE archive (blocks + index + flags + sha256_raw).
    void update_archive_metadata_hash(Sha256& s) const {
        for (const auto& e : blocks) {
            s.update(&e.comp_off, 8);
            s.update(&e.comp_sz, 4);
            s.update(&e.crc32_raw, 4);
            s.update(&e.raw_bytes, 8);
            s.update(&e.num_reads, 8);
            s.update(&e.total_bases, 8);
        }
        if (has_sha256_raw()) s.update(sha256_raw, 32);
        uint32_t nb = static_cast<uint32_t>(blocks.size());
        s.update(&nb, 4);
        s.update(&flags, 4);
    }

    // Finalize sha256_comp from a Sha256 that already ingested all (uint32_t bsz || block_payload) frames.
    void finalize_archive_sha256(Sha256& sha_comp_stream) {
        flags |= FFLAG_HAS_SHA256_COMP;
        update_archive_metadata_hash(sha_comp_stream);
        sha_comp_stream.finalize(sha256_comp);
    }

    // Verify whole-archive compressed stream + footer metadata cryptographic integrity in one pass (no decompression).
    bool verify_archive_sha256_buffer(const uint8_t* data, size_t size) const {
        if (!valid || !has_sha256_comp()) return false;
        if (!data || size < 8 + footer_bytes) return false;
        if (std::memcmp(data, ARCHIVE_MAGIC, 4) != 0) return false;
        uint32_t hdr_nb = 0;
        std::memcpy(&hdr_nb, data + 4, 4);
        if (hdr_nb != STREAMING_NBLOCKS && hdr_nb != static_cast<uint32_t>(blocks.size())) return false;

        const size_t body_end = size - footer_bytes;
        size_t pos = 8;
        Sha256 s;
        for (const auto& e : blocks) {
            if (pos + 4 > body_end) return false;
            if (e.comp_off != pos + 4) return false;
            uint32_t bsz = 0;
            std::memcpy(&bsz, data + pos, 4);
            if (bsz != e.comp_sz) return false;
            if (pos + 4 + bsz > body_end) return false;
            s.update(data + pos, 4 + static_cast<size_t>(bsz));
            pos += 4 + static_cast<size_t>(bsz);
        }
        if (pos != body_end) {
            // Piped archives have a 4-byte zero sentinel between last block and footer
            if (!(hdr_nb == STREAMING_NBLOCKS && pos + 4 == body_end)) return false;
            uint32_t sentinel = 1;
            std::memcpy(&sentinel, data + pos, 4);
            if (sentinel != 0) return false;
        }
        update_archive_metadata_hash(s);
        uint8_t got[32];
        s.finalize(got);
        return Sha256::equal(got, sha256_comp);
    }

    void serialize_to(std::vector<uint8_t>& out) const {
        out.clear();
        uint32_t nb = static_cast<uint32_t>(blocks.size());
        size_t extra_sha = (has_sha256_raw() ? 32u : 0u) + (has_sha256_comp() ? 32u : 0u);
        size_t payload_sz = static_cast<size_t>(nb) * 40u + extra_sha + 8u;
        out.reserve(payload_sz + 8u);
        auto app = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        for (const auto& e : blocks) {
            app(&e.comp_off, 8);
            app(&e.comp_sz, 4);
            app(&e.crc32_raw, 4);
            app(&e.raw_bytes, 8);
            app(&e.num_reads, 8);
            app(&e.total_bases, 8);
        }
        if (has_sha256_raw()) app(sha256_raw, 32);
        if (has_sha256_comp()) app(sha256_comp, 32);
        app(&nb, 4);
        app(&flags, 4);
        uint32_t ps32 = static_cast<uint32_t>(payload_sz);
        app(&ps32, 4);
        app(FOOTER_MAGIC, 4);
    }

    static ArchiveFooter parse_from_buffer(const uint8_t* data, size_t size) {
        ArchiveFooter f;
        if (size < 16) return f;
        if (std::memcmp(data + size - 4, FOOTER_MAGIC, 4) != 0) return f;
        uint32_t payload_sz = 0;
        std::memcpy(&payload_sz, data + size - 8, 4);
        if (payload_sz < 8 || static_cast<size_t>(payload_sz) + 8 > size) return f;
        const uint8_t* p = data + size - 8 - payload_sz;
        uint32_t nb = 0, fl = 0;
        std::memcpy(&nb, p + payload_sz - 8, 4);
        std::memcpy(&fl, p + payload_sz - 4, 4);
        uint64_t extra_sha = ((fl & FFLAG_HAS_SHA256_RAW) ? 32ULL : 0ULL)
                           + ((fl & FFLAG_HAS_SHA256_COMP) ? 32ULL : 0ULL);
        if (static_cast<uint64_t>(nb) * 40ULL + extra_sha + 8ULL != payload_sz) return f;
        f.flags = fl;
        f.footer_bytes = static_cast<size_t>(payload_sz) + 8u;
        f.blocks.resize(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            auto& e = f.blocks[i];
            std::memcpy(&e.comp_off,    p +  0, 8);
            std::memcpy(&e.comp_sz,     p +  8, 4);
            std::memcpy(&e.crc32_raw,   p + 12, 4);
            std::memcpy(&e.raw_bytes,   p + 16, 8);
            std::memcpy(&e.num_reads,   p + 24, 8);
            std::memcpy(&e.total_bases, p + 32, 8);
            p += 40;
        }
        if (fl & FFLAG_HAS_SHA256_RAW) {
            std::memcpy(f.sha256_raw, p, 32);
            p += 32;
        }
        if (fl & FFLAG_HAS_SHA256_COMP) {
            std::memcpy(f.sha256_comp, p, 32);
            p += 32;
        }
        f.valid = true;
        return f;
    }

    static ArchiveFooter parse_from_file(const std::string& path, uint64_t* out_file_size = nullptr) {
        ArchiveFooter f;
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return f;
        if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return f; }
        long fsz_l = std::ftell(fp);
        if (fsz_l < 16) { std::fclose(fp); return f; }
        uint64_t fsz = static_cast<uint64_t>(fsz_l);
        if (out_file_size) *out_file_size = fsz;

        uint8_t tail[8];
        if (std::fseek(fp, static_cast<long>(fsz - 8), SEEK_SET) != 0 ||
            std::fread(tail, 1, 8, fp) != 8 ||
            std::memcmp(tail + 4, FOOTER_MAGIC, 4) != 0) {
            std::fclose(fp);
            return f;
        }
        uint32_t payload_sz = 0;
        std::memcpy(&payload_sz, tail, 4);
        if (payload_sz < 8 || static_cast<uint64_t>(payload_sz) + 8ULL > fsz) {
            std::fclose(fp);
            return f;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(payload_sz) + 8u);
        if (std::fseek(fp, static_cast<long>(fsz - 8 - payload_sz), SEEK_SET) != 0 ||
            std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
            std::fclose(fp);
            return f;
        }
        std::fclose(fp);
        return parse_from_buffer(buf.data(), buf.size());
    }
};

struct MMapFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int fd = -1;

    bool open_ro(const std::string& path) {
        if (path == "-") return false;
#if defined(__unix__) || defined(__APPLE__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            size = 0;
            return false;
        }
        ::madvise(p, size, MADV_SEQUENTIAL);
        data = static_cast<const uint8_t*>(p);
        return true;
#else
        (void)path;
        return false;
#endif
    }

    bool is_gzip() const {
        return data != nullptr && size >= 2 && data[0] == 0x1Fu && data[1] == 0x8Bu;
    }

    void close_now() {
#if defined(__unix__) || defined(__APPLE__)
        if (data && size > 0) ::munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
#endif
        data = nullptr;
        size = 0;
        fd = -1;
    }

    ~MMapFile() { close_now(); }
};

// Transparent input reader supporting plain files, .gz/.bam (BGZF) files, and stdin ("-") (plain or gzipped!)
struct TransparentReader {
    gzFile gz = nullptr;

    bool open(const std::string& path) {
        close();
        if (path == "-") {
#if defined(__unix__) || defined(__APPLE__)
            int dup_fd = ::dup(STDIN_FILENO);
            if (dup_fd < 0) return false;
            gz = ::gzdopen(dup_fd, "rb");
            if (!gz) { ::close(dup_fd); return false; }
#else
            return false;
#endif
        } else {
            gz = ::gzopen(path.c_str(), "rb");
            if (!gz) return false;
        }
        ::gzbuffer(gz, 1 << 20);
        return true;
    }

    bool open_fd(int fd) {
        close();
#if defined(__unix__) || defined(__APPLE__)
        int dup_fd = ::dup(fd);
        if (dup_fd < 0) return false;
        gz = ::gzdopen(dup_fd, "rb");
        if (!gz) { ::close(dup_fd); return false; }
        ::gzbuffer(gz, 1 << 20);
        return true;
#else
        (void)fd;
        return false;
#endif
    }

    size_t read(uint8_t* dst, size_t n) {
        if (!gz || n == 0) return 0;
        size_t total = 0;
        while (total < n) {
            unsigned int req = static_cast<unsigned int>(std::min<size_t>(n - total, 1u << 28));
            int got = ::gzread(gz, dst + total, req);
            if (got <= 0) break;
            total += static_cast<size_t>(got);
        }
        return total;
    }

    void close() {
        if (gz) {
            ::gzclose(gz);
            gz = nullptr;
        }
    }

    ~TransparentReader() { close(); }
};

// Non-zero-initializing output buffer for FASTQ/BAM/VCF decompression (avoids redundant memset(0)!)
struct RawBuffer {
    std::unique_ptr<uint8_t[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            ptr = std::make_unique_for_overwrite<uint8_t[]>(n);
            cap = n;
        }
        sz = n;
    }
    void shrink_len(size_t n) { sz = n; }
    uint8_t* data() { return ptr.get(); }
    const uint8_t* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
    void reset() { ptr.reset(); sz = 0; cap = 0; }
};

static inline bool write_all_fp(std::FILE* fp, const void* buf, size_t n) {
    return n == 0 || std::fwrite(buf, 1, n, fp) == n;
}

static inline bool read_exact_fp(std::FILE* fp, void* buf, size_t n) {
    return n == 0 || std::fread(buf, 1, n, fp) == n;
}

// Native spec-compliant BGZF (Blocked GNU Zip Format, SAMv1 §4.1) writer using zlib only!
// Produces standard .bam and .vcf.gz files indexable by samtools / tabix.
struct BgzfWriter {
    static constexpr size_t MAX_BLOCK = 65280;
    std::FILE* fp = nullptr;
    bool owns_fp = false;
    int level = 4;
    z_stream zs{};
    bool zs_init = false;
    std::vector<uint8_t> pending;
    std::vector<uint8_t> comp_buf;

    bool init(std::FILE* target_fp, bool take_ownership = false, int zlevel = 4) {
        fp = target_fp;
        owns_fp = take_ownership;
        level = zlevel;
        pending.clear();
        pending.reserve(MAX_BLOCK);
        comp_buf.resize(65536 + 64);
        std::memset(&zs, 0, sizeof(zs));
        if (::deflateInit2(&zs, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
            return false;
        }
        zs_init = true;
        return true;
    }

    bool flush_chunk(const uint8_t* src, size_t len) {
        if (len == 0) return true;
        ::deflateReset(&zs);
        zs.next_in = const_cast<Bytef*>(src);
        zs.avail_in = static_cast<uInt>(len);
        zs.next_out = comp_buf.data() + 18;
        zs.avail_out = static_cast<uInt>(comp_buf.size() - 26);
        int ret = ::deflate(&zs, Z_FINISH);
        if (ret != Z_STREAM_END) return false;
        size_t csz = static_cast<size_t>(zs.total_out);
        size_t bsize = 18 + csz + 8;
        if (bsize > 65536) return false;
        uint8_t* h = comp_buf.data();
        h[0] = 31; h[1] = 139; h[2] = 8; h[3] = 4; // ID1, ID2, CM=DEFLATE, FLG=FEXTRA
        h[4] = h[5] = h[6] = h[7] = 0;             // MTIME
        h[8] = 0; h[9] = 255;                      // XFL, OS
        h[10] = 6; h[11] = 0;                      // XLEN = 6
        h[12] = 'B'; h[13] = 'C';                  // SI1, SI2
        h[14] = 2; h[15] = 0;                      // SLEN = 2
        uint16_t bsize_m1 = static_cast<uint16_t>(bsize - 1);
        std::memcpy(h + 16, &bsize_m1, 2);

        uint32_t crc = static_cast<uint32_t>(::crc32(::crc32(0L, Z_NULL, 0), src, static_cast<uInt>(len)));
        uint32_t isize = static_cast<uint32_t>(len);
        std::memcpy(h + 18 + csz, &crc, 4);
        std::memcpy(h + 18 + csz + 4, &isize, 4);
        return write_all_fp(fp, h, bsize);
    }

    bool write(const uint8_t* data, size_t len) {
        if (!zs_init || !fp) return false;
        while (len > 0) {
            if (pending.empty() && len >= MAX_BLOCK) {
                if (!flush_chunk(data, MAX_BLOCK)) return false;
                data += MAX_BLOCK;
                len -= MAX_BLOCK;
            } else {
                size_t take = std::min(len, MAX_BLOCK - pending.size());
                pending.insert(pending.end(), data, data + take);
                data += take;
                len -= take;
                if (pending.size() == MAX_BLOCK) {
                    if (!flush_chunk(pending.data(), pending.size())) return false;
                    pending.clear();
                }
            }
        }
        return true;
    }

    bool finish() {
        bool ok = true;
        if (zs_init && fp) {
            if (!pending.empty()) {
                ok = flush_chunk(pending.data(), pending.size());
                pending.clear();
            }
            if (ok) {
                static constexpr uint8_t BGZF_EOF[28] = {
                    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02, 0x00,
                    0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00
                };
                ok = write_all_fp(fp, BGZF_EOF, sizeof(BGZF_EOF));
            }
            if (owns_fp) {
                if (std::fclose(fp) != 0) ok = false;
            } else {
                if (std::fflush(fp) != 0) ok = false;
            }
            fp = nullptr;
        }
        if (zs_init) {
            ::deflateEnd(&zs);
            zs_init = false;
        }
        return ok;
    }

    ~BgzfWriter() {
        if (zs_init) finish();
    }
};

// Shell-free POSIX pipe + fork + execvp bridge (used for streaming CRAM <-> uncompressed BAM via samtools)
struct SafeSubprocessPipe {
    std::FILE* fp = nullptr;
#if defined(__unix__) || defined(__APPLE__)
    pid_t pid = -1;
#endif

    bool open_read(const std::vector<std::string>& args) {
        return open_impl(args, true);
    }

    bool open_write(const std::vector<std::string>& args) {
        return open_impl(args, false);
    }

    bool open_impl(const std::vector<std::string>& args, bool read_mode) {
#if defined(__unix__) || defined(__APPLE__)
        if (args.empty()) return false;
        int pfd[2];
        if (::pipe(pfd) != 0) return false;
        pid_t child = ::fork();
        if (child < 0) {
            ::close(pfd[0]); ::close(pfd[1]);
            return false;
        }
        if (child == 0) {
            if (read_mode) {
                ::close(pfd[0]);
                ::dup2(pfd[1], STDOUT_FILENO);
                ::close(pfd[1]);
            } else {
                ::close(pfd[1]);
                ::dup2(pfd[0], STDIN_FILENO);
                ::close(pfd[0]);
            }
            std::vector<char*> argv_c;
            argv_c.reserve(args.size() + 1);
            for (const auto& s : args) argv_c.push_back(const_cast<char*>(s.c_str()));
            argv_c.push_back(nullptr);
            ::execvp(argv_c[0], argv_c.data());
            ::_exit(127);
        }
        pid = child;
        if (read_mode) {
            ::close(pfd[1]);
            fp = ::fdopen(pfd[0], "rb");
            if (!fp) { ::close(pfd[0]); return false; }
        } else {
            ::close(pfd[0]);
            fp = ::fdopen(pfd[1], "wb");
            if (!fp) { ::close(pfd[1]); return false; }
        }
        std::setvbuf(fp, nullptr, _IOFBF, 1 << 20);
        return true;
#else
        (void)args; (void)read_mode;
        return false;
#endif
    }

    bool close_and_wait() {
        bool ok = true;
        if (fp) {
            if (std::fclose(fp) != 0) ok = false;
            fp = nullptr;
        }
#if defined(__unix__) || defined(__APPLE__)
        if (pid > 0) {
            int st = 0;
            if (::waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                ok = false;
            }
            pid = -1;
        }
#endif
        return ok;
    }

    ~SafeSubprocessPipe() {
        if (fp) close_and_wait();
    }
};

} // namespace helixz
