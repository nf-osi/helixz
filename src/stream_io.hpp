#pragma once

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
#include <fcntl.h>
#include <unistd.h>
#endif

namespace helixz {

static constexpr char ARCHIVE_MAGIC[4] = {'H', 'X', 'Z', '1'};
static constexpr char FOOTER_MAGIC[4]  = {'H', 'X', 'Z', 'F'};
static constexpr uint32_t STREAMING_NBLOCKS = 0xFFFFFFFFu;

// Footer flags bitmask
static constexpr uint32_t FFLAG_PE_INTERLEAVED = 1u << 0;
static constexpr uint32_t FFLAG_HAS_REF        = 1u << 1;
static constexpr uint32_t FFLAG_LOSSY_BIO      = 1u << 2;
static constexpr uint32_t FFLAG_FAST0          = 1u << 3;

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
    uint64_t num_reads = 0;   // FASTQ records in this block
    uint64_t total_bases = 0; // DNA bases in this block
};

struct ArchiveFooter {
    std::vector<FooterBlockEntry> blocks;
    uint32_t flags = 0;
    bool valid = false;

    void serialize_to(std::vector<uint8_t>& out) const {
        out.clear();
        uint32_t nb = static_cast<uint32_t>(blocks.size());
        size_t payload_sz = static_cast<size_t>(nb) * 40u + 8u;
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
        if (static_cast<uint64_t>(nb) * 40ULL + 8ULL != payload_sz) return f;
        f.flags = fl;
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

// Transparent input reader supporting plain files, .fastq.gz files, and stdin ("-") (plain or gzipped!)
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

// Non-zero-initializing output buffer for FASTQ decompression (avoids 50+ MB redundant memset(0)!)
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

} // namespace helixz
