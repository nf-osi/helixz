#ifndef HELIXZ_H
#define HELIXZ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HELIXZ_VERSION_STRING "1.0.0"

/* Return codes */
typedef enum {
    HELIXZ_OK              =  0,
    HELIXZ_ERR_INVALID_ARG = -1,
    HELIXZ_ERR_CORRUPT     = -2,
    HELIXZ_ERR_CRC         = -3,
    HELIXZ_ERR_NOMEM       = -4
} helixz_status_t;

/* Archive flag bits (matches HXZF footer flags) */
#define HELIXZ_FLAG_PE_INTERLEAVED (1u << 0)
#define HELIXZ_FLAG_HAS_REF        (1u << 1)
#define HELIXZ_FLAG_LOSSY_BIO      (1u << 2)
#define HELIXZ_FLAG_FAST0          (1u << 3)

typedef struct {
    uint64_t raw_bytes;
    uint64_t comp_bytes;
    uint64_t num_reads;
    uint64_t total_bases;
    uint32_t num_blocks;
    uint32_t flags;
} helixz_archive_info_t;

/* Return library version string */
const char* helixz_version(void);

/* Compress an in-memory FASTQ buffer into a complete HXZ1+HXZF archive buffer.
 * level: 0 (ultra-fast rANS), 1 (fast), 2 (default balanced), 3 (ultra PAQ).
 * threads: <= 0 uses hardware concurrency.
 * Caller must release *dst_out with helixz_free().
 */
int helixz_compress_buffer(
    const uint8_t* src, size_t src_len,
    uint8_t** dst_out, size_t* dst_len_out,
    int level, int threads);

/* Decompress an in-memory HXZ1 archive buffer (verifying per-block CRC32 if present).
 * Caller must release *dst_out with helixz_free().
 */
int helixz_decompress_buffer(
    const uint8_t* src, size_t src_len,
    uint8_t** dst_out, size_t* dst_len_out,
    int threads);

/* Extract a 0-based half-open read range [read_start, read_end) from an HXZ1 archive buffer
 * using O(1) footer block skipping. Caller must release *dst_out with helixz_free().
 */
int helixz_slice_buffer(
    const uint8_t* src, size_t src_len,
    uint64_t read_start, uint64_t read_end,
    uint8_t** dst_out, size_t* dst_len_out,
    int threads);

/* Inspect HXZ1+HXZF archive metadata in O(1) time without decompressing. */
int helixz_get_archive_info(
    const uint8_t* src, size_t src_len,
    helixz_archive_info_t* info_out);

/* Free a buffer allocated by helixz_* functions. */
void helixz_free(void* ptr);

#ifdef __cplusplus
}
#endif

#endif /* HELIXZ_H */
