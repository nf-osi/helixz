#include "helixz.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

static uint8_t* read_file(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    assert(f != NULL);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    assert(sz > 0);
    fseek(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    assert(buf != NULL);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

int main(void) {
    printf("Testing libhelixz C99 API v%s...\n", helixz_version());
    size_t raw_len = 0;
    uint8_t* raw = read_file("testdata/10_crlf_windows.fastq", &raw_len);

    int levels[3] = {0, 1, 2};
    for (int li = 0; li < 3; ++li) {
        int lvl = levels[li];
        uint8_t* comp = NULL;
        size_t comp_len = 0;
        int rc = helixz_compress_buffer(raw, raw_len, &comp, &comp_len, lvl, 2);
        assert(rc == HELIXZ_OK && comp != NULL && comp_len > 0);

        helixz_archive_info_t info;
        rc = helixz_get_archive_info(comp, comp_len, &info);
        assert(rc == HELIXZ_OK);
        assert(info.raw_bytes == raw_len);
        assert(info.comp_bytes == comp_len);
        assert(info.num_reads > 0);
        assert(info.num_blocks >= 1);
        assert((info.flags & HELIXZ_FLAG_HAS_SHA256_RAW) != 0);
        assert((info.flags & HELIXZ_FLAG_HAS_SHA256_COMP) != 0);

        /* Verify quick & full archival SHA-256 verification */
        assert(helixz_verify_buffer(comp, comp_len, 1, 2) == HELIXZ_OK);
        assert(helixz_verify_buffer(comp, comp_len, 0, 2) == HELIXZ_OK);

        uint8_t* dec = NULL;
        size_t dec_len = 0;
        rc = helixz_decompress_buffer(comp, comp_len, &dec, &dec_len, 2);
        assert(rc == HELIXZ_OK && dec_len == raw_len && memcmp(dec, raw, raw_len) == 0);
        helixz_free(dec);

        /* Test O(1) read slice [10, 20) */
        uint8_t* sl = NULL;
        size_t sl_len = 0;
        rc = helixz_slice_buffer(comp, comp_len, 10, 20, &sl, &sl_len, 2);
        assert(rc == HELIXZ_OK && sl != NULL && sl_len > 0 && sl[0] == '@');
        helixz_free(sl);

        /* Test 1-bit payload corruption triggers HELIXZ_ERR_SHA256 on quick verify & decompress */
        comp[comp_len / 2] ^= 0x01;
        assert(helixz_verify_buffer(comp, comp_len, 1, 2) == HELIXZ_ERR_SHA256);
        uint8_t* bad = NULL;
        size_t bad_len = 0;
        rc = helixz_decompress_buffer(comp, comp_len, &bad, &bad_len, 2);
        assert(rc == HELIXZ_ERR_SHA256 || rc == HELIXZ_ERR_CRC || rc == HELIXZ_ERR_CORRUPT);
        assert(bad == NULL);
        comp[comp_len / 2] ^= 0x01; /* restore */

        /* Test 1-bit footer tampering (flip bit in stored sha256_raw!) is caught by quick verify */
        comp[comp_len - 50] ^= 0x01;
        assert(helixz_verify_buffer(comp, comp_len, 1, 2) == HELIXZ_ERR_SHA256);

        helixz_free(comp);
        printf("  PASS C99 API level -%d (%zu B -> %zu B, %llu reads, slice + CRC32 + SHA-256 verified)\n",
               lvl, raw_len, comp_len, (unsigned long long)info.num_reads);
    }

    free(raw);
    printf("ALL C99 API TESTS PASSED!\n");
    return 0;
}
