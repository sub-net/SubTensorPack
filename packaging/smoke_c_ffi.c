/*
 * C99 smoke test for libsub_tensorpack.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-tensorpack-ffi/include \
 *    -L<libdir> -Wl,-rpath,<libdir> -lsub_tensorpack -lm \
 *    -o smoke_c_ffi
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_tensorpack.h"

int main(void) {
    const char *ver = sub_tensorpack_version();
    uint8_t raw[64 * 64 * 2];
    uint8_t *enc = NULL;
    size_t enc_len = 0;
    uint8_t *dec = NULL;
    size_t dec_len = 0;
    uint8_t tile_buf[32 * 32 * 2];
    size_t tile_written = 0;
    SubStnInfo info;
    int32_t rc;
    size_t i;

    if (!ver || strcmp(ver, SUB_TENSORPACK_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }

    rc = sub_tensorpack_info(NULL, 0, &info);
    if (rc != SUB_TENSORPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected ERR_NULL, got %d\n", rc);
        return 1;
    }

    for (i = 0; i < (64U * 64U); i++) {
        uint16_t exp = (uint16_t)(122U + (i & 3U));
        uint16_t val = (uint16_t)((exp << 7) | (i & 0x7FU));
        raw[i * 2U] = (uint8_t)(val & 0xFFU);
        raw[i * 2U + 1U] = (uint8_t)(val >> 8);
    }

    rc = sub_tensorpack_encode(1, 0, 64, 64, 32, 32, raw, sizeof(raw), &enc, &enc_len);
    if (rc != SUB_TENSORPACK_OK || !enc || enc_len < 64U || memcmp(enc, "STN1", 4) != 0) {
        fprintf(stderr, "smoke: encode failed (%d): %s\n", rc, sub_tensorpack_last_error());
        return 1;
    }

    memset(&info, 0, sizeof(info));
    rc = sub_tensorpack_info(enc, enc_len, &info);
    if (rc != SUB_TENSORPACK_OK || info.tile_count != 4U || info.raw_byte_len != sizeof(raw)) {
        fprintf(stderr, "smoke: info failed (%d)\n", rc);
        sub_tensorpack_free(enc, enc_len);
        return 1;
    }

    rc = sub_tensorpack_decode(enc, enc_len, &dec, &dec_len);
    if (rc != SUB_TENSORPACK_OK || dec_len != sizeof(raw) || memcmp(dec, raw, sizeof(raw)) != 0) {
        fprintf(stderr, "smoke: decode mismatch (%d): %s\n", rc, sub_tensorpack_last_error());
        sub_tensorpack_free(dec, dec_len);
        sub_tensorpack_free(enc, enc_len);
        return 1;
    }

    rc = sub_tensorpack_decode_tile_into(enc, enc_len, 0, tile_buf, sizeof(tile_buf), &tile_written);
    if (rc != SUB_TENSORPACK_OK || tile_written != sizeof(tile_buf)) {
        fprintf(stderr, "smoke: decode_tile_into failed (%d)\n", rc);
        sub_tensorpack_free(dec, dec_len);
        sub_tensorpack_free(enc, enc_len);
        return 1;
    }

    sub_tensorpack_free(dec, dec_len);
    sub_tensorpack_free(enc, enc_len);
    sub_tensorpack_free(NULL, 0);
    printf("smoke_c_ffi: PASS (version %s)\n", ver);
    return 0;
}
