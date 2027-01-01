#ifndef SUB_TENSORPACK_H
#define SUB_TENSORPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_TENSORPACK_VERSION_STRING "0.3.0"

#define SUB_TENSORPACK_OK 0
#define SUB_TENSORPACK_ERR_NULL 1
#define SUB_TENSORPACK_ERR_ARG 2
#define SUB_TENSORPACK_ERR_CODEC 3
#define SUB_TENSORPACK_ERR_PANIC 4

typedef struct SubStnInfo {
    uint8_t version;
    uint8_t codec_mode;
    uint8_t dtype;
    uint8_t flags;
    uint32_t rank;
    uint32_t dims[4];
    uint16_t tile_m;
    uint16_t tile_k;
    uint32_t tile_count;
    uint32_t table_len;
    uint64_t raw_byte_len;
    uint64_t payload_byte_len;
} SubStnInfo;

const char *sub_tensorpack_version(void);
/* Borrowed thread-local message. Copy before the next operation or thread exit. */
const char *sub_tensorpack_last_error(void);
/* All pointers must be non-null, aligned and disjoint. Each buffer must be
 * live in one allocation with size <= PTRDIFF_MAX. Inputs must be initialized,
 * outputs exclusively writable. Free successful encode/decode results exactly
 * once with the returned pointer and length. Mode 3 is lossy FP32. Mode 2
 * requires packed MXFP4 data followed by block-32 scales (128 x 128 tiles). */
int32_t sub_tensorpack_info(const uint8_t *stn, size_t stn_len, SubStnInfo *out_info);
int32_t sub_tensorpack_encode(
    uint8_t codec_mode,
    uint8_t dtype,
    uint32_t rows,
    uint32_t cols,
    uint16_t tile_m,
    uint16_t tile_k,
    const uint8_t *raw,
    size_t raw_len,
    uint8_t **out_ptr,
    size_t *out_len
);
int32_t sub_tensorpack_decode(
    const uint8_t *stn,
    size_t stn_len,
    uint8_t **out_ptr,
    size_t *out_len
);
int32_t sub_tensorpack_decode_tile_into(
    const uint8_t *stn,
    size_t stn_len,
    uint32_t tile_idx,
    uint8_t *dst,
    size_t dst_len,
    size_t *out_written
);
void sub_tensorpack_free(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SUB_TENSORPACK_H */
