#ifndef ASI_SHA256_H
#define ASI_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;
} AsiSha256Ctx;

void asi_sha256_init(AsiSha256Ctx *ctx);
void asi_sha256_update(AsiSha256Ctx *ctx, const void *data, size_t len);
void asi_sha256_final(AsiSha256Ctx *ctx, uint8_t out_hash[32]);
void asi_sha256_hash(const void *data, size_t len, uint8_t out_hash[32]);
uint64_t asi_crc64_ecma(const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* ASI_SHA256_H */
