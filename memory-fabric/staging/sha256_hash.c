#include "sha256_hash.h"
#include <string.h>

#define ROTR32(x, n) (((x) >> (n)) | ((x) << (32u - (n))))

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_transform(AsiSha256Ctx *ctx, const uint8_t block[64])
{
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; i++, j += 4)
    {
        m[i] = ((uint32_t)block[j] << 24) | ((uint32_t)block[j + 1] << 16) |
               ((uint32_t)block[j + 2] << 8) | (uint32_t)block[j + 3];
    }
    for (int i = 16; i < 64; i++)
    {
        uint32_t s0 = ROTR32(m[i - 15], 7u) ^ ROTR32(m[i - 15], 18u) ^ (m[i - 15] >> 3);
        uint32_t s1 = ROTR32(m[i - 2], 17u) ^ ROTR32(m[i - 2], 19u) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; i++)
    {
        uint32_t S1 = ROTR32(e, 6u) ^ ROTR32(e, 11u) ^ ROTR32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = ROTR32(a, 2u) ^ ROTR32(a, 13u) ^ ROTR32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

void asi_sha256_init(AsiSha256Ctx *ctx)
{
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

void asi_sha256_update(AsiSha256Ctx *ctx, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++)
    {
        ctx->data[ctx->datalen++] = p[i];
        if (ctx->datalen == 64u)
        {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512u;
            ctx->datalen = 0;
        }
    }
}

void asi_sha256_final(AsiSha256Ctx *ctx, uint8_t out_hash[32])
{
    size_t i = ctx->datalen;
    if (ctx->datalen < 56u)
    {
        ctx->data[i++] = 0x80u;
        while (i < 56u) ctx->data[i++] = 0x00u;
    }
    else
    {
        ctx->data[i++] = 0x80u;
        while (i < 64u) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56u);
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    ctx->data[63] = (uint8_t)(ctx->bitlen);
    ctx->data[62] = (uint8_t)(ctx->bitlen >> 8);
    ctx->data[61] = (uint8_t)(ctx->bitlen >> 16);
    ctx->data[60] = (uint8_t)(ctx->bitlen >> 24);
    ctx->data[59] = (uint8_t)(ctx->bitlen >> 32);
    ctx->data[58] = (uint8_t)(ctx->bitlen >> 40);
    ctx->data[57] = (uint8_t)(ctx->bitlen >> 48);
    ctx->data[56] = (uint8_t)(ctx->bitlen >> 56);
    sha256_transform(ctx, ctx->data);

    for (int k = 0; k < 8; k++)
    {
        out_hash[k * 4 + 0] = (uint8_t)((ctx->state[k] >> 24) & 0xffu);
        out_hash[k * 4 + 1] = (uint8_t)((ctx->state[k] >> 16) & 0xffu);
        out_hash[k * 4 + 2] = (uint8_t)((ctx->state[k] >> 8) & 0xffu);
        out_hash[k * 4 + 3] = (uint8_t)(ctx->state[k] & 0xffu);
    }
}

void asi_sha256_hash(const void *data, size_t len, uint8_t out_hash[32])
{
    AsiSha256Ctx ctx;
    asi_sha256_init(&ctx);
    asi_sha256_update(&ctx, data, len);
    asi_sha256_final(&ctx, out_hash);
}

/* CRC-64 ECMA matching lila/source/engine/asi/asi_v2.c */
uint64_t asi_crc64_ecma(const uint8_t *data, size_t len)
{
    static uint64_t table[256];
    static int init = 0;
    if (!init)
    {
        for (uint64_t i = 0; i < 256; i++)
        {
            uint64_t crc = i << 56;
            for (int b = 0; b < 8; b++)
            {
                crc = (crc & 0x8000000000000000ULL) ? ((crc << 1) ^ 0x42F0E1EBA9EA3693ULL) : (crc << 1);
            }
            table[i] = crc;
        }
        init = 1;
    }
    uint64_t crc = 0;
    for (size_t i = 0; i < len; i++)
    {
        crc = (crc << 8) ^ table[((crc >> 56) ^ data[i]) & 0xFFu];
    }
    return crc;
}
