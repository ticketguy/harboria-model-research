#include "memory_fabric_quant.h"

#include <math.h>
#include <string.h>

static uint16_t mf_f32_to_f16(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static float mf_f16_to_f32(uint16_t h)
{
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0u)
    {
        if (m == 0u) { float r = 0.0f; memcpy(&r, &s, sizeof(r)); return r; }
        float v = (float)m / 1024.0f * (1.0f / 16384.0f);
        return s ? -v : v;
    }
    uint32_t u = s | ((e + 127u - 15u) << 23) | (m << 13);
    float r;
    memcpy(&r, &u, sizeof(r));
    return r;
}

size_t asi_mf_quant_bytes(AsiMfEncoding enc, uint32_t n_elems)
{
    if (enc == ASI_MF_FP64) return (size_t)n_elems * sizeof(double);
    if (enc == ASI_MF_Q8_0) return ((size_t)n_elems + 31u) / 32u * 34u;
    if (enc == ASI_MF_Q4_0) return ((size_t)n_elems + 31u) / 32u * 18u;
    return 0u;
}

int asi_mf_quant_pack(AsiMfEncoding enc, const double *src, uint32_t n_elems, uint8_t *dst)
{
    if (!src || !dst) return -1;
    if (enc == ASI_MF_FP64)
    {
        memcpy(dst, src, (size_t)n_elems * sizeof(double));
        return 0;
    }
    uint32_t nb = (n_elems + 31u) / 32u;
    if (enc == ASI_MF_Q8_0)
    {
        for (uint32_t b = 0; b < nb; ++b)
        {
            uint32_t s = b * 32u;
            uint32_t e = (s + 32u < n_elems) ? (s + 32u) : n_elems;
            double amax = 0.0;
            for (uint32_t i = s; i < e; ++i)
            {
                double a = fabs(src[i]);
                if (a > amax) amax = a;
            }
            float d = (float)(amax / 127.0);
            uint16_t dh = mf_f32_to_f16(d);
            float dq = mf_f16_to_f32(dh);
            uint8_t *blk = dst + (size_t)b * 34u;
            memcpy(blk, &dh, 2u);
            memset(blk + 2u, 0, 32u);
            for (uint32_t i = s; i < e; ++i)
            {
                int q = (dq > 1e-12f) ? (int)llround(src[i] / (double)dq) : 0;
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                blk[2u + (i - s)] = (uint8_t)(int8_t)q;
            }
        }
        return 0;
    }
    if (enc == ASI_MF_Q4_0)
    {
        for (uint32_t b = 0; b < nb; ++b)
        {
            uint32_t s = b * 32u;
            uint32_t e = (s + 32u < n_elems) ? (s + 32u) : n_elems;
            double amax = 0.0;
            for (uint32_t i = s; i < e; ++i)
            {
                double a = fabs(src[i]);
                if (a > amax) amax = a;
            }
            float d = (float)(amax / 7.5);
            uint16_t dh = mf_f32_to_f16(d);
            float dq = mf_f16_to_f32(dh);
            uint8_t *blk = dst + (size_t)b * 18u;
            memcpy(blk, &dh, 2u);
            memset(blk + 2u, 0x88, 16u);
            for (uint32_t i = s; i < e; ++i)
            {
                int q = (dq > 1e-12f) ? (int)llround(src[i] / (double)dq + 8.0) : 8;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                uint32_t li = i - s;
                if ((li & 1u) == 0u)
                    blk[2u + (li >> 1)] = (uint8_t)((blk[2u + (li >> 1)] & 0xF0u) | (uint8_t)q);
                else
                    blk[2u + (li >> 1)] = (uint8_t)((blk[2u + (li >> 1)] & 0x0Fu) | (uint8_t)(q << 4));
            }
        }
        return 0;
    }
    return -1;
}

int asi_mf_quant_unpack(AsiMfEncoding enc, const uint8_t *src, uint32_t n_elems, double *dst)
{
    if (!src || !dst) return -1;
    if (enc == ASI_MF_FP64)
    {
        memcpy(dst, src, (size_t)n_elems * sizeof(double));
        return 0;
    }
    uint32_t nb = (n_elems + 31u) / 32u;
    if (enc == ASI_MF_Q8_0)
    {
        for (uint32_t b = 0; b < nb; ++b)
        {
            uint32_t s = b * 32u;
            uint32_t e = (s + 32u < n_elems) ? (s + 32u) : n_elems;
            const uint8_t *blk = src + (size_t)b * 34u;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            double dq = (double)mf_f16_to_f32(dh);
            for (uint32_t i = s; i < e; ++i)
                dst[i] = (double)(int8_t)blk[2u + (i - s)] * dq;
        }
        return 0;
    }
    if (enc == ASI_MF_Q4_0)
    {
        for (uint32_t b = 0; b < nb; ++b)
        {
            uint32_t s = b * 32u;
            uint32_t e = (s + 32u < n_elems) ? (s + 32u) : n_elems;
            const uint8_t *blk = src + (size_t)b * 18u;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            double dq = (double)mf_f16_to_f32(dh);
            for (uint32_t i = s; i < e; ++i)
            {
                uint32_t li = i - s;
                uint8_t byte_v = blk[2u + (li >> 1)];
                int q = (li & 1u) ? (int)((byte_v >> 4) & 0x0Fu) : (int)(byte_v & 0x0Fu);
                dst[i] = (double)(q - 8) * dq;
            }
        }
        return 0;
    }
    return -1;
}

void asi_mf_2bit_sketch(const double *vec, uint32_t dim, uint64_t *out_sketch)
{
    uint32_t words = (dim + 63u) / 64u;
    memset(out_sketch, 0, (size_t)words * 2u * sizeof(uint64_t));
    double n2 = 0.0;
    for (uint32_t i = 0; i < dim; ++i) n2 += vec[i] * vec[i];
    double rms = (dim > 0u && n2 > 0.0) ? sqrt(n2 / (double)dim) : 1.0;
    double thr = 0.674 * rms;
    for (uint32_t i = 0; i < dim; ++i)
    {
        uint32_t w = i >> 6;
        uint32_t b = i & 63u;
        if (vec[i] < 0.0) out_sketch[w] |= (1ULL << b);
        if (fabs(vec[i]) >= thr) out_sketch[words + w] |= (1ULL << b);
    }
}

int32_t asi_mf_2bit_score(const uint64_t *a, const uint64_t *b, uint32_t words)
{
    return asi_mf_2bit_score_inline(a, b, words);
}

void asi_mf_keep_hit(AsiMfSearchHit *hits, uint32_t *count, uint32_t limit, AsiMfSearchHit item)
{
    if (!hits || !count || limit == 0u) return;
    if (*count < limit)
    {
        hits[(*count)++] = item;
        return;
    }
    uint32_t worst = 0u;
    for (uint32_t i = 1u; i < limit; ++i)
    {
        if (hits[i].score < hits[worst].score) worst = i;
    }
    if (item.score > hits[worst].score) hits[worst] = item;
}
