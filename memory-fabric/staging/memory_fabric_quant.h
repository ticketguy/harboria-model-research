#ifndef MEMORY_FABRIC_QUANT_H
#define MEMORY_FABRIC_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ASI_MF_FP64 = 0,
    ASI_MF_Q8_0 = 1,
    ASI_MF_Q4_0 = 2
} AsiMfEncoding;

typedef struct {
    int32_t slot;
    double  score;
    double  tie_bias;
} AsiMfSearchHit;

size_t asi_mf_quant_bytes(AsiMfEncoding enc, uint32_t n_elems);
int    asi_mf_quant_pack(AsiMfEncoding enc, const double *src, uint32_t n_elems, uint8_t *dst);
int    asi_mf_quant_unpack(AsiMfEncoding enc, const uint8_t *src, uint32_t n_elems, double *dst);

void    asi_mf_2bit_sketch(const double *vec, uint32_t dim, uint64_t *out_sketch);
int32_t asi_mf_2bit_score(const uint64_t *a, const uint64_t *b, uint32_t words);
void    asi_mf_keep_hit(AsiMfSearchHit *hits, uint32_t *count, uint32_t limit, AsiMfSearchHit item);

static inline uint32_t asi_mf_popcount64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static inline int32_t asi_mf_2bit_score_precompute_base(const uint64_t *a, uint32_t words)
{
    const uint64_t *a_hi = a + words;
    int32_t base = (int32_t)(64u * words);
    for (uint32_t i = 0; i < words; ++i)
        base += (int32_t)asi_mf_popcount64(a_hi[i]);
    return base;
}

static inline int32_t asi_mf_2bit_score_pre(const uint64_t *a, const uint64_t *b, uint32_t words, int32_t base_score)
{
    const uint64_t *a_hi = a + words;
    const uint64_t *b_hi = b + words;
    int32_t score = base_score;
    for (uint32_t i = 0; i < words; ++i)
    {
        const uint64_t diff = a[i] ^ b[i];
        const uint64_t ah = a_hi[i];
        const uint64_t bh = b_hi[i];
        const int32_t b_pop = (int32_t)asi_mf_popcount64(bh);
        const int32_t d_sum = (int32_t)asi_mf_popcount64(diff)
                            + (int32_t)asi_mf_popcount64(diff & ah)
                            + (int32_t)asi_mf_popcount64(diff & bh);
        score += b_pop - 2 * d_sum;
    }
    return score;
}

static inline int32_t asi_mf_2bit_score_inline(const uint64_t *a, const uint64_t *b, uint32_t words)
{
    return asi_mf_2bit_score_pre(a, b, words, asi_mf_2bit_score_precompute_base(a, words));
}

#ifdef __cplusplus
}
#endif

#endif /* MEMORY_FABRIC_QUANT_H */
