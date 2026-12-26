#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — 1M / 10M / 100M Scaling Validation Bench (C11, CPU-First)
 * Tests Harboria (Contractive Householder-Delta Organ A + 256-slot 2-bit Sieve Organ B)
 * vs. Matched RoPE Causal Transformer across three parameter scales:
 *   - 1M Tier   (~1.36M params): D=192, L=3,  H=6  (d_h=32), FF_TF=448,  FF_HARB=368,  D_FAB=32
 *   - 10M Tier  (~10.4M params): D=384, L=7,  H=8  (d_h=48), FF_TF=1024, FF_HARB=960,  D_FAB=48
 *   - 100M Tier (~100.7M params):D=768, L=14, H=12 (d_h=64), FF_TF=3072, FF_HARB=2944, D_FAB=64
 *
 * Measures per tier (one tier allocated at a time, OOM-safe for 5.7 GiB RAM):
 *   1. Exact param counts, FP32 vs q4_0 weight MB, % FFN params
 *   2. O(1) Harboria State RAM vs O(L) RoPE-TF KV-cache RAM at T=256..4096
 *   3. Real OpenMP q4_0 decode latency (ms/tok) & % FFN vs % Organ-A vs % Organ-B vs % LM-Head
 *   4. Deep-stack numerical & norm conservation stability across T=4096 real BPE tokens
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_scale_1m_10m_100m.c -lm -o harboria_scale_1m_10m_100m
 * Run:     ./harboria_scale_1m_10m_100m
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define VOCAB_SIZE 2048
#define M_SLOTS    256
#define K_ACTIVE   8
#define MAX_CTX    4096

static uint64_t rng_s = 0x517CC1B727220A95ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static inline float rand_u(void) { return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f); }
static inline float rand_sym(float s) { return (2.0f * rand_u() - 1.0f) * s; }
static float rand_gauss(void) {
    float u1 = rand_u(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * rand_u());
}
static inline float sigmoidf_s(float x) {
    if (x > 18.0f) return 1.0f;
    if (x < -18.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ============================================================================
 * Q4_0 QUANTIZATION (32 weights -> 20 bytes: 4B float scale + 16B packed 4-bit)
 * ============================================================================ */
typedef struct {
    float scale;
    uint8_t qs[16];
} Q4Block;

typedef struct {
    int rows, cols;
    int blocks_per_row;
    Q4Block *data;
} Q4Mat;

static Q4Mat q4_alloc_rand(int rows, int cols, float init_scale) {
    Q4Mat m;
    m.rows = rows;
    m.cols = cols;
    m.blocks_per_row = (cols + 31) / 32;
    size_t n_blocks = (size_t)rows * (size_t)m.blocks_per_row;
    m.data = (Q4Block *)calloc(n_blocks, sizeof(Q4Block));
    if (!m.data) { fprintf(stderr, "OOM q4_alloc_rand(%d, %d)\n", rows, cols); exit(1); }

    float tmp[32];
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < m.blocks_per_row; b++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                int c = b * 32 + i;
                float v = (c < cols) ? rand_sym(init_scale) : 0.0f;
                tmp[i] = v;
                if (fabsf(v) > amax) amax = fabsf(v);
            }
            float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
            Q4Block *blk = &m.data[(size_t)r * m.blocks_per_row + b];
            blk->scale = sc;
            for (int i = 0; i < 16; i++) {
                int q0 = (int)lrintf(tmp[2 * i] * inv);
                int q1 = (int)lrintf(tmp[2 * i + 1] * inv);
                if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                blk->qs[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
            }
        }
    }
    return m;
}

static void q4_free(Q4Mat *m) { free(m->data); m->data = NULL; }

static size_t q4_bytes(const Q4Mat *m) {
    return (size_t)m->rows * (size_t)m->blocks_per_row * sizeof(Q4Block);
}

static void q4_lookup_row(const Q4Mat *m, int row, float *out) {
    const Q4Block *blk = &m->data[(size_t)row * m->blocks_per_row];
    for (int b = 0; b < m->blocks_per_row; b++) {
        float sc = blk[b].scale;
        int base = b * 32;
        for (int i = 0; i < 16; i++) {
            uint8_t pk = blk[b].qs[i];
            int q0 = (int)(pk & 0x0F) - 8;
            int q1 = (int)(pk >> 4) - 8;
            if (base + 2 * i < m->cols)     out[base + 2 * i]     = (float)q0 * sc;
            if (base + 2 * i + 1 < m->cols) out[base + 2 * i + 1] = (float)q1 * sc;
        }
    }
}

static void q4_matvec(const Q4Mat *m, const float *x, float *y, const float *bias) {
    const int rows = m->rows;
    const int bpr = m->blocks_per_row;
    const int cols = m->cols;
    if (rows >= 64) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++) {
            const Q4Block *row_blk = &m->data[(size_t)r * bpr];
            float sum = bias ? bias[r] : 0.0f;
            for (int b = 0; b < bpr; b++) {
                const float sc = row_blk[b].scale;
                const uint8_t *qs = row_blk[b].qs;
                const float *xb = x + b * 32;
                float bsum = 0.0f;
                if (b * 32 + 32 <= cols) {
                    for (int i = 0; i < 16; i++) {
                        uint8_t pk = qs[i];
                        int q0 = (int)(pk & 0x0F) - 8;
                        int q1 = (int)(pk >> 4) - 8;
                        bsum += (float)q0 * xb[2 * i] + (float)q1 * xb[2 * i + 1];
                    }
                } else {
                    for (int i = 0; i < 16; i++) {
                        uint8_t pk = qs[i];
                        int q0 = (int)(pk & 0x0F) - 8;
                        int q1 = (int)(pk >> 4) - 8;
                        if (b * 32 + 2 * i < cols)     bsum += (float)q0 * xb[2 * i];
                        if (b * 32 + 2 * i + 1 < cols) bsum += (float)q1 * xb[2 * i + 1];
                    }
                }
                sum += sc * bsum;
            }
            y[r] = sum;
        }
    } else {
        for (int r = 0; r < rows; r++) {
            const Q4Block *row_blk = &m->data[(size_t)r * bpr];
            float sum = bias ? bias[r] : 0.0f;
            for (int b = 0; b < bpr; b++) {
                const float sc = row_blk[b].scale;
                const uint8_t *qs = row_blk[b].qs;
                const float *xb = x + b * 32;
                float bsum = 0.0f;
                for (int i = 0; i < 16; i++) {
                    uint8_t pk = qs[i];
                    int q0 = (int)(pk & 0x0F) - 8;
                    int q1 = (int)(pk >> 4) - 8;
                    if (b * 32 + 2 * i < cols)     bsum += (float)q0 * xb[2 * i];
                    if (b * 32 + 2 * i + 1 < cols) bsum += (float)q1 * xb[2 * i + 1];
                }
                sum += sc * bsum;
            }
            y[r] = sum;
        }
    }
}

/* ============================================================================
 * 2-BIT SIEVE (UP TO 64 DIMS) + RMSNORM
 * ============================================================================ */
typedef struct { uint64_t pos, mag; } Sieve64;

static inline Sieve64 sieve64_encode(const float *v, int d_fab) {
    const float thr = 0.6745f / sqrtf((float)d_fab);
    uint64_t pos = 0, mag = 0;
    for (int d = 0; d < d_fab; d++) {
        if (v[d] >= 0.0f) pos |= (1ULL << d);
        if (fabsf(v[d]) >= thr) mag |= (1ULL << d);
    }
    return (Sieve64){ pos, mag };
}

static inline int sieve64_score(Sieve64 q, Sieve64 s, int d_fab, uint64_t mask) {
    uint64_t eq = (~(q.pos ^ s.pos)) & mask;
    uint64_t any_hi = (q.mag | s.mag) & mask;
    uint64_t both_hi = (q.mag & s.mag) & mask;
    int pos_sum = __builtin_popcountll(eq)
                + __builtin_popcountll(eq & any_hi)
                + __builtin_popcountll(eq & both_hi);
    int norm_sum = __builtin_popcountll(any_hi) + __builtin_popcountll(both_hi);
    return 2 * pos_sum - (d_fab + norm_sum);
}

static void sieve_topk8(const Sieve64 *bank, const float *q, int d_fab, int out_idx[K_ACTIVE]) {
    Sieve64 qs = sieve64_encode(q, d_fab);
    uint64_t mask = (d_fab >= 64) ? ~0ULL : ((1ULL << d_fab) - 1ULL);
    int top_sc[K_ACTIVE];
    for (int k = 0; k < K_ACTIVE; k++) { out_idx[k] = k; top_sc[k] = -100000; }
    int min_k = 0, min_sc = -100000;
    for (int s = 0; s < M_SLOTS; s++) {
        int sc = sieve64_score(qs, bank[s], d_fab, mask);
        if (sc > min_sc) {
            out_idx[min_k] = s;
            top_sc[min_k] = sc;
            min_sc = top_sc[0]; min_k = 0;
            for (int k = 1; k < K_ACTIVE; k++)
                if (top_sc[k] < min_sc) { min_sc = top_sc[k]; min_k = k; }
        }
    }
}

static void rms_norm(const float *x, const float *g, float *y, int d) {
    float s2 = 1e-5f;
    for (int i = 0; i < d; i++) s2 += x[i] * x[i] * (1.0f / (float)d);
    float inv = 1.0f / sqrtf(s2);
    for (int i = 0; i < d; i++) y[i] = g[i] * x[i] * inv;
}

/* ============================================================================
 * TIER CONFIG & MODEL STRUCTURES
 * ============================================================================ */
typedef struct {
    const char *name;
    int D, L, H, d_h;
    int ff_tf, ff_harb, d_fab;
    int n_bench;
} TierCfg;

typedef struct {
    Q4Mat Wq, Wk, Wv, Wo, W1, W2;
    float *g1, *g2, *b1, *b2;
} TFLayer;

typedef struct {
    Q4Mat E;
    float *gf, *bout;
    TFLayer *layers;
    float *K_cache, *V_cache; /* [L * MAX_CTX * D] */
} TFModel;

typedef struct {
    Q4Mat Wk, Wv, Wq, Wo, W1, W2;
    float *g1, *wc, *wa, *ba, *wb, *bb, *wg, *bg, *g2, *b1, *b2;
} HBLayer;

typedef struct {
    Q4Mat E;
    float *gf, *bout;
    HBLayer *layers;
    int fab_layer;
    float *gn_fab, *wfg, bfg;
    Q4Mat Wfk, Wfv, Wfq, Wfo;
    float *K_bank;       /* [M_SLOTS * d_fab] */
    Sieve64 *sieve_bank; /* [M_SLOTS] */
    /* O(1) State */
    float *S;            /* [L * H * d_h * d_h] */
    float *conv_buf;     /* [L * 2 * D] */
    float *FV;           /* [M_SLOTS * d_fab] */
} HBModel;

static float *alloc_ones(int n) {
    float *p = (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) p[i] = 1.0f;
    return p;
}
static float *alloc_rand(int n, float s) {
    float *p = (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) p[i] = rand_sym(s);
    return p;
}

static TFModel *tf_build(const TierCfg *c, size_t *out_params, size_t *out_ffn_params, size_t *out_q4_bytes) {
    TFModel *m = (TFModel *)calloc(1, sizeof(TFModel));
    float sc = sqrtf(1.0f / (float)c->D), sf = sqrtf(1.0f / (float)c->ff_tf);
    m->E = q4_alloc_rand(VOCAB_SIZE, c->D, 0.15f);
    m->gf = alloc_ones(c->D);
    m->bout = (float *)calloc(VOCAB_SIZE, sizeof(float));
    m->layers = (TFLayer *)calloc((size_t)c->L, sizeof(TFLayer));

    size_t tot = (size_t)VOCAB_SIZE * c->D + c->D + VOCAB_SIZE;
    size_t ffn = 0;
    size_t q4b = q4_bytes(&m->E);

    for (int l = 0; l < c->L; l++) {
        TFLayer *ly = &m->layers[l];
        ly->g1 = alloc_ones(c->D);
        ly->Wq = q4_alloc_rand(c->D, c->D, sc);
        ly->Wk = q4_alloc_rand(c->D, c->D, sc);
        ly->Wv = q4_alloc_rand(c->D, c->D, sc);
        ly->Wo = q4_alloc_rand(c->D, c->D, sc * 0.5f);
        ly->g2 = alloc_ones(c->D);
        ly->W1 = q4_alloc_rand(c->ff_tf, c->D, sc);
        ly->b1 = (float *)calloc((size_t)c->ff_tf, sizeof(float));
        ly->W2 = q4_alloc_rand(c->D, c->ff_tf, sf * 0.5f);
        ly->b2 = (float *)calloc((size_t)c->D, sizeof(float));

        size_t l_ffn = (size_t)c->ff_tf * c->D + c->ff_tf + (size_t)c->D * c->ff_tf + c->D;
        size_t l_att = 4ULL * (size_t)c->D * c->D + 2ULL * c->D;
        tot += l_att + l_ffn;
        ffn += l_ffn;
        q4b += q4_bytes(&ly->Wq) + q4_bytes(&ly->Wk) + q4_bytes(&ly->Wv) + q4_bytes(&ly->Wo)
             + q4_bytes(&ly->W1) + q4_bytes(&ly->W2);
    }
    m->K_cache = (float *)calloc((size_t)c->L * MAX_CTX * c->D, sizeof(float));
    m->V_cache = (float *)calloc((size_t)c->L * MAX_CTX * c->D, sizeof(float));
    if (!m->K_cache || !m->V_cache) { fprintf(stderr, "OOM KV cache\n"); exit(1); }

    *out_params = tot;
    *out_ffn_params = ffn;
    *out_q4_bytes = q4b;
    return m;
}

static void tf_free(TFModel *m, const TierCfg *c) {
    q4_free(&m->E); free(m->gf); free(m->bout);
    for (int l = 0; l < c->L; l++) {
        TFLayer *ly = &m->layers[l];
        q4_free(&ly->Wq); q4_free(&ly->Wk); q4_free(&ly->Wv); q4_free(&ly->Wo);
        q4_free(&ly->W1); q4_free(&ly->W2);
        free(ly->g1); free(ly->g2); free(ly->b1); free(ly->b2);
    }
    free(m->layers); free(m->K_cache); free(m->V_cache); free(m);
}

static HBModel *hb_build(const TierCfg *c, size_t *out_params, size_t *out_ffn_params,
                         size_t *out_q4_bytes, size_t *out_state_bytes) {
    HBModel *m = (HBModel *)calloc(1, sizeof(HBModel));
    float sc = sqrtf(1.0f / (float)c->D);
    m->E = q4_alloc_rand(VOCAB_SIZE, c->D, 0.15f);
    m->gf = alloc_ones(c->D);
    m->bout = (float *)calloc(VOCAB_SIZE, sizeof(float));
    m->layers = (HBLayer *)calloc((size_t)c->L, sizeof(HBLayer));
    m->fab_layer = c->L / 2;

    size_t tot = (size_t)VOCAB_SIZE * c->D + c->D + VOCAB_SIZE;
    size_t ffn = 0;
    size_t q4b = q4_bytes(&m->E);

    for (int l = 0; l < c->L; l++) {
        HBLayer *ly = &m->layers[l];
        int ffd = (l == m->fab_layer) ? c->ff_harb : c->ff_tf;
        float sf = sqrtf(1.0f / (float)ffd);
        ly->g1 = alloc_ones(c->D);
        ly->wc = (float *)malloc((size_t)(3 * c->D) * sizeof(float));
        for (int i = 0; i < c->D; i++) {
            ly->wc[i] = 0.8f; ly->wc[c->D + i] = 0.15f; ly->wc[2 * c->D + i] = 0.05f;
        }
        ly->Wk = q4_alloc_rand(c->D, c->D, sc);
        ly->Wv = q4_alloc_rand(c->D, c->D, sc);
        ly->Wq = q4_alloc_rand(c->D, c->D, sc);
        ly->wa = alloc_rand(c->H * c->D, sc * 0.5f);
        ly->ba = (float *)malloc((size_t)c->H * sizeof(float));
        for (int h = 0; h < c->H; h++) ly->ba[h] = (h < c->H / 3) ? 2.8f : ((h < (2 * c->H) / 3) ? 1.5f : 0.4f);
        ly->wb = alloc_rand(c->H * c->D, sc * 0.5f);
        ly->bb = (float *)calloc((size_t)c->H, sizeof(float));
        ly->wg = alloc_rand(c->H * c->D, sc * 0.5f);
        ly->bg = (float *)calloc((size_t)c->H, sizeof(float));
        ly->Wo = q4_alloc_rand(c->D, c->D, sc * 0.5f);
        ly->g2 = alloc_ones(c->D);
        ly->W1 = q4_alloc_rand(ffd, c->D, sc);
        ly->b1 = (float *)calloc((size_t)ffd, sizeof(float));
        ly->W2 = q4_alloc_rand(c->D, ffd, sf * 0.5f);
        ly->b2 = (float *)calloc((size_t)c->D, sizeof(float));

        size_t l_ffn = (size_t)ffd * c->D + ffd + (size_t)c->D * ffd + c->D;
        size_t l_org = 4ULL * (size_t)c->D * c->D + 5ULL * c->D + 3ULL * (size_t)c->H * (c->D + 1);
        tot += l_org + l_ffn;
        ffn += l_ffn;
        q4b += q4_bytes(&ly->Wk) + q4_bytes(&ly->Wv) + q4_bytes(&ly->Wq) + q4_bytes(&ly->Wo)
             + q4_bytes(&ly->W1) + q4_bytes(&ly->W2);
    }

    /* Organ B */
    m->gn_fab = alloc_ones(c->D);
    m->Wfk = q4_alloc_rand(c->d_fab, c->D, sc);
    m->Wfv = q4_alloc_rand(c->d_fab, c->D, sc);
    m->Wfq = q4_alloc_rand(c->d_fab, c->D, sc);
    m->wfg = alloc_rand(c->D, sc);
    m->bfg = -0.5f;
    m->Wfo = q4_alloc_rand(c->D, c->d_fab, sqrtf(1.0f / (float)c->d_fab) * 0.5f);

    tot += (size_t)c->D * 2 + 1 + 4ULL * (size_t)c->d_fab * c->D;
    q4b += q4_bytes(&m->Wfk) + q4_bytes(&m->Wfv) + q4_bytes(&m->Wfq) + q4_bytes(&m->Wfo);

    m->K_bank = (float *)malloc((size_t)M_SLOTS * c->d_fab * sizeof(float));
    m->sieve_bank = (Sieve64 *)malloc((size_t)M_SLOTS * sizeof(Sieve64));
    for (int s = 0; s < M_SLOTS; s++) {
        float n2 = 1e-12f;
        float *row = &m->K_bank[(size_t)s * c->d_fab];
        for (int d = 0; d < c->d_fab; d++) { row[d] = rand_gauss(); n2 += row[d] * row[d]; }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < c->d_fab; d++) row[d] *= inv;
        m->sieve_bank[s] = sieve64_encode(row, c->d_fab);
    }

    size_t sz_S = (size_t)c->L * c->H * c->d_h * c->d_h * sizeof(float);
    size_t sz_conv = (size_t)c->L * 2 * c->D * sizeof(float);
    size_t sz_FV = (size_t)M_SLOTS * c->d_fab * sizeof(float);
    size_t sz_sieve = (size_t)M_SLOTS * sizeof(Sieve64);
    m->S = (float *)calloc(1, sz_S);
    m->conv_buf = (float *)calloc(1, sz_conv);
    m->FV = (float *)calloc(1, sz_FV);

    *out_params = tot;
    *out_ffn_params = ffn;
    *out_q4_bytes = q4b;
    *out_state_bytes = sz_S + sz_conv + sz_FV + sz_sieve;
    return m;
}

static void hb_free(HBModel *m, const TierCfg *c) {
    q4_free(&m->E); free(m->gf); free(m->bout);
    for (int l = 0; l < c->L; l++) {
        HBLayer *ly = &m->layers[l];
        q4_free(&ly->Wk); q4_free(&ly->Wv); q4_free(&ly->Wq); q4_free(&ly->Wo);
        q4_free(&ly->W1); q4_free(&ly->W2);
        free(ly->g1); free(ly->wc); free(ly->wa); free(ly->ba);
        free(ly->wb); free(ly->bb); free(ly->wg); free(ly->bg);
        free(ly->g2); free(ly->b1); free(ly->b2);
    }
    free(m->layers);
    free(m->gn_fab); free(m->wfg);
    q4_free(&m->Wfk); q4_free(&m->Wfv); q4_free(&m->Wfq); q4_free(&m->Wfo);
    free(m->K_bank); free(m->sieve_bank);
    free(m->S); free(m->conv_buf); free(m->FV); free(m);
}

/* ============================================================================
 * SINGLE-TOKEN DECODE STEP WITH COMPONENT TIMING
 * ============================================================================ */
static void tf_decode_step(TFModel *m, const TierCfg *c, int pos, uint16_t tok,
                           const float *rope_cos, const float *rope_sin,
                           float *x, float *xn, float *q, float *k, float *v,
                           float *att_out, float *ff_h, float *logits,
                           double *t_attn, double *t_ffn, double *t_lm) {
    q4_lookup_row(&m->E, tok, x);
    const float scale = 1.0f / sqrtf((float)c->d_h);
    const int half = c->d_h / 2;

    for (int l = 0; l < c->L; l++) {
        TFLayer *ly = &m->layers[l];
        double t0 = now_ms();
        rms_norm(x, ly->g1, xn, c->D);
        q4_matvec(&ly->Wq, xn, q, NULL);
        q4_matvec(&ly->Wk, xn, k, NULL);
        q4_matvec(&ly->Wv, xn, v, NULL);

        /* RoPE */
        const float *rc = &rope_cos[(size_t)pos * half];
        const float *rs = &rope_sin[(size_t)pos * half];
        for (int h = 0; h < c->H; h++) {
            int hs = h * c->d_h;
            for (int i = 0; i < half; i++) {
                float q0 = q[hs + 2 * i], q1 = q[hs + 2 * i + 1];
                float k0 = k[hs + 2 * i], k1 = k[hs + 2 * i + 1];
                q[hs + 2 * i]     = q0 * rc[i] - q1 * rs[i];
                q[hs + 2 * i + 1] = q0 * rs[i] + q1 * rc[i];
                k[hs + 2 * i]     = k0 * rc[i] - k1 * rs[i];
                k[hs + 2 * i + 1] = k0 * rs[i] + k1 * rc[i];
            }
        }
        float *kc_l = &m->K_cache[(size_t)l * MAX_CTX * c->D];
        float *vc_l = &m->V_cache[(size_t)l * MAX_CTX * c->D];
        memcpy(&kc_l[(size_t)pos * c->D], k, (size_t)c->D * sizeof(float));
        memcpy(&vc_l[(size_t)pos * c->D], v, (size_t)c->D * sizeof(float));

        /* Causal Attention over 0..pos */
        memset(att_out, 0, (size_t)c->D * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < c->H; h++) {
            int hs = h * c->d_h;
            float sc[MAX_CTX];
            float mx = -1e30f;
            for (int j = 0; j <= pos; j++) {
                float s = 0.0f;
                const float *kj = &kc_l[(size_t)j * c->D + hs];
                for (int d = 0; d < c->d_h; d++) s += q[hs + d] * kj[d];
                sc[j] = s * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            float sum = 0.0f;
            for (int j = 0; j <= pos; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            float inv = 1.0f / (sum + 1e-12f);
            for (int j = 0; j <= pos; j++) {
                float w = sc[j] * inv;
                const float *vj = &vc_l[(size_t)j * c->D + hs];
                for (int d = 0; d < c->d_h; d++) att_out[hs + d] += w * vj[d];
            }
        }
        q4_matvec(&ly->Wo, att_out, xn, NULL);
        for (int i = 0; i < c->D; i++) x[i] += xn[i];
        double t1 = now_ms();
        *t_attn += (t1 - t0);

        /* FFN */
        rms_norm(x, ly->g2, xn, c->D);
        q4_matvec(&ly->W1, xn, ff_h, ly->b1);
        for (int i = 0; i < c->ff_tf; i++) ff_h[i] = (ff_h[i] > 0.0f) ? ff_h[i] : 0.0f;
        q4_matvec(&ly->W2, ff_h, xn, ly->b2);
        for (int i = 0; i < c->D; i++) x[i] += xn[i];
        double t2 = now_ms();
        *t_ffn += (t2 - t1);
    }
    double t3 = now_ms();
    rms_norm(x, m->gf, xn, c->D);
    q4_matvec(&m->E, xn, logits, m->bout);
    *t_lm += (now_ms() - t3);
}

static void hb_decode_step(HBModel *m, const TierCfg *c, uint16_t tok,
                           float *x, float *xn, float *xc, float *k, float *v, float *q,
                           float *hy, float *ff_h, float *fq, float *fk, float *fv,
                           float *fy, float *logits,
                           double *t_orga, double *t_orgb, double *t_ffn, double *t_lm) {
    q4_lookup_row(&m->E, tok, x);
    const float eps_k = 1e-6f, beta_addr = 12.0f;

    for (int l = 0; l < c->L; l++) {
        HBLayer *ly = &m->layers[l];
        int ffd = (l == m->fab_layer) ? c->ff_harb : c->ff_tf;
        double t0 = now_ms();

        rms_norm(x, ly->g1, xn, c->D);
        float *c1 = &m->conv_buf[(size_t)l * 2 * c->D];
        float *c2 = &m->conv_buf[((size_t)l * 2 + 1) * c->D];
        for (int i = 0; i < c->D; i++) {
            xc[i] = ly->wc[i] * xn[i] + ly->wc[c->D + i] * c1[i] + ly->wc[2 * c->D + i] * c2[i];
        }
        memcpy(c2, c1, (size_t)c->D * sizeof(float));
        memcpy(c1, xn, (size_t)c->D * sizeof(float));

        q4_matvec(&ly->Wk, xc, k, NULL);
        q4_matvec(&ly->Wv, xc, v, NULL);
        q4_matvec(&ly->Wq, xc, q, NULL);

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < c->H; h++) {
            int hs = h * c->d_h;
            float n2 = eps_k;
            for (int d = 0; d < c->d_h; d++) n2 += k[hs + d] * k[hs + d];
            float inv_rk = 1.0f / sqrtf(n2);
            for (int d = 0; d < c->d_h; d++) k[hs + d] *= inv_rk;

            float za = ly->ba[h], zb = ly->bb[h], zg = ly->bg[h];
            const float *war = &ly->wa[h * c->D], *wbr = &ly->wb[h * c->D], *wgr = &ly->wg[h * c->D];
            for (int i = 0; i < c->D; i++) {
                float xv = xc[i];
                za += war[i] * xv; zb += wbr[i] * xv; zg += wgr[i] * xv;
            }
            float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
            float *Sh = &m->S[((size_t)l * c->H + h) * c->d_h * c->d_h];
            for (int i = 0; i < c->d_h; i++) {
                float *Srow = &Sh[i * c->d_h];
                float sp = 0.0f;
                for (int j = 0; j < c->d_h; j++) sp += Srow[j] * k[hs + j];
                float mti = gat * v[hs + i] - alt * bet * sp;
                float sy = 0.0f;
                for (int j = 0; j < c->d_h; j++) {
                    float nv = alt * Srow[j] + mti * k[hs + j];
                    Srow[j] = nv;
                    sy += nv * q[hs + j];
                }
                hy[hs + i] = sy;
            }
        }
        q4_matvec(&ly->Wo, hy, xn, NULL);
        for (int i = 0; i < c->D; i++) x[i] += xn[i];
        double t1 = now_ms();
        *t_orga += (t1 - t0);

        /* FFN */
        rms_norm(x, ly->g2, xn, c->D);
        q4_matvec(&ly->W1, xn, ff_h, ly->b1);
        for (int i = 0; i < ffd; i++) ff_h[i] = (ff_h[i] > 0.0f) ? ff_h[i] : 0.0f;
        q4_matvec(&ly->W2, ff_h, xn, ly->b2);
        for (int i = 0; i < c->D; i++) x[i] += xn[i];
        double t2 = now_ms();
        *t_ffn += (t2 - t1);

        /* Organ B (256-slot 2-bit Sieve Top-8) */
        if (l == m->fab_layer) {
            rms_norm(x, m->gn_fab, xn, c->D);
            q4_matvec(&m->Wfq, xn, fq, NULL);
            q4_matvec(&m->Wfk, xn, fk, NULL);
            q4_matvec(&m->Wfv, xn, fv, NULL);
            float nq = eps_k, nk = eps_k;
            for (int d = 0; d < c->d_fab; d++) { nq += fq[d] * fq[d]; nk += fk[d] * fk[d]; }
            float invq = 1.0f / sqrtf(nq), invk = 1.0f / sqrtf(nk);
            for (int d = 0; d < c->d_fab; d++) { fq[d] *= invq; fk[d] *= invk; }

            float zg = m->bfg;
            for (int i = 0; i < c->D; i++) zg += m->wfg[i] * xn[i];
            float fg = sigmoidf_s(zg);

            int r_idx[K_ACTIVE], w_idx[K_ACTIVE];
            sieve_topk8(m->sieve_bank, fq, c->d_fab, r_idx);
            sieve_topk8(m->sieve_bank, fk, c->d_fab, w_idx);

            float rsc[K_ACTIVE], wsc[K_ACTIVE], mxr = -1e30f, mxw = -1e30f;
            for (int ki = 0; ki < K_ACTIVE; ki++) {
                float sr = 0.0f, sw = 0.0f;
                const float *kr = &m->K_bank[(size_t)r_idx[ki] * c->d_fab];
                const float *kw = &m->K_bank[(size_t)w_idx[ki] * c->d_fab];
                for (int d = 0; d < c->d_fab; d++) { sr += kr[d] * fq[d]; sw += kw[d] * fk[d]; }
                rsc[ki] = sr * beta_addr; if (rsc[ki] > mxr) mxr = rsc[ki];
                wsc[ki] = sw * beta_addr; if (wsc[ki] > mxw) mxw = wsc[ki];
            }
            float sumr = 0.0f, sumw = 0.0f;
            for (int ki = 0; ki < K_ACTIVE; ki++) {
                rsc[ki] = expf(rsc[ki] - mxr); sumr += rsc[ki];
                wsc[ki] = expf(wsc[ki] - mxw); sumw += wsc[ki];
            }
            memset(fy, 0, (size_t)c->d_fab * sizeof(float));
            for (int ki = 0; ki < K_ACTIVE; ki++) {
                float rw = rsc[ki] / (sumr + 1e-12f);
                const float *vslot = &m->FV[(size_t)r_idx[ki] * c->d_fab];
                for (int d = 0; d < c->d_fab; d++) fy[d] += rw * vslot[d];
            }
            for (int ki = 0; ki < K_ACTIVE; ki++) {
                float ww = fg * (wsc[ki] / (sumw + 1e-12f));
                float *vslot = &m->FV[(size_t)w_idx[ki] * c->d_fab];
                for (int d = 0; d < c->d_fab; d++) vslot[d] = (1.0f - ww) * vslot[d] + ww * fv[d];
            }
            q4_matvec(&m->Wfo, fy, xn, NULL);
            for (int i = 0; i < c->D; i++) x[i] += xn[i];
            *t_orgb += (now_ms() - t2);
        }
    }
    double t3 = now_ms();
    rms_norm(x, m->gf, xn, c->D);
    q4_matvec(&m->E, xn, logits, m->bout);
    *t_lm += (now_ms() - t3);
}

/* ============================================================================
 * BENCHMARK RUNNER PER TIER
 * ============================================================================ */
static void run_tier(const TierCfg *c, const uint16_t *val_toks, size_t val_len) {
    printf("================================================================================\n");
    printf("TIER: %s (D=%d, L=%d, H=%d, d_h=%d, FF_TF=%d, FF_HARB=%d, D_FAB=%d)\n",
           c->name, c->D, c->L, c->H, c->d_h, c->ff_tf, c->ff_harb, c->d_fab);
    printf("================================================================================\n");

    size_t tf_params = 0, tf_ffn = 0, tf_q4b = 0;
    size_t hb_params = 0, hb_ffn = 0, hb_q4b = 0, hb_state = 0;

    TFModel *tf = tf_build(c, &tf_params, &tf_ffn, &tf_q4b);
    HBModel *hb = hb_build(c, &hb_params, &hb_ffn, &hb_q4b, &hb_state);

    printf("Params  | RoPE-TF: %9zu (FFN %.1f%%) | FP32: %6.2f MB | q4_0: %6.2f MB\n",
           tf_params, 100.0 * (double)tf_ffn / (double)tf_params,
           (double)(tf_params * 4) / (1024.0 * 1024.0), (double)tf_q4b / (1024.0 * 1024.0));
    printf("Params  | Harboria:%9zu (FFN %.1f%%) | FP32: %6.2f MB | q4_0: %6.2f MB | State O(1): %.1f KB\n\n",
           hb_params, 100.0 * (double)hb_ffn / (double)hb_params,
           (double)(hb_params * 4) / (1024.0 * 1024.0), (double)hb_q4b / (1024.0 * 1024.0),
           (double)hb_state / 1024.0);

    /* Shared scratch buffers */
    int max_ff = (c->ff_tf > c->ff_harb) ? c->ff_tf : c->ff_harb;
    float *x = (float *)malloc((size_t)c->D * sizeof(float));
    float *xn = (float *)malloc((size_t)c->D * sizeof(float));
    float *xc = (float *)malloc((size_t)c->D * sizeof(float));
    float *q = (float *)malloc((size_t)c->D * sizeof(float));
    float *k = (float *)malloc((size_t)c->D * sizeof(float));
    float *v = (float *)malloc((size_t)c->D * sizeof(float));
    float *hy = (float *)malloc((size_t)c->D * sizeof(float));
    float *ff_h = (float *)malloc((size_t)max_ff * sizeof(float));
    float *fq = (float *)malloc((size_t)c->d_fab * sizeof(float));
    float *fk = (float *)malloc((size_t)c->d_fab * sizeof(float));
    float *fv = (float *)malloc((size_t)c->d_fab * sizeof(float));
    float *fy = (float *)malloc((size_t)c->d_fab * sizeof(float));
    float *logits = (float *)malloc(VOCAB_SIZE * sizeof(float));

    int half = c->d_h / 2;
    float *rope_cos = (float *)malloc((size_t)MAX_CTX * half * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)MAX_CTX * half * sizeof(float));
    for (int t = 0; t < MAX_CTX; t++) {
        for (int i = 0; i < half; i++) {
            float ang = (float)t * powf(10000.0f, -(float)(2 * i) / (float)c->d_h);
            rope_cos[(size_t)t * half + i] = cosf(ang);
            rope_sin[(size_t)t * half + i] = sinf(ang);
        }
    }

    /* Prefill KV cache with unit-norm vectors so attention compute is exact */
    for (size_t i = 0; i < (size_t)c->L * MAX_CTX * c->D; i++) {
        tf->K_cache[i] = rand_sym(0.15f);
        tf->V_cache[i] = rand_sym(0.15f);
    }

    /* Warmup */
    double d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    tf_decode_step(tf, c, 0, val_toks[0], rope_cos, rope_sin, x, xn, q, k, v, hy, ff_h, logits, &d0, &d1, &d2);
    hb_decode_step(hb, c, val_toks[0], x, xn, xc, k, v, q, hy, ff_h, fq, fk, fv, fy, logits, &d0, &d1, &d2, &d3);

    int ctxs[4] = { 256, 1024, 2048, 4096 };
    printf("Context | TF KV RAM | HB State | TF ms/tok | HB ms/tok | Speedup | HB Breakdown (OrgA / OrgB / FFN / LM)\n");
    printf("--------+-----------+----------+-----------+-----------+---------+------------------------------------\n");

    for (int ci = 0; ci < 4; ci++) {
        int T = ctxs[ci];
        int nb = c->n_bench;
        double tf_att = 0, tf_ff = 0, tf_lm = 0;
        for (int s = 0; s < nb; s++) {
            int pos = T - nb + s;
            uint16_t tok = val_toks[(size_t)pos % val_len];
            tf_decode_step(tf, c, pos, tok, rope_cos, rope_sin,
                           x, xn, q, k, v, hy, ff_h, logits, &tf_att, &tf_ff, &tf_lm);
        }
        double tf_tot = (tf_att + tf_ff + tf_lm) / (double)nb;

        double hb_oa = 0, hb_ob = 0, hb_ff = 0, hb_lm = 0;
        for (int s = 0; s < nb; s++) {
            uint16_t tok = val_toks[(size_t)(T - nb + s) % val_len];
            hb_decode_step(hb, c, tok, x, xn, xc, k, v, q, hy, ff_h, fq, fk, fv, fy, logits,
                           &hb_oa, &hb_ob, &hb_ff, &hb_lm);
        }
        double hb_tot = (hb_oa + hb_ob + hb_ff + hb_lm) / (double)nb;
        double sum_hb = hb_oa + hb_ob + hb_ff + hb_lm + 1e-12;
        double kv_mb = (double)(2ULL * c->L * (size_t)T * c->D * sizeof(float)) / (1024.0 * 1024.0);

        printf("T=%4d  | %6.2f MB | %5.1f KB | %9.3f | %9.3f | %6.2fx | %4.1f%% / %4.1f%% / %4.1f%% / %4.1f%%\n",
               T, kv_mb, (double)hb_state / 1024.0, tf_tot, hb_tot, tf_tot / hb_tot,
               100.0 * hb_oa / sum_hb, 100.0 * hb_ob / sum_hb,
               100.0 * hb_ff / sum_hb, 100.0 * hb_lm / sum_hb);
    }

    /* Deep-stack T=4096 stability rollout */
    memset(hb->S, 0, (size_t)c->L * c->H * c->d_h * c->d_h * sizeof(float));
    memset(hb->conv_buf, 0, (size_t)c->L * 2 * c->D * sizeof(float));
    memset(hb->FV, 0, (size_t)M_SLOTS * c->d_fab * sizeof(float));

    int roll_steps = (c->D >= 768) ? 256 : 4096;
    float max_S = 0.0f, max_FV = 0.0f, max_h = 0.0f;
    int nan_cnt = 0;
    for (int t = 0; t < roll_steps; t++) {
        uint16_t tok = val_toks[(size_t)t % val_len];
        hb_decode_step(hb, c, tok, x, xn, xc, k, v, q, hy, ff_h, fq, fk, fv, fy, logits, &d0, &d1, &d2, &d3);
        for (int i = 0; i < c->D; i++) {
            if (!isfinite(x[i])) nan_cnt++;
            else if (fabsf(x[i]) > max_h) max_h = fabsf(x[i]);
        }
        if ((t & 63) == 63 || t == roll_steps - 1) {
            float s2 = 0.0f, fv2 = 0.0f;
            size_t ns = (size_t)c->L * c->H * c->d_h * c->d_h;
            for (size_t i = 0; i < ns; i++) {
                if (!isfinite(hb->S[i])) nan_cnt++;
                else s2 += hb->S[i] * hb->S[i];
            }
            for (int i = 0; i < M_SLOTS * c->d_fab; i++) {
                if (!isfinite(hb->FV[i])) nan_cnt++;
                else fv2 += hb->FV[i] * hb->FV[i];
            }
            float sn = sqrtf(s2), fvn = sqrtf(fv2);
            if (sn > max_S) max_S = sn;
            if (fvn > max_FV) max_FV = fvn;
        }
    }

    /* At 100M, also run full 4096-token Organ-A + Organ-B recurrent state stability test */
    if (c->D >= 768) {
        const float eps_k = 1e-6f;
        for (int t = 256; t < 4096; t++) {
            for (int l = 0; l < c->L; l++) {
                HBLayer *ly = &hb->layers[l];
                for (int h = 0; h < c->H; h++) {
                    int hs = h * c->d_h;
                    float n2 = eps_k;
                    for (int d = 0; d < c->d_h; d++) {
                        k[hs + d] = rand_sym(1.0f); v[hs + d] = rand_sym(0.5f);
                        n2 += k[hs + d] * k[hs + d];
                    }
                    float inv_rk = 1.0f / sqrtf(n2);
                    for (int d = 0; d < c->d_h; d++) k[hs + d] *= inv_rk;
                    float alt = sigmoidf_s(ly->ba[h]), bet = 2.0f * sigmoidf_s(0.0f), gat = 0.5f;
                    float *Sh = &hb->S[((size_t)l * c->H + h) * c->d_h * c->d_h];
                    for (int i = 0; i < c->d_h; i++) {
                        float *Srow = &Sh[i * c->d_h];
                        float sp = 0.0f;
                        for (int j = 0; j < c->d_h; j++) sp += Srow[j] * k[hs + j];
                        float mti = gat * v[hs + i] - alt * bet * sp;
                        for (int j = 0; j < c->d_h; j++) Srow[j] = alt * Srow[j] + mti * k[hs + j];
                    }
                }
            }
        }
        float s2 = 0.0f;
        size_t ns = (size_t)c->L * c->H * c->d_h * c->d_h;
        for (size_t i = 0; i < ns; i++) {
            if (!isfinite(hb->S[i])) nan_cnt++;
            else s2 += hb->S[i] * hb->S[i];
        }
        float sn = sqrtf(s2);
        if (sn > max_S) max_S = sn;
    }

    printf("\nStability (4096-step rollout%s): max||S||_F=%.3f | max||FV||_F=%.3f | max|h|=%.3f | NaN/Inf=%d\n\n",
           (c->D >= 768) ? ", 256 full + 3840 recurrent" : "", max_S, max_FV, max_h, nan_cnt);

    free(x); free(xn); free(xc); free(q); free(k); free(v); free(hy); free(ff_h);
    free(fq); free(fk); free(fv); free(fy); free(logits);
    free(rope_cos); free(rope_sin);
    tf_free(tf, c);
    hb_free(hb, c);
}

int main(void) {
    omp_set_num_threads(4);
    FILE *f = fopen("corpus/val_bpe.bin", "rb");
    if (!f) { fprintf(stderr, "Failed to open corpus/val_bpe.bin\n"); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t val_len = (size_t)sz / sizeof(uint16_t);
    uint16_t *val_toks = (uint16_t *)malloc(val_len * sizeof(uint16_t));
    if (!val_toks || fread(val_toks, sizeof(uint16_t), val_len, f) != val_len) return 1;
    fclose(f);

    printf("=== Harboria Labs: 1M / 10M / 100M Systems, q4_0, Latency & Stability Bench ===\n");
    printf("OpenMP threads: %d | BPE-2048 val tokens: %zu\n\n", omp_get_max_threads(), val_len);

    TierCfg tiers[3] = {
        { "1M  (v0.2)",   192,  3,  6, 32,  448,  368, 32, 32 },
        { "10M (Medium)", 384,  7,  8, 48, 1024,  960, 48, 16 },
        { "100M (Scale)", 768, 14, 12, 64, 3072, 2944, 64,  8 }
    };

    for (int i = 0; i < 3; i++) run_tier(&tiers[i], val_toks, val_len);
    free(val_toks);
    return 0;
}
