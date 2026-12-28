#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Harboria v0.4 (3-Seed Real-Corpus Test): Givens-CRF + Leaner OA-2 Organ A
 * Tests our two newest winning components inside the real BPE-2048 language model:
 *   1. v0.2 Baseline   : Dense Organ A + Dense FFN (reference)
 *   2. v0.3 HW-CRF v2  : Dense Organ A + FWHT-Wave + SieveD Top-32 FFN
 *   3. v0.4a Givens-CRF: Dense Organ A + Local-Givens (energy-preserving) + SieveD Top-32 FFN
 *   4. v0.4b Full v0.4 : Leaner OA-2 Organ A (Wave-KQ + 16x16 L1-hot state) + Givens-CRF FFN
 *
 * Includes 3 distinct seeds, exact finite-diff gradient checks on startup,
 * unseen val_bpe.bin evaluation at T=128 (1x), T=512 (4x), T=1024 (8x),
 * state RAM, param count, and CPU decode speed (us/tok).
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_v04_givens_oa2.c -lm -o harboria_v04_givens_oa2
 * Run:     ./harboria_v04_givens_oa2 [--steps 100]
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define VOCAB_SIZE    2048
#define D_MODEL       192
#define N_LAYERS      3
#define MAX_HEADS     12   /* 6 heads (d_h=32) for Dense OA, or 12 sub-heads (d_h=16) for OA-2 */
#define FF_FULL       448
#define FF_FAB        368
#define M_SLOTS       256
#define D_FAB         32
#define K_ACTIVE      8
#define K_RES         32
#define GIV_LAYERS    2    /* 2 staggered energy-preserving rotation layers per FFN (fast + strong) */
#define D_WORDS       (D_MODEL / 64) /* 3 */

#define T_TRAIN       128
#define MAX_EVAL_T    1024
#define DEFAULT_STEPS 100
#define LOG_EVERY     50
#define BATCH_SIZE    4
#define LAMBDA_MAX    0.010f
#define N_SEEDS       3

typedef enum {
    M_V02_DENSE = 0,
    M_V03_HWCRF = 1,
    M_V04A_GIV  = 2,
    M_V04B_FULL = 3
} ModelVariant;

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
static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * BPE CORPUS & VOCABULARY
 * ============================================================================ */
typedef struct { uint16_t *toks; size_t len; } BPECorpus;
typedef struct { int n_vocab; uint16_t len[VOCAB_SIZE]; uint8_t *str[VOCAB_SIZE]; } BPEVocab;

static BPECorpus load_bpe_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(uint16_t);
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf || fread(buf, sizeof(uint16_t), n, f) != n) exit(1);
    fclose(f);
    return (BPECorpus){ buf, n };
}
static BPEVocab load_bpe_vocab(const char *path) {
    BPEVocab v; memset(&v, 0, sizeof(v));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    uint16_t nv = 0;
    if (fread(&nv, sizeof(uint16_t), 1, f) != 1 || nv != VOCAB_SIZE) exit(1);
    v.n_vocab = nv;
    for (int i = 0; i < nv; i++) {
        uint16_t l = 0;
        if (fread(&l, sizeof(uint16_t), 1, f) != 1) exit(1);
        v.len[i] = l;
        v.str[i] = (uint8_t *)malloc((size_t)l + 1);
        if (fread(v.str[i], 1, l, f) != l) exit(1);
        v.str[i][l] = 0;
    }
    fclose(f);
    return v;
}
static void free_bpe_vocab(BPEVocab *v) { for (int i = 0; i < v->n_vocab; i++) free(v->str[i]); }
static size_t count_bytes(const BPEVocab *v, const uint16_t *toks, int T) {
    size_t b = 0; for (int t = 1; t < T; t++) b += v->len[toks[t]]; return b ? b : 1;
}

/* ============================================================================
 * ORTHOGONAL WAVE TRANSFORM W_D (D=192 = 3*64) & 2-BIT SIEVE
 * ============================================================================ */
static void fwht_block(float *v, int P) {
    for (int len = 1; len < P; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < P; i += step) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
        }
    }
    float inv_sq = 1.0f / sqrtf((float)P);
    for (int i = 0; i < P; i++) v[i] *= inv_sq;
}
static void householder3_mix(float *v, int P) {
    const float c = 2.0f / 3.0f;
    for (int i = 0; i < P; i++) {
        float s = c * (v[i] + v[P + i] + v[2 * P + i]);
        v[i] -= s; v[P + i] -= s; v[2 * P + i] -= s;
    }
}
static void wave_fwd(const float *in, float *out) {
    const int P = D_MODEL / 3;
    if (out != in) memcpy(out, in, D_MODEL * sizeof(float));
    fwht_block(out, P); fwht_block(out + P, P); fwht_block(out + 2 * P, P);
    householder3_mix(out, P);
}
static void wave_bwd(const float *in, float *out) {
    const int P = D_MODEL / 3;
    if (out != in) memcpy(out, in, D_MODEL * sizeof(float));
    householder3_mix(out, P);
    fwht_block(out, P); fwht_block(out + P, P); fwht_block(out + 2 * P, P);
}

/* Wave-KQ projection forward & backward: y = d2 * W_D(d1 * x) */
static void wave_kq_fwd(const float x[D_MODEL], const float d1[D_MODEL], const float d2[D_MODEL], float y[D_MODEL]) {
    float tmp[D_MODEL];
    for (int i = 0; i < D_MODEL; i++) tmp[i] = d1[i] * x[i];
    wave_fwd(tmp, y);
    for (int i = 0; i < D_MODEL; i++) y[i] *= d2[i];
}
static void wave_kq_bwd(const float x[D_MODEL], const float d1[D_MODEL], const float d2[D_MODEL],
                        const float dy[D_MODEL], float gd1[D_MODEL], float gd2[D_MODEL], float dx[D_MODEL]) {
    float tmp[D_MODEL], wback[D_MODEL], fwd_unscaled[D_MODEL];
    for (int i = 0; i < D_MODEL; i++) tmp[i] = d1[i] * x[i];
    wave_fwd(tmp, fwd_unscaled);
    for (int i = 0; i < D_MODEL; i++) {
        gd2[i] += dy[i] * fwd_unscaled[i];
        tmp[i] = dy[i] * d2[i];
    }
    wave_bwd(tmp, wback);
    for (int i = 0; i < D_MODEL; i++) {
        gd1[i] += wback[i] * x[i];
        dx[i] += wback[i] * d1[i];
    }
}

/* Local energy-preserving Givens pairing (GIV_LAYERS = 2 staggered layers) */
static inline void giv_pair(int l, int p, int *i0, int *i1) {
    if (l == 0) { *i0 = 2 * p; *i1 = 2 * p + 1; }
    else        { *i0 = p; *i1 = p + (D_MODEL / 2); }
}

typedef struct { uint32_t pos, mag; } Sieve32;
typedef struct { uint64_t pos[D_WORDS], mag[D_WORDS]; } Sieve192;

static float K_bank[M_SLOTS][D_FAB];
static Sieve32 sieve_bank[M_SLOTS];

static inline Sieve32 sieve32_encode(const float v[D_FAB]) {
    const float thr = 0.6745f / 5.656854f;
    uint32_t pos = 0, mag = 0;
    for (int d = 0; d < D_FAB; d++) {
        if (v[d] >= 0.0f) pos |= (1U << d);
        if (fabsf(v[d]) >= thr) mag |= (1U << d);
    }
    return (Sieve32){ pos, mag };
}
static inline int sieve32_score(Sieve32 q, Sieve32 s) {
    uint32_t eq = ~(q.pos ^ s.pos), any_hi = q.mag | s.mag, both_hi = q.mag & s.mag;
    int pos_sum = __builtin_popcount(eq) + __builtin_popcount(eq & any_hi) + __builtin_popcount(eq & both_hi);
    int norm_sum = __builtin_popcount(any_hi) + __builtin_popcount(both_hi);
    return 2 * pos_sum - (D_FAB + norm_sum);
}
static void sieve_topk8(const float q[D_FAB], int out_idx[K_ACTIVE]) {
    Sieve32 qs = sieve32_encode(q);
    int top_sc[K_ACTIVE];
    for (int k = 0; k < K_ACTIVE; k++) { out_idx[k] = k; top_sc[k] = -100000; }
    int min_k = 0, min_sc = -100000;
    for (int s = 0; s < M_SLOTS; s++) {
        int sc = sieve32_score(qs, sieve_bank[s]);
        if (sc > min_sc) {
            out_idx[min_k] = s; top_sc[min_k] = sc;
            min_sc = top_sc[0]; min_k = 0;
            for (int k = 1; k < K_ACTIVE; k++) if (top_sc[k] < min_sc) { min_sc = top_sc[k]; min_k = k; }
        }
    }
}
static inline Sieve192 sieve192_encode(const float v[D_MODEL]) {
    Sieve192 sk; memset(&sk, 0, sizeof(sk));
    float s2 = 1e-12f; for (int d = 0; d < D_MODEL; d++) s2 += v[d] * v[d];
    float thr = 0.6745f * sqrtf(s2 / (float)D_MODEL);
    for (int d = 0; d < D_MODEL; d++) {
        int w = d >> 6, bit = d & 63;
        if (v[d] >= 0.0f) sk.pos[w] |= (1ULL << bit);
        if (fabsf(v[d]) >= thr) sk.mag[w] |= (1ULL << bit);
    }
    return sk;
}
static inline int sieve192_score(const Sieve192 *q, const Sieve192 *s) {
    int pos_sum = 0, norm_sum = 0;
    for (int w = 0; w < D_WORDS; w++) {
        uint64_t eq = ~(q->pos[w] ^ s->pos[w]), any_hi = q->mag[w] | s->mag[w], both_hi = q->mag[w] & s->mag[w];
        pos_sum += __builtin_popcountll(eq) + __builtin_popcountll(eq & any_hi) + __builtin_popcountll(eq & both_hi);
        norm_sum += __builtin_popcountll(any_hi) + __builtin_popcountll(both_hi);
    }
    return 2 * pos_sum - (D_MODEL + norm_sum);
}
static void sieve192_topk_abs(const Sieve192 *bank, int E, const float x[D_MODEL], int out_idx[K_RES]) {
    Sieve192 qx = sieve192_encode(x);
    int top_sc[K_RES];
    for (int k = 0; k < K_RES; k++) { out_idx[k] = k; top_sc[k] = -100000; }
    int min_k = 0, min_sc = -100000;
    for (int m = 0; m < E; m++) {
        int sc = sieve192_score(&qx, &bank[m]);
        int asc = (sc < 0) ? -sc : sc;
        if (asc > min_sc) {
            out_idx[min_k] = m; top_sc[min_k] = asc;
            min_sc = top_sc[0]; min_k = 0;
            for (int k = 1; k < K_RES; k++) if (top_sc[k] < min_sc) { min_sc = top_sc[k]; min_k = k; }
        }
    }
}
static void init_tables(void) {
    for (int s = 0; s < M_SLOTS; s++) {
        float n2 = 1e-12f;
        for (int d = 0; d < D_FAB; d++) { K_bank[s][d] = rand_gauss(); n2 += K_bank[s][d] * K_bank[s][d]; }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D_FAB; d++) K_bank[s][d] *= inv;
        sieve_bank[s] = sieve32_encode(K_bank[s]);
    }
}

/* ============================================================================
 * PARAM BUFFER, ADAMW, RMSNORM, LM HEAD
 * ============================================================================ */
typedef struct { int n; float *p, *g, *m, *v; int step; } ParamBuf;
static void pb_alloc(ParamBuf *pb, int n) {
    pb->n = n; pb->step = 0;
    pb->p = (float *)calloc((size_t)n, sizeof(float));
    pb->g = (float *)calloc((size_t)n, sizeof(float));
    pb->m = (float *)calloc((size_t)n, sizeof(float));
    pb->v = (float *)calloc((size_t)n, sizeof(float));
}
static void pb_free(ParamBuf *pb) { free(pb->p); free(pb->g); free(pb->m); free(pb->v); }
static void pb_zero_g(ParamBuf *pb) { memset(pb->g, 0, (size_t)pb->n * sizeof(float)); }
static void pb_adamw(ParamBuf *pb, float lr, float wd, float inv_scale) {
    pb->step++;
    double g2 = 0.0;
    for (int i = 0; i < pb->n; i++) { pb->g[i] *= inv_scale; g2 += (double)pb->g[i] * pb->g[i]; }
    float gn = (float)sqrt(g2), clip = (gn > 1.0f) ? (1.0f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step), bc2 = 1.0f - powf(b2, (float)pb->step);
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        pb->p[i] -= lr * ((pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps) + wd * pb->p[i]);
    }
}
static inline void rms_fwd(const float x[D_MODEL], const float g[D_MODEL], float y[D_MODEL], float *r_out) {
    float s2 = 1e-5f; for (int i = 0; i < D_MODEL; i++) s2 += x[i] * x[i] * (1.0f / D_MODEL);
    float r = sqrtf(s2); if (r_out) *r_out = r;
    float inv = 1.0f / r; for (int i = 0; i < D_MODEL; i++) y[i] = g[i] * x[i] * inv;
}
static inline void rms_bwd(const float x[D_MODEL], const float g[D_MODEL], float r,
                           const float dy[D_MODEL], float dx[D_MODEL], float dg[D_MODEL]) {
    float inv = 1.0f / r, xh[D_MODEL], dxh[D_MODEL], dot = 0.0f;
    for (int i = 0; i < D_MODEL; i++) {
        xh[i] = x[i] * inv; dg[i] += dy[i] * xh[i];
        dxh[i] = dy[i] * g[i]; dot += dxh[i] * xh[i];
    }
    dot *= (1.0f / D_MODEL);
    for (int i = 0; i < D_MODEL; i++) dx[i] += (dxh[i] - xh[i] * dot) * inv;
}
static float lm_head_loss(const float *E, const float *bout, float *gE, float *gbout,
                          const float h_fin[][D_MODEL], const uint16_t *toks, int T,
                          int do_bwd, float dh_fin[][D_MODEL]) {
    float total_loss = 0.0f;
    int n_pred = (T > 1) ? (T - 1) : 1;
    if (do_bwd) memset(dh_fin, 0, (size_t)T * D_MODEL * sizeof(float));
    float inv_n = 1.0f / (float)n_pred;

    for (int t = 0; t < T - 1; t++) {
        float logits[VOCAB_SIZE], mx = -1e30f;
        const float *ht = h_fin[t];
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v]; const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * ht[i];
            logits[v] = s; if (s > mx) mx = s;
        }
        float sum = 0.0f, p[VOCAB_SIZE];
        for (int v = 0; v < VOCAB_SIZE; v++) { p[v] = expf(logits[v] - mx); sum += p[v]; }
        int tgt = toks[t + 1]; float inv_s = 1.0f / sum;
        for (int v = 0; v < VOCAB_SIZE; v++) p[v] *= inv_s;
        total_loss += -logf(p[tgt] + 1e-12f);
        if (do_bwd) {
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float dl = (p[v] - (v == tgt ? 1.0f : 0.0f)) * inv_n;
                gbout[v] += dl;
                float *gev = gE + v * D_MODEL; const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gev[i] += dl * ht[i]; dh_fin[t][i] += dl * ev[i]; }
            }
        }
    }
    return total_loss * inv_n;
}

/* ============================================================================
 * HARBORIA v0.4 UNIFIED MODEL
 * ============================================================================ */
typedef struct {
    int g1, wc;
    int Wk, Wv, Wq, dk1, dk2, dq1, dq2; /* Dense Wk/Wq OR Wave-KQ dials */
    int wa, ba, wb, bb, wg, bg, Wo, g2;
    int W1, b1, W2, b2, ff_dim;         /* Dense or SieveD atoms */
    int wd1, giv_p, giv_sc;             /* Wave mixer (3*D) OR Local-Givens mixer */
} HDLayerOff;
typedef struct { int gn, Wfk, Wfv, Wfq, wfg, bfg, Wfo; } FabOff;

typedef struct {
    ParamBuf pb;
    ModelVariant var;
    int use_oa2;    /* 1 => Wave-KQ + 12 heads of d_h=16; 0 => Dense K/Q + 6 heads of d_h=32 */
    int n_heads, d_head;
    float lambda_w;
    int off_E, off_gf, off_bout;
    HDLayerOff L[N_LAYERS];
    FabOff F;
    Sieve192 ffn_sieve[N_LAYERS][FF_FULL];
} HarboriaLM;

typedef struct {
    float xin[N_LAYERS][T_TRAIN][D_MODEL], xn1[N_LAYERS][T_TRAIN][D_MODEL], r1[N_LAYERS][T_TRAIN];
    float xc[N_LAYERS][T_TRAIN][D_MODEL];
    float kh[N_LAYERS][T_TRAIN][D_MODEL], rk[N_LAYERS][T_TRAIN][MAX_HEADS];
    float vv[N_LAYERS][T_TRAIN][D_MODEL], qq[N_LAYERS][T_TRAIN][D_MODEL];
    float al[N_LAYERS][T_TRAIN][MAX_HEADS], be[N_LAYERS][T_TRAIN][MAX_HEADS], ga[N_LAYERS][T_TRAIN][MAX_HEADS];
    float S[N_LAYERS][T_TRAIN + 1][MAX_HEADS][32][32];
    float pt[N_LAYERS][T_TRAIN][D_MODEL], mt[N_LAYERS][T_TRAIN][D_MODEL], hy[N_LAYERS][T_TRAIN][D_MODEL];
    float xm[N_LAYERS][T_TRAIN][D_MODEL], xn2[N_LAYERS][T_TRAIN][D_MODEL], r2[N_LAYERS][T_TRAIN];
    float fh[N_LAYERS][T_TRAIN][FF_FULL], xout[N_LAYERS][T_TRAIN][D_MODEL];

    /* Wave & Givens & SieveD caches */
    float w_u[N_LAYERS][T_TRAIN][D_MODEL], w_v[N_LAYERS][T_TRAIN][D_MODEL], w_th[N_LAYERS][T_TRAIN][D_MODEL];
    float giv_x[N_LAYERS][T_TRAIN][GIV_LAYERS + 1][D_MODEL];
    float giv_c[N_LAYERS][T_TRAIN][GIV_LAYERS][D_MODEL / 2];
    float giv_s[N_LAYERS][T_TRAIN][GIV_LAYERS][D_MODEL / 2];
    float giv_t[N_LAYERS][T_TRAIN][GIV_LAYERS][D_MODEL / 2];
    int   res_idx[N_LAYERS][T_TRAIN][K_RES];
    float res_act[N_LAYERS][T_TRAIN][K_RES];

    /* Organ B */
    float fn[T_TRAIN][D_MODEL], fr[T_TRAIN];
    float fqh[T_TRAIN][D_FAB], frq[T_TRAIN], fkh[T_TRAIN][D_FAB], frk[T_TRAIN];
    float fvf[T_TRAIN][D_FAB], fg[T_TRAIN];
    int   r_idx[T_TRAIN][K_ACTIVE], w_idx[T_TRAIN][K_ACTIVE];
    float frw[T_TRAIN][K_ACTIVE], fww[T_TRAIN][K_ACTIVE];
    float fv_rsnap[T_TRAIN][K_ACTIVE][D_FAB], fv_wsnap[T_TRAIN][K_ACTIVE][D_FAB];
    float FV_cur[M_SLOTS][D_FAB], fy[T_TRAIN][D_FAB];

    float hf[T_TRAIN][D_MODEL], rf[T_TRAIN];
    float dhf[T_TRAIN][D_MODEL], dx[T_TRAIN][D_MODEL], dxin[T_TRAIN][D_MODEL];
    float dxm[T_TRAIN][D_MODEL], dhy[T_TRAIN][D_MODEL], dxc[T_TRAIN][D_MODEL], dxn1[T_TRAIN][D_MODEL];
} HLMWork;

typedef struct {
    float S[N_LAYERS][MAX_HEADS][32][32];
    float conv[N_LAYERS][2][D_MODEL];
    float FV[M_SLOTS][D_FAB];
} HLMStateO1;

static size_t active_state_bytes(const HarboriaLM *m) {
    return (size_t)N_LAYERS * m->n_heads * m->d_head * m->d_head * sizeof(float)
         + (size_t)N_LAYERS * 2 * D_MODEL * sizeof(float)
         + (size_t)M_SLOTS * D_FAB * sizeof(float);
}

static void hlm_refresh_ffn_sieve(HarboriaLM *m) {
    if (m->var == M_V02_DENSE) return;
    for (int l = 0; l < N_LAYERS; l++) {
        const float *U = m->pb.p + m->L[l].W1;
        for (int e = 0; e < m->L[l].ff_dim; e++) {
            m->ffn_sieve[l][e] = sieve192_encode(U + (size_t)e * D_MODEL);
        }
    }
}

static int alloc_hd_layer(HDLayerOff *lo, int off, int ff_dim, ModelVariant var, int n_heads) {
    lo->ff_dim = ff_dim;
    lo->g1 = off; off += D_MODEL; lo->wc = off; off += 3 * D_MODEL;
    if (var == M_V04B_FULL) {
        lo->Wk = lo->Wq = 0;
        lo->dk1 = off; off += D_MODEL; lo->dk2 = off; off += D_MODEL;
        lo->dq1 = off; off += D_MODEL; lo->dq2 = off; off += D_MODEL;
        lo->Wv = off; off += D_MODEL * D_MODEL;
    } else {
        lo->dk1 = lo->dk2 = lo->dq1 = lo->dq2 = 0;
        lo->Wk = off; off += D_MODEL * D_MODEL;
        lo->Wv = off; off += D_MODEL * D_MODEL;
        lo->Wq = off; off += D_MODEL * D_MODEL;
    }
    lo->wa = off; off += n_heads * D_MODEL; lo->ba = off; off += n_heads;
    lo->wb = off; off += n_heads * D_MODEL; lo->bb = off; off += n_heads;
    lo->wg = off; off += n_heads * D_MODEL; lo->bg = off; off += n_heads;
    lo->Wo = off; off += D_MODEL * D_MODEL; lo->g2 = off; off += D_MODEL;

    lo->wd1 = lo->giv_p = lo->giv_sc = 0;
    if (var == M_V02_DENSE) {
        lo->W1 = off; off += ff_dim * D_MODEL; lo->b1 = off; off += ff_dim;
        lo->W2 = off; off += D_MODEL * ff_dim; lo->b2 = off; off += D_MODEL;
    } else if (var == M_V03_HWCRF) {
        lo->wd1 = off; off += 3 * D_MODEL;
        lo->W1 = off; off += ff_dim * D_MODEL; lo->b1 = off; off += ff_dim;
        lo->W2 = off; off += ff_dim * D_MODEL; lo->b2 = 0;
    } else {
        /* Givens-CRF: GIV_LAYERS staggered energy-preserving rotation layers + SieveD atoms */
        lo->giv_p  = off; off += GIV_LAYERS * (D_MODEL / 2) * 3;
        lo->giv_sc = off; off += D_MODEL;
        lo->W1 = off; off += ff_dim * D_MODEL; lo->b1 = off; off += ff_dim;
        lo->W2 = off; off += ff_dim * D_MODEL; lo->b2 = 0;
    }
    return off;
}

static void hlm_init(HarboriaLM *m, ModelVariant var) {
    m->var = var;
    m->use_oa2 = (var == M_V04B_FULL);
    m->n_heads = m->use_oa2 ? 12 : 6;
    m->d_head  = D_MODEL / m->n_heads;
    m->lambda_w = 0.0f;

    int off = 0; m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    off = alloc_hd_layer(&m->L[0], off, FF_FULL, var, m->n_heads);
    off = alloc_hd_layer(&m->L[1], off, FF_FAB,  var, m->n_heads);
    m->F.gn  = off; off += D_MODEL;
    m->F.Wfk = off; off += D_FAB * D_MODEL; m->F.Wfv = off; off += D_FAB * D_MODEL; m->F.Wfq = off; off += D_FAB * D_MODEL;
    m->F.wfg = off; off += D_MODEL; m->F.bfg = off; off += 1; m->F.Wfo = off; off += D_MODEL * D_FAB;
    off = alloc_hd_layer(&m->L[2], off, FF_FULL, var, m->n_heads);
    m->off_gf = off; off += D_MODEL; m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);

    float sc = sqrtf(1.0f / D_MODEL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.15f);
    for (int l = 0; l < N_LAYERS; l++) {
        HDLayerOff *lo = &m->L[l];
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->g1 + i] = 1.0f; m->pb.p[lo->g2 + i] = 1.0f; }
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->wc + i] = 0.8f; m->pb.p[lo->wc + D_MODEL + i] = 0.15f; m->pb.p[lo->wc + 2 * D_MODEL + i] = 0.05f; }
        if (m->use_oa2) {
            for (int i = 0; i < D_MODEL; i++) {
                m->pb.p[lo->dk1 + i] = 1.0f + rand_sym(0.15f);
                m->pb.p[lo->dk2 + i] = 1.0f + rand_sym(0.15f);
                m->pb.p[lo->dq1 + i] = 1.0f + rand_sym(0.15f);
                m->pb.p[lo->dq2 + i] = 1.0f + rand_sym(0.15f);
            }
            for (int i = 0; i < D_MODEL * D_MODEL; i++) m->pb.p[lo->Wv + i] = rand_sym(sc);
        } else {
            for (int i = lo->Wk; i < lo->wa; i++) m->pb.p[i] = rand_sym(sc);
        }
        for (int i = lo->wa; i < lo->ba; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int h = 0; h < m->n_heads; h++) m->pb.p[lo->ba + h] = (h < m->n_heads / 3) ? 2.8f : ((h < 2 * m->n_heads / 3) ? 1.5f : 0.4f);
        for (int i = lo->wb; i < lo->bb; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->wg; i < lo->bg; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->Wo; i < lo->g2; i++) m->pb.p[i] = rand_sym(sc * 0.5f);

        if (var == M_V02_DENSE) {
            float sf = sqrtf(1.0f / (float)lo->ff_dim);
            for (int i = lo->W1; i < lo->b1; i++) m->pb.p[i] = rand_sym(sc);
            for (int i = lo->W2; i < lo->b2; i++) m->pb.p[i] = rand_sym(sf * 0.5f);
        } else if (var == M_V03_HWCRF) {
            float *d1 = m->pb.p + lo->wd1, *d2 = d1 + D_MODEL, *d3 = d2 + D_MODEL;
            for (int i = 0; i < D_MODEL; i++) { d1[i] = 1.0f + rand_sym(0.15f); d2[i] = 1.0f + rand_sym(0.15f); d3[i] = rand_sym(0.25f); }
            float sv = sqrtf(1.0f / (float)K_RES);
            for (int i = lo->W1; i < lo->b1; i++) m->pb.p[i] = rand_sym(sc);
            for (int i = 0; i < lo->ff_dim * D_MODEL; i++) m->pb.p[lo->W2 + i] = rand_sym(sv * 0.5f);
        } else {
            for (int gl = 0; gl < GIV_LAYERS; gl++) {
                float *gp = m->pb.p + lo->giv_p + gl * (D_MODEL / 2) * 3;
                for (int pr = 0; pr < D_MODEL / 2; pr++) {
                    gp[pr * 3 + 0] = rand_sym(0.6f);
                    gp[pr * 3 + 1] = rand_sym(0.4f);
                    gp[pr * 3 + 2] = rand_sym(0.4f);
                }
            }
            for (int i = 0; i < D_MODEL; i++) m->pb.p[lo->giv_sc + i] = 0.25f;
            float sv = sqrtf(1.0f / (float)K_RES);
            for (int i = lo->W1; i < lo->b1; i++) m->pb.p[i] = rand_sym(sc);
            for (int i = 0; i < lo->ff_dim * D_MODEL; i++) m->pb.p[lo->W2 + i] = rand_sym(sv * 0.5f);
        }
    }
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->F.gn + i] = 1.0f;
    for (int i = m->F.Wfk; i < m->F.bfg; i++) m->pb.p[i] = rand_sym(sc);
    m->pb.p[m->F.bfg] = -0.5f;
    float sfo = sqrtf(1.0f / D_FAB);
    for (int i = m->F.Wfo; i < m->F.Wfo + D_MODEL * D_FAB; i++) m->pb.p[i] = rand_sym(sfo * 0.5f);
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->off_gf + i] = 1.0f;
    hlm_refresh_ffn_sieve(m);
}

static float hlm_fwd_bwd(const HarboriaLM *m, float *g_out, HLMWork *w,
                         const uint16_t *toks, int T, int do_bwd, int inc_land) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;
    const int H = m->n_heads, dh = m->d_head;
    float landauer_sum = 0.0f;

    for (int t = 0; t < T; t++) memcpy(w->xin[0][t], E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

    for (int l = 0; l < N_LAYERS; l++) {
        const HDLayerOff *lo = &m->L[l];
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wv = p + lo->Wv;
        const float *wa = p + lo->wa, *ba = p + lo->ba, *wb = p + lo->wb, *bb = p + lo->bb, *wg = p + lo->wg, *bg = p + lo->bg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
        int ffd = lo->ff_dim;

        for (int t = 0; t < T; t++) rms_fwd(w->xin[l][t], g1, w->xn1[l][t], &w->r1[l][t]);
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D_MODEL; i++) {
                float s = wc[i] * w->xn1[l][t][i];
                if (t >= 1) s += wc[D_MODEL + i] * w->xn1[l][t - 1][i];
                if (t >= 2) s += wc[2 * D_MODEL + i] * w->xn1[l][t - 2][i];
                w->xc[l][t][i] = s;
            }
        }
        memset(w->S[l][0], 0, sizeof(w->S[l][0]));
        for (int t = 0; t < T; t++) {
            float kraw[D_MODEL]; const float *xi = w->xc[l][t];
            if (m->use_oa2) {
                wave_kq_fwd(xi, p + lo->dk1, p + lo->dk2, kraw);
                wave_kq_fwd(xi, p + lo->dq1, p + lo->dq2, w->qq[l][t]);
                for (int o = 0; o < D_MODEL; o++) {
                    float sv = 0.0f; const float *wvr = Wv + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) sv += wvr[i] * xi[i];
                    w->vv[l][t][o] = sv;
                }
            } else {
                const float *Wk = p + lo->Wk, *Wq = p + lo->Wq;
                for (int o = 0; o < D_MODEL; o++) {
                    float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xv = xi[i]; sk += wkr[i] * xv; sv += wvr[i] * xv; sq += wqr[i] * xv; }
                    kraw[o] = sk; w->vv[l][t][o] = sv; w->qq[l][t][o] = sq;
                }
            }
            for (int h = 0; h < H; h++) {
                int hs = h * dh; float n2 = eps_k;
                for (int d = 0; d < dh; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float rkh = sqrtf(n2); w->rk[l][t][h] = rkh; float inv_rk = 1.0f / rkh;
                for (int d = 0; d < dh; d++) w->kh[l][t][hs + d] = kraw[hs + d] * inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xv = xi[i]; za += war[i] * xv; zb += wbr[i] * xv; zg += wgr[i] * xv; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                w->al[l][t][h] = alt; w->be[l][t][h] = bet; w->ga[l][t][h] = gat;
                const float *kht = w->kh[l][t] + hs, *qqt = w->qq[l][t] + hs;
                for (int i = 0; i < dh; i++) {
                    const float *Srow = w->S[l][t][h][i]; float *Snext = w->S[l][t + 1][h][i];
                    float sp = 0.0f; for (int j = 0; j < dh; j++) sp += Srow[j] * kht[j];
                    w->pt[l][t][hs + i] = sp;
                    float mti = gat * w->vv[l][t][hs + i] - alt * bet * sp; w->mt[l][t][hs + i] = mti;
                    float sy = 0.0f;
                    for (int j = 0; j < dh; j++) { float nv = alt * Srow[j] + mti * kht[j]; Snext[j] = nv; sy += nv * qqt[j]; }
                    w->hy[l][t][hs + i] = sy;
                }
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xin[l][t][o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * w->hy[l][t][i];
                w->xm[l][t][o] = s;
            }
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);

            if (m->var == M_V02_DENSE) {
                const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
                for (int f = 0; f < ffd; f++) {
                    float s = b1[f]; const float *w1r = W1 + f * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) s += w1r[i] * w->xn2[l][t][i];
                    w->fh[l][t][f] = tanhf(s);
                }
                for (int o = 0; o < D_MODEL; o++) {
                    float s = w->xm[l][t][o] + b2[o]; const float *w2r = W2 + o * ffd;
                    for (int f = 0; f < ffd; f++) s += w2r[f] * w->fh[l][t][f];
                    w->xout[l][t][o] = s;
                }
            } else {
                if (m->var == M_V03_HWCRF) {
                    const float *d1 = p + lo->wd1, *d2 = d1 + D_MODEL, *d3 = d2 + D_MODEL;
                    float t1[D_MODEL], t2[D_MODEL], wp[D_MODEL], wdx[D_MODEL];
                    for (int i = 0; i < D_MODEL; i++) { t1[i] = d1[i] * w->xn2[l][t][i]; t2[i] = d2[i] * w->xn2[l][t][i]; }
                    wave_fwd(t1, w->w_u[l][t]); wave_fwd(t2, w->w_v[l][t]);
                    for (int i = 0; i < D_MODEL; i++) {
                        w->w_th[l][t][i] = tanhf(w->w_v[l][t][i]);
                        wp[i] = d3[i] * w->w_u[l][t][i] * w->w_th[l][t][i];
                    }
                    wave_bwd(wp, wdx);
                    for (int i = 0; i < D_MODEL; i++) w->xout[l][t][i] = w->xm[l][t][i] + wdx[i];
                } else {
                    /* Local-Givens energy-preserving blender */
                    memcpy(w->giv_x[l][t][0], w->xn2[l][t], D_MODEL * sizeof(float));
                    for (int gl = 0; gl < GIV_LAYERS; gl++) {
                        const float *gp = p + lo->giv_p + gl * (D_MODEL / 2) * 3;
                        for (int pr = 0; pr < D_MODEL / 2; pr++) {
                            int i0, i1; giv_pair(gl, pr, &i0, &i1);
                            float u = w->giv_x[l][t][gl][i0], v = w->giv_x[l][t][gl][i1];
                            float tv = tanhf(gp[pr * 3 + 1] * u + gp[pr * 3 + 2] * v);
                            float th = gp[pr * 3 + 0] + tv;
                            float co = cosf(th), si = sinf(th);
                            w->giv_c[l][t][gl][pr] = co; w->giv_s[l][t][gl][pr] = si; w->giv_t[l][t][gl][pr] = tv;
                            w->giv_x[l][t][gl + 1][i0] = co * u - si * v;
                            w->giv_x[l][t][gl + 1][i1] = si * u + co * v;
                        }
                    }
                    const float *gsc = p + lo->giv_sc;
                    for (int i = 0; i < D_MODEL; i++) w->xout[l][t][i] = w->xm[l][t][i] + gsc[i] * w->giv_x[l][t][GIV_LAYERS][i];
                }
                /* Shared SieveD Top-32 filing cabinet */
                const float *U = p + lo->W1, *b = p + lo->b1, *V = p + lo->W2;
                sieve192_topk_abs(m->ffn_sieve[l], ffd, w->xn2[l][t], w->res_idx[l][t]);
                for (int j = 0; j < K_RES; j++) {
                    int atom = w->res_idx[l][t][j];
                    const float *ua = U + (size_t)atom * D_MODEL;
                    float s = b[atom]; for (int i = 0; i < D_MODEL; i++) s += ua[i] * w->xn2[l][t][i];
                    float a = tanhf(s); w->res_act[l][t][j] = a;
                    const float *va = V + (size_t)atom * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) w->xout[l][t][i] += a * va[i];
                }
            }
        }

        if (l == 0) {
            memcpy(w->xin[1], w->xout[0], (size_t)T * D_MODEL * sizeof(float));
        } else if (l == 1) {
            const float *gn = p + m->F.gn;
            const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
            const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
            memset(w->FV_cur, 0, sizeof(w->FV_cur));
            for (int t = 0; t < T; t++) {
                rms_fwd(w->xout[1][t], gn, w->fn[t], &w->fr[t]);
                float qraw[D_FAB], kraw[D_FAB], nq = eps_k, nk = eps_k;
                const float *fnt = w->fn[t];
                for (int d = 0; d < D_FAB; d++) {
                    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                    const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xi = fnt[i]; sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi; }
                    qraw[d] = sq; kraw[d] = sk; w->fvf[t][d] = sv; nq += sq * sq; nk += sk * sk;
                }
                w->frq[t] = sqrtf(nq); w->frk[t] = sqrtf(nk);
                float irq = 1.0f / w->frq[t], irk = 1.0f / w->frk[t];
                for (int d = 0; d < D_FAB; d++) { w->fqh[t][d] = qraw[d] * irq; w->fkh[t][d] = kraw[d] * irk; }

                sieve_topk8(w->fqh[t], w->r_idx[t]);
                float rq_s[K_ACTIVE], mxr = -1e30f, sumr = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k]; float dot = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot += K_bank[s][d] * w->fqh[t][d];
                    rq_s[k] = beta_addr * dot; if (rq_s[k] > mxr) mxr = rq_s[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { w->frw[t][k] = expf(rq_s[k] - mxr); sumr += w->frw[t][k]; }
                for (int k = 0; k < K_ACTIVE; k++) {
                    w->frw[t][k] /= sumr;
                    memcpy(w->fv_rsnap[t][k], w->FV_cur[w->r_idx[t][k]], D_FAB * sizeof(float));
                }
                for (int d = 0; d < D_FAB; d++) {
                    float sy = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sy += w->frw[t][k] * w->fv_rsnap[t][k][d];
                    w->fy[t][d] = sy;
                }
                for (int o = 0; o < D_MODEL; o++) {
                    float s = w->xout[1][t][o]; const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) s += wfor[d] * w->fy[t][d];
                    w->xin[2][t][o] = s;
                }

                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fnt[i];
                w->fg[t] = sigmoidf_s(zg); landauer_sum += w->fg[t];

                sieve_topk8(w->fkh[t], w->w_idx[t]);
                float wk_s[K_ACTIVE], mxw = -1e30f, sumw = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k]; float dot = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot += K_bank[s][d] * w->fkh[t][d];
                    wk_s[k] = beta_addr * dot; if (wk_s[k] > mxw) mxw = wk_s[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { w->fww[t][k] = expf(wk_s[k] - mxw); sumw += w->fww[t][k]; }
                for (int k = 0; k < K_ACTIVE; k++) {
                    w->fww[t][k] /= sumw;
                    int s = w->w_idx[t][k];
                    memcpy(w->fv_wsnap[t][k], w->FV_cur[s], D_FAB * sizeof(float));
                    float a = w->fg[t] * w->fww[t][k], om = 1.0f - a;
                    for (int d = 0; d < D_FAB; d++) w->FV_cur[s][d] = om * w->fv_wsnap[t][k][d] + a * w->fvf[t][d];
                }
            }
        }
    }

    for (int t = 0; t < T; t++) rms_fwd(w->xout[N_LAYERS - 1][t], gf, w->hf[t], &w->rf[t]);
    float ce_loss = lm_head_loss(E, bout, g_out ? (g_out + m->off_E) : NULL,
                                 g_out ? (g_out + m->off_bout) : NULL, w->hf, toks, T, do_bwd, w->dhf);
    float landauer_pen = (m->lambda_w > 0.0f) ? (m->lambda_w * landauer_sum / (float)T) : 0.0f;
    if (!do_bwd) return inc_land ? (ce_loss + landauer_pen) : ce_loss;

    memset(w->dx, 0, (size_t)T * D_MODEL * sizeof(float));
    for (int t = 0; t < T; t++) rms_bwd(w->xout[N_LAYERS - 1][t], gf, w->rf[t], w->dhf[t], w->dx[t], g_out + m->off_gf);

    for (int l = N_LAYERS - 1; l >= 0; l--) {
        const HDLayerOff *lo = &m->L[l];
        const float *g1 = p + lo->g1, *wc = p + lo->wc, *Wv = p + lo->Wv;
        const float *wa = p + lo->wa, *wb = p + lo->wb, *wg = p + lo->wg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
        float *gg1 = g_out + lo->g1, *gwc = g_out + lo->wc, *gWv = g_out + lo->Wv;
        float *gwa = g_out + lo->wa, *gba = g_out + lo->ba, *gwb = g_out + lo->wb, *gbb = g_out + lo->bb, *gwg = g_out + lo->wg, *gbg = g_out + lo->bg;
        float *gWo = g_out + lo->Wo, *gg2 = g_out + lo->g2;
        int ffd = lo->ff_dim;

        memset(w->dhy, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxc, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxn1, 0, (size_t)T * D_MODEL * sizeof(float));

        for (int t = 0; t < T; t++) {
            memcpy(w->dxm[t], w->dx[t], D_MODEL * sizeof(float));
            float dn2[D_MODEL]; memset(dn2, 0, sizeof(dn2));

            if (m->var == M_V02_DENSE) {
                const float *W1 = p + lo->W1, *W2 = p + lo->W2;
                float *gW1 = g_out + lo->W1, *gb1 = g_out + lo->b1, *gW2 = g_out + lo->W2, *gb2 = g_out + lo->b2;
                float dff[FF_FULL]; memset(dff, 0, (size_t)ffd * sizeof(float));
                for (int o = 0; o < D_MODEL; o++) {
                    float dval = w->dx[t][o]; gb2[o] += dval;
                    float *gw2 = gW2 + o * ffd; const float *w2 = W2 + o * ffd;
                    for (int f = 0; f < ffd; f++) { gw2[f] += dval * w->fh[l][t][f]; dff[f] += dval * w2[f]; }
                }
                for (int f = 0; f < ffd; f++) {
                    float dp = dff[f] * (1.0f - w->fh[l][t][f] * w->fh[l][t][f]); gb1[f] += dp;
                    float *gw1 = gW1 + f * D_MODEL; const float *w1 = W1 + f * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { gw1[i] += dp * w->xn2[l][t][i]; dn2[i] += dp * w1[i]; }
                }
            } else {
                if (m->var == M_V03_HWCRF) {
                    const float *d1 = p + lo->wd1, *d2 = d1 + D_MODEL, *d3 = d2 + D_MODEL;
                    float *gd1 = g_out + lo->wd1, *gd2 = gd1 + D_MODEL, *gd3 = gd2 + D_MODEL;
                    float dp[D_MODEL], du[D_MODEL], dv[D_MODEL], dx1[D_MODEL], dx2[D_MODEL];
                    wave_fwd(w->dx[t], dp);
                    for (int i = 0; i < D_MODEL; i++) {
                        gd3[i] += dp[i] * w->w_u[l][t][i] * w->w_th[l][t][i];
                        du[i] = dp[i] * d3[i] * w->w_th[l][t][i];
                        dv[i] = dp[i] * d3[i] * w->w_u[l][t][i] * (1.0f - w->w_th[l][t][i] * w->w_th[l][t][i]);
                    }
                    wave_bwd(du, dx1); wave_bwd(dv, dx2);
                    for (int i = 0; i < D_MODEL; i++) {
                        gd1[i] += dx1[i] * w->xn2[l][t][i]; gd2[i] += dx2[i] * w->xn2[l][t][i];
                        dn2[i] += dx1[i] * d1[i] + dx2[i] * d2[i];
                    }
                } else {
                    const float *gsc = p + lo->giv_sc; float *ggsc = g_out + lo->giv_sc;
                    float cur_dy[D_MODEL];
                    for (int i = 0; i < D_MODEL; i++) {
                        ggsc[i] += w->dx[t][i] * w->giv_x[l][t][GIV_LAYERS][i];
                        cur_dy[i] = w->dx[t][i] * gsc[i];
                    }
                    for (int gl = GIV_LAYERS - 1; gl >= 0; gl--) {
                        const float *gp = p + lo->giv_p + gl * (D_MODEL / 2) * 3;
                        float *ggp = g_out + lo->giv_p + gl * (D_MODEL / 2) * 3;
                        float prev_dy[D_MODEL];
                        for (int pr = 0; pr < D_MODEL / 2; pr++) {
                            int i0, i1; giv_pair(gl, pr, &i0, &i1);
                            float u = w->giv_x[l][t][gl][i0], v = w->giv_x[l][t][gl][i1];
                            float co = w->giv_c[l][t][gl][pr], si = w->giv_s[l][t][gl][pr], tv = w->giv_t[l][t][gl][pr];
                            float du_o = cur_dy[i0], dv_o = cur_dy[i1];
                            float dth = du_o * (-si * u - co * v) + dv_o * (co * u - si * v);
                            float draw = dth * (1.0f - tv * tv);
                            ggp[pr * 3 + 0] += dth;
                            ggp[pr * 3 + 1] += draw * u;
                            ggp[pr * 3 + 2] += draw * v;
                            prev_dy[i0] = du_o * co + dv_o * si + draw * gp[pr * 3 + 1];
                            prev_dy[i1] = -du_o * si + dv_o * co + draw * gp[pr * 3 + 2];
                        }
                        memcpy(cur_dy, prev_dy, D_MODEL * sizeof(float));
                    }
                    for (int i = 0; i < D_MODEL; i++) dn2[i] += cur_dy[i];
                }
                const float *U = p + lo->W1, *V = p + lo->W2;
                float *gU = g_out + lo->W1, *gb = g_out + lo->b1, *gV = g_out + lo->W2;
                for (int j = 0; j < K_RES; j++) {
                    int atom = w->res_idx[l][t][j];
                    const float *va = V + (size_t)atom * D_MODEL; float *gva = gV + (size_t)atom * D_MODEL;
                    float a = w->res_act[l][t][j], dv_dot = 0.0f;
                    for (int i = 0; i < D_MODEL; i++) { dv_dot += w->dx[t][i] * va[i]; gva[i] += a * w->dx[t][i]; }
                    float dz = dv_dot * (1.0f - a * a); gb[atom] += dz;
                    const float *ua = U + (size_t)atom * D_MODEL; float *gua = gU + (size_t)atom * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { gua[i] += dz * w->xn2[l][t][i]; dn2[i] += dz * ua[i]; }
                }
            }

            rms_bwd(w->xm[l][t], g2, w->r2[l][t], dn2, w->dxm[t], gg2);
            memcpy(w->dxin[t], w->dxm[t], D_MODEL * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float dval = w->dxm[t][o];
                float *gwo = gWo + o * D_MODEL; const float *wo = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gwo[i] += dval * w->hy[l][t][i]; w->dhy[t][i] += dval * wo[i]; }
            }
        }

        float G[MAX_HEADS][32][32]; memset(G, 0, sizeof(G));
        for (int t = T - 1; t >= 0; t--) {
            float gk_all[D_MODEL], gq_all[D_MODEL];
            memset(gk_all, 0, sizeof(gk_all)); memset(gq_all, 0, sizeof(gq_all));
            const float *xi = w->xc[l][t];

            for (int h = 0; h < H; h++) {
                int hs = h * dh; float dq[32]; memset(dq, 0, (size_t)dh * sizeof(float));
                for (int i = 0; i < dh; i++) {
                    float dyi = w->dhy[t][hs + i];
                    for (int j = 0; j < dh; j++) { G[h][i][j] += dyi * w->qq[l][t][hs + j]; dq[j] += w->S[l][t + 1][h][i][j] * dyi; }
                }
                float alt = w->al[l][t][h], bet = w->be[l][t][h], gat = w->ga[l][t][h];
                float gm[32], gp[32], gv[32], gkh[32];
                for (int i = 0; i < dh; i++) {
                    float sm = 0.0f; for (int j = 0; j < dh; j++) sm += G[h][i][j] * w->kh[l][t][hs + j];
                    gm[i] = sm;
                }
                float gm_v = 0.0f, gm_p = 0.0f;
                for (int i = 0; i < dh; i++) {
                    gm_v += gm[i] * w->vv[l][t][hs + i]; gm_p += gm[i] * w->pt[l][t][hs + i];
                    gv[i] = gat * gm[i]; gp[i] = -alt * bet * gm[i];
                }
                float G_S = 0.0f;
                for (int i = 0; i < dh; i++) for (int j = 0; j < dh; j++) G_S += G[h][i][j] * w->S[l][t][h][i][j];
                float gal = G_S - bet * gm_p, gbe = -alt * gm_p, gga = gm_v;
                for (int j = 0; j < dh; j++) {
                    float sk = 0.0f; for (int i = 0; i < dh; i++) sk += G[h][i][j] * w->mt[l][t][hs + i] + w->S[l][t][h][i][j] * gp[i];
                    gkh[j] = sk;
                }
                for (int i = 0; i < dh; i++) for (int j = 0; j < dh; j++) G[h][i][j] = alt * G[h][i][j] + gp[i] * w->kh[l][t][hs + j];
                float dot_kh = 0.0f; for (int d = 0; d < dh; d++) dot_kh += w->kh[l][t][hs + d] * gkh[d];
                float inv_r = 1.0f / w->rk[l][t][h];
                for (int d = 0; d < dh; d++) {
                    int o = hs + d;
                    gk_all[o] = (gkh[d] - dot_kh * w->kh[l][t][o]) * inv_r;
                    gq_all[o] = dq[d];
                    float gvd = gv[d];
                    float *gwvr = gWv + o * D_MODEL; const float *wvr = Wv + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { gwvr[i] += gvd * xi[i]; w->dxc[t][i] += gvd * wvr[i]; }
                }
                float dza = gal * alt * (1.0f - alt), sb = bet * 0.5f;
                float dzb = gbe * 2.0f * sb * (1.0f - sb), dzg = gga * gat * (1.0f - gat);
                gba[h] += dza; gbb[h] += dzb; gbg[h] += dzg;
                float *gwar = gwa + h * D_MODEL, *gwbr = gwb + h * D_MODEL, *gwgr = gwg + h * D_MODEL;
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xv = xi[i]; gwar[i] += dza * xv; gwbr[i] += dzb * xv; gwgr[i] += dzg * xv;
                    w->dxc[t][i] += dza * war[i] + dzb * wbr[i] + dzg * wgr[i];
                }
            }
            if (m->use_oa2) {
                wave_kq_bwd(xi, p + lo->dk1, p + lo->dk2, gk_all, g_out + lo->dk1, g_out + lo->dk2, w->dxc[t]);
                wave_kq_bwd(xi, p + lo->dq1, p + lo->dq2, gq_all, g_out + lo->dq1, g_out + lo->dq2, w->dxc[t]);
            } else {
                const float *Wk = p + lo->Wk, *Wq = p + lo->Wq;
                float *gWk = g_out + lo->Wk, *gWq = g_out + lo->Wq;
                for (int o = 0; o < D_MODEL; o++) {
                    float gkr = gk_all[o], dqd = gq_all[o];
                    float *gwkr = gWk + o * D_MODEL, *gwqr = gWq + o * D_MODEL;
                    const float *wkr = Wk + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xv = xi[i]; gwkr[i] += gkr * xv; gwqr[i] += dqd * xv;
                        w->dxc[t][i] += gkr * wkr[i] + dqd * wqr[i];
                    }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D_MODEL; i++) {
                float dval = w->dxc[t][i];
                gwc[i] += dval * w->xn1[l][t][i]; w->dxn1[t][i] += dval * wc[i];
                if (t >= 1) { gwc[D_MODEL + i] += dval * w->xn1[l][t - 1][i]; w->dxn1[t - 1][i] += dval * wc[D_MODEL + i]; }
                if (t >= 2) { gwc[2 * D_MODEL + i] += dval * w->xn1[l][t - 2][i]; w->dxn1[t - 2][i] += dval * wc[2 * D_MODEL + i]; }
            }
        }
        for (int t = 0; t < T; t++) rms_bwd(w->xin[l][t], g1, w->r1[l][t], w->dxn1[t], w->dxin[t], gg1);

        if (l == 2) {
            const float *gn = p + m->F.gn;
            const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
            const float *wfg = p + m->F.wfg, *Wfo = p + m->F.Wfo;
            float *ggn = g_out + m->F.gn, *gWfk = g_out + m->F.Wfk, *gWfv = g_out + m->F.Wfv, *gWfq = g_out + m->F.Wfq;
            float *gwfg = g_out + m->F.wfg, *gWfo = g_out + m->F.Wfo;
            float dg_land = (m->lambda_w > 0.0f) ? (m->lambda_w / (float)T) : 0.0f;

            float GV[M_SLOTS][D_FAB]; memset(GV, 0, sizeof(GV));
            for (int t = T - 1; t >= 0; t--) {
                memcpy(w->dx[t], w->dxin[t], D_MODEL * sizeof(float));
                float dfn[D_MODEL]; memset(dfn, 0, sizeof(dfn));
                float dg = dg_land, dvf[D_FAB], dw[K_ACTIVE]; memset(dvf, 0, sizeof(dvf));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k]; float a = w->fg[t] * w->fww[t][k], da = 0.0f;
                    for (int d = 0; d < D_FAB; d++) {
                        float gvsd = GV[s][d];
                        da += gvsd * (w->fvf[t][d] - w->fv_wsnap[t][k][d]);
                        dvf[d] += gvsd * a;
                        GV[s][d] = gvsd * (1.0f - a);
                    }
                    dg += da * w->fww[t][k]; dw[k] = da * w->fg[t];
                }
                float sdot_w = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sdot_w += w->fww[t][k] * dw[k];
                float dkh[D_FAB]; memset(dkh, 0, sizeof(dkh));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k]; float dsk = w->fww[t][k] * (dw[k] - sdot_w) * beta_addr;
                    for (int d = 0; d < D_FAB; d++) dkh[d] += dsk * K_bank[s][d];
                }
                float dot_fk = 0.0f; for (int d = 0; d < D_FAB; d++) dot_fk += w->fkh[t][d] * dkh[d];
                float inv_rk = 1.0f / w->frk[t];
                for (int d = 0; d < D_FAB; d++) {
                    float dkr = (dkh[d] - dot_fk * w->fkh[t][d]) * inv_rk, dvd = dvf[d];
                    float *gwfkr = gWfk + d * D_MODEL, *gwfvr = gWfv + d * D_MODEL;
                    const float *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xi = w->fn[t][i]; gwfkr[i] += dkr * xi; gwfvr[i] += dvd * xi;
                        dfn[i] += dkr * wfkr[i] + dvd * wfvr[i];
                    }
                }
                float dzg = dg * w->fg[t] * (1.0f - w->fg[t]);
                g_out[m->F.bfg] += dzg;
                for (int i = 0; i < D_MODEL; i++) { gwfg[i] += dzg * w->fn[t][i]; dfn[i] += dzg * wfg[i]; }

                float dyf[D_FAB]; memset(dyf, 0, sizeof(dyf));
                for (int o = 0; o < D_MODEL; o++) {
                    float dval = w->dxin[t][o]; float *gwfor = gWfo + o * D_FAB; const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) { gwfor[d] += dval * w->fy[t][d]; dyf[d] += dval * wfor[d]; }
                }
                float dr[K_ACTIVE];
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k]; float sdr = 0.0f;
                    for (int d = 0; d < D_FAB; d++) { sdr += dyf[d] * w->fv_rsnap[t][k][d]; GV[s][d] += w->frw[t][k] * dyf[d]; }
                    dr[k] = sdr;
                }
                float sdot_r = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sdot_r += w->frw[t][k] * dr[k];
                float dqh[D_FAB]; memset(dqh, 0, sizeof(dqh));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k]; float dsr = w->frw[t][k] * (dr[k] - sdot_r) * beta_addr;
                    for (int d = 0; d < D_FAB; d++) dqh[d] += dsr * K_bank[s][d];
                }
                float dot_fq = 0.0f; for (int d = 0; d < D_FAB; d++) dot_fq += w->fqh[t][d] * dqh[d];
                float inv_rq = 1.0f / w->frq[t];
                for (int d = 0; d < D_FAB; d++) {
                    float dqr = (dqh[d] - dot_fq * w->fqh[t][d]) * inv_rq;
                    float *gwfqr = gWfq + d * D_MODEL; const float *wfqr = Wfq + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { gwfqr[i] += dqr * w->fn[t][i]; dfn[i] += dqr * wfqr[i]; }
                }
                rms_bwd(w->xout[1][t], gn, w->fr[t], dfn, w->dx[t], ggn);
            }
        } else {
            memcpy(w->dx, w->dxin, (size_t)T * D_MODEL * sizeof(float));
        }
    }
    float *gE = g_out + m->off_E;
    for (int t = 0; t < T; t++) {
        float *ge = gE + toks[t] * D_MODEL;
        for (int i = 0; i < D_MODEL; i++) ge[i] += w->dx[t][i];
    }
    return ce_loss + landauer_pen;
}

static float hlm_eval_o1(const HarboriaLM *m, HLMStateO1 *st, const uint16_t *toks, int T, double *us_tok) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;
    const int H = m->n_heads, dh = m->d_head;
    memset(st, 0, sizeof(*st));
    double t0 = now_sec(), total_loss = 0.0;

    for (int t = 0; t < T - 1; t++) {
        float cur[D_MODEL], xn1[D_MODEL], xc[D_MODEL], kraw[D_MODEL], v[D_MODEL], q[D_MODEL], hy[D_MODEL], xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
        memcpy(cur, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));
        for (int l = 0; l < N_LAYERS; l++) {
            const HDLayerOff *lo = &m->L[l];
            const float *g1 = p + lo->g1, *wc = p + lo->wc, *Wv = p + lo->Wv;
            const float *wa = p + lo->wa, *ba = p + lo->ba, *wb = p + lo->wb, *bb = p + lo->bb, *wg = p + lo->wg, *bg = p + lo->bg;
            const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
            int ffd = lo->ff_dim;
            rms_fwd(cur, g1, xn1, NULL);
            for (int i = 0; i < D_MODEL; i++) xc[i] = wc[i] * xn1[i] + wc[D_MODEL + i] * st->conv[l][0][i] + wc[2 * D_MODEL + i] * st->conv[l][1][i];
            memcpy(st->conv[l][1], st->conv[l][0], D_MODEL * sizeof(float));
            memcpy(st->conv[l][0], xn1, D_MODEL * sizeof(float));
            if (m->use_oa2) {
                wave_kq_fwd(xc, p + lo->dk1, p + lo->dk2, kraw);
                wave_kq_fwd(xc, p + lo->dq1, p + lo->dq2, q);
                for (int o = 0; o < D_MODEL; o++) {
                    float sv = 0.0f; const float *wvr = Wv + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) sv += wvr[i] * xc[i];
                    v[o] = sv;
                }
            } else {
                const float *Wk = p + lo->Wk, *Wq = p + lo->Wq;
                for (int o = 0; o < D_MODEL; o++) {
                    float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xv = xc[i]; sk += wkr[i] * xv; sv += wvr[i] * xv; sq += wqr[i] * xv; }
                    kraw[o] = sk; v[o] = sv; q[o] = sq;
                }
            }
            for (int h = 0; h < H; h++) {
                int hs = h * dh; float n2 = eps_k;
                for (int d = 0; d < dh; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float inv_rk = 1.0f / sqrtf(n2);
                for (int d = 0; d < dh; d++) kraw[hs + d] *= inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xv = xc[i]; za += war[i] * xv; zb += wbr[i] * xv; zg += wgr[i] * xv; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                for (int i = 0; i < dh; i++) {
                    float *Srow = st->S[l][h][i]; float sp = 0.0f;
                    for (int j = 0; j < dh; j++) sp += Srow[j] * kraw[hs + j];
                    float mti = gat * v[hs + i] - alt * bet * sp, sy = 0.0f;
                    for (int j = 0; j < dh; j++) { float nv = alt * Srow[j] + mti * kraw[hs + j]; Srow[j] = nv; sy += nv * q[hs + j]; }
                    hy[hs + i] = sy;
                }
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = cur[o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * hy[i];
                xm[o] = s;
            }
            rms_fwd(xm, g2, xn2, NULL);

            if (m->var == M_V02_DENSE) {
                const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
                for (int f = 0; f < ffd; f++) {
                    float s = b1[f]; const float *w1r = W1 + f * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) s += w1r[i] * xn2[i];
                    fh[f] = tanhf(s);
                }
                for (int o = 0; o < D_MODEL; o++) {
                    float s = xm[o] + b2[o]; const float *w2r = W2 + o * ffd;
                    for (int f = 0; f < ffd; f++) s += w2r[f] * fh[f];
                    cur[o] = s;
                }
            } else {
                if (m->var == M_V03_HWCRF) {
                    const float *d1 = p + lo->wd1, *d2 = d1 + D_MODEL, *d3 = d2 + D_MODEL;
                    float t1[D_MODEL], t2[D_MODEL], u[D_MODEL], vv[D_MODEL], wp[D_MODEL], wdx[D_MODEL];
                    for (int i = 0; i < D_MODEL; i++) { t1[i] = d1[i] * xn2[i]; t2[i] = d2[i] * xn2[i]; }
                    wave_fwd(t1, u); wave_fwd(t2, vv);
                    for (int i = 0; i < D_MODEL; i++) wp[i] = d3[i] * u[i] * tanhf(vv[i]);
                    wave_bwd(wp, wdx);
                    for (int i = 0; i < D_MODEL; i++) cur[i] = xm[i] + wdx[i];
                } else {
                    float gx[D_MODEL], gnext[D_MODEL];
                    memcpy(gx, xn2, D_MODEL * sizeof(float));
                    for (int gl = 0; gl < GIV_LAYERS; gl++) {
                        const float *gp = p + lo->giv_p + gl * (D_MODEL / 2) * 3;
                        for (int pr = 0; pr < D_MODEL / 2; pr++) {
                            int i0, i1; giv_pair(gl, pr, &i0, &i1);
                            float u = gx[i0], vv = gx[i1];
                            float th = gp[pr * 3 + 0] + tanhf(gp[pr * 3 + 1] * u + gp[pr * 3 + 2] * vv);
                            float co = cosf(th), si = sinf(th);
                            gnext[i0] = co * u - si * vv; gnext[i1] = si * u + co * vv;
                        }
                        memcpy(gx, gnext, D_MODEL * sizeof(float));
                    }
                    const float *gsc = p + lo->giv_sc;
                    for (int i = 0; i < D_MODEL; i++) cur[i] = xm[i] + gsc[i] * gx[i];
                }
                const float *U = p + lo->W1, *b = p + lo->b1, *V = p + lo->W2;
                int idx[K_RES];
                sieve192_topk_abs(m->ffn_sieve[l], ffd, xn2, idx);
                for (int j = 0; j < K_RES; j++) {
                    int atom = idx[j]; const float *ua = U + (size_t)atom * D_MODEL;
                    float s = b[atom]; for (int i = 0; i < D_MODEL; i++) s += ua[i] * xn2[i];
                    float a = tanhf(s); const float *va = V + (size_t)atom * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) cur[i] += a * va[i];
                }
            }

            if (l == 1) {
                const float *gn = p + m->F.gn, *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
                float fn[D_MODEL], fq[D_FAB], fk[D_FAB], fv[D_FAB], fy[D_FAB];
                rms_fwd(cur, gn, fn, NULL);
                for (int d = 0; d < D_FAB; d++) {
                    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                    const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xi = fn[i]; sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi; }
                    fq[d] = sq; fk[d] = sk; fv[d] = sv;
                }
                float nq = eps_k, nk = eps_k;
                for (int d = 0; d < D_FAB; d++) { nq += fq[d] * fq[d]; nk += fk[d] * fk[d]; }
                float irq = 1.0f / sqrtf(nq), irk = 1.0f / sqrtf(nk);
                for (int d = 0; d < D_FAB; d++) { fq[d] *= irq; fk[d] *= irk; }

                int r_idx[K_ACTIVE], w_idx[K_ACTIVE];
                sieve_topk8(fq, r_idx);
                float rq_s[K_ACTIVE], mxr = -1e30f, sumr = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[r_idx[k]][d] * fq[d];
                    rq_s[k] = beta_addr * dot; if (rq_s[k] > mxr) mxr = rq_s[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { rq_s[k] = expf(rq_s[k] - mxr); sumr += rq_s[k]; }
                memset(fy, 0, sizeof(fy));
                for (int k = 0; k < K_ACTIVE; k++) {
                    float rw = rq_s[k] / sumr;
                    for (int d = 0; d < D_FAB; d++) fy[d] += rw * st->FV[r_idx[k]][d];
                }
                for (int o = 0; o < D_MODEL; o++) {
                    float s = 0.0f; const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) s += wfor[d] * fy[d];
                    cur[o] += s;
                }

                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fn[i];
                float fg = sigmoidf_s(zg);
                sieve_topk8(fk, w_idx);
                float wk_s[K_ACTIVE], mxw = -1e30f, sumw = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[w_idx[k]][d] * fk[d];
                    wk_s[k] = beta_addr * dot; if (wk_s[k] > mxw) mxw = wk_s[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { wk_s[k] = expf(wk_s[k] - mxw); sumw += wk_s[k]; }
                for (int k = 0; k < K_ACTIVE; k++) {
                    float a = fg * (wk_s[k] / sumw), om = 1.0f - a; int s = w_idx[k];
                    for (int d = 0; d < D_FAB; d++) st->FV[s][d] = om * st->FV[s][d] + a * fv[d];
                }
            }
        }
        float hf[D_MODEL], logits[VOCAB_SIZE], mx = -1e30f;
        rms_fwd(cur, gf, hf, NULL);
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v]; const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * hf[i];
            logits[v] = s; if (s > mx) mx = s;
        }
        float sum = 0.0f; for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
        total_loss += -(double)(logits[toks[t + 1]] - mx - logf(sum));
    }
    *us_tok = ((now_sec() - t0) * 1e6) / (double)(T - 1);
    return (float)(total_loss / (double)(T - 1));
}

static void grad_check_v04(HLMWork *hw) {
    init_tables();
    HarboriaLM m; hlm_init(&m, M_V04B_FULL);
    float *g = (float *)calloc((size_t)m.pb.n, sizeof(float));
    uint16_t toks[12];
    for (int i = 0; i < 12; i++) toks[i] = (uint16_t)(10 + i * 7);
    hlm_fwd_bwd(&m, g, hw, toks, 12, 1, 0);

    int test_idx[6] = {
        m.L[0].dk1 + 5, m.L[0].dq2 + 17,
        m.L[0].giv_p + 12, m.L[0].giv_sc + 4,
        m.L[2].dk1 + 3, m.L[2].giv_p + 27
    };
    const float eps = 1e-3f;
    float max_err = 0.0f;
    for (int i = 0; i < 6; i++) {
        int idx = test_idx[i];
        float orig = m.pb.p[idx];
        m.pb.p[idx] = orig + eps; float lp = hlm_fwd_bwd(&m, NULL, hw, toks, 12, 0, 0);
        m.pb.p[idx] = orig - eps; float lm = hlm_fwd_bwd(&m, NULL, hw, toks, 12, 0, 0);
        m.pb.p[idx] = orig;
        float fd = (lp - lm) / (2.0f * eps);
        float err = fabsf(fd - g[idx]);
        if (err > max_err) max_err = err;
    }
    printf("[Verify] Full v0.4 (OA-2 Wave-KQ + 16x16 + Givens-CRF) Grad Check MaxErr = %.2e\n\n", max_err);
    free(g); pb_free(&m.pb);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(4);

    int train_steps = DEFAULT_STEPS;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0) train_steps = atoi(argv[i + 1]);
    }

    BPECorpus tr = load_bpe_corpus("corpus/train_bpe.bin");
    BPECorpus va = load_bpe_corpus("corpus/val_bpe.bin");
    BPEVocab  vb = load_bpe_vocab("corpus/bpe_vocab.bin");

    HLMWork *hw_thr[4];
    for (int t = 0; t < 4; t++) hw_thr[t] = (HLMWork *)malloc(sizeof(HLMWork));
    HLMStateO1 *st = (HLMStateO1 *)malloc(sizeof(HLMStateO1));

    printf("=== Harboria v0.4 (3 Seeds): Givens-CRF FFN + Leaner OA-2 Organ A ===\n");
    printf("Train: %zu toks | Val: %zu toks | T_train=%d | Steps=%d | Threads=4\n\n",
           tr.len, va.len, T_TRAIN, train_steps);
    grad_check_v04(hw_thr[0]);

    const uint64_t seeds[N_SEEDS] = { 0x123456789ABCDEF0ULL, 0xA5A5A5A55A5A5A5AULL, 0xDEADBEEFCAFEBABEULL };
    const char *names[4] = { "v0.2 Dense", "v0.3 HW-CRF v2", "v0.4a Givens-CRF", "v0.4b Full v0.4" };
    int eval_lens[3] = { 128, 512, 1024 };

    int params[4] = {0};
    double state_kb[4] = {0};
    double res_bpb[N_SEEDS][4][3] = {{{0}}}, res_us[N_SEEDS][4][3] = {{{0}}};
    size_t *batch_pos = (size_t *)malloc((size_t)(train_steps * BATCH_SIZE) * sizeof(size_t));

    for (int si = 0; si < N_SEEDS; si++) {
        printf("================================================================================\n");
        printf("SEED %d/%d (0x%016llx)\n", si + 1, N_SEEDS, (unsigned long long)seeds[si]);
        printf("================================================================================\n");
        rng_s = seeds[si]; init_tables();
        for (int i = 0; i < train_steps * BATCH_SIZE; i++)
            batch_pos[i] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));

        for (int mi = 0; mi < 4; mi++) {
            rng_s = seeds[si] ^ 0x517CC1B727220A95ULL;
            HarboriaLM hb; hlm_init(&hb, (ModelVariant)mi);
            params[mi] = hb.pb.n;
            state_kb[mi] = (double)active_state_bytes(&hb) / 1024.0;
            float *g_thr[4];
            for (int t = 0; t < 4; t++) g_thr[t] = (float *)calloc((size_t)hb.pb.n, sizeof(float));

            printf("[%-16s] Params=%d | State=%.1f KB\n", names[mi], hb.pb.n, state_kb[mi]);
            double t0 = now_sec();
            for (int step = 1; step <= train_steps; step++) {
                hb.lambda_w = LAMBDA_MAX * ((float)step / (float)train_steps);
                pb_zero_g(&hb.pb);
                double loss_sum = 0.0;
                #pragma omp parallel for reduction(+:loss_sum) schedule(static)
                for (int b = 0; b < BATCH_SIZE; b++) {
                    int tid = omp_get_thread_num();
                    memset(g_thr[tid], 0, (size_t)hb.pb.n * sizeof(float));
                    size_t pos = batch_pos[(step - 1) * BATCH_SIZE + b];
                    loss_sum += (double)hlm_fwd_bwd(&hb, g_thr[tid], hw_thr[tid], &tr.toks[pos], T_TRAIN, 1, 1);
                }
                for (int t = 0; t < 4; t++)
                    for (int i = 0; i < hb.pb.n; i++) hb.pb.g[i] += g_thr[t][i];
                float warm = (step <= 10) ? ((float)step / 10.0f) : 1.0f;
                float prog = (float)(step - 1) / (float)train_steps;
                float lr = 3e-3f * warm * (0.2f + 0.8f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
                pb_adamw(&hb.pb, lr, 0.01f, 1.0f / (float)BATCH_SIZE);
                hlm_refresh_ffn_sieve(&hb);
                if (step == 1 || step % LOG_EVERY == 0 || step == train_steps) {
                    float avg_l = (float)(loss_sum / (double)BATCH_SIZE);
                    printf("  step %3d/%d | loss=%.4f | tokPPL=%7.2f | %.1fs\n",
                           step, train_steps, avg_l, expf(avg_l), now_sec() - t0);
                }
            }
            for (int ei = 0; ei < 3; ei++) {
                int T = eval_lens[ei];
                double ce = 0.0, us = 0.0; size_t nb = 0; int nw = 3;
                for (int w = 0; w < nw; w++) {
                    size_t pos = (size_t)w * (size_t)T;
                    if (pos + T >= va.len) pos = 0;
                    double u1 = 0.0;
                    ce += (double)hlm_eval_o1(&hb, st, &va.toks[pos], T, &u1) * (double)(T - 1);
                    us += u1; nb += count_bytes(&vb, &va.toks[pos], T);
                }
                res_bpb[si][mi][ei] = ce / ((double)nb * log(2.0));
                res_us[si][mi][ei]  = us / (double)nw;
            }
            for (int t = 0; t < 4; t++) free(g_thr[t]);
            pb_free(&hb.pb);
        }
        printf("\n[Seed %d Summary] T=1024 BPB: ", si + 1);
        for (int mi = 0; mi < 4; mi++) printf("%s=%.3f%s", names[mi], res_bpb[si][mi][2], (mi < 3) ? " | " : "\n\n");
    }

    printf("================================================================================\n");
    printf("=== 3-SEED MEAN +- STD UNSEEN VALIDATION & 8x EXTRAPOLATION (BPE-2048) ===\n");
    printf("================================================================================\n");
    printf("Model            |  Params | State KB | T=128 BPB      | T=512 BPB      | T=1024 BPB     | us/tok (T=1024)\n");
    printf("-----------------+---------+----------+----------------+----------------+----------------+----------------\n");
    for (int mi = 0; mi < 4; mi++) {
        double mu[3] = {0}, sd[3] = {0}, mu_us = 0.0;
        for (int ei = 0; ei < 3; ei++) {
            for (int si = 0; si < N_SEEDS; si++) mu[ei] += res_bpb[si][mi][ei];
            mu[ei] /= N_SEEDS;
            double v = 0.0;
            for (int si = 0; si < N_SEEDS; si++) { double d = res_bpb[si][mi][ei] - mu[ei]; v += d * d; }
            sd[ei] = sqrt(v / N_SEEDS);
        }
        for (int si = 0; si < N_SEEDS; si++) mu_us += res_us[si][mi][2];
        mu_us /= N_SEEDS;
        printf("%-16s | %7d | %8.1f | %5.3f +- %.3f | %5.3f +- %.3f | %5.3f +- %.3f | %14.1f\n",
               names[mi], params[mi], state_kb[mi], mu[0], sd[0], mu[1], sd[1], mu[2], sd[2], mu_us);
    }

    for (int t = 0; t < 4; t++) free(hw_thr[t]);
    free(st); free(batch_pos); free(tr.toks); free(va.toks); free_bpe_vocab(&vb);
    return 0;
}
