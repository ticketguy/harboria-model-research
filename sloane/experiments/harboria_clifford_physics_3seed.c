#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — 3-Seed Clifford & Physics FFN Lab (C11, CPU-First)
 * Compares 5 FFN designs across 3 distinct seeds:
 *   M0: Dense MLP       (standard brute-force W1 -> tanh -> W2 baseline)
 *   M1: HW-CRF v2       (FWHT-Wave blender + self-addressed SieveD Top-32 filing cabinet)
 *   M2: HC-CRF          (FWHT-Clifford quaternion blender + self-addressed SieveD Top-32)
 *   M3: MB-Clifford     (Multi-Band Clifford: 4 parallel frequency-band 4D rotations)
 *   M4: Local-Givens    (Energy-preserving local 2D pairwise rotations, ||y|| == ||x||)
 *
 * Tests:
 *   0. Exact orthogonality / energy conservation & finite-diff gradient checks
 *   1. Task A (3 seeds): Nonlinear spectral & cross-channel mixing (D=192)
 *   2. Task B (3 seeds): 512-pair associative recall in R^192
 *   3. Bench C: Single-token CPU latency at 1M (D=192), 10M (D=384), 100M (D=768)
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_clifford_physics_3seed.c -lm -o harboria_clifford_physics_3seed
 * Run:     ./harboria_clifford_physics_3seed
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define D_BENCH     192
#define E_BENCH     448
#define K_RES_1M    32
#define N_BANDS     4
#define GIV_LAYERS  4
#define MAX_D       768
#define MAX_WORDS   (MAX_D / 64)
#define N_SEEDS     3
#define N_MODELS    5

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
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
static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ============================================================================
 * EXACT ORTHOGONAL FACTORIZED WAVE TRANSFORM W_D (D = 3 * P, P power of 2)
 * ============================================================================ */
static void fwht_block(float *v, int P) {
    for (int len = 1; len < P; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < P; i += step) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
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
static void wave_fwd(const float *in, float *out, int D) {
    int P = D / 3;
    if (out != in) memcpy(out, in, (size_t)D * sizeof(float));
    fwht_block(out, P); fwht_block(out + P, P); fwht_block(out + 2 * P, P);
    householder3_mix(out, P);
}
static void wave_bwd(const float *in, float *out, int D) {
    int P = D / 3;
    if (out != in) memcpy(out, in, (size_t)D * sizeof(float));
    householder3_mix(out, P);
    fwht_block(out, P); fwht_block(out + P, P); fwht_block(out + 2 * P, P);
}

/* ============================================================================
 * FULL-D SELF-ADDRESSED 2-BIT SIEVED (-mpopcnt)
 * ============================================================================ */
typedef struct { uint64_t pos[MAX_WORDS], mag[MAX_WORDS]; } SieveD;

static inline SieveD sieveD_encode(const float *v, int D) {
    SieveD sk; memset(&sk, 0, sizeof(sk));
    float s2 = 1e-12f;
    for (int d = 0; d < D; d++) s2 += v[d] * v[d];
    float thr = 0.6745f * sqrtf(s2 / (float)D);
    for (int d = 0; d < D; d++) {
        int w = d >> 6, bit = d & 63;
        if (v[d] >= 0.0f) sk.pos[w] |= (1ULL << bit);
        if (fabsf(v[d]) >= thr) sk.mag[w] |= (1ULL << bit);
    }
    return sk;
}
static inline int sieveD_score(const SieveD *q, const SieveD *s, int n_words, int D) {
    int pos_sum = 0, norm_sum = 0;
    for (int w = 0; w < n_words; w++) {
        uint64_t eq = ~(q->pos[w] ^ s->pos[w]);
        uint64_t any_hi = q->mag[w] | s->mag[w];
        uint64_t both_hi = q->mag[w] & s->mag[w];
        pos_sum += __builtin_popcountll(eq)
                 + __builtin_popcountll(eq & any_hi)
                 + __builtin_popcountll(eq & both_hi);
        norm_sum += __builtin_popcountll(any_hi) + __builtin_popcountll(both_hi);
    }
    return 2 * pos_sum - (D + norm_sum);
}
static void sieveD_topk_abs(const SieveD *bank, int E, const float *x, int D, int K, int *out_idx) {
    SieveD qx = sieveD_encode(x, D);
    int n_words = (D + 63) >> 6;
    int top_sc[128];
    for (int k = 0; k < K; k++) { out_idx[k] = k; top_sc[k] = -100000; }
    int min_k = 0, min_sc = -100000;
    for (int m = 0; m < E; m++) {
        int sc = sieveD_score(&qx, &bank[m], n_words, D);
        int asc = (sc < 0) ? -sc : sc;
        if (asc > min_sc) {
            out_idx[min_k] = m; top_sc[min_k] = asc;
            min_sc = top_sc[0]; min_k = 0;
            for (int k = 1; k < K; k++)
                if (top_sc[k] < min_sc) { min_sc = top_sc[k]; min_k = k; }
        }
    }
}

/* ============================================================================
 * ADAM PARAMETER BUFFER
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
static void pb_adam(ParamBuf *pb, float lr, float inv_scale) {
    pb->step++;
    double g2 = 0.0;
    for (int i = 0; i < pb->n; i++) { pb->g[i] *= inv_scale; g2 += (double)pb->g[i] * pb->g[i]; }
    float gn = (float)sqrt(g2), clip = (gn > 2.0f) ? (2.0f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step), bc2 = 1.0f - powf(b2, (float)pb->step);
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        pb->p[i] -= lr * (pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps);
    }
}

/* ============================================================================
 * M0: DENSE MLP FFN
 * ============================================================================ */
typedef struct { ParamBuf pb; int D, FF, off_W1, off_b1, off_W2, off_b2; } DenseFFN;
static void m0_init(DenseFFN *m, int D, int FF) {
    m->D = D; m->FF = FF;
    int off = 0;
    m->off_W1 = off; off += FF * D; m->off_b1 = off; off += FF;
    m->off_W2 = off; off += D * FF; m->off_b2 = off; off += D;
    pb_alloc(&m->pb, off);
    float s1 = sqrtf(1.0f / (float)D), s2 = sqrtf(1.0f / (float)FF);
    for (int i = 0; i < FF * D; i++) m->pb.p[m->off_W1 + i] = rand_sym(s1);
    for (int i = 0; i < D * FF; i++) m->pb.p[m->off_W2 + i] = rand_sym(s2 * 0.5f);
}
static void m0_fwd_bwd(const DenseFFN *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, FF = m->FF;
    const float *W1 = m->pb.p + m->off_W1, *b1 = m->pb.p + m->off_b1;
    const float *W2 = m->pb.p + m->off_W2, *b2 = m->pb.p + m->off_b2;
    float h[3072];
    for (int f = 0; f < FF; f++) {
        float s = b1[f]; const float *w1r = W1 + (size_t)f * D;
        for (int i = 0; i < D; i++) s += w1r[i] * x[i];
        h[f] = tanhf(s);
    }
    for (int o = 0; o < D; o++) {
        float s = b2[o]; const float *w2r = W2 + (size_t)o * FF;
        for (int f = 0; f < FF; f++) s += w2r[f] * h[f];
        y[o] = s;
    }
    if (!dy || !g_out) return;
    float *gW1 = g_out + m->off_W1, *gb1 = g_out + m->off_b1, *gW2 = g_out + m->off_W2, *gb2 = g_out + m->off_b2;
    float dh[3072]; memset(dh, 0, (size_t)FF * sizeof(float));
    for (int o = 0; o < D; o++) {
        float d = dy[o]; gb2[o] += d;
        float *gw2 = gW2 + (size_t)o * FF; const float *w2 = W2 + (size_t)o * FF;
        for (int f = 0; f < FF; f++) { gw2[f] += d * h[f]; dh[f] += d * w2[f]; }
    }
    for (int f = 0; f < FF; f++) {
        float dz = dh[f] * (1.0f - h[f] * h[f]); gb1[f] += dz;
        float *gw1 = gW1 + (size_t)f * D;
        for (int i = 0; i < D; i++) gw1[i] += dz * x[i];
    }
}

/* ============================================================================
 * M1 / M2: HW-CRF v2 (use_clifford=0) & HC-CRF (use_clifford=1)
 * ============================================================================ */
typedef struct {
    ParamBuf pb;
    int D, E, K_res, use_clifford;
    int off_d1, off_d2, off_d3, off_U, off_b, off_V;
    SieveD *sieve;
} CRFModel;

static void crf_refresh_sieve(CRFModel *m) {
    const float *U = m->pb.p + m->off_U;
    for (int e = 0; e < m->E; e++) m->sieve[e] = sieveD_encode(U + (size_t)e * m->D, m->D);
}
static void crf_init(CRFModel *m, int D, int E, int K_res, int use_clifford) {
    m->D = D; m->E = E; m->K_res = K_res; m->use_clifford = use_clifford;
    int off = 0;
    m->off_d1 = off; off += D; m->off_d2 = off; off += D; m->off_d3 = off; off += D;
    m->off_U  = off; off += E * D; m->off_b = off; off += E; m->off_V = off; off += E * D;
    pb_alloc(&m->pb, off);
    for (int i = 0; i < D; i++) {
        m->pb.p[m->off_d1 + i] = 1.0f + rand_sym(0.15f);
        m->pb.p[m->off_d2 + i] = 1.0f + rand_sym(0.15f);
        m->pb.p[m->off_d3 + i] = rand_sym(0.3f);
    }
    float su = sqrtf(1.0f / (float)D), sv = sqrtf(1.0f / (float)K_res);
    for (int i = 0; i < E * D; i++) m->pb.p[m->off_U + i] = rand_sym(su);
    for (int i = 0; i < E * D; i++) m->pb.p[m->off_V + i] = rand_sym(sv * 0.5f);
    m->sieve = (SieveD *)malloc((size_t)E * sizeof(SieveD));
    crf_refresh_sieve(m);
}
static void crf_free(CRFModel *m) { pb_free(&m->pb); free(m->sieve); }

static void crf_fwd_bwd(const CRFModel *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, E = m->E, Kr = m->K_res;
    if (D <= 0 || D > MAX_D) return;
    const float *d1 = m->pb.p + m->off_d1, *d2 = m->pb.p + m->off_d2, *d3 = m->pb.p + m->off_d3;
    const float *U = m->pb.p + m->off_U, *b = m->pb.p + m->off_b, *V = m->pb.p + m->off_V;

    float t1[MAX_D], t2[MAX_D], wu[MAX_D], wv[MAX_D], wth[MAX_D], wc[MAX_D], wp[MAX_D];
    for (int i = 0; i < D; i++) { t1[i] = d1[i] * x[i]; t2[i] = d2[i] * x[i]; }
    wave_fwd(t1, wu, D);
    wave_fwd(t2, wv, D);
    for (int i = 0; i < D; i++) wth[i] = tanhf(wv[i]);

    if (!m->use_clifford) {
        for (int i = 0; i < D; i++) wc[i] = wu[i] * wth[i];
    } else {
        for (int g = 0; g < D; g += 4) {
            float a0 = wu[g], a1 = wu[g+1], a2 = wu[g+2], a3 = wu[g+3];
            float r0 = wth[g], r1 = wth[g+1], r2 = wth[g+2], r3 = wth[g+3];
            wc[g]   = a0*r0 - a1*r1 - a2*r2 - a3*r3;
            wc[g+1] = a0*r1 + a1*r0 + a2*r3 - a3*r2;
            wc[g+2] = a0*r2 - a1*r3 + a2*r0 + a3*r1;
            wc[g+3] = a0*r3 + a1*r2 - a2*r1 + a3*r0;
        }
    }
    for (int i = 0; i < D; i++) wp[i] = d3[i] * wc[i];
    wave_bwd(wp, y, D);

    int idx[128];
    sieveD_topk_abs(m->sieve, E, x, D, Kr, idx);
    float act[128];
    for (int j = 0; j < Kr; j++) {
        int atom = idx[j];
        const float *ua = U + (size_t)atom * D;
        float s = b[atom];
        for (int i = 0; i < D; i++) s += ua[i] * x[i];
        float a = tanhf(s); act[j] = a;
        const float *va = V + (size_t)atom * D;
        for (int i = 0; i < D; i++) y[i] += a * va[i];
    }
    if (!dy || !g_out) return;

    float *gd1 = g_out + m->off_d1, *gd2 = g_out + m->off_d2, *gd3 = g_out + m->off_d3;
    float dp[MAX_D], dc[MAX_D], du[MAX_D], dv[MAX_D], dx1[MAX_D], dx2[MAX_D];
    wave_fwd(dy, dp, D);
    for (int i = 0; i < D; i++) { gd3[i] += dp[i] * wc[i]; dc[i] = dp[i] * d3[i]; }
    if (!m->use_clifford) {
        for (int i = 0; i < D; i++) {
            du[i] = dc[i] * wth[i];
            dv[i] = dc[i] * wu[i] * (1.0f - wth[i] * wth[i]);
        }
    } else {
        for (int g = 0; g < D; g += 4) {
            float dc0 = dc[g], dc1 = dc[g+1], dc2 = dc[g+2], dc3 = dc[g+3];
            float a0 = wu[g], a1 = wu[g+1], a2 = wu[g+2], a3 = wu[g+3];
            float r0 = wth[g], r1 = wth[g+1], r2 = wth[g+2], r3 = wth[g+3];
            du[g]   =  dc0*r0 + dc1*r1 + dc2*r2 + dc3*r3;
            du[g+1] = -dc0*r1 + dc1*r0 - dc2*r3 + dc3*r2;
            du[g+2] = -dc0*r2 + dc1*r3 + dc2*r0 - dc3*r1;
            du[g+3] = -dc0*r3 - dc1*r2 + dc2*r1 + dc3*r0;
            float dr0 =  dc0*a0 + dc1*a1 + dc2*a2 + dc3*a3;
            float dr1 = -dc0*a1 + dc1*a0 + dc2*a3 - dc3*a2;
            float dr2 = -dc0*a2 - dc1*a3 + dc2*a0 + dc3*a1;
            float dr3 = -dc0*a3 + dc1*a2 - dc2*a1 + dc3*a0;
            dv[g]   = dr0 * (1.0f - r0*r0);
            dv[g+1] = dr1 * (1.0f - r1*r1);
            dv[g+2] = dr2 * (1.0f - r2*r2);
            dv[g+3] = dr3 * (1.0f - r3*r3);
        }
    }
    wave_bwd(du, dx1, D); wave_bwd(dv, dx2, D);
    for (int i = 0; i < D; i++) { gd1[i] += dx1[i] * x[i]; gd2[i] += dx2[i] * x[i]; }

    float *gU = g_out + m->off_U, *gb = g_out + m->off_b, *gV = g_out + m->off_V;
    for (int j = 0; j < Kr; j++) {
        int atom = idx[j];
        const float *va = V + (size_t)atom * D;
        float *gva = gV + (size_t)atom * D;
        float dv_dot = 0.0f, a = act[j];
        for (int i = 0; i < D; i++) { dv_dot += dy[i] * va[i]; gva[i] += a * dy[i]; }
        float dz = dv_dot * (1.0f - a * a); gb[atom] += dz;
        float *gua = gU + (size_t)atom * D;
        for (int i = 0; i < D; i++) gua[i] += dz * x[i];
    }
}

/* ============================================================================
 * M3: MULTI-BAND CLIFFORD (4 PARALLEL FREQUENCY-BAND 4D ROTATION CHANNELS)
 *   Like 4 radio stations at different frequencies: each band has its own
 *   (d1_b, d2_b, d3_b) tuning knobs and band-shift, summed in spectral space
 *   before a single inverse W_D^T.
 * ============================================================================ */
typedef struct { ParamBuf pb; int D, B; } MBClifford;

static void m3_init(MBClifford *m, int D, int B) {
    m->D = D; m->B = B;
    pb_alloc(&m->pb, B * 3 * D);
    for (int b = 0; b < B; b++) {
        float *d1 = m->pb.p + b * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        for (int i = 0; i < D; i++) {
            d1[i] = 1.0f + rand_sym(0.35f);
            d2[i] = 1.0f + rand_sym(0.35f);
            d3[i] = rand_sym(0.4f / sqrtf((float)B));
        }
    }
}
static void m3_fwd_bwd(const MBClifford *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, B = m->B;
    if (D <= 0 || D > MAX_D) return;
    float a[N_BANDS][MAX_D], bvec[N_BANDS][MAX_D], tb[N_BANDS][MAX_D], c[N_BANDS][MAX_D];
    float p_sum[MAX_D]; memset(p_sum, 0, (size_t)D * sizeof(float));

    for (int bi = 0; bi < B; bi++) {
        const float *d1 = m->pb.p + bi * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        float t1[MAX_D], t2[MAX_D];
        /* Cyclic band shift so each band pairs different spectral neighbors */
        int shift = (bi * 4) % D;
        for (int i = 0; i < D; i++) { t1[i] = d1[i] * x[i]; t2[i] = d2[i] * x[(i + shift) % D]; }
        wave_fwd(t1, a[bi], D);
        wave_fwd(t2, bvec[bi], D);
        for (int i = 0; i < D; i++) tb[bi][i] = tanhf(bvec[bi][i]);
        for (int g = 0; g < D; g += 4) {
            float a0 = a[bi][g], a1 = a[bi][g+1], a2 = a[bi][g+2], a3 = a[bi][g+3];
            float r0 = tb[bi][g], r1 = tb[bi][g+1], r2 = tb[bi][g+2], r3 = tb[bi][g+3];
            c[bi][g]   = a0*r0 - a1*r1 - a2*r2 - a3*r3;
            c[bi][g+1] = a0*r1 + a1*r0 + a2*r3 - a3*r2;
            c[bi][g+2] = a0*r2 - a1*r3 + a2*r0 + a3*r1;
            c[bi][g+3] = a0*r3 + a1*r2 - a2*r1 + a3*r0;
        }
        for (int i = 0; i < D; i++) p_sum[i] += d3[i] * c[bi][i];
    }
    wave_bwd(p_sum, y, D);
    if (!dy || !g_out) return;

    float dp[MAX_D];
    wave_fwd(dy, dp, D);
    for (int bi = 0; bi < B; bi++) {
        const float *d3 = m->pb.p + bi * 3 * D + 2 * D;
        float *gd1 = g_out + bi * 3 * D, *gd2 = gd1 + D, *gd3 = gd2 + D;
        float dc[MAX_D], da[MAX_D], db[MAX_D], dx1[MAX_D], dx2[MAX_D];
        int shift = (bi * 4) % D;
        for (int i = 0; i < D; i++) { gd3[i] += dp[i] * c[bi][i]; dc[i] = dp[i] * d3[i]; }
        for (int g = 0; g < D; g += 4) {
            float dc0 = dc[g], dc1 = dc[g+1], dc2 = dc[g+2], dc3 = dc[g+3];
            float a0 = a[bi][g], a1 = a[bi][g+1], a2 = a[bi][g+2], a3 = a[bi][g+3];
            float r0 = tb[bi][g], r1 = tb[bi][g+1], r2 = tb[bi][g+2], r3 = tb[bi][g+3];
            da[g]   =  dc0*r0 + dc1*r1 + dc2*r2 + dc3*r3;
            da[g+1] = -dc0*r1 + dc1*r0 - dc2*r3 + dc3*r2;
            da[g+2] = -dc0*r2 + dc1*r3 + dc2*r0 - dc3*r1;
            da[g+3] = -dc0*r3 - dc1*r2 + dc2*r1 + dc3*r0;
            float dr0 =  dc0*a0 + dc1*a1 + dc2*a2 + dc3*a3;
            float dr1 = -dc0*a1 + dc1*a0 + dc2*a3 - dc3*a2;
            float dr2 = -dc0*a2 - dc1*a3 + dc2*a0 + dc3*a1;
            float dr3 = -dc0*a3 + dc1*a2 - dc2*a1 + dc3*a0;
            db[g]   = dr0 * (1.0f - r0*r0);
            db[g+1] = dr1 * (1.0f - r1*r1);
            db[g+2] = dr2 * (1.0f - r2*r2);
            db[g+3] = dr3 * (1.0f - r3*r3);
        }
        wave_bwd(da, dx1, D); wave_bwd(db, dx2, D);
        for (int i = 0; i < D; i++) {
            gd1[i] += dx1[i] * x[i];
            gd2[i] += dx2[i] * x[(i + shift) % D];
        }
    }
}

/* ============================================================================
 * M4: LOCAL ENERGY-PRESERVING GIVENS TWISTS (NO GLOBAL SMEARING)
 *   4 staggered layers of local 2D rotations with data-dependent angle
 *   theta = base + gate * tanh(a*u + b*v). Conserves EXACT vector energy:
 *     ||h_{l+1}||_2 == ||h_l||_2  to machine precision!
 * ============================================================================ */
typedef struct { ParamBuf pb; int D, L; } LocalGivens;

static void m4_init(LocalGivens *m, int D, int L) {
    m->D = D; m->L = L;
    int pairs = D / 2;
    /* Per layer per pair: (theta0, g_u, g_v) + final output scale D */
    pb_alloc(&m->pb, L * pairs * 3 + D);
    for (int l = 0; l < L; l++) {
        float *lp = m->pb.p + l * pairs * 3;
        for (int p = 0; p < pairs; p++) {
            lp[p * 3 + 0] = rand_sym(1.2f);  /* base angle */
            lp[p * 3 + 1] = rand_sym(0.5f);  /* u sensitivity */
            lp[p * 3 + 2] = rand_sym(0.5f);  /* v sensitivity */
        }
    }
    float *sc = m->pb.p + L * pairs * 3;
    for (int i = 0; i < D; i++) sc[i] = 1.0f;
}

static void m4_fwd_bwd(const LocalGivens *m, const float *x, const float *dy, float *y, float *g_out,
                       float *out_norm_err) {
    int D = m->D, L = m->L, pairs = D / 2;
    float xs[GIV_LAYERS + 1][MAX_D];
    float th_s[GIV_LAYERS][MAX_D / 2], c_s[GIV_LAYERS][MAX_D / 2], s_s[GIV_LAYERS][MAX_D / 2], t_s[GIV_LAYERS][MAX_D / 2];
    memcpy(xs[0], x, (size_t)D * sizeof(float));

    for (int l = 0; l < L; l++) {
        const float *lp = m->pb.p + l * pairs * 3;
        int stride = (l == 0) ? 1 : ((l == 1) ? 2 : ((l == 2) ? 7 : 17));
        for (int p = 0; p < pairs; p++) {
            int i0 = (2 * p) % D;
            int i1 = (2 * p + stride) % D;
            if (i1 == i0) i1 = (i0 + 1) % D;
            /* Disjoint pairing via even/odd shifted layout */
            if (l == 0) { i0 = 2 * p; i1 = 2 * p + 1; }
            else if (l == 1) { i0 = (2 * p + 1) % D; i1 = (2 * p + 2) % D; }
            else if (l == 2) { i0 = p; i1 = p + pairs; }
            else { i0 = (p + 17) % pairs; i1 = ((p + 53) % pairs) + pairs; }
            float u = xs[l][i0], v = xs[l][i1];
            float raw = lp[p * 3 + 1] * u + lp[p * 3 + 2] * v;
            float tv = tanhf(raw);
            float th = lp[p * 3 + 0] + tv;
            float co = cosf(th), si = sinf(th);
            th_s[l][p] = th; c_s[l][p] = co; s_s[l][p] = si; t_s[l][p] = tv;
            xs[l + 1][i0] = co * u - si * v;
            xs[l + 1][i1] = si * u + co * v;
        }
    }
    if (out_norm_err) {
        float n0 = 0.0f, n1 = 0.0f;
        for (int i = 0; i < D; i++) { n0 += xs[0][i] * xs[0][i]; n1 += xs[L][i] * xs[L][i]; }
        *out_norm_err = fabsf(sqrtf(n1) - sqrtf(n0));
    }
    const float *sc = m->pb.p + L * pairs * 3;
    for (int i = 0; i < D; i++) y[i] = sc[i] * xs[L][i] - x[i];
    if (!dy || !g_out) return;

    float *gsc = g_out + L * pairs * 3;
    float cur_dy[MAX_D];
    for (int i = 0; i < D; i++) { gsc[i] += dy[i] * xs[L][i]; cur_dy[i] = dy[i] * sc[i]; }

    for (int l = L - 1; l >= 0; l--) {
        const float *lp = m->pb.p + l * pairs * 3;
        float *glp = g_out + l * pairs * 3;
        float prev_dy[MAX_D];
        for (int p = 0; p < pairs; p++) {
            int i0, i1;
            if (l == 0) { i0 = 2 * p; i1 = 2 * p + 1; }
            else if (l == 1) { i0 = (2 * p + 1) % D; i1 = (2 * p + 2) % D; }
            else if (l == 2) { i0 = p; i1 = p + pairs; }
            else { i0 = (p + 17) % pairs; i1 = ((p + 53) % pairs) + pairs; }
            float u = xs[l][i0], v = xs[l][i1];
            float co = c_s[l][p], si = s_s[l][p], tv = t_s[l][p];
            float du_out = cur_dy[i0], dv_out = cur_dy[i1];
            float dth = du_out * (-si * u - co * v) + dv_out * (co * u - si * v);
            float draw = dth * (1.0f - tv * tv);
            glp[p * 3 + 0] += dth;
            glp[p * 3 + 1] += draw * u;
            glp[p * 3 + 2] += draw * v;
            prev_dy[i0] = du_out * co + dv_out * si + draw * lp[p * 3 + 1];
            prev_dy[i1] = -du_out * si + dv_out * co + draw * lp[p * 3 + 2];
        }
        memcpy(cur_dy, prev_dy, (size_t)D * sizeof(float));
    }
}

/* ============================================================================
 * VERIFY ENERGY CONSERVATION & GRADIENTS
 * ============================================================================ */
static void verify_all(void) {
    float x[D_BENCH], y[D_BENCH], dy[D_BENCH];
    for (int i = 0; i < D_BENCH; i++) { x[i] = rand_gauss(); dy[i] = rand_sym(1.0f); }
    const float eps = 1e-3f;

    /* HC-CRF grad check */
    CRFModel hc; crf_init(&hc, D_BENCH, E_BENCH, K_RES_1M, 1);
    pb_zero_g(&hc.pb); crf_fwd_bwd(&hc, x, dy, y, hc.pb.g);
    float e_hc = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = (c < 6) ? (int)(xorshift64() % (uint64_t)(3 * D_BENCH))
                          : (hc.off_U + (int)(xorshift64() % (uint64_t)(hc.pb.n - hc.off_U)));
        float orig = hc.pb.p[idx];
        hc.pb.p[idx] = orig + eps; crf_fwd_bwd(&hc, x, NULL, y, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        hc.pb.p[idx] = orig - eps; crf_fwd_bwd(&hc, x, NULL, y, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        hc.pb.p[idx] = orig;
        float e = fabsf((lp - lm) / (2.0f * eps) - hc.pb.g[idx]);
        if (e > e_hc) e_hc = e;
    }
    crf_free(&hc);

    /* MB-Clifford grad check */
    MBClifford mb; m3_init(&mb, D_BENCH, N_BANDS);
    pb_zero_g(&mb.pb); m3_fwd_bwd(&mb, x, dy, y, mb.pb.g);
    float e_mb = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = (int)(xorshift64() % (uint64_t)mb.pb.n);
        float orig = mb.pb.p[idx];
        mb.pb.p[idx] = orig + eps; m3_fwd_bwd(&mb, x, NULL, y, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        mb.pb.p[idx] = orig - eps; m3_fwd_bwd(&mb, x, NULL, y, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        mb.pb.p[idx] = orig;
        float e = fabsf((lp - lm) / (2.0f * eps) - mb.pb.g[idx]);
        if (e > e_mb) e_mb = e;
    }
    pb_free(&mb.pb);

    /* Local-Givens energy conservation + grad check */
    LocalGivens lg; m4_init(&lg, D_BENCH, GIV_LAYERS);
    float norm_err = 0.0f;
    pb_zero_g(&lg.pb); m4_fwd_bwd(&lg, x, dy, y, lg.pb.g, &norm_err);
    float e_lg = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = (int)(xorshift64() % (uint64_t)lg.pb.n);
        float orig = lg.pb.p[idx];
        lg.pb.p[idx] = orig + eps; m4_fwd_bwd(&lg, x, NULL, y, NULL, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        lg.pb.p[idx] = orig - eps; m4_fwd_bwd(&lg, x, NULL, y, NULL, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        lg.pb.p[idx] = orig;
        float e = fabsf((lp - lm) / (2.0f * eps) - lg.pb.g[idx]);
        if (e > e_lg) e_lg = e;
    }
    pb_free(&lg.pb);

    printf("[Verify] Local-Givens Energy Conservation Error: |norm(h_L)-norm(x)| = %.2e\n", norm_err);
    printf("[Verify] Finite-Diff Grad MaxErr: HC-CRF=%.2e | MB-Clifford=%.2e | Local-Givens=%.2e\n\n",
           e_hc, e_mb, e_lg);
}

static void gen_task_a(float *x, float *y, int D) {
    float n2 = 1e-12f;
    for (int i = 0; i < D; i++) { x[i] = rand_gauss(); n2 += x[i] * x[i]; }
    float inv = sqrtf((float)D) / sqrtf(n2);
    for (int i = 0; i < D; i++) x[i] *= inv;
    float wx[MAX_D]; wave_fwd(x, wx, D);
    for (int i = 0; i < D; i++) {
        int j = (i + 17) % D;
        y[i] = 0.8f * wx[i] * tanhf(wx[j]) + 0.5f * (x[i] * x[(i + 1) % D] - x[(i + 2) % D] * x[(i + 3) % D]);
    }
}

static void run_tasks(void) {
    const uint64_t seeds[N_SEEDS] = { 0x9E3779B97F4A7C15ULL, 0xA5A5A5A55A5A5A5AULL, 0xDEADBEEFCAFEBABEULL };
    const char *mnames[N_MODELS] = {
        "M0 Dense MLP     ",
        "M1 HW-CRF v2     ",
        "M2 HC-CRF (Clif) ",
        "M3 MB-Clifford   ",
        "M4 Local-Givens  "
    };
    int mparams[N_MODELS] = {0};
    double resA[N_SEEDS][N_MODELS] = {{0}};
    double topB[N_SEEDS][N_MODELS] = {{0}}, mseB[N_SEEDS][N_MODELS] = {{0}};

    printf("=== Task A (3 Seeds): Nonlinear Spectral Mixing (D=%d, 300 steps) ===\n", D_BENCH);
    for (int si = 0; si < N_SEEDS; si++) {
        rng_s = seeds[si];
        DenseFFN m0;    m0_init(&m0, D_BENCH, E_BENCH);
        CRFModel m1;    crf_init(&m1, D_BENCH, E_BENCH, K_RES_1M, 0);
        CRFModel m2;    crf_init(&m2, D_BENCH, E_BENCH, K_RES_1M, 1);
        MBClifford m3;  m3_init(&m3, D_BENCH, N_BANDS);
        LocalGivens m4; m4_init(&m4, D_BENCH, GIV_LAYERS);
        mparams[0]=m0.pb.n; mparams[1]=m1.pb.n; mparams[2]=m2.pb.n; mparams[3]=m3.pb.n; mparams[4]=m4.pb.n;

        const int steps = 300, bs = 16;
        float x[D_BENCH], yt[D_BENCH], yp[D_BENCH], dy[D_BENCH];
        for (int st = 1; st <= steps; st++) {
            pb_zero_g(&m0.pb); pb_zero_g(&m1.pb); pb_zero_g(&m2.pb); pb_zero_g(&m3.pb); pb_zero_g(&m4.pb);
            for (int b = 0; b < bs; b++) {
                gen_task_a(x, yt, D_BENCH);
                m0_fwd_bwd(&m0, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-yt[i])/D_BENCH; m0_fwd_bwd(&m0, x, dy, yp, m0.pb.g);
                crf_fwd_bwd(&m1, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-yt[i])/D_BENCH; crf_fwd_bwd(&m1, x, dy, yp, m1.pb.g);
                crf_fwd_bwd(&m2, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-yt[i])/D_BENCH; crf_fwd_bwd(&m2, x, dy, yp, m2.pb.g);
                m3_fwd_bwd(&m3, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-yt[i])/D_BENCH; m3_fwd_bwd(&m3, x, dy, yp, m3.pb.g);
                m4_fwd_bwd(&m4, x, NULL, yp, NULL, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-yt[i])/D_BENCH; m4_fwd_bwd(&m4, x, dy, yp, m4.pb.g, NULL);
            }
            pb_adam(&m0.pb, 3e-3f, 1.0f/bs); pb_adam(&m1.pb, 5e-3f, 1.0f/bs); crf_refresh_sieve(&m1);
            pb_adam(&m2.pb, 5e-3f, 1.0f/bs); crf_refresh_sieve(&m2);
            pb_adam(&m3.pb, 1e-2f, 1.0f/bs); pb_adam(&m4.pb, 1e-2f, 1.0f/bs);
        }
        double mse[N_MODELS] = {0}; const int ne = 200;
        for (int t = 0; t < ne; t++) {
            gen_task_a(x, yt, D_BENCH);
            m0_fwd_bwd(&m0, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++){float d=yp[i]-yt[i];mse[0]+=d*d;}
            crf_fwd_bwd(&m1, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++){float d=yp[i]-yt[i];mse[1]+=d*d;}
            crf_fwd_bwd(&m2, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++){float d=yp[i]-yt[i];mse[2]+=d*d;}
            m3_fwd_bwd(&m3, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++){float d=yp[i]-yt[i];mse[3]+=d*d;}
            m4_fwd_bwd(&m4, x, NULL, yp, NULL, NULL); for (int i=0;i<D_BENCH;i++){float d=yp[i]-yt[i];mse[4]+=d*d;}
        }
        for (int mi = 0; mi < N_MODELS; mi++) resA[si][mi] = mse[mi] / (double)(ne * D_BENCH);
        printf("  Seed %d: Dense=%.4f | HW-CRF=%.4f | HC-CRF=%.4f | MB-Clif=%.4f | Givens=%.4f\n",
               si+1, resA[si][0], resA[si][1], resA[si][2], resA[si][3], resA[si][4]);
        pb_free(&m0.pb); crf_free(&m1); crf_free(&m2); pb_free(&m3.pb); pb_free(&m4.pb);
    }
    printf("  --- 3-Seed Mean +- Std ---\n");
    for (int mi = 0; mi < N_MODELS; mi++) {
        double mu = (resA[0][mi]+resA[1][mi]+resA[2][mi])/3.0;
        double sd = sqrt(((resA[0][mi]-mu)*(resA[0][mi]-mu)+(resA[1][mi]-mu)*(resA[1][mi]-mu)+(resA[2][mi]-mu)*(resA[2][mi]-mu))/3.0);
        printf("  %s (%6d params): Test MSE = %.4f +- %.4f\n", mnames[mi], mparams[mi], mu, sd);
    }

    printf("\n=== Task B (3 Seeds): 512-Pair Static Associative Recall in R^%d (400 steps) ===\n", D_BENCH);
    const int N_PAIRS = 512;
    for (int si = 0; si < N_SEEDS; si++) {
        rng_s = seeds[si];
        float (*keys)[D_BENCH] = malloc(N_PAIRS * sizeof(*keys));
        float (*vals)[D_BENCH] = malloc(N_PAIRS * sizeof(*vals));
        for (int p = 0; p < N_PAIRS; p++) {
            float nk=1e-12f, nv=1e-12f;
            for (int i=0;i<D_BENCH;i++){ keys[p][i]=rand_gauss(); nk+=keys[p][i]*keys[p][i]; vals[p][i]=rand_gauss(); nv+=vals[p][i]*vals[p][i]; }
            float ik=1.0f/sqrtf(nk), iv=1.0f/sqrtf(nv);
            for (int i=0;i<D_BENCH;i++){ keys[p][i]*=ik; vals[p][i]*=iv; }
        }
        DenseFFN m0;    m0_init(&m0, D_BENCH, E_BENCH);
        CRFModel m1;    crf_init(&m1, D_BENCH, E_BENCH, K_RES_1M, 0);
        CRFModel m2;    crf_init(&m2, D_BENCH, E_BENCH, K_RES_1M, 1);
        MBClifford m3;  m3_init(&m3, D_BENCH, N_BANDS);
        LocalGivens m4; m4_init(&m4, D_BENCH, GIV_LAYERS);

        const int steps = 400, bs = 16;
        float x[D_BENCH], yp[D_BENCH], dy[D_BENCH];
        for (int st = 1; st <= steps; st++) {
            pb_zero_g(&m0.pb); pb_zero_g(&m1.pb); pb_zero_g(&m2.pb); pb_zero_g(&m3.pb); pb_zero_g(&m4.pb);
            for (int b = 0; b < bs; b++) {
                int p = (int)(xorshift64() % N_PAIRS);
                for (int i=0;i<D_BENCH;i++) x[i] = keys[p][i] + 0.03f * rand_gauss();
                m0_fwd_bwd(&m0, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-vals[p][i]); m0_fwd_bwd(&m0, x, dy, yp, m0.pb.g);
                crf_fwd_bwd(&m1, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-vals[p][i]); crf_fwd_bwd(&m1, x, dy, yp, m1.pb.g);
                crf_fwd_bwd(&m2, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-vals[p][i]); crf_fwd_bwd(&m2, x, dy, yp, m2.pb.g);
                m3_fwd_bwd(&m3, x, NULL, yp, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-vals[p][i]); m3_fwd_bwd(&m3, x, dy, yp, m3.pb.g);
                m4_fwd_bwd(&m4, x, NULL, yp, NULL, NULL); for (int i=0;i<D_BENCH;i++) dy[i]=2.0f*(yp[i]-vals[p][i]); m4_fwd_bwd(&m4, x, dy, yp, m4.pb.g, NULL);
            }
            pb_adam(&m0.pb, 5e-3f, 1.0f/bs); pb_adam(&m1.pb, 5e-3f, 1.0f/bs); crf_refresh_sieve(&m1);
            pb_adam(&m2.pb, 5e-3f, 1.0f/bs); crf_refresh_sieve(&m2);
            pb_adam(&m3.pb, 1e-2f, 1.0f/bs); pb_adam(&m4.pb, 1e-2f, 1.0f/bs);
        }
        int hit[N_MODELS] = {0}; double mse[N_MODELS] = {0};
        for (int p = 0; p < N_PAIRS; p++) {
            for (int i=0;i<D_BENCH;i++) x[i] = keys[p][i] + 0.03f * rand_gauss();
            for (int mi = 0; mi < N_MODELS; mi++) {
                if (mi==0) m0_fwd_bwd(&m0, x, NULL, yp, NULL);
                else if (mi==1) crf_fwd_bwd(&m1, x, NULL, yp, NULL);
                else if (mi==2) crf_fwd_bwd(&m2, x, NULL, yp, NULL);
                else if (mi==3) m3_fwd_bwd(&m3, x, NULL, yp, NULL);
                else m4_fwd_bwd(&m4, x, NULL, yp, NULL, NULL);
                int best=0; float bd=-1e30f;
                for (int q=0;q<N_PAIRS;q++){ float d=0.0f; for (int i=0;i<D_BENCH;i++) d+=yp[i]*vals[q][i]; if (d>bd){bd=d;best=q;} }
                if (best==p) hit[mi]++;
                for (int i=0;i<D_BENCH;i++){ float d=yp[i]-vals[p][i]; mse[mi]+=d*d; }
            }
        }
        for (int mi=0;mi<N_MODELS;mi++){ topB[si][mi]=100.0*hit[mi]/N_PAIRS; mseB[si][mi]=mse[mi]/N_PAIRS; }
        printf("  Seed %d: Dense=%5.1f%% | HW-CRF=%5.1f%% | HC-CRF=%5.1f%% | MB-Clif=%5.1f%% | Givens=%5.1f%%\n",
               si+1, topB[si][0], topB[si][1], topB[si][2], topB[si][3], topB[si][4]);
        free(keys); free(vals);
        pb_free(&m0.pb); crf_free(&m1); crf_free(&m2); pb_free(&m3.pb); pb_free(&m4.pb);
    }
    printf("  --- 3-Seed Mean +- Std ---\n");
    for (int mi = 0; mi < N_MODELS; mi++) {
        double mt = (topB[0][mi]+topB[1][mi]+topB[2][mi])/3.0;
        double st = sqrt(((topB[0][mi]-mt)*(topB[0][mi]-mt)+(topB[1][mi]-mt)*(topB[1][mi]-mt)+(topB[2][mi]-mt)*(topB[2][mi]-mt))/3.0);
        double mm = (mseB[0][mi]+mseB[1][mi]+mseB[2][mi])/3.0;
        double sm = sqrt(((mseB[0][mi]-mm)*(mseB[0][mi]-mm)+(mseB[1][mi]-mm)*(mseB[1][mi]-mm)+(mseB[2][mi]-mm)*(mseB[2][mi]-mm))/3.0);
        printf("  %s (%6d params): Top-1 = %5.1f%% +- %4.1f%% | MSE = %.4f +- %.4f\n", mnames[mi], mparams[mi], mt, st, mm, sm);
    }
}

static void run_bench_c(void) {
    printf("\n=== Benchmark C: Single-Token FFN CPU Latency Across 1M / 10M / 100M (us/tok) ===\n");
    printf("Tier |   D |    E | Dense (us) | HW-CRF (us) | HC-CRF (us) | MB-Clif (us) | Givens (us) | HC-CRF Speedup\n");
    printf("-----+-----+------+------------+-------------+-------------+--------------+-------------+---------------\n");
    int Ds[3] = { 192, 384, 768 }, Es[3] = { 448, 1024, 3072 }, Ks[3] = { 32, 48, 64 }, Reps[3] = { 500, 200, 80 };
    const char *names[3] = { "1M  ", "10M ", "100M" };

    for (int ti = 0; ti < 3; ti++) {
        int D=Ds[ti], E=Es[ti], Kr=Ks[ti], R=Reps[ti];
        DenseFFN m0; m0_init(&m0, D, E);
        CRFModel m1; crf_init(&m1, D, E, Kr, 0);
        CRFModel m2; crf_init(&m2, D, E, Kr, 1);
        MBClifford m3; m3_init(&m3, D, N_BANDS);
        LocalGivens m4; m4_init(&m4, D, GIV_LAYERS);

        float x[MAX_D], y[MAX_D];
        for (int i=0;i<D;i++) x[i]=rand_gauss();
        m0_fwd_bwd(&m0, x, NULL, y, NULL); crf_fwd_bwd(&m1, x, NULL, y, NULL);
        crf_fwd_bwd(&m2, x, NULL, y, NULL); m3_fwd_bwd(&m3, x, NULL, y, NULL);
        m4_fwd_bwd(&m4, x, NULL, y, NULL, NULL);

        double t0=now_us(); for(int r=0;r<R;r++) m0_fwd_bwd(&m0, x, NULL, y, NULL); double d0=(now_us()-t0)/R;
        double t1=now_us(); for(int r=0;r<R;r++) crf_fwd_bwd(&m1, x, NULL, y, NULL); double d1=(now_us()-t1)/R;
        double t2=now_us(); for(int r=0;r<R;r++) crf_fwd_bwd(&m2, x, NULL, y, NULL); double d2=(now_us()-t2)/R;
        double t3=now_us(); for(int r=0;r<R;r++) m3_fwd_bwd(&m3, x, NULL, y, NULL); double d3=(now_us()-t3)/R;
        double t4=now_us(); for(int r=0;r<R;r++) m4_fwd_bwd(&m4, x, NULL, y, NULL, NULL); double d4=(now_us()-t4)/R;

        printf("%s | %3d | %4d | %10.2f | %11.2f | %11.2f | %12.2f | %11.2f | %12.2fx\n",
               names[ti], D, E, d0, d1, d2, d3, d4, d0/d2);
        pb_free(&m0.pb); crf_free(&m1); crf_free(&m2); pb_free(&m3.pb); pb_free(&m4.pb);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(4);
    printf("=== Harboria Labs: 3-Seed Clifford & Physics FFN Lab ===\n\n");
    verify_all();
    run_tasks();
    run_bench_c();
    return 0;
}
