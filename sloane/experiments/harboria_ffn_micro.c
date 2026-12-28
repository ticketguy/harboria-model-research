#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — First-Principles FFN Falsification Bench (C11, CPU-First)
 * Compares Dense MLP FFN (M0) against three non-conventional mathematical FFN substrates:
 *   M1: FWHT-Wave     — Orthogonal Factorized Walsh-Hadamard + H3 Spectral Bilinear Mixing
 *   M2: FWHT-Clifford — Orthogonal Wave + Non-Commutative Quaternion/Clifford Product
 *   M3: HW-CRF        — Wave-Particle Synthesis (1-stage FWHT-Wave + 2-bit Sieve64 Top-K Resonant Atoms)
 *
 * Verifies:
 *   0. Exact orthogonality of W_D (||W_D x|| == ||x||, W_D^T W_D x == x) + finite-diff grad checks
 *   1. Task A: Higher-Order Nonlinear Interaction (cross-channel bilinear + harmonic interference)
 *   2. Task B: High-Capacity Static Associative Recall (512 random key->val pairs in R^192)
 *   3. Bench C: Real CPU single-token FFN latency scaling at 1M (D=192), 10M (D=384), 100M (D=768)
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_ffn_micro.c -lm -o harboria_ffn_micro
 * Run:     ./harboria_ffn_micro
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define D_BENCH    192
#define E_BENCH    448
#define K_RES_1M   32
#define WAVE_STAGES 3
#define CLIF_STAGES 2
#define MAX_D      768
#define MAX_WORDS  (MAX_D / 64)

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
 *   W_D   = H_3 * (H_P (+) H_P (+) H_P)
 *   W_D^T = (H_P (+) H_P (+) H_P) * H_3
 * ============================================================================ */
static void fwht_block(float *v, int P) {
    for (int len = 1; len < P; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < P; i += step) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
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
        v[i]         -= s;
        v[P + i]     -= s;
        v[2 * P + i] -= s;
    }
}

static void wave_fwd(const float *in, float *out, int D) {
    int P = D / 3;
    if (out != in) memcpy(out, in, (size_t)D * sizeof(float));
    fwht_block(out, P);
    fwht_block(out + P, P);
    fwht_block(out + 2 * P, P);
    householder3_mix(out, P);
}

static void wave_bwd(const float *in, float *out, int D) {
    int P = D / 3;
    if (out != in) memcpy(out, in, (size_t)D * sizeof(float));
    householder3_mix(out, P);
    fwht_block(out, P);
    fwht_block(out + P, P);
    fwht_block(out + 2 * P, P);
}

/* ============================================================================
 * FULL-D SELF-ADDRESSED 2-BIT SIEVED (-mpopcnt) FOR PARTICLE RESONANCE
 * ============================================================================ */
typedef struct { uint64_t pos[MAX_WORDS], mag[MAX_WORDS]; } SieveD;

static inline SieveD sieveD_encode(const float *v, int D) {
    SieveD sk;
    memset(&sk, 0, sizeof(sk));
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
            out_idx[min_k] = m;
            top_sc[min_k] = asc;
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
 * M0: DENSE MLP FFN (FF = 448)
 * ============================================================================ */
typedef struct {
    ParamBuf pb;
    int D, FF;
    int off_W1, off_b1, off_W2, off_b2;
} DenseFFN;

static void m0_init(DenseFFN *m, int D, int FF) {
    m->D = D; m->FF = FF;
    int off = 0;
    m->off_W1 = off; off += FF * D;
    m->off_b1 = off; off += FF;
    m->off_W2 = off; off += D * FF;
    m->off_b2 = off; off += D;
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
        float s = b1[f];
        const float *w1r = W1 + (size_t)f * D;
        for (int i = 0; i < D; i++) s += w1r[i] * x[i];
        h[f] = tanhf(s);
    }
    for (int o = 0; o < D; o++) {
        float s = b2[o];
        const float *w2r = W2 + (size_t)o * FF;
        for (int f = 0; f < FF; f++) s += w2r[f] * h[f];
        y[o] = s;
    }
    if (!dy || !g_out) return;
    float *gW1 = g_out + m->off_W1, *gb1 = g_out + m->off_b1;
    float *gW2 = g_out + m->off_W2, *gb2 = g_out + m->off_b2;
    float dh[3072]; memset(dh, 0, (size_t)FF * sizeof(float));
    for (int o = 0; o < D; o++) {
        float d = dy[o]; gb2[o] += d;
        float *gw2 = gW2 + (size_t)o * FF; const float *w2 = W2 + (size_t)o * FF;
        for (int f = 0; f < FF; f++) { gw2[f] += d * h[f]; dh[f] += d * w2[f]; }
    }
    for (int f = 0; f < FF; f++) {
        float dz = dh[f] * (1.0f - h[f] * h[f]);
        gb1[f] += dz;
        float *gw1 = gW1 + (size_t)f * D;
        for (int i = 0; i < D; i++) gw1[i] += dz * x[i];
    }
}

/* ============================================================================
 * M1: FWHT-WAVE (K=3 RESIDUAL STAGES)
 * ============================================================================ */
typedef struct {
    ParamBuf pb;
    int D, K;
} WaveFFN;

static void m1_init(WaveFFN *m, int D, int K) {
    m->D = D; m->K = K;
    pb_alloc(&m->pb, K * 3 * D);
    for (int s = 0; s < K; s++) {
        float *d1 = m->pb.p + s * 3 * D;
        float *d2 = d1 + D;
        float *d3 = d2 + D;
        for (int i = 0; i < D; i++) {
            d1[i] = 1.0f + rand_sym(0.15f);
            d2[i] = 1.0f + rand_sym(0.15f);
            d3[i] = rand_sym(0.5f);
        }
    }
}

static void m1_fwd_bwd(const WaveFFN *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, K = m->K;
    float xs[WAVE_STAGES + 1][MAX_D], u[WAVE_STAGES][MAX_D], v[WAVE_STAGES][MAX_D], th[WAVE_STAGES][MAX_D];
    memcpy(xs[0], x, (size_t)D * sizeof(float));

    for (int s = 0; s < K; s++) {
        const float *d1 = m->pb.p + s * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        float t1[MAX_D], t2[MAX_D], p[MAX_D], dx[MAX_D];
        for (int i = 0; i < D; i++) { t1[i] = d1[i] * xs[s][i]; t2[i] = d2[i] * xs[s][i]; }
        wave_fwd(t1, u[s], D);
        wave_fwd(t2, v[s], D);
        for (int i = 0; i < D; i++) {
            th[s][i] = tanhf(v[s][i]);
            p[i] = d3[i] * u[s][i] * th[s][i];
        }
        wave_bwd(p, dx, D);
        for (int i = 0; i < D; i++) xs[s + 1][i] = xs[s][i] + dx[i];
    }
    for (int i = 0; i < D; i++) y[i] = xs[K][i] - xs[0][i];
    if (!dy || !g_out) return;

    float cur_dy[MAX_D];
    memcpy(cur_dy, dy, (size_t)D * sizeof(float));
    for (int s = K - 1; s >= 0; s--) {
        const float *d1 = m->pb.p + s * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        float *gd1 = g_out + s * 3 * D, *gd2 = gd1 + D, *gd3 = gd2 + D;
        float dp[MAX_D], du[MAX_D], dv[MAX_D], dx1[MAX_D], dx2[MAX_D];
        wave_fwd(cur_dy, dp, D); /* (W_D^T)^T = W_D */
        for (int i = 0; i < D; i++) {
            gd3[i] += dp[i] * u[s][i] * th[s][i];
            du[i] = dp[i] * d3[i] * th[s][i];
            dv[i] = dp[i] * d3[i] * u[s][i] * (1.0f - th[s][i] * th[s][i]);
        }
        wave_bwd(du, dx1, D);
        wave_bwd(dv, dx2, D);
        for (int i = 0; i < D; i++) {
            gd1[i] += dx1[i] * xs[s][i];
            gd2[i] += dx2[i] * xs[s][i];
            cur_dy[i] += dx1[i] * d1[i] + dx2[i] * d2[i];
        }
    }
}

/* ============================================================================
 * M2: FWHT-CLIFFORD (QUATERNION / NON-COMMUTATIVE HAMILTON PRODUCT, K=2)
 * ============================================================================ */
typedef struct {
    ParamBuf pb;
    int D, K;
} CliffordFFN;

static void m2_init(CliffordFFN *m, int D, int K) {
    m->D = D; m->K = K;
    pb_alloc(&m->pb, K * 3 * D);
    for (int s = 0; s < K; s++) {
        float *d1 = m->pb.p + s * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        for (int i = 0; i < D; i++) {
            d1[i] = 1.0f + rand_sym(0.15f);
            d2[i] = 1.0f + rand_sym(0.15f);
            d3[i] = rand_sym(0.4f);
        }
    }
}

static void m2_fwd_bwd(const CliffordFFN *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, K = m->K;
    float xs[CLIF_STAGES + 1][MAX_D], a[CLIF_STAGES][MAX_D], b[CLIF_STAGES][MAX_D], tb[CLIF_STAGES][MAX_D], c[CLIF_STAGES][MAX_D];
    memcpy(xs[0], x, (size_t)D * sizeof(float));

    for (int s = 0; s < K; s++) {
        const float *d1 = m->pb.p + s * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        float t1[MAX_D], t2[MAX_D], p[MAX_D], dx[MAX_D];
        for (int i = 0; i < D; i++) { t1[i] = d1[i] * xs[s][i]; t2[i] = d2[i] * xs[s][i]; }
        wave_fwd(t1, a[s], D);
        wave_fwd(t2, b[s], D);
        for (int i = 0; i < D; i++) tb[s][i] = tanhf(b[s][i]);
        for (int g = 0; g < D; g += 4) {
            float a0 = a[s][g], a1 = a[s][g+1], a2 = a[s][g+2], a3 = a[s][g+3];
            float r0 = tb[s][g], r1 = tb[s][g+1], r2 = tb[s][g+2], r3 = tb[s][g+3];
            c[s][g]   = a0*r0 - a1*r1 - a2*r2 - a3*r3;
            c[s][g+1] = a0*r1 + a1*r0 + a2*r3 - a3*r2;
            c[s][g+2] = a0*r2 - a1*r3 + a2*r0 + a3*r1;
            c[s][g+3] = a0*r3 + a1*r2 - a2*r1 + a3*r0;
        }
        for (int i = 0; i < D; i++) p[i] = d3[i] * c[s][i];
        wave_bwd(p, dx, D);
        for (int i = 0; i < D; i++) xs[s + 1][i] = xs[s][i] + dx[i];
    }
    for (int i = 0; i < D; i++) y[i] = xs[K][i] - xs[0][i];
    if (!dy || !g_out) return;

    float cur_dy[MAX_D];
    memcpy(cur_dy, dy, (size_t)D * sizeof(float));
    for (int s = K - 1; s >= 0; s--) {
        const float *d1 = m->pb.p + s * 3 * D, *d2 = d1 + D, *d3 = d2 + D;
        float *gd1 = g_out + s * 3 * D, *gd2 = gd1 + D, *gd3 = gd2 + D;
        float dp[MAX_D], dc[MAX_D], da[MAX_D], db[MAX_D], dx1[MAX_D], dx2[MAX_D];
        wave_fwd(cur_dy, dp, D);
        for (int i = 0; i < D; i++) { gd3[i] += dp[i] * c[s][i]; dc[i] = dp[i] * d3[i]; }
        for (int g = 0; g < D; g += 4) {
            float dc0 = dc[g], dc1 = dc[g+1], dc2 = dc[g+2], dc3 = dc[g+3];
            float a0 = a[s][g], a1 = a[s][g+1], a2 = a[s][g+2], a3 = a[s][g+3];
            float r0 = tb[s][g], r1 = tb[s][g+1], r2 = tb[s][g+2], r3 = tb[s][g+3];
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
        wave_bwd(da, dx1, D);
        wave_bwd(db, dx2, D);
        for (int i = 0; i < D; i++) {
            gd1[i] += dx1[i] * xs[s][i];
            gd2[i] += dx2[i] * xs[s][i];
            cur_dy[i] += dx1[i] * d1[i] + dx2[i] * d2[i];
        }
    }
}

/* ============================================================================
 * M3: HW-CRF v2 (WAVE-PARTICLE SYNTHESIS WITH SELF-ADDRESSED SIEVED)
 *   Wave:     1-stage FWHT-Wave (3*D params)
 *   Particle: E resonant atoms (u_m, b_m, v_m) indexed directly by SieveD(u_m),
 *             activating only K_RES atoms per token with zero router overhead
 * ============================================================================ */
typedef struct {
    ParamBuf pb;
    int D, E, K_res;
    int off_d1, off_d2, off_d3;
    int off_U, off_b, off_V;
    SieveD *sieve;     /* [E] self-addressed 2-bit SieveD sketches of u_m */
} HWCRFFFN;

static void m3_refresh_sieve(HWCRFFFN *m) {
    const float *U = m->pb.p + m->off_U;
    for (int e = 0; e < m->E; e++) {
        m->sieve[e] = sieveD_encode(U + (size_t)e * m->D, m->D);
    }
}

static void m3_init(HWCRFFFN *m, int D, int E, int K_res) {
    m->D = D; m->E = E; m->K_res = K_res;
    int off = 0;
    m->off_d1 = off; off += D;
    m->off_d2 = off; off += D;
    m->off_d3 = off; off += D;
    m->off_U  = off; off += E * D;
    m->off_b  = off; off += E;
    m->off_V  = off; off += E * D;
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
    m3_refresh_sieve(m);
}

static void m3_free(HWCRFFFN *m) { pb_free(&m->pb); free(m->sieve); }

static void m3_fwd_bwd(const HWCRFFFN *m, const float *x, const float *dy, float *y, float *g_out) {
    int D = m->D, E = m->E, Kr = m->K_res;
    if (D <= 0 || D > MAX_D) return;
    const float *d1 = m->pb.p + m->off_d1, *d2 = m->pb.p + m->off_d2, *d3 = m->pb.p + m->off_d3;
    const float *U = m->pb.p + m->off_U, *b = m->pb.p + m->off_b, *V = m->pb.p + m->off_V;

    /* 1. Wave branch (1-stage FWHT-Wave) */
    float t1[MAX_D], t2[MAX_D], wu[MAX_D], wv[MAX_D], wth[MAX_D], wp[MAX_D];
    for (int i = 0; i < D; i++) { t1[i] = d1[i] * x[i]; t2[i] = d2[i] * x[i]; }
    wave_fwd(t1, wu, D);
    wave_fwd(t2, wv, D);
    for (int i = 0; i < D; i++) { wth[i] = tanhf(wv[i]); wp[i] = d3[i] * wu[i] * wth[i]; }
    wave_bwd(wp, y, D);

    /* 2. Particle branch (Self-Addressed SieveD Top-K sparse resonant atoms) */
    int idx[128];
    sieveD_topk_abs(m->sieve, E, x, D, Kr, idx);

    float act[128];
    for (int j = 0; j < Kr; j++) {
        int atom = idx[j];
        const float *ua = U + (size_t)atom * D;
        float s = b[atom];
        for (int i = 0; i < D; i++) s += ua[i] * x[i];
        float a = tanhf(s);
        act[j] = a;
        const float *va = V + (size_t)atom * D;
        for (int i = 0; i < D; i++) y[i] += a * va[i];
    }

    if (!dy || !g_out) return;

    /* Wave backward */
    float *gd1 = g_out + m->off_d1, *gd2 = g_out + m->off_d2, *gd3 = g_out + m->off_d3;
    float dp[MAX_D], du[MAX_D], dv[MAX_D], dx1[MAX_D], dx2[MAX_D];
    wave_fwd(dy, dp, D);
    for (int i = 0; i < D; i++) {
        gd3[i] += dp[i] * wu[i] * wth[i];
        du[i] = dp[i] * d3[i] * wth[i];
        dv[i] = dp[i] * d3[i] * wu[i] * (1.0f - wth[i] * wth[i]);
    }
    wave_bwd(du, dx1, D);
    wave_bwd(dv, dx2, D);
    for (int i = 0; i < D; i++) { gd1[i] += dx1[i] * x[i]; gd2[i] += dx2[i] * x[i]; }

    /* Particle backward (only Kr active atoms!) */
    float *gU = g_out + m->off_U, *gb = g_out + m->off_b, *gV = g_out + m->off_V;
    for (int j = 0; j < Kr; j++) {
        int atom = idx[j];
        const float *va = V + (size_t)atom * D;
        float *gva = gV + (size_t)atom * D;
        float dv_dot = 0.0f, a = act[j];
        for (int i = 0; i < D; i++) {
            dv_dot += dy[i] * va[i];
            gva[i] += a * dy[i];
        }
        float dz = dv_dot * (1.0f - a * a);
        gb[atom] += dz;
        float *gua = gU + (size_t)atom * D;
        for (int i = 0; i < D; i++) gua[i] += dz * x[i];
    }
}

/* ============================================================================
 * GRADIENT CHECK & ORTHOGONALITY VERIFICATION
 * ============================================================================ */
static void verify_math(void) {
    float x[D_BENCH], wx[D_BENCH], rtx[D_BENCH];
    for (int i = 0; i < D_BENCH; i++) x[i] = rand_gauss();
    wave_fwd(x, wx, D_BENCH);
    wave_bwd(wx, rtx, D_BENCH);
    float nx = 0.0f, nwx = 0.0f, err = 0.0f;
    for (int i = 0; i < D_BENCH; i++) {
        nx += x[i] * x[i]; nwx += wx[i] * wx[i];
        float d = x[i] - rtx[i]; err += d * d;
    }
    printf("[Verify] W_D Orthogonality: |norm(Wx)-norm(x)|=%.2e | ||W^T W x - x||=%.2e\n",
           fabsf(sqrtf(nwx) - sqrtf(nx)), sqrtf(err));

    float y[D_BENCH], dy[D_BENCH];
    for (int i = 0; i < D_BENCH; i++) dy[i] = rand_sym(1.0f);
    const float eps = 1e-3f;

    /* Check M1 Wave */
    WaveFFN m1; m1_init(&m1, D_BENCH, WAVE_STAGES);
    pb_zero_g(&m1.pb);
    m1_fwd_bwd(&m1, x, dy, y, m1.pb.g);
    float max_e1 = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = (int)(xorshift64() % (uint64_t)m1.pb.n);
        float orig = m1.pb.p[idx];
        m1.pb.p[idx] = orig + eps; m1_fwd_bwd(&m1, x, NULL, y, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        m1.pb.p[idx] = orig - eps; m1_fwd_bwd(&m1, x, NULL, y, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        m1.pb.p[idx] = orig;
        float fd = (lp - lm) / (2.0f * eps), e = fabsf(fd - m1.pb.g[idx]);
        if (e > max_e1) max_e1 = e;
    }
    pb_free(&m1.pb);

    /* Check M2 Clifford */
    CliffordFFN m2; m2_init(&m2, D_BENCH, CLIF_STAGES);
    pb_zero_g(&m2.pb);
    m2_fwd_bwd(&m2, x, dy, y, m2.pb.g);
    float max_e2 = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = (int)(xorshift64() % (uint64_t)m2.pb.n);
        float orig = m2.pb.p[idx];
        m2.pb.p[idx] = orig + eps; m2_fwd_bwd(&m2, x, NULL, y, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        m2.pb.p[idx] = orig - eps; m2_fwd_bwd(&m2, x, NULL, y, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        m2.pb.p[idx] = orig;
        float fd = (lp - lm) / (2.0f * eps), e = fabsf(fd - m2.pb.g[idx]);
        if (e > max_e2) max_e2 = e;
    }
    pb_free(&m2.pb);

    /* Check M3 HW-CRF (smooth params U, V, d1, d2, d3) */
    HWCRFFFN m3; m3_init(&m3, D_BENCH, E_BENCH, K_RES_1M);
    pb_zero_g(&m3.pb);
    m3_fwd_bwd(&m3, x, dy, y, m3.pb.g);
    float max_e3 = 0.0f;
    for (int c = 0; c < 12; c++) {
        int idx = m3.off_d1 + (int)(xorshift64() % (uint64_t)(3 * D_BENCH));
        if (c >= 4) idx = m3.off_U + (int)(xorshift64() % (uint64_t)(m3.pb.n - m3.off_U));
        float orig = m3.pb.p[idx];
        m3.pb.p[idx] = orig + eps; m3_fwd_bwd(&m3, x, NULL, y, NULL);
        float lp = 0.0f; for (int i = 0; i < D_BENCH; i++) lp += dy[i] * y[i];
        m3.pb.p[idx] = orig - eps; m3_fwd_bwd(&m3, x, NULL, y, NULL);
        float lm = 0.0f; for (int i = 0; i < D_BENCH; i++) lm += dy[i] * y[i];
        m3.pb.p[idx] = orig;
        float fd = (lp - lm) / (2.0f * eps), e = fabsf(fd - m3.pb.g[idx]);
        if (e > max_e3) max_e3 = e;
    }
    m3_free(&m3);
    printf("[Verify] Finite-Diff Grad MaxErr: M1(Wave)=%.2e | M2(Clifford)=%.2e | M3(HW-CRF)=%.2e\n\n",
           max_e1, max_e2, max_e3);
}

/* ============================================================================
 * TASK A: HIGHER-ORDER NONLINEAR BILINEAR / INTERFERENCE
 * ============================================================================ */
static void gen_task_a(float *x, float *y, int D) {
    float n2 = 1e-12f;
    for (int i = 0; i < D; i++) { x[i] = rand_gauss(); n2 += x[i] * x[i]; }
    float inv = sqrtf((float)D) / sqrtf(n2);
    for (int i = 0; i < D; i++) x[i] *= inv;

    float wx[MAX_D];
    wave_fwd(x, wx, D);
    for (int i = 0; i < D; i++) {
        int j = (i + 17) % D;
        y[i] = 0.8f * wx[i] * tanhf(wx[j]) + 0.5f * (x[i] * x[(i + 1) % D] - x[(i + 2) % D] * x[(i + 3) % D]);
    }
}

static void run_task_a(void) {
    const uint64_t seeds[3] = { 0x9E3779B97F4A7C15ULL, 0xA5A5A5A55A5A5A5AULL, 0xDEADBEEFCAFEBABEULL };
    const char *mnames[4] = { "M0 Dense MLP     ", "M1 FWHT-Wave     ", "M2 FWHT-Clifford ", "M3 HW-CRF v2     " };
    int mparams[4] = {0};
    double res[3][4] = {{0}};

    printf("=== Task A (3 Seeds): Higher-Order Nonlinear & Spectral Interference (D=%d, 300 steps) ===\n", D_BENCH);
    for (int si = 0; si < 3; si++) {
        rng_s = seeds[si];
        DenseFFN m0;    m0_init(&m0, D_BENCH, E_BENCH);
        WaveFFN m1;     m1_init(&m1, D_BENCH, WAVE_STAGES);
        CliffordFFN m2; m2_init(&m2, D_BENCH, CLIF_STAGES);
        HWCRFFFN m3;    m3_init(&m3, D_BENCH, E_BENCH, K_RES_1M);
        mparams[0] = m0.pb.n; mparams[1] = m1.pb.n; mparams[2] = m2.pb.n; mparams[3] = m3.pb.n;

        const int steps = 300, bs = 16;
        float x[D_BENCH], y_tgt[D_BENCH], y_pred[D_BENCH], dy[D_BENCH];
        for (int st = 1; st <= steps; st++) {
            pb_zero_g(&m0.pb); pb_zero_g(&m1.pb); pb_zero_g(&m2.pb); pb_zero_g(&m3.pb);
            for (int b = 0; b < bs; b++) {
                gen_task_a(x, y_tgt, D_BENCH);
                m0_fwd_bwd(&m0, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-y_tgt[i])/(float)D_BENCH; m0_fwd_bwd(&m0, x, dy, y_pred, m0.pb.g);
                m1_fwd_bwd(&m1, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-y_tgt[i])/(float)D_BENCH; m1_fwd_bwd(&m1, x, dy, y_pred, m1.pb.g);
                m2_fwd_bwd(&m2, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-y_tgt[i])/(float)D_BENCH; m2_fwd_bwd(&m2, x, dy, y_pred, m2.pb.g);
                m3_fwd_bwd(&m3, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-y_tgt[i])/(float)D_BENCH; m3_fwd_bwd(&m3, x, dy, y_pred, m3.pb.g);
            }
            pb_adam(&m0.pb, 3e-3f, 1.0f / bs); pb_adam(&m1.pb, 1e-2f, 1.0f / bs);
            pb_adam(&m2.pb, 1e-2f, 1.0f / bs); pb_adam(&m3.pb, 5e-3f, 1.0f / bs);
            m3_refresh_sieve(&m3);
        }
        double mse[4] = {0}; const int n_eval = 200;
        for (int t = 0; t < n_eval; t++) {
            gen_task_a(x, y_tgt, D_BENCH);
            m0_fwd_bwd(&m0, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) { float d = y_pred[i]-y_tgt[i]; mse[0]+=d*d; }
            m1_fwd_bwd(&m1, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) { float d = y_pred[i]-y_tgt[i]; mse[1]+=d*d; }
            m2_fwd_bwd(&m2, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) { float d = y_pred[i]-y_tgt[i]; mse[2]+=d*d; }
            m3_fwd_bwd(&m3, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) { float d = y_pred[i]-y_tgt[i]; mse[3]+=d*d; }
        }
        double denom = (double)(n_eval * D_BENCH);
        for (int mi = 0; mi < 4; mi++) res[si][mi] = mse[mi] / denom;
        printf("  Seed %d: Dense=%.4f | Wave=%.4f | Clifford=%.4f | HW-CRF=%.4f\n",
               si + 1, res[si][0], res[si][1], res[si][2], res[si][3]);
        pb_free(&m0.pb); pb_free(&m1.pb); pb_free(&m2.pb); m3_free(&m3);
    }
    printf("  --- 3-Seed Mean +- Std ---\n");
    for (int mi = 0; mi < 4; mi++) {
        double mu = (res[0][mi] + res[1][mi] + res[2][mi]) / 3.0;
        double v = ((res[0][mi]-mu)*(res[0][mi]-mu) + (res[1][mi]-mu)*(res[1][mi]-mu) + (res[2][mi]-mu)*(res[2][mi]-mu)) / 3.0;
        printf("  %s (%6d params): Test MSE = %.4f +- %.4f\n", mnames[mi], mparams[mi], mu, sqrt(v));
    }
    printf("\n");
}

/* ============================================================================
 * TASK B: HIGH-CAPACITY STATIC ASSOCIATIVE RECALL (512 RANDOM PAIRS, 3 SEEDS)
 * ============================================================================ */
#define N_PAIRS 512
static void run_task_b(void) {
    const uint64_t seeds[3] = { 0x9E3779B97F4A7C15ULL, 0xA5A5A5A55A5A5A5AULL, 0xDEADBEEFCAFEBABEULL };
    const char *mnames[4] = { "M0 Dense MLP     ", "M1 FWHT-Wave     ", "M2 FWHT-Clifford ", "M3 HW-CRF v2     " };
    int mparams[4] = {0};
    double top1[3][4] = {{0}}, mses[3][4] = {{0}};

    printf("=== Task B (3 Seeds): 512-Pair Static Associative Recall in R^%d (400 steps) ===\n", D_BENCH);
    for (int si = 0; si < 3; si++) {
        rng_s = seeds[si];
        float (*keys)[D_BENCH] = malloc(N_PAIRS * sizeof(*keys));
        float (*vals)[D_BENCH] = malloc(N_PAIRS * sizeof(*vals));
        for (int p = 0; p < N_PAIRS; p++) {
            float nk = 1e-12f, nv = 1e-12f;
            for (int i = 0; i < D_BENCH; i++) {
                keys[p][i] = rand_gauss(); nk += keys[p][i] * keys[p][i];
                vals[p][i] = rand_gauss(); nv += vals[p][i] * vals[p][i];
            }
            float ik = 1.0f / sqrtf(nk), iv = 1.0f / sqrtf(nv);
            for (int i = 0; i < D_BENCH; i++) { keys[p][i] *= ik; vals[p][i] *= iv; }
        }

        DenseFFN m0;    m0_init(&m0, D_BENCH, E_BENCH);
        WaveFFN m1;     m1_init(&m1, D_BENCH, WAVE_STAGES);
        CliffordFFN m2; m2_init(&m2, D_BENCH, CLIF_STAGES);
        HWCRFFFN m3;    m3_init(&m3, D_BENCH, E_BENCH, K_RES_1M);
        mparams[0] = m0.pb.n; mparams[1] = m1.pb.n; mparams[2] = m2.pb.n; mparams[3] = m3.pb.n;

        const int steps = 400, bs = 16;
        float x[D_BENCH], y_pred[D_BENCH], dy[D_BENCH];
        for (int st = 1; st <= steps; st++) {
            pb_zero_g(&m0.pb); pb_zero_g(&m1.pb); pb_zero_g(&m2.pb); pb_zero_g(&m3.pb);
            for (int b = 0; b < bs; b++) {
                int p = (int)(xorshift64() % N_PAIRS);
                for (int i = 0; i < D_BENCH; i++) x[i] = keys[p][i] + 0.03f * rand_gauss();
                m0_fwd_bwd(&m0, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-vals[p][i]); m0_fwd_bwd(&m0, x, dy, y_pred, m0.pb.g);
                m1_fwd_bwd(&m1, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-vals[p][i]); m1_fwd_bwd(&m1, x, dy, y_pred, m1.pb.g);
                m2_fwd_bwd(&m2, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-vals[p][i]); m2_fwd_bwd(&m2, x, dy, y_pred, m2.pb.g);
                m3_fwd_bwd(&m3, x, NULL, y_pred, NULL); for (int i = 0; i < D_BENCH; i++) dy[i] = 2.0f*(y_pred[i]-vals[p][i]); m3_fwd_bwd(&m3, x, dy, y_pred, m3.pb.g);
            }
            pb_adam(&m0.pb, 5e-3f, 1.0f / bs); pb_adam(&m1.pb, 1e-2f, 1.0f / bs);
            pb_adam(&m2.pb, 1e-2f, 1.0f / bs); pb_adam(&m3.pb, 5e-3f, 1.0f / bs);
            m3_refresh_sieve(&m3);
        }

        int hit[4] = {0}; double mse[4] = {0};
        for (int p = 0; p < N_PAIRS; p++) {
            for (int i = 0; i < D_BENCH; i++) x[i] = keys[p][i] + 0.03f * rand_gauss();
            for (int mi = 0; mi < 4; mi++) {
                if (mi == 0) m0_fwd_bwd(&m0, x, NULL, y_pred, NULL);
                else if (mi == 1) m1_fwd_bwd(&m1, x, NULL, y_pred, NULL);
                else if (mi == 2) m2_fwd_bwd(&m2, x, NULL, y_pred, NULL);
                else m3_fwd_bwd(&m3, x, NULL, y_pred, NULL);
                int best = 0; float bs_dot = -1e30f;
                for (int q = 0; q < N_PAIRS; q++) {
                    float d = 0.0f; for (int i = 0; i < D_BENCH; i++) d += y_pred[i] * vals[q][i];
                    if (d > bs_dot) { bs_dot = d; best = q; }
                }
                if (best == p) hit[mi]++;
                for (int i = 0; i < D_BENCH; i++) { float d = y_pred[i] - vals[p][i]; mse[mi] += d * d; }
            }
        }
        for (int mi = 0; mi < 4; mi++) { top1[si][mi] = 100.0 * hit[mi] / N_PAIRS; mses[si][mi] = mse[mi] / N_PAIRS; }
        printf("  Seed %d: Dense=%5.1f%% | Wave=%5.1f%% | Clifford=%5.1f%% | HW-CRF=%5.1f%%\n",
               si + 1, top1[si][0], top1[si][1], top1[si][2], top1[si][3]);
        free(keys); free(vals);
        pb_free(&m0.pb); pb_free(&m1.pb); pb_free(&m2.pb); m3_free(&m3);
    }
    printf("  --- 3-Seed Mean +- Std ---\n");
    for (int mi = 0; mi < 4; mi++) {
        double mu_t = (top1[0][mi] + top1[1][mi] + top1[2][mi]) / 3.0;
        double v_t  = ((top1[0][mi]-mu_t)*(top1[0][mi]-mu_t) + (top1[1][mi]-mu_t)*(top1[1][mi]-mu_t) + (top1[2][mi]-mu_t)*(top1[2][mi]-mu_t)) / 3.0;
        double mu_m = (mses[0][mi] + mses[1][mi] + mses[2][mi]) / 3.0;
        double v_m  = ((mses[0][mi]-mu_m)*(mses[0][mi]-mu_m) + (mses[1][mi]-mu_m)*(mses[1][mi]-mu_m) + (mses[2][mi]-mu_m)*(mses[2][mi]-mu_m)) / 3.0;
        printf("  %s (%6d params): Top-1 = %5.1f%% +- %4.1f%% | MSE = %.4f +- %.4f\n",
               mnames[mi], mparams[mi], mu_t, sqrt(v_t), mu_m, sqrt(v_m));
    }
    printf("\n");
}

/* ============================================================================
 * BENCHMARK C: SINGLE-TOKEN FFN CPU LATENCY AT 1M, 10M, 100M SCALES
 * ============================================================================ */
static void run_bench_c(void) {
    printf("=== Benchmark C: Single-Token FFN CPU Latency Across 1M / 10M / 100M (us/tok) ===\n");
    printf("Tier |   D |    E | K_res | Dense (us) | Wave (us) | Clifford (us) | HW-CRF (us) | HW-CRF Speedup\n");
    printf("-----+-----+------+-------+------------+-----------+---------------+-------------+---------------\n");

    int Ds[3] = { 192, 384, 768 };
    int Es[3] = { 448, 1024, 3072 };
    int Ks[3] = { 32, 48, 64 };
    int Reps[3] = { 500, 200, 80 };
    const char *names[3] = { "1M  ", "10M ", "100M" };

    for (int ti = 0; ti < 3; ti++) {
        int D = Ds[ti], E = Es[ti], Kr = Ks[ti], R = Reps[ti];
        DenseFFN m0;    m0_init(&m0, D, E);
        WaveFFN m1;     m1_init(&m1, D, WAVE_STAGES);
        CliffordFFN m2; m2_init(&m2, D, CLIF_STAGES);
        HWCRFFFN m3;    m3_init(&m3, D, E, Kr);

        float x[MAX_D], y[MAX_D];
        for (int i = 0; i < D; i++) x[i] = rand_gauss();
        m0_fwd_bwd(&m0, x, NULL, y, NULL);
        m1_fwd_bwd(&m1, x, NULL, y, NULL);
        m2_fwd_bwd(&m2, x, NULL, y, NULL);
        m3_fwd_bwd(&m3, x, NULL, y, NULL);

        double t0 = now_us();
        for (int r = 0; r < R; r++) m0_fwd_bwd(&m0, x, NULL, y, NULL);
        double d0 = (now_us() - t0) / R;

        double t1 = now_us();
        for (int r = 0; r < R; r++) m1_fwd_bwd(&m1, x, NULL, y, NULL);
        double d1 = (now_us() - t1) / R;

        double t2 = now_us();
        for (int r = 0; r < R; r++) m2_fwd_bwd(&m2, x, NULL, y, NULL);
        double d2 = (now_us() - t2) / R;

        double t3 = now_us();
        for (int r = 0; r < R; r++) m3_fwd_bwd(&m3, x, NULL, y, NULL);
        double d3 = (now_us() - t3) / R;

        printf("%s | %3d | %4d | %5d | %10.2f | %9.2f | %13.2f | %11.2f | %12.2fx\n",
               names[ti], D, E, Kr, d0, d1, d2, d3, d0 / d3);

        pb_free(&m0.pb); pb_free(&m1.pb); pb_free(&m2.pb); m3_free(&m3);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(4);
    printf("=== Harboria Labs: First-Principles FFN Research (Wave-Particle & Clifford) ===\n\n");
    verify_math();
    run_task_a();
    run_task_b();
    run_bench_c();
    return 0;
}
