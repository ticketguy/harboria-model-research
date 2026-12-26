#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — 10M-Parameter Real-Document Training & 8x Extrapolation (C11)
 * Head-to-head matched ~10.4M-param models trained from scratch on workspace
 * papers & design docs (BPE-2048, train_bpe.bin -> unseen val_bpe.bin):
 *   1. 7-Layer RoPE Causal Transformer (D=384, H=8, FF=1024, ~10.42M params)
 *   2. 7-Layer Harboria Intrinsic Fabric (D=384, H=8, FF=1024/960, 256-slot Sieve Top-8, ~10.40M params)
 *
 * OOM-safe for 5.7 GiB RAM: single shared ParamBuf (~166 MB), heap work buffers,
 * OpenMP inner-loop parallelism (zero race conditions, zero thread-local grad copies).
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_train_10m.c -lm -o harboria_train_10m
 * Run:     ./harboria_train_10m [--steps 80]
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define VOCAB_SIZE  2048
#define D_MODEL     384
#define N_LAYERS    7
#define N_HEADS     8
#define D_HEAD      (D_MODEL / N_HEADS) /* 48 */
#define FF_FULL     1024
#define FF_FAB      960
#define M_SLOTS     256
#define D_FAB       48
#define K_ACTIVE    8
#define FAB_LAYER   3

#define T_TRAIN     64
#define MAX_EVAL_T  1024
#define DEFAULT_STEPS 40
#define LOG_EVERY   10
#define BATCH_SIZE  1
#define LAMBDA_MAX  0.010f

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
    size_t b = 0;
    for (int t = 1; t < T; t++) b += v->len[toks[t]];
    return b ? b : 1;
}

/* ============================================================================
 * PARAMETER BUFFER & ADAMW
 * ============================================================================ */
typedef struct { int n; float *p, *g, *m, *v; int step; } ParamBuf;
static void pb_alloc(ParamBuf *pb, int n) {
    pb->n = n; pb->step = 0;
    pb->p = (float *)calloc((size_t)n, sizeof(float));
    pb->g = (float *)calloc((size_t)n, sizeof(float));
    pb->m = (float *)calloc((size_t)n, sizeof(float));
    pb->v = (float *)calloc((size_t)n, sizeof(float));
    if (!pb->p || !pb->g || !pb->m || !pb->v) { fprintf(stderr, "OOM pb_alloc(%d)\n", n); exit(1); }
}
static void pb_free(ParamBuf *pb) { free(pb->p); free(pb->g); free(pb->m); free(pb->v); }
static void pb_zero_g(ParamBuf *pb) { memset(pb->g, 0, (size_t)pb->n * sizeof(float)); }

static void pb_adamw(ParamBuf *pb, float lr, float wd, float inv_scale) {
    pb->step++;
    double g2 = 0.0;
    #pragma omp parallel for reduction(+:g2) schedule(static)
    for (int i = 0; i < pb->n; i++) {
        pb->g[i] *= inv_scale;
        g2 += (double)pb->g[i] * (double)pb->g[i];
    }
    float gn = (float)sqrt(g2);
    float clip = (gn > 1.0f) ? (1.0f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step);
    float bc2 = 1.0f - powf(b2, (float)pb->step);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        float upd = (pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps) + wd * pb->p[i];
        pb->p[i] -= lr * upd;
    }
}

static void save_ckpt(const char *path, const ParamBuf *pb) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path); return; }
    fwrite(&pb->n, sizeof(int), 1, f);
    fwrite(&pb->step, sizeof(int), 1, f);
    fwrite(pb->p, sizeof(float), (size_t)pb->n, f);
    fclose(f);
}

/* ============================================================================
 * OPENMP-PARALLEL LINEAR OPS (ZERO RACE CONDITIONS)
 * ============================================================================ */
static void matvec_fwd(const float *W, const float *x, const float *b, float *y, int rows, int cols) {
    #pragma omp parallel for schedule(static) if (rows >= 64)
    for (int r = 0; r < rows; r++) {
        const float *wr = W + (size_t)r * cols;
        float s = b ? b[r] : 0.0f;
        for (int c = 0; c < cols; c++) s += wr[c] * x[c];
        y[r] = s;
    }
}

/* Cache-friendly batched-T GEMM: Y[t, r] = b[r] + sum_c W[r, c] * X[t, c] */
static void gemm_fwd(const float *restrict W, const float *restrict X, const float *restrict b,
                     float *restrict Y, int T, int rows, int cols, int x_stride, int y_stride) {
    #pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; r++) {
        const float *restrict wr = W + (size_t)r * cols;
        float br = b ? b[r] : 0.0f;
        for (int t = 0; t < T; t++) {
            const float *restrict xt = X + (size_t)t * x_stride;
            float s = br;
            for (int c = 0; c < cols; c++) s += wr[c] * xt[c];
            Y[(size_t)t * y_stride + r] = s;
        }
    }
}

/* Cache-friendly batched-T GEMM backward:
 *   gb[r] += sum_t dY[t, r]
 *   gW[r, c] += sum_t dY[t, r] * X[t, c]
 *   dX[t, c] += sum_r W[r, c] * dY[t, r]
 */
static void gemm_bwd(const float *restrict W, const float *restrict X, const float *restrict dY,
                     float *restrict gW, float *restrict gb, float *restrict dX,
                     int T, int rows, int cols, int x_stride, int y_stride) {
    #pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; r++) {
        float *restrict gwr = gW + (size_t)r * cols;
        float sb = 0.0f;
        for (int t = 0; t < T; t++) {
            float dy = dY[(size_t)t * y_stride + r];
            sb += dy;
            const float *restrict xt = X + (size_t)t * x_stride;
            for (int c = 0; c < cols; c++) gwr[c] += dy * xt[c];
        }
        if (gb) gb[r] += sb;
    }
    if (dX) {
        #pragma omp parallel for schedule(static) if (T >= 16)
        for (int t = 0; t < T; t++) {
            float *restrict dxt = dX + (size_t)t * x_stride;
            for (int r = 0; r < rows; r++) {
                float dy = dY[(size_t)t * y_stride + r];
                const float *restrict wr = W + (size_t)r * cols;
                for (int c = 0; c < cols; c++) dxt[c] += dy * wr[c];
            }
        }
    }
}

/* ============================================================================
 * ROPE TABLES & 256-SLOT 2-BIT SIEVE (D_FAB = 48)
 * ============================================================================ */
typedef struct { uint64_t pos, mag; } Sieve64;

static float rope_cos[MAX_EVAL_T][D_HEAD / 2];
static float rope_sin[MAX_EVAL_T][D_HEAD / 2];
static float K_bank[M_SLOTS][D_FAB];
static Sieve64 sieve_bank[M_SLOTS];

static inline Sieve64 sieve_encode(const float v[D_FAB]) {
    const float thr = 0.6745f / sqrtf((float)D_FAB);
    uint64_t pos = 0, mag = 0;
    for (int d = 0; d < D_FAB; d++) {
        if (v[d] >= 0.0f) pos |= (1ULL << d);
        if (fabsf(v[d]) >= thr) mag |= (1ULL << d);
    }
    return (Sieve64){ pos, mag };
}

static inline int sieve_score(Sieve64 q, Sieve64 s) {
    const uint64_t mask = (1ULL << D_FAB) - 1ULL;
    uint64_t eq = (~(q.pos ^ s.pos)) & mask;
    uint64_t any_hi = (q.mag | s.mag) & mask;
    uint64_t both_hi = (q.mag & s.mag) & mask;
    int pos_sum = __builtin_popcountll(eq) + __builtin_popcountll(eq & any_hi) + __builtin_popcountll(eq & both_hi);
    int norm_sum = __builtin_popcountll(any_hi) + __builtin_popcountll(both_hi);
    return 2 * pos_sum - (D_FAB + norm_sum);
}

static void sieve_topk8(const float q[D_FAB], int out_idx[K_ACTIVE]) {
    Sieve64 qs = sieve_encode(q);
    int top_sc[K_ACTIVE];
    for (int k = 0; k < K_ACTIVE; k++) { out_idx[k] = k; top_sc[k] = -100000; }
    int min_k = 0, min_sc = -100000;
    for (int s = 0; s < M_SLOTS; s++) {
        int sc = sieve_score(qs, sieve_bank[s]);
        if (sc > min_sc) {
            out_idx[min_k] = s;
            top_sc[min_k] = sc;
            min_sc = top_sc[0]; min_k = 0;
            for (int k = 1; k < K_ACTIVE; k++)
                if (top_sc[k] < min_sc) { min_sc = top_sc[k]; min_k = k; }
        }
    }
}

static void init_tables(void) {
    for (int t = 0; t < MAX_EVAL_T; t++) {
        for (int k = 0; k < D_HEAD / 2; k++) {
            float ang = (float)t * powf(10000.0f, -(float)(2 * k) / (float)D_HEAD);
            rope_cos[t][k] = cosf(ang);
            rope_sin[t][k] = sinf(ang);
        }
    }
    for (int s = 0; s < M_SLOTS; s++) {
        float n2 = 1e-12f;
        for (int d = 0; d < D_FAB; d++) { K_bank[s][d] = rand_gauss(); n2 += K_bank[s][d] * K_bank[s][d]; }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D_FAB; d++) K_bank[s][d] *= inv;
        sieve_bank[s] = sieve_encode(K_bank[s]);
    }
}

static inline void rms_fwd(const float x[D_MODEL], const float g[D_MODEL], float y[D_MODEL], float *r_out) {
    float s2 = 1e-5f;
    for (int i = 0; i < D_MODEL; i++) s2 += x[i] * x[i] * (1.0f / D_MODEL);
    float r = sqrtf(s2); if (r_out) *r_out = r;
    float inv = 1.0f / r;
    for (int i = 0; i < D_MODEL; i++) y[i] = g[i] * x[i] * inv;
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

    float logits[T_TRAIN][VOCAB_SIZE];
    float dl[T_TRAIN][VOCAB_SIZE];
    gemm_fwd(E, (const float *)h_fin, bout, (float *)logits, n_pred, VOCAB_SIZE, D_MODEL, D_MODEL, VOCAB_SIZE);

    for (int t = 0; t < T - 1; t++) {
        float mx = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; v++) if (logits[t][v] > mx) mx = logits[t][v];
        float sum = 0.0f, p[VOCAB_SIZE];
        for (int v = 0; v < VOCAB_SIZE; v++) { p[v] = expf(logits[t][v] - mx); sum += p[v]; }
        int tgt = toks[t + 1];
        float inv_s = 1.0f / sum;
        for (int v = 0; v < VOCAB_SIZE; v++) p[v] *= inv_s;
        total_loss += -logf(p[tgt] + 1e-12f);

        if (do_bwd) {
            for (int v = 0; v < VOCAB_SIZE; v++) dl[t][v] = (p[v] - (v == tgt ? 1.0f : 0.0f)) * inv_n;
        }
    }
    if (do_bwd) {
        gemm_bwd(E, (const float *)h_fin, (const float *)dl, gE, gbout, (float *)dh_fin,
                 n_pred, VOCAB_SIZE, D_MODEL, D_MODEL, VOCAB_SIZE);
    }
    return total_loss * inv_n;
}

/* ============================================================================
 * MODEL 1: 7-LAYER ROPE CAUSAL TRANSFORMER (~10.42M PARAMS)
 * ============================================================================ */
#define TF_G1   0
#define TF_WQ   (TF_G1 + D_MODEL)
#define TF_WK   (TF_WQ + D_MODEL * D_MODEL)
#define TF_WV   (TF_WK + D_MODEL * D_MODEL)
#define TF_WO   (TF_WV + D_MODEL * D_MODEL)
#define TF_G2   (TF_WO + D_MODEL * D_MODEL)
#define TF_W1   (TF_G2 + D_MODEL)
#define TF_B1   (TF_W1 + FF_FULL * D_MODEL)
#define TF_W2   (TF_B1 + FF_FULL)
#define TF_B2   (TF_W2 + D_MODEL * FF_FULL)
#define TF_LSZ  (TF_B2 + D_MODEL)

typedef struct { ParamBuf pb; int off_E, off_l[N_LAYERS], off_gf, off_bout; } TFLM;
typedef struct {
    float x[N_LAYERS + 1][T_TRAIN][D_MODEL], xn1[N_LAYERS][T_TRAIN][D_MODEL], r1[N_LAYERS][T_TRAIN];
    float Q[N_LAYERS][T_TRAIN][D_MODEL], K[N_LAYERS][T_TRAIN][D_MODEL], V[N_LAYERS][T_TRAIN][D_MODEL];
    float P[N_LAYERS][N_HEADS][T_TRAIN][T_TRAIN], O[N_LAYERS][T_TRAIN][D_MODEL];
    float xm[N_LAYERS][T_TRAIN][D_MODEL], xn2[N_LAYERS][T_TRAIN][D_MODEL], r2[N_LAYERS][T_TRAIN];
    float fh[N_LAYERS][T_TRAIN][FF_FULL];
    float hf[T_TRAIN][D_MODEL], rf[T_TRAIN], dhf[T_TRAIN][D_MODEL];
    float dx[T_TRAIN][D_MODEL], dxm[T_TRAIN][D_MODEL], dxn[T_TRAIN][D_MODEL];
    float dO[T_TRAIN][D_MODEL], dQ[T_TRAIN][D_MODEL], dK[T_TRAIN][D_MODEL], dV[T_TRAIN][D_MODEL];
} TFTrainWork;

typedef struct { float K[N_LAYERS][MAX_EVAL_T][D_MODEL], V[N_LAYERS][MAX_EVAL_T][D_MODEL]; } TFKVCache;

static void tflm_init(TFLM *m) {
    int off = 0; m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    for (int l = 0; l < N_LAYERS; l++) { m->off_l[l] = off; off += TF_LSZ; }
    m->off_gf = off; off += D_MODEL; m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);
    float sc = sqrtf(1.0f / D_MODEL), sf = sqrtf(1.0f / FF_FULL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.15f);
    for (int l = 0; l < N_LAYERS; l++) {
        float *lp = m->pb.p + m->off_l[l];
        for (int i = 0; i < D_MODEL; i++) { lp[TF_G1 + i] = 1.0f; lp[TF_G2 + i] = 1.0f; }
        for (int i = TF_WQ; i < TF_WO; i++) lp[i] = rand_sym(sc);
        for (int i = TF_WO; i < TF_G2; i++) lp[i] = rand_sym(sc * 0.5f);
        for (int i = TF_W1; i < TF_B1; i++) lp[i] = rand_sym(sc);
        for (int i = TF_W2; i < TF_B2; i++) lp[i] = rand_sym(sf * 0.5f);
    }
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->off_gf + i] = 1.0f;
}

static float tflm_fwd_bwd(const TFLM *m, float *g_out, TFTrainWork *w,
                          const uint16_t *toks, int T, int do_bwd) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float scale = 1.0f / sqrtf((float)D_HEAD);

    for (int t = 0; t < T; t++) memcpy(w->x[0][t], E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

    for (int l = 0; l < N_LAYERS; l++) {
        const float *lp = p + m->off_l[l];
        const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
        const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *b1 = lp + TF_B1, *W2 = lp + TF_W2, *b2 = lp + TF_B2;
        for (int t = 0; t < T; t++) rms_fwd(w->x[l][t], g1, w->xn1[l][t], &w->r1[l][t]);
        gemm_fwd(Wq, (const float *)w->xn1[l], NULL, (float *)w->Q[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_fwd(Wk, (const float *)w->xn1[l], NULL, (float *)w->K[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_fwd(Wv, (const float *)w->xn1[l], NULL, (float *)w->V[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int k = 0; k < D_HEAD / 2; k++) {
                    float c = rope_cos[t][k], s = rope_sin[t][k];
                    float q0 = w->Q[l][t][hs + 2 * k], q1 = w->Q[l][t][hs + 2 * k + 1];
                    float k0 = w->K[l][t][hs + 2 * k], k1 = w->K[l][t][hs + 2 * k + 1];
                    w->Q[l][t][hs + 2 * k] = q0 * c - q1 * s; w->Q[l][t][hs + 2 * k + 1] = q0 * s + q1 * c;
                    w->K[l][t][hs + 2 * k] = k0 * c - k1 * s; w->K[l][t][hs + 2 * k + 1] = k0 * s + k1 * c;
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int t = 0; t < T; t++) {
                float mx = -1e30f, sc[T_TRAIN];
                const float *qt = w->Q[l][t] + hs;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f; const float *kj = w->K[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) s += qt[d] * kj[d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) { w->P[l][h][t][j] = expf(sc[j] - mx); sum += w->P[l][h][t][j]; }
                float inv = 1.0f / sum;
                for (int j = 0; j <= t; j++) w->P[l][h][t][j] *= inv;
                float *ot = w->O[l][t] + hs; memset(ot, 0, D_HEAD * sizeof(float));
                for (int j = 0; j <= t; j++) {
                    float pij = w->P[l][h][t][j]; const float *vj = w->V[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) ot[d] += pij * vj[d];
                }
            }
        }
        gemm_fwd(Wo, (const float *)w->O[l], NULL, (float *)w->xm[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < D_MODEL; o++) w->xm[l][t][o] += w->x[l][t][o];
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
        }
        gemm_fwd(W1, (const float *)w->xn2[l], b1, (float *)w->fh[l], T, FF_FULL, D_MODEL, D_MODEL, FF_FULL);
        for (int t = 0; t < T; t++)
            for (int f = 0; f < FF_FULL; f++) w->fh[l][t][f] = tanhf(w->fh[l][t][f]);
        gemm_fwd(W2, (const float *)w->fh[l], b2, (float *)w->x[l + 1], T, D_MODEL, FF_FULL, FF_FULL, D_MODEL);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < D_MODEL; o++) w->x[l + 1][t][o] += w->xm[l][t][o];
    }
    for (int t = 0; t < T; t++) rms_fwd(w->x[N_LAYERS][t], gf, w->hf[t], &w->rf[t]);
    float loss = lm_head_loss(E, bout, g_out ? (g_out + m->off_E) : NULL,
                              g_out ? (g_out + m->off_bout) : NULL, w->hf, toks, T, do_bwd, w->dhf);
    if (!do_bwd) return loss;

    memset(w->dx, 0, (size_t)T * D_MODEL * sizeof(float));
    for (int t = 0; t < T; t++) rms_bwd(w->x[N_LAYERS][t], gf, w->rf[t], w->dhf[t], w->dx[t], g_out + m->off_gf);

    for (int l = N_LAYERS - 1; l >= 0; l--) {
        const float *lp = p + m->off_l[l]; float *lg = g_out + m->off_l[l];
        const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
        const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *W2 = lp + TF_W2;
        float *gg1 = lg + TF_G1, *gWq = lg + TF_WQ, *gWk = lg + TF_WK, *gWv = lg + TF_WV, *gWo = lg + TF_WO;
        float *gg2 = lg + TF_G2, *gW1 = lg + TF_W1, *gb1 = lg + TF_B1, *gW2 = lg + TF_W2, *gb2 = lg + TF_B2;

        float dff[T_TRAIN][FF_FULL]; memset(dff, 0, sizeof(dff));
        gemm_bwd(W2, (const float *)w->fh[l], (const float *)w->dx, gW2, gb2, (float *)dff, T, D_MODEL, FF_FULL, FF_FULL, D_MODEL);
        for (int t = 0; t < T; t++)
            for (int f = 0; f < FF_FULL; f++) dff[t][f] *= (1.0f - w->fh[l][t][f] * w->fh[l][t][f]);
        float dn2[T_TRAIN][D_MODEL]; memset(dn2, 0, sizeof(dn2));
        gemm_bwd(W1, (const float *)w->xn2[l], (const float *)dff, gW1, gb1, (float *)dn2, T, FF_FULL, D_MODEL, D_MODEL, FF_FULL);
        for (int t = 0; t < T; t++) {
            memcpy(w->dxm[t], w->dx[t], D_MODEL * sizeof(float));
            rms_bwd(w->xm[l][t], g2, w->r2[l][t], dn2[t], w->dxm[t], gg2);
        }
        memset(w->dO, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dQ, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dK, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dV, 0, (size_t)T * D_MODEL * sizeof(float));
        for (int t = 0; t < T; t++) memcpy(w->dxn[t], w->dxm[t], D_MODEL * sizeof(float));
        gemm_bwd(Wo, (const float *)w->O[l], (const float *)w->dxm, gWo, NULL, (float *)w->dO, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int t = 0; t < T; t++) {
                float dP[T_TRAIN], sdot = 0.0f;
                const float *dot = w->dO[t] + hs;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f, pij = w->P[l][h][t][j];
                    const float *vj = w->V[l][j] + hs; float *dvj = w->dV[j] + hs;
                    for (int d = 0; d < D_HEAD; d++) { s += dot[d] * vj[d]; dvj[d] += pij * dot[d]; }
                    dP[j] = s; sdot += pij * s;
                }
                float *dqt = w->dQ[t] + hs; const float *qt = w->Q[l][t] + hs;
                for (int j = 0; j <= t; j++) {
                    float da = w->P[l][h][t][j] * (dP[j] - sdot) * scale;
                    const float *kj = w->K[l][j] + hs; float *dkj = w->dK[j] + hs;
                    for (int d = 0; d < D_HEAD; d++) { dqt[d] += da * kj[d]; dkj[d] += da * qt[d]; }
                }
            }
        }
        float dn1[T_TRAIN][D_MODEL]; memset(dn1, 0, sizeof(dn1));
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int k = 0; k < D_HEAD / 2; k++) {
                    float c = rope_cos[t][k], s = rope_sin[t][k];
                    float dq0 = w->dQ[t][hs + 2 * k], dq1 = w->dQ[t][hs + 2 * k + 1];
                    float dk0 = w->dK[t][hs + 2 * k], dk1 = w->dK[t][hs + 2 * k + 1];
                    w->dQ[t][hs + 2 * k] = dq0 * c + dq1 * s; w->dQ[t][hs + 2 * k + 1] = -dq0 * s + dq1 * c;
                    w->dK[t][hs + 2 * k] = dk0 * c + dk1 * s; w->dK[t][hs + 2 * k + 1] = -dk0 * s + dk1 * c;
                }
            }
        }
        gemm_bwd(Wq, (const float *)w->xn1[l], (const float *)w->dQ, gWq, NULL, (float *)dn1, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_bwd(Wk, (const float *)w->xn1[l], (const float *)w->dK, gWk, NULL, (float *)dn1, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_bwd(Wv, (const float *)w->xn1[l], (const float *)w->dV, gWv, NULL, (float *)dn1, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        for (int t = 0; t < T; t++) {
            rms_bwd(w->x[l][t], g1, w->r1[l][t], dn1[t], w->dxn[t], gg1);
        }
        memcpy(w->dx, w->dxn, (size_t)T * D_MODEL * sizeof(float));
    }
    float *gE = g_out + m->off_E;
    for (int t = 0; t < T; t++) {
        float *ge = gE + toks[t] * D_MODEL;
        for (int i = 0; i < D_MODEL; i++) ge[i] += w->dx[t][i];
    }
    return loss;
}

static float tflm_eval_kv(const TFLM *m, TFKVCache *kv, const uint16_t *toks, int T, double *ms_tok) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float scale = 1.0f / sqrtf((float)D_HEAD);
    double t0 = now_sec(), total_loss = 0.0;

    for (int t = 0; t < T - 1; t++) {
        float cur[D_MODEL], xn1[D_MODEL], q[D_MODEL], k[D_MODEL], v[D_MODEL], att[D_MODEL], xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
        memcpy(cur, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));
        for (int l = 0; l < N_LAYERS; l++) {
            const float *lp = p + m->off_l[l];
            const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
            const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *b1 = lp + TF_B1, *W2 = lp + TF_W2, *b2 = lp + TF_B2;
            rms_fwd(cur, g1, xn1, NULL);
            matvec_fwd(Wq, xn1, NULL, q, D_MODEL, D_MODEL);
            matvec_fwd(Wk, xn1, NULL, k, D_MODEL, D_MODEL);
            matvec_fwd(Wv, xn1, NULL, v, D_MODEL, D_MODEL);
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int i = 0; i < D_HEAD / 2; i++) {
                    float c = rope_cos[t][i], s = rope_sin[t][i];
                    float q0 = q[hs + 2 * i], q1 = q[hs + 2 * i + 1], k0 = k[hs + 2 * i], k1 = k[hs + 2 * i + 1];
                    q[hs + 2 * i] = q0 * c - q1 * s; q[hs + 2 * i + 1] = q0 * s + q1 * c;
                    k[hs + 2 * i] = k0 * c - k1 * s; k[hs + 2 * i + 1] = k0 * s + k1 * c;
                }
            }
            memcpy(kv->K[l][t], k, D_MODEL * sizeof(float));
            memcpy(kv->V[l][t], v, D_MODEL * sizeof(float));
            memset(att, 0, sizeof(att));
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; float sc[MAX_EVAL_T], mx = -1e30f;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f; for (int d = 0; d < D_HEAD; d++) s += q[hs + d] * kv->K[l][j][hs + d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f; for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                float inv = 1.0f / sum;
                for (int j = 0; j <= t; j++) {
                    float w = sc[j] * inv;
                    for (int d = 0; d < D_HEAD; d++) att[hs + d] += w * kv->V[l][j][hs + d];
                }
            }
            matvec_fwd(Wo, att, NULL, xm, D_MODEL, D_MODEL);
            for (int o = 0; o < D_MODEL; o++) xm[o] += cur[o];
            rms_fwd(xm, g2, xn2, NULL);
            matvec_fwd(W1, xn2, b1, fh, FF_FULL, D_MODEL);
            for (int f = 0; f < FF_FULL; f++) fh[f] = tanhf(fh[f]);
            matvec_fwd(W2, fh, b2, cur, D_MODEL, FF_FULL);
            for (int o = 0; o < D_MODEL; o++) cur[o] += xm[o];
        }
        float hf[D_MODEL], logits[VOCAB_SIZE];
        rms_fwd(cur, gf, hf, NULL);
        matvec_fwd(E, hf, bout, logits, VOCAB_SIZE, D_MODEL);
        float mx = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; v++) if (logits[v] > mx) mx = logits[v];
        float sum = 0.0f; for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
        total_loss += -(double)(logits[toks[t + 1]] - mx - logf(sum));
    }
    *ms_tok = ((now_sec() - t0) * 1e3) / (double)(T - 1);
    return (float)(total_loss / (double)(T - 1));
}

/* ============================================================================
 * MODEL 2: 7-LAYER HARBORIA INTRINSIC FABRIC (~10.40M PARAMS)
 * ============================================================================ */
typedef struct { int g1, wc, Wk, Wv, Wq, wa, ba, wb, bb, wg, bg, Wo, g2, W1, b1, W2, b2, ff_dim; } HDLayerOff;
typedef struct { int gn, Wfk, Wfv, Wfq, wfg, bfg, Wfo; } FabOff;
typedef struct { ParamBuf pb; float lambda_w; int off_E, off_gf, off_bout; HDLayerOff L[N_LAYERS]; FabOff F; } HarboriaLM;

typedef struct {
    float xin[N_LAYERS][T_TRAIN][D_MODEL], xn1[N_LAYERS][T_TRAIN][D_MODEL], r1[N_LAYERS][T_TRAIN];
    float xc[N_LAYERS][T_TRAIN][D_MODEL];
    float kh[N_LAYERS][T_TRAIN][D_MODEL], rk[N_LAYERS][T_TRAIN][N_HEADS];
    float vv[N_LAYERS][T_TRAIN][D_MODEL], qq[N_LAYERS][T_TRAIN][D_MODEL];
    float al[N_LAYERS][T_TRAIN][N_HEADS], be[N_LAYERS][T_TRAIN][N_HEADS], ga[N_LAYERS][T_TRAIN][N_HEADS];
    float S[N_LAYERS][T_TRAIN + 1][N_HEADS][D_HEAD][D_HEAD];
    float pt[N_LAYERS][T_TRAIN][D_MODEL], mt[N_LAYERS][T_TRAIN][D_MODEL], hy[N_LAYERS][T_TRAIN][D_MODEL];
    float xm[N_LAYERS][T_TRAIN][D_MODEL], xn2[N_LAYERS][T_TRAIN][D_MODEL], r2[N_LAYERS][T_TRAIN];
    float fh[N_LAYERS][T_TRAIN][FF_FULL], xout[N_LAYERS][T_TRAIN][D_MODEL];

    float fn[T_TRAIN][D_MODEL], fr[T_TRAIN];
    float fqh[T_TRAIN][D_FAB], frq[T_TRAIN], fkh[T_TRAIN][D_FAB], frk[T_TRAIN];
    float fvf[T_TRAIN][D_FAB], fg[T_TRAIN];
    int   r_idx[T_TRAIN][K_ACTIVE], w_idx[T_TRAIN][K_ACTIVE];
    float frw[T_TRAIN][K_ACTIVE], fww[T_TRAIN][K_ACTIVE];
    float fv_rsnap[T_TRAIN][K_ACTIVE][D_FAB], fv_wsnap[T_TRAIN][K_ACTIVE][D_FAB];
    float FV_cur[M_SLOTS][D_FAB], fy[T_TRAIN][D_FAB];

    float hf[T_TRAIN][D_MODEL], rf[T_TRAIN], dhf[T_TRAIN][D_MODEL];
    float dx[T_TRAIN][D_MODEL], dxin[T_TRAIN][D_MODEL], dxm[T_TRAIN][D_MODEL];
    float dhy[T_TRAIN][D_MODEL], dxc[T_TRAIN][D_MODEL], dxn1[T_TRAIN][D_MODEL];
} HLMWork;

typedef struct {
    float S[N_LAYERS][N_HEADS][D_HEAD][D_HEAD];
    float conv[N_LAYERS][2][D_MODEL];
    float FV[M_SLOTS][D_FAB];
} HLMStateO1;

static int alloc_hd_layer(HDLayerOff *lo, int off, int ff_dim) {
    lo->ff_dim = ff_dim;
    lo->g1 = off; off += D_MODEL; lo->wc = off; off += 3 * D_MODEL;
    lo->Wk = off; off += D_MODEL * D_MODEL; lo->Wv = off; off += D_MODEL * D_MODEL; lo->Wq = off; off += D_MODEL * D_MODEL;
    lo->wa = off; off += N_HEADS * D_MODEL; lo->ba = off; off += N_HEADS;
    lo->wb = off; off += N_HEADS * D_MODEL; lo->bb = off; off += N_HEADS;
    lo->wg = off; off += N_HEADS * D_MODEL; lo->bg = off; off += N_HEADS;
    lo->Wo = off; off += D_MODEL * D_MODEL; lo->g2 = off; off += D_MODEL;
    lo->W1 = off; off += ff_dim * D_MODEL; lo->b1 = off; off += ff_dim;
    lo->W2 = off; off += D_MODEL * ff_dim; lo->b2 = off; off += D_MODEL;
    return off;
}

static void hlm_init(HarboriaLM *m) {
    m->lambda_w = 0.0f;
    int off = 0; m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    for (int l = 0; l < N_LAYERS; l++) {
        off = alloc_hd_layer(&m->L[l], off, (l == FAB_LAYER) ? FF_FAB : FF_FULL);
        if (l == FAB_LAYER) {
            m->F.gn  = off; off += D_MODEL;
            m->F.Wfk = off; off += D_FAB * D_MODEL; m->F.Wfv = off; off += D_FAB * D_MODEL; m->F.Wfq = off; off += D_FAB * D_MODEL;
            m->F.wfg = off; off += D_MODEL; m->F.bfg = off; off += 1; m->F.Wfo = off; off += D_MODEL * D_FAB;
        }
    }
    m->off_gf = off; off += D_MODEL; m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);

    float sc = sqrtf(1.0f / D_MODEL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.15f);
    for (int l = 0; l < N_LAYERS; l++) {
        HDLayerOff *lo = &m->L[l];
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->g1 + i] = 1.0f; m->pb.p[lo->g2 + i] = 1.0f; }
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->wc + i] = 0.8f; m->pb.p[lo->wc + D_MODEL + i] = 0.15f; m->pb.p[lo->wc + 2 * D_MODEL + i] = 0.05f; }
        for (int i = lo->Wk; i < lo->wa; i++) m->pb.p[i] = rand_sym(sc);
        for (int i = lo->wa; i < lo->ba; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int h = 0; h < N_HEADS; h++) m->pb.p[lo->ba + h] = (h < 3) ? 2.8f : ((h < 6) ? 1.5f : 0.4f);
        for (int i = lo->wb; i < lo->bb; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->wg; i < lo->bg; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->Wo; i < lo->g2; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        float sf = sqrtf(1.0f / (float)lo->ff_dim);
        for (int i = lo->W1; i < lo->b1; i++) m->pb.p[i] = rand_sym(sc);
        for (int i = lo->W2; i < lo->b2; i++) m->pb.p[i] = rand_sym(sf * 0.5f);
    }
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->F.gn + i] = 1.0f;
    for (int i = m->F.Wfk; i < m->F.bfg; i++) m->pb.p[i] = rand_sym(sc);
    m->pb.p[m->F.bfg] = -0.5f;
    float sfo = sqrtf(1.0f / D_FAB);
    for (int i = m->F.Wfo; i < m->F.Wfo + D_MODEL * D_FAB; i++) m->pb.p[i] = rand_sym(sfo * 0.5f);
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->off_gf + i] = 1.0f;
}

static float hlm_fwd_bwd(const HarboriaLM *m, float *g_out, HLMWork *w,
                         const uint16_t *toks, int T, int do_bwd, int inc_land) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;
    float landauer_sum = 0.0f;

    for (int t = 0; t < T; t++) memcpy(w->xin[0][t], E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

    for (int l = 0; l < N_LAYERS; l++) {
        const HDLayerOff *lo = &m->L[l];
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
        const float *wa = p + lo->wa, *ba = p + lo->ba, *wb = p + lo->wb, *bb = p + lo->bb, *wg = p + lo->wg, *bg = p + lo->bg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2, *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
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
        float kraw[T_TRAIN][D_MODEL];
        gemm_fwd(Wk, (const float *)w->xc[l], NULL, (float *)kraw, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_fwd(Wv, (const float *)w->xc[l], NULL, (float *)w->vv[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        gemm_fwd(Wq, (const float *)w->xc[l], NULL, (float *)w->qq[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
            for (int t = 0; t < T; t++) {
                const float *xi = w->xc[l][t];
                float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[t][hs + d] * kraw[t][hs + d];
                float rkh = sqrtf(n2); w->rk[l][t][h] = rkh; float inv_rk = 1.0f / rkh;
                for (int d = 0; d < D_HEAD; d++) w->kh[l][t][hs + d] = kraw[t][hs + d] * inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                for (int i = 0; i < D_MODEL; i++) { float xv = xi[i]; za += war[i] * xv; zb += wbr[i] * xv; zg += wgr[i] * xv; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                w->al[l][t][h] = alt; w->be[l][t][h] = bet; w->ga[l][t][h] = gat;
                const float *kht = w->kh[l][t] + hs, *qqt = w->qq[l][t] + hs;
                for (int i = 0; i < D_HEAD; i++) {
                    const float *Srow = w->S[l][t][h][i]; float *Snext = w->S[l][t + 1][h][i];
                    float sp = 0.0f; for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kht[j];
                    w->pt[l][t][hs + i] = sp;
                    float mti = gat * w->vv[l][t][hs + i] - alt * bet * sp; w->mt[l][t][hs + i] = mti;
                    float sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) { float nv = alt * Srow[j] + mti * kht[j]; Snext[j] = nv; sy += nv * qqt[j]; }
                    w->hy[l][t][hs + i] = sy;
                }
            }
        }
        gemm_fwd(Wo, (const float *)w->hy[l], NULL, (float *)w->xm[l], T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < D_MODEL; o++) w->xm[l][t][o] += w->xin[l][t][o];
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
        }
        gemm_fwd(W1, (const float *)w->xn2[l], b1, (float *)w->fh[l], T, ffd, D_MODEL, D_MODEL, FF_FULL);
        for (int t = 0; t < T; t++)
            for (int f = 0; f < ffd; f++) w->fh[l][t][f] = tanhf(w->fh[l][t][f]);
        gemm_fwd(W2, (const float *)w->fh[l], b2, (float *)w->xout[l], T, D_MODEL, ffd, FF_FULL, D_MODEL);
        for (int t = 0; t < T; t++)
            for (int o = 0; o < D_MODEL; o++) w->xout[l][t][o] += w->xm[l][t][o];

        if (l == FAB_LAYER) {
            const float *gn = p + m->F.gn;
            const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
            const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
            memset(w->FV_cur, 0, sizeof(w->FV_cur));
            for (int t = 0; t < T; t++) {
                rms_fwd(w->xout[FAB_LAYER][t], gn, w->fn[t], &w->fr[t]);
                float qraw[D_FAB], kraw[D_FAB], nq = eps_k, nk = eps_k;
                matvec_fwd(Wfq, w->fn[t], NULL, qraw, D_FAB, D_MODEL);
                matvec_fwd(Wfk, w->fn[t], NULL, kraw, D_FAB, D_MODEL);
                matvec_fwd(Wfv, w->fn[t], NULL, w->fvf[t], D_FAB, D_MODEL);
                for (int d = 0; d < D_FAB; d++) { nq += qraw[d] * qraw[d]; nk += kraw[d] * kraw[d]; }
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
                matvec_fwd(Wfo, w->fy[t], NULL, w->xin[FAB_LAYER + 1][t], D_MODEL, D_FAB);
                for (int o = 0; o < D_MODEL; o++) w->xin[FAB_LAYER + 1][t][o] += w->xout[FAB_LAYER][t][o];

                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * w->fn[t][i];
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
        } else if (l + 1 < N_LAYERS) {
            memcpy(w->xin[l + 1], w->xout[l], (size_t)T * D_MODEL * sizeof(float));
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
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
        const float *wa = p + lo->wa, *wb = p + lo->wb, *wg = p + lo->wg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2, *W1 = p + lo->W1, *W2 = p + lo->W2;
        float *gg1 = g_out + lo->g1, *gwc = g_out + lo->wc;
        float *gWk = g_out + lo->Wk, *gWv = g_out + lo->Wv, *gWq = g_out + lo->Wq;
        float *gwa = g_out + lo->wa, *gba = g_out + lo->ba, *gwb = g_out + lo->wb, *gbb = g_out + lo->bb, *gwg = g_out + lo->wg, *gbg = g_out + lo->bg;
        float *gWo = g_out + lo->Wo, *gg2 = g_out + lo->g2, *gW1 = g_out + lo->W1, *gb1 = g_out + lo->b1, *gW2 = g_out + lo->W2, *gb2 = g_out + lo->b2;
        int ffd = lo->ff_dim;

        memset(w->dhy, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxc, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxn1, 0, (size_t)T * D_MODEL * sizeof(float));

        float dff[T_TRAIN][FF_FULL]; memset(dff, 0, sizeof(dff));
        gemm_bwd(W2, (const float *)w->fh[l], (const float *)w->dx, gW2, gb2, (float *)dff, T, D_MODEL, ffd, FF_FULL, D_MODEL);
        for (int t = 0; t < T; t++)
            for (int f = 0; f < ffd; f++) dff[t][f] *= (1.0f - w->fh[l][t][f] * w->fh[l][t][f]);
        float dn2[T_TRAIN][D_MODEL]; memset(dn2, 0, sizeof(dn2));
        gemm_bwd(W1, (const float *)w->xn2[l], (const float *)dff, gW1, gb1, (float *)dn2, T, ffd, D_MODEL, D_MODEL, FF_FULL);
        for (int t = 0; t < T; t++) {
            memcpy(w->dxm[t], w->dx[t], D_MODEL * sizeof(float));
            rms_bwd(w->xm[l][t], g2, w->r2[l][t], dn2[t], w->dxm[t], gg2);
            memcpy(w->dxin[t], w->dxm[t], D_MODEL * sizeof(float));
        }
        gemm_bwd(Wo, (const float *)w->hy[l], (const float *)w->dxm, gWo, NULL, (float *)w->dhy, T, D_MODEL, D_MODEL, D_MODEL, D_MODEL);

        float gWk_t[N_HEADS][D_HEAD * D_MODEL], gWv_t[N_HEADS][D_HEAD * D_MODEL], gWq_t[N_HEADS][D_HEAD * D_MODEL];
        float dWk_x[N_HEADS][T_TRAIN][D_MODEL];
        memset(dWk_x, 0, sizeof(dWk_x));

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            float G[D_HEAD][D_HEAD]; memset(G, 0, sizeof(G));
            memset(gWk_t[h], 0, sizeof(gWk_t[h]));
            memset(gWv_t[h], 0, sizeof(gWv_t[h]));
            memset(gWq_t[h], 0, sizeof(gWq_t[h]));
            float *gwar = gwa + h * D_MODEL, *gwbr = gwb + h * D_MODEL, *gwgr = gwg + h * D_MODEL;
            const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;

            for (int t = T - 1; t >= 0; t--) {
                float dq[D_HEAD]; memset(dq, 0, sizeof(dq));
                for (int i = 0; i < D_HEAD; i++) {
                    float dyi = w->dhy[t][hs + i];
                    for (int j = 0; j < D_HEAD; j++) { G[i][j] += dyi * w->qq[l][t][hs + j]; dq[j] += w->S[l][t + 1][h][i][j] * dyi; }
                }
                float alt = w->al[l][t][h], bet = w->be[l][t][h], gat = w->ga[l][t][h];
                float gm[D_HEAD], gp[D_HEAD], gv[D_HEAD], gkh[D_HEAD];
                for (int i = 0; i < D_HEAD; i++) {
                    float sm = 0.0f; for (int j = 0; j < D_HEAD; j++) sm += G[i][j] * w->kh[l][t][hs + j];
                    gm[i] = sm;
                }
                float gm_v = 0.0f, gm_p = 0.0f;
                for (int i = 0; i < D_HEAD; i++) {
                    gm_v += gm[i] * w->vv[l][t][hs + i]; gm_p += gm[i] * w->pt[l][t][hs + i];
                    gv[i] = gat * gm[i]; gp[i] = -alt * bet * gm[i];
                }
                float G_S = 0.0f;
                for (int i = 0; i < D_HEAD; i++) for (int j = 0; j < D_HEAD; j++) G_S += G[i][j] * w->S[l][t][h][i][j];
                float gal = G_S - bet * gm_p, gbe = -alt * gm_p, gga = gm_v;
                for (int j = 0; j < D_HEAD; j++) {
                    float sk = 0.0f; for (int i = 0; i < D_HEAD; i++) sk += G[i][j] * w->mt[l][t][hs + i] + w->S[l][t][h][i][j] * gp[i];
                    gkh[j] = sk;
                }
                for (int i = 0; i < D_HEAD; i++) for (int j = 0; j < D_HEAD; j++) G[i][j] = alt * G[i][j] + gp[i] * w->kh[l][t][hs + j];
                float dot_kh = 0.0f; for (int d = 0; d < D_HEAD; d++) dot_kh += w->kh[l][t][hs + d] * gkh[d];
                float inv_r = 1.0f / w->rk[l][t][h]; const float *xi = w->xc[l][t];
                for (int d = 0; d < D_HEAD; d++) {
                    int o = hs + d;
                    float gkr = (gkh[d] - dot_kh * w->kh[l][t][o]) * inv_r, gvd = gv[d], dqd = dq[d];
                    float *gwkr = gWk_t[h] + d * D_MODEL, *gwvr = gWv_t[h] + d * D_MODEL, *gwqr = gWq_t[h] + d * D_MODEL;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xv = xi[i]; gwkr[i] += gkr * xv; gwvr[i] += gvd * xv; gwqr[i] += dqd * xv;
                        dWk_x[h][t][i] += gkr * wkr[i] + gvd * wvr[i] + dqd * wqr[i];
                    }
                }
                float dza = gal * alt * (1.0f - alt), sb = bet * 0.5f;
                float dzb = gbe * 2.0f * sb * (1.0f - sb), dzg = gga * gat * (1.0f - gat);
                gba[h] += dza; gbb[h] += dzb; gbg[h] += dzg;
                for (int i = 0; i < D_MODEL; i++) {
                    float xv = xi[i]; gwar[i] += dza * xv; gwbr[i] += dzb * xv; gwgr[i] += dzg * xv;
                    dWk_x[h][t][i] += dza * war[i] + dzb * wbr[i] + dzg * wgr[i];
                }
            }
        }
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int i = 0; i < D_HEAD * D_MODEL; i++) {
                gWk[hs * D_MODEL + i] += gWk_t[h][i];
                gWv[hs * D_MODEL + i] += gWv_t[h][i];
                gWq[hs * D_MODEL + i] += gWq_t[h][i];
            }
            for (int t = 0; t < T; t++)
                for (int i = 0; i < D_MODEL; i++) w->dxc[t][i] += dWk_x[h][t][i];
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

        if (l == FAB_LAYER + 1) {
            const float *gn = p + m->F.gn;
            const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
            const float *wfg = p + m->F.wfg, *Wfo = p + m->F.Wfo;
            float *ggn = g_out + m->F.gn;
            float *gWfk = g_out + m->F.Wfk, *gWfv = g_out + m->F.Wfv, *gWfq = g_out + m->F.Wfq;
            float *gwfg = g_out + m->F.wfg, *gWfo = g_out + m->F.Wfo;
            float dg_land = (m->lambda_w > 0.0f) ? (m->lambda_w / (float)T) : 0.0f;

            float GV[M_SLOTS][D_FAB]; memset(GV, 0, sizeof(GV));
            for (int t = T - 1; t >= 0; t--) {
                memcpy(w->dx[t], w->dxin[t], D_MODEL * sizeof(float));
                float dfn[D_MODEL]; memset(dfn, 0, sizeof(dfn));

                float dg = dg_land, dvf[D_FAB], dw[K_ACTIVE]; memset(dvf, 0, sizeof(dvf));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k];
                    float a = w->fg[t] * w->fww[t][k], da = 0.0f;
                    for (int d = 0; d < D_FAB; d++) {
                        float gvsd = GV[s][d];
                        da += gvsd * (w->fvf[t][d] - w->fv_wsnap[t][k][d]);
                        dvf[d] += gvsd * a;
                        GV[s][d] = gvsd * (1.0f - a);
                    }
                    dg += da * w->fww[t][k];
                    dw[k] = da * w->fg[t];
                }
                float sdot_w = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sdot_w += w->fww[t][k] * dw[k];
                float dkh[D_FAB]; memset(dkh, 0, sizeof(dkh));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k];
                    float dsk = w->fww[t][k] * (dw[k] - sdot_w) * beta_addr;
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
                gemm_bwd(Wfo, w->fy[t], w->dxin[t], gWfo, NULL, dyf, 1, D_MODEL, D_FAB, D_FAB, D_MODEL);

                float dr[K_ACTIVE];
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k]; float sdr = 0.0f;
                    for (int d = 0; d < D_FAB; d++) { sdr += dyf[d] * w->fv_rsnap[t][k][d]; GV[s][d] += w->frw[t][k] * dyf[d]; }
                    dr[k] = sdr;
                }
                float sdot_r = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sdot_r += w->frw[t][k] * dr[k];
                float dqh[D_FAB]; memset(dqh, 0, sizeof(dqh));
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k];
                    float dsr = w->frw[t][k] * (dr[k] - sdot_r) * beta_addr;
                    for (int d = 0; d < D_FAB; d++) dqh[d] += dsr * K_bank[s][d];
                }
                float dot_fq = 0.0f; for (int d = 0; d < D_FAB; d++) dot_fq += w->fqh[t][d] * dqh[d];
                float inv_rq = 1.0f / w->frq[t];
                for (int d = 0; d < D_FAB; d++) {
                    float dqr = (dqh[d] - dot_fq * w->fqh[t][d]) * inv_rq;
                    float *gwfqr = gWfq + d * D_MODEL; const float *wfqr = Wfq + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { gwfqr[i] += dqr * w->fn[t][i]; dfn[i] += dqr * wfqr[i]; }
                }
                rms_bwd(w->xout[FAB_LAYER][t], gn, w->fr[t], dfn, w->dx[t], ggn);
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

static float hlm_eval_o1(const HarboriaLM *m, HLMStateO1 *st, const uint16_t *toks, int T,
                         int use_organ_b, double *ms_tok) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;
    memset(st, 0, sizeof(*st));
    double t0 = now_sec(), total_loss = 0.0;

    for (int t = 0; t < T - 1; t++) {
        float cur[D_MODEL], xn1[D_MODEL], xc[D_MODEL], kraw[D_MODEL], v[D_MODEL], q[D_MODEL], hy[D_MODEL], xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
        memcpy(cur, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));
        for (int l = 0; l < N_LAYERS; l++) {
            const HDLayerOff *lo = &m->L[l];
            const float *g1 = p + lo->g1, *wc = p + lo->wc, *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
            const float *wa = p + lo->wa, *ba = p + lo->ba, *wb = p + lo->wb, *bb = p + lo->bb, *wg = p + lo->wg, *bg = p + lo->bg;
            const float *Wo = p + lo->Wo, *g2 = p + lo->g2, *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
            int ffd = lo->ff_dim;
            rms_fwd(cur, g1, xn1, NULL);
            for (int i = 0; i < D_MODEL; i++) xc[i] = wc[i] * xn1[i] + wc[D_MODEL + i] * st->conv[l][0][i] + wc[2 * D_MODEL + i] * st->conv[l][1][i];
            memcpy(st->conv[l][1], st->conv[l][0], D_MODEL * sizeof(float));
            memcpy(st->conv[l][0], xn1, D_MODEL * sizeof(float));
            matvec_fwd(Wk, xc, NULL, kraw, D_MODEL, D_MODEL);
            matvec_fwd(Wv, xc, NULL, v, D_MODEL, D_MODEL);
            matvec_fwd(Wq, xc, NULL, q, D_MODEL, D_MODEL);
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float inv_rk = 1.0f / sqrtf(n2);
                for (int d = 0; d < D_HEAD; d++) kraw[hs + d] *= inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xv = xc[i]; za += war[i] * xv; zb += wbr[i] * xv; zg += wgr[i] * xv; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                for (int i = 0; i < D_HEAD; i++) {
                    float *Srow = st->S[l][h][i]; float sp = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kraw[hs + j];
                    float mti = gat * v[hs + i] - alt * bet * sp, sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) { float nv = alt * Srow[j] + mti * kraw[hs + j]; Srow[j] = nv; sy += nv * q[hs + j]; }
                    hy[hs + i] = sy;
                }
            }
            matvec_fwd(Wo, hy, NULL, xm, D_MODEL, D_MODEL);
            for (int o = 0; o < D_MODEL; o++) xm[o] += cur[o];
            rms_fwd(xm, g2, xn2, NULL);
            matvec_fwd(W1, xn2, b1, fh, ffd, D_MODEL);
            for (int f = 0; f < ffd; f++) fh[f] = tanhf(fh[f]);
            matvec_fwd(W2, fh, b2, cur, D_MODEL, ffd);
            for (int o = 0; o < D_MODEL; o++) cur[o] += xm[o];

            if (l == FAB_LAYER && use_organ_b) {
                const float *gn = p + m->F.gn, *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
                float fn[D_MODEL], fq[D_FAB], fk[D_FAB], fv[D_FAB], fy[D_FAB];
                rms_fwd(cur, gn, fn, NULL);
                matvec_fwd(Wfq, fn, NULL, fq, D_FAB, D_MODEL);
                matvec_fwd(Wfk, fn, NULL, fk, D_FAB, D_MODEL);
                matvec_fwd(Wfv, fn, NULL, fv, D_FAB, D_MODEL);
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
                float fo_out[D_MODEL];
                matvec_fwd(Wfo, fy, NULL, fo_out, D_MODEL, D_FAB);
                for (int o = 0; o < D_MODEL; o++) cur[o] += fo_out[o];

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
        float hf[D_MODEL], logits[VOCAB_SIZE];
        rms_fwd(cur, gf, hf, NULL);
        matvec_fwd(E, hf, bout, logits, VOCAB_SIZE, D_MODEL);
        float mx = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; v++) if (logits[v] > mx) mx = logits[v];
        float sum = 0.0f; for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
        total_loss += -(double)(logits[toks[t + 1]] - mx - logf(sum));
    }
    *ms_tok = ((now_sec() - t0) * 1e3) / (double)(T - 1);
    return (float)(total_loss / (double)(T - 1));
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    omp_set_num_threads(4);

    int train_steps = DEFAULT_STEPS;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0) train_steps = atoi(argv[i + 1]);
    }

    init_tables();
    BPECorpus tr = load_bpe_corpus("corpus/train_bpe.bin");
    BPECorpus va = load_bpe_corpus("corpus/val_bpe.bin");
    BPEVocab  vb = load_bpe_vocab("corpus/bpe_vocab.bin");

    printf("=== Harboria Labs: 10M-Param Real-Doc Training & 8x Extrapolation (BPE-2048) ===\n");
    printf("Train: %zu toks | Val: %zu toks | T_train=%d | Batch=%d | Steps=%d\n\n",
           tr.len, va.len, T_TRAIN, BATCH_SIZE, train_steps);

    /* Shared deterministic batch offsets so both models see exact same data */
    size_t *batch_pos = (size_t *)malloc((size_t)train_steps * BATCH_SIZE * sizeof(size_t));
    for (int i = 0; i < train_steps * BATCH_SIZE; i++) {
        batch_pos[i] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));
    }

    int eval_lens[3] = { 64, 256, 512 };
    float tf_bpb[3] = {0}, tf_ppl[3] = {0};
    double tf_ms[3] = {0};

    /* ---------------- 1. TRAIN & EVAL 10.4M ROPE-TRANSFORMER ---------------- */
    {
        rng_s = 0x123456789ABCDEF0ULL;
        TFLM tf; tflm_init(&tf);
        TFTrainWork *tw = (TFTrainWork *)malloc(sizeof(TFTrainWork));
        TFKVCache *kv = (TFKVCache *)malloc(sizeof(TFKVCache));
        printf("[RoPE-TF 10M] Params=%d (%.2f MB FP32, AdamW buf %.1f MB)\n",
               tf.pb.n, (double)tf.pb.n * 4.0 / (1024.0 * 1024.0), (double)tf.pb.n * 16.0 / (1024.0 * 1024.0));

        double t_start = now_sec();
        for (int step = 1; step <= train_steps; step++) {
            pb_zero_g(&tf.pb);
            float loss = 0.0f;
            for (int b = 0; b < BATCH_SIZE; b++) {
                size_t pos = batch_pos[(step - 1) * BATCH_SIZE + b];
                loss += tflm_fwd_bwd(&tf, tf.pb.g, tw, &tr.toks[pos], T_TRAIN, 1);
            }
            loss /= (float)BATCH_SIZE;
            float warm = (step <= 10) ? ((float)step / 10.0f) : 1.0f;
            float prog = (float)(step - 1) / (float)train_steps;
            float lr = 2e-3f * warm * (0.2f + 0.8f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
            pb_adamw(&tf.pb, lr, 0.01f, 1.0f / (float)BATCH_SIZE);
            if (step == 1 || step % LOG_EVERY == 0 || step == train_steps) {
                double el = now_sec() - t_start;
                printf("  [TF-10M] step %3d/%d | loss=%.4f | tokPPL=%7.2f | %.1fs (%.2fs/step)\n",
                       step, train_steps, loss, expf(loss), el, el / (double)step);
            }
        }
        save_ckpt("checkpoints/tf_10m_bpe.bin", &tf.pb);
        for (int ei = 0; ei < 3; ei++) {
            int T = eval_lens[ei];
            double ce = 0.0, ms = 0.0; size_t n_bytes = 0; int n_win = 2;
            for (int w = 0; w < n_win; w++) {
                size_t pos = (size_t)w * (size_t)T;
                if (pos + T >= va.len) pos = 0;
                double m1 = 0.0;
                ce += (double)tflm_eval_kv(&tf, kv, &va.toks[pos], T, &m1) * (double)(T - 1);
                ms += m1;
                n_bytes += count_bytes(&vb, &va.toks[pos], T);
            }
            double avg_ce = ce / (double)(n_win * (T - 1));
            tf_bpb[ei] = (float)(ce / ((double)n_bytes * log(2.0)));
            tf_ppl[ei] = (float)exp(avg_ce);
            tf_ms[ei] = ms / (double)n_win;
        }
        free(tw); free(kv); pb_free(&tf.pb);
    }

    /* ---------------- 2. TRAIN & EVAL 10.4M HARBORIA ---------------- */
    float hb_bpb[3] = {0}, hb_ppl[3] = {0}, hb_off_bpb[3] = {0};
    double hb_ms[3] = {0};
    {
        rng_s = 0x123456789ABCDEF0ULL;
        HarboriaLM hb; hlm_init(&hb);
        HLMWork *hw = (HLMWork *)malloc(sizeof(HLMWork));
        HLMStateO1 *st = (HLMStateO1 *)malloc(sizeof(HLMStateO1));
        printf("\n[Harboria 10M] Params=%d (%.2f MB FP32, O(1) State=%.1f KB)\n",
               hb.pb.n, (double)hb.pb.n * 4.0 / (1024.0 * 1024.0), (double)sizeof(HLMStateO1) / 1024.0);

        double t_start = now_sec();
        for (int step = 1; step <= train_steps; step++) {
            hb.lambda_w = LAMBDA_MAX * ((float)step / (float)train_steps);
            pb_zero_g(&hb.pb);
            float loss = 0.0f;
            for (int b = 0; b < BATCH_SIZE; b++) {
                size_t pos = batch_pos[(step - 1) * BATCH_SIZE + b];
                loss += hlm_fwd_bwd(&hb, hb.pb.g, hw, &tr.toks[pos], T_TRAIN, 1, 1);
            }
            loss /= (float)BATCH_SIZE;
            float warm = (step <= 10) ? ((float)step / 10.0f) : 1.0f;
            float prog = (float)(step - 1) / (float)train_steps;
            float lr = 2e-3f * warm * (0.2f + 0.8f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
            pb_adamw(&hb.pb, lr, 0.01f, 1.0f / (float)BATCH_SIZE);
            if (step == 1 || step % LOG_EVERY == 0 || step == train_steps) {
                double el = now_sec() - t_start;
                printf("  [HB-10M] step %3d/%d | loss=%.4f | tokPPL=%7.2f | %.1fs (%.2fs/step)\n",
                       step, train_steps, loss, expf(loss), el, el / (double)step);
            }
        }
        save_ckpt("checkpoints/harboria_10m_bpe.bin", &hb.pb);
        for (int ei = 0; ei < 3; ei++) {
            int T = eval_lens[ei];
            double ce = 0.0, ce_off = 0.0, ms = 0.0, ms_off = 0.0; size_t n_bytes = 0; int n_win = 2;
            for (int w = 0; w < n_win; w++) {
                size_t pos = (size_t)w * (size_t)T;
                if (pos + T >= va.len) pos = 0;
                double m1 = 0.0, m2 = 0.0;
                ce     += (double)hlm_eval_o1(&hb, st, &va.toks[pos], T, 1, &m1) * (double)(T - 1);
                ce_off += (double)hlm_eval_o1(&hb, st, &va.toks[pos], T, 0, &m2) * (double)(T - 1);
                ms += m1; ms_off += m2;
                n_bytes += count_bytes(&vb, &va.toks[pos], T);
            }
            double avg_ce = ce / (double)(n_win * (T - 1));
            hb_bpb[ei] = (float)(ce / ((double)n_bytes * log(2.0)));
            hb_off_bpb[ei] = (float)(ce_off / ((double)n_bytes * log(2.0)));
            hb_ppl[ei] = (float)exp(avg_ce);
            hb_ms[ei] = ms / (double)n_win;
        }
        free(hw); free(st); pb_free(&hb.pb);
    }

    printf("\n=== 10M-PARAM UNSEEN VALIDATION & 8x EXTRAPOLATION SUMMARY ===\n");
    printf("Ctx  | TF BPB | HB BPB | HB(noB) | TF PPL  | HB PPL  | TF ms/t | HB ms/t | TF KV RAM | HB State\n");
    printf("-----+--------+--------+---------+---------+---------+---------+---------+-----------+---------\n");
    for (int ei = 0; ei < 3; ei++) {
        int T = eval_lens[ei];
        double kv_mb = (double)(2ULL * N_LAYERS * (size_t)T * D_MODEL * sizeof(float)) / (1024.0 * 1024.0);
        printf("T=%4d| %6.3f | %6.3f | %7.3f | %7.2f | %7.2f | %7.2f | %7.2f | %6.2f MB | %6.1f KB\n",
               T, tf_bpb[ei], hb_bpb[ei], hb_off_bpb[ei], tf_ppl[ei], hb_ppl[ei],
               tf_ms[ei], hb_ms[ei], kv_mb, (double)sizeof(HLMStateO1) / 1024.0);
    }

    free(batch_pos); free(tr.toks); free(va.toks); free_bpe_vocab(&vb);
    return 0;
}
