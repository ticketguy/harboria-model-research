#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Harboria v0.2 (~1.36M Params): BPE-2048 + 256-Slot Sieve Organ B
 * Head-to-head against a matched ~1.36M-param BPE-2048 RoPE Causal Transformer
 * on real workspace papers & design documents (114 .md files, 1.57 MB).
 *
 * Key v0.2 Upgrades:
 *   1. Compact BPE-2048 subword tokenizer (2.40-2.63 B/tok) with exact true BPB reporting
 *   2. Longer training horizon (T_train = 256 BPE tokens ~ 620-675 bytes)
 *   3. 256-slot 2-bit Sieve (-mpopcnt) Top-8 sparse-indexed Organ B (108.5 KB O(1) state)
 *   4. 8x Extrapolation (T=256..2048 tokens ~ 5.4 KB), Organ-B ablation, .hmem cross-session
 *
 * Compile: gcc -O3 -march=native -mpopcnt -fopenmp -std=c11 -Wall -Wextra harboria_v02_bpe_sieve.c -lm -o harboria_v02_bpe_sieve
 * Run:     ./harboria_v02_bpe_sieve
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define VOCAB_SIZE  2048
#define D_MODEL     192
#define N_LAYERS    3
#define N_HEADS     6
#define D_HEAD      (D_MODEL / N_HEADS) /* 32 */
#define FF_FULL     448
#define FF_FAB      368
#define M_SLOTS     256     /* 256-slot Organ B bank */
#define D_FAB       32
#define K_ACTIVE    8       /* Top-8 sparse Sieve-selected active slots per step */

#define T_TRAIN     256
#define MAX_EVAL_T  2048
#define TRAIN_STEPS 200
#define LOG_EVERY   50
#define BATCH_SIZE  4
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

/* ============================================================================
 * BPE CORPUS & VOCABULARY LOADER
 * ============================================================================ */
typedef struct { uint16_t *toks; size_t len; } BPECorpus;
typedef struct {
    int n_vocab;
    uint16_t len[VOCAB_SIZE];
    uint8_t *str[VOCAB_SIZE];
} BPEVocab;

static BPECorpus load_bpe_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(uint16_t);
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf || fread(buf, sizeof(uint16_t), n, f) != n) { fprintf(stderr, "Read error %s\n", path); exit(1); }
    fclose(f);
    return (BPECorpus){ buf, n };
}

static BPEVocab load_bpe_vocab(const char *path) {
    BPEVocab v; memset(&v, 0, sizeof(v));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    uint16_t nv = 0;
    if (fread(&nv, sizeof(uint16_t), 1, f) != 1 || nv != VOCAB_SIZE) { fprintf(stderr, "Bad vocab\n"); exit(1); }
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

static void free_bpe_vocab(BPEVocab *v) {
    for (int i = 0; i < v->n_vocab; i++) free(v->str[i]);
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
}
static void pb_free(ParamBuf *pb) { free(pb->p); free(pb->g); free(pb->m); free(pb->v); }
static void pb_zero_g(ParamBuf *pb) { memset(pb->g, 0, (size_t)pb->n * sizeof(float)); }

static void pb_adamw(ParamBuf *pb, float lr, float inv_scale, float wd) {
    pb->step++;
    double g2 = 0.0;
    for (int i = 0; i < pb->n; i++) { pb->g[i] *= inv_scale; g2 += (double)pb->g[i] * (double)pb->g[i]; }
    float gn = (float)sqrt(g2), clip = (gn > 1.5f) ? (1.5f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step), bc2 = 1.0f - powf(b2, (float)pb->step);
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        pb->p[i] = pb->p[i] * (1.0f - lr * wd) - lr * (pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps);
    }
}

static void save_checkpoint(const char *path, const ParamBuf *pb) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&pb->n, sizeof(int), 1, f);
    fwrite(pb->p, sizeof(float), (size_t)pb->n, f);
    fclose(f);
}

/* ============================================================================
 * ROPE TABLES & 256-SLOT 2-BIT SIEVE ADDRESS BANK (D_FAB = 32)
 * ============================================================================ */
typedef struct { uint32_t pos, mag; } Sieve32;

static float rope_cos[MAX_EVAL_T][D_HEAD / 2];
static float rope_sin[MAX_EVAL_T][D_HEAD / 2];
static float K_bank[M_SLOTS][D_FAB];
static Sieve32 sieve_bank[M_SLOTS];

static inline Sieve32 sieve32_encode(const float v[D_FAB]) {
    const float thr = 0.6745f / 5.656854f; /* 0.6745 / sqrt(32) */
    uint32_t pos = 0, mag = 0;
    for (int d = 0; d < D_FAB; d++) {
        if (v[d] >= 0.0f) pos |= (1U << d);
        if (fabsf(v[d]) >= thr) mag |= (1U << d);
    }
    return (Sieve32){ pos, mag };
}

static inline int sieve32_score(Sieve32 q, Sieve32 s) {
    uint32_t eq = ~(q.pos ^ s.pos);
    uint32_t any_hi = q.mag | s.mag;
    uint32_t both_hi = q.mag & s.mag;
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
            float freq = powf(10000.0f, -(float)(2 * k) / (float)D_HEAD);
            float ang = (float)t * freq;
            rope_cos[t][k] = cosf(ang);
            rope_sin[t][k] = sinf(ang);
        }
    }
    for (int s = 0; s < M_SLOTS; s++) {
        float n2 = 1e-12f;
        for (int d = 0; d < D_FAB; d++) { K_bank[s][d] = rand_gauss(); n2 += K_bank[s][d] * K_bank[s][d]; }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D_FAB; d++) K_bank[s][d] *= inv;
        sieve_bank[s] = sieve32_encode(K_bank[s]);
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

    for (int t = 0; t < T - 1; t++) {
        float logits[VOCAB_SIZE], mx = -1e30f;
        const float *ht = h_fin[t];
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v];
            const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * ht[i];
            logits[v] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f, p[VOCAB_SIZE];
        for (int v = 0; v < VOCAB_SIZE; v++) { p[v] = expf(logits[v] - mx); sum += p[v]; }
        int tgt = toks[t + 1];
        float inv_s = 1.0f / sum;
        for (int v = 0; v < VOCAB_SIZE; v++) p[v] *= inv_s;
        total_loss += -logf(p[tgt] + 1e-12f);

        if (do_bwd) {
            float *dht = dh_fin[t];
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float dl = (p[v] - (v == tgt ? 1.0f : 0.0f)) * inv_n;
                gbout[v] += dl;
                float *gev = gE + v * D_MODEL;
                const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gev[i] += dl * ht[i]; dht[i] += dl * ev[i]; }
            }
        }
    }
    return total_loss * inv_n;
}

/* ============================================================================
 * MODEL 1: 3-LAYER ROPE CAUSAL TRANSFORMER (BPE-2048, ~1.355M Params)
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
    float x[N_LAYERS + 1][T_TRAIN][D_MODEL];
    float xn1[N_LAYERS][T_TRAIN][D_MODEL], r1[N_LAYERS][T_TRAIN];
    float Q[N_LAYERS][T_TRAIN][D_MODEL], K[N_LAYERS][T_TRAIN][D_MODEL], V[N_LAYERS][T_TRAIN][D_MODEL];
    float P[N_LAYERS][N_HEADS][T_TRAIN][T_TRAIN], O[N_LAYERS][T_TRAIN][D_MODEL];
    float xm[N_LAYERS][T_TRAIN][D_MODEL], xn2[N_LAYERS][T_TRAIN][D_MODEL], r2[N_LAYERS][T_TRAIN];
    float fh[N_LAYERS][T_TRAIN][FF_FULL];
    float hf[T_TRAIN][D_MODEL], rf[T_TRAIN];
    float dhf[T_TRAIN][D_MODEL], dx[T_TRAIN][D_MODEL], dxn[T_TRAIN][D_MODEL];
    float dQ[T_TRAIN][D_MODEL], dK[T_TRAIN][D_MODEL], dV[T_TRAIN][D_MODEL], dO[T_TRAIN][D_MODEL], dxm[T_TRAIN][D_MODEL];
} TFTrainWork;

typedef struct {
    float K[N_LAYERS][MAX_EVAL_T][D_MODEL];
    float V[N_LAYERS][MAX_EVAL_T][D_MODEL];
} TFKVCache;

static void tflm_init(TFLM *m) {
    int off = 0;
    m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    for (int l = 0; l < N_LAYERS; l++) { m->off_l[l] = off; off += TF_LSZ; }
    m->off_gf = off; off += D_MODEL;
    m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);
    float sc = sqrtf(1.0f / D_MODEL), sf = sqrtf(1.0f / FF_FULL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.15f);
    for (int l = 0; l < N_LAYERS; l++) {
        float *lp = m->pb.p + m->off_l[l];
        for (int i = 0; i < D_MODEL; i++) { lp[TF_G1 + i] = 1.0f; lp[TF_G2 + i] = 1.0f; }
        for (int i = TF_WQ; i < TF_G2; i++) lp[i] = rand_sym(sc);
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
        for (int t = 0; t < T; t++) {
            rms_fwd(w->x[l][t], g1, w->xn1[l][t], &w->r1[l][t]);
            const float *xi = w->xn1[l][t];
            for (int o = 0; o < D_MODEL; o++) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                const float *wqr = Wq + o * D_MODEL, *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xv = xi[i]; sq += wqr[i] * xv; sk += wkr[i] * xv; sv += wvr[i] * xv; }
                w->Q[l][t][o] = sq; w->K[l][t][o] = sk; w->V[l][t][o] = sv;
            }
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
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->x[l][t][o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * w->O[l][t][i];
                w->xm[l][t][o] = s;
            }
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
            for (int f = 0; f < FF_FULL; f++) {
                float s = b1[f]; const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * w->xn2[l][t][i];
                w->fh[l][t][f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xm[l][t][o] + b2[o]; const float *w2r = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) s += w2r[f] * w->fh[l][t][f];
                w->x[l + 1][t][o] = s;
            }
        }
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

        for (int t = 0; t < T; t++) {
            memcpy(w->dxm[t], w->dx[t], D_MODEL * sizeof(float));
            float dff[FF_FULL]; memset(dff, 0, sizeof(dff));
            for (int o = 0; o < D_MODEL; o++) {
                float dval = w->dx[t][o]; gb2[o] += dval;
                float *gw2 = gW2 + o * FF_FULL; const float *w2 = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) { gw2[f] += dval * w->fh[l][t][f]; dff[f] += dval * w2[f]; }
            }
            float dn2[D_MODEL]; memset(dn2, 0, sizeof(dn2));
            for (int f = 0; f < FF_FULL; f++) {
                float dp = dff[f] * (1.0f - w->fh[l][t][f] * w->fh[l][t][f]); gb1[f] += dp;
                float *gw1 = gW1 + f * D_MODEL; const float *w1 = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gw1[i] += dp * w->xn2[l][t][i]; dn2[i] += dp * w1[i]; }
            }
            rms_bwd(w->xm[l][t], g2, w->r2[l][t], dn2, w->dxm[t], gg2);
        }
        memset(w->dO, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dQ, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dK, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dV, 0, (size_t)T * D_MODEL * sizeof(float));
        for (int t = 0; t < T; t++) {
            memcpy(w->dxn[t], w->dxm[t], D_MODEL * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float dval = w->dxm[t][o];
                float *gwo = gWo + o * D_MODEL; const float *wo = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gwo[i] += dval * w->O[l][t][i]; w->dO[t][i] += dval * wo[i]; }
            }
        }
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
            float dn1[D_MODEL]; memset(dn1, 0, sizeof(dn1));
            const float *xi = w->xn1[l][t];
            for (int o = 0; o < D_MODEL; o++) {
                float dq = w->dQ[t][o], dk = w->dK[t][o], dv = w->dV[t][o];
                float *gwq = gWq + o * D_MODEL, *gwk = gWk + o * D_MODEL, *gwv = gWv + o * D_MODEL;
                const float *wq = Wq + o * D_MODEL, *wk = Wk + o * D_MODEL, *wv = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xv = xi[i];
                    gwq[i] += dq * xv; gwk[i] += dk * xv; gwv[i] += dv * xv;
                    dn1[i] += dq * wq[i] + dk * wk[i] + dv * wv[i];
                }
            }
            rms_bwd(w->x[l][t], g1, w->r1[l][t], dn1, w->dxn[t], gg1);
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

static double tf_eval_kv(const TFLM *m, TFKVCache *kv, const uint16_t *toks, int T,
                         const BPEVocab *voc, double *out_bytes, float *last_logits) {
    const float *p = m->pb.p, *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float scale = 1.0f / sqrtf((float)D_HEAD);
    double total_nats = 0.0, total_bytes = 0.0;
    float scores[MAX_EVAL_T];

    for (int t = 0; t < T; t++) {
        float x[D_MODEL], y_tmp[D_MODEL];
        memcpy(x, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));
        for (int l = 0; l < N_LAYERS; l++) {
            const float *lp = p + m->off_l[l];
            const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
            const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *b1 = lp + TF_B1, *W2 = lp + TF_W2, *b2 = lp + TF_B2;
            float xn1[D_MODEL], q[D_MODEL], k[D_MODEL], v[D_MODEL], att_out[D_MODEL];
            rms_fwd(x, g1, xn1, NULL);
            for (int o = 0; o < D_MODEL; o++) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                const float *wqr = Wq + o * D_MODEL, *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xi = xn1[i]; sq += wqr[i] * xi; sk += wkr[i] * xi; sv += wvr[i] * xi; }
                q[o] = sq; k[o] = sk; v[o] = sv;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int d = 0; d < D_HEAD / 2; d++) {
                    float c = rope_cos[t][d], s = rope_sin[t][d];
                    float q0 = q[hs + 2 * d], q1 = q[hs + 2 * d + 1];
                    float k0 = k[hs + 2 * d], k1 = k[hs + 2 * d + 1];
                    q[hs + 2 * d] = q0 * c - q1 * s; q[hs + 2 * d + 1] = q0 * s + q1 * c;
                    k[hs + 2 * d] = k0 * c - k1 * s; k[hs + 2 * d + 1] = k0 * s + k1 * c;
                }
            }
            memcpy(kv->K[l][t], k, D_MODEL * sizeof(float));
            memcpy(kv->V[l][t], v, D_MODEL * sizeof(float));
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; const float *qh = q + hs; float mx = -1e30f;
                for (int j = 0; j <= t; j++) {
                    const float *kj = kv->K[l][j] + hs; float dot = 0.0f;
                    for (int d = 0; d < D_HEAD; d++) dot += qh[d] * kj[d];
                    scores[j] = dot * scale; if (scores[j] > mx) mx = scores[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                float inv = 1.0f / sum; float *oh = att_out + hs; memset(oh, 0, D_HEAD * sizeof(float));
                for (int j = 0; j <= t; j++) {
                    float wj = scores[j] * inv; const float *vj = kv->V[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) oh[d] += wj * vj[d];
                }
            }
            float xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
            for (int o = 0; o < D_MODEL; o++) {
                float s = x[o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * att_out[i];
                xm[o] = s;
            }
            rms_fwd(xm, g2, xn2, NULL);
            for (int f = 0; f < FF_FULL; f++) {
                float s = b1[f]; const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * xn2[i];
                fh[f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = xm[o] + b2[o]; const float *w2r = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) s += w2r[f] * fh[f];
                x[o] = s;
            }
        }
        rms_fwd(x, gf, y_tmp, NULL);
        if (t < T - 1 || last_logits) {
            float logits[VOCAB_SIZE], mx = -1e30f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float s = bout[v]; const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += ev[i] * y_tmp[i];
                logits[v] = s; if (s > mx) mx = s;
            }
            if (last_logits && t == T - 1) memcpy(last_logits, logits, VOCAB_SIZE * sizeof(float));
            if (t < T - 1) {
                float sum = 0.0f;
                for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
                total_nats += -(double)(logits[toks[t + 1]] - mx - logf(sum));
                if (voc) total_bytes += (double)voc->len[toks[t + 1]];
            }
        }
    }
    if (out_bytes) *out_bytes += total_bytes;
    return total_nats;
}

/* ============================================================================
 * MODEL 2: HARBORIA v0.2 (BPE-2048 + 256-Slot Sieve-Indexed Organ B, ~1.361M)
 * ============================================================================ */
typedef struct { int g1, wc, Wk, Wv, Wq, wa, ba, wb, bb, wg, bg, Wo, g2, W1, b1, W2, b2, ff_dim; } HDLayerOff;
typedef struct { int gn, Wfk, Wfv, Wfq, wfg, bfg, Wfo; } FabOff;
typedef struct {
    ParamBuf pb;
    float lambda_w;
    int off_E, off_gf, off_bout;
    HDLayerOff L[N_LAYERS];
    FabOff F;
} HarboriaLM;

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

    /* Sparse Top-8 Sieve Organ B training buffers (compact!) */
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
    int off = 0;
    m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    off = alloc_hd_layer(&m->L[0], off, FF_FULL);
    off = alloc_hd_layer(&m->L[1], off, FF_FAB);
    m->F.gn  = off; off += D_MODEL;
    m->F.Wfk = off; off += D_FAB * D_MODEL; m->F.Wfv = off; off += D_FAB * D_MODEL; m->F.Wfq = off; off += D_FAB * D_MODEL;
    m->F.wfg = off; off += D_MODEL; m->F.bfg = off; off += 1; m->F.Wfo = off; off += D_MODEL * D_FAB;
    off = alloc_hd_layer(&m->L[2], off, FF_FULL);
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
        for (int h = 0; h < N_HEADS; h++) m->pb.p[lo->ba + h] = (h < 2) ? 2.8f : ((h < 4) ? 1.5f : 0.4f);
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
        const float *wa = p + lo->wa, *ba = p + lo->ba;
        const float *wb = p + lo->wb, *bb = p + lo->bb;
        const float *wg = p + lo->wg, *bg = p + lo->bg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
        const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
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
            for (int o = 0; o < D_MODEL; o++) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xv = xi[i]; sk += wkr[i] * xv; sv += wvr[i] * xv; sq += wqr[i] * xv; }
                kraw[o] = sk; w->vv[l][t][o] = sv; w->qq[l][t][o] = sq;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float rkh = sqrtf(n2); w->rk[l][t][h] = rkh; float inv_rk = 1.0f / rkh;
                for (int d = 0; d < D_HEAD; d++) w->kh[l][t][hs + d] = kraw[hs + d] * inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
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
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xin[l][t][o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * w->hy[l][t][i];
                w->xm[l][t][o] = s;
            }
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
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
        }

        if (l == 0) {
            memcpy(w->xin[1], w->xout[0], (size_t)T * D_MODEL * sizeof(float));
        } else if (l == 1) {
            /* 256-Slot Sieve-Indexed Top-8 Sparse Organ B */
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

                /* Sparse Read over Top-8 Sieve slots */
                sieve_topk8(w->fqh[t], w->r_idx[t]);
                float rq_s[K_ACTIVE], mxr = -1e30f, sumr = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k];
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[s][d] * w->fqh[t][d];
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

                /* Sparse Superseding Write over Top-8 Sieve slots */
                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fnt[i];
                w->fg[t] = sigmoidf_s(zg);
                landauer_sum += w->fg[t];

                sieve_topk8(w->fkh[t], w->w_idx[t]);
                float wk_s[K_ACTIVE], mxw = -1e30f, sumw = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->w_idx[t][k];
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[s][d] * w->fkh[t][d];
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
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
        const float *wa = p + lo->wa, *wb = p + lo->wb, *wg = p + lo->wg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2, *W1 = p + lo->W1, *W2 = p + lo->W2;
        float *gg1 = g_out + lo->g1, *gwc = g_out + lo->wc;
        float *gWk = g_out + lo->Wk, *gWv = g_out + lo->Wv, *gWq = g_out + lo->Wq;
        float *gwa = g_out + lo->wa, *gba = g_out + lo->ba;
        float *gwb = g_out + lo->wb, *gbb = g_out + lo->bb;
        float *gwg = g_out + lo->wg, *gbg = g_out + lo->bg;
        float *gWo = g_out + lo->Wo, *gg2 = g_out + lo->g2;
        float *gW1 = g_out + lo->W1, *gb1 = g_out + lo->b1, *gW2 = g_out + lo->W2, *gb2 = g_out + lo->b2;
        int ffd = lo->ff_dim;

        memset(w->dhy, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxc, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(w->dxn1, 0, (size_t)T * D_MODEL * sizeof(float));

        for (int t = 0; t < T; t++) {
            memcpy(w->dxm[t], w->dx[t], D_MODEL * sizeof(float));
            float dff[FF_FULL]; memset(dff, 0, (size_t)ffd * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float dval = w->dx[t][o]; gb2[o] += dval;
                float *gw2 = gW2 + o * ffd; const float *w2 = W2 + o * ffd;
                for (int f = 0; f < ffd; f++) { gw2[f] += dval * w->fh[l][t][f]; dff[f] += dval * w2[f]; }
            }
            float dn2[D_MODEL]; memset(dn2, 0, sizeof(dn2));
            for (int f = 0; f < ffd; f++) {
                float dp = dff[f] * (1.0f - w->fh[l][t][f] * w->fh[l][t][f]); gb1[f] += dp;
                float *gw1 = gW1 + f * D_MODEL; const float *w1 = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gw1[i] += dp * w->xn2[l][t][i]; dn2[i] += dp * w1[i]; }
            }
            rms_bwd(w->xm[l][t], g2, w->r2[l][t], dn2, w->dxm[t], gg2);
            memcpy(w->dxin[t], w->dxm[t], D_MODEL * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float dval = w->dxm[t][o];
                float *gwo = gWo + o * D_MODEL; const float *wo = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gwo[i] += dval * w->hy[l][t][i]; w->dhy[t][i] += dval * wo[i]; }
            }
        }

        float G[N_HEADS][D_HEAD][D_HEAD]; memset(G, 0, sizeof(G));
        for (int t = T - 1; t >= 0; t--) {
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; float dq[D_HEAD]; memset(dq, 0, sizeof(dq));
                for (int i = 0; i < D_HEAD; i++) {
                    float dyi = w->dhy[t][hs + i];
                    for (int j = 0; j < D_HEAD; j++) { G[h][i][j] += dyi * w->qq[l][t][hs + j]; dq[j] += w->S[l][t + 1][h][i][j] * dyi; }
                }
                float alt = w->al[l][t][h], bet = w->be[l][t][h], gat = w->ga[l][t][h];
                float gm[D_HEAD], gp[D_HEAD], gv[D_HEAD], gkh[D_HEAD];
                for (int i = 0; i < D_HEAD; i++) {
                    float sm = 0.0f; for (int j = 0; j < D_HEAD; j++) sm += G[h][i][j] * w->kh[l][t][hs + j];
                    gm[i] = sm;
                }
                float gm_v = 0.0f, gm_p = 0.0f;
                for (int i = 0; i < D_HEAD; i++) {
                    gm_v += gm[i] * w->vv[l][t][hs + i]; gm_p += gm[i] * w->pt[l][t][hs + i];
                    gv[i] = gat * gm[i]; gp[i] = -alt * bet * gm[i];
                }
                float G_S = 0.0f;
                for (int i = 0; i < D_HEAD; i++) for (int j = 0; j < D_HEAD; j++) G_S += G[h][i][j] * w->S[l][t][h][i][j];
                float gal = G_S - bet * gm_p, gbe = -alt * gm_p, gga = gm_v;
                for (int j = 0; j < D_HEAD; j++) {
                    float sk = 0.0f; for (int i = 0; i < D_HEAD; i++) sk += G[h][i][j] * w->mt[l][t][hs + i] + w->S[l][t][h][i][j] * gp[i];
                    gkh[j] = sk;
                }
                for (int i = 0; i < D_HEAD; i++) for (int j = 0; j < D_HEAD; j++) G[h][i][j] = alt * G[h][i][j] + gp[i] * w->kh[l][t][hs + j];
                float dot_kh = 0.0f; for (int d = 0; d < D_HEAD; d++) dot_kh += w->kh[l][t][hs + d] * gkh[d];
                float inv_r = 1.0f / w->rk[l][t][h]; const float *xi = w->xc[l][t];
                for (int d = 0; d < D_HEAD; d++) {
                    int o = hs + d;
                    float gkr = (gkh[d] - dot_kh * w->kh[l][t][o]) * inv_r, gvd = gv[d], dqd = dq[d];
                    float *gwkr = gWk + o * D_MODEL, *gwvr = gWv + o * D_MODEL, *gwqr = gWq + o * D_MODEL;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xv = xi[i]; gwkr[i] += gkr * xv; gwvr[i] += gvd * xv; gwqr[i] += dqd * xv;
                        w->dxc[t][i] += gkr * wkr[i] + gvd * wvr[i] + dqd * wqr[i];
                    }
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
            /* Sparse Top-8 Sieve Organ B Backward */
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
                for (int o = 0; o < D_MODEL; o++) {
                    float dval = w->dxin[t][o];
                    float *gwfor = gWfo + o * D_FAB; const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) { gwfor[d] += dval * w->fy[t][d]; dyf[d] += dval * wfor[d]; }
                }
                float dr[K_ACTIVE];
                for (int k = 0; k < K_ACTIVE; k++) {
                    int s = w->r_idx[t][k];
                    float sdr = 0.0f;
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
                rms_bwd(w->xout[1][t], gn, w->fr[t], dfn, w->dx[t], ggn);
            }
        } else if (l == 1) {
            memcpy(w->dx, w->dxin, (size_t)T * D_MODEL * sizeof(float));
        } else {
            float *gE = g_out + m->off_E;
            for (int t = 0; t < T; t++) {
                float *ge = gE + toks[t] * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) ge[i] += w->dxin[t][i];
            }
        }
    }
    return inc_land ? (ce_loss + landauer_pen) : ce_loss;
}

static double hlm_eval_o1(const HarboriaLM *m, const uint16_t *toks, int T,
                          const BPEVocab *voc, int ablate_organ_b,
                          const HLMStateO1 *init_st, HLMStateO1 *out_st,
                          double *out_bytes, double *wg_sum, float *last_logits) {
    const float *p = m->pb.p, *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;
    HLMStateO1 st;
    if (init_st) memcpy(&st, init_st, sizeof(st));
    else memset(&st, 0, sizeof(st));

    double total_nats = 0.0, total_bytes = 0.0;
    for (int t = 0; t < T; t++) {
        float x[D_MODEL], y_tmp[D_MODEL];
        memcpy(x, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));
        for (int l = 0; l < N_LAYERS; l++) {
            const HDLayerOff *lo = &m->L[l];
            const float *g1 = p + lo->g1, *wc = p + lo->wc;
            const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
            const float *wa = p + lo->wa, *ba = p + lo->ba;
            const float *wb = p + lo->wb, *bb = p + lo->bb;
            const float *wg = p + lo->wg, *bg = p + lo->bg;
            const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
            const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
            int ffd = lo->ff_dim;

            float xn1[D_MODEL], xc[D_MODEL];
            rms_fwd(x, g1, xn1, NULL);
            for (int i = 0; i < D_MODEL; i++)
                xc[i] = wc[i] * xn1[i] + wc[D_MODEL + i] * st.conv[l][0][i] + wc[2 * D_MODEL + i] * st.conv[l][1][i];
            memcpy(st.conv[l][1], st.conv[l][0], D_MODEL * sizeof(float));
            memcpy(st.conv[l][0], xn1, D_MODEL * sizeof(float));

            float kraw[D_MODEL], vv[D_MODEL], qq[D_MODEL], hy[D_MODEL];
            for (int o = 0; o < D_MODEL; o++) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xi = xc[i]; sk += wkr[i] * xi; sv += wvr[i] * xi; sq += wqr[i] * xi; }
                kraw[o] = sk; vv[o] = sv; qq[o] = sq;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD; float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float inv_rk = 1.0f / sqrtf(n2), kh[D_HEAD];
                for (int d = 0; d < D_HEAD; d++) kh[d] = kraw[hs + d] * inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xi = xc[i]; za += war[i] * xi; zb += wbr[i] * xi; zg += wgr[i] * xi; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                for (int i = 0; i < D_HEAD; i++) {
                    float *Srow = st.S[l][h][i]; float sp = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kh[j];
                    float mti = gat * vv[hs + i] - alt * bet * sp, sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) { float nv = alt * Srow[j] + mti * kh[j]; Srow[j] = nv; sy += nv * qq[hs + j]; }
                    hy[hs + i] = sy;
                }
            }
            float xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
            for (int o = 0; o < D_MODEL; o++) {
                float s = x[o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * hy[i];
                xm[o] = s;
            }
            rms_fwd(xm, g2, xn2, NULL);
            for (int f = 0; f < ffd; f++) {
                float s = b1[f]; const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * xn2[i];
                fh[f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = xm[o] + b2[o]; const float *w2r = W2 + o * ffd;
                for (int f = 0; f < ffd; f++) s += w2r[f] * fh[f];
                x[o] = s;
            }

            if (l == 1 && !ablate_organ_b) {
                const float *gn = p + m->F.gn;
                const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
                float fn[D_MODEL], qraw[D_FAB], kraw_f[D_FAB], fvf[D_FAB], nq = eps_k, nk = eps_k;
                rms_fwd(x, gn, fn, NULL);
                for (int d = 0; d < D_FAB; d++) {
                    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                    const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xi = fn[i]; sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi; }
                    qraw[d] = sq; kraw_f[d] = sk; fvf[d] = sv; nq += sq * sq; nk += sk * sk;
                }
                float irq = 1.0f / sqrtf(nq), irk = 1.0f / sqrtf(nk), fqh[D_FAB], fkh[D_FAB];
                for (int d = 0; d < D_FAB; d++) { fqh[d] = qraw[d] * irq; fkh[d] = kraw_f[d] * irk; }

                int r_idx[K_ACTIVE], w_idx[K_ACTIVE];
                sieve_topk8(fqh, r_idx);
                float rw[K_ACTIVE], mxr = -1e30f, sumr = 0.0f, fy[D_FAB];
                for (int k = 0; k < K_ACTIVE; k++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[r_idx[k]][d] * fqh[d];
                    rw[k] = beta_addr * dot; if (rw[k] > mxr) mxr = rw[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { rw[k] = expf(rw[k] - mxr); sumr += rw[k]; }
                for (int k = 0; k < K_ACTIVE; k++) rw[k] /= sumr;
                for (int d = 0; d < D_FAB; d++) {
                    float sy = 0.0f; for (int k = 0; k < K_ACTIVE; k++) sy += rw[k] * st.FV[r_idx[k]][d];
                    fy[d] = sy;
                }
                for (int o = 0; o < D_MODEL; o++) {
                    const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) x[o] += wfor[d] * fy[d];
                }

                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fn[i];
                float gt = sigmoidf_s(zg);
                if (wg_sum) *wg_sum += gt;
                sieve_topk8(fkh, w_idx);
                float ww[K_ACTIVE], mxw = -1e30f, sumw = 0.0f;
                for (int k = 0; k < K_ACTIVE; k++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += K_bank[w_idx[k]][d] * fkh[d];
                    ww[k] = beta_addr * dot; if (ww[k] > mxw) mxw = ww[k];
                }
                for (int k = 0; k < K_ACTIVE; k++) { ww[k] = expf(ww[k] - mxw); sumw += ww[k]; }
                for (int k = 0; k < K_ACTIVE; k++) {
                    ww[k] /= sumw;
                    float a = gt * ww[k], om = 1.0f - a;
                    int s = w_idx[k];
                    for (int d = 0; d < D_FAB; d++) st.FV[s][d] = om * st.FV[s][d] + a * fvf[d];
                }
            }
        }
        rms_fwd(x, gf, y_tmp, NULL);
        if (t < T - 1 || last_logits) {
            float logits[VOCAB_SIZE], mx = -1e30f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float s = bout[v]; const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += ev[i] * y_tmp[i];
                logits[v] = s; if (s > mx) mx = s;
            }
            if (last_logits && t == T - 1) memcpy(last_logits, logits, VOCAB_SIZE * sizeof(float));
            if (t < T - 1) {
                float sum = 0.0f;
                for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
                total_nats += -(double)(logits[toks[t + 1]] - mx - logf(sum));
                if (voc) total_bytes += (double)voc->len[toks[t + 1]];
            }
        }
    }
    if (out_st) memcpy(out_st, &st, sizeof(st));
    if (out_bytes) *out_bytes += total_bytes;
    return total_nats;
}

static int sample_topk_temp(const float logits[VOCAB_SIZE], int top_k, float temp) {
    int idx[VOCAB_SIZE]; for (int i = 0; i < VOCAB_SIZE; i++) idx[i] = i;
    for (int i = 0; i < top_k; i++) {
        int best = i;
        for (int j = i + 1; j < VOCAB_SIZE; j++) if (logits[idx[j]] > logits[idx[best]]) best = j;
        int tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
    }
    float probs[64], mx = logits[idx[0]] / temp, sum = 0.0f;
    for (int i = 0; i < top_k; i++) { probs[i] = expf((logits[idx[i]] / temp) - mx); sum += probs[i]; }
    float r = rand_u() * sum, acc = 0.0f;
    for (int i = 0; i < top_k; i++) { acc += probs[i]; if (acc >= r) return idx[i]; }
    return idx[0];
}

static float verify_tf_grad(TFLM *m, const BPECorpus *c) {
    TFTrainWork *w = (TFTrainWork *)calloc(1, sizeof(TFTrainWork));
    pb_zero_g(&m->pb); tflm_fwd_bwd(m, m->pb.g, w, c->toks, 16, 1);
    float mx = 0.0f; const float h = 1e-3f;
    for (int k = 0; k < 20; k++) {
        int idx = (int)(xorshift64() % (uint64_t)m->pb.n); float orig = m->pb.p[idx];
        m->pb.p[idx] = orig + h; float lp = tflm_fwd_bwd(m, NULL, w, c->toks, 16, 0);
        m->pb.p[idx] = orig - h; float lm = tflm_fwd_bwd(m, NULL, w, c->toks, 16, 0);
        m->pb.p[idx] = orig;
        float num = (lp - lm) / (2.0f * h), ana = m->pb.g[idx];
        float err = fabsf(num - ana) / (1.0f + fabsf(num) + fabsf(ana));
        if (err > mx) mx = err;
    }
    pb_zero_g(&m->pb); free(w); return mx;
}

static float verify_hlm_grad(HarboriaLM *m, const BPECorpus *c) {
    HLMWork *w = (HLMWork *)calloc(1, sizeof(HLMWork));
    m->lambda_w = LAMBDA_MAX; pb_zero_g(&m->pb); hlm_fwd_bwd(m, m->pb.g, w, c->toks, 16, 1, 1);
    float mx = 0.0f; const float h = 1e-3f;
    for (int k = 0; k < 20; k++) {
        int idx = (int)(xorshift64() % (uint64_t)m->pb.n); float orig = m->pb.p[idx];
        m->pb.p[idx] = orig + h; float lp = hlm_fwd_bwd(m, NULL, w, c->toks, 16, 0, 1);
        m->pb.p[idx] = orig - h; float lm = hlm_fwd_bwd(m, NULL, w, c->toks, 16, 0, 1);
        m->pb.p[idx] = orig;
        float num = (lp - lm) / (2.0f * h), ana = m->pb.g[idx];
        float err = fabsf(num - ana) / (1.0f + fabsf(num) + fabsf(ana));
        if (err > mx) mx = err;
    }
    pb_zero_g(&m->pb); m->lambda_w = 0.0f; free(w); return mx;
}

static void print_bpe_tokens(const BPEVocab *voc, const uint16_t *toks, int n) {
    for (int i = 0; i < n; i++) {
        const uint8_t *s = voc->str[toks[i]];
        for (int j = 0; j < voc->len[toks[i]]; j++) {
            uint8_t c = s[j];
            if (c == '\n') printf("\\n");
            else if (c >= 32 && c < 127) putchar(c);
            else putchar('.');
        }
    }
}

int main(void) {
    init_tables();
    BPEVocab voc = load_bpe_vocab("corpus/bpe_vocab.bin");
    BPECorpus tr = load_bpe_corpus("corpus/train_bpe.bin");
    BPECorpus va = load_bpe_corpus("corpus/val_bpe.bin");

    printf("=== Harboria Labs: Harboria v0.2 (BPE-2048 + 256-Slot Sieve Organ B) ===\n");
    printf("Train: %zu tokens | Val: %zu tokens | T_train=%d | Steps=%d x BS=%d\n",
           tr.len, va.len, T_TRAIN, TRAIN_STEPS, BATCH_SIZE);

    TFLM tf; tflm_init(&tf);
    HarboriaLM hm; hlm_init(&hm);
    float g_tf = verify_tf_grad(&tf, &tr);
    float g_hm = verify_hlm_grad(&hm, &tr);
    printf("Params: RoPE-TF=%d (gErr=%.1e) | Harboria-v0.2=%d (gErr=%.1e) | O(1) State=%.1f KB\n",
           tf.pb.n, g_tf, hm.pb.n, g_hm, (double)sizeof(HLMStateO1) / 1024.0);

    TFTrainWork *tf_ws[BATCH_SIZE]; HLMWork *hm_ws[BATCH_SIZE];
    float *tf_gthr[BATCH_SIZE], *hm_gthr[BATCH_SIZE];
    for (int b = 0; b < BATCH_SIZE; b++) {
        tf_ws[b] = (TFTrainWork *)calloc(1, sizeof(TFTrainWork));
        hm_ws[b] = (HLMWork *)calloc(1, sizeof(HLMWork));
        tf_gthr[b] = (float *)calloc((size_t)tf.pb.n, sizeof(float));
        hm_gthr[b] = (float *)calloc((size_t)hm.pb.n, sizeof(float));
    }
    TFKVCache *kv = (TFKVCache *)calloc(1, sizeof(TFKVCache));
    size_t offsets[BATCH_SIZE];

    /* Train Model 1: BPE-2048 RoPE Transformer */
    printf("\n=== 1. Training BPE-2048 RoPE Causal Transformer (%d params) ===\n", tf.pb.n);
    double t0 = now_sec();
    for (int step = 1; step <= TRAIN_STEPS; step++) {
        for (int b = 0; b < BATCH_SIZE; b++) offsets[b] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));
        #pragma omp parallel for num_threads(BATCH_SIZE) schedule(static)
        for (int b = 0; b < BATCH_SIZE; b++) {
            memset(tf_gthr[b], 0, (size_t)tf.pb.n * sizeof(float));
            tflm_fwd_bwd(&tf, tf_gthr[b], tf_ws[b], tr.toks + offsets[b], T_TRAIN, 1);
        }
        pb_zero_g(&tf.pb);
        for (int b = 0; b < BATCH_SIZE; b++) for (int i = 0; i < tf.pb.n; i++) tf.pb.g[i] += tf_gthr[b][i];
        float prog = (float)step / (float)TRAIN_STEPS;
        float lr = 2.5e-3f * (step < 25 ? ((float)step / 25.0f) : (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog))));
        pb_adamw(&tf.pb, lr, 1.0f / BATCH_SIZE, 0.01f);
        if (step % LOG_EVERY == 0) {
            double nats = 0.0, bytes = 0.0; size_t st = (va.len - 257) / 12;
            for (int i = 0; i < 12; i++) nats += tf_eval_kv(&tf, kv, va.toks + (size_t)i * st, 256, &voc, &bytes, NULL);
            printf("   Step %3d Val (T=256) | TrueBPB=%5.3f | TokPPL=%6.2f\n",
                   step, nats / (bytes * log(2.0)), exp(nats / (12.0 * 255.0)));
            fflush(stdout);
        }
    }
    printf("   [Train time: %.1fs]\n", now_sec() - t0);

    /* Train Model 2: Harboria v0.2 */
    printf("\n=== 2. Training Harboria v0.2 (%d params, 256-slot Sieve Organ B) ===\n", hm.pb.n);
    t0 = now_sec();
    for (int step = 1; step <= TRAIN_STEPS; step++) {
        if (step <= 60) hm.lambda_w = 0.0f;
        else if (step <= 140) hm.lambda_w = LAMBDA_MAX * ((float)(step - 60) / 80.0f);
        else hm.lambda_w = LAMBDA_MAX;

        for (int b = 0; b < BATCH_SIZE; b++) offsets[b] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));
        #pragma omp parallel for num_threads(BATCH_SIZE) schedule(static)
        for (int b = 0; b < BATCH_SIZE; b++) {
            memset(hm_gthr[b], 0, (size_t)hm.pb.n * sizeof(float));
            hlm_fwd_bwd(&hm, hm_gthr[b], hm_ws[b], tr.toks + offsets[b], T_TRAIN, 1, 1);
        }
        pb_zero_g(&hm.pb);
        for (int b = 0; b < BATCH_SIZE; b++) for (int i = 0; i < hm.pb.n; i++) hm.pb.g[i] += hm_gthr[b][i];
        float prog = (float)step / (float)TRAIN_STEPS;
        float lr = 2.5e-3f * (step < 25 ? ((float)step / 25.0f) : (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog))));
        pb_adamw(&hm.pb, lr, 1.0f / BATCH_SIZE, 0.01f);
        if (step % LOG_EVERY == 0) {
            double nats = 0.0, bytes = 0.0, wg = 0.0; size_t st = (va.len - 257) / 12;
            for (int i = 0; i < 12; i++) nats += hlm_eval_o1(&hm, va.toks + (size_t)i * st, 256, &voc, 0, NULL, NULL, &bytes, &wg, NULL);
            printf("   Step %3d Val (T=256) | TrueBPB=%5.3f | TokPPL=%6.2f | avgWrite=%.3f\n",
                   step, nats / (bytes * log(2.0)), exp(nats / (12.0 * 255.0)), wg / (12.0 * 256.0));
            fflush(stdout);
        }
    }
    printf("   [Train time: %.1fs]\n", now_sec() - t0);

    /* Final Extrapolation + Organ-B Ablation Eval (T = 256, 512, 1024, 2048 BPE tokens) */
    printf("\n=== 3. Final Unseen Paper Extrapolation & Organ-B Ablation ===\n");
    const int Ts[] = { 256, 512, 1024, 2048 };
    const int NW[] = {  16,  12,    8,    6 };
    for (int ti = 0; ti < 4; ti++) {
        int T = Ts[ti], nw = NW[ti];
        size_t stride = (va.len - (size_t)T - 1) / (size_t)nw;

        double n_tf = 0.0, b_tf = 0.0; t0 = now_sec();
        for (int i = 0; i < nw; i++) n_tf += tf_eval_kv(&tf, kv, va.toks + (size_t)i * stride, T, &voc, &b_tf, NULL);
        double us_tf = ((now_sec() - t0) * 1e6) / ((double)nw * T);
        size_t kv_bytes = (size_t)2 * N_LAYERS * (size_t)T * D_MODEL * sizeof(float);

        double n_hm = 0.0, b_hm = 0.0, wg = 0.0; t0 = now_sec();
        for (int i = 0; i < nw; i++) n_hm += hlm_eval_o1(&hm, va.toks + (size_t)i * stride, T, &voc, 0, NULL, NULL, &b_hm, &wg, NULL);
        double us_hm = ((now_sec() - t0) * 1e6) / ((double)nw * T);

        double n_ab = 0.0, b_ab = 0.0;
        for (int i = 0; i < nw; i++) n_ab += hlm_eval_o1(&hm, va.toks + (size_t)i * stride, T, &voc, 1, NULL, NULL, &b_ab, NULL, NULL);

        printf("--- T = %4d BPE tokens (~%.0f B, %dx train) ---\n", T, b_hm / nw, T / T_TRAIN);
        printf("  RoPE Transformer (KV)     | TrueBPB=%5.3f | TokPPL=%6.2f | %6.1f us/tok | State=%7zu B (O(L))\n",
               n_tf / (b_tf * log(2.0)), exp(n_tf / ((double)nw * (T - 1))), us_tf, kv_bytes);
        printf("  Harboria v0.2 (Full O(1)) | TrueBPB=%5.3f | TokPPL=%6.2f | %6.1f us/tok | State=%7zu B (O(1)) | avgW=%.3f\n",
               n_hm / (b_hm * log(2.0)), exp(n_hm / ((double)nw * (T - 1))), us_hm, sizeof(HLMStateO1), wg / ((double)nw * T));
        printf("  Harboria v0.2 (No OrganB) | TrueBPB=%5.3f | Organ-B Delta: %+.3f BPB\n\n",
               n_ab / (b_ab * log(2.0)), (n_hm - n_ab) / (b_hm * log(2.0)));
    }

    /* Cross-Session .hmem Reload (1024 -> 1024 BPE tokens ~ 2.7 KB -> 2.7 KB) */
    double n_cold = 0.0, b_cold = 0.0, n_warm = 0.0, b_warm = 0.0;
    size_t st2k = (va.len - 2049) / 8;
    for (int i = 0; i < 8; i++) {
        const uint16_t *doc = va.toks + (size_t)i * st2k;
        HLMStateO1 st1;
        hlm_eval_o1(&hm, doc, 1024, &voc, 0, NULL, &st1, NULL, NULL, NULL);
        n_cold += hlm_eval_o1(&hm, doc + 1024, 1024, &voc, 0, NULL, NULL, &b_cold, NULL, NULL);
        n_warm += hlm_eval_o1(&hm, doc + 1024, 1024, &voc, 0, &st1, NULL, &b_warm, NULL, NULL);
    }
    printf("--- Cross-Session .hmem (1024 -> 1024 BPE tokens, State=%zu B) ---\n", sizeof(HLMStateO1));
    printf("  Session 2 Cold: TrueBPB=%5.3f | Session 2 Warm (.hmem): TrueBPB=%5.3f (%+.3f BPB)\n",
           n_cold / (b_cold * log(2.0)), n_warm / (b_warm * log(2.0)), (n_warm - n_cold) / (b_warm * log(2.0)));

    /* Real English Prose Generation (64 BPE tokens ~ 165 bytes) */
    uint16_t gen_tf[128], gen_hm[128];
    memcpy(gen_tf, va.toks + 1000, 32 * sizeof(uint16_t));
    memcpy(gen_hm, va.toks + 1000, 32 * sizeof(uint16_t));
    for (int i = 0; i < 64; i++) {
        float l_tf[VOCAB_SIZE], l_hm[VOCAB_SIZE];
        tf_eval_kv(&tf, kv, gen_tf, 32 + i, NULL, NULL, l_tf);
        gen_tf[32 + i] = (uint16_t)sample_topk_temp(l_tf, 20, 0.70f);
        hlm_eval_o1(&hm, gen_hm, 32 + i, NULL, 0, NULL, NULL, NULL, NULL, l_hm);
        gen_hm[32 + i] = (uint16_t)sample_topk_temp(l_hm, 20, 0.70f);
    }
    printf("\n--- Unseen Paper Prompt (32 BPE tokens) ---\n  \"");
    print_bpe_tokens(&voc, gen_tf, 32); printf("\"\n");
    printf("--- 1. RoPE Transformer BPE-2048 (64 tokens) ---\n  \"");
    print_bpe_tokens(&voc, gen_tf + 32, 64); printf("\"\n");
    printf("--- 2. Harboria v0.2 BPE-2048    (64 tokens) ---\n  \"");
    print_bpe_tokens(&voc, gen_hm + 32, 64); printf("\"\n");

    save_checkpoint("checkpoints/tf_v02_bpe.bin", &tf.pb);
    save_checkpoint("checkpoints/harboria_v02_bpe.bin", &hm.pb);

    for (int b = 0; b < BATCH_SIZE; b++) { free(tf_ws[b]); free(hm_ws[b]); free(tf_gthr[b]); free(hm_gthr[b]); }
    free(kv); pb_free(&tf.pb); pb_free(&hm.pb);
    free(tr.toks); free(va.toks); free_bpe_vocab(&voc);
    return 0;
}
