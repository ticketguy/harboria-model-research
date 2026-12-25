#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Harboria v0.1 (~1.01M Params) vs. RoPE Causal Transformer (~1.01M Params)
 * Trained & benchmarked on real workspace papers & design docs (byte-level, VOCAB=256).
 *
 * Key architecture features:
 *   - Model 1: 3-Layer RoPE Causal Transformer (D=192, H=6, d_head=32, FF=448, RMSNorm, tied head)
 *   - Model 2: Harboria v0.1 (3-Layer Householder-Delta Core + Walsh-Hadamard Superseding Organ B)
 *              with true O(1) rolling-state inference (80.5 KB fixed state) & Landauer sparsity.
 *
 * Compile: gcc -O3 -march=native -fopenmp -std=c11 -Wall -Wextra harboria_v01_real_1m.c -lm -o harboria_v01_real_1m
 * Run:     ./harboria_v01_real_1m
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define VOCAB_SIZE  256
#define D_MODEL     192
#define N_LAYERS    3
#define N_HEADS     6
#define D_HEAD      (D_MODEL / N_HEADS) /* 32 */
#define FF_FULL     448
#define FF_FAB      368     /* Adjusted Layer-1 FFN in Harboria v0.1 to match ~1.01M params */
#define M_SLOTS     32      /* Canonical 32x32 Walsh-Hadamard Organ B slots */
#define D_FAB       32

#define T_TRAIN     128
#define MAX_T       512
#define TRAIN_STEPS 400
#define LOG_EVERY   100
#define BATCH_SIZE  4
#define LAMBDA_MAX  0.005f  /* Gentle Landauer write-energy penalty after warmup */

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static inline float rand_u(void) { return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f); }
static inline float rand_sym(float s) { return (2.0f * rand_u() - 1.0f) * s; }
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
 * CORPUS LOADER
 * ============================================================================ */
typedef struct {
    uint8_t *data;
    size_t len;
} Corpus;

static Corpus load_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read %s\n", path); exit(1);
    }
    fclose(f);
    return (Corpus){ buf, (size_t)sz };
}

/* ============================================================================
 * PARAMETER BUFFER & ADAMW
 * ============================================================================ */
typedef struct {
    int n;
    float *p, *g, *m, *v;
    int step;
} ParamBuf;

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
    for (int i = 0; i < pb->n; i++) {
        pb->g[i] *= inv_scale;
        g2 += (double)pb->g[i] * (double)pb->g[i];
    }
    float gn = (float)sqrt(g2);
    float clip = (gn > 1.5f) ? (1.5f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step);
    float bc2 = 1.0f - powf(b2, (float)pb->step);
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        float upd = (pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps);
        pb->p[i] = pb->p[i] * (1.0f - lr * wd) - lr * upd;
    }
}

static void save_checkpoint(const char *path, const ParamBuf *pb) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&pb->n, sizeof(int), 1, f);
    fwrite(pb->p, sizeof(float), (size_t)pb->n, f);
    fwrite(&pb->step, sizeof(int), 1, f);
    fwrite(pb->m, sizeof(float), (size_t)pb->n, f);
    fwrite(pb->v, sizeof(float), (size_t)pb->n, f);
    fclose(f);
}

static int load_checkpoint(const char *path, ParamBuf *pb) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1 || n != pb->n) { fclose(f); return 0; }
    if (fread(pb->p, sizeof(float), (size_t)n, f) != (size_t)n) { fclose(f); return 0; }
    /* Optional AdamW state if present */
    if (fread(&pb->step, sizeof(int), 1, f) == 1) {
        if (fread(pb->m, sizeof(float), (size_t)n, f) != (size_t)n ||
            fread(pb->v, sizeof(float), (size_t)n, f) != (size_t)n) {
            pb->step = 0;
            memset(pb->m, 0, (size_t)n * sizeof(float));
            memset(pb->v, sizeof(float), (size_t)n * sizeof(float));
        }
    }
    fclose(f);
    return 1;
}

/* ============================================================================
 * TABLES: ROPE COS/SIN & 32x32 WALSH-HADAMARD BASIS
 * ============================================================================ */
static float rope_cos[MAX_T][D_HEAD / 2];
static float rope_sin[MAX_T][D_HEAD / 2];
static float H32[M_SLOTS][D_FAB];

static void init_tables(void) {
    for (int t = 0; t < MAX_T; t++) {
        for (int k = 0; k < D_HEAD / 2; k++) {
            float freq = powf(10000.0f, -(float)(2 * k) / (float)D_HEAD);
            float ang = (float)t * freq;
            rope_cos[t][k] = cosf(ang);
            rope_sin[t][k] = sinf(ang);
        }
    }
    const float inv_sq = 1.0f / sqrtf((float)D_FAB);
    for (int s = 0; s < M_SLOTS; s++) {
        for (int d = 0; d < D_FAB; d++) {
            int pop = __builtin_popcount((unsigned)(s & d));
            H32[s][d] = (pop & 1) ? -inv_sq : inv_sq;
        }
    }
}

static inline void rms_fwd(const float x[D_MODEL], const float g[D_MODEL], float y[D_MODEL], float *r_out) {
    float s2 = 1e-5f;
    for (int i = 0; i < D_MODEL; i++) s2 += x[i] * x[i] * (1.0f / D_MODEL);
    float r = sqrtf(s2); *r_out = r;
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
                          const float h_fin[][D_MODEL], const uint8_t *toks, int T,
                          int do_bwd, float dh_fin[][D_MODEL], int *preds) {
    float total_loss = 0.0f;
    int n_pred = (T > 1) ? (T - 1) : 1;
    if (do_bwd) memset(dh_fin, 0, (size_t)T * D_MODEL * sizeof(float));
    float inv_n = 1.0f / (float)n_pred;

    for (int t = 0; t < T; t++) {
        float logits[VOCAB_SIZE], mx = -1e30f;
        int best = 0;
        const float *ht = h_fin[t];
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v];
            const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * ht[i];
            logits[v] = s;
            if (s > mx) { mx = s; best = v; }
        }
        if (preds) preds[t] = best;
        if (t >= T - 1) continue;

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
                for (int i = 0; i < D_MODEL; i++) {
                    gev[i] += dl * ht[i];
                    dht[i] += dl * ev[i];
                }
            }
        }
    }
    return total_loss * inv_n;
}

/* ============================================================================
 * MODEL 1: 3-LAYER ROPE CAUSAL TRANSFORMER (~1.01M Params)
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

typedef struct {
    ParamBuf pb;
    int off_E, off_l[N_LAYERS], off_gf, off_bout;
} TFLM;

typedef struct {
    float x[N_LAYERS + 1][MAX_T][D_MODEL];
    float xn1[N_LAYERS][MAX_T][D_MODEL], r1[N_LAYERS][MAX_T];
    float Q[N_LAYERS][MAX_T][D_MODEL], K[N_LAYERS][MAX_T][D_MODEL], V[N_LAYERS][MAX_T][D_MODEL];
    float P[N_LAYERS][N_HEADS][MAX_T][MAX_T], O[N_LAYERS][MAX_T][D_MODEL];
    float xm[N_LAYERS][MAX_T][D_MODEL], xn2[N_LAYERS][MAX_T][D_MODEL], r2[N_LAYERS][MAX_T];
    float fh[N_LAYERS][MAX_T][FF_FULL];
    float hf[MAX_T][D_MODEL], rf[MAX_T];
    float dhf[MAX_T][D_MODEL], dx[MAX_T][D_MODEL], dxn[MAX_T][D_MODEL];
    float dQ[MAX_T][D_MODEL], dK[MAX_T][D_MODEL], dV[MAX_T][D_MODEL], dO[MAX_T][D_MODEL], dxm[MAX_T][D_MODEL];
} TFWork;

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

static float tflm_fwd_bwd(const TFLM *m, float *g_out, TFWork *w,
                          const uint8_t *toks, int T, int do_bwd, int *preds) {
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
                for (int i = 0; i < D_MODEL; i++) {
                    float xval = xi[i];
                    sq += wqr[i] * xval; sk += wkr[i] * xval; sv += wvr[i] * xval;
                }
                w->Q[l][t][o] = sq; w->K[l][t][o] = sk; w->V[l][t][o] = sv;
            }
            /* Apply RoPE to Q and K */
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int k = 0; k < D_HEAD / 2; k++) {
                    float c = rope_cos[t][k], s = rope_sin[t][k];
                    float q0 = w->Q[l][t][hs + 2 * k], q1 = w->Q[l][t][hs + 2 * k + 1];
                    float k0 = w->K[l][t][hs + 2 * k], k1 = w->K[l][t][hs + 2 * k + 1];
                    w->Q[l][t][hs + 2 * k]     = q0 * c - q1 * s;
                    w->Q[l][t][hs + 2 * k + 1] = q0 * s + q1 * c;
                    w->K[l][t][hs + 2 * k]     = k0 * c - k1 * s;
                    w->K[l][t][hs + 2 * k + 1] = k0 * s + k1 * c;
                }
            }
        }
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int t = 0; t < T; t++) {
                float mx = -1e30f, sc[MAX_T];
                const float *qt = w->Q[l][t] + hs;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f;
                    const float *kj = w->K[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) s += qt[d] * kj[d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) { w->P[l][h][t][j] = expf(sc[j] - mx); sum += w->P[l][h][t][j]; }
                float inv = 1.0f / sum;
                for (int j = 0; j <= t; j++) w->P[l][h][t][j] *= inv;
                float *ot = w->O[l][t] + hs;
                memset(ot, 0, D_HEAD * sizeof(float));
                for (int j = 0; j <= t; j++) {
                    float pij = w->P[l][h][t][j];
                    const float *vj = w->V[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) ot[d] += pij * vj[d];
                }
            }
        }
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->x[l][t][o];
                const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * w->O[l][t][i];
                w->xm[l][t][o] = s;
            }
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
            for (int f = 0; f < FF_FULL; f++) {
                float s = b1[f];
                const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * w->xn2[l][t][i];
                w->fh[l][t][f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xm[l][t][o] + b2[o];
                const float *w2r = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) s += w2r[f] * w->fh[l][t][f];
                w->x[l + 1][t][o] = s;
            }
        }
    }
    for (int t = 0; t < T; t++) rms_fwd(w->x[N_LAYERS][t], gf, w->hf[t], &w->rf[t]);

    float loss = lm_head_loss(E, bout, g_out ? (g_out + m->off_E) : NULL,
                              g_out ? (g_out + m->off_bout) : NULL,
                              w->hf, toks, T, do_bwd, w->dhf, preds);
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
                float dP[MAX_T], sdot = 0.0f;
                const float *dot = w->dO[t] + hs;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f, pij = w->P[l][h][t][j];
                    const float *vj = w->V[l][j] + hs;
                    float *dvj = w->dV[j] + hs;
                    for (int d = 0; d < D_HEAD; d++) {
                        s += dot[d] * vj[d];
                        dvj[d] += pij * dot[d];
                    }
                    dP[j] = s; sdot += pij * s;
                }
                float *dqt = w->dQ[t] + hs;
                const float *qt = w->Q[l][t] + hs;
                for (int j = 0; j <= t; j++) {
                    float da = w->P[l][h][t][j] * (dP[j] - sdot) * scale;
                    const float *kj = w->K[l][j] + hs;
                    float *dkj = w->dK[j] + hs;
                    for (int d = 0; d < D_HEAD; d++) {
                        dqt[d] += da * kj[d];
                        dkj[d] += da * qt[d];
                    }
                }
            }
        }
        /* Inverse RoPE rotation + Wq/Wk/Wv backward */
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                for (int k = 0; k < D_HEAD / 2; k++) {
                    float c = rope_cos[t][k], s = rope_sin[t][k];
                    float dq0 = w->dQ[t][hs + 2 * k], dq1 = w->dQ[t][hs + 2 * k + 1];
                    float dk0 = w->dK[t][hs + 2 * k], dk1 = w->dK[t][hs + 2 * k + 1];
                    w->dQ[t][hs + 2 * k]     = dq0 * c + dq1 * s;
                    w->dQ[t][hs + 2 * k + 1] = -dq0 * s + dq1 * c;
                    w->dK[t][hs + 2 * k]     = dk0 * c + dk1 * s;
                    w->dK[t][hs + 2 * k + 1] = -dk0 * s + dk1 * c;
                }
            }
            float dn1[D_MODEL]; memset(dn1, 0, sizeof(dn1));
            const float *xi = w->xn1[l][t];
            for (int o = 0; o < D_MODEL; o++) {
                float dq = w->dQ[t][o], dk = w->dK[t][o], dv = w->dV[t][o];
                float *gwq = gWq + o * D_MODEL, *gwk = gWk + o * D_MODEL, *gwv = gWv + o * D_MODEL;
                const float *wq = Wq + o * D_MODEL, *wk = Wk + o * D_MODEL, *wv = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xval = xi[i];
                    gwq[i] += dq * xval; gwk[i] += dk * xval; gwv[i] += dv * xval;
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

/* ============================================================================
 * MODEL 2: HARBORIA v0.1 (~1.01M Params, Organ A + Walsh-Hadamard Organ B)
 * ============================================================================ */
typedef struct {
    int g1, wc, Wk, Wv, Wq, wa, ba, wb, bb, wg, bg, Wo, g2, W1, b1, W2, b2;
    int ff_dim;
} HDLayerOff;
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

    float fn[T_TRAIN][D_MODEL], fr[T_TRAIN];
    float fqh[T_TRAIN][D_FAB], frq[T_TRAIN], fkh[T_TRAIN][D_FAB], frk[T_TRAIN];
    float fvf[T_TRAIN][D_FAB], fg[T_TRAIN];
    float frw[T_TRAIN][M_SLOTS], fww[T_TRAIN][M_SLOTS];
    float FV[T_TRAIN + 1][M_SLOTS][D_FAB], fy[T_TRAIN][D_FAB];

    float hf[T_TRAIN][D_MODEL], rf[T_TRAIN];
    float dhf[T_TRAIN][D_MODEL], dx[T_TRAIN][D_MODEL], dxin[T_TRAIN][D_MODEL];
    float dxm[T_TRAIN][D_MODEL], dhy[T_TRAIN][D_MODEL], dxc[T_TRAIN][D_MODEL], dxn1[T_TRAIN][D_MODEL];
} HLMWork;

static int alloc_hd_layer(HDLayerOff *lo, int off, int ff_dim) {
    lo->ff_dim = ff_dim;
    lo->g1 = off; off += D_MODEL;
    lo->wc = off; off += 3 * D_MODEL;
    lo->Wk = off; off += D_MODEL * D_MODEL;
    lo->Wv = off; off += D_MODEL * D_MODEL;
    lo->Wq = off; off += D_MODEL * D_MODEL;
    lo->wa = off; off += N_HEADS * D_MODEL; lo->ba = off; off += N_HEADS;
    lo->wb = off; off += N_HEADS * D_MODEL; lo->bb = off; off += N_HEADS;
    lo->wg = off; off += N_HEADS * D_MODEL; lo->bg = off; off += N_HEADS;
    lo->Wo = off; off += D_MODEL * D_MODEL;
    lo->g2 = off; off += D_MODEL;
    lo->W1 = off; off += ff_dim * D_MODEL;  lo->b1 = off; off += ff_dim;
    lo->W2 = off; off += D_MODEL * ff_dim;  lo->b2 = off; off += D_MODEL;
    return off;
}

static void hlm_init(HarboriaLM *m) {
    m->lambda_w = 0.0f;
    int off = 0;
    m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    off = alloc_hd_layer(&m->L[0], off, FF_FULL);
    off = alloc_hd_layer(&m->L[1], off, FF_FAB);
    m->F.gn  = off; off += D_MODEL;
    m->F.Wfk = off; off += D_FAB * D_MODEL;
    m->F.Wfv = off; off += D_FAB * D_MODEL;
    m->F.Wfq = off; off += D_FAB * D_MODEL;
    m->F.wfg = off; off += D_MODEL;
    m->F.bfg = off; off += 1;
    m->F.Wfo = off; off += D_MODEL * D_FAB;
    off = alloc_hd_layer(&m->L[2], off, FF_FULL);
    m->off_gf = off; off += D_MODEL;
    m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);

    float sc = sqrtf(1.0f / D_MODEL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.15f);
    for (int l = 0; l < N_LAYERS; l++) {
        HDLayerOff *lo = &m->L[l];
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->g1 + i] = 1.0f; m->pb.p[lo->g2 + i] = 1.0f; }
        for (int i = 0; i < D_MODEL; i++) {
            m->pb.p[lo->wc + i] = 0.8f;
            m->pb.p[lo->wc + D_MODEL + i] = 0.15f;
            m->pb.p[lo->wc + 2 * D_MODEL + i] = 0.05f;
        }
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
                         const uint8_t *toks, int T, int do_bwd, int *preds, int inc_land) {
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
            float kraw[D_MODEL];
            const float *xi = w->xc[l][t];
            for (int o = 0; o < D_MODEL; o++) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xval = xi[i];
                    sk += wkr[i] * xval; sv += wvr[i] * xval; sq += wqr[i] * xval;
                }
                kraw[o] = sk; w->vv[l][t][o] = sv; w->qq[l][t][o] = sq;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float rkh = sqrtf(n2); w->rk[l][t][h] = rkh;
                float inv_rk = 1.0f / rkh;
                for (int d = 0; d < D_HEAD; d++) w->kh[l][t][hs + d] = kraw[hs + d] * inv_rk;

                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xval = xi[i];
                    za += war[i] * xval; zb += wbr[i] * xval; zg += wgr[i] * xval;
                }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                w->al[l][t][h] = alt; w->be[l][t][h] = bet; w->ga[l][t][h] = gat;

                const float *kht = w->kh[l][t] + hs;
                const float *qqt = w->qq[l][t] + hs;
                for (int i = 0; i < D_HEAD; i++) {
                    const float *Srow = w->S[l][t][h][i];
                    float *Snext = w->S[l][t + 1][h][i];
                    float sp = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kht[j];
                    w->pt[l][t][hs + i] = sp;
                    float mti = gat * w->vv[l][t][hs + i] - alt * bet * sp;
                    w->mt[l][t][hs + i] = mti;
                    float sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) {
                        float nv = alt * Srow[j] + mti * kht[j];
                        Snext[j] = nv;
                        sy += nv * qqt[j];
                    }
                    w->hy[l][t][hs + i] = sy;
                }
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xin[l][t][o];
                const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * w->hy[l][t][i];
                w->xm[l][t][o] = s;
            }
            rms_fwd(w->xm[l][t], g2, w->xn2[l][t], &w->r2[l][t]);
            for (int f = 0; f < ffd; f++) {
                float s = b1[f];
                const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * w->xn2[l][t][i];
                w->fh[l][t][f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = w->xm[l][t][o] + b2[o];
                const float *w2r = W2 + o * ffd;
                for (int f = 0; f < ffd; f++) s += w2r[f] * w->fh[l][t][f];
                w->xout[l][t][o] = s;
            }
        }

        if (l == 0) {
            memcpy(w->xin[1], w->xout[0], (size_t)T * D_MODEL * sizeof(float));
        } else if (l == 1) {
            const float *gn = p + m->F.gn;
            const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
            const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
            memset(w->FV[0], 0, sizeof(w->FV[0]));

            for (int t = 0; t < T; t++) {
                rms_fwd(w->xout[1][t], gn, w->fn[t], &w->fr[t]);
                float qraw[D_FAB], kraw[D_FAB], nq = eps_k, nk = eps_k;
                const float *fnt = w->fn[t];
                for (int d = 0; d < D_FAB; d++) {
                    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                    const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xi = fnt[i];
                        sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi;
                    }
                    qraw[d] = sq; kraw[d] = sk; w->fvf[t][d] = sv;
                    nq += sq * sq; nk += sk * sk;
                }
                w->frq[t] = sqrtf(nq); w->frk[t] = sqrtf(nk);
                float ir_q = 1.0f / w->frq[t], ir_k = 1.0f / w->frk[t];
                for (int d = 0; d < D_FAB; d++) { w->fqh[t][d] = qraw[d] * ir_q; w->fkh[t][d] = kraw[d] * ir_k; }

                float rq_s[M_SLOTS], mxr = -1e30f;
                for (int s = 0; s < M_SLOTS; s++) {
                    float dot = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot += H32[s][d] * w->fqh[t][d];
                    rq_s[s] = beta_addr * dot; if (rq_s[s] > mxr) mxr = rq_s[s];
                }
                float sumr = 0.0f;
                for (int s = 0; s < M_SLOTS; s++) { w->frw[t][s] = expf(rq_s[s] - mxr); sumr += w->frw[t][s]; }
                for (int s = 0; s < M_SLOTS; s++) w->frw[t][s] /= sumr;
                for (int d = 0; d < D_FAB; d++) {
                    float sy = 0.0f;
                    for (int s = 0; s < M_SLOTS; s++) sy += w->frw[t][s] * w->FV[t][s][d];
                    w->fy[t][d] = sy;
                }
                for (int o = 0; o < D_MODEL; o++) {
                    float s = w->xout[1][t][o];
                    const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) s += wfor[d] * w->fy[t][d];
                    w->xin[2][t][o] = s;
                }

                float zg = bfg;
                for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fnt[i];
                w->fg[t] = sigmoidf_s(zg);
                landauer_sum += w->fg[t];

                float wk_s[M_SLOTS], mxw = -1e30f;
                for (int s = 0; s < M_SLOTS; s++) {
                    float dot = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot += H32[s][d] * w->fkh[t][d];
                    wk_s[s] = beta_addr * dot; if (wk_s[s] > mxw) mxw = wk_s[s];
                }
                float sumw = 0.0f;
                for (int s = 0; s < M_SLOTS; s++) { w->fww[t][s] = expf(wk_s[s] - mxw); sumw += w->fww[t][s]; }
                for (int s = 0; s < M_SLOTS; s++) w->fww[t][s] /= sumw;

                for (int s = 0; s < M_SLOTS; s++) {
                    float a = w->fg[t] * w->fww[t][s], om = 1.0f - a;
                    for (int d = 0; d < D_FAB; d++) w->FV[t + 1][s][d] = om * w->FV[t][s][d] + a * w->fvf[t][d];
                }
            }
        }
    }

    for (int t = 0; t < T; t++) rms_fwd(w->xout[N_LAYERS - 1][t], gf, w->hf[t], &w->rf[t]);
    float ce_loss = lm_head_loss(E, bout, g_out ? (g_out + m->off_E) : NULL,
                                 g_out ? (g_out + m->off_bout) : NULL,
                                 w->hf, toks, T, do_bwd, w->dhf, preds);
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
                int hs = h * D_HEAD;
                float dq[D_HEAD]; memset(dq, 0, sizeof(dq));
                for (int i = 0; i < D_HEAD; i++) {
                    float dyi = w->dhy[t][hs + i];
                    for (int j = 0; j < D_HEAD; j++) {
                        G[h][i][j] += dyi * w->qq[l][t][hs + j];
                        dq[j] += w->S[l][t + 1][h][i][j] * dyi;
                    }
                }
                float alt = w->al[l][t][h], bet = w->be[l][t][h], gat = w->ga[l][t][h];
                float gm[D_HEAD], gp[D_HEAD], gv[D_HEAD], gkh[D_HEAD];
                for (int i = 0; i < D_HEAD; i++) {
                    float sm = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sm += G[h][i][j] * w->kh[l][t][hs + j];
                    gm[i] = sm;
                }
                float gm_v = 0.0f, gm_p = 0.0f;
                for (int i = 0; i < D_HEAD; i++) {
                    gm_v += gm[i] * w->vv[l][t][hs + i];
                    gm_p += gm[i] * w->pt[l][t][hs + i];
                    gv[i] = gat * gm[i];
                    gp[i] = -alt * bet * gm[i];
                }
                float G_S = 0.0f;
                for (int i = 0; i < D_HEAD; i++)
                    for (int j = 0; j < D_HEAD; j++) G_S += G[h][i][j] * w->S[l][t][h][i][j];

                float gal = G_S - bet * gm_p, gbe = -alt * gm_p, gga = gm_v;
                for (int j = 0; j < D_HEAD; j++) {
                    float sk = 0.0f;
                    for (int i = 0; i < D_HEAD; i++)
                        sk += G[h][i][j] * w->mt[l][t][hs + i] + w->S[l][t][h][i][j] * gp[i];
                    gkh[j] = sk;
                }
                for (int i = 0; i < D_HEAD; i++)
                    for (int j = 0; j < D_HEAD; j++) G[h][i][j] = alt * G[h][i][j] + gp[i] * w->kh[l][t][hs + j];

                float dot_kh = 0.0f;
                for (int d = 0; d < D_HEAD; d++) dot_kh += w->kh[l][t][hs + d] * gkh[d];
                float inv_r = 1.0f / w->rk[l][t][h];
                const float *xi = w->xc[l][t];
                for (int d = 0; d < D_HEAD; d++) {
                    int o = hs + d;
                    float gkr = (gkh[d] - dot_kh * w->kh[l][t][o]) * inv_r;
                    float gvd = gv[d], dqd = dq[d];
                    float *gwkr = gWk + o * D_MODEL, *gwvr = gWv + o * D_MODEL, *gwqr = gWq + o * D_MODEL;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xval = xi[i];
                        gwkr[i] += gkr * xval; gwvr[i] += gvd * xval; gwqr[i] += dqd * xval;
                        w->dxc[t][i] += gkr * wkr[i] + gvd * wvr[i] + dqd * wqr[i];
                    }
                }
                float dza = gal * alt * (1.0f - alt), sb = bet * 0.5f;
                float dzb = gbe * 2.0f * sb * (1.0f - sb), dzg = gga * gat * (1.0f - gat);
                gba[h] += dza; gbb[h] += dzb; gbg[h] += dzg;
                float *gwar = gwa + h * D_MODEL, *gwbr = gwb + h * D_MODEL, *gwgr = gwg + h * D_MODEL;
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xval = xi[i];
                    gwar[i] += dza * xval; gwbr[i] += dzb * xval; gwgr[i] += dzg * xval;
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
            /* Organ B backward between Layer 1 and Layer 2 */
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

                float dg = dg_land, dvf[D_FAB], dw[M_SLOTS]; memset(dvf, 0, sizeof(dvf));
                for (int s = 0; s < M_SLOTS; s++) {
                    float a = w->fg[t] * w->fww[t][s], da = 0.0f;
                    for (int d = 0; d < D_FAB; d++) {
                        float gvsd = GV[s][d];
                        da += gvsd * (w->fvf[t][d] - w->FV[t][s][d]);
                        dvf[d] += gvsd * a;
                        GV[s][d] = gvsd * (1.0f - a);
                    }
                    dg += da * w->fww[t][s];
                    dw[s] = da * w->fg[t];
                }
                float sdot_w = 0.0f;
                for (int s = 0; s < M_SLOTS; s++) sdot_w += w->fww[t][s] * dw[s];
                float dkh[D_FAB]; memset(dkh, 0, sizeof(dkh));
                for (int s = 0; s < M_SLOTS; s++) {
                    float dsk = w->fww[t][s] * (dw[s] - sdot_w) * beta_addr;
                    for (int d = 0; d < D_FAB; d++) dkh[d] += dsk * H32[s][d];
                }
                float dot_fk = 0.0f;
                for (int d = 0; d < D_FAB; d++) dot_fk += w->fkh[t][d] * dkh[d];
                float inv_rk = 1.0f / w->frk[t];
                for (int d = 0; d < D_FAB; d++) {
                    float dkr = (dkh[d] - dot_fk * w->fkh[t][d]) * inv_rk, dvd = dvf[d];
                    float *gwfkr = gWfk + d * D_MODEL, *gwfvr = gWfv + d * D_MODEL;
                    const float *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xi = w->fn[t][i];
                        gwfkr[i] += dkr * xi; gwfvr[i] += dvd * xi;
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
                float dr[M_SLOTS];
                for (int s = 0; s < M_SLOTS; s++) {
                    float sdr = 0.0f;
                    for (int d = 0; d < D_FAB; d++) { sdr += dyf[d] * w->FV[t][s][d]; GV[s][d] += w->frw[t][s] * dyf[d]; }
                    dr[s] = sdr;
                }
                float sdot_r = 0.0f;
                for (int s = 0; s < M_SLOTS; s++) sdot_r += w->frw[t][s] * dr[s];
                float dqh[D_FAB]; memset(dqh, 0, sizeof(dqh));
                for (int s = 0; s < M_SLOTS; s++) {
                    float dsr = w->frw[t][s] * (dr[s] - sdot_r) * beta_addr;
                    for (int d = 0; d < D_FAB; d++) dqh[d] += dsr * H32[s][d];
                }
                float dot_fq = 0.0f;
                for (int d = 0; d < D_FAB; d++) dot_fq += w->fqh[t][d] * dqh[d];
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

/* True O(1) Rolling-State Evaluation & Generation for Harboria v0.1 */
typedef struct {
    float S[N_LAYERS][N_HEADS][D_HEAD][D_HEAD];
    float conv[N_LAYERS][2][D_MODEL];
    float FV[M_SLOTS][D_FAB];
} HLMStateO1;

static float hlm_eval_o1(const HarboriaLM *m, const uint8_t *toks, int T,
                         double *wg_sum, int *gen_next_out, float *last_logits_out) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f, beta_addr = 12.0f;

    HLMStateO1 st;
    memset(&st, 0, sizeof(st));
    double total_loss = 0.0;
    int last_pred = 0;

    for (int t = 0; t < T; t++) {
        float x[D_MODEL], y_tmp[D_MODEL], r_tmp;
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
            rms_fwd(x, g1, xn1, &r_tmp);
            for (int i = 0; i < D_MODEL; i++) {
                xc[i] = wc[i] * xn1[i] + wc[D_MODEL + i] * st.conv[l][0][i] + wc[2 * D_MODEL + i] * st.conv[l][1][i];
            }
            memcpy(st.conv[l][1], st.conv[l][0], D_MODEL * sizeof(float));
            memcpy(st.conv[l][0], xn1, D_MODEL * sizeof(float));

            float kraw[D_MODEL], vv[D_MODEL], qq[D_MODEL], hy[D_MODEL];
            for (int o = 0; o < D_MODEL; o++) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xc[i]; sk += wkr[i] * xi; sv += wvr[i] * xi; sq += wqr[i] * xi;
                }
                kraw[o] = sk; vv[o] = sv; qq[o] = sq;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float inv_rk = 1.0f / sqrtf(n2), kh[D_HEAD];
                for (int d = 0; d < D_HEAD; d++) kh[d] = kraw[hs + d] * inv_rk;

                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xi = xc[i]; za += war[i] * xi; zb += wbr[i] * xi; zg += wgr[i] * xi; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);

                for (int i = 0; i < D_HEAD; i++) {
                    float *Srow = st.S[l][h][i];
                    float sp = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kh[j];
                    float mti = gat * vv[hs + i] - alt * bet * sp, sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) {
                        float nv = alt * Srow[j] + mti * kh[j];
                        Srow[j] = nv; sy += nv * qq[hs + j];
                    }
                    hy[hs + i] = sy;
                }
            }
            float xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
            for (int o = 0; o < D_MODEL; o++) {
                float s = x[o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * hy[i];
                xm[o] = s;
            }
            rms_fwd(xm, g2, xn2, &r_tmp);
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

            if (l == 1) {
                const float *gn = p + m->F.gn;
                const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
                float fn[D_MODEL], qraw[D_FAB], kraw_f[D_FAB], fvf[D_FAB], nq = eps_k, nk = eps_k;
                rms_fwd(x, gn, fn, &r_tmp);
                for (int d = 0; d < D_FAB; d++) {
                    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                    const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) { float xi = fn[i]; sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi; }
                    qraw[d] = sq; kraw_f[d] = sk; fvf[d] = sv; nq += sq * sq; nk += sk * sk;
                }
                float irq = 1.0f / sqrtf(nq), irk = 1.0f / sqrtf(nk), fqh[D_FAB], fkh[D_FAB];
                for (int d = 0; d < D_FAB; d++) { fqh[d] = qraw[d] * irq; fkh[d] = kraw_f[d] * irk; }

                float rw[M_SLOTS], mxr = -1e30f, sumr = 0.0f, fy[D_FAB];
                for (int s = 0; s < M_SLOTS; s++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += H32[s][d] * fqh[d];
                    rw[s] = beta_addr * dot; if (rw[s] > mxr) mxr = rw[s];
                }
                for (int s = 0; s < M_SLOTS; s++) { rw[s] = expf(rw[s] - mxr); sumr += rw[s]; }
                for (int s = 0; s < M_SLOTS; s++) rw[s] /= sumr;
                for (int d = 0; d < D_FAB; d++) {
                    float sy = 0.0f; for (int s = 0; s < M_SLOTS; s++) sy += rw[s] * st.FV[s][d];
                    fy[d] = sy;
                }
                for (int o = 0; o < D_MODEL; o++) {
                    const float *wfor = Wfo + o * D_FAB;
                    for (int d = 0; d < D_FAB; d++) x[o] += wfor[d] * fy[d];
                }

                float zg = bfg; for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fn[i];
                float gt = sigmoidf_s(zg);
                if (wg_sum) *wg_sum += gt;
                float ww[M_SLOTS], mxw = -1e30f, sumw = 0.0f;
                for (int s = 0; s < M_SLOTS; s++) {
                    float dot = 0.0f; for (int d = 0; d < D_FAB; d++) dot += H32[s][d] * fkh[d];
                    ww[s] = beta_addr * dot; if (ww[s] > mxw) mxw = ww[s];
                }
                for (int s = 0; s < M_SLOTS; s++) { ww[s] = expf(ww[s] - mxw); sumw += ww[s]; }
                for (int s = 0; s < M_SLOTS; s++) ww[s] /= sumw;
                for (int s = 0; s < M_SLOTS; s++) {
                    float a = gt * ww[s], om = 1.0f - a;
                    for (int d = 0; d < D_FAB; d++) st.FV[s][d] = om * st.FV[s][d] + a * fvf[d];
                }
            }
        }

        rms_fwd(x, gf, y_tmp, &r_tmp);
        float logits[VOCAB_SIZE], mx = -1e30f;
        int best = 0;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v]; const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * y_tmp[i];
            logits[v] = s; if (s > mx) { mx = s; best = v; }
        }
        last_pred = best;
        if (last_logits_out && t == T - 1) memcpy(last_logits_out, logits, VOCAB_SIZE * sizeof(float));
        if (t < T - 1) {
            float sum = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
            total_loss += -(double)(logits[toks[t + 1]] - mx - logf(sum));
        }
    }
    if (gen_next_out) *gen_next_out = last_pred;
    return (float)(total_loss / (double)((T > 1) ? (T - 1) : 1));
}

/* ============================================================================
 * GRADIENT CHECK, EVALUATION, & REAL TEXT GENERATION
 * ============================================================================ */
static float verify_tf_grad(TFLM *m, const Corpus *c) {
    TFWork *w = (TFWork *)calloc(1, sizeof(TFWork));
    pb_zero_g(&m->pb);
    tflm_fwd_bwd(m, m->pb.g, w, c->data, 16, 1, NULL);
    float mx = 0.0f; const float h = 1e-3f;
    for (int k = 0; k < 20; k++) {
        int idx = (int)(xorshift64() % (uint64_t)m->pb.n);
        float orig = m->pb.p[idx];
        m->pb.p[idx] = orig + h; float lp = tflm_fwd_bwd(m, NULL, w, c->data, 16, 0, NULL);
        m->pb.p[idx] = orig - h; float lm = tflm_fwd_bwd(m, NULL, w, c->data, 16, 0, NULL);
        m->pb.p[idx] = orig;
        float num = (lp - lm) / (2.0f * h), ana = m->pb.g[idx];
        float err = fabsf(num - ana) / (1.0f + fabsf(num) + fabsf(ana));
        if (err > mx) mx = err;
    }
    pb_zero_g(&m->pb); free(w); return mx;
}

static float verify_hlm_grad(HarboriaLM *m, const Corpus *c) {
    HLMWork *w = (HLMWork *)calloc(1, sizeof(HLMWork));
    m->lambda_w = LAMBDA_MAX;
    pb_zero_g(&m->pb);
    hlm_fwd_bwd(m, m->pb.g, w, c->data, 16, 1, NULL, 1);
    float mx = 0.0f; const float h = 1e-3f;
    for (int k = 0; k < 20; k++) {
        int idx = (int)(xorshift64() % (uint64_t)m->pb.n);
        float orig = m->pb.p[idx];
        m->pb.p[idx] = orig + h; float lp = hlm_fwd_bwd(m, NULL, w, c->data, 16, 0, NULL, 1);
        m->pb.p[idx] = orig - h; float lm = hlm_fwd_bwd(m, NULL, w, c->data, 16, 0, NULL, 1);
        m->pb.p[idx] = orig;
        float num = (lp - lm) / (2.0f * h), ana = m->pb.g[idx];
        float err = fabsf(num - ana) / (1.0f + fabsf(num) + fabsf(ana));
        if (err > mx) mx = err;
    }
    pb_zero_g(&m->pb); m->lambda_w = 0.0f; free(w); return mx;
}

static void eval_tf(const char *tag, const TFLM *m, const Corpus *val, int T, int n_win) {
    TFWork *w = (TFWork *)calloc(1, sizeof(TFWork));
    double sum_loss = 0.0, t0 = now_sec();
    size_t stride = (val->len - (size_t)T - 1) / (size_t)n_win;
    for (int i = 0; i < n_win; i++) {
        sum_loss += tflm_fwd_bwd(m, NULL, w, val->data + (size_t)i * stride, T, 0, NULL);
    }
    double us_b = ((now_sec() - t0) * 1e6) / ((double)n_win * (double)T);
    double nats = sum_loss / n_win;
    size_t kv_bytes = (size_t)2 * N_LAYERS * (size_t)T * D_MODEL * sizeof(float);
    printf("   %-16s (T=%3d) | BPB=%5.3f | PPL=%6.2f | %5.1f us/byte | State=%zu B (O(L) KV)\n",
           tag, T, nats / log(2.0), exp(nats), us_b, kv_bytes);
    free(w);
}

static void eval_hlm(const char *tag, const HarboriaLM *m, const Corpus *val, int T, int n_win) {
    double sum_loss = 0.0, wg_sum = 0.0, t0 = now_sec();
    size_t stride = (val->len - (size_t)T - 1) / (size_t)n_win;
    for (int i = 0; i < n_win; i++) {
        sum_loss += hlm_eval_o1(m, val->data + (size_t)i * stride, T, &wg_sum, NULL, NULL);
    }
    double us_b = ((now_sec() - t0) * 1e6) / ((double)n_win * (double)T);
    double nats = sum_loss / n_win;
    printf("   %-16s (T=%3d) | BPB=%5.3f | PPL=%6.2f | %5.1f us/byte | State=%zu B (O(1)) | avgWrite=%.3f\n",
           tag, T, nats / log(2.0), exp(nats), us_b, sizeof(HLMStateO1), wg_sum / ((double)n_win * T));
}

static void q4_0_quantize_roundtrip(const float *src, float *dst, int n) {
    for (int base = 0; base < n; base += 32) {
        int cnt = (n - base < 32) ? (n - base) : 32;
        float amax = 0.0f;
        for (int i = 0; i < cnt; i++) {
            float a = fabsf(src[base + i]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        for (int i = 0; i < cnt; i++) {
            int q = (int)lrintf(src[base + i] * inv);
            if (q < -7) q = -7; else if (q > 7) q = 7;
            dst[base + i] = (float)q * scale;
        }
    }
}

static int sample_topk_temp(const float logits[VOCAB_SIZE], int top_k, float temp) {
    int idx[VOCAB_SIZE];
    for (int i = 0; i < VOCAB_SIZE; i++) idx[i] = i;
    for (int i = 0; i < top_k; i++) {
        int best = i;
        for (int j = i + 1; j < VOCAB_SIZE; j++)
            if (logits[idx[j]] > logits[idx[best]]) best = j;
        int tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
    }
    float probs[64], mx = logits[idx[0]] / temp, sum = 0.0f;
    for (int i = 0; i < top_k; i++) {
        probs[i] = expf((logits[idx[i]] / temp) - mx);
        sum += probs[i];
    }
    float r = rand_u() * sum, acc = 0.0f;
    for (int i = 0; i < top_k; i++) {
        acc += probs[i];
        if (acc >= r) return idx[i];
    }
    return idx[0];
}

static void print_ascii_clean(const uint8_t *buf, int len) {
    for (int i = 0; i < len; i++) {
        uint8_t c = buf[i];
        if (c == '\n') printf("\\n");
        else if (c >= 32 && c < 127) putchar(c);
        else putchar('.');
    }
}

static void generate_samples(const TFLM *tf, const HarboriaLM *hm, const Corpus *val) {
    /* Find a clean English prose window in unseen validation papers */
    size_t p_off = 2048;
    for (size_t i = 2048; i + 256 < val->len; i++) {
        if (val->data[i] == '#' && val->data[i + 1] == '#' && val->data[i + 2] == ' ') {
            p_off = i; break;
        }
    }
    uint8_t prompt[64], gen_tf[224], gen_hm[224];
    memcpy(prompt, val->data + p_off, 64);
    memcpy(gen_tf, prompt, 64);
    memcpy(gen_hm, prompt, 64);

    TFWork *tfw = (TFWork *)calloc(1, sizeof(TFWork));
    const float *E_tf = tf->pb.p + tf->off_E, *bout_tf = tf->pb.p + tf->off_bout;
    for (int i = 0; i < 160; i++) {
        int len = 64 + i;
        tflm_fwd_bwd(tf, NULL, tfw, gen_tf, len, 0, NULL);
        float logits_tf[VOCAB_SIZE];
        const float *ht = tfw->hf[len - 1];
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout_tf[v]; const float *ev = E_tf + v * D_MODEL;
            for (int d = 0; d < D_MODEL; d++) s += ev[d] * ht[d];
            logits_tf[v] = s;
        }
        gen_tf[len] = (uint8_t)sample_topk_temp(logits_tf, 16, 0.70f);

        float logits_hm[VOCAB_SIZE];
        hlm_eval_o1(hm, gen_hm, len, NULL, NULL, logits_hm);
        gen_hm[len] = (uint8_t)sample_topk_temp(logits_hm, 16, 0.70f);
    }
    free(tfw);

    printf("\n--- Unseen Paper Prose Prompt (64 bytes, val_off=%zu) ---\n  \"", p_off);
    print_ascii_clean(prompt, 64); printf("\"\n");
    printf("--- 1. RoPE Transformer 1M (160-byte temp=0.7 top_k=16) ---\n  \"");
    print_ascii_clean(gen_tf + 64, 160); printf("\"\n");
    printf("--- 2. Harboria v0.1 1M    (160-byte temp=0.7 top_k=16) ---\n  \"");
    print_ascii_clean(gen_hm + 64, 160); printf("\"\n");
}

int main(int argc, char **argv) {
    int resume = (argc > 1 && strcmp(argv[1], "--resume") == 0);
    init_tables();
    Corpus tr = load_corpus("corpus/train_corpus.bin");
    Corpus va = load_corpus("corpus/val_corpus.bin");
    printf("=== Harboria Labs: Real-World ~1M-Param Benchmark (Workspace Docs & Papers) ===\n");
    printf("Train: %zu B (102 docs) | Val: %zu B (12 unseen docs) | T_train=%d | Steps=%d x BS=%d%s\n",
           tr.len, va.len, T_TRAIN, TRAIN_STEPS, BATCH_SIZE,
           resume ? " [RESUME 401->800]" : "");

    TFLM tf; tflm_init(&tf);
    HarboriaLM hm; hlm_init(&hm);
    int step_offset = 0;
    if (resume) {
        if (!load_checkpoint("checkpoints/tf_1m.bin", &tf.pb) ||
            !load_checkpoint("checkpoints/harboria_v01_1m.bin", &hm.pb)) {
            fprintf(stderr, "Failed to load checkpoints for --resume\n");
            return 1;
        }
        step_offset = 400;
        printf("Loaded checkpoints cleanly (tf_step=%d, hm_step=%d)\n", tf.pb.step, hm.pb.step);
    } else {
        float g_tf = verify_tf_grad(&tf, &tr);
        float g_hm = verify_hlm_grad(&hm, &tr);
        printf("Params: RoPE-Transformer=%d (gErr=%.1e) | Harboria-v0.1=%d (gErr=%.1e)\n",
               tf.pb.n, g_tf, hm.pb.n, g_hm);
    }

    TFWork *tf_ws[BATCH_SIZE];
    HLMWork *hm_ws[BATCH_SIZE];
    float *tf_gthr[BATCH_SIZE], *hm_gthr[BATCH_SIZE];
    for (int b = 0; b < BATCH_SIZE; b++) {
        tf_ws[b] = (TFWork *)calloc(1, sizeof(TFWork));
        hm_ws[b] = (HLMWork *)calloc(1, sizeof(HLMWork));
        tf_gthr[b] = (float *)calloc((size_t)tf.pb.n, sizeof(float));
        hm_gthr[b] = (float *)calloc((size_t)hm.pb.n, sizeof(float));
    }

    size_t offsets[BATCH_SIZE];

    /* Train Model 1: RoPE Causal Transformer */
    printf("\n=== 1. Training 3-Layer RoPE Causal Transformer (%d params) ===\n", tf.pb.n);
    double t0 = now_sec();
    for (int step = 1; step <= TRAIN_STEPS; step++) {
        for (int b = 0; b < BATCH_SIZE; b++)
            offsets[b] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));

        #pragma omp parallel for num_threads(BATCH_SIZE) schedule(static)
        for (int b = 0; b < BATCH_SIZE; b++) {
            memset(tf_gthr[b], 0, (size_t)tf.pb.n * sizeof(float));
            tflm_fwd_bwd(&tf, tf_gthr[b], tf_ws[b], tr.data + offsets[b], T_TRAIN, 1, NULL);
        }
        pb_zero_g(&tf.pb);
        for (int b = 0; b < BATCH_SIZE; b++)
            for (int i = 0; i < tf.pb.n; i++) tf.pb.g[i] += tf_gthr[b][i];

        float prog = (float)step / (float)TRAIN_STEPS;
        float lr = resume
            ? (1.2e-3f * (0.125f + 0.875f * 0.5f * (1.0f + cosf(3.14159265f * prog))))
            : (2.5e-3f * (step < 40 ? ((float)step / 40.0f) : (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)))));
        pb_adamw(&tf.pb, lr, 1.0f / BATCH_SIZE, 0.01f);

        if (step % LOG_EVERY == 0) {
            char tag[32]; snprintf(tag, sizeof(tag), "Step %3d Val", step + step_offset);
            eval_tf(tag, &tf, &va, 128, 24);
            fflush(stdout);
        }
    }
    printf("   [Train time: %.1fs]\n", now_sec() - t0);
    eval_tf("FINAL In-Dist", &tf, &va, 128, 32);
    eval_tf("FINAL 2x Ext",  &tf, &va, 256, 24);
    eval_tf("FINAL 4x Ext",  &tf, &va, 512, 16);

    /* Train Model 2: Harboria v0.1 */
    printf("\n=== 2. Training Harboria v0.1 (%d params, O(1) state=%.1f KB) ===\n",
           hm.pb.n, (double)sizeof(HLMStateO1) / 1024.0);
    t0 = now_sec();
    for (int step = 1; step <= TRAIN_STEPS; step++) {
        if (resume) {
            hm.lambda_w = 0.015f; /* Tighter Landauer sparsity on resume */
        } else {
            if (step <= 150) hm.lambda_w = 0.0f;
            else if (step <= 300) hm.lambda_w = LAMBDA_MAX * ((float)(step - 150) / 150.0f);
            else hm.lambda_w = LAMBDA_MAX;
        }

        for (int b = 0; b < BATCH_SIZE; b++)
            offsets[b] = (size_t)(xorshift64() % (tr.len - T_TRAIN - 1));

        #pragma omp parallel for num_threads(BATCH_SIZE) schedule(static)
        for (int b = 0; b < BATCH_SIZE; b++) {
            memset(hm_gthr[b], 0, (size_t)hm.pb.n * sizeof(float));
            hlm_fwd_bwd(&hm, hm_gthr[b], hm_ws[b], tr.data + offsets[b], T_TRAIN, 1, NULL, 1);
        }
        pb_zero_g(&hm.pb);
        for (int b = 0; b < BATCH_SIZE; b++)
            for (int i = 0; i < hm.pb.n; i++) hm.pb.g[i] += hm_gthr[b][i];

        float prog = (float)step / (float)TRAIN_STEPS;
        float lr = resume
            ? (1.2e-3f * (0.125f + 0.875f * 0.5f * (1.0f + cosf(3.14159265f * prog))))
            : (2.5e-3f * (step < 40 ? ((float)step / 40.0f) : (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)))));
        pb_adamw(&hm.pb, lr, 1.0f / BATCH_SIZE, 0.01f);

        if (step % LOG_EVERY == 0) {
            char tag[32]; snprintf(tag, sizeof(tag), "Step %3d Val", step + step_offset);
            eval_hlm(tag, &hm, &va, 128, 24);
            fflush(stdout);
        }
    }
    printf("   [Train time: %.1fs]\n", now_sec() - t0);
    eval_hlm("FINAL In-Dist", &hm, &va, 128, 32);
    eval_hlm("FINAL 2x Ext",  &hm, &va, 256, 24);
    eval_hlm("FINAL 4x Ext",  &hm, &va, 512, 16);

    /* Little Fig q4_0 Weight Quantization Eval */
    HarboriaLM hm_q4 = hm;
    pb_alloc(&hm_q4.pb, hm.pb.n);
    q4_0_quantize_roundtrip(hm.pb.p, hm_q4.pb.p, hm.pb.n);
    size_t q4_bytes = (size_t)((hm.pb.n + 31) / 32) * 20;
    printf("\n=== 3. Little Fig q4_0 Weight Quantization (FP32=%.2f MB -> q4_0=%.2f MB) ===\n",
           (double)hm.pb.n * 4.0 / (1024.0 * 1024.0), (double)q4_bytes / (1024.0 * 1024.0));
    eval_hlm("q4_0 In-Dist", &hm_q4, &va, 128, 32);
    eval_hlm("q4_0 4x Ext",  &hm_q4, &va, 512, 16);
    pb_free(&hm_q4.pb);

    generate_samples(&tf, &hm, &va);

    save_checkpoint("checkpoints/tf_1m.bin", &tf.pb);
    save_checkpoint("checkpoints/harboria_v01_1m.bin", &hm.pb);

    for (int b = 0; b < BATCH_SIZE; b++) { free(tf_ws[b]); free(hm_ws[b]); free(tf_gthr[b]); free(hm_gthr[b]); }
    pb_free(&tf.pb); pb_free(&hm.pb);
    free(tr.data); free(va.data);
    return 0;
}
