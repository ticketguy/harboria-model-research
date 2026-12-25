#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Harboria v0.1 Long-Context (32x), Organ-B Ablation, & .hmem Eval (C11)
 * Loads Step 800 checkpoints (checkpoints/tf_1m.bin & checkpoints/harboria_v01_1m.bin)
 * and evaluates on unseen validation papers (corpus/val_corpus.bin) across:
 *   1. 32x Length Extrapolation (T = 128, 512, 1024, 2048, 4096) with true KV-cached RoPE
 *      vs. Harboria v0.1 Full (80.5 KB O(1) state) vs. Harboria v0.1 (Organ B Ablated)
 *   2. Online Within-Document Adaptation (T = 4096 broken into 8 x 512-byte chunks)
 *   3. Zero-Prefill Cross-Session .hmem Persistence (save/reload 80.5 KB state)
 *
 * Compile: gcc -O3 -march=native -std=c11 -Wall -Wextra harboria_v01_longctx_eval.c -lm -o harboria_v01_longctx_eval
 * Run:     ./harboria_v01_longctx_eval
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define VOCAB_SIZE  256
#define D_MODEL     192
#define N_LAYERS    3
#define N_HEADS     6
#define D_HEAD      (D_MODEL / N_HEADS) /* 32 */
#define FF_FULL     448
#define FF_FAB      368
#define M_SLOTS     32
#define D_FAB       32
#define MAX_EVAL_T  4096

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

typedef struct { uint8_t *data; size_t len; } Corpus;
static Corpus load_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Read error %s\n", path); exit(1); }
    fclose(f);
    return (Corpus){ buf, (size_t)sz };
}

static float *load_weights(const char *path, int expected_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open checkpoint %s\n", path); exit(1); }
    int n = 0;
    if (fread(&n, sizeof(int), 1, f) != 1 || n != expected_n) {
        fprintf(stderr, "Checkpoint %s param mismatch: got %d, expected %d\n", path, n, expected_n);
        exit(1);
    }
    float *p = (float *)malloc((size_t)n * sizeof(float));
    if (!p || fread(p, sizeof(float), (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "Failed reading weights from %s\n", path); exit(1);
    }
    fclose(f);
    return p;
}

static float rope_cos[MAX_EVAL_T][D_HEAD / 2];
static float rope_sin[MAX_EVAL_T][D_HEAD / 2];
static float H32[M_SLOTS][D_FAB];

static void init_tables(void) {
    for (int t = 0; t < MAX_EVAL_T; t++) {
        for (int k = 0; k < D_HEAD / 2; k++) {
            float freq = powf(10000.0f, -(float)(2 * k) / (float)D_HEAD);
            float ang = (float)t * freq;
            rope_cos[t][k] = cosf(ang);
            rope_sin[t][k] = sinf(ang);
        }
    }
    const float inv_sq = 1.0f / sqrtf((float)D_FAB);
    for (int s = 0; s < M_SLOTS; s++)
        for (int d = 0; d < D_FAB; d++)
            H32[s][d] = (__builtin_popcount((unsigned)(s & d)) & 1) ? -inv_sq : inv_sq;
}

static inline void rms_fwd(const float x[D_MODEL], const float g[D_MODEL], float y[D_MODEL]) {
    float s2 = 1e-5f;
    for (int i = 0; i < D_MODEL; i++) s2 += x[i] * x[i] * (1.0f / D_MODEL);
    float inv = 1.0f / sqrtf(s2);
    for (int i = 0; i < D_MODEL; i++) y[i] = g[i] * x[i] * inv;
}

/* ============================================================================
 * MODEL 1: KV-CACHED 3-LAYER ROPE TRANSFORMER (Supports T up to 4096)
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
    float K[N_LAYERS][MAX_EVAL_T][D_MODEL];
    float V[N_LAYERS][MAX_EVAL_T][D_MODEL];
} TFKVCache;

static float tf_eval_kv(const float *p, TFKVCache *kv, const uint8_t *toks, int T, double *chunk_bpb) {
    int off = VOCAB_SIZE * D_MODEL;
    const float *E = p;
    int off_l[N_LAYERS];
    for (int l = 0; l < N_LAYERS; l++) { off_l[l] = off; off += TF_LSZ; }
    const float *gf = p + off; off += D_MODEL;
    const float *bout = p + off;
    const float scale = 1.0f / sqrtf((float)D_HEAD);

    double total_loss = 0.0;
    double chunk_loss[8] = {0};
    int chunk_cnt[8] = {0};
    float *scores = (float *)malloc((size_t)MAX_EVAL_T * sizeof(float));

    for (int t = 0; t < T; t++) {
        float x[D_MODEL], y_tmp[D_MODEL];
        memcpy(x, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

        for (int l = 0; l < N_LAYERS; l++) {
            const float *lp = p + off_l[l];
            const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
            const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *b1 = lp + TF_B1, *W2 = lp + TF_W2, *b2 = lp + TF_B2;

            float xn1[D_MODEL], q[D_MODEL], k[D_MODEL], v[D_MODEL], att_out[D_MODEL];
            rms_fwd(x, g1, xn1);
            for (int o = 0; o < D_MODEL; o++) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                const float *wqr = Wq + o * D_MODEL, *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xn1[i]; sq += wqr[i] * xi; sk += wkr[i] * xi; sv += wvr[i] * xi;
                }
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
                int hs = h * D_HEAD;
                const float *qh = q + hs;
                float mx = -1e30f;
                for (int j = 0; j <= t; j++) {
                    const float *kj = kv->K[l][j] + hs;
                    float dot = 0.0f;
                    for (int d = 0; d < D_HEAD; d++) dot += qh[d] * kj[d];
                    scores[j] = dot * scale;
                    if (scores[j] > mx) mx = scores[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                float inv = 1.0f / sum;
                float *oh = att_out + hs;
                memset(oh, 0, D_HEAD * sizeof(float));
                for (int j = 0; j <= t; j++) {
                    float wj = scores[j] * inv;
                    const float *vj = kv->V[l][j] + hs;
                    for (int d = 0; d < D_HEAD; d++) oh[d] += wj * vj[d];
                }
            }

            float xm[D_MODEL], xn2[D_MODEL], fh[FF_FULL];
            for (int o = 0; o < D_MODEL; o++) {
                float s = x[o]; const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * att_out[i];
                xm[o] = s;
            }
            rms_fwd(xm, g2, xn2);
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

        rms_fwd(x, gf, y_tmp);
        if (t < T - 1) {
            float logits[VOCAB_SIZE], mx = -1e30f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float s = bout[v]; const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += ev[i] * y_tmp[i];
                logits[v] = s; if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
            double nats = -(double)(logits[toks[t + 1]] - mx - logf(sum));
            total_loss += nats;
            if (chunk_bpb && T == 4096) {
                int cid = t / 512;
                chunk_loss[cid] += nats;
                chunk_cnt[cid]++;
            }
        }
    }
    free(scores);
    if (chunk_bpb && T == 4096) {
        for (int c = 0; c < 8; c++) chunk_bpb[c] += (chunk_loss[c] / chunk_cnt[c]) / log(2.0);
    }
    return (float)(total_loss / (double)(T - 1));
}

/* ============================================================================
 * MODEL 2: HARBORIA v0.1 O(1) ROLLING STATE + ORGAN-B ABLATION + .HMEM
 * ============================================================================ */
typedef struct {
    int g1, wc, Wk, Wv, Wq, wa, ba, wb, bb, wg, bg, Wo, g2, W1, b1, W2, b2, ff_dim;
} HDLayerOff;
typedef struct { int gn, Wfk, Wfv, Wfq, wfg, bfg, Wfo; } FabOff;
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

static float hlm_eval_long(const float *p, const uint8_t *toks, int T,
                           int ablate_organ_b, const HLMStateO1 *init_st, HLMStateO1 *out_st,
                           double *wg_sum, double *chunk_bpb) {
    int off = VOCAB_SIZE * D_MODEL;
    HDLayerOff L[N_LAYERS];
    FabOff F;
    off = alloc_hd_layer(&L[0], off, FF_FULL);
    off = alloc_hd_layer(&L[1], off, FF_FAB);
    F.gn = off; off += D_MODEL;
    F.Wfk = off; off += D_FAB * D_MODEL; F.Wfv = off; off += D_FAB * D_MODEL; F.Wfq = off; off += D_FAB * D_MODEL;
    F.wfg = off; off += D_MODEL; F.bfg = off; off += 1; F.Wfo = off; off += D_MODEL * D_FAB;
    off = alloc_hd_layer(&L[2], off, FF_FULL);
    const float *E = p, *gf = p + off, *bout = p + off + D_MODEL;
    const float eps_k = 1e-6f, beta_addr = 12.0f;

    HLMStateO1 st;
    if (init_st) memcpy(&st, init_st, sizeof(st));
    else memset(&st, 0, sizeof(st));

    double total_loss = 0.0;
    double chunk_loss[8] = {0};
    int chunk_cnt[8] = {0};

    for (int t = 0; t < T; t++) {
        float x[D_MODEL], y_tmp[D_MODEL];
        memcpy(x, E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

        for (int l = 0; l < N_LAYERS; l++) {
            const HDLayerOff *lo = &L[l];
            const float *g1 = p + lo->g1, *wc = p + lo->wc;
            const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
            const float *wa = p + lo->wa, *ba = p + lo->ba;
            const float *wb = p + lo->wb, *bb = p + lo->bb;
            const float *wg = p + lo->wg, *bg = p + lo->bg;
            const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
            const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
            int ffd = lo->ff_dim;

            float xn1[D_MODEL], xc[D_MODEL];
            rms_fwd(x, g1, xn1);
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
                int hs = h * D_HEAD;
                float n2 = eps_k; for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float inv_rk = 1.0f / sqrtf(n2), kh[D_HEAD];
                for (int d = 0; d < D_HEAD; d++) kh[d] = kraw[hs + d] * inv_rk;
                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { float xi = xc[i]; za += war[i] * xi; zb += wbr[i] * xi; zg += wgr[i] * xi; }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                for (int i = 0; i < D_HEAD; i++) {
                    float *Srow = st.S[l][h][i];
                    float sp = 0.0f; for (int j = 0; j < D_HEAD; j++) sp += Srow[j] * kh[j];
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
            rms_fwd(xm, g2, xn2);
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
                const float *gn = p + F.gn;
                const float *Wfk = p + F.Wfk, *Wfv = p + F.Wfv, *Wfq = p + F.Wfq;
                const float *wfg = p + F.wfg, bfg = p[F.bfg], *Wfo = p + F.Wfo;
                float fn[D_MODEL], qraw[D_FAB], kraw_f[D_FAB], fvf[D_FAB], nq = eps_k, nk = eps_k;
                rms_fwd(x, gn, fn);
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

        rms_fwd(x, gf, y_tmp);
        if (t < T - 1) {
            float logits[VOCAB_SIZE], mx = -1e30f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float s = bout[v]; const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += ev[i] * y_tmp[i];
                logits[v] = s; if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) sum += expf(logits[v] - mx);
            double nats = -(double)(logits[toks[t + 1]] - mx - logf(sum));
            total_loss += nats;
            if (chunk_bpb && T == 4096) {
                int cid = t / 512;
                chunk_loss[cid] += nats;
                chunk_cnt[cid]++;
            }
        }
    }
    if (out_st) memcpy(out_st, &st, sizeof(st));
    if (chunk_bpb && T == 4096) {
        for (int c = 0; c < 8; c++) chunk_bpb[c] += (chunk_loss[c] / chunk_cnt[c]) / log(2.0);
    }
    return (float)(total_loss / (double)(T - 1));
}

int main(void) {
    init_tables();
    Corpus va = load_corpus("corpus/val_corpus.bin");
    float *p_tf = load_weights("checkpoints/tf_1m.bin", 1011136);
    float *p_hm = load_weights("checkpoints/harboria_v01_1m.bin", 1017447);
    TFKVCache *kv = (TFKVCache *)calloc(1, sizeof(TFKVCache));

    printf("=== Harboria Labs: 32x Long-Context, Organ-B Ablation & .hmem Persistence ===\n");
    printf("Unseen Validation Corpus: %zu B (12 docs) | Trained at T_train = 128\n\n", va.len);

    const int Ts[]     = { 128, 512, 1024, 2048, 4096 };
    const int n_wins[] = {  32,  16,   12,   10,    8 };
    double tf_chunks[8] = {0}, hm_chunks[8] = {0};

    for (int ti = 0; ti < 5; ti++) {
        int T = Ts[ti], nw = n_wins[ti];
        size_t stride = (va.len - (size_t)T - 1) / (size_t)nw;

        double l_tf = 0.0, t0 = now_sec();
        for (int i = 0; i < nw; i++)
            l_tf += tf_eval_kv(p_tf, kv, va.data + (size_t)i * stride, T, (T == 4096) ? tf_chunks : NULL);
        double us_tf = ((now_sec() - t0) * 1e6) / ((double)nw * T);
        double n_tf = l_tf / nw;
        size_t kv_bytes = (size_t)2 * N_LAYERS * (size_t)T * D_MODEL * sizeof(float);

        double l_hm = 0.0, wg = 0.0; t0 = now_sec();
        for (int i = 0; i < nw; i++)
            l_hm += hlm_eval_long(p_hm, va.data + (size_t)i * stride, T, 0, NULL, NULL, &wg, (T == 4096) ? hm_chunks : NULL);
        double us_hm = ((now_sec() - t0) * 1e6) / ((double)nw * T);
        double n_hm = l_hm / nw;

        double l_ab = 0.0; t0 = now_sec();
        for (int i = 0; i < nw; i++)
            l_ab += hlm_eval_long(p_hm, va.data + (size_t)i * stride, T, 1, NULL, NULL, NULL, NULL);
        double n_ab = l_ab / nw;

        printf("--- Context T = %4d (%2dx train length, %d unseen windows) ---\n", T, T / 128, nw);
        printf("  RoPE Transformer (KV-Cached) | BPB=%5.3f | PPL=%6.2f | %6.1f us/B | State=%8zu B (O(L))\n",
               n_tf / log(2.0), exp(n_tf), us_tf, kv_bytes);
        printf("  Harboria v0.1 (Full O(1))    | BPB=%5.3f | PPL=%6.2f | %6.1f us/B | State=%8zu B (O(1)) | avgW=%.3f\n",
               n_hm / log(2.0), exp(n_hm), us_hm, sizeof(HLMStateO1), wg / ((double)nw * T));
        printf("  Harboria v0.1 (No Organ B)   | BPB=%5.3f | PPL=%6.2f | Organ-B Delta: %+.3f BPB\n\n",
               n_ab / log(2.0), exp(n_ab), (n_hm - n_ab) / log(2.0));
    }

    printf("--- Test 2: Online Within-Document Adaptation (T = 4096, 8 x 512B chunks) ---\n");
    for (int c = 0; c < 8; c++) {
        printf("  Chunk %d (bytes %4d..%4d) | RoPE-TF BPB=%5.3f | Harboria-v0.1 BPB=%5.3f (Delta=%+.3f)\n",
               c, c * 512, (c + 1) * 512 - 1,
               tf_chunks[c] / n_wins[4], hm_chunks[c] / n_wins[4],
               (hm_chunks[c] - tf_chunks[c]) / n_wins[4]);
    }

    /* Test 3: Zero-Prefill Cross-Session .hmem State Persistence */
    printf("\n--- Test 3: Zero-Prefill Cross-Session .hmem State Persistence (10 x 2048B docs) ---\n");
    double l_cold = 0.0, l_warm = 0.0;
    size_t stride2k = (va.len - 2049) / 10;
    for (int i = 0; i < 10; i++) {
        const uint8_t *doc = va.data + (size_t)i * stride2k;
        HLMStateO1 st1;
        hlm_eval_long(p_hm, doc, 1024, 0, NULL, &st1, NULL, NULL);

        /* Save 80.5 KB state to disk and reload in a fresh session */
        FILE *fs = fopen("checkpoints/session1.hmem", "wb");
        fwrite(&st1, sizeof(st1), 1, fs); fclose(fs);
        HLMStateO1 st_reloaded;
        FILE *fl = fopen("checkpoints/session1.hmem", "rb");
        if (fread(&st_reloaded, sizeof(st_reloaded), 1, fl) != 1) return 1;
        fclose(fl);

        l_cold += hlm_eval_long(p_hm, doc + 1024, 1024, 0, NULL, NULL, NULL, NULL);
        l_warm += hlm_eval_long(p_hm, doc + 1024, 1024, 0, &st_reloaded, NULL, NULL, NULL);
    }
    double nc = l_cold / 10.0, nw2 = l_warm / 10.0;
    printf("  Session 2 Cold (no state)        | BPB=%5.3f | PPL=%6.2f | Prefill=0 B\n", nc / log(2.0), exp(nc));
    printf("  Session 2 Warm (.hmem reloaded)  | BPB=%5.3f | PPL=%6.2f | State=%zu B (0 tokens re-prefilled, %+.3f BPB)\n",
           nw2 / log(2.0), exp(nw2), sizeof(HLMStateO1), (nw2 - nc) / log(2.0));

    free(kv); free(p_tf); free(p_hm); free(va.data);
    return 0;
}
