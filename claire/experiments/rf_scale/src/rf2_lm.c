/* rf2_lm.c — Register-Fabric Language Model v2 (scalable, zero-attention).
 *
 * L stacked blocks. Each block owns:
 *   - a register file M[K][m] updated by a learned soft-overwrite controller
 *     (write address softmax over K, gate g, value v) and read by
 *     content-addressed softmax over the K registers;
 *   - a recurrent working register h[H];
 *   - a tanh FFN with a residual connection.
 * No token-to-token attention, no KV cache. State per token is constant:
 *   L*(K*m + H) floats.
 *
 * Input: uint16 token IDs from a BPE-2048 vocabulary (data/train_tokens.bin,
 * data/test_tokens.bin: <uint64 n> then n uint16). Trained with BPTT + Adam.
 *
 * Build: gcc -O3 -march=native -fopenmp -o results/rf2_lm src/rf2_lm.c -lm
 * Usage: ./rf2_lm [steps] [lr] [seed]
 */
#include "common.h"

#ifndef V
#define V 2048
#endif
#ifndef D
#define D 192
#endif
#ifndef LAYERS
#define LAYERS 2
#endif
#ifndef K
#define K 64
#endif
#ifndef M
#define M 64
#endif
#ifndef H
#define H 128
#endif
#ifndef F
#define F 384
#endif
#ifndef T
#define T 128
#endif
#ifndef B
#define B 8
#endif
#define MAXV 2048

/* read operator: 0 = dot-product softmax (v2), 1 = sign/Hamming (Boolean) read
 * with straight-through gradients, 2 = hard max (tropical) with STE. */
#ifndef READ_MODE
#define READ_MODE 0
#endif
#ifndef RBETA
#define RBETA 8.0f
#endif

/* ---------------- parameter layout (flat arrays) ---------------- */
static float *P, *AM, *AV;
static _Thread_local float *G;
static size_t NP;

static size_t oE, oWo, obo;
static size_t lWa, lWg, lWv, lWq, lWhx, lWhr, lWhh, lWf1, lbf1, lWf2;
static size_t LSTRIDE;
static size_t LAYER_OFF[16];

static void layout(void) {
    size_t o = 0;
    oE = o; o += (size_t)V * D;
    oWo = o; o += (size_t)V * D;
    obo = o; o += V;
    size_t base = o;
    size_t ls = 0;
    lWa = ls; ls += (size_t)K * D;
    lWg = ls; ls += D;
    lWv = ls; ls += (size_t)M * D;
    lWq = ls; ls += (size_t)M * D;
    lWhx = ls; ls += (size_t)H * D;
    lWhr = ls; ls += (size_t)H * M;
    lWhh = ls; ls += (size_t)H * H;
    lWf1 = ls; ls += (size_t)F * (D + M + H);
    lbf1 = ls; ls += F;
    lWf2 = ls; ls += (size_t)D * F;
    LSTRIDE = ls;
    for (int l = 0; l < LAYERS; l++) LAYER_OFF[l] = base + (size_t)l * ls;
    NP = base + (size_t)LAYERS * ls;
    P = (float *)malloc(sizeof(float) * NP); G = (float *)calloc(NP, sizeof(float));
    AM = (float *)calloc(NP, sizeof(float)); AV = (float *)calloc(NP, sizeof(float));
    printf("params: %zu  (E %zu, out %zu, layer %zu x %d)\n", NP, (size_t)V * D, (size_t)V * D, ls, LAYERS);
}

static inline float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
static void softmax_(const float *x, float *y, int n) {
    float mx = x[0]; for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float s = 0; for (int i = 0; i < n; i++) { y[i] = expf(x[i] - mx); s += y[i]; }
    for (int i = 0; i < n; i++) y[i] /= s;
}
static inline float dot_(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }

/* ---------------- per-sample cache ---------------- */
typedef struct {
    float x[LAYERS][T][D];          /* block input */
    float sa[LAYERS][T][K], gs[LAYERS][T], vs[LAYERS][T][M], ps[LAYERS][T][K];
    float Mst[LAYERS][T][K][M];
    float qs[LAYERS][T][M], alpha[LAYERS][T][K], rs[LAYERS][T][M], hs[LAYERS][T][H];
    float scs[LAYERS][T][K], bsoft[LAYERS][T][K];
    float z[LAYERS][T][D + M + H], fact[LAYERS][T][F];
    float out_x[T][D];
    float probs[T][MAXV];
    int tok[T], tgt[T];
} Cache;
static _Thread_local Cache *C;

/* ---------------- forward one sample ---------------- */
static double fwd_one(const int *tokens, const int *targets) {
    static _Thread_local float Mstate[LAYERS][K][M], hprev[LAYERS][H];
    memset(Mstate, 0, sizeof(Mstate)); memset(hprev, 0, sizeof(hprev));
    double loss = 0;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t], tgt = targets[t];
        C->tok[t] = tok; C->tgt[t] = tgt;
        for (int l = 0; l < LAYERS; l++) {
            const size_t lo = LAYER_OFF[l];
            float *x = C->x[l][t];
            if (l == 0) { for (int j = 0; j < D; j++) x[j] = P[oE + (size_t)tok * D + j]; }
            /* write controller */
            float a[K], sa[K];
            for (int k = 0; k < K; k++) a[k] = dot_(P + lo + lWa + (size_t)k * D, x, D);
            softmax_(a, sa, K); for (int k = 0; k < K; k++) C->sa[l][t][k] = sa[k];
            float g = sigm_(dot_(P + lo + lWg, x, D)); C->gs[l][t] = g;
            float v[M];
            for (int i = 0; i < M; i++) { v[i] = tanhf(dot_(P + lo + lWv + (size_t)i * D, x, D)); C->vs[l][t][i] = v[i]; }
            for (int k = 0; k < K; k++) {
                float p = g * sa[k]; C->ps[l][t][k] = p;
                for (int i = 0; i < M; i++) Mstate[l][k][i] = (1.0f - p) * Mstate[l][k][i] + p * v[i];
            }
            for (int k = 0; k < K; k++) memcpy(C->Mst[l][t][k], Mstate[l][k], sizeof(float) * M);
            /* read */
            for (int i = 0; i < M; i++) C->qs[l][t][i] = dot_(P + lo + lWq + (size_t)i * D, x, D);
            float sc[K], al[K], sob[K];
            for (int k = 0; k < K; k++) {
#if READ_MODE == 1
                float s = 0;
                for (int i = 0; i < M; i++) s += (C->qs[l][t][i] >= 0 ? 1.0f : -1.0f) * (Mstate[l][k][i] >= 0 ? 1.0f : -1.0f);
                sc[k] = RBETA * 0.5f * (1.0f + s / (float)M);
#else
                sc[k] = dot_(C->qs[l][t], Mstate[l][k], M) / sqrtf((float)M);
#endif
            }
            softmax_(sc, sob, K);
            for (int k = 0; k < K; k++) C->bsoft[l][t][k] = sob[k];
#if READ_MODE == 2
            { int am = 0; for (int k = 1; k < K; k++) if (sc[k] > sc[am]) am = k;
              for (int k = 0; k < K; k++) al[k] = (k == am) ? 1.0f : 0.0f; }
#else
            for (int k = 0; k < K; k++) al[k] = sob[k];
#endif
            for (int k = 0; k < K; k++) C->alpha[l][t][k] = al[k];
            float r[M]; for (int i = 0; i < M; i++) r[i] = 0;
#if READ_MODE != 3
            for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) r[i] += al[k] * Mstate[l][k][i];
#endif
            for (int i = 0; i < M; i++) C->rs[l][t][i] = r[i];
            /* working register */
            float hcur[H];
            for (int i = 0; i < H; i++) {
                float u = dot_(P + lo + lWhx + (size_t)i * D, x, D)
                        + dot_(P + lo + lWhr + (size_t)i * M, r, M)
                        + dot_(P + lo + lWhh + (size_t)i * H, hprev[l], H);
                hcur[i] = tanhf(u); C->hs[l][t][i] = hcur[i];
            }
            memcpy(hprev[l], hcur, sizeof(hcur));
            /* FFN on z = [x; r; h] with residual */
            float *z = C->z[l][t];
            for (int j = 0; j < D; j++) z[j] = x[j];
            for (int i = 0; i < M; i++) z[D + i] = r[i];
            for (int i = 0; i < H; i++) z[D + M + i] = hcur[i];
            float f[F];
            for (int i = 0; i < F; i++) { f[i] = tanhf(P[lo + lbf1 + i] + dot_(P + lo + lWf1 + (size_t)i * (D + M + H), z, D + M + H)); C->fact[l][t][i] = f[i]; }
            if (l + 1 < LAYERS) {
                float *xn = C->x[l + 1][t];
                for (int j = 0; j < D; j++) {
                    float s = x[j];
                    const float *w = P + lo + lWf2 + (size_t)j * F;
                    for (int i = 0; i < F; i++) s += w[i] * f[i];
                    xn[j] = s;
                }
            } else {
                for (int j = 0; j < D; j++) {
                    float s = x[j];
                    const float *w = P + lo + lWf2 + (size_t)j * F;
                    for (int i = 0; i < F; i++) s += w[i] * f[i];
                    C->out_x[t][j] = s;
                }
            }
        }
        float logits[MAXV];
        for (int vv = 0; vv < V; vv++) logits[vv] = P[obo + vv] + dot_(P + oWo + (size_t)vv * D, C->out_x[t], D);
        softmax_(logits, C->probs[t], V);
        if (tgt >= 0) loss += -logf(C->probs[t][tgt] + 1e-12f);
    }
    return loss;
}

/* ---------------- backward one sample ---------------- */
static void bwd_one(float scale) {
    static _Thread_local float dM[LAYERS][K][M];
    static _Thread_local float dhcarry[LAYERS][H];
    memset(dM, 0, sizeof(dM)); memset(dhcarry, 0, sizeof(dhcarry));
    float dx_last[D]; memset(dx_last, 0, sizeof(dx_last));
    for (int t = T - 1; t >= 0; t--) {
        int tok = C->tok[t], tgt = C->tgt[t];
        /* output head */
        float dlog[MAXV];
        for (int vv = 0; vv < V; vv++) dlog[vv] = (C->probs[t][vv] - (vv == tgt ? 1.0f : 0.0f)) * scale;
        for (int vv = 0; vv < V; vv++) { G[obo + vv] += dlog[vv]; float *gw = G + oWo + (size_t)vv * D; for (int j = 0; j < D; j++) gw[j] += dlog[vv] * C->out_x[t][j]; }
        float dx_next[D];
        for (int j = 0; j < D; j++) { float s = 0; for (int vv = 0; vv < V; vv++) s += P[oWo + (size_t)vv * D + j] * dlog[vv]; dx_next[j] = s + dx_last[j]; }
        for (int l = LAYERS - 1; l >= 0; l--) {
            const size_t lo = LAYER_OFF[l];
            float *x = C->x[l][t];
            float dz[D + M + H]; memset(dz, 0, sizeof(dz));
            float df[F];
            for (int j = 0; j < D; j++) dz[j] += dx_next[j];   /* residual path */
            for (int i = 0; i < F; i++) {
                float s = 0; for (int j = 0; j < D; j++) s += P[lo + lWf2 + (size_t)j * F + i] * dx_next[j];
                df[i] = s * (1.0f - C->fact[l][t][i] * C->fact[l][t][i]);
            }
            for (int j = 0; j < D; j++) {
                float *gw = G + lo + lWf2 + (size_t)j * F;
                for (int i = 0; i < F; i++) gw[i] += dx_next[j] * C->fact[l][t][i];
            }
            for (int i = 0; i < F; i++) {
                G[lo + lbf1 + i] += df[i];
                float *gw = G + lo + lWf1 + (size_t)i * (D + M + H);
                for (int j = 0; j < D + M + H; j++) gw[j] += df[i] * C->z[l][t][j];
            }
            for (int j = 0; j < D + M + H; j++) { float s = 0; for (int i = 0; i < F; i++) s += P[lo + lWf1 + (size_t)i * (D + M + H) + j] * df[i]; dz[j] += s; }
            float dx[D], dr[M], dh[H];
            for (int j = 0; j < D; j++) dx[j] = dz[j];
            for (int i = 0; i < M; i++) dr[i] = dz[D + i];
            for (int i = 0; i < H; i++) dh[i] = dz[D + M + i] + dhcarry[l][i];
            float duh[H];
            for (int i = 0; i < H; i++) duh[i] = dh[i] * (1.0f - C->hs[l][t][i] * C->hs[l][t][i]);
            float dh_next[H]; memset(dh_next, 0, sizeof(dh_next));
            for (int i = 0; i < H; i++) {
                float *gx = G + lo + lWhx + (size_t)i * D, *gr = G + lo + lWhr + (size_t)i * M, *gh = G + lo + lWhh + (size_t)i * H;
                for (int j = 0; j < D; j++) { gx[j] += duh[i] * x[j]; dx[j] += P[lo + lWhx + (size_t)i * D + j] * duh[i]; }
                for (int j = 0; j < M; j++) { gr[j] += duh[i] * C->rs[l][t][j]; dr[j] += P[lo + lWhr + (size_t)i * M + j] * duh[i]; }
                if (t > 0) {
                    const float *hp = C->hs[l][t - 1];
                    for (int j = 0; j < H; j++) { gh[j] += duh[i] * hp[j]; dh_next[j] += P[lo + lWhh + (size_t)i * H + j] * duh[i]; }
                }
            }
            memcpy(dhcarry[l], dh_next, sizeof(dh_next));
            float dalpha[K], ds[K], dq[M];
            for (int k = 0; k < K; k++) dalpha[k] = dot_(dr, C->Mst[l][t][k], M);
            for (int i = 0; i < M; i++) dq[i] = 0;
            float dMtot[K][M];
            for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) dMtot[k][i] = dM[l][k][i];
#if READ_MODE == 0
            { float mean_a = 0; for (int k = 0; k < K; k++) mean_a += C->alpha[l][t][k] * dalpha[k];
              for (int k = 0; k < K; k++) ds[k] = C->alpha[l][t][k] * (dalpha[k] - mean_a);
              for (int i = 0; i < M; i++) { float s = 0; for (int k = 0; k < K; k++) s += ds[k] * C->Mst[l][t][k][i]; dq[i] = s / sqrtf((float)M); }
              for (int k = 0; k < K; k++) for (int i = 0; i < M; i++)
                  dMtot[k][i] += C->alpha[l][t][k] * dr[i] + ds[k] * C->qs[l][t][i] / sqrtf((float)M); }
#elif READ_MODE == 1
            { float mean_a = 0; for (int k = 0; k < K; k++) mean_a += C->bsoft[l][t][k] * dalpha[k];
              for (int k = 0; k < K; k++) ds[k] = C->bsoft[l][t][k] * (dalpha[k] - mean_a) * RBETA;
              for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) {
                  float sq = (C->qs[l][t][i] >= 0) ? 1.0f : -1.0f;
                  float sm = (C->Mst[l][t][k][i] >= 0) ? 1.0f : -1.0f;
                  dq[i] += ds[k] * sm / (2.0f * (float)M);
                  dMtot[k][i] += C->alpha[l][t][k] * dr[i] + ds[k] * sq / (2.0f * (float)M);
              } }
#elif READ_MODE == 2
            { float mean_a = 0; for (int k = 0; k < K; k++) mean_a += C->bsoft[l][t][k] * dalpha[k];
              for (int k = 0; k < K; k++) ds[k] = C->bsoft[l][t][k] * (dalpha[k] - mean_a);
              for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) {
                  dq[i] += ds[k] * C->Mst[l][t][k][i] / sqrtf((float)M);
                  dMtot[k][i] += C->alpha[l][t][k] * dr[i] + ds[k] * C->qs[l][t][i] / sqrtf((float)M);
              } }
#elif READ_MODE == 3
            /* no register read: r = 0, no gradient through the read */
            (void)dalpha; (void)ds; (void)dq;
#endif
            float dp[K], dv[M], dg = 0;
            for (int k = 0; k < K; k++) {
                float s = 0;
                for (int i = 0; i < M; i++) {
                    float mprev = (t == 0) ? 0.0f : C->Mst[l][t - 1][k][i];
                    s += dMtot[k][i] * (C->vs[l][t][i] - mprev);
                }
                dp[k] = s; dg += dp[k] * C->sa[l][t][k];
            }
            for (int i = 0; i < M; i++) { float s = 0; for (int k = 0; k < K; k++) s += C->ps[l][t][k] * dMtot[k][i]; dv[i] = s; }
            for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) dM[l][k][i] = (1.0f - C->ps[l][t][k]) * dMtot[k][i];
            float dsa[K], da[K], mean_da = 0;
            for (int k = 0; k < K; k++) { dsa[k] = dp[k] * C->gs[l][t]; mean_da += C->sa[l][t][k] * dsa[k]; }
            for (int k = 0; k < K; k++) da[k] = C->sa[l][t][k] * (dsa[k] - mean_da);
            float dug = dg * C->gs[l][t] * (1.0f - C->gs[l][t]);
            float duv[M]; for (int i = 0; i < M; i++) duv[i] = dv[i] * (1.0f - C->vs[l][t][i] * C->vs[l][t][i]);
            for (int k = 0; k < K; k++) {
                float *gw = G + lo + lWa + (size_t)k * D;
                for (int j = 0; j < D; j++) { gw[j] += da[k] * x[j]; dx[j] += P[lo + lWa + (size_t)k * D + j] * da[k]; }
            }
            for (int j = 0; j < D; j++) { G[lo + lWg + j] += dug * x[j]; dx[j] += P[lo + lWg + j] * dug; }
            for (int i = 0; i < M; i++) {
                float *gw = G + lo + lWv + (size_t)i * D;
                for (int j = 0; j < D; j++) { gw[j] += duv[i] * x[j]; dx[j] += P[lo + lWv + (size_t)i * D + j] * duv[i]; }
            }
            for (int i = 0; i < M; i++) {
                float *gw = G + lo + lWq + (size_t)i * D;
                for (int j = 0; j < D; j++) { gw[j] += dq[i] * x[j]; dx[j] += P[lo + lWq + (size_t)i * D + j] * dq[i]; }
            }
            if (l == 0) {
                for (int j = 0; j < D; j++) G[oE + (size_t)tok * D + j] += dx[j];
            } else {
                memcpy(dx_next, dx, sizeof(dx));
            }
        }
        (void)dx_last;
    }
}

static void init_params(rng_t *rng) {
    for (size_t i = 0; i < NP; i++) P[i] = 0.0f;
    float s = 0.05f;
    for (size_t i = 0; i < (size_t)V * D; i++) P[oE + i] = s * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)V * D; i++) P[oWo + i] = 0.02f * (float)rng_normal(rng);
    for (int l = 0; l < LAYERS; l++) {
        size_t lo = LAYER_OFF[l];
        for (size_t i = 0; i < lWf1; i++) P[lo + i] = s * (float)rng_normal(rng);
        for (size_t i = lWf1; i < lWf2; i++) P[lo + i] = s * (float)rng_normal(rng);
        for (size_t i = lWf2; i < LSTRIDE; i++) P[lo + i] = 0.02f * (float)rng_normal(rng);
    }
}

static int load_tokens(const char *path, unsigned short **out, long *n) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); return -1; }
    uint64_t nn = 0; if (fread(&nn, 8, 1, f) != 1) { fclose(f); return -1; }
    *out = (unsigned short *)malloc(sizeof(unsigned short) * (size_t)nn);
    if (fread(*out, 2, (size_t)nn, f) != (size_t)nn) { fclose(f); return -1; }
    fclose(f); *n = (long)nn; return 0;
}

#ifndef EVAL_TOK
#define EVAL_TOK 20480
#endif
static double eval_test(const unsigned short *ids, long n, double *tps) {
    if (n > EVAL_TOK) n = EVAL_TOK;
    double loss = 0; long cnt = 0; double t0 = now_sec();
    for (long st = 0; st + T + 1 <= n; st += T) {
        int toks[T + 1];
        for (int i = 0; i < T + 1; i++) toks[i] = ids[st + i];
        loss += fwd_one(toks, toks + 1);
        cnt += T;
    }
    if (tps) *tps = (double)cnt / (now_sec() - t0);
    return loss / (double)cnt / log(2.0);
}

static void gradcheck(const unsigned short *tr) {
    int toks[T + 1]; for (int i = 0; i < T + 1; i++) toks[i] = tr[i];
    double L0 = fwd_one(toks, toks + 1);
    memset(G, 0, sizeof(float) * NP);
    bwd_one(1.0f);
    float eps = 5e-3f;
    double sum_abs = 0; int cnt = 0; double worst = 0; int widx = -1;
    for (size_t idx = 0; idx < NP; idx += (NP / 200 + 1)) {
        float p0 = P[idx];
        P[idx] = p0 + eps; double L1 = fwd_one(toks, toks + 1);
        P[idx] = p0 - eps; double L2 = fwd_one(toks, toks + 1);
        P[idx] = p0;
        double num = (L1 - L2) / (2.0 * eps), ana = G[idx];
        double err = fabs(num - ana), rel = err / (fabs(num) + fabs(ana) + 1e-6);
        sum_abs += err; cnt++;
        if (err > 1e-3 && rel > worst) { worst = rel; widx = (int)idx; }
    }
    printf("gradcheck: samples %d mean_abs=%.5f worst_rel=%.3f at %d (L0=%.3f)\n", cnt, sum_abs / cnt, worst, widx, L0);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "gradcheck") == 0) {
        unsigned short *tr, *te; long ntr, nte;
        if (load_tokens("data/train_tokens.bin", &tr, &ntr) || load_tokens("data/test_tokens.bin", &te, &nte)) return 1;
        layout(); rng_t rng; rng_seed(&rng, 1); init_params(&rng); C = (Cache *)malloc(sizeof(Cache));
        gradcheck(tr); return 0;
    }
    if (argc > 1 && strcmp(argv[1], "eval") == 0) {
        unsigned short *tr, *te; long ntr, nte;
        if (load_tokens("data/train_tokens.bin", &tr, &ntr) || load_tokens("data/test_tokens.bin", &te, &nte)) return 1;
        layout(); C = (Cache *)malloc(sizeof(Cache));
        FILE *f = fopen(argv[2], "rb");
        if (!f) { perror(argv[2]); return 1; }
        if (fread(P, sizeof(float), NP, f) != NP) { fprintf(stderr, "short read\n"); return 1; }
        fclose(f);
        long lim = argc > 3 ? atol(argv[3]) : nte;
        double tps = 0;
        double bpt = eval_test(te, lim, &tps);
        printf("EVAL %s: %.4f bits/token over %ld tokens (%.0f tok/s)\n", argv[2], bpt, lim > EVAL_TOK ? EVAL_TOK : lim, tps);
        return 0;
    }
    int steps = argc > 1 ? atoi(argv[1]) : 2000;
    float lr0 = argc > 2 ? (float)atof(argv[2]) : 3e-3f;
    uint64_t seed = argc > 3 ? strtoull(argv[3], NULL, 10) : 1;
    unsigned short *tr, *te; long ntr, nte;
    if (load_tokens("data/train_tokens.bin", &tr, &ntr) || load_tokens("data/test_tokens.bin", &te, &nte)) return 1;
    printf("train tokens %ld, test tokens %ld\n", ntr, nte);
    layout();
    rng_t rng; rng_seed(&rng, seed); init_params(&rng);
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    if (nthreads > 8) nthreads = 8;
#endif
    Cache *Cth[8]; float *Gth[8];
    for (int th = 0; th < nthreads; th++) { Cth[th] = (Cache *)malloc(sizeof(Cache)); Gth[th] = (float *)calloc(NP, sizeof(float)); }
    float *Gmain = (float *)calloc(NP, sizeof(float));
    C = Cth[0]; G = Gmain;
    double best = 1e9;
    for (int step = 1; step <= steps; step++) {
        memset(Gmain, 0, sizeof(float) * NP);
        double trloss = 0;
        long starts[64];
        for (int b = 0; b < B; b++) starts[b] = (long)(rng_next(&rng) % (uint64_t)(ntr - T - 2));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:trloss)
#endif
        for (int b = 0; b < B; b++) {
            int th = 0;
#ifdef _OPENMP
            th = omp_get_thread_num(); if (th >= nthreads) th = 0;
#endif
            C = Cth[th]; G = Gth[th];
            memset(G, 0, sizeof(float) * NP);
            int toks[T + 1];
            for (int i = 0; i < T + 1; i++) toks[i] = tr[starts[b] + i];
            trloss += fwd_one(toks, toks + 1);
            bwd_one(1.0f / (float)(B * T));
        }
        C = Cth[0]; G = Gmain;
        for (int th = 0; th < nthreads; th++) for (size_t i = 0; i < NP; i++) Gmain[i] += Gth[th][i];
        trloss /= (double)(B * T);
        double gn = 0; for (size_t i = 0; i < NP; i++) gn += (double)Gmain[i] * Gmain[i];
        gn = sqrt(gn); float gsc = gn > 1.0 ? (float)(1.0 / gn) : 1.0f;
        float lr = lr0 * (1.0f - 0.7f * (float)step / (float)steps);
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
        for (size_t i = 0; i < NP; i++) {
            float g = Gmain[i] * gsc;
            AM[i] = b1 * AM[i] + (1 - b1) * g; AV[i] = b2 * AV[i] + (1 - b2) * g * g;
            P[i] -= lr * (AM[i] / bc1) / (sqrtf(AV[i] / bc2) + eps);
        }
        if (step % 50 == 0 || step == 1) {
            double te_bpt = eval_test(te, nte, NULL);
            printf("step %5d  train %.4f bpt  test %.4f bpt\n", step, trloss / log(2.0), te_bpt);
            fflush(stdout);
            if (te_bpt < best) best = te_bpt;
        }
    }
    double tps = 0; double final_bpt = eval_test(te, nte, &tps);
    printf("FINAL: test %.4f bits/token  (%.0f tok/s eval)  params %zu\n", final_bpt, tps, NP);
    /* save weights for later evaluation */
    {
        char path[256];
        snprintf(path, sizeof(path), "results/rf2_%zu_s%llu.bin", NP, (unsigned long long)seed);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(P, sizeof(float), NP, f); fclose(f); printf("saved %s\n", path); }
    }
    return 0;
}
