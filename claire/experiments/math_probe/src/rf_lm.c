/* rf_lm.c — Register-Fabric Language Model (RF-LM) — zero-attention architecture.
 *
 * The context state is two coupled memories, updated by a learned controller:
 *   1. a small REGISTER FILE (K slots x m floats) written by explicit soft
 *      overwrite (supersession) and read by content-addressed lookup;
 *   2. a recurrent WORKING REGISTER h (H floats).
 * No token-to-token attention, no KV cache, no Transformer block.
 *
 * Per token x = E[tok]:
 *   write address a = Wa x + ba -> sa = softmax(a)        (K)
 *   write gate    g = sigmoid(Wg x + bg)                  (1)
 *   write value   v = tanh(Wv x + bv)                     (m)
 *   M_k <- (1 - g*sa_k) M_k + (g*sa_k) v                   (soft overwrite)
 *   read query    q = Wq x                                (m)
 *   alpha_k = softmax_k( q . M_k / sqrt(m) )              (K)
 *   r = sum_k alpha_k M_k                                 (m)
 *   h_t = tanh(Whx x + Whr r + Whh h_{t-1} + bh)          (H)
 *   z = [r ; h_t ; x]
 *   f = tanh(Wf z + bf)                                   (F)
 *   logits = Wo f + bo                                    (V)
 *
 * Trained end-to-end with BPTT + Adam.
 * Build: gcc -O3 -march=native -o results/rf_lm src/rf_lm.c -lm
 * Usage: ./rf_lm [train] [test] [steps] [lr] [seed]
 *        ./rf_lm gradcheck
 */
#include "common.h"

#ifndef D
#define D 64
#endif
#ifndef K
#define K 32
#endif
#ifndef M
#define M 32
#endif
#ifndef H
#define H 64
#endif
#ifndef F
#define F 128
#endif
#ifndef T
#define T 64
#endif
#ifndef B
#define B 8
#endif
#define MAXV 256

static int vmap[256], vrev[MAXV], V;

static int load_file(const char *path, unsigned char **out, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    *out = (unsigned char *)malloc((size_t)n + 1);
    if (fread(*out, 1, (size_t)n, f) != (size_t)n) { fclose(f); return -1; }
    fclose(f); (*out)[n] = 0; *len = n; return 0;
}
static void build_vocab(const unsigned char *tr, long ntr, const unsigned char *te, long nte) {
    int seen[256] = {0};
    for (long i = 0; i < ntr; i++) seen[tr[i]] = 1;
    for (long i = 0; i < nte; i++) seen[te[i]] = 1;
    V = 0; for (int b = 0; b < 256; b++) if (seen[b]) { vmap[b] = V; vrev[V] = b; V++; }
}
static int *to_ids(const unsigned char *s, long n) {
    int *ids = (int *)malloc(sizeof(int) * (size_t)n);
    for (long i = 0; i < n; i++) ids[i] = vmap[s[i]];
    return ids;
}

static float *P, *G, *AM, *AV;
static size_t off_E, off_Wa, off_ba, off_Wg, off_bg, off_Wv, off_bv, off_Wq;
static size_t off_Whx, off_Whr, off_Whh, off_bh, off_Wf, off_bf, off_Wo, off_bo, NP;

static void layout(void) {
    size_t o = 0;
    off_E = o; o += (size_t)V * D;
    off_Wa = o; o += (size_t)K * D; off_ba = o; o += K;
    off_Wg = o; o += D; off_bg = o; o += 1;
    off_Wv = o; o += (size_t)M * D; off_bv = o; o += M;
    off_Wq = o; o += (size_t)M * D;
    off_Whx = o; o += (size_t)H * D;
    off_Whr = o; o += (size_t)H * M;
    off_Whh = o; o += (size_t)H * H;
    off_bh = o; o += H;
    off_Wf = o; o += (size_t)F * (M + H + D);
    off_bf = o; o += F;
    off_Wo = o; o += (size_t)V * F;
    off_bo = o; o += V;
    NP = o;
    P = (float *)malloc(sizeof(float) * NP); G = (float *)calloc(NP, sizeof(float));
    AM = (float *)calloc(NP, sizeof(float)); AV = (float *)calloc(NP, sizeof(float));
    printf("params: %zu\n", NP);
}

#define PE (P + off_E)
#define PWa (P + off_Wa)
#define Pba (P + off_ba)
#define PWg (P + off_Wg)
#define PbgS (P[off_bg])
#define PWv (P + off_Wv)
#define Pbv (P + off_bv)
#define PWq (P + off_Wq)
#define PWhx (P + off_Whx)
#define PWhr (P + off_Whr)
#define PWhh (P + off_Whh)
#define Pbh (P + off_bh)
#define PWf (P + off_Wf)
#define Pbf (P + off_bf)
#define PWo (P + off_Wo)
#define Pbo (P + off_bo)
#define GE (G + off_E)
#define GWa (G + off_Wa)
#define Gba (G + off_ba)
#define GWg (G + off_Wg)
#define GbgS (G[off_bg])
#define GWv (G + off_Wv)
#define Gbv (G + off_bv)
#define GWq (G + off_Wq)
#define GWhx (G + off_Whx)
#define GWhr (G + off_Whr)
#define GWhh (G + off_Whh)
#define Gbh (G + off_bh)
#define GWf (G + off_Wf)
#define Gbf (G + off_bf)
#define GWo (G + off_Wo)
#define Gbo (G + off_bo)

static inline float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
static void softmax_(const float *x, float *y, int n) {
    float mx = x[0]; for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float s = 0; for (int i = 0; i < n; i++) { y[i] = expf(x[i] - mx); s += y[i]; }
    for (int i = 0; i < n; i++) y[i] /= s;
}
static inline float dot_(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }

#define ZD (M + H + D)

typedef struct {
    float xs[T][D], sa[T][K], gs[T], vs[T][M], ps[T][K], Mst[T][K][M];
    float qs[T][M], alpha[T][K], rs[T][M], hs[T][H];
    float z[T][ZD], fact[T][F], probs[T][MAXV];
    int tok[T], tgt[T];
} Cache;
static Cache *C;

static int g_carry = 0;
static float g_carry_M[K][M], g_carry_h[H];

static double fwd_seq(const int *tokens, const int *targets) {
    static float Mstate[K][M], hprev[H], hcur[H];
    if (g_carry) { memcpy(Mstate, g_carry_M, sizeof(Mstate)); memcpy(hprev, g_carry_h, sizeof(hprev)); }
    else { memset(Mstate, 0, sizeof(Mstate)); memset(hprev, 0, sizeof(hprev)); }
    double loss = 0;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t], tgt = targets[t];
        C->tok[t] = tok; C->tgt[t] = tgt;
        for (int j = 0; j < D; j++) C->xs[t][j] = PE[tok * D + j];
        const float *x = C->xs[t];
        /* write */
        float a[K], sa[K];
        for (int k = 0; k < K; k++) a[k] = Pba[k] + dot_(PWa + k * D, x, D);
        softmax_(a, sa, K); for (int k = 0; k < K; k++) C->sa[t][k] = sa[k];
        float g = sigm_(PbgS + dot_(PWg, x, D)); C->gs[t] = g;
        float v[M], uv[M];
        for (int i = 0; i < M; i++) { uv[i] = Pbv[i] + dot_(PWv + i * D, x, D); v[i] = tanhf(uv[i]); C->vs[t][i] = v[i]; }
        for (int k = 0; k < K; k++) {
            float p = g * sa[k]; C->ps[t][k] = p;
            for (int i = 0; i < M; i++) Mstate[k][i] = (1.0f - p) * Mstate[k][i] + p * v[i];
        }
        for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) C->Mst[t][k][i] = Mstate[k][i];
        /* read */
        for (int i = 0; i < M; i++) C->qs[t][i] = dot_(PWq + i * D, x, D);
        float sc[K], al[K];
        for (int k = 0; k < K; k++) sc[k] = dot_(C->qs[t], Mstate[k], M) / sqrtf((float)M);
        softmax_(sc, al, K); for (int k = 0; k < K; k++) C->alpha[t][k] = al[k];
        float r[M]; for (int i = 0; i < M; i++) r[i] = 0;
        for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) r[i] += al[k] * Mstate[k][i];
        for (int i = 0; i < M; i++) C->rs[t][i] = r[i];
        /* recurrent working register */
        float uh[H];
        for (int i = 0; i < H; i++) {
            uh[i] = Pbh[i] + dot_(PWhx + i * D, x, D) + dot_(PWhr + i * M, r, M) + dot_(PWhh + i * H, hprev, H);
            hcur[i] = tanhf(uh[i]); C->hs[t][i] = hcur[i];
        }
        memcpy(hprev, hcur, sizeof(hcur));
        /* output MLP */
        float *z = C->z[t];
        for (int i = 0; i < M; i++) z[i] = r[i];
        for (int i = 0; i < H; i++) z[M + i] = C->hs[t][i];
        for (int j = 0; j < D; j++) z[M + H + j] = x[j];
        for (int i = 0; i < F; i++) C->fact[t][i] = tanhf(Pbf[i] + dot_(PWf + i * ZD, z, ZD));
        float logits[MAXV];
        for (int vv = 0; vv < V; vv++) logits[vv] = Pbo[vv] + dot_(PWo + vv * F, C->fact[t], F);
        softmax_(logits, C->probs[t], V);
        if (tgt >= 0) loss += -logf(C->probs[t][tgt] + 1e-12f);
    }
    if (g_carry) { memcpy(g_carry_M, Mstate, sizeof(Mstate)); memcpy(g_carry_h, hprev, sizeof(hprev)); }
    return loss;
}

static void bwd_seq(float scale) {
    static float dM[K][M], dMprev[K][M];
    float dhcarry[H]; memset(dhcarry, 0, sizeof(dhcarry));
    memset(dM, 0, sizeof(dM));
    for (int t = T - 1; t >= 0; t--) {
        int tok = C->tok[t], tgt = C->tgt[t];
        const float *x = C->xs[t];
        /* output MLP backward */
        float dlog[MAXV];
        for (int vv = 0; vv < V; vv++) dlog[vv] = (C->probs[t][vv] - (vv == tgt ? 1.0f : 0.0f)) * scale;
        for (int vv = 0; vv < V; vv++) {
            Gbo[vv] += dlog[vv]; float *gw = GWo + vv * F;
            for (int i = 0; i < F; i++) gw[i] += dlog[vv] * C->fact[t][i];
        }
        float dfact[F];
        for (int i = 0; i < F; i++) {
            float s = 0; for (int vv = 0; vv < V; vv++) s += PWo[vv * F + i] * dlog[vv];
            dfact[i] = s;
        }
        float dz[ZD];
        for (int j = 0; j < ZD; j++) dz[j] = 0;
        for (int i = 0; i < F; i++) {
            float dfp = dfact[i] * (1.0f - C->fact[t][i] * C->fact[t][i]);
            Gbf[i] += dfp; float *gw = GWf + i * ZD;
            for (int j = 0; j < ZD; j++) { gw[j] += dfp * C->z[t][j]; dz[j] += PWf[i * ZD + j] * dfp; }
        }
        float dr[M], dh_out[H], dx[D];
        for (int i = 0; i < M; i++) dr[i] = dz[i];
        for (int i = 0; i < H; i++) dh_out[i] = dz[M + i];
        for (int j = 0; j < D; j++) dx[j] = dz[M + H + j];
        /* hidden state backward */
        float duh[H];
        for (int i = 0; i < H; i++) duh[i] = (dh_out[i] + dhcarry[i]) * (1.0f - C->hs[t][i] * C->hs[t][i]);
        float dh_next[H]; memset(dh_next, 0, sizeof(dh_next));
        for (int i = 0; i < H; i++) {
            Gbh[i] += duh[i];
            float *gx = GWhx + i * D, *gr = GWhr + i * M, *gh = GWhh + i * H;
            for (int j = 0; j < D; j++) { gx[j] += duh[i] * x[j]; dx[j] += PWhx[i * D + j] * duh[i]; }
            for (int j = 0; j < M; j++) { gr[j] += duh[i] * C->rs[t][j]; dr[j] += PWhr[i * M + j] * duh[i]; }
            const float *hprev = (t == 0) ? NULL : C->hs[t - 1];
            for (int j = 0; j < H; j++) {
                if (t > 0) { gh[j] += duh[i] * hprev[j]; dh_next[j] += PWhh[i * H + j] * duh[i]; }
            }
        }
        memcpy(dhcarry, dh_next, sizeof(dhcarry));
        /* read backward */
        float dalpha[K], ds[K];
        for (int k = 0; k < K; k++) dalpha[k] = dot_(dr, C->Mst[t][k], M);
        float mean_a = 0; for (int k = 0; k < K; k++) mean_a += C->alpha[t][k] * dalpha[k];
        for (int k = 0; k < K; k++) ds[k] = C->alpha[t][k] * (dalpha[k] - mean_a);
        float dq[M];
        for (int i = 0; i < M; i++) {
            float s = 0; for (int k = 0; k < K; k++) s += ds[k] * C->Mst[t][k][i];
            dq[i] = s / sqrtf((float)M);
        }
        float dMtot[K][M];
        for (int k = 0; k < K; k++) for (int i = 0; i < M; i++)
            dMtot[k][i] = dM[k][i] + C->alpha[t][k] * dr[i] + ds[k] * C->qs[t][i] / sqrtf((float)M);
        /* update backward */
        float dp[K], dv[M], dg = 0;
        for (int k = 0; k < K; k++) {
            float s = 0;
            for (int i = 0; i < M; i++) {
                float mprev = (t == 0) ? 0.0f : C->Mst[t - 1][k][i];
                s += dMtot[k][i] * (C->vs[t][i] - mprev);
            }
            dp[k] = s; dg += dp[k] * C->sa[t][k];
        }
        for (int i = 0; i < M; i++) { float s = 0; for (int k = 0; k < K; k++) s += C->ps[t][k] * dMtot[k][i]; dv[i] = s; }
        for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) dMprev[k][i] = (1.0f - C->ps[t][k]) * dMtot[k][i];
        /* write-controller backward */
        float dsa[K], da[K], mean_da = 0;
        for (int k = 0; k < K; k++) { dsa[k] = dp[k] * C->gs[t]; mean_da += C->sa[t][k] * dsa[k]; }
        for (int k = 0; k < K; k++) da[k] = C->sa[t][k] * (dsa[k] - mean_da);
        float dug = dg * C->gs[t] * (1.0f - C->gs[t]);
        float duv[M]; for (int i = 0; i < M; i++) duv[i] = dv[i] * (1.0f - C->vs[t][i] * C->vs[t][i]);
        for (int k = 0; k < K; k++) {
            Gba[k] += da[k]; float *gw = GWa + k * D;
            for (int j = 0; j < D; j++) { gw[j] += da[k] * x[j]; dx[j] += PWa[k * D + j] * da[k]; }
        }
        GbgS += dug;
        for (int j = 0; j < D; j++) { GWg[j] += dug * x[j]; dx[j] += PWg[j] * dug; }
        for (int i = 0; i < M; i++) {
            Gbv[i] += duv[i]; float *gw = GWv + i * D;
            for (int j = 0; j < D; j++) { gw[j] += duv[i] * x[j]; dx[j] += PWv[i * D + j] * duv[i]; }
        }
        for (int i = 0; i < M; i++) {
            float *gw = GWq + i * D;
            for (int j = 0; j < D; j++) { gw[j] += dq[i] * x[j]; dx[j] += PWq[i * D + j] * dq[i]; }
        }
        for (int j = 0; j < D; j++) GE[tok * D + j] += dx[j];
        memcpy(dM, dMprev, sizeof(dM));
    }
}

/* single-step sampling with carried state */
static int sample_next(int tok, float *Mst, float *h, rng_t *rng, float temp) {
    float x[D]; for (int j = 0; j < D; j++) x[j] = PE[tok * D + j];
    float a[K], sa[K]; for (int k = 0; k < K; k++) a[k] = Pba[k] + dot_(PWa + k * D, x, D);
    softmax_(a, sa, K);
    float g = sigm_(PbgS + dot_(PWg, x, D));
    float v[M]; for (int i = 0; i < M; i++) v[i] = tanhf(Pbv[i] + dot_(PWv + i * D, x, D));
    for (int k = 0; k < K; k++) { float p = g * sa[k]; for (int i = 0; i < M; i++) Mst[k * M + i] = (1.0f - p) * Mst[k * M + i] + p * v[i]; }
    float q[M]; for (int i = 0; i < M; i++) q[i] = dot_(PWq + i * D, x, D);
    float sc[K], al[K]; for (int k = 0; k < K; k++) sc[k] = dot_(q, Mst + k * M, M) / sqrtf((float)M);
    softmax_(sc, al, K);
    float r[M]; for (int i = 0; i < M; i++) r[i] = 0;
    for (int k = 0; k < K; k++) for (int i = 0; i < M; i++) r[i] += al[k] * Mst[k * M + i];
    float hn[H];
    for (int i = 0; i < H; i++) hn[i] = tanhf(Pbh[i] + dot_(PWhx + i * D, x, D) + dot_(PWhr + i * M, r, M) + dot_(PWhh + i * H, h, H));
    memcpy(h, hn, sizeof(hn));
    float z[ZD]; for (int i = 0; i < M; i++) z[i] = r[i]; for (int i = 0; i < H; i++) z[M + i] = hn[i]; for (int j = 0; j < D; j++) z[M + H + j] = x[j];
    float f[F]; for (int i = 0; i < F; i++) f[i] = tanhf(Pbf[i] + dot_(PWf + i * ZD, z, ZD));
    float logits[MAXV];
    for (int vv = 0; vv < V; vv++) logits[vv] = Pbo[vv] + dot_(PWo + vv * F, f, F);
    float mx = logits[0]; for (int vv = 1; vv < V; vv++) if (logits[vv] > mx) mx = logits[vv];
    float sum = 0; for (int vv = 0; vv < V; vv++) { logits[vv] = expf((logits[vv] - mx) / temp); sum += logits[vv]; }
    float u = (float)rng_u01(rng) * sum, acc = 0;
    for (int vv = 0; vv < V; vv++) { acc += logits[vv]; if (acc >= u) return vv; }
    return V - 1;
}

/* evaluate test bits/char with state reset every `chunk` chars (0 = never reset) */
static double eval_test(const int *ids, long n, int chunk, double *tokens_per_sec) {
    double loss = 0; long cnt = 0; int pos_in_chunk = 0;
    double t0 = now_sec();
    if (chunk == 0) { memset(g_carry_M, 0, sizeof(g_carry_M)); memset(g_carry_h, 0, sizeof(g_carry_h)); g_carry = 1; }
    else g_carry = 0;
    for (long st = 0; st + T + 1 <= n; st += T) {
        if (chunk > 0 && pos_in_chunk == 0) { memset(g_carry_M, 0, sizeof(g_carry_M)); memset(g_carry_h, 0, sizeof(g_carry_h)); g_carry = 1; }
        loss += fwd_seq(ids + st, ids + st + 1);
        cnt += T; pos_in_chunk += T;
        if (chunk > 0 && pos_in_chunk >= chunk) pos_in_chunk = 0;
    }
    g_carry = 0;
    if (tokens_per_sec) *tokens_per_sec = (double)cnt / (now_sec() - t0);
    return loss / (double)cnt / log(2.0);
}

static void gradcheck(const int *tri) {
    long st = 0;
    double L0 = fwd_seq(tri + st, tri + st + 1);
    memset(G, 0, sizeof(float) * NP);
    bwd_seq(1.0f);
    float eps = 5e-3f;
    double sum_abs = 0; int cnt = 0; double worst = 0; int widx = -1;
    for (size_t idx = 0; idx < NP; idx += (NP / 300 + 1)) {
        float p0 = P[idx];
        P[idx] = p0 + eps; double L1 = fwd_seq(tri + st, tri + st + 1);
        P[idx] = p0 - eps; double L2 = fwd_seq(tri + st, tri + st + 1);
        P[idx] = p0;
        double num = (L1 - L2) / (2.0 * eps), ana = G[idx];
        double err = fabs(num - ana), rel = err / (fabs(num) + fabs(ana) + 1e-6);
        sum_abs += err; cnt++;
        if (err > 1e-3 && rel > worst) { worst = rel; widx = (int)idx; }
    }
    printf("gradcheck: samples %d mean_abs=%.5f worst_rel=%.3f at %d (L0=%.3f)\n", cnt, sum_abs / cnt, worst, widx, L0);
}

static void init_params(rng_t *rng) {
    for (size_t i = 0; i < NP; i++) P[i] = 0.0f;
    for (size_t i = 0; i < (size_t)V * D; i++) PE[i] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)K * D; i++) PWa[i] = 0.05f * (float)rng_normal(rng);
    for (int j = 0; j < D; j++) PWg[j] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)M * D; i++) { PWv[i] = 0.05f * (float)rng_normal(rng); PWq[i] = 0.05f * (float)rng_normal(rng); }
    for (size_t i = 0; i < (size_t)H * D; i++) PWhx[i] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)H * M; i++) PWhr[i] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)H * H; i++) PWhh[i] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)F * ZD; i++) PWf[i] = 0.05f * (float)rng_normal(rng);
    for (size_t i = 0; i < (size_t)V * F; i++) PWo[i] = 0.05f * (float)rng_normal(rng);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "gradcheck") == 0) {
        unsigned char *tr, *te; long ntr, nte;
        if (load_file("data/english_train.txt", &tr, &ntr) || load_file("data/english_test.txt", &te, &nte)) return 1;
        build_vocab(tr, ntr, te, nte); int *tri = to_ids(tr, ntr); layout();
        rng_t rng; rng_seed(&rng, 1); init_params(&rng); C = (Cache *)malloc(sizeof(Cache));
        gradcheck(tri); return 0;
    }
    const char *trf = argc > 1 ? argv[1] : "data/english_train.txt";
    const char *tef = argc > 2 ? argv[2] : "data/english_test.txt";
    int steps = argc > 3 ? atoi(argv[3]) : 4000;
    float lr0 = argc > 4 ? (float)atof(argv[4]) : 2e-3f;
    uint64_t seed = argc > 5 ? strtoull(argv[5], NULL, 10) : 1;

    unsigned char *tr, *te; long ntr, nte;
    if (load_file(trf, &tr, &ntr) || load_file(tef, &te, &nte)) return 1;
    build_vocab(tr, ntr, te, nte);
    printf("vocab=%d train=%ld test=%ld\n", V, ntr, nte);
    int *tri = to_ids(tr, ntr), *tei = to_ids(te, nte);
    layout();
    rng_t rng; rng_seed(&rng, seed); init_params(&rng);
    C = (Cache *)malloc(sizeof(Cache));

    double best = 1e9;
    for (int step = 1; step <= steps; step++) {
        memset(G, 0, sizeof(float) * NP);
        double trloss = 0;
        for (int b = 0; b < B; b++) {
            long st = (long)(rng_next(&rng) % (uint64_t)(ntr - T - 1));
            trloss += fwd_seq(tri + st, tri + st + 1);
            bwd_seq(1.0f / (float)(B * T));
        }
        trloss /= (double)(B * T);
        double gn = 0; for (size_t i = 0; i < NP; i++) gn += (double)G[i] * G[i];
        gn = sqrt(gn); float gscale = gn > 5.0 ? (float)(5.0 / gn) : 1.0f;
        float lr = lr0 * (1.0f - 0.7f * (float)step / (float)steps);
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
        for (size_t i = 0; i < NP; i++) {
            float g = G[i] * gscale;
            AM[i] = b1 * AM[i] + (1 - b1) * g;
            AV[i] = b2 * AV[i] + (1 - b2) * g * g;
            float mh = AM[i] / bc1, vh = AV[i] / bc2;
            P[i] -= lr * mh / (sqrtf(vh) + eps);
        }
        if (step % 250 == 0 || step == 1) {
            double te64 = eval_test(tei, nte, 64, NULL);
            double te192 = eval_test(tei, nte, 192, NULL);
            double tecont = eval_test(tei, nte, 0, NULL);
            double tr_bpc = trloss / log(2.0);
            if (te64 < best) best = te64;
            printf("step %5d  train %.4f | test64 %.4f  test192 %.4f  cont %.4f bpc\n", step, tr_bpc, te64, te192, tecont);
            fflush(stdout);
        }
    }
    double tps = 0;
    double f64 = eval_test(tei, nte, 64, NULL), f192 = eval_test(tei, nte, 192, NULL), fcont = eval_test(tei, nte, 0, &tps);
    printf("FINAL: test64 %.4f  test192 %.4f  continuous %.4f bpc  |  %.0f chars/sec eval  |  params %zu\n", f64, f192, fcont, tps, NP);
    printf("best test64 bpc: %.4f\n", best);

    {
        const char *prompt = "The ";
        float Mst[K * M]; memset(Mst, 0, sizeof(Mst));
        float h[H]; memset(h, 0, sizeof(h));
        rng_t gr; rng_seed(&gr, 42);
        printf("\n--- sample (T=0.9) ---\n%s", prompt);
        int cur = vmap[(unsigned char)prompt[0]];
        for (int i = 1; i < 4; i++) { (void)sample_next(cur, Mst, h, &gr, 0.9f); cur = vmap[(unsigned char)prompt[i]]; }
        for (int i = 0; i < 300; i++) { printf("%c", vrev[cur]); cur = sample_next(cur, Mst, h, &gr, 0.9f); }
        printf("\n--- end sample ---\n");
    }
    return 0;
}
