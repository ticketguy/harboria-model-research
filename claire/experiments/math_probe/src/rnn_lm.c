/* rnn_lm.c — plain Elman RNN character LM baseline for comparison with RF-LM.
 * h_t = tanh(Whx x_t + Whh h_{t-1} + bh), logits = Wo h_t + bo. No attention,
 * no register file. Same data, same T/B/Adam/eval protocol as rf_lm.c.
 * Build: gcc -O3 -march=native -o results/rnn_lm src/rnn_lm.c -lm
 */
#include "common.h"

#define H 64
#define T 64
#define B 8
#define MAXV 256

static int vmap[256], vrev[MAXV], V;
static int load_file(const char *path, unsigned char **out, long *len) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); return -1; }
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
static int *to_ids(const unsigned char *s, long n) { int *ids = (int *)malloc(sizeof(int) * (size_t)n); for (long i = 0; i < n; i++) ids[i] = vmap[s[i]]; return ids; }

static float *P, *G, *AM, *AV;
static size_t oE, oWhx, oWhh, obh, oWo, obo, NP;
static void layout(void) {
    size_t o = 0; oE = o; o += (size_t)V * H; oWhx = o; o += (size_t)H * H; oWhh = o; o += (size_t)H * H;
    obh = o; o += H; oWo = o; o += (size_t)V * H; obo = o; o += V; NP = o;
    P = (float *)malloc(sizeof(float) * NP); G = (float *)calloc(NP, sizeof(float));
    AM = (float *)calloc(NP, sizeof(float)); AV = (float *)calloc(NP, sizeof(float));
    printf("params: %zu\n", NP);
}
#define PE (P + oE)
#define PWhx (P + oWhx)
#define PWhh (P + oWhh)
#define Pbh (P + obh)
#define PWo (P + oWo)
#define Pbo (P + obo)
#define GE (G + oE)
#define GWhx (G + oWhx)
#define GWhh (G + oWhh)
#define Gbh (G + obh)
#define GWo (G + oWo)
#define Gbo (G + obo)
static inline float dot_(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
static void softmax_(const float *x, float *y, int n) {
    float mx = x[0]; for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float s = 0; for (int i = 0; i < n; i++) { y[i] = expf(x[i] - mx); s += y[i]; }
    for (int i = 0; i < n; i++) y[i] /= s;
}

typedef struct { float xs[T][H], hs[T][H], probs[T][MAXV]; int tok[T], tgt[T]; } Cache;
static Cache *C;
static int g_carry = 0; static float g_carry_h[H];

static double fwd_seq(const int *tokens, const int *targets) {
    static float hprev[H], hcur[H];
    if (g_carry) memcpy(hprev, g_carry_h, sizeof(hprev)); else memset(hprev, 0, sizeof(hprev));
    double loss = 0;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t], tgt = targets[t]; C->tok[t] = tok; C->tgt[t] = tgt;
        for (int j = 0; j < H; j++) C->xs[t][j] = PE[tok * H + j];
        for (int i = 0; i < H; i++) hcur[i] = tanhf(Pbh[i] + dot_(PWhx + i * H, C->xs[t], H) + dot_(PWhh + i * H, hprev, H));
        memcpy(hprev, hcur, sizeof(hcur));
        for (int i = 0; i < H; i++) C->hs[t][i] = hcur[i];
        float logits[MAXV];
        for (int v = 0; v < V; v++) logits[v] = Pbo[v] + dot_(PWo + v * H, hcur, H);
        softmax_(logits, C->probs[t], V);
        if (tgt >= 0) loss += -logf(C->probs[t][tgt] + 1e-12f);
    }
    if (g_carry) memcpy(g_carry_h, hprev, sizeof(hprev));
    return loss;
}
static void bwd_seq(float scale) {
    float dhcarry[H]; memset(dhcarry, 0, sizeof(dhcarry));
    for (int t = T - 1; t >= 0; t--) {
        int tok = C->tok[t], tgt = C->tgt[t];
        float dlog[MAXV]; for (int v = 0; v < V; v++) dlog[v] = (C->probs[t][v] - (v == tgt ? 1.0f : 0.0f)) * scale;
        for (int v = 0; v < V; v++) { Gbo[v] += dlog[v]; float *gw = GWo + v * H; for (int i = 0; i < H; i++) gw[i] += dlog[v] * C->hs[t][i]; }
        float dh[H]; for (int i = 0; i < H; i++) dh[i] = dot_(PWo + i, dlog, V); /* note: Wo[v*H+i] */
        for (int i = 0; i < H; i++) dh[i] = 0;
        for (int v = 0; v < V; v++) for (int i = 0; i < H; i++) dh[i] += PWo[v * H + i] * dlog[v];
        float duh[H];
        for (int i = 0; i < H; i++) duh[i] = (dh[i] + dhcarry[i]) * (1.0f - C->hs[t][i] * C->hs[t][i]);
        float dhnext[H]; memset(dhnext, 0, sizeof(dhnext));
        float dx[H]; for (int j = 0; j < H; j++) dx[j] = 0;
        for (int i = 0; i < H; i++) {
            Gbh[i] += duh[i];
            float *gx = GWhx + i * H, *gh = GWhh + i * H;
            for (int j = 0; j < H; j++) { gx[j] += duh[i] * C->xs[t][j]; dx[j] += PWhx[i * H + j] * duh[i]; }
            if (t > 0) for (int j = 0; j < H; j++) { gh[j] += duh[i] * C->hs[t - 1][j]; dhnext[j] += PWhh[i * H + j] * duh[i]; }
        }
        memcpy(dhcarry, dhnext, sizeof(dhcarry));
        for (int j = 0; j < H; j++) GE[tok * H + j] += dx[j];
    }
}
static double eval_test(const int *ids, long n, int chunk, double *tps) {
    double loss = 0; long cnt = 0; int pos = 0; double t0 = now_sec();
    if (chunk == 0) { memset(g_carry_h, 0, H * sizeof(float)); g_carry = 1; } else g_carry = 0;
    for (long st = 0; st + T + 1 <= n; st += T) {
        if (chunk > 0 && pos == 0) { memset(g_carry_h, 0, H * sizeof(float)); g_carry = 1; }
        loss += fwd_seq(ids + st, ids + st + 1); cnt += T; pos += T;
        if (chunk > 0 && pos >= chunk) pos = 0;
    }
    g_carry = 0; if (tps) *tps = (double)cnt / (now_sec() - t0);
    return loss / (double)cnt / log(2.0);
}
int main(int argc, char **argv) {
    const char *trf = argc > 1 ? argv[1] : "data/english_train.txt";
    const char *tef = argc > 2 ? argv[2] : "data/english_test.txt";
    int steps = argc > 3 ? atoi(argv[3]) : 4000; float lr0 = argc > 4 ? (float)atof(argv[4]) : 2e-3f;
    uint64_t seed = argc > 5 ? strtoull(argv[5], NULL, 10) : 1;
    unsigned char *tr, *te; long ntr, nte;
    if (load_file(trf, &tr, &ntr) || load_file(tef, &te, &nte)) return 1;
    build_vocab(tr, ntr, te, nte); printf("vocab=%d\n", V);
    int *tri = to_ids(tr, ntr), *tei = to_ids(te, nte); layout();
    rng_t rng; rng_seed(&rng, seed);
    for (size_t i = 0; i < NP; i++) P[i] = 0;
    for (size_t i = 0; i < (size_t)V * H; i++) PE[i] = 0.05f * (float)rng_normal(&rng);
    for (size_t i = 0; i < (size_t)H * H; i++) { PWhx[i] = 0.05f * (float)rng_normal(&rng); PWhh[i] = 0.05f * (float)rng_normal(&rng); }
    for (size_t i = 0; i < (size_t)V * H; i++) PWo[i] = 0.05f * (float)rng_normal(&rng);
    C = (Cache *)malloc(sizeof(Cache));
    for (int step = 1; step <= steps; step++) {
        memset(G, 0, sizeof(float) * NP); double trl = 0;
        for (int b = 0; b < B; b++) { long st = (long)(rng_next(&rng) % (uint64_t)(ntr - T - 1)); trl += fwd_seq(tri + st, tri + st + 1); bwd_seq(1.0f / (float)(B * T)); }
        trl /= (double)(B * T);
        double gn = 0; for (size_t i = 0; i < NP; i++) gn += (double)G[i] * G[i]; gn = sqrt(gn);
        float gsc = gn > 5.0 ? (float)(5.0 / gn) : 1.0f;
        float lr = lr0 * (1.0f - 0.7f * (float)step / (float)steps);
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
        for (size_t i = 0; i < NP; i++) {
            float g = G[i] * gsc; AM[i] = b1 * AM[i] + (1 - b1) * g; AV[i] = b2 * AV[i] + (1 - b2) * g * g;
            P[i] -= lr * (AM[i] / bc1) / (sqrtf(AV[i] / bc2) + eps);
        }
        if (step % 250 == 0 || step == 1) {
            double te64 = eval_test(tei, nte, 64, NULL), te192 = eval_test(tei, nte, 192, NULL), tecont = eval_test(tei, nte, 0, NULL);
            printf("step %5d  train %.4f | test64 %.4f  test192 %.4f  cont %.4f bpc\n", step, trl / log(2.0), te64, te192, tecont); fflush(stdout);
        }
    }
    double tps = 0; double f64 = eval_test(tei, nte, 64, NULL), f192 = eval_test(tei, nte, 192, NULL), fc = eval_test(tei, nte, 0, &tps);
    printf("FINAL: test64 %.4f  test192 %.4f  continuous %.4f bpc | %.0f chars/sec | params %zu\n", f64, f192, fc, tps, NP);
    return 0;
}
