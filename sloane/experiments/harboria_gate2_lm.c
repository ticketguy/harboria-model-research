#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Gate 2: Real English Language Modeling & Intrinsic Memory Fabric (C11)
 * Head-to-head autoregressive LM benchmark (~20K matched params each, weight-tied LM head):
 *   1. 2-Layer Causal Transformer LM (Softmax Attn + SinPos + RMSNorm + FFN)
 *   2. 2-Layer Householder-Delta Core ONLY (Organ A ablation, O(1) 4KB state)
 *   3. Harboria Intrinsic Memory-Fabric LM (Organ A + Walsh-Hadamard Superseding Organ B, O(1) 5KB state)
 *
 * Metrics: Finite-diff grad check, Full-Story PPL, Unchanged & Superseded Fact Recall,
 *          >2x Length Extrapolation, CPU us/token, and actual greedy-generated text samples.
 *
 * Compile: gcc -O3 -march=native -std=c11 -Wall -Wextra harboria_gate2_lm.c -lm -o harboria_gate2_lm
 * Run:     ./harboria_gate2_lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ============================================================================
 * VOCABULARY (Compact Real English Narrative & Fact-Tracking Lexicon)
 * ============================================================================ */
enum Tok {
    T_BOS = 0, T_EOS, T_DOT, T_COMMA, T_QMARK,
    /* 6 People */
    T_ALICE, T_BOB, T_CAROL, T_DAVE, T_EVE, T_FRANK,
    /* 6 Objects */
    T_KEY, T_LANTERN, T_SCROLL, T_COMPASS, T_RING, T_COIN,
    /* 6 Locations */
    T_TOWER, T_CELLAR, T_GARDEN, T_LIBRARY, T_HARBOR, T_VAULT,
    /* 4 Colors */
    T_RED, T_BLUE, T_GOLD, T_SILVER,
    /* Narrative & Grammar Words */
    T_THE, T_IN, T_TO, T_FROM, T_AND, T_THEN, T_LATER, T_WHILE,
    T_WAS, T_IS, T_PLACED, T_MOVED, T_KEPT, T_HID, T_WALKED, T_WAITED,
    T_RESTED, T_WATCHED, T_SLOWLY, T_QUIETLY, T_NEAR, T_BY,
    T_WIND, T_RAIN, T_NIGHT, T_SHADOW, T_LIGHT, T_BRIDGE, T_PATH,
    T_COLD, T_DARK, T_BRIGHT, T_FELL, T_BLEW,
    T_WHERE, T_NOW,
    VOCAB_SIZE
};

static const char *VOCAB[VOCAB_SIZE] = {
    "<BOS>", "<EOS>", ".", ",", "?",
    "alice", "bob", "carol", "dave", "eve", "frank",
    "key", "lantern", "scroll", "compass", "ring", "coin",
    "tower", "cellar", "garden", "library", "harbor", "vault",
    "red", "blue", "gold", "silver",
    "the", "in", "to", "from", "and", "then", "later", "while",
    "was", "is", "placed", "moved", "kept", "hid", "walked", "waited",
    "rested", "watched", "slowly", "quietly", "near", "by",
    "wind", "rain", "night", "shadow", "light", "bridge", "path",
    "cold", "dark", "bright", "fell", "blew",
    "where", "now"
};

#define N_PEOPLE   6
#define N_OBJECTS  6
#define N_LOCS     6
#define N_COLORS   4

/* Model Hyperparameters (Matched ~20K params across all 3 models) */
#define D_MODEL    32
#define N_HEADS    2
#define D_HEAD     (D_MODEL / N_HEADS) /* 16 */
#define FF_FULL    64
#define FF_FAB     48     /* Narrower Layer-1 FFN in Model 3 to keep total params matched */
#define M_SLOTS    16     /* Canonical Walsh-Hadamard 16x16 Memory Fabric slots */
#define D_FAB      16
#define MAX_T      160

#define TRAIN_STEPS 1600
#define BATCH_SIZE  4
#define EVAL_STORIES 120

/* Deterministic PRNG */
static uint64_t rng_s = 0xCAFEBABE12345679ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static inline float rand_u(void) {
    return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f);
}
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
 * PROCEDURAL MULTI-FACT ENGLISH STORY GENERATOR
 * Generates natural stories with 3 initial facts, narrative filler, 1 superseded
 * fact update, more filler, and 2 recall QA pairs (1 unchanged + 1 superseded).
 * ============================================================================ */
typedef struct {
    int T;
    int tok[MAX_T];
    int q_unchanged_pos;  /* Index of input token predicting unchanged location */
    int q_superseded_pos; /* Index of input token predicting superseded location */
} Story;

static inline void push_t(Story *s, int t) {
    if (s->T < MAX_T) s->tok[s->T++] = t;
}

static void add_filler_sentence(Story *s) {
    int p = T_ALICE + (int)(xorshift64() % N_PEOPLE);
    int loc = T_TOWER + (int)(xorshift64() % N_LOCS);
    int pat = (int)(xorshift64() % 4);
    if (pat == 0) {
        push_t(s, T_LATER); push_t(s, T_COMMA); push_t(s, T_COLD); push_t(s, T_RAIN);
        push_t(s, T_FELL); push_t(s, T_NEAR); push_t(s, T_THE); push_t(s, T_DARK);
        push_t(s, T_BRIDGE); push_t(s, T_DOT);
    } else if (pat == 1) {
        push_t(s, p); push_t(s, T_WALKED); push_t(s, T_SLOWLY); push_t(s, T_BY);
        push_t(s, T_THE); push_t(s, loc); push_t(s, T_DOT);
    } else if (pat == 2) {
        push_t(s, T_THE); push_t(s, T_NIGHT); push_t(s, T_WIND); push_t(s, T_BLEW);
        push_t(s, T_QUIETLY); push_t(s, T_NEAR); push_t(s, T_THE); push_t(s, T_PATH);
        push_t(s, T_DOT);
    } else {
        push_t(s, p); push_t(s, T_WAITED); push_t(s, T_QUIETLY); push_t(s, T_WHILE);
        push_t(s, T_THE); push_t(s, T_BRIGHT); push_t(s, T_LIGHT); push_t(s, T_WAS);
        push_t(s, T_IN); push_t(s, T_THE); push_t(s, loc); push_t(s, T_DOT);
    }
}

static void generate_story(Story *s, int n_filler_mid, int n_filler_end) {
    s->T = 0;
    push_t(s, T_BOS);

    /* Pick 3 distinct objects, 3 distinct initial locations, 3 colors, 3 people */
    int objs[N_OBJECTS], locs[N_LOCS], cols[N_COLORS], peps[N_PEOPLE];
    for (int i = 0; i < N_OBJECTS; i++) objs[i] = i;
    for (int i = 0; i < N_LOCS; i++) locs[i] = i;
    for (int i = 0; i < N_COLORS; i++) cols[i] = i;
    for (int i = 0; i < N_PEOPLE; i++) peps[i] = i;
    for (int i = N_OBJECTS - 1; i > 0; i--) { int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = objs[i]; objs[i] = objs[j]; objs[j] = t; }
    for (int i = N_LOCS - 1; i > 0; i--)    { int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = locs[i]; locs[i] = locs[j]; locs[j] = t; }
    for (int i = N_COLORS - 1; i > 0; i--)  { int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = cols[i]; cols[i] = cols[j]; cols[j] = t; }
    for (int i = N_PEOPLE - 1; i > 0; i--)  { int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = peps[i]; peps[i] = peps[j]; peps[j] = t; }

    int init_verb[3] = { T_PLACED, T_HID, T_KEPT };
    int cur_loc[3] = { locs[0], locs[1], locs[2] };

    /* 1. Three initial fact sentences */
    for (int f = 0; f < 3; f++) {
        push_t(s, T_ALICE + peps[f]);
        push_t(s, init_verb[(f + (int)(xorshift64() % 3)) % 3]);
        push_t(s, T_THE);
        push_t(s, T_RED + cols[f]);
        push_t(s, T_KEY + objs[f]);
        push_t(s, T_IN);
        push_t(s, T_THE);
        push_t(s, T_TOWER + cur_loc[f]);
        push_t(s, T_DOT);
    }

    /* 2. Mid-story narrative filler */
    for (int k = 0; k < n_filler_mid; k++) add_filler_sentence(s);

    /* 3. Superseded fact update: move object #0 to a brand-new location locs[3] */
    int new_loc = locs[3];
    push_t(s, T_THEN);
    push_t(s, T_ALICE + peps[3]);
    push_t(s, T_MOVED);
    push_t(s, T_THE);
    push_t(s, T_RED + cols[0]);
    push_t(s, T_KEY + objs[0]);
    push_t(s, T_FROM);
    push_t(s, T_THE);
    push_t(s, T_TOWER + cur_loc[0]);
    push_t(s, T_TO);
    push_t(s, T_THE);
    push_t(s, T_TOWER + new_loc);
    push_t(s, T_DOT);
    cur_loc[0] = new_loc;

    /* 4. Post-update narrative filler */
    for (int k = 0; k < n_filler_end; k++) add_filler_sentence(s);

    /* 5. Two recall questions in random order (1 superseded fact #0, 1 unchanged fact #1 or #2) */
    int unch_idx = 1 + (int)(xorshift64() % 2);
    int order = (int)(xorshift64() % 2);
    int q_order[2] = { order ? 0 : unch_idx, order ? unch_idx : 0 };
    for (int qi = 0; qi < 2; qi++) {
        int fi = q_order[qi];
        push_t(s, T_WHERE); push_t(s, T_IS); push_t(s, T_THE);
        push_t(s, T_RED + cols[fi]); push_t(s, T_KEY + objs[fi]);
        push_t(s, T_NOW); push_t(s, T_QMARK);
        push_t(s, T_IN); push_t(s, T_THE);
        if (fi == 0) s->q_superseded_pos = s->T - 1;
        else         s->q_unchanged_pos  = s->T - 1;
        push_t(s, T_TOWER + cur_loc[fi]);
        push_t(s, T_DOT);
    }
    push_t(s, T_EOS);
}

/* ============================================================================
 * SHARED MATH PRIMITIVES: FLAT PARAM BUFFER, ADAM, RMSNORM, WALSH-HADAMARD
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

static void pb_adam(ParamBuf *pb, float lr, float inv_scale) {
    pb->step++;
    float g2 = 0.0f;
    for (int i = 0; i < pb->n; i++) { pb->g[i] *= inv_scale; g2 += pb->g[i] * pb->g[i]; }
    float gn = sqrtf(g2);
    float clip = (gn > 1.5f) ? (1.5f / gn) : 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step);
    float bc2 = 1.0f - powf(b2, (float)pb->step);
    for (int i = 0; i < pb->n; i++) {
        float gi = pb->g[i] * clip;
        pb->m[i] = b1 * pb->m[i] + (1.0f - b1) * gi;
        pb->v[i] = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        pb->p[i] -= lr * (pb->m[i] / bc1) / (sqrtf(pb->v[i] / bc2) + eps);
    }
}

static float sin_pos[MAX_T][D_MODEL];
static float H16[M_SLOTS][D_FAB]; /* Exact orthonormal 16x16 Walsh-Hadamard canonical basis */

static void init_tables(void) {
    for (int t = 0; t < MAX_T; t++) {
        for (int i = 0; i < D_MODEL; i += 2) {
            float f = powf(10000.0f, -(float)i / (float)D_MODEL);
            sin_pos[t][i]     = 0.2f * sinf((float)t * f);
            sin_pos[t][i + 1] = 0.2f * cosf((float)t * f);
        }
    }
    for (int s = 0; s < M_SLOTS; s++) {
        for (int d = 0; d < D_FAB; d++) {
            int pop = __builtin_popcount((unsigned)(s & d));
            H16[s][d] = (pop & 1) ? -0.25f : 0.25f;
        }
    }
}

static void rms_fwd(const float x[D_MODEL], const float g[D_MODEL], float y[D_MODEL], float *r_out) {
    float s2 = 1e-5f;
    for (int i = 0; i < D_MODEL; i++) s2 += x[i] * x[i] * (1.0f / D_MODEL);
    float r = sqrtf(s2); *r_out = r;
    float inv = 1.0f / r;
    for (int i = 0; i < D_MODEL; i++) y[i] = g[i] * x[i] * inv;
}
static void rms_bwd(const float x[D_MODEL], const float g[D_MODEL], float r,
                    const float dy[D_MODEL], float dx[D_MODEL], float dg[D_MODEL]) {
    float inv = 1.0f / r, xh[D_MODEL], dxh[D_MODEL], dot = 0.0f;
    for (int i = 0; i < D_MODEL; i++) {
        xh[i] = x[i] * inv; dg[i] += dy[i] * xh[i];
        dxh[i] = dy[i] * g[i]; dot += dxh[i] * xh[i];
    }
    dot *= (1.0f / D_MODEL);
    for (int i = 0; i < D_MODEL; i++) dx[i] += (dxh[i] - xh[i] * dot) * inv;
}

/* Weight-tied LM Head Cross-Entropy over all tokens 0..T-2 */
static float lm_head_loss(const float *E, const float *bout, float *gE, float *gbout,
                          const float h_fin[MAX_T][D_MODEL], const int *toks, int T,
                          int do_bwd, float dh_fin[MAX_T][D_MODEL], int preds[MAX_T]) {
    float total_loss = 0.0f;
    int n_pred = T - 1;
    if (do_bwd) memset(dh_fin, 0, (size_t)T * D_MODEL * sizeof(float));
    float inv_n = 1.0f / (float)n_pred;

    for (int t = 0; t < n_pred; t++) {
        float logits[VOCAB_SIZE], mx = -1e30f;
        int best = 0;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v];
            const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * h_fin[t][i];
            logits[v] = s;
            if (s > mx) { mx = s; best = v; }
        }
        if (preds) preds[t] = best;
        float sum = 0.0f, p[VOCAB_SIZE];
        for (int v = 0; v < VOCAB_SIZE; v++) { p[v] = expf(logits[v] - mx); sum += p[v]; }
        int tgt = toks[t + 1];
        for (int v = 0; v < VOCAB_SIZE; v++) p[v] /= sum;
        total_loss += -logf(p[tgt] + 1e-12f);

        if (do_bwd) {
            for (int v = 0; v < VOCAB_SIZE; v++) {
                float dl = (p[v] - (v == tgt ? 1.0f : 0.0f)) * inv_n;
                gbout[v] += dl;
                float *gev = gE + v * D_MODEL;
                const float *ev = E + v * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    gev[i] += dl * h_fin[t][i];
                    dh_fin[t][i] += dl * ev[i];
                }
            }
        }
    }
    if (!do_bwd && preds && T > 0) {
        float mx = -1e30f;
        int best = 0;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            float s = bout[v];
            const float *ev = E + v * D_MODEL;
            for (int i = 0; i < D_MODEL; i++) s += ev[i] * h_fin[T - 1][i];
            if (s > mx) { mx = s; best = v; }
        }
        preds[T - 1] = best;
    }
    return total_loss * inv_n;
}

/* ============================================================================
 * MODEL 1: 2-LAYER CAUSAL TRANSFORMER LM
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
    int off_E, off_l[2], off_gf, off_bout;
} TFLM;

static void tflm_init(TFLM *m) {
    int off = 0;
    m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    m->off_l[0] = off; off += TF_LSZ;
    m->off_l[1] = off; off += TF_LSZ;
    m->off_gf = off; off += D_MODEL;
    m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);
    float sc = sqrtf(1.0f / D_MODEL), sf = sqrtf(1.0f / FF_FULL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.35f);
    for (int l = 0; l < 2; l++) {
        float *lp = m->pb.p + m->off_l[l];
        for (int i = 0; i < D_MODEL; i++) { lp[TF_G1 + i] = 1.0f; lp[TF_G2 + i] = 1.0f; }
        for (int i = TF_WQ; i < TF_G2; i++) lp[i] = rand_sym(sc);
        for (int i = TF_W1; i < TF_B1; i++) lp[i] = rand_sym(sc);
        for (int i = TF_W2; i < TF_B2; i++) lp[i] = rand_sym(sf);
    }
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->off_gf + i] = 1.0f;
}

static float tflm_fwd_bwd(TFLM *m, const int *toks, int T, int do_bwd, int preds[MAX_T]) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float scale = 1.0f / sqrtf((float)D_HEAD);

    static float x[3][MAX_T][D_MODEL], xn1[2][MAX_T][D_MODEL], r1[2][MAX_T];
    static float Q[2][MAX_T][D_MODEL], K[2][MAX_T][D_MODEL], V[2][MAX_T][D_MODEL];
    static float P[2][N_HEADS][MAX_T][MAX_T], O[2][MAX_T][D_MODEL];
    static float xm[2][MAX_T][D_MODEL], xn2[2][MAX_T][D_MODEL], r2[2][MAX_T], fh[2][MAX_T][FF_FULL];
    static float hf[MAX_T][D_MODEL], rf[MAX_T];

    for (int t = 0; t < T; t++) {
        const float *et = E + toks[t] * D_MODEL;
        for (int i = 0; i < D_MODEL; i++) x[0][t][i] = et[i] + sin_pos[t][i];
    }

    for (int l = 0; l < 2; l++) {
        const float *lp = p + m->off_l[l];
        const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
        const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *b1 = lp + TF_B1, *W2 = lp + TF_W2, *b2 = lp + TF_B2;

        for (int t = 0; t < T; t++) {
            rms_fwd(x[l][t], g1, xn1[l][t], &r1[l][t]);
            for (int o = 0; o < D_MODEL; o++) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                const float *wqr = Wq + o * D_MODEL, *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xn1[l][t][i];
                    sq += wqr[i] * xi; sk += wkr[i] * xi; sv += wvr[i] * xi;
                }
                Q[l][t][o] = sq; K[l][t][o] = sk; V[l][t][o] = sv;
            }
        }
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int t = 0; t < T; t++) {
                float mx = -1e30f, sc[MAX_T];
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f;
                    for (int d = 0; d < D_HEAD; d++) s += Q[l][t][hs + d] * K[l][j][hs + d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) { P[l][h][t][j] = expf(sc[j] - mx); sum += P[l][h][t][j]; }
                for (int j = 0; j <= t; j++) P[l][h][t][j] /= sum;
                for (int d = 0; d < D_HEAD; d++) {
                    float so = 0.0f;
                    for (int j = 0; j <= t; j++) so += P[l][h][t][j] * V[l][j][hs + d];
                    O[l][t][hs + d] = so;
                }
            }
        }
        for (int t = 0; t < T; t++) {
            for (int o = 0; o < D_MODEL; o++) {
                float s = x[l][t][o];
                const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * O[l][t][i];
                xm[l][t][o] = s;
            }
            rms_fwd(xm[l][t], g2, xn2[l][t], &r2[l][t]);
            for (int f = 0; f < FF_FULL; f++) {
                float s = b1[f];
                const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * xn2[l][t][i];
                fh[l][t][f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = xm[l][t][o] + b2[o];
                const float *w2r = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) s += w2r[f] * fh[l][t][f];
                x[l + 1][t][o] = s;
            }
        }
    }
    for (int t = 0; t < T; t++) rms_fwd(x[2][t], gf, hf[t], &rf[t]);

    float *g = m->pb.g;
    static float dhf[MAX_T][D_MODEL], dx[MAX_T][D_MODEL], dxn[MAX_T][D_MODEL];
    float loss = lm_head_loss(E, bout, g + m->off_E, g + m->off_bout, hf, toks, T, do_bwd, dhf, preds);
    if (!do_bwd) return loss;

    memset(dx, 0, (size_t)T * D_MODEL * sizeof(float));
    for (int t = 0; t < T; t++) rms_bwd(x[2][t], gf, rf[t], dhf[t], dx[t], g + m->off_gf);

    static float dQ[MAX_T][D_MODEL], dK[MAX_T][D_MODEL], dV[MAX_T][D_MODEL], dO[MAX_T][D_MODEL], dxm[MAX_T][D_MODEL];
    for (int l = 1; l >= 0; l--) {
        const float *lp = p + m->off_l[l];
        float *lg = g + m->off_l[l];
        const float *g1 = lp + TF_G1, *Wq = lp + TF_WQ, *Wk = lp + TF_WK, *Wv = lp + TF_WV, *Wo = lp + TF_WO;
        const float *g2 = lp + TF_G2, *W1 = lp + TF_W1, *W2 = lp + TF_W2;
        float *gg1 = lg + TF_G1, *gWq = lg + TF_WQ, *gWk = lg + TF_WK, *gWv = lg + TF_WV, *gWo = lg + TF_WO;
        float *gg2 = lg + TF_G2, *gW1 = lg + TF_W1, *gb1 = lg + TF_B1, *gW2 = lg + TF_W2, *gb2 = lg + TF_B2;

        for (int t = 0; t < T; t++) {
            memcpy(dxm[t], dx[t], D_MODEL * sizeof(float));
            float dff[FF_FULL]; memset(dff, 0, sizeof(dff));
            for (int o = 0; o < D_MODEL; o++) {
                float d = dx[t][o]; gb2[o] += d;
                float *gw2 = gW2 + o * FF_FULL; const float *w2 = W2 + o * FF_FULL;
                for (int f = 0; f < FF_FULL; f++) { gw2[f] += d * fh[l][t][f]; dff[f] += d * w2[f]; }
            }
            float dn2[D_MODEL]; memset(dn2, 0, sizeof(dn2));
            for (int f = 0; f < FF_FULL; f++) {
                float dp = dff[f] * (1.0f - fh[l][t][f] * fh[l][t][f]); gb1[f] += dp;
                float *gw1 = gW1 + f * D_MODEL; const float *w1 = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gw1[i] += dp * xn2[l][t][i]; dn2[i] += dp * w1[i]; }
            }
            rms_bwd(xm[l][t], g2, r2[l][t], dn2, dxm[t], gg2);
        }
        memset(dO, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(dQ, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(dK, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(dV, 0, (size_t)T * D_MODEL * sizeof(float));
        for (int t = 0; t < T; t++) {
            memcpy(dxn[t], dxm[t], D_MODEL * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float d = dxm[t][o];
                float *gwo = gWo + o * D_MODEL; const float *wo = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gwo[i] += d * O[l][t][i]; dO[t][i] += d * wo[i]; }
            }
        }
        for (int h = 0; h < N_HEADS; h++) {
            int hs = h * D_HEAD;
            for (int t = 0; t < T; t++) {
                float dP[MAX_T], sdot = 0.0f;
                for (int j = 0; j <= t; j++) {
                    float s = 0.0f, pij = P[l][h][t][j];
                    for (int d = 0; d < D_HEAD; d++) {
                        s += dO[t][hs + d] * V[l][j][hs + d];
                        dV[j][hs + d] += pij * dO[t][hs + d];
                    }
                    dP[j] = s; sdot += pij * s;
                }
                for (int j = 0; j <= t; j++) {
                    float da = P[l][h][t][j] * (dP[j] - sdot) * scale;
                    for (int d = 0; d < D_HEAD; d++) {
                        dQ[t][hs + d] += da * K[l][j][hs + d];
                        dK[j][hs + d] += da * Q[l][t][hs + d];
                    }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float dn1[D_MODEL]; memset(dn1, 0, sizeof(dn1));
            for (int o = 0; o < D_MODEL; o++) {
                float dq = dQ[t][o], dk = dK[t][o], dv = dV[t][o];
                float *gwq = gWq + o * D_MODEL, *gwk = gWk + o * D_MODEL, *gwv = gWv + o * D_MODEL;
                const float *wq = Wq + o * D_MODEL, *wk = Wk + o * D_MODEL, *wv = Wv + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xn1[l][t][i];
                    gwq[i] += dq * xi; gwk[i] += dk * xi; gwv[i] += dv * xi;
                    dn1[i] += dq * wq[i] + dk * wk[i] + dv * wv[i];
                }
            }
            rms_bwd(x[l][t], g1, r1[l][t], dn1, dxn[t], gg1);
        }
        memcpy(dx, dxn, (size_t)T * D_MODEL * sizeof(float));
    }
    float *gE = g + m->off_E;
    for (int t = 0; t < T; t++) {
        float *ge = gE + toks[t] * D_MODEL;
        for (int i = 0; i < D_MODEL; i++) ge[i] += dx[t][i];
    }
    return loss;
}

/* ============================================================================
 * MODELS 2 & 3: HARBORIA WORKING CORE (Householder-Delta) +/- INTRINSIC FABRIC
 *   use_fabric = 0 -> Model 2: 2-Layer Householder-Delta Core ONLY (FF=64, 64)
 *   use_fabric = 1 -> Model 3: Core + Walsh-Hadamard Superseding Fabric (FF=64, 48)
 * ============================================================================ */
typedef struct {
    int g1, wc, Wk, Wv, Wq, wa, ba, wb, bb, wg, bg, Wo, g2, W1, b1, W2, b2;
    int ff_dim;
} HDLayerOff;

typedef struct {
    int gn, Wfk, Wfv, Wfq, wfg, bfg, Wfo;
} FabOff;

typedef struct {
    ParamBuf pb;
    int use_fabric;
    int off_E, off_gf, off_bout;
    HDLayerOff L[2];
    FabOff F;
} HarboriaLM;

static int alloc_hd_layer(HDLayerOff *lo, int off, int ff_dim) {
    lo->ff_dim = ff_dim;
    lo->g1 = off; off += D_MODEL;
    lo->wc = off; off += 3 * D_MODEL; /* 3-token causal depthwise conv */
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

static void hlm_init(HarboriaLM *m, int use_fabric) {
    m->use_fabric = use_fabric;
    int off = 0;
    m->off_E = off; off += VOCAB_SIZE * D_MODEL;
    off = alloc_hd_layer(&m->L[0], off, FF_FULL);
    if (use_fabric) {
        m->F.gn  = off; off += D_MODEL;
        m->F.Wfk = off; off += D_FAB * D_MODEL;
        m->F.Wfv = off; off += D_FAB * D_MODEL;
        m->F.Wfq = off; off += D_FAB * D_MODEL;
        m->F.wfg = off; off += D_MODEL;
        m->F.bfg = off; off += 1;
        m->F.Wfo = off; off += D_MODEL * D_FAB;
    }
    off = alloc_hd_layer(&m->L[1], off, use_fabric ? FF_FAB : FF_FULL);
    m->off_gf = off; off += D_MODEL;
    m->off_bout = off; off += VOCAB_SIZE;
    pb_alloc(&m->pb, off);

    float sc = sqrtf(1.0f / D_MODEL);
    for (int i = 0; i < VOCAB_SIZE * D_MODEL; i++) m->pb.p[i] = rand_sym(0.35f);
    for (int l = 0; l < 2; l++) {
        HDLayerOff *lo = &m->L[l];
        for (int i = 0; i < D_MODEL; i++) { m->pb.p[lo->g1 + i] = 1.0f; m->pb.p[lo->g2 + i] = 1.0f; }
        /* Init causal conv near identity on current token + small history mix */
        for (int i = 0; i < D_MODEL; i++) {
            m->pb.p[lo->wc + i] = 0.8f;
            m->pb.p[lo->wc + D_MODEL + i] = 0.15f;
            m->pb.p[lo->wc + 2 * D_MODEL + i] = 0.05f;
        }
        for (int i = lo->Wk; i < lo->wa; i++) m->pb.p[i] = rand_sym(sc);
        for (int i = lo->wa; i < lo->ba; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int h = 0; h < N_HEADS; h++) m->pb.p[lo->ba + h] = (h == 0) ? 2.8f : 1.0f; /* Multi-timescale! */
        for (int i = lo->wb; i < lo->bb; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->wg; i < lo->bg; i++) m->pb.p[i] = rand_sym(sc * 0.5f);
        for (int i = lo->Wo; i < lo->g2; i++) m->pb.p[i] = rand_sym(sc);
        float sf = sqrtf(1.0f / (float)lo->ff_dim);
        for (int i = lo->W1; i < lo->b1; i++) m->pb.p[i] = rand_sym(sc);
        for (int i = lo->W2; i < lo->b2; i++) m->pb.p[i] = rand_sym(sf);
    }
    if (use_fabric) {
        for (int i = 0; i < D_MODEL; i++) m->pb.p[m->F.gn + i] = 1.0f;
        for (int i = m->F.Wfk; i < m->F.bfg; i++) m->pb.p[i] = rand_sym(sc);
        m->pb.p[m->F.bfg] = -0.5f; /* Slightly conservative write prior */
        float sfo = sqrtf(1.0f / D_FAB);
        for (int i = m->F.Wfo; i < m->F.Wfo + D_MODEL * D_FAB; i++) m->pb.p[i] = rand_sym(sfo);
    }
    for (int i = 0; i < D_MODEL; i++) m->pb.p[m->off_gf + i] = 1.0f;
}

static float hlm_fwd_bwd(HarboriaLM *m, const int *toks, int T, int do_bwd, int preds[MAX_T],
                         double *avg_write_gate) {
    const float *p = m->pb.p;
    const float *E = p + m->off_E, *gf = p + m->off_gf, *bout = p + m->off_bout;
    const float eps_k = 1e-6f;
    const float beta_addr = 6.0f; /* Sharp Walsh-Hadamard canonical slot addressing */

    /* Layer activations */
    static float xin[2][MAX_T][D_MODEL], xn1[2][MAX_T][D_MODEL], r1[2][MAX_T], xc[2][MAX_T][D_MODEL];
    static float kh[2][MAX_T][D_MODEL], rk[2][MAX_T][N_HEADS], vv[2][MAX_T][D_MODEL], qq[2][MAX_T][D_MODEL];
    static float al[2][MAX_T][N_HEADS], be[2][MAX_T][N_HEADS], ga[2][MAX_T][N_HEADS];
    static float S[2][MAX_T + 1][N_HEADS][D_HEAD][D_HEAD];
    static float pt[2][MAX_T][D_MODEL], mt[2][MAX_T][D_MODEL], hy[2][MAX_T][D_MODEL];
    static float xm[2][MAX_T][D_MODEL], xn2[2][MAX_T][D_MODEL], r2[2][MAX_T], fh[2][MAX_T][FF_FULL];
    static float xout[2][MAX_T][D_MODEL];

    /* Intrinsic Memory Fabric activations (between Layer 0 and Layer 1) */
    static float fn[MAX_T][D_MODEL], fr[MAX_T];
    static float fqh[MAX_T][D_FAB], frq[MAX_T], fkh[MAX_T][D_FAB], frk[MAX_T];
    static float fvf[MAX_T][D_FAB], fg[MAX_T];
    static float frw[MAX_T][M_SLOTS], fww[MAX_T][M_SLOTS];
    static float FV[MAX_T + 1][M_SLOTS][D_FAB], fy[MAX_T][D_FAB];

    static float hf[MAX_T][D_MODEL], rf[MAX_T];

    for (int t = 0; t < T; t++) memcpy(xin[0][t], E + toks[t] * D_MODEL, D_MODEL * sizeof(float));

    for (int l = 0; l < 2; l++) {
        HDLayerOff *lo = &m->L[l];
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
        const float *wa = p + lo->wa, *ba = p + lo->ba;
        const float *wb = p + lo->wb, *bb = p + lo->bb;
        const float *wg = p + lo->wg, *bg = p + lo->bg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2;
        const float *W1 = p + lo->W1, *b1 = p + lo->b1, *W2 = p + lo->W2, *b2 = p + lo->b2;
        int ffd = lo->ff_dim;

        for (int t = 0; t < T; t++) rms_fwd(xin[l][t], g1, xn1[l][t], &r1[l][t]);
        /* 3-token causal depthwise conv */
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D_MODEL; i++) {
                float s = wc[i] * xn1[l][t][i];
                if (t >= 1) s += wc[D_MODEL + i] * xn1[l][t - 1][i];
                if (t >= 2) s += wc[2 * D_MODEL + i] * xn1[l][t - 2][i];
                xc[l][t][i] = s;
            }
        }
        memset(S[l][0], 0, sizeof(S[l][0]));
        for (int t = 0; t < T; t++) {
            float kraw[D_MODEL];
            for (int o = 0; o < D_MODEL; o++) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xc[l][t][i];
                    sk += wkr[i] * xi; sv += wvr[i] * xi; sq += wqr[i] * xi;
                }
                kraw[o] = sk; vv[l][t][o] = sv; qq[l][t][o] = sq;
            }
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                float n2 = eps_k;
                for (int d = 0; d < D_HEAD; d++) n2 += kraw[hs + d] * kraw[hs + d];
                float rkh = sqrtf(n2); rk[l][t][h] = rkh;
                for (int d = 0; d < D_HEAD; d++) kh[l][t][hs + d] = kraw[hs + d] / rkh;

                float za = ba[h], zb = bb[h], zg = bg[h];
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xc[l][t][i];
                    za += war[i] * xi; zb += wbr[i] * xi; zg += wgr[i] * xi;
                }
                float alt = sigmoidf_s(za), bet = 2.0f * sigmoidf_s(zb), gat = sigmoidf_s(zg);
                al[l][t][h] = alt; be[l][t][h] = bet; ga[l][t][h] = gat;

                for (int i = 0; i < D_HEAD; i++) {
                    float sp = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sp += S[l][t][h][i][j] * kh[l][t][hs + j];
                    pt[l][t][hs + i] = sp;
                    float mti = gat * vv[l][t][hs + i] - alt * bet * sp;
                    mt[l][t][hs + i] = mti;
                    float sy = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) {
                        float nv = alt * S[l][t][h][i][j] + mti * kh[l][t][hs + j];
                        S[l][t + 1][h][i][j] = nv;
                        sy += nv * qq[l][t][hs + j];
                    }
                    hy[l][t][hs + i] = sy;
                }
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = xin[l][t][o];
                const float *wor = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += wor[i] * hy[l][t][i];
                xm[l][t][o] = s;
            }
            rms_fwd(xm[l][t], g2, xn2[l][t], &r2[l][t]);
            for (int f = 0; f < ffd; f++) {
                float s = b1[f];
                const float *w1r = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) s += w1r[i] * xn2[l][t][i];
                fh[l][t][f] = tanhf(s);
            }
            for (int o = 0; o < D_MODEL; o++) {
                float s = xm[l][t][o] + b2[o];
                const float *w2r = W2 + o * ffd;
                for (int f = 0; f < ffd; f++) s += w2r[f] * fh[l][t][f];
                xout[l][t][o] = s;
            }
        }

        /* Between Layer 0 and Layer 1: Optional Intrinsic Walsh-Hadamard Superseding Fabric */
        if (l == 0) {
            if (!m->use_fabric) {
                memcpy(xin[1], xout[0], (size_t)T * D_MODEL * sizeof(float));
            } else {
                const float *gn = p + m->F.gn;
                const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, bfg = p[m->F.bfg], *Wfo = p + m->F.Wfo;
                memset(FV[0], 0, sizeof(FV[0]));

                for (int t = 0; t < T; t++) {
                    rms_fwd(xout[0][t], gn, fn[t], &fr[t]);
                    float qraw[D_FAB], kraw[D_FAB], nq = eps_k, nk = eps_k;
                    for (int d = 0; d < D_FAB; d++) {
                        float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                        const float *wfqr = Wfq + d * D_MODEL, *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                        for (int i = 0; i < D_MODEL; i++) {
                            float xi = fn[t][i];
                            sq += wfqr[i] * xi; sk += wfkr[i] * xi; sv += wfvr[i] * xi;
                        }
                        qraw[d] = sq; kraw[d] = sk; fvf[t][d] = sv;
                        nq += sq * sq; nk += sk * sk;
                    }
                    frq[t] = sqrtf(nq); frk[t] = sqrtf(nk);
                    for (int d = 0; d < D_FAB; d++) { fqh[t][d] = qraw[d] / frq[t]; fkh[t][d] = kraw[d] / frk[t]; }

                    /* 1. Read BEFORE write via Canonical Walsh-Hadamard Addressing */
                    float rq_s[M_SLOTS], mxr = -1e30f;
                    for (int s = 0; s < M_SLOTS; s++) {
                        float dot = 0.0f;
                        for (int d = 0; d < D_FAB; d++) dot += H16[s][d] * fqh[t][d];
                        rq_s[s] = beta_addr * dot; if (rq_s[s] > mxr) mxr = rq_s[s];
                    }
                    float sumr = 0.0f;
                    for (int s = 0; s < M_SLOTS; s++) { frw[t][s] = expf(rq_s[s] - mxr); sumr += frw[t][s]; }
                    for (int s = 0; s < M_SLOTS; s++) frw[t][s] /= sumr;
                    for (int d = 0; d < D_FAB; d++) {
                        float sy = 0.0f;
                        for (int s = 0; s < M_SLOTS; s++) sy += frw[t][s] * FV[t][s][d];
                        fy[t][d] = sy;
                    }
                    for (int o = 0; o < D_MODEL; o++) {
                        float s = xout[0][t][o];
                        const float *wfor = Wfo + o * D_FAB;
                        for (int d = 0; d < D_FAB; d++) s += wfor[d] * fy[t][d];
                        xin[1][t][o] = s;
                    }

                    /* 2. Content-Addressed Superseding Write: V[t+1][s] = (1 - g*w[s])*V[t][s] + g*w[s]*v */
                    float zg = bfg;
                    for (int i = 0; i < D_MODEL; i++) zg += wfg[i] * fn[t][i];
                    fg[t] = sigmoidf_s(zg);
                    if (avg_write_gate) *avg_write_gate += fg[t];

                    float wk_s[M_SLOTS], mxw = -1e30f;
                    for (int s = 0; s < M_SLOTS; s++) {
                        float dot = 0.0f;
                        for (int d = 0; d < D_FAB; d++) dot += H16[s][d] * fkh[t][d];
                        wk_s[s] = beta_addr * dot; if (wk_s[s] > mxw) mxw = wk_s[s];
                    }
                    float sumw = 0.0f;
                    for (int s = 0; s < M_SLOTS; s++) { fww[t][s] = expf(wk_s[s] - mxw); sumw += fww[t][s]; }
                    for (int s = 0; s < M_SLOTS; s++) fww[t][s] /= sumw;

                    for (int s = 0; s < M_SLOTS; s++) {
                        float a = fg[t] * fww[t][s];
                        float om = 1.0f - a;
                        for (int d = 0; d < D_FAB; d++) {
                            FV[t + 1][s][d] = om * FV[t][s][d] + a * fvf[t][d];
                        }
                    }
                }
            }
        }
    }

    for (int t = 0; t < T; t++) rms_fwd(xout[1][t], gf, hf[t], &rf[t]);
    float *g = m->pb.g;
    static float dhf[MAX_T][D_MODEL], dx[MAX_T][D_MODEL], dxin[MAX_T][D_MODEL];
    float loss = lm_head_loss(E, bout, g + m->off_E, g + m->off_bout, hf, toks, T, do_bwd, dhf, preds);
    if (!do_bwd) return loss;

    memset(dx, 0, (size_t)T * D_MODEL * sizeof(float));
    for (int t = 0; t < T; t++) rms_bwd(xout[1][t], gf, rf[t], dhf[t], dx[t], g + m->off_gf);

    /* Reverse-Mode BPTT through Layer 1 -> Optional Intrinsic Fabric -> Layer 0 */
    for (int l = 1; l >= 0; l--) {
        HDLayerOff *lo = &m->L[l];
        const float *g1 = p + lo->g1, *wc = p + lo->wc;
        const float *Wk = p + lo->Wk, *Wv = p + lo->Wv, *Wq = p + lo->Wq;
        const float *wa = p + lo->wa, *wb = p + lo->wb, *wg = p + lo->wg;
        const float *Wo = p + lo->Wo, *g2 = p + lo->g2, *W1 = p + lo->W1, *W2 = p + lo->W2;
        float *gg1 = g + lo->g1, *gwc = g + lo->wc;
        float *gWk = g + lo->Wk, *gWv = g + lo->Wv, *gWq = g + lo->Wq;
        float *gwa = g + lo->wa, *gba = g + lo->ba;
        float *gwb = g + lo->wb, *gbb = g + lo->bb;
        float *gwg = g + lo->wg, *gbg = g + lo->bg;
        float *gWo = g + lo->Wo, *gg2 = g + lo->g2;
        float *gW1 = g + lo->W1, *gb1 = g + lo->b1, *gW2 = g + lo->W2, *gb2 = g + lo->b2;
        int ffd = lo->ff_dim;

        static float dxm[MAX_T][D_MODEL], dhy[MAX_T][D_MODEL], dxc[MAX_T][D_MODEL], dxn1[MAX_T][D_MODEL];
        memset(dhy, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(dxc, 0, (size_t)T * D_MODEL * sizeof(float));
        memset(dxn1, 0, (size_t)T * D_MODEL * sizeof(float));

        for (int t = 0; t < T; t++) {
            memcpy(dxm[t], dx[t], D_MODEL * sizeof(float));
            float dff[FF_FULL]; memset(dff, 0, (size_t)ffd * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float d = dx[t][o]; gb2[o] += d;
                float *gw2 = gW2 + o * ffd; const float *w2 = W2 + o * ffd;
                for (int f = 0; f < ffd; f++) { gw2[f] += d * fh[l][t][f]; dff[f] += d * w2[f]; }
            }
            float dn2[D_MODEL]; memset(dn2, 0, sizeof(dn2));
            for (int f = 0; f < ffd; f++) {
                float dp = dff[f] * (1.0f - fh[l][t][f] * fh[l][t][f]); gb1[f] += dp;
                float *gw1 = gW1 + f * D_MODEL; const float *w1 = W1 + f * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gw1[i] += dp * xn2[l][t][i]; dn2[i] += dp * w1[i]; }
            }
            rms_bwd(xm[l][t], g2, r2[l][t], dn2, dxm[t], gg2);
            memcpy(dxin[t], dxm[t], D_MODEL * sizeof(float));
            for (int o = 0; o < D_MODEL; o++) {
                float d = dxm[t][o];
                float *gwo = gWo + o * D_MODEL; const float *wo = Wo + o * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) { gwo[i] += d * hy[l][t][i]; dhy[t][i] += d * wo[i]; }
            }
        }

        /* BPTT through Multi-Head Contractive Householder-Delta */
        float G[N_HEADS][D_HEAD][D_HEAD];
        memset(G, 0, sizeof(G));
        for (int t = T - 1; t >= 0; t--) {
            for (int h = 0; h < N_HEADS; h++) {
                int hs = h * D_HEAD;
                float dq[D_HEAD]; memset(dq, 0, sizeof(dq));
                for (int i = 0; i < D_HEAD; i++) {
                    float dyi = dhy[t][hs + i];
                    for (int j = 0; j < D_HEAD; j++) {
                        G[h][i][j] += dyi * qq[l][t][hs + j];
                        dq[j] += S[l][t + 1][h][i][j] * dyi;
                    }
                }
                float alt = al[l][t][h], bet = be[l][t][h], gat = ga[l][t][h];
                float gm[D_HEAD], gp[D_HEAD], gv[D_HEAD], gkh[D_HEAD];
                for (int i = 0; i < D_HEAD; i++) {
                    float sm = 0.0f;
                    for (int j = 0; j < D_HEAD; j++) sm += G[h][i][j] * kh[l][t][hs + j];
                    gm[i] = sm;
                }
                float gm_v = 0.0f, gm_p = 0.0f;
                for (int i = 0; i < D_HEAD; i++) {
                    gm_v += gm[i] * vv[l][t][hs + i];
                    gm_p += gm[i] * pt[l][t][hs + i];
                    gv[i] = gat * gm[i];
                    gp[i] = -alt * bet * gm[i];
                }
                float G_S = 0.0f;
                for (int i = 0; i < D_HEAD; i++)
                    for (int j = 0; j < D_HEAD; j++) G_S += G[h][i][j] * S[l][t][h][i][j];

                float gal = G_S - bet * gm_p;
                float gbe = -alt * gm_p;
                float gga = gm_v;

                for (int j = 0; j < D_HEAD; j++) {
                    float sk = 0.0f;
                    for (int i = 0; i < D_HEAD; i++)
                        sk += G[h][i][j] * mt[l][t][hs + i] + S[l][t][h][i][j] * gp[i];
                    gkh[j] = sk;
                }
                for (int i = 0; i < D_HEAD; i++)
                    for (int j = 0; j < D_HEAD; j++)
                        G[h][i][j] = alt * G[h][i][j] + gp[i] * kh[l][t][hs + j];

                float dot_kh = 0.0f;
                for (int d = 0; d < D_HEAD; d++) dot_kh += kh[l][t][hs + d] * gkh[d];
                float inv_r = 1.0f / rk[l][t][h];
                for (int d = 0; d < D_HEAD; d++) {
                    int o = hs + d;
                    float gkr = (gkh[d] - dot_kh * kh[l][t][o]) * inv_r;
                    float gvd = gv[d], dqd = dq[d];
                    float *gwkr = gWk + o * D_MODEL, *gwvr = gWv + o * D_MODEL, *gwqr = gWq + o * D_MODEL;
                    const float *wkr = Wk + o * D_MODEL, *wvr = Wv + o * D_MODEL, *wqr = Wq + o * D_MODEL;
                    for (int i = 0; i < D_MODEL; i++) {
                        float xi = xc[l][t][i];
                        gwkr[i] += gkr * xi; gwvr[i] += gvd * xi; gwqr[i] += dqd * xi;
                        dxc[t][i] += gkr * wkr[i] + gvd * wvr[i] + dqd * wqr[i];
                    }
                }
                float dza = gal * alt * (1.0f - alt);
                float sb = bet * 0.5f;
                float dzb = gbe * 2.0f * sb * (1.0f - sb);
                float dzg = gga * gat * (1.0f - gat);
                gba[h] += dza; gbb[h] += dzb; gbg[h] += dzg;
                float *gwar = gwa + h * D_MODEL, *gwbr = gwb + h * D_MODEL, *gwgr = gwg + h * D_MODEL;
                const float *war = wa + h * D_MODEL, *wbr = wb + h * D_MODEL, *wgr = wg + h * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) {
                    float xi = xc[l][t][i];
                    gwar[i] += dza * xi; gwbr[i] += dzb * xi; gwgr[i] += dzg * xi;
                    dxc[t][i] += dza * war[i] + dzb * wbr[i] + dzg * wgr[i];
                }
            }
        }
        /* Conv backward + RMSNorm backward */
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D_MODEL; i++) {
                float d = dxc[t][i];
                gwc[i] += d * xn1[l][t][i];
                dxn1[t][i] += d * wc[i];
                if (t >= 1) { gwc[D_MODEL + i] += d * xn1[l][t - 1][i]; dxn1[t - 1][i] += d * wc[D_MODEL + i]; }
                if (t >= 2) { gwc[2 * D_MODEL + i] += d * xn1[l][t - 2][i]; dxn1[t - 2][i] += d * wc[2 * D_MODEL + i]; }
            }
        }
        for (int t = 0; t < T; t++) rms_bwd(xin[l][t], g1, r1[l][t], dxn1[t], dxin[t], gg1);

        if (l == 1) {
            if (!m->use_fabric) {
                memcpy(dx, dxin, (size_t)T * D_MODEL * sizeof(float));
            } else {
                /* Exact BPTT through Intrinsic Walsh-Hadamard Superseding Memory Fabric */
                const float *gn = p + m->F.gn;
                const float *Wfk = p + m->F.Wfk, *Wfv = p + m->F.Wfv, *Wfq = p + m->F.Wfq;
                const float *wfg = p + m->F.wfg, *Wfo = p + m->F.Wfo;
                float *ggn = g + m->F.gn;
                float *gWfk = g + m->F.Wfk, *gWfv = g + m->F.Wfv, *gWfq = g + m->F.Wfq;
                float *gwfg = g + m->F.wfg, *gWfo = g + m->F.Wfo;

                float GV[M_SLOTS][D_FAB];
                memset(GV, 0, sizeof(GV));
                for (int t = T - 1; t >= 0; t--) {
                    memcpy(dx[t], dxin[t], D_MODEL * sizeof(float));
                    float dfn[D_MODEL]; memset(dfn, 0, sizeof(dfn));

                    /* 1. Write Backward (V[t+1] -> V[t]) */
                    float dg = 0.0f, dvf[D_FAB], dw[M_SLOTS];
                    memset(dvf, 0, sizeof(dvf));
                    for (int s = 0; s < M_SLOTS; s++) {
                        float a = fg[t] * fww[t][s];
                        float da = 0.0f;
                        for (int d = 0; d < D_FAB; d++) {
                            float gvsd = GV[s][d];
                            da += gvsd * (fvf[t][d] - FV[t][s][d]);
                            dvf[d] += gvsd * a;
                            GV[s][d] = gvsd * (1.0f - a);
                        }
                        dg += da * fww[t][s];
                        dw[s] = da * fg[t];
                    }
                    float sdot_w = 0.0f;
                    for (int s = 0; s < M_SLOTS; s++) sdot_w += fww[t][s] * dw[s];
                    float dkh[D_FAB]; memset(dkh, 0, sizeof(dkh));
                    for (int s = 0; s < M_SLOTS; s++) {
                        float dsk = fww[t][s] * (dw[s] - sdot_w) * beta_addr;
                        for (int d = 0; d < D_FAB; d++) dkh[d] += dsk * H16[s][d];
                    }
                    float dot_fk = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot_fk += fkh[t][d] * dkh[d];
                    float inv_rk = 1.0f / frk[t];
                    for (int d = 0; d < D_FAB; d++) {
                        float dkr = (dkh[d] - dot_fk * fkh[t][d]) * inv_rk;
                        float dvd = dvf[d];
                        float *gwfkr = gWfk + d * D_MODEL, *gwfvr = gWfv + d * D_MODEL;
                        const float *wfkr = Wfk + d * D_MODEL, *wfvr = Wfv + d * D_MODEL;
                        for (int i = 0; i < D_MODEL; i++) {
                            float xi = fn[t][i];
                            gwfkr[i] += dkr * xi; gwfvr[i] += dvd * xi;
                            dfn[i] += dkr * wfkr[i] + dvd * wfvr[i];
                        }
                    }
                    float dzg = dg * fg[t] * (1.0f - fg[t]);
                    g[m->F.bfg] += dzg;
                    for (int i = 0; i < D_MODEL; i++) {
                        gwfg[i] += dzg * fn[t][i];
                        dfn[i] += dzg * wfg[i];
                    }

                    /* 2. Read Backward (accumulates into GV = dL/dV[t]) */
                    float dyf[D_FAB]; memset(dyf, 0, sizeof(dyf));
                    for (int o = 0; o < D_MODEL; o++) {
                        float do_val = dxin[t][o];
                        float *gwfor = gWfo + o * D_FAB; const float *wfor = Wfo + o * D_FAB;
                        for (int d = 0; d < D_FAB; d++) { gwfor[d] += do_val * fy[t][d]; dyf[d] += do_val * wfor[d]; }
                    }
                    float dr[M_SLOTS];
                    for (int s = 0; s < M_SLOTS; s++) {
                        float sdr = 0.0f;
                        for (int d = 0; d < D_FAB; d++) {
                            sdr += dyf[d] * FV[t][s][d];
                            GV[s][d] += frw[t][s] * dyf[d];
                        }
                        dr[s] = sdr;
                    }
                    float sdot_r = 0.0f;
                    for (int s = 0; s < M_SLOTS; s++) sdot_r += frw[t][s] * dr[s];
                    float dqh[D_FAB]; memset(dqh, 0, sizeof(dqh));
                    for (int s = 0; s < M_SLOTS; s++) {
                        float dsr = frw[t][s] * (dr[s] - sdot_r) * beta_addr;
                        for (int d = 0; d < D_FAB; d++) dqh[d] += dsr * H16[s][d];
                    }
                    float dot_fq = 0.0f;
                    for (int d = 0; d < D_FAB; d++) dot_fq += fqh[t][d] * dqh[d];
                    float inv_rq = 1.0f / frq[t];
                    for (int d = 0; d < D_FAB; d++) {
                        float dqr = (dqh[d] - dot_fq * fqh[t][d]) * inv_rq;
                        float *gwfqr = gWfq + d * D_MODEL; const float *wfqr = Wfq + d * D_MODEL;
                        for (int i = 0; i < D_MODEL; i++) {
                            gwfqr[i] += dqr * fn[t][i];
                            dfn[i] += dqr * wfqr[i];
                        }
                    }
                    rms_bwd(xout[0][t], gn, fr[t], dfn, dx[t], ggn);
                }
            }
        } else {
            float *gE = g + m->off_E;
            for (int t = 0; t < T; t++) {
                float *ge = gE + toks[t] * D_MODEL;
                for (int i = 0; i < D_MODEL; i++) ge[i] += dxin[t][i];
            }
        }
    }
    return loss;
}

/* ============================================================================
 * GRADIENT CHECK, TRAINING, EXTRAPOLATION EVAL, & TEXT GENERATION
 * ============================================================================ */
typedef float (*LMFn)(void *m, const int *toks, int T, int do_bwd, int preds[MAX_T]);
static float w_tf(void *m, const int *t, int T, int b, int p[MAX_T]) { return tflm_fwd_bwd((TFLM *)m, t, T, b, p); }
static float w_hm(void *m, const int *t, int T, int b, int p[MAX_T]) { return hlm_fwd_bwd((HarboriaLM *)m, t, T, b, p, NULL); }

static float verify_grad(void *m, ParamBuf *pb, LMFn fn) {
    Story s; generate_story(&s, 1, 1);
    pb_zero_g(pb);
    fn(m, s.tok, s.T, 1, NULL);
    float mx = 0.0f;
    const float h = 1e-3f;
    for (int k = 0; k < 24; k++) {
        int idx = (int)(xorshift64() % (uint64_t)pb->n);
        float orig = pb->p[idx];
        pb->p[idx] = orig + h; float lp = fn(m, s.tok, s.T, 0, NULL);
        pb->p[idx] = orig - h; float lm = fn(m, s.tok, s.T, 0, NULL);
        pb->p[idx] = orig;
        float num = (lp - lm) / (2.0f * h), ana = pb->g[idx];
        float err = fabsf(num - ana) / (1.0f + fabsf(num) + fabsf(ana));
        if (err > mx) mx = err;
    }
    pb_zero_g(pb);
    return mx;
}

static void eval_suite(const char *tag, void *m, LMFn fn, int n_mid, int n_end, HarboriaLM *fab_probe) {
    double sum_loss = 0.0, t0 = now_sec(), wg_sum = 0.0;
    int ok_unch = 0, ok_sup = 0, tot_toks = 0;
    for (int k = 0; k < EVAL_STORIES; k++) {
        Story s; generate_story(&s, n_mid, n_end);
        int preds[MAX_T];
        if (fab_probe) sum_loss += hlm_fwd_bwd(fab_probe, s.tok, s.T, 0, preds, &wg_sum);
        else           sum_loss += fn(m, s.tok, s.T, 0, preds);
        if (preds[s.q_unchanged_pos]  == s.tok[s.q_unchanged_pos + 1])  ok_unch++;
        if (preds[s.q_superseded_pos] == s.tok[s.q_superseded_pos + 1]) ok_sup++;
        tot_toks += s.T;
    }
    double us_tok = ((now_sec() - t0) * 1e6) / (double)tot_toks;
    double ppl = exp(sum_loss / EVAL_STORIES);
    printf("   %-18s (avgT=%3d) | PPL=%5.2f | Unchanged=%5.1f%% | Superseded=%5.1f%% | %5.1f us/tok",
           tag, tot_toks / EVAL_STORIES, ppl,
           100.0 * ok_unch / EVAL_STORIES, 100.0 * ok_sup / EVAL_STORIES, us_tok);
    if (fab_probe) printf(" | avgWriteGate=%.3f", wg_sum / (double)tot_toks);
    printf("\n");
}

static void show_generation(const char *name, void *m, LMFn fn, const Story *sample) {
    /* Prompt up to the first '?' then greedily generate the rest of the QA! */
    int qpos = 0;
    for (int t = 0; t < sample->T; t++) {
        if (sample->tok[t] == T_QMARK) { qpos = t; break; }
    }
    int gen[MAX_T];
    memcpy(gen, sample->tok, (size_t)(qpos + 1) * sizeof(int));
    int len = qpos + 1;
    while (len < sample->T && len < MAX_T - 1) {
        int preds[MAX_T];
        fn(m, gen, len, 0, preds);
        int nxt = preds[len - 1];
        gen[len++] = nxt;
        if (nxt == T_EOS) break;
    }
    printf("   [%s Gen]:", name);
    for (int t = qpos - 6; t < len; t++) if (t >= 0) printf(" %s", VOCAB[gen[t]]);
    printf("\n");
}

static void run_model(const char *name, void *m, ParamBuf *pb, LMFn fn, float lr,
                      const Story *demo_story, HarboriaLM *fab_probe) {
    float gerr = verify_grad(m, pb, fn);
    double t0 = now_sec();
    for (int step = 0; step < TRAIN_STEPS; step++) {
        pb_zero_g(pb);
        for (int b = 0; b < BATCH_SIZE; b++) {
            int nm = (int)(xorshift64() % 2); /* 0..1 filler mid */
            int ne = (int)(xorshift64() % 2); /* 0..1 filler end -> T ~ 55..70 */
            Story s; generate_story(&s, nm, ne);
            fn(m, s.tok, s.T, 1, NULL);
        }
        /* Cosine LR decay */
        float progress = (float)step / (float)TRAIN_STEPS;
        float cur_lr = lr * (0.15f + 0.85f * 0.5f * (1.0f + cosf(3.14159265f * progress)));
        pb_adam(pb, cur_lr, 1.0f / BATCH_SIZE);
    }
    double tr_s = now_sec() - t0;
    printf("\n=== %s | Params=%d | gErr=%.1e | Train=%.1fs ===\n", name, pb->n, gerr, tr_s);
    eval_suite("In-Dist",     m, fn, 1, 1, fab_probe);
    eval_suite("Extrap (>2x)", m, fn, 4, 5, fab_probe);
    show_generation(name, m, fn, demo_story);
}

int main(void) {
    init_tables();
    printf("=== Harboria Labs: Gate 2 — Real English LM + Intrinsic Memory Fabric ===\n");
    printf("Vocab=%d | Train: %d steps x batch %d | Matching ~20K params | Weight-tied LM head\n",
           VOCAB_SIZE, TRAIN_STEPS, BATCH_SIZE);

    Story demo;
    generate_story(&demo, 3, 4); /* Unseen long extrapolation story for visual inspection */
    printf("\n[Ground-Truth Extrap Story Demo (T=%d)]:\n  ", demo.T);
    for (int t = 1; t < demo.T - 1; t++) printf("%s ", VOCAB[demo.tok[t]]);
    printf("\n");

    TFLM       m1; tflm_init(&m1);
    HarboriaLM m2; hlm_init(&m2, 0); /* Pure Householder-Delta Core ONLY */
    HarboriaLM m3; hlm_init(&m3, 1); /* Harboria Intrinsic Memory-Fabric LM */

    run_model("1. 2-Layer Causal Transformer", &m1, &m1.pb, w_tf, 4e-3f, &demo, NULL);
    run_model("2. Householder-Delta ONLY",     &m2, &m2.pb, w_hm, 4e-3f, &demo, NULL);
    run_model("3. Harboria Intrinsic Fabric",  &m3, &m3.pb, w_hm, 4e-3f, &demo, &m3);

    pb_free(&m1.pb); pb_free(&m2.pb); pb_free(&m3.pb);
    return 0;
}
