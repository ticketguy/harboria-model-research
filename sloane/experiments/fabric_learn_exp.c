#define _POSIX_C_SOURCE 200809L
/*
 * Harboria Labs — Iteration 6 (Path A): Gradient-Learned S_5 Swaps & Overwrites
 * Tests 12.8x Length Extrapolation (L_train=10 -> L_test=10, 32, 64, 128)
 *
 * Models compared head-to-head (exact analytical backprop + Adam):
 *   1. 2-Layer Causal Transformer (2 heads, D=16, FFN=32, sinusoidal PE)
 *   2. Diagonal SSM (Mamba-style, D=32, learned per-token decay + input)
 *   3. Contractive Householder-Delta Fabric (5x5 state, beta in (0,2), g in (0,1))
 *
 * Compile: gcc -O3 -march=native -std=c11 -Wall -Wextra fabric_learn_exp.c -lm -o fabric_learn_exp
 * Run:     ./fabric_learn_exp
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define PI_F 3.14159265358979323846f

#define M_ENT       5
#define N_SWAP_TOK  10   /* C(5,2) = 10 unordered swaps */
#define N_SET_TOK   25   /* 5 * 5 = 25 overwrites */
#define VOCAB_EV    35   /* 0..9 SWAP, 10..34 SET */
#define VOCAB_ALL   40   /* 35..39 QUERY(0..4) for Transformer */

#define L_TRAIN     10
#define MAX_L       128
#define BATCH_SIZE  16
#define TRAIN_STEPS 1200 /* 1200 * 16 = 19,200 training sequences */
#define N_TEST      200

/* Deterministic xorshift64 PRNG */
static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}
static inline float rand_uniform(void) {
    return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f);
}
static float rand_normal(void) {
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
}
static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static inline float sigmoidf(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* ============================================================================
 * DATA GENERATOR: Raw token IDs for S_5 SWAP + SET sequences
 * ============================================================================ */
static int swap_pairs[N_SWAP_TOK][2];
static void init_vocab_map(void) {
    int idx = 0;
    for (int i = 0; i < M_ENT; i++) {
        for (int j = i + 1; j < M_ENT; j++) {
            swap_pairs[idx][0] = i;
            swap_pairs[idx][1] = j;
            idx++;
        }
    }
}

typedef struct {
    int len;
    int tokens[MAX_L];
    int query_ent;
    int target_val;
} Sample;

static void gen_sample(Sample *s, int L) {
    int gt[M_ENT];
    for (int i = 0; i < M_ENT; i++) gt[i] = i;
    s->len = L;
    for (int t = 0; t < L; t++) {
        if (rand_uniform() < 0.80f) {
            int tok = (int)(xorshift64() % N_SWAP_TOK);
            int a = swap_pairs[tok][0], b = swap_pairs[tok][1];
            int tmp = gt[a]; gt[a] = gt[b]; gt[b] = tmp;
            s->tokens[t] = tok;
        } else {
            int ent = (int)(xorshift64() % M_ENT);
            int val = (int)(xorshift64() % M_ENT);
            s->tokens[t] = N_SWAP_TOK + ent * M_ENT + val;
            gt[ent] = val;
        }
    }
    s->query_ent = (int)(xorshift64() % M_ENT);
    s->target_val = gt[s->query_ent];
}

static float ce_loss_and_grad(const float logits[M_ENT], int target, float dlogits[M_ENT]) {
    float max_l = logits[0];
    for (int i = 1; i < M_ENT; i++) if (logits[i] > max_l) max_l = logits[i];
    float sum = 0.0f, probs[M_ENT];
    for (int i = 0; i < M_ENT; i++) {
        probs[i] = expf(logits[i] - max_l);
        sum += probs[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < M_ENT; i++) {
        probs[i] *= inv;
        dlogits[i] = probs[i] - (i == target ? 1.0f : 0.0f);
    }
    float p_t = probs[target];
    if (p_t < 1e-12f) p_t = 1e-12f;
    return -logf(p_t);
}

static int argmax_m(const float logits[M_ENT]) {
    int best = 0;
    for (int i = 1; i < M_ENT; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

/* Generic Adam optimizer step with gradient clipping */
static void adam_step(float *param, float *grad, float *m, float *v,
                      int n, float lr, int step, float inv_bs) {
    float gnorm2 = 0.0f;
    for (int i = 0; i < n; i++) {
        float g = grad[i] * inv_bs;
        gnorm2 += g * g;
    }
    float clip = 1.0f;
    if (gnorm2 > 25.0f) clip = 5.0f / sqrtf(gnorm2);

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (int i = 0; i < n; i++) {
        float g = grad[i] * inv_bs * clip;
        m[i] = b1 * m[i] + (1.0f - b1) * g;
        v[i] = b2 * v[i] + (1.0f - b2) * g * g;
        float mhat = m[i] / bc1;
        float vhat = v[i] / bc2;
        param[i] -= lr * mhat / (sqrtf(vhat) + eps);
        grad[i] = 0.0f;
    }
}

/* ============================================================================
 * MODEL 1: 2-LAYER CAUSAL TRANSFORMER (D=16, 2 heads, d_head=8, FFN=32)
 * ============================================================================ */
#define TF_LAYERS 2
#define TF_D      16
#define TF_HEADS  2
#define TF_DH     8
#define TF_FF     32
#define TF_SEQ    (MAX_L + 1)

typedef struct {
    float emb[VOCAB_ALL][TF_D];
    float wq[TF_LAYERS][TF_D][TF_D];
    float wk[TF_LAYERS][TF_D][TF_D];
    float wv[TF_LAYERS][TF_D][TF_D];
    float wo[TF_LAYERS][TF_D][TF_D];
    float w1[TF_LAYERS][TF_D][TF_FF];
    float b1[TF_LAYERS][TF_FF];
    float w2[TF_LAYERS][TF_FF][TF_D];
    float b2[TF_LAYERS][TF_D];
    float w_out[TF_D][M_ENT];
    float b_out[M_ENT];
} TFParams;

static TFParams tf_p, tf_g, tf_m, tf_v;
static float tf_pe[TF_SEQ][TF_D];

static void tf_init(void) {
    memset(&tf_p, 0, sizeof(tf_p));
    memset(&tf_g, 0, sizeof(tf_g));
    memset(&tf_m, 0, sizeof(tf_m));
    memset(&tf_v, 0, sizeof(tf_v));
    float *fp = (float *)&tf_p;
    int n = (int)(sizeof(TFParams) / sizeof(float));
    for (int i = 0; i < n; i++) fp[i] = rand_normal() * 0.15f;
    memset(tf_p.b1, 0, sizeof(tf_p.b1));
    memset(tf_p.b2, 0, sizeof(tf_p.b2));
    memset(tf_p.b_out, 0, sizeof(tf_p.b_out));

    for (int pos = 0; pos < TF_SEQ; pos++) {
        for (int i = 0; i < TF_D; i += 2) {
            float div = powf(10000.0f, (float)i / (float)TF_D);
            tf_pe[pos][i] = sinf((float)pos / div);
            tf_pe[pos][i + 1] = cosf((float)pos / div);
        }
    }
}

static void tf_forward_backward(const Sample *s, int do_bwd, float logits[M_ENT], float *loss_out) {
    int T = s->len + 1;
    static float X[TF_LAYERS + 1][TF_SEQ][TF_D];
    static float Q[TF_LAYERS][TF_SEQ][TF_D], K[TF_LAYERS][TF_SEQ][TF_D], V[TF_LAYERS][TF_SEQ][TF_D];
    static float Att[TF_LAYERS][TF_HEADS][TF_SEQ][TF_SEQ];
    static float AOut[TF_LAYERS][TF_SEQ][TF_D];
    static float H1[TF_LAYERS][TF_SEQ][TF_D];
    static float FF1[TF_LAYERS][TF_SEQ][TF_FF];

    for (int t = 0; t < T; t++) {
        int tok = (t < s->len) ? s->tokens[t] : (VOCAB_EV + s->query_ent);
        for (int d = 0; d < TF_D; d++) X[0][t][d] = tf_p.emb[tok][d] + tf_pe[t][d];
    }

    const float scale = 1.0f / sqrtf((float)TF_DH);
    for (int l = 0; l < TF_LAYERS; l++) {
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < TF_D; d++) {
                float sq = 0, sk = 0, sv = 0;
                for (int i = 0; i < TF_D; i++) {
                    sq += X[l][t][i] * tf_p.wq[l][i][d];
                    sk += X[l][t][i] * tf_p.wk[l][i][d];
                    sv += X[l][t][i] * tf_p.wv[l][i][d];
                }
                Q[l][t][d] = sq; K[l][t][d] = sk; V[l][t][d] = sv;
            }
        }
        for (int h = 0; h < TF_HEADS; h++) {
            int off = h * TF_DH;
            for (int t = 0; t < T; t++) {
                float max_s = -1e30f;
                for (int u = 0; u <= t; u++) {
                    float dot = 0;
                    for (int d = 0; d < TF_DH; d++) dot += Q[l][t][off + d] * K[l][u][off + d];
                    Att[l][h][t][u] = dot * scale;
                    if (Att[l][h][t][u] > max_s) max_s = Att[l][h][t][u];
                }
                float sum = 0;
                for (int u = 0; u <= t; u++) {
                    Att[l][h][t][u] = expf(Att[l][h][t][u] - max_s);
                    sum += Att[l][h][t][u];
                }
                float inv = 1.0f / sum;
                for (int u = 0; u <= t; u++) Att[l][h][t][u] *= inv;
                for (int d = 0; d < TF_DH; d++) {
                    float acc = 0;
                    for (int u = 0; u <= t; u++) acc += Att[l][h][t][u] * V[l][u][off + d];
                    AOut[l][t][off + d] = acc;
                }
            }
        }
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < TF_D; d++) {
                float acc = 0;
                for (int i = 0; i < TF_D; i++) acc += AOut[l][t][i] * tf_p.wo[l][i][d];
                H1[l][t][d] = X[l][t][d] + acc;
            }
            for (int f = 0; f < TF_FF; f++) {
                float acc = tf_p.b1[l][f];
                for (int d = 0; d < TF_D; d++) acc += H1[l][t][d] * tf_p.w1[l][d][f];
                FF1[l][t][f] = (acc > 0.0f) ? acc : 0.0f;
            }
            for (int d = 0; d < TF_D; d++) {
                float acc = tf_p.b2[l][d];
                for (int f = 0; f < TF_FF; f++) acc += FF1[l][t][f] * tf_p.w2[l][f][d];
                X[l + 1][t][d] = H1[l][t][d] + acc;
            }
        }
    }

    int last = T - 1;
    for (int m = 0; m < M_ENT; m++) {
        float acc = tf_p.b_out[m];
        for (int d = 0; d < TF_D; d++) acc += X[TF_LAYERS][last][d] * tf_p.w_out[d][m];
        logits[m] = acc;
    }
    if (!do_bwd) return;

    float dlogits[M_ENT];
    *loss_out += ce_loss_and_grad(logits, s->target_val, dlogits);

    static float dX[TF_LAYERS + 1][TF_SEQ][TF_D];
    memset(dX, 0, sizeof(dX));
    for (int m = 0; m < M_ENT; m++) {
        tf_g.b_out[m] += dlogits[m];
        for (int d = 0; d < TF_D; d++) {
            tf_g.w_out[d][m] += X[TF_LAYERS][last][d] * dlogits[m];
            dX[TF_LAYERS][last][d] += tf_p.w_out[d][m] * dlogits[m];
        }
    }

    static float dH1[TF_SEQ][TF_D], dAOut[TF_SEQ][TF_D];
    static float dQ[TF_SEQ][TF_D], dK[TF_SEQ][TF_D], dV[TF_SEQ][TF_D];
    for (int l = TF_LAYERS - 1; l >= 0; l--) {
        memset(dH1, 0, sizeof(dH1));
        memset(dAOut, 0, sizeof(dAOut));
        memset(dQ, 0, sizeof(dQ));
        memset(dK, 0, sizeof(dK));
        memset(dV, 0, sizeof(dV));

        for (int t = 0; t < T; t++) {
            float dFF1[TF_FF];
            memset(dFF1, 0, sizeof(dFF1));
            for (int d = 0; d < TF_D; d++) {
                float dx = dX[l + 1][t][d];
                dH1[t][d] += dx;
                tf_g.b2[l][d] += dx;
                for (int f = 0; f < TF_FF; f++) {
                    tf_g.w2[l][f][d] += FF1[l][t][f] * dx;
                    dFF1[f] += tf_p.w2[l][f][d] * dx;
                }
            }
            for (int f = 0; f < TF_FF; f++) {
                if (FF1[l][t][f] <= 0.0f) continue;
                tf_g.b1[l][f] += dFF1[f];
                for (int d = 0; d < TF_D; d++) {
                    tf_g.w1[l][d][f] += H1[l][t][d] * dFF1[f];
                    dH1[t][d] += tf_p.w1[l][d][f] * dFF1[f];
                }
            }
            for (int d = 0; d < TF_D; d++) {
                dX[l][t][d] += dH1[t][d];
                for (int i = 0; i < TF_D; i++) {
                    tf_g.wo[l][i][d] += AOut[l][t][i] * dH1[t][d];
                    dAOut[t][i] += tf_p.wo[l][i][d] * dH1[t][d];
                }
            }
        }
        for (int h = 0; h < TF_HEADS; h++) {
            int off = h * TF_DH;
            for (int t = 0; t < T; t++) {
                float dAtt[TF_SEQ];
                float dot_sum = 0;
                for (int u = 0; u <= t; u++) {
                    float da = 0;
                    for (int d = 0; d < TF_DH; d++) {
                        da += dAOut[t][off + d] * V[l][u][off + d];
                        dV[u][off + d] += Att[l][h][t][u] * dAOut[t][off + d];
                    }
                    dAtt[u] = da;
                    dot_sum += Att[l][h][t][u] * da;
                }
                for (int u = 0; u <= t; u++) {
                    float ds = Att[l][h][t][u] * (dAtt[u] - dot_sum) * scale;
                    for (int d = 0; d < TF_DH; d++) {
                        dQ[t][off + d] += ds * K[l][u][off + d];
                        dK[u][off + d] += ds * Q[l][t][off + d];
                    }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < TF_D; d++) {
                for (int i = 0; i < TF_D; i++) {
                    tf_g.wq[l][i][d] += X[l][t][i] * dQ[t][d];
                    tf_g.wk[l][i][d] += X[l][t][i] * dK[t][d];
                    tf_g.wv[l][i][d] += X[l][t][i] * dV[t][d];
                    dX[l][t][i] += tf_p.wq[l][i][d] * dQ[t][d]
                                 + tf_p.wk[l][i][d] * dK[t][d]
                                 + tf_p.wv[l][i][d] * dV[t][d];
                }
            }
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = (t < s->len) ? s->tokens[t] : (VOCAB_EV + s->query_ent);
        for (int d = 0; d < TF_D; d++) tf_g.emb[tok][d] += dX[0][t][d];
    }
}

/* ============================================================================
 * MODEL 2: DIAGONAL SSM (Mamba-style, D=32)
 * ============================================================================ */
#define SSM_D 32

typedef struct {
    float wa[VOCAB_EV][SSM_D];
    float wb[VOCAB_EV][SSM_D];
    float w_out[M_ENT][M_ENT][SSM_D];
    float b_out[M_ENT][M_ENT];
} SSMParams;

static SSMParams ssm_p, ssm_g, ssm_m, ssm_v;

static void ssm_init(void) {
    memset(&ssm_p, 0, sizeof(ssm_p));
    memset(&ssm_g, 0, sizeof(ssm_g));
    memset(&ssm_m, 0, sizeof(ssm_m));
    memset(&ssm_v, 0, sizeof(ssm_v));
    for (int t = 0; t < VOCAB_EV; t++) {
        for (int d = 0; d < SSM_D; d++) {
            ssm_p.wa[t][d] = 1.5f + rand_normal() * 0.2f;
            ssm_p.wb[t][d] = rand_normal() * 0.2f;
        }
    }
    for (int q = 0; q < M_ENT; q++)
        for (int m = 0; m < M_ENT; m++)
            for (int d = 0; d < SSM_D; d++)
                ssm_p.w_out[q][m][d] = rand_normal() * 0.2f;
}

static void ssm_forward_backward(const Sample *s, int do_bwd, float logits[M_ENT], float *loss_out) {
    static float H[MAX_L + 1][SSM_D];
    static float A[MAX_L][SSM_D];
    memset(H[0], 0, sizeof(H[0]));

    for (int t = 0; t < s->len; t++) {
        int tok = s->tokens[t];
        for (int d = 0; d < SSM_D; d++) {
            float a = sigmoidf(ssm_p.wa[tok][d]);
            A[t][d] = a;
            H[t + 1][d] = a * H[t][d] + ssm_p.wb[tok][d];
        }
    }
    int q = s->query_ent;
    for (int m = 0; m < M_ENT; m++) {
        float acc = ssm_p.b_out[q][m];
        for (int d = 0; d < SSM_D; d++) acc += ssm_p.w_out[q][m][d] * H[s->len][d];
        logits[m] = acc;
    }
    if (!do_bwd) return;

    float dlogits[M_ENT];
    *loss_out += ce_loss_and_grad(logits, s->target_val, dlogits);

    float dh[SSM_D];
    memset(dh, 0, sizeof(dh));
    for (int m = 0; m < M_ENT; m++) {
        ssm_g.b_out[q][m] += dlogits[m];
        for (int d = 0; d < SSM_D; d++) {
            ssm_g.w_out[q][m][d] += H[s->len][d] * dlogits[m];
            dh[d] += ssm_p.w_out[q][m][d] * dlogits[m];
        }
    }
    for (int t = s->len - 1; t >= 0; t--) {
        int tok = s->tokens[t];
        for (int d = 0; d < SSM_D; d++) {
            float a = A[t][d];
            ssm_g.wb[tok][d] += dh[d];
            float da = dh[d] * H[t][d];
            ssm_g.wa[tok][d] += da * a * (1.0f - a);
            dh[d] *= a;
        }
    }
}

/* ============================================================================
 * MODEL 3: CONTRACTIVE HOUSEHOLDER-DELTA FABRIC (5x5 state, beta in (0,2))
 *   S_t = S_{t-1} (I - beta_t u_t u_t^T) + g_t v_t u_t^T
 * ============================================================================ */
typedef struct {
    float r[VOCAB_EV][M_ENT];
    float alpha[VOCAB_EV];
    float gamma[VOCAB_EV];
    float v[VOCAB_EV][M_ENT];
    float k_query[M_ENT][M_ENT];
} HDParams;

static HDParams hd_p, hd_g, hd_m, hd_v;

static void hd_init(void) {
    memset(&hd_p, 0, sizeof(hd_p));
    memset(&hd_g, 0, sizeof(hd_g));
    memset(&hd_m, 0, sizeof(hd_m));
    memset(&hd_v, 0, sizeof(hd_v));
    for (int t = 0; t < VOCAB_EV; t++) {
        for (int i = 0; i < M_ENT; i++) {
            hd_p.r[t][i] = rand_normal() * 0.5f;
            hd_p.v[t][i] = rand_normal() * 0.2f;
        }
        hd_p.alpha[t] = 0.0f;   /* beta = 1.0 */
        hd_p.gamma[t] = -1.5f;  /* g ~ 0.18 */
    }
    for (int q = 0; q < M_ENT; q++)
        for (int i = 0; i < M_ENT; i++)
            hd_p.k_query[q][i] = rand_normal() * 0.3f;
}

static void hd_forward_backward(const Sample *s, int do_bwd, float logits[M_ENT], float *loss_out) {
    static float S[MAX_L + 1][M_ENT][M_ENT];
    static float U[MAX_L][M_ENT], W[MAX_L][M_ENT];
    static float INV_N[MAX_L], BETA[MAX_L], GATE[MAX_L];

    memset(S[0], 0, sizeof(S[0]));
    for (int i = 0; i < M_ENT; i++) S[0][i][i] = 1.0f;

    for (int t = 0; t < s->len; t++) {
        int tok = s->tokens[t];
        float n2 = 1e-8f;
        for (int j = 0; j < M_ENT; j++) n2 += hd_p.r[tok][j] * hd_p.r[tok][j];
        float inv_n = 1.0f / sqrtf(n2);
        INV_N[t] = inv_n;
        for (int j = 0; j < M_ENT; j++) U[t][j] = hd_p.r[tok][j] * inv_n;

        float beta = 2.0f * sigmoidf(hd_p.alpha[tok]);
        float gate = sigmoidf(hd_p.gamma[tok]);
        BETA[t] = beta;
        GATE[t] = gate;

        for (int i = 0; i < M_ENT; i++) {
            float wi = 0.0f;
            for (int j = 0; j < M_ENT; j++) wi += S[t][i][j] * U[t][j];
            W[t][i] = wi;
            float coeff = gate * hd_p.v[tok][i] - beta * wi;
            for (int j = 0; j < M_ENT; j++) {
                S[t + 1][i][j] = S[t][i][j] + coeff * U[t][j];
            }
        }
    }

    const float tau = 4.0f;
    int q = s->query_ent;
    for (int i = 0; i < M_ENT; i++) {
        float acc = 0.0f;
        for (int j = 0; j < M_ENT; j++) acc += S[s->len][i][j] * hd_p.k_query[q][j];
        logits[i] = tau * acc;
    }
    if (!do_bwd) return;

    float dlogits[M_ENT];
    *loss_out += ce_loss_and_grad(logits, s->target_val, dlogits);

    float dS[M_ENT][M_ENT];
    for (int i = 0; i < M_ENT; i++) {
        float dl = tau * dlogits[i];
        for (int j = 0; j < M_ENT; j++) {
            hd_g.k_query[q][j] += S[s->len][i][j] * dl;
            dS[i][j] = dl * hd_p.k_query[q][j];
        }
    }

    for (int t = s->len - 1; t >= 0; t--) {
        int tok = s->tokens[t];
        float beta = BETA[t], gate = GATE[t];
        float du[M_ENT], dw[M_ENT];
        memset(du, 0, sizeof(du));
        float dbeta = 0.0f, dgate = 0.0f;

        for (int i = 0; i < M_ENT; i++) {
            float dS_u = 0.0f;
            for (int j = 0; j < M_ENT; j++) {
                float dsij = dS[i][j];
                dS_u += dsij * U[t][j];
                du[j] += dsij * (gate * hd_p.v[tok][i] - beta * W[t][i]);
            }
            dbeta -= dS_u * W[t][i];
            dgate += dS_u * hd_p.v[tok][i];
            hd_g.v[tok][i] += gate * dS_u;
            dw[i] = -beta * dS_u;
        }
        for (int i = 0; i < M_ENT; i++) {
            for (int j = 0; j < M_ENT; j++) {
                du[j] += dw[i] * S[t][i][j];
                dS[i][j] += dw[i] * U[t][j];
            }
        }
        hd_g.alpha[tok] += dbeta * beta * (1.0f - 0.5f * beta);
        hd_g.gamma[tok] += dgate * gate * (1.0f - gate);

        float dot_du_u = 0.0f;
        for (int j = 0; j < M_ENT; j++) dot_du_u += du[j] * U[t][j];
        for (int j = 0; j < M_ENT; j++) {
            hd_g.r[tok][j] += (du[j] - dot_du_u * U[t][j]) * INV_N[t];
        }
    }
}

/* ============================================================================
 * BENCHMARK RUNNER
 * ============================================================================ */
typedef void (*FwdBwdFn)(const Sample *s, int do_bwd, float logits[M_ENT], float *loss_out);

static void eval_model(const char *name, FwdBwdFn fn, const Sample *tests, int n_test, int L) {
    int ok = 0;
    float total_loss = 0.0f, logits[M_ENT];
    double t0 = now_ns();
    for (int i = 0; i < n_test; i++) {
        fn(&tests[i], 0, logits, &total_loss);
        if (argmax_m(logits) == tests[i].target_val) ok++;
        float max_l = logits[0];
        for (int m = 1; m < M_ENT; m++) if (logits[m] > max_l) max_l = logits[m];
        float sum = 0.0f;
        for (int m = 0; m < M_ENT; m++) sum += expf(logits[m] - max_l);
        total_loss += -(logits[tests[i].target_val] - max_l - logf(sum));
    }
    double ns_step = (now_ns() - t0) / ((double)n_test * (double)L);
    printf("  %-30s | L=%3d | Acc: %5.1f%% | CE: %5.3f | %6.1f ns/step\n",
           name, L, 100.0 * ok / n_test, total_loss / n_test, ns_step);
}

int main(void) {
    init_vocab_map();
    tf_init();
    ssm_init();
    hd_init();

    printf("=== Harboria Labs: Path A — Iteration 6 Raw-Token Learning & 12.8x Extrapolation ===\n");
    printf("Training on L_train = %d (%d steps x batch %d = %d sequences, random chance = 20.0%%)\n",
           L_TRAIN, TRAIN_STEPS, BATCH_SIZE, TRAIN_STEPS * BATCH_SIZE);

    Sample batch[BATCH_SIZE];
    float logits[M_ENT];
    const float inv_bs = 1.0f / (float)BATCH_SIZE;
    int tf_n = (int)(sizeof(TFParams) / sizeof(float));
    int ssm_n = (int)(sizeof(SSMParams) / sizeof(float));
    int hd_n = (int)(sizeof(HDParams) / sizeof(float));

    double t_train0 = now_ns();
    for (int step = 1; step <= TRAIN_STEPS; step++) {
        for (int b = 0; b < BATCH_SIZE; b++) gen_sample(&batch[b], L_TRAIN);

        float l1 = 0, l2 = 0, l3 = 0;
        for (int b = 0; b < BATCH_SIZE; b++) {
            tf_forward_backward(&batch[b], 1, logits, &l1);
            ssm_forward_backward(&batch[b], 1, logits, &l2);
            hd_forward_backward(&batch[b], 1, logits, &l3);
        }
        adam_step((float *)&tf_p, (float *)&tf_g, (float *)&tf_m, (float *)&tf_v, tf_n, 0.004f, step, inv_bs);
        adam_step((float *)&ssm_p, (float *)&ssm_g, (float *)&ssm_m, (float *)&ssm_v, ssm_n, 0.005f, step, inv_bs);
        adam_step((float *)&hd_p, (float *)&hd_g, (float *)&hd_m, (float *)&hd_v, hd_n, 0.015f, step, inv_bs);
    }
    printf("Training completed in %.2f s\n", (now_ns() - t_train0) * 1e-9);

    const int horizons[] = { 10, 32, 64, 128 };
    Sample tests[N_TEST];
    for (int hi = 0; hi < 4; hi++) {
        int L = horizons[hi];
        for (int i = 0; i < N_TEST; i++) gen_sample(&tests[i], L);
        printf("\n--- Evaluation Horizon L = %d (%.1fx train length) ---\n", L, (double)L / L_TRAIN);
        eval_model("1. 2-Layer Causal Transformer", tf_forward_backward, tests, N_TEST, L);
        eval_model("2. Diagonal SSM (Mamba-style)", ssm_forward_backward, tests, N_TEST, L);
        eval_model("3. Householder-Delta Fabric", hd_forward_backward, tests, N_TEST, L);
    }
    return 0;
}
