#include "phase3_engine.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

const char *p3_arch_name(P3Arch arch) {
    switch (arch) {
        case P3_ROPE_TRANSFORMER:  return "RoPE-Transformer";
        case P3_HOUSEHOLDER_DELTA: return "Householder-Delta";
        case P3_KHL_V3:            return "KHL-v3 (HPH^T)";
        default:                   return "Unknown";
    }
}

/* ---------- Deterministic PRNG ---------- */

static uint64_t p3_xorshift(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static f32 p3_randn(uint64_t *rng) {
    double u1 = (double)(p3_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(p3_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return (f32)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

static void p3_init_mat(f32 *W, size_t n, uint64_t *rng, f32 scale) {
    for (size_t i = 0; i < n; ++i) W[i] = p3_randn(rng) * scale;
}

static inline f32 sig_f32(f32 x) {
    if (x >= 0.0f) { f32 z = expf(-x); return 1.0f / (1.0f + z); }
    f32 z = expf(x); return z / (1.0f + z);
}

static inline f32 softplus_f32(f32 x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

static inline f32 silu_f32(f32 x) { return x * sig_f32(x); }

/* ---------- High-Speed Batched Float32 GEMM (AVX-512 + OpenMP) ---------- */

/* Y[T x M] = X[T x K] * W[M x K]^T + b[M] (4-token register-blocked for L1 reuse) */
static void gemm_nt_fwd(const f32 *P3_RESTRICT X, const f32 *P3_RESTRICT W,
                        const f32 *P3_RESTRICT b, f32 *P3_RESTRICT Y,
                        int T, int M, int K) {
    int use_omp = ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        const f32 *w_row = W + (size_t)m * K;
        f32 bias = b ? b[m] : 0.0f;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const f32 *x0 = X + (size_t)(t + 0) * K;
            const f32 *x1 = X + (size_t)(t + 1) * K;
            const f32 *x2 = X + (size_t)(t + 2) * K;
            const f32 *x3 = X + (size_t)(t + 3) * K;
            f32 a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int k = 0; k < K; ++k) {
                f32 wk = w_row[k];
                a0 += x0[k] * wk;
                a1 += x1[k] * wk;
                a2 += x2[k] * wk;
                a3 += x3[k] * wk;
            }
            Y[(size_t)(t + 0) * M + m] = a0;
            Y[(size_t)(t + 1) * M + m] = a1;
            Y[(size_t)(t + 2) * M + m] = a2;
            Y[(size_t)(t + 3) * M + m] = a3;
        }
        for (; t < T; ++t) {
            const f32 *xt = X + (size_t)t * K;
            f32 acc = bias;
            for (int k = 0; k < K; ++k) acc += xt[k] * w_row[k];
            Y[(size_t)t * M + m] = acc;
        }
    }
}

/* Accumulates: dX[T x K] += dY[T x M] * W[M x K], dW[M x K] += dY^T * X, db[M] += sum_t dY */
static void gemm_nt_bwd(const f32 *P3_RESTRICT X, const f32 *P3_RESTRICT W,
                        const f32 *P3_RESTRICT dY, f32 *P3_RESTRICT dX,
                        f32 *P3_RESTRICT dW, f32 *P3_RESTRICT db,
                        int T, int M, int K) {
    int use_omp = ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    /* 1. dW & db (parallel over output rows m: zero race) */
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        f32 *dw_row = dW + (size_t)m * K;
        f32 bs = 0.0f;
        for (int t = 0; t < T; ++t) {
            f32 g = dY[(size_t)t * M + m];
            bs += g;
            const f32 *xt = X + (size_t)t * K;
            for (int k = 0; k < K; ++k) {
                dw_row[k] += g * xt[k];
            }
        }
        if (db) db[m] += bs;
    }
    /* 2. dX (parallel over tokens t: zero race) */
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int t = 0; t < T; ++t) {
        f32 *dxt = dX + (size_t)t * K;
        const f32 *dyt = dY + (size_t)t * M;
        for (int m = 0; m < M; ++m) {
            f32 g = dyt[m];
            const f32 *w_row = W + (size_t)m * K;
            for (int k = 0; k < K; ++k) {
                dxt[k] += g * w_row[k];
            }
        }
    }
}

/* Single-token decode matvec (OpenMP-parallel for large 100M matrices) */
static void matvec_decode(const f32 *P3_RESTRICT W, const f32 *P3_RESTRICT x,
                          const f32 *P3_RESTRICT b, f32 *P3_RESTRICT y, int M, int K) {
    int use_omp = ((size_t)M * (size_t)K >= 65536ULL);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        const f32 *row = W + (size_t)m * K;
        f32 acc = b ? b[m] : 0.0f;
        for (int k = 0; k < K; ++k) acc += row[k] * x[k];
        y[m] = acc;
    }
}

static void rmsnorm_fwd_batch(const f32 *P3_RESTRICT X, const f32 *P3_RESTRICT g,
                              f32 *P3_RESTRICT Y, f32 *P3_RESTRICT inv_rms, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        f32 ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        f32 ir = 1.0f / sqrtf(ss / (f32)D + 1e-5f);
        inv_rms[t] = ir;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
    }
}

static void rmsnorm_bwd_batch(const f32 *P3_RESTRICT X, const f32 *P3_RESTRICT g,
                              const f32 *P3_RESTRICT inv_rms, const f32 *P3_RESTRICT dY,
                              f32 *P3_RESTRICT dX, f32 *P3_RESTRICT dg, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt  = X + (size_t)t * D;
        const f32 *dyt = dY + (size_t)t * D;
        f32 *dxt       = dX + (size_t)t * D;
        f32 ir = inv_rms[t];
        f32 dot = 0.0f;
        for (int i = 0; i < D; ++i) {
            f32 u = xt[i] * ir;
            dot += (dyt[i] * g[i]) * u;
            dg[i] += dyt[i] * u;
        }
        dot /= (f32)D;
        for (int i = 0; i < D; ++i) {
            f32 u = xt[i] * ir;
            dxt[i] += ir * (dyt[i] * g[i] - u * dot);
        }
    }
}

/* ---------- Parameter Counting & Layout ---------- */

static size_t layer_param_count(P3Config cfg) {
    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    size_t common = 2 * D + 4 * D * D + 3 * D_ff * D; /* gammas + Wq/Wk/Wv/Wo + SwiGLU */
    if (cfg.arch == P3_ROPE_TRANSFORMER) return common;
    if (cfg.arch == P3_HOUSEHOLDER_DELTA) {
        return common + D * D + 2 * H * D + 2 * H + (1 + H);
    }
    /* P3_KHL_V3 */
    return common + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C);
}

size_t p3_count_params(P3Config cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D;
    return V * D + (size_t)cfg.n_layers * layer_param_count(cfg) + D + V * D + V;
}

static size_t seq_layer_ws_floats(P3Config cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2;
    if (cfg.arch == P3_ROPE_TRANSFORMER) {
        return 4 * (size_t)L * D + H * (size_t)L * (size_t)L + 64;
    }
    if (cfg.arch == P3_HOUSEHOLDER_DELTA) {
        return (11 * (size_t)L + 1) * D + 4 * (size_t)L * H + ((size_t)L + 1) * H * dd + 64;
    }
    /* P3_KHL_V3 */
    return (15 * (size_t)L + 1) * D + 9 * (size_t)L * H +
           (5 * (size_t)L + 2) * H * dd + 2 * ((size_t)L + 1) * C + 64;
}

void p3_model_init(P3Model *m, P3Config cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    m->n_params = p3_count_params(cfg);
    m->has_optimizer = alloc_train;
    m->has_train_bufs = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads  = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
    }
    m->layers = (P3Layer *)calloc((size_t)cfg.n_layers, sizeof(P3Layer));

    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2, V = (size_t)cfg.V;
    f32 *p = m->params;
    m->emb = p; p += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P3Layer *ly = &m->layers[l];
        ly->gamma1 = p; p += D;
        ly->gamma2 = p; p += D;
        ly->Wq = p; p += D * D;
        ly->Wk = p; p += D * D;
        ly->Wv = p; p += D * D;
        ly->Wo = p; p += D * D;
        if (cfg.arch == P3_HOUSEHOLDER_DELTA) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D;
            ly->b_g1    = p; p += H;
            ly->W_g2    = p; p += H * D;
            ly->b_g2    = p; p += H;
            ly->scalars = p; p += (1 + H);
        } else if (cfg.arch == P3_KHL_V3) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D;
            ly->b_g1    = p; p += H;
            ly->W_g2    = p; p += H * D;
            ly->b_g2    = p; p += H;
            ly->W_g3    = p; p += H * D;
            ly->b_g3    = p; p += H;
            ly->W_g4    = p; p += H * D;
            ly->b_g4    = p; p += H;
            ly->scalars = p; p += (1 + H + 3 * C);
        }
        ly->W_gate = p; p += D_ff * D;
        ly->W_up   = p; p += D_ff * D;
        ly->W_down = p; p += D * D_ff;
    }
    m->gamma_final = p; p += D;
    m->W_head      = p; p += V * D;
    m->b_head      = p;

    /* Deterministic weight initialization */
    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d   = 1.0f / sqrtf((f32)D);
    f32 s_ff  = 1.0f / sqrtf((f32)D_ff);
    f32 s_res = s_d / sqrtf(2.0f * (f32)cfg.n_layers);
    f32 s_ffr = s_ff / sqrtf(2.0f * (f32)cfg.n_layers);

    p3_init_mat(m->emb, V * D, &rng, 0.25f);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P3Layer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) { ly->gamma1[i] = 1.0f; ly->gamma2[i] = 1.0f; }
        p3_init_mat(ly->Wq, D * D, &rng, s_d);
        p3_init_mat(ly->Wk, D * D, &rng, s_d);
        p3_init_mat(ly->Wv, D * D, &rng, s_d);
        p3_init_mat(ly->Wo, D * D, &rng, s_res);

        if (cfg.arch == P3_HOUSEHOLDER_DELTA) {
            p3_init_mat(ly->W_bind, D * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g1, H * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g2, H * D, &rng, s_d * 0.5f);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = 0.0f; ly->b_g2[h] = 3.0f; }
            ly->scalars[0] = 0.0f;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = 0.2f;
        } else if (cfg.arch == P3_KHL_V3) {
            p3_init_mat(ly->W_bind, D * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g1, H * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g2, H * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g3, H * D, &rng, s_d * 0.5f);
            p3_init_mat(ly->W_g4, H * D, &rng, s_d * 0.5f);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = 2.5f; /* lam ~ 0.92 */
                ly->b_g2[h] = 0.0f; /* w = 0.50 */
                ly->b_g3[h] = 3.0f; /* gam ~ 0.953 */
                ly->b_g4[h] = 0.0f; /* tau = 1.0 neutral init! */
            }
            ly->scalars[0] = 0.0f;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = 0.2f;
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = -3.0f + 3.5f * frac;
                ly->scalars[1 + H + C + ci]     = 0.1f + 1.2f * frac;
                ly->scalars[1 + H + 2 * C + ci] = 0.25f;
            }
        }
        p3_init_mat(ly->W_gate, D_ff * D, &rng, s_d);
        p3_init_mat(ly->W_up,   D_ff * D, &rng, s_d);
        p3_init_mat(ly->W_down, D * D_ff, &rng, s_ffr);
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = 1.0f;
    p3_init_mat(m->W_head, V * D, &rng, s_d * 0.5f);

    if (alloc_train) {
        size_t L = (size_t)cfg.max_L;
        size_t per_l_act = 5 * L * D + 2 * L + 3 * L * D_ff;
        size_t act_cap   = (size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64;
        m->act_buf = (f32 *)calloc(act_cap, sizeof(f32));

        size_t per_l_seq = seq_layer_ws_floats(cfg, cfg.max_L);
        m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_seq, sizeof(f32));

        size_t dd = (D / H) * (D / H);
        size_t g_cap = 8 * L * D + 4 * L * D_ff + L * V + 6 * H * dd + 16 * D + 8 * H + 2 * L + 1024;
        m->grad_buf = (f32 *)calloc(g_cap, sizeof(f32));
    }
}

void p3_model_free(P3Model *m) {
    free(m->params);
    free(m->grads);
    free(m->m_adam);
    free(m->v_adam);
    free(m->layers);
    free(m->act_buf);
    free(m->seq_buf);
    free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p3_model_zero_grad(P3Model *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P3Model *m, const f32 *ptr) {
    return m->grads + (ptr - m->params);
}

/* ---------- RoPE Helper ---------- */
static void rope_vec(f32 *vec, int t, int H, int d, int inv) {
    for (int h = 0; h < H; ++h) {
        f32 *vh = vec + h * d;
        for (int p = 0; p < d / 2; ++p) {
            f32 freq  = powf(10000.0f, -2.0f * (f32)p / (f32)d);
            f32 theta = (f32)t * freq;
            f32 co = cosf(theta);
            f32 si = inv ? -sinf(theta) : sinf(theta);
            f32 x0 = vh[2 * p], x1 = vh[2 * p + 1];
            vh[2 * p]     = co * x0 - si * x1;
            vh[2 * p + 1] = si * x0 + co * x1;
        }
    }
}

/* ---------- Bilinear Context Key/Query Binding ---------- */
static void bind_norm_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn,
                          int D, int H, int d) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        vt[i] = v0[i] * (1.0f + m[i]) + v0[ip] * m[i];
    }
    for (int h = 0; h < H; ++h) {
        f32 ss = 0.0f;
        for (int i = 0; i < d; ++i) { f32 val = vt[h * d + i]; ss += val * val; }
        f32 in = 1.0f / sqrtf(ss + 1e-5f);
        invn[h] = in;
        for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * in;
    }
}

static void bind_norm_bwd(const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                          const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt_tmp,
                          int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        f32 dot = 0.0f;
        for (int i = 0; i < d; ++i) dot += dvo[h * d + i] * vo[h * d + i];
        f32 in = invn[h];
        for (int i = 0; i < d; ++i) dvt_tmp[h * d + i] = in * (dvo[h * d + i] - vo[h * d + i] * dot);
    }
    memset(dv0, 0, (size_t)D * sizeof(f32));
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        f32 g = dvt_tmp[i];
        dv0[i]  += g * (1.0f + m[i]);
        dv0[ip] += g * m[i];
        dm[i]   += g * (v0[i] + v0[ip]);
    }
}

/* ---------- Sequence Mixing Forward/Backward per Layer ---------- */

static void rope_seq_fwd(const P3Layer *ly, const f32 *X, f32 *Y, int L,
                         int D, int H, f32 *ws) {
    int d = D / H;
    f32 scale = 1.0f / sqrtf((f32)d);
    f32 *Q = ws;
    f32 *K = Q + (size_t)L * D;
    f32 *V = K + (size_t)L * D;
    f32 *O = V + (size_t)L * D;
    f32 *attn = O + (size_t)L * D;

    gemm_nt_fwd(X, ly->Wq, NULL, Q, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, K, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, V, L, D, D);

    for (int t = 0; t < L; ++t) {
        rope_vec(Q + (size_t)t * D, t, H, d, 0);
        rope_vec(K + (size_t)t * D, t, H, d, 0);
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *ah = attn + (size_t)h * L * L;
        for (int t = 0; t < L; ++t) {
            const f32 *qt = Q + (size_t)t * D + h * d;
            f32 *row = ah + (size_t)t * L;
            f32 mx = -1e30f;
            for (int j = 0; j <= t; ++j) {
                const f32 *kj = K + (size_t)j * D + h * d;
                f32 dot = 0.0f;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                f32 sc = dot * scale;
                row[j] = sc;
                if (sc > mx) mx = sc;
            }
            f32 sum = 0.0f;
            for (int j = 0; j <= t; ++j) { row[j] = expf(row[j] - mx); sum += row[j]; }
            f32 inv_s = 1.0f / sum;
            f32 *ot = O + (size_t)t * D + h * d;
            for (int i = 0; i < d; ++i) ot[i] = 0.0f;
            for (int j = 0; j <= t; ++j) {
                f32 w = row[j] * inv_s;
                row[j] = w;
                const f32 *vj = V + (size_t)j * D + h * d;
                for (int i = 0; i < d; ++i) ot[i] += w * vj[i];
            }
        }
    }
    gemm_nt_fwd(O, ly->Wo, NULL, Y, L, D, D);
}

static void rope_seq_bwd(const P3Model *m, const P3Layer *ly, const f32 *X,
                         const f32 *dY, f32 *dX, int L, int D, int H,
                         const f32 *ws, f32 *gbuf) {
    int d = D / H;
    f32 scale = 1.0f / sqrtf((f32)d);
    const f32 *Q = ws;
    const f32 *K = Q + (size_t)L * D;
    const f32 *V = K + (size_t)L * D;
    const f32 *O = V + (size_t)L * D;
    const f32 *attn = O + (size_t)L * D;

    f32 *dQ = gbuf;
    f32 *dK = dQ + (size_t)L * D;
    f32 *dV = dK + (size_t)L * D;
    f32 *dO = dV + (size_t)L * D;
    memset(dQ, 0, (size_t)4 * L * D * sizeof(f32));

    gemm_nt_bwd(O, ly->Wo, dY, dO, gptr(m, ly->Wo), NULL, L, D, D);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *ah = attn + (size_t)h * L * L;
        f32 *dalpha = (f32 *)malloc((size_t)L * sizeof(f32));
        for (int t = 0; t < L; ++t) {
            const f32 *row = ah + (size_t)t * L;
            const f32 *dot_o = dO + (size_t)t * D + h * d;
            f32 sum_ad = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const f32 *vj = V + (size_t)j * D + h * d;
                f32 *dvj = dV + (size_t)j * D + h * d;
                f32 da = 0.0f, w = row[j];
                for (int i = 0; i < d; ++i) { da += dot_o[i] * vj[i]; dvj[i] += w * dot_o[i]; }
                dalpha[j] = da;
                sum_ad += w * da;
            }
            const f32 *qt = Q + (size_t)t * D + h * d;
            f32 *dqt = dQ + (size_t)t * D + h * d;
            for (int j = 0; j <= t; ++j) {
                f32 ds = row[j] * (dalpha[j] - sum_ad) * scale;
                const f32 *kj = K + (size_t)j * D + h * d;
                f32 *dkj = dK + (size_t)j * D + h * d;
                for (int i = 0; i < d; ++i) { dqt[i] += ds * kj[i]; dkj[i] += ds * qt[i]; }
            }
        }
        free(dalpha);
    }

    for (int t = 0; t < L; ++t) {
        rope_vec(dQ + (size_t)t * D, t, H, d, 1);
        rope_vec(dK + (size_t)t * D, t, H, d, 1);
    }
    gemm_nt_bwd(X, ly->Wq, dQ, dX, gptr(m, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dK, dX, gptr(m, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dV, dX, gptr(m, ly->Wv), NULL, L, D, D);
}

/* ---------- Householder-Delta Batched-Projection + Head-Parallel Recurrence ---------- */

static void hdelta_seq_fwd(const P3Layer *ly, const f32 *X, f32 *Y, int L,
                           int D, int H, f32 *ws) {
    int d = D / H, dd = d * d;
    f32 *c       = ws;
    f32 *m       = c + (size_t)(L + 1) * D;
    f32 *q0      = m + (size_t)L * D;
    f32 *k0      = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D;
    f32 *k_tilde = q_tilde + (size_t)L * D;
    f32 *q       = k_tilde + (size_t)L * D;
    f32 *k       = q + (size_t)L * D;
    f32 *v       = k + (size_t)L * D;
    f32 *p_vec   = v + (size_t)L * D;
    f32 *o_vec   = p_vec + (size_t)L * D;
    f32 *q_invn  = o_vec + (size_t)L * D;
    f32 *k_invn  = q_invn + (size_t)L * H;
    f32 *beta    = k_invn + (size_t)L * H;
    f32 *lam     = beta + (size_t)L * H;
    f32 *S       = lam + (size_t)L * H;

    f32 rho_c = sig_f32(ly->scalars[0]);
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D;
        const f32 *xt = X + (size_t)t * D;
        f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0f - rho_c) * xt[i];
    }

    /* All linear projections via fast batched GEMM! */
    gemm_nt_fwd(c, ly->W_bind, NULL, m,  L, D, D); /* c[0..L-1] is c_prev! */
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, beta, L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, lam,  L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        beta[i] = 2.0f * sig_f32(beta[i]);
        lam[i]  = sig_f32(lam[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    /* Head-parallel recurrence! */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = S + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32));
        f32 s0 = ly->scalars[1 + h];
        for (int i = 0; i < d; ++i) S0[i * d + i] = s0;

        for (int t = 0; t < L; ++t) {
            f32 bt = beta[(size_t)t * H + h];
            f32 lt = lam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d;
            const f32 *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d;
            f32 *pt       = p_vec + (size_t)t * D + h * d;
            f32 *ot       = o_vec + (size_t)t * D + h * d;

            for (int i = 0; i < d; ++i) {
                const f32 *row = Sp + i * d;
                f32 pa = 0.0f;
                for (int j = 0; j < d; ++j) pa += row[j] * kt[j];
                pt[i] = pa;
                f32 bei = bt * (vt[i] - lt * pa);
                f32 *rc = Sc + i * d;
                f32 oa = 0.0f;
                for (int j = 0; j < d; ++j) {
                    f32 sv = lt * row[j] + bei * kt[j];
                    rc[j] = sv;
                    oa += sv * qt[j];
                }
                ot[i] = oa;
            }
        }
    }
    gemm_nt_fwd(o_vec, ly->Wo, NULL, Y, L, D, D);
}

static void hdelta_seq_bwd(const P3Model *mod, const P3Layer *ly, const f32 *X,
                           const f32 *dY, f32 *dX, int L, int D, int H,
                           const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d;
    const f32 *c       = ws;
    const f32 *m       = c + (size_t)(L + 1) * D;
    const f32 *q0      = m + (size_t)L * D;
    const f32 *k0      = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D;
    const f32 *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q       = k_tilde + (size_t)L * D;
    const f32 *k       = q + (size_t)L * D;
    const f32 *v       = k + (size_t)L * D;
    const f32 *p_vec   = v + (size_t)L * D;
    const f32 *o_vec   = p_vec + (size_t)L * D;
    const f32 *q_invn  = o_vec + (size_t)L * D;
    const f32 *k_invn  = q_invn + (size_t)L * H;
    const f32 *beta    = k_invn + (size_t)L * H;
    const f32 *lam     = beta + (size_t)L * H;
    const f32 *S       = lam + (size_t)L * H;

    f32 *do_v   = gbuf;
    f32 *dq     = do_v + (size_t)L * D;
    f32 *dk     = dq + (size_t)L * D;
    f32 *dv     = dk + (size_t)L * D;
    f32 *dq0    = dv + (size_t)L * D;
    f32 *dk0    = dq0 + (size_t)L * D;
    f32 *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in  = dm_raw + (size_t)L * D;
    f32 *draw_b = dc_in + (size_t)L * D;
    f32 *draw_l = draw_b + (size_t)L * H;
    f32 *dS_all = draw_l + (size_t)L * H;

    memset(do_v, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_vec, ly->Wo, dY, do_v, gptr(mod, ly->Wo), NULL, L, D, D);

    f32 *dsc = gptr(mod, ly->scalars);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dSh = dS_all + (size_t)h * dd;
        memset(dSh, 0, (size_t)dd * sizeof(f32));
        f32 *dp_v = (f32 *)malloc((size_t)2 * d * sizeof(f32));
        f32 *e_v  = dp_v + d;

        for (int t = L - 1; t >= 0; --t) {
            f32 bt = beta[(size_t)t * H + h];
            f32 lt = lam[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d;
            const f32 *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d;
            const f32 *pt = p_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_v + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d;
            f32 *dkt = dk + (size_t)t * D + h * d;
            f32 *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < d; ++j) dqt[j] = 0.0f;
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i];
                const f32 *sc_r = Sc + i * d;
                f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }

            f32 dbeta = 0.0f, dlam_p = 0.0f;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * d;
                f32 acc = 0.0f;
                for (int j = 0; j < d; ++j) acc += ds_r[j] * kt[j];
                e_v[i] = vt[i] - lt * pt[i];
                dbeta  += e_v[i] * acc;
                dlam_p += pt[i] * acc;
                dvt[i]  = bt * acc;
                dp_v[i] = -bt * lt * acc;
            }
            for (int j = 0; j < d; ++j) dkt[j] = 0.0f;
            f32 tr_ds_sp = 0.0f;
            for (int i = 0; i < d; ++i) {
                f32 bei = bt * e_v[i], dpi = dp_v[i];
                const f32 *ds_r = dSh + i * d;
                const f32 *sp_r = Sp + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j] += bei * ds_r[j] + dpi * sp_r[j];
                    tr_ds_sp += ds_r[j] * sp_r[j];
                }
            }
            draw_b[(size_t)t * H + h] = dbeta * bt * (1.0f - 0.5f * bt);
            draw_l[(size_t)t * H + h] = (tr_ds_sp - bt * dlam_p) * lt * (1.0f - lt);

            for (int i = 0; i < d; ++i) {
                f32 dpi = dp_v[i];
                f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) ds_r[j] = lt * ds_r[j] + dpi * kt[j];
            }
        }
        f32 tr = 0.0f;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dsc[1 + h] += tr;
        free(dp_v);
    }

    f32 *tmp_dvt = (f32 *)malloc((size_t)D * sizeof(f32));
    f32 *dm_t    = (f32 *)malloc((size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D,
                      dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D,
                      dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D;
        f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * (1.0f - mt[i] * mt[i]);
    }
    free(tmp_dvt);
    free(dm_t);

    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_b, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_l, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);

    f32 rho_c = sig_f32(ly->scalars[0]);
    f32 drho_c = 0.0f;
    f32 *dc_carry = (f32 *)calloc((size_t)D, sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D;
        const f32 *xt = X + (size_t)t * D;
        f32 *dxt      = dX + (size_t)t * D;
        const f32 *dci = dc_in + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]);
            dxt[i] += g * (1.0f - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * (1.0f - rho_c);
    free(dc_carry);
}

/* ---------- KHL-v3 Batched-Projection + Head-Parallel Congruence-Consistent H*P*H^T ---------- */

static void khl_v3_seq_fwd(const P3Layer *ly, const f32 *X, f32 *Y, int L,
                           int D, int H, f32 *ws) {
    int d = D / H, dd = d * d, C = D / 2;
    f32 *c       = ws;
    f32 *m       = c + (size_t)(L + 1) * D;
    f32 *q0      = m + (size_t)L * D;
    f32 *k0      = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D;
    f32 *k_tilde = q_tilde + (size_t)L * D;
    f32 *q       = k_tilde + (size_t)L * D;
    f32 *k       = q + (size_t)L * D;
    f32 *v       = k + (size_t)L * D;
    f32 *u_vec   = v + (size_t)L * D;
    f32 *p_vec   = u_vec + (size_t)L * D;
    f32 *qS_vec  = p_vec + (size_t)L * D;
    f32 *z_vec   = qS_vec + (size_t)L * D;
    f32 *o_khl   = z_vec + (size_t)L * D;
    f32 *o_tot   = o_khl + (size_t)L * D;
    f32 *q_invn  = o_tot + (size_t)L * D;
    f32 *k_invn  = q_invn + (size_t)L * H;
    f32 *lam     = k_invn + (size_t)L * H;
    f32 *w_gate  = lam + (size_t)L * H;
    f32 *gam     = w_gate + (size_t)L * H;
    f32 *tau     = gam + (size_t)L * H;
    f32 *eta_sc  = tau + (size_t)L * H;
    f32 *s_den   = eta_sc + (size_t)L * H;
    f32 *zeta_sv = s_den + (size_t)L * H;
    f32 *S       = zeta_sv + (size_t)L * H;
    f32 *S_mid   = S + (size_t)(L + 1) * H * dd;
    f32 *P       = S_mid + (size_t)L * H * dd;
    f32 *Ptilde  = P + (size_t)(L + 1) * H * dd;
    f32 *P_mid   = Ptilde + (size_t)L * H * dd;
    f32 *lap_re  = P_mid + (size_t)L * H * dd;
    f32 *lap_im  = lap_re + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H;
    const f32 *lap_w     = lap_a_raw + C;
    const f32 *lap_mix   = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D;
        const f32 *xt = X + (size_t)t * D;
        f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0f - rho_c) * xt[i];
    }

    /* All linear projections via fast batched GEMM */
    gemm_nt_fwd(c, ly->W_bind, NULL, m,  L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,    L, H, D);
    gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate, L, H, D);
    gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam,    L, H, D);
    gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau,    L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i]    = sig_f32(lam[i]);
        w_gate[i] = sig_f32(w_gate[i]);
        gam[i]    = sig_f32(gam[i]);
        tau[i]    = 2.0f * sig_f32(tau[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_fwd(q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
                      k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);
    }

    /* Parallel Laplace context bank */
    memset(lap_re, 0, (size_t)C * sizeof(f32));
    memset(lap_im, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + 1e-4f));
        f32 a_re = r * cosf(lap_w[ci]);
        f32 a_im = r * sinf(lap_w[ci]);
        f32 b_sc = 1.0f - r;
        f32 hr = 0.0f, hi = 0.0f;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    /* Head-parallel KHL-v3 recurrence! */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = S + (size_t)h * dd;
        f32 *P0 = P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32));
        memset(P0, 0, (size_t)dd * sizeof(f32));
        f32 s0 = ly->scalars[1 + h];
        for (int i = 0; i < d; ++i) { S0[i * d + i] = s0; P0[i * d + i] = 1.0f; }

        for (int t = 0; t < L; ++t) {
            f32 lt = lam[(size_t)t * H + h];
            f32 wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h];
            f32 tt = tau[(size_t)t * H + h];

            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sm       = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pt       = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pm       = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pc       = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;

            const f32 *kt = k + (size_t)t * D + h * d;
            const f32 *qt = q + (size_t)t * D + h * d;
            const f32 *vt = v + (size_t)t * D + h * d;
            f32 *ut       = u_vec + (size_t)t * D + h * d;
            f32 *pt       = p_vec + (size_t)t * D + h * d;
            f32 *qst      = qS_vec + (size_t)t * D + h * d;
            f32 *zt       = z_vec + (size_t)t * D + h * d;
            f32 *ok       = o_khl + (size_t)t * D + h * d;

            f32 alpha = 0.0f;
            for (int i = 0; i < d; ++i) {
                const f32 *pp_r = Pp + i * d;
                const f32 *sp_r = Sp + i * d;
                f32 *pt_r = Pt + i * d;
                f32 ua = 0.0f, pa = 0.0f;
                for (int j = 0; j < d; ++j) {
                    f32 ptv = lt * pp_r[j] + (i == j ? (1.0f - lt) : 0.0f);
                    pt_r[j] = ptv;
                    ua += ptv * kt[j];
                    pa += sp_r[j] * kt[j];
                }
                ut[i] = ua;
                pt[i] = pa;
                alpha += kt[i] * ua;
            }
            f32 sd = 1.0f + wt * alpha;
            f32 et = wt / sd;
            s_den[(size_t)t * H + h]  = sd;
            eta_sc[(size_t)t * H + h] = et;

            for (int i = 0; i < d; ++i) {
                f32 e_et = (vt[i] - gt * pt[i]) * et;
                f32 u_et = ut[i] * et;
                const f32 *sp_r = Sp + i * d;
                const f32 *pt_r = Pt + i * d;
                f32 *sm_r = Sm + i * d;
                f32 *pm_r = Pm + i * d;
                f32 qsa = 0.0f, za = 0.0f;
                for (int j = 0; j < d; ++j) {
                    f32 smv = gt * sp_r[j] + e_et * ut[j];
                    f32 pmv = pt_r[j] - u_et * ut[j];
                    sm_r[j] = smv;
                    pm_r[j] = pmv;
                    qsa += smv * kt[j];
                    za  += pmv * kt[j];
                }
                qst[i] = qsa;
                zt[i]  = za;
            }

            f32 zeta = 0.0f;
            for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
            zeta_sv[(size_t)t * H + h] = zeta;
            f32 t2_zeta = tt * tt * zeta;

            for (int i = 0; i < d; ++i) {
                const f32 *sm_r = Sm + i * d;
                const f32 *pm_r = Pm + i * d;
                f32 *sc_r = Sc + i * d;
                f32 *pc_r = Pc + i * d;
                f32 oa = 0.0f;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                    f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j])
                                      + t2_zeta * kt[i] * kt[j];
                    sc_r[j] = scv;
                    pc_r[j] = pcv;
                    oa += scv * qt[j];
                }
                ok[i] = oa;
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D;
        const f32 *ok = o_khl + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C;
        const f32 *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = ok[2 * ci]     + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v3_seq_bwd(const P3Model *mod, const P3Layer *ly, const f32 *X,
                           const f32 *dY, f32 *dX, int L, int D, int H,
                           const f32 *ws, f32 *gbuf) {
    int d = D / H, dd = d * d, C = D / 2;
    const f32 *c       = ws;
    const f32 *m       = c + (size_t)(L + 1) * D;
    const f32 *q0      = m + (size_t)L * D;
    const f32 *k0      = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D;
    const f32 *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q       = k_tilde + (size_t)L * D;
    const f32 *k       = q + (size_t)L * D;
    const f32 *v       = k + (size_t)L * D;
    const f32 *u_vec   = v + (size_t)L * D;
    const f32 *p_vec   = u_vec + (size_t)L * D;
    const f32 *qS_vec  = p_vec + (size_t)L * D;
    const f32 *z_vec   = qS_vec + (size_t)L * D;
    const f32 *o_khl   = z_vec + (size_t)L * D;
    const f32 *o_tot   = o_khl + (size_t)L * D;
    const f32 *q_invn  = o_tot + (size_t)L * D;
    const f32 *k_invn  = q_invn + (size_t)L * H;
    const f32 *lam     = k_invn + (size_t)L * H;
    const f32 *w_gate  = lam + (size_t)L * H;
    const f32 *gam     = w_gate + (size_t)L * H;
    const f32 *tau     = gam + (size_t)L * H;
    const f32 *eta_sc  = tau + (size_t)L * H;
    const f32 *s_den   = eta_sc + (size_t)L * H;
    const f32 *zeta_sv = s_den + (size_t)L * H;
    const f32 *S       = zeta_sv + (size_t)L * H;
    const f32 *S_mid   = S + (size_t)(L + 1) * H * dd;
    const f32 *P       = S_mid + (size_t)L * H * dd;
    const f32 *Ptilde  = P + (size_t)(L + 1) * H * dd;
    const f32 *P_mid   = Ptilde + (size_t)L * H * dd;
    const f32 *lap_re  = P_mid + (size_t)L * H * dd;
    const f32 *lap_im  = lap_re + (size_t)(L + 1) * C;

    f32 *do_t   = gbuf;
    f32 *dq     = do_t + (size_t)L * D;
    f32 *dk     = dq + (size_t)L * D;
    f32 *dv     = dk + (size_t)L * D;
    f32 *dq0    = dv + (size_t)L * D;
    f32 *dk0    = dq0 + (size_t)L * D;
    f32 *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in  = dm_raw + (size_t)L * D;
    f32 *draw_l = dc_in + (size_t)L * D;
    f32 *draw_w = draw_l + (size_t)L * H;
    f32 *draw_g = draw_w + (size_t)L * H;
    f32 *draw_t = draw_g + (size_t)L * H;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);

    const f32 *lap_a_raw = ly->scalars + 1 + H;
    const f32 *lap_w     = lap_a_raw + C;
    const f32 *lap_mix   = lap_w + C;
    f32 *dsc    = gptr(mod, ly->scalars);
    f32 *dlap_a = dsc + 1 + H;
    f32 *dlap_w = dlap_a + C;
    f32 *dlap_m = dlap_w + C;

    /* Backprop Laplace context branch */
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + 1e-4f));
        f32 co = cosf(lap_w[ci]), si = sinf(lap_w[ci]);
        f32 a_re = r * co, a_im = r * si, b_sc = 1.0f - r;
        f32 sig_a = sig_f32(lap_a_raw[ci]);
        f32 dhr_c = 0.0f, dhi_c = 0.0f;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *dxt      = dX + (size_t)t * D;
            const f32 *dot = do_t + (size_t)t * D;
            f32 lre_c = lap_re[(size_t)(t + 1) * C + ci];
            f32 lim_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lre_p = lap_re[(size_t)t * C + ci];
            f32 lim_p = lap_im[(size_t)t * C + ci];

            dlap_m[ci] += dot[2 * ci] * lre_c + dot[2 * ci + 1] * lim_c;
            f32 dhr = dhr_c + dot[2 * ci] * lap_mix[ci];
            f32 dhi = dhi_c + dot[2 * ci + 1] * lap_mix[ci];

            dxt[2 * ci]     += dhr * b_sc;
            dxt[2 * ci + 1] += dhi * b_sc;

            f32 da_re = dhr * lre_p + dhi * lim_p;
            f32 da_im = -dhr * lim_p + dhi * lre_p;
            f32 dr = da_re * co + da_im * si - (dhr * xt[2 * ci] + dhi * xt[2 * ci + 1]);
            dlap_a[ci] += dr * (-r) * sig_a;
            dlap_w[ci] += da_re * (-r * si) + da_im * (r * co);

            dhr_c = a_re * dhr + a_im * dhi;
            dhi_c = -a_im * dhr + a_re * dhi;
        }
    }

    /* Head-parallel KHL-v3 backward! */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dSh = (f32 *)calloc((size_t)dd, sizeof(f32));
        f32 *dPh = (f32 *)calloc((size_t)dd, sizeof(f32));
        f32 *dPt = (f32 *)malloc((size_t)dd * sizeof(f32));
        f32 *dSm = (f32 *)malloc((size_t)dd * sizeof(f32));
        f32 *dPm = (f32 *)malloc((size_t)dd * sizeof(f32));
        f32 *vecs = (f32 *)malloc((size_t)8 * d * sizeof(f32));
        f32 *de_v = vecs, *dg_v = vecs + d, *du_v = vecs + 2*d, *e_v = vecs + 3*d;
        f32 *ak_v = vecs + 4*d, *az_v = vecs + 5*d, *dz_v = vecs + 6*d, *dqS_v = vecs + 7*d;

        for (int t = L - 1; t >= 0; --t) {
            f32 lt   = lam[(size_t)t * H + h];
            f32 wt   = w_gate[(size_t)t * H + h];
            f32 gt   = gam[(size_t)t * H + h];
            f32 tt   = tau[(size_t)t * H + h];
            f32 et   = eta_sc[(size_t)t * H + h];
            f32 sd   = s_den[(size_t)t * H + h];
            f32 zeta = zeta_sv[(size_t)t * H + h];

            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;

            const f32 *kt  = k + (size_t)t * D + h * d;
            const f32 *qt  = q + (size_t)t * D + h * d;
            const f32 *vt  = v + (size_t)t * D + h * d;
            const f32 *ut  = u_vec + (size_t)t * D + h * d;
            const f32 *pt  = p_vec + (size_t)t * D + h * d;
            const f32 *qst = qS_vec + (size_t)t * D + h * d;
            const f32 *zt  = z_vec + (size_t)t * D + h * d;
            const f32 *ot_g = do_t + (size_t)t * D + h * d;

            f32 *dqt = dq + (size_t)t * D + h * d;
            f32 *dkt = dk + (size_t)t * D + h * d;
            f32 *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < d; ++j) { dqt[j] = 0.0f; dkt[j] = 0.0f; }
            for (int i = 0; i < d; ++i) {
                f32 gi = ot_g[i];
                const f32 *sc_r = Sc + i * d;
                f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }

            /* Substep B backward: S_curr = S_mid - tau * qS * k^T */
            f32 dtau = 0.0f;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dSh + i * d;
                f32 rs = 0.0f;
                for (int j = 0; j < d; ++j) rs += ds_r[j] * kt[j];
                dtau    -= qst[i] * rs;
                dqS_v[i] = -tt * rs;
            }
            for (int i = 0; i < d; ++i) {
                f32 t_qsi = -tt * qst[i], dqsi = dqS_v[i];
                const f32 *ds_r = dSh + i * d;
                const f32 *sm_r = Sm + i * d;
                f32 *dsm_r = dSm + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]   += t_qsi * ds_r[j] + dqsi * sm_r[j];
                    dsm_r[j]  = ds_r[j] + dqsi * kt[j];
                }
            }

            /* Substep B backward: P_curr = P_mid - tau*(z k^T + k z^T) + tau^2 * zeta * k k^T */
            f32 c_kk = 0.0f;
            for (int i = 0; i < d; ++i) {
                f32 ak = 0.0f, az = 0.0f, dpk = 0.0f;
                for (int j = 0; j < d; ++j) {
                    f32 aij = dPh[i * d + j] + dPh[j * d + i];
                    ak  += aij * kt[j];
                    az  += aij * zt[j];
                    dpk += dPh[i * d + j] * kt[j];
                }
                ak_v[i] = ak; az_v[i] = az; c_kk += kt[i] * dpk;
            }
            f32 dzeta = tt * tt * c_kk;
            for (int i = 0; i < d; ++i) {
                dtau   += -zt[i] * ak_v[i];
                dz_v[i] = -tt * ak_v[i] + dzeta * kt[i];
                dkt[i] += -tt * az_v[i] + tt * tt * zeta * ak_v[i] + dzeta * zt[i];
            }
            dtau += 2.0f * tt * zeta * c_kk;
            draw_t[(size_t)t * H + h] = dtau * tt * (1.0f - 0.5f * tt);

            for (int i = 0; i < d; ++i) {
                f32 dzi = dz_v[i];
                const f32 *pm_r = Pm + i * d;
                const f32 *dp_r = dPh + i * d;
                f32 *dpm_r = dPm + i * d;
                for (int j = 0; j < d; ++j) {
                    dpm_r[j] = dp_r[j] + dzi * kt[j];
                    dkt[j]  += pm_r[j] * dzi;
                }
            }

            /* Substep A backward: Kalman write + S decay */
            for (int j = 0; j < d; ++j) dg_v[j] = 0.0f;
            f32 dgam_p = 0.0f;
            for (int i = 0; i < d; ++i) {
                e_v[i] = vt[i] - gt * pt[i];
                const f32 *dsm_r = dSm + i * d;
                f32 de = 0.0f;
                for (int j = 0; j < d; ++j) {
                    de      += dsm_r[j] * (et * ut[j]);
                    dg_v[j] += dsm_r[j] * e_v[i];
                }
                de_v[i] = de; dvt[i] = de; dgam_p += pt[i] * de;
            }
            f32 tr_dsm_sp = 0.0f;
            for (int i = 0; i < d; ++i) {
                f32 dpi = -gt * de_v[i];
                const f32 *sp_r  = Sp + i * d;
                const f32 *dsm_r = dSm + i * d;
                f32 *ds_r = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    tr_dsm_sp += dsm_r[j] * sp_r[j];
                    dkt[j]    += sp_r[j] * dpi;
                    ds_r[j]    = gt * dsm_r[j] + dpi * kt[j];
                }
            }
            draw_g[(size_t)t * H + h] = (tr_dsm_sp - dgam_p) * gt * (1.0f - gt);

            f32 deta = 0.0f;
            for (int i = 0; i < d; ++i) {
                deta += dg_v[i] * ut[i];
                f32 dp_u = 0.0f, dpt_u = 0.0f;
                for (int j = 0; j < d; ++j) {
                    dp_u  += dPm[i * d + j] * ut[j];
                    dpt_u += dPm[j * d + i] * ut[j];
                }
                deta   -= ut[i] * dp_u;
                du_v[i] = et * dg_v[i] - et * (dp_u + dpt_u);
            }
            f32 dw     = deta / (sd * sd);
            f32 dalpha = -deta * et * et;
            draw_w[(size_t)t * H + h] = dw * wt * (1.0f - wt);
            for (int i = 0; i < d; ++i) {
                dkt[i]  += dalpha * ut[i];
                du_v[i] += dalpha * kt[i];
            }
            for (int i = 0; i < d; ++i) {
                f32 dui = du_v[i];
                const f32 *pt_r  = Pt + i * d;
                const f32 *dpm_r = dPm + i * d;
                f32 *dpt_r = dPt + i * d;
                for (int j = 0; j < d; ++j) {
                    dpt_r[j] = dpm_r[j] + dui * kt[j];
                    dkt[j]  += pt_r[j] * dui;
                }
            }
            f32 dlam = 0.0f;
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    f32 v_dpt = dPt[i * d + j];
                    dlam += v_dpt * (Pp[i * d + j] - (i == j ? 1.0f : 0.0f));
                    dPh[i * d + j] = lt * v_dpt;
                }
            }
            draw_l[(size_t)t * H + h] = dlam * lt * (1.0f - lt);
        }

        f32 tr = 0.0f;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dsc[1 + h] += tr;

        free(dSh); free(dPh); free(dPt); free(dSm); free(dPm); free(vecs);
    }

    f32 *tmp_dvt = (f32 *)malloc((size_t)D * sizeof(f32));
    f32 *dm_t    = (f32 *)malloc((size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D,
                      dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D,
                      dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D;
        f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * (1.0f - mt[i] * mt[i]);
    }
    free(tmp_dvt);
    free(dm_t);

    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_l, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_w, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    gemm_nt_bwd(X, ly->W_g3, draw_g, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    gemm_nt_bwd(X, ly->W_g4, draw_t, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);

    f32 rho_c = sig_f32(ly->scalars[0]);
    f32 drho_c = 0.0f;
    f32 *dc_carry = (f32 *)calloc((size_t)D, sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D;
        const f32 *xt = X + (size_t)t * D;
        f32 *dxt      = dX + (size_t)t * D;
        const f32 *dci = dc_in + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]);
            dxt[i] += g * (1.0f - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * (1.0f - rho_c);
    free(dc_carry);
}

/* ---------- Full Model Forward & Backward ---------- */

typedef struct {
    f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2, *ff_g, *ff_u, *ff_h;
} P3Acts;

static P3Acts get_acts(const P3Model *m, int l, int L) {
    size_t D = (size_t)m->cfg.D, D_ff = (size_t)m->cfg.D_ff;
    size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    f32 *b = m->act_buf + (size_t)l * per_l;
    P3Acts a;
    a.x_in    = b; b += (size_t)L * D;
    a.x_n1    = b; b += (size_t)L * D;
    a.inv1    = b; b += (size_t)L;
    a.seq_out = b; b += (size_t)L * D;
    a.x_mid   = b; b += (size_t)L * D;
    a.x_n2    = b; b += (size_t)L * D;
    a.inv2    = b; b += (size_t)L;
    a.ff_g    = b; b += (size_t)L * D_ff;
    a.ff_u    = b; b += (size_t)L * D_ff;
    a.ff_h    = b;
    return a;
}

double p3_forward(P3Model *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn    = x_final + (size_t)L * D;
    f32 *inv_f   = x_fn + (size_t)L * D;
    f32 *logits  = inv_f + (size_t)L;

    P3Acts a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t) {
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));
    }

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P3Layer *ly = &m->layers[l];
        P3Acts a = get_acts(m, l, L);
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in : x_final;
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;

        rmsnorm_fwd_batch(a.x_in, ly->gamma1, a.x_n1, a.inv1, L, D);

        if (m->cfg.arch == P3_ROPE_TRANSFORMER)
            rope_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws);
        else if (m->cfg.arch == P3_HOUSEHOLDER_DELTA)
            hdelta_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws);
        else
            khl_v3_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws);

        for (size_t i = 0; i < (size_t)L * D; ++i) a.x_mid[i] = a.x_in[i] + a.seq_out[i];

        rmsnorm_fwd_batch(a.x_mid, ly->gamma2, a.x_n2, a.inv2, L, D);
        gemm_nt_fwd(a.x_n2, ly->W_gate, NULL, a.ff_g, L, D_ff, D);
        gemm_nt_fwd(a.x_n2, ly->W_up,   NULL, a.ff_u, L, D_ff, D);
        for (size_t i = 0; i < (size_t)L * D_ff; ++i) a.ff_h[i] = silu_f32(a.ff_g[i]) * a.ff_u[i];
        gemm_nt_fwd(a.ff_h, ly->W_down, NULL, x_next, L, D, D_ff);
        for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
    }

    rmsnorm_fwd_batch(x_final, m->gamma_final, x_fn, inv_f, L, D);
    gemm_nt_fwd(x_fn, m->W_head, m->b_head, logits, L, V, D);

    if (logits_out) memcpy(logits_out, logits, (size_t)L * V * sizeof(f32));

    if (!targets) return 0.0;
    double tot_loss = 0.0;
    int n_valid = 0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] < 0) continue;
        const f32 *lt = logits + (size_t)t * V;
        f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double s = 0.0;
        for (int i = 0; i < V; ++i) s += exp((double)(lt[i] - mx));
        tot_loss += -(double)(lt[targets[t]] - mx) + log(s);
        n_valid++;
    }
    return n_valid > 0 ? tot_loss / (double)n_valid : 0.0;
}

double p3_forward_backward(P3Model *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    p3_forward(m, tokens, NULL, L, NULL);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn    = x_final + (size_t)L * D;
    f32 *inv_f   = x_fn + (size_t)L * D;
    f32 *logits  = inv_f + (size_t)L;

    int n_valid = 0;
    for (int t = 0; t < L; ++t) if (targets[t] >= 0) n_valid++;
    f32 loss_scale = n_valid > 0 ? (1.0f / (f32)n_valid) : 0.0f;

    f32 *dX      = m->grad_buf;
    f32 *dTmp1   = dX + (size_t)L * D;
    f32 *dTmp2   = dTmp1 + (size_t)L * D;
    f32 *dLogits = dTmp2 + (size_t)L * D;
    f32 *dFF_h   = dLogits + (size_t)L * V;
    f32 *dFF_g   = dFF_h + (size_t)L * D_ff;
    f32 *dFF_u   = dFF_g + (size_t)L * D_ff;
    f32 *sub_gb  = dFF_u + (size_t)L * D_ff;

    double ce_loss = 0.0;
    for (int t = 0; t < L; ++t) {
        f32 *dlt = dLogits + (size_t)t * V;
        if (targets[t] < 0) { memset(dlt, 0, (size_t)V * sizeof(f32)); continue; }
        const f32 *lt = logits + (size_t)t * V;
        f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) { f32 e = expf(lt[i] - mx); dlt[i] = e; sum += (double)e; }
        f32 inv_s = (f32)(1.0 / sum);
        double ptgt = (double)dlt[targets[t]] * (double)inv_s;
        ce_loss += -log(ptgt > 1e-15 ? ptgt : 1e-15) * (double)loss_scale;
        for (int i = 0; i < V; ++i) {
            f32 p = dlt[i] * inv_s;
            dlt[i] = (p - (i == targets[t] ? 1.0f : 0.0f)) * loss_scale;
        }
    }

    memset(dX, 0, (size_t)L * D * sizeof(f32));
    memset(dTmp1, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(x_fn, m->W_head, dLogits, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
    rmsnorm_bwd_batch(x_final, m->gamma_final, inv_f, dTmp1, dX, gptr(m, m->gamma_final), L, D);

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P3Layer *ly = &m->layers[l];
        P3Acts a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;

        memcpy(dTmp1, dX, (size_t)L * D * sizeof(f32)); /* residual skip x_mid -> x_next */

        memset(dFF_h, 0, (size_t)L * D_ff * sizeof(f32));
        gemm_nt_bwd(a.ff_h, ly->W_down, dX, dFF_h, gptr(m, ly->W_down), NULL, L, D, D_ff);

        for (size_t i = 0; i < (size_t)L * D_ff; ++i) {
            f32 fg = a.ff_g[i], fu = a.ff_u[i], df = dFF_h[i];
            f32 sg = sig_f32(fg);
            f32 sl = fg * sg;
            f32 dsilu = sg * (1.0f + fg * (1.0f - sg));
            dFF_g[i] = df * fu * dsilu;
            dFF_u[i] = df * sl;
        }

        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        gemm_nt_bwd(a.x_n2, ly->W_gate, dFF_g, dTmp2, gptr(m, ly->W_gate), NULL, L, D_ff, D);
        gemm_nt_bwd(a.x_n2, ly->W_up,   dFF_u, dTmp2, gptr(m, ly->W_up),   NULL, L, D_ff, D);
        rmsnorm_bwd_batch(a.x_mid, ly->gamma2, a.inv2, dTmp2, dTmp1, gptr(m, ly->gamma2), L, D);

        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        if (m->cfg.arch == P3_ROPE_TRANSFORMER)
            rope_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);
        else if (m->cfg.arch == P3_HOUSEHOLDER_DELTA)
            hdelta_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);
        else
            khl_v3_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);

        memcpy(dX, dTmp1, (size_t)L * D * sizeof(f32));
        rmsnorm_bwd_batch(a.x_in, ly->gamma1, a.inv1, dTmp2, dX, gptr(m, ly->gamma1), L, D);
    }

    f32 *demb = gptr(m, m->emb);
    for (int t = 0; t < L; ++t) {
        f32 *de = demb + (size_t)tokens[t] * D;
        const f32 *dx = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) de[i] += dx[i];
    }
    return ce_loss;
}

void p3_adamw_step(P3Model *m, float lr, float weight_decay, float clip_norm) {
    double gnorm2 = 0.0;
    #pragma omp parallel for reduction(+:gnorm2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0.0f;
        gnorm2 += (double)g * (double)g;
    }
    f32 gnorm = (f32)sqrt(gnorm2);
    f32 scale = (clip_norm > 0.0f && gnorm > clip_norm) ? (clip_norm / (gnorm + 1e-8f)) : 1.0f;

    m->adam_step++;
    const f32 b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    f32 bc1 = 1.0f - powf(b1, (f32)m->adam_step);
    f32 bc2 = 1.0f - powf(b2, (f32)m->adam_step);
    f32 inv_bc1 = 1.0f / bc1, inv_bc2 = 1.0f / bc2;

    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0.0f;
        g *= scale;
        f32 mt = b1 * m->m_adam[i] + (1.0f - b1) * g;
        f32 vt = b2 * m->v_adam[i] + (1.0f - b2) * g * g;
        m->m_adam[i] = mt;
        m->v_adam[i] = vt;
        f32 p = m->params[i];
        p -= lr * ((mt * inv_bc1) / (sqrtf(vt * inv_bc2) + eps) + weight_decay * p);
        m->params[i] = p;
    }
}

/* =========================================================================
 *  True Incremental Single-Token Decoding:
 *    - RoPE-Transformer: True KV-Cache O(L * D) per token
 *    - Householder-Delta / KHL-v3: True O(1) persistent recurrent state
 * ========================================================================= */

void p3_decode_state_init(P3DecodeState *st, const P3Model *m, int max_decode_L) {
    memset(st, 0, sizeof(*st));
    st->arch     = m->cfg.arch;
    st->D        = m->cfg.D;
    st->H        = m->cfg.H;
    st->d_head   = m->cfg.D / m->cfg.H;
    st->n_layers = m->cfg.n_layers;
    st->max_L    = max_decode_L;
    st->pos      = 0;

    size_t Lyr = (size_t)st->n_layers, D = (size_t)st->D, H = (size_t)st->H;
    size_t d = (size_t)st->d_head, dd = d * d, C = D / 2;

    if (st->arch == P3_ROPE_TRANSFORMER) {
        size_t kv_n = Lyr * (size_t)max_decode_L * D;
        st->K_cache = (f32 *)calloc(kv_n, sizeof(f32));
        st->V_cache = (f32 *)calloc(kv_n, sizeof(f32));
        st->state_bytes = 2 * kv_n * sizeof(f32);
    } else {
        st->c_state = (f32 *)calloc(Lyr * D, sizeof(f32));
        st->S_state = (f32 *)calloc(Lyr * H * dd, sizeof(f32));
        st->state_bytes = (Lyr * D + Lyr * H * dd) * sizeof(f32);
        if (st->arch == P3_KHL_V3) {
            st->P_state = (f32 *)calloc(Lyr * H * dd, sizeof(f32));
            st->lap_re  = (f32 *)calloc(Lyr * C, sizeof(f32));
            st->lap_im  = (f32 *)calloc(Lyr * C, sizeof(f32));
            st->state_bytes += (Lyr * H * dd + 2 * Lyr * C) * sizeof(f32);
        }
    }
    /* Audit fix: allocate context-length score buffer ONLY for RoPE-Transformer!
     * Householder-Delta and KHL-v3 have strictly O(1) total decoder allocation. */
    size_t score_cap = (st->arch == P3_ROPE_TRANSFORMER) ? (size_t)max_decode_L : 0ULL;
    size_t sc_n = 12 * D + 3 * (size_t)m->cfg.D_ff + 4 * H + score_cap + 2 * dd + 256;
    st->scratch = (f32 *)calloc(sc_n, sizeof(f32));
    st->scratch_bytes = sc_n * sizeof(f32);
    p3_decode_state_reset(st);
}

void p3_decode_state_reset(P3DecodeState *st) {
    st->pos = 0;
    size_t Lyr = (size_t)st->n_layers, D = (size_t)st->D, H = (size_t)st->H;
    size_t d = (size_t)st->d_head, dd = d * d, C = D / 2;
    if (st->arch != P3_ROPE_TRANSFORMER) {
        memset(st->c_state, 0, Lyr * D * sizeof(f32));
        memset(st->S_state, 0, Lyr * H * dd * sizeof(f32));
        if (st->P_state) {
            memset(st->P_state, 0, Lyr * H * dd * sizeof(f32));
            for (size_t l = 0; l < Lyr; ++l)
                for (size_t h = 0; h < H; ++h)
                    for (size_t i = 0; i < d; ++i)
                        st->P_state[(l * H + h) * dd + i * d + i] = 1.0f;
            memset(st->lap_re, 0, Lyr * C * sizeof(f32));
            memset(st->lap_im, 0, Lyr * C * sizeof(f32));
        }
    }
}

void p3_decode_state_free(P3DecodeState *st) {
    free(st->c_state); free(st->S_state); free(st->P_state);
    free(st->lap_re);  free(st->lap_im);
    free(st->K_cache); free(st->V_cache);
    free(st->scratch);
    memset(st, 0, sizeof(*st));
}

void p3_decode_step(const P3Model *m, P3DecodeState *st, int token, f32 *logits_out) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, d = D / H, dd = d * d, C = D / 2;
    int t = st->pos;

    f32 *x     = st->scratch;
    f32 *xn    = x + D;
    f32 *q0    = xn + D;
    f32 *k0    = q0 + D;
    f32 *v     = k0 + D;
    f32 *m_v   = v + D;
    f32 *q     = m_v + D;
    f32 *k     = q + D;
    f32 *o     = k + D;
    f32 *y     = o + D;
    f32 *qt_t  = y + D;
    f32 *kt_t  = qt_t + D;
    f32 *ff_g  = kt_t + D;
    f32 *ff_u  = ff_g + D_ff;
    f32 *ff_h  = ff_u + D_ff;
    f32 *g1    = ff_h + D_ff;
    f32 *g2    = g1 + H;
    f32 *g3    = g2 + H;
    f32 *g4    = g3 + H;
    f32 *scores = g4 + H;

    /* Initialize S_0 = s0 * I on very first token */
    if (t == 0 && st->arch != P3_ROPE_TRANSFORMER) {
        for (int l = 0; l < m->cfg.n_layers; ++l) {
            const P3Layer *ly = &m->layers[l];
            for (int h = 0; h < H; ++h) {
                f32 s0 = ly->scalars[1 + h];
                f32 *Sh = st->S_state + ((size_t)l * H + h) * dd;
                for (int i = 0; i < d; ++i) Sh[i * d + i] = s0;
            }
        }
    }

    memcpy(x, m->emb + (size_t)token * D, (size_t)D * sizeof(f32));

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P3Layer *ly = &m->layers[l];
        f32 inv_r = 0.0f;
        rmsnorm_fwd_batch(x, ly->gamma1, xn, &inv_r, 1, D);

        if (st->arch == P3_ROPE_TRANSFORMER) {
            matvec_decode(ly->Wq, xn, NULL, q, D, D);
            matvec_decode(ly->Wk, xn, NULL, k, D, D);
            matvec_decode(ly->Wv, xn, NULL, v, D, D);
            rope_vec(q, t, H, d, 0);
            rope_vec(k, t, H, d, 0);

            f32 *Kc = st->K_cache + (size_t)l * st->max_L * D;
            f32 *Vc = st->V_cache + (size_t)l * st->max_L * D;
            memcpy(Kc + (size_t)t * D, k, (size_t)D * sizeof(f32));
            memcpy(Vc + (size_t)t * D, v, (size_t)D * sizeof(f32));

            f32 sc_f = 1.0f / sqrtf((f32)d);
            #pragma omp parallel for schedule(static) if(H >= 4 && t >= 128)
            for (int h = 0; h < H; ++h) {
                const f32 *qh = q + h * d;
                f32 *oh = o + h * d;
                f32 *sc_buf = (H >= 4 && t >= 128) ? (f32 *)malloc((size_t)(t + 1) * sizeof(f32)) : scores;
                f32 mx = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    const f32 *kj = Kc + (size_t)j * D + h * d;
                    f32 dot = 0.0f;
                    for (int i = 0; i < d; ++i) dot += qh[i] * kj[i];
                    f32 s = dot * sc_f;
                    sc_buf[j] = s;
                    if (s > mx) mx = s;
                }
                f32 sum = 0.0f;
                for (int j = 0; j <= t; ++j) { sc_buf[j] = expf(sc_buf[j] - mx); sum += sc_buf[j]; }
                f32 inv_s = 1.0f / sum;
                for (int i = 0; i < d; ++i) oh[i] = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    f32 w = sc_buf[j] * inv_s;
                    const f32 *vj = Vc + (size_t)j * D + h * d;
                    for (int i = 0; i < d; ++i) oh[i] += w * vj[i];
                }
                if (H >= 4 && t >= 128) free(sc_buf);
            }
            matvec_decode(ly->Wo, o, NULL, y, D, D);
        } else {
            f32 *cs = st->c_state + (size_t)l * D;
            matvec_decode(ly->W_bind, cs, NULL, m_v, D, D);
            for (int i = 0; i < D; ++i) m_v[i] = tanhf(m_v[i]);
            f32 rho_c = sig_f32(ly->scalars[0]);
            for (int i = 0; i < D; ++i) cs[i] = rho_c * cs[i] + (1.0f - rho_c) * xn[i];

            matvec_decode(ly->Wq, xn, NULL, q0, D, D);
            matvec_decode(ly->Wk, xn, NULL, k0, D, D);
            matvec_decode(ly->Wv, xn, NULL, v,  D, D);

            f32 dummy_n[64];
            bind_norm_fwd(q0, m_v, qt_t, q, dummy_n, D, H, d);
            bind_norm_fwd(k0, m_v, kt_t, k, dummy_n, D, H, d);

            matvec_decode(ly->W_g1, xn, ly->b_g1, g1, H, D);
            matvec_decode(ly->W_g2, xn, ly->b_g2, g2, H, D);

            if (st->arch == P3_HOUSEHOLDER_DELTA) {
                #pragma omp parallel for schedule(static) if(H >= 4 && d >= 16)
                for (int h = 0; h < H; ++h) {
                    f32 bt = 2.0f * sig_f32(g1[h]), lt = sig_f32(g2[h]);
                    f32 *Sh = st->S_state + ((size_t)l * H + h) * dd;
                    const f32 *kh = k + h * d, *qh = q + h * d, *vh = v + h * d;
                    f32 *oh = o + h * d;
                    for (int i = 0; i < d; ++i) {
                        f32 *row = Sh + i * d;
                        f32 pa = 0.0f;
                        for (int j = 0; j < d; ++j) pa += row[j] * kh[j];
                        f32 bei = bt * (vh[i] - lt * pa);
                        f32 oa = 0.0f;
                        for (int j = 0; j < d; ++j) {
                            f32 sv = lt * row[j] + bei * kh[j];
                            row[j] = sv;
                            oa += sv * qh[j];
                        }
                        oh[i] = oa;
                    }
                }
            } else {
                /* P3_KHL_V3 */
                matvec_decode(ly->W_g3, xn, ly->b_g3, g3, H, D);
                matvec_decode(ly->W_g4, xn, ly->b_g4, g4, H, D);

                #pragma omp parallel for schedule(static) if(H >= 4 && d >= 16)
                for (int h = 0; h < H; ++h) {
                    f32 lt = sig_f32(g1[h]), wt = sig_f32(g2[h]);
                    f32 gt = sig_f32(g3[h]), tt = 2.0f * sig_f32(g4[h]);
                    f32 *Sh = st->S_state + ((size_t)l * H + h) * dd;
                    f32 *Ph = st->P_state + ((size_t)l * H + h) * dd;
                    const f32 *kh = k + h * d, *qh = q + h * d, *vh = v + h * d;
                    f32 *oh = o + h * d;

                    f32 u_loc[64], p_loc[64], qs_loc[64], z_loc[64];
                    f32 alpha = 0.0f;
                    for (int i = 0; i < d; ++i) {
                        f32 *pr = Ph + i * d, *sr = Sh + i * d;
                        f32 ua = 0.0f, pa = 0.0f;
                        for (int j = 0; j < d; ++j) {
                            f32 ptv = lt * pr[j] + (i == j ? (1.0f - lt) : 0.0f);
                            pr[j] = ptv;
                            ua += ptv * kh[j];
                            pa += sr[j] * kh[j];
                        }
                        u_loc[i] = ua; p_loc[i] = pa; alpha += kh[i] * ua;
                    }
                    f32 et = wt / (1.0f + wt * alpha);
                    for (int i = 0; i < d; ++i) {
                        f32 e_et = (vh[i] - gt * p_loc[i]) * et;
                        f32 u_et = u_loc[i] * et;
                        f32 *sr = Sh + i * d, *pr = Ph + i * d;
                        f32 qsa = 0.0f, za = 0.0f;
                        for (int j = 0; j < d; ++j) {
                            f32 smv = gt * sr[j] + e_et * u_loc[j];
                            f32 pmv = pr[j] - u_et * u_loc[j];
                            sr[j] = smv; pr[j] = pmv;
                            qsa += smv * kh[j]; za += pmv * kh[j];
                        }
                        qs_loc[i] = qsa; z_loc[i] = za;
                    }
                    f32 zeta = 0.0f;
                    for (int i = 0; i < d; ++i) zeta += kh[i] * z_loc[i];
                    f32 t2z = tt * tt * zeta;
                    for (int i = 0; i < d; ++i) {
                        f32 *sr = Sh + i * d, *pr = Ph + i * d;
                        f32 oa = 0.0f;
                        for (int j = 0; j < d; ++j) {
                            f32 scv = sr[j] - tt * qs_loc[i] * kh[j];
                            f32 pcv = pr[j] - tt * (z_loc[i] * kh[j] + kh[i] * z_loc[j])
                                            + t2z * kh[i] * kh[j];
                            sr[j] = scv; pr[j] = pcv;
                            oa += scv * qh[j];
                        }
                        oh[i] = oa;
                    }
                    /* Float32 symmetry hygiene */
                    for (int i = 0; i < d; ++i) {
                        for (int j = i + 1; j < d; ++j) {
                            f32 avg = 0.5f * (Ph[i * d + j] + Ph[j * d + i]);
                            Ph[i * d + j] = avg; Ph[j * d + i] = avg;
                        }
                    }
                }
                /* Laplace context */
                const f32 *la = ly->scalars + 1 + H, *lw = la + C, *lm = lw + C;
                f32 *lr = st->lap_re + (size_t)l * C, *li = st->lap_im + (size_t)l * C;
                for (int ci = 0; ci < C; ++ci) {
                    f32 r = expf(-(softplus_f32(la[ci]) + 1e-4f));
                    f32 ar = r * cosf(lw[ci]), ai = r * sinf(lw[ci]), bs = 1.0f - r;
                    f32 nr = ar * lr[ci] - ai * li[ci] + bs * xn[2 * ci];
                    f32 ni = ai * lr[ci] + ar * li[ci] + bs * xn[2 * ci + 1];
                    lr[ci] = nr; li[ci] = ni;
                    o[2 * ci]     += lm[ci] * nr;
                    o[2 * ci + 1] += lm[ci] * ni;
                }
            }
            matvec_decode(ly->Wo, o, NULL, y, D, D);
        }

        for (int i = 0; i < D; ++i) x[i] += y[i];
        rmsnorm_fwd_batch(x, ly->gamma2, xn, &inv_r, 1, D);
        matvec_decode(ly->W_gate, xn, NULL, ff_g, D_ff, D);
        matvec_decode(ly->W_up,   xn, NULL, ff_u, D_ff, D);
        for (int i = 0; i < D_ff; ++i) ff_h[i] = silu_f32(ff_g[i]) * ff_u[i];
        matvec_decode(ly->W_down, ff_h, NULL, y, D, D_ff);
        for (int i = 0; i < D; ++i) x[i] += y[i];
    }

    f32 inv_f = 0.0f;
    rmsnorm_fwd_batch(x, m->gamma_final, xn, &inv_f, 1, D);
    matvec_decode(m->W_head, xn, m->b_head, logits_out, m->cfg.V, D);
    st->pos++;
}
