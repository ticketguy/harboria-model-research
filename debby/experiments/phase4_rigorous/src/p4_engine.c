#include "p4_engine.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

const char *p4_arch_name(P4Arch arch) {
    switch (arch) {
        case P4_ROPE_TRANSFORMER:  return "RoPE-Transformer";
        case P4_HOUSEHOLDER_DELTA: return "Householder-Delta";
        case P4_KHL_V3:            return "KHL-v3 (HPH^T)";
        default:                   return "Unknown";
    }
}

/* ---------- Deterministic PRNG ---------- */

static uint64_t p4_xorshift(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static f32 p4_randn(uint64_t *rng) {
    double u1 = (double)(p4_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(p4_xorshift(rng) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return (f32)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

static void p4_init_mat(f32 *W, size_t n, uint64_t *rng, f32 scale) {
    for (size_t i = 0; i < n; ++i) W[i] = p4_randn(rng) * scale;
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

/* ---------- High-Speed 4-Token Blocked Float32 GEMM (AVX-512 + OpenMP, Shared Equally) ---------- */

/* Y[T x M] = X[T x K] * W[M x K]^T + b[M] */
static void gemm_nt_fwd(const f32 *P4_RESTRICT X, const f32 *P4_RESTRICT W,
                        const f32 *P4_RESTRICT b, f32 *P4_RESTRICT Y,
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

/* 4-Token Blocked Accumulate: dX[T x K] += dY[T x M] * W[M x K], dW[M x K] += dY^T * X, db[M] += sum_t dY */
static void gemm_nt_bwd(const f32 *P4_RESTRICT X, const f32 *P4_RESTRICT W,
                        const f32 *P4_RESTRICT dY, f32 *P4_RESTRICT dX,
                        f32 *P4_RESTRICT dW, f32 *P4_RESTRICT db,
                        int T, int M, int K) {
    int use_omp = ((size_t)T * (size_t)M * (size_t)K >= 65536ULL);
    /* 1. dW & db (parallel over m, 4-token blocked to cut dw_row traffic 4x) */
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int m = 0; m < M; ++m) {
        f32 *dw_row = dW + (size_t)m * K;
        f32 bs = 0.0f;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            f32 g0 = dY[(size_t)(t + 0) * M + m];
            f32 g1 = dY[(size_t)(t + 1) * M + m];
            f32 g2 = dY[(size_t)(t + 2) * M + m];
            f32 g3 = dY[(size_t)(t + 3) * M + m];
            bs += g0 + g1 + g2 + g3;
            const f32 *x0 = X + (size_t)(t + 0) * K;
            const f32 *x1 = X + (size_t)(t + 1) * K;
            const f32 *x2 = X + (size_t)(t + 2) * K;
            const f32 *x3 = X + (size_t)(t + 3) * K;
            for (int k = 0; k < K; ++k) {
                dw_row[k] += g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
            }
        }
        for (; t < T; ++t) {
            f32 g = dY[(size_t)t * M + m];
            bs += g;
            const f32 *xt = X + (size_t)t * K;
            for (int k = 0; k < K; ++k) dw_row[k] += g * xt[k];
        }
        if (db) db[m] += bs;
    }
    /* 2. dX (parallel over 4-token blocks to reuse W row 4x!) */
    int n_blk = (T + 3) / 4;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int blk = 0; blk < n_blk; ++blk) {
        int t0 = blk * 4;
        if (t0 + 3 < T) {
            f32 *dx0 = dX + (size_t)(t0 + 0) * K;
            f32 *dx1 = dX + (size_t)(t0 + 1) * K;
            f32 *dx2 = dX + (size_t)(t0 + 2) * K;
            f32 *dx3 = dX + (size_t)(t0 + 3) * K;
            const f32 *dy0 = dY + (size_t)(t0 + 0) * M;
            const f32 *dy1 = dY + (size_t)(t0 + 1) * M;
            const f32 *dy2 = dY + (size_t)(t0 + 2) * M;
            const f32 *dy3 = dY + (size_t)(t0 + 3) * M;
            for (int m = 0; m < M; ++m) {
                f32 g0 = dy0[m], g1 = dy1[m], g2 = dy2[m], g3 = dy3[m];
                const f32 *w_row = W + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    f32 wk = w_row[k];
                    dx0[k] += g0 * wk;
                    dx1[k] += g1 * wk;
                    dx2[k] += g2 * wk;
                    dx3[k] += g3 * wk;
                }
            }
        } else {
            for (int t = t0; t < T; ++t) {
                f32 *dxt = dX + (size_t)t * K;
                const f32 *dyt = dY + (size_t)t * M;
                for (int m = 0; m < M; ++m) {
                    f32 g = dyt[m];
                    const f32 *w_row = W + (size_t)m * K;
                    for (int k = 0; k < K; ++k) dxt[k] += g * w_row[k];
                }
            }
        }
    }
}

static void rmsnorm_fwd_batch(const f32 *P4_RESTRICT X, const f32 *P4_RESTRICT g,
                              f32 *P4_RESTRICT Y, f32 *P4_RESTRICT inv_rms, int L, int D) {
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

static void rmsnorm_bwd_batch(const f32 *P4_RESTRICT X, const f32 *P4_RESTRICT g,
                              const f32 *P4_RESTRICT inv_rms, const f32 *P4_RESTRICT dY,
                              f32 *P4_RESTRICT dX, f32 *P4_RESTRICT dg, int L, int D) {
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

/* ---------- Parameter Counting & Workspace Layout ---------- */

static size_t layer_param_count(P4Config cfg) {
    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    size_t common = 2 * D + 4 * D * D + 3 * D_ff * D;
    if (cfg.arch == P4_ROPE_TRANSFORMER) return common;
    if (cfg.arch == P4_HOUSEHOLDER_DELTA) {
        return common + D * D + 2 * H * D + 2 * H + (1 + H);
    }
    return common + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C);
}

size_t p4_count_params(P4Config cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D;
    return V * D + (size_t)cfg.n_layers * layer_param_count(cfg) + D + V * D + V;
}

static size_t seq_layer_ws_floats(P4Config cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2;
    if (cfg.arch == P4_ROPE_TRANSFORMER) {
        /* Q_h[H*L*d], K_h[H*L*d], V_h[H*L*d], O_raw[L*D], tmp[L*D], attn[H*L*L] */
        return 5 * (size_t)L * D + H * (size_t)L * (size_t)L + 64;
    }
    if (cfg.arch == P4_HOUSEHOLDER_DELTA) {
        return (11 * (size_t)L + 1) * D + 4 * (size_t)L * H + ((size_t)L + 1) * H * dd + 64;
    }
    return (15 * (size_t)L + 1) * D + 9 * (size_t)L * H +
           (5 * (size_t)L + 2) * H * dd + 2 * ((size_t)L + 1) * C + 64;
}

void p4_model_init(P4Model *m, P4Config cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    m->n_params = p4_count_params(cfg);
    m->has_optimizer = alloc_train;
    m->has_train_bufs = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads  = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
    }
    m->layers = (P4Layer *)calloc((size_t)cfg.n_layers, sizeof(P4Layer));

    /* Precompute exact RoPE cos/sin lookup table once */
    int d_head = cfg.D / cfg.H;
    int half_d = d_head / 2;
    m->rope_cos = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    m->rope_sin = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    for (int p = 0; p < half_d; ++p) {
        double freq = pow(10000.0, -2.0 * (double)p / (double)d_head);
        for (int t = 0; t < cfg.max_L; ++t) {
            double theta = (double)t * freq;
            m->rope_cos[(size_t)t * half_d + p] = (f32)cos(theta);
            m->rope_sin[(size_t)t * half_d + p] = (f32)sin(theta);
        }
    }

    size_t D = (size_t)cfg.D, D_ff = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2, V = (size_t)cfg.V;
    f32 *p = m->params;
    m->emb = p; p += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P4Layer *ly = &m->layers[l];
        ly->gamma1 = p; p += D;
        ly->gamma2 = p; p += D;
        ly->Wq = p; p += D * D;
        ly->Wk = p; p += D * D;
        ly->Wv = p; p += D * D;
        ly->Wo = p; p += D * D;
        if (cfg.arch == P4_HOUSEHOLDER_DELTA) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D;
            ly->b_g1    = p; p += H;
            ly->W_g2    = p; p += H * D;
            ly->b_g2    = p; p += H;
            ly->scalars = p; p += (1 + H);
        } else if (cfg.arch == P4_KHL_V3) {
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

    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d   = 1.0f / sqrtf((f32)D);
    f32 s_ff  = 1.0f / sqrtf((f32)D_ff);
    f32 s_res = s_d / sqrtf(2.0f * (f32)cfg.n_layers);
    f32 s_ffr = s_ff / sqrtf(2.0f * (f32)cfg.n_layers);

    p4_init_mat(m->emb, V * D, &rng, 0.25f);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P4Layer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) { ly->gamma1[i] = 1.0f; ly->gamma2[i] = 1.0f; }
        p4_init_mat(ly->Wq, D * D, &rng, s_d);
        p4_init_mat(ly->Wk, D * D, &rng, s_d);
        p4_init_mat(ly->Wv, D * D, &rng, s_d);
        p4_init_mat(ly->Wo, D * D, &rng, s_res);

        if (cfg.arch == P4_HOUSEHOLDER_DELTA) {
            p4_init_mat(ly->W_bind, D * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g1, H * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g2, H * D, &rng, s_d * 0.5f);
            for (size_t h = 0; h < H; ++h) { ly->b_g1[h] = 0.0f; ly->b_g2[h] = 3.0f; }
            ly->scalars[0] = 0.0f;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = 0.2f;
        } else if (cfg.arch == P4_KHL_V3) {
            p4_init_mat(ly->W_bind, D * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g1, H * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g2, H * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g3, H * D, &rng, s_d * 0.5f);
            p4_init_mat(ly->W_g4, H * D, &rng, s_d * 0.5f);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = 2.5f;
                ly->b_g2[h] = 0.0f;
                ly->b_g3[h] = 3.0f;
                ly->b_g4[h] = 0.0f;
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
        p4_init_mat(ly->W_gate, D_ff * D, &rng, s_d);
        p4_init_mat(ly->W_up,   D_ff * D, &rng, s_d);
        p4_init_mat(ly->W_down, D * D_ff, &rng, s_ffr);
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = 1.0f;
    p4_init_mat(m->W_head, V * D, &rng, s_d * 0.5f);

    if (alloc_train) {
        size_t L = (size_t)cfg.max_L;
        size_t per_l_act = 5 * L * D + 2 * L + 3 * L * D_ff;
        size_t act_cap   = (size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64;
        m->act_buf = (f32 *)calloc(act_cap, sizeof(f32));

        size_t per_l_seq = seq_layer_ws_floats(cfg, cfg.max_L);
        m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_seq, sizeof(f32));

        size_t dd = (D / H) * (D / H);
        /* Plenty of headroom for RoPE contiguous head buffers + KHL/HDelta scratch (zero mallocs!) */
        size_t g_cap = 14 * L * D + 4 * L * D_ff + L * V + 6 * H * dd + H * L + 16 * D + 8 * H + 4 * L + 1024;
        m->grad_buf = (f32 *)calloc(g_cap, sizeof(f32));
    }
}

void p4_model_free(P4Model *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam);
    free(m->layers); free(m->rope_cos); free(m->rope_sin);
    free(m->act_buf); free(m->seq_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p4_model_zero_grad(P4Model *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P4Model *m, const f32 *ptr) {
    return m->grads + (ptr - m->params);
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

/* =========================================================================
 *  OPTIMIZED RoPE CAUSAL ATTENTION:
 *  - Precomputed cos/sin tables (zero powf/cosf/sinf per token)
 *  - Contiguous head-first [H, L, d] layout (L1-resident AVX-512 FMA)
 *  - 4-way unrolled dot products & zero dynamic allocations in backward
 * ========================================================================= */

static void rope_seq_fwd(const P4Model *mod, const P4Layer *ly, const f32 *X, f32 *Y,
                         int L, int D, int H, f32 *ws) {
    int d = D / H, half_d = d / 2;
    f32 scale = 1.0f / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos;
    const f32 *rsin = mod->rope_sin;

    f32 *Q_h   = ws;
    f32 *K_h   = Q_h + (size_t)L * D;
    f32 *V_h   = K_h + (size_t)L * D;
    f32 *O_raw = V_h + (size_t)L * D;
    f32 *tmp   = O_raw + (size_t)L * D;
    f32 *attn  = tmp + (size_t)L * D;

    /* Project Q -> tmp, fuse RoPE + pack into contiguous Q_h[H, L, d] */
    gemm_nt_fwd(X, ly->Wq, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *qh_base = Q_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = qh_base + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d;
            const f32 *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p]     = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }

    /* Project K -> tmp, fuse RoPE + pack into contiguous K_h[H, L, d] */
    gemm_nt_fwd(X, ly->Wk, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *kh_base = K_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = kh_base + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d;
            const f32 *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p]     = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }

    /* Project V -> tmp, pack into contiguous V_h[H, L, d] */
    gemm_nt_fwd(X, ly->Wv, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *vh_base = V_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            memcpy(vh_base + (size_t)t * d, tmp + (size_t)t * D + h * d, (size_t)d * sizeof(f32));
        }
    }

    /* Head-parallel contiguous L1-hot causal attention! */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qh_base = Q_h + (size_t)h * L * d;
        const f32 *kh_base = K_h + (size_t)h * L * d;
        const f32 *vh_base = V_h + (size_t)h * L * d;
        f32 *ah = attn + (size_t)h * L * L;
        f32 o_loc[64];

        for (int t = 0; t < L; ++t) {
            const f32 *qt = qh_base + (size_t)t * d;
            f32 *row = ah + (size_t)t * L;
            f32 mx = -1e30f;
            int j = 0;
            for (; j + 3 <= t; j += 4) {
                const f32 *k0 = kh_base + (size_t)(j + 0) * d;
                const f32 *k1 = kh_base + (size_t)(j + 1) * d;
                const f32 *k2 = kh_base + (size_t)(j + 2) * d;
                const f32 *k3 = kh_base + (size_t)(j + 3) * d;
                f32 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int i = 0; i < d; ++i) {
                    f32 qv = qt[i];
                    s0 += qv * k0[i]; s1 += qv * k1[i];
                    s2 += qv * k2[i]; s3 += qv * k3[i];
                }
                s0 *= scale; s1 *= scale; s2 *= scale; s3 *= scale;
                row[j + 0] = s0; row[j + 1] = s1; row[j + 2] = s2; row[j + 3] = s3;
                if (s0 > mx) mx = s0;
                if (s1 > mx) mx = s1;
                if (s2 > mx) mx = s2;
                if (s3 > mx) mx = s3;
            }
            for (; j <= t; ++j) {
                const f32 *kj = kh_base + (size_t)j * d;
                f32 dot = 0.0f;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                f32 sc = dot * scale;
                row[j] = sc;
                if (sc > mx) mx = sc;
            }
            f32 sum = 0.0f;
            for (j = 0; j <= t; ++j) { f32 e = expf(row[j] - mx); row[j] = e; sum += e; }
            f32 inv_s = 1.0f / sum;
            for (int i = 0; i < d; ++i) o_loc[i] = 0.0f;
            for (j = 0; j <= t; ++j) {
                f32 w = row[j] * inv_s;
                row[j] = w;
                const f32 *vj = vh_base + (size_t)j * d;
                for (int i = 0; i < d; ++i) o_loc[i] += w * vj[i];
            }
            memcpy(O_raw + (size_t)t * D + h * d, o_loc, (size_t)d * sizeof(f32));
        }
    }
    gemm_nt_fwd(O_raw, ly->Wo, NULL, Y, L, D, D);
}

static void rope_seq_bwd(const P4Model *mod, const P4Layer *ly, const f32 *X,
                         const f32 *dY, f32 *dX, int L, int D, int H,
                         const f32 *ws, f32 *gbuf) {
    int d = D / H, half_d = d / 2;
    f32 scale = 1.0f / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos;
    const f32 *rsin = mod->rope_sin;

    const f32 *Q_h   = ws;
    const f32 *K_h   = Q_h + (size_t)L * D;
    const f32 *V_h   = K_h + (size_t)L * D;
    const f32 *O_raw = V_h + (size_t)L * D;
    const f32 *attn  = O_raw + (size_t)2 * L * D;

    f32 *dO_raw  = gbuf;
    f32 *dQ_raw  = dO_raw + (size_t)L * D;
    f32 *dK_raw  = dQ_raw + (size_t)L * D;
    f32 *dV_raw  = dK_raw + (size_t)L * D;
    f32 *dK_h    = dV_raw + (size_t)L * D;
    f32 *dV_h    = dK_h   + (size_t)L * D;
    f32 *dalpha_all = dV_h + (size_t)L * D; /* [H * L] — zero mallocs! */

    memset(dO_raw, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(O_raw, ly->Wo, dY, dO_raw, gptr(mod, ly->Wo), NULL, L, D, D);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qh_base = Q_h + (size_t)h * L * d;
        const f32 *kh_base = K_h + (size_t)h * L * d;
        const f32 *vh_base = V_h + (size_t)h * L * d;
        const f32 *ah      = attn + (size_t)h * L * L;
        f32 *dkh_base      = dK_h + (size_t)h * L * d;
        f32 *dvh_base      = dV_h + (size_t)h * L * d;
        f32 *dalpha        = dalpha_all + (size_t)h * L;

        memset(dkh_base, 0, (size_t)L * d * sizeof(f32));
        memset(dvh_base, 0, (size_t)L * d * sizeof(f32));
        f32 dq_loc[64];

        for (int t = 0; t < L; ++t) {
            const f32 *row = ah + (size_t)t * L;
            const f32 *dot_o = dO_raw + (size_t)t * D + h * d;
            f32 sum_ad = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const f32 *vj = vh_base + (size_t)j * d;
                f32 *dvj      = dvh_base + (size_t)j * d;
                f32 da = 0.0f, w = row[j];
                for (int i = 0; i < d; ++i) { da += dot_o[i] * vj[i]; dvj[i] += w * dot_o[i]; }
                dalpha[j] = da;
                sum_ad += w * da;
            }
            const f32 *qt = qh_base + (size_t)t * d;
            for (int i = 0; i < d; ++i) dq_loc[i] = 0.0f;
            for (int j = 0; j <= t; ++j) {
                f32 ds = row[j] * (dalpha[j] - sum_ad) * scale;
                const f32 *kj = kh_base + (size_t)j * d;
                f32 *dkj      = dkh_base + (size_t)j * d;
                for (int i = 0; i < d; ++i) { dq_loc[i] += ds * kj[i]; dkj[i] += ds * qt[i]; }
            }
            /* Inverse RoPE + unpack dQ_loc directly into dQ_raw[t, h*d..] */
            const f32 *ct = rcos + (size_t)t * half_d;
            const f32 *st = rsin + (size_t)t * half_d;
            f32 *dq_dst = dQ_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dq_loc[2 * p], x1 = dq_loc[2 * p + 1];
                dq_dst[2 * p]     =  ct[p] * x0 + st[p] * x1;
                dq_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
        }
        /* Inverse RoPE + unpack dK_h and copy dV_h back into [L, D] */
        for (int t = 0; t < L; ++t) {
            const f32 *ct = rcos + (size_t)t * half_d;
            const f32 *st = rsin + (size_t)t * half_d;
            const f32 *dk_src = dkh_base + (size_t)t * d;
            f32 *dk_dst       = dK_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dk_src[2 * p], x1 = dk_src[2 * p + 1];
                dk_dst[2 * p]     =  ct[p] * x0 + st[p] * x1;
                dk_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
            memcpy(dV_raw + (size_t)t * D + h * d, dvh_base + (size_t)t * d, (size_t)d * sizeof(f32));
        }
    }

    gemm_nt_bwd(X, ly->Wq, dQ_raw, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dK_raw, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dV_raw, dX, gptr(mod, ly->Wv), NULL, L, D, D);
}

/* ---------- Householder-Delta Batched-Projection + Head-Parallel Recurrence ---------- */

static void hdelta_seq_fwd(const P4Layer *ly, const f32 *X, f32 *Y, int L,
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

    gemm_nt_fwd(c, ly->W_bind, NULL, m,  L, D, D);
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

static void hdelta_seq_bwd(const P4Model *mod, const P4Layer *ly, const f32 *X,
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
        f32 dp_v[64], e_v[64];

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
    }

    f32 tmp_dvt[1024], dm_t[1024];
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

    gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    gemm_nt_bwd(X, ly->W_g1, draw_b, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    gemm_nt_bwd(X, ly->W_g2, draw_l, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);

    f32 rho_c = sig_f32(ly->scalars[0]);
    f32 drho_c = 0.0f;
    f32 dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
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
}

/* ---------- KHL-v3 Batched-Projection + Head-Parallel Congruence-Consistent H*P*H^T ---------- */

static void khl_v3_seq_fwd(const P4Layer *ly, const f32 *X, f32 *Y, int L,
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

static void khl_v3_seq_bwd(const P4Model *mod, const P4Layer *ly, const f32 *X,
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
    f32 *dSP_all = draw_t + (size_t)L * H;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);

    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H;
    const f32 *lap_w     = lap_a_raw + C;
    const f32 *lap_mix   = lap_w + C;
    f32 *dlap_a = dsc + 1 + H;
    f32 *dlap_w = dlap_a + C;
    f32 *dlap_m = dlap_w + C;

    /* Parallel Laplace bank backward */
    for (int ci = 0; ci < C; ++ci) {
        f32 sp = softplus_f32(lap_a_raw[ci]);
        f32 r = expf(-(sp + 1e-4f));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]);
        f32 a_re = r * cw, a_im = r * sw, b_sc = 1.0f - r;
        f32 dhr = 0.0f, dhi = 0.0f, da_re = 0.0f, da_im = 0.0f, db_sc = 0.0f, dmix = 0.0f;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D;
            const f32 *xt = X + (size_t)t * D;
            f32 *dxt      = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci],       li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci];
            f32 gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p;
            da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci]     += gr * b_sc;
            dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi;
            dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    /* Head-parallel KHL-v3 backward (zero mallocs!) */
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dS   = dSP_all + (size_t)(2 * h + 0) * dd;
        f32 *dP   = dSP_all + (size_t)(2 * h + 1) * dd;
        memset(dS, 0, (size_t)dd * sizeof(f32));
        memset(dP, 0, (size_t)dd * sizeof(f32));

        f32 dS_mid_loc[1024], dP_mid_loc[1024]; /* up to d=32 */
        f32 dqS[64], dz[64], du[64], dp_v[64], e_v[64], dP_kt[64];

        for (int t = L - 1; t >= 0; --t) {
            f32 lt = lam[(size_t)t * H + h];
            f32 wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h];
            f32 tt = tau[(size_t)t * H + h];
            f32 et = eta_sc[(size_t)t * H + h];
            f32 sd = s_den[(size_t)t * H + h];
            f32 zt_sc = zeta_sv[(size_t)t * H + h];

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
            const f32 *zv  = z_vec + (size_t)t * D + h * d;
            const f32 *otg = do_t + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d;
            f32 *dkt = dk + (size_t)t * D + h * d;
            f32 *dvt = dv + (size_t)t * D + h * d;

            for (int j = 0; j < d; ++j) dqt[j] = 0.0f;
            for (int i = 0; i < d; ++i) {
                f32 gi = otg[i];
                const f32 *sc_r = Sc + i * d;
                f32 *ds_r = dS + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }

            /* Step 3 backward: S_t = Sm - tt * qS k^T; P_t = Pm - tt*(z k^T + k z^T) + tt^2 * zeta * k k^T */
            f32 dtau = 0.0f, dzeta = 0.0f;
            for (int i = 0; i < d; ++i) { dqS[i] = 0.0f; dz[i] = 0.0f; dkt[i] = 0.0f; dP_kt[i] = 0.0f; }

            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d;
                const f32 *dp_r = dP + i * d;
                f32 acc_s = 0.0f, acc_p1 = 0.0f;
                for (int j = 0; j < d; ++j) {
                    acc_s  += ds_r[j] * kt[j];
                    acc_p1 += dp_r[j] * kt[j];
                }
                dqS[i] = -tt * acc_s;
                dtau  -= qst[i] * acc_s;
                dP_kt[i] = acc_p1;
            }
            f32 kt_dP_kt = 0.0f;
            for (int i = 0; i < d; ++i) kt_dP_kt += kt[i] * dP_kt[i];
            f32 kt_dP_z = 0.0f, z_dP_kt = 0.0f;
            for (int i = 0; i < d; ++i) {
                z_dP_kt += zv[i] * dP_kt[i];
                f32 col_dp_kt = 0.0f;
                for (int r = 0; r < d; ++r) col_dp_kt += dP[r * d + i] * kt[r];
                dz[i] = -tt * (dP_kt[i] + col_dp_kt);
                kt_dP_z += col_dp_kt * zv[i];
            }
            dtau += -(z_dP_kt + kt_dP_z) + 2.0f * tt * zt_sc * kt_dP_kt;
            dzeta = tt * tt * kt_dP_kt;
            draw_t[(size_t)t * H + h] = dtau * tt * (1.0f - 0.5f * tt);

            /* Clean symmetric dkt contribution from P_t = Pm - tt*(z k^T + k z^T) + tt^2*zeta*k k^T */
            for (int j = 0; j < d; ++j) dkt[j] = 0.0f;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d;
                const f32 *dp_r = dP + i * d;
                f32 qsi = qst[i], zi = zv[i], ki = kt[i];
                for (int j = 0; j < d; ++j) {
                    dkt[j] += -tt * qsi * ds_r[j];
                    f32 dp_ij = dp_r[j];
                    dkt[j] += (-tt * zi + tt * tt * zt_sc * ki) * dp_ij;
                    dkt[i] += (-tt * zv[j] + tt * tt * zt_sc * kt[j]) * dp_ij;
                }
            }
            /* Backprop zeta = k^T z */
            for (int i = 0; i < d; ++i) {
                dkt[i] += dzeta * zv[i];
                dz[i]  += dzeta * kt[i];
            }

            /* Backprop qS = Sm k, z = Pm k -> dS_mid, dP_mid, dkt */
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 *dsm_r = dS_mid_loc + i * d;
                f32 *dpm_r = dP_mid_loc + i * d;
                f32 dqsi = dqS[i], dzi = dz[i];
                for (int j = 0; j < d; ++j) {
                    dsm_r[j] = ds_r[j] + dqsi * kt[j];
                    dpm_r[j] = dp_r[j] + dzi * kt[j];
                    dkt[j]  += dqsi * sm_r[j] + dzi * pm_r[j];
                }
            }

            /* Step 2 backward: Sm = gt*Sp + et*e*u^T; Pm = Pt - et*u*u^T */
            f32 deta = 0.0f, dgam = 0.0f;
            for (int i = 0; i < d; ++i) { du[i] = 0.0f; dp_v[i] = 0.0f; e_v[i] = vt[i] - gt * pt[i]; }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d;
                const f32 *dpm_r = dP_mid_loc + i * d;
                const f32 *sp_r  = Sp + i * d;
                f32 acc_su = 0.0f, acc_pu = 0.0f;
                for (int j = 0; j < d; ++j) {
                    acc_su += dsm_r[j] * ut[j];
                    acc_pu += dpm_r[j] * ut[j];
                    dgam   += dsm_r[j] * sp_r[j];
                }
                deta    += e_v[i] * acc_su - ut[i] * acc_pu;
                dvt[i]   = et * acc_su;
                dp_v[i]  = -gt * et * acc_su;
                dgam    -= pt[i] * et * acc_su;
                du[i]   -= et * acc_pu;
            }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d;
                const f32 *dpm_r = dP_mid_loc + i * d;
                f32 e_et = et * e_v[i], u_et = et * ut[i];
                for (int j = 0; j < d; ++j) {
                    du[j] += e_et * dsm_r[j] - u_et * dpm_r[j];
                }
            }
            draw_g[(size_t)t * H + h] = dgam * gt * (1.0f - gt);

            /* Step 1 backward: et = wt / (1 + wt*alpha), u = Pt*k, p = Sp*k, alpha = k^T u */
            f32 dw_val = deta / (sd * sd);
            f32 dalpha = -deta * et * et;
            draw_w[(size_t)t * H + h] = dw_val * wt * (1.0f - wt);
            for (int i = 0; i < d; ++i) {
                dkt[i] += dalpha * ut[i];
                du[i]  += dalpha * kt[i];
            }

            f32 dlam_val = 0.0f;
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d;
                const f32 *dpm_r = dP_mid_loc + i * d;
                const f32 *sp_r  = Sp + i * d;
                const f32 *pp_r  = Pp + i * d;
                const f32 *pt_r  = Pt + i * d;
                f32 *ds_r = dS + i * d;
                f32 *dp_r = dP + i * d;
                f32 dpi = dp_v[i], dui = du[i];
                for (int j = 0; j < d; ++j) {
                    dkt[j] += dpi * sp_r[j] + dui * pt_r[j];
                    f32 dpt_ij = dpm_r[j] + dui * kt[j];
                    dlam_val += dpt_ij * (pp_r[j] - (i == j ? 1.0f : 0.0f));
                    ds_r[j] = gt * dsm_r[j] + dpi * kt[j];
                    dp_r[j] = lt * dpt_ij;
                }
            }
            draw_l[(size_t)t * H + h] = dlam_val * lt * (1.0f - lt);
        }
        f32 tr = 0.0f;
        for (int i = 0; i < d; ++i) tr += dS[i * d + i];
        dsc[1 + h] += tr;
    }

    f32 tmp_dvt[1024], dm_t[1024];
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
    f32 dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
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
}

/* ---------- Full Model Forward / Backward / AdamW ---------- */

typedef struct {
    f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2, *ff_g, *ff_u, *ff_h;
} P4Acts;

static P4Acts get_acts(P4Model *m, int l, int L) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff;
    size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    f32 *p = m->act_buf + (size_t)l * per_l;
    P4Acts a;
    a.x_in    = p; p += (size_t)L * D;
    a.x_n1    = p; p += (size_t)L * D;
    a.inv1    = p; p += (size_t)L;
    a.seq_out = p; p += (size_t)L * D;
    a.x_mid   = p; p += (size_t)L * D;
    a.x_n2    = p; p += (size_t)L * D;
    a.inv2    = p; p += (size_t)L;
    a.ff_g    = p; p += (size_t)L * D_ff;
    a.ff_u    = p; p += (size_t)L * D_ff;
    a.ff_h    = p;
    return a;
}

double p4_forward(P4Model *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    P4Acts a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t) {
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));
    }

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P4Layer *ly = &m->layers[l];
        P4Acts a = get_acts(m, l, L);
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in
                                                 : (m->act_buf + (size_t)m->cfg.n_layers * per_l_act);

        rmsnorm_fwd_batch(a.x_in, ly->gamma1, a.x_n1, a.inv1, L, D);
        if (m->cfg.arch == P4_ROPE_TRANSFORMER)
            rope_seq_fwd(m, ly, a.x_n1, a.seq_out, L, D, H, sws);
        else if (m->cfg.arch == P4_HOUSEHOLDER_DELTA)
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

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn    = x_final + (size_t)L * D;
    f32 *inv_f   = x_fn + (size_t)L * D;
    f32 *logits  = inv_f + (size_t)L;

    rmsnorm_fwd_batch(x_final, m->gamma_final, x_fn, inv_f, L, D);
    gemm_nt_fwd(x_fn, m->W_head, m->b_head, logits, L, V, D);
    if (logits_out) memcpy(logits_out, logits, (size_t)L * V * sizeof(f32));

    if (!targets) return 0.0;
    double loss = 0.0;
    int n_valid = 0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] < 0) continue;
        const f32 *lt = logits + (size_t)t * V;
        f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += exp((double)(lt[i] - mx));
        loss += (double)(mx - lt[targets[t]]) + log(sum);
        n_valid++;
    }
    return n_valid > 0 ? loss / (double)n_valid : 0.0;
}

double p4_forward_backward(P4Model *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, D_ff = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L + 3 * (size_t)L * D_ff;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);

    p4_forward(m, tokens, NULL, L, NULL);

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
        const P4Layer *ly = &m->layers[l];
        P4Acts a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;

        memcpy(dTmp1, dX, (size_t)L * D * sizeof(f32));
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
        if (m->cfg.arch == P4_ROPE_TRANSFORMER)
            rope_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);
        else if (m->cfg.arch == P4_HOUSEHOLDER_DELTA)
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

void p4_adamw_step(P4Model *m, float lr, float weight_decay, float clip_norm) {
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
