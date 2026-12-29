#define _POSIX_C_SOURCE 200809L
#include "p7d_ffn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* =========================================================================
 *  PHASE 7D: BLOCK ENGINE — UNTOUCHED KHL-v3 / RoPE + SWAPPABLE FFN SLOT
 *  Adapted cleanly from phase5_capacity/src/p5_engine.c (untouched KHL-v3
 *  equations + exact live state summary hook for F2 State-Gated Bilinear).
 * ========================================================================= */

static inline double p7d_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline f32 sig_f32(f32 x) {
    if (x >= (f32)0.0) { f32 z = expf(-x); return (f32)1.0 / ((f32)1.0 + z); }
    f32 z = expf(x); return z / ((f32)1.0 + z);
}

static inline f32 softplus_f32(f32 x) {
    if (x > (f32)20.0) return x;
    if (x < (f32)-20.0) return expf(x);
    return logf((f32)1.0 + expf(x));
}

static void rmsnorm_fwd_batch(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT g,
                              f32 *P7D_RESTRICT Y, f32 *P7D_RESTRICT inv_rms, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        f32 ss = (f32)0.0;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        f32 ir = (f32)1.0 / sqrtf(ss / (f32)D + (f32)1e-5);
        inv_rms[t] = ir;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
    }
}

static void rmsnorm_bwd_batch(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT g,
                              const f32 *P7D_RESTRICT inv_rms, const f32 *P7D_RESTRICT dY,
                              f32 *P7D_RESTRICT dX, f32 *P7D_RESTRICT dg, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D, ir = inv_rms[t], dot = (f32)0.0;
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

static size_t layer_param_count(P7dModelConfig cfg) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, C = D / 2;
    size_t ffn_p = p7d_ffn_param_count(cfg.ffn);
    size_t common = 2 * D + 4 * D * D + ffn_p;
    if (cfg.seq_arch == P7D_SEQ_ROPE) return common;
    /* P7D_SEQ_KHL_V3 */
    return common + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C);
}

size_t p7d_count_params(P7dModelConfig cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D;
    return V * D + (size_t)cfg.n_layers * layer_param_count(cfg) + D + V * D + V;
}

static size_t seq_layer_ws_floats(P7dModelConfig cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2;
    size_t tL = (size_t)L;
    if (cfg.seq_arch == P7D_SEQ_ROPE) {
        return 5 * tL * D + H * tL * tL + 64;
    }
    return (15 * tL + 1) * D + 9 * tL * H + (5 * tL + 2) * H * dd + 2 * (tL + 1) * C + 64;
}

void p7d_model_init(P7dModel *m, P7dModelConfig cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    if (cfg.seq_arch == P7D_SEQ_ROPE) cfg.ffn.state_dim = 0;
    else cfg.ffn.state_dim = 3 * cfg.H;
    m->cfg = cfg;
    m->ffn_params_per_layer = p7d_ffn_param_count(cfg.ffn);
    m->n_params = p7d_count_params(cfg);
    m->has_optimizer = alloc_train;
    m->has_train_bufs = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads  = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
    }
    m->layers = (P7dLayer *)calloc((size_t)cfg.n_layers, sizeof(P7dLayer));

    int d_head = cfg.D / cfg.H, half_d = d_head / 2;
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

    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, C = D / 2, V = (size_t)cfg.V;
    size_t ffn_p = m->ffn_params_per_layer;
    f32 *p = m->params;
    m->emb = p; p += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P7dLayer *ly = &m->layers[l];
        ly->gamma1 = p; p += D;
        ly->gamma2 = p; p += D;
        ly->Wq = p; p += D * D;
        ly->Wk = p; p += D * D;
        ly->Wv = p; p += D * D;
        ly->Wo = p; p += D * D;
        if (cfg.seq_arch == P7D_SEQ_KHL_V3) {
            ly->W_bind  = p; p += D * D;
            ly->W_g1    = p; p += H * D; ly->b_g1 = p; p += H;
            ly->W_g2    = p; p += H * D; ly->b_g2 = p; p += H;
            ly->W_g3    = p; p += H * D; ly->b_g3 = p; p += H;
            ly->W_g4    = p; p += H * D; ly->b_g4 = p; p += H;
            ly->scalars = p; p += (1 + H + 3 * C);
        }
        ly->ffn_params = (ffn_p > 0) ? p : NULL;
        p += ffn_p;
    }
    m->gamma_final = p; p += D;
    m->W_head      = p; p += V * D;
    m->b_head      = p;

    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d   = (f32)1.0 / sqrtf((f32)D);
    f32 s_res = s_d / sqrtf((f32)2.0 * (f32)cfg.n_layers);

    p7d_init_mat(m->emb, V * D, &rng, (f32)0.25);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P7dLayer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) { ly->gamma1[i] = (f32)1.0; ly->gamma2[i] = (f32)1.0; }
        p7d_init_mat(ly->Wq, D * D, &rng, s_d);
        p7d_init_mat(ly->Wk, D * D, &rng, s_d);
        p7d_init_mat(ly->Wv, D * D, &rng, s_d);
        p7d_init_mat(ly->Wo, D * D, &rng, s_res);

        if (cfg.seq_arch == P7D_SEQ_KHL_V3) {
            p7d_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g3, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g4, H * D, &rng, s_d * (f32)0.5);
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = (f32)2.5; ly->b_g2[h] = (f32)0.0;
                ly->b_g3[h] = (f32)3.0; ly->b_g4[h] = (f32)0.0;
            }
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.2;
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
        }
        if (ffn_p > 0) p7d_ffn_init(cfg.ffn, ly->ffn_params, &rng, cfg.n_layers);
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = (f32)1.0;
    p7d_init_mat(m->W_head, V * D, &rng, s_d * (f32)0.5);

    /* Allocate activation/seq/ffn workspaces (needed for forward too!) */
    {
        size_t L = (size_t)cfg.max_L;
        size_t per_l_act = 5 * L * D + 2 * L;
        size_t act_cap   = (size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64;
        m->act_buf = (f32 *)calloc(act_cap, sizeof(f32));

        size_t per_l_seq = seq_layer_ws_floats(cfg, cfg.max_L);
        m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_seq, sizeof(f32));

        size_t per_l_ffn = p7d_ffn_ws_floats(cfg.ffn, cfg.max_L);
        m->ffn_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_ffn, sizeof(f32));

        if (cfg.ffn.state_dim > 0) {
            m->state_buf = (f32 *)calloc((size_t)cfg.n_layers * L * (size_t)cfg.ffn.state_dim + 16, sizeof(f32));
        }

        if (alloc_train) {
            size_t d = D / H, dd = d * d;
            size_t seq_g = 12 * L * D + 6 * H * dd + 8 * H * L + 2048;
            size_t ffn_g = p7d_ffn_grad_ws_floats(cfg.ffn, cfg.max_L);
            size_t sub_g = (seq_g > ffn_g) ? seq_g : ffn_g;
            size_t st_g  = (cfg.ffn.state_dim > 0) ? (L * (size_t)cfg.ffn.state_dim + 16) : 16;
            size_t g_cap = 4 * L * D + L * V + st_g + sub_g + 1024;
            m->grad_buf = (f32 *)calloc(g_cap, sizeof(f32));
        }
    }
}

void p7d_model_free(P7dModel *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam);
    free(m->layers); free(m->rope_cos); free(m->rope_sin);
    free(m->act_buf); free(m->seq_buf); free(m->ffn_buf);
    free(m->state_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p7d_model_zero_grad(P7dModel *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

void p7d_model_reset_timers(P7dModel *m) {
    m->ffn_fwd_sec = 0.0;
    m->ffn_bwd_sec = 0.0;
    m->ffn_calls   = 0;
}

static inline f32 *gptr(const P7dModel *m, const f32 *ptr) {
    return m->grads + (ptr - m->params);
}

/* ---------- Shared Bilinear Context Key/Query Binding ---------- */
static void bind_norm_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn,
                          int D, int H, int d) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
    }
    for (int h = 0; h < H; ++h) {
        f32 ss = (f32)0.0;
        for (int i = 0; i < d; ++i) { f32 val = vt[h * d + i]; ss += val * val; }
        f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5);
        invn[h] = in;
        for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * in;
    }
}

static void bind_norm_bwd(const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                          const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt_tmp,
                          int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        f32 dot = (f32)0.0;
        for (int i = 0; i < d; ++i) dot += dvo[h * d + i] * vo[h * d + i];
        f32 in = invn[h];
        for (int i = 0; i < d; ++i) dvt_tmp[h * d + i] = in * (dvo[h * d + i] - vo[h * d + i] * dot);
    }
    memset(dv0, 0, (size_t)D * sizeof(f32));
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        f32 g = dvt_tmp[i];
        dv0[i]  += g * ((f32)1.0 + m[i]);
        dv0[ip] += g * m[i];
        dm[i]   += g * (v0[i] + v0[ip]);
    }
}

/* ---------- 0. RoPE Causal Attention (Stage 0 Control) ---------- */

static void rope_seq_fwd(const P7dModel *mod, const P7dLayer *ly, const f32 *X, f32 *Y,
                         int L, int D, int H, f32 *ws) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;

    f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    f32 *O_raw = V_h + (size_t)L * D, *tmp = O_raw + (size_t)L * D, *attn = tmp + (size_t)L * D;

    p7d_gemm_nt_fwd(X, ly->Wq, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *qb = Q_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = qb + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p] = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }
    p7d_gemm_nt_fwd(X, ly->Wk, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *kb = K_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d;
            f32 *dst = kb + (size_t)t * d;
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = src[2 * p], x1 = src[2 * p + 1];
                dst[2 * p] = ct[p] * x0 - st[p] * x1;
                dst[2 * p + 1] = st[p] * x0 + ct[p] * x1;
            }
        }
    }
    p7d_gemm_nt_fwd(X, ly->Wv, NULL, tmp, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *vb = V_h + (size_t)h * L * d;
        for (int t = 0; t < L; ++t)
            memcpy(vb + (size_t)t * d, tmp + (size_t)t * D + h * d, (size_t)d * sizeof(f32));
    }

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        f32 *ah = attn + (size_t)h * L * L, o_loc[64];
        for (int t = 0; t < L; ++t) {
            const f32 *qt = qb + (size_t)t * d;
            f32 *row = ah + (size_t)t * L, mx = (f32)-1e30;
            for (int j = 0; j <= t; ++j) {
                const f32 *kj = kb + (size_t)j * d;
                f32 dot = 0;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                f32 sc = dot * scale;
                row[j] = sc;
                if (sc > mx) mx = sc;
            }
            f32 sum = 0;
            for (int j = 0; j <= t; ++j) { f32 e = expf(row[j] - mx); row[j] = e; sum += e; }
            f32 inv_s = (f32)1.0 / sum;
            for (int i = 0; i < d; ++i) o_loc[i] = 0;
            for (int j = 0; j <= t; ++j) {
                f32 w = row[j] * inv_s; row[j] = w;
                const f32 *vj = vb + (size_t)j * d;
                for (int i = 0; i < d; ++i) o_loc[i] += w * vj[i];
            }
            memcpy(O_raw + (size_t)t * D + h * d, o_loc, (size_t)d * sizeof(f32));
        }
    }
    p7d_gemm_nt_fwd(O_raw, ly->Wo, NULL, Y, L, D, D);
}

static void rope_seq_bwd(const P7dModel *mod, const P7dLayer *ly, const f32 *X,
                         const f32 *dY, f32 *dX, int L, int D, int H,
                         const f32 *ws, f32 *gbuf) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;
    const f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    const f32 *O_raw = V_h + (size_t)L * D, *attn = O_raw + (size_t)2 * L * D;

    f32 *dO_raw = gbuf, *dQ_raw = dO_raw + (size_t)L * D;
    f32 *dK_raw = dQ_raw + (size_t)L * D, *dV_raw = dK_raw + (size_t)L * D;
    f32 *dK_h = dV_raw + (size_t)L * D, *dV_h = dK_h + (size_t)L * D;
    f32 *dalpha_all = dV_h + (size_t)L * D;

    memset(dO_raw, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(O_raw, ly->Wo, dY, dO_raw, gptr(mod, ly->Wo), NULL, L, D, D);

    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        const f32 *ah = attn + (size_t)h * L * L;
        f32 *dkb = dK_h + (size_t)h * L * d, *dvb = dV_h + (size_t)h * L * d;
        f32 *dalpha = dalpha_all + (size_t)h * L, dq_loc[64];
        memset(dkb, 0, (size_t)L * d * sizeof(f32));
        memset(dvb, 0, (size_t)L * d * sizeof(f32));
        for (int t = 0; t < L; ++t) {
            const f32 *row = ah + (size_t)t * L, *dot_o = dO_raw + (size_t)t * D + h * d;
            f32 sum_ad = 0;
            for (int j = 0; j <= t; ++j) {
                const f32 *vj = vb + (size_t)j * d; f32 *dvj = dvb + (size_t)j * d;
                f32 da = 0, w = row[j];
                for (int i = 0; i < d; ++i) { da += dot_o[i] * vj[i]; dvj[i] += w * dot_o[i]; }
                dalpha[j] = da; sum_ad += w * da;
            }
            const f32 *qt = qb + (size_t)t * d;
            for (int i = 0; i < d; ++i) dq_loc[i] = 0;
            for (int j = 0; j <= t; ++j) {
                f32 ds = row[j] * (dalpha[j] - sum_ad) * scale;
                const f32 *kj = kb + (size_t)j * d; f32 *dkj = dkb + (size_t)j * d;
                for (int i = 0; i < d; ++i) { dq_loc[i] += ds * kj[i]; dkj[i] += ds * qt[i]; }
            }
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            f32 *dq_dst = dQ_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dq_loc[2 * p], x1 = dq_loc[2 * p + 1];
                dq_dst[2 * p] = ct[p] * x0 + st[p] * x1;
                dq_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
        }
        for (int t = 0; t < L; ++t) {
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            const f32 *dk_src = dkb + (size_t)t * d; f32 *dk_dst = dK_raw + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) {
                f32 x0 = dk_src[2 * p], x1 = dk_src[2 * p + 1];
                dk_dst[2 * p] = ct[p] * x0 + st[p] * x1;
                dk_dst[2 * p + 1] = -st[p] * x0 + ct[p] * x1;
            }
            memcpy(dV_raw + (size_t)t * D + h * d, dvb + (size_t)t * d, (size_t)d * sizeof(f32));
        }
    }
    p7d_gemm_nt_bwd(X, ly->Wq, dQ_raw, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dK_raw, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dV_raw, dX, gptr(mod, ly->Wv), NULL, L, D, D);
}

/* ---------- 1. Untouched KHL-v3 (H*P*H^T + Laplace) + Live State Summary ---------- */

static void khl_v3_seq_fwd(const P7dLayer *ly, const f32 *X, f32 *Y, int L, int D, int H,
                           f32 *ws, f32 *state_out) {
    int d = D / H, dd = d * d, C = D / 2;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    f32 *u_vec = v + (size_t)L * D, *p_vec = u_vec + (size_t)L * D;
    f32 *qS_vec = p_vec + (size_t)L * D, *z_vec = qS_vec + (size_t)L * D;
    f32 *o_khl = z_vec + (size_t)L * D, *o_tot = o_khl + (size_t)L * D;
    f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H;
    f32 *gam = w_gate + (size_t)L * H, *tau = gam + (size_t)L * H;
    f32 *eta_sc = tau + (size_t)L * H, *s_den = eta_sc + (size_t)L * H, *zeta_sv = s_den + (size_t)L * H;
    f32 *S = zeta_sv + (size_t)L * H, *S_mid = S + (size_t)(L + 1) * H * dd;
    f32 *P = S_mid + (size_t)L * H * dd, *Ptilde = P + (size_t)(L + 1) * H * dd;
    f32 *P_mid = Ptilde + (size_t)L * H * dd;
    f32 *lap_re = P_mid + (size_t)L * H * dd, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 rho_c = sig_f32(ly->scalars[0]);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D;
        f32 *cc = c + (size_t)(t + 1) * D;
        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + ((f32)1.0 - rho_c) * xt[i];
    }
    p7d_gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    p7d_gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    p7d_gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    p7d_gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    p7d_gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam,    L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w_gate, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam,    L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau,    L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i] = sig_f32(lam[i]); w_gate[i] = sig_f32(w_gate[i]);
        gam[i] = sig_f32(gam[i]); tau[i] = (f32)2.0 * sig_f32(tau[i]);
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
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 a_re = r * cosf(lap_w[ci]), a_im = r * sinf(lap_w[ci]), b_sc = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 nr = a_re * hr - a_im * hi + b_sc * xt[2 * ci];
            f32 ni = a_im * hr + a_re * hi + b_sc * xt[2 * ci + 1];
            hr = nr; hi = ni;
            lap_re[(size_t)(t + 1) * C + ci] = hr;
            lap_im[(size_t)(t + 1) * C + ci] = hi;
        }
    }

    f32 inv_d = (f32)1.0 / (f32)d;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = S + (size_t)h * dd, *P0 = P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
        f32 s0 = ly->scalars[1 + h];
        for (int i = 0; i < d; ++i) { S0[i * d + i] = s0; P0[i * d + i] = (f32)1.0; }
        for (int t = 0; t < L; ++t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            f32 *Pc = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            f32 *ut = u_vec + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            f32 *qst = qS_vec + (size_t)t * D + h * d, *zt = z_vec + (size_t)t * D + h * d, *ok = o_khl + (size_t)t * D + h * d;

            f32 alpha = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *pp_r = Pp + i * d, *sp_r = Sp + i * d; f32 *pt_r = Pt + i * d;
                f32 ua = 0, pa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 ptv = lt * pp_r[j] + (i == j ? ((f32)1.0 - lt) : (f32)0.0);
                    pt_r[j] = ptv; ua += ptv * kt[j]; pa += sp_r[j] * kt[j];
                }
                ut[i] = ua; pt[i] = pa; alpha += kt[i] * ua;
            }
            f32 sd = (f32)1.0 + wt * alpha, et = wt / sd;
            s_den[(size_t)t * H + h] = sd; eta_sc[(size_t)t * H + h] = et;
            for (int i = 0; i < d; ++i) {
                f32 e_et = (vt[i] - gt * pt[i]) * et, u_et = ut[i] * et;
                const f32 *sp_r = Sp + i * d, *pt_r = Pt + i * d; f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 qsa = 0, za = 0;
                for (int j = 0; j < d; ++j) {
                    f32 smv = gt * sp_r[j] + e_et * ut[j], pmv = pt_r[j] - u_et * ut[j];
                    sm_r[j] = smv; pm_r[j] = pmv; qsa += smv * kt[j]; za += pmv * kt[j];
                }
                qst[i] = qsa; zt[i] = za;
            }
            f32 zeta = 0;
            for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
            zeta_sv[(size_t)t * H + h] = zeta;
            f32 t2_zeta = tt * tt * zeta;
            for (int i = 0; i < d; ++i) {
                const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d; f32 *sc_r = Sc + i * d, *pc_r = Pc + i * d;
                f32 oa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                    f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j]) + t2_zeta * kt[i] * kt[j];
                    sc_r[j] = scv; pc_r[j] = pcv; oa += scv * qt[j];
                }
                ok[i] = oa;
            }
            if (state_out) {
                f32 trP = (f32)0.0, ssS = (f32)0.0, ssO = (f32)0.0;
                for (int i = 0; i < d; ++i) {
                    trP += Pc[i * d + i];
                    ssO += ok[i] * ok[i];
                    const f32 *sc_r = Sc + i * d;
                    for (int j = 0; j < d; ++j) ssS += sc_r[j] * sc_r[j];
                }
                f32 *st_row = state_out + (size_t)t * (3 * H);
                st_row[h]         = trP * inv_d;
                st_row[H + h]     = sqrtf(ssS * inv_d + (f32)1e-6);
                st_row[2 * H + h] = sqrtf(ssO * inv_d + (f32)1e-6);
            }
        }
    }
    for (int t = 0; t < L; ++t) {
        f32 *ot = o_tot + (size_t)t * D; const f32 *ok = o_khl + (size_t)t * D;
        const f32 *lr = lap_re + (size_t)(t + 1) * C, *li = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci] = ok[2 * ci] + lap_mix[ci] * lr[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * li[ci];
        }
    }
    p7d_gemm_nt_fwd(o_tot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v3_seq_bwd(const P7dModel *mod, const P7dLayer *ly, const f32 *X,
                           const f32 *dY, f32 *dX, int L, int D, int H,
                           const f32 *ws, f32 *gbuf,
                           const f32 *state_in, const f32 *d_state) {
    int d = D / H, dd = d * d, C = D / 2;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *q_tilde = k0 + (size_t)L * D, *k_tilde = q_tilde + (size_t)L * D;
    const f32 *q = k_tilde + (size_t)L * D, *k = q + (size_t)L * D, *v = k + (size_t)L * D;
    const f32 *u_vec = v + (size_t)L * D, *p_vec = u_vec + (size_t)L * D;
    const f32 *qS_vec = p_vec + (size_t)L * D, *z_vec = qS_vec + (size_t)L * D;
    const f32 *o_khl = z_vec + (size_t)L * D, *o_tot = o_khl + (size_t)L * D;
    const f32 *q_invn = o_tot + (size_t)L * D, *k_invn = q_invn + (size_t)L * H;
    const f32 *lam = k_invn + (size_t)L * H, *w_gate = lam + (size_t)L * H;
    const f32 *gam = w_gate + (size_t)L * H, *tau = gam + (size_t)L * H;
    const f32 *eta_sc = tau + (size_t)L * H, *s_den = eta_sc + (size_t)L * H, *zeta_sv = s_den + (size_t)L * H;
    const f32 *S = zeta_sv + (size_t)L * H, *S_mid = S + (size_t)(L + 1) * H * dd;
    const f32 *P = S_mid + (size_t)L * H * dd, *Ptilde = P + (size_t)(L + 1) * H * dd;
    const f32 *P_mid = Ptilde + (size_t)L * H * dd;
    const f32 *lap_re = P_mid + (size_t)L * H * dd, *lap_im = lap_re + (size_t)(L + 1) * C;

    f32 *do_t = gbuf, *dq = do_t + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dm_raw = dk0 + (size_t)L * D;
    f32 *dc_in = dm_raw + (size_t)L * D, *draw_l = dc_in + (size_t)L * D, *draw_w = draw_l + (size_t)L * H;
    f32 *draw_g = draw_w + (size_t)L * H, *draw_t = draw_g + (size_t)L * H, *dSP_all = draw_t + (size_t)L * H;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(o_tot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a_raw = ly->scalars + 1 + H, *lap_w = lap_a_raw + C, *lap_mix = lap_w + C;
    f32 *dlap_a = dsc + 1 + H, *dlap_w = dlap_a + C, *dlap_m = dlap_w + C;

    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f32(lap_a_raw[ci]) + (f32)1e-4));
        f32 cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]), a_re = r * cw, a_im = r * sw, b_sc = (f32)1.0 - r;
        f32 dhr = 0, dhi = 0, da_re = 0, da_im = 0, db_sc = 0, dmix = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t * D, *xt = X + (size_t)t * D; f32 *dxt = dX + (size_t)t * D;
            f32 lr_c = lap_re[(size_t)(t + 1) * C + ci], li_c = lap_im[(size_t)(t + 1) * C + ci];
            f32 lr_p = lap_re[(size_t)t * C + ci], li_p = lap_im[(size_t)t * C + ci];
            dmix += dt[2 * ci] * lr_c + dt[2 * ci + 1] * li_c;
            f32 gr = dhr + lap_mix[ci] * dt[2 * ci], gi = dhi + lap_mix[ci] * dt[2 * ci + 1];
            da_re += gr * lr_p + gi * li_p; da_im += -gr * li_p + gi * lr_p;
            db_sc += gr * xt[2 * ci] + gi * xt[2 * ci + 1];
            dxt[2 * ci] += gr * b_sc; dxt[2 * ci + 1] += gi * b_sc;
            dhr = a_re * gr + a_im * gi; dhi = -a_im * gr + a_re * gi;
        }
        f32 dr = da_re * cw + da_im * sw - db_sc;
        dlap_a[ci] += dr * (-r) * sig_f32(lap_a_raw[ci]);
        dlap_w[ci] += -da_re * r * sw + da_im * r * cw;
        dlap_m[ci] += dmix;
    }

    f32 inv_d = (f32)1.0 / (f32)d;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dS = dSP_all + (size_t)(2 * h) * dd, *dP = dSP_all + (size_t)(2 * h + 1) * dd;
        memset(dS, 0, (size_t)dd * sizeof(f32)); memset(dP, 0, (size_t)dd * sizeof(f32));
        f32 dS_mid_loc[1024], dP_mid_loc[1024], dqS[64], dz[64], du[64], dp_v[64], e_v[64], dP_kt[64], otg_eff[64];

        for (int t = L - 1; t >= 0; --t) {
            f32 lt = lam[(size_t)t * H + h], wt = w_gate[(size_t)t * H + h];
            f32 gt = gam[(size_t)t * H + h], tt = tau[(size_t)t * H + h];
            f32 et = eta_sc[(size_t)t * H + h], sd = s_den[(size_t)t * H + h], zt_sc = zeta_sv[(size_t)t * H + h];
            const f32 *Sp = S + (size_t)t * H * dd + (size_t)h * dd, *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd, *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd, *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            const f32 *kt = k + (size_t)t * D + h * d, *qt = q + (size_t)t * D + h * d, *vt = v + (size_t)t * D + h * d;
            const f32 *ut = u_vec + (size_t)t * D + h * d, *pt = p_vec + (size_t)t * D + h * d;
            const f32 *qst = qS_vec + (size_t)t * D + h * d, *zv = z_vec + (size_t)t * D + h * d;
            const f32 *ok = o_khl + (size_t)t * D + h * d, *otg = do_t + (size_t)t * D + h * d;
            f32 *dqt = dq + (size_t)t * D + h * d, *dkt = dk + (size_t)t * D + h * d, *dvt = dv + (size_t)t * D + h * d;

            if (state_in && d_state) {
                const f32 *sr = state_in + (size_t)t * (3 * H);
                const f32 *dsr = d_state + (size_t)t * (3 * H);
                f32 c_p = dsr[h] * inv_d;
                f32 c_s = (dsr[H + h] * inv_d) / sr[H + h];
                f32 c_o = (dsr[2 * H + h] * inv_d) / sr[2 * H + h];
                for (int i = 0; i < d; ++i) {
                    otg_eff[i] = otg[i] + c_o * ok[i];
                    dP[i * d + i] += c_p;
                    const f32 *sc_r = Sc + i * d;
                    f32 *ds_r = dS + i * d;
                    for (int j = 0; j < d; ++j) ds_r[j] += c_s * sc_r[j];
                }
            } else {
                for (int i = 0; i < d; ++i) otg_eff[i] = otg[i];
            }

            for (int j = 0; j < d; ++j) dqt[j] = 0;
            for (int i = 0; i < d; ++i) {
                f32 gi = otg_eff[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dS + i * d;
                for (int j = 0; j < d; ++j) { dqt[j] += sc_r[j] * gi; ds_r[j] += gi * qt[j]; }
            }
            f32 dtau = 0, dzeta = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                f32 acc_s = 0, acc_p1 = 0;
                for (int j = 0; j < d; ++j) { acc_s += ds_r[j] * kt[j]; acc_p1 += dp_r[j] * kt[j]; }
                dqS[i] = -tt * acc_s; dtau -= qst[i] * acc_s; dP_kt[i] = acc_p1;
            }
            f32 kt_dP_kt = 0, kt_dP_z = 0, z_dP_kt = 0;
            for (int i = 0; i < d; ++i) {
                kt_dP_kt += kt[i] * dP_kt[i]; z_dP_kt += zv[i] * dP_kt[i];
                f32 col_dp_kt = 0;
                for (int r = 0; r < d; ++r) col_dp_kt += dP[r * d + i] * kt[r];
                dz[i] = -tt * (dP_kt[i] + col_dp_kt); kt_dP_z += col_dp_kt * zv[i];
            }
            dtau += -(z_dP_kt + kt_dP_z) + (f32)2.0 * tt * zt_sc * kt_dP_kt;
            dzeta = tt * tt * kt_dP_kt;
            draw_t[(size_t)t * H + h] = dtau * tt * ((f32)1.0 - (f32)0.5 * tt);

            for (int j = 0; j < d; ++j) dkt[j] = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d;
                f32 qsi = qst[i], zi = zv[i], ki = kt[i];
                for (int j = 0; j < d; ++j) {
                    f32 dp_ij = dp_r[j];
                    dkt[j] += -tt * qsi * ds_r[j] + (-tt * zi + tt * tt * zt_sc * ki) * dp_ij;
                    dkt[i] += (-tt * zv[j] + tt * tt * zt_sc * kt[j]) * dp_ij;
                }
            }
            for (int i = 0; i < d; ++i) { dkt[i] += dzeta * zv[i]; dz[i] += dzeta * kt[i]; }
            for (int i = 0; i < d; ++i) {
                const f32 *ds_r = dS + i * d, *dp_r = dP + i * d, *sm_r = Sm + i * d, *pm_r = Pm + i * d;
                f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, dqsi = dqS[i], dzi = dz[i];
                for (int j = 0; j < d; ++j) {
                    dsm_r[j] = ds_r[j] + dqsi * kt[j]; dpm_r[j] = dp_r[j] + dzi * kt[j];
                    dkt[j] += dqsi * sm_r[j] + dzi * pm_r[j];
                }
            }
            f32 deta = 0, dgam = 0;
            for (int i = 0; i < d; ++i) { du[i] = 0; dp_v[i] = 0; e_v[i] = vt[i] - gt * pt[i]; }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d, *sp_r = Sp + i * d;
                f32 acc_su = 0, acc_pu = 0;
                for (int j = 0; j < d; ++j) {
                    acc_su += dsm_r[j] * ut[j]; acc_pu += dpm_r[j] * ut[j]; dgam += dsm_r[j] * sp_r[j];
                }
                deta += e_v[i] * acc_su - ut[i] * acc_pu;
                dvt[i] = et * acc_su; dp_v[i] = -gt * et * acc_su;
                dgam -= pt[i] * et * acc_su; du[i] -= et * acc_pu;
            }
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                f32 e_et = et * e_v[i], u_et = et * ut[i];
                for (int j = 0; j < d; ++j) du[j] += e_et * dsm_r[j] - u_et * dpm_r[j];
            }
            draw_g[(size_t)t * H + h] = dgam * gt * ((f32)1.0 - gt);
            f32 dw_val = deta / (sd * sd), dalpha = -deta * et * et;
            draw_w[(size_t)t * H + h] = dw_val * wt * ((f32)1.0 - wt);
            for (int i = 0; i < d; ++i) { dkt[i] += dalpha * ut[i]; du[i] += dalpha * kt[i]; }
            f32 dlam_val = 0;
            for (int i = 0; i < d; ++i) {
                const f32 *dsm_r = dS_mid_loc + i * d, *dpm_r = dP_mid_loc + i * d;
                const f32 *sp_r = Sp + i * d, *pp_r = Pp + i * d, *pt_r = Pt + i * d;
                f32 *ds_r = dS + i * d, *dp_r = dP + i * d, dpi = dp_v[i], dui = du[i];
                for (int j = 0; j < d; ++j) {
                    dkt[j] += dpi * sp_r[j] + dui * pt_r[j];
                    f32 dpt_ij = dpm_r[j] + dui * kt[j];
                    dlam_val += dpt_ij * (pp_r[j] - (i == j ? (f32)1.0 : (f32)0.0));
                    ds_r[j] = gt * dsm_r[j] + dpi * kt[j];
                    dp_r[j] = lt * dpt_ij;
                }
            }
            draw_l[(size_t)t * H + h] = dlam_val * lt * ((f32)1.0 - lt);
        }
        f32 tr = 0;
        for (int i = 0; i < d; ++i) tr += dS[i * d + i];
        dsc[1 + h] += tr;
    }

    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D * sizeof(f32));
        bind_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                      k_invn + (size_t)t * H, dk + (size_t)t * D, dk0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        const f32 *mt = m + (size_t)t * D; f32 *dmr = dm_raw + (size_t)t * D;
        for (int i = 0; i < D; ++i) dmr[i] = dm_t[i] * ((f32)1.0 - mt[i] * mt[i]);
    }
    p7d_gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->W_g1, draw_l, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g2, draw_w, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g3, draw_g, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g4, draw_t, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);

    memset(dc_in, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(c, ly->W_bind, dm_raw, dc_in, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f32(ly->scalars[0]), drho_c = 0, dc_carry[1024];
    memset(dc_carry, 0, (size_t)D * sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        const f32 *cp = c + (size_t)t * D, *xt = X + (size_t)t * D, *dci = dc_in + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            f32 g = dc_carry[i];
            drho_c += g * (cp[i] - xt[i]); dxt[i] += g * ((f32)1.0 - rho_c);
            dc_carry[i] = g * rho_c + dci[i];
        }
    }
    dsc[0] += drho_c * rho_c * ((f32)1.0 - rho_c);
}

/* ---------- Full Model Forward / Backward / AdamW ---------- */

typedef struct {
    f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2;
} P7dActs;

static P7dActs get_acts(P7dModel *m, int l, int L) {
    int D = m->cfg.D;
    size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L;
    f32 *p = m->act_buf + (size_t)l * per_l;
    P7dActs a;
    a.x_in = p; p += (size_t)L * D; a.x_n1 = p; p += (size_t)L * D; a.inv1 = p; p += (size_t)L;
    a.seq_out = p; p += (size_t)L * D; a.x_mid = p; p += (size_t)L * D;
    a.x_n2 = p; p += (size_t)L * D; a.inv2 = p;
    return a;
}

double p7d_forward(P7dModel *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, H = m->cfg.H, V = m->cfg.V;
    int has_ffn = !(m->cfg.ffn.type == P7D_FFN_SWIGLU && m->cfg.ffn.M <= 0);
    int need_state = (m->cfg.seq_arch == P7D_SEQ_KHL_V3 && m->cfg.ffn.type == P7D_FFN_F2_STATE_GATED_BILINEAR);

    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = p7d_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L);
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    P7dActs a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t)
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P7dLayer *ly = &m->layers[l];
        P7dActs a = get_acts(m, l, L);
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        f32 *fws = m->ffn_buf + (size_t)l * per_l_ffn;
        f32 *st  = (need_state && m->state_buf) ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in
                                                 : (m->act_buf + (size_t)m->cfg.n_layers * per_l_act);

        rmsnorm_fwd_batch(a.x_in, ly->gamma1, a.x_n1, a.inv1, L, D);
        if (m->cfg.seq_arch == P7D_SEQ_ROPE) {
            rope_seq_fwd(m, ly, a.x_n1, a.seq_out, L, D, H, sws);
        } else {
            khl_v3_seq_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws, st);
        }
        for (size_t i = 0; i < (size_t)L * D; ++i) a.x_mid[i] = a.x_in[i] + a.seq_out[i];

        if (has_ffn) {
            rmsnorm_fwd_batch(a.x_mid, ly->gamma2, a.x_n2, a.inv2, L, D);
            double tf0 = p7d_now_sec();
            p7d_ffn_fwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, x_next, L, fws);
            m->ffn_fwd_sec += (p7d_now_sec() - tf0);
            m->ffn_calls++;
            for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
        } else {
            memcpy(x_next, a.x_mid, (size_t)L * D * sizeof(f32));
        }
    }

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    rmsnorm_fwd_batch(x_final, m->gamma_final, x_fn, inv_f, L, D);
    p7d_gemm_nt_fwd(x_fn, m->W_head, m->b_head, logits, L, V, D);
    if (logits_out) memcpy(logits_out, logits, (size_t)L * V * sizeof(f32));

    if (!targets) return 0.0;
    double loss = 0.0; int n_valid = 0;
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

double p7d_forward_backward(P7dModel *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, H = m->cfg.H, V = m->cfg.V;
    int has_ffn = !(m->cfg.ffn.type == P7D_FFN_SWIGLU && m->cfg.ffn.M <= 0);
    int need_state = (m->cfg.seq_arch == P7D_SEQ_KHL_V3 && m->cfg.ffn.type == P7D_FFN_F2_STATE_GATED_BILINEAR);

    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = p7d_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L);
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    p7d_forward(m, tokens, NULL, L, NULL);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    int n_valid = 0;
    for (int t = 0; t < L; ++t) if (targets[t] >= 0) n_valid++;
    f32 loss_scale = n_valid > 0 ? ((f32)1.0 / (f32)n_valid) : (f32)0.0;

    f32 *dX      = m->grad_buf;
    f32 *dTmp1   = dX      + (size_t)L * D;
    f32 *dTmp2   = dTmp1   + (size_t)L * D;
    f32 *dLogits = dTmp2   + (size_t)L * D;
    f32 *dState  = dLogits + (size_t)L * V;
    size_t st_sz = (m->cfg.ffn.state_dim > 0) ? ((size_t)L * (size_t)m->cfg.ffn.state_dim + 16) : 16;
    f32 *sub_gb  = dState + st_sz;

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
            dlt[i] = (p - (i == targets[t] ? (f32)1.0 : (f32)0.0)) * loss_scale;
        }
    }

    memset(dX, 0, (size_t)L * D * sizeof(f32));
    memset(dTmp1, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(x_fn, m->W_head, dLogits, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
    rmsnorm_bwd_batch(x_final, m->gamma_final, inv_f, dTmp1, dX, gptr(m, m->gamma_final), L, D);

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P7dLayer *ly = &m->layers[l];
        P7dActs a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        const f32 *fws = m->ffn_buf + (size_t)l * per_l_ffn;
        const f32 *st  = (need_state && m->state_buf) ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *dst       = need_state ? dState : NULL;

        memcpy(dTmp1, dX, (size_t)L * D * sizeof(f32));
        if (has_ffn) {
            memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
            if (dst) memset(dst, 0, (size_t)L * (size_t)m->cfg.ffn.state_dim * sizeof(f32));
            double tb0 = p7d_now_sec();
            p7d_ffn_bwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, dX, dTmp2, dst,
                        gptr(m, ly->ffn_params), L, fws, sub_gb);
            m->ffn_bwd_sec += (p7d_now_sec() - tb0);
            rmsnorm_bwd_batch(a.x_mid, ly->gamma2, a.inv2, dTmp2, dTmp1, gptr(m, ly->gamma2), L, D);
        }

        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        if (m->cfg.seq_arch == P7D_SEQ_ROPE) {
            rope_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);
        } else {
            khl_v3_seq_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb, st, dst);
        }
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

void p7d_adamw_step(P7dModel *m, float lr, float weight_decay, float clip_norm) {
    double gnorm2 = 0.0;
    #pragma omp parallel for reduction(+:gnorm2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0;
        gnorm2 += (double)g * (double)g;
    }
    f32 gnorm = (f32)sqrt(gnorm2);
    f32 scale = (clip_norm > 0.0f && gnorm > (f32)clip_norm) ? ((f32)clip_norm / (gnorm + (f32)1e-8)) : (f32)1.0;

    m->adam_step++;
    const f32 b1 = (f32)0.9, b2 = (f32)0.999, eps = (f32)1e-8;
    f32 bc1 = (f32)1.0 - powf(b1, (f32)m->adam_step);
    f32 bc2 = (f32)1.0 - powf(b2, (f32)m->adam_step);
    f32 inv_bc1 = (f32)1.0 / bc1, inv_bc2 = (f32)1.0 / bc2;

    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0;
        g *= scale;
        f32 mt = b1 * m->m_adam[i] + ((f32)1.0 - b1) * g;
        f32 vt = b2 * m->v_adam[i] + ((f32)1.0 - b2) * g * g;
        m->m_adam[i] = mt; m->v_adam[i] = vt;
        f32 p = m->params[i];
        p -= (f32)lr * ((mt * inv_bc1) / (sqrtf(vt * inv_bc2) + eps) + (f32)weight_decay * p);
        m->params[i] = p;
    }
}
