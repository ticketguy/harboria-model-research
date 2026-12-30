#define _POSIX_C_SOURCE 200809L
#include "p8b_blocks.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline f32 sig_f(f32 x) {
    if (x >= (f32)0.0) { f32 z = expf(-x); return (f32)1.0 / ((f32)1.0 + z); }
    f32 z = expf(x); return z / ((f32)1.0 + z);
}

static inline f32 softplus_f(f32 x) {
    if (x > (f32)20.0) return x;
    if (x < (f32)-20.0) return expf(x);
    return logf((f32)1.0 + expf(x));
}

const char *p8b_arch_name(P8bArch a) {
    switch (a) {
        case P8B_ROPE_BASE:          return "rope_base";
        case P8B_KHL_V3_BASE:        return "khl_v3_base";
        case P8B_B1_UNIFIED_NOFFN:   return "b1_unified_noffn";
        case P8B_B2_NATIVE_V4:       return "b2_native_v4";
        case P8B_B3_SURPRISE_ROUTED:   return "b3_surprise_routed";
        case P8B_B4_CONSOLIDATED_SURP: return "b4_consolidated_surp";
        default:                       return "unknown";
    }
}

static inline int p8b_is_noffn(P8bArch a) {
    return (a == P8B_B1_UNIFIED_NOFFN || a == P8B_B4_CONSOLIDATED_SURP);
}

static inline int p8b_is_surp(P8bArch a) {
    return (a == P8B_B3_SURPRISE_ROUTED || a == P8B_B4_CONSOLIDATED_SURP);
}

static void rmsnorm_fwd_b(const f32 *X, const f32 *g, f32 *Y, f32 *inv_r, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D, ss = 0;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        f32 ir = (f32)1.0 / sqrtf(ss / (f32)D + (f32)1e-5);
        inv_r[t] = ir;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
    }
}

static void rmsnorm_bwd_b(const f32 *X, const f32 *g, const f32 *inv_r,
                          const f32 *dY, f32 *dX, f32 *dg, int L, int D) {
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D, ir = inv_r[t], dot = 0;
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

/* Cross-head cyclic shift binding (exact legacy KHL-v3 baseline parity) */
static void bind_norm_cross_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn,
                                int D, int H, int d) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
    }
    for (int h = 0; h < H; ++h) {
        f32 ss = 0;
        for (int i = 0; i < d; ++i) { f32 val = vt[h * d + i]; ss += val * val; }
        f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5);
        invn[h] = in;
        for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * in;
    }
}

static void bind_norm_cross_bwd(const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                                const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt_tmp,
                                int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        f32 dot = 0;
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

/* Strictly causal, per-channel depthwise conv k=4 + per-head L2-norm (zero cross-head wrap!) */
static void dwconv4_norm_fwd(const f32 *v0, const f32 *Kc, f32 *vc, f32 *vo, f32 *invn,
                             int L, int Dm, int H, int d) {
    for (int t = 0; t < L; ++t) {
        f32 *vct = vc + (size_t)t * Dm;
        for (int i = 0; i < Dm; ++i) {
            f32 s = 0;
            const f32 *ki = Kc + (size_t)i * 4;
            for (int r = 0; r < 4; ++r) {
                if (t - r >= 0) s += ki[r] * v0[(size_t)(t - r) * Dm + i];
            }
            vct[i] = s;
        }
        f32 *vot = vo + (size_t)t * Dm;
        for (int h = 0; h < H; ++h) {
            f32 ss = 0;
            for (int j = 0; j < d; ++j) { f32 val = vct[h * d + j]; ss += val * val; }
            f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5);
            invn[(size_t)t * H + h] = in;
            for (int j = 0; j < d; ++j) vot[h * d + j] = vct[h * d + j] * in;
        }
    }
}

static void dwconv4_norm_bwd(const f32 *v0, const f32 *Kc, const f32 *vo, const f32 *invn,
                             const f32 *dvo, f32 *dv0, f32 *dKc, f32 *dvc_tmp,
                             int L, int Dm, int H, int d) {
    memset(dv0, 0, (size_t)L * Dm * sizeof(f32));
    for (int t = 0; t < L; ++t) {
        const f32 *vot = vo + (size_t)t * Dm, *dvot = dvo + (size_t)t * Dm;
        for (int h = 0; h < H; ++h) {
            f32 dot = 0;
            for (int j = 0; j < d; ++j) dot += dvot[h * d + j] * vot[h * d + j];
            f32 in = invn[(size_t)t * H + h];
            for (int j = 0; j < d; ++j) dvc_tmp[h * d + j] = in * (dvot[h * d + j] - vot[h * d + j] * dot);
        }
        for (int i = 0; i < Dm; ++i) {
            f32 g = dvc_tmp[i];
            const f32 *ki = Kc + (size_t)i * 4;
            f32 *dki = dKc + (size_t)i * 4;
            for (int r = 0; r < 4; ++r) {
                if (t - r >= 0) {
                    dki[r] += g * v0[(size_t)(t - r) * Dm + i];
                    dv0[(size_t)(t - r) * Dm + i] += g * ki[r];
                }
            }
        }
    }
}

/* ---------- Parameter Counting & Workspace Sizing ---------- */

static size_t layer_params(P8bModelConfig cfg, int l) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, Dm = (size_t)(H * (size_t)cfg.d_mem);
    size_t C = D / 2;
    if (cfg.arch == P8B_ROPE_BASE) {
        return 2 * D + 4 * D * D + p7d_ffn_param_count(cfg.ffn);
    }
    if (cfg.arch == P8B_KHL_V3_BASE) {
        return 2 * D + 4 * D * D + D * D + 4 * H * D + 4 * H + (1 + H + 3 * C) + p7d_ffn_param_count(cfg.ffn);
    }
    if (p8b_is_noffn(cfg.arch)) {
        /* gamma1 + Wq,Wq2,Wk,Wv,W_og[Dm x D] + b_og[Dm] + Wo[D x Dm] + Kc_q,Kc_q2,Kc_k[4*Dm] + o_norm_g[Dm] + gates + scalars */
        size_t p = D + 5 * Dm * D + Dm + D * Dm + 12 * Dm + Dm + 4 * H * D + 4 * H + (1 + H + 3 * C);
        if (p8b_is_surp(cfg.arch)) {
            p += H; /* alpha_surp */
            if (l + 1 < cfg.n_layers) p += D * Dm; /* W_surp */
        }
        return p;
    }
    /* B2_NATIVE_V4 and B3_SURPRISE_ROUTED */
    size_t p = 2 * D + 4 * Dm * D + Dm + D * Dm + 8 * Dm + Dm + 4 * H * D + 4 * H + (1 + H + 3 * C) + p7d_ffn_param_count(cfg.ffn);
    if (p8b_is_surp(cfg.arch)) {
        p += H; /* alpha_surp */
        if (l + 1 < cfg.n_layers) p += D * Dm; /* W_surp */
    }
    return p;
}

size_t p8b_count_params(P8bModelConfig cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D;
    size_t tot = V * D + D + V * D + V;
    for (int l = 0; l < cfg.n_layers; ++l) tot += layer_params(cfg, l);
    return tot;
}

static size_t seq_ws_floats(P8bModelConfig cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = (size_t)cfg.d_mem, Dm = H * d, dd = d * d, C = D / 2, tL = (size_t)L;
    if (cfg.arch == P8B_ROPE_BASE) return 5 * tL * D + H * tL * tL + 64;
    if (cfg.arch == P8B_KHL_V3_BASE) return (15 * tL + 1) * D + 9 * tL * H + (5 * tL + 2) * H * dd + 2 * (tL + 1) * C + 64;
    /* Native B1/B2/B3/B4 (generous upper bound covering dual-query + surprise) */
    return 24 * tL * Dm + 4 * tL * D + 14 * tL * H + (5 * tL + 2) * H * dd + 2 * (tL + 1) * C + 128;
}

static void mark_no_wd(P8bModel *m, const f32 *ptr, size_t n) {
    if (!m->no_wd_mask || !ptr || n == 0) return;
    size_t off = (size_t)(ptr - m->params);
    memset(m->no_wd_mask + off, 1, n);
}

void p8b_model_init(P8bModel *m, P8bModelConfig cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    if (cfg.d_mem <= 0) cfg.d_mem = cfg.D / cfg.H;
    if (p8b_is_noffn(cfg.arch)) {
        cfg.ffn.type = P7D_FFN_SWIGLU; cfg.ffn.M = 0; cfg.ffn.state_dim = 0;
    } else if (cfg.arch == P8B_ROPE_BASE) {
        cfg.ffn.state_dim = 0;
    } else {
        cfg.ffn.state_dim = 3 * cfg.H;
    }
    m->cfg = cfg;
    m->ffn_params_per_layer = p8b_is_noffn(cfg.arch) ? 0 : p7d_ffn_param_count(cfg.ffn);
    m->n_params = p8b_count_params(cfg);
    m->has_train = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads  = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->no_wd_mask = (uint8_t *)calloc(m->n_params, sizeof(uint8_t));
    }
    m->layers = (P8bLayer *)calloc((size_t)cfg.n_layers, sizeof(P8bLayer));

    int d_rope = cfg.D / cfg.H, half_d = d_rope / 2;
    m->rope_cos = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    m->rope_sin = (f32 *)calloc((size_t)cfg.max_L * (size_t)half_d, sizeof(f32));
    for (int p = 0; p < half_d; ++p) {
        double freq = pow(10000.0, -2.0 * (double)p / (double)d_rope);
        for (int t = 0; t < cfg.max_L; ++t) {
            m->rope_cos[(size_t)t * half_d + p] = (f32)cos((double)t * freq);
            m->rope_sin[(size_t)t * half_d + p] = (f32)sin((double)t * freq);
        }
    }

    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, Dm = H * (size_t)cfg.d_mem, C = D / 2, V = (size_t)cfg.V;
    size_t ffn_p = m->ffn_params_per_layer;
    f32 *ptr = m->params;
    m->emb = ptr; ptr += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P8bLayer *ly = &m->layers[l];
        ly->gamma1 = ptr; ptr += D;
        if (!p8b_is_noffn(cfg.arch)) { ly->gamma2 = ptr; ptr += D; }
        ly->Wq = ptr; ptr += Dm * D;
        if (p8b_is_noffn(cfg.arch)) { ly->Wq2 = ptr; ptr += Dm * D; }
        ly->Wk = ptr; ptr += Dm * D;
        ly->Wv = ptr; ptr += Dm * D;
        ly->Wo = ptr; ptr += D * Dm;

        if (cfg.arch == P8B_KHL_V3_BASE) {
            ly->W_bind = ptr; ptr += D * D;
        }
        if (cfg.arch >= P8B_B1_UNIFIED_NOFFN) {
            ly->Kc_q = ptr; ptr += 4 * Dm;
            if (p8b_is_noffn(cfg.arch)) { ly->Kc_q2 = ptr; ptr += 4 * Dm; }
            ly->Kc_k = ptr; ptr += 4 * Dm;
            ly->o_norm_g = ptr; ptr += Dm;
            ly->W_og = ptr; ptr += Dm * D;
            ly->b_og = ptr; ptr += Dm;
        }
        if (cfg.arch != P8B_ROPE_BASE) {
            ly->W_g1 = ptr; ptr += H * D; ly->b_g1 = ptr; ptr += H;
            ly->W_g2 = ptr; ptr += H * D; ly->b_g2 = ptr; ptr += H;
            ly->W_g3 = ptr; ptr += H * D; ly->b_g3 = ptr; ptr += H;
            ly->W_g4 = ptr; ptr += H * D; ly->b_g4 = ptr; ptr += H;
            if (p8b_is_surp(cfg.arch)) {
                ly->alpha_surp = ptr; ptr += H;
                if (l + 1 < cfg.n_layers) { ly->W_surp = ptr; ptr += D * Dm; }
            }
            ly->scalars = ptr; ptr += (1 + H + 3 * C);
        }
        if (ffn_p > 0) { ly->ffn_params = ptr; ptr += ffn_p; }
    }
    m->gamma_final = ptr; ptr += D;
    m->W_head = ptr; ptr += V * D;
    m->b_head = ptr; ptr += V;

    /* Sanity check exact allocation */
    if ((size_t)(ptr - m->params) != m->n_params) {
        fprintf(stderr, "FATAL: p8b param count mismatch %zu vs %zu\n", (size_t)(ptr - m->params), m->n_params);
        abort();
    }

    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d = (f32)1.0 / sqrtf((f32)D);
    f32 s_dm = (f32)1.0 / sqrtf((f32)Dm);
    f32 s_res = s_dm / sqrtf((f32)2.0 * (f32)cfg.n_layers);

    p7d_init_mat(m->emb, V * D, &rng, (f32)0.25);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P8bLayer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) ly->gamma1[i] = (f32)1.0;
        mark_no_wd(m, ly->gamma1, D);
        if (ly->gamma2) {
            for (size_t i = 0; i < D; ++i) ly->gamma2[i] = (f32)1.0;
            mark_no_wd(m, ly->gamma2, D);
        }
        p7d_init_mat(ly->Wq, Dm * D, &rng, s_d);
        if (ly->Wq2) p7d_init_mat(ly->Wq2, Dm * D, &rng, s_d);
        p7d_init_mat(ly->Wk, Dm * D, &rng, s_d);
        p7d_init_mat(ly->Wv, Dm * D, &rng, s_d);
        p7d_init_mat(ly->Wo, D * Dm, &rng, s_res);

        if (ly->W_bind) p7d_init_mat(ly->W_bind, D * D, &rng, s_d * (f32)0.5);
        if (ly->Kc_q) {
            for (size_t i = 0; i < Dm; ++i) {
                ly->Kc_q[i * 4 + 0] = (f32)0.95 + (f32)0.02 * p7d_randn(&rng);
                ly->Kc_q[i * 4 + 1] = (f32)0.20 + (f32)0.02 * p7d_randn(&rng);
                ly->Kc_q[i * 4 + 2] = (f32)0.08 + (f32)0.01 * p7d_randn(&rng);
                ly->Kc_q[i * 4 + 3] = (f32)0.03 + (f32)0.01 * p7d_randn(&rng);
                ly->Kc_k[i * 4 + 0] = (f32)0.95 + (f32)0.02 * p7d_randn(&rng);
                ly->Kc_k[i * 4 + 1] = (f32)0.25 + (f32)0.02 * p7d_randn(&rng);
                ly->Kc_k[i * 4 + 2] = (f32)0.10 + (f32)0.01 * p7d_randn(&rng);
                ly->Kc_k[i * 4 + 3] = (f32)0.04 + (f32)0.01 * p7d_randn(&rng);
                if (ly->Kc_q2) {
                    ly->Kc_q2[i * 4 + 0] = (f32)0.95 + (f32)0.02 * p7d_randn(&rng);
                    ly->Kc_q2[i * 4 + 1] = (f32)0.20 + (f32)0.02 * p7d_randn(&rng);
                    ly->Kc_q2[i * 4 + 2] = (f32)0.08 + (f32)0.01 * p7d_randn(&rng);
                    ly->Kc_q2[i * 4 + 3] = (f32)0.03 + (f32)0.01 * p7d_randn(&rng);
                }
                ly->o_norm_g[i] = (f32)1.0;
                ly->b_og[i] = (f32)1.0;
            }
            p7d_init_mat(ly->W_og, Dm * D, &rng, s_d * (f32)0.5);
            mark_no_wd(m, ly->Kc_q, 4 * Dm);
            if (ly->Kc_q2) mark_no_wd(m, ly->Kc_q2, 4 * Dm);
            mark_no_wd(m, ly->Kc_k, 4 * Dm);
            mark_no_wd(m, ly->o_norm_g, Dm);
            mark_no_wd(m, ly->b_og, Dm);
        }
        if (cfg.arch != P8B_ROPE_BASE) {
            p7d_init_mat(ly->W_g1, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g2, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g3, H * D, &rng, s_d * (f32)0.5);
            p7d_init_mat(ly->W_g4, H * D, &rng, s_d * (f32)0.5);
            int n_swap = (H >= 4) ? ((H == 4) ? 2 : 2) : 1; /* Exp 7C-5: keep >=2 heads @0.0 when H>=4 */
            for (size_t h = 0; h < H; ++h) {
                ly->b_g1[h] = (f32)2.5;
                ly->b_g2[h] = (f32)0.0;
                ly->b_g3[h] = (f32)3.0;
                if (cfg.split_tau) {
                    ly->b_g4[h] = (h >= H - (size_t)n_swap) ? (f32)0.0 : (f32)-3.0;
                } else {
                    ly->b_g4[h] = (f32)0.0;
                }
            }
            mark_no_wd(m, ly->b_g1, H);
            mark_no_wd(m, ly->b_g2, H);
            mark_no_wd(m, ly->b_g3, H);
            mark_no_wd(m, ly->b_g4, H);
            if (ly->alpha_surp) {
                for (size_t h = 0; h < H; ++h) ly->alpha_surp[h] = (f32)0.5;
                mark_no_wd(m, ly->alpha_surp, H);
            }
            if (ly->W_surp) p7d_init_mat(ly->W_surp, D * Dm, &rng, s_dm * (f32)0.1);
            ly->scalars[0] = (f32)0.0;
            for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.2;
            for (size_t ci = 0; ci < C; ++ci) {
                f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
                ly->scalars[1 + H + ci]         = (f32)(-3.0 + 3.5 * (double)frac);
                ly->scalars[1 + H + C + ci]     = (f32)(0.1 + 1.2 * (double)frac);
                ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
            }
            mark_no_wd(m, ly->scalars, 1 + H + 3 * C);
        }
        if (ffn_p > 0) p7d_ffn_init(cfg.ffn, ly->ffn_params, &rng, cfg.n_layers);
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = (f32)1.0;
    mark_no_wd(m, m->gamma_final, D);
    p7d_init_mat(m->W_head, V * D, &rng, s_d * (f32)0.5);
    mark_no_wd(m, m->b_head, V);

    size_t L = (size_t)cfg.max_L;
    size_t per_l_act = 5 * L * D + 2 * L;
    m->act_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64, sizeof(f32));
    m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * seq_ws_floats(cfg, cfg.max_L), sizeof(f32));
    if (ffn_p > 0) m->ffn_buf = (f32 *)calloc((size_t)cfg.n_layers * p7d_ffn_ws_floats(cfg.ffn, cfg.max_L), sizeof(f32));
    if (cfg.ffn.state_dim > 0) m->state_buf = (f32 *)calloc((size_t)cfg.n_layers * L * (size_t)cfg.ffn.state_dim + 16, sizeof(f32));
    if (alloc_train) {
        size_t d = (size_t)cfg.d_mem, dd = d * d;
        size_t seq_g = 18 * L * Dm + 4 * L * D + 6 * H * dd + 10 * H * L + 4096;
        size_t ffn_g = (ffn_p > 0) ? p7d_ffn_grad_ws_floats(cfg.ffn, cfg.max_L) : 64;
        size_t sub_g = (seq_g > ffn_g) ? seq_g : ffn_g;
        size_t st_g  = (cfg.ffn.state_dim > 0) ? (L * (size_t)cfg.ffn.state_dim + 16) : 16;
        m->grad_buf = (f32 *)calloc(6 * L * D + L * V + st_g + sub_g + 2048, sizeof(f32));
    }
}

void p8b_model_free(P8bModel *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam); free(m->no_wd_mask);
    free(m->layers); free(m->rope_cos); free(m->rope_sin);
    free(m->act_buf); free(m->seq_buf); free(m->ffn_buf); free(m->state_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p8b_model_zero_grad(P8bModel *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P8bModel *m, const f32 *p) { return m->grads + (p - m->params); }

/* ---------- 0. RoPE Causal Attention ---------- */
static void rope_fwd(const P8bModel *mod, const P8bLayer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;
    f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    f32 *O_raw = V_h + (size_t)L * D, *tmp = O_raw + (size_t)L * D, *attn = tmp + (size_t)L * D;
    p7d_gemm_nt_fwd(X, ly->Wq, NULL, tmp, L, D, D);
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d, *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            f32 *dst = Q_h + ((size_t)h * L + t) * d;
            for (int p = 0; p < half_d; ++p) { dst[2*p] = ct[p]*src[2*p] - st[p]*src[2*p+1]; dst[2*p+1] = st[p]*src[2*p] + ct[p]*src[2*p+1]; }
        }
    p7d_gemm_nt_fwd(X, ly->Wk, NULL, tmp, L, D, D);
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < L; ++t) {
            const f32 *src = tmp + (size_t)t * D + h * d, *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            f32 *dst = K_h + ((size_t)h * L + t) * d;
            for (int p = 0; p < half_d; ++p) { dst[2*p] = ct[p]*src[2*p] - st[p]*src[2*p+1]; dst[2*p+1] = st[p]*src[2*p] + ct[p]*src[2*p+1]; }
        }
    p7d_gemm_nt_fwd(X, ly->Wv, NULL, tmp, L, D, D);
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < L; ++t)
            memcpy(V_h + ((size_t)h * L + t) * d, tmp + (size_t)t * D + h * d, (size_t)d * sizeof(f32));
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        f32 *ah = attn + (size_t)h * L * L, ol[64];
        for (int t = 0; t < L; ++t) {
            const f32 *qt = qb + (size_t)t * d; f32 *row = ah + (size_t)t * L, mx = (f32)-1e30;
            for (int j = 0; j <= t; ++j) {
                f32 dot = 0; const f32 *kj = kb + (size_t)j * d;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                row[j] = dot * scale; if (row[j] > mx) mx = row[j];
            }
            f32 sum = 0;
            for (int j = 0; j <= t; ++j) { row[j] = expf(row[j] - mx); sum += row[j]; }
            f32 is = (f32)1.0 / sum;
            for (int i = 0; i < d; ++i) ol[i] = 0;
            for (int j = 0; j <= t; ++j) {
                f32 w = row[j] * is; row[j] = w; const f32 *vj = vb + (size_t)j * d;
                for (int i = 0; i < d; ++i) ol[i] += w * vj[i];
            }
            memcpy(O_raw + (size_t)t * D + h * d, ol, (size_t)d * sizeof(f32));
        }
    }
    p7d_gemm_nt_fwd(O_raw, ly->Wo, NULL, Y, L, D, D);
}

static void rope_bwd(const P8bModel *mod, const P8bLayer *ly, const f32 *X, const f32 *dY, f32 *dX,
                     int L, int D, int H, const f32 *ws, f32 *gb) {
    int d = D / H, half_d = d / 2;
    f32 scale = (f32)1.0 / sqrtf((f32)d);
    const f32 *rcos = mod->rope_cos, *rsin = mod->rope_sin;
    const f32 *Q_h = ws, *K_h = Q_h + (size_t)L * D, *V_h = K_h + (size_t)L * D;
    const f32 *O_raw = V_h + (size_t)L * D, *attn = O_raw + (size_t)2 * L * D;
    f32 *dO = gb, *dQr = dO + (size_t)L * D, *dKr = dQr + (size_t)L * D, *dVr = dKr + (size_t)L * D;
    f32 *dKh = dVr + (size_t)L * D, *dVh = dKh + (size_t)L * D, *da_all = dVh + (size_t)L * D;
    memset(dO, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(O_raw, ly->Wo, dY, dO, gptr(mod, ly->Wo), NULL, L, D, D);
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        const f32 *qb = Q_h + (size_t)h * L * d, *kb = K_h + (size_t)h * L * d, *vb = V_h + (size_t)h * L * d;
        const f32 *ah = attn + (size_t)h * L * L;
        f32 *dkb = dKh + (size_t)h * L * d, *dvb = dVh + (size_t)h * L * d, *da = da_all + (size_t)h * L, dql[64];
        memset(dkb, 0, (size_t)L * d * sizeof(f32)); memset(dvb, 0, (size_t)L * d * sizeof(f32));
        for (int t = 0; t < L; ++t) {
            const f32 *row = ah + (size_t)t * L, *dot_o = dO + (size_t)t * D + h * d; f32 sa = 0;
            for (int j = 0; j <= t; ++j) {
                const f32 *vj = vb + (size_t)j * d; f32 *dvj = dvb + (size_t)j * d, w = row[j], dj = 0;
                for (int i = 0; i < d; ++i) { dj += dot_o[i] * vj[i]; dvj[i] += w * dot_o[i]; }
                da[j] = dj; sa += w * dj;
            }
            const f32 *qt = qb + (size_t)t * d;
            for (int i = 0; i < d; ++i) dql[i] = 0;
            for (int j = 0; j <= t; ++j) {
                f32 ds = row[j] * (da[j] - sa) * scale;
                const f32 *kj = kb + (size_t)j * d; f32 *dkj = dkb + (size_t)j * d;
                for (int i = 0; i < d; ++i) { dql[i] += ds * kj[i]; dkj[i] += ds * qt[i]; }
            }
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            f32 *dqd = dQr + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) { dqd[2*p] = ct[p]*dql[2*p] + st[p]*dql[2*p+1]; dqd[2*p+1] = -st[p]*dql[2*p] + ct[p]*dql[2*p+1]; }
        }
        for (int t = 0; t < L; ++t) {
            const f32 *ct = rcos + (size_t)t * half_d, *st = rsin + (size_t)t * half_d;
            const f32 *dks = dkb + (size_t)t * d; f32 *dkd = dKr + (size_t)t * D + h * d;
            for (int p = 0; p < half_d; ++p) { dkd[2*p] = ct[p]*dks[2*p] + st[p]*dks[2*p+1]; dkd[2*p+1] = -st[p]*dks[2*p] + ct[p]*dks[2*p+1]; }
            memcpy(dVr + (size_t)t * D + h * d, dvb + (size_t)t * d, (size_t)d * sizeof(f32));
        }
    }
    p7d_gemm_nt_bwd(X, ly->Wq, dQr, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dKr, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dVr, dX, gptr(mod, ly->Wv), NULL, L, D, D);
}

/* ---------- 1. Legacy KHL-v3 Baseline (exact cross-head wrap parity) ---------- */
static void khl_v3_fwd(const P8bLayer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws, f32 *state_out) {
    int d = D / H, dd = d * d, C = D / 2;
    f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    f32 *qt_b = k0 + (size_t)L * D, *kt_b = qt_b + (size_t)L * D, *q = kt_b + (size_t)L * D;
    f32 *k = q + (size_t)L * D, *v = k + (size_t)L * D, *uv = v + (size_t)L * D, *pv = uv + (size_t)L * D;
    f32 *qSv = pv + (size_t)L * D, *zv = qSv + (size_t)L * D, *okhl = zv + (size_t)L * D, *otot = okhl + (size_t)L * D;
    f32 *qi = otot + (size_t)L * D, *ki = qi + (size_t)L * H, *lam = ki + (size_t)L * H, *wg = lam + (size_t)L * H;
    f32 *gam = wg + (size_t)L * H, *tau = gam + (size_t)L * H, *eta = tau + (size_t)L * H, *sd = eta + (size_t)L * H;
    f32 *zsc = sd + (size_t)L * H, *S = zsc + (size_t)L * H, *Sm = S + (size_t)(L + 1) * H * dd;
    f32 *P = Sm + (size_t)L * H * dd, *Pt = P + (size_t)(L + 1) * H * dd, *Pm = Pt + (size_t)L * H * dd;
    f32 *lr = Pm + (size_t)L * H * dd, *li = lr + (size_t)(L + 1) * C;

    f32 rho_c = sig_f(ly->scalars[0]);
    const f32 *lap_a = ly->scalars + 1 + H, *lap_w = lap_a + C, *lap_m = lap_w + C;
    memset(c, 0, (size_t)D * sizeof(f32));
    for (int t = 0; t < L; ++t)
        for (int i = 0; i < D; ++i)
            c[(size_t)(t + 1) * D + i] = rho_c * c[(size_t)t * D + i] + ((f32)1.0 - rho_c) * X[(size_t)t * D + i];
    p7d_gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i = 0; i < (size_t)L * D; ++i) m[i] = tanhf(m[i]);
    p7d_gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D);
    p7d_gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D);
    p7d_gemm_nt_fwd(X, ly->Wv, NULL, v,  L, D, D);
    p7d_gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g2, ly->b_g2, wg,  L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau, L, H, D);
    for (size_t i = 0; i < (size_t)L * H; ++i) {
        lam[i] = sig_f(lam[i]); wg[i] = sig_f(wg[i]); gam[i] = sig_f(gam[i]); tau[i] = (f32)2.0 * sig_f(tau[i]);
    }
    for (int t = 0; t < L; ++t) {
        bind_norm_cross_fwd(q0 + (size_t)t * D, m + (size_t)t * D, qt_b + (size_t)t * D, q + (size_t)t * D, qi + (size_t)t * H, D, H, d);
        bind_norm_cross_fwd(k0 + (size_t)t * D, m + (size_t)t * D, kt_b + (size_t)t * D, k + (size_t)t * D, ki + (size_t)t * H, D, H, d);
    }
    memset(lr, 0, (size_t)C * sizeof(f32)); memset(li, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f(lap_a[ci]) + (f32)1e-4)), ar = r * cosf(lap_w[ci]), ai = r * sinf(lap_w[ci]), bs = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            f32 nr = ar * hr - ai * hi + bs * X[(size_t)t * D + 2 * ci];
            f32 ni = ai * hr + ar * hi + bs * X[(size_t)t * D + 2 * ci + 1];
            hr = nr; hi = ni; lr[(size_t)(t + 1) * C + ci] = hr; li[(size_t)(t + 1) * C + ci] = hi;
        }
    }
    f32 inv_d = (f32)1.0 / (f32)d;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = S + (size_t)h * dd, *P0 = P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
        for (int i = 0; i < d; ++i) { S0[i*d+i] = ly->scalars[1+h]; P0[i*d+i] = (f32)1.0; }
        for (int t = 0; t < L; ++t) {
            f32 lt = lam[(size_t)t*H+h], wt = wg[(size_t)t*H+h], gt = gam[(size_t)t*H+h], tt = tau[(size_t)t*H+h];
            const f32 *Sp = S + ((size_t)t*H+h)*dd, *Pp = P + ((size_t)t*H+h)*dd;
            f32 *Smc = Sm + ((size_t)t*H+h)*dd, *Sc = S + ((size_t)(t+1)*H+h)*dd;
            f32 *Ptc = Pt + ((size_t)t*H+h)*dd, *Pmc = Pm + ((size_t)t*H+h)*dd, *Pc = P + ((size_t)(t+1)*H+h)*dd;
            const f32 *kt = k + (size_t)t*D+h*d, *qt = q + (size_t)t*D+h*d, *vt = v + (size_t)t*D+h*d;
            f32 *ut = uv + (size_t)t*D+h*d, *pt = pv + (size_t)t*D+h*d, *qst = qSv + (size_t)t*D+h*d, *zt = zv + (size_t)t*D+h*d, *ok = okhl + (size_t)t*D+h*d;
            f32 alpha = 0;
            for (int i = 0; i < d; ++i) {
                f32 ua = 0, pa = 0;
                for (int j = 0; j < d; ++j) { f32 ptv = lt*Pp[i*d+j] + (i==j ? (f32)1.0-lt : (f32)0.0); Ptc[i*d+j] = ptv; ua += ptv*kt[j]; pa += Sp[i*d+j]*kt[j]; }
                ut[i] = ua; pt[i] = pa; alpha += kt[i]*ua;
            }
            f32 sdv = (f32)1.0 + wt*alpha, et = wt/sdv;
            sd[(size_t)t*H+h] = sdv; eta[(size_t)t*H+h] = et;
            for (int i = 0; i < d; ++i) {
                f32 e_et = (vt[i]-gt*pt[i])*et, u_et = ut[i]*et, qsa = 0, za = 0;
                for (int j = 0; j < d; ++j) { f32 smv = gt*Sp[i*d+j]+e_et*ut[j], pmv = Ptc[i*d+j]-u_et*ut[j]; Smc[i*d+j]=smv; Pmc[i*d+j]=pmv; qsa+=smv*kt[j]; za+=pmv*kt[j]; }
                qst[i] = qsa; zt[i] = za;
            }
            f32 zeta = 0; for (int i = 0; i < d; ++i) zeta += kt[i]*zt[i];
            zsc[(size_t)t*H+h] = zeta; f32 t2z = tt*tt*zeta;
            for (int i = 0; i < d; ++i) {
                f32 oa = 0;
                for (int j = 0; j < d; ++j) { f32 scv = Smc[i*d+j]-tt*qst[i]*kt[j]; Sc[i*d+j]=scv; Pc[i*d+j]=Pmc[i*d+j]-tt*(zt[i]*kt[j]+kt[i]*zt[j])+t2z*kt[i]*kt[j]; oa+=scv*qt[j]; }
                ok[i] = oa;
            }
            if (state_out) {
                f32 trP = 0, ssS = 0, ssO = 0;
                for (int i = 0; i < d; ++i) { trP += Pc[i*d+i]; ssO += ok[i]*ok[i]; for (int j = 0; j < d; ++j) ssS += Sc[i*d+j]*Sc[i*d+j]; }
                f32 *sr = state_out + (size_t)t*(3*H); sr[h] = trP*inv_d; sr[H+h] = sqrtf(ssS*inv_d+(f32)1e-6); sr[2*H+h] = sqrtf(ssO*inv_d+(f32)1e-6);
            }
        }
    }
    for (int t = 0; t < L; ++t)
        for (int ci = 0; ci < C; ++ci) {
            otot[(size_t)t*D+2*ci]   = okhl[(size_t)t*D+2*ci]   + lap_m[ci]*lr[(size_t)(t+1)*C+ci];
            otot[(size_t)t*D+2*ci+1] = okhl[(size_t)t*D+2*ci+1] + lap_m[ci]*li[(size_t)(t+1)*C+ci];
        }
    p7d_gemm_nt_fwd(otot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_v3_bwd(const P8bModel *mod, const P8bLayer *ly, const f32 *X, const f32 *dY, f32 *dX,
                       int L, int D, int H, const f32 *ws, f32 *gb, const f32 *st_in, const f32 *d_st) {
    int d = D / H, dd = d * d, C = D / 2;
    const f32 *c = ws, *m = c + (size_t)(L + 1) * D, *q0 = m + (size_t)L * D, *k0 = q0 + (size_t)L * D;
    const f32 *qt_b = k0 + (size_t)L * D, *kt_b = qt_b + (size_t)L * D, *q = kt_b + (size_t)L * D;
    const f32 *k = q + (size_t)L * D, *v = k + (size_t)L * D, *uv = v + (size_t)L * D, *pv = uv + (size_t)L * D;
    const f32 *qSv = pv + (size_t)L * D, *zv = qSv + (size_t)L * D, *okhl = zv + (size_t)L * D, *otot = okhl + (size_t)L * D;
    const f32 *qi = otot + (size_t)L * D, *ki = qi + (size_t)L * H, *lam = ki + (size_t)L * H, *wg = lam + (size_t)L * H;
    const f32 *gam = wg + (size_t)L * H, *tau = gam + (size_t)L * H, *eta = tau + (size_t)L * H, *sd = eta + (size_t)L * H;
    const f32 *zsc = sd + (size_t)L * H, *S = zsc + (size_t)L * H, *Sm = S + (size_t)(L + 1) * H * dd;
    const f32 *P = Sm + (size_t)L * H * dd, *Pt = P + (size_t)(L + 1) * H * dd, *Pm = Pt + (size_t)L * H * dd;
    const f32 *lr = Pm + (size_t)L * H * dd, *li = lr + (size_t)(L + 1) * C;

    f32 *do_t = gb, *dq = do_t + (size_t)L * D, *dk = dq + (size_t)L * D, *dv = dk + (size_t)L * D;
    f32 *dq0 = dv + (size_t)L * D, *dk0 = dq0 + (size_t)L * D, *dmr = dk0 + (size_t)L * D, *dci = dmr + (size_t)L * D;
    f32 *drl = dci + (size_t)L * D, *drw = drl + (size_t)L * H, *drg = drw + (size_t)L * H, *drt = drg + (size_t)L * H, *dSP = drt + (size_t)L * H;

    memset(do_t, 0, (size_t)L * D * sizeof(f32));
    p7d_gemm_nt_bwd(otot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a = ly->scalars + 1 + H, *lap_w = lap_a + C, *lap_m = lap_w + C;
    f32 *dla = dsc + 1 + H, *dlw = dla + C, *dlm = dlw + C;
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f(lap_a[ci]) + (f32)1e-4)), cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]);
        f32 ar = r*cw, ai = r*sw, bs = (f32)1.0 - r, dhr = 0, dhi = 0, dar = 0, dai = 0, dbs = 0, dm = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t*D, *xt = X + (size_t)t*D; f32 *dxt = dX + (size_t)t*D;
            f32 lrc = lr[(size_t)(t+1)*C+ci], lic = li[(size_t)(t+1)*C+ci], lrp = lr[(size_t)t*C+ci], lip = li[(size_t)t*C+ci];
            dm += dt[2*ci]*lrc + dt[2*ci+1]*lic;
            f32 gr = dhr + lap_m[ci]*dt[2*ci], gi = dhi + lap_m[ci]*dt[2*ci+1];
            dar += gr*lrp + gi*lip; dai += -gr*lip + gi*lrp; dbs += gr*xt[2*ci] + gi*xt[2*ci+1];
            dxt[2*ci] += gr*bs; dxt[2*ci+1] += gi*bs;
            dhr = ar*gr + ai*gi; dhi = -ai*gr + ar*gi;
        }
        dla[ci] += (dar*cw + dai*sw - dbs)*(-r)*sig_f(lap_a[ci]);
        dlw[ci] += -dar*r*sw + dai*r*cw; dlm[ci] += dm;
    }
    f32 inv_d = (f32)1.0 / (f32)d;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dS = dSP + (size_t)(2*h)*dd, *dP = dSP + (size_t)(2*h+1)*dd;
        memset(dS, 0, (size_t)dd*sizeof(f32)); memset(dP, 0, (size_t)dd*sizeof(f32));
        f32 dSml[1024], dPml[1024], dqS[64], dz[64], du[64], dpv[64], ev[64], dPkt[64], oe[64];
        for (int t = L - 1; t >= 0; --t) {
            f32 lt = lam[(size_t)t*H+h], wt = wg[(size_t)t*H+h], gt = gam[(size_t)t*H+h], tt = tau[(size_t)t*H+h];
            f32 et = eta[(size_t)t*H+h], sdv = sd[(size_t)t*H+h], zts = zsc[(size_t)t*H+h];
            const f32 *Sp = S+((size_t)t*H+h)*dd, *Smc = Sm+((size_t)t*H+h)*dd, *Sc = S+((size_t)(t+1)*H+h)*dd;
            const f32 *Pp = P+((size_t)t*H+h)*dd, *Ptc = Pt+((size_t)t*H+h)*dd, *Pmc = Pm+((size_t)t*H+h)*dd;
            const f32 *kt = k+(size_t)t*D+h*d, *qt = q+(size_t)t*D+h*d, *vt = v+(size_t)t*D+h*d;
            const f32 *ut = uv+(size_t)t*D+h*d, *pt = pv+(size_t)t*D+h*d, *qst = qSv+(size_t)t*D+h*d, *zvt = zv+(size_t)t*D+h*d;
            const f32 *ok = okhl+(size_t)t*D+h*d, *otg = do_t+(size_t)t*D+h*d;
            f32 *dqt = dq+(size_t)t*D+h*d, *dkt = dk+(size_t)t*D+h*d, *dvt = dv+(size_t)t*D+h*d;
            if (st_in && d_st) {
                const f32 *sr = st_in+(size_t)t*(3*H), *dsr = d_st+(size_t)t*(3*H);
                f32 cp = dsr[h]*inv_d, cs = (dsr[H+h]*inv_d)/sr[H+h], co = (dsr[2*H+h]*inv_d)/sr[2*H+h];
                for (int i = 0; i < d; ++i) { oe[i]=otg[i]+co*ok[i]; dP[i*d+i]+=cp; for (int j=0;j<d;++j) dS[i*d+j]+=cs*Sc[i*d+j]; }
            } else { for (int i = 0; i < d; ++i) oe[i] = otg[i]; }
            for (int j = 0; j < d; ++j) dqt[j] = 0;
            for (int i = 0; i < d; ++i) { f32 gi = oe[i]; for (int j=0;j<d;++j) { dqt[j]+=Sc[i*d+j]*gi; dS[i*d+j]+=gi*qt[j]; } }
            f32 dtau = 0, kdPk = 0, zdPk = 0, kdPz = 0;
            for (int i = 0; i < d; ++i) {
                f32 as = 0, ap = 0; for (int j=0;j<d;++j) { as+=dS[i*d+j]*kt[j]; ap+=dP[i*d+j]*kt[j]; }
                dqS[i] = -tt*as; dtau -= qst[i]*as; dPkt[i] = ap;
            }
            for (int i = 0; i < d; ++i) {
                kdPk += kt[i]*dPkt[i]; zdPk += zvt[i]*dPkt[i]; f32 col = 0;
                for (int r=0;r<d;++r) col += dP[r*d+i]*kt[r];
                dz[i] = -tt*(dPkt[i]+col); kdPz += col*zvt[i];
            }
            dtau += -(zdPk+kdPz) + (f32)2.0*tt*zts*kdPk;
            f32 dzeta = tt*tt*kdPk;
            drt[(size_t)t*H+h] = dtau*tt*((f32)1.0-(f32)0.5*tt);
            for (int j = 0; j < d; ++j) dkt[j] = 0;
            for (int i = 0; i < d; ++i) {
                f32 qsi=qst[i], zi=zvt[i], ki=kt[i];
                for (int j=0;j<d;++j) { f32 dpij=dP[i*d+j]; dkt[j]+=-tt*qsi*dS[i*d+j]+(-tt*zi+tt*tt*zts*ki)*dpij; dkt[i]+=(-tt*zvt[j]+tt*tt*zts*kt[j])*dpij; }
            }
            for (int i = 0; i < d; ++i) { dkt[i]+=dzeta*zvt[i]; dz[i]+=dzeta*kt[i]; }
            for (int i = 0; i < d; ++i) {
                for (int j=0;j<d;++j) { dSml[i*d+j]=dS[i*d+j]+dqS[i]*kt[j]; dPml[i*d+j]=dP[i*d+j]+dz[i]*kt[j]; dkt[j]+=dqS[i]*Smc[i*d+j]+dz[i]*Pmc[i*d+j]; }
            }
            f32 deta = 0, dgam = 0;
            for (int i = 0; i < d; ++i) { du[i]=0; dpv[i]=0; ev[i]=vt[i]-gt*pt[i]; }
            for (int i = 0; i < d; ++i) {
                f32 asu=0, apu=0; for (int j=0;j<d;++j) { asu+=dSml[i*d+j]*ut[j]; apu+=dPml[i*d+j]*ut[j]; dgam+=dSml[i*d+j]*Sp[i*d+j]; }
                deta += ev[i]*asu - ut[i]*apu; dvt[i]=et*asu; dpv[i]=-gt*et*asu; dgam-=pt[i]*et*asu; du[i]-=et*apu;
            }
            for (int i = 0; i < d; ++i) { f32 ee=et*ev[i], ue=et*ut[i]; for (int j=0;j<d;++j) du[j]+=ee*dSml[i*d+j]-ue*dPml[i*d+j]; }
            drg[(size_t)t*H+h] = dgam*gt*((f32)1.0-gt);
            f32 dwv = deta/(sdv*sdv), dalpha = -deta*et*et;
            drw[(size_t)t*H+h] = dwv*wt*((f32)1.0-wt);
            for (int i = 0; i < d; ++i) { dkt[i]+=dalpha*ut[i]; du[i]+=dalpha*kt[i]; }
            f32 dlv = 0;
            for (int i = 0; i < d; ++i) {
                for (int j=0;j<d;++j) {
                    dkt[j] += dpv[i]*Sp[i*d+j] + du[i]*Ptc[i*d+j];
                    f32 dptij = dPml[i*d+j] + du[i]*kt[j];
                    dlv += dptij*(Pp[i*d+j] - (i==j?(f32)1.0:(f32)0.0));
                    dS[i*d+j] = gt*dSml[i*d+j] + dpv[i]*kt[j];
                    dP[i*d+j] = lt*dptij;
                }
            }
            drl[(size_t)t*H+h] = dlv*lt*((f32)1.0-lt);
        }
        f32 tr = 0; for (int i = 0; i < d; ++i) tr += dS[i*d+i]; dsc[1+h] += tr;
    }
    f32 tmp_dvt[1024], dm_t[1024];
    for (int t = 0; t < L; ++t) {
        memset(dm_t, 0, (size_t)D*sizeof(f32));
        bind_norm_cross_bwd(q0+(size_t)t*D, m+(size_t)t*D, q+(size_t)t*D, qi+(size_t)t*H, dq+(size_t)t*D, dq0+(size_t)t*D, dm_t, tmp_dvt, D, H, d);
        bind_norm_cross_bwd(k0+(size_t)t*D, m+(size_t)t*D, k+(size_t)t*D, ki+(size_t)t*H, dk+(size_t)t*D, dk0+(size_t)t*D, dm_t, tmp_dvt, D, H, d);
        for (int i = 0; i < D; ++i) dmr[(size_t)t*D+i] = dm_t[i]*((f32)1.0 - m[(size_t)t*D+i]*m[(size_t)t*D+i]);
    }
    p7d_gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->W_g1, drl, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g2, drw, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g3, drg, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g4, drt, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);
    memset(dci, 0, (size_t)L*D*sizeof(f32));
    p7d_gemm_nt_bwd(c, ly->W_bind, dmr, dci, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c = sig_f(ly->scalars[0]), drho = 0, dcc[1024]; memset(dcc, 0, (size_t)D*sizeof(f32));
    for (int t = L - 1; t >= 0; --t) {
        for (int i = 0; i < D; ++i) {
            f32 g = dcc[i]; drho += g*(c[(size_t)t*D+i]-X[(size_t)t*D+i]); dX[(size_t)t*D+i] += g*((f32)1.0-rho_c); dcc[i] = g*rho_c + dci[(size_t)t*D+i];
        }
    }
    dsc[0] += drho*rho_c*((f32)1.0-rho_c);
}

/* ---------- 2. Unified Native KHL Engine for B1 (No-FFN Dual-Query), B2 (Native-v4), B3 (Surprise-Routed) ---------- */
typedef struct {
    f32 *q0, *q2_0, *k0, *qc, *q2c, *kc, *q, *q2, *k, *v;
    f32 *uv, *pv, *qSv, *zv, *o1, *o1n, *o2, *og_pre, *og, *otot, *surp_vec;
    f32 *qi, *q2i, *ki, *on_ir;
    f32 *lam, *wg, *gam, *tau, *eta, *sd, *zsc, *enorm, *ssurp;
    f32 *S, *Sm, *P, *Pt, *Pm, *lr, *li;
} NativeWs;

static NativeWs map_native_ws(f32 *ws, int L, int D, int H, int d) {
    int Dm = H * d, dd = d * d, C = D / 2;
    size_t tL = (size_t)L;
    NativeWs w;
    f32 *p = ws;
    w.q0 = p; p += tL*Dm; w.q2_0 = p; p += tL*Dm; w.k0 = p; p += tL*Dm;
    w.qc = p; p += tL*Dm; w.q2c  = p; p += tL*Dm; w.kc = p; p += tL*Dm;
    w.q  = p; p += tL*Dm; w.q2   = p; p += tL*Dm; w.k  = p; p += tL*Dm; w.v = p; p += tL*Dm;
    w.uv = p; p += tL*Dm; w.pv   = p; p += tL*Dm; w.qSv = p; p += tL*Dm; w.zv = p; p += tL*Dm;
    w.o1 = p; p += tL*Dm; w.o1n  = p; p += tL*Dm; w.o2 = p; p += tL*Dm;
    w.og_pre = p; p += tL*Dm; w.og = p; p += tL*Dm; w.otot = p; p += tL*Dm;
    w.surp_vec = p; p += tL*Dm;
    w.qi = p; p += tL*H; w.q2i = p; p += tL*H; w.ki = p; p += tL*H; w.on_ir = p; p += tL*H;
    w.lam = p; p += tL*H; w.wg = p; p += tL*H; w.gam = p; p += tL*H; w.tau = p; p += tL*H;
    w.eta = p; p += tL*H; w.sd = p; p += tL*H; w.zsc = p; p += tL*H;
    w.enorm = p; p += tL*H; w.ssurp = p; p += tL*H;
    w.S = p; p += (tL+1)*H*dd; w.Sm = p; p += tL*H*dd;
    w.P = p; p += (tL+1)*H*dd; w.Pt = p; p += tL*H*dd; w.Pm = p; p += tL*H*dd;
    w.lr = p; p += (tL+1)*C; w.li = p;
    return w;
}

static void khl_native_fwd(P8bArch arch, const P8bLayer *ly, const f32 *X, f32 *Y, f32 *r_out,
                           int L, int D, int H, int d, f32 *ws, f32 *state_out) {
    int Dm = H * d, dd = d * d, C = D / 2;
    int is_b1 = p8b_is_noffn(arch);
    int is_b3 = p8b_is_surp(arch);
    NativeWs w = map_native_ws(ws, L, D, H, d);
    const f32 *lap_a = ly->scalars + 1 + H, *lap_w = lap_a + C, *lap_m = lap_w + C;

    p7d_gemm_nt_fwd(X, ly->Wq, NULL, w.q0, L, Dm, D);
    if (is_b1) p7d_gemm_nt_fwd(X, ly->Wq2, NULL, w.q2_0, L, Dm, D);
    p7d_gemm_nt_fwd(X, ly->Wk, NULL, w.k0, L, Dm, D);
    p7d_gemm_nt_fwd(X, ly->Wv, NULL, w.v,  L, Dm, D);
    p7d_gemm_nt_fwd(X, ly->W_og, ly->b_og, w.og_pre, L, Dm, D);
    p7d_gemm_nt_fwd(X, ly->W_g1, ly->b_g1, w.lam, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g2, ly->b_g2, w.wg,  L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g3, ly->b_g3, w.gam, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g4, ly->b_g4, w.tau, L, H, D);

    for (size_t i = 0; i < (size_t)L * H; ++i) {
        w.lam[i] = sig_f(w.lam[i]);
        w.gam[i] = sig_f(w.gam[i]);
        w.tau[i] = (f32)2.0 * sig_f(w.tau[i]);
        if (!is_b3) w.wg[i] = sig_f(w.wg[i]);
    }

    dwconv4_norm_fwd(w.q0, ly->Kc_q, w.qc, w.q, w.qi, L, Dm, H, d);
    if (is_b1) dwconv4_norm_fwd(w.q2_0, ly->Kc_q2, w.q2c, w.q2, w.q2i, L, Dm, H, d);
    dwconv4_norm_fwd(w.k0, ly->Kc_k, w.kc, w.k, w.ki, L, Dm, H, d);

    memset(w.lr, 0, (size_t)C * sizeof(f32)); memset(w.li, 0, (size_t)C * sizeof(f32));
    for (int ci = 0; ci < C; ++ci) {
        f32 r = expf(-(softplus_f(lap_a[ci]) + (f32)1e-4)), ar = r*cosf(lap_w[ci]), ai = r*sinf(lap_w[ci]), bs = (f32)1.0 - r;
        f32 hr = 0, hi = 0;
        for (int t = 0; t < L; ++t) {
            f32 nr = ar*hr - ai*hi + bs*X[(size_t)t*D+2*ci];
            f32 ni = ai*hr + ar*hi + bs*X[(size_t)t*D+2*ci+1];
            hr = nr; hi = ni; w.lr[(size_t)(t+1)*C+ci] = hr; w.li[(size_t)(t+1)*C+ci] = hi;
        }
    }

    f32 inv_d = (f32)1.0 / (f32)d;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *S0 = w.S + (size_t)h * dd, *P0 = w.P + (size_t)h * dd;
        memset(S0, 0, (size_t)dd * sizeof(f32)); memset(P0, 0, (size_t)dd * sizeof(f32));
        for (int i = 0; i < d; ++i) { S0[i*d+i] = ly->scalars[1+h]; P0[i*d+i] = (f32)1.0; }
        f32 asurp = is_b3 ? ly->alpha_surp[h] : (f32)0.0;
        for (int t = 0; t < L; ++t) {
            f32 lt = w.lam[(size_t)t*H+h], gt = w.gam[(size_t)t*H+h], tt = w.tau[(size_t)t*H+h];
            const f32 *Sp = w.S+((size_t)t*H+h)*dd, *Pp = w.P+((size_t)t*H+h)*dd;
            f32 *Smc = w.Sm+((size_t)t*H+h)*dd, *Sc = w.S+((size_t)(t+1)*H+h)*dd;
            f32 *Ptc = w.Pt+((size_t)t*H+h)*dd, *Pmc = w.Pm+((size_t)t*H+h)*dd, *Pc = w.P+((size_t)(t+1)*H+h)*dd;
            const f32 *kt = w.k+(size_t)t*Dm+h*d, *qt = w.q+(size_t)t*Dm+h*d, *vt = w.v+(size_t)t*Dm+h*d;
            f32 *ut = w.uv+(size_t)t*Dm+h*d, *pt = w.pv+(size_t)t*Dm+h*d;
            f32 *qst = w.qSv+(size_t)t*Dm+h*d, *zt = w.zv+(size_t)t*Dm+h*d, *o1t = w.o1+(size_t)t*Dm+h*d;

            f32 alpha = 0;
            for (int i = 0; i < d; ++i) {
                f32 ua = 0, pa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 ptv = lt*Pp[i*d+j] + (i==j ? (f32)1.0-lt : (f32)0.0);
                    Ptc[i*d+j] = ptv; ua += ptv*kt[j]; pa += Sp[i*d+j]*kt[j];
                }
                ut[i] = ua; pt[i] = pa; alpha += kt[i]*ua;
            }
            f32 wt;
            f32 ev[64], s_surp = 0;
            f32 e2 = 0;
            for (int i = 0; i < d; ++i) { ev[i] = vt[i] - gt*pt[i]; e2 += ev[i]*ev[i]; }
            if (is_b3) {
                f32 en = sqrtf(e2 * inv_d + (f32)1e-6);
                s_surp = tanhf(en);
                w.enorm[(size_t)t*H+h] = en;
                w.ssurp[(size_t)t*H+h] = s_surp;
                wt = sig_f(w.wg[(size_t)t*H+h] + asurp * s_surp);
                w.wg[(size_t)t*H+h] = wt;
                f32 *sv = w.surp_vec + (size_t)t*Dm + h*d;
                for (int i = 0; i < d; ++i) sv[i] = s_surp * ev[i];
            } else {
                wt = w.wg[(size_t)t*H+h];
            }
            f32 sdv = (f32)1.0 + wt*alpha, et = wt/sdv;
            w.sd[(size_t)t*H+h] = sdv; w.eta[(size_t)t*H+h] = et;
            for (int i = 0; i < d; ++i) {
                f32 e_et = ev[i]*et, u_et = ut[i]*et, qsa = 0, za = 0;
                for (int j = 0; j < d; ++j) {
                    f32 smv = gt*Sp[i*d+j] + e_et*ut[j], pmv = Ptc[i*d+j] - u_et*ut[j];
                    Smc[i*d+j] = smv; Pmc[i*d+j] = pmv; qsa += smv*kt[j]; za += pmv*kt[j];
                }
                qst[i] = qsa; zt[i] = za;
            }
            f32 zeta = 0; for (int i = 0; i < d; ++i) zeta += kt[i]*zt[i];
            w.zsc[(size_t)t*H+h] = zeta; f32 t2z = tt*tt*zeta;
            const f32 *q2t = is_b1 ? (w.q2+(size_t)t*Dm+h*d) : NULL;
            f32 *o2t = is_b1 ? (w.o2+(size_t)t*Dm+h*d) : NULL;
            for (int i = 0; i < d; ++i) {
                f32 oa = 0, o2a = 0;
                for (int j = 0; j < d; ++j) {
                    f32 scv = Smc[i*d+j] - tt*qst[i]*kt[j];
                    Sc[i*d+j] = scv;
                    Pc[i*d+j] = Pmc[i*d+j] - tt*(zt[i]*kt[j] + kt[i]*zt[j]) + t2z*kt[i]*kt[j];
                    oa += scv*qt[j];
                    if (is_b1) o2a += scv*q2t[j];
                }
                o1t[i] = oa;
                if (is_b1) o2t[i] = o2a;
            }
            /* Per-head output RMSNorm */
            f32 ss = 0; for (int i = 0; i < d; ++i) ss += o1t[i]*o1t[i];
            f32 ir = (f32)1.0 / sqrtf(ss * inv_d + (f32)1e-5);
            w.on_ir[(size_t)t*H+h] = ir;
            f32 *on = w.o1n + (size_t)t*Dm + h*d;
            for (int i = 0; i < d; ++i) on[i] = o1t[i] * ir * ly->o_norm_g[h*d+i];

            if (state_out) {
                f32 trP = 0, ssS = 0, ssO = 0;
                for (int i = 0; i < d; ++i) { trP += Pc[i*d+i]; ssO += o1t[i]*o1t[i]; for (int j = 0; j < d; ++j) ssS += Sc[i*d+j]*Sc[i*d+j]; }
                f32 *sr = state_out + (size_t)t*(3*H); sr[h] = trP*inv_d; sr[H+h] = sqrtf(ssS*inv_d+(f32)1e-6); sr[2*H+h] = sqrtf(ssO*inv_d+(f32)1e-6);
            }
        }
    }

    /* Output gate (SiLU(og_pre [+ o2 for B1]) * o1n) + LTI Laplace on first 2*C channels */
    for (int t = 0; t < L; ++t) {
        for (int i = 0; i < Dm; ++i) {
            f32 gp = w.og_pre[(size_t)t*Dm+i] + (is_b1 ? w.o2[(size_t)t*Dm+i] : (f32)0.0);
            f32 g = gp * sig_f(gp);
            w.og[(size_t)t*Dm+i] = g;
            w.otot[(size_t)t*Dm+i] = w.o1n[(size_t)t*Dm+i] * g;
        }
        for (int ci = 0; ci < C && (2*ci + 1) < Dm; ++ci) {
            w.otot[(size_t)t*Dm+2*ci]   += lap_m[ci]*w.lr[(size_t)(t+1)*C+ci];
            w.otot[(size_t)t*Dm+2*ci+1] += lap_m[ci]*w.li[(size_t)(t+1)*C+ci];
        }
    }
    p7d_gemm_nt_fwd(w.otot, ly->Wo, NULL, Y, L, D, Dm);
    if (is_b3 && ly->W_surp && r_out) {
        p7d_gemm_nt_fwd(w.surp_vec, ly->W_surp, NULL, r_out, L, D, Dm);
    }
}

static void khl_native_bwd(const P8bModel *mod, P8bArch arch, const P8bLayer *ly,
                           const f32 *X, const f32 *dY, const f32 *dr_out, f32 *dX,
                           int L, int D, int H, int d, const f32 *ws, f32 *gb,
                           const f32 *st_in, const f32 *d_st) {
    int Dm = H * d, dd = d * d, C = D / 2;
    int is_b1 = p8b_is_noffn(arch);
    int is_b3 = p8b_is_surp(arch);
    NativeWs w = map_native_ws((f32 *)ws, L, D, H, d);

    f32 *do_t = gb, *do1n = do_t + (size_t)L*Dm, *dog_p = do1n + (size_t)L*Dm;
    f32 *do1 = dog_p + (size_t)L*Dm, *do2 = do1 + (size_t)L*Dm, *dsv = do2 + (size_t)L*Dm;
    f32 *dq = dsv + (size_t)L*Dm, *dq2 = dq + (size_t)L*Dm, *dk = dq2 + (size_t)L*Dm, *dv = dk + (size_t)L*Dm;
    f32 *dq0 = dv + (size_t)L*Dm, *dq2_0 = dq0 + (size_t)L*Dm, *dk0 = dq2_0 + (size_t)L*Dm;
    f32 *drl = dk0 + (size_t)L*Dm, *drw = drl + (size_t)L*H, *drg = drw + (size_t)L*H, *drt = drg + (size_t)L*H;
    f32 *dSP = drt + (size_t)L*H;

    memset(do_t, 0, (size_t)L*Dm*sizeof(f32));
    p7d_gemm_nt_bwd(w.otot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, Dm);

    if (is_b3 && ly->W_surp && dr_out) {
        memset(dsv, 0, (size_t)L*Dm*sizeof(f32));
        p7d_gemm_nt_bwd(w.surp_vec, ly->W_surp, dr_out, dsv, gptr(mod, ly->W_surp), NULL, L, D, Dm);
    } else {
        memset(dsv, 0, (size_t)L*Dm*sizeof(f32));
    }

    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a = ly->scalars + 1 + H, *lap_w = lap_a + C, *lap_m = lap_w + C;
    f32 *dla = dsc + 1 + H, *dlw = dla + C, *dlm = dlw + C;
    for (int ci = 0; ci < C && (2*ci + 1) < Dm; ++ci) {
        f32 r = expf(-(softplus_f(lap_a[ci]) + (f32)1e-4)), cw = cosf(lap_w[ci]), sw = sinf(lap_w[ci]);
        f32 ar = r*cw, ai = r*sw, bs = (f32)1.0 - r, dhr = 0, dhi = 0, dar = 0, dai = 0, dbs = 0, dm = 0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *dt = do_t + (size_t)t*Dm, *xt = X + (size_t)t*D; f32 *dxt = dX + (size_t)t*D;
            f32 lrc = w.lr[(size_t)(t+1)*C+ci], lic = w.li[(size_t)(t+1)*C+ci], lrp = w.lr[(size_t)t*C+ci], lip = w.li[(size_t)t*C+ci];
            dm += dt[2*ci]*lrc + dt[2*ci+1]*lic;
            f32 gr = dhr + lap_m[ci]*dt[2*ci], gi = dhi + lap_m[ci]*dt[2*ci+1];
            dar += gr*lrp + gi*lip; dai += -gr*lip + gi*lrp; dbs += gr*xt[2*ci] + gi*xt[2*ci+1];
            dxt[2*ci] += gr*bs; dxt[2*ci+1] += gi*bs;
            dhr = ar*gr + ai*gi; dhi = -ai*gr + ar*gi;
        }
        dla[ci] += (dar*cw + dai*sw - dbs)*(-r)*sig_f(lap_a[ci]);
        dlw[ci] += -dar*r*sw + dai*r*cw; dlm[ci] += dm;
    }

    /* Output SiLU gate backward */
    for (int t = 0; t < L; ++t) {
        for (int i = 0; i < Dm; ++i) {
            f32 g = do_t[(size_t)t*Dm+i];
            f32 gv = w.og[(size_t)t*Dm+i];
            do1n[(size_t)t*Dm+i] = g * gv;
            f32 dgate = g * w.o1n[(size_t)t*Dm+i];
            f32 gp = w.og_pre[(size_t)t*Dm+i] + (is_b1 ? w.o2[(size_t)t*Dm+i] : (f32)0.0);
            f32 s = sig_f(gp);
            f32 dgp = dgate * (s + gp * s * ((f32)1.0 - s));
            dog_p[(size_t)t*Dm+i] = dgp;
            do2[(size_t)t*Dm+i] = is_b1 ? dgp : (f32)0.0;
        }
    }
    p7d_gemm_nt_bwd(X, ly->W_og, dog_p, dX, gptr(mod, ly->W_og), gptr(mod, ly->b_og), L, Dm, D);

    f32 *don_g = gptr(mod, ly->o_norm_g);
    f32 inv_d = (f32)1.0 / (f32)d;
    /* Per-head output RMSNorm backward (accumulate don_g outside parallel loop or per-head disjoint) */
    for (int h = 0; h < H; ++h) {
        const f32 *gh = ly->o_norm_g + h*d; f32 *dgh = don_g + h*d;
        for (int t = 0; t < L; ++t) {
            const f32 *ot = w.o1 + (size_t)t*Dm + h*d, *dnt = do1n + (size_t)t*Dm + h*d;
            f32 *dot = do1 + (size_t)t*Dm + h*d, ir = w.on_ir[(size_t)t*H+h], dt = 0;
            for (int i = 0; i < d; ++i) { f32 u = ot[i]*ir; dt += (dnt[i]*gh[i])*u; dgh[i] += dnt[i]*u; }
            dt *= inv_d;
            for (int i = 0; i < d; ++i) { f32 u = ot[i]*ir; dot[i] = ir*(dnt[i]*gh[i] - u*dt); }
        }
    }

    f32 *da_surp = is_b3 ? gptr(mod, ly->alpha_surp) : NULL;
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h = 0; h < H; ++h) {
        f32 *dS = dSP + (size_t)(2*h)*dd, *dP = dSP + (size_t)(2*h+1)*dd;
        memset(dS, 0, (size_t)dd*sizeof(f32)); memset(dP, 0, (size_t)dd*sizeof(f32));
        f32 dSml[1024], dPml[1024], dqS[64], dz[64], du[64], dpv[64], ev[64], dPkt[64], oe[64], de_ex[64];
        f32 d_alpha_h = 0, asurp = is_b3 ? ly->alpha_surp[h] : (f32)0.0;

        for (int t = L - 1; t >= 0; --t) {
            f32 lt = w.lam[(size_t)t*H+h], wt = w.wg[(size_t)t*H+h], gt = w.gam[(size_t)t*H+h], tt = w.tau[(size_t)t*H+h];
            f32 et = w.eta[(size_t)t*H+h], sdv = w.sd[(size_t)t*H+h], zts = w.zsc[(size_t)t*H+h];
            const f32 *Sp = w.S+((size_t)t*H+h)*dd, *Smc = w.Sm+((size_t)t*H+h)*dd, *Sc = w.S+((size_t)(t+1)*H+h)*dd;
            const f32 *Pp = w.P+((size_t)t*H+h)*dd, *Ptc = w.Pt+((size_t)t*H+h)*dd, *Pmc = w.Pm+((size_t)t*H+h)*dd;
            const f32 *kt = w.k+(size_t)t*Dm+h*d, *qt = w.q+(size_t)t*Dm+h*d, *vt = w.v+(size_t)t*Dm+h*d;
            const f32 *q2t = is_b1 ? (w.q2+(size_t)t*Dm+h*d) : NULL;
            const f32 *ut = w.uv+(size_t)t*Dm+h*d, *pt = w.pv+(size_t)t*Dm+h*d, *qst = w.qSv+(size_t)t*Dm+h*d, *zvt = w.zv+(size_t)t*Dm+h*d;
            const f32 *ok = w.o1+(size_t)t*Dm+h*d, *otg = do1+(size_t)t*Dm+h*d;
            f32 *dqt = dq+(size_t)t*Dm+h*d, *dq2t = is_b1 ? (dq2+(size_t)t*Dm+h*d) : NULL;
            f32 *dkt = dk+(size_t)t*Dm+h*d, *dvt = dv+(size_t)t*Dm+h*d;

            if (st_in && d_st) {
                const f32 *sr = st_in+(size_t)t*(3*H), *dsr = d_st+(size_t)t*(3*H);
                f32 cp = dsr[h]*inv_d, cs = (dsr[H+h]*inv_d)/sr[H+h], co = (dsr[2*H+h]*inv_d)/sr[2*H+h];
                for (int i = 0; i < d; ++i) { oe[i]=otg[i]+co*ok[i]; dP[i*d+i]+=cp; for (int j=0;j<d;++j) dS[i*d+j]+=cs*Sc[i*d+j]; }
            } else { for (int i = 0; i < d; ++i) oe[i] = otg[i]; }

            for (int j = 0; j < d; ++j) { dqt[j] = 0; if (is_b1) dq2t[j] = 0; }
            const f32 *o2g = is_b1 ? (do2+(size_t)t*Dm+h*d) : NULL;
            for (int i = 0; i < d; ++i) {
                f32 gi = oe[i], g2i = is_b1 ? o2g[i] : (f32)0.0;
                for (int j = 0; j < d; ++j) {
                    dqt[j] += Sc[i*d+j]*gi;
                    dS[i*d+j] += gi*qt[j];
                    if (is_b1) { dq2t[j] += Sc[i*d+j]*g2i; dS[i*d+j] += g2i*q2t[j]; }
                }
            }

            f32 dtau = 0, kdPk = 0, zdPk = 0, kdPz = 0;
            for (int i = 0; i < d; ++i) {
                f32 as = 0, ap = 0; for (int j=0;j<d;++j) { as+=dS[i*d+j]*kt[j]; ap+=dP[i*d+j]*kt[j]; }
                dqS[i] = -tt*as; dtau -= qst[i]*as; dPkt[i] = ap;
            }
            for (int i = 0; i < d; ++i) {
                kdPk += kt[i]*dPkt[i]; zdPk += zvt[i]*dPkt[i]; f32 col = 0;
                for (int r=0;r<d;++r) col += dP[r*d+i]*kt[r];
                dz[i] = -tt*(dPkt[i]+col); kdPz += col*zvt[i];
            }
            dtau += -(zdPk+kdPz) + (f32)2.0*tt*zts*kdPk;
            f32 dzeta = tt*tt*kdPk;
            drt[(size_t)t*H+h] = dtau*tt*((f32)1.0-(f32)0.5*tt);
            for (int j = 0; j < d; ++j) dkt[j] = 0;
            for (int i = 0; i < d; ++i) {
                f32 qsi=qst[i], zi=zvt[i], ki=kt[i];
                for (int j=0;j<d;++j) { f32 dpij=dP[i*d+j]; dkt[j]+=-tt*qsi*dS[i*d+j]+(-tt*zi+tt*tt*zts*ki)*dpij; dkt[i]+=(-tt*zvt[j]+tt*tt*zts*kt[j])*dpij; }
            }
            for (int i = 0; i < d; ++i) { dkt[i]+=dzeta*zvt[i]; dz[i]+=dzeta*kt[i]; }
            for (int i = 0; i < d; ++i)
                for (int j=0;j<d;++j) { dSml[i*d+j]=dS[i*d+j]+dqS[i]*kt[j]; dPml[i*d+j]=dP[i*d+j]+dz[i]*kt[j]; dkt[j]+=dqS[i]*Smc[i*d+j]+dz[i]*Pmc[i*d+j]; }

            f32 deta = 0, dgam = 0;
            for (int i = 0; i < d; ++i) { du[i]=0; dpv[i]=0; ev[i]=vt[i]-gt*pt[i]; de_ex[i]=0; }
            for (int i = 0; i < d; ++i) {
                f32 asu=0, apu=0; for (int j=0;j<d;++j) { asu+=dSml[i*d+j]*ut[j]; apu+=dPml[i*d+j]*ut[j]; dgam+=dSml[i*d+j]*Sp[i*d+j]; }
                deta += ev[i]*asu - ut[i]*apu; dvt[i]=et*asu; dpv[i]=-gt*et*asu; dgam-=pt[i]*et*asu; du[i]-=et*apu;
            }
            for (int i = 0; i < d; ++i) { f32 ee=et*ev[i], ue=et*ut[i]; for (int j=0;j<d;++j) du[j]+=ee*dSml[i*d+j]-ue*dPml[i*d+j]; }

            f32 dwv = deta/(sdv*sdv), dalpha = -deta*et*et;
            f32 dw_logit = dwv * wt * ((f32)1.0 - wt);
            drw[(size_t)t*H+h] = dw_logit;

            if (is_b3) {
                f32 ss_v = w.ssurp[(size_t)t*H+h], en_v = w.enorm[(size_t)t*H+h];
                d_alpha_h += dw_logit * ss_v;
                f32 ds_s = dw_logit * asurp;
                if (ly->W_surp && dr_out) {
                    const f32 *dsvt = dsv + (size_t)t*Dm + h*d;
                    for (int i = 0; i < d; ++i) { ds_s += dsvt[i] * ev[i]; de_ex[i] = dsvt[i] * ss_v; }
                }
                f32 den = ds_s * ((f32)1.0 - ss_v * ss_v);
                f32 dc_e = (den * inv_d) / en_v;
                for (int i = 0; i < d; ++i) {
                    f32 detot = de_ex[i] + dc_e * ev[i];
                    dvt[i] += detot;
                    dpv[i] -= gt * detot;
                    dgam   -= pt[i] * detot;
                }
            }

            drg[(size_t)t*H+h] = dgam * gt * ((f32)1.0 - gt);
            for (int i = 0; i < d; ++i) { dkt[i]+=dalpha*ut[i]; du[i]+=dalpha*kt[i]; }
            f32 dlv = 0;
            for (int i = 0; i < d; ++i) {
                for (int j=0;j<d;++j) {
                    dkt[j] += dpv[i]*Sp[i*d+j] + du[i]*Ptc[i*d+j];
                    f32 dptij = dPml[i*d+j] + du[i]*kt[j];
                    dlv += dptij*(Pp[i*d+j] - (i==j?(f32)1.0:(f32)0.0));
                    dS[i*d+j] = gt*dSml[i*d+j] + dpv[i]*kt[j];
                    dP[i*d+j] = lt*dptij;
                }
            }
            drl[(size_t)t*H+h] = dlv*lt*((f32)1.0-lt);
        }
        f32 tr = 0; for (int i = 0; i < d; ++i) tr += dS[i*d+i]; dsc[1+h] += tr;
        if (is_b3) da_surp[h] += d_alpha_h;
    }

    f32 dvc_tmp[1024];
    dwconv4_norm_bwd(w.q0, ly->Kc_q, w.q, w.qi, dq, dq0, gptr(mod, ly->Kc_q), dvc_tmp, L, Dm, H, d);
    if (is_b1) dwconv4_norm_bwd(w.q2_0, ly->Kc_q2, w.q2, w.q2i, dq2, dq2_0, gptr(mod, ly->Kc_q2), dvc_tmp, L, Dm, H, d);
    dwconv4_norm_bwd(w.k0, ly->Kc_k, w.k, w.ki, dk, dk0, gptr(mod, ly->Kc_k), dvc_tmp, L, Dm, H, d);

    p7d_gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, Dm, D);
    if (is_b1) p7d_gemm_nt_bwd(X, ly->Wq2, dq2_0, dX, gptr(mod, ly->Wq2), NULL, L, Dm, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, Dm, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, Dm, D);
    p7d_gemm_nt_bwd(X, ly->W_g1, drl, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g2, drw, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g3, drg, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g4, drt, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);
}

/* ---------- Full Model Forward / Backward / AdamW ---------- */

typedef struct { f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2; } P8bActs;

static P8bActs get_acts(P8bModel *m, int l, int L) {
    int D = m->cfg.D; size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L;
    f32 *p = m->act_buf + (size_t)l * per_l; P8bActs a;
    a.x_in = p; p += (size_t)L*D; a.x_n1 = p; p += (size_t)L*D; a.inv1 = p; p += (size_t)L;
    a.seq_out = p; p += (size_t)L*D; a.x_mid = p; p += (size_t)L*D; a.x_n2 = p; p += (size_t)L*D; a.inv2 = p;
    return a;
}

double p8b_forward(P8bModel *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, H = m->cfg.H, d = m->cfg.d_mem, V = m->cfg.V;
    int has_ffn = (m->ffn_params_per_layer > 0);
    int need_state = (has_ffn && m->cfg.arch != P8B_ROPE_BASE && m->cfg.ffn.type == P7D_FFN_F2_STATE_GATED_BILINEAR);
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = has_ffn ? p7d_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L) : 0;
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    P8bActs a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t) memcpy(a0.x_in + (size_t)t*D, m->emb + (size_t)tokens[t]*D, (size_t)D*sizeof(f32));

    /* Reuse last chunk of act_buf for B3 cross-layer surprise residual if needed */
    f32 *r_tmp = m->act_buf + (size_t)m->cfg.n_layers * per_l_act + (size_t)L*D + (size_t)L*D + (size_t)L + (size_t)L*V;
    /* NOTE: allocate clean tiny r_next on stack/heap inside forward? Wait: act_buf had +64 tail, use r_tmp via malloc or separate field.
     * Better: store r_out straight into x_next directly! Before layer l+1 starts, x_next is zeroed? No, x_next is overwritten.
     * So save r_out into x_next first, then add! */

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P8bLayer *ly = &m->layers[l];
        P8bActs a = get_acts(m, l, L);
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        f32 *fws = has_ffn ? (m->ffn_buf + (size_t)l * per_l_ffn) : NULL;
        f32 *st  = (need_state && m->state_buf) ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in
                                                 : (m->act_buf + (size_t)m->cfg.n_layers * per_l_act);
        (void)r_tmp;
        rmsnorm_fwd_b(a.x_in, ly->gamma1, a.x_n1, a.inv1, L, D);
        if (m->cfg.arch == P8B_ROPE_BASE) {
            rope_fwd(m, ly, a.x_n1, a.seq_out, L, D, H, sws);
        } else if (m->cfg.arch == P8B_KHL_V3_BASE) {
            khl_v3_fwd(ly, a.x_n1, a.seq_out, L, D, H, sws, st);
        } else {
            f32 *rout = (p8b_is_surp(m->cfg.arch) && ly->W_surp) ? x_next : NULL;
            khl_native_fwd(m->cfg.arch, ly, a.x_n1, a.seq_out, rout, L, D, H, d, sws, st);
        }
        for (size_t i = 0; i < (size_t)L * D; ++i) a.x_mid[i] = a.x_in[i] + a.seq_out[i];

        if (has_ffn) {
            f32 *ffn_out = a.x_n2; /* Wait: save x_n2? No! Write to x_mid? No! Keep x_n2, use temp or r_out! */
            (void)ffn_out;
            /* Save rout safely: if rout == x_next, accumulate FFN into x_n2? No, need a.x_n2 for bwd!
             * Cleanest: stack/VLA or static helper buffer inside act_buf! Since we have r_tmp allocated in caller,
             * wait: for B3, add rout to x_next AFTER writing x_next! */
            rmsnorm_fwd_b(a.x_mid, ly->gamma2, a.x_n2, a.inv2, L, D);
            if (p8b_is_surp(m->cfg.arch) && ly->W_surp) {
                /* x_next currently holds rout! Save it in r_save[L*D] */
                f32 *r_save = (f32 *)malloc((size_t)L * D * sizeof(f32));
                memcpy(r_save, x_next, (size_t)L * D * sizeof(f32));
                p7d_ffn_fwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, x_next, L, fws);
                for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i] + r_save[i];
                free(r_save);
            } else {
                p7d_ffn_fwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, x_next, L, fws);
                for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
            }
        } else {
            if (p8b_is_surp(m->cfg.arch) && ly->W_surp) {
                for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
            } else {
                memcpy(x_next, a.x_mid, (size_t)L * D * sizeof(f32));
            }
        }
    }

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L*D, *inv_f = x_fn + (size_t)L*D, *logits = inv_f + (size_t)L;
    rmsnorm_fwd_b(x_final, m->gamma_final, x_fn, inv_f, L, D);
    p7d_gemm_nt_fwd(x_fn, m->W_head, m->b_head, logits, L, V, D);
    if (logits_out) memcpy(logits_out, logits, (size_t)L*V*sizeof(f32));
    if (!targets) return 0.0;
    double loss = 0.0; int nv = 0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] < 0) continue;
        const f32 *lt = logits + (size_t)t*V; f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0; for (int i = 0; i < V; ++i) sum += exp((double)(lt[i] - mx));
        loss += (double)(mx - lt[targets[t]]) + log(sum); nv++;
    }
    return nv > 0 ? loss / (double)nv : 0.0;
}

double p8b_forward_backward(P8bModel *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, H = m->cfg.H, d = m->cfg.d_mem, V = m->cfg.V;
    int has_ffn = (m->ffn_params_per_layer > 0);
    int need_state = (has_ffn && m->cfg.arch != P8B_ROPE_BASE && m->cfg.ffn.type == P7D_FFN_F2_STATE_GATED_BILINEAR);
    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = has_ffn ? p7d_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L) : 0;
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    p8b_forward(m, tokens, NULL, L, NULL);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L*D, *inv_f = x_fn + (size_t)L*D, *logits = inv_f + (size_t)L;

    int nv = 0; for (int t = 0; t < L; ++t) if (targets[t] >= 0) nv++;
    f32 ls = nv > 0 ? ((f32)1.0 / (f32)nv) : (f32)0.0;

    f32 *dX = m->grad_buf, *dTmp1 = dX + (size_t)L*D, *dTmp2 = dTmp1 + (size_t)L*D;
    f32 *dRnext = dTmp2 + (size_t)L*D;
    f32 *dLogits = dRnext + (size_t)L*D;
    f32 *dState = dLogits + (size_t)L*V;
    size_t st_sz = (m->cfg.ffn.state_dim > 0) ? ((size_t)L*(size_t)m->cfg.ffn.state_dim + 16) : 16;
    f32 *sub_gb = dState + st_sz;

    double ce = 0.0;
    for (int t = 0; t < L; ++t) {
        f32 *dlt = dLogits + (size_t)t*V;
        if (targets[t] < 0) { memset(dlt, 0, (size_t)V*sizeof(f32)); continue; }
        const f32 *lt = logits + (size_t)t*V; f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double sum = 0.0; for (int i = 0; i < V; ++i) { f32 e = expf(lt[i]-mx); dlt[i]=e; sum+=(double)e; }
        f32 is = (f32)(1.0 / sum);
        double pt = (double)dlt[targets[t]] * (double)is;
        ce += -log(pt > 1e-15 ? pt : 1e-15) * (double)ls;
        for (int i = 0; i < V; ++i) dlt[i] = (dlt[i]*is - (i==targets[t]?(f32)1.0:(f32)0.0)) * ls;
    }

    memset(dX, 0, (size_t)L*D*sizeof(f32));
    memset(dTmp1, 0, (size_t)L*D*sizeof(f32));
    p7d_gemm_nt_bwd(x_fn, m->W_head, dLogits, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
    rmsnorm_bwd_b(x_final, m->gamma_final, inv_f, dTmp1, dX, gptr(m, m->gamma_final), L, D);
    memset(dRnext, 0, (size_t)L*D*sizeof(f32));

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P8bLayer *ly = &m->layers[l];
        P8bActs a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        const f32 *fws = has_ffn ? (m->ffn_buf + (size_t)l * per_l_ffn) : NULL;
        const f32 *st  = (need_state && m->state_buf) ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *dst = need_state ? dState : NULL;

        memcpy(dTmp1, dX, (size_t)L*D*sizeof(f32));
        if (has_ffn) {
            memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
            if (dst) memset(dst, 0, (size_t)L*(size_t)m->cfg.ffn.state_dim*sizeof(f32));
            p7d_ffn_bwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, dX, dTmp2, dst, gptr(m, ly->ffn_params), L, fws, sub_gb);
            rmsnorm_bwd_b(a.x_mid, ly->gamma2, a.inv2, dTmp2, dTmp1, gptr(m, ly->gamma2), L, D);
        }

        memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
        if (m->cfg.arch == P8B_ROPE_BASE) {
            rope_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb);
        } else if (m->cfg.arch == P8B_KHL_V3_BASE) {
            khl_v3_bwd(m, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb, st, dst);
        } else {
            const f32 *dr_in = (p8b_is_surp(m->cfg.arch) && ly->W_surp) ? dRnext : NULL;
            khl_native_bwd(m, m->cfg.arch, ly, a.x_n1, dTmp1, dr_in, dTmp2, L, D, H, d, sws, sub_gb, st, dst);
        }
        memcpy(dX, dTmp1, (size_t)L*D*sizeof(f32));
        rmsnorm_bwd_b(a.x_in, ly->gamma1, a.inv1, dTmp2, dX, gptr(m, ly->gamma1), L, D);
        if (p8b_is_surp(m->cfg.arch)) memcpy(dRnext, dX, (size_t)L*D*sizeof(f32));
    }

    f32 *demb = gptr(m, m->emb);
    for (int t = 0; t < L; ++t) {
        f32 *de = demb + (size_t)tokens[t]*D;
        const f32 *dx = dX + (size_t)t*D;
        for (int i = 0; i < D; ++i) de[i] += dx[i];
    }
    return ce;
}

void p8b_adamw_step(P8bModel *m, float lr, float weight_decay, float clip_norm) {
    double g2 = 0.0;
    #pragma omp parallel for reduction(+:g2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i]; if (!isfinite(g)) g = 0; g2 += (double)g * (double)g;
    }
    f32 gn = (f32)sqrt(g2);
    f32 sc = (clip_norm > 0.0f && gn > (f32)clip_norm) ? ((f32)clip_norm / (gn + (f32)1e-8)) : (f32)1.0;
    m->adam_step++;
    const f32 b1 = (f32)0.9, b2 = (f32)0.999, eps = (f32)1e-8;
    f32 ib1 = (f32)1.0 / ((f32)1.0 - powf(b1, (f32)m->adam_step));
    f32 ib2 = (f32)1.0 / ((f32)1.0 - powf(b2, (f32)m->adam_step));
    int use_mask = (m->cfg.wd_zero_gates && m->no_wd_mask != NULL);
    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i]; if (!isfinite(g)) g = 0; g *= sc;
        f32 mt = b1*m->m_adam[i] + ((f32)1.0-b1)*g;
        f32 vt = b2*m->v_adam[i] + ((f32)1.0-b2)*g*g;
        m->m_adam[i] = mt; m->v_adam[i] = vt;
        f32 p = m->params[i];
        f32 wd = (use_mask && m->no_wd_mask[i]) ? (f32)0.0 : (f32)weight_decay;
        p -= (f32)lr * ((mt*ib1)/(sqrtf(vt*ib2)+eps) + wd*p);
        m->params[i] = p;
    }
}
