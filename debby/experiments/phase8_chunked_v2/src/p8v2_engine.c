#define _POSIX_C_SOURCE 200809L
#include "p8v2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline f32 sig_f32(f32 x) {
    if (x >= (f32)0.0) { f32 z = expf(-x); return (f32)1.0 / ((f32)1.0 + z); }
    f32 z = expf(x); return z / ((f32)1.0 + z);
}

static inline f32 softplus_f32(f32 x) {
    if (x > (f32)20.0) return x;
    if (x < (f32)-20.0) return expf(x);
    return logf((f32)1.0 + expf(x));
}

const char *p8v2_variant_name(P8v2Variant v) {
    switch (v) {
        case P8V2_COMBO_A_SWIGLU:   return "combo_a_swiglu";
        case P8V2_D2_V2_PAR50:      return "d2_v2_par50";
        case P8V2_D2_V2_PAR75:      return "d2_v2_par75";
        case P8V2_D12_MERGED_SIEVE: return "d12_merged_sieve";
        default:                    return "unknown";
    }
}

int p8v2_variant_from_name(const char *name, P8v2Variant *out) {
    for (int i = 0; i < P8V2_VARIANT_COUNT; ++i) {
        if (strcmp(name, p8v2_variant_name((P8v2Variant)i)) == 0) {
            *out = (P8v2Variant)i;
            return 1;
        }
    }
    return 0;
}

static P8v2Config make_base_cfg(P8v2Variant v, P8v2FfnConfig ffn, int V, int D, int H, int n_layers, int max_L) {
    P8v2Config c;
    memset(&c, 0, sizeof(c));
    c.variant = v;
    c.ffn = ffn;
    c.ffn.variant = v;
    c.ffn.D = D;
    c.ffn.H = H;
    c.ffn.state_dim = 3 * H;
    c.V = V;
    c.D = D;
    c.H = H;
    c.n_layers = n_layers;
    c.max_L = max_L;
    c.within_head_wrap = 1;
    c.use_rsln = 1;
    c.geo_mode = 1;
    c.gate_lr_mult = 3.0f;
    return c;
}

P8v2Config p8v2_cfg_books(P8v2Variant v) {
    P8v2FfnConfig f;
    memset(&f, 0, sizeof(f));
    if (v == P8V2_COMBO_A_SWIGLU) {
        f.d_ff = 256; /* 98,304 p/layer = 100.0% */
    } else if (v == P8V2_D2_V2_PAR50) {
        f.n_groups = 4; f.r_group = 60; /* 49,280 p/layer = 50.1% */
    } else if (v == P8V2_D2_V2_PAR75) {
        f.n_groups = 4; f.r_group = 92; /* 73,856 p/layer = 75.1% */
    } else {
        /* d12_merged_sieve: 25% hot butterfly (24,576p) + 8 cold slabs (73,728p stored / 18,432p active)
         * + router (1,224p) + unified state-coord (3,328p) = 102,856p stored (104.6%), 47,560p active (48.4%) */
        f.n_groups = 4; f.r_group = 32;
        f.n_chunks = 8; f.top_k = 2; f.r_chunk = 24; f.sieve_short = 4;
    }
    return make_base_cfg(v, f, 2048, 128, 8, 3, 528);
}

P8v2Config p8v2_cfg_passcode(P8v2Variant v) {
    P8v2FfnConfig f;
    memset(&f, 0, sizeof(f));
    if (v == P8V2_COMBO_A_SWIGLU) {
        f.d_ff = 128; /* 24,576 p/layer = 100.0% */
    } else if (v == P8V2_D2_V2_PAR50) {
        f.n_groups = 4; f.r_group = 30; /* 12,352 p/layer = 50.3% */
    } else if (v == P8V2_D2_V2_PAR75) {
        f.n_groups = 4; f.r_group = 46; /* 18,496 p/layer = 75.3% */
    } else {
        /* d12_merged_sieve: 26,088p stored, 12,264p active (49.9%) */
        f.n_groups = 4; f.r_group = 16;
        f.n_chunks = 8; f.top_k = 2; f.r_chunk = 12; f.sieve_short = 4;
    }
    return make_base_cfg(v, f, 260, 64, 4, 2, 544);
}

P8v2Config p8v2_cfg_s5(P8v2Variant v) {
    P8v2FfnConfig f;
    memset(&f, 0, sizeof(f));
    if (v == P8V2_COMBO_A_SWIGLU) {
        f.d_ff = 96; /* 18,432 p/layer = 100.0% */
    } else if (v == P8V2_D2_V2_PAR50) {
        f.n_groups = 4; f.r_group = 22; /* 9,280 p/layer = 50.3% */
    } else if (v == P8V2_D2_V2_PAR75) {
        f.n_groups = 4; f.r_group = 34; /* 13,888 p/layer = 75.3% */
    } else {
        /* d12_merged_sieve: 18,408p stored, 9,192p active (49.9%) */
        f.n_groups = 4; f.r_group = 12;
        f.n_chunks = 8; f.top_k = 2; f.r_chunk = 8; f.sieve_short = 4;
    }
    return make_base_cfg(v, f, 12, 64, 4, 2, 160);
}

P8v2Config p8v2_cfg_mini(P8v2Variant v) {
    P8v2FfnConfig f;
    memset(&f, 0, sizeof(f));
    if (v == P8V2_COMBO_A_SWIGLU) {
        f.d_ff = 16;
    } else if (v == P8V2_D2_V2_PAR50) {
        f.n_groups = 4; f.r_group = 6;
    } else if (v == P8V2_D2_V2_PAR75) {
        f.n_groups = 4; f.r_group = 10;
    } else {
        f.n_groups = 4; f.r_group = 4;
        f.n_chunks = 4; f.top_k = 2; f.r_chunk = 4; f.sieve_short = 3;
    }
    return make_base_cfg(v, f, 12, 16, 2, 2, 16);
}

/* ---------- Normalization Kernels: RMSNorm vs RSLN v1 ---------- */

static size_t norm_param_count(P8v2Config cfg) {
    return cfg.use_rsln ? 2ULL : (size_t)cfg.D;
}

static void norm_fwd_batch(int use_rsln, const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT p,
                           f32 *P8V2_RESTRICT Y, f32 *P8V2_RESTRICT cache, int L, int D) {
    if (!use_rsln) {
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
            f32 ir = (f32)1.0 / sqrtf(ss / (f32)D + (f32)1e-5);
            cache[t] = ir;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * p[i];
        }
    } else {
        f32 inv_D = (f32)1.0 / (f32)D;
        f32 g = p[0];
        f32 delta = softplus_f32(p[1]) + (f32)1e-7;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            f32 sa = (f32)0.0;
            for (int i = 0; i < D; ++i) sa += fabsf(xt[i]);
            f32 inv = (f32)1.0 / (delta + sa * inv_D);
            cache[t] = inv;
            f32 sc = g * inv;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * sc;
        }
    }
}

static void norm_bwd_batch(int use_rsln, const f32 *P8V2_RESTRICT X, const f32 *P8V2_RESTRICT p,
                           const f32 *P8V2_RESTRICT cache, const f32 *P8V2_RESTRICT dY,
                           f32 *P8V2_RESTRICT dX, f32 *P8V2_RESTRICT dp, int L, int D) {
    f32 inv_D = (f32)1.0 / (f32)D;
    if (!use_rsln) {
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D, ir = cache[t], dot = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                f32 u = xt[i] * ir;
                dot += (dyt[i] * p[i]) * u;
                dp[i] += dyt[i] * u;
            }
            dot *= inv_D;
            for (int i = 0; i < D; ++i) {
                f32 u = xt[i] * ir;
                dxt[i] += ir * (dyt[i] * p[i] - u * dot);
            }
        }
    } else {
        f32 g = p[0], sig_c = sig_f32(p[1]);
        f32 dg_acc = (f32)0.0, dc_acc = (f32)0.0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D, inv = cache[t];
            f32 dot = (f32)0.0;
            for (int i = 0; i < D; ++i) dot += dyt[i] * (xt[i] * inv);
            dg_acc += dot;
            f32 coeff = g * inv;
            dc_acc += -coeff * dot * sig_c;
            f32 dot_mean = dot * inv_D;
            for (int i = 0; i < D; ++i) {
                f32 sgn = (xt[i] > (f32)0.0) ? (f32)1.0 : ((xt[i] < (f32)0.0) ? (f32)-1.0 : (f32)0.0);
                dxt[i] += coeff * (dyt[i] - dot_mean * sgn);
            }
        }
        dp[0] += dg_acc;
        dp[1] += dc_acc;
    }
}

/* ---------- Context Key/Query Binding (Within-Head Wrap) ---------- */

static void bind_norm_fwd(int within_head, const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn,
                          int D, int H, int d) {
    if (!within_head) {
        for (int i = 0; i < D; ++i) {
            int ip = (i + 1 == D) ? 0 : (i + 1);
            vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
        }
    } else {
        for (int h = 0; h < H; ++h) {
            int base = h * d;
            for (int j = 0; j < d; ++j) {
                int i = base + j;
                int ip = base + ((j + 1 == d) ? 0 : (j + 1));
                vt[i] = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
            }
        }
    }
    for (int h = 0; h < H; ++h) {
        f32 ss = (f32)0.0;
        for (int i = 0; i < d; ++i) { f32 val = vt[h * d + i]; ss += val * val; }
        f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5);
        invn[h] = in;
        for (int i = 0; i < d; ++i) vo[h * d + i] = vt[h * d + i] * in;
    }
}

static void bind_norm_bwd(int within_head, const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                          const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt_tmp,
                          int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        f32 dot = (f32)0.0;
        for (int i = 0; i < d; ++i) dot += dvo[h * d + i] * vo[h * d + i];
        f32 in = invn[h];
        for (int i = 0; i < d; ++i) dvt_tmp[h * d + i] = in * (dvo[h * d + i] - vo[h * d + i] * dot);
    }
    memset(dv0, 0, (size_t)D * sizeof(f32));
    if (!within_head) {
        for (int i = 0; i < D; ++i) {
            int ip = (i + 1 == D) ? 0 : (i + 1);
            f32 g = dvt_tmp[i];
            dv0[i]  += g * ((f32)1.0 + m[i]);
            dv0[ip] += g * m[i];
            dm[i]   += g * (v0[i] + v0[ip]);
        }
    } else {
        for (int h = 0; h < H; ++h) {
            int base = h * d;
            for (int j = 0; j < d; ++j) {
                int i = base + j;
                int ip = base + ((j + 1 == d) ? 0 : (j + 1));
                f32 g = dvt_tmp[i];
                dv0[i]  += g * ((f32)1.0 + m[i]);
                dv0[ip] += g * m[i];
                dm[i]   += g * (v0[i] + v0[ip]);
            }
        }
    }
}

/* ---------- Parameter Counting & Model Lifecycle ---------- */

size_t p8v2_count_params(P8v2Config cfg) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, C = D / 2, V = (size_t)cfg.V;
    size_t np = norm_param_count(cfg);
    size_t ffn_p = p8v2_ffn_param_count(cfg.ffn);
    size_t layer_p = 2 * np + 5 * D * D + 4 * H * D + 4 * H + (1 + H + 3 * C) + ffn_p;
    return V * D + (size_t)cfg.n_layers * layer_p + np + V * D + V;
}

static size_t seq_layer_ws_floats(P8v2Config cfg, int L) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2, tL = (size_t)L;
    return (15 * tL + 1) * D + 9 * tL * H + (5 * tL + 2) * H * dd + 2 * (tL + 1) * C + 64;
}

static void mark_gate(P8v2Model *m, const f32 *ptr, size_t n) {
    size_t off = (size_t)(ptr - m->params);
    for (size_t i = 0; i < n; ++i) m->gate_mask[off + i] = 1;
}

static void init_norm(const P8v2Config *cfg, f32 *ptr, size_t np) {
    if (!cfg->use_rsln) {
        for (size_t i = 0; i < np; ++i) ptr[i] = (f32)1.0;
    } else {
        ptr[0] = (f32)1.0;
        ptr[1] = (f32)-2.0;
    }
}

void p8v2_model_init(P8v2Model *m, P8v2Config cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    cfg.ffn.state_dim = 3 * cfg.H;
    m->cfg = cfg;
    m->ffn_params_per_layer = p8v2_ffn_param_count(cfg.ffn);
    size_t np = norm_param_count(cfg);
    m->norm_params_total = (size_t)(2 * cfg.n_layers + 1) * np;
    m->n_params = p8v2_count_params(cfg);
    m->has_train = alloc_train;

    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->gate_mask = (uint8_t *)calloc(m->n_params, sizeof(uint8_t));
    }
    m->layers = (P8v2Layer *)calloc((size_t)cfg.n_layers, sizeof(P8v2Layer));

    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, C = D / 2, V = (size_t)cfg.V;
    size_t ffn_p = m->ffn_params_per_layer;
    f32 *p = m->params;
    m->emb = p; p += V * D;

    for (int l = 0; l < cfg.n_layers; ++l) {
        P8v2Layer *ly = &m->layers[l];
        ly->norm1 = p; p += np;
        ly->norm2 = p; p += np;
        ly->Wq = p; p += D * D;
        ly->Wk = p; p += D * D;
        ly->Wv = p; p += D * D;
        ly->Wo = p; p += D * D;
        ly->W_bind = p; p += D * D;
        ly->W_g1 = p; p += H * D; ly->b_g1 = p; p += H;
        ly->W_g2 = p; p += H * D; ly->b_g2 = p; p += H;
        ly->W_g3 = p; p += H * D; ly->b_g3 = p; p += H;
        ly->W_g4 = p; p += H * D; ly->b_g4 = p; p += H;
        ly->scalars = p; p += (1 + H + 3 * C);
        ly->ffn_params = (ffn_p > 0) ? p : NULL;
        p += ffn_p;
    }
    m->norm_final = p; p += np;
    m->W_head = p; p += V * D;
    m->b_head = p;

    uint64_t rng = seed ? seed : 42ULL;
    f32 s_d = (f32)1.0 / sqrtf((f32)D);
    f32 s_res = s_d / sqrtf((f32)2.0 * (f32)cfg.n_layers);

    p7d_init_mat(m->emb, V * D, &rng, (f32)0.25);
    for (int l = 0; l < cfg.n_layers; ++l) {
        P8v2Layer *ly = &m->layers[l];
        init_norm(&cfg, ly->norm1, np);
        init_norm(&cfg, ly->norm2, np);
        p7d_init_mat(ly->Wq, D * D, &rng, s_d);
        p7d_init_mat(ly->Wk, D * D, &rng, s_d);
        p7d_init_mat(ly->Wv, D * D, &rng, s_d);
        p7d_init_mat(ly->Wo, D * D, &rng, s_res);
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
        if (ffn_p > 0) p8v2_ffn_init(cfg.ffn, ly->ffn_params, &rng, cfg.n_layers);
        if (alloc_train && cfg.geo_mode) {
            mark_gate(m, ly->norm1, np);
            mark_gate(m, ly->norm2, np);
            mark_gate(m, ly->b_g1, H);
            mark_gate(m, ly->b_g2, H);
            mark_gate(m, ly->b_g3, H);
            mark_gate(m, ly->b_g4, H);
            mark_gate(m, ly->scalars, 1 + H + 3 * C);
        }
    }
    init_norm(&cfg, m->norm_final, np);
    if (alloc_train && cfg.geo_mode) mark_gate(m, m->norm_final, np);
    p7d_init_mat(m->W_head, V * D, &rng, s_d * (f32)0.5);

    size_t L = (size_t)cfg.max_L;
    size_t per_l_act = 5 * L * D + 2 * L;
    size_t act_cap = (size_t)cfg.n_layers * per_l_act + 2 * L * D + L + L * V + 64;
    m->act_buf = (f32 *)calloc(act_cap, sizeof(f32));
    m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * seq_layer_ws_floats(cfg, cfg.max_L), sizeof(f32));
    m->ffn_buf = (f32 *)calloc((size_t)cfg.n_layers * p8v2_ffn_ws_floats(cfg.ffn, cfg.max_L), sizeof(f32));
    m->state_buf = (f32 *)calloc((size_t)cfg.n_layers * L * (size_t)cfg.ffn.state_dim + 16, sizeof(f32));

    if (alloc_train) {
        size_t d = D / H, dd = d * d;
        size_t seq_g = 12 * L * D + 6 * H * dd + 8 * H * L + 2048;
        size_t ffn_g = p8v2_ffn_grad_ws_floats(cfg.ffn, cfg.max_L);
        size_t sub_g = (seq_g > ffn_g) ? seq_g : ffn_g;
        size_t st_g = L * (size_t)cfg.ffn.state_dim + 16;
        m->grad_buf = (f32 *)calloc(4 * L * D + L * V + st_g + sub_g + 1024, sizeof(f32));
    }
}

void p8v2_model_free(P8v2Model *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam); free(m->gate_mask);
    free(m->layers); free(m->act_buf); free(m->seq_buf); free(m->ffn_buf);
    free(m->state_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p8v2_model_zero_grad(P8v2Model *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P8v2Model *m, const f32 *ptr) {
    return m->grads + (ptr - m->params);
}

/* ---------- KHL-v3 Forward & Backward (Exact Live State Summary Coupling) ---------- */

static void khl_seq_fwd(int within_head, const P8v2Layer *ly, const f32 *X, f32 *Y,
                        int L, int D, int H, f32 *ws, f32 *state_out) {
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
        bind_norm_fwd(within_head, q0 + (size_t)t * D, m + (size_t)t * D, q_tilde + (size_t)t * D,
                      q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_norm_fwd(within_head, k0 + (size_t)t * D, m + (size_t)t * D, k_tilde + (size_t)t * D,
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
            f32 trP = (f32)0.0, ssS = (f32)0.0, ssO = (f32)0.0;
            for (int i = 0; i < d; ++i) {
                const f32 *sm_r = Sm + i * d, *pm_r = Pm + i * d; f32 *sc_r = Sc + i * d, *pc_r = Pc + i * d;
                f32 oa = 0;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sm_r[j] - tt * qst[i] * kt[j];
                    f32 pcv = pm_r[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j]) + t2_zeta * kt[i] * kt[j];
                    sc_r[j] = scv; pc_r[j] = pcv; oa += scv * qt[j];
                    if (state_out) ssS += scv * scv;
                }
                ok[i] = oa;
                if (state_out) {
                    trP += pc_r[i];
                    ssO += oa * oa;
                }
            }
            if (state_out) {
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

static void khl_seq_bwd(const P8v2Model *mod, int within_head, const P8v2Layer *ly, const f32 *X,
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

            f32 c_s = (f32)0.0;
            if (state_in && d_state) {
                const f32 *sr = state_in + (size_t)t * (3 * H);
                const f32 *dsr = d_state + (size_t)t * (3 * H);
                f32 c_p = dsr[h] * inv_d;
                c_s = (dsr[H + h] * inv_d) / sr[H + h];
                f32 c_o = (dsr[2 * H + h] * inv_d) / sr[2 * H + h];
                for (int i = 0; i < d; ++i) {
                    otg_eff[i] = otg[i] + c_o * ok[i];
                    dP[i * d + i] += c_p;
                }
            } else {
                for (int i = 0; i < d; ++i) otg_eff[i] = otg[i];
            }

            for (int j = 0; j < d; ++j) dqt[j] = 0;
            for (int i = 0; i < d; ++i) {
                f32 gi = otg_eff[i]; const f32 *sc_r = Sc + i * d; f32 *ds_r = dS + i * d;
                for (int j = 0; j < d; ++j) {
                    f32 scv = sc_r[j];
                    dqt[j] += scv * gi;
                    ds_r[j] += gi * qt[j] + c_s * scv;
                }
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
        bind_norm_bwd(within_head, q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                      q_invn + (size_t)t * H, dq + (size_t)t * D, dq0 + (size_t)t * D, dm_t, tmp_dvt, D, H, d);
        bind_norm_bwd(within_head, k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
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

/* ---------- Full Model Forward / Diagnostic Forward / Backward / Geo-AdamW ---------- */

typedef struct {
    f32 *x_in, *x_n1, *inv1, *seq_out, *x_mid, *x_n2, *inv2;
} P8v2Acts;

static P8v2Acts get_acts(P8v2Model *m, int l, int L) {
    int D = m->cfg.D;
    size_t per_l = 5 * (size_t)L * D + 2 * (size_t)L;
    f32 *p = m->act_buf + (size_t)l * per_l;
    P8v2Acts a;
    a.x_in = p; p += (size_t)L * D; a.x_n1 = p; p += (size_t)L * D; a.inv1 = p; p += (size_t)L;
    a.seq_out = p; p += (size_t)L * D; a.x_mid = p; p += (size_t)L * D;
    a.x_n2 = p; p += (size_t)L * D; a.inv2 = p;
    return a;
}

double p8v2_forward_diag(P8v2Model *m, const int *tokens, const int *targets, int L,
                         f32 *logits_out, f32 *x_fn_out, P8v2LayerGeom *geom_acc) {
    int D = m->cfg.D, H = m->cfg.H, V = m->cfg.V;
    int need_state = (m->cfg.variant != P8V2_COMBO_A_SWIGLU);

    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = p8v2_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L);
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    P8v2Acts a0 = get_acts(m, 0, L);
    for (int t = 0; t < L; ++t)
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P8v2Layer *ly = &m->layers[l];
        P8v2Acts a = get_acts(m, l, L);
        f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        f32 *fws = m->ffn_buf + (size_t)l * per_l_ffn;
        f32 *st  = need_state ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *x_next = (l + 1 < m->cfg.n_layers) ? get_acts(m, l + 1, L).x_in
                                                 : (m->act_buf + (size_t)m->cfg.n_layers * per_l_act);

        norm_fwd_batch(m->cfg.use_rsln, a.x_in, ly->norm1, a.x_n1, a.inv1, L, D);
        khl_seq_fwd(m->cfg.within_head_wrap, ly, a.x_n1, a.seq_out, L, D, H, sws, st);
        for (size_t i = 0; i < (size_t)L * D; ++i) a.x_mid[i] = a.x_in[i] + a.seq_out[i];

        norm_fwd_batch(m->cfg.use_rsln, a.x_mid, ly->norm2, a.x_n2, a.inv2, L, D);
        p8v2_ffn_fwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, x_next, L, fws);
        if (geom_acc && l < 8) {
            double g_sum = 0.0, c_sum = 0.0;
            for (int t = 0; t < L; ++t) {
                const f32 *xm = a.x_mid + (size_t)t * D;
                const f32 *df = x_next + (size_t)t * D;
                double nm = 0.0, nd = 0.0, dp = 0.0;
                for (int i = 0; i < D; ++i) {
                    nm += (double)xm[i] * (double)xm[i];
                    nd += (double)df[i] * (double)df[i];
                    dp += (double)xm[i] * (double)df[i];
                }
                double rm = sqrt(nm + 1e-12), rd = sqrt(nd + 1e-12);
                g_sum += rd / rm;
                c_sum += dp / (rm * rd);
            }
            geom_acc->ffn_gain[l] += g_sum / (double)L;
            geom_acc->ffn_cos[l]  += c_sum / (double)L;
        }
        for (size_t i = 0; i < (size_t)L * D; ++i) x_next[i] += a.x_mid[i];
    }

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    norm_fwd_batch(m->cfg.use_rsln, x_final, m->norm_final, x_fn, inv_f, L, D);
    if (x_fn_out) memcpy(x_fn_out, x_fn, (size_t)L * D * sizeof(f32));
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

double p8v2_forward(P8v2Model *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    return p8v2_forward_diag(m, tokens, targets, L, logits_out, NULL, NULL);
}

double p8v2_forward_backward(P8v2Model *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, H = m->cfg.H, V = m->cfg.V;
    int need_state = (m->cfg.variant != P8V2_COMBO_A_SWIGLU);

    size_t per_l_act = 5 * (size_t)L * D + 2 * (size_t)L;
    size_t per_l_seq = seq_layer_ws_floats(m->cfg, m->cfg.max_L);
    size_t per_l_ffn = p8v2_ffn_ws_floats(m->cfg.ffn, m->cfg.max_L);
    size_t per_l_st  = (size_t)m->cfg.max_L * (size_t)m->cfg.ffn.state_dim;

    p8v2_forward(m, tokens, NULL, L, NULL);

    f32 *x_final = m->act_buf + (size_t)m->cfg.n_layers * per_l_act;
    f32 *x_fn = x_final + (size_t)L * D, *inv_f = x_fn + (size_t)L * D, *logits = inv_f + (size_t)L;

    int n_valid = 0;
    for (int t = 0; t < L; ++t) if (targets[t] >= 0) n_valid++;
    f32 loss_scale = n_valid > 0 ? ((f32)1.0 / (f32)n_valid) : (f32)0.0;

    f32 *dX = m->grad_buf;
    f32 *dTmp1 = dX + (size_t)L * D;
    f32 *dTmp2 = dTmp1 + (size_t)L * D;
    f32 *dLogits = dTmp2 + (size_t)L * D;
    f32 *dState = dLogits + (size_t)L * V;
    size_t st_sz = (size_t)L * (size_t)m->cfg.ffn.state_dim + 16;
    f32 *sub_gb = dState + st_sz;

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
    norm_bwd_batch(m->cfg.use_rsln, x_final, m->norm_final, inv_f, dTmp1, dX, gptr(m, m->norm_final), L, D);

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P8v2Layer *ly = &m->layers[l];
        P8v2Acts a = get_acts(m, l, L);
        const f32 *sws = m->seq_buf + (size_t)l * per_l_seq;
        const f32 *fws = m->ffn_buf + (size_t)l * per_l_ffn;
        const f32 *st  = need_state ? (m->state_buf + (size_t)l * per_l_st) : NULL;
        f32 *dst       = need_state ? dState : NULL;

        memcpy(dTmp1, dX, (size_t)L * D * sizeof(f32));
        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        if (dst) memset(dst, 0, (size_t)L * (size_t)m->cfg.ffn.state_dim * sizeof(f32));
        p8v2_ffn_bwd(m->cfg.ffn, ly->ffn_params, a.x_n2, st, dX, dTmp2, dst,
                     gptr(m, ly->ffn_params), L, fws, sub_gb);
        norm_bwd_batch(m->cfg.use_rsln, a.x_mid, ly->norm2, a.inv2, dTmp2, dTmp1, gptr(m, ly->norm2), L, D);

        memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
        khl_seq_bwd(m, m->cfg.within_head_wrap, ly, a.x_n1, dTmp1, dTmp2, L, D, H, sws, sub_gb, st, dst);
        memcpy(dX, dTmp1, (size_t)L * D * sizeof(f32));
        norm_bwd_batch(m->cfg.use_rsln, a.x_in, ly->norm1, a.inv1, dTmp2, dX, gptr(m, ly->norm1), L, D);
    }

    f32 *demb = gptr(m, m->emb);
    for (int t = 0; t < L; ++t) {
        f32 *de = demb + (size_t)tokens[t] * D;
        const f32 *dx = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) de[i] += dx[i];
    }
    return ce_loss;
}

void p8v2_adamw_step(P8v2Model *m, float lr, float wd, float clip_norm) {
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
    f32 inv_bc1 = (f32)1.0 / ((f32)1.0 - powf(b1, (f32)m->adam_step));
    f32 inv_bc2 = (f32)1.0 / ((f32)1.0 - powf(b2, (f32)m->adam_step));
    f32 glr = (f32)(lr * (m->cfg.geo_mode ? m->cfg.gate_lr_mult : 1.0f));

    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i];
        if (!isfinite(g)) g = 0;
        g *= scale;
        f32 mt = b1 * m->m_adam[i] + ((f32)1.0 - b1) * g;
        f32 vt = b2 * m->v_adam[i] + ((f32)1.0 - b2) * g * g;
        m->m_adam[i] = mt; m->v_adam[i] = vt;
        f32 p = m->params[i];
        int is_g = (m->cfg.geo_mode && m->gate_mask && m->gate_mask[i]);
        f32 eff_lr = is_g ? glr : (f32)lr;
        f32 eff_wd = is_g ? (f32)0.0 : (f32)wd;
        p -= eff_lr * ((mt * inv_bc1) / (sqrtf(vt * inv_bc2) + eps) + eff_wd * p);
        m->params[i] = p;
    }
}
