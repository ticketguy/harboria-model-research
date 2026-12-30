#define _POSIX_C_SOURCE 200809L
#include "p8n_norm.h"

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

const char *p8n_mode_name(P8nMode mode) {
    switch (mode) {
        case P8N_RMSNORM:         return "N0_rmsnorm";
        case P8N_L1_SCALAR:       return "N1_l1_scalar";
        case P8N_RATIONAL_SOFT:   return "N2_rational_soft";
        case P8N_SPHERE_KHL:      return "N3_sphere_khl";
        case P8N_SPHERE_TIED:     return "N3b_sphere_tied";
        case P8N_EMA_ONLINE_NORM: return "N4_ema_online_norm";
        default:                  return "unknown";
    }
}

int p8n_mode_from_name(const char *name, P8nMode *out) {
    if (!name || !out) return 0;
    for (int i = 0; i < P8N_MODE_COUNT; ++i) {
        if (strcmp(name, p8n_mode_name((P8nMode)i)) == 0) {
            *out = (P8nMode)i;
            return 1;
        }
    }
    return 0;
}

int p8n_is_sphere(P8nMode mode) {
    return (mode == P8N_SPHERE_KHL || mode == P8N_SPHERE_TIED);
}

size_t p8n_norm_param_count(P8nMode mode, int D) {
    switch (mode) {
        case P8N_RMSNORM:         return (size_t)D;
        case P8N_L1_SCALAR:       return 1;
        case P8N_RATIONAL_SOFT:   return 2;
        case P8N_SPHERE_KHL:      return 1; /* logit_alpha per geodesic sublayer */
        case P8N_SPHERE_TIED:     return 1; /* logit_alpha per sublayer (+1 s_temp at head) */
        case P8N_EMA_ONLINE_NORM: return 2; /* g, logit_rho */
        default:                  return 0;
    }
}

/* ---------- Standalone Exported Norm Kernels ---------- */

void p8n_sphere_norm_fwd(const f32 *X, f32 *Y, f32 *inv_r, int L, int D) {
    /* Radius-sqrt(D) hypersphere (isomorphic to S^{D-1} via fixed 1/sqrt(D), rms = 1.0) */
    f32 R = sqrtf((f32)D);
    f32 eps_s = (f32)D * (f32)1e-5;
    for (int t = 0; t < L; ++t) {
        const f32 *xt = X + (size_t)t * D;
        f32 *yt = Y + (size_t)t * D;
        f32 ss = (f32)0.0;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        f32 ir = R / sqrtf(ss + eps_s);
        inv_r[t] = ir;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir;
    }
}

static void sphere_norm_bwd(const f32 *Y, const f32 *inv_r, const f32 *dY, f32 *dX, int L, int D) {
    f32 inv_D = (f32)1.0 / (f32)D;
    for (int t = 0; t < L; ++t) {
        const f32 *yt = Y + (size_t)t * D;
        const f32 *dyt = dY + (size_t)t * D;
        f32 *dxt = dX + (size_t)t * D;
        f32 ir = inv_r[t];
        f32 dot = (f32)0.0;
        for (int i = 0; i < D; ++i) dot += dyt[i] * yt[i];
        dot *= inv_D;
        for (int i = 0; i < D; ++i) dxt[i] += ir * (dyt[i] - yt[i] * dot);
    }
}

void p8n_sphere_step_fwd(const f32 *H, const f32 *F, const f32 *logit_alpha,
                         f32 *U, f32 *H_out, f32 *cache, int L, int D) {
    /* Geodesic interpolation on sphere: H_out = norm(H + alpha * (norm(F) - H))
     * cache layout: inv_f[L], inv_z[L] */
    f32 a = sig_f(logit_alpha[0]);
    f32 om_a = (f32)1.0 - a;
    f32 R = sqrtf((f32)D);
    f32 eps_s = (f32)D * (f32)1e-5;
    f32 *inv_f = cache;
    f32 *inv_z = cache + (size_t)L;

    for (int t = 0; t < L; ++t) {
        const f32 *ht = H + (size_t)t * D;
        const f32 *ft = F + (size_t)t * D;
        f32 *ut = U + (size_t)t * D;
        f32 *ot = H_out + (size_t)t * D;

        f32 ssf = (f32)0.0;
        for (int i = 0; i < D; ++i) ssf += ft[i] * ft[i];
        f32 irf = R / sqrtf(ssf + eps_s);
        inv_f[t] = irf;

        f32 ssz = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 ui = ft[i] * irf;
            ut[i] = ui;
            f32 zi = om_a * ht[i] + a * ui;
            ot[i] = zi;
            ssz += zi * zi;
        }
        f32 irz = R / sqrtf(ssz + eps_s);
        inv_z[t] = irz;
        for (int i = 0; i < D; ++i) ot[i] *= irz;
    }
}

static void sphere_step_bwd(const f32 *H, const f32 *U, const f32 *H_out,
                            const f32 *logit_alpha, const f32 *cache,
                            const f32 *dH_out, f32 *dH, f32 *dF, f32 *d_logit_alpha,
                            int L, int D) {
    f32 a = sig_f(logit_alpha[0]);
    f32 om_a = (f32)1.0 - a;
    f32 inv_D = (f32)1.0 / (f32)D;
    const f32 *inv_f = cache;
    const f32 *inv_z = cache + (size_t)L;
    f32 da_acc = (f32)0.0;
    f32 du_buf[1024];

    for (int t = 0; t < L; ++t) {
        const f32 *ht = H + (size_t)t * D;
        const f32 *ut = U + (size_t)t * D;
        const f32 *ot = H_out + (size_t)t * D;
        const f32 *dot_out = dH_out + (size_t)t * D;
        f32 *dht = dH + (size_t)t * D;
        f32 *dft = dF + (size_t)t * D;

        f32 irz = inv_z[t];
        f32 dot_z = (f32)0.0;
        for (int i = 0; i < D; ++i) dot_z += dot_out[i] * ot[i];
        dot_z *= inv_D;

        f32 dot_u = (f32)0.0;
        for (int i = 0; i < D; ++i) {
            f32 dzi = irz * (dot_out[i] - ot[i] * dot_z);
            da_acc += dzi * (ut[i] - ht[i]);
            dht[i] += dzi * om_a;
            f32 dui = dzi * a;
            du_buf[i] = dui;
            dot_u += dui * ut[i];
        }
        dot_u *= inv_D;
        f32 irf = inv_f[t];
        for (int i = 0; i < D; ++i) {
            dft[i] += irf * (du_buf[i] - ut[i] * dot_u);
        }
    }
    d_logit_alpha[0] += da_acc * a * om_a;
}

void p8n_norm_fwd_kernel(P8nMode mode, const f32 *X, const f32 *p, f32 *Y, f32 *cache, int L, int D) {
    f32 inv_D = (f32)1.0 / (f32)D;
    if (mode == P8N_RMSNORM) {
        const f32 *g = p;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
            f32 ir = (f32)1.0 / sqrtf(ss * inv_D + (f32)1e-5);
            cache[t] = ir;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
        }
    } else if (mode == P8N_L1_SCALAR) {
        f32 g = p[0];
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            f32 sa = (f32)0.0;
            for (int i = 0; i < D; ++i) sa += fabsf(xt[i]);
            f32 inv = (f32)1.0 / (sa * inv_D + (f32)1e-5);
            cache[t] = inv;
            f32 sc = g * inv;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * sc;
        }
    } else if (mode == P8N_RATIONAL_SOFT) {
        f32 g = p[0];
        f32 delta = softplus_f(p[1]) + (f32)1e-7;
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
    } else if (mode == P8N_EMA_ONLINE_NORM) {
        /* cache layout: v[L+1] (v[0]=1.0), inv[L], m[L] */
        f32 g = p[0];
        f32 rho = sig_f(p[1]);
        f32 om_rho = (f32)1.0 - rho;
        f32 *v_arr = cache;
        f32 *inv_arr = cache + (size_t)(L + 1);
        f32 *m_arr = inv_arr + (size_t)L;
        v_arr[0] = (f32)1.0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D;
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
            f32 mt = ss * inv_D;
            m_arr[t] = mt;
            f32 vt = rho * v_arr[t] + om_rho * mt;
            v_arr[t + 1] = vt;
            f32 inv = (f32)1.0 / sqrtf(vt + (f32)1e-5);
            inv_arr[t] = inv;
            f32 sc = g * inv;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * sc;
        }
    } else {
        p8n_sphere_norm_fwd(X, Y, cache, L, D);
    }
}

void p8n_norm_bwd_kernel(P8nMode mode, const f32 *X, const f32 *p, const f32 *cache,
                         const f32 *dY, f32 *dX, f32 *dp, int L, int D) {
    f32 inv_D = (f32)1.0 / (f32)D;
    if (mode == P8N_RMSNORM) {
        const f32 *g = p;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D, ir = cache[t], dot = (f32)0.0;
            for (int i = 0; i < D; ++i) {
                f32 u = xt[i] * ir;
                dot += (dyt[i] * g[i]) * u;
                dp[i] += dyt[i] * u;
            }
            dot *= inv_D;
            for (int i = 0; i < D; ++i) {
                f32 u = xt[i] * ir;
                dxt[i] += ir * (dyt[i] * g[i] - u * dot);
            }
        }
    } else if (mode == P8N_L1_SCALAR) {
        f32 g = p[0], dg_acc = (f32)0.0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D, inv = cache[t];
            f32 dot = (f32)0.0;
            for (int i = 0; i < D; ++i) dot += dyt[i] * (xt[i] * inv);
            dg_acc += dot;
            f32 coeff = g * inv;
            f32 dot_mean = dot * inv_D;
            for (int i = 0; i < D; ++i) {
                f32 sgn = (xt[i] > (f32)0.0) ? (f32)1.0 : ((xt[i] < (f32)0.0) ? (f32)-1.0 : (f32)0.0);
                dxt[i] += coeff * (dyt[i] - dot_mean * sgn);
            }
        }
        dp[0] += dg_acc;
    } else if (mode == P8N_RATIONAL_SOFT) {
        f32 g = p[0], sig_c = sig_f(p[1]);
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
    } else if (mode == P8N_EMA_ONLINE_NORM) {
        f32 g = p[0], rho = sig_f(p[1]), om_rho = (f32)1.0 - rho;
        const f32 *v_arr = cache;
        const f32 *inv_arr = cache + (size_t)(L + 1);
        const f32 *m_arr = inv_arr + (size_t)L;
        f32 dg_acc = (f32)0.0, drho_acc = (f32)0.0, dv_next = (f32)0.0;
        for (int t = L - 1; t >= 0; --t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D;
            f32 inv = inv_arr[t];
            f32 dot_dx = (f32)0.0;
            for (int i = 0; i < D; ++i) dot_dx += dyt[i] * xt[i];
            dg_acc += dot_dx * inv;
            f32 dy_scale = g * inv;
            f32 d_inv = g * dot_dx;
            f32 dv_t = dv_next + d_inv * ((f32)-0.5 * inv * inv * inv);
            drho_acc += dv_t * (v_arr[t] - m_arr[t]);
            f32 dx_scale = ((f32)2.0 * inv_D) * (dv_t * om_rho);
            for (int i = 0; i < D; ++i) dxt[i] += dy_scale * dyt[i] + dx_scale * xt[i];
            dv_next = dv_t * rho;
        }
        dp[0] += dg_acc;
        dp[1] += drho_acc * rho * om_rho;
    }
}

/* ---------- Fixed Within-Head Cyclic Shift Binding (exact KHL-v3 parity) ---------- */
static void bind_within_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn, int H, int d) {
    for (int h = 0; h < H; ++h) {
        int base = h * d; f32 ss = (f32)0.0;
        for (int j = 0; j < d; ++j) {
            int i = base + j, ip = base + ((j + 1 == d) ? 0 : (j + 1));
            f32 val = v0[i] * ((f32)1.0 + m[i]) + v0[ip] * m[i];
            vt[i] = val; ss += val * val;
        }
        f32 in = (f32)1.0 / sqrtf(ss + (f32)1e-5); invn[h] = in;
        for (int j = 0; j < d; ++j) vo[base + j] = vt[base + j] * in;
    }
}

static void bind_within_bwd(const f32 *v0, const f32 *m, const f32 *vo, const f32 *invn,
                            const f32 *dvo, f32 *dv0, f32 *dm, f32 *dvt, int D, int H, int d) {
    for (int h = 0; h < H; ++h) {
        int base = h * d; f32 dot = (f32)0.0;
        for (int j = 0; j < d; ++j) dot += dvo[base + j] * vo[base + j];
        f32 in = invn[h];
        for (int j = 0; j < d; ++j) dvt[base + j] = in * (dvo[base + j] - vo[base + j] * dot);
    }
    memset(dv0, 0, (size_t)D * sizeof(f32));
    for (int h = 0; h < H; ++h) {
        int base = h * d;
        for (int j = 0; j < d; ++j) {
            int i = base + j, ip = base + ((j + 1 == d) ? 0 : (j + 1));
            f32 g = dvt[i];
            dv0[i] += g * ((f32)1.0 + m[i]); dv0[ip] += g * m[i]; dm[i] += g * (v0[i] + v0[ip]);
        }
    }
}

size_t p8n_count_params(P8nConfig cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D, F = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    size_t norm_p = p8n_norm_param_count(cfg.mode, cfg.D);
    size_t lyr = 2 * norm_p + 5 * D * D + 4 * H * D + 4 * H + (1 + H + 3 * C) + 3 * F * D;
    size_t tot = V * D + (size_t)cfg.n_layers * lyr;
    if (!p8n_is_sphere(cfg.mode)) tot += norm_p;
    if (cfg.mode == P8N_SPHERE_TIED) tot += 1 + V; /* s_temp + b_head */
    else tot += V * D + V;                         /* W_head + b_head */
    return tot;
}

static size_t seq_ws_sz(P8nConfig cfg) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2, L = (size_t)cfg.max_L;
    return (15 * L + 1) * D + 9 * L * H + (5 * L + 2) * H * dd + 2 * (L + 1) * C + 64;
}

static void mark_gate(P8nModel *m, const f32 *ptr, size_t n) {
    if (!m->gate_mask || !ptr || n == 0) return;
    memset(m->gate_mask + (ptr - m->params), 1, n);
}

static void init_norm_params(P8nModel *m, f32 *ptr, size_t np) {
    P8nMode mode = m->cfg.mode;
    size_t D = (size_t)m->cfg.D;
    if (mode == P8N_RMSNORM) {
        for (size_t i = 0; i < D; ++i) ptr[i] = (f32)1.0;
    } else if (mode == P8N_L1_SCALAR) {
        ptr[0] = (f32)1.0;
    } else if (mode == P8N_RATIONAL_SOFT) {
        ptr[0] = (f32)1.0;
        ptr[1] = (f32)-2.0; /* softplus(-2) = 0.1269 */
    } else if (mode == P8N_EMA_ONLINE_NORM) {
        ptr[0] = (f32)1.0;
        ptr[1] = (f32)2.1972245773362196; /* sigmoid = 0.90 */
    }
    mark_gate(m, ptr, np);
}

void p8n_model_init(P8nModel *m, P8nConfig cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    m->n_params = p8n_count_params(cfg);
    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->gate_mask = (uint8_t *)calloc(m->n_params, sizeof(uint8_t));
    }
    m->layers = (P8nLayer *)calloc((size_t)cfg.n_layers, sizeof(P8nLayer));

    int is_sph = p8n_is_sphere(cfg.mode);
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D, F = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    size_t np = p8n_norm_param_count(cfg.mode, cfg.D);
    f32 *p = m->params;
    m->emb = p; p += V * D;
    for (int l = 0; l < cfg.n_layers; ++l) {
        P8nLayer *ly = &m->layers[l];
        if (is_sph) { ly->alpha1 = p; p += 1; ly->alpha2 = p; p += 1; }
        else { ly->norm1 = p; p += np; ly->norm2 = p; p += np; }
        ly->Wq = p; p += D * D; ly->Wk = p; p += D * D; ly->Wv = p; p += D * D; ly->Wo = p; p += D * D; ly->W_bind = p; p += D * D;
        ly->W_g1 = p; p += H * D; ly->b_g1 = p; p += H;
        ly->W_g2 = p; p += H * D; ly->b_g2 = p; p += H;
        ly->W_g3 = p; p += H * D; ly->b_g3 = p; p += H;
        ly->W_g4 = p; p += H * D; ly->b_g4 = p; p += H;
        ly->scalars = p; p += (1 + H + 3 * C);
        ly->W1 = p; p += F * D; ly->W3 = p; p += F * D; ly->W2 = p; p += D * F;
    }
    if (!is_sph) { m->norm_final = p; p += np; }
    if (cfg.mode == P8N_SPHERE_TIED) {
        m->s_temp = p; p += 1;
        m->b_head = p; p += V;
    } else {
        m->W_head = p; p += V * D;
        m->b_head = p; p += V;
    }
    if ((size_t)(p - m->params) != m->n_params) {
        fprintf(stderr, "FATAL: p8n param count mismatch %zu vs %zu\n", (size_t)(p - m->params), m->n_params);
        abort();
    }

    uint64_t rng = seed ? seed : 42ULL;
    f32 sd = (f32)1.0 / sqrtf((f32)D), sf = (f32)1.0 / sqrtf((f32)F);
    f32 sr = sd / sqrtf((f32)2.0 * (f32)cfg.n_layers), srf = sf / sqrtf((f32)2.0 * (f32)cfg.n_layers);
    p7d_init_mat(m->emb, V * D, &rng, (f32)0.25);

    for (int l = 0; l < cfg.n_layers; ++l) {
        P8nLayer *ly = &m->layers[l];
        if (is_sph) {
            ly->alpha1[0] = (f32)-1.0986122886681098; /* sigmoid = 0.25 */
            ly->alpha2[0] = (f32)-1.0986122886681098;
            mark_gate(m, ly->alpha1, 1);
            mark_gate(m, ly->alpha2, 1);
        } else {
            init_norm_params(m, ly->norm1, np);
            init_norm_params(m, ly->norm2, np);
        }
        p7d_init_mat(ly->Wq, D * D, &rng, sd); p7d_init_mat(ly->Wk, D * D, &rng, sd);
        p7d_init_mat(ly->Wv, D * D, &rng, sd); p7d_init_mat(ly->Wo, D * D, &rng, sr);
        p7d_init_mat(ly->W_bind, D * D, &rng, sd * (f32)0.5);
        p7d_init_mat(ly->W_g1, H * D, &rng, sd * (f32)0.5); p7d_init_mat(ly->W_g2, H * D, &rng, sd * (f32)0.5);
        p7d_init_mat(ly->W_g3, H * D, &rng, sd * (f32)0.5); p7d_init_mat(ly->W_g4, H * D, &rng, sd * (f32)0.5);
        for (size_t h = 0; h < H; ++h) {
            ly->b_g1[h] = (f32)2.5; ly->b_g2[h] = (f32)0.0; ly->b_g3[h] = (f32)3.0; ly->b_g4[h] = (f32)0.0;
        }
        mark_gate(m, ly->b_g1, H); mark_gate(m, ly->b_g2, H); mark_gate(m, ly->b_g3, H); mark_gate(m, ly->b_g4, H);
        ly->scalars[0] = (f32)0.0;
        for (size_t h = 0; h < H; ++h) ly->scalars[1 + h] = (f32)0.2;
        for (size_t ci = 0; ci < C; ++ci) {
            f32 frac = (f32)ci / (f32)(C > 1 ? C - 1 : 1);
            ly->scalars[1 + H + ci] = (f32)(-3.0 + 3.5 * (double)frac);
            ly->scalars[1 + H + C + ci] = (f32)(0.1 + 1.2 * (double)frac);
            ly->scalars[1 + H + 2 * C + ci] = (f32)0.25;
        }
        mark_gate(m, ly->scalars, 1 + H + 3 * C);
        p7d_init_mat(ly->W1, F * D, &rng, sd); p7d_init_mat(ly->W3, F * D, &rng, sd); p7d_init_mat(ly->W2, D * F, &rng, srf);
    }
    if (!is_sph) init_norm_params(m, m->norm_final, np);
    if (cfg.mode == P8N_SPHERE_TIED) {
        m->s_temp[0] = (f32)2.302585092994046; /* exp(s) = 10.0 */
        mark_gate(m, m->s_temp, 1);
    } else {
        p7d_init_mat(m->W_head, V * D, &rng, sd * (f32)0.5);
    }

    size_t L = (size_t)cfg.max_L;
    size_t per_l_act = 6 * L * D + 6 * L + 2;
    size_t head_extra = 2 * L * D + 3 * L + 1 + L * V + (cfg.mode == P8N_SPHERE_TIED ? (V * D + V) : 0);
    m->act_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_act + head_extra + 256, sizeof(f32));
    m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * seq_ws_sz(cfg), sizeof(f32));
    m->ffn_buf = (f32 *)calloc((size_t)cfg.n_layers * 3 * L * F + 64, sizeof(f32));
    if (alloc_train) {
        size_t d = D / H, dd = d * d;
        size_t sg = 12 * L * D + 6 * H * dd + 8 * H * L + 2048;
        size_t fg = 3 * L * F + 2 * L * D + 256;
        size_t sub = sg > fg ? sg : fg;
        size_t tied_g = (cfg.mode == P8N_SPHERE_TIED) ? (V * D + L * V) : 0;
        m->grad_buf = (f32 *)calloc(4 * L * D + L * V + tied_g + sub + 2048, sizeof(f32));
    }
}

void p8n_model_free(P8nModel *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam); free(m->gate_mask);
    free(m->layers); free(m->act_buf); free(m->seq_buf); free(m->ffn_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}

void p8n_model_zero_grad(P8nModel *m) {
    if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32));
}

static inline f32 *gptr(const P8nModel *m, const f32 *p) { return m->grads + (p - m->params); }

/* ---------- KHL-v3 (within-head wrap) & SwiGLU ---------- */
static void khl_within_fwd(const P8nLayer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
    int d = D / H, dd = d * d, C = D / 2;
    f32 *c=ws, *m=c+(size_t)(L+1)*D, *q0=m+(size_t)L*D, *k0=q0+(size_t)L*D, *qtb=k0+(size_t)L*D, *ktb=qtb+(size_t)L*D;
    f32 *q=ktb+(size_t)L*D, *k=q+(size_t)L*D, *v=k+(size_t)L*D, *uv=v+(size_t)L*D, *pv=uv+(size_t)L*D;
    f32 *qSv=pv+(size_t)L*D, *zv=qSv+(size_t)L*D, *okhl=zv+(size_t)L*D, *otot=okhl+(size_t)L*D;
    f32 *qi=otot+(size_t)L*D, *ki=qi+(size_t)L*H, *lam=ki+(size_t)L*H, *wg=lam+(size_t)L*H;
    f32 *gam=wg+(size_t)L*H, *tau=gam+(size_t)L*H, *eta=tau+(size_t)L*H, *sd=eta+(size_t)L*H, *zsc=sd+(size_t)L*H;
    f32 *S=zsc+(size_t)L*H, *Sm=S+(size_t)(L+1)*H*dd, *P=Sm+(size_t)L*H*dd, *Pt=P+(size_t)(L+1)*H*dd, *Pm=Pt+(size_t)L*H*dd;
    f32 *lr=Pm+(size_t)L*H*dd, *li=lr+(size_t)(L+1)*C;
    f32 rho_c = sig_f(ly->scalars[0]); const f32 *lap_a=ly->scalars+1+H, *lap_w=lap_a+C, *lap_m=lap_w+C;
    memset(c, 0, (size_t)D*sizeof(f32));
    for (int t=0;t<L;++t) for (int i=0;i<D;++i) c[(size_t)(t+1)*D+i] = rho_c*c[(size_t)t*D+i] + ((f32)1.0-rho_c)*X[(size_t)t*D+i];
    p7d_gemm_nt_fwd(c, ly->W_bind, NULL, m, L, D, D);
    for (size_t i=0;i<(size_t)L*D;++i) m[i] = tanhf(m[i]);
    p7d_gemm_nt_fwd(X, ly->Wq, NULL, q0, L, D, D); p7d_gemm_nt_fwd(X, ly->Wk, NULL, k0, L, D, D); p7d_gemm_nt_fwd(X, ly->Wv, NULL, v, L, D, D);
    p7d_gemm_nt_fwd(X, ly->W_g1, ly->b_g1, lam, L, H, D); p7d_gemm_nt_fwd(X, ly->W_g2, ly->b_g2, wg, L, H, D);
    p7d_gemm_nt_fwd(X, ly->W_g3, ly->b_g3, gam, L, H, D); p7d_gemm_nt_fwd(X, ly->W_g4, ly->b_g4, tau, L, H, D);
    for (size_t i=0;i<(size_t)L*H;++i) { lam[i]=sig_f(lam[i]); wg[i]=sig_f(wg[i]); gam[i]=sig_f(gam[i]); tau[i]=(f32)2.0*sig_f(tau[i]); }
    for (int t=0;t<L;++t) {
        bind_within_fwd(q0+(size_t)t*D, m+(size_t)t*D, qtb+(size_t)t*D, q+(size_t)t*D, qi+(size_t)t*H, H, d);
        bind_within_fwd(k0+(size_t)t*D, m+(size_t)t*D, ktb+(size_t)t*D, k+(size_t)t*D, ki+(size_t)t*H, H, d);
    }
    memset(lr, 0, (size_t)C*sizeof(f32)); memset(li, 0, (size_t)C*sizeof(f32));
    for (int ci=0;ci<C;++ci) {
        f32 r=expf(-(softplus_f(lap_a[ci])+(f32)1e-4)), ar=r*cosf(lap_w[ci]), ai=r*sinf(lap_w[ci]), bs=(f32)1.0-r, hr=0, hi=0;
        for (int t=0;t<L;++t) {
            f32 nr=ar*hr-ai*hi+bs*X[(size_t)t*D+2*ci], ni=ai*hr+ar*hi+bs*X[(size_t)t*D+2*ci+1];
            hr=nr; hi=ni; lr[(size_t)(t+1)*C+ci]=hr; li[(size_t)(t+1)*C+ci]=hi;
        }
    }
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h=0;h<H;++h) {
        f32 *S0=S+(size_t)h*dd, *P0=P+(size_t)h*dd; memset(S0,0,(size_t)dd*sizeof(f32)); memset(P0,0,(size_t)dd*sizeof(f32));
        for (int i=0;i<d;++i) { S0[i*d+i]=ly->scalars[1+h]; P0[i*d+i]=(f32)1.0; }
        for (int t=0;t<L;++t) {
            f32 lt=lam[(size_t)t*H+h], wt=wg[(size_t)t*H+h], gt=gam[(size_t)t*H+h], tt=tau[(size_t)t*H+h];
            const f32 *Sp=S+((size_t)t*H+h)*dd, *Pp=P+((size_t)t*H+h)*dd;
            f32 *Smc=Sm+((size_t)t*H+h)*dd, *Sc=S+((size_t)(t+1)*H+h)*dd;
            f32 *Ptc=Pt+((size_t)t*H+h)*dd, *Pmc=Pm+((size_t)t*H+h)*dd, *Pc=P+((size_t)(t+1)*H+h)*dd;
            const f32 *kt=k+(size_t)t*D+h*d, *qt=q+(size_t)t*D+h*d, *vt=v+(size_t)t*D+h*d;
            f32 *ut=uv+(size_t)t*D+h*d, *pt=pv+(size_t)t*D+h*d, *qst=qSv+(size_t)t*D+h*d, *zt=zv+(size_t)t*D+h*d, *ok=okhl+(size_t)t*D+h*d;
            f32 alpha=(f32)0.0;
            for (int i=0;i<d;++i) {
                f32 ua=(f32)0.0, pa=(f32)0.0;
                for (int j=0;j<d;++j) { f32 ptv=lt*Pp[i*d+j]+(i==j?(f32)1.0-lt:(f32)0.0); Ptc[i*d+j]=ptv; ua+=ptv*kt[j]; pa+=Sp[i*d+j]*kt[j]; }
                ut[i]=ua; pt[i]=pa; alpha+=kt[i]*ua;
            }
            f32 sdv=(f32)1.0+wt*alpha, et=wt/sdv; sd[(size_t)t*H+h]=sdv; eta[(size_t)t*H+h]=et;
            for (int i=0;i<d;++i) {
                f32 eet=(vt[i]-gt*pt[i])*et, uet=ut[i]*et, qsa=(f32)0.0, za=(f32)0.0;
                for (int j=0;j<d;++j) { f32 smv=gt*Sp[i*d+j]+eet*ut[j], pmv=Ptc[i*d+j]-uet*ut[j]; Smc[i*d+j]=smv; Pmc[i*d+j]=pmv; qsa+=smv*kt[j]; za+=pmv*kt[j]; }
                qst[i]=qsa; zt[i]=za;
            }
            f32 zeta=(f32)0.0; for (int i=0;i<d;++i) zeta+=kt[i]*zt[i]; zsc[(size_t)t*H+h]=zeta; f32 t2z=tt*tt*zeta;
            for (int i=0;i<d;++i) {
                f32 oa=(f32)0.0;
                for (int j=0;j<d;++j) { f32 scv=Smc[i*d+j]-tt*qst[i]*kt[j]; Sc[i*d+j]=scv; Pc[i*d+j]=Pmc[i*d+j]-tt*(zt[i]*kt[j]+kt[i]*zt[j])+t2z*kt[i]*kt[j]; oa+=scv*qt[j]; }
                ok[i]=oa;
            }
        }
    }
    for (int t=0;t<L;++t) for (int ci=0;ci<C;++ci) {
        otot[(size_t)t*D+2*ci]   = okhl[(size_t)t*D+2*ci]   + lap_m[ci]*lr[(size_t)(t+1)*C+ci];
        otot[(size_t)t*D+2*ci+1] = okhl[(size_t)t*D+2*ci+1] + lap_m[ci]*li[(size_t)(t+1)*C+ci];
    }
    p7d_gemm_nt_fwd(otot, ly->Wo, NULL, Y, L, D, D);
}

static void khl_within_bwd(const P8nModel *mod, const P8nLayer *ly, const f32 *X, const f32 *dY, f32 *dX,
                           int L, int D, int H, const f32 *ws, f32 *gb) {
    int d=D/H, dd=d*d, C=D/2;
    const f32 *c=ws, *m=c+(size_t)(L+1)*D, *q0=m+(size_t)L*D, *k0=q0+(size_t)L*D, *qtb=k0+(size_t)L*D, *ktb=qtb+(size_t)L*D;
    const f32 *q=ktb+(size_t)L*D, *k=q+(size_t)L*D, *v=k+(size_t)L*D, *uv=v+(size_t)L*D, *pv=uv+(size_t)L*D;
    const f32 *qSv=pv+(size_t)L*D, *zv=qSv+(size_t)L*D, *okhl=zv+(size_t)L*D, *otot=okhl+(size_t)L*D;
    const f32 *qi=otot+(size_t)L*D, *ki=qi+(size_t)L*H, *lam=ki+(size_t)L*H, *wg=lam+(size_t)L*H;
    const f32 *gam=wg+(size_t)L*H, *tau=gam+(size_t)L*H, *eta=tau+(size_t)L*H, *sd=eta+(size_t)L*H, *zsc=sd+(size_t)L*H;
    const f32 *S=zsc+(size_t)L*H, *Sm=S+(size_t)(L+1)*H*dd, *P=Sm+(size_t)L*H*dd, *Pt=P+(size_t)(L+1)*H*dd, *Pm=Pt+(size_t)L*H*dd;
    const f32 *lr=Pm+(size_t)L*H*dd, *li=lr+(size_t)(L+1)*C;

    f32 *do_t=gb, *dq=do_t+(size_t)L*D, *dk=dq+(size_t)L*D, *dv=dk+(size_t)L*D, *dq0=dv+(size_t)L*D, *dk0=dq0+(size_t)L*D;
    f32 *dmr=dk0+(size_t)L*D, *dci=dmr+(size_t)L*D, *drl=dci+(size_t)L*D, *drw=drl+(size_t)L*H, *drg=drw+(size_t)L*H, *drt=drg+(size_t)L*H, *dSP=drt+(size_t)L*H;
    memset(do_t, 0, (size_t)L*D*sizeof(f32));
    p7d_gemm_nt_bwd(otot, ly->Wo, dY, do_t, gptr(mod, ly->Wo), NULL, L, D, D);
    f32 *dsc = gptr(mod, ly->scalars);
    const f32 *lap_a=ly->scalars+1+H, *lap_w=lap_a+C, *lap_m=lap_w+C;
    f32 *dla=dsc+1+H, *dlw=dla+C, *dlm=dlw+C;
    for (int ci=0;ci<C;++ci) {
        f32 r=expf(-(softplus_f(lap_a[ci])+(f32)1e-4)), cw=cosf(lap_w[ci]), sw=sinf(lap_w[ci]);
        f32 ar=r*cw, ai=r*sw, bs=(f32)1.0-r, dhr=0, dhi=0, dar=0, dai=0, dbs=0, dm=0;
        for (int t=L-1;t>=0;--t) {
            const f32 *dt=do_t+(size_t)t*D, *xt=X+(size_t)t*D; f32 *dxt=dX+(size_t)t*D;
            dm += dt[2*ci]*lr[(size_t)(t+1)*C+ci] + dt[2*ci+1]*li[(size_t)(t+1)*C+ci];
            f32 gr=dhr+lap_m[ci]*dt[2*ci], gi=dhi+lap_m[ci]*dt[2*ci+1];
            dar+=gr*lr[(size_t)t*C+ci]+gi*li[(size_t)t*C+ci]; dai+=-gr*li[(size_t)t*C+ci]+gi*lr[(size_t)t*C+ci];
            dbs+=gr*xt[2*ci]+gi*xt[2*ci+1]; dxt[2*ci]+=gr*bs; dxt[2*ci+1]+=gi*bs;
            dhr=ar*gr+ai*gi; dhi=-ai*gr+ar*gi;
        }
        dla[ci]+=(dar*cw+dai*sw-dbs)*(-r)*sig_f(lap_a[ci]); dlw[ci]+=-dar*r*sw+dai*r*cw; dlm[ci]+=dm;
    }
    #pragma omp parallel for schedule(static) if(H >= 2 && L >= 32)
    for (int h=0;h<H;++h) {
        f32 *dS=dSP+(size_t)(2*h)*dd, *dP=dSP+(size_t)(2*h+1)*dd;
        memset(dS,0,(size_t)dd*sizeof(f32)); memset(dP,0,(size_t)dd*sizeof(f32));
        f32 dSml[1024], dPml[1024], dqS[64], dz[64], du[64], dpv[64], ev[64], dPkt[64];
        for (int t=L-1;t>=0;--t) {
            f32 lt=lam[(size_t)t*H+h], wt=wg[(size_t)t*H+h], gt=gam[(size_t)t*H+h], tt=tau[(size_t)t*H+h];
            f32 et=eta[(size_t)t*H+h], sdv=sd[(size_t)t*H+h], zts=zsc[(size_t)t*H+h];
            const f32 *Sp=S+((size_t)t*H+h)*dd, *Smc=Sm+((size_t)t*H+h)*dd, *Sc=S+((size_t)(t+1)*H+h)*dd;
            const f32 *Pp=P+((size_t)t*H+h)*dd, *Ptc=Pt+((size_t)t*H+h)*dd, *Pmc=Pm+((size_t)t*H+h)*dd;
            const f32 *kt=k+(size_t)t*D+h*d, *qt=q+(size_t)t*D+h*d, *vt=v+(size_t)t*D+h*d;
            const f32 *ut=uv+(size_t)t*D+h*d, *pt=pv+(size_t)t*D+h*d, *qst=qSv+(size_t)t*D+h*d, *zvt=zv+(size_t)t*D+h*d;
            const f32 *oe=do_t+(size_t)t*D+h*d; f32 *dqt=dq+(size_t)t*D+h*d, *dkt=dk+(size_t)t*D+h*d, *dvt=dv+(size_t)t*D+h*d;
            for (int j=0;j<d;++j) dqt[j]=(f32)0.0;
            for (int i=0;i<d;++i) { f32 gi=oe[i]; for (int j=0;j<d;++j) { dqt[j]+=Sc[i*d+j]*gi; dS[i*d+j]+=gi*qt[j]; } }
            f32 dtau=0, kdPk=0, zdPk=0, kdPz=0;
            for (int i=0;i<d;++i) { f32 as=0, ap=0; for (int j=0;j<d;++j){as+=dS[i*d+j]*kt[j];ap+=dP[i*d+j]*kt[j];} dqS[i]=-tt*as; dtau-=qst[i]*as; dPkt[i]=ap; }
            for (int i=0;i<d;++i) { kdPk+=kt[i]*dPkt[i]; zdPk+=zvt[i]*dPkt[i]; f32 col=0; for (int r=0;r<d;++r) col+=dP[r*d+i]*kt[r]; dz[i]=-tt*(dPkt[i]+col); kdPz+=col*zvt[i]; }
            dtau+=-(zdPk+kdPz)+(f32)2.0*tt*zts*kdPk; f32 dzeta=tt*tt*kdPk;
            drt[(size_t)t*H+h]=dtau*tt*((f32)1.0-(f32)0.5*tt);
            for (int j=0;j<d;++j) dkt[j]=(f32)0.0;
            for (int i=0;i<d;++i) { f32 qsi=qst[i],zi=zvt[i],ki=kt[i]; for (int j=0;j<d;++j){ f32 dpij=dP[i*d+j]; dkt[j]+=-tt*qsi*dS[i*d+j]+(-tt*zi+tt*tt*zts*ki)*dpij; dkt[i]+=(-tt*zvt[j]+tt*tt*zts*kt[j])*dpij; } }
            for (int i=0;i<d;++i) { dkt[i]+=dzeta*zvt[i]; dz[i]+=dzeta*kt[i]; }
            for (int i=0;i<d;++i) for (int j=0;j<d;++j) { dSml[i*d+j]=dS[i*d+j]+dqS[i]*kt[j]; dPml[i*d+j]=dP[i*d+j]+dz[i]*kt[j]; dkt[j]+=dqS[i]*Smc[i*d+j]+dz[i]*Pmc[i*d+j]; }
            f32 deta=0, dgam=0;
            for (int i=0;i<d;++i) { du[i]=0; dpv[i]=0; ev[i]=vt[i]-gt*pt[i]; }
            for (int i=0;i<d;++i) { f32 asu=0,apu=0; for (int j=0;j<d;++j){asu+=dSml[i*d+j]*ut[j];apu+=dPml[i*d+j]*ut[j];dgam+=dSml[i*d+j]*Sp[i*d+j];} deta+=ev[i]*asu-ut[i]*apu; dvt[i]=et*asu; dpv[i]=-gt*et*asu; dgam-=pt[i]*et*asu; du[i]-=et*apu; }
            for (int i=0;i<d;++i) { f32 ee=et*ev[i], ue=et*ut[i]; for (int j=0;j<d;++j) du[j]+=ee*dSml[i*d+j]-ue*dPml[i*d+j]; }
            drg[(size_t)t*H+h]=dgam*gt*((f32)1.0-gt);
            drw[(size_t)t*H+h]=(deta/(sdv*sdv))*wt*((f32)1.0-wt);
            f32 dalpha=-deta*et*et;
            for (int i=0;i<d;++i) { dkt[i]+=dalpha*ut[i]; du[i]+=dalpha*kt[i]; }
            f32 dlv=0;
            for (int i=0;i<d;++i) for (int j=0;j<d;++j) { dkt[j]+=dpv[i]*Sp[i*d+j]+du[i]*Ptc[i*d+j]; f32 dptij=dPml[i*d+j]+du[i]*kt[j]; dlv+=dptij*(Pp[i*d+j]-(i==j?(f32)1.0:(f32)0.0)); dS[i*d+j]=gt*dSml[i*d+j]+dpv[i]*kt[j]; dP[i*d+j]=lt*dptij; }
            drl[(size_t)t*H+h]=dlv*lt*((f32)1.0-lt);
        }
        f32 tr=0; for (int i=0;i<d;++i) tr+=dS[i*d+i]; dsc[1+h]+=tr;
    }
    f32 tmp[1024], dmt[1024];
    for (int t=0;t<L;++t) {
        memset(dmt,0,(size_t)D*sizeof(f32));
        bind_within_bwd(q0+(size_t)t*D, m+(size_t)t*D, q+(size_t)t*D, qi+(size_t)t*H, dq+(size_t)t*D, dq0+(size_t)t*D, dmt, tmp, D, H, d);
        bind_within_bwd(k0+(size_t)t*D, m+(size_t)t*D, k+(size_t)t*D, ki+(size_t)t*H, dk+(size_t)t*D, dk0+(size_t)t*D, dmt, tmp, D, H, d);
        for (int i=0;i<D;++i) dmr[(size_t)t*D+i]=dmt[i]*((f32)1.0-m[(size_t)t*D+i]*m[(size_t)t*D+i]);
    }
    p7d_gemm_nt_bwd(X, ly->Wq, dq0, dX, gptr(mod, ly->Wq), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wk, dk0, dX, gptr(mod, ly->Wk), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->Wv, dv,  dX, gptr(mod, ly->Wv), NULL, L, D, D);
    p7d_gemm_nt_bwd(X, ly->W_g1, drl, dX, gptr(mod, ly->W_g1), gptr(mod, ly->b_g1), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g2, drw, dX, gptr(mod, ly->W_g2), gptr(mod, ly->b_g2), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g3, drg, dX, gptr(mod, ly->W_g3), gptr(mod, ly->b_g3), L, H, D);
    p7d_gemm_nt_bwd(X, ly->W_g4, drt, dX, gptr(mod, ly->W_g4), gptr(mod, ly->b_g4), L, H, D);
    memset(dci,0,(size_t)L*D*sizeof(f32));
    p7d_gemm_nt_bwd(c, ly->W_bind, dmr, dci, gptr(mod, ly->W_bind), NULL, L, D, D);
    f32 rho_c=sig_f(ly->scalars[0]), drho=0, dcc[1024]; memset(dcc,0,(size_t)D*sizeof(f32));
    for (int t=L-1;t>=0;--t) for (int i=0;i<D;++i) { f32 g=dcc[i]; drho+=g*(c[(size_t)t*D+i]-X[(size_t)t*D+i]); dX[(size_t)t*D+i]+=g*((f32)1.0-rho_c); dcc[i]=g*rho_c+dci[(size_t)t*D+i]; }
    dsc[0]+=drho*rho_c*((f32)1.0-rho_c);
}

static void swiglu_fwd_b(const P8nLayer *ly, const f32 *X, f32 *Y, int L, int D, int F, f32 *fws) {
    f32 *h1 = fws, *h3 = h1 + (size_t)L*F, *act = h3 + (size_t)L*F;
    p7d_gemm_nt_fwd(X, ly->W1, NULL, h1, L, F, D);
    p7d_gemm_nt_fwd(X, ly->W3, NULL, h3, L, F, D);
    for (size_t i=0;i<(size_t)L*F;++i) act[i] = (h1[i]*sig_f(h1[i])) * h3[i];
    p7d_gemm_nt_fwd(act, ly->W2, NULL, Y, L, D, F);
}

static void swiglu_bwd_b(const P8nModel *m, const P8nLayer *ly, const f32 *X, const f32 *dY, f32 *dX,
                         int L, int D, int F, const f32 *fws, f32 *gb) {
    const f32 *h1=fws, *h3=h1+(size_t)L*F, *act=h3+(size_t)L*F;
    f32 *dact=gb, *dh1=dact+(size_t)L*F, *dh3=dh1+(size_t)L*F;
    memset(dact,0,(size_t)L*F*sizeof(f32));
    p7d_gemm_nt_bwd(act, ly->W2, dY, dact, gptr(m, ly->W2), NULL, L, D, F);
    for (size_t i=0;i<(size_t)L*F;++i) { f32 s=sig_f(h1[i]), sil=h1[i]*s; dh3[i]=dact[i]*sil; dh1[i]=dact[i]*h3[i]*(s+h1[i]*s*((f32)1.0-s)); }
    p7d_gemm_nt_bwd(X, ly->W1, dh1, dX, gptr(m, ly->W1), NULL, L, F, D);
    p7d_gemm_nt_bwd(X, ly->W3, dh3, dX, gptr(m, ly->W3), NULL, L, F, D);
}

/* ---------- Activation Layout Mapping ---------- */
typedef struct { f32 *x0, *xn1, *c1, *so, *x0m, *xn2, *c2, *fo; } LyrA;

static size_t layer_act_stride(int L, int D) {
    return 6 * (size_t)L * D + 6 * (size_t)L + 2;
}

static LyrA map_la(P8nModel *m, int l, int L) {
    int D = m->cfg.D;
    f32 *p = m->act_buf + (size_t)l * layer_act_stride(L, D);
    LyrA a;
    a.x0 = p;  p += (size_t)L * D;
    a.xn1 = p; p += (size_t)L * D;
    a.c1 = p;  p += 3 * (size_t)L + 1;
    a.so = p;  p += (size_t)L * D;
    a.x0m = p; p += (size_t)L * D;
    a.xn2 = p; p += (size_t)L * D;
    a.c2 = p;  p += 3 * (size_t)L + 1;
    a.fo = p;
    return a;
}

static double ce_fwd(const f32 *logits, const int *tgt, int L, int V) {
    if (!tgt) return 0.0;
    double loss = 0.0; int nv = 0;
    for (int t = 0; t < L; ++t) {
        if (tgt[t] < 0) continue;
        const f32 *lt = logits + (size_t)t * V; f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double s = 0.0; for (int i = 0; i < V; ++i) s += exp((double)(lt[i] - mx));
        loss += (double)(mx - lt[tgt[t]]) + log(s); nv++;
    }
    return nv > 0 ? loss / (double)nv : 0.0;
}

static double ce_bwd(const f32 *logits, const int *tgt, f32 *dlog, int L, int V, f32 scale) {
    double ce = 0.0;
    for (int t = 0; t < L; ++t) {
        f32 *dl = dlog + (size_t)t * V;
        if (tgt[t] < 0) { memset(dl, 0, (size_t)V * sizeof(f32)); continue; }
        const f32 *lt = logits + (size_t)t * V; f32 mx = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > mx) mx = lt[i];
        double s = 0.0; for (int i = 0; i < V; ++i) { f32 e = expf(lt[i] - mx); dl[i] = e; s += (double)e; }
        f32 is = (f32)(1.0 / s); double pt = (double)dl[tgt[t]] * (double)is;
        ce += -log(pt > 1e-15 ? pt : 1e-15) * (double)scale;
        for (int i = 0; i < V; ++i) dl[i] = (dl[i] * is - (i == tgt[t] ? (f32)1.0 : (f32)0.0)) * scale;
    }
    return ce;
}

double p8n_forward(P8nModel *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D = m->cfg.D, F = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    P8nMode mode = m->cfg.mode;
    int is_sph = p8n_is_sphere(mode);
    size_t per_l = layer_act_stride(L, D);
    size_t swz = seq_ws_sz(m->cfg), fwz = 3 * (size_t)m->cfg.max_L * F;

    f32 *xf = m->act_buf + (size_t)m->cfg.n_layers * per_l;
    f32 *xfn = xf + (size_t)L * D;
    f32 *cf = xfn + (size_t)L * D;
    f32 *logits = cf + 3 * (size_t)L + 1;

    LyrA a0 = map_la(m, 0, L);
    if (is_sph) {
        for (int t = 0; t < L; ++t) {
            const f32 *et = m->emb + (size_t)tokens[t] * D;
            f32 *ht = a0.x0 + (size_t)t * D;
            p8n_sphere_norm_fwd(et, ht, cf + t, 1, D); /* cf stores emb sphere inv_r[0..L-1] */
        }
    } else {
        for (int t = 0; t < L; ++t) memcpy(a0.x0 + (size_t)t * D, m->emb + (size_t)tokens[t] * D, (size_t)D * sizeof(f32));
    }

    for (int l = 0; l < m->cfg.n_layers; ++l) {
        const P8nLayer *ly = &m->layers[l];
        LyrA a = map_la(m, l, L);
        f32 *nx0 = (l + 1 < m->cfg.n_layers) ? map_la(m, l + 1, L).x0 : xf;
        if (is_sph) {
            khl_within_fwd(ly, a.x0, a.so, L, D, H, m->seq_buf + (size_t)l * swz);
            p8n_sphere_step_fwd(a.x0, a.so, ly->alpha1, a.xn1, a.x0m, a.c1, L, D);
            swiglu_fwd_b(ly, a.x0m, a.fo, L, D, F, m->ffn_buf + (size_t)l * fwz);
            p8n_sphere_step_fwd(a.x0m, a.fo, ly->alpha2, a.xn2, nx0, a.c2, L, D);
        } else {
            p8n_norm_fwd_kernel(mode, a.x0, ly->norm1, a.xn1, a.c1, L, D);
            khl_within_fwd(ly, a.xn1, a.so, L, D, H, m->seq_buf + (size_t)l * swz);
            for (size_t i = 0; i < (size_t)L * D; ++i) a.x0m[i] = a.x0[i] + a.so[i];
            p8n_norm_fwd_kernel(mode, a.x0m, ly->norm2, a.xn2, a.c2, L, D);
            swiglu_fwd_b(ly, a.xn2, a.fo, L, D, F, m->ffn_buf + (size_t)l * fwz);
            for (size_t i = 0; i < (size_t)L * D; ++i) nx0[i] = a.x0m[i] + a.fo[i];
        }
    }

    const f32 *h_head = is_sph ? xf : xfn;
    if (!is_sph) {
        p8n_norm_fwd_kernel(mode, xf, m->norm_final, xfn, cf, L, D);
    }

    if (mode == P8N_SPHERE_TIED) {
        f32 *E_unit = logits + (size_t)L * V;
        f32 *inv_e = E_unit + (size_t)V * D;
        for (int v = 0; v < V; ++v) {
            const f32 *ev = m->emb + (size_t)v * D;
            f32 *eu = E_unit + (size_t)v * D;
            f32 ss = (f32)0.0;
            for (int i = 0; i < D; ++i) ss += ev[i] * ev[i];
            f32 ie = (f32)1.0 / sqrtf(ss + (f32)1e-5);
            inv_e[v] = ie;
            for (int i = 0; i < D; ++i) eu[i] = ev[i] * ie;
        }
        f32 scale_h = expf(m->s_temp[0]) / sqrtf((f32)D);
        p7d_gemm_nt_fwd(h_head, E_unit, NULL, logits, L, V, D);
        for (int t = 0; t < L; ++t) {
            f32 *lt = logits + (size_t)t * V;
            for (int v = 0; v < V; ++v) lt[v] = scale_h * lt[v] + m->b_head[v];
        }
    } else {
        p7d_gemm_nt_fwd(h_head, m->W_head, m->b_head, logits, L, V, D);
    }
    if (logits_out) memcpy(logits_out, logits, (size_t)L * V * sizeof(f32));
    return ce_fwd(logits, targets, L, V);
}

double p8n_forward_backward(P8nModel *m, const int *tokens, const int *targets, int L) {
    int D = m->cfg.D, F = m->cfg.D_ff, H = m->cfg.H, V = m->cfg.V;
    P8nMode mode = m->cfg.mode;
    int is_sph = p8n_is_sphere(mode);
    p8n_forward(m, tokens, NULL, L, NULL);

    size_t per_l = layer_act_stride(L, D);
    size_t swz = seq_ws_sz(m->cfg), fwz = 3 * (size_t)m->cfg.max_L * F;
    f32 *xf = m->act_buf + (size_t)m->cfg.n_layers * per_l;
    f32 *xfn = xf + (size_t)L * D;
    f32 *cf = xfn + (size_t)L * D;
    f32 *logits = cf + 3 * (size_t)L + 1;

    int nv = 0; for (int t = 0; t < L; ++t) if (targets[t] >= 0) nv++;
    f32 sc = nv > 0 ? ((f32)1.0 / (f32)nv) : (f32)0.0;

    f32 *dX0 = m->grad_buf;
    f32 *dTmp1 = dX0 + (size_t)L * D;
    f32 *dTmp2 = dTmp1 + (size_t)L * D;
    f32 *dLog = dTmp2 + (size_t)L * D;
    f32 *sub = dLog + (size_t)L * V;
    f32 *dE_unit = NULL, *dLog_sc = NULL;
    if (mode == P8N_SPHERE_TIED) {
        dE_unit = sub;
        dLog_sc = dE_unit + (size_t)V * D;
        sub = dLog_sc + (size_t)L * V;
    }

    double ce = ce_bwd(logits, targets, dLog, L, V, sc);
    memset(dTmp1, 0, (size_t)L * D * sizeof(f32));

    if (mode == P8N_SPHERE_TIED) {
        const f32 *E_unit = logits + (size_t)L * V;
        const f32 *inv_e = E_unit + (size_t)V * D;
        f32 *db = gptr(m, m->b_head);
        f32 scale_h = expf(m->s_temp[0]) / sqrtf((f32)D);
        f32 ds_acc = (f32)0.0;
        for (int t = 0; t < L; ++t) {
            const f32 *lt = logits + (size_t)t * V;
            const f32 *dl = dLog + (size_t)t * V;
            f32 *dls = dLog_sc + (size_t)t * V;
            for (int v = 0; v < V; ++v) {
                db[v] += dl[v];
                ds_acc += dl[v] * (lt[v] - m->b_head[v]);
                dls[v] = dl[v] * scale_h;
            }
        }
        gptr(m, m->s_temp)[0] += ds_acc;
        memset(dE_unit, 0, (size_t)V * D * sizeof(f32));
        p7d_gemm_nt_bwd(xf, E_unit, dLog_sc, dTmp1, dE_unit, NULL, L, V, D);
        f32 *demb = gptr(m, m->emb);
        for (int v = 0; v < V; ++v) {
            const f32 *eu = E_unit + (size_t)v * D;
            const f32 *deu = dE_unit + (size_t)v * D;
            f32 *dev = demb + (size_t)v * D;
            f32 ie = inv_e[v], dot = (f32)0.0;
            for (int i = 0; i < D; ++i) dot += deu[i] * eu[i];
            for (int i = 0; i < D; ++i) dev[i] += ie * (deu[i] - eu[i] * dot);
        }
        memcpy(dX0, dTmp1, (size_t)L * D * sizeof(f32));
    } else if (is_sph) {
        p7d_gemm_nt_bwd(xf, m->W_head, dLog, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
        memcpy(dX0, dTmp1, (size_t)L * D * sizeof(f32));
    } else {
        p7d_gemm_nt_bwd(xfn, m->W_head, dLog, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
        memset(dX0, 0, (size_t)L * D * sizeof(f32));
        p8n_norm_bwd_kernel(mode, xf, m->norm_final, cf, dTmp1, dX0, gptr(m, m->norm_final), L, D);
    }

    for (int l = m->cfg.n_layers - 1; l >= 0; --l) {
        const P8nLayer *ly = &m->layers[l];
        LyrA a = map_la(m, l, L);
        const f32 *nx0 = (l + 1 < m->cfg.n_layers) ? map_la(m, l + 1, L).x0 : xf;
        if (is_sph) {
            memset(dTmp1, 0, (size_t)L * D * sizeof(f32)); /* d_hmid */
            memset(dTmp2, 0, (size_t)L * D * sizeof(f32)); /* d_fo */
            sphere_step_bwd(a.x0m, a.xn2, nx0, ly->alpha2, a.c2, dX0, dTmp1, dTmp2, gptr(m, ly->alpha2), L, D);
            swiglu_bwd_b(m, ly, a.x0m, dTmp2, dTmp1, L, D, F, m->ffn_buf + (size_t)l * fwz, sub);

            memset(dX0, 0, (size_t)L * D * sizeof(f32));   /* d_h0 */
            memset(dTmp2, 0, (size_t)L * D * sizeof(f32)); /* d_so */
            sphere_step_bwd(a.x0, a.xn1, a.x0m, ly->alpha1, a.c1, dTmp1, dX0, dTmp2, gptr(m, ly->alpha1), L, D);
            khl_within_bwd(m, ly, a.x0, dTmp2, dX0, L, D, H, m->seq_buf + (size_t)l * swz, sub);
        } else {
            memcpy(dTmp1, dX0, (size_t)L * D * sizeof(f32));
            memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
            swiglu_bwd_b(m, ly, a.xn2, dX0, dTmp2, L, D, F, m->ffn_buf + (size_t)l * fwz, sub);
            p8n_norm_bwd_kernel(mode, a.x0m, ly->norm2, a.c2, dTmp2, dTmp1, gptr(m, ly->norm2), L, D);
            memset(dTmp2, 0, (size_t)L * D * sizeof(f32));
            khl_within_bwd(m, ly, a.xn1, dTmp1, dTmp2, L, D, H, m->seq_buf + (size_t)l * swz, sub);
            memcpy(dX0, dTmp1, (size_t)L * D * sizeof(f32));
            p8n_norm_bwd_kernel(mode, a.x0, ly->norm1, a.c1, dTmp2, dX0, gptr(m, ly->norm1), L, D);
        }
    }

    f32 *de = gptr(m, m->emb);
    if (is_sph) {
        LyrA a0 = map_la(m, 0, L);
        for (int t = 0; t < L; ++t) {
            sphere_norm_bwd(a0.x0 + (size_t)t * D, cf + t, dX0 + (size_t)t * D,
                            de + (size_t)tokens[t] * D, 1, D);
        }
    } else {
        for (int t = 0; t < L; ++t) {
            f32 *row = de + (size_t)tokens[t] * D;
            for (int i = 0; i < D; ++i) row[i] += dX0[(size_t)t * D + i];
        }
    }
    return ce;
}

void p8n_adamw_step(P8nModel *m, float lr, float wd, float clip_norm, int geo_mode, float gate_lr_mult) {
    double g2 = 0.0;
    #pragma omp parallel for reduction(+:g2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i]; if (!isfinite(g)) g = (f32)0.0; g2 += (double)g * (double)g;
    }
    f32 gn = (f32)sqrt(g2);
    f32 sc = (clip_norm > 0.0f && gn > (f32)clip_norm) ? ((f32)clip_norm / (gn + (f32)1e-8)) : (f32)1.0;
    m->adam_step++;
    const f32 b1 = (f32)0.9, b2 = (f32)0.999, eps = (f32)1e-8;
    f32 ib1 = (f32)1.0 / ((f32)1.0 - powf(b1, (f32)m->adam_step));
    f32 ib2 = (f32)1.0 / ((f32)1.0 - powf(b2, (f32)m->adam_step));
    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i = 0; i < m->n_params; ++i) {
        f32 g = m->grads[i]; if (!isfinite(g)) g = (f32)0.0; g *= sc;
        f32 mt = b1 * m->m_adam[i] + ((f32)1.0 - b1) * g;
        f32 vt = b2 * m->v_adam[i] + ((f32)1.0 - b2) * g * g;
        m->m_adam[i] = mt; m->v_adam[i] = vt;
        int is_g = (geo_mode && m->gate_mask && m->gate_mask[i]);
        f32 lri = (f32)lr * (is_g ? (f32)gate_lr_mult : (f32)1.0);
        f32 wdi = is_g ? (f32)0.0 : (f32)wd;
        f32 p = m->params[i];
        p -= lri * ((mt * ib1) / (sqrtf(vt * ib2) + eps) + wdi * p);
        m->params[i] = p;
    }
}
