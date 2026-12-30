#define _POSIX_C_SOURCE 200809L
#include "p8a_probes.h"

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

const char *p8a_mode_name(P8aMode mode) {
    switch (mode) {
        case P8A_BASE:         return "base_rmsnorm_untied";
        case P8A_DYT:          return "p1_dyt_normfree";
        case P8A_TIED_HEAD:    return "p2a_tied_head";
        case P8A_LOWRANK_HEAD: return "p2b_lowrank_head";
        case P8A_MHC_2STREAM:  return "p3_mhc_2stream";
        case P8A_BYTE_STRIDE1: return "p5a_byte_stride1";
        case P8A_BYTE_PATCH2:  return "p5b_byte_patch2";
        default:               return "unknown";
    }
}

static void norm_fwd(int is_dyt, const f32 *X, const f32 *g, const f32 *b, const f32 *a,
                     f32 *Y, f32 *cache, int L, int D) {
    if (is_dyt) {
        f32 av = a[0];
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D, *ct = cache + (size_t)t * D;
            for (int i = 0; i < D; ++i) { f32 th = tanhf(av * xt[i]); ct[i] = th; yt[i] = g[i] * th + b[i]; }
        }
    } else {
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D;
            f32 *yt = Y + (size_t)t * D, ss = 0;
            for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
            f32 ir = (f32)1.0 / sqrtf(ss / (f32)D + (f32)1e-5);
            cache[t] = ir;
            for (int i = 0; i < D; ++i) yt[i] = xt[i] * ir * g[i];
        }
    }
}

static void norm_bwd(int is_dyt, const f32 *X, const f32 *g, const f32 *a, const f32 *cache,
                     const f32 *dY, f32 *dX, f32 *dg, f32 *db, f32 *da, int L, int D) {
    if (is_dyt) {
        f32 av = a[0], da_acc = 0;
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *ct = cache + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D;
            for (int i = 0; i < D; ++i) {
                f32 th = ct[i], dy = dyt[i];
                dg[i] += dy * th; db[i] += dy;
                f32 dz = dy * g[i] * ((f32)1.0 - th * th);
                dxt[i] += dz * av;
                da_acc += dz * xt[i];
            }
        }
        da[0] += da_acc;
    } else {
        for (int t = 0; t < L; ++t) {
            const f32 *xt = X + (size_t)t * D, *dyt = dY + (size_t)t * D;
            f32 *dxt = dX + (size_t)t * D, ir = cache[t], dot = 0;
            for (int i = 0; i < D; ++i) { f32 u = xt[i] * ir; dot += (dyt[i] * g[i]) * u; dg[i] += dyt[i] * u; }
            dot /= (f32)D;
            for (int i = 0; i < D; ++i) { f32 u = xt[i] * ir; dxt[i] += ir * (dyt[i] * g[i] - u * dot); }
        }
    }
}

/* Fixed within-head cyclic shift binding (uses verified wrap-bug fix!) */
static void bind_within_fwd(const f32 *v0, const f32 *m, f32 *vt, f32 *vo, f32 *invn, int H, int d) {
    for (int h = 0; h < H; ++h) {
        int base = h * d; f32 ss = 0;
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
        int base = h * d; f32 dot = 0;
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

size_t p8a_count_params(P8aConfig cfg) {
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D, F = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    size_t norm_p = (cfg.mode == P8A_DYT) ? (2 * D + 1) : D;
    size_t lyr = 2 * norm_p + 5 * D * D + 4 * H * D + 4 * H + (1 + H + 3 * C) + 3 * F * D;
    if (cfg.mode == P8A_MHC_2STREAM) lyr += 10;
    size_t tot = V * D + (size_t)cfg.n_layers * lyr + norm_p;
    if (cfg.mode == P8A_TIED_HEAD) tot += V;
    else if (cfg.mode == P8A_LOWRANK_HEAD) tot += (size_t)cfg.head_rank * D + V * (size_t)cfg.head_rank + V;
    else if (cfg.mode == P8A_BYTE_PATCH2) tot += (2 * D * D + D) + (V * D + V) + (V * 2 * D + V);
    else tot += V * D + V;
    return tot;
}

static size_t seq_ws_sz(P8aConfig cfg) {
    size_t D = (size_t)cfg.D, H = (size_t)cfg.H, d = D / H, dd = d * d, C = D / 2, L = (size_t)cfg.max_L;
    return (15 * L + 1) * D + 9 * L * H + (5 * L + 2) * H * dd + 2 * (L + 1) * C + 64;
}

static void mark_gate(P8aModel *m, const f32 *ptr, size_t n) {
    if (!m->gate_mask || !ptr) return;
    memset(m->gate_mask + (ptr - m->params), 1, n);
}

void p8a_model_init(P8aModel *m, P8aConfig cfg, uint64_t seed, int alloc_train) {
    memset(m, 0, sizeof(*m));
    m->cfg = cfg;
    m->n_params = p8a_count_params(cfg);
    m->params = (f32 *)calloc(m->n_params, sizeof(f32));
    if (alloc_train) {
        m->grads = (f32 *)calloc(m->n_params, sizeof(f32));
        m->m_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->v_adam = (f32 *)calloc(m->n_params, sizeof(f32));
        m->gate_mask = (uint8_t *)calloc(m->n_params, sizeof(uint8_t));
    }
    m->layers = (P8aLayer *)calloc((size_t)cfg.n_layers, sizeof(P8aLayer));

    int is_dyt = (cfg.mode == P8A_DYT);
    size_t V = (size_t)cfg.V, D = (size_t)cfg.D, F = (size_t)cfg.D_ff, H = (size_t)cfg.H, C = D / 2;
    f32 *p = m->params;
    m->emb = p; p += V * D;
    if (cfg.mode == P8A_BYTE_PATCH2) { m->W_patch = p; p += 2 * D * D; m->b_patch = p; p += D; }

    for (int l = 0; l < cfg.n_layers; ++l) {
        P8aLayer *ly = &m->layers[l];
        ly->gamma1 = p; p += D; if (is_dyt) { ly->beta1 = p; p += D; ly->alpha1 = p; p += 1; }
        ly->gamma2 = p; p += D; if (is_dyt) { ly->beta2 = p; p += D; ly->alpha2 = p; p += 1; }
        ly->Wq = p; p += D * D; ly->Wk = p; p += D * D; ly->Wv = p; p += D * D; ly->Wo = p; p += D * D; ly->W_bind = p; p += D * D;
        ly->W_g1 = p; p += H * D; ly->b_g1 = p; p += H;
        ly->W_g2 = p; p += H * D; ly->b_g2 = p; p += H;
        ly->W_g3 = p; p += H * D; ly->b_g3 = p; p += H;
        ly->W_g4 = p; p += H * D; ly->b_g4 = p; p += H;
        ly->scalars = p; p += (1 + H + 3 * C);
        ly->W1 = p; p += F * D; ly->W3 = p; p += F * D; ly->W2 = p; p += D * F;
        if (cfg.mode == P8A_MHC_2STREAM) { ly->mhc_s1 = p; p += 5; ly->mhc_s2 = p; p += 5; }
    }
    m->gamma_final = p; p += D; if (is_dyt) { m->beta_final = p; p += D; m->alpha_final = p; p += 1; }
    if (cfg.mode == P8A_TIED_HEAD) { m->b_head = p; p += V; }
    else if (cfg.mode == P8A_LOWRANK_HEAD) {
        size_t r = (size_t)cfg.head_rank;
        m->W_h1 = p; p += r * D; m->W_h2 = p; p += V * r; m->b_head = p; p += V;
    } else if (cfg.mode == P8A_BYTE_PATCH2) {
        m->W_hp0 = p; p += V * D; m->W_hp1 = p; p += V * 2 * D; m->b_head = p; p += 2 * V;
    } else {
        m->W_head = p; p += V * D; m->b_head = p; p += V;
    }
    if ((size_t)(p - m->params) != m->n_params) { fprintf(stderr, "FATAL: p8a param mismatch\n"); abort(); }

    uint64_t rng = seed ? seed : 42ULL;
    f32 sd = (f32)1.0 / sqrtf((f32)D), sf = (f32)1.0 / sqrtf((f32)F);
    f32 sr = sd / sqrtf((f32)2.0 * (f32)cfg.n_layers), srf = sf / sqrtf((f32)2.0 * (f32)cfg.n_layers);
    p7d_init_mat(m->emb, V * D, &rng, (f32)0.25);
    if (cfg.mode == P8A_BYTE_PATCH2) p7d_init_mat(m->W_patch, 2 * D * D, &rng, (f32)1.0 / sqrtf((f32)(2 * D)));

    for (int l = 0; l < cfg.n_layers; ++l) {
        P8aLayer *ly = &m->layers[l];
        for (size_t i = 0; i < D; ++i) { ly->gamma1[i] = (f32)1.0; ly->gamma2[i] = (f32)1.0; }
        if (is_dyt) { ly->alpha1[0] = (f32)0.5; ly->alpha2[0] = (f32)0.5; }
        p7d_init_mat(ly->Wq, D*D, &rng, sd); p7d_init_mat(ly->Wk, D*D, &rng, sd);
        p7d_init_mat(ly->Wv, D*D, &rng, sd); p7d_init_mat(ly->Wo, D*D, &rng, sr);
        p7d_init_mat(ly->W_bind, D*D, &rng, sd * (f32)0.5);
        p7d_init_mat(ly->W_g1, H*D, &rng, sd * (f32)0.5); p7d_init_mat(ly->W_g2, H*D, &rng, sd * (f32)0.5);
        p7d_init_mat(ly->W_g3, H*D, &rng, sd * (f32)0.5); p7d_init_mat(ly->W_g4, H*D, &rng, sd * (f32)0.5);
        int n_sw = (H >= 4) ? 2 : 1;
        for (size_t h = 0; h < H; ++h) {
            ly->b_g1[h] = (f32)2.5; ly->b_g2[h] = (f32)0.0;
            if (cfg.stagger_g3) {
                double frac = (H > 1) ? ((double)h / (double)(H - 1)) : 0.5;
                ly->b_g3[h] = (f32)(1.5 + 4.5 * frac);
            } else ly->b_g3[h] = (f32)3.0;
            ly->b_g4[h] = cfg.split_tau ? ((h >= H - (size_t)n_sw) ? (f32)0.0 : (f32)-3.0) : (f32)0.0;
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
        p7d_init_mat(ly->W1, F*D, &rng, sd); p7d_init_mat(ly->W3, F*D, &rng, sd); p7d_init_mat(ly->W2, D*F, &rng, srf);
        if (cfg.mode == P8A_MHC_2STREAM) {
            /* theta=2.2 (p~0.90 near identity), r=[0,0] (50/50 read), w=[0,0] (1.0 write) */
            ly->mhc_s1[0] = (f32)2.2; ly->mhc_s2[0] = (f32)2.2;
            mark_gate(m, ly->mhc_s1, 5); mark_gate(m, ly->mhc_s2, 5);
        }
    }
    for (size_t i = 0; i < D; ++i) m->gamma_final[i] = (f32)1.0;
    if (is_dyt) m->alpha_final[0] = (f32)0.5;
    if (cfg.mode == P8A_LOWRANK_HEAD) {
        p7d_init_mat(m->W_h1, (size_t)cfg.head_rank * D, &rng, sd);
        p7d_init_mat(m->W_h2, V * (size_t)cfg.head_rank, &rng, (f32)0.5 / sqrtf((f32)cfg.head_rank));
    } else if (cfg.mode == P8A_BYTE_PATCH2) {
        p7d_init_mat(m->W_hp0, V * D, &rng, sd * (f32)0.5);
        p7d_init_mat(m->W_hp1, V * 2 * D, &rng, (f32)0.5 / sqrtf((f32)(2 * D)));
    } else if (m->W_head) {
        p7d_init_mat(m->W_head, V * D, &rng, sd * (f32)0.5);
    }

    size_t L = (size_t)cfg.max_L;
    size_t per_l_act = 8 * L * D + (cfg.mode == P8A_MHC_2STREAM ? 4 * L * D : 0) + 2 * L;
    size_t head_extra = (cfg.mode == P8A_BYTE_PATCH2) ? (6 * L * D + 2 * L * V) : (L * V + L * D);
    m->act_buf = (f32 *)calloc((size_t)cfg.n_layers * per_l_act + 4 * L * D + head_extra + 256, sizeof(f32));
    m->seq_buf = (f32 *)calloc((size_t)cfg.n_layers * seq_ws_sz(cfg), sizeof(f32));
    m->ffn_buf = (f32 *)calloc((size_t)cfg.n_layers * 3 * L * F + 64, sizeof(f32));
    if (alloc_train) {
        size_t d = D / H, dd = d * d;
        size_t sg = 12 * L * D + 6 * H * dd + 8 * H * L + 2048;
        size_t fg = 3 * L * F + 2 * L * D + 256;
        size_t sub = sg > fg ? sg : fg;
        m->grad_buf = (f32 *)calloc(8 * L * D + 2 * L * V + sub + 2048, sizeof(f32));
    }
}

void p8a_model_free(P8aModel *m) {
    free(m->params); free(m->grads); free(m->m_adam); free(m->v_adam); free(m->gate_mask);
    free(m->layers); free(m->act_buf); free(m->seq_buf); free(m->ffn_buf); free(m->grad_buf);
    memset(m, 0, sizeof(*m));
}
void p8a_model_zero_grad(P8aModel *m) { if (m->grads) memset(m->grads, 0, m->n_params * sizeof(f32)); }
static inline f32 *gptr(const P8aModel *m, const f32 *p) { return m->grads + (p - m->params); }

static void khl_within_fwd(const P8aLayer *ly, const f32 *X, f32 *Y, int L, int D, int H, f32 *ws) {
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
            f32 alpha=0;
            for (int i=0;i<d;++i) {
                f32 ua=0, pa=0;
                for (int j=0;j<d;++j) { f32 ptv=lt*Pp[i*d+j]+(i==j?(f32)1.0-lt:(f32)0.0); Ptc[i*d+j]=ptv; ua+=ptv*kt[j]; pa+=Sp[i*d+j]*kt[j]; }
                ut[i]=ua; pt[i]=pa; alpha+=kt[i]*ua;
            }
            f32 sdv=(f32)1.0+wt*alpha, et=wt/sdv; sd[(size_t)t*H+h]=sdv; eta[(size_t)t*H+h]=et;
            for (int i=0;i<d;++i) {
                f32 eet=(vt[i]-gt*pt[i])*et, uet=ut[i]*et, qsa=0, za=0;
                for (int j=0;j<d;++j) { f32 smv=gt*Sp[i*d+j]+eet*ut[j], pmv=Ptc[i*d+j]-uet*ut[j]; Smc[i*d+j]=smv; Pmc[i*d+j]=pmv; qsa+=smv*kt[j]; za+=pmv*kt[j]; }
                qst[i]=qsa; zt[i]=za;
            }
            f32 zeta=0; for (int i=0;i<d;++i) zeta+=kt[i]*zt[i]; zsc[(size_t)t*H+h]=zeta; f32 t2z=tt*tt*zeta;
            for (int i=0;i<d;++i) {
                f32 oa=0;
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

static void khl_within_bwd(const P8aModel *mod, const P8aLayer *ly, const f32 *X, const f32 *dY, f32 *dX,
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
            for (int j=0;j<d;++j) dqt[j]=0;
            for (int i=0;i<d;++i) { f32 gi=oe[i]; for (int j=0;j<d;++j) { dqt[j]+=Sc[i*d+j]*gi; dS[i*d+j]+=gi*qt[j]; } }
            f32 dtau=0, kdPk=0, zdPk=0, kdPz=0;
            for (int i=0;i<d;++i) { f32 as=0, ap=0; for (int j=0;j<d;++j){as+=dS[i*d+j]*kt[j];ap+=dP[i*d+j]*kt[j];} dqS[i]=-tt*as; dtau-=qst[i]*as; dPkt[i]=ap; }
            for (int i=0;i<d;++i) { kdPk+=kt[i]*dPkt[i]; zdPk+=zvt[i]*dPkt[i]; f32 col=0; for (int r=0;r<d;++r) col+=dP[r*d+i]*kt[r]; dz[i]=-tt*(dPkt[i]+col); kdPz+=col*zvt[i]; }
            dtau+=-(zdPk+kdPz)+(f32)2.0*tt*zts*kdPk; f32 dzeta=tt*tt*kdPk;
            drt[(size_t)t*H+h]=dtau*tt*((f32)1.0-(f32)0.5*tt);
            for (int j=0;j<d;++j) dkt[j]=0;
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

static void swiglu_fwd_b(const P8aLayer *ly, const f32 *X, f32 *Y, int L, int D, int F, f32 *fws) {
    f32 *h1 = fws, *h3 = h1 + (size_t)L*F, *act = h3 + (size_t)L*F;
    p7d_gemm_nt_fwd(X, ly->W1, NULL, h1, L, F, D);
    p7d_gemm_nt_fwd(X, ly->W3, NULL, h3, L, F, D);
    for (size_t i=0;i<(size_t)L*F;++i) act[i] = (h1[i]*sig_f(h1[i])) * h3[i];
    p7d_gemm_nt_fwd(act, ly->W2, NULL, Y, L, D, F);
}
static void swiglu_bwd_b(const P8aModel *m, const P8aLayer *ly, const f32 *X, const f32 *dY, f32 *dX, int L, int D, int F, const f32 *fws, f32 *gb) {
    const f32 *h1=fws, *h3=h1+(size_t)L*F, *act=h3+(size_t)L*F;
    f32 *dact=gb, *dh1=dact+(size_t)L*F, *dh3=dh1+(size_t)L*F;
    memset(dact,0,(size_t)L*F*sizeof(f32));
    p7d_gemm_nt_bwd(act, ly->W2, dY, dact, gptr(m, ly->W2), NULL, L, D, F);
    for (size_t i=0;i<(size_t)L*F;++i) { f32 s=sig_f(h1[i]), sil=h1[i]*s; dh3[i]=dact[i]*sil; dh1[i]=dact[i]*h3[i]*(s+h1[i]*s*((f32)1.0-s)); }
    p7d_gemm_nt_bwd(X, ly->W1, dh1, dX, gptr(m, ly->W1), NULL, L, F, D);
    p7d_gemm_nt_bwd(X, ly->W3, dh3, dX, gptr(m, ly->W3), NULL, L, F, D);
}

static void mhc_params(const f32 *ms, f32 *p, f32 *r0, f32 *r1, f32 *w0, f32 *w1) {
    *p = sig_f(ms[0]);
    f32 mx = ms[1] > ms[2] ? ms[1] : ms[2];
    f32 e0 = expf(ms[1] - mx), e1 = expf(ms[2] - mx), is = (f32)1.0 / (e0 + e1);
    *r0 = e0 * is; *r1 = e1 * is;
    *w0 = (f32)2.0 * sig_f(ms[3]); *w1 = (f32)2.0 * sig_f(ms[4]);
}

typedef struct { f32 *x0, *x1, *xr1, *xn1, *c1, *so, *x0m, *x1m, *xr2, *xn2, *c2, *fo; } LyrA;
static LyrA map_la(P8aModel *m, int l, int L) {
    int D=m->cfg.D, ism=(m->cfg.mode==P8A_MHC_2STREAM);
    size_t per_l = 8*(size_t)L*D + (ism ? 4*(size_t)L*D : 0) + 2*(size_t)L;
    f32 *p = m->act_buf + (size_t)l*per_l; LyrA a; memset(&a,0,sizeof(a));
    a.x0=p; p+=(size_t)L*D;
    if (ism) { a.x1=p; p+=(size_t)L*D; a.xr1=p; p+=(size_t)L*D; }
    a.xn1=p; p+=(size_t)L*D; a.c1=p; p+=(size_t)L*D;
    a.so=p; p+=(size_t)L*D; a.x0m=p; p+=(size_t)L*D;
    if (ism) { a.x1m=p; p+=(size_t)L*D; a.xr2=p; p+=(size_t)L*D; }
    a.xn2=p; p+=(size_t)L*D; a.c2=p; p+=(size_t)L*D;
    a.fo=p;
    return a;
}

static double ce_fwd(const f32 *logits, const int *tgt, int L, int V) {
    if (!tgt) return 0.0;
    double loss = 0.0; int nv = 0;
    for (int t=0;t<L;++t) {
        if (tgt[t] < 0) continue;
        const f32 *lt = logits + (size_t)t*V; f32 mx = lt[0];
        for (int i=1;i<V;++i) if (lt[i]>mx) mx=lt[i];
        double s = 0.0; for (int i=0;i<V;++i) s += exp((double)(lt[i]-mx));
        loss += (double)(mx - lt[tgt[t]]) + log(s); nv++;
    }
    return nv > 0 ? loss / (double)nv : 0.0;
}

static double ce_bwd(const f32 *logits, const int *tgt, f32 *dlog, int L, int V, f32 scale) {
    double ce = 0.0;
    for (int t=0;t<L;++t) {
        f32 *dl = dlog + (size_t)t*V;
        if (tgt[t] < 0) { memset(dl,0,(size_t)V*sizeof(f32)); continue; }
        const f32 *lt = logits + (size_t)t*V; f32 mx = lt[0];
        for (int i=1;i<V;++i) if (lt[i]>mx) mx=lt[i];
        double s = 0.0; for (int i=0;i<V;++i) { f32 e=expf(lt[i]-mx); dl[i]=e; s+=(double)e; }
        f32 is = (f32)(1.0/s); double pt = (double)dl[tgt[t]]*(double)is;
        ce += -log(pt>1e-15?pt:1e-15)*(double)scale;
        for (int i=0;i<V;++i) dl[i] = (dl[i]*is - (i==tgt[t]?(f32)1.0:(f32)0.0))*scale;
    }
    return ce;
}

static double trunk_fwd(P8aModel *m, int L, f32 **x_final_out, f32 **x_fn_out, f32 **cf_out) {
    int D=m->cfg.D, F=m->cfg.D_ff, H=m->cfg.H;
    int is_dyt=(m->cfg.mode==P8A_DYT), ism=(m->cfg.mode==P8A_MHC_2STREAM);
    size_t per_l = 8*(size_t)L*D + (ism ? 4*(size_t)L*D : 0) + 2*(size_t)L;
    size_t swz = seq_ws_sz(m->cfg), fwz = 3*(size_t)m->cfg.max_L*F;
    for (int l=0;l<m->cfg.n_layers;++l) {
        const P8aLayer *ly = &m->layers[l]; LyrA a = map_la(m, l, L);
        f32 *nx0 = (l+1<m->cfg.n_layers) ? map_la(m, l+1, L).x0 : (m->act_buf + (size_t)m->cfg.n_layers*per_l);
        f32 *nx1 = (l+1<m->cfg.n_layers && ism) ? map_la(m, l+1, L).x1 : (nx0 + (size_t)L*D);
        if (ism) {
            f32 p, r0, r1, w0, w1; mhc_params(ly->mhc_s1, &p, &r0, &r1, &w0, &w1);
            for (size_t i=0;i<(size_t)L*D;++i) a.xr1[i] = r0*a.x0[i] + r1*a.x1[i];
            norm_fwd(is_dyt, a.xr1, ly->gamma1, ly->beta1, ly->alpha1, a.xn1, a.c1, L, D);
            khl_within_fwd(ly, a.xn1, a.so, L, D, H, m->seq_buf + (size_t)l*swz);
            for (size_t i=0;i<(size_t)L*D;++i) { a.x0m[i]=p*a.x0[i]+((f32)1.0-p)*a.x1[i]+w0*a.so[i]; a.x1m[i]=((f32)1.0-p)*a.x0[i]+p*a.x1[i]+w1*a.so[i]; }
            mhc_params(ly->mhc_s2, &p, &r0, &r1, &w0, &w1);
            for (size_t i=0;i<(size_t)L*D;++i) a.xr2[i] = r0*a.x0m[i] + r1*a.x1m[i];
            norm_fwd(is_dyt, a.xr2, ly->gamma2, ly->beta2, ly->alpha2, a.xn2, a.c2, L, D);
            swiglu_fwd_b(ly, a.xn2, a.fo, L, D, F, m->ffn_buf + (size_t)l*fwz);
            for (size_t i=0;i<(size_t)L*D;++i) { nx0[i]=p*a.x0m[i]+((f32)1.0-p)*a.x1m[i]+w0*a.fo[i]; nx1[i]=((f32)1.0-p)*a.x0m[i]+p*a.x1m[i]+w1*a.fo[i]; }
        } else {
            norm_fwd(is_dyt, a.x0, ly->gamma1, ly->beta1, ly->alpha1, a.xn1, a.c1, L, D);
            khl_within_fwd(ly, a.xn1, a.so, L, D, H, m->seq_buf + (size_t)l*swz);
            for (size_t i=0;i<(size_t)L*D;++i) a.x0m[i] = a.x0[i] + a.so[i];
            norm_fwd(is_dyt, a.x0m, ly->gamma2, ly->beta2, ly->alpha2, a.xn2, a.c2, L, D);
            swiglu_fwd_b(ly, a.xn2, a.fo, L, D, F, m->ffn_buf + (size_t)l*fwz);
            for (size_t i=0;i<(size_t)L*D;++i) nx0[i] = a.x0m[i] + a.fo[i];
        }
    }
    f32 *xf = m->act_buf + (size_t)m->cfg.n_layers*per_l;
    f32 *x_comb = xf, *x_fn = xf + (size_t)(ism ? 2 : 1)*L*D, *cf = x_fn + (size_t)L*D;
    if (ism) {
        f32 *x1f = xf + (size_t)L*D;
        for (size_t i=0;i<(size_t)L*D;++i) x_comb[i] = (f32)0.5 * (xf[i] + x1f[i]);
        /* wait: overwrite xf[i] destroys x1f? No, read both into x_fn? Better keep x_comb in cf+L*D? Wait xf+2*L*D! */
    }
    norm_fwd(is_dyt, x_comb, m->gamma_final, m->beta_final, m->alpha_final, x_fn, cf, L, D);
    *x_final_out = x_comb; *x_fn_out = x_fn; *cf_out = cf;
    return 0.0;
}

static void trunk_bwd(P8aModel *m, int L, f32 *dX0, f32 *dX1) {
    int D=m->cfg.D, F=m->cfg.D_ff, H=m->cfg.H;
    int is_dyt=(m->cfg.mode==P8A_DYT), ism=(m->cfg.mode==P8A_MHC_2STREAM);
    size_t swz = seq_ws_sz(m->cfg), fwz = 3*(size_t)m->cfg.max_L*F;
    f32 *dTmp1 = dX1 + (size_t)L*D, *dTmp2 = dTmp1 + (size_t)L*D, *d0m = dTmp2 + (size_t)L*D, *d1m = d0m + (size_t)L*D;
    f32 *sub = d1m + (size_t)L*D + (size_t)2*L*m->cfg.V + 256;

    for (int l=m->cfg.n_layers-1;l>=0;--l) {
        const P8aLayer *ly = &m->layers[l]; LyrA a = map_la(m, l, L);
        if (ism) {
            f32 p, r0, r1, w0, w1; mhc_params(ly->mhc_s2, &p, &r0, &r1, &w0, &w1);
            f32 *dm = gptr(m, ly->mhc_s2), dp=0, dr0=0, dr1=0, dw0=0, dw1=0;
            memset(d0m, 0, (size_t)L*D*sizeof(f32)); memset(d1m, 0, (size_t)L*D*sizeof(f32));
            for (size_t i=0;i<(size_t)L*D;++i) {
                f32 g0=dX0[i], g1=dX1[i];
                dp += g0*(a.x0m[i]-a.x1m[i]) + g1*(a.x1m[i]-a.x0m[i]);
                dw0 += g0*a.fo[i]; dw1 += g1*a.fo[i];
                dTmp1[i] = g0*w0 + g1*w1;
                d0m[i] = p*g0 + ((f32)1.0-p)*g1; d1m[i] = ((f32)1.0-p)*g0 + p*g1;
            }
            memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
            swiglu_bwd_b(m, ly, a.xn2, dTmp1, dTmp2, L, D, F, m->ffn_buf+(size_t)l*fwz, sub);
            memset(dTmp1, 0, (size_t)L*D*sizeof(f32));
            norm_bwd(is_dyt, a.xr2, ly->gamma2, ly->alpha2, a.c2, dTmp2, dTmp1, gptr(m,ly->gamma2), is_dyt?gptr(m,ly->beta2):NULL, is_dyt?gptr(m,ly->alpha2):NULL, L, D);
            for (size_t i=0;i<(size_t)L*D;++i) { dr0+=dTmp1[i]*a.x0m[i]; dr1+=dTmp1[i]*a.x1m[i]; d0m[i]+=r0*dTmp1[i]; d1m[i]+=r1*dTmp1[i]; }
            dm[0]+=dp*p*((f32)1.0-p); f32 sdr=r0*dr0+r1*dr1; dm[1]+=r0*(dr0-sdr); dm[2]+=r1*(dr1-sdr);
            dm[3]+=dw0*w0*((f32)1.0-(f32)0.5*w0); dm[4]+=dw1*w1*((f32)1.0-(f32)0.5*w1);

            mhc_params(ly->mhc_s1, &p, &r0, &r1, &w0, &w1);
            dm = gptr(m, ly->mhc_s1); dp=0; dr0=0; dr1=0; dw0=0; dw1=0;
            for (size_t i=0;i<(size_t)L*D;++i) {
                f32 g0=d0m[i], g1=d1m[i];
                dp += g0*(a.x0[i]-a.x1[i]) + g1*(a.x1[i]-a.x0[i]);
                dw0 += g0*a.so[i]; dw1 += g1*a.so[i];
                dTmp1[i] = g0*w0 + g1*w1;
                dX0[i] = p*g0 + ((f32)1.0-p)*g1; dX1[i] = ((f32)1.0-p)*g0 + p*g1;
            }
            memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
            khl_within_bwd(m, ly, a.xn1, dTmp1, dTmp2, L, D, H, m->seq_buf+(size_t)l*swz, sub);
            memset(dTmp1, 0, (size_t)L*D*sizeof(f32));
            norm_bwd(is_dyt, a.xr1, ly->gamma1, ly->alpha1, a.c1, dTmp2, dTmp1, gptr(m,ly->gamma1), is_dyt?gptr(m,ly->beta1):NULL, is_dyt?gptr(m,ly->alpha1):NULL, L, D);
            for (size_t i=0;i<(size_t)L*D;++i) { dr0+=dTmp1[i]*a.x0[i]; dr1+=dTmp1[i]*a.x1[i]; dX0[i]+=r0*dTmp1[i]; dX1[i]+=r1*dTmp1[i]; }
            dm[0]+=dp*p*((f32)1.0-p); sdr=r0*dr0+r1*dr1; dm[1]+=r0*(dr0-sdr); dm[2]+=r1*(dr1-sdr);
            dm[3]+=dw0*w0*((f32)1.0-(f32)0.5*w0); dm[4]+=dw1*w1*((f32)1.0-(f32)0.5*w1);
        } else {
            memcpy(dTmp1, dX0, (size_t)L*D*sizeof(f32));
            memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
            swiglu_bwd_b(m, ly, a.xn2, dX0, dTmp2, L, D, F, m->ffn_buf+(size_t)l*fwz, sub);
            norm_bwd(is_dyt, a.x0m, ly->gamma2, ly->alpha2, a.c2, dTmp2, dTmp1, gptr(m,ly->gamma2), is_dyt?gptr(m,ly->beta2):NULL, is_dyt?gptr(m,ly->alpha2):NULL, L, D);
            memset(dTmp2, 0, (size_t)L*D*sizeof(f32));
            khl_within_bwd(m, ly, a.xn1, dTmp1, dTmp2, L, D, H, m->seq_buf+(size_t)l*swz, sub);
            memcpy(dX0, dTmp1, (size_t)L*D*sizeof(f32));
            norm_bwd(is_dyt, a.x0, ly->gamma1, ly->alpha1, a.c1, dTmp2, dX0, gptr(m,ly->gamma1), is_dyt?gptr(m,ly->beta1):NULL, is_dyt?gptr(m,ly->alpha1):NULL, L, D);
        }
    }
}

double p8a_forward(P8aModel *m, const int *tokens, const int *targets, int L, f32 *logits_out) {
    int D=m->cfg.D, V=m->cfg.V, ism=(m->cfg.mode==P8A_MHC_2STREAM);
    LyrA a0 = map_la(m, 0, L);
    for (int t=0;t<L;++t) {
        memcpy(a0.x0+(size_t)t*D, m->emb+(size_t)tokens[t]*D, (size_t)D*sizeof(f32));
        if (ism) memcpy(a0.x1+(size_t)t*D, m->emb+(size_t)tokens[t]*D, (size_t)D*sizeof(f32));
    }
    f32 *xf, *xfn, *cf; trunk_fwd(m, L, &xf, &xfn, &cf);
    f32 *logits = cf + (size_t)L*D;
    if (m->cfg.mode == P8A_TIED_HEAD) {
        p7d_gemm_nt_fwd(xfn, m->emb, m->b_head, logits, L, V, D);
    } else if (m->cfg.mode == P8A_LOWRANK_HEAD) {
        f32 *h = logits + (size_t)L*V;
        p7d_gemm_nt_fwd(xfn, m->W_h1, NULL, h, L, m->cfg.head_rank, D);
        p7d_gemm_nt_fwd(h, m->W_h2, m->b_head, logits, L, V, m->cfg.head_rank);
    } else {
        p7d_gemm_nt_fwd(xfn, m->W_head, m->b_head, logits, L, V, D);
    }
    if (logits_out) memcpy(logits_out, logits, (size_t)L*V*sizeof(f32));
    return ce_fwd(logits, targets, L, V);
}

double p8a_forward_backward(P8aModel *m, const int *tokens, const int *targets, int L) {
    int D=m->cfg.D, V=m->cfg.V, is_dyt=(m->cfg.mode==P8A_DYT), ism=(m->cfg.mode==P8A_MHC_2STREAM);
    p8a_forward(m, tokens, NULL, L, NULL);
    size_t per_l = 8*(size_t)L*D + (ism ? 4*(size_t)L*D : 0) + 2*(size_t)L;
    f32 *xf = m->act_buf + (size_t)m->cfg.n_layers*per_l;
    f32 *xfn = xf + (size_t)(ism?2:1)*L*D, *cf = xfn + (size_t)L*D, *logits = cf + (size_t)L*D;
    int nv=0; for (int t=0;t<L;++t) if (targets[t]>=0) nv++;
    f32 sc = nv>0 ? ((f32)1.0/(f32)nv) : (f32)0.0;
    f32 *dX0=m->grad_buf, *dX1=dX0+(size_t)L*D, *dTmp1=dX1+(size_t)L*D, *dTmp2=dTmp1+(size_t)L*D;
    f32 *dlog = dTmp2 + (size_t)3*L*D;
    double ce = ce_bwd(logits, targets, dlog, L, V, sc);
    memset(dTmp1, 0, (size_t)L*D*sizeof(f32));
    if (m->cfg.mode == P8A_TIED_HEAD) {
        p7d_gemm_nt_bwd(xfn, m->emb, dlog, dTmp1, gptr(m, m->emb), gptr(m, m->b_head), L, V, D);
    } else if (m->cfg.mode == P8A_LOWRANK_HEAD) {
        f32 *h = logits + (size_t)L*V, *dh = dlog + (size_t)L*V;
        memset(dh, 0, (size_t)L*(size_t)m->cfg.head_rank*sizeof(f32));
        p7d_gemm_nt_bwd(h, m->W_h2, dlog, dh, gptr(m, m->W_h2), gptr(m, m->b_head), L, V, m->cfg.head_rank);
        p7d_gemm_nt_bwd(xfn, m->W_h1, dh, dTmp1, gptr(m, m->W_h1), NULL, L, m->cfg.head_rank, D);
    } else {
        p7d_gemm_nt_bwd(xfn, m->W_head, dlog, dTmp1, gptr(m, m->W_head), gptr(m, m->b_head), L, V, D);
    }
    memset(dX0, 0, (size_t)L*D*sizeof(f32));
    norm_bwd(is_dyt, xf, m->gamma_final, m->alpha_final, cf, dTmp1, dX0, gptr(m,m->gamma_final), is_dyt?gptr(m,m->beta_final):NULL, is_dyt?gptr(m,m->alpha_final):NULL, L, D);
    if (ism) {
        for (size_t i=0;i<(size_t)L*D;++i) { dX0[i] *= (f32)0.5; dX1[i] = dX0[i]; }
    }
    trunk_bwd(m, L, dX0, dX1);
    f32 *de = gptr(m, m->emb);
    for (int t=0;t<L;++t) {
        f32 *row = de + (size_t)tokens[t]*D;
        for (int i=0;i<D;++i) row[i] += dX0[(size_t)t*D+i] + (ism ? dX1[(size_t)t*D+i] : (f32)0.0);
    }
    return ce;
}

/* ---------- Byte-Level Causal Stride-2 Conv Patcher (P5b) ---------- */
double p8a_patch2_forward(P8aModel *m, const int *bytes_in, const int *targets_next, int L_p) {
    int D=m->cfg.D, V=m->cfg.V;
    size_t per_l = 8*(size_t)L_p*D + 2*(size_t)L_p;
    f32 *epair = m->act_buf + (size_t)m->cfg.n_layers*per_l + 3*(size_t)L_p*D; /* [L_p x 2D] */
    LyrA a0 = map_la(m, 0, L_p);
    for (int t=0;t<L_p;++t) {
        memcpy(epair+(size_t)t*2*D,     m->emb+(size_t)bytes_in[2*t]*D,   (size_t)D*sizeof(f32));
        memcpy(epair+(size_t)t*2*D + D, m->emb+(size_t)bytes_in[2*t+1]*D, (size_t)D*sizeof(f32));
    }
    p7d_gemm_nt_fwd(epair, m->W_patch, m->b_patch, a0.x0, L_p, D, 2*D);
    f32 *xf, *xfn, *cf; trunk_fwd(m, L_p, &xf, &xfn, &cf);
    f32 *lg0 = epair + (size_t)L_p*2*D;
    f32 *h1_in = lg0 + (size_t)L_p*V;
    f32 *lg1 = h1_in + (size_t)L_p*2*D;
    p7d_gemm_nt_fwd(xfn, m->W_hp0, m->b_head, lg0, L_p, V, D);
    for (int t=0;t<L_p;++t) {
        memcpy(h1_in+(size_t)t*2*D, xfn+(size_t)t*D, (size_t)D*sizeof(f32));
        int b0_tgt = targets_next ? targets_next[2*t] : 0;
        if (b0_tgt < 0) memset(h1_in+(size_t)t*2*D+D, 0, (size_t)D*sizeof(f32));
        else memcpy(h1_in+(size_t)t*2*D+D, m->emb+(size_t)b0_tgt*D, (size_t)D*sizeof(f32));
    }
    p7d_gemm_nt_fwd(h1_in, m->W_hp1, m->b_head + V, lg1, L_p, V, 2*D);
    if (!targets_next) return 0.0;
    double lsum = 0.0; int nv = 0;
    for (int t=0;t<L_p;++t) {
        if (targets_next[2*t] >= 0)   { lsum += ce_fwd(lg0+(size_t)t*V, &targets_next[2*t], 1, V); nv++; }
        if (targets_next[2*t+1] >= 0) { lsum += ce_fwd(lg1+(size_t)t*V, &targets_next[2*t+1], 1, V); nv++; }
    }
    return nv > 0 ? lsum / (double)nv : 0.0;
}

double p8a_patch2_forward_backward(P8aModel *m, const int *bytes_in, const int *targets_next, int L_p) {
    int D=m->cfg.D, V=m->cfg.V;
    p8a_patch2_forward(m, bytes_in, targets_next, L_p);
    size_t per_l = 8*(size_t)L_p*D + 2*(size_t)L_p;
    f32 *xf = m->act_buf + (size_t)m->cfg.n_layers*per_l, *xfn = xf + (size_t)L_p*D, *cf = xfn + (size_t)L_p*D;
    f32 *epair = cf + (size_t)L_p*D, *lg0 = epair + (size_t)L_p*2*D, *h1_in = lg0 + (size_t)L_p*V, *lg1 = h1_in + (size_t)L_p*2*D;

    int nv = 0; for (int t=0;t<2*L_p;++t) if (targets_next[t]>=0) nv++;
    f32 sc = nv>0 ? ((f32)1.0/(f32)nv) : (f32)0.0;

    f32 *dX0=m->grad_buf, *dX1=dX0+(size_t)L_p*D, *dTmp1=dX1+(size_t)L_p*D, *dTmp2=dTmp1+(size_t)L_p*D;
    f32 *dlg0=dTmp2+(size_t)3*L_p*D, *dlg1=dlg0+(size_t)L_p*V;
    f32 *dh1_in = (f32 *)malloc((size_t)L_p*2*D*sizeof(f32));
    f32 *depair = (f32 *)malloc((size_t)L_p*2*D*sizeof(f32));
    double ce = 0.0;
    for (int t=0;t<L_p;++t) {
        ce += ce_bwd(lg0+(size_t)t*V, &targets_next[2*t], dlg0+(size_t)t*V, 1, V, sc);
        ce += ce_bwd(lg1+(size_t)t*V, &targets_next[2*t+1], dlg1+(size_t)t*V, 1, V, sc);
    }
    memset(dh1_in, 0, (size_t)L_p*2*D*sizeof(f32));
    p7d_gemm_nt_bwd(h1_in, m->W_hp1, dlg1, dh1_in, gptr(m, m->W_hp1), gptr(m, m->b_head + V), L_p, V, 2*D);
    memset(dTmp1, 0, (size_t)L_p*D*sizeof(f32));
    f32 *de = gptr(m, m->emb);
    for (int t=0;t<L_p;++t) {
        for (int i=0;i<D;++i) dTmp1[(size_t)t*D+i] += dh1_in[(size_t)t*2*D+i];
        int bt = targets_next[2*t];
        if (bt >= 0) for (int i=0;i<D;++i) de[(size_t)bt*D+i] += dh1_in[(size_t)t*2*D+D+i];
    }
    p7d_gemm_nt_bwd(xfn, m->W_hp0, dlg0, dTmp1, gptr(m, m->W_hp0), gptr(m, m->b_head), L_p, V, D);
    memset(dX0, 0, (size_t)L_p*D*sizeof(f32));
    norm_bwd(0, xf, m->gamma_final, NULL, cf, dTmp1, dX0, gptr(m,m->gamma_final), NULL, NULL, L_p, D);
    trunk_bwd(m, L_p, dX0, dX1);
    memset(depair, 0, (size_t)L_p*2*D*sizeof(f32));
    p7d_gemm_nt_bwd(epair, m->W_patch, dX0, depair, gptr(m, m->W_patch), gptr(m, m->b_patch), L_p, D, 2*D);
    for (int t=0;t<L_p;++t) {
        for (int i=0;i<D;++i) {
            de[(size_t)bytes_in[2*t]*D+i]   += depair[(size_t)t*2*D+i];
            de[(size_t)bytes_in[2*t+1]*D+i] += depair[(size_t)t*2*D+D+i];
        }
    }
    free(dh1_in); free(depair);
    return ce;
}

void p8a_adamw_step(P8aModel *m, float lr, float wd, float clip_norm, int geo_mode, float gate_lr_mult) {
    double g2 = 0.0;
    #pragma omp parallel for reduction(+:g2) schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i=0;i<m->n_params;++i) { f32 g=m->grads[i]; if(!isfinite(g)) g=0; g2+=(double)g*(double)g; }
    f32 gn=(f32)sqrt(g2), sc=(clip_norm>0.0f && gn>(f32)clip_norm)?((f32)clip_norm/(gn+(f32)1e-8)):(f32)1.0;
    m->adam_step++;
    const f32 b1=(f32)0.9, b2=(f32)0.999, eps=(f32)1e-8;
    f32 ib1=(f32)1.0/((f32)1.0-powf(b1,(f32)m->adam_step)), ib2=(f32)1.0/((f32)1.0-powf(b2,(f32)m->adam_step));
    #pragma omp parallel for schedule(static) if(m->n_params >= 100000ULL)
    for (size_t i=0;i<m->n_params;++i) {
        f32 g=m->grads[i]; if(!isfinite(g)) g=0; g*=sc;
        f32 mt=b1*m->m_adam[i]+((f32)1.0-b1)*g, vt=b2*m->v_adam[i]+((f32)1.0-b2)*g*g;
        m->m_adam[i]=mt; m->v_adam[i]=vt;
        int is_g = (geo_mode && m->gate_mask && m->gate_mask[i]);
        f32 lri = (f32)lr * (is_g ? (f32)gate_lr_mult : (f32)1.0);
        f32 wdi = is_g ? (f32)0.0 : (f32)wd;
        f32 p = m->params[i];
        p -= lri * ((mt*ib1)/(sqrtf(vt*ib2)+eps) + wdi*p);
        m->params[i] = p;
    }
}
