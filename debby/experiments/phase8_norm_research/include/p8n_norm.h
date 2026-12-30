#ifndef PHASE8_NORM_RESEARCH_H
#define PHASE8_NORM_RESEARCH_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8N_RESTRICT __restrict__
extern "C" {
#else
#define P8N_RESTRICT restrict
#endif

/* Phase 8 Norm Research Suite on 1M within-head-wrap KHL-v3.
 * Uses f32 & FP64 macro mapping from p7d_ffn.h when compiled with -DP7D_USE_FP64. */

typedef enum {
    P8N_RMSNORM         = 0, /* N0: Standard RMSNorm (D params/norm) */
    P8N_L1_SCALAR       = 1, /* N1: Zero-square, zero-sqrt 1-scalar L1-GeoNorm */
    P8N_RATIONAL_SOFT   = 2, /* N2: Zero-sqrt, zero-tanh Rational SoftSphere Norm */
    P8N_SPHERE_KHL      = 3, /* N3: Norm-free hyperspherical geodesic residual (SphereKHL) */
    P8N_SPHERE_TIED     = 4, /* N3b: SphereKHL + spherical cosine-temp tied output head */
    P8N_EMA_ONLINE_NORM = 5, /* N4: Causal streaming EMA scalar RMS self-norm */
    P8N_MODE_COUNT      = 6
} P8nMode;

typedef struct {
    P8nMode mode;
    int V;
    int D;
    int D_ff;
    int H;
    int n_layers;
    int max_L;
} P8nConfig;

typedef struct {
    /* Standard norm param arrays (NULL for SphereKHL modes):
     *   N0_rmsnorm:         [D] (gamma)
     *   N1_l1_scalar:       [1] (g)
     *   N2_rational_soft:   [2] (g, c where delta = softplus(c))
     *   N4_ema_online_norm: [2] (g, logit_rho where rho = sigmoid(logit_rho)) */
    f32 *norm1, *norm2;
    /* SphereKHL geodesic residual scalars (NULL for non-sphere modes):
     *   alpha = sigmoid(logit_alpha), h' = norm(h + alpha * (norm(f(h)) - h)) */
    f32 *alpha1, *alpha2;
    f32 *Wq, *Wk, *Wv, *Wo, *W_bind;
    f32 *W_g1, *b_g1, *W_g2, *b_g2, *W_g3, *b_g3, *W_g4, *b_g4;
    f32 *scalars; /* [1 + H + 3*(D/2)] */
    f32 *W1, *W3, *W2;
} P8nLayer;

typedef struct {
    P8nConfig cfg;
    size_t n_params;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *gate_mask; /* 1 for b_g1..b_g4, scalars, and all norm/sphere/temp scalars */
    f32 *emb;           /* [V x D] */
    f32 *norm_final;    /* NULL for SphereKHL modes */
    f32 *W_head;        /* [V x D] (NULL for N3b_sphere_tied) */
    f32 *s_temp;        /* [1] log-temperature for N3b_sphere_tied */
    f32 *b_head;        /* [V] */
    P8nLayer *layers;
    f32 *act_buf, *seq_buf, *ffn_buf, *grad_buf;
    int adam_step;
} P8nModel;

const char *p8n_mode_name(P8nMode mode);
int    p8n_mode_from_name(const char *name, P8nMode *out);
int    p8n_is_sphere(P8nMode mode);
size_t p8n_norm_param_count(P8nMode mode, int D);
size_t p8n_count_params(P8nConfig cfg);

void   p8n_model_init(P8nModel *m, P8nConfig cfg, uint64_t seed, int alloc_train);
void   p8n_model_free(P8nModel *m);
void   p8n_model_zero_grad(P8nModel *m);

double p8n_forward(P8nModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8n_forward_backward(P8nModel *m, const int *tokens, const int *targets, int L);
void   p8n_adamw_step(P8nModel *m, float lr, float wd, float clip_norm, int geo_mode, float gate_lr_mult);

/* Exported standalone norm kernels (used by both p8n_engine and --microbench) */
void p8n_norm_fwd_kernel(P8nMode mode, const f32 *X, const f32 *p, f32 *Y, f32 *cache, int L, int D);
void p8n_norm_bwd_kernel(P8nMode mode, const f32 *X, const f32 *p, const f32 *cache,
                         const f32 *dY, f32 *dX, f32 *dp, int L, int D);
void p8n_sphere_norm_fwd(const f32 *X, f32 *Y, f32 *inv_r, int L, int D);
void p8n_sphere_step_fwd(const f32 *H, const f32 *F, const f32 *logit_alpha,
                         f32 *U, f32 *H_out, f32 *cache, int L, int D);

#ifdef __cplusplus
}
#endif
#endif /* PHASE8_NORM_RESEARCH_H */
