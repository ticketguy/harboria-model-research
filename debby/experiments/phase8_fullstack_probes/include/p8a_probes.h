#ifndef PHASE8A_PROBES_H
#define PHASE8A_PROBES_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8A_RESTRICT __restrict__
extern "C" {
#else
#define P8A_RESTRICT restrict
#endif

/* Full-stack non-FFN probes (P1..P6) built around clean within-head-wrap KHL-v3
 * (uses f32 & FP64 macro mapping from p7d_ffn.h when compiled with -DP7D_USE_FP64). */

typedef enum {
    P8A_BASE          = 0, /* Within-head-wrap KHL-v3 + RMSNorm + untied W_head + Pre-Norm Res */
    P8A_DYT           = 1, /* P1: Norm-free DyT (gamma * tanh(alpha * x) + beta) */
    P8A_TIED_HEAD     = 2, /* P2a: Weight-tied E^T output head (reinvest into L=4) */
    P8A_LOWRANK_HEAD  = 3, /* P2b: Low-rank r=64 bottleneck output head */
    P8A_MHC_2STREAM   = 4, /* P3: 2-stream doubly-stochastic Birkhoff manifold residual (mHC) */
    P8A_BYTE_STRIDE1  = 5, /* P5a: Raw byte-level V=256 (matched params) */
    P8A_BYTE_PATCH2   = 6, /* P5b: Raw byte-level V=256 + causal stride-2 conv patcher */
    P8A_MODE_COUNT    = 7
} P8aMode;

typedef struct {
    P8aMode mode;
    int V;
    int D;
    int D_ff;
    int H;
    int n_layers;
    int max_L;       /* max sequence length (in tokens or stride-2 patches) */
    int head_rank;   /* for P8A_LOWRANK_HEAD (e.g. 64) */
    int stagger_g3;  /* 1 = staggered b_g3 [1.5..6.0] */
    int split_tau;   /* 1 = heterogeneous split_tau (>=2 heads @0.0, rest @-3.0) */
} P8aConfig;

typedef struct {
    f32 *gamma1, *beta1, *alpha1; /* alpha/beta used only for DyT */
    f32 *gamma2, *beta2, *alpha2;
    f32 *Wq, *Wk, *Wv, *Wo, *W_bind;
    f32 *W_g1, *b_g1, *W_g2, *b_g2, *W_g3, *b_g3, *W_g4, *b_g4;
    f32 *scalars;                 /* [1 + H + 3*(D/2)] */
    f32 *W1, *W3, *W2;            /* SwiGLU [D_ff x D], [D_ff x D], [D x D_ff] */
    f32 *mhc_s1;                  /* [5]: theta, r0, r1, w0, w1 (P8A_MHC_2STREAM) */
    f32 *mhc_s2;                  /* [5] */
} P8aLayer;

typedef struct {
    P8aConfig cfg;
    size_t n_params;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *gate_mask; /* 1 for b_g1..b_g4 and scalars (used by Probe P4 geo-AdamW) */
    f32 *emb;           /* [V x D] */
    f32 *W_patch, *b_patch; /* [D x 2D], [D] for P8A_BYTE_PATCH2 */
    f32 *gamma_final, *beta_final, *alpha_final;
    f32 *W_head;        /* [V x D] (NULL if TIED or LOWRANK or PATCH2) */
    f32 *W_h1, *W_h2;   /* [r x D], [V x r] for LOWRANK */
    f32 *W_hp0, *W_hp1; /* [V x D], [V x 2D] for P8A_BYTE_PATCH2 (predicts b_{2t+2} and b_{2t+3}) */
    f32 *b_head;        /* [V] (or b_hp0/b_hp1 [V] each for PATCH2 -> total 2*V) */
    P8aLayer *layers;
    f32 *act_buf, *seq_buf, *ffn_buf, *grad_buf;
    int adam_step;
} P8aModel;

const char *p8a_mode_name(P8aMode mode);
size_t p8a_count_params(P8aConfig cfg);
void   p8a_model_init(P8aModel *m, P8aConfig cfg, uint64_t seed, int alloc_train);
void   p8a_model_free(P8aModel *m);
void   p8a_model_zero_grad(P8aModel *m);
double p8a_forward(P8aModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8a_forward_backward(P8aModel *m, const int *tokens, const int *targets, int L);
/* For P8A_BYTE_PATCH2: bytes_in has length 2*L_p; targets_next has length 2*L_p (-1 ignores). */
double p8a_patch2_forward(P8aModel *m, const int *bytes_in, const int *targets_next, int L_p);
double p8a_patch2_forward_backward(P8aModel *m, const int *bytes_in, const int *targets_next, int L_p);
void   p8a_adamw_step(P8aModel *m, float lr, float wd, float clip_norm, int geo_mode, float gate_lr_mult);

#ifdef __cplusplus
}
#endif
#endif
