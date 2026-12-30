#ifndef PHASE8B_BLOCKS_H
#define PHASE8B_BLOCKS_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8B_RESTRICT __restrict__
extern "C" {
#else
#define P8B_RESTRICT restrict
#endif

/* Uses f32, expf/logf/sqrtf/cosf/sinf/tanhf/powf/fabsf typedefs from p7d_ffn.h
 * (compile BOTH p7d_ffn_kernels.c and p8b_engine.c with -DP7D_USE_FP64 for FP64). */

/* =========================================================================
 *  PHASE 8B: COMPLETE KHL-NATIVE BLOCK PROTOTYPES
 *    0. rope_base         : Standard RoPE-Transformer + SwiGLU control
 *    1. khl_v3_base       : Untouched KHL-v3 (W_bind, cross-head wrap, SwiGLU)
 *    2. b1_unified_noffn  : Single-sublayer dual-query memory-gated block (NO FFN!)
 *                           Reinvests entire SwiGLU budget into wider d_mem=29!
 *    3. b2_native_v4      : Holistic redesign: dwconv4 (no wrap) + split_tau
 *                           (>=2 heads @0.0, rest @-3.0) + head RMSNorm + SiLU gate
 *                           + reclaimed FFN (SwiGLU or Phase 7D native FFN!) + wd=0 gates
 *    4. b3_surprise_routed: B2 + innovation-surprise write gating (tanh(||e||/sqrt(d)))
 *                           + cross-layer gated surprise residual routing (l -> l+1)
 * ========================================================================= */

typedef enum {
    P8B_ROPE_BASE          = 0,
    P8B_KHL_V3_BASE        = 1,
    P8B_B1_UNIFIED_NOFFN   = 2,
    P8B_B2_NATIVE_V4       = 3,
    P8B_B3_SURPRISE_ROUTED = 4,
    P8B_B4_CONSOLIDATED_SURP = 5, /* Zero-FFN single operator: Mem+DualQ-NL+SurpWrite/Route+Norm+Conv/SplitTau/Laplace */
    P8B_ARCH_COUNT         = 6
} P8bArch;

typedef struct {
    P8bArch arch;
    P7dFfnConfig ffn;  /* used for rope_base, khl_v3_base, b2_native_v4, b3_surprise_routed */
    int V;
    int D;
    int H;
    int d_mem;         /* = D/H for standard archs; expanded (e.g. 29) for b1_unified_noffn! */
    int n_layers;
    int max_L;
    int split_tau;     /* 1 = heterogeneous split_tau (>=2 heads @0.0, rest @-3.0) */
    int wd_zero_gates; /* 1 = zero weight decay on gate biases, conv taps, scalars, alpha_surp */
} P8bModelConfig;

typedef struct {
    f32 *gamma1;       /* [D] */
    f32 *gamma2;       /* [D] (NULL for B1 no-FFN) */
    f32 *Wq;           /* [D_mem x D] (dual-query q1 for B1) */
    f32 *Wq2;          /* [D_mem x D] (B1 only) */
    f32 *Wk;           /* [D_mem x D] */
    f32 *Wv;           /* [D_mem x D] */
    f32 *Wo;           /* [D x D_mem] */
    f32 *W_bind;       /* [D x D] (KHL-v3 base only) */
    f32 *Kc_q, *Kc_k;  /* [D_mem x 4] causal depthwise conv k=4 (B1/B2/B3) */
    f32 *Kc_q2;        /* [D_mem x 4] (B1 only) */
    f32 *o_norm_g;     /* [D_mem] per-head output RMSNorm gain (B1/B2/B3) */
    f32 *W_og, *b_og;  /* [D_mem x D], [D_mem] SiLU output gate (B1/B2/B3) */
    f32 *W_g1, *b_g1;  /* [H x D], [H] */
    f32 *W_g2, *b_g2;  /* [H x D], [H] */
    f32 *W_g3, *b_g3;  /* [H x D], [H] */
    f32 *W_g4, *b_g4;  /* [H x D], [H] */
    f32 *alpha_surp;   /* [H] surprise write-gate coupling (B3 only) */
    f32 *W_surp;       /* [D x D_mem] cross-layer surprise projection (B3 only) */
    f32 *scalars;      /* [1 + H + 3*C] where C = D/2 */
    f32 *ffn_params;   /* NULL for B1 no-FFN */
} P8bLayer;

typedef struct {
    P8bModelConfig cfg;
    size_t n_params;
    size_t ffn_params_per_layer;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *no_wd_mask; /* 1 for biases/scalars/gates/conv taps when wd_zero_gates=1 */
    f32 *emb, *gamma_final, *W_head, *b_head;
    P8bLayer *layers;
    f32 *rope_cos, *rope_sin;
    f32 *act_buf, *seq_buf, *ffn_buf, *state_buf, *grad_buf;
    int has_train;
    int adam_step;
} P8bModel;

const char *p8b_arch_name(P8bArch a);
size_t p8b_count_params(P8bModelConfig cfg);
void   p8b_model_init(P8bModel *m, P8bModelConfig cfg, uint64_t seed, int alloc_train);
void   p8b_model_free(P8bModel *m);
void   p8b_model_zero_grad(P8bModel *m);
double p8b_forward(P8bModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8b_forward_backward(P8bModel *m, const int *tokens, const int *targets, int L);
void   p8b_adamw_step(P8bModel *m, float lr, float weight_decay, float clip_norm);

#ifdef __cplusplus
}
#endif
#endif
