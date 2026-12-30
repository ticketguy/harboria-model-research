#ifndef PHASE8_10M_GATE_H
#define PHASE8_10M_GATE_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8G_RESTRICT __restrict__
extern "C" {
#else
#define P8G_RESTRICT restrict
#endif

/* =========================================================================
 *  PHASE 8 INTEGRATED 10M CANDIDATE GATE
 *  Locked to PREREGISTERED_GATE_PROTOCOL.md (zero unverified additions):
 *    0. frozen_khl_v3          : legacy cross-head wrap + RMSNorm + uniform AdamW + SwiGLU@100
 *    1. khl_v3_rsln_p4_swiglu  : within-head wrap + RSLN (N2) + Geo-AdamW (P4) + SwiGLU@100
 *    2. khl_v3_rsln_p4_sgb100  : within-head wrap + RSLN (N2) + Geo-AdamW (P4) + SGB@100 (f2)
 * ========================================================================= */

typedef enum {
    P8G_FROZEN_KHL_V3          = 0,
    P8G_KHL_V3_RSLN_P4_SWIGLU  = 1,
    P8G_KHL_V3_RSLN_P4_SGB100  = 2,
    P8G_VARIANT_COUNT          = 3
} P8gVariant;

typedef struct {
    P8gVariant variant;
    P7dFfnConfig ffn;
    int V;
    int D;
    int H;
    int n_layers;
    int max_L;
    int within_head_wrap;  /* 0 = legacy cross-head wrap, 1 = strictly within-head */
    int use_rsln;          /* 0 = RMSNorm (D params/norm), 1 = RSLN (2 scalars/norm) */
    int geo_mode;          /* 0 = uniform AdamW, 1 = P4 Geo-AdamW (3x LR, 0 WD on gates/poles/norms) */
    float gate_lr_mult;    /* 3.0f when geo_mode == 1 */
} P8gConfig;

typedef struct {
    f32 *norm1;            /* [D] for RMSNorm, [2] (g, c) for RSLN */
    f32 *norm2;            /* [D] for RMSNorm, [2] (g, c) for RSLN */
    f32 *Wq, *Wk, *Wv, *Wo;
    f32 *W_bind;
    f32 *W_g1, *b_g1;
    f32 *W_g2, *b_g2;
    f32 *W_g3, *b_g3;
    f32 *W_g4, *b_g4;
    f32 *scalars;          /* [1 + H + 3*(D/2)] */
    f32 *ffn_params;
} P8gLayer;

typedef struct {
    P8gConfig cfg;
    size_t n_params;
    size_t norm_params_total;
    size_t ffn_params_per_layer;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *gate_mask;    /* 1 for b_g1..b_g4, scalars, norm1, norm2, norm_final */
    int adam_step;
    int has_train;

    f32 *emb;
    P8gLayer *layers;
    f32 *norm_final;       /* [D] for RMSNorm, [2] for RSLN */
    f32 *W_head;
    f32 *b_head;

    f32 *act_buf;
    f32 *seq_buf;
    f32 *ffn_buf;
    f32 *state_buf;
    f32 *grad_buf;
} P8gModel;

const char *p8g_variant_name(P8gVariant v);
int p8g_variant_from_name(const char *name, P8gVariant *out);

P8gConfig p8g_cfg_books(P8gVariant v);
P8gConfig p8g_cfg_passcode(P8gVariant v);
P8gConfig p8g_cfg_s5(P8gVariant v);
P8gConfig p8g_cfg_mini(P8gVariant v);

size_t p8g_count_params(P8gConfig cfg);
void   p8g_model_init(P8gModel *m, P8gConfig cfg, uint64_t seed, int alloc_train);
void   p8g_model_free(P8gModel *m);
void   p8g_model_zero_grad(P8gModel *m);

double p8g_forward(P8gModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8g_forward_backward(P8gModel *m, const int *tokens, const int *targets, int L);
void   p8g_adamw_step(P8gModel *m, float lr, float wd, float clip_norm);

#ifdef __cplusplus
}
#endif

#endif /* PHASE8_10M_GATE_H */
