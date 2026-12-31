#ifndef PHASE8_CHUNKED_V2_H
#define PHASE8_CHUNKED_V2_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8V2_RESTRICT __restrict__
extern "C" {
#else
#define P8V2_RESTRICT restrict
#endif

/* =========================================================================
 *  PHASE 8 CHUNKED V2: PARALLEL DESIGN 2 + MERGED DESIGN 1+2 + 2-BIT SIEVE
 *  All 4 variants run on the exact 5/5 Gate Winner trunk:
 *    KHL-v3 + within-head wrap + RSLN v1 (2 scalars/site) + Geo-AdamW v1
 *
 *  Variants:
 *    0. combo_a_swiglu    : Control — Full 100% SwiGLU (98,304 FFN p/layer @1M)
 *    1. d2_v2_par50       : Design 2 Fixed (50.1% FFN, 4T parallel slice-chunks,
 *                           KHL-state-conditioned FWHT Cross-Coordinator, 2-bit Sieve head)
 *    2. d2_v2_par75       : Design 2 Scaled (75.1% FFN, 4T parallel slice-chunks,
 *                           KHL-state-conditioned FWHT Cross-Coordinator, 2-bit Sieve head)
 *    3. d12_merged_sieve  : Merged Design 1 + Design 2 (Kestrel Storage-Native):
 *                           25% Hot RAM Butterfly Core (4T parallel) + M=8 Cold Contiguous
 *                           Slabs (Top-2 active via 2-Stage 1-Bit Sieve) + Unified State-
 *                           Conditioned FWHT Cross-Coordinator + 2-Bit LM-Head Sieve
 * ========================================================================= */

typedef enum {
    P8V2_COMBO_A_SWIGLU   = 0,
    P8V2_D2_V2_PAR50      = 1,
    P8V2_D2_V2_PAR75      = 2,
    P8V2_D12_MERGED_SIEVE = 3,
    P8V2_VARIANT_COUNT    = 4
} P8v2Variant;

typedef struct {
    P8v2Variant variant;
    int D;
    int H;
    int state_dim; /* 3 * H */

    /* SwiGLU control */
    int d_ff;

    /* Design 2 / Hot Butterfly Core */
    int n_groups;  /* G = 4 parallel slice-chunks (1 thread/chunk on 4T!) */
    int r_group;   /* Hidden width per slice-chunk in each butterfly stage */

    /* Merged Design 1 Cold Contiguous Slab Bank (used by d12_merged_sieve) */
    int n_chunks;    /* Total cold slabs M (8) */
    int top_k;       /* Active cold slabs per token (2) */
    int r_chunk;     /* Hidden width per cold slab (24 @1M) */
    int sieve_short; /* 1-bit Stage-1 shortlist size (4 of 8) */
} P8v2FfnConfig;

typedef struct {
    P8v2Variant variant;
    P8v2FfnConfig ffn;
    int V;
    int D;
    int H;
    int n_layers;
    int max_L;
    int within_head_wrap; /* 1 */
    int use_rsln;         /* 1 */
    int geo_mode;         /* 1 */
    float gate_lr_mult;   /* 3.0f */
} P8v2Config;

typedef struct {
    f32 *norm1;
    f32 *norm2;
    f32 *Wq, *Wk, *Wv, *Wo;
    f32 *W_bind;
    f32 *W_g1, *b_g1;
    f32 *W_g2, *b_g2;
    f32 *W_g3, *b_g3;
    f32 *W_g4, *b_g4;
    f32 *scalars;
    f32 *ffn_params;
} P8v2Layer;

typedef struct {
    P8v2Config cfg;
    size_t n_params;
    size_t norm_params_total;
    size_t ffn_params_per_layer;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *gate_mask;
    int adam_step;
    int has_train;

    f32 *emb;
    P8v2Layer *layers;
    f32 *norm_final;
    f32 *W_head;
    f32 *b_head;

    f32 *act_buf;
    f32 *seq_buf;
    f32 *ffn_buf;
    f32 *state_buf;
    f32 *grad_buf;
} P8v2Model;

/* Prebuilt 2-Bit (or 1-Bit) LM-Head Sieve index for fast inference */
typedef struct {
    int V, D, bits;
    f32 *row_sc;     /* [V] optimal L2 scale */
    int8_t *q_mat;   /* [V * D] quantized weights in {-3,-1,+1,+3} (2-bit) or {-1,+1} (1-bit) */
} P8v2LmSieveIndex;

typedef struct {
    int bits;
    int top_k;
    double exact_ppl;
    double sieve_ppl;
    double top1_match;
    double target_recall;
    double mean_kl;
    double exact_us_tok;
    double sieve_us_tok;
    double bw_ratio_fp32;
    double bw_ratio_q4;
} P8v2SieveMetrics;

/* Per-layer FFN geometry diagnostic stats */
typedef struct {
    double ffn_gain[8]; /* mean ||Delta_ffn|| / ||x_mid|| per layer */
    double ffn_cos[8];  /* mean cos(x_mid, Delta_ffn) per layer */
} P8v2LayerGeom;

const char *p8v2_variant_name(P8v2Variant v);
int p8v2_variant_from_name(const char *name, P8v2Variant *out);

P8v2Config p8v2_cfg_books(P8v2Variant v);
P8v2Config p8v2_cfg_passcode(P8v2Variant v);
P8v2Config p8v2_cfg_s5(P8v2Variant v);
P8v2Config p8v2_cfg_mini(P8v2Variant v);

size_t p8v2_ffn_param_count(P8v2FfnConfig cfg);
size_t p8v2_ffn_active_param_count(P8v2FfnConfig cfg);
size_t p8v2_ffn_ws_floats(P8v2FfnConfig cfg, int max_L);
size_t p8v2_ffn_grad_ws_floats(P8v2FfnConfig cfg, int max_L);
void   p8v2_ffn_init(P8v2FfnConfig cfg, f32 *params, uint64_t *rng, int n_layers);
void   p8v2_ffn_fwd(P8v2FfnConfig cfg, const f32 *params,
                    const f32 *X, const f32 *state_feat,
                    f32 *Y, int L, f32 *ws);
void   p8v2_ffn_bwd(P8v2FfnConfig cfg, const f32 *params,
                    const f32 *X, const f32 *state_feat,
                    const f32 *dY, f32 *dX, f32 *d_state_feat,
                    f32 *d_params, int L, const f32 *ws, f32 *gws);

size_t p8v2_count_params(P8v2Config cfg);
void   p8v2_model_init(P8v2Model *m, P8v2Config cfg, uint64_t seed, int alloc_train);
void   p8v2_model_free(P8v2Model *m);
void   p8v2_model_zero_grad(P8v2Model *m);

double p8v2_forward(P8v2Model *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8v2_forward_diag(P8v2Model *m, const int *tokens, const int *targets, int L,
                         f32 *logits_out, f32 *x_fn_out, P8v2LayerGeom *geom_acc);
double p8v2_forward_backward(P8v2Model *m, const int *tokens, const int *targets, int L);
void   p8v2_adamw_step(P8v2Model *m, float lr, float wd, float clip_norm);

/* Fast 2-bit / 1-bit LM-Head Sieve index & benchmark */
void p8v2_sieve_build(const P8v2Model *m, int bits, P8v2LmSieveIndex *idx);
void p8v2_sieve_free(P8v2LmSieveIndex *idx);
void p8v2_eval_lm_head_sieve(const P8v2Model *m, const f32 *x_fn_all, const int *targets_all,
                             int n_eval, int bits, int top_k, P8v2SieveMetrics *out);

#ifdef __cplusplus
}
#endif

#endif /* PHASE8_CHUNKED_V2_H */
