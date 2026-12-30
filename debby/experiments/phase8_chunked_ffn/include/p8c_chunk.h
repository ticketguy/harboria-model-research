#ifndef PHASE8_CHUNKED_FFN_H
#define PHASE8_CHUNKED_FFN_H

#include <stddef.h>
#include <stdint.h>
#include "p7d_ffn.h"

#ifdef __cplusplus
#define P8C_RESTRICT __restrict__
extern "C" {
#else
#define P8C_RESTRICT restrict
#endif

/* =========================================================================
 *  PHASE 8 CHUNKED PARALLEL-THINKING FFN + CROSS-COORDINATOR + SIEVE
 *  All 5 variants share the exact 5/5 Gate Winner KHL-v3 trunk:
 *    within-head wrap + RSLN v1 (2 scalars/site) + Geo-AdamW v1 (3x LR, 0 WD)
 *
 *  Variants:
 *    0. combo_a_swiglu       : Control A — Full SwiGLU@100 (exact Gate Winner)
 *    1. combo_a_swiglu50     : Control B — Half SwiGLU@50
 *    2. d1_chunk_coord       : Design 1 — Sparse Active Contiguous Chunks (M=8, Top-3)
 *                              + Always-on Grammar Stem (12.5%) + FWHT Pairwise Cross-Coordinator
 *    3. d1_chunk_coord_sieve : Design 1 + Lila-style 2-Stage 1-Bit Coarse-to-Fine Chunk Sieve
 *                              (Stage 1: 1-bit sign sketch 8->5; Stage 2: exact Top-3)
 *    4. d2_compact_coord     : Design 2 — Compact 2-Stage Butterfly-Chunked FFN (G=4 slices,
 *                              50% stored & active, 2x nonlinear width) + FWHT Cross-Coordinator
 * ========================================================================= */

typedef enum {
    P8C_COMBO_A_SWIGLU       = 0,
    P8C_COMBO_A_SWIGLU50     = 1,
    P8C_D1_CHUNK_COORD       = 2,
    P8C_D1_CHUNK_COORD_SIEVE = 3,
    P8C_D2_COMPACT_COORD     = 4,
    P8C_VARIANT_COUNT        = 5
} P8cVariant;

typedef struct {
    P8cVariant variant;
    int D;
    int H;
    int state_dim; /* 3 * H */

    /* SwiGLU controls */
    int d_ff;

    /* Design 1 (Sparse Contiguous Chunks + Cross-Coordinator + optional 1-Bit Sieve) */
    int r_stem;      /* Always-on grammar stem hidden width */
    int n_chunks;    /* Total contiguous chunks M (e.g. 8) */
    int top_k;       /* Active chunks per token k (e.g. 3) */
    int r_chunk;     /* Hidden width per chunk */
    int use_sieve;   /* 0 = exact router, 1 = 2-stage 1-bit coarse-to-fine sieve */
    int sieve_short; /* Stage-1 shortlist size (e.g. 5 of 8) */

    /* Design 2 (Compact 2-Stage Butterfly-Chunked + Cross-Coordinator) */
    int n_groups;    /* Parallel slice groups G (4) */
    int r_group;     /* Hidden width per slice-chunk in each stage */
} P8cFfnConfig;

typedef struct {
    P8cVariant variant;
    P8cFfnConfig ffn;
    int V;
    int D;
    int H;
    int n_layers;
    int max_L;
    int within_head_wrap; /* 1 */
    int use_rsln;         /* 1 */
    int geo_mode;         /* 1 */
    float gate_lr_mult;   /* 3.0f */
} P8cConfig;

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
} P8cLayer;

typedef struct {
    P8cConfig cfg;
    size_t n_params;
    size_t norm_params_total;
    size_t ffn_params_per_layer;
    f32 *params, *grads, *m_adam, *v_adam;
    uint8_t *gate_mask;
    int adam_step;
    int has_train;

    f32 *emb;
    P8cLayer *layers;
    f32 *norm_final;
    f32 *W_head;
    f32 *b_head;

    f32 *act_buf;
    f32 *seq_buf;
    f32 *ffn_buf;
    f32 *state_buf;
    f32 *grad_buf;
} P8cModel;

/* 2-Stage Lila-style LM-Head Sieve Evaluation Metrics */
typedef struct {
    int bits;              /* 1 or 2 */
    int top_k;             /* Stage-2 exact shortlist (e.g. 64, 128, 256) */
    double exact_ppl;
    double sieve_ppl;      /* PPL using exact logits on shortlist + coarse score fallback */
    double top1_match;     /* Fraction of tokens where sieve argmax == exact argmax */
    double target_recall;  /* Fraction of true target tokens surviving Stage-1 sieve */
    double mean_kl;        /* Mean KL(p_exact || p_sieve) in nats */
    double bw_ratio;       /* (coarse_bytes + fine_bytes) / exact_fp32_bytes */
    double bw_ratio_q4;    /* (coarse_bytes + fine_q4_bytes) / exact_q4_bytes */
} P8cSieveMetrics;

const char *p8c_variant_name(P8cVariant v);
int p8c_variant_from_name(const char *name, P8cVariant *out);

P8cConfig p8c_cfg_books(P8cVariant v);
P8cConfig p8c_cfg_passcode(P8cVariant v);
P8cConfig p8c_cfg_s5(P8cVariant v);
P8cConfig p8c_cfg_mini(P8cVariant v);

/* Standalone Chunked FFN kernel API */
size_t p8c_ffn_param_count(P8cFfnConfig cfg);
size_t p8c_ffn_active_param_count(P8cFfnConfig cfg);
size_t p8c_ffn_ws_floats(P8cFfnConfig cfg, int max_L);
size_t p8c_ffn_grad_ws_floats(P8cFfnConfig cfg, int max_L);
void   p8c_ffn_init(P8cFfnConfig cfg, f32 *params, uint64_t *rng, int n_layers);
void   p8c_ffn_fwd(P8cFfnConfig cfg, const f32 *params,
                   const f32 *X, const f32 *state_feat,
                   f32 *Y, int L, f32 *ws);
void   p8c_ffn_bwd(P8cFfnConfig cfg, const f32 *params,
                   const f32 *X, const f32 *state_feat,
                   const f32 *dY, f32 *dX, f32 *d_state_feat,
                   f32 *d_params, int L, const f32 *ws, f32 *gws);

/* Full model API */
size_t p8c_count_params(P8cConfig cfg);
void   p8c_model_init(P8cModel *m, P8cConfig cfg, uint64_t seed, int alloc_train);
void   p8c_model_free(P8cModel *m);
void   p8c_model_zero_grad(P8cModel *m);

double p8c_forward(P8cModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p8c_forward_hidden(P8cModel *m, const int *tokens, const int *targets, int L, f32 *x_fn_out);
double p8c_forward_backward(P8cModel *m, const int *tokens, const int *targets, int L);
void   p8c_adamw_step(P8cModel *m, float lr, float wd, float clip_norm);

/* Exact 2-stage 1-bit / 2-bit Lila-style LM-head Sieve quality & bandwidth audit */
void p8c_eval_lm_head_sieve(const P8cModel *m, const f32 *x_fn_all, const int *targets_all,
                            int n_eval, int bits, int top_k, P8cSieveMetrics *out);

#ifdef __cplusplus
}
#endif

#endif /* PHASE8_CHUNKED_FFN_H */
