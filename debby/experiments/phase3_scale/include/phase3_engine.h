#ifndef PHASE3_ENGINE_H
#define PHASE3_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define P3_RESTRICT __restrict__
extern "C" {
#else
#define P3_RESTRICT restrict
#endif

typedef float f32;

typedef enum {
    P3_ROPE_TRANSFORMER  = 0, /* Modern Llama/Qwen-style RoPE causal Transformer */
    P3_HOUSEHOLDER_DELTA = 1, /* Zero-attention fast baseline: Householder-Delta + Bilinear Binding */
    P3_KHL_V3            = 2, /* Zero-attention unified hero: Multi-Head Congruence-Consistent KHL (H*P*H^T) */
    P3_ARCH_COUNT        = 3
} P3Arch;

const char *p3_arch_name(P3Arch arch);

typedef struct {
    P3Arch arch;
    int V;        /* vocab size */
    int D;        /* model dim */
    int D_ff;     /* SwiGLU hidden dim */
    int H;        /* heads (d_head = D / H) */
    int n_layers; /* number of stacked blocks */
    int max_L;    /* max sequence length for training workspace */
} P3Config;

typedef struct {
    f32 *gamma1;
    f32 *gamma2;
    /* Sequence mixing projections [D x D] */
    f32 *Wq, *Wk, *Wv, *Wo;
    /* Zero-attention extras (NULL for RoPE) */
    f32 *W_bind;             /* [D x D] */
    f32 *W_g1, *b_g1;        /* [H x D], [H] (HDelta: beta | KHL: lam) */
    f32 *W_g2, *b_g2;        /* [H x D], [H] (HDelta: lam  | KHL: w)   */
    f32 *W_g3, *b_g3;        /* [H x D], [H] (KHL: gam)                */
    f32 *W_g4, *b_g4;        /* [H x D], [H] (KHL: tau)                */
    f32 *scalars;            /* HDelta: 1+H | KHL: 1+H+3*(D/2)         */
    /* SwiGLU FFN */
    f32 *W_gate;             /* [D_ff x D] */
    f32 *W_up;               /* [D_ff x D] */
    f32 *W_down;             /* [D x D_ff] */
} P3Layer;

/* Persistent O(1) incremental inference state (or KV cache for RoPE) */
typedef struct {
    P3Arch arch;
    int D, H, d_head, n_layers, max_L;
    int pos; /* current decoded position */
    /* Zero-attention O(1) state: c[Lyr][D], S[Lyr][H*d*d], P[Lyr][H*d*d], lap_re/im[Lyr][D/2] */
    f32 *c_state;
    f32 *S_state;
    f32 *P_state;
    f32 *lap_re;
    f32 *lap_im;
    /* RoPE KV cache: K_cache[Lyr][max_L*D], V_cache[Lyr][max_L*D] */
    f32 *K_cache;
    f32 *V_cache;
    /* Scratch for single-step decode */
    f32 *scratch;
    size_t state_bytes;   /* Persistent sequence-state memory (KV cache vs recurrent S/P/c/Laplace) */
    size_t scratch_bytes; /* Temporary single-step scratch allocation */
} P3DecodeState;

typedef struct {
    P3Config cfg;
    size_t n_params;
    f32 *params;
    f32 *grads;
    f32 *m_adam;
    f32 *v_adam;
    int adam_step;
    int has_optimizer;

    f32 *emb;         /* [V x D] */
    P3Layer *layers;  /* [n_layers] */
    f32 *gamma_final; /* [D] */
    f32 *W_head;      /* [V x D] */
    f32 *b_head;      /* [V] */

    /* Reusable training buffers (allocated only when alloc_train != 0) */
    int has_train_bufs;
    f32 *act_buf;
    f32 *seq_buf;
    f32 *grad_buf;
} P3Model;

size_t p3_count_params(P3Config cfg);

/* alloc_train: 1 = allocate grads, AdamW, and training activation buffers;
 *              0 = inference-only (e.g., fast 100M decode benchmark without optimizer RAM) */
void p3_model_init(P3Model *m, P3Config cfg, uint64_t seed, int alloc_train);
void p3_model_free(P3Model *m);
void p3_model_zero_grad(P3Model *m);

/* Training / Evaluation full-sequence forward (returns mean CE loss over targets >= 0) */
double p3_forward(P3Model *m, const int *tokens, const int *targets, int L, f32 *logits_out);

/* Full forward + exact analytical backward (accumulates into m->grads) */
double p3_forward_backward(P3Model *m, const int *tokens, const int *targets, int L);

/* AdamW step with global gradient norm clipping */
void p3_adamw_step(P3Model *m, float lr, float weight_decay, float clip_norm);

/* Incremental single-token decoding (True KV-cache for RoPE vs True O(1) state for KHL/HDelta) */
void p3_decode_state_init(P3DecodeState *st, const P3Model *m, int max_decode_L);
void p3_decode_state_reset(P3DecodeState *st);
void p3_decode_state_free(P3DecodeState *st);
void p3_decode_step(const P3Model *m, P3DecodeState *st, int token, f32 *logits_out);

#ifdef __cplusplus
}
#endif

#endif /* PHASE3_ENGINE_H */
