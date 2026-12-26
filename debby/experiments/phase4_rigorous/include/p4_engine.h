#ifndef PHASE4_ENGINE_H
#define PHASE4_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define P4_RESTRICT __restrict__
extern "C" {
#else
#define P4_RESTRICT restrict
#endif

#ifdef P4_USE_FP64
#include <math.h>
typedef double f32;
#define expf exp
#define logf log
#define sqrtf sqrt
#define cosf cos
#define sinf sin
#define tanhf tanh
#define powf pow
#else
typedef float f32;
#endif

typedef enum {
    P4_ROPE_TRANSFORMER  = 0, /* Equally-optimized RoPE causal Transformer (precomputed RoPE + contiguous [H,L,d] AVX-512) */
    P4_HOUSEHOLDER_DELTA = 1, /* Control: Householder-Delta + Bilinear Binding (NO Kalman P, NO Laplace) */
    P4_KHL_V3            = 2, /* Candidate: Multi-Head Congruence-Consistent KHL-v3 (H*P*H^T + Laplace) */
    P4_ARCH_COUNT        = 3
} P4Arch;

const char *p4_arch_name(P4Arch arch);

typedef struct {
    P4Arch arch;
    int V;        /* vocab size */
    int D;        /* model dim */
    int D_ff;     /* SwiGLU hidden dim */
    int H;        /* heads (d_head = D / H) */
    int n_layers; /* number of stacked blocks */
    int max_L;    /* max sequence length for training/eval workspace */
} P4Config;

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
} P4Layer;

typedef struct {
    P4Config cfg;
    size_t n_params;
    f32 *params;
    f32 *grads;
    f32 *m_adam;
    f32 *v_adam;
    int adam_step;
    int has_optimizer;

    f32 *emb;         /* [V x D] */
    P4Layer *layers;  /* [n_layers] */
    f32 *gamma_final; /* [D] */
    f32 *W_head;      /* [V x D] */
    f32 *b_head;      /* [V] */

    /* Precomputed RoPE cos/sin lookup tables [max_L * (d_head/2)] */
    f32 *rope_cos;
    f32 *rope_sin;

    /* Reusable training/eval buffers */
    int has_train_bufs;
    f32 *act_buf;
    f32 *seq_buf;
    f32 *grad_buf;
} P4Model;

size_t p4_count_params(P4Config cfg);
void p4_model_init(P4Model *m, P4Config cfg, uint64_t seed, int alloc_train);
void p4_model_free(P4Model *m);
void p4_model_zero_grad(P4Model *m);

/* Forward pass: returns mean CE loss over positions with targets[t] >= 0 */
double p4_forward(P4Model *m, const int *tokens, const int *targets, int L, f32 *logits_out);

/* Full forward + exact analytical backward (accumulates into m->grads) */
double p4_forward_backward(P4Model *m, const int *tokens, const int *targets, int L);

/* AdamW step with global gradient norm clipping */
void p4_adamw_step(P4Model *m, float lr, float weight_decay, float clip_norm);

#ifdef __cplusplus
}
#endif

#endif /* PHASE4_ENGINE_H */
