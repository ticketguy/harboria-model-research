#ifndef PHASE5_ENGINE_H
#define PHASE5_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define P5_RESTRICT __restrict__
extern "C" {
#else
#define P5_RESTRICT restrict
#endif

#ifdef P5_USE_FP64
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
    P5_ROPE_TRANSFORMER  = 0, /* Equally-optimized RoPE causal Transformer baseline */
    P5_KHL_V3            = 1, /* Preserved Phase 4 KHL-v3 (H*P*H^T + Laplace) baseline */
    P5_COMB_SET_DELTA    = 2, /* Candidate 1 (Sets & Combinatorics): k-of-M Sparse-Set Delta (r=6 of M=64) */
    P5_SPECTRAL_LAPLACE  = 3, /* Candidate 2 (Laplace/Bochner Distance): Spectral Cauchy-Laplace/RBF Delta (M=64) */
    P5_THERMO_METRIC     = 4, /* Candidate 3 (Statistical Physics): Fixed-M=32 Thermodynamic Metric-Slot Memory */
    P5_KHL_V4_SPECTRAL   = 5, /* Stage 2 Integration: KHL-v4 (Bochner Spectral-Laplace M=48 + Diag Kalman + 1D Laplace Bank) */
    P5_GATED_DELTANET    = 6, /* Literature Baseline: Gated DeltaNet (Yang et al., 2024: alpha_t*S + beta_t*(v - alpha_t*S*k)k^T) */
    P5_KHL_HYBRID        = 7, /* Phase 6A: 50/50 Split-Head KHL-Hybrid (50% untouched KHL-v3 HPH^T + 50% Spectral-Laplace M=64 + full 1D Laplace) */
    P5_KHL_V3_SPECADD    = 8, /* Phase 6B-1: 100% Untouched KHL-v3 (d=16, all heads) + Parallel Additive Spectral-Laplace (M=64) */
    P5_ARCH_COUNT        = 9
} P5Arch;

const char *p5_arch_name(P5Arch arch);

#define P5_SET_M    64
#define P5_SET_R    6
#define P5_SPEC_M   64
#define P5_THERMO_M 32
#define P5_KHL4_M   48

typedef struct {
    P5Arch arch;
    int V;        /* vocab size */
    int D;        /* model dim */
    int D_ff;     /* SwiGLU hidden dim */
    int H;        /* heads (d_head = D / H) */
    int n_layers; /* stacked layers */
    int max_L;    /* max sequence length */
} P5Config;

typedef struct {
    f32 *gamma1;
    f32 *gamma2;
    f32 *Wq, *Wk, *Wv, *Wo;  /* [D x D] */
    f32 *W_bind;             /* [D x D] (NULL for RoPE) */
    f32 *W_g1, *b_g1;        /* [H x D], [H] */
    f32 *W_g2, *b_g2;        /* [H x D], [H] */
    f32 *W_g3, *b_g3;        /* [H x D], [H] (KHL only) */
    f32 *W_g4, *b_g4;        /* [H x D], [H] (KHL only) */
    f32 *W_g5, *b_g5;        /* [H x D], [H] (SpecAdd beta_sp) */
    f32 *W_g6, *b_g6;        /* [H x D], [H] (SpecAdd gam_sp) */
    f32 *W_aux;              /* CombSet: A[H*M*d] | Spectral/SpecAdd: Omega[H*(M/2)*d] + phase[H*(M/2)] | Thermo: NULL */
    f32 *scalars;            /* arch-specific scalar params */
    f32 *W_gate;             /* [D_ff x D] */
    f32 *W_up;               /* [D_ff x D] */
    f32 *W_down;             /* [D x D_ff] */
} P5Layer;

typedef struct {
    P5Config cfg;
    size_t n_params;
    f32 *params;
    f32 *grads;
    f32 *m_adam;
    f32 *v_adam;
    int adam_step;
    int has_optimizer;

    f32 *emb;         /* [V x D] */
    P5Layer *layers;  /* [n_layers] */
    f32 *gamma_final; /* [D] */
    f32 *W_head;      /* [V x D] */
    f32 *b_head;      /* [V] */

    f32 *rope_cos;
    f32 *rope_sin;

    int has_train_bufs;
    f32 *act_buf;
    f32 *seq_buf;
    f32 *grad_buf;
} P5Model;

size_t p5_count_params(P5Config cfg);
void p5_model_init(P5Model *m, P5Config cfg, uint64_t seed, int alloc_train);
void p5_model_free(P5Model *m);
void p5_model_zero_grad(P5Model *m);

double p5_forward(P5Model *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p5_forward_backward(P5Model *m, const int *tokens, const int *targets, int L);
void p5_adamw_step(P5Model *m, float lr, float weight_decay, float clip_norm);

#ifdef __cplusplus
}
#endif

#endif /* PHASE5_ENGINE_H */
