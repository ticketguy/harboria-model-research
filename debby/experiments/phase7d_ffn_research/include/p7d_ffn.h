#ifndef PHASE7D_FFN_H
#define PHASE7D_FFN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define P7D_RESTRICT __restrict__
extern "C" {
#else
#define P7D_RESTRICT restrict
#endif

#ifdef P7D_USE_FP64
#include <math.h>
typedef double f32;
#define expf  exp
#define logf  log
#define sqrtf sqrt
#define cosf  cos
#define sinf  sin
#define tanhf tanh
#define powf  pow
#define fabsf fabs
#else
typedef float f32;
#endif

/* =========================================================================
 *  PHASE 7D: KHL-NATIVE FFN REPLACEMENT RESEARCH (13 VARIANTS)
 *  - Anchor A: Standard SwiGLU (supports 100%/50%/25%/0% width for Stage 0)
 *  - Anchor B: Sloane Givens-CRF (external benchmark, strictly credited to
 *              Sloane; verbatim from colab_harboria_debby_fair_10m.py:634-662)
 *  - Wave 1A (Debby Core KHL-Native): F1..F5
 *  - Wave 1B (Signals & Systems, Physics & Pure Math): F6..F11
 * ========================================================================= */

typedef enum {
    P7D_FFN_SWIGLU                  = 0,  /* Anchor A: Standard SwiGLU */
    P7D_FFN_SLOANE_GIVENS_CRF       = 1,  /* Anchor B (External — Sloane): 2L Givens + Top-k tanh dict */
    P7D_FFN_F1_SPARSE_HOPFIELD      = 2,  /* Wave 1A: Top-k ReLU^2 soft-boundary associative dict */
    P7D_FFN_F2_STATE_GATED_BILINEAR = 3,  /* Wave 1A: KHL state-conditioned low-rank bilinear bank */
    P7D_FFN_F3_LISTA_CLEANUP        = 4,  /* Wave 1A: 2-step unrolled LISTA sparse coding cleanup */
    P7D_FFN_F4_PRODUCT_KEY_HYBRID   = 5,  /* Wave 1A: 2D Product-Key lookup + small dense SwiGLU core */
    P7D_FFN_F5_POLAR_HOUSEHOLDER    = 6,  /* Wave 1A: Input-conditioned Householder cascade + diag stretch */
    P7D_FFN_F6_WAVELET_SHRINK       = 7,  /* Wave 1B: 3-scale Sweldens lifting wavelets + soft shrinkage */
    P7D_FFN_F7_PADE_SPECTRAL        = 8,  /* Wave 1B: Fast WHT + stable Rational Pade [2/2] pole-zero filter */
    P7D_FFN_F8_POTTS_ATTRACTOR      = 9,  /* Wave 1B: Grouped Potts spin-glass energy + lateral coupling */
    P7D_FFN_F9_GINZBURG_LANDAU      = 10, /* Wave 1B: 2-step bounded reaction-diffusion PDE flow */
    P7D_FFN_F10_TROPICAL_POLY       = 11, /* Wave 1B: Smooth-LSE / exact (max,+) tropical polynomial net */
    P7D_FFN_F11_CLIFFORD_CL3        = 12, /* Wave 1B: Block-wise 8D Clifford Cl(3,0) geometric product */
    P7D_FFN_COUNT                   = 13
} P7dFfnType;

typedef enum {
    P7D_SEQ_ROPE   = 0, /* Standard RoPE causal attention (Stage 0 control) */
    P7D_SEQ_KHL_V3 = 1  /* Untouched Phase 4/5/7A KHL-v3 (H*P*H^T + Laplace) */
} P7dSeqArch;

typedef struct {
    P7dFfnType type;
    int D;          /* Model hidden dimension (must be divisible by 8 & power of 2 for WHT/Cl3) */
    int H;          /* Number of attention/KHL heads */
    int state_dim;  /* Live KHL state summary dim (3 * H for KHL-v3; 0 if unavailable) */

    /* Variant-specific calibrated structural hyperparameters */
    int M;          /* Primary width/dictionary size:
                     *   swiglu: D_ff (may be 0 for Stage 0 0% ablation)
                     *   sloane_givens_crf: e_atoms
                     *   f1_sparse_hopfield: dictionary slots M
                     *   f2_state_gated_bilinear: B experts
                     *   f3_lista_cleanup: dictionary width M
                     *   f4_product_key_hybrid: D_core (dense SwiGLU core width)
                     *   f5_polar_householder: R reflections
                     *   f6_wavelet_shrink: D_w (divisible by 8)
                     *   f7_pade_spectral: K_ch parallel WHT channels (total width K_ch * D)
                     *   f8_potts_attractor: G groups (total units G * Q)
                     *   f9_ginzburg_landau: PDE field width M
                     *   f10_tropical_poly: tropical polynomial hidden width M
                     *   f11_clifford_cl3: G multivector blocks (total width 8 * G) */
    int K;          /* Secondary hyperparameter:
                     *   sloane_givens_crf: k_res active atoms
                     *   f1_sparse_hopfield: top-k active slots
                     *   f2_state_gated_bilinear: rank r per expert
                     *   f4_product_key_hybrid: sub-codebook size m (total M_pk = m*m)
                     *   f8_potts_attractor: Q states per group */
    int aux1;       /* Tertiary hyperparameter:
                     *   f4_product_key_hybrid: sub-query dim dk
                     *   f8_potts_attractor: low-rank coupling rank R_J */
    int aux2;       /* Quaternary hyperparameter:
                     *   f4_product_key_hybrid: top-r per sub-key (candidates = r*r) */
    int aux3;       /* Quinary hyperparameter:
                     *   f4_product_key_hybrid: top-k composite slots */
    double tau;     /* Temperature for f10_tropical_poly (>0 smooth LSE, 0 exact max-plus) */
} P7dFfnConfig;

const char *p7d_ffn_name(P7dFfnType type);
const char *p7d_ffn_cli_name(P7dFfnType type);
const char *p7d_ffn_group(P7dFfnType type);
int p7d_ffn_from_name(const char *name, P7dFfnType *out);

/* Returns parameter-matched 1M-tier config (D=128, H=8 -> ~98,304 FFN params/layer),
 * 126K passcode config (D=64, H=4 -> ~24,576 FFN params/layer),
 * or miniature gradcheck config (D=16, H=2). */
P7dFfnConfig p7d_ffn_config_1m(P7dFfnType type, int D, int H);
P7dFfnConfig p7d_ffn_config_passcode(P7dFfnType type, int D, int H);
P7dFfnConfig p7d_ffn_config_mini(P7dFfnType type, int D, int H);
P7dFfnConfig p7d_ffn_scale_config(P7dFfnConfig base, int scale_pct);

/* Standalone FFN kernel interface */
size_t p7d_ffn_param_count(P7dFfnConfig cfg);
size_t p7d_ffn_ws_floats(P7dFfnConfig cfg, int max_L);
size_t p7d_ffn_grad_ws_floats(P7dFfnConfig cfg, int max_L);
void   p7d_ffn_init(P7dFfnConfig cfg, f32 *params, uint64_t *rng, int n_layers);

void p7d_ffn_fwd(P7dFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 f32 *Y, int L, f32 *ws);

void p7d_ffn_bwd(P7dFfnConfig cfg, const f32 *params,
                 const f32 *X, const f32 *state_feat,
                 const f32 *dY, f32 *dX, f32 *d_state_feat,
                 f32 *d_params, int L, const f32 *ws, f32 *gws);

/* Shared GEMM / PRNG utilities exported from p7d_ffn_kernels.c */
void p7d_gemm_nt_fwd(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT W,
                     const f32 *P7D_RESTRICT b, f32 *P7D_RESTRICT Y,
                     int T, int M, int K);
void p7d_gemm_nt_bwd(const f32 *P7D_RESTRICT X, const f32 *P7D_RESTRICT W,
                     const f32 *P7D_RESTRICT dY, f32 *P7D_RESTRICT dX,
                     f32 *P7D_RESTRICT dW, f32 *P7D_RESTRICT db,
                     int T, int M, int K);
f32  p7d_randn(uint64_t *rng);
double p7d_randu(uint64_t *rng);
void p7d_init_mat(f32 *W, size_t n, uint64_t *rng, f32 scale);

/* =========================================================================
 *  FULL BLOCK ENGINE (UNTOUCHED KHL-v3 / RoPE + SWAPPABLE FFN SLOT)
 * ========================================================================= */

typedef struct {
    P7dSeqArch seq_arch;
    P7dFfnConfig ffn;
    int V;        /* vocab size */
    int D;        /* model dim */
    int H;        /* heads (d_head = D / H) */
    int n_layers; /* stacked layers */
    int max_L;    /* max sequence length */
} P7dModelConfig;

typedef struct {
    f32 *gamma1;
    f32 *gamma2;
    f32 *Wq, *Wk, *Wv, *Wo;  /* [D x D] */
    f32 *W_bind;             /* [D x D] (NULL for RoPE) */
    f32 *W_g1, *b_g1;        /* [H x D], [H] */
    f32 *W_g2, *b_g2;        /* [H x D], [H] */
    f32 *W_g3, *b_g3;        /* [H x D], [H] */
    f32 *W_g4, *b_g4;        /* [H x D], [H] */
    f32 *scalars;            /* [1 + H + 3*(D/2)] */
    f32 *ffn_params;         /* contiguous flat FFN parameter block */
} P7dLayer;

typedef struct {
    P7dModelConfig cfg;
    size_t n_params;
    size_t ffn_params_per_layer;
    f32 *params;
    f32 *grads;
    f32 *m_adam;
    f32 *v_adam;
    int adam_step;
    int has_optimizer;

    f32 *emb;         /* [V x D] */
    P7dLayer *layers; /* [n_layers] */
    f32 *gamma_final; /* [D] */
    f32 *W_head;      /* [V x D] */
    f32 *b_head;      /* [V] */

    f32 *rope_cos;
    f32 *rope_sin;

    int has_train_bufs;
    f32 *act_buf;
    f32 *seq_buf;
    f32 *ffn_buf;
    f32 *state_buf;   /* [n_layers * max_L * state_dim] */
    f32 *grad_buf;

    /* Per-run profiling accumulators (seconds spent in FFN fwd/bwd) */
    double ffn_fwd_sec;
    double ffn_bwd_sec;
    long   ffn_calls;
} P7dModel;

size_t p7d_count_params(P7dModelConfig cfg);
void   p7d_model_init(P7dModel *m, P7dModelConfig cfg, uint64_t seed, int alloc_train);
void   p7d_model_free(P7dModel *m);
void   p7d_model_zero_grad(P7dModel *m);
void   p7d_model_reset_timers(P7dModel *m);

double p7d_forward(P7dModel *m, const int *tokens, const int *targets, int L, f32 *logits_out);
double p7d_forward_backward(P7dModel *m, const int *tokens, const int *targets, int L);
void   p7d_adamw_step(P7dModel *m, float lr, float weight_decay, float clip_norm);

#ifdef __cplusplus
}
#endif

#endif /* PHASE7D_FFN_H */
