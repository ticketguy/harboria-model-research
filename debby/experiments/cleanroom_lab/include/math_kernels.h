#ifndef CLEANROOM_MATH_KERNELS_H
#define CLEANROOM_MATH_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define CR_RESTRICT __restrict__
extern "C" {
#else
#define CR_RESTRICT restrict
#endif

typedef double real_t;

/* Architecture family identifiers */
typedef enum {
    ARCH_ALIBI_TRANSFORMER = 0, /* Reference baseline: Honest length-extrapolating ALiBi attention */
    ARCH_LAPLACE_SSM       = 1, /* Zero-attention baseline: Selective complex-pole Laplace bank (commutative) */
    ARCH_HOUSEHOLDER_DELTA = 2, /* Zero-attention algebraic: Generalized Householder-Delta (beta in (0,2)) + Bilinear Binding */
    ARCH_KALMAN_LAPLACE    = 3, /* Zero-attention control-theoretic: Prior-stabilized RLS/Kalman Memory + Selective Laplace */
    ARCH_PHYS_SYMP_FLOW    = 4, /* Zero-attention physics: Damped Symplectic Leapfrog + Advection-Reaction-Diffusion + Helmholtz Free-Energy Slots */
    ARCH_NOPE_TRANSFORMER  = 5, /* Reference baseline: Un-handicapped NoPE causal Transformer (zero distance decay) */
    ARCH_KHL_UNIFIED       = 6, /* Phase 2 v1 Zero-Attention: Reflective Kalman-Householder-Laplace */
    ARCH_ROPE_TRANSFORMER  = 7, /* Reference baseline: Modern RoPE causal Transformer (Llama/Qwen style) */
    ARCH_KHL_V2            = 8, /* Phase 2 v2 Zero-Attention: Congruence-Consistent KHL (H*P*H^T + selective S decay) */
    ARCH_COUNT             = 9
} ArchType;

const char *arch_name(ArchType arch);

/* ---------- Basic C11 Linear Algebra & Activations ---------- */

/* y[M] = W[M x N] * x[N] + b[M] (b may be NULL) */
void matvec_fwd(const real_t *CR_RESTRICT W, const real_t *CR_RESTRICT x,
                const real_t *CR_RESTRICT b, real_t *CR_RESTRICT y, int M, int N);

/* Accumulates gradients: dx[N] += W^T * dy, dW[M x N] += dy * x^T, db[M] += dy */
void matvec_bwd(const real_t *CR_RESTRICT W, const real_t *CR_RESTRICT x,
                const real_t *CR_RESTRICT dy, real_t *CR_RESTRICT dx,
                real_t *CR_RESTRICT dW, real_t *CR_RESTRICT db, int M, int N);

/* RMSNorm: y = x * inv_rms * gamma; caches inv_rms */
void rmsnorm_fwd(const real_t *CR_RESTRICT x, const real_t *CR_RESTRICT gamma,
                 real_t *CR_RESTRICT y, real_t *CR_RESTRICT inv_rms_out, int D);

void rmsnorm_bwd(const real_t *CR_RESTRICT x, const real_t *CR_RESTRICT gamma,
                 real_t inv_rms, const real_t *CR_RESTRICT dy,
                 real_t *CR_RESTRICT dx, real_t *CR_RESTRICT dgamma, int D);

/* Softmax & Cross-Entropy over V logits */
real_t cross_entropy_fwd_bwd(const real_t *CR_RESTRICT logits, int target,
                             real_t *CR_RESTRICT dlogits, int V, real_t loss_scale);

/* Helper activations */
static inline real_t sigmoid_f(real_t x) {
    if (x >= 0.0) {
        real_t z = __builtin_exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        real_t z = __builtin_exp(x);
        return z / (1.0 + z);
    }
}

static inline real_t softplus_f(real_t x) {
    if (x > 20.0) return x;
    if (x < -20.0) return __builtin_exp(x);
    return __builtin_log(1.0 + __builtin_exp(x));
}

static inline real_t silu_f(real_t x) {
    return x * sigmoid_f(x);
}

/* ---------- Core Sequence Mixing Layer Parameters & Forward/Backward ---------- */

/* Shared dimensions:
 * D      = model dimension (e.g., 32)
 * H      = number of heads/blocks (e.g., 2 for matrix states of d=16, or 4 for ALiBi d=8)
 * M_SLOTS = number of thermodynamic memory slots for Phys-SympFlow (e.g., 16)
 */

typedef struct {
    ArchType arch;
    int D;
    int H;        /* heads / blocks */
    int d_head;   /* D / H */
    int M_slots;  /* for ARCH_PHYS_SYMP_FLOW */

    /* Flat parameter storage owned by Model; pointers slice into it */
    size_t n_params;
    real_t *params;
    real_t *grads;

    /* Common projection slices (allocated per architecture as needed) */
    real_t *Wq, *Wk, *Wv, *Wo;       /* [D x D] */
    /* Extra binding / gating / physics parameters */
    real_t *Wk_bind_a, *Wk_bind_b;   /* [D x D] bilinear context key binding */
    real_t *Wq_bind_a, *Wq_bind_b;   /* [D x D] bilinear context query binding */
    real_t *W_gate1, *b_gate1;       /* architecture-specific gates */
    real_t *W_gate2, *b_gate2;       /* architecture-specific gates */
    real_t *W_gate3, *b_gate3;       /* architecture-specific gates */
    real_t *W_gate4, *b_gate4;       /* 4th gate (KHL-v2 Householder tau) */
    real_t *phys_scalars;            /* small vector of physics/Laplace scalars */
    real_t *slot_centroids;          /* [M_slots x D] for Helmholtz free-energy routing */
} SeqLayer;

size_t seq_layer_param_count(ArchType arch, int D, int H, int M_slots);
void   seq_layer_bind_params(SeqLayer *layer, real_t *params, real_t *grads);
void   seq_layer_init_params(SeqLayer *layer, uint64_t *rng_state);

/* Workspace for one sequence of length L (reused across steps to avoid malloc in hot loops) */
typedef struct {
    int max_L;
    int D;
    int H;
    int d_head;
    int M_slots;
    size_t buf_cap;
    real_t *buf;
    real_t *grad_buf;
} SeqWorkspace;

void seq_workspace_init(SeqWorkspace *ws, ArchType arch, int max_L, int D, int H, int M_slots);
void seq_workspace_free(SeqWorkspace *ws);

/* Forward: X[L x D] -> Y[L x D]. Returns auxiliary regularization loss (e.g., Helmholtz entropy balance). */
real_t seq_layer_forward(const SeqLayer *layer, const real_t *CR_RESTRICT X,
                         real_t *CR_RESTRICT Y, int L, SeqWorkspace *ws);

/* Backward: dY[L x D] -> accumulates into dX[L x D] and layer->grads. */
void seq_layer_backward(const SeqLayer *layer, const real_t *CR_RESTRICT X,
                        const real_t *CR_RESTRICT dY, real_t *CR_RESTRICT dX,
                        int L, SeqWorkspace *ws);

#ifdef __cplusplus
}
#endif

#endif /* CLEANROOM_MATH_KERNELS_H */
