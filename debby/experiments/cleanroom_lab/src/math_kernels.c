#include "math_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

const char *arch_name(ArchType arch) {
    switch (arch) {
        case ARCH_ALIBI_TRANSFORMER: return "ALiBi-Transformer";
        case ARCH_LAPLACE_SSM:       return "Laplace-SSM";
        case ARCH_HOUSEHOLDER_DELTA: return "Householder-Delta";
        case ARCH_KALMAN_LAPLACE:    return "Kalman-Laplace-RLS";
        case ARCH_PHYS_SYMP_FLOW:    return "Phys-SympFlow";
        case ARCH_NOPE_TRANSFORMER:  return "NoPE-Transformer";
        case ARCH_KHL_UNIFIED:       return "KHL-v1";
        case ARCH_ROPE_TRANSFORMER:  return "RoPE-Transformer";
        case ARCH_KHL_V2:            return "KHL-v2 (HPH^T)";
        default:                     return "Unknown";
    }
}

/* ---------- Deterministic PRNG (xorshift64* + Box-Muller) ---------- */

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static real_t rand_uniform(uint64_t *rng) {
    return (real_t)((xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0));
}

static real_t rand_normal(uint64_t *rng) {
    real_t u1 = rand_uniform(rng);
    real_t u2 = rand_uniform(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void init_matrix(real_t *W, int M, int N, uint64_t *rng, real_t scale) {
    for (int i = 0; i < M * N; ++i) {
        W[i] = rand_normal(rng) * scale;
    }
}

/* ---------- Basic Linear Algebra & Activations ---------- */

void matvec_fwd(const real_t *restrict W, const real_t *restrict x,
                const real_t *restrict b, real_t *restrict y, int M, int N) {
    for (int i = 0; i < M; ++i) {
        const real_t *row = W + (size_t)i * N;
        real_t acc = b ? b[i] : 0.0;
        for (int j = 0; j < N; ++j) {
            acc += row[j] * x[j];
        }
        y[i] = acc;
    }
}

void matvec_bwd(const real_t *restrict W, const real_t *restrict x,
                const real_t *restrict dy, real_t *restrict dx,
                real_t *restrict dW, real_t *restrict db, int M, int N) {
    for (int i = 0; i < M; ++i) {
        const real_t g = dy[i];
        if (db) db[i] += g;
        const real_t *row = W + (size_t)i * N;
        real_t *drow = dW + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            dx[j]   += row[j] * g;
            drow[j] += g * x[j];
        }
    }
}

void rmsnorm_fwd(const real_t *restrict x, const real_t *restrict gamma,
                 real_t *restrict y, real_t *restrict inv_rms_out, int D) {
    real_t ss = 0.0;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    real_t inv_rms = 1.0 / sqrt(ss / (real_t)D + 1e-6);
    *inv_rms_out = inv_rms;
    for (int i = 0; i < D; ++i) {
        y[i] = x[i] * inv_rms * gamma[i];
    }
}

void rmsnorm_bwd(const real_t *restrict x, const real_t *restrict gamma,
                 real_t inv_rms, const real_t *restrict dy,
                 real_t *restrict dx, real_t *restrict dgamma, int D) {
    real_t dot = 0.0;
    for (int i = 0; i < D; ++i) {
        real_t u = x[i] * inv_rms;
        dot += (dy[i] * gamma[i]) * u;
        dgamma[i] += dy[i] * u;
    }
    dot /= (real_t)D;
    for (int i = 0; i < D; ++i) {
        real_t u = x[i] * inv_rms;
        dx[i] += inv_rms * (dy[i] * gamma[i] - u * dot);
    }
}

real_t cross_entropy_fwd_bwd(const real_t *restrict logits, int target,
                             real_t *restrict dlogits, int V, real_t loss_scale) {
    real_t max_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    real_t sum = 0.0;
    for (int i = 0; i < V; ++i) {
        real_t e = exp(logits[i] - max_v);
        dlogits[i] = e;
        sum += e;
    }
    real_t inv_sum = 1.0 / sum;
    real_t p_tgt = dlogits[target] * inv_sum;
    real_t loss = -log(p_tgt > 1e-15 ? p_tgt : 1e-15) * loss_scale;
    for (int i = 0; i < V; ++i) {
        real_t p = dlogits[i] * inv_sum;
        dlogits[i] = (p - (i == target ? 1.0 : 0.0)) * loss_scale;
    }
    return loss;
}

/* ---------- Parameter Layout per Architecture ---------- */

size_t seq_layer_param_count(ArchType arch, int D, int H, int M_slots) {
    int C = D / 2;
    switch (arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:
            /* Wq, Wk, Wv, Wo */
            return (size_t)4 * D * D;
        case ARCH_LAPLACE_SSM:
            /* Wu(D*D), W_alpha(C*D), b_alpha(C), W_omega(C*D), b_omega(C),
               W_gate(D*D), b_gate(D), Wo(D*D) */
            return (size_t)3 * D * D + (size_t)2 * C * D + (size_t)2 * C + (size_t)D;
        case ARCH_HOUSEHOLDER_DELTA:
            /* Wq, Wk, Wv, Wo, W_bind(D*D), W_beta(H*D), b_beta(H),
               W_lam(H*D), b_lam(H), phys_scalars(1 + H: rho_c_logit, s0[H]) */
            return (size_t)5 * D * D + (size_t)2 * H * D + (size_t)2 * H + (size_t)(1 + H);
        case ARCH_KALMAN_LAPLACE:
            /* Wq, Wk, Wv, Wo, W_bind(D*D), W_lam(H*D), b_lam(H),
               W_w(H*D), b_w(H), phys_scalars(1 + H + 3*C: rho_c, s0[H],
               lap_alpha[C], lap_omega[C], lap_mix[C]) */
            return (size_t)5 * D * D + (size_t)2 * H * D + (size_t)2 * H + (size_t)(1 + H + 3 * C);
        case ARCH_KHL_UNIFIED:
            /* Same as Kalman-Laplace + W_beta(H*D) + b_beta(H) */
            return (size_t)5 * D * D + (size_t)3 * H * D + (size_t)3 * H + (size_t)(1 + H + 3 * C);
        case ARCH_KHL_V2:
            /* Same as Kalman-Laplace + W_gam(H*D)+b_gam(H) + W_tau(H*D)+b_tau(H) */
            return (size_t)5 * D * D + (size_t)4 * H * D + (size_t)4 * H + (size_t)(1 + H + 3 * C);
        case ARCH_PHYS_SYMP_FLOW:
            /* Wf(Wq), Wk, Wv, Wo (4*D*D),
               W_phys(3*D), b_phys(3), W_thermo(2*D), b_thermo(2),
               slot_centroids(M_slots*D) */
            return (size_t)4 * D * D + (size_t)5 * D + 5 + (size_t)M_slots * D;
        default:
            return 0;
    }
}

void seq_layer_bind_params(SeqLayer *layer, real_t *params, real_t *grads) {
    int D = layer->D;
    int H = layer->H;
    int C = D / 2;
    int M = layer->M_slots;
    layer->params = params;
    layer->grads  = grads;
    layer->n_params = seq_layer_param_count(layer->arch, D, H, M);

    real_t *p = params;
    layer->Wq = layer->Wk = layer->Wv = layer->Wo = NULL;
    layer->Wk_bind_a = layer->Wk_bind_b = NULL;
    layer->Wq_bind_a = layer->Wq_bind_b = NULL;
    layer->W_gate1 = layer->b_gate1 = NULL;
    layer->W_gate2 = layer->b_gate2 = NULL;
    layer->W_gate3 = layer->b_gate3 = NULL;
    layer->W_gate4 = layer->b_gate4 = NULL;
    layer->phys_scalars = NULL;
    layer->slot_centroids = NULL;

    switch (layer->arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:
            layer->Wq = p; p += (size_t)D * D;
            layer->Wk = p; p += (size_t)D * D;
            layer->Wv = p; p += (size_t)D * D;
            layer->Wo = p; p += (size_t)D * D;
            break;
        case ARCH_LAPLACE_SSM:
            layer->Wv      = p; p += (size_t)D * D;   /* Wu */
            layer->W_gate1 = p; p += (size_t)C * D;   /* W_alpha */
            layer->b_gate1 = p; p += (size_t)C;       /* b_alpha */
            layer->W_gate2 = p; p += (size_t)C * D;   /* W_omega */
            layer->b_gate2 = p; p += (size_t)C;       /* b_omega */
            layer->W_gate3 = p; p += (size_t)D * D;   /* W_gate */
            layer->b_gate3 = p; p += (size_t)D;       /* b_gate */
            layer->Wo      = p; p += (size_t)D * D;
            break;
        case ARCH_HOUSEHOLDER_DELTA:
            layer->Wq        = p; p += (size_t)D * D;
            layer->Wk        = p; p += (size_t)D * D;
            layer->Wv        = p; p += (size_t)D * D;
            layer->Wo        = p; p += (size_t)D * D;
            layer->Wk_bind_a = p; p += (size_t)D * D; /* W_bind */
            layer->W_gate1   = p; p += (size_t)H * D; /* W_beta */
            layer->b_gate1   = p; p += (size_t)H;     /* b_beta */
            layer->W_gate2   = p; p += (size_t)H * D; /* W_lam */
            layer->b_gate2   = p; p += (size_t)H;     /* b_lam */
            layer->phys_scalars = p; p += (size_t)(1 + H);
            break;
        case ARCH_KALMAN_LAPLACE:
            layer->Wq        = p; p += (size_t)D * D;
            layer->Wk        = p; p += (size_t)D * D;
            layer->Wv        = p; p += (size_t)D * D;
            layer->Wo        = p; p += (size_t)D * D;
            layer->Wk_bind_a = p; p += (size_t)D * D; /* W_bind */
            layer->W_gate1   = p; p += (size_t)H * D; /* W_lam */
            layer->b_gate1   = p; p += (size_t)H;     /* b_lam */
            layer->W_gate2   = p; p += (size_t)H * D; /* W_w */
            layer->b_gate2   = p; p += (size_t)H;     /* b_w */
            layer->phys_scalars = p; p += (size_t)(1 + H + 3 * C);
            break;
        case ARCH_KHL_UNIFIED:
            layer->Wq        = p; p += (size_t)D * D;
            layer->Wk        = p; p += (size_t)D * D;
            layer->Wv        = p; p += (size_t)D * D;
            layer->Wo        = p; p += (size_t)D * D;
            layer->Wk_bind_a = p; p += (size_t)D * D; /* W_bind */
            layer->W_gate1   = p; p += (size_t)H * D; /* W_lam */
            layer->b_gate1   = p; p += (size_t)H;     /* b_lam */
            layer->W_gate2   = p; p += (size_t)H * D; /* W_w (log-precision) */
            layer->b_gate2   = p; p += (size_t)H;     /* b_w */
            layer->W_gate3   = p; p += (size_t)H * D; /* W_beta (Landauer regime) */
            layer->b_gate3   = p; p += (size_t)H;     /* b_beta */
            layer->phys_scalars = p; p += (size_t)(1 + H + 3 * C);
            break;
        case ARCH_KHL_V2:
            layer->Wq        = p; p += (size_t)D * D;
            layer->Wk        = p; p += (size_t)D * D;
            layer->Wv        = p; p += (size_t)D * D;
            layer->Wo        = p; p += (size_t)D * D;
            layer->Wk_bind_a = p; p += (size_t)D * D; /* W_bind */
            layer->W_gate1   = p; p += (size_t)H * D; /* W_lam (P prior retention) */
            layer->b_gate1   = p; p += (size_t)H;
            layer->W_gate2   = p; p += (size_t)H * D; /* W_w (Kalman write gate) */
            layer->b_gate2   = p; p += (size_t)H;
            layer->W_gate3   = p; p += (size_t)H * D; /* W_gam (S selective decay) */
            layer->b_gate3   = p; p += (size_t)H;
            layer->W_gate4   = p; p += (size_t)H * D; /* W_tau (Householder swap strength) */
            layer->b_gate4   = p; p += (size_t)H;
            layer->phys_scalars = p; p += (size_t)(1 + H + 3 * C);
            break;
        case ARCH_PHYS_SYMP_FLOW:
            layer->Wq             = p; p += (size_t)D * D; /* Wf */
            layer->Wk             = p; p += (size_t)D * D;
            layer->Wv             = p; p += (size_t)D * D;
            layer->Wo             = p; p += (size_t)D * D;
            layer->W_gate1        = p; p += (size_t)3 * D; /* W_phys */
            layer->b_gate1        = p; p += 3;
            layer->W_gate2        = p; p += (size_t)2 * D; /* W_thermo */
            layer->b_gate2        = p; p += 2;
            layer->slot_centroids = p; p += (size_t)M * D;
            break;
        default:
            break;
    }
}

void seq_layer_init_params(SeqLayer *layer, uint64_t *rng) {
    int D = layer->D;
    int H = layer->H;
    int C = D / 2;
    int M = layer->M_slots;
    real_t s = 1.0 / sqrt((real_t)D);

    memset(layer->params, 0, layer->n_params * sizeof(real_t));

    switch (layer->arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:
            init_matrix(layer->Wq, D, D, rng, s);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            break;
        case ARCH_LAPLACE_SSM:
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->W_gate1, C, D, rng, s * 0.5);
            init_matrix(layer->W_gate2, C, D, rng, s * 0.5);
            init_matrix(layer->W_gate3, D, D, rng, s * 0.5);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            for (int c = 0; c < C; ++c) {
                real_t frac = (real_t)c / (real_t)(C > 1 ? C - 1 : 1);
                layer->b_gate1[c] = -3.5 + 4.0 * frac;
                layer->b_gate2[c] = 0.05 + 1.5 * frac;
            }
            for (int i = 0; i < D; ++i) layer->b_gate3[i] = 0.5;
            break;
        case ARCH_HOUSEHOLDER_DELTA:
            init_matrix(layer->Wq, D, D, rng, s);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            init_matrix(layer->Wk_bind_a, D, D, rng, s * 0.5);
            init_matrix(layer->W_gate1, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate2, H, D, rng, s * 0.5);
            for (int h = 0; h < H; ++h) {
                layer->b_gate1[h] = 0.0;
                layer->b_gate2[h] = 3.0;
            }
            layer->phys_scalars[0] = 0.0;
            for (int h = 0; h < H; ++h) layer->phys_scalars[1 + h] = 0.25;
            break;
        case ARCH_KALMAN_LAPLACE:
            init_matrix(layer->Wq, D, D, rng, s);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            init_matrix(layer->Wk_bind_a, D, D, rng, s * 0.5);
            init_matrix(layer->W_gate1, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate2, H, D, rng, s * 0.5);
            for (int h = 0; h < H; ++h) {
                layer->b_gate1[h] = 3.0;
                layer->b_gate2[h] = 0.5;
            }
            layer->phys_scalars[0] = 0.0;
            for (int h = 0; h < H; ++h) layer->phys_scalars[1 + h] = 0.1;
            for (int c = 0; c < C; ++c) {
                real_t frac = (real_t)c / (real_t)(C > 1 ? C - 1 : 1);
                layer->phys_scalars[1 + H + c]         = -3.0 + 3.5 * frac;
                layer->phys_scalars[1 + H + C + c]     = 0.1 + 1.2 * frac;
                layer->phys_scalars[1 + H + 2 * C + c] = 0.3;
            }
            break;
        case ARCH_KHL_UNIFIED:
            init_matrix(layer->Wq, D, D, rng, s);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            init_matrix(layer->Wk_bind_a, D, D, rng, s * 0.5);
            init_matrix(layer->W_gate1, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate2, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate3, H, D, rng, s * 0.5);
            for (int h = 0; h < H; ++h) {
                layer->b_gate1[h] = 1.5;
                layer->b_gate2[h] = 0.0;
                layer->b_gate3[h] = 0.0;
            }
            layer->phys_scalars[0] = 0.0;
            for (int h = 0; h < H; ++h) layer->phys_scalars[1 + h] = 0.25;
            for (int c = 0; c < C; ++c) {
                real_t frac = (real_t)c / (real_t)(C > 1 ? C - 1 : 1);
                layer->phys_scalars[1 + H + c]         = -3.0 + 3.5 * frac;
                layer->phys_scalars[1 + H + C + c]     = 0.1 + 1.2 * frac;
                layer->phys_scalars[1 + H + 2 * C + c] = 0.3;
            }
            break;
        case ARCH_KHL_V2:
            init_matrix(layer->Wq, D, D, rng, s);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            init_matrix(layer->Wk_bind_a, D, D, rng, s * 0.5);
            init_matrix(layer->W_gate1, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate2, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate3, H, D, rng, s * 0.5);
            init_matrix(layer->W_gate4, H, D, rng, s * 0.5);
            for (int h = 0; h < H; ++h) {
                layer->b_gate1[h] = 2.5;  /* lam ~ 0.92 (strong Kalman covariance memory) */
                layer->b_gate2[h] = 0.0;  /* w ~ 0.50 (balanced write gate) */
                layer->b_gate3[h] = 3.0;  /* gam ~ 0.953 (high S retention; can decay on English) */
                layer->b_gate4[h] = 0.0;  /* tau = 1.0 (neutral: rises cleanly to 2.0 on swaps or 0.0 on writes) */
            }
            layer->phys_scalars[0] = 0.0;
            for (int h = 0; h < H; ++h) layer->phys_scalars[1 + h] = 0.25;
            for (int c = 0; c < C; ++c) {
                real_t frac = (real_t)c / (real_t)(C > 1 ? C - 1 : 1);
                layer->phys_scalars[1 + H + c]         = -3.0 + 3.5 * frac;
                layer->phys_scalars[1 + H + C + c]     = 0.1 + 1.2 * frac;
                layer->phys_scalars[1 + H + 2 * C + c] = 0.3;
            }
            break;
        case ARCH_PHYS_SYMP_FLOW:
            init_matrix(layer->Wq, D, D, rng, s * 0.6);
            init_matrix(layer->Wk, D, D, rng, s);
            init_matrix(layer->Wv, D, D, rng, s);
            init_matrix(layer->Wo, D, D, rng, s * 0.7);
            init_matrix(layer->W_gate1, 3, D, rng, s * 0.3);
            layer->b_gate1[0] = -1.0;
            layer->b_gate1[1] = 0.0;
            layer->b_gate1[2] = -0.5;
            init_matrix(layer->W_gate2, 2, D, rng, s * 0.3);
            layer->b_gate2[0] = 0.0;
            layer->b_gate2[1] = 0.0;
            init_matrix(layer->slot_centroids, M, D, rng, s * 1.2);
            break;
        default:
            break;
    }
}

/* ---------- Workspace Allocation ---------- */

static size_t workspace_needed(ArchType arch, int L, int D, int H, int M_slots) {
    int d = D / H;
    int C = D / 2;
    switch (arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:
            return (size_t)4 * L * D + (size_t)H * L * L + 64;
        case ARCH_LAPLACE_SSM:
            return (size_t)4 * L * D + (size_t)(5 * L + 2) * C + 64;
        case ARCH_HOUSEHOLDER_DELTA:
            return (size_t)(11 * L + 1) * D + (size_t)4 * L * H +
                   (size_t)(L + 1) * H * d * d + 64;
        case ARCH_KALMAN_LAPLACE:
            return (size_t)(13 * L + 1) * D + (size_t)6 * L * H +
                   (size_t)(3 * L + 2) * H * d * d + (size_t)2 * (L + 1) * C + 64;
        case ARCH_KHL_UNIFIED:
            return (size_t)(13 * L + 1) * D + (size_t)8 * L * H +
                   (size_t)(3 * L + 2) * H * d * d + (size_t)2 * (L + 1) * C + 64;
        case ARCH_KHL_V2:
            /* 15L+1 D + 9LH + (5L+2)Hdd + 2(L+1)C */
            return (size_t)(15 * L + 1) * D + (size_t)9 * L * H +
                   (size_t)(5 * L + 2) * H * d * d + (size_t)2 * (L + 1) * C + 64;
        case ARCH_PHYS_SYMP_FLOW:
            return (size_t)(9 * L + 2) * D + (size_t)5 * L +
                   (size_t)(L + 1) * M_slots + (size_t)(L + 1) * M_slots * D + 64;
        default:
            return 64;
    }
}

void seq_workspace_init(SeqWorkspace *ws, ArchType arch, int max_L, int D, int H, int M_slots) {
    ws->max_L   = max_L;
    ws->D       = D;
    ws->H       = H;
    ws->d_head  = D / H;
    ws->M_slots = M_slots;
    ws->buf_cap = workspace_needed(arch, max_L, D, H, M_slots);
    ws->buf      = (real_t *)calloc(ws->buf_cap, sizeof(real_t));
    size_t gcap = (size_t)8 * max_L * D + (size_t)6 * H * (D / H) * (D / H) +
                  (size_t)2 * M_slots * D + (size_t)2 * max_L + 1024;
    ws->grad_buf = (real_t *)calloc(gcap, sizeof(real_t));
}

void seq_workspace_free(SeqWorkspace *ws) {
    free(ws->buf);
    free(ws->grad_buf);
    ws->buf = NULL;
    ws->grad_buf = NULL;
}

static inline real_t *grad_ptr(const SeqLayer *layer, const real_t *param_ptr) {
    return layer->grads + (param_ptr - layer->params);
}

/* =========================================================================
 *  ARCH 0: ALiBi Causal Transformer (Honest Length-Extrapolating Reference)
 * ========================================================================= */

static void apply_rope_inplace(real_t *vec, int t, int H, int d, int inverse) {
    for (int h = 0; h < H; ++h) {
        real_t *vh = vec + h * d;
        for (int p = 0; p < d / 2; ++p) {
            real_t freq  = pow(10000.0, -2.0 * (real_t)p / (real_t)d);
            real_t theta = (real_t)t * freq;
            real_t co = cos(theta);
            real_t si = inverse ? -sin(theta) : sin(theta);
            real_t x0 = vh[2 * p];
            real_t x1 = vh[2 * p + 1];
            vh[2 * p]     = co * x0 - si * x1;
            vh[2 * p + 1] = si * x0 + co * x1;
        }
    }
}

static real_t alibi_forward(const SeqLayer *layer, const real_t *restrict X,
                            real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head;
    real_t scale = 1.0 / sqrt((real_t)d);
    real_t *Q = ws->buf;
    real_t *K = Q + (size_t)L * D;
    real_t *V = K + (size_t)L * D;
    real_t *O = V + (size_t)L * D;
    real_t *attn = O + (size_t)L * D;

    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        matvec_fwd(layer->Wq, xt, NULL, Q + (size_t)t * D, D, D);
        matvec_fwd(layer->Wk, xt, NULL, K + (size_t)t * D, D, D);
        matvec_fwd(layer->Wv, xt, NULL, V + (size_t)t * D, D, D);
        if (layer->arch == ARCH_ROPE_TRANSFORMER) {
            apply_rope_inplace(Q + (size_t)t * D, t, H, d, 0);
            apply_rope_inplace(K + (size_t)t * D, t, H, d, 0);
        }
    }

    for (int h = 0; h < H; ++h) {
        real_t slope = (layer->arch == ARCH_ALIBI_TRANSFORMER)
                       ? pow(2.0, -8.0 * (real_t)(h + 1) / (real_t)H)
                       : 0.0;
        real_t *ah = attn + (size_t)h * L * L;
        for (int t = 0; t < L; ++t) {
            const real_t *qt = Q + (size_t)t * D + h * d;
            real_t *row = ah + (size_t)t * L;
            real_t max_s = -1e30;
            for (int j = 0; j <= t; ++j) {
                const real_t *kj = K + (size_t)j * D + h * d;
                real_t dot = 0.0;
                for (int i = 0; i < d; ++i) dot += qt[i] * kj[i];
                real_t sc = dot * scale - slope * (real_t)(t - j);
                row[j] = sc;
                if (sc > max_s) max_s = sc;
            }
            real_t sum = 0.0;
            for (int j = 0; j <= t; ++j) {
                row[j] = exp(row[j] - max_s);
                sum += row[j];
            }
            real_t inv_s = 1.0 / sum;
            real_t *ot = O + (size_t)t * D + h * d;
            for (int i = 0; i < d; ++i) ot[i] = 0.0;
            for (int j = 0; j <= t; ++j) {
                real_t w = row[j] * inv_s;
                row[j] = w;
                const real_t *vj = V + (size_t)j * D + h * d;
                for (int i = 0; i < d; ++i) ot[i] += w * vj[i];
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        matvec_fwd(layer->Wo, O + (size_t)t * D, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void alibi_backward(const SeqLayer *layer, const real_t *restrict X,
                           const real_t *restrict dY, real_t *restrict dX,
                           int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head;
    real_t scale = 1.0 / sqrt((real_t)d);
    const real_t *Q = ws->buf;
    const real_t *K = Q + (size_t)L * D;
    const real_t *V = K + (size_t)L * D;
    const real_t *O = V + (size_t)L * D;
    const real_t *attn = O + (size_t)L * D;

    real_t *dQ = ws->grad_buf;
    real_t *dK = dQ + (size_t)L * D;
    real_t *dV = dK + (size_t)L * D;
    real_t *dO = dV + (size_t)L * D;
    real_t *dalpha = dO + (size_t)L * D;

    memset(dQ, 0, (size_t)4 * L * D * sizeof(real_t));

    real_t *dWo = grad_ptr(layer, layer->Wo);
    real_t *dWq = grad_ptr(layer, layer->Wq);
    real_t *dWk = grad_ptr(layer, layer->Wk);
    real_t *dWv = grad_ptr(layer, layer->Wv);

    for (int t = 0; t < L; ++t) {
        matvec_bwd(layer->Wo, O + (size_t)t * D, dY + (size_t)t * D,
                   dO + (size_t)t * D, dWo, NULL, D, D);
    }

    for (int h = 0; h < H; ++h) {
        const real_t *ah = attn + (size_t)h * L * L;
        for (int t = 0; t < L; ++t) {
            const real_t *row = ah + (size_t)t * L;
            const real_t *dot_o = dO + (size_t)t * D + h * d;
            real_t sum_ad = 0.0;
            for (int j = 0; j <= t; ++j) {
                const real_t *vj = V + (size_t)j * D + h * d;
                real_t *dvj = dV + (size_t)j * D + h * d;
                real_t da = 0.0;
                real_t w = row[j];
                for (int i = 0; i < d; ++i) {
                    da += dot_o[i] * vj[i];
                    dvj[i] += w * dot_o[i];
                }
                dalpha[j] = da;
                sum_ad += w * da;
            }
            const real_t *qt = Q + (size_t)t * D + h * d;
            real_t *dqt = dQ + (size_t)t * D + h * d;
            for (int j = 0; j <= t; ++j) {
                real_t ds = row[j] * (dalpha[j] - sum_ad) * scale;
                const real_t *kj = K + (size_t)j * D + h * d;
                real_t *dkj = dK + (size_t)j * D + h * d;
                for (int i = 0; i < d; ++i) {
                    dqt[i] += ds * kj[i];
                    dkj[i] += ds * qt[i];
                }
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt = dX + (size_t)t * D;
        if (layer->arch == ARCH_ROPE_TRANSFORMER) {
            apply_rope_inplace(dQ + (size_t)t * D, t, H, d, 1);
            apply_rope_inplace(dK + (size_t)t * D, t, H, d, 1);
        }
        matvec_bwd(layer->Wq, xt, dQ + (size_t)t * D, dxt, dWq, NULL, D, D);
        matvec_bwd(layer->Wk, xt, dK + (size_t)t * D, dxt, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dV + (size_t)t * D, dxt, dWv, NULL, D, D);
    }
}

/* =========================================================================
 *  ARCH 1: Selective Complex-Pole Laplace SSM (Commutative Baseline)
 * ========================================================================= */

static real_t laplace_forward(const SeqLayer *layer, const real_t *restrict X,
                              real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, C = D / 2;
    real_t *u     = ws->buf;
    real_t *raw_a = u + (size_t)L * D;
    real_t *alpha = raw_a + (size_t)L * C;
    real_t *omega = alpha + (size_t)L * C;
    real_t *raw_g = omega + (size_t)L * C;
    real_t *g     = raw_g + (size_t)L * D;
    real_t *h_re  = g + (size_t)L * D;
    real_t *h_im  = h_re + (size_t)(L + 1) * C;
    real_t *z     = h_im + (size_t)(L + 1) * C;

    memset(h_re, 0, (size_t)C * sizeof(real_t));
    memset(h_im, 0, (size_t)C * sizeof(real_t));

    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *ut = u + (size_t)t * D;
        real_t *rat = raw_a + (size_t)t * C;
        real_t *at  = alpha + (size_t)t * C;
        real_t *wt  = omega + (size_t)t * C;
        real_t *rgt = raw_g + (size_t)t * D;
        real_t *gt  = g + (size_t)t * D;
        real_t *zt  = z + (size_t)t * D;

        matvec_fwd(layer->Wv, xt, NULL, ut, D, D);
        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, rat, C, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, wt, C, D);
        matvec_fwd(layer->W_gate3, xt, layer->b_gate3, rgt, D, D);

        for (int i = 0; i < D; ++i) gt[i] = sigmoid_f(rgt[i]);

        const real_t *hre_p = h_re + (size_t)t * C;
        const real_t *him_p = h_im + (size_t)t * C;
        real_t *hre_c = h_re + (size_t)(t + 1) * C;
        real_t *him_c = h_im + (size_t)(t + 1) * C;

        for (int c = 0; c < C; ++c) {
            real_t a = softplus_f(rat[c]) + 1e-4;
            at[c] = a;
            real_t r = exp(-a);
            real_t co = cos(wt[c]);
            real_t si = sin(wt[c]);
            real_t a_re = r * co;
            real_t a_im = r * si;
            real_t b_sc = 1.0 - r;
            real_t ure = ut[2 * c];
            real_t uim = ut[2 * c + 1];
            hre_c[c] = a_re * hre_p[c] - a_im * him_p[c] + b_sc * ure;
            him_c[c] = a_im * hre_p[c] + a_re * him_p[c] + b_sc * uim;
            zt[2 * c]     = gt[2 * c] * hre_c[c];
            zt[2 * c + 1] = gt[2 * c + 1] * him_c[c];
        }
        matvec_fwd(layer->Wo, zt, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void laplace_backward(const SeqLayer *layer, const real_t *restrict X,
                             const real_t *restrict dY, real_t *restrict dX,
                             int L, SeqWorkspace *ws) {
    int D = layer->D, C = D / 2;
    const real_t *u     = ws->buf;
    const real_t *raw_a = u + (size_t)L * D;
    const real_t *alpha = raw_a + (size_t)L * C;
    const real_t *omega = alpha + (size_t)L * C;
    const real_t *raw_g = omega + (size_t)L * C;
    const real_t *g     = raw_g + (size_t)L * D;
    const real_t *h_re  = g + (size_t)L * D;
    const real_t *h_im  = h_re + (size_t)(L + 1) * C;
    const real_t *z     = h_im + (size_t)(L + 1) * C;

    real_t *dh_re = ws->grad_buf;
    real_t *dh_im = dh_re + C;
    real_t *dz    = dh_im + C;
    real_t *du    = dz + D;
    real_t *drg   = du + D;
    real_t *dra   = drg + D;
    real_t *dom   = dra + C;

    memset(dh_re, 0, (size_t)2 * C * sizeof(real_t));

    real_t *dWo = grad_ptr(layer, layer->Wo);
    real_t *dWu = grad_ptr(layer, layer->Wv);
    real_t *dWa = grad_ptr(layer, layer->W_gate1);
    real_t *dba = grad_ptr(layer, layer->b_gate1);
    real_t *dWw = grad_ptr(layer, layer->W_gate2);
    real_t *dbw = grad_ptr(layer, layer->b_gate2);
    real_t *dWg = grad_ptr(layer, layer->W_gate3);
    real_t *dbg = grad_ptr(layer, layer->b_gate3);

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt  = X + (size_t)t * D;
        real_t *dxt       = dX + (size_t)t * D;
        const real_t *ut  = u + (size_t)t * D;
        const real_t *rat = raw_a + (size_t)t * C;
        const real_t *at  = alpha + (size_t)t * C;
        const real_t *wt  = omega + (size_t)t * C;
        const real_t *gt  = g + (size_t)t * D;
        const real_t *zt  = z + (size_t)t * D;
        const real_t *hre_p = h_re + (size_t)t * C;
        const real_t *him_p = h_im + (size_t)t * C;
        const real_t *hre_c = h_re + (size_t)(t + 1) * C;
        const real_t *him_c = h_im + (size_t)(t + 1) * C;

        memset(dz, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, zt, dY + (size_t)t * D, dz, dWo, NULL, D, D);

        for (int c = 0; c < C; ++c) {
            real_t dhr = dh_re[c] + dz[2 * c] * gt[2 * c];
            real_t dhi = dh_im[c] + dz[2 * c + 1] * gt[2 * c + 1];

            drg[2 * c]     = dz[2 * c] * hre_c[c] * gt[2 * c] * (1.0 - gt[2 * c]);
            drg[2 * c + 1] = dz[2 * c + 1] * him_c[c] * gt[2 * c + 1] * (1.0 - gt[2 * c + 1]);

            real_t r  = exp(-at[c]);
            real_t co = cos(wt[c]);
            real_t si = sin(wt[c]);
            real_t a_re = r * co;
            real_t a_im = r * si;
            real_t b_sc = 1.0 - r;

            du[2 * c]     = dhr * b_sc;
            du[2 * c + 1] = dhi * b_sc;

            real_t da_re = dhr * hre_p[c] + dhi * him_p[c];
            real_t da_im = -dhr * him_p[c] + dhi * hre_p[c];

            real_t dr = da_re * co + da_im * si - (dhr * ut[2 * c] + dhi * ut[2 * c + 1]);
            real_t dalpha = dr * (-r);
            dra[c] = dalpha * sigmoid_f(rat[c]);
            dom[c] = da_re * (-r * si) + da_im * (r * co);

            dh_re[c] = a_re * dhr + a_im * dhi;
            dh_im[c] = -a_im * dhr + a_re * dhi;
        }

        matvec_bwd(layer->Wv, xt, du, dxt, dWu, NULL, D, D);
        matvec_bwd(layer->W_gate1, xt, dra, dxt, dWa, dba, C, D);
        matvec_bwd(layer->W_gate2, xt, dom, dxt, dWw, dbw, C, D);
        matvec_bwd(layer->W_gate3, xt, drg, dxt, dWg, dbg, D, D);
    }
}

/* =========================================================================
 *  Helper: Context-Bilinear Anti-Collision Key/Query Binding
 *   c[t] = rho_c * c[t-1] + (1 - rho_c) * x[t]
 *   m[t] = tanh(W_bind * c[t-1])
 *   tilde_v[i] = v0[i] * (1 + m[i]) + v0[(i+1)%D] * m[i]
 *   Normalized per head h: out = tilde / sqrt(||tilde||^2 + eps)
 * ========================================================================= */

static void bind_and_norm_fwd(const real_t *v0, const real_t *m,
                              real_t *v_tilde, real_t *v_out, real_t *inv_n,
                              int D, int H, int d) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        v_tilde[i] = v0[i] * (1.0 + m[i]) + v0[ip] * m[i];
    }
    for (int h = 0; h < H; ++h) {
        real_t ss = 0.0;
        for (int i = 0; i < d; ++i) {
            real_t val = v_tilde[h * d + i];
            ss += val * val;
        }
        real_t in = 1.0 / sqrt(ss + 1e-6);
        inv_n[h] = in;
        for (int i = 0; i < d; ++i) {
            v_out[h * d + i] = v_tilde[h * d + i] * in;
        }
    }
}

static void bind_and_norm_bwd(const real_t *v0, const real_t *m,
                              const real_t *v_out, const real_t *inv_n,
                              const real_t *dv_out,
                              real_t *dv0, real_t *dm,
                              int D, int H, int d) {
    real_t dvt[128]; /* D <= 128 */
    for (int h = 0; h < H; ++h) {
        real_t dot = 0.0;
        for (int i = 0; i < d; ++i) dot += dv_out[h * d + i] * v_out[h * d + i];
        real_t in = inv_n[h];
        for (int i = 0; i < d; ++i) {
            dvt[h * d + i] = in * (dv_out[h * d + i] - v_out[h * d + i] * dot);
        }
    }
    for (int i = 0; i < D; ++i) dv0[i] = 0.0;
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        real_t g = dvt[i];
        dv0[i]  += g * (1.0 + m[i]);
        dv0[ip] += g * m[i];
        dm[i]   += g * (v0[i] + v0[ip]);
    }
}

/* =========================================================================
 *  ARCH 2: Generalized Householder-Delta + Bilinear Key Binding
 * ========================================================================= */

static real_t hdelta_forward(const SeqLayer *layer, const real_t *restrict X,
                             real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head;
    int dd = d * d;
    real_t *c       = ws->buf;
    real_t *m       = c + (size_t)(L + 1) * D;
    real_t *q0      = m + (size_t)L * D;
    real_t *k0      = q0 + (size_t)L * D;
    real_t *q_tilde = k0 + (size_t)L * D;
    real_t *k_tilde = q_tilde + (size_t)L * D;
    real_t *q       = k_tilde + (size_t)L * D;
    real_t *k       = q + (size_t)L * D;
    real_t *v       = k + (size_t)L * D;
    real_t *p_vec   = v + (size_t)L * D;
    real_t *o_vec   = p_vec + (size_t)L * D;
    real_t *q_invn  = o_vec + (size_t)L * D;
    real_t *k_invn  = q_invn + (size_t)L * H;
    real_t *beta    = k_invn + (size_t)L * H;
    real_t *lam     = beta + (size_t)L * H;
    real_t *S       = lam + (size_t)L * H;

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    memset(c, 0, (size_t)D * sizeof(real_t));

    /* Init S[0] = s0[h] * I */
    memset(S, 0, (size_t)H * dd * sizeof(real_t));
    for (int h = 0; h < H; ++h) {
        real_t s0 = layer->phys_scalars[1 + h];
        real_t *Sh = S + (size_t)h * dd;
        for (int i = 0; i < d; ++i) Sh[i * d + i] = s0;
    }

    real_t raw_b[16], raw_l[16];
    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        const real_t *cp = c + (size_t)t * D;
        real_t *cc = c + (size_t)(t + 1) * D;
        real_t *mt = m + (size_t)t * D;

        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0 - rho_c) * xt[i];
        matvec_fwd(layer->Wk_bind_a, cp, NULL, mt, D, D);
        for (int i = 0; i < D; ++i) mt[i] = tanh(mt[i]);

        matvec_fwd(layer->Wq, xt, NULL, q0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wk, xt, NULL, k0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wv, xt, NULL, v  + (size_t)t * D, D, D);

        bind_and_norm_fwd(q0 + (size_t)t * D, mt, q_tilde + (size_t)t * D,
                          q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_and_norm_fwd(k0 + (size_t)t * D, mt, k_tilde + (size_t)t * D,
                          k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);

        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_b, H, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_l, H, D);

        for (int h = 0; h < H; ++h) {
            real_t bt = 2.0 * sigmoid_f(raw_b[h]);
            real_t lt = sigmoid_f(raw_l[h]);
            beta[(size_t)t * H + h] = bt;
            lam[(size_t)t * H + h]  = lt;

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            real_t *pt       = p_vec + (size_t)t * D + h * d;
            real_t *ot       = o_vec + (size_t)t * D + h * d;

            /* p = S_prev * k */
            for (int i = 0; i < d; ++i) {
                const real_t *row = Sp + i * d;
                real_t acc = 0.0;
                for (int j = 0; j < d; ++j) acc += row[j] * kt[j];
                pt[i] = acc;
            }
            /* S_curr = lam * S_prev + beta * (v - lam * p) * k^T */
            for (int i = 0; i < d; ++i) {
                real_t ei = vt[i] - lt * pt[i];
                real_t bei = bt * ei;
                const real_t *rprev = Sp + i * d;
                real_t *rcurr = Sc + i * d;
                real_t o_acc = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t val = lt * rprev[j] + bei * kt[j];
                    rcurr[j] = val;
                    o_acc += val * qt[j];
                }
                ot[i] = o_acc;
            }
        }
        matvec_fwd(layer->Wo, o_vec + (size_t)t * D, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void hdelta_backward(const SeqLayer *layer, const real_t *restrict X,
                            const real_t *restrict dY, real_t *restrict dX,
                            int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head;
    int dd = d * d;
    const real_t *c       = ws->buf;
    const real_t *m       = c + (size_t)(L + 1) * D;
    const real_t *q0      = m + (size_t)L * D;
    const real_t *k0      = q0 + (size_t)L * D;
    const real_t *q_tilde = k0 + (size_t)L * D;
    const real_t *k_tilde = q_tilde + (size_t)L * D;
    const real_t *q       = k_tilde + (size_t)L * D;
    const real_t *k       = q + (size_t)L * D;
    const real_t *v       = k + (size_t)L * D;
    const real_t *p_vec   = v + (size_t)L * D;
    const real_t *o_vec   = p_vec + (size_t)L * D;
    const real_t *q_invn  = o_vec + (size_t)L * D;
    const real_t *k_invn  = q_invn + (size_t)L * H;
    const real_t *beta    = k_invn + (size_t)L * H;
    const real_t *lam     = beta + (size_t)L * H;
    const real_t *S       = lam + (size_t)L * H;

    real_t *dS    = ws->grad_buf;
    real_t *dS_nx = dS + (size_t)H * dd;
    real_t *dc    = dS_nx + (size_t)H * dd;
    real_t *do_v  = dc + D;
    real_t *dq    = do_v + D;
    real_t *dk    = dq + D;
    real_t *dv    = dk + D;
    real_t *dq0   = dv + D;
    real_t *dk0   = dq0 + D;
    real_t *dm    = dk0 + D;
    real_t *dm_r  = dm + D;

    memset(dS, 0, (size_t)H * dd * sizeof(real_t));
    memset(dc, 0, (size_t)D * sizeof(real_t));

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    real_t drho_c = 0.0;

    real_t *dWo  = grad_ptr(layer, layer->Wo);
    real_t *dWq  = grad_ptr(layer, layer->Wq);
    real_t *dWk  = grad_ptr(layer, layer->Wk);
    real_t *dWv  = grad_ptr(layer, layer->Wv);
    real_t *dWb  = grad_ptr(layer, layer->Wk_bind_a);
    real_t *dWbt = grad_ptr(layer, layer->W_gate1);
    real_t *dbbt = grad_ptr(layer, layer->b_gate1);
    real_t *dWlm = grad_ptr(layer, layer->W_gate2);
    real_t *dblm = grad_ptr(layer, layer->b_gate2);
    real_t *dphys = grad_ptr(layer, layer->phys_scalars);

    real_t draw_b[16], draw_l[16], dp_vec[64], e_vec[64];

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt = dX + (size_t)t * D;

        memset(do_v, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, o_vec + (size_t)t * D, dY + (size_t)t * D, do_v, dWo, NULL, D, D);

        for (int h = 0; h < H; ++h) {
            real_t bt = beta[(size_t)t * H + h];
            real_t lt = lam[(size_t)t * H + h];
            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            real_t *dSh = dS + (size_t)h * dd;
            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            const real_t *pt = p_vec + (size_t)t * D + h * d;
            const real_t *ot_g = do_v + h * d;
            real_t *dqt = dq + h * d;
            real_t *dkt = dk + h * d;
            real_t *dvt = dv + h * d;

            /* dq = Sc^T * do, dS += do * q^T */
            for (int j = 0; j < d; ++j) dqt[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t gi = ot_g[i];
                const real_t *sc_row = Sc + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dqt[j]    += sc_row[j] * gi;
                    ds_row[j] += gi * qt[j];
                }
            }

            /* r = dS * k, e = v - lam * p */
            real_t dbeta = 0.0;
            real_t dlam_p = 0.0;
            for (int i = 0; i < d; ++i) {
                const real_t *ds_row = dSh + i * d;
                real_t acc = 0.0;
                for (int j = 0; j < d; ++j) acc += ds_row[j] * kt[j];
                e_vec[i] = vt[i] - lt * pt[i];
                dbeta  += e_vec[i] * acc;
                dlam_p += pt[i] * acc;
                dvt[i]  = bt * acc;
                dp_vec[i] = -bt * lt * acc;
            }

            /* dk = beta * dS^T * e + Sp^T * dp; dlam = <dS, Sp> - beta * p^T r */
            for (int j = 0; j < d; ++j) dkt[j] = 0.0;
            real_t tr_ds_sp = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t bei = bt * e_vec[i];
                real_t dpi = dp_vec[i];
                const real_t *ds_row = dSh + i * d;
                const real_t *sp_row = Sp + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]   += bei * ds_row[j] + dpi * sp_row[j];
                    tr_ds_sp += ds_row[j] * sp_row[j];
                }
            }
            real_t dlam = tr_ds_sp - bt * dlam_p;

            /* beta = 2 * sig -> d(beta)/d(raw) = beta * (1 - beta/2) */
            draw_b[h] = dbeta * bt * (1.0 - 0.5 * bt);
            draw_l[h] = dlam  * lt * (1.0 - lt);

            /* dS_prev = lam * dS + dp * k^T */
            for (int i = 0; i < d; ++i) {
                real_t dpi = dp_vec[i];
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    ds_row[j] = lt * ds_row[j] + dpi * kt[j];
                }
            }
        }

        /* Backprop through bilinear binding & norm */
        memset(dm, 0, (size_t)D * sizeof(real_t));
        bind_and_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                          q_invn + (size_t)t * H, dq, dq0, dm, D, H, d);
        bind_and_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                          k_invn + (size_t)t * H, dk, dk0, dm, D, H, d);

        matvec_bwd(layer->Wq, xt, dq0, dxt, dWq, NULL, D, D);
        matvec_bwd(layer->Wk, xt, dk0, dxt, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dv,  dxt, dWv, NULL, D, D);
        matvec_bwd(layer->W_gate1, xt, draw_b, dxt, dWbt, dbbt, H, D);
        matvec_bwd(layer->W_gate2, xt, draw_l, dxt, dWlm, dblm, H, D);

        /* c[t+1] = rho_c * c[t] + (1 - rho_c) * x[t] */
        const real_t *cp = c + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            real_t dci = dc[i];
            drho_c += dci * (cp[i] - xt[i]);
            dxt[i] += dci * (1.0 - rho_c);
            dc[i]   = dci * rho_c;
        }
        /* m[t] = tanh(W_bind * c[t]) */
        const real_t *mt = m + (size_t)t * D;
        for (int i = 0; i < D; ++i) dm_r[i] = dm[i] * (1.0 - mt[i] * mt[i]);
        matvec_bwd(layer->Wk_bind_a, cp, dm_r, dc, dWb, NULL, D, D);
    }

    dphys[0] += drho_c * rho_c * (1.0 - rho_c);
    for (int h = 0; h < H; ++h) {
        const real_t *dSh = dS + (size_t)h * dd;
        real_t tr = 0.0;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dphys[1 + h] += tr;
    }
}

/* =========================================================================
 *  ARCH 3: Prior-Stabilized Kalman-Laplace RLS Memory
 * ========================================================================= */

static real_t kalman_forward(const SeqLayer *layer, const real_t *restrict X,
                             real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    real_t *c        = ws->buf;
    real_t *m        = c + (size_t)(L + 1) * D;
    real_t *q0       = m + (size_t)L * D;
    real_t *k0       = q0 + (size_t)L * D;
    real_t *q_tilde  = k0 + (size_t)L * D;
    real_t *k_tilde  = q_tilde + (size_t)L * D;
    real_t *q        = k_tilde + (size_t)L * D;
    real_t *k        = q + (size_t)L * D;
    real_t *v        = k + (size_t)L * D;
    real_t *u_vec    = v + (size_t)L * D;
    real_t *p_vec    = u_vec + (size_t)L * D;
    real_t *o_kal    = p_vec + (size_t)L * D;
    real_t *o_tot    = o_kal + (size_t)L * D;
    real_t *q_invn   = o_tot + (size_t)L * D;
    real_t *k_invn   = q_invn + (size_t)L * H;
    real_t *lam      = k_invn + (size_t)L * H;
    real_t *w_gate   = lam + (size_t)L * H;
    real_t *eta_sc   = w_gate + (size_t)L * H;
    real_t *s_den    = eta_sc + (size_t)L * H;
    real_t *S        = s_den + (size_t)L * H;
    real_t *P        = S + (size_t)(L + 1) * H * dd;
    real_t *Ptilde   = P + (size_t)(L + 1) * H * dd;
    real_t *lap_re   = Ptilde + (size_t)L * H * dd;
    real_t *lap_im   = lap_re + (size_t)(L + 1) * C;

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(real_t));
    memset(S, 0, (size_t)H * dd * sizeof(real_t));
    memset(P, 0, (size_t)H * dd * sizeof(real_t));
    memset(lap_re, 0, (size_t)C * sizeof(real_t));
    memset(lap_im, 0, (size_t)C * sizeof(real_t));

    for (int h = 0; h < H; ++h) {
        real_t s0 = layer->phys_scalars[1 + h];
        real_t *Sh = S + (size_t)h * dd;
        real_t *Ph = P + (size_t)h * dd;
        for (int i = 0; i < d; ++i) {
            Sh[i * d + i] = s0;
            Ph[i * d + i] = 1.0; /* P_0 = I */
        }
    }

    real_t raw_l[16], raw_w[16];
    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        const real_t *cp = c + (size_t)t * D;
        real_t *cc = c + (size_t)(t + 1) * D;
        real_t *mt = m + (size_t)t * D;

        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0 - rho_c) * xt[i];
        matvec_fwd(layer->Wk_bind_a, cp, NULL, mt, D, D);
        for (int i = 0; i < D; ++i) mt[i] = tanh(mt[i]);

        matvec_fwd(layer->Wq, xt, NULL, q0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wk, xt, NULL, k0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wv, xt, NULL, v  + (size_t)t * D, D, D);

        bind_and_norm_fwd(q0 + (size_t)t * D, mt, q_tilde + (size_t)t * D,
                          q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_and_norm_fwd(k0 + (size_t)t * D, mt, k_tilde + (size_t)t * D,
                          k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);

        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_l, H, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_w, H, D);

        /* Parallel Selective-Pole Laplace Context */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            real_t r = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t a_re = r * cos(lap_w[ci]);
            real_t a_im = r * sin(lap_w[ci]);
            real_t b_sc = 1.0 - r;
            lre_c[ci] = a_re * lre_p[ci] - a_im * lim_p[ci] + b_sc * xt[2 * ci];
            lim_c[ci] = a_im * lre_p[ci] + a_re * lim_p[ci] + b_sc * xt[2 * ci + 1];
        }

        /* Prior-Stabilized Sherman-Morrison Kalman/RLS per head */
        for (int h = 0; h < H; ++h) {
            real_t lt = sigmoid_f(raw_l[h]);
            real_t wt = sigmoid_f(raw_w[h]);
            lam[(size_t)t * H + h]    = lt;
            w_gate[(size_t)t * H + h] = wt;

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Pc       = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            real_t *Pt       = Ptilde + (size_t)t * H * dd + (size_t)h * dd;

            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            real_t *ut       = u_vec + (size_t)t * D + h * d;
            real_t *pt       = p_vec + (size_t)t * D + h * d;
            real_t *ok       = o_kal + (size_t)t * D + h * d;

            /* 1. P_tilde = lam * P_prev + (1 - lam) * I */
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    Pt[i * d + j] = lt * Pp[i * d + j] + (i == j ? (1.0 - lt) : 0.0);
                }
            }
            /* 2. u = P_tilde * k, alpha = k^T u, p = S_prev * k */
            real_t alpha = 0.0;
            for (int i = 0; i < d; ++i) {
                const real_t *pt_row = Pt + i * d;
                const real_t *sp_row = Sp + i * d;
                real_t ua = 0.0, pa = 0.0;
                for (int j = 0; j < d; ++j) {
                    ua += pt_row[j] * kt[j];
                    pa += sp_row[j] * kt[j];
                }
                ut[i] = ua;
                pt[i] = pa;
                alpha += kt[i] * ua;
            }
            /* 3. s_den = 1 + w * alpha, eta = w / s_den */
            real_t sd = 1.0 + wt * alpha;
            real_t et = wt / sd;
            s_den[(size_t)t * H + h]  = sd;
            eta_sc[(size_t)t * H + h] = et;

            /* 4. S_curr = S_prev + (v - p) * (eta * u)^T, P_curr = P_tilde - eta * u * u^T */
            for (int i = 0; i < d; ++i) {
                real_t ei = vt[i] - pt[i];
                real_t e_et = ei * et;
                real_t u_et = ut[i] * et;
                const real_t *sp_row = Sp + i * d;
                const real_t *pt_row = Pt + i * d;
                real_t *sc_row = Sc + i * d;
                real_t *pc_row = Pc + i * d;
                real_t o_acc = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t sv = sp_row[j] + e_et * ut[j];
                    sc_row[j] = sv;
                    pc_row[j] = pt_row[j] - u_et * ut[j];
                    o_acc += sv * qt[j];
                }
                ok[i] = o_acc;
            }
        }

        real_t *ot = o_tot + (size_t)t * D;
        const real_t *ok = o_kal + (size_t)t * D;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = ok[2 * ci]     + lap_mix[ci] * lre_c[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * lim_c[ci];
        }
        matvec_fwd(layer->Wo, ot, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void kalman_backward(const SeqLayer *layer, const real_t *restrict X,
                            const real_t *restrict dY, real_t *restrict dX,
                            int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    const real_t *c        = ws->buf;
    const real_t *m        = c + (size_t)(L + 1) * D;
    const real_t *q0       = m + (size_t)L * D;
    const real_t *k0       = q0 + (size_t)L * D;
    const real_t *q_tilde  = k0 + (size_t)L * D;
    const real_t *k_tilde  = q_tilde + (size_t)L * D;
    const real_t *q        = k_tilde + (size_t)L * D;
    const real_t *k        = q + (size_t)L * D;
    const real_t *v        = k + (size_t)L * D;
    const real_t *u_vec    = v + (size_t)L * D;
    const real_t *p_vec    = u_vec + (size_t)L * D;
    const real_t *o_kal    = p_vec + (size_t)L * D;
    const real_t *o_tot    = o_kal + (size_t)L * D;
    const real_t *q_invn   = o_tot + (size_t)L * D;
    const real_t *k_invn   = q_invn + (size_t)L * H;
    const real_t *lam      = k_invn + (size_t)L * H;
    const real_t *w_gate   = lam + (size_t)L * H;
    const real_t *eta_sc   = w_gate + (size_t)L * H;
    const real_t *s_den    = eta_sc + (size_t)L * H;
    const real_t *S        = s_den + (size_t)L * H;
    const real_t *P        = S + (size_t)(L + 1) * H * dd;
    const real_t *Ptilde   = P + (size_t)(L + 1) * H * dd;
    const real_t *lap_re   = Ptilde + (size_t)L * H * dd;
    const real_t *lap_im   = lap_re + (size_t)(L + 1) * C;

    real_t *dS     = ws->grad_buf;
    real_t *dP     = dS + (size_t)H * dd;
    real_t *dPt    = dP + (size_t)H * dd;
    real_t *dc     = dPt + (size_t)dd;
    real_t *do_t   = dc + D;
    real_t *dq     = do_t + D;
    real_t *dk     = dq + D;
    real_t *dv     = dk + D;
    real_t *dq0    = dv + D;
    real_t *dk0    = dq0 + D;
    real_t *dm     = dk0 + D;
    real_t *dm_r   = dm + D;
    real_t *dl_re  = dm_r + D;
    real_t *dl_im  = dl_re + C;

    memset(dS, 0, (size_t)H * dd * sizeof(real_t));
    memset(dP, 0, (size_t)H * dd * sizeof(real_t));
    memset(dc, 0, (size_t)D * sizeof(real_t));
    memset(dl_re, 0, (size_t)2 * C * sizeof(real_t));

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    real_t drho_c = 0.0;
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    real_t *dWo  = grad_ptr(layer, layer->Wo);
    real_t *dWq  = grad_ptr(layer, layer->Wq);
    real_t *dWk  = grad_ptr(layer, layer->Wk);
    real_t *dWv  = grad_ptr(layer, layer->Wv);
    real_t *dWb  = grad_ptr(layer, layer->Wk_bind_a);
    real_t *dWlm = grad_ptr(layer, layer->W_gate1);
    real_t *dblm = grad_ptr(layer, layer->b_gate1);
    real_t *dWwg = grad_ptr(layer, layer->W_gate2);
    real_t *dbwg = grad_ptr(layer, layer->b_gate2);
    real_t *dphys = grad_ptr(layer, layer->phys_scalars);
    real_t *dlap_a = dphys + 1 + H;
    real_t *dlap_w = dlap_a + C;
    real_t *dlap_m = dlap_w + C;

    real_t draw_l[16], draw_w[16], de_v[64], dg_v[64], du_v[64], e_v[64];

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt = dX + (size_t)t * D;

        memset(do_t, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, o_tot + (size_t)t * D, dY + (size_t)t * D, do_t, dWo, NULL, D, D);

        /* Backprop Laplace context branch */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        const real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        const real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            dlap_m[ci] += do_t[2 * ci] * lre_c[ci] + do_t[2 * ci + 1] * lim_c[ci];
            real_t dhr = dl_re[ci] + do_t[2 * ci] * lap_mix[ci];
            real_t dhi = dl_im[ci] + do_t[2 * ci + 1] * lap_mix[ci];

            real_t r  = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t co = cos(lap_w[ci]);
            real_t si = sin(lap_w[ci]);
            real_t a_re = r * co;
            real_t a_im = r * si;
            real_t b_sc = 1.0 - r;

            dxt[2 * ci]     += dhr * b_sc;
            dxt[2 * ci + 1] += dhi * b_sc;

            real_t da_re = dhr * lre_p[ci] + dhi * lim_p[ci];
            real_t da_im = -dhr * lim_p[ci] + dhi * lre_p[ci];
            real_t dr = da_re * co + da_im * si - (dhr * xt[2 * ci] + dhi * xt[2 * ci + 1]);
            dlap_a[ci] += dr * (-r) * sigmoid_f(lap_a_raw[ci]);
            dlap_w[ci] += da_re * (-r * si) + da_im * (r * co);

            dl_re[ci] = a_re * dhr + a_im * dhi;
            dl_im[ci] = -a_im * dhr + a_re * dhi;
        }

        /* Backprop Kalman/RLS per head */
        for (int h = 0; h < H; ++h) {
            real_t lt = lam[(size_t)t * H + h];
            real_t wt = w_gate[(size_t)t * H + h];
            real_t et = eta_sc[(size_t)t * H + h];
            real_t sd = s_den[(size_t)t * H + h];

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;

            real_t *dSh = dS + (size_t)h * dd;
            real_t *dPh = dP + (size_t)h * dd;

            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            const real_t *ut = u_vec + (size_t)t * D + h * d;
            const real_t *pt = p_vec + (size_t)t * D + h * d;
            const real_t *ot_g = do_t + h * d;

            real_t *dqt = dq + h * d;
            real_t *dkt = dk + h * d;
            real_t *dvt = dv + h * d;

            /* 1. o_kal = Sc * q */
            for (int j = 0; j < d; ++j) dqt[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t gi = ot_g[i];
                const real_t *sc_row = Sc + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dqt[j]    += sc_row[j] * gi;
                    ds_row[j] += gi * qt[j];
                }
            }

            /* 2. S_curr = S_prev + e * g^T, g = eta * u, e = v - S_prev * k */
            for (int j = 0; j < d; ++j) dg_v[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                e_v[i] = vt[i] - pt[i];
                const real_t *ds_row = dSh + i * d;
                real_t de = 0.0;
                for (int j = 0; j < d; ++j) {
                    de      += ds_row[j] * (et * ut[j]);
                    dg_v[j] += ds_row[j] * e_v[i];
                }
                de_v[i] = de;
                dvt[i]  = de;
            }

            /* dp = -de => dk = Sp^T * (-de), dS_prev = dS_curr + (-de) * k^T */
            for (int j = 0; j < d; ++j) dkt[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t dpi = -de_v[i];
                const real_t *sp_row = Sp + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]    += sp_row[j] * dpi;
                    ds_row[j] += dpi * kt[j];
                }
            }

            /* 3. P_curr = P_tilde - eta * u * u^T and g = eta * u */
            real_t deta = 0.0;
            for (int i = 0; i < d; ++i) {
                deta += dg_v[i] * ut[i];
                real_t dp_u = 0.0, dpt_u = 0.0;
                for (int j = 0; j < d; ++j) {
                    dp_u  += dPh[i * d + j] * ut[j];
                    dpt_u += dPh[j * d + i] * ut[j];
                }
                deta   -= ut[i] * dp_u;
                du_v[i] = et * dg_v[i] - et * (dp_u + dpt_u);
            }

            /* 4. eta = w / (1 + w * alpha) */
            real_t dw     = deta / (sd * sd);
            real_t dalpha = -deta * et * et;
            draw_w[h]     = dw * wt * (1.0 - wt);
            for (int i = 0; i < d; ++i) {
                dkt[i]  += dalpha * ut[i];
                du_v[i] += dalpha * kt[i];
            }

            /* 5. u = P_tilde * k => dP_tilde = dP + du * k^T, dk += P_tilde^T * du */
            for (int i = 0; i < d; ++i) {
                real_t dui = du_v[i];
                const real_t *pt_row = Pt + i * d;
                const real_t *dp_row = dPh + i * d;
                real_t *dpt_row = dPt + i * d;
                for (int j = 0; j < d; ++j) {
                    dpt_row[j] = dp_row[j] + dui * kt[j];
                    dkt[j]    += pt_row[j] * dui;
                }
            }

            /* 6. P_tilde = lam * P_prev + (1 - lam) * I */
            real_t dlam = 0.0;
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    real_t v_dpt = dPt[i * d + j];
                    dlam += v_dpt * (Pp[i * d + j] - (i == j ? 1.0 : 0.0));
                    dPh[i * d + j] = lt * v_dpt;
                }
            }
            draw_l[h] = dlam * lt * (1.0 - lt);
        }

        /* Backprop through bilinear binding & norm */
        memset(dm, 0, (size_t)D * sizeof(real_t));
        bind_and_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                          q_invn + (size_t)t * H, dq, dq0, dm, D, H, d);
        bind_and_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                          k_invn + (size_t)t * H, dk, dk0, dm, D, H, d);

        matvec_bwd(layer->Wq, xt, dq0, dxt, dWq, NULL, D, D);
        matvec_bwd(layer->Wk, xt, dk0, dxt, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dv,  dxt, dWv, NULL, D, D);
        matvec_bwd(layer->W_gate1, xt, draw_l, dxt, dWlm, dblm, H, D);
        matvec_bwd(layer->W_gate2, xt, draw_w, dxt, dWwg, dbwg, H, D);

        const real_t *cp = c + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            real_t dci = dc[i];
            drho_c += dci * (cp[i] - xt[i]);
            dxt[i] += dci * (1.0 - rho_c);
            dc[i]   = dci * rho_c;
        }
        const real_t *mt = m + (size_t)t * D;
        for (int i = 0; i < D; ++i) dm_r[i] = dm[i] * (1.0 - mt[i] * mt[i]);
        matvec_bwd(layer->Wk_bind_a, cp, dm_r, dc, dWb, NULL, D, D);
    }

    dphys[0] += drho_c * rho_c * (1.0 - rho_c);
    for (int h = 0; h < H; ++h) {
        const real_t *dSh = dS + (size_t)h * dd;
        real_t tr = 0.0;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dphys[1 + h] += tr;
    }
}

/* =========================================================================
 *  ARCH 4: Damped Symplectic Leapfrog + Advection-Reaction-Diffusion
 *          + Thermodynamic Helmholtz Free-Energy Slot Memory
 * ========================================================================= */

static const real_t SYMP_DT = 0.5;
static const real_t DIFF_COEFF = 0.08;
static const real_t THERMO_ENT_WEIGHT = 0.02;

static void pde_force_fwd(const real_t *q, real_t vel, real_t kappa, real_t *R, int D) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        int im = (i == 0) ? (D - 1) : (i - 1);
        real_t adv = -0.5 * vel * (q[ip] - q[im]);
        real_t dif = DIFF_COEFF * (q[ip] - 2.0 * q[i] + q[im]);
        real_t rea = kappa * (tanh(q[i]) - q[i]);
        R[i] = adv + dif + rea;
    }
}

static void pde_force_bwd(const real_t *q, real_t vel, real_t kappa,
                          const real_t *dR, real_t *dq, real_t *dvel, real_t *dkappa, int D) {
    for (int i = 0; i < D; ++i) {
        int ip = (i + 1 == D) ? 0 : (i + 1);
        int im = (i == 0) ? (D - 1) : (i - 1);
        real_t g = dR[i];
        real_t th = tanh(q[i]);
        *dvel   += g * (-0.5 * (q[ip] - q[im]));
        *dkappa += g * (th - q[i]);
        dq[ip]  += g * (-0.5 * vel + DIFF_COEFF);
        dq[im]  += g * ( 0.5 * vel + DIFF_COEFF);
        dq[i]   += g * (-2.0 * DIFF_COEFF + kappa * ((1.0 - th * th) - 1.0));
    }
}

static real_t phys_forward(const SeqLayer *layer, const real_t *restrict X,
                           real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, M = layer->M_slots;
    real_t inv_sqrt_d = 1.0 / sqrt((real_t)D);

    real_t *F      = ws->buf;
    real_t *q      = F + (size_t)L * D;
    real_t *p      = q + (size_t)(L + 1) * D;
    real_t *p_half = p + (size_t)(L + 1) * D;
    real_t *k      = p_half + (size_t)L * D;
    real_t *v      = k + (size_t)L * D;
    real_t *r      = v + (size_t)L * D;
    real_t *comb   = r + (size_t)L * D;
    real_t *gamma  = comb + (size_t)L * D;
    real_t *vel    = gamma + (size_t)L;
    real_t *kappa  = vel + (size_t)L;
    real_t *Temp   = kappa + (size_t)L;
    real_t *eta    = Temp + (size_t)L;
    real_t *w      = eta + (size_t)L;
    real_t *w_bar  = w + (size_t)L * M;
    real_t *M_mem  = w_bar + (size_t)M;

    memset(q, 0, (size_t)D * sizeof(real_t));
    memset(p, 0, (size_t)D * sizeof(real_t));
    memset(M_mem, 0, (size_t)M * D * sizeof(real_t));
    memset(w_bar, 0, (size_t)M * sizeof(real_t));

    real_t raw_p[3], raw_th[2], R0[128], R1[128], xq[128], logits[64];

    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *Ft = F + (size_t)t * D;
        matvec_fwd(layer->Wq, xt, NULL, Ft, D, D);
        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_p, 3, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_th, 2, D);

        real_t gm = sigmoid_f(raw_p[0]);
        real_t vl = 0.5 * tanh(raw_p[1]);
        real_t kp = 0.25 * sigmoid_f(raw_p[2]);
        real_t Tt = 0.2 + softplus_f(raw_th[0]);
        real_t et = sigmoid_f(raw_th[1]);
        gamma[t] = gm; vel[t] = vl; kappa[t] = kp;
        Temp[t]  = Tt; eta[t] = et;

        /* Damped Störmer-Verlet (Leapfrog) + PDE force */
        const real_t *qp = q + (size_t)t * D;
        const real_t *pp = p + (size_t)t * D;
        real_t *ph = p_half + (size_t)t * D;
        real_t *qc = q + (size_t)(t + 1) * D;
        real_t *pc = p + (size_t)(t + 1) * D;
        real_t damp = 1.0 - 0.5 * SYMP_DT * gm;

        pde_force_fwd(qp, vl, kp, R0, D);
        for (int i = 0; i < D; ++i) {
            ph[i] = damp * pp[i] + 0.5 * SYMP_DT * (Ft[i] + R0[i]);
            qc[i] = qp[i] + SYMP_DT * ph[i];
        }
        pde_force_fwd(qc, vl, kp, R1, D);
        for (int i = 0; i < D; ++i) {
            pc[i] = damp * ph[i] + 0.5 * SYMP_DT * (Ft[i] + R1[i]);
        }

        /* Helmholtz Free-Energy Slot Memory */
        for (int i = 0; i < D; ++i) xq[i] = xt[i] + qc[i];
        real_t *kt = k + (size_t)t * D;
        real_t *vt = v + (size_t)t * D;
        matvec_fwd(layer->Wk, xq, NULL, kt, D, D);
        matvec_fwd(layer->Wv, xt, NULL, vt, D, D);

        real_t max_l = -1e30;
        for (int m_i = 0; m_i < M; ++m_i) {
            const real_t *cm = layer->slot_centroids + (size_t)m_i * D;
            real_t dot = 0.0;
            for (int i = 0; i < D; ++i) dot += kt[i] * cm[i];
            real_t lg = (dot * inv_sqrt_d) / Tt;
            logits[m_i] = lg;
            if (lg > max_l) max_l = lg;
        }
        real_t sum_w = 0.0;
        real_t *wt = w + (size_t)t * M;
        for (int m_i = 0; m_i < M; ++m_i) {
            wt[m_i] = exp(logits[m_i] - max_l);
            sum_w += wt[m_i];
        }
        real_t inv_sw = 1.0 / sum_w;
        for (int m_i = 0; m_i < M; ++m_i) {
            wt[m_i] *= inv_sw;
            w_bar[m_i] += wt[m_i] / (real_t)L;
        }

        const real_t *Mp = M_mem + (size_t)t * M * D;
        real_t *Mc       = M_mem + (size_t)(t + 1) * M * D;
        real_t *rt       = r + (size_t)t * D;
        for (int i = 0; i < D; ++i) rt[i] = 0.0;

        for (int m_i = 0; m_i < M; ++m_i) {
            real_t wm = wt[m_i];
            real_t alpha_m = et * wm;
            const real_t *mprev = Mp + (size_t)m_i * D;
            real_t *mcurr       = Mc + (size_t)m_i * D;
            for (int i = 0; i < D; ++i) {
                real_t mv = (1.0 - alpha_m) * mprev[i] + alpha_m * vt[i];
                mcurr[i] = mv;
                rt[i] += wm * mv;
            }
        }

        real_t *ct = comb + (size_t)t * D;
        for (int i = 0; i < D; ++i) ct[i] = qc[i] + rt[i];
        matvec_fwd(layer->Wo, ct, NULL, Y + (size_t)t * D, D, D);
    }

    /* Helmholtz Entropy-Balance Auxiliary Loss: KL(w_bar || Uniform) */
    real_t aux_loss = 0.0;
    for (int m_i = 0; m_i < M; ++m_i) {
        if (w_bar[m_i] > 1e-12) {
            aux_loss += w_bar[m_i] * log((real_t)M * w_bar[m_i] + 1e-12);
        }
    }
    return THERMO_ENT_WEIGHT * aux_loss;
}

static void phys_backward(const SeqLayer *layer, const real_t *restrict X,
                          const real_t *restrict dY, real_t *restrict dX,
                          int L, SeqWorkspace *ws) {
    int D = layer->D, M = layer->M_slots;
    real_t inv_sqrt_d = 1.0 / sqrt((real_t)D);

    const real_t *F      = ws->buf;
    const real_t *q      = F + (size_t)L * D;
    const real_t *p      = q + (size_t)(L + 1) * D;
    const real_t *p_half = p + (size_t)(L + 1) * D;
    const real_t *k      = p_half + (size_t)L * D;
    const real_t *v      = k + (size_t)L * D;
    const real_t *r      = v + (size_t)L * D;
    const real_t *comb   = r + (size_t)L * D;
    const real_t *gamma  = comb + (size_t)L * D;
    const real_t *vel    = gamma + (size_t)L;
    const real_t *kappa  = vel + (size_t)L;
    const real_t *Temp   = kappa + (size_t)L;
    const real_t *eta    = Temp + (size_t)L;
    const real_t *w      = eta + (size_t)L;
    const real_t *w_bar  = w + (size_t)L * M;
    const real_t *M_mem  = w_bar + (size_t)M;

    real_t *dM_mem = ws->grad_buf;
    real_t *dq     = dM_mem + (size_t)M * D;
    real_t *dp     = dq + D;
    real_t *dph    = dp + D;
    real_t *dF     = dph + D;
    real_t *dcomb  = dF + D;
    real_t *dk     = dcomb + D;
    real_t *dv     = dk + D;
    real_t *dxq    = dv + D;
    real_t *dR     = dxq + D;

    memset(dM_mem, 0, (size_t)M * D * sizeof(real_t));
    memset(dq, 0, (size_t)D * sizeof(real_t));
    memset(dp, 0, (size_t)D * sizeof(real_t));

    real_t *dWo  = grad_ptr(layer, layer->Wo);
    real_t *dWf  = grad_ptr(layer, layer->Wq);
    real_t *dWk  = grad_ptr(layer, layer->Wk);
    real_t *dWv  = grad_ptr(layer, layer->Wv);
    real_t *dWp  = grad_ptr(layer, layer->W_gate1);
    real_t *dbp  = grad_ptr(layer, layer->b_gate1);
    real_t *dWth = grad_ptr(layer, layer->W_gate2);
    real_t *dbth = grad_ptr(layer, layer->b_gate2);
    real_t *dC   = grad_ptr(layer, layer->slot_centroids);

    /* Gradient of Helmholtz entropy-balance aux loss w.r.t. w_bar[m] */
    real_t dw_bar[64];
    for (int m_i = 0; m_i < M; ++m_i) {
        if (w_bar[m_i] > 1e-12) {
            real_t arg = (real_t)M * w_bar[m_i] + 1e-12;
            dw_bar[m_i] = THERMO_ENT_WEIGHT * (log(arg) + ((real_t)M * w_bar[m_i]) / arg) / (real_t)L;
        } else {
            dw_bar[m_i] = 0.0;
        }
    }

    real_t raw_p[3], raw_th[2], draw_p[3], draw_th[2], dw_t[64], xq[128];

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt      = dX + (size_t)t * D;
        const real_t *qp = q + (size_t)t * D;
        const real_t *pp = p + (size_t)t * D;
        const real_t *ph = p_half + (size_t)t * D;
        const real_t *qc = q + (size_t)(t + 1) * D;
        const real_t *kt = k + (size_t)t * D;
        const real_t *vt = v + (size_t)t * D;
        const real_t *wt = w + (size_t)t * M;
        const real_t *Mp = M_mem + (size_t)t * M * D;
        const real_t *Mc = M_mem + (size_t)(t + 1) * M * D;

        real_t gm = gamma[t], vl = vel[t], kp = kappa[t], Tt = Temp[t], et = eta[t];

        /* Recompute raw_p, raw_th cheaply for exact activation derivatives */
        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_p, 3, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_th, 2, D);

        /* 1. Y = Wo * (qc + r) */
        memset(dcomb, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, comb + (size_t)t * D, dY + (size_t)t * D, dcomb, dWo, NULL, D, D);
        for (int i = 0; i < D; ++i) dq[i] += dcomb[i]; /* from qc */

        /* 2. Backprop slot readout r = sum_m w_m * Mc[m] & Landauer update */
        memset(dv, 0, (size_t)D * sizeof(real_t));
        real_t deta = 0.0;
        for (int m_i = 0; m_i < M; ++m_i) {
            real_t wm = wt[m_i];
            real_t alpha_m = et * wm;
            const real_t *mprev = Mp + (size_t)m_i * D;
            const real_t *mcurr = Mc + (size_t)m_i * D;
            real_t *dmc         = dM_mem + (size_t)m_i * D;

            real_t dwm = dw_bar[m_i];
            real_t dalpha_m = 0.0;
            for (int i = 0; i < D; ++i) {
                dwm    += dcomb[i] * mcurr[i];
                dmc[i] += dcomb[i] * wm;
                dalpha_m += dmc[i] * (vt[i] - mprev[i]);
                dv[i]    += dmc[i] * alpha_m;
                dmc[i]   *= (1.0 - alpha_m); /* now holds dM_prev */
            }
            dwm  += dalpha_m * et;
            deta += dalpha_m * wm;
            dw_t[m_i] = dwm;
        }

        /* 3. Backprop Helmholtz softmax w = softmax((k^T c_m * inv_sqrt_d) / Tt) */
        real_t sum_wdw = 0.0;
        for (int m_i = 0; m_i < M; ++m_i) sum_wdw += wt[m_i] * dw_t[m_i];
        memset(dk, 0, (size_t)D * sizeof(real_t));
        real_t dTt = 0.0;
        for (int m_i = 0; m_i < M; ++m_i) {
            real_t dlg = wt[m_i] * (dw_t[m_i] - sum_wdw);
            const real_t *cm = layer->slot_centroids + (size_t)m_i * D;
            real_t *dcm      = dC + (size_t)m_i * D;
            real_t dot = 0.0;
            real_t sc = dlg * inv_sqrt_d / Tt;
            for (int i = 0; i < D; ++i) {
                dot    += kt[i] * cm[i];
                dk[i]  += sc * cm[i];
                dcm[i] += sc * kt[i];
            }
            dTt += dlg * (-(dot * inv_sqrt_d) / (Tt * Tt));
        }

        draw_th[0] = dTt  * sigmoid_f(raw_th[0]);
        draw_th[1] = deta * et * (1.0 - et);

        for (int i = 0; i < D; ++i) xq[i] = xt[i] + qc[i];
        memset(dxq, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wk, xq, dk, dxq, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dv, dxt, dWv, NULL, D, D);
        for (int i = 0; i < D; ++i) {
            dxt[i] += dxq[i];
            dq[i]  += dxq[i];
        }

        /* 4. Backprop Damped Störmer-Verlet (Leapfrog) */
        real_t damp = 1.0 - 0.5 * SYMP_DT * gm;
        real_t dgamma = 0.0, dvel = 0.0, dkappa = 0.0;

        /* Step 4c: pc = damp * ph + 0.5*dt*(F + R1(qc)) */
        for (int i = 0; i < D; ++i) {
            dgamma += dp[i] * (-0.5 * SYMP_DT * ph[i]);
            dph[i]  = dp[i] * damp;
            dF[i]   = dp[i] * (0.5 * SYMP_DT);
            dR[i]   = dp[i] * (0.5 * SYMP_DT);
        }
        pde_force_bwd(qc, vl, kp, dR, dq, &dvel, &dkappa, D);

        /* Step 4b: qc = qp + dt * ph */
        for (int i = 0; i < D; ++i) {
            dph[i] += dq[i] * SYMP_DT;
            /* dq now becomes dq_prev (before adding R0 grad) */
        }

        /* Step 4a: ph = damp * pp + 0.5*dt*(F + R0(qp)) */
        for (int i = 0; i < D; ++i) {
            dgamma += dph[i] * (-0.5 * SYMP_DT * pp[i]);
            dp[i]   = dph[i] * damp; /* now holds dp_prev */
            dF[i]  += dph[i] * (0.5 * SYMP_DT);
            dR[i]   = dph[i] * (0.5 * SYMP_DT);
        }
        pde_force_bwd(qp, vl, kp, dR, dq, &dvel, &dkappa, D);

        matvec_bwd(layer->Wq, xt, dF, dxt, dWf, NULL, D, D);

        real_t th_v = tanh(raw_p[1]);
        real_t sig_k = sigmoid_f(raw_p[2]);
        draw_p[0] = dgamma * gm * (1.0 - gm);
        draw_p[1] = dvel   * 0.5 * (1.0 - th_v * th_v);
        draw_p[2] = dkappa * 0.25 * sig_k * (1.0 - sig_k);

        matvec_bwd(layer->W_gate1, xt, draw_p,  dxt, dWp,  dbp,  3, D);
        matvec_bwd(layer->W_gate2, xt, draw_th, dxt, dWth, dbth, 2, D);
    }
}

/* =========================================================================
 *  ARCH 6: Unified Reflective Kalman-Householder-Laplace (KHL)
 *    - Prior-stabilized SPD precision P_t (eigenvalues strictly in (0, 1])
 *    - Log-precision w_t = exp(6 * tanh(raw_w / 6)) in (0.0025, 403.4)
 *    - Landauer regime gate beta_t = 2 * sigmoid(raw_beta) in (0, 2)
 *    - Transition eigenvalues provably bounded in (-1, +1] for all t
 *    - Parallel multi-scale Selective Laplace complex-pole bank
 * ========================================================================= */

static real_t khl_forward(const SeqLayer *layer, const real_t *restrict X,
                          real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    real_t *c        = ws->buf;
    real_t *m        = c + (size_t)(L + 1) * D;
    real_t *q0       = m + (size_t)L * D;
    real_t *k0       = q0 + (size_t)L * D;
    real_t *q_tilde  = k0 + (size_t)L * D;
    real_t *k_tilde  = q_tilde + (size_t)L * D;
    real_t *q        = k_tilde + (size_t)L * D;
    real_t *k        = q + (size_t)L * D;
    real_t *v        = k + (size_t)L * D;
    real_t *u_vec    = v + (size_t)L * D;
    real_t *p_vec    = u_vec + (size_t)L * D;
    real_t *o_khl    = p_vec + (size_t)L * D;
    real_t *o_tot    = o_khl + (size_t)L * D;
    real_t *q_invn   = o_tot + (size_t)L * D;
    real_t *k_invn   = q_invn + (size_t)L * H;
    real_t *lam      = k_invn + (size_t)L * H;
    real_t *raw_w_sv = lam + (size_t)L * H;
    real_t *w_gate   = raw_w_sv + (size_t)L * H;
    real_t *beta     = w_gate + (size_t)L * H;
    real_t *eta_sc   = beta + (size_t)L * H;
    real_t *s_den    = eta_sc + (size_t)L * H;
    real_t *S        = s_den + (size_t)L * H;
    real_t *P        = S + (size_t)(L + 1) * H * dd;
    real_t *Ptilde   = P + (size_t)(L + 1) * H * dd;
    real_t *lap_re   = Ptilde + (size_t)L * H * dd;
    real_t *lap_im   = lap_re + (size_t)(L + 1) * C;

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(real_t));
    memset(S, 0, (size_t)H * dd * sizeof(real_t));
    memset(P, 0, (size_t)H * dd * sizeof(real_t));
    memset(lap_re, 0, (size_t)C * sizeof(real_t));
    memset(lap_im, 0, (size_t)C * sizeof(real_t));

    for (int h = 0; h < H; ++h) {
        real_t s0 = layer->phys_scalars[1 + h];
        real_t *Sh = S + (size_t)h * dd;
        real_t *Ph = P + (size_t)h * dd;
        for (int i = 0; i < d; ++i) {
            Sh[i * d + i] = s0;
            Ph[i * d + i] = 1.0;
        }
    }

    real_t raw_l[16], raw_w[16], raw_b[16];
    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        const real_t *cp = c + (size_t)t * D;
        real_t *cc = c + (size_t)(t + 1) * D;
        real_t *mt = m + (size_t)t * D;

        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0 - rho_c) * xt[i];
        matvec_fwd(layer->Wk_bind_a, cp, NULL, mt, D, D);
        for (int i = 0; i < D; ++i) mt[i] = tanh(mt[i]);

        matvec_fwd(layer->Wq, xt, NULL, q0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wk, xt, NULL, k0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wv, xt, NULL, v  + (size_t)t * D, D, D);

        bind_and_norm_fwd(q0 + (size_t)t * D, mt, q_tilde + (size_t)t * D,
                          q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_and_norm_fwd(k0 + (size_t)t * D, mt, k_tilde + (size_t)t * D,
                          k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);

        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_l, H, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_w, H, D);
        matvec_fwd(layer->W_gate3, xt, layer->b_gate3, raw_b, H, D);

        /* Parallel Selective-Pole Laplace Context */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            real_t r = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t a_re = r * cos(lap_w[ci]);
            real_t a_im = r * sin(lap_w[ci]);
            real_t b_sc = 1.0 - r;
            lre_c[ci] = a_re * lre_p[ci] - a_im * lim_p[ci] + b_sc * xt[2 * ci];
            lim_c[ci] = a_im * lre_p[ci] + a_re * lim_p[ci] + b_sc * xt[2 * ci + 1];
        }

        /* Reflective Kalman-Householder Update per head */
        for (int h = 0; h < H; ++h) {
            real_t lt = sigmoid_f(raw_l[h]);
            real_t wt = exp(6.0 * tanh(raw_w[h] / 6.0));
            real_t bt = 2.0 * sigmoid_f(raw_b[h]);
            lam[(size_t)t * H + h]      = lt;
            raw_w_sv[(size_t)t * H + h] = raw_w[h];
            w_gate[(size_t)t * H + h]   = wt;
            beta[(size_t)t * H + h]     = bt;

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Pc       = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            real_t *Pt       = Ptilde + (size_t)t * H * dd + (size_t)h * dd;

            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            real_t *ut       = u_vec + (size_t)t * D + h * d;
            real_t *pt       = p_vec + (size_t)t * D + h * d;
            real_t *ok       = o_khl + (size_t)t * D + h * d;

            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    Pt[i * d + j] = lt * Pp[i * d + j] + (i == j ? (1.0 - lt) : 0.0);
                }
            }
            real_t alpha = 0.0;
            for (int i = 0; i < d; ++i) {
                const real_t *pt_row = Pt + i * d;
                const real_t *sp_row = Sp + i * d;
                real_t ua = 0.0, pa = 0.0;
                for (int j = 0; j < d; ++j) {
                    ua += pt_row[j] * kt[j];
                    pa += sp_row[j] * kt[j];
                }
                ut[i] = ua;
                pt[i] = pa;
                alpha += kt[i] * ua;
            }
            real_t sd = 1.0 + wt * alpha;
            real_t et = wt / sd;
            real_t gm = bt * et; /* reflective Kalman gain scalar */
            s_den[(size_t)t * H + h]  = sd;
            eta_sc[(size_t)t * H + h] = et;

            for (int i = 0; i < d; ++i) {
                real_t ei   = vt[i] - pt[i];
                real_t e_gm = ei * gm;
                real_t u_et = ut[i] * et;
                const real_t *sp_row = Sp + i * d;
                const real_t *pt_row = Pt + i * d;
                real_t *sc_row = Sc + i * d;
                real_t *pc_row = Pc + i * d;
                real_t o_acc = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t sv = sp_row[j] + e_gm * ut[j];
                    sc_row[j] = sv;
                    pc_row[j] = pt_row[j] - u_et * ut[j];
                    o_acc += sv * qt[j];
                }
                ok[i] = o_acc;
            }
        }

        real_t *ot = o_tot + (size_t)t * D;
        const real_t *ok = o_khl + (size_t)t * D;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = ok[2 * ci]     + lap_mix[ci] * lre_c[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * lim_c[ci];
        }
        matvec_fwd(layer->Wo, ot, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void khl_backward(const SeqLayer *layer, const real_t *restrict X,
                         const real_t *restrict dY, real_t *restrict dX,
                         int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    const real_t *c        = ws->buf;
    const real_t *m        = c + (size_t)(L + 1) * D;
    const real_t *q0       = m + (size_t)L * D;
    const real_t *k0       = q0 + (size_t)L * D;
    const real_t *q_tilde  = k0 + (size_t)L * D;
    const real_t *k_tilde  = q_tilde + (size_t)L * D;
    const real_t *q        = k_tilde + (size_t)L * D;
    const real_t *k        = q + (size_t)L * D;
    const real_t *v        = k + (size_t)L * D;
    const real_t *u_vec    = v + (size_t)L * D;
    const real_t *p_vec    = u_vec + (size_t)L * D;
    const real_t *o_khl    = p_vec + (size_t)L * D;
    const real_t *o_tot    = o_khl + (size_t)L * D;
    const real_t *q_invn   = o_tot + (size_t)L * D;
    const real_t *k_invn   = q_invn + (size_t)L * H;
    const real_t *lam      = k_invn + (size_t)L * H;
    const real_t *raw_w_sv = lam + (size_t)L * H;
    const real_t *w_gate   = raw_w_sv + (size_t)L * H;
    const real_t *beta     = w_gate + (size_t)L * H;
    const real_t *eta_sc   = beta + (size_t)L * H;
    const real_t *s_den    = eta_sc + (size_t)L * H;
    const real_t *S        = s_den + (size_t)L * H;
    const real_t *P        = S + (size_t)(L + 1) * H * dd;
    const real_t *Ptilde   = P + (size_t)(L + 1) * H * dd;
    const real_t *lap_re   = Ptilde + (size_t)L * H * dd;
    const real_t *lap_im   = lap_re + (size_t)(L + 1) * C;

    real_t *dS     = ws->grad_buf;
    real_t *dP     = dS + (size_t)H * dd;
    real_t *dPt    = dP + (size_t)H * dd;
    real_t *dc     = dPt + (size_t)dd;
    real_t *do_t   = dc + D;
    real_t *dq     = do_t + D;
    real_t *dk     = dq + D;
    real_t *dv     = dk + D;
    real_t *dq0    = dv + D;
    real_t *dk0    = dq0 + D;
    real_t *dm     = dk0 + D;
    real_t *dm_r   = dm + D;
    real_t *dl_re  = dm_r + D;
    real_t *dl_im  = dl_re + C;

    memset(dS, 0, (size_t)H * dd * sizeof(real_t));
    memset(dP, 0, (size_t)H * dd * sizeof(real_t));
    memset(dc, 0, (size_t)D * sizeof(real_t));
    memset(dl_re, 0, (size_t)2 * C * sizeof(real_t));

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    real_t drho_c = 0.0;
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    real_t *dWo  = grad_ptr(layer, layer->Wo);
    real_t *dWq  = grad_ptr(layer, layer->Wq);
    real_t *dWk  = grad_ptr(layer, layer->Wk);
    real_t *dWv  = grad_ptr(layer, layer->Wv);
    real_t *dWb  = grad_ptr(layer, layer->Wk_bind_a);
    real_t *dWlm = grad_ptr(layer, layer->W_gate1);
    real_t *dblm = grad_ptr(layer, layer->b_gate1);
    real_t *dWwg = grad_ptr(layer, layer->W_gate2);
    real_t *dbwg = grad_ptr(layer, layer->b_gate2);
    real_t *dWbt = grad_ptr(layer, layer->W_gate3);
    real_t *dbbt = grad_ptr(layer, layer->b_gate3);
    real_t *dphys = grad_ptr(layer, layer->phys_scalars);
    real_t *dlap_a = dphys + 1 + H;
    real_t *dlap_w = dlap_a + C;
    real_t *dlap_m = dlap_w + C;

    real_t draw_l[16], draw_w[16], draw_b[16], de_v[64], dg_v[64], du_v[64], e_v[64];

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt = dX + (size_t)t * D;

        memset(do_t, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, o_tot + (size_t)t * D, dY + (size_t)t * D, do_t, dWo, NULL, D, D);

        /* Backprop Laplace branch */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        const real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        const real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            dlap_m[ci] += do_t[2 * ci] * lre_c[ci] + do_t[2 * ci + 1] * lim_c[ci];
            real_t dhr = dl_re[ci] + do_t[2 * ci] * lap_mix[ci];
            real_t dhi = dl_im[ci] + do_t[2 * ci + 1] * lap_mix[ci];

            real_t r  = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t co = cos(lap_w[ci]);
            real_t si = sin(lap_w[ci]);
            real_t a_re = r * co;
            real_t a_im = r * si;
            real_t b_sc = 1.0 - r;

            dxt[2 * ci]     += dhr * b_sc;
            dxt[2 * ci + 1] += dhi * b_sc;

            real_t da_re = dhr * lre_p[ci] + dhi * lim_p[ci];
            real_t da_im = -dhr * lim_p[ci] + dhi * lre_p[ci];
            real_t dr = da_re * co + da_im * si - (dhr * xt[2 * ci] + dhi * xt[2 * ci + 1]);
            dlap_a[ci] += dr * (-r) * sigmoid_f(lap_a_raw[ci]);
            dlap_w[ci] += da_re * (-r * si) + da_im * (r * co);

            dl_re[ci] = a_re * dhr + a_im * dhi;
            dl_im[ci] = -a_im * dhr + a_re * dhi;
        }

        /* Backprop Reflective Kalman-Householder per head */
        for (int h = 0; h < H; ++h) {
            real_t lt = lam[(size_t)t * H + h];
            real_t rw = raw_w_sv[(size_t)t * H + h];
            real_t wt = w_gate[(size_t)t * H + h];
            real_t bt = beta[(size_t)t * H + h];
            real_t et = eta_sc[(size_t)t * H + h];
            real_t sd = s_den[(size_t)t * H + h];
            real_t gm = bt * et;

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;

            real_t *dSh = dS + (size_t)h * dd;
            real_t *dPh = dP + (size_t)h * dd;

            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            const real_t *ut = u_vec + (size_t)t * D + h * d;
            const real_t *pt = p_vec + (size_t)t * D + h * d;
            const real_t *ot_g = do_t + h * d;

            real_t *dqt = dq + h * d;
            real_t *dkt = dk + h * d;
            real_t *dvt = dv + h * d;

            /* 1. o_khl = Sc * q */
            for (int j = 0; j < d; ++j) dqt[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t gi = ot_g[i];
                const real_t *sc_row = Sc + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dqt[j]    += sc_row[j] * gi;
                    ds_row[j] += gi * qt[j];
                }
            }

            /* 2. S_curr = S_prev + e * (gm * u)^T */
            for (int j = 0; j < d; ++j) dg_v[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                e_v[i] = vt[i] - pt[i];
                const real_t *ds_row = dSh + i * d;
                real_t de = 0.0;
                for (int j = 0; j < d; ++j) {
                    de      += ds_row[j] * (gm * ut[j]);
                    dg_v[j] += ds_row[j] * e_v[i];
                }
                de_v[i] = de;
                dvt[i]  = de;
            }

            for (int j = 0; j < d; ++j) dkt[j] = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t dpi = -de_v[i];
                const real_t *sp_row = Sp + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]    += sp_row[j] * dpi;
                    ds_row[j] += dpi * kt[j];
                }
            }

            /* 3. gm = bt * et and P_curr = P_tilde - et * u * u^T */
            real_t dgm = 0.0;
            real_t deta_P = 0.0;
            for (int i = 0; i < d; ++i) {
                dgm += dg_v[i] * ut[i];
                real_t dp_u = 0.0, dpt_u = 0.0;
                for (int j = 0; j < d; ++j) {
                    dp_u  += dPh[i * d + j] * ut[j];
                    dpt_u += dPh[j * d + i] * ut[j];
                }
                deta_P -= ut[i] * dp_u;
                du_v[i] = gm * dg_v[i] - et * (dp_u + dpt_u);
            }
            real_t dbeta = dgm * et;
            real_t deta  = dgm * bt + deta_P;

            /* 4. eta = w / (1 + w * alpha), w = exp(6 * tanh(rw / 6)), beta = 2 * sig(rb) */
            real_t dw     = deta / (sd * sd);
            real_t dalpha = -deta * et * et;
            real_t th_w   = tanh(rw / 6.0);
            draw_w[h]     = dw * wt * (1.0 - th_w * th_w);
            draw_b[h]     = dbeta * bt * (1.0 - 0.5 * bt);

            for (int i = 0; i < d; ++i) {
                dkt[i]  += dalpha * ut[i];
                du_v[i] += dalpha * kt[i];
            }

            /* 5. u = P_tilde * k */
            for (int i = 0; i < d; ++i) {
                real_t dui = du_v[i];
                const real_t *pt_row = Pt + i * d;
                const real_t *dp_row = dPh + i * d;
                real_t *dpt_row = dPt + i * d;
                for (int j = 0; j < d; ++j) {
                    dpt_row[j] = dp_row[j] + dui * kt[j];
                    dkt[j]    += pt_row[j] * dui;
                }
            }

            /* 6. P_tilde = lam * P_prev + (1 - lam) * I */
            real_t dlam = 0.0;
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    real_t v_dpt = dPt[i * d + j];
                    dlam += v_dpt * (Pp[i * d + j] - (i == j ? 1.0 : 0.0));
                    dPh[i * d + j] = lt * v_dpt;
                }
            }
            draw_l[h] = dlam * lt * (1.0 - lt);
        }

        /* Backprop through bilinear binding & norm */
        memset(dm, 0, (size_t)D * sizeof(real_t));
        bind_and_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                          q_invn + (size_t)t * H, dq, dq0, dm, D, H, d);
        bind_and_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                          k_invn + (size_t)t * H, dk, dk0, dm, D, H, d);

        matvec_bwd(layer->Wq, xt, dq0, dxt, dWq, NULL, D, D);
        matvec_bwd(layer->Wk, xt, dk0, dxt, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dv,  dxt, dWv, NULL, D, D);
        matvec_bwd(layer->W_gate1, xt, draw_l, dxt, dWlm, dblm, H, D);
        matvec_bwd(layer->W_gate2, xt, draw_w, dxt, dWwg, dbwg, H, D);
        matvec_bwd(layer->W_gate3, xt, draw_b, dxt, dWbt, dbbt, H, D);

        const real_t *cp = c + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            real_t dci = dc[i];
            drho_c += dci * (cp[i] - xt[i]);
            dxt[i] += dci * (1.0 - rho_c);
            dc[i]   = dci * rho_c;
        }
        const real_t *mt = m + (size_t)t * D;
        for (int i = 0; i < D; ++i) dm_r[i] = dm[i] * (1.0 - mt[i] * mt[i]);
        matvec_bwd(layer->Wk_bind_a, cp, dm_r, dc, dWb, NULL, D, D);
    }

    dphys[0] += drho_c * rho_c * (1.0 - rho_c);
    for (int h = 0; h < H; ++h) {
        const real_t *dSh = dS + (size_t)h * dd;
        real_t tr = 0.0;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dphys[1 + h] += tr;
    }
}

/* =========================================================================
 *  ARCH 8: KHL-v2 (Congruence-Consistent Kalman-Householder-Laplace)
 *    Substep A: Prior-stabilized Kalman/RLS write with selective S decay gamma_t
 *      P_tilde = lam * P_prev + (1 - lam) * I
 *      u = P_tilde * k,  s = 1 + w * (k^T u),  eta = w / s
 *      S_mid = gam * S_prev + (v - gam * S_prev * k) * (eta * u)^T
 *      P_mid = P_tilde - eta * u * u^T
 *    Substep B: Exact O(d^2) Householder Congruence on BOTH S and P (H = I - tau * k k^T):
 *      S_curr = S_mid * H = S_mid - tau * (S_mid * k) * k^T
 *      P_curr = H * P_mid * H^T = P_mid - tau * (z k^T + k z^T) + tau^2 * (k^T z) * k k^T
 *        where z = P_mid * k
 *    Guarantees:
 *      - Swapping memory keys swaps the Kalman confidence ellipsoid P in lockstep!
 *      - Selective decay gam_t allows forgetting stale n-grams on natural language!
 *      - Zero matrix inversions, strictly O(d^2) per step, provably PSD P_t!
 * ========================================================================= */

static real_t khl_v2_forward(const SeqLayer *layer, const real_t *restrict X,
                             real_t *restrict Y, int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    real_t *c       = ws->buf;
    real_t *m       = c + (size_t)(L + 1) * D;
    real_t *q0      = m + (size_t)L * D;
    real_t *k0      = q0 + (size_t)L * D;
    real_t *q_tilde = k0 + (size_t)L * D;
    real_t *k_tilde = q_tilde + (size_t)L * D;
    real_t *q       = k_tilde + (size_t)L * D;
    real_t *k       = q + (size_t)L * D;
    real_t *v       = k + (size_t)L * D;
    real_t *u_vec   = v + (size_t)L * D;
    real_t *p_vec   = u_vec + (size_t)L * D;
    real_t *qS_vec  = p_vec + (size_t)L * D;
    real_t *z_vec   = qS_vec + (size_t)L * D;
    real_t *o_khl   = z_vec + (size_t)L * D;
    real_t *o_tot   = o_khl + (size_t)L * D;
    real_t *q_invn  = o_tot + (size_t)L * D;
    real_t *k_invn  = q_invn + (size_t)L * H;
    real_t *lam     = k_invn + (size_t)L * H;
    real_t *w_gate  = lam + (size_t)L * H;
    real_t *gam     = w_gate + (size_t)L * H;
    real_t *tau     = gam + (size_t)L * H;
    real_t *eta_sc  = tau + (size_t)L * H;
    real_t *s_den   = eta_sc + (size_t)L * H;
    real_t *zeta_sv = s_den + (size_t)L * H;
    real_t *S       = zeta_sv + (size_t)L * H;
    real_t *S_mid   = S + (size_t)(L + 1) * H * dd;
    real_t *P       = S_mid + (size_t)L * H * dd;
    real_t *Ptilde  = P + (size_t)(L + 1) * H * dd;
    real_t *P_mid   = Ptilde + (size_t)L * H * dd;
    real_t *lap_re  = P_mid + (size_t)L * H * dd;
    real_t *lap_im  = lap_re + (size_t)(L + 1) * C;

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    memset(c, 0, (size_t)D * sizeof(real_t));
    memset(S, 0, (size_t)H * dd * sizeof(real_t));
    memset(P, 0, (size_t)H * dd * sizeof(real_t));
    memset(lap_re, 0, (size_t)C * sizeof(real_t));
    memset(lap_im, 0, (size_t)C * sizeof(real_t));

    for (int h = 0; h < H; ++h) {
        real_t s0 = layer->phys_scalars[1 + h];
        real_t *Sh = S + (size_t)h * dd;
        real_t *Ph = P + (size_t)h * dd;
        for (int i = 0; i < d; ++i) {
            Sh[i * d + i] = s0;
            Ph[i * d + i] = 1.0;
        }
    }

    real_t raw_l[16], raw_w[16], raw_g[16], raw_t[16];
    for (int t = 0; t < L; ++t) {
        const real_t *xt = X + (size_t)t * D;
        const real_t *cp = c + (size_t)t * D;
        real_t *cc = c + (size_t)(t + 1) * D;
        real_t *mt = m + (size_t)t * D;

        for (int i = 0; i < D; ++i) cc[i] = rho_c * cp[i] + (1.0 - rho_c) * xt[i];
        matvec_fwd(layer->Wk_bind_a, cp, NULL, mt, D, D);
        for (int i = 0; i < D; ++i) mt[i] = tanh(mt[i]);

        matvec_fwd(layer->Wq, xt, NULL, q0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wk, xt, NULL, k0 + (size_t)t * D, D, D);
        matvec_fwd(layer->Wv, xt, NULL, v  + (size_t)t * D, D, D);

        bind_and_norm_fwd(q0 + (size_t)t * D, mt, q_tilde + (size_t)t * D,
                          q + (size_t)t * D, q_invn + (size_t)t * H, D, H, d);
        bind_and_norm_fwd(k0 + (size_t)t * D, mt, k_tilde + (size_t)t * D,
                          k + (size_t)t * D, k_invn + (size_t)t * H, D, H, d);

        matvec_fwd(layer->W_gate1, xt, layer->b_gate1, raw_l, H, D);
        matvec_fwd(layer->W_gate2, xt, layer->b_gate2, raw_w, H, D);
        matvec_fwd(layer->W_gate3, xt, layer->b_gate3, raw_g, H, D);
        matvec_fwd(layer->W_gate4, xt, layer->b_gate4, raw_t, H, D);

        /* Parallel Selective-Pole Laplace Context */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            real_t r = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t a_re = r * cos(lap_w[ci]);
            real_t a_im = r * sin(lap_w[ci]);
            real_t b_sc = 1.0 - r;
            lre_c[ci] = a_re * lre_p[ci] - a_im * lim_p[ci] + b_sc * xt[2 * ci];
            lim_c[ci] = a_im * lre_p[ci] + a_re * lim_p[ci] + b_sc * xt[2 * ci + 1];
        }

        for (int h = 0; h < H; ++h) {
            real_t lt = sigmoid_f(raw_l[h]);
            real_t wt = sigmoid_f(raw_w[h]);
            real_t gt = sigmoid_f(raw_g[h]);
            real_t tt = 2.0 * sigmoid_f(raw_t[h]);
            lam[(size_t)t * H + h]    = lt;
            w_gate[(size_t)t * H + h] = wt;
            gam[(size_t)t * H + h]    = gt;
            tau[(size_t)t * H + h]    = tt;

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Sm       = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Sc       = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Pt       = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Pm       = P_mid + (size_t)t * H * dd + (size_t)h * dd;
            real_t *Pc       = P + (size_t)(t + 1) * H * dd + (size_t)h * dd;

            const real_t *kt = k + (size_t)t * D + h * d;
            const real_t *qt = q + (size_t)t * D + h * d;
            const real_t *vt = v + (size_t)t * D + h * d;
            real_t *ut       = u_vec + (size_t)t * D + h * d;
            real_t *pt       = p_vec + (size_t)t * D + h * d;
            real_t *qst      = qS_vec + (size_t)t * D + h * d;
            real_t *zt       = z_vec + (size_t)t * D + h * d;
            real_t *ok       = o_khl + (size_t)t * D + h * d;

            /* Substep A: Kalman Write with selective S decay gam_t */
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    Pt[i * d + j] = lt * Pp[i * d + j] + (i == j ? (1.0 - lt) : 0.0);
                }
            }
            real_t alpha = 0.0;
            for (int i = 0; i < d; ++i) {
                const real_t *pt_row = Pt + i * d;
                const real_t *sp_row = Sp + i * d;
                real_t ua = 0.0, pa = 0.0;
                for (int j = 0; j < d; ++j) {
                    ua += pt_row[j] * kt[j];
                    pa += sp_row[j] * kt[j];
                }
                ut[i] = ua;
                pt[i] = pa;
                alpha += kt[i] * ua;
            }
            real_t sd = 1.0 + wt * alpha;
            real_t et = wt / sd;
            s_den[(size_t)t * H + h]  = sd;
            eta_sc[(size_t)t * H + h] = et;

            for (int i = 0; i < d; ++i) {
                real_t ei = vt[i] - gt * pt[i];
                real_t e_et = ei * et;
                real_t u_et = ut[i] * et;
                const real_t *sp_row = Sp + i * d;
                const real_t *pt_row = Pt + i * d;
                real_t *sm_row = Sm + i * d;
                real_t *pm_row = Pm + i * d;
                real_t qsa = 0.0, za = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t smv = gt * sp_row[j] + e_et * ut[j];
                    real_t pmv = pt_row[j] - u_et * ut[j];
                    sm_row[j] = smv;
                    pm_row[j] = pmv;
                    qsa += smv * kt[j];
                    za  += pmv * kt[j];
                }
                qst[i] = qsa;
                zt[i]  = za;
            }

            /* Substep B: Exact O(d^2) Householder Congruence H = I - tau * k k^T on BOTH S and P */
            real_t zeta = 0.0;
            for (int i = 0; i < d; ++i) zeta += kt[i] * zt[i];
            zeta_sv[(size_t)t * H + h] = zeta;
            real_t t2_zeta = tt * tt * zeta;

            for (int i = 0; i < d; ++i) {
                const real_t *sm_row = Sm + i * d;
                const real_t *pm_row = Pm + i * d;
                real_t *sc_row = Sc + i * d;
                real_t *pc_row = Pc + i * d;
                real_t o_acc = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t scv = sm_row[j] - tt * qst[i] * kt[j];
                    real_t pcv = pm_row[j] - tt * (zt[i] * kt[j] + kt[i] * zt[j])
                                           + t2_zeta * kt[i] * kt[j];
                    sc_row[j] = scv;
                    pc_row[j] = pcv;
                    o_acc += scv * qt[j];
                }
                ok[i] = o_acc;
            }
        }

        real_t *ot = o_tot + (size_t)t * D;
        const real_t *ok = o_khl + (size_t)t * D;
        for (int ci = 0; ci < C; ++ci) {
            ot[2 * ci]     = ok[2 * ci]     + lap_mix[ci] * lre_c[ci];
            ot[2 * ci + 1] = ok[2 * ci + 1] + lap_mix[ci] * lim_c[ci];
        }
        matvec_fwd(layer->Wo, ot, NULL, Y + (size_t)t * D, D, D);
    }
    return 0.0;
}

static void khl_v2_backward(const SeqLayer *layer, const real_t *restrict X,
                            const real_t *restrict dY, real_t *restrict dX,
                            int L, SeqWorkspace *ws) {
    int D = layer->D, H = layer->H, d = layer->d_head, C = D / 2;
    int dd = d * d;

    const real_t *c       = ws->buf;
    const real_t *m       = c + (size_t)(L + 1) * D;
    const real_t *q0      = m + (size_t)L * D;
    const real_t *k0      = q0 + (size_t)L * D;
    const real_t *q_tilde = k0 + (size_t)L * D;
    const real_t *k_tilde = q_tilde + (size_t)L * D;
    const real_t *q       = k_tilde + (size_t)L * D;
    const real_t *k       = q + (size_t)L * D;
    const real_t *v       = k + (size_t)L * D;
    const real_t *u_vec   = v + (size_t)L * D;
    const real_t *p_vec   = u_vec + (size_t)L * D;
    const real_t *qS_vec  = p_vec + (size_t)L * D;
    const real_t *z_vec   = qS_vec + (size_t)L * D;
    const real_t *o_khl   = z_vec + (size_t)L * D;
    const real_t *o_tot   = o_khl + (size_t)L * D;
    const real_t *q_invn  = o_tot + (size_t)L * D;
    const real_t *k_invn  = q_invn + (size_t)L * H;
    const real_t *lam     = k_invn + (size_t)L * H;
    const real_t *w_gate  = lam + (size_t)L * H;
    const real_t *gam     = w_gate + (size_t)L * H;
    const real_t *tau     = gam + (size_t)L * H;
    const real_t *eta_sc  = tau + (size_t)L * H;
    const real_t *s_den   = eta_sc + (size_t)L * H;
    const real_t *zeta_sv = s_den + (size_t)L * H;
    const real_t *S       = zeta_sv + (size_t)L * H;
    const real_t *S_mid   = S + (size_t)(L + 1) * H * dd;
    const real_t *P       = S_mid + (size_t)L * H * dd;
    const real_t *Ptilde  = P + (size_t)(L + 1) * H * dd;
    const real_t *P_mid   = Ptilde + (size_t)L * H * dd;
    const real_t *lap_re  = P_mid + (size_t)L * H * dd;
    const real_t *lap_im  = lap_re + (size_t)(L + 1) * C;

    real_t *dS     = ws->grad_buf;
    real_t *dP     = dS + (size_t)H * dd;
    real_t *dPt    = dP + (size_t)H * dd;
    real_t *dSm    = dPt + (size_t)dd;
    real_t *dPm    = dSm + (size_t)dd;
    real_t *dc     = dPm + (size_t)dd;
    real_t *do_t   = dc + D;
    real_t *dq     = do_t + D;
    real_t *dk     = dq + D;
    real_t *dv     = dk + D;
    real_t *dq0    = dv + D;
    real_t *dk0    = dq0 + D;
    real_t *dm     = dk0 + D;
    real_t *dm_r   = dm + D;
    real_t *dl_re  = dm_r + D;
    real_t *dl_im  = dl_re + C;

    memset(dS, 0, (size_t)H * dd * sizeof(real_t));
    memset(dP, 0, (size_t)H * dd * sizeof(real_t));
    memset(dc, 0, (size_t)D * sizeof(real_t));
    memset(dl_re, 0, (size_t)2 * C * sizeof(real_t));

    real_t rho_c = sigmoid_f(layer->phys_scalars[0]);
    real_t drho_c = 0.0;
    const real_t *lap_a_raw = layer->phys_scalars + 1 + H;
    const real_t *lap_w     = lap_a_raw + C;
    const real_t *lap_mix   = lap_w + C;

    real_t *dWo  = grad_ptr(layer, layer->Wo);
    real_t *dWq  = grad_ptr(layer, layer->Wq);
    real_t *dWk  = grad_ptr(layer, layer->Wk);
    real_t *dWv  = grad_ptr(layer, layer->Wv);
    real_t *dWb  = grad_ptr(layer, layer->Wk_bind_a);
    real_t *dWlm = grad_ptr(layer, layer->W_gate1);
    real_t *dblm = grad_ptr(layer, layer->b_gate1);
    real_t *dWwg = grad_ptr(layer, layer->W_gate2);
    real_t *dbwg = grad_ptr(layer, layer->b_gate2);
    real_t *dWgm = grad_ptr(layer, layer->W_gate3);
    real_t *dbgm = grad_ptr(layer, layer->b_gate3);
    real_t *dWtu = grad_ptr(layer, layer->W_gate4);
    real_t *dbtu = grad_ptr(layer, layer->b_gate4);
    real_t *dphys = grad_ptr(layer, layer->phys_scalars);
    real_t *dlap_a = dphys + 1 + H;
    real_t *dlap_w = dlap_a + C;
    real_t *dlap_m = dlap_w + C;

    real_t draw_l[16], draw_w[16], draw_g[16], draw_t[16];
    real_t de_v[64], dg_v[64], du_v[64], e_v[64], ak_v[64], az_v[64], dz_v[64], dqS_v[64];

    for (int t = L - 1; t >= 0; --t) {
        const real_t *xt = X + (size_t)t * D;
        real_t *dxt = dX + (size_t)t * D;

        memset(do_t, 0, (size_t)D * sizeof(real_t));
        matvec_bwd(layer->Wo, o_tot + (size_t)t * D, dY + (size_t)t * D, do_t, dWo, NULL, D, D);

        /* Backprop Laplace branch */
        const real_t *lre_p = lap_re + (size_t)t * C;
        const real_t *lim_p = lap_im + (size_t)t * C;
        const real_t *lre_c = lap_re + (size_t)(t + 1) * C;
        const real_t *lim_c = lap_im + (size_t)(t + 1) * C;
        for (int ci = 0; ci < C; ++ci) {
            dlap_m[ci] += do_t[2 * ci] * lre_c[ci] + do_t[2 * ci + 1] * lim_c[ci];
            real_t dhr = dl_re[ci] + do_t[2 * ci] * lap_mix[ci];
            real_t dhi = dl_im[ci] + do_t[2 * ci + 1] * lap_mix[ci];

            real_t r  = exp(-(softplus_f(lap_a_raw[ci]) + 1e-4));
            real_t co = cos(lap_w[ci]);
            real_t si = sin(lap_w[ci]);
            real_t a_re = r * co;
            real_t a_im = r * si;
            real_t b_sc = 1.0 - r;

            dxt[2 * ci]     += dhr * b_sc;
            dxt[2 * ci + 1] += dhi * b_sc;

            real_t da_re = dhr * lre_p[ci] + dhi * lim_p[ci];
            real_t da_im = -dhr * lim_p[ci] + dhi * lre_p[ci];
            real_t dr = da_re * co + da_im * si - (dhr * xt[2 * ci] + dhi * xt[2 * ci + 1]);
            dlap_a[ci] += dr * (-r) * sigmoid_f(lap_a_raw[ci]);
            dlap_w[ci] += da_re * (-r * si) + da_im * (r * co);

            dl_re[ci] = a_re * dhr + a_im * dhi;
            dl_im[ci] = -a_im * dhr + a_re * dhi;
        }

        /* Backprop KHL-v2 per head */
        for (int h = 0; h < H; ++h) {
            real_t lt   = lam[(size_t)t * H + h];
            real_t wt   = w_gate[(size_t)t * H + h];
            real_t gt   = gam[(size_t)t * H + h];
            real_t tt   = tau[(size_t)t * H + h];
            real_t et   = eta_sc[(size_t)t * H + h];
            real_t sd   = s_den[(size_t)t * H + h];
            real_t zeta = zeta_sv[(size_t)t * H + h];

            const real_t *Sp = S + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Sm = S_mid + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Sc = S + (size_t)(t + 1) * H * dd + (size_t)h * dd;
            const real_t *Pp = P + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Pt = Ptilde + (size_t)t * H * dd + (size_t)h * dd;
            const real_t *Pm = P_mid + (size_t)t * H * dd + (size_t)h * dd;

            real_t *dSh = dS + (size_t)h * dd;
            real_t *dPh = dP + (size_t)h * dd;

            const real_t *kt  = k + (size_t)t * D + h * d;
            const real_t *qt  = q + (size_t)t * D + h * d;
            const real_t *vt  = v + (size_t)t * D + h * d;
            const real_t *ut  = u_vec + (size_t)t * D + h * d;
            const real_t *pt  = p_vec + (size_t)t * D + h * d;
            const real_t *qst = qS_vec + (size_t)t * D + h * d;
            const real_t *zt  = z_vec + (size_t)t * D + h * d;
            const real_t *ot_g = do_t + h * d;

            real_t *dqt = dq + h * d;
            real_t *dkt = dk + h * d;
            real_t *dvt = dv + h * d;

            /* 1. Readout o_khl = Sc * q */
            for (int j = 0; j < d; ++j) { dqt[j] = 0.0; dkt[j] = 0.0; }
            for (int i = 0; i < d; ++i) {
                real_t gi = ot_g[i];
                const real_t *sc_row = Sc + i * d;
                real_t *ds_row = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    dqt[j]    += sc_row[j] * gi;
                    ds_row[j] += gi * qt[j];
                }
            }

            /* 2. Backprop Substep B (Householder Congruence on S_mid and P_mid) */
            /* 2a. S_curr = S_mid - tau * qS * k^T, qS = S_mid * k */
            real_t dtau = 0.0;
            for (int i = 0; i < d; ++i) {
                const real_t *ds_row = dSh + i * d;
                real_t rs = 0.0;
                for (int j = 0; j < d; ++j) rs += ds_row[j] * kt[j];
                dtau    -= qst[i] * rs;
                dqS_v[i] = -tt * rs;
            }
            for (int i = 0; i < d; ++i) {
                real_t t_qsi = -tt * qst[i];
                real_t dqsi  = dqS_v[i];
                const real_t *ds_row = dSh + i * d;
                const real_t *sm_row = Sm + i * d;
                real_t *dsm_row      = dSm + i * d;
                for (int j = 0; j < d; ++j) {
                    dkt[j]    += t_qsi * ds_row[j] + dqsi * sm_row[j];
                    dsm_row[j] = ds_row[j] + dqsi * kt[j];
                }
            }

            /* 2b. P_curr = P_mid - tau*(z k^T + k z^T) + tau^2 * zeta * k k^T, z = P_mid*k, zeta = k^T z */
            /* Let A = dP + dP^T; ak = A * k; az = A * z; c_kk = k^T dP k */
            real_t c_kk = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t ak = 0.0, az = 0.0, dpk = 0.0;
                for (int j = 0; j < d; ++j) {
                    real_t aij = dPh[i * d + j] + dPh[j * d + i];
                    ak  += aij * kt[j];
                    az  += aij * zt[j];
                    dpk += dPh[i * d + j] * kt[j];
                }
                ak_v[i] = ak;
                az_v[i] = az;
                c_kk   += kt[i] * dpk;
            }
            real_t dzeta = tt * tt * c_kk;
            for (int i = 0; i < d; ++i) {
                dtau   += -zt[i] * ak_v[i];
                dz_v[i] = -tt * ak_v[i] + dzeta * kt[i];
                dkt[i] += -tt * az_v[i] + tt * tt * zeta * ak_v[i] + dzeta * zt[i];
            }
            dtau += 2.0 * tt * zeta * c_kk;
            draw_t[h] = dtau * tt * (1.0 - 0.5 * tt);

            /* z = P_mid * k => dP_mid = dP + dz * k^T, dk += P_mid^T * dz */
            for (int i = 0; i < d; ++i) {
                real_t dzi = dz_v[i];
                const real_t *pm_row = Pm + i * d;
                const real_t *dp_row = dPh + i * d;
                real_t *dpm_row      = dPm + i * d;
                for (int j = 0; j < d; ++j) {
                    dpm_row[j] = dp_row[j] + dzi * kt[j];
                    dkt[j]    += pm_row[j] * dzi;
                }
            }

            /* 3. Backprop Substep A (Kalman Write with selective S decay gam_t) */
            /* S_mid = gam * S_prev + (v - gam * p) * (et * u)^T */
            for (int j = 0; j < d; ++j) dg_v[j] = 0.0;
            real_t dgam_p = 0.0;
            for (int i = 0; i < d; ++i) {
                e_v[i] = vt[i] - gt * pt[i];
                const real_t *dsm_row = dSm + i * d;
                real_t de = 0.0;
                for (int j = 0; j < d; ++j) {
                    de      += dsm_row[j] * (et * ut[j]);
                    dg_v[j] += dsm_row[j] * e_v[i];
                }
                de_v[i] = de;
                dvt[i]  = de;
                dgam_p += pt[i] * de;
            }
            real_t tr_dsm_sp = 0.0;
            for (int i = 0; i < d; ++i) {
                real_t dpi = -gt * de_v[i];
                const real_t *sp_row  = Sp + i * d;
                const real_t *dsm_row = dSm + i * d;
                real_t *ds_row        = dSh + i * d;
                for (int j = 0; j < d; ++j) {
                    tr_dsm_sp += dsm_row[j] * sp_row[j];
                    dkt[j]    += sp_row[j] * dpi;
                    ds_row[j]  = gt * dsm_row[j] + dpi * kt[j];
                }
            }
            real_t dgam = tr_dsm_sp - dgam_p;
            draw_g[h] = dgam * gt * (1.0 - gt);

            /* P_mid = P_tilde - et * u * u^T and g = et * u */
            real_t deta = 0.0;
            for (int i = 0; i < d; ++i) {
                deta += dg_v[i] * ut[i];
                real_t dp_u = 0.0, dpt_u = 0.0;
                for (int j = 0; j < d; ++j) {
                    dp_u  += dPm[i * d + j] * ut[j];
                    dpt_u += dPm[j * d + i] * ut[j];
                }
                deta   -= ut[i] * dp_u;
                du_v[i] = et * dg_v[i] - et * (dp_u + dpt_u);
            }

            /* eta = w / (1 + w * alpha) */
            real_t dw     = deta / (sd * sd);
            real_t dalpha = -deta * et * et;
            draw_w[h]     = dw * wt * (1.0 - wt);
            for (int i = 0; i < d; ++i) {
                dkt[i]  += dalpha * ut[i];
                du_v[i] += dalpha * kt[i];
            }

            /* u = P_tilde * k */
            for (int i = 0; i < d; ++i) {
                real_t dui = du_v[i];
                const real_t *pt_row  = Pt + i * d;
                const real_t *dpm_row = dPm + i * d;
                real_t *dpt_row       = dPt + i * d;
                for (int j = 0; j < d; ++j) {
                    dpt_row[j] = dpm_row[j] + dui * kt[j];
                    dkt[j]    += pt_row[j] * dui;
                }
            }

            /* P_tilde = lam * P_prev + (1 - lam) * I */
            real_t dlam = 0.0;
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    real_t v_dpt = dPt[i * d + j];
                    dlam += v_dpt * (Pp[i * d + j] - (i == j ? 1.0 : 0.0));
                    dPh[i * d + j] = lt * v_dpt;
                }
            }
            draw_l[h] = dlam * lt * (1.0 - lt);
        }

        /* Backprop through bilinear binding & norm */
        memset(dm, 0, (size_t)D * sizeof(real_t));
        bind_and_norm_bwd(q0 + (size_t)t * D, m + (size_t)t * D, q + (size_t)t * D,
                          q_invn + (size_t)t * H, dq, dq0, dm, D, H, d);
        bind_and_norm_bwd(k0 + (size_t)t * D, m + (size_t)t * D, k + (size_t)t * D,
                          k_invn + (size_t)t * H, dk, dk0, dm, D, H, d);

        matvec_bwd(layer->Wq, xt, dq0, dxt, dWq, NULL, D, D);
        matvec_bwd(layer->Wk, xt, dk0, dxt, dWk, NULL, D, D);
        matvec_bwd(layer->Wv, xt, dv,  dxt, dWv, NULL, D, D);
        matvec_bwd(layer->W_gate1, xt, draw_l, dxt, dWlm, dblm, H, D);
        matvec_bwd(layer->W_gate2, xt, draw_w, dxt, dWwg, dbwg, H, D);
        matvec_bwd(layer->W_gate3, xt, draw_g, dxt, dWgm, dbgm, H, D);
        matvec_bwd(layer->W_gate4, xt, draw_t, dxt, dWtu, dbtu, H, D);

        const real_t *cp = c + (size_t)t * D;
        for (int i = 0; i < D; ++i) {
            real_t dci = dc[i];
            drho_c += dci * (cp[i] - xt[i]);
            dxt[i] += dci * (1.0 - rho_c);
            dc[i]   = dci * rho_c;
        }
        const real_t *mt = m + (size_t)t * D;
        for (int i = 0; i < D; ++i) dm_r[i] = dm[i] * (1.0 - mt[i] * mt[i]);
        matvec_bwd(layer->Wk_bind_a, cp, dm_r, dc, dWb, NULL, D, D);
    }

    dphys[0] += drho_c * rho_c * (1.0 - rho_c);
    for (int h = 0; h < H; ++h) {
        const real_t *dSh = dS + (size_t)h * dd;
        real_t tr = 0.0;
        for (int i = 0; i < d; ++i) tr += dSh[i * d + i];
        dphys[1 + h] += tr;
    }
}

/* ---------- Unified Dispatch ---------- */

real_t seq_layer_forward(const SeqLayer *layer, const real_t *restrict X,
                         real_t *restrict Y, int L, SeqWorkspace *ws) {
    switch (layer->arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:  return alibi_forward(layer, X, Y, L, ws);
        case ARCH_LAPLACE_SSM:       return laplace_forward(layer, X, Y, L, ws);
        case ARCH_HOUSEHOLDER_DELTA: return hdelta_forward(layer, X, Y, L, ws);
        case ARCH_KALMAN_LAPLACE:    return kalman_forward(layer, X, Y, L, ws);
        case ARCH_PHYS_SYMP_FLOW:    return phys_forward(layer, X, Y, L, ws);
        case ARCH_KHL_UNIFIED:       return khl_forward(layer, X, Y, L, ws);
        case ARCH_KHL_V2:            return khl_v2_forward(layer, X, Y, L, ws);
        default:                     return 0.0;
    }
}

void seq_layer_backward(const SeqLayer *layer, const real_t *restrict X,
                        const real_t *restrict dY, real_t *restrict dX,
                        int L, SeqWorkspace *ws) {
    switch (layer->arch) {
        case ARCH_ALIBI_TRANSFORMER:
        case ARCH_NOPE_TRANSFORMER:
        case ARCH_ROPE_TRANSFORMER:  alibi_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_LAPLACE_SSM:       laplace_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_HOUSEHOLDER_DELTA: hdelta_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_KALMAN_LAPLACE:    kalman_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_PHYS_SYMP_FLOW:    phys_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_KHL_UNIFIED:       khl_backward(layer, X, dY, dX, L, ws); break;
        case ARCH_KHL_V2:            khl_v2_backward(layer, X, dY, dX, L, ws); break;
        default:                     break;
    }
}
