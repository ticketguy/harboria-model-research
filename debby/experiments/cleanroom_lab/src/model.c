#include "model.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t m_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static real_t m_rand_normal(uint64_t *rng) {
    real_t u1 = (real_t)((m_xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0));
    real_t u2 = (real_t)((m_xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0));
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void m_init_mat(real_t *W, int M, int N, uint64_t *rng, real_t scale) {
    for (int i = 0; i < M * N; ++i) W[i] = m_rand_normal(rng) * scale;
}

static inline real_t *m_grad_ptr(const SeqModel *m, const real_t *param_ptr) {
    return m->grads + (param_ptr - m->params);
}

void model_init(SeqModel *m, ArchType arch, int V_in, int V_out,
                int D, int D_ff, int H, int M_slots, int n_layers,
                int max_L, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->arch     = arch;
    m->V_in     = V_in;
    m->V_out    = V_out;
    m->D        = D;
    m->D_ff     = D_ff;
    m->H        = H;
    m->M_slots  = M_slots;
    m->n_layers = n_layers;
    m->max_L    = max_L;

    size_t seq_p = seq_layer_param_count(arch, D, H, M_slots);
    size_t blk_p = (size_t)2 * D + seq_p + (size_t)3 * D_ff * D;
    size_t total = (size_t)V_in * D + (size_t)n_layers * blk_p +
                   (size_t)D + (size_t)V_out * D + (size_t)V_out;

    m->n_params = total;
    m->params   = (real_t *)calloc(total, sizeof(real_t));
    m->grads    = (real_t *)calloc(total, sizeof(real_t));
    m->m_adam   = (real_t *)calloc(total, sizeof(real_t));
    m->v_adam   = (real_t *)calloc(total, sizeof(real_t));

    real_t *p = m->params;
    real_t *g = m->grads;

    m->emb = p; p += (size_t)V_in * D; g += (size_t)V_in * D;

    for (int l = 0; l < n_layers; ++l) {
        TransformerBlock *b = &m->blocks[l];
        b->D    = D;
        b->D_ff = D_ff;
        b->gamma1 = p; p += D; g += D;
        b->gamma2 = p; p += D; g += D;

        b->seq.arch    = arch;
        b->seq.D       = D;
        b->seq.H       = H;
        b->seq.d_head  = D / H;
        b->seq.M_slots = M_slots;
        seq_layer_bind_params(&b->seq, p, g);
        p += seq_p; g += seq_p;

        b->W_gate = p; p += (size_t)D_ff * D; g += (size_t)D_ff * D;
        b->W_up   = p; p += (size_t)D_ff * D; g += (size_t)D_ff * D;
        b->W_down = p; p += (size_t)D * D_ff; g += (size_t)D * D_ff;

        seq_workspace_init(&m->seq_ws[l], arch, max_L, D, H, M_slots);
    }

    m->gamma_final = p; p += D; g += D;
    m->W_head      = p; p += (size_t)V_out * D; g += (size_t)V_out * D;
    m->b_head      = p;

    /* Initialize weights deterministically */
    uint64_t rng = seed ? seed : 42ULL;
    m_init_mat(m->emb, V_in, D, &rng, 0.4);
    for (int l = 0; l < n_layers; ++l) {
        TransformerBlock *b = &m->blocks[l];
        for (int i = 0; i < D; ++i) {
            b->gamma1[i] = 1.0;
            b->gamma2[i] = 1.0;
        }
        seq_layer_init_params(&b->seq, &rng);
        real_t s_in  = 1.0 / sqrt((real_t)D);
        real_t s_out = 1.0 / sqrt((real_t)D_ff);
        m_init_mat(b->W_gate, D_ff, D, &rng, s_in);
        m_init_mat(b->W_up,   D_ff, D, &rng, s_in);
        m_init_mat(b->W_down, D, D_ff, &rng, s_out * 0.7);
    }
    for (int i = 0; i < D; ++i) m->gamma_final[i] = 1.0;
    m_init_mat(m->W_head, V_out, D, &rng, 1.0 / sqrt((real_t)D));

    /* Activation cache layout per layer:
     * x_in(L*D), x_n1(L*D), inv1(L), seq_out(L*D), x_mid(L*D),
     * x_n2(L*D), inv2(L), ff_g(L*D_ff), ff_u(L*D_ff), ff_h(L*D_ff)
     * Plus final: x_final(L*D), x_fn(L*D), inv_f(L), logits(L*V_out)
     */
    size_t per_layer = (size_t)5 * max_L * D + (size_t)2 * max_L + (size_t)3 * max_L * D_ff;
    size_t act_cap   = (size_t)n_layers * per_layer + (size_t)2 * max_L * D +
                       (size_t)max_L + (size_t)max_L * V_out + 64;
    m->act_buf = (real_t *)calloc(act_cap, sizeof(real_t));

    /* Grad scratch: dX(L*D), dTmp1(L*D), dTmp2(L*D), dFF1(D_ff), dFF2(D_ff), dLogits(L*V_out) */
    size_t g_cap = (size_t)3 * max_L * D + (size_t)2 * D_ff + (size_t)max_L * V_out + 64;
    m->grad_act_buf = (real_t *)calloc(g_cap, sizeof(real_t));
}

void model_free(SeqModel *m) {
    for (int l = 0; l < m->n_layers; ++l) {
        seq_workspace_free(&m->seq_ws[l]);
    }
    free(m->params);
    free(m->grads);
    free(m->m_adam);
    free(m->v_adam);
    free(m->act_buf);
    free(m->grad_act_buf);
    memset(m, 0, sizeof(*m));
}

void model_zero_grad(SeqModel *m) {
    memset(m->grads, 0, m->n_params * sizeof(real_t));
}

typedef struct {
    real_t *x_in;
    real_t *x_n1;
    real_t *inv1;
    real_t *seq_out;
    real_t *x_mid;
    real_t *x_n2;
    real_t *inv2;
    real_t *ff_g;
    real_t *ff_u;
    real_t *ff_h;
} LayerActs;

static LayerActs get_layer_acts(const SeqModel *m, int l, int L) {
    int D = m->D, D_ff = m->D_ff;
    size_t per_layer = (size_t)5 * L * D + (size_t)2 * L + (size_t)3 * L * D_ff;
    real_t *base = m->act_buf + (size_t)l * per_layer;
    LayerActs a;
    a.x_in    = base; base += (size_t)L * D;
    a.x_n1    = base; base += (size_t)L * D;
    a.inv1    = base; base += (size_t)L;
    a.seq_out = base; base += (size_t)L * D;
    a.x_mid   = base; base += (size_t)L * D;
    a.x_n2    = base; base += (size_t)L * D;
    a.inv2    = base; base += (size_t)L;
    a.ff_g    = base; base += (size_t)L * D_ff;
    a.ff_u    = base; base += (size_t)L * D_ff;
    a.ff_h    = base;
    return a;
}

real_t model_forward(SeqModel *m, const int *tokens, int L, real_t *logits_out) {
    int D = m->D, D_ff = m->D_ff;
    size_t per_layer = (size_t)5 * L * D + (size_t)2 * L + (size_t)3 * L * D_ff;
    real_t *x_final = m->act_buf + (size_t)m->n_layers * per_layer;
    real_t *x_fn    = x_final + (size_t)L * D;
    real_t *inv_f   = x_fn + (size_t)L * D;
    real_t *logits  = inv_f + (size_t)L;

    /* Embeddings -> layer 0 x_in */
    LayerActs a0 = get_layer_acts(m, 0, L);
    for (int t = 0; t < L; ++t) {
        int tok = tokens[t];
        memcpy(a0.x_in + (size_t)t * D, m->emb + (size_t)tok * D, (size_t)D * sizeof(real_t));
    }

    real_t aux_loss = 0.0;

    for (int l = 0; l < m->n_layers; ++l) {
        const TransformerBlock *b = &m->blocks[l];
        LayerActs a = get_layer_acts(m, l, L);
        real_t *x_next = (l + 1 < m->n_layers) ? get_layer_acts(m, l + 1, L).x_in : x_final;

        for (int t = 0; t < L; ++t) {
            rmsnorm_fwd(a.x_in + (size_t)t * D, b->gamma1,
                        a.x_n1 + (size_t)t * D, &a.inv1[t], D);
        }

        aux_loss += seq_layer_forward(&b->seq, a.x_n1, a.seq_out, L, &m->seq_ws[l]);

        for (int t = 0; t < L; ++t) {
            const real_t *xin = a.x_in + (size_t)t * D;
            const real_t *so  = a.seq_out + (size_t)t * D;
            real_t *xm        = a.x_mid + (size_t)t * D;
            for (int i = 0; i < D; ++i) xm[i] = xin[i] + so[i];

            rmsnorm_fwd(xm, b->gamma2, a.x_n2 + (size_t)t * D, &a.inv2[t], D);

            real_t *fg = a.ff_g + (size_t)t * D_ff;
            real_t *fu = a.ff_u + (size_t)t * D_ff;
            real_t *fh = a.ff_h + (size_t)t * D_ff;
            matvec_fwd(b->W_gate, a.x_n2 + (size_t)t * D, NULL, fg, D_ff, D);
            matvec_fwd(b->W_up,   a.x_n2 + (size_t)t * D, NULL, fu, D_ff, D);
            for (int i = 0; i < D_ff; ++i) fh[i] = silu_f(fg[i]) * fu[i];

            real_t *xn = x_next + (size_t)t * D;
            matvec_fwd(b->W_down, fh, NULL, xn, D, D_ff);
            for (int i = 0; i < D; ++i) xn[i] += xm[i];
        }
    }

    for (int t = 0; t < L; ++t) {
        rmsnorm_fwd(x_final + (size_t)t * D, m->gamma_final,
                    x_fn + (size_t)t * D, &inv_f[t], D);
        matvec_fwd(m->W_head, x_fn + (size_t)t * D, m->b_head,
                   logits + (size_t)t * m->V_out, m->V_out, D);
    }

    if (logits_out) {
        memcpy(logits_out, logits, (size_t)L * m->V_out * sizeof(real_t));
    }
    return aux_loss;
}

real_t model_forward_backward(SeqModel *m, const int *tokens, const int *targets,
                              int L, real_t *out_ce_loss, real_t *logits_out) {
    int D = m->D, D_ff = m->D_ff, V_out = m->V_out;
    size_t per_layer = (size_t)5 * L * D + (size_t)2 * L + (size_t)3 * L * D_ff;
    real_t *x_final = m->act_buf + (size_t)m->n_layers * per_layer;
    real_t *x_fn    = x_final + (size_t)L * D;
    real_t *inv_f   = x_fn + (size_t)L * D;
    real_t *logits  = inv_f + (size_t)L;

    real_t aux_loss = model_forward(m, tokens, L, logits_out);

    int n_valid = 0;
    for (int t = 0; t < L; ++t) {
        if (targets[t] >= 0) n_valid++;
    }
    real_t loss_scale = n_valid > 0 ? (1.0 / (real_t)n_valid) : 0.0;

    real_t *dX      = m->grad_act_buf;
    real_t *dTmp1   = dX + (size_t)L * D;
    real_t *dTmp2   = dTmp1 + (size_t)L * D;
    real_t *dFF_g   = dTmp2 + (size_t)L * D;
    real_t *dFF_u   = dFF_g + (size_t)D_ff;
    real_t *dLogits = dFF_u + (size_t)D_ff;

    real_t ce_loss = 0.0;
    for (int t = 0; t < L; ++t) {
        real_t *dlt = dLogits + (size_t)t * V_out;
        if (targets[t] >= 0) {
            ce_loss += cross_entropy_fwd_bwd(logits + (size_t)t * V_out, targets[t],
                                             dlt, V_out, loss_scale);
        } else {
            memset(dlt, 0, (size_t)V_out * sizeof(real_t));
        }
    }
    if (out_ce_loss) *out_ce_loss = ce_loss;

    /* Backward through head + final RMSNorm -> dX holds d(x_final) */
    memset(dX, 0, (size_t)L * D * sizeof(real_t));
    memset(dTmp1, 0, (size_t)L * D * sizeof(real_t));
    real_t *dW_head = m_grad_ptr(m, m->W_head);
    real_t *db_head = m_grad_ptr(m, m->b_head);
    real_t *dg_fin  = m_grad_ptr(m, m->gamma_final);

    for (int t = 0; t < L; ++t) {
        matvec_bwd(m->W_head, x_fn + (size_t)t * D, dLogits + (size_t)t * V_out,
                   dTmp1 + (size_t)t * D, dW_head, db_head, V_out, D);
        rmsnorm_bwd(x_final + (size_t)t * D, m->gamma_final, inv_f[t],
                    dTmp1 + (size_t)t * D, dX + (size_t)t * D, dg_fin, D);
    }

    /* Backward through blocks */
    for (int l = m->n_layers - 1; l >= 0; --l) {
        const TransformerBlock *b = &m->blocks[l];
        LayerActs a = get_layer_acts(m, l, L);

        real_t *dg1   = m_grad_ptr(m, b->gamma1);
        real_t *dg2   = m_grad_ptr(m, b->gamma2);
        real_t *dWg   = m_grad_ptr(m, b->W_gate);
        real_t *dWu   = m_grad_ptr(m, b->W_up);
        real_t *dWd   = m_grad_ptr(m, b->W_down);

        /* dX currently holds d(x_next); dTmp1 will accumulate d(x_mid) */
        memcpy(dTmp1, dX, (size_t)L * D * sizeof(real_t)); /* residual skip x_mid -> x_next */

        for (int t = 0; t < L; ++t) {
            const real_t *fg = a.ff_g + (size_t)t * D_ff;
            const real_t *fu = a.ff_u + (size_t)t * D_ff;
            const real_t *fh = a.ff_h + (size_t)t * D_ff;
            real_t dfh[256]; /* D_ff <= 256 */
            memset(dfh, 0, (size_t)D_ff * sizeof(real_t));
            matvec_bwd(b->W_down, fh, dX + (size_t)t * D, dfh, dWd, NULL, D, D_ff);

            for (int i = 0; i < D_ff; ++i) {
                real_t sg = sigmoid_f(fg[i]);
                real_t sl = fg[i] * sg;
                real_t dsilu = sg * (1.0 + fg[i] * (1.0 - sg));
                dFF_g[i] = dfh[i] * fu[i] * dsilu;
                dFF_u[i] = dfh[i] * sl;
            }

            real_t dxn2[128];
            memset(dxn2, 0, (size_t)D * sizeof(real_t));
            matvec_bwd(b->W_gate, a.x_n2 + (size_t)t * D, dFF_g, dxn2, dWg, NULL, D_ff, D);
            matvec_bwd(b->W_up,   a.x_n2 + (size_t)t * D, dFF_u, dxn2, dWu, NULL, D_ff, D);

            rmsnorm_bwd(a.x_mid + (size_t)t * D, b->gamma2, a.inv2[t],
                        dxn2, dTmp1 + (size_t)t * D, dg2, D);
        }

        /* dTmp1 holds d(x_mid) = d(seq_out) and also skips to d(x_in) */
        memset(dTmp2, 0, (size_t)L * D * sizeof(real_t));
        seq_layer_backward(&b->seq, a.x_n1, dTmp1, dTmp2, L, &m->seq_ws[l]);

        /* dX becomes d(x_in) = dTmp1 (residual) + rmsnorm_bwd(dTmp2) */
        memcpy(dX, dTmp1, (size_t)L * D * sizeof(real_t));
        for (int t = 0; t < L; ++t) {
            rmsnorm_bwd(a.x_in + (size_t)t * D, b->gamma1, a.inv1[t],
                        dTmp2 + (size_t)t * D, dX + (size_t)t * D, dg1, D);
        }
    }

    /* Backward into token embeddings */
    real_t *demb = m_grad_ptr(m, m->emb);
    for (int t = 0; t < L; ++t) {
        int tok = tokens[t];
        real_t *de = demb + (size_t)tok * D;
        const real_t *dx = dX + (size_t)t * D;
        for (int i = 0; i < D; ++i) de[i] += dx[i];
    }

    return ce_loss + aux_loss;
}

void model_adamw_step(SeqModel *m, real_t lr, real_t weight_decay, real_t clip_norm) {
    real_t gnorm2 = 0.0;
    for (size_t i = 0; i < m->n_params; ++i) {
        real_t g = m->grads[i];
        if (!isfinite(g)) g = 0.0;
        gnorm2 += g * g;
    }
    real_t scale = 1.0;
    real_t gnorm = sqrt(gnorm2);
    if (clip_norm > 0.0 && gnorm > clip_norm) {
        scale = clip_norm / (gnorm + 1e-12);
    }

    m->adam_step++;
    const real_t b1 = 0.9, b2 = 0.999, eps = 1e-8;
    real_t bc1 = 1.0 - pow(b1, (real_t)m->adam_step);
    real_t bc2 = 1.0 - pow(b2, (real_t)m->adam_step);

    for (size_t i = 0; i < m->n_params; ++i) {
        real_t g = m->grads[i];
        if (!isfinite(g)) g = 0.0;
        g *= scale;

        real_t mt = b1 * m->m_adam[i] + (1.0 - b1) * g;
        real_t vt = b2 * m->v_adam[i] + (1.0 - b2) * g * g;
        m->m_adam[i] = mt;
        m->v_adam[i] = vt;

        real_t mhat = mt / bc1;
        real_t vhat = vt / bc2;
        real_t p = m->params[i];
        p -= lr * (mhat / (sqrt(vhat) + eps) + weight_decay * p);
        m->params[i] = p;
    }
}
