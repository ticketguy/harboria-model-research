#ifndef CLEANROOM_MODEL_H
#define CLEANROOM_MODEL_H

#include "math_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_LAYERS 4

typedef struct {
    int D;
    int D_ff;
    real_t *gamma1;  /* [D] pre-seq RMSNorm */
    real_t *gamma2;  /* [D] pre-FFN RMSNorm */
    SeqLayer seq;
    /* SwiGLU FFN: h = silu(W_gate * x) * (W_up * x), y = W_down * h */
    real_t *W_gate;  /* [D_ff x D] */
    real_t *W_up;    /* [D_ff x D] */
    real_t *W_down;  /* [D x D_ff] */
} TransformerBlock;

typedef struct {
    ArchType arch;
    int V_in;
    int V_out;
    int D;
    int D_ff;
    int H;
    int M_slots;
    int n_layers;
    int max_L;

    size_t n_params;
    real_t *params;
    real_t *grads;
    real_t *m_adam;
    real_t *v_adam;
    int adam_step;

    /* Parameter slices */
    real_t *emb;         /* [V_in x D] */
    TransformerBlock blocks[MAX_LAYERS];
    real_t *gamma_final; /* [D] */
    real_t *W_head;      /* [V_out x D] */
    real_t *b_head;      /* [V_out] */

    /* Reusable forward/backward buffers */
    SeqWorkspace seq_ws[MAX_LAYERS];
    real_t *act_buf;
    real_t *grad_act_buf;
} SeqModel;

void model_init(SeqModel *m, ArchType arch, int V_in, int V_out,
                int D, int D_ff, int H, int M_slots, int n_layers,
                int max_L, uint64_t seed);

void model_free(SeqModel *m);

void model_zero_grad(SeqModel *m);

/* Forward only: computes logits[L x V_out] and returns aux_loss */
real_t model_forward(SeqModel *m, const int *tokens, int L, real_t *logits_out);

/* Forward + Backward on sequence of length L.
 * Positions with targets[t] < 0 are ignored in CE loss.
 * Returns total loss = mean_ce_loss + aux_loss.
 * If out_ce_loss != NULL, stores pure mean_ce_loss there. */
real_t model_forward_backward(SeqModel *m, const int *tokens, const int *targets,
                              int L, real_t *out_ce_loss, real_t *logits_out);

/* AdamW update with global gradient norm clipping */
void model_adamw_step(SeqModel *m, real_t lr, real_t weight_decay, real_t clip_norm);

#ifdef __cplusplus
}
#endif

#endif /* CLEANROOM_MODEL_H */
