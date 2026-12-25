#ifndef ASI_MEMORY_FABRIC_NEURAL_READOUT_H
#define ASI_MEMORY_FABRIC_NEURAL_READOUT_H

#include "memory_fabric_core.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASI_MF_BRIDGE_MAGIC   "ASIBRG01"
#define ASI_MF_BRIDGE_VERSION 1u

typedef struct {
    char     magic[8];                 /* "ASIBRG01" */
    uint32_t format_version;           /* 1 */
    uint32_t source_layer;             /* Qwen layer index captured by calib_hook */
    uint32_t source_role;              /* 0=attn_in, 2=ffn_in */
    uint32_t d_in;                     /* 1024 */
    uint32_t d_slot;                   /* compressed rank r <= d_in */
    uint32_t d_out;                    /* 1024 (Layer-0 embedding dim) */
    uint32_t max_mem_tokens;           /* M positions per slot (d_v = M * d_slot) */
    uint32_t flags;
    uint8_t  base_weights_sha256[32];  /* Bound to model 0x02 WEIGHTS */
    uint8_t  payload_sha256[32];       /* SHA-256 of float32 matrices */
    uint64_t payload_crc64;            /* CRC-64 ECMA of float32 matrices */
    uint64_t reserved;
} AsiMfBridgeHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(AsiMfBridgeHeader) == 120, "AsiMfBridgeHeader must be 120 bytes");
#endif

typedef struct {
    AsiMfBridgeHeader hdr;
    float *U_compress; /* [d_slot * d_in] row-major */
    float *W_fused;    /* [d_out * d_slot] row-major */
    float *b_out;      /* [d_out] */
    float *e_neutral;  /* [d_out] Layer-0 neutral manifold anchor */
} AsiMfReadoutBridge;

AsiMfReadoutBridge *asi_mf_bridge_create(
    uint32_t source_layer,
    uint32_t source_role,
    uint32_t d_in,
    uint32_t d_slot,
    uint32_t d_out,
    uint32_t max_mem_tokens,
    const uint8_t base_weights_sha256[32],
    const float *U_compress,
    const float *W_fused,
    const float *b_out,
    const float *e_neutral
);

void asi_mf_bridge_free(AsiMfReadoutBridge *br);

int asi_mf_bridge_save(const AsiMfReadoutBridge *br, const char *path);
int asi_mf_bridge_load(const char *path, AsiMfReadoutBridge **out_br, char *err_buf, size_t err_cap);
int asi_mf_bridge_verify_model(const AsiMfReadoutBridge *br, const char *model_asi_path, char *err_buf, size_t err_cap);

/* Write-side trace compression: internal layer acts [n_tokens, d_in] -> [M * d_slot] float64 */
int asi_mf_bridge_compress_trace(
    const AsiMfReadoutBridge *br,
    const float *acts,
    uint32_t n_tokens,
    double *out_v_slot
);

/* Compute RMSNorm-safe epistemic modulation factor alpha in [0, 1] */
double asi_mf_readout_compute_alpha(
    uint32_t slot_flags,
    double confidence,
    double decay_rate,
    int32_t access_count,
    int64_t last_accessed_ns,
    int64_t query_time_ns,
    uint32_t ella_status,
    double fail_penalty,
    double alpha_override
);

/* Direct readout from asi_mf_recall's out_v_blend [M * d_slot] -> FP32 [out_n_tokens, d_out] */
int asi_mf_readout_from_v_blend(
    const AsiMfReadoutBridge *br,
    const double *v_blend,
    double alpha,
    int skip_zero_pad,
    float *out_embds,
    uint32_t max_out_tokens,
    uint32_t *out_n_tokens
);

/* Multi-slot / CSR-paired epistemically gated neural readout -> FP32 [out_n_tokens, d_out] */
int asi_mf_readout_multi_slot(
    const AsiMfContext *ctx,
    const AsiMfReadoutBridge *br,
    const int32_t *slot_ids,
    uint32_t n_slots,
    int64_t query_time_ns,
    double fail_penalty,
    double alpha_override,
    float *out_embds,
    uint32_t max_out_tokens,
    uint32_t *out_n_tokens,
    double *out_alphas
);

/* Room-scoped failure trace neural readout from V_fail */
int asi_mf_readout_failure_slot(
    const AsiMfContext *ctx,
    const AsiMfReadoutBridge *br,
    int32_t fail_id,
    double alpha,
    float *out_embds,
    uint32_t max_out_tokens,
    uint32_t *out_n_tokens
);

#ifdef __cplusplus
}
#endif

#endif /* ASI_MEMORY_FABRIC_NEURAL_READOUT_H */
