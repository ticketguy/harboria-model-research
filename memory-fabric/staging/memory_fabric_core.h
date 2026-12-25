#ifndef ASI_MEMORY_FABRIC_H
#define ASI_MEMORY_FABRIC_H

/*
 * ASI Memory Fabric Layer-2 Native Runtime Contract
 * Binary-compatible with Lila ASI v2 (/home/ticket/workspaces/lila/source/engine/asi/asi_v2.h):
 *   - ASI_V2_MAGIC          = 0x41534921 ("ASI!")
 *   - ASI_V2_VERSION        = 2
 *   - ASI_V2_PAGE_SIZE      = 4096
 *   - ASI_SEC_MEMORY_FABRIC = 0x03
 *   - ASI_SEC_PAIRING       = 0x10
 *   - ASI_SEC_BYTECODE_LEGACY (0x05) is explicitly rejected on load.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASI_MF_V2_MAGIC              0x41534921u
#define ASI_MF_V2_VERSION            2u
#define ASI_MF_V2_PAGE_SIZE          4096u

#define ASI_MF_SEC_MODEL_CONFIG      0x01u
#define ASI_MF_SEC_WEIGHTS           0x02u
#define ASI_MF_SEC_MEMORY_FABRIC     0x03u
#define ASI_MF_SEC_TOKENIZER         0x04u
#define ASI_MF_SEC_BYTECODE_LEGACY   0x05u
#define ASI_MF_SEC_METADATA          0x08u
#define ASI_MF_SEC_PAIRING           0x10u

#define ASI_MF_HEADER_MAGIC          "ASIMF001"
#define ASI_MF_PAIRING_MAGIC         "ASIP0001"
#define ASI_MF_FORMAT_VERSION        1u

/* Orthogonal axes and slot enums */
typedef enum {
    ASI_MF_ROOM_UNSCOPED = 0,
    ASI_MF_ROOM_PERSONAL = 1,
    ASI_MF_ROOM_PROJECT  = 2,
    ASI_MF_ROOM_TASK     = 3,
} AsiMfRoomId;

typedef enum {
    ASI_MF_SCOPE_TASK     = 0,
    ASI_MF_SCOPE_AGENT    = 1,
    ASI_MF_SCOPE_LILACORE = 2,
} AsiMfScopeId;

typedef enum {
    ASI_MF_STAGE_SENSORY = 0,
    ASI_MF_STAGE_STM     = 1,
    ASI_MF_STAGE_LTM     = 2,
} AsiMfStageId;

typedef enum {
    ASI_MF_TYPE_UNSCOPED   = 0,
    ASI_MF_TYPE_RAW        = 1,
    ASI_MF_TYPE_SKILL      = 2,
    ASI_MF_TYPE_FAILURE    = 3,
    ASI_MF_TYPE_EPISODIC   = 4,
    ASI_MF_TYPE_CONNECTIVE = 5,
    ASI_MF_TYPE_REFLECTIVE = 6,
} AsiMfMemoryType;

/* ELLA claim status bits (orthogonal to FUR usefulness) */
typedef enum {
    ASI_MF_ELLA_UNVERIFIED   = 0,
    ASI_MF_ELLA_CORROBORATED = 1,
    ASI_MF_ELLA_CONTESTED    = 2,
    ASI_MF_ELLA_REFUTED      = 3,
} AsiMfEllaStatus;

/* Slot bitflags in slot_flags[i] */
#define ASI_MF_SLOT_ACTIVE          (1u << 0)
#define ASI_MF_SLOT_COMMITTED       (1u << 1) /* gamma == 1.0 (false => proposal gamma == 0) */
#define ASI_MF_SLOT_DEPRECATED      (1u << 2)
#define ASI_MF_SLOT_SUPERSEDED      (1u << 3)
#define ASI_MF_SLOT_FAILURE_BANK    (1u << 4)
#define ASI_MF_SLOT_CONFLICT_MODE   (1u << 5)
#define ASI_MF_SLOT_REFLECTIVE      (1u << 6)

/* All 15 genuine observation domains (User Audit Spec Section 5) */
typedef enum {
    ASI_MF_DOM_WEIGHT_COMMIT     = 1,
    ASI_MF_DOM_RECALL_UPDATE     = 2,
    ASI_MF_DOM_ELLA              = 3,
    ASI_MF_DOM_FUR               = 4,
    ASI_MF_DOM_LADC              = 5,
    ASI_MF_DOM_PAIRING           = 6,
    ASI_MF_DOM_CONFLICT          = 7,
    ASI_MF_DOM_ROOMS_ACL         = 8,
    ASI_MF_DOM_FAILURE           = 9,
    ASI_MF_DOM_CONSOLIDATION_LTM = 10,
    ASI_MF_DOM_EPISODIC_REFLECT  = 11,
    ASI_MF_DOM_ORIENTATION       = 12,
    ASI_MF_DOM_LOBBY             = 13,
    ASI_MF_DOM_MULTIBRAIN_GATE   = 14,
    ASI_MF_DOM_INTEGRITY_AUDIT   = 15,
} AsiMfObsDomain;

/* Exact 64-byte ASI v2 file header layout */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t flags;
    uint32_t n_sections;
    uint32_t reserved;
    uint64_t total_size;
    uint64_t section_table_offset;
    uint8_t  identity_hash[24];
} AsiMfV2Header;

/* Exact 32-byte ASI v2 section table entry */
typedef struct {
    uint32_t type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum; /* CRC-64 ECMA */
} AsiMfV2SectionEntry;

/* Exact 128-byte Memory Fabric Section (0x03) header */
typedef struct {
    char     magic[8];          /* "ASIMF001" */
    uint32_t format_version;    /* 1 */
    uint32_t flags;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t d_ctx;
    uint32_t capacity;
    uint32_t n_slots;
    uint32_t n_fail_slots;
    uint32_t csr_nnz;
    uint32_t csr_rows;
    uint32_t n_ep_slots;
    uint32_t n_ltm_leaves;
    uint32_t ella_k_dim;
    uint32_t trce_subspace_dim;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t commit_seq;
    uint64_t snapshot_epoch;
    uint8_t  bank_sha256[32];
    uint64_t reserved2;
} AsiMemoryFabricHeader;

/* Exact 128-byte native execution receipt (zero mock/hardcoded events) */
typedef struct {
    uint64_t seq_no;
    uint64_t timestamp_ns;
    uint32_t domain_id;         /* AsiMfObsDomain 1..15 */
    uint32_t op_code;
    int32_t  slot_id;           /* -1 if global */
    uint32_t room_id;
    uint32_t scope_id;
    uint32_t flags;
    double   metric_a;
    double   metric_b;
    double   metric_c;
    uint8_t  target_sha256[32];
    uint8_t  bank_sha256[32];
} AsiMfReceipt;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(AsiMfV2Header) == 64, "AsiMfV2Header must be 64 bytes");
_Static_assert(sizeof(AsiMfV2SectionEntry) == 32, "AsiMfV2SectionEntry must be 32 bytes");
_Static_assert(sizeof(AsiMemoryFabricHeader) == 128, "AsiMemoryFabricHeader must be 128 bytes");
_Static_assert(sizeof(AsiMfReceipt) == 128, "AsiMfReceipt must be 128 bytes");
#endif

typedef struct AsiMfContext AsiMfContext;

/* Lifecycle & Integrity */
AsiMfContext *asi_mf_create(uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx, uint32_t receipt_cap);
void asi_mf_destroy(AsiMfContext *ctx);
void asi_mf_set_clock_ns(AsiMfContext *ctx, int64_t now_ns);
int asi_mf_bank_sha256(const AsiMfContext *ctx, uint8_t out_sha256[32]);

/* Append-Only Slot Commit, CAS Supersession, Proposals & Deprecation */
int32_t asi_mf_commit_slot(
    AsiMfContext *ctx,
    const double *k_vec,
    const double *v_vec,
    uint32_t room_id,
    uint32_t scope_id,
    uint32_t mem_type,
    uint32_t stage_id,
    double gamma_gate,
    double confidence,
    double decay_rate,
    int64_t created_at_ns,
    int64_t valid_from_ns,
    int64_t valid_until_ns,
    int32_t supersedes_slot,
    uint64_t expected_cas_epoch,
    uint8_t out_slot_sha256[32]
);
int asi_mf_promote_proposal(AsiMfContext *ctx, int32_t slot_id, uint64_t expected_cas_epoch);
int asi_mf_deprecate_slot(AsiMfContext *ctx, int32_t slot_id, uint64_t expected_cas_epoch);
int asi_mf_reinforce_slot(AsiMfContext *ctx, int32_t slot_id);

#include "memory_fabric_quant.h"

typedef struct {
    uint32_t sub_type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum;
} AsiMfSubSectionEntry;

#define ASI_MF_SUB_SLOT_KEYS      1u
#define ASI_MF_SUB_SLOT_VALUES    2u
#define ASI_MF_SUB_SLOT_META      3u
#define ASI_MF_SUB_FUR_ELLA       4u
#define ASI_MF_SUB_FAIL_BANK      5u
#define ASI_MF_SUB_CSR_GRAPH      6u
#define ASI_MF_SUB_HMOP_LTM       7u
#define ASI_MF_SUB_RECEIPTS       8u
#define ASI_MF_SUB_PROVENANCE     9u
#define ASI_MF_SUB_PORTABLE_STATE 10u
#define ASI_MF_SUB_KEY_SKETCH     11u
#define ASI_MF_SUB_TYPED48        16u
#define ASI_MF_SUB_PROTO1X16_CB   17u

typedef struct {
    AsiMfEncoding encoding;
    int      is_cold;
    int      o_direct_active;
    uint32_t candidate_limit;
    uint64_t record_bytes;
    uint64_t sketch_bytes;
    uint64_t last_odirect_reads;
} AsiMfColdStats;

AsiMfContext *asi_mf_create_quantized(
    uint32_t capacity,
    uint32_t d_k,
    uint32_t d_v,
    uint32_t d_ctx,
    uint32_t receipt_cap,
    AsiMfEncoding encoding,
    uint32_t candidate_limit
);

AsiMfContext *asi_mf_create_cold(
    uint32_t capacity,
    uint32_t d_k,
    uint32_t d_v,
    uint32_t d_ctx,
    uint32_t receipt_cap,
    AsiMfEncoding encoding,
    uint32_t candidate_limit,
    const char *cold_path,
    int use_o_direct,
    char *err_buf,
    size_t err_cap
);

int asi_mf_cold_open(
    const char *cold_path,
    uint32_t candidate_limit,
    int use_o_direct,
    AsiMfContext **out_ctx,
    char *err_buf,
    size_t err_cap
);

int asi_mf_cold_sync(AsiMfContext *ctx, char *err_buf, size_t err_cap);

int32_t asi_mf_commit_slot_deferred(
    AsiMfContext *ctx,
    const double *k_vec,
    const double *v_vec,
    uint32_t room_id,
    uint32_t scope_id,
    uint32_t mem_type,
    uint32_t stage_id,
    double gamma_gate,
    double confidence,
    double decay_rate,
    int64_t created_at_ns,
    int64_t valid_from_ns,
    int64_t valid_until_ns,
    int32_t supersedes_slot,
    uint64_t expected_cas_epoch,
    uint8_t out_slot_sha256[32]
);

int32_t asi_mf_commit_slot_cold_prepacked(
    AsiMfContext *ctx,
    const double *k_vec,
    const uint8_t *v_packed,
    const uint64_t *k_sketch_opt,
    uint32_t room_id,
    uint32_t scope_id,
    uint32_t mem_type,
    uint32_t stage_id,
    double gamma_gate,
    double confidence,
    double decay_rate,
    int64_t created_at_ns,
    int64_t valid_from_ns,
    int64_t valid_until_ns,
    int32_t supersedes_slot,
    uint64_t expected_cas_epoch,
    uint8_t out_slot_sha256[32]
);

int asi_mf_finalize_batch(
    AsiMfContext *ctx,
    uint32_t n_added,
    int32_t last_slot_id,
    uint32_t last_room_id,
    uint32_t last_scope_id
);

int asi_mf_get_cold_stats(const AsiMfContext *ctx, AsiMfColdStats *out_stats);
void asi_mf_set_candidate_limit(AsiMfContext *ctx, uint32_t candidate_limit);

/* Weight-Space Associative Recall + Failure Inhibition + Room/Scope/Time Masking */
int asi_mf_recall(
    AsiMfContext *ctx,
    const double *q_vec,
    uint32_t allowed_room_mask,
    uint32_t allowed_scope_mask,
    int64_t query_time_ns,
    int enforce_bitemporal,
    int enforce_conflict_mode,
    double fail_penalty_alpha,
    double min_confidence,
    double reinforce_eta,
    uint32_t top_k,
    int32_t *out_indices,
    double *out_scores,
    double *out_v_blend,
    uint32_t *out_count
);

/* Failure Memory Bank (zero-decay invariant) */
int32_t asi_mf_commit_failure(
    AsiMfContext *ctx,
    const double *k_vec,
    const double *v_vec,
    uint32_t room_id,
    uint32_t scope_id,
    double severity
);

/* LADC Heat ODE + EVT-Universal + Activation Step */
int asi_mf_ladc_step(
    AsiMfContext *ctx,
    const double *raw_scores,
    uint32_t n_scores,
    uint32_t room_id,
    double theta_admit,
    double lambda_cool,
    double gamma_heat,
    double dt,
    double *out_heat,
    uint32_t *out_admitted_count,
    double *out_cal_scores
);

double asi_mf_activation_step(
    double active,
    double direct,
    double cue,
    double bias,
    double elapsed,
    double epsilon,
    double mu,
    double delta,
    double rho,
    double *out_latent
);

/* FUR Vectorized Update & Feedback v2 Bounded Credit */
int asi_mf_fur_update(
    AsiMfContext *ctx,
    int32_t slot_id,
    uint32_t actor_hash,
    double signal,
    int is_correctness_channel,
    double decay_gamma,
    double dt_hours,
    double rate,
    double *out_utility,
    double *out_bias
);

/* S-ELLA-Stream Spectral Independence & ELLA-only Truth Authority */
int asi_mf_ella_spectral_step(
    AsiMfContext *ctx,
    int32_t slot_id,
    const double *src_vec,
    uint32_t dim,
    int8_t polarity, /* +1 support, -1 refute */
    uint32_t n_iters,
    double tau_corr,
    double *out_r_eff,
    double *out_lambda_max,
    uint32_t *out_status
);

/* Phase C RM-04: Two-Layer Independence Bound M_eff = min(M_provenance, M_spectral) + Dual-Assessor Law */
int asi_mf_ella_observe_evidence(
    AsiMfContext *ctx,
    int32_t slot_id,
    const double *src_vec,
    uint32_t dim,
    int8_t polarity, /* +1 support, -1 refute */
    const uint8_t source_hash[32],
    const uint8_t parent_source_hash[32],
    const uint8_t assessor_hash[32],
    double tau_corr,
    double *out_m_eff,
    double *out_m_prov,
    double *out_m_spec,
    uint32_t *out_status
);

int asi_mf_ella_get_evidence_stats(
    const AsiMfContext *ctx,
    int32_t slot_id,
    uint32_t *out_n_units,
    uint32_t *out_n_distinct_sources,
    uint32_t *out_n_distinct_assessors
);

/* TR-CE Topic-Residual Conflict Energy */
double asi_mf_trce_conflict(
    AsiMfContext *ctx,
    const double *k_a,
    const double *v_a,
    const double *k_b,
    const double *v_b,
    const double *u_subj_k, /* optional [d_k * r_s] */
    uint32_t r_s,
    const double *u_topic_v, /* optional [d_v * r_t] */
    uint32_t r_t,
    int32_t slot_a,
    int32_t slot_b
);

/* Phase C RM-05: Factored Proposition Storage & TR-CE v2 Conflict Detector */
int asi_mf_set_slot_proposition(
    AsiMfContext *ctx,
    int32_t slot_id,
    const uint8_t prop_slot_hash[32],
    const uint8_t prop_value_hash[32],
    int8_t prop_polarity
);

double asi_mf_trce_conflict_v2(
    AsiMfContext *ctx,
    int32_t slot_a,
    int32_t slot_b,
    int *out_is_conflict
);

/* Sparse CSR Pairing Operator + SHA-256 Tie-Break + Token Budget */
int asi_mf_set_csr_graph(
    AsiMfContext *ctx,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const double *vals,
    const uint8_t *edge_types,
    uint32_t n_rows,
    uint32_t nnz
);

int asi_mf_csr_pairing_select(
    AsiMfContext *ctx,
    const double *q_ctx,
    int32_t seed_slot,
    uint32_t allowed_room_mask,
    const double *B_pair, /* [d_ctx * d_k] */
    const uint32_t *token_costs,
    uint32_t token_budget,
    double w_adj,
    double w_bilin,
    double w_fur,
    double w_heat,
    int32_t *out_selected,
    uint32_t *out_count
);

/* H-MoP-LTM Hierarchical Mixture of Ridge Projectors + 3-Stage Consolidation */
int asi_mf_hmop_fit(
    AsiMfContext *ctx,
    uint32_t n_leaves,
    const double *centroids, /* [n_leaves * d_k] */
    const double *W_leaves,  /* [n_leaves * d_k * d_v] */
    uint32_t leaf_cap
);

int asi_mf_hmop_ltm_query(
    AsiMfContext *ctx,
    const double *q_vec,
    double *out_v,
    uint32_t *out_leaf_id
);

/* Non-Weight Control-Plane Domain Receipt Emitters (called on genuine commits/ops) */
void asi_mf_emit_domain_receipt(
    AsiMfContext *ctx,
    uint32_t domain_id,
    uint32_t op_code,
    int32_t slot_id,
    uint32_t room_id,
    uint32_t scope_id,
    double metric_a,
    double metric_b,
    double metric_c,
    const uint8_t *target_sha256_opt
);

/* Multi-Brain ASI C Probe, Routing, Latent Transport & Verification Gate */
int asi_mf_multi_brain_orchestrate(
    AsiMfContext *ctx,
    const double *latent_in,
    uint32_t dim,
    const double *brain_protos, /* [n_brains * dim] */
    const double *brain_W,      /* [n_brains * dim * dim] */
    uint32_t n_brains,
    uint32_t target_brain,
    double *out_latent,
    uint32_t *out_routed_brain,
    int *out_verified
);

/* Out-of-Band Physical Integrity Audit (Read-Only over weights; logs receipt only to receipt ring) */
int asi_mf_audit_integrity(
    AsiMfContext *ctx,
    int emit_receipt,
    uint8_t out_bank_sha256[32],
    uint32_t *out_bad_slots
);

/* ASI v2 Page-Aligned Cartridge Pack / Load / Tamper Validation */
int asi_mf_pack_asi_v2(
    const AsiMfContext *ctx,
    const char *out_path,
    int inject_legacy_bytecode_test
);

int asi_mf_load_asi_v2(
    const char *in_path,
    AsiMfContext **out_ctx,
    char *err_buf,
    size_t err_cap
);

/* Phase A Complete Persistence, Sidecar Binding & Unified Tail-Append .asi API */
void asi_mf_set_base_weights_sha256(AsiMfContext *ctx, const uint8_t sha256[32]);
int asi_mf_get_base_weights_sha256(const AsiMfContext *ctx, uint8_t out_sha256[32]);
int64_t asi_mf_get_clock_ns(const AsiMfContext *ctx);
int asi_mf_pack_asi_v1_compat(const AsiMfContext *ctx, const char *out_path);
int asi_mf_compute_model_weights_sha256(
    const char *model_asi_path,
    uint8_t out_sha256[32],
    char *err_buf,
    size_t err_cap
);
int asi_mf_verify_sidecar_binding(
    const AsiMfContext *ctx,
    const char *base_model_asi,
    char *err_buf,
    size_t err_cap
);
int asi_mf_pack_tail_into_unified_asi(
    const char *base_model_asi,
    const AsiMfContext *ctx,
    const char *out_unified_asi,
    char *err_buf,
    size_t err_cap
);
int asi_mf_pack_tail_into_unified_asi_ex(
    const char *base_model_asi,
    const AsiMfContext *ctx,
    const char *out_unified_asi,
    int verify_full_weights,
    char *err_buf,
    size_t err_cap
);

/* Read-Only Neural Inspection Getters (Phase B interface; zero state mutation) */
int asi_mf_get_dims(
    const AsiMfContext *ctx,
    uint32_t *out_n_slots,
    uint32_t *out_n_fail,
    uint32_t *out_d_k,
    uint32_t *out_d_v
);
const double *asi_mf_get_slot_v(const AsiMfContext *ctx, int32_t slot_id);
int asi_mf_get_slot_epistemic(
    const AsiMfContext *ctx,
    int32_t slot_id,
    uint32_t *out_flags,
    uint32_t *out_room,
    uint32_t *out_scope,
    double *out_confidence,
    double *out_decay_rate,
    int32_t *out_access_count,
    int64_t *out_last_accessed_ns,
    uint32_t *out_ella_status,
    double *out_fur_u
);
int asi_mf_get_fail_slot(
    const AsiMfContext *ctx,
    int32_t fail_id,
    const double **out_k,
    const double **out_v,
    uint32_t *out_room,
    uint32_t *out_scope,
    double *out_severity
);

/* D-005 Portable .asi 0x03 State: Lifecycle, Reflections, Conflict Decisions, Finalized Lobby Decisions */
typedef enum {
    ASI_MF_LIFE_ACTIVE     = 0,
    ASI_MF_LIFE_DORMANT    = 1,
    ASI_MF_LIFE_ARCHIVED   = 2,
    ASI_MF_LIFE_DEPRECATED = 3,
    ASI_MF_LIFE_SUPERSEDED = 4,
} AsiMfLifecycleState;

typedef enum {
    ASI_MF_CONF_OPEN          = 0,
    ASI_MF_CONF_INVESTIGATING = 1,
    ASI_MF_CONF_RESOLVED      = 2,
    ASI_MF_CONF_ACCEPTED_BOTH = 3,
    ASI_MF_CONF_SUPERSEDED    = 4,
} AsiMfConflictDecisionStatus;

typedef struct {
    uint32_t reflection_id;
    int32_t  target_slot_id;
    uint32_t trigger_kind;
    uint32_t reserved;
    int64_t  created_at_ns;
    double   confidence;
    uint8_t  summary_hash[32];
    uint8_t  author_hash[32];
} AsiMfReflectionRecord;

typedef struct {
    uint32_t decision_id;
    int32_t  slot_a;
    int32_t  slot_b;
    uint32_t status; /* AsiMfConflictDecisionStatus */
    int32_t  winner_slot;
    uint32_t reserved;
    int64_t  decided_at_ns;
    uint8_t  assessor_hash[32];
    uint8_t  rationale_hash[32];
} AsiMfConflictDecision;

typedef struct {
    uint32_t decision_id;
    int32_t  promoted_slot_id;
    uint32_t room_id;
    uint32_t scope_id;
    uint32_t corroborations;
    uint32_t reserved;
    int64_t  finalized_at_ns;
    uint8_t  board_hash[32];
    uint8_t  decision_hash[32];
    uint8_t  author_hash[32];
} AsiMfLobbyDecision;

int asi_mf_set_slot_lifecycle(AsiMfContext *ctx, int32_t slot_id, uint32_t lifecycle_state);
int asi_mf_get_slot_lifecycle(const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_lifecycle_state);

int32_t asi_mf_record_reflection(
    AsiMfContext *ctx,
    int32_t target_slot_id,
    uint32_t trigger_kind,
    int64_t created_at_ns,
    double confidence,
    const uint8_t summary_hash[32],
    const uint8_t author_hash[32]
);
uint32_t asi_mf_get_reflection_count(const AsiMfContext *ctx);
int asi_mf_get_reflection(const AsiMfContext *ctx, uint32_t idx, AsiMfReflectionRecord *out_rec);

int32_t asi_mf_record_conflict_decision(
    AsiMfContext *ctx,
    int32_t slot_a,
    int32_t slot_b,
    uint32_t status,
    int32_t winner_slot,
    int64_t decided_at_ns,
    const uint8_t assessor_hash[32],
    const uint8_t rationale_hash[32]
);
uint32_t asi_mf_get_conflict_decision_count(const AsiMfContext *ctx);
int asi_mf_get_conflict_decision(const AsiMfContext *ctx, uint32_t idx, AsiMfConflictDecision *out_dec);

int asi_mf_conflict_open(
    AsiMfContext *ctx,
    int32_t slot_a,
    int32_t slot_b,
    const uint8_t assessor_hash[32],
    const uint8_t rationale_hash[32],
    int64_t now_ns,
    uint32_t *out_decision_id
);
int asi_mf_conflict_transition(
    AsiMfContext *ctx,
    uint32_t decision_id,
    AsiMfConflictDecisionStatus next_status,
    int32_t winner_slot,
    const uint8_t assessor_hash[32],
    const uint8_t rationale_hash[32],
    int64_t now_ns
);

int32_t asi_mf_record_lobby_decision(
    AsiMfContext *ctx,
    int32_t promoted_slot_id,
    uint32_t room_id,
    uint32_t scope_id,
    uint32_t corroborations,
    int64_t finalized_at_ns,
    const uint8_t board_hash[32],
    const uint8_t decision_hash[32],
    const uint8_t author_hash[32]
);
uint32_t asi_mf_get_lobby_decision_count(const AsiMfContext *ctx);
int asi_mf_get_lobby_decision(const AsiMfContext *ctx, uint32_t idx, AsiMfLobbyDecision *out_dec);

/* Read-Only Native Receipt Ring (strictly zero weight mutation) */
uint64_t asi_mf_receipt_count(const AsiMfContext *ctx);
uint32_t asi_mf_read_receipts(
    const AsiMfContext *ctx,
    uint64_t after_seq,
    AsiMfReceipt *out_buf,
    uint32_t max_count
);

/* ============================================================================
 * Step A: Native PROTO_1x16 + Typed48 (ASIMF002, zero text/token-IDs stored)
 * ============================================================================ */
typedef enum {
    ASI_MF_TYPED_NONE         = 0,
    ASI_MF_TYPED_ID_CODE      = 1,
    ASI_MF_TYPED_DATE         = 2,
    ASI_MF_TYPED_NUMERIC_UNIT = 3,
    ASI_MF_TYPED_LOCATION     = 4,
    ASI_MF_TYPED_OP_PAIR      = 5,
} AsiMfTypedKind;

typedef enum {
    ASI_MF_UNIT_NONE    = 0,
    ASI_MF_UNIT_WATTS   = 1,
    ASI_MF_UNIT_MINUTES = 2,
    ASI_MF_UNIT_KHZ     = 3,
    ASI_MF_UNIT_PORT    = 4,
} AsiMfTypedUnit;

typedef struct {
    uint8_t  type_tag;      /* AsiMfTypedKind */
    uint8_t  unit_enum;     /* AsiMfTypedUnit */
    uint16_t year;
    uint8_t  month;
    uint8_t  day;
    uint8_t  sym_len_1;
    uint8_t  sym_len_2;
    float    num_val;
    uint8_t  packed_sym[36]; /* 6-bit rad64 packed canonical symbol/ID (0=' ', up to 48 chars) */
} AsiMfTypedSlot;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(AsiMfTypedSlot) == 48, "AsiMfTypedSlot must be exactly 48 bytes");
#endif

int asi_mf_set_proto_codebook(AsiMfContext *ctx, uint32_t k_centroids, uint32_t dim, const float *codebook_f32);
int asi_mf_get_proto_codebook(const AsiMfContext *ctx, uint32_t *out_k, uint32_t *out_dim, const float **out_codebook_f32);
int asi_mf_slot_set_typed(AsiMfContext *ctx, int32_t slot_id, const AsiMfTypedSlot *typed);
int asi_mf_slot_set_typed_deferred(AsiMfContext *ctx, int32_t slot_id, const AsiMfTypedSlot *typed);
int asi_mf_slot_get_typed(const AsiMfContext *ctx, int32_t slot_id, AsiMfTypedSlot *out_typed);
int asi_mf_slot_set_proto_codes(AsiMfContext *ctx, int32_t slot_id, uint32_t n_tokens, const uint16_t *codes_u16);
int asi_mf_slot_set_proto_codes_deferred(AsiMfContext *ctx, int32_t slot_id, uint32_t n_tokens, const uint16_t *codes_u16);
int asi_mf_slot_get_proto_codes(const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_n_tokens, const uint16_t **out_codes_u16);

#ifdef __cplusplus
}
#endif

#endif /* ASI_MEMORY_FABRIC_H */
