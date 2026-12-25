#define _POSIX_C_SOURCE 200809L
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ASI_MF_ELLA_HASH_CAP 32u

#define ASI_MF_MAX_ROOMS 8u
#define ASI_MF_FAIL_CAP 1024u
#define ASI_MF_ELLA_K_MAX 32u

struct AsiMfContext {
    uint32_t capacity;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t d_ctx;
    uint32_t ella_k_dim;
    uint32_t n_slots;

    uint64_t commit_seq;
    uint64_t snapshot_epoch;
    int64_t  clock_ns;
    uint8_t  bank_sha256[32];

    /* Weight-resident dense associative memory */
    double  *K;
    double  *V;

    /* Dedicated zero-decay Failure bank */
    uint32_t fail_cap;
    uint32_t n_fail_slots;
    double  *K_fail;
    double  *V_fail;
    double  *fail_severity;
    uint32_t *fail_room;
    uint32_t *fail_scope;

    /* H-MoP-LTM centroids and leaf Ridge matrices */
    uint32_t n_ltm_leaves;
    uint32_t ltm_leaf_cap;
    double  *ltm_centroids; /* [n_ltm_leaves * d_k] */
    double  *ltm_W;         /* [n_ltm_leaves * d_v * d_k] row-major per leaf */

    /* Sparse CSR contextual adjacency matrix P_C */
    uint32_t csr_rows;
    uint32_t csr_nnz;
    int32_t *csr_row_ptr;
    int32_t *csr_col_idx;
    double  *csr_vals;
    uint8_t *csr_edge_types;

    /* Contiguous parallel auxiliary state tensors */
    uint32_t *slot_flags;
    uint32_t *slot_room;
    uint32_t *slot_scope;
    uint32_t *slot_type;
    uint32_t *slot_stage;
    int32_t  *supersedes_slot;
    int32_t  *superseded_by;
    double   *gamma_gate;
    double   *confidence;
    double   *decay_rate;
    int32_t  *access_count;
    int64_t  *created_at_ns;
    int64_t  *valid_from_ns;
    int64_t  *valid_until_ns;
    int64_t  *last_accessed_ns;

    /* Contiguous FUR + Feedback v2 tensors */
    double   *fur_P;
    double   *fur_N_eff;
    double   *fur_U;
    double   *fur_W;
    double   *fur_credit_bias;
    double   *fur_last_hours;
    uint32_t *fur_last_actor;

    /* Contiguous S-ELLA-Stream covariance & verdict state */
    double   *ella_cov;       /* [cap * ella_k_dim * ella_k_dim] */
    double   *ella_pos_mass;
    double   *ella_neg_mass;
    double   *ella_r_eff;
    double   *ella_lambda_max;
    uint32_t *ella_status;

    /* Per-room LADC thermodynamic Heat */
    double    ladc_heat[ASI_MF_MAX_ROOMS];

    /* Cryptographic provenance per slot */
    uint8_t  *slot_sha256;    /* [cap * 32] */

    /* Read-only circular execution receipt ring */
    AsiMfReceipt *receipts;
    uint32_t receipt_cap;
    uint64_t receipt_seq;

    /* Base 0x02 weights binding */
    uint8_t  base_weights_sha256[32];
    int      has_base_weights_sha256;

    /* Quantization & Cold O_DIRECT storage */
    AsiMfEncoding encoding;
    uint32_t candidate_limit;
    size_t   k_q_bytes;
    size_t   v_q_bytes;
    uint8_t *K_q;
    uint8_t *V_q;
    uint32_t sketch_words;
    uint64_t *K_sketch;
    int      is_cold;
    int      o_direct_active;
    int      cold_fd;
    char     cold_path[512];
    uint64_t last_odirect_reads;

    /* Phase C ELLA provenance & TR-CE v2 propositions */
    uint8_t *ella_roots;      /* [cap * ASI_MF_ELLA_HASH_CAP * 32] */
    uint32_t *ella_update_cnt;
    uint32_t *ella_root_cnt;
    uint8_t *ella_assessors;  /* [cap * ASI_MF_ELLA_HASH_CAP * 32] */
    uint32_t *ella_assessor_cnt;
    uint8_t *prop_slot_hash;  /* [cap * 32] */
    uint8_t *prop_val_hash;   /* [cap * 32] */
    int8_t  *prop_polarity;   /* [cap] */
    uint8_t *has_prop;        /* [cap] */

    /* D-005 Portable State */
    uint32_t *slot_lifecycle;
    AsiMfReflectionRecord *reflections;
    uint32_t n_reflections;
    uint32_t reflection_cap;
    AsiMfConflictDecision *conflict_decisions;
    uint32_t n_conflict_decisions;
    uint32_t conflict_decision_cap;
    AsiMfLobbyDecision *lobby_decisions;
    uint32_t n_lobby_decisions;
    uint32_t lobby_decision_cap;

    /* Step A: Native PROTO_1x16 + Typed48 */
    uint32_t proto_k;
    uint32_t proto_dim;
    float   *proto_codebook;  /* [proto_k * proto_dim] */
    AsiMfTypedSlot *typed_slots; /* [cap] */
    uint8_t  *has_typed;      /* [cap] */
    uint32_t *proto_n_tokens; /* [cap] */
    uint16_t **proto_codes;   /* [cap] */
};


static uint64_t mf_crc64_ecma(const uint8_t *data, size_t len) {
    return asi_crc64_ecma(data, len);
}
static inline void put_u32_le(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline uint32_t get_u32_le(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline void put_u64_le(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline uint64_t get_u64_le(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static int mf_pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, p + got, len - got, (off_t)(off + got));
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int mf_pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = pwrite(fd, p + sent, len - sent, (off_t)(off + sent));
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        sent += (size_t)w;
    }
    return 0;
}

static int64_t current_clock_ns(const AsiMfContext *ctx)
{
    if (ctx && ctx->clock_ns > 0)
        return ctx->clock_ns;
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0)
        return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
    return 1700000000000000000LL;
}

static double dot_f64(const double *a, const double *b, uint32_t d)
{
    double s = 0.0;
    for (uint32_t i = 0; i < d; i++)
        s += a[i] * b[i];
    return s;
}

static double norm_f64(const double *a, uint32_t d)
{
    return sqrt(fmax(dot_f64(a, a, d), 0.0));
}

static double cosine_f64(const double *a, const double *b, uint32_t d)
{
    double na = norm_f64(a, d);
    double nb = norm_f64(b, d);
    if (na < 1e-12 || nb < 1e-12)
        return 0.0;
    double c = dot_f64(a, b, d) / (na * nb);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return c;
}

static void recompute_bank_sha256(AsiMfContext *ctx)
{
    if (!ctx)
        return;
    AsiSha256Ctx h;
    asi_sha256_init(&h);
    asi_sha256_update(&h, &ctx->d_k, sizeof(ctx->d_k));
    asi_sha256_update(&h, &ctx->d_v, sizeof(ctx->d_v));
    asi_sha256_update(&h, &ctx->n_slots, sizeof(ctx->n_slots));
    asi_sha256_update(&h, &ctx->n_fail_slots, sizeof(ctx->n_fail_slots));
    asi_sha256_update(&h, &ctx->commit_seq, sizeof(ctx->commit_seq));
    asi_sha256_update(&h, &ctx->encoding, sizeof(ctx->encoding));
    if (ctx->n_slots > 0)
    {
        size_t n = (size_t)ctx->n_slots;
        if (ctx->encoding == ASI_MF_FP64) {
            asi_sha256_update(&h, ctx->K, n * ctx->d_k * sizeof(double));
            asi_sha256_update(&h, ctx->V, n * ctx->d_v * sizeof(double));
        } else if (!ctx->is_cold && ctx->K_q && ctx->V_q) {
            asi_sha256_update(&h, ctx->K_q, n * ctx->k_q_bytes);
            asi_sha256_update(&h, ctx->V_q, n * ctx->v_q_bytes);
        }
        asi_sha256_update(&h, ctx->slot_flags, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->slot_room, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->slot_scope, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->slot_type, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->slot_stage, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->supersedes_slot, n * sizeof(int32_t));
        asi_sha256_update(&h, ctx->superseded_by, n * sizeof(int32_t));
        asi_sha256_update(&h, ctx->gamma_gate, n * sizeof(double));
        asi_sha256_update(&h, ctx->confidence, n * sizeof(double));
        asi_sha256_update(&h, ctx->decay_rate, n * sizeof(double));
        asi_sha256_update(&h, ctx->access_count, n * sizeof(int32_t));
        asi_sha256_update(&h, ctx->created_at_ns, n * sizeof(int64_t));
        asi_sha256_update(&h, ctx->valid_from_ns, n * sizeof(int64_t));
        asi_sha256_update(&h, ctx->valid_until_ns, n * sizeof(int64_t));
        asi_sha256_update(&h, ctx->fur_U, n * sizeof(double));
        asi_sha256_update(&h, ctx->fur_credit_bias, n * sizeof(double));
        asi_sha256_update(&h, ctx->ella_status, n * sizeof(uint32_t));
        asi_sha256_update(&h, ctx->ella_r_eff, n * sizeof(double));
        asi_sha256_update(&h, ctx->slot_sha256, n * 32u);
    }
    if (ctx->n_fail_slots > 0)
    {
        size_t nf = (size_t)ctx->n_fail_slots;
        asi_sha256_update(&h, ctx->K_fail, nf * ctx->d_k * sizeof(double));
        asi_sha256_update(&h, ctx->V_fail, nf * ctx->d_v * sizeof(double));
        asi_sha256_update(&h, ctx->fail_severity, nf * sizeof(double));
    }
    asi_sha256_update(&h, ctx->ladc_heat, sizeof(ctx->ladc_heat));
    int has_d005 = (ctx->n_reflections > 0 || ctx->n_conflict_decisions > 0 || ctx->n_lobby_decisions > 0);
    if (!has_d005 && ctx->slot_lifecycle && ctx->n_slots > 0) {
        for (uint32_t i = 0; i < ctx->n_slots; ++i) {
            if (ctx->slot_lifecycle[i] != 0u) { has_d005 = 1; break; }
        }
    }
    if (has_d005) {
        if (ctx->n_slots > 0 && ctx->slot_lifecycle)
            asi_sha256_update(&h, ctx->slot_lifecycle, (size_t)ctx->n_slots * sizeof(uint32_t));
        if (ctx->n_reflections > 0 && ctx->reflections)
            asi_sha256_update(&h, ctx->reflections, (size_t)ctx->n_reflections * sizeof(AsiMfReflectionRecord));
        if (ctx->n_conflict_decisions > 0 && ctx->conflict_decisions)
            asi_sha256_update(&h, ctx->conflict_decisions, (size_t)ctx->n_conflict_decisions * sizeof(AsiMfConflictDecision));
        if (ctx->n_lobby_decisions > 0 && ctx->lobby_decisions)
            asi_sha256_update(&h, ctx->lobby_decisions, (size_t)ctx->n_lobby_decisions * sizeof(AsiMfLobbyDecision));
    }
    if (ctx->proto_k > 0 && ctx->proto_codebook) {
        asi_sha256_update(&h, &ctx->proto_k, sizeof(ctx->proto_k));
        asi_sha256_update(&h, &ctx->proto_dim, sizeof(ctx->proto_dim));
        asi_sha256_update(&h, ctx->proto_codebook, (size_t)ctx->proto_k * ctx->proto_dim * sizeof(float));
    }
    if (ctx->n_slots > 0 && ctx->has_typed && ctx->typed_slots) {
        int any_t = 0;
        for (uint32_t i = 0; i < ctx->n_slots; ++i) if (ctx->has_typed[i]) { any_t = 1; break; }
        if (any_t) {
            asi_sha256_update(&h, ctx->has_typed, (size_t)ctx->n_slots);
            asi_sha256_update(&h, ctx->typed_slots, (size_t)ctx->n_slots * sizeof(AsiMfTypedSlot));
        }
    }
    if (ctx->n_slots > 0 && ctx->proto_n_tokens && ctx->proto_codes) {
        int any_p = 0;
        for (uint32_t i = 0; i < ctx->n_slots; ++i) if (ctx->proto_n_tokens[i] > 0) { any_p = 1; break; }
        if (any_p) {
            asi_sha256_update(&h, ctx->proto_n_tokens, (size_t)ctx->n_slots * sizeof(uint32_t));
            for (uint32_t i = 0; i < ctx->n_slots; ++i) {
                if (ctx->proto_n_tokens[i] > 0 && ctx->proto_codes[i])
                    asi_sha256_update(&h, ctx->proto_codes[i], (size_t)ctx->proto_n_tokens[i] * sizeof(uint16_t));
            }
        }
    }
    asi_sha256_final(&h, ctx->bank_sha256);
}

static void record_receipt_internal(
    AsiMfContext *ctx,
    uint32_t domain_id,
    uint32_t op_code,
    int32_t slot_id,
    uint32_t room_id,
    uint32_t scope_id,
    double m_a,
    double m_b,
    double m_c,
    const uint8_t *target_sha256_opt
)
{
    if (!ctx || !ctx->receipts || ctx->receipt_cap == 0)
        return;
    ctx->receipt_seq += 1u;
    uint32_t idx = (uint32_t)((ctx->receipt_seq - 1u) % ctx->receipt_cap);
    AsiMfReceipt *r = &ctx->receipts[idx];
    memset(r, 0, sizeof(*r));
    r->seq_no = ctx->receipt_seq;
    r->timestamp_ns = (uint64_t)current_clock_ns(ctx);
    r->domain_id = domain_id;
    r->op_code = op_code;
    r->slot_id = slot_id;
    r->room_id = room_id;
    r->scope_id = scope_id;
    r->flags = (slot_id >= 0 && (uint32_t)slot_id < ctx->n_slots) ? ctx->slot_flags[slot_id] : 0u;
    r->metric_a = m_a;
    r->metric_b = m_b;
    r->metric_c = m_c;
    if (target_sha256_opt)
        memcpy(r->target_sha256, target_sha256_opt, 32u);
    else if (slot_id >= 0 && (uint32_t)slot_id < ctx->n_slots)
        memcpy(r->target_sha256, &ctx->slot_sha256[(size_t)slot_id * 32u], 32u);
    memcpy(r->bank_sha256, ctx->bank_sha256, 32u);
}

static int ensure_ella_buffers(AsiMfContext *ctx)
{
    if (!ctx)
        return -1;
    size_t cap = (size_t)ctx->capacity;
    if (!ctx->ella_roots) {
        ctx->ella_roots = (uint8_t *)calloc(cap * ASI_MF_ELLA_HASH_CAP * 32u, 1u);
        if (!ctx->ella_roots) return -1;
    }
    if (!ctx->ella_assessors) {
        ctx->ella_assessors = (uint8_t *)calloc(cap * ASI_MF_ELLA_HASH_CAP * 32u, 1u);
        if (!ctx->ella_assessors) return -1;
    }
    if (!ctx->ella_cov) {
        ctx->ella_cov = (double *)calloc(cap * ctx->ella_k_dim * ctx->ella_k_dim, sizeof(double));
        if (!ctx->ella_cov) return -1;
    }
    return 0;
}

static AsiMfContext *mf_create_internal(uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx,
                                        uint32_t receipt_cap, AsiMfEncoding encoding, uint32_t candidate_limit, int is_cold)
{
    if (capacity == 0 || d_k == 0 || d_v == 0 || d_ctx == 0)
        return NULL;
    if (receipt_cap == 0)
        receipt_cap = 4096u;
    AsiMfContext *ctx = (AsiMfContext *)calloc(1u, sizeof(AsiMfContext));
    if (!ctx)
        return NULL;

    ctx->capacity = capacity;
    ctx->d_k = d_k;
    ctx->d_v = d_v;
    ctx->d_ctx = d_ctx;
    ctx->ella_k_dim = (d_k <= ASI_MF_ELLA_K_MAX) ? d_k : ASI_MF_ELLA_K_MAX;
    ctx->fail_cap = ASI_MF_FAIL_CAP;
    ctx->receipt_cap = receipt_cap;
    ctx->encoding = encoding;
    ctx->candidate_limit = candidate_limit;
    ctx->is_cold = is_cold;
    ctx->cold_fd = -1;

    size_t cap = (size_t)capacity;
    if (encoding == ASI_MF_FP64) {
        ctx->K = (double *)calloc(cap * d_k, sizeof(double));
        ctx->V = (double *)calloc(cap * d_v, sizeof(double));
    } else {
        ctx->k_q_bytes = asi_mf_quant_bytes(encoding, d_k);
        ctx->v_q_bytes = asi_mf_quant_bytes(encoding, d_v);
        if (!is_cold) {
            ctx->K_q = (uint8_t *)calloc(cap, ctx->k_q_bytes);
            ctx->V_q = (uint8_t *)calloc(cap, ctx->v_q_bytes);
        }
    }
    ctx->sketch_words = (d_k + 63u) / 64u;
    ctx->K_sketch = (uint64_t *)calloc(cap * (size_t)ctx->sketch_words * 2u, sizeof(uint64_t));

    ctx->ella_roots = NULL; /* lazy-allocated on first ELLA/provenance use */
    ctx->ella_update_cnt = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->ella_root_cnt = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->ella_assessors = NULL; /* lazy-allocated on first ELLA/provenance use */
    ctx->ella_assessor_cnt = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->prop_slot_hash = (uint8_t *)calloc(cap * 32u, 1u);
    ctx->prop_val_hash = (uint8_t *)calloc(cap * 32u, 1u);
    ctx->prop_polarity = (int8_t *)calloc(cap, 1u);
    ctx->has_prop = (uint8_t *)calloc(cap, 1u);
    ctx->slot_lifecycle = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->typed_slots = (AsiMfTypedSlot *)calloc(cap, sizeof(AsiMfTypedSlot));
    ctx->has_typed = (uint8_t *)calloc(cap, 1u);
    ctx->proto_n_tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->proto_codes = (uint16_t **)calloc(cap, sizeof(uint16_t *));
    ctx->K_fail = (double *)calloc((size_t)ctx->fail_cap * d_k, sizeof(double));
    ctx->V_fail = (double *)calloc((size_t)ctx->fail_cap * d_v, sizeof(double));
    ctx->fail_severity = (double *)calloc(ctx->fail_cap, sizeof(double));
    ctx->fail_room = (uint32_t *)calloc(ctx->fail_cap, sizeof(uint32_t));
    ctx->fail_scope = (uint32_t *)calloc(ctx->fail_cap, sizeof(uint32_t));

    ctx->slot_flags = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->slot_room = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->slot_scope = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->slot_type = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->slot_stage = (uint32_t *)calloc(cap, sizeof(uint32_t));
    ctx->supersedes_slot = (int32_t *)malloc(cap * sizeof(int32_t));
    ctx->superseded_by = (int32_t *)malloc(cap * sizeof(int32_t));
    ctx->gamma_gate = (double *)calloc(cap, sizeof(double));
    ctx->confidence = (double *)calloc(cap, sizeof(double));
    ctx->decay_rate = (double *)calloc(cap, sizeof(double));
    ctx->access_count = (int32_t *)calloc(cap, sizeof(int32_t));
    ctx->created_at_ns = (int64_t *)calloc(cap, sizeof(int64_t));
    ctx->valid_from_ns = (int64_t *)calloc(cap, sizeof(int64_t));
    ctx->valid_until_ns = (int64_t *)calloc(cap, sizeof(int64_t));
    ctx->last_accessed_ns = (int64_t *)calloc(cap, sizeof(int64_t));

    ctx->fur_P = (double *)calloc(cap, sizeof(double));
    ctx->fur_N_eff = (double *)calloc(cap, sizeof(double));
    ctx->fur_U = (double *)calloc(cap, sizeof(double));
    ctx->fur_W = (double *)calloc(cap, sizeof(double));
    ctx->fur_credit_bias = (double *)calloc(cap, sizeof(double));
    ctx->fur_last_hours = (double *)calloc(cap, sizeof(double));
    ctx->fur_last_actor = (uint32_t *)calloc(cap, sizeof(uint32_t));

    ctx->ella_cov = NULL; /* lazy-allocated on first ELLA spectral step */
    ctx->ella_pos_mass = (double *)calloc(cap, sizeof(double));
    ctx->ella_neg_mass = (double *)calloc(cap, sizeof(double));
    ctx->ella_r_eff = (double *)calloc(cap, sizeof(double));
    ctx->ella_lambda_max = (double *)calloc(cap, sizeof(double));
    ctx->ella_status = (uint32_t *)calloc(cap, sizeof(uint32_t));

    ctx->slot_sha256 = (uint8_t *)calloc(cap * 32u, sizeof(uint8_t));
    ctx->receipts = (AsiMfReceipt *)calloc(receipt_cap, sizeof(AsiMfReceipt));

    if (((encoding == ASI_MF_FP64) && (!ctx->K || !ctx->V)) ||
        ((encoding != ASI_MF_FP64 && !is_cold) && (!ctx->K_q || !ctx->V_q)) ||
        !ctx->K_fail || !ctx->V_fail || !ctx->slot_flags ||
        !ctx->supersedes_slot || !ctx->superseded_by || !ctx->fur_U ||
        !ctx->slot_sha256 || !ctx->receipts || !ctx->K_sketch || !ctx->slot_lifecycle ||
        !ctx->typed_slots || !ctx->has_typed || !ctx->proto_n_tokens || !ctx->proto_codes)
    {
        asi_mf_destroy(ctx);
        return NULL;
    }

    for (size_t i = 0; i < cap; i++)
    {
        ctx->supersedes_slot[i] = -1;
        ctx->superseded_by[i] = -1;
        ctx->fur_U[i] = 0.5; /* Neutral initial expectation */
        ctx->valid_from_ns[i] = INT64_MIN;
        ctx->valid_until_ns[i] = INT64_MAX;
    }
    for (uint32_t r = 0; r < ASI_MF_MAX_ROOMS; r++)
        ctx->ladc_heat[r] = 0.05;

    recompute_bank_sha256(ctx);
    return ctx;
}

AsiMfContext *asi_mf_create(uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx, uint32_t receipt_cap)
{
    return mf_create_internal(capacity, d_k, d_v, d_ctx, receipt_cap, ASI_MF_FP64, 0u, 0);
}

AsiMfContext *asi_mf_create_quantized(
    uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx,
    uint32_t receipt_cap, AsiMfEncoding encoding, uint32_t candidate_limit)
{
    return mf_create_internal(capacity, d_k, d_v, d_ctx, receipt_cap, encoding, candidate_limit, 0);
}

void asi_mf_destroy(AsiMfContext *ctx)
{
    if (!ctx)
        return;
    free(ctx->K); free(ctx->V);
    free(ctx->K_fail); free(ctx->V_fail); free(ctx->fail_severity);
    free(ctx->fail_room); free(ctx->fail_scope);
    free(ctx->ltm_centroids); free(ctx->ltm_W);
    free(ctx->csr_row_ptr); free(ctx->csr_col_idx); free(ctx->csr_vals); free(ctx->csr_edge_types);
    free(ctx->slot_flags); free(ctx->slot_room); free(ctx->slot_scope);
    free(ctx->slot_type); free(ctx->slot_stage);
    free(ctx->supersedes_slot); free(ctx->superseded_by);
    free(ctx->gamma_gate); free(ctx->confidence); free(ctx->decay_rate);
    free(ctx->access_count); free(ctx->created_at_ns);
    free(ctx->valid_from_ns); free(ctx->valid_until_ns); free(ctx->last_accessed_ns);
    free(ctx->fur_P); free(ctx->fur_N_eff); free(ctx->fur_U);
    free(ctx->fur_W); free(ctx->fur_credit_bias); free(ctx->fur_last_hours); free(ctx->fur_last_actor);
    free(ctx->ella_cov); free(ctx->ella_pos_mass); free(ctx->ella_neg_mass);
    free(ctx->ella_r_eff); free(ctx->ella_lambda_max); free(ctx->ella_status);
    free(ctx->slot_sha256); free(ctx->receipts);
    free(ctx->K_q); free(ctx->V_q); free(ctx->K_sketch);
    if (ctx->cold_fd >= 0) close(ctx->cold_fd);
    free(ctx->ella_roots); free(ctx->ella_update_cnt); free(ctx->ella_root_cnt);
    free(ctx->ella_assessors); free(ctx->ella_assessor_cnt);
    free(ctx->prop_slot_hash); free(ctx->prop_val_hash);
    free(ctx->prop_polarity); free(ctx->has_prop);
    free(ctx->slot_lifecycle);
    free(ctx->reflections); free(ctx->conflict_decisions); free(ctx->lobby_decisions);
    free(ctx->proto_codebook); free(ctx->typed_slots); free(ctx->has_typed);
    if (ctx->proto_codes) {
        for (uint32_t i = 0; i < ctx->capacity; ++i) free(ctx->proto_codes[i]);
        free(ctx->proto_codes);
    }
    free(ctx->proto_n_tokens);
    free(ctx);
}

void asi_mf_set_clock_ns(AsiMfContext *ctx, int64_t now_ns)
{
    if (ctx)
        ctx->clock_ns = now_ns;
}

int asi_mf_bank_sha256(const AsiMfContext *ctx, uint8_t out_sha256[32])
{
    if (!ctx || !out_sha256)
        return -1;
    memcpy(out_sha256, ctx->bank_sha256, 32u);
    return 0;
}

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
)
{
    if (!ctx || !k_vec || !v_vec)
        return -1;
    if (expected_cas_epoch != UINT64_MAX && expected_cas_epoch != ctx->commit_seq)
        return -2; /* CAS mismatch */
    if (ctx->n_slots >= ctx->capacity)
        return -3; /* Capacity exhausted */
    if (room_id >= ASI_MF_MAX_ROOMS || scope_id > ASI_MF_SCOPE_LILACORE)
        return -4;
    if (!isfinite(gamma_gate) || !isfinite(confidence) || !isfinite(decay_rate))
        return -5;
    for (uint32_t i = 0; i < ctx->d_k; i++)
        if (!isfinite(k_vec[i])) return -5;
    for (uint32_t i = 0; i < ctx->d_v; i++)
        if (!isfinite(v_vec[i])) return -5;

    if (supersedes_slot >= 0)
    {
        if ((uint32_t)supersedes_slot >= ctx->n_slots)
            return -6;
        if (ctx->superseded_by[supersedes_slot] >= 0)
            return -2; /* Linear supersession CAS conflict: already superseded */
    }

    uint32_t sid = ctx->n_slots;
    if (ctx->encoding == ASI_MF_FP64) {
        memcpy(&ctx->K[(size_t)sid * ctx->d_k], k_vec, ctx->d_k * sizeof(double));
        memcpy(&ctx->V[(size_t)sid * ctx->d_v], v_vec, ctx->d_v * sizeof(double));
    } else if (ctx->is_cold && ctx->cold_fd >= 0) {
        uint8_t *kq = (uint8_t *)malloc(ctx->k_q_bytes);
        uint8_t *vq = (uint8_t *)malloc(ctx->v_q_bytes);
        if (!kq || !vq) { free(kq); free(vq); return -1; }
        asi_mf_quant_pack(ctx->encoding, k_vec, ctx->d_k, kq);
        asi_mf_quant_pack(ctx->encoding, v_vec, ctx->d_v, vq);
        uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
        uint64_t off = 4096ULL + (uint64_t)sid * rec_sz;
        mf_pwrite_all(ctx->cold_fd, kq, ctx->k_q_bytes, off);
        mf_pwrite_all(ctx->cold_fd, vq, ctx->v_q_bytes, off + ctx->k_q_bytes);
        free(kq); free(vq);
    } else {
        asi_mf_quant_pack(ctx->encoding, k_vec, ctx->d_k, &ctx->K_q[(size_t)sid * ctx->k_q_bytes]);
        asi_mf_quant_pack(ctx->encoding, v_vec, ctx->d_v, &ctx->V_q[(size_t)sid * ctx->v_q_bytes]);
    }
    asi_mf_2bit_sketch(k_vec, ctx->d_k, &ctx->K_sketch[(size_t)sid * ctx->sketch_words * 2u]);

    uint32_t flags = ASI_MF_SLOT_ACTIVE;
    if (gamma_gate > 0.5)
        flags |= ASI_MF_SLOT_COMMITTED;
    if (mem_type == ASI_MF_TYPE_FAILURE)
    {
        flags |= ASI_MF_SLOT_FAILURE_BANK;
        decay_rate = 0.0; /* Failure bank zero-decay invariant */
    }
    if (mem_type == ASI_MF_TYPE_REFLECTIVE)
        flags |= ASI_MF_SLOT_REFLECTIVE;

    ctx->slot_flags[sid] = flags;
    ctx->slot_room[sid] = room_id;
    ctx->slot_scope[sid] = scope_id;
    ctx->slot_type[sid] = mem_type;
    ctx->slot_stage[sid] = stage_id;
    ctx->supersedes_slot[sid] = supersedes_slot;
    ctx->superseded_by[sid] = -1;
    ctx->gamma_gate[sid] = (gamma_gate > 0.5) ? 1.0 : 0.0;
    ctx->confidence[sid] = fmax(0.0, fmin(1.0, confidence));
    ctx->decay_rate[sid] = fmax(0.0, decay_rate);
    ctx->access_count[sid] = 0;
    ctx->created_at_ns[sid] = (created_at_ns > 0) ? created_at_ns : current_clock_ns(ctx);
    ctx->valid_from_ns[sid] = valid_from_ns;
    ctx->valid_until_ns[sid] = valid_until_ns;
    ctx->last_accessed_ns[sid] = ctx->created_at_ns[sid];
    ctx->ella_status[sid] = ASI_MF_ELLA_UNVERIFIED;

    if (supersedes_slot >= 0)
    {
        ctx->superseded_by[supersedes_slot] = (int32_t)sid;
        ctx->slot_flags[supersedes_slot] |= ASI_MF_SLOT_SUPERSEDED;
        ctx->slot_flags[supersedes_slot] &= ~ASI_MF_SLOT_ACTIVE;
    }

    AsiSha256Ctx sh;
    asi_sha256_init(&sh);
    asi_sha256_update(&sh, &sid, sizeof(sid));
    asi_sha256_update(&sh, k_vec, ctx->d_k * sizeof(double));
    asi_sha256_update(&sh, v_vec, ctx->d_v * sizeof(double));
    asi_sha256_update(&sh, &room_id, sizeof(room_id));
    asi_sha256_update(&sh, &scope_id, sizeof(scope_id));
    asi_sha256_update(&sh, &mem_type, sizeof(mem_type));
    asi_sha256_update(&sh, &ctx->created_at_ns[sid], sizeof(int64_t));
    asi_sha256_update(&sh, &ctx->valid_from_ns[sid], sizeof(int64_t));
    asi_sha256_update(&sh, &ctx->valid_until_ns[sid], sizeof(int64_t));
    if (supersedes_slot >= 0)
        asi_sha256_update(&sh, &ctx->slot_sha256[(size_t)supersedes_slot * 32u], 32u);
    asi_sha256_final(&sh, &ctx->slot_sha256[(size_t)sid * 32u]);

    if (out_slot_sha256)
        memcpy(out_slot_sha256, &ctx->slot_sha256[(size_t)sid * 32u], 32u);

    ctx->n_slots += 1u;
    ctx->commit_seq += 1u;
    ctx->snapshot_epoch += 1u;
    recompute_bank_sha256(ctx);

    record_receipt_internal(
        ctx, ASI_MF_DOM_WEIGHT_COMMIT,
        (gamma_gate > 0.5) ? 1u : 2u,
        (int32_t)sid, room_id, scope_id,
        ctx->confidence[sid], ctx->gamma_gate[sid], ctx->decay_rate[sid],
        &ctx->slot_sha256[(size_t)sid * 32u]
    );
    return (int32_t)sid;
}

int32_t asi_mf_commit_slot_deferred(
    AsiMfContext *ctx, const double *k_vec, const double *v_vec,
    uint32_t room_id, uint32_t scope_id, uint32_t mem_type, uint32_t stage_id,
    double gamma_gate, double confidence, double decay_rate,
    int64_t created_at_ns, int64_t valid_from_ns, int64_t valid_until_ns,
    int32_t supersedes_slot, uint64_t expected_cas_epoch, uint8_t out_slot_sha256[32])
{
    if (!ctx || !k_vec || !v_vec || ctx->n_slots >= ctx->capacity) return -1;
    if (expected_cas_epoch != UINT64_MAX && expected_cas_epoch != ctx->snapshot_epoch) return -2;
    uint32_t sid = ctx->n_slots;
    if (ctx->encoding == ASI_MF_FP64) {
        memcpy(&ctx->K[(size_t)sid * ctx->d_k], k_vec, ctx->d_k * sizeof(double));
        memcpy(&ctx->V[(size_t)sid * ctx->d_v], v_vec, ctx->d_v * sizeof(double));
    } else if (!ctx->is_cold && ctx->K_q && ctx->V_q) {
        asi_mf_quant_pack(ctx->encoding, k_vec, ctx->d_k, &ctx->K_q[(size_t)sid * ctx->k_q_bytes]);
        asi_mf_quant_pack(ctx->encoding, v_vec, ctx->d_v, &ctx->V_q[(size_t)sid * ctx->v_q_bytes]);
    }
    asi_mf_2bit_sketch(k_vec, ctx->d_k, &ctx->K_sketch[(size_t)sid * ctx->sketch_words * 2u]);
    ctx->slot_flags[sid] = ASI_MF_SLOT_ACTIVE | ((gamma_gate > 0.5) ? ASI_MF_SLOT_COMMITTED : 0u);
    ctx->slot_room[sid] = room_id;
    ctx->slot_scope[sid] = scope_id;
    ctx->slot_type[sid] = mem_type;
    ctx->slot_stage[sid] = stage_id;
    ctx->supersedes_slot[sid] = supersedes_slot;
    ctx->superseded_by[sid] = -1;
    ctx->gamma_gate[sid] = (gamma_gate > 0.5) ? 1.0 : 0.0;
    ctx->confidence[sid] = fmax(0.0, fmin(1.0, confidence));
    ctx->decay_rate[sid] = fmax(0.0, decay_rate);
    ctx->created_at_ns[sid] = (created_at_ns > 0) ? created_at_ns : current_clock_ns(ctx);
    ctx->valid_from_ns[sid] = valid_from_ns;
    ctx->valid_until_ns[sid] = valid_until_ns;
    ctx->last_accessed_ns[sid] = ctx->created_at_ns[sid];
    ctx->ella_status[sid] = ASI_MF_ELLA_UNVERIFIED;
    if (out_slot_sha256) memset(out_slot_sha256, 0, 32u);
    ctx->n_slots += 1u;
    ctx->commit_seq += 1u;
    ctx->snapshot_epoch += 1u;
    return (int32_t)sid;
}

int32_t asi_mf_commit_slot_cold_prepacked(
    AsiMfContext *ctx, const double *k_vec, const uint8_t *v_packed, const uint64_t *k_sketch_opt,
    uint32_t room_id, uint32_t scope_id, uint32_t mem_type, uint32_t stage_id,
    double gamma_gate, double confidence, double decay_rate,
    int64_t created_at_ns, int64_t valid_from_ns, int64_t valid_until_ns,
    int32_t supersedes_slot, uint64_t expected_cas_epoch, uint8_t out_slot_sha256[32])
{
    if (!ctx || !k_vec || !v_packed || ctx->n_slots >= ctx->capacity) return -1;
    if (expected_cas_epoch != UINT64_MAX && expected_cas_epoch != ctx->snapshot_epoch) return -2;
    uint32_t sid = ctx->n_slots;
    if (ctx->is_cold && ctx->cold_fd >= 0) {
        uint8_t *kq = (uint8_t *)malloc(ctx->k_q_bytes);
        if (!kq) return -1;
        asi_mf_quant_pack(ctx->encoding, k_vec, ctx->d_k, kq);
        uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
        uint64_t off = 4096ULL + (uint64_t)sid * rec_sz;
        mf_pwrite_all(ctx->cold_fd, kq, ctx->k_q_bytes, off);
        mf_pwrite_all(ctx->cold_fd, v_packed, ctx->v_q_bytes, off + ctx->k_q_bytes);
        free(kq);
    } else if (ctx->K_q && ctx->V_q) {
        asi_mf_quant_pack(ctx->encoding, k_vec, ctx->d_k, &ctx->K_q[(size_t)sid * ctx->k_q_bytes]);
        memcpy(&ctx->V_q[(size_t)sid * ctx->v_q_bytes], v_packed, ctx->v_q_bytes);
    }
    if (k_sketch_opt)
        memcpy(&ctx->K_sketch[(size_t)sid * ctx->sketch_words * 2u], k_sketch_opt, (size_t)ctx->sketch_words * 2u * sizeof(uint64_t));
    else
        asi_mf_2bit_sketch(k_vec, ctx->d_k, &ctx->K_sketch[(size_t)sid * ctx->sketch_words * 2u]);
    ctx->slot_flags[sid] = ASI_MF_SLOT_ACTIVE | ((gamma_gate > 0.5) ? ASI_MF_SLOT_COMMITTED : 0u);
    ctx->slot_room[sid] = room_id;
    ctx->slot_scope[sid] = scope_id;
    ctx->slot_type[sid] = mem_type;
    ctx->slot_stage[sid] = stage_id;
    ctx->supersedes_slot[sid] = supersedes_slot;
    ctx->superseded_by[sid] = -1;
    ctx->gamma_gate[sid] = (gamma_gate > 0.5) ? 1.0 : 0.0;
    ctx->confidence[sid] = fmax(0.0, fmin(1.0, confidence));
    ctx->decay_rate[sid] = fmax(0.0, decay_rate);
    ctx->created_at_ns[sid] = (created_at_ns > 0) ? created_at_ns : current_clock_ns(ctx);
    ctx->valid_from_ns[sid] = valid_from_ns;
    ctx->valid_until_ns[sid] = valid_until_ns;
    ctx->last_accessed_ns[sid] = ctx->created_at_ns[sid];
    ctx->ella_status[sid] = ASI_MF_ELLA_UNVERIFIED;
    if (out_slot_sha256) memset(out_slot_sha256, 0, 32u);
    ctx->n_slots += 1u;
    ctx->commit_seq += 1u;
    ctx->snapshot_epoch += 1u;
    return (int32_t)sid;
}

int asi_mf_finalize_batch(AsiMfContext *ctx, uint32_t n_added, int32_t last_slot_id, uint32_t last_room_id, uint32_t last_scope_id)
{
    if (!ctx) return -1;
    recompute_bank_sha256(ctx);
    record_receipt_internal(ctx, ASI_MF_DOM_WEIGHT_COMMIT, 2u, last_slot_id, last_room_id, last_scope_id, (double)n_added, 1.0, 0.0, ctx->bank_sha256);
    return 0;
}

int asi_mf_promote_proposal(AsiMfContext *ctx, int32_t slot_id, uint64_t expected_cas_epoch)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots)
        return -1;
    if (expected_cas_epoch != UINT64_MAX && expected_cas_epoch != ctx->commit_seq)
        return -2;
    ctx->gamma_gate[slot_id] = 1.0;
    ctx->slot_flags[slot_id] |= ASI_MF_SLOT_COMMITTED;
    ctx->commit_seq += 1u;
    ctx->snapshot_epoch += 1u;
    recompute_bank_sha256(ctx);
    record_receipt_internal(
        ctx, ASI_MF_DOM_WEIGHT_COMMIT, 3u, slot_id,
        ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
        ctx->confidence[slot_id], 1.0, 0.0, NULL
    );
    return 0;
}

int asi_mf_deprecate_slot(AsiMfContext *ctx, int32_t slot_id, uint64_t expected_cas_epoch)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots)
        return -1;
    if (expected_cas_epoch != UINT64_MAX && expected_cas_epoch != ctx->commit_seq)
        return -2;
    ctx->slot_flags[slot_id] |= ASI_MF_SLOT_DEPRECATED;
    ctx->slot_flags[slot_id] &= ~ASI_MF_SLOT_ACTIVE;
    ctx->commit_seq += 1u;
    ctx->snapshot_epoch += 1u;
    recompute_bank_sha256(ctx);
    record_receipt_internal(
        ctx, ASI_MF_DOM_WEIGHT_COMMIT, 4u, slot_id,
        ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
        0.0, 0.0, 0.0, NULL
    );
    return 0;
}

int asi_mf_reinforce_slot(AsiMfContext *ctx, int32_t slot_id)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots)
        return -1;
    ctx->access_count[slot_id] += 1;
    ctx->last_accessed_ns[slot_id] = current_clock_ns(ctx);
    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);
    record_receipt_internal(
        ctx, ASI_MF_DOM_RECALL_UPDATE, 2u, slot_id,
        ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
        (double)ctx->access_count[slot_id], ctx->confidence[slot_id], ctx->decay_rate[slot_id], NULL
    );
    return 0;
}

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
)
{
    if (!ctx || !q_vec || !out_indices || !out_scores || !out_count || top_k == 0)
        return -1;
    if (query_time_ns <= 0)
        query_time_ns = current_clock_ns(ctx);
    if (min_confidence <= 0.0)
        min_confidence = 0.01;
    if (reinforce_eta < 0.0)
        reinforce_eta = 0.1;

    uint32_t n = ctx->n_slots;
    if (n == 0)
    {
        *out_count = 0;
        if (out_v_blend) memset(out_v_blend, 0, ctx->d_v * sizeof(double));
        return 0;
    }

    double *scores = (double *)malloc((size_t)n * sizeof(double));
    if (!scores)
        return -1;

    /* Pre-compute query inhibition from failure memory bank (zero decay invariant) */
    double max_fail_sim = 0.0;
    if (fail_penalty_alpha > 0.0 && ctx->n_fail_slots > 0)
    {
        for (uint32_t f = 0; f < ctx->n_fail_slots; f++)
        {
            if (((allowed_room_mask >> ctx->fail_room[f]) & 1u) == 0u)
                continue;
            double sim = cosine_f64(q_vec, &ctx->K_fail[(size_t)f * ctx->d_k], ctx->d_k);
            if (sim > 0.0)
            {
                double w = sim * ctx->fail_severity[f];
                if (w > max_fail_sim)
                    max_fail_sim = w;
            }
        }
    }

    uint8_t *cand_mask = NULL;
    if (ctx->candidate_limit > 0u && n > ctx->candidate_limit && ctx->K_sketch) {
        cand_mask = (uint8_t *)calloc(n, 1u);
        uint64_t *q_sk = (uint64_t *)calloc((size_t)ctx->sketch_words * 2u, sizeof(uint64_t));
        AsiMfSearchHit *top_c = (AsiMfSearchHit *)malloc((size_t)ctx->candidate_limit * sizeof(AsiMfSearchHit));
        if (cand_mask && q_sk && top_c) {
            asi_mf_2bit_sketch(q_vec, ctx->d_k, q_sk);
            int32_t base_sc = asi_mf_2bit_score_precompute_base(q_sk, ctx->sketch_words);
            uint32_t c_cnt = 0;
            for (uint32_t i = 0; i < n; i++) {
                if (cand_mask && !cand_mask[i]) { scores[i] = -INFINITY; continue; }
        uint32_t f = ctx->slot_flags[i];
                if ((f & ASI_MF_SLOT_COMMITTED) == 0u || (f & ASI_MF_SLOT_DEPRECATED) != 0u || (f & ASI_MF_SLOT_SUPERSEDED) != 0u) continue;
                if (((allowed_room_mask >> ctx->slot_room[i]) & 1u) == 0u) continue;
                if (allowed_scope_mask != 0u && ((allowed_scope_mask >> ctx->slot_scope[i]) & 1u) == 0u) continue;
                int32_t hs = asi_mf_2bit_score_pre(q_sk, &ctx->K_sketch[(size_t)i * ctx->sketch_words * 2u], ctx->sketch_words, base_sc);
                AsiMfSearchHit it = { (int32_t)i, (double)hs, 0.0 };
                asi_mf_keep_hit(top_c, &c_cnt, ctx->candidate_limit, it);
            }
            for (uint32_t c = 0; c < c_cnt; c++) cand_mask[top_c[c].slot] = 1u;
        }
        free(q_sk); free(top_c);
    }

    ctx->last_odirect_reads = 0u;
    uint32_t eligible = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t f = ctx->slot_flags[i];
        if ((f & ASI_MF_SLOT_COMMITTED) == 0u || (f & ASI_MF_SLOT_DEPRECATED) != 0u ||
            (f & ASI_MF_SLOT_SUPERSEDED) != 0u || ctx->gamma_gate[i] <= 0.5)
        {
            scores[i] = -INFINITY;
            continue;
        }
        /* Hard Room Isolation Gate (-inf pre-softmax) */
        if (((allowed_room_mask >> ctx->slot_room[i]) & 1u) == 0u)
        {
            scores[i] = -INFINITY;
            continue;
        }
        /* Orthogonal MemoryScope Gate */
        if (allowed_scope_mask != 0u && ((allowed_scope_mask >> ctx->slot_scope[i]) & 1u) == 0u)
        {
            scores[i] = -INFINITY;
            continue;
        }
        /* Conflict mode separation */
        if (enforce_conflict_mode && (f & ASI_MF_SLOT_CONFLICT_MODE) != 0u)
        {
            scores[i] = -INFINITY;
            continue;
        }
        /* Bi-Temporal Window Check */
        if (enforce_bitemporal)
        {
            if (query_time_ns < ctx->valid_from_ns[i] || query_time_ns > ctx->valid_until_ns[i])
            {
                scores[i] = -INFINITY;
                continue;
            }
        }

        double sim = 0.0;
        if (ctx->encoding == ASI_MF_FP64) {
            sim = cosine_f64(q_vec, &ctx->K[(size_t)i * ctx->d_k], ctx->d_k);
        } else {
            double *tmp_k = (double *)malloc((size_t)ctx->d_k * sizeof(double));
            if (!tmp_k) { free(scores); return -1; }
            if (ctx->is_cold && ctx->cold_fd >= 0) {
                uint8_t *kq = (uint8_t *)malloc(ctx->k_q_bytes);
                if (!kq) { free(tmp_k); free(scores); return -1; }
                uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
                mf_pread_all(ctx->cold_fd, kq, ctx->k_q_bytes, 4096ULL + (uint64_t)i * rec_sz);
                ctx->last_odirect_reads += 1u;
                asi_mf_quant_unpack(ctx->encoding, kq, ctx->d_k, tmp_k);
                free(kq);
            } else {
                asi_mf_quant_unpack(ctx->encoding, &ctx->K_q[(size_t)i * ctx->k_q_bytes], ctx->d_k, tmp_k);
            }
            sim = cosine_f64(q_vec, tmp_k, ctx->d_k);
            free(tmp_k);
        }
        /* Ebbinghaus read-time decay */
        double c_eff = ctx->confidence[i];
        if (ctx->decay_rate[i] > 0.0)
        {
            int64_t ref_ns = (ctx->last_accessed_ns[i] > 0) ? ctx->last_accessed_ns[i] : ctx->created_at_ns[i];
            double dt_hours = (double)(query_time_ns - ref_ns) / 3600000000000.0;
            if (dt_hours > 0.0)
            {
                double stab = 1.0 + reinforce_eta * (double)ctx->access_count[i];
                double eff_decay = ctx->decay_rate[i] / stab;
                c_eff = fmax(min_confidence, ctx->confidence[i] * exp(-eff_decay * dt_hours));
            }
        }
        double decay_bias = log(fmax(c_eff, 1e-6));
        double heat = ctx->ladc_heat[ctx->slot_room[i]];
        double heat_bias = 0.25 * log(fmax(heat, 0.02) / 0.02);
        double fur_bias = 0.5 * ctx->fur_credit_bias[i];
        double fail_pen = 0.0;
        if ((f & ASI_MF_SLOT_FAILURE_BANK) == 0u && fail_penalty_alpha > 0.0 && max_fail_sim > 0.0)
            fail_pen = fail_penalty_alpha * max_fail_sim;

        scores[i] = 10.0 * sim + decay_bias + heat_bias + fur_bias - fail_pen;
        eligible += 1u;
    }

    uint32_t k_out = (top_k < eligible) ? top_k : eligible;
    *out_count = k_out;

    for (uint32_t k = 0; k < k_out; k++)
    {
        int32_t best_idx = -1;
        double best_sc = -INFINITY;
        for (uint32_t i = 0; i < n; i++)
        {
            if (scores[i] > best_sc)
            {
                best_sc = scores[i];
                best_idx = (int32_t)i;
            }
        }
        if (best_idx < 0)
        {
            *out_count = k;
            break;
        }
        out_indices[k] = best_idx;
        out_scores[k] = best_sc;
        scores[best_idx] = -INFINITY;
    }

    if (out_v_blend)
    {
        memset(out_v_blend, 0, ctx->d_v * sizeof(double));
        if (*out_count > 0)
        {
            double max_s = out_scores[0];
            double sum_w = 0.0;
            for (uint32_t k = 0; k < *out_count; k++)
            {
                double w = exp(fmax(out_scores[k] - max_s, -60.0));
                sum_w += w;
                int32_t sid_k = out_indices[k];
                if (ctx->encoding == ASI_MF_FP64) {
                    const double *vk = &ctx->V[(size_t)sid_k * ctx->d_v];
                    for (uint32_t d = 0; d < ctx->d_v; d++)
                        out_v_blend[d] += w * vk[d];
                } else {
                    double *tmp_v = (double *)malloc((size_t)ctx->d_v * sizeof(double));
                    if (tmp_v) {
                        if (ctx->is_cold && ctx->cold_fd >= 0) {
                            uint8_t *vq = (uint8_t *)malloc(ctx->v_q_bytes);
                            if (vq) {
                                uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
                                mf_pread_all(ctx->cold_fd, vq, ctx->v_q_bytes, 4096ULL + (uint64_t)sid_k * rec_sz + ctx->k_q_bytes);
                                ctx->last_odirect_reads += 1u;
                                asi_mf_quant_unpack(ctx->encoding, vq, ctx->d_v, tmp_v);
                                free(vq);
                            }
                        } else {
                            asi_mf_quant_unpack(ctx->encoding, &ctx->V_q[(size_t)sid_k * ctx->v_q_bytes], ctx->d_v, tmp_v);
                        }
                        for (uint32_t d = 0; d < ctx->d_v; d++)
                            out_v_blend[d] += w * tmp_v[d];
                        free(tmp_v);
                    }
                }
            }
            if (sum_w > 1e-12)
            {
                for (uint32_t d = 0; d < ctx->d_v; d++)
                    out_v_blend[d] /= sum_w;
            }
        }
    }

    int32_t top_slot = (*out_count > 0) ? out_indices[0] : -1;
    double top_score = (*out_count > 0) ? out_scores[0] : -INFINITY;
    record_receipt_internal(
        ctx, ASI_MF_DOM_RECALL_UPDATE, 1u, top_slot,
        (top_slot >= 0) ? ctx->slot_room[top_slot] : 0u,
        (top_slot >= 0) ? ctx->slot_scope[top_slot] : 0u,
        top_score, (double)(*out_count), max_fail_sim, NULL
    );

    free(cand_mask);
    free(scores);
    return 0;
}

int32_t asi_mf_commit_failure(
    AsiMfContext *ctx,
    const double *k_vec,
    const double *v_vec,
    uint32_t room_id,
    uint32_t scope_id,
    double severity
)
{
    if (!ctx || !k_vec || !v_vec || room_id >= ASI_MF_MAX_ROOMS)
        return -1;
    if (ctx->n_fail_slots >= ctx->fail_cap)
        return -3;
    uint32_t f = ctx->n_fail_slots;
    memcpy(&ctx->K_fail[(size_t)f * ctx->d_k], k_vec, ctx->d_k * sizeof(double));
    memcpy(&ctx->V_fail[(size_t)f * ctx->d_v], v_vec, ctx->d_v * sizeof(double));
    ctx->fail_severity[f] = fmax(0.0, fmin(10.0, severity));
    ctx->fail_room[f] = room_id;
    ctx->fail_scope[f] = scope_id;
    ctx->n_fail_slots += 1u;
    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);

    record_receipt_internal(
        ctx, ASI_MF_DOM_FAILURE, 1u, (int32_t)f, room_id, scope_id,
        ctx->fail_severity[f], 0.0 /* decay_rate=0 invariant */, (double)ctx->n_fail_slots, NULL
    );
    return (int32_t)f;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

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
)
{
    if (!ctx || !raw_scores || n_scores == 0 || room_id >= ASI_MF_MAX_ROOMS)
        return -1;

    double *sorted = (double *)malloc((size_t)n_scores * sizeof(double));
    double *abs_dev = (double *)malloc((size_t)n_scores * sizeof(double));
    if (!sorted || !abs_dev)
    {
        free(sorted); free(abs_dev);
        return -1;
    }
    memcpy(sorted, raw_scores, (size_t)n_scores * sizeof(double));
    qsort(sorted, n_scores, sizeof(double), cmp_double);
    double med = (n_scores % 2u == 1u)
        ? sorted[n_scores / 2u]
        : 0.5 * (sorted[n_scores / 2u - 1u] + sorted[n_scores / 2u]);
    for (uint32_t i = 0; i < n_scores; i++)
        abs_dev[i] = fabs(raw_scores[i] - med);
    qsort(abs_dev, n_scores, sizeof(double), cmp_double);
    double mad = (n_scores % 2u == 1u)
        ? abs_dev[n_scores / 2u]
        : 0.5 * (abs_dev[n_scores / 2u - 1u] + abs_dev[n_scores / 2u]);
    double sigma = fmax(mad * 1.4826, 1.0 / sqrt((double)ctx->d_k));

    double n_f = (double)(n_scores >= 2u ? n_scores : 2u);
    double z0 = 0.90 * sqrt(2.0 * log(n_f));
    double s_floor = fmin(0.85, 1.15 * sqrt(2.0 * log(n_f) / (double)ctx->d_k));
    double kappa_s = 4.5 * sqrt((double)ctx->d_k);

    uint32_t admitted = 0u;
    double cue_peak = 0.0;
    for (uint32_t i = 0; i < n_scores; i++)
    {
        double z = (raw_scores[i] - med) / sigma;
        double le = fmax(-40.0, fmin(40.0, 3.0 * (z - z0)));
        double ls = fmax(-40.0, fmin(40.0, kappa_s * (raw_scores[i] - s_floor)));
        double cal = (1.0 / (1.0 + exp(-le))) * (1.0 / (1.0 + exp(-ls)));
        if (out_cal_scores)
            out_cal_scores[i] = cal;
        if (cal >= theta_admit)
            admitted += 1u;
        if (cal > cue_peak)
            cue_peak = cal;
    }

    /* Exact analytical LADC Heat ODE: dH/dt = gamma_heat * cue_peak - lambda_cool * (H - H_floor) */
    double H_floor = 0.02;
    double H_prev = ctx->ladc_heat[room_id];
    double rate = fmax(lambda_cool + gamma_heat * cue_peak, 1e-6);
    double H_eq = H_floor + (1.0 - 2.0 * H_floor) * (gamma_heat * cue_peak / rate);
    double H_next = H_prev + (H_eq - H_prev) * (-expm1(-rate * fmax(dt, 0.0)));
    H_next = fmax(H_floor, fmin(1.0 - H_floor, H_next));
    ctx->ladc_heat[room_id] = H_next;
    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);

    if (out_heat) *out_heat = H_next;
    if (out_admitted_count) *out_admitted_count = admitted;

    record_receipt_internal(
        ctx, ASI_MF_DOM_LADC, 1u, -1, room_id, 0u,
        H_next, cue_peak, (double)admitted, NULL
    );

    free(sorted); free(abs_dev);
    return 0;
}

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
)
{
    double u = rho * cue * (1.0 + mu * bias);
    double v = rho * ((1.0 - direct) * (1.0 - mu * bias) + delta);
    double total = u + v;
    double eq = epsilon + (1.0 - 2.0 * epsilon) * (u / total);
    double frac = -expm1(-total * elapsed);
    double updated = active + (eq - active) * frac;
    updated = fmax(epsilon, fmin(1.0 - epsilon, updated));
    if (out_latent) *out_latent = 1.0 - updated;
    return updated;
}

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
)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots)
        return -1;
    if (!isfinite(signal) || signal < -1.0 || signal > 1.0)
        return -2;
    if (!isfinite(rate) || rate < 0.0 || rate > 1.0)
        return -2;

    /* Feedback v2 channel firewall: CORRECTNESS reports MUST NOT mutate FUR relevance bias or ELLA truth directly */
    if (is_correctness_channel)
    {
        if (out_utility) *out_utility = ctx->fur_U[slot_id];
        if (out_bias) *out_bias = ctx->fur_credit_bias[slot_id];
        record_receipt_internal(
            ctx, ASI_MF_DOM_FUR, 2u /* blocked correctness->relevance */, slot_id,
            ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
            ctx->fur_U[slot_id], ctx->fur_credit_bias[slot_id], 0.0, NULL
        );
        return 0;
    }

    double decay = exp(-fmax(decay_gamma, 0.0) * fmax(dt_hours, 0.0));
    double w_new = (actor_hash != 0u && actor_hash == ctx->fur_last_actor[slot_id]) ? 0.25 : 1.0;
    ctx->fur_last_actor[slot_id] = actor_hash;

    double pos_sig = fmax(0.0, signal);
    double abs_sig = fabs(signal);
    ctx->fur_P[slot_id] = ctx->fur_P[slot_id] * decay + w_new * pos_sig;
    ctx->fur_N_eff[slot_id] = ctx->fur_N_eff[slot_id] * decay + w_new * abs_sig;
    ctx->fur_U[slot_id] = (ctx->fur_P[slot_id] + 0.5) / (ctx->fur_N_eff[slot_id] + 1.0);
    ctx->fur_W[slot_id] = ctx->fur_W[slot_id] * decay + w_new * signal;

    /* Exact Feedback v2 bounded_update */
    double cb = ctx->fur_credit_bias[slot_id] + rate * signal;
    ctx->fur_credit_bias[slot_id] = fmax(-1.0, fmin(1.0, cb));

    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);
    if (out_utility) *out_utility = ctx->fur_U[slot_id];
    if (out_bias) *out_bias = ctx->fur_credit_bias[slot_id];

    record_receipt_internal(
        ctx, ASI_MF_DOM_FUR, 1u, slot_id,
        ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
        ctx->fur_U[slot_id], ctx->fur_credit_bias[slot_id], ctx->fur_N_eff[slot_id], NULL
    );
    return 0;
}

int asi_mf_ella_spectral_step(
    AsiMfContext *ctx,
    int32_t slot_id,
    const double *src_vec,
    uint32_t dim,
    int8_t polarity,
    uint32_t n_iters,
    double tau_corr,
    double *out_r_eff,
    double *out_lambda_max,
    uint32_t *out_status
)
{
    if (!ctx || !src_vec || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || dim == 0)
        return -1;
    if (ensure_ella_buffers(ctx) != 0)
        return -1;

    uint32_t kd = ctx->ella_k_dim;
    double x[ASI_MF_ELLA_K_MAX];
    memset(x, 0, sizeof(x));
    for (uint32_t i = 0; i < dim; i++) {
        double sgn = (((i * 2654435761u) >> 31) & 1u) ? -1.0 : 1.0;
        x[i % kd] += sgn * src_vec[i];
    }
    double nx = norm_f64(x, kd);
    if (nx < 1e-12)
        return -2;
    for (uint32_t i = 0; i < kd; i++)
        x[i] /= nx;

    double *C = &ctx->ella_cov[(size_t)slot_id * kd * kd];

    /* Compute leverage q_new = x^T C x before rank-1 update -> harmonic spectral dampening factor */
    double q = 0.0;
    for (uint32_t r = 0; r < kd; r++)
    {
        double row_sum = 0.0;
        for (uint32_t c = 0; c < kd; c++)
            row_sum += C[r * kd + c] * x[c];
        q += x[r] * row_sum;
    }
    double denom = 1.0 + fmax(q, 0.0);
    double eff_increment = 1.0 / (denom * denom);

    for (uint32_t r = 0; r < kd; r++)
        for (uint32_t c = 0; c < kd; c++)
            C[r * kd + c] += x[r] * x[c];

    if (polarity >= 0)
        ctx->ella_pos_mass[slot_id] += eff_increment;
    else
        ctx->ella_neg_mass[slot_id] += eff_increment;

    /* Power iteration on C_2 */
    double v[ASI_MF_ELLA_K_MAX];
    double w[ASI_MF_ELLA_K_MAX];
    for (uint32_t i = 0; i < kd; i++)
        v[i] = 1.0 / sqrt((double)kd);
    double lam = 1.0;
    if (n_iters == 0) n_iters = 8u;
    for (uint32_t it = 0; it < n_iters; it++)
    {
        for (uint32_t r = 0; r < kd; r++)
        {
            double s = 0.0;
            for (uint32_t c = 0; c < kd; c++)
                s += C[r * kd + c] * v[c];
            w[r] = s;
        }
        double nw = norm_f64(w, kd);
        if (nw < 1e-12) break;
        lam = nw;
        for (uint32_t i = 0; i < kd; i++)
            v[i] = w[i] / nw;
    }

    double trace = 0.0;
    for (uint32_t i = 0; i < kd; i++)
        trace += C[i * kd + i];
    double r_eff = (lam > 1e-12) ? (trace / lam) : 0.0;
    ctx->ella_r_eff[slot_id] = r_eff;
    ctx->ella_lambda_max[slot_id] = lam;

    double p_m = ctx->ella_pos_mass[slot_id];
    double n_m = ctx->ella_neg_mass[slot_id];
    uint32_t st = ASI_MF_ELLA_UNVERIFIED;
    if (p_m >= 0.35 && n_m >= 0.35)
        st = ASI_MF_ELLA_CONTESTED;
    else if (n_m >= tau_corr && p_m < 0.35)
        st = ASI_MF_ELLA_REFUTED;
    else if (p_m >= tau_corr && n_m < 0.35)
        st = ASI_MF_ELLA_CORROBORATED;
    ctx->ella_status[slot_id] = st;

    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);
    if (out_r_eff) *out_r_eff = p_m;
    if (out_lambda_max) *out_lambda_max = lam;
    if (out_status) *out_status = st;

    record_receipt_internal(
        ctx, ASI_MF_DOM_ELLA, (uint32_t)st, slot_id,
        ctx->slot_room[slot_id], ctx->slot_scope[slot_id],
        p_m, lam, r_eff, NULL
    );
    return 0;
}

static void project_out_subspace(const double *vec, uint32_t d, const double *U, uint32_t r, double *out)
{
    memcpy(out, vec, d * sizeof(double));
    if (!U || r == 0)
        return;
    /* U is column-orthonormal [d x r] flattened col-major or [r x d] row-major basis rows */
    for (uint32_t j = 0; j < r; j++)
    {
        const double *u_row = &U[(size_t)j * d];
        double coeff = dot_f64(u_row, vec, d);
        for (uint32_t i = 0; i < d; i++)
            out[i] -= coeff * u_row[i];
    }
}

double asi_mf_trce_conflict(
    AsiMfContext *ctx,
    const double *k_a,
    const double *v_a,
    const double *k_b,
    const double *v_b,
    const double *u_subj_k,
    uint32_t r_s,
    const double *u_topic_v,
    uint32_t r_t,
    int32_t slot_a,
    int32_t slot_b
)
{
    if (!ctx || !k_a || !v_a || !k_b || !v_b)
        return 0.0;
    double *kap = (double *)malloc(ctx->d_k * sizeof(double));
    double *kbp = (double *)malloc(ctx->d_k * sizeof(double));
    double *ra = (double *)malloc(ctx->d_v * sizeof(double));
    double *rb = (double *)malloc(ctx->d_v * sizeof(double));
    if (!kap || !kbp || !ra || !rb)
    {
        free(kap); free(kbp); free(ra); free(rb);
        return 0.0;
    }

    project_out_subspace(k_a, ctx->d_k, u_subj_k, r_s, kap);
    project_out_subspace(k_b, ctx->d_k, u_subj_k, r_s, kbp);
    double n_kap = norm_f64(kap, ctx->d_k);
    double n_kbp = norm_f64(kbp, ctx->d_k);
    double n_ka = fmax(norm_f64(k_a, ctx->d_k), 1e-12);
    double n_kb = fmax(norm_f64(k_b, ctx->d_k), 1e-12);
    double p_slot = (n_kap < 1e-6 * n_ka && n_kbp < 1e-6 * n_kb)
        ? fmax(0.0, cosine_f64(k_a, k_b, ctx->d_k))
        : fmax(0.0, cosine_f64(kap, kbp, ctx->d_k));

    project_out_subspace(v_a, ctx->d_v, u_topic_v, r_t, ra);
    project_out_subspace(v_b, ctx->d_v, u_topic_v, r_t, rb);
    double d_val = 0.5 * (1.0 - cosine_f64(ra, rb, ctx->d_v));
    double energy = p_slot * d_val;

    if (energy > 0.35 && slot_a >= 0 && (uint32_t)slot_a < ctx->n_slots)
        ctx->slot_flags[slot_a] |= ASI_MF_SLOT_CONFLICT_MODE;
    if (energy > 0.35 && slot_b >= 0 && (uint32_t)slot_b < ctx->n_slots)
        ctx->slot_flags[slot_b] |= ASI_MF_SLOT_CONFLICT_MODE;

    recompute_bank_sha256(ctx);
    record_receipt_internal(
        ctx, ASI_MF_DOM_CONFLICT, (energy > 0.35) ? 1u : 0u, slot_a,
        (slot_a >= 0 && (uint32_t)slot_a < ctx->n_slots) ? ctx->slot_room[slot_a] : 0u,
        (slot_a >= 0 && (uint32_t)slot_a < ctx->n_slots) ? ctx->slot_scope[slot_a] : 0u,
        energy, p_slot, d_val, NULL
    );

    free(kap); free(kbp); free(ra); free(rb);
    return energy;
}

int asi_mf_set_csr_graph(
    AsiMfContext *ctx,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const double *vals,
    const uint8_t *edge_types,
    uint32_t n_rows,
    uint32_t nnz
)
{
    if (!ctx || !row_ptr || n_rows == 0)
        return -1;
    free(ctx->csr_row_ptr); free(ctx->csr_col_idx);
    free(ctx->csr_vals); free(ctx->csr_edge_types);
    ctx->csr_row_ptr = (int32_t *)malloc((size_t)(n_rows + 1u) * sizeof(int32_t));
    ctx->csr_col_idx = nnz ? (int32_t *)malloc((size_t)nnz * sizeof(int32_t)) : NULL;
    ctx->csr_vals = nnz ? (double *)malloc((size_t)nnz * sizeof(double)) : NULL;
    ctx->csr_edge_types = nnz ? (uint8_t *)malloc((size_t)nnz) : NULL;
    if (!ctx->csr_row_ptr || (nnz && (!ctx->csr_col_idx || !ctx->csr_vals || !ctx->csr_edge_types)))
        return -1;
    memcpy(ctx->csr_row_ptr, row_ptr, (size_t)(n_rows + 1u) * sizeof(int32_t));
    if (nnz)
    {
        memcpy(ctx->csr_col_idx, col_idx, (size_t)nnz * sizeof(int32_t));
        memcpy(ctx->csr_vals, vals, (size_t)nnz * sizeof(double));
        if (edge_types)
            memcpy(ctx->csr_edge_types, edge_types, (size_t)nnz);
        else
            memset(ctx->csr_edge_types, 0, (size_t)nnz);
    }
    ctx->csr_rows = n_rows;
    ctx->csr_nnz = nnz;
    return 0;
}

int asi_mf_csr_pairing_select(
    AsiMfContext *ctx,
    const double *q_ctx,
    int32_t seed_slot,
    uint32_t allowed_room_mask,
    const double *B_pair,
    const uint32_t *token_costs,
    uint32_t token_budget,
    double w_adj,
    double w_bilin,
    double w_fur,
    double w_heat,
    int32_t *out_selected,
    uint32_t *out_count
)
{
    if (!ctx || !out_selected || !out_count || seed_slot < 0)
        return -1;
    *out_count = 0;
    if (!ctx->csr_row_ptr || (uint32_t)seed_slot >= ctx->csr_rows)
        return 0;

    int32_t start = ctx->csr_row_ptr[seed_slot];
    int32_t end = ctx->csr_row_ptr[seed_slot + 1];
    if (end <= start)
        return 0;

    uint32_t m = (uint32_t)(end - start);
    int32_t *cand_ids = (int32_t *)malloc((size_t)m * sizeof(int32_t));
    double *cand_scores = (double *)malloc((size_t)m * sizeof(double));
    double *proj_k = (q_ctx && B_pair) ? (double *)calloc(ctx->d_k, sizeof(double)) : NULL;
    if (!cand_ids || !cand_scores)
    {
        free(cand_ids); free(cand_scores); free(proj_k);
        return -1;
    }

    if (proj_k && q_ctx && B_pair)
    {
        for (uint32_t k = 0; k < ctx->d_k; k++)
        {
            double s = 0.0;
            for (uint32_t c = 0; c < ctx->d_ctx; c++)
                s += q_ctx[c] * B_pair[(size_t)c * ctx->d_k + k];
            proj_k[k] = s;
        }
    }

    uint32_t n_valid = 0;
    for (int32_t e = start; e < end; e++)
    {
        int32_t tgt = ctx->csr_col_idx[e];
        if (tgt < 0 || (uint32_t)tgt >= ctx->n_slots || tgt == seed_slot)
            continue;
        uint32_t f = ctx->slot_flags[tgt];
        if ((f & ASI_MF_SLOT_COMMITTED) == 0u || (f & ASI_MF_SLOT_DEPRECATED) != 0u ||
            (f & ASI_MF_SLOT_SUPERSEDED) != 0u ||
            ((allowed_room_mask >> ctx->slot_room[tgt]) & 1u) == 0u)
            continue;

        double adj = fmax(0.0, ctx->csr_vals[e]);
        if (adj <= 0.0)
            continue;
        double bilin = proj_k ? dot_f64(proj_k, &ctx->K[(size_t)tgt * ctx->d_k], ctx->d_k) : 0.0;
        double fur = ctx->fur_U[tgt];
        double heat = ctx->ladc_heat[ctx->slot_room[tgt]];
        cand_ids[n_valid] = tgt;
        cand_scores[n_valid] = w_adj * adj + w_bilin * bilin + w_fur * fur + w_heat * heat;
        n_valid++;
    }

    /* Deterministic sort descending by score, tie-breaking by lexicographic SHA-256 */
    for (uint32_t a = 0; a < n_valid; a++)
    {
        for (uint32_t b = a + 1u; b < n_valid; b++)
        {
            int swap = 0;
            if (cand_scores[b] > cand_scores[a] + 1e-12)
                swap = 1;
            else if (fabs(cand_scores[b] - cand_scores[a]) <= 1e-12)
            {
                if (memcmp(&ctx->slot_sha256[(size_t)cand_ids[b] * 32u],
                           &ctx->slot_sha256[(size_t)cand_ids[a] * 32u], 32u) < 0)
                    swap = 1;
            }
            if (swap)
            {
                int32_t ti = cand_ids[a]; cand_ids[a] = cand_ids[b]; cand_ids[b] = ti;
                double ts = cand_scores[a]; cand_scores[a] = cand_scores[b]; cand_scores[b] = ts;
            }
        }
    }

    uint32_t used_tokens = 0;
    uint32_t picked = 0;
    for (uint32_t i = 0; i < n_valid; i++)
    {
        int32_t tid = cand_ids[i];
        uint32_t cost = token_costs ? token_costs[tid] : 64u;
        if (token_budget > 0u && used_tokens + cost > token_budget)
            continue;
        used_tokens += cost;
        out_selected[picked++] = tid;
    }
    *out_count = picked;

    record_receipt_internal(
        ctx, ASI_MF_DOM_PAIRING, 1u, (picked > 0) ? out_selected[0] : -1,
        ctx->slot_room[seed_slot], ctx->slot_scope[seed_slot],
        (picked > 0) ? cand_scores[0] : 0.0, (double)picked, (double)used_tokens, NULL
    );

    free(cand_ids); free(cand_scores); free(proj_k);
    return 0;
}

int asi_mf_hmop_fit(
    AsiMfContext *ctx,
    uint32_t n_leaves,
    const double *centroids,
    const double *W_leaves,
    uint32_t leaf_cap
)
{
    if (!ctx || n_leaves == 0 || !centroids || !W_leaves)
        return -1;
    free(ctx->ltm_centroids);
    free(ctx->ltm_W);
    ctx->ltm_centroids = (double *)malloc((size_t)n_leaves * ctx->d_k * sizeof(double));
    ctx->ltm_W = (double *)malloc((size_t)n_leaves * ctx->d_v * ctx->d_k * sizeof(double));
    if (!ctx->ltm_centroids || !ctx->ltm_W)
        return -1;
    memcpy(ctx->ltm_centroids, centroids, (size_t)n_leaves * ctx->d_k * sizeof(double));
    memcpy(ctx->ltm_W, W_leaves, (size_t)n_leaves * ctx->d_v * ctx->d_k * sizeof(double));
    ctx->n_ltm_leaves = n_leaves;
    ctx->ltm_leaf_cap = leaf_cap;
    ctx->commit_seq += 1u;
    recompute_bank_sha256(ctx);
    record_receipt_internal(
        ctx, ASI_MF_DOM_CONSOLIDATION_LTM, 1u, -1, 0u, 0u,
        (double)n_leaves, (double)leaf_cap, 1.0, NULL
    );
    return 0;
}

int asi_mf_hmop_ltm_query(
    AsiMfContext *ctx,
    const double *q_vec,
    double *out_v,
    uint32_t *out_leaf_id
)
{
    if (!ctx || !q_vec || !out_v || ctx->n_ltm_leaves == 0)
        return -1;
    uint32_t best_leaf = 0;
    double best_sim = -INFINITY;
    for (uint32_t l = 0; l < ctx->n_ltm_leaves; l++)
    {
        double sim = cosine_f64(q_vec, &ctx->ltm_centroids[(size_t)l * ctx->d_k], ctx->d_k);
        if (sim > best_sim)
        {
            best_sim = sim;
            best_leaf = l;
        }
    }
    const double *W = &ctx->ltm_W[(size_t)best_leaf * ctx->d_v * ctx->d_k];
    for (uint32_t r = 0; r < ctx->d_v; r++)
        out_v[r] = dot_f64(&W[(size_t)r * ctx->d_k], q_vec, ctx->d_k);
    if (out_leaf_id) *out_leaf_id = best_leaf;

    record_receipt_internal(
        ctx, ASI_MF_DOM_CONSOLIDATION_LTM, 2u, (int32_t)best_leaf, 0u, 0u,
        best_sim, (double)best_leaf, (double)ctx->n_ltm_leaves, NULL
    );
    return 0;
}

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
)
{
    record_receipt_internal(
        ctx, domain_id, op_code, slot_id, room_id, scope_id,
        metric_a, metric_b, metric_c, target_sha256_opt
    );
}

int asi_mf_multi_brain_orchestrate(
    AsiMfContext *ctx,
    const double *latent_in,
    uint32_t dim,
    const double *brain_protos,
    const double *brain_W,
    uint32_t n_brains,
    uint32_t target_brain,
    double *out_latent,
    uint32_t *out_routed_brain,
    int *out_verified
)
{
    if (!ctx || !latent_in || !brain_protos || !brain_W || !out_latent || n_brains == 0 || dim == 0)
        return -1;
    uint32_t best_b = 0;
    double best_sim = -INFINITY;
    for (uint32_t b = 0; b < n_brains; b++)
    {
        double s = cosine_f64(latent_in, &brain_protos[(size_t)b * dim], dim);
        if (s > best_sim)
        {
            best_sim = s;
            best_b = b;
        }
    }
    const double *W = &brain_W[(size_t)best_b * dim * dim];
    for (uint32_t r = 0; r < dim; r++)
        out_latent[r] = dot_f64(&W[(size_t)r * dim], latent_in, dim);
    double out_n = norm_f64(out_latent, dim);
    int verified = (best_b == target_brain && isfinite(out_n) && out_n > 1e-6) ? 1 : 0;
    if (out_routed_brain) *out_routed_brain = best_b;
    if (out_verified) *out_verified = verified;

    record_receipt_internal(
        ctx, ASI_MF_DOM_MULTIBRAIN_GATE, (uint32_t)verified, -1, 0u, 0u,
        best_sim, out_n, (double)best_b, NULL
    );
    return 0;
}

int asi_mf_audit_integrity(
    AsiMfContext *ctx,
    int emit_receipt,
    uint8_t out_bank_sha256[32],
    uint32_t *out_bad_slots
)
{
    if (!ctx)
        return -1;
    /* Read-only audit over committed bank; never modifies weights or commit_seq */
    uint8_t prev[32];
    memcpy(prev, ctx->bank_sha256, 32u);
    recompute_bank_sha256(ctx);
    uint8_t recomputed[32];
    memcpy(recomputed, ctx->bank_sha256, 32u);
    uint32_t bad = (memcmp(prev, recomputed, 32u) == 0) ? 0u : 1u;
    if (bad != 0u) memcpy(ctx->bank_sha256, prev, 32u);
    if (out_bank_sha256) memcpy(out_bank_sha256, recomputed, 32u);
    if (out_bad_slots) *out_bad_slots = bad;

    if (emit_receipt)
    {
        record_receipt_internal(
            ctx, ASI_MF_DOM_INTEGRITY_AUDIT, (bad == 0u) ? 1u : 99u, -1, 0u, 0u,
            (double)ctx->n_slots, (double)bad, (double)ctx->commit_seq, recomputed
        );
    }
    return (bad == 0u) ? 0 : -1;
}



/* ============================================================================
 * ASIMF002 Pack / Load + Legacy v1 Compat + Step A PROTO_1x16 + Typed48
 * ============================================================================ */
static uint64_t mf_align_page(uint64_t x) {
    uint64_t m = ASI_MF_V2_PAGE_SIZE - 1u;
    return (x + m) & ~m;
}

static void mf_fill_hdr(const AsiMfContext *ctx, AsiMemoryFabricHeader *hdr, uint32_t fmt_ver) {
    memset(hdr, 0, sizeof(*hdr));
    memcpy(hdr->magic, (fmt_ver == 1u) ? "ASIMF001" : "ASIMF002", 8u);
    hdr->format_version = fmt_ver;
    hdr->flags = (uint32_t)ctx->encoding;
    hdr->d_k = ctx->d_k;
    hdr->d_v = ctx->d_v;
    hdr->d_ctx = ctx->d_ctx;
    hdr->capacity = ctx->capacity;
    hdr->n_slots = ctx->n_slots;
    hdr->n_fail_slots = ctx->n_fail_slots;
    hdr->csr_nnz = ctx->csr_nnz;
    hdr->csr_rows = ctx->csr_rows;
    hdr->n_ltm_leaves = ctx->n_ltm_leaves;
    hdr->ella_k_dim = ctx->ella_k_dim;
    hdr->reserved0 = ctx->has_base_weights_sha256 ? 1u : 0u;
    hdr->commit_seq = ctx->commit_seq;
    hdr->snapshot_epoch = ctx->snapshot_epoch;
    hdr->reserved2 = (uint64_t)ctx->clock_ns;
    memcpy(hdr->bank_sha256, ctx->bank_sha256, 32u);
}

typedef struct {
    uint32_t type;
    uint32_t flags;
    const uint8_t *data;
    uint8_t *owned;
    size_t size;
} MfSubBlob;

static int mf_serialize_asimf002(const AsiMfContext *ctx, uint8_t **out_buf, size_t *out_sz) {
    uint32_t n = ctx->n_slots;
    MfSubBlob subs[14];
    memset(subs, 0, sizeof(subs));
    uint32_t n_sub = 0;

    /* 1. SLOT_KEYS */
    size_t k_row = (ctx->encoding == ASI_MF_FP64) ? (size_t)ctx->d_k * sizeof(double) : ctx->k_q_bytes;
    size_t k_sz = (size_t)n * k_row;
    const uint8_t *k_ptr = (ctx->encoding == ASI_MF_FP64) ? (const uint8_t *)ctx->K : ctx->K_q;
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_SLOT_KEYS, (uint32_t)ctx->encoding, (k_sz > 0 && k_ptr) ? k_ptr : (const uint8_t *)"", NULL, (k_sz > 0 && k_ptr) ? k_sz : 0u};

    /* 2. SLOT_VALUES */
    size_t v_row = (ctx->encoding == ASI_MF_FP64) ? (size_t)ctx->d_v * sizeof(double) : ctx->v_q_bytes;
    size_t v_sz = (size_t)n * v_row;
    const uint8_t *v_ptr = (ctx->encoding == ASI_MF_FP64) ? (const uint8_t *)ctx->V : ctx->V_q;
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_SLOT_VALUES, (uint32_t)ctx->encoding, (v_sz > 0 && v_ptr) ? v_ptr : (const uint8_t *)"", NULL, (v_sz > 0 && v_ptr) ? v_sz : 0u};

    /* 3. SLOT_META (slot_flags at offset 0, slot_room immediately at n*4) */
    size_t meta_sz = (size_t)n * (5u * sizeof(uint32_t) + 3u * sizeof(int32_t) + 3u * sizeof(double) + 4u * sizeof(int64_t)) + sizeof(ctx->ladc_heat);
    uint8_t *meta = (uint8_t *)calloc(1u, meta_sz);
    if (!meta) return -1;
    size_t p = 0;
    #define MB(ptr, sz) do { if ((sz) > 0) { memcpy(meta + p, (ptr), (sz)); p += (sz); } } while (0)
    MB(ctx->slot_flags, (size_t)n * sizeof(uint32_t));
    MB(ctx->slot_room, (size_t)n * sizeof(uint32_t));
    MB(ctx->slot_scope, (size_t)n * sizeof(uint32_t));
    MB(ctx->slot_type, (size_t)n * sizeof(uint32_t));
    MB(ctx->slot_stage, (size_t)n * sizeof(uint32_t));
    MB(ctx->supersedes_slot, (size_t)n * sizeof(int32_t));
    MB(ctx->superseded_by, (size_t)n * sizeof(int32_t));
    MB(ctx->access_count, (size_t)n * sizeof(int32_t));
    MB(ctx->gamma_gate, (size_t)n * sizeof(double));
    MB(ctx->confidence, (size_t)n * sizeof(double));
    MB(ctx->decay_rate, (size_t)n * sizeof(double));
    MB(ctx->created_at_ns, (size_t)n * sizeof(int64_t));
    MB(ctx->valid_from_ns, (size_t)n * sizeof(int64_t));
    MB(ctx->valid_until_ns, (size_t)n * sizeof(int64_t));
    MB(ctx->last_accessed_ns, (size_t)n * sizeof(int64_t));
    MB(ctx->ladc_heat, sizeof(ctx->ladc_heat));
    #undef MB
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_SLOT_META, 0u, meta, meta, p};

    /* 4. FUR_ELLA */
    size_t ecov_sz = (size_t)n * ctx->ella_k_dim * ctx->ella_k_dim * sizeof(double);
    size_t fe_sz = (size_t)n * (10u * sizeof(double) + 5u * sizeof(uint32_t) + 66u) + ecov_sz;
    uint8_t *feb = (uint8_t *)calloc(1u, fe_sz > 0 ? fe_sz : 1u);
    if (!feb) { for (uint32_t i = 0; i < n_sub; ++i) free(subs[i].owned); return -1; }
    if (n > 0) {
        size_t fp = 0;
        memcpy(feb + fp, ctx->fur_P, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_N_eff, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_U, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_W, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_credit_bias, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_last_hours, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->fur_last_actor, (size_t)n * sizeof(uint32_t)); fp += (size_t)n * sizeof(uint32_t);
        memcpy(feb + fp, ctx->ella_pos_mass, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->ella_neg_mass, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->ella_lambda_max, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        memcpy(feb + fp, ctx->ella_status, (size_t)n * sizeof(uint32_t)); fp += (size_t)n * sizeof(uint32_t);
        memcpy(feb + fp, ctx->ella_update_cnt, (size_t)n * sizeof(uint32_t)); fp += (size_t)n * sizeof(uint32_t);
        memcpy(feb + fp, ctx->ella_root_cnt, (size_t)n * sizeof(uint32_t)); fp += (size_t)n * sizeof(uint32_t);
        memcpy(feb + fp, ctx->ella_assessor_cnt, (size_t)n * sizeof(uint32_t)); fp += (size_t)n * sizeof(uint32_t);
        memcpy(feb + fp, ctx->ella_r_eff, (size_t)n * sizeof(double)); fp += (size_t)n * sizeof(double);
        if (ctx->ella_cov) memcpy(feb + fp, ctx->ella_cov, ecov_sz);
        fp += ecov_sz;
        memcpy(feb + fp, ctx->prop_slot_hash, (size_t)n * 32u); fp += (size_t)n * 32u;
        memcpy(feb + fp, ctx->prop_val_hash, (size_t)n * 32u); fp += (size_t)n * 32u;
        memcpy(feb + fp, ctx->prop_polarity, (size_t)n); fp += (size_t)n;
        memcpy(feb + fp, ctx->has_prop, (size_t)n);
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_FUR_ELLA, 0u, feb, feb, fe_sz};

    /* 5. FAIL_BANK */
    size_t nf = ctx->n_fail_slots;
    size_t fsz = nf * (ctx->d_k * sizeof(double) + ctx->d_v * sizeof(double) + sizeof(double) + 2u * sizeof(uint32_t));
    uint8_t *fb = (uint8_t *)calloc(1u, fsz > 0 ? fsz : 1u);
    if (fb && nf > 0) {
        size_t fp = 0;
        memcpy(fb + fp, ctx->K_fail, nf * ctx->d_k * sizeof(double)); fp += nf * ctx->d_k * sizeof(double);
        memcpy(fb + fp, ctx->V_fail, nf * ctx->d_v * sizeof(double)); fp += nf * ctx->d_v * sizeof(double);
        memcpy(fb + fp, ctx->fail_severity, nf * sizeof(double)); fp += nf * sizeof(double);
        memcpy(fb + fp, ctx->fail_room, nf * sizeof(uint32_t)); fp += nf * sizeof(uint32_t);
        memcpy(fb + fp, ctx->fail_scope, nf * sizeof(uint32_t));
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_FAIL_BANK, 0u, fb ? fb : (const uint8_t *)"", fb, fsz};

    /* 6. CSR_GRAPH (csr_row_ptr first) */
    size_t csr_sz = (ctx->csr_rows > 0 && ctx->csr_row_ptr)
        ? ((size_t)(ctx->csr_rows + 1u) * sizeof(int32_t) + (size_t)ctx->csr_nnz * (sizeof(int32_t) + sizeof(double) + 1u))
        : 0u;
    uint8_t *csrb = (uint8_t *)calloc(1u, csr_sz > 0 ? csr_sz : 1u);
    if (csrb && csr_sz > 0) {
        size_t cp = 0;
        size_t rp_sz = (size_t)(ctx->csr_rows + 1u) * sizeof(int32_t);
        memcpy(csrb + cp, ctx->csr_row_ptr, rp_sz); cp += rp_sz;
        if (ctx->csr_nnz > 0) {
            memcpy(csrb + cp, ctx->csr_col_idx, (size_t)ctx->csr_nnz * sizeof(int32_t)); cp += (size_t)ctx->csr_nnz * sizeof(int32_t);
            memcpy(csrb + cp, ctx->csr_vals, (size_t)ctx->csr_nnz * sizeof(double)); cp += (size_t)ctx->csr_nnz * sizeof(double);
            memcpy(csrb + cp, ctx->csr_edge_types, (size_t)ctx->csr_nnz);
        }
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_CSR_GRAPH, 0u, csrb ? csrb : (const uint8_t *)"", csrb, csr_sz};

    /* 7. HMOP_LTM */
    size_t hm_sz = (ctx->n_ltm_leaves > 0 && ctx->ltm_centroids && ctx->ltm_W)
        ? ((size_t)ctx->n_ltm_leaves * (ctx->d_k + (size_t)ctx->d_v * ctx->d_k) * sizeof(double))
        : 0u;
    uint8_t *hmb = (uint8_t *)calloc(1u, hm_sz > 0 ? hm_sz : 1u);
    if (hmb && hm_sz > 0) {
        size_t csz = (size_t)ctx->n_ltm_leaves * ctx->d_k * sizeof(double);
        memcpy(hmb, ctx->ltm_centroids, csz);
        memcpy(hmb + csz, ctx->ltm_W, (size_t)ctx->n_ltm_leaves * ctx->d_v * ctx->d_k * sizeof(double));
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_HMOP_LTM, 0u, hmb ? hmb : (const uint8_t *)"", hmb, hm_sz};

    /* 8. RECEIPTS */
    uint32_t nr_rec = (ctx->receipt_seq < ctx->receipt_cap) ? (uint32_t)ctx->receipt_seq : ctx->receipt_cap;
    size_t rec_sz = 8u + (size_t)nr_rec * sizeof(AsiMfReceipt);
    uint8_t *recb = (uint8_t *)calloc(1u, rec_sz);
    if (recb) {
        put_u64_le(recb, ctx->receipt_seq);
        if (nr_rec > 0) memcpy(recb + 8u, ctx->receipts, (size_t)nr_rec * sizeof(AsiMfReceipt));
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_RECEIPTS, nr_rec, recb ? recb : (const uint8_t *)"", recb, recb ? rec_sz : 0u};

    /* 9. PROVENANCE (slot_sha256 + base_weights_sha256) */
    size_t prv_sz = (size_t)n * 32u + 32u;
    uint8_t *prvb = (uint8_t *)calloc(1u, prv_sz);
    if (prvb) {
        if (n > 0) memcpy(prvb, ctx->slot_sha256, (size_t)n * 32u);
        if (ctx->has_base_weights_sha256) memcpy(prvb + (size_t)n * 32u, ctx->base_weights_sha256, 32u);
    }
    subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_PROVENANCE, 0u, prvb ? prvb : (const uint8_t *)"", prvb, prvb ? prv_sz : 0u};

    /* 10. PORTABLE_STATE (D-005) */
    {
        size_t ps_sz = 16u + (size_t)n * sizeof(uint32_t)
                     + (size_t)ctx->n_reflections * sizeof(AsiMfReflectionRecord)
                     + (size_t)ctx->n_conflict_decisions * sizeof(AsiMfConflictDecision)
                     + (size_t)ctx->n_lobby_decisions * sizeof(AsiMfLobbyDecision);
        uint8_t *pb = (uint8_t *)calloc(1u, ps_sz);
        if (pb) {
            put_u32_le(pb + 0, n);
            put_u32_le(pb + 4, ctx->n_reflections);
            put_u32_le(pb + 8, ctx->n_conflict_decisions);
            put_u32_le(pb + 12, ctx->n_lobby_decisions);
            size_t pp = 16u;
            if (n > 0 && ctx->slot_lifecycle) { memcpy(pb + pp, ctx->slot_lifecycle, (size_t)n * sizeof(uint32_t)); pp += (size_t)n * sizeof(uint32_t); }
            if (ctx->n_reflections > 0 && ctx->reflections) { size_t s = (size_t)ctx->n_reflections * sizeof(AsiMfReflectionRecord); memcpy(pb + pp, ctx->reflections, s); pp += s; }
            if (ctx->n_conflict_decisions > 0 && ctx->conflict_decisions) { size_t s = (size_t)ctx->n_conflict_decisions * sizeof(AsiMfConflictDecision); memcpy(pb + pp, ctx->conflict_decisions, s); pp += s; }
            if (ctx->n_lobby_decisions > 0 && ctx->lobby_decisions) { size_t s = (size_t)ctx->n_lobby_decisions * sizeof(AsiMfLobbyDecision); memcpy(pb + pp, ctx->lobby_decisions, s); pp += s; }
            subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_PORTABLE_STATE, 0u, pb, pb, pp};
        }
    }

    /* 11. KEY_SKETCH */
    if (n > 0 && ctx->K_sketch) {
        size_t sk_sz = (size_t)n * ctx->sketch_words * 2u * sizeof(uint64_t);
        subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_KEY_SKETCH, ctx->sketch_words, (const uint8_t *)ctx->K_sketch, NULL, sk_sz};
    }

    /* 12. TYPED48 (0x0010) */
    if (n > 0 && ctx->has_typed && ctx->typed_slots) {
        int any_t = 0;
        for (uint32_t i = 0; i < n; ++i) if (ctx->has_typed[i]) { any_t = 1; break; }
        if (any_t) {
            size_t tsz = 4u + (size_t)n * (1u + sizeof(AsiMfTypedSlot));
            uint8_t *tb = (uint8_t *)calloc(1u, tsz);
            if (tb) {
                put_u32_le(tb, n);
                memcpy(tb + 4u, ctx->has_typed, (size_t)n);
                memcpy(tb + 4u + (size_t)n, ctx->typed_slots, (size_t)n * sizeof(AsiMfTypedSlot));
                subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_TYPED48, 0u, tb, tb, tsz};
            }
        }
    }

    /* 13. PROTO1X16_CB (0x0011) */
    {
        int has_cb = (ctx->proto_k > 0 && ctx->proto_codebook != NULL);
        int any_codes = 0;
        size_t total_codes = 0;
        if (n > 0 && ctx->proto_n_tokens && ctx->proto_codes) {
            for (uint32_t i = 0; i < n; ++i) {
                if (ctx->proto_n_tokens[i] > 0) { any_codes = 1; total_codes += ctx->proto_n_tokens[i]; }
            }
        }
        if (has_cb || any_codes) {
            size_t cb_elems = has_cb ? ((size_t)ctx->proto_k * ctx->proto_dim) : 0u;
            size_t psz = 12u + cb_elems * sizeof(float) + (any_codes ? (size_t)n * sizeof(uint32_t) : 0u) + total_codes * sizeof(uint16_t);
            uint8_t *pb = (uint8_t *)calloc(1u, psz);
            if (pb) {
                put_u32_le(pb + 0, ctx->proto_k);
                put_u32_le(pb + 4, ctx->proto_dim);
                put_u32_le(pb + 8, any_codes ? n : 0u);
                size_t pp = 12u;
                if (cb_elems > 0) {
                    memcpy(pb + pp, ctx->proto_codebook, cb_elems * sizeof(float));
                    pp += cb_elems * sizeof(float);
                }
                if (any_codes) {
                    memcpy(pb + pp, ctx->proto_n_tokens, (size_t)n * sizeof(uint32_t));
                    pp += (size_t)n * sizeof(uint32_t);
                    for (uint32_t i = 0; i < n; ++i) {
                        if (ctx->proto_n_tokens[i] > 0 && ctx->proto_codes[i]) {
                            size_t csz = (size_t)ctx->proto_n_tokens[i] * sizeof(uint16_t);
                            memcpy(pb + pp, ctx->proto_codes[i], csz);
                            pp += csz;
                        }
                    }
                }
                subs[n_sub++] = (MfSubBlob){ASI_MF_SUB_PROTO1X16_CB, 0u, pb, pb, pp};
            }
        }
    }

    size_t dir_off = sizeof(AsiMemoryFabricHeader);
    size_t data_off = dir_off + (size_t)n_sub * sizeof(AsiMfSubSectionEntry);
    size_t total = data_off;
    for (uint32_t i = 0; i < n_sub; ++i) total += subs[i].size;

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) { for (uint32_t i = 0; i < n_sub; ++i) free(subs[i].owned); return -1; }
    AsiMemoryFabricHeader hdr;
    mf_fill_hdr(ctx, &hdr, 2u);
    hdr.reserved1 = n_sub;
    memcpy(buf, &hdr, sizeof(hdr));
    size_t cur = data_off;
    for (uint32_t i = 0; i < n_sub; ++i) {
        AsiMfSubSectionEntry e;
        e.sub_type = subs[i].type;
        e.flags = subs[i].flags;
        e.offset = (uint64_t)cur;
        e.size = (uint64_t)subs[i].size;
        e.checksum = (subs[i].size > 0 && subs[i].data) ? mf_crc64_ecma(subs[i].data, subs[i].size) : 0u;
        memcpy(buf + dir_off + (size_t)i * sizeof(AsiMfSubSectionEntry), &e, sizeof(e));
        if (subs[i].size > 0 && subs[i].data) memcpy(buf + cur, subs[i].data, subs[i].size);
        cur += subs[i].size;
        free(subs[i].owned);
    }
    *out_buf = buf;
    *out_sz = total;
    return 0;
}

static int mf_deserialize_asimf002(const uint8_t *base, size_t sz, AsiMfContext **out_ctx, char *err_buf, size_t err_cap) {
    if (sz < sizeof(AsiMemoryFabricHeader) || memcmp(base, "ASIMF002", 8u) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "bad ASIMF002 magic");
        return -2;
    }
    AsiMemoryFabricHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    uint32_t exp_kd = (hdr.d_k <= ASI_MF_ELLA_K_MAX) ? hdr.d_k : ASI_MF_ELLA_K_MAX;
    if (hdr.format_version != 2u || hdr.d_k == 0 || hdr.d_v == 0 || hdr.d_ctx == 0 ||
        hdr.ella_k_dim != exp_kd) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASIMF002 header dims");
        return -5;
    }
    uint32_t n_sub = hdr.reserved1;
    if (n_sub < 9u || n_sub > 32u || sizeof(AsiMemoryFabricHeader) + (size_t)n_sub * sizeof(AsiMfSubSectionEntry) > sz) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "corrupt ASIMF002 directory");
        return -5;
    }
    const AsiMfSubSectionEntry *entries = (const AsiMfSubSectionEntry *)(base + sizeof(AsiMemoryFabricHeader));
    const AsiMfSubSectionEntry *by_type[32];
    memset(by_type, 0, sizeof(by_type));
    for (uint32_t i = 0; i < n_sub; ++i) {
        if (entries[i].offset + entries[i].size > sz) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIMF002 subsection OOB");
            return -5;
        }
        if (entries[i].size > 0) {
            uint64_t crc = mf_crc64_ecma(base + entries[i].offset, (size_t)entries[i].size);
            if (crc != entries[i].checksum) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIMF002 subsection CRC-64 mismatch");
                return -4;
            }
        }
        if (entries[i].sub_type < 32u) by_type[entries[i].sub_type] = &entries[i];
    }
    for (uint32_t req = 1u; req <= 9u; ++req) {
        if (!by_type[req]) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing required ASIMF002 subsection %u", req);
            return -5;
        }
    }

    AsiMfEncoding enc = (AsiMfEncoding)hdr.flags;
    AsiMfContext *ctx = mf_create_internal(hdr.capacity > hdr.n_slots ? hdr.capacity : (hdr.n_slots + 16u),
                                           hdr.d_k, hdr.d_v, hdr.d_ctx, 4096u, enc, 0u, 0);
    if (!ctx) return -1;
    ctx->n_slots = hdr.n_slots;
    ctx->n_fail_slots = hdr.n_fail_slots;
    ctx->commit_seq = hdr.commit_seq;
    ctx->snapshot_epoch = hdr.snapshot_epoch;
    ctx->clock_ns = (int64_t)hdr.reserved2;
    if (hdr.reserved0) ctx->has_base_weights_sha256 = 1;

    uint32_t n = hdr.n_slots;
    if (n > 0) {
        size_t k_row = (enc == ASI_MF_FP64) ? (size_t)ctx->d_k * sizeof(double) : ctx->k_q_bytes;
        size_t v_row = (enc == ASI_MF_FP64) ? (size_t)ctx->d_v * sizeof(double) : ctx->v_q_bytes;
        if (by_type[ASI_MF_SUB_SLOT_KEYS]->size != (size_t)n * k_row ||
            by_type[ASI_MF_SUB_SLOT_VALUES]->size != (size_t)n * v_row) {
            asi_mf_destroy(ctx);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIMF002 KV size mismatch");
            return -5;
        }
        if (enc == ASI_MF_FP64) {
            memcpy(ctx->K, base + by_type[ASI_MF_SUB_SLOT_KEYS]->offset, (size_t)n * k_row);
            memcpy(ctx->V, base + by_type[ASI_MF_SUB_SLOT_VALUES]->offset, (size_t)n * v_row);
        } else {
            memcpy(ctx->K_q, base + by_type[ASI_MF_SUB_SLOT_KEYS]->offset, (size_t)n * k_row);
            memcpy(ctx->V_q, base + by_type[ASI_MF_SUB_SLOT_VALUES]->offset, (size_t)n * v_row);
        }
    }

    {
        const uint8_t *mp = base + by_type[ASI_MF_SUB_SLOT_META]->offset;
        size_t msz = (size_t)by_type[ASI_MF_SUB_SLOT_META]->size;
        size_t exp_msz = (size_t)n * (5u * sizeof(uint32_t) + 3u * sizeof(int32_t) + 3u * sizeof(double) + 4u * sizeof(int64_t)) + sizeof(ctx->ladc_heat);
        if (msz != exp_msz) {
            asi_mf_destroy(ctx);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIMF002 meta size mismatch");
            return -5;
        }
        size_t p = 0;
        #define MR(ptr, sz_r) do { if ((sz_r) > 0) { memcpy((ptr), mp + p, (sz_r)); p += (sz_r); } } while (0)
        MR(ctx->slot_flags, (size_t)n * sizeof(uint32_t));
        MR(ctx->slot_room, (size_t)n * sizeof(uint32_t));
        MR(ctx->slot_scope, (size_t)n * sizeof(uint32_t));
        MR(ctx->slot_type, (size_t)n * sizeof(uint32_t));
        MR(ctx->slot_stage, (size_t)n * sizeof(uint32_t));
        MR(ctx->supersedes_slot, (size_t)n * sizeof(int32_t));
        MR(ctx->superseded_by, (size_t)n * sizeof(int32_t));
        MR(ctx->access_count, (size_t)n * sizeof(int32_t));
        MR(ctx->gamma_gate, (size_t)n * sizeof(double));
        MR(ctx->confidence, (size_t)n * sizeof(double));
        MR(ctx->decay_rate, (size_t)n * sizeof(double));
        MR(ctx->created_at_ns, (size_t)n * sizeof(int64_t));
        MR(ctx->valid_from_ns, (size_t)n * sizeof(int64_t));
        MR(ctx->valid_until_ns, (size_t)n * sizeof(int64_t));
        MR(ctx->last_accessed_ns, (size_t)n * sizeof(int64_t));
        MR(ctx->ladc_heat, sizeof(ctx->ladc_heat));
        #undef MR
        for (uint32_t i = 0; i < n; ++i) {
            if (ctx->slot_room[i] >= ASI_MF_MAX_ROOMS) {
                asi_mf_destroy(ctx);
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "slot_room out of range");
                return -5;
            }
        }
    }

    if (n > 0) {
        const uint8_t *fp = base + by_type[ASI_MF_SUB_FUR_ELLA]->offset;
        size_t ecov_sz = (size_t)n * ctx->ella_k_dim * ctx->ella_k_dim * sizeof(double);
        size_t off = 0;
        memcpy(ctx->fur_P, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_N_eff, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_U, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_W, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_credit_bias, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_last_hours, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->fur_last_actor, fp + off, (size_t)n * sizeof(uint32_t)); off += (size_t)n * sizeof(uint32_t);
        memcpy(ctx->ella_pos_mass, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->ella_neg_mass, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->ella_lambda_max, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        memcpy(ctx->ella_status, fp + off, (size_t)n * sizeof(uint32_t)); off += (size_t)n * sizeof(uint32_t);
        memcpy(ctx->ella_update_cnt, fp + off, (size_t)n * sizeof(uint32_t)); off += (size_t)n * sizeof(uint32_t);
        memcpy(ctx->ella_root_cnt, fp + off, (size_t)n * sizeof(uint32_t)); off += (size_t)n * sizeof(uint32_t);
        memcpy(ctx->ella_assessor_cnt, fp + off, (size_t)n * sizeof(uint32_t)); off += (size_t)n * sizeof(uint32_t);
        memcpy(ctx->ella_r_eff, fp + off, (size_t)n * sizeof(double)); off += (size_t)n * sizeof(double);
        {
            int has_nonzero_cov = 0;
            for (size_t z = 0; z < ecov_sz; ++z) {
                if (fp[off + z] != 0u) { has_nonzero_cov = 1; break; }
            }
            if (has_nonzero_cov) {
                if (ensure_ella_buffers(ctx) != 0) { asi_mf_destroy(ctx); return -1; }
                memcpy(ctx->ella_cov, fp + off, ecov_sz);
            }
            off += ecov_sz;
        }
        memcpy(ctx->prop_slot_hash, fp + off, (size_t)n * 32u); off += (size_t)n * 32u;
        memcpy(ctx->prop_val_hash, fp + off, (size_t)n * 32u); off += (size_t)n * 32u;
        memcpy(ctx->prop_polarity, fp + off, (size_t)n); off += (size_t)n;
        memcpy(ctx->has_prop, fp + off, (size_t)n);
    }

    if (ctx->n_fail_slots > 0) {
        size_t nf = ctx->n_fail_slots;
        const uint8_t *fp = base + by_type[ASI_MF_SUB_FAIL_BANK]->offset;
        size_t off = 0;
        memcpy(ctx->K_fail, fp + off, nf * ctx->d_k * sizeof(double)); off += nf * ctx->d_k * sizeof(double);
        memcpy(ctx->V_fail, fp + off, nf * ctx->d_v * sizeof(double)); off += nf * ctx->d_v * sizeof(double);
        memcpy(ctx->fail_severity, fp + off, nf * sizeof(double)); off += nf * sizeof(double);
        memcpy(ctx->fail_room, fp + off, nf * sizeof(uint32_t)); off += nf * sizeof(uint32_t);
        memcpy(ctx->fail_scope, fp + off, nf * sizeof(uint32_t));
    }

    if (hdr.csr_rows > 0 && by_type[ASI_MF_SUB_CSR_GRAPH]->size > 0) {
        const uint8_t *cp = base + by_type[ASI_MF_SUB_CSR_GRAPH]->offset;
        size_t rp_sz = (size_t)(hdr.csr_rows + 1u) * sizeof(int32_t);
        if (by_type[ASI_MF_SUB_CSR_GRAPH]->size < rp_sz) {
            asi_mf_destroy(ctx); return -5;
        }
        const int32_t *rp = (const int32_t *)cp;
        if (rp[0] != 0 || rp[hdr.csr_rows] != (int32_t)hdr.csr_nnz) {
            asi_mf_destroy(ctx);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "bad csr_row_ptr");
            return -5;
        }
        for (uint32_t r = 0; r < hdr.csr_rows; ++r) {
            if (rp[r] > rp[r + 1u]) {
                asi_mf_destroy(ctx);
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "non-monotonic csr_row_ptr");
                return -5;
            }
        }
        const int32_t *ci = (const int32_t *)(cp + rp_sz);
        const double *cv = (const double *)(cp + rp_sz + (size_t)hdr.csr_nnz * sizeof(int32_t));
        const uint8_t *ce = cp + rp_sz + (size_t)hdr.csr_nnz * (sizeof(int32_t) + sizeof(double));
        asi_mf_set_csr_graph(ctx, rp, ci, cv, ce, hdr.csr_rows, hdr.csr_nnz);
    }

    if (hdr.n_ltm_leaves > 0 && by_type[ASI_MF_SUB_HMOP_LTM]->size > 0) {
        ctx->ltm_leaf_cap = hdr.n_ltm_leaves;
        ctx->n_ltm_leaves = hdr.n_ltm_leaves;
        size_t csz = (size_t)hdr.n_ltm_leaves * ctx->d_k * sizeof(double);
        size_t wsz = (size_t)hdr.n_ltm_leaves * ctx->d_v * ctx->d_k * sizeof(double);
        ctx->ltm_centroids = (double *)malloc(csz);
        ctx->ltm_W = (double *)malloc(wsz);
        const uint8_t *hp = base + by_type[ASI_MF_SUB_HMOP_LTM]->offset;
        memcpy(ctx->ltm_centroids, hp, csz);
        memcpy(ctx->ltm_W, hp + csz, wsz);
    }

    if (by_type[ASI_MF_SUB_RECEIPTS]->size >= 8u) {
        const uint8_t *rp = base + by_type[ASI_MF_SUB_RECEIPTS]->offset;
        ctx->receipt_seq = get_u64_le(rp);
        uint32_t nr = by_type[ASI_MF_SUB_RECEIPTS]->flags;
        if (nr > 0 && nr <= ctx->receipt_cap && by_type[ASI_MF_SUB_RECEIPTS]->size >= 8u + (size_t)nr * sizeof(AsiMfReceipt)) {
            memcpy(ctx->receipts, rp + 8u, (size_t)nr * sizeof(AsiMfReceipt));
        }
    }

    {
        const uint8_t *prvp = base + by_type[ASI_MF_SUB_PROVENANCE]->offset;
        if (n > 0) memcpy(ctx->slot_sha256, prvp, (size_t)n * 32u);
        if (hdr.reserved0 && by_type[ASI_MF_SUB_PROVENANCE]->size >= (size_t)n * 32u + 32u) {
            memcpy(ctx->base_weights_sha256, prvp + (size_t)n * 32u, 32u);
        }
    }

    if (by_type[ASI_MF_SUB_PORTABLE_STATE] && by_type[ASI_MF_SUB_PORTABLE_STATE]->size >= 16u) {
        const uint8_t *pp = base + by_type[ASI_MF_SUB_PORTABLE_STATE]->offset;
        uint32_t pn = get_u32_le(pp + 0);
        uint32_t nr = get_u32_le(pp + 4);
        uint32_t nc = get_u32_le(pp + 8);
        uint32_t nl = get_u32_le(pp + 12);
        size_t off = 16u;
        if (pn == n && pn > 0) {
            memcpy(ctx->slot_lifecycle, pp + off, (size_t)pn * sizeof(uint32_t));
            off += (size_t)pn * sizeof(uint32_t);
        }
        if (nr > 0) {
            ctx->reflection_cap = nr; ctx->n_reflections = nr;
            ctx->reflections = (AsiMfReflectionRecord *)malloc((size_t)nr * sizeof(AsiMfReflectionRecord));
            memcpy(ctx->reflections, pp + off, (size_t)nr * sizeof(AsiMfReflectionRecord));
            off += (size_t)nr * sizeof(AsiMfReflectionRecord);
        }
        if (nc > 0) {
            ctx->conflict_decision_cap = nc; ctx->n_conflict_decisions = nc;
            ctx->conflict_decisions = (AsiMfConflictDecision *)malloc((size_t)nc * sizeof(AsiMfConflictDecision));
            memcpy(ctx->conflict_decisions, pp + off, (size_t)nc * sizeof(AsiMfConflictDecision));
            off += (size_t)nc * sizeof(AsiMfConflictDecision);
        }
        if (nl > 0) {
            ctx->lobby_decision_cap = nl; ctx->n_lobby_decisions = nl;
            ctx->lobby_decisions = (AsiMfLobbyDecision *)malloc((size_t)nl * sizeof(AsiMfLobbyDecision));
            memcpy(ctx->lobby_decisions, pp + off, (size_t)nl * sizeof(AsiMfLobbyDecision));
        }
    }

    if (by_type[ASI_MF_SUB_KEY_SKETCH] && n > 0) {
        size_t exp_sk = (size_t)n * ctx->sketch_words * 2u * sizeof(uint64_t);
        if (by_type[ASI_MF_SUB_KEY_SKETCH]->size == exp_sk)
            memcpy(ctx->K_sketch, base + by_type[ASI_MF_SUB_KEY_SKETCH]->offset, exp_sk);
    }

    if (by_type[ASI_MF_SUB_TYPED48] && by_type[ASI_MF_SUB_TYPED48]->size >= 4u) {
        const uint8_t *tp = base + by_type[ASI_MF_SUB_TYPED48]->offset;
        uint32_t tn = get_u32_le(tp);
        if (tn == n && tn > 0 && by_type[ASI_MF_SUB_TYPED48]->size >= 4u + (size_t)tn * (1u + sizeof(AsiMfTypedSlot))) {
            memcpy(ctx->has_typed, tp + 4u, (size_t)tn);
            memcpy(ctx->typed_slots, tp + 4u + (size_t)tn, (size_t)tn * sizeof(AsiMfTypedSlot));
        }
    }

    if (by_type[ASI_MF_SUB_PROTO1X16_CB] && by_type[ASI_MF_SUB_PROTO1X16_CB]->size >= 12u) {
        const uint8_t *pp = base + by_type[ASI_MF_SUB_PROTO1X16_CB]->offset;
        uint32_t pk = get_u32_le(pp + 0);
        uint32_t pd = get_u32_le(pp + 4);
        uint32_t pn = get_u32_le(pp + 8);
        size_t off = 12u;
        if (pk > 0 && pd > 0) {
            size_t csz = (size_t)pk * pd * sizeof(float);
            ctx->proto_k = pk; ctx->proto_dim = pd;
            ctx->proto_codebook = (float *)malloc(csz);
            memcpy(ctx->proto_codebook, pp + off, csz);
            off += csz;
        }
        if (pn == n && pn > 0) {
            memcpy(ctx->proto_n_tokens, pp + off, (size_t)pn * sizeof(uint32_t));
            off += (size_t)pn * sizeof(uint32_t);
            for (uint32_t i = 0; i < pn; ++i) {
                uint32_t nt = ctx->proto_n_tokens[i];
                if (nt > 0) {
                    ctx->proto_codes[i] = (uint16_t *)malloc((size_t)nt * sizeof(uint16_t));
                    memcpy(ctx->proto_codes[i], pp + off, (size_t)nt * sizeof(uint16_t));
                    off += (size_t)nt * sizeof(uint16_t);
                }
            }
        }
    }

    recompute_bank_sha256(ctx);
    if (memcmp(ctx->bank_sha256, hdr.bank_sha256, 32u) != 0) {
        asi_mf_destroy(ctx);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIMF002 bank_sha256 tamper detected");
        return -4;
    }
    *out_ctx = ctx;
    return 0;
}

static int mf_write_v2_file(const uint8_t *mf_buf, size_t mf_sz, const char *out_path, int inject_legacy_bytecode_test) {
    uint32_t n_sec = inject_legacy_bytecode_test ? 2u : 1u;
    uint64_t tbl_off = sizeof(AsiMfV2Header);
    uint64_t sec_off = mf_align_page(tbl_off + (uint64_t)n_sec * sizeof(AsiMfV2SectionEntry));
    if (sec_off < 8192u) sec_off = 8192u;
    uint64_t total_sz = sec_off + (uint64_t)mf_sz;

    AsiMfV2Header vh;
    memset(&vh, 0, sizeof(vh));
    vh.magic = ASI_MF_V2_MAGIC;
    vh.version = ASI_MF_V2_VERSION;
    vh.arch_id = 1u;
    vh.n_sections = n_sec;
    vh.total_size = total_sz;
    vh.section_table_offset = tbl_off;

    AsiMfV2SectionEntry secs[2];
    memset(secs, 0, sizeof(secs));
    secs[0].type = ASI_MF_SEC_MEMORY_FABRIC;
    secs[0].offset = sec_off;
    secs[0].size = (uint64_t)mf_sz;
    secs[0].checksum = mf_crc64_ecma(mf_buf, mf_sz);
    if (inject_legacy_bytecode_test) {
        secs[1].type = ASI_MF_SEC_BYTECODE_LEGACY;
        secs[1].offset = sec_off;
        secs[1].size = 0u;
        secs[1].checksum = 0u;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) return -1;
    fwrite(&vh, 1u, sizeof(vh), fp);
    fwrite(secs, sizeof(AsiMfV2SectionEntry), n_sec, fp);
    long cur = ftell(fp);
    while ((uint64_t)cur < sec_off) { fputc(0, fp); cur++; }
    if (mf_sz > 0) fwrite(mf_buf, 1u, mf_sz, fp);
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    return 0;
}

int asi_mf_pack_asi_v2(const AsiMfContext *ctx, const char *out_path, int inject_legacy_bytecode_test) {
    if (!ctx || !out_path) return -1;
    uint8_t *mf_buf = NULL;
    size_t mf_sz = 0;
    if (mf_serialize_asimf002(ctx, &mf_buf, &mf_sz) != 0) return -1;
    int rc = mf_write_v2_file(mf_buf, mf_sz, out_path, inject_legacy_bytecode_test);
    free(mf_buf);
    return rc;
}

int asi_mf_pack_asi_v1_compat(const AsiMfContext *ctx, const char *out_path) {
    if (!ctx || !out_path || ctx->encoding != ASI_MF_FP64) return -1;
    uint32_t n = ctx->n_slots;
    size_t k_bytes = (size_t)n * ctx->d_k * sizeof(double);
    size_t v_bytes = (size_t)n * ctx->d_v * sizeof(double);
    size_t u32_bytes = (size_t)n * sizeof(uint32_t);
    size_t i32_bytes = (size_t)n * sizeof(int32_t);
    size_t f64_bytes = (size_t)n * sizeof(double);
    size_t i64_bytes = (size_t)n * sizeof(int64_t);
    size_t sha_bytes = (size_t)n * 32u;
    size_t kf_bytes = (size_t)ctx->n_fail_slots * ctx->d_k * sizeof(double);
    size_t vf_bytes = (size_t)ctx->n_fail_slots * ctx->d_v * sizeof(double);
    size_t fs_bytes = (size_t)ctx->n_fail_slots * sizeof(double);
    size_t sz = sizeof(AsiMemoryFabricHeader) + k_bytes + v_bytes + 6u * u32_bytes + 3u * i32_bytes + 6u * f64_bytes + 4u * i64_bytes + sha_bytes + sizeof(ctx->ladc_heat) + kf_bytes + vf_bytes + fs_bytes;
    uint8_t *buf = (uint8_t *)calloc(1u, sz);
    if (!buf) return -1;
    AsiMemoryFabricHeader hdr;
    mf_fill_hdr(ctx, &hdr, 1u);
    size_t p = 0;
    #define WB(ptr, s) do { if ((s) > 0) { memcpy(buf + p, (ptr), (s)); p += (s); } } while (0)
    WB(&hdr, sizeof(hdr));
    WB(ctx->K, k_bytes); WB(ctx->V, v_bytes);
    WB(ctx->slot_flags, u32_bytes); WB(ctx->slot_room, u32_bytes); WB(ctx->slot_scope, u32_bytes);
    WB(ctx->slot_type, u32_bytes); WB(ctx->slot_stage, u32_bytes); WB(ctx->ella_status, u32_bytes);
    WB(ctx->supersedes_slot, i32_bytes); WB(ctx->superseded_by, i32_bytes); WB(ctx->access_count, i32_bytes);
    WB(ctx->gamma_gate, f64_bytes); WB(ctx->confidence, f64_bytes); WB(ctx->decay_rate, f64_bytes); WB(ctx->fur_U, f64_bytes);
    WB(ctx->fur_credit_bias, f64_bytes); WB(ctx->ella_r_eff, f64_bytes);
    WB(ctx->created_at_ns, i64_bytes); WB(ctx->valid_from_ns, i64_bytes); WB(ctx->valid_until_ns, i64_bytes); WB(ctx->last_accessed_ns, i64_bytes);
    WB(ctx->slot_sha256, sha_bytes); WB(ctx->ladc_heat, sizeof(ctx->ladc_heat));
    WB(ctx->K_fail, kf_bytes); WB(ctx->V_fail, vf_bytes); WB(ctx->fail_severity, fs_bytes);
    #undef WB
    int rc = mf_write_v2_file(buf, p, out_path, 0);
    free(buf);
    return rc;
}

int asi_mf_load_asi_v2(const char *in_path, AsiMfContext **out_ctx, char *err_buf, size_t err_cap) {
    if (!in_path || !out_ctx) return -1;
    *out_ctx = NULL;
    FILE *fp = fopen(in_path, "rb");
    if (!fp) { if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open cartridge"); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz_l < (long)sizeof(AsiMfV2Header)) { fclose(fp); if (err_buf && err_cap) snprintf(err_buf, err_cap, "file too small"); return -2; }
    size_t sz = (size_t)sz_l;
    AsiMfV2Header vh;
    if (fread(&vh, 1u, sizeof(vh), fp) != sizeof(vh)) { fclose(fp); return -2; }
    if (vh.magic != ASI_MF_V2_MAGIC || vh.version != ASI_MF_V2_VERSION || vh.n_sections == 0 || vh.n_sections > 64u || vh.total_size > sz) {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI v2 header");
        return -2;
    }
    uint64_t tbl_end = vh.section_table_offset + (uint64_t)vh.n_sections * sizeof(AsiMfV2SectionEntry);
    if (vh.section_table_offset < sizeof(AsiMfV2Header) || tbl_end > sz) {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "section table OOB");
        return -2;
    }
    AsiMfV2SectionEntry *secs = (AsiMfV2SectionEntry *)malloc((size_t)vh.n_sections * sizeof(AsiMfV2SectionEntry));
    fseek(fp, (long)vh.section_table_offset, SEEK_SET);
    if (fread(secs, sizeof(AsiMfV2SectionEntry), vh.n_sections, fp) != vh.n_sections) { free(secs); fclose(fp); return -2; }

    const AsiMfV2SectionEntry *mf_sec = NULL;
    for (uint32_t i = 0; i < vh.n_sections; ++i) {
        if (secs[i].type == ASI_MF_SEC_BYTECODE_LEGACY) {
            free(secs); fclose(fp);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASI_SEC_BYTECODE_LEGACY (0x05) rejected");
            return -3;
        }
        if (secs[i].type == ASI_MF_SEC_MEMORY_FABRIC) mf_sec = &secs[i];
    }
    if (!mf_sec) {
        free(secs); fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing 0x03 section");
        return -5;
    }
    if (mf_sec->offset + mf_sec->size > sz || mf_sec->size < 16u) {
        free(secs); fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "truncated 0x03 section");
        return -2;
    }
    uint8_t *mf_buf = (uint8_t *)malloc((size_t)mf_sec->size);
    if (!mf_buf) { free(secs); fclose(fp); return -1; }
    fseek(fp, (long)mf_sec->offset, SEEK_SET);
    if (fread(mf_buf, 1u, (size_t)mf_sec->size, fp) != (size_t)mf_sec->size) {
        free(mf_buf); free(secs); fclose(fp); return -2;
    }
    fclose(fp);
    uint64_t crc = mf_crc64_ecma(mf_buf, (size_t)mf_sec->size);
    if (crc != mf_sec->checksum) {
        free(mf_buf); free(secs);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "0x03 CRC-64 mismatch");
        return -4;
    }
    free(secs);

    int rc = 0;
    if (memcmp(mf_buf, "ASIMF002", 8u) == 0) {
        rc = mf_deserialize_asimf002(mf_buf, (size_t)mf_sec->size, out_ctx, err_buf, err_cap);
    } else if (memcmp(mf_buf, "ASIMF001", 8u) == 0 && mf_sec->size >= sizeof(AsiMemoryFabricHeader)) {
        AsiMemoryFabricHeader hdr;
        memcpy(&hdr, mf_buf, sizeof(hdr));
        AsiMfContext *ctx = asi_mf_create(hdr.capacity > hdr.n_slots ? hdr.capacity : hdr.n_slots + 16u, hdr.d_k, hdr.d_v, hdr.d_ctx, 4096u);
        if (!ctx) { free(mf_buf); return -1; }
        ctx->n_slots = hdr.n_slots; ctx->n_fail_slots = hdr.n_fail_slots;
        ctx->commit_seq = hdr.commit_seq; ctx->snapshot_epoch = hdr.snapshot_epoch;
        uint32_t n = hdr.n_slots;
        size_t p = sizeof(hdr);
        #define RB(ptr, s) do { if ((s) > 0 && p + (s) <= mf_sec->size) { memcpy((ptr), mf_buf + p, (s)); p += (s); } } while (0)
        RB(ctx->K, (size_t)n * ctx->d_k * sizeof(double));
        RB(ctx->V, (size_t)n * ctx->d_v * sizeof(double));
        RB(ctx->slot_flags, (size_t)n * sizeof(uint32_t));
        RB(ctx->slot_room, (size_t)n * sizeof(uint32_t));
        RB(ctx->slot_scope, (size_t)n * sizeof(uint32_t));
        RB(ctx->slot_type, (size_t)n * sizeof(uint32_t));
        RB(ctx->slot_stage, (size_t)n * sizeof(uint32_t));
        RB(ctx->ella_status, (size_t)n * sizeof(uint32_t));
        RB(ctx->supersedes_slot, (size_t)n * sizeof(int32_t));
        RB(ctx->superseded_by, (size_t)n * sizeof(int32_t));
        RB(ctx->access_count, (size_t)n * sizeof(int32_t));
        RB(ctx->gamma_gate, (size_t)n * sizeof(double));
        RB(ctx->confidence, (size_t)n * sizeof(double));
        RB(ctx->decay_rate, (size_t)n * sizeof(double));
        RB(ctx->fur_U, (size_t)n * sizeof(double));
        RB(ctx->fur_credit_bias, (size_t)n * sizeof(double));
        RB(ctx->ella_r_eff, (size_t)n * sizeof(double));
        RB(ctx->created_at_ns, (size_t)n * sizeof(int64_t));
        RB(ctx->valid_from_ns, (size_t)n * sizeof(int64_t));
        RB(ctx->valid_until_ns, (size_t)n * sizeof(int64_t));
        RB(ctx->last_accessed_ns, (size_t)n * sizeof(int64_t));
        RB(ctx->slot_sha256, (size_t)n * 32u);
        RB(ctx->ladc_heat, sizeof(ctx->ladc_heat));
        RB(ctx->K_fail, (size_t)ctx->n_fail_slots * ctx->d_k * sizeof(double));
        RB(ctx->V_fail, (size_t)ctx->n_fail_slots * ctx->d_v * sizeof(double));
        RB(ctx->fail_severity, (size_t)ctx->n_fail_slots * sizeof(double));
        #undef RB
        recompute_bank_sha256(ctx);
        if (memcmp(ctx->bank_sha256, hdr.bank_sha256, 32u) != 0) {
            asi_mf_destroy(ctx);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "v1 bank_sha256 mismatch");
            rc = -4;
        } else {
            *out_ctx = ctx;
        }
    } else {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unknown 0x03 magic");
        rc = -2;
    }
    free(mf_buf);
    return rc;
}

uint64_t asi_mf_receipt_count(const AsiMfContext *ctx) {
    return ctx ? ctx->receipt_seq : 0u;
}

uint32_t asi_mf_read_receipts(const AsiMfContext *ctx, uint64_t after_seq, AsiMfReceipt *out_buf, uint32_t max_count) {
    if (!ctx || !ctx->receipts || !out_buf || max_count == 0) return 0u;
    uint64_t oldest = (ctx->receipt_seq > ctx->receipt_cap) ? (ctx->receipt_seq - ctx->receipt_cap + 1u) : 1u;
    uint64_t start = (after_seq + 1u > oldest) ? (after_seq + 1u) : oldest;
    uint32_t n = 0u;
    for (uint64_t s = start; s <= ctx->receipt_seq && n < max_count; ++s) {
        out_buf[n++] = ctx->receipts[(uint32_t)((s - 1u) % ctx->receipt_cap)];
    }
    return n;
}

void asi_mf_set_base_weights_sha256(AsiMfContext *ctx, const uint8_t sha256[32]) {
    if (!ctx || !sha256) return;
    memcpy(ctx->base_weights_sha256, sha256, 32u);
    ctx->has_base_weights_sha256 = 1;
}

int asi_mf_get_base_weights_sha256(const AsiMfContext *ctx, uint8_t out_sha256[32]) {
    if (!ctx || !out_sha256 || !ctx->has_base_weights_sha256) return -1;
    memcpy(out_sha256, ctx->base_weights_sha256, 32u);
    return 0;
}

int64_t asi_mf_get_clock_ns(const AsiMfContext *ctx) {
    return ctx ? ctx->clock_ns : 0;
}

static struct {
    char     path[512];
    int64_t  mtime_ns;
    uint64_t size;
    uint8_t  sha[32];
    uint32_t hits;
} g_wsha_cache;

int asi_mf_compute_model_weights_sha256(const char *model_asi_path, uint8_t out_sha256[32], char *err_buf, size_t err_cap) {
    if (!model_asi_path || !out_sha256) return -1;
    struct stat st;
    if (stat(model_asi_path, &st) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot stat model");
        return -1;
    }
    int64_t mt = (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    if (strcmp(g_wsha_cache.path, model_asi_path) == 0 &&
        g_wsha_cache.mtime_ns == mt && g_wsha_cache.size == (uint64_t)st.st_size &&
        (g_wsha_cache.hits % 16u) != 15u) {
        g_wsha_cache.hits += 1u;
        memcpy(out_sha256, g_wsha_cache.sha, 32u);
        return 0;
    }
    FILE *fp = fopen(model_asi_path, "rb");
    if (!fp) { if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open model"); return -1; }
    AsiMfV2Header vh;
    if (fread(&vh, 1u, sizeof(vh), fp) != sizeof(vh) || vh.magic != ASI_MF_V2_MAGIC) {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI v2 header");
        return -2;
    }
    AsiMfV2SectionEntry *secs = (AsiMfV2SectionEntry *)malloc((size_t)vh.n_sections * sizeof(AsiMfV2SectionEntry));
    fseek(fp, (long)vh.section_table_offset, SEEK_SET);
    if (fread(secs, sizeof(AsiMfV2SectionEntry), vh.n_sections, fp) != vh.n_sections) {
        free(secs); fclose(fp); return -2;
    }
    const AsiMfV2SectionEntry *wsec = NULL;
    for (uint32_t i = 0; i < vh.n_sections; ++i) {
        if (secs[i].type == ASI_MF_SEC_WEIGHTS) { wsec = &secs[i]; break; }
    }
    if (!wsec) { free(secs); fclose(fp); return -2; }
    AsiSha256Ctx sc;
    asi_sha256_init(&sc);
    uint8_t *buf = (uint8_t *)malloc(1u << 20);
    fseek(fp, (long)wsec->offset, SEEK_SET);
    uint64_t rem = wsec->size;
    while (rem > 0) {
        size_t w = (rem > (1u << 20)) ? (1u << 20) : (size_t)rem;
        size_t g = fread(buf, 1u, w, fp);
        if (g == 0) break;
        asi_sha256_update(&sc, buf, g);
        rem -= g;
    }
    free(buf); free(secs); fclose(fp);
    if (rem != 0) return -2;
    asi_sha256_final(&sc, out_sha256);
    snprintf(g_wsha_cache.path, sizeof(g_wsha_cache.path), "%s", model_asi_path);
    g_wsha_cache.mtime_ns = mt;
    g_wsha_cache.size = (uint64_t)st.st_size;
    g_wsha_cache.hits = 1u;
    memcpy(g_wsha_cache.sha, out_sha256, 32u);
    return 0;
}

int asi_mf_verify_sidecar_binding(const AsiMfContext *ctx, const char *base_model_asi, char *err_buf, size_t err_cap) {
    if (!ctx || !base_model_asi) return -1;
    if (!ctx->has_base_weights_sha256) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "no base_weights_sha256");
        return -4;
    }
    uint8_t wsha[32];
    int rc = asi_mf_compute_model_weights_sha256(base_model_asi, wsha, err_buf, err_cap);
    if (rc != 0) return rc;
    if (memcmp(wsha, ctx->base_weights_sha256, 32u) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "0x02 weights SHA-256 mismatch");
        return -4;
    }
    return 0;
}

int asi_mf_pack_tail_into_unified_asi_ex(
    const char *base_model_asi, const AsiMfContext *ctx, const char *out_unified_asi,
    int verify_full_weights, char *err_buf, size_t err_cap)
{
    if (!base_model_asi || !ctx || !out_unified_asi) return -1;
    if (verify_full_weights) g_wsha_cache.hits = 15u;
    uint8_t wsha[32];
    int rc = asi_mf_compute_model_weights_sha256(base_model_asi, wsha, err_buf, err_cap);
    if (rc != 0) return rc;
    if (ctx->has_base_weights_sha256 && memcmp(wsha, ctx->base_weights_sha256, 32u) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "base_weights_sha256 mismatch");
        return -4;
    }
    uint8_t *mf_buf = NULL;
    size_t mf_sz = 0;
    if (mf_serialize_asimf002(ctx, &mf_buf, &mf_sz) != 0) return -1;

    int in_place = (strcmp(base_model_asi, out_unified_asi) == 0);
    if (in_place) {
        int fd = open(out_unified_asi, O_RDWR);
        if (fd < 0) { free(mf_buf); return -1; }
        AsiMfV2Header vh;
        if (mf_pread_all(fd, &vh, sizeof(vh), 0u) != 0 || vh.magic != ASI_MF_V2_MAGIC) {
            close(fd); free(mf_buf); return -2;
        }
        AsiMfV2SectionEntry *secs = (AsiMfV2SectionEntry *)calloc(vh.n_sections + 1u, sizeof(AsiMfV2SectionEntry));
        mf_pread_all(fd, secs, (size_t)vh.n_sections * sizeof(AsiMfV2SectionEntry), vh.section_table_offset);
        int mf_idx = -1;
        uint64_t tail_off = 0;
        for (uint32_t i = 0; i < vh.n_sections; ++i) {
            if (secs[i].type == ASI_MF_SEC_MEMORY_FABRIC) mf_idx = (int)i;
            else {
                uint64_t e = mf_align_page(secs[i].offset + secs[i].size);
                if (e > tail_off) tail_off = e;
            }
        }
        if (mf_idx < 0) { mf_idx = (int)vh.n_sections; vh.n_sections += 1u; }
        secs[mf_idx].type = ASI_MF_SEC_MEMORY_FABRIC;
        secs[mf_idx].flags = 0u;
        secs[mf_idx].offset = tail_off;
        secs[mf_idx].size = (uint64_t)mf_sz;
        secs[mf_idx].checksum = mf_crc64_ecma(mf_buf, mf_sz);
        vh.total_size = tail_off + (uint64_t)mf_sz;
        mf_pwrite_all(fd, mf_buf, mf_sz, tail_off);
        fdatasync(fd);
        mf_pwrite_all(fd, secs, (size_t)vh.n_sections * sizeof(AsiMfV2SectionEntry), vh.section_table_offset);
        mf_pwrite_all(fd, &vh, sizeof(vh), 0u);
        if (ftruncate(fd, (off_t)vh.total_size) != 0) {}
        fdatasync(fd);
        close(fd);
        free(secs); free(mf_buf);
        return 0;
    }

    FILE *in = fopen(base_model_asi, "rb");
    if (!in) { free(mf_buf); return -1; }
    fseek(in, 0, SEEK_END);
    long in_sz = ftell(in);
    fseek(in, 0, SEEK_SET);
    AsiMfV2Header vh;
    if (fread(&vh, 1u, sizeof(vh), in) != sizeof(vh) || vh.magic != ASI_MF_V2_MAGIC) {
        fclose(in); free(mf_buf); return -2;
    }
    AsiMfV2SectionEntry *secs = (AsiMfV2SectionEntry *)calloc(vh.n_sections + 1u, sizeof(AsiMfV2SectionEntry));
    fseek(in, (long)vh.section_table_offset, SEEK_SET);
    if (fread(secs, sizeof(AsiMfV2SectionEntry), vh.n_sections, in) != vh.n_sections) {
        fclose(in); free(secs); free(mf_buf); return -2;
    }

    uint64_t copy_end = (uint64_t)in_sz;
    int mf_idx = -1;
    for (uint32_t i = 0; i < vh.n_sections; ++i) {
        if (secs[i].type == ASI_MF_SEC_MEMORY_FABRIC) { mf_idx = (int)i; copy_end = secs[i].offset; }
    }
    uint64_t tail_off = mf_align_page(copy_end);
    if (mf_idx < 0) { mf_idx = (int)vh.n_sections; vh.n_sections += 1u; }
    secs[mf_idx].type = ASI_MF_SEC_MEMORY_FABRIC;
    secs[mf_idx].flags = 0u;
    secs[mf_idx].offset = tail_off;
    secs[mf_idx].size = (uint64_t)mf_sz;
    secs[mf_idx].checksum = mf_crc64_ecma(mf_buf, mf_sz);
    vh.total_size = tail_off + (uint64_t)mf_sz;

    char tmp_path[600];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_unified_asi);
    FILE *out = fopen(tmp_path, "wb");
    if (!out) { fclose(in); free(secs); free(mf_buf); return -1; }
    fseek(in, 0, SEEK_SET);
    uint8_t *cp = (uint8_t *)malloc(1u << 20);
    uint64_t rem = copy_end;
    while (rem > 0) {
        size_t w = (rem > (1u << 20)) ? (1u << 20) : (size_t)rem;
        size_t g = fread(cp, 1u, w, in);
        if (g == 0) break;
        fwrite(cp, 1u, g, out);
        rem -= g;
    }
    free(cp); fclose(in);
    for (uint64_t cur = copy_end; cur < tail_off; ++cur) fputc(0, out);
    fwrite(mf_buf, 1u, mf_sz, out);
    fseek(out, (long)vh.section_table_offset, SEEK_SET);
    fwrite(secs, sizeof(AsiMfV2SectionEntry), vh.n_sections, out);
    fseek(out, 0, SEEK_SET);
    fwrite(&vh, 1u, sizeof(vh), out);
    fflush(out);
    fsync(fileno(out));
    fclose(out);
    rename(tmp_path, out_unified_asi);
    free(secs); free(mf_buf);
    return 0;
}

int asi_mf_pack_tail_into_unified_asi(const char *base_model_asi, const AsiMfContext *ctx, const char *out_unified_asi, char *err_buf, size_t err_cap) {
    return asi_mf_pack_tail_into_unified_asi_ex(base_model_asi, ctx, out_unified_asi, 0, err_buf, err_cap);
}

typedef struct {
    char     magic[8];
    uint32_t encoding;
    uint32_t capacity;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t d_ctx;
    uint32_t n_slots;
    uint64_t commit_seq;
    uint8_t  bank_sha256[32];
} AsiColdHeader;

AsiMfContext *asi_mf_create_cold(
    uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx, uint32_t receipt_cap,
    AsiMfEncoding encoding, uint32_t candidate_limit, const char *cold_path, int use_o_direct,
    char *err_buf, size_t err_cap)
{
    if (!cold_path || encoding == ASI_MF_FP64) return NULL;
    AsiMfContext *ctx = mf_create_internal(capacity, d_k, d_v, d_ctx, receipt_cap, encoding, candidate_limit, 1);
    if (!ctx) return NULL;
    int fd = open(cold_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) {
        asi_mf_destroy(ctx);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot create cold bank");
        return NULL;
    }
    ctx->cold_fd = fd;
    ctx->o_direct_active = use_o_direct ? 1 : 0;
    snprintf(ctx->cold_path, sizeof(ctx->cold_path), "%s", cold_path);
    uint8_t page[4096];
    memset(page, 0, sizeof(page));
    mf_pwrite_all(fd, page, sizeof(page), 0u);
    asi_mf_cold_sync(ctx, err_buf, err_cap);
    return ctx;
}

int asi_mf_cold_sync(AsiMfContext *ctx, char *err_buf, size_t err_cap) {
    if (!ctx || !ctx->is_cold || ctx->cold_fd < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "not a cold bank");
        return -1;
    }
    recompute_bank_sha256(ctx);
    AsiColdHeader ch;
    memset(&ch, 0, sizeof(ch));
    memcpy(ch.magic, "ASICOLD1", 8u);
    ch.encoding = (uint32_t)ctx->encoding;
    ch.capacity = ctx->capacity;
    ch.d_k = ctx->d_k;
    ch.d_v = ctx->d_v;
    ch.d_ctx = ctx->d_ctx;
    ch.n_slots = ctx->n_slots;
    ch.commit_seq = ctx->commit_seq;
    memcpy(ch.bank_sha256, ctx->bank_sha256, 32u);
    mf_pwrite_all(ctx->cold_fd, &ch, sizeof(ch), 0u);
    uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
    uint64_t meta_off = 4096ULL + (uint64_t)ctx->capacity * rec_sz;
    uint32_t n = ctx->n_slots;
    if (n > 0) {
        size_t p = 0;
        mf_pwrite_all(ctx->cold_fd, ctx->slot_flags, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->slot_room, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->slot_scope, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->slot_type, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->slot_stage, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->supersedes_slot, (size_t)n * sizeof(int32_t), meta_off + p); p += (size_t)n * sizeof(int32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->superseded_by, (size_t)n * sizeof(int32_t), meta_off + p); p += (size_t)n * sizeof(int32_t);
        mf_pwrite_all(ctx->cold_fd, ctx->gamma_gate, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pwrite_all(ctx->cold_fd, ctx->confidence, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pwrite_all(ctx->cold_fd, ctx->decay_rate, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pwrite_all(ctx->cold_fd, ctx->valid_from_ns, (size_t)n * sizeof(int64_t), meta_off + p); p += (size_t)n * sizeof(int64_t);
        mf_pwrite_all(ctx->cold_fd, ctx->valid_until_ns, (size_t)n * sizeof(int64_t), meta_off + p); p += (size_t)n * sizeof(int64_t);
        mf_pwrite_all(ctx->cold_fd, ctx->K_sketch, (size_t)n * ctx->sketch_words * 2u * sizeof(uint64_t), meta_off + p);
    }
    fdatasync(ctx->cold_fd);
    return 0;
}

int asi_mf_cold_open(const char *cold_path, uint32_t candidate_limit, int use_o_direct, AsiMfContext **out_ctx, char *err_buf, size_t err_cap) {
    if (!cold_path || !out_ctx) return -1;
    int fd = open(cold_path, O_RDWR);
    if (fd < 0) { if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open cold bank"); return -1; }
    AsiColdHeader ch;
    if (mf_pread_all(fd, &ch, sizeof(ch), 0u) != 0 || memcmp(ch.magic, "ASICOLD1", 8u) != 0) {
        close(fd);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASICOLD1 header");
        return -2;
    }
    AsiMfContext *ctx = mf_create_internal(ch.capacity, ch.d_k, ch.d_v, ch.d_ctx, 4096u, (AsiMfEncoding)ch.encoding, candidate_limit, 1);
    if (!ctx) { close(fd); return -1; }
    ctx->cold_fd = fd;
    ctx->o_direct_active = use_o_direct ? 1 : 0;
    snprintf(ctx->cold_path, sizeof(ctx->cold_path), "%s", cold_path);
    ctx->n_slots = ch.n_slots;
    ctx->commit_seq = ch.commit_seq;
    uint64_t rec_sz = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
    uint64_t meta_off = 4096ULL + (uint64_t)ctx->capacity * rec_sz;
    uint32_t n = ctx->n_slots;
    if (n > 0) {
        size_t p = 0;
        mf_pread_all(fd, ctx->slot_flags, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pread_all(fd, ctx->slot_room, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pread_all(fd, ctx->slot_scope, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pread_all(fd, ctx->slot_type, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pread_all(fd, ctx->slot_stage, (size_t)n * sizeof(uint32_t), meta_off + p); p += (size_t)n * sizeof(uint32_t);
        mf_pread_all(fd, ctx->supersedes_slot, (size_t)n * sizeof(int32_t), meta_off + p); p += (size_t)n * sizeof(int32_t);
        mf_pread_all(fd, ctx->superseded_by, (size_t)n * sizeof(int32_t), meta_off + p); p += (size_t)n * sizeof(int32_t);
        mf_pread_all(fd, ctx->gamma_gate, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pread_all(fd, ctx->confidence, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pread_all(fd, ctx->decay_rate, (size_t)n * sizeof(double), meta_off + p); p += (size_t)n * sizeof(double);
        mf_pread_all(fd, ctx->valid_from_ns, (size_t)n * sizeof(int64_t), meta_off + p); p += (size_t)n * sizeof(int64_t);
        mf_pread_all(fd, ctx->valid_until_ns, (size_t)n * sizeof(int64_t), meta_off + p); p += (size_t)n * sizeof(int64_t);
        mf_pread_all(fd, ctx->K_sketch, (size_t)n * ctx->sketch_words * 2u * sizeof(uint64_t), meta_off + p);
    }
    *out_ctx = ctx;
    return 0;
}

int asi_mf_get_cold_stats(const AsiMfContext *ctx, AsiMfColdStats *out_stats) {
    if (!ctx || !out_stats) return -1;
    out_stats->encoding = ctx->encoding;
    out_stats->is_cold = ctx->is_cold;
    out_stats->o_direct_active = ctx->o_direct_active;
    out_stats->candidate_limit = ctx->candidate_limit;
    out_stats->record_bytes = (uint64_t)(ctx->k_q_bytes + ctx->v_q_bytes);
    out_stats->sketch_bytes = (uint64_t)ctx->n_slots * ctx->sketch_words * 2u * sizeof(uint64_t);
    out_stats->last_odirect_reads = ctx->last_odirect_reads;
    return 0;
}

void asi_mf_set_candidate_limit(AsiMfContext *ctx, uint32_t candidate_limit) {
    if (ctx) ctx->candidate_limit = candidate_limit;
}

int asi_mf_get_dims(const AsiMfContext *ctx, uint32_t *out_n_slots, uint32_t *out_n_fail, uint32_t *out_d_k, uint32_t *out_d_v) {
    if (!ctx) return -1;
    if (out_n_slots) *out_n_slots = ctx->n_slots;
    if (out_n_fail) *out_n_fail = ctx->n_fail_slots;
    if (out_d_k) *out_d_k = ctx->d_k;
    if (out_d_v) *out_d_v = ctx->d_v;
    return 0;
}

const double *asi_mf_get_slot_v(const AsiMfContext *ctx, int32_t slot_id) {
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || ctx->encoding != ASI_MF_FP64) return NULL;
    return &ctx->V[(size_t)slot_id * ctx->d_v];
}

int asi_mf_get_slot_epistemic(
    const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_flags, uint32_t *out_room, uint32_t *out_scope,
    double *out_confidence, double *out_decay_rate, int32_t *out_access_count, int64_t *out_last_accessed_ns,
    uint32_t *out_ella_status, double *out_fur_u)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots) return -1;
    uint32_t s = (uint32_t)slot_id;
    if (out_flags) *out_flags = ctx->slot_flags[s];
    if (out_room) *out_room = ctx->slot_room[s];
    if (out_scope) *out_scope = ctx->slot_scope[s];
    if (out_confidence) *out_confidence = ctx->confidence[s];
    if (out_decay_rate) *out_decay_rate = ctx->decay_rate[s];
    if (out_access_count) *out_access_count = ctx->access_count[s];
    if (out_last_accessed_ns) *out_last_accessed_ns = ctx->last_accessed_ns[s];
    if (out_ella_status) *out_ella_status = ctx->ella_status[s];
    if (out_fur_u) *out_fur_u = ctx->fur_U[s];
    return 0;
}

int asi_mf_get_fail_slot(
    const AsiMfContext *ctx, int32_t fail_id, const double **out_k, const double **out_v,
    uint32_t *out_room, uint32_t *out_scope, double *out_severity)
{
    if (!ctx || fail_id < 0 || (uint32_t)fail_id >= ctx->n_fail_slots) return -1;
    uint32_t f = (uint32_t)fail_id;
    if (out_k) *out_k = &ctx->K_fail[(size_t)f * ctx->d_k];
    if (out_v) *out_v = &ctx->V_fail[(size_t)f * ctx->d_v];
    if (out_room) *out_room = ctx->fail_room[f];
    if (out_scope) *out_scope = ctx->fail_scope[f];
    if (out_severity) *out_severity = ctx->fail_severity[f];
    return 0;
}

int asi_mf_ella_observe_evidence(
    AsiMfContext *ctx, int32_t slot_id, const double *src_emb, uint32_t src_dim, int8_t polarity,
    const uint8_t src_hash[32], const uint8_t root_hash_opt[32], const uint8_t assessor_hash[32],
    double tau_corr, double *out_m_eff, double *out_m_prov, double *out_m_spectral, uint32_t *out_status)
{
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || !src_emb || !src_hash || !assessor_hash) return -1;
    if (ensure_ella_buffers(ctx) != 0) return -1;
    uint32_t s = (uint32_t)slot_id;
    ctx->ella_update_cnt[s] += 1u;
    const uint8_t *root_key = root_hash_opt ? root_hash_opt : src_hash;
    uint32_t rcnt = ctx->ella_root_cnt[s];
    int found_r = 0;
    for (uint32_t i = 0; i < rcnt; ++i) {
        if (memcmp(&ctx->ella_roots[((size_t)s * ASI_MF_ELLA_HASH_CAP + i) * 32u], root_key, 32u) == 0) { found_r = 1; break; }
    }
    if (!found_r && rcnt < ASI_MF_ELLA_HASH_CAP) {
        memcpy(&ctx->ella_roots[((size_t)s * ASI_MF_ELLA_HASH_CAP + rcnt) * 32u], root_key, 32u);
        ctx->ella_root_cnt[s] = rcnt + 1u;
    }
    uint32_t acnt = ctx->ella_assessor_cnt[s];
    int found_a = 0;
    for (uint32_t i = 0; i < acnt; ++i) {
        if (memcmp(&ctx->ella_assessors[((size_t)s * ASI_MF_ELLA_HASH_CAP + i) * 32u], assessor_hash, 32u) == 0) { found_a = 1; break; }
    }
    if (!found_a && acnt < ASI_MF_ELLA_HASH_CAP) {
        memcpy(&ctx->ella_assessors[((size_t)s * ASI_MF_ELLA_HASH_CAP + acnt) * 32u], assessor_hash, 32u);
        ctx->ella_assessor_cnt[s] = acnt + 1u;
    }
    double r_eff = 1.0, lam_max = 0.0;
    uint32_t dummy_st = ASI_MF_ELLA_UNVERIFIED;
    asi_mf_ella_spectral_step(ctx, slot_id, src_emb, src_dim, polarity, 6u, tau_corr, &r_eff, &lam_max, &dummy_st);
    double m_prov = (double)ctx->ella_root_cnt[s];
    double m_spec = ctx->ella_r_eff[s];
    double m_eff = (m_prov < m_spec) ? m_prov : m_spec;
    uint32_t st = ASI_MF_ELLA_UNVERIFIED;
    if (ctx->ella_neg_mass[s] >= tau_corr && ctx->ella_pos_mass[s] < tau_corr) st = ASI_MF_ELLA_REFUTED;
    else if (ctx->ella_neg_mass[s] > 0.0 && m_eff >= tau_corr) st = ASI_MF_ELLA_CONTESTED;
    else if (m_eff >= tau_corr && ctx->ella_assessor_cnt[s] >= 2u) st = ASI_MF_ELLA_CORROBORATED;
    ctx->ella_status[s] = st;
    if (out_m_eff) *out_m_eff = m_eff;
    if (out_m_prov) *out_m_prov = m_prov;
    if (out_m_spectral) *out_m_spectral = m_spec;
    if (out_status) *out_status = st;
    return 0;
}

int asi_mf_ella_get_evidence_stats(const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_n_updates, uint32_t *out_n_sources, uint32_t *out_n_assessors) {
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots) return -1;
    uint32_t s = (uint32_t)slot_id;
    if (out_n_updates) *out_n_updates = ctx->ella_update_cnt[s];
    if (out_n_sources) *out_n_sources = ctx->ella_root_cnt[s];
    if (out_n_assessors) *out_n_assessors = ctx->ella_assessor_cnt[s];
    return 0;
}

int asi_mf_set_slot_proposition(AsiMfContext *ctx, int32_t slot_id, const uint8_t slot_hash[32], const uint8_t value_hash[32], int8_t polarity) {
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || !slot_hash || !value_hash) return -1;
    uint32_t s = (uint32_t)slot_id;
    memcpy(&ctx->prop_slot_hash[(size_t)s * 32u], slot_hash, 32u);
    memcpy(&ctx->prop_val_hash[(size_t)s * 32u], value_hash, 32u);
    ctx->prop_polarity[s] = polarity;
    ctx->has_prop[s] = 1u;
    return 0;
}

double asi_mf_trce_conflict_v2(AsiMfContext *ctx, int32_t slot_a, int32_t slot_b, int *out_is_conflict) {
    if (out_is_conflict) *out_is_conflict = 0;
    if (!ctx || slot_a < 0 || slot_b < 0 || (uint32_t)slot_a >= ctx->n_slots || (uint32_t)slot_b >= ctx->n_slots) return 0.0;
    uint32_t a = (uint32_t)slot_a, b = (uint32_t)slot_b;
    if (ctx->has_prop[a] && ctx->has_prop[b] && memcmp(&ctx->prop_slot_hash[(size_t)a * 32u], &ctx->prop_slot_hash[(size_t)b * 32u], 32u) == 0) {
        int val_diff = (memcmp(&ctx->prop_val_hash[(size_t)a * 32u], &ctx->prop_val_hash[(size_t)b * 32u], 32u) != 0);
        int pol_diff = (ctx->prop_polarity[a] != ctx->prop_polarity[b]);
        if (val_diff || pol_diff) {
            ctx->slot_flags[a] |= ASI_MF_SLOT_CONFLICT_MODE;
            ctx->slot_flags[b] |= ASI_MF_SLOT_CONFLICT_MODE;
            recompute_bank_sha256(ctx);
            if (out_is_conflict) *out_is_conflict = 1;
            return 1.0;
        }
        return 0.0;
    }
    if (ctx->encoding == ASI_MF_FP64 && ctx->K && ctx->V) {
        double ce = asi_mf_trce_conflict(ctx, &ctx->K[(size_t)a * ctx->d_k], &ctx->V[(size_t)a * ctx->d_v],
                                         &ctx->K[(size_t)b * ctx->d_k], &ctx->V[(size_t)b * ctx->d_v],
                                         NULL, 0u, NULL, 0u, slot_a, slot_b);
        if (out_is_conflict && ce >= 0.5) *out_is_conflict = 1;
        return ce;
    }
    return 0.0;
}

int asi_mf_set_slot_lifecycle(AsiMfContext *ctx, int32_t slot_id, uint32_t lifecycle_state) {
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || lifecycle_state > ASI_MF_LIFE_SUPERSEDED) return -1;
    ctx->slot_lifecycle[slot_id] = lifecycle_state;
    recompute_bank_sha256(ctx);
    return 0;
}

int asi_mf_get_slot_lifecycle(const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_lifecycle_state) {
    if (!ctx || !out_lifecycle_state || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots) return -1;
    *out_lifecycle_state = ctx->slot_lifecycle[slot_id];
    return 0;
}

int32_t asi_mf_record_reflection(
    AsiMfContext *ctx, int32_t target_slot_id, uint32_t trigger_kind, int64_t created_at_ns,
    double confidence, const uint8_t summary_hash[32], const uint8_t author_hash[32])
{
    if (!ctx || !summary_hash || !author_hash) return -1;
    if (ctx->n_reflections >= ctx->reflection_cap) {
        uint32_t nc = ctx->reflection_cap ? ctx->reflection_cap * 2u : 32u;
        AsiMfReflectionRecord *nr = (AsiMfReflectionRecord *)realloc(ctx->reflections, (size_t)nc * sizeof(AsiMfReflectionRecord));
        if (!nr) return -1;
        ctx->reflections = nr; ctx->reflection_cap = nc;
    }
    uint32_t id = ctx->n_reflections++;
    AsiMfReflectionRecord *r = &ctx->reflections[id];
    memset(r, 0, sizeof(*r));
    r->reflection_id = id; r->target_slot_id = target_slot_id; r->trigger_kind = trigger_kind;
    r->created_at_ns = created_at_ns; r->confidence = confidence;
    memcpy(r->summary_hash, summary_hash, 32u); memcpy(r->author_hash, author_hash, 32u);
    recompute_bank_sha256(ctx);
    return (int32_t)id;
}

uint32_t asi_mf_get_reflection_count(const AsiMfContext *ctx) { return ctx ? ctx->n_reflections : 0u; }
int asi_mf_get_reflection(const AsiMfContext *ctx, uint32_t idx, AsiMfReflectionRecord *out_rec) {
    if (!ctx || !out_rec || idx >= ctx->n_reflections) return -1;
    *out_rec = ctx->reflections[idx]; return 0;
}

int32_t asi_mf_record_conflict_decision(
    AsiMfContext *ctx, int32_t slot_a, int32_t slot_b, uint32_t status, int32_t winner_slot,
    int64_t decided_at_ns, const uint8_t assessor_hash[32], const uint8_t rationale_hash[32])
{
    if (!ctx || !assessor_hash || !rationale_hash || status > ASI_MF_CONF_SUPERSEDED) return -1;
    if (ctx->n_conflict_decisions >= ctx->conflict_decision_cap) {
        uint32_t nc = ctx->conflict_decision_cap ? ctx->conflict_decision_cap * 2u : 32u;
        AsiMfConflictDecision *nd = (AsiMfConflictDecision *)realloc(ctx->conflict_decisions, (size_t)nc * sizeof(AsiMfConflictDecision));
        if (!nd) return -1;
        ctx->conflict_decisions = nd; ctx->conflict_decision_cap = nc;
    }
    uint32_t id = ctx->n_conflict_decisions++;
    AsiMfConflictDecision *d = &ctx->conflict_decisions[id];
    memset(d, 0, sizeof(*d));
    d->decision_id = id; d->slot_a = slot_a; d->slot_b = slot_b; d->status = status;
    d->winner_slot = winner_slot; d->decided_at_ns = decided_at_ns;
    memcpy(d->assessor_hash, assessor_hash, 32u); memcpy(d->rationale_hash, rationale_hash, 32u);
    recompute_bank_sha256(ctx);
    return (int32_t)id;
}

uint32_t asi_mf_get_conflict_decision_count(const AsiMfContext *ctx) { return ctx ? ctx->n_conflict_decisions : 0u; }
int asi_mf_get_conflict_decision(const AsiMfContext *ctx, uint32_t idx, AsiMfConflictDecision *out_dec) {
    if (!ctx || !out_dec || idx >= ctx->n_conflict_decisions) return -1;
    *out_dec = ctx->conflict_decisions[idx]; return 0;
}

int asi_mf_conflict_open(
    AsiMfContext *ctx, int32_t slot_a, int32_t slot_b, const uint8_t assessor_hash[32],
    const uint8_t rationale_hash[32], int64_t now_ns, uint32_t *out_decision_id)
{
    if (!ctx || slot_a < 0 || slot_b < 0 || (uint32_t)slot_a >= ctx->n_slots || (uint32_t)slot_b >= ctx->n_slots) return -1;
    int32_t id = asi_mf_record_conflict_decision(ctx, slot_a, slot_b, ASI_MF_CONF_OPEN, -1, now_ns, assessor_hash, rationale_hash);
    if (id < 0) return -1;
    ctx->slot_flags[slot_a] |= ASI_MF_SLOT_CONFLICT_MODE;
    ctx->slot_flags[slot_b] |= ASI_MF_SLOT_CONFLICT_MODE;
    recompute_bank_sha256(ctx);
    if (out_decision_id) *out_decision_id = (uint32_t)id;
    return 0;
}

int asi_mf_conflict_transition(
    AsiMfContext *ctx, uint32_t decision_id, AsiMfConflictDecisionStatus next_status, int32_t winner_slot,
    const uint8_t assessor_hash[32], const uint8_t rationale_hash[32], int64_t now_ns)
{
    if (!ctx || decision_id >= ctx->n_conflict_decisions || !assessor_hash || !rationale_hash) return -1;
    AsiMfConflictDecision *d = &ctx->conflict_decisions[decision_id];
    if (d->status >= ASI_MF_CONF_RESOLVED) return -2;
    if ((uint32_t)next_status <= d->status) return -2;
    d->status = (uint32_t)next_status;
    d->winner_slot = winner_slot;
    d->decided_at_ns = now_ns;
    memcpy(d->assessor_hash, assessor_hash, 32u);
    memcpy(d->rationale_hash, rationale_hash, 32u);
    if (next_status == ASI_MF_CONF_RESOLVED) {
        if (winner_slot == d->slot_a || winner_slot == d->slot_b) {
            int32_t loser = (winner_slot == d->slot_a) ? d->slot_b : d->slot_a;
            ctx->slot_flags[winner_slot] &= ~ASI_MF_SLOT_CONFLICT_MODE;
            ctx->slot_flags[loser] &= ~ASI_MF_SLOT_CONFLICT_MODE;
            ctx->slot_flags[loser] |= ASI_MF_SLOT_SUPERSEDED;
            ctx->slot_flags[loser] &= ~ASI_MF_SLOT_ACTIVE;
            ctx->superseded_by[loser] = winner_slot;
        }
    } else if (next_status == ASI_MF_CONF_ACCEPTED_BOTH) {
        ctx->slot_flags[d->slot_a] &= ~ASI_MF_SLOT_CONFLICT_MODE;
        ctx->slot_flags[d->slot_b] &= ~ASI_MF_SLOT_CONFLICT_MODE;
    }
    recompute_bank_sha256(ctx);
    return 0;
}

int32_t asi_mf_record_lobby_decision(
    AsiMfContext *ctx, int32_t promoted_slot_id, uint32_t room_id, uint32_t scope_id,
    uint32_t corroborations, int64_t finalized_at_ns,
    const uint8_t board_hash[32], const uint8_t decision_hash[32], const uint8_t author_hash[32])
{
    if (!ctx || !board_hash || !decision_hash || !author_hash) return -1;
    if (ctx->n_lobby_decisions >= ctx->lobby_decision_cap) {
        uint32_t nc = ctx->lobby_decision_cap ? ctx->lobby_decision_cap * 2u : 32u;
        AsiMfLobbyDecision *nl = (AsiMfLobbyDecision *)realloc(ctx->lobby_decisions, (size_t)nc * sizeof(AsiMfLobbyDecision));
        if (!nl) return -1;
        ctx->lobby_decisions = nl; ctx->lobby_decision_cap = nc;
    }
    uint32_t id = ctx->n_lobby_decisions++;
    AsiMfLobbyDecision *l = &ctx->lobby_decisions[id];
    memset(l, 0, sizeof(*l));
    l->decision_id = id; l->promoted_slot_id = promoted_slot_id;
    l->room_id = room_id; l->scope_id = scope_id; l->corroborations = corroborations;
    l->finalized_at_ns = finalized_at_ns;
    memcpy(l->board_hash, board_hash, 32u);
    memcpy(l->decision_hash, decision_hash, 32u);
    memcpy(l->author_hash, author_hash, 32u);
    recompute_bank_sha256(ctx);
    return (int32_t)id;
}

uint32_t asi_mf_get_lobby_decision_count(const AsiMfContext *ctx) { return ctx ? ctx->n_lobby_decisions : 0u; }
int asi_mf_get_lobby_decision(const AsiMfContext *ctx, uint32_t idx, AsiMfLobbyDecision *out_dec) {
    if (!ctx || !out_dec || idx >= ctx->n_lobby_decisions) return -1;
    *out_dec = ctx->lobby_decisions[idx]; return 0;
}

int asi_mf_set_proto_codebook(AsiMfContext *ctx, uint32_t k_centroids, uint32_t dim, const float *codebook_f32) {
    if (!ctx || k_centroids == 0 || dim == 0 || !codebook_f32) return -1;
    size_t sz = (size_t)k_centroids * dim * sizeof(float);
    float *nb = (float *)malloc(sz);
    if (!nb) return -1;
    memcpy(nb, codebook_f32, sz);
    free(ctx->proto_codebook);
    ctx->proto_codebook = nb;
    ctx->proto_k = k_centroids;
    ctx->proto_dim = dim;
    recompute_bank_sha256(ctx);
    return 0;
}

int asi_mf_get_proto_codebook(const AsiMfContext *ctx, uint32_t *out_k, uint32_t *out_dim, const float **out_codebook_f32) {
    if (!ctx || ctx->proto_k == 0 || !ctx->proto_codebook) return -1;
    if (out_k) *out_k = ctx->proto_k;
    if (out_dim) *out_dim = ctx->proto_dim;
    if (out_codebook_f32) *out_codebook_f32 = ctx->proto_codebook;
    return 0;
}

int asi_mf_slot_set_typed_deferred(AsiMfContext *ctx, int32_t slot_id, const AsiMfTypedSlot *typed) {
    if (!ctx || !typed || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots) return -1;
    ctx->typed_slots[slot_id] = *typed;
    ctx->has_typed[slot_id] = 1u;
    return 0;
}

int asi_mf_slot_set_typed(AsiMfContext *ctx, int32_t slot_id, const AsiMfTypedSlot *typed) {
    if (asi_mf_slot_set_typed_deferred(ctx, slot_id, typed) != 0) return -1;
    recompute_bank_sha256(ctx);
    return 0;
}

int asi_mf_slot_get_typed(const AsiMfContext *ctx, int32_t slot_id, AsiMfTypedSlot *out_typed) {
    if (!ctx || !out_typed || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || !ctx->has_typed[slot_id]) return -1;
    *out_typed = ctx->typed_slots[slot_id];
    return 0;
}

int asi_mf_slot_set_proto_codes_deferred(AsiMfContext *ctx, int32_t slot_id, uint32_t n_tokens, const uint16_t *codes_u16) {
    if (!ctx || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots || (n_tokens > 0 && !codes_u16)) return -1;
    uint16_t *nc = NULL;
    if (n_tokens > 0) {
        nc = (uint16_t *)malloc((size_t)n_tokens * sizeof(uint16_t));
        if (!nc) return -1;
        memcpy(nc, codes_u16, (size_t)n_tokens * sizeof(uint16_t));
    }
    free(ctx->proto_codes[slot_id]);
    ctx->proto_codes[slot_id] = nc;
    ctx->proto_n_tokens[slot_id] = n_tokens;
    return 0;
}

int asi_mf_slot_set_proto_codes(AsiMfContext *ctx, int32_t slot_id, uint32_t n_tokens, const uint16_t *codes_u16) {
    if (asi_mf_slot_set_proto_codes_deferred(ctx, slot_id, n_tokens, codes_u16) != 0) return -1;
    recompute_bank_sha256(ctx);
    return 0;
}

int asi_mf_slot_get_proto_codes(const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_n_tokens, const uint16_t **out_codes_u16) {
    if (!ctx || !out_n_tokens || !out_codes_u16 || slot_id < 0 || (uint32_t)slot_id >= ctx->n_slots) return -1;
    *out_n_tokens = ctx->proto_n_tokens[slot_id];
    *out_codes_u16 = ctx->proto_codes[slot_id];
    return 0;
}
