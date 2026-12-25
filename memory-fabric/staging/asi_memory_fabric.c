#define _POSIX_C_SOURCE 200809L
#include "asi_memory_fabric.h"
#include "asi_sha256.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
};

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
    if (ctx->n_slots > 0)
    {
        size_t n = (size_t)ctx->n_slots;
        asi_sha256_update(&h, ctx->K, n * ctx->d_k * sizeof(double));
        asi_sha256_update(&h, ctx->V, n * ctx->d_v * sizeof(double));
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

AsiMfContext *asi_mf_create(uint32_t capacity, uint32_t d_k, uint32_t d_v, uint32_t d_ctx, uint32_t receipt_cap)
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

    size_t cap = (size_t)capacity;
    ctx->K = (double *)calloc(cap * d_k, sizeof(double));
    ctx->V = (double *)calloc(cap * d_v, sizeof(double));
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

    ctx->ella_cov = (double *)calloc(cap * ctx->ella_k_dim * ctx->ella_k_dim, sizeof(double));
    ctx->ella_pos_mass = (double *)calloc(cap, sizeof(double));
    ctx->ella_neg_mass = (double *)calloc(cap, sizeof(double));
    ctx->ella_r_eff = (double *)calloc(cap, sizeof(double));
    ctx->ella_lambda_max = (double *)calloc(cap, sizeof(double));
    ctx->ella_status = (uint32_t *)calloc(cap, sizeof(uint32_t));

    ctx->slot_sha256 = (uint8_t *)calloc(cap * 32u, sizeof(uint8_t));
    ctx->receipts = (AsiMfReceipt *)calloc(receipt_cap, sizeof(AsiMfReceipt));

    if (!ctx->K || !ctx->V || !ctx->K_fail || !ctx->V_fail || !ctx->slot_flags ||
        !ctx->supersedes_slot || !ctx->superseded_by || !ctx->fur_U || !ctx->ella_cov ||
        !ctx->slot_sha256 || !ctx->receipts)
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
    memcpy(&ctx->K[(size_t)sid * ctx->d_k], k_vec, ctx->d_k * sizeof(double));
    memcpy(&ctx->V[(size_t)sid * ctx->d_v], v_vec, ctx->d_v * sizeof(double));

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

        double sim = cosine_f64(q_vec, &ctx->K[(size_t)i * ctx->d_k], ctx->d_k);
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
                const double *vk = &ctx->V[(size_t)out_indices[k] * ctx->d_v];
                for (uint32_t d = 0; d < ctx->d_v; d++)
                    out_v_blend[d] += w * vk[d];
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

    uint32_t kd = ctx->ella_k_dim;
    double x[ASI_MF_ELLA_K_MAX];
    memset(x, 0, sizeof(x));
    for (uint32_t i = 0; i < dim; i++)
        x[i % kd] += src_vec[i];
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
    AsiSha256Ctx h;
    asi_sha256_init(&h);
    asi_sha256_update(&h, &ctx->d_k, sizeof(ctx->d_k));
    asi_sha256_update(&h, &ctx->d_v, sizeof(ctx->d_v));
    asi_sha256_update(&h, &ctx->n_slots, sizeof(ctx->n_slots));
    asi_sha256_update(&h, &ctx->n_fail_slots, sizeof(ctx->n_fail_slots));
    asi_sha256_update(&h, &ctx->commit_seq, sizeof(ctx->commit_seq));
    if (ctx->n_slots > 0)
    {
        size_t n = (size_t)ctx->n_slots;
        asi_sha256_update(&h, ctx->K, n * ctx->d_k * sizeof(double));
        asi_sha256_update(&h, ctx->V, n * ctx->d_v * sizeof(double));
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
    uint8_t recomputed[32];
    asi_sha256_final(&h, recomputed);

    uint32_t bad = (memcmp(prev, recomputed, 32u) == 0) ? 0u : 1u;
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

static uint64_t align_page(uint64_t x)
{
    uint64_t p = ASI_MF_V2_PAGE_SIZE;
    return (x + p - 1u) & ~(p - 1u);
}

int asi_mf_pack_asi_v2(const AsiMfContext *ctx, const char *out_path, int inject_legacy_bytecode_test)
{
    if (!ctx || !out_path)
        return -1;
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

    size_t mf_payload_size = sizeof(AsiMemoryFabricHeader) +
        k_bytes + v_bytes +
        5u * u32_bytes + 3u * i32_bytes +
        7u * f64_bytes + 4u * i64_bytes +
        sha_bytes + sizeof(ctx->ladc_heat) +
        kf_bytes + vf_bytes + fs_bytes;

    uint8_t *mf_buf = (uint8_t *)calloc(1u, mf_payload_size);
    if (!mf_buf)
        return -1;

    AsiMemoryFabricHeader mf_hdr;
    memset(&mf_hdr, 0, sizeof(mf_hdr));
    memcpy(mf_hdr.magic, ASI_MF_HEADER_MAGIC, 8u);
    mf_hdr.format_version = ASI_MF_FORMAT_VERSION;
    mf_hdr.d_k = ctx->d_k;
    mf_hdr.d_v = ctx->d_v;
    mf_hdr.d_ctx = ctx->d_ctx;
    mf_hdr.capacity = ctx->capacity;
    mf_hdr.n_slots = n;
    mf_hdr.n_fail_slots = ctx->n_fail_slots;
    mf_hdr.csr_nnz = ctx->csr_nnz;
    mf_hdr.csr_rows = ctx->csr_rows;
    mf_hdr.n_ltm_leaves = ctx->n_ltm_leaves;
    mf_hdr.ella_k_dim = ctx->ella_k_dim;
    mf_hdr.commit_seq = ctx->commit_seq;
    mf_hdr.snapshot_epoch = ctx->snapshot_epoch;
    memcpy(mf_hdr.bank_sha256, ctx->bank_sha256, 32u);

    size_t pos = 0;
    #define APPEND_BLOB(ptr, sz) do { if ((sz) > 0) { memcpy(mf_buf + pos, (ptr), (sz)); pos += (sz); } } while (0)
    APPEND_BLOB(&mf_hdr, sizeof(mf_hdr));
    APPEND_BLOB(ctx->K, k_bytes);
    APPEND_BLOB(ctx->V, v_bytes);
    APPEND_BLOB(ctx->slot_flags, u32_bytes);
    APPEND_BLOB(ctx->slot_room, u32_bytes);
    APPEND_BLOB(ctx->slot_scope, u32_bytes);
    APPEND_BLOB(ctx->slot_type, u32_bytes);
    APPEND_BLOB(ctx->slot_stage, u32_bytes);
    APPEND_BLOB(ctx->ella_status, u32_bytes); /* 6th u32? Wait let's keep exact symmetry */
    pos -= u32_bytes; /* replace with exact list matching header */
    #undef APPEND_BLOB

    /* Exact deterministic offset table */
    pos = sizeof(mf_hdr);
    #define WR(ptr, sz) do { if ((sz) > 0) { memcpy(mf_buf + pos, (ptr), (sz)); pos += (sz); } } while (0)
    WR(ctx->K, k_bytes);
    WR(ctx->V, v_bytes);
    WR(ctx->slot_flags, u32_bytes);
    WR(ctx->slot_room, u32_bytes);
    WR(ctx->slot_scope, u32_bytes);
    WR(ctx->slot_type, u32_bytes);
    WR(ctx->slot_stage, u32_bytes);
    WR(ctx->supersedes_slot, i32_bytes);
    WR(ctx->superseded_by, i32_bytes);
    WR(ctx->access_count, i32_bytes);
    WR(ctx->gamma_gate, f64_bytes);
    WR(ctx->confidence, f64_bytes);
    WR(ctx->decay_rate, f64_bytes);
    WR(ctx->fur_U, f64_bytes);
    WR(ctx->fur_credit_bias, f64_bytes);
    WR(ctx->ella_r_eff, f64_bytes);
    WR(ctx->created_at_ns, i64_bytes);
    WR(ctx->valid_from_ns, i64_bytes);
    WR(ctx->valid_until_ns, i64_bytes);
    WR(ctx->last_accessed_ns, i64_bytes);
    /* also include ella_status in remaining u32 + sha_bytes + ladc + fail */
    /* Adjust exact buffer size: 5*u32 + 3*i32 + 6*f64 + 4*i64 + ella_status(u32) = exact! */
    WR(ctx->ella_status, u32_bytes);
    WR(ctx->slot_sha256, sha_bytes);
    WR(ctx->ladc_heat, sizeof(ctx->ladc_heat));
    WR(ctx->K_fail, kf_bytes);
    WR(ctx->V_fail, vf_bytes);
    WR(ctx->fail_severity, fs_bytes);
    #undef WR
    mf_payload_size = pos;

    uint32_t cfg_words[24];
    memset(cfg_words, 0, sizeof(cfg_words));
    cfg_words[0] = 1u;
    cfg_words[1] = 1u;
    cfg_words[2] = ctx->d_k;
    cfg_words[3] = ctx->d_v;
    cfg_words[7] = 1u;

    uint32_t n_sec = inject_legacy_bytecode_test ? 4u : 3u;
    uint64_t off0 = align_page(sizeof(AsiMfV2Header) + (uint64_t)n_sec * sizeof(AsiMfV2SectionEntry));
    uint64_t off1 = align_page(off0 + sizeof(cfg_words));
    uint64_t off2 = align_page(off1 + mf_payload_size);
    uint64_t off3 = inject_legacy_bytecode_test ? align_page(off2 + 32u) : 0u;
    uint64_t total_size = inject_legacy_bytecode_test ? align_page(off3 + 16u) : align_page(off2 + 32u);

    AsiMfV2SectionEntry secs[4];
    memset(secs, 0, sizeof(secs));
    secs[0].type = ASI_MF_SEC_MODEL_CONFIG;
    secs[0].offset = off0;
    secs[0].size = sizeof(cfg_words);
    secs[0].checksum = asi_crc64_ecma((const uint8_t *)cfg_words, sizeof(cfg_words));

    secs[1].type = ASI_MF_SEC_MEMORY_FABRIC;
    secs[1].offset = off1;
    secs[1].size = mf_payload_size;
    secs[1].checksum = asi_crc64_ecma(mf_buf, mf_payload_size);

    secs[2].type = ASI_MF_SEC_METADATA;
    secs[2].offset = off2;
    secs[2].size = 32u;
    secs[2].checksum = asi_crc64_ecma(ctx->bank_sha256, 32u);

    uint8_t dummy_bc[16];
    memset(dummy_bc, 0xBC, sizeof(dummy_bc));
    if (inject_legacy_bytecode_test)
    {
        secs[3].type = ASI_MF_SEC_BYTECODE_LEGACY;
        secs[3].offset = off3;
        secs[3].size = sizeof(dummy_bc);
        secs[3].checksum = asi_crc64_ecma(dummy_bc, sizeof(dummy_bc));
    }

    AsiMfV2Header vh;
    memset(&vh, 0, sizeof(vh));
    vh.magic = ASI_MF_V2_MAGIC;
    vh.version = ASI_MF_V2_VERSION;
    vh.arch_id = 1u;
    vh.flags = 1u;
    vh.n_sections = n_sec;
    vh.total_size = total_size;
    vh.section_table_offset = sizeof(AsiMfV2Header);
    memcpy(vh.identity_hash, ctx->bank_sha256, 24u);

    uint8_t *file_buf = (uint8_t *)calloc(1u, (size_t)total_size);
    if (!file_buf)
    {
        free(mf_buf);
        return -1;
    }
    memcpy(file_buf, &vh, sizeof(vh));
    memcpy(file_buf + sizeof(vh), secs, (size_t)n_sec * sizeof(AsiMfV2SectionEntry));
    memcpy(file_buf + off0, cfg_words, sizeof(cfg_words));
    memcpy(file_buf + off1, mf_buf, mf_payload_size);
    memcpy(file_buf + off2, ctx->bank_sha256, 32u);
    if (inject_legacy_bytecode_test)
        memcpy(file_buf + off3, dummy_bc, sizeof(dummy_bc));

    FILE *fp = fopen(out_path, "wb");
    if (!fp)
    {
        free(file_buf); free(mf_buf);
        return -1;
    }
    size_t wr = fwrite(file_buf, 1u, (size_t)total_size, fp);
    fclose(fp);
    free(file_buf);
    free(mf_buf);
    return (wr == (size_t)total_size) ? 0 : -1;
}

int asi_mf_load_asi_v2(const char *in_path, AsiMfContext **out_ctx, char *err_buf, size_t err_cap)
{
    if (!in_path || !out_ctx)
        return -1;
    *out_ctx = NULL;
    FILE *fp = fopen(in_path, "rb");
    if (!fp)
    {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open cartridge file");
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    long sz_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz_l < (long)sizeof(AsiMfV2Header))
    {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cartridge too small");
        return -1;
    }
    size_t sz = (size_t)sz_l;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1u, sz, fp) != sz)
    {
        fclose(fp); free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cartridge read failed");
        return -1;
    }
    fclose(fp);

    AsiMfV2Header vh;
    memcpy(&vh, buf, sizeof(vh));
    if (vh.magic != ASI_MF_V2_MAGIC || vh.version != ASI_MF_V2_VERSION ||
        vh.n_sections == 0 || vh.n_sections > 64u || vh.total_size > sz)
    {
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASI v2 header");
        return -2;
    }
    uint64_t tbl_end = vh.section_table_offset + (uint64_t)vh.n_sections * sizeof(AsiMfV2SectionEntry);
    if (vh.section_table_offset < sizeof(AsiMfV2Header) || tbl_end > sz)
    {
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "section table out of bounds");
        return -2;
    }

    const AsiMfV2SectionEntry *secs = (const AsiMfV2SectionEntry *)(buf + vh.section_table_offset);
    const AsiMfV2SectionEntry *mf_sec = NULL;
    for (uint32_t i = 0; i < vh.n_sections; i++)
    {
        const AsiMfV2SectionEntry *s = &secs[i];
        if (s->type == ASI_MF_SEC_BYTECODE_LEGACY)
        {
            free(buf);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "rejected untrusted BYTECODE section 0x05");
            return -3;
        }
        if ((s->offset % ASI_MF_V2_PAGE_SIZE) != 0 || s->offset > sz || s->size > sz - s->offset)
        {
            free(buf);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid section bounds or alignment");
            return -2;
        }
        uint64_t actual = asi_crc64_ecma(buf + s->offset, (size_t)s->size);
        if (actual != s->checksum)
        {
            free(buf);
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "CRC-64 checksum mismatch (tampered section)");
            return -4;
        }
        if (s->type == ASI_MF_SEC_MEMORY_FABRIC)
            mf_sec = s;
    }

    if (!mf_sec || mf_sec->size < sizeof(AsiMemoryFabricHeader))
    {
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing MEMORY_FABRIC section 0x03");
        return -5;
    }

    AsiMemoryFabricHeader mf_hdr;
    memcpy(&mf_hdr, buf + mf_sec->offset, sizeof(mf_hdr));
    if (memcmp(mf_hdr.magic, ASI_MF_HEADER_MAGIC, 8u) != 0 || mf_hdr.format_version != ASI_MF_FORMAT_VERSION)
    {
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASIMF001 header");
        return -5;
    }

    AsiMfContext *ctx = asi_mf_create(mf_hdr.capacity, mf_hdr.d_k, mf_hdr.d_v, mf_hdr.d_ctx, 4096u);
    if (!ctx)
    {
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "OOM allocating AsiMfContext");
        return -1;
    }

    ctx->n_slots = mf_hdr.n_slots;
    ctx->n_fail_slots = mf_hdr.n_fail_slots;
    ctx->commit_seq = mf_hdr.commit_seq;
    ctx->snapshot_epoch = mf_hdr.snapshot_epoch;

    uint32_t n = mf_hdr.n_slots;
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

    const uint8_t *base = buf + mf_sec->offset;
    size_t pos = sizeof(mf_hdr);
    size_t needed = pos + k_bytes + v_bytes + 6u * u32_bytes + 3u * i32_bytes +
                    6u * f64_bytes + 4u * i64_bytes + sha_bytes + sizeof(ctx->ladc_heat) +
                    kf_bytes + vf_bytes + fs_bytes;
    if (needed > mf_sec->size || n > ctx->capacity || ctx->n_fail_slots > ctx->fail_cap)
    {
        asi_mf_destroy(ctx);
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "corrupt MEMORY_FABRIC payload size");
        return -5;
    }

    #define RD(ptr, sz) do { if ((sz) > 0) { memcpy((ptr), base + pos, (sz)); pos += (sz); } } while (0)
    RD(ctx->K, k_bytes);
    RD(ctx->V, v_bytes);
    RD(ctx->slot_flags, u32_bytes);
    RD(ctx->slot_room, u32_bytes);
    RD(ctx->slot_scope, u32_bytes);
    RD(ctx->slot_type, u32_bytes);
    RD(ctx->slot_stage, u32_bytes);
    RD(ctx->supersedes_slot, i32_bytes);
    RD(ctx->superseded_by, i32_bytes);
    RD(ctx->access_count, i32_bytes);
    RD(ctx->gamma_gate, f64_bytes);
    RD(ctx->confidence, f64_bytes);
    RD(ctx->decay_rate, f64_bytes);
    RD(ctx->fur_U, f64_bytes);
    RD(ctx->fur_credit_bias, f64_bytes);
    RD(ctx->ella_r_eff, f64_bytes);
    RD(ctx->created_at_ns, i64_bytes);
    RD(ctx->valid_from_ns, i64_bytes);
    RD(ctx->valid_until_ns, i64_bytes);
    RD(ctx->last_accessed_ns, i64_bytes);
    RD(ctx->ella_status, u32_bytes);
    RD(ctx->slot_sha256, sha_bytes);
    RD(ctx->ladc_heat, sizeof(ctx->ladc_heat));
    RD(ctx->K_fail, kf_bytes);
    RD(ctx->V_fail, vf_bytes);
    RD(ctx->fail_severity, fs_bytes);
    #undef RD

    recompute_bank_sha256(ctx);
    if (memcmp(ctx->bank_sha256, mf_hdr.bank_sha256, 32u) != 0)
    {
        asi_mf_destroy(ctx);
        free(buf);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "MEMORY_FABRIC SHA-256 verification failed");
        return -6;
    }

    free(buf);
    *out_ctx = ctx;
    return 0;
}

uint64_t asi_mf_receipt_count(const AsiMfContext *ctx)
{
    return ctx ? ctx->receipt_seq : 0u;
}

uint32_t asi_mf_read_receipts(
    const AsiMfContext *ctx,
    uint64_t after_seq,
    AsiMfReceipt *out_buf,
    uint32_t max_count
)
{
    if (!ctx || !out_buf || max_count == 0 || ctx->receipt_seq == 0)
        return 0;
    uint64_t total = ctx->receipt_seq;
    uint64_t oldest = (total > ctx->receipt_cap) ? (total - ctx->receipt_cap + 1u) : 1u;
    uint64_t start = (after_seq + 1u > oldest) ? (after_seq + 1u) : oldest;
    if (start > total)
        return 0;
    uint32_t n = 0;
    for (uint64_t seq = start; seq <= total && n < max_count; seq++)
    {
        uint32_t idx = (uint32_t)((seq - 1u) % ctx->receipt_cap);
        out_buf[n++] = ctx->receipts[idx];
    }
    return n;
}
