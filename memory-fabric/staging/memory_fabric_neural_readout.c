#include "memory_fabric_neural_readout.h"
#include "sha256_hash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t nr_crc64_ecma(const uint8_t *data, size_t len)
{
    uint64_t crc = 0ULL;
    for (size_t i = 0; i < len; ++i)
    {
        crc ^= (uint64_t)data[i] << 56;
        for (int b = 0; b < 8; ++b)
        {
            if (crc & 0x8000000000000000ULL)
                crc = (crc << 1) ^ 0x42F0E1EBA9EA3693ULL;
            else
                crc <<= 1;
        }
    }
    return crc;
}

static size_t bridge_payload_floats(const AsiMfBridgeHeader *h)
{
    return (size_t)h->d_slot * h->d_in +
           (size_t)h->d_out * h->d_slot +
           (size_t)h->d_out +
           (size_t)h->d_out;
}

static void bridge_compute_integrity(const AsiMfReadoutBridge *br, uint64_t *out_crc, uint8_t out_sha[32])
{
    size_t n_u = (size_t)br->hdr.d_slot * br->hdr.d_in;
    size_t n_w = (size_t)br->hdr.d_out * br->hdr.d_slot;
    size_t n_b = (size_t)br->hdr.d_out;
    size_t total_bytes = (n_u + n_w + 2u * n_b) * sizeof(float);
    uint8_t *tmp = (uint8_t *)malloc(total_bytes);
    if (!tmp) return;
    size_t off = 0;
    memcpy(tmp + off, br->U_compress, n_u * sizeof(float)); off += n_u * sizeof(float);
    memcpy(tmp + off, br->W_fused,    n_w * sizeof(float)); off += n_w * sizeof(float);
    memcpy(tmp + off, br->b_out,      n_b * sizeof(float)); off += n_b * sizeof(float);
    memcpy(tmp + off, br->e_neutral,  n_b * sizeof(float));
    *out_crc = nr_crc64_ecma(tmp, total_bytes);
    AsiSha256Ctx sc;
    asi_sha256_init(&sc);
    asi_sha256_update(&sc, tmp, total_bytes);
    asi_sha256_final(&sc, out_sha);
    free(tmp);
}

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
)
{
    if (d_in == 0 || d_slot == 0 || d_out == 0 || max_mem_tokens == 0 ||
        !U_compress || !W_fused || !b_out || !e_neutral)
        return NULL;

    AsiMfReadoutBridge *br = (AsiMfReadoutBridge *)calloc(1u, sizeof(AsiMfReadoutBridge));
    if (!br) return NULL;

    memcpy(br->hdr.magic, ASI_MF_BRIDGE_MAGIC, 8u);
    br->hdr.format_version = ASI_MF_BRIDGE_VERSION;
    br->hdr.source_layer = source_layer;
    br->hdr.source_role = source_role;
    br->hdr.d_in = d_in;
    br->hdr.d_slot = d_slot;
    br->hdr.d_out = d_out;
    br->hdr.max_mem_tokens = max_mem_tokens;
    if (base_weights_sha256)
        memcpy(br->hdr.base_weights_sha256, base_weights_sha256, 32u);

    size_t n_u = (size_t)d_slot * d_in;
    size_t n_w = (size_t)d_out * d_slot;
    br->U_compress = (float *)malloc(n_u * sizeof(float));
    br->W_fused    = (float *)malloc(n_w * sizeof(float));
    br->b_out      = (float *)malloc((size_t)d_out * sizeof(float));
    br->e_neutral  = (float *)malloc((size_t)d_out * sizeof(float));
    if (!br->U_compress || !br->W_fused || !br->b_out || !br->e_neutral)
    {
        asi_mf_bridge_free(br);
        return NULL;
    }
    memcpy(br->U_compress, U_compress, n_u * sizeof(float));
    memcpy(br->W_fused,    W_fused,    n_w * sizeof(float));
    memcpy(br->b_out,      b_out,      (size_t)d_out * sizeof(float));
    memcpy(br->e_neutral,  e_neutral,  (size_t)d_out * sizeof(float));

    bridge_compute_integrity(br, &br->hdr.payload_crc64, br->hdr.payload_sha256);
    return br;
}

void asi_mf_bridge_free(AsiMfReadoutBridge *br)
{
    if (!br) return;
    free(br->U_compress);
    free(br->W_fused);
    free(br->b_out);
    free(br->e_neutral);
    free(br);
}

int asi_mf_bridge_save(const AsiMfReadoutBridge *br, const char *path)
{
    if (!br || !path) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t n_u = (size_t)br->hdr.d_slot * br->hdr.d_in;
    size_t n_w = (size_t)br->hdr.d_out * br->hdr.d_slot;
    size_t n_b = (size_t)br->hdr.d_out;
    int ok = (fwrite(&br->hdr, sizeof(br->hdr), 1u, fp) == 1u &&
              fwrite(br->U_compress, sizeof(float), n_u, fp) == n_u &&
              fwrite(br->W_fused,    sizeof(float), n_w, fp) == n_w &&
              fwrite(br->b_out,      sizeof(float), n_b, fp) == n_b &&
              fwrite(br->e_neutral,  sizeof(float), n_b, fp) == n_b);
    fclose(fp);
    return ok ? 0 : -1;
}

int asi_mf_bridge_load(const char *path, AsiMfReadoutBridge **out_br, char *err_buf, size_t err_cap)
{
    if (!path || !out_br) return -1;
    *out_br = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open bridge file");
        return -1;
    }
    AsiMfBridgeHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1u, fp) != 1u ||
        memcmp(hdr.magic, ASI_MF_BRIDGE_MAGIC, 8u) != 0 ||
        hdr.format_version != ASI_MF_BRIDGE_VERSION ||
        hdr.d_in == 0 || hdr.d_slot == 0 || hdr.d_out == 0 || hdr.max_mem_tokens == 0 ||
        hdr.d_slot > hdr.d_in)
    {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid ASIBRG01 header");
        return -2;
    }

    AsiMfReadoutBridge *br = (AsiMfReadoutBridge *)calloc(1u, sizeof(AsiMfReadoutBridge));
    if (!br) { fclose(fp); return -1; }
    br->hdr = hdr;
    size_t n_u = (size_t)hdr.d_slot * hdr.d_in;
    size_t n_w = (size_t)hdr.d_out * hdr.d_slot;
    size_t n_b = (size_t)hdr.d_out;
    (void)bridge_payload_floats(&hdr);

    br->U_compress = (float *)malloc(n_u * sizeof(float));
    br->W_fused    = (float *)malloc(n_w * sizeof(float));
    br->b_out      = (float *)malloc(n_b * sizeof(float));
    br->e_neutral  = (float *)malloc(n_b * sizeof(float));
    if (!br->U_compress || !br->W_fused || !br->b_out || !br->e_neutral ||
        fread(br->U_compress, sizeof(float), n_u, fp) != n_u ||
        fread(br->W_fused,    sizeof(float), n_w, fp) != n_w ||
        fread(br->b_out,      sizeof(float), n_b, fp) != n_b ||
        fread(br->e_neutral,  sizeof(float), n_b, fp) != n_b)
    {
        fclose(fp);
        asi_mf_bridge_free(br);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "truncated ASIBRG01 payload");
        return -3;
    }
    fclose(fp);

    uint64_t crc = 0;
    uint8_t sha[32] = {0};
    bridge_compute_integrity(br, &crc, sha);
    if (crc != br->hdr.payload_crc64 || memcmp(sha, br->hdr.payload_sha256, 32u) != 0)
    {
        asi_mf_bridge_free(br);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "ASIBRG01 CRC/SHA-256 verification failed");
        return -4;
    }
    *out_br = br;
    return 0;
}

int asi_mf_bridge_verify_model(const AsiMfReadoutBridge *br, const char *model_asi_path, char *err_buf, size_t err_cap)
{
    if (!br || !model_asi_path) return -1;
    uint8_t wsha[32] = {0};
    if (asi_mf_compute_model_weights_sha256(model_asi_path, wsha, err_buf, err_cap) != 0)
        return -2;
    if (memcmp(wsha, br->hdr.base_weights_sha256, 32u) != 0)
    {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "bridge base_weights_sha256 mismatch");
        return -4;
    }
    return 0;
}

int asi_mf_bridge_compress_trace(
    const AsiMfReadoutBridge *br,
    const float *acts,
    uint32_t n_tokens,
    double *out_v_slot
)
{
    if (!br || !acts || !out_v_slot || n_tokens == 0)
        return -1;
    uint32_t M = br->hdr.max_mem_tokens;
    uint32_t r = br->hdr.d_slot;
    uint32_t d_in = br->hdr.d_in;
    memset(out_v_slot, 0, (size_t)M * r * sizeof(double));
    uint32_t n_use = (n_tokens < M) ? n_tokens : M;
    for (uint32_t m = 0; m < n_use; ++m)
    {
        const float *h = acts + (size_t)m * d_in;
        double *v = out_v_slot + (size_t)m * r;
        for (uint32_t j = 0; j < r; ++j)
        {
            const float *u_row = br->U_compress + (size_t)j * d_in;
            double s = 0.0;
            for (uint32_t i = 0; i < d_in; ++i)
                s += (double)u_row[i] * (double)h[i];
            v[j] = s;
        }
    }
    return 0;
}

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
)
{
    if (alpha_override >= 0.0)
        return fmax(0.0, fmin(1.0, alpha_override));

    if ((slot_flags & ASI_MF_SLOT_COMMITTED) == 0u ||
        (slot_flags & ASI_MF_SLOT_DEPRECATED) != 0u ||
        (slot_flags & ASI_MF_SLOT_SUPERSEDED) != 0u)
    {
        return 0.0;
    }

    double ella_mult = 0.85;
    if (ella_status == ASI_MF_ELLA_CORROBORATED)
        ella_mult = 1.0;
    else if (ella_status == ASI_MF_ELLA_CONTESTED)
        ella_mult = 0.30;
    else if (ella_status == ASI_MF_ELLA_REFUTED)
        ella_mult = 0.0;

    if (ella_mult <= 0.0)
        return 0.0;

    double c_eff = fmax(0.0, fmin(1.0, confidence));
    if (decay_rate > 0.0 && query_time_ns > 0 && last_accessed_ns > 0)
    {
        double dt_hours = (double)(query_time_ns - last_accessed_ns) / 3600000000000.0;
        if (dt_hours > 0.0)
        {
            double stab = 1.0 + 0.1 * (double)(access_count > 0 ? access_count : 0);
            c_eff = fmax(0.01, c_eff * exp(-(decay_rate / stab) * dt_hours));
        }
    }

    double fail_mult = (fail_penalty > 0.0) ? exp(-0.5 * fail_penalty) : 1.0;
    double a = ella_mult * c_eff * fail_mult;
    return fmax(0.0, fmin(1.0, a));
}

static void decode_one_token_vec(
    const AsiMfReadoutBridge *br,
    const double *v_m,
    double alpha,
    float *out_e
)
{
    uint32_t d_out = br->hdr.d_out;
    uint32_t r = br->hdr.d_slot;
    double one_minus = 1.0 - alpha;
    for (uint32_t o = 0; o < d_out; ++o)
    {
        const float *w_row = br->W_fused + (size_t)o * r;
        double pred = (double)br->b_out[o];
        for (uint32_t j = 0; j < r; ++j)
            pred += (double)w_row[j] * v_m[j];
        out_e[o] = (float)(one_minus * (double)br->e_neutral[o] + alpha * pred);
    }
}

int asi_mf_readout_from_v_blend(
    const AsiMfReadoutBridge *br,
    const double *v_blend,
    double alpha,
    int skip_zero_pad,
    float *out_embds,
    uint32_t max_out_tokens,
    uint32_t *out_n_tokens
)
{
    if (!br || !v_blend || !out_embds || !out_n_tokens)
        return -1;
    *out_n_tokens = 0;
    alpha = fmax(0.0, fmin(1.0, alpha));
    if (alpha <= 1e-6)
        return 0;

    uint32_t M = br->hdr.max_mem_tokens;
    uint32_t r = br->hdr.d_slot;
    uint32_t d_out = br->hdr.d_out;
    uint32_t written = 0;

    for (uint32_t m = 0; m < M && written < max_out_tokens; ++m)
    {
        const double *vm = v_blend + (size_t)m * r;
        double n2 = 0.0;
        for (uint32_t j = 0; j < r; ++j) n2 += vm[j] * vm[j];
        if (skip_zero_pad && n2 < 1e-12)
            continue;
        decode_one_token_vec(br, vm, alpha, out_embds + (size_t)written * d_out);
        written++;
    }
    *out_n_tokens = written;
    return 0;
}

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
)
{
    if (!ctx || !br || !out_embds || !out_n_tokens)
        return -1;
    *out_n_tokens = 0;
    if (n_slots == 0 || !slot_ids)
        return 0;

    uint32_t d_v = 0;
    asi_mf_get_dims(ctx, NULL, NULL, NULL, &d_v);
    if (d_v != br->hdr.max_mem_tokens * br->hdr.d_slot)
        return -2;

    uint32_t total = 0;
    for (uint32_t s = 0; s < n_slots; ++s)
    {
        int32_t sid = slot_ids[s];
        const double *v_slot = asi_mf_get_slot_v(ctx, sid);
        if (!v_slot) continue;

        uint32_t flags = 0, room = 0, scope = 0, ella = 0;
        double conf = 0.0, decay = 0.0, fur_u = 0.0;
        int32_t acc = 0;
        int64_t last_ns = 0;
        if (asi_mf_get_slot_epistemic(ctx, sid, &flags, &room, &scope, &conf, &decay, &acc, &last_ns, &ella, &fur_u) != 0)
            continue;

        double alpha = asi_mf_readout_compute_alpha(flags, conf, decay, acc, last_ns, query_time_ns, ella, fail_penalty, alpha_override);
        if (out_alphas) out_alphas[s] = alpha;
        if (alpha <= 1e-6)
            continue;

        uint32_t added = 0;
        if (asi_mf_readout_from_v_blend(br, v_slot, alpha, 1,
                                        out_embds + (size_t)total * br->hdr.d_out,
                                        max_out_tokens - total, &added) != 0)
            return -3;
        total += added;
    }
    *out_n_tokens = total;
    return 0;
}

int asi_mf_readout_failure_slot(
    const AsiMfContext *ctx,
    const AsiMfReadoutBridge *br,
    int32_t fail_id,
    double alpha,
    float *out_embds,
    uint32_t max_out_tokens,
    uint32_t *out_n_tokens
)
{
    if (!ctx || !br || !out_embds || !out_n_tokens)
        return -1;
    *out_n_tokens = 0;
    const double *v_fail = NULL;
    if (asi_mf_get_fail_slot(ctx, fail_id, NULL, &v_fail, NULL, NULL, NULL) != 0 || !v_fail)
        return -2;
    return asi_mf_readout_from_v_blend(br, v_fail, alpha, 1, out_embds, max_out_tokens, out_n_tokens);
}
