#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int asi_mf_compute_model_weights_sha256(
    const char *model_asi_path,
    uint8_t out_sha256[32],
    char *err_buf,
    size_t err_cap
)
{
    if (!model_asi_path || !out_sha256) return -1;
    FILE *fp = fopen(model_asi_path, "rb");
    if (!fp) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "cannot open model.asi");
        return -1;
    }
    AsiMfV2Header vh;
    if (fread(&vh, 1u, sizeof(vh), fp) != sizeof(vh) ||
        vh.magic != ASI_MF_V2_MAGIC || vh.version != ASI_MF_V2_VERSION ||
        vh.n_sections == 0 || vh.n_sections > 64u) {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid model.asi header");
        return -2;
    }
    AsiMfV2SectionEntry secs[64];
    fseek(fp, (long)vh.section_table_offset, SEEK_SET);
    if (fread(secs, sizeof(AsiMfV2SectionEntry), vh.n_sections, fp) != vh.n_sections) {
        fclose(fp);
        return -2;
    }
    const AsiMfV2SectionEntry *wsec = NULL;
    for (uint32_t i = 0; i < vh.n_sections; i++) {
        if (secs[i].type == ASI_MF_SEC_WEIGHTS) { wsec = &secs[i]; break; }
    }
    if (!wsec) {
        fclose(fp);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing WEIGHTS section 0x02");
        return -3;
    }
    uint8_t *chunk = (uint8_t *)malloc(1u << 20);
    if (!chunk) { fclose(fp); return -1; }
    AsiSha256Ctx h;
    asi_sha256_init(&h);
    fseek(fp, (long)wsec->offset, SEEK_SET);
    uint64_t rem = wsec->size;
    while (rem > 0) {
        size_t want = (rem > (1u << 20)) ? (1u << 20) : (size_t)rem;
        size_t got = fread(chunk, 1u, want, fp);
        if (got == 0) { free(chunk); fclose(fp); return -2; }
        asi_sha256_update(&h, chunk, got);
        rem -= got;
    }
    asi_sha256_final(&h, out_sha256);
    free(chunk);
    fclose(fp);
    return 0;
}

int asi_mf_get_dims(const AsiMfContext *ctx, uint32_t *out_n_slots, uint32_t *out_cap, uint32_t *out_d_k, uint32_t *out_d_v)
{
    (void)ctx; (void)out_n_slots; (void)out_cap; (void)out_d_k; (void)out_d_v;
    return -1;
}
const double *asi_mf_get_slot_v(const AsiMfContext *ctx, int32_t slot_id)
{
    (void)ctx; (void)slot_id;
    return NULL;
}
int asi_mf_get_slot_epistemic(
    const AsiMfContext *ctx, int32_t slot_id, uint32_t *out_flags, uint32_t *out_room,
    uint32_t *out_scope, double *out_conf, double *out_decay, int32_t *out_access,
    int64_t *out_last_ns, uint32_t *out_ella, double *out_fur_u)
{
    (void)ctx; (void)slot_id; (void)out_flags; (void)out_room; (void)out_scope;
    (void)out_conf; (void)out_decay; (void)out_access; (void)out_last_ns; (void)out_ella; (void)out_fur_u;
    return -1;
}
int asi_mf_get_fail_slot(
    const AsiMfContext *ctx, int32_t fail_idx, const double **out_k, const double **out_v,
    uint32_t *out_room, uint32_t *out_scope, double *out_sev)
{
    (void)ctx; (void)fail_idx; (void)out_k; (void)out_v; (void)out_room; (void)out_scope; (void)out_sev;
    return -1;
}
