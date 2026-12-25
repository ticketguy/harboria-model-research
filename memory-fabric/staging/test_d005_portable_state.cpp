#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

int main() {
    fs::create_directories("/tmp/ember-mf-d005");
    const std::string asi_path = "/tmp/ember-mf-d005/d005_portable.asi";
    std::remove(asi_path.c_str());

    AsiMfContext *ctx = asi_mf_create_quantized(16, 16, 16, 8, 64, ASI_MF_Q4_0, 0);
    CHECK(ctx != nullptr, "create q4_0 ctx");

    std::vector<double> k0(16, 0.25), v0(16, 0.50);
    std::vector<double> k1(16, 0.75), v1(16, 0.90);
    uint8_t ssha[32] = {0};
    int32_t s0 = asi_mf_commit_slot(ctx, k0.data(), v0.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.85, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
    int32_t s1 = asi_mf_commit_slot(ctx, k1.data(), v1.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.95, 0.0, 2000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
    CHECK(s0 == 0 && s1 == 1, "commit slots");

    uint8_t sha_before_d005[32];
    asi_mf_bank_sha256(ctx, sha_before_d005);

    /* 1. Lifecycle states */
    CHECK(asi_mf_set_slot_lifecycle(ctx, s0, ASI_MF_LIFE_DORMANT) == 0, "set s0 dormant");
    CHECK(asi_mf_set_slot_lifecycle(ctx, s1, ASI_MF_LIFE_ACTIVE) == 0, "set s1 active");
    CHECK(asi_mf_set_slot_lifecycle(ctx, s0, 99u) < 0, "reject invalid lifecycle");

    /* 2. Reflection */
    uint8_t sum_h[32], auth_h[32];
    asi_sha256_hash("refl_summary", 12, sum_h);
    asi_sha256_hash("agent_reflector", 15, auth_h);
    int32_t r0 = asi_mf_record_reflection(ctx, s0, 2u, 3000, 0.82, sum_h, auth_h);
    CHECK(r0 == 0 && asi_mf_get_reflection_count(ctx) == 1u, "record reflection");

    /* 3. Conflict Decision */
    uint8_t as_h[32], rat_h[32];
    asi_sha256_hash("assessor_1", 10, as_h);
    asi_sha256_hash("rationale_1", 11, rat_h);
    int32_t c0 = asi_mf_record_conflict_decision(ctx, s0, s1, ASI_MF_CONF_RESOLVED, s1, 4000, as_h, rat_h);
    CHECK(c0 == 0 && asi_mf_get_conflict_decision_count(ctx) == 1u, "record conflict decision");

    /* 4. Finalized Lobby Decision */
    uint8_t brd_h[32], dec_h[32], lob_auth_h[32];
    asi_sha256_hash("board_proj", 10, brd_h);
    asi_sha256_hash("decision_promote_s1", 19, dec_h);
    asi_sha256_hash("lobby_lead", 10, lob_auth_h);
    int32_t l0 = asi_mf_record_lobby_decision(ctx, s1, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 3u, 5000,
                                              brd_h, dec_h, lob_auth_h);
    CHECK(l0 == 0 && asi_mf_get_lobby_decision_count(ctx) == 1u, "record lobby decision");

    uint8_t sha_after_d005[32];
    asi_mf_bank_sha256(ctx, sha_after_d005);
    CHECK(std::memcmp(sha_before_d005, sha_after_d005, 32) != 0, "D-005 state must update bank_sha256");

    /* 5. Pack -> Destroy -> Cold Reload -> Exact Field Verification */
    CHECK(asi_mf_pack_asi_v2(ctx, asi_path.c_str(), 0) == 0, "pack_asi_v2");
    asi_mf_destroy(ctx);

    char err[256] = {0};
    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2(asi_path.c_str(), &rel, err, sizeof(err)) == 0 && rel != nullptr, err);

    uint8_t sha_rel[32];
    asi_mf_bank_sha256(rel, sha_rel);
    CHECK(std::memcmp(sha_after_d005, sha_rel, 32) == 0, "cold reload bank_sha256 mismatch");

    uint32_t lf0 = 99u, lf1 = 99u;
    CHECK(asi_mf_get_slot_lifecycle(rel, 0, &lf0) == 0 && lf0 == ASI_MF_LIFE_DORMANT, "s0 lifecycle mismatch");
    CHECK(asi_mf_get_slot_lifecycle(rel, 1, &lf1) == 0 && lf1 == ASI_MF_LIFE_ACTIVE, "s1 lifecycle mismatch");

    CHECK(asi_mf_get_reflection_count(rel) == 1u, "reflection count mismatch");
    AsiMfReflectionRecord rr{};
    CHECK(asi_mf_get_reflection(rel, 0u, &rr) == 0, "get_reflection");
    CHECK(rr.target_slot_id == 0 && rr.trigger_kind == 2u && rr.created_at_ns == 3000 &&
          std::memcmp(rr.summary_hash, sum_h, 32) == 0 && std::memcmp(rr.author_hash, auth_h, 32) == 0,
          "reflection fields mismatch");

    CHECK(asi_mf_get_conflict_decision_count(rel) == 1u, "conflict decision count mismatch");
    AsiMfConflictDecision cd{};
    CHECK(asi_mf_get_conflict_decision(rel, 0u, &cd) == 0, "get_conflict_decision");
    CHECK(cd.slot_a == 0 && cd.slot_b == 1 && cd.status == ASI_MF_CONF_RESOLVED &&
          cd.winner_slot == 1 && cd.decided_at_ns == 4000 &&
          std::memcmp(cd.assessor_hash, as_h, 32) == 0 && std::memcmp(cd.rationale_hash, rat_h, 32) == 0,
          "conflict decision fields mismatch");

    CHECK(asi_mf_get_lobby_decision_count(rel) == 1u, "lobby decision count mismatch");
    AsiMfLobbyDecision ld{};
    CHECK(asi_mf_get_lobby_decision(rel, 0u, &ld) == 0, "get_lobby_decision");
    CHECK(ld.promoted_slot_id == 1 && ld.room_id == ASI_MF_ROOM_PROJECT && ld.scope_id == ASI_MF_SCOPE_AGENT &&
          ld.corroborations == 3u && ld.finalized_at_ns == 5000 &&
          std::memcmp(ld.board_hash, brd_h, 32) == 0 && std::memcmp(ld.decision_hash, dec_h, 32) == 0 &&
          std::memcmp(ld.author_hash, lob_auth_h, 32) == 0,
          "lobby decision fields mismatch");

    asi_mf_destroy(rel);

    /* 6. Tamper test: locate 0x0C subsection inside 0x03 and flip a byte -> must fail closed -4 */
    FILE *fp = std::fopen(asi_path.c_str(), "r+b");
    CHECK(fp != nullptr, "open tamper file");
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::vector<uint8_t> bytes((size_t)sz);
    std::fseek(fp, 0, SEEK_SET);
    CHECK(std::fread(bytes.data(), 1, (size_t)sz, fp) == (size_t)sz, "read file for tamper");

    AsiMfV2Header vh{};
    std::memcpy(&vh, bytes.data(), sizeof(vh));
    const auto *secs = reinterpret_cast<const AsiMfV2SectionEntry *>(bytes.data() + vh.section_table_offset);
    uint64_t off03 = 0;
    for (uint32_t i = 0; i < vh.n_sections; ++i) {
        if (secs[i].type == ASI_MF_SEC_MEMORY_FABRIC) off03 = secs[i].offset;
    }
    CHECK(off03 > 0, "find 0x03 section");
    const auto *subs = reinterpret_cast<const AsiMfSubSectionEntry *>(bytes.data() + off03 + sizeof(AsiMemoryFabricHeader));
    uint32_t n_sub = (uint32_t)((subs[0].offset - sizeof(AsiMemoryFabricHeader)) / sizeof(AsiMfSubSectionEntry));
    uint64_t flip_pos = 0;
    for (uint32_t s = 0; s < n_sub; ++s) {
        if (subs[s].sub_type == ASI_MF_SUB_PORTABLE_STATE && subs[s].size > 0) {
            flip_pos = off03 + subs[s].offset + subs[s].size / 2u;
            break;
        }
    }
    CHECK(flip_pos > 0, "find 0x0C subsection");

    uint8_t b = bytes[flip_pos] ^ 0xFFu;
    std::fseek(fp, (long)flip_pos, SEEK_SET);
    CHECK(std::fwrite(&b, 1, 1, fp) == 1, "write tampered byte");
    std::fclose(fp);

    AsiMfContext *bad = nullptr;
    int trc = asi_mf_load_asi_v2(asi_path.c_str(), &bad, err, sizeof(err));
    CHECK(trc == -4 && bad == nullptr, "tampered 0x0C must fail closed -4");

    fs::remove_all("/tmp/ember-mf-d005");
    std::cout << "D005_PORTABLE_STATE_ALL_PASS (0x0C lifecycle + reflection + conflict + lobby + tamper=-4)\n";
    return 0;
}
