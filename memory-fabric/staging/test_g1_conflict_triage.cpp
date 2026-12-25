#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <cstdint>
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
    fs::create_directories("/tmp/ember-mf-g1-triage");
    const std::string asi_path = "/tmp/ember-mf-g1-triage/g1_triage.asi";
    std::remove(asi_path.c_str());

    AsiMfContext *ctx = asi_mf_create(16, 8, 8, 8, 256);
    CHECK(ctx != nullptr, "create ctx");
    asi_mf_set_clock_ns(ctx, 1000);

    std::vector<double> k0(8, 0.0), v0(8, 0.1), k1(8, 0.0), v1(8, 0.2);
    k0[0] = 1.0; k1[0] = 0.99; k1[1] = 0.1;
    std::vector<double> k2(8, 0.0), v2(8, 0.3), k3(8, 0.0), v3(8, 0.4);
    k2[2] = 1.0; k3[2] = 0.99; k3[3] = 0.1;
    uint8_t ssha[32] = {0};

    int32_t s0 = asi_mf_commit_slot(ctx, k0.data(), v0.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0, 1000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
    int32_t s1 = asi_mf_commit_slot(ctx, k1.data(), v1.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.95, 0.0, 1000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
    int32_t s2 = asi_mf_commit_slot(ctx, k2.data(), v2.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0, 1000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
    int32_t s3 = asi_mf_commit_slot(ctx, k3.data(), v3.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0, 1000, 0, 999999999999LL, -1, UINT64_MAX, ssha);
    CHECK(s0 == 0 && s1 == 1 && s2 == 2 && s3 == 3, "commit 4 slots");

    uint8_t slot_h[32], val_old[32], val_new[32], slot_p[32], val_p[32], as_h[32], rat_h[32];
    asi_sha256_hash("port", 4, slot_h);
    asi_sha256_hash("8889", 4, val_old);
    asi_sha256_hash("8890", 4, val_new);
    asi_sha256_hash("tls", 3, slot_p);
    asi_sha256_hash("enabled", 7, val_p);
    asi_sha256_hash("assessor", 8, as_h);
    asi_sha256_hash("evidence", 8, rat_h);

    /* 1. Value-swap conflict detection (is_conf == 1) + OPEN -> INVESTIGATING -> RESOLVED */
    asi_mf_set_slot_proposition(ctx, s0, slot_h, val_old, +1);
    asi_mf_set_slot_proposition(ctx, s1, slot_h, val_new, +1);
    int is_conf = 0;
    double ce = asi_mf_trce_conflict_v2(ctx, s0, s1, &is_conf);
    CHECK(is_conf == 1 && ce >= 0.99, "TR-CE v2 must detect value-swap conflict");

    uint32_t d0 = 999;
    CHECK(asi_mf_conflict_open(ctx, s0, s1, as_h, rat_h, 2000, &d0) == 0 && d0 == 0u, "conflict_open");

    /* During OPEN, both s0 and s1 are in CONFLICT_MODE so enforce_conflict_mode=1 excludes them */
    int32_t idx[4] = {-1, -1, -1, -1}; double sc[4] = {0}; uint32_t cnt = 0;
    CHECK(asi_mf_recall(ctx, k0.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                        2500, 1, 1, 0.0, 0.01, 0.1, 4u, idx, sc, nullptr, &cnt) == 0, "recall while open");
    for (uint32_t i = 0; i < cnt; ++i) CHECK(idx[i] != s0 && idx[i] != s1, "CONFLICT_MODE slots must be hidden");

    CHECK(asi_mf_conflict_transition(ctx, d0, ASI_MF_CONF_INVESTIGATING, -1, as_h, rat_h, 2100) == 0, "to INVESTIGATING");
    CHECK(asi_mf_conflict_transition(ctx, d0, ASI_MF_CONF_OPEN, -1, as_h, rat_h, 2150) == -2, "backward transition must fail -2");
    CHECK(asi_mf_conflict_transition(ctx, d0, ASI_MF_CONF_RESOLVED, s1, as_h, rat_h, 2200) == 0, "to RESOLVED");
    CHECK(asi_mf_conflict_transition(ctx, d0, ASI_MF_CONF_ACCEPTED_BOTH, -1, as_h, rat_h, 2300) == -2, "terminal transition must fail -2");

    CHECK(asi_mf_recall(ctx, k0.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                        2500, 1, 1, 0.0, 0.01, 0.1, 4u, idx, sc, nullptr, &cnt) == 0 && cnt >= 1 && idx[0] == s1,
          "winner s1 must be recalled after RESOLVED");
    for (uint32_t i = 0; i < cnt; ++i) CHECK(idx[i] != s0, "loser s0 must be superseded");

    /* 2. Polarity-flip conflict detection + OPEN -> ACCEPTED_BOTH */
    asi_mf_set_slot_proposition(ctx, s2, slot_p, val_p, +1);
    asi_mf_set_slot_proposition(ctx, s3, slot_p, val_p, -1);
    int is_conf_p = 0;
    double ce_p = asi_mf_trce_conflict_v2(ctx, s2, s3, &is_conf_p);
    CHECK(is_conf_p == 1 && ce_p >= 0.99, "TR-CE v2 must detect polarity-flip conflict");

    uint32_t d1 = 999;
    CHECK(asi_mf_conflict_open(ctx, s2, s3, as_h, rat_h, 3000, &d1) == 0 && d1 == 1u, "open polarity conflict");
    CHECK(asi_mf_conflict_transition(ctx, d1, ASI_MF_CONF_ACCEPTED_BOTH, -1, as_h, rat_h, 3100) == 0, "ACCEPTED_BOTH");
    CHECK(asi_mf_recall(ctx, k2.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                        3200, 1, 1, 0.0, 0.01, 0.1, 4u, idx, sc, nullptr, &cnt) == 0 && cnt >= 2,
          "both s2 and s3 must be active after ACCEPTED_BOTH");

    /* 3. Persist to .asi 0x0C, cold reload, and verify exact triage state */
    uint8_t sha_before[32]; asi_mf_bank_sha256(ctx, sha_before);
    CHECK(asi_mf_pack_asi_v2(ctx, asi_path.c_str(), 0) == 0, "pack_asi_v2");
    asi_mf_destroy(ctx);

    char err[256] = {0};
    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2(asi_path.c_str(), &rel, err, sizeof(err)) == 0 && rel != nullptr, err);
    uint8_t sha_after[32]; asi_mf_bank_sha256(rel, sha_after);
    CHECK(std::memcmp(sha_before, sha_after, 32) == 0, "bank SHA mismatch after reload");
    CHECK(asi_mf_get_conflict_decision_count(rel) == 2u, "decision count mismatch");
    AsiMfConflictDecision dec0{}, dec1{};
    CHECK(asi_mf_get_conflict_decision(rel, 0u, &dec0) == 0 && dec0.status == ASI_MF_CONF_RESOLVED && dec0.winner_slot == s1, "dec0 mismatch");
    CHECK(asi_mf_get_conflict_decision(rel, 1u, &dec1) == 0 && dec1.status == ASI_MF_CONF_ACCEPTED_BOTH && dec1.winner_slot == -1, "dec1 mismatch");
    asi_mf_destroy(rel);

    fs::remove_all("/tmp/ember-mf-g1-triage");
    std::cout << "G1_CONFLICT_TRIAGE_ALL_PASS (is_conf=1, OPEN->INVESTIGATING->RESOLVED, ACCEPTED_BOTH, terminal=-2, 0x0C reload)\n";
    return 0;
}
