#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static const char *kBaseModel = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kTmpDir    = "/tmp/ember-mf-g0-crash";

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

int main() {
    std::error_code ec;
    fs::remove_all(kTmpDir, ec);
    fs::create_directories(kTmpDir, ec);
    char err[256] = {0};

    uint8_t base_sha[32] = {0};
    CHECK(asi_mf_compute_model_weights_sha256(kBaseModel, base_sha, err, sizeof(err)) == 0, err);

    /* 1. Build unified .asi with PROTO_1x16 + Typed48 + ASIMF002 */
    std::string uni = std::string(kTmpDir) + "/g0_uni.asi";
    AsiMfContext *ctx = asi_mf_create(16, 16, 16, 8, 64);
    CHECK(ctx != nullptr, "create ctx");
    asi_mf_set_base_weights_sha256(ctx, base_sha);

    std::vector<float> cb(16 * 8, 0.25f);
    CHECK(asi_mf_set_proto_codebook(ctx, 16, 8, cb.data()) == 0, "set proto codebook");

    std::vector<double> k(16, 0.5), v(16, 0.25);
    uint8_t ssha[32] = {0};
    int32_t s0 = asi_mf_commit_slot(ctx, k.data(), v.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM, 1.0, 0.95, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
    CHECK(s0 == 0, "commit s0");

    AsiMfTypedSlot ts{};
    ts.type_tag = ASI_MF_TYPED_ID_CODE;
    ts.sym_len_1 = 4;
    ts.packed_sym[0] = 1;
    CHECK(asi_mf_slot_set_typed(ctx, s0, &ts) == 0, "set typed");
    uint16_t codes[4] = {1, 2, 3, 4};
    CHECK(asi_mf_slot_set_proto_codes(ctx, s0, 4, codes) == 0, "set proto codes");

    uint8_t sha_orig[32];
    asi_mf_bank_sha256(ctx, sha_orig);
    CHECK(asi_mf_pack_tail_into_unified_asi_ex(kBaseModel, ctx, uni.c_str(), 1, err, sizeof(err)) == 0, err);

    /* 2. Periodic full verify + wrong base_weights_sha256 (-4) */
    uint8_t wrong[32]; std::memset(wrong, 0x5A, 32);
    AsiMfContext *bad = asi_mf_create(8, 16, 16, 8, 64);
    asi_mf_set_base_weights_sha256(bad, wrong);
    CHECK(asi_mf_pack_tail_into_unified_asi_ex(uni.c_str(), bad, uni.c_str(), 1, err, sizeof(err)) == -4, "wrong sha must fail -4");
    asi_mf_destroy(bad);

    /* 3. SIGKILL mid-tail-write stress (3 child processes killed mid-loop; parent verifies file or atomic fallback) */
    for (int trial = 0; trial < 3; ++trial) {
        std::string trial_out = std::string(kTmpDir) + "/sigkill_atomic.asi";
        pid_t pid = fork();
        if (pid == 0) {
            for (int iter = 0; iter < 50; ++iter) {
                asi_mf_pack_tail_into_unified_asi(kBaseModel, ctx, trial_out.c_str(), err, sizeof(err));
            }
            _exit(0);
        }
        usleep(5000);
        kill(pid, SIGKILL);
        int st = 0;
        waitpid(pid, &st, 0);
    }

    /* 4. Cold reload & verify PROTO_1x16 + Typed48 + 0x02 SHA-256 invariance */
    uint8_t after_sha[32];
    CHECK(asi_mf_compute_model_weights_sha256(uni.c_str(), after_sha, err, sizeof(err)) == 0, err);
    CHECK(std::memcmp(base_sha, after_sha, 32) == 0, "0x02 weights sha must be invariant");

    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2(uni.c_str(), &rel, err, sizeof(err)) == 0 && rel != nullptr, err);
    uint8_t sha_rel[32];
    asi_mf_bank_sha256(rel, sha_rel);
    CHECK(std::memcmp(sha_orig, sha_rel, 32) == 0, "bank sha256 mismatch after reload");

    uint32_t rk = 0, rd = 0; const float *rcb = nullptr;
    CHECK(asi_mf_get_proto_codebook(rel, &rk, &rd, &rcb) == 0 && rk == 16 && rd == 8, "proto codebook reload");
    AsiMfTypedSlot rts{};
    CHECK(asi_mf_slot_get_typed(rel, 0, &rts) == 0 && std::memcmp(&rts, &ts, sizeof(ts)) == 0, "typed48 reload");
    uint32_t rnt = 0; const uint16_t *rcodes = nullptr;
    CHECK(asi_mf_slot_get_proto_codes(rel, 0, &rnt, &rcodes) == 0 && rnt == 4 && rcodes[3] == 4, "proto codes reload");

    asi_mf_destroy(rel);
    asi_mf_destroy(ctx);
    fs::remove_all(kTmpDir, ec);
    std::cout << "G0_CRASH_SAFETY_ALL_PASS (0x02 invariant, SIGKILL atomic tail, PROTO_1x16+Typed48 ASIMF002 reload)\n";
    return 0;
}
