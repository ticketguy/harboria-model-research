#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static const char *kBaseModelAsi = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kCleanDir     = "/tmp/ember-mf-g4-cleanroom";

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

static std::vector<double> make_unit_vec(uint32_t dim, uint64_t seed) {
    std::vector<double> v(dim, 0.0);
    double n2 = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        uint64_t x = seed * 6364136223846793005ULL + (i + 1u) * 1442695040888963407ULL;
        x ^= x >> 30;
        double f = static_cast<double>(static_cast<int64_t>(x % 2001ULL) - 1000LL) / 1000.0;
        v[i] = f;
        n2 += f * f;
    }
    double inv = 1.0 / std::sqrt(n2);
    for (double &x : v) x *= inv;
    return v;
}

static size_t count_dir_entries(const fs::path &dir) {
    size_t n = 0;
    for (const auto &e : fs::directory_iterator(dir)) {
        (void)e;
        n++;
    }
    return n;
}

int main() {
    std::error_code ec;
    fs::remove_all(kCleanDir, ec);
    fs::create_directories(kCleanDir, ec);
    CHECK(fs::exists(kCleanDir), "create clean dir");

    const uint32_t d_k = 64;
    const uint32_t d_v = 128;
    char err[512] = {0};

    uint8_t base_wsha[32] = {0};
    CHECK(asi_mf_compute_model_weights_sha256(kBaseModelAsi, base_wsha, err, sizeof(err)) == 0, err);

    AsiMfContext *ctx = asi_mf_create_quantized(64, d_k, d_v, 8, 256, ASI_MF_Q4_0, 0);
    CHECK(ctx != nullptr, "create q4_0 ctx");
    asi_mf_set_base_weights_sha256(ctx, base_wsha);
    asi_mf_set_clock_ns(ctx, 1000000);

    uint8_t ssha[32] = {0};
    for (uint32_t i = 0; i < 5; ++i) {
        auto k = make_unit_vec(d_k, 100u + i);
        auto v = make_unit_vec(d_v, 200u + i);
        int32_t sid = asi_mf_commit_slot(ctx, k.data(), v.data(),
                                         ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                         ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                         1.0, 0.95, 0.01, 1000, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
        CHECK(sid == static_cast<int32_t>(i), "commit project slot");
    }
    /* Room-personal isolation trap matching slot 2's key */
    {
        auto k = make_unit_vec(d_k, 102u);
        auto v = make_unit_vec(d_v, 999u);
        int32_t pid = asi_mf_commit_slot(ctx, k.data(), v.data(),
                                         ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_AGENT,
                                         ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                         1.0, 0.99, 0.01, 1000, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
        CHECK(pid == 5, "commit personal trap");
    }

    const std::string brain_path = std::string(kCleanDir) + "/brain.asi";
    CHECK(asi_mf_pack_tail_into_unified_asi_ex(kBaseModelAsi, ctx, brain_path.c_str(), 1, err, sizeof(err)) == 0, err);
    asi_mf_destroy(ctx);

    /* Switch into isolated clean directory: ONLY brain.asi must exist (0 external DB/corpus files) */
    CHECK(chdir(kCleanDir) == 0, "chdir cleanroom");
    CHECK(count_dir_entries(kCleanDir) == 1 && fs::exists("brain.asi"), "cleanroom must contain strictly 1 file (brain.asi)");

    /* Co-load 0x02 + 0x03 via lila_asi_open inside cleanroom */
    LilaAsiModel *lm = lila_asi_open("brain.asi", err, sizeof(err));
    CHECK(lm != nullptr, err);
    const void *sec_ptr = nullptr; size_t sec_sz = 0;
    CHECK(lila_asi_get_section(lm, ASI_SEC_MEMORY_FABRIC, &sec_ptr, &sec_sz) == 0 && sec_ptr != nullptr && sec_sz > 128,
          "lila_asi_get_section 0x03");
    lila_asi_close(lm);

    /* Load 0x03 Fabric directly from brain.asi, recall in ROOM_PROJECT (0 personal leaks) */
    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2("brain.asi", &rel, err, sizeof(err)) == 0 && rel != nullptr, err);
    auto qk = make_unit_vec(d_k, 102u);
    int32_t idx[3] = {-1, -1, -1};
    double sc[3] = {0.0, 0.0, 0.0};
    std::vector<double> vb(d_v, 0.0);
    uint32_t cnt = 0;
    CHECK(asi_mf_recall(rel, qk.data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                        2000, 1, 1, 0.0, 0.01, 0.1, 3u, idx, sc, vb.data(), &cnt) == 0, "recall");
    CHECK(cnt >= 1 && idx[0] == 2, "expected slot 2 top-1");
    for (uint32_t c = 0; c < cnt; ++c) CHECK(idx[c] != 5, "room isolation leak!");

    /* Commit a new slot in-place inside cleanroom, cold-reload, verify 0x02 + 0x03 SHAs */
    auto kn = make_unit_vec(d_k, 106u);
    auto vn = make_unit_vec(d_v, 206u);
    int32_t s6 = asi_mf_commit_slot(rel, kn.data(), vn.data(),
                                    ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                    ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                    1.0, 0.96, 0.01, 3000, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
    CHECK(s6 == 6, "commit slot 6");
    uint8_t sha_before[32]; asi_mf_bank_sha256(rel, sha_before);
    CHECK(asi_mf_pack_tail_into_unified_asi("brain.asi", rel, "brain.asi", err, sizeof(err)) == 0, err);
    asi_mf_destroy(rel);

    uint8_t wsha_after[32] = {0};
    CHECK(asi_mf_compute_model_weights_sha256("brain.asi", wsha_after, err, sizeof(err)) == 0, err);
    CHECK(std::memcmp(wsha_after, base_wsha, 32) == 0, "0x02 SHA changed!");

    AsiMfContext *rel2 = nullptr;
    CHECK(asi_mf_load_asi_v2("brain.asi", &rel2, err, sizeof(err)) == 0 && rel2 != nullptr, err);
    uint8_t sha_after[32]; asi_mf_bank_sha256(rel2, sha_after);
    CHECK(std::memcmp(sha_after, sha_before, 32) == 0, "bank SHA mismatch after cold reload");
    asi_mf_destroy(rel2);

    /* Still strictly 1 file in cleanroom (no external sidecar/DB created) */
    CHECK(count_dir_entries(kCleanDir) == 1 && fs::exists("brain.asi"), "cleanroom polluted with extra files!");
    CHECK(chdir("/home/ticket/workspaces/memory-fabric/staging") == 0, "restore cwd");
    fs::remove_all(kCleanDir, ec);

    std::cout << "G4_CLEAN_ROOM_VER01_PASS (1 file brain.asi, 0 external RAG/DB, 0 room leaks, 0x02+0x03 SHA verified)\n";
    return 0;
}
