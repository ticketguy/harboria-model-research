/* Phase A Verification Suite: Complete ASIMF002 Persistence, Fail-Closed Tamper/Truncation,
 * Legacy v1 Backward Compatibility, Unified Tail-Append .asi, and Sidecar Binding.
 */

#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char *kModelA = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kModelB = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
static const char *kTmpDir = "/tmp/ember-mf-phase-a";

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

static std::vector<uint8_t> read_file_bytes(const std::string &p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static void write_file_bytes(const std::string &p, const std::vector<uint8_t> &b) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

static void populate_twin_context(AsiMfContext *ctx, const uint8_t model_wsha[32]) {
    const uint32_t D = 16;
    const int64_t T0 = 1700000000000000000LL;
    asi_mf_set_clock_ns(ctx, T0);
    asi_mf_set_base_weights_sha256(ctx, model_wsha);

    auto mk_vec = [&](int seed) {
        std::vector<double> v(D, 0.0);
        for (uint32_t i = 0; i < D; ++i) v[i] = std::sin(0.37 * (seed + 1) * (i + 1));
        double n2 = 0.0;
        for (double x : v) n2 += x * x;
        double inv = 1.0 / std::sqrt(n2);
        for (double &x : v) x *= inv;
        return v;
    };

    uint8_t ssha[32];
    auto v0 = mk_vec(0), v1 = mk_vec(1), v2 = mk_vec(2), v3 = mk_vec(3);
    int32_t s0 = asi_mf_commit_slot(ctx, v0.data(), v0.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.95, 0.02, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
    int32_t s1 = asi_mf_commit_slot(ctx, v1.data(), v1.data(), ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
    int32_t s2 = asi_mf_commit_slot(ctx, v2.data(), v2.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_SENSORY, 0.0, 0.85, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha); /* proposal */
    int32_t s3 = asi_mf_commit_slot(ctx, v3.data(), v3.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_SKILL, ASI_MF_STAGE_LTM, 1.0, 0.99, 0.005, T0, 0, INT64_MAX / 2, s0, UINT64_MAX, ssha); /* supersedes s0 */
    (void)s1; (void)s2;

    asi_mf_reinforce_slot(ctx, s3);
    asi_mf_commit_failure(ctx, v3.data(), v3.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 2.5);
    asi_mf_commit_failure(ctx, v1.data(), v1.data(), ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, 1.5);

    std::vector<double> scores = {0.92, 0.1, -0.05, 0.02, 0.08, -0.03, 0.04, 0.01};
    double h_out = 0.0; uint32_t adm = 0;
    asi_mf_ladc_step(ctx, scores.data(), static_cast<uint32_t>(scores.size()), ASI_MF_ROOM_PROJECT, 0.5, 0.25, 0.8, 1.0, &h_out, &adm, nullptr);

    double u = 0.0, b = 0.0;
    asi_mf_fur_update(ctx, s3, 777u, 0.9, 0, 0.01, 1.0, 0.15, &u, &b);
    asi_mf_fur_update(ctx, s3, 888u, 0.7, 0, 0.01, 1.0, 0.15, &u, &b);

    std::vector<double> e0(D, 0.0), e1(D, 0.0);
    e0[0] = 1.0; e1[1] = 1.0;
    double re = 0.0, lam = 0.0; uint32_t st = 0;
    asi_mf_ella_spectral_step(ctx, s3, e0.data(), D, +1, 8, 1.5, &re, &lam, &st);
    asi_mf_ella_spectral_step(ctx, s3, e1.data(), D, +1, 8, 1.5, &re, &lam, &st);

    int32_t rp[5] = {0, 0, 1, 1, 1};
    int32_t ci[1] = {s3};
    double vals[1] = {0.88};
    uint8_t et[1] = {1};
    asi_mf_set_csr_graph(ctx, rp, ci, vals, et, 4, 1);

    std::vector<double> cents(2 * D, 0.0), W(2 * D * D, 0.0);
    cents[0] = 1.0; cents[D + 1] = 1.0;
    for (uint32_t i = 0; i < D; ++i) {
        W[i * D + i] = 1.0;
        W[D * D + i * D + i] = 2.0;
    }
    asi_mf_hmop_fit(ctx, 2, cents.data(), W.data(), 16);
}

int main() {
    std::error_code ec;
    fs::remove_all(kTmpDir, ec);
    fs::create_directories(kTmpDir, ec);

    uint8_t model_wsha[32] = {0};
    char err[256] = {0};
    CHECK(asi_mf_compute_model_weights_sha256(kModelA, model_wsha, err, sizeof(err)) == 0, err);

    /* 1. Full-State Bitwise & Post-Reload Behavioral Equivalence */
    AsiMfContext *orig = asi_mf_create(64, 16, 16, 8, 512);
    AsiMfContext *twin = asi_mf_create(64, 16, 16, 8, 512);
    CHECK(orig && twin, "alloc orig/twin");
    populate_twin_context(orig, model_wsha);
    populate_twin_context(twin, model_wsha);

    uint8_t sha_orig[32], sha_twin[32], sha_rel[32];
    asi_mf_bank_sha256(orig, sha_orig);
    asi_mf_bank_sha256(twin, sha_twin);
    CHECK(std::memcmp(sha_orig, sha_twin, 32) == 0, "twin SHA mismatch");

    std::string v2_path = std::string(kTmpDir) + "/full_v2.asi";
    CHECK(asi_mf_pack_asi_v2(twin, v2_path.c_str(), 0) == 0, "pack_asi_v2 failed");
    asi_mf_destroy(twin);
    twin = nullptr;

    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2(v2_path.c_str(), &rel, err, sizeof(err)) == 0 && rel != nullptr, err);
    asi_mf_bank_sha256(rel, sha_rel);
    CHECK(std::memcmp(sha_orig, sha_rel, 32) == 0, "post-reload SHA mismatch");
    uint32_t bad = 99;
    CHECK(asi_mf_audit_integrity(rel, 0, sha_rel, &bad) == 0 && bad == 0, "post-reload audit failed");
    CHECK(asi_mf_get_clock_ns(orig) == asi_mf_get_clock_ns(rel), "clock_ns mismatch");
    uint8_t bw_rel[32];
    CHECK(asi_mf_get_base_weights_sha256(rel, bw_rel) == 0 && std::memcmp(bw_rel, model_wsha, 32) == 0, "binding sha mismatch");

    // Post-reload behavioral parity across FUR, ELLA, CSR, H-MoP-LTM, Room-scoped Failure, +24h Decay
    double u_o = 0, b_o = 0, u_r = 0, b_r = 0;
    CHECK(asi_mf_fur_update(orig, 3, 888u, 0.6, 0, 0.01, 2.0, 0.15, &u_o, &b_o) == 0, "fur orig");
    CHECK(asi_mf_fur_update(rel,  3, 888u, 0.6, 0, 0.01, 2.0, 0.15, &u_r, &b_r) == 0, "fur rel");
    CHECK(u_o == u_r && b_o == b_r, "post-reload FUR actor/posterior mismatch");

    std::vector<double> e2(16, 0.0); e2[1] = 0.8; e2[2] = 0.6;
    double re_o = 0, lam_o = 0, re_r = 0, lam_r = 0; uint32_t st_o = 0, st_r = 0;
    CHECK(asi_mf_ella_spectral_step(orig, 3, e2.data(), 16, +1, 8, 1.5, &re_o, &lam_o, &st_o) == 0, "ella orig");
    CHECK(asi_mf_ella_spectral_step(rel,  3, e2.data(), 16, +1, 8, 1.5, &re_r, &lam_r, &st_r) == 0, "ella rel");
    CHECK(re_o == re_r && lam_o == lam_r && st_o == st_r, "post-reload S-ELLA covariance mismatch");

    std::vector<double> qctx(8, 1.0);
    int32_t ps_o[4] = {-1}, ps_r[4] = {-1}; uint32_t pc_o = 0, pc_r = 0;
    CHECK(asi_mf_csr_pairing_select(orig, qctx.data(), 1, 0xFFu, nullptr, nullptr, 1024, 1.0, 0.0, 0.5, 0.2, ps_o, &pc_o) == 0, "csr orig");
    CHECK(asi_mf_csr_pairing_select(rel,  qctx.data(), 1, 0xFFu, nullptr, nullptr, 1024, 1.0, 0.0, 0.5, 0.2, ps_r, &pc_r) == 0, "csr rel");
    CHECK(pc_o == 1 && pc_r == 1 && ps_o[0] == 3 && ps_r[0] == 3, "post-reload CSR mismatch");

    std::vector<double> ql(16, 0.0), vo(16, 0.0), vr(16, 0.0); ql[1] = 1.0;
    uint32_t lo = 99, lr = 99;
    CHECK(asi_mf_hmop_ltm_query(orig, ql.data(), vo.data(), &lo) == 0, "hmop orig");
    CHECK(asi_mf_hmop_ltm_query(rel,  ql.data(), vr.data(), &lr) == 0, "hmop rel");
    CHECK(lo == 1 && lr == 1 && std::memcmp(vo.data(), vr.data(), 16 * sizeof(double)) == 0, "post-reload H-MoP-LTM mismatch");

    std::vector<double> q3(16, 0.0);
    for (uint32_t i = 0; i < 16; ++i) q3[i] = std::sin(0.37 * 4 * (i + 1));
    int64_t t24 = asi_mf_get_clock_ns(orig) + 24LL * 3600000000000LL;
    int32_t io[4], ir[4]; double so[4], sr[4]; uint32_t co = 0, cr = 0;
    double vo_blend[16] = {0}, vr_blend[16] = {0};
    CHECK(asi_mf_recall(orig, q3.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, t24, 1, 1, 2.0, 0.01, 0.1, 4, io, so, vo_blend, &co) == 0, "recall orig");
    CHECK(asi_mf_recall(rel,  q3.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, t24, 1, 1, 2.0, 0.01, 0.1, 4, ir, sr, vr_blend, &cr) == 0, "recall rel");
    CHECK(co == cr && co == 1 && io[0] == ir[0] && so[0] == sr[0], "post-reload recall+24h+failure mismatch");
    CHECK(std::memcmp(vo_blend, vr_blend, sizeof(vo_blend)) == 0, "post-reload out_v_blend mismatch");

    // Post-reload LADC Heat ODE parity
    double ho = 0.0, hr = 0.0; uint32_t ao = 0, ar = 0;
    std::vector<double> sc2 = {0.85, 0.20, -0.10, 0.05, 0.12, -0.02};
    CHECK(asi_mf_ladc_step(orig, sc2.data(), static_cast<uint32_t>(sc2.size()), ASI_MF_ROOM_PROJECT, 0.5, 0.25, 0.8, 1.0, &ho, &ao, nullptr) == 0, "ladc orig");
    CHECK(asi_mf_ladc_step(rel,  sc2.data(), static_cast<uint32_t>(sc2.size()), ASI_MF_ROOM_PROJECT, 0.5, 0.25, 0.8, 1.0, &hr, &ar, nullptr) == 0, "ladc rel");
    CHECK(ho == hr && ao == ar, "post-reload LADC heat mismatch");

    // Post-reload room-scoped failure isolation: v1 has failure in PERSONAL only, not PROJECT
    std::vector<double> v1q(16, 0.0);
    for (uint32_t i = 0; i < 16; ++i) v1q[i] = std::sin(0.37 * 2 * (i + 1));
    double v1_n2 = 0.0; for (double x : v1q) v1_n2 += x * x;
    for (double &x : v1q) x /= std::sqrt(v1_n2);
    int32_t ipj[4], ips[4]; double spj[4], sps[4]; uint32_t cpj = 0, cps = 0;
    CHECK(asi_mf_recall(rel, v1q.data(), 1u << ASI_MF_ROOM_PROJECT,  0x7u, t24, 1, 1, 2.0, 0.01, 0.1, 4, ipj, spj, nullptr, &cpj) == 0, "recall proj");
    CHECK(asi_mf_recall(rel, v1q.data(), 1u << ASI_MF_ROOM_PERSONAL, 0x7u, t24, 1, 1, 2.0, 0.01, 0.1, 4, ips, sps, nullptr, &cps) == 0, "recall pers");
    CHECK(cpj == 1 && cps == 1 && ipj[0] != 1 && ips[0] == 1, "post-reload room failure/isolation mismatch");
    asi_mf_bank_sha256(orig, sha_orig);
    asi_mf_bank_sha256(rel, sha_rel);
    CHECK(std::memcmp(sha_orig, sha_rel, 32) == 0, "post-op SHA diverged between orig and reloaded!");
    std::cout << "[PASS 1/4] Full-state ASIMF002 bitwise & post-reload behavioral equivalence verified\n";

    /* 2. Legacy v1 Backward Compatibility */
    {
        std::string v1_path = std::string(kTmpDir) + "/legacy_v1.asi";
        CHECK(asi_mf_pack_asi_v1_compat(orig, v1_path.c_str()) == 0, "pack v1 compat");
        AsiMfContext *v1c = nullptr;
        CHECK(asi_mf_load_asi_v2(v1_path.c_str(), &v1c, err, sizeof(err)) == 0 && v1c != nullptr, err);
        CHECK(asi_mf_audit_integrity(v1c, 0, sha_rel, &bad) == 0 && bad == 0, "v1 audit");
        asi_mf_destroy(v1c);

        auto bytes = read_file_bytes(v1_path);
        bytes[8192 + 128] ^= 0x55;
        std::string v1_bad = std::string(kTmpDir) + "/legacy_v1_bad.asi";
        write_file_bytes(v1_bad, bytes);
        CHECK(asi_mf_load_asi_v2(v1_bad.c_str(), &v1c, err, sizeof(err)) != 0, "tampered v1 must fail");
    }
    std::cout << "[PASS 2/4] Legacy ASIMF001 v1 backward compatibility + tamper rejection verified\n";

    /* 3. Corruption, Truncation, & Missing-Section Fail-Closed Tests */
    {
        auto base_bytes = read_file_bytes(v2_path);
        AsiMfContext *tmpc = nullptr;

        // Truncated header, section table, and 0x03 payload
        for (size_t tsz : {size_t(32), size_t(100), size_t(8192 + 64)}) {
            auto tb = base_bytes; tb.resize(tsz);
            std::string tp = std::string(kTmpDir) + "/trunc_" + std::to_string(tsz) + ".asi";
            write_file_bytes(tp, tb);
            CHECK(asi_mf_load_asi_v2(tp.c_str(), &tmpc, err, sizeof(err)) != 0, "truncated file must fail");
        }

        // Locate Section 0x03 offset
        AsiMfV2Header vh; std::memcpy(&vh, base_bytes.data(), sizeof(vh));
        const auto *secs = reinterpret_cast<const AsiMfV2SectionEntry *>(base_bytes.data() + vh.section_table_offset);
        uint64_t off03 = 0;
        for (uint32_t i = 0; i < vh.n_sections; ++i) if (secs[i].type == ASI_MF_SEC_MEMORY_FABRIC) off03 = secs[i].offset;
        CHECK(off03 > 0, "find 0x03");

        // Flip 1 byte inside EVERY one of the 9 sub-sections (leaving outer CRC updated? No, test raw flip -> -4!)
        const auto *subs = reinterpret_cast<const AsiMfSubSectionEntry *>(base_bytes.data() + off03 + sizeof(AsiMemoryFabricHeader));
        for (int s = 0; s < 9; ++s) {
            auto fb = base_bytes;
            size_t flip_pos = off03 + subs[s].offset + (subs[s].size > 0 ? subs[s].size / 2 : 0);
            if (subs[s].size > 0) {
                fb[flip_pos] ^= 0x01;
                std::string fp = std::string(kTmpDir) + "/flip_sub_" + std::to_string(s) + ".asi";
                write_file_bytes(fp, fb);
                CHECK(asi_mf_load_asi_v2(fp.c_str(), &tmpc, err, sizeof(err)) == -4, "sub flip must fail CRC");
            }
        }

        // Missing each required sub-section (set sub_type=99 & recompute outer CRC to specifically hit missing-sub check)
        for (int s = 0; s < 9; ++s) {
            auto mb = base_bytes;
            auto *msubs = reinterpret_cast<AsiMfSubSectionEntry *>(mb.data() + off03 + sizeof(AsiMemoryFabricHeader));
            msubs[s].sub_type = 99u;
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(mb.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) {
                if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) {
                    msecs[i].checksum = asi_crc64_ecma(mb.data() + off03, static_cast<size_t>(msecs[i].size));
                }
            }
            std::string mp = std::string(kTmpDir) + "/missing_sub_" + std::to_string(s) + ".asi";
            write_file_bytes(mp, mb);
            CHECK(asi_mf_load_asi_v2(mp.c_str(), &tmpc, err, sizeof(err)) == -5, "missing subsection must fail -5");
        }

        // Missing 0x03 section entirely
        {
            auto no03 = base_bytes;
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(no03.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) msecs[i].type = ASI_MF_SEC_METADATA;
            std::string np = std::string(kTmpDir) + "/no03.asi";
            write_file_bytes(np, no03);
            CHECK(asi_mf_load_asi_v2(np.c_str(), &tmpc, err, sizeof(err)) == -5, "missing 0x03 must fail -5");
        }

        // Invalid format_version = 99
        {
            auto bv = base_bytes;
            auto *mhdr = reinterpret_cast<AsiMemoryFabricHeader *>(bv.data() + off03);
            mhdr->format_version = 99u;
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(bv.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) {
                if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) {
                    msecs[i].checksum = asi_crc64_ecma(bv.data() + off03, static_cast<size_t>(msecs[i].size));
                }
            }
            std::string bp = std::string(kTmpDir) + "/badver.asi";
            write_file_bytes(bp, bv);
            CHECK(asi_mf_load_asi_v2(bp.c_str(), &tmpc, err, sizeof(err)) == -5, "bad format_version must fail -5");
        }

        // Legacy bytecode 0x05 injection
        {
            std::string bc_p = std::string(kTmpDir) + "/bc05.asi";
            CHECK(asi_mf_pack_asi_v2(orig, bc_p.c_str(), 1) == 0, "pack bc05");
            CHECK(asi_mf_load_asi_v2(bc_p.c_str(), &tmpc, err, sizeof(err)) == -3, "0x05 must fail -3");
        }

        // Defect #1 regression: crafted ella_k_dim mismatch (with valid outer CRC) must fail -5
        {
            auto ed = base_bytes;
            auto *mhdr = reinterpret_cast<AsiMemoryFabricHeader *>(ed.data() + off03);
            mhdr->ella_k_dim = 32u; /* d_k is 16, so expected ella_k_dim is 16 */
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(ed.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) {
                if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) {
                    msecs[i].checksum = asi_crc64_ecma(ed.data() + off03, static_cast<size_t>(msecs[i].size));
                }
            }
            std::string ep = std::string(kTmpDir) + "/bad_ella_kd.asi";
            write_file_bytes(ep, ed);
            CHECK(asi_mf_load_asi_v2(ep.c_str(), &tmpc, err, sizeof(err)) == -5, "bad ella_k_dim must fail -5");
        }

        // Defect #2 regression: crafted out-of-range slot_room[0]=99 (valid sub+outer CRC) must fail -5
        {
            auto rb = base_bytes;
            auto *rsubs = reinterpret_cast<AsiMfSubSectionEntry *>(rb.data() + off03 + sizeof(AsiMemoryFabricHeader));
            uint64_t meta_off = 0, meta_sz = 0;
            for (int s = 0; s < 9; ++s) {
                if (rsubs[s].sub_type == ASI_MF_SUB_SLOT_META) { meta_off = rsubs[s].offset; meta_sz = rsubs[s].size; }
            }
            // slot_flags is n*4 bytes, followed by slot_room[0]
            uint32_t bad_room = 99u;
            std::memcpy(rb.data() + off03 + meta_off + 4u * 4u, &bad_room, 4u);
            for (int s = 0; s < 9; ++s) {
                if (rsubs[s].sub_type == ASI_MF_SUB_SLOT_META) {
                    rsubs[s].checksum = asi_crc64_ecma(rb.data() + off03 + meta_off, static_cast<size_t>(meta_sz));
                }
            }
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(rb.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) {
                if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) {
                    msecs[i].checksum = asi_crc64_ecma(rb.data() + off03, static_cast<size_t>(msecs[i].size));
                }
            }
            std::string rp = std::string(kTmpDir) + "/bad_room.asi";
            write_file_bytes(rp, rb);
            CHECK(asi_mf_load_asi_v2(rp.c_str(), &tmpc, err, sizeof(err)) == -5, "out-of-range slot_room must fail -5");
        }

        // Defect #2 regression: crafted non-monotonic csr_row_ptr (valid sub+outer CRC) must fail -5
        {
            auto cb = base_bytes;
            auto *csubs = reinterpret_cast<AsiMfSubSectionEntry *>(cb.data() + off03 + sizeof(AsiMemoryFabricHeader));
            uint64_t csr_off = 0, csr_sz = 0;
            for (int s = 0; s < 9; ++s) {
                if (csubs[s].sub_type == ASI_MF_SUB_CSR_GRAPH) { csr_off = csubs[s].offset; csr_sz = csubs[s].size; }
            }
            int32_t bad_rp0 = 5;
            std::memcpy(cb.data() + off03 + csr_off, &bad_rp0, 4u);
            for (int s = 0; s < 9; ++s) {
                if (csubs[s].sub_type == ASI_MF_SUB_CSR_GRAPH) {
                    csubs[s].checksum = asi_crc64_ecma(cb.data() + off03 + csr_off, static_cast<size_t>(csr_sz));
                }
            }
            auto *msecs = reinterpret_cast<AsiMfV2SectionEntry *>(cb.data() + vh.section_table_offset);
            for (uint32_t i = 0; i < vh.n_sections; ++i) {
                if (msecs[i].type == ASI_MF_SEC_MEMORY_FABRIC) {
                    msecs[i].checksum = asi_crc64_ecma(cb.data() + off03, static_cast<size_t>(msecs[i].size));
                }
            }
            std::string cp = std::string(kTmpDir) + "/bad_csr.asi";
            write_file_bytes(cp, cb);
            CHECK(asi_mf_load_asi_v2(cp.c_str(), &tmpc, err, sizeof(err)) == -5, "corrupt csr_row_ptr must fail -5");
        }
    }
    std::cout << "[PASS 3/4] Truncation, 9-subsection bit-flip/missing, bad-version, 0x05 & defect regressions verified\n";

    /* 4. Unified Single-File .asi Tail-Attach + In-Place Update + liblila_asi.so Co-Load + Sidecar Binding */
    {
        std::string uni = std::string(kTmpDir) + "/unified_qwen35.asi";
        CHECK(asi_mf_pack_tail_into_unified_asi(kModelA, orig, uni.c_str(), err, sizeof(err)) == 0, err);

        uint8_t uni_wsha[32];
        CHECK(asi_mf_compute_model_weights_sha256(uni.c_str(), uni_wsha, err, sizeof(err)) == 0, err);
        CHECK(std::memcmp(uni_wsha, model_wsha, 32) == 0, "0x02 WEIGHTS SHA changed in unified.asi!");

        // Open with Lila ASI runtime and verify Section 0x03 is visible inside unified.asi
        LilaAsiModel *lm = lila_asi_open(uni.c_str(), err, sizeof(err));
        CHECK(lm != nullptr, err);
        const void *sec_ptr = nullptr; size_t sec_sz = 0;
        CHECK(lila_asi_get_section(lm, ASI_SEC_MEMORY_FABRIC, &sec_ptr, &sec_sz) == 0 && sec_ptr != nullptr && sec_sz > 128, "lila_asi_get_section 0x03 failed");
        lila_asi_close(lm);

        // Load Memory Fabric directly from unified_qwen35.asi
        AsiMfContext *u_ctx = nullptr;
        CHECK(asi_mf_load_asi_v2(uni.c_str(), &u_ctx, err, sizeof(err)) == 0 && u_ctx != nullptr, err);
        uint8_t u_sha[32]; asi_mf_bank_sha256(u_ctx, u_sha);
        CHECK(std::memcmp(u_sha, sha_orig, 32) == 0, "unified load SHA mismatch");

        // Commit 1 more slot and perform IN-PLACE tail-only update (zero 475 MB weights rewrite!)
        std::vector<double> v4(16, 0.25); uint8_t ssha[32];
        int32_t s4 = asi_mf_commit_slot(u_ctx, v4.data(), v4.data(), ASI_MF_ROOM_TASK, ASI_MF_SCOPE_TASK, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, asi_mf_get_clock_ns(u_ctx), 0, INT64_MAX / 2, -1, UINT64_MAX, ssha);
        CHECK(s4 == 4, "commit s4");
        asi_mf_bank_sha256(u_ctx, u_sha);

        double t0 = now_ms();
        CHECK(asi_mf_pack_tail_into_unified_asi(uni.c_str(), u_ctx, uni.c_str(), err, sizeof(err)) == 0, err);
        double tail_ms = now_ms() - t0;
        std::cout << "[BENCH_TAIL] durable_in_place_tail_ms=" << tail_ms << "\n";
        CHECK(tail_ms < 500.0, "durable live in-place tail rewrite exceeded 500 ms target!");
        asi_mf_destroy(u_ctx);

        CHECK(asi_mf_compute_model_weights_sha256(uni.c_str(), uni_wsha, err, sizeof(err)) == 0, err);
        CHECK(std::memcmp(uni_wsha, model_wsha, 32) == 0, "0x02 WEIGHTS SHA changed after in-place tail update!");

        AsiMfContext *u_rel = nullptr;
        CHECK(asi_mf_load_asi_v2(uni.c_str(), &u_rel, err, sizeof(err)) == 0 && u_rel != nullptr, err);
        uint8_t u_rel_sha[32]; asi_mf_bank_sha256(u_rel, u_rel_sha);
        CHECK(std::memcmp(u_rel_sha, u_sha, 32) == 0, "in-place tail reload SHA mismatch");

        // Sidecar binding check: Model A passes, Model B fails closed!
        CHECK(asi_mf_verify_sidecar_binding(u_rel, kModelA, err, sizeof(err)) == 0, err);
        CHECK(asi_mf_verify_sidecar_binding(u_rel, kModelB, err, sizeof(err)) == -4, "wrong model binding must fail -4");
        asi_mf_destroy(u_rel);

        // Cached in-place tail rewrite must still reject a wrong base_weights_sha256 context (-4)
        {
            AsiMfContext *bad_c = asi_mf_create(8, 16, 16, 8, 64);
            uint8_t wrong_sha[32];
            std::memset(wrong_sha, 0xA5, sizeof(wrong_sha));
            asi_mf_set_base_weights_sha256(bad_c, wrong_sha);
            CHECK(asi_mf_pack_tail_into_unified_asi(uni.c_str(), bad_c, uni.c_str(), err, sizeof(err)) == -4, "cached in-place tail rewrite must reject wrong base_weights_sha256 with -4");
            asi_mf_destroy(bad_c);
        }

        // Audit item 4: Verify ALL non-0x03 sections in unified_qwen35.asi match kModelA byte-for-byte
        // across grow -> shrink -> grow repeated in-place updates!
        auto hash_sections = [](const char *path) {
            struct SecHash { uint32_t type; uint64_t off, sz, crc; uint8_t sha[32]; };
            std::vector<SecHash> out;
            FILE *fp = fopen(path, "rb");
            if (!fp) return out;
            AsiMfV2Header h;
            if (fread(&h, 1, sizeof(h), fp) != sizeof(h)) { fclose(fp); return out; }
            std::vector<AsiMfV2SectionEntry> secs(h.n_sections);
            fseek(fp, static_cast<long>(h.section_table_offset), SEEK_SET);
            if (fread(secs.data(), sizeof(AsiMfV2SectionEntry), h.n_sections, fp) != h.n_sections) { fclose(fp); return out; }
            std::vector<uint8_t> buf(1u << 20);
            for (const auto &s : secs) {
                if (s.type == ASI_MF_SEC_MEMORY_FABRIC) continue;
                SecHash sh{s.type, s.offset, s.size, s.checksum, {0}};
                AsiSha256Ctx sc; asi_sha256_init(&sc);
                fseek(fp, static_cast<long>(s.offset), SEEK_SET);
                uint64_t rem = s.size;
                while (rem > 0) {
                    size_t w = (rem > buf.size()) ? buf.size() : static_cast<size_t>(rem);
                    size_t g = fread(buf.data(), 1, w, fp);
                    if (g == 0) break;
                    asi_sha256_update(&sc, buf.data(), g);
                    rem -= g;
                }
                asi_sha256_final(&sc, sh.sha);
                out.push_back(sh);
            }
            fclose(fp);
            return out;
        };
        auto base_secs = hash_sections(kModelA);
        CHECK(base_secs.size() >= 5, "expected >=5 base sections in ModelA");
        auto check_secs_preserved = [&](const char *path) {
            auto cur = hash_sections(path);
            if (cur.size() != base_secs.size()) return false;
            for (size_t i = 0; i < cur.size(); ++i) {
                if (cur[i].type != base_secs[i].type || cur[i].off != base_secs[i].off ||
                    cur[i].sz != base_secs[i].sz || cur[i].crc != base_secs[i].crc ||
                    std::memcmp(cur[i].sha, base_secs[i].sha, 32) != 0) return false;
            }
            return true;
        };
        CHECK(check_secs_preserved(uni.c_str()), "non-0x03 sections altered after grow!");

        // Shrink to 2-slot context in-place
        AsiMfContext *small_c = asi_mf_create(16, 16, 16, 8, 64);
        asi_mf_set_base_weights_sha256(small_c, model_wsha);
        std::vector<double> vs(16, 0.1);
        CHECK(asi_mf_commit_slot(small_c, vs.data(), vs.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, 1000, 0, INT64_MAX/2, -1, UINT64_MAX, ssha) == 0, "small commit0");
        CHECK(asi_mf_commit_slot(small_c, vs.data(), vs.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, 1000, 0, INT64_MAX/2, -1, UINT64_MAX, ssha) == 1, "small commit1");
        uint8_t small_sha[32]; asi_mf_bank_sha256(small_c, small_sha);
        CHECK(asi_mf_pack_tail_into_unified_asi(uni.c_str(), small_c, uni.c_str(), err, sizeof(err)) == 0, err);
        asi_mf_destroy(small_c);
        CHECK(check_secs_preserved(uni.c_str()), "non-0x03 sections altered after shrink!");
        AsiMfContext *s_rel = nullptr;
        CHECK(asi_mf_load_asi_v2(uni.c_str(), &s_rel, err, sizeof(err)) == 0, err);
        uint8_t s_rel_sha[32]; asi_mf_bank_sha256(s_rel, s_rel_sha);
        CHECK(std::memcmp(s_rel_sha, small_sha, 32) == 0, "shrink reload sha mismatch");
        asi_mf_destroy(s_rel);

        // Grow again to 8-slot context in-place
        AsiMfContext *grow_c = asi_mf_create(32, 16, 16, 8, 64);
        asi_mf_set_base_weights_sha256(grow_c, model_wsha);
        for (int k = 0; k < 8; ++k) {
            CHECK(asi_mf_commit_slot(grow_c, vs.data(), vs.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, 2000 + k, 0, INT64_MAX/2, -1, UINT64_MAX, ssha) == k, "grow commit");
        }
        uint8_t grow_sha[32]; asi_mf_bank_sha256(grow_c, grow_sha);
        CHECK(asi_mf_pack_tail_into_unified_asi(uni.c_str(), grow_c, uni.c_str(), err, sizeof(err)) == 0, err);
        CHECK(asi_mf_pack_tail_into_unified_asi_ex(uni.c_str(), grow_c, uni.c_str(), 1, err, sizeof(err)) == 0, err);
        asi_mf_destroy(grow_c);
        CHECK(check_secs_preserved(uni.c_str()), "non-0x03 sections altered after re-grow!");
        LilaAsiModel *lm2 = lila_asi_open(uni.c_str(), err, sizeof(err));
        CHECK(lm2 != nullptr, err);
        lila_asi_close(lm2);

        std::cout << "[PASS 4/4] Unified .asi tail-attach + grow/shrink/grow (" << tail_ms << " ms, " << base_secs.size() << " base sections preserved) + sidecar binding verified\n";
    }

    // Audit item 6: Measure realistic d_k=1024 recall latency (1k & 10k slots, 5-run median)
    {
        auto bench_dk = [](uint32_t dk, uint32_t n_slots) {
            AsiMfContext *bc = asi_mf_create(n_slots + 16, dk, dk, 8, 64);
            std::vector<double> kv(dk, 0.0), qv(dk, 0.0);
            uint8_t ssha[32];
            for (uint32_t i = 0; i < n_slots; ++i) {
                for (uint32_t j = 0; j < dk; ++j) kv[j] = std::sin(0.013 * (i + 1) + 0.07 * (j + 1));
                asi_mf_commit_slot_deferred(bc, kv.data(), kv.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, 1000, 0, INT64_MAX/2, -1, UINT64_MAX, ssha);
            }
            asi_mf_finalize_batch(bc, n_slots, static_cast<int32_t>(n_slots - 1), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);
            for (uint32_t j = 0; j < dk; ++j) qv[j] = std::sin(0.013 * (n_slots / 2 + 1) + 0.07 * (j + 1));
            int32_t idx[5]; double sc[5]; uint32_t cnt = 0;
            std::vector<double> vb(dk, 0.0);
            asi_mf_recall(bc, qv.data(), 1u << ASI_MF_ROOM_PROJECT, 0, 0, 1, 1, 2.0, 0.01, 0.1, 5, idx, sc, vb.data(), &cnt); // warmup
            std::vector<double> times;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms();
                asi_mf_recall(bc, qv.data(), 1u << ASI_MF_ROOM_PROJECT, 0, 0, 1, 1, 2.0, 0.01, 0.1, 5, idx, sc, vb.data(), &cnt);
                times.push_back(now_ms() - t0);
            }
            std::sort(times.begin(), times.end());
            asi_mf_destroy(bc);
            return times[2];
        };
        double ms_16_100k = bench_dk(16, 100000);
        double ms_1024_1k = bench_dk(1024, 1000);
        double ms_1024_10k = bench_dk(1024, 10000);
        std::cout << "[BENCH_SCALING] median_recall_ms: dk=16/100k=" << ms_16_100k
                  << " dk=1024/1k=" << ms_1024_1k
                  << " dk=1024/10k=" << ms_1024_10k << "\n";
    }

    /* 5. Compact q4_0 ASIMF002 round-trip + O_DIRECT cold-bank lifecycle */
    {
        std::string q4_asi = std::string(kTmpDir) + "/q4_compact.asi";
        std::string fp_asi = std::string(kTmpDir) + "/fp64_ref.asi";
        AsiMfContext *q4c = asi_mf_create_quantized(32, 1024, 10240, 8, 64, ASI_MF_Q4_0, 8);
        AsiMfContext *fpc = asi_mf_create(32, 1024, 10240, 8, 64);
        CHECK(q4c && fpc, "create q4/fp64");
        std::vector<double> kv(1024), vv(10240);
        uint8_t ssha[32];
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 1024; ++j)
                kv[j] = std::sin(0.03 * (i + 1) + 0.11 * (j + 1));
            for (int j = 0; j < 10240; ++j)
                vv[j] = std::cos(0.02 * (i + 1) + 0.07 * (j + 1));
            CHECK(asi_mf_commit_slot(q4c, kv.data(), vv.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                     ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0,
                                     1000 + i, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha) == i, "q4 commit");
            CHECK(asi_mf_commit_slot(fpc, kv.data(), vv.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                     ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0,
                                     1000 + i, 0, INT64_MAX / 2, -1, UINT64_MAX, ssha) == i, "fp commit");
        }
        uint8_t q4_sha[32];
        asi_mf_bank_sha256(q4c, q4_sha);
        CHECK(asi_mf_pack_asi_v2(q4c, q4_asi.c_str(), 0) == 0, "pack q4_0 ASIMF002");
        CHECK(asi_mf_pack_asi_v2(fpc, fp_asi.c_str(), 0) == 0, "pack fp64 ASIMF002");
        CHECK(fs::file_size(q4_asi) < fs::file_size(fp_asi) / 4, "q4_0 ASIMF002 must be >4x smaller than fp64");

        AsiMfContext *q4_rel = nullptr;
        CHECK(asi_mf_load_asi_v2(q4_asi.c_str(), &q4_rel, err, sizeof(err)) == 0 && q4_rel, err);
        uint8_t q4_rel_sha[32];
        asi_mf_bank_sha256(q4_rel, q4_rel_sha);
        CHECK(std::memcmp(q4_sha, q4_rel_sha, 32) == 0, "q4_0 reload bank_sha256 mismatch");
        int32_t idx[3]; double sc[3]; uint32_t cnt = 0; std::vector<double> vb(10240);
        for (int j = 0; j < 1024; ++j) kv[j] = std::sin(0.03 * 6 + 0.11 * (j + 1));
        CHECK(asi_mf_recall(q4_rel, kv.data(), 1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT,
                            2000, 1, 1, 0.0, 0.01, 0.1, 3, idx, sc, vb.data(), &cnt) == 0 && cnt == 3 && idx[0] == 5,
              "q4_0 reload recall mismatch");
        asi_mf_destroy(q4c); asi_mf_destroy(fpc); asi_mf_destroy(q4_rel);
        std::remove(q4_asi.c_str()); std::remove(fp_asi.c_str());

        /* Cold O_DIRECT bank lifecycle: room isolation + bitemporal window + cold_open reload */
        std::string cold_bin = std::string(kTmpDir) + "/test_cold_bank.bin";
        std::remove(cold_bin.c_str());
        AsiMfContext *cc = asi_mf_create_cold(32, 1024, 1024, 8, 64, ASI_MF_Q4_0, 8, cold_bin.c_str(), 1, err, sizeof(err));
        CHECK(cc != nullptr, err);
        std::vector<double> cv(1024);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 1024; ++j) {
                kv[j] = std::sin(0.05 * (i + 1) + 0.09 * (j + 1));
                cv[j] = std::cos(0.04 * (i + 1) + 0.03 * (j + 1));
            }
            uint32_t room = (i == 15) ? ASI_MF_ROOM_PERSONAL : ASI_MF_ROOM_PROJECT;
            int64_t v_until = (i == 14) ? 1500 : INT64_MAX;
            CHECK(asi_mf_commit_slot(cc, kv.data(), cv.data(), room, ASI_MF_SCOPE_AGENT,
                                     ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0,
                                     1000, 0, v_until, -1, UINT64_MAX, ssha) == i, "cold commit");
        }
        CHECK(asi_mf_cold_sync(cc, err, sizeof(err)) == 0, err);
        for (int j = 0; j < 1024; ++j) kv[j] = std::sin(0.05 * 16 + 0.09 * (j + 1)); /* matches slot 15 in PERSONAL */
        CHECK(asi_mf_recall(cc, kv.data(), 1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT,
                            2000, 1, 1, 0.0, 0.01, 0.1, 3, idx, sc, vb.data(), &cnt) == 0 && cnt == 3, "cold recall");
        for (uint32_t c = 0; c < cnt; ++c) CHECK(idx[c] != 15, "cold room isolation leaked PERSONAL slot!");
        for (int j = 0; j < 1024; ++j) kv[j] = std::sin(0.05 * 15 + 0.09 * (j + 1)); /* matches slot 14 expired at t=1500 */
        CHECK(asi_mf_recall(cc, kv.data(), 1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT,
                            2000, 1, 1, 0.0, 0.01, 0.1, 3, idx, sc, vb.data(), &cnt) == 0, "cold bitemporal recall");
        for (uint32_t c = 0; c < cnt; ++c) CHECK(idx[c] != 14, "cold bitemporal expired slot leaked!");
        asi_mf_destroy(cc);

        AsiMfContext *cc_rel = nullptr;
        CHECK(asi_mf_cold_open(cold_bin.c_str(), 8, 1, &cc_rel, err, sizeof(err)) == 0 && cc_rel, err);
        for (int j = 0; j < 1024; ++j) kv[j] = std::sin(0.05 * 4 + 0.09 * (j + 1));
        CHECK(asi_mf_recall(cc_rel, kv.data(), 1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT,
                            2000, 1, 1, 0.0, 0.01, 0.1, 3, idx, sc, vb.data(), &cnt) == 0 && cnt == 3 && idx[0] == 3,
              "cold_open reload top-1 mismatch");
        asi_mf_destroy(cc_rel);
        std::remove(cold_bin.c_str());
        std::cout << "[PASS 5/5] Compact q4_0 ASIMF002 round-trip + O_DIRECT cold bank (room + bitemporal + reload) verified\n";
    }

    asi_mf_destroy(orig);
    asi_mf_destroy(rel);
    std::cout << "PHASE_A_PERSISTENCE_ALL_PASS\n";
    return 0;
}
