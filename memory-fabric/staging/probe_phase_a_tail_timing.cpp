#include "memory_fabric_core.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static double median3(double a, double b, double c) {
    double v[3] = {a, b, c};
    std::sort(v, v + 3);
    return v[1];
}

int main() {
    const char *kBaseModel = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
    const char *kProbeUni  = "/tmp/ember-mf-phase-a/probe_unified_qwen35.asi";
    const char *kTailOnly  = "/tmp/ember-mf-phase-a/probe_tail_only.asi";

    char err[512] = {0};
    uint8_t base_wsha[32] = {0};

    // Warmup page cache + get base_wsha
    if (asi_mf_compute_model_weights_sha256(kBaseModel, base_wsha, err, sizeof(err)) != 0) {
        std::cerr << "compute_model_weights_sha256(base) failed: " << err << "\n";
        return 1;
    }

    // 8-slot context (d_k=16, d_v=16) matching test_phase_a_persistence
    AsiMfContext *ctx = asi_mf_create(32, 16, 16, 8, 64);
    asi_mf_set_base_weights_sha256(ctx, base_wsha);
    std::vector<double> k(16, 0.25), v(16, 0.5);
    uint8_t ssha[32] = {0};
    for (int i = 0; i < 8; ++i) {
        k[0] = 0.1 * (i + 1);
        asi_mf_commit_slot(ctx, k.data(), v.data(),
                           ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                           ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                           1.0, 0.9, 0.01, 1000 + i, 0, INT64_MAX / 2,
                           -1, UINT64_MAX, ssha);
    }

    // (a) Initial base .asi copy + 0x02 SHA-256 hash + 0x03 tail attach
    std::remove(kProbeUni);
    double t0 = now_ms();
    if (asi_mf_pack_tail_into_unified_asi(kBaseModel, ctx, kProbeUni, err, sizeof(err)) != 0) {
        std::cerr << "initial pack_tail failed: " << err << "\n";
        asi_mf_destroy(ctx);
        return 1;
    }
    double init_attach_ms = now_ms() - t0;

    // Interleaved (c) standalone 0x02 SHA-256 and (b) in-place pack_tail (3 pairs)
    double sha_runs[3] = {0}, inplace_runs[3] = {0};
    uint8_t wsha[32] = {0};
    for (int r = 0; r < 3; ++r) {
        double ts = now_ms();
        if (asi_mf_compute_model_weights_sha256(kProbeUni, wsha, err, sizeof(err)) != 0) {
            std::cerr << "compute_model_weights_sha256 failed: " << err << "\n";
            asi_mf_destroy(ctx);
            return 1;
        }
        sha_runs[r] = now_ms() - ts;

        ts = now_ms();
        if (asi_mf_pack_tail_into_unified_asi(kProbeUni, ctx, kProbeUni, err, sizeof(err)) != 0) {
            std::cerr << "in-place pack_tail failed: " << err << "\n";
            asi_mf_destroy(ctx);
            return 1;
        }
        inplace_runs[r] = now_ms() - ts;
    }

    // Direct 0x03-only pack timing (build_mf_v2_section_payload + fwrite without 0x02 SHA-256)
    double tail_only_d16[3] = {0};
    for (int r = 0; r < 3; ++r) {
        double ts = now_ms();
        asi_mf_pack_asi_v2(ctx, kTailOnly, 0);
        tail_only_d16[r] = now_ms() - ts;
    }

    // Phase-B sized context (d_k=1024, d_v=10240, 8 slots -> ~788 KB 0x03 tail)
    AsiMfContext *ctx_pb = asi_mf_create(16, 1024, 10240, 8, 64);
    asi_mf_set_base_weights_sha256(ctx_pb, base_wsha);
    std::vector<double> kb(1024, 0.1), vb(10240, 0.2);
    for (int i = 0; i < 8; ++i) {
        kb[0] = 0.1 * (i + 1);
        asi_mf_commit_slot(ctx_pb, kb.data(), vb.data(),
                           ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                           ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                           1.0, 0.9, 0.01, 2000 + i, 0, INT64_MAX / 2,
                           -1, UINT64_MAX, ssha);
    }
    double tail_only_pb[3] = {0};
    for (int r = 0; r < 3; ++r) {
        double ts = now_ms();
        asi_mf_pack_asi_v2(ctx_pb, kTailOnly, 0);
        tail_only_pb[r] = now_ms() - ts;
    }
    double ts_pb = now_ms();
    asi_mf_pack_tail_into_unified_asi(kProbeUni, ctx_pb, kProbeUni, err, sizeof(err));
    double inplace_pb_ms = now_ms() - ts_pb;

    std::remove(kProbeUni);
    std::remove(kTailOnly);
    asi_mf_destroy(ctx_pb);
    asi_mf_destroy(ctx);

    std::cout << "PROBE_PHASE_A_TAIL_TIMING\n";
    std::cout << "a_initial_copy_hash_attach_ms=" << init_attach_ms << "\n";
    std::cout << "b_inplace_pack_tail_runs_ms=[" << inplace_runs[0] << ", " << inplace_runs[1] << ", " << inplace_runs[2] << "] median=" << median3(inplace_runs[0], inplace_runs[1], inplace_runs[2]) << "\n";
    std::cout << "c_standalone_0x02_sha256_runs_ms=[" << sha_runs[0] << ", " << sha_runs[1] << ", " << sha_runs[2] << "] median=" << median3(sha_runs[0], sha_runs[1], sha_runs[2]) << "\n";
    std::cout << "d_tail_only_0x03_write_d16_runs_ms=[" << tail_only_d16[0] << ", " << tail_only_d16[1] << ", " << tail_only_d16[2] << "] median=" << median3(tail_only_d16[0], tail_only_d16[1], tail_only_d16[2]) << "\n";
    std::cout << "d_tail_only_0x03_write_phase_b_runs_ms=[" << tail_only_pb[0] << ", " << tail_only_pb[1] << ", " << tail_only_pb[2] << "] median=" << median3(tail_only_pb[0], tail_only_pb[1], tail_only_pb[2]) << "\n";
    std::cout << "b_inplace_pack_tail_phase_b_ms=" << inplace_pb_ms << "\n";
    return 0;
}
