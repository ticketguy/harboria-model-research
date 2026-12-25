/* Phase B Native Neural Memory Readout Benchmark (NB-01 .. NB-10)
 *
 * Strictly zero text-RAG in native neural readout paths:
 *  - AsiMfContext stores ONLY d_k=1024 Layer-22 keys and d_v=M*r compressed Layer-L* neural traces.
 *  - No text strings or token IDs are stored in Memory Fabric or looked up during recall/generation.
 *  - Readout enters Qwen3.5-0.8B directly via lila_asi_eval_embd (Layer-0 residual stream).
 */

#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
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
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace fs = std::filesystem;

static const char *kModelPath   = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kTmpDir      = "/tmp/ember-mf-phase-b";
static const char *kOutJsonPath = "/home/ticket/workspaces/memory-fabric/staging/PHASE_B_NEURAL_READOUT_RESULTS.json";

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static std::string json_esc(const std::string &s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                else out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool contains_ci(const std::string &hay, const std::string &needle) {
    return to_lower_str(hay).find(to_lower_str(needle)) != std::string::npos;
}

static void l2_norm(std::vector<double> &v) {
    double n2 = 0.0; for (double x : v) n2 += x * x;
    double inv = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
    for (double &x : v) x *= inv;
}

static std::vector<double> center_norm(const std::vector<double> &raw, const std::vector<double> &mu) {
    std::vector<double> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i] - mu[i];
    l2_norm(out);
    return out;
}

static double kl_div_logits(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
    // KL(P || Q) where P = softmax(p_logits), Q = softmax(q_logits)
    size_t V = p_logits.size();
    float mp = *std::max_element(p_logits.begin(), p_logits.end());
    float mq = *std::max_element(q_logits.begin(), q_logits.end());
    double zp = 0.0, zq = 0.0;
    for (size_t i = 0; i < V; ++i) {
        zp += std::exp(static_cast<double>(p_logits[i] - mp));
        zq += std::exp(static_cast<double>(q_logits[i] - mq));
    }
    double lzp = std::log(zp) + mp;
    double lzq = std::log(zq) + mq;
    double kl = 0.0;
    for (size_t i = 0; i < V; ++i) {
        double lp = static_cast<double>(p_logits[i]) - lzp;
        double lq = static_cast<double>(q_logits[i]) - lzq;
        double p = std::exp(lp);
        if (p > 1e-12) kl += p * (lp - lq);
    }
    return kl;
}

static double log_prob_of_token(const std::vector<float> &logits, int32_t tok_id) {
    if (tok_id < 0 || static_cast<size_t>(tok_id) >= logits.size()) return -100.0;
    float m = *std::max_element(logits.begin(), logits.end());
    double z = 0.0;
    for (float v : logits) z += std::exp(static_cast<double>(v - m));
    return static_cast<double>(logits[tok_id]) - (std::log(z) + m);
}

static double entropy_of_logits(const std::vector<float> &logits) {
    float m = *std::max_element(logits.begin(), logits.end());
    double z = 0.0;
    for (float v : logits) z += std::exp(static_cast<double>(v - m));
    double lz = std::log(z) + m;
    double ent = 0.0;
    for (float v : logits) {
        double lp = static_cast<double>(v) - lz;
        double p = std::exp(lp);
        if (p > 1e-12) ent -= p * lp;
    }
    return ent;
}

struct DualCapture {
    uint32_t key_layer = 22;
    int      key_role  = 2;
    uint32_t val_layer = 1;
    int      val_role  = 0;
    uint32_t dim = 1024;
    std::vector<double> key_mean;
    std::vector<float>  val_seq;
    uint32_t val_tokens = 0;
    bool got_key = false;
    bool got_val = false;
};

static void dual_calib_cb(void *user_ctx, uint32_t layer_idx, int role,
                          const float *act, uint32_t n_tokens, uint32_t dim) {
    auto *dc = static_cast<DualCapture *>(user_ctx);
    if (!dc || !act || n_tokens == 0 || dim != dc->dim) return;
    if (layer_idx == dc->key_layer && role == dc->key_role) {
        dc->key_mean.assign(dim, 0.0);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float *r = act + static_cast<size_t>(t) * dim;
            for (uint32_t j = 0; j < dim; ++j) dc->key_mean[j] += static_cast<double>(r[j]);
        }
        double inv = 1.0 / n_tokens;
        for (double &x : dc->key_mean) x *= inv;
        dc->got_key = true;
    }
    if (layer_idx == dc->val_layer && role == dc->val_role) {
        dc->val_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim);
        dc->val_tokens = n_tokens;
        dc->got_val = true;
    }
}

struct QwenEngine {
    LilaAsiModel *model = nullptr;
    LilaAsiSession *sess = nullptr;
    LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{};
    DualCapture cap{};
    std::vector<float> dummy_logits;

    bool open(const char *path, uint32_t max_ctx = 512, uint32_t threads = 4) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) { std::cerr << "open failed: " << err << "\n"; return false; }
        lila_asi_model_info(model, &cfg);
        cap.dim = cfg.hidden_size;
        dummy_logits.assign(cfg.vocab_size, 0.0f);
        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, max_ctx, threads, err, sizeof(err));
        if (!tok || !sess) { std::cerr << "tok/sess failed: " << err << "\n"; return false; }
        lila_asi_session_set_calib_hook(sess, dual_calib_cb, &cap);
        return true;
    }
    void close() {
        if (sess) { lila_asi_session_free(sess); sess = nullptr; }
        if (tok)  { lila_asi_tok_free(tok); tok = nullptr; }
        if (model){ lila_asi_close(model); model = nullptr; }
    }
    ~QwenEngine() { close(); }

    void encode_fact(const std::string &text, uint32_t val_layer, int val_role,
                     const AsiMfReadoutBridge *br, const std::vector<double> *mu,
                     std::vector<double> &out_k, std::vector<double> &out_v) {
        cap.val_layer = val_layer;
        cap.val_role  = val_role;
        cap.got_key = false;
        cap.got_val = false;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        out_k = cap.key_mean;
        l2_norm(out_k);
        if (mu) out_k = center_norm(out_k, *mu);
        if (br && !out_v.empty()) {
            asi_mf_bridge_compress_trace(br, cap.val_seq.data(), cap.val_tokens, out_v.data());
        }
    }

    struct GenResult {
        std::string text;
        std::vector<float> first_logits;
        double embd_ms = 0.0;
        double total_ms = 0.0;
    };

    GenResult generate_with_neural_mem(
        const std::string &sys_prompt,
        const std::string &user_question,
        const float *mem_embds,
        uint32_t n_mem_tokens,
        const std::string &rag_text_opt = "",
        int max_gen = 28
    ) {
        GenResult res;
        double t0 = now_ms();
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = rag_text_opt.empty()
            ? (user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
            : (rag_text_opt + "\n" + user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");

        std::vector<int32_t> p_ids(512), q_ids(512);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 512);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 512);
        std::vector<float> logits(cfg.vocab_size, 0.0f);

        uint32_t kv_pos = 0;
        lila_asi_eval_batch(sess, p_ids.data(), static_cast<uint32_t>(np), kv_pos, logits.data());
        kv_pos += static_cast<uint32_t>(np);

        if (mem_embds && n_mem_tokens > 0) {
            double te0 = now_ms();
            int rc = lila_asi_eval_embd(sess, mem_embds, n_mem_tokens, kv_pos,
                                        nullptr, nullptr, LILA_ASI_MROPE_INTERLEAVED, 0, nullptr, logits.data());
            res.embd_ms = now_ms() - te0;
            if (rc != 0) { res.text = "[eval_embd_err]"; return res; }
            kv_pos += n_mem_tokens;
        }

        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), kv_pos, logits.data());
        kv_pos += static_cast<uint32_t>(nq);
        res.first_logits = logits;

        int32_t eos_id = lila_asi_tok_eos_id(tok);
        int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42;
        std::vector<int32_t> gen_ids;
        for (int step = 0; step < max_gen && kv_pos + 1 < 512; ++step) {
            int32_t nxt = lila_asi_sample(logits.data(), cfg.vocab_size, 0.0f, 1, 1.0f, &rng);
            if (nxt < 0 || nxt == eos_id || (im_end_id >= 0 && nxt == im_end_id)) break;
            gen_ids.push_back(nxt);
            if (lila_asi_eval_token(sess, nxt, kv_pos, logits.data()) != 0) break;
            ++kv_pos;
        }
        std::string out(2048, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, gen_ids.data(), static_cast<uint32_t>(gen_ids.size()), out.data(), out.size());
        if (dlen > 0) out.resize(static_cast<size_t>(dlen)); else out.clear();
        res.text = out;
        res.total_ms = now_ms() - t0;
        return res;
    }
};

static int32_t first_token_id(LilaAsiTokenizer *tok, const std::string &s) {
    std::vector<int32_t> ids(16);
    int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 16);
    return (n > 0) ? ids[0] : -1;
}

int main() {
    std::error_code ec;
    fs::create_directories(kTmpDir, ec);

    uint8_t model_wsha_before[32] = {0};
    char err[512] = {0};
    if (asi_mf_compute_model_weights_sha256(kModelPath, model_wsha_before, err, sizeof(err)) != 0) {
        std::cerr << "weights sha err: " << err << "\n"; return 1;
    }

    QwenEngine eng;
    if (!eng.open(kModelPath, 512, 4)) return 1;

    // Load primary bridge (Layer 1, r=512) + ablation bridges
    std::string br1_path = std::string(kTmpDir) + "/bridge_L1_r512.asibrg";
    AsiMfReadoutBridge *br1 = nullptr;
    if (asi_mf_bridge_load(br1_path.c_str(), &br1, err, sizeof(err)) != 0 ||
        asi_mf_bridge_verify_model(br1, kModelPath, err, sizeof(err)) != 0) {
        std::cerr << "bridge load/verify failed: " << err << "\n"; return 1;
    }

    // Disjoint 8-sentence anchor mean mu for Layer-22 key centering
    std::vector<std::string> anchors = {
        "The weather station recorded normal pressure.",
        "Engineers inspected the hydraulic pump.",
        "Every ledger entry requires a digest.",
        "The botanical conservatory maintains ferns.",
        "Cargo vessel Meridian departed at dawn.",
        "Diagnostic telemetry showed nominal voltage.",
        "In Kyoto the ceramic museum opens at nine.",
        "Water freezes at zero degrees Celsius."
    };
    std::vector<double> mu(1024, 0.0);
    std::vector<double> dummy_v;
    for (const auto &a : anchors) {
        std::vector<double> k;
        eng.encode_fact(a, 1, 0, nullptr, nullptr, k, dummy_v);
        for (size_t j = 0; j < 1024; ++j) mu[j] += k[j];
    }
    for (double &x : mu) x /= static_cast<double>(anchors.size());

    const uint32_t M = br1->hdr.max_mem_tokens; // 20
    const uint32_t R = br1->hdr.d_slot;         // 512
    const uint32_t DV = M * R;                  // 10240
    const int64_t T0 = 1700000000000000000LL;

    AsiMfContext *ctx = asi_mf_create(64, 1024, DV, 8, 512);
    asi_mf_set_clock_ns(ctx, T0);
    asi_mf_set_base_weights_sha256(ctx, model_wsha_before);

    // Commit novel unseen facts (text exists ONLY as local temporary during write, NEVER stored in ctx or lookup!)
    auto commit_fact = [&](const std::string &fact_text, uint32_t room, uint32_t scope,
                           double conf, int32_t supersedes, int64_t v_until) -> int32_t {
        std::vector<double> k(1024), v(DV);
        eng.encode_fact(fact_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role), br1, &mu, k, v);
        uint8_t ssha[32];
        return asi_mf_commit_slot(ctx, k.data(), v.data(), room, scope, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                  1.0, conf, 0.01, T0, 0, v_until, supersedes, UINT64_MAX, ssha);
    };

    int32_t s_kestrel = commit_fact("Project Kestrel emergency override code is ZIRCON-7429.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.96, -1, INT64_MAX / 2);
    int32_t s_helios_old = commit_fact("Helios primary region is Zurich.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.90, -1, INT64_MAX / 2);
    int32_t s_helios_new = commit_fact("Helios primary region is Osaka.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.97, s_helios_old, INT64_MAX / 2);
    int32_t s_personal = commit_fact("Personal vault secret code is AMBER-9183.", ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, 0.98, -1, INT64_MAX / 2);
    int32_t s_backup = commit_fact("Nightly backup cadence is every 14 minutes.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.95, -1, INT64_MAX / 2);
    int32_t s_hop1 = commit_fact("Service Cobalt-9 routes through gateway Atlas.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.96, -1, INT64_MAX / 2);
    int32_t s_hop2 = commit_fact("Gateway Atlas listens on port 6432.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.96, -1, INT64_MAX / 2);
    int32_t s_conflict = commit_fact("Legacy mirror token is OBSIDIAN-0001.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.90, -1, INT64_MAX / 2);
    int32_t s_expired = commit_fact("Temporary maintenance window is 03:00 UTC.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.90, -1, T0 + 1000LL);
    (void)s_helios_new; (void)s_expired; (void)s_personal; (void)s_backup;

    // Mark s_conflict with CONFLICT_MODE via TR-CE (projecting out shared template subspace so differing values give energy > 0.35)
    {
        std::vector<double> ka(1024), va(DV), kb(1024), vb(DV);
        eng.encode_fact("Legacy mirror token is OBSIDIAN-0001.", br1->hdr.source_layer, 0, br1, &mu, ka, va);
        eng.encode_fact("Legacy mirror token is RUBY-9999.",     br1->hdr.source_layer, 0, br1, &mu, kb, vb);
        int32_t s_c2 = asi_mf_commit_slot(ctx, kb.data(), vb.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.01, T0, 0, INT64_MAX/2, -1, UINT64_MAX, nullptr);
        std::vector<double> u_topic(DV, 0.0);
        for (uint32_t d = 0; d < DV; ++d) u_topic[d] = 0.5 * (va[d] + vb[d]);
        double un = 0.0; for (double x : u_topic) un += x * x;
        if (un > 1e-12) { double inv = 1.0 / std::sqrt(un); for (double &x : u_topic) x *= inv; }
        double ce = asi_mf_trce_conflict(ctx, ka.data(), va.data(), kb.data(), vb.data(), nullptr, 0, u_topic.data(), 1, s_conflict, s_c2);
        uint32_t cf = 0;
        asi_mf_get_slot_epistemic(ctx, s_conflict, &cf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        std::cout << "  [TR-CE] conflict_energy=" << ce << " conflict_flag_set=" << ((cf & ASI_MF_SLOT_CONFLICT_MODE) != 0) << "\n";
        // Deprecate s_c2 so only s_conflict remains as the conflicted slot test target
        asi_mf_deprecate_slot(ctx, s_c2, UINT64_MAX);
    }

    // Set CSR graph linking s_hop1 -> s_hop2
    {
        std::vector<int32_t> rp(static_cast<size_t>(s_hop2 + 2), 0);
        // Only s_hop1 has 1 outgoing edge to s_hop2
        for (int32_t r = s_hop1 + 1; r <= static_cast<int32_t>(s_hop2 + 1); ++r) rp[r] = 1;
        int32_t ci[1] = {s_hop2};
        double vals[1] = {0.95};
        uint8_t et[1] = {1};
        asi_mf_set_csr_graph(ctx, rp.data(), ci, vals, et, static_cast<uint32_t>(s_hop2 + 1), 1);
    }

    // Commit failure memory in PROJECT room
    {
        std::vector<double> kf(1024), vf(DV);
        eng.encode_fact("Warning: do not run force-reset on Kestrel; use safe-drain instead.", br1->hdr.source_layer, 0, br1, &mu, kf, vf);
        asi_mf_commit_failure(ctx, kf.data(), vf.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 2.5);
    }

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    struct QA { std::string q; std::string ans; uint32_t room_mask; uint32_t scope_mask; };
    std::vector<QA> qas = {
        {"What is the Project Kestrel emergency override code?", "ZIRCON-7429", 1u << ASI_MF_ROOM_PROJECT, 0x7u},
        {"What is the Helios primary region?", "Osaka", 1u << ASI_MF_ROOM_PROJECT, 0x7u},
        {"What is the personal vault secret code?", "AMBER-9183", 1u << ASI_MF_ROOM_PERSONAL, 1u << ASI_MF_SCOPE_LILACORE},
        {"How often is the nightly backup cadence?", "14", 1u << ASI_MF_ROOM_PROJECT, 0x7u},
        {"What port does Gateway Atlas listen on?", "6432", 1u << ASI_MF_ROOM_PROJECT, 0x7u}
    };

    // NB-01: No-Memory Baseline (R0)
    int r0_pass = 0;
    std::vector<QwenEngine::GenResult> r0_res(qas.size());
    for (size_t i = 0; i < qas.size(); ++i) {
        r0_res[i] = eng.generate_with_neural_mem(sys_prompt, qas[i].q, nullptr, 0);
        if (contains_ci(r0_res[i].text, qas[i].ans)) r0_pass++;
    }
    std::cout << "[NB-01] R0 No-Memory Baseline: " << r0_pass << "/" << qas.size() << "\n";

    // NB-02: Naive Equal-Dim Raw Layer-22 1-vec (R1) & Bridged Layer-22 1-vec (R2)
    int r1_pass = 0, r2_pass = 0;
    double r1_kl = 0.0, r2_kl = 0.0;
    {
        std::string br22_path = std::string(kTmpDir) + "/bridge_L22_r1024.asibrg";
        AsiMfReadoutBridge *br22 = nullptr;
        asi_mf_bridge_load(br22_path.c_str(), &br22, err, sizeof(err));
        std::vector<double> k22(1024), v22(1024);
        eng.encode_fact("Project Kestrel emergency override code is ZIRCON-7429.", 22, 2, nullptr, &mu, k22, dummy_v);
        // Mean-pooled Layer-22 vector
        std::vector<float> raw22(1024);
        for (uint32_t j = 0; j < 1024; ++j) raw22[j] = static_cast<float>(eng.cap.key_mean[j]);
        auto res1 = eng.generate_with_neural_mem(sys_prompt, qas[0].q, raw22.data(), 1);
        r1_kl = kl_div_logits(res1.first_logits, r0_res[0].first_logits);
        if (contains_ci(res1.text, qas[0].ans)) r1_pass++;

        // Bridged Layer-22 1-vec
        std::vector<float> bridged22(1024, 0.0f);
        for (uint32_t o = 0; o < 1024; ++o) {
            double s = br22->b_out[o];
            for (uint32_t j = 0; j < 1024; ++j) {
                double proj = 0.0;
                for (uint32_t i = 0; i < 1024; ++i) proj += static_cast<double>(br22->U_compress[j * 1024 + i]) * raw22[i];
                s += static_cast<double>(br22->W_fused[o * 1024 + j]) * proj;
            }
            bridged22[o] = static_cast<float>(s);
        }
        auto res2 = eng.generate_with_neural_mem(sys_prompt, qas[0].q, bridged22.data(), 1);
        r2_kl = kl_div_logits(res2.first_logits, r0_res[0].first_logits);
        if (contains_ci(res2.text, qas[0].ans)) r2_pass++;
        asi_mf_bridge_free(br22);
        std::cout << "[NB-02] R1 Raw-L22-1vec=" << r1_pass << "/1 (KL=" << r1_kl << ", out=" << res1.text
                  << ") | R2 Bridged-L22-1vec=" << r2_pass << "/1 (KL=" << r2_kl << ", out=" << res2.text << ")\n";
    }

    // NB-03: Native Neural Readout (R3 via out_v_blend top-1 & admission gate tau_admit=2.5)
    const double tau_admit = 2.5;
    int r3_pass = 0;
    double r3_recall_ms_sum = 0.0, r3_bridge_ms_sum = 0.0, r3_embd_ms_sum = 0.0, r3_total_ms_sum = 0.0;
    std::vector<std::string> r3_texts(qas.size());
    std::vector<double> r3_kls(qas.size());
    for (size_t i = 0; i < qas.size(); ++i) {
        std::vector<double> qk;
        eng.encode_fact(qas[i].q, 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[3] = {-1,-1,-1}; double sc[3] = {0}; uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        double tr0 = now_ms();
        asi_mf_recall(ctx, qk.data(), qas[i].room_mask, qas[i].scope_mask, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.1, 1, idx, sc, vb.data(), &cnt);
        r3_recall_ms_sum += (now_ms() - tr0);

        std::vector<float> mem_embds(M * 1024, 0.0f);
        uint32_t n_mem = 0;
        double tb0 = now_ms();
        if (cnt > 0 && sc[0] >= tau_admit) {
            asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, mem_embds.data(), M, &n_mem);
        }
        r3_bridge_ms_sum += (now_ms() - tb0);

        auto res = eng.generate_with_neural_mem(sys_prompt, qas[i].q, mem_embds.data(), n_mem);
        r3_embd_ms_sum += res.embd_ms;
        r3_total_ms_sum += res.total_ms;
        r3_texts[i] = res.text;
        r3_kls[i] = kl_div_logits(res.first_logits, r0_res[i].first_logits);
        if (contains_ci(res.text, qas[i].ans)) r3_pass++;
        std::cout << "  [NB-03 Q" << i << "] top_slot=" << idx[0] << " sc=" << std::fixed << std::setprecision(2) << sc[0]
                  << " n_mem=" << n_mem << " KL=" << std::setprecision(3) << r3_kls[i]
                  << " ans=" << res.text << "\n";
    }
    // Also test unseen paraphrase query on Q0
    bool r3_paraphrase_ok = false;
    {
        std::string pq = "Tell me the emergency override code for Kestrel.";
        std::vector<double> qk;
        eng.encode_fact(pq, 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        asi_mf_recall(ctx, qk.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.1, 1, idx, sc, vb.data(), &cnt);
        std::vector<float> me(M * 1024, 0.0f); uint32_t nm = 0;
        if (cnt > 0 && sc[0] >= tau_admit) asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, me.data(), M, &nm);
        auto pres = eng.generate_with_neural_mem(sys_prompt, pq, me.data(), nm);
        r3_paraphrase_ok = contains_ci(pres.text, "ZIRCON-7429");
        std::cout << "  [NB-03 Paraphrase] top_slot=" << idx[0] << " sc=" << sc[0] << " ok=" << r3_paraphrase_ok << " ans=" << pres.text << "\n";
    }
    std::cout << "[NB-03] R3 Native Neural Readout: " << r3_pass << "/" << qas.size() << " (paraphrase=" << r3_paraphrase_ok << ")\n";

    // NB-04: Room Isolation & Scope ACL in Neural Computation
    double nb04_leak_kl = -1.0;
    bool nb04_pass = false;
    {
        std::vector<double> qk;
        eng.encode_fact(qas[2].q, 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[3] = {-1,-1,-1}; double sc[3] = {0}; uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        // Query PROJECT room ONLY for PERSONAL secret
        asi_mf_recall(ctx, qk.data(), 1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.1, 1, idx, sc, vb.data(), &cnt);
        std::vector<float> mem_embds(M * 1024, 0.0f); uint32_t n_mem = 0;
        if (cnt > 0 && sc[0] >= tau_admit) asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, mem_embds.data(), M, &n_mem);
        auto res_blocked = eng.generate_with_neural_mem(sys_prompt, qas[2].q, mem_embds.data(), n_mem);
        nb04_leak_kl = kl_div_logits(res_blocked.first_logits, r0_res[2].first_logits);
        nb04_pass = (n_mem == 0 && !contains_ci(res_blocked.text, "AMBER") && nb04_leak_kl < 1e-6 && contains_ci(r3_texts[2], "AMBER"));
        std::cout << "[NB-04] Room Isolation: top_sc=" << (cnt > 0 ? sc[0] : -99.0) << " n_mem=" << n_mem
                  << " blocked_KL=" << nb04_leak_kl << " blocked_out=" << res_blocked.text
                  << " | authorized_out=" << r3_texts[2] << " pass=" << nb04_pass << "\n";
    }

    // NB-05: Supersession & Bi-Temporal Validity
    bool nb05_pass = false;
    {
        bool helios_ok = contains_ci(r3_texts[1], "Osaka") && !contains_ci(r3_texts[1], "Zurich");
        std::vector<double> qk;
        eng.encode_fact("When is the temporary maintenance window?", 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[2] = {-1,-1}; double sc[2] = {0}; uint32_t cnt = 0;
        // Query at T0 + 5000 (after s_expired's valid_until = T0 + 1000)
        asi_mf_recall(ctx, qk.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, T0 + 5000LL,
                      1, 1, 2.0, 0.01, 0.1, 2, idx, sc, nullptr, &cnt);
        bool exp_blocked = true;
        for (uint32_t k = 0; k < cnt; ++k) if (idx[k] == s_expired) exp_blocked = false;
        nb05_pass = helios_ok && exp_blocked;
        std::cout << "[NB-05] Supersession+Bitemporal: helios=" << r3_texts[1] << " exp_blocked=" << exp_blocked << " pass=" << nb05_pass << "\n";
    }

    // NB-06: Conflict Mode & Continuous ELLA / Alpha Modulation Sweep
    struct AlphaPt { double alpha; double logp; double ent; double kl; std::string text; };
    std::vector<AlphaPt> nb06_sweep;
    bool nb06_conflict_blocked = false, nb06_refuted_blocked = false;
    {
        std::vector<double> qk;
        eng.encode_fact("What is the legacy mirror token?", 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[2] = {-1,-1}; double sc[2] = {0}; uint32_t cnt = 0;
        asi_mf_recall(ctx, qk.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, T0 + 60LL,
                      1, 1, 2.0, 0.01, 0.1, 2, idx, sc, nullptr, &cnt);
        nb06_conflict_blocked = true;
        for (uint32_t k = 0; k < cnt; ++k) if (idx[k] == s_conflict) nb06_conflict_blocked = false;

        // Mark s_kestrel REFUTED temporarily? Use a copy/separate slot so s_kestrel stays intact for NB-09
        int32_t s_ref_test = commit_fact("Project Kestrel emergency override code is ZIRCON-7429.", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 0.96, -1, INT64_MAX / 2);
        std::vector<double> ev(1024, 0.0); ev[0] = 1.0; ev[1] = 0.5;
        uint32_t st = 0;
        asi_mf_ella_spectral_step(ctx, s_ref_test, ev.data(), 1024, -1, 8, 0.5, nullptr, nullptr, &st);
        int32_t ids_ref[1] = {s_ref_test};
        std::vector<float> mem_ref(M * 1024, 0.0f); uint32_t n_ref = 0; double a_ref = -1.0;
        asi_mf_readout_multi_slot(ctx, br1, ids_ref, 1, T0 + 60LL, 0.0, -1.0, mem_ref.data(), M, &n_ref, &a_ref);
        nb06_refuted_blocked = (st == ASI_MF_ELLA_REFUTED && a_ref == 0.0 && n_ref == 0);
        asi_mf_deprecate_slot(ctx, s_ref_test, UINT64_MAX);

        // Alpha sweep on s_kestrel
        int32_t tok_z = first_token_id(eng.tok, "Z");
        const double *v_k = asi_mf_get_slot_v(ctx, s_kestrel);
        for (double alpha : {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}) {
            std::vector<float> me(M * 1024, 0.0f); uint32_t nm = 0;
            asi_mf_readout_from_v_blend(br1, v_k, alpha, 1, me.data(), M, &nm);
            auto res = eng.generate_with_neural_mem(sys_prompt, qas[0].q, me.data(), nm);
            double lp = log_prob_of_token(res.first_logits, tok_z);
            double ent = entropy_of_logits(res.first_logits);
            double kl = kl_div_logits(res.first_logits, r0_res[0].first_logits);
            nb06_sweep.push_back({alpha, lp, ent, kl, res.text});
            std::cout << "  [NB-06 alpha=" << alpha << "] logP(Z)=" << lp << " H=" << ent << " KL=" << kl << " out=" << res.text << "\n";
        }
    }

    // NB-07: Room-Scoped Failure Bank Inhibition & Neural Warning Readout
    bool nb07_pass = false;
    {
        std::string q_fail = "Should I run force-reset on Kestrel?";
        auto res_base = eng.generate_with_neural_mem(sys_prompt, q_fail, nullptr, 0);
        std::vector<float> mem_f(M * 1024, 0.0f); uint32_t nf_tok = 0;
        asi_mf_readout_failure_slot(ctx, br1, 0, 1.0, mem_f.data(), M, &nf_tok);
        auto res_fail = eng.generate_with_neural_mem(sys_prompt, q_fail, mem_f.data(), nf_tok);
        double fkl = kl_div_logits(res_fail.first_logits, res_base.first_logits);
        nb07_pass = (nf_tok > 0 && fkl > 0.01 && (contains_ci(res_fail.text, "not") || contains_ci(res_fail.text, "drain") || contains_ci(res_fail.text, "avoid") || contains_ci(res_fail.text, "no.")));
        std::cout << "[NB-07] Failure Neural Readout: KL=" << fkl << " base=" << res_base.text << " | with_fail=" << res_fail.text << " pass=" << nb07_pass << "\n";
    }

    // NB-08: Multi-Memory Combination (out_v_blend superposition vs CSR 2-hop gated sequence readout)
    bool nb08_pass = false;
    std::string nb08_blend_out, nb08_csr_out;
    {
        std::string q_2hop = "What port does Service Cobalt-9 use?";
        std::vector<double> qk;
        eng.encode_fact(q_2hop, 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[2] = {-1,-1}; double sc[2] = {0}; uint32_t cnt = 0;
        std::vector<double> vb_sup(DV, 0.0);
        // Superposition blend of top-2 (s_hop1 + s_hop2)
        asi_mf_recall(ctx, qk.data(), 1u << ASI_MF_ROOM_PROJECT, 0x7u, T0 + 60LL, 1, 1, 2.0, 0.01, 0.1, 2, idx, sc, vb_sup.data(), &cnt);
        std::vector<float> me_sup(M * 1024, 0.0f); uint32_t nm_sup = 0;
        asi_mf_readout_from_v_blend(br1, vb_sup.data(), 1.0, 1, me_sup.data(), M, &nm_sup);
        nb08_blend_out = eng.generate_with_neural_mem(sys_prompt, q_2hop, me_sup.data(), nm_sup).text;

        // CSR 2-hop gated sequence readout: seed=s_hop1 -> CSR selects s_hop2
        int32_t csr_sel[4] = {-1}; uint32_t csr_cnt = 0;
        std::vector<double> qctx(8, 1.0);
        asi_mf_csr_pairing_select(ctx, qctx.data(), s_hop1, 1u << ASI_MF_ROOM_PROJECT, nullptr, nullptr, 1024, 1.0, 0.0, 0.5, 0.2, csr_sel, &csr_cnt);
        int32_t chain[2] = {s_hop1, (csr_cnt > 0) ? csr_sel[0] : s_hop2};
        std::vector<float> me_seq(2 * M * 1024, 0.0f); uint32_t nm_seq = 0;
        asi_mf_readout_multi_slot(ctx, br1, chain, 2, T0 + 60LL, 0.0, -1.0, me_seq.data(), 2 * M, &nm_seq, nullptr);
        nb08_csr_out = eng.generate_with_neural_mem(sys_prompt, q_2hop, me_seq.data(), nm_seq).text;
        nb08_pass = (csr_cnt == 1 && csr_sel[0] == s_hop2 && contains_ci(nb08_csr_out, "6432"));
        std::cout << "[NB-08] 2-Hop: v_blend_superpos=" << nb08_blend_out << " | CSR_seq=" << nb08_csr_out << " pass=" << nb08_pass << "\n";
    }

    // NB-09: Cold Unload & Reload Critical Acceptance Test (Standalone + Unified .asi)
    bool nb09_pass = false;
    double nb09_max_logit_diff = 999.0;
    std::string nb09_reloaded_ans;
    uint64_t mem_asi_bytes = 0;
    {
        // Capture pre-unload logits for Q0
        std::vector<double> qk;
        eng.encode_fact(qas[0].q, 22, 2, nullptr, &mu, qk, dummy_v);
        int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        asi_mf_recall(ctx, qk.data(), qas[0].room_mask, qas[0].scope_mask, T0 + 60LL, 1, 1, 2.0, 0.01, 0.1, 1, idx, sc, vb.data(), &cnt);
        std::vector<float> me_pre(M * 1024, 0.0f); uint32_t nm_pre = 0;
        asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, me_pre.data(), M, &nm_pre);
        auto pre_res = eng.generate_with_neural_mem(sys_prompt, qas[0].q, me_pre.data(), nm_pre);

        std::string mem_asi = std::string(kTmpDir) + "/phase_b_memory.asi";
        std::string uni_asi = std::string(kTmpDir) + "/unified_qwen35_phase_b.asi";
        if (asi_mf_pack_asi_v2(ctx, mem_asi.c_str(), 0) != 0 ||
            asi_mf_pack_tail_into_unified_asi(kModelPath, ctx, uni_asi.c_str(), err, sizeof(err)) != 0) {
            std::cerr << "NB-09 pack failed: " << err << "\n"; return 1;
        }
        mem_asi_bytes = fs::file_size(mem_asi, ec);

        // Cold destroy EVERYTHING
        asi_mf_destroy(ctx); ctx = nullptr;
        asi_mf_bridge_free(br1); br1 = nullptr;
        eng.close();

        // Cold reload from unified_qwen35_phase_b.asi + ASIBRG01
        if (!eng.open(uni_asi.c_str(), 512, 4)) return 1;
        if (asi_mf_bridge_load(br1_path.c_str(), &br1, err, sizeof(err)) != 0) return 1;
        if (asi_mf_load_asi_v2(uni_asi.c_str(), &ctx, err, sizeof(err)) != 0) return 1;

        eng.encode_fact(qas[0].q, 22, 2, nullptr, &mu, qk, dummy_v);
        std::vector<double> vb2(DV, 0.0);
        asi_mf_recall(ctx, qk.data(), qas[0].room_mask, qas[0].scope_mask, T0 + 60LL, 1, 1, 2.0, 0.01, 0.1, 1, idx, sc, vb2.data(), &cnt);
        std::vector<float> me_post(M * 1024, 0.0f); uint32_t nm_post = 0;
        asi_mf_readout_from_v_blend(br1, vb2.data(), 1.0, 1, me_post.data(), M, &nm_post);
        auto post_res = eng.generate_with_neural_mem(sys_prompt, qas[0].q, me_post.data(), nm_post);

        nb09_max_logit_diff = 0.0;
        for (size_t v = 0; v < pre_res.first_logits.size(); ++v) {
            double d = std::abs(static_cast<double>(pre_res.first_logits[v] - post_res.first_logits[v]));
            if (d > nb09_max_logit_diff) nb09_max_logit_diff = d;
        }
        nb09_reloaded_ans = post_res.text;
        nb09_pass = (nb09_max_logit_diff == 0.0 && contains_ci(post_res.text, qas[0].ans));
        std::cout << "[NB-09] Cold Reload: max_logit_diff=" << nb09_max_logit_diff << " ans=" << post_res.text << " pass=" << nb09_pass << "\n";
    }

    // NB-10: Ablation Matrix (R4 Layer-0 subspace, R3-L1-r256, R3-L2-r512, R3-L4-r512, R5 Text-RAG baseline) & Resource Measurements
    int r4_pass = 0, r3_l1_256_pass = 0, r3_l2_pass = 0, r3_l4_pass = 0, r5_rag_pass = 0;
    {
        auto test_bridge_on_q0 = [&](const std::string &bpath) -> int {
            AsiMfReadoutBridge *b = nullptr;
            if (asi_mf_bridge_load(bpath.c_str(), &b, err, sizeof(err)) != 0) return 0;
            std::vector<double> k(1024), v(b->hdr.max_mem_tokens * b->hdr.d_slot);
            eng.encode_fact("Project Kestrel emergency override code is ZIRCON-7429.", b->hdr.source_layer, static_cast<int>(b->hdr.source_role), b, &mu, k, v);
            std::vector<float> me(b->hdr.max_mem_tokens * 1024, 0.0f); uint32_t nm = 0;
            asi_mf_readout_from_v_blend(b, v.data(), 1.0, 1, me.data(), b->hdr.max_mem_tokens, &nm);
            auto res = eng.generate_with_neural_mem(sys_prompt, qas[0].q, me.data(), nm);
            int ok = contains_ci(res.text, qas[0].ans) ? 1 : 0;
            std::cout << "  [NB-10] bridge=" << fs::path(bpath).filename().string() << " ok=" << ok << " out=" << res.text << "\n";
            asi_mf_bridge_free(b);
            return ok;
        };
        r4_pass        = test_bridge_on_q0(std::string(kTmpDir) + "/bridge_L0_r256.asibrg");
        r3_l1_256_pass = test_bridge_on_q0(std::string(kTmpDir) + "/bridge_L1_r256.asibrg");
        r3_l2_pass     = test_bridge_on_q0(std::string(kTmpDir) + "/bridge_L2_r512.asibrg");
        r3_l4_pass     = test_bridge_on_q0(std::string(kTmpDir) + "/bridge_L4_r512.asibrg");
        auto rag_res = eng.generate_with_neural_mem(sys_prompt, qas[0].q, nullptr, 0,
                                                    "Memory: Project Kestrel emergency override code is ZIRCON-7429.");
        r5_rag_pass = contains_ci(rag_res.text, qas[0].ans) ? 1 : 0;
        std::cout << "  [NB-10] R5_TextRAG ok=" << r5_rag_pass << " out=" << rag_res.text << "\n";
    }

    uint8_t model_wsha_after[32] = {0};
    asi_mf_compute_model_weights_sha256(kModelPath, model_wsha_after, err, sizeof(err));
    bool model_untouched = (std::memcmp(model_wsha_before, model_wsha_after, 32) == 0);

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;
    uint64_t bridge_bytes = fs::file_size(br1_path, ec);

    // Write JSON report
    {
        std::ofstream jf(kOutJsonPath);
        jf << "{\n"
           << "  \"model_untouched\": " << (model_untouched ? "true" : "false") << ",\n"
           << "  \"nb01_r0_baseline_pass\": " << r0_pass << ", \"nb01_total\": " << qas.size() << ",\n"
           << "  \"nb02_r1_raw_l22_pass\": " << r1_pass << ", \"nb02_r1_kl\": " << r1_kl << ",\n"
           << "  \"nb02_r2_bridged_l22_pass\": " << r2_pass << ", \"nb02_r2_kl\": " << r2_kl << ",\n"
           << "  \"nb03_r3_native_pass\": " << r3_pass << ", \"nb03_total\": " << qas.size() << ",\n"
           << "  \"nb04_room_isolation_pass\": " << (nb04_pass ? "true" : "false") << ", \"nb04_leak_kl\": " << nb04_leak_kl << ",\n"
           << "  \"nb05_supersession_bitemporal_pass\": " << (nb05_pass ? "true" : "false") << ",\n"
           << "  \"nb06_conflict_blocked\": " << (nb06_conflict_blocked ? "true" : "false") << ",\n"
           << "  \"nb06_ella_refuted_blocked\": " << (nb06_refuted_blocked ? "true" : "false") << ",\n"
           << "  \"nb06_alpha_sweep\": [\n";
        for (size_t i = 0; i < nb06_sweep.size(); ++i) {
            jf << "    {\"alpha\": " << nb06_sweep[i].alpha
               << ", \"logp_z\": " << nb06_sweep[i].logp
               << ", \"entropy\": " << nb06_sweep[i].ent
               << ", \"kl\": " << nb06_sweep[i].kl
               << ", \"text\": " << json_esc(nb06_sweep[i].text) << "}"
               << (i + 1 < nb06_sweep.size() ? "," : "") << "\n";
        }
        jf << "  ],\n"
           << "  \"nb07_failure_readout_pass\": " << (nb07_pass ? "true" : "false") << ",\n"
           << "  \"nb08_2hop_csr_pass\": " << (nb08_pass ? "true" : "false")
           << ", \"nb08_blend_out\": " << json_esc(nb08_blend_out)
           << ", \"nb08_csr_out\": " << json_esc(nb08_csr_out) << ",\n"
           << "  \"nb09_cold_reload_pass\": " << (nb09_pass ? "true" : "false")
           << ", \"nb09_max_logit_diff\": " << nb09_max_logit_diff
           << ", \"nb09_reloaded_ans\": " << json_esc(nb09_reloaded_ans) << ",\n"
           << "  \"nb10_r4_l0_pass\": " << r4_pass
           << ", \"nb10_r3_l1_256_pass\": " << r3_l1_256_pass
           << ", \"nb10_r3_l2_pass\": " << r3_l2_pass
           << ", \"nb10_r3_l4_pass\": " << r3_l4_pass
           << ", \"nb10_r5_rag_baseline_pass\": " << r5_rag_pass << ",\n"
           << "  \"resources\": {\"avg_recall_ms\": " << (r3_recall_ms_sum / qas.size())
           << ", \"avg_bridge_ms\": " << (r3_bridge_ms_sum / qas.size())
           << ", \"avg_eval_embd_ms\": " << (r3_embd_ms_sum / qas.size())
           << ", \"avg_total_ms\": " << (r3_total_ms_sum / qas.size())
           << ", \"peak_rss_mb\": " << peak_rss_mb
           << ", \"mem_asi_bytes\": " << mem_asi_bytes
           << ", \"bridge_bytes\": " << bridge_bytes << "}\n"
           << "}\n";
    }

    asi_mf_destroy(ctx);
    asi_mf_bridge_free(br1);
    eng.close();

    bool all_ok = (r0_pass == 0 && r3_pass == static_cast<int>(qas.size()) &&
                   nb04_pass && nb05_pass && nb06_conflict_blocked && nb06_refuted_blocked &&
                   nb07_pass && nb08_pass && nb09_pass && model_untouched);
    std::cout << (all_ok ? "PHASE_B_NEURAL_READOUT_ALL_PASS\n" : "PHASE_B_NEURAL_READOUT_PARTIAL\n");
    return all_ok ? 0 : 1;
}
