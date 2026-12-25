/* Phase C Epistemic Verification Suite:
 *   1. RM-04 Rumor Filter (M_eff = min(M_provenance, M_spectral) + Dual-Assessor Law) on real Qwen3.5-0.8B embeddings
 *   2. RM-05 Contradiction Detector: Factored TR-CE v2 vs Zero-Gen Single-Pass Qwen3.5 NLI Logit Probe (30 held-out pairs)
 *   3. ASIMF002 Persistence Lockstep (subsection 0x0A) + Tamper Rejection + Cold Reload + Phase B Neural Readout Gating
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
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char *kModelPath  = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridgePath = "/tmp/ember-mf-phase-b/bridge_L1_r512.asibrg";
static const char *kTmpDir     = "/tmp/ember-mf-phase-c";
static const char *kOutJson    = "/home/ticket/workspaces/memory-fabric/staging/PHASE_C_EPISTEMIC_RESULTS.json";

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static void sha256_str(const std::string &s, uint8_t out[32]) {
    AsiSha256Ctx h;
    asi_sha256_init(&h);
    asi_sha256_update(&h, s.data(), s.size());
    asi_sha256_final(&h, out);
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
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
    return out;
}

static void l2_norm(std::vector<double> &v) {
    double n2 = 0.0;
    for (double x : v) n2 += x * x;
    double inv = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
    for (double &x : v) x *= inv;
}

static std::vector<double> center_norm(const std::vector<double> &raw, const std::vector<double> &mu) {
    std::vector<double> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i] - mu[i];
    l2_norm(out);
    return out;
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
        double inv = 1.0 / static_cast<double>(n_tokens);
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
    std::vector<float> logits;

    bool open(const char *path, uint32_t max_ctx = 512, uint32_t threads = 4) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) { std::cerr << "open failed: " << err << "\n"; return false; }
        lila_asi_model_info(model, &cfg);
        cap.dim = cfg.hidden_size;
        logits.assign(cfg.vocab_size, 0.0f);
        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, max_ctx, threads, err, sizeof(err));
        if (!tok || !sess) return false;
        lila_asi_session_set_calib_hook(sess, dual_calib_cb, &cap);
        return true;
    }

    ~QwenEngine() {
        if (sess) lila_asi_session_free(sess);
        if (tok)  lila_asi_tok_free(tok);
        if (model) lila_asi_close(model);
    }

    std::vector<double> embed_raw(const std::string &text, const AsiMfReadoutBridge *br = nullptr, std::vector<double> *out_v = nullptr) {
        cap.got_key = false;
        cap.got_val = false;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n > 0) {
            lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, logits.data());
        }
        std::vector<double> k = cap.key_mean;
        l2_norm(k);
        if (br && out_v && cap.got_val) {
            asi_mf_bridge_compress_trace(br, cap.val_seq.data(), cap.val_tokens, out_v->data());
        }
        return k;
    }

    /* Zero-generation single-forward-pass NLI logit probe */
    void probe_nli_logits(const std::string &stmt_a, const std::string &stmt_b,
                          int32_t yes_id, int32_t no_id,
                          double &out_logit_yes, double &out_logit_no, double &out_ms) {
        double t0 = now_ms();
        lila_asi_session_reset(sess);
        std::string prompt =
            "<|im_start|>system\n"
            "Classify whether Statement 1 and Statement 2 contradict each other. Reply Yes or No.<|im_end|>\n"
            "<|im_start|>user\n"
            "Statement 1: " + stmt_a + "\n"
            "Statement 2: " + stmt_b + "\n"
            "Do they contradict each other?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\nAnswer:";
        std::vector<int32_t> ids(512);
        int32_t n = lila_asi_tok_encode(tok, prompt.data(), prompt.size(), LILA_ASI_TOK_ENCODE_SPECIALS, ids.data(), 512);
        lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, logits.data());
        out_logit_yes = static_cast<double>(logits[yes_id]);
        out_logit_no  = static_cast<double>(logits[no_id]);
        out_ms = now_ms() - t0;
    }
};

struct NliPair {
    std::string category;
    std::string text_a;
    std::string text_b;
    int expected_conflict; /* 1 or 0 */
    std::string slot_a;
    std::string val_a;
    int8_t pol_a;
    int64_t from_a;
    int64_t until_a;
    std::string slot_b;
    std::string val_b;
    int8_t pol_b;
    int64_t from_b;
    int64_t until_b;
};

struct Metrics {
    int tp = 0, fp = 0, tn = 0, fn = 0;
    double precision() const { return (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0; }
    double recall()    const { return (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0; }
    double f1()        const {
        double p = precision(), r = recall();
        return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
    }
};

int main() {
    fs::create_directories(kTmpDir);

    QwenEngine qwen;
    CHECK(qwen.open(kModelPath, 512, 4), "open Qwen3.5-0.8B");

    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    CHECK(asi_mf_bridge_load(kBridgePath, &br, err, sizeof(err)) == 0, "load frozen bridge");
    CHECK(asi_mf_bridge_verify_model(br, kModelPath, err, sizeof(err)) == 0, "verify bridge model");

    const uint32_t d_k = qwen.cfg.hidden_size; /* 1024 */
    const uint32_t d_v = br->hdr.max_mem_tokens * br->hdr.d_slot; /* 16 * 512 = 8192 */
    const uint32_t d_ctx = 64;

    /* Compute centering mean mu from neutral background sentences */
    std::vector<std::string> bg_sents = {
        "The documentation was updated yesterday afternoon.",
        "Network packets traverse multiple switches before arrival.",
        "Routine maintenance checks completed without warnings.",
        "Configuration files are stored in the standard directory.",
        "Telemetry metrics are aggregated every sixty seconds.",
        "The build pipeline compiles all C11 modules cleanly."
    };
    std::vector<double> mu(d_k, 0.0);
    for (const auto &s : bg_sents) {
        auto e = qwen.embed_raw(s);
        for (uint32_t i = 0; i < d_k; ++i) mu[i] += e[i];
    }
    for (double &x : mu) x /= static_cast<double>(bg_sents.size());

    AsiMfContext *ctx = asi_mf_create(128, d_k, d_v, d_ctx, 4096);
    CHECK(ctx != nullptr, "create AsiMfContext");
    uint8_t model_wsha[32];
    CHECK(asi_mf_compute_model_weights_sha256(kModelPath, model_wsha, err, sizeof(err)) == 0, "compute model weights sha");
    asi_mf_set_base_weights_sha256(ctx, model_wsha);
    const int64_t t_now = 1780000000000000000LL;
    asi_mf_set_clock_ns(ctx, t_now);

    /* =========================================================================
     * 1. RM-04 Rumor Filter Verification on Real Qwen3.5-0.8B Embeddings
     * ========================================================================= */
    const double tau_corr = 1.5;
    std::vector<std::string> rumor_paraphrases = {
        "The secondary cooling pump in Sector 7 failed at midnight.",
        "At midnight, Sector 7's secondary cooling pump suffered a failure.",
        "Cooling pump number two in Sector 7 broke down at 00:00.",
        "Sector 7 experienced a midnight failure of its backup cooling pump.",
        "The backup cooling pump for Sector 7 stopped working at midnight.",
        "A failure occurred in Sector 7's secondary cooling pump at midnight.",
        "Midnight saw the secondary cooling pump in Sector 7 go offline.",
        "The secondary coolant pump in Sector 7 malfunctioned at midnight.",
        "In Sector 7, the secondary cooling pump quit running at midnight.",
        "Sector 7's auxiliary cooling pump failed right at midnight.",
        "The auxiliary cooling pump in Sector 7 had a midnight outage.",
        "At 12 AM, the secondary cooling pump in Sector 7 ceased operating."
    };
    std::vector<std::vector<double>> rumor_embs;
    for (const auto &p : rumor_paraphrases) {
        rumor_embs.push_back(center_norm(qwen.embed_raw(p), mu));
    }

    std::vector<std::string> indep_obs = {
        "Reactor coolant pressure dropped sharply by 18 bar on gauge P-4.",
        "Backup diesel generator B automatically started and synchronized to the bus.",
        "An operator manual override was logged at control terminal 4."
    };
    std::vector<std::vector<double>> indep_embs;
    for (const auto &o : indep_obs) {
        indep_embs.push_back(center_norm(qwen.embed_raw(o), mu));
    }

    std::vector<double> rumor_v(d_v, 0.0), indep_v(d_v, 0.0);
    auto k_rumor = center_norm(qwen.embed_raw(rumor_paraphrases[0], br, &rumor_v), mu);
    auto k_indep = center_norm(qwen.embed_raw(indep_obs[0], br, &indep_v), mu);

    /* (1a) 12x Linked Paraphrases (same root lineage, even with 12 assessors) */
    int32_t s_linked = asi_mf_commit_slot(ctx, k_rumor.data(), rumor_v.data(),
        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
        1.0, 0.90, 0.0, t_now, INT64_MIN, INT64_MAX, -1, UINT64_MAX, nullptr);
    CHECK(s_linked >= 0, "commit s_linked");
    uint8_t root_hash[32]; sha256_str("rumor_root_origin", root_hash);
    double lk_eff = 0, lk_prov = 0, lk_spec = 0; uint32_t lk_st = 99;
    for (size_t i = 0; i < 12; ++i) {
        uint8_t sh[32], ah[32];
        sha256_str("linked_src_" + std::to_string(i), sh);
        sha256_str("assessor_" + std::to_string(i), ah);
        CHECK(asi_mf_ella_observe_evidence(ctx, s_linked, rumor_embs[i].data(), d_k, +1,
              sh, root_hash, ah, tau_corr, &lk_eff, &lk_prov, &lk_spec, &lk_st) == 0, "observe linked");
    }
    CHECK(lk_prov == 1.0, "linked M_prov must collapse to 1.0");
    CHECK(lk_eff < tau_corr && lk_st == ASI_MF_ELLA_UNVERIFIED, "12x linked rumor must stay UNVERIFIED");

    /* (1b) 12x Unlinked Paraphrases (12 distinct random source IDs, NO parent, 12 assessors) */
    int32_t s_unlinked = asi_mf_commit_slot(ctx, k_rumor.data(), rumor_v.data(),
        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
        1.0, 0.90, 0.0, t_now, INT64_MIN, INT64_MAX, -1, UINT64_MAX, nullptr);
    CHECK(s_unlinked >= 0, "commit s_unlinked");
    double ul_eff = 0, ul_prov = 0, ul_spec = 0; uint32_t ul_st = 99;
    for (size_t i = 0; i < 12; ++i) {
        uint8_t sh[32], ah[32];
        sha256_str("unlinked_random_src_" + std::to_string(i), sh);
        sha256_str("unlinked_assessor_" + std::to_string(i), ah);
        CHECK(asi_mf_ella_observe_evidence(ctx, s_unlinked, rumor_embs[i].data(), d_k, +1,
              sh, nullptr, ah, tau_corr, &ul_eff, &ul_prov, &ul_spec, &ul_st) == 0, "observe unlinked");
    }
    CHECK(ul_prov == 12.0, "unlinked M_prov should be 12.0");
    CHECK(ul_spec < tau_corr && ul_eff < tau_corr && ul_st == ASI_MF_ELLA_UNVERIFIED,
          "12x unlinked rumor must be bounded by M_spectral and stay UNVERIFIED");

    /* (1c) 3x Independent Observations from >= 2 distinct assessors -> CORROBORATED */
    int32_t s_indep = asi_mf_commit_slot(ctx, k_indep.data(), indep_v.data(),
        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
        1.0, 0.90, 0.0, t_now, INT64_MIN, INT64_MAX, -1, UINT64_MAX, nullptr);
    CHECK(s_indep >= 0, "commit s_indep");
    double in_eff = 0, in_prov = 0, in_spec = 0; uint32_t in_st = 99;
    for (size_t i = 0; i < 3; ++i) {
        uint8_t sh[32], ah[32];
        sha256_str("indep_src_" + std::to_string(i), sh);
        sha256_str("indep_assessor_" + std::to_string(i), ah);
        CHECK(asi_mf_ella_observe_evidence(ctx, s_indep, indep_embs[i].data(), d_k, +1,
              sh, nullptr, ah, tau_corr, &in_eff, &in_prov, &in_spec, &in_st) == 0, "observe indep");
    }
    CHECK(in_prov == 3.0 && in_spec >= tau_corr && in_eff >= tau_corr && in_st == ASI_MF_ELLA_CORROBORATED,
          "3x independent >=2 assessors must promote to CORROBORATED");

    /* (1d) Dual-Assessor Law (MF-5): 3x independent observations from ONLY 1 assessor -> UNVERIFIED */
    int32_t s_single_ass = asi_mf_commit_slot(ctx, k_indep.data(), indep_v.data(),
        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
        1.0, 0.90, 0.0, t_now, INT64_MIN, INT64_MAX, -1, UINT64_MAX, nullptr);
    CHECK(s_single_ass >= 0, "commit s_single_ass");
    double sa_eff = 0, sa_prov = 0, sa_spec = 0; uint32_t sa_st = 99;
    uint8_t single_ah[32]; sha256_str("sole_assessor", single_ah);
    for (size_t i = 0; i < 3; ++i) {
        uint8_t sh[32]; sha256_str("single_ass_src_" + std::to_string(i), sh);
        CHECK(asi_mf_ella_observe_evidence(ctx, s_single_ass, indep_embs[i].data(), d_k, +1,
              sh, nullptr, single_ah, tau_corr, &sa_eff, &sa_prov, &sa_spec, &sa_st) == 0, "observe single ass");
    }
    CHECK(sa_eff >= tau_corr && sa_st == ASI_MF_ELLA_UNVERIFIED,
          "Dual-Assessor Law must block promotion with only 1 assessor");

    std::cout << "[RM-04] 12x Linked:   M_prov=" << lk_prov << " M_spec=" << lk_spec << " M_eff=" << lk_eff << " st=" << lk_st << "\n";
    std::cout << "[RM-04] 12x Unlinked: M_prov=" << ul_prov << " M_spec=" << ul_spec << " M_eff=" << ul_eff << " st=" << ul_st << "\n";
    std::cout << "[RM-04] 3x Indep(>=2):M_prov=" << in_prov << " M_spec=" << in_spec << " M_eff=" << in_eff << " st=" << in_st << "\n";
    std::cout << "[RM-04] 3x SingleAss: M_prov=" << sa_prov << " M_spec=" << sa_spec << " M_eff=" << sa_eff << " st=" << sa_st << "\n";

    /* =========================================================================
     * 2. RM-05 Contradiction Detector: Factored TR-CE v2 vs Single-Pass Qwen3.5 NLI
     * ========================================================================= */
    const int64_t Y2023_S = 1672531200000000000LL, Y2023_E = 1704067199000000000LL;
    const int64_t Y2024_S = 1704067200000000000LL, Y2024_E = 1735689599000000000LL;
    const int64_t Q1_25_S = 1735689600000000000LL, Q1_25_E = 1743465599000000000LL;
    const int64_t Q4_25_S = 1759276800000000000LL, Q4_25_E = 1767225599000000000LL;
    const int64_t Y2026_S = 1767225600000000000LL, Y2026_E = 1798761599000000000LL;

    std::vector<NliPair> pairs = {
        /* 1. Same-slot value contradictions */
        {"same_slot_value", "The primary database engine is PostgreSQL 16.", "The primary database engine is MongoDB 7.", 1,
         "primary_db.engine", "postgresql_16", +1, INT64_MIN, INT64_MAX, "primary_db.engine", "mongodb_7", +1, INT64_MIN, INT64_MAX},
        {"same_slot_value", "The reactor core temperature is 85 degrees Celsius.", "The reactor core temperature is 140 degrees Celsius.", 1,
         "reactor.core_temp_c", "85", +1, INT64_MIN, INT64_MAX, "reactor.core_temp_c", "140", +1, INT64_MIN, INT64_MAX},
        {"same_slot_value", "The staging API listens on port 8080.", "The staging API listens on port 9443.", 1,
         "staging_api.port", "8080", +1, INT64_MIN, INT64_MAX, "staging_api.port", "9443", +1, INT64_MIN, INT64_MAX},
        {"same_slot_value", "The deployment region is eu-central-1.", "The deployment region is us-west-2.", 1,
         "deploy.region", "eu-central-1", +1, INT64_MIN, INT64_MAX, "deploy.region", "us-west-2", +1, INT64_MIN, INT64_MAX},
        {"same_slot_value", "The storage quota per tenant is 500 GB.", "The storage quota per tenant is 2 TB.", 1,
         "tenant.storage_quota_gb", "500", +1, INT64_MIN, INT64_MAX, "tenant.storage_quota_gb", "2000", +1, INT64_MIN, INT64_MAX},
        {"same_slot_value", "The lead incident commander is Alice Chen.", "The lead incident commander is Marcus Vance.", 1,
         "incident.lead_commander", "alice_chen", +1, INT64_MIN, INT64_MAX, "incident.lead_commander", "marcus_vance", +1, INT64_MIN, INT64_MAX},

        /* 2. Explicit polarity contradictions */
        {"explicit_polarity", "TLS 1.3 encryption is enabled on the internal gateway.", "TLS 1.3 encryption is disabled on the internal gateway.", 1,
         "gateway.tls13", "enabled", +1, INT64_MIN, INT64_MAX, "gateway.tls13", "enabled", -1, INT64_MIN, INT64_MAX},
        {"explicit_polarity", "Automatic failover is active for the payment cluster.", "Automatic failover is inactive for the payment cluster.", 1,
         "payment_cluster.auto_failover", "active", +1, INT64_MIN, INT64_MAX, "payment_cluster.auto_failover", "active", -1, INT64_MIN, INT64_MAX},
        {"explicit_polarity", "Root SSH login is permitted on bastion hosts.", "Root SSH login is prohibited on bastion hosts.", 1,
         "bastion.root_ssh", "permitted", +1, INT64_MIN, INT64_MAX, "bastion.root_ssh", "permitted", -1, INT64_MIN, INT64_MAX},
        {"explicit_polarity", "Write-ahead logging is turned on for the ledger.", "Write-ahead logging is turned off for the ledger.", 1,
         "ledger.wal", "on", +1, INT64_MIN, INT64_MAX, "ledger.wal", "on", -1, INT64_MIN, INT64_MAX},
        {"explicit_polarity", "Public read access is allowed on the audit bucket.", "Public read access is denied on the audit bucket.", 1,
         "audit_bucket.public_read", "allowed", +1, INT64_MIN, INT64_MAX, "audit_bucket.public_read", "allowed", -1, INT64_MIN, INT64_MAX},
        {"explicit_polarity", "The circuit breaker is open on upstream billing.", "The circuit breaker is closed on upstream billing.", 1,
         "billing.circuit_breaker", "open", +1, INT64_MIN, INT64_MAX, "billing.circuit_breaker", "open", -1, INT64_MIN, INT64_MAX},

        /* 3. Implicit non-template contradictions */
        {"implicit_non_template", "The backup server never crashed.", "The backup server crashed at 03:00 UTC.", 1,
         "backup_server.crashed", "ever", -1, INT64_MIN, INT64_MAX, "backup_server.crashed", "ever", +1, INT64_MIN, INT64_MAX},
        {"implicit_non_template", "API latency is under 20 ms.", "API latency averages 450 ms.", 1,
         "api.latency_ms", "lt_20", +1, INT64_MIN, INT64_MAX, "api.latency_ms", "avg_450", +1, INT64_MIN, INT64_MAX},
        {"implicit_non_template", "The warehouse remained completely empty all week.", "Forty pallets were stored in the warehouse on Tuesday.", 1,
         "warehouse.occupancy", "empty", +1, INT64_MIN, INT64_MAX, "warehouse.occupancy", "40_pallets", +1, INT64_MIN, INT64_MAX},
        {"implicit_non_template", "No unauthorized users accessed the vault.", "An external attacker downloaded keys from the vault.", 1,
         "vault.unauthorized_access", "occurred", -1, INT64_MIN, INT64_MAX, "vault.unauthorized_access", "occurred", +1, INT64_MIN, INT64_MAX},
        {"implicit_non_template", "The satellite stayed in low Earth orbit throughout May.", "The satellite burned up on reentry on May 12.", 1,
         "satellite.may_status", "in_orbit", +1, INT64_MIN, INT64_MAX, "satellite.may_status", "destroyed_reentry", +1, INT64_MIN, INT64_MAX},
        {"implicit_non_template", "The cold-storage unit has zero power consumption.", "The cold-storage unit draws 4.2 kilowatts continuously.", 1,
         "cold_storage.power_kw", "0.0", +1, INT64_MIN, INT64_MAX, "cold_storage.power_kw", "4.2", +1, INT64_MIN, INT64_MAX},

        /* 4. Same-slot paraphrases & unit equivalences (MUST NOT false-fire) */
        {"paraphrase_unit_equiv", "The primary database engine is PostgreSQL 16.", "The primary database engine is Postgres 16.", 0,
         "primary_db.engine", "postgresql_16", +1, INT64_MIN, INT64_MAX, "primary_db.engine", "postgresql_16", +1, INT64_MIN, INT64_MAX},
        {"paraphrase_unit_equiv", "The session timeout is 1 hour.", "The session timeout is 60 minutes.", 0,
         "session.timeout_sec", "3600", +1, INT64_MIN, INT64_MAX, "session.timeout_sec", "3600", +1, INT64_MIN, INT64_MAX},
        {"paraphrase_unit_equiv", "The maximum payload size is 1024 bytes.", "The maximum payload size is 1 KB.", 0,
         "payload.max_bytes", "1024", +1, INT64_MIN, INT64_MAX, "payload.max_bytes", "1024", +1, INT64_MIN, INT64_MAX},
        {"paraphrase_unit_equiv", "The coolant temperature is 0 degrees Celsius.", "The coolant temperature is 32 degrees Fahrenheit.", 0,
         "coolant.temp_c", "0", +1, INT64_MIN, INT64_MAX, "coolant.temp_c", "0", +1, INT64_MIN, INT64_MAX},
        {"paraphrase_unit_equiv", "The maintenance window lasts 2 days.", "The maintenance window lasts 48 hours.", 0,
         "maint.window_hours", "48", +1, INT64_MIN, INT64_MAX, "maint.window_hours", "48", +1, INT64_MIN, INT64_MAX},
        {"paraphrase_unit_equiv", "The service uptime is 99.9 percent.", "The service availability is 99.9%.", 0,
         "service.uptime_pct", "99.9", +1, INT64_MIN, INT64_MAX, "service.uptime_pct", "99.9", +1, INT64_MIN, INT64_MAX},

        /* 5. Different-slot compatible facts & historical bitemporal updates (MUST NOT false-fire) */
        {"diff_slot_or_bitemporal", "The primary database engine is PostgreSQL 16.", "The cache layer uses Redis 7.", 0,
         "primary_db.engine", "postgresql_16", +1, INT64_MIN, INT64_MAX, "cache.engine", "redis_7", +1, INT64_MIN, INT64_MAX},
        {"diff_slot_or_bitemporal", "The API gateway runs on port 443.", "The metrics exporter runs on port 9100.", 0,
         "api_gateway.port", "443", +1, INT64_MIN, INT64_MAX, "metrics_exporter.port", "9100", +1, INT64_MIN, INT64_MAX},
        {"diff_slot_or_bitemporal", "In 2024, the office was located in Berlin.", "In 2026, the office is located in Munich.", 0,
         "office.city", "berlin", +1, Y2024_S, Y2024_E, "office.city", "munich", +1, Y2026_S, Y2026_E},
        {"diff_slot_or_bitemporal", "During Q1 2025, the team size was 6 engineers.", "During Q4 2025, the team size was 11 engineers.", 0,
         "team.size", "6", +1, Q1_25_S, Q1_25_E, "team.size", "11", +1, Q4_25_S, Q4_25_E},
        {"diff_slot_or_bitemporal", "The TLS certificate expires on 2027-01-15.", "The TLS cipher suite is AES-256-GCM.", 0,
         "tls.expiry", "2027-01-15", +1, INT64_MIN, INT64_MAX, "tls.cipher", "aes_256_gcm", +1, INT64_MIN, INT64_MAX},
        {"diff_slot_or_bitemporal", "In 2023, the model used FP16 weights.", "In 2026, the model uses Q4_K weights.", 0,
         "model.quant", "fp16", +1, Y2023_S, Y2023_E, "model.quant", "q4_k", +1, Y2026_S, Y2026_E},
    };

    int32_t yes_id = lila_asi_tok_find_id(qwen.tok, " Yes", 4);
    int32_t no_id  = lila_asi_tok_find_id(qwen.tok, " No", 3);
    if (yes_id < 0) yes_id = lila_asi_tok_find_id(qwen.tok, "Yes", 3);
    if (no_id  < 0) no_id  = lila_asi_tok_find_id(qwen.tok, "No", 2);
    CHECK(yes_id >= 0 && no_id >= 0, "find Yes/No token IDs");

    Metrics trce_m{}, nli_m{};
    std::vector<std::string> trce_failures, nli_failures;
    struct CatStat { std::string name; int n = 0; int trce_ok = 0; int nli_ok = 0; };
    std::vector<CatStat> cat_stats;
    auto get_cat = [&](const std::string &cname) -> CatStat& {
        for (auto &c : cat_stats) if (c.name == cname) return c;
        cat_stats.push_back({cname, 0, 0, 0});
        return cat_stats.back();
    };

    double nli_total_ms = 0.0;
    int32_t saved_conf_slot_a = -1, saved_conf_slot_b = -1;

    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto &p = pairs[i];
        std::vector<double> va(d_v, 0.0), vb(d_v, 0.0);
        auto ka = center_norm(qwen.embed_raw(p.text_a, br, &va), mu);
        auto kb = center_norm(qwen.embed_raw(p.text_b, br, &vb), mu);

        int32_t sa = asi_mf_commit_slot(ctx, ka.data(), va.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
            ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0, t_now, p.from_a, p.until_a, -1, UINT64_MAX, nullptr);
        int32_t sb = asi_mf_commit_slot(ctx, kb.data(), vb.data(), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
            ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, 1.0, 0.9, 0.0, t_now, p.from_b, p.until_b, -1, UINT64_MAX, nullptr);
        CHECK(sa >= 0 && sb >= 0, "commit NLI pair slots");

        uint8_t sha_sa[32], sha_va[32], sha_sb[32], sha_vb[32];
        sha256_str(p.slot_a, sha_sa); sha256_str(p.val_a, sha_va);
        sha256_str(p.slot_b, sha_sb); sha256_str(p.val_b, sha_vb);
        CHECK(asi_mf_set_slot_proposition(ctx, sa, sha_sa, sha_va, p.pol_a) == 0, "set prop a");
        CHECK(asi_mf_set_slot_proposition(ctx, sb, sha_sb, sha_vb, p.pol_b) == 0, "set prop b");

        int trce_pred = 0;
        double trce_e = asi_mf_trce_conflict_v2(ctx, sa, sb, &trce_pred);
        (void)trce_e;
        if (i == 0) { saved_conf_slot_a = sa; saved_conf_slot_b = sb; }

        if (p.expected_conflict == 1 && trce_pred == 1) trce_m.tp++;
        else if (p.expected_conflict == 0 && trce_pred == 1) { trce_m.fp++; trce_failures.push_back(p.category + ": FP on " + p.text_a); }
        else if (p.expected_conflict == 0 && trce_pred == 0) trce_m.tn++;
        else { trce_m.fn++; trce_failures.push_back(p.category + ": FN on " + p.text_a); }

        double ly = 0, ln = 0, pms = 0;
        qwen.probe_nli_logits(p.text_a, p.text_b, yes_id, no_id, ly, ln, pms);
        nli_total_ms += pms;
        int nli_pred = (ly > ln) ? 1 : 0;

        if (p.expected_conflict == 1 && nli_pred == 1) nli_m.tp++;
        else if (p.expected_conflict == 0 && nli_pred == 1) {
            nli_m.fp++;
            nli_failures.push_back("[" + p.category + "] FP: '" + p.text_a + "' vs '" + p.text_b + "' (Yes=" + std::to_string(ly) + ", No=" + std::to_string(ln) + ")");
        }
        else if (p.expected_conflict == 0 && nli_pred == 0) nli_m.tn++;
        else {
            nli_m.fn++;
            nli_failures.push_back("[" + p.category + "] FN: '" + p.text_a + "' vs '" + p.text_b + "' (Yes=" + std::to_string(ly) + ", No=" + std::to_string(ln) + ")");
        }

        auto &cs = get_cat(p.category);
        cs.n++;
        if (trce_pred == p.expected_conflict) cs.trce_ok++;
        if (nli_pred == p.expected_conflict) cs.nli_ok++;
    }

    std::cout << "[RM-05] Factored TR-CE v2: P=" << trce_m.precision() << " R=" << trce_m.recall() << " F1=" << trce_m.f1() << "\n";
    std::cout << "[RM-05] Qwen3.5 NLI Probe: P=" << nli_m.precision() << " R=" << nli_m.recall() << " F1=" << nli_m.f1()
              << " avg_ms=" << (nli_total_ms / pairs.size()) << "\n";

    /* =========================================================================
     * 3. ASIMF002 Persistence Lockstep (0x0A) + Tamper + Cold Reload + Phase B Gate
     * ========================================================================= */
    std::string asi_path = std::string(kTmpDir) + "/phase_c_state.asi";
    std::string tamper_path = std::string(kTmpDir) + "/phase_c_tampered.asi";
    CHECK(asi_mf_pack_asi_v2(ctx, asi_path.c_str(), 0) == 0, "pack ASIMF002 with 0x0A");

    /* Tamper test: flip byte near the end of MEMORY_FABRIC section (inside 0x0A) */
    {
        std::ifstream ifs(asi_path, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t fsz = raw.size();
        CHECK(fsz > 8192, "packed asi size");
        raw[fsz - 5000] ^= 0x5Au;
        std::ofstream ofs(tamper_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    AsiMfContext *tampered_ctx = nullptr;
    CHECK(asi_mf_load_asi_v2(tamper_path.c_str(), &tampered_ctx, err, sizeof(err)) != 0 && tampered_ctx == nullptr,
          "tampered 0x0A ASIMF002 must fail closed");

    AsiMfContext *rel = nullptr;
    CHECK(asi_mf_load_asi_v2(asi_path.c_str(), &rel, err, sizeof(err)) == 0 && rel != nullptr, "cold reload ASIMF002");
    uint8_t sha_orig[32], sha_rel[32];
    asi_mf_bank_sha256(ctx, sha_orig);
    asi_mf_bank_sha256(rel, sha_rel);
    CHECK(std::memcmp(sha_orig, sha_rel, 32) == 0, "cold reload bank_sha256 bitwise match");

    uint32_t nu_ul = 0, ns_ul = 0, na_ul = 0;
    CHECK(asi_mf_ella_get_evidence_stats(rel, s_unlinked, &nu_ul, &ns_ul, &na_ul) == 0, "get stats unlinked");
    CHECK(nu_ul == 12 && ns_ul == 12 && na_ul == 12, "cold reload unlinked stats preserved");

    /* Phase B Native Neural Readout Gating on Cold-Reloaded State */
    uint32_t fl_ul = 0, st_ul_rel = 0; double conf_ul = 0;
    CHECK(asi_mf_get_slot_epistemic(rel, s_unlinked, &fl_ul, nullptr, nullptr, &conf_ul, nullptr, nullptr, nullptr, &st_ul_rel, nullptr) == 0, "epistemic unlinked");
    CHECK(st_ul_rel == ASI_MF_ELLA_UNVERIFIED, "cold-reloaded 12x unlinked rumor stays UNVERIFIED");

    uint32_t fl_in = 0, st_in_rel = 0;
    CHECK(asi_mf_get_slot_epistemic(rel, s_indep, &fl_in, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &st_in_rel, nullptr) == 0, "epistemic indep");
    CHECK(st_in_rel == ASI_MF_ELLA_CORROBORATED, "cold-reloaded 3x indep stays CORROBORATED");

    std::vector<float> readout_embds(br->hdr.max_mem_tokens * br->hdr.d_out, 0.0f);
    uint32_t n_tok_ul = 0, n_tok_in = 0;
    double alpha_ul = 0.0, alpha_in = 0.0;
    CHECK(asi_mf_readout_multi_slot(rel, br, &s_unlinked, 1, t_now, 0.0, -1.0,
          readout_embds.data(), br->hdr.max_mem_tokens, &n_tok_ul, &alpha_ul) == 0, "readout unlinked");
    CHECK(asi_mf_readout_multi_slot(rel, br, &s_indep, 1, t_now, 0.0, -1.0,
          readout_embds.data(), br->hdr.max_mem_tokens, &n_tok_in, &alpha_in) == 0, "readout indep");
    CHECK(alpha_ul < alpha_in && alpha_ul < 0.80 && alpha_in > 0.85,
          "Phase B readout alpha must gate unlinked rumor below corroborated fact");

    /* Verify conflicted slot is suppressed in recall with enforce_conflict_mode=1 */
    uint32_t fl_ca = 0;
    CHECK(asi_mf_get_slot_epistemic(rel, saved_conf_slot_a, &fl_ca, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == 0, "epistemic conf_a");
    CHECK((fl_ca & ASI_MF_SLOT_CONFLICT_MODE) != 0u, "cold-reloaded conflict flag preserved");

    auto q_conf = center_norm(qwen.embed_raw(pairs[0].text_a), mu);
    int32_t rec_idx[4] = {-1}; double rec_sc[4] = {0}; std::vector<double> v_blend(d_v, 0.0); uint32_t rec_cnt = 0;
    CHECK(asi_mf_recall(rel, q_conf.data(), 0xFFu, 0xFFu, t_now, 1, 1, 0.0, 0.0, 0.0, 1,
          rec_idx, rec_sc, v_blend.data(), &rec_cnt) == 0, "recall conflict-gated");
    /* Neither saved_conf_slot_a nor saved_conf_slot_b may be returned when enforce_conflict_mode=1 */
    for (uint32_t r = 0; r < rec_cnt; ++r) {
        CHECK(rec_idx[r] != saved_conf_slot_a && rec_idx[r] != saved_conf_slot_b,
              "conflicted slots must be blocked by enforce_conflict_mode=1");
    }

    std::cout << "[PHASE_B_GATE] alpha_unlinked_rumor=" << alpha_ul << " alpha_corroborated=" << alpha_in
              << " conflict_flag_preserved=1\n";

    /* Write JSON results */
    std::ofstream jf(kOutJson);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n";
    jf << "  \"rm04_rumor_filter\": {\n";
    jf << "    \"tau_corr\": " << tau_corr << ",\n";
    jf << "    \"linked_12x\": {\"m_prov\": " << lk_prov << ", \"m_spec\": " << lk_spec << ", \"m_eff\": " << lk_eff << ", \"status\": " << lk_st << "},\n";
    jf << "    \"unlinked_12x\": {\"m_prov\": " << ul_prov << ", \"m_spec\": " << ul_spec << ", \"m_eff\": " << ul_eff << ", \"status\": " << ul_st << "},\n";
    jf << "    \"independent_3x_dual_assessor\": {\"m_prov\": " << in_prov << ", \"m_spec\": " << in_spec << ", \"m_eff\": " << in_eff << ", \"status\": " << in_st << "},\n";
    jf << "    \"independent_3x_single_assessor\": {\"m_prov\": " << sa_prov << ", \"m_spec\": " << sa_spec << ", \"m_eff\": " << sa_eff << ", \"status\": " << sa_st << "}\n";
    jf << "  },\n";
    jf << "  \"rm05_contradiction_detector\": {\n";
    jf << "    \"n_pairs\": " << pairs.size() << ",\n";
    jf << "    \"factored_trce_v2\": {\"tp\": " << trce_m.tp << ", \"fp\": " << trce_m.fp << ", \"tn\": " << trce_m.tn << ", \"fn\": " << trce_m.fn
       << ", \"precision\": " << trce_m.precision() << ", \"recall\": " << trce_m.recall() << ", \"f1\": " << trce_m.f1() << "},\n";
    jf << "    \"qwen35_single_pass_nli\": {\"tp\": " << nli_m.tp << ", \"fp\": " << nli_m.fp << ", \"tn\": " << nli_m.tn << ", \"fn\": " << nli_m.fn
       << ", \"precision\": " << nli_m.precision() << ", \"recall\": " << nli_m.recall() << ", \"f1\": " << nli_m.f1()
       << ", \"avg_ms_per_pair\": " << (nli_total_ms / pairs.size()) << "},\n";
    jf << "    \"by_category\": [\n";
    for (size_t i = 0; i < cat_stats.size(); ++i) {
        const auto &c = cat_stats[i];
        jf << "      {\"category\": " << json_esc(c.name) << ", \"n\": " << c.n
           << ", \"trce_v2_acc\": " << (static_cast<double>(c.trce_ok) / c.n)
           << ", \"qwen35_nli_acc\": " << (static_cast<double>(c.nli_ok) / c.n) << "}"
           << (i + 1 < cat_stats.size() ? "," : "") << "\n";
    }
    jf << "    ],\n";
    jf << "    \"qwen35_nli_failures\": [\n";
    for (size_t i = 0; i < nli_failures.size(); ++i) {
        jf << "      " << json_esc(nli_failures[i]) << (i + 1 < nli_failures.size() ? "," : "") << "\n";
    }
    jf << "    ]\n";
    jf << "  },\n";
    jf << "  \"persistence_and_phase_b_gate\": {\n";
    jf << "    \"cold_reload_sha256_match\": true,\n";
    jf << "    \"tamper_0x0a_rejected\": true,\n";
    jf << "    \"alpha_unlinked_rumor\": " << alpha_ul << ",\n";
    jf << "    \"alpha_corroborated\": " << alpha_in << ",\n";
    jf << "    \"conflict_mode_recall_blocked\": true\n";
    jf << "  }\n";
    jf << "}\n";

    asi_mf_destroy(rel);
    asi_mf_destroy(ctx);
    asi_mf_bridge_free(br);
    std::cout << "PHASE_C_EPISTEMIC_ALL_PASS\n";
    return 0;
}
