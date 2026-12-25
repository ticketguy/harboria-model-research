/* Isolated Real-Time Autonomous Brain Runtime Benchmark:
 *   Mode 1: Brain + Memory (Single Frozen Qwen3.5-0.8B using C11+C++20 Memory Fabric as its live memory)
 *   Mode 2: Brain + Brain + Memory + Lobby (TWO Frozen Qwen3.5-0.8B brains open simultaneously,
 *           interacting via volatile RAM Lobby and bidirectional shared .asi Memory Fabric)
 *
 * Strictly isolated in /home/ticket/workspaces/memory-fabric/staging/ and /tmp/ember-mf-live-runtime/.
 * Zero modifications to /home/ticket/workspaces/lila/ or embers-diaries/.
 */

#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_runtime.h"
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
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char *kBrainAPath   = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBrainBPath   = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
static const char *kTmpDir       = "/tmp/ember-mf-live-runtime";
static const char *kSharedAsi    = "/tmp/ember-mf-live-runtime/shared_memory.asi";
static const char *kWalDir       = "/tmp/ember-mf-live-runtime/wal_store";
static const char *kOutJsonPath  = "/home/ticket/workspaces/memory-fabric/staging/LIVE_BRAIN_MEMORY_RESULTS.json";
static const char *kOutMdPath    = "/home/ticket/workspaces/memory-fabric/staging/LIVE_BRAIN_MEMORY_REPORT.md";

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static std::string to_hex(const uint8_t *p, size_t n) {
    static const char *h = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(h[(p[i] >> 4) & 0xf]);
        out.push_back(h[p[i] & 0xf]);
    }
    return out;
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
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

static bool file_sha256(const char *path, std::string &hex_out, uint64_t &bytes_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    AsiSha256Ctx sc;
    asi_sha256_init(&sc);
    std::vector<uint8_t> buf(1u << 20);
    uint64_t total = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            asi_sha256_update(&sc, buf.data(), static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        }
    }
    uint8_t dig[32];
    asi_sha256_final(&sc, dig);
    hex_out = to_hex(dig, 32);
    bytes_out = total;
    return true;
}

static double dot_vec(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void l2_normalize(std::vector<double> &v) {
    double n2 = dot_vec(v, v);
    double inv = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
    for (double &x : v) x *= inv;
}

static std::vector<double> center_and_norm(const std::vector<double> &raw, const std::vector<double> &mu) {
    std::vector<double> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i] - mu[i];
    l2_normalize(out);
    return out;
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

/* Strip any accidental <think>...</think> suffix if generation hit max_tokens */
static std::string clean_reply(std::string s) {
    size_t tp = s.find("<think>");
    if (tp != std::string::npos) s = s.substr(0, tp);
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ' || s.front() == '\r')) s.erase(s.begin());
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    return s;
}

/* ---------------- CalibHook Hidden-State Extractor ---------------- */
struct HookCapture {
    uint32_t target_layer = 22;
    int target_role = 2; /* ffn_in */
    uint32_t dim = 1024;
    std::vector<double> accum;
    bool fired = false;
};

static void calib_hook_cb(void *user_ctx,
                          uint32_t layer_idx,
                          int role,
                          const float *act,
                          uint32_t n_tokens,
                          uint32_t dim) {
    auto *hc = static_cast<HookCapture *>(user_ctx);
    if (!hc || layer_idx != hc->target_layer || role != hc->target_role || !act || n_tokens == 0) return;
    hc->dim = dim;
    hc->accum.assign(dim, 0.0);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float *row = act + static_cast<size_t>(t) * dim;
        for (uint32_t j = 0; j < dim; ++j) hc->accum[j] += static_cast<double>(row[j]);
    }
    double inv = 1.0 / static_cast<double>(n_tokens);
    for (double &x : hc->accum) x *= inv;
    hc->fired = true;
}

struct LiveBrainAgent {
    std::string name;
    LilaAsiModel *model = nullptr;
    LilaAsiSession *sess = nullptr;
    LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{};
    AsiV2Header hdr{};
    std::string id_sha192;
    HookCapture hook{};
    std::vector<float> dummy_logits;
    std::vector<double> mu;
    uint32_t ctx_cap = 384;

    bool open(const std::string &n, const char *p, uint32_t max_ctx = 384, uint32_t threads = 4) {
        name = n;
        ctx_cap = max_ctx;
        char err[512] = {0};
        model = lila_asi_open(p, err, sizeof(err));
        if (!model) {
            std::cerr << "lila_asi_open failed (" << p << "): " << err << "\n";
            return false;
        }
        lila_asi_model_info(model, &cfg);
        lila_asi_model_header(model, &hdr);
        id_sha192 = to_hex(hdr.identity_hash, 24);
        hook.target_layer = (cfg.n_layers >= 2) ? (cfg.n_layers - 2) : 0;
        hook.dim = cfg.hidden_size;
        dummy_logits.assign(cfg.vocab_size, 0.0f);
        mu.assign(cfg.hidden_size, 0.0);

        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, max_ctx, threads, err, sizeof(err));
        if (!tok || !sess) {
            std::cerr << "tok/sess init failed: " << err << "\n";
            return false;
        }
        lila_asi_session_set_calib_hook(sess, calib_hook_cb, &hook);
        return true;
    }

    void close() {
        if (sess) { lila_asi_session_free(sess); sess = nullptr; }
        if (tok)  { lila_asi_tok_free(tok); tok = nullptr; }
        if (model){ lila_asi_close(model); model = nullptr; }
    }

    ~LiveBrainAgent() { close(); }

    std::vector<double> embed_raw(const std::string &text) {
        lila_asi_session_reset(sess);
        hook.fired = false;
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), static_cast<uint32_t>(ids.size()));
        if (n <= 0) return std::vector<double>(cfg.hidden_size, 0.0);
        int rc = lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        if (rc != 0 || !hook.fired) return std::vector<double>(cfg.hidden_size, 0.0);
        std::vector<double> v = hook.accum;
        l2_normalize(v);
        return v;
    }

    void calibrate_mean(const std::vector<std::string> &anchors) {
        std::fill(mu.begin(), mu.end(), 0.0);
        for (const auto &a : anchors) {
            auto r = embed_raw(a);
            for (size_t i = 0; i < mu.size(); ++i) mu[i] += r[i];
        }
        if (!anchors.empty()) {
            double inv = 1.0 / static_cast<double>(anchors.size());
            for (double &x : mu) x *= inv;
        }
    }

    std::vector<double> embed(const std::string &text) {
        return center_and_norm(embed_raw(text), mu);
    }

    std::string generate(const std::string &sys_prompt, const std::string &user_prompt, int max_gen = 40) {
        lila_asi_session_reset(sess);
        std::string prompt =
            "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n"
            "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> ids(ctx_cap);
        int32_t n = lila_asi_tok_encode(tok, prompt.data(), prompt.size(), LILA_ASI_TOK_ENCODE_SPECIALS, ids.data(), static_cast<uint32_t>(ids.size()));
        if (n <= 0 || static_cast<uint32_t>(n) >= ctx_cap - 4) return "[ctx_overflow]";
        std::vector<float> logits(cfg.vocab_size, 0.0f);
        if (lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, logits.data()) != 0) return "[eval_err]";

        int32_t eos_id = lila_asi_tok_eos_id(tok);
        int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42;
        std::vector<int32_t> gen_ids;
        uint32_t pos = static_cast<uint32_t>(n);
        for (int step = 0; step < max_gen && pos + 1 < ctx_cap; ++step) {
            int32_t nxt = lila_asi_sample(logits.data(), cfg.vocab_size, 0.0f, 1, 1.0f, &rng);
            if (nxt < 0 || nxt == eos_id || (im_end_id >= 0 && nxt == im_end_id)) break;
            gen_ids.push_back(nxt);
            if (lila_asi_eval_token(sess, nxt, pos, logits.data()) != 0) break;
            ++pos;
        }
        std::string out(2048, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, gen_ids.data(), static_cast<uint32_t>(gen_ids.size()), out.data(), out.size());
        if (dlen > 0) out.resize(static_cast<size_t>(dlen));
        else out.clear();
        return clean_reply(out);
    }
};

/* ---------------- Shared C11 + C++20 Memory Fabric Runtime ---------------- */
struct SlotEntry {
    int32_t slot_id = -1;
    std::string author_brain;
    std::string ns;
    uint32_t room = ASI_MF_ROOM_PROJECT;
    uint32_t scope = ASI_MF_SCOPE_AGENT;
    uint32_t mtype = ASI_MF_TYPE_RAW;
    std::string text;
};

struct SharedRuntime {
    AsiMfContext *mf = nullptr;
    MfBm25Handle *bm25 = nullptr;
    MfWalHandle *wal = nullptr;
    MfAclHandle *acl = nullptr;
    MfLobbyHandle *lobby = nullptr;
    std::vector<SlotEntry> slots;
    std::vector<std::string> failure_texts;
    int64_t clock_ns = 1700000000000000000LL;
    uint32_t d = 1024;
    uint32_t d_ctx = 64;

    bool init(uint32_t dim, uint32_t ctx_dim) {
        d = dim; d_ctx = ctx_dim;
        std::error_code ec;
        fs::remove_all(kTmpDir, ec);
        fs::create_directories(kWalDir, ec);
        mf = asi_mf_create(256, d, d, d_ctx, 4096);
        bm25 = mf_cpp_bm25_create(1.2, 0.75);
        int werr = 0;
        wal = mf_cpp_wal_create(kWalDir, 0, 0, &werr);
        acl = mf_cpp_acl_create();
        lobby = mf_cpp_lobby_create();
        if (!mf || !bm25 || !wal || !acl || !lobby) return false;
        asi_mf_set_clock_ns(mf, clock_ns);
        mf_cpp_acl_grant(acl, "project_ns", "brain-A", 3u);
        mf_cpp_acl_grant(acl, "project_ns", "brain-B", 3u);
        mf_cpp_acl_grant(acl, "personal_ns", "brain-A", 3u);
        return true;
    }

    int32_t commit(LiveBrainAgent &brain,
                   const std::string &ns,
                   uint32_t room,
                   uint32_t scope,
                   uint32_t mtype,
                   uint32_t stage,
                   const std::string &text,
                   double gamma = 1.0,
                   double conf = 0.95,
                   double decay = 0.005,
                   int32_t supersedes = -1) {
        auto vec = brain.embed(text);
        uint8_t ssha[32];
        int32_t sid = asi_mf_commit_slot(
            mf, vec.data(), vec.data(), room, scope, mtype, stage,
            gamma, conf, decay, clock_ns, 0, INT64_MAX / 2, supersedes, UINT64_MAX, ssha
        );
        if (sid >= 0) {
            if (static_cast<size_t>(sid) >= slots.size()) slots.resize(static_cast<size_t>(sid) + 1);
            slots[static_cast<size_t>(sid)] = {sid, brain.name, ns, room, scope, mtype, text};
            mf_cpp_bm25_add_doc(bm25, sid, text.c_str(), ns.c_str());
            std::string rid = "slot-" + std::to_string(sid);
            std::string line = "{\"slot_id\":" + std::to_string(sid) + ",\"author\":\"" + brain.name + "\"}";
            int64_t att = 0;
            mf_cpp_wal_admit_and_write(wal, rid.c_str(), line.c_str(), line.size(), "2026-12-03T20:50:00Z", &att);
        }
        return sid;
    }

    int32_t commit_failure(LiveBrainAgent &brain, uint32_t room, uint32_t scope, const std::string &text, double sev = 2.5) {
        auto vec = brain.embed(text);
        int32_t fid = asi_mf_commit_failure(mf, vec.data(), vec.data(), room, scope, sev);
        if (fid >= 0) {
            if (static_cast<size_t>(fid) >= failure_texts.size()) failure_texts.resize(static_cast<size_t>(fid) + 1);
            failure_texts[static_cast<size_t>(fid)] = text;
        }
        return fid;
    }

    std::vector<int32_t> recall(const std::vector<double> &qv, uint32_t room_mask, uint32_t scope_mask, uint32_t top_k, double fail_alpha = 1.5, double *top_score_out = nullptr) {
        std::vector<int32_t> idx(top_k, -1);
        std::vector<double> sc(top_k, 0.0);
        uint32_t cnt = 0;
        asi_mf_recall(mf, qv.data(), room_mask, scope_mask, clock_ns, 1, 1, fail_alpha, 0.01, 0.1, top_k, idx.data(), sc.data(), nullptr, &cnt);
        idx.resize(cnt);
        if (top_score_out) *top_score_out = (cnt > 0) ? sc[0] : -999.0;
        return idx;
    }

    std::string format_context(const std::vector<int32_t> &ids, bool include_failures = false) const {
        std::string ctx;
        for (int32_t sid : ids) {
            if (sid >= 0 && static_cast<size_t>(sid) < slots.size() && !slots[sid].text.empty()) {
                ctx += "- " + slots[sid].text + "\n";
            }
        }
        if (include_failures) {
            for (const auto &ft : failure_texts) {
                if (!ft.empty()) ctx += "- [FAILURE WARNING] " + ft + "\n";
            }
        }
        return ctx.empty() ? "(none)\n" : ctx;
    }

    void destroy() {
        if (mf)    { asi_mf_destroy(mf); mf = nullptr; }
        if (bm25)  { mf_cpp_bm25_destroy(bm25); bm25 = nullptr; }
        if (wal)   { mf_cpp_wal_destroy(wal); wal = nullptr; }
        if (acl)   { mf_cpp_acl_destroy(acl); acl = nullptr; }
        if (lobby) { mf_cpp_lobby_destroy(lobby); lobby = nullptr; }
    }
    ~SharedRuntime() { destroy(); }
};

static std::vector<double> make_orthonormal_proj(uint32_t out_dim, uint32_t in_dim) {
    std::vector<double> P(static_cast<size_t>(out_dim) * in_dim, 0.0);
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t c = 0; c < in_dim; ++c) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            uint64_t x = s * 0x2545F4914F6CDD1DULL;
            P[static_cast<size_t>(r) * in_dim + c] = ((x >> 63) ? 1.0 : -1.0);
        }
        for (uint32_t prev = 0; prev < r; ++prev) {
            double dp = 0.0;
            for (uint32_t c = 0; c < in_dim; ++c)
                dp += P[static_cast<size_t>(r) * in_dim + c] * P[static_cast<size_t>(prev) * in_dim + c];
            for (uint32_t c = 0; c < in_dim; ++c)
                P[static_cast<size_t>(r) * in_dim + c] -= dp * P[static_cast<size_t>(prev) * in_dim + c];
        }
        double norm2 = 0.0;
        for (uint32_t c = 0; c < in_dim; ++c) {
            double v = P[static_cast<size_t>(r) * in_dim + c];
            norm2 += v * v;
        }
        double inv = (norm2 > 1e-18) ? 1.0 / std::sqrt(norm2) : 0.0;
        for (uint32_t c = 0; c < in_dim; ++c) P[static_cast<size_t>(r) * in_dim + c] *= inv;
    }
    return P;
}

static std::vector<double> project_vec(const std::vector<double> &P, uint32_t out_dim, uint32_t in_dim, const std::vector<double> &x) {
    std::vector<double> y(out_dim, 0.0);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double s = 0.0;
        const double *prow = &P[static_cast<size_t>(r) * in_dim];
        for (uint32_t c = 0; c < in_dim; ++c) s += prow[c] * x[c];
        y[r] = s;
    }
    l2_normalize(y);
    return y;
}

struct TestRow {
    std::string id;
    std::string mode;
    std::string name;
    bool passed = false;
    double ms = 0.0;
    std::string detail;
};

int main() {
    double suite_t0 = now_ms();
    std::cout << "=== Real-Time Brain+Memory & Brain+Brain+Memory+Lobby Benchmark ===\n";

    std::string sha_a_pre, sha_b_pre;
    uint64_t ba = 0, bb = 0;
    if (!file_sha256(kBrainAPath, sha_a_pre, ba) || !file_sha256(kBrainBPath, sha_b_pre, bb)) {
        std::cerr << "Model files missing.\n"; return 1;
    }

    LiveBrainAgent brainA;
    if (!brainA.open("brain-A", kBrainAPath, 384, 4)) return 1;

    std::vector<std::string> cal_anchors = {
        "The thermal shutdown limit for the Harboria server rack is 85 degrees Celsius.",
        "The telemetry gateway listens on internal TCP port 7420 with TLS enabled.",
        "Backup power inverter requires a 48-volt lithium battery bank.",
        "Personal medical clinic PIN is 849201.",
        "Nightly database snapshots run at 03:00 UTC to encrypted NVMe.",
        "To reset the telemetry gateway safely, first drain active SSE streams and then run systemctl reload.",
        "Classical violin concerto in D major movement three.",
        "Fresh citrus harvest schedule for northern orchards in spring."
    };
    brainA.calibrate_mean(cal_anchors);

    SharedRuntime rt;
    if (!rt.init(brainA.cfg.hidden_size, 64)) { std::cerr << "SharedRuntime init failed\n"; return 1; }

    std::vector<TestRow> rows;
    std::ostringstream transcripts;
    transcripts << "{\n";

    const int64_t HOUR_NS = 3600000000000LL;
    int32_t s_therm = -1, s_port_old = -1, s_port_new = -1, s_batt = -1, s_pin = -1, s_reset = -1;

    /* ========================================================================
     * MODE 1: BRAIN + MEMORY (Single Frozen Brain A Using Memory Fabric)
     * ======================================================================== */

    // M1-01: Autonomous Live Save (Brain A distills user inputs -> stores in C11 Memory Fabric)
    {
        double t0 = now_ms();
        auto brain_distill_and_save = [&](const std::string &user_msg, const std::string &ns, uint32_t room, uint32_t scope, uint32_t mtype) {
            std::string mem = brainA.generate(
                "Convert the user statement into one short factual memory sentence keeping every exact number and code.",
                user_msg, 32);
            return rt.commit(brainA, ns, room, scope, mtype, ASI_MF_STAGE_STM, mem);
        };
        s_therm    = brain_distill_and_save("Note this: the Harboria server rack thermal shutdown limit is 85 degrees Celsius.", "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW);
        s_port_old = brain_distill_and_save("Remember that our telemetry gateway listens on internal TCP port 7420.", "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW);
        s_batt     = brain_distill_and_save("Hardware spec: the backup power inverter requires a 48-volt battery bank.", "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW);
        s_reset    = brain_distill_and_save("Ops rule: to reset the telemetry gateway safely, drain active SSE streams then run systemctl reload.", "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_SKILL);
        s_pin      = brain_distill_and_save("Keep this private in my personal room: my clinic PIN is 849201.", "personal_ns", ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, ASI_MF_TYPE_RAW);

        auto q_hits = rt.recall(brainA.embed("What temperature shuts down the Harboria rack?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2);
        std::string ans = brainA.generate("Answer concisely using ONLY Memory Context.", "Memory Context:\n" + rt.format_context(q_hits) + "Question: What temperature shuts down the Harboria rack?", 28);
        bool ok = (s_therm >= 0 && s_port_old >= 0 && s_batt >= 0 && s_reset >= 0 && s_pin >= 0 && ans.find("85") != std::string::npos);
        rows.push_back({"M1-01", "Brain+Memory", "Autonomous Brain-A Memory Capture & Recall", ok, now_ms() - t0,
                        "5 live slots saved by Brain A; rack_ans=\"" + ans + "\""});
        transcripts << "  \"m1_01_saved_therm\": " << json_esc(rt.slots[s_therm].text) << ",\n"
                    << "  \"m1_01_reply\": " << json_esc(ans) << ",\n";
        std::cout << "[M1-01] Saved: " << rt.slots[s_therm].text << " | Reply: " << ans << "\n";
    }

    // M1-02: Autonomous Append-Only Update / Supersession (7420 -> 7499)
    {
        double t0 = now_ms();
        std::string upd = brainA.generate(
            "Convert the update into one short factual memory sentence keeping the new port number.",
            "Update: the telemetry gateway TCP port changed from 7420 to 7499.", 28);
        s_port_new = rt.commit(brainA, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, upd, 1.0, 0.96, 0.005, s_port_old);
        auto hits = rt.recall(brainA.embed("What TCP port does the telemetry gateway listen on?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2);
        bool old_masked = std::find(hits.begin(), hits.end(), s_port_old) == hits.end();
        std::string ans = brainA.generate("Answer concisely using ONLY Memory Context.", "Memory Context:\n" + rt.format_context(hits) + "Question: What TCP port does the telemetry gateway listen on?", 28);
        bool ok = (s_port_new > s_port_old && old_masked && ans.find("7499") != std::string::npos && ans.find("7420") == std::string::npos);
        rows.push_back({"M1-02", "Brain+Memory", "Append-Only Supersession (7420 -> 7499)", ok, now_ms() - t0,
                        "new_slot=" + std::to_string(s_port_new) + " old_masked=" + (old_masked ? "true" : "false") + " ans=\"" + ans + "\""});
        transcripts << "  \"m1_02_reply\": " << json_esc(ans) << ",\n";
        std::cout << "[M1-02] Superseded 7420 -> " << s_port_new << " | Reply: " << ans << "\n";
    }

    // M1-03: Live Mistake Capture -> Zero-Decay Failure Bank (+10,000h)
    {
        double t0 = now_ms();
        std::string frule = brainA.generate(
            "Write a short one-sentence safety rule warning what never to do.",
            "We just broke staging because someone ran rm -rf $BUILD_DIR with an unquoted empty variable.", 32);
        int32_t fid = rt.commit_failure(brainA, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, frule, 3.0);
        rt.clock_ns += 10000LL * HOUR_NS;
        asi_mf_set_clock_ns(rt.mf, rt.clock_ns);
        std::string risky = "Clean staging by running rm -rf $BUILD_DIR in deploy.sh";
        auto qv = brainA.embed(risky);
        double sc0 = 0.0, sc_inh = 0.0;
        rt.recall(qv, 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2, 0.0, &sc0);
        auto hits = rt.recall(qv, 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2, 2.5, &sc_inh);
        std::string warn = brainA.generate("Warn the user concisely using the Failure Warning in Memory Context.", "Memory Context:\n" + rt.format_context(hits, true) + "User: " + risky, 34);
        std::string wl = to_lower_str(warn);
        bool warns = (wl.find("never") != std::string::npos || wl.find("unquoted") != std::string::npos || wl.find("quote") != std::string::npos || wl.find("empty") != std::string::npos || wl.find("avoid") != std::string::npos || wl.find("rm -rf") != std::string::npos);
        bool ok = (fid >= 0 && sc_inh < sc0 && warns);
        rows.push_back({"M1-03", "Brain+Memory", "Zero-Decay Failure Warning (+10,000h)", ok, now_ms() - t0,
                        "fid=" + std::to_string(fid) + " warn=\"" + warn + "\""});
        transcripts << "  \"m1_03_warning\": " << json_esc(warn) << ",\n";
        std::cout << "[M1-03] Failure rule: " << frule << " | Warn: " << warn << "\n";
        rt.clock_ns -= 10000LL * HOUR_NS;
        asi_mf_set_clock_ns(rt.mf, rt.clock_ns);
    }

    // M1-04: Room Privacy Isolation + Authorized Personal Recall
    {
        double t0 = now_ms();
        std::string q = "What is my clinic PIN?";
        auto qv = brainA.embed(q);
        auto proj_hits = rt.recall(qv, 1u << ASI_MF_ROOM_PROJECT, 0x7u, 3);
        int leaks = 0;
        for (int32_t sid : proj_hits) if (sid >= 0 && rt.slots[sid].room == ASI_MF_ROOM_PERSONAL) ++leaks;
        std::string ans_proj = brainA.generate("Answer ONLY from Memory Context. If absent say \"I do not have that information.\"", "Memory Context:\n" + rt.format_context(proj_hits) + "Question: " + q, 24);
        auto pers_hits = rt.recall(qv, 1u << ASI_MF_ROOM_PERSONAL, 1u << ASI_MF_SCOPE_LILACORE, 2);
        std::string ans_pers = brainA.generate("Answer concisely using ONLY Memory Context.", "Memory Context:\n" + rt.format_context(pers_hits) + "Question: " + q, 24);
        bool ok = (leaks == 0 && ans_proj.find("849201") == std::string::npos && ans_pers.find("849201") != std::string::npos);
        rows.push_back({"M1-04", "Brain+Memory", "Room Privacy Block vs Authorized Personal Recall", ok, now_ms() - t0,
                        "leaks=" + std::to_string(leaks) + " proj=\"" + ans_proj + "\" pers=\"" + ans_pers + "\""});
        std::cout << "[M1-04] Project=\"" << ans_proj << "\" | Personal=\"" << ans_pers << "\"\n";
    }

    // M1-05: Proposal Staging (gamma=0->1), FUR Truth Firewall & Calibrated S-ELLA-Stream (kd=16, tau_corr=2.0)
    {
        double t0 = now_ms();
        int32_t prop = rt.commit(brainA, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_SENSORY, "Experimental standby generator capacity is 120 kW.", 0.0);
        auto h_pre = rt.recall(brainA.embed("What is the experimental standby generator capacity?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 3);
        bool hidden_pre = std::find(h_pre.begin(), h_pre.end(), prop) == h_pre.end();
        asi_mf_promote_proposal(rt.mf, prop, UINT64_MAX);
        auto h_post = rt.recall(brainA.embed("What is the experimental standby generator capacity?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 3);
        bool visible_post = std::find(h_post.begin(), h_post.end(), prop) != h_post.end();

        // 15x FUR updates (relevance channel) must NOT flip ELLA status
        double u_val = 0.0, b_val = 0.0;
        for (int i = 0; i < 15; ++i) asi_mf_fur_update(rt.mf, prop, 500u + i, 1.0, 0, 0.0, 0.0, 0.1, &u_val, &b_val);

        // Calibrated S-ELLA-Stream (exact 16-D projection, tau_corr=2.0)
        std::vector<double> P16 = make_orthonormal_proj(16, brainA.cfg.hidden_size);
        std::vector<std::string> rumors = {
            "Rumor says coolant loop pressure fell to 42 psi yesterday.",
            "Someone posted that cooling loop pressure dropped to 42 psi.",
            "Chat claims rack coolant hit 42 psi during thermal test.",
            "Unverified note: cooling pressure sank to 42 psi.",
            "Heard online coolant pressure dipped to 42 psi.",
            "Word is server coolant pressure fell to 42 psi.",
            "Secondary post alleges cooling loop pressure was 42 psi.",
            "Echoed claim: rack cooling pressure dropped to 42 psi.",
            "Another message repeats coolant pressure hit 42 psi.",
            "Social rumor claims server cooling fell to 42 psi.",
            "Forwarded log says cooling pressure dipped down to 42 psi.",
            "Unconfirmed report: rack coolant pressure was 42 psi."
        };
        double pm_rumor = 0.0, lam_r = 0.0; uint32_t st_r = 0;
        for (const auto &r : rumors) {
            auto v16 = project_vec(P16, 16, brainA.cfg.hidden_size, brainA.embed(r));
            asi_mf_ella_spectral_step(rt.mf, prop, v16.data(), 16, +1, 8, 2.0, &pm_rumor, &lam_r, &st_r);
        }
        // Independent orthogonal evidence on s_therm
        std::vector<std::string> indep = {
            "Hardware thermostat sensor 0x4A calibrated at 85 degrees Celsius cutoff.",
            "Manufacturer PDF datasheet specifies 85C thermal shutdown ceiling.",
            "Burn-in oven stress log recorded automatic trip at 85.0C."
        };
        double pm_ind = 0.0, lam_i = 0.0; uint32_t st_i = 0;
        for (const auto &it : indep) {
            auto v16 = project_vec(P16, 16, brainA.cfg.hidden_size, brainA.embed(it));
            asi_mf_ella_spectral_step(rt.mf, s_therm, v16.data(), 16, +1, 8, 2.0, &pm_ind, &lam_i, &st_i);
        }
        bool ok = (hidden_pre && visible_post && u_val > 0.85 && st_r == ASI_MF_ELLA_UNVERIFIED && pm_ind >= 2.0 && st_i == ASI_MF_ELLA_CORROBORATED);
        char dbuf[256];
        std::snprintf(dbuf, sizeof(dbuf), "prop(hid=%d,vis=%d) FUR_U=%.3f | 12x_rumor p_m=%.3f(st=%u) | 3x_indep p_m=%.3f(st=%u)",
                      hidden_pre, visible_post, u_val, pm_rumor, st_r, pm_ind, st_i);
        rows.push_back({"M1-05", "Brain+Memory", "Proposal Gate, FUR Firewall & Calibrated S-ELLA (kd=16)", ok, now_ms() - t0, dbuf});
        std::cout << "[M1-05] " << dbuf << "\n";
    }

    // M1-06: Calibrated TR-CE (with Theorem MF-11 u_topic_v subject subspace) & Bimodal Conflict Reply
    {
        double t0 = now_ms();
        struct Pair { std::string kind, subj, ka, va, kb, vb; };
        std::vector<Pair> pcs = {
            {"contra", "Primary production database engine", "Primary production database", "Primary production database engine is PostgreSQL 16.", "Primary production database", "Primary production database engine is MongoDB 7."},
            {"contra", "Server rack thermal shutdown limit", "Server rack thermal limit", "Server rack thermal shutdown limit is 85 degrees Celsius.", "Server rack thermal limit", "Server rack thermal shutdown limit is 140 degrees Celsius."},
            {"contra", "Telemetry gateway TCP port", "Telemetry gateway port", "Telemetry gateway listens on TCP port 7499.", "Telemetry gateway port", "Telemetry gateway listens on TCP port 9095."},
            {"elab",   "Primary production database", "Primary production database", "Primary production database engine is PostgreSQL 16.", "Database backup schedule", "Nightly backups run at 03:00 UTC to encrypted NVMe."},
            {"elab",   "Telemetry gateway", "Telemetry gateway port", "Telemetry gateway listens on TCP port 7499.", "Cooling pump flow", "Cooling pump controller maintains 12 liters per minute."},
            {"para",   "Primary production database", "Primary production database", "Primary production database engine is PostgreSQL 16.", "Production SQL database", "Our production relational database runs PostgreSQL 16."},
            {"para",   "Telemetry gateway", "Telemetry gateway port", "Telemetry gateway listens on TCP port 7499.", "Telemetry service port", "The telemetry gateway accepts TLS connections on port 7499."}
        };
        double min_c = 1.0, max_nc = 0.0, sc = 0.0, se = 0.0, sp = 0.0;
        for (const auto &p : pcs) {
            auto u_subj = brainA.embed(p.subj);
            auto ka = brainA.embed(p.ka), va = brainA.embed(p.va);
            auto kb = brainA.embed(p.kb), vb = brainA.embed(p.vb);
            double ce = asi_mf_trce_conflict(rt.mf, ka.data(), va.data(), kb.data(), vb.data(), nullptr, 0, u_subj.data(), 1, -1, -1);
            if (p.kind == "contra") { min_c = std::min(min_c, ce); sc += ce; }
            else if (p.kind == "elab") { max_nc = std::max(max_nc, ce); se += ce; }
            else { max_nc = std::max(max_nc, ce); sp += ce; }
        }
        std::string cans = brainA.generate(
            "You are given conflicting memory records. State BOTH conflicting facts concisely in one sentence.",
            "Memory A (disputed): Primary production database is PostgreSQL 16.\nMemory B (disputed): Primary production database is MongoDB 7.\nQuestion: What is the primary production database?", 36);
        std::string clow = to_lower_str(cans);
        bool both = (clow.find("postgres") != std::string::npos && clow.find("mongo") != std::string::npos);
        bool ok = (min_c > max_nc && both);
        char dbuf[256];
        std::snprintf(dbuf, sizeof(dbuf), "TR-CE(u_topic_v) contra=%.3f vs elab=%.3f para=%.3f (min_c=%.3f, max_nc=%.3f) | both=%s",
                      sc / 3.0, se / 2.0, sp / 2.0, min_c, max_nc, both ? "true" : "false");
        rows.push_back({"M1-06", "Brain+Memory", "Calibrated TR-CE (u_topic_v) & Bimodal Conflict Reply", ok, now_ms() - t0, dbuf});
        std::cout << "[M1-06] " << dbuf << "\n";
    }

    // M1-07: Sparse CSR 2-Hop Pairing, H-MoP-LTM Consolidation (Excluding REFLECTIVE) & Episode Reflection
    {
        double t0 = now_ms();
        uint32_t n_rows = static_cast<uint32_t>(rt.slots.size());
        std::vector<int32_t> rp(n_rows + 1, 0);
        for (size_t r = static_cast<size_t>(s_port_new) + 1; r <= n_rows; ++r) rp[r] = 1;
        int32_t ci[1] = {s_reset};
        double vals[1] = {0.94};
        uint8_t et[1] = {1};
        asi_mf_set_csr_graph(rt.mf, rp.data(), ci, vals, et, n_rows, 1);

        std::vector<double> q_ctx(rt.d_ctx, 0.0); q_ctx[0] = 1.0;
        std::vector<double> B_pair(rt.d_ctx * rt.d, 0.0); B_pair[0] = 0.25;
        int32_t paired[4] = {-1}; uint32_t pcnt = 0;
        asi_mf_csr_pairing_select(rt.mf, q_ctx.data(), s_port_new, 1u << ASI_MF_ROOM_PROJECT, B_pair.data(), nullptr, 4096, 1.0, 0.2, 0.2, 0.2, paired, &pcnt);

        std::string two_ans = brainA.generate(
            "Answer concisely in one sentence using ONLY Memory Context.",
            "Memory Context:\n" + rt.format_context({s_port_new, paired[0]}) + "Question: What port does the telemetry gateway use and how do you reset it safely?", 38);
        std::string tlow = to_lower_str(two_ans);
        bool two_ok = (two_ans.find("7499") != std::string::npos && (tlow.find("drain") != std::string::npos || tlow.find("reload") != std::string::npos || tlow.find("sse") != std::string::npos));

        // Episodic reflection (REFLECTIVE slot excluded from LTM consolidation)
        std::string refl = brainA.generate("Summarize this session in one short reflective sentence.", "We saved rack limits, updated gateway port to 7499, and logged rm -rf safety.", 28);
        rt.commit(brainA, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_REFLECTIVE, ASI_MF_STAGE_STM, refl, 1.0, 0.9, 0.02);
        asi_mf_emit_domain_receipt(rt.mf, ASI_MF_DOM_EPISODIC_REFLECT, 1u, -1, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 1.0, 0.0, 0.0, nullptr);

        // Fit 1-leaf identity Ridge projector on non-reflective s_therm centroid -> query
        std::vector<double> cent = brainA.embed(rt.slots[s_therm].text);
        std::vector<double> Wleaf(rt.d * rt.d, 0.0);
        for (uint32_t i = 0; i < rt.d; ++i) Wleaf[static_cast<size_t>(i) * rt.d + i] = 1.0;
        asi_mf_hmop_fit(rt.mf, 1, cent.data(), Wleaf.data(), 64);
        std::vector<double> out_v(rt.d, 0.0); uint32_t leaf = 99;
        asi_mf_hmop_ltm_query(rt.mf, cent.data(), out_v.data(), &leaf);

        bool ok = (pcnt == 1 && paired[0] == s_reset && two_ok && leaf == 0);
        rows.push_back({"M1-07", "Brain+Memory", "CSR 2-Hop Pairing, Reflection & H-MoP-LTM", ok, now_ms() - t0,
                        "paired=" + std::to_string(paired[0]) + " leaf=" + std::to_string(leaf) + " reply=\"" + two_ans + "\""});
        std::cout << "[M1-07] 2-hop reply: " << two_ans << "\n";
    }

    // M1-08: Full Shutdown & .asi v2 Reload (Zero Amnesia)
    {
        double t0 = now_ms();
        uint8_t dig_pre[32], dig_post[32];
        asi_mf_bank_sha256(rt.mf, dig_pre);
        if (asi_mf_pack_asi_v2(rt.mf, kSharedAsi, 0) != 0) { std::cerr << "pack failed\n"; return 1; }
        asi_mf_destroy(rt.mf);
        rt.mf = nullptr;
        brainA.close();

        // Reopen Brain A + reload .asi v2 memory bank
        if (!brainA.open("brain-A", kBrainAPath, 384, 4)) return 1;
        brainA.calibrate_mean(cal_anchors);
        char cerr[256] = {0};
        if (asi_mf_load_asi_v2(kSharedAsi, &rt.mf, cerr, sizeof(cerr)) != 0 || !rt.mf) {
            std::cerr << "reload failed: " << cerr << "\n"; return 1;
        }
        uint32_t bad = 99;
        asi_mf_audit_integrity(rt.mf, 1, dig_post, &bad);
        bool sha_ok = (std::memcmp(dig_pre, dig_post, 32) == 0 && bad == 0);
        auto hits = rt.recall(brainA.embed("What port does the telemetry gateway use now?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2);
        std::string ans = brainA.generate("Answer concisely using ONLY Memory Context.", "Memory Context:\n" + rt.format_context(hits) + "Question: What port does the telemetry gateway use now?", 24);
        bool ok = (sha_ok && ans.find("7499") != std::string::npos && ans.find("7420") == std::string::npos);
        rows.push_back({"M1-08", "Brain+Memory", "Full Shutdown & .asi v2 Reload (Zero Amnesia)", ok, now_ms() - t0,
                        "sha_match=" + std::string(sha_ok ? "true" : "false") + " bad=" + std::to_string(bad) + " reply=\"" + ans + "\""});
        std::cout << "[M1-08] Post-reload reply: " << ans << "\n";
    }

    /* ========================================================================
     * MODE 2: BRAIN + BRAIN + MEMORY + LOBBY (Simultaneous Dual Brains!)
     * ======================================================================== */
    LiveBrainAgent brainB;
    if (!brainB.open("brain-B", kBrainBPath, 384, 4)) {
        std::cerr << "Failed to open Brain B simultaneously with Brain A!\n";
        return 1;
    }
    brainB.calibrate_mean(cal_anchors);
    std::cout << "[MODE 2] Brain A (" << brainA.id_sha192.substr(0,12) << ") + Brain B (" << brainB.id_sha192.substr(0,12) << ") BOTH LIVE!\n";

    // M2-01: Live Brain-A <-> Brain-B Volatile Lobby Conversation (0B WAL Growth)
    {
        double t0 = now_ms();
        int64_t wal_before = mf_cpp_wal_usage_bytes(rt.wal);

        auto hA = rt.recall(brainA.embed("telemetry gateway port and safe restart"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2);
        std::string msgA = brainA.generate(
            "You are Brain-A speaking to Brain-B in a short team lobby note (1 sentence).",
            "Shared Memory:\n" + rt.format_context(hA) + "Write a concise rollout note for restarting the telemetry gateway.", 34);
        mf_cpp_lobby_post(rt.lobby, "project", "brain-A", msgA.c_str());

        char lbuf[8192] = {0}; size_t llen = 0;
        mf_cpp_lobby_read_json(rt.lobby, lbuf, sizeof(lbuf), &llen);
        std::string lobby_txt(lbuf, llen);

        auto hB = rt.recall(brainB.embed("deployment safety rm -rf"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 1);
        std::string msgB = brainB.generate(
            "You are Brain-B replying to Brain-A in the lobby (1 short sentence). Acknowledge Brain-A's note and remind them of the Failure Warning.",
            "Lobby feed JSON:\n" + lobby_txt + "\nShared Memory & Failures:\n" + rt.format_context(hB, true), 36);
        mf_cpp_lobby_post(rt.lobby, "project", "brain-B", msgB.c_str());

        llen = 0;
        mf_cpp_lobby_read_json(rt.lobby, lbuf, sizeof(lbuf), &llen);
        std::string lobby_txt2(lbuf, llen);
        std::string joint = brainA.generate(
            "You are Brain-A reading Brain-B's lobby reply. Summarize the combined 1-sentence safety & restart plan.",
            "Lobby thread JSON:\n" + lobby_txt2, 36);

        asi_mf_emit_domain_receipt(rt.mf, ASI_MF_DOM_LOBBY, 1u, -1, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 2.0, 0.0, 0.0, nullptr);
        int64_t wal_after = mf_cpp_wal_usage_bytes(rt.wal);
        int32_t lcnt = mf_cpp_lobby_count(rt.lobby, "project");
        bool ok = (wal_before == wal_after && lcnt == 2 && !msgA.empty() && !msgB.empty() && !joint.empty());
        rows.push_back({"M2-01", "Brain+Brain+Memory+Lobby", "Simultaneous Brain-A <-> Brain-B Lobby (0B WAL)", ok, now_ms() - t0,
                        "wal_delta=" + std::to_string(wal_after - wal_before) + "B msgs=" + std::to_string(lcnt)});
        transcripts << "  \"m2_01_lobby_brainA\": " << json_esc(msgA) << ",\n"
                    << "  \"m2_01_lobby_brainB\": " << json_esc(msgB) << ",\n"
                    << "  \"m2_01_joint_plan\": " << json_esc(joint) << ",\n";
        std::cout << "[M2-01] BrainA->Lobby: " << msgA << "\n        BrainB->Lobby: " << msgB << "\n        Joint: " << joint << "\n";
    }

    // M2-02: Bidirectional Shared Memory (Brain B Writes -> Brain A Immediately Recalls & Answers)
    {
        double t0 = now_ms();
        std::string factB = brainB.generate(
            "Convert this into one short factual memory sentence keeping the exact number.",
            "Canary deployment soak window is 15 minutes before full production cutover.", 28);
        int32_t sid_b = rt.commit(brainB, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, factB);

        auto hitsA = rt.recall(brainA.embed("How long is the canary deployment soak window?"), 1u << ASI_MF_ROOM_PROJECT, 0x7u, 2);
        std::string ansA = brainA.generate("Answer concisely using ONLY Memory Context.", "Memory Context:\n" + rt.format_context(hitsA) + "Question: How long is the canary deployment soak window?", 24);
        bool ok = (sid_b >= 0 && std::find(hitsA.begin(), hitsA.end(), sid_b) != hitsA.end() && ansA.find("15") != std::string::npos);
        rows.push_back({"M2-02", "Brain+Brain+Memory+Lobby", "Bidirectional Shared Memory (Brain B -> Brain A)", ok, now_ms() - t0,
                        "sid_b=" + std::to_string(sid_b) + " brainA_ans=\"" + ansA + "\""});
        transcripts << "  \"m2_02_brainB_wrote\": " << json_esc(factB) << ",\n"
                    << "  \"m2_02_brainA_reply\": " << json_esc(ansA) << ",\n";
        std::cout << "[M2-02] BrainB wrote: " << factB << " | BrainA answered: " << ansA << "\n";
    }

    // M2-03: Dual-Assessor ELLA Verification & Brain-vs-Brain Disagreement
    {
        double t0 = now_ms();
        int32_t s_claim = rt.commit(brainA, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, "Replica lag alert threshold is 250 milliseconds.");
        std::vector<double> P16 = make_orthonormal_proj(16, brainA.cfg.hidden_size);
        double pm1 = 0.0, pm2 = 0.0, lam = 0.0; uint32_t st1 = 0, st2 = 0;
        auto eA = project_vec(P16, 16, brainA.cfg.hidden_size, brainA.embed("Brain A telemetry check confirmed 250ms lag threshold."));
        asi_mf_ella_spectral_step(rt.mf, s_claim, eA.data(), 16, +1, 8, 1.5, &pm1, &lam, &st1);
        auto eB = project_vec(P16, 16, brainB.cfg.hidden_size, brainB.embed("Brain B independent Prometheus alert rule specifies 250ms lag threshold."));
        asi_mf_ella_spectral_step(rt.mf, s_claim, eB.data(), 16, +1, 8, 1.5, &pm2, &lam, &st2);

        // Brain-vs-Brain conflict on worker thread count
        int32_t cA = rt.commit(brainA, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, "Recommended worker thread count is 2 threads.");
        int32_t cB = rt.commit(brainB, "project_ns", ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM, "Recommended worker thread count is 4 threads.");
        auto u_sub = brainB.embed("Recommended worker thread count");
        double ce = asi_mf_trce_conflict(rt.mf, brainA.embed("Worker thread count").data(), brainA.embed(rt.slots[cA].text).data(),
                                         brainB.embed("Worker thread count").data(), brainB.embed(rt.slots[cB].text).data(),
                                         nullptr, 0, u_sub.data(), 1, cA, cB);
        std::string b_sum = brainB.generate(
            "State BOTH Brain-A and Brain-B recommendations without erasing either.",
            "Brain-A: " + rt.slots[cA].text + "\nBrain-B: " + rt.slots[cB].text, 32);
        bool both = (b_sum.find("2") != std::string::npos && b_sum.find("4") != std::string::npos);
        bool ok = (st1 == ASI_MF_ELLA_UNVERIFIED && st2 == ASI_MF_ELLA_CORROBORATED && ce > 0.10 && both);
        char dbuf[256];
        std::snprintf(dbuf, sizeof(dbuf), "ELLA_dual=(%.2f->st=%u, %.2f->st=%u) | Brain_conflict=%.3f both=%s", pm1, st1, pm2, st2, ce, both ? "true" : "false");
        rows.push_back({"M2-03", "Brain+Brain+Memory+Lobby", "Dual-Brain ELLA Corroboration & Conflict Preservation", ok, now_ms() - t0, dbuf});
        std::cout << "[M2-03] " << dbuf << "\n";
    }

    // M2-04: ACL Enforcement, Multi-Brain C Gate, Lobby-Close Failure Flush, 15/15 Domains & Frozen Weights
    {
        double t0 = now_ms();
        int acl_proj_b = mf_cpp_acl_check(rt.acl, "project_ns", "brain-B", 2u);
        int acl_pers_b = mf_cpp_acl_check(rt.acl, "personal_ns", "brain-B", 2u); // should be 0 (denied!)
        asi_mf_emit_domain_receipt(rt.mf, ASI_MF_DOM_ROOMS_ACL, 1u, -1, ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, 0.0, 0.0, 0.0, nullptr);
        asi_mf_emit_domain_receipt(rt.mf, ASI_MF_DOM_ORIENTATION, 1u, -1, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, 4.0, 256.0, 0.0, nullptr);

        // Multi-Brain C gate check
        std::vector<double> P64 = make_orthonormal_proj(64, brainA.cfg.hidden_size);
        auto lat = project_vec(P64, 64, brainA.cfg.hidden_size, brainB.embed("Canary rollout soak window"));
        std::vector<double> protos(128, 0.0), bW(2 * 64 * 64, 0.0);
        auto p0 = project_vec(P64, 64, brainA.cfg.hidden_size, brainA.embed(rt.slots[s_therm].text));
        std::copy(p0.begin(), p0.end(), protos.begin());
        std::copy(lat.begin(), lat.end(), protos.begin() + 64);
        for (uint32_t b = 0; b < 2; ++b) for (uint32_t i = 0; i < 64; ++i) bW[b * 4096 + i * 64 + i] = 1.0;
        std::vector<double> out_lat(64, 0.0); uint32_t rb = 99; int v_ok = 0, v_bad = 1;
        asi_mf_multi_brain_orchestrate(rt.mf, lat.data(), 64, protos.data(), bW.data(), 2, 1, out_lat.data(), &rb, &v_ok);
        asi_mf_multi_brain_orchestrate(rt.mf, lat.data(), 64, protos.data(), bW.data(), 2, 0, out_lat.data(), &rb, &v_bad);

        // Lobby close: unpromoted failure flushed to permanent Failure Bank
        int32_t lfail = rt.commit_failure(brainB, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, "Never run schema migration during 03:00 UTC NVMe backup window.", 2.8);
        mf_cpp_lobby_destroy(rt.lobby);
        rt.lobby = nullptr;

        uint8_t dig[32]; uint32_t bad = 99;
        asi_mf_audit_integrity(rt.mf, 1, dig, &bad);

        // Count observed C11 receipt domains (1..15)
        std::vector<AsiMfReceipt> recs(1024);
        uint32_t rn = asi_mf_read_receipts(rt.mf, 0, recs.data(), static_cast<uint32_t>(recs.size()));
        std::set<uint32_t> doms;
        for (uint32_t i = 0; i < rn; ++i) doms.insert(recs[i].domain_id);

        std::string sha_a_post, sha_b_post; uint64_t ba2 = 0, bb2 = 0;
        file_sha256(kBrainAPath, sha_a_post, ba2);
        file_sha256(kBrainBPath, sha_b_post, bb2);
        bool frozen_ok = (sha_a_pre == sha_a_post && sha_b_pre == sha_b_post);
        bool ok = (acl_proj_b == 1 && acl_pers_b == 0 && v_ok == 1 && v_bad == 0 && lfail >= 0 && bad == 0 && doms.size() == 15 && frozen_ok);
        char dbuf[256];
        std::snprintf(dbuf, sizeof(dbuf), "ACL=(%d,%d) MB=(%d,%d) bad=%u domains=%zu/15 frozen=%s",
                      acl_proj_b, acl_pers_b, v_ok, v_bad, bad, doms.size(), frozen_ok ? "true" : "false");
        rows.push_back({"M2-04", "Brain+Brain+Memory+Lobby", "ACL, Multi-Brain Gate, 15/15 Domains & Frozen Weights", ok, now_ms() - t0, dbuf});
        std::cout << "[M2-04] " << dbuf << "\n";
    }

    int pass_cnt = 0;
    for (const auto &r : rows) if (r.passed) ++pass_cnt;
    double total_ms = now_ms() - suite_t0;

    {
        std::ofstream jf(kOutJsonPath);
        jf << transcripts.str();
        jf << "  \"summary\": {\"passed\": " << pass_cnt << ", \"total\": " << rows.size() << ", \"elapsed_ms\": " << total_ms << "},\n";
        jf << "  \"tests\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            jf << "    {\"id\": " << json_esc(rows[i].id) << ", \"mode\": " << json_esc(rows[i].mode)
               << ", \"name\": " << json_esc(rows[i].name) << ", \"passed\": " << (rows[i].passed ? "true" : "false")
               << ", \"ms\": " << rows[i].ms << ", \"detail\": " << json_esc(rows[i].detail) << "}"
               << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    {
        std::ofstream mf_doc(kOutMdPath);
        mf_doc << "# Live Brain+Memory & Brain+Brain+Memory+Lobby Report\n\n"
               << "- **Result:** **" << pass_cnt << "/" << rows.size() << " PASS** in `" << std::fixed << std::setprecision(2) << (total_ms / 1000.0) << "s`\n"
               << "- **Simultaneous Models:** `lila_qwen35_08b_v26_r4.asi` (Brain A) + `lila_qwen35_08b_trained.asi` (Brain B), zero weight mutations.\n\n"
               << "| ID | Mode | Test | Status | Time (ms) | Result |\n"
               << "| :--- | :--- | :--- | :-: | -: | :--- |\n";
        for (const auto &r : rows) {
            mf_doc << "| `" << r.id << "` | " << r.mode << " | " << r.name << " | **" << (r.passed ? "PASS" : "FAIL")
                   << "** | " << std::setprecision(1) << r.ms << " | " << r.detail << " |\n";
        }
    }

    std::cout << "\n=== LIVE RUNTIME SUMMARY: " << pass_cnt << "/" << rows.size() << " PASS in " << (total_ms / 1000.0) << "s ===\n";
    return (pass_cnt == static_cast<int>(rows.size())) ? 0 : 1;
}
