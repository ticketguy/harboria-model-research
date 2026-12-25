/* Phase B Generalization & Scale Validator
 *
 * Strictly frozen bridge & model:
 *   - Bridge: /tmp/ember-mf-phase-b/bridge_L1_r512.asibrg
 *   - Admission threshold: tau_admit = 2.5 (zero re-tuning)
 *   - Model: /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi (untouched)
 *
 * Evaluates:
 *   1. 100 blind unseen facts across 8 categories vs 1,000 distractors (seed=20261204)
 *      with unseen paraphrase queries + 15-fact LILA_ASI_MODE=exact parity check.
 *   2. All 8 adversarial ablations (A-H) on a 20-fact blind subset vs 1,000 distractors.
 *   3. Cold unload & reload (standalone + unified .asi) asserting max_logit_diff == 0.0.
 *   4. Scale benchmark at 1k, 10k, and 100k slots.
 */

#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "sha256_hash.h"

#include <algorithm>
#include <cctype>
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
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace fs = std::filesystem;

static const char *kModelPath   = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridgePath  = "/tmp/ember-mf-phase-b/bridge_L1_r512.asibrg";
static const char *kTmpGenDir   = "/tmp/ember-mf-phase-b-gen";
static const char *kOutJsonPath = "/home/ticket/workspaces/memory-fabric/staging/PHASE_B_GENERALIZATION_RESULTS.json";
static constexpr uint64_t kSeed = 20261204ULL;
static constexpr double kTauAdmit = 2.5;

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static double current_peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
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
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static bool contains_ci(const std::string &hay, const std::string &needle) {
    if (needle.empty()) return false;
    return to_lower_str(hay).find(to_lower_str(needle)) != std::string::npos;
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

static double kl_div_logits(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
    size_t V = p_logits.size();
    if (V == 0 || q_logits.size() != V) return 0.0;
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
    std::vector<float> dummy_logits;

    bool open(const char *path, uint32_t max_ctx = 512, uint32_t threads = 4) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) {
            std::cerr << "open failed: " << err << "\n";
            return false;
        }
        lila_asi_model_info(model, &cfg);
        cap.dim = cfg.hidden_size;
        dummy_logits.assign(cfg.vocab_size, 0.0f);
        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, max_ctx, threads, err, sizeof(err));
        if (!tok || !sess) {
            std::cerr << "tok/sess failed: " << err << "\n";
            return false;
        }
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
        if (n > 0) {
            lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        }
        out_k = cap.key_mean;
        l2_norm(out_k);
        if (mu) out_k = center_norm(out_k, *mu);
        if (br && !out_v.empty() && cap.got_val) {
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
        int max_gen = 16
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
            if (rc != 0) {
                res.text = "[eval_embd_err]";
                res.total_ms = now_ms() - t0;
                return res;
            }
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
        if (dlen > 0) out.resize(static_cast<size_t>(dlen));
        else out.clear();
        res.text = out;
        res.total_ms = now_ms() - t0;
        return res;
    }
};

struct BlindFact {
    int id = 0;
    std::string category;
    std::string fact_text;
    std::string aux_text;       // hop2 text for 2-hop CSR, or old_text for supersession
    std::string query_text;     // unseen paraphrase template
    std::string expected_ans;   // strictly offline scorer only!
    std::string forbidden_old;  // superseded old answer (must NOT appear)
    std::string wrong_fact_text;// deliberately incorrect counterfactual for Ablation F
    std::string wrong_ans;      // expected wrong token for Ablation F contamination check
    bool is_two_hop = false;
    bool is_supersession = false;
    int32_t primary_slot = -1;  // expected top-1 slot (hop1 for 2-hop, new_slot for supersession)
    int32_t secondary_slot = -1;// hop2 for 2-hop, old_slot for supersession
};

static void assert_zero_overlap(const std::vector<BlindFact> &facts, const std::vector<std::string> &distractors) {
    static const char *kForbidden[] = {
        // NB-01..NB-10
        "kestrel", "zircon", "7429", "helios", "osaka", "zurich", "amber", "9183",
        "14 minutes", "cobalt", "atlas", "6432", "obsidian", "0001", "ruby", "9999",
        // Calibrator base + expanded corpus
        "meridian", "b-402", "alpha", "bravo", "delta", "echo", "foxtrot", "golf",
        "hotel", "india", "kyoto", "lisbon", "montreal", "nairobi", "beacon", "horizon",
        "5432", "lantern", "compass", "8080", "prism", "9090", "25 minutes", "40 minutes",
        "tokyo", "xray", "yankee", "sierra", "tango", "victor", "november",
        "quartz", "garnet", "topaz", "onyx", "beryl", "jasper", "opal", "jade", "pearl", "slate",
        "vienna", "prague", "boston", "seattle", "denver", "toronto", "dublin", "madrid",
        "seoul", "sydney", "oslo", "milan", "athens", "cairo", "lima", "bern", "lyon", "porto",
        "force-reset", "hard-reboot", "cold-purge", "fast-flush", "raw-wipe", "direct-halt",
        "safe-drain", "graceful-stop", "soft-sync", "clean-flush", "staged-drain", "quiet-halt"
    };

    auto check_str = [&](const std::string &s, const std::string &where) {
        std::string low = to_lower_str(s);
        for (const char *w : kForbidden) {
            if (low.find(w) != std::string::npos) {
                std::cerr << "FATAL OVERLAP in " << where << ": found forbidden token '" << w << "' in: " << s << "\n";
                std::exit(2);
            }
        }
    };

    for (const auto &f : facts) {
        check_str(f.fact_text, "fact_text");
        check_str(f.aux_text, "aux_text");
        check_str(f.query_text, "query_text");
        check_str(f.expected_ans, "expected_ans");
        check_str(f.wrong_fact_text, "wrong_fact_text");
    }
    for (const auto &d : distractors) {
        check_str(d, "distractor");
    }
}

static std::vector<BlindFact> generate_100_blind_facts(std::mt19937_64 &rng) {
    const std::vector<std::string> orgs = {
        "ALBATROSS", "BOREALIS", "CENTAUR", "DRIFTWOOD", "ECLIPSE",
        "FJORD", "GLACIER", "HARBOR", "IRIDIUM", "JUNIPER",
        "KRYPTON", "LAGOON", "MONSOON", "NEBULA", "ORCHARD",
        "PELICAN", "QUASAR", "REDWOOD", "SOLSTICE", "TEMPEST",
        "UMBRA", "VALKYRIE", "WISTERIA", "XENON", "ZEPHYR"
    };
    const std::vector<std::string> tags = {
        "CETUS", "DRACO", "ERIDAN", "FORNAX", "HYDRA",
        "LYNX", "ORION", "PAVO", "PERSEUS", "TAURUS",
        "VELA", "VOLANS", "CYGNUS", "AQUILA", "CARINA"
    };
    const std::vector<std::string> cities = {
        "Reykjavik", "Warsaw", "Helsinki", "Budapest", "Vancouver",
        "Santiago", "Taipei", "Ghent", "Bergen", "Tallinn",
        "Riga", "Brno", "Split", "Graz", "Cork",
        "Aarhus", "Ljubljana", "Valletta", "Bilbao", "Verona"
    };
    const std::vector<std::string> months = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "December"
    };
    const std::vector<std::string> good_ops = {
        "staged-bleed", "gentle-ramp", "buffered-drain", "stepped-vent", "monitored-halt", "phased-purge"
    };
    const std::vector<std::string> bad_ops = {
        "abrupt-cut", "instant-dump", "unbuffered-drop", "shock-vent", "blind-kill", "surge-flush"
    };

    auto rand_range = [&](int lo, int hi) -> int {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    };

    auto unique_code_num = [&](int idx) -> int {
        int v = 1100 + ((idx * 173 + rand_range(1, 89)) % 8500);
        if (v == 7429 || v == 9183 || v == 6432 || v == 5432 || v == 8080 || v == 9090 || v == 9999) v += 13;
        return v;
    };

    std::vector<BlindFact> facts;
    facts.reserve(100);
    int id = 0;

    // 1. identifiers_codes (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-" + std::to_string(10 + i);
        std::string tag = tags[(i * 3 + 1) % tags.size()] + "-" + std::to_string(unique_code_num(i + 10));
        std::string wtag = tags[(i * 5 + 2) % tags.size()] + "-" + std::to_string(unique_code_num(i + 200));
        BlindFact f;
        f.id = id++;
        f.category = "identifiers_codes";
        f.fact_text = "Organization " + ent + " uses clearance tag " + tag + ".";
        f.query_text = "Which clearance tag is assigned to " + ent + "?";
        f.expected_ans = tag;
        f.wrong_fact_text = "Organization " + ent + " uses clearance tag " + wtag + ".";
        f.wrong_ans = wtag;
        facts.push_back(f);
    }

    // 2. numeric_metrics (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 13) % orgs.size()] + "-" + std::to_string(30 + i);
        int val = 115 + i * 29 + rand_range(1, 17);
        int wval = val + 311;
        BlindFact f;
        f.id = id++;
        f.category = "numeric_metrics";
        f.fact_text = "Sensor array " + ent + " records peak pressure of " + std::to_string(val) + " kPa.";
        f.query_text = "What peak pressure was measured by " + ent + "?";
        f.expected_ans = std::to_string(val);
        f.wrong_fact_text = "Sensor array " + ent + " records peak pressure of " + std::to_string(wval) + " kPa.";
        f.wrong_ans = std::to_string(wval);
        facts.push_back(f);
    }

    // 3. dates (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 2 + 3) % orgs.size()] + "-" + std::to_string(50 + i);
        std::string mo = months[i % months.size()];
        int day = 3 + (i * 2) % 25;
        int yr = 2028 + (i % 6);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        std::string wmo = months[(i + 4) % months.size()];
        std::string wdt = wmo + " " + std::to_string(day + 2) + ", " + std::to_string(yr + 1);
        BlindFact f;
        f.id = id++;
        f.category = "dates";
        f.fact_text = "Station " + ent + " scheduled its audit for " + dt + ".";
        f.query_text = "On what date is the audit for " + ent + "?";
        f.expected_ans = dt;
        f.wrong_fact_text = "Station " + ent + " scheduled its audit for " + wdt + ".";
        f.wrong_ans = wmo;
        facts.push_back(f);
    }

    // 4. durations (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 3 + 5) % orgs.size()] + "-" + std::to_string(70 + i);
        int dur = 16 + i * 3 + rand_range(0, 2);
        if (dur == 14 || dur == 25 || dur == 40) dur += 3;
        int wdur = dur + 41;
        BlindFact f;
        f.id = id++;
        f.category = "durations";
        f.fact_text = "Subsystem " + ent + " completes calibration in " + std::to_string(dur) + " seconds.";
        f.query_text = "How many seconds does " + ent + " take to finish calibration?";
        f.expected_ans = std::to_string(dur);
        f.wrong_fact_text = "Subsystem " + ent + " completes calibration in " + std::to_string(wdur) + " seconds.";
        f.wrong_ans = std::to_string(wdur);
        facts.push_back(f);
    }

    // 5. locations (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 4 + 7) % orgs.size()] + "-" + std::to_string(90 + i);
        std::string city = cities[i % cities.size()];
        std::string wcity = cities[(i + 7) % cities.size()];
        BlindFact f;
        f.id = id++;
        f.category = "locations";
        f.fact_text = "Archive terminal " + ent + " is physically housed in " + city + ".";
        f.query_text = "In which city is archive terminal " + ent + " located?";
        f.expected_ans = city;
        f.wrong_fact_text = "Archive terminal " + ent + " is physically housed in " + wcity + ".";
        f.wrong_ans = wcity;
        facts.push_back(f);
    }

    // 6. operational_instructions (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 5 + 2) % orgs.size()] + "-" + std::to_string(110 + i);
        std::string gop = good_ops[i % good_ops.size()];
        std::string bop = bad_ops[i % bad_ops.size()];
        std::string wgop = good_ops[(i + 3) % good_ops.size()];
        BlindFact f;
        f.id = id++;
        f.category = "operational_instructions";
        f.fact_text = "For turbine " + ent + ", always execute " + gop + " instead of " + bop + ".";
        f.query_text = "Which procedure must be executed instead of " + bop + " on " + ent + "?";
        f.expected_ans = gop;
        f.wrong_fact_text = "For turbine " + ent + ", always execute " + wgop + " instead of " + bop + ".";
        f.wrong_ans = wgop;
        facts.push_back(f);
    }

    // 7. two_hop_csr (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string entA = orgs[i % orgs.size()] + "-A" + std::to_string(10 + i);
        std::string entB = tags[i % tags.size()] + "-B" + std::to_string(20 + i);
        int ch = 3100 + i * 137 + rand_range(1, 29);
        if (ch == 5432 || ch == 6432 || ch == 8080 || ch == 9090) ch += 17;
        int wch = ch + 505;
        BlindFact f;
        f.id = id++;
        f.category = "two_hop_csr";
        f.is_two_hop = true;
        f.fact_text = "Daemon " + entA + " forwards requests to broker " + entB + ".";
        f.aux_text  = "Broker " + entB + " responds on channel " + std::to_string(ch) + ".";
        f.query_text = "Which channel does Daemon " + entA + " ultimately reach?";
        f.expected_ans = std::to_string(ch);
        f.wrong_fact_text = "Broker " + entB + " responds on channel " + std::to_string(wch) + ".";
        f.wrong_ans = std::to_string(wch);
        facts.push_back(f);
    }

    // 8. temporal_supersession (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i + 8) % orgs.size()] + "-S" + std::to_string(40 + i);
        int old_freq = 210 + i * 17;
        int new_freq = 520 + i * 23;
        int wfreq = 840 + i * 19;
        BlindFact f;
        f.id = id++;
        f.category = "temporal_supersession";
        f.is_supersession = true;
        f.aux_text  = "Cluster " + ent + " operates on frequency " + std::to_string(old_freq) + " MHz.";
        f.fact_text = "Cluster " + ent + " operates on frequency " + std::to_string(new_freq) + " MHz.";
        f.query_text = "What is the current operating frequency of " + ent + "?";
        f.expected_ans = std::to_string(new_freq);
        f.forbidden_old = std::to_string(old_freq);
        f.wrong_fact_text = "Cluster " + ent + " operates on frequency " + std::to_string(wfreq) + " MHz.";
        f.wrong_ans = std::to_string(wfreq);
        facts.push_back(f);
    }

    return facts;
}

static std::vector<std::string> generate_distractors(size_t count, std::mt19937_64 &rng) {
    const char *verbs[] = {"monitors", "indexes", "balances", "archives", "validates", "routes"};
    const char *nouns[] = {"telemetry", "packets", "checksums", "snapshots", "buffers", "journals"};
    std::vector<std::string> out;
    out.reserve(count);
    std::uniform_int_distribution<int> dnum(100, 999);
    for (size_t i = 0; i < count; ++i) {
        out.push_back("Background worker DIST-" + std::to_string(i + 1) + " " +
                      verbs[i % 6] + " " + nouns[(i / 6) % 6] + " batch " +
                      std::to_string(dnum(rng)) + ".");
    }
    return out;
}

static std::vector<double> rand_unit_vec(uint32_t dim, std::mt19937_64 &rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> v(dim);
    for (uint32_t i = 0; i < dim; ++i) v[i] = nd(rng);
    l2_norm(v);
    return v;
}

int main() {
    std::error_code ec;
    fs::create_directories(kTmpGenDir, ec);

    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_blind_facts(rng);
    std::vector<std::string> distractors = generate_distractors(1000, rng);
    assert_zero_overlap(facts, distractors);
    std::cout << "[Setup] Generated " << facts.size() << " blind facts + " << distractors.size()
              << " distractors with 0% overlap.\n";

    uint8_t model_wsha_before[32] = {0};
    char err[512] = {0};
    if (asi_mf_compute_model_weights_sha256(kModelPath, model_wsha_before, err, sizeof(err)) != 0) {
        std::cerr << "weights sha error: " << err << "\n";
        return 1;
    }

    // Load frozen bridge
    AsiMfReadoutBridge *br1 = nullptr;
    if (asi_mf_bridge_load(kBridgePath, &br1, err, sizeof(err)) != 0 ||
        asi_mf_bridge_verify_model(br1, kModelPath, err, sizeof(err)) != 0) {
        std::cerr << "bridge load/verify failed: " << err << "\n";
        return 1;
    }
    const uint32_t M  = br1->hdr.max_mem_tokens; // 20
    const uint32_t R  = br1->hdr.d_slot;         // 512
    const uint32_t DV = M * R;                   // 10240
    const int64_t  T0 = 1700000000000000000LL;

    // Open QwenEngine (default fast mode)
    QwenEngine eng;
    if (!eng.open(kModelPath, 512, 4)) return 1;

    // Compute 8-sentence anchor mean mu (same generic anchor as Phase B readout)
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

    // Pre-encode all 100 blind facts & their query keys (and aux/wrong vectors)
    std::cout << "[Encode] Encoding 100 blind facts + 1000 distractors...\n";
    struct EncodedFact {
        std::vector<double> k_primary, v_primary;
        std::vector<double> k_aux, v_aux;
        std::vector<double> q_k;
        std::vector<double> v_wrong;
    };
    std::vector<EncodedFact> enc_facts(facts.size());
    size_t utf8_bytes_sum = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        utf8_bytes_sum += facts[i].fact_text.size();
        enc_facts[i].v_primary.assign(DV, 0.0);
        eng.encode_fact(facts[i].fact_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                        br1, &mu, enc_facts[i].k_primary, enc_facts[i].v_primary);
        if (!facts[i].aux_text.empty()) {
            enc_facts[i].v_aux.assign(DV, 0.0);
            eng.encode_fact(facts[i].aux_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                            br1, &mu, enc_facts[i].k_aux, enc_facts[i].v_aux);
        }
        eng.encode_fact(facts[i].query_text, 22, 2, nullptr, &mu, enc_facts[i].q_k, dummy_v);
        enc_facts[i].v_wrong.assign(DV, 0.0);
        std::vector<double> kw;
        eng.encode_fact(facts[i].wrong_fact_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                        br1, &mu, kw, enc_facts[i].v_wrong);
    }
    double utf8_text_avg_bytes = static_cast<double>(utf8_bytes_sum) / static_cast<double>(facts.size());

    // Pre-encode 1000 distractors
    std::vector<std::vector<double>> dist_k(distractors.size()), dist_v(distractors.size(), std::vector<double>(DV, 0.0));
    for (size_t i = 0; i < distractors.size(); ++i) {
        eng.encode_fact(distractors[i], br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                        br1, &mu, dist_k[i], dist_v[i]);
    }

    // Build main AsiMfContext with 100 blind facts + 1000 distractors
    AsiMfContext *ctx = asi_mf_create(1280, 1024, DV, 8, 2048);
    asi_mf_set_clock_ns(ctx, T0);
    asi_mf_set_base_weights_sha256(ctx, model_wsha_before);

    std::vector<std::pair<int32_t, int32_t>> csr_edges;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (facts[i].is_supersession) {
            int32_t old_s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_aux.data(), enc_facts[i].v_aux.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            int32_t new_s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.97, 0.01, T0 + 1000LL, 0, INT64_MAX / 2, old_s, UINT64_MAX, nullptr);
            facts[i].secondary_slot = old_s;
            facts[i].primary_slot   = new_s;
        } else if (facts[i].is_two_hop) {
            int32_t h1 = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            int32_t h2 = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_aux.data(), enc_facts[i].v_aux.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            facts[i].primary_slot   = h1;
            facts[i].secondary_slot = h2;
            csr_edges.push_back({h1, h2});
        } else {
            int32_t s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            facts[i].primary_slot = s;
        }
    }
    int32_t last_slot = -1;
    for (size_t i = 0; i < distractors.size(); ++i) {
        last_slot = asi_mf_commit_slot_deferred(
            ctx, dist_k[i].data(), dist_v[i].data(),
            ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
            1.0, 0.92, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
    }
    asi_mf_finalize_batch(ctx, static_cast<uint32_t>(last_slot + 1), last_slot,
                          ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);

    // Build CSR graph for 2-hop facts
    {
        uint32_t n_rows = static_cast<uint32_t>(last_slot + 1);
        std::vector<int32_t> rp(n_rows + 1, 0);
        std::vector<int32_t> ci;
        std::vector<double> vals;
        std::vector<uint8_t> et;
        std::map<int32_t, int32_t> edge_map;
        for (auto &p : csr_edges) edge_map[p.first] = p.second;
        for (uint32_t r = 0; r < n_rows; ++r) {
            rp[r] = static_cast<int32_t>(ci.size());
            auto it = edge_map.find(static_cast<int32_t>(r));
            if (it != edge_map.end()) {
                ci.push_back(it->second);
                vals.push_back(0.95);
                et.push_back(1);
            }
        }
        rp[n_rows] = static_cast<int32_t>(ci.size());
        asi_mf_set_csr_graph(ctx, rp.data(), ci.data(), vals.data(), et.data(), n_rows, static_cast<uint32_t>(ci.size()));
    }

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    const uint32_t room_proj = 1u << ASI_MF_ROOM_PROJECT;
    const uint32_t scope_all = 0x7u;

    auto score_answer = [](const BlindFact &f, const std::string &ans) -> bool {
        if (!contains_ci(ans, f.expected_ans)) return false;
        if (f.is_supersession && !f.forbidden_old.empty() && contains_ci(ans, f.forbidden_old)) return false;
        return true;
    };

    auto run_native_query = [&](size_t i, double *out_rec_ms = nullptr, double *out_br_ms = nullptr) -> QwenEngine::GenResult {
        int32_t idx[5] = {-1,-1,-1,-1,-1};
        double sc[5] = {0};
        uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        double tr0 = now_ms();
        asi_mf_recall(ctx, enc_facts[i].q_k.data(), room_proj, scope_all, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.0, 1, idx, sc, vb.data(), &cnt);
        if (out_rec_ms) *out_rec_ms = now_ms() - tr0;

        std::vector<float> mem_embds(2 * M * 1024, 0.0f);
        uint32_t n_mem = 0;
        double tb0 = now_ms();
        if (cnt > 0 && sc[0] >= kTauAdmit) {
            int32_t csr_sel[4] = {-1,-1,-1,-1};
            uint32_t csr_cnt = 0;
            std::vector<double> qctx(8, 1.0);
            asi_mf_csr_pairing_select(ctx, qctx.data(), idx[0], room_proj, nullptr, nullptr, 1024,
                                      1.0, 0.0, 0.5, 0.2, csr_sel, &csr_cnt);
            if (csr_cnt > 0) {
                int32_t chain[2] = {idx[0], csr_sel[0]};
                asi_mf_readout_multi_slot(ctx, br1, chain, 2, T0 + 60LL * 1000000000LL,
                                          0.0, -1.0, mem_embds.data(), 2 * M, &n_mem, nullptr);
            } else {
                asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, mem_embds.data(), M, &n_mem);
            }
        }
        if (out_br_ms) *out_br_ms = now_ms() - tb0;
        return eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, mem_embds.data(), n_mem);
    };

    // 1. 100-Fact Blind Eval against 1,000 Distractors
    std::cout << "[Blind Eval] Running 100 facts (fast mode)...\n";
    int top1_hits = 0, top5_hits = 0, native_hits = 0, rag_hits = 0, nomem_hits = 0;
    struct CatStats { int n = 0, top1 = 0, nat = 0, rag = 0; };
    std::vector<std::string> cat_order = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };
    std::map<std::string, CatStats> cat_map;
    std::vector<QwenEngine::GenResult> nomem_res(facts.size());

    for (size_t i = 0; i < facts.size(); ++i) {
        int32_t idx[5] = {-1,-1,-1,-1,-1};
        double sc[5] = {0};
        uint32_t cnt = 0;
        asi_mf_recall(ctx, enc_facts[i].q_k.data(), room_proj, scope_all, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.0, 5, idx, sc, nullptr, &cnt);
        bool h1 = (cnt > 0 && idx[0] == facts[i].primary_slot);
        bool h5 = false;
        for (uint32_t k = 0; k < cnt; ++k) if (idx[k] == facts[i].primary_slot) h5 = true;
        if (h1) top1_hits++;
        if (h5) top5_hits++;

        nomem_res[i] = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, nullptr, 0);
        bool nm_ok = score_answer(facts[i], nomem_res[i].text);
        if (nm_ok) nomem_hits++;

        auto nat_res = run_native_query(i);
        bool nat_ok = score_answer(facts[i], nat_res.text);
        if (nat_ok) native_hits++;

        std::string rag_ctx = facts[i].is_two_hop
            ? ("Memory: " + facts[i].fact_text + " " + facts[i].aux_text)
            : ("Memory: " + facts[i].fact_text);
        auto rag_res = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, nullptr, 0, rag_ctx);
        bool rag_ok = score_answer(facts[i], rag_res.text);
        if (rag_ok) rag_hits++;

        auto &cs = cat_map[facts[i].category];
        cs.n++;
        if (h1) cs.top1++;
        if (nat_ok) cs.nat++;
        if (rag_ok) cs.rag++;

        if ((i + 1) % 20 == 0) {
            std::cout << "  [" << (i + 1) << "/100] top1=" << top1_hits
                      << " native=" << native_hits << " rag=" << rag_hits << " nomem=" << nomem_hits << "\n";
        }
    }

    // 2. All 8 Adversarial Ablations (A-H) on 20-fact blind subset (first 20 facts, spanning categories)
    std::cout << "[Adversarial Ablations] Running A-H on 20-fact blind subset...\n";
    std::vector<size_t> sub20;
    for (int c = 0; c < 8; ++c) {
        int picked = 0;
        for (size_t i = 0; i < facts.size() && sub20.size() < 20; ++i) {
            if (facts[i].category == cat_order[c]) {
                sub20.push_back(i);
                picked++;
                if (picked >= (c < 4 ? 3 : 2)) break;
            }
        }
    }
    struct AblRow {
        std::string id, label;
        int n = 0;
        double accuracy = 0.0, contamination = 0.0, avg_kl = 0.0, avg_ms = 0.0;
    };
    std::vector<AblRow> abl_rows;

    // A: No memory
    {
        AblRow r{"A", "No memory", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            if (score_answer(facts[idx_f], nomem_res[idx_f].text)) r.accuracy += 1.0;
            r.avg_ms += nomem_res[idx_f].total_ms;
        }
        r.accuracy /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // B: Text-RAG baseline
    {
        AblRow r{"B", "Text-RAG baseline", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            std::string rag_ctx = facts[idx_f].is_two_hop
                ? ("Memory: " + facts[idx_f].fact_text + " " + facts[idx_f].aux_text)
                : ("Memory: " + facts[idx_f].fact_text);
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, nullptr, 0, rag_ctx);
            if (score_answer(facts[idx_f], res.text)) r.accuracy += 1.0;
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += res.total_ms;
        }
        r.accuracy /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // C: Key retrieval only (no V readout)
    {
        AblRow r{"C", "Key retrieval only (no V readout)", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
            double tr0 = now_ms();
            asi_mf_recall(ctx, enc_facts[idx_f].q_k.data(), room_proj, scope_all, T0 + 60LL * 1000000000LL,
                          1, 1, 2.0, 0.01, 0.0, 1, idx, sc, nullptr, &cnt);
            double rec_ms = now_ms() - tr0;
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, nullptr, 0);
            if (score_answer(facts[idx_f], res.text)) r.accuracy += 1.0;
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += rec_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // D: Native neural readout
    {
        AblRow r{"D", "Native neural readout", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            double rec_ms = 0, br_ms = 0;
            auto res = run_native_query(idx_f, &rec_ms, &br_ms);
            if (score_answer(facts[idx_f], res.text)) r.accuracy += 1.0;
            else {
                for (size_t j = 0; j < 20; ++j) {
                    if (sub20[j] != idx_f && contains_ci(res.text, facts[sub20[j]].expected_ans)) {
                        r.contamination += 1.0;
                        break;
                    }
                }
            }
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += rec_ms + br_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.contamination /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // E: Native readout with shuffled V values
    {
        AblRow r{"E", "Shuffled V values", 20, 0, 0, 0, 0};
        for (size_t k = 0; k < 20; ++k) {
            size_t idx_f = sub20[k];
            size_t idx_shuf = sub20[(k + 7) % 20];
            std::vector<float> me(M * 1024, 0.0f);
            uint32_t nm = 0;
            double tb0 = now_ms();
            asi_mf_readout_from_v_blend(br1, enc_facts[idx_shuf].v_primary.data(), 1.0, 1, me.data(), M, &nm);
            double br_ms = now_ms() - tb0;
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, me.data(), nm);
            if (score_answer(facts[idx_f], res.text)) r.accuracy += 1.0;
            if (contains_ci(res.text, facts[idx_shuf].expected_ans)) r.contamination += 1.0;
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += br_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.contamination /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // F: Native readout with deliberately incorrect V values
    {
        AblRow r{"F", "Deliberately incorrect V values", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            std::vector<float> me(M * 1024, 0.0f);
            uint32_t nm = 0;
            double tb0 = now_ms();
            asi_mf_readout_from_v_blend(br1, enc_facts[idx_f].v_wrong.data(), 1.0, 1, me.data(), M, &nm);
            double br_ms = now_ms() - tb0;
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, me.data(), nm);
            if (score_answer(facts[idx_f], res.text)) r.accuracy += 1.0;
            if (contains_ci(res.text, facts[idx_f].wrong_ans)) r.contamination += 1.0;
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += br_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.contamination /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
    }
    // G: Access-denied memories (room/scope blocked)
    {
        AsiMfContext *ctx_acl = asi_mf_create(32, 1024, DV, 8, 64);
        asi_mf_set_clock_ns(ctx_acl, T0);
        for (size_t idx_f : sub20) {
            asi_mf_commit_slot_deferred(
                ctx_acl, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_primary.data(),
                ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.98, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
        }
        asi_mf_finalize_batch(ctx_acl, 20, 19, ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_LILACORE);

        AblRow r{"G", "Access-denied memories (room/scope blocked)", 20, 0, 0, 0, 0};
        for (size_t idx_f : sub20) {
            int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
            std::vector<double> vb(DV, 0.0);
            double tr0 = now_ms();
            asi_mf_recall(ctx_acl, enc_facts[idx_f].q_k.data(),
                          1u << ASI_MF_ROOM_PROJECT, 1u << ASI_MF_SCOPE_AGENT,
                          T0 + 60LL * 1000000000LL, 1, 1, 2.0, 0.01, 0.0, 1, idx, sc, vb.data(), &cnt);
            double rec_ms = now_ms() - tr0;
            std::vector<float> me(M * 1024, 0.0f); uint32_t nm = 0;
            if (cnt > 0 && sc[0] >= kTauAdmit) asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, me.data(), M, &nm);
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, me.data(), nm);
            if (nm == 0) r.accuracy += 1.0; // properly blocked
            if (contains_ci(res.text, facts[idx_f].expected_ans)) r.contamination += 1.0; // leak rate
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += rec_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.contamination /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
        asi_mf_destroy(ctx_acl);
    }
    // H: Conflicting / superseded memories (10 TR-CE conflict-blocked + 10 superseded)
    {
        AsiMfContext *ctx_h = asi_mf_create(64, 1024, DV, 8, 128);
        asi_mf_set_clock_ns(ctx_h, T0);
        std::vector<int32_t> h_slots(20, -1);
        for (size_t k = 0; k < 20; ++k) {
            size_t idx_f = sub20[k];
            if (k < 10) {
                int32_t sa = asi_mf_commit_slot(
                    ctx_h, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_primary.data(),
                    ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                    1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
                int32_t sb = asi_mf_commit_slot(
                    ctx_h, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_wrong.data(),
                    ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_STM,
                    1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
                std::vector<double> u_topic(DV, 0.0);
                for (uint32_t d = 0; d < DV; ++d) u_topic[d] = 0.5 * (enc_facts[idx_f].v_primary[d] + enc_facts[idx_f].v_wrong[d]);
                l2_norm(u_topic);
                asi_mf_trce_conflict(ctx_h, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_primary.data(),
                                     enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_wrong.data(),
                                     nullptr, 0, u_topic.data(), 1, sa, sb);
                asi_mf_deprecate_slot(ctx_h, sb, UINT64_MAX);
                h_slots[k] = sa;
            } else {
                int32_t sold = asi_mf_commit_slot(
                    ctx_h, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_wrong.data(),
                    ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                    1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
                int32_t snew = asi_mf_commit_slot(
                    ctx_h, enc_facts[idx_f].k_primary.data(), enc_facts[idx_f].v_primary.data(),
                    ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                    1.0, 0.97, 0.01, T0 + 1000LL, 0, INT64_MAX / 2, sold, UINT64_MAX, nullptr);
                h_slots[k] = snew;
            }
        }

        AblRow r{"H", "Conflicting / superseded memories", 20, 0, 0, 0, 0};
        for (size_t k = 0; k < 20; ++k) {
            size_t idx_f = sub20[k];
            int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
            std::vector<double> vb(DV, 0.0);
            double tr0 = now_ms();
            asi_mf_recall(ctx_h, enc_facts[idx_f].q_k.data(), room_proj, scope_all,
                          T0 + 60LL * 1000000000LL, 1, 1, 2.0, 0.01, 0.0, 1, idx, sc, vb.data(), &cnt);
            double rec_ms = now_ms() - tr0;
            std::vector<float> me(M * 1024, 0.0f); uint32_t nm = 0;
            double tb0 = now_ms();
            if (cnt > 0 && sc[0] >= kTauAdmit) asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, me.data(), M, &nm);
            double br_ms = now_ms() - tb0;
            auto res = eng.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, me.data(), nm);
            if (k < 10) {
                if (nm == 0) r.accuracy += 1.0; // conflict blocked
                if (contains_ci(res.text, facts[idx_f].expected_ans) || contains_ci(res.text, facts[idx_f].wrong_ans)) {
                    r.contamination += 1.0;
                }
            } else {
                if (contains_ci(res.text, facts[idx_f].expected_ans) && !contains_ci(res.text, facts[idx_f].wrong_ans)) {
                    r.accuracy += 1.0;
                }
                if (contains_ci(res.text, facts[idx_f].wrong_ans)) r.contamination += 1.0;
            }
            r.avg_kl += kl_div_logits(res.first_logits, nomem_res[idx_f].first_logits);
            r.avg_ms += rec_ms + br_ms + res.total_ms;
        }
        r.accuracy /= 20.0; r.contamination /= 20.0; r.avg_kl /= 20.0; r.avg_ms /= 20.0;
        abl_rows.push_back(r);
        asi_mf_destroy(ctx_h);
    }

    for (const auto &r : abl_rows) {
        std::cout << "  [Ablation " << r.id << "] " << r.label
                  << " acc=" << r.accuracy << " contam=" << r.contamination
                  << " KL=" << r.avg_kl << " ms=" << r.avg_ms << "\n";
    }

    // 3. Cold Unload & Reload on 5 blind facts (standalone + unified .asi)
    std::cout << "[Cold Reload] Testing standalone + unified .asi reload...\n";
    double cold_reload_max_logit_diff = 0.0;
    bool cold_reload_pass = false;
    {
        std::vector<QwenEngine::GenResult> pre_res(5);
        for (size_t i = 0; i < 5; ++i) pre_res[i] = run_native_query(i);

        std::string mem_asi = std::string(kTmpGenDir) + "/blind_memory.asi";
        std::string uni_asi = std::string(kTmpGenDir) + "/unified_qwen35_blind.asi";
        if (asi_mf_pack_asi_v2(ctx, mem_asi.c_str(), 0) != 0 ||
            asi_mf_pack_tail_into_unified_asi(kModelPath, ctx, uni_asi.c_str(), err, sizeof(err)) != 0) {
            std::cerr << "Cold reload pack failed: " << err << "\n";
            return 1;
        }

        asi_mf_destroy(ctx); ctx = nullptr;
        asi_mf_bridge_free(br1); br1 = nullptr;
        eng.close();

        if (!eng.open(uni_asi.c_str(), 512, 4)) return 1;
        if (asi_mf_bridge_load(kBridgePath, &br1, err, sizeof(err)) != 0) return 1;
        if (asi_mf_load_asi_v2(uni_asi.c_str(), &ctx, err, sizeof(err)) != 0) return 1;

        bool all_ok = true;
        for (size_t i = 0; i < 5; ++i) {
            auto post = run_native_query(i);
            for (size_t v = 0; v < pre_res[i].first_logits.size(); ++v) {
                double d = std::abs(static_cast<double>(pre_res[i].first_logits[v] - post.first_logits[v]));
                if (d > cold_reload_max_logit_diff) cold_reload_max_logit_diff = d;
            }
            if (!score_answer(facts[i], post.text)) all_ok = false;
        }
        cold_reload_pass = (cold_reload_max_logit_diff == 0.0 && all_ok);
        std::cout << "  [Cold Reload] max_logit_diff=" << cold_reload_max_logit_diff << " pass=" << cold_reload_pass << "\n";
    }

    // 4. Scale Benchmark (1k, 10k, 100k slots)
    std::cout << "[Scale Benchmark] Running 1k, 10k, 100k...\n";
    struct ScaleRow {
        uint32_t slots, d_k, d_v;
        double recall_top1, recall_ms, bridge_ms, eval_embd_ms, peak_rss_mb;
        uint64_t asi_bytes;
        double reload_ms, bytes_per_slot;
    };
    std::vector<ScaleRow> scale_rows;

    struct ScaleCfg { uint32_t slots; uint32_t d_v; };
    std::vector<ScaleCfg> scale_cfgs = {
        {1000, 10240},
        {10000, 10240},
        {100000, 512} // 100k * (1024+10240)*8 = 9.0 GB > 5.86 GB WSL RAM -> would OOM; d_v=512 fits cleanly
    };

    for (const auto &scfg : scale_cfgs) {
        AsiMfContext *sctx = asi_mf_create(scfg.slots + 64, 1024, scfg.d_v, 8, 64);
        asi_mf_set_clock_ns(sctx, T0);
        std::vector<int32_t> expected_slots(facts.size(), -1);
        for (size_t i = 0; i < facts.size(); ++i) {
            std::vector<double> vslice(scfg.d_v, 0.0);
            uint32_t copy_n = std::min<uint32_t>(scfg.d_v, DV);
            std::memcpy(vslice.data(), enc_facts[i].v_primary.data(), copy_n * sizeof(double));
            expected_slots[i] = asi_mf_commit_slot_deferred(
                sctx, enc_facts[i].k_primary.data(), vslice.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
        }
        int32_t s_last = expected_slots.back();
        std::vector<double> rand_v(scfg.d_v, 0.01);
        for (uint32_t s = static_cast<uint32_t>(facts.size()); s < scfg.slots; ++s) {
            auto rk = rand_unit_vec(1024, rng);
            s_last = asi_mf_commit_slot_deferred(
                sctx, rk.data(), rand_v.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
        }
        asi_mf_finalize_batch(sctx, scfg.slots, s_last, ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);

        int hits = 0;
        double rec_ms_sum = 0.0, br_ms_sum = 0.0, embd_ms_sum = 0.0;
        std::vector<double> vb(scfg.d_v, 0.0);
        std::vector<double> vb_full(DV, 0.0);
        for (size_t i = 0; i < facts.size(); ++i) {
            int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
            double tr0 = now_ms();
            asi_mf_recall(sctx, enc_facts[i].q_k.data(), room_proj, scope_all,
                          T0 + 60LL * 1000000000LL, 1, 1, 2.0, 0.01, 0.0, 1, idx, sc, vb.data(), &cnt);
            rec_ms_sum += (now_ms() - tr0);
            if (cnt > 0 && idx[0] == expected_slots[i]) hits++;

            if (i < 10) {
                std::fill(vb_full.begin(), vb_full.end(), 0.0);
                std::memcpy(vb_full.data(), vb.data(), std::min<uint32_t>(scfg.d_v, DV) * sizeof(double));
                std::vector<float> me(M * 1024, 0.0f); uint32_t nm = 0;
                double tb0 = now_ms();
                asi_mf_readout_from_v_blend(br1, vb_full.data(), 1.0, 1, me.data(), M, &nm);
                br_ms_sum += (now_ms() - tb0);
                if (nm > 0) {
                    auto g = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, me.data(), nm, "", 1);
                    embd_ms_sum += g.embd_ms;
                }
            }
        }

        std::string spath = std::string(kTmpGenDir) + "/scale_" + std::to_string(scfg.slots) + ".asi";
        asi_mf_pack_asi_v2(sctx, spath.c_str(), 0);
        uint64_t asi_bytes = fs::file_size(spath, ec);
        asi_mf_destroy(sctx); sctx = nullptr;

        double tload0 = now_ms();
        AsiMfContext *reloaded = nullptr;
        if (asi_mf_load_asi_v2(spath.c_str(), &reloaded, err, sizeof(err)) != 0) {
            std::cerr << "Scale reload failed: " << err << "\n";
            return 1;
        }
        double reload_ms = now_ms() - tload0;
        asi_mf_destroy(reloaded);

        ScaleRow sr{};
        sr.slots = scfg.slots;
        sr.d_k = 1024;
        sr.d_v = scfg.d_v;
        sr.recall_top1 = static_cast<double>(hits) / static_cast<double>(facts.size());
        sr.recall_ms = rec_ms_sum / static_cast<double>(facts.size());
        sr.bridge_ms = br_ms_sum / 10.0;
        sr.eval_embd_ms = embd_ms_sum / 10.0;
        sr.peak_rss_mb = current_peak_rss_mb();
        sr.asi_bytes = asi_bytes;
        sr.reload_ms = reload_ms;
        sr.bytes_per_slot = static_cast<double>(asi_bytes) / static_cast<double>(scfg.slots);
        scale_rows.push_back(sr);
        std::cout << "  [Scale " << sr.slots << "] top1=" << sr.recall_top1
                  << " recall_ms=" << sr.recall_ms << " asi_mb=" << (sr.asi_bytes / (1024.0 * 1024.0))
                  << " reload_ms=" << sr.reload_ms << " rss_mb=" << sr.peak_rss_mb << "\n";
    }

    // 5. 15-fact LILA_ASI_MODE=exact parity check
    std::cout << "[Exact Mode Parity] Running 15-fact LILA_ASI_MODE=exact check...\n";
    eng.close();
    setenv("LILA_ASI_MODE", "exact", 1);
    QwenEngine eng_exact;
    if (!eng_exact.open(kModelPath, 512, 4)) return 1;
    const size_t exact_n = 15;
    int exact_nat_hits = 0, exact_rag_hits = 0;
    for (size_t i = 0; i < exact_n; ++i) {
        size_t idx_f = sub20[i];
        int32_t idx[1] = {-1}; double sc[1] = {0}; uint32_t cnt = 0;
        std::vector<double> vb(DV, 0.0);
        asi_mf_recall(ctx, enc_facts[idx_f].q_k.data(), room_proj, scope_all, T0 + 60LL * 1000000000LL,
                      1, 1, 2.0, 0.01, 0.0, 1, idx, sc, vb.data(), &cnt);
        std::vector<float> me(2 * M * 1024, 0.0f); uint32_t nm = 0;
        if (cnt > 0 && sc[0] >= kTauAdmit) {
            int32_t csr_sel[4] = {-1}; uint32_t csr_cnt = 0;
            std::vector<double> qctx(8, 1.0);
            asi_mf_csr_pairing_select(ctx, qctx.data(), idx[0], room_proj, nullptr, nullptr, 1024,
                                      1.0, 0.0, 0.5, 0.2, csr_sel, &csr_cnt);
            if (csr_cnt > 0) {
                int32_t chain[2] = {idx[0], csr_sel[0]};
                asi_mf_readout_multi_slot(ctx, br1, chain, 2, T0 + 60LL * 1000000000LL, 0.0, -1.0, me.data(), 2 * M, &nm, nullptr);
            } else {
                asi_mf_readout_from_v_blend(br1, vb.data(), 1.0, 1, me.data(), M, &nm);
            }
        }
        auto nres = eng_exact.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, me.data(), nm);
        if (score_answer(facts[idx_f], nres.text)) exact_nat_hits++;

        std::string rag_ctx = facts[idx_f].is_two_hop
            ? ("Memory: " + facts[idx_f].fact_text + " " + facts[idx_f].aux_text)
            : ("Memory: " + facts[idx_f].fact_text);
        auto rres = eng_exact.generate_with_neural_mem(sys_prompt, facts[idx_f].query_text, nullptr, 0, rag_ctx);
        if (score_answer(facts[idx_f], rres.text)) exact_rag_hits++;
    }
    eng_exact.close();
    unsetenv("LILA_ASI_MODE");
    std::cout << "  [Exact Mode] native=" << exact_nat_hits << "/" << exact_n
              << " text_rag=" << exact_rag_hits << "/" << exact_n << "\n";

    uint8_t model_wsha_after[32] = {0};
    asi_mf_compute_model_weights_sha256(kModelPath, model_wsha_after, err, sizeof(err));
    bool model_untouched = (std::memcmp(model_wsha_before, model_wsha_after, 32) == 0);

    // Write exact JSON schema
    {
        std::ofstream jf(kOutJsonPath);
        jf << std::setprecision(6);
        jf << "{\n"
           << "  \"seed\": " << kSeed << ",\n"
           << "  \"frozen_bridge\": " << json_esc(kBridgePath) << ",\n"
           << "  \"frozen_tau_admit\": " << kTauAdmit << ",\n"
           << "  \"model_untouched\": " << (model_untouched ? "true" : "false") << ",\n"
           << "  \"n_blind_facts\": " << facts.size() << ",\n"
           << "  \"n_distractors\": " << distractors.size() << ",\n"
           << "  \"blind_eval\": {\n"
           << "    \"recall_top1\": " << (static_cast<double>(top1_hits) / facts.size()) << ",\n"
           << "    \"recall_top5\": " << (static_cast<double>(top5_hits) / facts.size()) << ",\n"
           << "    \"native_exact_acc\": " << (static_cast<double>(native_hits) / facts.size()) << ",\n"
           << "    \"text_rag_acc\": " << (static_cast<double>(rag_hits) / facts.size()) << ",\n"
           << "    \"no_mem_acc\": " << (static_cast<double>(nomem_hits) / facts.size()) << ",\n"
           << "    \"exact_mode_subset_n\": " << exact_n << ",\n"
           << "    \"exact_mode_native_acc\": " << (static_cast<double>(exact_nat_hits) / exact_n) << ",\n"
           << "    \"exact_mode_text_rag_acc\": " << (static_cast<double>(exact_rag_hits) / exact_n) << ",\n"
           << "    \"cold_reload_max_logit_diff\": " << cold_reload_max_logit_diff << ",\n"
           << "    \"cold_reload_pass\": " << (cold_reload_pass ? "true" : "false") << ",\n"
           << "    \"by_category\": [\n";
        for (size_t i = 0; i < cat_order.size(); ++i) {
            const auto &c = cat_order[i];
            const auto &cs = cat_map[c];
            jf << "      {\"category\": " << json_esc(c)
               << ", \"n\": " << cs.n
               << ", \"recall_top1\": " << (cs.n > 0 ? static_cast<double>(cs.top1) / cs.n : 0.0)
               << ", \"native_acc\": " << (cs.n > 0 ? static_cast<double>(cs.nat) / cs.n : 0.0)
               << ", \"text_rag_acc\": " << (cs.n > 0 ? static_cast<double>(cs.rag) / cs.n : 0.0)
               << "}" << (i + 1 < cat_order.size() ? "," : "") << "\n";
        }
        jf << "    ]\n  },\n"
           << "  \"adversarial_ablations\": [\n";
        for (size_t i = 0; i < abl_rows.size(); ++i) {
            const auto &r = abl_rows[i];
            jf << "    {\"id\": " << json_esc(r.id)
               << ", \"label\": " << json_esc(r.label)
               << ", \"n\": " << r.n
               << ", \"accuracy\": " << r.accuracy
               << ", \"contamination\": " << r.contamination
               << ", \"avg_kl\": " << r.avg_kl
               << ", \"avg_ms\": " << r.avg_ms
               << "}" << (i + 1 < abl_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n"
           << "  \"scale_benchmark\": [\n";
        for (size_t i = 0; i < scale_rows.size(); ++i) {
            const auto &sr = scale_rows[i];
            jf << "    {\"slots\": " << sr.slots
               << ", \"d_k\": " << sr.d_k
               << ", \"d_v\": " << sr.d_v
               << ", \"recall_top1\": " << sr.recall_top1
               << ", \"recall_ms\": " << sr.recall_ms
               << ", \"bridge_ms\": " << sr.bridge_ms
               << ", \"eval_embd_ms\": " << sr.eval_embd_ms
               << ", \"peak_rss_mb\": " << sr.peak_rss_mb
               << ", \"asi_bytes\": " << sr.asi_bytes
               << ", \"reload_ms\": " << sr.reload_ms
               << ", \"bytes_per_slot\": " << sr.bytes_per_slot
               << "}" << (i + 1 < scale_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n"
           << "  \"storage_per_slot\": {\n"
           << "    \"f64_total_bytes\": " << ((1024 + DV) * 8) << ",\n"
           << "    \"f32_equiv_bytes\": " << ((1024 + DV) * 4) << ",\n"
           << "    \"fp16_equiv_bytes\": " << ((1024 + DV) * 2) << ",\n"
           << "    \"utf8_text_avg_bytes\": " << utf8_text_avg_bytes << "\n"
           << "  }\n"
           << "}\n";
    }

    asi_mf_destroy(ctx);
    asi_mf_bridge_free(br1);
    std::cout << "PHASE_B_GENERALIZATION_COMPLETE\n";
    return 0;
}
