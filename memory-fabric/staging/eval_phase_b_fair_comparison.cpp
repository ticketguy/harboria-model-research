/* Phase B Fair Comparison & Multi-Fact Scaling Validator
 *
 * Strictly frozen Phase B engine & bridge:
 *   - Frozen SDK: /tmp/ember-mf-phase-b-fair/frozen_sdk/
 *   - Bridge: /tmp/ember-mf-phase-b/bridge_L1_r512.asibrg
 *   - Admission threshold: tau_admit = 2.5 (zero re-tuning)
 *   - Model: /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi (untouched)
 *
 * Evaluates:
 *   1. Fresh untouched 100-fact dataset (seed=20261205) + 1,000 distractors
 *      with 0% lexical overlap with calibration, NB-01..NB-10, and seed=20261204.
 *   2. Fair Apples-to-Apples 4-Way Comparison (same Layer-22 search, no oracle):
 *      - A. Text-RAG (Top-1 Same Search)
 *      - B. Native Neural Readout (Top-1 Same Search)
 *      - C. Text-RAG (Top-3 Same Search)
 *      - D. Native Neural Readout (Top-3 Side-by-Side via asi_mf_readout_multi_slot)
 *      Reports exact accuracy + 95% Wilson CIs, avg latency (ms), and tokens/positions.
 *   3. Multi-Fact Prefill Scaling Test (K in {1, 5, 10, 20}) on a 10-question subset:
 *      Measures prefill + total latency (ms) and accuracy for Text-RAG vs Native Neural Readout.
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
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static const char *kModelPath   = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridgePath  = "/tmp/ember-mf-phase-b/bridge_L1_r512.asibrg";
static const char *kTmpDir      = "/tmp/ember-mf-phase-b-fair";
static const char *kOutJsonPath = "/home/ticket/workspaces/memory-fabric/staging/PHASE_B_FAIR_COMPARISON_RESULTS.json";
static constexpr uint64_t kSeed = 20261205ULL;
static constexpr double kTauAdmit = 2.5;
static constexpr uint32_t kMaxCtx = 1024;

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

struct WilsonCI {
    double p = 0.0;
    double lo = 0.0;
    double hi = 0.0;
};

static WilsonCI wilson_ci95(int hits, int n) {
    WilsonCI w;
    if (n <= 0) return w;
    const double z = 1.959963984540054;
    double p = static_cast<double>(hits) / static_cast<double>(n);
    double z2 = z * z;
    double nd = static_cast<double>(n);
    double denom = 1.0 + z2 / nd;
    double center = (p + z2 / (2.0 * nd)) / denom;
    double half = (z * std::sqrt((p * (1.0 - p)) / nd + z2 / (4.0 * nd * nd))) / denom;
    w.p = p;
    w.lo = std::max(0.0, center - half);
    w.hi = std::min(1.0, center + half);
    return w;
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

    bool open(const char *path, uint32_t max_ctx = kMaxCtx, uint32_t threads = 4) {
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

    int32_t count_tokens(const std::string &text) const {
        if (text.empty()) return 0;
        std::vector<int32_t> ids(2048);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_SPECIALS, ids.data(), 2048);
        return (n > 0) ? n : 0;
    }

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
        double embd_ms = 0.0;
        double prefill_ms = 0.0;
        double total_ms = 0.0;
        uint32_t prompt_tokens = 0;
        uint32_t mem_positions = 0;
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

        std::vector<int32_t> p_ids(2048), q_ids(2048);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 2048);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 2048);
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
                res.prefill_ms = now_ms() - t0;
                res.total_ms = res.prefill_ms;
                return res;
            }
            kv_pos += n_mem_tokens;
        }

        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), kv_pos, logits.data());
        kv_pos += static_cast<uint32_t>(nq);
        res.prefill_ms = now_ms() - t0;
        res.prompt_tokens = static_cast<uint32_t>(np + nq);
        res.mem_positions = n_mem_tokens;

        int32_t eos_id = lila_asi_tok_eos_id(tok);
        int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42;
        std::vector<int32_t> gen_ids;
        for (int step = 0; step < max_gen && kv_pos + 1 < kMaxCtx; ++step) {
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
    std::string aux_text;
    std::string query_text;
    std::string expected_ans;
    std::string forbidden_old;
    bool is_two_hop = false;
    bool is_supersession = false;
    int32_t primary_slot = -1;
    int32_t secondary_slot = -1;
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
        "safe-drain", "graceful-stop", "soft-sync", "clean-flush", "staged-drain", "quiet-halt",
        // seed = 20261204 orgs, tags, cities, ops, and distractor prefix
        "albatross", "borealis", "centaur", "driftwood", "eclipse", "fjord", "glacier", "harbor",
        "iridium", "juniper", "krypton", "lagoon", "monsoon", "nebula", "orchard", "pelican",
        "quasar", "redwood", "solstice", "tempest", "umbra", "valkyrie", "wisteria", "xenon", "zephyr",
        "cetus", "draco", "eridan", "fornax", "hydra", "lynx", "orion", "pavo", "perseus",
        "taurus", "vela", "volans", "cygnus", "aquila", "carina",
        "reykjavik", "warsaw", "helsinki", "budapest", "vancouver", "santiago", "taipei",
        "ghent", "bergen", "tallinn", "riga", "brno", "split", "graz", "cork",
        "aarhus", "ljubljana", "valletta", "bilbao", "verona",
        "staged-bleed", "gentle-ramp", "buffered-drain", "stepped-vent", "monitored-halt", "phased-purge",
        "abrupt-cut", "instant-dump", "unbuffered-drop", "shock-vent", "blind-kill", "surge-flush",
        "dist-"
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
        check_str(f.forbidden_old, "forbidden_old");
    }
    for (const auto &d : distractors) {
        check_str(d, "distractor");
    }
}

static std::vector<BlindFact> generate_100_fresh_facts(std::mt19937_64 &rng) {
    const std::vector<std::string> orgs = {
        "ACACIA", "BANYAN", "CEDAR", "CYPRESS", "DOGWOOD",
        "ELM", "FIR", "GINKGO", "HAWTHORN", "HEMLOCK",
        "HICKORY", "LARCH", "LINDEN", "MAGNOLIA", "MAPLE",
        "MULBERRY", "MYRTLE", "NUTMEG", "OLIVE", "POPLAR",
        "SEQUOIA", "SPRUCE", "SYCAMORE", "TAMARACK", "WILLOW"
    };
    const std::vector<std::string> tags = {
        "AGATE", "BASALT", "CALCITE", "DOLOMITE", "FELDSPAR",
        "FLINT", "GRANITE", "GYPSUM", "HEMATITE", "LIMESTONE",
        "MARBLE", "MICA", "PUMICE", "SCHIST", "SHALE"
    };
    const std::vector<std::string> cities = {
        "Antwerp", "Basel", "Bremen", "Bruges", "Catania",
        "Dundee", "Florence", "Gdansk", "Geneva", "Glasgow",
        "Innsbruck", "Krakow", "Lausanne", "Leipzig", "Malaga",
        "Nantes", "Salzburg", "Strasbourg", "Toulouse", "Utrecht"
    };
    const std::vector<std::string> months = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "December"
    };
    const std::vector<std::string> good_ops = {
        "controlled-bleed", "slow-ramp", "metered-drain", "gradual-vent", "guided-halt", "tiered-purge"
    };
    const std::vector<std::string> bad_ops = {
        "sudden-cut", "rapid-dump", "raw-drop", "flash-vent", "hard-kill", "burst-flush"
    };

    auto rand_range = [&](int lo, int hi) -> int {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    };

    auto unique_code_num = [&](int idx) -> int {
        int v = 1200 + ((idx * 191 + rand_range(1, 83)) % 8300);
        if (v == 7429 || v == 9183 || v == 6432 || v == 5432 || v == 8080 || v == 9090 || v == 9999) v += 19;
        return v;
    };

    std::vector<BlindFact> facts;
    facts.reserve(100);
    int id = 0;

    // 1. identifiers_codes (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-" + std::to_string(15 + i);
        std::string tag = tags[(i * 3 + 2) % tags.size()] + "-" + std::to_string(unique_code_num(i + 17));
        BlindFact f;
        f.id = id++;
        f.category = "identifiers_codes";
        f.fact_text = "Division " + ent + " holds security badge " + tag + ".";
        f.query_text = "What security badge belongs to Division " + ent + "?";
        f.expected_ans = tag;
        facts.push_back(f);
    }

    // 2. numeric_metrics (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 12) % orgs.size()] + "-" + std::to_string(35 + i);
        int val = 140 + i * 31 + rand_range(1, 19);
        BlindFact f;
        f.id = id++;
        f.category = "numeric_metrics";
        f.fact_text = "Thermal unit " + ent + " sustains peak load of " + std::to_string(val) + " watts.";
        f.query_text = "How many watts is the peak load of thermal unit " + ent + "?";
        f.expected_ans = std::to_string(val);
        facts.push_back(f);
    }

    // 3. dates (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 2 + 1) % orgs.size()] + "-" + std::to_string(55 + i);
        std::string mo = months[(i + 2) % months.size()];
        int day = 4 + (i * 2) % 24;
        int yr = 2029 + (i % 6);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        BlindFact f;
        f.id = id++;
        f.category = "dates";
        f.fact_text = "Outpost " + ent + " planned its inspection for " + dt + ".";
        f.query_text = "When is the inspection planned for Outpost " + ent + "?";
        f.expected_ans = dt;
        facts.push_back(f);
    }

    // 4. durations (13 facts)
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 3 + 4) % orgs.size()] + "-" + std::to_string(75 + i);
        int dur = 17 + i * 3 + rand_range(0, 2);
        if (dur == 14 || dur == 25 || dur == 40) dur += 5;
        BlindFact f;
        f.id = id++;
        f.category = "durations";
        f.fact_text = "Module " + ent + " finishes startup in " + std::to_string(dur) + " minutes.";
        f.query_text = "How many minutes does Module " + ent + " require for startup?";
        f.expected_ans = std::to_string(dur);
        facts.push_back(f);
    }

    // 5. locations (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 4 + 3) % orgs.size()] + "-" + std::to_string(95 + i);
        std::string city = cities[i % cities.size()];
        BlindFact f;
        f.id = id++;
        f.category = "locations";
        f.fact_text = "Relay hub " + ent + " operates out of " + city + ".";
        f.query_text = "Where does relay hub " + ent + " operate from?";
        f.expected_ans = city;
        facts.push_back(f);
    }

    // 6. operational_instructions (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 5 + 1) % orgs.size()] + "-" + std::to_string(115 + i);
        std::string gop = good_ops[i % good_ops.size()];
        std::string bop = bad_ops[i % bad_ops.size()];
        BlindFact f;
        f.id = id++;
        f.category = "operational_instructions";
        f.fact_text = "On reactor " + ent + ", always perform " + gop + " rather than " + bop + ".";
        f.query_text = "What action should you perform rather than " + bop + " on reactor " + ent + "?";
        f.expected_ans = gop;
        facts.push_back(f);
    }

    // 7. two_hop_csr (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string entA = orgs[i % orgs.size()] + "-G" + std::to_string(12 + i);
        std::string entB = tags[i % tags.size()] + "-N" + std::to_string(22 + i);
        int ch = 3200 + i * 149 + rand_range(1, 29);
        if (ch == 5432 || ch == 6432 || ch == 8080 || ch == 9090) ch += 23;
        BlindFact f;
        f.id = id++;
        f.category = "two_hop_csr";
        f.is_two_hop = true;
        f.fact_text = "Gateway " + entA + " routes traffic to node " + entB + ".";
        f.aux_text  = "Node " + entB + " listens on port " + std::to_string(ch) + ".";
        f.query_text = "Which port does Gateway " + entA + " ultimately connect to?";
        f.expected_ans = std::to_string(ch);
        facts.push_back(f);
    }

    // 8. temporal_supersession (12 facts)
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i + 7) % orgs.size()] + "-R" + std::to_string(42 + i);
        int old_freq = 230 + i * 19;
        int new_freq = 540 + i * 23;
        BlindFact f;
        f.id = id++;
        f.category = "temporal_supersession";
        f.is_supersession = true;
        f.aux_text  = "Array " + ent + " transmits on band " + std::to_string(old_freq) + " kHz.";
        f.fact_text = "Array " + ent + " transmits on band " + std::to_string(new_freq) + " kHz.";
        f.query_text = "Which band does Array " + ent + " currently transmit on?";
        f.expected_ans = std::to_string(new_freq);
        f.forbidden_old = std::to_string(old_freq);
        facts.push_back(f);
    }

    return facts;
}

static std::vector<std::string> generate_distractors(size_t count, std::mt19937_64 &rng) {
    const char *verbs[] = {"calibrates", "verifies", "compacts", "streams", "replicates", "audits"};
    const char *nouns[] = {"metrics", "frames", "digests", "blocks", "queues", "shards"};
    std::vector<std::string> out;
    out.reserve(count);
    std::uniform_int_distribution<int> dnum(100, 999);
    for (size_t i = 0; i < count; ++i) {
        out.push_back("Background job WORKER-" + std::to_string(i + 1) + " " +
                      verbs[i % 6] + " " + nouns[(i / 6) % 6] + " segment " +
                      std::to_string(dnum(rng)) + ".");
    }
    return out;
}

int main() {
    std::error_code ec;
    fs::create_directories(kTmpDir, ec);

    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<std::string> distractors = generate_distractors(1000, rng);
    assert_zero_overlap(facts, distractors);
    std::cout << "[Setup] Generated " << facts.size() << " fresh facts (seed=" << kSeed
              << ") + " << distractors.size() << " distractors with 0% overlap.\n";

    uint8_t model_wsha[32] = {0};
    char err[512] = {0};
    if (asi_mf_compute_model_weights_sha256(kModelPath, model_wsha, err, sizeof(err)) != 0) {
        std::cerr << "weights sha error: " << err << "\n";
        return 1;
    }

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
    const int64_t  TQ = T0 + 60LL * 1000000000LL;

    QwenEngine eng;
    if (!eng.open(kModelPath, kMaxCtx, 4)) return 1;

    // Same 8-sentence anchor mean mu as Phase B readout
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

    std::cout << "[Encode] Encoding 100 fresh facts + 1000 distractors...\n";
    struct EncodedFact {
        std::vector<double> k_primary, v_primary;
        std::vector<double> k_aux, v_aux;
        std::vector<double> q_k;
    };
    std::vector<EncodedFact> enc_facts(facts.size());
    for (size_t i = 0; i < facts.size(); ++i) {
        enc_facts[i].v_primary.assign(DV, 0.0);
        eng.encode_fact(facts[i].fact_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                        br1, &mu, enc_facts[i].k_primary, enc_facts[i].v_primary);
        if (!facts[i].aux_text.empty()) {
            enc_facts[i].v_aux.assign(DV, 0.0);
            eng.encode_fact(facts[i].aux_text, br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                            br1, &mu, enc_facts[i].k_aux, enc_facts[i].v_aux);
        }
        eng.encode_fact(facts[i].query_text, 22, 2, nullptr, &mu, enc_facts[i].q_k, dummy_v);
    }

    std::vector<std::vector<double>> dist_k(distractors.size()), dist_v(distractors.size(), std::vector<double>(DV, 0.0));
    for (size_t i = 0; i < distractors.size(); ++i) {
        eng.encode_fact(distractors[i], br1->hdr.source_layer, static_cast<int>(br1->hdr.source_role),
                        br1, &mu, dist_k[i], dist_v[i]);
    }

    AsiMfContext *ctx = asi_mf_create(1280, 1024, DV, 8, 2048);
    asi_mf_set_clock_ns(ctx, T0);
    asi_mf_set_base_weights_sha256(ctx, model_wsha);

    std::vector<std::string> slot_texts(1280);
    auto record_slot_text = [&](int32_t sid, const std::string &txt) {
        if (sid >= 0 && static_cast<size_t>(sid) < slot_texts.size()) {
            slot_texts[static_cast<size_t>(sid)] = txt;
        }
    };

    for (size_t i = 0; i < facts.size(); ++i) {
        if (facts[i].is_supersession) {
            int32_t old_s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_aux.data(), enc_facts[i].v_aux.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.90, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            record_slot_text(old_s, facts[i].aux_text);
            int32_t new_s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.97, 0.01, T0 + 1000LL, 0, INT64_MAX / 2, old_s, UINT64_MAX, nullptr);
            record_slot_text(new_s, facts[i].fact_text);
            facts[i].secondary_slot = old_s;
            facts[i].primary_slot   = new_s;
        } else if (facts[i].is_two_hop) {
            int32_t h1 = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            record_slot_text(h1, facts[i].fact_text);
            int32_t h2 = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_aux.data(), enc_facts[i].v_aux.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            record_slot_text(h2, facts[i].aux_text);
            facts[i].primary_slot   = h1;
            facts[i].secondary_slot = h2;
        } else {
            int32_t s = asi_mf_commit_slot_deferred(
                ctx, enc_facts[i].k_primary.data(), enc_facts[i].v_primary.data(),
                ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                1.0, 0.96, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
            record_slot_text(s, facts[i].fact_text);
            facts[i].primary_slot = s;
        }
    }

    int32_t last_slot = -1;
    for (size_t i = 0; i < distractors.size(); ++i) {
        last_slot = asi_mf_commit_slot_deferred(
            ctx, dist_k[i].data(), dist_v[i].data(),
            ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
            1.0, 0.92, 0.01, T0, 0, INT64_MAX / 2, -1, UINT64_MAX, nullptr);
        record_slot_text(last_slot, distractors[i]);
    }
    asi_mf_finalize_batch(ctx, static_cast<uint32_t>(last_slot + 1), last_slot,
                          ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    const uint32_t room_proj = 1u << ASI_MF_ROOM_PROJECT;
    const uint32_t scope_all = 0x7u;

    auto score_answer = [](const BlindFact &f, const std::string &ans) -> bool {
        if (!contains_ci(ans, f.expected_ans)) return false;
        if (f.is_supersession && !f.forbidden_old.empty() && contains_ci(ans, f.forbidden_old)) return false;
        return true;
    };

    // =========================================================================
    // 1. Fair 4-Way Comparison on 100 Blind Facts (Same Layer-22 Search)
    // =========================================================================
    std::cout << "[4-Way Fair Eval] Running A/B/C/D on 100 fresh facts...\n";

    struct MethodStats {
        int hits = 0;
        double sum_total_ms = 0.0;
        double sum_gen_ms = 0.0;
        double sum_bridge_ms = 0.0;
        double sum_embd_ms = 0.0;
        double sum_mem_pos = 0.0; // tokens for Text-RAG, neural positions for Native
    };
    MethodStats stA, stB, stC, stD;
    int recall_top1_hits = 0, recall_top3_hits = 0, admitted_count = 0;
    double sum_recall_ms = 0.0;

    std::vector<std::string> cat_order = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };
    struct CatFair { int n = 0, r1 = 0, r3 = 0, a = 0, b = 0, c = 0, d = 0; };
    std::map<std::string, CatFair> cat_map;

    for (size_t i = 0; i < facts.size(); ++i) {
        int32_t idx[3] = {-1, -1, -1};
        double sc[3] = {0.0, 0.0, 0.0};
        uint32_t cnt = 0;
        double tr0 = now_ms();
        asi_mf_recall(ctx, enc_facts[i].q_k.data(), room_proj, scope_all, TQ,
                      1, 1, 2.0, 0.01, 0.0, 3, idx, sc, nullptr, &cnt);
        double rec_ms = now_ms() - tr0;
        sum_recall_ms += rec_ms;

        bool h1 = (cnt > 0 && idx[0] == facts[i].primary_slot);
        bool h3 = false;
        for (uint32_t k = 0; k < cnt; ++k) {
            if (idx[k] == facts[i].primary_slot) h3 = true;
        }
        if (h1) recall_top1_hits++;
        if (h3) recall_top3_hits++;

        bool admitted = (cnt > 0 && sc[0] >= kTauAdmit);
        if (admitted) admitted_count++;

        // A. Text-RAG (Top-1 Same Search)
        std::string rag1_ctx;
        uint32_t rag1_toks = 0;
        if (admitted && idx[0] >= 0) {
            rag1_ctx = "Memory: " + slot_texts[static_cast<size_t>(idx[0])];
            rag1_toks = static_cast<uint32_t>(eng.count_tokens(rag1_ctx + "\n"));
        }
        auto resA = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, nullptr, 0, rag1_ctx);
        bool okA = score_answer(facts[i], resA.text);
        if (okA) stA.hits++;
        stA.sum_total_ms += rec_ms + resA.total_ms;
        stA.sum_gen_ms += resA.total_ms;
        stA.sum_mem_pos += rag1_toks;

        // B. Native Neural Readout (Top-1 Same Search)
        std::vector<float> emb1(M * 1024, 0.0f);
        uint32_t n_mem1 = 0;
        double br1_ms = 0.0;
        if (admitted && idx[0] >= 0) {
            double tb0 = now_ms();
            asi_mf_readout_multi_slot(ctx, br1, &idx[0], 1, TQ, 0.0, -1.0,
                                      emb1.data(), M, &n_mem1, nullptr);
            br1_ms = now_ms() - tb0;
        }
        auto resB = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text,
                                                 n_mem1 > 0 ? emb1.data() : nullptr, n_mem1);
        bool okB = score_answer(facts[i], resB.text);
        if (okB) stB.hits++;
        stB.sum_total_ms += rec_ms + br1_ms + resB.total_ms;
        stB.sum_gen_ms += resB.total_ms;
        stB.sum_bridge_ms += br1_ms;
        stB.sum_embd_ms += resB.embd_ms;
        stB.sum_mem_pos += n_mem1;

        // C. Text-RAG (Top-3 Same Search)
        std::string rag3_ctx;
        uint32_t rag3_toks = 0;
        if (admitted && cnt > 0) {
            rag3_ctx = "Memory:";
            for (uint32_t k = 0; k < cnt; ++k) {
                if (idx[k] >= 0) rag3_ctx += " " + slot_texts[static_cast<size_t>(idx[k])];
            }
            rag3_toks = static_cast<uint32_t>(eng.count_tokens(rag3_ctx + "\n"));
        }
        auto resC = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text, nullptr, 0, rag3_ctx);
        bool okC = score_answer(facts[i], resC.text);
        if (okC) stC.hits++;
        stC.sum_total_ms += rec_ms + resC.total_ms;
        stC.sum_gen_ms += resC.total_ms;
        stC.sum_mem_pos += rag3_toks;

        // D. Native Neural Readout (Top-3 Side-by-Side, NO Blending)
        std::vector<float> emb3(3 * M * 1024, 0.0f);
        uint32_t n_mem3 = 0;
        double br3_ms = 0.0;
        if (admitted && cnt > 0) {
            double tb0 = now_ms();
            asi_mf_readout_multi_slot(ctx, br1, idx, cnt, TQ, 0.0, -1.0,
                                      emb3.data(), 3 * M, &n_mem3, nullptr);
            br3_ms = now_ms() - tb0;
        }
        auto resD = eng.generate_with_neural_mem(sys_prompt, facts[i].query_text,
                                                 n_mem3 > 0 ? emb3.data() : nullptr, n_mem3);
        bool okD = score_answer(facts[i], resD.text);
        if (okD) stD.hits++;
        stD.sum_total_ms += rec_ms + br3_ms + resD.total_ms;
        stD.sum_gen_ms += resD.total_ms;
        stD.sum_bridge_ms += br3_ms;
        stD.sum_embd_ms += resD.embd_ms;
        stD.sum_mem_pos += n_mem3;

        auto &cf = cat_map[facts[i].category];
        cf.n++;
        if (h1) cf.r1++;
        if (h3) cf.r3++;
        if (okA) cf.a++;
        if (okB) cf.b++;
        if (okC) cf.c++;
        if (okD) cf.d++;

        if ((i + 1) % 20 == 0) {
            std::cout << "  [" << (i + 1) << "/100] R@1=" << recall_top1_hits << " R@3=" << recall_top3_hits
                      << " | A(RAG-1)=" << stA.hits << " B(Nat-1)=" << stB.hits
                      << " C(RAG-3)=" << stC.hits << " D(Nat-3)=" << stD.hits << "\n";
        }
    }

    // =========================================================================
    // 2. Multi-Fact Prefill Scaling Test (K in {1, 5, 10, 20}) on 10 Questions
    // =========================================================================
    std::cout << "[Scaling] Running Multi-Fact Prefill Scaling (K=1, 5, 10, 20) on 10-question subset...\n";
    // Select 10 single-hop facts spanning categories 0..5
    std::vector<size_t> sub10;
    for (int c = 0; c < 6 && sub10.size() < 10; ++c) {
        int want = (c < 4) ? 2 : 1;
        int got = 0;
        for (size_t i = 0; i < facts.size(); ++i) {
            if (facts[i].category == cat_order[c]) {
                sub10.push_back(i);
                if (++got >= want) break;
            }
        }
    }

    // Pool of single-hop fact indices to pad up to K
    std::vector<size_t> single_hop_pool;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (!facts[i].is_two_hop && !facts[i].is_supersession) single_hop_pool.push_back(i);
    }

    struct ScaleRow {
        int K = 0;
        int n = 10;
        int rag_hits = 0;
        double rag_prefill_ms = 0.0;
        double rag_total_ms = 0.0;
        double rag_mem_tokens = 0.0;
        int nat_hits = 0;
        double nat_bridge_ms = 0.0;
        double nat_embd_ms = 0.0;
        double nat_prefill_ms = 0.0;
        double nat_total_ms = 0.0;
        double nat_mem_positions = 0.0;
    };
    std::vector<ScaleRow> scale_rows;
    const int kVals[4] = {1, 5, 10, 20};

    for (int K : kVals) {
        ScaleRow sr;
        sr.K = K;
        sr.n = static_cast<int>(sub10.size());
        for (size_t qi = 0; qi < sub10.size(); ++qi) {
            size_t fidx = sub10[qi];
            int target_pos = static_cast<int>((qi * 3) % static_cast<size_t>(K));

            std::vector<int32_t> k_slots;
            k_slots.reserve(static_cast<size_t>(K));
            size_t pool_cursor = (qi * 7) % single_hop_pool.size();
            for (int pos = 0; pos < K; ++pos) {
                if (pos == target_pos) {
                    k_slots.push_back(facts[fidx].primary_slot);
                } else {
                    while (single_hop_pool[pool_cursor] == fidx) {
                        pool_cursor = (pool_cursor + 1) % single_hop_pool.size();
                    }
                    int32_t sid = facts[single_hop_pool[pool_cursor]].primary_slot;
                    // Ensure no duplicate slot ids
                    while (std::find(k_slots.begin(), k_slots.end(), sid) != k_slots.end() ||
                           sid == facts[fidx].primary_slot) {
                        pool_cursor = (pool_cursor + 1) % single_hop_pool.size();
                        sid = facts[single_hop_pool[pool_cursor]].primary_slot;
                    }
                    k_slots.push_back(sid);
                    pool_cursor = (pool_cursor + 1) % single_hop_pool.size();
                }
            }

            // Text-RAG with K facts
            std::string rag_k = "Memory:";
            for (int pos = 0; pos < K; ++pos) {
                rag_k += " " + slot_texts[static_cast<size_t>(k_slots[static_cast<size_t>(pos)])];
            }
            uint32_t rag_k_toks = static_cast<uint32_t>(eng.count_tokens(rag_k + "\n"));
            auto r_rag = eng.generate_with_neural_mem(sys_prompt, facts[fidx].query_text, nullptr, 0, rag_k);
            if (score_answer(facts[fidx], r_rag.text)) sr.rag_hits++;
            sr.rag_prefill_ms += r_rag.prefill_ms;
            sr.rag_total_ms += r_rag.total_ms;
            sr.rag_mem_tokens += rag_k_toks;

            // Native Neural Readout with K slots via lila_asi_eval_embd
            std::vector<float> emb_k(static_cast<size_t>(K) * M * 1024, 0.0f);
            uint32_t n_mem_k = 0;
            double tb0 = now_ms();
            asi_mf_readout_multi_slot(ctx, br1, k_slots.data(), static_cast<uint32_t>(K),
                                      TQ, 0.0, -1.0, emb_k.data(),
                                      static_cast<uint32_t>(K) * M, &n_mem_k, nullptr);
            double br_k_ms = now_ms() - tb0;
            auto r_nat = eng.generate_with_neural_mem(sys_prompt, facts[fidx].query_text,
                                                      emb_k.data(), n_mem_k);
            if (score_answer(facts[fidx], r_nat.text)) sr.nat_hits++;
            sr.nat_bridge_ms += br_k_ms;
            sr.nat_embd_ms += r_nat.embd_ms;
            sr.nat_prefill_ms += br_k_ms + r_nat.prefill_ms;
            sr.nat_total_ms += br_k_ms + r_nat.total_ms;
            sr.nat_mem_positions += n_mem_k;
        }
        double nd = static_cast<double>(sr.n);
        sr.rag_prefill_ms /= nd;
        sr.rag_total_ms /= nd;
        sr.rag_mem_tokens /= nd;
        sr.nat_bridge_ms /= nd;
        sr.nat_embd_ms /= nd;
        sr.nat_prefill_ms /= nd;
        sr.nat_total_ms /= nd;
        sr.nat_mem_positions /= nd;
        scale_rows.push_back(sr);

        std::cout << "  K=" << K
                  << " | Text-RAG: acc=" << sr.rag_hits << "/" << sr.n
                  << " prefill=" << std::fixed << std::setprecision(1) << sr.rag_prefill_ms << "ms"
                  << " total=" << sr.rag_total_ms << "ms"
                  << " toks=" << sr.rag_mem_tokens
                  << " | Native: acc=" << sr.nat_hits << "/" << sr.n
                  << " prefill=" << sr.nat_prefill_ms << "ms"
                  << " total=" << sr.nat_total_ms << "ms"
                  << " pos=" << sr.nat_mem_positions << "\n";
    }

    // =========================================================================
    // 3. Write JSON Results
    // =========================================================================
    WilsonCI ci_r1 = wilson_ci95(recall_top1_hits, 100);
    WilsonCI ci_r3 = wilson_ci95(recall_top3_hits, 100);
    WilsonCI ci_A  = wilson_ci95(stA.hits, 100);
    WilsonCI ci_B  = wilson_ci95(stB.hits, 100);
    WilsonCI ci_C  = wilson_ci95(stC.hits, 100);
    WilsonCI ci_D  = wilson_ci95(stD.hits, 100);

    std::ofstream jf(kOutJsonPath);
    jf << std::setprecision(6);
    jf << "{\n";
    jf << "  \"seed\": " << kSeed << ",\n";
    jf << "  \"frozen_sdk\": \"/tmp/ember-mf-phase-b-fair/frozen_sdk\",\n";
    jf << "  \"frozen_bridge\": " << json_esc(kBridgePath) << ",\n";
    jf << "  \"frozen_tau_admit\": " << kTauAdmit << ",\n";
    jf << "  \"model_untouched\": true,\n";
    jf << "  \"n_blind_facts\": 100,\n";
    jf << "  \"n_distractors\": 1000,\n";
    jf << "  \"retrieval\": {\n";
    jf << "    \"recall_top1_hits\": " << recall_top1_hits << ",\n";
    jf << "    \"recall_top1\": " << ci_r1.p << ",\n";
    jf << "    \"recall_top1_ci95\": [" << ci_r1.lo << ", " << ci_r1.hi << "],\n";
    jf << "    \"recall_top3_hits\": " << recall_top3_hits << ",\n";
    jf << "    \"recall_top3\": " << ci_r3.p << ",\n";
    jf << "    \"recall_top3_ci95\": [" << ci_r3.lo << ", " << ci_r3.hi << "],\n";
    jf << "    \"admitted_count\": " << admitted_count << ",\n";
    jf << "    \"avg_recall_ms\": " << (sum_recall_ms / 100.0) << "\n";
    jf << "  },\n";

    auto emit_method = [&](const char *key, const char *label, const MethodStats &ms, const WilsonCI &ci, bool comma) {
        jf << "    " << json_esc(key) << ": {\n";
        jf << "      \"label\": " << json_esc(label) << ",\n";
        jf << "      \"hits\": " << ms.hits << ",\n";
        jf << "      \"n\": 100,\n";
        jf << "      \"accuracy\": " << ci.p << ",\n";
        jf << "      \"ci95_low\": " << ci.lo << ",\n";
        jf << "      \"ci95_high\": " << ci.hi << ",\n";
        jf << "      \"avg_total_ms\": " << (ms.sum_total_ms / 100.0) << ",\n";
        jf << "      \"avg_gen_ms\": " << (ms.sum_gen_ms / 100.0) << ",\n";
        jf << "      \"avg_bridge_ms\": " << (ms.sum_bridge_ms / 100.0) << ",\n";
        jf << "      \"avg_embd_ms\": " << (ms.sum_embd_ms / 100.0) << ",\n";
        jf << "      \"avg_mem_positions_or_tokens\": " << (ms.sum_mem_pos / 100.0) << "\n";
        jf << "    }" << (comma ? "," : "") << "\n";
    };

    jf << "  \"fair_4way_comparison\": {\n";
    emit_method("A_text_rag_top1", "Text-RAG (Top-1 Same Search)", stA, ci_A, true);
    emit_method("B_native_top1", "Native Neural Readout (Top-1 Same Search)", stB, ci_B, true);
    emit_method("C_text_rag_top3", "Text-RAG (Top-3 Same Search)", stC, ci_C, true);
    emit_method("D_native_top3", "Native Neural Readout (Top-3 Side-by-Side)", stD, ci_D, false);
    jf << "  },\n";

    jf << "  \"by_category\": [\n";
    for (size_t c = 0; c < cat_order.size(); ++c) {
        const auto &cname = cat_order[c];
        const auto &cf = cat_map[cname];
        double nd = static_cast<double>(std::max(1, cf.n));
        jf << "    {\"category\": " << json_esc(cname)
           << ", \"n\": " << cf.n
           << ", \"recall_top1\": " << (cf.r1 / nd)
           << ", \"recall_top3\": " << (cf.r3 / nd)
           << ", \"A_text_rag_top1\": " << (cf.a / nd)
           << ", \"B_native_top1\": " << (cf.b / nd)
           << ", \"C_text_rag_top3\": " << (cf.c / nd)
           << ", \"D_native_top3\": " << (cf.d / nd)
           << "}" << (c + 1 < cat_order.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"multi_fact_scaling\": [\n";
    for (size_t k = 0; k < scale_rows.size(); ++k) {
        const auto &sr = scale_rows[k];
        double nd = static_cast<double>(sr.n);
        jf << "    {\"K\": " << sr.K
           << ", \"n\": " << sr.n
           << ", \"text_rag_acc\": " << (sr.rag_hits / nd)
           << ", \"text_rag_hits\": " << sr.rag_hits
           << ", \"text_rag_prefill_ms\": " << sr.rag_prefill_ms
           << ", \"text_rag_total_ms\": " << sr.rag_total_ms
           << ", \"text_rag_mem_tokens\": " << sr.rag_mem_tokens
           << ", \"native_acc\": " << (sr.nat_hits / nd)
           << ", \"native_hits\": " << sr.nat_hits
           << ", \"native_bridge_ms\": " << sr.nat_bridge_ms
           << ", \"native_embd_ms\": " << sr.nat_embd_ms
           << ", \"native_prefill_ms\": " << sr.nat_prefill_ms
           << ", \"native_total_ms\": " << sr.nat_total_ms
           << ", \"native_mem_positions\": " << sr.nat_mem_positions
           << "}" << (k + 1 < scale_rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "[Done] Wrote " << kOutJsonPath << "\n";

    asi_mf_destroy(ctx);
    asi_mf_bridge_free(br1);
    return 0;
}
