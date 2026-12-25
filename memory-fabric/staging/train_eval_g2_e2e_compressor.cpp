#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "memory_fabric_quant.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

static const char *kModelPath = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridge256Path = "/home/ticket/workspaces/memory-fabric/staging/build/bridges/bridge_L1_r256.asibrg";
static const char *kCodebooksPath = "/home/ticket/workspaces/memory-fabric/staging/build/g2_codebooks.bin";
static constexpr uint64_t kSeed = 20261205ULL;
static constexpr uint64_t kTrainSeed = 99887766ULL;
static constexpr uint32_t kMaxCtx = 1024;
static constexpr uint32_t kTrigramDim = 256;
static constexpr uint32_t kMetaIdxBytesPerSlot = 320u; /* 256 B 2-bit sketch + 64 B slot metadata */
static constexpr uint32_t kBottleneckDim = 16;

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool is_word_char(unsigned char c) {
    return std::isalnum(c) != 0;
}

static bool contains_word(const std::string &hay, const std::string &needle) {
    if (needle.empty()) return false;
    std::string h = to_lower_str(hay);
    std::string n = to_lower_str(needle);
    size_t pos = 0;
    while ((pos = h.find(n, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !is_word_char(static_cast<unsigned char>(h[pos - 1]));
        size_t end = pos + n.size();
        bool right_ok = (end >= h.size()) || !is_word_char(static_cast<unsigned char>(h[end]));
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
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

static double dot_vec(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static std::pair<double, double> wilson_ci95(int hits, int n) {
    if (n <= 0) return {0.0, 0.0};
    const double z = 1.959963984540054;
    double p = static_cast<double>(hits) / static_cast<double>(n);
    double z2 = z * z, nd = static_cast<double>(n);
    double denom = 1.0 + z2 / nd;
    double center = (p + z2 / (2.0 * nd)) / denom;
    double half = (z * std::sqrt((p * (1.0 - p)) / nd + z2 / (4.0 * nd * nd))) / denom;
    return {std::max(0.0, center - half), std::min(1.0, center + half)};
}

struct DualSeqCapture {
    uint32_t dim = 1024;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    std::vector<float> l22_seq;
    uint32_t l22_tokens = 0;
};

static void dual_seq_cb(void *user_ctx, uint32_t layer_idx, int role,
                        const float *act, uint32_t n_tokens, uint32_t dim) {
    auto *dc = static_cast<DualSeqCapture *>(user_ctx);
    if (!dc || !act || n_tokens == 0 || dim != dc->dim) return;
    if (layer_idx == 1u && role == 0) {
        dc->l1_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim);
        dc->l1_tokens = n_tokens;
    }
    if (layer_idx == 22u && role == 2) {
        dc->l22_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim);
        dc->l22_tokens = n_tokens;
    }
}

static std::vector<double> build_trigram_vec(const std::string &text) {
    std::string clean;
    clean.reserve(text.size() + 2);
    clean.push_back(' ');
    for (unsigned char c : text) {
        if (std::isalnum(c)) clean.push_back(static_cast<char>(std::tolower(c)));
        else if (clean.back() != ' ') clean.push_back(' ');
    }
    if (clean.back() != ' ') clean.push_back(' ');
    std::vector<double> v(kTrigramDim, 0.0);
    for (size_t i = 0; i + 3 <= clean.size(); ++i) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t j = 0; j < 3; ++j) {
            h ^= static_cast<unsigned char>(clean[i + j]);
            h *= 1099511628211ULL;
        }
        uint32_t idx = static_cast<uint32_t>(h % kTrigramDim);
        double sgn = ((h >> 63) & 1ULL) ? -1.0 : 1.0;
        v[idx] += sgn;
    }
    l2_norm(v);
    return v;
}

static bool is_stop_piece(const std::string &piece) {
    static const std::unordered_set<std::string> kStop = {
        "", "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of",
        "to", "for", "by", "with", "from", "as", "that", "this", "what", "which",
        "who", "where", "when", "how", "many", "much", "does", "do", "did", "has",
        "have", "had", "can", "will", "be", "it", "its", "and", "or", "you", "your",
        "should", "always", "rather", "than", "holds", "planned", "finishes",
        "operates", "out", "sustains", "belongs", "require", "currently", "ultimately",
        "connect", "transmits", "listens", "routes", "traffic"
    };
    std::string trimmed;
    for (unsigned char c : piece) {
        if (std::isalnum(c) || c == '-') trimmed.push_back(static_cast<char>(std::tolower(c)));
    }
    if (trimmed.empty()) return true;
    return kStop.count(trimmed) > 0;
}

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

static std::vector<BlindFact> generate_100_fresh_facts(std::mt19937_64 &rng) {
    const std::vector<std::string> orgs = {
        "ACACIA", "BANYAN", "CEDAR", "CYPRESS", "DOGWOOD", "ELM", "FIR", "GINKGO", "HAWTHORN", "HEMLOCK",
        "HICKORY", "LARCH", "LINDEN", "MAGNOLIA", "MAPLE", "MULBERRY", "MYRTLE", "NUTMEG", "OLIVE", "POPLAR",
        "SEQUOIA", "SPRUCE", "SYCAMORE", "TAMARACK", "WILLOW"
    };
    const std::vector<std::string> tags = {
        "AGATE", "BASALT", "CALCITE", "DOLOMITE", "FELDSPAR", "FLINT", "GRANITE", "GYPSUM", "HEMATITE",
        "LIMESTONE", "MARBLE", "MICA", "PUMICE", "SCHIST", "SHALE"
    };
    const std::vector<std::string> cities = {
        "Antwerp", "Basel", "Bremen", "Bruges", "Catania", "Dundee", "Florence", "Gdansk", "Geneva", "Glasgow",
        "Innsbruck", "Krakow", "Lausanne", "Leipzig", "Malaga", "Nantes", "Salzburg", "Strasbourg", "Toulouse", "Utrecht"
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

    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-" + std::to_string(15 + i);
        std::string tag = tags[(i * 3 + 2) % tags.size()] + "-" + std::to_string(unique_code_num(i + 17));
        BlindFact f; f.id = id++; f.category = "identifiers_codes";
        f.fact_text = "Division " + ent + " holds security badge " + tag + ".";
        f.query_text = "What security badge belongs to Division " + ent + "?";
        f.expected_ans = tag;
        facts.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 12) % orgs.size()] + "-" + std::to_string(35 + i);
        int val = 140 + i * 31 + rand_range(1, 19);
        BlindFact f; f.id = id++; f.category = "numeric_metrics";
        f.fact_text = "Thermal unit " + ent + " sustains peak load of " + std::to_string(val) + " watts.";
        f.query_text = "How many watts is the peak load of thermal unit " + ent + "?";
        f.expected_ans = std::to_string(val);
        facts.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 2 + 1) % orgs.size()] + "-" + std::to_string(55 + i);
        std::string mo = months[(i + 2) % months.size()];
        int day = 4 + (i * 2) % 24;
        int yr = 2029 + (i % 6);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        BlindFact f; f.id = id++; f.category = "dates";
        f.fact_text = "Outpost " + ent + " planned its inspection for " + dt + ".";
        f.query_text = "When is the inspection planned for Outpost " + ent + "?";
        f.expected_ans = dt;
        facts.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i * 3 + 4) % orgs.size()] + "-" + std::to_string(75 + i);
        int dur = 17 + i * 3 + rand_range(0, 2);
        if (dur == 14 || dur == 25 || dur == 40) dur += 5;
        BlindFact f; f.id = id++; f.category = "durations";
        f.fact_text = "Module " + ent + " finishes startup in " + std::to_string(dur) + " minutes.";
        f.query_text = "How many minutes does Module " + ent + " require for startup?";
        f.expected_ans = std::to_string(dur);
        facts.push_back(f);
    }
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 4 + 3) % orgs.size()] + "-" + std::to_string(95 + i);
        std::string city = cities[i % cities.size()];
        BlindFact f; f.id = id++; f.category = "locations";
        f.fact_text = "Relay hub " + ent + " operates out of " + city + ".";
        f.query_text = "Where does relay hub " + ent + " operate from?";
        f.expected_ans = city;
        facts.push_back(f);
    }
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i * 5 + 1) % orgs.size()] + "-" + std::to_string(115 + i);
        std::string gop = good_ops[i % good_ops.size()];
        std::string bop = bad_ops[i % bad_ops.size()];
        BlindFact f; f.id = id++; f.category = "operational_instructions";
        f.fact_text = "On reactor " + ent + ", always perform " + gop + " rather than " + bop + ".";
        f.query_text = "What action should you perform rather than " + bop + " on reactor " + ent + "?";
        f.expected_ans = gop;
        facts.push_back(f);
    }
    for (int i = 0; i < 12; ++i) {
        std::string entA = orgs[i % orgs.size()] + "-G" + std::to_string(12 + i);
        std::string entB = tags[i % tags.size()] + "-N" + std::to_string(22 + i);
        int ch = 3200 + i * 149 + rand_range(1, 29);
        if (ch == 5432 || ch == 6432 || ch == 8080 || ch == 9090) ch += 23;
        BlindFact f; f.id = id++; f.category = "two_hop_csr"; f.is_two_hop = true;
        f.fact_text = "Gateway " + entA + " routes traffic to node " + entB + ".";
        f.aux_text  = "Node " + entB + " listens on port " + std::to_string(ch) + ".";
        f.query_text = "Which port does Gateway " + entA + " ultimately connect to?";
        f.expected_ans = std::to_string(ch);
        facts.push_back(f);
    }
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i + 7) % orgs.size()] + "-R" + std::to_string(42 + i);
        int old_freq = 230 + i * 19;
        int new_freq = 540 + i * 23;
        BlindFact f; f.id = id++; f.category = "temporal_supersession"; f.is_supersession = true;
        f.aux_text  = "Array " + ent + " transmits on band " + std::to_string(old_freq) + " kHz.";
        f.fact_text = "Array " + ent + " transmits on band " + std::to_string(new_freq) + " kHz.";
        f.query_text = "Which band does Array " + ent + " currently transmit on?";
        f.expected_ans = std::to_string(new_freq);
        f.forbidden_old = std::to_string(old_freq);
        facts.push_back(f);
    }
    return facts;
}

/* Strictly disjoint 64-fact synthetic training split (0 overlap with blind 100) */
static std::vector<BlindFact> generate_64_disjoint_train_facts(std::mt19937_64 &rng,
                                                               const std::vector<BlindFact> &blind100) {
    const std::vector<std::string> orgs = {
        "ALPINE", "BOREAL", "COBALT", "DELTA", "EMBER", "FALCON", "GLACIER", "HORIZON",
        "INDIGO", "JASPER", "KESTREL", "LANTERN", "MERIDIAN", "NIMBUS", "ORION", "PRISM"
    };
    const std::vector<std::string> tags = {
        "QUARTZ", "ONYX", "TOPAZ", "ZIRCON", "BERYL", "OPAL", "GARNET", "PYRITE",
        "SPINEL", "RUBY", "AMBER", "JADE"
    };
    const std::vector<std::string> cities = {
        "Zurich", "Vienna", "Prague", "Lisbon", "Porto", "Oslo",
        "Bergen", "Turin", "Naples", "Bilbao", "Lyon", "Graz", "Bern"
    };
    const std::vector<std::string> months = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    auto rand_range = [&](int lo, int hi) -> int {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    };

    std::vector<BlindFact> train;
    train.reserve(64);
    int id = 0;

    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-T" + std::to_string(200 + i);
        std::string tag = tags[i % tags.size()] + "-" + std::to_string(9100 + i * 37 + rand_range(1, 17));
        BlindFact f; f.id = id++; f.category = "identifiers_codes";
        f.fact_text = "Division " + ent + " holds security badge " + tag + ".";
        f.query_text = "What security badge belongs to Division " + ent + "?";
        f.expected_ans = tag;
        train.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 3) % orgs.size()] + "-T" + std::to_string(300 + i);
        int val = 55 + i * 5 + rand_range(0, 3);
        BlindFact f; f.id = id++; f.category = "numeric_metrics";
        f.fact_text = "Thermal unit " + ent + " sustains peak load of " + std::to_string(val) + " watts.";
        f.query_text = "How many watts is the peak load of thermal unit " + ent + "?";
        f.expected_ans = std::to_string(val);
        train.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 6) % orgs.size()] + "-T" + std::to_string(400 + i);
        std::string mo = months[i % months.size()];
        int day = 1 + (i * 2) % 27;
        int yr = 2021 + (i % 7);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        BlindFact f; f.id = id++; f.category = "dates";
        f.fact_text = "Outpost " + ent + " planned its inspection for " + dt + ".";
        f.query_text = "When is the inspection planned for Outpost " + ent + "?";
        f.expected_ans = dt;
        train.push_back(f);
    }
    for (int i = 0; i < 13; ++i) {
        std::string ent = orgs[(i + 9) % orgs.size()] + "-T" + std::to_string(500 + i);
        std::string city = cities[i % cities.size()];
        BlindFact f; f.id = id++; f.category = "locations";
        f.fact_text = "Relay hub " + ent + " operates out of " + city + ".";
        f.query_text = "Where does relay hub " + ent + " operate from?";
        f.expected_ans = city;
        train.push_back(f);
    }
    for (int i = 0; i < 12; ++i) {
        std::string ent = orgs[(i + 12) % orgs.size()] + "-T" + std::to_string(600 + i);
        int dur = 3 + i;
        BlindFact f; f.id = id++; f.category = "durations";
        f.fact_text = "Module " + ent + " finishes startup in " + std::to_string(dur) + " minutes.";
        f.query_text = "How many minutes does Module " + ent + " require for startup?";
        f.expected_ans = std::to_string(dur);
        train.push_back(f);
    }

    /* Assert 0 overlap with 100 blind facts */
    std::unordered_set<std::string> blind_facts_set, blind_queries_set, blind_ans_set;
    for (const auto &b : blind100) {
        blind_facts_set.insert(b.fact_text);
        blind_queries_set.insert(b.query_text);
        blind_ans_set.insert(b.expected_ans);
    }
    int overlap_count = 0;
    for (const auto &t : train) {
        if (blind_facts_set.count(t.fact_text) || blind_queries_set.count(t.query_text) || blind_ans_set.count(t.expected_ans)) {
            overlap_count++;
        }
    }
    assert(overlap_count == 0 && "Training split must have 0 overlap with 100 blind facts");
    std::cout << "TRAIN_SPLIT size=" << train.size() << " blind_overlap=" << overlap_count << "\n" << std::flush;
    return train;
}

static std::vector<std::string> generate_distractors(size_t count, std::mt19937_64 &rng) {
    const char *verbs[] = {"calibrates", "verifies", "compacts", "streams", "replicates", "audits"};
    const char *nouns[] = {"metrics", "frames", "digests", "blocks", "queues", "shards"};
    std::vector<std::string> out;
    out.reserve(count);
    std::uniform_int_distribution<int> dnum(100, 999);
    for (size_t i = 0; i < count; ++i) {
        out.push_back("Background job WORKER-" + std::to_string(i + 1) + " " +
                      verbs[i % 6] + " " + nouns[(i / 6) % 6] + " segment " + std::to_string(dnum(rng)) + ".");
    }
    return out;
}

struct Engine {
    LilaAsiModel *model = nullptr;
    LilaAsiSession *sess = nullptr;
    LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{};
    DualSeqCapture cap{};
    std::vector<float> dummy_logits;

    bool open(const char *path) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) { std::cerr << "open failed: " << err << "\n"; return false; }
        lila_asi_model_info(model, &cfg);
        cap.dim = cfg.hidden_size;
        dummy_logits.assign(cfg.vocab_size, 0.0f);
        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, kMaxCtx, 4, err, sizeof(err));
        if (!tok || !sess) return false;
        lila_asi_session_set_calib_hook(sess, dual_seq_cb, &cap);
        return true;
    }
    ~Engine() {
        if (sess) lila_asi_session_free(sess);
        if (tok) lila_asi_tok_free(tok);
        if (model) lila_asi_close(model);
    }

    void encode_seq(const std::string &text,
                    const std::vector<double> *mu,
                    std::vector<double> &k_entity,
                    std::vector<double> &k_trigram,
                    std::vector<double> &k_base_out,
                    std::vector<float> &out_l1_seq,
                    uint32_t &out_l1_tokens) {
        cap.l1_tokens = 0; cap.l22_tokens = 0;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n > 0) lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());

        uint32_t nt = cap.l22_tokens;
        k_base_out.assign(1024, 0.0);
        k_entity.assign(1024, 0.0);
        uint32_t ent_cnt = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const float *r = cap.l22_seq.data() + static_cast<size_t>(t) * 1024u;
            for (uint32_t d = 0; d < 1024u; ++d) k_base_out[d] += r[d];
            std::string piece(64, '\0');
            int32_t plen = (t < static_cast<uint32_t>(n))
                ? lila_asi_tok_decode(tok, &ids[t], 1, piece.data(), piece.size()) : 0;
            if (plen > 0) piece.resize(static_cast<size_t>(plen)); else piece.clear();
            if (!is_stop_piece(piece)) {
                for (uint32_t d = 0; d < 1024u; ++d) k_entity[d] += r[d];
                ent_cnt++;
            }
        }
        if (nt > 0) {
            double inv = 1.0 / nt;
            for (double &x : k_base_out) x *= inv;
        }
        if (ent_cnt > 0) {
            double inv = 1.0 / ent_cnt;
            for (double &x : k_entity) x *= inv;
        } else {
            k_entity = k_base_out;
        }
        l2_norm(k_base_out);
        l2_norm(k_entity);
        if (mu) {
            k_base_out = center_norm(k_base_out, *mu);
            k_entity = center_norm(k_entity, *mu);
        }
        k_trigram = build_trigram_vec(text);
        out_l1_seq = cap.l1_seq;
        out_l1_tokens = cap.l1_tokens;
    }

    double eval_ce_loss(const std::string &sys_prompt,
                        const std::string &user_question,
                        const float *mem_embds,
                        uint32_t n_mem_tokens,
                        const std::vector<int32_t> &ans_ids) {
        if (ans_ids.empty()) return 0.0;
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> p_ids(1024), q_ids(1024);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 1024);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 1024);
        std::vector<float> logits(cfg.vocab_size, 0.0f);
        uint32_t pos = 0;
        lila_asi_eval_batch(sess, p_ids.data(), static_cast<uint32_t>(np), pos, logits.data());
        pos += static_cast<uint32_t>(np);
        if (mem_embds && n_mem_tokens > 0) {
            if (lila_asi_eval_embd(sess, mem_embds, n_mem_tokens, pos, nullptr, nullptr,
                                   LILA_ASI_MROPE_INTERLEAVED, 0, nullptr, logits.data()) != 0)
                return 20.0;
            pos += n_mem_tokens;
        }
        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), pos, logits.data());
        pos += static_cast<uint32_t>(nq);

        double total_nll = 0.0;
        for (size_t t = 0; t < ans_ids.size(); ++t) {
            float max_l = logits[0];
            for (uint32_t v = 1; v < cfg.vocab_size; ++v) {
                if (logits[v] > max_l) max_l = logits[v];
            }
            double sum_exp = 0.0;
            for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
                sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
            }
            double lse = static_cast<double>(max_l) + std::log(sum_exp);
            double nll = lse - static_cast<double>(logits[ans_ids[t]]);
            total_nll += nll;
            if (t + 1 < ans_ids.size()) {
                if (lila_asi_eval_token(sess, ans_ids[t], pos++, logits.data()) != 0) break;
            }
        }
        return total_nll / static_cast<double>(ans_ids.size());
    }

    std::string generate(const std::string &sys_prompt,
                         const std::string &user_question,
                         const float *mem_embds,
                         uint32_t n_mem_tokens,
                         int max_gen = 16) {
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> p_ids(1024), q_ids(1024);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 1024);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 1024);
        std::vector<float> logits(cfg.vocab_size, 0.0f);
        uint32_t pos = 0;
        lila_asi_eval_batch(sess, p_ids.data(), static_cast<uint32_t>(np), pos, logits.data());
        pos += static_cast<uint32_t>(np);
        if (mem_embds && n_mem_tokens > 0) {
            if (lila_asi_eval_embd(sess, mem_embds, n_mem_tokens, pos, nullptr, nullptr,
                                   LILA_ASI_MROPE_INTERLEAVED, 0, nullptr, logits.data()) != 0)
                return "[ERR_EMBD]";
            pos += n_mem_tokens;
        }
        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), pos, logits.data());
        pos += static_cast<uint32_t>(nq);

        int32_t eos_id = lila_asi_tok_eos_id(tok);
        int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42;
        std::vector<int32_t> gen_ids;
        for (int s = 0; s < max_gen && pos + 1 < kMaxCtx; ++s) {
            int32_t nxt = lila_asi_sample(logits.data(), cfg.vocab_size, 0.0f, 1, 1.0f, &rng);
            if (nxt < 0 || nxt == eos_id || (im_end_id >= 0 && nxt == im_end_id)) break;
            gen_ids.push_back(nxt);
            if (lila_asi_eval_token(sess, nxt, pos++, logits.data()) != 0) break;
        }
        std::string out(512, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, gen_ids.data(), static_cast<uint32_t>(gen_ids.size()), out.data(), out.size());
        if (dlen > 0) out.resize(static_cast<size_t>(dlen)); else out.clear();
        return out;
    }
};

struct Codebook {
    std::string name;
    uint32_t mode = 0;
    uint32_t n_stages = 0;
    uint32_t k_per_stage = 0;
    uint32_t sub_dim = 0;
    uint32_t bits_per_pos = 0;
    std::vector<float> centroids;
    size_t codebook_bytes() const { return centroids.size() * sizeof(float); }
};

static Codebook load_pq4x8(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Failed to open codebooks: " << path << "\n"; std::exit(1); }
    uint32_t n_cb = 0;
    ifs.read(reinterpret_cast<char *>(&n_cb), 4);
    for (uint32_t i = 0; i < n_cb; ++i) {
        Codebook cb;
        char nbuf[32] = {0};
        ifs.read(nbuf, 32);
        cb.name = std::string(nbuf);
        ifs.read(reinterpret_cast<char *>(&cb.mode), 4);
        ifs.read(reinterpret_cast<char *>(&cb.n_stages), 4);
        ifs.read(reinterpret_cast<char *>(&cb.k_per_stage), 4);
        ifs.read(reinterpret_cast<char *>(&cb.sub_dim), 4);
        ifs.read(reinterpret_cast<char *>(&cb.bits_per_pos), 4);
        size_t nf = static_cast<size_t>(cb.n_stages) * cb.k_per_stage * cb.sub_dim;
        cb.centroids.resize(nf);
        ifs.read(reinterpret_cast<char *>(cb.centroids.data()), nf * sizeof(float));
        if (cb.name == "PQ_4x8") return cb;
    }
    std::cerr << "PQ_4x8 not found\n";
    std::exit(1);
}

static uint16_t nearest_centroid(const double *x, uint32_t dim, const float *C, uint32_t K) {
    uint16_t best = 0;
    double best_d2 = 1e300;
    for (uint32_t k = 0; k < K; ++k) {
        const float *ck = C + static_cast<size_t>(k) * dim;
        double d2 = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double diff = x[d] - static_cast<double>(ck[d]);
            d2 += diff * diff;
        }
        if (d2 < best_d2) { best_d2 = d2; best = static_cast<uint16_t>(k); }
    }
    return best;
}

static void encode_pq_slot(const Codebook &cb, const double *v_raw, uint32_t M_i,
                           std::vector<uint16_t> &out_codes) {
    const uint32_t r = 256;
    out_codes.resize(static_cast<size_t>(M_i) * cb.n_stages);
    for (uint32_t m = 0; m < M_i; ++m) {
        const double *vm = v_raw + static_cast<size_t>(m) * r;
        for (uint32_t st = 0; st < cb.n_stages; ++st) {
            const float *C = cb.centroids.data() + static_cast<size_t>(st) * cb.k_per_stage * cb.sub_dim;
            const double *sub = vm + static_cast<size_t>(st) * cb.sub_dim;
            out_codes[static_cast<size_t>(m) * cb.n_stages + st] = nearest_centroid(sub, cb.sub_dim, C, cb.k_per_stage);
        }
    }
}

static void project_varlen(const AsiMfReadoutBridge *br, const float *acts, uint32_t M_i, std::vector<double> &out_v) {
    uint32_t r = br->hdr.d_slot;
    uint32_t d_in = br->hdr.d_in;
    out_v.resize(static_cast<size_t>(M_i) * r);
    for (uint32_t m = 0; m < M_i; ++m) {
        const float *h = acts + static_cast<size_t>(m) * d_in;
        double *v = out_v.data() + static_cast<size_t>(m) * r;
        for (uint32_t j = 0; j < r; ++j) {
            const float *u_row = br->U_compress + static_cast<size_t>(j) * d_in;
            double s = 0.0;
            for (uint32_t i = 0; i < d_in; ++i) s += static_cast<double>(u_row[i]) * static_cast<double>(h[i]);
            v[j] = s;
        }
    }
}

/* Trainable Fabric-owned compressor parameters:
 * - dC: centroid shifts [4 * 256 * 64] = 65,536
 * - A_down: [16 * 256] = 4,096
 * - A_up: [256 * 16] = 4,096
 * - db_out: [1024] = 1,024
 * Total = 74,752 floats (~292 KiB shared, 0 extra B/slot) */
struct TrainableCompressor {
    std::vector<float> theta;
    size_t off_dC = 0;
    size_t off_Adown = 65536;
    size_t off_Aup = 65536 + 4096;
    size_t off_db = 65536 + 4096 + 4096;
    size_t total_params = 65536 + 4096 + 4096 + 1024;

    void init(std::mt19937_64 &rng) {
        theta.assign(total_params, 0.0f);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (size_t i = off_Adown; i < off_Aup; ++i) theta[i] = nd(rng);
    }

    void decode_to_embds(const Codebook &cb, const AsiMfReadoutBridge *br,
                         const uint16_t *codes, uint32_t M_i,
                         std::vector<float> &out_embds) const {
        const uint32_t r = 256;
        const uint32_t d_out = br->hdr.d_out;
        out_embds.resize(static_cast<size_t>(M_i) * d_out);
        const float *dC = theta.data() + off_dC;
        const float *Adown = theta.data() + off_Adown;
        const float *Aup = theta.data() + off_Aup;
        const float *db = theta.data() + off_db;

        float v[256];
        float h_bn[kBottleneckDim];
        float v_adj[256];

        for (uint32_t m = 0; m < M_i; ++m) {
            for (uint32_t st = 0; st < cb.n_stages; ++st) {
                uint16_t idx = codes[static_cast<size_t>(m) * cb.n_stages + st];
                size_t c_off = (static_cast<size_t>(st) * cb.k_per_stage + idx) * cb.sub_dim;
                const float *ck = cb.centroids.data() + c_off;
                const float *dck = dC + c_off;
                for (uint32_t d = 0; d < cb.sub_dim; ++d) {
                    v[st * cb.sub_dim + d] = ck[d] + dck[d];
                }
            }
            for (uint32_t k = 0; k < kBottleneckDim; ++k) {
                const float *row = Adown + static_cast<size_t>(k) * r;
                float s = 0.0f;
                for (uint32_t j = 0; j < r; ++j) s += row[j] * v[j];
                h_bn[k] = std::tanh(s);
            }
            for (uint32_t j = 0; j < r; ++j) {
                const float *row = Aup + static_cast<size_t>(j) * kBottleneckDim;
                float s = 0.0f;
                for (uint32_t k = 0; k < kBottleneckDim; ++k) s += row[k] * h_bn[k];
                v_adj[j] = v[j] + s;
            }
            float *dst = out_embds.data() + static_cast<size_t>(m) * d_out;
            for (uint32_t d = 0; d < d_out; ++d) {
                const float *wrow = br->W_fused + static_cast<size_t>(d) * r;
                float acc = br->b_out[d] + db[d];
                for (uint32_t j = 0; j < r; ++j) acc += wrow[j] * v_adj[j];
                dst[d] = acc;
            }
        }
    }

    bool save(const char *path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        uint32_t n = static_cast<uint32_t>(theta.size());
        ofs.write(reinterpret_cast<const char *>(&n), 4);
        ofs.write(reinterpret_cast<const char *>(theta.data()), static_cast<std::streamsize>(theta.size() * sizeof(float)));
        return ofs.good();
    }
    bool load(const char *path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        uint32_t n = 0;
        ifs.read(reinterpret_cast<char *>(&n), 4);
        if (n != total_params) return false;
        theta.resize(n);
        ifs.read(reinterpret_cast<char *>(theta.data()), static_cast<std::streamsize>(n * sizeof(float)));
        return ifs.good();
    }
};

struct SlotCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    bool active = true;
};

int main() {
    setenv("LILA_ASI_LMHEAD_MODE", "off", 1);

    std::mt19937_64 rng(kSeed);
    std::mt19937_64 train_rng(kTrainSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<BlindFact> train_facts = generate_64_disjoint_train_facts(train_rng, facts);
    std::vector<std::string> distractors = generate_distractors(1000, rng);
    Codebook pq = load_pq4x8(kCodebooksPath);

    Engine eng;
    if (!eng.open(kModelPath)) return 1;

    AsiMfReadoutBridge *br = nullptr;
    char err[256] = {0};
    if (asi_mf_bridge_load(kBridge256Path, &br, err, sizeof(err)) != 0 ||
        asi_mf_bridge_verify_model(br, kModelPath, err, sizeof(err)) != 0) {
        std::cerr << "bridge load failed: " << err << "\n";
        return 1;
    }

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
    for (const auto &a : anchors) {
        std::vector<double> ke, kt, kb; std::vector<float> l1; uint32_t nt = 0;
        eng.encode_seq(a, nullptr, ke, kt, kb, l1, nt);
        for (size_t d = 0; d < 1024; ++d) mu[d] += kb[d];
    }
    for (double &x : mu) x /= static_cast<double>(anchors.size());

    /* Cache 64 training facts -> PQ_4x8 codes + tokenized answers */
    struct TrainSample {
        std::string query;
        std::vector<uint16_t> codes;
        uint32_t mi = 0;
        std::vector<int32_t> ans_ids;
    };
    std::vector<TrainSample> train_samples(train_facts.size());
    std::cerr << "[G2-B] Encoding 64 disjoint synthetic training facts...\n" << std::flush;
    for (size_t i = 0; i < train_facts.size(); ++i) {
        std::vector<double> ke, kt, kb, v_raw;
        std::vector<float> l1;
        uint32_t nt = 0;
        eng.encode_seq(train_facts[i].fact_text, &mu, ke, kt, kb, l1, nt);
        project_varlen(br, l1.data(), nt, v_raw);
        encode_pq_slot(pq, v_raw.data(), nt, train_samples[i].codes);
        train_samples[i].mi = nt;
        train_samples[i].query = train_facts[i].query_text;

        int32_t ids_buf[32];
        int32_t na = lila_asi_tok_encode(eng.tok, train_facts[i].expected_ans.data(),
                                         train_facts[i].expected_ans.size(),
                                         LILA_ASI_TOK_ENCODE_RAW, ids_buf, 32);
        train_samples[i].ans_ids.assign(ids_buf, ids_buf + std::max(0, na));
    }

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    TrainableCompressor comp;
    comp.init(train_rng);

    auto eval_train_subset = [&](const std::vector<size_t> &indices) -> double {
        double sum = 0.0;
        std::vector<float> embds;
        for (size_t idx : indices) {
            comp.decode_to_embds(pq, br, train_samples[idx].codes.data(), train_samples[idx].mi, embds);
            sum += eng.eval_ce_loss(sys_prompt, train_samples[idx].query, embds.data(),
                                    train_samples[idx].mi, train_samples[idx].ans_ids);
        }
        return sum / static_cast<double>(indices.size());
    };

    std::vector<size_t> all_train_idx(train_samples.size());
    for (size_t i = 0; i < train_samples.size(); ++i) all_train_idx[i] = i;

    double init_full_ce = eval_train_subset(all_train_idx);
    std::cout << "TRAIN_CE step=0 full64_ce=" << std::fixed << std::setprecision(6) << init_full_ce << "\n" << std::flush;

    /* MeZO / SPSA training loop through frozen Qwen3.5-0.8B */
    const int n_steps = 40;
    const size_t batch_sz = 4;
    const float eps = 1e-3f;
    const float lr0 = 2e-3f;
    std::vector<int8_t> z(comp.total_params);

    for (int step = 1; step <= n_steps; ++step) {
        std::vector<size_t> batch(batch_sz);
        for (size_t b = 0; b < batch_sz; ++b) {
            batch[b] = train_rng() % train_samples.size();
        }
        for (size_t p = 0; p < comp.total_params; ++p) {
            z[p] = (train_rng() & 1ULL) ? 1 : -1;
        }

        for (size_t p = 0; p < comp.total_params; ++p) comp.theta[p] += eps * static_cast<float>(z[p]);
        double l_plus = eval_train_subset(batch);

        for (size_t p = 0; p < comp.total_params; ++p) comp.theta[p] -= 2.0f * eps * static_cast<float>(z[p]);
        double l_minus = eval_train_subset(batch);

        for (size_t p = 0; p < comp.total_params; ++p) comp.theta[p] += eps * static_cast<float>(z[p]);

        double g_hat = (l_plus - l_minus) / (2.0 * static_cast<double>(eps));
        if (g_hat > 5.0) g_hat = 5.0;
        if (g_hat < -5.0) g_hat = -5.0;
        float lr = lr0 * (1.0f - 0.5f * static_cast<float>(step) / static_cast<float>(n_steps));
        for (size_t p = 0; p < comp.total_params; ++p) {
            comp.theta[p] -= lr * static_cast<float>(g_hat) * static_cast<float>(z[p]);
        }

        if (step % 10 == 0 || step == n_steps) {
            double mean_b = 0.5 * (l_plus + l_minus);
            std::cout << "TRAIN_CE step=" << step << " batch_ce=" << std::fixed << std::setprecision(6)
                      << mean_b << " g_hat=" << g_hat << "\n" << std::flush;
        }
    }

    double final_full_ce = eval_train_subset(all_train_idx);
    std::cout << "TRAIN_CE step=" << n_steps << " full64_ce=" << std::fixed << std::setprecision(6) << final_full_ce << "\n" << std::flush;

    /* Serialize trained weights + verify 0.000000 cold-reload diff */
    const char *w_path = "/tmp/g2_e2e_compressor_weights.bin";
    if (!comp.save(w_path)) { std::cerr << "Failed to save weights\n"; return 1; }
    TrainableCompressor cold_comp;
    if (!cold_comp.load(w_path)) { std::cerr << "Failed to load weights\n"; return 1; }
    double max_w_diff = 0.0;
    for (size_t p = 0; p < comp.total_params; ++p) {
        double d = std::abs(static_cast<double>(cold_comp.theta[p]) - static_cast<double>(comp.theta[p]));
        if (d > max_w_diff) max_w_diff = d;
    }
    std::remove(w_path);

    /* Now evaluate on the exact same 100 blind facts + 1,000 distractors */
    std::vector<SlotCache> slots;
    slots.reserve(1150);
    struct QueryCache { std::vector<double> k_entity, k_trigram; };
    std::vector<QueryCache> qcache(facts.size());

    std::cerr << "[G2-B] Caching 100 blind facts + 1000 distractors...\n" << std::flush;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (facts[i].is_supersession) {
            SlotCache s_old; s_old.active = false;
            std::vector<double> kb;
            eng.encode_seq(facts[i].aux_text, &mu, s_old.k_entity, s_old.k_trigram, kb, s_old.l1_seq, s_old.l1_tokens);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_old));

            SlotCache s_new; s_new.active = true;
            eng.encode_seq(facts[i].fact_text, &mu, s_new.k_entity, s_new.k_trigram, kb, s_new.l1_seq, s_new.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_new));
        } else if (facts[i].is_two_hop) {
            SlotCache s1, s2; std::vector<double> kb;
            eng.encode_seq(facts[i].fact_text, &mu, s1.k_entity, s1.k_trigram, kb, s1.l1_seq, s1.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));
            eng.encode_seq(facts[i].aux_text, &mu, s2.k_entity, s2.k_trigram, kb, s2.l1_seq, s2.l1_tokens);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s2));
        } else {
            SlotCache s1; std::vector<double> kb;
            eng.encode_seq(facts[i].fact_text, &mu, s1.k_entity, s1.k_trigram, kb, s1.l1_seq, s1.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));
        }
        std::vector<double> kb; std::vector<float> dl1; uint32_t dnt = 0;
        eng.encode_seq(facts[i].query_text, &mu, qcache[i].k_entity, qcache[i].k_trigram, kb, dl1, dnt);
    }
    for (size_t i = 0; i < distractors.size(); ++i) {
        SlotCache sd; std::vector<double> kb;
        eng.encode_seq(distractors[i], &mu, sd.k_entity, sd.k_trigram, kb, sd.l1_seq, sd.l1_tokens);
        slots.push_back(std::move(sd));
    }

    std::vector<int32_t> r2_top1(facts.size(), -1);
    int ret_hits = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        double best_sc = -1e9;
        int32_t best_s = -1;
        for (size_t s = 0; s < slots.size(); ++s) {
            if (!slots[s].active) continue;
            double sc = 0.55 * dot_vec(qcache[i].k_entity, slots[s].k_entity) +
                        0.45 * dot_vec(qcache[i].k_trigram, slots[s].k_trigram);
            if (sc > best_sc) { best_sc = sc; best_s = static_cast<int32_t>(s); }
        }
        r2_top1[i] = best_s;
        if (best_s == facts[i].primary_slot) ret_hits++;
    }
    std::cout << "RET R2_hybrid_key top1=" << ret_hits << "/100\n" << std::flush;

    /* Encode & cold-reload compressed slots */
    std::vector<std::vector<uint16_t>> mem_codes(facts.size());
    std::vector<std::vector<float>> mem_embds(facts.size());
    const char *s_path = "/tmp/g2_e2e_slots_cold.bin";
    {
        std::ofstream ofs(s_path, std::ios::binary);
        for (size_t i = 0; i < facts.size(); ++i) {
            const SlotCache &sc = slots[r2_top1[i]];
            std::vector<double> v_raw;
            project_varlen(br, sc.l1_seq.data(), sc.l1_tokens, v_raw);
            encode_pq_slot(pq, v_raw.data(), sc.l1_tokens, mem_codes[i]);
            comp.decode_to_embds(pq, br, mem_codes[i].data(), sc.l1_tokens, mem_embds[i]);
            ofs.write(reinterpret_cast<const char *>(&sc.l1_tokens), 4);
            ofs.write(reinterpret_cast<const char *>(mem_codes[i].data()),
                      static_cast<std::streamsize>(mem_codes[i].size() * sizeof(uint16_t)));
        }
    }

    double max_slot_diff = max_w_diff;
    std::vector<std::vector<float>> cold_embds(facts.size());
    {
        std::ifstream ifs(s_path, std::ios::binary);
        for (size_t i = 0; i < facts.size(); ++i) {
            uint32_t mi = 0;
            ifs.read(reinterpret_cast<char *>(&mi), 4);
            std::vector<uint16_t> codes(static_cast<size_t>(mi) * pq.n_stages);
            ifs.read(reinterpret_cast<char *>(codes.data()),
                     static_cast<std::streamsize>(codes.size() * sizeof(uint16_t)));
            cold_comp.decode_to_embds(pq, br, codes.data(), mi, cold_embds[i]);
            for (size_t k = 0; k < cold_embds[i].size(); ++k) {
                double d = std::abs(static_cast<double>(cold_embds[i][k]) - static_cast<double>(mem_embds[i][k]));
                if (d > max_slot_diff) max_slot_diff = d;
            }
        }
    }
    std::remove(s_path);

    auto score_fact = [&](const BlindFact &f, const std::string &ans) -> bool {
        if (!contains_word(ans, f.expected_ans)) return false;
        if (f.is_supersession && !f.forbidden_old.empty() && contains_word(ans, f.forbidden_old)) return false;
        return true;
    };
    std::vector<std::string> cats = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };

    int hits = 0;
    std::map<std::string, int> ch, cn;
    double sum_v_bytes = 0.0;
    for (size_t i = 0; i < facts.size(); ++i) {
        cn[facts[i].category]++;
        uint32_t mi = slots[r2_top1[i]].l1_tokens;
        sum_v_bytes += std::ceil(static_cast<double>(mi) * pq.bits_per_pos / 8.0);
        std::string ans = eng.generate(sys_prompt, facts[i].query_text, cold_embds[i].data(), mi, 16);
        if (score_fact(facts[i], ans)) { hits++; ch[facts[i].category]++; }
        if ((i + 1) % 20 == 0) {
            std::cerr << "[G2-B_E2E] " << (i + 1) << "/100 hits=" << hits << "\n" << std::flush;
        }
    }

    double mean_v_b = sum_v_bytes / 100.0;
    double shared_kb = static_cast<double>(pq.codebook_bytes() + comp.total_params * sizeof(float)) / 1024.0;
    auto ci = wilson_ci95(hits, 100);
    std::cout << "G2_E2E name=PQ4x8_MeZO_BN16"
              << " exact=" << hits << "/100 CI=[" << std::fixed << std::setprecision(1)
              << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%]"
              << " payload_v_B=" << mean_v_b
              << " total_with_meta_B=" << (mean_v_b + kMetaIdxBytesPerSlot)
              << " shared_KiB=" << shared_kb
              << " cold_diff=" << std::setprecision(6) << max_slot_diff
              << " |";
    for (const auto &c : cats) std::cout << " " << c << "=" << ch[c] << "/" << cn[c];
    std::cout << "\n" << std::flush;

    asi_mf_bridge_free(br);
    return 0;
}
