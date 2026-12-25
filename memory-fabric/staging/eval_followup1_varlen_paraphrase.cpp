#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "memory_fabric_quant.h"

#include <algorithm>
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
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

static const char *kModelPath = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridge256Path = "/home/ticket/workspaces/memory-fabric/staging/build/bridges/bridge_L1_r256.asibrg";
static const char *kColdReloadPath = "/tmp/followup1_q4_r256_varlen.bin";
static constexpr uint64_t kSeed = 20261205ULL;
static constexpr uint32_t kMaxCtx = 1024;
static constexpr uint32_t kTrigramDim = 256;
static constexpr uint32_t kMetaIdxBytesPerSlot = 320u; /* 256 B 2-bit sketch + 64 B slot metadata */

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

static std::unordered_set<std::string> content_trigrams(const std::string &text) {
    static const std::unordered_set<std::string> kSw = {
        "the","a","an","is","are","was","were","in","on","at","of","to","for","by",
        "with","from","as","that","this","what","which","who","where","when","how",
        "many","much","does","do","did","has","have","had","can","will","be","it",
        "its","and","or","you","your","into","under","over","each","per"
    };
    std::unordered_set<std::string> out;
    std::string tok;
    auto flush = [&]() {
        if (tok.size() >= 3 && kSw.count(tok) == 0) {
            for (size_t i = 0; i + 3 <= tok.size(); ++i) {
                out.insert(tok.substr(i, 3));
            }
        }
        tok.clear();
    };
    for (unsigned char c : text) {
        if (std::isalnum(c)) tok.push_back(static_cast<char>(std::tolower(c)));
        else flush();
    }
    flush();
    return out;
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

static std::vector<BlindFact> generate_25_zero_overlap_paraphrases() {
    struct Item { const char *fact; const char *query; const char *ans; };
    static const Item kItems[25] = {
        {"The physician prescribes penicillin for bacterial infections.",
         "Which drug does a medical doctor order to treat germ malady?", "penicillin"},
        {"An automobile travels along the coastal highway at dawn.",
         "Which motor vehicle moves down a seaside road near sunrise?", "automobile"},
        {"The canine guards the wooden farmhouse every night.",
         "Which domestic dog watches over a timber rural home after dark?", "canine"},
        {"A submarine descends below the arctic ice shelf.",
         "Which underwater craft dives beneath polar frozen sea?", "submarine"},
        {"The baker kneads rye dough inside the brick oven room.",
         "Who shapes dark grain paste next to a masonry hearth?", "baker"},
        {"A telescope observes remote spiral galaxies from the summit.",
         "Which optical lens watches faraway cosmos clouds atop a peak?", "telescope"},
        {"The carpenter planes oak planks with a sharp chisel.",
         "Which woodworker smooths teak boards using a keen blade?", "carpenter"},
        {"A locomotive hauls coal wagons across the iron bridge.",
         "Which railway engine pulls fuel cars over a metal span?", "locomotive"},
        {"The violinist tunes four gut cords before the symphony.",
         "Which musician adjusts a bowed instrument prior to an orchestra concert?", "violinist"},
        {"An architect sketches blueprints for a glass skyscraper.",
         "Who draws floor plans for a tall crystal tower?", "architect"},
        {"The glacier carves broad valleys through granite mountains.",
         "Which slow ice sheet erodes steep gorges in stone peaks?", "glacier"},
        {"A lighthouse warns cargo ships away from jagged reefs.",
         "Which beacon tower alerts merchant vessels near sharp rocks?", "lighthouse"},
        {"The chemist titrates pure acid inside a glass flask.",
         "Which analyst gauges liquid solution within a lab beaker?", "chemist"},
        {"A falcon dives swiftly to catch field mice.",
         "Which bird of prey plunges fast toward small rodents?", "falcon"},
        {"The blacksmith hammers glowing iron upon a heavy anvil.",
         "Who beats hot metal on a solid forge block?", "blacksmith"},
        {"An aqueduct carries mountain brook water to the market.",
         "Which stone conduit brings upland stream liquid into town?", "aqueduct"},
        {"The botanist indexes rare orchids in the humid greenhouse.",
         "Which plant grower notes unusual flowers inside a warm conservatory?", "botanist"},
        {"A pendulum rocks steadily inside the antique timepiece.",
         "Which hanging weight sways evenly within an old watch?", "pendulum"},
        {"The sailor knots hemp rope along the wooden deck.",
         "Which mariner ties thick cord upon a ship floor?", "sailor"},
        {"A volcano erupts liquid basalt onto the black plain.",
         "Which fiery peak spills hot lava over dark flatland?", "volcano"},
        {"The sculptor carves white marble using a bronze mallet.",
         "Who shapes pale stone with a heavy hammer?", "sculptor"},
        {"An anchor holds the sailboat steady during the squall.",
         "Which heavy iron hook keeps a vessel still in a storm?", "anchor"},
        {"The librarian shelves leather volumes by author last name.",
         "Who arranges bound books according to writer family title?", "librarian"},
        {"A compass points toward magnetic north across the desert.",
         "Which navigation dial shows polar direction over dry sand?", "compass"},
        {"The surgeon sutures the torn artery under bright lamps.",
         "Which operating medic stitches a damaged blood vessel beneath strong bulbs?", "surgeon"}
    };
    std::vector<BlindFact> out;
    for (int i = 0; i < 25; ++i) {
        auto f_tri = content_trigrams(kItems[i].fact);
        auto q_tri = content_trigrams(kItems[i].query);
        for (const auto &t : q_tri) {
            if (f_tri.count(t) > 0) {
                std::cerr << "FATAL paraphrase trigram overlap on item " << i << ": '" << t << "'\n";
                std::exit(3);
            }
        }
        BlindFact f;
        f.id = i;
        f.category = "paraphrase_zero_overlap";
        f.fact_text = kItems[i].fact;
        f.query_text = kItems[i].query;
        f.expected_ans = kItems[i].ans;
        out.push_back(f);
    }
    return out;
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
                    std::vector<double> &k_base,
                    std::vector<double> &k_entity,
                    std::vector<double> &k_trigram,
                    std::vector<float> &out_l1_seq,
                    uint32_t &out_l1_tokens) {
        cap.l1_tokens = 0; cap.l22_tokens = 0;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n > 0) lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());

        uint32_t nt = cap.l22_tokens;
        k_base.assign(1024, 0.0);
        k_entity.assign(1024, 0.0);
        uint32_t ent_cnt = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const float *r = cap.l22_seq.data() + static_cast<size_t>(t) * 1024u;
            for (uint32_t d = 0; d < 1024u; ++d) k_base[d] += r[d];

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
            for (double &x : k_base) x *= inv;
        }
        if (ent_cnt > 0) {
            double inv = 1.0 / ent_cnt;
            for (double &x : k_entity) x *= inv;
        } else {
            k_entity = k_base;
        }
        l2_norm(k_base);
        l2_norm(k_entity);
        if (mu) {
            k_base = center_norm(k_base, *mu);
            k_entity = center_norm(k_entity, *mu);
        }
        k_trigram = build_trigram_vec(text);
        out_l1_seq = cap.l1_seq;
        out_l1_tokens = cap.l1_tokens;
    }

    std::string generate(const std::string &sys_prompt,
                         const std::string &user_question,
                         const float *mem_embds,
                         uint32_t n_mem_tokens,
                         const std::string &rag_text_opt,
                         int max_gen = 16) {
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = rag_text_opt.empty()
            ? (user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
            : (rag_text_opt + "\n" + user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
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

struct SlotCache {
    std::string text;
    std::vector<double> k_base;
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    bool active = true;
};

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

static void decode_varlen(const AsiMfReadoutBridge *br, const double *v_q, uint32_t M_i, std::vector<float> &out_embds) {
    uint32_t r = br->hdr.d_slot;
    uint32_t d_out = br->hdr.d_out;
    out_embds.resize(static_cast<size_t>(M_i) * d_out);
    for (uint32_t m = 0; m < M_i; ++m) {
        const double *vm = v_q + static_cast<size_t>(m) * r;
        float *dst = out_embds.data() + static_cast<size_t>(m) * d_out;
        for (uint32_t d = 0; d < d_out; ++d) {
            const float *wrow = br->W_fused + static_cast<size_t>(d) * r;
            double acc = br->b_out[d];
            for (uint32_t j = 0; j < r; ++j) acc += static_cast<double>(wrow[j]) * vm[j];
            dst[d] = static_cast<float>(acc);
        }
    }
}

int main() {
    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<BlindFact> para_facts = generate_25_zero_overlap_paraphrases();
    std::vector<std::string> distractors = generate_distractors(1000, rng);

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
        std::vector<double> kb, ke, kt; std::vector<float> l1; uint32_t nt = 0;
        eng.encode_seq(a, nullptr, kb, ke, kt, l1, nt);
        for (size_t d = 0; d < 1024; ++d) mu[d] += kb[d];
    }
    for (double &x : mu) x /= static_cast<double>(anchors.size());

    std::vector<SlotCache> slots;
    slots.reserve(1200);
    struct QueryCache { std::vector<double> k_base, k_entity, k_trigram; };
    std::vector<QueryCache> qcache(facts.size()), pqcache(para_facts.size());

    std::cerr << "[FollowUp1] Caching 100 blind facts + 25 paraphrase facts + 1000 distractors...\n" << std::flush;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (facts[i].is_supersession) {
            SlotCache s_old; s_old.text = facts[i].aux_text; s_old.active = false;
            eng.encode_seq(s_old.text, &mu, s_old.k_base, s_old.k_entity, s_old.k_trigram, s_old.l1_seq, s_old.l1_tokens);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_old));

            SlotCache s_new; s_new.text = facts[i].fact_text; s_new.active = true;
            eng.encode_seq(s_new.text, &mu, s_new.k_base, s_new.k_entity, s_new.k_trigram, s_new.l1_seq, s_new.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_new));
        } else if (facts[i].is_two_hop) {
            SlotCache s1; s1.text = facts[i].fact_text;
            eng.encode_seq(s1.text, &mu, s1.k_base, s1.k_entity, s1.k_trigram, s1.l1_seq, s1.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));

            SlotCache s2; s2.text = facts[i].aux_text;
            eng.encode_seq(s2.text, &mu, s2.k_base, s2.k_entity, s2.k_trigram, s2.l1_seq, s2.l1_tokens);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s2));
        } else {
            SlotCache s1; s1.text = facts[i].fact_text;
            eng.encode_seq(s1.text, &mu, s1.k_base, s1.k_entity, s1.k_trigram, s1.l1_seq, s1.l1_tokens);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));
        }
        std::vector<float> dummy_l1; uint32_t dummy_nt = 0;
        eng.encode_seq(facts[i].query_text, &mu, qcache[i].k_base, qcache[i].k_entity, qcache[i].k_trigram, dummy_l1, dummy_nt);
        if ((i + 1) % 25 == 0) std::cerr << "[Cache] blind facts " << (i + 1) << "/100\n" << std::flush;
    }
    for (size_t i = 0; i < para_facts.size(); ++i) {
        SlotCache sp; sp.text = para_facts[i].fact_text;
        eng.encode_seq(sp.text, &mu, sp.k_base, sp.k_entity, sp.k_trigram, sp.l1_seq, sp.l1_tokens);
        para_facts[i].primary_slot = static_cast<int32_t>(slots.size());
        slots.push_back(std::move(sp));
        std::vector<float> dummy_l1; uint32_t dummy_nt = 0;
        eng.encode_seq(para_facts[i].query_text, &mu, pqcache[i].k_base, pqcache[i].k_entity, pqcache[i].k_trigram, dummy_l1, dummy_nt);
    }
    for (size_t i = 0; i < distractors.size(); ++i) {
        SlotCache sd; sd.text = distractors[i];
        eng.encode_seq(sd.text, &mu, sd.k_base, sd.k_entity, sd.k_trigram, sd.l1_seq, sd.l1_tokens);
        slots.push_back(std::move(sd));
        if ((i + 1) % 250 == 0) std::cerr << "[Cache] distractors " << (i + 1) << "/1000\n" << std::flush;
    }

    /* Retrieval helper */
    auto run_ret = [&](const std::vector<BlindFact> &fset, const std::vector<QueryCache> &qc,
                       const char *name, int mode, std::vector<int32_t> &out_top1) {
        out_top1.assign(fset.size(), -1);
        int top1 = 0, top5 = 0;
        for (size_t i = 0; i < fset.size(); ++i) {
            std::vector<std::pair<double, int32_t>> scored;
            scored.reserve(slots.size());
            for (size_t s = 0; s < slots.size(); ++s) {
                if (!slots[s].active) continue;
                double sc = 0.0;
                if (mode == 0) sc = dot_vec(qc[i].k_base, slots[s].k_base);
                else if (mode == 1) sc = dot_vec(qc[i].k_entity, slots[s].k_entity);
                else if (mode == 2) sc = 0.55 * dot_vec(qc[i].k_entity, slots[s].k_entity) +
                                         0.45 * dot_vec(qc[i].k_trigram, slots[s].k_trigram);
                else sc = dot_vec(qc[i].k_trigram, slots[s].k_trigram);
                scored.push_back({sc, static_cast<int32_t>(s)});
            }
            std::partial_sort(scored.begin(), scored.begin() + 5, scored.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });
            out_top1[i] = scored[0].second;
            int32_t tgt = fset[i].primary_slot;
            if (scored[0].second == tgt) top1++;
            for (int k = 0; k < 5; ++k) if (scored[k].second == tgt) { top5++; break; }
        }
        std::cout << "RET name=" << name << " n=" << fset.size()
                  << " top1=" << top1 << "/" << fset.size()
                  << " top5=" << top5 << "/" << fset.size() << "\n" << std::flush;
    };

    std::vector<int32_t> blind_r0, blind_r2, para_r0, para_r1, para_r2, para_tri;
    run_ret(facts, qcache, "Blind100_R0_baseline_L22", 0, blind_r0);
    run_ret(facts, qcache, "Blind100_R2_hybrid_key",   2, blind_r2);
    run_ret(para_facts, pqcache, "Para25_R0_baseline_L22", 0, para_r0);
    run_ret(para_facts, pqcache, "Para25_R1_entity_pool",  1, para_r1);
    run_ret(para_facts, pqcache, "Para25_R2_hybrid_key",   2, para_r2);
    run_ret(para_facts, pqcache, "Para25_Trigram_Only",    3, para_tri);

    /* Cold-reload test on variable-length q4_0 / r256 payloads for blind100 + para25 */
    uint32_t r = br->hdr.d_slot; /* 256 */
    std::vector<uint32_t> slot_mi(slots.size(), 0);
    std::vector<std::vector<uint8_t>> slot_pk(slots.size());
    std::vector<std::vector<double>> slot_vq_mem(slots.size());
    {
        std::ofstream ofs(kColdReloadPath, std::ios::binary);
        uint32_t n_slots = static_cast<uint32_t>(slots.size());
        ofs.write(reinterpret_cast<const char *>(&n_slots), sizeof(n_slots));
        for (size_t s = 0; s < slots.size(); ++s) {
            uint32_t mi = slots[s].l1_tokens;
            slot_mi[s] = mi;
            std::vector<double> v_raw;
            project_varlen(br, slots[s].l1_seq.data(), mi, v_raw);
            uint32_t dv = mi * r;
            size_t pb = asi_mf_quant_bytes(ASI_MF_Q4_0, dv);
            slot_pk[s].resize(pb);
            asi_mf_quant_pack(ASI_MF_Q4_0, v_raw.data(), dv, slot_pk[s].data());
            slot_vq_mem[s].resize(dv);
            asi_mf_quant_unpack(ASI_MF_Q4_0, slot_pk[s].data(), dv, slot_vq_mem[s].data());
            uint32_t pb32 = static_cast<uint32_t>(pb);
            ofs.write(reinterpret_cast<const char *>(&mi), sizeof(mi));
            ofs.write(reinterpret_cast<const char *>(&pb32), sizeof(pb32));
            ofs.write(reinterpret_cast<const char *>(slot_pk[s].data()), pb);
        }
    }
    double max_cold_diff = 0.0;
    std::vector<std::vector<double>> slot_vq_cold(slots.size());
    {
        std::ifstream ifs(kColdReloadPath, std::ios::binary);
        uint32_t n_slots = 0;
        ifs.read(reinterpret_cast<char *>(&n_slots), sizeof(n_slots));
        for (uint32_t s = 0; s < n_slots; ++s) {
            uint32_t mi = 0, pb32 = 0;
            ifs.read(reinterpret_cast<char *>(&mi), sizeof(mi));
            ifs.read(reinterpret_cast<char *>(&pb32), sizeof(pb32));
            std::vector<uint8_t> pk(pb32);
            ifs.read(reinterpret_cast<char *>(pk.data()), pb32);
            uint32_t dv = mi * r;
            slot_vq_cold[s].resize(dv);
            asi_mf_quant_unpack(ASI_MF_Q4_0, pk.data(), dv, slot_vq_cold[s].data());
            for (uint32_t k = 0; k < dv; ++k) {
                double d = std::abs(slot_vq_cold[s][k] - slot_vq_mem[s][k]);
                if (d > max_cold_diff) max_cold_diff = d;
            }
        }
    }
    std::remove(kColdReloadPath);
    std::cout << "COLD_RELOAD max_abs_diff=" << std::fixed << std::setprecision(6) << max_cold_diff << "\n" << std::flush;

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    auto score_fact = [&](const BlindFact &f, const std::string &ans) -> bool {
        if (!contains_word(ans, f.expected_ans)) return false;
        if (f.is_supersession && !f.forbidden_old.empty() && contains_word(ans, f.forbidden_old)) return false;
        return true;
    };

    std::vector<std::string> cats = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };

    auto eval_set = [&](const char *label, const std::vector<BlindFact> &fset,
                        const std::vector<int32_t> &top1_ids, bool neural, bool print_cats) {
        int hits = 0;
        std::map<std::string, int> ch, cn;
        uint32_t min_m = 1e9, max_m = 0;
        double sum_m = 0.0, sum_payload_b = 0.0;
        size_t k_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, 1024u);

        for (size_t i = 0; i < fset.size(); ++i) {
            cn[fset[i].category]++;
            int32_t sid = top1_ids[i];
            std::string ans;
            if (!neural) {
                ans = eng.generate(sys_prompt, fset[i].query_text, nullptr, 0, slots[sid].text, 16);
            } else {
                uint32_t mi = slot_mi[sid];
                min_m = std::min(min_m, mi);
                max_m = std::max(max_m, mi);
                sum_m += mi;
                sum_payload_b += static_cast<double>(k_bytes + slot_pk[sid].size());
                std::vector<float> embds;
                decode_varlen(br, slot_vq_cold[sid].data(), mi, embds);
                ans = eng.generate(sys_prompt, fset[i].query_text, embds.data(), mi, "", 16);
            }
            if (score_fact(fset[i], ans)) { hits++; ch[fset[i].category]++; }
            if ((i + 1) % 20 == 0 || (i + 1) == fset.size()) {
                std::cerr << "[" << label << "] " << (i + 1) << "/" << fset.size() << " hits=" << hits << "\n" << std::flush;
            }
        }
        auto ci = wilson_ci95(hits, static_cast<int>(fset.size()));
        std::cout << "EVAL name=" << label << " exact=" << hits << "/" << fset.size()
                  << " CI=[" << std::fixed << std::setprecision(1) << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%]";
        if (neural) {
            double mean_m = sum_m / fset.size();
            double mean_pb = sum_payload_b / fset.size();
            std::cout << " M_i_min=" << min_m << " M_i_mean=" << std::setprecision(2) << mean_m << " M_i_max=" << max_m
                      << " payload_B_mean=" << std::setprecision(1) << mean_pb
                      << " total_B_mean=" << (mean_pb + kMetaIdxBytesPerSlot);
        }
        if (print_cats) {
            std::cout << " |";
            for (const auto &c : cats) std::cout << " " << c << "=" << ch[c] << "/" << cn[c];
        }
        std::cout << "\n" << std::flush;
    };

    eval_set("Blind100_R2_TextRAG_Full",       facts, blind_r2, false, true);
    eval_set("Blind100_R2_Neural_q4_r256_Mi",  facts, blind_r2, true,  true);
    eval_set("Para25_R2_TextRAG_Full",         para_facts, para_r2, false, false);
    eval_set("Para25_R2_Neural_q4_r256_Mi",    para_facts, para_r2, true,  false);

    asi_mf_bridge_free(br);
    return 0;
}
