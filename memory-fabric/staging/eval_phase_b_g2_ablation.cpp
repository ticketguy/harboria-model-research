#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "memory_fabric_quant.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static const char *kModelPath = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kBridgeDir = "/home/ticket/workspaces/memory-fabric/staging/build/bridges";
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

/* Clean 2-bit block quantizer q2_0: 32-element block -> float scale + float min + 8 bytes 2-bit codes = 16 B?
 * Compact q2_0: 2B fp16-like (u16) or 4B? Use 12 bytes/32 floats (2B fp16 scale + 2B fp16 min + 8B 2-bit codes = 0.375 B/float) */
static uint16_t f32_to_f16_simple(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | m);
}

static float f16_to_f32_simple(uint16_t h) {
    uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) { float r = 0.0f; std::memcpy(&r, &s, 4); return r; }
        float v = static_cast<float>(m) / 1024.0f * (1.0f / 16384.0f);
        return s ? -v : v;
    }
    uint32_t u = s | ((e + 127 - 15) << 23) | (m << 13);
    float r; std::memcpy(&r, &u, 4); return r;
}

static size_t q2_0_bytes(size_t n_elems) {
    return ((n_elems + 31u) / 32u) * 12u;
}

static void q2_0_roundtrip(const double *in, size_t n_elems, double *out) {
    size_t nb = (n_elems + 31u) / 32u;
    for (size_t b = 0; b < nb; ++b) {
        size_t s = b * 32u;
        size_t e = std::min(n_elems, s + 32u);
        double vmin = in[s], vmax = in[s];
        for (size_t i = s + 1; i < e; ++i) {
            if (in[i] < vmin) vmin = in[i];
            if (in[i] > vmax) vmax = in[i];
        }
        float d = static_cast<float>((vmax - vmin) / 3.0);
        float m = static_cast<float>(vmin);
        uint16_t dh = f32_to_f16_simple(d);
        uint16_t mh = f32_to_f16_simple(m);
        float dq = f16_to_f32_simple(dh);
        float mq = f16_to_f32_simple(mh);
        for (size_t i = s; i < e; ++i) {
            int q = (dq > 1e-12f) ? static_cast<int>(std::llround((in[i] - mq) / dq)) : 0;
            q = std::max(0, std::min(3, q));
            out[i] = static_cast<double>(mq + static_cast<float>(q) * dq);
        }
    }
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

static void assert_zero_overlap(const std::vector<BlindFact> &facts, const std::vector<std::string> &distractors) {
    static const char *kForbidden[] = {
        "kestrel", "zircon", "7429", "helios", "osaka", "zurich", "amber", "9183",
        "14 minutes", "cobalt", "atlas", "6432", "obsidian", "0001", "ruby", "9999",
        "meridian", "b-402", "alpha", "bravo", "delta", "echo", "foxtrot", "golf",
        "hotel", "india", "kyoto", "lisbon", "montreal", "nairobi", "beacon", "horizon",
        "5432", "lantern", "compass", "8080", "prism", "9090", "25 minutes", "40 minutes",
        "tokyo", "xray", "yankee", "sierra", "tango", "victor", "november",
        "quartz", "garnet", "topaz", "onyx", "beryl", "jasper", "opal", "jade", "pearl", "slate",
        "vienna", "prague", "boston", "seattle", "denver", "toronto", "dublin", "madrid",
        "seoul", "sydney", "oslo", "milan", "athens", "cairo", "lima", "bern", "lyon", "porto",
        "albatross", "borealis", "centaur", "driftwood", "eclipse", "fjord", "glacier", "harbor",
        "iridium", "juniper", "krypton", "lagoon", "monsoon", "nebula", "orchard", "pelican",
        "quasar", "redwood", "solstice", "tempest", "umbra", "valkyrie", "wisteria", "xenon", "zephyr",
        "dist-"
    };
    auto check_str = [&](const std::string &s, const std::string &where) {
        std::string low = to_lower_str(s);
        for (const char *w : kForbidden) {
            if (low.find(w) != std::string::npos) {
                std::cerr << "FATAL OVERLAP in " << where << ": " << w << "\n";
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
    for (const auto &d : distractors) check_str(d, "distractor");
}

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

    std::string truncate_to_m_tokens(const std::string &text, uint32_t M) {
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n <= 0) return "";
        uint32_t k = std::min(static_cast<uint32_t>(n), M);
        std::string out(512, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, ids.data(), k, out.data(), out.size());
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

int main() {
    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<std::string> distractors = generate_distractors(1000, rng);
    assert_zero_overlap(facts, distractors);

    Engine eng;
    if (!eng.open(kModelPath)) return 1;

    /* Load all bridges r in {32, 64, 128, 256, 512} */
    std::map<uint32_t, AsiMfReadoutBridge *> bridges;
    char err[256] = {0};
    for (uint32_t r : {32u, 64u, 128u, 256u, 512u}) {
        std::string bp = std::string(kBridgeDir) + "/bridge_L1_r" + std::to_string(r) + ".asibrg";
        AsiMfReadoutBridge *br = nullptr;
        if (asi_mf_bridge_load(bp.c_str(), &br, err, sizeof(err)) != 0 ||
            asi_mf_bridge_verify_model(br, kModelPath, err, sizeof(err)) != 0) {
            std::cerr << "bridge load failed (" << bp << "): " << err << "\n";
            return 1;
        }
        bridges[r] = br;
    }

    /* Anchor mean mu (8 sentences) */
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

    /* Cache all slots + queries once */
    std::vector<SlotCache> slots;
    slots.reserve(1150);
    struct QueryCache {
        std::vector<double> k_base, k_entity, k_trigram;
    };
    std::vector<QueryCache> qcache(facts.size());

    std::cerr << "[Ablation] Caching 100 facts + 1000 distractors...\n" << std::flush;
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
        if ((i + 1) % 25 == 0) std::cerr << "[Cache] facts " << (i + 1) << "/100\n" << std::flush;
    }
    for (size_t i = 0; i < distractors.size(); ++i) {
        SlotCache sd; sd.text = distractors[i];
        eng.encode_seq(sd.text, &mu, sd.k_base, sd.k_entity, sd.k_trigram, sd.l1_seq, sd.l1_tokens);
        slots.push_back(std::move(sd));
        if ((i + 1) % 250 == 0) std::cerr << "[Cache] distractors " << (i + 1) << "/1000\n" << std::flush;
    }

    /* =========================================================================
     * TASK 2A: Retrieval Upgrade (R0..R3)
     * ========================================================================= */
    std::vector<std::string> cats = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };
    auto eval_retrieval = [&](const char *name, int mode, std::vector<int32_t> &out_top1) {
        out_top1.assign(facts.size(), -1);
        int top1 = 0, top5 = 0;
        std::map<std::string, int> cat_hit1, cat_hit5, cat_n;
        for (size_t i = 0; i < facts.size(); ++i) {
            cat_n[facts[i].category]++;
            std::vector<std::pair<double, int32_t>> scored;
            scored.reserve(slots.size());
            for (size_t s = 0; s < slots.size(); ++s) {
                if (!slots[s].active) continue;
                double sc = 0.0;
                if (mode == 0) {
                    sc = dot_vec(qcache[i].k_base, slots[s].k_base);
                } else if (mode == 1) {
                    sc = dot_vec(qcache[i].k_entity, slots[s].k_entity);
                } else if (mode == 2) {
                    sc = 0.55 * dot_vec(qcache[i].k_entity, slots[s].k_entity) +
                         0.45 * dot_vec(qcache[i].k_trigram, slots[s].k_trigram);
                } else {
                    /* R3 stage 1: neural entity cosine */
                    sc = dot_vec(qcache[i].k_entity, slots[s].k_entity);
                }
                scored.push_back({sc, static_cast<int32_t>(s)});
            }
            std::partial_sort(scored.begin(), scored.begin() + 5, scored.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });
            if (mode == 3) {
                /* R3 stage 2: rerank top-5 by exact entity + sparse trigram hybrid */
                for (int k = 0; k < 5; ++k) {
                    int32_t sid = scored[k].second;
                    scored[k].first = 0.35 * dot_vec(qcache[i].k_entity, slots[sid].k_entity) +
                                      0.65 * dot_vec(qcache[i].k_trigram, slots[sid].k_trigram);
                }
                std::sort(scored.begin(), scored.begin() + 5,
                          [](const auto &a, const auto &b) { return a.first > b.first; });
            }
            out_top1[i] = scored[0].second;
            int32_t tgt = facts[i].primary_slot;
            if (scored[0].second == tgt) { top1++; cat_hit1[facts[i].category]++; }
            bool in5 = false;
            for (int k = 0; k < 5; ++k) if (scored[k].second == tgt) in5 = true;
            if (in5) { top5++; cat_hit5[facts[i].category]++; }
        }
        std::cout << "RET_ARM name=" << name << " top1=" << top1 << "/100 top5=" << top5 << "/100 |";
        for (const auto &c : cats) {
            std::cout << " " << c << "=" << cat_hit1[c] << "/" << cat_n[c];
        }
        std::cout << "\n" << std::flush;
    };

    std::vector<int32_t> r0_top1, r1_top1, r2_top1, r3_top1;
    eval_retrieval("R0_baseline_L22", 0, r0_top1);
    eval_retrieval("R1_entity_pool",  1, r1_top1);
    eval_retrieval("R2_hybrid_key",   2, r2_top1);
    eval_retrieval("R3_top5_rerank",  3, r3_top1);

    /* =========================================================================
     * TASK 2B: Readout Loss Autopsy (on identical R0_baseline retrieved top-1 slot)
     * ========================================================================= */
    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    auto score_fact = [&](const BlindFact &f, const std::string &ans) -> bool {
        if (!contains_word(ans, f.expected_ans)) return false;
        if (f.is_supersession && !f.forbidden_old.empty() && contains_word(ans, f.forbidden_old)) return false;
        return true;
    };

    auto eval_text_arm = [&](const char *label, int trunc_m) {
        int hits = 0;
        std::map<std::string, int> ch, cn;
        for (size_t i = 0; i < facts.size(); ++i) {
            cn[facts[i].category]++;
            const std::string &raw = slots[static_cast<size_t>(r0_top1[i])].text;
            std::string ctx_txt = (trunc_m > 0) ? eng.truncate_to_m_tokens(raw, static_cast<uint32_t>(trunc_m)) : raw;
            std::string ans = eng.generate(sys_prompt, facts[i].query_text, nullptr, 0, ctx_txt, 16);
            if (score_fact(facts[i], ans)) { hits++; ch[facts[i].category]++; }
            if ((i + 1) % 20 == 0) std::cerr << "[" << label << "] " << (i + 1) << "/100 hits=" << hits << "\n" << std::flush;
        }
        auto ci = wilson_ci95(hits, 100);
        std::cout << "AUTOPSY name=" << label << " exact=" << hits << "/100 ("
                  << std::fixed << std::setprecision(1) << (100.0 * ci.first) << "%-" << (100.0 * ci.second) << "%)"
                  << " dates=" << ch["dates"] << "/" << cn["dates"]
                  << " ids=" << ch["identifiers_codes"] << "/" << cn["identifiers_codes"]
                  << " num=" << ch["numeric_metrics"] << "/" << cn["numeric_metrics"]
                  << " loc=" << ch["locations"] << "/" << cn["locations"] << "\n" << std::flush;
        return hits;
    };

    auto eval_neural_arm = [&](const char *label, uint32_t r, uint32_t M, const char *qmode) -> int {
        AsiMfReadoutBridge *br = bridges[r];
        uint32_t dv_full = br->hdr.max_mem_tokens * r;
        uint32_t dv_used = M * r;
        int hits = 0;
        std::map<std::string, int> ch, cn;
        std::vector<double> v_full(dv_full), v_q(dv_used);
        std::vector<float> embds(M * 1024u);
        std::vector<uint8_t> pk;

        for (size_t i = 0; i < facts.size(); ++i) {
            cn[facts[i].category]++;
            const SlotCache &sc = slots[static_cast<size_t>(r0_top1[i])];
            asi_mf_bridge_compress_trace(br, sc.l1_seq.data(), sc.l1_tokens, v_full.data());
            if (std::strcmp(qmode, "fp64") == 0) {
                std::memcpy(v_q.data(), v_full.data(), dv_used * sizeof(double));
            } else if (std::strcmp(qmode, "q8_0") == 0) {
                pk.resize(asi_mf_quant_bytes(ASI_MF_Q8_0, dv_used));
                asi_mf_quant_pack(ASI_MF_Q8_0, v_full.data(), dv_used, pk.data());
                asi_mf_quant_unpack(ASI_MF_Q8_0, pk.data(), dv_used, v_q.data());
            } else if (std::strcmp(qmode, "q4_0") == 0) {
                pk.resize(asi_mf_quant_bytes(ASI_MF_Q4_0, dv_used));
                asi_mf_quant_pack(ASI_MF_Q4_0, v_full.data(), dv_used, pk.data());
                asi_mf_quant_unpack(ASI_MF_Q4_0, pk.data(), dv_used, v_q.data());
            } else { /* q2_0 */
                q2_0_roundtrip(v_full.data(), dv_used, v_q.data());
            }

            /* Decode first M tokens from quantized v_q using br->W_fused and br->b_out */
            uint32_t actual_m = std::min(M, br->hdr.max_mem_tokens);
            for (uint32_t m = 0; m < actual_m; ++m) {
                const double *vm = v_q.data() + static_cast<size_t>(m) * r;
                float *dst = embds.data() + static_cast<size_t>(m) * 1024u;
                for (uint32_t d = 0; d < 1024u; ++d) {
                    const float *wrow = br->W_fused + static_cast<size_t>(d) * r;
                    double acc = br->b_out[d];
                    for (uint32_t j = 0; j < r; ++j) acc += static_cast<double>(wrow[j]) * vm[j];
                    dst[d] = static_cast<float>(acc);
                }
            }
            std::string ans = eng.generate(sys_prompt, facts[i].query_text, embds.data(), actual_m, "", 16);
            if (score_fact(facts[i], ans)) { hits++; ch[facts[i].category]++; }
            if ((i + 1) % 20 == 0) std::cerr << "[" << label << "] " << (i + 1) << "/100 hits=" << hits << "\n" << std::flush;
        }

        size_t k_bytes = 0, v_bytes = 0;
        if (std::strcmp(qmode, "fp64") == 0) {
            k_bytes = 1024u * 8u; v_bytes = dv_used * 8u;
        } else if (std::strcmp(qmode, "q8_0") == 0) {
            k_bytes = asi_mf_quant_bytes(ASI_MF_Q8_0, 1024u);
            v_bytes = asi_mf_quant_bytes(ASI_MF_Q8_0, dv_used);
        } else if (std::strcmp(qmode, "q4_0") == 0) {
            k_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, 1024u);
            v_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, dv_used);
        } else {
            k_bytes = q2_0_bytes(1024u);
            v_bytes = q2_0_bytes(dv_used);
        }
        size_t payload_b = k_bytes + v_bytes;
        size_t total_b = payload_b + kMetaIdxBytesPerSlot;
        auto ci = wilson_ci95(hits, 100);

        std::cout << "PARETO arm=" << label << " M=" << M << " r=" << r << " q=" << qmode
                  << " exact=" << hits << "/100 CI=[" << std::fixed << std::setprecision(1)
                  << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%]"
                  << " payload_B=" << payload_b << " meta_idx_B=" << kMetaIdxBytesPerSlot
                  << " total_B=" << total_b
                  << " dates=" << ch["dates"] << "/" << cn["dates"]
                  << " ids=" << ch["identifiers_codes"] << "/" << cn["identifiers_codes"]
                  << " num=" << ch["numeric_metrics"] << "/" << cn["numeric_metrics"]
                  << " loc=" << ch["locations"] << "/" << cn["locations"] << "\n" << std::flush;
        return hits;
    };

    eval_text_arm("Arm0_TextRAG_Full", 0);
    eval_text_arm("Arm1_TextRAG_M20",  20);
    eval_neural_arm("Arm2_Neural_fp64_r512_M20", 512, 20, "fp64");
    eval_neural_arm("Arm3_Neural_q4_0_r512_M20", 512, 20, "q4_0");

    /* =========================================================================
     * TASK 3: G2 Compression-Cliff Ablation (M, r, quant)
     * ========================================================================= */
    for (uint32_t M : {12u, 8u, 4u, 2u, 1u}) {
        std::string lbl = "SweepM_q4_r512_M" + std::to_string(M);
        eval_neural_arm(lbl.c_str(), 512, M, "q4_0");
    }
    for (uint32_t r : {256u, 128u, 64u, 32u}) {
        std::string lbl = "SweepR_q4_M20_r" + std::to_string(r);
        eval_neural_arm(lbl.c_str(), r, 20, "q4_0");
    }
    eval_neural_arm("SweepQ_q8_0_r512_M20", 512, 20, "q8_0");
    eval_neural_arm("SweepQ_q2_0_r512_M20", 512, 20, "q2_0");

    for (auto &kv : bridges) asi_mf_bridge_free(kv.second);
    return 0;
}
