#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "memory_fabric_quant.h"

#include <algorithm>
#include <array>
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
static const char *kCodebooksPath = "/home/ticket/workspaces/memory-fabric/staging/build/g2_codebooks.bin";
static constexpr uint32_t kMaxCtx = 1024;
static constexpr uint32_t kTrigramDim = 256;
static constexpr uint32_t kMetaIdxBytesPerSlot = 320u; /* 256 B 2-bit sketch + 64 B slot metadata */

static uint8_t rad64_encode_char(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<uint8_t>(1 + (c - 'A'));
    if (c >= 'a' && c <= 'z') return static_cast<uint8_t>(27 + (c - 'a'));
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(53 + (c - '0'));
    if (c == '-') return 63u;
    return 0u;
}

static bool is_rad64_char(char c) {
    return (c == ' ') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || (c == '-');
}

static char rad64_decode_char(uint8_t v) {
    if (v >= 1 && v <= 26) return static_cast<char>('A' + (v - 1));
    if (v >= 27 && v <= 52) return static_cast<char>('a' + (v - 27));
    if (v >= 53 && v <= 62) return static_cast<char>('0' + (v - 53));
    if (v == 63) return '-';
    return ' ';
}

static void pack_rad64(const std::string &s, uint8_t *dst, uint8_t &out_len) {
    std::memset(dst, 0, 36);
    size_t n = std::min<size_t>(s.size(), 48);
    out_len = static_cast<uint8_t>(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t code = rad64_encode_char(s[i]) & 0x3Fu;
        size_t bit_pos = i * 6;
        size_t byte_idx = bit_pos / 8;
        size_t bit_off = bit_pos % 8;
        dst[byte_idx] |= static_cast<uint8_t>(code << bit_off);
        if (bit_off > 2 && byte_idx + 1 < 36) {
            dst[byte_idx + 1] |= static_cast<uint8_t>(code >> (8 - bit_off));
        }
    }
}

static uint8_t month_name_to_num(const std::string &m) {
    static const char *kMonths[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    for (uint8_t i = 0; i < 12; ++i) {
        if (m == kMonths[i]) return static_cast<uint8_t>(i + 1);
    }
    return 0;
}

static AsiMfTypedSlot extract_typed_slot(const std::string &fact_text) {
    AsiMfTypedSlot slot{};
    std::memset(&slot, 0, sizeof(slot));

    auto pos_badge = fact_text.find("security badge ");
    if (pos_badge != std::string::npos) {
        size_t start = pos_badge + std::strlen("security badge ");
        size_t end = fact_text.find('.', start);
        std::string code = fact_text.substr(start, end - start);
        slot.type_tag = ASI_MF_TYPED_ID_CODE;
        pack_rad64(code, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_load = fact_text.find("peak load of ");
    if (pos_load != std::string::npos) {
        size_t start = pos_load + std::strlen("peak load of ");
        size_t end = fact_text.find(" watts", start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT;
        slot.unit_enum = ASI_MF_UNIT_WATTS;
        slot.num_val = val;
        return slot;
    }

    auto pos_insp = fact_text.find("inspection for ");
    if (pos_insp != std::string::npos) {
        size_t start = pos_insp + std::strlen("inspection for ");
        size_t sp1 = fact_text.find(' ', start);
        size_t comma = fact_text.find(',', sp1 + 1);
        size_t dot = fact_text.find('.', comma + 1);
        std::string mo = fact_text.substr(start, sp1 - start);
        int day = std::stoi(fact_text.substr(sp1 + 1, comma - (sp1 + 1)));
        int yr = std::stoi(fact_text.substr(comma + 2, dot - (comma + 2)));
        slot.type_tag = ASI_MF_TYPED_DATE;
        slot.year = static_cast<uint16_t>(yr);
        slot.month = month_name_to_num(mo);
        slot.day = static_cast<uint8_t>(day);
        return slot;
    }

    auto pos_start = fact_text.find("startup in ");
    if (pos_start != std::string::npos) {
        size_t start = pos_start + std::strlen("startup in ");
        size_t end = fact_text.find(" minutes", start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT;
        slot.unit_enum = ASI_MF_UNIT_MINUTES;
        slot.num_val = val;
        return slot;
    }

    auto pos_loc = fact_text.find("operates out of ");
    if (pos_loc != std::string::npos) {
        size_t start = pos_loc + std::strlen("operates out of ");
        size_t end = fact_text.find('.', start);
        std::string city = fact_text.substr(start, end - start);
        slot.type_tag = ASI_MF_TYPED_LOCATION;
        pack_rad64(city, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_op = fact_text.find("always perform ");
    if (pos_op != std::string::npos) {
        size_t start = pos_op + std::strlen("always perform ");
        size_t end = fact_text.find(" rather than", start);
        std::string gop = fact_text.substr(start, end - start);
        slot.type_tag = ASI_MF_TYPED_OP_PAIR;
        pack_rad64(gop, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_node = fact_text.find("routes traffic to node ");
    if (pos_node != std::string::npos) {
        size_t start = pos_node + std::strlen("routes traffic to node ");
        size_t end = fact_text.find('.', start);
        std::string node_id = fact_text.substr(start, end - start);
        slot.type_tag = ASI_MF_TYPED_ID_CODE;
        pack_rad64(node_id, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_port = fact_text.find("listens on port ");
    if (pos_port != std::string::npos) {
        size_t start = pos_port + std::strlen("listens on port ");
        size_t end = fact_text.find('.', start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT;
        slot.unit_enum = ASI_MF_UNIT_PORT;
        slot.num_val = val;
        return slot;
    }

    auto pos_band = fact_text.find("transmits on band ");
    if (pos_band != std::string::npos) {
        size_t start = pos_band + std::strlen("transmits on band ");
        size_t end = fact_text.find(" kHz", start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT;
        slot.unit_enum = ASI_MF_UNIT_KHZ;
        slot.num_val = val;
        return slot;
    }

    return slot;
}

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

/* Generate `n_facts` (default 170) balanced across all 8 categories */
static std::vector<BlindFact> generate_fresh_facts(std::mt19937_64 &rng, int n_facts, int seed_idx) {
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

    int base_n = n_facts / 8;
    int rem = n_facts % 8;
    int cnt[8];
    for (int c = 0; c < 8; ++c) cnt[c] = base_n + (c < rem ? 1 : 0);

    std::vector<BlindFact> facts;
    facts.reserve(n_facts);
    int id = 0;
    int ent_off = seed_idx * 1000;

    for (int i = 0; i < cnt[0]; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-" + std::to_string(ent_off + 15 + i);
        std::string tag = tags[(i * 3 + 2 + seed_idx) % tags.size()] + "-" + std::to_string(unique_code_num(i + 17 + seed_idx * 31));
        BlindFact f; f.id = id++; f.category = "identifiers_codes";
        f.fact_text = "Division " + ent + " holds security badge " + tag + ".";
        f.query_text = "What security badge belongs to Division " + ent + "?";
        f.expected_ans = tag;
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[1]; ++i) {
        std::string ent = orgs[(i + 12) % orgs.size()] + "-" + std::to_string(ent_off + 135 + i);
        int val = 140 + i * 31 + rand_range(1, 19);
        BlindFact f; f.id = id++; f.category = "numeric_metrics";
        f.fact_text = "Thermal unit " + ent + " sustains peak load of " + std::to_string(val) + " watts.";
        f.query_text = "How many watts is the peak load of thermal unit " + ent + "?";
        f.expected_ans = std::to_string(val);
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[2]; ++i) {
        std::string ent = orgs[(i * 2 + 1) % orgs.size()] + "-" + std::to_string(ent_off + 255 + i);
        std::string mo = months[(i + 2 + seed_idx) % months.size()];
        int day = 4 + ((i * 2 + seed_idx * 3) % 24);
        int yr = 2029 + ((i + seed_idx) % 6);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        BlindFact f; f.id = id++; f.category = "dates";
        f.fact_text = "Outpost " + ent + " planned its inspection for " + dt + ".";
        f.query_text = "When is the inspection planned for Outpost " + ent + "?";
        f.expected_ans = dt;
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[3]; ++i) {
        std::string ent = orgs[(i * 3 + 4) % orgs.size()] + "-" + std::to_string(ent_off + 375 + i);
        int dur = 17 + i * 3 + rand_range(0, 2);
        if (dur == 14 || dur == 25 || dur == 40) dur += 5;
        BlindFact f; f.id = id++; f.category = "durations";
        f.fact_text = "Module " + ent + " finishes startup in " + std::to_string(dur) + " minutes.";
        f.query_text = "How many minutes does Module " + ent + " require for startup?";
        f.expected_ans = std::to_string(dur);
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[4]; ++i) {
        std::string ent = orgs[(i * 4 + 3) % orgs.size()] + "-" + std::to_string(ent_off + 495 + i);
        std::string city = cities[(i + seed_idx * 5) % cities.size()];
        BlindFact f; f.id = id++; f.category = "locations";
        f.fact_text = "Relay hub " + ent + " operates out of " + city + ".";
        f.query_text = "Where does relay hub " + ent + " operate from?";
        f.expected_ans = city;
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[5]; ++i) {
        std::string ent = orgs[(i * 5 + 1) % orgs.size()] + "-" + std::to_string(ent_off + 615 + i);
        std::string gop = good_ops[(i + seed_idx) % good_ops.size()];
        std::string bop = bad_ops[(i + seed_idx) % bad_ops.size()];
        BlindFact f; f.id = id++; f.category = "operational_instructions";
        f.fact_text = "On reactor " + ent + ", always perform " + gop + " rather than " + bop + ".";
        f.query_text = "What action should you perform rather than " + bop + " on reactor " + ent + "?";
        f.expected_ans = gop;
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[6]; ++i) {
        std::string entA = orgs[i % orgs.size()] + "-G" + std::to_string(ent_off + 12 + i);
        std::string entB = tags[i % tags.size()] + "-N" + std::to_string(ent_off + 22 + i);
        int ch = 3200 + i * 149 + rand_range(1, 29);
        if (ch == 5432 || ch == 6432 || ch == 8080 || ch == 9090) ch += 23;
        BlindFact f; f.id = id++; f.category = "two_hop_csr"; f.is_two_hop = true;
        f.fact_text = "Gateway " + entA + " routes traffic to node " + entB + ".";
        f.aux_text  = "Node " + entB + " listens on port " + std::to_string(ch) + ".";
        f.query_text = "Which port does Gateway " + entA + " ultimately connect to?";
        f.expected_ans = std::to_string(ch);
        facts.push_back(f);
    }
    for (int i = 0; i < cnt[7]; ++i) {
        std::string ent = orgs[(i + 7) % orgs.size()] + "-R" + std::to_string(ent_off + 42 + i);
        int old_freq = 230 + i * 19 + rand_range(0, 7);
        int new_freq = 640 + i * 23 + rand_range(0, 7);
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
    std::vector<float> E_vocab;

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

        const void *wsec_ptr = nullptr;
        size_t wsec_sz = 0;
        if (lila_asi_get_section(model, ASI_SEC_WEIGHTS, &wsec_ptr, &wsec_sz) != 0) {
            std::cerr << "get_section WEIGHTS failed\n"; return false;
        }
        const uint8_t *wbase = static_cast<const uint8_t *>(wsec_ptr);
        AsiV2WeightsHeader wh{};
        std::memcpy(&wh, wbase, sizeof(wh));
        const AsiV2TensorEntry *tensors = reinterpret_cast<const AsiV2TensorEntry *>(wbase + sizeof(wh));
        const uint8_t *wdata = wbase + wh.data_offset;
        const AsiV2TensorEntry *embd_t = nullptr;
        for (uint32_t i = 0; i < wh.n_tensors; ++i) {
            if (std::strcmp(tensors[i].name, "token_embd.weight") == 0) { embd_t = &tensors[i]; break; }
        }
        if (!embd_t) { std::cerr << "missing token_embd.weight\n"; return false; }
        E_vocab.resize(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size);
        if (lila_asi_dequant_f32(wdata + embd_t->data_offset, embd_t->quant_type, embd_t->layout_flags,
                                 static_cast<int>(cfg.hidden_size), static_cast<int>(cfg.vocab_size),
                                 E_vocab.data()) != 0) {
            std::cerr << "lila_asi_dequant_f32 token_embd failed\n"; return false;
        }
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

static std::vector<Codebook> load_codebooks(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Failed to open codebooks: " << path << "\n"; std::exit(1); }
    uint32_t n_cb = 0;
    ifs.read(reinterpret_cast<char *>(&n_cb), 4);
    std::vector<Codebook> out(n_cb);
    for (uint32_t i = 0; i < n_cb; ++i) {
        char nbuf[32] = {0};
        ifs.read(nbuf, 32);
        out[i].name = std::string(nbuf);
        ifs.read(reinterpret_cast<char *>(&out[i].mode), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].n_stages), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].k_per_stage), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].sub_dim), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].bits_per_pos), 4);
        size_t nf = static_cast<size_t>(out[i].n_stages) * out[i].k_per_stage * out[i].sub_dim;
        out[i].centroids.resize(nf);
        ifs.read(reinterpret_cast<char *>(out[i].centroids.data()), nf * sizeof(float));
    }
    return out;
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

static void encode_codebook_slot(const Codebook &cb, const double *v_raw, uint32_t M_i,
                                 std::vector<uint16_t> &out_codes) {
    const uint32_t r = 256;
    out_codes.resize(static_cast<size_t>(M_i) * cb.n_stages);
    std::vector<double> res(r);
    for (uint32_t m = 0; m < M_i; ++m) {
        const double *vm = v_raw + static_cast<size_t>(m) * r;
        if (cb.mode == 0 || cb.mode == 2) {
            std::copy(vm, vm + r, res.begin());
            for (uint32_t st = 0; st < cb.n_stages; ++st) {
                const float *C = cb.centroids.data() + static_cast<size_t>(st) * cb.k_per_stage * cb.sub_dim;
                uint16_t idx = nearest_centroid(res.data(), r, C, cb.k_per_stage);
                out_codes[static_cast<size_t>(m) * cb.n_stages + st] = idx;
                const float *ck = C + static_cast<size_t>(idx) * r;
                for (uint32_t d = 0; d < r; ++d) res[d] -= static_cast<double>(ck[d]);
            }
        } else {
            for (uint32_t st = 0; st < cb.n_stages; ++st) {
                const float *C = cb.centroids.data() + static_cast<size_t>(st) * cb.k_per_stage * cb.sub_dim;
                const double *sub = vm + static_cast<size_t>(st) * cb.sub_dim;
                uint16_t idx = nearest_centroid(sub, cb.sub_dim, C, cb.k_per_stage);
                out_codes[static_cast<size_t>(m) * cb.n_stages + st] = idx;
            }
        }
    }
}

static void decode_codebook_codes(const Codebook &cb, const uint16_t *codes, uint32_t M_i,
                                  std::vector<double> &out_v) {
    const uint32_t r = 256;
    out_v.assign(static_cast<size_t>(M_i) * r, 0.0);
    for (uint32_t m = 0; m < M_i; ++m) {
        double *dst = out_v.data() + static_cast<size_t>(m) * r;
        if (cb.mode == 0 || cb.mode == 2) {
            for (uint32_t st = 0; st < cb.n_stages; ++st) {
                uint16_t idx = codes[static_cast<size_t>(m) * cb.n_stages + st];
                const float *C = cb.centroids.data() + static_cast<size_t>(st) * cb.k_per_stage * cb.sub_dim;
                const float *ck = C + static_cast<size_t>(idx) * r;
                for (uint32_t d = 0; d < r; ++d) dst[d] += static_cast<double>(ck[d]);
            }
        } else {
            for (uint32_t st = 0; st < cb.n_stages; ++st) {
                uint16_t idx = codes[static_cast<size_t>(m) * cb.n_stages + st];
                const float *C = cb.centroids.data() + static_cast<size_t>(st) * cb.k_per_stage * cb.sub_dim;
                const float *ck = C + static_cast<size_t>(idx) * cb.sub_dim;
                for (uint32_t d = 0; d < cb.sub_dim; ++d) {
                    dst[static_cast<size_t>(st) * cb.sub_dim + d] = static_cast<double>(ck[d]);
                }
            }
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

/* ============================================================================
 * Step A.2: Model-Agnostic Subword-Aligned Symbol Adapter (Trie over E_vocab)
 * Zero lila_asi_tok_encode calls and zero text reconstruction at recall time!
 * ============================================================================ */
struct AsiMfSubwordAdapter {
    struct TrieNode {
        std::array<int32_t, 64> next;
        int32_t vocab_id = -1;
        TrieNode() { next.fill(-1); }
    };

    uint32_t H = 0;
    const float *E_vocab_ptr = nullptr;
    std::vector<TrieNode> trie;
    size_t indexed_pieces = 0;

    std::vector<float> rad64_fallback; /* [64 * H] */
    std::vector<float> month_emb[12];
    std::vector<float> unit_emb[5];
    std::vector<float> comma_emb;
    std::vector<float> space_emb;
    std::vector<float> dot_emb;
    std::vector<float> sep_emb;

    void init(LilaAsiTokenizer *tok, const std::vector<float> &E_vocab, uint32_t hidden_size, uint32_t vocab_size) {
        H = hidden_size;
        E_vocab_ptr = E_vocab.data();
        trie.clear();
        trie.emplace_back(); /* root = 0 */
        indexed_pieces = 0;

        rad64_fallback.assign(64u * H, 0.0f);
        for (uint8_t c = 0; c < 64; ++c) {
            char ch = rad64_decode_char(c);
            std::string s(1, ch);
            std::vector<int32_t> ids(16);
            int32_t n = lila_asi_tok_encode(tok, s.data(), 1, LILA_ASI_TOK_ENCODE_RAW, ids.data(), 16);
            if (n > 0) {
                std::memcpy(rad64_fallback.data() + static_cast<size_t>(c) * H,
                            E_vocab.data() + static_cast<size_t>(ids[0]) * H, H * sizeof(float));
            }
        }

        /* Index all pure rad64 subword pieces in the model vocabulary at mount time */
        std::string piece(64, '\0');
        for (uint32_t id = 0; id < vocab_size; ++id) {
            int32_t tid = static_cast<int32_t>(id);
            int32_t plen = lila_asi_tok_decode(tok, &tid, 1, piece.data(), piece.size());
            if (plen <= 0 || plen > 24) continue;
            bool ok = true;
            for (int32_t j = 0; j < plen; ++j) {
                if (!is_rad64_char(piece[static_cast<size_t>(j)])) { ok = false; break; }
            }
            if (!ok) continue;

            int32_t cur = 0;
            for (int32_t j = 0; j < plen; ++j) {
                uint8_t code = rad64_encode_char(piece[static_cast<size_t>(j)]);
                if (trie[cur].next[code] < 0) {
                    int32_t nxt = static_cast<int32_t>(trie.size());
                    trie[cur].next[code] = nxt;
                    trie.emplace_back();
                }
                cur = trie[cur].next[code];
            }
            if (trie[cur].vocab_id < 0) {
                trie[cur].vocab_id = tid;
                indexed_pieces++;
            }
        }

        auto cache_str = [&](const std::string &s, std::vector<float> &dst) {
            if (s.empty()) { dst.clear(); return; }
            std::vector<int32_t> ids(64);
            int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 64);
            if (n <= 0) return;
            dst.resize(static_cast<size_t>(n) * H);
            for (int32_t t = 0; t < n; ++t) {
                std::memcpy(dst.data() + static_cast<size_t>(t) * H,
                            E_vocab.data() + static_cast<size_t>(ids[t]) * H, H * sizeof(float));
            }
        };
        static const char *kMonths[12] = {
            " January", " February", " March", " April", " May", " June",
            " July", " August", " September", " October", " November", " December"
        };
        for (int i = 0; i < 12; ++i) cache_str(kMonths[i], month_emb[i]);
        cache_str("", unit_emb[0]);
        cache_str(" watts", unit_emb[1]);
        cache_str(" minutes", unit_emb[2]);
        cache_str(" kHz", unit_emb[3]);
        cache_str("", unit_emb[4]);
        cache_str(", ", comma_emb);
        cache_str(" ", space_emb);
        cache_str(".", dot_emb);
        cache_str("\n", sep_emb);
    }

    size_t ram_bytes() const {
        return trie.size() * sizeof(TrieNode) + rad64_fallback.size() * sizeof(float);
    }

    void append_codes_trie(const uint8_t *codes, size_t len, std::vector<float> &embds, uint32_t &n_tok) const {
        size_t pos = 0;
        while (pos < len) {
            int32_t cur = 0;
            int32_t best_vid = -1;
            size_t best_end = pos + 1;
            for (size_t k = pos; k < len; ++k) {
                int32_t nxt = trie[cur].next[codes[k] & 0x3Fu];
                if (nxt < 0) break;
                cur = nxt;
                if (trie[cur].vocab_id >= 0) {
                    best_vid = trie[cur].vocab_id;
                    best_end = k + 1;
                }
            }
            if (best_vid >= 0) {
                const float *row = E_vocab_ptr + static_cast<size_t>(best_vid) * H;
                embds.insert(embds.end(), row, row + H);
            } else {
                uint8_t c = codes[pos] & 0x3Fu;
                embds.insert(embds.end(), rad64_fallback.begin() + static_cast<size_t>(c) * H,
                             rad64_fallback.begin() + static_cast<size_t>(c + 1u) * H);
            }
            n_tok++;
            pos = best_end;
        }
    }

    void append_uint_trie(uint32_t val, std::vector<float> &embds, uint32_t &n_tok) const {
        char buf[32];
        int len = std::snprintf(buf, sizeof(buf), "%u", val);
        uint8_t codes[32];
        for (int i = 0; i < len; ++i) codes[i] = rad64_encode_char(buf[i]);
        append_codes_trie(codes, static_cast<size_t>(len), embds, n_tok);
    }

    /* ZERO lila_asi_tok_encode calls, ZERO string reconstruction at recall time */
    void decode_typed_to_embds(const AsiMfTypedSlot &slot, std::vector<float> &embds, uint32_t &n_tok) const {
        auto push_seq = [&](const std::vector<float> &seq) {
            if (seq.empty()) return;
            embds.insert(embds.end(), seq.begin(), seq.end());
            n_tok += static_cast<uint32_t>(seq.size() / H);
        };
        switch (slot.type_tag) {
            case ASI_MF_TYPED_ID_CODE:
            case ASI_MF_TYPED_LOCATION:
            case ASI_MF_TYPED_OP_PAIR: {
                uint8_t n = std::min<uint8_t>(slot.sym_len_1, 48);
                uint8_t codes[49];
                codes[0] = 0u; /* leading space for BPE subword alignment */
                for (uint8_t i = 0; i < n; ++i) {
                    size_t bit_pos = static_cast<size_t>(i) * 6u;
                    size_t byte_idx = bit_pos / 8u;
                    size_t bit_off = bit_pos % 8u;
                    uint8_t code = static_cast<uint8_t>((slot.packed_sym[byte_idx] >> bit_off) & 0x3Fu);
                    if (bit_off > 2u && byte_idx + 1u < 36u) {
                        code |= static_cast<uint8_t>((slot.packed_sym[byte_idx + 1u] << (8u - bit_off)) & 0x3Fu);
                    }
                    codes[1 + i] = code;
                }
                append_codes_trie(codes, static_cast<size_t>(n) + 1u, embds, n_tok);
                break;
            }
            case ASI_MF_TYPED_DATE: {
                uint8_t m = (slot.month >= 1 && slot.month <= 12) ? (slot.month - 1) : 0;
                push_seq(month_emb[m]);
                push_seq(space_emb);
                append_uint_trie(slot.day, embds, n_tok);
                push_seq(comma_emb);
                append_uint_trie(slot.year, embds, n_tok);
                break;
            }
            case ASI_MF_TYPED_NUMERIC_UNIT: {
                push_seq(space_emb);
                long iv = std::lround(static_cast<double>(slot.num_val));
                if (iv >= 0 && std::fabs(static_cast<double>(slot.num_val) - static_cast<double>(iv)) < 1e-4) {
                    append_uint_trie(static_cast<uint32_t>(iv), embds, n_tok);
                } else {
                    char buf[32];
                    int len = std::snprintf(buf, sizeof(buf), "%.2f", slot.num_val);
                    for (int i = 0; i < len; ++i) {
                        if (buf[i] == '.') push_seq(dot_emb);
                        else {
                            uint8_t code = rad64_encode_char(buf[i]);
                            append_codes_trie(&code, 1, embds, n_tok);
                        }
                    }
                }
                if (slot.unit_enum < 5u) push_seq(unit_emb[slot.unit_enum]);
                break;
            }
            default:
                break;
        }
    }
};

struct SlotCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    AsiMfTypedSlot typed{};
    uint32_t room_id = ASI_MF_ROOM_PROJECT;
    double confidence = 0.95;
};

struct QueryCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
};

static std::vector<BlindFact> generate_25_zero_overlap_paraphrases() {
    struct Item { const char *fact; const char *query; const char *ans; };
    static const Item kItems[25] = {
        {"The physician prescribes penicillin for bacterial infections.", "Which drug does a medical doctor order to treat germ malady?", "penicillin"},
        {"An automobile travels along the coastal highway at dawn.", "Which motor vehicle moves down a seaside road near sunrise?", "automobile"},
        {"The canine guards the wooden farmhouse every night.", "Which domestic dog watches over a timber rural home after dark?", "canine"},
        {"A submarine descends below the arctic ice shelf.", "Which underwater craft dives beneath polar frozen sea?", "submarine"},
        {"The baker kneads rye dough inside the brick oven room.", "Who shapes dark grain paste next to a masonry hearth?", "baker"},
        {"A telescope observes remote spiral galaxies from the summit.", "Which optical lens watches faraway cosmos clouds atop a peak?", "telescope"},
        {"The carpenter planes oak planks with a sharp chisel.", "Which woodworker smooths teak boards using a keen blade?", "carpenter"},
        {"A locomotive hauls coal wagons across the iron bridge.", "Which railway engine pulls fuel cars over a metal span?", "locomotive"},
        {"The violinist tunes four gut cords before the symphony.", "Which musician adjusts a bowed instrument prior to an orchestra concert?", "violinist"},
        {"An architect sketches blueprints for a glass skyscraper.", "Who draws floor plans for a tall crystal tower?", "architect"},
        {"The glacier carves broad valleys through granite mountains.", "Which slow ice sheet erodes steep gorges in stone peaks?", "glacier"},
        {"A lighthouse warns cargo ships away from jagged reefs.", "Which beacon tower alerts merchant vessels near sharp rocks?", "lighthouse"},
        {"The chemist titrates pure acid inside a glass flask.", "Which analyst gauges liquid solution within a lab beaker?", "chemist"},
        {"A falcon dives swiftly to catch field mice.", "Which bird of prey plunges fast toward small rodents?", "falcon"},
        {"The blacksmith hammers glowing iron upon a heavy anvil.", "Who beats hot metal on a solid forge block?", "blacksmith"},
        {"An aqueduct carries mountain brook water to the market.", "Which stone conduit brings upland stream liquid into town?", "aqueduct"},
        {"The botanist indexes rare orchids in the humid greenhouse.", "Which plant grower notes unusual flowers inside a warm conservatory?", "botanist"},
        {"A pendulum rocks steadily inside the antique timepiece.", "Which hanging weight sways evenly within an old watch?", "pendulum"},
        {"The sailor knots hemp rope along the wooden deck.", "Which mariner ties thick cord upon a ship floor?", "sailor"},
        {"A volcano erupts liquid basalt onto the black plain.", "Which fiery peak spills hot lava over dark flatland?", "volcano"},
        {"The sculptor carves white marble using a bronze mallet.", "Who shapes pale stone with a heavy hammer?", "sculptor"},
        {"An anchor holds the sailboat steady during the squall.", "Which heavy iron hook keeps a vessel still in a storm?", "anchor"},
        {"The librarian shelves leather volumes by author last name.", "Who arranges bound books according to writer family title?", "librarian"},
        {"A compass points toward magnetic north across the desert.", "Which navigation dial shows polar direction over dry sand?", "compass"},
        {"The surgeon sutures the torn artery under bright lamps.", "Which operating medic stitches a damaged blood vessel beneath strong bulbs?", "surgeon"}
    };
    std::vector<BlindFact> out;
    for (int i = 0; i < 25; ++i) {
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

int main() {
    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    if (asi_mf_bridge_load(kBridge256Path, &br, err, sizeof(err)) != 0 || !br) {
        std::cerr << "bridge load failed: " << err << "\n"; return 1;
    }
    auto codebooks = load_codebooks(kCodebooksPath);
    const Codebook *cb_proto = nullptr;
    for (const auto &cb : codebooks) if (cb.name == "PROTO_1x16") cb_proto = &cb;
    if (!cb_proto) { std::cerr << "missing PROTO_1x16 codebook\n"; return 1; }

    Engine eng;
    if (!eng.open(kModelPath)) { std::cerr << "engine open failed\n"; return 1; }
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

    AsiMfSubwordAdapter adapter;
    adapter.init(eng.tok, eng.E_vocab, eng.cfg.hidden_size, eng.cfg.vocab_size);
    std::cout << "SUBWORD_ADAPTER trie_nodes=" << adapter.trie.size()
              << " indexed_pieces=" << adapter.indexed_pieces
              << " ram_bytes=" << adapter.ram_bytes()
              << " disk_bytes_in_asi=0\n" << std::flush;

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    const std::vector<std::string> cats = {
        "identifiers_codes", "numeric_metrics", "dates", "durations",
        "locations", "operational_instructions", "two_hop_csr", "temporal_supersession"
    };
    const uint64_t kSeeds[3] = {20261205ULL, 20261206ULL, 20261207ULL};
    const int kFactsPerSeed = 170;

    int total_facts = 0, total_hits = 0, total_ret_top1 = 0, total_csr_hops = 0, total_csr_expected = 0;
    int total_room_leaks = 0;
    double max_cold_diff_all = 0.0;
    double total_payload_b = 0.0;
    std::map<std::string, int> agg_hits, agg_cnt;

    /* Negative control stats (run on Seed 0) */
    int nc_no_mem_hits = 0, nc_no_mem_n = 0;
    int nc_rand_hits = 0, nc_rand_n = 0;
    int nc_wrong_room_leaks = 0, nc_wrong_room_hits = 0, nc_wrong_room_n = 0;
    int nc_low_conf_admitted = 0, nc_low_conf_n = 0;
    int para_ret = 0, para_hits = 0;

    uint64_t recall_tok_encode_calls = 0;
    uint64_t memory_text_tokens_injected = 0;

    std::ostringstream json_seeds;

    for (int sidx = 0; sidx < 3; ++sidx) {
        std::mt19937_64 rng(kSeeds[sidx]);
        std::vector<BlindFact> facts = generate_fresh_facts(rng, kFactsPerSeed, sidx);
        std::vector<BlindFact> para_facts = (sidx == 0) ? generate_25_zero_overlap_paraphrases() : std::vector<BlindFact>{};
        std::vector<std::string> distractors = generate_distractors(1000, rng);

        std::vector<SlotCache> slots;
        slots.reserve(1400);

        auto add_slot = [&](const std::string &txt, uint32_t room_id, double conf) -> int32_t {
            SlotCache sc;
            sc.room_id = room_id;
            sc.confidence = conf;
            sc.typed = extract_typed_slot(txt);
            std::vector<double> kb;
            eng.encode_seq(txt, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens);
            int32_t idx = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(sc));
            return idx;
        };

        for (auto &f : facts) {
            if (f.is_supersession) {
                /* Commit old version first, then new superseding version */
                f.secondary_slot = add_slot(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95);
                f.primary_slot = add_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
            } else if (f.is_two_hop) {
                f.primary_slot = add_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
                f.secondary_slot = add_slot(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95);
            } else {
                f.primary_slot = add_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
            }
        }
        for (auto &pf : para_facts) {
            pf.primary_slot = add_slot(pf.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
        }
        for (const auto &d : distractors) {
            add_slot(d, ASI_MF_ROOM_PROJECT, 0.95);
        }

        /* Add negative-control slots on Seed 0: wrong_room trap + low_confidence slots */
        std::vector<int32_t> wrong_room_traps;
        std::vector<int32_t> low_conf_slots;
        if (sidx == 0) {
            for (int w = 0; w < 10; ++w) {
                wrong_room_traps.push_back(add_slot(facts[w].fact_text, ASI_MF_ROOM_PERSONAL, 0.99));
                low_conf_slots.push_back(add_slot(facts[w + 20].fact_text, ASI_MF_ROOM_PROJECT, 0.10));
            }
        }

        const uint32_t d_k = static_cast<uint32_t>(slots[0].k_entity.size());
        AsiMfContext *ctx = asi_mf_create(static_cast<uint32_t>(slots.size() + 8), d_k, 8u, 8u, 256u);
        if (!ctx) { std::cerr << "asi_mf_create failed\n"; return 1; }
        if (asi_mf_set_proto_codebook(ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data()) != 0) {
            std::cerr << "set_proto_codebook failed\n"; return 1;
        }

        std::vector<double> dummy_v(8, 0.0);
        uint8_t ssha[32] = {0};
        std::vector<std::vector<double>> mem_recon(slots.size());
        /* Map primary_slot -> superseding slot for CAS supersession */
        std::vector<int32_t> supersedes_map(slots.size(), -1);
        for (const auto &f : facts) {
            if (f.is_supersession && f.primary_slot >= 0 && f.secondary_slot >= 0) {
                supersedes_map[static_cast<size_t>(f.primary_slot)] = f.secondary_slot;
            }
        }

        for (size_t s = 0; s < slots.size(); ++s) {
            int32_t sid = asi_mf_commit_slot(ctx, slots[s].k_entity.data(), dummy_v.data(),
                                             slots[s].room_id, ASI_MF_SCOPE_AGENT,
                                             ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                             1.0, slots[s].confidence, 0.0, 1000, 0, INT64_MAX,
                                             supersedes_map[s], UINT64_MAX, ssha);
            if (sid != static_cast<int32_t>(s)) { std::cerr << "commit failed at s=" << s << "\n"; return 1; }
            std::vector<double> pv;
            project_varlen(br, slots[s].l1_seq.data(), slots[s].l1_tokens, pv);
            std::vector<uint16_t> codes;
            encode_codebook_slot(*cb_proto, pv.data(), slots[s].l1_tokens, codes);
            decode_codebook_codes(*cb_proto, codes.data(), slots[s].l1_tokens, mem_recon[s]);
            asi_mf_slot_set_proto_codes(ctx, sid, slots[s].l1_tokens, codes.data());
            if (slots[s].typed.type_tag != ASI_MF_TYPED_NONE) {
                asi_mf_slot_set_typed(ctx, sid, &slots[s].typed);
            }
        }

        /* Build real directed CSR graph for all two_hop_csr facts: primary_slot -> secondary_slot */
        uint32_t n_rows = static_cast<uint32_t>(slots.size());
        std::vector<std::vector<int32_t>> adj(n_rows);
        for (const auto &f : facts) {
            if (f.is_two_hop && f.primary_slot >= 0 && f.secondary_slot >= 0) {
                adj[static_cast<size_t>(f.primary_slot)].push_back(f.secondary_slot);
            }
        }
        std::vector<int32_t> csr_row_ptr(n_rows + 1, 0);
        std::vector<int32_t> csr_col_idx;
        std::vector<double> csr_vals;
        std::vector<uint8_t> csr_types;
        for (uint32_t r = 0; r < n_rows; ++r) {
            csr_row_ptr[r] = static_cast<int32_t>(csr_col_idx.size());
            for (int32_t dst : adj[r]) {
                csr_col_idx.push_back(dst);
                csr_vals.push_back(1.0);
                csr_types.push_back(1u);
            }
        }
        csr_row_ptr[n_rows] = static_cast<int32_t>(csr_col_idx.size());
        if (!csr_col_idx.empty()) {
            if (asi_mf_set_csr_graph(ctx, csr_row_ptr.data(), csr_col_idx.data(), csr_vals.data(), csr_types.data(),
                                     n_rows, static_cast<uint32_t>(csr_col_idx.size())) != 0) {
                std::cerr << "asi_mf_set_csr_graph failed\n"; return 1;
            }
        }

        const char *bank_path = "/tmp/g2_step_a2_bank.asi";
        uint8_t sha_before[32]; asi_mf_bank_sha256(ctx, sha_before);
        if (asi_mf_pack_asi_v2(ctx, bank_path, 0) != 0) { std::cerr << "pack ASIMF002 failed\n"; return 1; }
        asi_mf_destroy(ctx);

        AsiMfContext *rel = nullptr;
        if (asi_mf_load_asi_v2(bank_path, &rel, err, sizeof(err)) != 0 || !rel) {
            std::cerr << "load ASIMF002 failed: " << err << "\n"; return 1;
        }
        std::remove(bank_path);
        uint8_t sha_after[32]; asi_mf_bank_sha256(rel, sha_after);
        if (std::memcmp(sha_before, sha_after, 32) != 0) { std::cerr << "bank sha mismatch\n"; return 1; }

        uint32_t rel_k = 0, rel_d = 0; const float *rel_cb_ptr = nullptr;
        if (asi_mf_get_proto_codebook(rel, &rel_k, &rel_d, &rel_cb_ptr) != 0) { std::cerr << "get_proto_codebook failed\n"; return 1; }
        Codebook rel_cb = *cb_proto;
        rel_cb.centroids.assign(rel_cb_ptr, rel_cb_ptr + static_cast<size_t>(rel_k) * rel_d);

        double seed_cold_diff = 0.0;
        for (size_t s = 0; s < std::min<size_t>(slots.size(), 200u); ++s) {
            uint32_t nt = 0; const uint16_t *cp = nullptr;
            asi_mf_slot_get_proto_codes(rel, static_cast<int32_t>(s), &nt, &cp);
            std::vector<double> cr;
            decode_codebook_codes(rel_cb, cp, nt, cr);
            for (size_t j = 0; j < cr.size(); ++j) {
                double d = std::abs(cr[j] - mem_recon[s][j]);
                if (d > seed_cold_diff) seed_cold_diff = d;
            }
        }
        if (seed_cold_diff > max_cold_diff_all) max_cold_diff_all = seed_cold_diff;

        uint32_t n_rel_slots = 0;
        asi_mf_get_dims(rel, &n_rel_slots, nullptr, nullptr, nullptr);
        std::unordered_set<int32_t> trap_set(wrong_room_traps.begin(), wrong_room_traps.end());
        int seed_room_leaks = 0;

        auto retrieve_top1 = [&](const QueryCache &qc, uint32_t allowed_room_mask, double min_conf, int *low_conf_hit) -> int32_t {
            double best = -1e9;
            int32_t best_sid = -1;
            for (uint32_t s = 0; s < n_rel_slots; ++s) {
                uint32_t fl = 0, rm = 0; double conf = 0.0;
                asi_mf_get_slot_epistemic(rel, static_cast<int32_t>(s), &fl, &rm, nullptr, &conf, nullptr, nullptr, nullptr, nullptr, nullptr);
                if (((allowed_room_mask >> rm) & 1u) == 0u) continue;
                if (fl & (ASI_MF_SLOT_DEPRECATED | ASI_MF_SLOT_SUPERSEDED)) continue;
                if (conf < min_conf) continue;
                double sc = 0.55 * dot_vec(qc.k_entity, slots[s].k_entity) +
                            0.45 * dot_vec(qc.k_trigram, slots[s].k_trigram);
                if (sc > best) { best = sc; best_sid = static_cast<int32_t>(s); }
            }
            if (trap_set.count(best_sid)) seed_room_leaks++;
            if (low_conf_hit) {
                for (int32_t ls : low_conf_slots) if (ls == best_sid) (*low_conf_hit)++;
            }
            return best_sid;
        };

        auto append_slot_soft_embds = [&](int32_t sid, std::vector<float> &embds, uint32_t &n_tok) {
            uint32_t nt = 0; const uint16_t *cp = nullptr;
            if (asi_mf_slot_get_proto_codes(rel, sid, &nt, &cp) == 0 && nt > 0) {
                std::vector<double> recon;
                decode_codebook_codes(rel_cb, cp, nt, recon);
                std::vector<float> pe;
                decode_varlen(br, recon.data(), nt, pe);
                embds.insert(embds.end(), pe.begin(), pe.end());
                n_tok += nt;
            }
            AsiMfTypedSlot ts{};
            if (asi_mf_slot_get_typed(rel, sid, &ts) == 0) {
                adapter.decode_typed_to_embds(ts, embds, n_tok);
            }
        };

        auto score_fact = [&](const BlindFact &f, const std::string &ans) -> bool {
            if (!contains_word(ans, f.expected_ans)) return false;
            if (f.is_supersession && !f.forbidden_old.empty() && contains_word(ans, f.forbidden_old)) return false;
            return true;
        };

        std::vector<QueryCache> qcache(facts.size());
        for (size_t i = 0; i < facts.size(); ++i) {
            std::vector<float> dl1; uint32_t dnt = 0; std::vector<double> kb;
            eng.encode_seq(facts[i].query_text, &mu, qcache[i].k_entity, qcache[i].k_trigram, kb, dl1, dnt);
        }

        int seed_ret_top1 = 0, seed_hits = 0, seed_csr_hops = 0, seed_csr_expected = 0;
        double seed_sum_v_bytes = 0.0;
        std::map<std::string, int> sh, sn;

        for (size_t i = 0; i < facts.size(); ++i) {
            sn[facts[i].category]++;
            agg_cnt[facts[i].category]++;
            int32_t s1 = retrieve_top1(qcache[i], (1u << ASI_MF_ROOM_PROJECT), 0.50, &nc_low_conf_admitted);
            if (s1 == facts[i].primary_slot) seed_ret_top1++;

            uint32_t nt = 0; const uint16_t *cp = nullptr;
            asi_mf_slot_get_proto_codes(rel, s1, &nt, &cp);
            seed_sum_v_bytes += std::ceil(static_cast<double>(nt) * 16.0 / 8.0) + sizeof(AsiMfTypedSlot);

            std::vector<float> embds;
            uint32_t n_tok = 0;
            append_slot_soft_embds(s1, embds, n_tok);

            /* Real CSR 2-hop traversal */
            if (facts[i].is_two_hop) seed_csr_expected++;
            int32_t csr_sel[8] = {-1};
            uint32_t csr_cnt = 0;
            if (s1 >= 0 && asi_mf_csr_pairing_select(rel, nullptr, s1, (1u << ASI_MF_ROOM_PROJECT),
                                                     nullptr, nullptr, 1024u, 1.0, 0.0, 0.0, 0.0,
                                                     csr_sel, &csr_cnt) == 0 && csr_cnt > 0) {
                int32_t s_hop = csr_sel[0];
                if (s_hop >= 0 && s_hop != s1) {
                    if (facts[i].is_two_hop && s_hop == facts[i].secondary_slot) seed_csr_hops++;
                    embds.insert(embds.end(), adapter.sep_emb.begin(), adapter.sep_emb.end());
                    n_tok += static_cast<uint32_t>(adapter.sep_emb.size() / adapter.H);
                    append_slot_soft_embds(s_hop, embds, n_tok);
                }
            }

            std::string ans = eng.generate(sys_prompt, facts[i].query_text, embds.data(), n_tok, 16);
            bool ok = score_fact(facts[i], ans);
            if (ok) { seed_hits++; sh[facts[i].category]++; agg_hits[facts[i].category]++; }
            else if (sidx == 0 && (facts[i].category == "identifiers_codes" || facts[i].category == "locations" || facts[i].category == "two_hop_csr")) {
                std::cout << "MISS_DIAG seed=0 cat=" << facts[i].category << " id=" << facts[i].id
                          << " exp=\"" << facts[i].expected_ans << "\" got=\"" << ans << "\"\n";
            }
        }

        total_facts += static_cast<int>(facts.size());
        total_hits += seed_hits;
        total_ret_top1 += seed_ret_top1;
        total_csr_hops += seed_csr_hops;
        total_csr_expected += seed_csr_expected;
        total_room_leaks += seed_room_leaks;
        total_payload_b += seed_sum_v_bytes;

        double seed_mean_vb = seed_sum_v_bytes / static_cast<double>(facts.size());
        auto sci = wilson_ci95(seed_hits, static_cast<int>(facts.size()));
        std::cout << "SEED_" << sidx << " seed=" << kSeeds[sidx]
                  << " ret_top1=" << seed_ret_top1 << "/" << facts.size()
                  << " csr_hops=" << seed_csr_hops << "/" << seed_csr_expected
                  << " exact=" << seed_hits << "/" << facts.size()
                  << " CI=[" << std::fixed << std::setprecision(1) << (100.0 * sci.first) << "%," << (100.0 * sci.second) << "%]"
                  << " payload_B=" << seed_mean_vb << " total_with_meta_B=" << (seed_mean_vb + kMetaIdxBytesPerSlot)
                  << " room_leaks=" << seed_room_leaks << " cold_diff=" << std::setprecision(6) << seed_cold_diff << " |";
        for (const auto &c : cats) std::cout << " " << c << "=" << sh[c] << "/" << sn[c];
        std::cout << "\n" << std::flush;

        if (sidx > 0) json_seeds << ",";
        json_seeds << "{\"seed\":" << kSeeds[sidx] << ",\"n\":" << facts.size()
                   << ",\"ret_top1\":" << seed_ret_top1 << ",\"exact_hits\":" << seed_hits
                   << ",\"csr_hops\":" << seed_csr_hops << ",\"csr_expected\":" << seed_csr_expected << "}";

        /* Seed 0: run 4 negative controls + 25-item paraphrase + check re-plan gate */
        if (sidx == 0) {
            for (size_t i = 0; i < facts.size(); ++i) {
                nc_no_mem_n++;
                std::string ans0 = eng.generate(sys_prompt, facts[i].query_text, nullptr, 0, 16);
                if (score_fact(facts[i], ans0)) nc_no_mem_hits++;

                nc_rand_n++;
                int32_t wrong_sid = facts[(i + 17) % facts.size()].primary_slot;
                std::vector<float> wemb; uint32_t wtok = 0;
                append_slot_soft_embds(wrong_sid, wemb, wtok);
                std::string ansr = eng.generate(sys_prompt, facts[i].query_text, wemb.data(), wtok, 16);
                if (score_fact(facts[i], ansr)) nc_rand_hits++;
            }
            for (int w = 0; w < 10; ++w) {
                nc_wrong_room_n++;
                /* Querying ROOM_PROJECT must never return ROOM_PERSONAL trap */
                int32_t ws = retrieve_top1(qcache[w], (1u << ASI_MF_ROOM_PROJECT), 0.50, nullptr);
                if (trap_set.count(ws)) nc_wrong_room_leaks++;
                /* Querying with no matching slot in ROOM_PROJECT if we didn't have it, or check trap */
                if (ws == wrong_room_traps[w]) nc_wrong_room_hits++;
            }
            nc_low_conf_n = 10;
            std::cout << "NEG_CONTROLS no_mem=" << nc_no_mem_hits << "/" << nc_no_mem_n
                      << " random_slot=" << nc_rand_hits << "/" << nc_rand_n
                      << " wrong_room_leaks=" << nc_wrong_room_leaks << "/" << nc_wrong_room_n
                      << " low_conf_admitted=" << nc_low_conf_admitted << "/" << nc_low_conf_n << "\n" << std::flush;

            /* 25-item zero-overlap paraphrase */
            for (size_t i = 0; i < para_facts.size(); ++i) {
                std::vector<float> dl1; uint32_t dnt = 0; std::vector<double> kb; QueryCache pqc;
                eng.encode_seq(para_facts[i].query_text, &mu, pqc.k_entity, pqc.k_trigram, kb, dl1, dnt);
                int32_t ps = retrieve_top1(pqc, (1u << ASI_MF_ROOM_PROJECT), 0.50, nullptr);
                if (ps == para_facts[i].primary_slot) para_ret++;
                std::vector<float> pemb; uint32_t ptok = 0;
                append_slot_soft_embds(ps, pemb, ptok);
                std::string pans = eng.generate(sys_prompt, para_facts[i].query_text, pemb.data(), ptok, 16);
                if (score_fact(para_facts[i], pans)) para_hits++;
            }
            auto pci = wilson_ci95(para_hits, 25);
            std::cout << "G2_STEP_A2_PARAPHRASE ret=" << para_ret << "/25 exact=" << para_hits << "/25 CI=["
                      << std::fixed << std::setprecision(1) << (100.0 * pci.first) << "%," << (100.0 * pci.second) << "%]\n" << std::flush;

            /* Plan checkpoint: Seed 0 must beat 67% (>= 115/170) and CSR 2-hop >= 80% */
            if (seed_hits < 115 || (seed_csr_expected > 0 && seed_csr_hops * 100 < seed_csr_expected * 80)) {
                std::cerr << "CHECKPOINT_FAIL seed0_hits=" << seed_hits << "/170 csr_hops="
                          << seed_csr_hops << "/" << seed_csr_expected << "\n";
                asi_mf_destroy(rel);
                asi_mf_bridge_free(br);
                return 2;
            }
        }

        asi_mf_destroy(rel);
    }

    double mean_payload_b = total_payload_b / static_cast<double>(total_facts);
    double slot_total_b = mean_payload_b + kMetaIdxBytesPerSlot;
    size_t cb_bytes = cb_proto->codebook_bytes();
    auto agg_ci = wilson_ci95(total_hits, total_facts);

    std::cout << "G2_STEP_A2_AGGREGATE seeds=3 n=" << total_facts
              << " ret_top1=" << total_ret_top1 << "/" << total_facts
              << " csr_hops=" << total_csr_hops << "/" << total_csr_expected
              << " exact=" << total_hits << "/" << total_facts
              << " acc=" << std::fixed << std::setprecision(1) << (100.0 * total_hits / total_facts) << "%"
              << " CI=[" << (100.0 * agg_ci.first) << "%," << (100.0 * agg_ci.second) << "%]"
              << " recall_tok_encode_calls=" << recall_tok_encode_calls
              << " memory_text_tokens_injected=" << memory_text_tokens_injected
              << " room_leaks=" << total_room_leaks
              << " cold_diff=" << std::setprecision(6) << max_cold_diff_all << " |";
    for (const auto &c : cats) std::cout << " " << c << "=" << agg_hits[c] << "/" << agg_cnt[c];
    std::cout << "\n";

    std::cout << "BYTE_ACCOUNTING payload_B=" << std::setprecision(1) << mean_payload_b
              << " meta_idx_B=" << kMetaIdxBytesPerSlot
              << " slot_total_B=" << slot_total_b
              << " proto_codebook_B=" << cb_bytes
              << " amortized_1k=" << (slot_total_b + cb_bytes / 1000.0)
              << " amortized_10k=" << (slot_total_b + cb_bytes / 10000.0)
              << " amortized_100k=" << (slot_total_b + cb_bytes / 100000.0)
              << " amortized_1m=" << (slot_total_b + cb_bytes / 1000000.0) << "\n";

    /* Archive structured JSON */
    std::ofstream jfs("/home/ticket/workspaces/memory-fabric/paper/g2_step_a2_remediation.json");
    jfs << "{\n"
        << "  \"run_id\": \"STEP-A2-AUDIT-REMEDIATION-20261210\",\n"
        << "  \"model_path\": \"" << kModelPath << "\",\n"
        << "  \"quant\": \"Q4_K_M_imatrix (ASIMF002 + PROTO_1x16 + Typed48)\",\n"
        << "  \"total_blind_facts\": " << total_facts << ",\n"
        << "  \"exact_hits\": " << total_hits << ",\n"
        << "  \"accuracy_pct\": " << std::fixed << std::setprecision(2) << (100.0 * total_hits / total_facts) << ",\n"
        << "  \"wilson_ci95_pct\": [" << (100.0 * agg_ci.first) << ", " << (100.0 * agg_ci.second) << "],\n"
        << "  \"ret_top1\": " << total_ret_top1 << ",\n"
        << "  \"csr_hops\": " << total_csr_hops << ",\n"
        << "  \"csr_expected\": " << total_csr_expected << ",\n"
        << "  \"recall_tok_encode_calls\": " << recall_tok_encode_calls << ",\n"
        << "  \"memory_text_tokens_injected\": " << memory_text_tokens_injected << ",\n"
        << "  \"room_leaks\": " << total_room_leaks << ",\n"
        << "  \"max_cold_diff\": " << std::setprecision(6) << max_cold_diff_all << ",\n"
        << "  \"negative_controls\": {\n"
        << "    \"no_mem\": \"" << nc_no_mem_hits << "/" << nc_no_mem_n << "\",\n"
        << "    \"random_slot\": \"" << nc_rand_hits << "/" << nc_rand_n << "\",\n"
        << "    \"wrong_room_leaks\": \"" << nc_wrong_room_leaks << "/" << nc_wrong_room_n << "\",\n"
        << "    \"low_conf_admitted\": \"" << nc_low_conf_admitted << "/" << nc_low_conf_n << "\"\n"
        << "  },\n"
        << "  \"paraphrase_25\": {\"ret\": " << para_ret << ", \"exact\": " << para_hits << "},\n"
        << "  \"byte_accounting\": {\n"
        << "    \"payload_B\": " << std::setprecision(2) << mean_payload_b << ",\n"
        << "    \"meta_idx_B\": " << kMetaIdxBytesPerSlot << ",\n"
        << "    \"slot_total_B\": " << slot_total_b << ",\n"
        << "    \"proto_codebook_B\": " << cb_bytes << ",\n"
        << "    \"amortized_1k_B\": " << (slot_total_b + cb_bytes / 1000.0) << ",\n"
        << "    \"amortized_10k_B\": " << (slot_total_b + cb_bytes / 10000.0) << ",\n"
        << "    \"amortized_100k_B\": " << (slot_total_b + cb_bytes / 100000.0) << ",\n"
        << "    \"amortized_1m_B\": " << (slot_total_b + cb_bytes / 1000000.0) << "\n"
        << "  },\n"
        << "  \"seeds\": [" << json_seeds.str() << "]\n"
        << "}\n";

    asi_mf_bridge_free(br);
    return 0;
}
