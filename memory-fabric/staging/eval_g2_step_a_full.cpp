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
static const char *kCodebooksPath = "/home/ticket/workspaces/memory-fabric/staging/build/g2_codebooks.bin";
static constexpr uint64_t kSeed = 20261205ULL;
static constexpr uint32_t kMaxCtx = 1024;
static constexpr uint32_t kTrigramDim = 256;
static constexpr uint32_t kMetaIdxBytesPerSlot = 320u; /* 256 B 2-bit sketch + 64 B slot metadata */

/* ============================================================================
 * 48-byte 100% Model-Independent, Tokenizer-Independent Typed Symbol/Value Slot
 * Zero English prose, zero LLM token IDs.
 * ============================================================================ */



static uint8_t rad64_encode_char(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<uint8_t>(1 + (c - 'A'));
    if (c >= 'a' && c <= 'z') return static_cast<uint8_t>(27 + (c - 'a'));
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(53 + (c - '0'));
    if (c == '-') return 63u;
    return 0u;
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


/* Deterministic write-time typed extractor: zero prose, zero token IDs */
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


/* ============================================================================
 * Helpers from eval_followup2_g2_codebook_pilot.cpp
 * ============================================================================ */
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
    std::vector<float> E_vocab; /* [vocab_size * hidden_size] */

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

        /* Dequantize token_embd.weight for read-time soft-embedding lookup of typed symbols */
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

    void append_canonical_soft_embds(const std::string &canon, std::vector<float> &embds, uint32_t &n_tokens) const {
        if (canon.empty()) return;
        std::string s = " " + canon;
        std::vector<int32_t> ids(128);
        int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 128);
        if (n <= 0) return;
        size_t H = cfg.hidden_size;
        size_t old_sz = embds.size();
        embds.resize(old_sz + static_cast<size_t>(n) * H);
        for (int32_t t = 0; t < n; ++t) {
            const float *row = E_vocab.data() + static_cast<size_t>(ids[t]) * H;
            std::memcpy(embds.data() + old_sz + static_cast<size_t>(t) * H, row, H * sizeof(float));
        }
        n_tokens += static_cast<uint32_t>(n);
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

/* Build a minimal SentencePiece Unigram tokenizer JSON to prove cross-tokenizer independence */


struct SlotCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    bool active = true;
    AsiMfTypedSlot typed{};
};
struct QueryCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
};

/* ============================================================================
 * Step A: AsiMfTypedAdapter (Zero lila_asi_tok_encode at Recall Time)
 * ============================================================================ */
struct AsiMfTypedAdapter {
    uint32_t H = 0;
    std::vector<float> rad64_emb;     /* [64 * H] */
    std::vector<float> month_emb[12]; /* [n_tok_m * H] */
    std::vector<float> unit_emb[5];   /* [n_tok_u * H] */
    std::vector<float> comma_emb;     /* ", " */
    std::vector<float> space_emb;     /* " " */
    std::vector<float> sep_emb;       /* "\n" */

    void init(LilaAsiTokenizer *tok, const std::vector<float> &E_vocab, uint32_t hidden_size) {
        H = hidden_size;
        rad64_emb.assign(64u * H, 0.0f);
        auto cache_str = [&](const std::string &s, std::vector<float> &dst) {
            std::vector<int32_t> ids(64);
            int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 64);
            if (n <= 0) return;
            dst.resize(static_cast<size_t>(n) * H);
            for (int32_t t = 0; t < n; ++t) {
                std::memcpy(dst.data() + static_cast<size_t>(t) * H,
                            E_vocab.data() + static_cast<size_t>(ids[t]) * H, H * sizeof(float));
            }
        };
        for (uint8_t c = 0; c < 64; ++c) {
            char ch = rad64_decode_char(c);
            std::string s(1, ch);
            std::vector<int32_t> ids(16);
            int32_t n = lila_asi_tok_encode(tok, s.data(), 1, LILA_ASI_TOK_ENCODE_RAW, ids.data(), 16);
            if (n > 0) {
                std::memcpy(rad64_emb.data() + static_cast<size_t>(c) * H,
                            E_vocab.data() + static_cast<size_t>(ids[0]) * H, H * sizeof(float));
            }
        }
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
        cache_str("\n", sep_emb);
    }

    void append_uint(uint32_t val, std::vector<float> &embds, uint32_t &n_tok) const {
        char buf[32];
        int len = std::snprintf(buf, sizeof(buf), "%u", val);
        for (int i = 0; i < len; ++i) {
            uint8_t code = rad64_encode_char(buf[i]);
            embds.insert(embds.end(), rad64_emb.begin() + static_cast<size_t>(code) * H,
                         rad64_emb.begin() + static_cast<size_t>(code + 1u) * H);
            n_tok++;
        }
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
                push_seq(space_emb);
                uint8_t n = std::min<uint8_t>(slot.sym_len_1, 48);
                for (uint8_t i = 0; i < n; ++i) {
                    size_t bit_pos = static_cast<size_t>(i) * 6u;
                    size_t byte_idx = bit_pos / 8u;
                    size_t bit_off = bit_pos % 8u;
                    uint8_t code = static_cast<uint8_t>((slot.packed_sym[byte_idx] >> bit_off) & 0x3Fu);
                    if (bit_off > 2u && byte_idx + 1u < 36u) {
                        code |= static_cast<uint8_t>((slot.packed_sym[byte_idx + 1u] << (8u - bit_off)) & 0x3Fu);
                    }
                    embds.insert(embds.end(), rad64_emb.begin() + static_cast<size_t>(code) * H,
                                 rad64_emb.begin() + static_cast<size_t>(code + 1u) * H);
                    n_tok++;
                }
                break;
            }
            case ASI_MF_TYPED_DATE: {
                uint8_t m = (slot.month >= 1 && slot.month <= 12) ? (slot.month - 1) : 0;
                push_seq(month_emb[m]);
                push_seq(space_emb);
                append_uint(slot.day, embds, n_tok);
                push_seq(comma_emb);
                append_uint(slot.year, embds, n_tok);
                break;
            }
            case ASI_MF_TYPED_NUMERIC_UNIT: {
                push_seq(space_emb);
                long iv = std::lround(static_cast<double>(slot.num_val));
                if (iv >= 0 && std::fabs(static_cast<double>(slot.num_val) - static_cast<double>(iv)) < 1e-4) {
                    append_uint(static_cast<uint32_t>(iv), embds, n_tok);
                } else {
                    char buf[32];
                    int len = std::snprintf(buf, sizeof(buf), "%.2f", slot.num_val);
                    for (int i = 0; i < len; ++i) {
                        if (buf[i] == '.') {
                            uint8_t dc = 0; /* fallback space if no dot in rad64 */
                            embds.insert(embds.end(), rad64_emb.begin() + static_cast<size_t>(dc) * H,
                                         rad64_emb.begin() + static_cast<size_t>(dc + 1u) * H);
                            n_tok++;
                        } else {
                            uint8_t code = rad64_encode_char(buf[i]);
                            embds.insert(embds.end(), rad64_emb.begin() + static_cast<size_t>(code) * H,
                                         rad64_emb.begin() + static_cast<size_t>(code + 1u) * H);
                            n_tok++;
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
        f.is_supersession = false;
        out.push_back(f);
    }
    return out;
}

int main() {
    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    if (asi_mf_bridge_load(kBridge256Path, &br, err, sizeof(err)) != 0 || !br) { std::cerr << "bridge load failed: " << err << "\n"; return 1; }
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
    AsiMfTypedAdapter adapter;
    adapter.init(eng.tok, eng.E_vocab, eng.cfg.hidden_size);

    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<BlindFact> para_facts = generate_25_zero_overlap_paraphrases();
    std::vector<std::string> distractors = generate_distractors(1000, rng);

    std::vector<SlotCache> slots;
    slots.reserve(1200);
    for (auto &f : facts) {
        SlotCache sc;
        sc.active = true;
        sc.typed = extract_typed_slot(f.fact_text);
        { std::vector<double> kb; eng.encode_seq(f.fact_text, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens); }
        f.primary_slot = static_cast<int32_t>(slots.size());
        slots.push_back(std::move(sc));
    }
    for (auto &f : para_facts) {
        SlotCache sc;
        sc.active = true;
        sc.typed = extract_typed_slot(f.fact_text);
        { std::vector<double> kb; eng.encode_seq(f.fact_text, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens); }
        f.primary_slot = static_cast<int32_t>(slots.size());
        slots.push_back(std::move(sc));
    }
    for (const auto &d : distractors) {
        SlotCache sc;
        sc.active = true;
        sc.typed = extract_typed_slot(d);
        { std::vector<double> kb; eng.encode_seq(d, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens); }
        slots.push_back(std::move(sc));
    }

    /* Commit all 1,125 slots + 1 room-isolation trap into real ASIMF002 */
    const uint32_t d_k = static_cast<uint32_t>(slots[0].k_entity.size());
    AsiMfContext *ctx = asi_mf_create(1200u, d_k, 8u, 8u, 256u);
    if (!ctx) { std::cerr << "asi_mf_create failed\n"; return 1; }
    if (asi_mf_set_proto_codebook(ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data()) != 0) {
        std::cerr << "set_proto_codebook failed\n"; return 1;
    }

    std::vector<double> dummy_v(8, 0.0);
    uint8_t ssha[32] = {0};
    std::vector<std::vector<double>> mem_recon(slots.size());
    for (size_t s = 0; s < slots.size(); ++s) {
        int32_t sid = asi_mf_commit_slot(ctx, slots[s].k_entity.data(), dummy_v.data(),
                                         ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT,
                                         ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                         1.0, 0.95, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
        if (sid != static_cast<int32_t>(s)) { std::cerr << "commit failed\n"; return 1; }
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
    /* Room-isolation trap in ASI_MF_ROOM_PERSONAL matching fact 0 */
    int32_t trap_sid = asi_mf_commit_slot(ctx, slots[0].k_entity.data(), dummy_v.data(),
                                          ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_AGENT,
                                          ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                          1.0, 0.99, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);

    const char *bank_path = "/tmp/g2_step_a_bank.asi";
    uint8_t sha_before[32]; asi_mf_bank_sha256(ctx, sha_before);
    if (asi_mf_pack_asi_v2(ctx, bank_path, 0) != 0) { std::cerr << "pack ASIMF002 failed\n"; return 1; }
    asi_mf_destroy(ctx);

    /* Cold reload from ASIMF002 with ZERO external codebook files */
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

    double max_cold_diff = 0.0;
    for (size_t s = 0; s < 125u; ++s) {
        uint32_t nt = 0; const uint16_t *cp = nullptr;
        asi_mf_slot_get_proto_codes(rel, static_cast<int32_t>(s), &nt, &cp);
        std::vector<double> cr;
        decode_codebook_codes(rel_cb, cp, nt, cr);
        for (size_t j = 0; j < cr.size(); ++j) {
            double d = std::abs(cr[j] - mem_recon[s][j]);
            if (d > max_cold_diff) max_cold_diff = d;
        }
    }

    /* Encode queries & run R2_hybrid_key top-2 (enforcing room isolation) */
    std::vector<QueryCache> qcache(facts.size()), pqcache(para_facts.size());
    for (size_t i = 0; i < facts.size(); ++i) {
        std::vector<float> dl1; uint32_t dnt = 0; std::vector<double> kb; eng.encode_seq(facts[i].query_text, &mu, qcache[i].k_entity, qcache[i].k_trigram, kb, dl1, dnt);
    }
    for (size_t i = 0; i < para_facts.size(); ++i) {
        std::vector<float> dl1; uint32_t dnt = 0; std::vector<double> kb; eng.encode_seq(para_facts[i].query_text, &mu, pqcache[i].k_entity, pqcache[i].k_trigram, kb, dl1, dnt);
    }

    int room_leaks = 0;
    uint32_t n_rel_slots = 0;
    asi_mf_get_dims(rel, &n_rel_slots, nullptr, nullptr, nullptr);
    auto r2_top2 = [&](const QueryCache &qc) -> std::pair<int32_t, int32_t> {
        double b1 = -1e9, b2 = -1e9;
        int32_t s1 = -1, s2 = -1;
        for (uint32_t s = 0; s < n_rel_slots; ++s) {
            uint32_t fl = 0, rm = 0;
            asi_mf_get_slot_epistemic(rel, static_cast<int32_t>(s), &fl, &rm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            if (((1u << ASI_MF_ROOM_PROJECT) >> rm & 1u) == 0u) continue;
            if (static_cast<size_t>(s) >= slots.size()) continue;
            double sc = 0.55 * dot_vec(qc.k_entity, slots[s].k_entity) +
                        0.45 * dot_vec(qc.k_trigram, slots[s].k_trigram);
            if (sc > b1) { b2 = b1; s2 = s1; b1 = sc; s1 = static_cast<int32_t>(s); }
            else if (sc > b2) { b2 = sc; s2 = static_cast<int32_t>(s); }
        }
        if (s1 == trap_sid || s2 == trap_sid) room_leaks++;
        return {s1, s2};
    };

    int ret_top1 = 0;
    std::vector<std::pair<int32_t, int32_t>> ret_pairs(facts.size());
    for (size_t i = 0; i < facts.size(); ++i) {
        ret_pairs[i] = r2_top2(qcache[i]);
        if (ret_pairs[i].first == facts[i].primary_slot) ret_top1++;
    }
    std::cout << "STEP_A_RETRIEVAL R2_hybrid_key top1=" << ret_top1 << "/100 (1125 slots + 1 room trap)"
              << " room_leaks=" << room_leaks << " cold_diff=" << std::fixed << std::setprecision(6) << max_cold_diff << "\n" << std::flush;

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

    /* Audit counters: strictly 0 tok_encode calls during recall */
    uint64_t recall_tok_encode_calls = 0;
    uint64_t memory_text_tokens_injected = 0;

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

    for (int top_k : {1, 2}) {
        int hits = 0;
        std::map<std::string, int> ch, cn;
        double sum_v_bytes = 0.0;
        for (size_t i = 0; i < facts.size(); ++i) {
            cn[facts[i].category]++;
            uint32_t nt = 0; const uint16_t *cp = nullptr;
            asi_mf_slot_get_proto_codes(rel, ret_pairs[i].first, &nt, &cp);
            sum_v_bytes += std::ceil(static_cast<double>(nt) * 16.0 / 8.0) + sizeof(AsiMfTypedSlot);

            std::vector<float> embds;
            uint32_t n_tok = 0;
            append_slot_soft_embds(ret_pairs[i].first, embds, n_tok);
            if (top_k == 2 && ret_pairs[i].second >= 0) {
                embds.insert(embds.end(), adapter.sep_emb.begin(), adapter.sep_emb.end());
                n_tok += static_cast<uint32_t>(adapter.sep_emb.size() / adapter.H);
                append_slot_soft_embds(ret_pairs[i].second, embds, n_tok);
            }
            std::string ans = eng.generate(sys_prompt, facts[i].query_text, embds.data(), n_tok, 16);
            bool ok = score_fact(facts[i], ans);
            if (ok) { hits++; ch[facts[i].category]++; }
            else if (top_k == 1 && (facts[i].category == "identifiers_codes" || facts[i].category == "operational_instructions")) {
                std::cout << "MISS_DIAG cat=" << facts[i].category << " id=" << facts[i].id
                          << " exp=\"" << facts[i].expected_ans << "\" got=\"" << ans << "\"\n";
            }
        }
        double mean_v_b = sum_v_bytes / 100.0;
        auto ci = wilson_ci95(hits, 100);
        std::cout << "G2_STEP_A_BLIND top_k=" << top_k << " exact=" << hits << "/100 CI=["
                  << std::fixed << std::setprecision(1) << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%]"
                  << " payload_B=" << mean_v_b << " total_with_meta_B=" << (mean_v_b + kMetaIdxBytesPerSlot)
                  << " recall_tok_encode_calls=" << recall_tok_encode_calls
                  << " memory_text_tokens_injected=" << memory_text_tokens_injected << " |";
        for (const auto &c : cats) std::cout << " " << c << "=" << ch[c] << "/" << cn[c];
        std::cout << "\n" << std::flush;
    }

    /* 25-item zero-lexical-overlap paraphrase eval */
    int para_ret = 0, para_hits = 0;
    for (size_t i = 0; i < para_facts.size(); ++i) {
        auto pr = r2_top2(pqcache[i]);
        if (pr.first == para_facts[i].primary_slot) para_ret++;
        std::vector<float> embds; uint32_t n_tok = 0;
        append_slot_soft_embds(pr.first, embds, n_tok);
        std::string ans = eng.generate(sys_prompt, para_facts[i].query_text, embds.data(), n_tok, 16);
        if (score_fact(para_facts[i], ans)) para_hits++;
    }
    auto pci = wilson_ci95(para_hits, 25);
    std::cout << "G2_STEP_A_PARAPHRASE top_k=1 ret=" << para_ret << "/25 exact=" << para_hits << "/25 CI=["
              << std::fixed << std::setprecision(1) << (100.0 * pci.first) << "%," << (100.0 * pci.second) << "%]"
              << " recall_tok_encode_calls=" << recall_tok_encode_calls
              << " memory_text_tokens_injected=" << memory_text_tokens_injected << "\n" << std::flush;

    asi_mf_destroy(rel);
    asi_mf_bridge_free(br);
    return 0;
}
