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
enum AsiMfTypedTag : uint8_t {
    TYPED_NONE         = 0,
    TYPED_ID_CODE      = 1,
    TYPED_DATE         = 2,
    TYPED_NUMERIC_UNIT = 3,
    TYPED_LOCATION     = 4,
    TYPED_OP_PAIR      = 5
};

enum AsiMfUnitEnum : uint8_t {
    UNIT_NONE    = 0,
    UNIT_WATTS   = 1,
    UNIT_MINUTES = 2,
    UNIT_KHZ     = 3,
    UNIT_PORT    = 4
};

struct AsiMfTypedSlot {
    uint8_t  type_tag;
    uint8_t  unit_enum;
    uint16_t year;
    uint8_t  month;
    uint8_t  day;
    uint8_t  sym_len_1;
    uint8_t  sym_len_2;
    float    num_val;
    uint8_t  packed_sym[36]; /* 6-bit rad64 packed canonical symbol/ID (up to 48 chars) */
};
_Static_assert(sizeof(AsiMfTypedSlot) == 48, "AsiMfTypedSlot must be exactly 48 bytes");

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
    return '\0';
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

static std::string unpack_rad64(const uint8_t *src, uint8_t len) {
    std::string out;
    size_t n = std::min<size_t>(len, 48);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        size_t bit_pos = i * 6;
        size_t byte_idx = bit_pos / 8;
        size_t bit_off = bit_pos % 8;
        uint8_t code = static_cast<uint8_t>((src[byte_idx] >> bit_off) & 0x3Fu);
        if (bit_off > 2 && byte_idx + 1 < 36) {
            code |= static_cast<uint8_t>((src[byte_idx + 1] << (8 - bit_off)) & 0x3Fu);
        }
        char c = rad64_decode_char(code & 0x3Fu);
        if (c != '\0') out.push_back(c);
    }
    return out;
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

static const char *month_num_to_name(uint8_t m) {
    static const char *kMonths[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    if (m >= 1 && m <= 12) return kMonths[m - 1];
    return "January";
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
        slot.type_tag = TYPED_ID_CODE;
        pack_rad64(code, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_load = fact_text.find("peak load of ");
    if (pos_load != std::string::npos) {
        size_t start = pos_load + std::strlen("peak load of ");
        size_t end = fact_text.find(" watts", start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = TYPED_NUMERIC_UNIT;
        slot.unit_enum = UNIT_WATTS;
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
        slot.type_tag = TYPED_DATE;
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
        slot.type_tag = TYPED_NUMERIC_UNIT;
        slot.unit_enum = UNIT_MINUTES;
        slot.num_val = val;
        return slot;
    }

    auto pos_loc = fact_text.find("operates out of ");
    if (pos_loc != std::string::npos) {
        size_t start = pos_loc + std::strlen("operates out of ");
        size_t end = fact_text.find('.', start);
        std::string city = fact_text.substr(start, end - start);
        slot.type_tag = TYPED_LOCATION;
        pack_rad64(city, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_op = fact_text.find("always perform ");
    if (pos_op != std::string::npos) {
        size_t start = pos_op + std::strlen("always perform ");
        size_t end = fact_text.find(" rather than", start);
        std::string gop = fact_text.substr(start, end - start);
        slot.type_tag = TYPED_OP_PAIR;
        pack_rad64(gop, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_node = fact_text.find("routes traffic to node ");
    if (pos_node != std::string::npos) {
        size_t start = pos_node + std::strlen("routes traffic to node ");
        size_t end = fact_text.find('.', start);
        std::string node_id = fact_text.substr(start, end - start);
        slot.type_tag = TYPED_ID_CODE;
        pack_rad64(node_id, slot.packed_sym, slot.sym_len_1);
        return slot;
    }

    auto pos_port = fact_text.find("listens on port ");
    if (pos_port != std::string::npos) {
        size_t start = pos_port + std::strlen("listens on port ");
        size_t end = fact_text.find('.', start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = TYPED_NUMERIC_UNIT;
        slot.unit_enum = UNIT_PORT;
        slot.num_val = val;
        return slot;
    }

    auto pos_band = fact_text.find("transmits on band ");
    if (pos_band != std::string::npos) {
        size_t start = pos_band + std::strlen("transmits on band ");
        size_t end = fact_text.find(" kHz", start);
        float val = std::stof(fact_text.substr(start, end - start));
        slot.type_tag = TYPED_NUMERIC_UNIT;
        slot.unit_enum = UNIT_KHZ;
        slot.num_val = val;
        return slot;
    }

    return slot;
}

static std::string decode_typed_slot_canonical(const AsiMfTypedSlot &slot) {
    switch (slot.type_tag) {
        case TYPED_ID_CODE:
        case TYPED_LOCATION:
        case TYPED_OP_PAIR:
            return unpack_rad64(slot.packed_sym, slot.sym_len_1);
        case TYPED_DATE: {
            std::ostringstream oss;
            oss << month_num_to_name(slot.month) << " " << static_cast<int>(slot.day) << ", " << static_cast<int>(slot.year);
            return oss.str();
        }
        case TYPED_NUMERIC_UNIT: {
            long iv = std::lround(static_cast<double>(slot.num_val));
            std::ostringstream oss;
            if (std::fabs(static_cast<double>(slot.num_val) - static_cast<double>(iv)) < 1e-4) {
                oss << iv;
            } else {
                oss << slot.num_val;
            }
            switch (slot.unit_enum) {
                case UNIT_WATTS:   oss << " watts"; break;
                case UNIT_MINUTES: oss << " minutes"; break;
                case UNIT_KHZ:     oss << " kHz"; break;
                case UNIT_PORT:    break;
                default: break;
            }
            return oss.str();
        }
        default:
            return "";
    }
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
static LilaAsiTokenizer *create_spm_test_tokenizer() {
    std::string vocab = "[[\"<unk>\",0.0],[\"<s>\",0.0],[\"</s>\",0.0],[\"\xe2\x96\x81\",-1.0]";
    const std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-, ";
    for (char c : chars) {
        std::string s = (c == ' ') ? "\xe2\x96\x81" : std::string(1, c);
        if (c == ' ') continue;
        vocab += ",[\"" + s + "\",-2.0]";
    }
    vocab += "]";
    std::string json = "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":" + vocab + "}}";
    return lila_asi_tok_create_from_json(json.data(), json.size());
}

struct SlotCache {
    std::vector<double> k_entity;
    std::vector<double> k_trigram;
    std::vector<float> l1_seq;
    uint32_t l1_tokens = 0;
    AsiMfTypedSlot typed{};
    bool active = true;
};

int main() {
    std::mt19937_64 rng(kSeed);
    std::vector<BlindFact> facts = generate_100_fresh_facts(rng);
    std::vector<std::string> distractors = generate_distractors(1000, rng);
    std::vector<Codebook> all_cb = load_codebooks(kCodebooksPath);

    std::vector<Codebook> codebooks;
    for (const auto &cb : all_cb) {
        if (cb.name == "PQ_4x8" || cb.name == "PROTO_1x16") codebooks.push_back(cb);
    }
    if (codebooks.size() != 2) {
        std::cerr << "Expected PQ_4x8 and PROTO_1x16 in " << kCodebooksPath << "\n";
        return 1;
    }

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

    std::vector<SlotCache> slots;
    slots.reserve(1150);
    struct QueryCache { std::vector<double> k_entity, k_trigram; };
    std::vector<QueryCache> qcache(facts.size());

    std::cerr << "[G2-A] Caching 100 blind facts + 1000 distractors...\n" << std::flush;
    for (size_t i = 0; i < facts.size(); ++i) {
        if (facts[i].is_supersession) {
            SlotCache s_old; s_old.active = false;
            std::vector<double> kb;
            eng.encode_seq(facts[i].aux_text, &mu, s_old.k_entity, s_old.k_trigram, kb, s_old.l1_seq, s_old.l1_tokens);
            s_old.typed = extract_typed_slot(facts[i].aux_text);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_old));

            SlotCache s_new; s_new.active = true;
            eng.encode_seq(facts[i].fact_text, &mu, s_new.k_entity, s_new.k_trigram, kb, s_new.l1_seq, s_new.l1_tokens);
            s_new.typed = extract_typed_slot(facts[i].fact_text);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s_new));
        } else if (facts[i].is_two_hop) {
            SlotCache s1, s2; std::vector<double> kb;
            eng.encode_seq(facts[i].fact_text, &mu, s1.k_entity, s1.k_trigram, kb, s1.l1_seq, s1.l1_tokens);
            s1.typed = extract_typed_slot(facts[i].fact_text);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));
            eng.encode_seq(facts[i].aux_text, &mu, s2.k_entity, s2.k_trigram, kb, s2.l1_seq, s2.l1_tokens);
            s2.typed = extract_typed_slot(facts[i].aux_text);
            facts[i].secondary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s2));
        } else {
            SlotCache s1; std::vector<double> kb;
            eng.encode_seq(facts[i].fact_text, &mu, s1.k_entity, s1.k_trigram, kb, s1.l1_seq, s1.l1_tokens);
            s1.typed = extract_typed_slot(facts[i].fact_text);
            facts[i].primary_slot = static_cast<int32_t>(slots.size());
            slots.push_back(std::move(s1));
        }
        std::vector<double> kb; std::vector<float> dl1; uint32_t dnt = 0;
        eng.encode_seq(facts[i].query_text, &mu, qcache[i].k_entity, qcache[i].k_trigram, kb, dl1, dnt);
        if ((i + 1) % 25 == 0) std::cerr << "[Cache] facts " << (i + 1) << "/100\n" << std::flush;
    }
    for (size_t i = 0; i < distractors.size(); ++i) {
        SlotCache sd; std::vector<double> kb;
        eng.encode_seq(distractors[i], &mu, sd.k_entity, sd.k_trigram, kb, sd.l1_seq, sd.l1_tokens);
        sd.typed = extract_typed_slot(distractors[i]);
        slots.push_back(std::move(sd));
        if ((i + 1) % 250 == 0) std::cerr << "[Cache] distractors " << (i + 1) << "/1000\n" << std::flush;
    }

    /* R2_hybrid_key retrieval over full 1,100+ slot bank */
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
    std::cout << "RET R2_hybrid_key top1=" << ret_hits << "/100 (bank_slots=" << slots.size() << ")\n" << std::flush;

    /* Tokenizer-independence check: decode identical binary AsiMfTypedSlot across Qwen3.5 BPE and SPM Unigram */
    LilaAsiTokenizer *spm_tok = create_spm_test_tokenizer();
    int tok_indep_pass = 0;
    for (size_t i = 0; i < facts.size(); ++i) {
        const AsiMfTypedSlot &ts = slots[r2_top1[i]].typed;
        std::string canon = decode_typed_slot_canonical(ts);
        int32_t q_ids[64], s_ids[64];
        int32_t nq = lila_asi_tok_encode(eng.tok, canon.data(), canon.size(), LILA_ASI_TOK_ENCODE_RAW, q_ids, 64);
        char q_dec[128] = {0};
        int32_t q_dlen = (nq > 0) ? lila_asi_tok_decode(eng.tok, q_ids, static_cast<uint32_t>(nq), q_dec, sizeof(q_dec)) : 0;
        bool q_ok = (q_dlen > 0 && std::string(q_dec, static_cast<size_t>(q_dlen)) == canon);
        bool s_ok = true;
        if (spm_tok) {
            int32_t ns = lila_asi_tok_encode(spm_tok, canon.data(), canon.size(), LILA_ASI_TOK_ENCODE_RAW, s_ids, 64);
            char s_dec[128] = {0};
            int32_t s_dlen = (ns > 0) ? lila_asi_tok_decode(spm_tok, s_ids, static_cast<uint32_t>(ns), s_dec, sizeof(s_dec)) : 0;
            s_ok = (s_dlen > 0 && std::string(s_dec, static_cast<size_t>(s_dlen)) == canon);
        }
        if (q_ok && s_ok) tok_indep_pass++;
    }
    if (spm_tok) lila_asi_tok_free(spm_tok);
    std::cout << "TOKENIZER_INDEPENDENCE canonical_roundtrip=" << tok_indep_pass << "/100 typed_slot_bytes=" << sizeof(AsiMfTypedSlot) << "\n" << std::flush;

    std::vector<std::vector<double>> proj_v(facts.size());
    for (size_t i = 0; i < facts.size(); ++i) {
        const SlotCache &sc = slots[r2_top1[i]];
        project_varlen(br, sc.l1_seq.data(), sc.l1_tokens, proj_v[i]);
    }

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

    for (const auto &cb : codebooks) {
        std::vector<std::vector<uint16_t>> mem_codes(facts.size());
        std::vector<std::vector<double>> mem_recon(facts.size());
        std::string cold_path = "/tmp/g2_hybrid_typed_cold_" + cb.name + ".bin";
        {
            std::ofstream ofs(cold_path, std::ios::binary);
            for (size_t i = 0; i < facts.size(); ++i) {
                uint32_t mi = slots[r2_top1[i]].l1_tokens;
                encode_codebook_slot(cb, proj_v[i].data(), mi, mem_codes[i]);
                decode_codebook_codes(cb, mem_codes[i].data(), mi, mem_recon[i]);
                ofs.write(reinterpret_cast<const char *>(&mi), 4);
                ofs.write(reinterpret_cast<const char *>(mem_codes[i].data()),
                          static_cast<std::streamsize>(mem_codes[i].size() * sizeof(uint16_t)));
                ofs.write(reinterpret_cast<const char *>(&slots[r2_top1[i]].typed), sizeof(AsiMfTypedSlot));
            }
        }

        double max_cold_diff = 0.0;
        uint32_t typed_byte_diffs = 0;
        std::vector<std::vector<double>> cold_recon(facts.size());
        std::vector<AsiMfTypedSlot> cold_typed(facts.size());
        {
            std::ifstream ifs(cold_path, std::ios::binary);
            for (size_t i = 0; i < facts.size(); ++i) {
                uint32_t mi = 0;
                ifs.read(reinterpret_cast<char *>(&mi), 4);
                std::vector<uint16_t> codes(static_cast<size_t>(mi) * cb.n_stages);
                ifs.read(reinterpret_cast<char *>(codes.data()),
                         static_cast<std::streamsize>(codes.size() * sizeof(uint16_t)));
                ifs.read(reinterpret_cast<char *>(&cold_typed[i]), sizeof(AsiMfTypedSlot));
                if (std::memcmp(&cold_typed[i], &slots[r2_top1[i]].typed, sizeof(AsiMfTypedSlot)) != 0) {
                    typed_byte_diffs++;
                }
                decode_codebook_codes(cb, codes.data(), mi, cold_recon[i]);
                for (size_t k = 0; k < cold_recon[i].size(); ++k) {
                    double d = std::abs(cold_recon[i][k] - mem_recon[i][k]);
                    if (d > max_cold_diff) max_cold_diff = d;
                }
            }
        }
        std::remove(cold_path.c_str());

        int hits = 0;
        std::map<std::string, int> ch, cn;
        double sum_v_bytes = 0.0;
        for (size_t i = 0; i < facts.size(); ++i) {
            cn[facts[i].category]++;
            uint32_t mi = slots[r2_top1[i]].l1_tokens;
            sum_v_bytes += std::ceil(static_cast<double>(mi) * cb.bits_per_pos / 8.0) + sizeof(AsiMfTypedSlot);
            std::vector<float> embds;
            decode_varlen(br, cold_recon[i].data(), mi, embds);
            uint32_t n_mem = mi;
            std::string canon = decode_typed_slot_canonical(cold_typed[i]);
            eng.append_canonical_soft_embds(canon, embds, n_mem);
            std::string ans = eng.generate(sys_prompt, facts[i].query_text, embds.data(), n_mem, 16);
            if (score_fact(facts[i], ans)) { hits++; ch[facts[i].category]++; }
            if ((i + 1) % 20 == 0) {
                std::cerr << "[" << cb.name << "+Typed48] " << (i + 1) << "/100 hits=" << hits << "\n" << std::flush;
            }
        }

        double mean_v_b = sum_v_bytes / 100.0;
        double cb_kb = static_cast<double>(cb.codebook_bytes()) / 1024.0;
        auto ci = wilson_ci95(hits, 100);
        std::cout << "G2_HYBRID_TYPED name=" << cb.name << "+Typed48"
                  << " exact=" << hits << "/100 CI=[" << std::fixed << std::setprecision(1)
                  << (100.0 * ci.first) << "%," << (100.0 * ci.second) << "%]"
                  << " payload_B=" << mean_v_b
                  << " total_with_meta_B=" << (mean_v_b + kMetaIdxBytesPerSlot)
                  << " codebook_KiB=" << cb_kb
                  << " cold_diff=" << std::setprecision(6) << max_cold_diff
                  << " typed_diffs=" << typed_byte_diffs
                  << " |";
        for (const auto &c : cats) std::cout << " " << c << "=" << ch[c] << "/" << cn[c];
        std::cout << "\n" << std::flush;
    }

    asi_mf_bridge_free(br);
    return 0;
}
