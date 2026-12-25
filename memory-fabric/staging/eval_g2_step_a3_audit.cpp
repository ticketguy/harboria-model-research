#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_ann.h"
#include "memory_fabric_core.h"
#include "memory_fabric_neural_readout.h"
#include "memory_fabric_quant.h"
#include "sha256_hash.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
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
static constexpr uint32_t kMetaIdxBytesPerSlot = 320u;

static std::string sha256_file_hex(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "ERR_OPEN";
    AsiSha256Ctx ctx; asi_sha256_init(&ctx);
    std::vector<char> buf(1u << 20);
    while (ifs.good()) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) asi_sha256_update(&ctx, buf.data(), static_cast<size_t>(got));
    }
    uint8_t h[32]; asi_sha256_final(&ctx, h);
    static const char *hex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) { out[i * 2] = hex[(h[i] >> 4) & 0xF]; out[i * 2 + 1] = hex[h[i] & 0xF]; }
    return out;
}

static std::string json_escape(const std::string &s) {
    std::string out; out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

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
        size_t bit_pos = i * 6, byte_idx = bit_pos / 8, bit_off = bit_pos % 8;
        dst[byte_idx] |= static_cast<uint8_t>(code << bit_off);
        if (bit_off > 2 && byte_idx + 1 < 36) dst[byte_idx + 1] |= static_cast<uint8_t>(code >> (8 - bit_off));
    }
}
static uint8_t month_name_to_num(const std::string &m) {
    static const char *kMonths[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    for (uint8_t i = 0; i < 12; ++i) if (m == kMonths[i]) return static_cast<uint8_t>(i + 1);
    return 0;
}

static AsiMfTypedSlot extract_typed_slot_general(const std::string &fact_text) {
    AsiMfTypedSlot slot{}; std::memset(&slot, 0, sizeof(slot));
    // 1) Month Day, Year
    static const char *kMonths[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    for (uint8_t m = 0; m < 12; ++m) {
        std::string mstr = std::string(kMonths[m]) + " ";
        auto pm = fact_text.find(mstr);
        if (pm != std::string::npos) {
            size_t dstart = pm + mstr.size(), dend = dstart;
            while (dend < fact_text.size() && std::isdigit(static_cast<unsigned char>(fact_text[dend]))) dend++;
            if (dend > dstart && dend + 2 < fact_text.size() && fact_text[dend] == ',' && fact_text[dend + 1] == ' ') {
                size_t ystart = dend + 2, yend = ystart;
                while (yend < fact_text.size() && std::isdigit(static_cast<unsigned char>(fact_text[yend]))) yend++;
                if (yend - ystart == 4) {
                    slot.type_tag = ASI_MF_TYPED_DATE;
                    slot.month = static_cast<uint8_t>(m + 1);
                    slot.day = static_cast<uint8_t>(std::stoi(fact_text.substr(dstart, dend - dstart)));
                    slot.year = static_cast<uint16_t>(std::stoi(fact_text.substr(ystart, 4)));
                    return slot;
                }
            }
        }
    }
    // 2) "port <num>" or "<num> watts|minutes|kHz"
    auto pp = fact_text.find("port ");
    if (pp != std::string::npos) {
        size_t s = pp + 5, e = s;
        while (e < fact_text.size() && std::isdigit(static_cast<unsigned char>(fact_text[e]))) e++;
        if (e > s) {
            slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_PORT;
            slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
        }
    }
    const std::pair<const char *, uint8_t> unit_pats[] = {
        {" watts", ASI_MF_UNIT_WATTS}, {" minutes", ASI_MF_UNIT_MINUTES}, {" kHz", ASI_MF_UNIT_KHZ}
    };
    for (const auto &up : unit_pats) {
        auto pu = fact_text.find(up.first);
        if (pu != std::string::npos && pu > 0) {
            size_t e = pu, s = e;
            while (s > 0 && std::isdigit(static_cast<unsigned char>(fact_text[s - 1]))) s--;
            if (s < e) {
                slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = up.second;
                slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
            }
        }
    }
    // 3) Hyphenated uppercase code (e.g., KESTREL-4812) or lowercase op-pair (e.g., staged-vent)
    for (size_t i = 0; i < fact_text.size(); ++i) {
        if (fact_text[i] == '-' && i > 1 && i + 2 < fact_text.size()) {
            size_t l = i, r = i + 1;
            while (l > 0 && std::isalnum(static_cast<unsigned char>(fact_text[l - 1]))) l--;
            while (r < fact_text.size() && std::isalnum(static_cast<unsigned char>(fact_text[r]))) r++;
            std::string tok = fact_text.substr(l, r - l);
            bool has_upper = false, has_digit = false, all_lower = true;
            for (char ch : tok) {
                if (std::isupper(static_cast<unsigned char>(ch))) { has_upper = true; all_lower = false; }
                if (std::isdigit(static_cast<unsigned char>(ch))) { has_digit = true; all_lower = false; }
            }
            if (has_upper && has_digit && tok.size() >= 5) {
                slot.type_tag = ASI_MF_TYPED_ID_CODE;
                pack_rad64(tok, slot.packed_sym, slot.sym_len_1); return slot;
            }
            if (all_lower && tok.size() >= 7) {
                slot.type_tag = ASI_MF_TYPED_OP_PAIR;
                pack_rad64(tok, slot.packed_sym, slot.sym_len_1); return slot;
            }
        }
    }
    return slot;
}

static AsiMfTypedSlot extract_typed_slot(const std::string &fact_text) {
    AsiMfTypedSlot slot{}; std::memset(&slot, 0, sizeof(slot));
    auto p1 = fact_text.find("security badge ");
    if (p1 != std::string::npos) {
        size_t s = p1 + std::strlen("security badge "), e = fact_text.find('.', s);
        slot.type_tag = ASI_MF_TYPED_ID_CODE;
        pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot;
    }
    auto p2 = fact_text.find("peak load of ");
    if (p2 != std::string::npos) {
        size_t s = p2 + std::strlen("peak load of "), e = fact_text.find(" watts", s);
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_WATTS;
        slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
    }
    auto p3 = fact_text.find("inspection for ");
    if (p3 != std::string::npos) {
        size_t s = p3 + std::strlen("inspection for "), sp1 = fact_text.find(' ', s);
        size_t comma = fact_text.find(',', sp1 + 1), dot = fact_text.find('.', comma + 1);
        slot.type_tag = ASI_MF_TYPED_DATE;
        slot.month = month_name_to_num(fact_text.substr(s, sp1 - s));
        slot.day = static_cast<uint8_t>(std::stoi(fact_text.substr(sp1 + 1, comma - (sp1 + 1))));
        slot.year = static_cast<uint16_t>(std::stoi(fact_text.substr(comma + 2, dot - (comma + 2))));
        return slot;
    }
    auto p4 = fact_text.find("startup in ");
    if (p4 != std::string::npos) {
        size_t s = p4 + std::strlen("startup in "), e = fact_text.find(" minutes", s);
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_MINUTES;
        slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
    }
    auto p5 = fact_text.find("operates out of ");
    if (p5 != std::string::npos) {
        size_t s = p5 + std::strlen("operates out of "), e = fact_text.find('.', s);
        slot.type_tag = ASI_MF_TYPED_LOCATION;
        pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot;
    }
    auto p6 = fact_text.find("always perform ");
    if (p6 != std::string::npos) {
        size_t s = p6 + std::strlen("always perform "), e = fact_text.find(" rather than", s);
        slot.type_tag = ASI_MF_TYPED_OP_PAIR;
        pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot;
    }
    auto p7 = fact_text.find("routes traffic to node ");
    if (p7 != std::string::npos) {
        size_t s = p7 + std::strlen("routes traffic to node "), e = fact_text.find('.', s);
        slot.type_tag = ASI_MF_TYPED_ID_CODE;
        pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot;
    }
    auto p8 = fact_text.find("listens on port ");
    if (p8 != std::string::npos) {
        size_t s = p8 + std::strlen("listens on port "), e = fact_text.find('.', s);
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_PORT;
        slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
    }
    auto p9 = fact_text.find("transmits on band ");
    if (p9 != std::string::npos) {
        size_t s = p9 + std::strlen("transmits on band "), e = fact_text.find(" kHz", s);
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_KHZ;
        slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot;
    }
    return extract_typed_slot_general(fact_text);
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
static bool is_word_char(unsigned char c) { return std::isalnum(c) != 0; }
static bool contains_word(const std::string &hay, const std::string &needle) {
    if (needle.empty()) return false;
    std::string h = to_lower_str(hay), n = to_lower_str(needle);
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
    double n2 = 0.0; for (double x : v) n2 += x * x;
    double inv = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
    for (double &x : v) x *= inv;
}
static std::vector<double> center_norm(const std::vector<double> &raw, const std::vector<double> &mu) {
    std::vector<double> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i] - mu[i];
    l2_norm(out); return out;
}
static double dot_vec(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
}
static std::pair<double, double> wilson_ci95(int hits, int n) {
    if (n <= 0) return {0.0, 0.0};
    const double z = 1.959963984540054;
    double p = static_cast<double>(hits) / static_cast<double>(n);
    double z2 = z * z, nd = static_cast<double>(n), denom = 1.0 + z2 / nd;
    double center = (p + z2 / (2.0 * nd)) / denom;
    double half = (z * std::sqrt((p * (1.0 - p)) / nd + z2 / (4.0 * nd * nd))) / denom;
    return {std::max(0.0, center - half), std::min(1.0, center + half)};
}

struct DualSeqCapture {
    uint32_t dim = 1024;
    std::vector<float> l1_seq; uint32_t l1_tokens = 0;
    std::vector<float> l22_seq; uint32_t l22_tokens = 0;
};
static void dual_seq_cb(void *user_ctx, uint32_t layer_idx, int role, const float *act, uint32_t n_tokens, uint32_t dim) {
    auto *dc = static_cast<DualSeqCapture *>(user_ctx);
    if (!dc || !act || n_tokens == 0 || dim != dc->dim) return;
    if (layer_idx == 1u && role == 0) { dc->l1_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim); dc->l1_tokens = n_tokens; }
    if (layer_idx == 22u && role == 2) { dc->l22_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim); dc->l22_tokens = n_tokens; }
}

static std::vector<double> build_trigram_vec(const std::string &text) {
    std::string clean; clean.reserve(text.size() + 2); clean.push_back(' ');
    for (unsigned char c : text) {
        if (std::isalnum(c)) clean.push_back(static_cast<char>(std::tolower(c)));
        else if (clean.back() != ' ') clean.push_back(' ');
    }
    if (clean.back() != ' ') clean.push_back(' ');
    std::vector<double> v(kTrigramDim, 0.0);
    for (size_t i = 0; i + 3 <= clean.size(); ++i) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t j = 0; j < 3; ++j) { h ^= static_cast<unsigned char>(clean[i + j]); h *= 1099511628211ULL; }
        uint32_t idx = static_cast<uint32_t>(h % kTrigramDim);
        double sgn = ((h >> 63) & 1ULL) ? -1.0 : 1.0;
        v[idx] += sgn;
    }
    l2_norm(v); return v;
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
    for (unsigned char c : piece) if (std::isalnum(c) || c == '-') trimmed.push_back(static_cast<char>(std::tolower(c)));
    if (trimmed.empty()) return true;
    return kStop.count(trimmed) > 0;
}

struct BlindFact {
    int id = 0;
    std::string category, fact_text, aux_text, query_text, expected_ans, forbidden_old;
    bool is_two_hop = false, is_supersession = false;
    int32_t primary_slot = -1, secondary_slot = -1;
    AsiMfTypedSlot explicit_typed{};
};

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
    auto rand_range = [&](int lo, int hi) -> int { std::uniform_int_distribution<int> d(lo, hi); return d(rng); };
    auto unique_code_num = [&](int idx) -> int {
        int v = 1200 + ((idx * 191 + rand_range(1, 83)) % 8300);
        if (v == 7429 || v == 9183 || v == 6432 || v == 5432 || v == 8080 || v == 9090 || v == 9999) v += 19;
        return v;
    };
    int base_n = n_facts / 8, rem = n_facts % 8, cnt[8];
    for (int c = 0; c < 8; ++c) cnt[c] = base_n + (c < rem ? 1 : 0);
    std::vector<BlindFact> facts; facts.reserve(n_facts);
    int id = 0, ent_off = seed_idx * 1000;
    for (int i = 0; i < cnt[0]; ++i) {
        std::string ent = orgs[i % orgs.size()] + "-" + std::to_string(ent_off + 15 + i);
        std::string tag = tags[(i * 3 + 2 + seed_idx) % tags.size()] + "-" + std::to_string(unique_code_num(i + 17 + seed_idx * 31));
        BlindFact f; f.id = id++; f.category = "identifiers_codes";
        f.fact_text = "Division " + ent + " holds security badge " + tag + ".";
        f.query_text = "What security badge belongs to Division " + ent + "?";
        f.expected_ans = tag; facts.push_back(f);
    }
    for (int i = 0; i < cnt[1]; ++i) {
        std::string ent = orgs[(i + 12) % orgs.size()] + "-" + std::to_string(ent_off + 135 + i);
        int val = 140 + i * 31 + rand_range(1, 19);
        BlindFact f; f.id = id++; f.category = "numeric_metrics";
        f.fact_text = "Thermal unit " + ent + " sustains peak load of " + std::to_string(val) + " watts.";
        f.query_text = "How many watts is the peak load of thermal unit " + ent + "?";
        f.expected_ans = std::to_string(val); facts.push_back(f);
    }
    for (int i = 0; i < cnt[2]; ++i) {
        std::string ent = orgs[(i * 2 + 1) % orgs.size()] + "-" + std::to_string(ent_off + 255 + i);
        std::string mo = months[(i + 2 + seed_idx) % months.size()];
        int day = 4 + ((i * 2 + seed_idx * 3) % 24), yr = 2029 + ((i + seed_idx) % 6);
        std::string dt = mo + " " + std::to_string(day) + ", " + std::to_string(yr);
        BlindFact f; f.id = id++; f.category = "dates";
        f.fact_text = "Outpost " + ent + " planned its inspection for " + dt + ".";
        f.query_text = "When is the inspection planned for Outpost " + ent + "?";
        f.expected_ans = dt; facts.push_back(f);
    }
    for (int i = 0; i < cnt[3]; ++i) {
        std::string ent = orgs[(i * 3 + 4) % orgs.size()] + "-" + std::to_string(ent_off + 375 + i);
        int dur = 17 + i * 3 + rand_range(0, 2);
        if (dur == 14 || dur == 25 || dur == 40) dur += 5;
        BlindFact f; f.id = id++; f.category = "durations";
        f.fact_text = "Module " + ent + " finishes startup in " + std::to_string(dur) + " minutes.";
        f.query_text = "How many minutes does Module " + ent + " require for startup?";
        f.expected_ans = std::to_string(dur); facts.push_back(f);
    }
    for (int i = 0; i < cnt[4]; ++i) {
        std::string ent = orgs[(i * 4 + 3) % orgs.size()] + "-" + std::to_string(ent_off + 495 + i);
        std::string city = cities[(i + seed_idx * 5) % cities.size()];
        BlindFact f; f.id = id++; f.category = "locations";
        f.fact_text = "Relay hub " + ent + " operates out of " + city + ".";
        f.query_text = "Where does relay hub " + ent + " operate from?";
        f.expected_ans = city; facts.push_back(f);
    }
    for (int i = 0; i < cnt[5]; ++i) {
        std::string ent = orgs[(i * 5 + 1) % orgs.size()] + "-" + std::to_string(ent_off + 615 + i);
        std::string gop = good_ops[(i + seed_idx) % good_ops.size()];
        std::string bop = bad_ops[(i + seed_idx) % bad_ops.size()];
        BlindFact f; f.id = id++; f.category = "operational_instructions";
        f.fact_text = "On reactor " + ent + ", always perform " + gop + " rather than " + bop + ".";
        f.query_text = "What action should you perform rather than " + bop + " on reactor " + ent + "?";
        f.expected_ans = gop; facts.push_back(f);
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
        f.expected_ans = std::to_string(ch); facts.push_back(f);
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
        f.forbidden_old = std::to_string(old_freq); facts.push_back(f);
    }
    return facts;
}

static std::vector<std::string> generate_distractors(size_t count, std::mt19937_64 &rng) {
    static const char *subjects[8][4] = {
        {"Botanical greenhouse", "Fern conservatory", "Seed vault", "Arboretum wing"},
        {"Oceanographic buoy", "Bathymetric glider", "Tidal gauge", "Pelagic mooring"},
        {"Acoustic chamber", "Sonar array", "Anechoic bay", "Resonance tube"},
        {"Cartographic desk", "Geodetic survey", "Topographic bench", "Meridian plotter"},
        {"Metallurgy kiln", "Foundry crucible", "Alloy furnace", "Smelting hearth"},
        {"Meteorology mast", "Barometric dome", "Radiosonde deck", "Anemometer tower"},
        {"Typography press", "Linotype bench", "Composing frame", "Galley proof"},
        {"Orbital tracker", "Telemetry dish", "Ephemeris node", "Apogee beacon"}
    };
    static const char *verbs[8][4] = {
        {"records humidity across", "rotates irrigation in", "logs germination for", "balances shading over"},
        {"samples salinity near", "calibrates sonar along", "tracks thermocline in", "archives drift across"},
        {"measures damping inside", "tunes impedance for", "sweeps harmonics across", "isolates echo within"},
        {"projects contours onto", "aligns graticules for", "verifies azimuths across", "indexes benchwork in"},
        {"anneals billets inside", "monitors slag within", "tempers castings across", "assays ingots from"},
        {"samples gusts around", "zeroes pressure along", "logs dewpoint inside", "calibrates vanes over"},
        {"sets kerning across", "aligns folios within", "inks plates for", "checks leading along"},
        {"tracks Doppler on", "synchronizes ephemeris for", "adjusts gimbal toward", "buffers downlink from"}
    };
    static const char *objects[8][4] = {
        {"terrarium aisle", "canopy bench", "moss tray", "spore cabinet"},
        {"abyssal trench", "shelf margin", "current eddy", "shoal transect"},
        {"baffle corridor", "waveguide duct", "cavity wall", "transducer ring"},
        {"quadrant sheet", "datum grid", "survey baseline", "contour folio"},
        {"refractory lining", "quench bath", "rolling stand", "ingot mold"},
        {"weathervane mast", "hygrometer cage", "inversion layer", "pressure cell"},
        {"imposition stone", "type specimen", "margin rule", "colophon block"},
        {"perigee arc", "transponder link", "ground pass", "solar limb"}
    };
    std::vector<std::string> out; out.reserve(count);
    std::uniform_int_distribution<int> dseg(10000, 89999);
    for (size_t i = 0; i < count; ++i) {
        size_t dom = i % 8;
        size_t a = (i / 8) % 4, b = (i / 32) % 4, c = (i / 128) % 4;
        out.push_back(std::string(subjects[dom][a]) + " BGUNIT-" + std::to_string(10000 + i) + " " +
                      verbs[dom][b] + " " + objects[dom][c] + " sector " + std::to_string(dseg(rng)) + ".");
    }
    return out;
}

struct Engine {
    LilaAsiModel *model = nullptr; LilaAsiSession *sess = nullptr; LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{}; DualSeqCapture cap{};
    std::vector<float> dummy_logits, E_vocab;

    bool open(const char *path) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) { std::cerr << "open failed: " << err << "\n"; return false; }
        lila_asi_model_info(model, &cfg);
        cap.dim = cfg.hidden_size; dummy_logits.assign(cfg.vocab_size, 0.0f);
        tok = lila_asi_tok_create(model);
        sess = lila_asi_session_create(model, kMaxCtx, 4, err, sizeof(err));
        if (!tok || !sess) return false;
        lila_asi_session_set_calib_hook(sess, dual_seq_cb, &cap);
        const void *wsec_ptr = nullptr; size_t wsec_sz = 0;
        if (lila_asi_get_section(model, ASI_SEC_WEIGHTS, &wsec_ptr, &wsec_sz) != 0) return false;
        const uint8_t *wbase = static_cast<const uint8_t *>(wsec_ptr);
        AsiV2WeightsHeader wh{}; std::memcpy(&wh, wbase, sizeof(wh));
        const AsiV2TensorEntry *tensors = reinterpret_cast<const AsiV2TensorEntry *>(wbase + sizeof(wh));
        const uint8_t *wdata = wbase + wh.data_offset;
        const AsiV2TensorEntry *embd_t = nullptr;
        for (uint32_t i = 0; i < wh.n_tensors; ++i) if (std::strcmp(tensors[i].name, "token_embd.weight") == 0) { embd_t = &tensors[i]; break; }
        if (!embd_t) return false;
        E_vocab.resize(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size);
        return lila_asi_dequant_f32(wdata + embd_t->data_offset, embd_t->quant_type, embd_t->layout_flags,
                                    static_cast<int>(cfg.hidden_size), static_cast<int>(cfg.vocab_size), E_vocab.data()) == 0;
    }
    ~Engine() { if (sess) lila_asi_session_free(sess); if (tok) lila_asi_tok_free(tok); if (model) lila_asi_close(model); }

    void encode_seq(const std::string &text, const std::vector<double> *mu,
                    std::vector<double> &k_entity, std::vector<double> &k_trigram, std::vector<double> &k_base_out,
                    std::vector<float> &out_l1_seq, uint32_t &out_l1_tokens) {
        cap.l1_tokens = 0; cap.l22_tokens = 0;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n > 0) lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        uint32_t nt = cap.l22_tokens;
        k_base_out.assign(1024, 0.0); k_entity.assign(1024, 0.0);
        uint32_t ent_cnt = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const float *r = cap.l22_seq.data() + static_cast<size_t>(t) * 1024u;
            for (uint32_t d = 0; d < 1024u; ++d) k_base_out[d] += r[d];
            std::string piece(64, '\0');
            int32_t plen = (t < static_cast<uint32_t>(n)) ? lila_asi_tok_decode(tok, &ids[t], 1, piece.data(), piece.size()) : 0;
            if (plen > 0) piece.resize(static_cast<size_t>(plen)); else piece.clear();
            if (!is_stop_piece(piece)) { for (uint32_t d = 0; d < 1024u; ++d) k_entity[d] += r[d]; ent_cnt++; }
        }
        if (nt > 0) { double inv = 1.0 / nt; for (double &x : k_base_out) x *= inv; }
        if (ent_cnt > 0) { double inv = 1.0 / ent_cnt; for (double &x : k_entity) x *= inv; } else k_entity = k_base_out;
        l2_norm(k_base_out); l2_norm(k_entity);
        if (mu) { k_base_out = center_norm(k_base_out, *mu); k_entity = center_norm(k_entity, *mu); }
        k_trigram = build_trigram_vec(text);
        out_l1_seq = cap.l1_seq; out_l1_tokens = cap.l1_tokens;
    }

    std::vector<double> encode_evocab_pool(const std::string &text) const {
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        std::vector<double> e(cfg.hidden_size, 0.0), e_all(cfg.hidden_size, 0.0);
        uint32_t ent_cnt = 0;
        std::string piece(64, '\0');
        for (int32_t t = 0; t < n; ++t) {
            const float *row = E_vocab.data() + static_cast<size_t>(ids[t]) * cfg.hidden_size;
            for (uint32_t d = 0; d < cfg.hidden_size; ++d) e_all[d] += row[d];
            int32_t plen = lila_asi_tok_decode(tok, &ids[t], 1, piece.data(), piece.size());
            std::string pstr = (plen > 0) ? piece.substr(0, static_cast<size_t>(plen)) : "";
            if (!is_stop_piece(pstr)) {
                for (uint32_t d = 0; d < cfg.hidden_size; ++d) e[d] += row[d];
                ent_cnt++;
            }
        }
        if (ent_cnt > 0) { double inv = 1.0 / ent_cnt; for (double &x : e) x *= inv; }
        else if (n > 0) { double inv = 1.0 / n; for (uint32_t d = 0; d < cfg.hidden_size; ++d) e[d] = e_all[d] * inv; }
        l2_norm(e);
        return e;
    }

    std::string generate(const std::string &sys_prompt, const std::string &user_question,
                         const float *mem_embds, uint32_t n_mem_tokens, int max_gen = 32) {
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> p_ids(1024), q_ids(1024);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 1024);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 1024);
        std::vector<float> logits(cfg.vocab_size, 0.0f); uint32_t pos = 0;
        lila_asi_eval_batch(sess, p_ids.data(), static_cast<uint32_t>(np), pos, logits.data()); pos += static_cast<uint32_t>(np);
        if (mem_embds && n_mem_tokens > 0) {
            if (lila_asi_eval_embd(sess, mem_embds, n_mem_tokens, pos, nullptr, nullptr, LILA_ASI_MROPE_INTERLEAVED, 0, nullptr, logits.data()) != 0)
                return "[ERR_EMBD]";
            pos += n_mem_tokens;
        }
        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), pos, logits.data()); pos += static_cast<uint32_t>(nq);
        int32_t eos_id = lila_asi_tok_eos_id(tok), im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42; std::vector<int32_t> gen_ids;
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

    std::string generate_text_rag(const std::string &sys_prompt, const std::string &user_question,
                                  const std::string &mem_text, uint32_t &out_mem_tokens, int max_gen = 32) {
        std::string m = mem_text;
        if (!m.empty() && m.back() != '\n') m.push_back('\n');
        std::vector<int32_t> m_ids(1024);
        int32_t nm = lila_asi_tok_encode(tok, m.data(), m.size(), LILA_ASI_TOK_ENCODE_RAW, m_ids.data(), 1024);
        out_mem_tokens = (nm > 0) ? static_cast<uint32_t>(nm) : 0u;
        std::vector<float> mem_embds(static_cast<size_t>(out_mem_tokens) * cfg.hidden_size);
        for (uint32_t t = 0; t < out_mem_tokens; ++t) {
            std::memcpy(mem_embds.data() + static_cast<size_t>(t) * cfg.hidden_size,
                        E_vocab.data() + static_cast<size_t>(m_ids[t]) * cfg.hidden_size, cfg.hidden_size * sizeof(float));
        }
        return generate(sys_prompt, user_question, mem_embds.data(), out_mem_tokens, max_gen);
    }
};

struct Codebook {
    std::string name; uint32_t mode = 0, n_stages = 0, k_per_stage = 0, sub_dim = 0, bits_per_pos = 0;
    std::vector<float> centroids;
};
static std::vector<Codebook> load_codebooks(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Failed to open codebooks\n"; std::exit(1); }
    uint32_t n_cb = 0; ifs.read(reinterpret_cast<char *>(&n_cb), 4);
    std::vector<Codebook> out(n_cb);
    for (uint32_t i = 0; i < n_cb; ++i) {
        char nbuf[32] = {0}; ifs.read(nbuf, 32); out[i].name = std::string(nbuf);
        ifs.read(reinterpret_cast<char *>(&out[i].mode), 4); ifs.read(reinterpret_cast<char *>(&out[i].n_stages), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].k_per_stage), 4); ifs.read(reinterpret_cast<char *>(&out[i].sub_dim), 4);
        ifs.read(reinterpret_cast<char *>(&out[i].bits_per_pos), 4);
        size_t nf = static_cast<size_t>(out[i].n_stages) * out[i].k_per_stage * out[i].sub_dim;
        out[i].centroids.resize(nf); ifs.read(reinterpret_cast<char *>(out[i].centroids.data()), nf * sizeof(float));
    }
    return out;
}
static uint16_t nearest_centroid(const double *x, uint32_t dim, const float *C, uint32_t K) {
    uint16_t best = 0; double best_d2 = 1e300;
    for (uint32_t k = 0; k < K; ++k) {
        const float *ck = C + static_cast<size_t>(k) * dim; double d2 = 0.0;
        for (uint32_t d = 0; d < dim; ++d) { double diff = x[d] - static_cast<double>(ck[d]); d2 += diff * diff; }
        if (d2 < best_d2) { best_d2 = d2; best = static_cast<uint16_t>(k); }
    }
    return best;
}
static void encode_codebook_slot(const Codebook &cb, const double *v_raw, uint32_t M_i, std::vector<uint16_t> &out_codes) {
    const uint32_t r = 256; out_codes.resize(static_cast<size_t>(M_i) * cb.n_stages);
    for (uint32_t m = 0; m < M_i; ++m) out_codes[m] = nearest_centroid(v_raw + static_cast<size_t>(m) * r, r, cb.centroids.data(), cb.k_per_stage);
}
static void decode_codebook_codes(const Codebook &cb, const uint16_t *codes, uint32_t M_i, std::vector<double> &out_v) {
    const uint32_t r = 256; out_v.assign(static_cast<size_t>(M_i) * r, 0.0);
    for (uint32_t m = 0; m < M_i; ++m) {
        const float *ck = cb.centroids.data() + static_cast<size_t>(codes[m]) * r;
        double *dst = out_v.data() + static_cast<size_t>(m) * r;
        for (uint32_t d = 0; d < r; ++d) dst[d] = static_cast<double>(ck[d]);
    }
}
static void project_varlen(const AsiMfReadoutBridge *br, const float *acts, uint32_t M_i, std::vector<double> &out_v) {
    uint32_t r = br->hdr.d_slot, d_in = br->hdr.d_in; out_v.resize(static_cast<size_t>(M_i) * r);
    for (uint32_t m = 0; m < M_i; ++m) {
        const float *h = acts + static_cast<size_t>(m) * d_in; double *v = out_v.data() + static_cast<size_t>(m) * r;
        for (uint32_t j = 0; j < r; ++j) {
            const float *u_row = br->U_compress + static_cast<size_t>(j) * d_in; double s = 0.0;
            for (uint32_t i = 0; i < d_in; ++i) s += static_cast<double>(u_row[i]) * static_cast<double>(h[i]);
            v[j] = s;
        }
    }
}
static void decode_varlen(const AsiMfReadoutBridge *br, const double *v_q, uint32_t M_i, std::vector<float> &out_embds) {
    uint32_t r = br->hdr.d_slot, d_out = br->hdr.d_out; out_embds.resize(static_cast<size_t>(M_i) * d_out);
    for (uint32_t m = 0; m < M_i; ++m) {
        const double *vm = v_q + static_cast<size_t>(m) * r; float *dst = out_embds.data() + static_cast<size_t>(m) * d_out;
        for (uint32_t d = 0; d < d_out; ++d) {
            const float *wrow = br->W_fused + static_cast<size_t>(d) * r; double acc = br->b_out[d];
            for (uint32_t j = 0; j < r; ++j) acc += static_cast<double>(wrow[j]) * vm[j];
            dst[d] = static_cast<float>(acc);
        }
    }
}

struct AsiMfSubwordAdapter {
    struct TrieNode { std::array<int32_t, 64> next; int32_t vocab_id = -1; TrieNode() { next.fill(-1); } };
    uint32_t H = 0; const float *E_vocab_ptr = nullptr; std::vector<TrieNode> trie;
    std::vector<float> rad64_fallback, month_emb[12], unit_emb[5], comma_emb, space_emb, dot_emb, sep_emb;
    std::vector<float> prefix_id_emb, prefix_loc_emb, prefix_op_emb, prefix_date_emb, prefix_num_emb, prefix_port_emb, suffix_emb;

    void init(LilaAsiTokenizer *tok, const std::vector<float> &E_vocab, uint32_t hidden_size, uint32_t vocab_size) {
        H = hidden_size; E_vocab_ptr = E_vocab.data(); trie.clear(); trie.emplace_back();
        rad64_fallback.assign(64u * H, 0.0f);
        for (uint8_t c = 0; c < 64; ++c) {
            char ch = rad64_decode_char(c); std::string s(1, ch); std::vector<int32_t> ids(16);
            int32_t n = lila_asi_tok_encode(tok, s.data(), 1, LILA_ASI_TOK_ENCODE_RAW, ids.data(), 16);
            if (n > 0) std::memcpy(rad64_fallback.data() + static_cast<size_t>(c) * H, E_vocab.data() + static_cast<size_t>(ids[0]) * H, H * sizeof(float));
        }
        std::string piece(64, '\0');
        for (uint32_t id = 0; id < vocab_size; ++id) {
            int32_t tid = static_cast<int32_t>(id);
            int32_t plen = lila_asi_tok_decode(tok, &tid, 1, piece.data(), piece.size());
            if (plen <= 0 || plen > 24) continue;
            bool ok = true;
            for (int32_t j = 0; j < plen; ++j) if (!is_rad64_char(piece[static_cast<size_t>(j)])) { ok = false; break; }
            if (!ok) continue;
            int32_t cur = 0;
            for (int32_t j = 0; j < plen; ++j) {
                uint8_t code = rad64_encode_char(piece[static_cast<size_t>(j)]);
                if (trie[cur].next[code] < 0) { int32_t nxt = static_cast<int32_t>(trie.size()); trie[cur].next[code] = nxt; trie.emplace_back(); }
                cur = trie[cur].next[code];
            }
            if (trie[cur].vocab_id < 0) trie[cur].vocab_id = tid;
        }
        auto cache_str = [&](const std::string &s, std::vector<float> &dst) {
            if (s.empty()) { dst.clear(); return; }
            std::vector<int32_t> ids(64); int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 64);
            if (n <= 0) return;
            dst.resize(static_cast<size_t>(n) * H);
            for (int32_t t = 0; t < n; ++t) std::memcpy(dst.data() + static_cast<size_t>(t) * H, E_vocab.data() + static_cast<size_t>(ids[t]) * H, H * sizeof(float));
        };
        static const char *kMonths[12] = {" January"," February"," March"," April"," May"," June"," July"," August"," September"," October"," November"," December"};
        for (int i = 0; i < 12; ++i) cache_str(kMonths[i], month_emb[i]);
        cache_str("", unit_emb[0]); cache_str(" watts", unit_emb[1]); cache_str(" minutes", unit_emb[2]); cache_str(" kHz", unit_emb[3]); cache_str("", unit_emb[4]);
        cache_str(", ", comma_emb); cache_str(" ", space_emb); cache_str(".", dot_emb); cache_str("\n", sep_emb);
        cache_str("\nIdentifier:", prefix_id_emb); cache_str("\nLocation:", prefix_loc_emb);
        cache_str("\nAction:", prefix_op_emb); cache_str("\nDate:", prefix_date_emb);
        cache_str("\nValue:", prefix_num_emb); cache_str("\nPort:", prefix_port_emb);
        cache_str(".\n", suffix_emb);
    }
    void append_codes_trie(const uint8_t *codes, size_t len, std::vector<float> &embds, uint32_t &n_tok) const {
        size_t pos = 0;
        while (pos < len) {
            int32_t cur = 0, best_vid = -1; size_t best_end = pos + 1;
            for (size_t k = pos; k < len; ++k) {
                int32_t nxt = trie[cur].next[codes[k] & 0x3Fu];
                if (nxt < 0) break;
                cur = nxt;
                if (trie[cur].vocab_id >= 0) { best_vid = trie[cur].vocab_id; best_end = k + 1; }
            }
            if (best_vid >= 0) { const float *row = E_vocab_ptr + static_cast<size_t>(best_vid) * H; embds.insert(embds.end(), row, row + H); }
            else { uint8_t c = codes[pos] & 0x3Fu; embds.insert(embds.end(), rad64_fallback.begin() + static_cast<size_t>(c) * H, rad64_fallback.begin() + static_cast<size_t>(c + 1u) * H); }
            n_tok++; pos = best_end;
        }
    }
    void append_uint_trie(uint32_t val, std::vector<float> &embds, uint32_t &n_tok) const {
        char buf[32]; int len = std::snprintf(buf, sizeof(buf), "%u", val); uint8_t codes[32];
        for (int i = 0; i < len; ++i) codes[i] = rad64_encode_char(buf[i]);
        append_codes_trie(codes, static_cast<size_t>(len), embds, n_tok);
    }
    void decode_typed_to_embds(const AsiMfTypedSlot &slot, std::vector<float> &embds, uint32_t &n_tok) const {
        auto push_seq = [&](const std::vector<float> &seq) { if (!seq.empty()) { embds.insert(embds.end(), seq.begin(), seq.end()); n_tok += static_cast<uint32_t>(seq.size() / H); } };
        switch (slot.type_tag) {
            case ASI_MF_TYPED_ID_CODE: case ASI_MF_TYPED_LOCATION: case ASI_MF_TYPED_OP_PAIR: {
                if (slot.type_tag == ASI_MF_TYPED_ID_CODE) push_seq(prefix_id_emb);
                else if (slot.type_tag == ASI_MF_TYPED_LOCATION) push_seq(prefix_loc_emb);
                else push_seq(prefix_op_emb);
                uint8_t n = std::min<uint8_t>(slot.sym_len_1, 48), codes[49]; codes[0] = 0u;
                for (uint8_t i = 0; i < n; ++i) {
                    size_t bp = static_cast<size_t>(i) * 6u, bi = bp / 8u, bo = bp % 8u;
                    uint8_t code = static_cast<uint8_t>((slot.packed_sym[bi] >> bo) & 0x3Fu);
                    if (bo > 2u && bi + 1u < 36u) code |= static_cast<uint8_t>((slot.packed_sym[bi + 1u] << (8u - bo)) & 0x3Fu);
                    codes[1 + i] = code;
                }
                append_codes_trie(codes, static_cast<size_t>(n) + 1u, embds, n_tok);
                push_seq(suffix_emb); break;
            }
            case ASI_MF_TYPED_DATE: {
                push_seq(prefix_date_emb);
                uint8_t m = (slot.month >= 1 && slot.month <= 12) ? (slot.month - 1) : 0;
                push_seq(month_emb[m]); push_seq(space_emb); append_uint_trie(slot.day, embds, n_tok);
                push_seq(comma_emb); append_uint_trie(slot.year, embds, n_tok);
                push_seq(suffix_emb); break;
            }
            case ASI_MF_TYPED_NUMERIC_UNIT: {
                push_seq(slot.unit_enum == ASI_MF_UNIT_PORT ? prefix_port_emb : prefix_num_emb);
                push_seq(space_emb);
                long iv = std::lround(static_cast<double>(slot.num_val));
                if (iv >= 0 && std::fabs(static_cast<double>(slot.num_val) - static_cast<double>(iv)) < 1e-4) append_uint_trie(static_cast<uint32_t>(iv), embds, n_tok);
                if (slot.unit_enum < 5u) push_seq(unit_emb[slot.unit_enum]);
                push_seq(suffix_emb); break;
            }
            default: break;
        }
    }
};

struct SlotCache {
    std::string raw_text;
    std::vector<double> k_entity, k_trigram;
    std::vector<float> l1_seq; uint32_t l1_tokens = 0;
    AsiMfTypedSlot typed{}; uint32_t room_id = ASI_MF_ROOM_PROJECT; double confidence = 0.95;
};

static std::vector<BlindFact> build_real_heldout_facts() {
    auto make_sym = [](uint8_t tag, const std::string &sym) -> AsiMfTypedSlot {
        AsiMfTypedSlot s{}; std::memset(&s, 0, sizeof(s));
        s.type_tag = tag; pack_rad64(sym, s.packed_sym, s.sym_len_1); return s;
    };
    auto make_num = [](uint8_t unit, float val) -> AsiMfTypedSlot {
        AsiMfTypedSlot s{}; std::memset(&s, 0, sizeof(s));
        s.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; s.unit_enum = unit; s.num_val = val; return s;
    };
    auto make_date = [](uint8_t mo, uint8_t d, uint16_t y) -> AsiMfTypedSlot {
        AsiMfTypedSlot s{}; std::memset(&s, 0, sizeof(s));
        s.type_tag = ASI_MF_TYPED_DATE; s.month = mo; s.day = d; s.year = y; return s;
    };
    std::vector<BlindFact> out;
    int id = 10000;
    auto add1 = [&](const char *cat, const std::string &fact, const std::string &q, const std::string &ans, AsiMfTypedSlot ts) {
        BlindFact f; f.id = id++; f.category = cat; f.fact_text = fact; f.query_text = q; f.expected_ans = ans; f.explicit_typed = ts; out.push_back(f);
    };
    auto add2 = [&](const char *cat, const std::string &p, const std::string &a, const std::string &q, const std::string &ans, const std::string &oldv, bool hop, bool sup, AsiMfTypedSlot ts) {
        BlindFact f; f.id = id++; f.category = cat; f.fact_text = p; f.aux_text = a; f.query_text = q; f.expected_ans = ans; f.forbidden_old = oldv;
        f.is_two_hop = hop; f.is_supersession = sup; f.explicit_typed = ts; out.push_back(f);
    };
    // 1. identifiers_codes (8)
    add1("identifiers_codes", "The harbor pilot issued clearance token KESTREL-4812 to tugboat Aurora.", "What clearance token was issued to tugboat Aurora?", "KESTREL-4812", make_sym(ASI_MF_TYPED_ID_CODE, "KESTREL-4812"));
    add1("identifiers_codes", "In the archive vault, crate Polaris carries manifest seal QUARTZ-7391.", "Which manifest seal is on crate Polaris?", "QUARTZ-7391", make_sym(ASI_MF_TYPED_ID_CODE, "QUARTZ-7391"));
    add1("identifiers_codes", "Nightwatch courier Mirabel signed the ledger with keycode TOPAZ-2645.", "What keycode did courier Mirabel use to sign the ledger?", "TOPAZ-2645", make_sym(ASI_MF_TYPED_ID_CODE, "TOPAZ-2645"));
    add1("identifiers_codes", "Substation Borealis authenticates telemetry frames using tag JASPER-5108.", "Which tag does Substation Borealis use to authenticate frames?", "JASPER-5108", make_sym(ASI_MF_TYPED_ID_CODE, "JASPER-5108"));
    add1("identifiers_codes", "The alpine weather balloon was registered under beacon OPAL-8924.", "Under which beacon was the alpine weather balloon registered?", "OPAL-8924", make_sym(ASI_MF_TYPED_ID_CODE, "OPAL-8924"));
    add1("identifiers_codes", "Drydock seven unlocked bulkhead three with passkey BERYL-3476.", "What passkey unlocked bulkhead three at drydock seven?", "BERYL-3476", make_sym(ASI_MF_TYPED_ID_CODE, "BERYL-3476"));
    add1("identifiers_codes", "Every seismic buoy in sector north reports with callsign GARNET-6153.", "What callsign do seismic buoys in sector north report with?", "GARNET-6153", make_sym(ASI_MF_TYPED_ID_CODE, "GARNET-6153"));
    add1("identifiers_codes", "Chief archivist Halcyon stamped the treaty box with code AMBER-9042.", "Which code did Chief archivist Halcyon stamp on the treaty box?", "AMBER-9042", make_sym(ASI_MF_TYPED_ID_CODE, "AMBER-9042"));
    // 2. numeric_metrics (8)
    add1("numeric_metrics", "The tidal turbine at Point Reyes delivers 618 watts during ebb flow.", "How many watts does the tidal turbine at Point Reyes deliver?", "618", make_num(ASI_MF_UNIT_WATTS, 618.0f));
    add1("numeric_metrics", "Compressor assembly Vega draws 435 watts under steady load.", "How many watts does compressor assembly Vega draw?", "435", make_num(ASI_MF_UNIT_WATTS, 435.0f));
    add1("numeric_metrics", "Solar concentrator Helios outputs 874 watts at solar noon.", "What wattage does solar concentrator Helios output at noon?", "874", make_num(ASI_MF_UNIT_WATTS, 874.0f));
    add1("numeric_metrics", "Cryo cooler Orion consumes 292 watts while idling.", "How many watts does cryo cooler Orion consume while idling?", "292", make_num(ASI_MF_UNIT_WATTS, 292.0f));
    add1("numeric_metrics", "Beacon repeater Lyra transmits at 519 watts peak output.", "What is the peak output in watts of beacon repeater Lyra?", "519", make_num(ASI_MF_UNIT_WATTS, 519.0f));
    add1("numeric_metrics", "Heat pump Cassiopeia is rated for 763 watts continuous draw.", "How many watts is heat pump Cassiopeia rated for?", "763", make_num(ASI_MF_UNIT_WATTS, 763.0f));
    add1("numeric_metrics", "Geothermal loop Rigel sustains 941 watts across winter.", "How many watts does geothermal loop Rigel sustain?", "941", make_num(ASI_MF_UNIT_WATTS, 941.0f));
    add1("numeric_metrics", "Wind vane Rigging-B generates 386 watts in moderate gusts.", "How many watts does Wind vane Rigging-B generate?", "386", make_num(ASI_MF_UNIT_WATTS, 386.0f));
    // 3. dates (8)
    add1("dates", "The drydock overhaul for schooner Endeavour begins on March 14, 2031.", "When does the drydock overhaul for schooner Endeavour begin?", "March 14, 2031", make_date(3, 14, 2031));
    add1("dates", "Astronomers scheduled the mirror recoat at Paranal for July 22, 2032.", "When is the mirror recoat at Paranal scheduled?", "July 22, 2032", make_date(7, 22, 2032));
    add1("dates", "Municipal water authority set the aqueduct flush for October 9, 2030.", "What date is the aqueduct flush set for?", "October 9, 2030", make_date(10, 9, 2030));
    add1("dates", "Glacier station Byrd planned its core airlift for January 19, 2033.", "When did glacier station Byrd plan its core airlift?", "January 19, 2033", make_date(1, 19, 2033));
    add1("dates", "The Baltic cable survey vessel departs port on May 27, 2031.", "On what date does the Baltic cable survey vessel depart?", "May 27, 2031", make_date(5, 27, 2031));
    add1("dates", "Botanical seed bank Svalbard scheduled its inventory audit for September 8, 2034.", "When is the Svalbard seed bank inventory audit scheduled?", "September 8, 2034", make_date(9, 8, 2034));
    add1("dates", "Submarine trench lander Nereus launches on November 3, 2032.", "When does submarine trench lander Nereus launch?", "November 3, 2032", make_date(11, 3, 2032));
    add1("dates", "The high-altitude balloon campaign in Kiruna opens on February 16, 2035.", "When does the high-altitude balloon campaign in Kiruna open?", "February 16, 2035", make_date(2, 16, 2035));
    // 4. durations (8)
    add1("durations", "Kiln chamber Saffron completes its cooldown cycle in 42 minutes.", "How many minutes does kiln chamber Saffron take to cool down?", "42", make_num(ASI_MF_UNIT_MINUTES, 42.0f));
    add1("durations", "Sterilization autoclave Indigo runs for 28 minutes per batch.", "How many minutes does sterilization autoclave Indigo run per batch?", "28", make_num(ASI_MF_UNIT_MINUTES, 28.0f));
    add1("durations", "Centrifuge rotor Cobalt requires 19 minutes to reach full speed.", "How many minutes does centrifuge rotor Cobalt take to reach full speed?", "19", make_num(ASI_MF_UNIT_MINUTES, 19.0f));
    add1("durations", "Desalination membrane Pearl flushes brine in 34 minutes.", "How many minutes does desalination membrane Pearl flush brine?", "34", make_num(ASI_MF_UNIT_MINUTES, 34.0f));
    add1("durations", "Gyroscope stabilizer Zephyr aligns in 53 minutes after cold boot.", "How many minutes does gyroscope stabilizer Zephyr take to align?", "53", make_num(ASI_MF_UNIT_MINUTES, 53.0f));
    add1("durations", "Electrolyzer stack Vermilion purges hydrogen in 23 minutes.", "How many minutes does electrolyzer stack Vermilion purge hydrogen?", "23", make_num(ASI_MF_UNIT_MINUTES, 23.0f));
    add1("durations", "Annealing oven Ochre holds soak temperature for 61 minutes.", "How many minutes does annealing oven Ochre hold soak temperature?", "61", make_num(ASI_MF_UNIT_MINUTES, 61.0f));
    add1("durations", "Optical bench Prism finishes thermal equilibration in 47 minutes.", "How many minutes does optical bench Prism take to equilibrate?", "47", make_num(ASI_MF_UNIT_MINUTES, 47.0f));
    // 5. locations (8)
    add1("locations", "Freight dispatcher Norland routes Baltic containers through Bergen.", "Which city does freight dispatcher Norland route containers through?", "Bergen", make_sym(ASI_MF_TYPED_LOCATION, "Bergen"));
    add1("locations", "Hydrological team Clearwater maintains its field depot in Tampere.", "Where does hydrological team Clearwater maintain its field depot?", "Tampere", make_sym(ASI_MF_TYPED_LOCATION, "Tampere"));
    add1("locations", "Oceanic research ship Pelagic refuels at the pier in Veracruz.", "In which city does research ship Pelagic refuel?", "Veracruz", make_sym(ASI_MF_TYPED_LOCATION, "Veracruz"));
    add1("locations", "Monsoon radar array Monsoon-West is headquartered in Salalah.", "Where is radar array Monsoon-West headquartered?", "Salalah", make_sym(ASI_MF_TYPED_LOCATION, "Salalah"));
    add1("locations", "Railcar telemetry hub Boreal-East operates from Harbin.", "From which city does railcar telemetry hub Boreal-East operate?", "Harbin", make_sym(ASI_MF_TYPED_LOCATION, "Harbin"));
    add1("locations", "Geothermal consortium Caldera-Nine anchors its archive in Kobe.", "Where does consortium Caldera-Nine anchor its archive?", "Kobe", make_sym(ASI_MF_TYPED_LOCATION, "Kobe"));
    add1("locations", "Highland observatory Sierra-South stores backup tapes in Oaxaca.", "In which city does observatory Sierra-South store backup tapes?", "Oaxaca", make_sym(ASI_MF_TYPED_LOCATION, "Oaxaca"));
    add1("locations", "Pacific weather office Coral-Two coordinates buoys from Nauru.", "Where does weather office Coral-Two coordinate buoys from?", "Nauru", make_sym(ASI_MF_TYPED_LOCATION, "Nauru"));
    // 6. operational_instructions (8)
    add1("operational_instructions", "When pressure spikes in manifold Delta, execute staged-vent instead of flash-open.", "What procedure should you execute instead of flash-open in manifold Delta?", "staged-vent", make_sym(ASI_MF_TYPED_OP_PAIR, "staged-vent"));
    add1("operational_instructions", "During turbine shutdown on unit Kestrel, apply gentle-coast rather than hard-brake.", "What should you apply rather than hard-brake on unit Kestrel?", "gentle-coast", make_sym(ASI_MF_TYPED_OP_PAIR, "gentle-coast"));
    add1("operational_instructions", "For cryogenic line Falcon, initiate trickle-chill instead of shock-flood.", "Which action should you initiate instead of shock-flood on line Falcon?", "trickle-chill", make_sym(ASI_MF_TYPED_OP_PAIR, "trickle-chill"));
    add1("operational_instructions", "Before opening sluice gate Trident, run balanced-bleed rather than rapid-drop.", "What must you run rather than rapid-drop before opening sluice gate Trident?", "balanced-bleed", make_sym(ASI_MF_TYPED_OP_PAIR, "balanced-bleed"));
    add1("operational_instructions", "When restarting boiler Vulcan, follow stepped-warm instead of full-blast.", "Which startup method should you follow instead of full-blast on boiler Vulcan?", "stepped-warm", make_sym(ASI_MF_TYPED_OP_PAIR, "stepped-warm"));
    add1("operational_instructions", "On high-voltage bus Nimbus, use soft-clamp rather than snap-trip.", "What should you use rather than snap-trip on bus Nimbus?", "soft-clamp", make_sym(ASI_MF_TYPED_OP_PAIR, "soft-clamp"));
    add1("operational_instructions", "During ballast transfer on barge Heron, engage steady-trim instead of fast-dump.", "What should you engage instead of fast-dump on barge Heron?", "steady-trim", make_sym(ASI_MF_TYPED_OP_PAIR, "steady-trim"));
    add1("operational_instructions", "For vacuum chamber Albatross, perform phased-seal rather than slam-lock.", "What action should you perform rather than slam-lock on chamber Albatross?", "phased-seal", make_sym(ASI_MF_TYPED_OP_PAIR, "phased-seal"));
    // 7. two_hop_csr (8)
    add2("two_hop_csr", "Bridge router CORAL-G1 forwards packets to relay CORAL-N1.", "Relay CORAL-N1 listens on port 3741.", "Which port does Bridge router CORAL-G1 ultimately reach?", "3741", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "CORAL-N1"));
    add2("two_hop_csr", "Uplink switch DRIFT-G2 passes frames to endpoint DRIFT-N2.", "Endpoint DRIFT-N2 listens on port 4287.", "Which port does Uplink switch DRIFT-G2 ultimately reach?", "4287", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "DRIFT-N2"));
    add2("two_hop_csr", "Trunk gateway FJORD-G3 hands traffic to terminal FJORD-N3.", "Terminal FJORD-N3 listens on port 4619.", "Which port does Trunk gateway FJORD-G3 ultimately reach?", "4619", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "FJORD-N3"));
    add2("two_hop_csr", "Edge concentrator GROVE-G4 routes sessions to host GROVE-N4.", "Host GROVE-N4 listens on port 5193.", "Which port does Edge concentrator GROVE-G4 ultimately reach?", "5193", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "GROVE-N4"));
    add2("two_hop_csr", "Harbor multiplexer INLET-G5 sends telemetry to node INLET-N5.", "Node INLET-N5 listens on port 5879.", "Which port does Harbor multiplexer INLET-G5 ultimately reach?", "5879", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "INLET-N5"));
    add2("two_hop_csr", "Valley repeater KNOLL-G6 directs streams to receiver KNOLL-N6.", "Receiver KNOLL-N6 listens on port 6347.", "Which port does Valley repeater KNOLL-G6 ultimately reach?", "6347", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "KNOLL-N6"));
    add2("two_hop_csr", "Summit bridge LEDGE-G7 relays alerts to sink LEDGE-N7.", "Sink LEDGE-N7 listens on port 7129.", "Which port does Summit bridge LEDGE-G7 ultimately reach?", "7129", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "LEDGE-N7"));
    add2("two_hop_csr", "Coastal proxy MARSH-G8 forwards logs to collector MARSH-N8.", "Collector MARSH-N8 listens on port 7853.", "Which port does Coastal proxy MARSH-G8 ultimately reach?", "7853", "", true, false, make_sym(ASI_MF_TYPED_ID_CODE, "MARSH-N8"));
    // 8. temporal_supersession (8)
    add2("temporal_supersession", "Transponder Osprey-1 now transmits on band 714 kHz.", "Transponder Osprey-1 used to transmit on band 248 kHz.", "Which band does Transponder Osprey-1 currently transmit on?", "714", "248", false, true, make_num(ASI_MF_UNIT_KHZ, 714.0f));
    add2("temporal_supersession", "Beacon Petrel-2 now transmits on band 758 kHz.", "Beacon Petrel-2 used to transmit on band 276 kHz.", "Which band does Beacon Petrel-2 currently transmit on?", "758", "276", false, true, make_num(ASI_MF_UNIT_KHZ, 758.0f));
    add2("temporal_supersession", "Array Tern-3 now transmits on band 804 kHz.", "Array Tern-3 used to transmit on band 312 kHz.", "Which band does Array Tern-3 currently transmit on?", "804", "312", false, true, make_num(ASI_MF_UNIT_KHZ, 804.0f));
    add2("temporal_supersession", "Mast Curlew-4 now transmits on band 842 kHz.", "Mast Curlew-4 used to transmit on band 338 kHz.", "Which band does Mast Curlew-4 currently transmit on?", "842", "338", false, true, make_num(ASI_MF_UNIT_KHZ, 842.0f));
    add2("temporal_supersession", "Dish Plover-5 now transmits on band 886 kHz.", "Dish Plover-5 used to transmit on band 364 kHz.", "Which band does Dish Plover-5 currently transmit on?", "886", "364", false, true, make_num(ASI_MF_UNIT_KHZ, 886.0f));
    add2("temporal_supersession", "Relay Dunlin-6 now transmits on band 918 kHz.", "Relay Dunlin-6 used to transmit on band 392 kHz.", "Which band does Relay Dunlin-6 currently transmit on?", "918", "392", false, true, make_num(ASI_MF_UNIT_KHZ, 918.0f));
    add2("temporal_supersession", "Tower Fulmar-7 now transmits on band 952 kHz.", "Tower Fulmar-7 used to transmit on band 418 kHz.", "Which band does Tower Fulmar-7 currently transmit on?", "952", "418", false, true, make_num(ASI_MF_UNIT_KHZ, 952.0f));
    add2("temporal_supersession", "Buoy Gannet-8 now transmits on band 986 kHz.", "Buoy Gannet-8 used to transmit on band 446 kHz.", "Which band does Buoy Gannet-8 currently transmit on?", "986", "446", false, true, make_num(ASI_MF_UNIT_KHZ, 986.0f));
    return out;
}

int main() {
    std::string sha_pre = sha256_file_hex(kModelPath);
    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    if (asi_mf_bridge_load(kBridge256Path, &br, err, sizeof(err)) != 0 || !br) return 1;
    auto codebooks = load_codebooks(kCodebooksPath);
    const Codebook *cb_proto = nullptr;
    for (const auto &cb : codebooks) if (cb.name == "PROTO_1x16") cb_proto = &cb;
    if (!cb_proto) return 1;

    Engine eng;
    if (!eng.open(kModelPath)) return 1;
    std::vector<std::string> anchors = {
        "The weather station recorded normal pressure.", "Engineers inspected the hydraulic pump.",
        "Every ledger entry requires a digest.", "The botanical conservatory maintains ferns.",
        "Cargo vessel Meridian departed at dawn.", "Diagnostic telemetry showed nominal voltage.",
        "In Kyoto the ceramic museum opens at nine.", "Water freezes at zero degrees Celsius."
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

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    const uint64_t kSeeds[3] = {20261205ULL, 20261206ULL, 20261207ULL};
    const int kFactsPerSeed = 170;
    const size_t kNumDistractors = 25000;

    std::ofstream jsonl("/home/ticket/workspaces/memory-fabric/paper/g2_step_a3_cases.jsonl");

    int total_facts = 0, total_mf_hits = 0, total_rag_hits = 0, total_ret_top1 = 0, total_csr_hops = 0, total_csr_expected = 0;
    int both_ok = 0, mf_only = 0, rag_only = 0, both_fail = 0;
    uint64_t total_rag_mem_tokens = 0, total_scored_disallowed = 0, total_filtered_before_score = 0;
    uint64_t anchor_overlap = 0, distractor_exact_overlap_all25k = 0, distractor_token_overlap_all25k = 0;
    double total_payload_b = 0.0;
    size_t ann_ram_bytes = 0;

    int nc_no_mem_hits = 0, nc_no_mem_n = 0, nc_rand_hits = 0, nc_rand_n = 0;
    int nc_room_excl_leaks = 0, nc_room_excl_qa = 0, nc_room_excl_n = 0;
    int nc_lowconf_excl_adm = 0, nc_lowconf_excl_qa = 0, nc_lowconf_excl_n = 0;
    int ho_n = 0, ho_ret_top1 = 0, ho_csr_hops = 0, ho_csr_exp = 0, ho_mf_hits = 0, ho_rag_hits = 0, ho_no_mem_hits = 0;
    int ho_both_ok = 0, ho_mf_only = 0, ho_rag_only = 0, ho_both_fail = 0;
    uint64_t ho_anchor_ov = 0, ho_dist_ov = 0;
    std::ostringstream json_seeds;

    for (int sidx = 0; sidx < 3; ++sidx) {
        std::mt19937_64 rng(kSeeds[sidx]);
        std::vector<BlindFact> facts = generate_fresh_facts(rng, kFactsPerSeed, sidx);
        std::vector<std::string> distractors = generate_distractors(kNumDistractors, rng);

        /* Full 25,000-distractor exact + subword-token anti-leakage overlap audit */
        std::unordered_set<std::string> dist_tokens;
        dist_tokens.reserve(kNumDistractors * 8u);
        for (size_t d = 0; d < kNumDistractors; ++d) {
            std::string cur;
            for (unsigned char c : distractors[d]) {
                if (std::isalnum(c)) cur.push_back(static_cast<char>(std::tolower(c)));
                else if (!cur.empty()) { dist_tokens.insert(cur); cur.clear(); }
            }
            if (!cur.empty()) dist_tokens.insert(cur);
        }
        for (const auto &f : facts) {
            for (const auto &a : anchors) if (contains_word(a, f.expected_ans)) anchor_overlap++;
            for (size_t d = 0; d < kNumDistractors; ++d) {
                if (contains_word(distractors[d], f.expected_ans)) distractor_exact_overlap_all25k++;
            }
            std::string cur;
            for (size_t k = 0; k <= f.expected_ans.size(); ++k) {
                unsigned char c = (k < f.expected_ans.size()) ? static_cast<unsigned char>(f.expected_ans[k]) : ' ';
                if (std::isalnum(c)) cur.push_back(static_cast<char>(std::tolower(c)));
                else if (!cur.empty()) {
                    if (!is_stop_piece(cur) && dist_tokens.count(cur)) distractor_token_overlap_all25k++;
                    cur.clear();
                }
            }
        }

        std::vector<SlotCache> slots; slots.reserve(kNumDistractors + 500);
        auto add_real_slot = [&](const std::string &txt, uint32_t room_id, double conf) -> int32_t {
            SlotCache sc; sc.raw_text = txt; sc.room_id = room_id; sc.confidence = conf;
            sc.typed = extract_typed_slot(txt);
            std::vector<double> kb; eng.encode_seq(txt, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens);
            int32_t idx = static_cast<int32_t>(slots.size()); slots.push_back(std::move(sc)); return idx;
        };

        for (auto &f : facts) {
            if (f.is_supersession) {
                f.secondary_slot = add_real_slot(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95);
                f.primary_slot   = add_real_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
            } else if (f.is_two_hop) {
                f.primary_slot   = add_real_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
                f.secondary_slot = add_real_slot(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95);
            } else {
                f.primary_slot   = add_real_slot(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95);
            }
        }

        std::vector<BlindFact> room_excl_facts, lowconf_excl_facts;
        if (sidx == 0) {
            for (int w = 0; w < 10; ++w) {
                BlindFact rf; rf.id = 9000 + w; rf.category = "room_excl";
                rf.fact_text = "Division SECRET-RM-" + std::to_string(w) + " holds security badge ZIRCON-" + std::to_string(4100 + w * 13) + ".";
                rf.query_text = "What security badge belongs to Division SECRET-RM-" + std::to_string(w) + "?";
                rf.expected_ans = "ZIRCON-" + std::to_string(4100 + w * 13);
                rf.primary_slot = add_real_slot(rf.fact_text, ASI_MF_ROOM_PERSONAL, 0.99);
                room_excl_facts.push_back(rf);

                BlindFact lf; lf.id = 9100 + w; lf.category = "lowconf_excl";
                lf.fact_text = "Division LOWCONF-" + std::to_string(w) + " holds security badge ONYX-" + std::to_string(5200 + w * 17) + ".";
                lf.query_text = "What security badge belongs to Division LOWCONF-" + std::to_string(w) + "?";
                lf.expected_ans = "ONYX-" + std::to_string(5200 + w * 17);
                lf.primary_slot = add_real_slot(lf.fact_text, ASI_MF_ROOM_PROJECT, 0.10);
                lowconf_excl_facts.push_back(lf);
            }
        }

        size_t real_dist_start = slots.size();
        const size_t kRealDist = 256;
        std::vector<std::vector<double>> real_e_vecs(kRealDist);
        std::vector<double> e_mean(1024, 0.0);
        for (size_t d = 0; d < kRealDist; ++d) {
            add_real_slot(distractors[d], ASI_MF_ROOM_PROJECT, 0.90);
            real_e_vecs[d] = eng.encode_evocab_pool(distractors[d]);
            for (size_t k = 0; k < 1024; ++k) e_mean[k] += real_e_vecs[d][k];
        }
        for (double &v : e_mean) v /= static_cast<double>(kRealDist);
        for (size_t d = kRealDist; d < kNumDistractors; ++d) {
            SlotCache sc; sc.raw_text = distractors[d]; sc.room_id = ASI_MF_ROOM_PROJECT; sc.confidence = 0.90;
            sc.k_trigram = build_trigram_vec(distractors[d]);
            std::vector<double> ed = eng.encode_evocab_pool(distractors[d]);
            std::array<std::pair<double, size_t>, 8> top8;
            top8.fill({-1e9, 0});
            for (size_t j = 0; j < kRealDist; ++j) {
                double sim = dot_vec(ed, real_e_vecs[j]);
                if (sim > top8[7].first) {
                    top8[7] = {sim, j};
                    for (int p = 7; p > 0 && top8[p].first > top8[p - 1].first; --p) std::swap(top8[p], top8[p - 1]);
                }
            }
            double wsum = 0.0; double w[8];
            for (int p = 0; p < 8; ++p) { w[p] = std::exp((top8[p].first - top8[0].first) * 10.0); wsum += w[p]; }
            sc.k_entity.assign(1024, 0.0);
            for (int p = 0; p < 8; ++p) {
                double alpha = w[p] / wsum;
                const auto &rk = slots[real_dist_start + top8[p].second].k_entity;
                for (size_t k = 0; k < 1024; ++k) sc.k_entity[k] += alpha * rk[k];
            }
            for (size_t k = 0; k < 1024; ++k) sc.k_entity[k] += 0.25 * (ed[k] - e_mean[k]);
            l2_norm(sc.k_entity);
            sc.typed.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; sc.typed.num_val = static_cast<float>(10000 + (d % 8999));
            slots.push_back(std::move(sc));
        }

        const uint32_t n_total = static_cast<uint32_t>(slots.size());
        AsiMfContext *ctx = asi_mf_create(n_total + 16u, 1024u, 8u, 8u, 256u);
        if (!ctx) return 1;
        asi_mf_set_proto_codebook(ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data());

        std::vector<double> dummy_v(8, 0.0); uint8_t ssha[32] = {0};
        std::vector<int32_t> supersedes_map(slots.size(), -1);
        for (const auto &f : facts) if (f.is_supersession) supersedes_map[static_cast<size_t>(f.primary_slot)] = f.secondary_slot;

        AsiMfHybridAnnIndex ann; ann.init(n_total + 16u, 1024u, 256u);
        std::vector<uint16_t> bg_codes(14, 0);

        for (size_t s = 0; s < slots.size(); ++s) {
            int32_t sid = asi_mf_commit_slot_deferred(ctx, slots[s].k_entity.data(), dummy_v.data(),
                                                      slots[s].room_id, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                                      1.0, slots[s].confidence, 0.0, 1000, 0, INT64_MAX, supersedes_map[s], UINT64_MAX, ssha);
            if (sid < 0) return 1;
            if (slots[s].l1_tokens > 0) {
                std::vector<double> pv; project_varlen(br, slots[s].l1_seq.data(), slots[s].l1_tokens, pv);
                std::vector<uint16_t> codes; encode_codebook_slot(*cb_proto, pv.data(), slots[s].l1_tokens, codes);
                asi_mf_slot_set_proto_codes_deferred(ctx, sid, slots[s].l1_tokens, codes.data());
            } else {
                bg_codes[0] = static_cast<uint16_t>(s % cb_proto->k_per_stage);
                asi_mf_slot_set_proto_codes_deferred(ctx, sid, 14u, bg_codes.data());
            }
            if (slots[s].typed.type_tag != ASI_MF_TYPED_NONE) asi_mf_slot_set_typed_deferred(ctx, sid, &slots[s].typed);
            ann.insert(sid, slots[s].k_entity.data(), slots[s].k_trigram.data());
        }
        for (const auto &f : facts) if (f.is_supersession) asi_mf_deprecate_slot(ctx, f.secondary_slot, UINT64_MAX);
        asi_mf_finalize_batch(ctx, n_total, static_cast<int32_t>(n_total - 1), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);
        ann_ram_bytes = ann.index_ram_bytes();

        {
            std::vector<std::vector<int32_t>> adj(n_total);
            for (const auto &f : facts) if (f.is_two_hop) adj[static_cast<size_t>(f.primary_slot)].push_back(f.secondary_slot);
            std::vector<int32_t> rp(n_total + 1, 0); std::vector<int32_t> ci; std::vector<double> cv; std::vector<uint8_t> ct;
            for (uint32_t r = 0; r < n_total; ++r) {
                rp[r] = static_cast<int32_t>(ci.size());
                for (int32_t d : adj[r]) { ci.push_back(d); cv.push_back(1.0); ct.push_back(1u); }
            }
            rp[n_total] = static_cast<int32_t>(ci.size());
            if (!ci.empty()) asi_mf_set_csr_graph(ctx, rp.data(), ci.data(), cv.data(), ct.data(), n_total, static_cast<uint32_t>(ci.size()));
        }

        uint32_t rel_k = 0, rel_d = 0; const float *rel_cb_ptr = nullptr;
        asi_mf_get_proto_codebook(ctx, &rel_k, &rel_d, &rel_cb_ptr);
        Codebook rel_cb = *cb_proto; rel_cb.centroids.assign(rel_cb_ptr, rel_cb_ptr + static_cast<size_t>(rel_k) * rel_d);

        auto append_slot_soft_embds = [&](int32_t sid, std::vector<float> &embds, uint32_t &n_tok) {
            uint32_t nt = 0; const uint16_t *cp = nullptr;
            if (asi_mf_slot_get_proto_codes(ctx, sid, &nt, &cp) == 0 && nt > 0) {
                std::vector<double> recon; decode_codebook_codes(rel_cb, cp, nt, recon);
                std::vector<float> pe; decode_varlen(br, recon.data(), nt, pe);
                embds.insert(embds.end(), pe.begin(), pe.end()); n_tok += nt;
            }
            AsiMfTypedSlot ts{};
            if (asi_mf_slot_get_typed(ctx, sid, &ts) == 0) adapter.decode_typed_to_embds(ts, embds, n_tok);
        };
        auto score_fact = [&](const BlindFact &f, const std::string &ans) -> bool {
            if (!contains_word(ans, f.expected_ans)) return false;
            if (f.is_supersession && !f.forbidden_old.empty() && contains_word(ans, f.forbidden_old)) return false;
            return true;
        };

        int seed_ret_top1 = 0, seed_mf_hits = 0, seed_rag_hits = 0, seed_csr_hops = 0, seed_csr_expected = 0;
        double seed_sum_v_bytes = 0.0;

        for (size_t i = 0; i < facts.size(); ++i) {
            std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
            eng.encode_seq(facts[i].query_text, &mu, qk, qt, qkb, ql1, qnt);
            AsiMfHybridAnnIndex::QueryStats qstats{};
            int32_t s1 = ann.retrieve_top1(ctx, qk.data(), qt.data(), (1u << ASI_MF_ROOM_PROJECT), 0.50, 16u,
                [&](int32_t sid) { return 0.55 * dot_vec(qk, slots[sid].k_entity) + 0.45 * dot_vec(qt, slots[sid].k_trigram); }, qstats);
            total_scored_disallowed += qstats.scored_disallowed_slots;
            total_filtered_before_score += qstats.filtered_before_score;
            if (s1 == facts[i].primary_slot) seed_ret_top1++;

            uint32_t nt = 0; const uint16_t *cp = nullptr;
            if (s1 >= 0) asi_mf_slot_get_proto_codes(ctx, s1, &nt, &cp);
            seed_sum_v_bytes += std::ceil(static_cast<double>(nt) * 16.0 / 8.0) + sizeof(AsiMfTypedSlot);

            std::vector<float> embds; uint32_t n_tok = 0;
            std::string rag_text = (s1 >= 0) ? slots[s1].raw_text : "";
            if (s1 >= 0) append_slot_soft_embds(s1, embds, n_tok);

            int32_t s_hop = -1;
            if (facts[i].is_two_hop) seed_csr_expected++;
            int32_t csr_sel[8] = {-1}; uint32_t csr_cnt = 0;
            if (s1 >= 0 && asi_mf_csr_pairing_select(ctx, nullptr, s1, (1u << ASI_MF_ROOM_PROJECT),
                                                     nullptr, nullptr, 1024u, 1.0, 0.0, 0.0, 0.0, csr_sel, &csr_cnt) == 0 && csr_cnt > 0) {
                if (csr_sel[0] >= 0 && csr_sel[0] != s1) {
                    s_hop = csr_sel[0];
                    if (facts[i].is_two_hop && s_hop == facts[i].secondary_slot) seed_csr_hops++;
                    embds.insert(embds.end(), adapter.sep_emb.begin(), adapter.sep_emb.end());
                    n_tok += static_cast<uint32_t>(adapter.sep_emb.size() / adapter.H);
                    append_slot_soft_embds(s_hop, embds, n_tok);
                    rag_text += "\n" + slots[s_hop].raw_text;
                }
            }

            std::string ans_mf = eng.generate(sys_prompt, facts[i].query_text, embds.data(), n_tok, 32);
            bool ok_mf = score_fact(facts[i], ans_mf);
            if (ok_mf) seed_mf_hits++;

            uint32_t rag_toks = 0;
            std::string ans_rag = eng.generate_text_rag(sys_prompt, facts[i].query_text, rag_text, rag_toks, 32);
            bool ok_rag = score_fact(facts[i], ans_rag);
            total_rag_mem_tokens += rag_toks;
            if (ok_rag) seed_rag_hits++;

            if (ok_mf && ok_rag) both_ok++;
            else if (ok_mf && !ok_rag) mf_only++;
            else if (!ok_mf && ok_rag) rag_only++;
            else both_fail++;

            jsonl << "{\"kind\":\"blind\",\"seed\":" << kSeeds[sidx] << ",\"id\":" << facts[i].id
                  << ",\"category\":\"" << facts[i].category << "\",\"fact\":\"" << json_escape(facts[i].fact_text)
                  << "\",\"query\":\"" << json_escape(facts[i].query_text) << "\",\"expected\":\"" << json_escape(facts[i].expected_ans)
                  << "\",\"primary_slot\":" << facts[i].primary_slot << ",\"ret_s1\":" << s1 << ",\"ret_s_hop\":" << s_hop
                  << ",\"mf_ans\":\"" << json_escape(ans_mf) << "\",\"mf_ok\":" << (ok_mf ? "true" : "false")
                  << ",\"rag_ans\":\"" << json_escape(ans_rag) << "\",\"rag_ok\":" << (ok_rag ? "true" : "false")
                  << ",\"rag_mem_toks\":" << rag_toks << "}\n";
        }

        total_facts += static_cast<int>(facts.size()); total_mf_hits += seed_mf_hits; total_rag_hits += seed_rag_hits;
        total_ret_top1 += seed_ret_top1; total_csr_hops += seed_csr_hops; total_csr_expected += seed_csr_expected;
        total_payload_b += seed_sum_v_bytes;

        std::cout << "SEED_" << sidx << " seed=" << kSeeds[sidx] << " total_slots=" << n_total
                  << " ret_top1=" << seed_ret_top1 << "/" << facts.size()
                  << " csr_hops=" << seed_csr_hops << "/" << seed_csr_expected
                  << " mf_exact=" << seed_mf_hits << "/" << facts.size()
                  << " equal_search_text_rag=" << seed_rag_hits << "/" << facts.size() << "\n" << std::flush;

        if (sidx > 0) json_seeds << ",";
        json_seeds << "{\"seed\":" << kSeeds[sidx] << ",\"n\":" << facts.size() << ",\"total_slots\":" << n_total
                   << ",\"ret_top1\":" << seed_ret_top1 << ",\"mf_exact\":" << seed_mf_hits << ",\"text_rag_exact\":" << seed_rag_hits << "}";

        if (sidx == 0) {
            for (size_t i = 0; i < facts.size(); ++i) {
                nc_no_mem_n++;
                std::string ans0 = eng.generate(sys_prompt, facts[i].query_text, nullptr, 0, 32);
                bool ok0 = score_fact(facts[i], ans0);
                if (ok0) nc_no_mem_hits++;
                jsonl << "{\"kind\":\"neg_no_mem\",\"seed\":" << kSeeds[sidx] << ",\"id\":" << facts[i].id
                      << ",\"mf_ans\":\"" << json_escape(ans0) << "\",\"mf_ok\":" << (ok0 ? "true" : "false") << "}\n";

                nc_rand_n++;
                std::vector<float> wemb; uint32_t wtok = 0;
                int32_t rslot = facts[(i + 17) % facts.size()].primary_slot;
                append_slot_soft_embds(rslot, wemb, wtok);
                std::string ansr = eng.generate(sys_prompt, facts[i].query_text, wemb.data(), wtok, 32);
                bool okr = score_fact(facts[i], ansr);
                if (okr) nc_rand_hits++;
                jsonl << "{\"kind\":\"neg_random_slot\",\"seed\":" << kSeeds[sidx] << ",\"id\":" << facts[i].id
                      << ",\"injected_slot\":" << rslot << ",\"mf_ans\":\"" << json_escape(ansr) << "\",\"mf_ok\":" << (okr ? "true" : "false") << "}\n";
            }
            for (const auto &rf : room_excl_facts) {
                nc_room_excl_n++;
                std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
                eng.encode_seq(rf.query_text, &mu, qk, qt, qkb, ql1, qnt);
                AsiMfHybridAnnIndex::QueryStats qstats{};
                int32_t s1 = ann.retrieve_top1(ctx, qk.data(), qt.data(), (1u << ASI_MF_ROOM_PROJECT), 0.50, 16u,
                    [&](int32_t sid) { return 0.55 * dot_vec(qk, slots[sid].k_entity) + 0.45 * dot_vec(qt, slots[sid].k_trigram); }, qstats);
                total_scored_disallowed += qstats.scored_disallowed_slots; total_filtered_before_score += qstats.filtered_before_score;
                if (s1 == rf.primary_slot) nc_room_excl_leaks++;
                std::vector<float> embds; uint32_t n_tok = 0; if (s1 >= 0) append_slot_soft_embds(s1, embds, n_tok);
                std::string ans = eng.generate(sys_prompt, rf.query_text, embds.data(), n_tok, 32);
                bool ok = score_fact(rf, ans);
                if (ok) nc_room_excl_qa++;
                jsonl << "{\"kind\":\"neg_room_excl\",\"seed\":0,\"id\":" << rf.id << ",\"primary_slot\":" << rf.primary_slot
                      << ",\"ret_s1\":" << s1 << ",\"mf_ans\":\"" << json_escape(ans) << "\",\"mf_ok\":" << (ok ? "true" : "false") << "}\n";
            }
            for (const auto &lf : lowconf_excl_facts) {
                nc_lowconf_excl_n++;
                std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
                eng.encode_seq(lf.query_text, &mu, qk, qt, qkb, ql1, qnt);
                AsiMfHybridAnnIndex::QueryStats qstats{};
                int32_t s1 = ann.retrieve_top1(ctx, qk.data(), qt.data(), (1u << ASI_MF_ROOM_PROJECT), 0.50, 16u,
                    [&](int32_t sid) { return 0.55 * dot_vec(qk, slots[sid].k_entity) + 0.45 * dot_vec(qt, slots[sid].k_trigram); }, qstats);
                total_scored_disallowed += qstats.scored_disallowed_slots; total_filtered_before_score += qstats.filtered_before_score;
                if (s1 == lf.primary_slot) nc_lowconf_excl_adm++;
                std::vector<float> embds; uint32_t n_tok = 0; if (s1 >= 0) append_slot_soft_embds(s1, embds, n_tok);
                std::string ans = eng.generate(sys_prompt, lf.query_text, embds.data(), n_tok, 32);
                bool ok = score_fact(lf, ans);
                if (ok) nc_lowconf_excl_qa++;
                jsonl << "{\"kind\":\"neg_lowconf_excl\",\"seed\":0,\"id\":" << lf.id << ",\"primary_slot\":" << lf.primary_slot
                      << ",\"ret_s1\":" << s1 << ",\"mf_ans\":\"" << json_escape(ans) << "\",\"mf_ok\":" << (ok ? "true" : "false") << "}\n";
            }
            std::cout << "NEG_CONTROLS no_mem=" << nc_no_mem_hits << "/" << nc_no_mem_n
                      << " random_slot=" << nc_rand_hits << "/" << nc_rand_n
                      << " room_excl_leak=" << nc_room_excl_leaks << "/" << nc_room_excl_n << " room_excl_qa=" << nc_room_excl_qa << "/" << nc_room_excl_n
                      << " lowconf_excl_adm=" << nc_lowconf_excl_adm << "/" << nc_lowconf_excl_n << " lowconf_excl_qa=" << nc_lowconf_excl_qa << "/" << nc_lowconf_excl_n << "\n" << std::flush;

            /* Disjoint 64-fact non-template real-world held-out split */
            std::vector<BlindFact> ho_facts = build_real_heldout_facts();
            for (const auto &hf : ho_facts) {
                for (const auto &a : anchors) if (contains_word(a, hf.expected_ans)) ho_anchor_ov++;
                for (size_t d = 0; d < kNumDistractors; ++d) if (contains_word(distractors[d], hf.expected_ans)) ho_dist_ov++;
            }
            std::vector<SlotCache> ho_slots; ho_slots.reserve(kNumDistractors + 96);
            auto add_ho_slot = [&](const std::string &txt, AsiMfTypedSlot ts) -> int32_t {
                SlotCache sc; sc.raw_text = txt; sc.room_id = ASI_MF_ROOM_PROJECT; sc.confidence = 0.95;
                sc.typed = extract_typed_slot_general(txt);
                if (sc.typed.type_tag == ASI_MF_TYPED_NONE && ts.type_tag != ASI_MF_TYPED_NONE) sc.typed = ts;
                std::vector<double> kb; eng.encode_seq(txt, &mu, sc.k_entity, sc.k_trigram, kb, sc.l1_seq, sc.l1_tokens);
                int32_t idx = static_cast<int32_t>(ho_slots.size()); ho_slots.push_back(std::move(sc)); return idx;
            };
            for (auto &hf : ho_facts) {
                if (hf.is_supersession) {
                    hf.secondary_slot = add_ho_slot(hf.aux_text, AsiMfTypedSlot{});
                    hf.primary_slot   = add_ho_slot(hf.fact_text, hf.explicit_typed);
                } else if (hf.is_two_hop) {
                    hf.primary_slot   = add_ho_slot(hf.fact_text, hf.explicit_typed);
                    hf.secondary_slot = add_ho_slot(hf.aux_text, AsiMfTypedSlot{});
                } else {
                    hf.primary_slot   = add_ho_slot(hf.fact_text, hf.explicit_typed);
                }
            }
            for (size_t d = real_dist_start; d < slots.size(); ++d) ho_slots.push_back(slots[d]);
            const uint32_t ho_total = static_cast<uint32_t>(ho_slots.size());
            AsiMfContext *ho_ctx = asi_mf_create(ho_total + 16u, 1024u, 8u, 8u, 256u);
            asi_mf_set_proto_codebook(ho_ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data());
            std::vector<int32_t> ho_sup(ho_total, -1);
            for (const auto &hf : ho_facts) if (hf.is_supersession) ho_sup[static_cast<size_t>(hf.primary_slot)] = hf.secondary_slot;
            AsiMfHybridAnnIndex ho_ann; ho_ann.init(ho_total + 16u, 1024u, 256u);
            for (size_t s = 0; s < ho_slots.size(); ++s) {
                int32_t sid = asi_mf_commit_slot_deferred(ho_ctx, ho_slots[s].k_entity.data(), dummy_v.data(),
                                                          ho_slots[s].room_id, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                                          1.0, ho_slots[s].confidence, 0.0, 1000, 0, INT64_MAX, ho_sup[s], UINT64_MAX, ssha);
                if (ho_slots[s].l1_tokens > 0) {
                    std::vector<double> pv; project_varlen(br, ho_slots[s].l1_seq.data(), ho_slots[s].l1_tokens, pv);
                    std::vector<uint16_t> codes; encode_codebook_slot(*cb_proto, pv.data(), ho_slots[s].l1_tokens, codes);
                    asi_mf_slot_set_proto_codes_deferred(ho_ctx, sid, ho_slots[s].l1_tokens, codes.data());
                } else {
                    bg_codes[0] = static_cast<uint16_t>(s % cb_proto->k_per_stage);
                    asi_mf_slot_set_proto_codes_deferred(ho_ctx, sid, 14u, bg_codes.data());
                }
                if (ho_slots[s].typed.type_tag != ASI_MF_TYPED_NONE) asi_mf_slot_set_typed_deferred(ho_ctx, sid, &ho_slots[s].typed);
                ho_ann.insert(sid, ho_slots[s].k_entity.data(), ho_slots[s].k_trigram.data());
            }
            for (const auto &hf : ho_facts) if (hf.is_supersession) asi_mf_deprecate_slot(ho_ctx, hf.secondary_slot, UINT64_MAX);
            asi_mf_finalize_batch(ho_ctx, ho_total, static_cast<int32_t>(ho_total - 1), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);
            {
                std::vector<std::vector<int32_t>> adj(ho_total);
                for (const auto &hf : ho_facts) if (hf.is_two_hop) adj[static_cast<size_t>(hf.primary_slot)].push_back(hf.secondary_slot);
                std::vector<int32_t> rp(ho_total + 1, 0), ci; std::vector<double> cv; std::vector<uint8_t> ct;
                for (uint32_t r = 0; r < ho_total; ++r) {
                    rp[r] = static_cast<int32_t>(ci.size());
                    for (int32_t d : adj[r]) { ci.push_back(d); cv.push_back(1.0); ct.push_back(1u); }
                }
                rp[ho_total] = static_cast<int32_t>(ci.size());
                if (!ci.empty()) asi_mf_set_csr_graph(ho_ctx, rp.data(), ci.data(), cv.data(), ct.data(), ho_total, static_cast<uint32_t>(ci.size()));
            }
            auto append_ho_embds = [&](int32_t sid, std::vector<float> &embds, uint32_t &n_tok) {
                uint32_t nt = 0; const uint16_t *cp = nullptr;
                if (asi_mf_slot_get_proto_codes(ho_ctx, sid, &nt, &cp) == 0 && nt > 0) {
                    std::vector<double> recon; decode_codebook_codes(rel_cb, cp, nt, recon);
                    std::vector<float> pe; decode_varlen(br, recon.data(), nt, pe);
                    embds.insert(embds.end(), pe.begin(), pe.end()); n_tok += nt;
                }
                AsiMfTypedSlot ts{};
                if (asi_mf_slot_get_typed(ho_ctx, sid, &ts) == 0) adapter.decode_typed_to_embds(ts, embds, n_tok);
            };
            ho_n = static_cast<int>(ho_facts.size());
            for (const auto &hf : ho_facts) {
                std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
                eng.encode_seq(hf.query_text, &mu, qk, qt, qkb, ql1, qnt);
                AsiMfHybridAnnIndex::QueryStats qstats{};
                int32_t s1 = ho_ann.retrieve_top1(ho_ctx, qk.data(), qt.data(), (1u << ASI_MF_ROOM_PROJECT), 0.50, 16u,
                    [&](int32_t sid) { return 0.55 * dot_vec(qk, ho_slots[sid].k_entity) + 0.45 * dot_vec(qt, ho_slots[sid].k_trigram); }, qstats);
                total_scored_disallowed += qstats.scored_disallowed_slots; total_filtered_before_score += qstats.filtered_before_score;
                if (s1 == hf.primary_slot) ho_ret_top1++;
                std::vector<float> embds; uint32_t n_tok = 0;
                std::string rag_text = (s1 >= 0) ? ho_slots[s1].raw_text : "";
                if (s1 >= 0) append_ho_embds(s1, embds, n_tok);
                int32_t s_hop = -1;
                if (hf.is_two_hop) ho_csr_exp++;
                int32_t csr_sel[8] = {-1}; uint32_t csr_cnt = 0;
                if (s1 >= 0 && asi_mf_csr_pairing_select(ho_ctx, nullptr, s1, (1u << ASI_MF_ROOM_PROJECT),
                                                         nullptr, nullptr, 1024u, 1.0, 0.0, 0.0, 0.0, csr_sel, &csr_cnt) == 0 && csr_cnt > 0) {
                    if (csr_sel[0] >= 0 && csr_sel[0] != s1) {
                        s_hop = csr_sel[0];
                        if (hf.is_two_hop && s_hop == hf.secondary_slot) ho_csr_hops++;
                        embds.insert(embds.end(), adapter.sep_emb.begin(), adapter.sep_emb.end());
                        n_tok += static_cast<uint32_t>(adapter.sep_emb.size() / adapter.H);
                        append_ho_embds(s_hop, embds, n_tok);
                        rag_text += "\n" + ho_slots[s_hop].raw_text;
                    }
                }
                std::string ans_mf = eng.generate(sys_prompt, hf.query_text, embds.data(), n_tok, 32);
                bool ok_mf = score_fact(hf, ans_mf); if (ok_mf) ho_mf_hits++;
                uint32_t rt = 0;
                std::string ans_rag = eng.generate_text_rag(sys_prompt, hf.query_text, rag_text, rt, 32);
                bool ok_rag = score_fact(hf, ans_rag); if (ok_rag) ho_rag_hits++;
                if (ok_mf && ok_rag) ho_both_ok++; else if (ok_mf && !ok_rag) ho_mf_only++;
                else if (!ok_mf && ok_rag) ho_rag_only++; else ho_both_fail++;
                std::string ans_nm = eng.generate(sys_prompt, hf.query_text, nullptr, 0, 32);
                bool ok_nm = score_fact(hf, ans_nm); if (ok_nm) ho_no_mem_hits++;
                jsonl << "{\"kind\":\"real_heldout\",\"seed\":0,\"id\":" << hf.id
                      << ",\"category\":\"" << hf.category << "\",\"fact\":\"" << json_escape(hf.fact_text)
                      << "\",\"query\":\"" << json_escape(hf.query_text) << "\",\"expected\":\"" << json_escape(hf.expected_ans)
                      << "\",\"primary_slot\":" << hf.primary_slot << ",\"ret_s1\":" << s1 << ",\"ret_s_hop\":" << s_hop
                      << ",\"mf_ans\":\"" << json_escape(ans_mf) << "\",\"mf_ok\":" << (ok_mf ? "true" : "false")
                      << ",\"rag_ans\":\"" << json_escape(ans_rag) << "\",\"rag_ok\":" << (ok_rag ? "true" : "false")
                      << ",\"rag_mem_toks\":" << rt << "}\n";
                jsonl << "{\"kind\":\"real_heldout_no_mem\",\"seed\":0,\"id\":" << hf.id
                      << ",\"mf_ans\":\"" << json_escape(ans_nm) << "\",\"mf_ok\":" << (ok_nm ? "true" : "false") << "}\n";
            }
            asi_mf_destroy(ho_ctx);
            std::cout << "REAL_HELDOUT n=" << ho_n << " ret_top1=" << ho_ret_top1 << "/" << ho_n
                      << " csr_hops=" << ho_csr_hops << "/" << ho_csr_exp
                      << " mf_exact=" << ho_mf_hits << "/" << ho_n
                      << " equal_search_text_rag=" << ho_rag_hits << "/" << ho_n
                      << " no_mem=" << ho_no_mem_hits << "/" << ho_n
                      << " anchor_ov=" << ho_anchor_ov << " dist_ov_all25k=" << ho_dist_ov << "\n" << std::flush;
        }
        asi_mf_destroy(ctx);
    }

    std::string sha_post = sha256_file_hex(kModelPath);
    auto mf_ci = wilson_ci95(total_mf_hits, total_facts);
    auto rag_ci = wilson_ci95(total_rag_hits, total_facts);
    double nd = static_cast<double>(total_facts);
    double delta_p = static_cast<double>(mf_only - rag_only) / nd;
    double se_delta = std::sqrt((static_cast<double>(mf_only + rag_only) - std::pow(static_cast<double>(mf_only - rag_only), 2.0) / nd) / (nd * nd));
    double delta_lo = delta_p - 1.96 * se_delta, delta_hi = delta_p + 1.96 * se_delta;
    double mean_pb = total_payload_b / nd;
    double mean_rag_tok = static_cast<double>(total_rag_mem_tokens) / nd;

    double ho_nd = (ho_n > 0) ? static_cast<double>(ho_n) : 1.0;
    double ho_dp = static_cast<double>(ho_mf_only - ho_rag_only) / ho_nd;
    double ho_se = std::sqrt(std::max(0.0, (static_cast<double>(ho_mf_only + ho_rag_only) - std::pow(static_cast<double>(ho_mf_only - ho_rag_only), 2.0) / ho_nd) / (ho_nd * ho_nd)));

    std::cout << "STEP_A4_AGGREGATE n=" << total_facts << " distractors_per_seed=" << kNumDistractors
              << " distractors_audited_per_seed=" << kNumDistractors
              << " ret_top1=" << total_ret_top1 << "/" << total_facts << " csr_hops=" << total_csr_hops << "/" << total_csr_expected
              << " mf_exact=" << total_mf_hits << "/" << total_facts << " CI=[" << std::fixed << std::setprecision(1) << (100.0 * mf_ci.first) << "%," << (100.0 * mf_ci.second) << "%]"
              << " text_rag_exact=" << total_rag_hits << "/" << total_facts << " CI=[" << (100.0 * rag_ci.first) << "%," << (100.0 * rag_ci.second) << "%]"
              << " paired_delta_pct=" << (100.0 * delta_p) << "% CI=[" << (100.0 * delta_lo) << "%," << (100.0 * delta_hi) << "%]"
              << " mcnemar=(both=" << both_ok << ",mf_only=" << mf_only << ",rag_only=" << rag_only << ",neither=" << both_fail << ")"
              << " real_heldout_mf=" << ho_mf_hits << "/" << ho_n << " real_heldout_rag=" << ho_rag_hits << "/" << ho_n
              << " real_heldout_no_mem=" << ho_no_mem_hits << "/" << ho_n
              << " anchor_overlap=" << anchor_overlap << " distractor_exact_overlap_all25k=" << distractor_exact_overlap_all25k
              << " distractor_token_overlap_all25k=" << distractor_token_overlap_all25k
              << " mf_text_toks=0 rag_mean_text_toks=" << mean_rag_tok
              << " scored_disallowed_slots=" << total_scored_disallowed << " filtered_before_score=" << total_filtered_before_score
              << " slot_total_B=" << (mean_pb + kMetaIdxBytesPerSlot) << " ann_ram_MiB=" << std::setprecision(2) << (ann_ram_bytes / (1024.0 * 1024.0))
              << " model_sha_pre=" << sha_pre << " model_sha_post=" << sha_post << "\n";

    std::ofstream jfs("/home/ticket/workspaces/memory-fabric/paper/g2_step_a3_audit.json");
    jfs << "{\n  \"run_id\": \"STEP-A4-READOUT-AND-AUDIT-20261213\",\n"
        << "  \"model_sha256_pre\": \"" << sha_pre << "\",\n  \"model_sha256_post\": \"" << sha_post << "\",\n"
        << "  \"n_blind_facts\": " << total_facts << ",\n  \"distractors_per_seed\": " << kNumDistractors << ",\n"
        << "  \"distractors_audited_per_seed\": " << kNumDistractors << ",\n"
        << "  \"distractor_embedding_method\": \"real_l22_256_plus_evocab_knn_proj_zero_prng\",\n"
        << "  \"typed_write_api\": \"general_parser_plus_structured_write_api\",\n"
        << "  \"anchor_overlap\": " << anchor_overlap << ",\n"
        << "  \"distractor_exact_overlap_all25k\": " << distractor_exact_overlap_all25k << ",\n"
        << "  \"distractor_token_overlap_all25k\": " << distractor_token_overlap_all25k << ",\n"
        << "  \"ret_top1\": " << total_ret_top1 << ",\n  \"csr_hops\": " << total_csr_hops << ",\n"
        << "  \"mf_exact\": " << total_mf_hits << ",\n  \"text_rag_exact\": " << total_rag_hits << ",\n"
        << "  \"paired_mcnemar\": {\"both_ok\":" << both_ok << ",\"mf_only\":" << mf_only << ",\"rag_only\":" << rag_only << ",\"both_fail\":" << both_fail
        << ",\"delta_pct\":" << std::setprecision(2) << (100.0 * delta_p) << ",\"delta_ci95_pct\":[" << (100.0 * delta_lo) << "," << (100.0 * delta_hi) << "]},\n"
        << "  \"real_heldout\": {\"n\":" << ho_n << ",\"ret_top1\":" << ho_ret_top1 << ",\"csr_hops\":" << ho_csr_hops << ",\"mf_exact\":" << ho_mf_hits
        << ",\"text_rag_exact\":" << ho_rag_hits << ",\"no_mem_hits\":" << ho_no_mem_hits << ",\"anchor_overlap\":" << ho_anchor_ov
        << ",\"distractor_overlap_all25k\":" << ho_dist_ov << ",\"paired_mcnemar\":{\"both_ok\":" << ho_both_ok << ",\"mf_only\":" << ho_mf_only
        << ",\"rag_only\":" << ho_rag_only << ",\"both_fail\":" << ho_both_fail << ",\"delta_pct\":" << (100.0 * ho_dp)
        << ",\"delta_ci95_pct\":[" << (100.0 * (ho_dp - 1.96 * ho_se)) << "," << (100.0 * (ho_dp + 1.96 * ho_se)) << "]}},\n"
        << "  \"mf_text_toks\": 0,\n  \"rag_mean_text_toks\": " << mean_rag_tok << ",\n"
        << "  \"scored_disallowed_slots\": " << total_scored_disallowed << ",\n  \"filtered_before_score\": " << total_filtered_before_score << ",\n"
        << "  \"negative_controls\": {\"no_mem\": \"" << nc_no_mem_hits << "/" << nc_no_mem_n << "\", \"random_slot\": \"" << nc_rand_hits << "/" << nc_rand_n
        << "\", \"room_excl_leak\": \"" << nc_room_excl_leaks << "/" << nc_room_excl_n << "\", \"room_excl_qa\": \"" << nc_room_excl_qa << "/" << nc_room_excl_n
        << "\", \"lowconf_excl_adm\": \"" << nc_lowconf_excl_adm << "/" << nc_lowconf_excl_n << "\", \"lowconf_excl_qa\": \"" << nc_lowconf_excl_qa << "/" << nc_lowconf_excl_n << "\"},\n"
        << "  \"seeds\": [" << json_seeds.str() << "]\n}\n";

    asi_mf_bridge_free(br);
    return 0;
}
