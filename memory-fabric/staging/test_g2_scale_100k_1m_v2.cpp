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
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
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

static uint64_t read_status_kb(const char *key) {
    std::ifstream ifs("/proc/self/status");
    std::string line; size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.rfind(key, 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str() + klen, "%llu", reinterpret_cast<unsigned long long *>(&kb));
            return kb;
        }
    }
    return 0;
}

static std::pair<uint64_t, uint64_t> read_proc_io() {
    std::ifstream ifs("/proc/self/io");
    std::string line; uint64_t rchar = 0, read_bytes = 0;
    while (std::getline(ifs, line)) {
        if (line.rfind("rchar:", 0) == 0) std::sscanf(line.c_str() + 6, "%llu", reinterpret_cast<unsigned long long *>(&rchar));
        else if (line.rfind("read_bytes:", 0) == 0) std::sscanf(line.c_str() + 11, "%llu", reinterpret_cast<unsigned long long *>(&read_bytes));
    }
    return {rchar, read_bytes};
}

static std::string read_loadavg() { std::ifstream ifs("/proc/loadavg"); std::string s; std::getline(ifs, s); return s; }
static std::string read_cpu_mhz() {
    std::ifstream ifs("/proc/cpuinfo"); std::string line;
    while (std::getline(ifs, line)) if (line.rfind("cpu MHz", 0) == 0) { auto p = line.find(':'); if (p != std::string::npos) return line.substr(p + 2); }
    return "unknown";
}
static uint64_t file_size_bytes(const char *path) { struct stat st{}; return (stat(path, &st) == 0) ? static_cast<uint64_t>(st.st_size) : 0; }

static size_t count_resident_pages(void *addr, size_t len) {
    if (!addr || len == 0) return 0;
    size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t n_pages = (len + pg - 1) / pg;
    std::vector<unsigned char> vec(n_pages, 0);
    if (mincore(addr, len, vec.data()) != 0) return 0;
    size_t cnt = 0;
    for (unsigned char c : vec) if (c & 1u) cnt++;
    return cnt;
}

static uint8_t rad64_encode_char(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<uint8_t>(1 + (c - 'A'));
    if (c >= 'a' && c <= 'z') return static_cast<uint8_t>(27 + (c - 'a'));
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(53 + (c - '0'));
    if (c == '-') return 63u;
    return 0u;
}
static bool is_rad64_char(char c) { return (c == ' ') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || (c == '-'); }
static char rad64_decode_char(uint8_t v) {
    if (v >= 1 && v <= 26) return static_cast<char>('A' + (v - 1));
    if (v >= 27 && v <= 52) return static_cast<char>('a' + (v - 27));
    if (v >= 53 && v <= 62) return static_cast<char>('0' + (v - 53));
    if (v == 63) return '-';
    return ' ';
}
static void pack_rad64(const std::string &s, uint8_t *dst, uint8_t &out_len) {
    std::memset(dst, 0, 36); size_t n = std::min<size_t>(s.size(), 48); out_len = static_cast<uint8_t>(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t code = rad64_encode_char(s[i]) & 0x3Fu;
        size_t bp = i * 6, bi = bp / 8, bo = bp % 8;
        dst[bi] |= static_cast<uint8_t>(code << bo);
        if (bo > 2 && bi + 1 < 36) dst[bi + 1] |= static_cast<uint8_t>(code >> (8 - bo));
    }
}
static uint8_t month_name_to_num(const std::string &m) {
    static const char *kMonths[12] = {"January","February","March","April","May","June","July","August","September","October","November","December"};
    for (uint8_t i = 0; i < 12; ++i) if (m == kMonths[i]) return static_cast<uint8_t>(i + 1);
    return 0;
}

static AsiMfTypedSlot extract_typed_slot(const std::string &fact_text) {
    AsiMfTypedSlot slot{}; std::memset(&slot, 0, sizeof(slot));
    auto p1 = fact_text.find("security badge ");
    if (p1 != std::string::npos) { size_t s = p1 + 15, e = fact_text.find('.', s); slot.type_tag = ASI_MF_TYPED_ID_CODE; pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot; }
    auto p2 = fact_text.find("peak load of ");
    if (p2 != std::string::npos) { size_t s = p2 + 13, e = fact_text.find(" watts", s); slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_WATTS; slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot; }
    auto p3 = fact_text.find("inspection for ");
    if (p3 != std::string::npos) {
        size_t s = p3 + 15, sp1 = fact_text.find(' ', s), comma = fact_text.find(',', sp1 + 1), dot = fact_text.find('.', comma + 1);
        slot.type_tag = ASI_MF_TYPED_DATE; slot.month = month_name_to_num(fact_text.substr(s, sp1 - s));
        slot.day = static_cast<uint8_t>(std::stoi(fact_text.substr(sp1 + 1, comma - (sp1 + 1))));
        slot.year = static_cast<uint16_t>(std::stoi(fact_text.substr(comma + 2, dot - (comma + 2)))); return slot;
    }
    auto p4 = fact_text.find("startup in ");
    if (p4 != std::string::npos) { size_t s = p4 + 11, e = fact_text.find(" minutes", s); slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_MINUTES; slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot; }
    auto p5 = fact_text.find("operates out of ");
    if (p5 != std::string::npos) { size_t s = p5 + 16, e = fact_text.find('.', s); slot.type_tag = ASI_MF_TYPED_LOCATION; pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot; }
    auto p6 = fact_text.find("always perform ");
    if (p6 != std::string::npos) { size_t s = p6 + 15, e = fact_text.find(" rather than", s); slot.type_tag = ASI_MF_TYPED_OP_PAIR; pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot; }
    auto p7 = fact_text.find("routes traffic to node ");
    if (p7 != std::string::npos) { size_t s = p7 + 23, e = fact_text.find('.', s); slot.type_tag = ASI_MF_TYPED_ID_CODE; pack_rad64(fact_text.substr(s, e - s), slot.packed_sym, slot.sym_len_1); return slot; }
    auto p8 = fact_text.find("listens on port ");
    if (p8 != std::string::npos) { size_t s = p8 + 16, e = fact_text.find('.', s); slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_PORT; slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot; }
    auto p9 = fact_text.find("transmits on band ");
    if (p9 != std::string::npos) { size_t s = p9 + 18, e = fact_text.find(" kHz", s); slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; slot.unit_enum = ASI_MF_UNIT_KHZ; slot.num_val = std::stof(fact_text.substr(s, e - s)); return slot; }
    return slot;
}

static std::string to_lower_str(std::string s) { for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; }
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

struct DualSeqCapture {
    uint32_t dim = 1024; std::vector<float> l1_seq; uint32_t l1_tokens = 0;
    std::vector<float> l22_seq; uint32_t l22_tokens = 0;
};
static void dual_seq_cb(void *user_ctx, uint32_t layer_idx, int role, const float *act, uint32_t n_tokens, uint32_t dim) {
    auto *dc = static_cast<DualSeqCapture *>(user_ctx);
    if (!dc || !act || n_tokens == 0 || dim != dc->dim) return;
    if (layer_idx == 1u && role == 0) { dc->l1_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim); dc->l1_tokens = n_tokens; }
    if (layer_idx == 22u && role == 2) { dc->l22_seq.assign(act, act + static_cast<size_t>(n_tokens) * dim); dc->l22_tokens = n_tokens; }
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
    int id = 0; std::string category, fact_text, aux_text, query_text, expected_ans, forbidden_old;
    bool is_two_hop = false, is_supersession = false;
    int32_t primary_slot = -1, secondary_slot = -1;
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
    int id = 0, ent_off = seed_idx * 10000;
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

struct Engine {
    LilaAsiModel *model = nullptr; LilaAsiSession *sess = nullptr; LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{}; DualSeqCapture cap{};
    std::vector<float> dummy_logits, E_vocab;

    bool open(const char *path) {
        char err[512] = {0};
        model = lila_asi_open(path, err, sizeof(err));
        if (!model) return false;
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

    std::string generate(const std::string &sys_prompt, const std::string &user_question,
                         const float *mem_embds, uint32_t n_mem_tokens, int max_gen = 16) {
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
    size_t codebook_bytes() const { return centroids.size() * sizeof(float); }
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

static double pct_val(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::min(v.size() - 1, static_cast<size_t>(p * v.size())));
    return v[idx];
}

struct TimingStats {
    double p25 = 0.0, p50 = 0.0, p75 = 0.0, iqr = 0.0, p95 = 0.0, ci_lo = 0.0, ci_hi = 0.0;
};
static TimingStats compute_timing_stats(const std::vector<double> &v, uint64_t seed) {
    TimingStats st{};
    if (v.empty()) return st;
    st.p25 = pct_val(v, 0.25); st.p50 = pct_val(v, 0.50); st.p75 = pct_val(v, 0.75);
    st.iqr = st.p75 - st.p25; st.p95 = pct_val(v, 0.95);
    std::mt19937_64 brng(seed);
    std::uniform_int_distribution<size_t> ud(0, v.size() - 1);
    std::vector<double> boots; boots.reserve(1000);
    std::vector<double> sample(v.size());
    for (int b = 0; b < 1000; ++b) {
        for (size_t i = 0; i < v.size(); ++i) sample[i] = v[ud(brng)];
        boots.push_back(pct_val(sample, 0.50));
    }
    std::sort(boots.begin(), boots.end());
    st.ci_lo = boots[25]; st.ci_hi = boots[975];
    return st;
}

static void write_double_array(std::ostringstream &os, const std::vector<double> &v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i > 0) os << ","; os << std::fixed << std::setprecision(3) << v[i]; }
    os << "]";
}

static void run_tier(Engine &eng, const AsiMfReadoutBridge *br, const Codebook *cb_proto,
                     const AsiMfSubwordAdapter &adapter, const std::vector<double> &mu,
                     uint32_t total_slots, int n_needles, int seed_idx, const char *tag,
                     std::ostringstream &json_out) {
    std::cout << "TELEMETRY_PRE tag=" << tag << " loadavg=\"" << read_loadavg() << "\" cpu_mhz=" << read_cpu_mhz() << "\n" << std::flush;

    std::mt19937_64 rng(20261210ULL + static_cast<uint64_t>(seed_idx) * 131ULL);
    std::vector<BlindFact> facts = generate_fresh_facts(rng, n_needles, seed_idx + 20);

    const std::string cold_path = std::string("/tmp/g2_scale_v2_") + tag + ".cold";
    const std::string asi_path  = std::string("/tmp/g2_scale_v2_") + tag + ".asi";
    std::remove(cold_path.c_str()); std::remove(asi_path.c_str());

    char err[512] = {0};
    AsiMfContext *ctx = asi_mf_create_cold(total_slots + 32u, 1024u, 8u, 8u, 256u, ASI_MF_Q4_0, 512u, cold_path.c_str(), 0, err, sizeof(err));
    if (!ctx) std::exit(1);
    asi_mf_set_proto_codebook(ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data());

    AsiMfHybridAnnIndex ann; ann.init(total_slots + 32u, 1024u, 256u);
    std::vector<int8_t> tri_i8(static_cast<size_t>(total_slots + 32u) * 256u, 0);
    auto store_tri_i8 = [&](int32_t sid, const std::vector<double> &kt) {
        int8_t *dst = tri_i8.data() + static_cast<size_t>(sid) * 256u;
        for (size_t d = 0; d < 256u; ++d) dst[d] = static_cast<int8_t>(std::max(-127.0, std::min(127.0, std::round(kt[d] * 127.0))));
    };

    std::vector<double> dummy_v(8, 0.0);
    std::vector<uint8_t> dummy_v_q(asi_mf_quant_bytes(ASI_MF_Q4_0, 8u), 0u);
    uint8_t ssha[32] = {0};
    std::vector<std::vector<uint16_t>> needle_codes;
    std::vector<AsiMfTypedSlot> needle_typed;
    std::vector<int32_t> needle_sids;
    std::unordered_set<int32_t> trap_set;
    std::vector<std::string> needle_texts(total_slots + 32u);

    auto t_commit0 = std::chrono::steady_clock::now();
    for (auto &f : facts) {
        auto commit_one = [&](const std::string &txt, uint32_t room_id, double conf, int32_t sup_slot) -> int32_t {
            std::vector<double> ke, kt, kb; std::vector<float> l1; uint32_t l1_tok = 0;
            eng.encode_seq(txt, &mu, ke, kt, kb, l1, l1_tok);
            int32_t sid = asi_mf_commit_slot_deferred(ctx, ke.data(), dummy_v.data(), room_id, ASI_MF_SCOPE_AGENT,
                                                      ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM, 1.0, conf, 0.0, 1000, 0, INT64_MAX, sup_slot, UINT64_MAX, ssha);
            if (sid < 0) std::exit(1);
            std::vector<double> pv; project_varlen(br, l1.data(), l1_tok, pv);
            std::vector<uint16_t> codes; encode_codebook_slot(*cb_proto, pv.data(), l1_tok, codes);
            asi_mf_slot_set_proto_codes_deferred(ctx, sid, l1_tok, codes.data());
            AsiMfTypedSlot ts = extract_typed_slot(txt);
            if (ts.type_tag != ASI_MF_TYPED_NONE) asi_mf_slot_set_typed_deferred(ctx, sid, &ts);
            ann.insert(sid, ke.data(), kt.data()); store_tri_i8(sid, kt);
            needle_texts[sid] = txt; needle_sids.push_back(sid); needle_codes.push_back(std::move(codes)); needle_typed.push_back(ts);
            return sid;
        };
        if (f.is_supersession) {
            f.secondary_slot = commit_one(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95, -1);
            f.primary_slot   = commit_one(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95, f.secondary_slot);
            asi_mf_deprecate_slot(ctx, f.secondary_slot, UINT64_MAX);
        } else if (f.is_two_hop) {
            f.primary_slot   = commit_one(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95, -1);
            f.secondary_slot = commit_one(f.aux_text, ASI_MF_ROOM_PROJECT, 0.95, -1);
        } else {
            f.primary_slot   = commit_one(f.fact_text, ASI_MF_ROOM_PROJECT, 0.95, -1);
        }
    }

    std::vector<BlindFact> trap_queries;
    for (int w = 0; w < 10; ++w) {
        BlindFact tf;
        tf.fact_text = "Division TRAP-RM-" + std::to_string(w) + " holds security badge BERYL-" + std::to_string(8100 + w * 13) + ".";
        tf.query_text = "What security badge belongs to Division TRAP-RM-" + std::to_string(w) + "?";
        tf.expected_ans = "BERYL-" + std::to_string(8100 + w * 13);
        std::vector<double> ke, kt, kb; std::vector<float> l1; uint32_t l1_tok = 0;
        eng.encode_seq(tf.fact_text, &mu, ke, kt, kb, l1, l1_tok);
        int32_t sid = asi_mf_commit_slot_deferred(ctx, ke.data(), dummy_v.data(), ASI_MF_ROOM_PERSONAL, ASI_MF_SCOPE_AGENT,
                                                  ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM, 1.0, 0.99, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
        ann.insert(sid, ke.data(), kt.data()); store_tri_i8(sid, kt); trap_set.insert(sid); tf.primary_slot = sid; trap_queries.push_back(tf);
    }

    uint32_t bg_start = 0; asi_mf_get_dims(ctx, &bg_start, nullptr, nullptr, nullptr);
    {
        std::vector<std::vector<int32_t>> adj(bg_start);
        for (const auto &f : facts) if (f.is_two_hop) adj[static_cast<size_t>(f.primary_slot)].push_back(f.secondary_slot);
        std::vector<int32_t> rp(bg_start + 1, 0); std::vector<int32_t> ci; std::vector<double> cv; std::vector<uint8_t> ct;
        for (uint32_t r = 0; r < bg_start; ++r) {
            rp[r] = static_cast<int32_t>(ci.size());
            for (int32_t d : adj[r]) { ci.push_back(d); cv.push_back(1.0); ct.push_back(1u); }
        }
        rp[bg_start] = static_cast<int32_t>(ci.size());
        if (!ci.empty()) asi_mf_set_csr_graph(ctx, rp.data(), ci.data(), cv.data(), ct.data(), bg_start, static_cast<uint32_t>(ci.size()));
    }

    uint32_t bg_count = (total_slots > bg_start) ? (total_slots - bg_start) : 0;
    std::vector<double> bg_k(1024, 0.0), bg_kt(256, 0.0);
    std::vector<uint16_t> bg_codes(14, 0);
    AsiMfTypedSlot bg_typed{}; bg_typed.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; bg_typed.num_val = 42.0f;
    for (uint32_t b = 0; b < bg_count; ++b) {
        uint64_t x = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL);
        double n2 = 0.0;
        for (uint32_t d = 0; d < 1024; ++d) {
            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
            double v = static_cast<double>(static_cast<int64_t>(x >> 40) - (1LL << 23)) / static_cast<double>(1LL << 23);
            bg_k[d] = v; n2 += v * v;
        }
        double inv = 1.0 / std::sqrt(n2); for (double &v : bg_k) v *= inv;
        std::fill(bg_kt.begin(), bg_kt.end(), 0.0);
        bg_kt[(b * 13u) % 256u] = 0.7071; bg_kt[(b * 37u + 7u) % 256u] = -0.7071;
        int32_t sid = asi_mf_commit_slot_cold_prepacked(ctx, bg_k.data(), dummy_v_q.data(), nullptr,
                                                        ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
                                                        1.0, 0.90, 0.0, 1000, 0, INT64_MAX, -1, UINT64_MAX, ssha);
        if (sid < 0) std::exit(1);
        bg_codes[0] = static_cast<uint16_t>(b % cb_proto->k_per_stage);
        asi_mf_slot_set_proto_codes_deferred(ctx, sid, 14u, bg_codes.data());
        asi_mf_slot_set_typed_deferred(ctx, sid, &bg_typed);
        ann.insert(sid, bg_k.data(), bg_kt.data()); store_tri_i8(sid, bg_kt);
    }
    asi_mf_finalize_batch(ctx, total_slots, static_cast<int32_t>(total_slots - 1), ASI_MF_ROOM_PROJECT, ASI_MF_SCOPE_AGENT);
    asi_mf_cold_sync(ctx, err, sizeof(err));
    auto t_commit1 = std::chrono::steady_clock::now();
    double commit_ms = std::chrono::duration<double, std::milli>(t_commit1 - t_commit0).count();

    uint64_t cold_file_bytes = file_size_bytes(cold_path.c_str());
    uint64_t packed_asi_bytes = 0;
    const char *packed_scope = "asicold1_cold_file_only_1m_skip_inmem_pack";
    if (total_slots <= 100000u) {
        if (asi_mf_pack_asi_v2(ctx, asi_path.c_str(), 0) == 0) {
            packed_asi_bytes = file_size_bytes(asi_path.c_str());
            packed_scope = "full_asimf002_packed_file_stat";
        }
    } else {
        packed_asi_bytes = cold_file_bytes;
    }
    asi_mf_destroy(ctx);

    AsiMfContext *cold_ctx = nullptr;
    if (asi_mf_cold_open(cold_path.c_str(), 512u, 0, &cold_ctx, err, sizeof(err)) != 0 || !cold_ctx) std::exit(1);
    asi_mf_set_proto_codebook(cold_ctx, cb_proto->k_per_stage, cb_proto->sub_dim, cb_proto->centroids.data());
    for (size_t i = 0; i < needle_sids.size(); ++i) {
        asi_mf_slot_set_proto_codes_deferred(cold_ctx, needle_sids[i], static_cast<uint32_t>(needle_codes[i].size()), needle_codes[i].data());
        if (needle_typed[i].type_tag != ASI_MF_TYPED_NONE) asi_mf_slot_set_typed_deferred(cold_ctx, needle_sids[i], &needle_typed[i]);
    }
    {
        std::vector<std::vector<int32_t>> adj(bg_start);
        for (const auto &f : facts) if (f.is_two_hop) adj[static_cast<size_t>(f.primary_slot)].push_back(f.secondary_slot);
        std::vector<int32_t> rp(bg_start + 1, 0); std::vector<int32_t> ci; std::vector<double> cv; std::vector<uint8_t> ct;
        for (uint32_t r = 0; r < bg_start; ++r) {
            rp[r] = static_cast<int32_t>(ci.size());
            for (int32_t d : adj[r]) { ci.push_back(d); cv.push_back(1.0); ct.push_back(1u); }
        }
        rp[bg_start] = static_cast<int32_t>(ci.size());
        if (!ci.empty()) asi_mf_set_csr_graph(cold_ctx, rp.data(), ci.data(), cv.data(), ct.data(), bg_start, static_cast<uint32_t>(ci.size()));
    }

    int raw_cold_fd = open(cold_path.c_str(), O_RDONLY);
    void *cold_map = mmap(nullptr, cold_file_bytes, PROT_READ, MAP_SHARED, raw_cold_fd, 0);
    size_t total_cold_pages = (cold_file_bytes + static_cast<size_t>(sysconf(_SC_PAGESIZE)) - 1) / static_cast<size_t>(sysconf(_SC_PAGESIZE));

    const size_t k_q_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, 1024u);
    const size_t v_q_bytes = asi_mf_quant_bytes(ASI_MF_Q4_0, 8u);
    const uint64_t rec_sz = static_cast<uint64_t>(k_q_bytes + v_q_bytes);
    std::vector<uint8_t> kq_buf(k_q_bytes); std::vector<double> k_unpacked(1024);

    const int kBenchN = 20;
    std::vector<double> qk_list[20], qt_list[20];
    for (int i = 0; i < kBenchN; ++i) {
        std::vector<double> qkb; std::vector<float> ql1; uint32_t qnt = 0;
        eng.encode_seq(facts[i].query_text, &mu, qk_list[i], qt_list[i], qkb, ql1, qnt);
    }

    auto run_ann_query = [&](const std::vector<double> &qk, const std::vector<double> &qt, AsiMfHybridAnnIndex::QueryStats &qs) -> int32_t {
        return ann.retrieve_two_stage(cold_ctx, qk.data(), qt.data(), (1u << ASI_MF_ROOM_PROJECT), 0.50, 16u, 64u,
            [&](int32_t sid) -> double {
                const int8_t *trow = tri_i8.data() + static_cast<size_t>(sid) * 256u;
                double tri_dot = 0.0;
                for (size_t d = 0; d < 256u; ++d) tri_dot += qt[d] * (static_cast<double>(trow[d]) / 127.0);
                return tri_dot;
            },
            [&](int32_t sid) -> double {
                const int8_t *trow = tri_i8.data() + static_cast<size_t>(sid) * 256u;
                double tri_dot = 0.0;
                for (size_t d = 0; d < 256u; ++d) tri_dot += qt[d] * (static_cast<double>(trow[d]) / 127.0);
                uint64_t off = 4096ULL + static_cast<uint64_t>(sid) * rec_sz;
                double ent_dot = 0.0;
                if (pread(raw_cold_fd, kq_buf.data(), k_q_bytes, static_cast<off_t>(off)) == static_cast<ssize_t>(k_q_bytes)) {
                    asi_mf_quant_unpack(ASI_MF_Q4_0, kq_buf.data(), 1024u, k_unpacked.data());
                    for (size_t d = 0; d < 1024u; ++d) ent_dot += qk[d] * k_unpacked[d];
                }
                return 0.55 * ent_dot + 0.45 * tri_dot;
            }, qs);
    };

    struct BenchTrial { int qidx; bool is_cold; bool ann_first; };
    std::vector<BenchTrial> trials;
    trials.reserve(static_cast<size_t>(kBenchN) * 2u);
    for (int i = 0; i < kBenchN; ++i) {
        trials.push_back({i, false, (i % 2) == 0});
        trials.push_back({i, true,  (i % 2) == 1});
    }
    std::mt19937_64 trng(20261213ULL + static_cast<uint64_t>(seed_idx));
    std::shuffle(trials.begin(), trials.end(), trng);

    std::vector<double> ann_warm_ms, lin_warm_ms, ann_cold_ms, lin_cold_ms;
    uint64_t scored_disallowed = 0;
    size_t res_before_sum = 0, res_after_sum = 0;
    struct rusage ru0{}, ru1{}; getrusage(RUSAGE_SELF, &ru0);
    auto io0 = read_proc_io();

    for (const auto &tr : trials) {
        auto do_ann = [&]() -> double {
            if (tr.is_cold) {
                posix_fadvise(raw_cold_fd, 0, 0, POSIX_FADV_DONTNEED);
                if (cold_map != MAP_FAILED) res_before_sum += count_resident_pages(cold_map, cold_file_bytes);
            }
            AsiMfHybridAnnIndex::QueryStats qs{};
            auto t0 = std::chrono::steady_clock::now();
            run_ann_query(qk_list[tr.qidx], qt_list[tr.qidx], qs);
            auto t1 = std::chrono::steady_clock::now();
            if (tr.is_cold && cold_map != MAP_FAILED) res_after_sum += count_resident_pages(cold_map, cold_file_bytes);
            scored_disallowed += qs.scored_disallowed_slots;
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        auto do_lin = [&]() -> double {
            if (tr.is_cold) posix_fadvise(raw_cold_fd, 0, 0, POSIX_FADV_DONTNEED);
            int32_t out_idx[4] = {-1}; double out_sc[4] = {0.0}; double vb[8] = {0.0}; uint32_t oc = 0;
            auto t2 = std::chrono::steady_clock::now();
            asi_mf_recall(cold_ctx, qk_list[tr.qidx].data(), (1u << ASI_MF_ROOM_PROJECT), (1u << ASI_MF_SCOPE_AGENT),
                          1000, 0, 1, 0.0, 0.50, 0.0, 1u, out_idx, out_sc, vb, &oc);
            auto t3 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t3 - t2).count();
        };
        if (!tr.is_cold) {
            AsiMfHybridAnnIndex::QueryStats wqs{};
            run_ann_query(qk_list[tr.qidx], qt_list[tr.qidx], wqs);
        }
        double dt_ann = 0.0, dt_lin = 0.0;
        if (tr.ann_first) { dt_ann = do_ann(); dt_lin = do_lin(); }
        else              { dt_lin = do_lin(); dt_ann = do_ann(); }
        if (!tr.is_cold) { ann_warm_ms.push_back(dt_ann); lin_warm_ms.push_back(dt_lin); }
        else             { ann_cold_ms.push_back(dt_ann); lin_cold_ms.push_back(dt_lin); }
    }
    auto io1 = read_proc_io();
    getrusage(RUSAGE_SELF, &ru1);
    long majflt_delta = ru1.ru_majflt - ru0.ru_majflt;
    long minflt_delta = ru1.ru_minflt - ru0.ru_minflt;
    uint64_t rchar_delta = io1.first - io0.first;
    uint64_t rbytes_delta = io1.second - io0.second;
    uint64_t vmswap_kb = read_status_kb("VmSwap:");
    if (cold_map != MAP_FAILED) munmap(cold_map, cold_file_bytes);

    uint32_t rel_k = 0, rel_d = 0; const float *rel_cb_ptr = nullptr;
    asi_mf_get_proto_codebook(cold_ctx, &rel_k, &rel_d, &rel_cb_ptr);
    Codebook rel_cb = *cb_proto; rel_cb.centroids.assign(rel_cb_ptr, rel_cb_ptr + static_cast<size_t>(rel_k) * rel_d);
    auto append_slot_soft_embds = [&](int32_t sid, std::vector<float> &embds, uint32_t &n_tok) {
        uint32_t nt = 0; const uint16_t *cp = nullptr;
        if (asi_mf_slot_get_proto_codes(cold_ctx, sid, &nt, &cp) == 0 && nt > 0) {
            std::vector<double> recon; decode_codebook_codes(rel_cb, cp, nt, recon);
            std::vector<float> pe; decode_varlen(br, recon.data(), nt, pe);
            embds.insert(embds.end(), pe.begin(), pe.end()); n_tok += nt;
        }
        AsiMfTypedSlot ts{};
        if (asi_mf_slot_get_typed(cold_ctx, sid, &ts) == 0) adapter.decode_typed_to_embds(ts, embds, n_tok);
    };

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly in one short phrase using any context provided.";
    int ret_top1 = 0, csr_hops = 0, csr_expected = 0, mf_qa = 0, rag_qa = 0, room_leaks = 0;
    uint64_t rag_toks_sum = 0; double sum_v_bytes = 0.0;

    for (size_t i = 0; i < facts.size(); ++i) {
        std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
        eng.encode_seq(facts[i].query_text, &mu, qk, qt, qkb, ql1, qnt);
        AsiMfHybridAnnIndex::QueryStats qs{};
        int32_t s1 = run_ann_query(qk, qt, qs);
        scored_disallowed += qs.scored_disallowed_slots;
        if (s1 == facts[i].primary_slot) ret_top1++;
        if (trap_set.count(s1)) room_leaks++;

        uint32_t nt = 0; const uint16_t *cp = nullptr;
        if (s1 >= 0) asi_mf_slot_get_proto_codes(cold_ctx, s1, &nt, &cp);
        sum_v_bytes += std::ceil(static_cast<double>(nt) * 16.0 / 8.0) + sizeof(AsiMfTypedSlot);

        std::vector<float> embds; uint32_t n_tok = 0;
        std::string rag_text = (s1 >= 0 && static_cast<size_t>(s1) < needle_texts.size()) ? needle_texts[s1] : "";
        if (s1 >= 0) append_slot_soft_embds(s1, embds, n_tok);

        if (facts[i].is_two_hop) csr_expected++;
        int32_t csr_sel[8] = {-1}; uint32_t csr_cnt = 0;
        if (s1 >= 0 && asi_mf_csr_pairing_select(cold_ctx, nullptr, s1, (1u << ASI_MF_ROOM_PROJECT),
                                                  nullptr, nullptr, 1024u, 1.0, 0.0, 0.0, 0.0, csr_sel, &csr_cnt) == 0 && csr_cnt > 0) {
            int32_t s_hop = csr_sel[0];
            if (s_hop >= 0 && s_hop != s1) {
                if (facts[i].is_two_hop && s_hop == facts[i].secondary_slot) csr_hops++;
                embds.insert(embds.end(), adapter.sep_emb.begin(), adapter.sep_emb.end());
                n_tok += static_cast<uint32_t>(adapter.sep_emb.size() / adapter.H);
                append_slot_soft_embds(s_hop, embds, n_tok);
                if (static_cast<size_t>(s_hop) < needle_texts.size()) rag_text += "\n" + needle_texts[s_hop];
            }
        }
        auto check_ans = [&](const std::string &ans) {
            bool ok = contains_word(ans, facts[i].expected_ans);
            if (ok && facts[i].is_supersession && !facts[i].forbidden_old.empty() && contains_word(ans, facts[i].forbidden_old)) ok = false;
            return ok;
        };
        if (check_ans(eng.generate(sys_prompt, facts[i].query_text, embds.data(), n_tok, 32))) mf_qa++;
        uint32_t rt = 0;
        if (check_ans(eng.generate_text_rag(sys_prompt, facts[i].query_text, rag_text, rt, 32))) rag_qa++;
        rag_toks_sum += rt;
    }

    for (const auto &tf : trap_queries) {
        std::vector<double> qk, qt, qkb; std::vector<float> ql1; uint32_t qnt = 0;
        eng.encode_seq(tf.query_text, &mu, qk, qt, qkb, ql1, qnt);
        AsiMfHybridAnnIndex::QueryStats qs{};
        int32_t s1 = run_ann_query(qk, qt, qs);
        scored_disallowed += qs.scored_disallowed_slots;
        if (trap_set.count(s1)) room_leaks++;
    }

    double payload_b = sum_v_bytes / static_cast<double>(facts.size());
    double total_b = payload_b + kMetaIdxBytesPerSlot + static_cast<double>(cb_proto->codebook_bytes()) / static_cast<double>(total_slots);
    uint64_t peak_rss_kb = read_status_kb("VmHWM:");

    close(raw_cold_fd); asi_mf_destroy(cold_ctx);
    std::remove(cold_path.c_str()); std::remove(asi_path.c_str());

    TimingStats st_aw = compute_timing_stats(ann_warm_ms, 101ULL);
    TimingStats st_lw = compute_timing_stats(lin_warm_ms, 102ULL);
    TimingStats st_ac = compute_timing_stats(ann_cold_ms, 103ULL);
    TimingStats st_lc = compute_timing_stats(lin_cold_ms, 104ULL);

    std::cout << "SCALE_V2 tag=" << tag << " slots=" << total_slots << " needles=" << facts.size()
              << " commit_ms=" << std::fixed << std::setprecision(1) << commit_ms
              << " peak_rss_MiB=" << (peak_rss_kb / 1024.0) << " vmswap_KiB=" << vmswap_kb
              << " cold_bytes=" << cold_file_bytes << " packed_asi_bytes=" << packed_asi_bytes << " packed_scope=" << packed_scope
              << " ann_ram_MiB=" << std::setprecision(2) << (ann.index_ram_bytes() / (1024.0 * 1024.0))
              << " total_B_per_slot=" << std::setprecision(1) << total_b
              << " ann_ret_top1=" << ret_top1 << "/" << facts.size() << " csr_hops=" << csr_hops << "/" << csr_expected
              << " room_leaks=" << room_leaks << " scored_disallowed=" << scored_disallowed
              << " mincore_pages=(total=" << total_cold_pages << ",before_mean=" << (res_before_sum / static_cast<double>(kBenchN))
              << ",after_mean=" << (res_after_sum / static_cast<double>(kBenchN)) << ")"
              << " majflt_delta=" << majflt_delta << " minflt_delta=" << minflt_delta
              << " io_rchar_delta=" << rchar_delta << " io_read_bytes_delta=" << rbytes_delta
              << " ann_warm_p50_ms=" << std::setprecision(2) << st_aw.p50 << " (iqr=" << st_aw.iqr << ",ci=[" << st_aw.ci_lo << "," << st_aw.ci_hi << "])"
              << " lin_warm_p50_ms=" << st_lw.p50 << " (iqr=" << st_lw.iqr << ")"
              << " ann_cold_p50_ms=" << st_ac.p50 << " (iqr=" << st_ac.iqr << ",ci=[" << st_ac.ci_lo << "," << st_ac.ci_hi << "])"
              << " lin_cold_p50_ms=" << st_lc.p50 << " (iqr=" << st_lc.iqr << ")"
              << " mf_qa=" << mf_qa << "/" << facts.size() << " equal_rag_qa=" << rag_qa << "/" << facts.size()
              << " rag_mean_text_toks=" << std::setprecision(1) << (static_cast<double>(rag_toks_sum) / facts.size()) << "\n"
              << "TELEMETRY_POST tag=" << tag << " loadavg=\"" << read_loadavg() << "\" cpu_mhz=" << read_cpu_mhz() << "\n" << std::flush;

    auto write_tstats = [&](const char *name, const TimingStats &st) {
        json_out << ",\"" << name << "\":{\"p25\":" << st.p25 << ",\"p50\":" << st.p50 << ",\"p75\":" << st.p75
                 << ",\"iqr\":" << st.iqr << ",\"p95\":" << st.p95 << ",\"p50_ci95\":[" << st.ci_lo << "," << st.ci_hi << "]}";
    };
    json_out << "{\"tag\":\"" << tag << "\",\"slots\":" << total_slots << ",\"needles\":" << facts.size()
             << ",\"cold_bytes\":" << cold_file_bytes << ",\"packed_asi_bytes\":" << packed_asi_bytes << ",\"packed_scope\":\"" << packed_scope << "\""
             << ",\"total_b_per_slot\":" << total_b << ",\"ann_ret_top1\":" << ret_top1 << ",\"csr_hops\":" << csr_hops
             << ",\"room_leaks\":" << room_leaks << ",\"scored_disallowed\":" << scored_disallowed
             << ",\"mincore\":{\"total_pages\":" << total_cold_pages << ",\"before_mean\":" << (res_before_sum / static_cast<double>(kBenchN))
             << ",\"after_mean\":" << (res_after_sum / static_cast<double>(kBenchN)) << "}"
             << ",\"majflt_delta\":" << majflt_delta << ",\"minflt_delta\":" << minflt_delta
             << ",\"io_rchar_delta\":" << rchar_delta << ",\"io_read_bytes_delta\":" << rbytes_delta << ",\"vmswap_kib\":" << vmswap_kb
             << ",\"ann_warm_p50_ms\":" << st_aw.p50 << ",\"lin_warm_p50_ms\":" << st_lw.p50
             << ",\"ann_cold_p50_ms\":" << st_ac.p50 << ",\"lin_cold_p50_ms\":" << st_lc.p50;
    write_tstats("ann_warm_stats", st_aw); write_tstats("lin_warm_stats", st_lw);
    write_tstats("ann_cold_stats", st_ac); write_tstats("lin_cold_stats", st_lc);
    json_out << ",\"raw_timings_ms\":{\"ann_warm\":"; write_double_array(json_out, ann_warm_ms);
    json_out << ",\"lin_warm\":"; write_double_array(json_out, lin_warm_ms);
    json_out << ",\"ann_cold\":"; write_double_array(json_out, ann_cold_ms);
    json_out << ",\"lin_cold\":"; write_double_array(json_out, lin_cold_ms);
    json_out << "},\"mf_qa\":" << mf_qa << ",\"equal_rag_qa\":" << rag_qa << "}";
}

int main() {
    cpu_set_t cpuset; CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        int ncores = CPU_COUNT(&cpuset);
        if (ncores > 0) sched_setaffinity(0, sizeof(cpuset), &cpuset);
        std::cout << "TELEMETRY_CPU affinity_cores=" << ncores << " protocol=randomized_counterbalanced_40trials\n";
    }
    std::string sha_pre = sha256_file_hex(kModelPath);
    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    if (asi_mf_bridge_load(kBridge256Path, &br, err, sizeof(err)) != 0 || !br) return 1;
    auto codebooks = load_codebooks(kCodebooksPath);
    const Codebook *cb_proto = nullptr;
    for (const auto &cb : codebooks) if (cb.name == "PROTO_1x16") cb_proto = &cb;
    if (!cb_proto) return 1;

    Engine eng; if (!eng.open(kModelPath)) return 1;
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

    AsiMfSubwordAdapter adapter; adapter.init(eng.tok, eng.E_vocab, eng.cfg.hidden_size, eng.cfg.vocab_size);
    std::ostringstream j1, j2;
    run_tier(eng, br, cb_proto, adapter, mu, 100000u, 100, 1, "100k", j1);
    run_tier(eng, br, cb_proto, adapter, mu, 1000000u, 50, 2, "1m", j2);
    std::string sha_post = sha256_file_hex(kModelPath);
    std::cout << "MODEL_0x02_SHA256 pre=" << sha_pre << " post=" << sha_post << "\n";

    std::ofstream jfs("/home/ticket/workspaces/memory-fabric/paper/g2_scale_100k_1m_v2.json");
    jfs << "{\n  \"run_id\": \"G2-SCALE-100K-1M-V2-20261213\",\n"
        << "  \"timing_protocol\": \"randomized_counterbalanced_40trials_per_tier\",\n"
        << "  \"model_sha256_pre\": \"" << sha_pre << "\",\n  \"model_sha256_post\": \"" << sha_post << "\",\n"
        << "  \"tiers\": [\n    " << j1.str() << ",\n    " << j2.str() << "\n  ]\n}\n";

    asi_mf_bridge_free(br);
    return 0;
}
