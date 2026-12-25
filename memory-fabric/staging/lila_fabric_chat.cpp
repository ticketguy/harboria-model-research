#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"
#include "memory_fabric_ember_pipeline.h"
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
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

static const char *kDefaultModelPath = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kDefaultBridgePath = "/home/ticket/workspaces/memory-fabric/staging/build/bridges/bridge_L1_r256.asibrg";
static const char *kDefaultCodebooksPath = "/home/ticket/workspaces/memory-fabric/staging/build/g2_codebooks.bin";
static const char *kDefaultBankPath = "/tmp/lila_fabric_chat.mf";
static constexpr uint32_t kMaxCtx = 1024;
static constexpr int64_t kLobbyTtlNs = 300LL * 1000000000LL;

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

static std::string hex32(const uint8_t h[32]) {
    static const char *hex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) { out[i * 2] = hex[(h[i] >> 4) & 0xF]; out[i * 2 + 1] = hex[h[i] & 0xF]; }
    return out;
}

static int64_t now_epoch_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

static std::string trim_str(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) a++;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
    return s.substr(a, b - a);
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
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

static const char *typed_tag_name(const AsiMfTypedSlot &s) {
    switch (s.type_tag) {
        case ASI_MF_TYPED_ID_CODE: return (s.unit_enum == 1) ? "FACT" : "ID_CODE";
        case ASI_MF_TYPED_NUMERIC_UNIT: return "NUMERIC_UNIT";
        case ASI_MF_TYPED_DATE: return "DATE";
        case ASI_MF_TYPED_LOCATION: return "LOCATION";
        case ASI_MF_TYPED_OP_PAIR: return "OP_PAIR";
        default: return "PROTO_ONLY";
    }
}

static const char *life_name(uint32_t life) {
    switch (life) {
        case ASI_MF_LIFE_ACTIVE: return "ACTIVE";
        case ASI_MF_LIFE_DORMANT: return "DORMANT";
        case ASI_MF_LIFE_ARCHIVED: return "ARCHIVED";
        case ASI_MF_LIFE_DEPRECATED: return "DEPRECATED";
        case ASI_MF_LIFE_SUPERSEDED: return "SUPERSEDED";
        default: return "UNKNOWN";
    }
}

static const char *conf_status_name(uint32_t st) {
    switch (st) {
        case ASI_MF_CONF_OPEN: return "OPEN";
        case ASI_MF_CONF_INVESTIGATING: return "INVESTIGATING";
        case ASI_MF_CONF_RESOLVED: return "RESOLVED";
        case ASI_MF_CONF_ACCEPTED_BOTH: return "ACCEPTED_BOTH";
        case ASI_MF_CONF_SUPERSEDED: return "SUPERSEDED";
        default: return "UNKNOWN";
    }
}

static const char *mode_name(ember_mf::PromotionMode m) {
    switch (m) {
        case ember_mf::PromotionMode::AUTOMATIC: return "automatic";
        case ember_mf::PromotionMode::CONSENSUS: return "consensus";
        case ember_mf::PromotionMode::HUMAN: return "human";
        case ember_mf::PromotionMode::HYBRID: return "hybrid";
        default: return "unknown";
    }
}

static bool parse_date_val(const std::string &val, AsiMfTypedSlot &slot) {
    static const char *kMonths[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    for (uint8_t m = 0; m < 12; ++m) {
        std::string mstr = std::string(kMonths[m]) + " ";
        auto pm = val.find(mstr);
        if (pm != std::string::npos) {
            size_t dstart = pm + mstr.size(), dend = dstart;
            while (dend < val.size() && std::isdigit(static_cast<unsigned char>(val[dend]))) dend++;
            if (dend > dstart && dend + 2 < val.size() && val[dend] == ',' && val[dend + 1] == ' ') {
                size_t ystart = dend + 2, yend = ystart;
                while (yend < val.size() && std::isdigit(static_cast<unsigned char>(val[yend]))) yend++;
                if (yend - ystart == 4) {
                    std::memset(&slot, 0, sizeof(slot));
                    slot.type_tag = ASI_MF_TYPED_DATE;
                    slot.month = static_cast<uint8_t>(m + 1);
                    slot.day = static_cast<uint8_t>(std::stoi(val.substr(dstart, dend - dstart)));
                    slot.year = static_cast<uint16_t>(std::stoi(val.substr(ystart, 4)));
                    return true;
                }
            }
        }
    }
    return false;
}

static bool parse_numeric_unit_val(const std::string &val, AsiMfTypedSlot &slot) {
    std::string low = to_lower_str(val);
    uint8_t unit = ASI_MF_UNIT_NONE;
    if (low.find("watt") != std::string::npos) unit = ASI_MF_UNIT_WATTS;
    else if (low.find("minute") != std::string::npos) unit = ASI_MF_UNIT_MINUTES;
    else if (low.find("khz") != std::string::npos) unit = ASI_MF_UNIT_KHZ;
    else if (low.find("port") != std::string::npos) unit = ASI_MF_UNIT_PORT;
    else return false;

    size_t s = 0;
    while (s < val.size() && !std::isdigit(static_cast<unsigned char>(val[s]))) s++;
    size_t e = s;
    while (e < val.size() && (std::isdigit(static_cast<unsigned char>(val[e])) || val[e] == '.')) e++;
    if (s < e) {
        std::memset(&slot, 0, sizeof(slot));
        slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT;
        slot.unit_enum = unit;
        slot.num_val = std::stof(val.substr(s, e - s));
        return true;
    }
    return false;
}

static AsiMfTypedSlot encode_typed_value(const std::string &val_raw) {
    AsiMfTypedSlot s{}; std::memset(&s, 0, sizeof(s));
    std::string val = trim_str(val_raw);
    while (!val.empty() && (val.back() == '.' || val.back() == '!' || val.back() == '"')) val.pop_back();
    val = trim_str(val);
    if (val.empty()) return s;

    if (parse_date_val(val, s)) return s;
    if (parse_numeric_unit_val(val, s)) return s;

    bool has_dash = false, has_up = false, has_dig = false, has_sp = false;
    for (char ch : val) {
        if (ch == '-') has_dash = true;
        if (ch == ' ') has_sp = true;
        if (std::isupper(static_cast<unsigned char>(ch))) has_up = true;
        if (std::isdigit(static_cast<unsigned char>(ch))) has_dig = true;
    }
    s.type_tag = ASI_MF_TYPED_ID_CODE;
    s.unit_enum = (has_dash && has_up && has_dig && !has_sp) ? 0 : 1; /* ID_CODE vs General FACT */
    pack_rad64(val, s.packed_sym, s.sym_len_1);
    return s;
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
    std::vector<double> v(256, 0.0);
    for (size_t i = 0; i + 3 <= clean.size(); ++i) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t j = 0; j < 3; ++j) { h ^= static_cast<unsigned char>(clean[i + j]); h *= 1099511628211ULL; }
        uint32_t idx = static_cast<uint32_t>(h % 256u);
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
        "my", "our", "hey", "lila", "remember", "please", "tell", "me"
    };
    std::string trimmed;
    for (unsigned char c : piece) if (std::isalnum(c) || c == '-') trimmed.push_back(static_cast<char>(std::tolower(c)));
    if (trimmed.empty()) return true;
    return kStop.count(trimmed) > 0;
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

struct Engine {
    LilaAsiModel *model = nullptr; LilaAsiSession *sess = nullptr; LilaAsiTokenizer *tok = nullptr;
    AsiV2ModelConfig cfg{}; DualSeqCapture cap{};
    std::vector<float> dummy_logits, E_vocab;
    uint64_t prompt_tok_encode_calls = 0;
    uint64_t recall_mem_tok_encode_calls = 0;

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
                    std::vector<double> &k_entity, std::vector<float> &out_l1_seq, uint32_t &out_l1_tokens) {
        cap.l1_tokens = 0; cap.l22_tokens = 0;
        lila_asi_session_reset(sess);
        std::vector<int32_t> ids(256);
        prompt_tok_encode_calls++;
        int32_t n = lila_asi_tok_encode(tok, text.data(), text.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        if (n > 0) lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        uint32_t nt = cap.l22_tokens;
        std::vector<double> k_base(1024, 0.0);
        k_entity.assign(1024, 0.0);
        uint32_t ent_cnt = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            const float *r = cap.l22_seq.data() + static_cast<size_t>(t) * 1024u;
            for (uint32_t d = 0; d < 1024u; ++d) k_base[d] += r[d];
            std::string piece(64, '\0');
            int32_t plen = (t < static_cast<uint32_t>(n)) ? lila_asi_tok_decode(tok, &ids[t], 1, piece.data(), piece.size()) : 0;
            if (plen > 0) piece.resize(static_cast<size_t>(plen)); else piece.clear();
            if (!is_stop_piece(piece)) { for (uint32_t d = 0; d < 1024u; ++d) k_entity[d] += r[d]; ent_cnt++; }
        }
        if (nt > 0) { double inv = 1.0 / nt; for (double &x : k_base) x *= inv; }
        if (ent_cnt > 0) { double inv = 1.0 / ent_cnt; for (double &x : k_entity) x *= inv; } else k_entity = k_base;
        l2_norm(k_base); l2_norm(k_entity);
        if (mu) {
            k_entity = center_norm(k_entity, *mu);
            std::vector<double> ent768(k_entity.begin(), k_entity.begin() + 768);
            l2_norm(ent768);
            std::vector<double> tri256 = build_trigram_vec(text);
            const double w_ent = std::sqrt(0.55), w_tri = std::sqrt(0.45);
            for (size_t d = 0; d < 768; ++d) k_entity[d] = w_ent * ent768[d];
            for (size_t d = 0; d < 256; ++d) k_entity[768 + d] = w_tri * tri256[d];
            l2_norm(k_entity);
        }
        out_l1_seq = cap.l1_seq; out_l1_tokens = cap.l1_tokens;
    }

    std::string generate(const std::string &sys_prompt, const std::string &user_question,
                         const float *mem_embds, uint32_t n_mem_tokens, int max_gen = 48) {
        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = user_question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> p_ids(1024), q_ids(1024);
        prompt_tok_encode_calls++;
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 1024);
        prompt_tok_encode_calls++;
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
        std::string out(1024, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, gen_ids.data(), static_cast<uint32_t>(gen_ids.size()), out.data(), out.size());
        if (dlen > 0) out.resize(static_cast<size_t>(dlen)); else out.clear();
        return trim_str(out);
    }
};

struct Codebook {
    std::string name; uint32_t mode = 0, n_stages = 0, k_per_stage = 0, sub_dim = 0, bits_per_pos = 0;
    std::vector<float> centroids;
};
static std::vector<Codebook> load_codebooks(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Failed to open codebooks: " << path << "\n"; std::exit(1); }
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
    std::vector<float> prefix_id_emb, prefix_fact_emb, prefix_loc_emb, prefix_op_emb, prefix_date_emb, prefix_num_emb, prefix_port_emb, suffix_emb;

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
        cache_str("\nIdentifier:", prefix_id_emb); cache_str("\nFact:", prefix_fact_emb);
        cache_str("\nLocation:", prefix_loc_emb); cache_str("\nAction:", prefix_op_emb);
        cache_str("\nDate:", prefix_date_emb); cache_str("\nValue:", prefix_num_emb);
        cache_str("\nPort:", prefix_port_emb); cache_str(".\n", suffix_emb);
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
                if (slot.type_tag == ASI_MF_TYPED_ID_CODE) push_seq(slot.unit_enum == 1 ? prefix_fact_emb : prefix_id_emb);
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

static uint64_t file_size_bytes(const char *path) {
    struct stat st{};
    if (stat(path, &st) == 0) return static_cast<uint64_t>(st.st_size);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = kDefaultModelPath;
    const char *bridge_path = kDefaultBridgePath;
    const char *codebooks_path = kDefaultCodebooksPath;
    std::string bank_path = kDefaultBankPath;
    bool fresh = false;
    double threshold = 3.60;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "--bank") == 0 && i + 1 < argc) bank_path = argv[++i];
        else if (std::strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) threshold = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--fresh") == 0) fresh = true;
    }

    std::string sha_model = sha256_file_hex(model_path);
    char err[512] = {0};
    AsiMfReadoutBridge *br = nullptr;
    if (asi_mf_bridge_load(bridge_path, &br, err, sizeof(err)) != 0 || !br) {
        std::cerr << "Failed to load bridge: " << err << "\n"; return 1;
    }
    auto codebooks = load_codebooks(codebooks_path);
    const Codebook *cb_proto_ptr = nullptr;
    for (const auto &cb : codebooks) if (cb.name == "PROTO_1x16") cb_proto_ptr = &cb;
    if (!cb_proto_ptr) { std::cerr << "PROTO_1x16 codebook missing\n"; return 1; }
    Codebook cb_proto = *cb_proto_ptr;

    Engine eng;
    if (!eng.open(model_path)) return 1;

    std::vector<std::string> anchors = {
        "The weather station recorded normal pressure.", "Engineers inspected the hydraulic pump.",
        "Every ledger entry requires a digest.", "The botanical conservatory maintains ferns.",
        "Cargo vessel Meridian departed at dawn.", "Diagnostic telemetry showed nominal voltage.",
        "In Kyoto the ceramic museum opens at nine.", "Water freezes at zero degrees Celsius."
    };
    std::vector<double> mu(1024, 0.0);
    for (const auto &a : anchors) {
        std::vector<double> ke; std::vector<float> l1; uint32_t nt = 0;
        eng.encode_seq(a, nullptr, ke, l1, nt);
        for (size_t d = 0; d < 1024; ++d) mu[d] += ke[d];
    }
    for (double &x : mu) x /= static_cast<double>(anchors.size());

    AsiMfSubwordAdapter adapter;
    adapter.init(eng.tok, eng.E_vocab, eng.cfg.hidden_size, eng.cfg.vocab_size);

    AsiMfContext *ctx = nullptr;
    if (!fresh && file_size_bytes(bank_path.c_str()) > 0) {
        if (asi_mf_load_asi_v2(bank_path.c_str(), &ctx, err, sizeof(err)) != 0 || !ctx) {
            std::cerr << "Failed to cold-reload bank " << bank_path << ": " << err << "\n";
            return 1;
        }
        uint32_t rel_k = 0, rel_d = 0; const float *rel_cb = nullptr;
        if (asi_mf_get_proto_codebook(ctx, &rel_k, &rel_d, &rel_cb) == 0 && rel_cb && rel_k > 0) {
            cb_proto.k_per_stage = rel_k; cb_proto.sub_dim = rel_d;
            cb_proto.centroids.assign(rel_cb, rel_cb + static_cast<size_t>(rel_k) * rel_d);
        } else {
            asi_mf_set_proto_codebook(ctx, cb_proto.k_per_stage, cb_proto.sub_dim, cb_proto.centroids.data());
        }
        uint32_t n_slots = 0, n_fail = 0, dk = 0, dv = 0;
        asi_mf_get_dims(ctx, &n_slots, &n_fail, &dk, &dv);
        uint8_t bsha[32] = {0}; asi_mf_bank_sha256(ctx, bsha);
        std::cout << "[COLD_RELOAD] bank=" << bank_path << " slots=" << n_slots
                  << " lobby_decisions=" << asi_mf_get_lobby_decision_count(ctx)
                  << " conflict_decisions=" << asi_mf_get_conflict_decision_count(ctx)
                  << " bytes=" << file_size_bytes(bank_path.c_str())
                  << " bank_sha256=" << hex32(bsha).substr(0, 16) << "...\n";
    } else {
        ctx = asi_mf_create(4096u, 1024u, 8u, 8u, 256u);
        if (!ctx) return 1;
        asi_mf_set_proto_codebook(ctx, cb_proto.k_per_stage, cb_proto.sub_dim, cb_proto.centroids.data());
        std::cout << "[FRESH_BANK] bank=" << bank_path << " capacity=4096 threshold=" << std::fixed << std::setprecision(2) << threshold << "\n";
    }

    ember_mf::EmberLobbyBoard lobby_proj(ASI_MF_ROOM_PROJECT), lobby_pers(ASI_MF_ROOM_PERSONAL);
    ember_mf::PromotionMode active_mode = ember_mf::PromotionMode::AUTOMATIC;
    ember_mf::PromotionPolicy active_policy;
    ember_mf::EmberPromotionEngine promo_engine(active_mode, active_policy);
    std::vector<ember_mf::EmberProposal> pending_proposals;
    int32_t next_prop_id = 1;

    uint32_t active_room = ASI_MF_ROOM_PROJECT;
    auto room_name = [](uint32_t r) -> const char * { return (r == ASI_MF_ROOM_PERSONAL) ? "personal" : "project"; };
    auto active_lobby = [&]() -> ember_mf::EmberLobbyBoard & {
        return (active_room == ASI_MF_ROOM_PERSONAL) ? lobby_pers : lobby_proj;
    };

    const std::string mem_sys_prompt = "You are Lila, a helpful and concise assistant. Answer the user's question directly in one short sentence using any provided memory context.";
    const std::string chat_sys_prompt = "You are Lila, a friendly and concise assistant. Reply naturally in one short sentence.";

    std::cout << "Lila Ember+Fabric Terminal (0x02 SHA=" << sha_model.substr(0, 12)
              << "..., room=" << room_name(active_room) << ", mode=" << mode_name(active_mode)
              << ", threshold=" << threshold << ")\n"
              << "Natural turns recall LTM or stage in ephemeral Lobby; use /propose to submit to PromotionEngine, or /help.\n" << std::flush;

    bool is_tty = (isatty(STDIN_FILENO) != 0);

    auto commit_and_pack_proposal = [&](ember_mf::EmberProposal &prop, int32_t conflict_peer_slot, bool force_human) {
        auto t0 = std::chrono::steady_clock::now();
        int64_t ts_ns = now_epoch_ns();
        int32_t sid = -1;
        ember_mf::PromotionDecision dec;

        if (force_human) {
            ember_mf::PromotionPolicy hp = active_policy;
            hp.require_evidence = false; hp.min_confidence = 0.0; hp.trusted_agents.clear();
            ember_mf::EmberPromotionEngine tmp(ember_mf::PromotionMode::AUTOMATIC, hp);
            int rc = tmp.submit(ctx, prop, ts_ns, sid, &dec);
            if (rc < 0) {
                std::cout << "[ERR_PERSIST rc=" << rc << " stage=human_promote path=" << bank_path << " — NOT saved]\n" << std::flush;
                return false;
            }
        } else {
            int rc = promo_engine.submit(ctx, prop, ts_ns, sid, &dec);
            if (rc < 0) {
                std::cout << "[ERR_PERSIST rc=" << rc << " stage=submit path=" << bank_path << " — NOT saved]\n" << std::flush;
                return false;
            }
            if (rc == 1) {
                bool found = false;
                for (auto &pp : pending_proposals) if (pp.proposal_id == prop.proposal_id) { pp = prop; found = true; break; }
                if (!found) pending_proposals.push_back(prop);
                std::cout << "[PROMOTION_HOLD prop=#" << prop.proposal_id << " mode=" << mode_name(active_mode)
                          << " agent=" << prop.agent_id << " reason=" << (dec.reasons.empty() ? "held" : dec.reasons[0]) << "]\n" << std::flush;
                return false;
            }
        }

        uint32_t conf_id = 0;
        bool opened_conflict = false;
        if (conflict_peer_slot >= 0 && conflict_peer_slot != sid) {
            int crc = ember_mf::EmberConflictManager::open_conflict(
                ctx, conflict_peer_slot, sid, "lila_ember_chat", "semantic_similarity_overlap", ts_ns, &conf_id);
            if (crc == 0) opened_conflict = true;
        }

        uint8_t bsha[32]{}; uint32_t integrity_flag = 0;
        int rc_a = asi_mf_audit_integrity(ctx, 1, bsha, &integrity_flag);
        int rc_w = asi_mf_pack_asi_v2(ctx, bank_path.c_str(), 0);
        if (rc_a != 0 || rc_w != 0) {
            std::cout << "[ERR_PERSIST rc=" << (rc_w != 0 ? rc_w : rc_a) << " stage=pack_asi_v2 path=" << bank_path << " — NOT saved]\n" << std::flush;
            return false;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[PROMOTED slot=#" << sid << " prop=#" << prop.proposal_id << " room=" << room_name(prop.room_id)
                  << " typed=" << typed_tag_name(prop.typed_slot)
                  << " lobby_decisions=" << asi_mf_get_lobby_decision_count(ctx)
                  << " conflict_decisions=" << asi_mf_get_conflict_decision_count(ctx)
                  << " integrity=" << (integrity_flag == 0 ? "OK" : "MISMATCH")
                  << " bank_sha=" << hex32(bsha).substr(0, 12) << "..."
                  << " receipts=" << asi_mf_receipt_count(ctx)
                  << " bytes=" << file_size_bytes(bank_path.c_str())
                  << " " << std::fixed << std::setprecision(1) << ms << "ms]\n" << std::flush;
        if (opened_conflict) {
            int32_t a = std::min(conflict_peer_slot, sid), b = std::max(conflict_peer_slot, sid);
            std::cout << "[CONFLICT_OPEN conf=#" << conf_id << " slot_a=#" << a << " slot_b=#" << b
                      << " — use /resolve " << conf_id << " <loser> <winner> to reconcile]\n" << std::flush;
        }
        return true;
    };

    auto recall_ltm = [&](const std::string &q, bool inject_memory, int32_t &out_slot, double &out_score, double &best_raw_score) -> std::string {
        out_slot = -1; out_score = 0.0; best_raw_score = -1.0;
        std::vector<float> embds; uint32_t n_tok = 0;
        if (inject_memory) {
            std::vector<double> qk; std::vector<float> ql1; uint32_t qnt = 0;
            eng.encode_seq(q, &mu, qk, ql1, qnt);
            int32_t out_idx[4] = {-1}; double out_sc[4] = {0.0}; double vb[8] = {0.0}; uint32_t oc = 0;
            if (asi_mf_recall(ctx, qk.data(), (1u << active_room), (1u << ASI_MF_SCOPE_AGENT),
                              1000, 0, 1, 0.0, 0.50, 0.0, 1u, out_idx, out_sc, vb, &oc) == 0 && oc > 0) {
                best_raw_score = out_sc[0];
                if (out_sc[0] >= threshold) {
                    out_slot = out_idx[0]; out_score = out_sc[0];
                    uint32_t nt = 0; const uint16_t *cp = nullptr;
                    if (asi_mf_slot_get_proto_codes(ctx, out_slot, &nt, &cp) == 0 && nt > 0) {
                        std::vector<double> recon; decode_codebook_codes(cb_proto, cp, nt, recon);
                        std::vector<float> pe; decode_varlen(br, recon.data(), nt, pe);
                        embds.insert(embds.end(), pe.begin(), pe.end()); n_tok += nt;
                    }
                    AsiMfTypedSlot ts{};
                    if (asi_mf_slot_get_typed(ctx, out_slot, &ts) == 0) adapter.decode_typed_to_embds(ts, embds, n_tok);
                }
            }
            if (out_slot < 0) return "";
        }
        return eng.generate(mem_sys_prompt, q, embds.empty() ? nullptr : embds.data(), n_tok, 48);
    };

    auto print_evidence = [&](int32_t sid, double score, double best_raw, uint64_t d_mem_enc, uint64_t d_pr_enc, double ms) {
        if (sid < 0) {
            std::cout << "  [EVIDENCE] no_match (best_score=" << std::fixed << std::setprecision(3) << best_raw
                      << " < threshold=" << threshold << ") room=" << room_name(active_room)
                      << " mem_text_toks=0 mem_tok_encode=" << d_mem_enc
                      << " prompt_tok_encode=" << d_pr_enc << " (" << std::setprecision(1) << ms << "ms)\n" << std::flush;
            return;
        }
        uint32_t fl = 0, rm = 0, sc = 0, ella = 0, life = 0;
        double conf = 0.0, dec = 0.0, fur = 0.0; int32_t acc = 0; int64_t last_ns = 0;
        asi_mf_get_slot_epistemic(ctx, sid, &fl, &rm, &sc, &conf, &dec, &acc, &last_ns, &ella, &fur);
        asi_mf_get_slot_lifecycle(ctx, sid, &life);
        uint8_t bsha[32] = {0}; asi_mf_bank_sha256(ctx, bsha);
        std::cout << "  [EVIDENCE] slot=#" << sid << " room=" << room_name(rm) << " life=" << life_name(life)
                  << " conf=" << std::fixed << std::setprecision(2) << conf << " acc=" << acc
                  << " score=" << std::setprecision(3) << score << " (cos~" << std::setprecision(2) << (score / 10.0) << ")"
                  << " receipts=" << asi_mf_receipt_count(ctx)
                  << " bank_sha=" << hex32(bsha).substr(0, 12) << "..."
                  << " mem_text_toks=0 mem_tok_encode=" << d_mem_enc
                  << " prompt_tok_encode=" << d_pr_enc
                  << " (" << std::setprecision(1) << ms << "ms)\n" << std::flush;
    };

    std::string line;
    while (true) {
        if (is_tty) std::cout << "you(" << room_name(active_room) << ")> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        line = trim_str(line);
        if (line.empty()) continue;
        if (!is_tty) std::cout << "you(" << room_name(active_room) << ")> " << line << "\n";

        uint64_t m0 = eng.recall_mem_tok_encode_calls, p0 = eng.prompt_tok_encode_calls;

        if (line == "/quit" || line == "/exit") break;
        if (line == "/help") {
            std::cout << "Commands: /propose [@agent] <text> | <value>  |  /corroborate <prop_id> <agent>  |  /promote <prop_id>\n"
                      << "          /mode <auto|consensus|hybrid|human>  |  /lobby  |  /conflicts  |  /resolve <id> <loser> <winner>\n"
                      << "          /ask <q>  |  /compare <q>  |  /room <project|personal>  |  /evidence  |  /receipts  |  /stats  |  /quit\n";
            continue;
        }
        if (line.rfind("/room ", 0) == 0) {
            std::string r = to_lower_str(trim_str(line.substr(6)));
            active_room = (r == "personal") ? ASI_MF_ROOM_PERSONAL : ASI_MF_ROOM_PROJECT;
            std::cout << "[ROOM active=" << room_name(active_room) << "]\n" << std::flush;
            continue;
        }
        if (line.rfind("/mode ", 0) == 0) {
            std::string m = to_lower_str(trim_str(line.substr(6)));
            if (m == "human") active_mode = ember_mf::PromotionMode::HUMAN;
            else if (m == "consensus") active_mode = ember_mf::PromotionMode::CONSENSUS;
            else if (m == "hybrid") active_mode = ember_mf::PromotionMode::HYBRID;
            else active_mode = ember_mf::PromotionMode::AUTOMATIC;
            promo_engine.set_mode(active_mode);
            std::cout << "[MODE promotion=" << mode_name(active_mode) << "]\n" << std::flush;
            continue;
        }
        if (line == "/lobby") {
            active_lobby().expire(now_epoch_ns(), kLobbyTtlNs);
            std::cout << "[LOBBY room=" << room_name(active_room) << " posts=" << active_lobby().size()
                      << " pending_proposals=" << pending_proposals.size() << "]\n";
            for (const auto &pp : pending_proposals) {
                if (pp.status == ember_mf::ProposalStatus::PENDING) {
                    std::cout << "  prop=#" << pp.proposal_id << " room=" << room_name(pp.room_id)
                              << " agent=" << pp.agent_id << " ev=" << pp.evidence.size()
                              << " conf=" << std::fixed << std::setprecision(2) << pp.confidence << "\n";
                }
            }
            std::cout << std::flush;
            continue;
        }
        if (line == "/conflicts") {
            uint32_t nc = asi_mf_get_conflict_decision_count(ctx);
            std::cout << "[CONFLICTS total=" << nc << "]\n";
            for (uint32_t i = 0; i < nc; ++i) {
                AsiMfConflictDecision cd{};
                if (asi_mf_get_conflict_decision(ctx, i, &cd) == 0) {
                    std::cout << "  conflict#" << cd.decision_id << " slot_a=#" << cd.slot_a
                              << " slot_b=#" << cd.slot_b << " status=" << conf_status_name(cd.status)
                              << " winner=#" << cd.winner_slot << "\n";
                }
            }
            std::cout << std::flush;
            continue;
        }
        if (line.rfind("/resolve ", 0) == 0) {
            std::istringstream iss(line.substr(9));
            uint32_t cid = 0; int32_t loser = -1, winner = -1;
            if (!(iss >> cid >> loser >> winner) || loser < 0 || winner < 0) {
                std::cout << "[ERR] usage: /resolve <conf_id> <loser_slot> <winner_slot>\n" << std::flush;
                continue;
            }
            if (ember_mf::EmberConflictManager::resolve_supersede(ctx, cid, loser, winner, "human_operator", "manual_reconcile", now_epoch_ns()) != 0) {
                std::cout << "[ERR_RESOLVE conf=#" << cid << "]\n" << std::flush;
                continue;
            }
            uint8_t bsha[32]{}; uint32_t integrity_flag = 0;
            asi_mf_audit_integrity(ctx, 1, bsha, &integrity_flag);
            if (asi_mf_pack_asi_v2(ctx, bank_path.c_str(), 0) != 0) {
                std::cout << "[ERR_PERSIST stage=resolve path=" << bank_path << " — NOT saved]\n" << std::flush;
                continue;
            }
            std::cout << "[RESOLVED conf=#" << cid << " winner=#" << winner << " loser=#" << loser
                      << " status=RESOLVED integrity=" << (integrity_flag == 0 ? "OK" : "MISMATCH") << "]\n" << std::flush;
            continue;
        }
        if (line.rfind("/propose ", 0) == 0) {
            std::string body = trim_str(line.substr(9));
            std::string agent_id = "agent-user";
            if (!body.empty() && body[0] == '@') {
                auto sp = body.find(' ');
                if (sp != std::string::npos) {
                    agent_id = trim_str(body.substr(1, sp - 1));
                    body = trim_str(body.substr(sp + 1));
                }
            }
            std::string fact_text = body, val_text = body;
            auto bar = body.find('|');
            if (bar != std::string::npos) {
                fact_text = trim_str(body.substr(0, bar));
                val_text = trim_str(body.substr(bar + 1));
            }
            std::vector<double> ke; std::vector<float> l1; uint32_t l1_tok = 0;
            eng.encode_seq(fact_text, &mu, ke, l1, l1_tok);

            int32_t recall_idx[4] = {-1}; double recall_sc[4] = {0.0}; double vb[8] = {0.0}; uint32_t oc = 0;
            int rrc = asi_mf_recall(ctx, ke.data(), (1u << active_room), (1u << ASI_MF_SCOPE_AGENT),
                                    1000, 0, 1, 0.0, 0.50, 0.0, 1u, recall_idx, recall_sc, vb, &oc);
            if (rrc == 0 && oc > 0 && recall_sc[0] >= 8.20) {
                std::cout << "[DUPLICATE_SKIP matches_slot=#" << recall_idx[0]
                          << " score=" << std::fixed << std::setprecision(3) << recall_sc[0]
                          << " — already in Memory Fabric]\n" << std::flush;
                continue;
            }
            int32_t conflict_peer = (rrc == 0 && oc > 0 && recall_sc[0] >= 5.20) ? recall_idx[0] : -1;

            ember_mf::EmberProposal prop;
            prop.proposal_id = next_prop_id++;
            prop.room_id = active_room;
            prop.scope_id = ASI_MF_SCOPE_AGENT;
            prop.agent_id = agent_id;
            prop.confidence = 0.95;
            prop.k_vec = ke;
            prop.v_vec.assign(8, 0.0);
            if (l1_tok > 0) {
                std::vector<double> pv; project_varlen(br, l1.data(), l1_tok, pv);
                encode_codebook_slot(cb_proto, pv.data(), l1_tok, prop.proto_codes);
            }
            prop.typed_slot = encode_typed_value(val_text);
            prop.evidence.push_back(ember_mf::EmberEvidence::make_sealed(agent_id, "terminal_propose", "prop_" + std::to_string(prop.proposal_id)));
            commit_and_pack_proposal(prop, conflict_peer, false);
            continue;
        }
        if (line.rfind("/corroborate ", 0) == 0) {
            std::istringstream iss(line.substr(13));
            int32_t pid = -1; std::string agent;
            if (!(iss >> pid >> agent) || pid <= 0 || agent.empty()) {
                std::cout << "[ERR] usage: /corroborate <prop_id> <agent_id>\n" << std::flush;
                continue;
            }
            ember_mf::EmberProposal *target = nullptr;
            for (auto &pp : pending_proposals) if (pp.proposal_id == pid) { target = &pp; break; }
            if (!target || target->status != ember_mf::ProposalStatus::PENDING) {
                std::cout << "[ERR] pending proposal #" << pid << " not found\n" << std::flush;
                continue;
            }
            bool dup_agent = (target->agent_id == agent);
            for (const auto &ev : target->evidence) if (ev.agent_id == agent) dup_agent = true;
            if (dup_agent) {
                std::cout << "[CORROBORATE_REJECTED prop=#" << pid << " agent=" << agent << " reason=self_corroboration_not_allowed]\n" << std::flush;
                continue;
            }
            target->evidence.push_back(ember_mf::EmberEvidence::make_sealed(agent, "corroboration", "prop_" + std::to_string(pid)));
            commit_and_pack_proposal(*target, -1, false);
            continue;
        }
        if (line.rfind("/promote ", 0) == 0) {
            int32_t pid = std::atoi(line.substr(9).c_str());
            ember_mf::EmberProposal *target = nullptr;
            for (auto &pp : pending_proposals) if (pp.proposal_id == pid) { target = &pp; break; }
            if (!target || target->status != ember_mf::ProposalStatus::PENDING) {
                std::cout << "[ERR] pending proposal #" << pid << " not found\n" << std::flush;
                continue;
            }
            commit_and_pack_proposal(*target, -1, true);
            continue;
        }
        if (line == "/stats") {
            uint32_t n_slots = 0, n_fail = 0, dk = 0, dv = 0;
            asi_mf_get_dims(ctx, &n_slots, &n_fail, &dk, &dv);
            uint8_t bsha[32] = {0}; asi_mf_bank_sha256(ctx, bsha);
            std::cout << "[STATS slots=" << n_slots
                      << " lobby_posts=" << active_lobby().size()
                      << " lobby_decisions=" << asi_mf_get_lobby_decision_count(ctx)
                      << " conflict_decisions=" << asi_mf_get_conflict_decision_count(ctx)
                      << " receipts=" << asi_mf_receipt_count(ctx)
                      << " bank_bytes=" << file_size_bytes(bank_path.c_str())
                      << " bank_sha256=" << hex32(bsha).substr(0, 16) << "... 0x02_sha=" << sha_model.substr(0, 16)
                      << "... mem_tok_encode_total=" << eng.recall_mem_tok_encode_calls
                      << " prompt_tok_encode_total=" << eng.prompt_tok_encode_calls << "]\n" << std::flush;
            continue;
        }
        if (line == "/evidence") {
            uint32_t n_slots = 0, n_fail = 0, dk = 0, dv = 0, integrity_flag = 0;
            asi_mf_get_dims(ctx, &n_slots, &n_fail, &dk, &dv);
            uint8_t bsha[32] = {0};
            asi_mf_audit_integrity(ctx, 0, bsha, &integrity_flag);
            uint32_t n_lob = asi_mf_get_lobby_decision_count(ctx);
            uint32_t n_conf = asi_mf_get_conflict_decision_count(ctx);
            std::cout << "[AUDIT slots=" << n_slots << " integrity=" << (integrity_flag == 0 ? "OK" : "MISMATCH")
                      << " lobby_decisions=" << n_lob << " conflict_decisions=" << n_conf
                      << " receipts=" << asi_mf_receipt_count(ctx)
                      << " bank_sha256=" << hex32(bsha).substr(0, 16) << "...]\n";
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t fl = 0, rm = 0, sc = 0, ella = 0, life = 0;
                double conf = 0.0, dec = 0.0, fur = 0.0; int32_t acc = 0; int64_t last_ns = 0;
                asi_mf_get_slot_epistemic(ctx, static_cast<int32_t>(i), &fl, &rm, &sc, &conf, &dec, &acc, &last_ns, &ella, &fur);
                asi_mf_get_slot_lifecycle(ctx, static_cast<int32_t>(i), &life);
                AsiMfTypedSlot ts{}; asi_mf_slot_get_typed(ctx, static_cast<int32_t>(i), &ts);
                std::cout << "  slot=#" << i << " room=" << room_name(rm) << " life=" << life_name(life)
                          << " typed=" << typed_tag_name(ts) << " conf=" << std::fixed << std::setprecision(2) << conf
                          << " acc=" << acc << "\n";
            }
            for (uint32_t i = 0; i < n_lob; ++i) {
                AsiMfLobbyDecision ld{};
                if (asi_mf_get_lobby_decision(ctx, i, &ld) == 0) {
                    std::cout << "  lobby#" << ld.decision_id << " promoted_slot=#" << ld.promoted_slot_id
                              << " room=" << room_name(ld.room_id) << " corr=" << ld.corroborations << "\n";
                }
            }
            for (uint32_t i = 0; i < n_conf; ++i) {
                AsiMfConflictDecision cd{};
                if (asi_mf_get_conflict_decision(ctx, i, &cd) == 0) {
                    std::cout << "  conflict#" << cd.decision_id << " slot_a=#" << cd.slot_a
                              << " slot_b=#" << cd.slot_b << " status=" << conf_status_name(cd.status)
                              << " winner=#" << cd.winner_slot << "\n";
                }
            }
            std::cout << std::flush;
            continue;
        }
        if (line == "/receipts") {
            AsiMfReceipt rbuf[16]{};
            uint64_t total_r = asi_mf_receipt_count(ctx);
            uint64_t after = (total_r > 10u) ? (total_r - 10u) : 0u;
            uint32_t got = asi_mf_read_receipts(ctx, after, rbuf, 10u);
            std::cout << "[RECEIPTS total=" << total_r << " showing=" << got << "]\n";
            for (uint32_t i = 0; i < got; ++i) {
                std::cout << "  seq=" << rbuf[i].seq_no << " dom=" << rbuf[i].domain_id
                          << " op=" << rbuf[i].op_code << " slot=" << rbuf[i].slot_id
                          << " room=" << rbuf[i].room_id << " bank_sha=" << hex32(rbuf[i].bank_sha256).substr(0, 12) << "...\n";
            }
            std::cout << std::flush;
            continue;
        }
        if (line == "/reset") {
            asi_mf_destroy(ctx);
            std::remove(bank_path.c_str());
            ctx = asi_mf_create(4096u, 1024u, 8u, 8u, 256u);
            asi_mf_set_proto_codebook(ctx, cb_proto.k_per_stage, cb_proto.sub_dim, cb_proto.centroids.data());
            pending_proposals.clear();
            std::cout << "[RESET bank cleared]\n" << std::flush;
            continue;
        }
        if (line.rfind("/compare ", 0) == 0) {
            std::string q = trim_str(line.substr(9));
            int32_t sid = -1, s0 = -1; double sc = 0.0, sc0 = 0.0, raw = -1.0, raw0 = -1.0;
            std::string a_mf = recall_ltm(q, true, sid, sc, raw);
            if (sid < 0) a_mf = "I don't have a stored memory about that in the '" + std::string(room_name(active_room)) + "' room.";
            std::string a_nm = recall_ltm(q, false, s0, sc0, raw0);
            std::cout << "lila[MF, slot=#" << sid << ", mem_text_toks=0, mem_tok_encode=" << (eng.recall_mem_tok_encode_calls - m0) << "]> " << a_mf << "\n"
                      << "lila[NO_MEM]> " << a_nm << "\n" << std::flush;
            continue;
        }
        if (line.rfind("/ask ", 0) == 0) {
            std::string q = trim_str(line.substr(5));
            auto t0 = std::chrono::steady_clock::now();
            int32_t sid = -1; double sc = 0.0, raw = -1.0;
            std::string ans = recall_ltm(q, true, sid, sc, raw);
            if (sid < 0) ans = "I don't have a stored memory about that in the '" + std::string(room_name(active_room)) + "' room.";
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "lila> " << ans << "\n";
            print_evidence(sid, sc, raw, eng.recall_mem_tok_encode_calls - m0, eng.prompt_tok_encode_calls - p0, ms);
            continue;
        }

        // Natural turn: recall LTM above threshold; otherwise stage in ephemeral Lobby (0B written to .mf)
        auto t0 = std::chrono::steady_clock::now();
        int64_t ts_ns = now_epoch_ns();
        active_lobby().expire(ts_ns, kLobbyTtlNs);
        int32_t sid = -1; double sc = 0.0, raw = -1.0;
        std::string ans = recall_ltm(line, true, sid, sc, raw);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (sid >= 0) {
            std::cout << "lila> " << ans << "\n";
            print_evidence(sid, sc, raw, eng.recall_mem_tok_encode_calls - m0, eng.prompt_tok_encode_calls - p0, ms);
        } else {
            std::vector<double> dummy_k(1024, 0.0);
            int32_t pid = active_lobby().publish("user", "tty", active_room, ember_mf::LobbyPostKind::DISCOVERY, line, dummy_k, ts_ns);
            std::string reply = eng.generate(chat_sys_prompt, line, nullptr, 0, 48);
            std::cout << "lila> " << reply << "\n"
                      << "  [LOBBY post=#" << pid << " room=" << room_name(active_room)
                      << " ephemeral=true ltm_written=0B best_ltm_score=" << std::fixed << std::setprecision(3) << raw
                      << " mem_tok_encode=" << (eng.recall_mem_tok_encode_calls - m0)
                      << " prompt_tok_encode=" << (eng.prompt_tok_encode_calls - p0) << "]\n" << std::flush;
        }
    }

    asi_mf_pack_asi_v2(ctx, bank_path.c_str(), 0);
    asi_mf_destroy(ctx);
    asi_mf_bridge_free(br);
    return 0;
}
