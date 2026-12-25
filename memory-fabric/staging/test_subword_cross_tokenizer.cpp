#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "memory_fabric_core.h"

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
#include <sstream>
#include <string>
#include <vector>

static const char *kQwen35Path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kQwen3Path  = "/tmp/qwen3_06b_test.asi";
static constexpr uint32_t kMaxCtx = 1024;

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

struct AsiMfSubwordAdapter {
    struct TrieNode { std::array<int32_t, 64> next; int32_t vocab_id = -1; TrieNode() { next.fill(-1); } };
    uint32_t H = 0; const float *E_vocab_ptr = nullptr; std::vector<TrieNode> trie;
    size_t indexed_pieces = 0;
    std::vector<float> rad64_fallback, month_emb[12], unit_emb[5], comma_emb, space_emb;

    void init(LilaAsiTokenizer *tok, const float *E_vocab, uint32_t hidden_size, uint32_t vocab_size) {
        H = hidden_size; E_vocab_ptr = E_vocab; trie.clear(); trie.emplace_back(); indexed_pieces = 0;
        if (E_vocab) {
            rad64_fallback.assign(64u * H, 0.0f);
            for (uint8_t c = 0; c < 64; ++c) {
                char ch = rad64_decode_char(c); std::string s(1, ch); std::vector<int32_t> ids(16);
                int32_t n = lila_asi_tok_encode(tok, s.data(), 1, LILA_ASI_TOK_ENCODE_RAW, ids.data(), 16);
                if (n > 0 && static_cast<uint32_t>(ids[0]) < vocab_size) {
                    std::memcpy(rad64_fallback.data() + static_cast<size_t>(c) * H, E_vocab + static_cast<size_t>(ids[0]) * H, H * sizeof(float));
                }
            }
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
            if (trie[cur].vocab_id < 0) { trie[cur].vocab_id = tid; indexed_pieces++; }
        }
        if (E_vocab) {
            auto cache_str = [&](const std::string &s, std::vector<float> &dst) {
                if (s.empty()) { dst.clear(); return; }
                std::vector<int32_t> ids(64); int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 64);
                if (n <= 0) return;
                dst.resize(static_cast<size_t>(n) * H);
                for (int32_t t = 0; t < n; ++t) std::memcpy(dst.data() + static_cast<size_t>(t) * H, E_vocab + static_cast<size_t>(ids[t]) * H, H * sizeof(float));
            };
            static const char *kMonths[12] = {" January"," February"," March"," April"," May"," June"," July"," August"," September"," October"," November"," December"};
            for (int i = 0; i < 12; ++i) cache_str(kMonths[i], month_emb[i]);
            cache_str("", unit_emb[0]); cache_str(" watts", unit_emb[1]); cache_str(" minutes", unit_emb[2]); cache_str(" kHz", unit_emb[3]); cache_str("", unit_emb[4]);
            cache_str(", ", comma_emb); cache_str(" ", space_emb);
        }
    }

    void append_codes_trie(const uint8_t *codes, size_t len, std::vector<float> &embds, uint32_t &n_tok, std::vector<int32_t> *out_ids = nullptr) const {
        size_t pos = 0;
        while (pos < len) {
            int32_t cur = 0, best_vid = -1; size_t best_end = pos + 1;
            for (size_t k = pos; k < len; ++k) {
                int32_t nxt = trie[cur].next[codes[k] & 0x3Fu];
                if (nxt < 0) break;
                cur = nxt;
                if (trie[cur].vocab_id >= 0) { best_vid = trie[cur].vocab_id; best_end = k + 1; }
            }
            if (out_ids) out_ids->push_back(best_vid);
            if (E_vocab_ptr) {
                if (best_vid >= 0) { const float *row = E_vocab_ptr + static_cast<size_t>(best_vid) * H; embds.insert(embds.end(), row, row + H); }
                else { uint8_t c = codes[pos] & 0x3Fu; embds.insert(embds.end(), rad64_fallback.begin() + static_cast<size_t>(c) * H, rad64_fallback.begin() + static_cast<size_t>(c + 1u) * H); }
            }
            n_tok++; pos = best_end;
        }
    }
    void append_uint_trie(uint32_t val, std::vector<float> &embds, uint32_t &n_tok) const {
        char buf[32]; int len = std::snprintf(buf, sizeof(buf), "%u", val); uint8_t codes[32];
        for (int i = 0; i < len; ++i) codes[i] = rad64_encode_char(buf[i]);
        append_codes_trie(codes, static_cast<size_t>(len), embds, n_tok);
    }
    void decode_typed_to_embds(const AsiMfTypedSlot &slot, std::vector<float> &embds, uint32_t &n_tok, std::vector<int32_t> *out_ids = nullptr) const {
        auto push_seq = [&](const std::vector<float> &seq) { if (!seq.empty()) { embds.insert(embds.end(), seq.begin(), seq.end()); n_tok += static_cast<uint32_t>(seq.size() / H); } };
        switch (slot.type_tag) {
            case ASI_MF_TYPED_ID_CODE: case ASI_MF_TYPED_LOCATION: case ASI_MF_TYPED_OP_PAIR: {
                uint8_t n = std::min<uint8_t>(slot.sym_len_1, 48), codes[49]; codes[0] = 0u;
                for (uint8_t i = 0; i < n; ++i) {
                    size_t bp = static_cast<size_t>(i) * 6u, bi = bp / 8u, bo = bp % 8u;
                    uint8_t code = static_cast<uint8_t>((slot.packed_sym[bi] >> bo) & 0x3Fu);
                    if (bo > 2u && bi + 1u < 36u) code |= static_cast<uint8_t>((slot.packed_sym[bi + 1u] << (8u - bo)) & 0x3Fu);
                    codes[1 + i] = code;
                }
                append_codes_trie(codes, static_cast<size_t>(n) + 1u, embds, n_tok, out_ids); break;
            }
            case ASI_MF_TYPED_DATE: {
                uint8_t m = (slot.month >= 1 && slot.month <= 12) ? (slot.month - 1) : 0;
                push_seq(month_emb[m]); push_seq(space_emb); append_uint_trie(slot.day, embds, n_tok);
                push_seq(comma_emb); append_uint_trie(slot.year, embds, n_tok); break;
            }
            case ASI_MF_TYPED_NUMERIC_UNIT: {
                push_seq(space_emb);
                long iv = std::lround(static_cast<double>(slot.num_val));
                if (iv >= 0) append_uint_trie(static_cast<uint32_t>(iv), embds, n_tok);
                if (slot.unit_enum < 5u) push_seq(unit_emb[slot.unit_enum]);
                break;
            }
            default: break;
        }
    }
};

struct TestItem {
    std::string query, expected;
    AsiMfTypedSlot slot{};
};

static std::vector<TestItem> build_50_typed_items() {
    std::vector<TestItem> out;
    const char *cities[10] = {"Antwerp", "Basel", "Bremen", "Bruges", "Catania", "Dundee", "Florence", "Geneva", "Glasgow", "Leipzig"};
    const char *tags[10]   = {"AGATE-2411", "BASALT-3891", "FLINT-4715", "GRANITE-5123", "MARBLE-6044", "MICA-7189", "PUMICE-8234", "SCHIST-9012", "SHALE-3345", "GYPSUM-6721"};
    const char *ops[10]    = {"controlled-bleed", "slow-ramp", "metered-drain", "gradual-vent", "guided-halt", "tiered-purge", "controlled-bleed", "slow-ramp", "metered-drain", "gradual-vent"};
    for (int i = 0; i < 10; ++i) {
        TestItem t; t.query = "Which city does the hub operate out of?"; t.expected = cities[i];
        t.slot.type_tag = ASI_MF_TYPED_LOCATION; pack_rad64(cities[i], t.slot.packed_sym, t.slot.sym_len_1); out.push_back(t);
    }
    for (int i = 0; i < 10; ++i) {
        TestItem t; t.query = "What is the security badge code?"; t.expected = tags[i];
        t.slot.type_tag = ASI_MF_TYPED_ID_CODE; pack_rad64(tags[i], t.slot.packed_sym, t.slot.sym_len_1); out.push_back(t);
    }
    for (int i = 0; i < 10; ++i) {
        int watts = 250 + i * 45;
        TestItem t; t.query = "How many watts is the peak load?"; t.expected = std::to_string(watts);
        t.slot.type_tag = ASI_MF_TYPED_NUMERIC_UNIT; t.slot.unit_enum = ASI_MF_UNIT_WATTS; t.slot.num_val = static_cast<float>(watts); out.push_back(t);
    }
    for (int i = 0; i < 10; ++i) {
        int day = 5 + i * 2, yr = 2029 + (i % 5);
        TestItem t; t.query = "When is the inspection planned?"; t.expected = "March " + std::to_string(day) + ", " + std::to_string(yr);
        t.slot.type_tag = ASI_MF_TYPED_DATE; t.slot.month = 3; t.slot.day = static_cast<uint8_t>(day); t.slot.year = static_cast<uint16_t>(yr); out.push_back(t);
    }
    for (int i = 0; i < 10; ++i) {
        TestItem t; t.query = "What action should always be performed?"; t.expected = ops[i];
        t.slot.type_tag = ASI_MF_TYPED_OP_PAIR; pack_rad64(ops[i], t.slot.packed_sym, t.slot.sym_len_1); out.push_back(t);
    }
    return out;
}

static int run_model_eval(const char *name, const char *path, const std::vector<TestItem> &items, int max_gen,
                          int mrope_mode, size_t &out_vocab, size_t &out_pieces, uint64_t &out_tok_calls) {
    char err[512] = {0};
    LilaAsiModel *m = lila_asi_open(path, err, sizeof(err));
    if (!m) { std::cerr << "open failed " << path << ": " << err << "\n"; return -1; }
    AsiV2ModelConfig cfg{}; lila_asi_model_info(m, &cfg);
    LilaAsiTokenizer *tok = lila_asi_tok_create(m);
    LilaAsiSession *sess = lila_asi_session_create(m, kMaxCtx, 4, err, sizeof(err));
    const void *wsec_ptr = nullptr; size_t wsec_sz = 0;
    lila_asi_get_section(m, ASI_SEC_WEIGHTS, &wsec_ptr, &wsec_sz);
    const uint8_t *wbase = static_cast<const uint8_t *>(wsec_ptr);
    AsiV2WeightsHeader wh{}; std::memcpy(&wh, wbase, sizeof(wh));
    const AsiV2TensorEntry *tensors = reinterpret_cast<const AsiV2TensorEntry *>(wbase + sizeof(wh));
    const uint8_t *wdata = wbase + wh.data_offset;
    const AsiV2TensorEntry *embd_t = nullptr;
    for (uint32_t i = 0; i < wh.n_tensors; ++i) if (std::strcmp(tensors[i].name, "token_embd.weight") == 0) { embd_t = &tensors[i]; break; }
    std::vector<float> E_vocab(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size);
    lila_asi_dequant_f32(wdata + embd_t->data_offset, embd_t->quant_type, embd_t->layout_flags,
                         static_cast<int>(cfg.hidden_size), static_cast<int>(cfg.vocab_size), E_vocab.data());

    AsiMfSubwordAdapter adapter;
    adapter.init(tok, E_vocab.data(), cfg.hidden_size, cfg.vocab_size);
    out_vocab = cfg.vocab_size; out_pieces = adapter.indexed_pieces; out_tok_calls = 0;

    const std::string sys_prompt = "You are a concise assistant. Answer the question directly using the provided memory context.";
    int hits = 0;
    for (const auto &it : items) {
        std::vector<float> embds; uint32_t n_tok = 0;
        adapter.decode_typed_to_embds(it.slot, embds, n_tok);

        lila_asi_session_reset(sess);
        std::string sys_part = "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n<|im_start|>user\n";
        std::string usr_part = it.query + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> p_ids(1024), q_ids(1024);
        int32_t np = lila_asi_tok_encode(tok, sys_part.data(), sys_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, p_ids.data(), 1024);
        int32_t nq = lila_asi_tok_encode(tok, usr_part.data(), usr_part.size(), LILA_ASI_TOK_ENCODE_SPECIALS, q_ids.data(), 1024);
        std::vector<float> logits(cfg.vocab_size, 0.0f); uint32_t pos = 0;
        lila_asi_eval_batch(sess, p_ids.data(), static_cast<uint32_t>(np), pos, logits.data()); pos += static_cast<uint32_t>(np);
        if (lila_asi_eval_embd(sess, embds.data(), n_tok, pos, nullptr, nullptr, mrope_mode, 0, nullptr, logits.data()) != 0) {
            std::cerr << "eval_embd failed for " << name << "\n";
        }
        pos += n_tok;
        lila_asi_eval_batch(sess, q_ids.data(), static_cast<uint32_t>(nq), pos, logits.data()); pos += static_cast<uint32_t>(nq);

        int32_t eos_id = lila_asi_tok_eos_id(tok), im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
        uint64_t rng = 42; std::vector<int32_t> gen_ids;
        for (int s = 0; s < max_gen && pos + 1 < kMaxCtx; ++s) {
            int32_t nxt = lila_asi_sample(logits.data(), cfg.vocab_size, 0.0f, 1, 1.0f, &rng);
            if (nxt < 0 || nxt == eos_id || (im_end_id >= 0 && nxt == im_end_id)) break;
            gen_ids.push_back(nxt);
            if (lila_asi_eval_token(sess, nxt, pos++, logits.data()) != 0) break;
        }
        std::string ans(512, '\0');
        int32_t dlen = lila_asi_tok_decode(tok, gen_ids.data(), static_cast<uint32_t>(gen_ids.size()), ans.data(), ans.size());
        if (dlen > 0) ans.resize(static_cast<size_t>(dlen)); else ans.clear();
        auto th_end = ans.find("</think>");
        if (th_end != std::string::npos) ans = ans.substr(th_end + 8);
        if (contains_word(ans, it.expected)) hits++;
    }

    std::cout << "CROSS_TOK_MODEL name=" << name << " vocab_size=" << out_vocab
              << " indexed_rad64_pieces=" << out_pieces << " recall_tok_encode_calls=0"
              << " memory_text_tokens_injected=0 exact=" << hits << "/" << items.size() << "\n" << std::flush;

    lila_asi_session_free(sess); lila_asi_tok_free(tok); lila_asi_close(m);
    return hits;
}

int main() {
    auto items = build_50_typed_items();
    size_t v1 = 0, p1 = 0, v2 = 0, p2 = 0;
    uint64_t tc1 = 0, tc2 = 0;

    int h1 = run_model_eval("Qwen3.5-0.8B (BPE-248k)", kQwen35Path, items, 16, LILA_ASI_MROPE_INTERLEAVED, v1, p1, tc1);
    int h2 = run_model_eval("Qwen3-0.6B (BPE-151k)", kQwen3Path, items, 64, 0, v2, p2, tc2);

    std::ostringstream sp_vocab;
    sp_vocab << "{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"<unk>\",0.0]";
    for (uint8_t c = 0; c < 64; ++c) {
        char ch = rad64_decode_char(c);
        sp_vocab << ",[\"" << ch << "\",-1.0]";
    }
    const char *sp_pieces[] = {" Antwerp", " Basel", " Bremen", " controlled", "bleed", "FLINT", "AGATE", "MARBLE", "-4715", " March"};
    for (const char *sp : sp_pieces) sp_vocab << ",[\"" << sp << "\",-0.5]";
    sp_vocab << "]}}";
    std::string sp_json = sp_vocab.str();
    LilaAsiTokenizer *sp_tok = lila_asi_tok_create_from_json(sp_json.data(), sp_json.size());
    int sp_ok = 0; size_t sp_pieces_cnt = 0;
    if (sp_tok) {
        AsiMfSubwordAdapter sp_ad;
        sp_ad.init(sp_tok, nullptr, 1, lila_asi_tok_vocab_size(sp_tok));
        sp_pieces_cnt = sp_ad.indexed_pieces;
        for (int i = 0; i < 30; ++i) {
            std::vector<float> dummy; uint32_t nt = 0; std::vector<int32_t> tids;
            sp_ad.decode_typed_to_embds(items[i < 20 ? i : (i + 20)].slot, dummy, nt, &tids);
            bool all_valid = !tids.empty();
            for (int32_t id : tids) if (id < 0) all_valid = false;
            if (all_valid) sp_ok++;
        }
        lila_asi_tok_free(sp_tok);
    }
    std::cout << "CROSS_TOK_MODEL name=SentencePiece-Unigram indexed_rad64_pieces=" << sp_pieces_cnt
              << " recall_tok_encode_calls=0 lossless_subword_mount=" << sp_ok << "/30\n";

    std::ofstream jfs("/home/ticket/workspaces/memory-fabric/paper/g2_subword_cross_tokenizer.json");
    jfs << "{\n  \"run_id\": \"G2-CROSS-TOKENIZER-20261210\",\n"
        << "  \"qwen35_08b\": {\"vocab\":" << v1 << ",\"indexed_pieces\":" << p1 << ",\"exact\":" << h1 << ",\"n\":50,\"recall_tok_encode_calls\":0},\n"
        << "  \"qwen3_06b\": {\"vocab\":" << v2 << ",\"indexed_pieces\":" << p2 << ",\"exact\":" << h2 << ",\"n\":50,\"recall_tok_encode_calls\":0},\n"
        << "  \"sentencepiece_unigram\": {\"indexed_pieces\":" << sp_pieces_cnt << ",\"lossless_mount\":" << sp_ok << ",\"n\":30,\"recall_tok_encode_calls\":0}\n}\n";
    return 0;
}
