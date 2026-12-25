#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static std::string to_lower_str(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool is_word_char(unsigned char c) { return std::isalnum(c) != 0; }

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

struct Fact {
    std::string mem_text;
    std::string question;
    std::string answer;
};

static std::vector<Fact> build_facts() {
    return {
        {"Project Albatross vault code is TOPAZ-7419.\n", "What is Project Albatross vault code?", "TOPAZ-7419"},
        {"Station Borealis backup port is 8342.\n", "What is Station Borealis backup port?", "8342"},
        {"Node Cygnus operates from Reykjavik.\n", "Where does Node Cygnus operate from?", "Reykjavik"},
        {"Reactor Draco cooldown takes 19 minutes.\n", "How many minutes does Reactor Draco cooldown take?", "19"},
        {"Module Eridan badge ID is ONYX-5183.\n", "What is Module Eridan badge ID?", "ONYX-5183"},
        {"Cluster Fornax listens on port 6291.\n", "What port does Cluster Fornax listen on?", "6291"},
        {"Relay Hydra is located in Bergen.\n", "Where is Relay Hydra located?", "Bergen"},
        {"Turbine Lynx startup takes 27 minutes.\n", "How many minutes does Turbine Lynx startup take?", "27"},
        {"Outpost Orion key tag is GARNET-3904.\n", "What is Outpost Orion key tag?", "GARNET-3904"},
        {"Gateway Pavo routes through port 4718.\n", "What port does Gateway Pavo route through?", "4718"},
        {"Archive Perseus sits in Tallinn.\n", "Where does Archive Perseus sit?", "Tallinn"},
        {"Sensor Taurus cycle takes 33 minutes.\n", "How many minutes does Sensor Taurus cycle take?", "33"},
        {"Vault Vela override code is JADE-6825.\n", "What is Vault Vela override code?", "JADE-6825"},
        {"Beacon Volans runs on port 9154.\n", "What port does Beacon Volans run on?", "9154"},
        {"Depot Aquila is based in Ghent.\n", "Where is Depot Aquila based?", "Ghent"},
        {"Beacon Carina warmup takes 44 minutes.\n", "How many minutes does Beacon Carina warmup take?", "44"}
    };
}

static std::vector<int32_t> encode_str(LilaAsiTokenizer *tok, const std::string &s, uint32_t flags) {
    std::vector<int32_t> ids(2048);
    int32_t n = lila_asi_tok_encode(tok, s.data(), s.size(), flags, ids.data(), 2048);
    if (n <= 0) return {};
    ids.resize(static_cast<size_t>(n));
    return ids;
}

static std::string decode_ids(LilaAsiTokenizer *tok, const std::vector<int32_t> &ids) {
    if (ids.empty()) return "";
    std::string out(1024, '\0');
    int32_t n = lila_asi_tok_decode(tok, ids.data(), static_cast<uint32_t>(ids.size()), out.data(), out.size());
    if (n > 0) out.resize(static_cast<size_t>(n)); else out.clear();
    return out;
}

static std::string generate_from_logits(LilaAsiSession *sess, LilaAsiTokenizer *tok,
                                        uint32_t V, uint32_t pos, uint32_t max_ctx,
                                        std::vector<float> &logits, int max_gen = 16) {
    int32_t eos_id = lila_asi_tok_eos_id(tok);
    int32_t im_end_id = lila_asi_tok_find_id(tok, "<|im_end|>", 10);
    uint64_t rng = 42;
    std::vector<int32_t> gen;
    for (int s = 0; s < max_gen && pos + 1 < max_ctx; ++s) {
        int32_t nxt = lila_asi_sample(logits.data(), V, 0.0f, 1, 1.0f, &rng);
        if (nxt < 0 || nxt == eos_id || (im_end_id >= 0 && nxt == im_end_id)) break;
        gen.push_back(nxt);
        if (s + 1 < max_gen) {
            if (lila_asi_eval_token(sess, nxt, pos++, logits.data()) != 0) break;
        }
    }
    return decode_ids(tok, gen);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.asi> [qwen35|llama]\n";
        return 1;
    }
    const char *model_path = argv[1];
    std::string fmt = (argc >= 3) ? argv[2] : "qwen35";
    bool is_llama = (fmt == "llama");

    char err[512] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    if (!model) { std::cerr << "open failed: " << err << "\n"; return 1; }
    AsiV2ModelConfig cfg{};
    lila_asi_model_info(model, &cfg);
    uint32_t V = cfg.vocab_size, NL = cfg.n_layers, max_ctx = 1024;
    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    LilaAsiSession *sess = lila_asi_session_create(model, max_ctx, 4, err, sizeof(err));
    if (!tok || !sess) { std::cerr << "tok/sess failed: " << err << "\n"; return 1; }

    std::string prefix_str = is_llama
        ? "<|system|>\nYou are a concise assistant. Answer using only the facts below.</s>\n<|user|>\nFacts:\n"
        : "<|im_start|>system\nYou are a concise assistant. Answer using only the facts below.<|im_end|>\n<|im_start|>user\nFacts:\n";
    auto prefix_ids = encode_str(tok, prefix_str, LILA_ASI_TOK_ENCODE_SPECIALS);

    auto format_suffix = [&](const std::string &q) -> std::string {
        return is_llama
            ? ("Question: " + q + "\n</s>\n<|assistant|>\n")
            : ("Question: " + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
    };

    auto facts = build_facts();
    uint32_t N = static_cast<uint32_t>(facts.size());
    std::vector<std::vector<int32_t>> mem_ids(N), suf_ids(N);
    for (uint32_t i = 0; i < N; ++i) {
        mem_ids[i] = encode_str(tok, facts[i].mem_text, LILA_ASI_TOK_ENCODE_RAW);
        suf_ids[i] = encode_str(tok, format_suffix(facts[i].question), LILA_ASI_TOK_ENCODE_SPECIALS);
    }

    std::vector<float> logits_a(V), logits_b(V);
    uint32_t n_prefix = static_cast<uint32_t>(prefix_ids.size());
    lila_asi_session_reset(sess);
    if (lila_asi_eval_batch(sess, prefix_ids.data(), n_prefix, 0u, logits_a.data()) != 0 ||
        lila_asi_session_save_prefix(sess, n_prefix) != 0) {
        std::cerr << "prefix save failed\n";
        return 1;
    }

    /* 0. Verify no_mem == 0 */
    int no_mem_hits = 0;
    for (uint32_t i = 0; i < N; ++i) {
        lila_asi_session_restore_prefix(sess, nullptr);
        uint32_t pos = n_prefix;
        lila_asi_eval_batch(sess, suf_ids[i].data(), static_cast<uint32_t>(suf_ids[i].size()), pos, logits_a.data());
        pos += static_cast<uint32_t>(suf_ids[i].size());
        std::string ans = generate_from_logits(sess, tok, V, pos, max_ctx, logits_a);
        if (contains_word(ans, facts[i].answer)) no_mem_hits++;
    }
    std::cout << "G5_NO_MEM=" << no_mem_hits << "/" << N << " model_layers=" << NL << "\n" << std::flush;

    /* 1. Capture stamps at lowest split_layer needed (we can apply any <= cap_split!) */
    uint32_t cap_split = NL;
    std::vector<AsiStateStamp *> stamps(N, nullptr);
    double t_cap0 = now_ms();
    for (uint32_t i = 0; i < N; ++i) {
        if (lila_asi_stamp_capture(sess, prefix_ids.data(), static_cast<uint32_t>(prefix_ids.size()),
                                   mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                   cap_split, &stamps[i]) != 0) {
            std::cerr << "stamp_capture failed at " << i << "\n";
            return 1;
        }
    }
    double cap_ms = now_ms() - t_cap0;
    size_t avg_bytes = 0;
    for (uint32_t i = 0; i < N; ++i) avg_bytes += lila_asi_stamp_bytes(stamps[i]);
    avg_bytes /= N;
    std::cout << "G5_STAMP_CAPTURE n=" << N << " total_ms=" << std::fixed << std::setprecision(1) << cap_ms
              << " avg_kib_per_fact=" << (avg_bytes / 1024.0) << "\n" << std::flush;

    /* 2. Gate 1: K=1 Bit-Exact Parity vs Full TextRAG */
    double max_logit_diff = 0.0;
    int rag_k1 = 0, stp_k1 = 0;
    for (uint32_t i = 0; i < N; ++i) {
        lila_asi_session_restore_prefix(sess, nullptr);
        uint32_t pos = n_prefix;
        lila_asi_eval_batch(sess, mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()), pos, logits_a.data());
        pos += static_cast<uint32_t>(mem_ids[i].size());
        lila_asi_eval_batch(sess, suf_ids[i].data(), static_cast<uint32_t>(suf_ids[i].size()), pos, logits_a.data());
        pos += static_cast<uint32_t>(suf_ids[i].size());
        std::vector<float> first_logits_a = logits_a;
        std::string ans_a = generate_from_logits(sess, tok, V, pos, max_ctx, logits_a);
        if (contains_word(ans_a, facts[i].answer)) rag_k1++;

        lila_asi_session_restore_prefix(sess, nullptr);
        pos = n_prefix;
        const AsiStateStamp *s1[1] = {stamps[i]};
        lila_asi_stamp_apply(sess, s1, 1u, pos, NL, nullptr);
        pos += static_cast<uint32_t>(mem_ids[i].size());
        lila_asi_eval_batch(sess, suf_ids[i].data(), static_cast<uint32_t>(suf_ids[i].size()), pos, logits_b.data());
        pos += static_cast<uint32_t>(suf_ids[i].size());
        for (uint32_t v = 0; v < V; ++v) {
            double d = std::abs(static_cast<double>(first_logits_a[v]) - static_cast<double>(logits_b[v]));
            if (d > max_logit_diff) max_logit_diff = d;
        }
        std::string ans_b = generate_from_logits(sess, tok, V, pos, max_ctx, logits_b);
        if (contains_word(ans_b, facts[i].answer)) stp_k1++;
    }
    std::cout << "G5_K1_PARITY rag=" << rag_k1 << "/" << N << " stamp=" << stp_k1 << "/" << N
              << " max_first_logit_diff=" << std::scientific << std::setprecision(3) << max_logit_diff << std::fixed << "\n" << std::flush;

    /* Note: for Selective Refresh (split < NL), capture h_split at target split layers */
    std::vector<uint32_t> splits = {NL, (NL * 3u) / 4u, NL / 2u};
    std::vector<uint32_t> ks = {2u, 5u, 10u, 16u};

    for (uint32_t sp : splits) {
        std::vector<AsiStateStamp *> sp_stamps(N, nullptr);
        if (sp == NL) {
            sp_stamps = stamps;
        } else {
            for (uint32_t i = 0; i < N; ++i) {
                lila_asi_stamp_capture(sess, prefix_ids.data(), static_cast<uint32_t>(prefix_ids.size()),
                                       mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                       sp, &sp_stamps[i]);
            }
        }
        for (uint32_t K : ks) {
            int rag_hits = 0, stp_hits = 0;
            double rag_mem_ms = 0.0, stp_mem_ms = 0.0;
            uint32_t n_eval = 8u;
            std::vector<int> pos_hits(K, 0);
            for (uint32_t q = 0; q < n_eval; ++q) {
                std::vector<uint32_t> block_idx;
                block_idx.reserve(K);
                for (uint32_t k = 0; k < K; ++k) block_idx.push_back((q + k) % N);
                uint32_t query_pos_in_block = (q % K);
                if (query_pos_in_block > 0) std::swap(block_idx[0], block_idx[query_pos_in_block]);

                if (sp == NL) {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    std::vector<int32_t> cat_mem;
                    for (uint32_t id : block_idx) cat_mem.insert(cat_mem.end(), mem_ids[id].begin(), mem_ids[id].end());
                    double tm0 = now_ms();
                    lila_asi_eval_batch(sess, cat_mem.data(), static_cast<uint32_t>(cat_mem.size()), pos, logits_a.data());
                    rag_mem_ms += now_ms() - tm0;
                    pos += static_cast<uint32_t>(cat_mem.size());
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_a.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    std::string ans_a = generate_from_logits(sess, tok, V, pos, max_ctx, logits_a);
                    if (contains_word(ans_a, facts[q].answer)) rag_hits++;
                }

                lila_asi_session_restore_prefix(sess, nullptr);
                uint32_t pos = n_prefix;
                std::vector<const AsiStateStamp *> apply_vec;
                uint32_t mem_tok_cnt = 0;
                for (uint32_t id : block_idx) {
                    apply_vec.push_back(sp_stamps[id]);
                    mem_tok_cnt += static_cast<uint32_t>(mem_ids[id].size());
                }
                double ts0 = now_ms();
                lila_asi_stamp_apply(sess, apply_vec.data(), K, pos, sp, nullptr);
                stp_mem_ms += now_ms() - ts0;
                pos += mem_tok_cnt;
                lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_b.data());
                pos += static_cast<uint32_t>(suf_ids[q].size());
                std::string ans_b = generate_from_logits(sess, tok, V, pos, max_ctx, logits_b);
                if (contains_word(ans_b, facts[q].answer)) {
                    stp_hits++;
                    pos_hits[query_pos_in_block]++;
                }
            }
            if (sp == NL) {
                std::cout << "G5_SWEEP split=" << sp << "/" << NL << " K=" << K
                          << " rag=" << rag_hits << "/" << n_eval << " (" << std::setprecision(1) << (rag_mem_ms / n_eval) << " ms)"
                          << " stamp=" << stp_hits << "/" << n_eval << " (" << (stp_mem_ms / n_eval) << " ms)"
                          << " speedup=" << std::setprecision(2) << (rag_mem_ms / std::max(0.01, stp_mem_ms));
                if (K >= 5u) {
                    std::cout << " pos_hits=[";
                    for (uint32_t p = 0; p < K; ++p) std::cout << (p ? "," : "") << pos_hits[p];
                    std::cout << "]";
                }
                std::cout << "\n" << std::flush;
            } else {
                std::cout << "G5_SWEEP split=" << sp << "/" << NL << " K=" << K
                          << " stamp=" << stp_hits << "/" << n_eval << " (" << std::setprecision(1) << (stp_mem_ms / n_eval) << " ms)\n" << std::flush;
            }
        }
        if (sp != NL) {
            for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(sp_stamps[i]);
        }
    }

    for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(stamps[i]);
    lila_asi_session_free(sess);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
