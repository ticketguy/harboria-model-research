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

static std::string strip_think(std::string s) {
    while (true) {
        size_t a = s.find("<think>");
        if (a == std::string::npos) break;
        size_t b = s.find("</think>", a);
        if (b == std::string::npos) break;
        s.erase(a, (b + 8) - a);
    }
    return s;
}

static bool is_word_char(unsigned char c) { return std::isalnum(c) != 0; }

static bool contains_word(const std::string &hay_raw, const std::string &needle) {
    if (needle.empty()) return false;
    std::string h = to_lower_str(strip_think(hay_raw));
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
                                        std::vector<float> &logits, int max_gen) {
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
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.asi> <qwen35|qwen3|llama> <flush|blend|quant>\n";
        return 1;
    }
    const char *model_path = argv[1];
    std::string fmt = argv[2];
    std::string mode = argv[3];
    bool is_llama = (fmt == "llama");
    int max_gen = (fmt == "qwen3") ? 64 : 16;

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
    uint32_t n_prefix = static_cast<uint32_t>(prefix_ids.size());

    auto format_suffix = [&](const std::string &q) -> std::string {
        if (is_llama) return "Question: " + q + "\n</s>\n<|assistant|>\n";
        return "Question: " + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    };

    auto facts = build_facts();
    uint32_t N = static_cast<uint32_t>(facts.size());
    std::vector<std::vector<int32_t>> mem_ids(N), suf_ids(N);
    for (uint32_t i = 0; i < N; ++i) {
        mem_ids[i] = encode_str(tok, facts[i].mem_text, LILA_ASI_TOK_ENCODE_RAW);
        suf_ids[i] = encode_str(tok, format_suffix(facts[i].question), LILA_ASI_TOK_ENCODE_SPECIALS);
    }

    std::vector<float> logits_a(V), logits_b(V);
    lila_asi_session_reset(sess);
    if (lila_asi_eval_batch(sess, prefix_ids.data(), n_prefix, 0u, logits_a.data()) != 0 ||
        lila_asi_session_save_prefix(sess, n_prefix) != 0) {
        std::cerr << "prefix save failed\n";
        return 1;
    }

    std::cout << "=== MODEL=" << model_path << " FMT=" << fmt << " MODE=" << mode
              << " NL=" << NL << " max_gen=" << max_gen << " ===\n" << std::flush;

    if (mode == "flush") {
        std::vector<AsiStateStamp *> stamps(N, nullptr);
        for (uint32_t i = 0; i < N; ++i) {
            if (lila_asi_stamp_capture(sess, prefix_ids.data(), n_prefix,
                                       mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                       NL, &stamps[i]) != 0) {
                std::cerr << "stamp_capture failed at " << i << "\n";
                return 1;
            }
        }
        auto sep1_ids = encode_str(tok, "\n", LILA_ASI_TOK_ENCODE_RAW);
        auto sep2_ids = encode_str(tok, "\n---\n", LILA_ASI_TOK_ENCODE_RAW);

        std::vector<uint32_t> ks = {1u, 2u, 5u, 10u, 16u};
        for (uint32_t K : ks) {
            uint32_t n_eval = (K <= 2u) ? 16u : 8u;
            int rag_hits = 0, raw_hits = 0, sep1_hits = 0, sep2_hits = 0;
            double rag_ms = 0.0, raw_ms = 0.0, sep1_ms = 0.0, sep2_ms = 0.0;

            for (uint32_t q = 0; q < n_eval; ++q) {
                std::vector<uint32_t> block_idx;
                for (uint32_t k = 0; k < K; ++k) block_idx.push_back((q + k) % N);
                uint32_t qp = (q % K);
                if (qp > 0) std::swap(block_idx[0], block_idx[qp]);

                // 1. Text-RAG
                {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    std::vector<int32_t> cat_mem;
                    for (uint32_t id : block_idx) cat_mem.insert(cat_mem.end(), mem_ids[id].begin(), mem_ids[id].end());
                    double t0 = now_ms();
                    lila_asi_eval_batch(sess, cat_mem.data(), static_cast<uint32_t>(cat_mem.size()), pos, logits_a.data());
                    rag_ms += now_ms() - t0;
                    pos += static_cast<uint32_t>(cat_mem.size());
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_a.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_a, max_gen), facts[q].answer)) rag_hits++;
                }

                // 2. Raw Stamp
                {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    std::vector<const AsiStateStamp *> vec;
                    uint32_t mem_cnt = 0;
                    for (uint32_t id : block_idx) { vec.push_back(stamps[id]); mem_cnt += static_cast<uint32_t>(mem_ids[id].size()); }
                    double t0 = now_ms();
                    lila_asi_stamp_apply(sess, vec.data(), K, pos, NL, nullptr);
                    raw_ms += now_ms() - t0;
                    pos += mem_cnt;
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_b.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_b, max_gen), facts[q].answer)) raw_hits++;
                }

                // 3. Flush with "\n"
                auto run_flush = [&](const std::vector<int32_t> &sep, double &acc_ms, int &acc_hits) {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    double t0 = now_ms();
                    for (uint32_t k = 0; k < K; ++k) {
                        const AsiStateStamp *s1[1] = {stamps[block_idx[k]]};
                        lila_asi_stamp_apply(sess, s1, 1u, pos, NL, nullptr);
                        pos += static_cast<uint32_t>(mem_ids[block_idx[k]].size());
                        if (k + 1u < K && !sep.empty()) {
                            lila_asi_eval_batch(sess, sep.data(), static_cast<uint32_t>(sep.size()), pos, logits_b.data());
                            pos += static_cast<uint32_t>(sep.size());
                        }
                    }
                    acc_ms += now_ms() - t0;
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_b.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_b, max_gen), facts[q].answer)) acc_hits++;
                };
                run_flush(sep1_ids, sep1_ms, sep1_hits);
                run_flush(sep2_ids, sep2_ms, sep2_hits);
            }
            std::cout << "FLUSH K=" << K
                      << " rag=" << rag_hits << "/" << n_eval << " (" << std::fixed << std::setprecision(1) << (rag_ms / n_eval) << " ms)"
                      << " raw=" << raw_hits << "/" << n_eval << " (" << (raw_ms / n_eval) << " ms, " << std::setprecision(2) << (rag_ms / std::max(0.01, raw_ms)) << "x)"
                      << " sep_nl=" << sep1_hits << "/" << n_eval << " (" << std::setprecision(1) << (sep1_ms / n_eval) << " ms, " << std::setprecision(2) << (rag_ms / std::max(0.01, sep1_ms)) << "x)"
                      << " sep_dash=" << sep2_hits << "/" << n_eval << " (" << std::setprecision(1) << (sep2_ms / n_eval) << " ms, " << std::setprecision(2) << (rag_ms / std::max(0.01, sep2_ms)) << "x)\n" << std::flush;
        }
        for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(stamps[i]);
    } else if (mode == "blend") {
        std::vector<AsiStateStamp *> stamps(N, nullptr);
        for (uint32_t i = 0; i < N; ++i) {
            if (lila_asi_stamp_capture(sess, prefix_ids.data(), n_prefix,
                                       mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                       NL, &stamps[i]) != 0) {
                std::cerr << "stamp_capture failed at " << i << "\n";
                return 1;
            }
        }
        std::vector<uint32_t> ks = {5u, 10u, 16u};
        for (uint32_t K : ks) {
            uint32_t n_eval = 8u;
            int rag_hits = 0, b15_hits = 0;
            double rag_ms = 0.0, b15_ms = 0.0;
            for (uint32_t q = 0; q < n_eval; ++q) {
                std::vector<uint32_t> block_idx;
                for (uint32_t k = 0; k < K; ++k) block_idx.push_back((q + k) % N);
                uint32_t qp = (q % K);
                if (qp > 0) std::swap(block_idx[0], block_idx[qp]);

                {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    std::vector<int32_t> cat_mem;
                    for (uint32_t id : block_idx) cat_mem.insert(cat_mem.end(), mem_ids[id].begin(), mem_ids[id].end());
                    double t0 = now_ms();
                    lila_asi_eval_batch(sess, cat_mem.data(), static_cast<uint32_t>(cat_mem.size()), pos, logits_a.data());
                    rag_ms += now_ms() - t0;
                    pos += static_cast<uint32_t>(cat_mem.size());
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_a.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_a, max_gen), facts[q].answer)) rag_hits++;
                }

                {
                    lila_asi_session_restore_prefix(sess, nullptr);
                    uint32_t pos = n_prefix;
                    std::vector<const AsiStateStamp *> vec;
                    uint32_t mem_cnt = 0;
                    for (uint32_t id : block_idx) { vec.push_back(stamps[id]); mem_cnt += static_cast<uint32_t>(mem_ids[id].size()); }
                    double t0 = now_ms();
                    lila_asi_stamp_apply_blend(sess, vec.data(), K, pos, 0.15f, nullptr);
                    b15_ms += now_ms() - t0;
                    pos += mem_cnt;
                    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_b.data());
                    pos += static_cast<uint32_t>(suf_ids[q].size());
                    if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_b, max_gen), facts[q].answer)) b15_hits++;
                }
            }
            std::cout << "BLEND_15 K=" << K
                      << " rag=" << rag_hits << "/" << n_eval << " (" << std::fixed << std::setprecision(1) << (rag_ms / n_eval) << " ms)"
                      << " blend15=" << b15_hits << "/" << n_eval << " (" << (b15_ms / n_eval) << " ms)"
                      << " speedup=" << std::setprecision(2) << (rag_ms / std::max(0.01, b15_ms)) << "x\n" << std::flush;
        }
        for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(stamps[i]);
    } else if (mode == "quant") {
        const uint32_t qmodes[3] = {LILA_ASI_STAMP_FP32, LILA_ASI_STAMP_FP16, LILA_ASI_STAMP_Q8_0};
        const char *qnames[3] = {"FP32", "FP16", "Q8_0"};
        for (int m = 0; m < 3; ++m) {
            std::vector<AsiStateStamp *> stamps(N, nullptr);
            size_t total_bytes = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (lila_asi_stamp_capture_q(sess, prefix_ids.data(), n_prefix,
                                             mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                             NL, qmodes[m], &stamps[i]) != 0) {
                    std::cerr << "stamp_capture_q failed\n";
                    return 1;
                }
                total_bytes += lila_asi_stamp_bytes(stamps[i]);
            }
            double avg_kib = (double)total_bytes / (double)N / 1024.0;
            double max_diff = 0.0;
            int rag_k1 = 0, stp_k1 = 0, stp_k2 = 0, rag_k2 = 0;
            for (uint32_t i = 0; i < N; ++i) {
                lila_asi_session_restore_prefix(sess, nullptr);
                uint32_t pos = n_prefix;
                lila_asi_eval_batch(sess, mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()), pos, logits_a.data());
                pos += static_cast<uint32_t>(mem_ids[i].size());
                lila_asi_eval_batch(sess, suf_ids[i].data(), static_cast<uint32_t>(suf_ids[i].size()), pos, logits_a.data());
                pos += static_cast<uint32_t>(suf_ids[i].size());
                std::vector<float> first_a = logits_a;
                if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_a, max_gen), facts[i].answer)) rag_k1++;

                lila_asi_session_restore_prefix(sess, nullptr);
                pos = n_prefix;
                const AsiStateStamp *s1[1] = {stamps[i]};
                lila_asi_stamp_apply(sess, s1, 1u, pos, NL, nullptr);
                pos += static_cast<uint32_t>(mem_ids[i].size());
                lila_asi_eval_batch(sess, suf_ids[i].data(), static_cast<uint32_t>(suf_ids[i].size()), pos, logits_b.data());
                pos += static_cast<uint32_t>(suf_ids[i].size());
                for (uint32_t v = 0; v < V; ++v) {
                    double d = std::abs(static_cast<double>(first_a[v]) - static_cast<double>(logits_b[v]));
                    if (d > max_diff) max_diff = d;
                }
                if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_b, max_gen), facts[i].answer)) stp_k1++;
            }
            for (uint32_t q = 0; q < 8u; ++q) {
                uint32_t idx0 = q, idx1 = (q + 1u) % N;
                if (q % 2u == 1u) std::swap(idx0, idx1);
                lila_asi_session_restore_prefix(sess, nullptr);
                uint32_t pos = n_prefix;
                std::vector<int32_t> cat = mem_ids[idx0];
                cat.insert(cat.end(), mem_ids[idx1].begin(), mem_ids[idx1].end());
                lila_asi_eval_batch(sess, cat.data(), static_cast<uint32_t>(cat.size()), pos, logits_a.data());
                pos += static_cast<uint32_t>(cat.size());
                lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_a.data());
                pos += static_cast<uint32_t>(suf_ids[q].size());
                if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_a, max_gen), facts[q].answer)) rag_k2++;

                lila_asi_session_restore_prefix(sess, nullptr);
                pos = n_prefix;
                const AsiStateStamp *s2[2] = {stamps[idx0], stamps[idx1]};
                lila_asi_stamp_apply(sess, s2, 2u, pos, NL, nullptr);
                pos += static_cast<uint32_t>(cat.size());
                lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos, logits_b.data());
                pos += static_cast<uint32_t>(suf_ids[q].size());
                if (contains_word(generate_from_logits(sess, tok, V, pos, max_ctx, logits_b, max_gen), facts[q].answer)) stp_k2++;
            }
            std::cout << "QUANT=" << qnames[m]
                      << " avg_bytes=" << (total_bytes / N)
                      << " avg_kib=" << std::fixed << std::setprecision(1) << avg_kib
                      << " K1_rag=" << rag_k1 << "/" << N
                      << " K1_stp=" << stp_k1 << "/" << N
                      << " max_first_logit_diff=" << std::scientific << std::setprecision(3) << max_diff
                      << " K2_rag=" << rag_k2 << "/8"
                      << " K2_stp=" << stp_k2 << "/8\n" << std::flush;
            for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(stamps[i]);
        }
    }

    lila_asi_session_free(sess);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
