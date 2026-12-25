#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

struct DiagCapture {
    uint32_t n_layers = 0;
    uint32_t n_tokens = 0;
    uint32_t hidden_size = 0;
    std::vector<std::vector<float>> hidden; // [layer][n_tokens * H]
};

static void on_layer_diag(uint32_t layer_idx, uint32_t n_tokens, uint32_t hidden_size,
                          const float *hidden_after_layer, void *user_data) {
    auto *dc = static_cast<DiagCapture *>(user_data);
    if (!dc || layer_idx >= dc->n_layers) return;
    dc->n_tokens = n_tokens;
    dc->hidden_size = hidden_size;
    dc->hidden[layer_idx].assign(hidden_after_layer, hidden_after_layer + (size_t)n_tokens * hidden_size);
}

static double vec_rel_l2(const float *a, const float *b, size_t n) {
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        double r = static_cast<double>(b[i]);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
}

static double vec_cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = static_cast<double>(a[i]);
        double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.asi>\n";
        return 1;
    }
    char err[512] = {0};
    LilaAsiModel *model = lila_asi_open(argv[1], err, sizeof(err));
    if (!model) { std::cerr << "open failed: " << err << "\n"; return 1; }
    AsiV2ModelConfig cfg{};
    lila_asi_model_info(model, &cfg);
    uint32_t V = cfg.vocab_size, NL = cfg.n_layers, max_ctx = 1024;
    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    LilaAsiSession *sess = lila_asi_session_create(model, max_ctx, 4, err, sizeof(err));
    if (!tok || !sess) { std::cerr << "tok/sess failed: " << err << "\n"; return 1; }

    std::string prefix_str = "<|im_start|>system\nYou are a concise assistant. Answer using only the facts below.<|im_end|>\n<|im_start|>user\nFacts:\n";
    auto prefix_ids = encode_str(tok, prefix_str, LILA_ASI_TOK_ENCODE_SPECIALS);
    uint32_t n_prefix = static_cast<uint32_t>(prefix_ids.size());

    auto facts = build_facts();
    uint32_t N = static_cast<uint32_t>(facts.size());
    std::vector<std::vector<int32_t>> mem_ids(N), suf_ids(N);
    for (uint32_t i = 0; i < N; ++i) {
        mem_ids[i] = encode_str(tok, facts[i].mem_text, LILA_ASI_TOK_ENCODE_RAW);
        std::string s = "Question: " + facts[i].question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        suf_ids[i] = encode_str(tok, s, LILA_ASI_TOK_ENCODE_SPECIALS);
    }

    std::vector<float> logits_a(V), logits_b(V);
    lila_asi_session_reset(sess);
    if (lila_asi_eval_batch(sess, prefix_ids.data(), n_prefix, 0u, logits_a.data()) != 0 ||
        lila_asi_session_save_prefix(sess, n_prefix) != 0) {
        std::cerr << "prefix save failed\n";
        return 1;
    }

    std::vector<AsiStateStamp *> stamps(N, nullptr);
    for (uint32_t i = 0; i < N; ++i) {
        if (lila_asi_stamp_capture(sess, prefix_ids.data(), n_prefix,
                                   mem_ids[i].data(), static_cast<uint32_t>(mem_ids[i].size()),
                                   NL, &stamps[i]) != 0) {
            std::cerr << "stamp_capture failed at " << i << "\n";
            return 1;
        }
    }

    const uint32_t K = 10;
    const uint32_t q = 3; // Slot 3
    std::vector<uint32_t> block_idx;
    for (uint32_t k = 0; k < K; ++k) block_idx.push_back((q + k) % N);
    std::swap(block_idx[0], block_idx[q % K]);

    std::vector<int32_t> cat_mem;
    std::vector<const AsiStateStamp *> apply_vec;
    for (uint32_t id : block_idx) {
        cat_mem.insert(cat_mem.end(), mem_ids[id].begin(), mem_ids[id].end());
        apply_vec.push_back(stamps[id]);
    }
    uint32_t pos_after_mem = n_prefix + static_cast<uint32_t>(cat_mem.size());

    std::cout << "=== K=10 Slot 3 (q=" << q << ", answer=" << facts[q].answer << ") ===\n";
    std::cout << "n_prefix=" << n_prefix << " cat_mem_tokens=" << cat_mem.size()
              << " pos_after_mem=" << pos_after_mem << " suf_tokens=" << suf_ids[q].size() << "\n";

    // Storage for per-layer states
    struct LayerStateBuf {
        LilaAsiLayerStateStats stats{};
        std::vector<float> primary;
        std::vector<float> aux;
    };
    std::vector<LayerStateBuf> rag_states(NL), stp_states(NL);

    auto capture_all_states = [&](std::vector<LayerStateBuf> &dst) {
        for (uint32_t l = 0; l < NL; ++l) {
            LilaAsiLayerStateStats st{};
            lila_asi_get_layer_state_f32(sess, l, pos_after_mem, nullptr, 0, nullptr, 0, &st);
            dst[l].primary.resize(st.state_elems);
            dst[l].aux.resize(st.aux_elems);
            lila_asi_get_layer_state_f32(sess, l, pos_after_mem,
                                         dst[l].primary.data(), dst[l].primary.size(),
                                         dst[l].aux.data(), dst[l].aux.size(),
                                         &dst[l].stats);
        }
    };

    // 1. Run Text-RAG
    lila_asi_session_restore_prefix(sess, nullptr);
    lila_asi_eval_batch(sess, cat_mem.data(), static_cast<uint32_t>(cat_mem.size()), n_prefix, logits_a.data());
    capture_all_states(rag_states);

    DiagCapture dc_rag;
    dc_rag.n_layers = NL;
    dc_rag.hidden.resize(NL);
    lila_asi_set_layer_diag(sess, on_layer_diag, &dc_rag);
    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos_after_mem, logits_a.data());
    lila_asi_set_layer_diag(sess, nullptr, nullptr);
    std::string ans_rag = generate_from_logits(sess, tok, V, pos_after_mem + static_cast<uint32_t>(suf_ids[q].size()), max_ctx, logits_a);

    // 2. Run AsiStateStamp
    lila_asi_session_restore_prefix(sess, nullptr);
    lila_asi_stamp_apply(sess, apply_vec.data(), K, n_prefix, NL, nullptr);
    capture_all_states(stp_states);

    DiagCapture dc_stp;
    dc_stp.n_layers = NL;
    dc_stp.hidden.resize(NL);
    lila_asi_set_layer_diag(sess, on_layer_diag, &dc_stp);
    lila_asi_eval_batch(sess, suf_ids[q].data(), static_cast<uint32_t>(suf_ids[q].size()), pos_after_mem, logits_b.data());
    lila_asi_set_layer_diag(sess, nullptr, nullptr);
    std::string ans_stp = generate_from_logits(sess, tok, V, pos_after_mem + static_cast<uint32_t>(suf_ids[q].size()), max_ctx, logits_b);

    std::cout << "RAG_ANS=\"" << ans_rag << "\"\n";
    std::cout << "STAMP_ANS=\"" << ans_stp << "\"\n\n";

    std::cout << "layer | type | ||S_rag||_F | ||S_stp||_F | rel_S_err | ||aux_rag||_F | ||aux_stp||_F | rel_aux_err | suf_all_cos | suf_all_relL2 | suf_last_cos | suf_last_relL2\n";
    for (uint32_t l = 0; l < NL; ++l) {
        const auto &rs = rag_states[l];
        const auto &ss = stp_states[l];
        double rel_s = vec_rel_l2(ss.primary.data(), rs.primary.data(), rs.primary.size());
        double rel_a = vec_rel_l2(ss.aux.data(), rs.aux.data(), rs.aux.size());

        size_t H = dc_rag.hidden_size;
        size_t T = dc_rag.n_tokens;
        double all_cos = vec_cos_sim(dc_stp.hidden[l].data(), dc_rag.hidden[l].data(), T * H);
        double all_l2  = vec_rel_l2(dc_stp.hidden[l].data(), dc_rag.hidden[l].data(), T * H);
        const float *last_stp = dc_stp.hidden[l].data() + (T - 1) * H;
        const float *last_rag = dc_rag.hidden[l].data() + (T - 1) * H;
        double last_cos = vec_cos_sim(last_stp, last_rag, H);
        double last_l2  = vec_rel_l2(last_stp, last_rag, H);

        std::cout << std::setw(5) << l << " | "
                  << (rs.stats.is_recurrent ? "REC " : "ATTN") << " | "
                  << std::scientific << std::setprecision(4)
                  << rs.stats.state_frob_norm << " | "
                  << ss.stats.state_frob_norm << " | "
                  << rel_s << " | "
                  << rs.stats.aux_frob_norm << " | "
                  << ss.stats.aux_frob_norm << " | "
                  << rel_a << " | "
                  << std::fixed << std::setprecision(6) << all_cos << " | "
                  << std::scientific << std::setprecision(4) << all_l2 << " | "
                  << std::fixed << std::setprecision(6) << last_cos << " | "
                  << std::scientific << std::setprecision(4) << last_l2 << "\n";
    }

    for (uint32_t i = 0; i < N; ++i) lila_asi_stamp_free(stamps[i]);
    lila_asi_session_free(sess);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
