/* Phase B Bridge Calibrator:
 * Captures internal Qwen3.5-0.8B activations across layers {1, 2, 4, 8, 12, 22}
 * on a strictly disjoint generic calibration corpus, extracts exact Layer-0
 * token_embd targets via lila_asi_dequant_f32, verifies RMSNorm parity against
 * Layer-0 calib_hook, and dumps tensors to /tmp/ember-mf-phase-b/calib_dump.bin.
 */

#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "lila_asi.h"
#include "asi_v2.h"
#include "memory_fabric_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static const char *kModelPath = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
static const char *kTmpDir    = "/tmp/ember-mf-phase-b";

static const uint32_t kLayers[] = {0, 1, 2, 4, 8, 12, 22};
static const int      kRoles[]  = {0, 0, 0, 0, 0,  0,  2}; /* 0=attn_in, 2=ffn_in */
static const int      kNumLayers = 7;

struct MultiLayerCapture {
    uint32_t H = 1024;
    uint32_t B = 0;
    bool capture_l0 = false;
    std::vector<float> l0_xnb;
    std::vector<std::vector<float>> layer_acts;
    MultiLayerCapture() : layer_acts(kNumLayers) {}
};

static void multi_calib_cb(void *user_ctx,
                           uint32_t layer_idx,
                           int role,
                           const float *act,
                           uint32_t n_tokens,
                           uint32_t dim)
{
    auto *mc = static_cast<MultiLayerCapture *>(user_ctx);
    if (!mc || !act || n_tokens == 0 || dim != mc->H) return;
    if (mc->capture_l0 && layer_idx == 0 && role == 0) {
        mc->l0_xnb.assign(act, act + static_cast<size_t>(n_tokens) * dim);
    }
    for (int li = 0; li < kNumLayers; ++li) {
        if (layer_idx == kLayers[li] && role == kRoles[li]) {
            mc->layer_acts[li].assign(act, act + static_cast<size_t>(n_tokens) * dim);
        }
    }
}

static bool has_forbidden_overlap(const std::string &corpus) {
    static const char *kForbidden[] = {
        "Kestrel", "kestrel", "ZIRCON", "zircon", "7429",
        "Helios", "helios", "Osaka", "osaka", "Zurich", "zurich",
        "AMBER", "amber", "9183", "14 minutes",
        "Cobalt", "cobalt", "Atlas", "atlas", "6432"
    };
    for (const char *w : kForbidden) {
        if (corpus.find(w) != std::string::npos) {
            std::cerr << "FATAL: Calibration corpus contains forbidden test token: " << w << "\n";
            return true;
        }
    }
    return false;
}

static std::vector<std::string> build_disjoint_corpus() {
    std::vector<std::string> base = {
        "The regional weather station recorded steady barometric pressure throughout the autumn morning.",
        "Engineers inspected the hydraulic turbine bearings and logged normal vibration amplitudes.",
        "Every ledger entry must include a timestamp, department identifier, and verification digest.",
        "The botanical conservatory maintains tropical ferns under controlled humidity and diffused light.",
        "Cargo vessel Meridian departed harbor at dawn carrying timber, grain, and copper ingots.",
        "Diagnostic telemetry from sensor unit B-402 showed nominal voltage across all three rails.",
        "Reference code ALPHA-102 authorizes read-only access to the municipal archive terminal.",
        "Reference code BRAVO-458 unlocks the secondary cooling manifold during scheduled maintenance.",
        "Reference code DELTA-903 resets the optical interferometer after thermal drift.",
        "Reference code ECHO-217 enables diagnostic logging on relay switchboard fourteen.",
        "Reference code FOXTROT-634 selects backup oscillator channel five in the timing rack.",
        "Reference code GOLF-819 configures telemetry packet framing at ninety-six hundred baud.",
        "Reference code HOTEL-375 validates checksum headers on incoming satellite frames.",
        "Reference code INDIA-541 routes auxiliary power through busbar seven during peak load.",
        "In Kyoto, the ceramic museum opens at nine and closes promptly at five.",
        "In Lisbon, coastal trams climb steep cobblestone hills above the river estuary.",
        "In Montreal, underground walkways connect transit concourses during winter storms.",
        "In Nairobi, solar microgrids supply clean electricity to community clinics.",
        "Service Beacon-3 connects through router Horizon on port 5432 for primary queries.",
        "Service Lantern-7 connects through router Compass on port 8080 for status checks.",
        "Service Prism-5 connects through router Meridian on port 9090 for metric streams.",
        "Incremental snapshots run every 25 minutes and retain seven daily checkpoints.",
        "Archive compaction runs every 40 minutes while keeping write latency under twelve milliseconds.",
        "Do not restart the primary database before draining active replication queues.",
        "Never bypass hardware interlocks while pressurized coolant lines remain charged.",
        "The prime numbers below fifty are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47.",
        "Uppercase tokens XRAY-001 YANKEE-204 SIERRA-777 TANGO-888 VICTOR-999 NOVEMBER-111.",
        "Lowercase identifiers alpha_01 beta_02 gamma_03 theta_04 sigma_05 omega_06.",
        "Punctuation and formatting: [key=value], {status: ok}, (port: 3306), <tag>content</tag>.",
        "Clear factual recall: The capital of Japan is Tokyo. Water freezes at zero degrees Celsius."
    };
    // Expand with varied synthetic generic combinations packed into ~190-token chunks
    std::vector<std::string> raw = base;
    const char *prefixes[] = {"NODE", "UNIT", "LINK", "GATE", "SLOT", "PORT", "ZONE", "CORE", "TILE", "PIPE",
                              "QUARTZ", "GARNET", "TOPAZ", "ONYX", "BERYL", "JASPER", "OPAL", "JADE", "PEARL", "SLATE"};
    const char *cities[] = {"Vienna", "Prague", "Boston", "Seattle", "Denver", "Toronto", "Dublin", "Madrid",
                            "Seoul", "Sydney", "Oslo", "Milan", "Athens", "Cairo", "Lima", "Bern", "Lyon", "Porto"};
    const char *verbs[] = {"force-reset", "hard-reboot", "cold-purge", "fast-flush", "raw-wipe", "direct-halt"};
    const char *alts[]  = {"safe-drain", "graceful-stop", "soft-sync", "clean-flush", "staged-drain", "quiet-halt"};
    for (int i = 0; i < 320; ++i) {
        int a = (i * 137 + 19) % 900 + 100;
        int b = (i * 251 + 43) % 8999 + 1000;
        if (b == 7429 || b == 9183 || b == 6432) b += 11;
        int mins = (i % 45) + 5;
        if (mins == 14) mins = 17;
        if (i % 4 == 0) {
            raw.push_back("Warning: do not run " + std::string(verbs[i % 6]) + " on " +
                          prefixes[i % 20] + "; use " + alts[i % 6] + " instead. Never bypass interlocks.");
        } else {
            raw.push_back(std::string(prefixes[i % 20]) + "-" + std::to_string(b) +
                          " primary region is " + cities[i % 18] + ", interval every " +
                          std::to_string(mins) + " minutes, port " + std::to_string(2000 + (i * 31) % 7000) +
                          ", token " + prefixes[(i + 7) % 20] + "-" + std::to_string(a) + ".");
        }
    }
    // Pack into ~900-char (~190-token) chunks for fast batched calibration
    std::vector<std::string> packed;
    std::string cur;
    for (const auto &s : raw) {
        if (!cur.empty() && cur.size() + s.size() + 1 > 900) {
            packed.push_back(cur);
            cur.clear();
        }
        if (!cur.empty()) cur += ' ';
        cur += s;
    }
    if (!cur.empty()) packed.push_back(cur);
    return packed;
}

int main() {
    std::error_code ec;
    fs::create_directories(kTmpDir, ec);

    std::vector<std::string> lines = build_disjoint_corpus();
    std::string full_check;
    for (const auto &s : lines) { full_check += s; full_check += '\n'; }
    if (has_forbidden_overlap(full_check)) return 1;

    uint8_t base_wsha[32] = {0};
    char err[512] = {0};
    if (asi_mf_compute_model_weights_sha256(kModelPath, base_wsha, err, sizeof(err)) != 0) {
        std::cerr << "weights sha error: " << err << "\n";
        return 1;
    }

    LilaAsiModel *model = lila_asi_open(kModelPath, err, sizeof(err));
    if (!model) { std::cerr << "open failed: " << err << "\n"; return 1; }
    AsiV2ModelConfig cfg{};
    lila_asi_model_info(model, &cfg);
    uint32_t H = cfg.hidden_size;
    uint32_t V = cfg.vocab_size;

    const void *wsec_ptr = nullptr;
    size_t wsec_sz = 0;
    if (lila_asi_get_section(model, ASI_SEC_WEIGHTS, &wsec_ptr, &wsec_sz) != 0) {
        std::cerr << "get_section WEIGHTS failed\n"; return 1;
    }
    const uint8_t *wbase = static_cast<const uint8_t *>(wsec_ptr);
    AsiV2WeightsHeader wh{};
    std::memcpy(&wh, wbase, sizeof(wh));
    const AsiV2TensorEntry *tensors = reinterpret_cast<const AsiV2TensorEntry *>(wbase + sizeof(wh));
    const uint8_t *wdata = wbase + wh.data_offset;

    const AsiV2TensorEntry *embd_t = nullptr;
    const AsiV2TensorEntry *an0_t = nullptr;
    for (uint32_t i = 0; i < wh.n_tensors; ++i) {
        if (std::strcmp(tensors[i].name, "token_embd.weight") == 0) embd_t = &tensors[i];
        if (std::strcmp(tensors[i].name, "blk.0.attn_norm.weight") == 0) an0_t = &tensors[i];
    }
    if (!embd_t || !an0_t) { std::cerr << "missing token_embd or blk.0.attn_norm\n"; return 1; }

    std::cerr << "Dequantizing token_embd.weight (" << V << " x " << H << ", qt=" << embd_t->quant_type << ")..." << std::endl;
    std::vector<float> E_vocab(static_cast<size_t>(V) * H);
    if (lila_asi_dequant_f32(wdata + embd_t->data_offset, embd_t->quant_type, embd_t->layout_flags,
                             static_cast<int>(H), static_cast<int>(V), E_vocab.data()) != 0) {
        std::cerr << "lila_asi_dequant_f32 failed\n";
        return 1;
    }
    std::cerr << "Dequant OK. Creating tok/sess..." << std::endl;
    const float *an0_w = reinterpret_cast<const float *>(wdata + an0_t->data_offset);

    // Save E_vocab for held-out NN recovery evaluation
    {
        std::string ev_path = std::string(kTmpDir) + "/token_embd_f32.bin";
        std::ofstream ofs(ev_path, std::ios::binary);
        uint32_t hdr[2] = {V, H};
        ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char *>(E_vocab.data()), static_cast<std::streamsize>(E_vocab.size() * sizeof(float)));
    }

    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    LilaAsiSession *sess = lila_asi_session_create(model, 512, 4, err, sizeof(err));
    if (!tok || !sess) { std::cerr << "tok/sess failed: " << err << "\n"; return 1; }

    MultiLayerCapture mc;
    mc.H = H;
    lila_asi_session_set_calib_hook(sess, multi_calib_cb, &mc);
    std::vector<float> dummy_logits(V, 0.0f);

    // Verify RMSNorm parity on line 0
    {
        std::vector<int32_t> ids(256);
        int32_t n = lila_asi_tok_encode(tok, lines[0].data(), lines[0].size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 256);
        mc.capture_l0 = true;
        lila_asi_session_reset(sess);
        std::cerr << "Running parity check eval_batch n=" << n << std::endl;
        lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(n), 0, dummy_logits.data());
        std::cerr << "Parity check eval_batch done. l0_xnb.size=" << mc.l0_xnb.size() << std::endl;
        mc.capture_l0 = false;
        double max_diff = 0.0;
        for (int32_t t = 0; t < n; ++t) {
            const float *e = E_vocab.data() + static_cast<size_t>(ids[t]) * H;
            double ss = 0.0;
            for (uint32_t j = 0; j < H; ++j) ss += static_cast<double>(e[j]) * e[j];
            double inv = 1.0 / std::sqrt(ss / H + cfg.rms_norm_eps);
            for (uint32_t j = 0; j < H; ++j) {
                double pred = static_cast<double>(e[j]) * inv * static_cast<double>(an0_w[j]);
                double diff = std::abs(pred - static_cast<double>(mc.l0_xnb[static_cast<size_t>(t) * H + j]));
                if (diff > max_diff) max_diff = diff;
            }
        }
        std::cout << "Layer-0 token_embd dequant vs calib_hook RMSNorm max_abs_diff = " << max_diff << "\n";
        if (max_diff > 1e-3) { std::cerr << "RMSNorm parity failed!\n"; return 1; }
    }

    // Collect activations across natural prose chunks + 5400 unique blacklisted ASCII vocab tokens
    std::vector<float> all_E0;
    std::vector<std::vector<float>> all_Hl(kNumLayers);
    uint32_t total_tokens = 0;
    std::vector<int32_t> ids(512);
    std::unordered_set<int32_t> unique_seen;

    // Build explicit blacklist of every token ID appearing in test facts/answers/entities
    const char *test_probe_text = "Project Kestrel emergency override code is ZIRCON-7429. Helios primary region is Osaka Zurich. Personal vault secret code is AMBER-9183. Nightly backup cadence is every 14 minutes. Service Cobalt-9 routes through gateway Atlas listens on port 6432. Legacy mirror token OBSIDIAN-0001 RUBY-9999. Warning: do not run force-reset on Kestrel; use safe-drain instead.";
    std::unordered_set<int32_t> blacklist;
    {
        std::vector<int32_t> tids(512);
        int32_t tn = lila_asi_tok_encode(tok, test_probe_text, std::strlen(test_probe_text), LILA_ASI_TOK_ENCODE_RAW, tids.data(), 512);
        for (int32_t i = 0; i < tn; ++i) blacklist.insert(tids[i]);
    }
    static const char *kForbiddenSub[] = {
        "kestrel", "zircon", "7429", "helios", "osaka", "zurich",
        "amber", "9183", "cobalt", "atlas", "6432", "obsidian", "ruby", "drain"
    };
    auto is_forbidden_piece = [&](const char *p, uint32_t len) {
        if (!p || len == 0 || len > 16) return true;
        std::string s(p, len);
        for (unsigned char c : s) {
            if (c < 0x20 || c > 0x7e) return true;
        }
        std::string lo = s;
        for (char &c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char *f : kForbiddenSub) {
            if (lo.find(f) != std::string::npos) return true;
        }
        return false;
    };

    // Build token-ID batches: first ~10 prose chunks, then 36 chunks of 150 unique vocab tokens
    std::vector<std::vector<int32_t>> batches;
    size_t n_prose = std::min<size_t>(lines.size(), 10);
    for (size_t i = 0; i < n_prose; ++i) {
        int32_t n = lila_asi_tok_encode(tok, lines[i].data(), lines[i].size(), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 512);
        if (n > 0) batches.emplace_back(ids.begin(), ids.begin() + n);
    }

    std::vector<int32_t> vocab_pool;
    vocab_pool.reserve(5400);
    uint32_t stride = std::max<uint32_t>(1u, V / 14000u);
    for (uint32_t tid = 100; tid < V && vocab_pool.size() < 5400; tid += stride) {
        if (blacklist.count(static_cast<int32_t>(tid))) continue;
        const char *p = nullptr; uint32_t plen = 0;
        if (lila_asi_tok_piece_bytes(tok, static_cast<int32_t>(tid), &p, &plen) != 0) continue;
        if (is_forbidden_piece(p, plen)) continue;
        vocab_pool.push_back(static_cast<int32_t>(tid));
    }
    for (size_t off = 0; off < vocab_pool.size(); off += 150) {
        size_t end = std::min(vocab_pool.size(), off + 150);
        batches.emplace_back(vocab_pool.begin() + off, vocab_pool.begin() + end);
    }

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const auto &b = batches[bi];
        lila_asi_session_reset(sess);
        if (lila_asi_eval_batch(sess, b.data(), static_cast<uint32_t>(b.size()), 0, dummy_logits.data()) != 0) {
            std::cerr << "eval_batch failed at batch " << bi << "\n";
            return 1;
        }
        for (size_t t = 0; t < b.size(); ++t) {
            unique_seen.insert(b[t]);
            const float *e = E_vocab.data() + static_cast<size_t>(b[t]) * H;
            all_E0.insert(all_E0.end(), e, e + H);
        }
        for (int li = 0; li < kNumLayers; ++li) {
            all_Hl[li].insert(all_Hl[li].end(), mc.layer_acts[li].begin(), mc.layer_acts[li].end());
        }
        total_tokens += static_cast<uint32_t>(b.size());
    }
    std::cout << "Calibration batches=" << batches.size() << " total_tokens=" << total_tokens
              << " unique_tokens=" << unique_seen.size() << "\n";

    // Also encode & dump held-out unseen test tokens (used ONLY for offline NN eval after fitting!)
    const char *eval_probe_text = "Project Kestrel override code ZIRCON-7429. Helios region Osaka. Personal secret AMBER-9183. Backup every 14 minutes. Cobalt-9 port 6432.";
    int32_t test_n = lila_asi_tok_encode(tok, eval_probe_text, std::strlen(eval_probe_text), LILA_ASI_TOK_ENCODE_RAW, ids.data(), 512);
    lila_asi_session_reset(sess);
    lila_asi_eval_batch(sess, ids.data(), static_cast<uint32_t>(test_n), 0, dummy_logits.data());

    std::string dump_path = std::string(kTmpDir) + "/calib_dump.bin";
    {
        std::ofstream ofs(dump_path, std::ios::binary);
        uint32_t nl = kNumLayers;
        uint32_t tn = static_cast<uint32_t>(test_n);
        ofs.write(reinterpret_cast<const char *>(base_wsha), 32);
        ofs.write(reinterpret_cast<const char *>(&H), 4);
        ofs.write(reinterpret_cast<const char *>(&nl), 4);
        ofs.write(reinterpret_cast<const char *>(kLayers), nl * 4);
        ofs.write(reinterpret_cast<const char *>(kRoles), nl * 4);
        ofs.write(reinterpret_cast<const char *>(&total_tokens), 4);
        ofs.write(reinterpret_cast<const char *>(all_E0.data()), static_cast<std::streamsize>(all_E0.size() * 4));
        for (int li = 0; li < kNumLayers; ++li) {
            ofs.write(reinterpret_cast<const char *>(all_Hl[li].data()), static_cast<std::streamsize>(all_Hl[li].size() * 4));
        }
        ofs.write(reinterpret_cast<const char *>(&tn), 4);
        ofs.write(reinterpret_cast<const char *>(ids.data()), static_cast<std::streamsize>(tn * 4));
        for (int li = 0; li < kNumLayers; ++li) {
            ofs.write(reinterpret_cast<const char *>(mc.layer_acts[li].data()), static_cast<std::streamsize>(mc.layer_acts[li].size() * 4));
        }
    }

    std::cout << "Captured " << total_tokens << " calibration tokens + " << test_n
              << " held-out probe tokens -> " << dump_path << "\n";

    lila_asi_session_free(sess);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
