#ifndef MEMORY_FABRIC_ANN_H
#define MEMORY_FABRIC_ANN_H

#include "memory_fabric_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

/*
 * Model-agnostic Hybrid ANN Index:
 *   1) L = 4 independent 10-bit Rademacher multi-probe LSH tables (4 x 1,024 buckets) over k_entity
 *   2) 256-bucket trigram inverted index (up to 24 non-zero trigrams per slot, IDF-ordered at query)
 *   3) Strict pre-score room, deprecation/supersession, and confidence filtering
 */
struct AsiMfHybridAnnIndex {
    static constexpr uint32_t kNumTables = 4u;
    static constexpr uint32_t kLshBits = 10u;
    static constexpr uint32_t kLshBuckets = (1u << kLshBits); /* 1024 */
    static constexpr uint32_t kTrigramBuckets = 256u;

    uint32_t d_k = 0;
    uint32_t d_tri = 0;
    uint32_t capacity = 0;
    std::vector<float> proj; /* [kNumTables * kLshBits * d_k] */
    std::vector<std::vector<int32_t>> lsh_tables[kNumTables];
    std::vector<std::vector<int32_t>> tri_buckets;
    std::vector<uint32_t> visited_gen;
    uint32_t cur_gen = 1u;

    struct QueryStats {
        uint64_t filtered_before_score = 0;
        uint64_t scored_candidates = 0;
        uint64_t scored_disallowed_slots = 0;
    };

    void init(uint32_t cap, uint32_t key_dim, uint32_t trigram_dim = 256u) {
        capacity = cap;
        d_k = key_dim;
        d_tri = trigram_dim;
        for (uint32_t t = 0; t < kNumTables; ++t) lsh_tables[t].assign(kLshBuckets, {});
        tri_buckets.assign(kTrigramBuckets, {});
        visited_gen.assign(cap, 0u);
        cur_gen = 1u;

        proj.resize(static_cast<size_t>(kNumTables) * kLshBits * d_k);
        float scale = 1.0f / std::sqrt(static_cast<float>(d_k));
        uint64_t x = 0xD1B54A32D192ED03ULL;
        for (size_t i = 0; i < proj.size(); ++i) {
            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27; x *= 0x94D049BB133111EBULL;
            x ^= x >> 31;
            proj[i] = ((x >> 63) & 1ULL) ? scale : -scale;
        }
    }

    uint32_t compute_lsh_code(uint32_t table_idx, const double *k_entity,
                              std::vector<std::pair<double, uint32_t>> *margins_opt = nullptr) const {
        uint32_t code = 0u;
        if (margins_opt) margins_opt->resize(kLshBits);
        const size_t base_off = static_cast<size_t>(table_idx) * kLshBits * d_k;
        for (uint32_t b = 0; b < kLshBits; ++b) {
            const float *pb = proj.data() + base_off + static_cast<size_t>(b) * d_k;
            double s = 0.0;
            for (uint32_t d = 0; d < d_k; ++d) s += static_cast<double>(pb[d]) * k_entity[d];
            if (s >= 0.0) code |= (1u << b);
            if (margins_opt) (*margins_opt)[b] = {std::abs(s), b};
        }
        return code;
    }

    void insert(int32_t sid, const double *k_entity, const double *k_trigram_opt) {
        if (sid < 0 || static_cast<uint32_t>(sid) >= capacity) return;
        if (k_entity) {
            for (uint32_t t = 0; t < kNumTables; ++t) {
                uint32_t code = compute_lsh_code(t, k_entity, nullptr);
                lsh_tables[t][code].push_back(sid);
            }
        }
        if (k_trigram_opt && d_tri == kTrigramBuckets) {
            std::vector<std::pair<double, int>> nz;
            nz.reserve(48);
            for (uint32_t d = 0; d < d_tri; ++d) {
                double av = std::abs(k_trigram_opt[d]);
                if (av > 1e-9) nz.push_back({av, static_cast<int>(d)});
            }
            if (nz.size() > 24u) {
                std::partial_sort(nz.begin(), nz.begin() + 24u, nz.end(),
                                  [](const auto &a, const auto &b) { return a.first > b.first; });
                nz.resize(24u);
            }
            for (const auto &item : nz) {
                tri_buckets[static_cast<size_t>(item.second)].push_back(sid);
            }
        }
    }

    size_t index_ram_bytes() const {
        size_t bytes = proj.size() * sizeof(float) + visited_gen.size() * sizeof(uint32_t);
        for (uint32_t t = 0; t < kNumTables; ++t) {
            for (const auto &v : lsh_tables[t]) bytes += sizeof(std::vector<int32_t>) + v.capacity() * sizeof(int32_t);
        }
        for (const auto &v : tri_buckets) bytes += sizeof(std::vector<int32_t>) + v.capacity() * sizeof(int32_t);
        return bytes;
    }

    template <typename EvalFn>
    void probe_candidates(const AsiMfContext *ctx,
                          const double *q_entity,
                          const double *q_trigram_opt,
                          uint32_t allowed_room_mask,
                          double min_conf,
                          uint32_t n_lsh_probes_per_table,
                          EvalFn &&eval_fn,
                          QueryStats &stats) {
        if (++cur_gen == 0u) {
            std::fill(visited_gen.begin(), visited_gen.end(), 0u);
            cur_gen = 1u;
        }

        auto check_and_eval = [&](int32_t sid) {
            if (sid < 0 || static_cast<uint32_t>(sid) >= capacity) return;
            if (visited_gen[sid] == cur_gen) return;
            visited_gen[sid] = cur_gen;

            /* STRICT PRE-SCORE FILTER: room, deprecation/supersession, and confidence */
            uint32_t fl = 0, rm = 0;
            double conf = 0.0;
            if (asi_mf_get_slot_epistemic(ctx, sid, &fl, &rm, nullptr, &conf, nullptr, nullptr, nullptr, nullptr, nullptr) != 0) {
                stats.filtered_before_score++;
                return;
            }
            if (((allowed_room_mask >> rm) & 1u) == 0u ||
                (fl & (ASI_MF_SLOT_DEPRECATED | ASI_MF_SLOT_SUPERSEDED)) != 0u ||
                conf < min_conf) {
                stats.filtered_before_score++;
                return;
            }
            if (((allowed_room_mask >> rm) & 1u) == 0u || conf < min_conf) {
                stats.scored_disallowed_slots++;
                return;
            }
            eval_fn(sid);
            stats.scored_candidates++;
        };

        /* 1) IDF-ordered top-8 trigram posting lists */
        if (q_trigram_opt && d_tri == kTrigramBuckets) {
            std::vector<std::pair<double, uint32_t>> tdims;
            tdims.reserve(16);
            for (uint32_t d = 0; d < d_tri; ++d) {
                double av = std::abs(q_trigram_opt[d]);
                if (av > 1e-9) tdims.push_back({av, d});
            }
            std::sort(tdims.begin(), tdims.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            size_t nt = std::min<size_t>(tdims.size(), 8u);
            std::vector<std::pair<size_t, uint32_t>> idf_order;
            idf_order.reserve(nt);
            for (size_t i = 0; i < nt; ++i) idf_order.push_back({tri_buckets[tdims[i].second].size(), tdims[i].second});
            std::sort(idf_order.begin(), idf_order.end());
            for (size_t i = 0; i < idf_order.size(); ++i) {
                const auto &lst = tri_buckets[idf_order[i].second];
                size_t cap_scan = std::min<size_t>(lst.size(), 4096u);
                for (size_t j = 0; j < cap_scan; ++j) check_and_eval(lst[j]);
            }
        }

        /* 2) Multi-probe across all 4 LSH tables */
        if (q_entity) {
            std::vector<std::pair<double, uint32_t>> margins;
            std::vector<uint32_t> probe_codes;
            for (uint32_t t = 0; t < kNumTables; ++t) {
                uint32_t base_code = compute_lsh_code(t, q_entity, &margins);
                std::sort(margins.begin(), margins.end());
                probe_codes.clear();
                probe_codes.push_back(base_code);
                for (uint32_t b = 0; b < kLshBits && probe_codes.size() < n_lsh_probes_per_table; ++b) {
                    probe_codes.push_back(base_code ^ (1u << margins[b].second));
                }
                for (uint32_t b1 = 0; b1 < kLshBits && probe_codes.size() < n_lsh_probes_per_table; ++b1) {
                    for (uint32_t b2 = b1 + 1u; b2 < kLshBits && probe_codes.size() < n_lsh_probes_per_table; ++b2) {
                        probe_codes.push_back(base_code ^ (1u << margins[b1].second) ^ (1u << margins[b2].second));
                    }
                }
                for (uint32_t pc : probe_codes) {
                    for (int32_t sid : lsh_tables[t][pc]) check_and_eval(sid);
                }
            }
        }
    }

    template <typename ScoreFn>
    int32_t retrieve_top1(const AsiMfContext *ctx,
                          const double *q_entity,
                          const double *q_trigram_opt,
                          uint32_t allowed_room_mask,
                          double min_conf,
                          uint32_t n_lsh_probes,
                          ScoreFn &&score_fn,
                          QueryStats &stats,
                          double *out_best_score = nullptr) {
        int32_t best_sid = -1;
        double best_sc = -1e9;
        probe_candidates(ctx, q_entity, q_trigram_opt, allowed_room_mask, min_conf, n_lsh_probes,
            [&](int32_t sid) {
                double sc = score_fn(sid);
                if (sc > best_sc) { best_sc = sc; best_sid = sid; }
            }, stats);
        if (out_best_score) *out_best_score = best_sc;
        return best_sid;
    }

    /* Two-stage cold retrieval: Stage 1 fast in-RAM score -> top M -> Stage 2 exact cold-page rerank */
    template <typename FastScoreFn, typename ExactScoreFn>
    int32_t retrieve_two_stage(const AsiMfContext *ctx,
                               const double *q_entity,
                               const double *q_trigram_opt,
                               uint32_t allowed_room_mask,
                               double min_conf,
                               uint32_t n_lsh_probes,
                               uint32_t top_m,
                               FastScoreFn &&fast_fn,
                               ExactScoreFn &&exact_fn,
                               QueryStats &stats) {
        std::vector<std::pair<double, int32_t>> top;
        top.reserve(top_m + 1u);
        probe_candidates(ctx, q_entity, q_trigram_opt, allowed_room_mask, min_conf, n_lsh_probes,
            [&](int32_t sid) {
                double sc = fast_fn(sid);
                if (top.size() < top_m) {
                    top.push_back({sc, sid});
                    if (top.size() == top_m) std::make_heap(top.begin(), top.end(), std::greater<std::pair<double, int32_t>>{});
                } else if (sc > top.front().first) {
                    std::pop_heap(top.begin(), top.end(), std::greater<std::pair<double, int32_t>>{});
                    top.back() = {sc, sid};
                    std::push_heap(top.begin(), top.end(), std::greater<std::pair<double, int32_t>>{});
                }
            }, stats);
        int32_t best_sid = -1;
        double best_sc = -1e9;
        for (const auto &item : top) {
            double sc = exact_fn(item.second);
            if (sc > best_sc) { best_sc = sc; best_sid = item.second; }
        }
        return best_sid;
    }
};

#endif /* MEMORY_FABRIC_ANN_H */
