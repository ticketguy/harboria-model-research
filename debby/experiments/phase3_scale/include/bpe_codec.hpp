#ifndef PHASE3_BPE_CODEC_HPP
#define PHASE3_BPE_CODEC_HPP

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>

/* Clean Byte-Level BPE Codec:
 * Base vocab: 0..95 (0 = '\n', 1..95 = ASCII 32..126)
 * Merges: token IDs 96..(V-1), each storing (left_id, right_id)
 */
struct BPEVocab {
    static constexpr int BASE_V = 96;
    int vocab_size = BASE_V;
    std::vector<std::pair<uint16_t, uint16_t>> merges; /* index i => token BASE_V + i */
    std::vector<std::string> pieces;

    void init_base() {
        vocab_size = BASE_V;
        merges.clear();
        pieces.resize(BASE_V);
        pieces[0] = "\n";
        for (int i = 1; i < BASE_V; ++i) {
            pieces[i] = std::string(1, (char)(i + 31));
        }
    }

    static inline uint16_t char_to_base(unsigned char uc) {
        if (uc == '\n') return 0;
        if (uc >= 32 && uc <= 126) return (uint16_t)(uc - 31);
        return 1; /* space */
    }

    bool save(const char *path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t v = (uint32_t)vocab_size;
        uint32_t nm = (uint32_t)merges.size();
        f.write((const char *)&v, 4);
        f.write((const char *)&nm, 4);
        for (const auto &m : merges) {
            f.write((const char *)&m.first, 2);
            f.write((const char *)&m.second, 2);
        }
        return (bool)f;
    }

    bool load(const char *path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        init_base();
        uint32_t v = 0, nm = 0;
        f.read((char *)&v, 4);
        f.read((char *)&nm, 4);
        merges.resize(nm);
        pieces.resize(BASE_V + nm);
        for (uint32_t i = 0; i < nm; ++i) {
            f.read((char *)&merges[i].first, 2);
            f.read((char *)&merges[i].second, 2);
            pieces[BASE_V + i] = pieces[merges[i].first] + pieces[merges[i].second];
        }
        vocab_size = (int)v;
        return (bool)f;
    }

    std::string decode(const std::vector<uint16_t> &ids) const {
        std::string out;
        out.reserve(ids.size() * 3);
        for (uint16_t id : ids) {
            if (id < pieces.size()) out += pieces[id];
        }
        return out;
    }

    std::vector<uint16_t> encode(const std::string &text) const {
        /* Fast greedy BPE encoding using pair->rank hash map on word chunks */
        std::unordered_map<uint32_t, uint32_t> pair_rank;
        pair_rank.reserve(merges.size() * 2);
        for (uint32_t i = 0; i < merges.size(); ++i) {
            uint32_t key = ((uint32_t)merges[i].first << 16) | merges[i].second;
            pair_rank[key] = i;
        }

        std::vector<uint16_t> out;
        out.reserve(text.size() / 2);

        /* Process in ~4KB chunks separated on newlines/spaces for speed & clean boundaries */
        std::vector<uint16_t> buf;
        buf.reserve(4200);

        auto flush_chunk = [&]() {
            if (buf.empty()) return;
            while (buf.size() >= 2) {
                uint32_t best_rank = UINT32_MAX;
                uint16_t best_a = 0, best_b = 0;
                for (size_t i = 0; i + 1 < buf.size(); ++i) {
                    uint32_t key = ((uint32_t)buf[i] << 16) | buf[i + 1];
                    auto it = pair_rank.find(key);
                    if (it != pair_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_a = buf[i];
                        best_b = buf[i + 1];
                    }
                }
                if (best_rank == UINT32_MAX) break;
                uint16_t new_tok = (uint16_t)(BASE_V + best_rank);
                size_t w = 0;
                for (size_t i = 0; i < buf.size(); ) {
                    if (i + 1 < buf.size() && buf[i] == best_a && buf[i + 1] == best_b) {
                        buf[w++] = new_tok;
                        i += 2;
                    } else {
                        buf[w++] = buf[i++];
                    }
                }
                buf.resize(w);
            }
            out.insert(out.end(), buf.begin(), buf.end());
            buf.clear();
        };

        for (size_t i = 0; i < text.size(); ++i) {
            buf.push_back(char_to_base((unsigned char)text[i]));
            if (buf.size() >= 256 && (text[i] == '\n' || text[i] == ' ')) {
                flush_chunk();
            }
        }
        flush_chunk();
        return out;
    }
};

inline bool save_tokens_bin(const char *path, const std::vector<uint16_t> &toks) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t n = toks.size();
    f.write((const char *)&n, 8);
    f.write((const char *)toks.data(), (std::streamsize)(n * sizeof(uint16_t)));
    return (bool)f;
}

inline std::vector<uint16_t> load_tokens_bin(const char *path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    uint64_t n = 0;
    f.read((char *)&n, 8);
    std::vector<uint16_t> toks((size_t)n);
    f.read((char *)toks.data(), (std::streamsize)(n * sizeof(uint16_t)));
    return toks;
}

#endif /* PHASE3_BPE_CODEC_HPP */
