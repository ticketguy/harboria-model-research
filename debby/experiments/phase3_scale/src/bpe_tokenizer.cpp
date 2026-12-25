#include "bpe_codec.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

static std::string read_file_str(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char **argv) {
    int target_vocab = (argc > 1) ? std::atoi(argv[1]) : 2048;
    auto t0 = std::chrono::steady_clock::now();

    std::string train_txt = read_file_str("data/train_books.txt");
    std::string test_txt  = read_file_str("data/test_books.txt");
    if (train_txt.size() < 100000 || test_txt.size() < 20000) {
        std::fprintf(stderr, "ERROR: Run fetch_books.py first!\n");
        return 1;
    }

    /* Split train slice (first 1.5 MB across multiple books via strided sampling) into word-level
     * frequency table so BPE training takes ~1 second instead of scanning raw bytes repeatedly! */
    std::unordered_map<std::string, uint32_t> word_freq;
    word_freq.reserve(100000);
    std::string cur;
    for (size_t i = 0; i < train_txt.size(); ++i) {
        char ch = train_txt[i];
        if (ch == ' ' || ch == '\n') {
            if (!cur.empty()) {
                word_freq[cur]++;
                cur.clear();
            }
            cur.push_back(ch);
            if (ch == '\n') {
                word_freq[cur]++;
                cur.clear();
            }
        } else {
            cur.push_back(ch);
            if (cur.size() >= 32) {
                word_freq[cur]++;
                cur.clear();
            }
        }
    }
    if (!cur.empty()) word_freq[cur]++;

    struct WordEntry {
        std::vector<uint16_t> syms;
        uint32_t freq;
    };
    std::vector<WordEntry> words;
    words.reserve(word_freq.size());
    for (const auto &kv : word_freq) {
        WordEntry we;
        we.freq = kv.second;
        we.syms.reserve(kv.first.size());
        for (unsigned char uc : kv.first) we.syms.push_back(BPEVocab::char_to_base(uc));
        words.push_back(std::move(we));
    }
    std::printf("Unique word chunks for BPE training: %zu (from %.2f MB train books)\n",
                words.size(), (double)train_txt.size() / 1e6);

    BPEVocab vocab;
    vocab.init_base();
    int n_merges = target_vocab - BPEVocab::BASE_V;

    std::unordered_map<uint32_t, int64_t> pair_counts;
    pair_counts.reserve(200000);

    for (int m = 0; m < n_merges; ++m) {
        pair_counts.clear();
        for (const auto &we : words) {
            const auto &s = we.syms;
            for (size_t i = 0; i + 1 < s.size(); ++i) {
                uint32_t key = ((uint32_t)s[i] << 16) | s[i + 1];
                pair_counts[key] += (int64_t)we.freq;
            }
        }
        uint32_t best_key = 0;
        int64_t best_cnt = 1;
        for (const auto &kv : pair_counts) {
            if (kv.second > best_cnt) {
                best_cnt = kv.second;
                best_key = kv.first;
            }
        }
        if (best_cnt <= 1) break;

        uint16_t a = (uint16_t)(best_key >> 16);
        uint16_t b = (uint16_t)(best_key & 0xFFFF);
        uint16_t new_id = (uint16_t)(BPEVocab::BASE_V + m);
        vocab.merges.push_back({a, b});
        vocab.pieces.push_back(vocab.pieces[a] + vocab.pieces[b]);
        vocab.vocab_size = (int)vocab.pieces.size();

        for (auto &we : words) {
            auto &s = we.syms;
            if (s.size() < 2) continue;
            size_t w = 0;
            for (size_t i = 0; i < s.size(); ) {
                if (i + 1 < s.size() && s[i] == a && s[i + 1] == b) {
                    s[w++] = new_id;
                    i += 2;
                } else {
                    s[w++] = s[i++];
                }
            }
            s.resize(w);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::printf("Trained BPE vocab: %d subwords in %.2fs\n",
                vocab.vocab_size, std::chrono::duration<double>(t1 - t0).count());

    vocab.save("data/bpe_vocab.bin");

    std::printf("Encoding train_books.txt & test_books.txt...\n");
    std::fflush(stdout);
    auto tr_toks = vocab.encode(train_txt);
    auto te_toks = vocab.encode(test_txt);
    save_tokens_bin("data/train_tokens.bin", tr_toks);
    save_tokens_bin("data/test_tokens.bin",  te_toks);

    auto t2 = std::chrono::steady_clock::now();
    std::printf("Encoded train: %zu tokens (%.2f chars/tok) | unseen test: %zu tokens (%.2f chars/tok) in %.2fs\n",
                tr_toks.size(), (double)train_txt.size() / (double)tr_toks.size(),
                te_toks.size(), (double)test_txt.size() / (double)te_toks.size(),
                std::chrono::duration<double>(t2 - t1).count());

    /* Round-trip sanity verify */
    std::vector<uint16_t> sample(te_toks.begin(), te_toks.begin() + std::min<size_t>(40, te_toks.size()));
    std::printf("Sample decoded unseen book tokens: \"%s\"\n", vocab.decode(sample).c_str());
    return 0;
}
