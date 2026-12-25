#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static const char *kDumpPath = "/tmp/ember-mf-phase-b/calib_dump.bin";
static const char *kBridgePath = "/home/ticket/workspaces/memory-fabric/staging/build/bridges/bridge_L1_r256.asibrg";
static const char *kOutPath = "/tmp/ember-mf-phase-b/g2_codebooks.bin";

static std::vector<float> load_l1_calib(uint32_t &out_H, uint32_t &out_N) {
    std::ifstream f(kDumpPath, std::ios::binary);
    if (!f) { std::cerr << "Failed to open " << kDumpPath << "\n"; std::exit(1); }
    f.seekg(32); /* base_wsha */
    uint32_t H = 0, nl = 0;
    f.read(reinterpret_cast<char *>(&H), 4);
    f.read(reinterpret_cast<char *>(&nl), 4);
    std::vector<uint32_t> layers(nl);
    std::vector<int32_t> roles(nl);
    f.read(reinterpret_cast<char *>(layers.data()), 4 * nl);
    f.read(reinterpret_cast<char *>(roles.data()), 4 * nl);
    uint32_t n_tok = 0;
    f.read(reinterpret_cast<char *>(&n_tok), 4);
    f.seekg(static_cast<std::streamoff>(n_tok) * H * 4, std::ios::cur); /* skip E0 */
    std::vector<float> l1_x;
    for (uint32_t i = 0; i < nl; ++i) {
        std::vector<float> buf(static_cast<size_t>(n_tok) * H);
        f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size() * 4));
        if (layers[i] == 1u && roles[i] == 0) {
            l1_x = std::move(buf);
        }
    }
    if (l1_x.empty()) { std::cerr << "Layer 1 role 0 not found\n"; std::exit(1); }
    out_H = H;
    out_N = n_tok;
    return l1_x;
}

static std::vector<float> load_bridge_u() {
    std::ifstream f(kBridgePath, std::ios::binary);
    if (!f) { std::cerr << "Failed to open " << kBridgePath << "\n"; std::exit(1); }
    f.seekg(120); /* AsiMfBridgeHeader */
    std::vector<float> U(256u * 1024u);
    f.read(reinterpret_cast<char *>(U.data()), static_cast<std::streamsize>(U.size() * 4));
    return U;
}

static std::vector<double> kmeans_fit(const std::vector<double> &X, uint32_t N, uint32_t D,
                                      uint32_t K, int n_iter, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> C(static_cast<size_t>(K) * D, 0.0);
    if (K >= N) {
        std::copy(X.begin(), X.end(), C.begin());
        return C;
    }

    /* Random permutation initialization (fast and effective for K=256..4096 on N=8138) */
    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t k = 0; k < K; ++k) {
        const double *src = X.data() + static_cast<size_t>(perm[k]) * D;
        double *dst = C.data() + static_cast<size_t>(k) * D;
        std::copy(src, src + D, dst);
    }

    std::vector<uint32_t> assign(N, 0);
    std::vector<uint32_t> counts(K, 0);
    std::vector<double> new_C(static_cast<size_t>(K) * D, 0.0);
    std::uniform_int_distribution<uint32_t> udist(0, N - 1);

    for (int it = 0; it < n_iter; ++it) {
        for (uint32_t n = 0; n < N; ++n) {
            const double *xn = X.data() + static_cast<size_t>(n) * D;
            double best_d2 = 1e300;
            uint32_t best_k = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const double *ck = C.data() + static_cast<size_t>(k) * D;
                double d2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double diff = xn[d] - ck[d];
                    d2 += diff * diff;
                }
                if (d2 < best_d2) { best_d2 = d2; best_k = k; }
            }
            assign[n] = best_k;
        }

        std::fill(new_C.begin(), new_C.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (uint32_t n = 0; n < N; ++n) {
            uint32_t k = assign[n];
            counts[k]++;
            const double *xn = X.data() + static_cast<size_t>(n) * D;
            double *dst = new_C.data() + static_cast<size_t>(k) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] += xn[d];
        }
        for (uint32_t k = 0; k < K; ++k) {
            double *dst = new_C.data() + static_cast<size_t>(k) * D;
            if (counts[k] > 0) {
                double inv = 1.0 / static_cast<double>(counts[k]);
                for (uint32_t d = 0; d < D; ++d) dst[d] *= inv;
            } else {
                const double *src = X.data() + static_cast<size_t>(udist(rng)) * D;
                std::copy(src, src + D, dst);
            }
        }
        C.swap(new_C);
    }
    return C;
}

static std::vector<uint32_t> encode_nearest(const std::vector<double> &X, uint32_t N, uint32_t D,
                                            const std::vector<double> &C, uint32_t K) {
    std::vector<uint32_t> assign(N, 0);
    for (uint32_t n = 0; n < N; ++n) {
        const double *xn = X.data() + static_cast<size_t>(n) * D;
        double best_d2 = 1e300;
        uint32_t best_k = 0;
        for (uint32_t k = 0; k < K; ++k) {
            const double *ck = C.data() + static_cast<size_t>(k) * D;
            double d2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                double diff = xn[d] - ck[d];
                d2 += diff * diff;
            }
            if (d2 < best_d2) { best_d2 = d2; best_k = k; }
        }
        assign[n] = best_k;
    }
    return assign;
}

struct CBEntry {
    std::string name;
    uint32_t mode;
    uint32_t n_stages;
    uint32_t k_per_stage;
    uint32_t sub_dim;
    uint32_t bits_per_pos;
    std::vector<float> centroids;
};

int main() {
    auto t0 = std::chrono::steady_clock::now();
    uint32_t H = 0, N = 0;
    std::vector<float> l1_x = load_l1_calib(H, N);
    std::vector<float> U = load_bridge_u();
    const uint32_t R = 256;

    std::vector<double> V(static_cast<size_t>(N) * R, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
        const float *x = l1_x.data() + static_cast<size_t>(n) * H;
        double *v = V.data() + static_cast<size_t>(n) * R;
        for (uint32_t j = 0; j < R; ++j) {
            const float *u = U.data() + static_cast<size_t>(j) * H;
            double s = 0.0;
            for (uint32_t i = 0; i < H; ++i) s += static_cast<double>(u[i]) * static_cast<double>(x[i]);
            v[j] = s;
        }
    }
    std::cout << "Projected N=" << N << " Layer-1 tokens to r=" << R << "\n" << std::flush;

    std::vector<CBEntry> entries;

    /* 1. RVQ 2x12 (3.00 B/pos, K=4096 x 2) */
    {
        CBEntry e{"RVQ_2x12", 0, 2, 4096, R, 24, {}};
        std::vector<double> res = V;
        for (uint32_t st = 0; st < 2; ++st) {
            auto C = kmeans_fit(res, N, R, 4096, 8, 100 + st);
            auto idx = encode_nearest(res, N, R, C, 4096);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < R; ++d) res[static_cast<size_t>(n) * R + d] -= C[static_cast<size_t>(idx[n]) * R + d];
            }
            for (double v : C) e.centroids.push_back(static_cast<float>(v));
        }
        double mse = 0.0; for (double x : res) mse += x * x; mse /= res.size();
        std::cout << "RVQ_2x12 (3.00 B/pos, K=4096x2): recon_mse=" << mse << "\n" << std::flush;
        entries.push_back(std::move(e));
    }

    /* 2. RVQ 3x10 (3.75 B/pos, K=1024 x 3) */
    {
        CBEntry e{"RVQ_3x10", 0, 3, 1024, R, 30, {}};
        std::vector<double> res = V;
        for (uint32_t st = 0; st < 3; ++st) {
            auto C = kmeans_fit(res, N, R, 1024, 12, 200 + st);
            auto idx = encode_nearest(res, N, R, C, 1024);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < R; ++d) res[static_cast<size_t>(n) * R + d] -= C[static_cast<size_t>(idx[n]) * R + d];
            }
            for (double v : C) e.centroids.push_back(static_cast<float>(v));
        }
        double mse = 0.0; for (double x : res) mse += x * x; mse /= res.size();
        std::cout << "RVQ_3x10 (3.75 B/pos, K=1024x3): recon_mse=" << mse << "\n" << std::flush;
        entries.push_back(std::move(e));
    }

    /* 3. PQ 4x8 (4.00 B/pos, 4x64D, K=256) */
    {
        CBEntry e{"PQ_4x8", 1, 4, 256, 64, 32, {}};
        double mse = 0.0;
        for (uint32_t st = 0; st < 4; ++st) {
            std::vector<double> sub(static_cast<size_t>(N) * 64);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < 64; ++d) sub[static_cast<size_t>(n) * 64 + d] = V[static_cast<size_t>(n) * R + st * 64 + d];
            }
            auto C = kmeans_fit(sub, N, 64, 256, 15, 300 + st);
            auto idx = encode_nearest(sub, N, 64, C, 256);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < 64; ++d) {
                    double diff = sub[static_cast<size_t>(n) * 64 + d] - C[static_cast<size_t>(idx[n]) * 64 + d];
                    mse += diff * diff;
                }
            }
            for (double v : C) e.centroids.push_back(static_cast<float>(v));
        }
        mse /= (static_cast<double>(N) * R);
        std::cout << "PQ_4x8 (4.00 B/pos, 4x64D, K=256): recon_mse=" << mse << "\n" << std::flush;
        entries.push_back(std::move(e));
    }

    /* 4. PQ 2x12 (3.00 B/pos, 2x128D, K=4096) */
    {
        CBEntry e{"PQ_2x12", 1, 2, 4096, 128, 24, {}};
        double mse = 0.0;
        for (uint32_t st = 0; st < 2; ++st) {
            std::vector<double> sub(static_cast<size_t>(N) * 128);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < 128; ++d) sub[static_cast<size_t>(n) * 128 + d] = V[static_cast<size_t>(n) * R + st * 128 + d];
            }
            auto C = kmeans_fit(sub, N, 128, 4096, 8, 400 + st);
            auto idx = encode_nearest(sub, N, 128, C, 4096);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t d = 0; d < 128; ++d) {
                    double diff = sub[static_cast<size_t>(n) * 128 + d] - C[static_cast<size_t>(idx[n]) * 128 + d];
                    mse += diff * diff;
                }
            }
            for (double v : C) e.centroids.push_back(static_cast<float>(v));
        }
        mse /= (static_cast<double>(N) * R);
        std::cout << "PQ_2x12 (3.00 B/pos, 2x128D, K=4096): recon_mse=" << mse << "\n" << std::flush;
        entries.push_back(std::move(e));
    }

    /* 5. PROTO 1x16 (2.00 B/pos, K=4096) */
    {
        CBEntry e{"PROTO_1x16", 2, 1, 4096, R, 16, {}};
        auto C = kmeans_fit(V, N, R, 4096, 8, 500);
        auto idx = encode_nearest(V, N, R, C, 4096);
        double mse = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t d = 0; d < R; ++d) {
                double diff = V[static_cast<size_t>(n) * R + d] - C[static_cast<size_t>(idx[n]) * R + d];
                mse += diff * diff;
            }
        }
        mse /= (static_cast<double>(N) * R);
        for (double v : C) e.centroids.push_back(static_cast<float>(v));
        std::cout << "PROTO_1x16 (2.00 B/pos, K=4096): recon_mse=" << mse << "\n" << std::flush;
        entries.push_back(std::move(e));
    }

    std::ofstream ofs(kOutPath, std::ios::binary);
    uint32_t n_cb = static_cast<uint32_t>(entries.size());
    ofs.write(reinterpret_cast<const char *>(&n_cb), 4);
    for (const auto &e : entries) {
        char nbuf[32] = {0};
        std::strncpy(nbuf, e.name.c_str(), 31);
        ofs.write(nbuf, 32);
        ofs.write(reinterpret_cast<const char *>(&e.mode), 4);
        ofs.write(reinterpret_cast<const char *>(&e.n_stages), 4);
        ofs.write(reinterpret_cast<const char *>(&e.k_per_stage), 4);
        ofs.write(reinterpret_cast<const char *>(&e.sub_dim), 4);
        ofs.write(reinterpret_cast<const char *>(&e.bits_per_pos), 4);
        ofs.write(reinterpret_cast<const char *>(e.centroids.data()),
                  static_cast<std::streamsize>(e.centroids.size() * sizeof(float)));
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Saved " << n_cb << " codebooks to " << kOutPath << " in " << sec << "s\n";
    return 0;
}
