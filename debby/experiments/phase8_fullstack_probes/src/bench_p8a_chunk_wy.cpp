#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

/* =========================================================================
 *  PROBE P7: CHUNKWISE FROZEN-P WY APPROXIMATION & SPD PRECISION AUDIT
 *  Measures exact step-by-step KHL-v3 vs:
 *    1) Chunk-frozen-P approximation (P_t held constant at chunk start while
 *       rank-1 Kalman/Householder updates run on S_t inside chunk C=8,16,32)
 *    2) Numerical precision truncation of P_t (FP32 vs BF16 vs FP16) tracking
 *       minimum eigenvalue min_eig(P_t) and symmetry/SPD survival over L=1024!
 *    3) Backward activation memory ratio (5*L*H*d^2 exact vs chunk-checkpointed)
 * ========================================================================= */

static inline float to_bf16(float x) {
    uint32_t u; __builtin_memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    __builtin_memcpy(&x, &u, 4);
    return x;
}

static inline float to_fp16_approx(float x) {
    /* IEEE-754 half-precision dynamic range & 10-bit mantissa emulation */
    if (x == 0.0f) return 0.0f;
    float ax = std::fabs(x);
    if (ax > 65504.0f) return x > 0 ? 65504.0f : -65504.0f;
    if (ax < 6.1035e-5f) return 0.0f;
    int e; float m = std::frexp(ax, &e);
    float qm = std::round(m * 2048.0f) / 2048.0f;
    return std::copysign(std::ldexp(qm, e), x);
}

static double min_eig_sym(const std::vector<double> &A_in, int d) {
    /* Jacobi eigenvalue algorithm for small symmetric d x d matrix */
    std::vector<double> A = A_in;
    for (int it = 0; it < 200; ++it) {
        int p = 0, q = 1; double mx = 0.0;
        for (int i = 0; i < d; ++i)
            for (int j = i + 1; j < d; ++j)
                if (std::fabs(A[i*d+j]) > mx) { mx = std::fabs(A[i*d+j]); p = i; q = j; }
        if (mx < 1e-12) break;
        double app = A[p*d+p], aqq = A[q*d+q], apq = A[p*d+q];
        double phi = 0.5 * std::atan2(2.0 * apq, aqq - app);
        double c = std::cos(phi), s = std::sin(phi);
        for (int i = 0; i < d; ++i) {
            if (i != p && i != q) {
                double aip = A[i*d+p], aiq = A[i*d+q];
                A[i*d+p] = A[p*d+i] = c * aip - s * aiq;
                A[i*d+q] = A[q*d+i] = s * aip + c * aiq;
            }
        }
        A[p*d+p] = c*c*app - 2.0*s*c*apq + s*s*aqq;
        A[q*d+q] = s*s*app + 2.0*s*c*apq + c*c*aqq;
        A[p*d+q] = A[q*d+p] = 0.0;
    }
    double mn = A[0];
    for (int i = 1; i < d; ++i) if (A[i*d+i] < mn) mn = A[i*d+i];
    return mn;
}

static void run_seq(int L, int d, int chunk, int prec_mode,
                    const std::vector<double> &K, const std::vector<double> &Q,
                    const std::vector<double> &V, const std::vector<double> &lam,
                    const std::vector<double> &wg, const std::vector<double> &gam,
                    const std::vector<double> &tau,
                    std::vector<double> &O, double &min_eig_all, double &max_asym) {
    int dd = d * d;
    std::vector<double> S(dd, 0.0), P(dd, 0.0), P_frozen(dd, 0.0), Pt(dd), Pm(dd), Sm(dd);
    for (int i = 0; i < d; ++i) { S[i*d+i] = 0.2; P[i*d+i] = 1.0; }
    min_eig_all = 1.0; max_asym = 0.0;

    for (int t = 0; t < L; ++t) {
        if (chunk > 0 && (t % chunk == 0)) P_frozen = P;
        const std::vector<double> &P_use = (chunk > 0) ? P_frozen : P;
        double lt = lam[t], wt = wg[t], gt = gam[t], tt = tau[t];
        const double *kt = &K[t*d], *qt = &Q[t*d], *vt = &V[t*d];

        std::vector<double> u(d, 0.0), pvec(d, 0.0);
        double alpha = 0.0;
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                double ptv = lt * P_use[i*d+j] + (i == j ? 1.0 - lt : 0.0);
                Pt[i*d+j] = ptv; u[i] += ptv * kt[j]; pvec[i] += S[i*d+j] * kt[j];
            }
            alpha += kt[i] * u[i];
        }
        double eta = wt / (1.0 + wt * alpha);
        /* Note: exact S update uses u from P_use (enables parallel WY within chunk when chunk > 0!) */
        std::vector<double> qS(d, 0.0), z(d, 0.0);
        for (int i = 0; i < d; ++i) {
            double ee = (vt[i] - gt * pvec[i]) * eta;
            for (int j = 0; j < d; ++j) {
                Sm[i*d+j] = gt * S[i*d+j] + ee * u[j];
                qS[i] += Sm[i*d+j] * kt[j];
            }
        }
        /* Always advance true P accurately (at end of chunk in chunk-WY, or every step here) */
        std::vector<double> u_real(d, 0.0), Pt_r(dd); double a_r = 0.0;
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                double ptv = lt * P[i*d+j] + (i == j ? 1.0 - lt : 0.0);
                Pt_r[i*d+j] = ptv; u_real[i] += ptv * kt[j];
            }
            a_r += kt[i] * u_real[i];
        }
        double eta_r = wt / (1.0 + wt * a_r);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                Pm[i*d+j] = Pt_r[i*d+j] - eta_r * u_real[i] * u_real[j];
                z[i] += Pm[i*d+j] * kt[j];
            }
        double zeta = 0.0; for (int i = 0; i < d; ++i) zeta += kt[i] * z[i];
        double t2z = tt * tt * zeta;
        for (int i = 0; i < d; ++i) {
            double oa = 0.0;
            for (int j = 0; j < d; ++j) {
                S[i*d+j] = Sm[i*d+j] - tt * qS[i] * kt[j];
                double pv = Pm[i*d+j] - tt * (z[i]*kt[j] + kt[i]*z[j]) + t2z * kt[i]*kt[j];
                if (prec_mode == 1) pv = (double)(float)pv;
                else if (prec_mode == 2) pv = (double)to_bf16((float)pv);
                else if (prec_mode == 3) pv = (double)to_fp16_approx((float)pv);
                P[i*d+j] = pv;
                oa += S[i*d+j] * qt[j];
            }
            O[t*d+i] = oa;
        }
        if ((t + 1) % 64 == 0 || t == L - 1) {
            for (int i = 0; i < d; ++i)
                for (int j = i + 1; j < d; ++j)
                    max_asym = std::max(max_asym, std::fabs(P[i*d+j] - P[j*d+i]));
            std::vector<double> Ps(dd);
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j) Ps[i*d+j] = 0.5 * (P[i*d+j] + P[j*d+i]);
            min_eig_all = std::min(min_eig_all, min_eig_sym(Ps, d));
        }
    }
}

int main() {
    const int L = 1024, d = 16;
    std::mt19937_64 rng(4242ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<double> K(L*d), Q(L*d), V(L*d), lam(L), wg(L), gam(L), tau(L);
    for (int t = 0; t < L; ++t) {
        double nk = 0, nq = 0;
        for (int i = 0; i < d; ++i) { K[t*d+i]=nd(rng); Q[t*d+i]=nd(rng); V[t*d+i]=nd(rng)*0.5; nk+=K[t*d+i]*K[t*d+i]; nq+=Q[t*d+i]*Q[t*d+i]; }
        nk = std::sqrt(nk); nq = std::sqrt(nq);
        for (int i = 0; i < d; ++i) { K[t*d+i]/=nk; Q[t*d+i]/=nq; }
        lam[t] = 0.90 + 0.08 * ud(rng);
        wg[t]  = 0.25 + 0.65 * ud(rng);
        gam[t] = 0.95 + 0.045 * ud(rng);
        tau[t] = 0.05 + 0.20 * ud(rng); /* realistic low-tau regime */
    }
    std::vector<double> O_ref(L*d), O_cur(L*d);
    double me, ma;
    run_seq(L, d, 0, 0, K, Q, V, lam, wg, gam, tau, O_ref, me, ma);

    FILE *fp = std::fopen("results/p8a_chunk_wy_audit.csv", "w");
    std::fprintf(fp, "mode,chunk,prec,rel_l2_err,max_abs_err,min_eig_P,max_asym_P,bwd_cache_ratio\n");
    std::printf("mode,chunk,prec,rel_l2_err,max_abs_err,min_eig_P,max_asym_P,bwd_cache_ratio\n");
    double ref_n = 0; for (double x : O_ref) ref_n += x*x; ref_n = std::sqrt(ref_n);

    auto report = [&](const char *nm, int ch, const char *pr, int pm) {
        run_seq(L, d, ch, pm, K, Q, V, lam, wg, gam, tau, O_cur, me, ma);
        double e2 = 0, mx = 0;
        for (int i = 0; i < L*d; ++i) { double e = O_cur[i] - O_ref[i]; e2 += e*e; mx = std::max(mx, std::fabs(e)); }
        double rerr = std::sqrt(e2) / std::max(1e-12, ref_n);
        double ratio = (ch == 0) ? 1.0 : ((double)(ch) / 5.0); /* vs 5*L*d^2 full exact cache */
        double bwd_ratio = (ch == 0) ? 1.0 : (1.0 / 5.0 + 1.0 / (double)ch); /* 1*S_chunk_ckpt + 1*P_ckpt */
        (void)ratio;
        std::fprintf(fp, "%s,%d,%s,%.4e,%.4e,%.4e,%.4e,%.3f\n", nm, ch, pr, rerr, mx, me, ma, bwd_ratio);
        std::printf("%s,%d,%s,%.4e,%.4e,%.4e,%.4e,%.3f\n", nm, ch, pr, rerr, mx, me, ma, bwd_ratio);
    };
    report("exact_fp64", 0, "fp64", 0);
    report("exact_fp32", 0, "fp32", 1);
    report("exact_bf16", 0, "bf16", 2);
    report("exact_fp16", 0, "fp16", 3);
    report("chunk_wy_8", 8, "fp32", 1);
    report("chunk_wy_16", 16, "fp32", 1);
    report("chunk_wy_32", 32, "fp32", 1);
    report("chunk_wy_64", 64, "fp32", 1);
    std::fclose(fp);
    return 0;
}
