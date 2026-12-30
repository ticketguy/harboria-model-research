#include "p8a_probes.h"
#include <cmath>
#include <cstdio>
#include <vector>

static int check_mode(P8aConfig cfg, const char *label, double eps=1e-6, double rtol=1e-5, double atol=1e-7) {
    P8aModel m; p8a_model_init(&m, cfg, 777ULL, 1);
    int L = 6;
    std::vector<int> tok(L), tgt(L);
    for (int t=0;t<L;++t) { tok[t]=(t*5+1)%cfg.V; tgt[t]=(t>=1)?((t*3+2)%cfg.V):-1; }
    p8a_model_zero_grad(&m);
    p8a_forward_backward(&m, tok.data(), tgt.data(), L);
    std::vector<double> ag(m.n_params); for (size_t i=0;i<m.n_params;++i) ag[i]=(double)m.grads[i];
    double mr=0, ma=0; size_t wi=0; int fails=0;
    for (size_t i=0;i<m.n_params;++i) {
        f32 o=m.params[i];
        m.params[i]=o+(f32)eps; double lp=p8a_forward(&m, tok.data(), tgt.data(), L, nullptr);
        m.params[i]=o-(f32)eps; double lm=p8a_forward(&m, tok.data(), tgt.data(), L, nullptr);
        m.params[i]=o;
        double ng=(lp-lm)/(2.0*eps), ae=std::fabs(ag[i]-ng);
        double re=ae/std::fmax(1e-8, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        if (ae>ma) ma=ae;
        if (ae>atol && re>mr) { mr=re; wi=i; }
        if (ae>atol && re>rtol) fails++;
    }
    std::printf("%-22s | params=%5zu | max_rel=%.3e | max_abs=%.3e | worst=%zu | %s\n",
                label, m.n_params, mr, ma, wi, fails==0?"PASS":"FAIL");
    p8a_model_free(&m); return fails==0?0:1;
}

static int check_patch2(P8aConfig cfg, double eps=1e-6, double rtol=1e-5, double atol=1e-7) {
    P8aModel m; p8a_model_init(&m, cfg, 888ULL, 1);
    int Lp = 4;
    std::vector<int> bi(2*Lp), tn(2*Lp);
    for (int t=0;t<2*Lp;++t) { bi[t]=(t*7+3)%cfg.V; tn[t]=(t>=2)?((t*11+5)%cfg.V):-1; }
    p8a_model_zero_grad(&m);
    p8a_patch2_forward_backward(&m, bi.data(), tn.data(), Lp);
    std::vector<double> ag(m.n_params); for (size_t i=0;i<m.n_params;++i) ag[i]=(double)m.grads[i];
    double mr=0, ma=0; size_t wi=0; int fails=0;
    for (size_t i=0;i<m.n_params;++i) {
        f32 o=m.params[i];
        m.params[i]=o+(f32)eps; double lp=p8a_patch2_forward(&m, bi.data(), tn.data(), Lp);
        m.params[i]=o-(f32)eps; double lm=p8a_patch2_forward(&m, bi.data(), tn.data(), Lp);
        m.params[i]=o;
        double ng=(lp-lm)/(2.0*eps), ae=std::fabs(ag[i]-ng);
        double re=ae/std::fmax(1e-8, std::fmax(std::fabs(ag[i]), std::fabs(ng)));
        if (ae>ma) ma=ae;
        if (ae>atol && re>mr) { mr=re; wi=i; }
        if (ae>atol && re>rtol) fails++;
    }
    std::printf("%-22s | params=%5zu | max_rel=%.3e | max_abs=%.3e | worst=%zu | %s\n",
                "p5b_byte_patch2", m.n_params, mr, ma, wi, fails==0?"PASS":"FAIL");
    p8a_model_free(&m); return fails==0?0:1;
}

int main() {
    std::printf("=======================================================================================\n");
    std::printf("  PHASE 8A FULL-STACK PROBES FP64 GRADCHECK (100%% of Parameters, eps=1e-6)\n");
    std::printf("=======================================================================================\n");
    int bad = 0;
    bad += check_mode({ P8A_BASE,         24, 16, 24, 2, 2, 12, 0, 0, 0 }, "base_rmsnorm_untied");
    bad += check_mode({ P8A_DYT,          24, 16, 24, 2, 2, 12, 0, 0, 0 }, "p1_dyt_normfree");
    bad += check_mode({ P8A_TIED_HEAD,    24, 16, 24, 2, 2, 12, 0, 0, 0 }, "p2a_tied_head");
    bad += check_mode({ P8A_LOWRANK_HEAD, 24, 16, 24, 2, 2, 12, 8, 0, 0 }, "p2b_lowrank_head");
    bad += check_mode({ P8A_MHC_2STREAM,  24, 16, 24, 2, 2, 12, 0, 0, 0 }, "p3_mhc_2stream");
    bad += check_patch2({ P8A_BYTE_PATCH2, 16, 8, 12, 2, 1, 8, 0, 0, 0 });
    std::printf("\nTOTAL FAILED: %d\n", bad);
    return bad ? 1 : 0;
}
