#!/usr/bin/env python3
"""Exact statistical analysis for Phase 7C Controlled low_tau Validation Suite."""

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P7B = ROOT.parent / "phase7b_capacity_study" / "results"
R7C = ROOT / "results"

T_CRIT_2 = 4.302652729911275  # t_{0.025, df=2}


def stats(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    ci = T_CRIT_2 * sd / math.sqrt(n) if n == 3 else 0.0
    return m, sd, ci


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fmt_m_sd(vals, dec=2):
    m, sd, _ = stats(vals)
    return f"{m:.{dec}f} +/- {sd:.{dec}f}"


def fmt_m_ci(vals, dec=2):
    m, _, ci = stats(vals)
    return f"{m:.{dec}f} +/- {ci:.{dec}f}"


def analyze_7c1():
    print("=" * 100)
    print("EXP 7C-1: 17 KB KHL-v3 @ 7,600 STEPS — DEFAULT (b_g4=0.0) vs LOW_TAU (b_g4=-3.0, 3 SEEDS)")
    print("=" * 100)
    b_sat = [r for r in load_csv(P7B / "exp_a_saturation.csv") if r["tag"] == "khl3_high_cap" and int(r["step"]) == 7600]
    t_sat = load_csv(R7C / "exp7c1_saturation.csv")

    b_map = {(r["mode"], int(r["n_pass"]), int(r["n_upd"]), int(r["seed"])): r for r in b_sat}
    t_map = {(r["mode"], int(r["n_pass"]), int(r["n_upd"]), int(r["seed"])): r for r in t_sat}

    for mode in ["fixed_L512", "fixed_L1024", "p7a_upd_gap512"]:
        print(f"\n--- Exp A: {mode} ---")
        keys = sorted({(int(r["n_pass"]), int(r["n_upd"])) for r in t_sat if r["mode"] == mode})
        print(f"{'N':>4} {'U':>3} | {'Default Mean+/-SD (95%CI)':>27} | {'LowTau Mean+/-SD (95%CI)':>27} | {'Delta Mean+/-CI':>17} | {'Wins':>4} | {'LowTau Seeds':>24} | {'Neff_Def->LT':>13}")
        for np_, nu in keys:
            bv = [float(b_map[(mode, np_, nu, s)]["acc_pct"]) for s in (1, 2, 3)]
            tv = [float(t_map[(mode, np_, nu, s)]["acc_pct"]) for s in (1, 2, 3)]
            dv = [tv[i] - bv[i] for i in range(3)]
            bm, bsd, bci = stats(bv)
            tm, tsd, tci = stats(tv)
            dm, dsd, dci = stats(dv)
            wins = sum(1 for d in dv if d > 0)
            ties = sum(1 for d in dv if d == 0)
            wstr = f"{wins}/3" if ties == 0 else f"{wins}W{ties}T"
            neff_b = np_ * bm / 100.0
            neff_t = np_ * tm / 100.0
            s_str = f"[{tv[0]:.2f}, {tv[1]:.2f}, {tv[2]:.2f}]"
            print(f"{np_:>4} {nu:>3} | {bm:6.2f}+/-{bsd:4.2f} (+/-{bci:4.2f}) | {tm:6.2f}+/-{tsd:4.2f} (+/-{tci:4.2f}) | {dm:+6.2f}+/-{dci:5.2f} | {wstr:>4} | {s_str:>24} | {neff_b:5.1f} -> {neff_t:5.1f}")

    # Error breakdown & logit margin on fixed_L1024
    print("\n--- Exp A fixed_L1024: Logit Margin, Cross-Fact Error, First-4 Retention ---")
    for np_ in [16, 32, 48, 64, 96, 128]:
        b_mg = [float(b_map[("fixed_L1024", np_, 0, s)]["mean_logit_margin"]) for s in (1, 2, 3)]
        t_mg = [float(t_map[("fixed_L1024", np_, 0, s)]["mean_logit_margin"]) for s in (1, 2, 3)]
        b_cf = [float(b_map[("fixed_L1024", np_, 0, s)]["false_cross_fact_pct"]) for s in (1, 2, 3)]
        t_cf = [float(t_map[("fixed_L1024", np_, 0, s)]["false_cross_fact_pct"]) for s in (1, 2, 3)]
        b_f4 = [float(b_map[("fixed_L1024", np_, 0, s)]["first4_ret_pct"]) for s in (1, 2, 3)]
        t_f4 = [float(t_map[("fixed_L1024", np_, 0, s)]["first4_ret_pct"]) for s in (1, 2, 3)]
        print(f"N={np_:>3} | Margin: {stats(b_mg)[0]:+6.2f} -> {stats(t_mg)[0]:+6.2f} | CrossFact%: {stats(b_cf)[0]:5.2f} -> {stats(t_cf)[0]:5.2f} | First4%: {stats(b_f4)[0]:5.2f} -> {stats(t_f4)[0]:5.2f}")

    # Distance grid Exp D
    print("\n--- Exp D: Distance Grid (L=512..8192 x N=4..64 + dist_4p2u) ---")
    b_d = [r for r in load_csv(P7B / "exp_d_distance_grid.csv") if r["tag"] == "khl3_high_cap" and int(r["step"]) == 7600]
    t_d = load_csv(R7C / "exp7c1_distance_grid.csv")
    bd_map = {(r["mode"], int(r["eval_L"]), int(r["n_pass"]), int(r["seed"])): float(r["acc_pct"]) for r in b_d}
    td_map = {(r["mode"], int(r["eval_L"]), int(r["n_pass"]), int(r["seed"])): float(r["acc_pct"]) for r in t_d}

    for L in [512, 1024, 2048, 4096, 8192]:
        row = [f"L={L:>4}"]
        for np_ in [4, 16, 32, 48, 64]:
            bv = [bd_map[("dist_grid", L, np_, s)] for s in (1, 2, 3)]
            tv = [td_map[("dist_grid", L, np_, s)] for s in (1, 2, 3)]
            bm, bsd, _ = stats(bv)
            tm, tsd, _ = stats(tv)
            row.append(f"N{np_}:{bm:5.1f}->{tm:5.1f}({tm-bm:+5.1f})")
        bv_u = [bd_map[("dist_4p2u", L, 4, s)] for s in (1, 2, 3)]
        tv_u = [td_map[("dist_4p2u", L, 4, s)] for s in (1, 2, 3)]
        row.append(f"4p2u:{stats(bv_u)[0]:5.1f}->{stats(tv_u)[0]:5.1f}({stats(tv_u)[0]-stats(bv_u)[0]:+5.1f})")
        print(" | ".join(row))

    # Full detail on L=4096 and L=8192 with SD & wins
    print("\n--- Exp D Detail @ L=4096 & L=8192 ---")
    for L in [4096, 8192]:
        for mode, np_ in [("dist_grid", 4), ("dist_grid", 8), ("dist_grid", 16), ("dist_grid", 24),
                          ("dist_grid", 32), ("dist_grid", 48), ("dist_grid", 64), ("dist_4p2u", 4)]:
            bv = [bd_map[(mode, L, np_, s)] for s in (1, 2, 3)]
            tv = [td_map[(mode, L, np_, s)] for s in (1, 2, 3)]
            dv = [tv[i] - bv[i] for i in range(3)]
            bm, bsd, _ = stats(bv)
            tm, tsd, _ = stats(tv)
            dm, _, dci = stats(dv)
            print(f"L={L:>4} {mode:<9} N={np_:>2} | Def={bm:6.2f}+/-{bsd:4.2f} | LT={tm:6.2f}+/-{tsd:4.2f} | Delta={dm:+6.2f}+/-{dci:5.2f} | LT_seeds={[round(x,2) for x in tv]}")

    # Probe F comparison
    print("\n--- Probe F @ Step 7600 (N=32, 48, 64 at L=512 & L=2048) ---")
    b_p = [r for r in load_csv(P7B / "exp_f_failure_probe.csv") if r["tag"] == "khl3_high_cap" and int(r["step"]) == 7600]
    t_p = load_csv(R7C / "exp7c1_failure_probe.csv")
    bp_map = {(int(r["eval_L"]), int(r["n_pass"]), int(r["seed"])): r for r in b_p}
    tp_map = {(int(r["eval_L"]), int(r["n_pass"]), int(r["seed"])): r for r in t_p}
    cols = ["final_acc_pct", "imm_write_acc_pct", "tau_w", "lam_w", "w_gate_w", "gam_w",
            "trP_norm_wN", "write_interf_rel", "gap_decay_rel", "S_erank_last", "key_erank_l0", "readout_cos_ok"]
    for L in [512, 2048]:
        for np_ in [32, 48, 64]:
            print(f"  L={L}, N={np_}:")
            for c in cols:
                bv = [float(bp_map[(L, np_, s)][c]) for s in (1, 2, 3)]
                tv = [float(tp_map[(L, np_, s)][c]) for s in (1, 2, 3)]
                print(f"    {c:<18}: Def={stats(bv)[0]:7.3f}+/-{stats(bv)[1]:5.3f} | LT={stats(tv)[0]:7.3f}+/-{stats(tv)[1]:5.3f} | Delta={stats(tv)[0]-stats(bv)[0]:+7.3f}")


def analyze_7c2():
    print("\n" + "=" * 100)
    print("EXP 7C-2: S5 SHELL GAME & COMBINED SWAP+MEMORY (KHL-v2, 3 SEEDS)")
    print("=" * 100)
    s5 = load_csv(R7C / "exp7c2_s5_swaps.csv")
    cm = load_csv(R7C / "exp7c2_combined_swap_mem.csv")

    by_v = defaultdict(list)
    for r in s5:
        by_v[r["variant"]].append(r)
    print("\n--- S5 Shell Game (Tail-4 Acc %, Mean +/- SD [95% CI]) ---")
    for v, rows in by_v.items():
        parts = [f"{v:<15}"]
        for col in ["acc_L12", "acc_L32", "acc_L64", "acc_L128"]:
            vals = [float(r[col]) for r in rows]
            m, sd, ci = stats(vals)
            parts.append(f"{col}:{m:5.2f}+/-{sd:5.2f}(CI+/-{ci:5.2f})")
        s64 = [round(float(r["acc_L64"]), 1) for r in rows]
        parts.append(f"L64_seeds={s64}")
        print(" | ".join(parts))

    by_vc = defaultdict(list)
    for r in cm:
        by_vc[r["variant"]].append(r)
    print("\n--- Combined Live Swaps + Correlated Memory (Acc %, Mean +/- SD [95% CI]) ---")
    for v, rows in by_vc.items():
        parts = [f"{v:<15}"]
        for col in ["id_swapped_2", "id_postupd", "ex_swapped_6", "ex_postupd"]:
            vals = [float(r[col]) for r in rows]
            m, sd, ci = stats(vals)
            parts.append(f"{col}:{m:5.2f}+/-{sd:5.2f}(CI+/-{ci:5.2f})")
        print(" | ".join(parts))


def analyze_7c3():
    print("\n" + "=" * 100)
    print("EXP 7C-3: 1M REAL GUTENBERG BOOKS (SAME-DATA & SAME-TIME, 3 SEEDS)")
    print("=" * 100)
    for label, fn in [("Same-Data (204,800 tok, 400 steps)", "exp7c3_books_samedata.csv"),
                      ("Same-Time (45.0s CPU)", "exp7c3_books_sametime.csv")]:
        rows = load_csv(R7C / fn)
        by_v = defaultdict(list)
        for r in rows:
            by_v[r["variant"]].append(r)
        base_1x = [float(r["ppl_1x"]) for r in by_v["default_0.0"]]
        base_4x = [float(r["ppl_4x"]) for r in by_v["default_0.0"]]
        print(f"\n--- {label} ---")
        print(f"{'Variant':<18} | {'Steps':>5} | {'Tok/s':>6} | {'PPL@1x Mean+/-SD (CI)':>24} | {'PPL@4x Mean+/-SD (CI)':>24} | {'D(4-1)':>7} | {'dPPL@1x vs Def':>16} | {'Wins':>4} | {'1x Seeds'}")
        for v, vrows in by_v.items():
            vrows = sorted(vrows, key=lambda r: int(r["seed"]))
            p1 = [float(r["ppl_1x"]) for r in vrows]
            p4 = [float(r["ppl_4x"]) for r in vrows]
            d41 = [float(r["delta_4_1"]) for r in vrows]
            tps = [float(r["tok_per_sec"]) for r in vrows]
            st = [float(r["steps"]) for r in vrows]
            dp1 = [p1[i] - base_1x[i] for i in range(3)]
            wins = sum(1 for d in dp1 if d < 0)
            m1, sd1, ci1 = stats(p1)
            m4, sd4, ci4 = stats(p4)
            md, _, cid = stats(dp1)
            print(f"{v:<18} | {stats(st)[0]:5.1f} | {stats(tps)[0]:6.0f} | {m1:6.2f}+/-{sd1:4.2f} (+/-{ci1:5.2f}) | {m4:6.2f}+/-{sd4:4.2f} (+/-{ci4:5.2f}) | {stats(d41)[0]:+7.3f} | {md:+6.2f}+/-{cid:5.2f} | {wins}/3  | {[round(x,2) for x in p1]}")


def analyze_7c4():
    print("\n" + "=" * 100)
    print("EXP 7C-4: 66 KB WIDER MODEL (d32_H4, D=128, H=4, d=32, Step 5200, n=1 Seed 1)")
    print("=" * 100)
    b_g = [r for r in load_csv(P7B / "exp_g_arch_scaling.csv") if r["tag"] == "arch_d32_H4" and int(r["seed"]) == 1]
    t_g = load_csv(R7C / "exp7c4_d32_h4_low_tau.csv")
    bm = {(r["mode"], int(r["eval_L"]), int(r["n_pass"])): r for r in b_g}
    tm = {(r["mode"], int(r["eval_L"]), int(r["n_pass"])): r for r in t_g}

    for mode, L in [("fixed_L512", 512), ("fixed_L1024", 1024), ("dist_grid", 2048), ("dist_grid", 4096)]:
        print(f"\n--- {mode} (L={L}) ---")
        ns = sorted({int(r["n_pass"]) for r in t_g if r["mode"] == mode and int(r["eval_L"]) == L})
        for n in ns:
            br = bm[(mode, L, n)]
            tr = tm[(mode, L, n)]
            ba, ta = float(br["acc_pct"]), float(tr["acc_pct"])
            bmg, tmg = float(br["mean_logit_margin"]), float(tr["mean_logit_margin"])
            bcf, tcf = float(br["false_cross_fact_pct"]), float(tr["false_cross_fact_pct"])
            err_red = (100.0 - ta) / max(1e-9, 100.0 - ba) if ba < 100.0 else 0.0
            print(f"  N={n:>3} | Def={ba:6.2f}% -> LT={ta:6.2f}% (Delta={ta-ba:+6.2f} pp) | Margin: {bmg:+6.2f} -> {tmg:+6.2f} | CrossFact: {bcf:5.2f}% -> {tcf:5.2f}% | Neff: {n*ba/100:5.1f} -> {n*ta/100:5.1f}")

    # Probe comparison for d32_H4
    b_p = [r for r in load_csv(P7B / "exp_f_failure_probe.csv") if r["tag"] == "arch_d32_H4" and int(r["seed"]) == 1]
    t_p = load_csv(R7C / "exp7c4_d32_h4_probe.csv")
    bp = {int(r["n_pass"]): r for r in b_p}
    tp = {int(r["n_pass"]): r for r in t_p}
    print("\n--- Probe F @ Step 5200, L=512 (d32_H4 Default vs LowTau, Seed 1) ---")
    for n in [32, 48, 64]:
        br, tr = bp[n], tp[n]
        print(f"  N={n:>2} | Acc: {float(br['final_acc_pct']):6.2f}->{float(tr['final_acc_pct']):6.2f} | "
              f"tau_w: {float(br['tau_w']):.3f}->{float(tr['tau_w']):.3f} | "
              f"W_Intf: {float(br['write_interf_rel']):.3f}->{float(tr['write_interf_rel']):.3f} | "
              f"GapDec: {float(br['gap_decay_rel']):.4f}->{float(tr['gap_decay_rel']):.4f} | "
              f"erank(S): {float(br['S_erank_last']):.2f}->{float(tr['S_erank_last']):.2f} | "
              f"trP_N: {float(br['trP_norm_wN']):.3f}->{float(tr['trP_norm_wN']):.3f}")


if __name__ == "__main__":
    analyze_7c1()
    analyze_7c2()
    analyze_7c3()
    analyze_7c4()
