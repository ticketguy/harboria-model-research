#!/usr/bin/env python3
import csv
import math
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
ORDER = ["combo_a_swiglu", "d2_v2_par50", "d2_v2_par75", "d12_merged_sieve"]

def ms(vals):
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(v)

def fmt(vals, dec=2):
    m, s = ms(vals)
    return f"{m:.{dec}f} +/- {s:.{dec}f}"

def read_csv(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))

books = read_csv("v2_books.csv")
diag  = read_csv("v2_diag.csv")
sieve = read_csv("v2_sieve.csv")
passc = read_csv("v2_passcode.csv")
s5    = read_csv("v2_s5.csv")

print("# Phase 8 Chunked V2 Summary (Parallel D2 v2 + Merged D1+D2 Kestrel + 2-Bit Sieve)\n")

print("## 1. Books 1M — Same-Data (400 steps, 1T) & Same-Time (45s, 4T)\n")
for mode in ["samedata", "sametime"]:
    print(f"### Mode: `{mode}`\n")
    print("| Variant | Total Params | FFN Stored | FFN Active | tok/s | p3_test 1x | val13 1x | p3 4x-1x | val13 4x-1x | p3 shuf+ | val13 shuf+ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in ORDER:
        rows = [r for r in books if r["variant"] == v and r["mode"] == mode]
        if not rows:
            continue
        p = int(rows[0]["params"])
        fs = int(rows[0]["ffn_stored_p"])
        fa = int(rows[0]["ffn_active_p"])
        print(
            f"| `{v}` | {p:,} | {fs:,} | {fa:,} | "
            f"{fmt([float(r['tok_s']) for r in rows], 0)} | "
            f"{fmt([float(r['p3_1x']) for r in rows])} | "
            f"{fmt([float(r['val13_1x']) for r in rows])} | "
            f"{fmt([float(r['p3_delta_4_1']) for r in rows])} | "
            f"{fmt([float(r['val13_delta_4_1']) for r in rows])} | "
            f"{fmt([float(r['p3_shuf_gain']) for r in rows])} | "
            f"{fmt([float(r['val13_shuf_gain']) for r in rows])} |"
        )
    print()

print("## 2. Root-Cause Diagnostic: WHY Does Design 2 Lose ~3.5–3.9 PPL to SwiGLU@100? (NLL Delta vs `combo_a_swiglu`)\n")
for split in ["p3_test", "val13"]:
    print(f"### Split: `{split}`\n")
    cols = [
        ("B0_top10", "nll_B0_top10"),
        ("B1_10_99", "nll_B1_10_99"),
        ("B2_100_499", "nll_B2_100_499"),
        ("B3_rare500", "nll_B3_rare500"),
        ("BG_low", "nll_BG_low"),
        ("BG_mid", "nll_BG_mid"),
        ("BG_high", "nll_BG_high"),
        ("in_ctx", "nll_in_ctx"),
        ("novel", "nll_novel"),
        ("bg_rep", "nll_bg_rep"),
        ("bg_nov", "nll_bg_nov"),
    ]
    base_rows = [r for r in diag if r["variant"] == "combo_a_swiglu" and r["split"] == split]
    base_m = {k: ms([float(r[c]) for r in base_rows])[0] for k, c in cols}
    print("| Variant | " + " | ".join(k for k, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for v in ORDER:
        rows = [r for r in diag if r["variant"] == v and r["split"] == split]
        if not rows:
            continue
        cells = []
        for k, c in cols:
            m = ms([float(r[c]) for r in rows])[0]
            if v == "combo_a_swiglu":
                cells.append(f"{m:.4f}")
            else:
                cells.append(f"{m:.4f} ({m - base_m[k]:+.4f})")
        print(f"| `{v}` | " + " | ".join(cells) + " |")
    print()

print("### Layer FFN Geometry (`||Delta_ffn|| / ||x_mid||` and `cos(x_mid, Delta_ffn)` on `p3_test`)\n")
print("| Variant | L0 Gain | L1 Gain | L2 Gain | L0 Cos | L1 Cos | L2 Cos |")
print("|---|---:|---:|---:|---:|---:|---:|")
for v in ORDER:
    rows = [r for r in diag if r["variant"] == v and r["split"] == "p3_test"]
    if not rows:
        continue
    print(
        f"| `{v}` | "
        f"{fmt([float(r['L0_gain']) for r in rows], 3)} | "
        f"{fmt([float(r['L1_gain']) for r in rows], 3)} | "
        f"{fmt([float(r['L2_gain']) for r in rows], 3)} | "
        f"{fmt([float(r['L0_cos']) for r in rows], 3)} | "
        f"{fmt([float(r['L1_cos']) for r in rows], 3)} | "
        f"{fmt([float(r['L2_cos']) for r in rows], 3)} |"
    )
print()

print("## 3. Timed 2-Bit & 1-Bit LM-Head Sieve Audit (640 real targets x 3 seeds)\n")
print("| Variant | Bits | Top-K | Exact PPL | Sieve PPL | Delta PPL | Top-1 Match | Tgt Recall | Mean KL | Exact us/tok | Sieve us/tok | Speedup | FP32 BW% | Q4 BW% |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for v in ORDER:
    for bits, tk in [(2, 128), (2, 256), (1, 128)]:
        rows = [r for r in sieve if r["variant"] == v and int(r["bits"]) == bits and int(r["top_k"]) == tk]
        if not rows:
            continue
        print(
            f"| `{v}` | {bits}-bit | {tk} | "
            f"{ms([float(r['exact_ppl']) for r in rows])[0]:.2f} | "
            f"{ms([float(r['sieve_ppl']) for r in rows])[0]:.2f} | "
            f"{ms([float(r['delta_ppl']) for r in rows])[0]:+.2f} | "
            f"{ms([float(r['top1_match_pct']) for r in rows])[0]:.2f}% | "
            f"{ms([float(r['target_recall_pct']) for r in rows])[0]:.2f}% | "
            f"{ms([float(r['mean_kl']) for r in rows])[0]:.5f} | "
            f"{ms([float(r['exact_us_tok']) for r in rows])[0]:.1f} | "
            f"{ms([float(r['sieve_us_tok']) for r in rows])[0]:.1f} | "
            f"{ms([float(r['speedup_x']) for r in rows])[0]:.2f}x | "
            f"{ms([float(r['bw_fp32_ratio']) for r in rows])[0]*100:.1f}% | "
            f"{ms([float(r['bw_q4_ratio']) for r in rows])[0]*100:.1f}% |"
        )
print()

print("## 4. 126K Passcode & C3b Interference (3 seeds)\n")
print("| Variant | Params | N32 Acc% | N64 Acc% | C3b Acc% | C3b Drop | CF_N64% |")
print("|---|---:|---:|---:|---:|---:|---:|")
for v in ORDER:
    rows = [r for r in passc if r["variant"] == v]
    if not rows:
        continue
    print(
        f"| `{v}` | {int(rows[0]['params']):,} | "
        f"{fmt([float(r['acc_n32']) for r in rows])} | "
        f"{fmt([float(r['acc_n64']) for r in rows])} | "
        f"{fmt([float(r['acc_c3b']) for r in rows])} | "
        f"{fmt([float(r['c3b_drop']) for r in rows])} | "
        f"{fmt([float(r['cf_n64']) for r in rows])} |"
    )
print()

print("## 5. S5 H=4 Algebraic State-Tracking (3 seeds)\n")
print("| Variant | Params | L=12 Acc% | L=32 Acc% | L=64 Acc% |")
print("|---|---:|---:|---:|---:|")
for v in ORDER:
    rows = [r for r in s5 if r["variant"] == v]
    if not rows:
        continue
    print(
        f"| `{v}` | {int(rows[0]['params']):,} | "
        f"{fmt([float(r['acc_L12']) for r in rows])} | "
        f"{fmt([float(r['acc_L32']) for r in rows])} | "
        f"{fmt([float(r['acc_L64']) for r in rows])} |"
    )
print()
