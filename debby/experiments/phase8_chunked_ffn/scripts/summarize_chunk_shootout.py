#!/usr/bin/env python3
"""Summarize Phase 8 Chunked FFN + Cross-Coordinator + Sieve head-to-head shootout
with exact 3-seed Mean +/- SD, 3 Separate Cost Axes (Stored, Compute, Physical Read),
and 1-Bit / 2-Bit LM-Head Sieve quality/bandwidth audit."""

import csv
import math
import os
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")

VARS = [
    "combo_a_swiglu",
    "combo_a_swiglu50",
    "d1_chunk_coord",
    "d1_chunk_coord_sieve",
    "d2_compact_coord",
]


def ms(vals):
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    mu = sum(vals) / n
    if n == 1:
        return (mu, 0.0)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    return (mu, sd)


def ceil_align(n_bytes, align):
    return ((n_bytes + align - 1) // align) * align


def three_costs_1m(v):
    """Exact per-layer FFN 3-separate-cost audit at 1M (D=128, H=8, sd=24)."""
    D, sd = 128, 24
    if v == "combo_a_swiglu":
        stored_p = 3 * D * 256
        active_p = stored_p
        flops = 2 * stored_p + 5 * 256
        # Contiguous single block
        ram_fp32 = ceil_align(active_p * 4, 64)
        ssd_q4_raw = int(round(active_p * 0.5625))
        ssd_q4_phys = ceil_align(ssd_q4_raw, 4096)
        amp_q4 = ssd_q4_phys / max(1, ssd_q4_raw)
    elif v == "combo_a_swiglu50":
        stored_p = 3 * D * 128
        active_p = stored_p
        flops = 2 * stored_p + 5 * 128
        ram_fp32 = ceil_align(active_p * 4, 64)
        ssd_q4_raw = int(round(active_p * 0.5625))
        ssd_q4_phys = ceil_align(ssd_q4_raw, 4096)
        amp_q4 = ssd_q4_phys / max(1, ssd_q4_raw)
    elif v in ("d1_chunk_coord", "d1_chunk_coord_sieve"):
        r0, M, k, rc = 32, 8, 3, 28
        stem_p = 3 * D * r0
        chunk_p = 3 * D * rc
        router_p = M * (D + sd + 1)
        coord_p = 2 * D
        stored_p = stem_p + M * chunk_p + router_p + coord_p
        active_p = stem_p + k * chunk_p + router_p + coord_p
        # Include 5 FWHT butterflies (D log2 D = 896 adds each) + coord elementwise
        fwht_ops = (k + 2) * D * 7
        flops = 2 * active_p + 5 * (r0 + k * rc) + fwht_ops + 12 * D
        if v == "d1_chunk_coord_sieve":
            # Stage-1 1-bit sketch (M*D/8 bytes) + Stage-2 5/8 fine router
            router_ram = ceil_align(M * (D // 8 + 2) + 5 * D * 4 + M * (sd + 1) * 4, 64)
        else:
            router_ram = ceil_align(router_p * 4, 64)
        ram_fp32 = ceil_align(stem_p * 4, 64) + k * ceil_align(chunk_p * 4, 64) + router_ram + ceil_align(coord_p * 4, 64)
        # On SSD (Kestrel): stem+router+coord are Quartz RAM-pinned; cold SSD reads k contiguous chunks!
        # For strict apples-to-apples layer comparison (all active weights read from 4KiB SSD sectors):
        stem_q4_raw = int(round((stem_p + router_p + coord_p) * 0.5625))
        chunk_q4_raw = int(round(chunk_p * 0.5625))
        ssd_q4_raw = stem_q4_raw + k * chunk_q4_raw
        ssd_q4_phys = ceil_align(stem_q4_raw, 4096) + k * ceil_align(chunk_q4_raw, 4096)
        amp_q4 = ssd_q4_phys / max(1, ssd_q4_raw)
    else:  # d2_compact_coord
        G, dg, rg = 4, 32, 64
        stage_p = G * 3 * dg * rg
        stored_p = 2 * stage_p + D
        active_p = stored_p
        fwht_ops = 4 * D * 7
        flops = 2 * active_p + 5 * (2 * G * rg) + fwht_ops + 8 * D
        ram_fp32 = ceil_align(active_p * 4, 64)
        ssd_q4_raw = int(round(active_p * 0.5625))
        ssd_q4_phys = ceil_align(ssd_q4_raw, 4096)
        amp_q4 = ssd_q4_phys / max(1, ssd_q4_raw)
    return {
        "stored_p": stored_p,
        "active_p": active_p,
        "stored_fp32_b": stored_p * 4,
        "stored_q4_b": int(round(stored_p * 0.5625)),
        "flops": flops,
        "ram_fp32_b": ram_fp32,
        "ssd_q4_phys_b": ssd_q4_phys,
        "ssd_amp_q4": amp_q4,
    }


def load_csv(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main():
    books = load_csv("chunk_books.csv")
    pc = load_csv("chunk_passcode.csv")
    s5 = load_csv("chunk_s5.csv")
    sieve = load_csv("chunk_sieve.csv")

    lines = ["# Phase 8 Chunked Parallel-Thinking FFN + Cross-Coordinator + Sieve — Head-to-Head Summary\n"]
    lines.append("All 5 variants run on the exact 5/5 Gate Winner trunk (`KHL-v3 + within-head wrap + RSLN v1 + Geo-AdamW v1`), fresh seeds `7, 8, 9` (`701, 802, 903` for `S5`).\n")

    # 1. Quality & Speed Table
    lines.append("## 1. 3-Seed Quality & Speed Head-to-Head\n")
    lines.append("| Variant | 1M Params (Active FFN%) | SD `p3_1x` | SD `val13_1x` | `|Δ(4×-1×)|` p3/v13 | ST `p3_1x` (`45s` 4T) | ST `tok/s` | PC `N32 / N64 / C3b` (%) | `S5` `L12 / L32 / L64` (%) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    ref_sd_p3 = None
    ref_sd_v13 = None
    ref_st_p3 = None
    base_ffn = three_costs_1m("combo_a_swiglu")["active_p"]

    for v in VARS:
        bsd = [r for r in books if r["variant"] == v and r["mode"] == "samedata"]
        bst = [r for r in books if r["variant"] == v and r["mode"] == "sametime"]
        bpc = [r for r in pc if r["variant"] == v]
        bs5 = [r for r in s5 if r["variant"] == v]
        if not bsd:
            continue
        params = int(bsd[0]["params"])
        act_pct = 100.0 * three_costs_1m(v)["active_p"] / base_ffn
        p3_m, p3_s = ms([float(r["p3_1x"]) for r in bsd])
        v13_m, v13_s = ms([float(r["val13_1x"]) for r in bsd])
        d4p = sum(abs(float(r["p3_delta_4_1"])) for r in bsd) / len(bsd)
        d4v = sum(abs(float(r["val13_delta_4_1"])) for r in bsd) / len(bsd)
        st_m, st_s = ms([float(r["p3_1x"]) for r in bst]) if bst else (0.0, 0.0)
        tps_m, _ = ms([float(r["tok_s"]) for r in bst]) if bst else (0.0, 0.0)
        n32, _ = ms([float(r["acc_n32"]) for r in bpc]) if bpc else (0.0, 0.0)
        n64, _ = ms([float(r["acc_n64"]) for r in bpc]) if bpc else (0.0, 0.0)
        c3b, _ = ms([float(r["acc_c3b"]) for r in bpc]) if bpc else (0.0, 0.0)
        l12, _ = ms([float(r["acc_L12"]) for r in bs5]) if bs5 else (0.0, 0.0)
        l32, _ = ms([float(r["acc_L32"]) for r in bs5]) if bs5 else (0.0, 0.0)
        l64, _ = ms([float(r["acc_L64"]) for r in bs5]) if bs5 else (0.0, 0.0)
        if v == "combo_a_swiglu":
            ref_sd_p3, ref_sd_v13, ref_st_p3 = p3_m, v13_m, st_m
        lines.append(
            f"| `{v}` | `{params:,}` (`{act_pct:.1f}%`) | `{p3_m:.2f} ± {p3_s:.2f}` | `{v13_m:.2f} ± {v13_s:.2f}` | "
            f"`{d4p:.3f} / {d4v:.3f}` | `{st_m:.2f} ± {st_s:.2f}` | `{tps_m:,.0f}` | "
            f"`{n32:.2f} / {n64:.2f} / {c3b:.2f}` | `{l12:.2f} / {l32:.2f} / {l64:.2f}` |"
        )

    # 2. Exact 3 Separate Cost Axes
    lines.append("\n## 2. Exact 3-Separate-Cost Audit (Per-Layer FFN @ 1M, D=128)\n")
    lines.append("| Variant | Cost 1: Stored Bytes (`FP32` / `Q4_0`) | Cost 2: Active FLOPs/tok (`% of SwiGLU@100`) | Cost 3a: RAM Phys Read (`64B CL FP32`) | Cost 3b: SSD Phys Read (`4KiB Q4_0`, Amp) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    base_fl = three_costs_1m("combo_a_swiglu")["flops"]
    for v in VARS:
        c = three_costs_1m(v)
        lines.append(
            f"| `{v}` | `{c['stored_fp32_b']:,} B` / `{c['stored_q4_b']:,} B` | "
            f"`{c['flops']:,}` (`{100.0 * c['flops'] / base_fl:.1f}%`) | "
            f"`{c['ram_fp32_b']:,} B` (`{100.0 * c['ram_fp32_b'] / three_costs_1m('combo_a_swiglu')['ram_fp32_b']:.1f}%`) | "
            f"`{c['ssd_q4_phys_b']:,} B` (`{c['ssd_amp_q4']:.2f}×` amp) |"
        )

    # 3. 1-Bit & 2-Bit LM-Head Sieve Audit
    if sieve:
        lines.append("\n## 3. Zero-Retrain 1-Bit & 2-Bit LM-Head Sieve Quality & Bandwidth Audit (`p3_test`, 1,280 targets × 3 seeds)\n")
        lines.append("| Variant | Sieve Mode | Exact PPL | Sieve PPL (`ΔPPL`) | Top-1 Match | Target Recall | Mean KL (nats) | BW Ratio (`FP32` / `Q4_0`) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        grp = defaultdict(list)
        for r in sieve:
            grp[(r["variant"], int(r["bits"]), int(r["top_k"]))].append(r)
        for v in VARS:
            for bits in (1, 2):
                for tk in (64, 128, 256):
                    rs = grp.get((v, bits, tk), [])
                    if not rs:
                        continue
                    ex_m, _ = ms([float(r["exact_ppl"]) for r in rs])
                    sv_m, _ = ms([float(r["sieve_ppl"]) for r in rs])
                    dp_m, _ = ms([float(r["delta_ppl"]) for r in rs])
                    t1_m, _ = ms([float(r["top1_match_pct"]) for r in rs])
                    tr_m, _ = ms([float(r["target_recall_pct"]) for r in rs])
                    kl_m, _ = ms([float(r["mean_kl"]) for r in rs])
                    bw32 = float(rs[0]["bw_ratio_fp32"]) * 100.0
                    bw4 = float(rs[0]["bw_ratio_q4"]) * 100.0
                    lines.append(
                        f"| `{v}` | `{bits}-bit Top-{tk}` | `{ex_m:.2f}` | `{sv_m:.2f}` (`{dp_m:+.2f}`) | "
                        f"`{t1_m:.2f}%` | `{tr_m:.2f}%` | `{kl_m:.4f}` | `{bw32:.1f}%` / `{bw4:.1f}%` |"
                    )

    out_path = os.path.join(RES, "chunk_summary.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
