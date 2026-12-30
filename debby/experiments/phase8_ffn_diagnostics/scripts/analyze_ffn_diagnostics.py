#!/usr/bin/env python3
"""Aggregate Phase 8 FFN Responsibility Diagnostics across 3 seeds (4,5,6) and all 6 axes."""

from __future__ import annotations

import csv
import math
import os
import statistics
import struct
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

RAW_DIR = Path("results/raw")
OUT_DIR = Path("results")
SEEDS = [4, 5, 6]
VARIANTS = ["swiglu_100", "swiglu_50", "noffn_0", "sgb_100", "sgb_50", "scad_50"]
SPLITS = ["p3_test", "val13"]

# Exact 1M KHL-v3 architecture parameters (V=2048, D=128, H=8, d=16, L=3)
V_VOCAB = 2048
D_MODEL = 128
H_HEADS = 8
N_LAYERS = 3
NON_FFN_PARAMS = 785_979  # Total KHL-v3 params minus FFN: 1,080,891 - 3*98,304 = 785,979
NON_FFN_FLOPS_PER_LAYER = (
    # RMSNorm1 + RMSNorm2 + Q,K,V,O + W_bind + 4 gates + KHL(S,P) + Laplace
    2 * (4 * D_MODEL)
    + 2 * (5 * D_MODEL * D_MODEL)  # Wq,Wk,Wv,Wo,W_bind
    + 2 * (4 * H_HEADS * D_MODEL)  # 4 gates
    + H_HEADS * (12 * 16 * 16 + 10 * 16)  # approx KHL rank-1/rank-2 step
    + 64 * 12  # Laplace LTI bank
)


def fmt_ms(vals: List[float], digits: int = 2, signed: bool = False) -> str:
    if not vals:
        return "n/a"
    mu = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    spec = f"{mu:+.{digits}f}" if signed else f"{mu:.{digits}f}"
    return f"{spec} +/- {sd:.{digits}f}"


def load_csv(path: Path) -> List[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def load_targets_bin(path: Path) -> List[Tuple[float, float, int, int, int, int, int, int]]:
    # struct TargetDiag { float nll, float h_own, u16 tok, u16 rank, u8 flags, u8 top1, u8 top5, u8 bgb; }
    rec = struct.Struct("<ffHHBBBB")
    data = path.read_bytes()
    assert len(data) % rec.size == 0, f"Corrupt target dump: {path}"
    return list(rec.iter_unpack(data))


def align_up(n: int, gran: int) -> int:
    return ((n + gran - 1) // gran) * gran


def compute_three_costs(variant: str) -> dict:
    """Compute exact 3 separate costs: Stored Size (bytes), Compute (FLOPs/tok), Physical Read Traffic (bytes/tok)."""
    D, S = D_MODEL, 3 * H_HEADS
    if variant == "swiglu_100":
        M = 256
        ffn_p = 3 * M * D
        ffn_flops = 6 * M * D + 2 * M  # 2*Wg + 2*Wu + 2*Wd + SiLU*mul
        active_p = ffn_p
        # Dense contiguous matrices: cache-line (64B) & page (4KiB) aligned reads
        phys_read_fp32_cl = align_up(ffn_p * 4, 64)
        phys_read_fp32_4k = align_up(ffn_p * 4, 4096)
        phys_read_q4_4k = align_up((ffn_p * 9) // 16, 4096)  # Q4_0 = 18B / 32 weights = 0.5625 B/w
    elif variant == "swiglu_50":
        M = 128
        ffn_p = 3 * M * D
        ffn_flops = 6 * M * D + 2 * M
        active_p = ffn_p
        phys_read_fp32_cl = align_up(ffn_p * 4, 64)
        phys_read_fp32_4k = align_up(ffn_p * 4, 4096)
        phys_read_q4_4k = align_up((ffn_p * 9) // 16, 4096)
    elif variant == "noffn_0":
        ffn_p = 0
        ffn_flops = 0
        active_p = 0
        phys_read_fp32_cl = 0
        phys_read_fp32_4k = 0
        phys_read_q4_4k = 0
    elif variant == "sgb_100":
        B, r = 8, 32
        ffn_p = B * (D + S + 1) + 3 * B * r * D
        ffn_flops = 2 * B * (D + S) + 6 * B * r * D + 3 * B * r + 4 * B
        active_p = ffn_p  # Soft mixture activates all B experts densely!
        phys_read_fp32_cl = align_up(ffn_p * 4, 64)
        phys_read_fp32_4k = align_up(ffn_p * 4, 4096)
        phys_read_q4_4k = align_up((ffn_p * 9) // 16, 4096)
    elif variant == "sgb_50":
        B, r = 8, 16
        ffn_p = B * (D + S + 1) + 3 * B * r * D
        ffn_flops = 2 * B * (D + S) + 6 * B * r * D + 3 * B * r + 4 * B
        active_p = ffn_p
        phys_read_fp32_cl = align_up(ffn_p * 4, 64)
        phys_read_fp32_4k = align_up(ffn_p * 4, 4096)
        phys_read_q4_4k = align_up((ffn_p * 9) // 16, 4096)
    elif variant == "scad_50":
        M, K = 191, 16
        ffn_p = M * (2 * D + 1) + D
        # Dense key scoring (all M rows read!) + top-K value rows read (random rows) + scale
        key_p = M * D + M
        val_active_p = K * D
        active_p = key_p + val_active_p + D
        ffn_flops = 2 * M * D + M + 2 * K * D + 4 * K + D
        # Physical read traffic: dense Keys + bias (contiguous) + K separate value rows (each row = 128*4=512B!)
        # From RAM: 512B is 8 exact 64B cache lines (amp = 1.0x on CPU cache line).
        # From SSD/NVMe: each random 512B value row requires a 4096B sector read if uncoalesced (8.0x read amp)!
        phys_read_fp32_cl = align_up(key_p * 4, 64) + K * align_up(D * 4, 64) + align_up(D * 4, 64)
        phys_read_fp32_4k = align_up(key_p * 4, 4096) + K * align_up(D * 4, 4096) + align_up(D * 4, 4096)
        # Q4_0 row size: 128 * 9 / 16 = 72 B -> 4096B sector amp = 56.9x if uncoalesced!
        phys_read_q4_4k = align_up((key_p * 9) // 16, 4096) + K * align_up((D * 9) // 16, 4096) + align_up((D * 9) // 16, 4096)
    else:
        raise ValueError(variant)

    total_p = NON_FFN_PARAMS + ffn_p
    total_flops = N_LAYERS * (NON_FFN_FLOPS_PER_LAYER + ffn_flops) + 2 * V_VOCAB * D
    return {
        "variant": variant,
        "ffn_params_layer": ffn_p,
        "total_params": total_p,
        "stored_fp32_bytes_layer": ffn_p * 4,
        "stored_q4_bytes_layer": (ffn_p * 9) // 16,
        "stored_fp32_bytes_model": total_p * 4,
        "ffn_flops_layer": ffn_flops,
        "ffn_flops_model": N_LAYERS * ffn_flops,
        "total_flops_model": total_flops,
        "active_ffn_params_layer": active_p,
        "phys_read_fp32_cl_layer": phys_read_fp32_cl,
        "phys_read_fp32_4k_layer": phys_read_fp32_4k,
        "phys_read_q4_4k_layer": phys_read_q4_4k,
        "ssd_4k_amp_fp32": (phys_read_fp32_4k / (active_p * 4)) if active_p > 0 else 1.0,
        "ssd_4k_amp_q4": (phys_read_q4_4k / ((active_p * 9) / 16)) if active_p > 0 else 1.0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    freq_rows: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    ctx_rows: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    bg_rows: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    repr_rows: Dict[Tuple[str, str, int], List[dict]] = defaultdict(list)

    for v in VARIANTS:
        for s in SEEDS:
            tag = f"{v}_s{s}"
            for r in load_csv(RAW_DIR / f"summary_{tag}.csv"):
                summary_rows[(v, r["split"])].append(r)
            for r in load_csv(RAW_DIR / f"axis1_freq_{tag}.csv"):
                freq_rows[(v, r["split"], r["bucket"])].append(r)
            for r in load_csv(RAW_DIR / f"axis2_ctx_{tag}.csv"):
                ctx_rows[(v, r["split"], r["bucket"])].append(r)
            for r in load_csv(RAW_DIR / f"axis3_bg_{tag}.csv"):
                bg_rows[(v, r["split"], r["bucket"])].append(r)
            for r in load_csv(RAW_DIR / f"axis4_repr_{tag}.csv"):
                repr_rows[(v, r["split"], int(r["layer"]))].append(r)

    # Save Axis 6: 3 Separate Costs
    costs = [compute_three_costs(v) for v in VARIANTS]
    with (OUT_DIR / "diag_axis6_three_costs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(costs[0].keys()))
        w.writeheader()
        w.writerows(costs)

    # Save Overall + Axis 5 Long-Context summary
    ov_out = []
    for sp in SPLITS:
        for v in VARIANTS:
            rs = sorted(summary_rows[(v, sp)], key=lambda x: int(x["seed"]))
            row = {
                "split": sp,
                "variant": v,
                "params": int(rs[0]["params"]),
                "tok_s_mean": round(statistics.mean(float(x["tok_s"]) for x in rs), 1),
                "ffn_pct_time_mean": round(statistics.mean(float(x["ffn_pct_time"]) for x in rs), 2),
                "ppl_1x_mean": round(statistics.mean(float(x["ppl_1x"]) for x in rs), 3),
                "ppl_1x_sd": round(statistics.stdev(float(x["ppl_1x"]) for x in rs), 3),
                "ppl_4x_mean": round(statistics.mean(float(x["ppl_4x"]) for x in rs), 3),
                "delta_4_1_mean": round(statistics.mean(float(x["delta_4_1"]) for x in rs), 3),
                "shuf_gain_mean": round(statistics.mean(float(x["shuf_gain"]) for x in rs), 3),
                "dist_shuf_gain_mean": round(statistics.mean(float(x["dist_shuf_gain"]) for x in rs), 3),
                "mean_h_own": round(statistics.mean(float(x["mean_h_own"]) for x in rs), 4),
                "top1_acc_mean": round(statistics.mean(float(x["top1_acc"]) for x in rs), 3),
                "top5_acc_mean": round(statistics.mean(float(x["top5_acc"]) for x in rs), 3),
            }
            ov_out.append(row)
    with (OUT_DIR / "diag_overall_axis5.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ov_out[0].keys()))
        w.writeheader()
        w.writerows(ov_out)

    # Save Axis 1, 2, 3, 4 aggregates
    def save_bucket(fname: str, src: dict, buckets: List[str]) -> None:
        rows = []
        for sp in SPLITS:
            ref_by_seed = {}
            for b in buckets:
                ref_rs = {int(x["seed"]): x for x in src[("swiglu_100", sp, b)]}
                ref50_rs = {int(x["seed"]): x for x in src[("swiglu_50", sp, b)]}
                ref_by_seed[b] = (ref_rs, ref50_rs)
                for v in VARIANTS:
                    rs = sorted(src[(v, sp, b)], key=lambda x: int(x["seed"]))
                    dnlls = [float(x["nll"]) - float(ref_rs[int(x["seed"])]["nll"]) for x in rs]
                    dppls = [float(x["ppl"]) - float(ref_rs[int(x["seed"])]["ppl"]) for x in rs]
                    dnlls50 = [float(x["nll"]) - float(ref50_rs[int(x["seed"])]["nll"]) for x in rs]
                    rows.append({
                        "split": sp, "bucket": b, "variant": v,
                        "count": int(rs[0]["count"]),
                        "nll_mean": round(statistics.mean(float(x["nll"]) for x in rs), 5),
                        "ppl_mean": round(statistics.mean(float(x["ppl"]) for x in rs), 3),
                        "ppl_sd": round(statistics.stdev(float(x["ppl"]) for x in rs), 3),
                        "dnll_vs_swiglu100_mean": round(statistics.mean(dnlls), 5),
                        "dnll_vs_swiglu100_sd": round(statistics.stdev(dnlls), 5),
                        "dppl_vs_swiglu100_mean": round(statistics.mean(dppls), 3),
                        "dnll_vs_swiglu50_mean": round(statistics.mean(dnlls50), 5),
                        "top1_mean": round(statistics.mean(float(x["top1_acc"]) for x in rs), 3),
                        "top5_mean": round(statistics.mean(float(x["top5_acc"]) for x in rs), 3),
                    })
        with (OUT_DIR / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    save_bucket("diag_axis1_freq.csv", freq_rows, ["B0_top50", "B1_51_250", "B2_251_1000", "B3_1001_2048"])
    save_bucket("diag_axis2_ctx.csv", ctx_rows, [
        "seen_in_ctx", "novel_in_ctx", "bigram_repeat", "bigram_novel",
        "content_seen_gt250", "content_novel_gt250", "rare_seen_gt1000", "rare_novel_gt1000"
    ])
    save_bucket("diag_axis3_bg.csv", bg_rows, ["BG_low_lt3.5", "BG_mid_3.5_5.0", "BG_high_ge5.0"])

    # Exact swiglu_100-reference H_own tertiles + 2D freq x seen_in_ctx cross-tab
    ent_rows = []
    crosstab_rows = []
    for sp in SPLITS:
        # Collect reference target entropies per seed
        tertile_acc = defaultdict(lambda: defaultdict(list))
        ct_acc = defaultdict(lambda: defaultdict(list))
        for s in SEEDS:
            ref_t = load_targets_bin(RAW_DIR / f"targets_swiglu_100_s{s}_{sp}.bin")
            hs = sorted(x[1] for x in ref_t)
            q1 = hs[len(hs) // 3]
            q2 = hs[(2 * len(hs)) // 3]
            ref_nll = [x[0] for x in ref_t]
            for v in VARIANTS:
                vt = load_targets_bin(RAW_DIR / f"targets_{v}_s{s}_{sp}.bin")
                assert len(vt) == len(ref_t)
                b_nll = [[], [], []]
                b_dnll = [[], [], []]
                ct_nll = defaultdict(list)
                ct_dnll = defaultdict(list)
                for i, rec in enumerate(vt):
                    nll, _, _, rk, flags, _, _, _ = rec
                    ref_h = ref_t[i][1]
                    tb = 0 if ref_h < q1 else (1 if ref_h < q2 else 2)
                    b_nll[tb].append(nll)
                    b_dnll[tb].append(nll - ref_nll[i])
                    fb = "top50" if rk <= 50 else ("51_250" if rk <= 250 else ("251_1000" if rk <= 1000 else "1001_2048"))
                    seen = "seen" if (flags & 1) else "novel"
                    ct_nll[(fb, seen)].append(nll)
                    ct_dnll[(fb, seen)].append(nll - ref_nll[i])
                for tb, tname in enumerate(["H_ref_low", "H_ref_mid", "H_ref_high"]):
                    tertile_acc[(v, tname)]["nll"].append(statistics.mean(b_nll[tb]))
                    tertile_acc[(v, tname)]["dnll"].append(statistics.mean(b_dnll[tb]))
                    tertile_acc[(v, tname)]["cnt"].append(len(b_nll[tb]))
                for key, vals in ct_nll.items():
                    ct_acc[(v, key)]["nll"].append(statistics.mean(vals))
                    ct_acc[(v, key)]["dnll"].append(statistics.mean(ct_dnll[key]))
                    ct_acc[(v, key)]["cnt"].append(len(vals))
        for tname in ["H_ref_low", "H_ref_mid", "H_ref_high"]:
            for v in VARIANTS:
                d = tertile_acc[(v, tname)]
                ent_rows.append({
                    "split": sp, "bucket": tname, "variant": v,
                    "count": int(d["cnt"][0]),
                    "nll_mean": round(statistics.mean(d["nll"]), 5),
                    "ppl_mean": round(math.exp(statistics.mean(d["nll"])), 3),
                    "dnll_vs_swiglu100_mean": round(statistics.mean(d["dnll"]), 5),
                    "dnll_vs_swiglu100_sd": round(statistics.stdev(d["dnll"]), 5),
                })
        for fb in ["top50", "51_250", "251_1000", "1001_2048"]:
            for seen in ["seen", "novel"]:
                for v in VARIANTS:
                    d = ct_acc[(v, (fb, seen))]
                    crosstab_rows.append({
                        "split": sp, "freq_bucket": fb, "ctx_status": seen, "variant": v,
                        "count": int(d["cnt"][0]),
                        "nll_mean": round(statistics.mean(d["nll"]), 5),
                        "dnll_vs_swiglu100_mean": round(statistics.mean(d["dnll"]), 5),
                        "dnll_vs_swiglu100_sd": round(statistics.stdev(d["dnll"]), 5),
                    })
    with (OUT_DIR / "diag_axis3_ref_entropy_tertiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ent_rows[0].keys()))
        w.writeheader()
        w.writerows(ent_rows)
    with (OUT_DIR / "diag_crosstab_freq_x_ctx.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crosstab_rows[0].keys()))
        w.writeheader()
        w.writerows(crosstab_rows)

    # Save Axis 4: Representation Geometry & Effective Rank
    rp_out = []
    cols = [
        "rel_dseq_xin", "rel_dffn_xmid", "cos_seq_ffn", "cos_mid_ffn",
        "erank_mid_c", "erank_out_c", "erank_delta_c", "erank_dseq_c", "erank_dffn_c",
        "top1_var_mid", "top1_var_out"
    ]
    for sp in SPLITS:
        for l in range(N_LAYERS):
            for v in VARIANTS:
                rs = repr_rows[(v, sp, l)]
                row = {"split": sp, "layer": l, "variant": v}
                for c in cols:
                    row[c + "_mean"] = round(statistics.mean(float(x[c]) for x in rs), 4)
                rp_out.append(row)
    with (OUT_DIR / "diag_axis4_repr.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rp_out[0].keys()))
        w.writeheader()
        w.writerows(rp_out)

    # Human-readable summary dump
    lines = ["=== PHASE 8 FFN RESPONSIBILITY DIAGNOSTICS SUMMARY (SEEDS 4,5,6) ===", ""]
    lines.append("-- OVERALL & AXIS 5 (p3_test & val13) --")
    for r in ov_out:
        lines.append(
            f"  {r['split']:7s} {r['variant']:10s} | p={r['params']:>9,d} | "
            f"1x={r['ppl_1x_mean']:6.2f}+/-{r['ppl_1x_sd']:.2f} | 4x={r['ppl_4x_mean']:6.2f} ({r['delta_4_1_mean']:+.2f}) | "
            f"shuf={r['shuf_gain_mean']:+.2f} dist_shuf={r['dist_shuf_gain_mean']:+.2f} | "
            f"top1={r['top1_acc_mean']:.2f}% tok/s={r['tok_s_mean']:.0f}"
        )
    lines.append("\n-- AXIS 6: THREE SEPARATE COSTS (PER LAYER, 1M KHL-v3) --")
    for c in costs:
        lines.append(
            f"  {c['variant']:10s} | stored FP32={c['stored_fp32_bytes_layer']:>7,d} B (Q4={c['stored_q4_bytes_layer']:>6,d} B) | "
            f"FFN FLOPs={c['ffn_flops_layer']:>7,d} | physRead FP32 CL={c['phys_read_fp32_cl_layer']:>7,d} B "
            f"| physRead FP32 4K={c['phys_read_fp32_4k_layer']:>7,d} B (amp={c['ssd_4k_amp_fp32']:.2f}x) "
            f"| physRead Q4 4K={c['phys_read_q4_4k_layer']:>7,d} B (amp={c['ssd_4k_amp_q4']:.2f}x)"
        )
    (OUT_DIR / "diag_report_tables.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
