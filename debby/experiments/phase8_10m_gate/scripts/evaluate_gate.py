#!/usr/bin/env python3
"""Evaluate Phase 8 Integrated 10M Candidate Gate against PREREGISTERED_GATE_PROTOCOL.md."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

RES = Path("results")
VARS = ["frozen_khl_v3", "khl_v3_rsln_p4_swiglu", "khl_v3_rsln_p4_sgb100"]


def load(name: str) -> list[dict]:
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    books = load("gate_books.csv")
    pc = load("gate_passcode.csv")
    s5 = load("gate_s5.csv")

    b_sd = {(r["variant"], int(r["seed"])): r for r in books if r["mode"] == "samedata"}
    b_st = {(r["variant"], int(r["seed"])): r for r in books if r["mode"] == "sametime"}
    p_map = {(r["variant"], int(r["seed"])): r for r in pc}
    s_map = {(r["variant"], int(r["seed"])): r for r in s5}

    seeds = [7, 8, 9]
    s5_seeds = [701, 802, 903]
    ctrl = "frozen_khl_v3"

    lines = [
        "# Phase 8 Integrated 10M Candidate Gate — Final Binary Verdict",
        "",
        "Protocol locked prior to execution in [`PREREGISTERED_GATE_PROTOCOL.md`](../PREREGISTERED_GATE_PROTOCOL.md).",
        "",
        "## 1. 3-Seed Summary (Fresh Untouched Seeds 7, 8, 9 / 701, 802, 903)",
        "",
        "| Variant | Params (`Norm P`) | SD `p3_1x` | SD `val13_1x` | SD `Δ(4×-1×)` p3 / val13 | ST `p3_1x` (`45s`) | PC `N32 / N64 / C3b` | `S5 L=12` (`≥90%`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in VARS:
        sd_p3 = [float(b_sd[(v, s)]["p3_1x"]) for s in seeds]
        sd_v13 = [float(b_sd[(v, s)]["val13_1x"]) for s in seeds]
        sd_d4p = [abs(float(b_sd[(v, s)]["p3_delta_4_1"])) for s in seeds]
        sd_d4v = [abs(float(b_sd[(v, s)]["val13_delta_4_1"])) for s in seeds]
        st_p3 = [float(b_st[(v, s)]["p3_1x"]) for s in seeds]
        n32 = [float(p_map[(v, s)]["acc_n32"]) for s in seeds]
        n64 = [float(p_map[(v, s)]["acc_n64"]) for s in seeds]
        c3b = [float(p_map[(v, s)]["acc_c3b"]) for s in seeds]
        s12 = [float(s_map[(v, s)]["acc_L12"]) for s in s5_seeds]
        np_tot = b_sd[(v, 7)]["norm_params"]
        tot_p = int(b_sd[(v, 7)]["params"])
        lines.append(
            f"| `{v}` | `{tot_p:,}` (`{np_tot}`) | "
            f"`{statistics.mean(sd_p3):.2f} ± {statistics.stdev(sd_p3):.2f}` | "
            f"`{statistics.mean(sd_v13):.2f} ± {statistics.stdev(sd_v13):.2f}` | "
            f"`{statistics.mean(sd_d4p):.3f} / {statistics.mean(sd_d4v):.3f}` | "
            f"`{statistics.mean(st_p3):.2f} ± {statistics.stdev(st_p3):.2f}` | "
            f"`{statistics.mean(n32):.2f} / {statistics.mean(n64):.2f} / {statistics.mean(c3b):.2f}%` | "
            f"`{statistics.mean(s12):.2f}%` (`{sum(x >= 90.0 for x in s12)}/3`) |"
        )

    lines.extend(["", "## 2. Exact Binary Gate Checks (5/5 Required)", ""])
    passed = {}
    val13_means = {}
    for v in VARS[1:]:
        dv13 = [float(b_sd[(v, s)]["val13_1x"]) - float(b_sd[(ctrl, s)]["val13_1x"]) for s in seeds]
        dp3 = [float(b_sd[(v, s)]["p3_1x"]) - float(b_sd[(ctrl, s)]["p3_1x"]) for s in seeds]
        dst = [float(b_st[(v, s)]["p3_1x"]) - float(b_st[(ctrl, s)]["p3_1x"]) for s in seeds]
        d4p = statistics.mean(abs(float(b_sd[(v, s)]["p3_delta_4_1"])) for s in seeds)
        d4v = statistics.mean(abs(float(b_sd[(v, s)]["val13_delta_4_1"])) for s in seeds)
        dn32 = statistics.mean(float(p_map[(v, s)]["acc_n32"]) - float(p_map[(ctrl, s)]["acc_n32"]) for s in seeds)
        dn64 = statistics.mean(float(p_map[(v, s)]["acc_n64"]) - float(p_map[(ctrl, s)]["acc_n64"]) for s in seeds)
        dc3b = statistics.mean(float(p_map[(v, s)]["acc_c3b"]) - float(p_map[(ctrl, s)]["acc_c3b"]) for s in seeds)
        s5_ok_cnt = sum(float(s_map[(v, s)]["acc_L12"]) >= 90.0 for s in s5_seeds)

        v13_wins = sum(x < 0.0 for x in dv13)
        g1 = (statistics.mean(dv13) <= -1.0) and (v13_wins >= 2)
        g2 = (statistics.mean(dp3) <= -0.5) and (statistics.mean(dst) <= 1.0)
        g3 = (d4p <= 0.25) and (d4v <= 0.25)
        g4 = (dn32 >= -1.5) and (dn64 >= -1.5) and (dc3b >= -1.5)
        g5 = (s5_ok_cnt == 3)
        all_ok = g1 and g2 and g3 and g4 and g5
        passed[v] = all_ok
        val13_means[v] = statistics.mean(float(b_sd[(v, s)]["val13_1x"]) for s in seeds)

        lines.extend([
            f"### `{v}` → **{'PASS (5/5)' if all_ok else 'MISS'}**",
            f"- Gate 1 (`val13_1x <= -1.0 PPL` & `>=2/3` wins): `{statistics.mean(dv13):+.3f} PPL`, `{v13_wins}/3` wins → `{'PASS' if g1 else 'FAIL'}`",
            f"- Gate 2 (`p3_1x SD <= -0.5` & `p3_1x ST <= +1.0`): SD `{statistics.mean(dp3):+.3f}`, ST `{statistics.mean(dst):+.3f}` → `{'PASS' if g2 else 'FAIL'}`",
            f"- Gate 3 (`mean |Δ(4×-1×)| <= 0.25`): p3 `{d4p:.3f}`, val13 `{d4v:.3f}` → `{'PASS' if g3 else 'FAIL'}`",
            f"- Gate 4 (`Passcode/C3b >= -1.5 pp`): N32 `{dn32:+.2f}`, N64 `{dn64:+.2f}`, C3b `{dc3b:+.2f}` pp → `{'PASS' if g4 else 'FAIL'}`",
            f"- Gate 5 (`S5 L=12 3/3 >= 90%`): `{s5_ok_cnt}/3` → `{'PASS' if g5 else 'FAIL'}`",
            "",
        ])

    cand_a, cand_b = "khl_v3_rsln_p4_swiglu", "khl_v3_rsln_p4_sgb100"
    if passed[cand_b] and passed[cand_a]:
        winner = cand_b if val13_means[cand_b] < val13_means[cand_a] else cand_a
    elif passed[cand_b]:
        winner = cand_b
    elif passed[cand_a]:
        winner = cand_a
    else:
        winner = ctrl

    lines.extend([
        "## 3. Binding Decision",
        "",
        f"**SELECTED 10M MODEL:** **`{winner}`**",
        "",
    ])
    out = "\n".join(lines) + "\n"
    (RES / "gate_verdict.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
