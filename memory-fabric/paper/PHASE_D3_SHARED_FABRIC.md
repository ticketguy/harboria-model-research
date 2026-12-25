# Phase D3 — Shared Canonical `0x03` Memory Fabric Across Foundation-Model Families

- **Date:** 2026-12-07
- **Staging Harness:** [`eval_phase_d3_shared_fabric.cpp`](file:///home/ticket/workspaces/memory-fabric/staging/eval_phase_d3_shared_fabric.cpp)
- **Canonical Memory Core:** [`memory_fabric_core.h`](file:///home/ticket/workspaces/memory-fabric/staging/memory_fabric_core.h), [`memory_fabric_core.c`](file:///home/ticket/workspaces/memory-fabric/staging/memory_fabric_core.c) (`ASIMF002`, `q4_0` slot encoding, `2bit_popcnt` sketch)
- **Isolated Engine:** `/home/ticket/workspaces/memory-fabric/staging/exp_engine/asi/liblila_asi.so` (with `dense_forward_embd`, production `/home/ticket/workspaces/lila/` untouched)
- **Authoritative Spec SHA (`embers-diaries`):** `0a00371` (clean, 0 dirty lines)

---

## 1. Experimental Protocol & Guardrails Enforced

1. **Single Canonical `ASIMF002` `q4_0` Bank (`1,138,688 B`):** Model A writes 60 disjoint `Project` facts + 1 `Personal` isolation trap (`Project Acorn`, `SECRET-0000`) into one `.asi` `0x03` section (`q4_0`), packs to disk, and cold-reloads (`sha_match=1`). No duplicated memory banks and `0` plain text stored.
2. **Leak-Free Bridge Calibration:**
   - All 60 test facts & answers are tokenized in **both** models; every resulting token ID/subword piece is excluded (`banned_A`, `banned_B`).
   - Calibrated on up to `30,000` stratified clean shared tokens (`85%` train / `15%` val) with validation-tuned Ridge `lambda ∈ {0.01, 0.1, 1.0, 10.0, 100.0}`.
3. **Strict Word-Boundary Scoring + Negative Controls:**
   - Exact word-boundary match (`contains_word`), zero-memory baseline (`no_mem`), wrong-slot control (`wrong_slot`), Random-Vector Bridge control (`random_bridge`), corruption tracking (`corrupt`), and 95% Wilson confidence intervals.
4. **Cross-Model Epistemic Challenge & Cold Reload:**
   - Model A writes initial fact (`8889`), Model B retrieves and challenges it (`8890`, `supersedes_slot=0`, `asi_mf_ella_observe_evidence`), bank is cold-reloaded (`sha_match=1`), and both models query the updated canonical state.

---

## 2. Pair 1 — Cross-Architecture (`Qwen3.5-0.8B` ↔ `Qwen3-0.6B`) [COMPLETE]

- **Command:**
  `flock /tmp/asi_bench.lock env LILA_ASI_MODE=exact LILA_ASI_STREAM_EVICT=0 ./build/eval_phase_d3_shared_fabric Qwen35_08B /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi Qwen3_06B /home/ticket/workspaces/memory-fabric/models/qwen3_06b.asi`
- **Log:** [`d3_qwen35_qwen3.log`](file:///home/ticket/workspaces/memory-fabric/paper/d3_qwen35_qwen3.log)
- **Calibration:** `total_clean_shared=30000` (`train=25500`, `val=4500`, `banned_A=175`, `banned_B=179`), `fit_ms=260588.1`, `best_lam_A2B=1.0` (`val_cos_A2B=0.6521`), `best_lam_B2A=1.00` (`val_cos_B2A=0.6967`).
- **Canonical Bank Cold Reload:** `sha_match=1`, `file_bytes=1,138,688`.

| Condition | Top-1 Recall | Room Leaks | `no_mem` | Exact Match (Word-Boundary) | 95% Wilson CI | Corrupt | Wrong Slot | Random Bridge |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `A_writes_A_reads` (same=1) | `60/60` (`100.0%`) | `0` | `0/60` | **`57/60` (`95.0%`)** | `[86.3%, 98.3%]` | `0/60` | `0/60` | `n/a` |
| `A_writes_B_reads` (same=0) | `58/60` (`96.7%`) | `0` | `0/60` | **`28/60` (`46.7%`)** | `[34.6%, 59.1%]` | `1/60` | `0/60` | `0/60` |
| `B_writes_A_reads` (same=0) | `59/60` (`98.3%`) | `0` | `0/60` | **`25/60` (`41.7%`)** | `[30.1%, 54.3%]` | `0/60` | `0/60` | `0/60` |
| `B_same_neural_ceiling` (same=1) | `n/a` | `n/a` | `n/a` | **`57/60` (`95.0%`)** | `[86.3%, 98.3%]` | `0/60` | `n/a` | `n/a` |

### Epistemic Challenge & Honest Gaps (Pair 1)
- **What worked:** `s0_superseded=1`, `s1_status=1`, `m_eff=2.0`, `sha_match=1`; after cold reload, both `Qwen3.5-0.8B` (`A_slot=1`) and `Qwen3-0.6B` (`B_slot=1`) retrieved the superseding slot `1` rather than the superseded slot `0`.
- **Honest failures / open gaps:**
  1. `is_conf=0`, `conflict_e=0.0` — `TR-CE v2` proposition-level conflict was not triggered on the challenge slot (needs explicit `asi_mf_set_slot_proposition` + `asi_mf_trce_conflict_v2` wiring in the challenge path).
  2. Neither model decoded the updated digit string `8890` cleanly after the challenge (`A_ans="96"`, `B_ans="The Project Zephyr staging cluster port is a specific port"`).
  3. Linear Ridge cross-family bridge (`46.7%` / `41.7%`) beats the `0/60` random-bridge control by `+41.7–46.7` points with `0` room leaks, but still trails the `95.0%` same-model neural ceiling by `~48–53` points (`val_cos=0.65–0.70`).

---

## 3. Pair 2 — Distant Cross-Family (`Qwen3.5-0.8B` ↔ `TinyLlama-1.1B-Chat`) [PARTIAL — CANCELLED AT 3h09m]

- **Command:**
  `flock /tmp/asi_bench.lock env LILA_ASI_MODE=exact LILA_ASI_STREAM_EVICT=0 ./build/eval_phase_d3_shared_fabric Qwen35_08B /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi TinyLlama_1B /home/ticket/workspaces/memory-fabric/models/tinyllama-1.1b-chat-v1.0.Q4_0.asi`
- **Log:** [`d3_qwen35_tinyllama.log`](file:///home/ticket/workspaces/memory-fabric/paper/d3_qwen35_tinyllama.log)
- **Verified Partial Results Before Cancellation:**
  - `D3_MODELS`: `A=Qwen35_08B(H=1024,V=248320)`, `B=TinyLlama_1B(H=2048,V=32000)`
  - `D3_CALIB`: `total_clean_shared=23342` (`train=19840`, `val=3502`, `banned_A=175`, `banned_B=195`)
  - `D3_BRIDGE`: `fit_ms=654393.4`, `best_lam_A2B=1.0` (`val_cos_A2B=0.3811`), `best_lam_B2A=1.00` (`val_cos_B2A=0.5323`)
  - `D3_CANON_RELOAD_A`: `sha_match=1`, `file_bytes=1,138,688`
  - `A_writes_A_reads`: `top1_recall=60/60`, `room_leaks=0`, `no_mem=0/60`, `exact=57/60 (95.0% 95CI=[86.3%,98.3%])`, `corrupt=0/60`, `wrong_slot=0/60`.
- **Why Cancelled:** `A_writes_B_reads` runs 240 full-parameter `exact`-mode TinyLlama-1.1B (`H=2048`) generations on 2 CPU threads (~3h09m elapsed with silent stdout). Cancelled cleanly to free CPU; live flushed progress logging (`every 5 facts`) was subsequently added to `eval_phase_d3_shared_fabric.cpp`.

---

## 4. Verdict Against G7

- **Status:** **`IN_PROGRESS`** (not complete).
- **Proven:** Single canonical `ASIMF002` `q4_0` bank (`0` text stored, `0` room leaks, `sha_match=1`) enables `95.0%` same-model neural recall and **`46.7%` (`28/60`) / `41.7%` (`25/60`)** leak-free cross-architecture exact recall between `Qwen3.5-0.8B` and `Qwen3-0.6B` (vs `0/60` random-bridge and `0/60` no-mem controls).
- **Remaining to close G7:**
  1. Upgrade linear Ridge bridge (`val_cos=0.38–0.70`) to a non-linear MLP (`ASIP0001` MLP) or Fabric-native codebook (`G2`), especially for distant families (`TinyLlama-1.1B`, `val_cos_A2B=0.3811`).
  2. Complete full Pair 2 (`TinyLlama`) cross-family run and fix `D3_EPISTEMIC_CHALLENGE` so `is_conf=1` (`TR-CE v2` proposition span) and updated `8890` decode both pass end-to-end.
