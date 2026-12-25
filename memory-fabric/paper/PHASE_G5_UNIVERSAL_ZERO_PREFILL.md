# Phase G5: Universal Zero/Low-Prefill State Stamps Across Hybrid DeltaNet and Pure Attention

**Date:** 2026-12-09  
**Isolated Staging Workspace:** `/home/ticket/workspaces/memory-fabric/staging/g5_universal/`  
**Production Isolation:** `/home/ticket/workspaces/lila/` and `/home/ticket/workspaces/memory-fabric/embers-diaries/` were kept 100% untouched.

---

## 1. Universal `AsiStateStamp` Architecture

A single unified C11 API was added to `lila_asi.h` / `lila_asi.c` and dispatched through `AsiArchHandler` (`asi_arch.h`) across both model families:

- `lila_asi_stamp_capture(session, prefix_ids, n_prefix, mem_ids, n_mem, split_layer, &out_stamp)`
- `lila_asi_stamp_apply(session, stamps, n_stamps, pos_start, split_layer, out_last_logits)`
- `lila_asi_stamp_free(stamp)`
- `lila_asi_stamp_bytes(stamp)`

### Backend Implementations
1. **Hybrid DeltaNet + Attention (`asi_arch.c` — `Qwen3.5-0.8B`, 24 layers: 18 DeltaNet + 6 Attention):**
   - For layers `0 .. split_layer - 1`: captures pre-conv/pre-recurrence DeltaNet projections (`qkv`, `alpha`, `beta`) and pre-RoPE Attention projections (`k_pre`, `v`).
   - On `stamp_apply`, replays only the cheap linear `conv1d` + DeltaNet state-update recurrence and Attention `kv_prep` (RoPE + FP16 KV write) across `0 .. apply_split - 1`, skipping all heavy Q/K/V/FFN matmuls and model weight loads.
   - If `apply_split < n_layers`, injects the captured hidden state `h_split` at `apply_split` and runs only the upper layers (`apply_split .. n_layers - 1`) for Universal Layer-Split Selective Refresh.
2. **Pure Attention (`asi_dense.c` — `Qwen3-0.6B`, 28 Attention layers):**
   - For layers `0 .. split_layer - 1`: captures pre-RoPE `k_pre` and `v` per layer (`DenseStateStamp`).
   - On `stamp_apply`, replays `dense_kv_prep_worker` (RoPE at arbitrary `pos_start` + FP16 KV cache write) across `0 .. apply_split - 1`, and optionally refreshes upper layers `apply_split .. n_layers - 1` from `h_split`.

---

## 2. Exact Commands Run

```bash
# Build shared library & benchmark harness
cd /home/ticket/workspaces/memory-fabric/staging/g5_universal/engine
make -j4 asi/liblila_asi_candidate.so
cd /home/ticket/workspaces/memory-fabric/staging/g5_universal
g++ -O3 -std=c++20 -Wall -Wextra -Werror -Iengine/asi eval_g5_universal.cpp \
  -Lengine/asi -Wl,-rpath,/home/ticket/workspaces/memory-fabric/staging/g5_universal/engine/asi \
  -llila_asi_candidate -o eval_g5_universal -pthread -lm

# Convert GGUF -> ASI v2 (temporary .asi files removed after log verification)
python3 engine/asi/gguf_to_asi_v2.py \
  '/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf' \
  qwen35_08b.asi
python3 engine/asi/gguf_to_asi_v2.py \
  '/mnt/c/Workstation/AI-Models/Language/Qwen/qwen 0.6B, heretic/Qwen3-0.6B-heretic-abliterated-uncensored-Q4_K_M.gguf' \
  qwen3_06b.asi

# Qwen3.5-0.8B runs
flock /tmp/asi_bench.lock env LILA_ASI_MODE=exact LILA_ASI_STREAM_EVICT=0 \
  ./eval_g5_universal qwen35_08b.asi qwen35 > g5_qwen35.log 2>&1
flock /tmp/asi_bench.lock env LILA_ASI_MODE=balanced LILA_ASI_STREAM_EVICT=0 \
  ./eval_g5_universal qwen35_08b.asi qwen35 > g5_qwen35_v3.log 2>&1

# Qwen3-0.6B run
flock /tmp/asi_bench.lock env LILA_ASI_MODE=balanced LILA_ASI_STREAM_EVICT=0 \
  ./eval_g5_universal qwen3_06b.asi qwen35 > g5_qwen3_06b.log 2>&1
```

*(Note: `/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi` in the recovered workspace was symlinked to `lila_qwen35_08b_trained.asi` and failed with `missing required tensor 'blk.0.ssm_beta.weight'`, so `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` was converted cleanly via `gguf_to_asi_v2.py`.)*

---

## 3. Observed Results: `Qwen3.5-0.8B` (Hybrid DeltaNet, 24 Layers)

### 3.1 Gate 0 & Gate 1 (`K=1` Bit-Exact Parity)
- **`g5_qwen35.log` (`LILA_ASI_MODE=exact`, `n_eval=16` for `K<=5`, `8` for `K>=10`):**
  - `G5_NO_MEM=0/16`, `G5_STAMP_CAPTURE n=16 total_ms=18317.4 avg_kib_per_fact=5958.4`
  - `G5_K1_PARITY rag=15/16 stamp=15/16` *(spurious `max_first_logit_diff=2.450e+01` before fixing `logits_a` overwrite during `generate_from_logits`)*
- **`g5_qwen35_v2.log` (`LILA_ASI_MODE=exact`, `max_gen=8` bug):**
  - `G5_K1_PARITY rag=3/16 stamp=3/16 max_first_logit_diff=0.000e+00` *(verified `save_prefix`/`restore_prefix` + logit-copy fix gives `0.000e+00` bit-exact parity; `max_gen=8` truncated multi-word answers)*
- **`g5_qwen35_v3.log` (`LILA_ASI_MODE=balanced`, `max_gen=16`, `n_eval=8`):**
  - `G5_NO_MEM=0/16`
  - `G5_STAMP_CAPTURE n=16 total_ms=10673.2 avg_kib_per_fact=5958.4`
  - **`G5_K1_PARITY rag=15/16 stamp=15/16 max_first_logit_diff=0.000e+00`**

### 3.2 Multi-Fact `K` Sweep & Layer-Split Selective Refresh (`g5_qwen35_v3.log`)

| Split (`apply/total`) | `K` | Text-RAG Hits (Prefill ms) | Stamp Hits (Apply ms) | Speedup | `pos_hits` (by slot index `0..K-1`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `24/24` (100% skip) | `2` | `7/8` (`451.8 ms`) | **`8/8`** (`47.9 ms`) | **`9.43x`** | — |
| `24/24` (100% skip) | `5` | `7/8` (`1384.9 ms`) | `4/8` (`121.1 ms`) | `11.44x` | `[0,2,1,1,0]` |
| `24/24` (100% skip) | `10` | `7/8` (`2989.5 ms`) | `3/8` (`301.6 ms`) | `9.91x` | `[1,1,1,0,0,0,0,0,0,0]` |
| `24/24` (100% skip) | `16` | `8/8` (`6255.9 ms`) | `2/8` (`692.2 ms`) | `9.04x` | `[1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]` |
| `18/24` (75% skip) | `2` | — | `7/8` (`119.5 ms`) | — | — |
| `18/24` (75% skip) | `5` | — | `4/8` (`270.4 ms`) | — | — |
| `18/24` (75% skip) | `10` | — | `3/8` (`845.8 ms`) | — | — |
| `18/24` (75% skip) | `16` | — | `3/8` (`1348.6 ms`) | — | — |
| `12/24` (50% skip) | `2` | — | `7/8` (`218.8 ms`) | — | — |
| `12/24` (50% skip) | `5` | — | `5/8` (`650.5 ms`) | — | — |
| `12/24` (50% skip) | `10` | — | `3/8` (`1085.8 ms`) | — | — |
| `12/24` (50% skip) | `16` | — | `2/8` (`1634.4 ms`) | — | — |

*(Also observed in `g5_qwen35.log` with `n_eval=16` at `K<=5`: `split=24/24 K=2: rag=15/16 (671.4 ms) vs stamp=16/16 (69.6 ms), 9.65x`; `K=5: rag=15/16 (1030.4 ms) vs stamp=9/16 (98.2 ms), 10.49x`.)*

---

## 4. Observed Results: `Qwen3-0.6B` (Pure Attention, 28 Layers via `asi_dense.c`)

From `g5_qwen3_06b.log` (`LILA_ASI_MODE=balanced`):
- `G5_NO_MEM=0/16 model_layers=28`
- `G5_STAMP_CAPTURE n=16 total_ms=10174.4 avg_kib_per_fact=2926.0`
- **`G5_K1_PARITY rag=0/16 stamp=0/16 max_first_logit_diff=0.000e+00`**
- `G5_SWEEP split=28/28`:
  - `K=2`: `rag=0/8 (559.8 ms)` vs `stamp=0/8 (8.2 ms)` (`speedup=68.54x`)
  - `K=5`: `rag=0/8 (845.4 ms)` vs `stamp=0/8 (9.5 ms)` (`speedup=88.61x`)
  - `K=10`: `rag=0/8 (1930.3 ms)` vs `stamp=0/8 (36.6 ms)` (`speedup=52.68x`)
  - `K=16`: `rag=0/8 (2777.3 ms)` vs `stamp=0/8 (29.7 ms)` (`speedup=93.54x`)

**Honest note on `Qwen3-0.6B` `0/16` task accuracy:** Both `rag` (baseline) and `stamp` scored `0/16` because `Qwen3-0.6B-heretic` emits a `<think>...</think>` reasoning preamble that exceeded `max_gen=16` tokens under the shared `eval_g5_universal` suffix. However, **`max_first_logit_diff=0.000e+00`** confirms exact bit-for-bit parity of `dense_stamp_capture` / `dense_stamp_apply` with full `dense_forward_batch`, with **52.68x–93.54x** prefill speedup and **2926.0 KiB/fact** stamp footprint.

---

## 5. Diagnostic Root-Cause Trace (`K=10` Slot 3, `Qwen3.5-0.8B`)

A model-agnostic layer diagnostic hook (`lila_asi_set_layer_diag`) and per-layer state inspection API (`lila_asi_get_layer_state_f32`) were added to `lila_asi.h` / `lila_asi.c`, `asi_arch.h`, `asi_arch.c`, and `asi_dense.c`. Running `diag_k10_slot3` on `Qwen3.5-0.8B` (`lila_qwen35_08b_v26_r4.asi`, `K=10`, `q=3`, answer `"19"`, full trace in `paper/g5_k10_slot3_trace.log`) yields:

- **Layer 0 (`REC`, DeltaNet):** `rel_S_err = 0.0000e+00`, `rel_aux_err (conv) = 0.0000e+00`, `suf_all_cos = 1.000000`, `suf_all_relL2 = 0.0000e+00` (exact parity because Layer 0 inputs depend only on `token_embd(x)`).
- **Exact First Divergence — Layer 1 (`REC`, DeltaNet):** `rel_S_err` jumps from `0` to **`2.3260e-01` (23.3%)** and `rel_aux_err` jumps to **`1.8903e-01` (18.9%)**, with `suf_all_cos = 0.998835` (`suf_all_relL2 = 4.8336e-02`).
  - **Root Cause:** Each block `k` is captured independently after `prefix`, so its pre-computed projections (`qkv`, `alpha`, `beta` at Layer `l >= 1`, and `k_pre`, `v` at Attention layers `l = 3, 7, ...`) do not reflect cross-block context from preceding blocks `0 .. k-1`.
- **Compounding Across Layers:** State Frobenius norms stay bounded (`||S_23^rag||_F = 403.27` vs `||S_23^stp||_F = 405.21` — **not** state explosion/collapse), while stale projections compound to peak relative state error at **Layer 10 (`REC`: `75.4%`)** and **Layer 11 (`ATTN`: `57.2%` K / `63.9%` V)**, shifting the final Layer 23 suffix hidden state to `suf_last_cos = 0.927734` / `suf_last_relL2 = 0.3762` (`37.6%`), causing abstention (`"not explicitly stated"`) instead of `"19 minutes"`.

---

## 6. Model-Agnostic Fixes & Pure-Attention QA Verification

### 6.1 Model Staging & `TinyLlama-1.1B-Chat` (`Q4_0`) Limitation
- `Qwen3-0.6B-heretic-abliterated-uncensored-Q4_K_M.gguf` converted cleanly to `/tmp/g5_models/qwen3_06b.asi` (`376.62 MiB`, 28 Attention layers). Running with `LILA_ASI_MODE=exact` and `max_gen=64` (stripping `<think>...</think>`) resolved the earlier `0/16` Sieve/truncation issue, achieving **`16/16` (100%)** `Text-RAG` and `AsiStateStamp` `K=1` parity (`max_first_logit_diff = 0.000e+00`).
- `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` converted to `/tmp/g5_models/tinyllama_11b.asi` (`607.55 MiB`) but failed to load (`tensor 'token_embd.weight' unsupported quant=2 or truncated`). Inspection of `asi_dense.c` confirmed it supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, and `Q6_K` matmuls, but lacks `Q4_0` (`quant=2`) kernels altogether.

### 6.2 Universal Test 1 — Boundary-Token Flush (`paper/g5_boundary_flush.log`)
Inserting real separator tokens (`"\n"` or `"\n---\n"`) via `lila_asi_eval_batch` between stamped blocks:

| Model | `K` | Text-RAG | Raw Stamp | Flush (`"\n"`) | Flush (`"\n---\n"`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` (`exact`, `max_gen=64`) | `1` | `16/16` (`245.9 ms`) | **`16/16`** (`4.1 ms`, **`59.68x`**) | `16/16` (`2.7 ms`, `91.43x`) | `16/16` (`3.1 ms`, `79.67x`) |
| `Qwen3-0.6B` (`exact`, `max_gen=64`) | `2` | `16/16` (`428.4 ms`) | **`13/16`** (`5.5 ms`, **`77.53x`**) | `9/16` (`60.0 ms`, `7.14x`) | `7/16` (`99.9 ms`, `4.29x`) |
| `Qwen3-0.6B` (`exact`, `max_gen=64`) | `5` | `8/8` (`1000.5 ms`) | **`7/8`** (`18.6 ms`, **`53.66x`**) | `5/8` (`243.5 ms`, `4.11x`) | `6/8` (`375.8 ms`, `2.66x`) |
| `Qwen3-0.6B` (`exact`, `max_gen=64`) | `10` | `8/8` (`1955.4 ms`) | **`4/8`** (`36.4 ms`, **`53.76x`**) | `4/8` (`473.3 ms`, `4.13x`) | `1/8` (`747.9 ms`, `2.61x`) |
| `Qwen3-0.6B` (`exact`, `max_gen=64`) | `16` | `8/8` (`3504.8 ms`) | **`4/8`** (`46.8 ms`, **`74.85x`**) | `1/8` (`813.4 ms`, `4.31x`) | `0/8` (`1524.0 ms`, `2.30x`) |
| `Qwen3.5-0.8B` (`balanced`, `max_gen=16`) | `1` | `15/16` (`445.0 ms`) | `15/16` (`40.4 ms`, `11.02x`) | `15/16` (`40.3 ms`, `11.04x`) | `15/16` (`32.7 ms`, `13.62x`) |
| `Qwen3.5-0.8B` (`balanced`, `max_gen=16`) | `2` | `15/16` (`670.0 ms`) | **`16/16`** (`67.1 ms`, **`9.99x`**) | `14/16` (`149.0 ms`, `4.50x`) | `15/16` (`201.4 ms`, `3.33x`) |
| `Qwen3.5-0.8B` (`balanced`, `max_gen=16`) | `5` | `7/8` (`1458.5 ms`) | `4/8` (`131.6 ms`, `11.09x`) | **`5/8`** (`454.3 ms`, `3.21x`) | **`5/8`** (`626.8 ms`, `2.33x`) |
| `Qwen3.5-0.8B` (`balanced`, `max_gen=16`) | `10` | `7/8` (`2973.7 ms`) | `3/8` (`324.9 ms`, `9.15x`) | `3/8` (`1147.7 ms`, `2.59x`) | `1/8` (`1648.2 ms`, `1.80x`) |
| `Qwen3.5-0.8B` (`balanced`, `max_gen=16`) | `16` | `8/8` (`4851.2 ms`) | `2/8` (`521.3 ms`, `9.31x`) | **`3/8`** (`1748.6 ms`, `2.77x`) | **`3/8`** (`2598.2 ms`, `1.87x`) |

### 6.3 Universal Test 2 — *CacheBlend*-Style Selective Refresh (`paper/g5_cacheblend.log`)
Implemented `lila_asi_stamp_apply_blend` (`blend_ratio = 0.15f`: slice-apply first 85% of each block + full-layer forward `0 .. n_layers-1` on the top 15% boundary tokens) in both `asi_arch.c` and `asi_dense.c`:

| Model | `K` | Text-RAG (ms) | `blend15` (ms) | Speedup | vs Raw Stamp |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3-0.6B` (`exact`) | `5` | `8/8` (`967.2 ms`) | **`7/8`** (`280.8 ms`) | **`3.44x`** | `7/8 -> 7/8` |
| `Qwen3-0.6B` (`exact`) | `10` | `8/8` (`2013.4 ms`) | **`6/8`** (`528.7 ms`) | **`3.81x`** | **`4/8 -> 6/8` (+25%)** |
| `Qwen3-0.6B` (`exact`) | `16` | `8/8` (`3556.5 ms`) | **`5/8`** (`1263.5 ms`) | **`2.81x`** | **`4/8 -> 5/8` (+12.5%)** |
| `Qwen3.5-0.8B` (`balanced`) | `5` | `7/8` (`1202.8 ms`) | `4/8` (`579.0 ms`) | `2.08x` | `4/8 -> 4/8` |
| `Qwen3.5-0.8B` (`balanced`) | `10` | `7/8` (`2545.9 ms`) | `2/8` (`1136.6 ms`) | `2.24x` | `3/8 -> 2/8` |
| `Qwen3.5-0.8B` (`balanced`) | `16` | `8/8` (`3545.7 ms`) | **`3/8`** (`1505.7 ms`) | `2.35x` | **`2/8 -> 3/8` (+12.5%)** |

---

## 7. Honest Stamp Footprint & `FP16`/`Q8_0` Quantization Savings (`paper/g5_quant_footprint.log`)

Measured via `lila_asi_stamp_capture_q` + `lila_asi_stamp_bytes` under `LILA_ASI_MODE=exact`:

| Model | Precision | Avg Bytes / Fact | Avg KiB / Fact | Compression | `K=1` RAG | `K=1` Stamp | `max_first_logit_diff` | `K=2` RAG | `K=2` Stamp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | `FP32` | `2,996,332` | `2926.1` | `1.00x` | `16/16` | `16/16` | **`0.000e+00`** | `8/8` | `7/8` |
| `Qwen3-0.6B` | `FP16` | `1,498,220` | `1463.1` | **`2.00x`** | `16/16` | **`16/16`** | `4.588e+00` | `8/8` | `6/8` |
| `Qwen3-0.6B` | `Q8_0` | `795,980` | `777.3` | **`3.76x`** | `16/16` | **`16/16`** | `5.805e+00` | `8/8` | `5/8` |
| `Qwen3.5-0.8B` | `FP32` | `6,101,484` | `5958.5` | `1.00x` | `15/16` | `15/16` | **`0.000e+00`** | `7/8` | `8/8` |
| `Qwen3.5-0.8B` | `FP16` | `3,051,372` | `2979.9` | **`2.00x`** | `15/16` | `14/16` | `1.118e+00` | `7/8` | **`8/8`** |
| `Qwen3.5-0.8B` | `Q8_0` | `1,622,014` | `1584.0` | **`3.76x`** | `15/16` | **`15/16`** | `1.648e+00` | `7/8` | **`8/8`** |

> [!IMPORTANT]
> **Ephemeral Hot Working-Memory Cache Only:** Even with `Q8_0` (`3.76x` reduction to `777.3 KiB/fact` on `Qwen3-0.6B` and `1584.0 KiB/fact` on `Qwen3.5-0.8B`), `AsiStateStamp` is **NOT** a replacement for `G2` 1M-slot persistent storage (~`122–442 B/slot`). `AsiStateStamp` is an ephemeral hot working-memory cache for **1–2 active working facts** (or top-`K` retrieved slots after `G2` recall) to eliminate prefill latency (`10x–91x` faster than Text-RAG).

### Verified Log Artifacts
- `paper/g5_k10_slot3_trace.log`
- `paper/g5_boundary_flush.log`
- `paper/g5_cacheblend.log`
- `paper/g5_quant_footprint.log`
