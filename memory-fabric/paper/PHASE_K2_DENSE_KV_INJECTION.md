# Phase K2 · Pre-RoPE Direct Attention-Cache Injection on Pure Full-Attention (`Qwen3-0.6B`, 28/28 Layers)

2026-12-05. **Experiment K2** tests whether moving Pre-RoPE direct KV injection from hybrid `Qwen3.5-0.8B` (6 attention + 18 DeltaNet layers) onto a **pure full-attention model** (`Qwen3-0.6B`, `dense_qwen3`, **all 28/28 layers are attention**) fixes the `0/8` accuracy collapse from Phase K while keeping the speedup.

---

## Plain-English Summary

- **Parity Gate Passed Bit-Exactly (`K2_VERIFY_PASS`):**
  - Extending `lila_asi_kv_capture` + `lila_asi_kv_append` to `asi_dense.c` in a copied engine (`/tmp/ember-mf-neural-engine/`) matched normal `lila_asi_eval_batch` **bit-for-bit (`max_logit_diff_same_pos = 0`)** across all 28 layers and 151,936 logits, and shifted `+10` positions cleanly (`max_logit_diff_shifted_pos = 4.576`).
- **Two Clean Findings (`K2-A` Isolated Capture vs. `K2-B` Shared-Prefix Capture):**
  1. **`K2-A` (Isolated position-0 capture):** Capturing each fact at `pos = 0` without `<|im_start|>system` gave a **`4.85×` speedup** at `K=50` (`4.46 s` vs `21.63 s` for `text_rag`), **but scored `0/8` at every `K`** (while `text_rag` hit `8/8` at `K=50`) because pasting `K` separate position-0 attention sinks misaligned `<|im_start|>assistant\n<think>\n\n</think>\n`.
  2. **`K2-B` (Shared-prefix capture fix):** Capturing each fact *after* `<|im_start|>system...` eliminated the `</think>` misalignment and lifted `direct_kv` from `0/8` → **`1/8` (`K=5`) and `2/8` (`K=10, 20`)** at **`6.44×` speedup** (`4.66 s` vs `29.99 s` at `K=50`), **but still trailed `text_rag` (`7/8` at `K=10, 20`; `6/8` at `K=50`)** and dropped back to `0/8` when `K=50` separate facts were concatenated without cross-fact attention during capture.
- **What This Proves Honestly:** Pre-RoPE `direct_kv` gives a **`4.8×–6.4×` speedup** and works partially (`2/8` at `K=10, 20`) when captured with a shared system prefix on a pure full-attention model, **but** concatenating 10–50 independently captured KV blocks still suffers from out-of-distribution attention interference compared to running full prefill (`text_rag` `7/8`) or Layer-0 embedding injection (`layer0` `6/8` in Phase K).

---

## Measured Results (`Qwen3-0.6B`, 28/28 Attention Layers, `seed = 202612051710`, `n = 8` per `K`)

### 1. `K2-A`: Isolated Position-0 Capture (`shared_prefix = 0`)

| `K` | Method | In Top-`K` | Accuracy (`n=8`) | Median Place (`ms`) | Median Total (`ms`) | Speedup vs `text_rag` |
|---:|---|---:|---:|---:|---:|---:|
| `10` | `text_rag` | `2/8` | `2/8` | `0.0` | `3,465.1` | `1.00×` |
| `10` | `direct_kv` | `2/8` | `0/8` | `34.3` | `1,649.4` | `2.10×` |
| `20` | `text_rag` | `3/8` | `3/8` | `0.0` | `6,937.2` | `1.00×` |
| `20` | `direct_kv` | `3/8` | `0/8` | `78.0` | `2,501.4` | `2.77×` |
| `50` | `text_rag` | `8/8` | **`8/8`** | `0.0` | `21,629.2` | `1.00×` |
| `50` | `direct_kv` | `8/8` | `0/8` | `367.5` | **`4,459.5`** | **`4.85×`** |

### 2. `K2-B`: Shared-Prefix Capture (`shared_prefix = 1`, Capturing Each Fact After `<|im_start|>system...`)

| `K` | Method | In Top-`K` | Accuracy (`n=8`) | Median Place (`ms`) | Median Total (`ms`) | Speedup vs `text_rag` |
|---:|---|---:|---:|---:|---:|---:|
| `1` | `text_rag` | `0/8` | `0/8` | `0.0` | `1,311.6` | `1.00×` |
| `1` | `direct_kv` | `0/8` | `0/8` | `1.8` | `1,357.1` | `0.97×` |
| `5` | `text_rag` | `3/8` | `3/8` | `0.0` | `2,121.3` | `1.00×` |
| `5` | `direct_kv` | `3/8` | **`1/8`** | `10.9` | **`1,181.7`** | `1.80×` |
| `10` | `text_rag` | `7/8` | **`7/8`** | `0.0` | `2,500.0` | `1.00×` |
| `10` | `direct_kv` | `7/8` | **`2/8`** | `22.0` | **`1,122.8`** | `2.23×` |
| `20` | `text_rag` | `8/8` | **`7/8`** | `0.0` | `5,066.5` | `1.00×` |
| `20` | `direct_kv` | `8/8` | **`2/8`** | `51.5` | **`1,568.5`** | **`3.23×`** |
| `50` | `text_rag` | `8/8` | **`6/8`** | `0.0` | `29,992.2` | `1.00×` |
| `50` | `direct_kv` | `8/8` | `0/8` | `327.0` | **`4,655.2`** | **`6.44×`** |

---

### 3. Step 1 Update: `K2-B` Query Prefix Fix (`query_prefix = 1`, `K = 1..20`)
In the original `K2-B` run (`--bench-shared-legacy`), facts were captured behind `sys_prefix` while query keys were encoded at position `0` without `sys_prefix`, and then subtracted the prefixed `key_mean`.
- **What changed when we fixed it (`--bench-shared`, `query_prefix = 1`, word-boundary scoring):**
  - Retrieval rank actually **worsened** from `3–15` to `14–22` (`In Top-K = 0/8` for `K = 1..10`, `7/8` at `K = 20`), because `calib_cb` captures the **last token** (`"."` of `"Reply with only the exact value."`)—so appending `sys_prefix` before the question caused the instruction ending to dominate over the entity name.
  - Because `rank == 1` happened `0/8` times under `--bench-shared`, we also ran `--bench-oracle` (`rank = 1`, gold in slot `0`) and `--bench-oracle-last` (`rank = K`, gold in slot `K-1`) to test the delivery math directly.
  - At `K = 20`, `direct_kv` ran **`3.49×` faster** than `text_rag` (`1,235.1 ms` vs `4,312.1 ms`) and scored `2/8` vs `5/8` (`word_exact`).

### 4. Controlled `rank == 1` & `rank == K` Parity Gate (`Qwen3-0.6B`, `n = 8`, Word-Boundary Exact)

| Mode | `K` | Method | Word-Exact (`n=8`) | 1st-Token Agree | Max 1st-Logit Diff | Median Total (`ms`) | Speedup vs `text_rag` |
|---|---:|---|---:|---:|---:|---:|---:|
| `--bench-oracle` (`rank=1`) | `1` | `text_rag` | **`8/8`** | `8/8` | `0.000` | `5,821.3` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `1` | `direct_kv` | **`8/8`** | `8/8` | **`0.000`** | `5,829.4` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `2` | `text_rag` | **`8/8`** | `7/8` | `8.680` | `9,180.6` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `2` | `direct_kv` | **`8/8`** | `7/8` | `8.680` | `5,915.5` | **`1.55×`** |
| `--bench-oracle` (`rank=1`) | `3` | `text_rag` | **`7/8`** | `6/8` | `10.591` | `6,811.2` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `3` | `direct_kv` | `6/8` | `6/8` | `10.591` | `6,577.8` | `1.04×` |
| `--bench-oracle` (`rank=1`) | `5` | `text_rag` | **`7/8`** | `6/8` | `11.763` | `5,723.1` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `5` | `direct_kv` | `5/8` | `6/8` | `11.763` | `3,288.2` | **`1.74×`** |
| `--bench-oracle` (`rank=1`) | `10` | `text_rag` | **`7/8`** | `5/8` | `15.363` | `10,085.7` | `1.00×` |
| `--bench-oracle` (`rank=1`) | `10` | `direct_kv` | `5/8` | `5/8` | `15.363` | `4,238.5` | **`2.38×`** |
| `--bench-oracle-last` (`rank=2`) | `2` | `direct_kv` / `text_rag` | **`8/8`** / **`8/8`** | `7/8` | `6.535` | `6,804.6` / `7,162.5` | `1.05×` |
| `--bench-oracle-last` (`rank=3`) | `3` | `direct_kv` / `text_rag` | `6/8` / **`8/8`** | `4/8` | `9.084` | `6,830.4` / `9,184.4` | `1.34×` |

**Takeaway:** At `K = 1` (`rank == 1`), `direct_kv` matches `text_rag` **bit-for-bit (`max_logit_diff = 0`, `8/8` vs `8/8`)**, and at `K = 2` (in either slot `0` or slot `1`) both still score **`8/8` (`100%`)** (`1.55×` faster at `rank = 1`). Cross-block interference begins to degrade accuracy at **`K >= 3`** (`6/8` vs `7/8–8/8`, `max_first_logit_diff = 9.08–15.36`).

---

## Artifacts
- Evaluator source: [`staging/eval_phase_k2_dense_kv.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_k2_dense_kv.cpp)
- Copied engine: `/tmp/ember-mf-neural-engine/engine/` (live `lila/` untouched).
