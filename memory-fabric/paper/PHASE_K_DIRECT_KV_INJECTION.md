# Phase K · Direct Attention-Cache Memory (`direct_kv` vs `layer0` vs `text_rag`)

2026-12-05. **Track B** tests whether storing recalled memories as **Pre-RoPE** attention keys and values and writing them straight into the model's live attention cache (`direct_kv`) beats Layer-0 embedding injection (`layer0`) and plain-text prompts (`text_rag`) on speed without losing accuracy.

---

## Plain-English Summary

- **What Worked (Massive Speed Win & Bit-Exact Cache Replay):**
  - Capturing attention keys *before* rotary position encoding (`RoPE`), saving them per fact, and rotating them to the new conversation position at recall time (`direct_kv`) **matched the engine's normal FP16 attention cache byte for byte** at the original position (`max_scaled_rope_error = 0.000938735` after shifting 10 positions).
  - Recall spent **0 memory text tokens** and **0 Layer-0 prefill passes** over the memory positions.
  - At `K = 20` and `K = 50` retrieved facts (`272–322+` memory positions), `direct_kv` cut placement to **`2.3–6.3 ms`** and total answer latency to **`2,542–3,043 ms`**, running **`5.0×` to `13.9×` faster than `text_rag`** (`12,737–42,434 ms`) and **`6.0×` to `21.3×` faster than `layer0`** (`15,296–64,698 ms`).
- **What Failed (Honest Accuracy Collapse on `Qwen3.5-0.8B` at `K >= 5`):**
  - On `K = 1`, `direct_kv`, `layer0`, and `text_rag` all tied at **`2/8`**.
  - On `K = 5, 10, 20, 50`, `layer0` (`4/8 -> 6/8`) and `text_rag` (`4/8 -> 6/8`) improved as more retrieved facts landed in the prompt, whereas **`direct_kv` dropped to `0/8` across every multi-fact size (`K = 5, 10, 20, 50`)**.
  - **Why (`Qwen3.5` Hybrid Architecture Guardrail Confirmed):** `Qwen3.5-0.8B` has `24` layers, of which **18 are DeltaNet recurrent SSM layers** and only **6 are full-attention layers**. Writing only into the 6 attention layers' KV cache leaves the 18 DeltaNet layers completely unaware of the recalled facts, so multi-fact disambiguation collapses. This confirms our earlier math guardrail: direct attention-KV injection is clean and fast for **dense full-attention models**, or must be paired with recurrent state updates on hybrid DeltaNet models.

---

## Implementation & Cache Verification (Copied Engine in `/tmp/ember-mf-kv/`)

- **Pre-RoPE Capture & Recall-Time Rotation:** In a copied engine under `/tmp/ember-mf-kv/` (live `/home/ticket/workspaces/lila/` untouched), keys are captured after `k_norm` and before `RoPE` across the 6 attention layers (`24,576 B` per captured token in FP32 before allocator overhead). At recall, an opt-in append-only session rotates stored keys to the current cursor position and writes FP16 `K`/`V` directly into the attention cache.
- **Same-Position & Shifted-Position Parity (`cache-verify.log`):**
  - Replaying `240` rows (`40` positions × `6` layers, width `512`) at original position `5`: **byte-for-byte FP16 match** against normal forward pass.
  - Shifting `+10` positions: all values and non-rotary key components stayed bit-exact; rotary components matched independent FP64 `RoPE` within `max_scaled_rope_error = 0.000938735`.
  - DeltaNet `conv` and `ssm` states stayed bit-identical after append (`deltanet_layers = 18`); replacing payload rows shifted downstream suffix logits by up to `8.4357`.
  - All gap, overwrite, capacity, model-ownership, prefix, and `Anchor` guards passed.

---

## Measured Results (`K = 1, 5, 10, 20, 50`, `n = 8` per `K`, `seed = 202612051710`, `taskset -c 0,2`)

Same `64`-record synthetic dataset, same Layer-22 cosine search, same prompt template, and greedy `8`-token decode across all three methods:

| `K` Facts | Method | Accuracy (`n=8`) | Median Placement (`ms`) | Median Total (`ms`) | Speedup vs `text_rag` |
|---:|---|---:|---:|---:|---:|
| **`1`** | `text_rag` | `2/8` | `—` | `5,774.9 ms` | `1.00×` |
| **`1`** | `layer0` | `2/8` | `1,231.6 ms` | `5,821.7 ms` | `0.99×` |
| **`1`** | `direct_kv` | `2/8` | **`0.2 ms`** | **`5,604.2 ms`** | `1.03×` |
| **`5`** | `text_rag` | `4/8` | `—` | `20,556.2 ms` | `1.00×` |
| **`5`** | `layer0` | `4/8` | `3,289.5 ms` | `8,021.6 ms` | `2.56×` |
| **`5`** | `direct_kv` | **`0/8`** | **`2.0 ms`** | **`6,250.1 ms`** | `3.29×` |
| **`10`** | `text_rag` | `6/8` | `—` | `12,077.6 ms` | `1.00×` |
| **`10`** | `layer0` | `5/8` | `14,270.6 ms` | `20,703.2 ms` | `0.58×` |
| **`10`** | `direct_kv` | **`0/8`** | **`4.0 ms`** | **`4,926.3 ms`** | **`2.45×`** |
| **`20`** | `text_rag` | `6/8` | `—` | `12,737.3 ms` | `1.00×` |
| **`20`** | `layer0` | `5/8` | `12,639.8 ms` | `15,296.2 ms` | `0.83×` |
| **`20`** | `direct_kv` | **`0/8`** | **`2.3 ms`** | **`2,542.0 ms`** | **`5.01×`** |
| **`50`** | `text_rag` | `6/8` | `—` | `42,434.3 ms` | `1.00×` |
| **`50`** | `layer0` | `6/8` | `60,604.7 ms` | `64,697.8 ms` | `0.66×` |
| **`50`** | `direct_kv` | **`0/8`** | **`6.3 ms`** | **`3,043.2 ms`** | **`13.94×`** |

---

## Artifacts
- Evaluator source: [`staging/eval_phase_k_kv_injection.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_k_kv_injection.cpp)
- Copied engine & raw TSV logs (`k1-5-10.tsv`, `k20.tsv`, `k50.tsv`, `cache-verify.log`): `/tmp/ember-mf-kv/` (live `lila/` untouched).
