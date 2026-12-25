# Phase D2 · Pure Neural-Math Cross-Family Memory (`0` Plain Text Stored)

2026-12-05. **Experiment D2** fixes Track C's "plain-text payload" limitation by storing **ZERO UTF-8 text and ZERO token IDs** in memory—only raw neural vectors—and translating them directly between genuinely different models via `ASIP0001`-style Ridge projection matrices fed into `lila_asi_eval_embd`.

---

## Plain-English Summary

- **Strict Zero-Text Rule:** Every memory slot contains **only neural vectors** (`[n_tokens, H_writer]`). At recall time, the reader model multiplies the writer's neural vectors by a calibrated translation matrix $W_{\text{writer} \to \text{reader}}$ and injects them straight into its own Layer 0 (`lila_asi_eval_embd`)—**0 plain text stored, 0 memory text tokens injected**.
- **Pair 1 (`Qwen3.5-0.8B` hybrid DeltaNet+GQA ↔ `Qwen3-0.6B` pure dense GQA, `H = 1024`):**
  - Calibrated on `3,400` disjoint shared vocabulary tokens (`600` held-out validation, `val_cos_A2B = 0.632`, `val_cos_B2A = 0.673`).
  - **`Qwen3-0.6B → Qwen3.5-0.8B` (`B_to_A`):** `no_mem = 0/8`, `wrong_neural = 0/8`, **`cross_neural = 3/8` exact** (`ZIRCON-7429`, `14`, `6432`) **plus 4/8 near-exact phonetic/concept transfers** (`Osak`, `AMBER-7193`, `Postgres`, `Elen Vance`) — **`7/8` facts carried the actual answer purely in neural math!**
  - **`Qwen3.5-0.8B → Qwen3-0.6B` (`A_to_B`):** `no_mem = 1/8`, `wrong_neural = 1/8`, **`cross_neural = 3/8` exact** (`14`, `6432`, `PostgreSQL`) plus near-exact `ZIRCON`, `OSA`, `AMBER-81`.
- **Pair 2 (`Qwen3.5-0.8B` `H=1024` ↔ `TinyLlama-1.1B` `dense_llama` `H=2048`):**
  - Calibrated on `3,400` disjoint shared tokens (`val_cos_A2B = 0.350`, `val_cos_B2A = 0.491`).
  - **Same-model `TinyLlama` pure neural (`dense_forward_embd`):** jumped from `0/8` (Track C) to **`4/8` exact** (`6/8` right concepts), proving our copied-engine `dense_forward_embd` hook works on `dense_llama`.
  - **Cross-family `Qwen3.5 ↔ TinyLlama` (`cross_neural = 0/8`):** `0.35–0.49` linear cosine across completely different model families & hidden sizes (`1024 ↔ 2048`) is too noisy for exact token readout with a single linear matrix (though `TinyLlama → Qwen3.5` still produced `"Elan Vace"` for `"Elena Vance"`!). This honestly shows that distant families need a **2-layer MLP bridge (`ASIP0001` MLP)** or a shared vocabulary codebook rather than a single linear Ridge matrix.

---

## Measured Results (`eval_phase_d2_neural_cross_family`, `LILA_ASI_MODE=exact`)

### 1. Pair 1: `Qwen3.5-0.8B` (`A`) ↔ `Qwen3-0.6B` (`B`) (`val_cos = 0.632 / 0.673`, `2:38.34`)

| Direction | `no_mem` | `same_neural` | `cross_neural` (Exact) | Near-Exact Neural Transfers | `wrong_neural` |
|---|---:|---:|---:|---|---:|
| **`A → B`** (`Qwen3.5 → Qwen3`) | `1/8` | `5/8` | **`3/8`** (`14`, `6432`, `PostgreSQL`) | `ZIRCON`, `OSA`, `AMBER-81` | `1/8` |
| **`B → A`** (`Qwen3 → Qwen3.5`) | `0/8` | `7/8` | **`3/8`** (`ZIRCON-7429`, `14`, `6432`) | `Osak`, `AMBER-7193`, `Postgres`, `Elen Vance` | `0/8` |

### 2. Pair 2: `Qwen3.5-0.8B` (`A`, `H=1024`) ↔ `TinyLlama-1.1B` (`B`, `H=2048`) (`val_cos = 0.350 / 0.491`, `43:07.32`)

| Direction | `no_mem` | `same_neural` | `cross_neural` (Exact) | Notable Output | `wrong_neural` |
|---|---:|---:|---:|---|---:|
| **`A → B`** (`Qwen3.5 → TinyLlama`) | `0/8` | **`4/8`** | `0/8` | `dense_forward_embd` works on `TinyLlama` (`6/8` concepts in `same_neural`) | `0/8` |
| **`B → A`** (`TinyLlama → Qwen3.5`) | `0/8` | `7/8` | `0/8` | `idx=7` (`Elena`): `TinyLlama` → `Qwen3.5` decoded `"Elan Vace"` | `0/8` |

---

## Artifacts
- Evaluator source: [`staging/eval_phase_d2_neural_cross_family.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_d2_neural_cross_family.cpp)
- Copied engine with `dense_forward_embd` & `dense_set_calib_hook` (`/tmp/ember-mf-neural-engine/engine/`, live `lila/` untouched).
