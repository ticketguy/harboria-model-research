# Phase D · Cross-Family Memory (`Qwen3.5-0.8B` ↔ `TinyLlama-1.1B`)

2026-12-05. **Track C** tests whether two genuinely different model families (`hybrid_qwen35` and `dense_llama`) can write to and search **one shared Memory Fabric bank (`ASIMF002`)** in both directions using `ASIP0001`-style learned projection bridges.

---

## Plain-English Summary

- **What Worked (Shared Cross-Family Retrieval & Portable Storage):**
  - Both models projected into **one shared 80-D retrieval space** (`ridge = 0.2` fit on 80 disjoint calibration addresses). Searching all 32 slots across both writers without a writer filter:
    - **`Qwen3.5` writes → `TinyLlama` searches:** `recall@1 = 4/8` (`50%`), `recall@3 = 5/8` (`62.5%`) — vs **`0/8`** when TinyLlama's space was shifted (`unpaired`).
    - **`TinyLlama` writes → `Qwen3.5` searches:** `recall@1 = 3/8` (`37.5%`), `recall@3 = 7/8` (`87.5%`) — vs **`0/8`** when unpaired.
  - **Zero memory text tokens at recall:** Both readers answered with `0` text tokens injected at query time (`neural_memory_tokens = 0` vs `121` / `108` for Text-RAG) and reproduced their own text-derived predictions identically (`answer_agreement = 8/8`, `max_logit_delta = 0`).
  - **100% reload integrity:** The single `335,872`-byte `ASIMF002` bank (`sha256: 82b4cc195b91c2d4b76a4737b6d160488adb9ca80719c962609539a17859ed1a`) reloaded bit-exactly.
- **What Failed / Honest Limitations (Answer Accuracy = `0/8`):**
  - **TinyLlama-1.1B-Chat (`oracle_text = 0/8`):** Even when handed the exact gold text record (`oracle_text`), TinyLlama's bare completion prompt (without its `<|user|>` chat template) output `"the"` on `7/8` questions and `"quarz"` (misspelling `"quartz"`) on `1/8`, scoring **`0/8`**.
  - **`Qwen3.5-0.8B` (`oracle_text = 4/8`, `neural = 0/8`, `text = 0/8`):** When handed the gold text directly (`oracle_text`), Qwen3.5 got `4/8` right (`alder`, `tulip`, `eagle`, `onyx`), but on all 4 of those cases its top-1 retrieved slot ranked `2–5` instead of `1`—so both `neural` and `text` read a wrong slot and scored `0/8`.
  - **Scope Boundary:** This proves **cross-family shared retrieval** + **portable record storage** (`ASIP0001`-style retrieval bridge), **not** raw internal KV/DeltaNet state transfer across different model architectures.

---

## Checkpoints

- **`Qwen3.5-0.8B` (`hybrid_qwen35`, arch `2`):** Existing live `.asi` cartridge (`24` layers, `H = 1,024`, `vocab = 248,320`), strictly read-only.
- **`TinyLlama-1.1B-Chat-v1.0` (`dense_llama`, arch `1`):** The local `Inkling` checkpoint (`inkling2_loop`, arch `0`) is unsupported by `asi-convert`, and all other local checkpoints were Qwen. With user approval, we downloaded TheBloke's `TinyLlama-1.1B-Chat-v1.0.Q4_0.gguf` (`637,699,456 B`) and converted it via a copied `asi-convert` in `/tmp` (`--requant none`) to a `637,128,704 B` `.asi` (`22` layers, `H = 2,048`, `vocab = 32,000`, `201` tensors).

---

## How the Test Works

Each checkpoint uses its own tokenizer and frozen input embedding table to encode an address (entity + field name), averaging unit-length token embeddings. A single-layer ridge map (`ridge = 0.2`) is fit per model on `20` calibration entities × `4` fields (`80` paired addresses, `160` rows per model including write + paraphrase cues) into a shared `80`-D retrieval space.

The held-out test (`seed = 202612050301`) uses `16` disjoint entities (`8` scored entities × `2` fields = `16` scored facts, plus `8` distractor entities × `2` fields = `16` distractors, `32` slots total). Each writer stores its learned `80`-D key and a portable UTF-8 record in `ASIMF002`; the bank is saved, freed, and reloaded from disk; then the *opposite* model queries all `32` slots without a writer filter. An unpaired control cyclically shifts TinyLlama's `80`-D coordinates by `17` on both write and read to verify the bridge—not chance similarity—drives cross-family recall.

---

## Measured Results (`eval_phase_d_cross_family --eval`, `elapsed = 1,354.30 s`, `peak_rss = 1,145,176 KiB`)

### 1. Cross-Family Retrieval & Zero-Token Readout Summary

| Direction (`Writer → Reader`) | `n` | `recall@1` | `recall@3` | Unpaired Control (`@1 / @3`) | `neural` Acc | `text` Acc | `no_memory` | `oracle_text` | `answer_agreement` (`max_logit_delta`) | Memory Text Tokens (`neural` vs `text`) | Avg Search (`ms`) | Avg Answer (`neural` vs `text`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5 → TinyLlama`** | `8` | **`4/8`** (`50.0%`) | **`5/8`** (`62.5%`) | `0/8` / `0/8` | `0/8` | `0/8` | `0/8` | `0/8` | `8/8` (`0`) | **`0`** vs `121` | `2.80 ms` | `21,029.8 ms` vs `41,107.7 ms` |
| **`TinyLlama → Qwen3.5`** | `8` | **`3/8`** (`37.5%`) | **`7/8`** (`87.5%`) | `0/8` / `0/8` | `0/8` | `0/8` | `0/8` | `4/8` | `8/8` (`0`) | **`0`** vs `108` | `0.78 ms` | `1,722.1 ms` vs `1,984.8 ms` |

*(Note: `TinyLlama` pre-warms its native `ASIPFX02` attention prefix during preparation (`llama_prefix_bytes = 11,719,168 B`), cutting recall-time answer latency from `41.1 s` to `21.0 s`; `Qwen3.5` caches Layer-0 embeddings (`qwen_embedding_bytes = 1,761,280 B`) and feeds them through `lila_asi_eval_embd`.)*

### 2. Per-Case Held-Out Log (`seed = 202612050301`)

| Writer → Reader | Gold Slot | Top Slot | Rank | Unpaired Rank | Cue | Expected | `neural` / `text` | `oracle_text` |
|---|---:|---:|---:|---:|---|---|---|---|
| `TinyLlama → Qwen3.5` | `0` | `14` | `3` | `29` | `locker tag for crystal orchard` | `orchid` | `"the"` | `"the"` |
| `TinyLlama → Qwen3.5` | `1` | `20` | `2` | `19` | `radio signal for amber lighthouse` | `alder` | `"the"` | **`alder`** |
| `Qwen3.5 → TinyLlama` | `3` | `3` | **`1`** | `28` | `radio signal for misty boathouse` | `jade` | `"the"` | `"the"` |
| `Qwen3.5 → TinyLlama` | `4` | `4` | **`1`** | `28` | `badge inscription for copper harbor` | `honey` | `"the"` | `"the"` |
| `TinyLlama → Qwen3.5` | `7` | `12` | `5` | `19` | `path marker for copper harbor` | `tulip` | `"the"` | **`tulip`** |
| `TinyLlama → Qwen3.5` | `8` | `8` | **`1`** | `25` | `path marker for misty boathouse` | `lilac` | `"the"` | `"the"` |
| `Qwen3.5 → TinyLlama` | `9` | `26` | `7` | `12` | `badge inscription for amber lighthouse` | `finch` | `"the"` | `"the"` |
| `Qwen3.5 → TinyLlama` | `11` | `11` | **`1`** | `16` | `locker tag for iron observatory` | `pear` | `"the"` | `"the"` |
| `TinyLlama → Qwen3.5` | `13` | `1` | `3` | `30` | `radio signal for golden meadow` | `eagle` | `"the"` | **`eagle`** |
| `Qwen3.5 → TinyLlama` | `16` | `0` | `2` | `11` | `locker tag for cedar station` | `raven` | `"the"` | `"the"` |
| `TinyLlama → Qwen3.5` | `21` | `12` | `2` | `26` | `path marker for cedar station` | `onyx` | `"the"` | **`onyx`** |
| `TinyLlama → Qwen3.5` | `23` | `23` | **`1`** | `20` | `radio signal for iron observatory` | `lemon` | `"the"` | `"the"` |
| `Qwen3.5 → TinyLlama` | `25` | `25` | **`1`** | `30` | `locker tag for ivory planetarium` | `quartz` | `"quarz"` | `"quarz"` |
| `Qwen3.5 → TinyLlama` | `27` | `27` | **`1`** | `30` | `badge inscription for ivory planetarium` | `bison` | `"the"` | `"the"` |
| `Qwen3.5 → TinyLlama` | `28` | `12` | `4` | `14` | `path marker for golden meadow` | `fig` | `"the"` | `"golden"` |
| `Qwen3.5 → TinyLlama` | `29` | `26` | `6` | `17` | `badge inscription for crystal orchard` | `maple` | `"the"` | `"the"` |

---

## Smoke Gate (`--smoke`, 1 Practice Fact)
- `Qwen3.5`: `neural = "the"`, `text = "the"`, `max_logit_delta = 0`, `neural_memory_tokens = 0`.
- `TinyLlama`: `neural = "the"`, `text = "the"`, `max_logit_delta = 0`, `neural_memory_tokens = 0`.
- `smoke elapsed = 45.25 s`, `peak_rss = 1,123,232 KiB`.

---

## Reproduction & Fingerprints

Source landed at [`staging/eval_phase_d_cross_family.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/eval_phase_d_cross_family.cpp).

| File | SHA-256 |
|---|---|
| `lila_qwen35_08b_v26_r4.asi` (read-only) | `8ffd8b75418b4fcd23b33d30c02e69ba772626fa7acd692c16df96e60a3432e6` |
| `liblila_asi.so` (read-only) | `cef226681ed2a038dcf7cd50a41abe3c020366474a611110ad845dd82e2c410c` |
| Downloaded TinyLlama GGUF | `da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556` |
| Converted TinyLlama `.asi` | `9f1274380866a4682fe9a6ac6057fa78334c2a263fd3dc9ebf5c344f698941c2` |
