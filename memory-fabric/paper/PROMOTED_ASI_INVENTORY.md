# Promoted `.asi` Inventions Inventory & Verified Experimental `v2.7` Stack

> **Purpose:** A plain-English reference of every custom `.asi` (Active System Image) invention promoted in the live Lila C11 engine (`/home/ticket/workspaces/lila/source/engine/asi/`), every newer `v2.7` experiment verified on disk (and what is *not* yet promoted), and how those tools map to **Memory Fabric** with honest technical guardrails.

---

## Quick Name Registry (Official, Historical & Experimental)

| Name | Engineering ID / Area | Status | What It Is (Plain English) |
| :--- | :--- | :--- | :--- |
| **`Sieve`** *(early `Prism`)* | `Exp E03` + `Exp 8B` | `[PROMOTED]` | Two-stage 1-bit/2-bit vocabulary screening (`H=256..8192`) |
| **`Anchor`** | `Exp E06` (`state_centric_c`) | `[PROMOTED]` | 16-slot Copy-on-Write state tree (`ASITREE1`), WAL crash recovery, confidence API |
| **`Torrent`** | `Exp E07` | `[PROMOTED]` | CPU-packed `Q4_REPACK`/`Q3_SPLITLUT`, BLIS `6×16`, `MADV_HUGEPAGE`, `B<=2` spec |
| **`ChunkWY-16`** | `Exp 8G` | `[PROMOTED]` | Zero-alloc `28.31 KiB` L1-fused DeltaNet prefill (`LILA_ASI_CHUNKWY=auto`) |
| **`Rail`** | `Exp E05` (`grammar_sparse_head`) | `[PROMOTED]` | Pure-C `<tool_call>` JSON-Schema DFA guardrails + sparse `lm_head` + forced fast-forward *(defined in `asi_grammar_sparse.h`, `lila_asi.h`, `asi_backend.py`, and `ASI_VERSIONS.md`)* |
| *(No codename)* | `Exp E04` (`dense_transformer`) | `[PROMOTED]` | Unified Dense Transformer handler (`Llama`, `Gemma`, `Qwen2`, `Qwen3`) |
| *(No codename)* | `Vision V1–V8`, `ASIG0001`, `ASIP0001` | `[PROMOTED]` | `.asiv` vision sidecar, declarative vision graph, sealed pairing bridges |
| *(No codename)* | `Exp 8A`, `E08-D`/`8F`, `E08-E`, `asi-convert`, `ASISIG1` | `[PROMOTED]` | Paged quantized KV (`fp16|q8_0|q4_0`), 9 RoPE rulers, Auto-RAM, C++17 packer, Ed25519 |
| *`Genesis`, `Anvil`, `Voyager`, `Hydra`, `Medusa`, `Troy Gate`, `Argus`, `Prism`* | `v2.0`–`v2.3`, `E01`–`E03` (Nov 19) | `[RETIRED]` | Early Nov 19 codenames recorded in `ASI_RESEARCH_JOURNAL.md:563`, superseded by plain version IDs + earned codename policy |
| **`Quartz Runner`**, **`Wafer-Stream`**, **`Die-Bing`**, **`ASIG0002`** | `v2.7` stack (`experiments/`) | `[EXPERIMENTAL]` | Fixed-RAM hot-layer pinning, `O_DIRECT` `256 KiB` ring, shared-wafer `B=2..4`, Universal LLM Graph VM |

---

## 1. Every Promoted `.asi` Invention (`ASI v2.6.0` + `E08 Phase 1` + `Wave 2A/2B`, Live in `liblila_asi.so`)

These capabilities are promoted and live in [`liblila_asi.so`](file:///home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so) (`997,032 B`, SHA-256 `cef226681ed2a038dcf7cd50a41abe3c020366474a611110ad845dd82e2c410c`):

### 1.1 `.asi` v2 Self-Contained Binary Cartridge (`asi_v2.h`, `asi_v2.c`, `ASI_FORMAT.md`)
- **What it does in plain English:** Packages everything a model needs—architecture config, weights, tokenizer, chat template, vision/audio, adapters, signatures, and optional memory/bridge sections—into a single 4 KiB page-aligned binary file (`ASI!`, version `2`). The OS maps the file straight into memory (`mmap`) with zero copying and no Python or external framework dependencies.
- **What it actually achieved:**
  - 64-byte file header (`AsiV2Header`) + 32-byte section directory (`AsiV2SectionEntry`) supporting 17 defined section types (`0x01`–`0x11`) and 5 model architectures (`dense_llama`, `hybrid_qwen35`, `dense_gemma`, `dense_qwen2`, `dense_qwen3`).
  - Page-aligned sections (`ASI_V2_PAGE_SIZE = 4096`) enable lazy demand-paging so smaller models start cleanly without copying weights into heap RAM.
  - Strictly separates the read-only `.asi` cartridge from the C11 runtime and host application.

### 1.2 `Sieve` Two-Stage Vocabulary Screening (`Exp E03` + `Exp 8B` Universal Sieve, `lila_lm_head_candidate.h`, `ASI_SEC_SIEVE_SKETCH 0x11`)
- **What it does in plain English:** Normally, picking the next word requires multiplying the model's hidden state against every single word in the vocabulary (e.g., 248,320 words), which burns memory bandwidth. **Sieve** compresses every vocabulary row into a tiny 1-bit or 2-bit "sketch" tile (`1bit512`, `1bit1024`, or `2bit1024`), uses fast AVX2 SIMD instructions to score all words at once, keeps only the top `K` candidates (e.g., `K = 2048` or `1024`), and runs exact math only on those `K` winners.
- **What it actually achieved:**
  - **`Exp 8B` Universal Sieve:** Works across any hidden size `H` from `256` to `8192` (`H % 64 == 0`), preserving every vocabulary token across all languages, with **`16/16` (100%) Top-1 recall** across `H=1024..4096` and **`7.90×–10.83×`** speedup (`V=32768`).
  - Pre-allocated workspace (`lila_lhc_workspace_create`) guarantees **zero heap allocations** (`malloc`/`free`) during token decode.
  - Pre-built sketches can be sealed into `.asi` section `0x11` (`ASISV01`, 64-byte `AsiSieveSketchHeader`) and loaded zero-copy via `lila_lhc_from_serialized()`.
  - Also supports multi-lane speculative verification (`lila_lhc_forward_spec_pool`), reading the coarse sketch index once across all draft lanes.

### 1.3 `Torrent` (`Exp E07`) & `ChunkWY-16` (`Exp 8G`) Decode/Prefill Kernels (`asi_v2.h`, `lila_asi.h`, `asi_arch.c`)
- **What it does in plain English:** Speeds up both reading prompts (prefill) and generating replies (decode) on CPU using bit-packed weights, cache-aware tiling, and self-speculative drafting.
- **What it actually achieved:**
  - **`Q4_REPACK` (`100`):** 4-bit weights repacked in groups of 64 (`4.25` bits per weight: 2-byte FP16 scale + 32-byte nibbles) arranged for AVX2 registers.
  - **`Q3_SPLITLUT` (`101`, opt-in):** 3-bit split-plane lookup-table tiles (`3.125` bits per weight) using `vpshufb`.
  - **`ChunkWY-16` (`Exp 8G`, `LILA_ASI_CHUNKWY=auto`):** Zero-alloc `28.31 KiB < 32 KiB` L1-resident `C=16` fused DeltaNet prefill scan (`cos=1.00000000` `FP32_REF`, `cos=0.99896767` `Q8_K`; beats `CHUNKWY=0` on live `Qwen3.5-0.8B`: `Q6_K` `69.7/66.4` vs `67.9/65.5 tok/s`, `Q4_REPACK` `27.3` vs `25.1 tok/s` at `pf256`).
  - **`BLIS 6x16` (`LILA_ASI_BLIS_PREFILL`):** L1-blocked prefill matrix multiply for batches `>= 96` tokens.
  - **Paired 2-Row Matvec (`Q6K_DOT2` / `Q4K_DOT2`), `MADV_HUGEPAGE`, & Self-Speculative `B<=2` cap (`LILA_ASI_SPECULATIVE`).**
  - **Important caveat verified in `Exp M1` / `v2.7`:** Promoted `v2.6.0` `Torrent` still defaults to **50% col-major sparse `ffn_down`** (`LILA_ASI_FFN_SPARSE_KEEP=0.5` in `fast` mode). Subsequent `v2.7` experiments (`EXP_M1_ROOFLINE_REPORT.md`, `V27_AB_REPORT.md`) proved that col-major `50%` `ffn_down` (`1.70 GB/s`) is slower and higher-perplexity than **100%-dense row-major `Q4_REPACK` `ffn_down`**.

### 1.4 `Exp 8A` Lazy Paged + Quantized KV Cache (`asi_dense.c`, `LILA_ASI_KV_QUANT=fp16|q8_0|q4_0`)
- **What it does in plain English:** Stores conversation memory (attention K/V cache) in 32-token pages allocated lazily only when tokens land in them, with optional 8-bit (`q8_0`) or 4-bit (`q4_0`) compression.
- **What it actually achieved:**
  - `fp16`: `0.0` drift.
  - `q8_0` (`34 B` per 32 elements): **`1.88×` RAM reduction**, `cos = 0.999986`.
  - `q4_0` (`18 B` per 32 elements): **`3.66×` RAM reduction**, `cos = 0.996408` (when `head_dim % 32 == 0`, otherwise safely falling back to FP16).
  - Verified across AVX2, Scalar, and ASan+UBSan (`128 KiB` lazy growth for 64 tokens inside `max_ctx=4096`).

### 1.5 `Anchor` (`Exp E06`) State-Centric CoW Tree & Crash-Recoverable WAL (`asi_state_centric.h`)
- **What it does in plain English:** Treats the model's live internal state (KV cache + DeltaNet recurrent state + RNG state) like a version-controlled file system. You can fork up to 16 branches in memory without copying shared 16-token KV pages (Copy-on-Write), tag each branch as `ACTIVE`, `COMMITTED`, or `ABANDONED`, save checkpoints to disk (`ASITREE1`), and recover cleanly from a crash via a Write-Ahead Log (`LilaAsiWal`).
- **What it actually achieved:**
  - `ASITREE1` (216-byte header, dual CRC-64 checksums) tracks `AsiBranchProvenance` (`branch_id`, `parent_branch_id`, `state_version`, `status`, `token_trajectory_sha256[32]`) and blocks `lila_asi_cp_commit` if a branch was marked `ABANDONED`.
  - `lila_asi_session_state_sha256` hashes raw DeltaNet (`conv + ssm`) and FP16 KV cache bytes for exact zero-pollution verification across branches.
  - `lila_asi_wal_resume` reloads the latest valid `ASITREE1` checkpoint and replays only un-checkpointed tail tokens + `rng_state`.
  - `lila_asi_sample_ex` exposes exact C11 confidence stats (`top1_logit`, `top2_logit`, `margin`, `top1_logprob`, `entropy`).

### 1.6 `Vision V1–V8`, `ASIG0001` Vision Graph & `ASIP0001` Sealed Pairing Bridges (`asi_vision.c`, `asi_graph.h`, `asi_pairing.h`)
- **What it does in plain English:** Lets a `.asi` model see images via a standalone `.asiv` sidecar (`110.59 MiB`), runs vision blocks from a declarative `ASIG0001` operation table (`15` opcodes), and seals a validated translator bridge (`ASIP0001`, Linear or 2-layer MLP) inside section `0x10` so a vision encoder can talk to an LLM without touching the base model weights.
- **What it actually achieved:**
  - `ASIP0001` (192-byte `AsiPairingHeader`) records lifecycle state (`DISCOVERED` -> `APPROVED` / `REJECTED`), validation metrics (`val_passed`, `val_cosine`, `val_loss`), and cryptographic bindings (`source_vision_sha256`, optional `target_llm_sha256`), executed natively in C11 (`asi_pairing_validate`, `asi_pairing_check_llm_compat`, `asi_pairing_apply`).
  - `ASIG0001` executes vision graphs in C11 (`asi_graph_validate`, `asi_graph_execute_vision`) — **note:** `ASIG0001` in `liblila_asi.so` covers Vision only; the universal LLM Graph VM (`ASIG0002` / `asi_graph_vm.c`) is still in `experiments/` (see Section 2).

### 1.7 `Rail` (`Exp E05` `grammar_sparse_head`, `asi_grammar_sparse.h`, `asi_grammar_sparse.c`, `e05_bridge.c`)
- **Naming Note:** Official working feature name **`Rail`** (`ASI_RAIL_WORKING_NAME = "Rail"` in `asi_grammar_sparse.h` and `src/core/asi_backend.py`, `ASI_FEATURE_RAIL_NAME` in `lila_asi.h`, and `ASI_VERSIONS.md`; opt-out kill switch: `LILA_ASI_DISABLE_E05=1`).
- **What it does in plain English:** Compiles up to `512` JSON-Schema tool signatures (`ASI_GRAMMAR_MAX_TOOLS = 512u` in `v2`, optional args, RFC-8259 UTF-8 strings) directly into a pure-C11 finite-state machine (DFA) and routes every `<tool_call>` token through 3 fast cases:
  1. **Forced-Token Fast-Forward (`0` `lm_head` math):** Whenever the JSON syntax is 100% deterministic (like `\n{"name": "` or `"}}\n</tool_call>`), C11 feeds those exact tokens straight through without touching `lm_head` at all (**`72.90%` / `234 of 321` tokens skipped**).
  2. **Grammar-Sparse `lm_head`:** At real choice points (tool name or argument values), it evaluates exact `Q6_K` / universal 8-quant rows **only** on the legal token IDs (averaging **`11.93` legal rows/call**, **`0.142–0.148 ms/call`**, **`0.0` `max_abs_diff`** vs full `Q6_K`).
  3. **Sieve + Mask Fallback:** When >`2,048` tokens are legal (e.g. open strings), it falls back to `Sieve` or exact `lm_head` and masks illegal tokens to `-1e30f`.
- **What it actually achieved:**
  - On real `Qwen3.5-0.8B`: **`23.261 tok/s`** (`5.071×` faster than `llama.cpp` eager GBNF, `8.347×` faster than sample-first GBNF), **`10/10` valid tool JSON** (vs `5/10` unconstrained).
  - On held-out 40-task agent benchmark (`E05 v2`): **`85.00%` (`34/40`, `25/25 = 100%` valid JSON)** vs `77.50%` (`31/40`) unconstrained and `llama.cpp` GBNF.

### 1.8 Multi-Architecture `AsiArchHandler`, `E08-D`/`Wave 2A` Long-Context Rulers & Internal Hooks (`asi_arch.h`, `lila_asi.h`, `asi_dense.c`)
- **What it does in plain English:** Gives all 5 supported model families one common C interface (`AsiArchHandler`), supports 9 RoPE context-extension modes (`standard`, `linear`, `ntk`, `yarn`, `llama3`, `longrope`, `dynamic_ntk`, `dynamic_yarn`, `dynamic_llama3`), lets external code inject raw FP32 embeddings directly into Layer 0 (`lila_asi_eval_embd`), and taps internal activations (`calib_hook`) or prefix snapshots (`ASIPFX02`).

### 1.9 `O(N)` Hash-BPE & SentencePiece Unigram Viterbi Tokenizer (`asi_tokenizer.c`) + `asi-convert` C++17 Streaming Packer (`tools/asi_convert.cpp`)
- **What it does in plain English:** Runs tokenization in pure C11 (auto-detecting BPE and SentencePiece Unigram, `15/15` exact parity, `2.19×` faster init, `4.02×` smaller RSS, `7.73×–8.05×` faster encode) and converts GGUF, Safetensors, or raw `.npy`/`.bin` models to `.asi` v2 in C++17 without Python at **`43.0 MiB` peak RSS**.

### 1.10 `E08-E` Smart Auto-RAM (`LILA_ASI_STREAM_EVICT=auto|0|1`, `LILA_ASI_RAM_BUDGET_MB`)
- **What it does in plain English:** Automatically enables `mmap` streaming (`MADV_WILLNEED` + `MADV_DONTNEED`) when model weights exceed `70%` of `LILA_ASI_RAM_BUDGET_MB` (or host free RAM).
- **Verified Caveat (`Exp S2` & `Step 1`):** Works well when the model fits inside available host RAM + OS page cache, but on truly larger-than-RAM workloads under a strict memory cap (e.g., `27B` inside a `5.0 GiB` cgroup), `MADV_DONTNEED` on `MAP_SHARED` leaves `90%–100%` of pages in the Linux page cache and triggers severe `mmap` thrashing (`4,574` major page faults, `49.66 s/tok`).

### 1.11 Cryptographic Integrity & Legacy Bytecode Rejection (`asi_v2.h`, `asi_ed25519.h`)
- **What it does in plain English:** Protects `.asi` files with per-section `CRC-64 ECMA` checksums, optional self-contained `RFC 8032 Ed25519` digital signatures (`ASISIG1`, `ASI_SEC_SIGNATURE 0x0E`, fail-closed via `LILA_ASI_REQUIRE_SIGNATURE=1`), and explicit rejection of untrusted legacy bytecode (`ASI_SEC_BYTECODE_LEGACY 0x05`).

---

## 2. Verified Experimental `v2.7` Stack (Proven in `lila/source/engine/experiments/`, NOT Yet Promoted)

> **Important Honesty Boundary:** The four capabilities below are **verified on disk** in Lila's experiment reports, with zero production edits to `source/engine/asi/` yet. They are **not** in `liblila_asi.so` yet, and none of them have been benchmarked on Memory Fabric's small random memory slots yet.

### 2.1 `Wafer-Stream` (`O_DIRECT` `256 KiB` Async Ring, `QD=16`) & `Quartz Runner` (Fixed-RAM Static Pinning)
- **Verified in [`exp_s2_wafer_quartz/REPORT.md`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_s2_wafer_quartz/REPORT.md):**
  - On a `1.0 GiB` tiled `Q4_REPACK` weight file (`4096 × 256 KiB` wafers): bit-exact parity (`max_abs_diff = 0.000000e+00`, `cos = 1.0000000`) vs `mmap`.
  - `Wafer-Stream` (`B=1`, `8 MiB` ring, `QD=16`): `265.12 MB/s`, `18.65 MiB` Peak RSS, **`0.00%` Linux page-cache residency (`mincore()`)**, `0` major page faults — vs bounded `mmap + WILLNEED/DONTNEED` (`250.84 MB/s`, `100.00%` page cache).
  - `Quartz Runner` (`256 MiB` hot tiles pinned + `Wafer-Stream` cold): **`2.049 tok/s`** (`962.47 MB/s`) vs `mmap + MADV_DONTNEED` (`1.674 tok/s`, `90.62%` page cache) — **`1.22×` faster** at `0.00%` page cache.
- **Verified in [`exp_quartz_static_pin/REPORT.md`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_quartz_static_pin/REPORT.md) (`Qwen3.8-27B` inside `5.0 GiB` cgroup `MemoryMax=5G, MemorySwapMax=0`, `n=8`):**
  - `llama.cpp --mmap` (`Q4_0`): hit the `5,120.0 MiB` RAM ceiling (`4,574` major faults), `16.15 GB/tok` SSD read, **`49.66 s/tok`** (`0.02014 tok/s`, `524.36 s` wall).
  - `ASI Wafer-Stream + Quartz Static Pin` (`--pin-mb 3200`, `3,198.9 MiB` pinned): **`10.94 GB/tok`** SSD read (`-32.2%`), **`29.93 s/tok` mean / `28.02 s/tok` med** (`0.03341` / `0.03569 tok/s`, **`1.66×–1.77×` faster**), `300.68 s` wall (**`1.74×` faster**), `3,745.3 MiB` cgroup peak (**`-1,374.7 MiB` RAM**), `0.00%` cold page cache, `8/8` token parity.

### 2.2 `Die-Bing` (Shared-Wafer `B=2..4` Multi-Ray Compute)
- **Verified in `Exp S2`:** Reusing each streamed `256 KiB` wafer across `B=2` and `B=4` candidate vectors lifted throughput from `0.247 tok/s` (`B=1`) to `0.684 tok/s` (`B=2`, `2.77×`) and **`0.869 tok/s` (`B=4`, `3.52×`)** at `0.00%` page cache.
- **Verified in [`V27_27B_STACK_REPORT.md`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/V27_27B_STACK_REPORT.md) (`Qwen3.8-27B`, `Anchor` parallel branches):** `B=2` hit `1.83×` speedup (`40.436 s/pass`), `B=4` hit **`3.88×` speedup** (`38.054 s/pass` vs `147.56 s` sequential) with `0.00%` page cache and `4/4` argmax parity.

### 2.3 `ASIG0002` Universal LLM Graph VM (`asi_graph_vm.c` + `asi_planner.c`)
- **Verified in [`LAYER23_REPORT.md`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/LAYER23_REPORT.md) & [`V27_27B_STACK_REPORT.md`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/V27_27B_STACK_REPORT.md):**
  - Zero model-brand branching (`asi_graph_vm.c` + `asi_planner.c` execute purely from `ASIG0002` opcodes + tensor shapes + host telemetry).
  - Passed all 3 pre-27B gates: `0.8B` `64/64` exact parity (`5.96 tok/s` VM vs `4.16 tok/s` native C), synthetic 3-loop Top-2 MoE (`cos = 1.00000000`), and `0.8B` larger-than-RAM `O_DIRECT` (`0.00%` page cache, `16/16` match).
  - Real `Qwen3.8-27B` (`n=16`, `--ram-budget-mb 2048`, `O_DIRECT`): coherent English output at `1,859.0 MiB` Peak RSS (`0` major faults, `0.00%` page cache, `367.4 MB/s` SSD).

### 2.4 `v2.7` Kernel Fixes (`EXP_M1_ROOFLINE_REPORT.md`, `exp_v27_candidate/REPORT.md`, `v27_candidate_ab/V27_AB_REPORT.md`)
- **Verified in `v27_candidate_ab` (`N=15` paired A/B under `taskset -c 0,2`):**
  - Memoized `CPUID` (`asi_cpu.h`), full-row `+128 B` prefetch (`q4k.h`), fused `RMSNorm + Quantize`, and replacing col-major 50% sparse `ffn_down` with **100%-dense row-major `Q4_REPACK` `ffn_down`**.
  - **Measured gains (`Q4R v2.7-cand dense row-major` vs `v2.6.0 col-50%`):** **`+34.04%`** `B=1` decode (`8.12` vs `6.06 tok/s`), **`+40.17%`** `Die-Bing` spec decode (`15.85` vs `11.31 tok/s`), **`+122%` to `+147%`** prefill (`45.29` vs `18.31 tok/s` at `128t 2T`), and better accuracy (`3,146` unseen tokens: PPL `13.2003 -> 12.2351` [`-7.31%`], Mean KL vs `Q6_K` `-19.30%`, Top-1 `+2.64 pp` to `81.63%`).
  - **Caveat:** Under `loadavg 3.0–5.9`, `Q6_K` prefill showed `-7.79%` to `-11.17%` variance on some sizes; and `v2.7` is not yet promoted into `liblila_asi.so`.

---

## 3. Upgraded Mapping: How `.asi` Tools Solve Memory Fabric Problems (With Verified Guardrails)

| Memory Fabric Problem | `.asi` Tool(s) & Status | Plain-English Solution & Verified Guardrail |
| :--- | :--- | :--- |
| **1. Fast search across 100k–1M memories** | **`Sieve`** (`0x11`) `[PROMOTED]` + **`Quartz Runner`** `[EXPERIMENTAL]` | Pin **only** the `Sieve` 1-bit key sketch in RAM via `Quartz Runner`: for `1,000,000` memories at `H = 1024`, a 1-bit sketch is **`128 MB`** (`1M × 128 B`, plus `~4 MB` row norms = `~132 MB` total). `Sieve` scores all 1M slots in RAM in milliseconds with **0 disk reads** and returns only the top `K = 16–64` matching slot IDs. |
| **2. Shrinking `98.5 KB` memory slots** | **`Q4_REPACK` (`100`) / `q4_0` KV** `[PROMOTED]` + **Metadata Compaction** `[GUARDRAIL]` | Moving `K` (`1,024`) + `V` (`20 × 512 = 10,240`) from `float64` (`90,112 B`) to **`Q4_REPACK`** (`5,984 B`, `15.06×` smaller) or **`q4_0`** (`6,336 B`, `14.22×` smaller) shrinks weights ~15×. **Guardrail:** Each slot today also stores `~8,400 B` of `float64` metadata/FUR/ELLA, so metadata must *also* be compacted (`~256–512 B`) to actually hit **`~6.5 KB/slot`** (`~6.5 GB` for 1M slots), and readout accuracy with 4-bit slots must be tested on `NB-01..NB-10` + 100 blind facts. |
| **3. Zero-prefill direct internal injection** | **`Exp 8A` (`q4_0`/`q8_0` KV)** + **`Anchor` (`ASITREE1`)** `[PROMOTED]` + **RoPE/SSM Guardrail** | **Verified in `asi_dense.c:1938, 2478`:** Today's KV cache applies RoPE *before* storing `K`. **Clean rule:** To inject arbitrary memories without Layer-0 prefill, store keys **Pre-RoPE** in `q4_0`/`q8_0` and apply recall-time RoPE positions (or use soft-token `lila_asi_eval_embd`). Reserve **`Anchor` (`ASITREE1`)** DeltaNet SSM grafting strictly for shared-prefix branching—never linearly add unrelated DeltaNet SSM matrices. |
| **4. One `.asi` Brain with 2+ different models** | **`ASIP0001` (`0x10`)** + **`AsiArchHandler`** `[PROMOTED]` + **Honest Boundary** | `ASIP0001` Vision->LLM pairing is proven live today, while direct cross-LLM internal KV/latent transfer through a tiny MLP bridge is **still unproven**. **What works cleanly now:** Use `ASIP0001` bridges to map Model A and Model B into **one shared `Sieve`-indexed retrieval space** over the same memory bank, while storing recalled payloads in a model-portable form (compact tokens/codebooks, soft embeddings, or per-model Pre-RoPE KV). |
| **5. Running 1M memories on 6 GB RAM** | **`Quartz Runner` + `Wafer-Stream` (`O_DIRECT`)** `[EXPERIMENTAL — REPLACES LILA_ASI_STREAM_EVICT]` | `Exp S2` & `Step 1` proved `mmap + MADV_DONTNEED` (`LILA_ASI_STREAM_EVICT`) leaves `90%–100%` of pages in the Linux page cache and thrashes under a 5–6 GB cap. Instead: pin the `~132 MB` `Sieve` 1-bit sketch in RAM (`Quartz Runner`), then fetch only the top `K = 16–64` cold slots from SSD via `Wafer-Stream` (`O_DIRECT`) -> `0.00%` page cache, `<200 MB` RAM total. *(Needs a small-slot random `O_DIRECT` benchmark on Memory Fabric before promotion.)* |
| **6. Tamper-proof memory & signed models** | **`ASISIG1` (`Ed25519`) + `CRC-64` + `0x05` Rejection** `[PROMOTED]` | Per-section `CRC-64 ECMA` catches corruption, `ASISIG1` (`Ed25519`) verifies model/memory provenance, and `0x05` rejection blocks untrusted legacy bytecode. |
