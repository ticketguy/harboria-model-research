# Doc 21 — Lila / ASI v2.7 Storage-Native Co-Design & Full-Stack Transformer Elimination Blueprint

> **Author:** `debby` (`debby@harboria.labs`) · **Date:** 2026-12-30  
> **Scope:** Architectural co-design connecting Debby's KHL-Native / Consolidated Operator ("Ruby") research line directly to **`ticketguy/Lila`**'s Pure-C11 **ASI v2.7** inference engine (`engine/asi/`).  
> **Evidence Discipline:** Every `Lila` symbol, struct field, and constant below is verified verbatim against `ticketguy/Lila` via `gh api` (read-only). Throughput projections in Section 3 are **analytical roofline calculations** (NOT measured 100B–1T benchmark claims).

---

## 1. Why Conventional 100B–1T Transformers Break Storage-Resident Inference

In `ticketguy/Lila`, `engine/asi/asi_planner.{h,c}` already implements the infrastructure required to execute models larger than RAM (`ASI_PLAN_LARGER_THAN_RAM`):
- **Quartz Runner (`quartz_pinned_bytes`):** pins hot tensors permanently in RAM (`ASI_NODE_F_HOT_PIN`).
- **Wafer-Stream (`wafer_ring_bytes`):** uses an `O_DIRECT` file descriptor (`direct_fd`) with a `16`-slot × `2 MiB` (`32 MiB` total, `4096`-byte aligned) ring buffer (`WAFER_RING_SLOTS = 16u`, `WAFER_RING_SLOT_SIZE = 2u * 1024u * 1024u`), plus `4` staging slots for cold tensors `> 2 MiB` and a `QD=16` asynchronous prefetch worker (`io_thread`, `pq[16]`).
- **Wafer Alignment:** `ASI_WAFER_ALIGN = 262144u` (`256 KiB` optimal storage tile in `engine/asi/asi_graph_v2.h`).
- **Small Quartz Embedding Row Cache:** `EMBED_CACHE_ROWS = 1024u` (`asi_planner.c`) caches hot `token_embd` rows on `O_DIRECT` so embeddings never need full-table residency.
- **Persistent State Trees:** `ASITREE1` checkpoints (`engine/asi/asi_state_centric.h`) serialize `n_dn` DeltaNet/SSM states (`conv_bytes`, `ssm_bytes`) and `n_fa` FP16 KV-cache tensors (`k_bytes`, `v_bytes`) with CRC-64 integrity.

**Why a conventional dense `RoPE + SwiGLU` Transformer fights Lila at 100B–1T:**
1. **`active_bytes_per_token ≈ file_size_bytes`:** Every token reads 100% of attention and dense SwiGLU matrices from NVMe. On PCIe Gen4 (`7 GB/s`) or Gen5 (`14 GB/s`), a 4-bit dense `100B` (`~50 GB`) or `1T` (`~500 GB`) model is physically capped at `~0.14–0.28 tok/s` (`100B`) or `~0.014–0.028 tok/s` (`1T`) — no software optimization can bypass reading 50–500 GB per token.
2. **KV Cache Competes Directly with `quartz_pinned_bytes`:** `VmKvState` (`asi_graph_vm.c`) grows linearly with `max_ctx` (`FP16 K/V`). At long contexts, KV pages push hot weights out of `ram_budget_bytes`, forcing cold thrashing and ballooning `ASITREE1` checkpoint files (`k_bytes + v_bytes`).
3. **Serial Layer Dependency Starves `QD=16` Prefetching:** Because standard Transformers compute Layer `l` completely before selecting anything in Layer `l+1`, the async `io_thread` cannot prefetch Layer `l+1`/`l+2` cold wafers while Layer `l` executes.

---

## 2. Exact KHL-Native ("Ruby") ↔ Lila `ASIG0002` Co-Design Mapping

Lila's `ASIG0002` Graph VM (`engine/asi/asi_graph_v2.h`, `18` coarse opcodes, 96-byte `AsiGraphV2Node`) already matches a **consolidated KHL + sparse-set cold-slab** architecture almost opcode-for-opcode:

| Architectural Responsibility | KHL-Native / Ruby Component | Lila `ASIG0002` / `asi_planner` Placement | Existing or Proposed Opcode |
|---|---|---|---|
| **Hot Reasoning & Memory Core (`O(1)` state)** | `b1_consolidated_lean` / `b4_consolidated_surp` (`Wq, Wq2, Wk, Wv, Wo, W_og`, Laplace poles, `split_tau` gates) | **Quartz Pinned** (`ASI_NODE_F_HOT_PIN`) — always in RAM/VRAM | **Proposed:** `ASI_V2_OP_KHL_STEP` (fits 96-byte node; reuses `VmDeltaNetState`-style fixed buffer with **`n_fa = 0`**!) |
| **Causal Local Mixing (zero wrap leak)** | Per-channel depthwise causal `conv4` (`Kc_q, Kc_q2, Kc_k`) | **Quartz Pinned** (tiny `12 * Dm` params/layer) | **Existing:** `ASI_V2_OP_CONV1D_STATE` |
| **Cross-Layer Surprise Routing & Lookahead** | `B3/B4` innovation gate `tanh(\|e\|/√d)` + `W_surp` (`l → l+1`) | **Quartz Pinned** — emits early cold-slab IDs for `pq[16]` | **Existing:** `ASI_V2_OP_GATED_RESIDUAL` + **Proposed:** planner prefetch hint (`wafer_prefetch_reqs`) |
| **Cold 100B–1T Knowledge Capacity** | Page-aligned sparse-set bank (`F1` Sparse-Hopfield / `F4` Product-Key / block-clustered experts, `<0.5%` active) | **Wafer-Stream Cold** (`256 KiB` `ASI_WAFER_ALIGN`, `O_DIRECT` `WAFER_RING_SLOTS=16`) | **Existing:** `ASI_V2_OP_TOPK_ROUTER` + `ASI_V2_OP_MOE_DISPATCH` |
| **Amortized Depth Thinking in RAM** | Repeat hot Quartz block `K` times per cold wafer fetch | **Quartz Pinned** (0 extra SSD reads per extra thought step!) | **Existing:** `ASI_V2_OP_LOOP_BEGIN` / `ASI_V2_OP_LOOP_END` |
| **Embeddings (`O(V*D)` cold table)** | Standard / Byte-Patch2 embedding lookup | **Quartz Row Cache** (`EMBED_CACHE_ROWS = 1024u` on `O_DIRECT`) | **Existing:** `ASI_V2_OP_EMBED_LOOKUP` |
| **Output Projection & Grammar Decoding** | Vocabulary head + constrained tool calls | **Cold or Hot + Sieve** (`1bit1024 K=2048` + sparse `Q6_K`) | **Existing:** `ASI_V2_OP_SIEVE_LM_HEAD` + `asi_grammar_sparse.h` |
| **Branching Checkpoints (`ASITREE1`)** | Fixed `(S_t, P_t)` per head + `conv4` ring (`n_fa = 0`) | **Tiny constant-size snapshots** regardless of context length | **Existing:** `ASITREE1` (`k_bytes = 0, v_bytes = 0`!) |

### Proposed `ASI_V2_OP_KHL_STEP` (96-Byte `AsiGraphV2Node` Layout)
Matches `AsiGraphV2Node` (`engine/asi/asi_graph_v2.h`) with **zero ABI break**:
- `op_code = ASI_V2_OP_KHL_STEP` (next enum ID `18`)
- `flags`: `ASI_NODE_F_HOT_PIN | ASI_NODE_F_FUSED_RMSNORM` (optional `ASI_NODE_F_ADD_RESIDUAL`)
- `in_slots`: `[q_or_q1, k, v, q2_optional]` (or pre-projected `x_norm`)
- `out_slots`: `[o_gated, state_summary_3H_optional, surprise_vec_optional, -1]`
- `weight_idx`: `[gates_packed, o_norm_g, laplace_params, alpha_surp_optional]`
- `i_params`: `[state_idx, n_heads, d_mem, split_tau_mask, flags_dualq_surp, norm_type]`
- `f_params`: `[eps, beta_scale]`

> **Key storage win — `n_fa = 0`:** In `asi_state_centric.h`, eliminating full-attention KV caches sets `k_bytes = 0, v_bytes = 0` in `ASITREE1` checkpoints, leaving only fixed-size `S_t` + `P_t` + `conv4` state (for example, `49.5 KB` total at `1M` vs `1,536 KB` KV at `L=512` and `24,576 KB` KV at `L=8K`!).

### Key Engineering Requirement for `F1` / `F4` at 100B–1T: Page-Aligned Block Sparsity
Raw row-level `Top-k` (`F1` at `1M`) works cleanly in RAM (`-12.4%` active decode BW), **but scattered `4 KB` random SSD reads ruin NVMe throughput.**  
For Lila's `ASI_WAFER_ALIGN = 262144u` (`256 KiB`), cold storage knowledge MUST be **grouped into contiguous `64 KiB – 256 KiB` tiles (expert/cluster slabs)** so each `TOPK_ROUTER` hit triggers **1 sequential `O_DIRECT` wafer read** into `ring[16]` (exact match to `asi_planner.c`'s `2 MiB` slot design!).

---

## 3. Analytical Storage Roofline Projections (`10B` / `100B` / `1T`, INT4 / Q4_K)

> **HONEST LABEL:** These are **analytical I/O bandwidth ceiling calculations** assuming `0.55 B/param` effective (`Q4_K`-class + metadata), **NOT** measured 100B–1T runtime benchmarks. Actual speed will be lower due to compute, latency, OS jitter, and cache misses.

Formula: `SSD_ceiling_tok_s = NVMe_BW_GB_s / (cold_read_GB_per_tok)`.  
Assumes a **sparse-set consolidated architecture** with:
- **Hot Quartz core (RAM-pinned):** compact KHL consolidated reasoning layers + routers + embedding cache
- **Cold Wafer slabs (NVMe-resident):** `256 KiB`-aligned sparse knowledge/expert slabs, with **`0.2%–0.5%`** active cold fraction per token and **50%** hot-slab hit rate in spare RAM (Zipf token/topic reuse):

| Model Tier | Total Storage (`Q4_K`) | Dense Transformer `active/tok` | Dense Gen4 (`7 GB/s`) / Gen5 (`14 GB/s`) Ceiling | Ruby+Sparse Hot Core (RAM) | Cold Active/tok (`0.5%` / `0.2%` × `50%` miss) | Ruby+Sparse Gen4 / Gen5 I/O Ceiling |
|---|---:|---:|---:|---:|---:|---:|
| **`10B`** (edge/laptop) | `~5.5 GB` | `5.5 GB` | `1.3` / `2.5 tok/s` | `~0.8–1.2 GB` | `~12 MB` (`0.5%`) | *(fits in 8 GB RAM — compute bound!)* |
| **`100B`** (desktop CPU) | `~55 GB` | `55 GB` | `0.13` / `0.25 tok/s` | `~2.5–4.0 GB` | `~65–130 MB` | **`~54–108` / `108–215 tok/s`** |
| **`1T`** (workstation NVMe) | `~550 GB` | `550 GB` | `0.013` / `0.025 tok/s` | `~8–16 GB` | `~270–675 MB` | **`~10–26` / `21–52 tok/s`** |

*(With GPU offloading of the hot Quartz core + DirectStorage/async PCIe DMA feeding only the `~65–675 MB/tok` cold tiles, VRAM holds the entire hot core + hot slab cache while NVMe overlaps behind `LOOP_BEGIN/END` thinking steps.)*

### Prefetch Hiding Condition
To hide `O_DIRECT` latency behind CPU/GPU math, **two conditions must hold**:
1. **Cross-layer lookahead:** Layer `l`'s hidden state (or `B4` surprise vector) triggers `asi_planner` prefetch for Layer `l+1` / `l+2` slabs into `pq[16]` (`QD=16` gives up to `16` concurrent reads in flight).
2. **Compute-to-byte balance:** Running **`2–4` looped steps** (`ASI_V2_OP_LOOP_BEGIN/END`) on the hot Quartz RAM core between cold slab reads increases model reasoning depth with **zero additional NVMe traffic**!

---

## 4. Full-Stack Non-Attention / Non-FFN Transformer Elimination Audit

To avoid waiting on a single bottleneck, our auto-chaining pipeline queues **Phase 8A (`bench_p8a_probes`, `P1–P6`)** directly after Stage 1B, testing every remaining conventional Transformer subsystem side by side against our existing **`P7` chunk-WY/FP16/BF16 audit** (`results/p8a_chunk_wy_audit.csv`):

| Transformer Component | Conventional Default | Alternative Being Probed in Phase 8A / Roadmap | Storage-Native (`Lila`) Impact | Status |
|---|---|---|---|---|
| **Normalization** | `RMSNorm` (reduction sync per layer) | **`DyT` (`tanh(αx)`)** norm-free (`P1`) | Removes reduction barrier; trivial SIMD fuse | **Queued (`P1`)** |
| **Embedding & Output Head** | Untied `V×D` matrices (`48.7%` of 1M params!) | **Tied-Head `L=4`** (`P2a`), **Low-Rank `r=64`** (`P2b`), **Lila Sieve + `asi_grammar_sparse.h`** | Cuts hot RAM footprint & `lm_head` bandwidth (`EMBED_CACHE_ROWS=1024`) | **Queued (`P2a/P2b`)** |
| **Residual Pathways** | Plain `x + f(x)` | **`mHC` 2-stream** (`P3`), **Surprise-Routed `B3/B4`**, **Looped-Depth (`LOOP_BEGIN/END`)** | `B3/B4` enables lookahead slab prefetching; `LOOP` adds free RAM depth | **Queued (`P3` + `8B`)** |
| **Optimizer** | Standard `AdamW` | **Geometry-aware `geo-AdamW` (`3× LR, wd=0` on gates/poles)** (`P4`) | Better utilization of compact Quartz state | **Queued (`P4`)** |
| **Tokenizer / Input** | External BPE (`V=2048–150K`) | **Byte-Stride1** (`P5a`) & **Byte-Patch2** (`P5b`) | Eliminates huge `V×D` embedding table & `lm_head` entirely! | **Queued (`P5a/P5b`)** |
| **Training Horizon** | Short `L=128` windows | **`L=512` real-vs-shuffled** (`P6`) | Verifies genuine long-range memory use (no shortcut overfitting) | **Queued (`P6`)** |
| **Precision & Chunking** | `FP32` sequential | **`FP16`/`BF16` SPD + Exact Chunk Checkpointing** (`P7`) | **`4.3×` VRAM savings** with `0%` error; `FP16`/`BF16` `S_t, P_t` 100% SPD-stable (`max_asym=0.0`) | **DONE (`P7`)** |
| **Decoding Speculation** | 1 token / forward pass | **Multi-Token Prediction (`MTP`)** *(Future Wave — Doc 20)* | Drafts 2–4 tokens per single cold NVMe wafer fetch (`2–3×` SSD speedup!) | *Roadmap* |

---

## 5. Immediate Co-Design Checklist (Once Current Benchmarks Finish)
1. Validate whether `b1_consolidated_lean` / `b4_consolidated_surp` or `b2_native_50` (`f1@50` / `f2@50`) gives the best **active-bytes × quality × recall** Pareto point (Phase 8B).
2. Incorporate Phase 8A (`P1–P6`) winners (`DyT`, `Tied`/`LowRank` Head, `mHC`, `Byte-Patch2`, `geo-AdamW`, `L=512`) into **Doc 20 (`v0.1` Foundation Spec)**.
3. Build a small **`256 KiB`-page-aligned sparse `F1`/expert prototype** and benchmark **cold `O_DIRECT` prefetch hit rates + lookahead `B4` routing** inside Lila's `asi_planner` as the first post-10M systems sprint (never touching `ticketguy/Lila` until the 10M model winner is frozen!).
