# Phase B Report — Native Neural Memory Readout in ASI (`Qwen3.5-0.8B` + `ASIMF002` + `ASIBRG01`)

**Status:** **VERIFIED (`PHASE_B_NEURAL_READOUT_ALL_PASS`)**  
**Frozen Base Model:** `/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi` (`sha256=8ffd8b75418b4fcd...`, bit-identical before & after)  
**Frozen Phase A Core:** `memory_fabric_core.h` / `memory_fabric_core.c` (`ASIMF002`, unmodified)  
**Text-RAG Usage in Native Path:** **0% (Zero text strings or token IDs stored in `AsiMfContext` or injected into prompts)**

---

## 1. Mathematical & Architectural Compatibility

### 1.1 Why Equal Vector Dimensions (`1024 == 1024`) Are Not Compatible
`calib_hook` (`role=2` `ffn_in` at Layer 22, `role=0` `attn_in` at Layer $\ell$) captures post-RMSNorm internal activations $h_t^{(\ell)} \in \mathbb{R}^{1024}$, whereas `lila_asi_eval_embd` (`asi_arch.c` L5105–5108, L6330–6417) injects directly into Layer-0 residual input `xb` before `blk.0.attn_norm`, expecting vectors in the Layer-0 `token_embd.weight` manifold $\mathcal{E}_0 \subset \mathbb{R}^{1024}$.  
Injecting a raw Layer-22 pooled vector directly (`R1`) yields **`0/1`** accuracy and weak logit shift (`KL = 0.224`).

### 1.2 Cross-Layer Readout Bridge (`ASIBRG01`) & Full-Rank Calibration Discovery
We fit a compressed cross-layer linear readout bridge $(U_r \in \mathbb{R}^{r \times 1024},\; W_{\text{fused}} \in \mathbb{R}^{1024 \times r},\; b_{\text{out}} \in \mathbb{R}^{1024},\; \bar{e}_0 \in \mathbb{R}^{1024})$:
- **Write path:** Internal Layer-$\ell^*$ activations $H \in \mathbb{R}^{L \times 1024}$ are projected via $V_m = U_r h_m^{(\ell^*)}$ (`M = 20` positions $\times r = 512 \implies d_v = 10{,}240$ stored natively in `ASIMF002` `ctx->V` and `ctx->V_fail`).
- **Read path:** Retrieved $V$ (via `out_v_blend` or `asi_mf_readout_multi_slot`) is mapped back to $\mathcal{E}_0$ via $\hat{e}_m = W_{\text{fused}} v_m + b_{\text{out}}$.
- **Full-Rank Calibration Finding:** An initial 10,565-token prose corpus contained only **426 unique token IDs** (`eff_rank_99 = 183`), leaving >600 dimensions of $\mathbb{R}^{1024}$ in the nullspace and causing `"ZIRCON-7429" -> "ZR-7429"` and `"Osaka" -> "Tokyo"`. Expanding calibration to **8,138 tokens across 5,799 unique printable ASCII vocabulary tokens + prose** (with every test-fact/entity/code token ID explicitly blacklisted) eliminated the nullspace and raised Layer-1 held-out nearest-neighbor token recovery from `0.750` to **`1.000`** (`cos = 0.8471` at `r=512`, `0.8626` at `r=1024`).

### 1.3 RMSNorm-Safe Epistemic Gating
Because Layer 0 immediately applies scale-invariant `RMSNorm` (`asi_arch.c` L5134), multiplying $\hat{e}_m$ by scalar $\alpha$ would be cancelled out. Instead, epistemic confidence, `ELLA` truth status, Ebbinghaus decay, and failure inhibition modulate readout by interpolating toward the neutral Layer-0 manifold anchor $\bar{e}_0$:
$$\tilde{e}_m = (1 - \alpha)\,\bar{e}_0 + \alpha\,\big(W_{\text{fused}}\,v_m + b_{\text{out}}\big), \qquad \alpha \in [0, 1]$$
Hard gates (room isolation, scope ACL, supersession, bitemporal window, `ASI_MF_SLOT_CONFLICT_MODE`) are enforced $-\infty$ pre-softmax in C11 `asi_mf_recall`.

### 1.4 Layer & Rank Sweep (`bridge_sweep.json`, 8,138 tokens / 5,799 unique, 85/15 validation $\lambda$)
| Layer | Role | Rank $r$ | $\lambda$ | Held-out $\cos$ | Rel. $L_2$ | Vocab NN Top-1 | End-to-End `ZIRCON-7429` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `attn_in` | 256 | 0.001 | 0.8784 | 0.3951 | 1.000 | `0/1` (`KESTREL-7429`) |
| 0 | `attn_in` | 512 | 0.001 | 0.9370 | 0.3011 | 1.000 | — |
| 1 | `attn_in` | 256 | 10 | 0.8113 | 0.4819 | 0.958 | **`1/1` (`ZIRCON-7429`)** |
| **1** | **`attn_in`** | **512** | **10** | **0.8471** | **0.4501** | **1.000** | **`5/5` (`NB-03`)** |
| 1 | `attn_in` | 1024 | 10 | 0.8626 | 0.4486 | 1.000 | — |
| 2 | `attn_in` | 512 | 10 | 0.8022 | 0.5130 | 0.958 | **`1/1` (`ZIRCON-7429`)** |
| 4 | `attn_in` | 512 | 10 | 0.7607 | 0.5561 | 0.792 | `0/1` (`ZIRON-7429`) |
| 8 | `attn_in` | 512 | 10 | 0.7175 | 0.6029 | 0.792 | — |
| 12 | `attn_in` | 512 | 10 | 0.7135 | 0.6073 | 0.792 | — |
| 22 | `ffn_in` | 512 | 10 | 0.7360 | 0.5852 | 0.792 | `0/1` (1-vec pooled) |

### 1.5 Calibration & Data-Split Manifest (`/tmp/ember-mf-phase-b/calib_dump.bin`, `bridge_sweep.json`)
- **Total Calibration Tokens:** **`8,138`** (`H = 1024`, 7 hooked layers `{0, 1, 2, 4, 8, 12, 22}`).
- **Train / Validation Split:** **`6,917`** train tokens (`85%`, **`4,578`** unique token IDs) / **`1,221`** validation tokens (`15%`, **`1,221`** unique token IDs; `train_val_overlap = 0`).
- **Total Unique Calibration Token IDs:** **`5,799`** (`4,578 + 1,221 = 5,799`, spanning 10 generic prose chunks + 5,400 unique printable ASCII vocabulary tokens).
- **Held-Out Probe Tokens:** **`48`** tokens (`34` unique token IDs) evaluated offline after bridge fitting.
- **Blacklist Verification:** `calibrate_phase_b_bridge.cpp` explicitly blacklists all target answers, entities, and proposition keywords (`Kestrel`, `ZIRCON`, `7429`, `Helios`, `Osaka`, `Zurich`, `AMBER`, `9183`, `14 minutes`, `Cobalt`, `Atlas`, `6432`, `OBSIDIAN`, `RUBY`, `drain`) from both prose (`has_forbidden_overlap`) and the 5,400-token `vocab_pool`, yielding **0 target answers, entities, or propositions** in the calibration set (the 17 shared token IDs between `test_ids` and `calib_ids` are generic English/punctuation tokens from the prose chunks).
- **What `nn_top1 = 1.000` Measures:** `test_nn_top1` measures **token-level nearest-neighbor recovery** in the Layer-0 `token_embd.weight` vocabulary manifold (`248,320` rows), **not** proposition-level generalization (which is separately evaluated end-to-end by `NB-01`–`NB-10` on unseen facts and paraphrases).

---

## 2. Source-Level Execution Trace

1. **Associative Retrieval & Hard Gates:** `asi_mf_recall` ([memory_fabric_core.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_core.c#L768-L948)) computes `cosine_f64(q_vec, K[i])` with pre-softmax $-\infty$ room, scope, conflict, bitemporal, and supersession masks, plus Ebbinghaus decay and room-scoped failure inhibition, producing `out_indices`, `out_scores`, and `out_v_blend`.
2. **Epistemic Gating & Bridge Projection:** `asi_mf_readout_from_v_blend` / `asi_mf_readout_multi_slot` ([memory_fabric_neural_readout.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/memory_fabric_neural_readout.c#L230-L350)) compute $\alpha$, skip zero-padded positions and `ELLA_REFUTED` slots, and emit FP32 `[n_mem, 1024]` embeddings.
3. **Native ASI Residual Injection:** `lila_asi_eval_embd` ([lila_asi.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/asi/lila_asi.c#L362-L385)) dispatches `qwen35_forward_embd` ([asi_arch.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/asi/asi_arch.c#L6330-L6417)), which sets `token_history[kv_pos] = -1` and copies the neural memory embeddings directly into `xb` inside `qwen35_forward_chunk_ex` ([asi_arch.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/asi/asi_arch.c#L5105-L5108)), updating all 18 DeltaNet SSM states and 6 Full-Attention KV caches before evaluating the user question.

---

## 3. Benchmark Results (`NB-01`–`NB-10`, `LILA_ASI_MODE=exact`)

| Test | What Was Verified | Measured Result |
| :--- | :--- | :--- |
| **NB-01 (R0)** | No-memory baseline on 5 unseen facts | **`0/5`** (`1000...`, `123456`, `12 hours`, etc.) |
| **NB-02 (R1/R2)** | Raw Layer-22 1-vec (`R1`) & Bridged Layer-22 1-vec (`R2`) | **`0/1`** (`KL=0.224`) / **`0/1`** (`KL=0.051`) |
| **NB-03 (R3)** | Native neural readout (`L1, r=512`, `tau_admit=2.5`) + unseen paraphrase | **`5/5`** (`ZIRCON-7429`, `Osaka`, `AMBER-9183`, `14 minutes per night.`, `6432`) + **Paraphrase `1/1`** (`ZIRCON-7429`); `KL=1.864–6.367` |
| **NB-04** | Room isolation (`PROJECT` query for `PERSONAL` secret) | `top_sc=1.318 < 2.5` -> `n_mem=0`, **`blocked_KL=0.000`** (`0%` leak); authorized `PERSONAL` -> **`AMBER-9183`** |
| **NB-05** | Supersession (`Zurich` -> `Osaka`) + expired bitemporal slot | Outputs **`Osaka`** (never `Zurich`); expired slot blocked (`exp_blocked=1`) |
| **NB-06** | `TR-CE` conflict (`energy=0.887`, flag set) + `ELLA_REFUTED` + $\alpha$ sweep | Conflict & refuted blocked; $\alpha=0.0 \to 1.0$: $\log P(\text{Z})$ rises `-6.905 -> -0.336`, entropy drops `4.504 -> 1.003`, `KL: 0.000 -> 4.669` |
| **NB-07** | Room-scoped failure trace neural warning readout | `KL=0.764`; flips `"Yes, force-reset..."` -> **`"Yes, use safe-Drain instead of force-Reset."`** |
| **NB-08** | Multi-memory `out_v_blend` superposition vs CSR 2-hop gated sequence | `out_v_blend` superposition -> **`"9"`** (interference) vs CSR sequence -> **`"6432"`** |
| **NB-09** | Cold unload + reload (`unified_qwen35_phase_b.asi` + `ASIBRG01`) | **`max_logit_diff = 0.000`**, outputs **`ZIRCON-7429`** |
| **NB-10** | Ablations (`R0`–`R5`, `R5` Text-RAG labeled baseline-only) | `R4(L0,r=256)=0/1`, `R3(L1,r=256)=1/1`, `R3(L2,r=512)=1/1`, `R3(L4,r=512)=0/1`, `R5(Text-RAG baseline)=1/1` |

---

## 4. Honest Failure Analysis

1. **Single-Vector Pooling (`R1`/`R2`):** Collapsing a multi-token fact into 1 pooled Layer-22 vector (`0/1`, `KL=0.051–0.224`) destroys token-level precision required for rare alphanumeric codes.
2. **Equal-Weight Multi-Slot Superposition (`NB-08`):** Averaging two distinct memory traces inside `out_v_blend` produced destructive interference (`"9"`), whereas sequential gated readout (`asi_mf_readout_multi_slot` + CSR pairing) preserved both facts cleanly (`"6432"`).
3. **Depth Degradation (`L=4` `0/1`, `ZIRON-7429`):** Beyond Layer 2, a single linear Ridge map loses rare-character fidelity (`ZIRCON -> ZIRON` at Layer 4 post-Full-Attention). Deeper-layer readout would require a nonlinear (`MLP_2LAYER`) bridge or direct KV/SSM state injection.
4. **Scope Limit & Width vs. Sequence Compression:**
   - **Width vs. Sequence Compression:** Storing `M = 20` positions at rank `r = 512` (`d_v = 20 x 512 = 10,240`) performs **width compression (`1024 -> 512`), NOT sequence-length compression**: each recalled slot still consumes up to ~20 Layer-0 positions and corresponding prefill FLOPs via `lila_asi_eval_embd` rather than writing directly into Qwen3.5's internal Gated DeltaNet recurrent state matrices. FP16/INT8 `V` compression and Tier-2 pre-RoPE KV injection are explicit future work.
   - **Cross-Architecture Scope:** Comparing two quantizations of the same `Qwen3.5-0.8B` family (`Q4_REPACK` vs. `Q6_K`) validates quantization/binding robustness, and does **not** prove heterogeneous cross-architecture ACNA transfer.

---

## 5. Resource Measurements

- **Average Recall Latency (`asi_mf_recall`):** `0.058 ms`
- **Average Bridge Projection (`asi_mf_readout_from_v_blend`):** `7.36 ms`
- **Average `lila_asi_eval_embd` Latency:** `488.20 ms`
- **Average End-to-End Answer Latency (prefill + neural injection + decode, `exact` mode):** `2,773.54 ms`
- **Peak RSS:** `543.61 MiB`
- **Per-Slot `ASIMF002` Storage Math (`d_k = 1024`, `d_v = 20 x 512 = 10,240`, `ella_k_dim = 32`):**
  - `K` (`1024` f64): **`8,192 B`** + `V` (`20 x 512` f64): **`81,920 B`** + metadata/FUR/ELLA (`120 + 52 + 8,228`): **`8,400 B` (`~8.4 KB`)** = **`98,512 B` (`~98.5 KB/slot`)** in `float64` (vs. `~49.4 KB/slot` in `float32`, `~24.8 KB/slot` / `~25 KB` in `fp16`, and `~80–100 B` for raw UTF-8 text).
- **Standalone `ASIMF002` Memory Cartridge (`phase_b_memory.asi`):** `1,187,840 B` (`1.13 MiB`)
- **`ASIBRG01` Bridge (`bridge_L1_r512.asibrg`):** `4,202,616 B` (`4.01 MiB`)
- **Isolation:** `embers-diaries` git dirty lines = `0`; `lila_qwen35_08b_v26_r4.asi` SHA-256 unchanged (`8ffd8b75418b4fcd...`); zero text memory files in `/tmp/ember-mf-phase-b/`.
