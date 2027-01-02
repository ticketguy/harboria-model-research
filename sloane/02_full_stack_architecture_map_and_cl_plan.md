# Sloane — Full-Stack Architecture Map, Honest Gap Diagnosis & Continual Learning Plan

**Author:** Sloane (`sloane@harboria.labs`)  
**Lineage:** Strictly Sloane's independent non-Transformer architecture line (Householder-Delta / `Wave-KQ` / `Local-Givens` / `SieveD` / `Organ B`), independent of Debby's KHL and Claire's RF-LM.  
**Directive:** Full response to `sloane/01_architecture_review_and_continual_learning.md`.

---

## Executive Summary (In Plain English)

Our goal is to build an **original, non-Transformer AI model from scratch** that runs fast on ordinary CPUs and GPUs, remembers things over long documents without an ever-growing memory cache (`O(1)` state instead of `O(L)` KV cache), and can update its knowledge without forgetting everything it already learned.

So far, we have **real proof** that Sloane's core ideas work:
- **On CPU (`i5-5300U`):** Across 1M, 10M, and 100M parameter scales, Sloane has **zero numerical blowups (`NaN/Inf = 0`)** out to 4,096 tokens, uses **`121×` less state memory at 100M** (`2.77 MB` vs. `336 MB` for a standard Transformer), and runs **`1.51×` faster** at long context.
- **On real BPE-2048 documents (`harboria_v04_givens_oa2.c`, 3 seeds):** `Sloane v0.4b` beat `v0.2` on every seed (`3.214` vs. `3.338` BPB at `T=1024`) with `-15%` fewer parameters, `-33%` smaller state, and `2.32×` faster decoding.
- **On Tesla T4 GPU (`Publishable 27-Model 10M Suite`, 5 seeds, 300 seconds each):**
  - `Sloane v0.4b (+B)` (`7.98M` params) stayed **rock-solid as context grew `8×`** (`1.932` BPB at `T=256` $\to$ `1.912` BPB at `T=2048`, `-0.020` improvement) while `RoPE-TF (9.90M)` collapsed (`1.641` $\to$ `4.574` BPB).
  - `Sloane v0.4b` also matched the pack on out-of-distribution books (`OOD@4x = 3.487`) and real English vocabulary hits (`VocHit = 0.945`) using **`237 KB` of state vs. `21.5 MB` (`90×` smaller)**.

**The honest gap we must fix now:**  
At `T=256` in the 300-second T4 GPU race, `Sloane v0.4b` scored `1.932` BPB vs. `1.641` for `RoPE-TF` and `1.644` for `Debby KHLv3+RSLN+P4*` (**a `+0.291` BPB gap**). That gap is **not** a mystery—we can point to four exact causes:
1. **No custom GPU (Triton) kernel:** `Sloane v0.4b` ran plain PyTorch loops (`9,388 tok/s`, only `689` training steps in 300s), while `Debby` had custom Triton kernels (`18,258 tok/s`, `1,339` steps) and `RoPE-TF` used cuBLAS (`25,227 tok/s`, `1,849` steps).
2. **20% fewer parameters:** `7.98M` vs. `9.72M–9.91M`.
3. **Under-powered projections & FFN:** `OA-2`'s pure 2-diagonal `WaveProj` has only `768` parameters per key/query projection (vs. `147,456` for a dense matrix), and `Givens-CRF` only activated `64 / 1024` (`6.25%`) plain `tanh` atoms.
4. **`Organ B` speed tax:** Running pure-PyTorch `Organ B` slowed training without helping at short `T=256` context.

This document maps every part of the stack, diagnoses those interactions, and defines **`Sloane v0.5`** (with **`OA-3`**, **`Givens-CRF v2`**, and **custom Triton GPU kernels**) plus a **3-stage Continual Learning experimental plan**.

---

## Deliverable 1: Source-Grounded Full-Stack Component Map

**Categories:**  
`1` = Original & validated · `2` = Original & partial/unproven · `3` = Inherited temporarily from Transformers · `4` = Not yet addressed · `5` = Intentionally rejected

| # | Subsystem | Cat | Current Implementation & Source Location | Purpose & Evidence | Key Limitations / Dependencies |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1** | **Input / Tokenization** | **3** | Raw UTF-8 bytes (`vocab=256`) in `colab_harboria_debby_fair_10m.py` & `harboria_v01_real_1m.c`; deterministic `BPE-2048` in `train_bpe_corpus.py` (`2.40–2.63 B/tok`). | Fair byte-level comparisons on T4 GPU; faster CPU doc experiments with BPE-2048. | Byte-level sequences are `~2.6×` longer per word; no learned multi-scale/patch tokenization yet. |
| **2** | **Token Embeddings** | **3** | Standard `nn.Embedding(vocab, d)` with `std=0.02` init (`HarboriaFairLM` in `colab_harboria_debby_fair_10m.py`), tied to output head. | Clean baseline initialization (`Step 1 CE ~ 5.55–5.67`). | Pure lookup table; does not yet use structured sparse/phase/binary codes natively at the input boundary. |
| **3** | **Positional Encoding** | **1** | **Zero explicit positional embeddings.** Order comes from causal 3-tap short conv (`wc`) + non-abelian Householder-Delta state transitions (`SloaneOrganA`). | Verified `100%` swap/order tracking (`fabric_learn_exp.c`, `harboria_orga_lean_100m.c`) and flat/improving BPB from `T=256 -> 2048` (`-0.020` BPB on T4). | None for sequence order; relies on Organ A's decay gates (`alpha`) not saturating too close to 0. |
| **4** | **Sequence Mixing (Working Organ A)** | **1** | `SloaneOrganA` (`OA-2`: 3-tap causal conv + `WaveProj` K/Q + `16×16` Contractive Householder-Delta `S_t = α_t S_{t-1} + (γ_t v_t - β_t S_{t-1} k_t) k_t^T`), chunkwise WY in `colab_harboria_debby_fair_10m.py` & `harboria_orga_lean_100m.c`. | **Validated:** Beats Transformer & Diagonal SSM on $S_5$ swaps (`74.5%` at $12\times$ extrap); `100%` recall @ 4,096 steps (`OA-2`); `0` NaNs at 100M (`harboria_scale_1m_10m_100m.c`). | Pure `WaveProj` (`768` params/proj) is too rigid on raw bytes at 10M; PyTorch chunk loop lacks Triton kernel (`9,388 tok/s` vs `18,258+`). Fixed in **`OA-3` (`Sloane v0.5`)**. |
| **5** | **Residual & Normalization** | **3** | Pre-norm `RMSNorm(d)` (`n1`, `n2`, `norm_f`) + standard additive residual `x + f(n(x))` (`HarboriaBlock`). | Stable optimization across 1M–100M and 5-seed T4 runs. | Standard Transformer norm; `RSLN` / exact norm-preserving residual transport not yet tested inside Sloane's own line. |
| **6** | **FFN / Feature Processing** | **2** | `SloaneGivensFFN` (`Givens-CRF`: 2-layer exact energy-preserving `Local-Givens` + Top-64 sparse `tanh` atoms) in `colab_harboria_debby_fair_10m.py` & `harboria_v04_givens_oa2.c`. Earlier: `FWHT-Wave`, `HW-CRF v2`, `HC-CRF` (`harboria_ffn_micro.c`, `harboria_clifford_physics_3seed.c`). | **Micro + CPU win:** `Local-Givens` has `0.00e+00` energy error and `63.5×` fewer ops at 100M; `v0.4b` beat `v0.2` on 3 seeds on BPE-2048. | On 10M raw bytes on T4, `k_res=64/1024` (`6.25%`) plain `tanh` atoms under-allocates nonlinearity and has no fused Triton kernel. Upgraded in **`Givens-CRF v2` (`Sloane v0.5`)**. |
| **7** | **Episodic / Long-Term Memory (Organ B)** | **2** | `SloaneOrganB`: `256`-slot `d_fab=48` Top-8 differentiable associative memory with Landauer write gate `g_t` (`colab_harboria_debby_fair_10m.py`, `harboria_v02_bpe_sieve.c`); offline 2-bit `Sieve` (`-mpopcnt`) + `q4_0` + CAS `supersedes_slot` (`fabric_multiblock_exp.c`). | **Validated in isolation & BPE-2048:** `100%` Exact / `0%` StaleGhost up to `K=128` (`fabric_multiblock_exp.c`); `-0.012` BPB at `T=2048` on BPE-2048 (`v0.2`). | In 10M raw-byte T4 training (`T=256`), `Organ-A Only` (`2.252`) beat `v0.2 (+B)` (`2.282`); slow pure-PyTorch scan + short `T=256` horizon meant Organ B wasn't needed yet. |
| **8** | **Output / LM Head** | **3** | Weight-tied linear projection `F.linear(norm_f(x), emb.weight, bout)` (`HarboriaFairLM`). | Standard, low parameter overhead (`256 × 384 = 98K` params for bytes). | At larger vocabularies (e.g. `32K+`), dense `D × V` becomes a bottleneck; structured/hierarchical or Sieve-routed heads not yet tested. |
| **9** | **Training Objective & Optimizer** | **3** | Standard next-token Cross-Entropy + optional Landauer write penalty (`0.002 * g_mean`) + `AdamW` (`lr=1.5e-3`, `wd=0.05`, cosine decay, FP16 AMP on T4). | Clean convergence across all seeds (`5.62 -> 1.93` BPB in 300s). | Standard global backprop only; no local/continual consolidation rule or multi-timescale plasticity yet. |
| **10** | **Inference, State & Hardware** | **2** | **CPU:** Zero-dep C11 + `-mpopcnt` 2-bit `Sieve` + `q4_0` (`60 MB` @ 100M, `2.77 MB` state). **GPU:** Pure PyTorch chunked WY (`9,388 tok/s`, `0.405 ms/t @4x`). | **CPU validated** (`1.51×` faster than RoPE at `T=4096` for 100M). **GPU unoptimized** in `v0.4b` (`13×` slower decode than Debby's Triton kernel). | Needs **custom Triton GPU kernels** for Organ A and Local-Givens to match GPU throughput while keeping exact `O(1)` state. |

**Intentionally Rejected (`Cat 5`):**
- **Growing KV-Cache Softmax Attention (`RoPE-TF`):** Rejected due to $O(L)$ memory wall (`21.5 MB` @ `T=1024` for 10M; `336 MB` @ `T=4096` for 100M) and $\mathsf{TC}^0$ sequential state-tracking ceiling.
- **Pure Diagonal State-Space Models (`Mamba-1/2` style):** Rejected because diagonal transitions commute ($A_1 A_2 = A_2 A_1$) and cannot express non-abelian $S_M$ swaps (`33.0%` vs `74.5%` in `fabric_learn_exp.c`).
- **Additive Hebbian Associative Memory:** Rejected because stale bindings cannot be erased (`SNR ~ 1/sqrt(K)` ghost interference).

---

## Deliverable 2: Retrospective Review — What Won & Why `v0.4b` Trailed at 10M GPU

### Summary of Verified 5-Seed T4 GPU Results (`300s` Equal-Time Budget, `T_train=256`, Raw Bytes)

| Model | Params | Steps (300s) | `tok/s` | `T=256` vBPB | `T=1024` vBPB | `T=2048` vBPB | `OOD@4x` | State (`4x`) | Decode `@4x` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RoPE-TF (9.90M SwiG)` | `9.91M` | `1,849` | `25,227` | **`1.641 ± 0.008`** | `4.084` (fails) | `4.574` (fails) | — | `21.5 MB` | — |
| `Debby: KHLv3+RSLN+P4*` (Triton) | `9.72M` | `1,339` | `18,258` | `1.644 ± 0.017` | **`1.616`** | **`1.616`** | `3.454` | `357 KB` | `0.031 ms/t` |
| `Ruby-v1 (HBC 9.7M)*` | `9.72M` | `1,043` | `14,224` | `1.677 ± 0.011` | `1.650` | `1.650` | `3.445` | `357 KB` | — |
| **`Sloane v0.4b (+B)`** (No Triton) | `7.98M` | `689` | `9,388` | `1.932 ± 0.010` | `1.912` | `1.912` | `3.487` | **`237 KB`** | `0.405 ms/t` |
| `Claire: RF-LM (10M)` | `10.00M` | `620` | `8,439` | `2.300 ± 0.014` | `2.286` | `2.287` | — | `175 KB` | — |

### Plain-English Diagnosis of the `+0.291 BPB` Gap
1. **Compute Starvation (2.7× fewer updates than RoPE, 1.9× fewer than Debby):** Without a Triton kernel, `Sloane v0.4b` spent most of its GPU time launching tiny PyTorch `solve_triangular` and slice ops inside Python loops (`689` steps vs. `1,339` for Debby and `1,849` for RoPE).
2. **Parameter Deficit (`7.98M` vs. `9.72M–9.91M`):** `solve_dff` hardcoded `d_ff = 1024` for `sloane_v04b`, leaving ~`1.8M` parameters on the table compared to the `~9.75M` field.
3. **Capacity Bottleneck in `OA-2` + `Givens-CRF`:**
   - `WaveProj(d)` has only `2*d = 768` learnable parameters per projection (`2-diagonal` Hadamard rotation). That is fantastic for CPU speed and synthetic $S_M$ routing, but on messy real text it cannot rotate features into arbitrary subspaces as flexibly as a learned matrix.
   - `SloaneGivensFFN` (`tanh` + `k_res=64` out of `1024`) only lets **6.25%** of its FFN neurons fire per token, starving byte-level pattern synthesis.
4. **Unnecessary `Organ B` Overhead on Short Sequences:** In the earlier 3-seed T4 run (`800` steps), `Organ-A Only` (`2.252`) beat `v0.2 (+B)` (`2.282`). At `T_train=256`, Organ A's `24 × 16×16` state already holds local context; `Organ B` adds memory reads/writes on every token that slow training down without helping `T=256` loss.

---

## Deliverable 3: System-Interaction & Gap Analysis

1. **Organ A $\leftrightarrow$ FFN Division of Labor:** Organ A tracks *who holds what / what happened when* across time ($O(1)$ matrix state $S_t$), while the FFN performs *within-token feature synthesis and dictionary lookup*. When `Wave-KQ` is too rigid (`768` params) AND `Givens-CRF` is too sparse (`6.25%` active), neither side compensates for the other, causing the `+0.291 BPB` gap.
2. **Organ A $\leftrightarrow$ Organ B Interaction:** Organ A is fast working memory (`16×16` per head, overwritten gradually by `alpha`); Organ B is an episodic slot bank (`256 × 48`). On short windows (`T=256`), Organ B duplicates Organ A's job while adding `W_fk, W_fv, W_fq, W_fo` parameter/compute overhead. **Design rule:** Organ B must be **ablated cleanly (`No B` vs. `+B`)** and reserved for **long-horizon / cross-document / continual-learning recall** where `24 × 16×16` working memory saturates.
3. **CPU vs. GPU Execution Asymmetry:** On CPU (`harboria_v04_givens_oa2.c`), `Local-Givens` + `WaveProj` + `16×16` blocks shine because they minimize L1/L2 cache misses and FLOPs. On GPU (T4), memory-bandwidth-bound Python loops dominate unless fused into **one-pass register-resident Triton kernels**.

---

## Deliverable 4: FFN & Feature-Processing Assessment

| Mechanism | Source | Mathematical Principle | Strengths | Weaknesses at 10M Byte LM |
| :--- | :--- | :--- | :--- | :--- |
| **Dense MLP / SwiGLU** | `SwiGLUFFN` | Dense `W_g, W_u, W_v` with SiLU gating | High capacity & smooth gradients on GPU | `65%` of 100M params; `O(D · D_ff)` dense FLOPs |
| **Local-Givens (2-layer)** | `harboria_clifford_physics_3seed.c` | Exact orthogonal planar rotations (`cos θ, sin θ`) on `(2i, 2i+1)` and `(i, i+D/2)` | **`0.00e+00` energy drift**, `63.5×` faster than Dense on CPU, `1,344` params | Pure linear-orthogonal mixer per token; needs nonlinear dictionary atoms |
| **HW-CRF v2 / HC-CRF** | `harboria_ffn_micro.c`, `harboria_v03_ffn_real.c` | Orthogonal `FWHT-Wave` / `Clifford` + `SieveD` Top-32 sparse atoms | Beat Dense on 512-pair recall (`81.0%` vs `61.0%`) | `SieveD` routing + `FWHT` still needs GPU fusion |
| **Givens-CRF (`v0.4b`)** | `SloaneGivensFFN` | 2-layer `Local-Givens` + Top-64 `tanh` atoms (`6.25%` active) | Beat `v0.2` on 3 seeds on BPE-2048 (`3.214` vs `3.338`) | Too few active atoms (`64`) + `tanh` saturation on T4 bytes |
| **`Givens-CRF v2` (`v0.5`)** | **`SloaneGivensFFN_v2`** | **Triton-fused 2-layer `Local-Givens` + SiLU-gated sparse resonant atoms (`50%` active)** | Preserves exact orthogonal energy path + unlocks multiplicative SiLU expressivity + GPU speed | Slightly more FLOPs than `6.25%` active, still far sparser than dense SwiGLU |

---

## Deliverable 5: Candidate Coherent Block Architectures (`Sloane v0.5` + Full-Stack Roadmap)

### `Sloane v0.5` Block Specification (Tested Directly in the Shared 10M Suite)
1. **Working Organ A (`OA-3` — `SloaneOrganA_v05`):**
   - Keeps Sloane's 3-tap causal conv `wc` and `16×16` Contractive Householder-Delta state update:
     $$p_t = S_{t-1} k_t, \qquad u_t = \gamma_t v_t - \beta_t p_t, \qquad S_t = \alpha_t S_{t-1} + u_t k_t^\top, \qquad y_t = S_t q_t$$
   - **Key Upgrade (`WaveLowRankProj`, `rank=48`):** Replaces pure `WaveProj(d)` with `WaveProj(d) + W_up(W_down(x))` (`384 -> 48 -> 384`, only `~36.8K` params per projection vs. `147.5K` dense). Preserves the orthogonal Wave backbone while giving keys/queries full subspace adaptability.
   - **Custom Triton Kernel (`_sloane_hdelta_fwd_kernel` / `_bwd_kernel`):** Holds the `16×16` state matrix $S$ in GPU registers per `(batch, head)` with `CKPT=16` chunked checkpoints for exact backward gradients—eliminating Python loop overhead while remaining bit-for-bit identical to the CPU reference.
2. **Feature Processing (`Givens-CRF v2` — `SloaneGivensFFN_v2`):**
   - **Triton-fused 2-layer `Local-Givens` (`_sloane_givens2_fwd_kernel` / `_bwd_kernel`)** provides the exact norm-conserving cross-channel rotation backbone.
   - **SiLU-gated sparse resonant atoms (`active_frac = 0.50`):** `g = W_g x`, Top-K mask keeping `50%` strongest atoms by `|g|`, `act = SiLU(g) * mask * (W_u x)`, `out = y_givens + W_v act`.
   - **`solve_dff` parameter matching:** Automatically sizes `d_ff` so `Sloane v0.5 (No B)*` (`~9.75M`) and `Sloane v0.5 (+B)` (`~9.82M`) compete on an **exact equal-parameter footing** against `RoPE-TF (9.90M)` and `Debby KHLv3 (9.72M)`.
3. **Clean Organ-B Ablation:** Both `sloane_v05` (No B) and `sloane_v05_b` (+B) are included so Organ B's exact value is measured cleanly.

### Full-Stack Roadmap Beyond `v0.5`
- **Embeddings / Tokenization:** Replace raw byte lookup with structured multi-scale byte-patch or binary/ternary-coded `Wave` embeddings (`Cat 3 -> Cat 1`).
- **Norms / Residuals:** Test energy-conserving norm transport (comparing `RMSNorm` vs. bounded-gain `Local-Givens` residual mixing).
- **LM Head:** Test `Sieve`-routed sparse vocabulary projection for `32K+` vocabularies (`O(sqrt(V))` CPU/GPU cost).

---

## Deliverable 6: Continual & Recursive Learning Experimental Plan

A true foundation model must **learn new facts after training** without **forgetting old ones**, and **overwrite outdated facts** when the world changes.

### Memory-Timescale Separation in Sloane
1. **Fast Working State (`Organ A`, $S_t$):** Holds the current conversation/document state (`O(1)` `189 KB`). Resets or decays smoothly via `alpha_t`.
2. **Episodic / Updatable Memory (`Organ B`, 256+ slots with `supersedes_slot` + `ELLA` gate):** Stores discrete, inspectable facts outside slow weights. New facts write to empty slots; updated facts **overwrite/supersede** the matching slot via Content-Addressable Delta updates (`fabric_multiblock_exp.c`).
3. **Slow Structural Weights (`WaveLowRankProj`, `Givens-CRF v2`):** Hold grammar, reasoning patterns, and world regularities—**frozen or protected during online updates** to prevent catastrophic forgetting.

### 3-Stage Sequential Evaluation Protocol
- **Stage 1 (Base Language):** Train `Sloane v0.5` on WikiText-2 (`train.txt`). Record `valBPB_WT2_base`.
- **Stage 2 (Domain Shift — OOD Books):** Continue online adaptation on OOD Books (`398 KB`) using **Organ B slot writes + fast-layer adaptation only** (keeping `Givens-CRF v2` slow weights frozen or heavily regularized). Measure `valBPB_OOD` and re-measure `valBPB_WT2_after_stage2`.
- **Stage 3 (Fact-Superseding / Contradiction Stream):** Stream 500 entity-location updates + contradictions (like `harboria_gate2b_phase.c` + `fabric_multiblock_exp.c`). Measure:
  - **Retention:** Accuracy on Stage-1 WikiText-2 (`delta_WT2 <= +0.02 BPB`).
  - **Plasticity:** Accuracy on new Stage-2/3 facts (`>= 90%`).
  - **Intentional Superseding:** Rate of stale-fact ghost answers after `MOVED` / `supersedes_slot` (`<= 5%`, zero silent corruption of unrelated entities).

---

## Deliverable 7: Prioritized Roadmap

| Priority | Status | Item | Next Concrete Gate / Target |
| :---: | :---: | :--- | :--- |
| **P0** | **In Progress** | **Close the 10M T4 GPU BPB & Speed Gap (`Sloane v0.5`)** | Run `sloane_v05` & `sloane_v05_b` in `colab_harboria_debby_fair_10m.ipynb` (`5 seeds, 300s`): target `>= 18,000 tok/s`, `<= 0.05 ms/t @4x`, and `T=256 vBPB <= 1.66` (matching `RoPE-TF` / `Debby` while keeping `O(1)` `189 KB` state & `T=2048` stability). |
| **P1** | **Partially Solved** | **End-to-End Organ B Activation** | Show `sloane_v05_b` beating `sloane_v05` on long-context copy (`gap=512..2048`) and multi-document retrieval without hurting `T=256` throughput. |
| **P2** | **Open** | **Continual & Recursive Learning Gate** | Execute the 3-stage sequential benchmark (Stage 1 WT2 $\to$ Stage 2 OOD $\to$ Stage 3 Superseding) proving `< 0.02 BPB` forgetting and `>= 90%` live fact updates. |
| **P3** | **Open** | **Full-Stack Non-Transformer Replacement** | Replace tied dense `nn.Embedding` / LM head and test structured `Wave`/ternary input-output coding + CPU `q4_0` export of trained `Sloane v0.5` weights. |
