# KHL-v3 Architectural Gap & Weakness Analysis

**Author:** Debby · **Date:** 2026-12-29 · **Workstream:** 2 (Architectural Diagnostics)  
**Scope:** Complete end-to-end audit of `KHL-v3` (`H P H^T` Kalman–Householder–Laplace + borrowed Transformer block components) against modern `RoPE-Transformer` across memory, feature learning, scaling, optimization, and systems cost.  
**Discipline:** This document intentionally takes an **adversarial engineering posture** toward `KHL-v3`. We do not assume `KHL-v3` outperforms a Transformer across the full model. Every suspected weakness is anchored to exact code lines, existing Phase 1–7B measurements, explicit gaps in our evidence, and concrete measurement protocols. Frozen baselines (`Phase 7A / 10M` and Sloane's separate line) are untouched.

---

## 1. Plain-English Executive Takeaway

So far, `KHL-v3` has replaced **only one of the seven major parts** inside a modern Transformer—the **attention (sequence-mixing) layer**. The other six parts (`BPE` tokenization, embeddings/output head, `RMSNorm`, pre-norm residual highways, the `SwiGLU` feed-forward network, and `AdamW` optimization) are still borrowed straight from a standard Transformer.

Our Phase 1–7B evidence proves that `KHL-v3`'s sequence mixer has genuine, rare strengths: constant `O(1)` memory (`17 KB` vs. `8,192 KB` at `8K`), constant `O(1)` decode speed (`482×` smaller and `13×` faster than RoPE at `8K`), non-abelian $S_5$ permutation tracking, and strong short-run 1M-book perplexity (`135.61` vs. `150.69` RoPE). **However, auditing the full architecture reveals nine concrete weaknesses and incomplete mechanisms where a modern Transformer currently has an edge or where `KHL-v3` is wasting capacity, parameters, or compute:**

1. **The `W_bind` Parameter Tax steals `19%` of the FFN at 10M:** At matched `10M` parameters, `KHL-v3`'s extra context-binding matrix (`W_bind`, $D \times D$) plus 4 gate projections force `D_ff` down from `704` (RoPE) to `570` (`-19%` FFN capacity).
2. **Short-context FLOP and parallelism penalty:** On sequences shorter than `T* = 196` tokens (1M), `448` tokens (10M), or `664` tokens (100M), `RoPE` uses fewer FLOPs than `KHL-v3`. Worse, on GPUs, `KHL-v3`'s nonlinear $P_t$-coupled recurrence currently has **no exact parallel chunkwise matmul solver** (unlike FlashAttention or Gated DeltaNet's WY chunks) and caches **`5` full $H \times d \times d$ matrices per timestep** during backprop.
3. **Linear readout with no sharp selection, no output gate, and no head normalization:** `o = S_curr q` is strictly linear, un-gated, and un-normalized before `Wo`—so crowded memory readouts arrive mixed with associative noise (`W_Intf = 0.791` at `N=64`) and depend entirely on the borrowed `SwiGLU` FFN to denoise them.
4. **Asymmetric whitening:** Kalman precision $P_t$ decorrelates keys on the right side of $S_t$ (`C2` similar keys: only `-3.9 pp`), but provides **zero decorrelation on the value/output side** (`C3b` shared values: `-13.7 pp`, degrading `3.5×` harder) and is vulnerable to identical local prefixes (`C3a`: `-16.0 pp`) because `W_bind` uses a single global EMA scalar `rho_c` plus a cross-head cyclic shift.
5. **Untapped long-context prose gain:** At `L_train = 128`, `KHL-v3` avoided RoPE's `+31.4` PPL collapse on `4×` book windows (`Δ(4-1) = +0.00`), but also showed **zero improvement** from tokens `129–512` ago—consistent with uniform `b_g3 = 3.0` having a `~14`-token initial half-life.
6. **Depth does not scale associative capacity:** Doubling layers (`L=2 → 4`, `2×` state) gave **zero gain** (`55.3%` vs. `55.4%` at `N=64`) in our Phase 7B single-seed screen, whereas widening $H d^2$ gave `+20` to `+36 pp`—indicating that stacked KHL layers currently lack cross-layer memory partitioning or routing.

---

## 2. Full Component Map & "Keep / Replace / Redesign" Matrix

### 2.1 Parameter, FLOP, and Memory Anatomy Across Scales
Computed directly from [`p5_engine.c`](experiments/phase5_capacity/src/p5_engine.c) (`khl_v3_seq_fwd`, lines `860–990`; block assembly, lines `3547–3605`) and [`phase8_0_time_10m_*.log`](results/phase8_0_time_10m_khl3.log):

| Scale Config (`D, H, d, L, D_ff`) | `RoPE` Seq Params / Layer | `KHL-v3` Seq Params / Layer | `KHL` Overhead (`W_bind` + Gates) | `SwiGLU` FFN Share of `KHL` Block | `KHL` Recurrence Share of Block FLOPs | FLOP Crossover $T^*$ (`RoPE` cheaper for $T < T^*$) | FP32 State / Layer (`KHL` fixed vs. `RoPE`/tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **126K** (`64, 4, 16, 2, 128`) | `16,384` | `21,621` | `+32.0%` | `53.2%` | `24.4%` | `156 tok` | `8.50 KB` vs `0.50 KB/t` (parity `17t`) |
| **1M** (`128, 8, 16, 6, 352`) | `65,536` | `86,249` | `+31.6%` | `61.0%` | `11.8%` | `196 tok` | `17.00 KB` vs `1.00 KB/t` (parity `17t`) |
| **10M** (`384, 12, 32, 6, 1024`) | `589,824` | `756,349` | `+28.2%` | **`60.9%`** | `8.4%` | **`448 tok`** | `99.00 KB` vs `3.00 KB/t` (parity `33t`) |
| **100M** (`768, 24, 32, 12, 2048`) | `2,359,296` | `3,024,121` | `+28.2%` | **`60.9%`** | `4.4%` | **`664 tok`** | `198.00 KB` vs `6.00 KB/t` (parity `33t`) |

*Exact 10M matched-parameter CPU audit ([`phase8_0_time_10m_khl3.log`](results/phase8_0_time_10m_khl3.log) vs. [`phase8_0_time_10m_rope.log`](results/phase8_0_time_10m_rope.log), `D=320, H=20, d=16, L=8`): `RoPE-Transformer` (`10.002M`) gets **`D_ff = 704`** and trains at **`417 tok/s`**, whereas `KHL-v3` (`10.001M`) is squeezed to **`D_ff = 570` (`-19.0%`)** and trains at **`362 tok/s` (`-13.2%`)**.*

### 2.2 Architectural Decision Matrix (Keep vs. Redesign vs. Replace)

| Component | Current `KHL-v3` Implementation | Verdict | Rationale |
| :--- | :--- | :---: | :--- |
| **Associative Matrix Core ($S_t, P_t, H_t$)** | Exact $O(d^2)$ Kalman-RLS + $H_t P_{\text{mid}} H_t^\top$ (`p5_engine.c:943–978`) | **KEEP + REDESIGN** | Core proven strength (`-18.9` PPL over H-Delta, `100%` 8K overwrites, $S_5$ tracking); needs `b_g4` init validation (Phase 7C), output gating/norm, and chunkwise approximation study. |
| **Context Binding (`W_bind` + `rho_c` + cyclic shift)** | Full $D \times D$ `W_bind`, 1 global `rho_c`, cross-head `(i+1)%D` (`p5_engine.c:664–696, 877–887`) | **REDESIGN** | Costs `25%` of sequence-mixer params (`-19%` FFN width at 10M), bleeds across head boundaries, and causes `-16.0 pp` sensitivity to shared local prefixes (`C3a`). |
| **1D Complex Laplace Bank** | Non-selective LTI poles `a_re, a_im`, static scalar `lap_mix` (`p5_engine.c:907–921, 984–987`) | **REDESIGN** | Adds cheap local smoothing, but is completely time-invariant and un-gated—cannot suppress distractor bursts or adapt to topic boundaries. |
| **Output Projection & Readout Path** | Raw linear `o_khl = S_curr q`, additive `o_tot`, dense `Wo` (`p5_engine.c:975–989`) | **REDESIGN** | Missing per-head `RMSNorm` + input-dependent output gate (`SiLU(W_g x)`); no mechanism to mute noisy heads when a key is absent. |
| **Feed-Forward Network (`SwiGLU`)** | Borrowed Transformer 3-matrix `SwiGLU` (`61%` of block params/FLOPs, `p5_engine.c:3578–3581`) | **REPLACE (Research Track, Workstream 3)** | Works well, so never weaken blindly—but it is stateless, dense, and oblivious to `KHL`'s persistent memory state. Prime target for a KHL-native structured/sparse nonlinear module. |
| **Normalization (`RMSNorm`) & Pre-Norm Residuals** | Standard Pre-Norm `RMSNorm` + additive residual (`p5_engine.c:3563–3582`) | **KEEP (for now)** | Proven stability across `16,384` FP32 steps (`0` NaNs, `MinEig(P) ≥ 0`). Only revisit residual scaling (e.g., LayerScale / `1/√(2L)`) if depth $> 12$ shows instability. |
| **Optimizer (`AdamW` + Cosine LR + Clip `1.0`)** | Uniform LR & weight decay `1e-4` across projections, gates, and scalars | **REDESIGN** | Gate biases (`b_g1..b_g4`) and decay scalars (`rho_c, lap_a`) operate on sharp nonlinear scales (`sigmoid`/`exp`); uniform LR slows gate calibration (`3K → 7.6K` steps). |

---

## 3. Detailed 9-Axis Architectural Gap Analysis

### Axis 1 — Memory Representation and Retrieval
* **Gap 1A — Linear Superposition Readout Without Selective Competition:** `o_khl = S_curr q` (`p5_engine.c:975`) produces $v_i + \sum_{j \neq i} (k_j^\top q_i) v_j$. Softmax attention applies $\exp(\cdot)$ amplification to suppress non-matching keys to near-zero; `KHL-v3` has no softmax competition at retrieval time.
  * *Evidence:* Phase 7B `Exp A`: at `L=512` (in-window), `RoPE` holds `99.6%` at `N=64` while `17 KB` `KHL-v3` saturates at `74.5%` with `25.55%` cross-fact confusion (`89%–100%` of all errors are competing stored values, `0.00%` non-values).
* **Gap 1B — Effective-Rank Ceiling Below Matrix Dimension (`erank(S) ≈ 8.4 / 16`):** Even at `N=64` (`4×` matrix dimension `d=16`), Probe F (`exp_f_failure_probe.csv`) shows `S_t` utilizes only `8.41 / 16` effective rank (`52.6%` of spectral capacity) in default `KHL-v3` and `9.15 / 16` (`57.2%`) in `low_tau`.
  * *Untested:* Whether the remaining `~43%` spectral headroom is blocked by Welch-bound key geometry (`|cos| ≈ 0.24`), non-isotropic value projections `W_v`, or insufficient head rank regularization.
* **Gap 1C — Non-Selective LTI Laplace Branch:** Lines `909–921` of `p5_engine.c` run fixed-pole LTI filters (`a_re, a_im` independent of $x_t$) added via static `lap_mix[ci]`. Unlike selective SSMs (Mamba-2) or attention, it cannot skip filler tokens or reset on document boundaries.
  * *Evidence:* Never individually ablated at 1M/10M (Phase 4 ablated Kalman+Laplace together; `colab_harboria_debby_fair_10m.py` now isolates `khl_v3_nolap` vs. `khl_v3` at 10M).

### Axis 2 — Information Retention and Interference
* **Gap 2A — Write-on-Write Crowding Dominates Long-Range Retention:** Phase 7B Probe F proved immediate post-write accuracy is `93.0%` at `N=64`, while subsequent writes induce `W_Intf = 0.791` vs. filler-gap decay `GapDec = 0.091` (`8.7×` larger at `L=512`, `3.1×` larger at `L=2,048`).
* **Gap 2B — Asymmetric Whitening (Key-Side Only, Zero Value-Side Decorrelation):** Kalman precision $P_t$ multiplies from the right ($S_t \leftarrow \gamma S_{t-1} + \eta (v_t - \gamma S_{t-1} k_t) (\tilde{P}_t k_t)^\top$), whitening correlated keys. It does **nothing** to separate overlapping values or shared local context.
  * *Evidence:* Phase 7B `Exp C` at `N=64`: similar keys (`C2`) cost only **`-3.9 pp`** (`70.4%` vs `C1: 74.3%`), whereas shared values (`C3b`) cost **`-13.7 pp`** (`60.6%`, already `-11.1 pp` at `N=32`) and identical 4-token prefixes (`C3a`) cost **`-16.0 pp`** (`58.3%`).
* **Gap 2C — Short Initial Half-Life & Zero Long-Context Prose Gain (`Δ(4-1) = +0.00`):** Default `b_g3 = 3.0` initializes $\gamma_0 = \sigma(3.0) = 0.9526$ (half-life `14.3` tokens; $0.9526^{128} = 0.002$).
  * *Evidence:* Phase 4 1M books (`L_train = 128`, exact matched targets): `KHL-v3` beat `RoPE` on `4×` (`135.61` vs `182.12`) because it didn't collapse, **but `Δ(4x - 1x) = +0.00 ± 0.01`**—it extracted **zero** predictive gain from tokens `129–512` ago. Phase 7A staggered decay (`b_g3 ∈ [1.5, 6.0]`) was only tested at `L_train = 128` (`135.13` vs `135.69`) and actually *hurt* `GapDec` on Phase 7B (`0.368` vs `0.117`) because fast heads decayed filler differently.
  * *Untested:* Whether `L_train = 512` + `low_tau` + staggered decay produces strictly negative `Δ(4x - 1x) < -2.0` PPL on real books (and verified causal advantage over a shuffled prefix).

### Axis 3 — Working-Memory Updates
* **Gap 3A — Default Householder Reflection Churn (`b_g4 = 0.0`):** Initializing `b_g4 = 0.0` sets $\tau_0 = 2 \sigma(0) = 1.0$, applying a rank-1 projection/contraction $S_{\text{mid}}(I - k k^\top)$ on every write even when no swap is needed!
  * *Evidence:* Phase 7B Sec. 9 (3 seeds): `b_g4 = -2.0` (`arch_low_tau`) jumped `N=64 @5.2K` from `55.4% → 76.4%` (`+21.0 pp`) with `tau_w: 0.548 → 0.102` and `GapDec: 0.117 → 0.008` (`14.6×` lower).
  * *Untested (in progress via Phase 7C):* Whether `b_g4 = -2.0` preserves $S_5$ permutation tracking (`tau → 2.0` when swaps occur) and 1M book PPL.
* **Gap 3B — Unflagged Overwrite Ambiguity (`C4b`):** With explicit `OP_UPDATE` (`C4a`), `KHL-v3` beats `RoPE` up to `N=24` (`86.7% → 77.5%` vs `74.7% → 74.2%`). With an unflagged second `OP_WRITE` on the same key (`C4b`), stale intrusion jumps to `45.3%–55.6%`—because `KHL-v3` relies on an explicit token/contextual trigger to raise $w_t$ or $\tau_t$ rather than automatically detecting prediction error $\|v_t - S_{t-1} k_t\|$!
  * *Critical Insight:* Look at `p5_engine.c:956`: the innovation error $e_t = v_t - \gamma_t S_{t-1} k_t$ IS computed, **but the write gate `w_gate` and Householder gate `tau` are computed solely from `x_t` BEFORE consulting $S_{t-1} k_t$!** Thus `KHL-v3` cannot decide to write/overwrite based on surprise ($\|e_t\|$)—a true Kalman/predictive-coding gap!
* **Gap 3C — Single Scalar Context Decay `rho_c` & Cross-Head Cyclic Shift:** `bind_norm_fwd` (`p5_engine.c:666–668, 877–885`) uses 1 scalar `rho_c` for all `D` channels and wraps `ip = (i + 1 == D) ? 0 : i + 1` straight across head boundaries (`d-1` of head $h$ mixes with `0` of head $h+1$).
  * *Evidence:* Phase 7B `C3a_ctx_overlap` (`-16.0 pp` drop when facts share a 4-token prefix).

### Axis 4 — Feature Extraction and Representation Learning
* **Gap 4A — No Exact Token-Level Local Copy / Induction Circuit Without Paying Matrix Rank:** A Transformer copies an arbitrary local $n$-gram or rare proper noun effortlessly via 1 attention head over raw KV tokens without consuming fixed state rank. `KHL-v3` must compress *both* local lexical n-grams and long-range semantic facts into the same `d×d` matrices (plus a weak non-selective LTI Laplace branch).
  * *Untested:* Real-text exact-copy / rare-entity recall (`Area 4` of the 10M Colab suite) and local $n$-gram vs. long-range perplexity decomposition.
* **Gap 4B — Linear Gate Triggers (`W_g1..W_g4`):** All four dynamic gates ($\lambda_t, w_t, \gamma_t, \tau_t$) are single linear projections of `x_n1` (`p5_engine.c:891–894`). Recognizing a composite condition like *"this token is a value following an update opcode for a named entity"* requires nonlinear conjunctions that `KHL-v3`'s gates cannot compute directly—pushing that entire burden onto the preceding layer's FFN and `W_bind`.
* **Gap 4C — `19%` FFN Parameter Starvation at Matched Total Params:** Because `W_bind` (`D²`) + 4 gates (`4 H D`) bloat `KHL_seq` by `+28%–32%` over `RoPE_seq`, matched-parameter comparisons starve `KHL-v3`'s `SwiGLU` (`D_ff = 570` vs `704` at 10M).

### Axis 5 — Nonlinear Transformation and Feature Mixing
* **Gap 5A — Zero Nonlinearity Between State Readout and Output Projection:** After `ok = Sc * qt`, `KHL-v3` adds `lap_mix * lap` and passes straight to `Wo`. There is **no output gate** (`SiLU(W_out_gate x) ⊙ ok`), **no per-head RMSNorm** (used in GLA, RetNet, Mamba-2, Gated DeltaNet v2 to prevent high-norm heads from drowning out low-norm heads), and **no sparse nonlinear cleanup** of the linear superposition `Sc * qt`.
* **Gap 5B — Total Reliance on Borrowed Stateless `SwiGLU`:** `60.9%` of every `KHL-v3` block (`1M–100M`) is standard Transformer `SwiGLU`. Removing or shrinking `SwiGLU` has never been ablated on `KHL-v3`, yet theoretically `KHL-v3` depends on it *more* heavily than a Transformer because `SwiGLU` must simultaneously perform static knowledge lookup, cross-head mixing, **and linear-readout denoising** (see Workstream 3).

### Axis 6 — Channel Communication and Information Flow
* **Gap 6A — Isolated Per-Head States With Late `Wo` Fusion:** Heads $h = 0 \dots H-1$ maintain completely disjoint $(S_h, P_h)$ matrices; cross-head communication occurs only *after* linear readout via `Wo` and the subsequent FFN.
* **Gap 6B — Decoupled Laplace Stream:** The 1D complex-pole Laplace bank (`lap_re, lap_im`) runs in parallel and adds blindly into `o_tot` (`p5_engine.c:985`), never informing keys/queries/gates or interacting with $(S_t, P_t)$.
* **Gap 6C — No Cross-Layer Memory Routing:** Each layer maintains an independent $(S^{(l)}, P^{(l)})$ initialized from `s0*I` and `I` with no mechanism to route unstored facts to higher layers or share precision budgets across depth.

### Axis 7 — Depth, Width, and Scaling Behaviour
* **Gap 7A — The Depth Paradox (Zero Associative Gain From `L=2 → L=4`):**
  * *Evidence:* Phase 7B Sec. 9 (`exp_g_arch_scaling.csv`, `n=1` screen at step `5,200`): `arch_L4_d16_H4` (`L=4, 34 KB, 218.9K params`) scored `55.3%` at `N=64`—virtually identical to 2-layer base (`55.4%`, `17 KB, 126.3K params`), while `tau_w` actually worsened (`0.548 → 0.758`). Conversely, spending the same `33–34 KB` on **width** (`d32_H2`: `75.4%`, `d16_H8`: `83.2%`) or `66 KB` (`d32_H4`: `91.3%`) scaled cleanly.
  * *Untested:* Multi-seed depth-vs-width scaling on **real language modelling** (where depth builds compositional syntax/semantics even if it doesn't expand flat key-value capacity) and whether depth $> 12$ layers suffers residual or gate-gradient degradation.
* **Gap 7B — Untested Beyond `10M` Full Pretraining:** While a `99.6M` single training step and `16K` CPU decode were verified in Phase 3/4, full multi-epoch language-model convergence has only been measured up to `3.97M` (Phase 3) and is queued at `10M` (Colab GPU suite). We have **no** empirical scaling-law exponent ($\alpha_N, \alpha_D$) for `KHL-v3` vs. `RoPE` from `1M → 10M → 100M` on matched data (`>50M` tokens).

### Axis 8 — Optimisation and Gradient Flow
* **Gap 8A — Slow Progressive Capacity Acquisition vs. RoPE:** In Phase 7B `Exp B`, `RoPE` snapped to `98.4%` at `N=64` by step `4,000`, whereas `KHL-v3` climbed slowly (`34.0% → 57.0% → 69.4% → 74.2%` across steps `4,000 → 7,600`) and had still not finished converging at `7,600`.
* **Gap 8B — Coupled Nonlinear BPTT Through `P_t` and `H_t P H_t^T`:** Look at `p5_engine.c:1065–1136`: backward passes gradients through two coupled $d \times d$ matrix recurrences (`dS` and `dP`), a rational Kalman gain denominator `1 / (1 + w α)²`, and a quadratic $\tau^2 \zeta$ Householder congruence term.
  * *Evidence:* Phase 2B $S_5$ Shell Game showed high seed variance (`2/3` seeds hit `100%` at `12` swaps while Seed 3 lagged); Phase 5/6A showed `KHL-Hybrid` had `28`-point seed variance at `16p` (`94.4%` vs `66.2%`); Phase 7B showed `b_g4` init alone shifted step-`5,200` accuracy by `+21.0 pp`—all signatures of a non-trivial gate optimization landscape.
* **Gap 8C — Gate-Bias & Scalar Learning-Rate Mismatch:** `AdamW` applies the exact same LR and weight decay (`1e-4`) to `b_g1..b_g4`, `rho_c`, `lap_a_raw`, and `D × D` projections. Weight decay actively pulls `b_g3` and `b_g4` back toward `0` (counteracting high retention and low-$\tau$ specialization!).

### Axis 9 — Training Efficiency and Inference Cost
* **Gap 9A — Short-Sequence FLOP Overhead (`T < T*`):** `KHL-v3`'s per-token recurrence (`~29 H d²` FLOPs/layer) plus `W_bind` (`2 D²`) plus 4 gates (`8 H D`) make it **slower than RoPE during short-context training**:
  * *Evidence:* Phase 4 (`1M`, `L=128`): `KHL-v3` `3,696 tok/s` vs. `RoPE` `4,297 tok/s` (`-14.0%` Same-Data, `-19%` Same-Time). Phase 8-0 (`10M`, `L=128`): `KHL-v3` `362 tok/s` vs. `RoPE` `417 tok/s` (`-13.2%`). Phase 6B-2 (`1M d=32`): `3,029 tok/s` (`-25%` vs `d=16`, erasing its `-2.44` PPL Same-Data gain in Same-Time: `162.54` vs `158.57`).
* **Gap 9B — The Parallel-Training & Activation-Memory Wall (Critical for GPU Scaling!):**
  * Look at `p5_engine.c:872–874`: training backward caches **`5` full matrix histories per layer (`S, S_mid, P, Ptilde, P_mid` = `5 L H d²` floats)**—`5×` the activation memory of `S` alone!
  * Unlike FlashAttention (fully parallel GEMMs) and Gated DeltaNet (exact `chunkwise_delta_wy` Tensor-Core solver in `colab_harboria_debby_fair_10m.py:246`), **`KHL-v3` has NO known exact chunkwise-parallel WY form** because $\alpha_t = k_t^\top \tilde{P}_t k_t$ and $H_t P_{\text{mid}} H_t^\top$ couple every token nonlinearly to the exact prior matrix $P_{t-1}$. On GPU, `KHLv3Mixer` must therefore step token-by-token (or use an approximate frozen-$P$-per-chunk solver), creating a severe GPU training throughput bottleneck relative to FlashAttention and WY Gated DeltaNet!

---

## 4. Master Evidence & Measurement Gap Table

| ID | Suspected Weakness | Code Anchor | Existing Empirical Evidence | What Is Untested | Concrete Measurement & Falsification Test |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **W1** | **`W_bind` param tax (`-19%` FFN) & cross-head wrap** | `p5_engine.c:667, 886` | `10M` `D_ff=570` vs `704`; `C3a` shared prefix `-16.0 pp` | Whether per-head depthwise conv (`k=4`, `4D` params) matches `W_bind` (`D²` params) | Replace `W_bind` with causal depthwise conv (`k=4`, `0.5%` params), give saved params back to FFN; measure 1M/10M books + `C3a` + $S_5$. Falsified if `W_bind` beats conv by `> 1.0` PPL. |
| **W2** | **Asymmetric whitening (no value-side decorrelation)** | `p5_engine.c:955–961` | `Exp C`: `C3b` shared vals `-13.7 pp` vs `C2` similar keys `-3.9 pp` | Per-head value RMSNorm / output whitening / lateral inhibition | Measure `C3b` and `N=64` with per-head output `RMSNorm` + gated readout (`SiLU(W_g x) ⊙ Norm(o)`). |
| **W3** | **Un-gated linear readout & static LTI Laplace** | `p5_engine.c:910, 975–988` | `25.5%` cross-fact confusion at `N=64`; no isolated Laplace ablation at 1M | Value of `output_gate + head_RMSNorm`; isolated contribution of LTI Laplace vs selective 1D decay | 3-seed ablation at 1M books + Phase 7B `N=4..64`: (a) `KHL-v3` base, (b) `no-Laplace`, (c) `+head_RMSNorm + output_gate`. |
| **W4** | **Gratuitous Householder churn (`b_g4=0.0`)** | `p5_engine.c:424, 973–974` | Phase 7B Sec. 9 (`n=3`): `b_g4=-2.0` gives `+21.0 pp` at `N=64 @5.2K` | Full `7.6K` steps, $S_5$ swaps, 1M books, `66 KB` compounding | **Currently running in Workstream 1 (Phase 7C Validation Suite).** |
| **W5** | **Non-error-driven write gates (`C4b`)** | `p5_engine.c:891–894, 956` | `C4b` raw `OP_WRITE` causes `45–55%` stale intrusion | Feeding prediction-error norm `‖v - γ S k‖` back into `w_gate` / `tau` | Add 1-scalar surprise feedback to `w_gate` / `tau` (FP64 gradchecked); test `C4b` stale intrusion & 1M books. |
| **W6** | **Zero `4×` prose gain (`Δ(4-1) = +0.00`)** | `p5_engine.c:424` (`b_g3=3.0`) | Phase 4: `135.61 → 135.61` (`Δ=+0.00 ± 0.01` at `L_train=128`) | Training at `L_train=512` + staggered `b_g3` + real-vs-shuffled prefix causal test | Measure `Δ(4x - 1x)` and `PPL(real_prefix) - PPL(shuffled_prefix)` at `L_train=512` (also in Colab 10M Area 2). |
| **W7** | **Depth paradox (`L=2 → 4` adds `0 pp` capacity)** | `p5_engine.c:3556–3583` | Phase 7B `L4_d16_H4` (`n=1`): `55.3%` vs `55.4%` at `N=64` | Multi-seed `L=2, 4, 8` on both associative capacity AND real books; per-layer `erank(S)` probe | Instrument `probe_cap` to log `erank(S)` and readout contribution **per layer `l=0..L-1`** to test if upper layers are redundant on memory tasks. |
| **W8** | **GPU sequential bottleneck & `5 L H d²` backward cache** | `p5_engine.c:872–874, 929` | CPU `-13% to -23%` vs RoPE at `L=128`; GPU token loop slow vs WY/Flash | **Block-frozen-$P$ chunkwise WY KHL** (`P` updated per chunk $C=16/32$, exact $S$ via WY GEMM!) | Prototype chunkwise-WY `KHL-v3` (exact on `S`, chunk-updated `P` + recompute in backward); measure GPU `tok/s`, VRAM (`5×` drop), 1M books PPL, and `N=64` accuracy gap vs exact step-by-step `KHL-v3`. |
| **W9** | **AdamW weight decay on gate biases & scalars** | `p5_engine.c:p5_adamw_step` | Slow `3K → 7.6K` capacity ramp; high `b_g4` sensitivity | Zero weight decay + separate LR multiplier on `b_g1..b_g4`, `rho_c`, `lap_*` | Measure step-to-`95%` convergence speed on Phase 7B and `S5` 3-seed pass rate with `wd=0` on gates/scalars. |
| **W10** | **Borrowed `SwiGLU` dependency (`61%` of block)** | `p5_engine.c:3578–3581` | Never ablated in `KHL-v3`! | FFN ablation ladder (`100%`, `50%`, `25%`, `0%` FFN width) on books + `N=64` + $S_5$ | **Measured in Workstream 3 (`14_khl_native_ffn_research_foundation.md`, Stage 0 diagnostic).** |

---

## 5. Priority Ranking of Architectural Gaps

If we rank these ten gaps by **(Impact on Real-World LLM Competitiveness × Engineering Leverage)**:

1. **Tier 0 (Immediate, Zero-Parameter / Low-Risk):**
   * **W4 (`low_tau` validation — Phase 7C running now)** and **W9 (`wd = 0` on gate biases/scalars)**.
   * **W1 (`W_bind` → per-head causal conv `k=4`)**: instantly reclaims **`+19%` FFN capacity at 10M** and removes the cross-head wrap bug!
   * **W3 (`+per-head RMSNorm + output gate`)**: fixes un-normalized linear readout and enables silence on missing keys.
2. **Tier 1 (High-Leverage Systems & Scaling Enablers):**
   * **W8 (Chunkwise-WY `KHL` with chunk-amortized `P` + backward recomputation):** Mandatory before `100M+` GPU training; turns sequential token loops into Tensor-Core GEMMs and slashes backward activation memory `5×`.
   * **W10 (KHL-Native FFN Replacement — Workstream 3):** Attacks the remaining **`60.9%` of parameters and `58%` of FLOPs** in every KHL block!
3. **Tier 2 (Deep Scientific / Expressivity Frontiers):**
   * **W2 (Value-side decorrelation / lateral competition)**, **W5 (Surprise-driven `‖e_t‖` write gating)**, **W6 (`L_train = 512` real-vs-shuffled long-context gain)**, and **W7 (Layer-wise memory partitioning)**.
