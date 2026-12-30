# Full-Stack KHL Architecture Map & Gap Analysis (12-Function Audit)

**Agent:** `debby` · **Date:** 2026-12-29 · **Deliverables:** 1 (Architecture Map) & 2 (Full-Stack Gap Analysis)  
**Relationship to Earlier Work:** Preserves [`13_khlv3_architectural_gap_analysis.md`](13_khlv3_architectural_gap_analysis.md) untouched as our initial sequence-mixer/block audit (`W1–W10`), and expands it to **all 12 functions of a complete foundation-model stack**—incorporating the verified **Cross-Head Wrap Bug A/B** ([`phase7c_wrap_bug_check/RESULTS_SUMMARY.md`](experiments/phase7c_wrap_bug_check/RESULTS_SUMMARY.md)) and **Phase 7C + Exp 7C-5 (`H = 4 split_tau`)** ([`12_phase7c_low_tau_validation_report.md`](12_phase7c_low_tau_validation_report.md)).  
**Discipline:** Retain components when evidence supports them; replace them when superior mechanisms are demonstrated; never merge Debby and Sloane lines; clearly tag `[Demonstrated]`, `[Exploratory]`, and `[Hypothesis]`.

---

## 1. Plain-English Overview

So far, **`KHL-v3`** has replaced only **1.5 of the 12 jobs** inside a modern AI foundation model—specifically **sequence processing** and **short-to-long historical memory storage** (plus implicit positional encoding inside its recurrence). Every other layer around it—how text enters, how words become vectors, how nonlinear thinking works (`SwiGLU`), how signals flow between layers (`Pre-Norm` residuals), how numbers stay stable (`RMSNorm`), how predictions exit (`lm_head`), and how weights learn (`AdamW`)—is still borrowed straight from a 2017–2024 Transformer.

This document maps **all 12 jobs**, shows **how changing one job changes what the others need to do**, and lists **14 concrete, falsifiable gaps (`G1–G14`)** guiding our full-stack KHL-native architecture research.

---

## 2. Table 1 — Master 12-Function Architecture Map

| # | Foundation-Model Function | Current `KHL-v3` Implementation | Status | KHL-Native Alternatives Investigated / Proposed | Evidence Status |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **1** | **Input Encoding & Token Representation** | Frozen byte-level BPE (`V = 2,048`, `2.67–3.06 chars/tok`) | **Conventional** | Byte-level + dynamic entropy patching (BLT-style); morphological subword; multi-hash character n-gram features | **Hypothesis** (untested vs BPE on KHL) |
| **2** | **Embeddings & Input Representation** | Dense lookup table `E ∈ ℝ^{V×D}` (`262K` params @1M; `655K` @10M) | **Conventional** | Factorized SVD embedding; causal byte-CNN front-end; compositional key/value subspace split; state-feedback input injection | **Hypothesis** |
| **3** | **Positional & Temporal Information** | Implicit recurrence + uniform `b_g3 = 3.0` (`~14.3t` half-life) or `StagDec [1.5..6.0]` | **Partially Replaced** | Continuous-time `Δt` ZOH/bilinear decay; multi-timescale complex Laplace phase oscillators; explicit relative-age decay channel | **Demonstrated** (`8K` extrapolation `100%` `4p+2u`, `99.9%` `32p` w/ `low_tau`); **Hypothesis** (prose `Δ(4-1) < 0`) |
| **4** | **Sequence Processing & Info Exchange** | `KHL-v3` ($H P H^\top$ + LTI Laplace + `W_bind` `D²` + cross-head `(i+1)%D`) | **Partially Replaced** | **Within-head wrap fix** (tested); replace `W_bind` (`D²`) with **per-head causal depthwise conv `k=4`** (`4D` params); selective gated Laplace; cross-head coupling | **Demonstrated** (wrap bug A/B `+1.63 pp` @1K OOD 3/3 seeds); **Exploratory** (conv `k=4` tested in `Phase 8B`) |
| **5** | **Historical Context Storage & Retrieval** | Fixed per-head $(S_h, P_h) ∈ ℝ^{d×d}$ (`17 KB` @126K, `51 KB` @1M), linear `S_t q_t`, Kalman key-whitening, Householder $H_t$ | **Replaced** | Heterogeneous **`split_tau`** (`≥ 2` heads @`0.0`, rest @`-3.0`); **innovation-surprise write gating** (`‖v - γ S k‖`); dual-query / competitive retrieval; hierarchical multi-timescale banks | **Demonstrated** (`N=32: 99.7%`, `N=64: 87.9%` @1K & `86.5%` @8K in `17 KB`; `H=4 split_2_2` restores `3/3` $S_5$ + `+13.3 pp` `Ex PostUpd`); **Exploratory** (surprise gating in `Phase 8B`) |
| **6** | **Nonlinear Feature Transform (FFN)** | Borrowed 3-matrix `SwiGLU` (`60.9%` of block params & FLOPs @1M–100M) | **Conventional** | 11 Debby FFN candidates (`F1–F11`) + external Sloane `Givens-CRF` anchor (`Phase 7D`); **F12 Unified No-FFN dual-query readout** (`B1`); `F13` Kuramoto–Hopfield; `F14` surprise-coupled shrinkage; `F15` product-key+cleanup | **In Progress** (`Phase 7D` + `Phase 8B` — see Docs `14` & `16`) |
| **7** | **Residual Pathways & Info Flow** | Standard Pre-Norm additive residual `x_{l+1} = x_l + f(Norm(x_l))` | **Conventional** | Multi-stream doubly-stochastic Hyper-Connections (`mHC`); **single unified sublayer** (`B1`); **cross-layer surprise residual** (`B3`); gated highway bypass | **Hypothesis** (`B1` & `B3` tested in `Phase 8B`) |
| **8** | **Normalization & Signal Stabilization** | Pre-Norm `RMSNorm` (`γ₁, γ₂, γ_f`); L2-norm on `q, k` only; raw un-normalized `o_khl` | **Conventional** | **Per-head output `RMSNorm` + `SiLU` output gate** (`B2/B3`); `DyT` (`tanh(αx)`) norm-free replacement; Cayley-orthogonal / unit-sphere manifold preservation | **Hypothesis** (per-head `RMSNorm` + gate tested in `Phase 8B`) |
| **9** | **Cross-Layer Communication & Routing** | Independent $(S^{(l)}, P^{(l)})$ per layer; no routing (`L=2→4` gave `0 pp` gain in 7B) | **Uninvestigated** | **Cross-layer innovation/surprise handoff** (`r^{(l)} = gate(s) ⊙ W_s e_t` → `l+1` in `B3`); precision-aware routing; layer-partitioned memory frequencies | **Exploratory** (Gap `W7` `n=1` screen; `B3` tested in `Phase 8B`) |
| **10** | **Output Representation & Decoding** | Dense untied `W_head ∈ ℝ^{V×D} + b_head` (`O(V·D)` per token); exact `O(1)` decode state | **Conventional** | Weight-tied `E^T` (`-262K` @1M / `-655K` @10M); low-rank/adaptive softmax; prototype-metric readout; multi-token prediction heads | **Demonstrated** (`O(1)` streaming decode & `16K` CPU decode); **Hypothesis** (tied/metric head) |
| **11** | **Training Objectives & Optimization** | Next-token CE; uniform `AdamW` (`wd=1e-4`/`1e-3`, clip `1.0`) on matrices AND scalar/gate biases | **Conventional** | **Zero weight decay (`wd = 0`) + dedicated LR on `b_g1..b_g4`, `rho_c`, `lap_*`**; `Muon` / Newton–Schulz orthogonalized updates on `W_q, W_k, W_v, W_o`; multi-token / surprise-weighted CE; `erank(S)` regularization | **Hypothesis** (`wd=0` gates in `Phase 8B`; `Muon` queued post-10M) |
| **12** | **Inference, State Mgmt & Hardware** | FP32 C11 CPU loop; GPU token-by-token recurrence caching `5 L H d²` matrices | **Partially Replaced** | **CPU L1-resident `H×d×d` AVX-512 fused kernels**; **Chunkwise-frozen-`P` WY GPU solver** (exact `S` via Tensor-Core GEMMs, `5×` less VRAM); `BF16/INT8` Cholesky-factored SPD `P_t = L_t L_t^T` | **Demonstrated** (`17 KB` vs `8,192 KB` & `13×` faster CPU @8K); **Uninvestigated** (WY chunking, SPD quantization) |

**Current Replacement Tally:** **1 Replaced** (#5), **3 Partially Replaced** (#3, #4, #12), **7 Conventional** (#1, #2, #6, #7, #8, #10, #11), **1 Uninvestigated** (#9).

---

## 3. Table 2 — Cross-Component Interaction Matrix

Changing one component alters what the others must compute. Key pairwise interactions driving our block proposals (Workstream 4):

| Interaction Pair | Nature | Architectural Implication |
| :--- | :---: | :--- |
| **#5 Memory (`S_t q_t`) × #6 Nonlinearity (`FFN`)** | **High Tension** | Because `KHL`'s readout `S_t q_t` is linear superposition (`W_Intf = 0.66–0.79` at `N=64`, zero softmax sharpening), the FFN currently doubles as an **online associative denoiser** in addition to world-knowledge lookup. Adding sharp competitive readout (`F1/F3/F8`) or dual-query gating (`B1`) relieves the FFN; conversely, shrinking `SwiGLU` blindly hurts crowded recall if readout stays raw linear. |
| **#3 Temporal Decay (`b_g3`) × #5 Householder (`b_g4`)** | **Coupled Drift** | In Phase 7B, uniform `b_g4 = 0.0` caused `9×–23×` more filler drift (`gap_decay_rel = 0.255` @2K) than `b_g4 = -3.0` (`0.028`). Staggering `b_g3` alone *hurt* `GapDec` (`0.368`) on fast heads. **Lesson:** long-horizon retention requires controlling *both* multiplicative decay (`γ`) and Householder churn (`τ`). |
| **#4 Binding (`W_bind`) × #6 FFN Width & #5 Head Isolation** | **Resource Competition** | `W_bind` (`D²`) steals `19%` of `SwiGLU` width at 10M (`D_ff = 570` vs `704`) *and* introduced the confirmed cross-head wrap bug (`1/16` channels). Replacing `W_bind` with per-head causal conv `k=4` (`4D` params) simultaneously restores head isolation and frees `+19%` parameter budget! |
| **#5 Update Rule (`w_gate, τ`) × #11 Optimizer (`wd`, `LR`)** | **Trapped Basins** | Phase 7C Exp 7C-2 proved SGD under uniform `AdamW` is **permanently trapped** near `b_g4 = -2.0/-3.0` (`final_b4 ∈ [-3.17, -2.88]`), unable to reach `τ ≈ 2.0`. Weight decay pulls `b_g3, b_g4` back toward `0`. **Geometric gates require `wd = 0` and either `split_tau` init (`≥ 2` heads @`0.0`) or non-saturating parameterization.** |
| **#5 Memory (`S_t`) × #8 Normalization (`head RMSNorm + gate`)** | **Scale Stabilization** | Un-normalized `o_khl = S_t q_t` varies in norm with load `N` and `γ_t`, letting active heads drown out quiet ones before `Wo` and lacking a silence switch for missing keys. Per-head `RMSNorm + SiLU` output gating directly stabilizes downstream feature flow. |
| **#5 Innovation (`e_t`) × #9 Cross-Layer Routing** | **Depth Paradox Fix** | Currently `e_t = v_t - γ S_{t-1} k_t` is discarded after updating layer `l`. Passing gated surprise `r^{(l)}_t` to layer `l+1` lets upper layers specialize on unresolved conflicts/facts instead of duplicating layer `0`'s storage (`W7`). |
| **#1/#2 Input (`BPE` / `E`) × #5 State Rank (`d`)** | **Context Compression** | Subword tokens pack `~3 chars` per step, reducing sequence length `3×` vs. bytes and conserving Householder/Kalman write slots. Moving to byte-level *without* dynamic patching would overwhelm `d=16` slots with spelling filler unless a local conv/patcher compresses bytes before `KHL` writes. |
| **#12 GPU Solver (`chunkwise WY`) × #5 Exact Kalman `P_t`** | **Parallelism Trade-Off** | Exact `P_t` coupling ($\alpha_t = k_t^\top \tilde{P}_t k_t$) blocks pure parallel WY scans. Freezing `P_t` across short chunks (`C = 16–32`) unlocks exact Tensor-Core WY GEMMs for `S_t` while cutting backward activation memory `5×`—must be verified for zero `N=64` / $S_5$ regression. |
| **#10 Output (`W_head`) × Continual Learning** | **Interference Channel** | Shared dense `W_head` and dense `SwiGLU` couple gradients across domains, driving parametric catastrophic forgetting (`Workstream 5` CL-1/CL-2). Sparse/product-key FFNs and episodic `S_t, P_t` writes offer orthogonal isolation paths. |

---

## 4. Table 3 — Full-Stack Gap Inventory (`G1–G14`, Extending Doc 13's `W1–W10`)

| ID | Gap / Weakness | Stack # | Code / Empirical Evidence | Status | Concrete Falsification Test |
| :-: | :--- | :-: | :--- | :---: | :--- |
| **G1** | **`W_bind` param tax (`-19%` FFN) & confirmed cross-head wrap** | #4 | **Confirmed bug** (`p5_engine.c:667,690`, `1/16` ch leak). Paired 3-seed A/B: within-head wrap gives **`+1.63 pp` @1K OOD (`3/3` wins)**, `-0.48` SD / `-1.88` ST PPL on StagDec books. `W_bind` still taxes `D²` params. | **Bug Resolved; Tax Open** | Replace `W_bind` with per-head causal conv `k=4` (`4D` params); tested inside `B1/B2/B3` (`Phase 8B`). |
| **G2** | **Asymmetric whitening (`C3b` value overlap)** | #5, #6 | Phase 7B `Exp C`: `C2` similar keys `-3.9 pp` vs **`C3b` shared values `-13.7 pp`** (`3.5×` worse). | **Open** | Test `F1/F3/F6/F8` cleanup & `head RMSNorm + gate` on `C3b` (`Phase 7D` & `8B`). |
| **G3** | **Un-gated linear readout & static LTI Laplace** | #4, #5, #8 | `o_khl = S_t q_t` un-normalized; LTI poles ignore topic boundaries; never ablated alone at 1M. | **Open** | Compare `+head RMSNorm + SiLU gate` (`B2/B3`) and `no-Laplace` in Colab 10M. |
| **G4** | **Householder churn (`b_g4=0.0`) vs. $S_5$ trap (`b_g4=-3.0`)** | #5, #11 | **Phase 7C + Exp 7C-5:** Uniform `-3.0` adds **`+13.4 pp` @`N=64, 1K`**, **`+40.2 pp` @`8K`**, `-2.22 PPL` SD books, **but `0/3` $S_5$**. **`H=4 split_2_2` restores `3/3` $S_5$ (`98.7%`) + `+13.3 pp` `Ex PostUpd` (`95.2%`)!** | **Resolved for `H≥4`** | Keep `b_g4=0.0` in frozen 10M; use `split_tau` (`≥2` heads @`0.0`) in `Phase 8B`. Note Combined Swap caveated (`11–28%` in 1,200 steps @`D=64`). |
| **G5** | **Non-error-driven write gates (`C4b` unflagged overwrites)** | #5 | `e_t = v_t - γ S_{t-1} k_t` is computed (`p5_engine.c:956`) *after* `w_gate`/`τ`; `C4b` raw `OP_WRITE` yields `45–56%` stale intrusion. | **Open** | Prototype **`B3` (`khl_surprise_routed`)**: feed `tanh(‖e_t‖/√d)` into write logit; measure `C4b` (`Phase 8B`). |
| **G6** | **Zero `4×` prose gain (`Δ(4-1) = +0.00`) at `L_train = 128`** | #3 | Phase 4 & 7C-3: `Δ(4-1) ∈ [-0.08, +0.12]`, `b_g3 = 3.0` half-life `14.3t`. | **Untested @`L=512`** | Train `L_train = 512` w/ real-vs-shuffled prefix causal control (Colab 10M Area 2 + post-10M). |
| **G7** | **Depth paradox (`L=2 → 4` adds `0 pp` flat memory)** | #7, #9 | Phase 7B `n=1`: `L4_d16_H4` `55.3%` vs base `55.4%`. | **Open** | Cross-layer surprise routing (`B3`) + per-layer `erank(S)` probe (`Phase 8B`). |
| **G8** | **GPU sequential bottleneck & `5 L H d²` backward cache** | #12 | `5` matrix histories cached; no exact parallel WY form for $P_t$-coupled recurrence. | **Open** | Chunk-frozen-`P` WY solver (`C=16/32`) measuring GPU `tok/s`, VRAM, `N=64`, $S_5$, books. |
| **G9** | **Uniform `AdamW` weight decay & LR on gate biases** | #11 | `wd` pulls `b_g3, b_g4 → 0`; trapped `-3.0` basin (`Exp 7C-2`); slow `3K → 7.6K` ramp. | **Open** | Apply `wd = 0` + tuned LR multiplier on `b_g1..b_g4`, `rho_c`, `lap_*` (`Phase 8B`). |
| **G10** | **Borrowed stateless `SwiGLU` (`61%` of block)** | #6 | Never ablated (`100%→0%`) or swapped fairly against KHL-native operators or Sloane `Givens-CRF`. | **In Progress** | `Phase 7D` Stage 0 + 13-way shootout + anti-luck confirmation (fresh seeds `4–6` + unused `val_tokens.bin`). |
| **G11** | **Conventional BPE / static lookup embedding front-end** | #1, #2 | `V=2,048` BPE untested against dynamic patching or byte-CNN on rare/OOD typos & spelling tasks. | **Uninvestigated** | Controlled `1M` comparison: BPE vs byte-CNN/patcher at matched bytes & wall-clock. |
| **G12** | **No norm-free / manifold-preserving residual design** | #7, #8 | Standard Pre-Norm `RMSNorm` + additive residual retained solely for stability (`16,384` steps). | **Uninvestigated** | Ablate `mHC` / `DyT` / single-sublayer (`B1` tested in `Phase 8B`) at `1M → 10M`. |
| **G13** | **Untied dense `W_head` parameter tax** | #10 | `V·D = 262K` (@1M) / `655K` (@10M) untied; low-rank/metric heads uninvestigated. | **Uninvestigated** | Weight-tied `E^T` vs untied `W_head` vs prototype-metric readout on `1M` books & `CL-1`. |
| **G14** | **Zero direct continual-learning evidence** | All | Capacity/overwrite tests are *within-sequence working memory*, NOT sequential parametric learning (`Stage A→B→C`). | **In Progress** | Direct `CL-1` (3-domain real books + 15-step recovery probe) & `CL-2` (skills + zero-weight-update control) in `Workstream 5`! |

---

## 5. Summary: What Remains Conventional vs. Where Full-Stack Leverage Lives

* **Proven keepers today:** Exact $O(d^2)$ Kalman-RLS + $H P H^\top$ core (#5), `O(1)` streaming decode (#12), within-head wrap fix (#4), and heterogeneous `split_tau` (`H≥4`, `≥2` heads @`0.0`) for post-10M recipes (#5).
* **Highest-leverage full-stack tests running next in this directive:**
  1. `Phase 7D`: Quantifies FFN necessity (`Q-FFN-1`) and runs the 13-way shootout + anti-luck confirmation (#6).
  2. `Phase 8B`: Tests **complete block redesigns** (`B1` No-FFN unified block, `B2` causal-conv + `split_tau` + head-RMSNorm + `wd=0` gates, `B3` innovation-surprise gating + cross-layer surprise routing) (#4, #5, #6, #7, #8, #9, #11).
  3. `Phase 8 CL`: Measures true sequential continual learning (`Stage A → B → C`), cleanly separating associative state from parametric forgetting (#5, #6, #10, #11).
