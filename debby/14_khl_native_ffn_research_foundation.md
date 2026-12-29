# KHL-Native FFN Replacement — First-Principles Research Foundation

**Author:** Debby · **Date:** 2026-12-29 · **Workstream:** 3 (FFN Replacement Research)  
**Scope:** Establish rigorously what the Feed-Forward Network (FFN) contributes inside a Transformer and specifically inside `KHL-v3`, formulate five genuinely distinct KHL-native candidate directions (not renamed `SwiGLU`/`GELU`, and strictly independent from Sloane's `Givens-CRF`), surface the core mathematical questions, and define a falsifiable experimental roadmap.  
**Discipline:** These are **research candidates**, not predetermined winners. We will not weaken or remove `SwiGLU` unless a replacement earns its place on matched-parameter Same-Data, Same-Time, and associative-denoising pass marks. Frozen baselines remain untouched.

---

## 1. Plain-English Overview: Why the FFN Matters (and Why Replacing It Is Harder Than It Looks)

In every `KHL-v3` model from `1M` to `100M` parameters, **`60.9%` of all layer parameters and `54%–58%` of all compute still sit inside the standard Transformer `SwiGLU` FFN**—not inside KHL's memory mixer.

Before designing an alternative, we have to be brutally honest about **why `SwiGLU` works so well**: if you rip out or weaken a Transformer's FFN, language quality collapses even when attention is perfect. Even more importantly, inside **`KHL-v3`**, the FFN is quietly doing **four separate jobs—one of which is unique to linear-readout recurrent models and does not even exist in a sharp-softmax Transformer**:

1. **Long-Term Static Dictionary (World Knowledge):** Stores grammar, idioms, vocabulary mappings, and factual associations learned during training (static memory across all prompts).
2. **Feature Unpacking & Nonlinear Combinations (`D → D_ff → D`):** Expands the cramped `D`-dimensional residual highway into a wider workspace (`2.7×–4×`), separates overlapping concepts, and multiplies features together (`if feature A AND feature B, emit feature C`).
3. **Cross-Head Mixing:** KHL's heads store separate memories (`S_h, P_h`); `W_o` only adds them linearly, so the FFN is the **only place where different heads combine nonlinearly**.
4. **KHL-Specific Job — Cleaning Up Crowded Linear Readouts & Building Gate Signals:** Unlike softmax attention (which puts `~99%` weight on a single token), KHL's readout `o = S q` is a **noisy linear mixture** of the target fact plus small crosstalk from up to `~47` other stored facts (Phase 7B Probe F: `W_Intf = 0.791` at `N=64`). The FFN acts as a **nonlinear denoiser** that cleans up that linear mixture—AND synthesizes the nonlinear features needed by the next layer's linear KHL gates ($\lambda, w, \gamma, \tau$).

**The Opportunity:** `SwiGLU` does all four jobs with a **brute-force, 100%-dense, 100%-stateless** wall of three giant matrices (`W_gate, W_up, W_down`) that fires every single neuron on every single word and ignores KHL's live working memory (`S_t, P_t, c_t`). A **KHL-native replacement** should exploit **sparsity, competitive denoising, structured factorization, and/or state conditioning** so it performs those four jobs better or faster per parameter—especially on CPUs and crowded long contexts.

---

## 2. Functional Anatomy of the Transformer FFN vs. KHL's Needs

In [`p5_engine.c:3577–3582`](experiments/phase5_capacity/src/p5_engine.c), our current borrowed FFN computes:
$$h_t = \text{SiLU}(W_{\text{gate}} \tilde{x}_t) \odot (W_{\text{up}} \tilde{x}_t) \in \mathbb{R}^{D_{\text{ff}}}, \qquad y_t = x_{\text{mid},t} + W_{\text{down}} h_t \in \mathbb{R}^D$$
requiring $3 D D_{\text{ff}}$ parameters and $6 D D_{\text{ff}}$ FLOPs per token per layer.

### 2.1 Decomposition of FFN Functions & Impact of Weakening It in `KHL-v3`

| FFN Function | How `SwiGLU` Implements It | Role in Standard Transformer | Extra / Modified Role Inside `KHL-v3` | Predicted Failure Mode If Weakened in `KHL-v3` |
| :--- | :--- | :--- | :--- | :--- |
| **1. Static Associative Memory** | `D_ff` rows of `W_gate/W_up` act as keys; columns of `W_down` act as values | Primary store of parametric world knowledge & lexical/syntactic rules | Identical—**plus** suffers `-19%` width squeeze at 10M (`570` vs `704`) because `W_bind` eats params | Severe perplexity regression on real books & unseen rare words |
| **2. Superposition Disentanglement** | Overcomplete expansion `D → D_ff` + elementwise threshold `SiLU` | Separates polysemantic features packed into residual stream $\mathbb{R}^D$ | **Amplified:** `KHL` packs dynamic facts into narrow `d=16` heads before projecting into $\mathbb{R}^D$ | Cross-feature interference and blurred token predictions |
| **3. Multiplicative Feature Mixing** | Bilinear Hadamard gate $\text{SiLU}(W_g x) \odot (W_u x)$ | Computes nonlinear conjunctions across attention heads | **Critical for KHL gates:** `W_g1..W_g4` are linear in `x_n1`, so composite write/update/swap triggers depend on layer $l-1$'s FFN | Breakdown of contextual `OP_UPDATE` triggers & $S_5$ swap state transitions |
| **4. Linear-Readout Denoising** | Implicitly via nonlinear thresholding in `D_ff` | Minor (softmax attention already sharpens selection via $\exp$) | **Major KHL-specific need:** `S_t q_t = v_i + \sum_{j \neq i}(k_j^\top q_i) v_j$ always carries linear crowding noise (`W_Intf = 0.791`) | Sharp drop in `N=32..64` associative recall even when `S_t` holds the signal |

### 2.2 Design Requirements for a Valid KHL-Native FFN Replacement
Any serious replacement must satisfy **all five** engineering principles:
1. **Must NOT degrade any of the four functions above** (measured explicitly via real books PPL, crowded `N=32..64` associative recall, and $S_5$ permutation tracking).
2. **Must match or beat `SwiGLU` on BOTH Same-Data (quality per parameter) and Same-Time (wall-clock speed)**—not just parameter count on paper.
3. **Must be CPU-friendly AND GPU-fusible:** Low memory-bandwidth pressure (sparse activation or structured operators) with clean analytical backward passes verified to FP64 central finite differences.
4. **Must be genuinely native to KHL's mathematical ecosystem** (associative retrieval, competitive denoising, state-conditioned computation, structured linear algebra)—not a superficial activation swap (`GELU`/`ReGLU`/`Mish`).
5. **Strictly distinct from Sloane's research line:** Sloane's `v0.4b` FFN is `Givens-CRF` (orthogonal Givens rotations + CRF channel pairing). Debby's FFN candidates remain completely independent clean-room designs.

---

## 3. Five KHL-Native Research Candidate Directions

These five candidates represent genuinely different computational structures. Each targets a different hypothesis about *why* `SwiGLU` is suboptimal inside a `KHL` block.

### Candidate F1 — Sparse Competitive Associative Dictionary (`Top-k` ReLU² / Soft-Boundary Cleanup)
* **Core Computational Structure:** Replace the dense `D_ff` wall with a **large static associative dictionary** of $M$ key-value slots ($K_s \in \mathbb{R}^{M \times D}$, $V_s \in \mathbb{R}^{M \times D}$, e.g. $M = 2 D_{\text{ff}}$) paired with **competitive `Top-k` selection** ($k \ll M$, e.g., $k = 16$–$32$ or block-sparse `G` groups × `Top-r` per group):
  $$z = K_s \tilde{x}_t, \qquad a_m = \frac{\max(0, z_m - z_{(k+1)})^2}{\|\max(0, z - z_{(k+1)})^2\|_2 + \epsilon}, \qquad y_t = x_{\text{mid},t} + V_s^\top a$$
  *(Uses the exact $C^1$-smooth boundary derivative wrt the $(k+1)$-th threshold already FP64-verified in our Phase 5 `Comb-Set-Delta`, [`p5_engine.c:1179–1257`](experiments/phase5_capacity/src/p5_engine.c)!)*
* **Why It Fits KHL:**
  * **Symmetry of Design:** `KHL`'s mixer is a *dynamic* associative memory ($S_t, P_t$); `F1` is a *static* sparse associative memory!
  * **Explicit Lateral Inhibition / Denoising:** Subtracting the $(k+1)$-th threshold $z_{(k+1)}$ acts as competitive lateral inhibition that strips low-amplitude linear crosstalk (`W_Intf`) out of `S_t q_t` before writing back to the residual stream.
  * **CPU Speed Advantage:** Only $k$ columns of $V_s$ are read and accumulated per token—cutting output-projection FLOPs and cache traffic by `M/k` (`4×–16×`), and even further if combined with coarse routing.
* **Primary Risks & Open Questions:**
  * Dead slots (dictionary under-utilization) without mild load-balancing or bias-free unit-norm keys.
  * Key scoring $K_s \tilde{x}_t$ is still $O(M D)$ unless factorized (addressed by `F4`) or block-routed.
  * Does `Top-k` competition hurt smooth gradient flow for dense continuous prose features?

### Candidate F2 — State-Conditioned Low-Rank Bilinear Operator (`KHL-ContextHyperFFN`)
* **Core Computational Structure:** Instead of applying the exact same dense static matrices to every token regardless of what is in working memory, **condition the FFN directly on KHL's persistent layer summary**! Extract a compact state summary $s_t \in \mathbb{R}^{D_s}$ from the mixer (e.g., the layer's context trace $c_t$ + head-level diagnostics `[tr(P_h)/d, ||o_h||]`, **zero extra persistent state bytes**!), and use `(x_t, s_t)` to dynamically compose a bank of $B$ low-rank bilinear experts (rank $r \ll D$):
  $$\alpha_t = \text{softmax}\!\left(W_\alpha [\tilde{x}_t; s_t]\right) \in \Delta^{B-1}, \qquad y_t = x_{\text{mid},t} + \sum_{b=1}^{B} \alpha_{t,b} \, U_b \Big(\phi(V_b \tilde{x}_t) \odot (G_b \tilde{x}_t)\Big)$$
  with optional top-$k_e$ expert sparsity (`k_e = 2` of `B = 8–16`) so active FLOPs are tiny while total parametric knowledge scales with $B$.
* **Why It Fits KHL:**
  * **First Truly Stateful FFN:** A standard Transformer FFN *cannot* know whether the model's working memory is currently empty (`tr(P)/d ≈ 0.9`) or crowded (`tr(P)/d ≈ 0.5`), or what topic regime `c_t` is tracking. `F2` couples working memory directly into feature transformation!
  * **Dynamic Specialization:** Lets the model route "associative retrieval / cleanup" tokens to different low-rank operators than "grammar / syntax" tokens, directly addressing the prose-vs-passcode trade-off seen in Phases 5–6!
* **Primary Risks & Open Questions:**
  * Can a low-rank bank ($B \times 3 D r$) match full-rank `SwiGLU` on raw vocabulary memorization, or does low-rank bottleneck high-entropy rare tokens?
  * Does conditioning on $s_t$ leak extra BPTT pathways that complicate optimization?

### Candidate F3 — Proximal Sparse-Coding / Energy-Minimization Cleanup Block (`LISTA-FFN`)
* **Core Computational Structure:** Formulate the FFN not as an arbitrary 2-layer MLP, but as **1–2 unrolled proximal-gradient (LISTA / iterative shrinkage-thresholding) steps** solving a MAP sparse-denoising objective on KHL's noisy linear readout:
  $$\min_{a \in \mathbb{R}^M} \; \frac{1}{2}\|\tilde{x}_t - W_{\text{dec}} a\|_2^2 + \sum_{m=1}^M \theta_m |a_m|$$
  With learned step/encoder $W_{\text{enc}}$, lateral inhibition Gram matrix $G = I - \eta W_{\text{dec}}^\top W_{\text{dec}}$ (or factored low-rank lateral inhibition $W_{\text{dec}}^\top (W_{\text{dec}} a^{(1)})$ to stay $O(M D)$!), and smooth shrinkage $\mathcal{S}_\theta(u) = \text{sign}(u)\,\text{softplus}(|u| - \theta)$:
  $$a^{(1)} = \mathcal{S}_{\theta_1}(W_{\text{enc}} \tilde{x}_t), \qquad a^{(2)} = \mathcal{S}_{\theta_2}\!\Big(a^{(1)} + W_{\text{enc}}(\tilde{x}_t - W_{\text{dec}} a^{(1)})\Big), \qquad y_t = x_{\text{mid},t} + W_{\text{dec}} a^{(2)}$$
* **Why It Fits KHL:**
  * **Exact Statistical Mate to Kalman-RLS:** KHL's sequence mixer performs online recursive least-squares estimation of a linear associative store; `F3` performs **sparse MAP inference (explaining-away)** on its output! When `S_t q_t = v_i + 0.25 v_j + 0.15 v_k`, step 1 detects $v_i$, subtracts $W_{\text{dec}} a^{(1)}$ from the residual, and step 2 cancels the cross-talk explanation!
  * **Weight Tying Efficiency:** Sharing $W_{\text{dec}}$ across iterations gives 2-step iterative nonlinear refinement with **only `2 D M` parameters** (33% fewer params per unit width than `SwiGLU`'s `3 D D_ff`!).
* **Primary Risks & Open Questions:**
  * Unrolling 2 steps doubles FLOPs unless $a^{(1)}$ is sparse (`Top-k` active support so $W_{\text{dec}} a^{(1)}$ only touches $k$ columns — fusing `F1 + F3`!).
  * Does tying $W_{\text{enc}} / W_{\text{dec}}$ restrict asymmetric input→output transformations needed for next-token prediction (where the input token and output token live in different subspaces)? *(Test both tied and untied $W_{\text{out}}$!)*

### Candidate F4 — Product-Key / Subspace-Factored Static Associative Memory (`PK-KHL-FFN`)
* **Core Computational Structure:** Decouple **memory parameter capacity** from **per-token FLOPs** using Cartesian product keys (Lample et al. 2019, adapted cleanly for CPU-fast associative lookup): split $\tilde{x}_t$ via two small projections into sub-queries $q^{(1)}, q^{(2)} \in \mathbb{R}^{d_k}$, score against two tiny sub-codebooks of size $m$ (`2 m d_k` FLOPs, e.g., $m = 32 \Rightarrow M = m^2 = 1,024$ virtual slots for only `64` dot products!), select the `Top-k` composite indices $(i, j)$ from the top-$\sqrt{k}$ sub-keys, and read out only $k$ sparse value vectors $V[i \cdot m + j] \in \mathbb{R}^D$ (optionally modulated by a small parallel dense linear/bilinear residual branch for smooth interpolation).
* **Why It Fits KHL:**
  * **Breaks the Dense-FFN CPU Wall:** At `100M` params, `SwiGLU` must stream `4.7M` weights/layer from RAM for EVERY single token. `PK-KHL-FFN` can hold the exact same `4.7M` static factual parameters per layer while reading only `k = 16–32` value rows (**`>30×` less memory bandwidth per token on CPU!**).
  * **Direct Solution to KHL's Capacity Split:** Offloads static factual associations into a huge sub-linear-FLOP product-key table so KHL's `17–99 KB` dynamic $(S_t, P_t)$ state is reserved strictly for *in-context* dynamic working memory!
* **Primary Risks & Open Questions:**
  * Pure product-key tables excel at discrete factual lookup but can underperform dense FFNs on smooth syntactic/compositional blending—likely needs a small dense bilinear core (`25%` width) alongside the product-key table.
  * Sub-key gradients are sparse and can suffer from codebook collapse without batch-norm/RMSNorm on sub-queries and multi-head product codebooks.

### Candidate F5 — Structured Algebraic Bilinear-Polynomial Channel Mixer (`PolyMix-FFN`)
* **Core Computational Structure:** Replace `SiLU`-based dense expansion with a **structured degree-2 multiplicative algebra** across channel groups (block-factored / Monarch-structured projections $A, B$ plus cross-group Hadamard products with strict norm stabilization):
  $$u = \text{Norm}(A_1 \tilde{x}_t), \quad v = \text{Norm}(B_1 \tilde{x}_t), \quad h = \text{Shuffle}(u \odot v), \quad y_t = x_{\text{mid},t} + C_2 h$$
  where $A_1, B_1, C_2$ are block-diagonal + cross-block butterfly/Monarch matrices (costing $O(D \sqrt{D})$ or $O(D \log D)$ FLOPs instead of $O(D^2)$), completely eliminating transcendental activations (`expf`/`SiLU`) in favor of pure FMA polynomial interactions.
* **Why It Fits KHL:**
  * **Zero-Transcendental Hardware Fusion:** Every operation is pure AVX-512 / Tensor-Core FMA, matching KHL's algebraic kernel style and giving maximum Same-Time throughput at `10M–100M` scales.
  * **Explicit Cross-Head Interaction:** Block structure aligns directly with KHL's `H` heads, and `Shuffle(u ⊙ v)` forces explicit quadratic cross-head mixing without a full `D × D_ff` dense matrix.
* **Primary Risks & Open Questions:**
  * Without high-dimensional sparse thresholding (`F1`/`F3`), pure low-degree polynomials may struggle with sharp discrete fact separation and linear-readout denoising (`N=64` passcodes).
  * Norm clamping is critical to prevent quadratic gradient explosions over deep stacks (`L ≥ 12`).

---

## 4. Candidate Comparison Matrix

| Candidate | Core Mechanism | Static Knowledge Capacity | KHL Linear-Readout Denoising | State-Aware? | CPU Active FLOPs (vs. `SwiGLU`) | GPU Parallelizability | Biggest Risk to Falsify |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SwiGLU`** *(Control)* | Dense 3-matrix gated MLP | High (proven) | Moderate (implicit) | No | `1.0×` (baseline) | High (GEMMs) | `61%` param/FLOP wall; stateless |
| **`F1` Sparse-Dict** | `Top-k` `ReLU²` competitive dictionary | High | **Very High** (lateral inhibition) | Optional | `0.3×–0.6×` (output sparse) | Medium-High (gather/scatter) | Dead slots; scoring still $O(M D)$ |
| **`F2` ContextHyper** | State-routed low-rank bilinear experts | Medium-High | High (adaptive routing) | **Yes** (`c_t, P_t`) | `0.4×–0.7×` (top-$k_e$ experts) | High (batched GEMM) | Low-rank vocabulary bottleneck |
| **`F3` LISTA-Cleanup** | 1–2 step proximal sparse coding | Medium-High | **Very High** (explaining-away) | Optional | `0.5×–1.2×` (sparse-step) | High (dense/sparse) | 2-step latency & tied-weight bias |
| **`F4` Product-Key** | $m \times m$ Cartesian static memory (+ small dense core) | **Very High** | High (sharp discrete lookup) | No | **`0.15×–0.35×`** (sub-linear!) | Medium (index gather) | Weak smooth interpolation; codebook collapse |
| **`F5` PolyMix** | Monarch/butterfly quadratic algebra (no `exp`) | Medium | Low-Moderate | No | **`0.25×–0.50×`** | **Very High** | Weak discrete recall; norm stability |

---

## 5. Five Core Mathematical Questions to Resolve Before Coding Heavy Models

1. **Q-FFN-1 (Denoising vs. World Knowledge):** In `KHL-v3`, how much of `SwiGLU`'s measured value is *static world knowledge* (only visible on real books) versus *online linear-readout denoising* (visible on synthetic held-out `N=32..64` passcodes where zero world knowledge is needed)? *(Directly answered by Stage 0 ablation below!)*
2. **Q-FFN-2 (Optimal Sparsity Ratio $k/M$ for Superposition Denoising):** Given a crowded `KHL` readout $o_t = v_i + \epsilon$ with `erank(S) ≈ 8.4–13.5` and cross-fact margin `~3.0`, what active sparsity $k/M$ maximizes SNR recovery without causing dead dictionary atoms or losing smooth prose perplexity?
3. **Q-FFN-3 (Does Conditioning the FFN on KHL's State `c_t / tr(P)` Add Non-Redundant Information?):** Since `x_mid = x_in + seq_out` already contains `S_t q_t`, does explicitly passing persistent state diagnostics (`c_t`, `tr(P_h)/d`, `||S_h||_F`) to `F2` yield measurable PPL or `N=64` gain over conditioning on `x_mid` alone?
4. **Q-FFN-4 (Parameter-to-FLOP Decoupling Law on CPU):** In `F4` (`Product-Key + small dense core`), what is the Pareto-optimal split between dense bilinear FLOPs (say `25%–35%` of `SwiGLU`) and sparse product-key slots (`65%–75%` of parameters) that matches or beats `100%` dense `SwiGLU` on Same-Data while running `2×` faster on Same-Time CPU?
5. **Q-FFN-5 (Can `F1` / `F3` Lateral Inhibition Fix KHL's Value-Overlap Weakness `C3b`?):** Remember Workstream 2 Gap `W2`: Kalman $P_t$ whitens keys (`C2: -3.9 pp`) but leaves shared values (`C3b: -13.7 pp`) unprotected. Does placing competitive `Top-k` or `LISTA` cleanup right after `KHL` close the `C3b` value-overlap gap?

---

## 6. Proposed Staged Experimental Roadmap (Strictly Falsifiable)

Every stage below uses **matched parameters, 3 seeds, 100% FP64 central-difference gradcheck, Same-Data + Same-Time evaluation, and pre-registered kill criteria**—while keeping Phase 7A / 10M frozen baselines untouched.

### Stage 0 — FFN Necessity & Role-Attribution Diagnostic *(Fast: ~10 min CPU)*
* **Experiment:** Inside `KHL-v3` and `RoPE-Transformer` (`1M` books + Phase 7B `N=4..64` passcodes + $S_5$ Shell Game), sweep `SwiGLU` width across **`100%`, `50%`, `25%`, and `0%` (removed)**, 3 seeds each.
* **What it measures:** The exact slope of degradation on (a) real-book PPL (world knowledge), (b) `N=32/64` held-out passcodes (linear-readout denoising), and (c) $S_5$ swaps (nonlinear gate synthesis)—proving empirically *which* of the four jobs KHL depends on most!

### Stage 1 — Clean-Room 5-Way FFN Replacement Shootout (`F1..F5` vs. `SwiGLU` inside `KHL-v3`)
* **Protocol:** Swap **ONLY** the FFN inside untouched `KHL-v3 (d=16)` (`1M` real books Same-Data & Same-Time + Phase 7B `N=32/64` & `C3b` value-overlap + $S_5$ Shell Game, 3 seeds, 100% FP64 gradcheck for all 5 candidates).
* **Pre-Registered Pass / Kill Marks (vs. matched-param `KHL-v3 + SwiGLU`):**
  * **PASS (advance to Stage 2):** Either (a) beats `SwiGLU` on Same-Data 1M books (`≤ -1.0` PPL, `3/3` seeds) without regressing Same-Time or `N=64` recall, **OR** (b) ties `SwiGLU` on Same-Data (`≤ +0.5` PPL) while beating `SwiGLU` on Same-Time CPU (`≤ -3.0` PPL via sparse/structured speedup) **AND** improving `N=64` / `C3b` recall!
  * **KILL (honestly falsify & archive):** Any candidate that loses both Same-Data (`> +1.5` PPL) and Same-Time, or collapses on `N=64` / $S_5$.

### Stage 2 — Holistic KHL-v4+ Block Integration (Sequence-Mixer Gap Fixes + Surviving FFN)
* Combine **only empirically verified winners**:
  1. Validated sequence-mixer upgrades from Workstream 1 & 2 (`low_tau` / `split_tau` if Phase 7C passes; `W_bind → causal depthwise conv` if W1 passes; `+head_RMSNorm + output_gate` if W3 passes).
  2. Top `1–2` surviving KHL-native FFN candidates from Stage 1 (plus a hybrid `F1+F4` sparse product-key cleanup if both show complementary wins).
* Benchmark on `1M` books (`L_train = 128` AND `L_train = 512` with real-vs-shuffled `4×` causal prefix check), Phase 7B `N=4..128` + `L=8K`, and $S_5$ Shell Game.

### Stage 3 — `10M` Multi-Seed GPU Tournament & Custom Kernel Target Selection
* Only after Stage 2 beats `KHL-v3 (SwiGLU)` across 3 seeds, add the winning `KHL + Native-FFN` block as a **new named entry** in the `10M` Colab GPU tournament (alongside the untouched `RoPE`, `Sloane`, and frozen `KHL-v3 (SwiGLU)` anchors across 5–10 seeds and all 6 evaluation areas).
* **Custom CPU (AVX-512) & GPU (Triton/CUDA) fused kernels** are written *only* after Stage 3 locks in the winning full-block team—combining chunkwise-WY `KHL` (Gap `W8`) with the winning sparse/structured FFN!
