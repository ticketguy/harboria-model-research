# Five Promising Mathematical Hypotheses

**Deliverable 4 of 7.** These are research hypotheses, not established results. Each states a prediction precise enough to falsify, the existing evidence it builds on, and the cheapest test. They are intentionally heterogeneous: H1–H3 concern architecture and memory, H4 concerns representation, H5 concerns learning.

---

## H1 — The State–Recall Complementarity Hypothesis

**Status:** H (extends an established information-theoretic limitation into an architectural phase diagram).

### Statement

For a causal decoder with a fixed $m$-bit recurrent state and no growing memory, exact recall of an arbitrary sequence of $N$ symbols from alphabet $\mathcal{V}$ is impossible once $N \log_2|\mathcal{V}| > m$; performance on exact-recall tasks therefore undergoes a sharp transition controlled by **state bits**, not parameter count. Adding a content-addressable memory with $M$ addressable slots removes this state bottleneck at $O(1)$ per-token state cost, so the recall capacity of a hybrid is governed by $M$ (and addressing quality), while its per-token compute remains bounded. Consequently, at fixed training compute, the best language model is the one that allocates capacity optimally between a small recurrent state (for local integration) and an addressable memory (for exact recall), and pure fixed-state architectures will show a recall cliff that worsens with context length.

### Formal sketch

Consider the copy task: input $x_1,\dots,x_N \in \mathcal{V}$, output $y_t = x_t$ after a delay of one or more steps. If the decoder's only memory of the past is a state $s_t$ taking at most $2^m$ values, then to reproduce all $|\mathcal{V}|^N$ possible inputs, the map from prefix to state must be injective on prefixes that share the same most recent token; hence $2^m \ge |\mathcal{V}|^{N-1}$ and $m \ge (N-1)\log_2|\mathcal{V}|$. A KV cache for a Transformer stores $\Theta(N d)$ values; a linear-recurrent/SSM model stores $O(d^2)$ or $O(d N_{\text{head}})$ state independent of $N$. A hybrid with $M$ memory slots stores $\Theta(M d)$ values but retrieves with $O(1)$ state.

The empirical hypothesis is not the impossibility bound (which is a counting argument, conditional on exact recall) but the **phase-diagram claim**: recall accuracy as a function of $(m, M)$ follows a threshold curve $M^* = f(m, N, \text{key statistics})$, and a small $M$ plus a small $m$ can match a large $m$ or full attention on language-like recall tasks at much lower per-token state cost.

### What is already known

- Copying lower bounds for fixed-state SSMs: Jelassi et al. (2024). [P/E]
- Pure Mamba variants lag Transformer++ on copying/in-context learning at 8B; hybrid Mamba-2 + attention matches: Waleffe et al. (2024). [P]
- Delta-rule/linear-attention models trade recall for constant state; adding a small attention window recovers much recall (Based; Arora et al. 2024). [P]

### Predictions

1. On a key–value recall task with $N$ random items, accuracy for a fixed-state model drops sharply when $N \log_2|\mathcal{V}|$ exceeds a constant times $m$.
2. A hybrid with fixed $m$ and growing $M$ improves recall as a power law in $M$, not in parameter count.
3. At matched bytes of state and matched decode FLOPs, an explicit-memory hybrid beats a wider fixed-state model on recall; the gap grows with $N$.
4. On natural language, the benefit of external memory is largest for copying, exact citation, and rare-fact tasks, and smaller for local syntax.

### Falsification

- Find a fixed-state model with $m$ independent of $N$ that achieves exact recall on arbitrary sequences (would contradict the counting bound only if the state is not actually fixed-width; a practical counterexample would require a different output mechanism such as external tools).
- Show empirically that recall on realistic language saturates at a state width far below Transformer quality and that adding memory gives no gain at matched bytes and compute.
- Show that a pure fixed-state model matches a hybrid on copying/induction at $\ge 3$ scales and long contexts; this would refute the practical, though not the worst-case, part of the hypothesis.

### Cheapest test

Experiment E1/E2 in [05_minimal_experiments.md](05_minimal_experiments.md): a synthetic recall phase diagram over state width $m \in \{64, 128, 256, 512\}$ and memory slots $M \in \{10^2, \dots, 10^5\}$, plus a small language-model comparison. No large training run is needed to see the threshold.

---

## H2 — The Delta-Rule Interference Hypothesis

**Status:** H (supported by existing DeltaNet and fast-weight literature; the coherence-dependent prediction is the new part).

### Statement

For online associative memory with unit-norm keys and values, the error-correcting delta rule

$$
W_t = W_{t-1} + \eta_t \left(v_t - W_{t-1} k_t\right) \frac{k_t^\top}{\varepsilon + \|k_t\|^2}
$$

achieves a better capacity–interference frontier than additive Hebbian storage ($W_t = W_{t-1} + v_t k_t^\top$) whenever keys are correlated, and the advantage grows with key coherence $\mu = \max_{i\ne j}|k_i^\top k_j|$. A preconditioned (RLS-like) update on a low-dimensional subspace can capture most of the remaining gap at $O(d r)$ state rather than $O(d^2)$, making it viable for CPU-first layers.

### Formal sketch

Let $K = [k_1,\dots,k_N] \in \mathbb{R}^{d\times N}$ and $V = [v_1,\dots,v_N]$. The minimum-Frobenius-norm linear memory solving $WK = V$ is $W^\star = V K^+$. Additive storage gives $W_{\text{add}} = VK^\top$, whose retrieval error on key $k_j$ is $W_{\text{add}} k_j - v_j = \sum_{i\ne j} v_i (k_i^\top k_j)$ — cross-talk grows linearly with coherence and load. The delta rule is stochastic gradient descent on $\sum_i \|W k_i - v_i\|^2$ with step $\eta$; with $\eta=1$ and orthonormal keys it reaches the exact solution in one pass; for correlated keys, repeated passes converge to the least-squares solution with error governed by the residual $(I - KK^+)$. RLS maintains $P_t = (K_t K_t^\top + \lambda I)^{-1}$ and reaches the exact regularized solution in one pass.

**Prediction:** for a fixed state dimension $d$ and number of stored pairs $N$, the recall error ordering is
$$
\text{RLS} \;\preceq\; \text{delta rule} \;\preceq\; \text{additive linear attention},
$$
with the gaps increasing in coherence $\mu$ and in $N/d$. A rank-$r$ preconditioner should recover a predictable fraction of the RLS gap. In a sequence model, this should manifest as lower perplexity on copy/induction tasks and better retention under overwrites.

### What is already known

- DeltaNet and gated delta-rule models demonstrate that error-correcting fast weights can be trained in parallel and are competitive with linear attention. [P]
- Linear attention is the additive special case; standard online learning theory predicts the interference behaviour described above. [E]
- Gating is needed to forget obsolete associations; the delta rule alone does not solve non-stationarity. [P]

### Falsification

- Across a coherence sweep ($\mu \in [0, 0.9]$) at fixed $d$, $N$, and per-token FLOPs, the delta rule shows no recall advantage over additive memory on synthetic data, or the advantage does not translate to language-model loss.
- A cheap low-rank preconditioner cannot recover any meaningful fraction of RLS, making the practical update too expensive for the benefit.
- Test-time gradient descent on the same memory state (which can use more compute) dominates all fixed update rules at equal wall-clock, reducing the appeal of analytic rules.

### Cheapest test

Experiment E2: $d=64$–$256$, $N=64$–$1024$, store/retrieve and overwrite synthetic key–value pairs with controlled coherence; compare additive, delta, RLS, gated delta, and a small gradient-trained fast-weight layer. Runtime-minutes on CPU.

---

## H3 — The Compute–Knowledge Factorisation Hypothesis

**Status:** H/S (a scaling hypothesis motivated by MoE, product keys, and CPU bandwidth economics).

### Statement

Language modelling has two separable scaling demands: **computation** (composition, syntax, reasoning) and **knowledge capacity** (long-tail facts, names, idioms). A dense model ties them together: every token touches every parameter. A factorised model with active compute $C$ and addressable knowledge memory $K$ can push $K/C \gg 1$ via sparse routing or lookup. On a CPU, where decode is bandwidth-bound, the optimal architecture at fixed RAM, latency, and quality has a larger memory-to-compute ratio than a dense model, and its quality–latency Pareto frontier dominates dense scaling once routing accuracy exceeds a threshold. The benefit is predicted to be largest for long-tail knowledge and smallest for algorithmic/compositional tasks, which are compute-limited.

### Formal sketch

Let model quality (negative loss) be a function $Q(C, K)$ with diminishing returns, where $C$ is active compute per token and $K$ is stored knowledge capacity. Dense scaling enforces $C = \alpha K$ (all weights active). A factorised model has $C = g(K)$ with $g(K) \ll K$ (e.g., $C \propto \sqrt{K}$ for product keys or $C \propto k$ for top-$k$ expert routing), plus a routing overhead and a routing-error penalty $E_{\text{route}}(K, D)$. The hypothesis is that for language data with a heavy-tailed fact distribution (Feldman 2020), the marginal quality return to $K$ is positive and large while the marginal return to $C$ in the knowledge regime is smaller, so the constrained optimum under a CPU latency budget lies at high $K/C$.

A simple analytical form to fit:

$$
\mathcal{L}(C, K) = A C^{-\alpha} + B K^{-\beta} + L_\infty + \lambda\,\mathbb{E}[\text{bytes streamed per token}],
$$

with the constraint that routing error increases with $K$ if the router is small. The test is whether $\beta$ is large enough, and routing error small enough, for the factorised model to win.

**Predictions**

1. At matched training FLOPs, MoE/product-key models outperform dense models on rare-fact and entity-heavy evaluation, with smaller or no gains on syntax and arithmetic.
2. At matched CPU decode latency and RAM, a sparse model with 4–16× more stored parameters but similar active bytes outperforms a dense model after sufficient training.
3. The gain grows with model scale until router error or memory random access dominates; an inverted-U may appear at very large $K/C$ on small data.
4. Dense low-bit models remain the strongest baseline at very small scale (<10M parameters) because routing overhead and underfitting dominate.

### What is already known

- MoE scales total parameters far beyond active parameters and matches dense quality at much lower training compute per active parameter (Switch Transformer, DeepSeek-V3). [P]
- Product-key memory layers increase capacity per FLOP in language models (Lample et al. 2019). [P]
- Long-tail distributions require memorization (Feldman 2020); retrieval helps rare facts (kNN-LM, RETRO). [P/E]
- CPU decode is memory-bandwidth-bound; random access can erase nominal FLOP savings (engineering fact; see ASI roofline as one example). [E/P]

### Falsification

- At matched active bytes and measured CPU latency, sparse models underperform dense low-bit models across at least three sizes and two data regimes, with routing overhead included.
- Quality gains are uniform across all token types rather than concentrated in long-tail knowledge, suggesting no special capacity decoupling.
- Router error grows with $K$, so adding memory beyond a modest ratio yields no quality gain.

### Cheapest test

Experiment E4: dense vs block-sparse vs MoE (4–16 experts) vs product-key FFN at 2–20M parameters, matched active bytes and latency, on a corpus with both frequent and rare entities (or a synthetic long-tail fact corpus). A CPU roofline (E0) precedes it.

---

## H4 — The Sparse-VSA Capacity Hypothesis

**Status:** H/S (speculative; grounded in concentration-of-measure and existing sparse VSA work, but the specific operating-point claim is untested).

### Statement

Sparse high-dimensional codes with activity $k = pD$ ($p$ small) in dimension $D$ offer a better bundle-capacity-per-bit than dense $\pm1$ codes when decoding is by thresholded inner product or a fixed cleanup associative memory, for activity in a window $k \asymp \sqrt{D}$ to $D/\log D$. Binding via XOR/intersection preserves sparsity well enough that depth-2 role–filler structures remain decodable at loads where dense codes are noise-dominated. Therefore a VSA module using sparse codes will show a measurable systematic-generalization advantage on variable-binding tasks at matched bit budget, even if dense VSA does not.

### Formal sketch

Dense random $\pm1$ codes: number of near-orthogonal codewords is exponential in $D$, but for a bundle of $n$ codewords the inner product with a target constituent has mean $D$ and noise standard deviation $\sqrt{nD}$; the margin grows as $\sqrt{D/n}$, so reliable recall requires $n = O(D/\log(\text{codebook size}))$ roughly.

Sparse codes with $k$ ones: the probability that two independent supports overlap is $\approx k^2/D$. The number of distinct supports is $\binom{D}{k} \approx \exp(D H(p))$, where $H$ is binary entropy. The key question is not the total number of codewords but the **decodable bundle load** under a fixed decoder and error tolerance. Sparse codes reduce pairwise overlap variance and make thresholded decoding robust for small $p$; however, binding by intersection shrinks the support, so deep binding loses signal unless representations are expanded or roles are permuted. The hypothesis asserts a non-empty operating window exists where sparse wins per bit for depth-2 structures.

A concrete prediction to test: let $p = k/D \in \{0.01, 0.05, 0.1, 0.2, 0.5\}$ and $D \in \{2^{12}, 2^{14}, 2^{16}\}$. Measure clean-recall probability after bundling $n$ role–filler bindings and after unbinding/cleanup. There should be an interior optimum $p^*(D)$ that minimizes bits per stored binding at 99% reliability, and it should beat dense $\pm1$ codes at the same $D$ and decoder.

### What is already known

- Sparse VSA and sparse block codes are studied as ways to improve capacity/interpretability, but results are scattered and often at small $D$. [P]
- Resonator networks can factor composite dense VSA vectors with iterative dynamics. [P]
- Sparse coding is efficient for natural-image statistics (Olshausen & Field 1996), which is suggestive but not evidence for VSA capacity. [P]

### Falsification

- Controlled capacity sweeps show dense codes match or beat sparse codes per bit at every activity and depth once the decoder is given the same compute.
- Depth-2 binding collapses before useful loads for all tested $p$; resonator cleanup cannot recover factors.
- Any VSA advantage disappears in a language-model hybrid once the encoder is gradient-trained, implying VSA's benefit was the fixed random features, not the algebra.

### Cheapest test

Experiment E5: capacity curve plus a small variable-binding benchmark with matched bit budgets; no large training required for the capacity part.

---

## H5 — The Local-Learning Scaling-Gap Hypothesis

**Status:** H (theoretically motivated; current empirical evidence is at small scale, mostly vision).

### Statement

For energy-based / predictive-coding networks with contractive inference dynamics, the relative gradient error of local updates decays geometrically with the number of inference steps $T$: $\|\Delta\theta_{\text{local}} - \Delta\theta_{\text{BP}}\| / \|\Delta\theta_{\text{BP}}\| \le C \rho^T$ for some $\rho < 1$ that depends on the network's Jacobian. If the per-step cost is lower than backprop's memory movement (no activation storage, layer-parallel updates), then there exists a regime—memory-bound CPU training of moderate-width networks—where local learning reaches the same loss at lower wall-clock despite higher FLOPs. The hypothesis predicts this regime exists and widens with better energy parameterisations; it does **not** claim local learning matches backprop at all scales.

### Formal sketch

In predictive coding (Rao & Ballard 1999; Whittington & Bogacz 2017), inference minimises free energy $F(\theta, x)$ over latent states; at the fixed point, the local update $\Delta\theta \propto -\partial F/\partial\theta$ equals the backprop gradient for a linear-Gaussian hierarchy. With $T$ iterations from a warm start, the residual is bounded by $\rho^T$ times the initial error if the inference dynamics are contractive with factor $\rho$. Equilibrium propagation (Scellier & Bengio 2017) similarly approximates the gradient of an energy with a finite difference between free and clamped states; the bias shrinks with the perturbation size and settling accuracy.

The cost model: backprop costs one forward + one backward pass with stored activations (memory traffic $M_{\text{BP}}$). Local learning costs $T$ settling passes with no activation graph (memory traffic $T \cdot M_{\text{PC}}$). It wins in wall-clock if $T \cdot M_{\text{PC}} < M_{\text{BP}}$ at a given accuracy. On a CPU with small caches, avoiding activation storage can matter; on a GPU with high bandwidth, less so.

**Predictions**

1. Gradient cosine similarity between local update and backprop increases monotonically with $T$ and approaches 1 for contractive networks.
2. The $T$ required for a fixed gradient error is independent of width, or grows slowly, for well-conditioned energy functions.
3. At matched loss on a small CPU training task, PC with small $T$ has lower peak memory and can be faster in wall-clock than backprop for memory-bound widths, but is slower for compute-bound widths.
4. The gap in final loss at fixed FLOPs grows with depth if $\rho$ approaches 1; architectures that keep $\rho$ bounded are essential.

### What is already known

- Predictive coding approximates backprop under linear-Gaussian assumptions and performs competitively on small classification tasks (Whittington & Bogacz 2017; Millidge et al. 2022). [P]
- Equilibrium propagation scales to deep convnets on small benchmarks with reduced bias (Laborieux et al. 2021). [P]
- Feedback alignment fails to scale to ImageNet in careful comparisons (Bartunov et al. 2018); local-loss methods scale further but retain backprop inside layers. [P]
- No local rule has been demonstrated on language at foundation scale. [Survey observation]

### Falsification

- In a depth (2–16) and width scaling sweep on a token-prediction task, the loss gap to backprop remains constant or grows, not shrinks.
- The inference-step cost $T$ needed for stable training grows with depth/width so that wall-clock at equal loss is always worse than backprop on CPU.
- Gradient alignment fails to approach backprop even for shallow contractive networks, implying the fixed-point equivalence is too fragile to use.

### Cheapest test

Experiment E7: same architecture family (small MLP and small sequence model), backprop vs predictive coding vs direct feedback alignment, depth/width grid, measuring loss, gradient cosine, peak memory, and wall-clock to target loss on CPU. The code complexity is moderate; one week of work can produce a decisive negative result.

---

## How the hypotheses relate

- **H1 and H2 are complementary:** H1 says recall needs addressable memory; H2 says how to write that memory cheaply. Together they specify the memory subsystem of the candidate hybrid.
- **H3 is the scaling economics** that justify sparse capacity on CPU; it can be tested independently of the exact memory update rule.
- **H4 is a representation bet** that only matters if VSA-style binding proves useful; it should not block H1–H3.
- **H5 is a training-rule bet** that is orthogonal to architecture; it should be probed in parallel with a hard kill criterion.

**Recommended order:** H1 → H2 → H3 → H5 → H4. The first three directly determine the backbone and memory layers. H5 has a high chance of a clean negative result. H4 is the most speculative and least connected to language evidence.
