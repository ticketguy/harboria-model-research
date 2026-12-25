# Ten Unanswered Research Questions

**Deliverable 3 of 7.** These are questions the literature does not settle, ordered by how much their answer would change the architecture decision. Each entry separates what is known, why the question is open, and the observation that would resolve it.

---

## Q1. What is the minimum state and memory required for Transformer-level associative recall in a fixed-compute decoder?

**Why it matters.** This is the single biggest fork in the road: if a fixed-size state of practical width can match attention on recall, pure recurrent architectures become viable; if not, every strong decoder needs growing or content-addressable memory.

**What is known.** Transformers can copy arbitrary sequences; fixed-state SSMs have a provable copying limitation (Jelassi et al. 2024), and pure Mamba variants lag Transformer++ on copying/in-context learning at 8B (Waleffe et al. 2024). Delta-rule memory improves recall over additive linear attention, but capacity still scales with state width. [E/P]

**What is unresolved.** The bound is worst-case and asymptotic. Language does not require exact copying of arbitrary random strings, and practical models operate far below worst-case. We do not know the empirical state-size/recall curve for real language, nor how much of recall can be offloaded to a sparse external memory without losing in-context learning.

**What would answer it.** A joint scaling study varying state width $m$, memory slots $M$, and attention layer count on a battery of exact-recall, induction, and natural-language tasks at multiple model sizes, with fits to a capacity law. The key output is a phase diagram of recall versus (state bits, memory bits, attention bits).

---

## Q2. Which online memory-write rule is optimal under correlated, non-stationary keys?

**Why it matters.** The delta rule is an elegant error-correcting update, but real language keys are correlated, drift over domains, and include redundant and conflicting facts. The write rule determines interference, forgetting, and capacity.

**What is known.** For orthogonal keys, additive Hebbian and delta rules are exact. For correlated keys, the delta rule reduces interference compared with additive accumulation; RLS is the exact least-squares solution; attention with a KV cache stores all past pairs without updating a compressed weight matrix. Empirical comparisons across coherence and non-stationarity are scarce. [E/P]

**What is unresolved.** The optimal trade-off among memory state $O(d^2)$, update compute, forgetting of old facts, and robustness to correlated keys. Whether a low-rank preconditioner can approximate RLS at CPU-friendly cost is unknown. How to learn *what* to write (salience) end-to-end is open.

**What would answer it.** A controlled write-rule ablation (Hebbian, delta, RLS, gated delta, explicit KV cache) across a key-coherence sweep and a distribution-shift sequence, at fixed state bytes and compute, on both synthetic recall and small language modelling. Predictive test: H2 in [04_mathematical_hypotheses.md](04_mathematical_hypotheses.md).

---

## Q3. Can sparse/structured knowledge memory beat dense scaling at matched CPU bytes and latency, not just matched FLOPs?

**Why it matters.** CPU inference is memory-bandwidth-bound. Sparse capacity only matters if the active bytes and real latency are lower at equal quality.

**What is known.** MoE and product-key memory improve quality per active FLOP at scale; pruning and low-bit quantization reduce storage; block-sparse and structured matrices are kernel-friendly. Unstructured sparsity generally does not speed up CPUs. [P/E]

**What is unresolved.** The CPU Pareto frontier across (dense int8, dense int4, block-sparse, MoE with small expert count, product-key layers, external RAM lookup) has not been mapped under one harness. Whether sparse models train as sample-efficiently as dense models from scratch at small CPU scale is unclear; most evidence is at large compute or is post-hoc compression.

**What would answer it.** A kernel-level roofline in C11 for each representation at layer sizes 512–4096, followed by small-LM training curves at matched active bytes and wall-clock. If dense int8 dominates every sparse variant at 1–50M parameters, sparse memory is a large-scale-only lever and should be deprioritised for the CPU-first phase.

---

## Q4. Does the optimal attention fraction in a hybrid shrink, stay constant, or grow with scale?

**Why it matters.** If a small fixed number of attention layers suffices at all scales, hybrid architectures win decisively on CPU and long-context memory. If the required attention fraction grows, hybrids only postpone the quadratic cost.

**What is known.** Hybrids at ≤~14B report competitive results with a minority of attention layers (Jamba, Griffin, Samba, Zamba, Based). At 8B, Mamba-2 + attention + MLP matches Transformer++ while pure Mamba lags (Waleffe et al. 2024). [P]

**What is unresolved.** Almost all evidence is at one or two scales and selected benchmarks. There is no fitted scaling law for the attention fraction, and no theory predicting whether recurrent state can absorb more of the recall workload as width grows. Confounders include training tokens, data quality, and kernel efficiency.

**What would answer it.** A pre-registered sweep over attention fraction (0%, 8%, 17%, 25%, 33%, 100%) at four model sizes with matched tokens and tuned learning rates, fitting both loss-vs-compute and recall-vs-scale curves. The answer directly determines the backbone design space.

---

## Q5. Can a local or energy-based learning rule match backpropagation's scaling exponent on sequence tasks?

**Why it matters.** A CPU-first programme could benefit enormously from training rules that avoid storing activations, allow layer parallelism, or support continual learning. But adopting a weaker learning rule would cap the entire effort.

**What is known.** Predictive coding approximates backprop under linear-Gaussian conditions; equilibrium propagation approaches backprop with small step sizes; feedback alignment and forward-forward lag on deep vision tasks; none has been demonstrated on language at foundation scale. [P]

**What is unresolved.** Whether the gap is a constant factor, a worse scaling exponent, or an artifact of architectures built for backprop. The wall-clock trade-off is unknown: local rules may use more FLOPs but less memory movement, which could matter on CPU. Test-time training is backprop at inference and does not answer the question. [H]

**What would answer it.** A depth and width scaling study for one strong local rule (predictive coding or equilibrium propagation) versus backprop on identical architectures and token-prediction tasks, measuring loss vs parameters, loss vs wall-clock, gradient alignment, and inference-step cost. If the gap grows with depth, the rule is not on a foundation path. Predictive test: H5 in [04_mathematical_hypotheses.md](04_mathematical_hypotheses.md).

---

## Q6. Is there a compositional binding operator with both high capacity and trainable decoding?

**Why it matters.** Systematic generalization—understanding "the cat chased the dog" implies "the dog was chased by the cat"—remains weak in neural models. VSA offers an explicit binding algebra, but capacity and learning are unsolved.

**What is known.** VSA/HRR binding supports role–filler structure and short-sequence encoding at small scale; sparse codes and resonator networks improve factoring; deep binding accumulates noise; no competitive open-vocabulary language model exists. [P/E]

**What is unresolved.** Whether sparse high-dimensional codes yield a better capacity–reliability frontier than dense codes per bit (H4), whether learned encoders can produce fillers that are both semantically useful and VSA-decodable, and whether binding can be integrated into a gradient-trained LM without destroying fluency.

**What would answer it.** A capacity-controlled benchmark of dense HRR, sparse VSA, product-key memory, MLP, and small Transformer on variable-binding, role-swap, and length-extrapolation tasks, with matched bits and decoder compute. Success requires an OOD advantage that persists as capacity grows, not just a training-set fit.

---

## Q7. Can lookup/retrieval memory support composition and reasoning, not only recall?

**Why it matters.** Retrieval is already used for facts; the open question is whether it can be part of a reasoning architecture rather than a crutch.

**What is known.** kNN-LM and RETRO improve perplexity and factuality; RAG grounds outputs; retrieval helps most on rare facts and domain shift. One-shot retrieval does not solve multi-hop composition; the backbone must iterate retrieval and reasoning. [P]

**What is unresolved.** How to train a model to decide *when*, *what*, and *how many times* to retrieve; how to keep latency acceptable per token on CPU; how to measure genuine generalization versus near-duplicate memorization; how to update or delete memories without retraining.

**What would answer it.** A compositional OOD benchmark where intermediate facts must be retrieved and combined, with a learned retrieval policy and ablations on retrieval quality. The key result would be a model that uses retrieval to improve multi-hop accuracy over a parametric baseline at matched bytes and latency.

---

## Q8. Are iterative attractor dynamics needed for reasoning, and can they be trained stably at scale?

**Why it matters.** Test-time compute scaling is one of the most promising routes to stronger reasoning. If iterative settling/looping provides real gains per FLOP, it should shape the architecture; if standard depth plus chain-of-thought suffices, attractor modules are unnecessary complexity.

**What is known.** Looped/weight-shared Transformers improve algorithmic generalization at small scale; trained RNNs develop low-dimensional attractor-like dynamics; continuous attractors model working memory; modern Hopfield updates equal attention. [P]

**What is unresolved.** Whether energy-based settling offers advantages over simply stacking more feedforward layers or generating more tokens, at equal FLOPs. Training stability, metastability, and convergence under low precision are open. The number of iterations needed at scale is unknown.

**What would answer it.** Equal-FLOP comparisons of iterated/energy-based modules versus depth-matched feedforward or extra-token baselines on tasks with variable computational depth (parity, graph reachability, multi-step arithmetic), across sizes, with convergence and precision diagnostics. If gains disappear when baselines get the same FLOPs, the dynamical claim is falsified.

---

## Q9. What tokenization and representation best fit a CPU-first foundation model?

**Why it matters.** Tokenization determines sequence length, vocabulary size, embedding memory, and how much long-range computation is needed. It is an architectural decision, not a preprocessing detail.

**What is known.** Subword BPE/Unigram tokenizers are standard for Transformers; byte-level models avoid large embeddings but lengthen sequences; small vocabularies reduce embedding/LM-head bytes but increase sequence length; large vocabularies increase memory streaming at small model sizes. On CPU, the embedding and output projection can dominate active bytes. [E/H]

**What is unresolved.** The optimal vocabulary size for a CPU-first model of a given width; whether byte-level or character-level models with hierarchical state can close the quality gap; whether VSA or hash embeddings can replace a dense vocabulary table; how tokenization interacts with retrieval and multi-byte languages.

**What would answer it.** A controlled scaling study of vocabulary size (256 byte, 4k, 16k, 32k, 64k) at fixed parameter count and training bytes, measuring loss, tokens/s, embedding/head bytes, and long-range task performance. A byte-level model that matches a subword model at equal bytes per token would change the design substantially.

---

## Q10. What evaluation battery can reliably falsify an architecture at 1–10M parameters before scaling it?

**Why it matters.** Most architecture claims die at scale, and small-scale wins often do not transfer. A programme needs a cheap, honest, predictive battery to avoid spending months on dead ends.

**What is known.** Synthetic diagnostics (associative recall, copying, induction heads, in-context learning curves, Dyck languages, variable binding, length extrapolation) reveal mechanisms, while natural-language validation (TinyStories, WikiText, small code/math) reveals whether mechanisms compose. Scaling laws fitted across ≥3 sizes predict large-scale behaviour better than single-point comparisons. [P/H]

**What is unresolved.** Which small-scale metrics correlate best with loss at 100× larger compute? How to weight synthetic versus natural benchmarks? What margin over a tuned baseline is needed to justify a larger run? How to detect benchmark contamination and memorization in a small testbed?

**What would answer it.** Run the proposed minimal battery on 6–10 architectures and correlate small-scale scores with published or later larger-scale outcomes (e.g., attention-fraction sweeps, retrieval vs parametric). The battery is validated only if its rankings predict held-out larger-scale results. Until then, it is a useful diagnostic, not a gate.

---

## Cross-question dependencies

- Q1 and Q4 jointly determine whether a hybrid backbone is necessary or attention can be removed entirely.
- Q2 and Q3 determine the memory/mixture layer that sits on that backbone.
- Q5 is independent of the spine; it can run in parallel and should be killed quickly if scaling fails.
- Q6, Q8, and Q9 are component questions whose positive answers would add modules; negative answers simplify the design.
- Q7 is the bridge from a language model to a system with editable knowledge.
- Q10 governs how much weight to give every other answer at small scale.
