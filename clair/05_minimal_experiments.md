# Proposed Minimal Experiments

**Deliverable 5 of 7.** A falsification-first programme that fits on a single CPU workstation before any foundation-scale commitment. These are **proposals only**; none have been run for this report.

## Shared protocol

1. **One harness, many architectures.** A common tokenizer, datasets, training loop, evaluator, and logging schema. Architecture code plugs in behind a small interface (`forward`, `state_bytes`, `flops_estimate`, `describe`).
2. **Four matched budgets.** Report every comparison at matched (a) parameters, (b) training tokens, (c) total model bytes, and (d) measured CPU wall-clock. A win at only one budget is not a win.
3. **At least three seeds** for every training run; report mean and spread. Synthetic threshold experiments need ≥5 seeds per grid point.
4. **Strong baselines.** A tuned Transformer++ (RoPE, RMSNorm, SwiGLU, GQA; the standard modern recipe), a dense low-bit baseline, a pure n-gram/retrieval baseline, and an untrained/random baseline. No "strawman Transformer".
5. **Pre-register** the hypothesis, primary metric, and kill criterion before running. Log negative results.
6. **Two-stage implementation.** Prototype training in PyTorch/NumPy for speed of iteration; reproduce every latency, memory, and tokens/s claim in a small C11 runtime on the target CPU. Quality claims must be robust to using the same tokenizer and data loader.
7. **Two test families.** Synthetic diagnostics (mechanism) and a small natural-language corpus (composition). A candidate that wins only synthetic tasks is not yet evidence for language.

**Reference hardware envelope for effort estimates:** one x86-64 CPU, 8 cores, AVX2, 32–64 GB RAM, no GPU. Models 0.5–20M parameters, sequences 128–512 tokens, corpora 10M–500M tokens. If a run exceeds 48 hours, downscale and keep the scaling grid rather than one large point.

**Data suggestions (small, openly available):** TinyStories (Eldan & Li 2023) for coherent short-form English; WikiText-103 or a cleaned subset for natural text; enwik8/byte-level text for byte models; synthetic grammars, copy/induction, Dyck, variable-binding, and key–value tasks generated deterministically. Any dataset with test-set near-duplicates is unsuitable for retrieval experiments unless deduplicated.

---

## E0 — CPU roofline and kernel harness (prerequisite, 1–2 weeks)

**Question.** Which memory layouts and primitives are actually fast on the target CPU at layers 512–4096?

**Implement in C11:**
- dense int8 and int4 (or ternary) GEMM/GEMV, with AVX2 paths;
- block-sparse (16×16 and 32×32) and structured (low-rank + diagonal, Monarch) layers;
- product-key lookup with top-$k$ selection ($k=1,4,16$) and cache-blocked table layout;
- bit-packed Hamming search for VSA ($D=4096, 16384; M=10^4$–$10^6$);
- KV-cache attention decode for context 1k–32k with GQA;
- selective-scan/recurrent update for SSM and fast-weight matrix update.

**Measure:** tokens/s or GB/s, cache-miss indicators where available, peak RSS, and the effective bytes streamed per token. Fit against a simple bandwidth model.

**Output.** A Pareto table: at layer width $d$ and batch 1, which primitive gives the lowest latency and memory traffic per useful operation. This table decides which architectures in E1–E4 are worth simulating.

**Kill criterion:** none (measurement); but if a primitive is more than ~3× slower than dense int8 at equal quality-relevant capacity, drop it from architecture candidates.

---

## E1 — Associative recall phase diagram (tests H1; 2–3 weeks)

**Question.** How does exact recall scale with recurrent state width $m$ versus addressable memory slots $M$ and attention layers?

**Tasks.**
- Key–value recall: a sequence of $N$ pairs $(k_i, v_i)$ followed by queries $k_j$; exact-match accuracy. $N \in \{8, 16, 32, 64, 128, 256, 512\}$; vocab 32–256.
- Copy with delay: copy a random token sequence after a delay; lengths 16–512.
- Induction: repeated bigram patterns with a held-out query, testing in-context rule use.
- Multi-query recall: query all values in shuffled order to prevent position shortcuts.

**Models (same embedding width $d=256$ unless scaling):**
1. Transformer++ (1, 2, 4 attention layers).
2. Linear attention (additive fast weights).
3. Delta-rule recurrent layer (gated and ungated).
4. Selective SSM (Mamba-style scan; simplified if needed).
5. Fixed-state gated RNN baseline.
6. Recurrent backbone + external associative memory (slot table with learned/query addressing, e.g., modern Hopfield or product-key memory).

**Grid.** State width $m \in \{64, 128, 256, 512\}$ for fixed-state models; memory slots $M \in \{10^2, 10^3, 10^4, 10^5\}$ for memory models; $N$ as above. Fit a threshold curve and a scaling exponent for accuracy vs $m$ and vs $M$.

**Primary metric.** Exact-match accuracy at length $N$; secondary: bits of state, decode latency in C11, and training-time parallelizability.

**Falsifies H1 if:** fixed-state models show no threshold within the tested range and match memory hybrids at large $N$ and long context; or external memory yields no recall gain at matched state bytes and latency.

**Effort.** Synthetic training runs are small (minutes to a few hours each on CPU). The main cost is implementation and careful controls.

---

## E2 — Online memory write rules under correlated keys (tests H2; 1–2 weeks)

**Question.** Does error-correcting memory improve capacity enough to justify its update cost?

**Setup.** $d \in \{64, 128, 256\}$; store $N \in \{32, \dots, 1024\}$ pairs with keys generated with controlled coherence $\mu$ (e.g., keys = normalized mixture of independent and shared components). Include:
- (a) clean recall after one pass;
- (b) overwrite: rewrite a subset of keys with new values;
- (c) streaming non-stationary: keys arrive in blocks, old blocks queried later;
- (d) deletion/negation: mark a stored fact invalid and query for absence.

**Rules.** Additive Hebbian; delta rule; RLS; gated delta; low-rank-preconditioned delta ($r \in \{4, 16, 64\}$); gradient-trained fast weights (unrolled); explicit KV cache upper bound.

**Metrics.** Recall error vs $\mu$, $N/d$; forgetting of old entries after overwrites; per-token update FLOPs and state bytes; wall-clock in C11.

**Falsifies H2 if:** the delta rule has no advantage over additive memory across the coherence sweep at matched compute; or RLS's advantage over delta is too large to be approximated by a cheap preconditioner and its $O(d^2)$ state is unaffordable.

**Effort.** Low. Pure NumPy/C11 matrix experiments; no language model needed.

---

## E3 — Retrieval and lookup: memorization versus composition (tests Q7; 2 weeks)

**Question.** When does nonparametric memory help, and can it help compositional reasoning rather than only near-duplicate recall?

**Tasks and splits (deduplicated):**
- Natural text: WikiText-103 or a TinyStories subset with random held-out split versus **entity-disjoint** and **template-disjoint** splits.
- Synthetic multi-hop facts: two-hop questions where both facts exist in the datastore but no training example combines them.
- Copy-heavy versus reasoning-heavy evaluation subsets.

**Systems:**
1. Parametric Transformer baseline at two sizes.
2. kNN-LM interpolation (datastore sizes $10^5$–$10^7$; $k \in \{1, 4, 16, 32\}$).
3. A small retrieval-conditioned model (retrieved chunks prepended; not full RETRO-scale).
4. Learned product-key memory layer inside the model.
5. Dense baseline given extra parameters equal to the datastore's byte budget.

**Metrics.** Perplexity / accuracy on random vs OOD splits; exact-match on multi-hop; retrieval recall@k; per-token and per-chunk CPU latency; bytes stored; fraction of outputs copying retrieved spans.

**Falsifies the "lookup as reasoning" hypothesis if:** retrieval gains vanish on OOD/compositional splits while persisting on random splits, and no learned retrieval policy improves multi-hop over the parametric baseline at matched latency.

**Effort.** Medium. Index construction and dedup take care; training a small retrieval-conditioned model is optional for the first pass (start with kNN-LM interpolation).

---

## E4 — Tiny language-model scaling: backbone and memory (tests H3, Q3, Q4, Q9; 4–6 weeks)

**Question.** At 1–30M parameters on CPU, which architecture family has the best quality per byte and per second, and do the rankings change with scale?

**Backbones (all causal decoders, same tokenizer/data):**
1. Transformer++ (full attention).
2. Attention + SSM/linear-recurrence hybrid at attention fractions 0%, 8%, 17%, 33%, 100%.
3. Delta-rule / gated linear recurrence hybrid.
4. Hybrid + product-key or MoE memory layer.
5. Hybrid + dense low-bit weights (int8/int4 QAT).
6. Byte-level variant of the best hybrid and the Transformer++ baseline (vocabulary 256).

**Sizes.** 1M, 4M, 16M parameters (optionally 32M for the top two families). Train each on the same token budget (e.g., 20× parameters, up to a cap), with learning-rate sweep on the baseline and transferred hyperparameters after a small sweep for others.

**Data.** TinyStories (or a fixed clean subset) plus a synthetic grammar mixture; validation loss/perplexity; held-out generation samples evaluated by a fixed rubric or a small external evaluator (not by the authors alone).

**Capability probes.** Exact recall at 2× training length; induction; simple syntax agreement; pronoun/role binding; TinyStories coherence; OOD prompt completion. Evaluate at zero-shot and after brief fine-tuning where appropriate.

**Metrics.** Loss vs parameters, loss vs tokens, loss vs measured CPU tokens/s, loss vs model bytes; probe accuracy; generation samples; state size at 4k context.

**Falsifies the hybrid thesis if:** at ≥2 sizes, pure SSM/linear recurrent models match or beat hybrids and Transformers on both loss and recall at matched bytes/wall-clock, or the optimal attention fraction trends to 100% with scale.

**Falsifies H3 if:** at matched active bytes and latency, product-key/MoE models underperform dense low-bit models at every size tested, including rare-entity probes.

**Falsifies byte-level optimism if:** byte models remain substantially worse at equal bytes and wall-clock at every size.

**Effort.** High but bounded. CPU training of 16M-parameter models for 320M tokens is likely too slow; use a smaller token budget and treat the fit as indicative, then confirm the top-2 candidates on rented GPUs only if the CPU results justify it. Do not over-interpret one seed.

---

## E5 — VSA binding capacity and systematic generalization (tests H4; 2–3 weeks)

**Part A — capacity (no training).**
- Codes: dense bipolar ($D=4096, 16384$), sparse binary with $k \in \{0.01D, 0.05D, 0.1D, 0.2D\}$, and HRR (complex).
- Store $n$ role–filler bindings in a bundle; unbind a role and clean up by nearest neighbour in a codebook of $M=10^3$–$10^5$ fillers.
- Measure exact-recall probability vs $(D, p, n)$, binding depth 1 and 2, and bits per stored binding at 99% reliability. Fit an optimum activity $p^*(D)$.

**Part B — systematic generalization (small training).**
- Synthetic tasks: role-swap (agent/patient), relational composition (two-hop binding), variable binding with unseen fillers, Dyck-2 with variable binders, sequence copying with permutations.
- Train on lengths/pairs ≤ $L$; test on 2L and unseen combinations.
- Models at matched parameter/bits: MLP, small Transformer, Transformer + VSA binding layer, product-key memory baseline, VSA-only readout.

**Metrics.** ID and OOD accuracy; sample efficiency; capacity; CPU latency for binding/cleanup.

**Falsifies H4 if:** dense codes match sparse codes per bit at every depth/load; depth-2 binding collapses; or a VSA-augmented Transformer shows no OOD advantage over the same Transformer with an equal-size learned memory.

**Effort.** Low for Part A (hours of CPU), medium for Part B.

---

## E6 — Iterative/dynamical computation at equal FLOPs (tests Q8; 2–3 weeks)

**Question.** Does iterated settling or shared-weight looping give more reasoning per FLOP than standard depth or additional tokens?

**Tasks.** Parity of variable length; graph reachability / multi-hop path; small Sudoku-like constraint satisfaction; arithmetic with carries; Dyck validation. Choose tasks where required computation depth varies by input and OOD length extrapolation is measurable.

**Models (matched parameter count):**
1. Feedforward Transformer of depth $L$.
2. Looped/weight-shared Transformer with $T$ iterations (same block applied repeatedly) at total FLOPs equal to (1).
3. A small modern-Hopfield/energy-based refinement module iterated $T$ steps, plus a feedforward encoder.
4. Baseline (1) or (2) with extra chain-of-thought tokens at equal FLOPs.

**Metrics.** Accuracy vs $T$ and vs FLOPs; accuracy on 2× length/complexity; convergence rate and fraction of non-converged inputs; numerical stability under int8 state; CPU latency.

**Falsifies the dynamical hypothesis if:** at equal total FLOPs, iterated modules do not beat feedforward depth or extra-token baselines on OOD tasks, or non-convergence grows with problem size.

**Effort.** Medium; small models, but careful FLOP accounting.

---

## E7 — Local-learning scaling test (tests H5; 3–4 weeks)

**Question.** Does a local/energy-based rule close the gap to backprop as width/depth/inference steps change, and can it win in CPU wall-clock at equal loss?

**Architecture.** Start with a small MLP and a small sequence model (4-layer causal model) that admit both backprop and a predictive-coding/energy formulation. Use one strong local rule: predictive coding with $T$ inference steps; optionally direct feedback alignment as a cheap secondary baseline.

**Grid.**
- Depth $\in \{2, 4, 8, 16\}$; width $\in \{64, 128, 256, 512\}$.
- Inference steps $T \in \{1, 2, 4, 8, 16, 32\}$.
- Backprop baseline at identical architecture and initialization distribution.

**Metrics.** Training loss vs parameters; loss vs wall-clock to target loss; peak memory; gradient cosine similarity between local update and backprop; final loss gap vs depth; instability rate (divergences).

**Falsifies H5 if:** for every $T$ within a reasonable budget, the loss gap to backprop is constant or grows with depth; or wall-clock to target loss is always worse on CPU at equal quality; or gradient alignment stays low even for shallow contractive networks.

**Effort.** High implementation risk; keep the network small and the budget tight. A clean negative result is valuable and should end the line quickly.

---

## Optional follow-ups (not in the minimal set)

- **E8 — Tokenizer/byte-level sweep** if E4 does not already settle Q9: vocabulary sizes 256/4k/16k/32k/64k at fixed bytes and tokens.
- **E9 — Long-context state stress** (4k–64k): measure KV-cache vs recurrent-state decay, drift under int8/int4, and retrieval accuracy at distance.
- **E10 — Continual/domain-shift adaptation**: sequential training on domains with and without memory writes; measure forgetting and recovery.

---

## Decision gates

| Gate | After | Go if | Stop / pivot if |
|---|---|---|---|
| G0 | E0 | At least one sparse/structured primitive is within ~1.5× of dense int8 per useful unit at layer sizes of interest | All sparse/structured primitives are >3× slower than dense int8; drop them from CPU candidates |
| G1 | E1–E2 | Recall scales with external memory as predicted; delta rule beats additive memory at meaningful coherence | Fixed-state models match hybrids at long recall; write-rule gains negligible; pivot away from explicit memory |
| G2 | E4 (first sizes) | A hybrid or sparse-memory model beats dense Transformer++ at matched bytes and wall-clock at ≥2 sizes | Dense Transformer++ dominates every alternative; reframe programme around efficiency/distillation, not replacement |
| G3 | E5–E7 | At least one speculative module (VSA binding, iterative compute, local learning) shows a scaling-compatible gain | All three fail their kill criteria; drop them from the programme and focus on the hybrid + sparse memory core |

**What would justify a larger (GPU) run:** passing G2 with a clear margin and a plausible scaling story, plus a C11 prototype that reproduces the CPU latency advantage. Until then, the CPU-only phase is sufficient to falsify most directions.
