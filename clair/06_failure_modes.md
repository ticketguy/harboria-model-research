# Potential Architectural Failure Modes

**Deliverable 6 of 7.** Failure modes are grouped by layer: conceptual, mathematical, optimization, systems, evaluation, and programme-level. Each names an early warning sign and a mitigation or falsification test. The purpose is to make failure cheap and detectable, not to predict which candidate will fail.

---

## A. Conceptual and framing failures

### F1. Category error: solving a component problem and calling it a foundation model
**Mechanism.** An associative memory, VSA binding algebra, lookup table, or attractor module demonstrably improves one capability (recall, binding, denoising) and is presented as a replacement for the whole model. Composition, representation learning, and generation are assumed rather than demonstrated.
**Early warning.** Claims rest on synthetic tasks; no end-to-end language loss or generation samples; the "architecture" is a module bolted onto an unmodified Transformer backbone.
**Mitigation.** Require every direction to specify which of the seven foundation capabilities in the survey it improves and which it sacrifices. Evaluate the full system, not only the module.

### F2. Architecture by negation
**Mechanism.** The programme treats "not a Transformer" as a goal. It rejects attention, backprop, or gradient descent for identity reasons rather than measured deficits. This discards the most engineered and best-understood components in the field.
**Early warning.** Design documents define success as "no attention" or "no backprop" rather than a quality/latency/bytes target; baselines are untuned.
**Mitigation.** Define success on the Pareto frontier against a tuned Transformer++ and a tuned MoE baseline. Allow attention or backprop wherever they win. Treat originality as a property of the whole design, not a purity constraint.

### F3. Assuming manual rules equal intelligence
**Mechanism.** A symbolic rule layer or grammar is added to enforce correctness; the rules grow without bound and cover only known cases. The system looks reliable on the rule-covered subset and brittle everywhere else.
**Early warning.** Accuracy is reported on in-distribution templates; rule count grows faster than evaluation coverage; failures are "missing rule" rather than model error.
**Mitigation.** Only count symbolic components when learned or verified by search; evaluate on open-ended inputs and OOD compositions; measure the human authoring cost per capability.

### F4. Borrowed biological plausibility as evidence
**Mechanism.** Hebbian, predictive-coding, spiking, or attractor designs are justified because cortex does something similar. Biological plausibility is treated as evidence of computational efficiency or capability.
**Early warning.** Papers cite neuroscience but compare only to small MNIST/CIFAR models; no wall-clock or scaling analysis.
**Mitigation.** Require a compute/quality comparison on a language task. Biology is a source of hypotheses, not a performance result.

---

## B. Mathematical and representational failures

### F5. Associative interference and capacity collapse
**Mechanism.** Superposition of correlated keys/values causes cross-talk; recall degrades gradually with load and then sharply. Modern Hopfield retrieval returns mixtures of patterns; VSA bundle SNR falls as $\sqrt{D/n}$.
**Early warning.** Accuracy on retrieval falls as datastore or context grows; retrieved outputs blend facts; small changes in key distribution cause large drops.
**Mitigation.** Use error-correcting write rules (delta/RLS), sparsity, explicit deletion, capacity-normalized benchmarks, and coherence sweeps (E2). Budget memory from measured capacity curves, not nominal slots.

### F6. Fixed-state information bottleneck
**Mechanism.** A recurrent state of fixed width cannot store arbitrary long contexts; exact recall, copying, and multi-query attention fail beyond a length that scales with state bits.
**Early warning.** Length-generalization gap appears around 2× training length; copying accuracy collapses; models do well on perplexity but poorly on needle-in-a-haystack and in-context learning.
**Mitigation.** Hybridise with content-based memory or attention (H1); report state bytes explicitly; evaluate at lengths far beyond training.

### F7. Binding noise and depth decay in VSA
**Mechanism.** Each binding multiplies noise; unbinding an already-noisy bundle amplifies it. Deep structures become undecodable, and cleanup searches a huge codebook for diminishing signal.
**Early warning.** Fast degradation from depth 2 to 3; cleanup accuracy sensitive to codebook size; sparse codes lose support under intersection binding.
**Mitigation.** Limit binding depth, use resonator/factorisation methods, expand dimension or use hierarchical codes, and test depth-2 capacity before building language modules.

### F8. Metastability, spurious attractors, and non-convergence
**Mechanism.** Energy-based/attractor dynamics settle into mixtures or limit cycles; settling time is unbounded on some inputs. In continuous-time models, stiffness and chaos make trajectories numerically sensitive.
**Early warning.** A non-trivial fraction of inputs fail to converge; outputs depend on step size or iteration count; failure rate grows with problem size.
**Mitigation.** Temperature/damping schedules, guaranteed-convergence constraints (e.g., contractive maps), convergence-aware halting, and accuracy-vs-iteration curves with failure reporting. If most inputs do not converge cheaply, drop the module.

### F9. Expressivity loss from over-structuring
**Mechanism.** Low-rank, block-diagonal, Monarch, or lookup-only layers cannot represent the token interactions language needs. Efficiency gains are real but accuracy plateaus below dense baselines.
**Early warning.** The gap to dense grows with scale; adding one dense layer closes most of it; long-tail and compositional tasks suffer most.
**Mitigation.** Use structured layers selectively (e.g., in FFN or long-range mixing) while retaining dense capacity where needed; sweep structure strength as a hyperparameter.

### F10. Parameter–compute–memory confusion
**Mechanism.** Claims compare FLOPs while ignoring memory bytes, expert storage, cache misses, or activation memory. A model that is "cheaper" in FLOPs is slower or larger in practice.
**Early warning.** Speedups are estimated, not measured; batch size and sequence length differ between baseline and candidate; memory footprint is not reported.
**Mitigation.** Report the four matched budgets (parameters, tokens, bytes, wall-clock) and C11-measured latency. Roofline before modelling (E0).

---

## C. Optimization and training failures

### F11. Train–inference mismatch in recurrent/fast-weight models
**Mechanism.** Parallel training computes a state trajectory that differs from sequential decoding (padding, chunk boundaries, convolution state, numerically unstable scans), so models that look good in teacher forcing degrade in generation.
**Early warning.** Large discrepancy between parallel and sequential evaluation; long generations drift; state checkpoint/restore changes outputs.
**Mitigation.** Bit-exact parity tests between parallel and sequential modes at small scale; state checkpoint round-trips; report generation quality separately from perplexity.

### F12. Gradient pathology in deep recurrence or energy-based training
**Mechanism.** Vanishing/exploding gradients through long recurrences, bifurcations, or inner inference loops; local rules have biased or misaligned gradients; training diverges or saturates early.
**Early warning.** Loss spikes with depth, gradient norm collapse, sensitivity to learning rate, divergence at larger width, gradient cosine to backprop near zero.
**Mitigation.** Normalization and gating, spectral constraints, curriculum on sequence length, gradient clipping, and depth/width scaling diagnostics (E7). Define a hard kill criterion for local learning if the gap grows with depth.

### F13. Sparse routing collapse and load imbalance
**Mechanism.** In MoE, the router sends most tokens to a few experts, starving the rest. In product-key memory, a few keys receive most updates. Fine-tuning worsens it.
**Early warning.** Expert utilization near zero for many experts; load-balance loss dominates; performance unstable across seeds; router entropy collapses.
**Mitigation.** Load-balancing losses, capacity factors, router z-loss, expert dropout, periodic rebalancing. On CPU, prefer a small number of large experts if routing overhead is high.

### F14. Quantization and low-precision instability in stateful models
**Mechanism.** Recurrent state, fast-weight matrices, and iterative inference accumulate rounding error over thousands of steps. A model that matches in FP32 drifts or oscillates in int8/int4.
**Early warning.** Error grows with sequence length; state norm drifts; quantized model fails parity with unquantized after 1k tokens; low-bit logits diverge in generation.
**Mitigation.** Keep sensitive state in higher precision, use stochastic rounding or QAT for state updates, periodic renormalization, and long-horizon drift tests (E9).

### F15. Catastrophic forgetting / memory staleness
**Mechanism.** Continual writes overwrite old knowledge, retrieval stores become inconsistent, and fine-tuning on new domains degrades old capabilities.
**Early warning.** Old-fact recall drops with each new block; contradictory answers; retrieval returns outdated documents.
**Mitigation.** Deletion/negation operations, confidence-weighted writes, versioned memory, rehearsal, and explicit forgetting curves in E2/E10.

---

## D. Systems and CPU-execution failures

### F16. Memory-bandwidth wall and cache thrashing
**Mechanism.** The architecture is FLOP-efficient but streams enormous weights, state, or lookup tables through DRAM. Random expert/table access defeats prefetching and SIMD; cache lines are wasted on sparse zeros.
**Early warning.** Low achieved bandwidth relative to peak; high cache miss rates; tokens/s far below the roofline prediction; latency spikes with table size crossing cache boundaries.
**Mitigation.** Design around bytes/token (survey §10.1), quantize weights, block-sparse layouts, keep hot state in cache, use small active expert counts, and benchmark in C11 before committing.

### F17. Embedding/vocabulary dominance at small model sizes
**Mechanism.** For small models, the token embedding and LM head can be a large fraction of all bytes. A 32k-vocabulary model spends much of decode bandwidth on the output layer; large vocabularies also slow softmax.
**Early warning.** Active bytes/token dominated by embedding/LM head; tokenization choice changes latency more than architecture; rare tokens dominate loss without quality gain.
**Mitigation.** Tie embeddings, quantize the head, sweep vocabulary size/byte-level models (E4/E8), and measure per-component bytes.

### F18. Runtime complexity and state-management bugs
**Mechanism.** Hybrid models have multiple state types (KV cache, scan state, convolution buffers, memory matrices). Prefix caching, rollback, batching, and checkpointing become error-prone; silent state corruption produces plausible but wrong outputs.
**Early warning.** Prefix/suffix results differ; cache reuse changes logits; serialization round-trip fails; thread-count changes output.
**Mitigation.** A single explicit state API with checkpoint/restore tests, determinism tests across thread counts, and small reference implementations for every kernel. Treat state correctness as a first-class deliverable.

### F19. Kernel maturity and Amdahl's law
**Mechanism.** A new primitive is mathematically cheap but lacks optimized CPU kernels; the rest of the model waits on a scalar fallback. Nominal FLOP savings vanish.
**Early warning.** Profiling shows one primitive dominating time; no SIMD path; batch-size sensitivity; speedup disappears at realistic sizes.
**Mitigation.** E0 roofline first; build or prototype the critical kernel before training at scale; keep a dense fallback path; report speedups on the full model, not microbenchmarks.

### F20. Training-compute infeasibility on CPU
**Mechanism.** The programme plans to pretrain a foundation model on CPUs. Iteration speed collapses; experiments confound architecture with undertraining; results at 1M parameters are over-generalized.
**Early warning.** Training runs take days for tiny models; token budgets far below compute-optimal; only one seed; scaling claims from one point.
**Mitigation.** Separate CPU-native inference/runtime research from offline training on accelerators; use CPU for falsification experiments at 1–20M parameters; rent GPU time only after gate G2; never claim scaling from a single small run.

---

## E. Evaluation and epistemic failures

### F21. Benchmark illusion: synthetic wins that do not transfer
**Mechanism.** An architecture excels on a synthetic task designed around its inductive bias (e.g., exact Hamming retrieval) but has no advantage on natural language, where patterns are hierarchical, noisy, and compositional.
**Early warning.** Large synthetic gains, negligible or negative language-loss gains; task-specific hyperparameters; no OOD natural-language evaluation.
**Mitigation.** Pair every synthetic probe with a small natural-language evaluation; validate the diagnostic battery against at least one known scaling outcome (Q10).

### F22. Leakage, contamination, and memorization mistaken for generalization
**Mechanism.** Retrieval stores or training corpora contain near-duplicates of test examples. Gains on "held-out" data are memorization; benchmark contamination inflates small-model results.
**Early warning.** Unusually low perplexity on specific names/passages; retrieval returns test-adjacent text; gains concentrated on items present in the datastore.
**Mitigation.** Deduplicate rigorously, use entity/template-disjoint OOD splits, report copying rates, and compare against a retrieval-only baseline.

### F23. Undertrained or mistuned baselines
**Mechanism.** The Transformer baseline gets fewer hyperparameter sweeps, a worse tokenizer, or a smaller token budget than the novel architecture. The "win" is an artifact of effort asymmetry.
**Early warning.** Baseline hyperparameters copied from a paper at a different scale; no learning-rate sweep; baseline not using modern components (RoPE, RMSNorm, SwiGLU, GQA).
**Mitigation.** Tune the baseline first and give it at least as much tuning budget as the candidate. Use a public reference implementation. Report both best and median runs.

### F24. Single-seed, single-scale overclaiming
**Mechanism.** A result at one size with one seed is presented as a scaling law. Small-scale architecture rankings frequently invert.
**Early warning.** No error bars; claims of "outperforms" from <1% differences; only one parameter count; no learning-rate sensitivity analysis.
**Mitigation.** At least 3 seeds, at least 3 sizes for any scaling claim, pre-registered primary metric, and explicit uncertainty. Fit curves, do not eyeball one point.

### F25. Metric narrowness
**Mechanism.** Perplexity improves while long-context recall, factual consistency, calibration, or generation diversity degrade. A model can win a loss benchmark and be worse as a system.
**Early warning.** Only loss reported; no held-out generation samples; no long-context or OOD evaluation; no latency measurement.
**Mitigation.** A small scorecard: loss, recall/induction, OOD binding, long-context retrieval, generation coherence, calibration, latency, memory. No single metric decides a gate.

---

## F. Programme-level failures

### F26. Premature architecture commitment
**Mechanism.** A direction becomes the programme's identity before falsification. Contrary evidence is reinterpreted; experiments are designed to confirm. Sunk cost grows.
**Early warning.** Architecture named in external communication before gate G2; only one direction has experiments; kill criteria are vague or never invoked.
**Mitigation.** This document's gates (E0–E7), pre-registration, and an explicit "what would change our mind" section in every research plan. Keep at least two architecture families alive until G2.

### F27. Building before knowing
**Mechanism.** Implementation of a training stack or runtime begins before the core hypothesis is tested. Months are spent on infrastructure for an architecture that a two-week experiment would have falsified.
**Early warning.** Roadmap starts with "build C11 framework"; no falsification experiment precedes it; performance claims come from simulations.
**Mitigation.** Follow the experiment order: E0 roofline, E1/E2 memory, then E4 scaling. Prototype in the smallest harness that can answer the question. Build production C11 only for primitives that pass E0.

### F28. Copying the Transformer's engineering without its advantages
**Mechanism.** The team adopts Transformer-style kernels, tokenizer, and training recipe while removing attention, inheriting none of the advantage and all of the cost. Or it builds an exotic architecture without the numerical and systems care that makes Transformers trainable.
**Early warning.** Large loss gaps at small scale blamed on scale; training instability treated as a tuning problem; no numerical parity tests.
**Mitigation.** Borrow engineering discipline (normalization, initialization, optimizer schedules, mixed-precision care, reproducible data pipelines) while testing architectural differences cleanly in a shared harness.

### F29. Ignoring the deployment constraint
**Mechanism.** The architecture is designed for a data-centre cluster, then retrofitted to a CPU. State size, lookup patterns, or training requirements make the CPU-first goal impossible.
**Early warning.** Design assumes batch ≫ 1, multi-GB indexes, or GPU-only kernels; no bytes/token budget; no C11 prototype until late.
**Mitigation.** Treat bytes/token and single-stream latency as design constraints from the first sketch. Prototype inference in C11 early, even for tiny models.

### F30. Mistaking activity for progress
**Mechanism.** Many directions are explored shallowly; no direction reaches a decisive experiment. The programme accumulates survey documents and prototypes but no falsifying data.
**Early warning.** Dozens of open threads, no completed pre-registered test, no gate decisions.
**Mitigation.** Pick the three highest-priority directions (hybrid backbone, sparse memory, associative write rules), run the gate experiments, and write down the decision after each. Kill directions explicitly.

---

## Failure-mode summary table

| # | Failure | Phase | Primary test |
|---:|---|---|---|
| F1 | Component problem called a foundation model | Conception | Full-system language evaluation |
| F2 | Architecture by negation | Conception | Tuned baselines, Pareto frontier |
| F3 | Rules mistaken for intelligence | Conception | OOD open-ended eval |
| F4 | Biological plausibility as evidence | Conception | Compute/quality comparison |
| F5 | Associative interference | Model | E1, E2 |
| F6 | Fixed-state bottleneck | Model | E1 |
| F7 | VSA binding noise | Model | E5 |
| F8 | Attractor non-convergence | Model | E6 |
| F9 | Over-structuring | Model | E4 sweeps |
| F10 | FLOPs vs bytes confusion | Model | E0, C11 latency |
| F11 | Train–inference mismatch | Training | Sequential/parallel parity |
| F12 | Gradient pathology | Training | E7, depth scaling |
| F13 | Router collapse | Training | Expert utilization |
| F14 | Low-precision state drift | Training | E9 long-horizon drift |
| F15 | Catastrophic forgetting | Training | E2 overwrite, E10 |
| F16 | Memory-bandwidth wall | Systems | E0 roofline |
| F17 | Embedding dominance | Systems | Per-component byte audit |
| F18 | State-management bugs | Systems | Checkpoint/parity tests |
| F19 | Kernel maturity | Systems | Full-model profiling |
| F20 | CPU training infeasible | Programme | Gate G2, compute plan |
| F21 | Benchmark illusion | Evaluation | Synthetic + natural pair |
| F22 | Leakage/memorization | Evaluation | Dedup, OOD splits |
| F23 | Weak baselines | Evaluation | Equal tuning budget |
| F24 | Single-seed overclaiming | Evaluation | Seeds + scaling grid |
| F25 | Metric narrowness | Evaluation | Scorecard |
| F26 | Premature commitment | Programme | Gates, pre-registration |
| F27 | Building before knowing | Programme | Experiment order |
| F28 | Ignoring Transformer engineering | Programme | Shared harness discipline |
| F29 | Ignoring deployment constraint | Programme | Bytes/token budget |
| F30 | Activity without decisions | Programme | Gate reviews, explicit kills |
