# Assessment: Which Directions Deserve Deeper Investigation

**Deliverable 7 of 7.** This is an assessment and prioritisation, not a final architecture selection. The recommendation is a portfolio of three deep investigations, two focused probes, and a small set of directions to monitor or explicitly defer.

---

## 1. Bottom line

The evidence does not support replacing the Transformer wholesale with any of the surveyed paradigms. It does support a **CPU-native factorized hybrid** as the most promising research thesis:

- **Backbone:** a gated linear-recurrent / state-space sequence model with a small number of content-based recall layers (full or sparse attention, or delta-rule fast-weight memory).
- **Knowledge:** sparse, structured memory layers—product-key memory, a small number of routed experts, and low-bit weights—so capacity can grow faster than active bytes.
- **Memory:** associative read/write with an explicit update rule (delta/RLS-style) and, optionally, an external retrieval store for editable facts.
- **Learning:** backpropagation as the default; local rules only for memory writes or adaptation, unless E7 shows an unexpected scaling win.
- **Representation:** subword tokenization initially, with byte-level and VSA binding as controlled experiments, not assumptions.

This is a *thesis about where to look*, not a chosen design. Its components are individually evidenced; the specific combination and any original write/addressing rules are not yet validated. The experiments in [05_minimal_experiments.md](05_minimal_experiments.md) are designed to validate or kill each component before integration.

**What is not recommended as a primary path:** pure HDC/VSA, pure attractor/reservoir, pure lookup, pure gradient-free learning, NTM/DNC, and manually ruled systems. Each has a legitimate research question, but none has a credible route to general-purpose foundation capability at scale.

---

## 2. Prioritised assessment by direction

### Tier 1 — Deep investigation (core programme)

#### 2.1 Hybrid sequence backbones: attention + SSM / linear recurrence / delta-rule fast weights
**Assessment: highest priority.** This is the only family with both a credible scaling story and public evidence at the 7–8B scale that a hybrid can match a Transformer-class baseline while changing the long-context and CPU decode economics. Pure SSMs and linear-attention models have a demonstrated recall/copying weakness; hybrids keep a small amount of exact content addressing while making most layers cheap. The key unknown is the scaling behaviour of the optimal attention fraction and state budget. If the required attention fraction stays small and bounded, this family is the backbone. If it trends to 100%, the programme should refocus on efficiency rather than replacement.

**What to fund:**
- Attention-fraction sweep across ≥4 sizes with matched tokens and tuned learning rates (E4).
- State-budget vs recall study on synthetic and natural tasks (E1).
- A C11 decode prototype of the leading hybrid to measure bytes/token and tokens/s under realistic context lengths (E0 + E4).
- Delta-rule vs additive fast weights under correlated keys (E2), because the write rule is a genuine originality lever.

**What would change the assessment:** if a pure recurrent model matches the hybrid at ≥3 scales on both loss and recall, drop the attention layers. If the hybrid only wins at long context but loses at short context in wall-clock, narrow it to a long-context specialist rather than a general backbone.

#### 2.2 Sparse and structured weight/knowledge representations
**Assessment: highest near-term certainty and directly aligned with CPU-first.** Mixture-of-experts, product-key memory layers, block-sparse/structured matrices, and low-bit dense weights are the most proven ways to improve quality per active compute or byte. They are largely orthogonal to the backbone choice, so they compound with any winning sequence model. The main risk is architectural: sparse models can be worse in CPU wall-clock once routing and random access are counted, and sample efficiency from scratch at small scale is uncertain.

**What to fund:**
- E0 roofline for dense int8, block-sparse, structured, product-key, and MoE kernels in C11.
- E4 matched-byte/matched-latency comparison of dense low-bit, MoE, and product-key memory at 1–20M parameters.
- Rare-fact/long-tail evaluation to test the compute–knowledge factorisation hypothesis (H3).
- A small number of experts (4–16) for CPU, not hundreds; measure router collapse.

**What would change the assessment:** if dense int8/int4 dominates every sparse variant at equal latency across sizes, defer sparse training to larger-scale work and keep only low-bit dense + retrieval.

#### 2.3 Associative-memory theory and write rules
**Assessment: deep, because it can produce the programme's genuine novelty.** Attention, fast weights, linear attention, DeltaNet, and modern Hopfield networks are one mathematical family. The theory is mature enough to guide design, and the open problems—write salience, correlated keys, forgetting, capacity under non-stationarity, address schemes—are exactly where a new architecture can be more than a recombination. Delta-rule work already shows the value; a systematic study of write rules and a CPU-friendly low-rank preconditioner could yield a publishable, useful primitive.

**What to fund:**
- E2 write-rule ablation and coherence sweep.
- A small set of controlled language experiments comparing delta-rule, gated delta, and modern-Hopfield memory layers inside the same hybrid backbone.
- Theory: capacity and interference bounds for the chosen addressing scheme, with empirical validation.
- An explicit position on deletion/negation and versioned memory if external stores are used.

**What would change the assessment:** if simpler additive memory matches delta-rule performance on realistic language tasks at equal cost, the write-rule programme collapses to a kernel-optimization problem.

### Tier 2 — Focused falsification probes

#### 2.4 Retrieval and nonparametric lookup
**Assessment: essential component, not a backbone.** kNN-LM, RETRO, and RAG are established for knowledge and adaptation. The open question is composition and cost. A short E3 probe will show whether retrieval improves OOD/compositional tasks at acceptable CPU latency. Regardless of the result, an editable external memory is likely part of the final *system*, but it should not be confused with the foundation model's core computation. Fund a retrieval-conditioned small model only after the parametric backbone is chosen.

#### 2.5 Alternative learning mechanisms (predictive coding, equilibrium propagation, local losses)
**Assessment: one rigorous probe, then decide.** Backprop is the default and should remain so. The only defensible reason to invest in local learning is a specific CPU advantage—no activation storage, layer parallelism, or low-power adaptation. H5 is a precise bet: local update gap shrinks with inference steps and wall-clock can win in memory-bound regimes. E7 is designed to falsify this in a few weeks. A clean negative result is valuable; a positive result would still need a language-scale follow-up before touching the main programme. Forward-forward and gradient-free methods are lower priority because their cost structure is worse on CPU and their evidence is weaker.

#### 2.6 Hyperdimensional computing / VSA
**Assessment: focused probe, medium-low priority as backbone, high novelty as a module.** VSA's binding algebra is the most distinctive alternative representation in the survey. It directly targets systematic generalization and variable binding, which Transformers handle imperfectly. But the capacity and learning problems are severe, and there is no competitive language model. E5 (capacity sweep + small binding benchmark) answers whether the algebra offers an advantage at matched bits. If positive, explore a VSA-augmented hybrid layer; if negative, do not pursue a VSA language model.

#### 2.7 Attractor / dynamical computation
**Assessment: focused probe as an inference-time module.** Modern Hopfield is already attention; reservoirs and continuous attractors are not credible backbones. The one question worth funding is whether iterative settling or shared-weight looping yields better reasoning per FLOP than extra depth or extra tokens (E6). If yes, add a small looped module for hard reasoning; if no, leave it out. Neural ODEs and liquid networks are unlikely to fit CPU-first inference and should not be prioritised.

### Tier 3 — Monitor or defer

- **NTM/DNC:** historically important, but training instability and lack of scale are unresolved and later memory methods dominate. Do not fund a rebuild; monitor for new trainability results.
- **Tsetlin machines and propositional rule learners:** valuable interpretable models for tabular/edge classification; not a foundation-model path. Do not treat clause accumulation as general intelligence.
- **Neural-symbolic hybrids:** fund only when a formal verifier exists for a target domain (code, arithmetic, logic). They are a reliability layer, not a general generative architecture. AlphaGeometry-style systems are existence proofs for narrow domains, not templates for open-ended language.
- **Pure n-gram/hashed lookup LMs:** keep as baselines; not a research direction.
- **Pure non-Transformer models from the literature (Hyena, FNet, MLP-Mixer, etc.):** monitor, but do not re-implement unless a specific mechanism (e.g., long convolution) is needed as a component. The empirical record does not justify a from-scratch pure variant.

---

## 3. Where genuine originality is possible

"Entirely original" is more achievable at the level of **mechanism and composition** than at the level of a single new primitive. The survey suggests six credible novelty spaces, roughly in order of defensibility:

1. **Memory write and addressing rules.** A CPU-friendly, low-rank preconditioned delta rule; learned salience for what to write; sparse addressing that preserves cache locality; principled deletion/negation. The theory is rich and the practical design space is far from exhausted.
2. **CPU-aware layer topology.** A principled allocation of attention/fast-weight/SSM/memory layers under a bytes-per-token budget, with a fitted scaling law. This is a systems-architecture contribution as much as a modelling one.
3. **Factorised knowledge memory.** Product-key or routed memory designs optimized for CPU cache hierarchies and for long-tail knowledge, with a measured quality-per-byte advantage over dense low-bit models.
4. **Sparse structured representations that survive training.** A block-sparse or structured layer family with a training recipe that matches dense quality from scratch at small scale, not only post-hoc pruning.
5. **Binding and working-memory modules.** A VSA- or resonator-inspired layer integrated into a gradient-trained backbone, validated on systematic-generalization OOD tasks. High risk, high distinctiveness.
6. **Training curriculum and objectives.** A self-supervised objective that makes memory writes salient (e.g., predicting what will need to be recalled later), or a curriculum that teaches memory use before scale. This is underexplored and cheap to test.

Less defensible as "original": reimplementing Mamba/linear attention with a small tweak; a pure HDC classifier; a manually curated rule engine; a new activation function alone. These can be useful papers but are unlikely to justify a foundation programme.

---

## 4. Relationship to existing Harboria/Lila infrastructure

- **ASI is an inference engine, not a model architecture.** The survey treats it as such. Its documented support for hybrid state-space/attention architectures (Gated DeltaNet + Grouped-Query Attention) and its prefix-state checkpointing are engineering evidence that a CPU-first hybrid inference runtime is feasible on commodity hardware. This does **not** validate any particular architecture's quality; it only reduces the runtime-distance for a candidate in that family. [P, from workspace documentation; not independently benchmarked here]
- **Little Fig** is identified in the workspace as a related memory-efficient computation and model research initiative, with a "trainable adapter" concept in the `.asi` format notes. It may be a useful sandbox for memory-layer experiments or adapter training, but it should not constrain the architecture search. Its internals were not evaluated for this report.
- **Separation of concerns:** the new architecture research should define a clean tensor/state interface for C11 and leave harness/tools/personality out of the core model. A foundation model is not a system prompt, a memory adapter, or a rule engine.

---

## 5. Recommended 90-day programme (research only)

| Weeks | Work | Decision |
|---|---|---|
| 1–2 | E0 CPU roofline and kernel harness; finalise evaluation harness and data pipeline | Gate G0: which primitives are CPU-viable |
| 2–4 | E1 recall phase diagram and E2 write-rule sweep in parallel | Gate G1: is addressable memory necessary and which write rule wins |
| 4–6 | E3 retrieval/OOD probe (can run alongside E4 setup) | Is external memory a component worth carrying forward |
| 5–9 | E4 tiny-LM scaling: hybrid attention fractions, dense vs sparse memory, byte vs subword | Gate G2: does any family beat Transformer++ at matched bytes/wall-clock at ≥2 sizes |
| 6–9 | E5 VSA capacity/binding and E7 local-learning scaling (small, time-boxed) | Gate G3: keep or kill the speculative modules |
| 9–10 | E6 equal-FLOP iterative module probe | Keep or kill dynamical computation |
| 11–12 | Write synthesis, pre-register next phase, decide whether a GPU confirmation run is justified | Architecture direction decision — still not a final architecture |

**Deliverables at day 90:** a C11 roofline table; recall and write-rule curves; at least one small-language scaling plot with three sizes; a clear keep/kill decision for VSA, iterative compute, and local learning; and a ranked shortlist of two component families for a deeper phase.

**What would justify a larger GPU phase:** G2 passed with a clear margin and a plausible scaling fit, plus a C11 prototype showing the CPU latency advantage is real. If G2 fails, the honest conclusion is that the Transformer remains the strongest general-purpose backbone for this programme, and the research should shift to efficiency, memory, and system-level differentiation rather than architectural replacement.

---

## 6. What would change this assessment

1. **A pure SSM/linear-recurrent model matching Transformers at ≥3 scales on recall and language loss** would remove the main argument for attention hybrids.
2. **A fixed-state model that avoids the recall cliff through a clever output mechanism** (e.g., learned retrieval from weights without explicit memory) would weaken H1 and the external-memory priority.
3. **A local learning rule matching backprop's scaling exponent on a language task** would move H5 from Tier 2 to Tier 1 and could reshape the CPU training story.
4. **A sparse VSA system producing coherent open-vocabulary text at competitive loss with a clear OOD binding advantage** would move VSA from Tier 2 to Tier 1; none exists today.
5. **A CPU kernel breakthrough** (e.g., practical unordered sparse acceleration, or much faster product-key lookup) would reorder the sparse and lookup priorities.
6. **Evidence that the 2026 literature has overtaken the 2025 snapshot in this report** — especially new hybrid scaling laws, non-backprop training results, or state-space recall fixes — should be incorporated before the 90-day plan is finalised.

---

## 7. Final judgement

The most rational path for Harboria Labs is neither to build a Transformer clone nor to search for an exotic replacement in isolation. It is to **attack the two structural costs of Transformers that matter on a CPU—growing exact-recall memory and knowledge capacity per active byte—while borrowing the strongest learning and engineering practices from the Transformer era.**

That points to a hybrid recurrent/attention backbone with associative memory and sparse structured knowledge layers as the central hypothesis; delta-rule write mechanisms as the most fertile source of original mathematics; and backpropagation as the training default. HDC, attractors, lookup-only, and gradient-free learning should be probed for specific capabilities and dropped quickly if they fail equal-cost controls.

No final architecture is selected here. The next decision belongs to data: run E0–E2 first, then E4. Let the scaling curves, the CPU roofline, and the falsification results choose the architecture.
