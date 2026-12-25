# 10 — Mathematics Research Agenda: What to Study First and What to Test

**Harboria Labs · Foundational Model Research · Mathematics-first round**  
**Date:** 2026-12-25 · **Status:** Research plan; no implementation started  
**Companions:** [08_mathematics_inventory.md](08_mathematics_inventory.md) · [09_memory_fabric_as_neural_substrate.md](09_memory_fabric_as_neural_substrate.md)

---

## 0. Purpose

This agenda answers the brief's request: *study the mathematics first, before inventing new mathematics.* It sets a study order, selects a small set of mathematical probes that are genuinely underexplored, and defines the experiments that would falsify them. It stays independent of the earlier architecture survey's empirical conclusions; the survey is used only where a probe needs a baseline.

**Guiding principles**

- **Mathematics first, architecture second.** No probe starts by choosing a model; each starts by choosing an operation and asking what it can do.
- **Falsifiable, cheap, CPU-first.** Every probe has a minimal experiment that runs on a single CPU workstation in days, not weeks.
- **Discipline against novelty bias.** A probe succeeds only if it beats a strong conventional baseline at matched bytes and wall-clock, or demonstrates a capability the baseline lacks.
- **Exactness vs differentiability is the central axis.** Each probe states where it is exact, where it is approximate, and how gradients flow (or do not).

---

## 1. Study order: the eight foundational subjects

The brief lists eight subjects. This is a study order with *why each comes where it does* and *what to read to reach working competence*.

| Order | Subject | Why here | What "working competence" means | Key texts (primary) |
|---:|---|---|---|---|
| 1 | **Linear algebra and tensor operations** | The language of almost every representation and operation; prerequisites for everything else | Can derive SVD, low-rank approximation, tensor decompositions; can estimate storage/compute cost of a layer | Strang *Linear Algebra*; Golub & Van Loan; Kolda & Bader (tensor decompositions) |
| 2 | **Probability, statistics, information theory** | Supplies uncertainty, objectives, and capacity limits; needed to evaluate any memory or representation | Can compute entropy/KL/mutual information; understands exponential families, concentration, PAC-Bayes basics | Cover & Thomas; MacKay *Information Theory, Inference, and Learning Algorithms* |
| 3 | **Calculus, automatic differentiation, optimization** | The machinery of learning; also continuous-time state | Can derive gradients through a recurrence; understands adjoint method, natural gradient, convex duality | Boyd & Vandenberghe; Goodfellow et al. Ch. 6–8; Baydin et al. (2018) |
| 4 | **Dynamical systems and state-space mathematics** | State evolution, attractors, stability, synchronization — core to any recurrent or iterative architecture | Can analyse fixed points, stability, Lyapunov functions, linearization, discretization | Strogatz *Nonlinear Dynamics and Chaos*; Sontag *Mathematical Control Theory* (parts) |
| 5 | **Associative memory and computational neuroscience** | The theory of content-addressable storage, capacity, interference, and memory dynamics | Can derive Hopfield capacity, understand SDM, fast weights, predictive coding, working memory models | Hopfield (1982); Amit (1989); Kanerva (1988); Hertz, Krogh & Palmer |
| 6 | **Hyperdimensional computing and vector-symbolic algebra** | A concrete alternative representation with binding and composition; tests the limits of distributed symbolic structure | Can implement binding/bundling/unbinding, estimate capacity, understand HRR and sparse VSA | Plate (1995); Kanerva (2009); Schlegel et al. survey; Frady et al. (2020) |
| 7 | **Numerical analysis, integer computation, quantization** | Determines whether any of the above is actually fast and stable on a CPU | Can analyse rounding error, stability, conditioning; can write a blocked int8 kernel; understands QAT | Higham *Accuracy and Stability*; Jacob et al. (quantization); Gholami et al. survey |
| 8 | **Learning theory, generalization, complexity** | Tells us what is learnable, what generalizes, and what is computationally feasible; prevents chasing impossibilities | Can state capacity/generalization bounds, circuit-complexity limits, and what they imply for a candidate | Shalev-Shwartz & Ben-David; Arora & Barak (parts); Sanford et al. (2023) on transformers and sparse averaging |

**How to study:** for each subject, read one primary text and implement one small numerical experiment from the probe list. The goal is not encyclopedic knowledge but the ability to *estimate cost, capacity, and failure mode* of a candidate mechanism on the back of an envelope.

---

## 2. Five mathematics probes

These are chosen because they target the absences identified in [08](08_mathematics_inventory.md) §5: discrete algebra, sets, lattices, dynamics, codes, and physics-derived structure. Each is a *mathematical question with a small experiment*, not an architecture proposal.

### Probe M1 — Set- and multiset-valued memory

**Question.** Can a neural memory represent and operate on sets/multisets exactly enough to support membership, union, intersection, and cardinality, while remaining learnable?

**Why it matters.** Attention computes a weighted sum over items — a multiset *aggregate*, not a set *algebra*. Many memory queries are set queries: "all facts about X," "everything that changed," "which sources agree." Softmax loses cardinality and membership.

**Mathematical core.** A set is characterized by its indicator function; a multiset by a multiplicity function $m: \mathcal{U}\to\mathbb{N}$. Candidate representations: (a) a learned sketch (e.g., a Count-Min or HyperLogLog-like differentiable sketch); (b) a set-transformer-style token set with a learned membership head; (c) a lattice-valued membership vector (fuzzy set) with t-norm/t-conorm operations for intersection/union.

**Minimal experiment.** Synthetic task: store $N$ items (some duplicates) in memory; query membership, cardinality, union, and intersection. Compare softmax attention over slots, a learned sketch, a fuzzy-set membership vector, and an exact hash table (upper bound). Measure exact-match accuracy, bytes, latency, and behaviour as $N$ grows past the training range.

**Falsified if:** no learnable representation beats softmax on set operations at matched bytes, or exact set operations require memory that grows linearly without any learnable compression.

---

### Probe M2 — Lattice- and belief-valued epistemic states

**Question.** Does a richer truth structure than a scalar probability improve conflict detection, calibration, and update behaviour?

**Why it matters.** Memory Fabric's ELLA requires provisional, verified, disputed, and conflicting states to remain distinct. Scalar confidence cannot distinguish "unknown" from "uncertain" or "conflicting." Lattices, bilattices, belief functions, and subjective logic are the established mathematical tools.

**Mathematical core.** A bilattice has two orders (truth and information); a belief function assigns mass to subsets; a subjective-logic opinion is $(b, d, u, a)$ with $b+d+u=1$. Each has combination rules (e.g., Dempster's rule, consensus operator) with different behaviour under conflict.

**Minimal experiment.** Use a synthetic evidence stream with (a) corroborating independent sources, (b) dependent/paraphrased sources, (c) direct contradictions, (d) retractions. Compare scalar confidence, bilattice, Dempster–Shafer, and subjective logic on conflict detection rate, calibration, and ability to recover the true state after a retraction. No neural network required; this is a state-algebra comparison.

**Falsified if:** the richer states give no measurable improvement over scalar confidence on any of the four scenarios, or their combination rules are unstable under dependent evidence.

---

### Probe M3 — Multi-timescale memory dynamics

**Question.** Do leaky activation plus slow consolidation dynamics improve retention and interference compared with static relevance scores?

**Why it matters.** LADC and consolidation are central to Ember semantics. Most memory systems use a static relevance score; a dynamical system gives hysteresis, recency, and recoverable latency.

**Mathematical core.** Two-timescale system: fast activation $a_i(t+1) = (1-\gamma)a_i(t) + \eta\sum_j A_{ij}a_j(t) + \xi_i(t)$ and slow consolidation $c_i(t+1) = (1-\delta)c_i(t) + \delta\,\mathbb{1}[a_i > \theta]$. Retrieval uses $a_i$ and $c_i$ jointly.

**Minimal experiment.** A stream of facts: some recurring, some one-off, some contradictory, some later retracted. Compare static relevance (e.g., recency-weighted cosine), single-timescale decay, and two-timescale dynamics on: retention of recurring facts, forgetting of stale facts, recovery of latent facts from a strong cue, and interference when the store is full. Match memory bytes across conditions.

**Falsified if:** dynamics give no retention or interference advantage at matched capacity, or they are unstable under low-precision arithmetic.

---

### Probe M4 — Error-correcting and rate–distortion-coded memory

**Question.** Can coding theory improve the bytes-per-reliable-memory frontier of associative storage?

**Why it matters.** The compact code target (~40–160 B/slot) is a rate–distortion problem. Error-correcting codes make memories robust to quantization noise, partial corruption, and approximate retrieval. Hashing/sketching gives sublinear retrieval.

**Mathematical core.** Rate–distortion theory gives the minimum bits to represent a source at a given distortion; linear codes add redundancy; locality-sensitive hashing gives sublinear candidate search with probabilistic guarantees.

**Minimal experiment.** Take a fixed set of embeddings from a small language model as "memories." Compare (a) dense float32, (b) product-quantized int8, (c) a learned discrete codebook with a decoder, (d) a codebook plus an error-correcting outer code, and (e) a sketch-based index. Plot recall@k and exact-recall accuracy against bytes per slot and query latency on CPU.

**Falsified if:** coding/sketching cannot beat naive quantization on the rate–recall curve, or the error-correction overhead exceeds its robustness benefit at realistic noise levels.

---

### Probe M5 — Non-normal operators and transient memory

**Question.** Do non-normal linear operators (whose eigenvalues do not predict their short-term behaviour) give a useful transient memory advantage over normal/contractive recurrence?

**Why it matters.** Most recurrent stability analysis uses eigenvalues. Non-normal matrices can exhibit large transient amplification and long-lived memory before decaying — a mathematical resource for working memory that is largely ignored in architecture design.

**Mathematical core.** For a matrix $A$, the pseudospectrum and numerical abscissa determine transient growth; the Kreiss constant bounds it. A non-normal operator can act as a short-term amplifier and delay line.

**Minimal experiment.** Compare a normal contractive recurrent layer, a non-normal layer initialized near a Jordan-block-like structure, and a standard gated recurrent layer on a delayed-copy and working-memory task at matched parameters and state bytes. Measure memory horizon, stability, and sensitivity to quantization.

**Falsified if:** non-normal layers give no memory-horizon gain at matched state bytes, or they are too numerically fragile to train reliably.

---

### Optional probes (second wave)

- **M6 — Gauge/connection binding:** binding as parallel transport along role edges; test role–filler recall with holonomy as a consistency check.
- **M7 — Semigroup/monoid state machines:** learned finite semigroups as exact sequence-state layers for counting and regular structure.
- **M8 — Sheaf-valued contextual memory:** local memory sections glued across contexts; test context-dependent validity.
- **M9 — Belief propagation as retrieval:** factor-graph retrieval over typed memories for multi-hop and conflict resolution.
- **M10 — Koopman/transfer-operator memory:** learn a linear lifted representation of nonlinear memory dynamics; test long-horizon recall.

---

## 3. Experiment protocol

All probes follow the shared discipline already established in [05_minimal_experiments.md](05_minimal_experiments.md):

1. **One harness, many mechanisms.** Common data generators, evaluation functions, byte accounting, and timing.
2. **Four matched budgets:** parameters, stored bytes, compute (FLOPs or ops), measured CPU wall-clock.
3. **Strong baselines.** For each probe: the conventional mechanism (softmax attention, scalar confidence, static relevance, dense float, contractive recurrence) tuned as well as the candidate.
4. **Three seeds minimum**; report mean and spread; pre-register the primary metric and kill criterion.
5. **Scaling check.** Where feasible, run at two sizes to see whether any advantage grows or shrinks.
6. **Byte-exact accounting.** Report payload bytes, metadata bytes, and index bytes separately (this matters for Fabric).
7. **Numerical stability check.** Repeat the best condition in int8 or with reduced precision to see if the advantage survives on CPU.

---

## 4. Relationship to the Memory Fabric verification ladder

The Memory Fabric goal book defines G0–G9 and a verification ladder. The probes here are *upstream* of that ladder: they ask which mathematical formalisms Fabric should adopt before its implementation is optimized.

| Fabric goal | Relevant probe |
|---|---|
| G1 Ember cognitive fidelity (append-only, supersession, activation, conflict, consolidation, ELLA) | M2 (epistemic states), M3 (dynamics), versioned-memory claim in [09](09_memory_fabric_as_neural_substrate.md) §6 |
| G2 Fabric-native compact representation | M4 (coding/rate–distortion), M1 (set representation) |
| G3 Zero memory text-token consumption | Integration contract in [09](09_memory_fabric_as_neural_substrate.md) §4 |
| G4 No external RAG dependency | [09](09_memory_fabric_as_neural_substrate.md) §4 |
| G5 Zero/low additional prefill compute | [09](09_memory_fabric_as_neural_substrate.md) §4.1 patterns A–C |
| G7 One Fabric, multiple models | Shared model-independent representation; [09](09_memory_fabric_as_neural_substrate.md) §7 Q5 |
| G9 Scale and observability | M4 (sketches), M5 (stability) |

**Recommendation:** run M2 and M3 first. They are cheap, require no neural training, and directly test whether Fabric's distinctive semantics (epistemic state, activation dynamics) have a sound mathematical basis. Run M1 and M4 next. M5 is a higher-risk linear-algebra probe that can run in parallel.

---

## 5. What would count as a discovery

A probe produces a *usable mathematical result* if it shows one of:

1. **A capacity or efficiency frontier improvement:** e.g., a set representation that answers membership/cardinality exactly at sublinear bytes; a coded memory that dominates quantization on rate–recall.
2. **A capability the conventional mechanism lacks:** e.g., a truth state that separates unknown from conflicting; a recurrent operator with a longer memory horizon at equal state.
3. **A clean impossibility or limit:** e.g., proving that a proposed representation cannot support a required operation within a byte budget. Negative results are first-class and should be logged.

A probe that only shows "it works on a toy task with more parameters" is not a discovery.

---

## 6. First 30 days (study + probes)

| Days | Study | Probe work |
|---|---|---|
| 1–5 | Linear algebra, probability/information theory refresher; read the programme charter and Memory Fabric goal book | Set up a shared experiment harness (data generators, byte accounting, CPU timing) |
| 6–10 | Associative memory theory (Hopfield capacity, SDM, fast weights); random matrix theory basics | Implement M2: scalar vs bilattice vs Dempster–Shafer vs subjective logic on evidence streams |
| 11–15 | Dynamical systems (fixed points, stability, Lyapunov, discretization) | Implement M3: static vs single-timescale vs two-timescale memory on a fact stream |
| 16–20 | Coding theory and rate–distortion basics; quantization | Implement M4: dense vs quantized vs codebook vs coded vs sketch on rate–recall |
| 21–25 | Sets, lattices, order theory; set transformers and fuzzy sets | Implement M1: softmax vs sketch vs fuzzy membership on set queries |
| 26–30 | Non-normal matrix theory; semigroups and automata | Implement M5: normal vs non-normal vs gated recurrence on delayed copy; write up all five probe reports and a go/no-go note |

**Outputs at day 30:** five short probe reports with matched-budget results and kill/keep decisions; a revised list of mathematical formalisms for Fabric; a note on which probes deserve a second wave (M6–M10).

---

## 7. Summary

- Study the eight subjects in order, but always alongside a small implementation.
- The five first-wave probes target the most fertile absences: **sets/multisets, lattices/belief states, multi-timescale dynamics, coding/rate–distortion, and non-normal operators**.
- Each probe has a cheap CPU experiment, a strong conventional baseline, and a falsification criterion.
- Memory Fabric is the natural first application: M2 and M3 test its epistemic and dynamical semantics directly; M1 and M4 test its compact-representation goal; M5 is a general linear-algebra probe.
- No architecture is selected. The output of this round is a set of mathematical facts about what works, what does not, and what is impossible.
