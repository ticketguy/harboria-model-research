# 01 — Alternative Model Architecture Research

**Programme:** Harboria Labs Foundational Model Research  
**Version:** 0.1 · **Date:** 24 December 2026  
**Purpose:** Define the architecture research space without prematurely choosing a winning design.

## 1. Framing: do not confuse a mechanism with a model

A foundation model is more than an inference loop or a set of facts. It needs a representation that can be learned, computations that can transform and compose that representation, a learning process, and a way to produce useful outputs across tasks.

The supplied C11 seed engine is a useful demonstration of explicit concepts, signed evidence and forward chaining. It is not yet a foundation model: its vocabulary and rules are manually fixed, its negation scope is simplistic, and its inference is one-shot because each rule can fire only once. It does not learn representations from data or generate open-ended language. Preserve it as a small symbolic baseline or mechanism experiment; do not let it define the entire architecture.

The research should separate at least four artefacts:

1. **Authored knowledge:** explicit facts, rules, ontologies or hand-designed structures supplied by a person or compiler.
2. **Learned parameters:** structures modified by training or adaptation from data.
3. **Compiled model representation:** the serialized form used for efficient execution.
4. **Inference procedure:** the algorithm that updates state and produces outputs from the model.

A model may combine these, but the contribution of each must be measurable.

## 2. Architecture dimensions

### A. Representation: what is the model's internal language?

Investigate alternatives rather than assuming a single vector space.

Candidate families:

- Dense continuous vectors and tensors.
- Sparse distributed representations.
- Binary, bipolar or ternary high-dimensional vectors.
- Vector-symbolic / hyperdimensional representations with binding and bundling operations.
- Typed entity-relation structures or graphs.
- Structured slots, registers or feature maps.
- Hybrid representations in which symbolic bindings coexist with distributed learned features.

Research questions:

- How is identity represented across context?
- How are entities, attributes, roles, order and relations bound together?
- Can a representation compose without collisions as the number of concepts grows?
- How does it express uncertainty, ambiguity and incomplete evidence?
- Can representations be learned from raw data, or do they require hand-authored symbol systems?
- Does a compact representation preserve information needed for language generation?

Key experiment: test binding and unbinding on synthetic relational tasks such as `Alice gave Bob a key` versus `Bob gave Alice a key`, with held-out entity names and reordered sentences. Measure role-binding accuracy, collision rate and degradation as the number of stored items grows.

### B. Memory and association: how does information become retrievable?

Candidate families:

- Sparse associative tables and indexed fact structures.
- Modern Hopfield / energy-based associative memories.
- Content-addressable memory.
- Hyperdimensional memory and vector-symbolic binding.
- Differentiable or non-differentiable external memory.
- Multi-timescale memory: working state, episodic records, semantic structure and learned parameters.

Research questions:

- Does retrieval return one pattern, a weighted combination or a structured set of relevant facts?
- How does the system handle noisy cues, partial matches and competing memories?
- How are false associations prevented?
- Can the model update a memory without corrupting unrelated memories?
- What is the capacity/interference curve under CPU memory constraints?

Important qualification: modern Hopfield networks are a serious associative-memory line, but their update rule has a documented mathematical equivalence to Transformer attention in the cited formulation. They are a source of mechanisms and analysis, not proof that every Hopfield-derived design is structurally independent of attention.

### C. Dynamics and sequence processing: how does computation unfold?

Candidate families:

- Recurrent neural computation.
- State-space models and input-dependent state updates.
- Attractor dynamics and iterative settling.
- Energy-based inference and relaxation.
- Event-driven sparse state transitions.
- Discrete program-like update systems.
- Hybrid fast/slow state systems.

Research questions:

- Does the model update state once per input, through multiple internal steps, or via event-triggered computation?
- How is information retained or forgotten over long sequences?
- What determines when internal computation should stop?
- Can an iterative process converge, oscillate, or diverge, and how are those cases detected?
- How are content-dependent operations performed without conventional attention?

Mamba is a useful non-Transformer sequence-model reference: its selective state-space mechanism demonstrates that language-capable sequence models need not use standard Transformer attention blocks. It remains a learned neural architecture and does not settle the question of alternative learning or a wholly new representational foundation.

### D. Computation and weights: what does a parameter mean?

Candidate families:

- Dense real-valued weights.
- Low-bit, ternary or binary weights.
- Sparse, structured and block-sparse weights.
- Lookup tables and vectorized lookup kernels.
- Explicit tables encoding relationships or rules.
- Program-like parameters that map to inspectable operations.
- Mixed parameter formats chosen by layer or function.

Research questions:

- Can parameters have interpretable, inspectable semantics without sacrificing learning capacity?
- Can model computation be expressed using additions, comparisons, table lookups and sparse updates?
- Which operations are actually memory-bound on CPU?
- When do lookups outperform arithmetic, and when do cache misses erase the benefit?
- Can a system update only the parameters implicated by an error?

Weight-space programming is relevant because recent work shows frontier models can write small architectures or sparse fact tables directly into parameter structures without ordinary gradient training. However, the reported result is bounded and benchmark-specific; it does not establish a general learned foundation model. Keep authored weight programming and data-driven learning as separate experimental tracks.

Vec-LUT is primarily an inference-kernel and memory-layout result for ultra-low-bit models. It can inform CPU execution, but lookup acceleration alone does not define a new model architecture. Likewise, BitNet's ternary weights are implemented in a Transformer-based architecture, so BitNet is a CPU/low-bit baseline rather than evidence of a non-Transformer design.

### E. Learning: how does the model acquire capability?

The learning policy is intentionally open. Investigate multiple families:

| Family | Candidate mechanisms | Questions |
|---|---|---|
| Gradient-based | Backpropagation, local gradients, blockwise or truncated gradients | What is the strongest capability baseline and what is the actual CPU cost? |
| Local / layerwise | Forward-Forward, local objectives, contrastive local updates | Can local learning scale beyond small demonstrations? |
| Associative / correlation-based | Hebbian-style updates, correlation learning, memory consolidation | Can it learn robust compositional features instead of storing examples? |
| Predictive / energy-based | Predictive coding, equilibrium-style updates, energy minimization | Can prediction error drive useful representation learning? |
| Structural / programmatic | Rule induction, architecture search, weight-space programming | Can structure be discovered and corrected with bounded evaluation? |
| Evolutionary / search-based | Evolution strategies, genetic or population-based search, discrete optimization | Where is search competitive, and how does cost scale? |
| Hybrid | Local updates plus occasional global optimization; learned features plus explicit memory | Do combined methods outperform each component fairly? |

Every method must be tested on the same data and capability targets where feasible. A method that learns a small lookup table may be useful for one component but is not automatically a viable general language learner.

### F. Language interface: how does the model represent text?

Do not assume byte-level processing is automatically superior to subword tokenization. Compare:

- Byte/character-level encodings.
- Learned subword units.
- Hierarchical chunks or learned variable-length units.
- Structured linguistic features combined with learned embeddings.
- Latent or predictive sequence codes.

Measure sequence length, learnability, compositionality, rare-word handling, multilingual robustness, memory use and generation quality. A hand-built lexical map can bootstrap toy experiments; it cannot be the sole language interface for a general-purpose model.

### G. Knowledge, context and adaptation

Separate three problems that are often conflated:

- **Context processing:** use information available in the current interaction or sequence.
- **Persistent memory:** store and retrieve information across interactions or training episodes.
- **Parameter learning:** change the model's learned competence from data.

Research how each operates, what is stored where, when updates happen, and how stale or contradictory information is handled. Define forgetting, provenance, uncertainty and memory isolation explicitly.

### H. Output and generation

The model must eventually generate coherent, open-ended language rather than only classify or retrieve. Explore whether generation is:

- Autoregressive over tokens, bytes or learned units.
- Iterative refinement of a structured latent state.
- Plan/realize generation with learned language realization.
- A hybrid of discrete structure and learned sequence generation.

Test whether output generation reflects the model's learned internal state or merely delegates language production to an external foundation model. External LLM generation must not be hidden inside the deployed model's capability claims.

## 3. Candidate research tracks

These are parallel hypotheses, not a final architecture proposal.

### Track 1 — Associative / weight-space models

Study sparse memory structures, content-addressable retrieval, explicit parameter semantics, and model-generated or learned knowledge tables. Key challenge: move from fact retrieval to abstraction and compositional generalization. Test both hand-authored and learned memories.

### Track 2 — Hyperdimensional / vector-symbolic models

Study high-dimensional distributed codes, binding, bundling, permutation, similarity and cleanup memory. Key challenge: reliable learning and language-scale expressivity, rather than only robust symbolic operations.

### Track 3 — Dynamical / state-space / attractor models

Study recurrent and state-space models, fixed-point computation, attractor retrieval, iterative state transitions and long-range sequence processing. Key challenge: stable, selective, content-dependent computation with predictable CPU cost.

### Track 4 — Sparse discrete / integer-native computation

Study ternary/binary/sparse representations, integer update rules, event-driven activation and lookup-table computation. Key challenge: show that the representation preserves learning and language capability, not simply that kernels run quickly.

### Track 5 — Alternative learning systems

Study local learning, Forward-Forward, Hebbian and predictive mechanisms, evolutionary methods, architecture search and hybrid training. Key challenge: sample efficiency and capability at scale.

### Track 6 — Hybrid model synthesis

Only after the individual tracks have measurable results, investigate combinations such as distributed representations plus associative memory, state-space sequence processing plus local learning, or learned representations plus explicit structured memory. Hybridization must solve a demonstrated limitation, not accumulate fashionable components.

## 4. Candidate baseline families

The programme needs baselines that answer different questions:

1. **Small Transformer:** reference for ordinary learned language modeling and capability per parameter / training budget.
2. **Small state-space or recurrent model:** compare sequence processing without standard attention.
3. **Low-bit CPU model such as BitNet:** compare execution efficiency and resource use; note that BitNet is still Transformer-based.
4. **Associative memory / Hopfield baseline:** compare retrieval and pattern completion.
5. **HDC/VSA baseline:** compare structured binding and compositional operations.
6. **Hand-authored sparse fact-table baseline:** reproduce the relevant weight-space programming style and measure its actual scope.
7. **Simple symbolic rule engine:** preserve the C11 seed as a transparent deterministic reasoning baseline, not a foundation-model baseline.

Where possible, compare models at similar parameter counts, training examples/tokens, CPU time and memory budgets. Cloud frontier models may be qualitative or task-performance reference points, but they are not fair CPU-local baselines.

## 5. Hypotheses to test

Each hypothesis must have an explicit falsification condition.

| ID | Hypothesis | Initial test | Falsification signal |
|---|---|---|---|
| H1 | Sparse associative memory can support useful retrieval with less compute than dense retrieval for selected workloads. | Noisy partial-cue retrieval across increasing memory sizes. | Retrieval quality or latency collapses under modest noise/scale. |
| H2 | Distributed vector-symbolic codes can bind roles and relations robustly. | Bind/unbind and role-filler tasks with unseen symbols and increasing interference. | Role confusion or collision grows too quickly to support compositional use. |
| H3 | Iterative state dynamics can perform multi-step computation without attention. | Controlled sequence and relational reasoning tasks with convergence/cycle measurement. | Unstable dynamics or no generalization beyond hand-coded transitions. |
| H4 | A non-backpropagation learning method can learn reusable structure. | Train on synthetic compositional tasks, test on unseen combinations. | It memorizes training instances or requires prohibitive examples/compute. |
| H5 | Integer/sparse/lookup computation can materially improve CPU performance without unacceptable capability loss. | Same operation and model task measured against dense baseline. | Speedup disappears at realistic batch/context sizes or quality loss is severe. |
| H6 | Weight-space programming can be combined with data-driven learning. | Compare hand-authored, learned and hybrid memories on held-out task families. | Manual structure carries all performance, with no robust learning contribution. |
| H7 | A new representation can support language generation rather than only structured prediction. | Train small next-unit or structured generation tasks with held-out compositions. | Output remains templated, retrieval-only or unable to model sequence structure. |

## 6. Architecture selection criteria

Score candidates on separate axes; do not compress everything into one subjective rating.

- Learning capability and sample efficiency.
- Compositional and out-of-distribution generalization.
- Language modeling and generation quality.
- Memory capacity, interference and update behavior.
- Long-context and sequence behavior.
- CPU latency, throughput, memory use and energy where measurable.
- Training compute and implementation complexity.
- Debuggability, provenance and reproducibility.
- Scalability and compatibility with future ASI execution.

Do not select an architecture until it has cleared the learning and generalization gates. A beautiful memory primitive is not enough.

## 7. Initial literature anchors

See [`REFERENCES.md`](REFERENCES.md) for citations and limitations. The first reading set should cover weight-space programming, associative memory, vector-symbolic / hyperdimensional computing, state-space sequence models, alternative learning methods, low-bit CPU inference and generalization benchmarks.
