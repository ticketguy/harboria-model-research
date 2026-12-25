# Architectural Research Survey: Beyond the Transformer for a CPU-First Foundation Model

**Harboria Labs — Foundational Model Research Programme**  
**Deliverable 1 of 7 · 2026-12-24 · Research only; no architecture selected**

> **Epistemic key.** **[E]** established (theorem, replicated result, or basic engineering fact); **[P]** published claim from a primary paper or technical report (not necessarily replicated or peer-reviewed); **[H]** plausible hypothesis inferred from evidence; **[S]** the author's speculation or programme-level judgement. Citations are to primary sources where possible. See [references.md](references.md). This pass had no live web access; bibliographic details should be verified before external circulation, and 2026 literature is not systematically covered (programme-register 2026 items are noted in §12).

---

## 0. Executive summary

1. **"Replace the Transformer" is the wrong first target.** The Transformer is a particular composition of three primitives: content-addressable associative memory (attention), learned feature transforms (MLP), and end-to-end gradient-based training at scale. A credible alternative must improve the *Pareto frontier* of quality, sample efficiency, memory, and CPU wall-clock, not merely use different mathematics. [E/S]
2. **The binding constraints at foundation scale are not elegance.** They are associative recall and in-context learning, optimization stability, long-context memory, data efficiency, and hardware throughput. Any candidate that fails exact recall or credit assignment over long sequences will not reach general language competence, however attractive its physics or biology. [E/H]
3. **Associative memory is the most productive unifying lens.** Hopfield networks, sparse distributed memory, fast weights, linear attention, and the delta rule are closely related views of content-addressable read/write. Modern Hopfield networks show attention is a memory-retrieval update; delta-rule linear attention shows online regression can replace the KV cache. This is where theory can genuinely inform a new architecture. [E/P]
4. **Pure fixed-state sequence models face an information-theoretic recall wall.** Exact copying of arbitrary sequences requires state that grows with sequence length; fixed-state SSMs/RNNs provably fail unbounded copying unless augmented. This does not make them useless for language, but it predicts that the strongest non-Transformer backbones will be **hybrids**: cheap recurrent state for most tokens, plus sparse exact memory for recall. [E/P]
5. **Sparse and structured weight representations are the highest-certainty CPU lever.** Mixture-of-experts, product-key memory, block/structured matrices, low-bit weights, and retrieval all decouple parameter capacity from active compute or improve cache behaviour. Most are compatible with several backbones. Unstructured sparsity is *not* a CPU win by itself; memory layout determines whether sparsity is real speed. [E/P]
6. **Lookup and retrieval are components, not a theory of intelligence.** kNN-LM and RETRO demonstrate that nonparametric memory improves perplexity and factuality without gradient updates. A table cannot compose, reason, or generalize by itself; its value is in supplying long-tail knowledge and fast adaptation to a learned reasoner. [E/P]
7. **Hyperdimensional computing / vector-symbolic architectures (HDC/VSA) are scientifically interesting and strategically high-risk.** They offer binding, superposition, and role–filler structure with bit-parallel CPU operations. Demonstrated workloads are small-scale classification and cognitive modelling; capacity limits, deep-binding noise, and the lack of a competitive language-learning method are unsolved. Treat VSA as a candidate binding/working-memory module, not a backbone. [E/P/H]
8. **Attractor networks and reservoir computing are conceptually important but weak foundation-model candidates.** They explain working memory, pattern completion, and iterative settling; modern Hopfield is already attention. Fixed reservoirs and continuous-time ODEs underperform trained deep sequence models and are expensive to iterate on CPU. The best use is as an inference-time reasoning/settling module tested at equal FLOPs. [P/H]
9. **Backpropagation should remain the default learning rule.** Local, predictive-coding, equilibrium-propagation, forward-forward, feedback-alignment, and gradient-free methods have real scientific value, but none has demonstrated loss/compute scaling comparable to backprop on language at foundation scale. The most promising non-backprop roles are auxiliary objectives, memory-write rules, and test-time adaptation. [E/P/H]
10. **The strongest overall direction is a CPU-native factorized hybrid:** a gated linear-recurrent or state-space backbone, a small number of content-based recall/memory layers, sparse structured knowledge memory (product keys / routed experts / low-bit weights), and an optional external retrieval store. Backprop trains the core; local or delta-rule updates can manage fast memory. This is a *research thesis*, not a selected architecture. [S]
11. **HDC, attractor-only, lookup-only, gradient-free, and manually ruled systems are not on the critical path to general-purpose foundation capability.** Each deserves a focused falsification probe only if it can be tested against a strong dense Transformer baseline at matched parameters, memory, and wall-clock.
12. **Recommendation:** run the minimal experiment set in [05_minimal_experiments.md](05_minimal_experiments.md) before committing to any architecture. The first experiment should be a CPU roofline and associative-recall capacity study, not a language-model build.

---

## 1. Framing: what is actually being compared?

### 1.1 The Transformer baseline, stated fairly

A decoder-only Transformer layer is, schematically,

$$
\begin{aligned}
Q &= XW_Q,\quad K = XW_K,\quad V = XW_V \\
A &= \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V \\
H &= \operatorname{LN}\!\left(X + \operatorname{Attn}(X)\right) \\
Y &= \operatorname{LN}\!\left(H + \operatorname{MLP}(H)\right)
\end{aligned}
$$

with causal mask $M$, learned embeddings, positional encoding (commonly RoPE), and a vocabulary projection. Per layer the main projections and a $4d$ MLP hold roughly $12d^2$ parameters. Three properties matter for this survey:

- **Content-based addressing.** Attention compares every query to every stored key and returns a weighted mixture of values. This is associative memory with soft, differentiable lookup. [E]
- **Large-scale parallelism over sequence position.** Teacher-forced training computes all positions in parallel, which is why Transformers train efficiently on accelerators. [E]
- **Exact recall via the KV cache, at growing cost.** During autoregressive decoding, every token reads all previous keys and values; cache size and per-token attention cost grow linearly with context (quadratic total attention computation before caching). This is the central inefficiency that SSMs, linear attention, and retrieval architectures attack. [E]

The Transformer is not merely a "conventional" choice: it is the current incumbent on broad language benchmarks, and its scaling behaviour is the best-characterized in the field. The Chinchilla-style relation—roughly 20 training tokens per parameter for compute-optimal training—is an empirical baseline against which alternatives must be measured. The hardware lottery is real: Transformer success is partly due to years of kernel, compiler, and memory-hierarchy co-design. A CPU-first programme cannot ignore that ecosystem without paying a large opportunity cost. [P/S]

### 1.2 The CPU-first constraint changes the objective

On a CPU, dense matrix multiplication is still the friendliest operation: multiple SIMD lanes, predictable memory access, and mature libraries. The difference from GPUs is the memory hierarchy:

- **Prefill/training** is compute-bound for large batches but limited by DRAM bandwidth at batch size 1.
- **Autoregressive decode** is overwhelmingly memory-bandwidth-bound: each token streams the active weight bytes from DRAM. A recent empirical roofline of the ASI runtime on a 2-core Broadwell laptop illustrates the regime: decode throughput was governed by active weight bytes streamed per token rather than peak FLOPS. [P — from the separate ASI technical report; not a comparison to the architectures below]
- **Cache locality is a first-order architectural property.** Random lookup tables, irregular sparsity, dynamic routing, and large embeddings can destroy effective bandwidth even when nominal FLOPs are low. [E]
- **Training on CPU is the bottleneck, not inference.** A CPU-first programme can prototype 1–50M parameter models in C11, but foundation-scale pretraining is not realistic on a small CPU cluster. The practical split is CPU-native inference/runtime with offline training on whatever accelerator is available; that separation should be explicit from the start. [S]

This yields a clearer design objective: minimize **wall-clock and bytes per token at a fixed quality level**, not theoretical operations. The comparison matrix therefore scores CPU fit on memory behavior, not FLOP count alone.

### 1.3 Questions applied to every direction

For each of the eight requested directions this survey asks:

1. What is the mathematical object and update rule?
2. What has actually been demonstrated, and at what scale?
3. What remains unsolved, and why is it hard?
4. Could it plausibly support general-purpose intelligence, alone or as a module?
5. What is its CPU execution profile?
6. How could it learn and generate language?
7. What experiment would falsify its central assumption?

### 1.4 Discipline constraints

- **Transformers are not assumed inferior.** Alternatism is not evidence. The burden of proof is on the challenger to win at matched compute, parameters, memory, and engineering effort.
- **Gradient-free learning is not assumed better.** Backpropagation computes exact reverse-mode gradients in one backward pass. Local rules must show a scaling or efficiency advantage, not merely biological plausibility.
- **Manually authored rules are not a general intelligence architecture.** Rules can express verifiable algorithms and constraints; they do not by themselves acquire open-ended concepts, language, or robustness. Neuro-symbolic hybrids are evaluated as hybrids, and only where the symbolic part is learned into or verified by search.
- **No free lunch.** Every architecture encodes inductive bias. The question is whether the bias matches language and the CPU's cost structure.

---

## 2. Direction 1 — Associative-memory architectures

### 2.1 Mathematical foundation

An associative memory stores pairs $(k_i, v_i)$ and retrieves a value from a cue. Four mathematical families matter.

**Classical Hopfield network.** With $N$ binary neurons and $P$ stored patterns $\xi^\mu \in \{-1,+1\}^N$, the Hebbian weight matrix is

$$
W = \sum_{\mu=1}^{P} \xi^\mu (\xi^\mu)^\top,\qquad
x_{t+1} = \operatorname{sgn}(W x_t).
$$

The energy $E(x) = -\tfrac12 x^\top W x$ decreases under asynchronous updates, so the dynamics converge to fixed points or 2-cycles. The classic asymptotic capacity is $P \approx 0.138N$ patterns for random patterns, with a sharp retrieval phase transition. [E]

**Modern continuous Hopfield network.** Replace the binary state with a vector $\xi \in \mathbb{R}^d$ and patterns $X \in \mathbb{R}^{N \times d}$. The update

$$
\xi_{\text{new}} = X\,\operatorname{softmax}\!\left(\beta X^\top \xi\right)
$$

is exactly a softmax attention read with keys = patterns, values = patterns, and inverse temperature $\beta$. With appropriate $\beta$ and well-separated patterns, storage capacity becomes exponential in $d$ rather than linear in $N$; the price is that the energy landscape acquires metastable states and the retrieval is a one-step (or iterated) softmax rather than a guaranteed fixed-point descent. Ramsauer et al. showed this correspondence formally and connected attention layers to Hopfield updates. [P]

**Sparse Distributed Memory (SDM).** Kanerva's SDM stores bits at hard locations distributed in a high-dimensional address space. Writing activates locations within Hamming radius $r$; reading takes a majority vote from activated locations. Reads approximate a softmax-like content-addressable retrieval in the sparse regime, and attention has been argued to approximate an SDM read. SDM provides explicit, inspectable addressing and a natural theory of capacity versus address dimension and radius. [E/P]

**Linear associative memory and fast weights.** A matrix $W \in \mathbb{R}^{d_v \times d_k}$ can store $N$ pairs as $W = VK^\top$ (Hebbian sum) or $W = VK^+$ (pseudoinverse). For online writes, the normalized delta rule is

$$
W_t = W_{t-1} + \eta_t \left(v_t - W_{t-1} k_t\right)\frac{k_t^\top}{\varepsilon + \|k_t\|^2},
$$

which is online gradient descent on the reconstruction loss $\|v_t - W k_t\|^2$. With orthogonal unit keys and $\eta=1$, one write stores the pair exactly. Linear attention is the additive (Hebbian) special case; DeltaNet and gated delta-rule models use the error-correcting update. Recursive least squares (RLS) replaces the scalar step with a full preconditioner $P_t$ and is the exact least-squares online solution at $O(d^2)$ state and compute per token. [E/P]

**Key-value memory layers.** A product-key memory stores $M = m_1 m_2$ slots indexed by pairs $(k^{(1)}_{i}, k^{(2)}_{j})$. A query scores only $O(\sqrt M)$ candidate keys per level and returns a sparse softmax mixture of values. This makes memory capacity grow faster than FLOPs. The Transformer MLP itself can be read as a key–value memory: first-layer rows act as keys, second-layer rows as values, and the hidden activation selects an address. [P]

**External differentiable memory.** Neural Turing Machines and Differentiable Neural Computers attach a read/write memory matrix to a controller and learn addressing with soft attention. They are the canonical "memory-augmented neural network" and the clearest demonstration that discrete algorithmic behaviour can be learned end-to-end at small scale. [P]

### 2.2 Demonstrated capabilities

- Content-addressable pattern completion and denoising in Hopfield networks; capacity theorems and phase transitions are well established. [E]
- Attention–Hopfield equivalence, and attention–SDM approximation arguments, provide a mathematical bridge between memory theory and LLM computation. [P]
- kNN-LM augments a pretrained language model with a nonparametric datastore at inference; the original paper reports a WikiText-103 test perplexity reduction from 18.65 to 16.12 without additional training, and domain adaptation gains. [P]
- RETRO retrieves from a two-trillion-token database and reports Pile performance comparable to much larger dense models (GPT-3 175B, Jurassic-1 280B) with roughly 25× fewer parameters, using retrieval during pretraining rather than post hoc. [P]
- Product-key memory layers improve language-model quality at fixed FLOP budgets in the original large-memory-layer work; the technique has become a standard building block for memory-heavy models. [P]
- Linear-attention and delta-rule models (see Direction 8) demonstrate that fast-weight memory can be trained in parallel and can be competitive with Transformers at small-to-medium scale on some benchmarks. [P]
- Memory-augmented networks (NTM/DNC) learn copy, sort, and associative-recall algorithms in small synthetic settings. [P]

### 2.3 Limitations and unresolved problems

1. **Interference under correlated keys.** Hebbian superposition works beautifully for near-orthogonal random patterns and badly for realistic, correlated semantic keys. The delta rule reduces interference but does not eliminate it when the key matrix is ill-conditioned.
2. **Write policy.** When should a memory be written, overwritten, or forgotten? Most architectures fix the write rule (every token, gated, or attention-based), which conflates importance with recency. Continual-learning memory needs salience, confidence, and conflict resolution.
3. **Credit assignment through retrieval.** Hard nearest-neighbour lookup is non-differentiable; soft retrieval is differentiable but lets gradients smear across many irrelevant entries. Learning *what to store* end-to-end is still unsolved at scale.
4. **Capacity is not free.** An external datastore shifts cost from FLOPs to memory footprint, retrieval latency, and index maintenance. For a CPU-first system, a 2 TB retrieval store is not a foundation-model component; it is a data-centre system.
5. **Memorization versus generalization.** Retrieval can improve factuality while teaching the model to lean on copying. The long-tail benefit is real—some memorization is necessary for rare facts—but causal attribution between parametric learning and retrieval is hard to measure. [H]
6. **Metastability and spurious attractors.** Modern Hopfield networks have exponential capacity under ideal separation but can converge to mixtures of patterns; iterated retrieval needs temperature scheduling or damping.
7. **Training instability of differentiable memory.** NTM/DNC required careful curriculum and still did not scale to open-domain language; later retrieval architectures avoid end-to-end memory addressing by using frozen encoders and vector indexes, which sacrifices learned write policies.

### 2.4 Potential for general-purpose intelligence

Associative memory is necessary but not sufficient. A general reasoner needs (a) fast episodic binding, (b) durable semantic knowledge, (c) compositional computation over retrieved content, and (d) a policy for deciding what to retrieve and what to store. Associative memory architectures address (a) and (b) directly, offer a principled account of in-context learning and copying, and fit naturally with CPU memory hierarchies. They do not by themselves supply (c) or (d); those come from the learned network that queries and updates the memory. The most defensible claim is that **associative memory is the right substrate for a hybrid**, not a complete mind. [H/S]

### 2.5 CPU execution feasibility

- **High** for fast-weight matrices and modern Hopfield updates: a read is a matrix–vector product with a softmax or linear update, both cache-friendly and SIMD-friendly.
- **High** for small external memory with product quantization and in-RAM indexes (tens of MB to a few GB); latency becomes a bandwidth and cache problem, not a compute problem.
- **Medium** for learned product-key memories: top-$k$ selection is irregular but candidate sets are small and can be blocked.
- **Low** for huge disk-backed retrieval at token rate; this is a serving-system question, not a local CPU primitive.
- **Key CPU design variable:** state bytes per token. A $d \times d$ fast-weight matrix at $d=768$ in FP16 is ~1.2 MB per layer; across 12 layers that is ~14 MB of state that must be read and written per token. This can be cheaper than a growing KV cache for long contexts, but only if batch size is small and the matrix stays in cache. [H, arithmetic]

### 2.6 Language learning and generation approaches

1. **Inside the network (fast weights).** Replace or augment attention with a causal linear-attention or delta-rule state per head. Train end-to-end with backprop; generate autoregressively with a fixed-size state. This is the most direct route and is already partially demonstrated by DeltaNet, RWKV, RetNet, and Mamba-adjacent models. [P]
2. **Memory layers in the FFN.** Insert product-key memory between blocks. During generation, a query retrieves a sparse set of value vectors and adds them to the residual stream. Training is end-to-end; generation cost is $O(\sqrt M)$ per layer. [P]
3. **Nonparametric decoding.** Train a standard backbone, then interpolate its next-token distribution with a kNN distribution over a datastore of contexts. This gives large perplexity gains and domain adaptation without retraining but requires an index and increases latency. [P]
4. **Retrieval-conditioned generation.** Retrieve document chunks or memory entries, concatenate them into the context, and let the backbone condition on them (RETRO, RAG). This is the only approach demonstrated at billion-parameter scale, but it is a system architecture more than a new core computational primitive. [P]
5. **Structured episodic scratchpad.** Let the model issue explicit read/write operations to a small key–value store during thought (learned tool use). This is promising for agents but currently requires supervised scratchpad traces and adds control-flow complexity. [H]

### 2.7 Falsification experiments

- **Capacity–state scaling.** On an exact key–value recall task with $N$ random and correlated items, vary state width $m$ and memory slots $M$. A fixed-state model should fail once $N \gtrsim c\,m/\log|V|$; an external-memory hybrid should continue scaling with $M$. If fixed-state recall does not hit the predicted wall, or if memory does not help beyond a small $N$, the central claim is weakened.
- **Write-rule ablation at fixed capacity.** Compare additive Hebbian, delta rule, RLS, and backprop-trained writes on correlated keys, overwrites, and deletions. If the delta rule's advantage vanishes at matched state and compute, H2 in [04_mathematical_hypotheses.md](04_mathematical_hypotheses.md) is false.
- **Generalization-versus-memorization split.** Evaluate retrieval augmentation on (a) randomly held-out examples and (b) compositional/OOD splits where the answer is not in the datastore. If gains exist only on (a) and vanish on (b), memory is acting as a lookup crutch, not a generalizing mechanism.
- **Matched wall-clock comparison.** Compare a memory-augmented model with a dense model at equal RAM, equal decode latency, and equal training FLOPs. Most memory papers compare FLOPs or parameters, not CPU latency; the CPU programme needs the stricter comparison.

### 2.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Hopfield capacity $0.138N$; energy descent for symmetric weights | **E** |
| Softmax attention equals a modern Hopfield update | **E/P** (proven correspondence; capacity claims model-dependent) |
| Attention approximates an SDM read | **P** (theoretical approximation under assumptions) |
| Nonparametric retrieval improves LM perplexity | **P** (replicated in multiple settings) |
| External memory improves factuality/OOD at scale | **P/H** (depends on retrieval quality and task) |
| Fast-weight delta rule beats additive memory on correlated keys | **H** (supported by DeltaNet results; systematic coherence sweep still valuable) |
| Memory alone yields general intelligence | **S** (unsupported) |

**Verdict:** Core research direction; highest theoretical leverage. Pursue as a component of a hybrid backbone and as a source of new write rules. Do not build a "pure memory" language model.

---

## 3. Direction 2 — Hyperdimensional computing and vector-symbolic architectures (HDC/VSA)

### 3.1 Mathematical foundation

HDC/VSA represents symbols, roles, and structures as high-dimensional random vectors $x \in \{-1,+1\}^D$ or $\{0,1\}^D$ (with $D$ typically $10^3$–$10^6$), or as complex/real vectors. Quasi-orthogonality holds with high probability: for independent random $\pm1$ vectors, $\langle x,y\rangle / D$ has standard deviation $1/\sqrt D$, so typical inner products are near zero. Three operators form an algebra:

- **Superposition (bundling):** $s = x_1 + x_2 + \dots + x_n$ (or majority/XOR for binary). The bundle is similar to each constituent, so cosine similarity retrieves the nearest item.
- **Binding:** $c = x \odot y$ (elementwise product / XOR for binary; circular convolution for HRR) creates a new vector dissimilar from both inputs that represents their association. Unbinding uses the inverse: XOR is self-inverse; circular convolution uses $x \circledast y^{-1}$ with approximate inverse via FFT.
- **Permutation:** $\rho^k(x)$ rotates coordinates to encode position or role without changing inner-product structure; repeated permutation encodes order.

A structured representation is built by superposition of bound role–filler pairs:

$$
S = \sum_{i=1}^{n} r_i \odot f_i,
$$

where $r_i$ is a role vector and $f_i$ a filler. Unbinding $S \odot r_i^{-1}$ yields a noisy version of $f_i$, which is cleaned up by nearest-neighbour search in a codebook. This is a distributed, noise-tolerant analog of a record with fields. Holographic Reduced Representations (HRR) and Binary Spatter Codes are canonical variants; Relaxed/Vector Function Architectures and Sparse VSA trade capacity against decode simplicity. [E]

Training in HDC is usually **not** deep backpropagation. A typical classifier encodes an input into a hypervector, then trains a linear readout with one-shot Hebbian accumulation, ridge regression, or a simple perceptron. Some systems use end-to-end learned encoders (hybrid HDC), but the defining promise is learning without gradients and with bit-parallel operations. [P]

### 3.2 Demonstrated capabilities

- **Small-data classification and biosignal processing:** HDC classifiers are competitive with SVMs and small neural networks on EMG, EEG, sensor, and some text classification tasks, often with one-pass training and tiny energy budgets. This is the strongest empirical area. [P]
- **Language geometry / text classification:** Random indexing builds word vectors from context co-occurrence; HDC has been applied to text categorization and language identification at small scale. Joshi, Halseth, and Kanerva's "language geometry" work is a primary reference for VSA-based lexical semantics. [P]
- **Cognitive modelling:** The Semantic Pointer Architecture (Eliasmith and colleagues) uses VSA-like representations to build large-scale cognitive models (e.g., Spaun) that perform simple cognitive tasks. This demonstrates compositionality and neural plausibility, not language mastery. [P]
- **Factoring and factorization:** Resonator networks (Frady, Kent, Olshausen, Sommer) can factor a composite VSA vector into its constituent factors using iterative dynamics, avoiding brute-force search over the codebook. This is a meaningful algorithmic capability for binding-heavy representation. [P]
- **Sequence indexing:** VSA schemes with permutation and bundling can encode short sequences and retrieve the next item; recurrent VSA models have demonstrated working-memory-like behaviour on small symbolic tasks. [P]

### 3.3 Limitations and unresolved problems

1. **Capacity–dimension–noise trade-off.** A bundle of $n$ items has signal-to-noise ratio scaling roughly as $\sqrt{D/n}$; binding two noisy vectors further reduces margin. Reliable deep composition (binding of bound bundles) degrades quickly. Exact capacity depends on codebook, sparsity, decoder, and similarity threshold; there is no free lunch in $D$.
2. **No competitive language model.** There is no peer-reviewed demonstration of a VSA system producing open-vocabulary, long-form, syntactically and semantically coherent text at competitive quality. Reported language work is classification, short-answer retrieval, or toy grammar. This is a major gap, not a detail.
3. **Learning deep structure.** Hebbian/ridge readouts learn linear maps from fixed encodings; they do not learn hierarchical feature detectors the way backprop-trained networks do. Learned HDC encoders exist but reintroduce gradients and lose the original efficiency story.
4. **Decoding cost.** Cleaning up a noisy vector requires nearest-neighbour search over a codebook of vocabulary or concepts. With $10^5$–$10^6$ items and $D=10^4$ bits, exhaustive Hamming search is fast for one query but heavy inside an autoregressive loop; approximate indexes reintroduce the capacity/accuracy trade-off.
5. **Binding noise is not Bayesian uncertainty.** VSA similarity is a heuristic; there is no principled posterior or calibrated confidence over compositional hypotheses without adding an outer inference model.
6. **Sparse VSA trade-offs are underexplored at scale.** Sparse codes can reduce interference and improve interpretability, but increase decoder complexity and reduce the number of near-orthogonal codewords for fixed $D$. The right operating point is unknown. [H]

### 3.4 Potential for general-purpose intelligence

VSA offers something most connectionist architectures lack: an explicit, compositional binding algebra with fixed-width vectors and bit-parallel implementation. That is directly relevant to variable binding, role–filler structure, relational reasoning, systematic generalization, and interpretable working memory. A plausible role is a **structured working-memory and binding module** inside a larger learned system: the learned network computes fillers, VSA binds them, and a decoder or attention mechanism reads them out. A pure VSA system as a foundation model is not supported by current evidence; the learning and capacity problems are too large. [H/S]

### 3.5 CPU execution feasibility

- **Excellent for binary/bipolar operations:** XOR, majority, popcount, and Hamming distance are native and bit-parallel; a 10,000-bit vector is 1.25 KB, and million-entry searches can use SIMD popcount + cache-blocked scan.
- **Good for HRR if FFT is used** for binding/unbinding, but $O(D\log D)$ complex operations per binding can exceed simple elementwise VSA on CPU.
- **Poor for repeated nearest-neighbour cleanup in inner loops** unless the codebook is small or an approximate index is used.
- **Memory footprint is attractive** for edge deployment; scaling to billions of concepts requires compression and hierarchical codebooks.

### 3.6 Language learning and generation approaches

1. **Random-indexing embeddings + VSA context.** Encode tokens as random basis vectors, bind with position permutations, bundle a sliding context window, and train a linear readout to predict the next token (or a softmax over a vocabulary codebook). This is the canonical HDC language approach; it is plausible at small vocabulary and short context, but it lacks depth and learned abstraction. [H]
2. **VSA memory-augmented neural LM.** Use a gradient-trained Transformer or recurrent backbone, but replace or augment a memory layer with VSA binding so that episodes and variable bindings are stored compositionally. Train end-to-end through soft cleanup (softmax over codebook similarities). [H]
3. **Resonator decoding.** Generate a structured answer (e.g., a scene graph or record) as a composite vector and use resonator dynamics to factor it into fields. This is better suited to structured output than open-ended text. [P/H]
4. **Hybrid VSA/neural decoder.** Let a learned decoder decode bundles into text, so VSA handles binding and the network handles fluency. The VSA module is then a structured latent, not the language model. [S]
5. **Byte/character-level VSA.** Byte vectors avoid a large embedding table and fit CPU caches; the cost is longer sequences and harder long-range structure. This is an open experiment, not a demonstrated method. [H]

### 3.7 Falsification experiments

- **Capacity-scaling test.** Fix bits per vector and decoder; measure clean-recall probability versus bundle load $n$, binding depth $k$, and sparsity $p$. Fit capacity curves and compare to theory. If capacity collapses at shallow depth for all practical $D$, the "compositional backbone" claim is false.
- **Systematic-generalization comparison.** Train on bindings of seen role–filler pairs, test on unseen pairs and longer structures. Compare HRR, sparse VSA, a product-key memory, an MLP, and a small Transformer at matched parameter/bits. A VSA advantage must survive matched capacity and decoder controls.
- **Language-model head-to-head.** Train a byte-level VSA LM and a parameter-matched Transformer on TinyStories or a small synthetic grammar. If the VSA model cannot produce grammatical, coherent text at tens of millions of parameters, the "VSA as LM" hypothesis is falsified at that scale.
- **CPU wall-clock per token.** Measure binding/cleanup throughput at vocabulary size $10^4$–$10^5$ under realistic cache sizes. If one token requires milliseconds of nearest-neighbour search, the CPU advantage disappears.

### 3.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Quasi-orthogonality of random high-dimensional vectors | **E** (concentration of measure) |
| VSA binding/superposition supports variable binding and role–filler composition | **E/P** (formal and small-scale empirical) |
| HDC classifiers are competitive on small sensor/text tasks with one-pass training | **P** |
| VSA can scale to competitive open-vocabulary language generation | **H, currently unsupported** |
| Sparse VSA improves capacity per bit at matched reliability | **H** (test in H4) |
| Resonator networks factor composite vectors at useful scale | **P** (small codebooks) |

**Verdict:** Worth a focused, capacity-controlled probe as a binding module and for systematic-generalization research. Not a backbone candidate. Priority: medium-low for a foundation programme; high for a specific "compositional representation" sub-project.

---

## 4. Direction 3 — Attractor networks and dynamical computation

### 4.1 Mathematical foundation

An attractor network is a stateful dynamical system $\dot{x} = f(x, u)$ (or a discrete map) whose trajectories converge to a low-dimensional attractor manifold. The stable states encode memories or decisions; the transient trajectories encode computation.

- **Hopfield/autoassociative attractors** (Section 2) store point attractors. Capacity is linear in $N$ for dense Hebbian weights; spurious mixtures are the failure mode.
- **Continuous attractor networks** (e.g., ring/line attractors) maintain a continuous variable (head direction, eye position, working-memory bump) via translation-invariant recurrent weights. They are a strong model of biological working memory, but require carefully tuned connectivity and are fragile to noise and heterogeneity. [P]
- **Reservoir computing** fixes a random recurrent network $x_{t} = f(W_{\text{res}} x_{t-1} + W_{\text{in}} u_t)$ and trains only a linear readout $y_t = W_{\text{out}} x_t$. The echo-state property (contractive dynamics, spectral radius $<1$) gives fading memory; reservoirs are universal approximators of fading-memory functionals under conditions, but accuracy depends on many random features. [E/P]
- **Liquid time-constant networks** make the time constants state-dependent, yielding expressive continuous-time dynamics with a small ODE; closed-form approximations enable faster inference. [P]
- **Neural ODEs** parameterize $\dot{h} = f_\theta(h,t)$; the adjoint method computes gradients with O(1) memory in depth. They are a continuous-depth view of computation, not a learning-rule replacement. [P]
- **Energy-based / iterative inference** views computation as minimizing an energy $E(x; \text{input})$ over a state; attractors are local minima. This connects to modern Hopfield, predictive coding, and equilibrium propagation. [E/P]

### 4.2 Demonstrated capabilities

- Hopfield pattern completion and denoising; modern Hopfield retrieval as attention. [E/P]
- Reservoir computing achieves strong performance on chaotic time-series prediction, speech, and small grammar-learning tasks (Tong et al. trained echo-state networks to learn grammatical structure in small languages). [P]
- Continuous attractor models reproduce working-memory maintenance and spatial tuning in cortex; trained RNNs develop low-dimensional attractor-like dynamics on working-memory tasks. [P]
- Liquid networks and neural ODEs show good parameter efficiency and interpretability on irregular time series, control, and small vision tasks. [P]
- Iterated/looped Transformers—reusing a block multiple times—improve algorithmic generalization on tasks such as parity, addition, and mazes at small scale, suggesting that weight-shared iterative computation is useful even without strict attractor dynamics. [P]

### 4.3 Limitations and unresolved problems

1. **Capacity and stability.** Classical attractor memory has limited capacity and spurious states; continuous attractors require fine-tuning and collapse under noise or on heterogeneous hardware. There is no demonstrated route to storing trillions of facts in an attractor landscape.
2. **Training.** Fixed reservoirs avoid backprop through time but underfit complex sequential structure; trained dynamical systems need backprop-through-time or adjoint methods, which are memory-heavy and can be unstable. Equilibrium/energy-based training needs to solve an inner optimization at every step.
3. **Inference cost.** Attractor settling takes multiple iterations. On a CPU, every iteration is extra memory traffic; the theoretical elegance of "computation as relaxation" does not pay for itself unless the number of iterations is small or adaptive.
4. **Vanishing/exploding gradients and bifurcations.** Deep recurrent and continuous-time systems are sensitive to spectral properties; chaotic regimes can be expressive but make credit assignment and reproducibility difficult.
5. **Sequential credit assignment.** Reservoir readouts are linear and shallow in time; they cannot easily learn hierarchical, long-range algorithms. Neural ODEs with adaptive solvers can be slow and stiff.
6. **Mapping to language.** Language requires discrete, high-capacity, long-range content-addressable recall. Point attractors are good for cleanup, not for enumerating a vocabulary or storing arbitrary long contexts.

### 4.4 Potential for general-purpose intelligence

Dynamical systems are the right language for *working memory*, *iterative reasoning*, and *adaptive computation*. A reasoning model should be able to think longer on hard inputs; attractor/energy-based settling or looped computation is a natural way to implement that. But the evidence supports such dynamics as an **internal computation module** or an inference-time procedure, not as a full language architecture. The hope that a single recurrent attractor network could replace attention at foundation scale is not supported by current results. [H/S]

### 4.5 CPU execution feasibility

- **Good for small recurrent state** ($d \le 2048$) with $O(d^2)$ or sparse $O(nnz)$ updates kept in cache; ideal for streaming sensor data or control.
- **Medium for reservoirs:** random weights can be sparse and fixed, but high-dimensional states and long sequences cost memory bandwidth.
- **Poor for ODE solvers:** adaptive Runge–Kutta or implicit steps multiply per-token cost; vector fields with many parameters are memory-bound on CPU. Closed-form liquid approximations are more feasible.
- **Poor for iterative energy minimization with many steps** unless steps are vectorized across batch or the state is tiny.

### 4.6 Language learning and generation approaches

1. **Reservoir + linear readout next-token model.** Encode tokens as inputs to a fixed random recurrent network; train a linear softmax over vocabulary. It can capture short-range statistics but is unlikely to model syntax or semantics beyond small context. [H]
2. **Attractor memory layer inside a neural LM.** Use a modern Hopfield pointer network or an energy-based associative layer that performs iterative cleanup over retrieved candidates; train end-to-end. [P/H]
3. **Looped/recurrent-depth Transformer.** Reuse a block multiple times before emitting a token, with adaptive halting. This improves algorithmic generalization at small scale and is far more practical than continuous-time ODEs. [P]
4. **Diffusion-like / energy-based generation.** Generate text by iterative denoising or energy minimization over token sequences (e.g., discrete diffusion, energy-based language models). These are promising but require many sampling steps; on CPU, this is usually slower than autoregressive decoding. [P/H]
5. **Resonator-style structured decoding.** Factor a composite VSA state via attractor dynamics to produce structured outputs, not free-form prose. [P]

### 4.7 Falsification experiments

- **Equal-FLOP settling test.** On algorithmic tasks requiring variable computation (parity, Sudoku-like completion, multi-hop graph queries), compare an attractor/iterated module with a feedforward network at equal parameters *and equal total FLOPs* (including iterations). If iterated settling does not improve OOD length or accuracy per FLOP, the dynamical-computation advantage is not demonstrated.
- **Convergence/reliability stress test.** Sweep noise, number of stored patterns, and network size; measure failure rate due to spurious attractors and non-convergence. If the fraction of inputs that fail to settle grows with scale, the module is not foundation-ready.
- **Reservoir scaling curve.** Train reservoirs of growing size with linear readouts on a small language corpus and compare with a parameter-matched trained RNN/Transformer. A widening gap with scale falsifies the reservoir-as-backbone hypothesis.
- **ODE cost test.** Measure tokens per second on CPU for a liquid/neural-ODE layer versus a discrete layer at matched quality; if the continuous-time formulation is always slower and not more accurate, reject it for the CPU-first programme.

### 4.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Hopfield attractor capacity and convergence | **E** |
| Continuous attractors model working memory | **P** (strong neuroscience evidence; architecture transfer limited) |
| Reservoirs approximate fading-memory functionals | **E** (theoretical under conditions) |
| Reservoirs competitive for language at scale | **Unsupported** |
| Attractor/energy settling gives better reasoning per FLOP | **H** |
| Neural ODEs are CPU-efficient | **Unlikely** (H) |

**Verdict:** Keep dynamical computation as a targeted module and as an inference-time reasoning mechanism. Do not make it the backbone. Priority: medium-low, with one well-designed equal-FLOP experiment.

---

## 5. Direction 4 — Sparse and structured weight representations

### 5.1 Mathematical foundation

"Sparse" covers several distinct objects. Conflating them is a common source of hype.

1. **Sparse activations / conditional computation (MoE).** A layer with $E$ experts and router $g(x) = \operatorname{softmax}(W_r x)$ computes
   $$y = \sum_{i \in \operatorname{TopK}(g(x))} g_i(x)\, E_i(x).$$
   FLOPs per token scale with $K$, while parameter count scales with $E$. Load-balancing and routing losses prevent expert collapse. [P]
2. **Unstructured weight sparsity (pruning).** A mask $M \in \{0,1\}^{m\times n}$ with fraction $s$ zeros gives $y = (M \odot W)x$, costing $O((1-s)mn)$ only if the hardware and kernel exploit the pattern. Training can be dense-then-prune, or sparse-from-scratch with topology updates (SET, RigL). The lottery-ticket hypothesis says a dense network contains sparse trainable subnetworks at the same initialization. [P]
3. **Structured / factorized matrices.** Replace a dense $n\times n$ matrix by a product of structured factors: low-rank $UV^\top$, block-diagonal plus permutation (Monarch), butterfly factors, Toeplitz/circulant, Kronecker products. Monarch, for example, uses block-diagonal matrices interleaved with permutations, giving subquadratic parameters and a hardware-friendly multiply while remaining expressive. [P]
4. **Sparse representations / dictionary learning.** Represent activations as sparse combinations of an overcomplete dictionary: $h = \sum_j a_j d_j$ with $\|a\|_0 \ll \dim(h)$. Sparse autoencoders are used for mechanistic interpretability and as a candidate feature basis; this is a representation-level sparsity, not necessarily a compute-saving one. [P]
5. **Sparse attention / computation graphs.** Restrict each token to a subset of positions or experts (Sparse Transformer, Longformer, BigBird). This reduces attention cost from $O(T^2)$ to $O(T\log T)$ or $O(T)$ but is a structural prior within the attention family. [P]

### 5.2 Demonstrated capabilities

- **Mixture-of-experts at scale.** Sparsely gated MoE, Switch Transformer, GShard, and modern MoE LLMs (e.g., DeepSeek-V3's 671B total / 37B active parameter design) demonstrate that total parameter capacity can grow much faster than per-token compute. This is the most convincing large-scale "sparse weight" result. [P]
- **Structured matrices.** Monarch and butterfly transforms achieve competitive accuracy on vision and language tasks at reduced parameter/compute cost; they are deployed as efficient drop-in linear layers in some settings. [P]
- **Pruning.** One-shot pruning methods such as SparseGPT remove roughly half of LLM weights with modest perplexity increase at large scale, and sparse training methods (SET, RigL) can match dense accuracy at high sparsity on smaller benchmarks. [P]
- **Low-bit weights.** BitNet b1.58 and related quantization work show that ternary or low-bit dense weights can remain competitive at small-to-medium scale, directly reducing memory bandwidth and enabling integer SIMD on CPUs. This is not sparsity, but it is part of the same weight-representation design space. [P]
- **Sparse autoencoders.** Dictionary learning recovers monosemantic features from language-model activations at small-to-medium scale, offering an interpretable sparse representation. [P]
- **Sparse attention** (Longformer, BigBird, Sparse Transformer) demonstrates competitive long-document performance with sub-quadratic attention. [P]

### 5.3 Limitations and unresolved problems

1. **Unstructured sparsity rarely converts to CPU speedups.** Irregular zero patterns cause branch mispredictions, poor SIMD utilization, and cache misses; unless the sparsity is block-structured or uses a specialized sparse format, a dense quantized kernel is usually faster per FLOP. On GPUs, 2:4 sparsity needs dedicated hardware; CPUs generally lack that path. [E/H]
2. **Sparse-from-scratch training is hard.** Dynamic topology updates add overhead and can destabilize optimization; lottery tickets require knowing the mask, and finding it is expensive. Many sparse training results are at small scale or compare against undertrained dense baselines. [P]
3. **MoE costs memory and communication.** All experts must be resident (or paged), routing adds latency, batch-level load imbalance straggles, and fine-tuning can collapse routing. On a single CPU, MoE with many experts is less attractive than on a GPU cluster; a few large experts or product-key memory may be better. [H]
4. **Structured matrices trade expressivity for efficiency.** Very restrictive structures (pure low-rank, pure circulant) underfit complex token interactions; monolithic structured replacements for attention or MLP have not matched dense Transformers at frontier scale. Hybrids with a few dense layers often work better. [H/P]
5. **Interpretability is not yet causal.** Sparse autoencoder features are useful descriptions, but whether they are the model's actual computational units is contested; reconstruction error and feature splitting remain. [P/H]
6. **Weight sparsity and memory sparsity are different levers.** Pruning weights reduces storage; MoE reduces active compute but increases storage; product-key memory reduces lookup compute while increasing storage. The right combination depends on whether the CPU bottleneck is RAM capacity, bandwidth, or compute.

### 5.4 Potential for general-purpose intelligence

Sparse and structured weights do not change what a model can represent in principle; they change the cost of representing it. That is exactly what a foundation programme needs. Conditional computation and memory layers let capacity scale with knowledge while keeping per-token compute bounded—essential if language knowledge is long-tailed and memory-bound on CPU. Structured matrices can encode useful priors (locality, hierarchy) and shrink state. On their own, these are efficiency tools; as part of a larger architecture, they are enabling infrastructure. [H/S]

### 5.5 CPU execution feasibility

- **MoE:** active compute is low, but expert weights must fit in RAM and random expert access hurts cache. Best with a small number of large experts, or with experts stored as memory-mapped and accessed in blocks.
- **Block-sparse / 2:4 / structured:** good. Fixed block sizes map to SIMD; Monarch/butterfly can be implemented as dense small GEMMs; low-rank is two small GEMMs.
- **Unstructured sparse:** poor unless density is high or the sparsity pattern is regular.
- **Low-bit dense:** excellent. int8/int4/ternary weights with int8 activations reduce streaming bytes and fit vector instructions; quantization-aware training is necessary.
- **Sparse autoencoders / interpretability dictionaries:** not an inference path; analysis and possibly feature steering, moderate CPU cost.

### 5.6 Language learning and generation approaches

1. **MoE feed-forward layers.** Replace dense MLPs with top-$k$ routed experts; train with load-balancing auxiliary loss. Generate by routing each token to $k$ experts. [P]
2. **Product-key memory FFN.** A sparse lookup layer where capacity grows with memory slots while FLOPs grow sublinearly; train end-to-end. [P]
3. **Structured projections.** Replace dense $W_Q, W_K, W_V$ or MLP matrices with Monarch/butterfly/low-rank+diagonal factors; often combined with a few dense layers for quality. [P]
4. **Low-bit / ternary weights.** Quantization-aware training plus integer kernels; no change to the learning objective but a different weight representation. [P]
5. **Sparse attention patterns.** Local windows + global tokens or block-sparse masks; especially relevant for long context on CPU. [P]
6. **"Active-parameter" language model.** A design where a small active subnetwork is selected per token by a learned router, with the rest of the parameters acting as paged knowledge memory. This is a hybrid of MoE and retrieval and is not yet demonstrated at frontier quality. [S]

### 5.7 Falsification experiments

- **Equal-byte, equal-latency CPU benchmark.** Implement dense int8 GEMM, block-sparse int8, structured (Monarch/low-rank), and product-key lookup kernels in C11; measure tokens/s and cache miss rates for realistic layer sizes (512–4096) on one CPU. If a sparse/structured method cannot beat dense int8 at matched quality and bytes, it is not a CPU lever.
- **Sparsity transfer curve.** Train small (5–50M) LMs with dense vs block-sparse vs MoE vs product-key at matched active FLOPs and matched total bytes; plot quality vs bytes and vs latency. The hypothesis that sparse capacity dominates dense at fixed CPU budget is testable directly.
- **Router generalization test.** Evaluate MoE/product-key models on OOD and compositional splits. If routing memorizes training clusters and fails on shifted inputs, the capacity gain is brittle.
- **Sparse-from-scratch vs prune.** Compare RigL/structured sparse training from scratch with dense-then-prune at equal total compute. If from-scratch never catches up, sparse training is a compression technique, not a foundation-training method.

### 5.8 Evidence status and verdict

| Claim | Status |
|---|---|
| MoE increases total parameters without proportional per-token FLOPs | **E** (architecture) / **P** (large-scale quality) |
| Structured matrices can replace dense layers with modest loss | **P** (task- and scale-dependent) |
| Unstructured pruning preserves accuracy at 50%+ sparsity | **P** (LLM-scale one-shot results) |
| Unstructured sparsity accelerates CPUs | **Mostly false** without special layouts (H/E) |
| Product-key memory improves quality per FLOP | **P** (original work; scale evidence limited) |
| Low-bit dense weights are CPU-friendly | **P** (kernels and small-model parity; scaling active) |

**Verdict:** Highest-certainty near-term research direction for CPU. Integrate with whichever backbone wins. Priority: very high for structured sparsity, product-key/MoE memory, and low-bit dense; low for unstructured sparse training as a foundation strategy.

---

## 6. Direction 5 — Lookup-based computation

### 6.1 Mathematical foundation

A lookup is a function $f: \mathcal{X} \to \mathcal{Y}$ represented extensionally as pairs $(x_i, y_i)$ and evaluated by a retrieval operation rather than a learned composition. Variants include:

- **Exact hash table:** $y = T[h(x)]$; O(1) expected, non-differentiable, collisions unless perfect hashing.
- **Nearest-neighbour retrieval:** $y = \sum_i \alpha_i v_i$ with $\alpha_i \propto \exp(-d(q,k_i)/\tau)$ or top-$k$ hard selection; a soft lookup is attention.
- **Product-key memory:** hierarchical key search with $O(\sqrt M)$ candidate scoring (Section 2).
- **Hashed n-gram tables / fastText:** a linear model over hashed word and n-gram features; collisions bound memory and act as regularization. [P]
- **Nonparametric language modelling:** $p(y \mid \text{context}) = \sum_{(k,v)\in \mathcal{D}} w(k,v)\, \mathbb{1}[v=y] / Z$, interpolated with a parametric model's distribution. kNN-LM, continuous cache, and RETRO are instances. [P]
- **FFN as key–value memory:** the first MLP matrix's rows are keys, the second's rows are values; the activation pattern selects which values to add to the residual stream. This is a useful interpretability lens on dense computation. [P]

The mathematical trade-off is fundamental: a lookup table can represent any finite function with zero computation but requires memory proportional to the number of distinctions and provides no generalization to unseen addresses. A learned model compresses with inductive bias and generalizes but may distort rare facts. Hybrids can get both, at the cost of routing and integration.

### 6.2 Demonstrated capabilities

- **kNN-LM** improves perplexity without training and adapts to domain shift by swapping the datastore. [P]
- **RETRO** demonstrates retrieval-augmented pretraining at multi-billion-parameter scale with a trillion-token database. [P]
- **Memorizing Transformers** extend context with a kNN memory over previous tokens, improving long-document language modelling. [P]
- **Product-key memory layers** (Direction 2) show that sparse, learned lookup can be trained end-to-end. [P]
- **FastText** shows hashed n-gram lookup remains a strong, extremely fast text-classification baseline. [P]
- **Continuous cache** improves language modelling by copying recent context tokens, a simple nonparametric mechanism. [P]
- **Retrieval-augmented generation (RAG)** is now a standard industry pattern for grounding outputs in external documents. [P]

### 6.3 Limitations and unresolved problems

1. **No composition.** A lookup returns what was stored, not a new inference over it. Multi-hop questions require the backbone to iterate retrieval and reasoning; naive one-shot retrieval fails.
2. **Storage and freshness.** Datastores grow with data; indexes need updating, deduplication, and access control. Stale or contradictory entries degrade outputs.
3. **Retrieval quality is the ceiling.** Approximate nearest-neighbour recall, chunking, and embedding drift all introduce errors; a wrong retrieved context is worse than none because the model may faithfully repeat it.
4. **Memorization, privacy, and copyright.** Nonparametric memory can reproduce sensitive text verbatim; deduplication and access policies are required. This is a governance constraint on any lookup-heavy architecture.
5. **Latency on CPU.** A vector index query can be milliseconds; that is acceptable for a document-level RAG step but not for every token in an autoregressive decoder. Token-level lookup must be small, cache-resident, or approximated.
6. **Attribution.** It is hard to separate gains from memorization versus better generalization. Benchmarks with test-set overlap or near-duplicate train/test examples overstate retrieval benefits.

### 6.4 Potential for general-purpose intelligence

Lookup is the substrate of **fast, editable, long-tail knowledge** and **episodic memory**. A general system should be able to consult external facts without retraining, and should distinguish "I remember" from "I inferred." But lookup cannot be the core of general intelligence: it lacks composition, credit assignment, and abstraction. The right framing is *memorization plus reasoning*: a compact learned reasoner with a well-governed lookup memory. Pure lookup systems (including massive n-gram models) are strong baselines and useful components, not a path to general-purpose foundation models. [H/S]

### 6.5 CPU execution feasibility

- **High** for small exact tables and hashed tables: memory loads and simple arithmetic; excellent for n-gram/MS MARCO-style caches and hashed feature models.
- **High** for compact product-key lookup with block layout; medium for approximate vector indexes (FAISS/HNSW) where latency and RAM trade-off must be measured.
- **Low** for disk-backed retrieval at per-token rates or for huge embedding tables that random-access DRAM.
- **Memory capacity is the limit:** a CPU with 16–64 GB can hold tens of millions of keys in quantized form; the architecture must budget bytes per concept.

### 6.6 Language learning and generation approaches

1. **Interpolated nonparametric decoding.** Train a compact parametric LM; at each step retrieve nearest contexts from a datastore and mix distributions. Best for adaptation and rare facts; costly per token. [P]
2. **Retrieval-conditioned pretraining.** Retrieve chunks and cross-attend to them (RETRO-style); amortizes retrieval over long generation and reduces parameter count. [P]
3. **Memory-layer FFNs.** Product-key lookup layers inside the network; fully differentiable (soft top-$k$) and trained end-to-end. This is arguably the most "architectural" form of lookup. [P]
4. **Learned scratchpad / tool lookup.** The model writes and reads an explicit key–value cache during multi-step reasoning, trained on traces. Promising for agents; not yet a pretraining paradigm. [H]
5. **Hashed n-gram + neural hybrid.** Mix a hashed n-gram log-linear model with a small neural model; cheap, interpretable, and strong for spelling/rare tokens, but limited context. [H]

### 6.7 Falsification experiments

- **OOD split test.** Compare retrieval gain on random split vs entity/compositional OOD split at matched retrieval quality. If the gain is confined to near-duplicate contexts, the claim that lookup supplies generalizable knowledge is false.
- **Per-token latency budget.** Measure end-to-end tokens/s on CPU for kNN-LM with datastore sizes $10^5$–$10^8$ and top-$k$ 1–32; if token-level retrieval cannot stay within the decode budget of the parametric model, it cannot be an inner-loop primitive.
- **Equal-memory comparison.** Give a dense parametric model extra parameters equal to the datastore's byte size; compare quality. If the dense model matches retrieval on OOD, lookup is not cost-effective for that budget.
- **Composition test.** Evaluate two-hop questions where the intermediate fact is retrieved but the final relation requires combining two entries. If retrieval plus a small backbone cannot improve over the backbone alone, lookup fails as a reasoning aid.

### 6.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Nonparametric retrieval improves LM perplexity and domain adaptation | **P** (replicated) |
| Retrieval-augmented pretraining is competitive at billion scale | **P** (RETRO; follow-up work) |
| Learned product-key lookup is a useful network layer | **P** |
| Lookup alone generalizes compositionally | **Unsupported** |
| Token-level retrieval is cheap on CPU | **H, likely false at large store sizes** |

**Verdict:** Essential as an external memory and knowledge component; not a core architecture. Priority: high as a module, low as a replacement.

---

## 7. Direction 6 — Alternative learning mechanisms beyond backpropagation

### 7.1 Mathematical foundation

Backpropagation computes $\nabla_\theta \mathcal{L}$ by reverse-mode automatic differentiation in one backward pass, reusing stored activations. Alternatives change one of three things: (a) how errors are propagated across layers, (b) whether a global objective is optimized, or (c) whether gradients are used at all.

**Local Hebbian / plasticity rules.** Synaptic update depends on pre- and post-synaptic activity: $\Delta w_{ij} = \eta\, f(a_i, a_j, \theta_{ij})$. Examples: Hebbian outer products; Oja's rule (principal component extraction); BCM (sliding threshold for selectivity); STDP (spike-timing-dependent plasticity); competitive learning / k-WTA; and modern local losses where each layer optimizes its own objective. [E/P]

**Predictive coding.** A hierarchical generative model minimizes variational free energy; prediction errors are passed upward and local updates adjust weights and representations. Under linear-Gaussian assumptions and at equilibrium, the update approximates backprop's gradient; with finite inference iterations, the approximation has bias. [P/H]

**Equilibrium propagation.** For an energy-based network, perturb the output and let the network settle; the difference between free and clamped equilibria gives a local update that approximates the gradient of the objective with respect to parameters. It is a principled energy-based alternative, but requires solving a fixed point at every update (and at test time). [P]

**Feedback alignment.** Replace $W^\top$ in the backward pass with a fixed random matrix $B$: $\delta_{\text{hidden}} = (B \delta_{\text{out}}) \odot f'(z)$. Direct feedback alignment sends output errors directly to each layer. This avoids weight transport and some sequential locking, but the alignment is approximate and can fail at scale. [P]

**Forward-forward.** Each layer has a local "goodness" objective: increase goodness for real data and decrease it for negative data, with no backward pass. It enables online, memory-light learning but requires multiple forward passes at inference and has not scaled to competitive language models. [P]

**Gradient-free / zeroth-order methods.** Evolution strategies, random search, and finite differences estimate gradients from function evaluations. Their variance scales with parameter dimension; they are sample-inefficient for large networks, though they parallelize well and can be useful in low-dimensional or black-box settings. [P/E]

**Random features / reservoirs / extreme learning.** Fix a random nonlinear feature map and train only a linear readout (often by least squares). This is convex and fast but requires many random features for approximation; it is a shallow-learning strategy. [P/E]

**Test-time training / fast weights.** The outer loop is still backprop-trained; the inner loop performs gradient steps or delta-rule updates at inference to adapt to the current context. This is a hybrid of learning and memory and is compatible with backprop. [P]

### 7.2 Demonstrated capabilities

- Hebbian/BCM/STDP explain aspects of cortical plasticity and can learn oriented receptive fields and PCA-like features in shallow networks. [P]
- Predictive coding networks approximate backprop on small classification tasks and offer a biologically plausible error signal; scaling to deep, large models is not established. [P/H]
- Equilibrium propagation has been scaled to deep convolutional networks on MNIST/CIFAR-like tasks with reduced gradient bias, but at high compute cost relative to backprop. [P]
- Feedback alignment and DFA learn small vision tasks but failed to scale to ImageNet in a careful 2018 comparison (Bartunov et al.); later local-loss methods (Nøkland & Eidnes) trained ImageNet-scale ResNets with layer-wise losses, still using backprop within each layer. [P]
- Forward-forward learns MNIST-like tasks and some small vision benchmarks; no competitive language result. [P]
- Evolution strategies have trained small RL policies and Atari agents, not foundation models. [P]
- kNN-LM and associative memory are non-gradient *memory* learning at scale, but they do not train deep representations. [P]

### 7.3 Limitations and unresolved problems

1. **Credit assignment through depth and time.** Local rules lack a global error signal; information about distant layer/sequence errors must be carried by activity correlations, which are noisy. This is why deep local learning commonly plateaus.
2. **Gradient bias vs compute.** Predictive coding / equilibrium propagation trade inference steps for gradient accuracy. The inner loop can cost 10–100× more than a forward-backward pass; no study demonstrates a wall-clock win at foundation scale.
3. **Stability of energy-based training.** Fixed-point existence, contraction, and numerical precision are nontrivial; low-bit CPU arithmetic makes them harder.
4. **Scalability evidence is thin.** Most alternative-learning papers use MNIST/CIFAR, small MLPs/CNNs, or toy sequence tasks. There is no scaling law for these rules comparable to backprop's. That absence is itself evidence, though not proof that no scalable variant exists. [H]
5. **Test-time gradient methods are not free.** They are still backprop (or a gradient approximation), just at inference; they add per-token or per-task cost and can drift.
6. **Hybrid local/global methods blur the category.** Layer-wise losses, synthetic gradients, and target propagation often use backprop inside modules; they are useful engineering ideas, not a clean replacement.

### 7.4 Potential for general-purpose intelligence

If a new learning rule is to matter for a foundation programme, it must plausibly match backprop on three axes: (a) loss at a given parameter count, (b) loss at a given wall-clock/compute budget, and (c) stability across depth/width. Current evidence supports none of these at language scale. The realistic roles are:

- **Auxiliary self-supervised losses** to improve credit assignment, sample efficiency, or continual learning;
- **Local memory updates** (Hebbian/delta/RLS) inside an associative module, where they are natural and cheap;
- **Test-time adaptation** for personalization or context, with strict compute budgets;
- **Hardware-friendly updates** if a local rule can be proven equivalent or close to backprop on a restricted architecture. [H/S]

A "biologically plausible" learning rule is not an architectural advantage unless it changes the compute/quality frontier. Conversely, backprop is not a moral failing; it is an efficient algorithm that happens to be unlike the brain.

### 7.5 CPU execution feasibility

- **Backprop** is the baseline and is highly optimized: BLAS GEMM, cache blocking, SIMD; training on CPU is bandwidth-limited but mature.
- **Local Hebbian rules** are cheap per update (outer products, elementwise operations) and need no stored activation graph, which is attractive for memory-constrained CPU training and on-device adaptation.
- **Predictive coding / equilibrium propagation** need iterative inference and extra state; likely slower on CPU per effective gradient.
- **Forward-forward** needs two forward passes (positive/negative) and no backward pass; memory-light, but convergence and quality uncertain.
- **Evolution strategies** parallelize trivially but need enormous numbers of rollouts; poor fit for large parameter counts on a single CPU.
- **Test-time gradient adaptation** is CPU-expensive per token; better used per task or per session than per token.

### 7.6 Language learning and generation approaches

1. **Backprop-trained backbone + Hebbian/delta memory.** Train the sequence model with backprop; use local rules only for fast memory writes or adaptation. Most plausible near-term combination. [H]
2. **Auxiliary local objectives.** Add per-layer masked-language-model or contrastive losses (as in local-loss training) to improve gradient flow or enable layer-wise parallelism; pretrain with backprop globally. [P/H]
3. **Predictive-coding language model.** A PC hierarchy where each layer predicts the layer above and errors are local; train on next-token prediction. Only a research prototype at small scale; must be compared at matched depth/width. [H]
4. **Forward-forward language model.** Layer-local goodness on positive/negative contexts; inference requires searching over labels or running multiple forwards. No demonstrated generation quality. [H]
5. **Test-time training for adaptation.** A backprop-trained base model that performs a few gradient steps on the current document/persona. This is a form of learning at inference; strong potential for personalization, but latency and stability must be measured. [P/H]
6. **Gradient-free decoding/search.** Search over candidate continuations with a learned or symbolic scorer. This is inference-time optimization, not representation learning; useful as a verifier but not a substitute for a trained model. [H]

### 7.7 Falsification experiments

- **Scaling-gap test.** For each learning rule, train the same architecture family across depth (2–16 layers) and width (up to a budget that fits CPU) on a fixed token-prediction task. Measure loss vs wall-clock and loss vs parameters. If the gap to backprop *grows* with scale, the rule is not on a foundation path.
- **Gradient-alignment diagnostic.** Measure cosine similarity between the local update and the true backprop gradient across layers and training time. If alignment collapses with depth, the rule cannot assign credit at depth. [H]
- **Energy-rule overhead test.** Implement a small predictive-coding/equilibrium network and a same-size backprop network in C11; measure wall-clock to a target loss, including inference iterations at test time. If the local rule is >2–3× slower at equal quality on CPU and the ratio worsens with depth, reject it for the programme.
- **Forward-forward language probe.** Train a small byte-level FF language model and compare with backprop at matched params/tokens. If FF cannot produce coherent text at a scale where backprop can, its language claim is falsified.

### 7.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Backprop is the most compute-efficient known way to train deep networks at scale | **E** (empirical consensus; no general proof of optimality) |
| Local Hebbian rules can learn shallow useful features | **P/E** |
| Predictive coding approximates backprop at equilibrium | **P** (under conditions) |
| Local/energy rules match backprop at foundation scale | **Unsupported** |
| Gradient-free methods are competitive for large networks | **Unsupported** |
| Local rules are useful for fast memory/adaptation | **H/P** (promising, limited evidence) |

**Verdict:** Do not make "beyond backprop" a founding constraint. Keep backprop as the default; fund one rigorous scaling study of predictive coding/equilibrium propagation only if a specific architectural reason makes it cheaper (e.g., energy-based memory modules). Priority: medium as a scientific question, low as the core training method.

---

## 8. Direction 7 — Hybrid architectures

### 8.1 Mathematical foundation

A hybrid composes two or more computational primitives with different cost or capability profiles. Four families are relevant:

1. **Sequence-mixer hybrids.** Interleave content-based attention layers (exact recall, global comparison) with sub-quadratic state-space/linear-recurrent layers (cheap long-range propagation, O(1) decode state). A typical block repeats $N_{\text{attn}}$ attention layers and $N_{\text{SSM}}$ selective recurrence layers in a ratio chosen for the task. Examples: Jamba (Transformer + Mamba + MoE), Griffin/Hawk (gated linear recurrence + local attention), Samba (sliding-window attention + Mamba), Zamba (shared attention + Mamba), Hymba (parallel attention and SSM heads). [P]
2. **Memory hybrids.** A parametric backbone plus an external associative memory (fast weights, product keys, kNN datastore, retrieval corpus). The memory handles storage/recall; the backbone handles composition. [P]
3. **Learning hybrids.** Backprop-trained parameters plus local/test-time updates (fast weights, test-time training, Hebbian adapters). This is a hybrid of *learning* rather than of layers. [P/H]
4. **Neural-symbolic hybrids.** A learned model proposes or scores; a symbolic engine (SAT/SMT, unification, search) verifies or derives. DeepProbLog and AlphaGeometry are canonical examples. They solve constrained domains, not open-ended language. [P]

The mathematical question in a sequence hybrid is how to allocate a fixed state and compute budget between **lossy recurrent compression** and **exact content-addressable recall**. Attention can represent arbitrary token-to-token dependencies but costs $O(T^2)$ training and $O(T)$ memory per token at decode; a linear recurrence/SSM compresses history into a fixed state $h_t = A_t h_{t-1} + B_t x_t$ with $O(1)$ decode memory but inevitably loses information. Hybrids hedge this trade-off. [H, supported by copying lower bounds]

### 8.2 Demonstrated capabilities

- **Jamba** (52B total, 12B active, MoE) reports strong throughput and long-context performance, with a Transformer:Mamba layer ratio plus experts. [P]
- **Griffin/Hawk** (DeepMind, 7B scale) report competitive performance with strong baselines at equal or lower training cost, mixing gated linear recurrence with local attention. [P]
- **Samba** (3.8B) reports improved long-context scaling with sliding-window attention + Mamba and extrapolation to very long sequences. [P]
- **Zamba** and **Hymba** demonstrate other hybrid topologies at 7B and small-model scales, often claiming better throughput or memory. [P]
- **Waleffe et al. (2024)** compare Mamba, Mamba-2, Hydra, and Transformers at 8B scale: pure Mamba variants lag Transformer++ on in-context learning and copying, while a hybrid Mamba-2 + attention + MLP model matches or exceeds Transformer++ at that scale. This is among the cleanest public evidence for hybrid superiority. [P]
- **Based** (linear attention + sliding-window attention) reports favorable recall–throughput trade-offs at small scale and shows that adding a small amount of full attention recovers recall weaknesses of pure linear attention. [P]
- **Retrieval hybrids** (RETRO, kNN-LM) are demonstrated at billion scale; **test-time training** layers show expressive state at modest scale. [P]

### 8.3 Limitations and unresolved problems

1. **Engineering complexity.** Two layer types mean two kernels, two state formats, two sets of hyperparameters, and new failure modes in mixed precision. On CPU, the hybrid must be worth the added bytes and code complexity.
2. **Scaling laws are not established.** Hybrid results are mostly at ≤14B parameters and often evaluated on selected benchmarks. Whether the optimal attention:SSM ratio stays fixed, shrinks, or grows with scale is unknown. [H]
3. **Attention is still doing the hard recall.** If a hybrid retains enough attention to match Transformers on recall, its memory savings are limited; if it removes too much, copying and in-context learning degrade. This trade-off is quantitative and task-dependent.
4. **Complexity of state management.** SSM state, KV cache, convolution buffers, and optional memory give many state-update paths; prefix caching, batching, and speculative decoding all become harder. This matters for a C11 runtime.
5. **Benchmark narrowness.** Long-context claims often rely on perplexity or synthetic retrieval; need-based evaluation on real long-document reasoning and recall is thinner.
6. **Neural-symbolic hybrids do not scale to open language.** They work when a formal verifier exists (geometry, logic, code); most language tasks lack one. Manual rules cannot substitute for learned world knowledge.

### 8.4 Potential for general-purpose intelligence

Hybrids are the most credible near-term path to a non-Transformer-dominant foundation model because they preserve the capability that matters most—content-based recall—while attacking the cost that matters most—quadratic attention and growing KV cache. They are also the natural place for associative memory theory, sparse lookup, and CPU-aware state management to meet. The evidence does not support replacing attention wholesale. It supports a **small number of well-placed attention or fast-weight layers** on top of a cheaper recurrent/SSM backbone, plus sparse memory. This is the central architectural hypothesis of this report. [H/S]

### 8.5 CPU execution feasibility

- **Good:** SSM/linear-recurrence decode is O(1) state per layer and O(1) work per token; at batch 1 it streams only current state and weights, avoiding KV-cache growth. Gated linear recurrences can be implemented as blocked matrix–vector ops.
- **Good:** hybrid attention with a small number of full-attention layers limits KV-cache reads; local/sliding-window attention keeps memory bounded.
- **Medium:** training hybrids on CPU is harder than inference; parallel scan for linear recurrences is vectorizable but less mature in C11 than dense GEMM.
- **Key metric:** bytes of state + bytes of active weights streamed per token, and cache locality of state. A hybrid with 8 SSM layers and 2 attention layers may beat a 12-layer Transformer at long context on a CPU while lagging at short context if SSM kernels are unoptimized.
- **Runtime design implication:** a unified state API (read/write/checkpoint/rollback) matters; the ASI runtime's prefix state experience for hybrid SSM+attention models is directly relevant engineering evidence, though not proof of quality. [H, based on separate ASI report]

### 8.6 Language learning and generation approaches

1. **Interleaved attention + SSM/linear-recurrence pretraining.** Train on standard next-token prediction with teacher forcing; use parallel scan during training and recurrent decode. Keep a few full-attention layers for recall; use local attention elsewhere. [P]
2. **Attention + product-key/MoE memory.** Combine a small attention budget with sparse memory layers for knowledge; use MoE to decouple capacity from compute. [H/P]
3. **Parametric backbone + retrieval.** Train a compact hybrid backbone and retrieve passages at generation time for facts; fine-tune to use retrieved context robustly (RETRO-style). [P]
4. **Fast-weight memory layers.** Replace some attention with delta-rule linear attention/fast weights; treat the memory matrix as part of the state; optionally allow test-time gradient updates. [P/H]
5. **Neural-symbolic hybrid for verifiable subtasks.** Call a solver/tool for arithmetic, code execution, or constraint checks; train the neural part to decide when and how. This improves reliability on domains with verifiers but is not the core generative architecture. [P]

### 8.7 Falsification experiments

- **Attention-budget sweep.** Train hybrids at fixed parameter count with attention fractions from 0% to 100% (e.g., 0, 1, 2, 4 full-attention layers per 12), across 3–4 sizes on a small LM corpus. Measure loss, exact-recall accuracy, long-context performance, and CPU tokens/s. If performance is flat above 0% attention, pure recurrence is viable; if it keeps improving to 100% and the gap grows with scale, hybridization is not enough.
- **Copying/recall stress test.** Evaluate on exact copying, associative recall, and multi-query retrieval at lengths beyond training. If the hybrid's recall collapses at the same threshold as the pure SSM, the added attention is not doing its job.
- **Scaling-fit test.** Fit loss-vs-compute curves for pure SSM, hybrid, and Transformer. The key prediction of the hybrid thesis is that the hybrid curve lies below both at matched wall-clock on CPU at ≥2 scales. If the curves cross or the gap closes, the thesis is falsified at that scale.
- **Runtime overhead audit.** Compare theoretical FLOP savings with measured CPU tokens/s, including state updates and kernel dispatch. Hybrids that win on FLOPs but lose on CPU wall-clock are not useful here.

### 8.8 Evidence status and verdict

| Claim | Status |
|---|---|
| Pure SSMs/linear RNNs can match Transformers on broad LM tasks at scale | **Not yet demonstrated**; evidence of recall/copying gaps |
| Hybrid attention + SSM matches or exceeds Transformer++ at ~8B | **P** (Waleffe et al. 2024; specific setup) |
| Hybrids improve long-context throughput/memory | **P** (Jamba, Samba, Griffin, etc.) |
| Optimal hybrid ratio is known | **Unknown (H)** |
| Hybrid + sparse memory is the best CPU-first path | **S** (programme thesis) |

**Verdict:** Highest-priority backbone research family. Fund systematic attention-fraction and state-budget scaling studies. Priority: very high.

---

## 9. Direction 8 — Existing non-Transformer foundation-model research

### 9.1 State-space models (S4, H3, Mamba, Mamba-2)

A linear time-invariant SSM maps a scalar input sequence to an output via a latent state:

$$
h'(t) = A h(t) + B u(t),\qquad y(t) = C h(t) + D u(t),
$$

discretized as $h_t = \bar A h_{t-1} + \bar B u_t$, $y_t = C h_t + D u_t$. S4 parameterizes $A$ as a structured (diagonal-plus-low-rank / HiPPO) matrix so long-range dependencies can be computed with convolutions during training and recurrence during inference. [P]

**Selective SSMs (Mamba)** make $B, C, \Delta$ input-dependent, giving content-based gating and better language modelling than LTI SSMs, with a parallel scan for training and O(1) per-token decode. Mamba-2 connects SSMs to attention via structured state-space duality and adds efficient matrix-multiplication kernels. [P]

**Evidence:** S4 achieved strong long-range sequence results on benchmarks (Path-X, Long Range Arena). H3 showed SSMs can close much of the gap to attention on associative recall when combined with a shift-SSM and MLP. Mamba reports competitive language perplexity at small-to-medium scale and fast long-context inference. [P]

**Limits:** fixed-size state limits exact recall and copying; pure SSMs underperform Transformer++ on in-context learning/copying at 8B (Waleffe et al. 2024), and theory shows fixed-state SSMs cannot copy arbitrary long sequences (Jelassi et al. 2024). Input-dependent selectivity helps but does not create unbounded memory. Kernel maturity outside GPU is limited. [P/E/H]

**CPU:** decode is excellent (O(1) state per layer, one scan step per token); prefill/training is a parallel scan, moderate; kernel complexity is higher than a dense matvec but manageable in C11. [H]

**Language approaches:** pretrain on next-token prediction; use selective scan; hybridize with attention for recall; distill from a Transformer teacher to bootstrap. [P/H]

### 9.2 Linear attention and fast-weight models (RetNet, RWKV, DeltaNet, GLA, Based)

Linear attention replaces softmax attention with a kernel feature map $\phi$:

$$
y_t = \frac{\sum_{i\le t} \phi(q_t)^\top \phi(k_i) v_i}{\sum_{i\le t} \phi(q_t)^\top \phi(k_i)}.
$$

The numerator is a running matrix state $S_t = S_{t-1} + \phi(k_t) v_t^\top$, which gives O(1) decode and parallel training (via prefix scans or chunked forms). RetNet adds a retention decay; RWKV combines token-shift convolutions and gated linear recurrences; DeltaNet uses the delta rule to correct rather than merely accumulate; Gated DeltaNet adds data-dependent gating. [P]

**Evidence:** linear-attention models are competitive on many language tasks at small-to-medium scale and offer major throughput/memory advantages for long sequences. Pure linear attention loses exact-recall ability; Based adds a sliding-window attention layer to recover it. RWKV variants have been trained at multi-billion-parameter scale and are competitive in their weight class but not at frontier quality. [P]

**Limits:** matrix state interference, limited capacity, training–inference mismatch in some early variants, weaker copying/induction than softmax attention. The delta rule improves memory but adds state update cost. [P/H]

**CPU:** very good decode profile; chunked parallel training is moderately complex. Gated recurrence can map to SIMD if the state is sized to cache. [H]

### 9.3 Gated recurrent networks (LSTM, xLSTM)

LSTM introduced gated memory cells to address vanishing gradients. xLSTM (2024) adds exponential gating and a matrix memory variant (mLSTM) with covariance-like updates, reporting competitive language performance at small-to-medium scale. [P]

**Limits:** sequential training (parallelization is harder than attention/SSM); long-range exact recall limited by state size; xLSTM evidence is early and not replicated at frontier scale. [P/H]

**CPU:** sequential recurrence is simple and cache-friendly for batch 1; scaling to large hidden sizes is bandwidth-bound. Good for small edge models, less proven for foundation pretraining.

### 9.4 Convolutional and Fourier mixers (Hyena, FNet)

Hyena replaces attention with long implicit convolutions and gating, giving sub-quadratic cost and strong long-sequence results at small-to-medium scale. FNet uses unparameterized Fourier transforms to mix tokens and reports competitive BERT-level accuracy at high speed. [P]

**Limits:** convolution kernels are less adaptive than attention for content-based recall; Hyena still needs attention for some tasks at scale; FNet's quality advantage is mainly efficiency at BERT scale, not a foundation-model replacement. [P/H]

**CPU:** FFT and long convolutions can be efficient, but implementation complexity and memory traffic are nontrivial; FNet-style mixing is simple if an FFT library is available.

### 9.5 MLP-mixers

MLP-Mixer and gMLP replace attention with token-mixing and channel-mixing MLPs; they are competitive on vision at scale and gMLP is competitive on some NLP transfer benchmarks, but pure MLP language models have not matched Transformers at frontier scale. [P]

**Limits:** fixed mixing patterns have less input-dependent routing than attention; scaling to open-ended language is unproven. They are useful baselines for what "no attention" costs.

### 9.6 Memory-augmented and retrieval models

Covered in Sections 2 and 6: NTM/DNC, Memory Networks, product-key memory, kNN-LM, RETRO, Memorizing Transformers. These are the strongest evidence that non-parametric memory helps, and the weakest evidence that it replaces learned computation.

### 9.7 Neural-symbolic models

DeepProbLog integrates probabilistic logic with neural predicates; AlphaGeometry pairs a language model with a symbolic deduction engine and reports solving a substantial fraction of olympiad geometry problems. These demonstrate that learned intuition plus exact search is powerful in verifiable domains. They do not demonstrate a general architecture for open-ended language, and hand-written rules alone do not acquire world knowledge. [P/S]

### 9.8 Cross-cutting assessment of the non-Transformer literature

- **No pure non-attention architecture has been shown to match leading frontier Transformer LLMs on broad language benchmarks.** The strongest public claims are at ≤~10B scale, on selected benchmarks, or with hybrids that retain attention. This is a survey-level assessment, not a theorem. [S]
- **The most consistent failure mode is recall/copying/in-context learning**, not local syntax or perplexity. Fixed state compresses; exact retrieval requires growing memory or attention-like content addressing. [P/E]
- **Hybrids dominate the credible alternatives** because they combine complementary strengths. [P]
- **CPU-first flips some trade-offs** in favour of linear recurrences/SSMs for decode and against attention's growing KV cache, but training maturity and exact recall still favour attention at small scale.

---

## 10. Cross-cutting synthesis

### 10.1 The CPU roofline as an architectural selector

For a decoder-only model at batch size 1, the per-token cost is dominated by streaming active weights and state from memory. Let $B$ be effective memory bandwidth (bytes/s) and $W_{\text{act}}$ the bytes of weights and state touched per token. The upper bound is roughly

$$
\text{tokens/s} \lesssim \frac{B}{W_{\text{act}} + W_{\text{state/token}}}.
$$

This simple model predicts:

- **Low-bit dense weights** win immediately (fewer bytes per parameter).
- **Sparse MoE / product-key memory** wins only if the active bytes are smaller and routing does not cause excessive random DRAM access.
- **Fixed-state recurrences** win at long context because KV-cache bytes per token do not grow with context.
- **Attention layers** are cheapest when few, local, or GQA/MQA-compressed.
- **Large vocabularies** are expensive: embedding and LM-head matrices can dominate active weight bytes at small model sizes (a 32k×768 FP16 embedding is ~49 MB; the same in int8 is ~25 MB). Byte-level or smaller subword vocabularies trade sequence length for memory.
- **Unstructured sparsity** is usually a bandwidth loss, not a win, because the hardware fetches whole cache lines.

A candidate architecture should be designed against this equation from day one: state bytes, active weight bytes, and expected cache locality for each layer. This is a more useful CPU-first principle than "minimize FLOPs."

### 10.2 Language learning and generation: what has to be true

Any candidate that wants to be a foundation model must eventually demonstrate:

1. **Representation learning:** useful embeddings and features emerge from data, not hand-coded features.
2. **Compositional syntax and semantics:** it can generalize to unseen combinations and longer structures.
3. **Long-range recall and in-context learning:** it can use information from thousands of tokens back, exactly when needed.
4. **Scalable optimization:** training loss improves smoothly with parameters, data, and compute; no cliff or collapse at scale.
5. **Efficient autoregressive generation:** per-token cost is bounded; output is coherent over long generations; sampling is stable.
6. **Knowledge capacity:** it can store long-tail facts without proportionally increasing per-token compute.
7. **Adaptation:** it can incorporate new context, documents, or corrections without catastrophic forgetting.

The Transformer currently satisfies these best. Alternatives should be scored on which of these they improve and which they sacrifice.

### 10.3 Evaluation standards for this programme

- **Always match parameters, training tokens, total bytes, and wall-clock**, not just FLOPs.
- **Use synthetic capability probes and natural language together.** Synthetic tasks diagnose mechanisms (copy, induction, associative recall, variable binding, Dyck); natural language tests whether mechanisms compose into useful behaviour.
- **Hold out compositional and length OOD splits.** Random held-out splits reward memorization; OOD splits test generalization.
- **Report scaling curves, not single points.** A win at 1M parameters can vanish or reverse at 10M. Fit curves across at least three sizes where feasible.
- **Pre-register predictions and kill criteria.** Especially for speculative directions (HDC, attractor, local learning).
- **Include strong dense baselines.** A tuned Transformer at the same budget; an untrained/random baseline to quantify what learning contributes; a retrieval-only or n-gram baseline to quantify what memory contributes.
- **Measure CPU wall-clock end to end**, including tokenization, routing, memory indexing, and state updates.

---

## 11. Synthesis: what the survey implies

1. **The most defensible original programme is a hybrid, not a replacement.** The evidence points to a **factorized CPU-native associative sequence model**: a cheap gated linear-recurrent/SSM backbone, a small number of content-based recall layers, sparse structured knowledge memory, and optional external retrieval. Its novelty lies in the memory-write rules, routing/address scheme, layer topology, low-bit CPU layout, and training curriculum, not in inventing a new learning rule from scratch.
2. **Backprop stays.** Use it for representation learning; use local/delta rules for fast memory where they are natural. A gradient-free foundation model is not supported by evidence.
3. **HDC/VSA, attractors, and pure lookup are component research, not backbones.** Each has a specific capability worth probing (binding, iterative settling, exact recall) and clear limits (capacity, scaling, composition).
4. **Sparse/structured weights are the surest CPU lever.** They are orthogonal to the backbone choice and should be designed in from the start, with CPU kernels and memory layouts as co-equal research outputs.
5. **Do not pick a final architecture yet.** Run the falsification experiments in [05_minimal_experiments.md](05_minimal_experiments.md); let scaling curves and CPU roofline measurements choose among the candidate families.

The next documents translate this survey into a comparison matrix, questions, hypotheses, experiments, failure modes, and a prioritized assessment.

---

## 12. Addendum: 2026 items from the programme source register

After this survey was drafted, the existing Harboria programme package was copied into [`programme/`](programme/). Its `REFERENCES.md` contains several 2026 sources that this pass did not independently verify (live web access was unavailable). They should be treated as **published claims** until checked.

- **Weight-space programming (Ok & Lee 2026; Takehi et al. 2026).** Author-reported results on prompting frontier models to write small weight structures directly, including sparse fact-table / associative-memory forms on an ARC-style task. The reported gains are benchmark-specific and do not demonstrate a general learned foundation model. Relevant as a side probe under authored-versus-learned memory hybrids, not as evidence for the survey's core thesis. [P, unverified]
- **Vec-LUT (Li et al. 2025/2026).** A vectorized table-lookup kernel and memory-layout contribution for ultra-low-bit LLM inference on edge devices. It is an execution-layer result, not a new architecture. Relevant to the CPU roofline experiment E0. [P, unverified]
- **BitNet b1.58 2B 4T.** A ternary-weight model whose architecture is still Transformer-based; relevant as a low-bit CPU baseline, not as a non-Transformer architecture. [P]
- **ARC Prize verified testing policy.** Relevant to holdout and leakage discipline in the evaluation suite. [Documentation]

None of these items changes the survey's top-line assessment: lookup, kernel and weight-authoring results are real but component-level; none demonstrates a general non-Transformer foundation model. See [CROSSWALK.md](CROSSWALK.md) for the mapping between this survey and the programme package.

