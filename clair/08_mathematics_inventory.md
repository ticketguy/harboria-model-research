# 08 — Mathematics for a Foundation Model: A First-Principles Inventory

**Harboria Labs · Foundational Model Research · Mathematics-first round**  
**Date:** 2026-12-25 · **Status:** Research map; no architecture selected  
**Relation to earlier work:** Independent of the architecture survey in `01`–`07` and of the programme package in `programme/`. It asks a prior question: *what mathematics in the world could perform the operations a foundation model needs, whether or not current architectures use it?* It uses the programme's six research areas and three-level split.

---

## 0. Purpose and how to read this

The earlier survey compared *existing architecture families*. This document goes one level down. It treats the Transformer pipeline as one particular arrangement of mathematical operations, then inventories the broader mathematical landscape and asks, for each family, what model function it could serve, what it does well, where it breaks, and whether it is currently used.

Three rules of reading:

1. **Nothing here is a proposed architecture.** This is a map of available mathematics, not a design.
2. **The conventional pipeline is not the baseline of truth.** Each of its eight steps is one choice from a family; the document names the family.
3. **Physics is included where it supplies a real mathematical tool** (statistical mechanics, dynamical systems, renormalization, gauge theory, thermodynamics, wave/optical analogies, quantum *formalism*), not as metaphor.

A companion document, [09_memory_fabric_as_neural_substrate.md](09_memory_fabric_as_neural_substrate.md), applies this inventory to Memory Fabric. [10_mathematics_research_agenda.md](10_mathematics_research_agenda.md) turns it into a study and experiment plan.

---

## 1. What a foundation model must do, stated as operations

Before asking which mathematics could do the job, state the job without naming any architecture.

| # | Capability | Mathematical operation required | Conventional implementation |
|---:|---|---|---|
| 1 | Encode discrete symbols | Map a discrete set into a state space that supports similarity and composition | Learned embedding table |
| 2 | Represent order and structure | Attach position, role, grouping, hierarchy | Sinusoidal/RoPE rotations, additive positional embeddings |
| 3 | Bind and compose | Combine items into structured wholes that can be unpacked | Attention over token pairs; MLP superposition |
| 4 | Associate by content | Retrieve stored information from a partial or noisy cue | Softmax attention over a KV cache |
| 5 | Maintain state over time | Carry information across steps with bounded or growing state | Recurrent state; KV cache |
| 6 | Transform and compute | Nonlinear feature transforms, composition, logic-like operations | MLP + residuals + normalization |
| 7 | Select and forget | Decide what to attend to, gate, suppress, retain | Softmax, sigmoid gates, masking |
| 8 | Store durably | Long-term knowledge, episodic records, updates, deletion | Weights; external memory; retrieval |
| 9 | Learn from experience | Adjust parameters to reduce loss | Backpropagation + optimizer |
| 10 | Generalize | Extrapolate to unseen combinations, lengths, distributions | Inductive biases of the architecture |
| 11 | Represent uncertainty | Distinguish known, unknown, conflicting, probable | Softmax probabilities, calibration |
| 12 | Generate | Produce a coherent sequence or structure | Autoregressive sampling; diffusion; search |

Each row is an *operation class*, not a component. A new architecture can realize the same operation class with different mathematics. The six research areas the programme named — representation, information interaction, memory, state evolution, learning, computation — are cross-cutting labels over these rows.

**The three-level split** (from the programme brief):

| Level | What it does | What is open |
|---|---|---|
| **Representation mathematics** | Encodes information as numerical or structured states | Any representation is allowed: dense, sparse, discrete, graph, symbolic, high-dimensional, algebraic, geometric |
| **Computational mathematics** | Moves, combines, transforms and retrieves information | Any operation with a defined cost and semantics |
| **Learning mathematics** | Adjusts internal parameters or structure from experience | Any update rule: gradient, local, associative, search, program synthesis, hybrid |

**A useful discipline:** for every candidate mechanism, name which operation class from the table it serves, which level it belongs to, what its cost is, and what would falsify it. A mechanism that cannot be mapped to an operation class is decoration.

---

## 2. The conventional pipeline, decomposed into mathematics

The eight-step pipeline in the brief is one point in a much larger design space. Naming the general family behind each step shows where alternatives live.

| Step | What the Transformer does | General mathematical family | Other members of the family |
|---|---|---|---|
| 1. Tokenization | Byte-pair/subword segmentation | Discrete symbolization; quantization; coding theory | Byte-level; character-level; learned chunks; VQ codes; hash codes; morphological analyzers |
| 2. Embedding | Learned lookup table | Injection of a finite set into a vector space | Random features; holographic codes; graph embeddings; one-hot + learned linear map; algebraic codes |
| 3. Position | RoPE rotations / additive vectors | Group action / order embedding | Permutation actions; Fourier features; relative-position kernels; ordinal embeddings; topological order |
| 4. Attention | Softmax over pairwise dot products | Content-addressable associative retrieval; kernel smoothing | Hopfield energy descent; sparse distributed memory; linear attention; fast weights; RBF/kernel regression; kNN; product-key lookup |
| 5. FFN | Two linear maps + nonlinearity | Function approximation; memory lookup; feature transformation | Polynomial/Chebyshev features; decision trees; Fourier/wavelet bases; MoE; product-key memory; tensor decompositions |
| 6. Norm/residual | LayerNorm/RMSNorm + skip | Conditioning; conservation; optimization geometry | Natural gradient; spectral normalization; gradient-preserving flows; reversible layers |
| 7. Output | Linear projection to vocabulary | Classification; density estimation; decoding | Energy scores; nearest-neighbour readout; codebook readout; structured prediction |
| 8. Sampling | Categorical softmax sampling | Stochastic generation | Gumbel/argmax; beam search; MCMC; diffusion; rejection sampling |
| Training | Cross-entropy + backprop | Optimization; information-theoretic learning | Local rules; energy-based learning; EM; Bayesian updating; evolutionary search |

**Reading of the table:** every row has a family with many members. The Transformer's success is a particular combination that happened to be hardware-friendly and trainable at scale. The mathematical question is which *other members* of these families are under-explored, and which can be combined differently.

---

## 3. The broad mathematical inventory

The inventory is organised by mathematical field. For each field: the core objects, what model function they could serve, strengths, failure modes, current use in ML, and an honest maturity tag.

Tags: **E** established mathematics (theorems, standard tools); **U** used in current ML; **P** partially explored in ML; **H** plausible but underexplored hypothesis; **S** speculative for foundation models.

### 3.1 Linear algebra, tensors, and matrix analysis

**Core objects.** Vector spaces, linear maps, matrices, tensors, eigenvalues/singular values, rank, condition number, norms, positive-definiteness, matrix functions (exp, log, inverse), matrix product states.

**Functions served.** Representation (vectors, subspaces), computation (linear maps), state evolution (linear recurrences), memory (low-rank matrices).

**Strengths.** Mature numerical algorithms; SIMD/BLAS-friendly; composition is exact; spectral theory gives stability and capacity bounds.

**Failures.** Linearity alone cannot represent conditional logic, binding, or variable structure; dense matrices cost $O(d^2)$ storage and $O(d^2)$ per token; conditioning issues under low precision.

**Current use.** Everywhere. **Tag:** E/U.

**Underexplored directions.** Tensor decompositions (CP/Tucker/Tensor-Train) for structured parameters; matrix product operators for state; non-normal matrices for transient amplification and memory; exterior algebra for antisymmetric binding; random matrix theory for initialization and capacity.

### 3.2 Probability, statistics, information theory

**Core objects.** Probability distributions, Bayes' rule, entropy, KL divergence, mutual information, Fisher information, exponential families, graphical models, stochastic processes, Markov chains, martingales, concentration inequalities.

**Functions served.** Uncertainty, learning objectives, generation, generalization bounds, memory capacity limits.

**Strengths.** Principled uncertainty; information-theoretic limits tell us what is impossible (e.g., fixed-state memory bounds); exponential families link energy and probability; PAC-Bayes and MDL connect compression to generalization.

**Failures.** Exact inference is intractable in loopy models; variational approximations can be biased; entropy-based objectives do not by themselves define computation.

**Current use.** Loss functions, sampling, evaluation, diffusion models. **Tag:** E/U.

**Underexplored directions.** Information geometry (Fisher–Rao metric, natural gradient) as a *state-space* rather than an optimizer; rate–distortion theory to design memory codes; algorithmic information theory for compressibility-based learning; concentration results for high-dimensional random memories.

### 3.3 Calculus, differential equations, and analysis

**Core objects.** Derivatives, integrals, gradients, Jacobians, Hessians, differential equations (ODE/PDE/SDE), boundary value problems, variational calculus, functional analysis, Hilbert spaces, operator theory, Fourier/Laplace transforms, measure theory.

**Functions served.** Learning (gradients), state evolution (ODEs/SDEs), computation as continuous flow (neural ODEs, normalizing flows), signal transforms.

**Strengths.** Continuous-time dynamics give smooth state evolution; adjoint methods give memory-efficient gradients; functional analysis frames kernels and operators; transform theory gives convolution and spectral methods.

**Failures.** Discretization error; stiffness; ODE solvers are iterative and expensive on CPU; continuous relaxations of discrete structure can lose exactness; high-dimensional integrals are intractable.

**Current use.** Optimization, diffusion/flow models, neural ODEs, Fourier features. **Tag:** E/U/P.

**Underexplored directions.** **Variational and boundary-value formulations** of inference; **SDEs with nontrivial noise structure** for exploration and memory; **operator learning** (mapping between function spaces); **wave-equation / scattering** views of computation; **Green's functions** as stored responses to impulses.

### 3.4 Algebra: groups, semigroups, rings, categories, automata

**Core objects.** Groups (symmetry), monoids/semigroups (sequential composition), rings/fields (arithmetic), modules, algebras (Lie, Clifford, incidence), category theory (objects, morphisms, functors, monads), universal algebra, finite-state automata, monoids of transformations.

**Functions served.** Structure, composition, symmetry, sequential state, symbolic reasoning, type discipline.

**Strengths.** Composition is associative by construction; group actions encode position and symmetry exactly; monoids model sequences of transformations; category theory gives a language for compositional structure; Clifford algebras generalize complex numbers and quaternions to arbitrary dimension and encode rotations/reflections cleanly; incidence algebras encode partial orders.

**Failures.** Many algebraic structures are discrete and brittle to gradient learning; exact group operations can be expensive; category theory is a meta-language, not an algorithm; embedding discrete algebra into differentiable computation loses exactness unless carefully designed.

**Current use.** Group-equivariant networks, Lie group actions, semigroup RNNs, automata probing, geometric deep learning. **Tag:** E/P/H.

**Underexplored directions.** **Semigroup/monoid state machines as sequence backbones** (finite or learned semigroups); **Clifford/geometric algebra** for binding and rotation-based representation; **category-theoretic compositional architectures** (functors between learned categories); **ring-based memory** where addition and multiplication both act on stored elements; **automata-augmented recurrent layers** for exact counting and regular structure.

### 3.5 Combinatorics, graph theory, order theory, discrete geometry

**Core objects.** Permutations, combinations, multisets, set systems, matroids, hypergraphs, graphs, simplicial complexes, posets, lattices, Boolean functions, discrete convexity, polytopes.

**Functions served.** Binding (permutation), set-based memory, relational structure, subset selection, sparsity patterns, structured output.

**Strengths.** Exact discrete structure; permutation operators are invertible and noise-tolerant; set/multiset operations (union, intersection, difference) give exact memory algebra; graphs encode relations directly; lattices encode hierarchy and partial order; matroids encode independence and sparsity constraints.

**Failures.** Discrete optimization is NP-hard in general; combinatorial explosion as $n$ grows; set operations do not naturally produce similarity gradients; permutation groups grow factorially.

**Current use.** Graph neural networks, set transformers, attention masks, sparse training. **Tag:** E/P.

**Underexplored directions.** **Set-based memory** with learned membership functions; **permutation-equivariant binding** beyond positional encodings; **lattice-valued representations** for uncertainty and hierarchy; **matroid-constrained sparse computation**; **simplicial/higher-order networks** for multi-way relations.

### 3.6 Topology and geometry

**Core objects.** Metric spaces, manifolds, Riemannian metrics, curvature, geodesics, homology, persistent homology, sheaves, fiber bundles, connections, holonomy, Morse theory, differential geometry, symplectic geometry.

**Functions served.** Representation geometry, binding via parallel transport, memory as sections of a bundle, topological invariants for structure, manifold-constrained generation.

**Strengths.** Manifold learning captures low-dimensional structure; sheaves formalize local-to-global consistency; fiber bundles formalize "base + feature" structure; holonomy measures path-dependence (order effects); persistent homology gives multiscale shape descriptors.

**Failures.** Topological invariants are often expensive and unstable; Riemannian optimization adds cost; sheaf theory is abstract and rarely computational at scale; curvature estimates are noisy in high dimensions.

**Current use.** Manifold learning, geometric deep learning, topological data analysis, gauge-equivariant networks. **Tag:** E/P/H.

**Underexplored directions.** **Sheaf-theoretic memory** where local memories glue consistently; **connection-based binding** where transporting a value along a role path yields the associated value; **persistent homology as a capacity/interference diagnostic**; **symplectic integrators** for stable recurrent dynamics.

### 3.7 Analysis of operators, spectra, and random matrices

**Core objects.** Linear operators on Hilbert spaces, spectral theorem, singular value decomposition, random matrices (Wigner, Marchenko–Pastur), free probability, non-normal operators, pseudospectra.

**Functions served.** Capacity of associative memories; stability of recurrent dynamics; initialization; compression via low-rank structure; understanding interference.

**Strengths.** Random matrix theory gives sharp capacity thresholds for Hebbian/Hopfield memories; spectral analysis predicts stability and forgetting; free probability handles sums/products of random operators.

**Failures.** Asymptotic results assume random i.i.d. structure; real data is correlated; non-normal matrices have transient behavior not captured by eigenvalues.

**Current use.** Initialization schemes, associative memory theory, RNN stability. **Tag:** E/P.

**Underexplored directions.** **Non-normal operator theory** for transient memory and amplification; **free probability for deep random networks**; **pseudospectra as a design tool** for recurrent state.

### 3.8 Optimization and variational mathematics

**Core objects.** Convex analysis, duality, KKT conditions, proximal operators, mirror descent, natural gradient, variational inequalities, optimal transport, mean-field limits, control theory (LQR, HJB).

**Functions served.** Learning rules, inference as optimization, memory update as constrained optimization, routing as assignment.

**Strengths.** Duality gives certificates and exact solutions for structured subproblems; optimal transport gives geometry-aware distances between distributions; control theory gives principled gating and state feedback; variational formulations unify inference and learning.

**Failures.** Nonconvex landscapes; local minima; computational cost of inner optimization; optimal transport is expensive at large scale.

**Current use.** Training, variational autoencoders, diffusion, RL. **Tag:** E/U/P.

**Underexplored directions.** **Memory writes as proximal/constrained optimization**; **optimal transport for token routing and merging**; **control-theoretic gating** (Kalman-like state correction); **variational free energy as a unified learning objective**.

### 3.9 Dynamical systems and ergodic theory

**Core objects.** Flows, maps, fixed points, limit cycles, attractors, bifurcations, Lyapunov exponents, invariant measures, chaos, synchronization, coupled oscillators, ergodicity, transfer operators, Koopman operators.

**Functions served.** State evolution, iterative computation, working memory, synchronization of modules, analysis of long-term behavior.

**Strengths.** Attractors give stable memories; limit cycles give clocks and periodic patterns; synchronization gives coherent multi-module behavior; Koopman operator theory gives a linear description of nonlinear dynamics in a lifted space.

**Failures.** Chaos makes long-horizon prediction impossible; attractor capacity is limited; bifurcations make training unstable; convergence times can be unbounded.

**Current use.** RNN analysis, neural ODEs, reservoir computing, coupled oscillator models. **Tag:** E/P.

**Underexplored directions.** **Koopman/transfer-operator learning** as a linear memory backbone; **coupled oscillator networks** for binding and phase coding; **ergodic averages as a form of memory consolidation**; **bifurcation-aware training** for stability.

### 3.10 Statistical mechanics and thermodynamics

**Core objects.** Partition functions, free energy, entropy, temperature, Gibbs/Boltzmann distributions, spin glasses, replica theory, phase transitions, hysteresis, order parameters, detailed balance, fluctuation–dissipation.

**Functions served.** Energy-based memory (Hopfield), capacity limits (spin-glass theory), stochastic dynamics (Langevin), annealing for optimization, thermodynamic cost accounting.

**Strengths.** Spin-glass theory gives exact capacity results for associative memory; Boltzmann machines give a principled energy model; annealing escapes local minima; thermodynamics gives lower bounds on memory erasure cost (Landauer) and energy use.

**Failures.** Partition functions are intractable; replica calculations are approximations; equilibrium assumptions often fail for learning systems; physical energy costs may not translate to CPU costs.

**Current use.** Hopfield networks, Boltzmann machines, diffusion, energy-based models. **Tag:** E/P.

**Underexplored directions.** **Finite-temperature associative memory** for graded recall; **non-equilibrium thermodynamics** for learning dynamics; **hysteresis** as a mechanism for multi-stable memory; **free-energy principles** as a design constraint.

### 3.11 Field theory, gauge theory, and physics-inspired structures

**Core objects.** Fields, Lagrangians, symmetries, gauge invariance, Noether's theorem, renormalization group, effective field theory, lattice models, path integrals.

**Functions served.** Symmetry and invariance, hierarchical coarse-graining, effective descriptions at multiple scales, conservation laws.

**Strengths.** Gauge invariance formalizes "same content under different representations" (a core binding/relativity property); renormalization group formalizes multi-scale representation and coarse-graining; Noether's theorem links symmetries to conserved quantities; effective field theory justifies low-energy descriptions.

**Failures.** These are frameworks, not algorithms; discretization breaks exact symmetries; path integrals are intractable; most "physics-inspired" ML is analogy rather than derivation.

**Current use.** Gauge-equivariant networks, renormalization-inspired architectures, RG flow analyses of deep networks. **Tag:** E/P/H/S.

**Underexplored directions.** **Exact gauge-equivariant layers** (already partly developed); **RG-inspired hierarchical memory** where coarse memories are summaries of fine ones; **conserved quantities as architectural invariants** (e.g., norm preservation as a conservation law); **effective descriptions** for multi-scale state.

### 3.12 Signal processing, harmonic analysis, wavelets, spectral methods

**Core objects.** Fourier transform, convolution, filtering, wavelets, frames, Gabor transforms, z-transform, spectral graph theory, Hough/Radon transforms, scattering transforms.

**Functions served.** Sequence mixing, long-range convolution, multi-scale features, compression, retrieval via hashing.

**Strengths.** Convolution is $O(n \log n)$ via FFT; wavelets give localized multi-scale features; frames give stable redundant representations; spectral graph theory links graph structure to frequencies.

**Failures.** Fixed transforms are less adaptive than learned attention; FFT on CPU is fast but memory-heavy; wavelets require careful design for discrete sequences.

**Current use.** Convolutional networks, FNet, Hyena, spectral GNNs. **Tag:** E/U/P.

**Underexplored directions.** **Learned wavelet/scattering hierarchies as a sequence backbone**; **spectral filtering as a memory read operation**; **compressed sensing** for sparse memory access.

### 3.13 Coding theory, information storage, and cryptography

**Core objects.** Error-correcting codes, linear codes, LDPC, turbo codes, Reed–Solomon, sparse recovery, hashing (universal, locality-sensitive), sketches (Count-Min, HyperLogLog), Bloom filters, secret sharing, cryptographic accumulators.

**Functions served.** Durable memory, error tolerance, retrieval, provenance, integrity, privacy.

**Strengths.** Error-correcting codes make memory robust to noise; locality-sensitive hashing gives sublinear approximate search; sketches summarize streams; Bloom filters answer membership; Merkle trees give provenance; homomorphic commitments allow verification.

**Failures.** Codes add redundancy overhead; hashing loses exactness; sketches are lossy; cryptographic primitives are computationally heavy.

**Current use.** Retrieval indexes, gradient compression, provenance, model watermarking. **Tag:** E/P.

**Underexplored directions.** **Error-correcting memory writes** for associative stores; **sketch-based approximate attention**; **Merkle/provenance structures inside neural memory** (directly relevant to Memory Fabric's append-only requirement); **locality-sensitive hashing as a routing mechanism**.

### 3.14 Logic, type theory, category theory, formal methods

**Core objects.** Propositional/predicate logic, modal/temporal logic, lambda calculus, type theory, proof theory, model checking, SAT/SMT, description logic, rewriting systems, coalgebra.

**Functions served.** Exact reasoning, verification, structured knowledge, type constraints, constraint satisfaction, interpretable rules.

**Strengths.** Exact semantics; compositionality; verification; SAT/SMT solvers are powerful for constrained search; type theory gives compositional structure; temporal logic expresses sequence properties.

**Failures.** Brittleness to noise; combinatorial explosion; knowledge acquisition bottleneck; not differentiable; cannot learn open-world concepts by themselves.

**Current use.** Neuro-symbolic systems, program synthesis, verification, knowledge graphs. **Tag:** E/P.

**Underexplored directions.** **Differentiable logic** (soft satisfiability) inside a neural backbone; **type-directed generation** for structured output; **temporal logic constraints** as decoding constraints; **rewriting systems as a computation layer**.

### 3.15 Constructive and intuitionistic mathematics, topos theory, sheaves

**Core objects.** Heyting algebras, constructive proofs, topoi, sheaves, internal logic, realizability.

**Functions served.** Reasoning under partial information, local truth, constructive computation, contextual semantics.

**Strengths.** Constructive logic matches computation (proofs as programs); topoi give a generalization of sets with richer internal logic; sheaves formalize local-to-global truth, useful for context-dependent memory.

**Failures.** Very abstract; little computational ML practice; implementation at scale is unclear.

**Current use.** Almost none in ML. **Tag:** E/H/S.

**Underexplored directions.** **Contextual truth values** (a memory's validity may depend on the context of evaluation); **sheaf-like gluing of local memories**; **realizability semantics** for learned programs.

### 3.16 Order theory, domain theory, and lattices

**Core objects.** Partial orders, lattices, Boolean algebras, Heyting algebras, domains, fixpoints (Knaster–Tarski), Galois connections, formal concept analysis.

**Functions served.** Hierarchy, approximation, uncertainty, fixpoint computation, concept formation.

**Strengths.** Lattices represent uncertainty and hierarchy exactly; fixpoint theorems guarantee convergence of monotone iterations; Galois connections formalize adjoint relationships between representations; formal concept analysis derives concept hierarchies from data.

**Failures.** Discrete structure; high-dimensional lattices explode; learning lattice structure is hard.

**Current use.** Formal concept analysis, lattice-valued fuzzy logic, abstract interpretation. **Tag:** E/P.

**Underexplored directions.** **Lattice-valued memory states** (truth as an element of a lattice, not a scalar); **Galois connections between encoder and decoder**; **fixpoint-based memory retrieval** (monotone iteration to a stable answer).

### 3.17 Measure theory, functional analysis, operator algebras

**Core objects.** Measures, Lebesgue integration, Hilbert/Banach spaces, bounded operators, C*-algebras, von Neumann algebras, reproducing kernel Hilbert spaces (RKHS).

**Functions served.** Rigorous foundation for probability and kernels; infinite-dimensional representations; operator-valued features.

**Strengths.** RKHS gives exact kernel methods; operator algebras give a language for quantum and infinite-dimensional systems; measure theory underlies all probabilistic learning.

**Failures.** Abstract; most practical algorithms use finite-dimensional approximations.

**Current use.** Kernel methods, theoretical ML. **Tag:** E/P.

**Underexplored directions.** **Operator-valued kernels** for structured outputs; **noncommutative probability** for order-sensitive combination.

### 3.18 Quantum formalism (not quantum hardware)

**Core objects.** Hilbert spaces, density matrices, unitary evolution, measurement, entanglement, tensor products, partial trace, quantum channels, amplitudes vs probabilities, stabilizer formalism.

**Functions served.** High-dimensional state with tensor structure; interference between hypotheses; probabilistic inference with complex amplitudes; a formalism for compositional state.

**Strengths.** Tensor-product state represents exponential combinations compactly; interference can implement parallel hypothesis evaluation; unitary evolution is reversible and norm-preserving; density matrices represent mixed/uncertain states; the formalism is mathematically rich and well studied.

**Failures.** Classical simulation of generic quantum systems is exponentially expensive; measurement collapses state; no proven advantage for language modelling; noise and decoherence analogies are weak without hardware.

**Current use.** Quantum-inspired classical algorithms, tensor networks, quantum ML research. **Tag:** E/P/S.

**Underexplored directions.** **Tensor-network language models** (MPS/PEPS) as a classical model class; **amplitude-based retrieval** (interference for associative recall); **density-matrix memory** for uncertainty; **quantum-inspired sampling** for generation.

### 3.19 Statistical learning theory and complexity

**Core objects.** VC dimension, Rademacher complexity, PAC learning, generalization bounds, sample complexity, computational complexity classes, circuit complexity, descriptive complexity, Kolmogorov complexity.

**Functions served.** Understanding generalization, capacity, what is learnable and at what cost.

**Strengths.** Provides the language for impossibility and lower bounds; descriptive complexity connects logic to circuit classes; Kolmogorov complexity connects compression and prediction.

**Failures.** Bounds are often loose; worst-case complexity can be misleading for real data.

**Current use.** Theory of deep learning, scaling law analysis. **Tag:** E/P.

**Underexplored directions.** **Circuit complexity lower bounds for attention alternatives**; **Kolmogorov-style compression objectives**; **descriptive complexity for memory-augmented models**.

### 3.20 Game theory, decision theory, and control

**Core objects.** Nash equilibria, mechanism design, minimax, multi-agent games, Markov decision processes, optimal control, Kalman filters, Pontryagin maximum principle.

**Functions served.** Multi-module coordination, routing as assignment, adaptive computation, state estimation.

**Strengths.** Control theory gives principled state correction and gating; game theory gives equilibrium concepts for competing modules; MDPs give a formalism for sequential decisions.

**Failures.** Equilibrium computation is hard; control assumptions (linearity, known dynamics) often fail.

**Current use.** RL, routing, mixture-of-experts balancing, Kalman-style filters. **Tag:** E/P.

**Underexplored directions.** **Kalman-style memory correction** (predict/update cycle for memory slots); **assignment problems for expert routing**; **multi-agent protocols for Memory Fabric modules**.

### 3.21 Numerical analysis, approximation theory, quantization

**Core objects.** Floating-point arithmetic, rounding error analysis, stability, condition numbers, interpolation, polynomial/Chebyshev approximation, quadrature, quantization, stochastic rounding, low-rank approximation, sketching.

**Functions served.** Making any of the above computable and efficient on CPU; quantization of weights and state; error bounds.

**Strengths.** Directly determines CPU feasibility; approximation theory gives optimal low-dimensional representations; sketching gives sublinear algorithms; stochastic rounding reduces bias.

**Failures.** Low precision can destabilize recurrences; quantization error accumulates; sketching loses exactness.

**Current use.** Quantization, low-rank compression, efficient inference. **Tag:** E/U.

**Underexplored directions.** **Error-aware state representations** (different precision per state component); **adaptive-precision recurrence**; **randomized sketching for attention and memory**; **approximation-theoretic design of fixed nonlinearities**.

### 3.22 Probability on discrete structures, stochastic processes, and randomized algorithms

**Core objects.** Markov chains, random walks, branching processes, percolation, randomized search, reservoir sampling, probabilistic data structures, MCMC, Gibbs sampling, belief propagation.

**Functions served.** Sampling, approximate inference, retrieval, exploration, memory eviction.

**Strengths.** Simple and scalable; belief propagation is exact on trees; MCMC gives asymptotically exact samples; reservoir sampling gives unbiased streaming summaries.

**Failures.** Mixing time can be huge; approximations may be biased; random methods are high-variance at small scale.

**Current use.** Sampling, approximate inference, reservoir sampling, probabilistic indexes. **Tag:** E/U.

**Underexplored directions.** **Belief propagation as a memory retrieval algorithm**; **random walks for associative recall**; **reservoir sampling for continual memory** (uniform coverage of old and new items).

### 3.23 Fuzzy logic, possibility theory, rough sets, evidence theory

**Core objects.** Fuzzy sets, t-norms/t-conorms, possibility theory, Dempster–Shafer belief functions, rough sets, three-valued/paraconsistent logic.

**Functions served.** Graded truth, uncertainty with ignorance, conflict preservation (belief and plausibility), handling contradictory evidence.

**Strengths.** Explicitly represents partial truth and conflicting evidence (directly relevant to Memory Fabric's conflict preservation and ELLA); paraconsistent logic allows contradictions without explosion; evidence theory separates belief from plausibility.

**Failures.** Less developed for large-scale learning; fuzzy operators can be ad hoc; combining rules is contested.

**Current use.** Fuzzy control, expert systems, some neuro-fuzzy models. **Tag:** E/P.

**Underexplored directions.** **Belief-function memory states** where each memory carries a belief/plausibility interval; **paraconsistent truth values** for conflict overlays; **t-norm-based binding** as a differentiable generalization of AND/XOR binding.

### 3.24 Mereology, part-whole, and formal ontology

**Core objects.** Part-whole relations, mereology, ontologies, description logics, conceptual graphs.

**Functions served.** Hierarchical decomposition, composition, knowledge organization.

**Strengths.** Explicit part-whole structure; formal semantics; good for structured knowledge.

**Failures.** Manual ontology construction; brittle; not learned.

**Current use.** Knowledge graphs, ontology engineering. **Tag:** E/P.

**Underexplored directions.** **Learned mereological structure** (discover part-whole relations from data); **ontology-constrained generation**.

### 3.25 Category theory and operads (compositional)

**Core objects.** Categories, functors, natural transformations, monoidal categories, operads, enriched categories, string diagrams.

**Functions served.** Compositional semantics, multi-input operations, hierarchical structure, formal design language.

**Strengths.** Operads formalize operations with multiple inputs; monoidal categories formalize parallel composition; string diagrams are a graphical syntax for tensor networks and circuits; functors map between compositional systems.

**Failures.** Abstract; little empirical ML; implementation is a research programme.

**Current use.** Categorical ML, applied category theory, string-diagram methods. **Tag:** E/H/S.

**Underexplored directions.** **Operadic composition of learned modules**; **functorial mappings between representation levels**; **string diagrams for memory operations**.

### 3.26 Algebraic topology and homotopy theory

**Core objects.** Homotopy groups, cohomology, persistent homology, sheaves on sites, spectral sequences, Morse theory.

**Functions served.** Multi-scale structure, invariants, obstructions to composition, analysis of representation spaces.

**Strengths.** Persistent homology gives multiscale shape; cohomology gives invariants; homotopy captures higher-order structure.

**Failures.** Expensive; unstable in high dimensions; mostly diagnostic.

**Current use.** Topological data analysis, representation analysis. **Tag:** E/P.

**Underexplored directions.** **Topological diagnostics for binding failures**; **persistent homology of memory capacity**.

### 3.27 Game-theoretic and economic mechanisms for memory

**Core objects.** Auctions, matching markets, Shapley values, mechanism design, congestion games, potential games.

**Functions served.** Allocation of memory slots, eviction policies, importance scoring, provenance weighting.

**Strengths.** Principled allocation; incentive-compatible mechanisms; Shapley values attribute contribution.

**Failures.** Computational hardness; assumptions about utility.

**Current use.** Routing, feature attribution. **Tag:** E/P.

**Underexplored directions.** **Memory eviction as a mechanism design problem**; **Shapley-style attribution of stored memories to outputs**; **matching for write allocation**.

---

## 4. Mapping the inventory to the six research areas

| Research area | Mathematical families that could serve it | Most underexplored |
|---|---|---|
| **Representation** | Linear algebra, tensors, HDC/VSA, Clifford algebra, lattices, sheaves, coding theory, topology, fuzzy/belief states | Clifford/geometric algebra; lattice-valued states; belief-function states; sheaf-valued representations |
| **Information interaction** | Associative memory (Hopfield, SDM, fast weights), kernel methods, graph/hypergraph operations, permutation binding, belief propagation, optimal transport | Set/multiset algebras; operator-valued kernels; belief-propagation retrieval; permutation-equivariant binding |
| **Memory** | Associative memory, random matrix theory, coding theory (error-correcting, sketches, Merkle), statistical mechanics (spin glasses, hysteresis), order theory, mechanism design | Error-correcting memory writes; provenance structures; non-equilibrium memory dynamics; lattice-ordered memory |
| **State evolution** | Dynamical systems, ODE/SDE, Koopman operators, control theory, semigroups, coupled oscillators, RG/effective theories | Koopman-linearized dynamics; semigroup state machines; control-theoretic gating; multi-scale RG hierarchies |
| **Learning** | Optimization/variational, information geometry, Bayesian updating, predictive coding, EM, evolutionary search, program synthesis, game theory | Natural-gradient state dynamics; variational memory writes; Kolmogorov-style compression objectives |
| **Computation** | Numerical analysis, quantization, sparse/sketching algorithms, FFT/wavelets, lookups, circuits, automata | Adaptive-precision recurrence; sketch-based attention; automaton-augmented layers; wavelet hierarchies |

**Observation:** the families that appear in *more than one* area (associative memory, dynamical systems, order/lattice theory, coding theory, information geometry, tensor networks) are the strongest candidates for a unifying substrate. Memory Fabric is an attempt to make one such substrate (associative memory with dynamics and provenance) intrinsic.

---

## 5. What is conspicuously absent from current foundation models, and why

This section is the direct answer to the question: *where did integration, differentiation, permutations, combinations, and sets lose their way?*

### 5.1 A short taxonomy of absences

| Mathematical family | Where it appears in current ML | Where it is absent | Main reason for absence |
|---|---|---|---|
| Continuous integration / differential equations | Diffusion models, neural ODEs, normalizing flows | Core sequence models; memory dynamics; learning rules | Iterative solvers are expensive on CPUs; discrete tokens resist continuous relaxation; backprop through many steps is unstable |
| Discrete summation / combinatorial aggregation | Softmax weighted sums | Exact set operations, counting, combinatorial selection | Softmax replaces discrete sums with differentiable approximations; exact combinatorics is non-differentiable and non-smooth |
| Differentiation as a state update | Backprop, adjoints | Online state evolution; memory writes | Backprop is a training-time algorithm, not a runtime state transition; local derivatives are noisy |
| Permutations | Positional encodings, equivariant layers | Binding, structured memory addressing, role assignment | Factorial state space; learned position encodings are a weak substitute; permutation-invariant set layers erase order |
| Combinations / subsets | Top-k routing, sparse attention | Memory slot selection, evidence combination, structured retrieval | Combinatorial explosion; hard selection breaks gradients; approximate top-k is a workaround |
| Sets / multisets | Set transformers, DeepSets, attention | Memory algebra, knowledge representation, conflict handling | Sets have no canonical order; neural networks are optimized for ordered tensors; multiset semantics (duplicates matter) are rarely modeled |
| Lattices / partial orders | Formal concept analysis, fuzzy logic | Uncertainty, hierarchy, conflict-preserving memory | Lattice operations are non-differentiable and high-dimensional lattices explode |
| Groups / monoids | Equivariant networks, automata probing | Composition, binding, sequential state | Discrete algebra is brittle under gradients; continuous relaxations lose exactness |
| Coding theory | Retrieval hashing, compression | Memory writes, error correction, provenance | Seen as an engineering add-on, not a representation |
| Topology / sheaves | TDA diagnostics | Contextual truth, gluing local memories | Abstract and expensive; no established differentiable training |
| Statistical mechanics beyond Hopfield | Boltzmann machines, diffusion | Multi-stable memory, phase-transition computation | Partition functions intractable; equilibrium assumptions fail |

### 5.2 Why this happened — five structural causes

1. **Differentiability bias.** Gradient-based learning rewards operations that are smooth and vectorizable. Integration, summation over combinatorial sets, permutations, and lattice operations are discrete, non-smooth, or high-dimensional. They were replaced by smooth approximations (softmax, attention, continuous relaxations) that are trainable but lose exactness.
2. **Hardware co-design.** GPUs reward dense matrix multiplication. Operations that are irregular (set operations, combinatorial search, exact counting, permutations) map poorly to tensor cores. The "hardware lottery" selected for architectures built from matmuls.
3. **The sequence-to-sequence framing.** Language modelling was framed as predicting the next token from a fixed-length context, which naturally led to attention over positions. Set-valued, permutation-invariant, or dynamically structured state had no obvious place in that framing.
4. **Statistical learning theory's focus on smooth function classes.** Generalization theory developed around continuous function approximation and empirical risk minimization; discrete/combinatorial representations were treated as symbolic AI, outside the statistical paradigm.
5. **The success of scale.** Once dense Transformers started scaling, the incentive was to optimize them rather than explore operations that did not scale with the same kernels. Alternatives that require different hardware or algorithms were underfunded.

### 5.3 Why the absence is not a proof of uselessness

Each absence is an *opportunity*, but only if the operation can be made:
- **computable** (tractable cost on CPU),
- **learnable** (trainable from data, or exactly specified),
- **composable** with other operations,
- **evaluable** on a falsifiable task.

The history of ML is full of mathematical tools that were "absent" until the right formulation appeared (convolution, attention, diffusion). Conversely, many elegant mathematics never produced a scalable learner. The research agenda in [10](10_mathematics_research_agenda.md) is designed to find out which absences are opportunities.

---

## 6. Physics as a source of mathematical tools

Physics contributes genuine mathematical structures, not just metaphors. The table separates the two.

| Physics concept | Mathematical structure | Potential model use | Honest status |
|---|---|---|---|
| Statistical mechanics | Free energy, partition function, Boltzmann distribution | Energy-based memory, graded retrieval, annealing | Established in Hopfield/Boltzmann machines; finite-temperature memory is underexplored |
| Spin glasses | Replica theory, disorder, phase transitions | Capacity limits of associative memory; interference | Established theory; extensions to structured/correlated patterns are open |
| Renormalization group | Coarse-graining, fixed points, universality | Hierarchical multi-scale memory; effective descriptions | Plausible; RG-inspired architectures exist but are not proven at scale |
| Gauge theory | Connections, curvature, holonomy, gauge invariance | Binding as parallel transport; invariance to representation change | Mathematically precise; gauge-equivariant networks exist; full gauge-theoretic memory is speculative |
| Thermodynamics | Entropy, free energy, Landauer limit, fluctuation–dissipation | Cost accounting; noise–memory trade-offs; dissipation as forgetting | Useful as constraints/diagnostics, not as an architecture by itself |
| Dynamical systems / chaos | Attractors, Lyapunov exponents, bifurcations | Working memory, synchronization, multi-stability | Established; chaos limits predictability |
| Wave physics / optics | Wave equation, interference, diffraction, holography | Holographic reduced representations; interference-based retrieval; Fourier-domain memory | HRR is established; optical analogies are mostly classical math |
| Quantum formalism | Hilbert space, density matrices, entanglement, measurement | Tensor-network models; interference; uncertainty states | Tensor networks are real classical tools; quantum advantage for LM is unproven |
| Field theory | Lagrangians, symmetries, Noether | Conservation laws as invariants; symmetry-constrained learning | Speculative for foundation models |
| Control theory | State-space, feedback, Kalman, observability | Gating, state correction, memory update | Well-established mathematics; underused in deep architectures |
| Network science | Percolation, small-world, community structure | Routing, connectivity, capacity | Mostly diagnostic |
| Non-equilibrium physics | Entropy production, active matter, dissipative structures | Learning as dissipation; self-organization | Speculative |

**Rule:** a physics concept enters the programme only when it yields a specific equation, algorithm, or invariant that can be tested. "Physics-inspired" without a derivation is not a research direction.

---

## 7. Cross-cutting observations

1. **The most fertile absences are discrete-algebraic and geometric, not continuous.** The Transformer already uses continuous linear algebra and calculus heavily. The underexplored territory is sets, permutations, lattices, groups, sheaves, error-correcting codes, and gauge/connection structures.
2. **Exactness vs differentiability is the central tension.** Discrete mathematics gives exactness but breaks gradients; continuous relaxations give gradients but lose exactness. A promising research direction is *hybrid exact–approximate* systems where a discrete structure is learned or compiled and a continuous module interfaces with it.
3. **Memory is where several families converge.** Associative memory (spin glasses), error-correcting codes, order theory, and dynamical systems all describe durable, updatable, interference-prone storage. Memory Fabric is the natural testbed for this convergence.
4. **CPU-first rewards the irregular.** Sparse, discrete, lookup, and bit-parallel operations can be very fast on CPUs if laid out well; they are poorly matched to GPUs. A CPU-first programme has a comparative advantage in exactly the mathematics that the GPU era neglected.
5. **Information-theoretic limits are the guardrails.** Before investing in a representation, check its capacity bound (state bits, rank, entropy). Many elegant representations fail because they cannot store enough.

---

## 8. How this document is used

- [09_memory_fabric_as_neural_substrate.md](09_memory_fabric_as_neural_substrate.md) applies this inventory to Memory Fabric: which mathematical objects it currently uses, which it could use, and what would make it an intrinsic neural memory substrate.
- [10_mathematics_research_agenda.md](10_mathematics_research_agenda.md) gives the study order, the first five mathematical probes, and the experiments that would test them.
- The existing architecture survey (`01`–`07`) remains the reference for what has been empirically demonstrated in existing architecture families; this document does not repeat those results.
