# 03 — Detailed Research Map

**Programme:** Harboria Labs Foundational Model Research  
**Version:** 0.1 · **Date:** 24 December 2026  
**Planning basis:** Evidence gates and deliverables, not calendar promises. The programme proceeds when the previous gate has produced usable evidence.

## 1. End-to-end map

```text
PROGRAMME SETUP
    |
    v
LITERATURE + CAPABILITY DEFINITION
    |
    v
BENCHMARK + BASELINE FOUNDATION
    |
    v
PRIMITIVE EXPERIMENTS
  |          |           |           |
  v          v           v           v
REPRESENTATION  ASSOCIATION  DYNAMICS  LEARNING
  |          |           |           |
  +----------+-----------+-----------+
                    |
                    v
          COMPETING MICRO-ARCHITECTURES
                    |
                    v
          LEARNED COMPOSITIONAL CAPABILITY
                    |
                    v
             LANGUAGE MODELING
                    |
                    v
          GENERALIZATION + SCALING
                    |
                    v
        ARCHITECTURE FREEZE CANDIDATE
                    |
                    v
         ASI INFERENCE ADAPTER DESIGN
                    |
                    v
          VALIDATION / RELEASE REVIEW
```

The arrows are decision dependencies. The research tracks can run in parallel within a phase, but later claims depend on earlier evidence.

## 2. Phase map

### Phase 0 — Programme setup and research governance

**Objective:** Make the programme reproducible and keep the model project separate from inference infrastructure.

Tasks:
- Create a dedicated research repository or clearly scoped directory.
- Adopt the charter, architecture research document and experimental protocol.
- Establish literature, experiment and decision logs.
- Record the actual local CPU, RAM, operating system, compiler and available development tools. Do not assume a specific RAM amount from an aspiration or previous target.
- Record Gemini Neon access/model identifier and API settings.
- Record the DeepSeek model identifier and API router/provider used through Claude Code; keep the provider name configurable rather than assuming one.
- Define rules for secrets, proprietary data and model-provider retention.

Deliverables:
- Research repository structure.
- Machine baseline report.
- Collaborator configuration record.
- Decision and experiment templates.

**Exit gate:** A new contributor can understand the model/runtime boundary, reproduce the development environment and locate the research record.

### Phase 1 — Literature survey and capability specification

**Objective:** Understand the strongest relevant alternatives and define the capabilities the new model must ultimately demonstrate.

Research lanes:
1. Associative memory, modern Hopfield networks and content-addressable memory.
2. Hyperdimensional computing and vector-symbolic architectures.
3. State-space, recurrent, attractor and energy-based systems.
4. Sparse, discrete, ternary and lookup-based computation.
5. Weight-space programming and explicit parameter authoring.
6. Non-backpropagation and hybrid learning.
7. Language modeling and sequence generation outside standard Transformer stacks.
8. Generalization, ARC-style abstraction and contamination-resistant evaluation.

Tasks:
- Read primary sources; record what each result actually demonstrates and what it does not.
- Separate model-architecture contributions from kernel/runtime optimization.
- Build a comparison matrix across representation, memory, dynamics, learning, data, compute and demonstrated tasks.
- Write capability definitions and construct the first synthetic evaluation tasks.

Deliverables:
- Literature map with evidence labels.
- Capability specification.
- Candidate architecture matrix.
- Initial internal benchmark design.

**Exit gate:** Every candidate track has a concrete hypothesis, primary-source reading set, minimum falsification experiment and known limitations.

### Phase 2 — Benchmark and baseline foundation

**Objective:** Establish trustworthy measurements before optimizing or selecting a new model.

Tasks:
- Implement small baseline systems for associative retrieval, HDC/VSA binding, a recurrent/state-space sequence process and a simple symbolic rule engine.
- Establish a small Transformer language baseline and a CPU-optimized low-bit reference model.
- Set CPU-only measurement conventions: warm-up, repeat count, thread count, input size, context size and peak memory.
- Separate task accuracy from memory use, latency, throughput and training cost.
- Create public development splits and untouched private holdouts.

Deliverables:
- Benchmark runner and scoring definitions.
- Baseline implementations/configurations.
- Hardware and runtime report.
- Evaluation data cards and leakage controls.

**Exit gate:** Baselines can be rerun, metrics are stable enough to compare, and evaluation data is separated from development data.

### Phase 3 — Primitive experiments

**Objective:** Determine which mathematical mechanisms are useful before combining them.

#### Experiment P1: Associative retrieval

- Store patterns/facts at increasing capacity.
- Query with exact, partial and corrupted cues.
- Measure recall, precision, false retrieval, collisions, latency and bytes per stored item.
- Compare sparse table, HDC/VSA, Hopfield-like and simple hashed/vector baselines.

#### Experiment P2: Role binding and compositional representation

- Encode relations with entities, roles, order and attributes.
- Reverse roles and reorder descriptions.
- Introduce unseen entity symbols and unseen combinations.
- Measure role-filler accuracy, interference and generalization.

#### Experiment P3: State dynamics and sequence processing

- Compare one-step updates, recurrent state updates and iterative settling.
- Test short- and long-range dependencies, distractors and state resets.
- Measure convergence, oscillation, forgetting, latency and memory growth.

#### Experiment P4: Learning-rule bake-off

- Use a synthetic task generator with held-out combinations.
- Compare backpropagation baseline, local/Forward-Forward, associative updates and one structural/search-based method.
- Hold data, capacity and compute reporting constant.
- Measure sample efficiency, generalization and stability.

#### Experiment P5: Integer / lookup CPU microbenchmarks

- Compare dense arithmetic, sparse integer operations, packed bit operations and lookup layouts on the actual CPU.
- Measure cache effects, memory bandwidth, batch-size sensitivity and end-to-end task impact.
- Do not infer model superiority from kernel speed alone.

Deliverables:
- Mechanism scorecards.
- Reproducible test harnesses.
- Failure cases and complexity analysis.

**Exit gate:** At least one candidate mechanism in representation/memory/dynamics/learning demonstrates a reproducible benefit on a meaningful task, and its weaknesses are documented.

### Phase 4 — Competing micro-architectures

**Objective:** Combine only mechanisms that solve demonstrated problems.

Build at least two or three distinct small candidate models, rather than one hybrid from the outset. Candidate examples:

- Associative + distributed representation model.
- Recurrent/state-space + structured memory model.
- Sparse discrete/integer + learned representation model.
- A hybrid selected from P1–P5 results.

Each model must include:
- Input representation.
- State update and computational graph.
- Memory representation and retrieval.
- Learning algorithm.
- Parameter format.
- Output mechanism.
- Training/inference cost model.

Deliverables:
- Architecture cards and executable toy models.
- Ablations showing the value of each component.
- Comparative evaluation under fixed data and CPU budgets.

**Exit gate:** At least one candidate learns nontrivial internal structure and transfers to held-out compositions. A hand-authored answer table does not pass this gate.

### Phase 5 — Learning and knowledge acquisition

**Objective:** Move from a proof of mechanism to a model that learns broad reusable features.

Tasks:
- Expand from synthetic data to controlled natural-language and structured corpora.
- Compare learning algorithms at matched data and resource budgets.
- Investigate staged learning: local objectives, prediction, associative updates, structural edits, replay and consolidation.
- Measure forgetting, interference, correction and retention.
- Test whether the model can learn new concepts and relations without manual rule authoring for every case.

Deliverables:
- Training pipeline and dataset lineage.
- Learning curves and sample-efficiency analysis.
- Forgetting/interference study.
- Model checkpoints and training reproducibility record.

**Exit gate:** The model acquires reusable representations from data and demonstrates measurable transfer to held-out concepts/tasks.

### Phase 6 — Language and generalization

**Objective:** Demonstrate that the model can process and generate language rather than only solve structured toy tasks.

Tasks:
- Compare byte, character, subword and learned-unit representations.
- Train next-unit or alternative sequence objectives.
- Evaluate syntactic and semantic dependencies, rare forms, paraphrase robustness and long-range context.
- Test open-ended generation, instruction following and structured output.
- Separate memorized factual recall from compositional reasoning and linguistic generalization.
- Maintain a small Transformer and state-space model as language baselines.

Deliverables:
- Text training/evaluation pipeline.
- Language-modeling and generation report.
- Generalization and failure analysis.

**Exit gate:** A candidate produces useful, learned language behavior on held-out data without delegating generation to an external LLM.

### Phase 7 — CPU scaling and systems co-design

**Objective:** Improve capacity and execution efficiency without obscuring capability regressions.

Tasks:
- Optimize data layout, memory locality, sparse activation and cache-aware scheduling.
- Evaluate integer formats, quantization and lookup kernels where mathematically compatible.
- Explore SIMD paths (AVX2/AVX-512/NEON as supported by actual hardware) behind portable fallbacks.
- Profile memory bandwidth, cache misses, thread scaling and prefill/decode separately.
- Integrate relevant Little Fig techniques after the model representation stabilizes.
- Test scaling with model capacity, sequence length, training data and compute.

Deliverables:
- Optimized CPU execution path.
- Scaling curves and profiler reports.
- Capability-versus-resource frontier.
- Portability and reproducible build notes.

**Exit gate:** Performance gains persist in end-to-end tasks, with capability loss measured and explicitly accepted or rejected.

### Phase 8 — ASI compatibility and release review

**Objective:** Integrate the model only after its own behavior and interface are sufficiently stable.

Tasks:
- Define a model-level inference contract: input encoding, state lifecycle, memory format, generation API, batching, cancellation and error reporting.
- Design an ASI adapter without changing model semantics.
- Test deterministic and nondeterministic modes as appropriate.
- Run security, data and license reviews.
- Publish limitations, benchmark procedures and reproducibility instructions.

Deliverables:
- Model specification and model card.
- ASI adapter design/implementation when justified.
- Reproducibility package.
- Release decision record.

**Exit gate:** Independent reproduction and review support a release claim that accurately describes the model's demonstrated capabilities.

## 3. Workstream ownership

| Workstream | Main responsibility | Key output |
|---|---|---|
| Mathematics and theory | Formalize representations, update rules, learning objectives and complexity | Derivations and mechanism specifications |
| Representation and memory | Test vectors, symbols, bindings, associative recall and memory updates | Memory/representation primitives |
| Dynamics and sequence | Test recurrence, state-space, attractors and convergence | Sequence/state mechanisms |
| Learning | Compare learning methods and sample efficiency | Training and adaptation algorithms |
| CPU systems | Native C11/C++, memory layouts, SIMD, LUT and profiling | Efficient kernels and runtime components |
| Data and evaluation | Dataset design, holdouts, scoring, baselines and audit | Trusted benchmark suite |
| Research operations | Collaborator prompts, literature logs, decisions and reproducibility | Research ledger and review records |

One person or model may contribute to multiple workstreams, but every deliverable still needs an accountable human owner and a reproducible record.

## 4. Model-assisted research workflow

For each workstream question:

1. ChatGPT frames the question and defines the evidence needed.
2. Gemini Neon independently proposes or critiques a solution via Google's cloud service.
3. DeepSeek is queried through the configured API router from Claude Code; Claude Code runs local inspection/build/test actions where applicable.
4. Responses are compared only after the independent round.
5. Primary sources, equations and code are checked.
6. The best hypothesis becomes an experiment, not an automatic architecture decision.
7. Results and rejected alternatives enter the decision log.

Use exact model IDs and provider identifiers in the session record. Treat model outputs as suggestions, not ground truth.

## 5. First experimental campaign — recommended order

1. **Machine baseline and toolchain report.** Record the real CPU, RAM, OS, compiler, thread behavior and available profiling tools.
2. **Associative memory benchmark.** Establish capacity, retrieval quality, interference and latency curves.
3. **Role-binding benchmark.** Prove that relations and argument roles remain distinct under composition and unseen symbols.
4. **State-dynamics benchmark.** Compare recurrence and iterative settling under long-range dependencies, distractors and convergence controls.
5. **Learning-rule comparison.** Test whether at least one nonstandard or hybrid learning method acquires structure from examples.
6. **CPU kernel comparison.** Determine whether integer, sparse or lookup computation materially improves realistic workloads.
7. **First micro-architecture tournament.** Combine only the primitives that passed their individual tests.

This order prevents us from prematurely optimizing a weak representation or building a large system around a mechanism that cannot generalize.

## 6. First-month equivalent: what “done” looks like for the first milestone

The first milestone is complete when the repository contains:

- Approved charter, architecture research map and experiment protocol.
- Hardware/toolchain inventory from the actual development machine.
- Verified source register with primary references.
- A small baseline suite and scoring definitions.
- P1–P5 experiment specifications and initial results for at least P1 and P2.
- A decision record identifying which mechanisms deserve continued work and which should be paused.

This is a milestone definition, not a time estimate. Progress is determined by completed evidence, not by calendar pressure.

## 7. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Toy-system trap | A hand-coded system may look intelligent while only replaying encoded rules. | Require data-driven learning and held-out compositional tests. |
| Premature hybridization | Too many mechanisms make results uninterpretable. | Test primitives separately; add one mechanism at a time with ablations. |
| CPU constraint becomes dogma | Avoiding useful operations can damage capability unnecessarily. | CPU-first measurement, not integer-only ideology. |
| API-model authority bias | Fluent outputs can conceal unsupported claims. | Independent proposals, primary-source checks and experiments. |
| Benchmark overfitting | Repeated tuning on visible tasks inflates apparent generalization. | Locked holdouts, task-family splits and external evaluation where possible. |
| Runtime/model confusion | ASI changes could distract from model research. | Keep a stable model interface and defer adapter work until late. |
| Unfair comparisons | Different data, hardware or tool access distorts conclusions. | Declare budgets and controls; report mismatches. |
| Overclaiming novelty | Existing methods may already contain the proposed mechanism. | Literature review, component-level novelty statements and prior-art comparison. |

## 8. Decision points

At the end of each phase, answer:

- What did we actually demonstrate?
- What did we only assume?
- Which result is reproducible?
- What failed, and under what conditions?
- Which candidate should be promoted, revised, paused or rejected?
- What is the next smallest experiment that reduces the most uncertainty?

The programme should advance by reducing uncertainty, not by accumulating code or increasing model size.
