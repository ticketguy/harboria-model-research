# 00 — Research Charter

**Programme:** Harboria Labs Foundational Model Research  
**Working theme:** Beyond Transformers  
**Version:** 0.1 · **Date:** 24 December 2026  
**Status:** Initial charter for research, not a claim that a new architecture has already been established.

## 1. Mission

Design, investigate and eventually build an original general-purpose foundation model whose core computational architecture is developed from first principles rather than assumed to be a Transformer.

The research will examine alternative ways to represent information, learn from data, retain and retrieve knowledge, process sequences, compose concepts, reason, and generate language. It will favor CPU-efficient computation and transparent, testable mechanisms where those choices improve capability or efficiency, but it will not treat integer arithmetic, sparsity, lookup tables, symbolic structures or gradient-free learning as goals in themselves. They must earn their place through evidence.

The ambition is a **general-purpose foundation model**, not merely a rule engine, retrieval system, task-specific solver, inference runtime, agent harness or model wrapper.

## 2. Central research question

> Can we construct a general-purpose model that learns reusable representations and skills, generalizes beyond its training examples, handles language and structured information, and scales through a computational architecture that is fundamentally different from conventional Transformer stacks?

This question is deliberately open. A successful answer may be a fully novel architecture, a hybrid architecture, or a finding that one or more established mechanisms are indispensable. The programme must not predetermine its result.

## 3. What “the model itself” means

For this programme, the model consists of the learned and/or authored structures that define its representational capacity and computation:

- **Representation:** how inputs, concepts, relations, sequences and internal state are encoded.
- **Parameters / weights:** what is stored, how it is organized, what each parameter controls, and how it is modified.
- **Computation:** the operations that transform current state and input into new state and outputs.
- **Learning:** how the model acquires and updates its representations and parameters from data or feedback.
- **Memory:** what information persists, how it is retrieved, how it is updated and how interference is managed.
- **Generation / decoding:** how internal state becomes language or another structured output.

These are model questions. They are distinct from the inference engine, orchestration layer, tool interface, computer-use harness and product application.

## 4. Relationship to existing Harboria infrastructure

### ASI inference engine

ASI is the existing inference infrastructure. It is not the research subject in this programme. The new model may eventually receive an ASI-compatible execution adapter, but the research must first define and validate the model's own computation and state requirements. Do not redesign ASI merely to accommodate an architecture that has not yet been selected.

### Little Fig and CPU execution research

Little Fig and related work can contribute techniques for memory-aware training, quantization, weight storage, bounded-memory execution and CPU inference. These are enabling capabilities, not a reason to inherit a particular architecture. The model programme should maintain a clean boundary between the architecture and the runtime/optimization layer.

### C11/C++

C11/C++ are preferred candidates for native kernels, data structures and CPU prototypes. They do not need to be used for every research notebook or data-preparation task. A high-level language may be used to test a mathematical hypothesis quickly, provided the final mechanism can be specified precisely and ported to the intended native implementation. Avoid rewriting an unproven idea in C merely to make it look low-level.

## 5. Research decisions already made

| Dimension | Decision | Consequence |
|---|---|---|
| Ambition | General-purpose foundation model | Must address language, reusable knowledge, generalization and multiple task families; not just fixed rules. |
| Learning | Open | Compare gradient-based, gradient-free, local, associative, predictive, evolutionary, programmatic and hybrid methods. |
| Hardware | CPU-first | Primary prototypes and systems measurements must run on CPU; GPU may be used later as an additional scaling path, not an entry requirement. |
| Existing inference | ASI already exists | Keep model research separate; design integration after model contracts are clear. |

## 6. Research principles

1. **Architecture-neutral at the start.** No candidate mechanism is the winner before controlled comparison.
2. **Learning must be demonstrated.** A manually populated knowledge table can establish a useful memory mechanism, but it does not by itself demonstrate a general learning system.
3. **Generalization over memorization.** Tests must include held-out compositions and tasks, not only questions that can be answered by storing examples.
4. **Capability and efficiency are separate axes.** A faster or smaller model is not automatically more capable; a more capable model is not automatically efficient.
5. **Inspectability is valuable but not sufficient.** Human-readable weights or rules are desirable where practical, but they must not replace capability testing.
6. **CPU-first is an engineering constraint, not a theory of intelligence.** If the best mathematical primitive is not naturally integer or sparse, test it honestly and then look for efficient implementations.
7. **No unsupported claims.** Every benchmark result, speedup, parameter reduction or accuracy claim must identify its baseline, hardware, dataset, settings and measurement procedure.
8. **Independent verification.** No model assistant, author or implementation is the sole judge of its own result.
9. **Reproducibility.** Preserve code, data lineage, seeds, configurations, logs and exact model/provider identifiers.
10. **No premature productization.** Do not design the project around a public demo or release date before the core model works.

## 7. Capability target

The long-term target is a model capable of learning and using reusable structure across several domains. Capability development should be staged:

### Early research capabilities

- Encode and retrieve patterns robustly.
- Bind entities to roles and relations without confusing their order.
- Compose known primitives into unseen combinations.
- Learn from examples rather than relying only on manually authored facts.
- Preserve and update context over multiple steps.
- Distinguish supported, unsupported and conflicting information.

### Intermediate model capabilities

- Learn useful representations from raw or lightly structured data.
- Model sequences and dependencies.
- Perform language understanding and generation beyond templates.
- Transfer learned structure to held-out tasks and domains.
- Improve through additional data or feedback without catastrophic degradation.

### Foundation-model capabilities

- Broad language competence and instruction following.
- Multi-step reasoning and compositional generalization.
- Robust knowledge use and context management.
- Adaptation across multiple task families.
- A credible path to multimodal inputs/outputs if and when the text-first system justifies it.

These are target capabilities, not claims about the first prototype.

## 8. Non-goals and exclusions

- Rebuilding or replacing the ASI inference engine as part of the initial model research.
- Building only a hand-authored symbolic rule engine and calling it a foundation model.
- Treating a tokenizer replacement, quantizer or faster matrix kernel as a new model architecture by itself.
- Assuming that removing Transformers means removing all learned numerical computation.
- Requiring zero floating-point operations before evidence supports that constraint.
- Using Gemini, DeepSeek or another frontier model as a hidden dependency in the deployed model's inference path.
- Selecting an arbitrary parameter count or promising frontier-level capability before scaling evidence exists.

## 9. Research collaborators and governance

The collaboration setup is:

- **ChatGPT:** research synthesis, architecture framing, mathematical critique, document maintenance and independent review.
- **Gemini Neon:** cloud-based independent proposal generation, literature exploration, long-context analysis and adversarial critique.
- **DeepSeek via API router in Claude Code:** model-assisted coding and analysis through the user's local development workspace. The DeepSeek model is API-served; local hardware is not assumed to host its weights.
- **Claude Code:** local development environment/client and tool workspace. Record the exact routed model and provider for each research session; do not label Claude Code itself as the DeepSeek model.
- **Harboria Labs / human research owner:** research ownership, final decisions, source review, experiment acceptance and release authority.

No assistant's output is ground truth. Important claims must be checked against primary papers, official documentation, source code, mathematical derivations or independent experiments. Keep proprietary or sensitive material out of third-party API prompts unless its data handling terms have been reviewed.

## 10. Success criteria and stage gates

Success is not defined by one benchmark or one attractive architectural diagram. The programme advances through evidence gates:

- **Gate A — Research readiness:** the literature map, capability definitions, benchmark protocol and baseline plan are documented.
- **Gate B — Mechanism validity:** individual proposed mechanisms work on controlled synthetic tests and have clear failure boundaries.
- **Gate C — Learning validity:** at least one candidate learns internal structure from data and generalizes beyond memorized examples.
- **Gate D — Language validity:** a candidate demonstrates useful sequence/language modeling and generation on held-out data.
- **Gate E — Architecture validity:** the selected architecture is reproducibly competitive with relevant small CPU-capable baselines under declared resource budgets, or has a clearly evidenced capability/efficiency advantage on a meaningful workload.
- **Gate F — Scaling validity:** capability improves predictably with additional data, capacity or computation, without relying on hidden external models during evaluation.
- **Gate G — Integration readiness:** model inference contract is stable enough to consider an ASI adapter.

Numeric acceptance thresholds should be declared before each benchmark campaign, after pilot measurements establish a credible operating range. Do not retrofit thresholds after seeing results.

## 11. First deliverable

Produce the research map and protocol before committing to a model design. The first technical milestone is a suite of small, independently testable experiments for representation, associative retrieval, compositional binding, sequence/state dynamics and learning. The first outcome is an evidence-backed architecture shortlist—not a public model release.
