# 02 — Experimental Research Protocol

**Programme:** Harboria Labs Foundational Model Research  
**Version:** 0.1 · **Date:** 24 December 2026  
**Purpose:** Make model-assisted research independent, reproducible and falsifiable.

## 1. Operating model

The project uses three model-assisted research paths, with the local developer environment kept distinct from the API models.

| Participant / tool | Actual role | What it is not |
|---|---|---|
| ChatGPT | Research synthesis, architecture framing, derivation review, experiment design and critique | Not an authority whose conclusions need no verification |
| Gemini Neon | Google cloud model used for independent hypotheses, literature analysis, mathematical critique and code review | Not part of the new model's inference path |
| DeepSeek via API router | DeepSeek model accessed through the user's API router from Claude Code | Not assumed to be downloaded or hosted on the user's PC |
| Claude Code | Local development workspace/client used to inspect files, edit code, run commands and route requests | Not the DeepSeek model and not necessarily the API provider |
| Harboria Labs / research owner | Owns the research agenda, decides which evidence is sufficient, accepts architecture decisions | Not replaced by model consensus |

The exact DeepSeek model identifier, router/provider, endpoint, date and configuration must be logged per session. Do not infer that the router is OpenRouter or any other specific provider unless the user confirms it.

## 2. Independent-proposal protocol

For important design questions, use the following sequence:

1. **Write the question first.** State the problem, constraints, known facts and what would count as a useful answer.
2. **Collect independent proposals.** Ask Gemini Neon and DeepSeek separately before showing either model the other's proposal. Ask ChatGPT to produce its own analysis separately where useful.
3. **Require explicit assumptions.** Each proposal must list its core mechanism, mathematical assumptions, computational complexity, data requirements, failure modes and falsification experiment.
4. **Cross-examine.** Give each proposal to the other reviewers and ask for specific counterexamples, not generic praise or rankings.
5. **Verify externally.** Check paper titles, authors, dates, equations, repository status and benchmark definitions against primary sources.
6. **Prototype.** Convert a promising claim into a minimum experiment with expected outputs and failure conditions.
7. **Record the result.** Log code commit, configuration, seed, data, hardware, measurements and interpretation.
8. **Decide.** Promote, revise, defer or reject the hypothesis. Preserve minority views and unresolved questions.

Model agreement is not evidence. Three assistants repeating the same unsupported claim still counts as an unsupported claim.

## 3. Prompt packet for research collaborators

Use a consistent prompt skeleton:

```text
Research question:
[One precise question]

Project constraints:
- General-purpose foundation model ambition.
- CPU-first primary experiments.
- Learning approach is open.
- Do not assume Transformer architecture.
- Keep model architecture separate from ASI inference infrastructure.
- Do not assume DeepSeek is locally hosted; it is accessed through an API router in Claude Code.

Please provide:
1. A precise proposal and mathematical formulation.
2. The closest prior work, with primary-source links and dates.
3. What is genuinely new versus established.
4. A minimum falsifiable experiment.
5. Expected complexity and CPU/memory implications.
6. Failure modes and counterexamples.
7. What result would make you reject your own proposal.
8. Which claims need independent verification.

Do not invent citations, benchmark results or performance estimates.
```

For independent generation, do not include the other models' answers in the first round. For critique, include the complete competing proposal and ask for technical objections.

## 4. Evidence classes

Label claims in notes and documents:

- **E0 — Speculation:** plausible idea with no derivation or evidence yet.
- **E1 — Mathematical argument:** derivation or proof under stated assumptions; may still not work in an implementation.
- **E2 — Mechanism demonstration:** works on a small controlled synthetic problem.
- **E3 — Reproduced result:** reproduced from a published method or reference implementation with recorded settings.
- **E4 — Independent experimental result:** new result reproduced by another implementation, reviewer or run with a fixed protocol.
- **E5 — Broad capability evidence:** repeated success across multiple held-out task families and controlled comparisons.

Do not describe E0/E1 proposals as demonstrated capabilities. Benchmark results should carry the exact dataset/version, split and protocol.

## 5. Source verification rules

- Prefer original papers, official documentation, author-maintained repositories and official benchmark policies.
- Verify publication date separately from the date an underlying event or experiment occurred.
- Distinguish peer-reviewed proceedings, preprints, workshop papers, technical reports, blog posts and repository claims.
- Record the exact version consulted and any revision date.
- Do not turn an author's reported best case into a general claim.
- Preserve baselines and denominators. For example, “1,800× fewer parameters” and “about 680× smaller” from different descriptions of a paper must not be merged into one metric.
- A code repository's existence does not prove its claimed performance; reproduce the benchmark where feasible.
- If a claim cannot be verified, label it unverified and do not use it as a design requirement.

## 6. Experiment controls

Every experiment must record:

### Model and method

- Architecture name and version/commit.
- Parameter count and parameter types.
- Learning algorithm and hyperparameters.
- Initialization and random seed(s).
- Data representation and preprocessing.
- Training examples/tokens/epochs or update count.
- Inference/decoding configuration.

### Hardware and execution

- CPU model and instruction-set support.
- Physical/logical core counts and thread count.
- RAM capacity and peak resident memory.
- Operating system, compiler and compiler flags.
- Runtime/library versions.
- Storage and cache assumptions where relevant.
- GPU usage (must be declared; primary runs are CPU-only unless explicitly labeled otherwise).
- Wall-clock training and inference time; throughput and latency; energy/power if reliable measurement is available.

### Evaluation integrity

- Dataset name, version, license and exact split.
- Training/test contamination safeguards.
- Held-out entities, compositions, domains or time periods as applicable.
- Number of examples and repeated runs.
- Scoring code and grader version.
- Baseline configuration.
- Raw outputs, error analysis and exclusions.

## 7. Evaluation suite

The programme should build an internal suite with distinct task families. No single public benchmark is sufficient.

| Capability | Initial evaluation | What it detects |
|---|---|---|
| Associative retrieval | Exact and noisy cue retrieval over growing memory sets | Capacity, interference, false recall, robustness |
| Binding / role fidelity | Entity-role-relation tasks with reversed roles and unseen entities | Whether representation preserves who did what to whom |
| Compositional generalization | Train on primitives and partial combinations; test unseen combinations | Learning structure versus memorizing examples |
| Multi-step reasoning | Synthetic relational chains and rule induction with held-out rules/combinations | Chaining, variable binding, systematicity |
| Sequence modeling | Next-unit prediction and long-distance dependency tasks | Temporal representation and sequence competence |
| Language modeling | Held-out text corpora, perplexity or task-appropriate predictive metrics | Distribution learning; not sufficient alone for general intelligence |
| Language generation | Blind human/automated evaluation with factuality and task constraints | Coherence, control, novelty and faithfulness |
| Knowledge update | Add, correct and retract facts; test dependent conclusions | Update locality, provenance and catastrophic interference |
| Uncertainty / calibration | Ambiguous, incomplete and conflicting evidence | Whether the model distinguishes unknown from false |
| Robustness | Noise, paraphrases, distractors, rare concepts and adversarial cases | Brittle shortcuts and overfitting |
| CPU efficiency | Fixed workload matrix under declared budgets | Latency, throughput, memory and scaling behavior |
| Data efficiency | Capability versus examples/tokens/updates | Sample efficiency and learning cost |

Use external benchmarks when their protocol matches the research question. ARC-style tasks are useful for abstraction and rule induction, but benchmark exposure and public/private split discipline matter. Do not repeatedly tune on a supposedly hidden test set.

## 8. Baseline policy

Use at least the baseline relevant to the claim:

- A small Transformer for ordinary language-modeling capability.
- A small state-space or recurrent model for non-attention sequence modeling.
- A CPU-optimized low-bit model for native execution comparisons.
- A modern associative-memory or Hopfield implementation for retrieval comparisons.
- An HDC/VSA implementation for binding and compositional operation comparisons.
- The hand-authored sparse memory / rule engine as a symbolic baseline.

For fair comparisons, match or report parameter count, training data, training compute, CPU hardware, number of threads, context length, memory cap and decoding strategy. When exact parity is impossible, state the mismatch. Cloud models such as Gemini Neon or API-routed DeepSeek can help with research and can be recorded as external reference points, but they are not fair CPU-local baselines.

## 9. Avoid leakage and hidden dependencies

- Do not ask Gemini or DeepSeek to solve private evaluation items that will later be used to claim independent model generalization.
- If a cloud model helps generate training examples, mark those examples as teacher-generated and keep them out of the private holdout.
- Declare tools, code execution, retrieval and external APIs during every evaluation.
- The final model must not silently call Gemini, DeepSeek or another model to generate answers.
- Keep API keys and credentials out of logs and repository commits.
- Review provider data-retention and training terms before submitting proprietary research or sensitive data.

## 10. Promotion and rejection gates

A candidate moves forward only when:

- Its core mechanism is specified precisely enough to implement independently.
- It passes unit/property tests for its claimed operation.
- It demonstrates a benefit on the workload it was designed for.
- Its limitations and failure cases are recorded.
- Its result survives an independent reproduction or a predeclared repeat protocol.

Reject or redesign candidates that only succeed through hand-coded answer tables, leak test data, depend on unlogged external models, fail role-binding tests, or show speedups only on a microbenchmark that is unrepresentative of the intended workload.

## 11. Research log requirements

Maintain three append-only logs:

- `logs/literature.md` — source, claim, method, limitation, relevance and verification status.
- `logs/experiments.md` — experiment ID, commit, configuration, results and links to raw data.
- `logs/decisions.md` — decision, alternatives, evidence, dissent, owner and revisit condition.

Use the templates in `templates/` for each new experiment and architecture decision.
