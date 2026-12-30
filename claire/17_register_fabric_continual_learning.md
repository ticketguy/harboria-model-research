# Claire — Register-Fabric Continual Learning & Knowledge Preservation

**Workstream:** Register-Fabric / RF-LM continual-learning research  
**Status:** Research directive  
**Relationship to existing work:** Extends Claire's mathematical, Memory Fabric, epistemic-fabric and RF-LM research. It does not assume RF-LM is KHL or Sloane.

## Harboria-wide research objective

Investigate how neural architectures can continuously acquire new knowledge, representations and capabilities while preserving previously acquired knowledge and capabilities.

This is a shared Harboria research objective. Claire should investigate it through the Register-Fabric and RF-LM line, using its own mathematical and architectural foundations.

## Starting point: review existing Claire work

Build directly on the existing research, especially:

- `09_memory_fabric_as_neural_substrate.md`
- `13_experiments_round3_epistemic_fabric.md`
- `14_register_fabric_lm.md`
- `15_rf_lm_scaling.md`
- `16_rf_lm_v3_ablation.md`
- The mathematical hypotheses, failure-mode inventory and experimental protocols.

Review the actual implementation and results before proposing new mechanisms. Preserve the distinction between the epistemic Memory Fabric semantics layer (versioning, provenance, supersession, conflicts and retraction) and the RF-LM's trainable register-file language-model mechanism. Establish precisely which properties are implemented in the LM and which exist only in the surrounding semantics/probe work.

## Research questions

1. Can the RF-LM acquire new task or language capabilities over successive training stages without losing earlier capabilities?
2. Does explicit register storage protect previously learned facts, or can later writes overwrite or interfere with them?
3. How do soft-overwrite/supersession writes behave when new information contradicts, refines or is unrelated to earlier information?
4. Can provenance, versioning and conflict preservation be represented or used by the trainable model, rather than only by an external semantics layer?
5. Does the working register retain useful context across learning stages, and how is this distinct from persistent learned knowledge?
6. Does shared-weight drift cause forgetting even when register memory remains intact?
7. Can recursive or iterative learning build on earlier knowledge without reinforcing errors or collapsing distinct versions of a fact?
8. What are the capacity, retrieval, compute and scaling limits under sequential learning?

## Sequential-learning experiment design

Design a staged protocol suitable for the RF-LM:

- Stage A: train on an initial set of facts, patterns or capabilities and establish per-capability baselines.
- Stage B: introduce new information without resetting the model. Include unrelated additions, refinements and explicit contradictions.
- After Stage B, measure new acquisition and re-test every Stage A capability.
- Continue through Stages C and later, measuring all earlier capabilities after each update.
- Include controlled queries for current, previous/as-of, superseded and conflicting information where the architecture supports those semantics.

Measure:
- acquisition of new information;
- retention and correct retrieval of previous information;
- overwrite/supersession correctness;
- conflict preservation and provenance fidelity;
- forgetting and interference by stage;
- generalization to unseen combinations;
- register occupancy and saturation;
- parameter drift and training/inference cost.

## Critical distinctions

Do not treat successful fact storage as proof of preserved model capability. A fact can remain in a register while the model loses the ability to interpret or use it.

Distinguish:
- catastrophic forgetting caused by shared-weight updates;
- register overwrite or displacement;
- retrieval interference;
- capacity saturation;
- distribution shift and optimisation instability.

Likewise, do not assume the external epistemic semantics layer automatically transfers its guarantees into the trainable RF-LM. Test that boundary explicitly.

## Controls and scientific discipline

- Include a joint/offline training reference and replay control where feasible.
- Match data exposure, training budget, stage order, tuning budget and evaluation episodes.
- Use multiple seeds for confirmatory claims.
- Preserve existing RF-LM baselines and raw results.
- Clearly label hypotheses, exploratory screens and confirmed results.
- Compare with appropriate recurrent and Transformer baselines only under controlled protocols.
- Do not merge RF-LM with KHL or Sloane without an explicit, separately tested integration proposal.

## Deliverables

1. Source-grounded map of continual-learning mechanisms already present in RF-LM and the epistemic-fabric work.
2. Sequential-learning benchmark specification.
3. Mathematical hypotheses for register retention, overwrite, supersession and interference.
4. Minimal controlled experiments with metrics and acceptance criteria.
5. A report separating demonstrated behaviour from proposed mechanisms and unresolved questions.

## Long-term question

Can Register-Fabric models accumulate new knowledge while preserving earlier knowledge, its provenance and its temporal/version semantics—and continue to use that knowledge reliably?
