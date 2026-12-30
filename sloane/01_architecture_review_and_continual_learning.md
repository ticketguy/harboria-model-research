# Sloane — Full-Stack Architecture Research & Continual Learning

**Status:** Active research directive  
**Scope:** Sloane's independent architecture line  
**Priority:** High  
**Important:** This is not a request to abandon Sloane's existing work or replace it with KHL. Build on Sloane's own results.

## Harboria-wide objective

Harboria is developing architectures that can replace the conventional Transformer stack as a complete system, not merely remove attention while retaining most of the conventional block.

Sloane must independently investigate the full set of addressable architectural functions and determine which should be replaced, redesigned, retained, or integrated differently. Do not assume that the solution must be developed one component at a time: many components interact, so investigate coherent groups and complete block designs together.

The long-term question is whether Sloane can become a genuinely non-Transformer foundation-model architecture rather than a hybrid that depends on conventional Transformer infrastructure.

## 1. Begin with a complete audit of Sloane

Review source code, reports, experiments, ablations and commit history. Explicitly account for achievements already made. Do not restart or duplicate work.

At minimum examine:

- Organ A, OA-2, Wave-KQ, recurrent matrix-state updates and their actual mathematical implementation.
- Organ B, associative memory, write/read mechanisms and interactions with Organ A.
- v0.2 and v0.4b differences and the evidence supporting each design choice.
- Givens-CRF, Local-Givens transformations, SieveD sparse atoms and all earlier FFN investigations.
- Embeddings, positional representation, residual pathways, normalization, output projection, vocabulary prediction and training objective.
- Optimizer, gradient flow, initialization, scheduling, numerical stability and hardware execution.
- Existing language-model, memory, long-context, throughput and parameter/state-accounting experiments.

Produce a source-grounded component map. For every component state: current implementation, purpose, evidence, limitations, dependencies and replacement status. Clearly separate verified implementation facts from hypotheses.

## 2. Investigate the complete architecture as an interacting system

Do not treat the Transformer components as isolated boxes. Investigate interactions among:

- Input representation, embeddings and positional/temporal information.
- Recurrent sequence processing, associative memory and information routing.
- Feature transformation, nonlinear computation, gating and feature mixing.
- Residual flow, normalization, depth and optimization.
- Output representation, decoding and vocabulary projection.
- Training objectives, optimizer dynamics and deployment/inference execution.

Identify which combinations create bottlenecks or unnecessary duplication. Ask whether Sloane's memory mechanisms, feature transformations and information pathways can be redesigned together into a more coherent computational block.

## 3. FFN and feature-processing research

Do not treat SwiGLU, GELU or the conventional FFN as mandatory components. They are baselines to investigate, not architectural requirements.

Sloane already has substantial Givens-CRF research. Preserve and assess it rigorously; do not discard it merely to explore a new idea. Investigate whether it should be extended, integrated differently, or replaced by a better Sloane-native mechanism.

Research the functions conventionally provided by an FFN: nonlinear feature transformation, feature expansion/compression, cross-channel interaction, conditional computation and representational capacity. Explore alternatives where justified, including structured algebraic transformations, sparse computation, state-conditioned computation, multiplicative/gated interactions and other first-principles designs.

Evaluate these mechanisms inside complete language-model blocks, not only as isolated microbenchmarks.

## 4. Full-stack replacement map

For every addressable part of the conventional Transformer system, classify Sloane's position:

1. Already replaced with working implementation and evidence.
2. Partially replaced or implemented as a hybrid.
3. Research candidate with mathematical or prototype evidence.
4. Not yet seriously investigated.
5. Deliberately retained, with an explicit reason and evidence.

Cover at least:

- Token/input representation and embeddings.
- Positional and temporal representation.
- Attention and sequence mixing.
- KV-cache / historical-context storage.
- FFN and nonlinear feature computation.
- Residual pathways and normalization.
- Cross-layer communication and routing.
- Output projection and vocabulary prediction.
- Training objective and optimization system.
- Inference execution, state management and hardware mapping.

Do not claim a component is replaced merely because a different name is used. Define the function, implementation and test that establish replacement.

## 5. Continual and recursive learning

Investigate whether Sloane can learn successive stages of knowledge while preserving previously acquired capabilities.

Design sequential learning experiments that establish a baseline, introduce new material, measure acquisition, and re-test all earlier capabilities after every stage. Measure retention, forgetting, interference, displacement, generalization and learning efficiency.

Distinguish:
- Knowledge retained in recurrent or associative state.
- Capabilities encoded in shared parameters.
- Knowledge that can be retrieved but no longer used correctly.
- Intentional updates or supersession versus destructive forgetting.

Explore recursive or iterative learning mechanisms where they offer a testable benefit. Do not equate recursive learning with continual learning.

## 6. Experimental standards

- Preserve existing baselines and reproducibility.
- Do not alter frozen recipes or sealed tests without explicit authorization.
- Compare against tuned Transformer baselines with equal tuning opportunity.
- Use matched data, evaluation targets, seeds and compute/time budgets where applicable.
- Report parameter count, persistent state, peak runtime memory where measurable, throughput, latency and training cost separately.
- Use ablations to identify which interacting components cause gains or regressions.
- Do not infer full-stack superiority from a single component or synthetic task.

## 7. Deliverables

1. Source-grounded Sloane full-stack component map.
2. Retrospective review of existing Organ A, Organ B and Givens-CRF achievements.
3. Full-stack architectural gap and interaction analysis.
4. FFN/feature-processing assessment and next research directions.
5. Candidate coherent block architectures, with mathematical rationale.
6. Continual-learning experimental plan.
7. Prioritized roadmap identifying what is already solved, partially solved and still open.

**Primary outcome:** Establish a credible path from Sloane's existing architecture to a complete, independently designed foundation-model stack. Do not leave it dependent on conventional Transformer components by default, and do not remove components merely for novelty.
