# Claire — Full-Stack Register-Fabric / RF-LM Architecture Research

**Status:** Active research directive  
**Scope:** Claire's independent Register-Fabric and RF-LM architecture line  
**Priority:** High  
**Important:** Build on Claire's own research. Do not merge the design with KHL or Sloane.

## Harboria-wide objective

Harboria is developing architectures that can replace the conventional Transformer stack as a complete system. Removing attention while retaining most conventional infrastructure is useful progress, but it is not the final objective.

Claire must investigate the full set of addressable architectural functions and determine which should be replaced, redesigned, retained or integrated differently. Components interact; do not force the work into a strictly one-component-at-a-time sequence. Explore coherent groups and complete block designs where appropriate.

## 1. Audit existing Register-Fabric and RF-LM work

Start from the actual source, experiment reports and results. Review at least:

- Existing Memory Fabric / Register-Fabric mathematical foundations.
- Epistemic Fabric experiments and their semantics.
- RF-LM initial implementation.
- RF-LM 1M and 10M scaling experiments.
- v3 ablations, read operators and register saturation.
- Write mechanisms, register allocation, retrieval, working-register updates and output computation.
- Embeddings, positional/temporal representation, normalization, residual or recurrent pathways, output projection and training infrastructure.

Keep the distinction clear between epistemic Memory Fabric concepts and the trainable register mechanisms actually implemented in RF-LM. Do not treat a semantic design proposal as demonstrated LM behaviour.

Produce a source-grounded component map with current implementation, purpose, evidence, limitations, dependencies and replacement status.

## 2. Investigate the complete architecture as an interacting system

Explore how Register-Fabric can provide a coherent alternative to conventional Transformer computation.

Study interactions among:

- Input representation, embeddings and temporal/positional information.
- Register allocation, writes, reads, routing and working state.
- Feature transformation, nonlinear computation and feature mixing.
- Residual/recurrent information flow, normalization and depth.
- Output representation, decoding and vocabulary prediction.
- Training objective, optimizer dynamics, numerical stability and hardware execution.

Identify whether current register operations, feature computation and information pathways are sufficient together. Investigate architectural changes that improve the entire computational block rather than optimizing one isolated operator.

## 3. FFN and feature computation

Do not assume SwiGLU, GELU or conventional dense FFNs are mandatory. Treat them as comparison baselines.

Investigate what feature computation RF-LM needs: nonlinear transformations, channel interactions, conditional computation, feature expansion/compression and useful representational capacity.

Explore Register-Fabric-native alternatives, including register-conditioned transformations, sparse or competitive computation, structured nonlinear operators, multiplicative interactions and other mechanisms supported by mathematical reasoning.

Test candidates in complete RF-LM blocks. An operator microbenchmark alone is not evidence of language-model improvement.

## 4. Full-stack replacement map

Classify every addressable component:

1. Replaced with working implementation and evidence.
2. Partially replaced / hybrid.
3. Candidate with prototype or mathematical evidence.
4. Not yet seriously investigated.
5. Deliberately retained with explicit justification.

Cover:

- Token/input representation and embeddings.
- Positional and temporal representation.
- Attention and sequence mixing.
- KV cache / historical-context storage.
- FFN and nonlinear feature computation.
- Residual pathways and normalization.
- Cross-layer communication and routing.
- Output projection and vocabulary prediction.
- Training objective and optimization system.
- Inference execution, state management and hardware mapping.

Define the function, implementation and evaluation required to claim replacement. Do not equate the absence of attention with a complete Transformer replacement.

## 5. Continual, recursive and epistemic learning

Investigate whether RF-LM can acquire new capabilities across successive learning stages while preserving previous ones.

Design experiments that establish baseline capabilities, introduce new material, measure acquisition and re-test every earlier capability after each stage.

Measure retention, forgetting, interference, knowledge displacement, generalization and efficiency. Distinguish:
- Register contents retained versus capabilities encoded in parameters.
- Information that remains stored versus information that can be retrieved and used.
- Intentional supersession/version updates versus destructive forgetting.
- Continual learning versus recursive or iterative refinement.

Investigate whether Register-Fabric's provenance, versioning, conflict and supersession ideas can contribute to trainable continual learning. Do not assume that semantic memory rules automatically prevent neural catastrophic forgetting; test the connection.

## 6. Experimental standards

- Preserve existing RF-LM baselines and reproducibility.
- Compare with tuned Transformer baselines under equivalent tuning opportunity.
- Match data, evaluation targets, seeds and compute/time budgets where applicable.
- Report parameters, persistent state, peak runtime memory, throughput, latency and training cost separately.
- Run component and interaction ablations.
- Distinguish synthetic-memory performance from real language-model performance.
- Do not claim full-stack superiority from isolated results.

## 7. Deliverables

1. Source-grounded Register-Fabric / RF-LM full-stack component map.
2. Review of existing architecture and experimental achievements.
3. Full-stack architectural gap and interaction analysis.
4. FFN and feature-computation research plan.
5. Candidate coherent block designs with mathematical rationale.
6. Continual-learning and knowledge-preservation benchmark plan.
7. Prioritized roadmap identifying solved, partial and open components.

**Primary outcome:** Establish a credible path from RF-LM to a complete, independently designed foundation-model stack. Do not retain conventional Transformer components by default, and do not discard working components without evidence.
