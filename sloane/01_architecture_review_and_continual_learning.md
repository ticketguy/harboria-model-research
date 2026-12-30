# Sloane — Full Architecture Review & Continual Learning

**Workstream:** Sloane architecture audit and continual-learning research  
**Status:** Research directive  
**Relationship to existing work:** Review and extend Sloane's existing architecture; do not replace it with KHL or assume that Sloane and KHL are the same design.

## Harboria-wide research objective

Investigate how neural architectures can continuously acquire new knowledge, representations and capabilities while preserving previously acquired knowledge and capabilities.

This is a shared research objective across Harboria. The mechanisms and solutions should remain architecture-specific.

## Part 1 — Review Sloane's existing work before proposing changes

The Sloane research already contains substantial work. Begin by reviewing the actual source, reports, experiments and commit history rather than treating it as an unreviewed proposal.

The review must cover, where present in the repository:

- Organ A and the recurrent working-memory mechanism, including OA-2 and Wave-KQ.
- Organ B and its associative-memory mechanism, including Sieve-indexed retrieval and write/supersession behaviour.
- Earlier v0.1 and v0.2 implementations and the progression to v0.3/v0.4.
- Givens-CRF and earlier FFN research, including FWHT-Wave, FWHT-Clifford, HC-CRF, MB-Clifford and Local-Givens investigations.
- Residual pathways, normalisation, gates, embeddings/tokenisation, output projection and other supporting infrastructure actually present in each implementation.
- The real-data language-model tests, long-context tests, scaling tests, quantisation tests and ablations.
- CPU performance, parameter/compute allocation and the dense FFN bottleneck identified in the scaling work.

For every major claim, record the exact implementation/report and whether the result is independently reproduced, a reported experiment, a theoretical argument or an open hypothesis.

Do not assume that conventional Transformer FFNs are superior. Equally, do not assume that Sloane's alternatives are superior merely because they are architecturally different.

## Part 2 — Continual-learning questions for Sloane

Investigate whether Sloane can acquire new knowledge through successive training stages while retaining earlier capabilities.

1. Does updating shared weights damage previously learned representations?
2. Does Organ A preserve useful information across long sequences and successive training stages?
3. Does Organ B protect earlier facts, or can new writes cause interference, overwrite or displacement?
4. Can the system distinguish a genuinely updated fact from an unrelated new fact?
5. Does Givens-CRF or another Sloane feature-processing mechanism help preserve and use earlier representations?
6. Can recursive or iterative learning use prior model knowledge as a foundation for later learning without compounding errors?
7. Which failure modes arise from memory capacity, weight drift, representation drift, optimisation instability or distribution shift?

## Part 3 — Sequential-learning evaluation

Specify a staged protocol:

- Stage A: establish initial capabilities and per-task baseline scores.
- Stage B: train on new material without resetting the model; measure new acquisition and re-test Stage A.
- Stage C and subsequent stages: continue learning and re-test all earlier capabilities after each stage.
- Include related and unrelated tasks, balanced and imbalanced stage sizes, and controlled examples of legitimate knowledge updates or supersession.

Measure acquisition, per-stage retention, forgetting, backward/forward transfer, interference, generalization, memory occupancy, parameter drift, training cost and inference cost.

Where possible, distinguish:
- information remaining in Organ B from the model's ability to retrieve and use it;
- recurrent state retention from learned parameter retention;
- memory interference from shared-weight catastrophic forgetting.

Include joint/offline training and replay controls where feasible. Match data exposure, compute budgets, tuning opportunity, stage order and evaluation episodes. Use multiple seeds for confirmatory claims.

## Part 4 — Sloane-specific architectural opportunities

Only after the existing architecture review, identify changes that may improve continual learning.

Investigate the roles of Organ A, Organ B, Givens-CRF and their interaction. Consider whether the feature-processing system can help resolve noisy memory readouts, preserve reusable features or support selective updates.

Do not create a separate generic FFN research track and do not duplicate Debbie's KHL-native FFN programme. Sloane's FFN work is its own research line. Do not replace Givens-CRF or other established components without controlled evidence.

## Scientific boundaries

- Do not conflate Sloane's Organ B with the complete ASI Memory Fabric.
- Do not conflate Sloane v0.4b with KHL-v3.
- Do not generalise tiny synthetic retrieval results into natural-language or continual-learning claims.
- Do not treat bounded recurrent state as proof that all model memory or compute is constant.
- Keep the existing baselines and report unsuccessful results.
- Separate direct experimental evidence from proposed mechanisms.

## Deliverables

1. Full source-grounded Sloane architecture review.
2. FFN and feature-processing assessment based on the existing Sloane experiments.
3. Continual-learning failure-mode and evidence map.
4. Sequential-learning benchmark design.
5. Sloane-specific experiment roadmap and measurable acceptance criteria.

## Long-term question

Can Sloane accumulate useful capabilities across successive learning stages while preserving its ability to use previously acquired knowledge?
