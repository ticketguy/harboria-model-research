# Debby — Continual Learning & Knowledge Preservation

**Workstream:** KHL continual-learning investigation  
**Status:** Research directive; hypotheses and experiments must be distinguished from established results  
**Relationship to existing work:** Extends the KHL capacity, saturation, interference, curriculum, low-tau and FFN investigations. It does not replace or rewrite them.

## Harboria-wide research objective

Investigate how neural architectures can continuously acquire new knowledge, representations and capabilities while preserving previously acquired knowledge and capabilities.

This objective applies across Harboria's architecture programme. Each architecture should investigate it using its own mechanisms; KHL is not assumed to be the universal solution.

## Immediate priority

Continue the existing Phase 7C validation programme as specified. Do not pause, replace or silently alter its experiments to pursue this agenda. Preserve frozen baselines, original data, manifests and reproducibility.

## KHL research questions

1. Does KHL retain previously learned knowledge after subsequent training stages?
2. Does new learning interfere with old information in associative memory, shared weights, or both?
3. Can KHL distinguish capacity saturation from catastrophic forgetting and ordinary optimisation instability?
4. Can new writes displace, overwrite or corrupt previously useful information?
5. Does curriculum design improve acquisition and retention independently of simply providing more training steps?
6. Can the architecture identify information that should be retained, updated, superseded or forgotten?
7. Can recurrent or recursive learning mechanisms improve cumulative acquisition without damaging existing capabilities?
8. Does the KHL-native feature-processing/FFN research improve the ability to use stored knowledge under interference, or introduce additional forgetting pathways?

## Sequential-learning evaluation

Design a staged learning protocol:

- **Stage A:** Train on an initial set of capabilities and establish per-capability baseline scores.
- **Stage B:** Introduce new material without resetting the model. Measure Stage B acquisition and re-test every Stage A capability.
- **Stage C and later:** Continue adding distinct stages and re-test all earlier capabilities after each stage.
- Include both related and unrelated stages, balanced and imbalanced curricula, and cases where later information legitimately supersedes earlier information.

Report at minimum:

- New-stage acquisition.
- Retention of each previous stage.
- Forgetting relative to the pre-update baseline.
- Backward transfer and forward transfer, where measurable.
- Interference and retrieval errors.
- Capacity saturation and memory occupancy.
- Generalization to held-out combinations and examples.
- Training cost, parameter changes and memory-state cost.

Do not collapse all failures into one “forgetting” score. Attribute failures, where possible, to shared-weight drift, memory overwrite/interference, capacity limits, distribution shift or optimisation instability.

## Controls and scientific discipline

- Include a replay/control condition where appropriate, and clearly report the replay data and compute budget.
- Compare sequential learning with a joint-training or offline upper-bound condition where feasible.
- Keep data exposure, stage order, optimizer schedule, tuning budget and evaluation episodes controlled.
- Use multiple seeds for confirmatory claims.
- Separate evidence for memory retention from evidence that the model can still use the retained information.
- Do not claim Phase 7B or Phase 7C alone establishes resistance to catastrophic forgetting. Those studies provide relevant capacity/interference evidence; sequential acquisition and retention require dedicated tests.
- Preserve the current KHL baselines and report failed approaches as well as successful ones.

## FFN and feature-processing connection

The existing KHL-native FFN research foundation is already documented in `14_khl_native_ffn_research_foundation.md`; the architectural gap analysis is in `13_khlv3_architectural_gap_analysis.md`. Build on those documents rather than starting a duplicate FFN workstream.

Specifically investigate whether the KHL feature-processing system contributes to:
- denoising crowded associative readouts;
- nonlinear cross-feature and cross-head interactions;
- stable gate formation and memory updates;
- preserving useful representations across sequential learning stages.

Keep candidate mechanisms and their tests distinct. Do not assume a proposed FFN replacement improves continual learning until measured.

## Deliverables

1. A concise literature/definition note distinguishing continual learning, catastrophic forgetting, interference, capacity saturation, knowledge displacement and recursive learning.
2. A sequential-learning benchmark specification with datasets, stage construction, controls, metrics and acceptance criteria.
3. A first KHL experiment plan that can run after or alongside Phase 7C without modifying its frozen baseline.
4. A results report that attributes observed degradation to tested mechanisms rather than speculation.
5. Recommended KHL architectural changes only where supported by evidence.

## Long-term question

Can KHL become a model that accumulates useful capabilities through successive learning stages while retaining the ability to use what it learned earlier?
