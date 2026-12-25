# Comparison Matrix — Reading Version

**Deliverable 2 of 7.** The machine-readable version with mechanism, learning rule, memory growth, evidence, and blockers is [02_comparison_matrix.csv](02_comparison_matrix.csv).

**Scoring key.** CPU decode/train: **High** = structurally favourable; **Medium** = workable with careful kernels; **Low** = likely bottleneck. Evidence: strength of primary empirical or theoretical support for the direction's central claims. GI potential: plausible contribution to a general-purpose foundation system, alone or as a module. Priority (1–5): recommended research priority for Harboria Labs, **as analyst judgement**, not measured performance. All scores assume a single-machine, CPU-first setting.

| # | Direction | CPU decode | CPU train | Evidence | GI potential | Priority | One-line verdict |
|---:|---|:---:|:---:|:---:|:---:|:---:|---|
| 1 | Transformer++ (baseline) | Med | Med | High | Very high | 5 | Incumbent; every candidate must beat it at matched quality, bytes and wall-clock |
| 2 | Sparse MoE | Med | Med | High | Very high | 5 | Surest way to decouple capacity from active compute; watch CPU routing overhead |
| 3 | Product-key memory layers | Med | Med | Med | High | 4 | Promising capacity-per-FLOP layer; needs CPU cache measurements |
| 4 | Linear attention / RetNet / RWKV | High | Med-High | Med-High | High | 4 | Cheap decode; recall/interference is the limiting factor |
| 5 | Delta-rule fast weights | High | Med-High | Med | High | 5 | Best bridge from associative-memory theory to CPU recurrence |
| 6 | SSM (S4 / Mamba / Mamba-2) | High | Med | Med-High | High | 5 | Excellent long-context decode; copy/recall gap requires hybridisation |
| 7 | Attention + SSM/linear hybrid | High-Med | Med | Med-High | Very high | 5 | Most credible non-Transformer-dominant backbone family |
| 8 | Modern Hopfield memory layer | Med-High | High | Med | High | 4 | Strong theory; test as an inner layer, not a whole model |
| 9 | kNN-LM / RETRO retrieval | Low token / High chunk | n/a | Med-High | High | 4 | Strong knowledge/adaptation module; cannot compose alone |
| 10 | Dense HDC / VSA | Med-Low | High | Low-Med | Medium | 2 | Binding algebra worth probing; no credible LM path |
| 11 | Sparse VSA + resonators | Med | Med | Low | Medium | 2 | Test capacity and depth with strict controls |
| 12 | Attractor / reservoir | Med | Low | Med | Medium | 2 | Useful equal-FLOP reasoning probe; weak backbone |
| 13 | NTM / DNC | Low | Low | Low-Med | Medium | 1 | Historically important; training/scaling problems unsolved |
| 14 | Predictive coding / equilibrium prop. | Low unless small module | Low | Low-Med | Medium | 3 | One rigorous scaling probe; not the default |
| 15 | Local losses / DFA / forward-forward | High (FF needs passes) | Med | Low-Med | Low-Med | 2 | Auxiliary objectives only unless scaling gap closes |
| 16 | Tsetlin machine / propositional rules | High | High | Med (small tasks) | Low-Med | 1 | Interpretable learner, not general intelligence |
| 17 | Neural-symbolic hybrid | Low (search) | High | Med (narrow) | Medium | 2 | Strong where a verifier exists; not a generative backbone |
| 18 | Pure n-gram / hashed lookup | High | High | High (baseline) | Low | 1 | Essential cheap baseline; not a foundation architecture |

## What the matrix shows

1. **The top-right quadrant (high CPU fit, high evidence, high potential) is occupied by hybrids and sparse memory layers**, not by any pure exotic paradigm.
2. **The pure alternatives each have one structural liability:** linear attention/SSM (exact recall), HDC (capacity and language learning), attractors/reservoirs (scale and cost), lookup (composition), local learning (credit assignment), NTM/DNC (trainability). These liabilities are architectural, not tuning issues.
3. **The CPU constraint reshapes priorities:** SSM/linear recurrence and low-bit/structured sparsity move up; ODEs, iterative energy minimisation, and disk-backed retrieval move down.
4. **The baseline is not optional.** A programme that cannot beat a tuned Transformer++ and a tuned MoE baseline at matched bytes and wall-clock has not demonstrated a better architecture.

*All entries are judgements based on the evidence reviewed in [01_architectural_research_survey.md](01_architectural_research_survey.md). They should be revised after the experiments in [05_minimal_experiments.md](05_minimal_experiments.md).*
