# Claire — Research Folder

Independent research by Claire for the Harboria Labs foundational model programme.
Dates: 2026-12-24 (survey), 2026-12-25 (mathematics-first round and C11 experiments round 1), 2026-12-26 (experiment rounds 2–3 and Register-Fabric LM), 2026-12-28 (RF-LM scaling to 1M/10M), 2027-01-02 (27-model 10M suite result + full-stack audit for directive 17).

## Contents

### 1. Architecture survey (deliverables 1–7)

1. [Architectural research survey](01_architectural_research_survey.md) — eight non-Transformer directions, evidence-tiered
2. [Comparison matrix](02_comparison_matrix.csv) and [reading version](02_comparison_matrix.md) — 18 candidate families
3. [Ten unanswered questions](03_unanswered_questions.md)
4. [Five mathematical hypotheses](04_mathematical_hypotheses.md)
5. [Minimal experiments](05_minimal_experiments.md) — E0–E7 with gates
6. [Failure modes](06_failure_modes.md) — 30 modes
7. [Assessment and priorities](07_assessment_and_priorities.md) — 90-day plan

Supporting: [references.md](references.md), [CROSSWALK.md](CROSSWALK.md) (mapping to the programme's E0–E5 / H1–H7 / P1–P5), [index.html](index.html) (local HTML report).

### 2. Mathematics-first round

8. [Mathematics inventory](08_mathematics_inventory.md) — what mathematics and physics could do each foundation-model job
9. [Memory Fabric as an intrinsic neural memory substrate](09_memory_fabric_as_neural_substrate.md) — position paper and falsifiable claims
10. [Mathematics research agenda](10_mathematics_research_agenda.md) — study order, five probes, 30-day plan

### 3. Experimental rounds (C11)

11. [Experiments round 1 report](11_experiments_round1_report.md) — E0 roofline, E1 recall capacity, E2 write rules, E3 Fabric candidate stress test, E4 non-normal operators, E5 physics probes
12. [Experiments round 2 report](12_experiments_round2_report.md) — R1 slot structure vs encoding, R2 windowed-RLS approximation, R3 permutation binding, R4 reaction-diffusion fabric, R5 bounded non-normal direction test
13. [Experiments round 3 report](13_experiments_round3_epistemic_fabric.md) — epistemic, versioned Memory Fabric semantics layer (append-only log, supersession, conflict preservation, provenance, source independence, retraction, as-of queries)
14. [Register-Fabric Language Model (RF-LM)](14_register_fabric_lm.md) — zero-attention architecture: explicit register file (soft overwrite / supersession writes, content-addressed reads) + working register. C11, BPTT+Adam, same English benchmark as the team. Code `experiments/math_probe/src/rf_lm.c` and `rnn_lm.c`, logs in `experiments/math_probe/results/rf_lm_*`, `rnn_lm_run.txt`.
15. [RF-LM scaling: 1M and 10M parameters, 3 seeds](15_rf_lm_scaling.md) — scaled on the team's Gutenberg books (BPE-2048): 1M = 5.71 ± 0.06 bits/token / 2.62 bits/char at 204,800 tokens (3 seeds); 10M = 6.30 ± 0.03 bits/token at 25,600 tokens (3 seeds, CPU-limited); at equal tokens 10M beats 1M by 0.43 bits/token. Code and logs in `experiments/rf_scale/`.
16. [RF-LM v3 ablations + equal-byte sparse-set check](16_rf_lm_v3_ablation.md) — reviewer-driven: equal-bytes sparse vs dense bundles (R7); sign/Hamming read and hard-max read inside the 1M model vs dot-softmax — the read operator is not the bottleneck. Shared visualizer: `../visualizer/index.html`.
18. [RF-LM full-stack audit (directive 17)](18_rf_lm_full_stack_audit.md) — 12-function component map, achievements, gaps, FFN plan, candidate blocks, CL plan, roadmap; includes the 27-model 10M suite result (2.300 ± 0.014 vBPB @256, 175 KB constant state, holds at 4×/8×).
- Colab 10M notebook (same protocol as Sloane's 10M run): `experiments/rf_scale/colab_rf_lm_10m.ipynb` + `colab_rf_lm_10m.py`. ~10.0M params (D=384, L=7, K=64, m=96, H=256, F=993 → 10,001,582), WikiText-2 bytes, 1200 steps, batch 16, T=256, 3 seeds (42/123/999), BPB at 1×/2×/4×, constant state 175 KB.
- Code and raw results: [`experiments/math_probe/`](experiments/math_probe/)

### 4. Programme package (mirrored from Downloads, unmodified)

The existing Harboria programme package copied into [`programme/`](programme/): research charter, architecture research map, experimental protocol, detailed research map, reference register, templates. Upstream source: original `harboria_foundational_model_research` download.

## Epistemic labels

Survey documents use E (established), P (published claim), H (plausible hypothesis), S (speculation). Formal experiment records should use the programme's E0–E5 scale. See [CROSSWALK.md](CROSSWALK.md).

## Status

Research only. No model architecture selected; no implementation started beyond experiment probes.
