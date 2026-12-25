# Crosswalk — Independent Survey and the Harboria Programme Package

The downloaded programme package has been copied into [`programme/`](programme/). The survey deliverables in this workspace are an independent pass intended to feed into it, not to replace it. This file records how the two fit together and where their labels differ.

## 1. File placement

| Location | Contents |
|---|---|
| `programme/` | Unmodified copy of the existing `harboria_foundational_model_research` package: charter, architecture research, experimental protocol, detailed research map, reference register, templates. |
| Root `01…07` + `references.md` + `index.html` | This independent survey's seven deliverables, bibliography, and published HTML report. |

Nothing in `programme/` was edited. Where this survey disagrees with or extends the package, the difference is recorded below and in [07_assessment_and_priorities.md](07_assessment_and_priorities.md).

## 2. Evidence-label crosswalk

The programme protocol (`programme/02_EXPERIMENTAL_PROTOCOL.md`) defines evidence classes **E0–E5**. The survey uses a simpler four-way key for readability.

| Survey key | Meaning | Nearest programme class |
|---|---|---|
| **E** established | Theorem, replicated result, or basic engineering fact | E3–E5 depending on replication; mathematical arguments are E1 |
| **P** published claim | Result reported in a primary paper or technical report; not necessarily replicated | E3 if reproduced; otherwise an unverified/author-reported claim |
| **H** plausible hypothesis | Inference from existing evidence, not yet directly tested | E0–E1 |
| **S** author speculation | Programme-level judgement about priorities or combinations | E0 |

**For formal experiment records, use the programme's E0–E5 scale.** The survey's E/P/H/S tags are a reading aid, not a substitute.

## 3. Hypothesis crosswalk

The programme document `01_ARCHITECTURE_RESEARCH.md` already defines H1–H7. The survey defines a *different* set of five hypotheses (Deliverable 4). To avoid ambiguity, refer to the survey set as **S-H1…S-H5** in programme logs.

| Programme hypothesis | Survey treatment |
|---|---|
| **H1** Sparse associative memory retrieval cheaper than dense for selected workloads | Covered by S-H1 (state–recall complementarity), S-H2 (delta-rule interference), E1/E2; survey adds the recall-wall argument and correlated-key write-rule test. |
| **H2** Vector-symbolic codes bind roles robustly | Covered by S-H4 (sparse-VSA capacity), E5, and the VSA section; survey is more pessimistic about language-scale use. |
| **H3** Iterative state dynamics for multi-step computation without attention | Covered by E6 and the attractor section; survey requires equal-FLOP comparison against extra depth and extra tokens. |
| **H4** Non-backpropagation method learns reusable structure | Covered by S-H5 and E7; survey treats backprop as default and sets a hard scaling-gap kill criterion. |
| **H5** Integer/sparse/lookup computation improves CPU performance without unacceptable capability loss | Covered by S-H3, E0 and E4; survey insists on matched bytes and measured CPU latency, not FLOPs. |
| **H6** Weight-space programming combined with data-driven learning | Treated under lookup / authored structures; the 2026 weight-space-programming items in `programme/REFERENCES.md` are narrow, benchmark-specific results and do not change the assessment. Worth a small side probe if data-driven learning is included. |
| **H7** New representation supports language generation, not only structured prediction | Treated as the Phase 6 / E4 gate; all candidate representations are judged on this eventually. |

Survey hypotheses in full: [04_mathematical_hypotheses.md](04_mathematical_hypotheses.md).

## 4. Deliverable-to-programme map

| Survey deliverable | Feeds programme phase | Existing package anchor |
|---|---|---|
| 1. Architectural research survey | Phase 1 — literature survey | `01_ARCHITECTURE_RESEARCH.md` tracks 1–6, `REFERENCES.md` |
| 2. Comparison matrix | Phase 1 — candidate architecture matrix | `01_ARCHITECTURE_RESEARCH.md` §6 selection criteria |
| 3. Ten unanswered questions | Phase 1 exit gate | Phase 1 deliverables and exit gate in `03_DETAILED_RESEARCH_MAP.md` |
| 4. Five mathematical hypotheses | Phase 1 / Phase 3 | `01_ARCHITECTURE_RESEARCH.md` §5 and Phase 3 primitive experiments |
| 5. Minimal experiments | Phases 2–3 (P1–P5) | `02_EXPERIMENTAL_PROTOCOL.md`, Phase 2/3 in `03_DETAILED_RESEARCH_MAP.md` |
| 6. Failure modes | Programme risk register | §7 risks in `03_DETAILED_RESEARCH_MAP.md`; evidence rules in `02_EXPERIMENTAL_PROTOCOL.md` |
| 7. Assessment and priorities | Phase 4 input, not an architecture freeze | Phase 4 "competing micro-architectures" in `03_DETAILED_RESEARCH_MAP.md` |

## 5. Mapping of the survey experiments to P1–P5

| Programme experiment | Survey experiment | Difference |
|---|---|---|
| **P1** Associative retrieval | **E1** + **E2** | Survey adds a state-width vs memory-slot phase diagram and a correlated-key write-rule sweep. |
| **P2** Role binding and compositional representation | **E5** | Survey adds sparse-vs-dense capacity-per-bit controls and a small LM hybrid check. |
| **P3** State dynamics and sequence processing | **E6** + parts of **E1** | Survey requires equal-total-FLOP baselines (extra depth, extra tokens). |
| **P4** Learning-rule bake-off | **E7** | Survey focuses on one strong local rule (predictive coding) with depth/width scaling, not a broad bake-off. |
| **P5** Integer / lookup CPU microbenchmarks | **E0** | Survey extends the roofline to product-key memory, MoE, block-sparse, bit-packed Hamming, and recurrent state. |
| — | **E3** retrieval OOD | Not in P1–P5; needed to separate memorisation from composition. |
| — | **E4** tiny-LM scaling | Belongs to Phase 4/6; survey front-loads a small version to test architecture families early. |

**Recommended merged order:** E0/P5 → E1/E2/P1 → E5/P2 → E6/P3 → E7/P4 → E3 → E4 → E5–E7 in parallel where time-boxed. This differs slightly from `03_DETAILED_RESEARCH_MAP.md` §5: the survey front-loads a tiny-LM scaling check (E4) before Phase 4 because a family that cannot learn language at 1–16M parameters should not be combined into micro-architectures. If the programme prefers strict primitive-first ordering, run E4 after P1–P4.

## 6. Points of agreement

- Transformers are not assumed inferior; a tuned small Transformer is a non-negotiable baseline.
- Backpropagation is the default until a local rule demonstrates scaling; "gradient-free" is not a goal.
- HDC/VSA and weight-space programming are interesting mechanisms, not evidence of a foundation architecture.
- CPU-first is an engineering and measurement constraint, not an integer-only ideology.
- ASI and Little Fig are infrastructure/adjacent research, not model architecture.
- No architecture selection before controlled evidence; authored tables do not demonstrate learning.

## 7. Points of emphasis added by the survey

1. **Hybrid attention + SSM/linear-recurrence backbones are the strongest non-Transformer-dominant direction.** The programme package lists hybrid synthesis as Track 6 "only after individual tracks"; the survey argues that the public evidence at 7–8B already justifies testing hybrids in parallel with primitives, because pure fixed-state alternatives have a known recall liability.
2. **Sparse structured memory and CPU roofline should be co-designed from the start.** Track 4 and P5 cover this; the survey makes bytes/token the primary design variable.
3. **Delta-rule / associative write rules are the most fertile source of genuine novelty.** They deserve a dedicated track beyond generic "associative memory".
4. **A merged programme should keep the programme's E0–E5 evidence scale** and use the survey's E/P/H/S tags only as an index.

## 8. 2026 items in the programme register

`programme/REFERENCES.md` includes 2026 sources that this survey pass did not independently verify (live web access was unavailable):

- **Weight-space programming (Ok & Lee 2026; Takehi et al. 2026).** Narrow weight-authoring results on specific tasks; do not establish a general learned foundation model. Treat as a side probe under authored/learned memory hybrids (programme H6).
- **Vec-LUT (Li et al. 2025/2026).** A vector-table lookup kernel and memory-layout contribution for ultra-low-bit inference; not a new model architecture. Relevant to E0 and CPU kernels.
- **BitNet b1.58 2B 4T.** A ternary-weight *Transformer-based* baseline; relevant to low-bit CPU execution, not to non-Transformer architecture claims.
- **ARC Prize verified testing policy.** Relevant to holdout and leakage discipline in the evaluation suite.

These items reinforce rather than overturn the survey's top-line assessment: lookup/kernel/weight-authoring results are real but component-level; none demonstrates a general non-Transformer foundation model.
