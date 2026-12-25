# Harboria Labs — Foundational Model Research Programme

**Working programme:** Beyond Transformers  
**Version:** 0.1 · **Date:** 24 December 2026  
**Status:** Research charter and initial roadmap; no final model architecture selected.

## Purpose

This package establishes the research programme for an original, general-purpose foundation model built from first principles. The objective is not to reproduce or merely compress a Transformer. It is to investigate alternative computational foundations for learning, representing information, memory, sequence processing, reasoning and language generation.

The programme is **CPU-first**, has an **open learning-method policy**, and targets a **general-purpose foundation model**. It is separate from the existing ASI inference engine: ASI is an execution system that may eventually host the model; it is not the model architecture itself.

## Documents

1. [`00_RESEARCH_CHARTER.md`](00_RESEARCH_CHARTER.md) — mission, scope, principles, definitions and success gates.
2. [`01_ARCHITECTURE_RESEARCH.md`](01_ARCHITECTURE_RESEARCH.md) — research space, candidate mechanisms, hypotheses and architecture questions.
3. [`02_EXPERIMENTAL_PROTOCOL.md`](02_EXPERIMENTAL_PROTOCOL.md) — collaborator workflow, evidence standards, benchmarks, controls and reproducibility.
4. [`03_DETAILED_RESEARCH_MAP.md`](03_DETAILED_RESEARCH_MAP.md) — phased roadmap, workstreams, dependencies, first experiments and decision gates.
5. [`REFERENCES.md`](REFERENCES.md) — initial source register with qualifications and relevance.
6. [`templates/EXPERIMENT_RECORD.md`](templates/EXPERIMENT_RECORD.md) — standard experiment record.
7. [`templates/ARCHITECTURE_DECISION.md`](templates/ARCHITECTURE_DECISION.md) — standard architecture decision record.

## Decisions already established

| Dimension | Decision |
|---|---|
| Ambition | General-purpose foundation model |
| Learning approach | Open: investigate gradient-based, gradient-free, local, structural, evolutionary and hybrid approaches |
| Hardware strategy | CPU-first for primary prototypes and measurements |
| Implementation direction | C11/C++ are candidate implementation languages for the native core; language choice does not dictate the model mathematics |
| Existing infrastructure | ASI remains the existing inference engine; model integration is a later adapter task |
| Google collaborator | Gemini Neon through Google's cloud model/API offering |
| DeepSeek collaborator | DeepSeek accessed through an API router from the user's local Claude Code development environment; DeepSeek is not assumed to run locally |
| Claude Code | Local coding/research workspace and client environment; it is not itself the DeepSeek model or API provider |

## Operating rule

Models may propose, critique, derive and implement. They do not certify their own claims. Research decisions require traceable sources, reproducible experiments or explicit mathematical arguments. The human research owner / Harboria Labs retains decision authority.

## Suggested repository placement

```text
research/
  foundational-model/
    README.md
    00_RESEARCH_CHARTER.md
    01_ARCHITECTURE_RESEARCH.md
    02_EXPERIMENTAL_PROTOCOL.md
    03_DETAILED_RESEARCH_MAP.md
    REFERENCES.md
    templates/
      EXPERIMENT_RECORD.md
      ARCHITECTURE_DECISION.md
    logs/
      decisions.md
      literature.md
      experiments.md
```

The package is intentionally architecture-neutral. No specific architecture, learning rule, tokenization scheme, parameter count or training corpus has been selected.
