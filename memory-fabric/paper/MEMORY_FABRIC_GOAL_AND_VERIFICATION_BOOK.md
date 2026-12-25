# Memory Fabric — Goal & Verification Book

**Audience:** Local engineering agent working on Memory Fabric and the ASI conversion/runtime  
**Document role:** Architectural contract, research roadmap, verification standard, and evidence policy  
**Baseline evidence snapshot:** Memory Fabric research report dated 2026-12-05; Ember's Diaries repository `Harboria-Labs/embers-diaries` (default branch `main`, inspected 2026-12-06)  
**Status:** Living document. Update only when a result is supported by reproducible evidence.

---

## 0. Agent instruction — read this before changing code

You are working toward **one integrated `.asi` brain containing frozen foundation-model weights plus its own independently evolving, Ember-derived neural memory system called Fabric**.

Do not reinterpret Memory Fabric as any of the following:

- a conventional RAG pipeline that retrieves English passages and pastes them into a prompt;
- an external vector database or document database that the model must consult as a separate service;
- another language model;
- a copy of the foundation model's weights;
- a generic embedding table whose purpose is only to make two LLM hidden spaces look alike;
- a system whose success is measured only by cosine similarity, slot count, or compression ratio.

The foundation model's original weights remain frozen. Fabric has its **own neural architecture, neural components, weights/parameters, native representation, vocabulary/codebook, memory state, and memory lifecycle**. Fabric is built on the cognitive specification and architecture of Ember's Diaries. Different foundation models must be able to access the same underlying Fabric through model-specific interfaces, without creating separate memories for each model.

The target is compact, machine-native memory: store memories as short byte/code representations and Fabric-native learned symbols rather than English sentences. The model should use those memories through native Fabric/runtime pathways, not by consuming retrieved natural-language context tokens. No external RAG corpus should be required for ordinary memory use.

**Your first responsibility is to establish the exact current state from source and executable evidence. Do not claim a feature is complete merely because a design document, prototype, copied engine, or isolated benchmark exists.**

### Required first actions

1. Read this book and the linked Ember and Memory Fabric research documents.
2. Inspect the current Memory Fabric repository, staging code, test binaries, `.asi` format, converter, and active runtime. Identify the exact branch and commit.
3. Build a source-to-goal map: implemented, partially implemented, prototype-only, unverified, missing, or blocked.
4. Update the progress tracker with evidence paths, commands, results, and limitations.
5. Report the smallest next experiment that closes a meaningful gap before making broad architectural changes.

### Workspace safety

The supplied research report explicitly records isolation requirements. Treat `/home/ticket/workspaces/lila/`, the live/base ASI engine and base model artifacts as read-only unless the owner explicitly authorizes a change. Work in the designated Memory Fabric workspace and isolated copied engines for experiments. Confirm the active workspace and actual protected paths before running commands. Do not silently promote experimental copied-engine changes into the production Lila runtime.

---

## 1. The mission in one paragraph

Build Fabric as a **native, compact, persistent neural memory architecture derived from Ember's Diaries**, automatically initialized and integrated during `asi-convert`. Foundation-model weights (`0x02`) stay frozen. Fabric owns its independent neural parts and weights/parameters and persists in the `.asi` brain's Fabric area (the current work uses `ASIMF002` in section `0x03`, with persisted epistemic state such as `0x0A`). Memories are encoded in Fabric's own machine-native vocabulary/codebook and compact byte representations, not stored as English payloads. At runtime, a model queries, writes, updates, links, validates, and recalls through Fabric without an external RAG/file corpus and without adding retrieved memory text to its prompt. Multiple independent models may share one Fabric and communicate to challenge, refine, and strengthen one another's reasoning.

---

## 2. Non-negotiable architectural contracts

### 2.1 Foundation-model weights and Fabric are different systems

| Component | Role | Mutability |
|---|---|---|
| Foundation model weights, current `.asi` section `0x02` | Qwen, Llama, Gemma, etc.; language, reasoning, pretrained capabilities | **Frozen. Never write new memories into them.** |
| Fabric neural components and weights/parameters | Ember-derived memory computation, representations, memory-native vocabulary/codebook, memory dynamics | Independently initialized and evolved under Fabric's rules |
| Fabric persisted memory state | Encoded memories, identity/version/provenance/evidence/relationships and lifecycle state | Changes through append-only/versioned memory operations |
| Model-to-Fabric interface | Makes each supported model able to query, write and consume Fabric-native memory | Model-specific; must not fork the underlying shared Fabric |

Do not collapse the last three rows into one unspecified blob. The implementation must document which structures are learned parameters, which are append-only memory state, which are indexes/sketches, and which are interface/calibration parameters.

### 2.2 One shared Fabric, not one Fabric per model

For a multi-model `.asi` brain:

- each foundation model keeps its own `0x02` weights and reasoning behaviour;
- all models address the same canonical Fabric memory state and Fabric-native vocabulary/codebook;
- each model may have its own adapter/interface into Fabric;
- model-specific adapters are not separate memory copies;
- a write by Model A must be retrievable by Model B from the same Fabric, and vice versa;
- concurrent writes, version ordering, provenance, conflicts, and crash recovery must be safe.

The report identifies hosting multiple model weight sections and paired bridges in one cartridge as a remaining format/runtime gap. Do not report multi-model-in-one-`.asi` as complete until it is verified in the actual format and runtime.

### 2.3 Ember is the cognitive specification; Fabric is its neural implementation

Ember's Diaries is not just a convenient storage library to embed as an external service. It defines the desired cognitive behaviour. Fabric must realize that behaviour using its own neural architecture and compact machine-native structures.

Carry forward these foundational principles:

1. **Append-only history:** never silently overwrite or erase a memory.
2. **Supersession/version lineage:** corrections and updates create new versions linked to previous versions.
3. **Confidence/activation dynamics:** memory availability changes over time and with relevant use/cues; becoming latent is not deletion.
4. **Episodic organization:** related experiences are organized into episodes.
5. **Conflict preservation:** contradictory memories remain represented and inspectable; do not silently average them into one answer.
6. **Consolidation:** experience can be organized from transient/short-term to more stable long-term memory without destroying source history.
7. **Reflection/metacognition:** Fabric can record and act on assessments of its own memory state.
8. **Provenance/evidence:** retain who/what/when/source/session/derivation and distinguish assertion from evidence.

The newer Ember research model adds distinct mechanisms that must stay conceptually separate:

- **FUR:** evidence-derived usefulness and directional pair usefulness. Usefulness is not truth.
- **LADC:** bounded query pressure and active/latent activation dynamics. Activation is not epistemic truth.
- **Pairing:** typed, directional relations such as `explains`, `requires`, `warns_about`, and `alternative`.
- **ELLA:** separate epistemic assessment of claims against evidence; preserve provisional, verified, disfavoured/disputed states and conflict overlays.

Some of these newer mechanisms are explicitly experimental in Ember's current documentation. Treat their integration into Fabric as a versioned verification workstream, not as automatically solved by the older Ember record engine.

### 2.4 Fabric has its own vocabulary

Fabric's internal representation must be independent of any individual foundation model's tokenizer.

Design target:

- a Fabric-native vocabulary/codebook or learned symbol system;
- compact discrete codes and/or quantized neural representations;
- byte/bit packing for persistence and efficient retrieval;
- explicit codebook and representation versioning;
- model-specific interfaces that map each supported model to the same Fabric representation;
- enough structure to preserve identity, relations, time, provenance, evidence, uncertainty, conflicts, and history.

**Important:** A byte is a storage unit, not automatically a meaningful memory symbol. The codebook/representation must have a defined learning/encoding/decoding contract and be tested for information preservation. Do not assume that the optimal representation is already known. Evaluate alternatives rather than hard-coding an arbitrary byte format.

The previous checklist describes a long-term target around `~40–160 B/slot` and `~500×–1,000×` shrink. Treat this as an ambitious target to validate and refine, not a guaranteed achievable size or a reason to discard required provenance/evidence/history. Report both payload-only and fully loaded cost.

### 2.5 No external RAG and no memory-text token consumption

The required behaviour is:

- no external document/vector store is required for ordinary Fabric memory operations;
- no retrieved English sentence is appended to the foundation model's prompt;
- memory retrieval contributes **zero additional natural-language memory tokens** to model prefill;
- Fabric memory is read from the integrated `.asi` Fabric subsystem using its native representations;
- Fabric may perform internal indexing, code lookup, byte reads, adapter operations, neural state operations, and computation. These costs must be measured honestly.

Do not misstate this as "the entire prompt uses zero tokens." The user's question and normal model instructions still use the model's tokenizer. The target is **zero extra prompt tokens attributable to retrieved memory**.

Also separate two increasingly strong goals:

1. **Zero memory text tokens:** no English memory payload is tokenized or injected. This has been achieved in some reported experiments.
2. **Zero/near-zero memory prefill compute:** recall bypasses expensive Layer-0 embedding prefill and injects memory through a correct internal pathway. This is not yet generally achieved; direct KV experiments show serious accuracy limitations and recurrent-model complications.

Zero text tokens does not mean zero compute, zero I/O, or zero latency. Report these separately.

### 2.6 Conversion-time construction versus runtime memory acquisition

`asi-convert` should automatically prepare the Fabric subsystem for every supported model architecture. Conversion should initialize/attach the Fabric architecture, native storage structures, codebook/vocabulary infrastructure, model interface, and verified configuration. Model-specific calibration may be required, but it must be automated and reproducible—not a manual one-off script for Qwen3.5.

Do not conflate:

- **Fabric construction during conversion:** creating and wiring the empty/initialized Fabric system;
- **memory acquisition at runtime:** later encoding and writing actual experiences into Fabric.

Converting a model should not require inventing or pre-populating personal/project memories from the model's pretrained weights. The foundation weights remain frozen.

---

## 3. Reference architecture and runtime flow

```text
             ONE .asi BRAIN
┌───────────────────────────────────────────────────────────┐
│ Foundation model A (frozen 0x02)   Foundation model B (...) │
│ Qwen / Llama / Gemma               independent reasoning   │
│          │                                  │               │
│    Model-A interface                 Model-B interface     │
│          └──────────────┬───────────────────┘               │
│                         ▼                                   │
│              ONE SHARED FABRIC                              │
│  ┌───────────────────────────────────────────────────────┐ │
│  │ Ember-derived cognitive architecture                  │ │
│  │ Fabric-native vocabulary / learned codebook            │ │
│  │ Own neural components and Fabric weights/parameters    │ │
│  │ Compact byte/code memory representations                │ │
│  │ Append-only history, lineage, evidence, conflicts       │ │
│  │ Episodes, consolidation, activation, pairing, reflection│ │
│  │ Index/sketch, retrieval, persistence and integrity       │ │
│  └───────────────────────────────────────────────────────┘ │
│                         │                                   │
│              native memory operations                      │
│                         │                                   │
│          no external RAG text / no memory prompt tokens     │
└───────────────────────────────────────────────────────────┘

Multi-model collaboration is a separate runtime layer:
A and B exchange claims, evidence, reasoning summaries and
challenges, then revisit the same Fabric before final synthesis.
```

### Memory write path — target

1. A model/runtime event proposes a new experience or update.
2. A Fabric-facing encoder converts it into the Fabric-native representation. It may use compact symbolic/codebook components and neural structures; it must not default to storing English text.
3. Fabric attaches identity, source/provenance, time, session/context, evidence and relations in compact form.
4. Admission/epistemic rules distinguish proposal, accepted memory, provisional claim, verified claim, disputed claim, conflict, and failure where applicable.
5. The write is append-only. Corrections/supersession preserve history.
6. Fabric updates required indexes/sketches without rewriting the foundation model's `0x02` weights.
7. Persistence and restart verification prove that the new memory is still usable.

### Memory read path — target

1. Model submits a query through its Fabric interface.
2. Fabric finds candidates using its native indexes/sketches/relations and applies access/context/epemic rules.
3. Fabric returns or injects a compact neural memory representation through a model-compatible internal pathway.
4. No English memory text is inserted into the prompt.
5. The model reasons with the returned memory; retrieval identity, evidence and confidence are observable for verification.

### Multi-model reasoning path — target

1. Model A and Model B independently consult the same Fabric.
2. Each forms its own answer and identifies supporting memory/evidence references.
3. They exchange claims and reasoning summaries—not just final strings.
4. Each can challenge the other's evidence or assumptions.
5. Both can revisit the same Fabric to retrieve relevant history, counterevidence, or conflicts.
6. A synthesis stage resolves or explicitly preserves disagreement. It must not use majority vote as a substitute for evidence.
7. The final answer identifies unresolved uncertainty where appropriate.

---

## 4. North-star goals and acceptance conditions

A goal is complete only when its acceptance conditions pass on the production-intended code path, not merely in a research harness.

### G0 — Frozen foundation weights and isolated Fabric persistence

**Goal:** Fabric can be initialized, written, updated, saved, reloaded, and used without modifying the foundation model's original weight section.

**Acceptance:**
- hash the full `0x02` section before and after Fabric writes; it must be byte-identical;
- append/update memory changes only the intended Fabric state/sections;
- save/reload preserves all required memory state and produces identical or explicitly tolerance-bounded readout;
- corrupted/truncated/unsupported Fabric sections fail safely;
- repeated writes and crash/restart do not lose committed state or create partial state;
- version, CRC/hash, bounds, and schema compatibility are verified.

### G1 — Ember cognitive fidelity

**Goal:** Fabric preserves Ember's semantics in its own representation.

**Acceptance:**
- append-only history and supersession chain;
- provenance and evidence survive save/reload;
- conflicts remain visible and are not silently overwritten;
- episodes and consolidation preserve source lineage;
- active/latent behaviour does not delete a memory and a valid cue can recover it;
- usefulness/relevance, activation, and epistemic truth remain separate;
- typed pair relations remain directional and context-scoped;
- failures and rejected proposals remain auditable where the selected Ember contract requires them.

Use an Ember-to-Fabric semantic conformance suite. For every Ember operation, define the corresponding Fabric operation and test equivalent observable behaviour. Do not merely compare internal bytes.

### G2 — Fabric-native compact representation

**Goal:** Store memories in compact Fabric-native machine codes/bytes rather than English payloads or full continuous traces.

**Acceptance:**
- define a versioned Fabric vocabulary/codebook and encoding contract;
- no UTF-8 memory text or source token IDs are required in the persistent memory payload for the zero-text track;
- encode/decode/retrieval preserves exact facts, identifiers, values, temporal relations, provenance, conflicts and evidence at declared quality;
- measure bytes per slot including payload, metadata, indexes, relation/evidence structures and amortized codebook/bridge cost;
- report both per-slot and total bank cost at 1k, 10k, 100k and 1M slots;
- compression must not silently remove evidence, source independence, version lineage or conflict data;
- cold reload and cross-version compatibility are tested.

**Target marker from prior research:** explore `~40–160 B/slot` and `~500×–1,000×` shrink. The current verified `q4_0` figure is `6,592 B/slot`; it is a major compression milestone, not the final Fabric-native codebook target.

### G3 — Zero memory text-token consumption

**Goal:** The model uses Fabric memories without reading retrieved English text through its tokenizer/prompt.

**Acceptance:**
- instrument prompt construction and model evaluation;
- `memory_text_tokens_injected == 0` for every test;
- no memory text string is required in the stored payload;
- inspect actual call path to prove the model receives Fabric-native data, not a hidden prompt rendering;
- compare answer quality against a fair text-RAG baseline using the same candidate-search step;
- test paraphrases, exact identifiers, numbers, dates, multi-hop relations, and conflicts.

### G4 — No external RAG dependency

**Goal:** A converted `.asi` brain can use its own Fabric without a separate corpus, vector database, embedding service, or external memory server.

**Acceptance:**
- run in a clean environment with external RAG services and corpus paths unavailable;
- Fabric reads only its integrated/persisted state and explicitly configured normal model resources;
- prove that memory operations still work after restart;
- document any internal disk reads from `.asi` Fabric sections. Internal byte I/O is allowed; external retrieved prose is not.

### G5 — Zero/low additional memory prefill compute

**Goal:** Memory access avoids re-running full Layer-0 prefill over every memory item and scales better than text-RAG as the number of recalled facts rises.

**Acceptance:**
- report memory placement/adapter compute separately from generation compute;
- benchmark K=1, 5, 10, 20, 50, 100 facts;
- compare latency, prefill operations, model FLOPs or measured compute proxy, token counts, CPU, RSS, and I/O;
- prove correctness across all model architecture paths, including recurrent/DeltaNet/SSM layers and full-attention models;
- preserve accuracy as K increases. A fast path that returns incorrect results is not a pass.

### G6 — Automatic Fabric construction in `asi-convert`

**Goal:** Every supported model conversion automatically creates and validates the appropriate Fabric subsystem and interface.

**Acceptance:**
- no hand-run per-model calibration script;
- support every architecture claimed by the converter;
- create/attach Fabric sections and initialization metadata;
- calibrate or select model-specific interface automatically;
- emit a machine-readable conversion report containing model architecture, Fabric schema/codebook version, adapter version, and verification results;
- conversion is deterministic/reproducible where intended;
- converted model works with an empty Fabric and can learn/read memories after conversion;
- regression tests prove original model weights remain unchanged.

### G7 — One-brain, multi-model shared Fabric

**Goal:** Two or more different foundation models hosted by one `.asi` brain use one shared Fabric.

**Acceptance:**
- actual one-cartridge hosting of two different model weight sets is verified;
- one canonical Fabric section/codebook is shared;
- Model A writes a memory and Model B recalls it; reverse direction also passes;
- write by one model is visible to another after cold restart;
- each model keeps its own language/reasoning capabilities;
- adapters can differ without forking memory state;
- concurrent access and conflicting updates preserve append-only semantics;
- measure cross-model exact recall, not just vector cosine.

### G8 — Collaborative reasoning

**Goal:** Models can communicate, challenge, revisit Fabric and improve final conclusions.

**Acceptance:** Compare at least four controlled conditions on the same held-out tasks:
- A: Model A alone + shared Fabric;
- B: Model B alone + shared Fabric;
- C: A and B both access the same Fabric independently, no communication;
- D: A and B access the same Fabric and exchange claims/evidence/challenges before synthesis.

Measure exact factual accuracy, multi-hop accuracy, contradiction resolution, calibration/uncertainty, false agreement, and latency/cost. The key comparison is D versus A, B and C. Majority vote alone does not qualify as collaborative reasoning.

### G9 — Scale, bounded resources and operational observability

**Goal:** Fabric supports large memory banks without loading the entire bank into RAM and provides enough telemetry to audit behaviour.

**Acceptance:**
- scale at 1k/10k/100k/1M slots and larger where feasible;
- measure total persistent bytes, hot index/sketch RAM, peak RSS, major faults, swaps, bytes read, p50/p95 latency and recall quality;
- verify bounded RAM independently from on-disk size;
- record which slots were considered/fetched/read and why;
- observability is connected to live runtime events, not only static JSON snapshots;
- recording/replay yields the same decisions and supports annotations without mutating the source state.

---

## 5. Baseline: what the supplied research report actually demonstrates

This is a starting point, not a fresh audit of the current working tree. Re-run against the current branch before relying on these numbers.

| Workstream | Evidence in supplied report | Current interpretation | Remaining gap |
|---|---|---|---|
| ASIMF002 persistence / frozen `0x02` | Phase A audit says Fabric state persists in `.asi` section `0x03`; isolated Fabric tail writes rewrote `0` bytes of `0x02`; persistence audit passed | Strong isolated persistence milestone | Full-tail packaging re-hashes the 475 MB `0x02` section (~14.5 s); verify current code and production path. Preserve exact section hash and crash/reload tests. |
| Zero text memory tokens | Phase B, C and D2 report `0` text strings or `0` memory text tokens in selected pathways | Achieved in selected experiments | Generalize to all model paths and real Fabric operations; distinguish zero text tokens from zero prefill compute. |
| Same-model neural readout | Phase B `NB-01..NB-10`; Qwen3.5 tests; 100-fact blind results | Working prototype with useful causal evidence | Blind 100-fact final answer `66/100` in one earlier test; later fair same-search test reports neural top-1 `36/100` vs text-RAG `52/100`; understand and close quality gap. |
| Compression | Phase S: `98,512 B` → `6,592 B/slot` with `q4_0`, 14.94×; `48/100` blind answer accuracy vs `52/100` fp64; search `6.7×` faster | Verified major compression milestone | Still far above the aspirational `~40–160 B/slot`; build/verify Fabric-native byte/codebook representation, counting all metadata/indexes. |
| 1M-slot retrieval | S2: 2-bit `Sieve` + `POPCNT` + `O_DIRECT`; `23/24` exact top-1 at K=128; `0` swaps and major faults | Strong scale prototype | Only 24 scale queries; integrate into live `memory_fabric_core.c`/daemon and re-run statistically stronger blind retrieval. |
| Rumor/independence filter | Phase C: 12 linked paraphrases -> `M_eff=1.0`, UNVERIFIED; independent observations with >=2 assessors -> CORROBORATED; MF-5 dual-assessor rule | Useful implemented/verified epistemic gate in reported test | Confirm all real write paths use `asi_mf_ella_observe_evidence`; legacy spectral API caveat remains. |
| Contradiction detection | Phase C structured/factored detector reports P=1.0, R=1.0, F1=1.0 on 30/30 disjoint cases | Strong result on defined structured proposition benchmark | Automatic proposition-span extraction for unstructured inputs remains open; 30 cases is not broad field validation. |
| Direct KV / prefill bypass | Phase K Qwen3.5 speedup up to 13.94× but 0/8 at K>=5 due 18 DeltaNet layers bypassed; K2 Qwen3 bit-exact cache replay but only 2/8 vs text-RAG 7/8 at K=10/20 | Mechanism and speed demonstrated, accuracy not solved | Need architecture-correct injection for both attention and recurrent state paths and multi-fact interference solution. |
| Cross-family memory | Track C: Qwen3.5 ↔ TinyLlama share one ASIMF002 bank; retrieval works partially both directions; generated answer accuracy 0/8 due generation/readout issue. D2: Ridge translation between Qwen3.5/Qwen3 yielded 3/8 exact per direction with near-misses | Useful interoperability research, not full multi-model system | D2 is not the same as two models accessing one persistent Fabric bank; improve exact readout and complete one-cartridge multi-model hosting. |
| Distant family bridge | Qwen3.5 ↔ TinyLlama hidden sizes 1024/2048; linear bridge cosine 0.35–0.49 and 0/8 exact | Single linear projection is insufficient in that test | Evaluate shared Fabric-native codebook / model adapters; MLP is only one candidate, not assumed solution. |
| Automatic conversion | Converter supports five reported architectures, but the report explicitly says it does not attach/auto-calibrate ASIMF002 and tested real-model pipeline was manual Qwen3.5 staging | Not complete | Integrate automatic initialization, adapter calibration, packaging and verification into converter. |
| Multi-model single cartridge | Report says multiple model weight sections plus paired bridges are a format/runtime gap | Not complete | Implement/verify format and runtime support for 2+ models sharing one Fabric. |
| Outerflow observability | Neural mode wired; 52/52 tests and build pass | UI prototype/recorded telemetry exists | Direct live evaluator/runtime event stream still a gap. |

### Important interpretation of D2

D2 tests translation of raw token-embedding vectors between two model spaces and passes translated vectors through `lila_asi_eval_embd`. It does **not** establish that two models are simultaneously using one persistent shared Fabric or collaborating on reasoning. It is an interoperability/readout experiment. Keep it as evidence for that narrow question only.

### Important interpretation of current Ember code

The public Ember repository currently implements its standalone cognitive database with structured immutable records, indexes, MessagePack storage, and model-facing context rendering. The paper explicitly positions Ember's Diaries as the cognitive specification and Memory Fabric as the neural weight-space implementation. Do not simply embed the current Python/MessagePack store as the final Fabric representation. Port the required behaviour into Fabric's own architecture and representation.

---

## 6. Verification ladder and maturity scale

Use one maturity level per capability. Do not use vague labels such as "mostly done."

| Level | Name | Required evidence |
|---:|---|---|
| 0 | Unknown | No inspected implementation or reproducible evidence |
| 1 | Specified | Goal, data contract, invariants and test design written down |
| 2 | Prototype | Isolated experiment or partial implementation runs; important gaps remain |
| 3 | Integrated | Implemented in the intended Memory Fabric/ASI runtime path; regression suite passes |
| 4 | Independently verified | Blind/held-out and adversarial tests, cold reload, causal ablations, reproducible benchmark, exact commit and artifacts |
| 5 | Generalized | Multiple model architectures, larger scale, restart/concurrency/failure testing, bounded-resource validation, no known critical blockers |

**Rules:**
- A copied engine cannot raise production integration above Level 2.
- A source-code path without an executed test cannot raise a feature above Level 1–2.
- Small hand-authored examples cannot prove generalized retrieval or collaboration.
- Cosine similarity alone cannot prove exact memory transfer.
- A passing unit test does not prove a whole end-to-end feature.
- Any critical regression lowers the affected capability until fixed and reverified.

### Suggested priority weights for the dashboard

| Goal | Weight |
|---|---:|
| G0 Frozen weights, persistence and integrity | 15 |
| G1 Ember cognitive fidelity | 15 |
| G2 Native compact Fabric representation | 20 |
| G3 Zero memory text tokens | 10 |
| G4 No external RAG dependency | 5 |
| G5 Low/no added memory prefill compute | 10 |
| G6 Automatic ASI conversion | 10 |
| G7 One-brain multi-model shared Fabric | 10 |
| G8 Collaborative reasoning | 3 |
| G9 Scale and observability | 2 |
| **Total** | **100** |

A maturity score can be calculated as `sum(weight × level / 5)`. Always display the individual gates alongside it. **Do not call the overall system ready if any of G0–G7 is below Level 4**, even if the weighted score looks high. G8 and G9 are later system-level goals but still require visible progress.

---

## `7. Required experiment design

### 7.1 Data splits and leakage control`

- Keep calibration, training, validation, and final blind test corpora separate.
- Hold out exact identifiers, entity names, numeric values and answer strings from representation calibration.
- Use generated and human-authored facts across types: identifiers, numbers, names, places, dates, technical values, multi-hop relations, episodes, corrections, conflicts, failures, and evidence lineage.
- Include distractors, paraphrases, repeated copies from one source, independent sources, and contradictory updates.
- Freeze dataset seed, prompts, tokenizer settings, model hashes and evaluation code per run.
- Do not tune on the final blind set. If it is touched, retire it and create a new blind set.

### 7.2 Controls

For each factual recall benchmark, compare:

1. foundation model alone, no memory;
2. same model + same-model Fabric memory;
3. same model + cross-model-written memory;
4. wrong-slot/wrong-memory control;
5. access-denied control;
6. text-RAG baseline using the exact same candidate search where comparing retrieval/readout;
7. where relevant, model with oracle-correct memory to separate retrieval/readout from generation limitations.

For collaboration, use A/B/C/D conditions from G8. Report independent model performance as well as collaborative performance.

### 7.3 Metrics that must be reported

**Memory quality:** strict exact match, normalized exact match, semantic correctness (separate), top-1/top-5 recall, multi-hop accuracy, contradiction detection precision/recall/F1, source independence, provenance completeness, false promotion, false conflict, stale-memory handling.

**Representation/storage:** bytes per slot (payload and fully loaded), codebook size, adapter size, index/sketch bytes, amortized bytes per slot, compression ratio, encode/decode error, blind task accuracy by format, cold-reload difference.

**Token/compute:** memory text strings stored, memory text tokens injected, total prompt tokens, extra prefill positions, Layer-0 embedding calls, KV/SSM state writes, additional memory FLOPs or measured proxy, encode time, search time, placement time, generation time.

**Resources:** total bank bytes, index RAM, peak RSS, CPU utilization, disk bytes read, p50/p95 latency, major page faults, swaps, memory bandwidth where measurable.

**Reliability:** `0x02` before/after hash, persistence/reload parity, power-loss/restart recovery, concurrent writes, idempotent retry, corruption handling, version migration.

### 7.4 Scoring rules

- Strict exact-match for identifiers, codes, ports, dates, names, and numbers. Do not use substring matching as "exact."
- Near-exact or semantic matches must be reported separately; do not combine them with exact accuracy.
- Report denominator and sample count beside every percentage.
- Include confidence intervals for blind tests where sample size permits.
- Report every failure category, not only headline success.
- Record latency and accuracy together. A faster system with an accuracy collapse is not an optimization success.

---

## 8. Workstream sequence and exit gates

### Track 0 — Repository and runtime truth audit

**Task:** Identify the active production code, staging prototypes, copied engines, converter integration, `.asi` section layout, and actual current tests.

**Exit gate:** Complete inventory with commit SHA, file paths, build/run commands, status classification, protected files and dependencies. No code change required.

### Track 1 — Fabric container and frozen-weight invariants

**Task:** Reverify `ASIMF002` persistence, section bounds/checksums, tail appends, `0x02` immutability, cold reload and crash recovery on current code.

**Exit gate:** Automated test fails if any Fabric operation changes the `0x02` hash. All memory state survives save/reload and corruption is rejected safely.

### Track 2 — Ember-to-Fabric semantic conformance

**Task:** Map every selected Ember cognitive contract to a Fabric API/state transition. Keep usefulness, activation, pairing and truth independent.

**Exit gate:** Conformance tests for append-only, supersession, evidence/provenance, conflicts, episode relationships, consolidation, active/latent recovery, FUR/LADC/Pairing/ELLA as selected. Every unimplemented Ember behaviour is explicitly listed.

### Track 3 — Fabric-native codebook and byte representation

**Task:** Design candidate representation(s), training/initialization method, versioning, encoding/decoding, packing and metadata layout. Compare fixed codebooks, learned codebooks, quantized neural codes and hybrid approaches.

**Exit gate:** Candidate wins on total bytes and held-out task fidelity, not payload size alone. Provide exact representation spec, byte accounting, ablations, blind accuracy and cold-reload proof.

### Track 4 — Native recall path and zero text-token proof

**Task:** Wire Fabric-native memory into each intended architecture without prompt text. Diagnose the current Layer-0, attention KV, and DeltaNet/SSM limitations.

**Exit gate:** instrumented test proves zero memory text tokens, correct recall on the blind set, and no architecture path is silently bypassed. Report prefill compute separately.

### Track 5 — Automatic `asi-convert` Fabric construction

**Task:** Move manual calibration and setup into the converter/runtime build pipeline. Support every claimed architecture, with versioned interfaces and conversion receipts.

**Exit gate:** clean conversion for all supported architecture families builds a usable empty Fabric automatically and passes read/write/reload tests with frozen `0x02`.

### Track 6 — One `.asi`, multiple models, one Fabric

**Task:** Implement/verify multi-model weight sections and model-specific interfaces sharing one canonical Fabric.

**Exit gate:** cross-model write/read in both directions, after restart, within one `.asi` cartridge; one canonical Fabric identity/hash; no duplicated Fabric banks.

### Track 7 — Multi-model communication and collaborative reasoning

**Task:** Add a controlled handoff/challenge/synthesis protocol with explicit claim/evidence references and Fabric revisits.

**Exit gate:** Condition D improves on A, B and C on an appropriately powered held-out benchmark without increasing unsupported agreement or losing disagreement provenance.

### Track 8 — Scale, bounded RAM and observability

**Task:** Integrate Sieve/POPCNT/O_DIRECT or replacement retrieval strategy into the production Fabric path; connect live events to observability.

**Exit gate:** 100k/1M scale tests on real integrated code, bounded RSS/no major faults or swaps within target, p50/p95 and recall reported, cold fetch verified, live event stream and replay parity.

---

## 9. Mandatory evidence record for every run

Every experiment or verification entry must include:

```text
RUN_ID:
DATE_UTC:
WORKSTREAM / GOAL_ID:
QUESTION_BEING_TESTED:
REPOSITORY:
BRANCH:
COMMIT_SHA:
WORKTREE_DIRTY (yes/no + diff reference):
SOURCE_FILES_CHANGED:
BUILD_COMMAND:
TEST_COMMAND:
EXECUTABLE_OR_SCRIPT:
MODEL_NAMES_AND_SHA256:
ASI_FILE_SHA256:
FABRIC_SCHEMA_VERSION:
CODEBOOK_VERSION:
ADAPTER_VERSION:
DATASET / SPLIT / SEED:
PROMPT_AND_SCORING_VERSION:
HARDWARE / OS / COMPILER:
LILA_ASI_MODE_AND_ENV:
BASELINE:
RESULTS (numerator/denominator, raw metrics):
FAILURES / REGRESSIONS:
COLD_RELOAD_RESULT:
0x02_HASH_BEFORE_AND_AFTER:
ARTIFACT_PATHS (logs, JSON, CSV, plots):
STATUS (PASS / PARTIAL / FAIL / BLOCKED):
LIMITATIONS:
NEXT_ACTION:
```

A result without source/commit identity and a rerunnable command is **not durable verification evidence**.

---

## 10. Progress tracking method

Maintain two synchronized views:

1. **Goal dashboard:** one row per G0–G9, current maturity level 0–5, confidence, blocking issue, latest evidence ID, and next gate.
2. **Evidence journal:** append-only run records. Never erase a failed experiment or replace it with a later successful one; link the correction and explain what changed.

### Status vocabulary

- `NOT_STARTED`
- `SPECIFIED`
- `PROTOTYPE`
- `INTEGRATED`
- `VERIFIED`
- `GENERALIZED`
- `BLOCKED`
- `REGRESSED`

Use maturity 0–5 in addition to the status word. A status word alone is not enough.

### Weekly/iteration review

At the end of each engineering iteration, publish:

- current maturity and evidence for each G0–G9;
- what changed since the previous snapshot;
- newly closed gaps;
- failed tests/regressions and any retractions;
- resource and accuracy movement against the prior baseline;
- the three highest-priority remaining blockers;
- the exact next experiment and expected pass/fail decision.

Never publish a single completion percentage without the individual gate table and critical blockers.

---

## 11. Initial progress dashboard — seed from the 2026-12-05 report

*(Superseded by live source audit in `MEMORY_FABRIC_PROGRESS_TRACKER.md` and `MEMORY_FABRIC_CURRENT_STATE_AUDIT.md`.)*

---

## 12. Decisions the agent must not make silently

Before changing these, write a short design note with alternatives, trade-offs and an experiment:

1. Fabric-native vocabulary/codebook format and learning/initialization algorithm.
2. Whether a memory is represented by append-only code records, Fabric parameters, slot weights, or a hybrid—and how Ember's immutability semantics are preserved.
3. What is counted in the `40–160 B/slot` target, including metadata, provenance, evidence, indexes and codebook amortization.
4. How model-specific interfaces map to a single shared Fabric-native representation.
5. How each architecture's full computational path receives memories (full attention, hybrid attention/DeltaNet, recurrent/SSM, etc.).
6. Multi-model `.asi` section layout and version migration.
7. Which Ember features are in the first Fabric conformance release versus staged follow-on releases.

Do not choose an MLP bridge, token vocabulary, quantizer, KV injection strategy, or storage schema solely because one experiment used it. Preserve working baselines and run comparative ablations.

---

## 13. Source of truth and reading list

### Ember's Diaries — architectural foundation

- Repository: https://github.com/Harboria-Labs/embers-diaries
- Cognitive specification/paper: https://github.com/Harboria-Labs/embers-diaries/blob/main/paper/embers_diaries_paper.md
- README/architecture/status: https://github.com/Harboria-Labs/embers-diaries/blob/main/README.md
- Consolidated research model (FUR/LADC/activation/Pairing boundaries): https://github.com/Harboria-Labs/embers-diaries/blob/main/docs/consolidated-research-model.md
- ELLA checkpoint: https://github.com/Harboria-Labs/embers-diaries/blob/main/docs/ella-v1-checkpoint.md
- Rust FUR and dynamics: `rust/ember_core/src/domain/fur.rs`, `rust/ember_core/src/domain/dynamics.rs`

### Memory Fabric — supplied research baseline

Use the local research files under `/home/ticket/workspaces/memory-fabric/paper/`:

- `MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md`
- `MEMORY_FABRIC_PROGRESS_TRACKER.md`
- `MEMORY_FABRIC_CURRENT_STATE_AUDIT.md`
- `VERIFICATION_CHECKLIST.md`
- `MEMORY_FABRIC_RESEARCH_JOURNAL.md`
- `PHASE_A_INDEPENDENT_AUDIT.md`
- `PHASE_B_NATIVE_NEURAL_READOUT.md`
- `PHASE_B_GENERALIZATION_REPORT.md`
- `PHASE_B_FAIR_COMPARISON.md`
- `PHASE_C_RUMOR_AND_CONTRADICTION.md`
- `PHASE_D_CROSS_FAMILY_MEMORY.md`
- `PHASE_D2_NEURAL_CROSS_FAMILY.md`
- `PHASE_K_DIRECT_KV_INJECTION.md`
- `PHASE_K2_DENSE_KV_INJECTION.md`
- `PHASE_S_COMPRESSION_AND_SCALE.md`
- `PROMOTED_ASI_INVENTORY.md`

---

## 14. The final definition of done

Memory Fabric is not "done" when it can store a vector, compress a slot, retrieve one fact, or translate between two embedding spaces.

The goal is reached when a clean `asi-convert` operation produces a self-contained `.asi` brain with frozen foundation-model weights and an automatically initialized Ember-derived Fabric; Fabric stores and evolves memories in its own compact native codes/weights with complete cognitive history and epistemic safeguards; the model recalls them without an external RAG corpus or memory-text prompt tokens; multiple models can share the same Fabric and collaborate without duplicating memory; and this all remains correct after cold reload, scales within measured resource budgets, and is independently verified on blind and adversarial tests.

**Keep the distinction visible in every report: foundation-model intelligence is frozen; Fabric is the independently evolving neural memory system. One Fabric can serve many models.**
