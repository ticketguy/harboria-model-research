# 13 — Third Experimental Round: Epistemic, Versioned Memory Fabric (Semantics Layer)

**Harboria Labs · Foundational Model Research · Experimental report**  
**Date:** 2026-12-26 · **Status:** Round 3 prototype & measurement; C11; single machine

> **Correction note (added after review).** The semantics tested here — append-only history, supersession, conflict preservation, provenance, source independence, retraction — are already specified and implemented in **Ember Diaries** and the main **Memory Fabric** work. This C11 prototype is therefore a *correctness check / re-implementation*, not new research, and it should not be counted as an original contribution. The novel, architecture-relevant findings of my work are the math probes in rounds 1–2 (write rules under correlated keys, slot/overwrite vs superposition, permutation binding, diffusion and non-normal negative results). The next step should be architecture-level, not memory-semantics-level.

**Question tested.** Rounds 1–2 treated memory as *storage* (capacity, write rules, binding). Round 3 tests the part of Memory Fabric that no other agent's work covers: the **semantics of changing, conflicting and retracted knowledge** — append-only history, supersession, conflict preservation, provenance, source independence (rumour filter), and "as of" time travel. Does an explicit epistemic algebra actually answer questions that a plain overwrite memory cannot? At what cost?

Code: [`experiments/math_probe/src/r6_epistemic_fabric.c`](experiments/math_probe/src/r6_epistemic_fabric.c). Result: [`experiments/math_probe/results/r6_epistemic_fabric.json`](experiments/math_probe/results/r6_epistemic_fabric.json).

> **Scope note.** No language model, no codebook compression, no Transformer baseline, no copied code. This is a self-contained C11 semantics prototype built from the doc-09 formalisation. It is not a language model and does not claim to be one.

---

## In plain language (read this first)

**The problem.** A normal memory just stores "who has the red key" and **overwrites** the old answer. That works until you need to ask things like: *who said that? do sources disagree? was it true at the time? did someone take it back?* A plain memory has thrown that information away.

**What I built.** A small "epistemic" memory that keeps the full history of what was said (append-only), tracks where each fact came from (provenance), counts **independent** sources (so one person repeating themselves doesn't count as two people agreeing), flags **disputes** instead of averaging them away, and supports **retraction** and **"what was true at time T?"** queries. It answers six query types: current value, as-of value, status (provisional/verified/disputed/disfavoured/unknown), conflict flag, provenance, and history length.

**What happened.** On 300 random streams of 40 events each (about 18,000 queries):
- The epistemic memory answered **all six query types 100% correctly** (verified against a straightforward scan of the event log).
- A plain overwrite memory managed **95%** on "what is it now", but only **48%** on "what was it at time T", **24%** on "what is the status", **86%** on "is it disputed" (mostly because disputes are rare and it always says no), **14%** on "which sources said it", and **15%** on "how many values did it ever have".
- The cost: about **2 KB per stream** (the event log plus a small index) versus 48 bytes for the overwrite table, and about **94 ns vs 27 ns per query**. Tiny in absolute terms, and it buys questions the overwrite memory simply cannot answer.
- The "common sense" checks pass: two reports from the **same** source stay *provisional*; a second **independent** source makes it *verified*; an opposing source makes it *disputed*; retracting the denial returns it to *verified*; retracting the independent source returns it to *provisional*.

**What it means.** The semantics from doc 09 are implementable, cheap, and behave correctly. This is the first code-level evidence for Memory Fabric's Ember-style semantics. It is a semantics layer, not yet a neural layer — the next step is to let a small learned model **write** into this fabric from raw token inputs (no hand-coded parser), and to measure whether it can learn to use the epistemic states.

**Caveat.** The "100% accuracy" is against a direct-scan specification of the same semantics — it shows the incremental index matches the spec, not that the semantics are the only reasonable choice. The overwrite baseline is deliberately simple. Single machine, synthetic data.

---

## 1. What was built

`r6_epistemic_fabric.c` implements:

- **Event log (append-only):** each event is `(time, slot, object, polarity, source, kind, target)` where `kind` is assert, deny, or retract. Events are never deleted; a retraction marks an earlier event inactive.
- **Supersession:** for a functional relation `(subject, relation)`, the latest active assertion is the current value; older values remain queryable via `AS_OF`.
- **Source independence (rumour filter):** counts are per-source, and a claim is only "verified" when **two distinct sources** support it. Duplicate reports from the same source count once.
- **Conflict preservation (paraconsistent / bilattice status):** `DISPUTED` when both positive and negative evidence are active — never averaged into a number.
- **Provenance:** a bitmask of active supporting sources per claim.
- **As-of queries:** an event is active at time `t` if no retraction targeting it happened by `t`; retractions after `t` do not affect the historical answer.
- **History:** the bitmask of objects ever asserted for a slot.

Status algebra (the bilattice-like part):

| Positive sources | Negative sources | Status |
|---:|---:|---|
| ≥1 | ≥1 | **disputed** |
| ≥2 | 0 | **verified** |
| 1 | 0 | **provisional** |
| 0 | ≥1 | **disfavoured** |
| 0 | 0 | **unknown** |

## 2. Experiment

300 trials × 40 events per stream × 60 queries per trial (≈ 18,000 queries). Slots: 6 `(subject, relation)` pairs; objects: 4; sources: 4. Event mix: 35% new assertion (a "move"), 15% corroborate current object, 15% deny current object, 15% retract an earlier event, 20% duplicate an earlier report from the same source.

Reference semantics: a direct scan of the event log (`latest_assert_ref`, `claim_status_ref`, `is_active_at`). The Fabric incremental index must reproduce it. Baseline: a plain overwrite table (last write wins; no history, no status, no provenance, no retraction).

## 3. Results

| Query type | Fabric accuracy | Overwrite accuracy | Queries |
|---|---:|---:|---:|
| CURRENT | 1.000 | 0.952 | 2,963 |
| AS_OF | 1.000 | 0.479 | 3,066 |
| STATUS | 1.000 | 0.244 | 2,982 |
| CONFLICT | 1.000 | 0.862 | 3,003 |
| PROVENANCE | 1.000 | 0.135 | 3,053 |
| HISTORY | 1.000 | 0.149 | 2,933 |

- **Memory:** Fabric 1,996 bytes per stream (event log + index) vs 48 bytes for the overwrite table.
- **Latency:** Fabric 94 ns/query vs 27 ns/query for the overwrite table.

**Semantic walkthrough (deterministic):**

| Step | Event | Expected status | Observed |
|---|---|---|---|
| 1 | source 0 asserts P | provisional | provisional |
| 2 | source 0 asserts P again (duplicate) | provisional | provisional |
| 3 | source 1 asserts P | verified | verified |
| 4 | source 2 denies P | disputed | disputed |
| 5 | retract the denial | verified | verified |
| 6 | retract source 1's support | provisional | provisional |

## 4. What it shows — and what it does not

**Shows.**
- The Ember-style semantics (append-only, supersession, conflict preservation, provenance, source independence, retraction, as-of) can be implemented in a few hundred lines of C11 and run at ~100 ns per query.
- These questions are *not* answerable by a plain overwrite memory; the information has to be kept somewhere (event log + index) and it costs ~2 KB per 40-event stream here.
- Source independence is a first-class operation: duplicate reports do not promote a claim to verified.
- Retraction is cleanly reversible: removing a denial restores verified; removing corroboration drops back to provisional.

**Does not show.**
- It is not yet a *neural* memory: the events are structured records, not learned from text.
- It does not learn the semantics from data; the status algebra is specified by hand (from doc 09).
- The 1.000 accuracy is against a reference scan of the same semantics — a correctness check of the index, not evidence that the semantics are the best possible.
- No compression, no codebook, no LADC/FUR/Pairing dynamics in this round (those are next).
- Overwrite baseline is intentionally simple; a smarter baseline would do better on some queries.

## 5. Next (round 4 candidates)

1. **Learn the event encoder:** a tiny neural net maps token sequences to `(slot, object, polarity, source)` events, trained by backprop in C11; wire it into the Fabric; measure end-to-end QA on small stories with contradictions and retractions.
2. **LADC/FUR:** add activation decay + reinforcement (use-based usefulness) on claims; test whether recency/importance ranking improves retrieval ordering on a stream.
3. **Pairing:** typed directed relations between claims (supports / contradicts / requires / alternative) and a small multi-hop query test.
4. **Bilinear conflict resolution:** replace the hand status algebra with a small learned readout over evidence features; compare accuracy/calibration with the symbolic rule.
5. **Compression:** measure bytes/slot of the event log with a compact binary encoding; compare with the programme's G2 target (~40–160 B/slot).

---

## Reproducing

```bash
cd experiments/math_probe
gcc -O3 -march=native -o results/r6_epistemic_fabric src/r6_epistemic_fabric.c -lm
./results/r6_epistemic_fabric
```
