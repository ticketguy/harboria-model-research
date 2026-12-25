# Architectural Audit: Real-Model Memory Fabric Experiments (`Qwen3.5-0.8B` + Compiled C11/C++20 Engine)

> **Audit Purpose:** Answer the central architectural question directly from source code, binary `.asi` layouts, and raw experimental outputs—without feature development, threshold tuning, or inflated completion estimates:
> **Have we transformed Ember's memory architecture into a native, weight-space computational system, or have we built a compiled vector/array memory engine that accepts neural embeddings, persists state in `.asi` files, and feeds retrieved text back into an LLM's context window?**

---

## Executive Verdict

**Honest Classification:** Today's staged system is a **high-speed compiled C11/C++20 vector-and-tensor memory engine (`AsiMfContext`) paired with a text-prompt RAG bridge**, **NOT** yet a pure neural-weight-space memory runtime.

Specifically:
1. **What IS genuine:**
   - The system extracts real `1024`-D hidden representations from frozen `Qwen3.5-0.8B` (`layer 22`, `role=2` `ffn_in`), stores `(K, V)` and `(K_fail, V_fail)` as contiguous `float64` arrays in C11, enforces pre-softmax $-\infty$ room/scope/time/supersession masks in C11, runs real C11 `LADC`, `FUR`, `S-ELLA-Stream`, `TR-CE`, `CSR`, and `H-MoP-LTM` kernels, and packs/reloads page-aligned `.asi` v2 binary cartridges with CRC-64 and SHA-256 verification.
   - Both real `.asi` model files remained **bit-for-bit frozen** ($\theta' \equiv \theta$, $\phi' \equiv \phi$).
2. **What is NOT yet neural weight-space execution:**
   - **Answers are still generated via text-prompt RAG, not `V`-vector readout:** In both `eval_real_qwen35_memory_fabric.cpp` and `run_live_brain_memory_runtime.cpp`, `asi_mf_recall` is passed `out_v_blend = nullptr` (`RM-02`..`RM-09`, `M1-01`..`M2-02`). Memory Fabric returns integer `slot_id`s; C++ looks up the original plain-text `std::string` (`facts[idx].text` / `rt.slots[sid].text`) and injects it into the ChatML prompt! The `V` matrix (`1024`-D) is stored, hashed, and serialized, **but `V` is never decoded or injected into Qwen's residual stream (`lila_asi_eval_embd`)**.
   - **Control & epistemic state lives in parallel scalar arrays, not weight projections:** `slot_flags`, `slot_room`, `slot_scope`, `decay_rate`, `fur_U`, `ella_status`, etc. are structured C11 parallel arrays (`struct AsiMfContext`)—a compiled typed columnar/vector store—rather than neural weights.
   - **Silent `.asi` persistence gaps exist in `memory_fabric_core.c`:** Inspecting `asi_mf_pack_asi_v2` (lines 1496–1667) and `asi_mf_load_asi_v2` (lines 1669–1839) proves that **`csr_row_ptr/col_idx/vals`, `ltm_centroids/ltm_W`, `ella_cov/ella_pos_mass/ella_neg_mass/ella_lambda_max`, `fur_P/fur_N_eff/fur_W/fur_last_actor`, and `fail_room/fail_scope` are NOT serialized** into `.asi`! Only `(K, V)`, `(K_fail, V_fail, fail_severity)`, scalar metadata arrays, `ladc_heat`, `ella_status`, `ella_r_eff`, and `fur_U`/`fur_credit_bias` are saved.
   - **Cross-brain transfer was accidentally aided by near-identical sibling models:** `Brain A` (`v26_r4`) and `Brain B` (`trained`) are two checkpoints of the **same** `Qwen3.5-0.8B` architecture whose mean-centered `1024`-D embeddings already had **`cos = 0.9555`**. That does **not** prove general cross-architecture ACNA transfer between unrelated models.
   - **Previous assessment contradictions & unsupported estimates retracted:** The earlier `"80–85% complete"` estimate and the contradictory claim about deterministic hash embeddings vs. real Qwen embeddings are formally retracted in Section 3 below.

---

## 1. Eight-Area Technical Verification Table

| Audit Area | Verified Code / Binary Reality | Honest Classification |
| :--- | :--- | :--- |
| **1. Representation Extraction** | `calib_hook_cb` (`eval_real_qwen35_memory_fabric.cpp` L143–163, `run_live_brain_memory_runtime.cpp` L143–160) hooks `asi_arch.c` L5309 (`layer_idx = n_layers - 2 = 22`, `role = 2` `ffn_in`, `[B, 1024]`). Token states are **uniformly mean-pooled** across `0..B-1`, L2-normalized (`embed_raw`), then **corpus mean-centered** (`v - mu`, re-normalized) using an 8–12 sentence anchor mean `mu`. Measured anisotropy: `mean_raw_cos = 0.7401` → `mean_centered_cos = -0.0903`. | **VERIFIED REAL NEURAL INPUT**, but mean-pooling dilutes 1-token factual differences (`RM-05`, `M1-06`). |
| **2. Memory Residency** | **1024-D float64 `(K, V)` and `(K_fail, V_fail)`** live in C11 heap arrays inside `AsiMfContext` (`memory_fabric_core.c` L238–275). **All text strings** (`facts[].text`, `rt.slots[].text`, `failure_texts[]`) live in C++ `std::string` vectors in the host harness (`run_live_brain_memory_runtime.cpp` L258–272). `V` is set equal to `K` (`embed(text)`) and `out_v_blend` is passed as `NULL`. | **HYBRID:** Vector keys & metadata in C11 arrays; actual semantic content read by the LLM is **plain text strings in C++**. |
| **3. Mathematical Operators** | • **Recall (`asi_mf_recall`, L586–766):** Linear scan `cosine_f64(q_vec, K[i])`, pre-softmax `-\infty` masks (room, scope, conflict, bitemporal, gamma, superseded/deprecated), Ebbinghaus bias, LADC heat bias, FUR bias, Failure inhibition.<br>• **LADC (`asi_mf_ladc_step`, L805–884):** Median/MAD EVT calibration + analytical heat ODE.<br>• **FUR (`asi_mf_fur_update`, L910–969):** Beta-Binomial utility + channel firewall.<br>• **`S-ELLA-Stream` (`asi_mf_ella_spectral_step`, L971–1074):** Rank-1 covariance `C[16x16]` (`kd = min(d_k, 16)`), `eff_inc = 1/(1+q)^2`. **Note:** `eval_real` passed `64`-D (causing modulo `i % 16` folding!); `run_live` fixed this to `16`-D, yet `12x` real paraphrases STILL reached `p_m = 3.073 > 2.0` (`M1-05`).<br>• **`TR-CE` (`asi_mf_trce_conflict`, L1091–1147):** Cosine/subspace residual energy. Failed on real mean-pooled Qwen vectors (`contra=0.052–0.060` < `elab=0.185–0.192`) because mean-pooling hides 1-word entity/value swaps.<br>• **CSR Pairing (`asi_mf_csr_pairing_select`, L1184–1298):** Operates over `csr_row_ptr/col_idx/vals` + `B_pair` + SHA-256 tie-break + token budget. | **COMPILED C11 OPERATORS ACTIVE**, but `S-ELLA-Stream` (`RM-04`/`M1-05`) and `TR-CE` (`RM-05`/`M1-06`) **failed** their real-LLM semantic tests. |
| **4. Persistence (`.asi` Binary)** | Byte-level audit of `qwen35_memory_bank.asi` (`229,376 B`, `n_slots=12`) and `shared_memory.asi` (`163,840 B`, `n_slots=8`):<br>• Header `0x41534921` v2, 4 KiB page-aligned sections `0x01` (`96 B`), `0x03` (`ASIMF001`, `214,968 B` / `148,840 B`), `0x08` (`32 B`), all CRC-64 & SHA-256 verified.<br>• **Exact payload composition:** In `qwen35_memory_bank.asi`, `212,992 B` (`99.08%` of Section `0x03`) is raw `float64` `K`, `V`, `K_fail`, `V_fail`, and `1,976 B` is header + per-slot scalar arrays.<br>• **Critical Omission Found:** `asi_mf_pack_asi_v2` / `load_asi_v2` do **NOT** save/load `csr_*`, `ltm_*`, `ella_cov`, `ella_pos_mass`/`neg_mass`, `fur_P`/`N_eff`, or `fail_room`/`fail_scope` (even though `mf_hdr.csr_nnz=1` and `n_ltm_leaves=1` are written in the header!). | **DENSE TENSOR + COLUMNAR BINARY CARTRIDGE**, with **incomplete state serialization** (CSR, H-MoP-LTM, ELLA `C`, and `fail_room` are dropped on `.asi` reload). |
| **5. Cross-Brain Transfer** | `Brain A` (`v26_r4`) and `Brain B` (`trained`) are both `24`-layer `1024`-D `Qwen3.5-0.8B` models sharing high native cosine (**`B<->A_cos = 0.9555`**). `dir_top1=3` matched `tr_top1=3`. Also `asi_mf_multi_brain_orchestrate` (`L1380–1419`) used `64`-D JL projections + identity `brain_W`, not learned heterogeneous-architecture transport. | **LIMITED EVIDENCE:** Proves persistence & shared-basis sibling transfer, **not** heterogeneous cross-model ACNA transfer. |
| **6. Evidence Independence** | `S-ELLA-Stream` treats distinct linguistic phrasing (`x_i`) with `eff_inc = 1/(1+q)^2` as partial independent dimensions. On 12 English paraphrases of *one* rumor, directional spread let `p_m` climb to `3.314` (`RM-04`) and `3.073` (`M1-05`), crossing corroboration without a second source. | **UNSOLVED FOR REAL ENGLISH:** Linguistic variation $\neq$ source/attestation independence. |
| **7. Contradiction Detection** | `TR-CE` measures global vector angle after optional linear subspace subtraction. `"Primary DB is PostgreSQL 16"` vs `"MongoDB 7"` yielded `0.052` (`RM-05`) / `0.060` (`M1-06`), below compatible elaborations (`0.185` / `0.192`). Qwen3.5 itself spotted the contradiction when reading text, showing proposition/entity-relation-value structure is missing from the vector representation. | **UNSOLVED IN VECTOR SPACE:** Needs proposition / `(entity, relation, value, polarity, time)` decomposition. |
| **8. Runtime Integration** | All C11/C++20 Memory Fabric code and both real-model benchmarks sit isolated in `/home/ticket/workspaces/memory-fabric/staging/`. Production `/home/ticket/workspaces/lila/` (`lila-asi-cli`, `asi_orchestrator.c`, Python `core/`) has **zero** integration with `memory_fabric_core.c` and was never modified. | **STAGED ONLY:** Runs via staging test binaries; **not** integrated into `lila/`. |

---

## 2. Exact Reproducibility Metadata & Binary Cartridge Layout

### Source Revisions & File Digests (`staging/` & `embers-diaries/`)
- **`embers-diaries` Git Revision:** `0a00371` (`dirty_lines = 0`, 100% unmodified)
- **`lila/`:** Unmodified (`0` files edited; `.asi` models opened read-only)
- **Staged Source Files (`/home/ticket/workspaces/memory-fabric/staging/`):**
  - `memory_fabric_core.h`: `437` lines, `12,010` bytes, `sha256=ea2e702c929ab366`
  - `memory_fabric_core.c`: `1,867` lines, `64,452` bytes, `sha256=2073757d8e1485c7`
  - `memory_fabric_runtime.h`: `80` lines, `2,711` bytes, `sha256=4b0e7d8dcd57c018`
  - `memory_fabric_runtime.cpp`: `699` lines, `24,392` bytes, `sha256=75e101534d7eed06`
  - `eval_real_qwen35_memory_fabric.cpp`: `880` lines, `48,044` bytes, `sha256=bb24ac03d7f78217`
  - `run_live_brain_memory_runtime.cpp`: `902` lines, `50,190` bytes, `sha256=80b13732467e7ff4`

### Frozen Model Digests (Verified Identical Pre- and Post-Run)
- **Brain A (`/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi`):**
  `515,235,840` bytes · `sha256=8ffd8b75418b4fcd...` · `Identity SHA192=b80edfdcfa30fbcd82799f98a8f54e35e37b63d918b5e523`
- **Brain B (`/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi`):**
  `626,794,496` bytes · `sha256=2321804bb67ebcfe...` · `Identity SHA192=cd7e02a70e3a679c97ed897e8e4134465e72e4622a78fb69`

### Exact `.asi` Cartridge Byte Layouts Inspected
1. **`/tmp/ember-mf-real-eval/qwen35_memory_bank.asi`** (`229,376` bytes, `sha256=3d706b8b43a7e20e`):
   - `AsiMfV2Header`: `magic=0x41534921`, `version=2`, `n_sections=3`, `id=cd8882565ec23d1b26f45f1c`
   - `Section[0]` (`0x01` `MODEL_CONFIG`): `offset=4096`, `size=96`, `crc64=0x1eaf42ddae44c857`
   - `Section[1]` (`0x03` `MEMORY_FABRIC`): `offset=8192`, `size=214,968`, `crc64=0xbe555b01f2e479cf`
     - `ASIMF001` header: `d_k=1024`, `d_v=1024`, `d_ctx=64`, `cap=256`, `n_slots=12`, `n_fail=1`, `csr_nnz=1`, `ella_kd=32`, `cseq=50`, `bank_sha256=cd8882565ec23d1b`
     - Dense `float64` tensors: `K` (`98,304 B`) + `V` (`98,304 B`) + `K_fail` (`8,192 B`) + `V_fail` (`8,192 B`) = `212,992 B` (`99.08%` of section); remaining `1,976 B` = header + per-slot scalar arrays.
   - `Section[2]` (`0x08` `METADATA`): `offset=225280`, `size=32`, `crc64=0x7fe454036e7d26b3`
2. **`/tmp/ember-mf-live-runtime/shared_memory.asi`** (`163,840` bytes, `sha256=40f047be7b8e5864`):
   - `Section[1]` (`0x03` `MEMORY_FABRIC`): `offset=8192`, `size=148,840`, `n_slots=8`, `n_fail=1`, `csr_nnz=1`, `n_ltm=1`, `cseq=41`, `bank_sha256=6c3a65af8d362d4f`
   - Dense `float64` tensors: `K` (`65,536 B`) + `V` (`65,536 B`) + `K_fail` (`8,192 B`) + `V_fail` (`8,192 B`) = `147,456 B`; remaining `1,384 B` = header + per-slot scalar arrays.

### Experiment Artifacts & Results
- **Experiment 1 (`eval_real_qwen35_memory_fabric.cpp`):** `7/9 PASS` in `213.65s` ([REAL_MODEL_EVAL_RESULTS.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/REAL_MODEL_EVAL_RESULTS.json), [REAL_MODEL_EVAL_REPORT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/REAL_MODEL_EVAL_REPORT.md)) — failures: `RM-04` (`S-ELLA-Stream` `12x` rumor flood), `RM-05` (`TR-CE` real contradictions).
- **Experiment 2 (`run_live_brain_memory_runtime.cpp`):** `7/12 PASS` in `171.00s` ([LIVE_BRAIN_MEMORY_RESULTS.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/LIVE_BRAIN_MEMORY_RESULTS.json), [LIVE_BRAIN_MEMORY_REPORT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/staging/LIVE_BRAIN_MEMORY_REPORT.md)) — failures: `M1-05` (`S-ELLA` `12x` rumor `3.073 > 2.0`), `M1-06` (`TR-CE` `0.060 < 0.192` + `both=false`), `M1-08` (post-reload generation `"192"`), `M2-03` (`Brain_conflict=0.097`), `M2-04` (`domains=10/15` post-reload).

---

## 3. Claims Correction Register

| Prior Claim | Why It Was Inaccurate / Incomplete | Corrected Statement |
| :--- | :--- | :--- |
| *"~80–85% complete"* | Unsupported heuristic percentage without a defined capability/architecture coverage rubric. | **Retracted.** Do not report an aggregate completion percentage; track each subsystem separately across representation, math validity on real LLMs, persistence completeness, and runtime integration. |
| *"Right now the compiled Memory Fabric runs on deterministic hash embeddings. We haven't yet proven it with a real live LLM."* (contradicted by adjacent real-Qwen section) | Leftover phrasing from before the real-Qwen experiment was run. | **Corrected.** Clearly separate: (1) earlier `18/18`, `108/108`, and `100k` benchmarks using deterministic hash embeddings; (2) the new isolated `Qwen3.5-0.8B` runs (`7/9` and `7/12`) using real `1024`-D hidden states + text-context RAG; (3) pure weight-space `V` readout (not yet implemented); and (4) production `lila/` integration (not started). |
| *"23/23 subsystems, 18/18 differential tests, and 108/108 Lila tests prove complete Ember parity."* | Behavioral/hash-embedding tests do not prove semantic validity on real LLM representations or full `.asi` serialization of all structures. | **Qualified.** Behavioral/hash-embedding invariants pass in staging, whereas real-LLM `S-ELLA-Stream` independence, `TR-CE` proposition conflict detection, `V`-space readout without text RAG, and `.asi` serialization of CSR/`H-MoP-LTM`/`ella_cov` remain open architectural gaps. |
