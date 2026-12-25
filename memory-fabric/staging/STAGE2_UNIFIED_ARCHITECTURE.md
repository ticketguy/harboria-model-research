# Stage 2 — Unified Weight-Space & Control-Plane Architecture (`Memory Fabric -> Native ASI`)

> **Objective:** Eliminate scattered Python dictionaries on Ember memory hot paths without absurdly cramming deterministic infrastructure (SHA-256 seals, WAL, ACLs, Sessions, Quotas) into dense matrices. Every one of the **23** Ember Layer-1 subsystems is assigned its mathematically sound Layer-2 representation inside `/home/ticket/workspaces/memory-fabric/staging/`.

---

## 1. Architectural Separation Principle

| Layer | Purpose | Backing Representation | Examples |
| :--- | :--- | :--- | :--- |
| **1. Weight-Resident Dense Banks** | Continuous similarity, recall, inhibition, consolidation projection | Page-aligned contiguous `float64` tensors inside `.asi` Section `0x03` (`ASI_SEC_MEMORY_FABRIC`) | Key/Value banks `(K, V)`, Failure bank `(K_fail, V_fail)`, `H-MoP-LTM` centroids + leaf Ridge projectors, Episode centroids `K_ep`, Conflict subspaces `(U_subj_k, U_topic_v)` |
| **2. Sparse CSR Mathematical Operators** | $1\text{M} \to 100\text{B}$ scalable graph, pairing, and lexical retrieval | Contiguous CSR (`row_ptr`, `col_idx`, `val`, `edge_type`) + sparse TF matrix | Contextual Pairing Matrix `P_C` + Feedback v2 pair state `S_C^(r)`, GraphIndex bidirectional adjacency (`A_out`, `A_in`), FullTextIndex BM25 term-doc CSR |
| **3. Contiguous Parallel Auxiliary State Tensors** | Per-slot states evaluated by vectorized C11 kernels | Parallel fixed-stride typed arrays indexed by `slot_id` (`0..N-1`) | `slot_flags`, `slot_room`, `slot_scope`, `slot_type`, `slot_stage`, `gamma_gate`, `confidence`, `decay_rate`, `access_count`, `created_at_ns`, `valid_from_ns`, `valid_until_ns`, `last_accessed_ns`, `fur_tensor` (`P, N_eff, U, W, credit_bias`), `ladc_state` (`H, active`), `ella_cov` (`C_2, lambda_max, r_eff, status`), `slot_sha256`, `parent_sha256` |
| **4. Deterministic Control Plane** | Security, durability, identity, budgets, auditability | Native file/lock/crypto routines (`SHA-256`, `CRC-64`, `fsync`, CAS, `QuotaGuard`) + API boundary | `wal.jsonl` + `.ember`/`.asi` atomic writes, `quota.rs`-equivalent admission, CAS `expected_cas_epoch`, `AgentRegistry`, `NamespaceACL`, `SessionManager`, `DurableRelevanceJournal`, `ContextBuilder` (`4096` tokens, `epistemically_neutral_data`), volatile non-WAL `LobbyV2` |
| **5. Read-Only Native Execution Observation** | Zero-mutation verification across all 15 domains | Fixed-size 128-byte `AsiMfReceipt` ring buffer populated ONLY on genuine C commits/executions | `asi_mf_read_receipts`, `asi_mf_audit_integrity`, `/observe` SSE bridge (`ZERO` synthetic timer loops) |

---

## 2. Exact 23-Subsystem Placement Matrix

1. **Append-only Immutability & SHA-256 Seals:** Slot payloads hashed via real FIPS 180-4 SHA-256 into `slot_sha256[N, 32]` + `parent_sha256[N, 32]`; global `bank_sha256[32]` updated atomically on every commit.
2. **Disk WAL, Atomic Persistence & Byte Quotas:** Deterministic control plane (`wal.jsonl`, `PENDING -> COMMITTED`, `fsync`, symlink-free recursive usage check `usage + reserve + growth <= max_total_bytes`, per-record cap `max_record_bytes`).
3. **CAS & Version Lineage:** Contiguous `supersedes_slot[N]: int32` and `superseded_by[N]: int32` arrays + atomic `cas_epoch` check (`expected_cas_epoch`) at commit time.
4. **Proposals (`gamma = 0 -> 1`):** Unified in-place inside `(K, V)` weighted by `gamma_gate[i] in {0.0, 1.0}` and bit `ASI_MF_SLOT_COMMITTED`; $\gamma_i = 0$ imposes $-\infty$ pre-softmax mask without separate dict storage.
5. **Ebbinghaus Read-Time Decay:** Contiguous arrays `(confidence[N], decay_rate[N], access_count[N], last_accessed_ns[N])` evaluated inline inside `asi_mf_recall` (`log(max(c_min, c_0 * exp(-(decay / (1 + eta*n)) * dt_h)))`).
6. **Bi-Temporal Validity & `MemoryScope`:** Contiguous UTC-ns arrays `(created_at_ns, valid_from_ns, valid_until_ns)` (`INT64_MIN` / `INT64_MAX` open bounds) + `slot_scope[N] in {TASK=0, AGENT=1, LILACORE=2}` checked via pre-softmax $-\infty$ mask.
7. **Rooms & Access Control:** Contiguous `slot_room[N]` masked via bitmask `allowed_room_mask` inside C recall (`-\infty` pre-softmax); ACL policy table sits in Control Plane.
8. **ELLA Evidence & `S-ELLA-Stream` Spectral Independence:** Per-slot dense covariance/Gram block `C_2` (`[ella_k_dim x ella_k_dim]`) + running independent mass `r_eff[N]` + `lambda_max[N]` + discrete `ella_status[N]`. Orthogonal to FUR (zero FUR-to-ELLA write path).
9. **Computed Lifecycle Truth Rule:** Computed strictly from `ella_status[i]` inside read-only summary projection — verified admission confidence cannot promote truth.
10. **FUR Usefulness Tensor:** Contiguous `(fur_P, fur_N_eff, fur_U, fur_W, credit_bias)` per slot, updated vectorized in `asi_mf_fur_update`.
11. **Feedback v2 Split Channels & `RelevanceJournal`:** Channel firewall (`RELEVANCE` vs `CORRECTNESS`) + CAS `(actor, request_id)` journal in Control Plane, feeding `credit_bias` (`bounded_update`) and CSR pair weights `S_C^(r)` (`max(0, s)`), plus exact ODE `asi_mf_activation_step`.
12. **LADC Heat Dynamics & `EVT-Universal`:** Per-room `ladc_heat[R]` (`float64`), analytical ODE update in `asi_mf_ladc_step`, median/MAD EVT score calibration, admission threshold + latent active/latent transfer.
13. **Pairing Matrix (`Sparse CSR P_C`):** Sparse CSR graph (`row_ptr`, `col_idx`, `val`, `edge_type`) + dense bilinear bridge matrix `B_pair` (`[d_ctx x d_k]`), SHA-256 tie-break over `slot_sha256`, and greedy token-budget pack.
14. **3-Stage Consolidation (`Sensory -> STM -> LTM`) & `H-MoP-LTM`:** `slot_stage[N]` (`0,1,2`), non-destructive promotion (`*0.7` / `*0.3` decay multipliers), `ASI_MF_SLOT_REFLECTIVE` exclusion mask, plus hierarchical `H-MoP-LTM` centroids `[n_leaves, d_k]` & leaf Ridge tensors `W_leaves [n_leaves, d_k, d_v]` queried in `asi_mf_hmop_ltm_query`.
15. **Multi-Model Indexing (`Vector`, `Graph`, `Timeline`, `BM25`, `Master`):** Dense `K` matrix (`VectorIndex`), Dual CSR (`GraphIndex`), UTC-ns sorted `created_at_ns` (`TimelineIndex`), Sparse TF-CSR BM25 (`k1=1.2, b=0.75` + `df<=3` rarity boost), Control Plane `MasterIndex` epoch/fingerprint seal.
16. **Context Orientation & `ContextBuilder` (`4096` tokens):** `Orientation` phase + `epistemically_neutral_data` firewall stripping `_status`/`verify_status` and enforcing capacity-neutral `see_epistemic_state` placeholders in Control Plane.
17. **Conflict Detection (`TR-CE`) & Mode Separation:** Subspace projectors `(U_subj_k, U_topic_v)` in weight memory + `asi_mf_trce_conflict` kernel + `ASI_MF_SLOT_CONFLICT_MODE` flag separating conflict slots from normal recall.
18. **Failure Memory Bank (`decay_rate = 0`):** Dedicated weight bank `(K_fail, V_fail)` with invariant `decay_rate == 0.0` applying pre-softmax inhibitory penalty `-alpha * max(0, sim_fail)` inside `asi_mf_recall`.
19. **Episodic Segmentation & Reflection:** Episode boundary segmentation + centroid key bank `K_ep` + read-only non-consolidable `REFLECTIVE` slots (`ASI_MF_SLOT_REFLECTIVE`).
20. **Volatile Lobby V2:** Ephemeral non-WAL ring/channel buffer emitting `ASI_MF_DOM_LOBBY` receipts cleanly without touching durable store state.
21. **Multi-Brain `.asi` Cartridge & Verification Gate:** Exact Lila ASI v2 64B header + 32B section table (`ASI_SEC_MEMORY_FABRIC = 0x03`, `ASI_SEC_PAIRING = 0x10`, rejecting `0x05`), CRC-64 ECMA per section, SHA-256 manifest, and C11 `asi_mf_multi_brain_orchestrate`.
22. **Out-of-Band Physical Integrity Audit:** `asi_mf_audit_integrity` recomputes SHA-256 across committed slots & weight banks in read-only mode (only appending an optional audit receipt to the observation ring).
23. **Verified Observation Telemetry:** `AsiMfReceipt` (128B) circular ring emitting genuine execution receipts for **15/15 domains** to Ember's unmodified `/observe` frontend with strict `state_sha256` zero-mutation guarantees.
