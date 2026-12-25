# Memory Fabric Research Summary (Plain-English Overview)

> **Purpose:** A short, plain-English summary of what worked, what didn't work yet, and what comes next.  
> **Isolation Note:** All Memory Fabric docs live in `/home/ticket/workspaces/memory-fabric/paper/`. `/home/ticket/workspaces/lila/` and `/home/ticket/workspaces/memory-fabric/embers-diaries/` remain **100% untouched**.

---

## 1. What Worked (Verified End-to-End)
- **14.94× Smaller Slots (`6.59 KB`) + `95.8%` Exact Top-1 at `1,000,000` Slots (Track A + S2):**
  - Shrunk slots from `98,512 B` → **`6,592 B`** (`q4_0` + compact metadata). `fp64`, `q8_0`, and `q4_0` all passed `NB-01..10` (`0.000` leak, `0.000` cold reload diff).
  - On **100/100 fresh blind questions** (`1,000` distractors), `q4_0` matched `fp64` on search (`62/100` top-1, `82/100` vs `81/100` top-5) while searching **`6.7×` faster (`0.82 ms` vs `5.49 ms`)**, and scored `48/100` vs `52/100` (`fp64`).
  - With `-mpopcnt` + a **2-bit `Sieve` key sketch (`256 MB` RAM)** + `O_DIRECT` top-`K` SSD fetch, **`1,000,000` slots (`6.592 GB`)** hit **`21/24` exact top-1 at `K=32` (`114.4 ms`)** and **`23/24` (`95.8%`) at `K=128` (`171.4 ms`)** with `0` swaps and `0` major faults.
- **Pure Neural-Math Cross-Family Memory — `0` Plain Text Stored (Experiment D2):**
  - Between `Qwen3.5-0.8B` (hybrid DeltaNet+GQA) and `Qwen3-0.6B` (dense GQA), translating raw neural vectors via `ASIP0001`-style Ridge bridges (`0` plain text stored, `0` memory text tokens) gave **`3/8` exact + `4/8` near-exact (`7/8` concept transfer)** on `Qwen3 → Qwen3.5` (`0/8` no-mem, `0/8` wrong-slot) and **`3/8` exact** on `Qwen3.5 → Qwen3`.
- **Pre-RoPE Direct Attention-Cache Injection (`4.8×–13.9×` Speedup, Phase K & K2):**
  - Bit-exact same-position cache replay (`max_logit_diff = 0`) on both `Qwen3.5` (6 attn layers) and `Qwen3-0.6B` (all 28 attn layers). On `Qwen3-0.6B` with shared-prefix capture (`K2-B`), `direct_kv` ran **`3.2×–6.4×` faster** than `text_rag` (`1.57 s` vs `5.07 s` at `K=20`; `4.66 s` vs `29.99 s` at `K=50`) and answered **`2/8`** at `K=10, 20`.
- **Phase A Persistence (`ASIMF002` + `0x0A`) & Phase C Epistemic Gates (`RM-04` Rumor Filter & `RM-05` Contradiction Detector `F1=1.000`):** All verified and passing.

## 2. What Still Needs Solving (Honest Gaps)
- **Multi-Block Direct KV Accuracy (`2/8` vs `text_rag` `7/8` at `K=10, 20`):** Even on pure full-attention `Qwen3-0.6B` with shared-prefix capture, pasting 10–50 independently captured KV blocks causes attention interference (`2/8` at `K=10, 20`; `0/8` at `K=50`) vs full prefill (`text_rag` `7/8` / `6/8`).
- **Distant Cross-Family Linear Bridges (`Qwen3.5 ↔ TinyLlama`, `0/8` exact):** A single linear Ridge matrix (`val_cos = 0.35–0.49`) is too noisy across totally different architectures and hidden sizes (`1024 ↔ 2048`), requiring a 2-layer MLP bridge (`ASIP0001` MLP) or shared codebook.

## 3. Document Index
- [`PHASE_S_COMPRESSION_AND_SCALE.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_S_COMPRESSION_AND_SCALE.md) · [`PHASE_K_DIRECT_KV_INJECTION.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_K_DIRECT_KV_INJECTION.md) · [`PHASE_K2_DENSE_KV_INJECTION.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_K2_DENSE_KV_INJECTION.md) · [`PHASE_D_CROSS_FAMILY_MEMORY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_D_CROSS_FAMILY_MEMORY.md) · [`PHASE_D2_NEURAL_CROSS_FAMILY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PHASE_D2_NEURAL_CROSS_FAMILY.md)
- [`PROMOTED_ASI_INVENTORY.md`](file:///home/ticket/workspaces/memory-fabric/paper/PROMOTED_ASI_INVENTORY.md) · [`VERIFICATION_CHECKLIST.md`](file:///home/ticket/workspaces/memory-fabric/paper/VERIFICATION_CHECKLIST.md) · [`MEMORY_FABRIC_RESEARCH_JOURNAL.md`](file:///home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_RESEARCH_JOURNAL.md)
