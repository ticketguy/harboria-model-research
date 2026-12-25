# `G2` — Fabric-Native Compact Codebook Design Note

**Status:** Design Note (Section 12 Decision Gate for `G2` / `B-001`)  
**Companion:** [MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/MEMORY_FABRIC_GOAL_AND_VERIFICATION_BOOK.md) · [PHASE_S_COMPRESSION_AND_SCALE.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/memory-fabric/paper/PHASE_S_COMPRESSION_AND_SCALE.md)

---

## 1. Purpose & Non-Negotiable Constraints

Current `q4_0` compression (`6,592 B/slot`, `14.94×` shrink vs `fp64`) proved that aggressive quantization preserves `Sieve` retrieval (`62/100` top-1, `82/100` top-5) and `48/100` blind QA (`52/100` `fp64`), while scaling to `1,000,000` cold slots (`95.8%` @ `K=128`).

However, `6,592 B/slot` still stores **continuous dense traces** (`16 × 1024`-D vectors) plus an external `4.01 MB` `ASIBRG01` ridge bridge. The `G2` north-star target is **`~40–160 B/slot`** in a **model-independent Fabric-native codebook/vocabulary**, with **zero UTF-8 prose stored** and **zero memory text tokens injected** at recall time.

---

## 2. Full Byte Accounting (`q4_0` Today vs. `~40–160 B/slot` Target)

| Component | `fp64` Baseline | `q4_0` Today (Cold Bank) | `G2` Target (`~40–160 B/slot`) |
|---|---:|---:|---:|
| **Key representation** | `8,192 B` (`1024 × f64`) | `576 B` (`q4_0`) | `16–32 B` (codebook IDs / residual) |
| **Value payload** | `81,920 B` (`10,240 × f64`) | `5,760 B` (`q4_0`) | `16–64 B` (discrete codes + literal pack) |
| **Header / provenance / epistemic / lifecycle** | `~8,400 B` (`slot_meta` + `ella_cov`) | `256 B` (cold record header) | `24–64 B` (compact flags, hashes/IDs, timestamps, lifecycle) |
| **Total On-Disk / Slot** | **`98,512 B`** | **`6,592 B`** | **`~56–160 B/slot`** |
| **In-RAM Search Index / Slot** | `8,192 B` (`K`) | `256 B` (`2bit_popcnt`) + `28 B` gate | `16–64 B` (codebook/2-bit sketch) |
| **1,000 slots (total bank + index)** | `~98.5 MB` | `~6.6 MB` (+`4.01 MB` bridge) | `~0.16 MB` (+shared codebook) |
| **10,000 slots** | `~985 MB` | `~65.9 MB` | `~1.6 MB` (+shared codebook) |
| **100,000 slots** | `~9.85 GB` | `~659 MB` | `~16 MB` (+shared codebook) |
| **1,000,000 slots** | `~98.5 GB` | **`6.592 GB`** (`280 MB` RAM) | **`~56–160 MB`** (fits wholly in RAM!) |

> **Amortized Codebook/Adapter Cost:** A shared `4 MB` codebook + adapter table amortizes to `4,096 B/slot` at `1k`, `409 B/slot` at `10k`, `41 B/slot` at `100k`, and **`4.1 B/slot` at `1M` slots**.

---

## 3. Candidate Architectures & Trade-Offs

### Candidate C1 — Residual Product Quantization (`RVQ` / `PQ`) in Canonical Space
- **How it works:** Split the canonical `1024`-D key and `16 × 1024`-D value trace into `M` subspaces (e.g., `M = 32` or `64` subvectors), each quantized to an `8`-bit or `10`-bit learned centroid ID (`32–80 B/slot`).
- **Pros:** Purely continuous-to-discrete neural compression; drop-in compatible with `asi_mf_recall` and `lila_asi_eval_embd`; zero symbolic parser needed.
- **Cons:** Exact alphanumeric identifiers (`ZIRCON-7429`, `6432`) suffer high distortion under pure `PQ` unless `M` is large (`>= 128 B/slot`).

### Candidate C2 — Factored Entity–Relation–Value Codebook + Compact Literal Pack (Recommended First Test)
- **How it works:** Separate a memory slot into:
  1. **Concept / Relation IDs (`12–24 B`):** `4–8` `uint16`/`uint32` IDs from Fabric's model-independent concept codebook (derived from canonical embeddings, NOT any LLM's BPE vocabulary).
  2. **Typed Exact-Value Pack (`8–32 B`):** Compact binary encoding for exact identifiers, ports, numbers, dates, and hashes (e.g., IEEE-754/varint integers, packed uppercase-alphanumeric 6-bit codes, `uint64` timestamps)—**zero UTF-8 prose**.
  3. **Neural Semantic Residual (`16–32 B`):** Compact `PQ` residual vector for soft paraphrase/context cues + `24 B` cognitive/epistemic header (room, scope, lifecycle, ELLA status, FUR/LADC scalars, supersession link).
- **Pros:** Hits **`~60–112 B/slot`** while **eliminating identifier/number corruption** (`AMBER-7193` vs `9183`, `14` vs `140`). Preserves provenance, conflicts, and bitemporal validity cleanly.
- **Cons:** Requires a deterministic model-agnostic encoder/decoder (`FabricEncoder` / `FabricDecoder` -> Layer-0 or internal state) at write/read boundaries.

### Candidate C3 — Learned Discrete `VQ-VAE` / `ASIP0001` Codec
- **How it works:** Train a discrete `VQ-VAE` bottleneck (`8–16` codebook tokens × `12` bits = `12–24 B/slot`) paired with per-model `ASIP0001` read/write adapters.
- **Pros:** Smallest theoretical payload (`~40–64 B/slot`).
- **Cons:** High overfitting risk on small calibration sets (same pitfall noted for MLP bridges on `3,400` pairs) and weak exact-digit preservation without a literal bypass.

---

## 4. Falsifiable `G2-VER-01` Ablation Protocol (Before Any Code Change)

1. **Dataset:** `100` fresh disjoint held-out facts (`no_mem = 0` verified across identifiers, ports, names, cities, dates, and conflicts).
2. **Baselines compared head-to-head on identical search & scoring:**
   - `fp64` (`98,512 B/slot`), `q4_0` (`6,592 B/slot`), **C1 (`RVQ/PQ`)**, and **C2 (Factored Codebook + Literal Pack)**.
3. **Pass Criteria:**
   - Total persistent cost `<= 160 B/slot` (excluding amortized shared codebook, reported separately at `1k..1M`).
   - `0` UTF-8 prose strings stored; `0` memory text tokens injected into prompt.
   - Strict word-boundary exact-match accuracy **>= `q4_0` (`48/100`)** with **lower identifier/number corruption rate** and **`0.000` cold-reload drift** (`bank_sha256` exact match).
