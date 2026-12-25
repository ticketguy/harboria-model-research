# Memory Fabric Handoff (2026-12-04, 22:52)

## 1. Hard rules (read first)
- **Do not touch live ASI.** `/home/ticket/workspaces/lila/` is read-only: no edits, no rebuilds, no git operations. If you need an engine change, copy the engine into `/tmp/ember-mf-*/` and patch the copy, the way `lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/engine_v27/` was done.
- **Do not touch** `/home/ticket/workspaces/memory-fabric/embers-diaries/` (it must show 0 dirty lines).
- **Where work is allowed:** `/home/ticket/workspaces/memory-fabric/staging/`, `/home/ticket/workspaces/memory-fabric/paper/`, `/tmp/ember-mf-*/`, and `/home/ticket/workspaces/outerflow/source/` (for the visualizer only).
- **Checksums that must not change:**
  - `lila/models/lila_qwen35_08b_v26_r4.asi` SHA-256 `8ffd8b75418b4fcd23b33d30c02e69ba772626fa7acd692c16df96e60a3432e6`
  - `lila/source/engine/asi/liblila_asi.so` SHA-256 `cef226681ed2a038dcf7cd50a41abe3c020366474a611110ad845dd82e2c410c`
- **Writing style:** The user wants everything in plain English: write-ups, names and explanations. Use the official feature names: `Sieve` (E03/8B), `Rail` (E05), `Anchor` (E06), `Torrent` (E07), `ChunkWY-16` (8G). The experimental v2.7 names (not promoted) are `Quartz Runner`, `Wafer-Stream`, `Die-Bing` and `ASIG0002`.
- **Honesty:** Never overclaim. Keep promoted, experimental and unproven work clearly separate. Report failures. Do not tune the test after seeing results; confirm on fresh, untouched data.
- **The goal (user's words, paraphrased):** When any model is converted to `.asi`, it gets a neural memory automatically and uses it in normal thinking, with no RAG. If 2 or more models are converted together into one `.asi`, they share one memory and act as one brain: they reason together and hand tasks to whichever model is better at them. This is not a Qwen-only project.
- **Speed shortcuts must not change memory.** Inference shortcuts only make things faster. Memory and weights are separate things, and memory must never be "sieved" or pruned the way weights are.
- **Shell:** The host is Windows PowerShell 5.1. Run Linux commands with `wsl -e bash -lc "..."`, or `-lic` for npm and node. For complex Python or quoting, write a script into a scratch file and run it through `tr -d '\r' | bash`.
- **Machine:** i5-5300U with 2 physical cores (4 threads), 5.7 GiB RAM. **At handoff only about 1.3 GiB RAM was free** (4.5 GiB used, 746 MiB swap in use). Check `free -m` before any big run. Time benchmarks under `flock /tmp/asi_bench.lock taskset -c 0,2`, and never run timed benchmarks in parallel.

## 2. Where things stand

| Area | Status | Evidence |
|---|---|---|
| Phase A: `ASIMF002` saves and reloads the full memory state | Done and audited | `paper/PHASE_A_INDEPENDENT_AUDIT.md` |
| Phase B: the model reads memory directly through the `ASIBRG01` bridge, with no text tokens | Works. NB-01..10 all pass | `paper/PHASE_B_NATIVE_NEURAL_READOUT.md` |
| Phase B blind test: 100 facts plus 1,000 distractors, 8 ablations | 66% overall (88% when the top search result is right). Search finds the right memory first 75% of the time (90% within the top 5). The `top_k=5` bug was retracted. | `paper/PHASE_B_GENERALIZATION_REPORT.md` |
| Fair comparison against Text-RAG, same search | **Text-RAG wins:** 52% vs 36% using the top result, 63% vs 44% using the top 3. Speed is tied. Multi-fact speed (K up to 20) is tied, and Text-RAG is more accurate. | `paper/PHASE_B_FAIR_COMPARISON.md` |
| Phase C: Rumor Filter (RM-04) and Contradiction Detector (RM-05) | Done. F1 = 1.000 on 30/30 | `paper/PHASE_C_RUMOR_AND_CONTRADICTION.md` |
| Outerflow Studio "neural" tab | Built and passing 52/52 tests. Shows recorded JSON only, nothing live yet | `outerflow/source/src/components/NeuralMemoryWorkspace.tsx` |
| Audit of the `.asi` inventory and the v2.7 experiments | Done | `paper/PROMOTED_ASI_INVENTORY.md`, `paper/VERIFICATION_CHECKLIST.md` |
| Journal and summary | Up to date through Entry 7 | `paper/MEMORY_FABRIC_RESEARCH_JOURNAL.md`, `paper/MEMORY_FABRIC_RESEARCH_SUMMARY.md` |

**Known weak spots**
- Each memory takes 98,512 bytes (keys 8,192 B, values 81,920 B, metadata 8,400 B, all stored as `float64`). That is 1,538 times the size of the plain text.
- Search is a linear scan: 433 ms for 100k memories at `d_v=512`, using 4.37 GB of RAM. 1M memories would run out of memory.
- Recalled memory is fed back in through Layer 0 (`lila_asi_eval_embd`), so it still costs a prompt-reading (prefill) pass. That is why it is no faster than text.
- Only two checkpoints of the same model family (Qwen3.5) have been tested.

## 3. Next task: the user said "do them in parallel if you can, else one at a time"

Work on separate files so parallel agents don't collide. **Only Track A may edit `staging/memory_fabric_core.{h,c}`.** The other tracks create new files. Timed runs must be serialized with `flock`.

### Track A: Compression and fast search (recommended first)
- Store keys and values as `q8_0` and `q4_0` (and optionally `Q4_REPACK`), and pack the 8.4 KB of metadata into about 256–512 B. Target: about 6.5 KB per memory.
- Add a 1-bit first-pass key search (`Sieve` style: 128 B per key at `d_k=1024`, so about 128 MB for 1M keys), then rescore the top K = 16–64 exactly.
- Rerun NB-01..10 and a **fresh** 100-fact blind test with a new seed and untouched facts. Report accuracy for fp64, q8_0 and q4_0.
- Scale to 10k, 100k and 1M memories. Report RAM, search time and recall. Check whether loading only the top-K cold memories with `O_DIRECT` from disk (the `Wafer-Stream` idea) works for small random reads. That idea is only proven on weights so far.
- New files: `staging/memory_fabric_quant.{h,c}`, `staging/eval_phase_s_compress_scale.cpp`, `paper/PHASE_S_COMPRESSION_AND_SCALE.md`.

### Track B: Inject memory straight into the attention cache (could finally beat text on speed)
- Qwen3.5 has 6 attention layers and 18 DeltaNet layers. The attention cache in `asi_dense.c:1938,2478` and `asi_arch.c` stores keys **after** RoPE (the position encoding is already applied).
- **Rule:** store keys before RoPE and apply RoPE for the recall position at injection time. Never add unrelated DeltaNet states together. Use `Anchor`'s `ASITREE1` only for branches that share a prefix.
- This needs a session API for writing the cache. Put it in a **copied engine** under `/tmp/ember-mf-kv/` and build a separate staging library. Never touch the live one.
- Compare against the current Layer-0 injection and Text-RAG at K = 1, 5, 10, 20 and 50 facts, measuring accuracy and latency.
- New files: `staging/eval_phase_k_kv_injection.cpp`, `paper/PHASE_K_DIRECT_KV_INJECTION.md`.

### Track C: Two model families, one memory
- Find a local model from a different family (look in `/mnt/c/Workstation/AI-Models/Language/`, which has `Qwen` and `Inkling`). Convert it **with a copied `asi-convert` into `/tmp`**. If no usable non-Qwen model exists, stop and ask the user. Don't download anything without asking.
- Use `ASIP0001`-style learned bridges to map both models into **one shared search space** over the same memory bank. Store recalled content in a form either model can use. Test reading and writing in both directions.
- Be honest about the limit: transferring raw internal state directly between two different LLMs is unproven.
- New files: `staging/eval_phase_d_cross_family.cpp`, `paper/PHASE_D_CROSS_FAMILY_MEMORY.md`.

### Track D: Live streaming into Outerflow Studio
- Stream per-query events from the eval binaries (retrieval scores, which memory fired, room and scope gates, Rumor Filter and Contradiction Detector results) to `memory_fabric_daemon` over SSE, and into the Outerflow "neural" tab.
- Files allowed: `staging/memory_fabric_daemon.cpp`, `staging/live_observer_server.py`, `outerflow/source/src/...`.
- `npm run typecheck`, `npm test` and `npm run build` must pass. Run npm through `wsl -e bash -lic "..."`.

## 4. After every track
1. Write that track's report in `paper/`, in plain English, with exact numbers and failures.
2. Append an entry to `paper/MEMORY_FABRIC_RESEARCH_JOURNAL.md` and update `paper/MEMORY_FABRIC_RESEARCH_SUMMARY.md` and `paper/VERIFICATION_CHECKLIST.md` (what we want, what is built now, and the gap).
3. Re-run the regression suites: `test_phase_a_persistence`, `test_native_core_unit.py`, `test_cpp_daemon.py`, `--bench 100000`, `test_phase_c_epistemic`.
4. Check both SHA-256 values from Section 1 and confirm `embers-diaries` has 0 dirty lines.

## 5. Useful pointers
- Bridge: `staging/build/` (`bridge_L1_r512.asibrg`, 4.01 MB). Calibration: `staging/calibrate_phase_b_bridge.cpp`, `fit_phase_b_bridges.py`.
- Lila experiment reports (read-only): `lila/source/engine/experiments/{exp_s2_wafer_quartz,exp_quartz_static_pin,exp_m1_roofline,exp_v27_candidate,v27_candidate_ab,exp_v27_stack}/`.
- Previous conversation: `9c8fce04-e1d4-48a1-9abe-11d90659ef87` (transcript under `C:\Users\USER\.gemini\antigravity\brain\9c8fce04-...\.system_generated\logs\`).
