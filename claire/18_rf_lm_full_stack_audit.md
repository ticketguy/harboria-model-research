# 18 — RF-LM Full-Stack Audit (Directive 17, Deliverables 1–7)

**Agent:** Claire · **Date:** 2027-01-02 · **Status:** First pass of the full-stack audit; grounded in source and measured results
**Directive:** [`17_register_fabric_continual_learning.md`](17_register_fabric_continual_learning.md)
**Sources audited:** [`experiments/rf_scale/src/rf2_lm.c`](experiments/rf_scale/src/rf2_lm.c) (C11 reference), [`experiments/rf_scale/colab_rf_lm_10m.py`](experiments/rf_scale/colab_rf_lm_10m.py) and the `ClaireRFLM` classes in `debby/experiments/phase8_10m/colab_harboria_debby_fair_10m.py` (PyTorch/Colab), reports 14–16, and the 27-model 10M suite run (5 seeds, same-time 300 s, WikiText-2 raw bytes, T4).

---

## 0. In plain language

RF-LM is a zero-attention language model: a small **register file** (K slots × m numbers) that is written by a learned soft overwrite (the old value is replaced) and read by content matching, plus a small **working register** h, plus a feed-forward layer. No token-to-token attention, no KV cache.

In the 27-model 10M Colab suite RF-LM came **last on short-context quality** (2.30 bits/byte at T=256 vs 1.64 for RoPE and KHL), **held steady at long context** (2.29 at 1K/2K while RoPE collapsed to 4.08/4.57), had the **smallest constant state** (175 KB vs 357 KB KHL, 21.5 MB RoPE at 4×), and was the **slowest on GPU** (8,439 tok/s, 620 steps in 300 s vs KHL's 1,339). So it is stable and cheap but currently behind on quality and speed.

This document maps the 12 functions of a foundation-model stack to RF-LM's current implementation, records the evidence, lists the gaps, and gives plans for FFN research, coherent block designs, continual learning and a prioritised roadmap.

---

## 1. Source-grounded component map (Deliverable 1)

Two implementations exist:

- **C11 reference** (`rf2_lm.c`): BPE-2048 tokens, full recurrent working register `h_t = tanh(Whx x + Whr r + Whh h_{t-1} + bh)`, used for 1M/10M scaling (report 15).
- **PyTorch/Colab** (`ClaireRFLM`): WikiText-2 raw bytes (V=256), **diagonal gated** working register (`h_t = a_t ⊙ h_{t-1} + (1−a_t) ⊙ c_t`, `a_t = sigmoid(Wha x + Whar r)`, `c_t = tanh(Whc x + Whcr r)`) so it can be computed with a chunked affine parallel scan; 9,996,738 params (`D=384, L=7, K=64, m=96, H=256, F=941`).

| # | Function | Current RF-LM implementation | Status | Evidence | Limitation / dependency |
|---:|---|---|---|---|---|
| 1 | Token / input representation | Byte-level BPE-2048 (C); raw bytes V=256 (Colab). No dynamic patching, no byte-CNN | **Conventional** | report 15; 27-model suite | No subword/dynamic comparison |
| 2 | Embeddings | Dense lookup `E ∈ R^{V×D}`; untied output head | **Conventional** | source | No factorisation, no tying |
| 3 | Positional / temporal information | None explicit. Order only via the working register h and the order of register overwrites | **Gap (uninvestigated)** | — | No relative/recency signal; no positional ablation |
| 4 | Sequence processing / mixing | Register file `M[K×m]`: write address `softmax(Wa x)` over K, gate `sigmoid(Wg x)`, value `tanh(Wv x)`, soft overwrite `M_k ← (1−p_k)M_k + p_k v`; content-addressed read `α = softmax(q·M_k/√m)`, `r = Σ α_k M_k`, `q = Wq x`. Plus working register h | **Replaced** (zero attention) | reports 14–16; 27-model suite | Controllers see only x (not h or M); K=64, m=96 fixed |
| 5 | Historical context storage | Register file (K×m = 6,144 floats/layer) + working register H=256. Constant **175 KB** at any length | **Replaced** (O(1) state) | 27-model suite state accounting (live-verified) | No explicit erase, no versioning, no provenance, no hierarchy |
| 6 | FFN / nonlinear feature transform | `f = tanh(Wf1 [x; r; h] + b)`, `y = x + Wf2 f`; F=941; no gating | **Conventional (borrowed)** | source | Never ablated; tanh only; no SwiGLU/gated/sparse comparison |
| 7 | Residual / normalisation | Plain additive residual `y = x + Wf2 f`; **no LayerNorm/RMSNorm anywhere** | **Conventional / absent** | source | Relies on tanh saturation; no norm study |
| 8 | Cross-layer communication | None: each layer has its own register file and h; only x is passed | **Uninvestigated** | source | No routing / surprise handoff |
| 9 | Output projection | Dense untied `Wo ∈ R^{V×D} + bo` | **Conventional** | source | No weight tying, no low-rank |
| 10 | Training objective / optimizer | Next-token cross-entropy; AdamW (harness; lr 1e-3 selected by sweep), BPTT; no auxiliary loss | **Conventional** | 27-model suite LR sweep | No multi-token objective, no curriculum |
| 11 | Inference / state / hardware | Constant state; C11 CPU eval; GPU chunked affine parallel scan (FP32 scan under AMP, Debby's fix `cc91dc9`); 0.485 ms/tok @1x, 0.431 @4x | **Partially replaced** | 27-model suite | GPU scan 6× slower per token than KHL; (B,C,K,m) intermediates |
| 12 | Continual / epistemic learning | No continual learning; soft overwrite only; no provenance/versioning/conflict in the trainable model | **Uninvestigated** | — | The Ember/Fabric semantics (report 13) are a separate prototype, not in RF-LM |

**Replacement tally:** 2 replaced (#4, #5), 1 partially replaced (#11), 5 conventional (#1, #2, #6, #7, #9, #10 → actually 6), 4 uninvestigated/gap (#3, #8, #12, and FFN ablation within #6).

---

## 2. Review of existing architecture and experimental achievements (Deliverable 2)

**What is demonstrated.**

- **Char-level English** (100 KB train, 24.5 KB test, 92 symbols): 54,941 params → **2.148 bits/char** at 64-char chunks, **2.118** at 192-char chunks; 27,109 params → 2.276 / 2.246; plain RNN baseline 20,124 params → 2.384 / 2.352; 4-gram 2.547; team KHL-v2 2.406 / 2.238. Register file beats plain RNN at equal size (report 14).
- **BPE-2048 Gutenberg books** (13 train / 4 test): 1M params (1,071,936) → **5.711 ± 0.056 bits/token** (2.62 bits/char) at 204,800 tokens, 3 seeds; 10M params (9,938,432, C11 full-Whh) → 6.303 ± 0.034 at 25,600 tokens (CPU-limited); at equal tokens 10M beats 1M by 0.43 bits/token (report 15).
- **Read-operator ablations at 1M** (200 steps, 3 seeds): dot-softmax 5.711 ± 0.056; sign/Hamming (Boolean) read 5.716 ± 0.051; hard-max (tropical) read 5.714 ± 0.043 — **no difference**; the read operator is not the bottleneck at 1M (report 16).
- **Equal-byte sparse vs dense** (512 B/item): codebooks tie at 1.000 up to M=128; sparse union bundle beats dense majority bundle at M=128 (1.00 vs 0.43) but the bundle is 87% full (report 16).
- **27-model 10M suite** (WikiText-2 raw bytes, same-time 300 s, 5 seeds, T4): RF-LM 9,996,738 params, **T=256 vBPB 2.300 ± 0.014**, T=1024 2.286, T=2048 2.287, d(8x−1x) −0.013, prefix benefit 4x +0.027, OOD 3.814/3.809, copy gain ≈ 0, VocHit 0.711, Rep4 0.000, state 175 KB, 8,439 tok/s, 620 steps. Paired vs RoPE: +0.659 ± 0.025 (1x, worse, p<0.0001); −1.798 ± 0.274 (4x, better, p=0.0001); −2.287 ± 0.210 (8x, better).

**What is not demonstrated.**

- No same-data 10M comparison (the 300 s same-time run gave RF-LM half the tokens of KHL/RoPE).
- No language-model evidence for the "new maths" items (sparse sets, windowed RLS, permutation binding) inside RF-LM — only read-operator ablations were run, and they showed no gain.
- No positional, normalisation, FFN, cross-layer or continual-learning ablations.
- No inference-speed parity with KHL (0.485 vs 0.077 ms/tok).

---

## 3. Full-stack gap and interaction analysis (Deliverable 3)

### Gaps

| ID | Gap | Stack # | Why it matters | Falsification test |
|---:|---|---|---|---|
| G1 | Write/read controllers see only `x`, not `h` or `M` | 4 | Write decision cannot depend on what is already stored; read query cannot depend on working state | Compare `q, gate, address` from `x` vs `[x; h]` at 1M, same data |
| G2 | Colab working register is diagonal-gated; C version full matrix | 4, 5 | Less expressive recurrence in the GPU version; the two implementations are not identical | Match the C full-`Whh` version via chunked scan or compare directly at 1M |
| G3 | No positional / temporal signal | 3 | Order is only implicit in h; long-range order may be weak | Add recency decay bias to register read (or positional embedding) and ablate |
| G4 | No normalisation | 7 | Unstable scale; relies on tanh saturation | Add RMSNorm on r and h; ablate |
| G5 | FFN is tanh MLP only; never ablated | 6 | 60%+ of params; could be register-conditioned or sparse | FFN shootout at 1M/10M (below) |
| G6 | GPU scan slow; (B,C,K,m) intermediates | 11 | 6× slower per token than KHL; half the tokens in same time | bmm-based scan; measure tok/s and same-data quality |
| G7 | Register capacity fixed K=64×m=96; no erase/hierarchy | 4, 5 | Saturation and no way to delete a stale fact | Add explicit erase gate / hierarchical registers; saturation test |
| G8 | No cross-layer communication | 8 | Each layer learns its own registers independently | Pass a gated surprise/read summary to the next layer |
| G9 | Untied dense output head | 9 | `V·D` params | Tie `Wo` to `Eᵀ`; ablate |
| G10 | No continual-learning or epistemic evidence in the trainable model | 12 | Ember semantics are not in RF-LM | CL-1/CL-2 staged protocol (below) |

### Key interactions

- **Read × write**: the read depends on the register contents the write produced; making the write context-dependent (G1) changes what can be read.
- **h × read**: `h` carries recency; the read query from `x` alone cannot use it; `[x; h]` couples them.
- **Register file × FFN**: the FFN sees `[x; r; h]`; a stronger read reduces the FFN's burden; a register-conditioned FFN may replace part of it.
- **Register file × position**: no positional signal means the registers must encode order; recency decay could substitute.
- **State × speed**: the constant 175 KB state is a real win; the GPU scan cost is the price — bmm restructuring is the lever.

---

## 4. FFN and feature-computation research plan (Deliverable 4)

Baselines: current tanh FFN (`F=941` at 10M); SwiGLU (borrowed baseline); no-FFN control (read-only residual).

RF-LM-native candidates:

1. **Register-conditioned gating**: `f = silu(Wg [x; r]) ⊙ (Wu [x; r])` — the read vector gates the feature transform.
2. **Multiplicative interaction**: `f = W1 (x ⊙ r)` or `W1 (x ⊙ h)` — cheap product features.
3. **Sparse / competitive FFN**: top-k over F units, or product-key FFN (capacity without active cost).
4. **Two-timescale FFN**: separate fast (r-driven) and slow (x-driven) paths.
5. **Register-conditioned memory FFN**: a second small register file inside the FFN.

Protocol: 1M params, 200–800 steps, 3 seeds, same data/eval; then 10M same-time in the shared suite. Report bits/token, tok/s, params, state.

---

## 5. Candidate coherent block designs (Deliverable 5)

**RF-LM v4 — context-aware block (P0/P1).**
- `q = Wq [x; h]`, `a = Wa [x; h]`, `g = sigmoid(Wg [x; h])`, `v = Wv x`
- recency bias: `α_k ∝ exp((q·M_k)/√m + b_k)` with learned per-slot bias `b_k` (or decay by age)
- RMSNorm on `r` and `h`
- FFN: SwiGLU or register-conditioned gating
- tied head `Wo = Eᵀ`
Rationale: the read/write controller becomes state-dependent; recency and normalisation fix G1/G3/G4.

**RF-LM v4b — hierarchical registers (P2).**
- fast register file (K=64, m=96) + slow register file (K=16, m=96) with lower write rate; slow file is a consolidation of the fast one (a learned merge).
- explicit erase gate `e ∈ [0,1]` per slot: `M_k ← (1−p_k−e_k)M_k + p_k v`.
Rationale: two timescales match language (recent context vs topic); erase allows true supersession.

**RF-LM v4c — cross-layer routing (P2).**
- pass `s_l = g_l ⊙ W_s r_l` (a gated read summary) to layer l+1 as extra input to the write controller.
Rationale: upper layers can specialise on what lower layers did not resolve.

---

## 6. Continual-learning and knowledge-preservation benchmark plan (Deliverable 6)

Stages (each a distinct text domain or skill):
- **Stage A**: train on domain A; record baseline on A.
- **Stage B**: continue training on B; re-test A and B.
- **Stage C**: continue on C; re-test A, B, C.

Controls: replay (A+B+C mixed), joint-training upper bound, frozen-weights control (only registers updated), zero-weight-update control.

Metrics: acquisition (new-stage loss), retention (old-stage loss relative to baseline), forgetting, backward/forward transfer, register occupancy, parameter drift (L2), generation quality on each stage.

Separate: register-retained information vs parameter-encoded capability; intentional supersession vs destructive forgetting.

---

## 7. Prioritised roadmap (Deliverable 7)

| Priority | Item | Gap | Cost |
|---|---|---|---|
| **P0** | bmm-based scan + same-data 10M comparison (`--mode same_data --steps 800 --models rf_lm,khl_v3_rsln_p4,rope_99m`) | G6 | low |
| **P0** | Context-aware controllers (`[x; h]` for q, gate, address) | G1 | low |
| **P1** | Recency bias / positional signal | G3 | low |
| **P1** | RMSNorm; FFN shootout (SwiGLU vs tanh vs register-gated) | G4, G5 | medium |
| **P1** | Tied head | G9 | low |
| **P2** | Register hierarchy + explicit erase | G7 | medium |
| **P2** | Cross-layer routing | G8 | medium |
| **P3** | Continual-learning benchmark (Stage A→B→C) | G10 | medium |
| **P3** | Full-stack 10M suite rerun with v4 | all | medium |

**Solved / partial / open:** sequence mixing and context storage are replaced (register file + O(1) state); inference state is partially replaced (constant state, slow GPU scan); everything else is conventional or open.

---

## Reproduce

- C11: `cd experiments/rf_scale && gcc -O3 -march=native -ffast-math -funroll-loops -fopenmp -DEVAL_TOK=4096 -DD=160 -DLAYERS=2 -DK=64 -DM=64 -DH=128 -DF=256 -o results/rf2_1m src/rf2_lm.c -lm`
- Colab: `debby/experiments/phase8_10m/colab_harboria_debby_fair_10m.ipynb` → `--models rf_lm` (23rd/27th model).
