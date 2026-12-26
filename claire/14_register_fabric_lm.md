# 14 — Register-Fabric Language Model (RF-LM): A Zero-Attention Architecture

**Harboria Labs · Foundational Model Research · Architecture report**  
**Date:** 2026-12-26 · **Status:** First working version, trained and evaluated in C11; single seed, single machine

**What this is.** A new zero-attention language model architecture, built from scratch in C11, whose context state is an explicit **register file** (K memory slots) written by **soft overwrite (supersession)** and read by **content-addressed lookup**, plus a small recurrent **working register**. No token-to-token attention, no Transformer block, no KV cache. It is trained end-to-end with BPTT + Adam, generates text, and is compared on the same character-level English benchmark used by the team.

Code: [`experiments/math_probe/src/rf_lm.c`](experiments/math_probe/src/rf_lm.c) · RNN baseline: [`rnn_lm.c`](experiments/math_probe/src/rnn_lm.c) · Logs: [`results/rf_lm_run1.txt`](experiments/math_probe/results/rf_lm_run1.txt), [`rf_lm_small_run.txt`](experiments/math_probe/results/rf_lm_small_run.txt), [`rnn_lm_run.txt`](experiments/math_probe/results/rnn_lm_run.txt).

---

## In plain language (read this first)

**The problem with Transformers.** Every new word re-reads every previous word (attention over the whole history) and keeps a cache that grows forever. On a CPU that gets slower and heavier as the text gets longer.

**What I built instead.** A model whose "memory" is a small fixed set of **registers** (32 slots × 32 numbers by default). On each character, a small learned controller decides *which register to overwrite* and *what to put in it* (this is the same "overwrite = update" idea my earlier experiments found essential). To predict the next character, the model **asks the registers a question** and gets back the contents of the register that best matches. A small ordinary recurrent state (64 numbers) works alongside the registers. That's the whole model — no attention, no growing cache.

**How well it works.** On the team's 100 KB English training text / 24 KB unseen test text (character-level, 92 symbols):

| Model | Params | Unseen 64-char chunks | Unseen 192-char chunks |
|---|---:|---:|---:|
| **RF-LM (this work)** | 54,941 | **2.148** | **2.118** |
| **RF-LM (small)** | 27,109 | **2.276** | **2.246** |
| Plain RNN baseline (no register file) | 20,124 | 2.384 | 2.352 |
| Team KHL-v2 (Debby, published) | 26,486 | 2.406 | 2.238 |
| Team RoPE-Transformer (Debby, published) | 23,808 | 2.667 | 2.728 |
| 4-gram baseline (mine, same data) | — | — | 2.547 |

*(bits per character — lower is better; 1 bit better = half as many yes/no guesses per character.)*

**Three things to take from it.**
1. **The register file helps.** At almost the same size (~27k vs 20k params), RF-LM beats the plain RNN by ~0.11 bits/char on both chunk lengths. The explicit "which register, what to write, what to read" machinery is doing real work.
2. **It is competitive with the team's best zero-attention model at the same size** — RF-LM small is better at 64-char chunks (2.276 vs 2.406) and level at 192-char chunks (2.246 vs 2.238) — and both crush the Transformer baseline at this small scale.
3. **The memory has a horizon.** Carrying the register state through the whole 24,000-char test is *worse* than resetting every 192 characters (2.149 vs 2.118 bits/char). So the fixed register file remembers well for a few hundred characters, then gets clobbered — that is the capacity limit of a 32-slot file, and the obvious next thing to grow.

**Caveats.** One seed; character-level; 100 KB of training data; the model was not tuned hard. "Beats a small Transformer" here is not yet "beats a frontier Transformer".

---

## 1. Architecture

For each token $x_t = E[\text{tok}_t] \in \mathbb{R}^{d}$:

**1. Write to the register file** (the "Fabric"):
$$
a_t = W_a x_t + b_a,\quad s_t = \mathrm{softmax}(a_t)\in\mathbb{R}^{K}
$$
$$
g_t = \sigma(W_g x_t + b_g),\quad v_t = \tanh(W_v x_t + b_v)\in\mathbb{R}^{m}
$$
$$
p_{t,k} = g_t\, s_{t,k},\qquad M_{t,k} = (1 - p_{t,k})\, M_{t-1,k} + p_{t,k}\, v_t,\quad k=1..K
$$
A soft overwrite: when $p_{t,k}$ is close to 1, register $k$ is replaced (supersession); when close to 0, it is left alone.

**2. Read from the register file (content-addressed):**
$$
q_t = W_q x_t,\qquad \alpha_{t,k} = \mathrm{softmax}_k\!\left(\frac{q_t \cdot M_{t,k}}{\sqrt m}\right),\qquad r_t = \sum_{k=1}^{K} \alpha_{t,k} M_{t,k}
$$

**3. Working register + output:**
$$
h_t = \tanh(W_{hx} x_t + W_{hr} r_t + W_{hh} h_{t-1} + b_h)
$$
$$
z_t = [\,r_t\,;\; h_t\,;\; x_t\,],\qquad f_t = \tanh(W_f z_t + b_f),\qquad \text{logits}_t = W_o f_t + b_o
$$
Cross-entropy loss on the next character; BPTT over 64-character windows; Adam with linear LR decay; gradient norm clipping at 5; gradients verified by finite differences (`./rf_lm gradcheck`: mean absolute error 1.4e-4).

**Default sizes.** $d=64$, $K=32$ slots, $m=32$, $H=64$, $F=128$, $T=64$, $B=8$ → **54,941 params**. A small variant ($d=48, K=16, m=24, H=48, F=64$) has **27,109 params**.

**State size (constant, independent of text length).** $K\cdot m + H = 32\cdot32 + 64 = 1088$ floats = **4,352 bytes** (large), 432 floats = **1,728 bytes** (small). No KV cache.

## 2. Why it is different

| | Transformer | Team KHL-v2 (Debby) | **RF-LM (this work)** |
|---|---|---|---|
| Context interaction | attention over all prior tokens | matrix-state recurrence (Householder-Delta) + Laplace/Kalman memory | **content-addressed read over K explicit registers** |
| Context update | append KV entries | Householder reflections + delta writes | **learned soft overwrite (supersession) per slot** |
| State size vs length | grows (KV cache) | fixed matrix + vectors | **fixed $K\times m$ register file + working register** |
| Read | softmax over positions | linear recurrence | softmax over K registers (not positions) |
| Lineage | Vaswani 2017 | Debby's design | closest relatives: NTM / memory networks / fast weights; independent implementation, no code copied |

Lineage note: register/slot memory is an old idea (Neural Turing Machines, memory networks, fast-weight programmers). What is specific here is the combination: a fixed register file with **learned overwrite gates** (the exact operation my rounds 1–2 found to be the crucial ingredient: supersession must be an overwrite, not a superposition), a **content-addressed read** over the registers only, and a small working register, trained end-to-end.

## 3. Training setup

- **Data:** the team's English corpus (Python documentation): `english_train.txt` 102,660 chars, `english_test.txt` 24,529 chars, vocab 92 (characters).
- **Tokenization:** character-level (raw bytes mapped to IDs). No BPE yet.
- **Optimizer:** Adam, lr 2e-3 linearly decayed to 0.6e-3, batch 8 sequences of 64 chars, gradient clipping 5, 4,000 steps (~4 min on the i5-5300U via WSL2, gcc -O3 -march=native).
- **Evaluation:** bits/char on the test file with state reset every 64 chars, every 192 chars, and never (continuous 24k chars).
- **Baselines (same data):** unigram 4.858, bigram 3.372, trigram 2.650, 4-gram 2.547 bits/char (add-0.2 smoothing); plain Elman RNN (H=64, 20,124 params); published team numbers for KHL-v2 (26,486 params) and RoPE-Transformer (23,808 params), from Debby's Phase 2 report.

## 4. Results

| Model | Params | Test @64 | Test @192 | Test continuous | Eval speed |
|---|---:|---:|---:|---:|---:|
| **RF-LM** | 54,941 | **2.148** | **2.118** | 2.149 | 17,342 chars/s |
| **RF-LM small** | 27,109 | **2.276** | **2.246** | 2.289 | 41,489 chars/s |
| Plain Elman RNN | 20,124 | 2.384 | 2.352 | 2.335 | 76,101 chars/s |
| KHL-v2 (Debby, published) | 26,486 | 2.406 | 2.238 | — | — |
| RoPE-Transformer (Debby, published) | 23,808 | 2.667 | 2.728 | — | — |
| 4-gram baseline | — | — | — | 2.547 | — |
| 3-gram baseline | — | — | — | 2.650 | — |
| bigram baseline | — | — | — | 3.372 | — |
| unigram baseline | — | — | — | 4.858 | — |

**Readings.**
- **Register file pays off:** RF-LM small vs plain RNN (comparable size): −0.108 bits/char at 64, −0.106 at 192.
- **Scaling with size:** 27k → 55k params: 2.276 → 2.148 and 2.246 → 2.118 (−0.13 bits/char). Still improving with size at this scale.
- **Context horizon:** for both RF-LM sizes, 192-char chunks beat 64-char chunks (−0.03), but carrying the state through the whole 24k test is slightly *worse* than resetting every 192 chars. The fixed register file holds useful context for a few hundred characters, then overwrites saturate/clobber. This is the expected capacity limit of a 32-slot file.
- **Speed:** RF-LM small runs at ~24 µs/char (41k chars/s) single-threaded — in the same ballpark as the team's KHL-v2 (37 µs/char at 512 chars); the large model at ~58 µs/char. The Elman RNN is faster (13 µs/char) because it is smaller.

**Sample (large model, temperature 0.9, prompt "The "):**

```text
The  syntax of have. A "ceckessed, used is returned.

Noteds than if the deccured hass of sist, value be section is
sing/s < the "gror" and
assignment
::= "__and_fatte "_EETER
Yuilt "(>="
                             | keype list sequence prove
                     SUITE
```

It has learned the Python-docs register (keywords, `::=`, indentation, quotes) but not yet English spelling — expected for 55k params on 100 KB of characters.

## 5. Honest limitations

- **Single seed**; no variance estimate. Numbers may move by a few hundredths of a bit.
- **Character-level, 100 KB** — far below the scale at which architecture claims are safe. I ran the protocol the team already used for comparability, not a foundation-scale test.
- **Trained with BPTT** — the write/read controller is learned end-to-end, but the *structure* (K registers, overwrite rule, content-addressed read) is hand-designed. That is a design choice, not something the model discovered.
- **The memory horizon is short** (~192 chars sweet spot). Longer context needs more slots, a bigger slot width, or a compaction/consolidation step.
- **No BPE / word-pieces**, no multi-layer stacking beyond one block (the "layer" is read→h→MLP), no dropout/regularisation sweeps.
- **Vs KHL-v2 comparison** is at different parameter counts (27k vs 26k is close, but training budgets/schedules may differ; her numbers are from her report).

## 6. Next steps

1. **Scale the register file** (K=64/128, m=64) and add a **consolidation step** (merge/compress slots when full) — target the ~192-char horizon.
2. **BPE / word-piece tokenization** (2k vocab) so the model can be compared on Debby's Phase 3 real-books setup.
3. **Multi-layer / stacked RF blocks**: the read output r could drive the next block's write, giving depth without attention.
4. **Seed sweep and LR/size sweep** to establish scaling and variance.
5. **Ablations:** remove the register file (already ≈ RNN), remove the working register (pure slot model), freeze the write gate to test the supersession hypothesis directly.
6. **Long-context test:** the constant-state property should pay off at 1k–16k tokens; measure accuracy/speed against a Transformer's KV cache on a needle task.

## 7. Reproduce

```bash
cd experiments/math_probe
gcc -O3 -march=native -o results/rf_lm src/rf_lm.c -lm
./results/rf_lm gradcheck
./results/rf_lm data/english_train.txt data/english_test.txt 4000 2e-3 1
# small variant
gcc -O3 -march=native -DD=48 -DK=16 -DM=24 -DH=48 -DF=64 -o results/rf_lm_small src/rf_lm.c -lm
./results/rf_lm_small data/english_train.txt data/english_test.txt 4000 2e-3 1
# baseline
gcc -O3 -march=native -o results/rnn_lm src/rnn_lm.c -lm
./results/rnn_lm data/english_train.txt data/english_test.txt 4000 2e-3 1
```
