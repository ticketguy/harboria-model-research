# Plain-English Overview: What Debby’s Research Is Doing

**Author:** Debby · **Updated:** 2026-12-25

---

## 1. The Problem With Today’s AI (Transformers)

Almost every modern AI model uses the same 2017 design called a **Transformer**.

Think of a Transformer like a person who **never takes organized notes**. Instead, they spread every single page of the conversation out across a giant desk and re-read the entire desk from start to finish before saying every single new word.

* **It gets slower and heavier over time:** The longer the conversation gets, the bigger the desk gets. On an ordinary home computer (CPU), each new word takes longer and longer to produce.
* **It struggles with step-by-step tracking:** Because it only looks back at old pages rather than maintaining a live, structured "working scratchpad" in its head, it easily loses track of repeated state changes (like following a fast shell game where cups keep getting swapped around).

---

## 2. Our Goal

We are building a **new kind of AI brain from scratch**—without using the Transformer "attention" mechanism at all—designed to be:

1. **Constant speed on ordinary CPUs:** Whether a conversation is 50 words long or 50,000 words long, each new word takes the same tiny fraction of a millisecond.
2. **Sharp at remembering and updating facts:** If you tell it `"the red key is in the vault"`, distract it with lots of unrelated text, and later say `"actually, the red key moved to the kitchen"`, it cleanly replaces the old answer without mixing up `"red key"`, `"red coin"`, or `"blue key"`.
3. **Strong at step-by-step tracking:** It can follow long chains of swaps, moves, and updates far beyond the lengths it practiced on during training.
4. **Built from bare-metal math:** Written from scratch in pure C and C++ with zero black-box AI frameworks, and every single learning rule double-checked mathematically.

---

## 3. What We Tested in Phase 1

Rather than guessing, we surveyed real mathematics and physics (swapping rules, signal-filtering memory, wave/heat/fluid motion, and energy/entropy balance) and built **four completely different zero-attention AI brains** from scratch, plus **one standard Transformer** as a fair measuring stick.

We put all five through **three tough exams**:

* **Exam 1 — The Shell Game:** Track 5 items being swapped back and forth. Train on 12 swaps, then test on up to 128 swaps.
* **Exam 2 — The Look-Alike Memory Test:** Remember and update overlapping names (`red key`, `red coin`, `blue key`, `blue coin`) buried under 5× more distracting filler than seen during training.
* **Exam 3 — Reading Stories & CPU Speed Test:** Read mini-stories, answer factual questions at the end, and time how fast each brain runs on a normal CPU as text gets 4× longer.

---

## 4. What We Found (Honest Scorecard)

| Brain Design | Plain-English Idea | Shell Game | Look-Alike Memory | CPU Speed (4× Longer Text) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Standard Transformer** *(measuring stick)* | Re-reads every past word | Failed (random guess) | Weak on old facts (`2.3%`) | **79% slower** | Slows down as text grows; fails shell game |
| **Laplace Brain** | Multi-speed fading memory | Failed (random guess) | Failed (`6.9%`) | **Constant speed** | Fast, but can't swap or store sharp facts |
| **Householder-Delta Brain** | Built from swapping math | **Won (`94.4%` short / `74.0%` long)** | Inconsistent (`49%–75%`) | **Constant speed** | Only brain that solved swaps, but similar names interfere |
| **Kalman-Laplace Brain** | Built from signal-filtering math | Failed (random guess) | **Crushed it (`99.1%–99.9%`)** | **Constant speed** | Eliminated name mix-ups completely, but can't do swaps |
| **Physics Flow Brain** | Heat, fluid flow & energy slots | Failed (random guess) | Failed (`6.8%–8.3%`) | Constant speed (unstable on stories) | Honestly ruled out as a main backbone |

### Three Key Takeaways
1. **Constant-speed CPU execution is real:** Every new zero-attention brain stayed flat in speed as text grew 4× longer, while the standard Transformer slowed down by 79%.
2. **Each winning math solved a different half of intelligence:** Swapping math (`Householder-Delta`) solved step-by-step state tracking; signal-filtering math (`Kalman-Laplace`) solved confusion-free fact memory and updates (`99.9%`).
3. **We caught a training trap in Exam 3:** When trained briefly on full stories where 93% of words were filler, *every* brain spent its effort learning filler grammar instead of fact retrieval.

---

## 5. What Comes Next (Phase 2)

We derived a single, stable formula called **`KHL` (Kalman–Householder–Laplace)** that merges the two Phase 1 winners into **one unified zero-attention brain**—aiming to get *both* the shell-game superpower and the 99.9% look-alike memory superpower at constant CPU speed.

In Phase 2, we are building **`KHL`**, adding an even stronger standard Transformer measuring stick (**`NoPE-Transformer`**, with no artificial distance penalty), fixing Exam 3, and adding **Exam 4: reading real English text from scratch on CPU**.
