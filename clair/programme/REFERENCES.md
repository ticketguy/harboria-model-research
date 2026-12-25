# Initial Research Reference Register

**Checked:** 24 December 2026. This is a starting bibliography, not an exhaustive survey. Each source has a scope note so a narrow result is not mistaken for proof of a complete foundation-model architecture.

## Weight-space programming and hand-authored model structures

1. **Hyunjong Ok and Jaeho Lee (2026), “Weight-Space Programming Doesn't Need Transformers,” arXiv:2611.22055.** [arXiv](https://arxiv.org/abs/2611.22055) · [Project page](https://wsp-no-transformer.github.io/) · [Code](https://github.com/effl-lab/Weight-Space-Programming)
   - Relevant because the authors report that, when frontier LLMs are asked to design and write weights without gradient training, they can converge on sparse fact-table / associative-memory structures.
   - The abstract reports up to 54.4% test accuracy on the specific ARC task setup, about 1,800× fewer parameters than the most accurate released Transformer written by the same model, and up to 17× faster GPU inference than a same-sized Transformer.
   - Limitation: this is a narrow, benchmark-specific weight-authoring result. It does not demonstrate a general language model learned from broad data. The parameter ratio and project-page size comparison must be reported as distinct metrics, not conflated.

2. **Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (2 Nov 2026), “Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.”** [Author page](https://rikiyat.github.io/blog/weight-space-programming/) · [GitHub-hosted source](https://github.com/RikiyaT/RikiyaT.github.io/blob/master/blog/weight-space-programming/index.html)
   - Relevant to the idea that frontier models can inspect and modify some neural-network weights directly.
   - Limitation: a research blog/preprint-style report rather than a peer-reviewed general learning framework. Treat reported improvements as author-reported results requiring replication and exact setup inspection.

## Associative memory and energy-based retrieval

3. **Hubert Ramsauer et al. (2020/2021), “Hopfield Networks is All You Need.”** [arXiv](https://arxiv.org/abs/2008.02217) · [OpenReview](https://openreview.net/forum?id=tL89RnzIiCd)
   - Relevant for modern continuous-state Hopfield networks, associative storage, retrieval and energy minima.
   - Important qualification: the paper establishes an equivalence between its update rule and the Transformer attention mechanism. It is a memory/energy mechanism to study, not by itself evidence of a wholly independent alternative to attention.

## Hyperdimensional computing and vector-symbolic architectures

4. **Mike Heddes et al. (2024), “Hyperdimensional computing: a framework for stochastic computation and symbolic AI.”** [Journal of Big Data / Springer](https://link.springer.com/article/10.1186/s40537-024-01010-8)
   - Relevant for high-dimensional distributed representations, vector-symbolic operations and computationally efficient symbolic structures.
   - Research questions for this programme: learnability, compositionality, binding accuracy, cleanup memory, scale and language generation.

## Non-Transformer sequence architectures

5. **Albert Gu and Tri Dao (2023; revised 2024), “Mamba: Linear-Time Sequence Modeling with Selective State Spaces.”** [arXiv](https://arxiv.org/abs/2312.00752) · [Official implementation](https://github.com/state-spaces/mamba)
   - Relevant as evidence that learned sequence models can use selective state-space dynamics without standard Transformer attention blocks.
   - Limitation: Mamba is still a learned neural architecture and does not answer the separate question of non-backpropagation learning or a new representation system.

## Alternative learning procedures

6. **Geoffrey Hinton (2022), “The Forward-Forward Algorithm: Some Preliminary Investigations.”** [arXiv](https://arxiv.org/abs/2212.13345) · [PDF](https://www.cs.toronto.edu/~hinton/FFA13.pdf)
   - Relevant as an example of a learning procedure that replaces the conventional forward/backward pair with positive and negative forward passes.
   - Limitation: the paper explicitly presents preliminary investigations on relatively small problems. It is a candidate to test, not proof that backpropagation can be removed from large-scale language learning.

## CPU and lookup-based inference

7. **Xiangyu Li et al. (2025/2026), “Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices.”** [arXiv](https://arxiv.org/abs/2512.06443) · [MobiSys 2026 accepted papers](https://www.sigmobile.org/mobisys/2026/accepted_papers/) · [Implementation](https://github.com/OpenBitSys/vlut.cpp)
   - Relevant for vectorized lookup, cache-aware layouts and CPU/edge inference for ultra-low-bit models. The authors report up to 4.2× over evaluated baselines on their tested devices/models.
   - Limitation: this is primarily an inference-kernel and layout contribution, not a new learning architecture. Reproduce on the actual CPU and realistic workloads.

8. **Microsoft BitNet b1.58 2B 4T.** [Model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) · [GGUF model](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf)
   - Relevant as a practical CPU/low-bit baseline and as a reference for ternary-weight execution.
   - Critical qualification: the model card describes a Transformer-based architecture using BitLinear, RoPE and other Transformer components. It is not a non-Transformer architecture.

## Generalization and evaluation integrity

9. **ARC Prize, Verified Testing Policy.** [Policy](https://arcprize.org/policy) · [ARC-AGI FAQ](https://arcprize.org/faqs) · [ARC-AGI-1/2 guide](https://arcprize.org/guide/1)
   - Relevant for abstraction/generalization tasks and for the need to protect private holdouts, declare tools, and avoid treating public-set tuning as independent evidence.
   - Limitation: ARC is one evaluation family, not a complete measure of general-purpose intelligence or language competence.

## Google Gemini Neon and the research-collaboration environment

10. **Google Gemini Neon documentation.** [Model documentation](https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon) · [Developer guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-4-neon) · [Model catalogue](https://docs.cloud.google.com/gemini/platform/models/google-models)
    - Current official model ID in the documentation: `gemini-4-neon`.
    - Use it as a cloud-based research collaborator; do not make it a hidden dependency of the new model's inference path.
    - Recheck access, model ID, API behavior, terms, pricing and retention before each new research campaign because provider details can change.

11. **Anthropic Claude Code / API router setup.** The user has stated that DeepSeek is reached through an API router from Claude Code. The exact router and model alias have not been specified in this programme document.
    - Record the exact router, provider, model ID, API-compatible protocol, date and configuration in experiment/session metadata.
    - Do not assume OpenRouter or direct local model hosting. Claude Code is the local coding workspace/client in this setup.
