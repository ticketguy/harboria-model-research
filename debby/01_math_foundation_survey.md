# Clean-Room Mathematical Survey: Zero-Attention Foundations for a CPU-First Language Model

> **Research Mandate:** Mathematics first. Architecture second. Implementation third.  
> **Constraints:** Strictly zero-attention (no global softmax $QK^T$), pure C11/C++ from scratch (explicit forward/backward math, bare-metal CPU execution), and rigorous falsification against strong baselines.

---

## Part I — Mathematical Autopsy of a Standard Transformer LLM

Before replacing the Transformer, we must isolate the exact mathematical job each of its 7 components performs—and where each one leaks compute, memory, or expressivity.

| LLM Component | Underlying Math | Computational Job | Core Weakness / Bottleneck |
| :--- | :--- | :--- | :--- |
| **Token Embedding** | Lookup table $\mathbb{Z}_V \to \mathbb{R}^d$ | Maps discrete symbols to vectors | Additive composition causes collisions (`"red key"` $\approx$ `"red coin"`). |
| **Positional Encoding (RoPE)** | Block-$2\times 2$ $SO(2)$ rotations | Injects relative distance via phase difference | Extrapolation degrades out-of-distribution; encodes *position*, not *causal state*. |
| **Self-Attention** | Kernel regression / Nadaraya–Watson estimator with $\exp(q^T k / \sqrt{d})$ | Dynamic content-addressed retrieval & token mixing | $O(L^2 d)$ prefill, $O(L d)$ KV cache growth; fixed-depth $TC^0$ circuit limit (fails arbitrary-length non-commutative state tracking like $S_5$). |
| **FFN (SwiGLU)** | Gated bilinear + piecewise-smooth projection | Static key-value factual memory & nonlinear channel mixing | Weights are frozen at inference; cannot dynamically store or overwrite new facts. |
| **Residual Connection** | Forward Euler step $x_{l+1} = x_l + f(x_l)$ | Gradient highway & iterative refinement | Non-conservative; norm drifts unboundedly across depth. |
| **RMSNorm / LayerNorm** | Projection onto sphere $\sqrt{d}\,x/\|x\|_2$ | Rescues Euler drift & bounds Jacobian spectrum | Destroys magnitude/confidence information; ad-hoc stability patch. |
| **Training (BPTT + AdamW)** | Reverse-mode chain rule + diagonal 2nd-moment preconditioning | Global credit assignment | Requires $O(L)$ activation memory; ignores cross-parameter / cross-key covariance. |

**Key takeaway:** A Transformer succeeds because **Attention does three jobs at once**: (1) temporal transport across distance, (2) dynamic variable binding/retrieval, and (3) smooth gradient routing. Any zero-attention architecture that tries to replace all three with a *single* mathematical trick (e.g., plain FFT, plain diagonal SSM, or plain hard WTA) fails on the jobs that trick cannot express. A true replacement must cover **all four computational pillars**:

1. **Temporal Transport & Multi-Scale Decay** (carrying information across horizons $L \in [1, 10^5]$).
2. **Non-Commutative State Mutation** (swaps, overwrites, syntax/scope tracking, algorithmic state).
3. **Collision-Resistant Binding & De-Correlated Retrieval** (storing and querying dense, overlapping facts without cross-talk).
4. **Stable Dynamics & Fast CPU Trainability** (bounded norms, clean gradients, cache-friendly BLAS-3/SIMD loops).

---

## Part II — Survey of Mathematical & Physical Substitutions

Every candidate below is evaluated on its **exact math**, **what it replaces**, **genuine advantage**, **honest failure mode**, and **bare-metal C11 CPU cost**.

---

### 1. Discrete Mathematics: Sets, Combinations, Permutations & Group Theory

#### A. Permutation Groups ($S_n$) & Group Actions
* **Math:** Model state transitions as elements of a non-abelian group $G$ acting on state $s$:
  $$s_t = g(x_t) \cdot s_{t-1}, \qquad g(x_t) \in G$$
  Every permutation in $S_n$ factors into transpositions $(i\;j)$, and every transposition is a Householder reflection along $u = (e_i - e_j)/\sqrt{2}$.
* **Replaces:** Attention's positional shuffling and diagonal SSM recurrences (which commute: $D_1 D_2 = D_2 D_1$, provably failing $S_5$ state tracking).
* **Advantage:** Exact, norm-preserving, non-commutative state updates ($g_1 g_2 \neq g_2 g_1$) capable of tracking arbitrary-length swaps, stacks, and parity.
* **Trap:** Exact discrete group elements are non-differentiable. Relaxing them to continuous matrices ($O(d)$) introduces continuous drift off the discrete group manifold over long horizons unless paired with a contractive attractor or discrete snapping.
* **C11 CPU Cost:** $O(d)$ per rank-1 Householder reflection; $O(d_s^2)$ for block group actions.

#### B. Sets, $k$-Combinations & Sparse Distributed Addressing (Kanerva SDM / Bloom Sets)
* **Math:** Represent an entity or address not as a single slot index $i \in \{1, \dots, M\}$, but as a **$k$-combination** (a $k$-hot subset $A \subset \{1, \dots, M\}$ with $|A| = k$).
  * Number of unique addresses:
    $$\binom{M}{k} = \frac{M!}{k!(M-k)!}$$
    For $M = 1024, k = 4$, there are $\approx 4.5 \times 10^{10}$ distinct composite addresses sharing just $1024$ physical fibres!
  * Intersection of two sets $|A \cap B|$ gives a **natural graded similarity** (unlike hard WTA's `0`-or-`1` Voronoi cliff).
* **Replaces:** Hard winner-take-all (WTA) slot routing and flat softmax lookup.
* **Advantage:** Graceful degradation under noise (flipping 1 of $k$ active fibres still leaves $k-1$ intact) and exponential addressing capacity without growing routing table size.
* **Trap:** Overlapping fibres create background cross-talk that scales with load factor $\alpha = n k / M$; requires either **Delta erasure** per fibre or a sparse threshold/attractor readout.
* **C11 CPU Cost:** Very fast—sparse bitmask/index scatter-gather over $k \ll M$ active slots ($k = 4\text{–}8$).

---

### 2. Algebras: Linear, Multilinear, Clifford, VSA & Tropical

#### A. Generalized Householder-Delta & Compact WY Algebra
* **Math:** The rank-1 generalized Householder-Delta operator on state matrix $S \in \mathbb{R}^{d_v \times d_k}$ with unit key $k_t$:
  $$S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T, \qquad \beta_t \in [0, 2]$$
  * $\beta_t \in (0, 1]$: selective erasure & overwrite (contractive projection).
  * $\beta_t = 2$: exact orthogonal Householder reflection (eigenvalue $-1$ along $k_t$).
  * **Compact WY Theorem (Bischof & Van Loan, 1987):** Any product of $C$ rank-1 Householder-Delta operators $A_1 A_2 \cdots A_C$ compresses into a single block rank-$C$ operator:
    $$\prod_{i=1}^{C} (I - \beta_i k_i k_i^T) = I - K T K^T$$
    where $K \in \mathbb{R}^{d_k \times C}$ holds the chunk's keys and $T \in \mathbb{R}^{C \times C}$ is lower-triangular computed in $O(C^2 d_k)$.
* **Replaces:** Self-attention's key-value retrieval *and* sequential RNN bottlenecks.
* **Advantage:** Unifies erasure + non-commutative reflection in one $O(d^2)$ state; **Compact WY turns sequential token updates into cache-optimal BLAS-3 GEMM chunks** during training on CPU.
* **Trap:** Still suffers linear cross-talk $-\beta \rho (S k_2 - v_2)$ when keys are correlated ($\rho = k_1^T k_2 \neq 0$), and rank saturates once active facts exceed $d_k$.
* **C11 CPU Cost:** Inference: $O(d_v d_k)$ FMA per token (pure L1/L2 cache); Chunked training: BLAS-3 GEMM.

#### B. Clifford / Geometric Algebra ($Cl(p, q, r)$) & Quaternions
* **Math:** Equip a vector space with the **geometric product**:
  $$ab = a \cdot b + a \wedge b$$
  * $a \cdot b$ (symmetric inner product): scalar similarity.
  * $a \wedge b$ (antisymmetric outer/wedge product, $a \wedge b = -b \wedge a$): an **oriented bivector** representing the *ordered* binding of $a$ and $b$.
  * **Rotors** $R = \exp(-\frac{\theta}{2} B)$ (where $B$ is a unit bivector) transform multivectors via the sandwich product $x' = R x \tilde{R}$, preserving norms and orientation strictly on the manifold.
* **Replaces:** RoPE (generalized from 2D $SO(2)$ planes to arbitrary coupled planes), dense projection matrices (via rotor sandwiches), and unordered additive feature composition.
* **Advantage:** Antisymmetry ($a \wedge b \neq b \wedge a$) encodes **subject-vs-object order natively** (`"dog bites man"` $\neq$ `"man bites dog"`), and rotors are inherently non-commutative and norm-preserving.
* **Trap:** Full $Cl(d)$ has dimension $2^d$—computationally impossible for large $d$. It is **only viable in block-factored low dimensions** (e.g., $M$ parallel blocks of $Cl(3,0)$ with $8$ scalars each, or $Cl(0,2) \cong \mathbb{H}$ quaternions with $4$ scalars each).
* **C11 CPU Cost:** Block-$Cl(3,0)$ or Quaternion ($4$-wide / $8$-wide) maps *directly* onto AVX2 `float[8]` SIMD registers!

#### C. Vector Symbolic Architectures (VSA) / Holographic Reduced Representations (HRR)
* **Math:** Bind two concepts (`color`, `object`) via circular convolution (or elementwise complex phase multiplication in Fourier space):
  $$k_{\text{red\_key}} = k_{\text{red}} \circledast k_{\text{key}} = \mathcal{F}^{-1}\big(\mathcal{F}(k_{\text{red}}) \odot \mathcal{F}(k_{\text{key}})\big)$$
* **Replaces:** Additive token/feature combination (the root cause of `"red key"` colliding with `"red coin"`).
* **Advantage:** Bound products are **quasi-orthogonal** to both inputs and to partially overlapping composites: $(k_{\text{red}} \circledast k_{\text{key}})^T (k_{\text{red}} \circledast k_{\text{coin}}) \approx 0$ in high dimensions! Unbinding is exact in expectation via correlation.
* **Trap:** Pure additive bundling of $n$ bound pairs into one vector degrades as $O(\sqrt{n/d})$. VSA should be used **specifically as the key-binding frontend** feeding a Delta/Kalman matrix memory, *not* as the sole storage vector.
* **C11 CPU Cost:** $O(d)$ elementwise complex multiply if keys live directly in the frequency/phase domain (FHRR—Fourier Holographic Reduced Representations), avoiding FFTs entirely!

#### D. Tropical Algebra (Max-Plus Semiring)
* **Math:** Replace $(+, \times)$ with $(\max, +)$:
  $$(A \otimes_{\text{trop}} x)_i = \max_j (A_{ij} + x_j)$$
* **Replaces:** Softmax attention weighting and ReLU/MLP piecewise-linear routing.
* **Advantage:** Exact hard-max routing and Viterbi/shortest-path dynamic programming natively as matrix ops; **zero `exp()` calls**, pure `fmaxf` + `add` SIMD instructions on CPU.
* **Trap:** Piecewise-constant gradients (zero gradient to all non-winning paths), making end-to-end training brittle without Log-Sum-Exp temperature annealing ($\tau \to 0$).
* **C11 CPU Cost:** Fastest possible CPU primitive (branchless SIMD `max`/`add`).

---

### 3. Integral Transforms: Fourier Series, Laplace Transforms & Wavelets

#### A. Fourier Series & Spectral Convolutions
* **Math:** Expand sequence dynamics in pure imaginary exponentials $e^{i\omega t}$; convolution becomes multiplication in frequency space: $\mathcal{F}(x * h) = \mathcal{F}(x) \odot \mathcal{F}(h)$.
* **Replaces:** Long-range token mixing (e.g., FNet, Hyena).
* **Advantage:** $O(L \log L)$ global mixing with zero attention matrix.
* **Trap (Critical):** Standard Fourier mixing is **Linear Time-Invariant (LTI)**—the filter $h$ does not depend on the content of the tokens! An LTI filter cannot decide *"remember this specific entity name, ignore the next 50 filler words."* Fourier alone fails hard on selective associative recall.
* **C11 CPU Cost:** $O(L \log L)$ via radix-2 FFT, but **non-causal** unless zero-padded and chunked; inefficient for token-by-token autoregressive decoding.

#### B. Laplace Transform & Continuous-Time State Spaces
* **Math:** Extend Fourier from the imaginary axis $s = i\omega$ to the **complex $s$-plane** $s = -\alpha + i\omega$ ($\alpha > 0$ = decay rate, $\omega$ = oscillation frequency):
  $$X(s) = \int_0^\infty x(t) e^{-st}\,dt$$
  A rational transfer function with $N$ complex poles $s_k = -\alpha_k + i\omega_k$ expands via partial fractions into $N$ parallel first-order linear ODEs:
  $$\dot{h}_k(t) = (-\alpha_k + i\omega_k) h_k(t) + b_k u(t)$$
  * Making the step size $\Delta_t$ or poles $(-\alpha_k(u_t), \omega_k(u_t))$ **input-dependent** breaks LTI rigidity and turns the Laplace bank into a **selective multi-scale temporal integrator** (simultaneously holding short-term syntax at large $\alpha_k$, medium-term clauses, and long-term themes at $\alpha_k \approx 0$).
* **Replaces:** Positional encodings (RoPE/ALiBi) and long-range attention decay.
* **Advantage:** Mathematically optimal polynomial/exponential history compression (HiPPO / Legendre / Laguerre bases) in **$O(1)$ per token** on CPU.
* **Trap:** Diagonal complex poles still **commute**, so Laplace banks alone cannot perform non-commutative $S_5$ swaps or exact key-value overwrites. They belong paired with a non-commutative state/memory operator.
* **C11 CPU Cost:** $O(N)$ complex multiply-adds per channel per token—extremely fast on CPU.

#### C. Causal Wavelet / Multiresolution Trees (Haar / Lifting Scheme)
* **Math:** Decompose a signal into dyadic time-frequency scales ($2^0, 2^1, 2^2, \dots$) using local difference (detail) and average (approximation) filters.
* **Replaces:** Hierarchical chunking / pyramidal attention.
* **Advantage:** $O(L)$ total work (faster than FFT) with **both time and frequency localization**, naturally matching language hierarchy (tokens $\to$ phrases $\to$ sentences $\to$ paragraphs).
* **Trap:** Standard wavelets are non-causal and shift-variant; requires causal lifting steps and learned nonlinear gating to be content-selective.
* **C11 CPU Cost:** $O(1)$ amortized per token using a $\log_2 L$ ring-buffer stack.

---

### 4. Calculus: Differentiation Rules, Integration & Online Estimation

#### A. Integration Schemes (Replacing Forward Euler Residuals)
Standard residual networks use Forward Euler ($x_{t+1} = x_t + f(x_t)$), which injects artificial energy and forces RMSNorm everywhere. Better numerical integrators solve stability at the equation level:

| Integrator | Update Rule | Mathematical Property | Best Role |
| :--- | :--- | :--- | :--- |
| **Zero-Order Hold (ZOH)** | $h_t = e^{\Delta A} h_{t-1} + A^{-1}(e^{\Delta A} - I) B u_t$ | Exact for piecewise-constant inputs | Selective Laplace multi-scale decay banks. |
| **Bilinear / Tustin** | $h_t = (I - \frac{\Delta}{2}A)^{-1}(I + \frac{\Delta}{2}A) h_{t-1} + \dots$ | Maps $\text{Re}(s) < 0$ strictly inside $|z| < 1$ (A-stable) | Guaranteed stable recurrent transitions for any step size $\Delta$. |
| **Störmer–Verlet (Leapfrog)** | $p_{t+\frac{1}{2}} = p_t - \frac{\Delta}{2}\nabla_q V(q_t)$<br>$q_{t+1} = q_t + \Delta p_{t+\frac{1}{2}}$<br>$p_{t+1} = p_{t+\frac{1}{2}} - \frac{\Delta}{2}\nabla_q V(q_{t+1})$ | **Symplectic** (preserves phase-space volume & bounded Hamiltonian) | Deep layer stacks & long-horizon state transport without norm blowup. |
| **Lie-Group / Cayley** | $Q_t = (I - \frac{\Delta}{2}\Omega_t)(I + \frac{\Delta}{2}\Omega_t)^{-1}$ ($\Omega_t^T = -\Omega_t$) | Stays strictly on $SO(d)$ to machine precision | Exact non-commutative state rotation. |

#### B. Differentiation Rules & Better Credit Assignment
* **Implicit Differentiation (Deep Equilibrium / Fixed-Point Layers):**
  If a memory cleanup or reasoning block iterates to a fixed point $z^* = f_\theta(z^*, x)$, the **Implicit Function Theorem** gives exact gradients without storing the iteration trajectory:
  $$\frac{\partial \mathcal{L}}{\partial \theta} = \frac{\partial \mathcal{L}}{\partial z^*} \big(I - J_{f,z}(z^*)\big)^{-1} \frac{\partial f}{\partial \theta}$$
  *Trade-off:* $O(1)$ memory in depth, but requires $f$ to be a contraction ($\|J_{f,z}\| < 1$) and solving a linear system (e.g., Neumann/Broyden iterations) in the backward pass.
* **Adjoint Sensitivity Method (Continuous-Time Backprop):**
  Computes exact gradients through an ODE $\dot{h} = f(h, t, \theta)$ in $O(1)$ memory by integrating an adjoint state $\dot{a} = -a^T \frac{\partial f}{\partial h}$ backward.
  *Warning:* Strictly dissipative (forgetting) systems become *unstable* when integrated backward; only numerically exact for **reversible / symplectic** dynamics or with periodic checkpoints.
* **Second-Order Online Differentiation — Recursive Least Squares (RLS) / Kalman Memory:**
  > [!IMPORTANT]
  > This is one of the highest-leverage substitutions in this entire survey.

  Standard DeltaNet performs **1st-order SGD** at inference time on the associative recall objective $\min_S \frac{1}{2}\|S k_t - v_t\|^2$, which leaves linear cross-talk $-\beta \rho (S k_2 - v_2)$ whenever keys are correlated ($\rho = k_1^T k_2 \neq 0$).
  
  **Recursive Least Squares (RLS)** maintains the inverse key-covariance (precision) matrix $P_t = (\sum_{\tau \le t} \lambda^{t-\tau} k_\tau k_\tau^T + \delta I)^{-1}$ via the **Sherman–Morrison formula** in $O(d_k^2)$ per step (zero matrix inversions!):
  $$g_t = \frac{P_{t-1} k_t}{\lambda + k_t^T P_{t-1} k_t}, \qquad S_t = S_{t-1} + (v_t - S_{t-1} k_t)\, g_t^T, \qquad P_t = \frac{1}{\lambda}\big(P_{t-1} - g_t k_t^T P_{t-1}\big)$$
  * **What this achieves mathematically:**
    1. **Exact de-correlation:** $g_t$ automatically orthogonalizes each new write against *all* previously stored correlated keys (`"red key"` vs. `"red coin"`), minimizing cross-talk!
    2. **Principled surprise & uncertainty gating:** The innovation $e_t = v_t - S_{t-1} k_t$ is zero when a fact is already known, and the gain magnitude $k_t^T P_{t-1} k_t$ is large for *novel* keys and small for redundant noise—replacing opaque scalar write gates with exact Bayesian/control-theoretic mechanics.
    3. **Forgetting factor $\lambda \in (0, 1]$:** Gives smooth exponential recency bias when facts are superseded.
  * **C11 CPU Cost:** Only $2$ matrix-vector products + $2$ rank-1 outer products per block ($O(d_k^2 + d_v d_k)$ per step)—completely feasible on CPU with small block dimensions ($d_k = 16\text{–}64$)!

---

### 5. Physics Formulations (Genuine Mathematical Mechanics, Not Metaphors)

#### A. Damped Hamiltonian Mechanics
* **Math:** Split hidden state into **configuration $q$** (stored semantic state) and **momentum $p$** (contextual velocity/intent), governed by $H(q, p) = \frac{1}{2} p^T M^{-1} p + V_\theta(q, x)$ with controlled Rayleigh damping $-\gamma p$:
  $$\dot{q} = M^{-1} p, \qquad \dot{p} = -\nabla_q V_\theta(q, x) - \gamma(x)\, p$$
* **Replaces:** Unconstrained residual streams + RMSNorm.
* **Advantage:** Bounded energy by Lyapunov stability ($\dot{H} = -\gamma \|p\|^2 \le 0$ for constant input), smooth inertial carry-over across long sequences, and exact reversibility when $\gamma = 0$.
* **Trap:** Computing $\nabla_q V_\theta(q, x)$ adds gradient-of-potential overhead unless $V_\theta$ has a closed-form analytical derivative (e.g., quadratic/bilinear + elementwise $\log\cosh$ potential).

#### B. Damped Wave / Telegrapher's Equation (Finite-Speed Transport)
* **Math:** Unlike heat/diffusion ($\partial_t u = D \nabla^2 u$), which blurs sharp facts into average mush, the **damped wave equation**
  $$\partial_{tt} u + \gamma \partial_t u = c^2 \nabla^2 u + F(x_t)$$
  propagates sharp information packets at finite speed $c$ without dispersion blur. Discretized across channels or memory lanes, it reduces to a 2-tap recurrence ($u_{t+1}$ from $u_t, u_{t-1}$) with pure SIMD FMA ops.
* **Replaces:** Diffusive smoothing in naive RNNs and global all-to-all mixing.
* **Trap:** Wave reflections off boundaries cause echoes unless absorbing boundary conditions ($\gamma > 0$ at boundaries) or selective input gating are applied.

#### C. Statistical Mechanics: Free Energy & Local Spin Attractors (Strictly Zero-Attention)
* **Math:** A critical honesty check: **Dense Modern Hopfield Networks** ($E(x) = -\beta^{-1}\log\sum_{i=1}^L \exp(\beta \xi_i^T x) + \frac{1}{2}\|x\|^2$) have a 1-step update that is **mathematically identical to Softmax Attention**! To stay *strictly zero-attention*, energy minimization must operate on **fixed-size local spin/attractor memories** (e.g., sparse Potts spins or $p$-spin cubic/quartic interactions $E(s) = -\sum W_{ijk} s_i s_j s_k$ over a fixed state vector) rather than over all $L$ past tokens.
* **Role:** **Discrete manifold cleanup / denoising!** Remember our deduction from SSMF-v5 and Path A ($S_5$): continuous orthogonal states slowly drift off the discrete symbol manifold over long horizons. Running 1–2 steps of a local contractive attractor / Potts energy minimization snaps drifted states back onto clean semantic attractors *without* scanning sequence history.

#### D. Heat Equation vs. Reaction–Diffusion PDEs
* **Pure Heat / Diffusion ($\partial_t u = D \nabla^2 u$):**
  * *Why pure heat fails for exact memory:* Diffusion is strictly **entropy-increasing and irreversible**—high-frequency spatial modes decay as $e^{-D k^2 t}$. Applying pure diffusion to working memory blurs sharp facts (`"red key" → "vault"`) into uniform average mush.
  * *Where heat genuinely fits:* **Anisotropic / Perona–Malik diffusion** ($\partial_t u = \nabla \cdot (g(\|\nabla u\|)\nabla u)$), where diffusivity $g \to 0$ across sharp semantic boundaries (preserving distinct entities) while smoothing noise *within* a concept cluster.
* **Reaction–Diffusion ($\partial_t u = D \nabla^2 u + R(u, x_t)$):**
  * Pairing diffusion with a local nonlinear **reaction term** $R(u)$ (e.g., Allen–Cahn / bistable double-well $R(u) = u - u^3$) counteracts blur by forming self-stabilizing localized patterns (**Turing patterns / solitary pulses**). On CPU, this is a cheap 1D stencil + cubic nonlinearity that acts as a spatial denoising attractor across memory lanes.

#### E. Fluid Flow: Advection, Continuity Equation & Incompressible Transport
* **Advection ($\partial_t u + v \cdot \nabla u = 0$):** Unlike heat diffusion, pure advection transports sharp information packets along a learned velocity field $v(x_t)$ **without blurring them**—a physical model of shifting/routing context along a memory manifold.
* **Continuity Equation / Conservation of Mass ($\partial_t \rho + \nabla \cdot (\rho v) = 0$):** Enforces strict **conservation of memory budget / routing mass** across slots via local flux exchanges $J_{i \to j}$ (closely connected to **Optimal Transport / Wasserstein gradient flow**). Rather than normalizing globally with softmax, slots exchange mass conservatively.
* **Incompressible Flow ($\nabla \cdot v = 0$, Euler / Navier–Stokes):** Divergence-free velocity fields preserve phase-space volume (preventing activation collapse or explosion, analogous to symplectic mechanics). *Trap:* Full nonlinear Navier–Stokes advection $(v \cdot \nabla) v$ generates shocks/turbulence that destabilize explicit discrete time steps unless stabilized by upwind/Lax–Wendroff schemes and restricted to low-dimensional structured grids.

#### F. Thermodynamics: Helmholtz Free Energy, Langevin Dynamics & Landauer's Principle
* **Helmholtz / Variational Free Energy ($F = U - T S$):**
  $$F(p) = \underbrace{\sum_i p_i E_i}_{\text{internal energy } U \text{ (factual precision)}} - T \underbrace{\left(-\sum_i p_i \log p_i\right)}_{\text{entropy } S \text{ (capacity spread)}}$$
  Directly resolves the **routing collapse vs. sharp addressing** dilemma: minimizing $U$ drives sharp slot selection, while the $-TS$ term prevents all writes from collapsing into a single slot. Annealing temperature $T$ during inference shifts smoothly from broad search to sharp commit.
* **Landauer's Principle (Reversible vs. Dissipative Computation):**
  In thermodynamics, logically **reversible** state transitions (permutations, $S_5$ swaps, preserving intact facts) produce zero entropy ($\Delta S = 0 \implies$ orthogonal/symplectic dynamics, $\beta = 2$), whereas logically **irreversible** state transitions (overwriting a superseded fact, erasing a stale slot) *must* dissipate energy ($\gamma > 0$ damping or Delta erasure $\beta \in (0, 1]$). This gives a first-principles physical reason why a complete neural computer **cannot be purely conservative or purely diffusive**—it must selectively switch between reversible transport and dissipative erasure!
* **Fokker–Planck / Langevin Dynamics ($dx = -\nabla U(x)\,dt + \sqrt{2T}\,dW_t$):** Governs noisy state evolution and controlled thermal escape from spurious local minima during iterative retrieval cleanup.

---

## Part III — Master Substitution Matrix

| Standard Transformer Role | Best Zero-Attention Mathematical Replacement | Complexity (Inference / Step) | Primary Risk to Falsify |
| :--- | :--- | :--- | :--- |
| **Positional Encoding (RoPE)** | **Selective Laplace Complex-Pole Bank** ($s = -\alpha(u) + i\omega(u)$) + ZOH/Bilinear discretization | $O(d)$ | Commutative; cannot replace relational state swaps alone. |
| **Token Mixing / Long-Range Transport** | **Damped Hamiltonian (Leapfrog)**, **Advection / Telegrapher Wave**, or Multi-Scale Laplace | $O(d)$ | Fixed capacity ceiling on arbitrary lossless copying. |
| **Dynamic KV Retrieval & Overwrite** | **Block RLS / Kalman Memory** (Sherman–Morrison de-correlated Delta) + **Householder-Delta** ($\beta \in [0, 2]$) | $O(M_{\text{active}} d_s^2)$ | Subspace rank saturation when active facts $> d_s$; numerical drift in $P_t$ (needs stabilized update). |
| **Compositional Feature Binding** | **Fourier-Domain VSA / Block-Clifford Wedge ($a \wedge b$)** | $O(d)$ | Needs nonlinear/attractor readout to decode bundled products. |
| **Routing / Sparsity / Mass Conservation** | **$k$-Combination Sparse Addressing** + **Helmholtz Free-Energy ($F = U - TS$)** & **Continuity Flux** | $O(k d_s^2)$ | Routing collapse under SGD if temperature $T$ is too low. |
| **Residual + RMSNorm Stability** | **Symplectic (Störmer–Verlet)**, **Incompressible Flow**, or **Orthogonal / Householder** transitions | $O(d)$ | Pure conservation never forgets noise unless paired with Landauer-style selective dissipation. |
| **Long-Horizon Denoising** | **Reaction–Diffusion (Allen–Cahn)** / **Local Spin Attractors** (strictly zero-attention) | $O(d)$ | Over-strong attraction can lock onto wrong discrete basin. |
| **Training Parallelism** | **Compact WY Block Representation** ($I - K T K^T$) | BLAS-3 GEMM over chunk $C$ | Backward pass complexity in pure C11 (requires finite-difference verification). |

---

## Part IV — Three Clean-Room Architecture Candidates (Zero-Attention, Pure C11)

Rather than combining every formula at once into an unanalyzable monolith, this survey points to **three distinct, mathematically pure candidate architectures**—each testing a different core hypothesis:

### Candidate 1: **Algebraic Rotor-Householder Fabric** *(Group Theory + Clifford/VSA + Compact WY)*
* **Hypothesis:** Non-commutative algebra + antisymmetric key binding is the primary missing ingredient in sequence models.
* **Core equations:**
  * Keys formed via **FHRR/Clifford bilinear binding** (solving `"red key"` vs. `"red coin"` collision).
  * State updated via **$k$-combination sparse top-$k$ blocks** of **Generalized Householder-Delta** ($\beta_t \in [0, 2]$) with **Compact WY** chunked training.
* **Strength:** Provably expressive on $S_5$ swaps, variable mutations, and compositional recall; very fast CPU cache footprint.
* **Open risk:** Correlated-key cross-talk if binding isn't orthogonal enough; potential continuous drift at $L \gg L_{\text{train}}$.

### Candidate 2: **Kalman–Laplace Predictive State Machine** *(Laplace ODEs + Recursive Least Squares / Control Theory)*
* **Hypothesis:** Memory failure in recurrent models is fundamentally an **estimation & interference** problem (key correlation + ad-hoc gating), best solved by control theory.
* **Core equations:**
  * **Selective Laplace complex-pole bank** handles multi-scale temporal context and syntax in $O(d)$.
  * **Block RLS / Kalman associative memory** maintains $(S_t, P_t)$ per sparse block, updating via innovation $e_t = v_t - S_{t-1} k_t$ and Sherman–Morrison gain $g_t$, with learned forgetting factor $\lambda_t \in (0, 1]$ and optional Householder reflection mode.
* **Strength:** Mathematically cancels correlated-key interference and replaces ad-hoc write gates with exact uncertainty/surprise gating.
* **Open risk:** Maintaining symmetric positive-definiteness of $P_t$ in `float32` over thousands of steps (solvable via stabilized/factored update); slightly higher flops per slot ($2\times$ DeltaNet).

### Candidate 3: **Damped Symplectic–Attractor Network** *(Hamiltonian Mechanics + Telegrapher Waves + Local Potts Cleanup)*
* **Hypothesis:** Deep and long-horizon degradation comes from non-conservative Euler dynamics and off-manifold drift, best solved by physics-preserving integrators + discrete cleanup attractors.
* **Core equations:**
  * Split state $(q_t, p_t)$ evolved via **Damped Störmer–Verlet** integration with closed-form potential gradients.
  * Local **contractive Potts / sparse spin cleanup** periodically snaps drifted continuous representations back onto discrete attractors.
* **Strength:** Intrinsic norm/energy conservation without LayerNorm hacks; prevents long-horizon drift off discrete states.
* **Open risk:** Harder to achieve exact 1-shot key-value overwrite compared to explicit matrix memories (Candidates 1 & 2).

---

### Recommended Falsification Protocol (Before Scaling Any Candidate)

Every candidate we build in pure C11/C++ must pass **four strict gates** against an honest **NoPE/ALiBi Transformer baseline** (trained to convergence on the same CPU budget):

1. **Gradient & Stability Verification:** Every analytical backward pass verified to $< 10^{-5}$ relative error against central finite differences in `double`, plus 10,000-step long-horizon numerical stability check (no NaNs, no $P_t$ indefiniteness).
2. **Gate A — Non-Commutative State Tracking ($S_5$ + Overwrites):** Train at $L = 10$, test exact extrapolation at $L = 64, 128, 512$.
3. **Gate B — Correlated-Key & Alias Stress Test:** Unique `(entity, attribute, value)` targets with compositional overlap (`color × object × owner`) and coreference aliases (`"the red key"` $\to$ `"it"`), plus superseded vs. multi-valued facts.
4. **Gate C — Real Language & CPU Iso-Compute Benchmark:** Character/byte or subword language modeling on real English text with embedded factual-recall probes, measuring **answer-token NLL**, **exact EAV accuracy**, **perplexity**, and **bare-metal CPU `µs/token`**.
