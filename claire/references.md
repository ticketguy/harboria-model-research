# References

**Deliverable supporting file.** Citations are to primary papers, technical reports, and original implementations where possible. Preprints and technical reports are marked. This list was compiled without live web access; verify bibliographic details (venue, year, arXiv ID) against DOI/arXiv records before external publication.

---

## A. Transformer baseline, scaling, and general framing

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 30*.
- Brown, T. B., et al. (2020). Language Models are Few-Shot Learners. *NeurIPS 33*.
- Touvron, H., et al. (2023). LLaMA: Open and Efficient Foundation Language Models. *arXiv:2302.13971*.
- Kaplan, J., et al. (2020). Scaling Laws for Neural Language Models. *arXiv:2001.08361*.
- Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models. *NeurIPS 35*. arXiv:2203.15556.
- Wei, J., et al. (2022). Emergent Abilities of Large Language Models. *Transactions on Machine Learning Research*.
- Schaeffer, R., Miranda, B., & Koyejo, S. (2023). Are Emergent Abilities of Large Language Models a Mirage? *NeurIPS 36*.
- Hooker, S. (2021). The Hardware Lottery. *Communications of the ACM*, 64(12), 58–65.
- Wolpert, D. H., & Macready, W. G. (1997). No Free Lunch Theorems for Optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), 67–82.
- Olsson, C., et al. (2022). In-context Learning and Induction Heads. *Transformer Circuits Thread*. arXiv:2209.11895.
- Yun, C., Bhojanapalli, S., Rawat, A. S., Reddi, S., & Kumar, S. (2020). Are Transformers Universal Approximators of Sequence-to-Sequence Functions? *ICLR 2020*.
- Pérez, J., Barceló, P., & Marinkovic, J. (2021). Attention is Turing-Complete. *Journal of Machine Learning Research*, 22(75), 1–35.
- Dehghani, M., et al. (2019). Universal Transformers. *ICLR 2019*.
- Giannou, A., Rajput, S., Sohn, J.-Y., Lee, K., & Papailiopoulos, D. (2023). Looped Transformers as Programmable Computers. *ICML 2023*.
- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. *arXiv:1911.02150*. (Multi-query attention)
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *EMNLP 2023*.
- Child, R., Gray, S., Radford, A., & Sutskever, I. (2019). Generating Long Sequences with Sparse Transformers. *arXiv:1904.10509*.
- Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. *arXiv:2004.05150*.
- Zaheer, M., et al. (2020). Big Bird: Transformers for Longer Sequences. *NeurIPS 33*.

## B. Associative memory, memory layers, and retrieval

- Hopfield, J. J. (1982). Neural Networks and Physical Systems with Emergent Collective Computational Abilities. *Proceedings of the National Academy of Sciences*, 79(8), 2554–2558.
- Amit, D. J., Gutfreund, H., & Sompolinsky, H. (1985). Storing Infinite Numbers of Patterns in a Spin-Glass Model of Neural Networks. *Physical Review Letters*, 55(14), 1530–1533.
- Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press.
- Ramsauer, H., et al. (2021). Hopfield Networks is All You Need. *ICLR 2021*. arXiv:2008.02217.
- Bricken, T., & Pehlevan, C. (2021). Attention Approximates Sparse Distributed Memory. *NeurIPS 34*. arXiv:2111.05498.
- Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing Machines. *arXiv:1410.5401*.
- Graves, A., Wayne, G., Reynolds, M., Harley, T., Danihelka, I., Grabska-Barwińska, A., et al. (2016). Hybrid Computing Using a Neural Network with Dynamic External Memory. *Nature*, 538, 471–476.
- Weston, J., Chopra, S., & Bordes, A. (2015). Memory Networks. *ICLR 2015*. arXiv:1410.3916.
- Sukhbaatar, S., Szlam, A., Weston, J., & Fergus, R. (2015). End-To-End Memory Networks. *NeurIPS 28*.
- Sukhbaatar, S., Grave, E., Bojanowski, P., & Joulin, A. (2019). Augmenting Self-attention with Persistent Memory. *arXiv:1907.01470*.
- Lample, G., Sablayrolles, A., Ranzato, M., Denoyer, L., & Jégou, H. (2019). Large Memory Layers with Product Keys. *NeurIPS 32*. arXiv:1907.05242.
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2020). Generalization through Memorization: Nearest Neighbor Language Models. *ICLR 2020*. arXiv:1911.00172.
- Borgeaud, S., et al. (2022). Improving Language Models by Retrieving from Trillions of Tokens. *ICML 2022*. arXiv:2112.04426.
- Wu, Y., Rabe, M. N., Hutchins, D., & Szegedy, C. (2022). Memorizing Transformers. *ICLR 2022*.
- Grave, E., Joulin, A., & Usunier, N. (2017). Improving Neural Language Models with a Continuous Cache. *ICLR 2017*.
- Guu, K., Lee, K., Tung, Z., Pasupat, P., & Chang, M.-W. (2020). REALM: Retrieval-Augmented Language Model Pre-Training. *ICML 2020*.
- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 33*.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. *EMNLP 2021*.
- Jégou, H., Douze, M., & Schmid, C. (2011). Product Quantization for Nearest Neighbor Search. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 33(1), 117–128.
- Joulin, A., Grave, E., Bojanowski, P., & Mikolov, T. (2017). Bag of Tricks for Efficient Text Classification. *EACL 2017*.
- Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers. *ICML 2021*. arXiv:2102.11174.
- Yang, S., Wang, B., Shen, Y., Panda, R., & Kim, Y. (2024). Parallelizing Linear Transformers with the Delta Rule over Sequence Length. *NeurIPS 37*. arXiv:2406.06484.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule. *arXiv:2412.06464* (ICLR 2025).
- Sun, Y., et al. (2024). Learning to (Learn at Test Time): RNNs with Expressive Hidden States. *arXiv:2407.04620*.

## C. Hyperdimensional computing and vector-symbolic architectures

- Kanerva, P. (1996). Binary Spatter-Coding of Ordered K-Tuples. *ICANN 1996*, LNCS 1112, 869–873.
- Kanerva, P. (2009). Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors. *Cognitive Computation*, 1(2), 139–159.
- Plate, T. A. (1995). Holographic Reduced Representations. *IEEE Transactions on Neural Networks*, 6(3), 623–641.
- Smolensky, P. (1990). Tensor Product Variable Binding and the Representation of Symbolic Structures in Connectionist Systems. *Artificial Intelligence*, 46(1–2), 159–216.
- Gayler, R. W. (2003). Vector Symbolic Architectures Answer Jackendoff's Questions for Cognitive Science. *Proceedings of the ICCS/ASCS Joint International Conference on Cognitive Science*.
- Sahlgren, M. (2005). An Introduction to Random Indexing. *Proceedings of the Methods and Applications of Semantic Indexing Workshop at TKE 2005*.
- Joshi, A., Halseth, J. T., & Kanerva, P. (2016). Language Geometry Using Random Indexing. *Quantum Interaction 2016*, LNCS 10106, 265–274. arXiv:1412.4224.
- Rahimi, A., Benatti, S., Kanerva, P., Benini, L., & Rabaey, J. M. (2016). A Robust and Energy-Efficient Classifier Using Brain-Inspired Hyperdimensional Computing. *ISLPED 2016*.
- Schlegel, K., Neubert, P., & Protzel, P. (2022–2023). A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures, Parts I–II. *ACM Computing Surveys*, 55(6–7).
- Frady, E. P., Kent, S. J., Olshausen, B. A., & Sommer, F. T. (2020). Resonator Networks, 1: An Efficient Solution for Factoring High-Dimensional, Distributed Representations of Data Structures. *Neural Computation*, 32(12), 2311–2331.
- Olshausen, B. A., & Field, D. J. (1996). Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images. *Nature*, 381, 607–609.

## D. Attractor networks, reservoir computing, and dynamical systems

- Boyd, S., & Chua, L. (1985). Fading Memory and the Problem of Approximating Nonlinear Operators with Volterra Series. *IEEE Transactions on Circuits and Systems*, 32(11), 1150–1161.
- Jaeger, H. (2001). The "Echo State" Approach to Analysing and Training Recurrent Neural Networks. *GMD Report 148*.
- Maass, W., Natschläger, T., & Markram, H. (2002). Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations. *Neural Computation*, 14(11), 2531–2560.
- Lukoševičius, M., & Jaeger, H. (2009). Reservoir Computing Approaches to Recurrent Neural Network Training. *Computer Science Review*, 3(3), 127–149.
- Tong, M. H., Bickett, A. D., Christiansen, E. M., & Cottrell, G. W. (2007). Learning Grammatical Structure with Echo State Networks. *Neural Networks*, 20(3), 424–432.
- Grigoryeva, L., & Ortega, J.-P. (2018). Echo State Networks Are Universal. *Neural Networks*, 108, 495–508.
- Compte, A., Brunel, N., Goldman-Rakic, P. S., & Wang, X.-J. (2000). Synaptic Mechanisms and Network Dynamics Underlying Spatial Working Memory in a Cortical Network Model. *Cerebral Cortex*, 10(9), 910–923.
- Sussillo, D., & Barak, O. (2013). Opening the Black Box: Low-Dimensional Dynamics in High-Dimensional Recurrent Neural Networks. *Neural Computation*, 25(3), 626–649.
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). Neural Ordinary Differential Equations. *NeurIPS 31*.
- Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosu, R. (2021). Liquid Time-constant Networks. *AAAI 2021*.
- Hasani, R., et al. (2022). Closed-form Continuous-time Neural Networks. *Nature Machine Intelligence*, 4, 992–1003.

## E. Sparse, structured, and memory-efficient weight representations

- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *ICLR 2017*. arXiv:1701.06538.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research*, 23(120), 1–39.
- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. *arXiv:2412.19437*.
- Mocanu, D. C., Mocanu, E., Stone, P., Nguyen, P. H., Gibescu, M., & Liotta, A. (2018). Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity Inspired by Network Science. *Nature Communications*, 9, 2383.
- Evci, U., Gale, T., Menick, J., Castro, P. S., & Elsen, E. (2020). Rigging the Lottery: Making All Tickets Winners. *ICML 2020*.
- Frankle, J., & Carbin, M. (2019). The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks. *ICLR 2019*.
- Dao, T., et al. (2019). Learning Fast Algorithms for Linear Transforms Using Butterfly Factorizations. *ICML 2019*.
- Dao, T., Chen, B., Sra, S., & Ré, C. (2022). Monarch: Expressive Structured Matrices for Efficient and Accurate Training. *ICML 2022*.
- Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot. *ICML 2023*.
- Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. *arXiv:2402.17764*.
- Bricken, T., et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*.
- Templeton, A., et al. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Transformer Circuits Thread*.
- Feldman, V. (2020). Does Learning Require Memorization? A Short Tale about a Long Tail. *STOC 2020*.

## F. Alternative learning mechanisms

- Hebb, D. O. (1949). *The Organization of Behavior*. Wiley.
- Oja, E. (1982). Simplified Neuron Model as a Principal Component Analyzer. *Journal of Mathematical Biology*, 15, 267–273.
- Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the Development of Neuron Selectivity: Orientation Specificity and Binocular Interaction in Visual Cortex. *Journal of Neuroscience*, 2(1), 32–48.
- Bi, G.-Q., & Poo, M.-M. (1998). Synaptic Modifications in Cultured Hippocampal Neurons: Dependence on Spike Timing, Synaptic Strength, and Postsynaptic Cell Type. *Journal of Neuroscience*, 18(24), 10464–10472.
- Rao, R. P. N., & Ballard, D. H. (1999). Predictive Coding in the Visual Cortex: A Functional Interpretation of Some Extra-Classical Receptive-Field Effects. *Nature Neuroscience*, 2(1), 79–87.
- Whittington, J. C. R., & Bogacz, R. (2017). An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity. *Neural Computation*, 29(5), 1229–1262.
- Millidge, B., Seth, A., & Buckley, C. L. (2022). Predictive Coding: A Theoretical and Experimental Review. *arXiv:2107.12979*.
- Scellier, B., & Bengio, Y. (2017). Equilibrium Propagation: Bridging the Gap Between Energy-Based Models and Backpropagation. *Frontiers in Computational Neuroscience*, 11, 24.
- Laborieux, A., Ernoult, M., Hirtzlin, T., & Querlioz, D. (2021). Scaling Equilibrium Propagation to Deep ConvNets by Reducing Its Gradient Estimation Bias. *Frontiers in Neuroscience*, 15, 649674.
- Lillicrap, T. P., Cownden, D., Tweed, D. B., & Akerman, C. J. (2016). Random Synaptic Feedback Weights Support Error Backpropagation for Deep Learning. *Nature Communications*, 7, 13276.
- Lillicrap, T. P., Santoro, A., Marblestone, A., Richards, B. A., & Bengio, Y. (2020). Backpropagation and the Brain. *Nature Reviews Neuroscience*, 21, 335–346.
- Nøkland, A. (2016). Direct Feedback Alignment Provides Learning in Deep Neural Networks. *NeurIPS 29*.
- Bartunov, S., Santoro, A., Richards, B. A., Hinton, G. E., & Lillicrap, T. P. (2018). Assessing the Scalability of Biologically-Motivated Deep Learning Algorithms and Architectures. *NeurIPS 31*.
- Nøkland, A., & Eidnes, L. H. (2019). Training Neural Networks with Local Error Signals. *ICML 2019*.
- Belilovsky, E., Eickenberg, M., & Oyallon, E. (2019). Greedy Layerwise Learning Can Scale to ImageNet. *ICML 2019*.
- Krotov, D., & Hopfield, J. J. (2019). Unsupervised Learning by Competing Hidden Units. *Proceedings of the National Academy of Sciences*, 116(16), 7723–7731.
- Hinton, G. (2022). The Forward-Forward Algorithm: Some Preliminary Investigations. *arXiv:2212.13345*.
- Baydin, A. G., Pearlmutter, B. A., Syme, D., Wood, F., & Torr, P. (2022). Gradients without Backpropagation. *arXiv:2202.08587*.
- Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). Evolution Strategies as a Scalable Alternative to Reinforcement Learning. *arXiv:1703.03864*.
- Illing, B., Ventura, J., Bellec, G., & Gerstner, W. (2021). Local Plasticity Rules Can Learn Deep Representations Using Self-Supervised Contrastive Predictions. *NeurIPS 34*.
- Rahimi, A., & Recht, B. (2007). Random Features for Large-Scale Kernel Machines. *NeurIPS 20*.

## G. Non-Transformer foundation model research and hybrids

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Gu, A., Goel, K., & Ré, C. (2022). Efficiently Modeling Long Sequences with Structured State Spaces. *ICLR 2022*. arXiv:2111.00396.
- Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. *arXiv:2312.00752*.
- Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *ICML 2024*. arXiv:2405.21060.
- Fu, D. Y., Dao, T., Saab, K. K., Thomas, A. W., Rudra, A., & Ré, C. (2023). Hungry Hungry Hippos: Towards Language Modeling with State Space Models. *ICLR 2023*. arXiv:2212.14052.
- Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *ICML 2020*.
- Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, Y., & Wei, F. (2023). Retentive Network: A Successor to Transformer for Large Language Models. *arXiv:2307.08621*.
- Peng, B., et al. (2023). RWKV: Reinventing RNNs for the Transformer Era. *Findings of EMNLP 2023*. arXiv:2305.13048.
- Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). xLSTM: Extended Long Short-Term Memory. *arXiv:2405.04517*.
- Poli, M., Massaroli, S., Nguyen, E., Fu, D. Y., Dao, T., Baccus, S., Bengio, Y., Ermon, S., & Ré, C. (2023). Hyena Hierarchy: Towards Larger Convolutional Language Models. *ICML 2023*. arXiv:2302.10866.
- Lee-Thorp, J., Ainslie, J., Eckstein, I., & Ontañón, S. (2022). FNet: Mixing Tokens with Fourier Transforms. *NAACL 2022*. arXiv:2105.03824.
- Tolstikhin, I., et al. (2021). MLP-Mixer: An All-MLP Architecture for Vision. *NeurIPS 34*.
- Liu, H., Dai, Z., So, D. R., & Le, Q. V. (2021). Pay Attention to MLPs. *NeurIPS 34*.
- De, S., et al. (2024). Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models. *arXiv:2402.19427*.
- Lieber, O., et al. (2024). Jamba: A Hybrid Transformer-Mamba Language Model. *arXiv:2403.19887*.
- Ren, L., et al. (2024). Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling. *arXiv:2406.07522*.
- Glorioso, P., et al. (2024). Zamba: A Compact 7B SSM-Transformer Hybrid Language Model. *arXiv:2405.16712*.
- Dong, X., et al. (2024). Hymba: A Hybrid-head Architecture for Small Language Models. *arXiv:2411.13676*.
- Arora, S., et al. (2024). Simple Linear Attention Language Models Balance the Recall-Throughput Tradeoff. *ICML 2024*. arXiv:2402.18668.
- Waleffe, R., et al. (2024). An Empirical Study of Mamba-inspired Language Models. *arXiv:2408.14960*.
- Jelassi, S., Brandstetter, J., & Li, Y. (2024). Repeat After Me: Transformers are Better than State Space Models at Copying. *ICML 2024*. arXiv:2402.01032.
- Eldan, R., & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? *arXiv:2305.07759*.
- Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to Memorize at Test Time. *arXiv:2501.00663*. (Further reading; test-time memory)

## H. Neural-symbolic systems and programme context

- Manhaeve, R., Dumančić, S., Kimmig, A., Demeester, T., & De Raedt, L. (2018). DeepProbLog: Neural Probabilistic Logic Programming. *NeurIPS 31*.
- Trinh, T. H., Wu, Y., Le, Q. V., He, H., & Luong, T. (2024). Solving Olympiad Geometry Without Human Demonstrations. *Nature*, 625, 476–482.
- Garcez, A. d'A., & Lamb, L. C. (2020). Neurosymbolic AI: The 3rd Wave. *arXiv:2012.05876*.
- Granmo, O.-C. (2018). The Tsetlin Machine – A Game Theoretic Bandit Driven Approach to Optimal Pattern Recognition with Propositional Logic. *arXiv:1804.01508*.
- ASI: A Portable, CPU-Optimized Inference Runtime for Quantized Language Models. Lila-ASI Technical Report #1 (v2.2), workspace documentation, 2026. (Engineering context only; not independently evaluated for this survey.)

---

## I. 2026 items from the programme source register (not independently verified in this pass)

These entries are copied from the existing programme package's `programme/REFERENCES.md` and are included for completeness. Verify before citing externally.

- Ok, H., & Lee, J. (2026). Weight-Space Programming Doesn't Need Transformers. *arXiv:2611.22055*. (Narrow ARC-task weight-authoring result; not a general foundation model.)
- Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). Sparks of Weight-Space Programming: LLMs Can Natively Read & Write Neural Network Weights. Author web report / preprint-style source. (Author-reported; requires replication.)
- Li, X., et al. (2025/2026). Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices. *arXiv:2512.06443*; MobiSys 2026. (Kernel and memory-layout contribution, not a new architecture.)
- Microsoft BitNet b1.58 2B 4T model card and GGUF release (2025/2026). (Ternary-weight Transformer-based baseline; CPU/low-bit reference.)
- ARC Prize, Verified Testing Policy (accessed 2026). (Evaluation holdout and leakage discipline.)

---

## Citation notes

- Venues and arXiv identifiers were recalled from the literature and should be machine-verified before publication.
- Several cited works are preprints or technical reports (marked with arXiv). They are treated as **published claims**, not established facts.
- No citation is intended to imply that a result has been independently replicated.
- Where a numeric result is quoted in the survey (e.g., Hopfield capacity, kNN-LM perplexity), it is taken from the cited primary source; consult the source for exact experimental conditions.
