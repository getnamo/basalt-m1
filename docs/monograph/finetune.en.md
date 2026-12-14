# **Chronological Evolution of Large Neural Network Fine-Tuning Methods (2018–2027): Taxonomy, Mathematical Mechanisms, Benchmarks, and Protocols**

**Author:** Aleksei Boklag · **License:** text [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), code listings MIT · Published in [basalt](https://github.com/goodmai/basalt), 3 December 2026 · Part II (continuation of [Monograph 1](evo.en.md)) · Problem book: issue [#1075](https://github.com/goodmai/basalt/issues/1075) · Translated from the Russian original with AI assistance; the [Russian version](finetune.ru.md) is authoritative. · Languages: [Русский](finetune.ru.md) · **English** · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **Introduction**

The evolution of large neural network fine-tuning between 2018 and 2027 represents a continuous transition from resource-intensive updates of all model parameters to precision adaptation of low-dimensional subspaces, hardware-native 4-bit matrices, and stochastic reasoning policies. The primary driver of this process was the exponential growth in base architecture scale—from 120M parameters in GPT-1 and 1.5B in GPT-2 to 175B in GPT-3 and an estimated 1.76T in GPT-4-class models (according to the survey by Wang et al., 2025)—which outpaced gains in accelerator VRAM capacity and memory bandwidth. Parameter-Efficient Fine-Tuning (PEFT) methods made it possible to adapt language, diffusion, and multimodal models to specialized tasks while training less than 0.01–1% of total parameters, reducing VRAM requirements by 3–16×, and frequently achieving parity with or outperforming Full Fine-Tuning (FFT).  
A direct bibliographic enumeration of over a thousand individual publications within a single analytical report is impractical; therefore, the empirical foundation of this study is built on a synthesis of scientometric slices, peer-reviewed meta-surveys, and primary sources spanning thousands of works from 2018–2026 (as of late 2026, with verified industrial trends extrapolated to 2027). The total annual volume of scientific publications on language modeling grew from 3,050 papers in 2020 to 96,922 papers in 2025; a dedicated systematic review on LLM adaptation and factual accuracy (2021–2025) indexed 818 primary articles across IEEE Xplore, arXiv, ACM DL, ScienceDirect, and SpringerLink; and a bibliometric analysis of energy-efficient small language models (2021–2026) recorded a surge from 3 papers in 2021 to 256 in 2024 and 735 in 2025. The foundational LoRA paper (Hu et al., 2021) accumulated over 26,600 citations in Semantic Scholar by 2026, and the QLoRA paper (Dettmers et al., 2023) nearly 6,500 citations (with the authors themselves training over 1,000 models within a single empirical cycle). Major taxonomic surveys in *Nature Machine Intelligence* (Ding et al., 2023; 1,387 citations), *arXiv:2403.14608* (Han et al., 2024; 837 citations), *Artificial Intelligence Review* (Wang et al., 2025; over 100 methods), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026), and *Findings of EMNLP* (Ploner & Akbik, 2026) confirm that variants of the LoRA family account for roughly 70% of all methodological innovations in modern PEFT.  
The entire history of fine-tuning divides into three technological waves. The first wave (2018–2022) solved the parameter-explosion problem, progressing from layer-wise unfreezing and plug-in bottleneck adapters to zero-inference-latency linear reparameterization (LoRA) and human-preference alignment via RLHF/PPO. The second wave (2023–2024) overcame the VRAM barrier and the optimization gap relative to full fine-tuning through 4-bit quantization (QLoRA), adaptive rank allocation (AdaLoRA), weight decomposition into magnitude and direction (DoRA), spectral initialization (PiSSA, OLoRA), gradient projection (GaLore), and elimination of reward or critic models (DPO, ORPO, SimPO, GRPO). The third wave (2025–2027) shifted the center of gravity from plain supervised fine-tuning (SFT) toward reinforcement learning on verifiable rewards for reasoning (RLVR: DeepSeek-R1, DAPO), hardware-native 4-bit training (NVFP4, MXFP4), dynamic composition of micro-adapters (MoE-LoRA, LoRA Soups), KV-cache compression co-design, and strict economic filtering in which weight updates are combined with automated prompt evolution (DSPy + GEPA).

## **Classification of Fine-Tuning Approaches**

In the meta-surveys of 2023–2026, the classical three-way division of PEFT (additive, selective, and reparameterization methods) was expanded to seven functional classes, additionally encompassing gradient memory optimization, quantization-aware training, policy alignment, and adapter composition.

| Approach Class | Core Mechanism | Representative Techniques | Trainable Parameter Share | Inference Latency | Primary Trade-off |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Full Fine-Tuning and Gradient Projection** | Updating all weights $W \in \mathbb{R}^{d \times k}$ directly or via low-rank projection of gradients and optimizer states | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100% (full-rank update) | Zero | Maximum expressivity without a low-rank ceiling, but higher risk of catastrophic forgetting |
| **2. Additive Methods (Modules and Soft Prompts)** | Injecting new sequential/parallel layers ("bottlenecks") or trainable continuous prefixes with a frozen base | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0.02–6.0% | 20–60% slowdown (except (IA)³) | High modularity, but increased inference latency and context-window consumption for prefixes |
| **3. Selective and Sparse Methods** | Unfreezing a narrow subset of existing weights or training sparse masks in spatial or wavelet domains | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0.01–0.5% | Zero (after addition) | Capable of forming full-rank updates (WaveFT), but sparse gradients are harder to vectorize in hardware |
| **4. Reparameterization (LoRA Family)** | Approximating the weight update $\Delta W$ as a product of low-rank matrices, norm decomposition, or spectral bases | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0.01–1.5% | Zero (after merging $W_0 + \Delta W$) | Optimal balance of quality and speed; high sensitivity to learning rate and module choice (all-linear) |
| **5. Quantization-Aware Fine-Tuning (Q-PEFT / FP4 QAT)** | Storing the base in 2–4 bits with on-the-fly dequantization (NF4) or native 4-bit matrix multiplications (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0.1–1.5% (or 100% in QAT) | Zero (with native FP4 or QA-LoRA) | Up to 75–79% VRAM savings, though in classic QLoRA directly merging a 16-bit adapter into a 4-bit base loses accuracy |
| **6. Preference Alignment and RL Post-Training** | Policy optimization on pairwise preferences, binary feedback, or deterministic verifiers (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Full model or LoRA (down to $r = 1$) | Zero | RL generalizes better to complex reasoning than SFT (which tends to memorize), but requires entropy control |
| **7. Composition, Merging, and Prompt Evolution** | Combining independent adapters in weight space (merging), per-token routing (MoE-LoRA), or evolutionary instruction compilation | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0% (merging / GEPA) or small router | Zero to minimal | Mitigates task conflicts ("seesaw effect") and often replaces weight training on small datasets |

The practical significance of this classification is governed by three systemic bottlenecks of neural network training: the footprint of optimizer states, the memory of base weights and activations during backpropagation, and serving latency. In early 2019–2021 studies, reducing the trainable parameter count was often equated with proportional GPU memory savings. However, large-scale empirical audits by Lialin et al. (2023) and activation analyses by Zhang et al. (2023) showed that this relationship is nonlinear: even when 99.5% of the base network's weights are frozen, backpropagation through adapters still requires storing intermediate activations, while the frozen 65B-parameter base itself in 16-bit format occupies around 130 GB. It was the sequential removal of these bottlenecks—first optimizer states, then base-weight storage, then activations, and finally reasoning quality—that dictated the entire chronological logic of the field's development.

## **2018–2019: Universal Transfer Learning and the First Additive Adapters**

### **2018: ULMFiT and the Birth of Stable Language Model Fine-Tuning**

Prior to 2018, transfer learning in natural language processing (NLP) was largely restricted to transferring static word embeddings in the first layer of a network. **ULMFiT** (*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018) demonstrated that a pretrained language model can be fine-tuned end-to-end and stably on a target task without catastrophic forgetting. The authors formulated a three-stage protocol (general-domain pretraining → domain-text language model fine-tuning → classifier fine-tuning) and introduced three algorithmic techniques that became standard practice:

> 1. **Discriminative Fine-Tuning.** Because lower layers capture general linguistic features while upper layers encode domain semantics, parameters $\theta$ are partitioned into layers $\{\theta^1, \dots, \theta^L\}$ with geometrically decaying learning rates:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> The empirically tuned divisor 2.6 protects the foundational representations of lower layers from degradation.  
> 2. **Slanted Triangular Learning Rates (STLR).** The learning rate $\eta_t$ first rises linearly over a fraction $\text{cut\_frac}$ of iterations (typically 0.1 of total steps $T$) and then decays smoothly with a min-to-max ratio $\text{ratio}$ (typically 32):
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> This schedule established the standard for modern warmup-plus-decay learning rate schedules.  
> 3. **Gradual Unfreezing.** During the classification stage, training begins with only the final layer unfrozen, after which one additional lower layer is unfrozen at each epoch.

Across six text-classification benchmarks, ULMFiT reduced error rates by 18–24% (including 23.7% on AG News), and with just 100 labeled examples matched the quality of training from scratch on a dataset 100× larger.

### **2019: Houlsby Additive Adapters (Bottleneck Adapters)**

As the industry transitioned to transformers (BERT, GPT-2), full fine-tuning was found to produce a separate multi-gigabyte weight checkpoint for every task. In 2019, Neil Houlsby and co-authors (ICML 2019) introduced **Adapter Tuning** (Houlsby adapters, *AdapterH*)—the first systematic PEFT method for transformer architectures.  
All original network weights are frozen, and compact modules with a bottleneck architecture and residual connection are inserted after the self-attention and FFN sublayers:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

where the matrix $W_{\text{down}} \in \mathbb{R}^{d \times r}$ compresses the hidden representation $h \in \mathbb{R}^d$ into dimension $r \ll d$, $f(\cdot)$ is a nonlinear activation, and $W_{\text{up}} \in \mathbb{R}^{r \times d}$ restores dimensionality. Near-zero initialization of the adapter weights guarantees that at startup the block behaves almost as an identity mapping. By training 0.1–6% of parameters, Houlsby adapters matched full fine-tuning. A leaner variant, **AdapterP** (Pfeiffer et al., 2020/2021), kept only one adapter after the FFN and LayerNorm. However, subsequent comparative analysis exposed two serious drawbacks of the family: AdapterP trailed AdapterH by up to 15 percentage points as model scale increased, and sequential insertion of layers increased inference latency by 20–60%.

## **2020: Sparse Adaptation and the Low Intrinsic Dimensionality Hypothesis**

In 2020, two new directions emerged: selective sparse updates of existing weights and a theoretical justification for compressing the adaptation space. In **Diff Pruning** (Guo et al., ACL 2020/2021), updated weights are written as $\theta = \theta_0 + \delta$, where a differentiable approximation to the $L_0$ norm is imposed on the delta vector $\delta$ via stochastic masks:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Although only about 0.5% of parameters are modified after training, training itself requires storing dense masks and full-dimensional gradients (up to 200% of base parameter count), limiting its practical adoption. That same year, Zhao et al. (EMNLP 2020) demonstrated competitive performance by learning binary masks over frozen language models.  
The key theoretical breakthrough of the year was Aghajanyan et al.'s **"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"** (2020 / ACL 2021). Optimizing a compact vector $\theta^d \in \mathbb{R}^d$ projected into full weight space $\mathbb{R}^D$ via the Fastfood transform ($\theta^D = \theta_0^D + P(\theta^d)$—the Intrinsic SAID scheme), the authors measured intrinsic dimensionality $d_{90}$ (the minimum degrees of freedom needed to reach 90% of full fine-tuning quality). For RoBERTa-base (125M parameters), $d_{90}$ was just 896 parameters (versus 0.3M in subsequent LoRA), and the larger the pretraining scale of a model, the *lower* its intrinsic dimensionality became on downstream tasks. This law directly paved the way for the conceptual breakthrough of 2021.

## **2021: The LoRA Revolution, Selective Fine-Tuning, and Soft Prompts**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

In June 2021, researchers at Microsoft Research published **LoRA** (ICLR 2022), which became the baseline standard for parameter-efficient fine-tuning. Carrying the low-intrinsic-dimensionality hypothesis over to the *increment* $\Delta W$ of each linear matrix $W_0 \in \mathbb{R}^{d \times k}$ of a transformer, LoRA freezes $W_0$ and represents the update as the product of two low-rank matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ with $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Here $\alpha$ is a scaling hyperparameter (often fixed at 16/32 or set proportionally to rank as $\alpha = 2r$) that stabilizes update magnitude as $r$ varies.  
Initialization is designed so that training starts identically to the base model: $A$ is filled with random Gaussian noise (or Kaiming uniform distribution in the Hugging Face PEFT library) and $B$ strictly with zeros, yielding $\Delta W = BA = 0$ at step zero. Its key engineering advantage was linearity of the transformation: once training finishes, the adapter folds mathematically into the base weights:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

delivering **zero inference overhead**—the model runs with the exact same latency as the original network. From an optimization-dynamics perspective, the gradients with respect to the adapter matrices take the form:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

For a small learning rate $\eta$, the effective matrix change per iteration approximates $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, meaning LoRA mathematically acts as an implicit compressor of full base-layer gradients.  
On GPT-3 175B, applying LoRA ($r = 4$ on $W_q, W_v$ projections) cut trainable parameters by 10,000× (to 4.7M, roughly 0.003–0.01% of the base), reduced training VRAM by 3× (from 1.2 TB to 350 GB), shrank checkpoint size from 350 GB to 35 MB (allowing 100 specialized adapters to fit in 354 GB instead of 35 TB), and sped up training by roughly 25% (throughput on V100 rose from 32.5 to 43.1 tokens/s). At the same time, on MNLI-matched LoRA scored 91.7% versus 89.5% for full fine-tuning.

### **Parallel Directions in 2021: BitFit, Prefix/Prompt Tuning, Compacter, and FishMask**

That same year saw alternative PEFT branches emerge that achieved adaptation without matrix factorization of weights. **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) showed that unfreezing solely the bias vectors—roughly 0.05–0.1% of parameters—achieves competitive NLU results. **Prefix-Tuning** (Li & Liang, 2021) prepended trainable continuous prefix vectors $P_K, P_V \in \mathbb{R}^{l_p \times d}$ to the keys and values of each attention layer—$\text{Attn}(Q, [P_K; K], [P_V; V])$—using an auxiliary MLP network during training to stabilize convergence. **Prompt Tuning** (Lester et al., 2021) simplified this idea to "soft tokens" solely at the network input (~0.1% of parameters), showing the gap with full fine-tuning vanishes above 10B parameters, while **P-Tuning** (Liu et al.) added flexible prompt placement with an LSTM encoder. Finally, **Compacter** (Karimi Mahabadi et al., 2021) compressed adapters to 0.05–0.07% of parameters via hypercomplex Kronecker products, and **FishMask** (Sung et al., 2021) used a diagonal Fisher information matrix approximation to selectively train the 0.01–0.5% most important weights.

## **2022: Unifying PEFT, Activation Scaling, and the Birth of RLHF**

### **A Unified View of PEFT, (IA)³, DyLoRA, and Tensor Products**

In 2022, **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) unified adapters, Prefix-Tuning, and LoRA into a common mathematical formulation modifying hidden states via $h \leftarrow h + s \cdot \Delta h$. This led to hybrid architectures such as **MAM Adapter** (combining scaled parallel adapters in FFN with prefixes in attention; 0.5% parameters) and **UniPELT** (Mao et al., ACL 2022; gated combination of LoRA, prefixes, and adapters; 1.0% parameters), though independent tests later revealed heightened hyperparameter sensitivity under resource-constrained regimes.  
Concurrently, three major alternative parameterization mechanisms emerged. **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) replaced matrix adapters with element-wise activation rescaling via three learned vectors $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Using only 0.02% of parameters, (IA)³ demonstrated that few-shot PEFT outperforms in-context learning in accuracy while being substantially cheaper at inference. **DyLoRA** (Valipour et al., 2022) introduced stochastic rank truncation (analogous to Nested Dropout), training a single $(A, B)$ pair simultaneously across a range of ranks $b \in [1, r_{\max}]$ without re-runs. Further algebraic expressivity came from **LoHa** (Hadamard product of low-rank factors) and **KronA** (Kronecker product, 0.07% parameters).

### **InstructGPT and the Rise of RLHF/PPO**

In 2022, the very objective of fine-tuning underwent a radical shift. OpenAI's **InstructGPT** study (Ouyang et al., 2022) demonstrated that supervised fine-tuning (SFT) alone is insufficient for following complex user intent, establishing the three-stage **RLHF** (*Reinforcement Learning from Human Feedback*) pipeline:

> 1. **Supervised Fine-Tuning (SFT)** on expert demonstrations to obtain a base policy $\pi_{\text{SFT}}$.  
> 2. **Reward Model Training** $r_\phi(x, y)$ on human-ranked response pairs $(y_w \succ y_l \mid x)$ under the Bradley–Terry model:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Policy Optimization via PPO (PPO-ptx):** maximizing predicted reward with a KL penalty against drifting from $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (preventing reward hacking) plus a mix of pretraining gradients:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

The effect was dramatic: human evaluators preferred outputs from an aligned 1.3B InstructGPT model over the 175B base GPT-3. However, the need to hold four heavy models in memory simultaneously (policy, reference model, reward model, and critic) and PPO instability spurred a wave of simplifications in 2023–2025.

## **2023: Quantization (QLoRA), Adaptive Ranks (AdaLoRA), Long Context, DPO, and Adapter Merging**

Following the release of open LLaMA weights, 2023 brought breakthroughs along five fronts at once: adaptive rank budgeting, 4-bit single-GPU training, context extension, critic-free preference alignment, and adapter merging.

### **AdaLoRA: Adaptive Rank Budget Allocation (Zhang et al., ICLR 2023)**

Standard LoRA assigns an identical fixed rank $r$ to every layer and matrix $(W_q, W_k, W_v, W_o, \text{MLP})$, even though modules vary sharply in their contribution to adaptation. **AdaLoRA** (Zhang et al., 2023) parameterizes the update in a form mimicking singular value decomposition (SVD) without requiring costly exact SVD at every step:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

where $P \in \mathbb{R}^{d_1 \times r}$ and $Q \in \mathbb{R}^{r \times d_2}$ represent left and right singular vectors, and $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ is the diagonal matrix of singular values. Orthogonality is enforced via a penalty in the loss:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

The importance of each triplet $(P_{*, i}, \lambda_i, Q_{i, *})$ is scored via weight-gradient product $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. To suppress stochastic noise, an exponentially smoothed sensitivity $\bar{I}^{(t)}$ and uncertainty estimate $U^{(t)}$ are introduced:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

The resulting element score $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ is aggregated per triplet. Starting from a higher initial rank $r_{\text{init}}$, a global scheduler progressively zeroes out the least significant $\lambda_i$ in "redundant" layers, reallocating the budget to critical FFN blocks and upper attention layers. On DeBERTaV3-base (GLUE), AdaLoRA (1.27M parameters) reached 89.46% average vs. 88.50% for LoRA (1.33M) and 88.25% for full fine-tuning, and at a budget below 0.1% parameters achieved +1.2% F1 on SQuAD 2.0.

### **QLoRA: 4-Bit Democratization of Fine-Tuning (Dettmers et al., NeurIPS 2023)**

While LoRA sharply cut optimizer-state memory, loading the base model itself in BF16 remained the primary barrier. **QLoRA** (Dettmers et al., May 2023) lowered VRAM requirements for fine-tuning a 65B model from over 780 GB to under 48 GB, enabling single-GPU training without degrading 16-bit training quality. QLoRA rests on three innovations:

> 1. **4-bit NormalFloat (NF4).** An information-theoretically optimal 4-bit datatype for normally distributed weights $\mathcal{N}(0, \sigma^2)$. Unlike uniform INT4, NF4's 16 quantization levels are built from quantiles of the standard normal distribution (7 negative levels, exact 0, and 8 positive levels normalized to $[-1, 1]$), concentrating resolution near zero:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Computed 16 NF4 levels: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Double Quantization (DQ).** With blockwise quantization at block size 64, FP32 scaling constants $c_2^{\text{FP32}}$ consume $32 / 64 = 0.500$ bits per parameter. Re-quantizing the scaling constants themselves into 8-bit FP8 in blocks of 256 with second-level constants $c_1^{\text{FP32}}$ cuts overhead to $8/64 + 32/(64 \cdot 256) \approx 0.127$ bits per parameter—a net saving of 0.373 bits per parameter, or about 3.03 GB for a 65B model.  
> 3. **Paged Optimizers.** Using CUDA Unified Memory to automatically page AdamW optimizer states out to system RAM during activation spikes (gradient checkpointing on long sequences) and back to VRAM on the optimizer step.

During forward and backward passes, weights are dequantized on the fly from NF4 to the compute dtype BF16, while weight gradients are computed solely for the 16-bit adapters $L_1, L_2$:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

Across 5-shot MMLU averages on LLaMA 7B–65B (Alpaca and FLAN v2), QLoRA with NF4+DQ achieved 53.1% vs. 53.0% for BF16 and 52.2% for FP4, while the fine-tuned **Guanaco 65B** model reached 99.3% of ChatGPT quality on Vicuna in 24 hours on a single GPU.  
A critical limitation of classic QLoRA remained the accuracy loss when directly merging a 16-bit adapter into a 4-bit base (requiring reloading the BF16 base to merge), as well as divergence in 2-bit mode due to initial quantization error $W - q_N(W)$. In late 2023, two targeted solutions emerged. **LoftQ** (Li et al., October 2023 / ICLR 2024) iteratively alternates residual quantization and SVD adapter initialization prior to training:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

In 2-bit NF2 mode on DeBERTaV3-base, LoftQ yielded over +8 pp on MNLI (87.3–88.0% vs. 76.5–79.9% for QLoRA) and converged reliably on CoLA (59.1–60.5), where QLoRA diverged. In turn, **QA-LoRA** (Xu et al., 2023 / ICLR 2024) aligned adapter dimensionality with quantization groups, enabling weight merging directly in quantized space without returning to FP16.

### **Other Key Innovations of 2023: Activations, Compression, Long Context, DPO, and Merging**

In parallel with QLoRA and AdaLoRA, researchers closed five other systemic bottlenecks. **LoRA-FA (Frozen-A)** (Zhang et al., August 2023) addressed *activation* memory: freezing the randomly initialized matrix $A$ and training only $B$ requires saving only the compressed projection $XA \in \mathbb{R}^{b \times s \times r}$ occupying $8 b s r L$ bytes in 16-bit format during backpropagation ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), reducing peak VRAM on LLaMA2-7B from 55.6 GB to 42.3 GB (up to 1.4× savings). **VeRA** (Kopiczko et al., October 2023 / ICLR 2024) froze shared random matrices $A$ and $B$ across all layers (reconstructed from a single seed) and left only two diagonal scaling vectors $d$ and $b$ trainable:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

cutting parameter count from $2 L_{\text{tuned}} d_{\text{model}} r$ to $L_{\text{tuned}}(d_{\text{model}} + r)$ and shrinking the adapter file by 10–100× (to hundreds of kilobytes). **rsLoRA** (Kalajdzievski, November 2023) eliminated gradient vanishing at high ranks ($r \ge 64$) by replacing the $\alpha / r$ factor with the rank-stabilized multiplier $\alpha / \sqrt{r}$:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

enabling effective upward scaling of adapter capacity.  
The context-window extension problem was tackled by **LongLoRA** (Chen et al., September 2023 / ICLR 2024). To bypass quadratic $O(n^2)$ training complexity, the method introduced **shifted sparse attention ($\text{S}^2\text{-Attn}$)**: heads are split in half, tokens in the second half are shifted by half a group size, and attention is computed locally within groups (analogous to Swin Transformer), preserving end-to-end information flow. At inference, the model reverts to standard full attention (compatible with FlashAttention-2). Notably, the authors uncovered the need to unfreeze embedding (<2% parameters) and normalization layers (≤0.004%). At 65,536 tokens, attention's share of FLOPs dropped from 72.2% to 39.4%, and on a single 8×A100 node LLaMA2-7B's context was extended to 100,000 tokens (PG-19 perplexity of 2.48–2.50 vs. 2.98–3.73 for vanilla LoRA).  
In alignment, **DPO** (*Direct Preference Optimization*, Rafailov et al., May 2023) caused a paradigm shift by eliminating both the reward model and the PPO loop. From KL-regularized reward maximization, a closed-form expression for the optimal policy follows:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Substituting into the Bradley–Terry model cancels the partition function $Z(x)$ and yields a direct classification loss over pairs $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

According to aggregated industry replications, DPO approaches PPO quality within 0.3 points on MT-Bench at roughly 10× lower compute cost.  
Finally, to merge independently trained models and adapters without noise interference or sign conflicts, **TIES-Merging** (Yadav et al., NeurIPS 2023) and **DARE** (Yu et al., 2023) were introduced. Operating on task vectors $\tau_t = \theta_t - \theta_{\text{init}}$, TIES-Merging runs three steps: (1) **Trim**—zeroing out the smallest-magnitude parameters while keeping the top $k\%$ (yielding $\hat{\tau}_t$); (2) **Elect Sign**—selecting the dominant sign by total magnitude $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$; (3) **Disjoint Merge**—averaging only nonzero $\hat{\tau}_t^p$ values matching the elected sign, yielding final weights $\theta_m = \theta_{\text{init}} + \lambda \tau_m$. **DARE** (*Drop And REscale*) first randomly drops a fraction $p$ of delta weights and rescales the remainder by $\frac{1}{1-p}$, preserving expectation while dampening collisions (the **DARE-TIES** hybrid became the standard in MergeKit and PEFT).

## **2024: Weight Decomposition (DoRA), Spectral Initialization (PiSSA/OLoRA), Gradient Projection (GaLore), and Critic-Free RL**

In 2024, the central challenges became closing the training-dynamics gap between PEFT and full fine-tuning, accelerating convergence via mathematically grounded initialization, enabling full-rank optimization on consumer GPUs, and eliminating bulky critic models.

### **DoRA: Weight Decomposition into Magnitude and Direction (Liu et al., ICML 2024 Oral)**

In **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral—1.5% acceptance), NVIDIA Research uncovered the root cause of the divergence between LoRA and full fine-tuning dynamics. Decomposing a weight matrix $W \in \mathbb{R}^{d \times k}$ into a magnitude vector $m \in \mathbb{R}^{1 \times k}$ and a directional component $V \in \mathbb{R}^{d \times k}$, they established that under full fine-tuning, magnitude and direction updates exhibit **negative correlation** (the network can subtly rotate direction without sharply altering norm), whereas in classic LoRA they are tied by **positive correlation**, constraining fine-grained tuning accuracy.  
DoRA decouples these two degrees of freedom explicitly:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

where $\|\cdot\|_c$ is the column-wise $L_2$ vector norm, $m$ is initialized to $\|W_0\|_c$ and trained directly (adding only ~0.01% parameters), and LoRA handles only the directional shift. To avoid overloading memory with a backward graph through the denominator norm, $C = \|V'\|_c$ is detached from the gradient graph (gradient detachment) with negligible loss in accuracy. After training, $W'$ folds into a single matrix with zero inference latency.  
Across eight commonsense reasoning benchmarks, DoRA outperformed LoRA across the entire LLaMA family: +3.7 pp on LLaMA-7B (78.4% vs. 74.7%), +1.0 pp on LLaMA-13B (81.5% vs. 80.5%), +2.1 pp on LLaMA2-7B (79.7% vs. 77.6%), and +4.4 pp on LLaMA3-8B (85.2% vs. 80.8%). The gain is especially pronounced at ultra-low ranks: at $r = 4$ DoRA retains 61.89% accuracy vs. 39.49% for LoRA, and at $r = 8$ it reaches 77.96% vs. 40.74%. Combining DoRA with 4-bit base quantization (**QDoRA**) enabled beating QLoRA on constrained hardware.

### **LoRA+: Learning Rate Asymmetry (Hayou et al., ICML 2024)**

Analysis of LoRA under infinite-width theory ($\mu\text{P}$, Tensor Programs; Hayou et al., February 2024) showed that because of the transposed shapes of $A \in \mathbb{R}^{r \times n}$ and $B \in \mathbb{R}^{n \times r}$, a single learning rate $\eta_A = \eta_B$ yields suboptimal feature-learning dynamics in wide networks. Maintaining $\Theta(1)$ feature updates as $n \to \infty$ requires asymmetric scaling:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

In practice, choosing a fixed multiplier $\lambda > 1$ (around 16 in typical LLM configurations) accelerates convergence by up to 2× and improves accuracy by 1–2% at zero additional memory or compute cost.

### **Spectral Initialization and Alternative Bases: PiSSA, OLoRA, EVA, IR-QLoRA, and FourierFT**

In 2024, several papers showed simultaneously that replacing random initialization of $(A, B)$ with a structural decomposition of the base matrix or activations accelerates convergence dramatically. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) performs a fast SVD of $W = U \Sigma V^\top$, placing the top $r$ singular components into the trainable matrices $B$ and $A$ and the "tail" into the frozen residual $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

This scheme adapts the principal directions of the base weights from step one. In the 4-bit **QPiSSA** variant, it is the residual $W^{\text{res}}$ that gets quantized to NF4, cutting quantization error by 19–20% on average (and up to 49% on LLaMA-3-70B key projections), raising LLaMA-3-70B GSM8K accuracy from 81.73% (QLoRA) to 86.05%. The closely related **OLoRA** (Büyükakyüz, June 2024) replaces SVD with a fast thin QR factorization $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), improving gradient conditioning at minimal one-time initialization cost.  
Within 2024 quantization-aware adaptation, alongside LoftQ and QA-LoRA, **IR-QLoRA** (Qin et al., 2024) stood out by minimizing information loss under 4-bit quantization via preserving entropy and weight-distribution statistics alongside low-rank adapters. Data-dependent initialization was advanced by **EVA** (Paischer et al., 2024—SVD of input activations with rank allocation by explained variance) and **CorDA** (Yang et al., 2024—accelerated adaptation mode IPM and knowledge-preservation mode KPM). Beyond matrix products, **FourierFT** (Gao et al., ICML 2024—learning sparse 2D-DFT coefficients, outperforming LoRA on LLaMA2-7B with 0.064M parameters instead of 33.5M) and **RED** (*Representation Editing*—direct scaling and shifting of hidden vectors $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) opened non-matrix avenues.

### **GaLore and Q-GaLore: Full-Rank Training via Gradient Projection (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., March 2024) moved low-rank approximation from weights to *gradients*, showing that the gradient matrix $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) becomes low-rank during training. Every $T$ steps, an orthogonal projector $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ is computed via SVD of the gradient; Adam moments $(M_t, V_t)$ are then maintained in the compact $\mathbb{R}^{r \times n}$ space, and the resulting step is projected back into full weight space:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Because the subspace $P_t$ switches periodically, the cumulative update to $W$ remains full-rank. Total memory for weights and optimizer states is $(mn + mr + 2nr)$ versus $(mn + 3mr + 3nr)$ for LoRA. Combined with 8-bit Adam and layer-wise weight updates, **8-bit GaLore** reduced LLaMA-7B pretraining VRAM on C4 from 58 GB to 22.0 GB (−63.3% total memory and −82.5% optimizer memory), fitting full-rank 7B training onto a single consumer RTX 4090 (24 GB) with ~14.6–15 validation perplexity over 20B tokens. Its quantized successor **Q-GaLore** (INT4 projection and per-layer rank adaptation) trained LLaMA-7B from scratch on a single RTX 4060 Ti (16 GB).

### **Critic-Free RL and Reference-Free Alignment: GRPO, RLOO, ORPO, SimPO, and KTO**

In 2024, a systemic departure from the expensive PPO-RLHF scheme unfolded across two directions. In online RL, **DeepSeekMath** (Shao et al., February 2024) introduced **GRPO** (*Group Relative Policy Optimization*), removing the critic model altogether and saving roughly 40% of GPU memory. For each prompt $q$, a group of $G$ outputs $\{o_1, \dots, o_G\}$ with rewards $\{r_1, \dots, r_G\}$ is sampled from the old policy $\pi_{\theta_{\text{old}}}$, and the advantage of every token in response $o_i$ is defined by intra-group standardization:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

The GRPO objective combines PPO's clipped surrogate with a guaranteed nonnegative unbiased KL-divergence estimator over sampled tokens:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

where $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ and $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. The related **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) estimates advantage via a leave-one-out baseline over the other $G-1$ group rollouts: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
In offline alignment, three new methods eliminated the need to store a reference model $\pi_{\text{ref}}$ and mitigated DPO's length bias. **ORPO** (Hong et al., EMNLP 2024) fused SFT and alignment into a single monolithic loss via odds ratios $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$ (7B) reached 12.20% on AlpacaEval 2.0 and 7.32 on MT-Bench in a single stage. **SimPO** (Meng et al., NeurIPS 2024) defined the implicit reward as *length-normalized* log-probability with a target margin $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
On Gemma-2-9B-it, a single SimPO iteration boosted length-controlled win rate on AlpacaEval 2.0 from 51.1% to 74.6% with more concise responses. In parallel, **KTO** (Ethayarajh et al., 2024) adapted Kahneman–Tversky prospect theory for training on unpaired binary signals ("good" / "bad").

### **Skill Composition: LoRA Soups (CAT) and MoE-LoRA**

To overcome the "seesaw effect" in multitask training, modular adapter composition came to the fore in 2024. **LoRA Soups** (Prabhakar et al., October 2024) introduced layer-wise learnable concatenation **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), where coefficients $\alpha_i^{(\ell)}$ are fitted in one epoch on a calibration slice (5% of training sets) with adapters frozen, eliminating cross-interference $B_i A_j$. The authors noted a limitation: experiments covered binary composition of two skills, and in a three-prompt-format robustness test, classic data mixing (DATA-MIX) still outperformed merging methods. In the dynamic branch, **MoELoRA** and **HydraLoRA** (Tian et al., 2024) paired a shared compression matrix $A$ with multiple specialized expansion matrices $B_i$ switched by a trainable router.

## **2025: The Era of RLVR Reasoning (DeepSeek-R1, DAPO), "LoRA Without Regret," and Prompt Evolution (GEPA)**

In 2025, the shift solidified from imitative SFT (which predominantly memorizes training-set patterns) to reinforcement learning with verifiable rewards (**RLVR**), which drives generalization of reasoning skills.

### **DeepSeek-R1 and DAPO: Stabilizing Large-Scale RL Fine-Tuning**

In January 2025, the release of **DeepSeek-R1** (arXiv:2501.12948) demonstrated that applying GRPO with deterministic verifiers (checking mathematical expressions, code unit tests, formal schema validation) lifts AIME Olympiad math accuracy from 15.6% to 71.0%, inducing self-verification and revision of intermediate conclusions.  
In open reproductions on Qwen2.5-32B, naive GRPO hit a ceiling of 30 points on AIME 2024 vs. 47 for DeepSeek-R1-Zero-Qwen-32B. In March 2025, ByteDance Seed and Tsinghua University introduced **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), pinpointing four failure causes and providing exact fixes:

> 1. **Asymmetric Clipping (Clip-Higher).** Under symmetric $\varepsilon = 0.2$, a high-confidence token with probability 0.9 can rise to 1.08 (never hitting the upper bound), whereas a rare exploratory token with probability 0.01 is clipped at 0.012, causing entropy collapse. Decoupling bounds to $\varepsilon_{\text{low}} = 0.2$ and $\varepsilon_{\text{high}} = 0.28$ keeps generation entropy near 0.4 and preserves exploration diversity.  
> 2. **Dynamic Sampling.** If all $G$ responses in a group are correct or all incorrect, reward variance is zero ($\hat{A}_{i,t} = 0$) and the gradient vanishes. DAPO resamples batches until every group satisfies non-degeneracy:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Token-Level Loss.** Averaging loss first within each response ($\frac{1}{|o_i|}$) and then across the group ($\frac{1}{G}$) in GRPO dilutes token weight in long reasoning chains and encourages bloat on wrong answers. DAPO averages loss uniformly across all tokens in the group and disables the KL penalty:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Soft Overlong Reward Shaping.** Hard-truncating generation at limit $L_{\max}$ with reward $-1$ injects gradient noise. A linear buffer zone $L_{\text{cache}}$ is introduced (in experiments $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

Enabling these mechanisms sequentially raised Qwen2.5-32B's AIME 2024 score from 30 to 50 points (surpassing DeepSeek-R1-Zero-Qwen-32B's 47 points in half the training steps), though analysts note the original ablation covered a single benchmark and base model without cross-seed variance estimates. Nevertheless, by 2026 `loss_type="dapo"` had become the default in Hugging Face TRL's `GRPOTrainer`.

### **"LoRA Without Regret" (Schulman & Thinking Machines Lab, September 2025)**

In 2024, "LoRA Learns Less and Forgets Less" (Biderman et al.) documented LoRA lagging behind full fine-tuning in math and coding (where FFT induces perturbations of 10–100× higher rank). However, in September 2025, John Schulman and Thinking Machines Lab's **"LoRA Without Regret"** revised that consensus for the post-training era. Under GRPO on math benchmarks (MATH, GSM8K), even **rank-$r = 1$ LoRA** achieved parity with full fine-tuning. In an independent replication (Orchestra Research blog, late 2025–January 2026), rank-1 LoRA reached 56% accuracy by step 50 (stabilizing near 52%) with 100% format adherence, whereas full fine-tuning collapsed to 0% at a high learning rate and degraded from a 43.8% peak to 33.3% at a low learning rate. The key practical recipe was moving from adapting attention layers alone to **all linear layers** (`target_modules="all-linear"`, including MLP) with an elevated learning rate. According to NVIDIA NeMo engineering case studies, in December 2025 the Mind Lab team scaled GRPO with LoRA to a 1T-parameter model on 64 H800 GPUs.

### **High-Rank Adapters, Systems Co-Design, and Prompt Evolution (GEPA)**

Three additional technological vectors took shape in 2025. First, methods for overcoming the low-rank ceiling without parameter bloat: **HiRA** (Huang et al., ICLR 2025) used the element-wise Hadamard product to generate high-rank updates, hitting 81.42% on LLaMA2-7B vs. 79.69% for DoRA and 77.61% for LoRA; **RoRA** (2025) stabilized gradients up to rank $r = 128$, lifting LLaMA3-8B to 87.3% and beating LoRA by +5.7 pp on pruned Sheared-LLaMA-1.3B; **ElaLoRA** (Chang et al., 2025) combined pruning and dynamic rank expansion; and **LoRAM** (NeurIPS 2025 Spotlight) replaced expensive SVD in PiSSA with deterministic discrete sine transform (DST) bases.  
Second, systems and algorithmic optimization: **LoRAFusion** (September 2025) optimized pipeline parallelism and kernel fusion for LoRA; **QRPO** (NeurIPS 2025) recast training on absolute rewards into offline regression with analytic partition function $Z_q(x) = \beta(\exp(1/\beta) - 1)$; and **LoRA on the Go (LoGo)** (November 2025) enabled training-free dynamic $\text{top-}k$ adapter selection on the fly via activation norms and entropy. Third, a breakthrough in non-parametric adaptation: **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) combined natural-language reflection over failure traces with Pareto candidate selection and outperformed GRPO by 6–19 pp (up to 20%) while using up to 35× fewer rollouts on multi-hop tasks (HotpotQA, HoVer, PUPA).

## **2026–2027: Native FP4 (NVFP4/MXFP4), KV-Cache Co-Design, Economic Filtering, and Local Fine-Tuning**

By late 2026 heading into 2027, fine-tuning had matured into a vertical hardware–software stack in which number formats, attention kernels, KV-cache management, and prompt compilation are co-designed.

### **Native 4-Bit Format: NVFP4 vs. MXFP4 and Deployment-Aligned QAT/QAD**

The defining hardware transition of 2025–2027 was replacing QLoRA's software dequantization (NF4 → BF16) with **native W4A4 compute** on NVIDIA Blackwell (B200/B300), NVIDIA Rubin (vendor specs cite up to 35 PFLOPS training and 50 PFLOPS inference in NVFP4, 288 GB HBM4 with claimed bandwidth up to 22 TB/s and industry estimates of ~20 TB/s for initial batches; hyperscaler shipments starting 2H 2026, broad cloud rental in 2027), and AMD Instinct MI355X / MI455X (432 GB HBM4).  
Both industry formats encode individual elements in 4-bit E2M1 (1 sign bit, 2 exponent bits, 1 mantissa bit—exactly 16 levels $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$), differing in blockwise scaling granularity:

> * **NVFP4 (NVIDIA):** a two-level scheme—one 8-bit E4M3 scale per 16 weights plus a global FP32 scale: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, yielding 4 + 8/16 = 4.50 effective bits/weight. Per vendor benchmarks (NVIDIA Transformer Engine on B300, 5B model shapes), NVFP4 speeds up a full training step by 2.03× over BF16 (and pure GEMM multiplication by 3.55×).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** a single-level power-of-two E8M0 scale ($\hat{W}_i = 2^{p_b} \cdot C_i$) per block of 32 weights—4 + 8/32 = 4.25 bits/weight. MXFP4 is the format used to quantize experts in OpenAI's open MoE model gpt-oss-120b (117B total, 5.1B active) so it fits in 80 GB VRAM. In AMD's MLPerf Training v6.1 submission (MI355X, ALTO recipe and FlyDSL kernels), frozen base weights are quantized to MXFP4 once at load time, while the LoRA branch runs directly inside the **GEMM kernel epilogue**, eliminating intermediate HBM writes and speeding up Llama 3.1 8B training by 1.19× (from 86.84 to 72.94 min).

To close the accuracy drop when deploying 4-bit weights and activations, **Deployment-Aligned QAT/QAD/QARL** emerged in 2026 (**QATFactory** framework, 2026). Emulating target NVFP4/MXFP4/`Q4_K` arithmetic enables quantization-aware distillation (QAD) and RL (QARL) even on H100s lacking native FP4 tensor cores, with direct export to vLLM, SGLang, and llama.cpp. On Qwen3.5-9B, QAD lifted mean accuracy from 65.4% (best PTQ) to 68.9% under NVFP4 and from 56.4% to 66.0% under MXFP4, while NVFP4 QARL delivered +2.7 pp accuracy and a 1.23× speedup over BF16 RL followed by PTQ (though the authors noted that rank-16 LoRA, despite cutting memory 2.9×, does not fully close the gap with full-parameter QAD). For reducing quantization error, **FlipQuant** (2026) closed 42.5% of the perplexity gap between NVFP4 and BF16 versus 13.3% for FourOverSix.

### **The New Wave of Expressive PEFT and the 2026 Scientific Debate**

2026 research actively re-examined the low-rank constraint itself. **WaveFT** and **SHiRA** (ICLR 2026) train a sparse set of $p$ random coordinates in the wavelet domain of the update ($\Delta W = \mathcal{W}^{-1}(C)$), relying on a proven asymptotic lemma: a random sparse $n \times n$ matrix with $p = n(\ln n + c_n)$ nonzero entries as $c_n \to \infty$ has **full rank** with probability tending to 1, with zero inference latency after addition. **LR-LoRA** (2026) applies a learnable nonlinearity $\phi(BA)$ over a shifted-sinc basis directly to the product $BA$ (adding only 0.5–1.0% per-step overhead and 0% at inference once merged), achieving 88.22% on LLaMA3-8B (170k) vs. 87.05% for ElaLoRA, 85.88% for AdaLoRA, and 85.24% for LoRA. The *Findings of EMNLP 2026* survey (Ploner & Akbik) unified variable-rank methods into four classes (growth, pruning, reallocation, pre-allocation), while **GDPO** (January 2026) introduced decoupled normalization of heterogeneous rewards for stable multi-objective RL.  
An important counterweight to this complexity race was the May 2026 critique **"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning."** Its authors demonstrated extreme sensitivity of LoRA to learning rate, showing that with careful hyperparameter tuning, vanilla LoRA matches or beats most newer variants; the IJSRT (2026) review likewise flagged benchmark standardization lagging behind publication velocity. The sober practical takeaway for 2027 is strict: well-tuned all-linear LoRA/DoRA remains the baseline, and specialized variants are brought in only upon an empirically verified validation plateau.

### **Ultra-Long Context, KV-Cache Co-Design, and Economic Filtering (2026–2027)**

At 100K–1M token contexts, activation memory and KV-cache became the dominant constraints. According to industry reports, Unsloth's March 2026 release with FP8 RL enabled GRPO on Qwen3-8B at 110K context on a single H100 (80 GB) and QLoRA on gpt-oss up to 380K tokens on a single B200 (192 GB). At the intersection of PEFT and KV-cache compression (KVzip, ChunkKV, DynSplit-KV), hybrid architectures emerged: **PatchKV** (2026) compensates for aggressive KV-cache compression losses via an analytic contextual patch to MLP weights during prefill (verified up to 170K tokens on SCBench); **Multi-LoRA Shared-A KV Caching** (2026) lets multi-agent systems with different adapters share a single KV cache via a shared compression matrix $A$; and engines like SGLang (Q1 2026 roadmap) and FastLibra unified LoRA adapter swapping (including MoE layers) with KV-cache block management.  
In parallel, PEFT use cases underwent harsh economic filtering. The industry largely moved away from injecting new facts into weights via LoRA in favor of RAG and agent tools (in a 48-counterfactual-edit experiment, RAG with instant re-indexing hit 95.8% accuracy and a tool-using agent hit 91.7%). Yet two independent 2026 datasets demarcate the exact boundary between prompt evolution and weight fine-tuning:

> * **On narrow tasks with small models (Qwen3 0.6B–4B):** a controlled 17-task benchmark (OpenReview, 2026) showed that in-context learning (ICL) saturates at 25–50 examples, whereas past ~50 labeled examples merged LoRA beats both ICL and GEPA (without chain-of-thought) on accuracy and total cost of ownership ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), gaining up to +66.6 pp on text editing and PII masking. Similarly, an industry study by Highlighter.ai (2025) on closed classifiers showed fine-tuned Qwen2.5-7B reaching 88% accuracy vs. 31% for a prompted frontier model.  
> * **On multi-step agentic tasks and medium traffic:** industry estimates (LLM-Stats, 2026) show that provider prefix caching shifted the break-even threshold for custom fine-tuning from 10,000 to 50,000–100,000 requests/day. Consequently, the 2026–2027 standard became the hybrid **BetterTogether** cascade: declarative DSPy signature → GEPA/MIPROv2 prompt evolution (or linear reflection NPO) → prefix caching → distillation/SFT into a compact model (3B–14B) → RLVR (GRPO/DAPO) → prompt re-optimization on top of updated weights (+2–5 pp, while joint discrete-continuous **MetaTuner 2026** outperforms staged BetterTogether by another 10–17%). NVIDIA NeMo case studies confirm the economics: CodeRabbit (August 2026) trained a code-review router via rank-8 LoRA SFT + GRPO in under 3 hours and \$100 (raising agreement from 75.8% to 80.7% at half the inference cost), and Atlassian (November 2026) fine-tuned Nemotron 3 Nano 4B (SFT+DPO in 5 hours on 1×H200), lifting moderation F1 from 0.66 to 0.81 and cutting latency from 740 to 350 ms.

### **On-Device and Federated PEFT**

Sharp retail price surges on discrete consumer GPUs in 2026 (according to October 2026 hardware reviews, an RTX 5090 at \$1,999 MSRP sold in the US from \$4,300) accelerated local fine-tuning's move to **unified-memory** systems: Apple Mac Studio on M5 Ultra (up to 512 GB at 1.2 TB/s), NVIDIA DGX Spark, and Ryzen AI Max+ 395 mini-PCs (128 GB at 273 and 256 GB/s respectively). **Apple MLX** (`mlx_lm.lora`) natively supports LoRA, DoRA, and automatic QLoRA on 4-bit checkpoints, allowing personal adapters to be trained locally without sending data to external clouds. In distributed and clinical environments, this trajectory is complemented by federated PEFT protocols—**Per-FedLoRA** (hierarchical representation separation under cross-task heterogeneity) and **FedMed-LoRA** (dual LoRA branches for privacy-preserving medical adaptation).

## **Appendix A: Summary Benchmark Tables**

Below are verified empirical figures compiled from primary scientific publications and reproduced comparisons (2021–2026). A dash ("—") indicates that the metric was absent from the original table protocol.

### **Table A1. Natural Language Understanding (GLUE): DeBERTaV3-base and RoBERTa-base**

*Sources: AdaLoRA / IncreLoRA / PRILoRA / PiSSA protocols on DeBERTaV3-base (mean over 3–5 runs); GaLore vs. LoRA comparison on RoBERTa-base. CoLA reports Matthews correlation, STS-B reports Pearson/Spearman correlation, and all other tasks report accuracy (%).*

| Base Model | Method | Params / Memory | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Avg |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Full Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | comparable | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Full Fine-Tuning | 747M (memory) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (memory) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (memory) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (memory) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (memory) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Table A2. GPT-3 175B Scale, QLoRA (4-bit), and Extreme 2-Bit Quantization (LoftQ)**

*Sources: GPT-3 175B; QLoRA 5-shot MMLU (mean across LLaMA 7B–65B on Alpaca and FLAN v2); 2-bit NF2 LoftQ vs. QLoRA on DeBERTaV3-base.*

| Experiment and Model | Method | Trainable Params / Bitwidth | Key Metric 1 | Key Metric 2 | Key Metric 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Full Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +inference latency |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (35 MB checkpoint)** |
| **LLaMA 7B–65B** (mean MMLU) | LoRA (BF16 base) | 16-bit base | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (mean MMLU) | QLoRA (FP4 base) | 4-bit FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (mean MMLU) | **QLoRA (NF4 + DQ)** | **4.127 bits/weight** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: 99.3% ChatGPT** |
| **DeBERTaV3-base** (2-bit NF2) | Full Fine-Tuning | 16-bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-bit NF2) | QLoRA ($r = 16 / r = 32$) | 2-bit NF2 | MNLI-m: 76.5 / 79.9 | CoLA: diverges (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-bit NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-bit NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Table A3. Commonsense Reasoning Benchmark (8 Datasets) on the LLaMA Family**

*Sources: unified 170K Commonsense Reasoning protocol from DoRA, RoRA, and the extended LLaMA2-7B comparison from SeMi-LoRA (IJCAI 2026).*

| Model | Method | Params | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Avg |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (reference) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
| **LLaMA-7B** | Prefix | 0.11% | 64.3 | 76.8 | 73.9 | 42.1 | 72.1 | 72.9 | 54.0 | 60.6 | **64.6** |
| **LLaMA-7B** | Series Adapter | 0.99% | 63.0 | 79.2 | 76.3 | 67.9 | 75.7 | 74.5 | 57.1 | 72.4 | **70.8** |
| **LLaMA-7B** | Parallel Adapter | 3.54% | 67.9 | 76.4 | 78.8 | 69.8 | 78.9 | 73.7 | 57.3 | 75.2 | **72.2** |
| **LLaMA-7B** | LoRA | 0.83% | 68.9 | 80.7 | 77.4 | 78.1 | 78.8 | 77.8 | 61.3 | 74.8 | **74.7** |
| **LLaMA-7B** | DoRA | 0.84% | 69.7 | 83.4 | 78.6 | 87.2 | 81.0 | 81.9 | 66.2 | 79.2 | **78.4** |
| **LLaMA-7B** | RoRA | 0.83% | 70.8 | 82.3 | 86.9 | 87.7 | 82.8 | 82.9 | 78.6 | 78.6 | **81.3** |
| **LLaMA-13B** | LoRA | 0.67% | 72.1 | 83.5 | 80.5 | 90.5 | 83.7 | 82.8 | 68.3 | 82.4 | **80.5** |
| **LLaMA-13B** | DoRA | 0.68% | 72.4 | 84.9 | 81.5 | 92.4 | 84.2 | 84.2 | 69.6 | 82.8 | **81.5** |
| **LLaMA-13B** | RoRA | 0.67% | 72.8 | 86.3 | 82.1 | 95.2 | 86.3 | 88.4 | 77.3 | 87.6 | **84.5** |
| **LLaMA2-7B** | VeRA ($r = 1024$) | 1M | 59.0 | 78.0 | 76.7 | 48.5 | 76.9 | 77.1 | 59.6 | 72.8 | **68.6** |
| **LLaMA2-7B** | LoRA ($r = 32$) | 56M (0.83%) | 69.8 | 79.9 | 79.5 | 83.6 | 82.6 | 79.8 | 64.7 | 81.0 | **77.6** |
| **LLaMA2-7B** | MELoRA (32×8) | 56M | 71.9 | 83.0 | 76.1 | 88.4 | 82.7 | 84.5 | 70.5 | 79.2 | **79.5** |
| **LLaMA2-7B** | SeMi-LoRA (8×4) | 14M | 67.8 | 81.2 | 77.8 | 86.6 | 84.1 | 86.1 | 71.8 | 81.2 | **79.6** |
| **LLaMA2-7B** | DoRA ($r = 32$) | 57M (0.84%) | 71.8 | 83.7 | 76.0 | 89.1 | 82.6 | 83.7 | 68.2 | 82.4 | **79.7** |
| **LLaMA2-7B** | HiRA ($r = 32$) | 56M | 71.2 | 83.4 | 79.5 | 88.1 | 84.0 | 86.7 | 73.8 | 84.6 | **81.4** |
| **LLaMA2-7B** | RoRA | 0.84% | 75.4 | 87.3 | 79.5 | 92.7 | 86.1 | 87.4 | 71.7 | 85.3 | **83.2** |
| **LLaMA3-8B** | LoRA | 0.70% | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | **80.8** |
| **LLaMA3-8B** | DoRA | 0.71% | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | **85.2** |
| **LLaMA3-8B** | RoRA | 0.71% | 76.6 | 91.7 | 82.2 | 97.4 | 87.6 | 92.5 | 82.3 | 87.8 | **87.3** |

### **Table A4. 2024–2026 Benchmarks: Math (GSM8K / AIME 2024), Nonlinear Adapters (LR-LoRA), and Native 4-Bit (NVFP4 / MXFP4)**

*Sources: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Category and Model | Compared Methods | Key Results (Accuracy, %) |
| :---- | :---- | :---- |
| **Math GSM8K (LLaMA-3-70B, 4-bit)** | QLoRA vs. **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4.32 pp, −20% quantization error) |
| **Math GSM8K (Gemma-7B, BF16)** | LoRA vs. **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3.25 pp) |
| **Math GSM8K (LLaMA-2-7B, 4-bit PiSSA comparison)** | QLoRA vs. LoftQ vs. **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **Olympiad Math AIME 2024 (Qwen2.5-32B)** | Naive GRPO vs. **DAPO** vs. R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **Full DAPO: 50%** (DeepSeek-R1-Zero ref: **47%**) |
| **Rank Learning (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **Rank Learning (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **Native 4-bit NVFP4 (Qwen3.5-9B, avg. benchmarks)** | Best PTQ vs. **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3.5 pp) |
| **Native 4-bit MXFP4 (Qwen3.5-9B, avg. benchmarks)** | Best PTQ vs. **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9.6 pp) |

### **Table A5. Memory Footprint (VRAM) and Compute Efficiency**

*Sources: static VRAM calculation (weights + gradients + mixed-precision AdamW states); LLaMA-7B GaLore; LongLoRA; NVIDIA Transformer Engine vendor benchmark on B300; AMD MLPerf Training v6.1 submission (MI355X).*

| Configuration and Scale | Method | Memory (VRAM) | Speed / Speedup | Notes |
| :---- | :---- | :---- | :---- | :---- |
| **7B model** (static memory, excl. activations) | Full FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | With activations, QLoRA 8B fits in 10–12 GB (RTX 3090/4090) |
| **70B model** (static memory, excl. activations) | Full FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | Fits on 1× A100/H100 80 GB or 1× 48 GB (65B) |
| **LLaMA-7B pretraining C4** (batch 256 tokens) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | Full rank on 1× RTX 4090 | −63.3% total VRAM and −82.5% optimizer states |
| **LLaMA2-7B long context** (32K–65K tokens) | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (vs. FFT OOM) | Time: 5.2–52.4 h (vs. 39.8–92.5 h) | Attention FLOPs share at 65K drops from 72.2% to 39.4% |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (delayed) / **NVFP4** | 4.50 bits/weight (NVFP4) | **1.00× / 1.61× / 2.03×** (step) | Pure NVFP4 GEMM reaches **3.55×** (vendor data) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | v6.0 baseline / **MXFP4 + FlyDSL LoRA epilogue** | 4.25 bits/weight (MXFP4) | **86.84 → 72.94 min (1.19×)** | Frozen weights quantized once; adapter fused into GEMM |

```mermaid
flowchart LR
    W1["Wave 1 (2018–2022): Parameter Compression & RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Wave 2 (2023–2024): VRAM Barrier, Spectrum & DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Wave 3 (2025–2027): RLVR, Native FP4 & Co-Design — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Appendix B: Python Listings of Fine-Tuning Protocols**

Below are reproducible implementations of the core algorithmic protocols, ranging from pure matrix math in PyTorch to the current 2025–2026 production stack (Hugging Face PEFT, TRL, DSPy, and Apple MLX).

### **Listing B1. Mathematical Core of LoRA, rsLoRA, PiSSA, OLoRA, DoRA, and AdaLoRA in PyTorch**

This module reproduces key equations from the 2021–2024 chapters, including DoRA's norm gradient detachment (`detach()`), PiSSA spectral / OLoRA QR initialization, and AdaLoRA orthogonality regularization.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Unified implementation of LoRA, rsLoRA, PiSSA/OLoRA initialization, and DoRA (with detached norm)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        use_rslora: bool = True,
        use_dora: bool = False,
        init_mode: str = "kaiming",  # "kaiming" | "pissa" | "olora"
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.use_dora = use_dora
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

        W0 = base_layer.weight.detach().clone().float()
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )

        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))

        if init_mode == "pissa":
            # PiSSA: principal singular components go into (B, A), remainder into W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: reduced QR factorization
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Classic LoRA initialization (identity mapping at startup)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            self.register_buffer("W0", W0)

        if self.use_dora:
            with torch.no_grad():
                W_eff = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
                self.magnitude = nn.Parameter(W_eff.norm(p=2, dim=1, keepdim=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        if not self.use_dora:
            base_out = F.linear(x, self.W0.to(x.dtype), bias)
            lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            return base_out + self.scaling * lora_out

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (with detached denominator)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Merge adapter into a single matrix for zero inference latency."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """AdaLoRA SVD parameterization: Delta W = P @ diag(Lambda) @ Q with orthogonality regularization."""

    def __init__(self, base_layer: nn.Linear, init_r: int = 12, alpha: float = 16.0):
        super().__init__()
        d_out, d_in = base_layer.out_features, base_layer.in_features
        self.register_buffer("W0", base_layer.weight.detach().clone())
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )
        self.init_r = init_r
        self.alpha = alpha

        self.P = nn.Parameter(torch.randn(d_out, init_r) * 0.02)
        self.Lambda = nn.Parameter(torch.zeros(init_r))
        self.Q = nn.Parameter(torch.randn(init_r, d_in) * 0.02)
        self.register_buffer("rank_mask", torch.ones(init_r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        active_r = self.rank_mask.sum().clamp(min=1.0)
        eff_lambda = self.Lambda * self.rank_mask
        delta_W = (self.P * eff_lambda.unsqueeze(0)) @ self.Q
        W = self.W0 + (self.alpha / active_r) * delta_W
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, W.to(x.dtype), bias)

    def orthogonality_loss(self) -> torch.Tensor:
        eye = torch.eye(self.init_r, device=self.P.device, dtype=self.P.dtype)
        loss_P = torch.norm(self.P.T @ self.P - eye, p="fro") ** 2
        loss_Q = torch.norm(self.Q @ self.Q.T - eye, p="fro") ** 2
        return loss_P + loss_Q
```

### **Listing B2. Production Protocol for QDoRA / rsLoRA / LoRA+ and AdaLoRA in Hugging Face PEFT**

Implementation of the current standard (`all-linear` + 4-bit NF4 with double quantization + DoRA/rsLoRA + asymmetric LoRA+ optimizer, plus an AdaLoRA configuration with the required `update_and_allocate` call).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. QLoRA configuration (NF4 + Double Quantization + BF16 compute)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

# 2. QDoRA + rsLoRA configuration on all linear layers ("LoRA Without Regret" recipe)
# On a BF16 base, init_lora_weights="pissa_niter_4" can be added for faster convergence
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True,
    use_rslora=True,
)
peft_model = get_peft_model(model, peft_config)
peft_model.print_trainable_parameters()

# 3. LoRA+ optimizer (eta_B = 16 * eta_A) with paged 8-bit AdamW
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Alternative branch: AdaLoRA with dynamic rank-budget reallocation ---
# adalora_config = AdaLoraConfig(
#     init_r=12,
#     target_r=8,
#     tinit=200,
#     tfinal=1000,
#     deltaT=10,
#     beta1=0.85,
#     beta2=0.85,
#     orth_reg_weight=0.5,
#     total_step=2000,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
# )
# In the training loop after optimizer.step(), make sure to call:
# peft_model.update_and_allocate(global_step)
```

### **Listing B3. GaLore Low-Rank Gradient Projection Protocol (PyTorch)**

Per-layer implementation of the GaLore algorithm: periodic update of the orthogonal projector $P_t$ via gradient SVD and Adam moment updates $(M_t, V_t)$ in the compressed space $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Minimal per-layer GaLore optimizer for a weight matrix W (m <= n)."""

    def __init__(
        self,
        weight: torch.nn.Parameter,
        rank: int = 128,
        update_proj_gap: int = 200,
        lr: float = 1e-4,
        alpha: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.weight = weight
        self.rank = rank
        self.T = update_proj_gap
        self.lr = lr
        self.alpha = alpha
        self.beta1, self.beta2 = betas
        self.eps = eps

        self.step_idx = 0
        self.P = None
        self.M = None
        self.V = None

    @torch.no_grad()
    def step(self):
        G = self.weight.grad
        if G is None:
            return
        m, n = G.shape
        transpose = m > n
        if transpose:
            G = G.T  # normalize to m <= n

        # 1. Periodic subspace update via gradient SVD
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Project gradient into compact space R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Adam step in compressed space (saves optimizer-state VRAM)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Back-project into full weight space and update W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Listing B4. RLVR Reasoning Fine-Tuning via GRPO / DAPO with LoRA (Hugging Face TRL)**

Current 2025–2026 post-training protocol: critic-free RL on verifiable rewards with token-level `dapo` loss, asymmetric Clip-Higher clipping, and low-rank adapters across all linear layers.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Verifier for <think>...</think><answer>...</answer> reasoning structure."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Deterministic verifier for the final answer (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # even small ranks (r=1..16) are effective for pure RLVR
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # group size G
    max_completion_length=2048,
    loss_type="dapo",           # DAPO token-level loss
    epsilon=0.2,                # lower clipping bound
    epsilon_high=0.28,          # Clip-Higher against entropy collapse
    beta=0.0,                   # DAPO-style removal of reference model KL
    bf16=True,
    use_vllm=True,              # accelerated group rollout generation via vLLM
    vllm_mode="colocate",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-8B",
    reward_funcs=[format_reward_func, correctness_reward_func],
    args=grpo_args,
    train_dataset=dataset,
    peft_config=peft_config,
)
trainer.train()
```

### **Listing B5. Adapter Composition: DARE + TIES-Merging Protocol (PyTorch + PEFT)**

Implementation of the three-step sign-conflict resolution algorithm (Trim → Elect Sign → Disjoint Merge) with stochastic DARE drop and an example production call to `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # fraction k% of parameters to keep (Trim)
    dare_drop_rate: float = 0.0,  # when > 0, applies DARE drop & rescale
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """DARE + TIES-Merging implementation for a list of delta matrices Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Optional DARE step: randomly drop fraction p and rescale by 1/(1-p)
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Step 1 (Trim): retain top-k% by magnitude, zero out the rest
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Step 2 (Elect Sign): dominant sign by total amplitude
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Step 3 (Disjoint Merge): average only nonzero entries matching the elected sign
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Production call in Hugging Face PEFT ---
# model.add_weighted_adapter(
#     adapters=["sql_expert", "security_guard", "api_router"],
#     weights=[0.8, 1.0, 0.7],
#     adapter_name="composed_agent",
#     combination_type="dare_ties_svd",
#     density=0.3,
#     svd_rank=32,
# )
# model.set_adapter("composed_agent")
```

### **Listing B6. Hybrid 2026–2027 Stack: Prompt Evolution (`dspy.GEPA`) and Local Fine-Tuning (`mlx_lm.lora`)**

The final protocol reflects the two-loop standard of 2026–2027: first non-parametric instruction compilation with Pareto reflection, and when private local adaptation is required, running 4-bit DoRA on Apple Silicon (MLX).

```python
# Part 1. Prompt compilation via DSPy + GEPA (before deciding to fine-tune weights)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Extract structured entities from the document strictly according to the schema."""
    document: str = dspy.InputField()
    entities_json: str = dspy.OutputField()


def exact_json_metric(example, pred, trace=None):
    return float(pred.entities_json.strip() == example.entities_json.strip())


lm = dspy.LM("openai/gpt-5.4-nano")
dspy.configure(lm=lm)

program = dspy.ChainOfThought(StrictSchemaExtraction)
optimizer = dspy.GEPA(metric=exact_json_metric, auto="medium")
compiled_program = optimizer.compile(program, trainset=trainset)
compiled_program.save("extractor_gepa_v1.json")

# Part 2. Confidential local QDoRA fine-tuning on Apple Silicon (MLX)
# Runs locally without sending data to the cloud (4-bit base -> automatic QDoRA):
#
# python -m mlx_lm.lora \
#     --model mlx-community/Ministral-8B-Instruct-2410-4bit \
#     --train \
#     --fine-tune-type dora \
#     --data ./local_private_jsonl \
#     --iters 600 \
#     --batch-size 4 \
#     --learning-rate 1e-4 \
#     --num-layers 16 \
#     --adapter-path ./adapters/private_dora
```

## **Appendix C: Support Matrix for Fine-Tuning Methods in `basalt`**

This appendix maps the fine-tuning mechanisms and protocols covered in this monograph (2018–2027) to the state of `basalt` (`main`, `v0.14.0+`) as of 3 December 2026. Status "**supported**" is assigned only if the mechanism is reachable through a registered CLI command, flag, REST route, `QuantizationTarget` target, or MCP tool with real weights; internal scaffolding not wired to CLI/trainers, partial coverage, or deferred experimental flags are marked "**partial**".

The checklist of these rows for the second monograph's problem book is tracked in issue [#1075](https://github.com/goodmai/basalt/issues/1075) (alongside the first monograph's problem book [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Classical Transfer, Selective Methods, and PEFT Reparameterization (2018–2026)

| Method / mechanism | Chapter (year) | Status in `basalt` | Where in `basalt` (symbols, files, issue) |
|---|---|---|---|
| ULMFiT (discriminative LR, STLR, gradual unfreezing) | 2018 | not yet | `basalt` trainers train PEFT adapters or sparse vocabulary rows rather than a full model with a layer-wise schedule. |
| Additive adapters (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | not yet | Sequential and parallel bottleneck adapters are not implemented (zero-latency inference adapters are used instead). |
| Selective and sparse adaptation (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | partial | Sparse fine-tuning of individual embedding and `lm_head` rows is implemented ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); Diff Pruning / FishMask masks and WaveFT wavelets are absent. |
| Prefix-Tuning, Prompt Tuning, P-Tuning, and (IA)³ | 2021–2022 | not yet | Trainable continuous prefixes and activation-scaling vectors $l_k, l_v, l_{\text{ff}}$ are not implemented. |
| LoRA and rsLoRA (+ *"LoRA Without Regret"* recipe) | 2021, 2023, 2025; B1, B2 | supported | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` and `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, PEFT import with `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)), and merging on conversion ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (magnitude and direction decomposition) | 2024; B1, B2, B6 | supported | Full training, serving, and conversion/merge parity (`--adapter-method dora`, FP32 `DoRALinear` / `QDoRALinear` with `1e-8` floor, zero-dequant algebraic norm, NVFP4 `globalScale` preservation, and `restorable(_:)` in [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (SVD triplets and dynamic rank budget) | 2023; B1, B2 | supported | Full AdaLoRA training schedule (smoothed importance and uncertainty $\bar{I}^{(t)} \cdot U^{(t)}$ per Zhang et al., active-rank scaling $s \cdot r_{\text{init}} / r_{\text{active}}$, configurable `orthRegWeight`, `tinit`/`tfinal`/`deltaT`) wired across all trainers ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), plus PEFT `ADALORA` import (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) in [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) and [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) and OFT (orthogonal adaptation) | 2021–2024 | supported | Fully supported via `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Spectral and QR initialization (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | supported | Randomized SVD (`pissa`, `--svd-niter`), orthogonal QR (`olora`), activation SVD + rank redistribution (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), context-oriented CorDA (`corda-ipm`, `corda-kpm` with low-rank Woodbury for $d_{\text{in}} > 4096$ and `--corda-protected-prompts`), and DST-II (`loram`, `--loram-energy-select`) for LoRA and DoRA via `--adapter-init` and `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` and `quant_aligned_init` supported during serve and `basalt models convert`. |
| Alternative low-rank and nonlinear bases (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | not yet | Frozen random bases (VeRA), 2D-DFT (FourierFT), Hadamard products (HiRA), and nonlinear LR-LoRA are not implemented. |
| LoRA+ (asymmetric step $\eta_B = \lambda \eta_A$) | 2024; B2 | supported | Fully wired across CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), with full checkpoint/resume across AdamW, Muon, MuonClip, and SOAP in [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) and [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) guards ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore and Q-GaLore (low-rank gradient projection) | 2024; B3 | not yet | SVD gradient projection $P_t^\top G_t$ and compressed Adam moments in the style of Listing B3 are not implemented. |
| Matrix adapter optimizers: Muon, MuonClip, and SOAP | 2024–2025 | supported | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Quantization-Aware Fine-Tuning, Native FP4, and Quality Auditing (2023–2026)

| Method / mechanism | Chapter (year) | Status in `basalt` | Where in `basalt` (symbols, files, issue) |
|---|---|---|---|
| QLoRA / NF4 (adapters over quantized base and 4-bit NormalFloat) | 2023; B2 | supported | Adapters train and execute over 4-bit, `mxfp4`, and `nvfp4` bases ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), native `nf4:32\|64\|128` kernels ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); adapter merging goes via dense decoding ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | supported | Streaming residual initialization via `--quant-recipe loftq \| qpissa \| ir-qlora` and `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), group-wise zero-dequantization QA-LoRA merging (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC in IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)), and residual adapter loading via `--initial-adapter` and `quant_aligned_init` in [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (post-quantization optimization of codes and scales) | 2024 | supported | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` in [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift), and [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (blockwise Hadamard transform + Flip-Refinement) | 2025–2026 | supported | Targets `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq`, and `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (STE fake quantization and deployment-aligned training) | 2024–2026 | partial | STE emulator [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) and serving pre-trained QAT checkpoints (e.g., Gemma 4 QAT) work, but `--qat-refine` during conversion is currently rejected (`unwiredOptions` in [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| Native 4-bit: NVFP4 and MXFP4 | 2025–2026 | supported | Full integration of `nvfp4` and `mxfp4` across [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), lossless NVIDIA ModelOpt NVFP4 import ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)), and LoRA over `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). Hardware W4A4 training on Blackwell/MI355X is outside the scope of Apple Silicon. |
| e-means (EMA mini-batch k-means for codebooks and embeddings) | 2026 | partial | Core algorithm is implemented in `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) and [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)); integration into MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), LeJEPA linkage ([#930](https://github.com/goodmai/basalt/issues/930)), and cluster head ([#937](https://github.com/goodmai/basalt/issues/937)) are in progress. |
| Quality Suite (KL divergence, top-1, and PPL vs. BF16 reference) | 2026 | supported | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Preference Alignment, Distillation, and RL Post-Training (2022–2026)

| Method / mechanism | Chapter (year) | Status in `basalt` | Where in `basalt` (symbols, files, issue) |
|---|---|---|---|
| RLHF with PPO (reward model + PPO-ptx critic) | 2022 | supported | Compact shared-backbone trainer (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): frozen final-hidden extractor, Bradley–Terry `reward_head`, clipped surrogate + `value_head` critic with GAE, Schulman KL clamp `[-20, 20]`, and `ppo-ptx` NLL anchor (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO and ADPO | 2023 | supported | Offline DPO via `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) with entropy-collapse guards (`--max-sharpening-tax`, `--min-entropy`), plus segmented ADPO + EMA via MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO and RLVR | 2024–2025; B4 | supported | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) implements Clip-Higher, `DynamicPromptPool`, token-level `loss_type="dapo"`, overlong shaping, and deterministic verifiers (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, offline `@sha256:` `code`). |
| ORPO, SimPO, KTO, RLOO, and GDPO | 2024–2026 | supported | Reference-free losses (`ORPO`, `SimPO`) and unpaired `KTO` in [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, two-stage SFT→SimPO `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); `RLOO` and multi-channel `GDPO` normalized advantages in [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Knowledge and reasoning distillation (Sequence KD and On-Policy Reverse KL) | 2025 | supported | `basalt models distill` with `--include-reasoning`, `--filter verify`, and `--on-policy` via `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |

### 4. Composition, Weight Surgery, KV Co-Design, and Prompt Evolution (2023–2027)

| Method / mechanism | Chapter (year) | Status in `basalt` | Where in `basalt` (symbols, files, issue) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT), and MoE-LoRA | 2023–2025; B5 | supported | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` with `--moe-shared-a`/`--moe-dataset`), `--adapter-method moe-lora` training/serving and `--moe-fuse-mean` conversion, REST `POST /v1/models/compose`, MCP `adapter_compose` and `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (gradient-free weight self-editing) | 2026 | supported | Experimental v1/v2 engine (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protocol 2, Session-8 operands, context compression, and WSC/DKE bridge are tracked in [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (healing untrained token rows) | 2026 | supported | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)), and [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (weight-space compiler `.bwst` and `.bwse` editing) | 2026 | not yet | Architectural epic [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) and integration [#1074](https://github.com/goodmai/basalt/issues/1074); no code in `Sources/` yet. |
| KV-cache co-design: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | not yet | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift), and isolated adapter namespaces ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) are supported, without PatchKV analytic weight patching or shared KV across multiple LoRAs. |
| Prompt evolution and BetterTogether cascade (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | partial | Native `dspy.GEPA` Pareto optimizer is not built in; local optimizer [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) and engine hooks for the external `sb-ai-lab/evolution` loop ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)) are implemented. |
| Local and federated fine-tuning (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | partial | Local adapter training over quantized bases on Apple Silicon MLX is fully supported in `basalt` and `mlx_lm.lora`; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) and [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) are not wired to CLI/server, and Per-FedLoRA / FedMed-LoRA are not implemented. |

### 5. Wave 12–17 & `v0.18.0` Quantization Pareto, MACaQ, Upcycling, Artifact Provenance, and Real-Weight Parity (2026–2027)

| Method / mechanism | Chapter (year) | Status in `basalt` | Where in `basalt` (symbols, files, issue) |
|---|---|---|---|
| Apple Silicon Quantization Pareto & Outlier Calibration (Waves 12–17) | 2026; #1214 | supported | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog over `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md), and [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `.bslt` RFC-001 Container & Lockfile Provenance (`BSL-301`..`BSL-303`) | 2026; RFC-001 | supported | 16 KiB-aligned `.bslt` artifact packaging & zero-copy mmap (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) plus `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Wave 12–17 Model & Quant Parity (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | supported | `Qwen4` MACaQ + fused Metal primitives ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`), and `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Adaptive Runtime & Dynamic Topology Planning (`BSL-101..402`) | 2026–2027 | supported | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, `BSL-401` exotic IR), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`), and `BSL-202` (`AdaptiveKVScheduler`) enforcing quantized/adapted UMA budgets ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `MACaQ` fused Metal flip kernel & 3D MoE / W4A4–W4A8 real-weight quantization (`v0.18.0`) | 2026 | supported | Fused Metal flip kernel, scale-invariant acceptance, E2M1 tie-breaking, 3D MoE MACaQ GGUF untransform, `screenMXFP4`, DiT BF16 `preScale`, and W4A4/W4A8 fallback ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| `PHOTON` Qwen3 QK-Norm upcycling & `TS Solver v3 95%` verifiable mastery (`v0.18.0`) | 2026 | supported | Optional QK-Norm upcycling from Qwen3 into `PHOTON` with `L=1` `recGen`, sparse cache round-trip, U-Net layer order, and bridge init ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), plus **TS Solver v3 95%** (95.00% 7-bucket mastery `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| `v0.18.0` real-weight multimodal closures & `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | supported | Real-weight closures for `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, and `Theta-3B`, plus `Qwen4-35B-A3B` PromptCache reuse and `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Total (updated through Waves 12–17 & `v0.18.0`, 2026-12-11): 40 rows — 28 supported, 5 partial, 7 not yet.**

## **Bibliography**

The bibliographic index includes **141 primary sources** (scientific papers, systematic surveys, technical reports, and open repositories from 2018–2027) on which the monograph text draws:

> 1. Parameter-efficient fine-tuning in large language models: a survey of — [https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa](https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa)  
> 2. (PDF) Parameter-Efficient Fine-Tuning for Foundation Models — [https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models](https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models)  
> 3. Lora: Low-rank adaptation of large lan - arXiv — [https://arxiv.org/pdf/2106.09685](https://arxiv.org/pdf/2106.09685)  
> 4. QLoRA: Efficient Finetuning of Quantized LLMs - arXiv — [https://arxiv.org/html/2305.14314v1](https://arxiv.org/html/2305.14314v1)  
> 5. Large Language Models from Statistical Language Modelling to — [https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub](https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub)  
> 6. Augmenting Large Language Models with External Data Sources — [https://www.mdpi.com/2673-9585/6/3/13](https://www.mdpi.com/2673-9585/6/3/13)  
> 7. sustainability and energy efficiency in small language models — [https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML](https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML)  
> 8. LoRA: Low-Rank Adaptation of Large Language Models — [https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092](https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092)  
> 9. (PDF) QLoRA: Efficient Finetuning of Quantized LLMs - ResearchGate — [https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs](https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs)  
> 10. LoRA+: Efficient Low Rank Adaptation of Large Models — [https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e](https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e)  
> 11. A Survey on Memory-Efficient Fine-Tuning for Large Language Models — [https://aclanthology.org/2026.tacl-1.43.pdf](https://aclanthology.org/2026.tacl-1.43.pdf)  
> 12. Parameter-Efficient Fine-Tuning for Large Models - 库阅学术 — [https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608](https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608)  
> 13. Research on Fine-Tuning Large Language Models for Teaching — [https://icj-e.org/index.php/ojs/article/view/375](https://icj-e.org/index.php/ojs/article/view/375)  
> 14. (PDF) PEFT unlocked: methodologies, formulas, and applications in — [https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA](https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA)  
> 15. A Comprehensive Survey of Rank Budgeting LoRA Variants — [https://aclanthology.org/2026.findings-emnlp.2430.pdf](https://aclanthology.org/2026.findings-emnlp.2430.pdf)  
> 16. QATFactory: A Versatile, Deployment-Aligned Framework for ... - arXiv — [https://arxiv.org/pdf/2609.39223](https://arxiv.org/pdf/2609.39223)  
> 17. Is Fine-Tuning Better Than Prompt Engineering in 2026? - LLM Stats — [https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026](https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026)  
> 18. GRPO and DAPO: reward dispersion gates the learning signal — [https://diffio.ai/blog/grpo-dapo/](https://diffio.ai/blog/grpo-dapo/)  
> 19. LoRA Soups: Modular Skill Composition - Emergent Mind — [https://www.emergentmind.com/topics/lora-soups](https://www.emergentmind.com/topics/lora-soups)  
> 20. Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning — [https://www.alphaxiv.org/abs/2303.15647](https://www.alphaxiv.org/abs/2303.15647)  
> 21. PEFT: Parameter-Efficient Fine-Tuning Methods for LLMs — [https://huggingface.co/blog/samuellimabraz/peft-methods](https://huggingface.co/blog/samuellimabraz/peft-methods)  
> 22. LoRA-FA: Memory-efficient Low-rank Adaptation for Large ... - arXiv — [https://arxiv.org/html/2308.03303v1](https://arxiv.org/html/2308.03303v1)  
> 23. Universal Language Model Fine-tuning for Text Classification — [https://aclanthology.org/P18-1031/](https://aclanthology.org/P18-1031/)  
> 24. ULMFiT: Universal Language Model Fine-tuning for Text Classification — [https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf](https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf)  
> 25. ULMFiT: Universal Language Model Fine-tuning | PDF - Scribd — [https://www.scribd.com/document/463287643/1801-06146](https://www.scribd.com/document/463287643/1801-06146)  
> 26. (PDF) Universal Language Model Fine-tuning for Text Classification — [https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification](https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification)  
> 27. VeRA: Vector-based Random Matrix Adaptation - arXiv — [https://arxiv.org/pdf/2310.11454](https://arxiv.org/pdf/2310.11454)  
> 28. Parameter-Efficient Transfer Learning for NLP — [https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)  
> 29. SeMi-LoRA: Enhancing Low-Rank Adaptation via Separation ... - IJCAI — [https://ijcai.org/proceedings/2026/671](https://ijcai.org/proceedings/2026/671)  
> 30. Advancing Parameter Efficiency in Fine-tuning via Representation — [https://research.monash.edu/files/775801175/775800129-oa.pdf](https://research.monash.edu/files/775801175/775800129-oa.pdf)  
> 31. arXiv:2402.15179v3 [cs.LG] 2 Jun 2024 — [https://arxiv.org/pdf/2402.15179](https://arxiv.org/pdf/2402.15179)  
> 32. Low-Rank Adaptation with Task-Relevant Feature Enhancement for — [https://openreview.net/pdf?id=nqiFYh5VOV](https://openreview.net/pdf?id=nqiFYh5VOV)  
> 33. Parameter-Efficient Fine-Tuning for Foundation Models - GitHub — [https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md](https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md)  
> 34. EXPLORING SPARSITY FOR PARAMETER EFFICIENT FINE — [https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf](https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf)  
> 35. LoRA: Low-Rank Adaptation of Large Language Models - arXiv — [https://arxiv.org/html/2106.09685v2](https://arxiv.org/html/2106.09685v2)  
> 36. A Unified Study of LoRA Variants: Taxonomy, Review, Codebase — [https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation](https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation)  
> 37. LoRA: Low-Rank Adaptation of Large Language Models - alphaXiv — [https://www.alphaxiv.org/abs/2106.09685](https://www.alphaxiv.org/abs/2106.09685)  
> 38. LoRA & QLoRA: Fine-tuning LLMs on a Budget : Guide | Tensoria — [https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide](https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide)  
> 39. AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine — [https://arxiv.org/html/2303.10512v2](https://arxiv.org/html/2303.10512v2)  
> 40. Parameter-Efficient Fine-Tuning for Low-Resource Text-to-Speech — [https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf](https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf)  
> 41. LoRA - Hugging Face — [https://huggingface.co/docs/peft/main/en/package_reference/lora](https://huggingface.co/docs/peft/main/en/package_reference/lora)  
> 42. AltLoRA: Towards Better Gradient Approximation in Low-Rank — [https://openreview.net/pdf?id=9YNJ03jYsU](https://openreview.net/pdf?id=9YNJ03jYsU)  
> 43. tune a huge model by training two tiny matrices - Govind Waghmare — [https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf](https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf)  
> 44. LoRA: Efficient Adaptation for LLMs | PDF - Scribd — [https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685](https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685)  
> 45. Parameter-Efficient Fine Tuning Technique In Lightweight Large — [https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions](https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions)  
> 46. lora based parameter efficient fine-tuning using optimal quantization — [https://openreview.net/pdf?id=v4Bl6tfaaO](https://openreview.net/pdf?id=v4Bl6tfaaO)  
> 47. Trans-LoRA : towards data-free Transferable Parameter Efficient — [https://neurips.cc/virtual/2024/poster/94447](https://neurips.cc/virtual/2024/poster/94447)  
> 48. LoRA based Parameter Efficient Fine-Tuning using Optimal — [https://openreview.net/pdf?id=nYyCgHzStF](https://openreview.net/pdf?id=nYyCgHzStF)  
> 49. 1 Introduction - arXiv — [https://arxiv.org/html/2610.37206v1](https://arxiv.org/html/2610.37206v1)  
> 50. Post-Training: RLHF, DPO, and What Builds the Frontier — [https://blog.prompt20.com/posts/post-training-rlhf-dpo/](https://blog.prompt20.com/posts/post-training-rlhf-dpo/)  
> 51. Alignment Methods for Language Models: A Machine Learning — [https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf](https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf)  
> 52. Alignment Methods for Language Models | PDF - Scribd — [https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models](https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models)  
> 53. (PDF) Bayesian-LoRA: LoRA based Parameter Efficient Fine-Tuning — [https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates](https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates)  
> 54. A Bayesian Interpretation of Adaptive Low-Rank Adaptation — [https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf](https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf)  
> 55. ElaLoRA: Elastic & Learnable Low-Rank Adaptation for Efficient — [https://arxiv.org/html/2504.00254](https://arxiv.org/html/2504.00254)  
> 56. A Comparative Evaluation of QLoRA and AdaLoRA for Parameter — [https://journals.adbascientific.com/aiapp/article/download/111/108/1416](https://journals.adbascientific.com/aiapp/article/download/111/108/1416)  
> 57. AdaLoRA - Hugging Face — [https://huggingface.co/docs/peft/package_reference/adalora](https://huggingface.co/docs/peft/package_reference/adalora)  
> 58. PRILoRA: Pruned and Rank-Increasing Low-Rank Adaptation — [https://aclanthology.org/2024.findings-eacl.18.pdf](https://aclanthology.org/2024.findings-eacl.18.pdf)  
> 59. arXiv:2401.11316v1 [cs.CL] 20 Jan 2024 — [https://arxiv.org/pdf/2401.11316](https://arxiv.org/pdf/2401.11316)  
> 60. QLoRA: Efficient Finetuning of Quantized LLMs - alphaXiv — [https://www.alphaxiv.org/abs/2305.14314](https://www.alphaxiv.org/abs/2305.14314)  
> 61. LoRA-Fine-Tuning-Aware Quantization for Large Language Models — [https://arxiv.org/html/2310.08659v1](https://arxiv.org/html/2310.08659v1)  
> 62. RA-LoRA: Rank-Adaptive Parameter-Efficient Fine-Tuning for — [https://aclanthology.org/2024.findings-acl.933.pdf](https://aclanthology.org/2024.findings-acl.933.pdf)  
> 63. Rank-Insensitive LoRA-Based Quantization Error Compensation for — [https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145](https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145)  
> 64. LoRA-FA: Memory-efficient Low-rank Adaptation for Large Language — [https://openreview.net/forum?id=RbKThNNFxr](https://openreview.net/forum?id=RbKThNNFxr)  
> 65. The Primacy of Magnitude in Low-Rank Adaptation - arXiv — [https://arxiv.org/html/2507.06558v2](https://arxiv.org/html/2507.06558v2)  
> 66. A Categorical Atlas of Parameter-Efficient Fine-Tuning - arXiv — [https://arxiv.org/html/2610.12728v1](https://arxiv.org/html/2610.12728v1)  
> 67. longlora: efficient fine-tuning of long- context large language models — [https://arxiv.org/pdf/2309.12307](https://arxiv.org/pdf/2309.12307)  
> 68. LongLoRA: Efficient Fine-tuning of Long-Context Large Language — [https://www.alphaxiv.org/abs/2309.12307](https://www.alphaxiv.org/abs/2309.12307)  
> 69. GitHub - sarvechqadir/LongLora — [https://github.com/sarvechqadir/LongLora](https://github.com/sarvechqadir/LongLora)  
> 70. TIES-MERGING: Resolving Interference When Merging Models - NIPS — [https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf)  
> 71. TIES-Merging: Resolving Interference When Merging Models — [https://www.alphaxiv.org/abs/2306.01708](https://www.alphaxiv.org/abs/2306.01708)  
> 72. Fine-Tuning with LoRA & QLoRA - AI Engineering from Scratch — [https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora](https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora)  
> 73. Arcee's MergeKit: A Toolkit for Merging Large Language Models — [https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models](https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models)  
> 74. LoRA - PEFT - Hugging Face — [https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora](https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora)  
> 75. TIES-Merging: Robust Model Integration - Emergent Mind — [https://www.emergentmind.com/topics/ties-merging](https://www.emergentmind.com/topics/ties-merging)  
> 76. DoRA: Weight-Decomposed Low-Rank Adaptation - arXiv — [https://arxiv.org/pdf/2402.09353](https://arxiv.org/pdf/2402.09353)  
> 77. Introducing DoRA, a High-Performing Alternative to LoRA for Fine — [https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)  
> 78. DoRA: Weight-Decomposed Low-Rank Adaptation — [https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf](https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf)  
> 79. DoRA: Weight-Decomposed Low-Rank Adaptation [Quick Review] — [https://liner.com/review/dora-weightdecomposed-lowrank-adaptation](https://liner.com/review/dora-weightdecomposed-lowrank-adaptation)  
> 80. DoRA Surpasses LORA: A New Frontier in Weight-Decomposed — [https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c](https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c)  
> 81. DoRA: Weight-Decomposed Low-Rank Adaptation - GitHub — [https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf)  
> 82. Fine-tuning and low-rank adaptation: a reader on changing a model — [https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/](https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/)  
> 83. RoRA: Efficient Fine-Tuning of LLM with Reliability Optimization for — [https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation](https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation)  
> 84. DoRA: Weight-Decomposed Low-Rank Adaptation - Shih-Yang Liu — [https://nbasyl.github.io/DoRA-project-page/](https://nbasyl.github.io/DoRA-project-page/)  
> 85. LoRA+: Efficient Low Rank Adaptation of Large Models | alphaXiv — [https://www.alphaxiv.org/abs/2402.12354](https://www.alphaxiv.org/abs/2402.12354)  
> 86. LoRA+: Efficient Low Rank Adaptation of Large Models - OpenReview — [https://openreview.net/pdf?id=NEv8YqBROO](https://openreview.net/pdf?id=NEv8YqBROO)  
> 87. GitHub - nikhilgsh/loraplus — [https://github.com/nikhil-ghosh-berkeley/loraplus](https://github.com/nikhil-ghosh-berkeley/loraplus)  
> 88. PiSSA: Principal Singular Values and Singular Vectors Adaptation of — [https://github.com/GraphPKU/PiSSA](https://github.com/GraphPKU/PiSSA)  
> 89. ORTHONORMAL REGULARIZATION IN LOW-RANK ADAPTATION — [https://openreview.net/pdf?id=qE5RqmebGG](https://openreview.net/pdf?id=qE5RqmebGG)  
> 90. OLoRA: Orthonormal Low-Rank Adaptation of Large Language — [https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models](https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models)  
> 91. SALTQ: SALIENCY-ALLOCATED LOW-BIT TRAINABILITY FOR — [https://openreview.net/pdf?id=2lYGsmAKvN](https://openreview.net/pdf?id=2lYGsmAKvN)  
> 92. LoRA · Hugging Face - 抱抱脸文档 — [https://hugging-face.cn/docs/peft/developer_guides/lora](https://hugging-face.cn/docs/peft/developer_guides/lora)  
> 93. Put the Space of LoRA Initialization to the Extreme to Preserve Pre — [https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569](https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569)  
> 94. ‪Aochuan Chen‬ - ‪Google Scholar‬ — [https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en](https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en)  
> 95. Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning — [https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning](https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning)  
> 96. MEMORY-EFFICIENT LLM TRAINING - GALORE - OpenReview — [https://openreview.net/pdf?id=AzqPyO22zt](https://openreview.net/pdf?id=AzqPyO22zt)  
> 97. Memory-Efficient LLM Training by Gradient Low-Rank Projection — [https://arxiv.org/html/2403.03507](https://arxiv.org/html/2403.03507)  
> 98. adaptive gradient rank and moments for memory-efficient llms training — [https://openreview.net/pdf?id=LvNROciCne](https://openreview.net/pdf?id=LvNROciCne)  
> 99. Daily Papers - Hugging Face — [https://huggingface.co/papers?q=RL-tuned%20LoRA](https://huggingface.co/papers?q=RL-tuned%20LoRA)  
> 100. Chenyu Zhu - Homepage — [https://zcy233035.github.io/](https://zcy233035.github.io/)  
> 101. How GRPO Actually Updates a Model - DEV Community — [https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0](https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0)  
> 102. GRPO Trainer - Hugging Face — [https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer](https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer)  
> 103. Reinforcement Learning from Human Feedback - arXiv — [https://arxiv.org/html/2504.12501v12](https://arxiv.org/html/2504.12501v12)  
> 104. Alignment with Pointwise Regression and Exact Partition Functions — [https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf](https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf)  
> 105. SimPO: Simple Preference Optimization with a Reference-Free — [https://openreview.net/forum?id=3Tzcot1LKb](https://openreview.net/forum?id=3Tzcot1LKb)  
> 106. Simple Preference Optimization with a Reference-Free Reward - NIPS — [https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html](https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html)  
> 107. What Is ORPO (Odds Ratio Preference Optimisation)? - Innoline — [https://innoline.ai/en/glossary/orpo/](https://innoline.ai/en/glossary/orpo/)  
> 108. Hybrid Routing for a Mixture of LoRA Experts — [https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344](https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344)  
> 109. LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks — [https://www.alphaxiv.org/abs/2410.13025](https://www.alphaxiv.org/abs/2410.13025)  
> 110. LORA: EFFICIENT AND EFFECTIVE LOW-RANK ADAPTATION — [https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf)  
> 111. LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents — [https://arxiv.org/html/2602.01053v2](https://arxiv.org/html/2602.01053v2)  
> 112. Fine-Tuning LLMs 2026: LoRA, QLoRA, DPO, GRPO - Future AGI — [https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/](https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/)  
> 113. DAPO: An Open-Source LLM Reinforcement Learning System at Scale — [https://arxiv.org/pdf/2503.14476](https://arxiv.org/pdf/2503.14476)  
> 114. SeedLoRA: A Fusion Approach to Efficient LLM Fine-Tuning — [https://icml.cc/virtual/2025/poster/46328](https://icml.cc/virtual/2025/poster/46328)  
> 115. Lora Qlora Recipes (Grade A) - Claude Skill - Skills Directory — [https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes](https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes)  
> 116. Extended Abstract - CS 224R Deep Reinforcement Learning — [https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf](https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf)  
> 117. Connecting Low-Rank Adapters and Policy Stability in GRPO Fine — [https://www.merl.com/publications/docs/TR2026-092.pdf](https://www.merl.com/publications/docs/TR2026-092.pdf)  
> 118. How a Physics Student Reproduced Cutting-Edge RL Research in — [https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926](https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926)  
> 119. NeMo - chrislabs.ai — [https://www.chrislabs.ai/nvidia-software/nemo](https://www.chrislabs.ai/nvidia-software/nemo)  
> 120. arXiv:2504.00254v1 [cs.LG] 31 Mar 2025 — [https://arxiv.org/pdf/2504.00254?](https://arxiv.org/pdf/2504.00254?)  
> 121. The Primacy of Magnitude in Low-Rank Adaptation - OpenReview — [https://openreview.net/forum?id=s4LnWgjacg](https://openreview.net/forum?id=s4LnWgjacg)  
> 122. (PDF) LoRAFusion: Efficient LoRA Fine-Tuning for LLMs — [https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs](https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs)  
> 123. Naive Prompt Optimization: Rethinking the Need for Complex ... - arXiv — [https://arxiv.org/html/2608.27266v1](https://arxiv.org/html/2608.27266v1)  
> 124. GEPA: The Game-Changing DSPy Optimizer for Agentic AI — [https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/](https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/)  
> 125. Fine-Tuning and Prompt Optimization: Two Great Steps that Work — [https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together](https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together)  
> 126. 3 Ways NVFP4 Accelerates AI Training and Inference — [https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/](https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/)  
> 127. Best GPU for LLMs in 2027 | Inference, Fine-Tuning, Training — [https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/](https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/)  
> 128. Technical Deep Dive into AMD MLPerf Training v6.1 Results — [https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html)  
> 129. Parameter-Efficient Fine-Tuning with Learnable Rank - arXiv — [https://arxiv.org/html/2606.04325v1](https://arxiv.org/html/2606.04325v1)  
> 130. Shih-Yang Liu | alphaXiv — [https://www.alphaxiv.org/@shih-yang-liu](https://www.alphaxiv.org/@shih-yang-liu)  
> 131. Quantization, LoRA & Serving: LLM Deployment Guide 2025 — [https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/](https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/)  
> 132. Context Compression for Long-Horizon AI Agents: Lifecycle — [https://www.preprints.org/manuscript/202607.0924](https://www.preprints.org/manuscript/202607.0924)  
> 133. ChunkKV: Semantic-Preserving KV Cache Compression for Efficient — [https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference](https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference)  
> 134. PatchKV: Weight-Space Compensation of KV Cache - arXiv — [https://arxiv.org/html/2609.39329](https://arxiv.org/html/2609.39329)  
> 135. Top 20 LLM (Large Language Models) Interview Questions: [2026] — [https://www.techinterview.net/questions/large-language-models-interview-questions](https://www.techinterview.net/questions/large-language-models-interview-questions)  
> 136. When Does Fine-Tuning Overtake Prompting? An Accuracy and — [https://openreview.net/pdf?id=DONjzNvUq2](https://openreview.net/pdf?id=DONjzNvUq2)  
> 137. Apple MLX in 2026: A Developer Guide to Local AI on Mac — [https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)  
> 138. Train Your Own LLM on MacBook: A Fine-tuning Guide with MLX — [https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a](https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a)  
> 139. Efficient Fine-tuning of Large Language Models Based on — [https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques](https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques)  
> 140. Hebbian-Guided Bi-Directional Rank Adaptation for Parameter — [https://aclanthology.org/2026.findings-acl.954.pdf](https://aclanthology.org/2026.findings-acl.954.pdf)  
> 141. arXiv:2308.12043v1 [cs.CL] 23 Aug 2023 — [https://arxiv.org/pdf/2308.12043](https://arxiv.org/pdf/2308.12043)  
