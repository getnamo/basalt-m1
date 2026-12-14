# **大型神经网络微调方法的编年体演化（2018–2027）：分类体系、数学机制、基准测试与协议**

**作者：** Aleksei Boklag · **许可：** 正文 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)，代码清单 MIT · 发布于 [basalt](https://github.com/goodmai/basalt)，2026 年 12 月 3 日 · 第二部分（[专著 1](evo.zh.md) 续篇）· 习题集：issue [#1075](https://github.com/goodmai/basalt/issues/1075) · 由俄文原版借助 AI 翻译，以[俄文版](finetune.ru.md)为准。 · 语言：[Русский](finetune.ru.md) · [English](finetune.en.md) · [Français](finetune.fr.md) · [Español](finetune.es.md) · **中文** · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **引言**

2018 至 2027 年间大型神经网络微调（fine-tuning）的演化，呈现出一条从耗费资源更新模型全部参数，逐步转向低维子空间精细适应、硬件原生 4-bit 矩阵以及随机推理策略的连续演进路径。推动这一进程的核心动力在于基座架构规模的指数级增长——从 GPT-1 的 1.2 亿参数、GPT-2 的 15 亿参数，跃升至 GPT-3 的 1750 亿参数以及 GPT-4 级别模型估计的 1.76 万亿参数（据 Wang et al., 2025 综述），这一增长速度远超加速器显存容量与带宽的提升幅度。参数高效微调方法（PEFT — *Parameter-Efficient Fine-Tuning*）使得语言、扩散及多模态模型在仅训练不足总参数量 0.01–1% 的条件下即可适配特定任务，将显存需求降低 3–16 倍，且往往能达到与全量微调（Full Fine-Tuning, FFT）持平甚至更优的效果。  
在单篇分析报告中直接罗列超过千篇独立文献并不现实，因此本研究的实证基础建立在科学计量切片、同行评审元综述以及覆盖 2018–2026 年数千篇文献的一手原始论文的综合之上（截至 2026 年末，并将已确认的工业趋势外推至 2027 年）。语言建模领域年度科研论文总量从 2020 年的 3,050 篇增长至 2025 年的 96,922 篇；一项针对 LLM 适应与事实准确性的专题系统综述（2021–2025）索引了来自 IEEE Xplore、arXiv、ACM DL、ScienceDirect 与 SpringerLink 的 818 篇一手论文；面向高能效小语言模型的文献计量分析（2021–2026）则记录了从 2021 年 3 篇激增至 2024 年 256 篇、2025 年 735 篇的爆发态势。LoRA 开创性论文（Hu et al., 2021）截至 2026 年在 Semantic Scholar 上已累计超过 26,600 次引用，QLoRA 论文（Dettmers et al., 2023）引用数接近 6,500 次（作者团队本身在单轮实证周期内训练了逾 1,000 个模型）。发表于 *Nature Machine Intelligence*（Ding et al., 2023；1,387 次引用）、*arXiv:2403.14608*（Han et al., 2024；837 次引用）、*Artificial Intelligence Review*（Wang et al., 2025；收录逾 100 种方法）、*IEEE TPAMI*（Xu et al., 2026）、*TACL*（2026）以及 *Findings of EMNLP*（Ploner & Akbik, 2026）的权威分类综述均证实，LoRA 家族变体构成了现代 PEFT 全部方法学创新的约 70%。  
整部微调演化史可划分为三次技术浪潮。第一波浪潮（2018–2022）解决了参数爆炸难题，完成了从逐层解冻和内置适配器模块到零推理延迟线性重参数化（LoRA）以及基于 RLHF/PPO 的人类偏好对齐的跨越。第二波浪潮（2023–2024）借助 4-bit 量化（QLoRA）、自适应秩分配（AdaLoRA）、权重的幅值与方向分解（DoRA）、谱初始化（PiSSA、OLoRA）、梯度投影（GaLore）以及去除奖励模型或评论家网络（DPO、ORPO、SimPO、GRPO），攻克了显存墙及与全量微调之间的优化差距。第三波浪潮（2025–2027）则将重心从单纯的监督微调（SFT）转向基于可验证奖励的推理强化学习（RLVR：DeepSeek-R1、DAPO）、硬件原生 4-bit 训练（NVFP4、MXFP4）、微适配器动态组合（MoE-LoRA、LoRA Soups）、与 KV 缓存压缩的协同设计，以及将权重更新与自动提示词演化（DSPy + GEPA）相结合的严格经济学筛选。

## **微调方法分类体系**

在 2023–2026 年的元综述中，PEFT 经典的三分法（加性方法、选择性方法与重参数化方法）已被扩展为七大功能类别，进一步囊括梯度显存优化、量化感知训练、策略对齐与适配器组合。

| 方法类别 | 核心机制 | 代表技术 | 可训练参数占比 | 推理延迟 | 主要权衡 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. 全量微调与梯度投影** | 直接更新全部权重 $W \in \mathbb{R}^{d \times k}$，或对梯度及优化器状态做低秩投影 | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100%（满秩更新） | 零 | 表达能力最强且无低秩“天花板”，但灾难性遗忘风险更高 |
| **2. 加性方法（模块与软提示词）** | 在冻结基座的同时插入新的串行/并行“瓶颈”层或可训练连续前缀 | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0.02–6.0% | 变慢 20–60%（(IA)³ 除外） | 模块化程度高，但会增加推理延迟且前缀占用上下文窗口 |
| **3. 选择性与稀疏方法（Selective / Sparse）** | 解冻既有权重中的极小部分子集，或在空间域/小波域训练稀疏掩码 | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0.01–0.5% | 零（相加合并后） | 可形成满秩更新（WaveFT），但稀疏梯度的硬件向量化更复杂 |
| **4. 重参数化（LoRA 家族）** | 用低秩矩阵乘积、范数分解或谱基近似权重增量 $\Delta W$ | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0.01–1.5% | 零（融合 $W_0 + \Delta W$ 后） | 质量与速度达到最佳平衡；对学习率与模块选择（all-linear）高度敏感 |
| **5. 量化感知微调（Q-PEFT / FP4 QAT）** | 以 2–4 bit 存储基座并实时反量化（NF4），或执行原生 4-bit 矩阵乘（NVFP4/MXFP4） | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0.1–1.5%（QAT 中为 100%） | 零（原生 FP4 或 QA-LoRA 下） | 显存节省高达 75–79%，但经典 QLoRA 中将 16-bit 适配器直接并入 4-bit 基座会损失精度 |
| **6. 偏好对齐与 RL 后训练** | 基于成对偏好、二值反馈或确定性验证器（RLVR）进行策略优化 | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | 完整模型或 LoRA（低至 $r = 1$） | 零 | RL 在复杂推理上的泛化优于易于记忆的 SFT，但需控制熵崩塌 |
| **7. 组合、融合与提示词演化** | 在权重空间合并独立适配器（merging）、逐 token 路由（MoE-LoRA）或演化式指令编译 | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0%（merging / GEPA）或小型路由器 | 零至极小 | 缓解任务冲突（“跷跷板效应”），在小数据集上常可替代权重训练 |

这一分类体系的实际意义取决于神经网络训练的三项系统性制约：优化器状态体积、反向传播时的基座权重与激活显存，以及在线服务时的推理延迟。在 2019–2021 年的早期研究中，可训练参数数量的减少常被等同于按比例节省 GPU 显存。然而 Lialin 等（2023）的大规模实证审计与 Zhang 等（2023）的激活分析表明，这种关系是非线性的：即便冻结基座网络 99.5% 的权重，反向传播经过适配器时仍需保存中间激活，而 16-bit 格式下 650 亿参数的冻结基座本身即占据约 130 GB。正是对这些制约的逐一解除——先优化器状态、再基座存储、继而激活显存、最终到推理质量——构成了该领域演进的完整时间线逻辑。

## **2018–2019：通用知识迁移与首批加性适配器**

### **2018：ULMFiT 与语言模型稳定微调的诞生**

2018 年以前，自然语言处理（NLP）中的迁移学习主要局限于将静态词嵌入迁移至网络第一层。Jeremy Howard 与 Sebastian Ruder 的论文 **ULMFiT**（*Universal Language Model Fine-Tuning*，ACL 2018）证明，预训练语言模型可以在目标任务上实现完整且稳定的微调而不会发生灾难性遗忘。作者提出了三阶段协议（通用语料预训练 → 领域文本语言模型微调 → 分类器微调），并确立了三项沿用至今的算法技巧：

> 1. **判别式微调（Discriminative Fine-Tuning）。** 由于底层提取通用语言特征而高层编码领域语义，参数 $\theta$ 被按层划分为 $\{\theta^1, \dots, \theta^L\}$，并采用几何递减的学习率：
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> 经经验调优的除数 2.6 可有效保护底层基础表征不被破坏。  
> 2. **倾斜三角学习率调度（Slanted Triangular Learning Rates, STLR）。** 学习率 $\eta_t$ 先在迭代总步数 $T$ 的 $\text{cut\_frac}$ 比例（通常为 0.1）内快速线性上升，随后以最小/最大比率 $\text{ratio}$（通常为 32）平滑衰减：
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{若 } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{否则} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> 该方案奠定了现代预热加衰减（warmup + decay）学习率调度的标准。  
> 3. **渐进式解冻（Gradual Unfreezing）。** 在分类阶段仅从最后一层开始训练，此后每个 epoch 逐层向下解冻一层。

在六项文本分类基准测试中，ULMFiT 将错误率降低了 18–24%（其中 AG News 降低 23.7%），仅凭 100 条标注样本便达到了在 100 倍规模数据集上从头训练相当的质量。

### **2019：Houlsby 加性适配器（瓶颈适配器）**

随着业界转向 Transformer（BERT、GPT-2），全量微调会为每项任务生成一份数 GB 的独立权重副本。2019 年，Neil Houlsby 等人（ICML 2019）提出 **Adapter Tuning**（Houlsby 适配器，*AdapterH*）——首个面向 Transformer 架构的系统性 PEFT 方法。  
网络全部原始权重保持冻结，并在自注意力与 FFN 子层之后插入带有残差连接的紧凑“瓶颈”（bottleneck）模块：  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

其中矩阵 $W_{\text{down}} \in \mathbb{R}^{d \times r}$ 将隐藏表征 $h \in \mathbb{R}^d$ 压缩至维度 $r \ll d$，$f(\cdot)$ 为非线性激活函数，$W_{\text{up}} \in \mathbb{R}^{r \times d}$ 恢复原有维度。将适配器权重初始化为接近零的值，保证了起始阶段模块几乎等价于恒等映射。仅训练 0.1–6% 参数的 Houlsby 适配器便达到了全量微调的水平。更为精简的变体 **AdapterP**（Pfeiffer et al., 2020/2021）仅在 FFN 与 LayerNorm 之后保留一个适配器。然而后续对比分析揭示了该家族的两项明显缺陷：随着模型规模增大，AdapterP 落后于 AdapterH 高达 15 个百分点；而串行插入网络层使推理延迟上升了 20–60%。

## **2020：稀疏适应与低内在维度假说**

2020 年浮现出两条新路径：对原始权重实施选择性稀疏更新，以及从理论上论证适应空间的压缩原理。在 **Diff Pruning** 方法（Guo et al., ACL 2020/2021）中，更新后的权重写为 $\theta = \theta_0 + \delta$，并通过随机掩码对增量向量 $\delta$ 施加 $L_0$ 范数的可微近似：

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

尽管训练结束后仅约 0.5% 的参数发生变化，但在训练阶段仍需存储稠密掩码与全维梯度（高达基座参数量的 200%），限制了其实际部署。同年，Zhao 等（EMNLP 2020）展示了在冻结语言模型之上学习二值掩码的竞争力。  
该年度最具突破性的理论成果是 Aghajanyan 等人的论文 **《Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning》**（2020 / ACL 2021）。作者借助快速 Fastfood 变换将紧凑向量 $\theta^d \in \mathbb{R}^d$ 投影到完整权重空间 $\mathbb{R}^D$（$\theta^D = \theta_0^D + P(\theta^d)$，即 Intrinsic SAID 方案），测得达到全量微调 90% 性能所需的最小自由度——内在维度 $d_{90}$。对于 RoBERTa-base（1.25 亿参数），$d_{90}$ 仅需 896 个参数（而随后的 LoRA 约为 30 万）；并且模型预训练规模越大，其在下游任务上的内在维度反而越*低*。这一规律直接催生了 2021 年的概念突破。

## **2021：LoRA 革命、选择性微调与软提示词**

### **LoRA（低秩适应，Hu et al.）**

2021 年 6 月，微软研究院学者发表 **LoRA**（ICLR 2022），确立了参数高效微调的基石标准。将低内在维度假说迁移至 Transformer 每个线性矩阵 $W_0 \in \mathbb{R}^{d \times k}$ 的*增量* $\Delta W$ 上，LoRA 冻结 $W_0$，并将更新表示为两个低秩矩阵 $B \in \mathbb{R}^{d \times r}$ 与 $A \in \mathbb{R}^{r \times k}$（$r \ll \min(d, k)$）的乘积：

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

其中 $\alpha$ 为缩放超参数（常固定为 16/32 或按秩成比例设为 $\alpha = 2r$），用于在 $r$ 变化时稳定更新幅度。  
初始化确保训练起点与基座模型完全一致：矩阵 $A$ 用随机高斯噪声（在 Hugging Face PEFT 库中为 Kaiming 均匀分布）填充，而 $B$ 严格置零，使第零步满足 $\Delta W = BA = 0$。其核心工程优势在于变换的线性性：训练完成后，适配器可通过数学相加融合进基座权重：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

从而实现**推理零额外开销**——模型运行延迟与原始网络完全相同。从优化动力学角度看，适配器矩阵的梯度形式为：

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

当学习率 $\eta$ 较小时，单步有效矩阵改变量可近似为 $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$，即 LoRA 在数学上等价于基座层全量梯度的隐式压缩器。  
在 GPT-3 175B 上，对 $W_q, W_v$ 投影应用 LoRA（$r = 4$）使可训练参数量骤降 10,000 倍（降至 470 万，约占基座的 0.003–0.01%），训练显存消耗降为三分之一（从 1.2 TB 降至 350 GB），检查点大小从 350 GB 压缩至 35 MB（100 个专用适配器仅需 354 GB 而非 35 TB），训练吞吐提升约 25%（V100 上从 32.5 提升至 43.1 tokens/s）。与此同时，在 MNLI-matched 上 LoRA 取得 91.7%，高于全量微调的 89.5%。

### **2021 年并行方向：BitFit、Prefix/Prompt Tuning、Compacter 与 FishMask**

同年还形成了无需对权重做矩阵分解的替代 PEFT 分支。**BitFit**（Ben-Zaken et al., 2021 / ACL 2022）证明仅解冻偏置（bias）向量——约占 0.05–0.1% 参数——即可在 NLU 任务中获得具竞争力的表现。**Prefix-Tuning**（Li & Liang, 2021）在每个注意力层的键和值中前置可训练连续前缀向量 $P_K, P_V \in \mathbb{R}^{l_p \times d}$——$\text{Attn}(Q, [P_K; K], [P_V; V])$——并在训练期借助辅助 MLP 网络稳定收敛。**Prompt Tuning**（Lester et al., 2021）将其简化为仅置于网络输入端的“软 token”（~0.1% 参数），证明当模型规模超过 100 亿参数时与全量微调的性能差距消失；**P-Tuning**（Liu et al.）进一步加入了带 LSTM 编码器的灵活提示词布局。此外，**Compacter**（Karimi Mahabadi et al., 2021）利用超复数 Kronecker 积将适配器压缩至 0.05–0.07% 参数，而 **FishMask**（Sung et al., 2021）则采用 Fisher 信息矩阵的对角近似来选择性训练最关键的 0.01–0.5% 权重。

## **2022：PEFT 统一视角、激活缩放与 RLHF 的诞生**

### **PEFT 统一视图、(IA)³、DyLoRA 与张量积**

2022 年，论文 **Towards a Unified View of Parameter-Efficient Transfer Learning**（He et al., ICLR 2022）将适配器、Prefix-Tuning 与 LoRA 统一归约为对隐状态执行 $h \leftarrow h + s \cdot \Delta h$ 修正的数学框架。在此基础上诞生了混合架构 **MAM Adapter**（在 FFN 中结合缩放并行适配器并在注意力中加入前缀；0.5% 参数）与 **UniPELT**（Mao et al., ACL 2022；对 LoRA、前缀与适配器做门控组合；1.0% 参数），尽管后续独立评测指出它们在资源受限场景下对超参数高度敏感。  
与此同时涌现出三种重要的替代参数化机制。**(IA)³**（*Infused Adapter by Inhibiting and Amplifying Inner Activations*，Liu et al., NeurIPS 2022）以三个可训练向量 $l_k, l_v, l_{\text{ff}}$ 对激活执行逐元素缩放来替代矩阵适配器：

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

仅耗费 0.02% 参数的 (IA)³ 表明，few-shot PEFT 在精度上优于上下文学习且推理成本大幅降低。**DyLoRA** 算法（Valipour et al., 2022）引入类似 Nested Dropout 的随机秩截断，在单次训练中为整个秩区间 $b \in [1, r_{\max}]$ 同步训练同一对 $(A, B)$ 而无需重复实验。**LoHa**（低秩因子的 Hadamard 积）与 **KronA**（Kronecker 积，0.07% 参数）进一步拓展了代数表达能力。

### **InstructGPT 与 RLHF/PPO 的确立**

2022 年，微调的目标函数本身发生了根本变革。OpenAI 的 **InstructGPT** 研究（Ouyang et al., 2022）证明仅靠监督微调（SFT）不足以遵循复杂的用户意图，确立了三阶段 **RLHF**（*Reinforcement Learning from Human Feedback*）流程：

> 1. **监督微调（SFT）**：在专家示范数据上训练得到基础策略 $\pi_{\text{SFT}}$。  
> 2. **奖励模型训练（Reward Model）**：依据 Bradley–Terry 模型在人类排序的回答对 $(y_w \succ y_l \mid x)$ 上训练 $r_\phi(x, y)$：
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **通过 PPO 优化策略（PPO-ptx）**：最大化预测奖励，同时施加偏离 $\pi_{\text{ref}} = \pi_{\text{SFT}}$ 的 KL 惩罚（防止“奖励刷分”）并混入预训练梯度：
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

效果立竿见影：人类评估者更青睐对齐后的 13 亿参数 InstructGPT 输出，而非 1750 亿参数的基座 GPT-3。然而，同时在显存中驻留四个庞大模型（策略、参考模型、奖励模型与评论家模型）的需求及 PPO 的不稳定性，刺激了 2023–2025 年的一系列简化浪潮。

## **2023：量化（QLoRA）、自适应秩（AdaLoRA）、长上下文、DPO 与适配器融合**

LLaMA 开源权重发布后，2023 年在五个方向上同时取得突破：自适应秩预算分配、单卡 4-bit 训练、上下文窗口扩展、无评论家偏好对齐以及适配器合并。

### **AdaLoRA：秩预算的自适应分配（Zhang et al., ICLR 2023）**

普通 LoRA 为所有层与矩阵 $(W_q, W_k, W_v, W_o, \text{MLP})$ 分配相同的固定秩 $r$，尽管各模块对适应的贡献差异悬殊。**AdaLoRA**（Zhang et al., 2023）以模拟奇异值分解（SVD）的形式参数化更新，而无需在每步执行昂贵的精确 SVD：

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

其中 $P \in \mathbb{R}^{d_1 \times r}$ 与 $Q \in \mathbb{R}^{r \times d_2}$ 分别代表左右奇异向量，$\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ 为奇异值对角矩阵。正交性通过损失函数中的正则惩罚维持：

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

每个三元组 $(P_{*, i}, \lambda_i, Q_{i, *})$ 的重要性通过权重与梯度乘积 $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$ 衡量。为抑制随机噪声，引入指数平滑敏感度 $\bar{I}^{(t)}$ 与不确定性估计 $U^{(t)}$：

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

最终元素得分 $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ 按三元组汇总。从较高的初始秩 $r_{\text{init}}$ 出发，全局调度器逐步将“冗余”层中最不重要的 $\lambda_i$ 归零，把秩预算重新分配给关键 FFN 模块和上层注意力层。在 DeBERTaV3-base（GLUE）上，AdaLoRA（127 万参数）平均分达到 89.46%，优于 LoRA（133 万，88.50%）和全量微调（88.25%），在不足 0.1% 参数预算下于 SQuAD 2.0 上提升 +1.2% F1。

### **QLoRA：微调的 4-bit 民主化（Dettmers et al., NeurIPS 2023）**

尽管 LoRA 大幅压缩了优化器状态显存，将基座模型本身以 BF16 载入仍是主要门槛。**QLoRA**（Dettmers et al., 2023 年 5 月）将微调 650 亿参数模型的显存需求从超过 780 GB 降至不足 48 GB，使单卡训练成为可能且不损失 16-bit 训练质量。QLoRA 架构依托三项创新：

> 1. **4-bit NormalFloat (NF4)。** 针对正态分布权重 $\mathcal{N}(0, \sigma^2)$ 的信息论最优 4-bit 数据格式。不同于均匀 INT4，NF4 的 16 个量化级别按标准正态分布分位数构建（7 个负级别、精确的 0 与 8 个正级别，归一化至区间 $[-1, 1]$），将分辨率集中于零点附近：
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> 计算得到的 16 个 NF4 量化值：[-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]。  
> 2. **双重量化（Double Quantization, DQ）。** 以块大小 64 执行分块量化时，FP32 缩放常数 $c_2^{\text{FP32}}$ 需消耗 $32 / 64 = 0.500$ bit/参数。再按每 256 个常数一块二次量化为 8-bit FP8 格式（附带二级常数 $c_1^{\text{FP32}}$），可将额外开销压低至 $8/64 + 32/(64 \cdot 256) \approx 0.127$ bit/参数，净节省 0.373 bit/参数——对 65B 模型约合 3.03 GB。  
> 3. **分页优化器（Paged Optimizers）。** 利用 CUDA Unified Memory 在长序列激活峰值（gradient checkpointing）期间自动将 AdamW 状态分页换出至系统内存，并在参数更新步换回显存。

前向与反向传播时，权重从 NF4 实时反量化至计算格式 BF16，但权重梯度仅针对 16-bit 适配器 $L_1, L_2$ 计算：

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

在 LLaMA 7B–65B（Alpaca 与 FLAN v2）的 5-shot MMLU 平均分上，采用 NF4+DQ 的 QLoRA 达到 53.1%，对比 BF16 为 53.0%、FP4 为 52.2%；微调产物 **Guanaco 65B** 在单卡训练 24 小时内即在 Vicuna 上达到 ChatGPT 99.3% 的质量。  
经典 QLoRA 的关键局限在于将 16-bit 适配器直接合并进 4-bit 基座时会损失精度（合并需重新加载 BF16 基座），以及在 2-bit 模式下因初始量化误差 $W - q_N(W)$ 而发散。2023 年底出现了两项专项解决方案。**LoftQ**（Li et al., 2023 年 10 月 / ICLR 2024）在训练开始前迭代交替执行残差量化与适配器 SVD 初始化：

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

在 DeBERTaV3-base 的 2-bit NF2 模式下，LoftQ 在 MNLI 上提升逾 +8 个百分点（87.3–88.0% 对比 QLoRA 的 76.5–79.9%），并在 QLoRA 发散的 CoLA 上稳定收敛（59.1–60.5）。另一边，**QA-LoRA**（Xu et al., 2023 / ICLR 2024）将适配器维度与量化分组对齐，使权重合并得以直接在量化空间完成而无需退回 FP16。

### **2023 年其他关键创新：激活显存、压缩、长上下文、DPO 与合并**

与 QLoRA 和 AdaLoRA 并行，研究者还解决了另外五项系统瓶颈。**LoRA-FA (Frozen-A)**（Zhang et al., 2023 年 8 月）攻克了*激活*显存难题：冻结随机初始化矩阵 $A$ 并仅训练 $B$，使得反向传播时只需以 16-bit 保存压缩投影 $XA \in \mathbb{R}^{b \times s \times r}$（占用 $8 b s r L$ 字节，$\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$），将 LLaMA2-7B 峰值显存从 55.6 GB 降至 42.3 GB（最高节省 1.4×）。**VeRA**（Kopiczko et al., 2023 年 10 月 / ICLR 2024）将所有层共享的随机矩阵 $A$ 与 $B$ 全部冻结（由单个随机种子重建），仅保留两个对角缩放向量 $d$ 和 $b$ 可训练：

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

从而把参数量从 $2 L_{\text{tuned}} d_{\text{model}} r$ 锐减至 $L_{\text{tuned}}(d_{\text{model}} + r)$，适配器文件压缩 10–100 倍（仅数百 KB）。**rsLoRA**（Kalajdzievski, 2023 年 11 月）通过将缩放系数 $\alpha / r$ 替换为秩稳定因子 $\alpha / \sqrt{r}$，消除了高秩（$r \ge 64$）下的梯度衰减问题：

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

让适配器容量得以有效向上扩展。  
上下文窗口扩展问题由 **LongLoRA**（Chen et al., 2023 年 9 月 / ICLR 2024）解决。为绕开训练时平方级的 $O(n^2)$ 复杂度，该方法提出**移位稀疏注意力（$\text{S}^2\text{-Attn}$）**：将注意力头一分为二，在后半部分将 token 平移半个分组长度，并在分组内部计算局部注意力（类比 Swin Transformer），从而打通全局信息流。推理阶段模型恢复标准全注意力（兼容 FlashAttention-2）。同时作者发现必须解冻嵌入层（<2% 参数）和归一化层（≤0.004%）。在 65,536 token 长度下，注意力 FLOPs 占比从 72.2% 降至 39.4%，并在单台 8×A100 节点上将 LLaMA2-7B 上下文扩展至 100,000 token（PG-19 困惑度为 2.48–2.50，而普通 LoRA 为 2.98–3.73）。  
对齐领域的颠覆性进展是 **DPO**（*Direct Preference Optimization*，Rafailov et al., 2023 年 5 月），它彻底去除了奖励模型和 PPO 循环。由 KL 正则化奖励最大化可直接推导出最优策略的闭式解：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

代入 Bradley–Terry 模型后配分函数 $Z(x)$ 相互消去，得到直接在偏好对 $(y_w, y_l)$ 上优化的分类损失：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

业界复现汇总数据显示，DPO 在 MT-Bench 上可在 0.3 分内逼近 PPO 质量，而计算开销降低约 10 倍。  
最后，针对将独立训练的模型与适配器合并时消除噪声干扰与符号冲突的问题，**TIES-Merging**（Yadav et al., NeurIPS 2023）与 **DARE**（Yu et al., 2023）相继问世。围绕任务向量 $\tau_t = \theta_t - \theta_{\text{init}}$，TIES-Merging 执行三步操作：（1）**Trim**——按绝对值截断最小参数，仅保留比例 $k\%$（得到 $\hat{\tau}_t$）；（2）**Elect Sign**——按累计幅值确定主导符号 $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$；（3）**Disjoint Merge**——仅对与选定符号一致的非零值 $\hat{\tau}_t^p$ 取平均，得到最终权重 $\theta_m = \theta_{\text{init}} + \lambda \tau_m$。**DARE**（*Drop And REscale*）则预先随机丢弃比例 $p$ 的增量权重并将剩余部分乘以 $\frac{1}{1-p}$ 重新缩放，保持数学期望不变并削弱相互冲突（混合方案 **DARE-TIES** 已成为 MergeKit 与 PEFT 的标准配置）。

## **2024：权重分解（DoRA）、谱初始化（PiSSA/OLoRA）、梯度投影（GaLore）与无评论家 RL**

2024 年的核心课题聚焦于弥合 PEFT 与全量微调在训练动力学上的差距、依托数学严谨的初始化加速收敛、在消费级 GPU 上实现满秩优化，以及摆脱臃肿的评论家模型。

### **DoRA：将权重分解为幅值与方向（Liu et al., ICML 2024 Oral）**

NVIDIA Research 团队在 **DoRA**（*Weight-Decomposed Low-Rank Adaptation*，ICML 2024 Oral 报告——录取率 1.5%）中揭示了 LoRA 与全量微调训练动态产生分歧的深层原因。将权重矩阵 $W \in \mathbb{R}^{d \times k}$ 分解为幅值向量 $m \in \mathbb{R}^{1 \times k}$ 与方向分量 $V \in \mathbb{R}^{d \times k}$ 后，研究者发现全量微调中幅值增量与方向增量呈现**负相关**（网络可精细旋转方向而不剧烈改动范数），而经典 LoRA 中二者被绑定为**正相关**，限制了微调精度。  
DoRA 显式解耦这两个自由度：

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

其中 $\|\cdot\|_c$ 表示按列计算的 $L_2$ 向量范数，$m$ 初始化为 $\|W_0\|_c$ 并直接参与训练（仅增加约 0.01% 参数），LoRA 仅负责方向偏移。为避免分母范数导致反向计算图过度占用显存，对 $C = \|V'\|_c$ 采用梯度剥离（gradient detachment）技巧而几乎不损失精度。训练结束后，$W'$ 可折叠为单一矩阵，实现零推理延迟。  
在八项常识推理基准（Commonsense Reasoning）上，DoRA 全线超越 LoRA：LLaMA-7B 上提升 +3.7 个百分点（78.4% vs 74.7%），LLaMA-13B 上 +1.0 个百分点（81.5% vs 80.5%），LLaMA2-7B 上 +2.1 个百分点（79.7% vs 77.6%），LLaMA3-8B 上 +4.4 个百分点（85.2% vs 80.8%）。极低秩下的优势尤为突出：$r = 4$ 时 DoRA 仍保持 61.89% 准确率（LoRA 仅 39.49%），$r = 8$ 时达 77.96%（LoRA 为 40.74%）。DoRA 与 4-bit 量化基座结合（**QDoRA**）使其在受限硬件上击败 QLoRA。

### **LoRA+：非对称学习率（Hayou et al., ICML 2024）**

基于无限宽度理论（$\mu\text{P}$，Tensor Programs；Hayou et al., 2024 年 2 月）对 LoRA 的分析表明，由于矩阵 $A \in \mathbb{R}^{r \times n}$ 与 $B \in \mathbb{R}^{n \times r}$ 的转置维度关系，统一学习率 $\eta_A = \eta_B$ 在宽网络中会导致次优的特征学习动态。当 $n \to \infty$ 时，为维持 $\Theta(1)$ 量级的稳定特征更新，必须采用非对称缩放：

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

实践中选取固定倍率 $\lambda > 1$（典型 LLM 配置约为 16），可在零额外显存与计算开销下将收敛速度提升至多 2 倍，并将准确率提高 1–2%。

### **谱初始化与替代基：PiSSA、OLoRA、EVA、IR-QLoRA 与 FourierFT**

2024 年多项研究同时证明，以基座矩阵或激活的结构分解取代 $(A, B)$ 的随机初始化能大幅加速收敛。**PiSSA**（*Principal Singular Values and Singular Vectors Adaptation*，Meng et al., NeurIPS 2024）对矩阵 $W = U \Sigma V^\top$ 执行快速 SVD，将最大的 $r$ 个奇异分量置入可训练矩阵 $B$ 与 $A$，将“尾部”留在冻结残差 $W^{\text{res}}$ 中：

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

该方案从第一步起即对基座权重的主方向进行适配。在 4-bit 变体 **QPiSSA** 中，接受 NF4 量化的正是残差 $W^{\text{res}}$，使量化误差平均降低 19–20%（在 LLaMA-3-70B 键投影上最高降低 49%），将 LLaMA-3-70B 在 GSM8K 上的准确率从 81.73%（QLoRA）提升至 86.05%。相近方法 **OLoRA**（Büyükakyüz, 2024 年 6 月）用快速的精简 QR 分解 $W = QR$（$B = Q_{[:, :r]}$，$A = R_{[:r, :]}$，$W_{\text{res}} = W - sBA$）替代 SVD，以极小的一次性初始化代价改善梯度条件数。  
在 2024 年量化感知适应类中，除 LoftQ 与 QA-LoRA 外，**IR-QLoRA**（Qin et al., 2024）通过协同低秩适配器保留熵与权重分布统计量以最小化 4-bit 量化信息损失，同样表现突出。数据驱动初始化由 **EVA**（Paischer et al., 2024——基于输入激活 SVD 按解释方差分配秩）和 **CorDA**（Yang et al., 2024——包含加速适应模式 IPM 与知识保持模式 KPM）推进。在矩阵乘积之外，**FourierFT**（Gao et al., ICML 2024——训练稀疏 2D-DFT 系数，在 LLaMA2-7B 上以 6.4 万参数超越 3,350 万参数的 LoRA）与 **RED**（*Representation Editing*——直接对隐向量执行缩放与偏置 $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$）开拓了新方向。

### **GaLore 与 Q-GaLore：基于梯度投影的满秩训练（Zhao et al., ICML 2024）**

**GaLore**（*Gradient Low-Rank Projection*，Zhao et al., 2024 年 3 月）将低秩近似从权重转移至*梯度*，证明梯度矩阵 $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$（$m \le n$）在训练过程中呈低秩结构。每隔 $T$ 步对梯度做 SVD 计算正交投影算子 $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$，随后在紧凑空间 $\mathbb{R}^{r \times n}$ 中维护 Adam 矩估计 $(M_t, V_t)$，并将更新步反投影回完整权重空间：

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

由于子空间 $P_t$ 周期性切换，权重 $W$ 的累积更新仍保持满秩。权重与优化器状态的总显存占用为 $(mn + mr + 2nr)$，优于 LoRA 的 $(mn + 3mr + 3nr)$。结合 8-bit Adam 与逐层权重更新，**8-bit GaLore** 将 LLaMA-7B 在 C4 上的预训练显存从 58 GB 降至 22.0 GB（总显存 −63.3%、优化器状态 −82.5%），成功将 7B 模型的满秩训练装入单张消费级 RTX 4090（24 GB），并在 200 亿 token 上取得 ~14.6–15 的验证困惑度。其量化衍生版 **Q-GaLore**（INT4 投影与逐层秩适应）进一步实现了在单张 RTX 4060 Ti（16 GB）上从零训练 LLaMA-7B。

### **无评论家 RL 与无参考模型对齐：GRPO、RLOO、ORPO、SimPO 与 KTO**

2024 年围绕抛弃高开销 PPO-RLHF 方案在两条线上展开系统性革新。在在线 RL 方面，**DeepSeekMath**（Shao et al., 2024 年 2 月）提出 **GRPO**（*Group Relative Policy Optimization*），彻底移除评论家模型并节省约 40% GPU 显存。对每个问题 $q$，从旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组 $G$ 个回答 $\{o_1, \dots, o_G\}$ 及对应奖励 $\{r_1, \dots, r_G\}$，回答 $o_i$ 中每个 token 的优势函数通过组内标准化给出：

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

GRPO 目标函数将 PPO 裁剪代理目标与基于采样 token、保证非负的无偏 KL 散度估计器结合：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

其中 $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ 且 $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$。相近算法 **RLOO**（*REINFORCE Leave-One-Out*，Ahmadian et al., 2024）利用组内其余 $G-1$ 条采样的留一基线估计优势：$\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$。  
在离线对齐方面，三项新方法消除了保存参考模型 $\pi_{\text{ref}}$ 的需求并缓解了 DPO 固有的长度偏差。**ORPO**（Hong et al., EMNLP 2024）借助几率比（odds ratio）$\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$ 将 SFT 与对齐融为单一整体损失函数：

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$ (7B) 单阶段即在 AlpacaEval 2.0 取得 12.20%、在 MT-Bench 取得 7.32。**SimPO**（Meng et al., NeurIPS 2024）将隐式奖励定义为带目标间隔 $\gamma > 0$ 的*按长度平均*对数概率：

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
在 Gemma-2-9B-it 上，仅一轮 SimPO 便将 AlpacaEval 2.0 长度受控胜率从 51.1% 推升至 74.6%，且回答更为精炼。同期 **KTO**（Ethayarajh et al., 2024）将卡尼曼–特沃斯基前景理论引入无配对二值信号（“好”/“坏”）训练。

### **技能组合：LoRA Soups (CAT) 与 MoE-LoRA**

为攻克多任务训练中的“跷跷板效应”，模块化适配器组合在 2024 年脱颖而出。**LoRA Soups**（Prabhakar et al., 2024 年 10 月）提出逐层可学习拼接 **CAT**（$\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$），在冻结适配器下仅用 1 个 epoch 于校准切片（训练集的 5%）拟合系数 $\alpha_i^{(\ell)}$，避免交叉干扰噪声 $B_i A_j$。同时作者也指出方法局限：实验主要覆盖两项技能的二元组合，在三种提示格式鲁棒性测试中传统数据混合（DATA-MIX）仍优于合并方法。在动态路线中，**MoELoRA** 与 **HydraLoRA**（Tian et al., 2024）将共享压缩矩阵 $A$ 与多个受可训练路由器切换的专用扩展矩阵 $B_i$ 结合起来。

## **2025：RLVR 推理时代（DeepSeek-R1、DAPO）、《LoRA Without Regret》与提示词演化（GEPA）**

2025 年确立了从模仿式 SFT（主要死记训练集模式）向基于可验证奖励的强化学习（**RLVR** — *Reinforcement Learning with Verifiable Rewards*）的转向，从而真正实现推理能力的迁移与泛化。

### **DeepSeek-R1 与 DAPO：大规模 RL 微调的稳定化**

2025 年 1 月发布的 **DeepSeek-R1**（arXiv:2501.12948）表明，将 GRPO 与确定性验证器（数学表达式校验、代码单元测试、形式化模式验证）结合，可将 AIME 竞赛数学准确率从 15.6% 跃升至 71.0%，并自发诱导出自我检验与中间结论修正行为。  
在基于 Qwen2.5-32B 开源复现该配方时，朴素 GRPO 在 AIME 2024 上止步于 30 分，不及 DeepSeek-R1-Zero-Qwen-32B 的 47 分。2025 年 3 月，字节跳动 Seed 与清华大学团队提出 **DAPO**（*Decoupled Clip and Dynamic sAmpling Policy Optimization*，Yu et al., 2025），精准定位四大失败成因并给出对应修复：

> 1. **非对称裁剪（Clip-Higher）。** 在对称 $\varepsilon = 0.2$ 下，高置信度 token（概率 0.9）可升至 1.08（上界几乎不触发），而概率 0.01 的罕见探索性 token 在 0.012 处即遭截断，导致熵崩塌。将上下阈值解耦为 $\varepsilon_{\text{low}} = 0.2$ 与 $\varepsilon_{\text{high}} = 0.28$，可将生成熵维持在 0.4 附近并保留探索多样性。  
> 2. **动态采样（Dynamic Sampling）。** 若同组 $G$ 个回答全部正确或全部错误，则奖励方差为零（$\hat{A}_{i,t} = 0$），梯度随之消失。DAPO 对批次执行重采样，直至每组均满足非退化条件：
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Token 级损失函数（Token-Level Loss）。** GRPO 先在单条回答内部平均（$\frac{1}{|o_i|}$）再按组平均（$\frac{1}{G}$），会稀释长推理链中单个 token 的权重并助长错误回答冗长膨胀。DAPO 对整组全部 token 均匀求平均，并关闭 KL 惩罚：
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **超长回答平滑惩罚（Overlong Reward Shaping）。** 在上限 $L_{\max}$ 处硬截断并赋予 $-1$ 奖励会引入梯度噪声。因此引入线性缓冲区间 $L_{\text{cache}}$（实验中 $L_{\max} = 20\,480$，$L_{\text{cache}} = 4\,096$）：
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

依次开启上述机制后，Qwen2.5-32B 在 AIME 2024 上的得分由 30 攀升至 50 分（步数仅一半即超越 DeepSeek-R1-Zero-Qwen-32B 的 47 分）；不过分析者也指出，原消融实验仅在单一基准与单一基座模型上完成且未报告跨随机种子方差。尽管如此，到 2026 年 `loss_type="dapo"` 已成为 Hugging Face TRL 库中 `GRPOTrainer` 的默认模式。

### **《LoRA Without Regret》（Schulman & Thinking Machines Lab，2025 年 9 月）**

2024 年论文《LoRA Learns Less and Forgets Less》（Biderman et al.）曾记录 LoRA 在数学和代码领域落后于全量微调（FFT 在其中产生高出 10–100 倍秩的扰动）。然而 2025 年 9 月，John Schulman 与 Thinking Machines Lab 发表的 **《LoRA Without Regret》** 为后训练时代改写了这一共识。研究发现，在 GRPO 算法驱动下的数学任务（MATH、GSM8K）中，即便 **秩 $r = 1$ 的 LoRA** 也能与全量微调打平。在独立复现（Orchestra Research 博客，2025 年末至 2026 年 1 月）中，rank-1 LoRA 在第 50 步即达到 56% 准确率（稳定在约 52%）且格式遵循率达 100%，而高学习率下的全量微调跌至 0%，低学习率下亦从峰值 43.8% 退化至 33.3%。关键实践配方是将适配范围从仅注意力层扩大到**全部线性层**（`target_modules="all-linear"`，含 MLP）并提高学习率。据 NVIDIA NeMo 生态工程案例显示，2025 年 12 月 Mind Lab 团队已在 64 张 H800 GPU 上将带 LoRA 的 GRPO 成功扩展至 1 万亿参数模型。

### **高秩适配器、系统协同设计与提示词演化（GEPA）**

2025 年还成型了另外三条技术脉络。第一是突破低秩上限而不令参数膨胀的方法：**HiRA**（Huang et al., ICLR 2025）利用逐元素 Hadamard 积生成高秩更新，在 LLaMA2-7B 上取得 81.42%，超越 DoRA（79.69%）与 LoRA（77.61%）；**RoRA**（2025）将梯度的稳定性扩展至 $r = 128$，将 LLaMA3-8B 推升至 87.3%，并在剪枝后的 Sheared-LLaMA-1.3B 上领先 LoRA +5.7 个百分点；**ElaLoRA**（Chang et al., 2025）融合剪枝与动态扩秩；**LoRAM**（NeurIPS 2025 Spotlight）以确定性离散正弦变换（DST）基替代 PiSSA 中昂贵的 SVD。  
第二是系统与算法优化：**LoRAFusion**（2025 年 9 月）面向 LoRA 优化了流水线并行与算子融合；**QRPO**（NeurIPS 2025）将绝对奖励训练转化为带解析配分函数 $Z_q(x) = \beta(\exp(1/\beta) - 1)$ 的离线回归；**LoRA on the Go (LoGo)**（2025 年 11 月）则依据激活范数与熵实现免训练路由器的在线动态 $\text{top-}k$ 适配器选择。第三是非参数适应突破：**GEPA** 算法（*Genetic-Pareto Reflective Prompt Evolution*，Agrawal et al., 2025 / ICLR 2026）将针对错误轨迹的语言反思与候选池帕累托筛选结合，在多跳任务（HotpotQA、HoVer、PUPA）上以最高少 35 倍的采样次数（rollouts）超越 GRPO 达 6–19 个百分点（最高 20%）。

## **2026–2027：原生 FP4（NVFP4/MXFP4）、KV 缓存协同设计、经济学筛选与本地微调**

至 2026 年末迈向 2027 年之际，微调已演进为一套软硬件垂直栈，将数值格式、注意力算子、KV 缓存管理与提示词编译协同设计。

### **原生 4-bit 格式：NVFP4 对比 MXFP4 与部署对齐的 QAT/QAD**

2025–2027 年的核心硬件跃迁，是用 **原生 W4A4 计算**取代 QLoRA 的软件反量化（NF4 → BF16），代表平台包括 NVIDIA Blackwell（B200/B300）、NVIDIA Rubin（厂商规格显示 NVFP4 下训练最高 35 PFLOPS、推理 50 PFLOPS，288 GB HBM4 宣称带宽最高 22 TB/s、业界估算首批约 ~20 TB/s；2026 年下半年起向超大规模云商交付，2027 年大规模云端租赁）以及 AMD Instinct MI355X / MI455X（432 GB HBM4）。  
两大工业格式均以 4-bit E2M1（1 位符号、2 位指数、1 位尾数——精确对应 16 个级别 $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$）编码单个元素，区别在于分块缩放粒度：

> * **NVFP4（NVIDIA）：** 双层缩放方案——每 16 个权重配一个 8-bit E4M3 缩放因子外加全局 FP32 缩放因子：$Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$，等效位宽为 4 + 8/16 = 4.50 bit/权重。据厂商基准（B300 上运行 NVIDIA Transformer Engine，5B 模型尺寸），NVFP4 相对 BF16 将完整训练步加速 2.03 倍（纯 GEMM 乘法加速 3.55 倍）。  
> * **MXFP4（Open Compute Project / AMD / OpenAI）：** 每 32 个权重配一个单层 2 的幂 E8M0 缩放因子（$\hat{W}_i = 2^{p_b} \cdot C_i$）——4 + 8/32 = 4.25 bit/权重。OpenAI 开源 MoE 模型 gpt-oss-120b（总参数 117B、激活 5.1B）的专家权重正是采用 MXFP4 量化以装入 80 GB 显存。在 AMD 提交至 MLPerf Training v6.1 的方案（MI355X，ALTO 配方与 FlyDSL 内核）中，冻结基座在加载时一次性量化为 MXFP4，而 LoRA 分支直接在 **GEMM 内核尾声（epilogue）** 中执行，省去中间结果写回 HBM，将 Llama 3.1 8B 训练提速 1.19 倍（由 86.84 分钟缩至 72.94 分钟）。

为消除 4-bit 权重与激活部署时的精度下滑，2026 年发展出 **Deployment-Aligned QAT/QAD/QARL** 类别（**QATFactory** 框架，2026）。通过仿真目标 NVFP4/MXFP4/`Q4_K` 算术，即使在缺乏硬件 FP4 核心的 H100 上也可开展量化感知蒸馏（QAD）与强化学习（QARL），并直接导出至 vLLM、SGLang 与 llama.cpp。在 Qwen3.5-9B 上，QAD 将平均准确率在 NVFP4 下从 65.4%（最优 PTQ）提升至 68.9%，在 MXFP4 下从 56.4% 提升至 66.0%；NVFP4 QARL 相比“BF16 RL + 事后 PTQ”带来 +2.7 个百分点精度与 1.23× 加速（不过作者指出，rank-16 LoRA 虽能将显存压缩 2.9 倍，仍未能完全弥合与全参 QAD 的差距）。在降低量化误差方面，**FlipQuant**（2026）弥补了 NVFP4 与 BF16 之间 42.5% 的困惑度差距，而 FourOverSix 仅弥补 13.3%。

### **高表达力 PEFT 新浪潮与 2026 年学术争论**

2026 年的研究积极重新审视低秩约束本身。**WaveFT** 与 **SHiRA**（ICLR 2026）在更新矩阵的小波域中训练 $p$ 个随机稀疏坐标（$\Delta W = \mathcal{W}^{-1}(C)$），依据已证渐近引理：当 $c_n \to \infty$ 时，带有 $p = n(\ln n + c_n)$ 个非零元素的随机稀疏 $n \times n$ 矩阵以趋近于 1 的概率具有**满秩**，且相加合并后推理零延迟。**LR-LoRA**（2026）在移位 sinc 函数基上直接对乘积 $BA$ 施加可训练非线性 $\phi(BA)$（单步仅增 0.5–1.0% 开销，合并后推理 0% 开销），在 LLaMA3-8B (170k) 上取得 88.22%，超越 ElaLoRA（87.05%）、AdaLoRA（85.88%）与 LoRA（85.24%）。*Findings of EMNLP 2026* 综述（Ploner & Akbik）将可变秩方法统一归为四类（增长、剪枝、重分配、预分配），而 **GDPO**（2026 年 1 月）则针对多目标 RL 的稳定性引入了异构奖励的独立归一化。  
对这一复杂度竞赛形成重要制衡的是 2026 年 5 月的批判性论文 **《Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning》**。作者指出 LoRA 对学习率极端敏感，只要审慎调优超参数，基础 LoRA 即可复现乃至超越绝大多数新变体；IJSRT（2026）综述亦指出了基准测试标准化滞后于论文产出的问题。面向 2027 年的实践结论克制而明确：调优得当的 `all-linear` LoRA/DoRA 仍是首选基线，仅当验证集明确触及平台期时才启用特化变体。

### **超长上下文、KV 缓存协同设计与经济学筛选（2026–2027）**

在 100K–1M token 上下文场景下，激活显存与 KV 缓存成为首要制约。据业界技术报道，Unsloth 2026 年 3 月版本借助 FP8 RL 已能在单张 H100（80 GB）上以 110K 上下文运行 Qwen3-8B GRPO，并在单张 B200（192 GB）上将 gpt-oss QLoRA 扩展至 380K token。在 PEFT 与 KV 缓存压缩（KVzip、ChunkKV、DynSplit-KV）的交汇处涌现出一批混合架构：**PatchKV**（2026）在 prefill 阶段对 MLP 权重施加解析上下文补丁以补偿激进 KV 压缩的精度损失（在 SCBench 上验证至 170K token）；**Multi-LoRA Shared-A KV Caching**（2026）借助共享压缩矩阵 $A$ 让携带不同适配器的多智能体系统共享同一份 KV 缓存；SGLang（2026 Q1 路线图）与 FastLibra 等引擎则将 LoRA 适配器热切换（含 MoE 层）与 KV 缓存块管理统一起来。  
与此同时，PEFT 应用场景经历了严酷的经济学筛选。业界放弃了通过 LoRA 向权重注入新事实的做法，转而采用 RAG 与智能体工具（在一项 48 条反事实修正实验中，即时重建索引的 RAG 取得 95.8% 准确率，工具型智能体取得 91.7%）。然而 2026 年的两组独立数据清晰划定了提示词演化与权重微调之间的边界：

> * **面向小模型窄任务（Qwen3 0.6B–4B）：** 一项涵盖 17 个任务的受控基准（OpenReview, 2026）显示，上下文学习（ICL）在 25–50 个样本处即告饱和，而在超过约 50 条标注样本后，合并后的 LoRA 在精度和总拥有成本（$C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$）上同时超越 ICL 与 GEPA（无思维链），在文本编辑与个人敏感信息（PII）脱敏任务上增益高达 +66.6 个百分点。同样，Highlighter.ai（2025）在封闭分类器上的行业研究显示，微调后的 Qwen2.5-7B 达到 88% 准确率，而提示工程驱动的前沿大模型仅为 31%。  
> * **面向多步智能体任务与中等流量：** 行业测算（LLM-Stats, 2026）表明，得益于云厂商的前缀缓存（prefix caching），自建微调的盈亏平衡点已从日均 10,000 次请求上移至 50,000–100,000 次请求。因此，2026–2027 年的行业标准定型为 **BetterTogether** 混合级联：声明式 DSPy 签名 → GEPA/MIPROv2 提示词演化（或线性反思 NPO）→ 前缀缓存 → 蒸馏/SFT 至紧凑模型（3B–14B）→ RLVR（GRPO/DAPO）→ 基于新权重再次优化提示词（可再获 +2–5 个百分点，而离散-连续联合优化 **MetaTuner 2026** 相比分阶段 BetterTogether 还可领先 10–17%）。NVIDIA NeMo 案例集印证了该模式的经济效益：CodeRabbit（2026 年 8 月）用 rank-8 LoRA SFT + GRPO 在 3 小时内以不足 \$100 训练出代码审查路由器（一致性由 75.8% 升至 80.7%，推理成本减半）；Atlassian（2026 年 11 月）在单张 H200 上耗时 5 小时微调 Nemotron 3 Nano 4B（SFT+DPO），将内容审核 F1 从 0.66 提升至 0.81，延迟从 740 ms 降至 350 ms。

### **端侧本地微调与联邦学习（On-Device / Federated PEFT）**

2026 年消费级独立显卡零售价暴涨（据 2026 年 10 月硬件评测，建议零售价 \$1,999 的 RTX 5090 在美国市场起售价高达 \$4,300），加速了本地微调向**统一内存**系统的迁徙：搭载 M5 Ultra 的 Apple Mac Studio（高达 512 GB 内存、1.2 TB/s 带宽）、NVIDIA DGX Spark 以及基于 Ryzen AI Max+ 395 的迷你主机（128 GB，带宽分别为 273 与 256 GB/s）。**Apple MLX** 引擎（`mlx_lm.lora`）原生支持 LoRA、DoRA 以及基于 4-bit 检查点的自动 QLoRA，使得个人适配器可完全在本地训练而不向外部云端发送数据。在分布式与医疗场景中，**Per-FedLoRA**（跨任务异构下的层级表征解耦）与 **FedMed-LoRA**（面向隐私医疗适应的双 LoRA 分支）等联邦 PEFT 协议补充了这一演进路线。

## **附录 A：基准测试汇总表**

下文汇总了来自一手科学论文与复现对比（2021–2026）的经验证经验指标。破折号（“—”）表示原表格协议中未包含该指标。

### **表 A1. 自然语言理解（GLUE）：DeBERTaV3-base 与 RoBERTa-base**

*来源：DeBERTaV3-base 上 AdaLoRA / IncreLoRA / PRILoRA / PiSSA 协议（3–5 次运行均值）；RoBERTa-base 上 GaLore 与 LoRA 对比。CoLA 报告 Matthews 相关系数，STS-B 报告 Pearson/Spearman 相关系数，其余任务报告准确率（%）。*

| 基座模型 | 方法 | 参数量 / 显存 | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | 均值 (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Full Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | 可比 | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Full Fine-Tuning | 747M (显存) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (显存) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (显存) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (显存) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (显存) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **表 A2. GPT-3 175B 规模、QLoRA（4-bit）与极限 2-bit 量化（LoftQ）**

*来源：GPT-3 175B；QLoRA 5-shot MMLU（LLaMA 7B–65B 在 Alpaca 与 FLAN v2 上的均值）；DeBERTaV3-base 上 2-bit NF2 LoftQ 对比 QLoRA。*

| 实验与模型 | 方法 | 可训练参数 / 位宽 | 关键指标 1 | 关键指标 2 | 关键指标 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Full Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +推理延迟 |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB（检查点 35 MB）** |
| **LLaMA 7B–65B** (MMLU 均值) | LoRA (BF16 基座) | 16-bit 基座 | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (MMLU 均值) | QLoRA (FP4 基座) | 4-bit FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (MMLU 均值) | **QLoRA (NF4 + DQ)** | **4.127 bit/权重** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: ChatGPT 的 99.3%** |
| **DeBERTaV3-base** (2-bit NF2) | Full Fine-Tuning | 16-bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-bit NF2) | QLoRA ($r = 16 / r = 32$) | 2-bit NF2 | MNLI-m: 76.5 / 79.9 | CoLA: 不收敛 (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-bit NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-bit NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **表 A3. LLaMA 家族常识推理基准测试（Commonsense Reasoning，8 个数据集）**

*来源：DoRA、RoRA 统一的 170K Commonsense Reasoning 协议，以及 SeMi-LoRA (IJCAI 2026) 在 LLaMA2-7B 上的扩展对比。*

| 模型 | 方法 | 参数量 | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | 均值 (Avg) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT**（参考基线） | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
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

### **表 A4. 2024–2026 年基准：数学（GSM8K / AIME 2024）、非线性适配器（LR-LoRA）与原生 4-bit（NVFP4 / MXFP4）**

*来源：PiSSA / QPiSSA；LR-LoRA；DAPO；QATFactory (NVFP4 / MXFP4)。*

| 类别与模型 | 对比方法 | 关键结果（准确率，%） |
| :---- | :---- | :---- |
| **数学 GSM8K（LLaMA-3-70B，4-bit）** | QLoRA vs **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%**（+4.32 个百分点，量化误差 −20%） |
| **数学 GSM8K（Gemma-7B，BF16）** | LoRA vs **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%**（+3.25 个百分点） |
| **数学 GSM8K（LLaMA-2-7B，4-bit PiSSA 对比）** | QLoRA vs LoftQ vs **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **竞赛数学 AIME 2024（Qwen2.5-32B）** | 朴素 GRPO vs **DAPO** vs R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **完整 DAPO: 50%**（DeepSeek-R1-Zero 参考：**47%**） |
| **秩学习（LLaMA3-8B，15K / 170K）** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **秩学习（Phi-3-8B，15K / 170K）** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **原生 4-bit NVFP4（Qwen3.5-9B，基准均值）** | 最优 PTQ vs **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%**（+3.5 个百分点） |
| **原生 4-bit MXFP4（Qwen3.5-9B，基准均值）** | 最优 PTQ vs **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%**（+9.6 个百分点） |

### **表 A5. 显存占用（VRAM）与计算效率**

*来源：静态显存计算（权重 + 梯度 + 混合精度 AdamW 状态）；LLaMA-7B GaLore；LongLoRA；NVIDIA B300 上 Transformer Engine 厂商基准；AMD MLPerf Training v6.1 提交数据（MI355X）。*

| 配置与规模 | 方法 | 显存 (VRAM) | 速度 / 加速比 | 备注 |
| :---- | :---- | :---- | :---- | :---- |
| **7B 模型**（静态显存，不含激活） | Full FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | 计入激活后，QLoRA 8B 占用 10–12 GB（RTX 3090/4090） |
| **70B 模型**（静态显存，不含激活） | Full FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | 可装入单张 A100/H100 80 GB 或单张 48 GB（65B） |
| **LLaMA-7B C4 预训练**（batch 256 tokens） | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | 单卡 RTX 4090 满秩训练 | 总显存节省 −63.3%，优化器状态节省 −82.5% |
| **LLaMA2-7B 长上下文**（32K–65K tokens） | Vanilla LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB（对比 FFT OOM） | 用时：5.2–52.4 h（对比 39.8–92.5 h） | 65K 时注意力 FLOPs 占比从 72.2% 降至 39.4% |
| **NVIDIA B300 (5B GEMM)**，Transformer Engine | BF16 / FP8 (delayed) / **NVFP4** | 4.50 bit/权重 (NVFP4) | **1.00× / 1.61× / 2.03×**（单步） | 纯 NVFP4 GEMM 最高达 **3.55×**（厂商数据） |
| **AMD MI355X (Llama 3.1 8B)**，MLPerf v6.1 | v6.0 基线 / **MXFP4 + FlyDSL LoRA 尾声** | 4.25 bit/权重 (MXFP4) | **86.84 → 72.94 分钟 (1.19×)** | 冻结权重一次性量化；适配器内嵌于 GEMM |

```mermaid
flowchart LR
    W1["第一波 (2018–2022)：参数压缩与 RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["第二波 (2023–2024)：显存壁垒、谱初始化与 DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["第三波 (2025–2027)：RLVR、原生 FP4 与协同设计 — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **附录 B：微调协议的 Python 参考清单**

以下给出核心算法协议的可复现实现：涵盖从 PyTorch 纯矩阵数学到 2025–2026 年主流生产技术栈（Hugging Face PEFT、TRL、DSPy 与 Apple MLX）。

### **清单 B1. PyTorch 中 LoRA、rsLoRA、PiSSA、OLoRA、DoRA 与 AdaLoRA 的数学核心**

本模块复现 2021–2024 年章节的核心公式，包括 DoRA 中的范数梯度分离（`detach()`）、PiSSA 谱初始化 / OLoRA QR 初始化以及 AdaLoRA 的正交正则化。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """LoRA、rsLoRA、PiSSA/OLoRA 初始化及 DoRA（含范数 detach）的统一实现。"""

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
            # PiSSA：主奇异分量放入 (B, A)，余项保留在 W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA：精简 QR 分解
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # 经典 LoRA 初始化（初始时刻等价于恒等变换）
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

        # DoRA：W' = m * (W0 + s*BA) / ||W0 + s*BA||_c（对分母执行 detach）
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """将适配器合并为单一矩阵以实现零推理延迟。"""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """AdaLoRA 的 SVD 参数化：Delta W = P @ diag(Lambda) @ Q，附带正交正则化。"""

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

### **清单 B2. Hugging Face PEFT 中 QDoRA / rsLoRA / LoRA+ 与 AdaLoRA 的生产协议**

当前标准实现（`all-linear` + 带双重量化的 4-bit NF4 + DoRA/rsLoRA + 非对称 LoRA+ 优化器，以及须调用 `update_and_allocate` 的 AdaLoRA 配置）。

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. QLoRA 配置（NF4 + 双重量化 + BF16 计算）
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

# 2. 全线性层上的 QDoRA + rsLoRA 配置（“LoRA Without Regret” 配方）
# 在 BF16 基座上可添加 init_lora_weights="pissa_niter_4" 以加速收敛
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

# 3. LoRA+ 优化器（eta_B = 16 * eta_A）配合分页 8-bit AdamW
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- 备选分支：带动态秩预算重分配的 AdaLoRA ---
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
# 训练循环中在 optimizer.step() 之后务必调用：
# peft_model.update_and_allocate(global_step)
```

### **清单 B3. GaLore 低秩梯度投影协议（PyTorch）**

GaLore 算法的逐层实现：通过梯度 SVD 周期性更新正交投影算子 $P_t$，并在压缩空间 $\mathbb{R}^{r \times n}$ 中更新 Adam 矩估计 $(M_t, V_t)$。

```python
import torch


class GaLoreAdamStep:
    """面向权重矩阵 W (m <= n) 的最小逐层 GaLore 优化器。"""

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
            G = G.T  # 规范化为 m <= n

        # 1. 通过梯度 SVD 周期性更新子空间
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. 将梯度投影至紧凑空间 R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. 在压缩空间执行 Adam 步（节省优化器状态显存）
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. 反投影回完整权重空间并更新 W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **清单 B4. 基于 GRPO / DAPO 与 LoRA 的 RLVR 推理能力微调（Hugging Face TRL）**

2025–2026 年主流后训练协议：基于可验证奖励的无评论家 RL，结合 `dapo` token 级损失函数、Clip-Higher 非对称裁剪以及全线性层低秩适配器。

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """推理结构 <think>...</think><answer>...</answer> 的格式验证器。"""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """最终答案的确定性验证器（RLVR）。"""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # 纯 RLVR 下即使极小秩（r=1..16）同样有效
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # 组大小 G
    max_completion_length=2048,
    loss_type="dapo",           # DAPO token 级损失函数
    epsilon=0.2,                # 裁剪下界
    epsilon_high=0.28,          # 防止熵崩塌的 Clip-Higher
    beta=0.0,                   # DAPO 风格去除参考模型 KL 约束
    bf16=True,
    use_vllm=True,              # 通过 vLLM 加速组采样生成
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

### **清单 B5. 适配器组合：DARE + TIES-Merging 协议（PyTorch + PEFT）**

三步符号冲突消解算法（Trim → Elect Sign → Disjoint Merge）配合 DARE 随机丢弃的实现，以及 `add_weighted_adapter` 的生产调用示例。

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # 保留的参数比例 k%（Trim）
    dare_drop_rate: float = 0.0,  # 当 > 0 时应用 DARE drop & rescale
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """针对增量矩阵列表 Delta W_i = B_i @ A_i 的 DARE + TIES-Merging 实现。"""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # 可选 DARE 步骤：随机丢弃比例 p 并按 1/(1-p) 重新缩放
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # 第 1 步（Trim）：按绝对值保留 top-k%，其余置零
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # 第 2 步（Elect Sign）：按累计幅值确定主导符号
    elected_sign = torch.sign(stacked.sum(dim=0))

    # 第 3 步（Disjoint Merge）：仅对符号一致的非零元素求平均
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Hugging Face PEFT 中的生产调用 ---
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

### **清单 B6. 2026–2027 混合技术栈：提示词演化（`dspy.GEPA`）与本地微调（`mlx_lm.lora`）**

最终协议体现了 2026–2027 年的双闭环标准：先以帕累托反思进行非参数指令编译，确需本地隐私适应时再在 Apple Silicon（MLX）上运行 4-bit DoRA。

```python
# 第 1 部分：通过 DSPy + GEPA 编译提示词（在决定微调权重之前）
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """严格按照模式从文档中抽取结构化实体。"""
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

# 第 2 部分：Apple Silicon（MLX）上的本地保密 QDoRA 微调
# 全程本地运行，不向云端发送任何数据（4-bit 基座 -> 自动启用 QDoRA）：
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

## **附录 C：`basalt` 微调方法支持矩阵**

本附录将本专著涵盖的微调机制与协议（2018–2027）映射到截至 2026 年 12 月 11 日的 `basalt` 状态（`main`，`v0.18.0` / 第 12–17 波）。仅当机制可通过已注册的 CLI 命令、参数标志、REST 路由、`QuantizationTarget` 目标或 MCP 工具在真实权重上调用时，才标记为“**已支持**”；未接入 CLI/训练器的内部脚手架、部分覆盖或推迟的实验性标志标记为“**部分支持**”。

第二部专著习题集中这些行的核对清单维护于 issue [#1075](https://github.com/goodmai/basalt/issues/1075)（作为第一部专著习题集 [#816](https://github.com/goodmai/basalt/issues/816) 的补充）。

### 1. 经典迁移学习、选择性方法与 PEFT 重参数化（2018–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| ULMFiT（判别式学习率、STLR、逐层解冻） | 2018 | 尚未支持 | `basalt` 训练器训练 PEFT 适配器或稀疏词表行，而非采用逐层调度训练完整模型。 |
| 加性适配器（AdapterH / AdapterP、MAM、UniPELT） | 2019, 2022 | 尚未支持 | 未实现串行与并行瓶颈适配器（转而采用推理零延迟适配器）。 |
| 选择性与稀疏适配（Diff Pruning、BitFit、FishMask、SHiRA、WaveFT） | 2020–2026 | 部分支持 | 已实现单个 embedding 与 `lm_head` 行的稀疏微调（[`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift)、[`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift)，[#981](https://github.com/goodmai/basalt/issues/981)、[#984](https://github.com/goodmai/basalt/pull/984)）；缺失 Diff Pruning / FishMask 掩码与 WaveFT 小波。 |
| Prefix-Tuning、Prompt Tuning、P-Tuning 与 (IA)³ | 2021–2022 | 尚未支持 | 未实现可训练连续前缀与激活缩放向量 $l_k, l_v, l_{\text{ff}}$。 |
| LoRA 与 rsLoRA（+ *《LoRA Without Regret》* 配方） | 2021, 2023, 2025; B1, B2 | 已支持 | `--adapter`（[#179](https://github.com/goodmai/basalt/issues/179)）、`--lora-alpha` 与 `--rslora`（[`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift)、[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)，[#1132](https://github.com/goodmai/basalt/issues/1132)）、`basalt models train --dataset`（[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)）、`basalt models distill`（[`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)）、`basalt compose train`（[`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)）、MCP `train_experts` / `adapter_apply`、支持 `use_rslora` 的 PEFT 导入（[`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)）及转换期合并（[`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)）。 |
| DoRA（幅度与方向分解） | 2024; B1, B2, B6 | 已支持 | 训练、服务与转换/合并全路径对齐（`--adapter-method dora`、带 `1e-8` 下界的 FP32 `DoRALinear` / `QDoRALinear`、零反量化代数范数、NVFP4 `globalScale` 保留及 [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift) 中的 `restorable(_:)`，[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)、[`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)、[`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift)、[`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift)，[#1075](https://github.com/goodmai/basalt/issues/1075)、[#1132](https://github.com/goodmai/basalt/issues/1132)）。 |
| AdaLoRA（SVD 三元组与动态秩预算） | 2023; B1, B2 | 已支持 | 完整 AdaLoRA 训练调度（Zhang 等人的平滑重要性与不确定度 $\bar{I}^{(t)} \cdot U^{(t)}$、活跃秩缩放 $s \cdot r_{\text{init}} / r_{\text{active}}$、可配置 `orthRegWeight`、`tinit`/`tfinal`/`deltaT`）已接入全部训练器（[`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift)、[`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift)、[`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift)、[`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)），并支持 PEFT `ADALORA` 导入（`lora_E`、`ranknum`、`rank_pattern`、`alpha_pattern`，见 [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) 与 [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift)，[#617](https://github.com/goodmai/basalt/issues/617)、[#1133](https://github.com/goodmai/basalt/issues/1133)）。 |
| Compacter（PHM）与 OFT（正交适配） | 2021–2024 | 已支持 | 通过 `--adapter-method phm \| oft` 全面支持（[`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift)、[`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift)、[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)、[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)）。 |
| 谱与 QR 初始化（PiSSA、OLoRA、EVA、CorDA、LoRAM） | 2024–2025; B1 | 已支持 | 通过 `--adapter-init` 与 `--spectral-export compensated \| svd-compressed \| residual-base` 为 LoRA/DoRA 提供随机 SVD（`pissa`、`--svd-niter`）、正交 QR（`olora`）、激活 SVD 与秩重分配（`eva`、`--eva-samples`、`--eva-redistribute-ranks`）、上下文导向 CorDA（`corda-ipm`、`corda-kpm`，对 $d_{\text{in}} > 4096$ 采用低秩 Woodbury 与 `--corda-protected-prompts`）以及 DST-II（`loram`、`--loram-energy-select`）（[`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)、[`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift)、[`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift)、[`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift)、[`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift)、[`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift)，[#1133](https://github.com/goodmai/basalt/issues/1133)）；serve 与 `basalt models convert` 支持 `--assume-residual-base` 和 `quant_aligned_init`。 |
| 替代低秩与非线性基底（VeRA、FourierFT、HiRA、RoRA、LR-LoRA、RED） | 2023–2026 | 尚未支持 | 未实现冻结随机基底（VeRA）、2D-DFT（FourierFT）、Hadamard 积（HiRA）及非线性 LR-LoRA。 |
| LoRA+（非对称步长 $\eta_B = \lambda \eta_A$） | 2024; B2 | 已支持 | 已完整接入 CLI/MCP/Compose v2（`--lora-plus-ratio`、`loraPlusRatio`、`lora_plus_ratio`，[`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift)、[`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)），支持 AdamW、Muon、MuonClip 与 SOAP 的完整检查点保存/恢复（[`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift)）与 [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) 保护（[#1132](https://github.com/goodmai/basalt/issues/1132)）。 |
| GaLore 与 Q-GaLore（低秩梯度投影） | 2024; B3 | 尚未支持 | 未实现清单 B3 风格的 SVD 梯度投影 $P_t^\top G_t$ 与压缩 Adam 动量。 |
| 矩阵适配器优化器：Muon、MuonClip 与 SOAP | 2024–2025 | 已支持 | `--optimizer muon \| muonclip \| soap`（[`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift)、[`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift)、[`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift)、[`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift)，[#846](https://github.com/goodmai/basalt/pull/846)、[#853](https://github.com/goodmai/basalt/pull/853)、[#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)）。 |

### 2. 量化感知微调、原生 FP4 与质量审计（2023–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| QLoRA / NF4（量化基座上的适配器与 4-bit NormalFloat） | 2023; B2 | 已支持 | 支持在 4-bit、`mxfp4` 与 `nvfp4` 基座上训练和推理适配器（[#675](https://github.com/goodmai/basalt/issues/675)、[#746](https://github.com/goodmai/basalt/issues/746)），原生 `nf4:32\|64\|128` 内核（[`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift)、[`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift)，[#357](https://github.com/goodmai/basalt/issues/357)、[#874](https://github.com/goodmai/basalt/pull/874)），`--quantized-base-bits`（`QuantizedLRPolicy`）；适配器合并经由稠密解码完成（[`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)）。 |
| LoftQ、QA-LoRA、QPiSSA、IR-QLoRA | 2023–2024 | 已支持 | 通过 `--quant-recipe loftq \| qpissa \| ir-qlora` 与 `--adapter-init loftq \| qpissa \| ir-qlora` 提供流式残差初始化（[`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift)、[`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift)、[`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift)、[`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)），分组零反量化 QA-LoRA 合并（`--adapter-method qalora`，[`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift)、[`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)），IR-QLoRA 的 IRC（[`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)），以及 [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) 中的 `--initial-adapter` 与 `quant_aligned_init` 残差适配器加载（[#1131](https://github.com/goodmai/basalt/issues/1131)）。 |
| PV-Tuning（量化后码字与缩放因子优化） | 2024 | 已支持 | [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift)、[`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) 与 [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) 中的 `--pv-tune`、`--pv-preset fast\|balanced\|thorough`、`--pv-teacher`（[#410](https://github.com/goodmai/basalt/issues/410)）。 |
| MACaQ（分块 Hadamard 变换 + 翻转精炼） | 2025–2026 | 已支持 | 目标 `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`、`--experimental-macaq` 与 `--experimental-macaq-refine`（[`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift)、[`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift)、[`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift)，[#535](https://github.com/goodmai/basalt/issues/535)）。 |
| QAT / QAD / QARL（STE 伪量化与部署对齐训练） | 2024–2026 | 部分支持 | STE 仿真器 [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift)（`fakeQuantize`、`qatStep`，[#616](https://github.com/goodmai/basalt/issues/616)）及预训练 QAT 检查点（如 Gemma 4 QAT）推理可用，但转换期 `--qat-refine` 目前被拒绝（[`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift) 中的 `unwiredOptions`，[#616](https://github.com/goodmai/basalt/issues/616)）。 |
| 原生 4-bit：NVFP4 与 MXFP4 | 2025–2026 | 已支持 | 在 [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)、[`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift)、[`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift)、REST `/v1/models/convert*`、[`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift) 中完整集成 `nvfp4` 与 `mxfp4`，支持 NVIDIA ModelOpt NVFP4 无损导入（[`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift)，[#677](https://github.com/goodmai/basalt/issues/677)）与 `nvfp4`/`mxfp4` 上的 LoRA（[#675](https://github.com/goodmai/basalt/issues/675)）。Blackwell/MI355X 上的硬件 W4A4 训练超出 Apple Silicon 范围。 |
| e-means（面向码本与嵌入的 EMA 小批量 k-means） | 2026 | 部分支持 | 核心算法已实现于 `basalt emeans`（[`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift)、[`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift)，[#836](https://github.com/goodmai/basalt/issues/836)）及 [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift)（[#1045](https://github.com/goodmai/basalt/pull/1045)）；与 MACaQ（[#929](https://github.com/goodmai/basalt/issues/929)）、LeJEPA（[#930](https://github.com/goodmai/basalt/issues/930)）和聚类头（[#937](https://github.com/goodmai/basalt/issues/937)）的集成正在推进中。 |
| 质量评估套件（相对 BF16 参考的 KL 散度、top-1 与 PPL） | 2026 | 已支持 | `basalt models quality <pack> --reference <file>`（[`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift)、[`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift)，[#958](https://github.com/goodmai/basalt/issues/958)、[#969](https://github.com/goodmai/basalt/pull/969)）。 |

### 3. 偏好对齐、蒸馏与强化学习后训练（2022–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 基于 PPO 的 RLHF（奖励模型 + PPO-ptx 评论家） | 2022 | 已支持 | 紧凑共享主干训练器（`RewardHeadTrainer`、`PPOTrainer`，[`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)）：冻结末层隐藏提取器、Bradley–Terry `reward_head`、裁剪代理目标 + 带 GAE 的 `value_head` 评论家、Schulman KL 钳位 `[-20, 20]` 及 `ppo-ptx` NLL 锚定（`--ppo`、`--ppo-reward-pairs`、`--ppo-reward-head`、`--ppo-ptx-dataset`，[#1135](https://github.com/goodmai/basalt/issues/1135)）。 |
| DPO 与 ADPO | 2023 | 已支持 | 通过 `basalt models train --dpo-pairs` 提供离线 DPO（[`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift)、[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)、[`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift)，[#822](https://github.com/goodmai/basalt/issues/822)、[#840](https://github.com/goodmai/basalt/pull/840)），带熵坍缩保护（`--max-sharpening-tax`、`--min-entropy`），以及经由 MCP `train_experts` 的分段 ADPO + EMA（[`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)）。 |
| GRPO / DAPO 与 RLVR | 2024–2025; B4 | 已支持 | `basalt models train --grpo` / `--dapo`（[`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift)、[`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift)、[`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift)、[`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift)、[`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift)、[`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift)，[#822](https://github.com/goodmai/basalt/issues/822)、[#1091](https://github.com/goodmai/basalt/pull/1091)、[#1134](https://github.com/goodmai/basalt/issues/1134)）实现 Clip-Higher、`DynamicPromptPool`、词元级 `loss_type="dapo"`、超长塑形与确定性验证器（`arithmetic`、`math`、`chess`、`draughts100`、`rubik`、离线 `@sha256:` `code`）。 |
| ORPO、SimPO、KTO、RLOO 与 GDPO | 2024–2026 | 已支持 | [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) 中的无参考损失（`ORPO`、`SimPO`）与非配对 `KTO`（[#1092](https://github.com/goodmai/basalt/pull/1092)、`--kto-z0-ema-decay`、`--entropy-check-every`、两阶段 SFT→SimPO `beta=2.0`，[#1135](https://github.com/goodmai/basalt/issues/1135)）；[`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) 中的 `RLOO` 与多通道 `GDPO` 归一化优势（`--grpo-advantage rloo\|gdpo`，[#1134](https://github.com/goodmai/basalt/issues/1134)）。 |
| 知识与推理蒸馏（Sequence KD 与 On-Policy Reverse KL） | 2025 | 已支持 | `basalt models distill` 配合 `--include-reasoning`、`--filter verify` 及经由 `/v1/score` 的 `--on-policy`（[`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)、[`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)，[#393](https://github.com/goodmai/basalt/issues/393)、[#394](https://github.com/goodmai/basalt/issues/394)）。 |

### 4. 组合、权重手术、KV 协同设计与提示词演化（2023–2027）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| DARE + TIES-Merging、LoRA Soups（CAT）与 MoE-LoRA | 2023–2025; B5 | 已支持 | `basalt models compose`（`block-stack`、`task-arithmetic`、`ties`、`dare-linear`、`dare-ties`、`cat`、带 `--moe-shared-a`/`--moe-dataset` 的 `moe`）、`--adapter-method moe-lora` 训练/服务与 `--moe-fuse-mean` 转换、REST `POST /v1/models/compose`、MCP `adapter_compose` 与 `train_experts`；[`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift)、[`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift)、[`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift)、[`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift)、[`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift)、[`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift)（[#1136](https://github.com/goodmai/basalt/issues/1136)）。 |
| Self-Rewriting（无梯度权重自编辑） | 2026 | 已支持 | 实验性 v1/v2 引擎（`basalt selfedit --experimental-self-rewrite`、MCP `selfedit_start`/`selfedit_status`，[`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift)、[`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift)、[`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift)，`--accept-edit`；[#676](https://github.com/goodmai/basalt/issues/676)、[#770](https://github.com/goodmai/basalt/issues/770)）；Protocol 2、Session-8 操作数、上下文压缩与 WSC/DKE 桥接跟踪于 [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074)。 |
| Audit / Heal Vocab（修复未训练词元行） | 2026 | 已支持 | `basalt models audit-vocab`（[`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)）、`basalt models heal-vocab`（[`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)）及 [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift)（[#981](https://github.com/goodmai/basalt/issues/981)、[#984](https://github.com/goodmai/basalt/pull/984)）。 |
| BasaltWSC & BasaltDKE（权重空间编译器 `.bwst` 与 `.bwse` 编辑） | 2026 | 尚未支持 | 架构史诗 [#1029](https://github.com/goodmai/basalt/issues/1029)（[#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)）与集成 [#1074](https://github.com/goodmai/basalt/issues/1074)；`Sources/` 中尚无代码。 |
| KV 缓存协同设计：LongLoRA（$\text{S}^2\text{-Attn}$）、PatchKV、Multi-LoRA Shared-A KV | 2023–2026 | 尚未支持 | 已支持 [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)、[`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) 及隔离的适配器命名空间（[`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)），尚无 PatchKV 解析权重修补或跨多 LoRA 的共享 KV。 |
| 提示词演化与 BetterTogether 级联（DSPy + GEPA、`Harness²`、`evolve`） | 2025–2027; B6 | 部分支持 | 未内置原生 `dspy.GEPA` 帕累托优化器；已实现本地优化器 [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift)（`Sources/BasaltHarness/`，[#90](https://github.com/goodmai/basalt/issues/90)）以及面向外部 `sb-ai-lab/evolution` 循环的引擎钩子（[#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)，PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)）。 |
| 本地与联邦微调（Apple MLX、DiLoCo / ZeRO-2 / Per-FedLoRA） | 2024–2027; B6 | 部分支持 | `basalt` 与 `mlx_lm.lora` 全面支持在 Apple Silicon MLX 量化基座上本地训练适配器；模块 [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) 与 [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift)（[#564](https://github.com/goodmai/basalt/issues/564)）尚未接入 CLI/服务器，且 Per-FedLoRA 与 FedMed-LoRA 尚未实现。 |

### 5. 第 12–17 波与 `v0.18.0` 量化帕累托、MACaQ、Upcycling、产物溯源与真实权重对齐（2026–2027）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| Apple Silicon 量化帕累托与离群值校准（Quantization Pareto，第 12–17 波） | 2026; #1214 | 已支持 | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift)（`QuantizationParetoAnalyzer`，基于 `vm_stat` 的 Zero-Swap Watchdog）、[`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift)（`QuantizationPolicyEngine`）、[`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift)、[apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) 与 [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift)（[#1214](https://github.com/goodmai/basalt/issues/1214)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| `.bslt` RFC-001 容器与 Lockfile 溯源（`BSL-301`..`BSL-303`） | 2026; RFC-001 | 已支持 | 16 KiB 对齐 `.bslt` 产物打包与零拷贝 `mmap`（`--container bslt`，[`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift)、[`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift)、[`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift)、[RFC-001](../rfc/RFC-001.md)）及 `basalt lock` / `basalt explain`（[`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift)、[`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)，[#1225](https://github.com/goodmai/basalt/issues/1225)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| 第 12–17 波模型与量化对齐（`Qwen4` MACaQ/MTP/PLE、`Gemma 4`、`Inkling 2`、`GigaChat4`、`Granite Docling V2`、`Unlimited-SVG`） | 2026 | 已支持 | `Qwen4` MACaQ 与融合 Metal 原语（[`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift)、[`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift)，`#1205`、`#1232`）、`Gemma 4`（`CellGemmaQuantizationGuard`、`MedGemma2RuntimeAdapter`、PV-MACaQ 3.2 bpw）、`Inkling 2` P1–P3（`#650`）、`GigaChat4`（`#894`）、`GraniteDocling` V2（`granite_docling_v2`）及 `DeepSeek-VL2` + `Unlimited-SVG`（`SVGStreamSanityHarness`，`#1235`、`#1239`）。 |
| 自适应运行时与动态拓扑规划（`BSL-101..402`） | 2026–2027 | 已支持 | `BSL-101`（`TensorTopologyScanner`、`ArchitectureIntrospector`、`BSL-401` 异构 IR）、`BSL-103`（`UMACapacityPlanner`、`MemoryGovernor`）、`BSL-201`（`DynamicGraphAssembler`、`LazyWeightStore`）与 `BSL-202`（`AdaptiveKVScheduler`），在量化/适配场景下强制执行 UMA 预算（[#1217](https://github.com/goodmai/basalt/issues/1217)、[#1235](https://github.com/goodmai/basalt/pull/1235)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| `MACaQ` 融合 Metal 翻转内核与 3D MoE / W4A4–W4A8 真实权重量化（`v0.18.0`） | 2026 | 已支持 | 融合 Metal 翻转内核、尺度不变接收、E2M1 平局处理、3D MoE MACaQ GGUF 逆变换、`screenMXFP4` 标志、DiT BF16 `preScale` 对齐及 W4A4/W4A8 回退（[`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift)、[`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift)，[#1281](https://github.com/goodmai/basalt/pull/1281)、[#1282](https://github.com/goodmai/basalt/pull/1282)）。 |
| `PHOTON` Qwen3 QK-Norm Upcycling 与 `TS Solver v3 95%` 可验证掌握率（`v0.18.0`） | 2026 | 已支持 | 从 Qwen3 到 `PHOTON` 的可选 QK-Norm upcycling、`L=1` `recGen` 修复、稀疏缓存往返、U-Net 层序与桥接初始化（[`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift)、[`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift)，[#1273](https://github.com/goodmai/basalt/pull/1273)、[#1280](https://github.com/goodmai/basalt/pull/1280)），加上 **TS Solver v3 95%**（7 分桶 95.00% 掌握率 `ckpt-95`，[`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift)，[#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。 |
| `v0.18.0` 真实权重多模态闭环与 `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | 已支持 | `Ideogram-4.6-dev`、`LTX-2.5`（48L DiT + 3D VAE）、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain` 与 `Theta-3B` 的真实权重闭环，以及 `Qwen4-35B-A3B` PromptCache 复用与 `Model X-Ray (Glass-Box)`（`xray` / `glassbox`）`ForwardProbe`（[`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift)、[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)，[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1258](https://github.com/goodmai/basalt/issues/1258)、[#1260](https://github.com/goodmai/basalt/issues/1260)、[#1284](https://github.com/goodmai/basalt/issues/1284)、[#1287](https://github.com/goodmai/basalt/pull/1287)、[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |

**总计（更新至第 12–17 波与 `v0.18.0`，2026-12-11）：40 行 — 已支持 28，部分支持 5，尚未支持 7。**

## **参考文献**

参考书目索引收录了本专著正文所依据的 **141 篇一手文献**（2018–2027 年间的科学论文、系统综述、技术报告与开源仓库）：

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
