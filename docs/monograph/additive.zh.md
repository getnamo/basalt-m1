# **分析综述：基于特征交互与加性模型的机器学习可解释性（2006–2027）**

**作者：** Aleksei Boklag · **许可：** 正文 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans) · 发布于 [basalt](https://github.com/goodmai/basalt)，2026 年 12 月 7 日 · 第三部分（与[专著 1](evo.zh.md)及[专著 2](finetune.zh.md)同系列）· 习题集：issue [#1175](https://github.com/goodmai/basalt/issues/1175) · 由俄文原版借助 AI 翻译，以[俄文版](additive.ru.md)为准。 · 语言：[Русский](additive.ru.md) · [English](additive.en.md) · [Français](additive.fr.md) · [Español](additive.es.md) · **中文** · [العربية](additive.ar.md) · [日本語](additive.ja.md) · [Bahasa Indonesia](additive.id.md) · [Kiswahili](additive.sw.md)

2006 至 2027 年间，可解释机器学习走过了一条从零散启发式方法迈向统一数学理论的道路，将此前各自独立发展的两大传统融为一体：一条是源自合作博弈论与灵敏度分析的*事后可解释性*（*post-hoc* XAI），另一条是溯源于非参数统计与广义加性模型（GAM）的*内在可解释建模*（*glass-box* IML）。2006–2015 年间，这两大方向平行演进——分别依托稀疏样条、成对交互提升树以及早期非可加性检测算法；2017–2022 年间，围绕 SHAP 框架与神经加性模型（NAM）迎来爆发式增长；到 2023–2026 年间，它们最终在广义函数方差分析（fANOVA）的框架下收敛为严格的对偶关系（$\text{SHAP} \leftrightarrow \text{GAM}$）。  
近年来（2025–2026 年）最重要的分析转向，在于摒弃了将事后解释乃至加性模型本身视为“无条件透明”的朴素观念。现代理论为这两类方法划定了刚性边界：富有信息量的局部事后解释在数学上仅存在于结构足够简单的函数类中；特征间的非线性相关性（*共曲性，concurvity*）与*抑制变量*（*suppressors*）会扭曲 GAM 形状曲线的语义；而即便仅仅引入常数阶的特征交互，也会使寻找基数最小的可证明充分解释瞬间跃升为 $\Sigma_2^P$-难问题。为突破上述局限，2025–2026 年间涌现出新一轮解决方案——涵盖面向 GAM 的表格基础模型（GAMformer）、条件加性架构（CALM）、代理与谱交互估计器（ProxySHAP、OddSHAP、TN-SHAP），以及它们向生成式人工智能的迁移。  
截至 2026 年 12 月，本综述全面覆盖了 2006–2026 年间经过同行评审的学术论文与预印本（包括 2026 年 11 月发表于 *JMLR* 的综合综述，以及 ICLR、ICML 和 NeurIPS 2026 会议论文集）；而 2027 年的前瞻图景则由处于审稿阶段的早期工作（特别是面向 ICLR 2027 的投稿）及核心开放研究计划加以呈现。

## **1. 可解释性版图与加性支柱的地位**

在当代科学术语体系中，“可解释性”（interpretability）既指代整个伞形学科领域，也特指与黑盒模型*事后解释*（*explainability* / *post-hoc* XAI）相对的*内在透明*（*glass-box*）模型类别。这一区分具有根本性的实践意义：正如 C. Rudin（2019）在其纲领性批判中所强调的，近似的事后解释不可避免地会与原始模型发生偏离——即便是 10% 的失效情况，也往往恰好出现在最需要理解算法逻辑的关键决策点上。此外，还必须依据研究问题的性质，将传统可解释性与相邻学科明确区分开来：**深度学习理论**研究模型*如何学习*（从梯度下降到泛化）；**机械可解释性**揭示训练好的神经网络*如何*通过内部电路与稀疏自编码器实现计算；**传统可解释性**回答模型*为何*依据输入特征给出特定预测；最后，**因果可解释性**则检验模型行为是否刻画了真实的数据生成过程（即 *忠于模型 true-to-the-model* 与 *忠于数据 true-to-the-data* 之争）。  
与早期的分类体系（例如 C. Molnar 在 2019–2025 年间提出的局部、全局与模型特定方法之分）不同，J. Enouen 与 Y. Liu 的综合综述（*JMLR*，2026）围绕**三大支柱**来组织经典可解释性，每一支柱的基石皆为一类典范的内在透明模型。  
每一支柱都确立了独特的模型推理范式。**加性支柱**将预测结果分解为单个特征及其交互项的贡献之和（从一维 GAM 延伸至 $k$-加性模型），而在事后分析一侧则涵盖部分依赖图（PDP、ICE、ALE）以及基于特征移除的归因方法（SHAP 与交互指数）。**逻辑支柱**通过规则列表、决策树和布尔决策电路对逐步推导过程建模，其在 XAI 中对应于充分输入子集（SIS）、必要原因及局部规则（Anchors、LIME）。**概念支柱**则立足于基于相似性的归纳与特征抽象——从 $k$ 近邻（$k$-NN）到原型网络（ProtoPNet）以及概念瓶颈模型（CBM、TCAV）。  
二十年的研究经验表明，无论是在结构化（表格）数据的预测精度方面，还是在数学工具的严谨性方面，加性支柱都达到了最高的成熟度。与此同时，试图将加性支柱与逻辑支柱进行机械杂交的尝试（例如将数百棵决策树组合成随机森林）几乎会立刻摧毁模型的透明性。

## **2. 加性可解释性与特征交互的演化（2006–2026）**

### **2.1. 从非参数交互检测到 SHAP 统一框架（2006–2020）**

机器学习中特征交互检测的现代阶段始于 2000 年代后半叶，彼时研究者突破了经典方差分析（Fisher 与 Tukey 的 ANOVA）的边界，转向非参数模型。在通过混合偏导数从浅层神经网络中提取双边交互的早期探索（Gevrey et al., 2006）之后，两项几乎同步发表的工作实现了关键转折：Friedman 与 Popescu（2008，规则集成 *RuleFit* 与交互统计量）以及 Sorokina 等（2008，*Additive Groves*）展示了如何在不受严格参数限制的情况下度量树集成模型中二阶及高阶特征交互的强度。在高维统计领域，这一脉络由分层 LASSO 中的*强遗传性*（*strong heredity*）原则（Bien et al., 2013）以及面向超高维场景的成对交互筛选算法（iFOR — Hao & Zhang, 2014；Lim & Hastie, 2015；SIRI — Kong et al., 2017）加以形式化。  
与此同时，源自合作博弈论的 Shapley 值（Shapley, 1953）逐步渗入机器学习——最初见于方差灵敏度分析（*Shapley effects*，Owen, 2014；Owen & Prieur, 2017）及早期的个体预测归因算法（Štrumbelj & Kononenko, 2009–2014；Datta et al., 2016）。Lundberg 与 Lee（2017）完成了该领域的决定性整合，提出了 **SHAP** 作为由局部准确性、缺失性与一致性公理唯一确定的统一加性解释类，并提出了 **KernelSHAP** 算法——该算法基于 Charnes 等（1988）的变分形式，即以 Shapley 核 $m^{\text{Sh}}(s) = \bigl[\binom{d}{s}\,s(d-s)\bigr]^{-1}$ 为权重的加权最小二乘回归。  
SHAP 在 2020–2021 年间的大规模普及迅速暴露出深刻的方法论分歧，Sundararajan 与 Najmi（2020，*《The Many Shapley Values》*）以及 Covert 等（2021，*《Explaining by Removing》*）对此进行了系统梳理。Shapley 值极其依赖于移除联盟 $S$ 之外的特征时如何定义特征函数 $v(S)$：采用基准值替换（$v^{\text{base}}$）、按边缘分布求平均（$v^{\text{marg}}$），抑或按条件分布求平均（$v^{\text{cond}}$）。将边缘 SHAP 称为“干预式（interventional）”的尝试（Janzing et al., 2020）遭到了尖锐批评：当特征存在相关性时，边缘平均会在*数据流形之外*（*off-manifold*）查询模型，从而诱发外推伪影（Hooker & Mentch, 2019；Frye et al., 2021）。不仅如此，广受欢迎的 **TreeSHAP** 算法（Lundberg et al., 2018）也被证实在不假设特征独立时所计算的是一种模型特定的量，一般既不等同于边缘 SHAP，也不等同于条件 SHAP（Amoukou et al., 2022；Filom et al., 2024）。  
在同一时期，Shapley 理论体系还拓展至**全局特征重要性**——通过基于方差、损失函数与评估指标的博弈论构造（LOCO — Lei et al., 2018；SAGE — Covert et al., 2020；SPVIM — Williamson & Feng, 2020）——以及**训练数据价值评估**（*Data SHAP* — Ghorbani & Zou, 2019；Jia et al., 2019），后者进一步发展为分布式 SHAP（2020）、Beta Shapley（2022）与 Data Banzhaf（2023）等半值（semivalues），直至实现在单次模型训练周期内完成 Data Shapley 估计（Wang et al., ICLR 2025）。

### **2.2. 从个体归因到高阶交互指数（2018–2025）**

到 2010 年代末，一阶归因（SHAP、LIME）无法捕捉特征协同与抑制作用这一事实已然明晰——例如文本中的否定结构或计算机视觉中的部件组合。在早期依赖特定架构的方法（NID — Tsang et al., 2018a；Contextual Decomposition — Murdoch et al., 2018）之后，研究重心转向对 Shapley 交互指数（SII，Grabisch & Roubens, 1999）的模型无关扩展。**莫比乌斯变换（Möbius transform）**（即 Harsanyi 股息）$\tilde{v}(S) = \sum_{T \subseteq S} (-1)^{|S|-|T|} v(T)$ 为其奠定了统一的数学语言；在此表述下，经典 Shapley 值将每一项协同效应在参与者之间均等分配：$\phi_i^{\text{Sh}}(v) = \sum_{S \ni i} \tilde{v}(S)/|S|$。  
2020–2023 年间，研究者提出了三种满足广义效率公理 $\sum_{|S|\le k} \phi_S = v([d]) - v(\emptyset)$ 的核心 $k$ 阶公理化交互指数。**Shapley–Taylor 交互指数（STII）**（Sundararajan et al., 2020）类比 Taylor 展开，保留所有阶数小于 $k$ 的子集的精确莫比乌斯贡献 $\tilde{v}(S)$，并将高阶余项分配至恰好为 $k$ 阶的交互项中。**忠实 Shapley 交互指数（Faith-SHAP / FSII）**（Tsai, Yeh & Ravikumar, *JMLR* 2023）则直接推广 KernelSHAP 的变分优化问题，在 Shapley 核度量下求取 $v(S)$ 的最优 $k$-加性逼近。最后，**$k$-Shapley 交互指数（k-SII）**（Bordt & von Luxburg, AISTATS 2023）在最高阶 $k$ 上与经典 SII 一致，并通过 Bernoulli 数 $B_{k-|S|}$ 对较低阶项进行递归修正，以满足效率公理。  
与此同时，模型无关的 **Archipelago**（Tsang et al., 2020b）结合了离散的包含与排除导数，而不要求效率公理的指数也同步演进——其中尤以 **Banzhaf 交互指数（BII / Faith-Banzhaf）** 为代表，该指数按 $1/2^{|S|-1}$ 对贡献加权，因而在掩码操作引发分布偏移时具备更高的灵活性与鲁棒性（Baniecki et al., NeurIPS 2025）。2024 年，开源库 **shapiq**（Muschalik et al., NeurIPS 2024 Datasets & Benchmarks）将这些方法整合为统一基准，囊括 20 种博弈论指数、11 个领域博弈任务及 2,042 个预计算配置。

### **2.3. Shapley 值与交互估计的算法革命（2024–2026）**

精确计算 Shapley 值与交互指数需要对模型进行 $2^d$ 次查询，这使得在 $d > 25$ 时便已无法实现。2024–2026 年间，该领域从朴素的蒙特卡洛抽样方案（PermSHAP、SVARM）跃迁至**结构回归、代理建模与谱分解**。  
引领这一浪潮的是 **KernelSHAP-IQ**（Fumagalli et al., ICML 2024）和 **InstaSHAP**（Enouen & Liu, ICLR 2025）：前者为 SII 构建了加权最小二乘（WLS）公式，后者则通过采用 Shapley 核掩码训练加性模型，重新诠释了 FastSHAP（Jethani et al., 2022）的摊销（amortization）机制。InstaSHAP 不仅能够在单次前向传播中算出 SHAP 值，还引入了具有实用价值的诊断检验 *GAM accuracy check*：若黑盒模型与其加性投影之间的精度差距显著，则警示一阶 SHAP 解释过度简化了模型。  
2026 年，回归路线实现了三重突破。首先，**PolySHAP**（Fumagalli, Witter & Musco, ICLR 2026）将 KernelSHAP 推广至具有任意交互前沿 $\mathcal{I}$ 的多项式回归，证明了估计量对任意 $\mathcal{I}$ 的相合性，并首次严格阐明了广为使用的*成对（对偶）采样*（*paired / antithetic sampling*）启发式策略的有效性——证明其在数学上等价于二阶 PolySHAP。然而，多项式基在维度 $d$ 增大时会遭遇计算代价的平方级膨胀。两项后续工作突破了这一壁垒：**An Odd Estimator / OddSHAP**（Fumagalli et al., ICML 2026）利用博弈函数向偶分量（$f(S)=f(S^c)$）与奇分量（$f(S)=-f(S^c)$）的分解，证明 Shapley 值*完全且仅取决于奇分量*，从而转向仅在奇子集上基于 Fourier 基进行回归（同时证明了在成对采样下奇数阶 $k$ 与 $k+1$ 阶前沿的不变性）。而 **ProxySHAP**（Thies, Baniecki, Witter, Hüllermeier, Muschalik & Fumagalli, NeurIPS 2026）则将树代理模型的样本高效性与精确计算树干预交互的多项式算法（消除了对树深的指数依赖）相结合，并借助 *Maximum Sample Reuse*（MSR）实施情境残差修正。在 54 个数据集上，ProxySHAP 在相对 MSE 上超越了 ProxySPEX 与 KernelSHAP-IQ（往往达数个数量级），并可扩展至数千个特征；同时作者也指出，MSR 修正本身在中小型博弈的 1 阶和 2 阶交互上最为有效，但在高维与更高阶场景下优势会逐渐消退。  
与回归估计器并行，还涌现出两条替代路径。**TN-SHAP**（Heidari, Li & Rabusseau, 2025–2026）采用基于张量网络的代理模型，结合多线性扩展与对角选择器，将全部 $n$ 个 Shapley 值的计算归约为 $2n^2$ 次前向传播，在误差界 $|\phi_i^g - \phi_i^f| \le 2\varepsilon$ 可控的前提下，于 UCI 任务上实现了相对 KernelSHAP-IQ 高达 25–1000× 的加速。在概念上截然不同的维度上，**元归因（The Metagame / Meta-Attributions）**（Baniecki, Biecek & Fumagalli, NeurIPS 2026）将二阶交互分析推广至*任意*一阶归因方法（包括梯度方法与注意力机制）：将归因 $\phi_i$ 本身视为其余特征的合作博弈，从而导出具有方向性且满足层次效率的分解 $\phi_i(f, x) = \varphi_{i \to i} + \sum_{j \ne i} \varphi_{j \to i}$。

## **3. 加性模型的演化：从稀疏样条到神经网络与基础模型（2006–2026）**

如果说在 20 世纪末，广义加性模型 $g(\mathbb{E}[Y \mid X]) = f_\emptyset + \sum_{j=1}^d f_j(x_j)$（Hastie & Tibshirani, 1986, 1990）与 SS-ANOVA（Gu & Wahba, 1991–2002）主要作为规避维度灾难的手段而受到重视，那么自 2000 年代中期以来，推动其演进的核心张力则在于精度与透明度之间的权衡博弈。

### **3.1. 高维稀疏统计与 EBM 的胜利（2006–2015）**

2006 年，S. Wood 的专著及 `mgcv` 软件包问世，将多维平滑样条转化为便捷的实用工具；同年，Lin 与 Zhang（2006）提出 **COSSO**，将 $L_1$-稀疏性思想推广至 Sobolev 函数范数。随后 **SpAM**（Ravikumar et al., 2009）、**HDAM**（Meier et al., 2009）以及极小极大核估计（Raskutti et al., 2012）相继出现，解决了 $d \gg n$ 条件下的非线性特征选择问题。  
然而，真正推动 GAM 在机器学习领域迎来复兴的，是 R. Caruana、Y. Lou、J. Gehrke 与 G. Hooker（2012–2015）的系列工作。他们证明，通过浅层决策树的循环提升（*round-robin*）并结合贪心 FAST 算法筛选的成对交互（**GA2M** 及其实现 **Explainable Boosting Machine, EBM**），其预测精度可与随机森林和梯度提升树相媲美，同时完整保留一维曲线与二维曲面的透明性。EBM 在医疗健康任务中的应用（如肺炎风险及 30 天再入院率预测 — Caruana et al., 2015）奠定了 GAM 作为高风险容错率极低领域标杆“玻璃盒”的地位。

### **3.2. 神经网络浪潮、高阶交互以及与分解机的融合（2016–2024）**

2016 年之后，核心挑战转向将 GAM 扩展至大规模样本，并在**中维统计**（*medium-dimensional statistics*）情景下筛选 $k \ge 3$ 阶交互——此时特征数量适中（$d \approx 20\text{–}30$），但子集总数 $2^d$ 已远超样本量 $n$ 数个数量级。  
早期的探索——包括核方法 **SALSA**（Kandasamy & Yu, 2016，能在 $\mathcal{O}(k^2 d)$ 内计算 $k$-加性核，但受限于样本数的 $\mathcal{O}(n^3)$ 复杂度）和 **NIT**（Tsang et al., 2018b，通过神经网络第一层结构约束交互阶数）——为 **神经加性模型（NAM）**（Agarwal et al., 2021）奠定了基础。NAM 用每个特征各自的神经子网络取代了决策树；尽管原作者为再现剧烈跃变（“锯齿状”函数）而引入了指数激活 ExU，但 ExU 极易导致训练失稳，往往需要约 100 个网络的集成，后续研究表明标准 ReLU 在实践中更加可靠（Bouchiat et al., 2024）。  
继 NAM 之后，涌现出一批不断提升表达能力与计算速度的架构：**GAMI-Net**（Yang et al., 2021 — 基于强遗传性的分阶段成对交互筛选）、**NODE-GAM / NODE-GA2M**（Chang et al., 2022 — 带特征门控的可微 NODE 树）、**NBM**（Radenovic et al., 2022 — 共享的可学习神经基库）、**ScalPol-AM**（Dubey et al., 2022）以及 **HONAM**（Kim et al., 2022/2025 — 低秩张量与高阶对称多项式）、**SIAN**（Enouen & Liu, 2022 — 借助 Hessian 与高阶导数的割线近似进行两阶段高阶交互筛选）、**G-SLAMIN**（Ibrahim et al., 2023）与 **AHOFM**（Ruegamer, 2024）。与此同时，GAM 中的不确定性量化也通过加性高斯过程（**Additive GP** — Duvenaud et al., 2011；**OAK** — Lu et al., 2022；**SKIM-FA** — Agrawal & Broderick, 2023）以及分布型模型（**gamboostLSS** — Mayr et al., 2012；**NAM-LSS** — Thielmann et al., 2024；**LA-NAM** — Bouchiat et al., 2024）同步发展。  
另一个重要的结构桥梁是 GAM 与**分解机（Factorization Machines, FM）**（Rendle, 2010；HOFM — Blondel et al., 2016）的统一：**OptFeature**（Lyu et al., 2023）表明，加性模型负责域（特征）层面的*粗粒度*交互筛选，而 FM 则对高维类别特征取值层面的*细粒度*交互进行建模。

### **3.3. 2025–2026 年代：直接优化、表格基础模型与条件可加性**

2025–2026 年间，加性架构的发展聚焦于攻克上一代模型的长期痼疾——形状曲线的不稳定性、重复训练的计算开销，以及引入交互项后直观可读性的下降。**ORSF**（*Optimized Regularized Stump Forests*，Gabidolla & Carreira-Perpiñán，ICML 2025）首次实现在*无需装袋（bagging）与提升（boosting）*的情况下训练决策树桩森林——通过对阈值与全体叶子节点进行精确交替优化（可归约为线性回归），并在全局施加针对形状函数间断点的 $\ell_1$ 惩罚，从而以更少的参数在 1D-GAM 中取得了极具竞争力乃至领先的精度。在 **ANOVA-TPNN**（Park et al., ICML 2025）中，神经基函数与样条型张量积相结合，并严格满足 Hooker 正交净化条件（Hooker, 2007），显著提升了训练数据变动及权重初始化改变时所估计分量的稳定性。  
**GAMformer**（Mueller et al., 2024；2026 年 2 月修订版）则开辟了一种截然不同的范式，将表格基础模型 TabPFN（Hollmann et al., 2023）的思路引入 GAM 类别。其 12 层 Transformer 采用顺序双重注意力机制（先跨特征、再跨样本，从而确保置换等变性以及对列数的无关性），*完全在合成表格上训练*，并在**单次前向传播**（*in-context learning*）中即可对新数据集估计出分箱形状函数，无需迭代优化与超参数调优。据作者报告，GAMformer 达到了主流 GAM（如 EBM）的精度，在加入事后成对效应后甚至可比肩 XGBoost；预训练开销在约 770 万次前向传播后即可相对于重新训练 EBM 实现成本回本。不过独立审稿人也指出了关键局限：合成先验倾向于产生过度平滑（例如在线性与陡峭阈值依赖关系上），且真实数据上的实证对比主要局限于 EBM。  
最后，混合式条件加性模型为交互难题提供了新的解法。一项针对表格任务上 GAM 与神经网络实证对比的系统综述（2025 年 10 月）显示，按一手研究的作者评估，神经网络在 27% 的数据集上胜出，GAM 在 19% 上胜出，另有 9% 表现相当——可见表格数据上的精度差距总体温和，但在强交互场景下会扩大。然而，经典 GA2M 会将单个特征的影响分散到主曲线与一系列二维热力图中，削弱了直观性。在区域加性模型（RAM — Gkolemis et al., 2023）的基础上，**CALM**（NeurIPS 2026）通过为同一特征构造*多条一维曲线*来表示交互，依据交互变量的阈值条件进行切换（例如针对工作日与周末分别给出单车租赁的日内曲线）。**Conditional GAM Trees**（ICLR 2026）与 **FlagGAM**（2026）也沿循了类似的混合逻辑。

| 模型 / 家族 | 年份 | 阶数 | 基础机制 | 稀疏性 / 净化 | 核心优势与权衡 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **COSSO / SpAM** | 2006–2009 | 1D | RKHS / 核平滑 | 函数 $L_1$ / Sobolev 范数 | 支持 $d \gg n$ 下的特征选择；无法建模交互 |
| **EBM / GA2M** | 2012–2015 | 1D–2D | 决策树循环提升 | FAST 分阶段成对筛选 | 表格领域行业标杆，“锯齿状”曲线；易受共曲性影响 |
| **SALSA** | 2016 | kD | 核方法 | 阶数 $k$ 选择 | $\mathcal{O}(k^2 d)$ 核计算；随样本量 $n$ 不可扩展（$\mathcal{O}(n^3)$） |
| **NAM / GAMI-Net** | 2021 | 1D / 2D | 神经子网络（MLP/ExU） | 无（NAM）/ 强遗传性（GAMI-Net） | 可微且适配 GPU；ExU 不稳定，ReLU 过度平滑 |
| **NODE-GA2M / NBM** | 2022 | 1D–2D / kD | 可微树 / 基函数库 | 在线门控（NODE） | 大规模表格上的高吞吐量与高精度 |
| **SIAN / HONAM** | 2022 (2025) | 3D+ | 神经网络 / 神经基 + 多项式 | 两阶段筛选（SIAN）/ FM 风格（HONAM） | 捕捉高阶交互；当 $k \ge 3$ 时直观性下降 |
| **LA-NAM / NAM-LSS** | 2024 | 1D–2D | 贝叶斯 NN / LSS 分布 | 基于互信息的成对筛选（LA-NAM） | 校准的不确定性估计与异方差建模 |
| **ORSF** | 2025 | 1D | 树桩森林（直接优化） | 曲线间断点的 $\ell_1$ 惩罚 | 无需提升即比经典 1D-GAM 更准更紧凑；仅限 1D 效应 |
| **ANOVA-TPNN** | 2025 | 2D–3D+ | 张量神经基 | 内置 Hooker 净化 | 样本变动与初始化变化下形状函数高度稳定 |
| **PatternGAM / InstaSHAP** | 2025 | 1D–kD | 经修正的 GAM / NAM | 生成式代理 / Shapley 核掩码 | 识别抑制变量（PatternGAM）并与 SHAP 对齐（InstaSHAP） |
| **GAMformer** | 2024–2026 | 1D (+2D) | 12 层 Transformer（ICL） | 非参数分箱 | 无需训练单次前向估计 GAM；存在合成先验导致的平滑风险 |
| **CALM** | 2026 | 条件 kD | 带阈值的条件 1D 曲线 | 按交互设定阈值条件 | 缩小与 GA2M 差距的 83% 并在 3D 切换任务上反超，同时保留 1D 审计 |

## **4. 理论趋同与朴素可解释性的危机（2023–2026）**

2023–2026 年间最重要的科学成果，是从不断发明新的启发式方法转向对可解释性这一概念本身进行严格的数学重审。这一重审沿着四条相互关联的脉络展开：函数方差分析（fANOVA）的推广、相关性不可辨识性诊断、事后解释的极限定理，以及计算复杂度的形式化分析。

### **4.1. SHAP–GAM 对偶性、Amari-ANOVA 与相关性解纠缠（DIP）**

当输入变量相互独立时，经典的 **Sobol–Hoeffding 分解** $f(x) = \sum_{S \subseteq [d]} \tilde{f}_S(x_S)$ 同时给出局部归因（通过直接恒等式 $\phi_i^{\text{SHAP}}(x) = \sum_{S \ni i} \tilde{f}_S(x_S)/|S|$，Herren & Hahn, 2022；Bordt & von Luxburg, 2023）与全局方差分解 $\mathbb{V}\text{ar}[f] = \sum_S \sigma_S^2$。在此须严格区分*方差的 Shapley 值* $\sum_{S \ni i} \sigma_S^2 / |S|$（Owen, 2014）与*Shapley 值的方差* $\sum_{S \ni i} \sigma_S^2 / |S|^2$——即便在特征独立的条件下，两者也并不相等。  
然而在存在相关性的数据上，Sobol 方差分解公式随即失效。为此形成了广义 fANOVA 的三个层级。第一层是**条件 Sobol–Hoeffding（c-fANOVA）**及博弈与 fANOVA 的统一分类体系（Fumagalli et al., AISTATS 2025），该体系依据特征移除算子与博弈论指数的选择对归因方法分类，并显式刻画了协方差交叉项 $\sum_{L \cup L' = S, L \ne L'} \text{Cov}(f_L, f_{L'})$ 造成的方差畸变。第二层为 **Stone–Hooker 分解**（Stone, 1994；Hooker, 2007；Chastaing et al., 2012–2015），对所有 $s \in S$ 施加最大层次正交性 $[\mathcal{M}_{S-s} \circ f_S^{\text{Hooker}}](x_{S-s}) = 0$，并引入 Hooker 协方差指数。第三层则形成了 **Amari-ANOVA** 变分分解（类比 S. Amari 2001 年的信息几何；König, Günther & von Luxburg, AISTATS 2025；Enouen & Liu, ICLR 2025），由 $L_2$ 空间中的最优 $k$-加性投影直接定义分解分量：

$$\{f_S^{\text{Amari}}\}_{|S|=k} = \arg\min_{\{g_S\}} \mathbb{E}_X \left[ \left( f(X) - \sum_{|S|<k} f_S^{\text{Amari}}(X_S) - \sum_{|S|=k} g_S(X_S) \right)^2 \right].$$

在此基础上，König、Günther 与 von Luxburg（AISTATS 2025）提出了独特的 **DIP**（*Disentangling Interactions and Dependencies*）分解。作者通过一个简洁的反例证明，标准特征函数无法可靠地揭示特征协同：交互项的正向贡献与相关冗余项的负向贡献可能恰好相互抵消（$\Psi(1, 2) = 0$）。DIP 将合作效应唯一地拆分为非负的**交互盈余**（*interaction surplus*，纯非加性分量 $h^*$ 的方差）、**主效应互预测性**（*cross-predictability*）以及**主效应协方差**——并且估算 DIP 仅需额外训练一个广义加性模型，计算代价与问题维度无关。

### **4.2. “魔鬼般的相关性”：不可辨识性、抑制变量与罗生门集**

正如 Rich Caruana 的名言所述：*“当初涉足加性模型研究时，我以为最棘手的部分会是交互项，后来才发现，相关性才是魔鬼。”* 到 2025 年，学术界已积累了大量批判性成果，对 GAM 在关键应用中宣称的“自动可信度”施加了严格限制。  
首先，形状曲线对估计方法极为敏感：在同一份数据上，不同的非参数逼近器（样条、提升树、神经网络）会给出显著分歧的形状函数，甚至会逆转敏感属性的影响符号（Chang et al., 2021）；而梯度提升 GAM 沿着隐式正则化轨迹演化，相对于样条系统性地压缩效应估计值（Schulte & Rügamer, AISTATS 2025）。在批判性剖析中，Zhang、Martinelli 与 John（2025）系统梳理了加性模型的不可辨识性根源（从仅能观测到和式 $f_1(x_1) + f_2(x_2)$ 到非线性*共曲性*），并呼吁在宣称 GAM 适用于高安全等级系统时保持审慎。当特征相关时，**鲁棒性**（将权重均匀分摊给冗余特征）与**稀疏性**（将全部权重赋予单个特征以降低认知负荷，如 COGAM — Abdul et al., 2020）之间存在根本冲突。对此的部分缓解方案包括*净化*算法（Lengerich et al., 2020；pureGAM — Sun et al., 2022）、对形状函数相关性直接施加惩罚（Siems et al., NeurIPS 2023）以及基于 Shapley 核的掩码（InstaSHAP, 2025）。  
另一重独特威胁来自**抑制变量（*suppressor variables*）**：**PatternGAM**（Clark, Wilming, Haufe et al., NeurIPS 2025）指出，经典 GAM 会为某些特征赋予显著的形状函数，尽管这些特征本身并不携带关于目标变量 $Y$ 的独立信息，而仅仅被模型利用来通过与噪声的相关性降低预测误差。依托生成式修正（Haufe et al., 2014），PatternGAM 在真实数据集 COMPAS 与 MIMIC-IV 上成功将真实目标信号与抑制效应剥离开来。  
针对等效高精度模型多解性的另一种系统性回应是**罗生门集（*Rashomon sets*）**研究。Zhong 等（NeurIPS 2023）提出用椭球近似全部近最优稀疏 GAM 的集合，以供专家交互式筛选模型。2026 年，这一方向进一步拓展至为稀疏 GAM 构造*多样化代表性*罗生门集（Babbar, Li, Zhong & Rudin, NeurIPS 2026），以及剖析模型多解性对可信 AI 的*双刃剑*效应（Hsu, Chen, Zhong & Semenova, ICML 2026 Spotlight）。

### **4.3. 不可能性定理与解释的计算复杂度（2025–2026）**

可解释性最严苛的边界是由统计学习理论与计算复杂性理论在 2025–2026 年间确立的。  
在 Günther、Szabados、Bhattacharjee、Bordt 与 von Luxburg 的论文（2025 年 8 月，*《Informative Post-Hoc Explanations Only Exist for Simple Functions》*）中，研究者引入了严格的*信息量*（informativeness）判据：事后解释唯有能够缩减容许决策函数空间的 Rademacher 复杂度（从而区分假设类中的不同模型），才是富有信息量的。数学分析表明，富有信息量的局部事后解释仅存在于结构简单的函数中——对于复杂黑盒，它们无法剔除不相容的替代模型，从而限制了其在高风险 AI 审计与监管中的作用。  
与此同时，S. Bassan、G. Katz 等人的一系列论文（2025–2026）将 GAM、集成模型与交互项的透明性问题纳入**计算可解释性**（computational interpretability）框架——即形式化解释查询（充分原因 CSR/MSR、对比解释 MCR、原因计数 CC 以及 SHAP）的多项式时间可解性。他们的结论彻底打破了“加性模型总是容易解释，而集成模型总是难以解释”的二元迷思。具体而言，GAM 解释的复杂度高度依赖于输入域的类型（连续域与离散域截然不同）；仅由*两个*线性模型构成的集成便在所有主要解释类型上成为计算难解问题（而小型决策树集成仍保持多项式时间可解）；而在 NAM 中即便只引入*常数阶*交互，也会立刻使寻找基数最小的可证明充分解释的复杂度从向验证器发起对数次查询跃升至 $\Sigma_2^P$-难级别，与任意深度神经网络无异。

| 模型类别与问题设定 | 解释 / 查询类型 | 计算复杂度 | 来源（年份） |
| :---- | :---- | :---- | :---- |
| **平滑 GAM（连续域）** | 全局特征冗余性 | 多项式时间 | Bassan et al. (NeurIPS 2025) |
| **平滑 GAM（离散域）** | 全局特征冗余性 | **coNP-完全** | Bassan et al. (NeurIPS 2025) |
| **$k$ 个线性模型的集成（早在 $k = 2$ 时）** | CSR / MCR / MSR / CC / SHAP | **$\text{para-coNP}$ / $\text{para-NP}$ / $\text{para-}\Sigma_2^P$ / $\text{para-}\#\text{P}$-完全（或难）** | Bassan et al. (ICML 2025) |
| **小型决策树集成** | 主要可解释性查询 | 当 $k$ 较小时多项式可解 | Bassan et al. (ICML 2025) |
| **纯加性 NAM（1 阶）** | 基数最小的可证明充分解释 | 对分量预处理后向验证器发起 **$\mathcal{O}(\log n)$ 次查询** | Bassan et al. (ICLR 2026) |
| **任意阶 NAM（常数阶交互 $k = O(1)$）** | 基数最小的可证明充分解释 | **$\Sigma_2^P$-难**（与一般神经网络同级） | Refaeli, Bassan et al. (NeurIPS 2026) |

### **4.4. 因果性与精确 do-Shapley**

由于实践者往往倾向于将 GAM 曲线和 SHAP 归因解读为因果论断，而预测模型 $\hat{Y} = f_\theta(X)$ 本身并不编码世界的因果图（Caruana, 2017；Enouen & Liu, 2026），自 2020 年以来，基于 Pearl 的 do-算子的因果 SHAP 分支持续发展（Heskes et al., 2020；Jung et al., 2022；Biparva & Materassi, 2024；Parafita et al., NeurIPS 2025）。其主要瓶颈一直在于结构因果模型（SCM）中评估全部 $2^d$ 种干预的指数级代价。**Exactly Computing do-Shapley Values**（Witter, Parafita, Muschalik, Fumagalli et al., ICML 2026）从根本上缓解了这一限制：利用 SCM 图中干预的拓扑冗余性，作者将精确 do-Shapley 计算归约为以时间 $\mathcal{O}(r(d + e + T))$ 枚举闭*不可约集合*（随其数量 $r$ 线性增长，而在实际稀疏图中 $r$ 远小于 $2^d$），并证明对于非参数可辨识性而言，仅需识别 $d$ 个单元素联盟的干预效应，而无需识别所有子集。

## **5. 应用领域：超越表格数据（2018–2026）**

将加性模型与特征交互迁移至非结构化及结构关联模态时，会面临“原始”输入（像素、词元、时间采样点）极端相关性的挑战。尽管如此，到 2025–2026 年间，机器学习的各个主流领域均已形成兼顾数据几何与局部结构的专门方案。

### **5.1. 计算机视觉（CV）与多模态模型（VLM）**

在计算机视觉领域，自 Adebayo 等（2018）的合理性检验（*sanity checks*）以及 Zhang 等（ACML 2025）的大规模实证审计之后——后者证实显著性图倾向于制造理解模型的虚假错觉——基于梯度的显著性图（GradCAM、Integrated Gradients）在很大程度上失去了作为可靠解释工具的地位。主流研究转向**概念与原型架构**（ProtoPNet — 2019；CBM — 2020；PIP-Net — 2023；CRAFT — 2023；QPM 及层次化 CHiQPM — Norrenbrock et al., ICLR/NeurIPS 2025）以及**自归因分组网络**。其中，**Sum-of-Parts (SOP)**（You et al., ICML 2025）可将任意可微模型转化为基于无标注可学习特征组的区域加性网络（每组固定预算为 20% 特征，最多 20 组）。在 ImageNet-S 基准（采用 ViT）上，SOP 将分类错误率降至 0.267（最优基线 SHAP-F 为 0.306），并将定位 IoU 提升至 0.630（FG-F 为 0.511）；在宇宙学数据集 CosmoGrid（采用 CNN）上，将 MSE 改善至 0.025（对比 0.028）、纯度提升至 0.647（对比 0.529），且有效阻断了分组中的标签泄漏（探针准确率仅为 0.10%，而 FG-F 高达 13.40%）；不过在文本任务 MultiRC（采用 BERT）上，SOP 的优势则喜忧参半（错误率 0.366，与 RISE-F 持平；IoU 0.176，略低于 LIME-F 的 0.177）。  
在计算图文相似度的多模态编码器（CLIP、SigLIP-2）中，预测函数本身即由图像块与文本词元之间的*跨模态交互*所决定。**FIxLIP** 框架（Baniecki, Muschalik, Fumagalli, Hammer, Hüllermeier & Biecek, NeurIPS 2025）借助二阶加权 Banzhaf 交互对该问题形式化，并采用 $p$-加权掩码以缓解分布外（*OOD*）偏移问题。在 MS COCO 与 ImageNet-1k 上的实验揭示了一阶归因在多物体场景中的系统性失效，并成功定位到隐蔽缺陷（例如 CLIP 将文本词元 “doll” 与写有 “dollar” 字样的图像区域关联——典型的“因错误原因给出正确答案”案例）。2026 年，**ProxySHAP**（NeurIPS 2026）实现了仅需 2,048 次模型调用即可构建 SigLIP-2 的解释，而 **Meta-Attributions**（NeurIPS 2026）则将交互分析扩展至跨模态及多模态 Transformer。

### **5.2. 自然语言处理（NLP）与大语言模型（LLM）**

在自然语言处理中，单个词元本身即具有语义，因此特征归因与层次交互方法（L2X — 2018；CD — 2018；ACD — 2019；HEDGE — 2020；SCD/SOC — 2020）比视觉中的像素图保留了更高的实用价值。然而，拥有数万乃至数十万词表规模的自回归解码器 LLM 占据主导地位后，迫使研究转向**对比解释**（为何选择词元 A 而非 B — Jacovi et al., 2021；Yin & Neubig, 2022；CELL — Luss et al., 2025），并将归因扩展至整段生成序列与 RAG 文档（Inseq — Sarti et al., 2023；**TextGenSHAP** — Enouen et al., ACL 2024）。与此同时，自然语言解释与思维链（*Chain-of-Thought, CoT*）的广泛使用激化了**忠实度（*faithfulness*）**问题：正如 NeurIPS 2026 立场论文（*Chain-of-Thought Oversight Requires Separate Evidence for Faithfulness and Monitorability*）所强调的，CoT 中推理过程的可观测性与因果忠实度是两种截然不同的性质，需要独立的实证检验。

### **5.3. 时间序列与生存分析**

在纵向数据与事件发生时间任务（*survival analysis*）中，经典的加性 Cox 模型（1972）获得了现代神经化与稀疏化扩展（SurvNAM — 2021；CoxNAM — 2022；Van Ness & Udell, KDD 2025），并得到面向多维序列的加性架构（NATM — 2023；GATSM — 2024）的补充。在事后解释一侧，继 TimeSHAP（2021）、SurvSHAP(t)（2023）与 FDTempExplainer（2024）之后，2025–2026 年间发生了两项质的跃升。  
首先，**OrdShap**（Hill et al., NeurIPS 2025）基于 Sánchez–Bergantiños 博弈论值，首次将特征*取值*的贡献（**OrdShap-VI**）与其在序列中*位置*的贡献（**OrdShap-PI**）分离开来，从而在临床轨迹分析中能够区分检验指标数值本身的重要性与记录时刻的重要性。不过审稿人也指出了其精确形式巨大的组合复杂度（$d! \cdot 2^d$，限制了长序列应用）以及 OrdShap-PI 将位置依赖简化为单一线性斜率系数的局限。其次，**SurvFD 与 SurvSHAP-IQ**（Langbein, Baniecki, Fumagalli, Koenen, Wright & Herbinger, ICML 2026）揭示了风险函数与生存函数的内在非可加性从根本上限制了标准加性解释，进而构建了将高阶交互函数分解为*时变*与*非时变*成分的方法，并在乳腺癌多模态生存预测（组织病理学图像与临床特征）中验证了其适用性。

### **5.4. 图神经网络与自然科学**

面向图结构数据（分子、社交及传感网络），加性原则体现于 **GNAN** 架构（Bechler-Speicher et al., NeurIPS 2024）及地统计克里金加性模型中。在合作博弈一侧，继 GNNExplainer（2019）、GStarX（2022，Hamiache–Navarro 值）、SAME（2023）以及 MAGE（2024，Myerson–Taylor 值）之后，**GraphSHAP-IQ**（Muschalik, Fumagalli et al., ICLR 2025）实现了决定性的计算突破。利用 GNN 消息传递层中感受野的有限性，作者证明浅层图网络中的绝大多数莫比乌斯交互恒等于零，非零交互的数量受限于 $n \cdot 2^{|N(\ell)|}$。因此，对于一个包含 30 个原子的分子，精确计算任意阶交互仅需 **7,693** 次模型查询，而非 $2^{30} \approx 10^9$ 次。除 XAI 之外，高阶交互的数学语言（超图与单纯复形）也已牢固扎根于复杂系统物理、动态网络、流行病学、遗传学与神经科学之中。

## **6. 2026–2027 年展望：可组合性、生成式可解释性与 AI 对齐**

2026–2027 年间该领域的进一步演进，取决于超越经典监督学习范畴的两大系统性挑战：可解释模块的可组合性难题，以及可解释性向生成式系统与强化学习的迁移。

### **6.1. 三大支柱的可组合性难题**

无法稳健地组合不同可解释性范式，依然是制约透明模型覆盖范围扩大的首要障碍。正如 2025–2026 年的复杂度定理所证实的，逻辑树的加性组合会破坏直观性，两个线性模型的集成即导致计算不可解，而在 NAM 中加入哪怕常数阶交互也会把形式化解释推入 $\Sigma_2^P$-难问题类。概念支柱在此扮演着某种“组合黏合剂”的特殊角色：“$\text{概念} \to \text{逻辑}$”的顺序构造（神经符号模型）与“$\text{概念} \to \text{可加性}$”的顺序构造（CBM，以及 RAM 和 CALM 等区域与条件 GAM）只要能对中间概念的质量实施严格控制，便可维持可控的透明性。依托信息论与算法可压缩性建立形式化的概念理论，仍然是面向 2027 年的核心开放问题之一。

### **6.2. “地图的背面”：生成式可解释性与 RLHF**

如果说 2006–2024 年间的传统可解释性主要围绕判别式任务 $X \to Y$ 构建，那么生成式 AI 与推理模型的扩张则迫使研究者开拓**“地图的背面”**——将三大支柱对称地迁移至生成式建模与强化学习领域。  
2025–2027 年间，这一方向已凝结出三大稳固的研究集群。在**加性能量模型与概率电路模型**一侧，加性结构被引入概率密度建模 $p(x) \propto \exp(-E(x))$：Enouen 与 Sugiyama（*TMLR*，2026 年 4 月）的工作给出了带有模态交互筛选的 KL 散度误差完整分解，从而得以剖析分布自身的相关结构。生成模式下的逻辑电路则推广为具有可易处理推理（tractable inference）的**概率电路（*Probabilistic Circuits*, PC）**（基于 Monarch 矩阵的扩展 — ICML 2025；几何 PC 与面向不规则时间序列的 PC — ICML/NeurIPS 2026），而在面向 **ICLR 2027** 的早期投稿中，*因果概率电路（CPC）* 正在兴起，使得针对概念的干预能够沿因果图准确传播。  
在**生成式概念模型**一侧，涌现出高效的事后方法：**CB-LLM**（Sun et al., ICLR 2025）在预训练语言模型中嵌入可解释概念层（在分类精度与生成可控性上表现优异，尽管审稿人指出其导致语言模型困惑度明显恶化）；而 **CB-AE 与 Concept Controller**（Kulkarni et al., CVPR 2025；并于 CVPR 2026 发展为 *Concept Bottleneck Sparse Autoencoders*）则无需对真实图像进行人工标注，即可将*冻结的* GAN 与扩散模型转化为可解释模型，相较此前 CBGM 方法将概念可控性平均提升 +31%（GAN）和 +28%（扩散模型），同时训练速度加快 4–15×。  
最后，**RLHF、DPO 与 GRPO 中的可解释奖励模型**成为 2025–2026 年至关重要的试验场。由于封闭的标量奖励模型极易对代理指标过拟合且潜藏偏见，其透明化分解方案蓬勃发展：**SARM** 架构（Zhang, Shi et al., AAAI 2026）通过预训练稀疏自编码器（SAE）将奖励模型的隐藏激活投影至带有加性标量头的单义空间，实现直接的奖励归因与对偏好漂移的适应；**SHAP-RM**（2026 年 4 月）将 SHAP 框架迁移至对话奖励模型的评估；而评分准则系统（*Auto-Rubric*、*Rubrics-as-Rewards*，2025–2026）则围绕可验证的行为准则构建显式加权加性奖励——尽管预先设定的准则在偏好漂移面前的静态性仍是一个开放限制。

## **7. 面向研究者与工程师的实践综合与启示**

2006–2026 年二十年的研究积淀与 2027 年的研究议程，为机器学习系统的开发与审计凝练出五条实践准则：

> 1. **将 SHAP 与 GAM 的对偶性用作内置诊断测试。** *GAM accuracy check*（InstaSHAP, 2025）能够直接评估加性近似是否充分：若黑盒模型与其加性投影之间存在较大的精度落差，标准一阶 SHAP 必然掩盖了模型的核心逻辑，此时必须转向交互指数（k-SII、Faith-SHAP、ProxySHAP）。
> 2. **切勿将 GAM 曲线及边缘 SHAP 等同于因果结论。** 当特征相关时，“原始” EBM/NAM 曲线易受共曲性与抑制变量的扭曲；稳健的审计宜结合经过净化的架构（ANOVA-TPNN、PatternGAM）、用以分离协同与冗余的 DIP 分解，以及对罗生门集的探索。
> 3. **重视引入交互项时的复杂度相变。** 在表格任务中，条件 1D 曲线（CALM, 2026）与预训练模型（GAMformer, 2026）相比繁冗的 GA2M 热力图提供了更佳的精度–可读性平衡；但在需要*可证明形式化保证*的任务中，务必谨记即便引入常数阶交互也会摧毁最小解释验证的多项式可解性（NeurIPS 2026）。
> 4. **在表格数据之外采用结构感知的交互估计器。** 在多模态、图结构与序列任务中，一阶归因会系统性丧失精度（FIxLIP 与 OrdShap 的测试直观地证实了这一点）；工程上的可扩展性源自对模型几何的利用——感受野局部性（GraphSHAP-IQ）、树代理（ProxySHAP）、奇 Fourier 基（OddSHAP）或张量代理（TN-SHAP）。
> 5. **将生成式自我解释的合理性与忠实度剥离开来。** 在 LLM 与 RLHF 时代，可靠的审计正从非正式地阅读思维链（CoT）转向结构可验证的层次——加性评分准则与基于 SAE 的奖励模型（SARM）、因果概率电路以及事后概念控制器。


## **附录 C：`basalt` 可解释性、特征交互与加性模型方法支持矩阵**

本附录将本专著涵盖的可解释性、特征交互估计与加性建模机制（2006–2027）映射到截至 2026 年 12 月 11 日的 `basalt` 状态（`main`，`v0.18.0` / 第 11–21 波），统一采用 **`Model X-Ray (Glass-Box)`** / **`xray`（`glassbox`）** 命名。仅当机制可通过已注册的 CLI 命令、参数标志、REST 路由、`QuantizationTarget` 目标或 MCP 工具在真实权重/数据上调用时，才标记为“**已支持**”；内部原语、尚未接入 CLI/REST 的 MLX 模块或部分覆盖标记为“**部分支持**”。

第三部专著习题集中这些行的核对清单跟踪于 issue [#1175](https://github.com/goodmai/basalt/issues/1175)（与[专著 1](evo.zh.md)的 [#816](https://github.com/goodmai/basalt/issues/816) 以及[专著 2](finetune.zh.md)的 [#1075](https://github.com/goodmai/basalt/issues/1075) 并列）。

### 1. 加性可解释性、SHAP 与高阶交互（2006–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 非参数交互检测与筛选（`RuleFit`、`Additive Groves`、层次 LASSO、`iFOR`、`SIRI`） | 2.1 (2008–2017) | 已支持 | `basalt xray screen`（[`XrayScreeningCommand1196.swift`](../../Sources/BasaltCLI/XrayScreeningCommand1196.swift)）、REST `/v1/explain/*` 与 MCP `xray`（`glassbox`）（[#1196](https://github.com/goodmai/basalt/issues/1196)）。 |
| `SHAP`、`KernelSHAP` 与移除语义（$v^{\text{base}} / v^{\text{marg}} / v^{\text{cond}}$、`TreeSHAP`） | 2.1 (2017–2024) | 已支持 | `basalt xray explain`（[`XrayExplainCommand.swift`](../../Sources/BasaltCLI/XrayExplainCommand.swift)）及 `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）归因栈（[#1180](https://github.com/goodmai/basalt/issues/1180)）。 |
| 全局特征重要性与数据估值（`LOCO`、`SAGE`、`SPVIM`、`Data SHAP`、`Beta Shapley`、`Data Banzhaf`） | 2.1 (2018–2025) | 已支持 | `basalt models train --data-valuation` 与 `xray`（`glassbox`）中的全局归因指标（[#1194](https://github.com/goodmai/basalt/issues/1194)）。 |
| Shapley 与 Banzhaf 交互指数（Möbius、`SII`、`STII`、`Faith-SHAP`、`k-SII`、`Archipelago`、`BII`、`shapiq`） | 2.2 (2020–2025) | 已支持 | 跨 CLI、REST 与 MCP `xray`（`glassbox`）的 `basalt xray screen` 与 `shapiq` 指数计算（[#1196](https://github.com/goodmai/basalt/issues/1196)）。 |
| 摊销与诊断估计器（`FastSHAP`、`KernelSHAP-IQ`、`InstaSHAP` + GAM 检验） | 2.3 (2022–2025) | 已支持 | `basalt xray amortized`（[`XrayAmortizedCommand1197.swift`](../../Sources/BasaltCLI/XrayAmortizedCommand1197.swift)）、REST 与 MCP `xray`（`glassbox`）（[#1197](https://github.com/goodmai/basalt/issues/1197)）。 |
| 结构化回归与谱估计器（`PolySHAP`、`OddSHAP`、`ProxySHAP` + MSR） | 2.3 (2026) | 已支持 | `basalt xray explain`（[`XrayExplainCommand.swift`](../../Sources/BasaltCLI/XrayExplainCommand.swift)）、REST `/v1/xray/*` 与 MCP `xray`（`glassbox`）（[#1180](https://github.com/goodmai/basalt/issues/1180)）。 |
| 张量网络与元归因（`TN-SHAP`、`The Metagame` / Meta-Attributions） | 2.3 (2025–2026) | 已支持 | `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）中的 `basalt xray amortized`（[`XrayAmortizedCommand1197.swift`](../../Sources/BasaltCLI/XrayAmortizedCommand1197.swift)），支持 `TN-SHAP` 代理模型与有向 `Metagame` 分解（[#1197](https://github.com/goodmai/basalt/issues/1197)）。 |

### 2. 加性模型演化：样条、提升树、神经 GAM 与表格基础模型（2006–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 稀疏样条与核 GAM（`mgcv`、`COSSO`、`SpAM`、`HDAM`） | 3.1 (2006–2012) | 已支持 | `basalt additive`（`--method spline \| cosso \| spam \| hdam`，[`AdditiveCommand1203.swift`](../../Sources/BasaltCLI/AdditiveCommand1203.swift)）、[`SplineGAMCore.swift`](../../Sources/BasaltAdditive/SplineGAMCore.swift)、REST [`AdditiveController1203.swift`](../../Sources/BasaltServer/REST/AdditiveController1203.swift) 与 MCP [`MCPToolCatalog+Additive1203.swift`](../../Sources/BasaltServer/MCP/MCPToolCatalog+Additive1203.swift)（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| 提升 GAM（`GA2M` / `EBM` + `FAST`） | 3.1 (2012–2015) | 已支持 | `basalt additive`（`--method ebm \| ga2m`，[`BoostedEBMCore.swift`](../../Sources/BasaltAdditive/BoostedEBMCore.swift)、[`AdditiveDispatcher.swift`](../../Sources/BasaltAdditive/AdditiveDispatcher.swift)）、REST 与 MCP（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| 神经与高阶 GAM（`SALSA`、`NIT`、`NAM`、`GAMI-Net`、`NODE-GA2M`、`NBM`、`HONAM`、`SIAN`、`OptFeature`） | 3.2 (2016–2024) | 已支持 | `basalt additive neural`（[`AdditiveNeuralCommand1204.swift`](../../Sources/BasaltCLI/AdditiveNeuralCommand1204.swift)）、REST [`AdditiveNeuralController1204.swift`](../../Sources/BasaltServer/REST/AdditiveNeuralController1204.swift)、MCP [`MCPToolCatalog+Additive1204.swift`](../../Sources/BasaltServer/MCP/MCPToolCatalog+Additive1204.swift) 及 `BasaltAdditiveMLX`（[`AdditiveMLXDispatcher.swift`](../../Sources/BasaltAdditiveMLX/AdditiveMLXDispatcher.swift)、[`NeuralGAMModules.swift`](../../Sources/BasaltAdditiveMLX/NeuralGAMModules.swift)、[`HigherOrderGAMMLX.swift`](../../Sources/BasaltAdditiveMLX/HigherOrderGAMMLX.swift)，[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| 不确定度量化与分布型 GAM（`Additive GP`、`OAK`、`SKIM-FA`、`gamboostLSS`、`NAM-LSS`、`LA-NAM`） | 3.2 (2011–2024) | 已支持 | `basalt additive`（`--method oak \| additive_gp \| skim_fa \| gamboostlss \| nam_lss \| la_nam`，[`DistributionalGAMCore.swift`](../../Sources/BasaltAdditive/DistributionalGAMCore.swift)）、REST 与 MCP（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| 直接优化与正交纯化（`ORSF`、`ANOVA-TPNN`） | 3.3 (2025) | 已支持 | `basalt additive neural`（`--method orsf \| anova_tpnn`）、REST `/v1/additive/neural`、MCP `additive_neural` 及 `BasaltAdditiveMLX`（[`PurifiedAndRegionalGAM.swift`](../../Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift)、[`NeuralGAMTypes.swift`](../../Sources/BasaltAdditiveMLX/NeuralGAMTypes.swift)，[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| 面向 GAM 的表格基础模型（`GAMformer` / ICL GAM） | 3.3 (2024–2026) | 已支持 | `basalt additive neural`（`--method gamformer`）、REST `/v1/additive/neural`、MCP `additive_neural` 及 `BasaltAdditiveMLX`（[`GAMformerInContext.swift`](../../Sources/BasaltAdditiveMLX/GAMformerInContext.swift)，[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| 条件加性与区域模型（`RAM`、`CALM`、`Conditional GAM Trees`、`FlagGAM`） | 3.3 (2023–2026) | 已支持 | `basalt additive neural`（`--method ram \| calm \| cgt \| flaggam`）、REST `/v1/additive/neural`、MCP `additive_neural` 及 `BasaltAdditiveMLX`（[`PurifiedAndRegionalGAM.swift`](../../Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift)，[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |

### 3. fANOVA 理论、相关性、计算复杂度与因果性（2023–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 广义 fANOVA 与相关性解耦（Sobol–Hoeffding、`c-fANOVA`、Stone–Hooker、`Amari-ANOVA`、`DIP`） | 4.1 (2022–2025) | 已支持 | `basalt xray fanova`（[`XrayFANOVACommand1198.swift`](../../Sources/BasaltCLI/XrayFANOVACommand1198.swift)）、REST 与 MCP `xray`（`glassbox`）（[#1198](https://github.com/goodmai/basalt/issues/1198)）。 |
| 抑制变量校正与 Rashomon 集合（`pureGAM`、`PatternGAM`、Diverse Representative Rashomon Sets） | 4.2 (2022–2026) | 已支持 | `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）中的 `basalt xray fanova`（[`XrayFANOVACommand1198.swift`](../../Sources/BasaltCLI/XrayFANOVACommand1198.swift)），覆盖抑制变量校正与 Rashomon 集合枚举（[#1198](https://github.com/goodmai/basalt/issues/1198)）。 |
| 形式化计算可解释性（面向 GAM、集成模型与 NAM 的 `CSR` / `MSR` / `MCR` / `CC`） | 4.3 (2025–2026) | 已支持 | `basalt xray causal-explain`（[`XrayCausalCommand1199.swift`](../../Sources/BasaltCLI/XrayCausalCommand1199.swift)）、REST 与 MCP `xray`（`glassbox`）（[#1199](https://github.com/goodmai/basalt/issues/1199)）。 |
| 因果 SHAP 与精确 `do-Shapley`（SCM、不可约干预集） | 4.4 (2020–2026) | 已支持 | `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）中的 `basalt xray causal-explain`（[`XrayCausalCommand1199.swift`](../../Sources/BasaltCLI/XrayCausalCommand1199.swift)），支持结构因果图与 `do-Shapley`（[#1199](https://github.com/goodmai/basalt/issues/1199)）。 |

### 4. 超越表格的应用领域（2018–2026）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 视觉：概念、原型与自归因网络（`ProtoPNet`、`CBM`、`PIP-Net`、`CRAFT`、`QPM`/`CHiQPM`、`Sum-of-Parts` `SOP`） | 5.1 (2019–2025) | 已支持 | `basalt xray vision-concepts`（[`XrayVisionConceptsCommand1201.swift`](../../Sources/BasaltCLI/XrayVisionConceptsCommand1201.swift)）、[`VisionConcept1201Tests.swift`](../../Tests/BasaltTests/VisionConcept1201Tests.swift)、REST 与 MCP `xray`（`glassbox`）（[#1201](https://github.com/goodmai/basalt/issues/1201)）。 |
| 多模态编码器：跨模态交互（`FIxLIP` 二阶 Banzhaf、`SigLIP-2` 上的 `ProxySHAP`） | 5.1 (2025–2026) | 已支持 | `basalt xray vlm-attr`（[`XrayCommand+VLMAttr.swift`](../../Sources/BasaltCLI/XrayCommand+VLMAttr.swift)）、SigLIP-2 编码器（[`SigLIP2Model.swift`](../../Sources/BasaltInference/VisionEmbeddings/SigLIP2Model.swift)）、REST 与 MCP `xray`（`glassbox`）（[#827](https://github.com/goodmai/basalt/issues/827)、[#1193](https://github.com/goodmai/basalt/issues/1193)）。 |
| LLM 与 NLP：词元/序列归因、对比解释与 CoT 忠实度（`Inseq`、`TextGenSHAP`、`CELL`） | 5.2 (2018–2026) | 已支持 | `basalt xray faithfulness`（[`XrayCommand+Faithfulness.swift`](../../Sources/BasaltCLI/XrayCommand+Faithfulness.swift)）、`basalt xray causal`（[`XrayCommand.swift`](../../Sources/BasaltCLI/XrayCommand.swift)）、[`TextGenSHAPFaithfulnessTests.swift`](../../Tests/BasaltTests/TextGenSHAPFaithfulnessTests.swift) 及 `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）MCP 工具 `causal_sweep`、`trace_tokens` 与 `activation_contrast`（[#1192](https://github.com/goodmai/basalt/issues/1192)）。 |
| 时间序列与生存分析（`SurvNAM`、`CoxNAM`、`NATM`、`GATSM`、`OrdShap`、`SurvFD`、`SurvSHAP-IQ`） | 5.3 (2021–2026) | 已支持 | `basalt xray survival`（[`XraySurvivalCommand1202.swift`](../../Sources/BasaltCLI/XraySurvivalCommand1202.swift)）、[`SurvivalAdditive1202Tests.swift`](../../Tests/BasaltTests/SurvivalAdditive1202Tests.swift)、REST 与 MCP `xray`（`glassbox`）（[#1202](https://github.com/goodmai/basalt/issues/1202)）。 |
| 图神经网络与自然科学（`GNAN`、`GraphSHAP-IQ`） | 5.4 (2024–2025) | 已支持 | `basalt xray explain-graph`（[`XrayGraphCommand1200.swift`](../../Sources/BasaltCLI/XrayGraphCommand1200.swift)）、REST 与 MCP `xray`（`glassbox`）（[#1200](https://github.com/goodmai/basalt/issues/1200)）。 |

### 5. 2026–2027 前沿视野：生成式可解释性与 AI 对齐（RLHF / DPO / GRPO）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 加性能量模型与概率电路（`KL` 模态分解、`PC`、`CPC`） | 6.2 (2025–2027) | 已支持 | `basalt models circuit`（[`ModelsCircuitCommand.swift`](../../Sources/BasaltCLI/ModelsCircuitCommand.swift)）、REST `/v1/explain/*` 与 MCP `xray`（`glassbox`）（[#1181](https://github.com/goodmai/basalt/issues/1181)）。 |
| 生成式概念层与控制器（`CB-LLM`、`CB-AE`、`Concept Controller`） | 6.2 (2025–2026) | 已支持 | `basalt xray concept-ctrl`（[`XrayCommand+ConceptCtrl.swift`](../../Sources/BasaltCLI/XrayCommand+ConceptCtrl.swift)）、[`GeodesicSteer.swift`](../../Sources/BasaltInference/GeodesicSteer.swift)、REST 与 MCP `xray`（`glassbox`）（[#1195](https://github.com/goodmai/basalt/issues/1195)）。 |
| **SARM** — 稀疏自编码器奖励模型（SAE + 加性奖励头） | 6.2 (AAAI 2026) | 已支持 | `basalt xray reward-sarm`（[`XrayCommand+SARM.swift`](../../Sources/BasaltCLI/XrayCommand+SARM.swift)）、[`SARMRewardModelTests.swift`](../../Tests/BasaltTests/SARMRewardModelTests.swift)、[`RewardHeadTrainer.swift`](../../Sources/BasaltInference/Training/RewardHeadTrainer.swift)、REST 与 MCP `xray`（`glassbox`）（[#1178](https://github.com/goodmai/basalt/issues/1178)）。 |
| **SHAP-RM** — 对话奖励模型的 SHAP 评估 | 6.2 (2026) | 已支持 | `basalt xray reward-shap`（[`XrayCommand+RewardSHAP.swift`](../../Sources/BasaltCLI/XrayCommand+RewardSHAP.swift)）、[`SHAPRMExplainerTests.swift`](../../Tests/BasaltTests/SHAPRMExplainerTests.swift)、[`XrayController.swift`](../../Sources/BasaltServer/REST/XrayController.swift) 与 MCP `xray`（`glassbox`）（[#1179](https://github.com/goodmai/basalt/issues/1179)）。 |
| **Auto-Rubric / Rubrics-as-Rewards** — RLHF/GRPO 中的加权加性可验证准则 | 6.2 (2025–2026) | 已支持 | [`RubricAndAutoRubricTests.swift`](../../Tests/BasaltTests/RubricAndAutoRubricTests.swift)、[`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift) 与 [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift) 中的 `Auto-Rubric` 加权准则与漂移重校准（[#1177](https://github.com/goodmai/basalt/issues/1177)、[#1206](https://github.com/goodmai/basalt/pull/1206)）。 |

### 6. 第 12–17 波与 `v0.18.0` Glass-Box 可观测性、自适应运行时与模型对齐（`BSL-101..402`）

| 方法 / 机制 | 章节（年份） | `basalt` 中的状态 | 在 `basalt` 中的位置（符号、文件、issue） |
|---|---|---|---|
| 声明式拓扑内省、自适应运行时与 `.bslt` RFC-001（`BSL-101..402`） | 2026–2027 | 已支持 | `BSL-101`（`TensorTopologyScanner`、`ArchitectureIntrospector`、`BSL-401` 异构 IR）、`BSL-103`（`UMACapacityPlanner`、`MemoryGovernor`）、`BSL-201`（`DynamicGraphAssembler`）、`BSL-202`（`AdaptiveKVScheduler`）、`BSL-301`/`BSL-302`（`basalt explain`、`basalt lock`、`ExecutionPlanManifest`、`BasaltLockfile`）与 `BSL-303`（`BSLTFormat`/`BSLTContainerIO` 中的 `.bslt` [RFC-001](../rfc/RFC-001.md)，[#1217](https://github.com/goodmai/basalt/issues/1217)、[#1235](https://github.com/goodmai/basalt/pull/1235)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| 经验量化帕累托与 Zero-Swap Watchdog（Quantization Pareto，`#1214`） | 2026 | 已支持 | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift)、[`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift)、[`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift) 与 [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift)（[#1214](https://github.com/goodmai/basalt/issues/1214)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| 第 12–17 波模型系列的 `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）覆盖（`Qwen4`、`Gemma 4`、`Inkling 2`、`GigaChat4`、`Granite Docling V2`、`Unlimited-SVG`） | 2026 | 已支持 | 覆盖 `Qwen4`（MACaQ/MTP/PLE，`#1205`、`#1232`）、`Gemma 4`、`Inkling 2` P1–P3（`#650`）、`GigaChat4`（`#894`）、`Granite Docling V2`（`granite_docling_v2`）与 `DeepSeek-VL2` + `Unlimited-SVG`（`SVGStreamSanityHarness`，`#1235`、`#1239`）的因果扫描、探针钩子与拓扑检查。 |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` `ForwardProbe` 与 `v0.18.0` 真实权重集群（`Ideogram-4.6-dev`、`LTX-2.5`、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B`、`PHOTON`） | 2026 | 已支持 | `Qwen4-35B-A3B` 的 PromptCache 复用与 `Model X-Ray (Glass-Box)`（`xray` / `glassbox`）`ForwardProbe`（[`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift)、[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)，[#1284](https://github.com/goodmai/basalt/issues/1284)、[#1287](https://github.com/goodmai/basalt/pull/1287)），以及 `Ideogram-4.6-dev`、`LTX-2.5`、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B` 与 `PHOTON` 的真实权重拓扑与探针对齐（[#1254](https://github.com/goodmai/basalt/issues/1254)–[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |
| `MACaQ` 融合 Metal 翻转内核与 `TS Solver v3 95%` 可验证掌握率（`v0.18.0`） | 2026 | 已支持 | `MACaQ` 融合 Metal 翻转内核、尺度不变接收、E2M1 平局处理与 W4A4/W4A8 回退（[`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift)、[`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift)，[#1281](https://github.com/goodmai/basalt/pull/1281)、[#1282](https://github.com/goodmai/basalt/pull/1282)）及 **TS Solver v3 95%**（7 分桶 95.00% 掌握率 `ckpt-95`，[`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift)，[#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。 |

**总计（更新至第 11–21 波与 `v0.18.0`，2026-12-11）：33 行 — 已支持 33，部分支持 0，暂未支持 0（`#1175` 中 28/28）。**

## **参考文献**

参考文献索引收录了本综述正文所依据的 **74 篇一手文献**（2006–2027 年间的学术论文、系统综述、专著与预印本）：

> 1. InstaSHAP: Interpretable Additive Models Explain Shapley Values — [https://www.alphaxiv.org/abs/2502.14177](https://www.alphaxiv.org/abs/2502.14177)  
> 2. Unifying Feature-Based Explanations with Functional ANOVA and — [https://raw.githubusercontent.com/mlresearch/v258/main/assets/fumagalli25a/fumagalli25a.pdf](https://raw.githubusercontent.com/mlresearch/v258/main/assets/fumagalli25a/fumagalli25a.pdf)  
> 3. [2504.10169] Challenges in interpretability of additive models - arXiv — [https://arxiv.org/abs/2504.10169](https://arxiv.org/abs/2504.10169)  
> 4. Informative Post-Hoc Explanations Only Exist for Simple Functions — [https://arxiv.org/abs/2508.11441](https://arxiv.org/abs/2508.11441)  
> 5. Additive Models Explained: A Computational Complexity Approach — [https://www.alphaxiv.org/abs/2510.21292](https://www.alphaxiv.org/abs/2510.21292)  
> 6. Post-hoc Explanation Methods - Emergent Mind — [https://www.emergentmind.com/topics/post-hoc-explanation-methods-83c711c4-cc2f-42a1-b8b7-98bea0dee8de](https://www.emergentmind.com/topics/post-hoc-explanation-methods-83c711c4-cc2f-42a1-b8b7-98bea0dee8de)  
> 7. Correcting misinterpretations of additive models — [https://proceedings.neurips.cc/paper_files/paper/2025/hash/31888563b194f9bb33ce1aebc7e1551c-Abstract-Conference.html](https://proceedings.neurips.cc/paper_files/paper/2025/hash/31888563b194f9bb33ce1aebc7e1551c-Abstract-Conference.html)  
> 8. Do Feature Interactions Break Explainability? Provable Explanations — [https://openreview.net/pdf/623304d6e7ada261405229e9539d63d144884495.pdf](https://openreview.net/pdf/623304d6e7ada261405229e9539d63d144884495.pdf)  
> 9. GAMformer: Bridging Tabular Foundation Models and Interpretable — [https://arxiv.org/html/2410.04560v2](https://arxiv.org/html/2410.04560v2)  
> 10. Interpretability-by-Design with Accurate Locally Additive Models and — [https://arxiv.org/html/2602.16503v2](https://arxiv.org/html/2602.16503v2)  
> 11. An Odd Estimator for Shapley Values - GitHub — [https://raw.githubusercontent.com/mlresearch/v306/main/assets/fumagalli26a/fumagalli26a.pdf](https://raw.githubusercontent.com/mlresearch/v306/main/assets/fumagalli26a/fumagalli26a.pdf)  
> 12. publications - Hubert Baniecki — [https://hbaniecki.com/publications/](https://hbaniecki.com/publications/)  
> 13. Tractable Shapley Values and Interactions via Tensor Networks - arXiv — [https://arxiv.org/html/2510.22138v1](https://arxiv.org/html/2510.22138v1)  
> 14. CAUSAL NEURAL PROBABILISTIC CIRCUITS - OpenReview — [https://openreview.net/pdf/3f606d55271593e1bb5df31e29413cc49d6563aa.pdf](https://openreview.net/pdf/3f606d55271593e1bb5df31e29413cc49d6563aa.pdf)  
> 15. Fabian Fumagalli — [https://fabianfumagalli.com/](https://fabianfumagalli.com/)  
> 16. Shahaf Bassan — [https://bassanshahaf.github.io/](https://bassanshahaf.github.io/)  
> 17. ICML Poster What makes an Ensemble (Un) Interpretable? — [https://icml.cc/virtual/2025/poster/44253](https://icml.cc/virtual/2025/poster/44253)  
> 18. shapiq: Shapley Interactions for Machine Learning - Semantic Scholar — [https://www.semanticscholar.org/paper/shapiq%3A-Shapley-Interactions-for-Machine-Learning-Muschalik-Baniecki/d465dfc032ab0683515bc3a175be094fe16c6f2c](https://www.semanticscholar.org/paper/shapiq%3A-Shapley-Interactions-for-Machine-Learning-Muschalik-Baniecki/d465dfc032ab0683515bc3a175be094fe16c6f2c)  
> 19. shapiq: Shapley Interactions for Machine Learning — [https://proceedings.neurips.cc/paper_files/paper/2024/file/eb3a9313405e2d4175a5a3cfcd49999b-Paper-Datasets_and_Benchmarks_Track.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/eb3a9313405e2d4175a5a3cfcd49999b-Paper-Datasets_and_Benchmarks_Track.pdf)  
> 20. Explaining Similarity in Vision-Language Encoders with Weighted — [https://arxiv.org/abs/2508.05430](https://arxiv.org/abs/2508.05430)  
> 21. [2410.01649] shapiq: Shapley Interactions for Machine Learning — [https://arxiv.org/abs/2410.01649](https://arxiv.org/abs/2410.01649)  
> 22. shapiq · PyPI — [https://pypi.org/project/shapiq/](https://pypi.org/project/shapiq/)  
> 23. POLYSHAP: EXTENDING KERNELSHAP WITH INTERACTION — [https://proceedings.iclr.cc/paper_files/paper/2026/file/dc4db30d695c08219a6b904c39dd605a-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/dc4db30d695c08219a6b904c39dd605a-Paper-Conference.pdf)  
> 24. KernelSHAP-IQ: Weighted Least Square Optimization for Shapley — [https://proceedings.mlr.press/v235/fumagalli24a.html](https://proceedings.mlr.press/v235/fumagalli24a.html)  
> 25. PolySHAP: Extending KernelSHAP with Interaction-Informed ... - arXiv — [https://arxiv.org/abs/2601.18608](https://arxiv.org/abs/2601.18608)  
> 26. An Odd Estimator for Shapley Values - arXiv — [https://arxiv.org/html/2602.01399v1](https://arxiv.org/html/2602.01399v1)  
> 27. Proxy-Based Approximation of Shapley and Banzhaf Interactions — [https://openreview.net/pdf/a5c9c8790c5ff33a2bcee0248c7ee4f7b683ae8f.pdf](https://openreview.net/pdf/a5c9c8790c5ff33a2bcee0248c7ee4f7b683ae8f.pdf)  
> 28. ‪Farzaneh Heidari‬ - ‪Google Scholar‬ — [https://scholar.google.fi/citations?user=YQcX-lwAAAAJ&hl=ja](https://scholar.google.fi/citations?user=YQcX-lwAAAAJ&hl=ja)  
> 29. Tractable Shapley Values and Interactions via Tensor Networks — [https://raw.githubusercontent.com/mlresearch/v300/main/assets/heidari26a/heidari26a.pdf](https://raw.githubusercontent.com/mlresearch/v300/main/assets/heidari26a/heidari26a.pdf)  
> 30. The Metagame of Interpretability and Meta-Attributions - arXiv — [https://arxiv.org/html/2605.06295v2](https://arxiv.org/html/2605.06295v2)  
> 31. Comparison of generalised additive models and neural networks in — [https://arxiv.org/html/2510.24601v1](https://arxiv.org/html/2510.24601v1)  
> 32. Challenges in interpretability of additive models - arXiv — [https://arxiv.org/html/2504.10169v1](https://arxiv.org/html/2504.10169v1)  
> 33. Generalized additive models via direct optimization of regularized — [https://icml.cc/virtual/2025/poster/46531](https://icml.cc/virtual/2025/poster/46531)  
> 34. Generalized Additive Models via Direct Optimization of Regularized — [https://raw.githubusercontent.com/mlresearch/v267/main/assets/gabidolla25a/gabidolla25a.pdf](https://raw.githubusercontent.com/mlresearch/v267/main/assets/gabidolla25a/gabidolla25a.pdf)  
> 35. Tensor Product Neural Networks for Functional ANOVA Model - arXiv — [https://arxiv.org/abs/2502.15215](https://arxiv.org/abs/2502.15215)  
> 36. GAMformer: In-Context Learning for Generalized Additive Models — [https://www.researchgate.net/publication/384700265_GAMformer_In-Context_Learning_for_Generalized_Additive_Models](https://www.researchgate.net/publication/384700265_GAMformer_In-Context_Learning_for_Generalized_Additive_Models)  
> 37. MAKING MODELS TO IMPROVE AI ALIGNMENT - ICLR Proceedings — [https://proceedings.iclr.cc/paper_files/paper/2026/file/529a539dd01a5a18184a960023932c4b-Supplemental-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/529a539dd01a5a18184a960023932c4b-Supplemental-Conference.pdf)  
> 38. GAMI-Net: An Explainable Neural Network based on Generalized — [https://www.researchgate.net/publication/353507531_GAMI-Net_An_Explainable_Neural_Network_based_on_Generalized_Additive_Models_with_Structured_Interactions](https://www.researchgate.net/publication/353507531_GAMI-Net_An_Explainable_Neural_Network_based_on_Generalized_Additive_Models_with_Structured_Interactions)  
> 39. Disentangling Interactions and Dependencies in Feature Attributions — [https://proceedings.mlr.press/v258/konig25a.html](https://proceedings.mlr.press/v258/konig25a.html)  
> 40. Disentangling Interactions and Dependencies in Feature Attribution — [https://raw.githubusercontent.com/mlresearch/v258/main/assets/konig25a/konig25a.pdf](https://raw.githubusercontent.com/mlresearch/v258/main/assets/konig25a/konig25a.pdf)  
> 41. arXiv:2410.23772v1 [cs.LG] 31 Oct 2024 — [https://arxiv.org/pdf/2410.23772?](https://arxiv.org/pdf/2410.23772?)  
> 42. Correcting misinterpretations of additive models - NIPS — [https://papers.nips.cc/paper_files/paper/2025/file/31888563b194f9bb33ce1aebc7e1551c-Paper-Conference.pdf](https://papers.nips.cc/paper_files/paper/2025/file/31888563b194f9bb33ce1aebc7e1551c-Paper-Conference.pdf)  
> 43. [2303.16047] Exploring and Interacting with the Set of Good Sparse — [https://arxiv.org/abs/2303.16047](https://arxiv.org/abs/2303.16047)  
> 44. (PDF) From Rashomon Theory to PRAXIS: Efficient Decision Tree — [https://www.researchgate.net/publication/405682621_From_Rashomon_Theory_to_PRAXIS_Efficient_Decision_Tree_Rashomon_Sets](https://www.researchgate.net/publication/405682621_From_Rashomon_Theory_to_PRAXIS_Efficient_Decision_Tree_Rashomon_Sets)  
> 45. Publications - Chudi Zhong — [https://chudizhong.github.io/research.html](https://chudizhong.github.io/research.html)  
> 46. Diverse Representative Rashomon Sets for Sparse Generalized — [https://neurips.cc/virtual/2026/poster/149888](https://neurips.cc/virtual/2026/poster/149888)  
> 47. Chudi Zhong | OpenReview — [https://openreview.net/profile?id=~Chudi_Zhong1](https://openreview.net/profile?id=~Chudi_Zhong1)  
> 48. What makes an Ensemble (Un) Interpretable? - arXiv — [https://arxiv.org/html/2506.08216v1](https://arxiv.org/html/2506.08216v1)  
> 49. (PDF) Provably Explaining Neural Additive Models - ResearchGate — [https://www.researchgate.net/publication/400971241_Provably_Explaining_Neural_Additive_Models](https://www.researchgate.net/publication/400971241_Provably_Explaining_Neural_Additive_Models)  
> 50. ICML Poster Exactly Computing do-Shapley Values — [https://icml.cc/virtual/2026/poster/64239](https://icml.cc/virtual/2026/poster/64239)  
> 51. Exactly Computing do-Shapley Values - OpenReview — [https://openreview.net/forum?id=Peim0KY6ty&referrer=%5Bthe%20profile%20of%20%C3%81lvaro%20Parafita%5D(%2Fprofile%3Fid%3D~%C3%81lvaro_Parafita1)](https://openreview.net/forum?id=Peim0KY6ty&referrer=%5Bthe%20profile%20of%20%C3%81lvaro%20Parafita%5D(%2Fprofile%3Fid%3D~%C3%81lvaro_Parafita1))  
> 52. (PDF) Exactly Computing do-Shapley Values - ResearchGate — [https://www.researchgate.net/publication/400603129_Exactly_Computing_do-Shapley_Values](https://www.researchgate.net/publication/400603129_Exactly_Computing_do-Shapley_Values)  
> 53. Sum-of-Parts: Self-Attributing Neural Networks with End-to-End — [https://atlas.scime.ai/paper/48715/sum-of-parts-self-attributing-neural-networks-with-end-to-end-learning-of](https://atlas.scime.ai/paper/48715/sum-of-parts-self-attributing-neural-networks-with-end-to-end-learning-of)  
> 54. Explaining Similarity in Vision–Language Encoders with Weighted — [https://arxiv.org/html/2508.05430v1](https://arxiv.org/html/2508.05430v1)  
> 55. Chain-of-Thought Oversight Requires Separate Evidence for ... - arXiv — [https://arxiv.org/abs/2611.01620](https://arxiv.org/abs/2611.01620)  
> 56. OrdShap: Feature Position Importance for Sequential Black-Box — [https://neurips.cc/virtual/2025/poster/116483](https://neurips.cc/virtual/2025/poster/116483)  
> 57. Functional Decomposition and Shapley Interactions for Interpreting — [https://www.researchgate.net/publication/400930363_Functional_Decomposition_and_Shapley_Interactions_for_Interpreting_Survival_Models](https://www.researchgate.net/publication/400930363_Functional_Decomposition_and_Shapley_Interactions_for_Interpreting_Survival_Models)  
> 58. Exact Computation of Any-Order Shapley Interactions for Graph — [https://maxmuschalik.com/assets/pdf/2025_ICLR_Poster_graphshapiq.pdf](https://maxmuschalik.com/assets/pdf/2025_ICLR_Poster_graphshapiq.pdf)  
> 59. [Literature Review] Exact Computation of Any-Order Shapley — [https://www.themoonlight.io/en/review/exact-computation-of-any-order-shapley-interactions-for-graph-neural-networks](https://www.themoonlight.io/en/review/exact-computation-of-any-order-shapley-interactions-for-graph-neural-networks)  
> 60. Accepted Papers - Transactions on Machine Learning Research — [https://jmlr.org/tmlr/papers/](https://jmlr.org/tmlr/papers/)  
> 61. News | Sugiyama Lab, NII — [https://mahito.nii.ac.jp/news/](https://mahito.nii.ac.jp/news/)  
> 62. ICML 2026 Papers — [https://icml.cc/virtual/2026/papers.html](https://icml.cc/virtual/2026/papers.html)  
> 63. Research | Benjie Wang — [https://www.benjiewang.com/research/](https://www.benjiewang.com/research/)  
> 64. NeurIPS 2026 Papers — [https://neurips.cc/virtual/2026/papers.html](https://neurips.cc/virtual/2026/papers.html)  
> 65. (PDF) Concept Bottleneck Large Language Models - ResearchGate — [https://www.researchgate.net/publication/398852135_Concept_Bottleneck_Large_Language_Models](https://www.researchgate.net/publication/398852135_Concept_Bottleneck_Large_Language_Models)  
> 66. Concept Bottleneck Large Language Models - OpenReview — [https://openreview.net/forum?id=RC5FPYVQaH](https://openreview.net/forum?id=RC5FPYVQaH)  
> 67. Interpretable Generative Models through Post-hoc Concept — [https://lilywenglab.github.io/posthoc-generative-cbm/](https://lilywenglab.github.io/posthoc-generative-cbm/)  
> 68. Trustworthy-ML-Lab/posthoc-generative-cbm: [CVPR 2025] Concept — [https://github.com/Trustworthy-ML-Lab/posthoc-generative-cbm](https://github.com/Trustworthy-ML-Lab/posthoc-generative-cbm)  
> 69. Akshay R. Kulkarni | OpenReview — [https://openreview.net/profile?id=~Akshay_R._Kulkarni1](https://openreview.net/profile?id=~Akshay_R._Kulkarni1)  
> 70. A Multi-Agent Framework for Interpretable and Configurable Alignment — [https://openreview.net/pdf?id=zzoOdhywvk](https://openreview.net/pdf?id=zzoOdhywvk)  
> 71. Interpretable Reward Model via Sparse Autoencoder | Request PDF — [https://www.researchgate.net/publication/402627255_Interpretable_Reward_Model_via_Sparse_Autoencoder](https://www.researchgate.net/publication/402627255_Interpretable_Reward_Model_via_Sparse_Autoencoder)  
> 72. Wei Shi | alphaXiv — [https://www.alphaxiv.org/@wei-shi-2](https://www.alphaxiv.org/@wei-shi-2)  
> 73. SHAP-RM: Interpretable Reward Model Evaluation for Text — [https://www.researchgate.net/publication/403357392_SHAP-RM_Interpretable_Reward_Model_Evaluation_for_Text_Generation_Quality_Assessment_in_Role-Playing_Dialogue_Systems](https://www.researchgate.net/publication/403357392_SHAP-RM_Interpretable_Reward_Model_Evaluation_for_Text_Generation_Quality_Assessment_in_Role-Playing_Dialogue_Systems)  
> 74. Interpretable Rewards for Aligning Language Models - arXiv — [https://arxiv.org/html/2609.33086v1](https://arxiv.org/html/2609.33086v1)  
