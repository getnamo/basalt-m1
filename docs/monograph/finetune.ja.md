# **大規模ニューラルネットワークのファインチューニング手法の時系列進化（2018–2027）：分類体系、数理機構、ベンチマーク、およびプロトコル**

**著者：** Aleksei Boklag · **ライセンス：** テキスト [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)、コードリスト MIT · [basalt](https://github.com/goodmai/basalt) にて公開（2026年12月3日） · 第 II 部（[モノグラフ 1](evo.ja.md) の続編） · 課題集：issue [#1075](https://github.com/goodmai/basalt/issues/1075) · ロシア語原典から AI の支援により翻訳。[ロシア語版](finetune.ru.md)を正本とする。 · 言語：[Русский](finetune.ru.md) · [English](finetune.en.md) · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · **日本語** · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **序論**

2018年から2027年にかけての大規模ニューラルネットワークのファインチューニングの進化は、全モデルパラメータを更新する資源集約的な手法から、低次元部分空間、ハードウェアネイティブな4ビット行列、および確率的推論方策に対する精密適応への継続的な移行を体現している。この変化の主たる原動力は、基盤アーキテクチャ規模の指数関数的拡大——GPT-1 の 120M、GPT-2 の 1.5B から GPT-3 の 175B、さらには GPT-4 クラスモデルの推定 1.76T パラメータへ（Wang et al., 2025 のサーベイによる）——であり、これはアクセラレータの VRAM 容量やメモリ帯域幅の伸長を上回る速度で進行した。パラメータ効率的ファインチューニング（PEFT）手法は、全パラメータの 0.01–1% 未満のみを学習して言語・拡散・マルチモーダルモデルを専門タスクへ適応させ、VRAM 要件を 3–16 倍削減しつつ、しばしばフルファインチューニング（FFT）と同等以上の性能を実現することを可能にした。  
単一の分析報告の中で1,000本を超える個別論文を直接列挙することは現実的でないため、本研究の実証的基盤は2018–2026年の数千件の研究を横断する計量書誌学的断面、査読付きメタサーベイ、および一次文献の統合によって構築されている（2026年末時点に基づき、検証済みの産業トレンドを2027年へ外挿）。言語モデリングに関する年間学術論文総数は2020年の3,050本から2025年の96,922本へと急増し、LLM の適応と事実正確性に関する系統的レビュー（2021–2025）は IEEE Xplore・arXiv・ACM DL・ScienceDirect・SpringerLink から818本の一次論文を索引化している。また省エネルギー小型言語モデルの計量書誌解析（2021–2026）は2021年の3本から2024年の256本、2025年の735本への急伸を記録した。基礎論文である LoRA（Hu et al., 2021）は2026年までに Semantic Scholar で26,600件超の被引用数を獲得し、QLoRA（Dettmers et al., 2023）は約6,500件に達した（著者ら自身も単一の実証サイクル内で1,000モデル超を学習している）。*Nature Machine Intelligence*（Ding et al., 2023; 被引用1,387件）、*arXiv:2403.14608*（Han et al., 2024; 837件）、*Artificial Intelligence Review*（Wang et al., 2025; 100手法超）、*IEEE TPAMI*（Xu et al., 2026）、*TACL*（2026）、*Findings of EMNLP*（Ploner & Akbik, 2026）といった主要分類サーベイは、現代の PEFT における方法論的革新のおよそ70%を LoRA ファミリーの派生手法が占めることを確認している。  
ファインチューニングの全史は三つの技術的波に区分される。第1波（2018–2022）はパラメータ爆発問題を解決し、層別凍結解除やプラグイン型ボトルネックアダプタから、推論遅延ゼロの線形再パラメータ化（LoRA）および RLHF/PPO による人間選好アライメントへと進んだ。第2波（2023–2024）は4ビット量子化（QLoRA）、適応ランク割当て（AdaLoRA）、重みの大きさと方向への分解（DoRA）、スペクトル初期化（PiSSA、OLoRA）、勾配射影（GaLore）、さらに報酬モデルやクリティックの排除（DPO、ORPO、SimPO、GRPO）を通じて VRAM の壁とフルファインチューニングとの最適化ギャップを突破した。第3波（2025–2027）は重心を素朴な教師ありファインチューニング（SFT）から、推論のための検証可能報酬に基づく強化学習（RLVR：DeepSeek-R1、DAPO）、ハードウェアネイティブな4ビット学習（NVFP4、MXFP4）、マイクロアダプタの動的合成（MoE-LoRA、LoRA Soups）、KV キャッシュ圧縮との協調設計、そして重み更新を自動プロンプト進化（DSPy + GEPA）と組み合わせる厳格な経済的フィルタリングへと移行させた。

## **ファインチューニング手法の分類**

2023–2026年のメタサーベイにおいて、従来の PEFT の三分類（加法的・選択的・再パラメータ化手法）は七つの機能的クラスへと拡張され、勾配メモリ最適化、量子化認識学習、方策アライメント、およびアダプタ合成が追加された。

| アプローチクラス | 中核機構 | 代表手法 | 学習パラメータ比率 | 推論遅延 | 主なトレードオフ |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. フルファインチューニングと勾配射影** | 全重み $W \in \mathbb{R}^{d \times k}$ を直接、あるいは勾配とオプティマイザ状態の低ランク射影を介して更新 | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100%（フルランク更新） | ゼロ | 低ランク上限のない最大表現力を持つが、破滅的忘却のリスクが高い |
| **2. 加法的手法（モジュールおよびソフトプロンプト）** | 凍結ベースに新しい直列/並列層（「ボトルネック」）または学習可能な連続プレフィックスを挿入 | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0.02–6.0% | 20–60% 低下（(IA)³ を除く） | 高いモジュール性を持つが、推論遅延の増加とプレフィックスによるコンテキスト消費を招く |
| **3. 選択的・スパース手法** | 既存重みの狭い部分集合のみを凍結解除、あるいは空間・ウェーブレット領域でスパースマスクを学習 | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0.01–0.5% | ゼロ（加算後） | フルランク更新を形成可能（WaveFT）だが、スパース勾配はハードウェアでのベクトル化が難しい |
| **4. 再パラメータ化（LoRA ファミリー）** | 重み更新 $\Delta W$ を低ランク行列積、ノルム分解、またはスペクトル基底で近似 | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0.01–1.5% | ゼロ（$W_0 + \Delta W$ 統合後） | 品質と速度の最適バランス。学習率と対象モジュール選択（all-linear）への感度が高い |
| **5. 量子化認識ファインチューニング（Q-PEFT / FP4 QAT）** | ベースを2–4ビットで保持しオンザフライ逆量子化（NF4）またはネイティブ4ビット行列積（NVFP4/MXFP4）を実行 | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0.1–1.5%（QAT では 100%） | ゼロ（ネイティブ FP4 または QA-LoRA 時） | 最大 75–79% の VRAM 削減。ただし古典 QLoRA で16ビットアダプタを4ビットベースへ直接統合すると精度低下 |
| **6. 選好アライメントと RL 事後学習** | ペアワイズ選好、二値フィードバック、または決定的検証器（RLVR）上での方策最適化 | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | 全モデルまたは LoRA（$r = 1$ まで） | ゼロ | RL は暗記傾向のある SFT より複雑な推論へ良く汎化するが、エントロピー制御を要する |
| **7. 合成・マージ・プロンプト進化** | 独立したアダプタを重み空間で統合（マージ）、トークン単位ルーティング（MoE-LoRA）、または進化的命令コンパイル | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0%（マージ / GEPA）または小型ルータ | ゼロ〜最小 | タスク競合（「シーソー効果」）を緩和し、小規模データセットでは重み学習を代替し得る |

この分類の実務上の意義は、ニューラルネットワーク学習における三つの構造的ボトルネック——オプティマイザ状態の占有メモリ、逆伝播時のベース重みおよび活性化メモリ、そしてサービング遅延——によって規定されている。2019–2021年の初期研究では、学習パラメータ数の削減が GPU メモリの比例的削減と同一視されがちであった。しかし Lialin ら（2023）の大規模実証監査や Zhang ら（2023）の活性化解析が示したように、この関係は非線形である。ベースネットワークの99.5%の重みを凍結しても、アダプタを通じた逆伝播には中間活性化の保存が必要であり、凍結された65Bパラメータのベース自体も16ビット形式でおよそ 130 GB を占有する。これらのボトルネックを順次除去していく過程——まずオプティマイザ状態、次にベース重み保存、続いて活性化、最後に推論品質——こそが、本分野の時系列的発展の論理全体を規定した。

## **2018–2019：汎用転移学習と初期の加法的アダプタ**

### **2018：ULMFiT と安定な言語モデルファインチューニングの誕生**

2018年以前、自然言語処理（NLP）における転移学習は主としてネットワーク第1層の静的単語埋め込みの転移に限定されていた。**ULMFiT**（*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018）は、事前学習済み言語モデルを破滅的忘却なしにエンドツーエンドかつ安定に対象タスクへファインチューニングできることを実証した。著者らは3段階プロトコル（一般ドメイン事前学習 → ドメインテキスト言語モデルファインチューニング → 分類器ファインチューニング）を定式化し、標準実務となる三つのアルゴリズム技術を導入した：

> 1. **識別的ファインチューニング（Discriminative Fine-Tuning）。** 下位層が一般的な言語特徴を捉える一方、上位層がドメイン固有の意味を符号化するため、パラメータ $\theta$ を層 $\{\theta^1, \dots, \theta^L\}$ に分割し、学習率を幾何級数的に減衰させる：
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> 経験的に調整された除数 2.6 が下位層の基礎表現を劣化から保護する。  
> 2. **傾斜三角学習率（Slanted Triangular Learning Rates, STLR）。** 学習率 $\eta_t$ は全ステップ数 $T$ の割合 $\text{cut\_frac}$（通常 0.1）で線形上昇した後、最小対最大比 $\text{ratio}$（通常 32）に向けて滑らかに減衰する：
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> このスケジュールは現代のウォームアップ＋減衰型学習率スケジュールの標準を確立した。  
> 3. **段階的凍結解除（Gradual Unfreezing）。** 分類段階では最終層のみを凍結解除して学習を開始し、以後1エポックごとに下位層を1層ずつ凍結解除する。

6つのテキスト分類ベンチマークにおいて ULMFiT は誤り率を 18–24% 削減し（AG News では 23.7%）、わずか100件のラベル付き事例で100倍規模のデータセットからのスクラッチ学習と同等の品質を達成した。

### **2019：Houlsby 加法的アダプタ（ボトルネックアダプタ）**

産業界がトランスフォーマー（BERT、GPT-2）へ移行すると、フルファインチューニングはタスクごとに数ギガバイト級の独立した重みチェックポイントを生み出すことが問題となった。2019年、Neil Houlsby と共著者ら（ICML 2019）はトランスフォーマー向けの最初の体系的 PEFT 手法である **Adapter Tuning**（Houlsby アダプタ、*AdapterH*）を導入した。  
ネットワークの元重みはすべて凍結され、自己アテンション層および FFN サブ層の直後に残差接続を備えたコンパクトなボトルネックモジュールが挿入される：  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

ここで $W_{\text{down}} \in \mathbb{R}^{d \times r}$ は隠れ表現 $h \in \mathbb{R}^d$ を次元 $r \ll d$ へ圧縮し、$f(\cdot)$ は非線形活性化、$W_{\text{up}} \in \mathbb{R}^{r \times d}$ は次元を復元する。アダプタ重みをゼロ近傍で初期化することで、開始時にブロックがほぼ恒等写像として振る舞うことが保証される。パラメータの 0.1–6% のみを学習するだけで Houlsby アダプタはフルファインチューニングに匹敵した。より軽量な派生手法 **AdapterP**（Pfeiffer et al., 2020/2021）は FFN と LayerNorm の後にアダプタを1つだけ残した。しかしその後の比較解析により、このファミリーの二つの深刻な欠点が露呈した。モデル規模が拡大すると AdapterP は AdapterH に最大15ポイント遅れをとり、層の直列挿入は推論遅延を 20–60% 増加させたのである。

## **2020：スパース適応と低内在次元仮説**

2020年には、既存重みの選択的スパース更新と、適応空間圧縮の理論的正当化という二つの新潮流が現れた。**Diff Pruning**（Guo et al., ACL 2020/2021）では更新後の重みを $\theta = \theta_0 + \delta$ と書き、確率的マスクを介して差分ベクトル $\delta$ に $L_0$ ノルムの微分可能近似を課す：

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

学習後に変更されるパラメータは約 0.5% にすぎないが、学習自体には密マスクと全次元勾配（ベースパラメータ数の最大 200%）の保持が必要であり、実用普及が制約された。同年、Zhao ら（EMNLP 2020）は凍結言語モデル上で二値マスクを学習することで競合的性能を実証した。  
同年の理論的突破口となったのが、Aghajanyan らによる **「Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning」**（2020 / ACL 2021）である。Fastfood 変換により全重み空間 $\mathbb{R}^D$ へ射影される小型ベクトル $\theta^d \in \mathbb{R}^d$（$\theta^D = \theta_0^D + P(\theta^d)$ — Intrinsic SAID 方式）を最適化することで、著者らは内在次元 $d_{90}$（フルファインチューニング品質の90%に到達するのに必要な最小自由度）を測定した。RoBERTa-base（125M パラメータ）では $d_{90}$ はわずか 896 パラメータ（後続の LoRA の 0.3M に対して）であり、しかもモデルの事前学習規模が大きいほど下流タスクでの内在次元は*低く*なることが判明した。この法則は2021年の概念的突破へ直結した。

## **2021：LoRA 革命、選択的ファインチューニング、およびソフトプロンプト**

### **LoRA（Low-Rank Adaptation, Hu et al.）**

2021年6月、Microsoft Research の研究者らが **LoRA**（ICLR 2022）を発表し、パラメータ効率的ファインチューニングの基準標準となった。低内在次元仮説をトランスフォーマーの各線形行列 $W_0 \in \mathbb{R}^{d \times k}$ の*増分* $\Delta W$ へ移植し、LoRA は $W_0$ を凍結したうえで更新を $r \ll \min(d, k)$ なる二つの低ランク行列 $B \in \mathbb{R}^{d \times r}$ および $A \in \mathbb{R}^{r \times k}$ の積で表現する：

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

ここで $\alpha$ はスケーリングハイパーパラメータ（多くの場合 16/32 に固定、またはランクに比例して $\alpha = 2r$ と設定）であり、$r$ の変化に対する更新振幅を安定化させる。  
初期化は学習開始時にベースモデルと厳密に一致するよう設計されている。$A$ はランダムガウス雑音（Hugging Face PEFT ライブラリでは Kaiming 一様分布）で満たされ、$B$ は厳密にゼロで初期化されるため、ステップ 0 において $\Delta W = BA = 0$ となる。その最大の工学的利点は変換の線形性にある。学習完了後、アダプタは数学的にベース重みへ畳み込まれる：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

これにより**推論オーバーヘッドは完全にゼロ**となり、モデルは元のネットワークと厳密に同一の遅延で動作する。最適化ダイナミクスの観点では、アダプタ行列に対する勾配は次の形をとる：

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

小さな学習率 $\eta$ に対して1反復あたりの実効行列変化は $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$ で近似され、LoRA は数学的にベース層の全勾配に対する暗黙的圧縮器として機能する。  
GPT-3 175B において LoRA（$W_q, W_v$ 射影に $r = 4$）を適用した結果、学習パラメータ数は10,000分の1（4.7M、ベースの約 0.003–0.01%）へ激減し、学習 VRAM は3分の1（1.2 TB から 350 GB）に、チェックポイントサイズは 350 GB から 35 MB に縮小（100個の専門アダプタが 35 TB ではなく 354 GB に収まる）、学習速度も約25%向上した（V100 上のスループットが 32.5 から 43.1 tokens/s へ上昇）。同時に MNLI-matched ではフルファインチューニングの 89.5% に対し LoRA が 91.7% を記録した。

### **2021年の並行潮流：BitFit、Prefix/Prompt Tuning、Compacter、および FishMask**

同年、重みの行列分解を用いずに適応を実現する代替 PEFT 分岐が登場した。**BitFit**（Ben-Zaken et al., 2021 / ACL 2022）はバイアスベクトルのみ（全パラメータの約 0.05–0.1%）を凍結解除するだけで競合的な NLU 性能が得られることを示した。**Prefix-Tuning**（Li & Liang, 2021）は各アテンション層のキーとバリューに学習可能な連続プレフィックスベクトル $P_K, P_V \in \mathbb{R}^{l_p \times d}$ を前置し（$\text{Attn}(Q, [P_K; K], [P_V; V])$）、学習中の収束安定化に補助 MLP を用いた。**Prompt Tuning**（Lester et al., 2021）はこの着想をネットワーク入力のみの「ソフトトークン」（約 0.1% パラメータ）へ簡素化し、10B パラメータ以上でフルファインチューニングとの差が消失することを示した。**P-Tuning**（Liu et al.）は LSTM エンコーダを用いた柔軟なプロンプト配置を加えた。最後に、**Compacter**（Karimi Mahabadi et al., 2021）は超複素クロネッカー積によりアダプタを 0.05–0.07% パラメータまで圧縮し、**FishMask**（Sung et al., 2021）は対角フィッシャー情報行列近似を用いて最重要の 0.01–0.5% の重みを選択的に学習した。

## **2022：PEFT の統一、活性化スケーリング、および RLHF の誕生**

### **PEFT の統一視点、(IA)³、DyLoRA、およびテンソル積**

2022年、**Towards a Unified View of Parameter-Efficient Transfer Learning**（He et al., ICLR 2022）がアダプタ、Prefix-Tuning、LoRA を $h \leftarrow h + s \cdot \Delta h$ として隠れ状態を変更する共通の数理定式化へと統合した。ここから **MAM Adapter**（FFN のスケール付き並列アダプタとアテンションのプレフィックスの結合；0.5% パラメータ）や **UniPELT**（Mao et al., ACL 2022；LoRA・プレフィックス・アダプタのゲート付き統合；1.0% パラメータ）といったハイブリッドアーキテクチャが生まれたが、後続の独立検証では資源制約下での高いハイパーパラメータ感度が指摘された。  
同時に、三つの主要な代替パラメータ化機構が現れた。**(IA)³**（*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022）は行列アダプタを三つの学習ベクトル $l_k, l_v, l_{\text{ff}}$ による要素積スケーリングへと置き換えた：

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

わずか 0.02% のパラメータで (IA)³ は少数ショット PEFT がインコンテキスト学習を精度で上回りつつ推論コストを大幅に下げられることを実証した。**DyLoRA**（Valipour et al., 2022）は確率的ランク切り詰め（Nested Dropout に類似）を導入し、再実行なしに単一の $(A, B)$ ペアをランク範囲 $b \in [1, r_{\max}]$ にわたって同時学習した。さらなる代数的表現力は **LoHa**（低ランク因子のアダマール積）および **KronA**（クロネッカー積、0.07% パラメータ）によってもたらされた。

### **InstructGPT と RLHF/PPO の台頭**

2022年、ファインチューニングの目的そのものが劇的に転換した。OpenAI の **InstructGPT** 研究（Ouyang et al., 2022）は複雑なユーザ意図の追従には教師ありファインチューニング（SFT）単独では不十分であることを示し、3段階の **RLHF**（*Reinforcement Learning from Human Feedback*）パイプラインを確立した：

> 1. **教師ありファインチューニング（SFT）：** 専門家のデモンストレーション上で基盤方策 $\pi_{\text{SFT}}$ を獲得する。  
> 2. **報酬モデル学習：** 人間が順位付けした応答ペア $(y_w \succ y_l \mid x)$ 上で Bradley–Terry モデルの下に $r_\phi(x, y)$ を学習する：
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **PPO による方策最適化（PPO-ptx）：** $\pi_{\text{ref}} = \pi_{\text{SFT}}$ からの乖離を抑える KL ペナルティ（報酬ハッキング防止）および事前学習勾配の混合を加えて予測報酬を最大化する：
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

その効果は劇的であり、人間の評価者はアライメント済みの 1.3B InstructGPT の出力を 175B ベース GPT-3 より好んだ。しかし、4つの巨大モデル（方策・参照モデル・報酬モデル・クリティック）をメモリに同時保持する必要性と PPO の不安定性が、2023–2025年の簡素化ラッシュの引き金となった。

## **2023：量子化（QLoRA）、適応ランク（AdaLoRA）、長文脈、DPO、およびアダプタマージ**

オープンな LLaMA 重みの公開に続き、2023年は適応ランク予算配分、単一 GPU での4ビット学習、文脈長拡張、クリティック不要の選好アライメント、およびアダプタマージという五つの戦線で同時に突破口が開かれた。

### **AdaLoRA：適応ランク予算配分（Zhang et al., ICLR 2023）**

標準 LoRA は、適応への寄与度がモジュールごとに大きく異なるにもかかわらず、すべての層と行列 $(W_q, W_k, W_v, W_o, \text{MLP})$ に同一の固定ランク $r$ を割り当てる。**AdaLoRA**（Zhang et al., 2023）は毎ステップ高コストな厳密 SVD を計算することなく特異値分解（SVD）を模倣する形で更新をパラメータ化する：

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

ここで $P \in \mathbb{R}^{d_1 \times r}$ と $Q \in \mathbb{R}^{r \times d_2}$ は左・右特異ベクトルを表し、$\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ は特異値の対角行列である。直交性は損失関数のペナルティによって強制される：

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

各三つ組 $(P_{*, i}, \lambda_i, Q_{i, *})$ の重要度は重みと勾配の積 $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$ で評価される。確率的ノイズを抑制するため、指数平滑化された感度 $\bar{I}^{(t)}$ と不確実性推定 $U^{(t)}$ が導入される：

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

得られる要素スコア $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ を三つ組ごとに集約する。高めの初期ランク $r_{\text{init}}$ から開始し、大域スケジューラが「冗長な」層で重要度の低い $\lambda_i$ を段階的にゼロ化し、予算を重要な FFN ブロックや上位アテンション層へ再配分する。DeBERTaV3-base（GLUE）において AdaLoRA（1.27M パラメータ）は平均 89.46% を達成し、LoRA（1.33M）の 88.50% およびフルファインチューニングの 88.25% を上回り、0.1% 未満のパラメータ予算では SQuAD 2.0 で F1 +1.2% を記録した。

### **QLoRA：ファインチューニングの4ビット民主化（Dettmers et al., NeurIPS 2023）**

LoRA はオプティマイザ状態のメモリを大幅に削減したものの、ベースモデル自体を BF16 で読み込むことが依然として最大の障壁であった。**QLoRA**（Dettmers et al., 2023年5月）は65Bモデルのファインチューニングに必要な VRAM を 780 GB 超から 48 GB 未満へ引き下げ、16ビット学習の品質を損なうことなく単一 GPU 学習を実現した。QLoRA は三つの革新に支えられている：

> 1. **4ビット NormalFloat（NF4）。** 正規分布する重み $\mathcal{N}(0, \sigma^2)$ に対する情報理論的に最適な4ビットデータ型。一様な INT4 とは異なり、NF4 の16個の量子化水準は標準正規分布の分位点（負の7水準、厳密な 0、正の8水準を $[-1, 1]$ に正規化）から構築され、ゼロ近傍に解像度を集中させる：
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> 算出された16個の NF4 水準：[-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]。  
> 2. **二重量子化（Double Quantization, DQ）。** ブロックサイズ 64 のブロック単位量子化では、FP32 スケーリング定数 $c_2^{\text{FP32}}$ が1パラメータあたり $32 / 64 = 0.500$ ビットを消費する。このスケーリング定数自体を256ブロック単位で第2水準定数 $c_1^{\text{FP32}}$ とともに8ビット FP8 へ再量子化することで、オーバーヘッドを $8/64 + 32/(64 \cdot 256) \approx 0.127$ ビット/パラメータへ削減し、1パラメータあたり 0.373 ビット（65Bモデルで約 3.03 GB）の純節約を得る。  
> 3. **ページドオプティマイザ（Paged Optimizers）。** CUDA Unified Memory を利用し、活性化スパイク時（長系列での勾配チェックポインティング時）に AdamW オプティマイザ状態を自動的にシステム RAM へ退避し、オプティマイザ更新時に VRAM へ戻す。

順伝播・逆伝播の間、重みは NF4 から計算用データ型 BF16 へオンザフライで逆量子化され、重み勾配は16ビットアダプタ $L_1, L_2$ に対してのみ計算される：

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

LLaMA 7B–65B（Alpaca および FLAN v2）の 5-shot MMLU 平均で NF4+DQ を用いる QLoRA は 53.1% を達成し（BF16 の 53.0%、FP4 の 52.2% と比較）、ファインチューニングされた **Guanaco 65B** モデルは単一 GPU 24時間で Vicuna 評価において ChatGPT 品質の 99.3% に到達した。  
古典 QLoRA の重大な制約として残ったのは、16ビットアダプタを4ビットベースへ直接統合する際の精度劣化（マージには BF16 ベースの再読み込みが必要）と、初期量子化誤差 $W - q_N(W)$ による2ビットモードでの発散であった。2023年後半、これに対し二つの特化解法が登場した。**LoftQ**（Li et al., 2023年10月 / ICLR 2024）は学習前に残差量子化と SVD アダプタ初期化を反復交替する：

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

DeBERTaV3-base の2ビット NF2 モードで LoftQ は MNLI において +8ポイント超の利得（QLoRA の 76.5–79.9% に対し 87.3–88.0%）をもたらし、QLoRA が発散した CoLA でも安定収束した（59.1–60.5）。一方 **QA-LoRA**（Xu et al., 2023 / ICLR 2024）はアダプタ次元を量子化グループに整合させ、FP16 に戻すことなく量子化空間のまま直接重みを統合できるようにした。

### **2023年のその他の主要革新：活性化、圧縮、長文脈、DPO、およびマージ**

QLoRA・AdaLoRA と並行して、研究者は他の五つの構造的ボトルネックを解消した。**LoRA-FA（Frozen-A）**（Zhang et al., 2023年8月）は*活性化*メモリに対処した。ランダム初期化された行列 $A$ を凍結し $B$ のみを学習することで、逆伝播（$\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$）に必要な保存対象を16ビットで $8 b s r L$ バイトの圧縮射影 $XA \in \mathbb{R}^{b \times s \times r}$ のみに限定し、LLaMA2-7B のピーク VRAM を 55.6 GB から 42.3 GB へ削減した（最大 1.4 倍節減）。**VeRA**（Kopiczko et al., 2023年10月 / ICLR 2024）は全層共通のランダム行列 $A, B$（単一シードから再構築）を凍結し、二つの対角スケーリングベクトル $d, b$ のみを学習対象とした：

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

これによりパラメータ数は $2 L_{\text{tuned}} d_{\text{model}} r$ から $L_{\text{tuned}}(d_{\text{model}} + r)$ へ激減し、アダプタファイルは 10–100 倍縮小された（数百キロバイト程度）。**rsLoRA**（Kalajdzievski, 2023年11月）は $\alpha / r$ 係数をランク安定化倍率 $\alpha / \sqrt{r}$ に置き換えることで高ランク（$r \ge 64$）での勾配消失を解消し：

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

アダプタ容量の上方スケーリングを有効化した。  
コンテキスト長拡張問題には **LongLoRA**（Chen et al., 2023年9月 / ICLR 2024）が取り組んだ。$O(n^2)$ の学習計算量を回避するため、ヘッドを半分に分割し後半のトークンをグループサイズの半分だけシフトしてグループ内局所アテンションを計算する（Swin Transformer に類似）**shifted sparse attention（$\text{S}^2\text{-Attn}$）**を導入し、エンドツーエンドの情報流を維持した。推論時には標準のフルアテンション（FlashAttention-2 互換）へ戻す。特筆すべきは、著者らが埋め込み層（<2% パラメータ）と正規化層（≤0.004%）の凍結解除の必要性を突き止めた点である。65,536トークンにおいてアテンションの FLOPs 比率は 72.2% から 39.4% へ低下し、単一 8×A100 ノード上で LLaMA2-7B の文脈長が 100,000 トークンまで拡張された（PG-19 パープレキシティは通常 LoRA の 2.98–3.73 に対し 2.48–2.50）。  
アライメント領域では **DPO**（*Direct Preference Optimization*, Rafailov et al., 2023年5月）が報酬モデルと PPO ループの双方を排除するパラダイム転換を起こした。KL 正則化付き報酬最大化から最適方策の閉形式解が導かれる：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

これを Bradley–Terry モデルに代入すると分配関数 $Z(x)$ が相殺され、ペア $(y_w, y_l)$ 上の直接的な分類損失が得られる：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

集約された産業界の再現報告によれば、DPO は約10分の1の計算コストで MT-Bench において PPO の 0.3 ポイント以内に迫る品質を達成する。  
最後に、ノイズ干渉や符号競合なしに独立学習済みモデル・アダプタを統合するため、**TIES-Merging**（Yadav et al., NeurIPS 2023）と **DARE**（Yu et al., 2023）が導入された。タスクベクトル $\tau_t = \theta_t - \theta_{\text{init}}$ 上で TIES-Merging は3段階を実行する：(1) **Trim**——上位 $k\%$ を残し最小振幅パラメータをゼロ化（$\hat{\tau}_t$ を得る）；(2) **Elect Sign**——総振幅に基づき支配的符号を選択 $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$；(3) **Disjoint Merge**——選ばれた符号に一致する非ゼロの $\hat{\tau}_t^p$ のみを平均化し最終重み $\theta_m = \theta_{\text{init}} + \lambda \tau_m$ を得る。**DARE**（*Drop And REscale*）はまず差分重みの割合 $p$ をランダムに脱落させ残りを $\frac{1}{1-p}$ 倍にリスケールすることで期待値を保ちつつ衝突を緩和する（**DARE-TIES** ハイブリッドは MergeKit および PEFT の標準となった）。

## **2024：重み分解（DoRA）、スペクトル初期化（PiSSA/OLoRA）、勾配射影（GaLore）、およびクリティック不要 RL**

2024年の中心課題は、PEFT とフルファインチューニングの学習ダイナミクス差の解消、数理的根拠のある初期化による収束高速化、コンシューマ GPU 上でのフルランク最適化、そして重いクリティックモデルの撤廃となった。

### **DoRA：大きさと方向への重み分解（Liu et al., ICML 2024 Oral）**

**DoRA**（*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral — 採択率 1.5%）において NVIDIA Research は、LoRA とフルファインチューニングのダイナミクス乖離の根本原因を突き止めた。重み行列 $W \in \mathbb{R}^{d \times k}$ を大きさベクトル $m \in \mathbb{R}^{1 \times k}$ と方向成分 $V \in \mathbb{R}^{d \times k}$ に分解したところ、フルファインチューニングでは大きさと方向の更新が**負の相関**（ノルムを大きく変えずに方向を微細に回転できる）を示すのに対し、古典 LoRA では**正の相関**に縛られ精密調整の精度が制約されることを解明したのである。  
DoRA はこれら二つの自由度を明示的に分離する：

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

ここで $\|\cdot\|_c$ は列ごとの $L_2$ ベクトルノルムであり、$m$ は $\|W_0\|_c$ で初期化されて直接学習され（パラメータ増加はわずか約 0.01%）、LoRA は方向シフトのみを担う。分母ノルムを通る逆伝播グラフによるメモリ過負荷を防ぐため、$C = \|V'\|_c$ は勾配グラフから切り離される（gradient detachment）が、精度劣化は無視できる水準にとどまる。学習後 $W'$ は単一行列へ畳み込まれ、推論遅延はゼロである。  
8つの常識推論ベンチマークにおいて DoRA は LLaMA ファミリー全体で LoRA を上回った。LLaMA-7B で +3.7ポイント（78.4% 対 74.7%）、LLaMA-13B で +1.0ポイント（81.5% 対 80.5%）、LLaMA2-7B で +2.1ポイント（79.7% 対 77.6%）、LLaMA3-8B で +4.4ポイント（85.2% 対 80.8%）である。利得は超低ランクで特に顕著であり、$r = 4$ で LoRA の 39.49% に対し DoRA は 61.89% を維持し、$r = 8$ では 40.74% に対し 77.96% に達する。DoRA を4ビットベース量子化と結合した **QDoRA** は制約ハードウェア上で QLoRA を凌駕した。

### **LoRA+：学習率の非対称性（Hayou et al., ICML 2024）**

無限幅理論（$\mu\text{P}$、Tensor Programs；Hayou et al., 2024年2月）の下での LoRA 解析は、$A \in \mathbb{R}^{r \times n}$ と $B \in \mathbb{R}^{n \times r}$ の転置形状のため、単一学習率 $\eta_A = \eta_B$ が幅広ネットワークで準最適な特徴学習ダイナミクスしか生まないことを示した。$n \to \infty$ で $\Theta(1)$ の特徴更新を維持するには非対称スケーリングが必要である：

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

実務上、固定倍率 $\lambda > 1$（典型的な LLM 構成では約 16）を選ぶことで、追加のメモリ・計算コストゼロで収束を最大2倍高速化し、精度を 1–2% 改善できる。

### **スペクトル初期化と代替基底：PiSSA、OLoRA、EVA、IR-QLoRA、および FourierFT**

2024年、複数の論文が $(A, B)$ のランダム初期化をベース行列や活性化の構造分解に置き換えることで収束が劇的に加速することを同時に実証した。**PiSSA**（*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024）は $W = U \Sigma V^\top$ の高速 SVD を実行し、上位 $r$ 個の特異成分を学習可能な行列 $B, A$ に配置し、「尾部」を凍結残差 $W^{\text{res}}$ に残す：

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

この方式は第1ステップからベース重みの主方向を適応させる。4ビット版 **QPiSSA** では残差 $W^{\text{res}}$ が NF4 に量子化されるため、量子化誤差が平均 19–20%（LLaMA-3-70B のキー射影では最大 49%）削減され、LLaMA-3-70B の GSM8K 精度を 81.73%（QLoRA）から 86.05% へ引き上げた。近縁手法 **OLoRA**（Büyükakyüz, 2024年6月）は SVD を高速な thin QR 分解 $W = QR$（$B = Q_{[:, :r]}$、$A = R_{[:r, :]}$、$W_{\text{res}} = W - sBA$）で置き換え、最小限の初回初期化コストで勾配条件付けを改善した。  
2024年の量子化認識適応では LoftQ・QA-LoRA に加え、低ランクアダプタとともにエントロピーと重み分布統計量を保存して4ビット量子化の情報損失を最小化する **IR-QLoRA**（Qin et al., 2024）が際立った。データ依存初期化は **EVA**（Paischer et al., 2024 — 入力活性化の SVD と寄与率によるランク配分）および **CorDA**（Yang et al., 2024 — 適応加速モード IPM と知識保持モード KPM）によって進展した。行列積の枠外では、**FourierFT**（Gao et al., ICML 2024 — スパースな 2D-DFT 係数を学習し、LLaMA2-7B で 33.5M ではなく 0.064M パラメータで LoRA を凌駕）および **RED**（*Representation Editing* — 隠れベクトルの直接スケーリング・シフト $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$）が非行列的な道を切り開いた。

### **GaLore と Q-GaLore：勾配射影によるフルランク学習（Zhao et al., ICML 2024）**

**GaLore**（*Gradient Low-Rank Projection*, Zhao et al., 2024年3月）は低ランク近似を重みから*勾配*へ移し、勾配行列 $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$（$m \le n$）が学習過程で低ランク化することを示した。$T$ ステップごとに勾配の SVD で直交射影行列 $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ を計算し、コンパクトな $\mathbb{R}^{r \times n}$ 空間で Adam モーメント $(M_t, V_t)$ を維持して更新ステップを全重み空間へ逆射影する：

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

部分空間 $P_t$ が周期的に切り替わるため、$W$ への累積更新はフルランクを保つ。重みとオプティマイザ状態の総メモリは LoRA の $(mn + 3mr + 3nr)$ に対し $(mn + mr + 2nr)$ である。8ビット Adam と層別重み更新を組み合わせた **8-bit GaLore** は、C4 上の LLaMA-7B 事前学習 VRAM を 58 GB から 22.0 GB へ削減し（総メモリ −63.3%、オプティマイザメモリ −82.5%）、単一のコンシューマ GPU RTX 4090（24 GB）上で20Bトークンにわたり検証パープレキシティ約 14.6–15 のフルランク 7B 学習を実現した。量子化後継の **Q-GaLore**（INT4 射影と層別ランク適応）は単一 RTX 4060 Ti（16 GB）上で LLaMA-7B をスクラッチから学習した。

### **クリティック不要 RL と参照不要アライメント：GRPO、RLOO、ORPO、SimPO、および KTO**

2024年には高コストな PPO-RLHF 方式からの組織的離脱が二方向で進行した。オンライン RL では **DeepSeekMath**（Shao et al., 2024年2月）がクリティックモデルを完全に撤廃して GPU メモリを約 40% 節約する **GRPO**（*Group Relative Policy Optimization*）を導入した。各プロンプト $q$ に対して旧方策 $\pi_{\theta_{\text{old}}}$ から報酬 $\{r_1, \dots, r_G\}$ を持つ $G$ 個の出力グループ $\{o_1, \dots, o_G\}$ をサンプリングし、応答 $o_i$ の全トークンのアドバンテージをグループ内標準化で定義する：

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

GRPO 目的関数は PPO のクリップ代理目的関数と、サンプルされたトークン上の非負不偏 KL ダイバージェンス推定量を組み合わせる：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

ここで $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ かつ $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ である。関連手法 **RLOO**（*REINFORCE Leave-One-Out*, Ahmadian et al., 2024）は他の $G-1$ 本のロールアウトを用いた一個抜きベースライン $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$ でアドバンテージを推定する。  
オフラインアライメントでは、参照モデル $\pi_{\text{ref}}$ の保持を不要にしつつ DPO の長さバイアスを緩和する三手法が登場した。**ORPO**（Hong et al., EMNLP 2024）はオッズ比 $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$ を介して SFT とアライメントを単一損失へ融合した：

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$（7B）は単一ステージで AlpacaEval 2.0 12.20%、MT-Bench 7.32 に達した。**SimPO**（Meng et al., NeurIPS 2024）は暗黙報酬を目標マージン $\gamma > 0$ 付きの*長さ正規化*対数確率として定義した：

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Gemma-2-9B-it において単一の SimPO 反復は、より簡潔な応答を保ったまま AlpacaEval 2.0 の長さ制御勝率を 51.1% から 74.6% へ押し上げた。並行して **KTO**（Ethayarajh et al., 2024）は Kahneman–Tversky のプロスペクト理論を適用し、ペア化されていない二値信号（「良い」/「悪い」）からの学習を可能にした。

### **スキル合成：LoRA Soups（CAT）と MoE-LoRA**

マルチタスク学習の「シーソー効果」を克服するため、2024年にはモジュラー型アダプタ合成が前景化した。**LoRA Soups**（Prabhakar et al., 2024年10月）は層ごとの学習可能連結 **CAT**（$\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$）を導入し、アダプタを凍結したまま較正スライス（学習集合の 5%）上で1エポックだけ係数 $\alpha_i^{(\ell)}$ を適合させることで交差干渉 $B_i A_j$ を排除した。もっとも著者らは、実験が2スキルの二項合成に限られたこと、また3種類のプロンプト形式頑健性テストでは古典的データ混合（DATA-MIX）が依然マージ手法を上回ったことを制約として明記している。動的分岐では **MoELoRA** および **HydraLoRA**（Tian et al., 2024）が共有圧縮行列 $A$ と学習可能ルータで切り替える複数の専門展開行列 $B_i$ を組み合わせた。

## **2025：RLVR 推論の時代（DeepSeek-R1、DAPO）、「後悔なき LoRA」、およびプロンプト進化（GEPA）**

2025年、主として学習セットのパターンを暗記する模倣的 SFT から、推論能力の汎化を駆動する検証可能報酬強化学習（**RLVR**）への移行が決定的となった。

### **DeepSeek-R1 と DAPO：大規模 RL ファインチューニングの安定化**

2025年1月に公開された **DeepSeek-R1**（arXiv:2501.12948）は、決定的検証器（数式検証、コード単体テスト、形式スキーマ検証）を用いた GRPO の適用によって AIME 数学オリンピック精度を 15.6% から 71.0% へ引き上げ、自己検証や中間結論の修正を創発させることを実証した。  
Qwen2.5-32B でのオープン再現では、素朴な GRPO は DeepSeek-R1-Zero-Qwen-32B の 47 点に対して AIME 2024 で 30 点の天井に突き当たった。2025年3月、ByteDance Seed と清華大学は四つの失敗原因を特定し厳密な修正を与える **DAPO**（*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025）を発表した：

> 1. **非対称クリッピング（Clip-Higher）。** 対称な $\varepsilon = 0.2$ の下では確率 0.9 の高確信トークンが 1.08 まで上がり得る（上限に当たらない）一方、確率 0.01 の稀な探索トークンは 0.012 でクリップされエントロピー崩壊を引き起こす。上限・下限を $\varepsilon_{\text{low}} = 0.2$ と $\varepsilon_{\text{high}} = 0.28$ に分離することで生成エントロピーを 0.4 付近に維持し探索多様性を保つ。  
> 2. **動的サンプリング（Dynamic Sampling）。** グループ内 $G$ 個の応答がすべて正解またはすべて不正解の場合、報酬分散がゼロ（$\hat{A}_{i,t} = 0$）となり勾配が消失する。DAPO は全グループが非退化条件を満たすまでバッチを再サンプリングする：
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **トークン水準損失（Token-Level Loss）。** GRPO のように各応答内で平均（$\frac{1}{|o_i|}$）してからグループ平均（$\frac{1}{G}$）をとると、長い推論連鎖のトークン重みが薄まり誤答の冗長化を助長する。DAPO はグループ内全トークンにわたり均等に平均化し KL ペナルティを無効化する：
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **ソフト過長報酬シェーピング（Soft Overlong Reward Shaping）。** 上限 $L_{\max}$ で生成を強制打ち切りして報酬 $-1$ を与えると勾配ノイズが混入する。線形バッファ帯域 $L_{\text{cache}}$ を導入する（実験では $L_{\max} = 20\,480$、$L_{\text{cache}} = 4\,096$）：
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

これらを順次有効化することで Qwen2.5-32B の AIME 2024 スコアは 30 点から 50 点へ上昇し（DeepSeek-R1-Zero-Qwen-32B の 47 点を半分の学習ステップで凌駕）、ただし分析者は原論文のアブレーションがシード間分散推定なしの単一ベンチマーク・単一ベースモデルであった点を指摘している。それでも2026年までに `loss_type="dapo"` は Hugging Face TRL の `GRPOTrainer` におけるデフォルトとなった。

### **「LoRA Without Regret」（Schulman & Thinking Machines Lab, 2025年9月）**

2024年の「LoRA Learns Less and Forgets Less」（Biderman et al.）は、数学やコーディング（FFT が 10–100 倍高いランクの摂動を引き起こす領域）で LoRA がフルファインチューニングに遅れをとることを報告していた。しかし2025年9月、John Schulman と Thinking Machines Lab による **「LoRA Without Regret」** は事後学習時代に向けてその定説を書き換えた。数学ベンチマーク（MATH、GSM8K）上の GRPO において、**ランク $r = 1$ の LoRA** でさえフルファインチューニングとパリティを達成したのである。独立再現（Orchestra Research ブログ、2025年末–2026年1月）では、ランク 1 LoRA がステップ 50 で 56% 精度に達し（52% 付近で安定）フォーマット遵守率 100% を維持したのに対し、フルファインチューニングは高学習率で 0% に崩壊し、低学習率でもピーク 43.8% から 33.3% へ劣化した。実践上の決定レシピは、アテンション層のみの適応から**全線形層**（MLP を含む `target_modules="all-linear"`）＋高めの学習率への移行であった。NVIDIA NeMo の技術事例によれば、2025年12月に Mind Lab チームは 64 基の H800 GPU 上で LoRA 付き GRPO を 1T パラメータモデルへスケールさせた。

### **高ランクアダプタ、システム協調設計、およびプロンプト進化（GEPA）**

2025年にはさらに三つの技術ベクトルが形を成した。第一に、パラメータ肥大なしに低ランク上限を超える手法である。**HiRA**（Huang et al., ICLR 2025）は要素積（アダマール積）で高ランク更新を生成し LLaMA2-7B で 81.42% を記録（DoRA の 79.69%、LoRA の 77.61% を凌駕）。**RoRA**（2025）はランク $r = 128$ まで勾配を安定化させ LLaMA3-8B を 87.3% へ引き上げ、剪定済み Sheared-LLaMA-1.3B で LoRA を +5.7ポイント上回った。**ElaLoRA**（Chang et al., 2025）は剪定と動的ランク拡張を組み合わせ、**LoRAM**（NeurIPS 2025 Spotlight）は PiSSA の高コストな SVD を決定的な離散サイン変換（DST）基底に置き換えた。  
第二に、システムおよびアルゴリズム最適化である。**LoRAFusion**（2025年9月）は LoRA 向けのパイプライン並列とカーネル融合を最適化し、**QRPO**（NeurIPS 2025）は絶対報酬上の学習を解析的分配関数 $Z_q(x) = \beta(\exp(1/\beta) - 1)$ を持つオフライン回帰へ再定式化し、**LoRA on the Go（LoGo）**（2025年11月）は活性化ノルムとエントロピーを用いて学習不要で動的な $\text{top-}k$ アダプタ選択をオンザフライで実現した。第三に、ノンパラメトリック適応の突破口として、**GEPA**（*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026）が失敗トレース上の自然言語内省とパレート候補選択を統合し、マルチホップ課題（HotpotQA、HoVer、PUPA）において最大35分の1のロールアウト数で GRPO を 6–19ポイント（最大 20%）上回った。

## **2026–2027：ネイティブ FP4（NVFP4/MXFP4）、KV キャッシュ協調設計、経済的フィルタリング、およびローカルファインチューニング**

2026年末から2027年にかけて、ファインチューニングは数値表現、アテンションカーネル、KV キャッシュ管理、プロンプトコンパイルが協調設計された垂直統合型のハードウェア–ソフトウェアスタックへと成熟した。

### **ネイティブ4ビット形式：NVFP4 対 MXFP4 および配備整合 QAT/QAD**

2025–2027年の決定的ハードウェア転換は、QLoRA のソフトウェア逆量子化（NF4 → BF16）を NVIDIA Blackwell（B200/B300）、NVIDIA Rubin（ベンダー仕様では NVFP4 で学習最大 35 PFLOPS・推論最大 50 PFLOPS、288 GB HBM4 公称帯域最大 22 TB/s・初期ロットの業界推定約 20 TB/s；2026年後半よりハイパースケーラ出荷、2027年に一般クラウド提供）、および AMD Instinct MI355X / MI455X（432 GB HBM4）上の**ネイティブ W4A4 演算**へ置き換えたことである。  
両業界形式とも各要素を4ビット E2M1（符号1ビット、指数2ビット、仮数1ビット——厳密に16水準 $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$）で符号化し、ブロック単位スケーリング粒度で差別化される：

> * **NVFP4（NVIDIA）：** 16重みあたり1個の8ビット E4M3 スケールに加え大域 FP32 スケールを持つ2階層方式：$Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$、実効 4 + 8/16 = 4.50 ビット/重み。ベンダーベンチマーク（B300 上の NVIDIA Transformer Engine、5B モデル形状）によれば、NVFP4 は BF16 比で学習フルステップを 2.03 倍（純粋 GEMM 乗算を 3.55 倍）高速化する。  
> * **MXFP4（Open Compute Project / AMD / OpenAI）：** 32重みブロックあたり1個の2のべき乗 E8M0 スケール（$\hat{W}_i = 2^{p_b} \cdot C_i$）を用いる単一階層方式——4 + 8/32 = 4.25 ビット/重み。MXFP4 は OpenAI のオープン MoE モデル gpt-oss-120b（総計 117B、活性 5.1B）のエキスパートを 80 GB VRAM に収めるための量子化形式として採用された。AMD の MLPerf Training v6.1 提出結果（MI355X、ALTO レシピと FlyDSL カーネル）では、凍結ベース重みをロード時に一度だけ MXFP4 量子化し、LoRA 分岐を **GEMM カーネルエピローグ**内で直接実行することで中間 HBM 書き込みを排除し、Llama 3.1 8B 学習を 1.19 倍高速化（86.84 分から 72.94 分）した。

4ビット重み・活性化の配備時精度低下を埋めるため、2026年には **配備整合（Deployment-Aligned）QAT/QAD/QARL**（**QATFactory** フレームワーク、2026）が登場した。ターゲットの NVFP4/MXFP4/`Q4_K` 演算をエミュレートすることで、ネイティブ FP4 テンソルコアを持たない H100 上でも量子化認識蒸留（QAD）および RL（QARL）を可能にし、vLLM・SGLang・llama.cpp へ直接エクスポートできる。Qwen3.5-9B 上で QAD は平均精度を NVFP4 で 65.4%（最良 PTQ）から 68.9% へ、MXFP4 で 56.4% から 66.0% へ引き上げ、NVFP4 QARL は BF16 RL＋PTQ に対し +2.7ポイント精度と 1.23 倍の高速化を達成した（もっとも著者らは、ランク 16 LoRA はメモリを 2.9 倍削減するものの全パラメータ QAD との差を完全には埋めない点も指摘している）。量子化誤差低減では **FlipQuant**（2026）が FourOverSix の 13.3% に対し NVFP4 と BF16 のパープレキシティ差を 42.5% 縮小した。

### **表現力強化型 PEFT の新波と2026年の学術論争**

2026年の研究は低ランク制約そのものを積極的に再検証した。**WaveFT** および **SHiRA**（ICLR 2026）は更新のウェーブレット領域（$\Delta W = \mathcal{W}^{-1}(C)$）におけるランダムな $p$ 個のスパース座標を学習し、証明された漸近補題——$c_n \to \infty$ のとき $p = n(\ln n + c_n)$ 個の非ゼロ要素を持つランダムスパース $n \times n$ 行列は確率1に収束しつつ**フルランク**となる——に立脚して加算後の推論遅延ゼロを実現した。**LR-LoRA**（2026）はシフト sinc 基底上の学習可能な非線形性 $\phi(BA)$ を積 $BA$ へ直接適用し（ステップあたりオーバーヘッドわずか 0.5–1.0%、マージ後推論 0%）、LLaMA3-8B（170k）で 88.22% を達成した（ElaLoRA 87.05%、AdaLoRA 85.88%、LoRA 85.24%）。*Findings of EMNLP 2026* のサーベイ（Ploner & Akbik）は可変ランク手法を四つのクラス（成長・剪定・再配分・事前配分）へ整理し、**GDPO**（2026年1月）は多目的 RL 安定化のため異種報酬の分離正規化を導入した。  
この複雑化競争に対する重要な反作用となったのが、2026年5月の批判論文 **「Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning」** である。著者らは LoRA の学習率への極端な感度を実証し、丁寧なハイパーパラメータ調整を行えば素の LoRA が大半の新規派生手法と同等以上の性能を出すことを示した。IJSRT（2026）のレビューも同様に、論文発表速度に対してベンチマーク標準化が遅れていると警鐘を鳴らした。2027年に向けた冷静な実務上の結論は明快である。適切に調整された all-linear LoRA/DoRA をベースラインとし、特殊派生手法は検証スコアの頭打ちが実証された場合にのみ導入すべきである。

### **超長文脈、KV キャッシュ協調設計、および経済的フィルタリング（2026–2027）**

100K–1M トークンの文脈では、活性化メモリと KV キャッシュが支配的制約となった。産業報告によれば、FP8 RL を備えた Unsloth の2026年3月リリースは単一 H100（80 GB）上で Qwen3-8B の 110K 文脈 GRPO を、単一 B200（192 GB）上で gpt-oss の最大 380K トークン QLoRA を可能にした。PEFT と KV キャッシュ圧縮（KVzip、ChunkKV、DynSplit-KV）の交差点ではハイブリッドアーキテクチャが生まれた。**PatchKV**（2026）はプリフィル時に MLP 重みへ解析的文脈パッチを当てることで積極的 KV キャッシュ圧縮の損失を補償し（SCBench で 170K トークンまで検証）、**Multi-LoRA Shared-A KV Caching**（2026）は共有圧縮行列 $A$ を通じて異なるアダプタを持つマルチエージェント系が単一 KV キャッシュを共有することを可能にした。SGLang（2026年Q1ロードマップ）や FastLibra といったエンジンは（MoE 層を含む）LoRA アダプタ切り替えと KV キャッシュブロック管理を統合した。  
並行して PEFT の適用領域は厳しい経済的フィルタリングを経た。新しい事実を LoRA で重みに注入する用途は RAG とエージェントツールへほぼ移行した（48件の反事実編集実験で即時再索引 RAG が 95.8%、ツール使用エージェントが 91.7% 精度）。その一方で、2026年の二つの独立データセットがプロンプト進化と重みファインチューニングの厳密な境界線を画定した：

> * **小型モデルによる狭域タスク（Qwen3 0.6B–4B）：** 17タスク統制ベンチマーク（OpenReview, 2026）は、インコンテキスト学習（ICL）が 25–50 事例で飽和するのに対し、約 50 ラベル事例を超えると統合済み LoRA が精度と総所有コスト（$C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$）の双方で ICL および（思考連鎖なしの）GEPA を上回り、テキスト編集や PII マスキングで最大 +66.6ポイントの利得をもたらすことを示した。同様に Highlighter.ai（2025）の閉領域分類器での産業研究では、プロンプト制御フロンティアモデルの 31% に対しファインチューニング済み Qwen2.5-7B が 88% 精度に達した。  
> * **多段階エージェントタスクと中規模トラフィック：** 業界推計（LLM-Stats, 2026）によれば、プロバイダのプレフィックスキャッシングにより独自ファインチューニングの損益分岐点は 1日 10,000 リクエストから 50,000–100,000 リクエストへ上昇した。その結果、2026–2027年の標準はハイブリッド **BetterTogether** カスケードとなった。すなわち、宣言的 DSPy シグネチャ → GEPA/MIPROv2 プロンプト進化（または線形内省 NPO）→ プレフィックスキャッシング → 小型モデル（3B–14B）への蒸留/SFT → RLVR（GRPO/DAPO）→ 更新重み上でのプロンプト再最適化（+2–5ポイント、さらに離散・連続同時最適化の **MetaTuner 2026** は段階的 BetterTogether を追加で 10–17% 上回る）である。NVIDIA NeMo の導入事例がこの経済性を裏づけている。CodeRabbit（2026年8月）はランク 8 LoRA SFT＋GRPO を3時間未満・\$100 未満で学習しコードレビュールータの一致率を 75.8% から 80.7% へ引き上げつつ推論コストを半減させ、Atlassian（2026年11月）は Nemotron 3 Nano 4B をファインチューニング（1×H200 で SFT+DPO 5時間）してモデレーション F1 を 0.66 から 0.81 へ高め遅延を 740 ms から 350 ms へ短縮した。

### **オンデバイスおよび連合 PEFT**

2026年の単体コンシューマ GPU 小売価格の急騰（2026年10月のハードウェアレビューによれば、定価 \$1,999 の RTX 5090 が米国で \$4,300 から取引）は、ローカルファインチューニングの**ユニファイドメモリ**システムへの移行を加速させた。M5 Ultra 搭載 Apple Mac Studio（最大 512 GB、1.2 TB/s）、NVIDIA DGX Spark、および Ryzen AI Max+ 395 ミニ PC（各 128 GB、273 および 256 GB/s）である。**Apple MLX**（`mlx_lm.lora`）は4ビットチェックポイント上での LoRA・DoRA・自動 QLoRA をネイティブサポートし、外部クラウドへデータを送信することなく個人用アダプタをローカル学習できる。分散・医療環境では、タスク間不均一性の下で表現を階層分離する **Per-FedLoRA** やプライバシー保護医療適応向けの二重 LoRA 分岐 **FedMed-LoRA** といった連合 PEFT プロトコルがこの流れを補完している。

## **Appendix A：ベンチマーク総括表**

以下に、一次学術論文および再現比較（2021–2026）から収集した検証済み実証数値をまとめる。ダッシュ（「—」）は原表プロトコルに当該指標が含まれていなかったことを示す。

### **Table A1. 自然言語理解（GLUE）：DeBERTaV3-base および RoBERTa-base**

*出典：DeBERTaV3-base 上の AdaLoRA / IncreLoRA / PRILoRA / PiSSA プロトコル（3–5回実行の平均）；RoBERTa-base 上の GaLore 対 LoRA 比較。CoLA はマシューズ相関係数、STS-B はピアソン/スピアマン相関係数、その他すべては正解率（%）を報告。*

| ベースモデル | 手法 | パラメータ / メモリ | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | 平均 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Full Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | 同等規模 | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Full Fine-Tuning | 747M (メモリ) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (メモリ) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (メモリ) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (メモリ) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (メモリ) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Table A2. GPT-3 175B 規模、QLoRA（4ビット）、および極限2ビット量子化（LoftQ）**

*出典：GPT-3 175B；QLoRA 5-shot MMLU（Alpaca および FLAN v2 上の LLaMA 7B–65B 平均）；DeBERTaV3-base 上の2ビット NF2 LoftQ 対 QLoRA。*

| 実験とモデル | 手法 | 学習パラメータ / ビット幅 | 主要指標 1 | 主要指標 2 | 主要指標 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Full Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +推論遅延 |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB（チェックポイント 35 MB）** |
| **LLaMA 7B–65B** (平均 MMLU) | LoRA (BF16 ベース) | 16-bit ベース | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (平均 MMLU) | QLoRA (FP4 ベース) | 4-bit FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (平均 MMLU) | **QLoRA (NF4 + DQ)** | **4.127 bits/重み** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: ChatGPT 比 99.3%** |
| **DeBERTaV3-base** (2-bit NF2) | Full Fine-Tuning | 16-bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-bit NF2) | QLoRA ($r = 16 / r = 32$) | 2-bit NF2 | MNLI-m: 76.5 / 79.9 | CoLA: 発散 (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-bit NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-bit NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Table A3. LLaMA ファミリーにおける常識推論ベンチマーク（8データセット）**

*出典：DoRA、RoRA の統一 170K Commonsense Reasoning プロトコル、および SeMi-LoRA（IJCAI 2026）による LLaMA2-7B 拡張比較。*

| モデル | 手法 | パラメータ | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | 平均 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT**（参照） | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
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

### **Table A4. 2024–2026 ベンチマーク：数学（GSM8K / AIME 2024）、非線形アダプタ（LR-LoRA）、およびネイティブ4ビット（NVFP4 / MXFP4）**

*出典：PiSSA / QPiSSA；LR-LoRA；DAPO；QATFactory（NVFP4 / MXFP4）。*

| カテゴリとモデル | 比較手法 | 主要結果（正解率, %） |
| :---- | :---- | :---- |
| **数学 GSM8K（LLaMA-3-70B、4ビット）** | QLoRA 対 **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%**（+4.32ポイント、量子化誤差 −20%） |
| **数学 GSM8K（Gemma-7B、BF16）** | LoRA 対 **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%**（+3.25ポイント） |
| **数学 GSM8K（LLaMA-2-7B、4ビット PiSSA 比較）** | QLoRA 対 LoftQ 対 **PiSSA** | QLoRA: **39.80%**、LoftQ: **40.71%**、PiSSA: **49.13%** |
| **数学オリンピック AIME 2024（Qwen2.5-32B）** | 素朴 GRPO 対 **DAPO** 対 R1-Zero | GRPO: **30%**、+Filter: **36%**、+Clip-Higher: **38%**、+SoftLen: **41%**、+TokenLoss: **42%**、**Full DAPO: 50%**（DeepSeek-R1-Zero 参照: **47%**） |
| **ランク学習（LLaMA3-8B、15K / 170K）** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**、LoRA: **83.09 / 85.24**、AdaLoRA: **83.50 / 85.88**、ElaLoRA: **84.55 / 87.05**、**LR-LoRA: 85.99 / 88.22** |
| **ランク学習（Phi-3-8B、15K / 170K）** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**、LoRA: **80.34 / 84.96**、AdaLoRA: **81.45 / 85.35**、ElaLoRA: **82.55 / 86.20**、**LR-LoRA: 83.90 / 87.30** |
| **ネイティブ4ビット NVFP4（Qwen3.5-9B、平均ベンチマーク）** | 最良 PTQ 対 **QAD（QATFactory）** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%**（+3.5ポイント） |
| **ネイティブ4ビット MXFP4（Qwen3.5-9B、平均ベンチマーク）** | 最良 PTQ 対 **QAD（QATFactory）** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%**（+9.6ポイント） |

### **Table A5. メモリフットプリント（VRAM）と計算効率**

*出典：静的 VRAM 算出（重み＋勾配＋混合精度 AdamW 状態）；LLaMA-7B GaLore；LongLoRA；B300 上の NVIDIA Transformer Engine ベンダーベンチマーク；AMD MLPerf Training v6.1 提出結果（MI355X）。*

| 構成と規模 | 手法 | メモリ（VRAM） | 速度 / 高速化 | 備考 |
| :---- | :---- | :---- | :---- | :---- |
| **7B モデル**（静的メモリ、活性化除く） | Full FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | 活性化込みで QLoRA 8B は 10–12 GB に収まる（RTX 3090/4090） |
| **70B モデル**（静的メモリ、活性化除く） | Full FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | 1× A100/H100 80 GB または 1× 48 GB（65B）に収まる |
| **LLaMA-7B 事前学習 C4**（バッチ 256 トークン） | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | 1× RTX 4090 でフルランク | 総 VRAM −63.3%、オプティマイザ状態 −82.5% |
| **LLaMA2-7B 長文脈**（32K–65K トークン） | Vanilla LoRA / **LongLoRA（$\text{S}^2\text{-Attn}$）** | 25.6–69.8 GB（FFT は OOM） | 時間：5.2–52.4 h（対 39.8–92.5 h） | 65K でアテンション FLOPs 比率が 72.2% から 39.4% へ低下 |
| **NVIDIA B300（5B GEMM）**, Transformer Engine | BF16 / FP8（delayed）/ **NVFP4** | 4.50 bits/重み（NVFP4） | **1.00× / 1.61× / 2.03×**（ステップ） | 純粋 NVFP4 GEMM は **3.55×** に到達（ベンダー計測） |
| **AMD MI355X（Llama 3.1 8B）**, MLPerf v6.1 | v6.0 ベースライン / **MXFP4 + FlyDSL LoRA エピローグ** | 4.25 bits/重み（MXFP4） | **86.84 → 72.94 分（1.19×）** | 凍結重みは1回量子化；アダプタを GEMM に融合 |

```mermaid
flowchart LR
    W1["第1波 (2018–2022): パラメータ圧縮と RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["第2波 (2023–2024): VRAM の壁・スペクトル・DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["第3波 (2025–2027): RLVR・ネイティブ FP4・協調設計 — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Appendix B：ファインチューニングプロトコルの Python コードリスト**

以下に、PyTorch による純粋な行列演算から、2025–2026年の現行プロダクションスタック（Hugging Face PEFT、TRL、DSPy、および Apple MLX）に至る中核アルゴリズムプロトコルの再現可能な実装を示す。

### **Listing B1. PyTorch における LoRA、rsLoRA、PiSSA、OLoRA、DoRA、および AdaLoRA の数理コア**

本モジュールは、DoRA のノルム勾配切り離し（`detach()`）、PiSSA スペクトル初期化 / OLoRA QR 初期化、および AdaLoRA 直交性正則化を含む2021–2024年章の主要方程式を再現する。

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

### **Listing B2. Hugging Face PEFT における QDoRA / rsLoRA / LoRA+ および AdaLoRA のプロダクションプロトコル**

現行標準（`all-linear`＋二重量子化付き4ビット NF4＋DoRA/rsLoRA＋非対称 LoRA+ オプティマイザ、さらに必須の `update_and_allocate` 呼び出しを伴う AdaLoRA 構成）の実装。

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

### **Listing B3. GaLore 低ランク勾配射影プロトコル（PyTorch）**

GaLore アルゴリズムの層別実装：勾配 SVD による直交射影行列 $P_t$ の周期的更新と、圧縮空間 $\mathbb{R}^{r \times n}$ 内での Adam モーメント $(M_t, V_t)$ 更新。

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

### **Listing B4. LoRA を用いた GRPO / DAPO による RLVR 推論ファインチューニング（Hugging Face TRL）**

2025–2026年の現行事後学習プロトコル：トークン水準の `dapo` 損失、非対称 Clip-Higher クリッピング、および全線形層への低ランクアダプタを備えた検証可能報酬上のクリティック不要 RL。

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

### **Listing B5. アダプタ合成：DARE + TIES-Merging プロトコル（PyTorch + PEFT）**

確率的 DARE ドロップを伴う3段階符号競合解消アルゴリズム（Trim → Elect Sign → Disjoint Merge）の実装と、`add_weighted_adapter` のプロダクション呼び出し例。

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

### **Listing B6. 2026–2027年ハイブリッドスタック：プロンプト進化（`dspy.GEPA`）とローカルファインチューニング（`mlx_lm.lora`）**

最終プロトコルは2026–2027年の二重ループ標準を反映している。まずパレート内省によるノンパラメトリック命令コンパイルを行い、プライベートなローカル適応が必要な場合に Apple Silicon（MLX）上で4ビット DoRA を実行する。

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

## **Appendix C：`basalt` におけるファインチューニング手法のサポートマトリクス**

本付録は、本モノグラフで扱ったファインチューニング機構およびプロトコル（2018–2027）を、2026年12月3日時点の `basalt`（`main`、`v0.14.0+`）の実装状況へ対応づける。ステータス「**対応済み**」は、登録された CLI コマンド、フラグ、REST ルート、`QuantizationTarget` ターゲット、または実重みを用いる MCP ツールから到達可能な機構にのみ付与し、CLI/トレーナー未配線の内部スキャフォールディング、部分カバレッジ、または保留中の実験フラグは「**一部対応**」とする。

第2モノグラフの課題集におけるこれら各行のチェックリストは issue [#1075](https://github.com/goodmai/basalt/issues/1075) で追跡されている（第1モノグラフの課題集 [#816](https://github.com/goodmai/basalt/issues/816) と並行）。

### 1. 古典的転移学習、選択的手法、および PEFT 再パラメータ化（2018–2026）

| 手法 / 機構 | 章（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| ULMFiT（識別的学習率、STLR、段階的凍結解除） | 2018 | 未対応 | `basalt` トレーナーは層別スケジュールによる全モデル学習ではなく、PEFT アダプタまたはスパース語彙行を学習する。 |
| 加法的アダプタ（AdapterH / AdapterP、MAM、UniPELT） | 2019, 2022 | 未対応 | 直列・並列ボトルネックアダプタは未実装（代わりに推論遅延ゼロのアダプタを使用）。 |
| 選択的・スパース適応（Diff Pruning、BitFit、FishMask、SHiRA、WaveFT） | 2020–2026 | 一部対応 | 個別の埋め込み行および `lm_head` 行のスパースファインチューニングを実装（[`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift)、[`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift)、[#981](https://github.com/goodmai/basalt/issues/981)、[#984](https://github.com/goodmai/basalt/pull/984)）；Diff Pruning / FishMask マスクおよび WaveFT ウェーブレットは未実装。 |
| Prefix-Tuning、Prompt Tuning、P-Tuning、および (IA)³ | 2021–2022 | 未対応 | 学習可能な連続プレフィックスおよび活性化スケーリングベクトル $l_k, l_v, l_{\text{ff}}$ は未実装。 |
| LoRA および rsLoRA（＋ *「LoRA Without Regret」* レシピ） | 2021, 2023, 2025; B1, B2 | 対応済み | `--adapter`（[#179](https://github.com/goodmai/basalt/issues/179)）、`--lora-alpha` および `--rslora`（[`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift)、[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)、[#1132](https://github.com/goodmai/basalt/issues/1132)）、`basalt models train --dataset`（[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)）、`basalt models distill`（[`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)）、`basalt compose train`（[`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)）、MCP `train_experts` / `adapter_apply`、`use_rslora` 付き PEFT インポート（[`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)）、および変換時マージ（[`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)）。 |
| DoRA（大きさと方向への分解） | 2024; B1, B2, B6 | 対応済み | 学習・サービング・変換/マージの完全パリティ（`--adapter-method dora`、`1e-8` フロア付き FP32 `DoRALinear` / `QDoRALinear`、ゼロ逆量子化代数ノルム、NVFP4 `globalScale` 保持、および [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift) の `restorable(_:)`、[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)、[`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)、[`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift)、[`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift)、[#1075](https://github.com/goodmai/basalt/issues/1075)、[#1132](https://github.com/goodmai/basalt/issues/1132)）。 |
| AdaLoRA（SVD 三つ組と動的ランク予算） | 2023; B1, B2 | 対応済み | 全トレーナーへ配線された完全 AdaLoRA 学習スケジュール（Zhang et al. に準拠した平滑化重要度・不確実性 $\bar{I}^{(t)} \cdot U^{(t)}$、活性ランクスケーリング $s \cdot r_{\text{init}} / r_{\text{active}}$、設定可能な `orthRegWeight`・`tinit`/`tfinal`/`deltaT`；[`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift)、[`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift)、[`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift)、[`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)）、さらに [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) および [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) での PEFT `ADALORA` インポート（`lora_E`、`ranknum`、`rank_pattern`、`alpha_pattern`）（[#617](https://github.com/goodmai/basalt/issues/617)、[#1133](https://github.com/goodmai/basalt/issues/1133)）。 |
| Compacter（PHM）および OFT（直交適応） | 2021–2024 | 対応済み | `--adapter-method phm \| oft` により完全対応（[`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift)、[`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift)、[`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift)、[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)）。 |
| スペクトルおよび QR 初期化（PiSSA、OLoRA、EVA、CorDA、LoRAM） | 2024–2025; B1 | 対応済み | `--adapter-init` および `--spectral-export compensated \| svd-compressed \| residual-base` による LoRA/DoRA 向けのランダム化 SVD（`pissa`、`--svd-niter`）、直交 QR（`olora`）、活性化 SVD＋ランク再配分（`eva`、`--eva-samples`、`--eva-redistribute-ranks`）、文脈指向 CorDA（$d_{\text{in}} > 4096$ 向け低ランク Woodbury と `--corda-protected-prompts` を備えた `corda-ipm`・`corda-kpm`）、および DST-II（`loram`、`--loram-energy-select`）（[`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)、[`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift)、[`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift)、[`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift)、[`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift)、[`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift)、[#1133](https://github.com/goodmai/basalt/issues/1133)）；サービングおよび `basalt models convert` において `--assume-residual-base` と `quant_aligned_init` をサポート。 |
| 代替低ランク・非線形基底（VeRA、FourierFT、HiRA、RoRA、LR-LoRA、RED） | 2023–2026 | 未対応 | 凍結ランダム基底（VeRA）、2D-DFT（FourierFT）、アダマール積（HiRA）、および非線形 LR-LoRA は未実装。 |
| LoRA+（非対称ステップ $\eta_B = \lambda \eta_A$） | 2024; B2 | 対応済み | CLI/MCP/Compose v2 横断で完全配線（`--lora-plus-ratio`、`loraPlusRatio`、`lora_plus_ratio`、[`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift)、[`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)）、[`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) での AdamW・Muon・MuonClip・SOAP 全般の完全チェックポイント/再開と [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ガード付き（[#1132](https://github.com/goodmai/basalt/issues/1132)）。 |
| GaLore および Q-GaLore（低ランク勾配射影） | 2024; B3 | 未対応 | Listing B3 形式の SVD 勾配射影 $P_t^\top G_t$ と圧縮 Adam モーメントは未実装。 |
| 行列アダプタオプティマイザ：Muon、MuonClip、および SOAP | 2024–2025 | 対応済み | `--optimizer muon \| muonclip \| soap`（[`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift)、[`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift)、[`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift)、[`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift)、[#846](https://github.com/goodmai/basalt/pull/846)、[#853](https://github.com/goodmai/basalt/pull/853)、[#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)）。 |

### 2. 量子化認識ファインチューニング、ネイティブ FP4、および品質監査（2023–2026）

| 手法 / 機構 | 章（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| QLoRA / NF4（量子化ベース上のアダプタおよび4ビット NormalFloat） | 2023; B2 | 対応済み | 4ビット・`mxfp4`・`nvfp4` ベース上でのアダプタ学習・実行（[#675](https://github.com/goodmai/basalt/issues/675)、[#746](https://github.com/goodmai/basalt/issues/746)）、ネイティブ `nf4:32\|64\|128` カーネル（[`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift)、[`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift)、[#357](https://github.com/goodmai/basalt/issues/357)、[#874](https://github.com/goodmai/basalt/pull/874)）、`--quantized-base-bits`（`QuantizedLRPolicy`）；アダプタマージは密デコード経由で実行（[`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)）。 |
| LoftQ、QA-LoRA、QPiSSA、IR-QLoRA | 2023–2024 | 対応済み | `--quant-recipe loftq \| qpissa \| ir-qlora` および `--adapter-init loftq \| qpissa \| ir-qlora` によるストリーミング残差初期化（[`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift)、[`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift)、[`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift)、[`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)）、グループ単位ゼロ逆量子化 QA-LoRA マージ（`--adapter-method qalora`、[`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift)、[`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)）、IR-QLoRA の IRC（[`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)）、および [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) の `--initial-adapter` と `quant_aligned_init` による残差アダプタ読み込み（[#1131](https://github.com/goodmai/basalt/issues/1131)）。 |
| PV-Tuning（量子化後のコードおよびスケール最適化） | 2024 | 対応済み | [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift)、[`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift)、および [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) における `--pv-tune`、`--pv-preset fast\|balanced\|thorough`、`--pv-teacher`（[#410](https://github.com/goodmai/basalt/issues/410)）。 |
| MACaQ（ブロック単位アダマール変換＋Flip-Refinement） | 2025–2026 | 対応済み | ターゲット `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`、`--experimental-macaq`、および `--experimental-macaq-refine`（[`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift)、[`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift)、[`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift)、[#535](https://github.com/goodmai/basalt/issues/535)）。 |
| QAT / QAD / QARL（STE 疑似量子化と配備整合学習） | 2024–2026 | 一部対応 | STE エミュレータ [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift)（`fakeQuantize`、`qatStep`、[#616](https://github.com/goodmai/basalt/issues/616)）および学習済み QAT チェックポイント（例：Gemma 4 QAT）のサービングは動作するが、変換時の `--qat-refine` は現在拒否される（[`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift) の `unwiredOptions`、[#616](https://github.com/goodmai/basalt/issues/616)）。 |
| ネイティブ4ビット：NVFP4 および MXFP4 | 2025–2026 | 対応済み | [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)、[`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift)、[`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift)、REST `/v1/models/convert*`、[`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift) への `nvfp4`/`mxfp4` 完全統合、無損失 NVIDIA ModelOpt NVFP4 インポート（[`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift)、[#677](https://github.com/goodmai/basalt/issues/677)）、および `nvfp4`/`mxfp4` 上の LoRA（[#675](https://github.com/goodmai/basalt/issues/675)）。Blackwell/MI355X 上のハードウェア W4A4 学習は Apple Silicon の対象外。 |
| e-means（コードブックと埋め込み向けの EMA ミニバッチ k-means） | 2026 | 一部対応 | 中核アルゴリズムを `basalt emeans`（[`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift)、[`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift)、[#836](https://github.com/goodmai/basalt/issues/836)）および [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift)（[#1045](https://github.com/goodmai/basalt/pull/1045)）に実装；MACaQ 統合（[#929](https://github.com/goodmai/basalt/issues/929)）、LeJEPA 連携（[#930](https://github.com/goodmai/basalt/issues/930)）、クラスタヘッド（[#937](https://github.com/goodmai/basalt/issues/937)）は進行中。 |
| Quality Suite（BF16 参照に対する KL ダイバージェンス、top-1、PPL） | 2026 | 対応済み | `basalt models quality <pack> --reference <file>`（[`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift)、[`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift)、[#958](https://github.com/goodmai/basalt/issues/958)、[#969](https://github.com/goodmai/basalt/pull/969)）。 |

### 3. 選好アライメント、蒸留、および RL 事後学習（2022–2026）

| 手法 / 機構 | 章（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| PPO 付き RLHF（報酬モデル＋PPO-ptx クリティック） | 2022 | 対応済み | コンパクトな共有バックボーントレーナー（`RewardHeadTrainer`、`PPOTrainer`、[`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)）：凍結最終隠れ状態抽出器、Bradley–Terry `reward_head`、GAE 付きクリップ代理目的＋`value_head` クリティック、Schulman KL クランプ `[-20, 20]`、および `ppo-ptx` NLL アンカー（`--ppo`、`--ppo-reward-pairs`、`--ppo-reward-head`、`--ppo-ptx-dataset`、[#1135](https://github.com/goodmai/basalt/issues/1135)）。 |
| DPO および ADPO | 2023 | 対応済み | エントロピー崩壊ガード（`--max-sharpening-tax`、`--min-entropy`）付き `basalt models train --dpo-pairs` によるオフライン DPO（[`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift)、[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)、[`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift)、[#822](https://github.com/goodmai/basalt/issues/822)、[#840](https://github.com/goodmai/basalt/pull/840)）、および MCP `train_experts` 経由のセグメント化 ADPO＋EMA（[`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)）。 |
| GRPO / DAPO および RLVR | 2024–2025; B4 | 対応済み | `basalt models train --grpo` / `--dapo`（[`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift)、[`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift)、[`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift)、[`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift)、[`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift)、[`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift)、[#822](https://github.com/goodmai/basalt/issues/822)、[#1091](https://github.com/goodmai/basalt/pull/1091)、[#1134](https://github.com/goodmai/basalt/issues/1134)）が Clip-Higher、`DynamicPromptPool`、トークン水準 `loss_type="dapo"`、過長シェーピング、および決定的検証器（`arithmetic`、`math`、`chess`、`draughts100`、`rubik`、オフライン `@sha256:` `code`）を実装。 |
| ORPO、SimPO、KTO、RLOO、および GDPO | 2024–2026 | 対応済み | [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) における参照不要損失（`ORPO`、`SimPO`）および非ペア `KTO`（[#1092](https://github.com/goodmai/basalt/pull/1092)、`--kto-z0-ema-decay`、`--entropy-check-every`、2段階 SFT→SimPO `beta=2.0`、[#1135](https://github.com/goodmai/basalt/issues/1135)）；[`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) における `RLOO` およびマルチチャネル `GDPO` 正規化アドバンテージ（`--grpo-advantage rloo\|gdpo`、[#1134](https://github.com/goodmai/basalt/issues/1134)）。 |
| 知識および推論蒸留（Sequence KD および On-Policy Reverse KL） | 2025 | 対応済み | `/v1/score` 経由の `--include-reasoning`、`--filter verify`、および `--on-policy` を備えた `basalt models distill`（[`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)、[`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)、[#393](https://github.com/goodmai/basalt/issues/393)、[#394](https://github.com/goodmai/basalt/issues/394)）。 |

### 4. 合成、重み手術、KV 協調設計、およびプロンプト進化（2023–2027）

| 手法 / 機構 | 章（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| DARE + TIES-Merging、LoRA Soups（CAT）、および MoE-LoRA | 2023–2025; B5 | 対応済み | `basalt models compose`（`block-stack`、`task-arithmetic`、`ties`、`dare-linear`、`dare-ties`、`cat`、`--moe-shared-a`/`--moe-dataset` 付き `moe`）、`--adapter-method moe-lora` 学習/サービングと `--moe-fuse-mean` 変換、REST `POST /v1/models/compose`、MCP `adapter_compose` および `train_experts`；[`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift)、[`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift)、[`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift)、[`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift)、[`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift)、[`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift)（[#1136](https://github.com/goodmai/basalt/issues/1136)）。 |
| Self-Rewriting（勾配不要の重み自己編集） | 2026 | 対応済み | 実験的 v1/v2 エンジン（`basalt selfedit --experimental-self-rewrite`、MCP `selfedit_start`/`selfedit_status`、[`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift)、[`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift)、[`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift)、`--accept-edit`；[#676](https://github.com/goodmai/basalt/issues/676)、[#770](https://github.com/goodmai/basalt/issues/770)）；Protocol 2、Session-8 オペランド、文脈圧縮、および WSC/DKE ブリッジは [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074) で追跡中。 |
| Audit / Heal Vocab（未学習トークン行の修復） | 2026 | 対応済み | `basalt models audit-vocab`（[`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)）、`basalt models heal-vocab`（[`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)）、および [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift)（[#981](https://github.com/goodmai/basalt/issues/981)、[#984](https://github.com/goodmai/basalt/pull/984)）。 |
| BasaltWSC & BasaltDKE（重み空間コンパイラ `.bwst` および `.bwse` 編集） | 2026 | 未対応 | アーキテクチャエピック [#1029](https://github.com/goodmai/basalt/issues/1029)（[#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)）および統合 [#1074](https://github.com/goodmai/basalt/issues/1074)；`Sources/` にはまだコードなし。 |
| KV キャッシュ協調設計：LongLoRA（$\text{S}^2\text{-Attn}$）、PatchKV、Multi-LoRA Shared-A KV | 2023–2026 | 未対応 | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)、[`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift)、および分離アダプタ名前空間（[`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)）は対応済みだが、PatchKV の解析的重みパッチや複数 LoRA 間の KV 共有は未実装。 |
| プロンプト進化と BetterTogether カスケード（DSPy + GEPA、`Harness²`、`evolve`） | 2025–2027; B6 | 一部対応 | ネイティブの `dspy.GEPA` パレート最適化器は未内蔵；ローカル最適化器 [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift)（`Sources/BasaltHarness/`、[#90](https://github.com/goodmai/basalt/issues/90)）および外部 `sb-ai-lab/evolution` ループ用エンジンフック（[#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)、PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)）を実装。 |
| ローカルおよび連合ファインチューニング（Apple MLX、DiLoCo / ZeRO-2 / Per-FedLoRA） | 2024–2027; B6 | 一部対応 | Apple Silicon MLX 上の量子化ベース向けローカルアダプタ学習は `basalt` および `mlx_lm.lora` で完全対応；[`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) と [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift)（[#564](https://github.com/goodmai/basalt/issues/564)）は CLI/サーバ未配線、Per-FedLoRA / FedMed-LoRA は未実装。 |

### 5. Wave 12–17 & `v0.18.0` 量子化パレート、MACaQ、アップサイクリング、アーティファクト来歴、および実重みパリティ（2026–2027）

| 手法 / 機構 | 章（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| Apple Silicon 量子化パレートおよび外れ値較正（Waves 12–17） | 2026; #1214 | 対応済み | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift)（`QuantizationParetoAnalyzer`、`vm_stat` 上の Zero-Swap Watchdog）、[`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift)（`QuantizationPolicyEngine`）、[`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift)、[apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md)、および [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift)（[#1214](https://github.com/goodmai/basalt/issues/1214)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| `.bslt` RFC-001 コンテナとロックファイル来歴（`BSL-301`..`BSL-303`） | 2026; RFC-001 | 対応済み | 16 KiB アライン `.bslt` アーティファクトパッケージングとゼロコピー mmap（`--container bslt`、[`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift)、[`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift)、[`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift)、[RFC-001](../rfc/RFC-001.md)）に加え `basalt lock` / `basalt explain`（[`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift)、[`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)、[#1225](https://github.com/goodmai/basalt/issues/1225)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| Wave 12–17 モデル・量子化パリティ（`Qwen4` MACaQ/MTP/PLE、`Gemma 4`、`Inkling 2`、`GigaChat4`、`Granite Docling V2`、`Unlimited-SVG`） | 2026 | 対応済み | `Qwen4` MACaQ＋融合 Metal プリミティブ（[`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift)、[`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift)、`#1205`、`#1232`）、`Gemma 4`（`CellGemmaQuantizationGuard`、`MedGemma2RuntimeAdapter`、PV-MACaQ 3.2 bpw）、`Inkling 2` P1–P3（`#650`）、`GigaChat4`（`#894`）、`GraniteDocling` V2（`granite_docling_v2`）、および `DeepSeek-VL2`＋`Unlimited-SVG`（`SVGStreamSanityHarness`、`#1235`、`#1239`）。 |
| 適応ランタイムと動的トポロジー計画（`BSL-101..402`） | 2026–2027 | 対応済み | 量子化・適応済み UMA 予算を強制する `BSL-101`（`TensorTopologyScanner`、`ArchitectureIntrospector`、`BSL-401` エキゾチック IR）、`BSL-103`（`UMACapacityPlanner`、`MemoryGovernor`）、`BSL-201`（`DynamicGraphAssembler`、`LazyWeightStore`）、および `BSL-202`（`AdaptiveKVScheduler`）（[#1217](https://github.com/goodmai/basalt/issues/1217)、[#1235](https://github.com/goodmai/basalt/pull/1235)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| `MACaQ` 融合 Metal フリップカーネルと 3D MoE / W4A4–W4A8 実重み量子化（`v0.18.0`） | 2026 | 対応済み | 融合 Metal フリップカーネル、スケール不変受容、E2M1 タイブレーキング、3D MoE MACaQ GGUF 逆変換、`screenMXFP4`、DiT BF16 `preScale`、および W4A4/W4A8 フォールバック（[`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift)、[`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift)、[#1281](https://github.com/goodmai/basalt/pull/1281)、[#1282](https://github.com/goodmai/basalt/pull/1282)）。 |
| `PHOTON` Qwen3 QK-Norm アップサイクリングと `TS Solver v3 95%` 検証可能習熟（`v0.18.0`） | 2026 | 対応済み | `L=1` `recGen`・スパースキャッシュ往復・U-Net 層順・ブリッジ初期化を備えた Qwen3 から `PHOTON` への任意 QK-Norm アップサイクリング（[`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift)、[`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift)、[#1273](https://github.com/goodmai/basalt/pull/1273)、[#1280](https://github.com/goodmai/basalt/pull/1280)）、ならびに **TS Solver v3 95%**（7バケット 95.00% 習熟 `ckpt-95`、[`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift)、[#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。 |
| `v0.18.0` 実重みマルチモーダル完了および `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | 対応済み | `Ideogram-4.6-dev`、`LTX-2.5`（48L DiT＋3D VAE）、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B` の実重み対応完了、さらに `Qwen4-35B-A3B` PromptCache 再利用と `Model X-Ray (Glass-Box)`（`xray` / `glassbox`）`ForwardProbe`（[`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift)、[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)、[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1258](https://github.com/goodmai/basalt/issues/1258)、[#1260](https://github.com/goodmai/basalt/issues/1260)、[#1284](https://github.com/goodmai/basalt/issues/1284)、[#1287](https://github.com/goodmai/basalt/pull/1287)、[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |

**合計（Waves 12–17 & `v0.18.0` 時点更新、2026-12-11）：40行 — 対応済み 28、一部対応 5、未対応 7。**

## **参考文献**

参考文献一覧には、本モノグラフ本文が依拠する **141件の一次文献**（2018–2027年の学術論文、系統的サーベイ、テクニカルレポート、オープンリポジトリ）を収録している：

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
