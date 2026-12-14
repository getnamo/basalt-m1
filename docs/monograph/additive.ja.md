# **分析サーベイ：特徴量相互作用と加法モデルによる機械学習の解釈可能性（2006–2027）**

**著者：** Aleksei Boklag · **ライセンス：** テキスト [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja) · [basalt](https://github.com/goodmai/basalt) にて公開（2026年12月7日） · 第 III 部（[モノグラフ 1](evo.ja.md) および [モノグラフ 2](finetune.ja.md) とのシリーズ） · 課題集：issue [#1175](https://github.com/goodmai/basalt/issues/1175) · ロシア語原典から AI の支援により翻訳。[ロシア語版](additive.ru.md)を正本とする。 · 言語：[Русский](additive.ru.md) · [English](additive.en.md) · [Français](additive.fr.md) · [Español](additive.es.md) · [中文](additive.zh.md) · [العربية](additive.ar.md) · **日本語** · [Bahasa Indonesia](additive.id.md) · [Kiswahili](additive.sw.md)

2006年から2027年にかけて、解釈可能な機械学習（interpretable machine learning）は、断片的なヒューリスティクスの集合から、従来は別個に発展してきた二つの潮流を結びつける統一的な数学理論へと進化した。すなわち、協力ゲーム理論および感度解析に由来する*事後説明可能性*（*post-hoc* XAI）と、ノンパラメトリック統計学および一般化加法モデル（GAM）に遡る*本質的に解釈可能なモデリング*（*glass-box* IML）である。2006–2015年にはこれら二つの系譜がスパーススプライン、ペアワイズ相互作用のブースティング、初期の非加法性検出アルゴリズムを通じて並行して発展し、2017–2022年には SHAP フレームワークとニューラル加法モデル（NAM）を中心に爆発的な拡大を遂げた。そして2023–2026年に至り、両者は一般化関数分散分析（fANOVA）に立脚した厳密な双対性（$\text{SHAP} \leftrightarrow \text{GAM}$）へと結実した。
近年の分析上の核心的転換（2025–2026）は、事後説明と加法モデル自身の双方に対する「無条件の透明性」という素朴な観念を放棄した点にある。現代の理論は両パラダイムに厳格な限界を確立した。情報量のある局所的な事後説明は数学的に十分に単純な関数クラスに対してのみ存在し、特徴量間の非線形相関（共曲性、*concurvity*）や*抑制変数*（*suppressor*）は GAM の形状曲線の意味を歪め、定数次数の相互作用を許容しただけでさえ、濃度最小かつ証明可能な十分説明の探索は $\Sigma_2^P$ 困難問題のクラスへ移行する。こうした制約への応答として、2025–2026年には新たな解決策の波が登場した。GAM 向け表形式基盤モデル（GAMformer）や条件付き加法アーキテクチャ（CALM）から、プロキシおよびスペクトル相互作用推定量（ProxySHAP、OddSHAP、TN-SHAP）、さらには生成 AI への展開に至るまで多岐にわたる。
2026年12月現在、本サーベイは2006–2026年の査読付き論文およびプレプリント（*JMLR* 2026年11月の統合サーベイ、ならびに ICLR・ICML・NeurIPS 2026 予稿集を含む）を網羅的に扱う一方、2027年の展望については査読中の初期研究（特に ICLR 2027 向け）および主要な未解決研究プログラムによって代表させている。

## **1. 解釈可能性の地図と加法的柱の位置づけ**

現代の学術用語において「解釈可能性（interpretability）」は、研究分野全体の総称であると同時に、ブラックボックスに対する*事後説明*（*explainability* / *post-hoc* XAI）と対置される*本質的に透明な*（*glass-box*）モデルの狭義のクラスをも指す。この区別は実務上きわめて重い意味を持つ。C. Rudin の綱領的批判（2019）が強調したように、近似的な事後説明は元のモデルから必然的に乖離し、たとえ失敗率が10%であっても、その多くはアルゴリズムの論理理解が最も重要となる臨界的な意思決定点に集中するからである。さらに、伝統的解釈可能性は研究課題の性質によって近接領域と明確に区別されなければならない。**深層学習理論**はモデルが*いかに*学習するか（勾配降下から汎化まで）を研究し、**機構的解釈可能性（mechanistic interpretability）**は学習済みニューラルネットワークが内部回路やスパースオートエンコーダを通じて*いかに*計算を実装しているかを解明する。これに対し、**伝統的解釈可能性**は入力特徴量の観点からモデルが*なぜ*特定の予測を下したかに答え、**因果的解釈可能性**はモデルの挙動が現実のデータ生成過程を記述しているか（*true-to-the-model* 対 *true-to-the-data* のジレンマ）を検証する。
従来の分類法（たとえば C. Molnar, 2019–2025 における局所的・大域的・モデル特化型手法の区分）とは異なり、J. Enouen と Y. Liu の統合サーベイ（*JMLR*, 2026）は古典的解釈可能性を**三つの柱（three pillars）**に整理し、それぞれの柱を典型的なグラスボックスモデルに紐づけている。
各柱はモデルについての異なる推論様式を定義する。**加法的柱（additive pillar）**は予測を個々の特徴量およびその相互作用の寄与の和へと分解する（単変量 GAM から $k$ 次加法モデルまで）。事後説明側では部分依存プロット（PDP、ICE、ALE）および特徴量除去に基づく帰属手法（SHAP および相互作用指数）がこれに対応する。**論理的柱（logical pillar）**は決定リスト、決定木、ブール回路を通じて段階的推論をモデル化し、XAI では十分入力部分集合（SIS）、必要原因、局所ルール（Anchors、LIME）に対応する。**概念的柱（conceptual pillar）**は類似度に基づく帰納と特徴量抽象化に依拠し、$k$ 近傍法（$k$-NN）からプロトタイプネットワーク（ProtoPNet）、概念ボトルネックモデル（CBM、TCAV）までを包含する。
20年間の蓄積は、構造化（表形式）データにおける予測精度と数学的装置の厳密さの両面において、加法的柱が最も高い成熟度に達したことを示している。一方で、加法的柱を論理的柱と機械的に掛け合わせる試み（たとえば数百本の決定木をランダムフォレストとして結合すること）は、モデルの透明性をほぼ即座に破壊してしまう。

## **2. 加法的説明可能性と特徴量相互作用の進化（2006–2026）**

### **2.1. ノンパラメトリック相互作用検出から SHAP による統合まで（2006–2020）**

機械学習における特徴量相互作用検出の現代史は2000年代後半に幕を開けた。研究者が古典的な分散分析（Fisher および Tukey の ANOVA）を越えてノンパラメトリックモデルへと踏み出した時期である。浅いニューラルネットワークにおける混合偏微分を用いたペアワイズ相互作用抽出の初期研究（Gevrey et al., 2006）に続き、ほぼ同時期に発表された二つの論文が転換点となった。Friedman と Popescu（2008、*RuleFit* ルールアンサンブルおよび相互作用の $H$ 統計量）と、Sorokina ら（2008、*Additive Groves*）であり、厳格なパラメトリック仮定なしに木アンサンブル中の2次および高次相互作用の強さを測定する方法を示した。高次元統計学では、この系譜は階層的 LASSO における*強い遺伝性*（*strong heredity*）原理（Bien et al., 2013）や超高次元向けペアワイズ相互作用スクリーニングアルゴリズム（iFOR — Hao & Zhang, 2014; Lim & Hastie, 2015; SIRI — Kong et al., 2017）によって定式化された。
これと並行して、協力ゲーム理論のシャープレイ値（Shapley, 1953）が機械学習に導入された。最初は分散に基づく感度解析（*Shapley effects*、Owen, 2014; Owen & Prieur, 2017）および個別予測帰属の初期アルゴリズム（Štrumbelj & Kononenko, 2009–2014; Datta et al., 2016）を通じてであった。分野の決定的な統合をもたらしたのは Lundberg と Lee（2017）であり、局所精度・欠損性・一貫性の公理によって一意に定まる加法的特徴量帰属の統一クラスとして **SHAP** を提唱するとともに、Charnes ら（1988）の変分定式化——すなわちシャープレイカーネル $m^{\text{Sh}}(s) = \bigl[\binom{d}{s}\,s(d-s)\bigr]^{-1}$ を用いた重み付き最小二乗法——に基づく **KernelSHAP** アルゴリズムを導入した。
2020–2021年までの SHAP の広範な普及は、ほどなく深刻な方法論的亀裂を露呈させた。この問題は Sundararajan と Najmi（2020、*"The Many Shapley Values"*）および Covert ら（2021、*"Explaining by Removing"*）によって体系化された。シャープレイ値は、提携 $S$ 外の特徴量を除去する際の特性関数 $v(S)$ の定義方法に決定的に依存する。すなわち、ベースライン値の代入（$v^{\text{base}}$）、周辺分布に関する周辺化（$v^{\text{marg}}$）、条件付き分布による条件付け（$v^{\text{cond}}$）の別である。周辺 SHAP を「介入的（interventional）」と呼称する試み（Janzing et al., 2020）は鋭い批判を招いた。従属特徴量の下では周辺平均がモデルを*データ多様体の外*（*off-manifold*）で問い合わせることになり、外挿によるアーティファクトを誘発するからである（Hooker & Mentch, 2019; Frye et al., 2021）。さらに、広く用いられていた **TreeSHAP** アルゴリズム（Lundberg et al., 2018）も、特徴量独立の仮定なしでは一般に周辺 SHAP とも条件付き SHAP とも一致しないモデル固有の量を計算していることが明らかになった（Amoukou et al., 2022; Filom et al., 2024）。
同時期に、シャープレイの枠組みは**大域的特徴量重要度**——分散・損失関数・性能指標上のゲーム定式化（LOCO — Lei et al., 2018; SAGE — Covert et al., 2020; SPVIM — Williamson & Feng, 2020）——および**学習データ価値評価**（*Data SHAP* — Ghorbani & Zou, 2019; Jia et al., 2019）へと拡張された。後者は Distributional Shapley（2020）、Beta Shapley（2022）や Data Banzhaf（2023）といった準値（semivalues）を経て、単一のモデル学習実行内で Data Shapley を推定する手法（Wang et al., ICLR 2025）へと発展している。

### **2.2. 個別帰属から高次相互作用指数へ（2018–2025）**

2010年代末には、1次帰属（SHAP、LIME）がテキストにおける否定やコンピュータビジョンにおける部品合成といった特徴量の相乗効果や抑制を捉えられないことが明白となった。アーキテクチャ依存の初期手法（NID — Tsang et al., 2018a; Contextual Decomposition — Murdoch et al., 2018）の後、研究はシャープレイ相互作用指数（SII, Grabisch & Roubens, 1999）のモデル非依存な拡張へと収束した。これらに統一的な数学的言語を与えるのが**メビウス変換**（ハルシャニ配当）$\tilde{v}(S) = \sum_{T \subseteq S} (-1)^{|S|-|T|} v(T)$ であり、古典的シャープレイ値は各相乗効果を参加者に均等配分する形 $\phi_i^{\text{Sh}}(v) = \sum_{S \ni i} \tilde{v}(S)/|S|$ として表される。
2020年から2023年にかけて、一般化効率性 $\sum_{|S|\le k} \phi_S = v([d]) - v(\emptyset)$ を満たす三つの主要な公理的 $k$ 次相互作用指数が提案された。**Shapley–Taylor Interaction Index（STII）**（Sundararajan et al., 2020）はテイラー展開の類推で動作し、次数 $k$ 未満のすべての部分集合に対して厳密なメビウス寄与 $\tilde{v}(S)$ を保持したうえで、高次剰余をちょうど次数 $k$ の相互作用に配分する。**Faithful Shapley Interaction Index（Faith-SHAP / FSII）**（Tsai, Yeh & Ravikumar, *JMLR* 2023）は KernelSHAP の変分目的関数を直接一般化し、シャープレイカーネル計量のもとで $v(S)$ に対する最良の $k$ 次加法近似を求める。最後に **k-Shapley Interaction Index（k-SII）**（Bordt & von Luxburg, AISTATS 2023）は最大次数 $k$ で古典的 SII と一致し、効率性公理を満たすようベルヌーイ数 $B_{k-|S|}$ を用いて低次項を再帰的に補正する。
これと並行して、離散的な包含・除外微分を組み合わせたモデル非依存手法 **Archipelago**（Tsang et al., 2020b）や、効率性要件を課さない指数——とりわけ寄与を $1/2^{|S|-1}$ で重み付けし、マスキング時の分布シフトに対する高い柔軟性と頑健性をもたらす **Banzhaf Interaction Index（BII / Faith-Banzhaf）**（Baniecki et al., NeurIPS 2025）——が発展した。2024年にはオープンソースライブラリ **shapiq**（Muschalik et al., NeurIPS 2024 Datasets & Benchmarks）が、20種類のゲーム理論的指数、11のドメインゲーム、2,042の事前計算済み構成を包含する単一ベンチマークへとこれらを統合した。

### **2.3. シャープレイ値・相互作用推定におけるアルゴリズム革命（2024–2026）**

シャープレイ値および相互作用指数の厳密計算には $2^d$ 回のモデル問い合わせが必要であり、すでに $d > 25$ で計算不能となる。2024–2026年、この分野は単純なモンテカルロ法（PermSHAP、SVARM）から**構造化回帰、プロキシモデリング、スペクトル分解**へと移行した。
この波の先陣を切ったのは、SII に対する重み付き最小二乗法を定式化した **KernelSHAP-IQ**（Fumagalli et al., ICML 2024）と、シャープレイカーネルマスキングで加法モデルを学習することにより FastSHAP（Jethani et al., 2022）の償却推論を再構築した **InstaSHAP**（Enouen & Liu, ICLR 2025）である。InstaSHAP は単一の順伝播で SHAP を計算するだけでなく、実践的な診断テストである *GAM 精度チェック*（*GAM accuracy check*）を導入した。ブラックボックスとその加法射影との間に大きな精度差がある場合、1次 SHAP 説明がモデルを過度に単純化している警告となる。
2026年には、回帰路線が三つの突破口を同時に切り開いた。第一に、**PolySHAP**（Fumagalli, Witter & Musco, ICLR 2026）は KernelSHAP を任意の相互作用フロンティア $\mathcal{I}$ を持つ多項式回帰へと一般化し、任意の $\mathcal{I}$ に対する一致性を証明したうえで、人気の高い*ペア（対照）サンプリング*（*paired / antithetic sampling*）ヒューリスティクスの有効性を、2次 PolySHAP との数学的等価性を証明することによって初めて厳密に解明した。しかし多項式基底は次元 $d$ の増大とともに二乗の計算スケーリングに突き当たる。二つの手法がこの障壁を乗り越えた。**An Odd Estimator / OddSHAP**（Fumagalli et al., ICML 2026）はゲーム関数を偶成分（$f(S)=f(S^c)$）と奇成分（$f(S)=-f(S^c)$）に分解し、シャープレイ値が*奇成分のみに依存する*ことを示して、奇部分集合に制限したフーリエ基底へと回帰を移した（同時にペアサンプリング下での奇数 $k$ と $k+1$ の間のフロンティア不変性も証明した）。一方、**ProxySHAP**（Thies, Baniecki, Witter, Hüllermeier, Muschalik & Fumagalli, NeurIPS 2026）は、木プロキシモデルのサンプル効率、厳密な介入的木相互作用に対する多項式時間アルゴリズム（深さへの指数的依存性を解消）、および *Maximum Sample Reuse*（MSR）による状況に応じた残差補正を組み合わせた。54データセットにおいて ProxySHAP は相対 MSE で ProxySPEX および KernelSHAP-IQ をしばしば数桁上回り、数千次元の特徴量へスケールした。同時に著者らは、MSR 補正自体は中小規模ゲームの1次・2次相互作用で最も有効であり、高次元・高次では優位性を失うことも明らかにした。
回帰推定量と並び、二つの異質な方向性が現れた。**TN-SHAP**（Heidari, Li & Rabusseau, 2025–2026）は多重線形拡張と対角セレクタを備えたテンソルネットワーク代理モデルを用い、全 $n$ 個のシャープレイ値の計算を $2n^2$ 回の順伝播へと削減し、制御された誤差上界 $|\phi_i^g - \phi_i^f| \le 2\varepsilon$ と UCI ベンチマーク上での KernelSHAP-IQ に対する25–1000倍の高速化を達成した。概念的に異なる次元では、**Meta-Attributions（The Metagame）**（Baniecki, Biecek & Fumagalli, NeurIPS 2026）が2次相互作用を（勾配法やアテンション機構を含む）*任意の*1次帰属手法へと拡張した。帰属値 $\phi_i$ 自体を残りの特徴量間の協力ゲームとみなすことで、有向かつ階層的に効率的な分解 $\phi_i(f, x) = \varphi_{i \to i} + \sum_{j \ne i} \varphi_{j \to i}$ を導出している。

## **3. 加法モデルの進化：スパーススプラインからニューラルネットワークおよび基盤モデルへ（2006–2026）**

20世紀末の一般化加法モデル $g(\mathbb{E}[Y \mid X]) = f_\emptyset + \sum_{j=1}^d f_j(x_j)$（Hastie & Tibshirani, 1986, 1990）および SS-ANOVA（Gu & Wahba, 1991–2002）が主として次元の呪いを回避する手段として評価されていたのに対し、2000年代半ば以降の発展は精度と透明性のトレードオフをめぐる闘いによって牽引された。

### **3.1. 高次元スパース統計学と EBM の勝利（2006–2015）**

2006年、S. Wood のモノグラフと `mgcv` パッケージが多次元平滑化スプラインを実用的なツールへと定着させ、同時に Lin と Zhang（2006）が $L_1$ スパース性をソボレフ関数ノルムへ拡張する **COSSO** を導入した。ほどなく **SpAM**（Ravikumar et al., 2009）、**HDAM**（Meier et al., 2009）、ミニマックスカーネル推定量（Raskutti et al., 2012）が続き、$d \gg n$ 領域における非線形特徴量選択を解決した。
しかし、機械学習における GAM の真のルネサンスを点火したのは R. Caruana、Y. Lou、J. Gehrke、G. Hooker（2012–2015）であった。彼らは、貪欲アルゴリズム FAST で選択したペアワイズ相互作用を加えた浅い木のラウンドロビン巡回ブースティング（**GA2M** およびその実装である **Explainable Boosting Machine, EBM**）が、1次元形状曲線と2次元相互作用曲面の完全な透明性を保ちながら、ランダムフォレストや勾配ブースティングに匹敵する精度を達成することを実証した。医療分野（肺炎リスクおよび30日以内の病院再入院予測 — Caruana et al., 2015）への EBM の適用は、高リスク領域におけるグラスボックスのデファクトスタンダードとしての GAM の地位を不動のものにした。

### **3.2. ニューラル化の波、高次相互作用、そして FM との収束（2016–2024）**

2016年以降、主要課題は大規模データセットへの GAM のスケーリングと $k \ge 3$ 次の相互作用選択へと移行した。すなわち、特徴量数は中程度（$d \approx 20\text{–}30$）であるにもかかわらず、部分集合数 $2^d$ がすでに標本サイズ $n$ を数桁上回る**中次元統計学（medium-dimensional statistics）**の領域への突入である。
初期の試み——$k$ 次加法カーネルを $\mathcal{O}(k^2 d)$ 時間で計算するものの標本サイズに関して $\mathcal{O}(n^3)$ のボトルネックを抱えるカーネル基盤の **SALSA**（Kandasamy & Yu, 2016）、および第1ニューラル層の構造によって相互作用次数を制約する **NIT**（Tsang et al., 2018b）——は、**Neural Additive Models（NAM）**（Agarwal et al., 2021）への道を開いた。NAM は木を特徴量ごとの独立したニューラルサブネットワークに置き換えた。著者らは急峻な跳躍（「ギザギザな」関数）を再現するために指数活性化 ExU を導入したが、ExU は学習を著しく不安定にして約100ネットワークのアンサンブルを要し、後続研究では標準的な ReLU 活性化のほうが実務上信頼できることが判明した（Bouchiat et al., 2024）。
NAM に続き、表現力と速度を押し上げるアーキテクチャの波が押し寄せた。**GAMI-Net**（Yang et al., 2021 — 強い遺伝性下での段階的ペアワイズ相互作用選択）、**NODE-GAM / NODE-GA2M**（Chang et al., 2022 — 特徴量ゲーティングを備えた微分可能 NODE 木）、**NBM**（Radenovic et al., 2022 — 学習可能なニューラル基底の共有バンク）、**ScalPol-AM**（Dubey et al., 2022）および **HONAM**（Kim et al., 2022/2025 — 低ランクテンソルと高次対称多項式）、**SIAN**（Enouen & Liu, 2022 — ヘッセ行列および高階微分の割線近似による2段階高次相互作用選択）、**G-SLAMIN**（Ibrahim et al., 2023）、**AHOFM**（Ruegamer, 2024）である。並行して、GAM における不確実性定量化は加法ガウス過程（**Additive GP** — Duvenaud et al., 2011; **OAK** — Lu et al., 2022; **SKIM-FA** — Agrawal & Broderick, 2023）および分布モデル（**gamboostLSS** — Mayr et al., 2012; **NAM-LSS** — Thielmann et al., 2024; **LA-NAM** — Bouchiat et al., 2024）によって進展した。
重要な構造的架橋となったのが、GAM と**因子分解機（factorization machines, FM）**（Rendle, 2010; HOFM — Blondel et al., 2016）の統合である。**OptFeature**（Lyu et al., 2023）は、加法モデルがフィールド（特徴量）水準での*粗粒度*相互作用選択を司る一方、FM は高カーディナリティなカテゴリ特徴量の値水準での*細粒度*相互作用をモデル化することを示した。

### **3.3. 2025–2026年世代：直接最適化、表形式基盤モデル、条件付き加法性**

2025–2026年の加法アーキテクチャ研究は、前世代の慢性的な弱点——形状曲線の不安定性、再学習の計算コスト、相互作用追加時の可読性低下——の治療に焦点を当てた。**ORSF**（*Optimized Regularized Stump Forests*, Gabidolla & Carreira-Perpiñán, ICML 2025）は、バギングもブースティングも用いずに決定株（decision stump）フォレストを学習することに初めて成功した。形状関数の不連続性に対する大域的 $\ell_1$ ペナルティの下で、閾値と全葉値（線形回帰に帰着する）を厳密に交互最適化することで、より少ないパラメータで 1D-GAM として競合的あるいは優れた精度を達成した。**ANOVA-TPNN**（Park et al., ICML 2025）では、ニューラル基底関数とスプライン様テンソル積を組み合わせ、Hooker の直交純化条件（Hooker, 2007）を厳格に課すことで、学習データ分割や重み初期化の変化に対する成分の安定性を大幅に向上させた。
根本的に異なるパラダイムを切り開いたのが **GAMformer**（Mueller et al., 2024; 2026年2月改訂版）であり、TabPFN（Hollmann et al., 2023）のような表形式基盤モデルの論理を GAM クラスへと移植した。逐次デュアルアテンション（まず特徴量間、次にサンプル間で計算することで同変性と列数非依存性を保証）を備えた12層トランスフォーマーを*合成テーブルのみ*で学習し、未知データセット上のビン化形状関数を反復最適化やハイパーパラメータ調整なしに**単一の順伝播**（*in-context learning*）で推定する。著者らによれば、GAMformer は主要な GAM（EBM など）に匹敵し、事後的にペアワイズ効果を加えることで XGBoost 水準の精度に到達する。また事前学習コストは EBM の再学習に対して約770万回の順伝播で損益分岐点に達する。一方で独立した査読者は重要な留保事項を指摘している。合成事前分布が過平滑化（たとえば線形依存や急峻な閾値依存における平滑化）を引き起こしがちであり、実データでの実証比較が主に EBM に限られている点である。
最後に、ハイブリッドな条件付き加法モデルが相互作用問題に新たな解を提示した。表形式タスクにおける GAM とニューラルネットワークの実証比較に関する系統的レビュー（2025年10月）は、一次研究著者の評価ベースでニューラルネットワークが27%、GAM が19%のデータセットで勝利し、9%が引き分けであったこと——すなわち表形式データでの格差は全体として控えめだが、強い相互作用下では拡大すること——を明らかにした。しかし古典的 GA2M は一つの特徴量の影響を主曲線と複数の2次元ヒートマップへ分散させ、視覚的明瞭性を損なう。領域加法モデル（RAM — Gkolemis et al., 2023）を拡張した **CALM**（NeurIPS 2026）は、相互作用する変数上の閾値条件によって選択される単一特徴量の*複数本の1次元曲線*として相互作用を表現する（たとえば平日と週末で別個の時間別自転車レンタル曲線を描く）。同様のハイブリッド論理は **Conditional GAM Trees**（ICLR 2026）および **FlagGAM**（2026）でも展開されている。

| モデル / ファミリー | 年 | 次数 | 中核機構 | スパース性 / 純化 | 主な利点とトレードオフ |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **COSSO / SpAM** | 2006–2009 | 1D | RKHS / カーネル平滑化 | 関数 $L_1$ / ソボレフノルム | $d \gg n$ での特徴量選択が可能。相互作用はモデル化しない |
| **EBM / GA2M** | 2012–2015 | 1D–2D | 巡回木ブースティング | 段階的 FAST ペア選択 | 表形式業界の標準、ギザギザな曲線も表現可能。共曲性に脆弱 |
| **SALSA** | 2016 | kD | カーネルマシン | $k$ 次選択 | $\mathcal{O}(k^2 d)$ でカーネル計算。$n$ にスケールしない（$\mathcal{O}(n^3)$） |
| **NAM / GAMI-Net** | 2021 | 1D / 2D | ニューラルサブネット（MLP/ExU） | なし（NAM）/ 強い遺伝性（GAMI-Net） | 微分可能かつ GPU 親和的。ExU は不安定、ReLU は過度に滑らか |
| **NODE-GA2M / NBM** | 2022 | 1D–2D / kD | 微分可能木 / 基底バンク | オンラインゲーティング（NODE） | 大規模テーブルで高いスループットと精度 |
| **SIAN / HONAM** | 2022 (2025) | 3D+ | ニューラルネット / ニューラル基底＋多項式 | 2段階選択（SIAN）/ FM 型（HONAM） | 高次相互作用を捕捉。$k \ge 3$ で可読性が低下 |
| **LA-NAM / NAM-LSS** | 2024 | 1D–2D | ベイズ NN / LSS 分布 | 相互情報量によるペア選択（LA-NAM） | 較正された不確実性および不均一分散の推定 |
| **ORSF** | 2025 | 1D | 決定株フォレスト（直接最適化） | 曲線不連続性への $\ell_1$ ペナルティ | ブースティングなしで古典 1D-GAM より高精度・小型。1D 効果のみ |
| **ANOVA-TPNN** | 2025 | 2D–3D+ | テンソルニューラル基底 | 組み込み Hooker 純化 | リサンプリングや初期化に対する形状関数の高い安定性 |
| **PatternGAM / InstaSHAP** | 2025 | 1D–kD | 補正 GAM / NAM | 生成サロゲート / シャープレイマスキング | 抑制変数検出（PatternGAM）と SHAP 整合（InstaSHAP） |
| **GAMformer** | 2024–2026 | 1D (+2D) | 12層トランスフォーマー（ICL） | ノンパラメトリックビン化 | 学習不要の1パス GAM 推定。合成事前分布による平滑化リスク |
| **CALM** | 2026 | 条件付き kD | 閾値付き条件付き 1D 曲線 | 相互作用上の閾値条件 | GA2M との差を83%縮め、3D スイッチでは上回りつつ 1D 監査性を維持 |

## **4. 理論的収束と素朴な解釈可能性の危機（2023–2026）**

2023–2026年の決定的な科学的成果は、新たなヒューリスティクスの発明から「解釈可能性」という概念そのものの厳密な数学的監査への転換であった。この再評価は、関数 ANOVA の一般化、相関による非識別性の診断、事後説明の限界に関する不可能性定理、および形式的計算複雑性解析という四つの絡み合った軸に沿って展開された。

### **4.1. SHAP–GAM 双対性、Amari-ANOVA、および相関の分離（DIP）**

独立な入力変数の下では、古典的な **Sobol–Hoeffding** 分解 $f(x) = \sum_{S \subseteq [d]} \tilde{f}_S(x_S)$ が局所帰属（直接恒等式 $\phi_i^{\text{SHAP}}(x) = \sum_{S \ni i} \tilde{f}_S(x_S)/|S|$、Herren & Hahn, 2022; Bordt & von Luxburg, 2023）と大域分散分解 $\mathbb{V}\text{ar}[f] = \sum_S \sigma_S^2$ の双方を同時に与える。ここで、*分散のシャープレイ値* $\sum_{S \ni i} \sigma_S^2 / |S|$（Owen, 2014）と*シャープレイ値の分散* $\sum_{S \ni i} \sigma_S^2 / |S|^2$ を区別することが不可欠であり、両者は独立特徴量においてさえ一致しない。
しかし相関データ上では Sobol の分散分解公式が崩壊する。これに応答して、三階層の一般化 fANOVA が形成された。第1階層は**条件付き Sobol–Hoeffding（c-fANOVA）**およびゲームと fANOVA の統一分類学（Fumagalli et al., AISTATS 2025）であり、除去演算子とゲーム理論的指数の選択によって帰属手法を分類しつつ、共分散交差項 $\sum_{L \cup L' = S, L \ne L'} \text{Cov}(f_L, f_{L'})$ による分散歪みを明示的に扱う。第2階層は **Stone–Hooker 分解**（Stone, 1994; Hooker, 2007; Chastaing et al., 2012–2015）であり、すべての $s \in S$ に対して最大階層直交性 $[\mathcal{M}_{S-s} \circ f_S^{\text{Hooker}}](x_{S-s}) = 0$ を課し、Hooker の共分散指数を導入する。そして第3階層が変分的な **Amari-ANOVA** 分解（甘利俊一の情報幾何学（2001）の類推から命名；König, Günther & von Luxburg, AISTATS 2025; Enouen & Liu, ICLR 2025）であり、最適な $k$ 次加法 $L_2$ 射影そのものが分解成分を定義する：

$$\{f_S^{\text{Amari}}\}_{|S|=k} = \arg\min_{\{g_S\}} \mathbb{E}_X \left[ \left( f(X) - \sum_{|S|<k} f_S^{\text{Amari}}(X_S) - \sum_{|S|=k} g_S(X_S) \right)^2 \right].$$

これを基盤として、König、Günther、von Luxburg（AISTATS 2025）は一意な **DIP**（*Disentangling Interactions and Dependencies*）分解を構築した。著者らは簡潔な反例を通じて、標準的な特性関数が特徴量の協調を確実に暴けないことを示した。正の相互作用寄与と負の相関冗長性寄与が厳密に相殺し得るからである（$\Psi(1, 2) = 0$）。DIP は協調効果を非負の**相互作用余剰**（純粋な非加法成分 $h^*$ の分散）、**主効果の相互予測可能性**、および**主効果の共分散**へと一意に分離する。しかも DIP の推定は問題次元にかかわらず追加の一般化加法モデルを1つ学習するだけで済む。

### **4.2. 「相関は悪魔の仕業」：非識別性、抑制変数、および羅生門集合**

Rich Caruana が警句的に述べたように、*「加法モデル研究に入った当初は相互作用が最難関だと思っていたが、やがて相関こそが悪魔の仕業だと悟った」*。2025年までに、高リスク応用における GAM の自動的信頼性主張に歯止めをかける相当量の批判的知見が蓄積された。
第一に、形状曲線は推定手順にきわめて敏感である。同一データに当てはめた異なるノンパラメトリック近似器（スプライン、ブースティング、ニューラルネットワーク）は顕著に異なる形状関数を生み出し、機微属性の符号さえ反転させることがある（Chang et al., 2021）。またブースティング型 GAM は暗黙的に正則化された経路をたどり、スプラインと比較して効果推定値を系統的に縮小させる（Schulte & Rügamer, AISTATS 2025）。批判的分析において Zhang、Martinelli、John（2025）は加法モデルにおける非識別性の源泉（和 $f_1(x_1) + f_2(x_2)$ のみを観測することや非線形な*共曲性*に端を発する）を体系化し、安全性が重要なシステムへの GAM 適合性を安易に主張することへ警鐘を鳴らした。相関特徴量の下では、**頑健性**（重複特徴量へ重みを均等配分する）と**スパース性**（COGAM — Abdul et al., 2020 のように認知負荷を下げるため一方に全重みを割り当てる）の間に根本的な対立が生じる。部分的対策としては*純化*（*purification*）アルゴリズム（Lengerich et al., 2020; pureGAM — Sun et al., 2022）、形状関数相関への直接ペナルティ（Siems et al., NeurIPS 2023）、シャープレイカーネルマスキング（InstaSHAP, 2025）がある。
これとは別種の危険をもたらすのが**抑制変数（suppressor variables）**である。**PatternGAM**（Clark, Wilming, Haufe et al., NeurIPS 2025）は、目的変数 $Y$ に関する独立した情報を一切持たないにもかかわらず、相関を通じてノイズを打ち消すためだけにモデルが利用する特徴量に対し、標準 GAM が顕著な形状曲線を割り当ててしまうことを実証した。生成的補正（Haufe et al., 2014）に基づき、PatternGAM は実データセット COMPAS および MIMIC-IV において真のターゲット信号と抑制効果を分離した。
同等の精度を持つモデルの多重性に対するもう一つの体系的応答が**羅生門集合（Rashomon sets）**の研究である。Zhong ら（NeurIPS 2023）は、専門家が対話的にモデルを選択できるよう、準最適なスパース GAM の集合全体を楕円体で近似する手法を提案した。2026年には、スパース GAM に対する*多様な代表的*羅生門集合の構築（Babbar, Li, Zhong & Rudin, NeurIPS 2026）や、信頼できる AI におけるモデル多重性の*両刃の性質*の分析（Hsu, Chen, Zhong & Semenova, ICML 2026 Spotlight）へと研究が継続された。

### **4.3. 不可能性定理と説明の計算複雑性（2025–2026）**

解釈可能性に対する最も鋭い境界線は、2025–2026年に統計的学習理論および計算複雑性理論を用いて引かれた。
Günther、Sabadosh、Bhattacharjee、Bordt、von Luxburg（2025年8月、*"Informative Post-Hoc Explanations Only Exist for Simple Functions"*）は*情報量（informativeness）*の厳密な基準を導入した。すなわち、事後説明が情報量を持つのは、許容される決定関数空間のラデマッハー複雑度を縮小させ（仮説クラス内のモデルを識別可能に）する限度においてのみである。数学的解析により、情報量のある局所的事後説明は構造的に単純な関数に対してのみ存在することが証明された。複雑なブラックボックスに対しては、互いに両立しない代替モデルを排除できず、高リスク AI の監査・規制における有用性が制限される。
並行して、S. Bassan、G. Katz および共著者らの一連の論文（2025–2026）は、GAM・アンサンブル・相互作用の透明性を**計算的解釈可能性（computational interpretability）**——すなわち形式的説明可能性クエリ（十分理由 CSR/MSR、対照説明 MCR、原因計数 CC、および SHAP）の多項式時間可解性——の観点から再定式化した。彼らの結果は「加法モデルは常に説明が容易であり、アンサンブルは常に困難である」という二項神話を解体した。具体的には、GAM を説明する計算量は入力領域（連続か離散か）に鋭く依存する。わずか*2個*の線形モデルのアンサンブルであっても主要な説明タイプすべてにおいて計算困難となる（一方、小規模な決定木アンサンブルは多項式時間で可解なままである）。そして NAM に*定数*次数の相互作用を導入するだけで、濃度最小かつ証明可能な十分説明の探索は、検証器への対数回の問い合わせから任意の深層ニューラルネットワークと同等の $\Sigma_2^P$ 困難へと一挙に跳ね上がる。

| モデルクラスと問題設定 | 説明 / クエリ種別 | 計算複雑性 | 出典（年） |
| :---- | :---- | :---- | :---- |
| **滑らかな GAM（連続領域）** | 大域的特徴量冗長性 | 多項式時間 | Bassan et al. (NeurIPS 2025) |
| **滑らかな GAM（離散領域）** | 大域的特徴量冗長性 | **coNP 完全** | Bassan et al. (NeurIPS 2025) |
| **$k$ 個の線形モデルアンサンブル（すでに $k = 2$ で）** | CSR / MCR / MSR / CC / SHAP | **$\text{para-coNP}$ / $\text{para-NP}$ / $\text{para-}\Sigma_2^P$ / $\text{para-}\#\text{P}$ 完全（または困難）** | Bassan et al. (ICML 2025) |
| **小規模な決定木アンサンブル** | 中核的説明可能性クエリ | 小さな $k$ で多項式時間可解 | Bassan et al. (ICML 2025) |
| **純粋に加法的な NAM（1次）** | 濃度最小かつ証明可能な十分説明 | 検証器への **$\mathcal{O}(\log n)$ 回問い合わせ**（成分前処理後） | Bassan et al. (ICLR 2026) |
| **任意次数 NAM（定数次相互作用 $k = O(1)$）** | 濃度最小かつ証明可能な十分説明 | **$\Sigma_2^P$ 困難**（一般のニューラルネットワークと同水準） | Refaeli, Bassan et al. (NeurIPS 2026) |

### **4.4. 因果性と厳密な do-Shapley**

予測モデル $\hat{Y} = f_\theta(X)$ が世界の因果グラフを符号化していないにもかかわらず、実務家は GAM 曲線や SHAP 帰属を因果的主張として読み取りがちである（Caruana, 2017; Enouen & Liu, 2026）。このため、2020年以降 Pearl の *do* 演算子に立脚した因果 SHAP の系譜が活発に開発されてきた（Heskes et al., 2020; Jung et al., 2022; Biparva & Materassi, 2024; Parafita et al., NeurIPS 2025）。その最大のボトルネックは、構造的因果モデル（SCM）における全 $2^d$ 通りの介入を評価する指数的コストであった。**Exactly Computing do-Shapley Values**（Witter, Parafita, Muschalik, Fumagalli et al., ICML 2026）はこの制約を根本的に緩和した。SCM グラフにおける介入のトポロジー的冗長性を活用することで、著者らは厳密な *do*-Shapley 計算を閉じた*既約集合（irreducible sets）*の列挙へと帰着させ、$\mathcal{O}(r(d + e + T))$ 時間（その個数 $r$ に対して線形であり、実用的なスパースグラフでは $2^d$ より数桁小さい）で計算可能にした。さらに、*do*-Shapley のノンパラメトリック識別可能性には全部分集合ではなく $d$ 個の単元提携に対する介入効果の識別のみで十分であることも証明した。

## **5. 応用ドメイン：表形式データを越えて（2018–2026）**

加法モデルおよび特徴量相互作用を非構造化・高相関モダリティへ移植する際には、「生の」入力（ピクセル、トークン、時刻ステップ）間の極端な相関が立ちはだかる。それでも2025–2026年までに、幾何学と局所データ構造を考慮した専門的解法が機械学習の主要ドメインごとに形を成した。

### **5.1. コンピュータビジョン（CV）と視覚言語モデル（VLM）**

コンピュータビジョンでは、Adebayo ら（2018）の健全性検証および Zhang ら（ACML 2025）の大規模実証監査（サリエンシーマップが誤った理解の錯覚を助長することを確認）を経て、勾配ベースのサリエンシーマップ（GradCAM、Integrated Gradients）は信頼できる説明ツールとしての地位を大きく失った。主潮流は**概念・プロトタイプアーキテクチャ**（ProtoPNet — 2019; CBM — 2020; PIP-Net — 2023; CRAFT — 2023; QPM および階層的 CHiQPM — Norrenbrock et al., ICLR/NeurIPS 2025）と**自己帰属グループネットワーク**へと移行した。特に **Sum-of-Parts（SOP）**（You et al., ICML 2025）は、任意の微分可能モデルを教師なし学習された特徴量グループ（1グループあたり特徴量の20%の固定予算、最大20グループ）上の領域加法ネットワークへと変換する。ImageNet-S（ViT 使用）において SOP は分類誤差を最良ベースライン SHAP-F の 0.306 から 0.267 へ低減し、局在化 IoU を 0.511（FG-F）から 0.630 へ引き上げた。また宇宙論データセット CosmoGrid（CNN 使用）ではグループへのラベル漏洩なし（プロービング精度は FG-F の 13.40% に対し 0.10%）に MSE を 0.025（対 0.028）、純度を 0.647（対 0.529）へ改善した。ただしテキスト課題 MultiRC（BERT 使用）では SOP の優位性は限定的であった（誤差 0.366 は RISE-F と同等、IoU 0.176 対 LIME-F の 0.177）。
画像とテキストの類似度を計算するマルチモーダルエンコーダ（CLIP、SigLIP-2）では、予測関数そのものが画像パッチとテキストトークン間の*クロスモーダル相互作用*に支配される。**FIxLIP** フレームワーク（Baniecki, Muschalik, Fumagalli, Hammer, Hüllermeier & Biecek, NeurIPS 2025）は、分布外（*OOD*）シフトを緩和する $p$ 重み付きマスキングを伴う重み付き2次バンザフ相互作用によってこの問題を定式化した。MS COCO および ImageNet-1k での実験は、複数物体シーンにおける1次帰属の系統的失敗を暴くとともに隠れた失敗モードを顕在化させた（たとえば CLIP がテキストトークン「doll」を「dollar」の文字を含む画像パッチに結びつける「誤った理由での正解」事例）。2026年には **ProxySHAP**（NeurIPS 2026）がわずか 2,048 回のモデル呼び出しで SigLIP-2 の説明を可能にし、**Meta-Attributions**（NeurIPS 2026）がクロスモーダルおよびマルチモーダルトランスフォーマーへと相互作用解析を拡張した。

### **5.2. 自然言語処理（NLP）と大規模言語モデル（LLM）**

自然言語処理では個々のトークンが固有の意味論的意義を持つため、特徴量帰属と階層的相互作用手法（L2X — 2018; CD — 2018; ACD — 2019; HEDGE — 2020; SCD/SOC — 2020）はビジョンのピクセルマップよりも高い実用価値を保った。しかし数万から数十万トークンの語彙を持つ自己回帰デコーダ LLM の台頭により、**対照説明**（なぜトークン B ではなく A が選ばれたか — Jacovi et al., 2021; Yin & Neubig, 2022; CELL — Luss et al., 2025）への移行と、生成系列全体や RAG 文書への帰属スケーリング（Inseq — Sarti et al., 2023; **TextGenSHAP** — Enouen et al., ACL 2024）が不可欠となった。同時に、自然言語説明や思考の連鎖（*Chain-of-Thought, CoT*）の普及は**忠実性（faithfulness）**の問題を先鋭化させた。NeurIPS 2026 のポジションペーパー（*Chain-of-Thought Oversight Requires Separate Evidence for Faithfulness and Monitorability*）が強調するように、CoT における推論の観測可能性（monitorability）と因果的忠実性（faithfulness）は別個の性質であり、それぞれ独立した実証的検証を要する。

### **5.3. 時系列および生存時間解析**

縦断データおよびイベント発生時間モデリング（*生存時間解析*）では、古典的な加法コックスモデル（1972）に現代的なニューラル・スパース拡張（SurvNAM — 2021; CoxNAM — 2022; Van Ness & Udell, KDD 2025）が加わり、多変量時系列向け加法アーキテクチャ（NATM — 2023; GATSM — 2024）が補完した。事後説明側では TimeSHAP（2021）、SurvSHAP(t)（2023）、FDTempExplainer（2024）に続き、2025–2026年に二つの質的転換が生じた。
第一に、Sánchez–Bergantiños のゲーム理論的値に基づく **OrdShap**（Hill et al., NeurIPS 2025）は、特徴量の*値*の寄与（**OrdShap-VI**）と系列内の*位置*の寄与（**OrdShap-PI**）を初めて分離し、たとえば臨床経過解析において検査値の大きさの重要性と記録タイミングの重要性を区別可能にした。もっとも査読者は、厳密定式化の膨大な組合せ計算量（$d! \cdot 2^d$ であり長い系列を制約する）と、OrdShap-PI における位置依存性が単一の線形傾き係数へ単純化されている点を指摘している。第二に、**SurvFD および SurvSHAP-IQ**（Langbein, Baniecki, Fumagalli, Koenen, Wright & Herbinger, ICML 2026）は、ハザード関数および生存関数に内在する非加法性が標準的な加法説明を根本的に制限することを示し、高次相互作用を*時間依存*成分と*時間非依存*成分へ分解する関数分解を構築して、マルチモーダル乳がん生存予測（病理組織画像と臨床特徴量）における有用性を実証した。

### **5.4. グラフニューラルネットワークと自然科学**

グラフ構造データ（分子、ソーシャルネットワーク、センサネットワーク）では、加法原理が **GNAN** アーキテクチャ（Bechler-Speicher et al., NeurIPS 2024）および空間加法クリギングモデルとして具現化された。協力ゲーム側では GNNExplainer（2019）、GStarX（2022、Hamiache–Navarro 値）、SAME（2023）、MAGE（2024、Myerson–Taylor 値）に続き、**GraphSHAP-IQ**（Muschalik, Fumagalli et al., ICLR 2025）が決定的な計算上の突破口をもたらした。メッセージパッシング型 GNN 層の有界な受容野を活用することで、著者らは浅いグラフネットワークでは大半のメビウス相互作用が恒等的にゼロとなることを証明し、非ゼロ相互作用の個数を $n \cdot 2^{|N(\ell)|}$ で上界付けた。その結果、30原子の分子において任意次数の相互作用を厳密計算するのに要するモデル呼び出しは $2^{30} \approx 10^9$ 回ではなくわずか **7,693** 回となった。XAI とは独立に、高次相互作用の言語（ハイパーグラフおよび単体複体）は複雑系物理学、動的ネットワーク、疫学、遺伝学、神経科学にも確固たる地位を築いている。

## **6. 2026–2027年の地平：合成可能性、生成的解釈可能性、そして AI アライメント**

2026–2027年の研究軌道は、古典的教師あり学習を越えて広がる二つの構造的課題——解釈可能モジュールの合成可能性（compositionality）と、生成システムおよび強化学習への解釈可能性の移植——によって規定されている。

### **6.1. 三つの柱を横断する合成可能性問題**

異なる解釈可能性パラダイムを頑健に結合できないことが、透明モデルの適用範囲拡大における最大の障壁であり続けている。2025–2026年の複雑性定理が裏づけるように、論理的決定木を加法的に結合すると直観性が損なわれ、2つの線形モデルのアンサンブルは計算困難を招き、NAM に定数次数の相互作用を加えただけで形式的説明は $\Sigma_2^P$ 困難領域へ押し出される。ここで特別な役割を担うのが「合成の接着剤（compositional glue）」として機能する概念的柱である。「$\text{概念} \to \text{論理}$」（ニューロシンボリックモデル）および「$\text{概念} \to \text{加法性}$」（CBM や、RAM・CALM のような領域・条件付き GAM）といった逐次パイプラインは、中間概念が厳格な品質管理を受ける限り制御可能な透明性を維持できる。情報理論とアルゴリズム的圧縮可能性に立脚した概念の形式理論を確立することは、2027年地平における中心的未解決問題の一つである。

### **6.2. 「地図の反対側」：生成的解釈可能性と RLHF**

2006–2024年の伝統的解釈可能性が識別タスク $X \to Y$ のために構築されてきたのに対し、生成 AI と推論モデルの拡大は**「地図の反対側」**を描くこと——すなわち三つの柱すべてを生成モデリングと強化学習へ対称的に移植すること——を要求した。
2025–2027年には、この最前線に沿ってすでに三つの確かな研究クラスターが形成されている。**加法的エネルギーベースモデルおよび確率回路**の側では、加法構造が密度モデリング $p(x) \propto \exp(-E(x))$ へ持ち込まれた。Enouen と Sugiyama（*TMLR*, 2026年4月）はモード相互作用選択を伴う完全な KL ダイバージェンス誤差分解を与え、分布の相関構造の直接解析を可能にした。生成領域の論理回路は可解推論を備えた**確率回路（Probabilistic Circuits, PCs）**へと一般化され（Monarch 行列によるスケーリング — ICML 2025; 幾何学的 PC および不規則時系列向け PC — ICML/NeurIPS 2026）、さらに **ICLR 2027** 向け初期投稿では因果グラフに沿って概念上の介入を健全に伝播できる*因果確率回路（Causal Probabilistic Circuits, CPCs）*が開発されている。
**生成的概念モデル**の側では有効な事後アプローチが登場した。**CB-LLM**（Sun et al., ICLR 2025）は事前学習済み言語モデルに解釈可能な概念層を埋め込み（高い分類精度と生成制御性を実現する一方、査読者は言語モデルのパープレキシティの顕著な劣化を指摘している）、**CB-AE および Concept Controller**（Kulkarni et al., CVPR 2025; CVPR 2026 向け *Concept Bottleneck Sparse Autoencoders* へ拡張）は実画像の手動アノテーションなしに*凍結された* GAN および拡散モデルを解釈可能生成器へと変換し、従来の CBGM 手法比で概念制御性を平均 +31%（GAN）および +28%（拡散モデル）向上させつつ学習を 4–15 倍高速化した。
最後に、**RLHF・DPO・GRPO における解釈可能な報酬モデル**が 2025–2026年の決定的な実証場となった。不透明なスカラー報酬モデルは代理指標上の報酬ハッキングや隠れたバイアスに脆弱であるため、透明な分解手法が活発に進展している。**SARM**（Zhang, Shi et al., AAAI 2026）は報酬モデルの隠れ活性化を事前学習済みスパースオートエンコーダ（SAE）を通じて単義的（monosemantic）空間へ射影し、加法的スカラーヘッドを接続することで直接的な報酬帰属と選好シフトへの適応を可能にする。**SHAP-RM**（2026年4月）は対話型報酬モデルの評価に SHAP を移植し、ルーブリック基盤システム（*Auto-Rubric*、*Rubrics-as-Rewards*, 2025–2026）は検証可能な行動基準上の明示的な重み付き加法報酬を構築する——もっとも選好ドリフト下での事前定義ルーブリックの静的な性質は未解決の制約として残っている。

## **7. 研究者・エンジニア向けの実践的統合と教訓**

2006–2026年の20年間の実績と2027年のアジェンダは、機械学習システムの構築と監査における五つの実践的原則へと結晶化される。

> 1. **SHAP–GAM 双対性を組み込み診断テストとして活用せよ。** *GAM 精度チェック*（InstaSHAP, 2025）は加法近似で十分かどうかを即座に明らかにする。ブラックボックスとその加法射影の精度差が大きい場合、標準的な1次 SHAP はモデルの重要な論理を必然的に隠蔽しており、相互作用指数（k-SII、Faith-SHAP、ProxySHAP）への切り替えが必要となる。
> 2. **GAM 曲線や周辺 SHAP を因果的主張と同一視してはならない。** 相関特徴量の下では「生の」EBM/NAM 曲線は共曲性や抑制変数に脆弱である。信頼性の高い監査には、純化アーキテクチャ（ANOVA-TPNN、PatternGAM）、相乗効果と冗長性を分離する DIP 分解、および羅生門集合の探索を組み合わせることが有効である。
> 3. **相互作用を追加する際の計算量相転移を考慮せよ。** 表形式タスクでは条件付き 1D 曲線（CALM, 2026）および事前学習モデル（GAMformer, 2026）が煩雑な GA2M ヒートマップよりも精度と可読性の均衡に優れる。一方で*証明可能な形式的保証*を要する応用では、定数次数の相互作用であっても最小説明検証の多項式時間可解性を破壊することを忘れてはならない（NeurIPS 2026）。
> 4. **表形式以外では構造認識型の相互作用推定量を適用せよ。** マルチモーダル・グラフ・系列タスクでは1次帰属が系統的に忠実性を失う（FIxLIP および OrdShap が実証）。実用的スケーラビリティはモデルの幾何学——受容野の局所性（GraphSHAP-IQ）、木プロキシ（ProxySHAP）、奇フーリエ基底（OddSHAP）、テンソル代理モデル（TN-SHAP）——を活用することで得られる。
> 5. **生成的自己説明のもっともらしさと忠実性を切り分けよ。** LLM と RLHF の時代における信頼できる監査は、思考の連鎖（CoT）の非形式的な読解から、構造的に検証可能な層——加法的ルーブリックや SAE 報酬モデル（SARM）、因果確率回路、事後概念コントローラ——へと移行しつつある。


## **Appendix C：`basalt` における解釈可能性・特徴量相互作用・加法モデル手法のサポートマトリクス**

本付録は、本モノグラフで扱った解釈可能性・特徴量相互作用推定・加法モデリングの諸機構（2006–2027）を、統一名称 **`Model X-Ray (Glass-Box)`** / **`xray` (`glassbox`)** の下での `basalt` の実装状況（`main`、`v0.16.0+` / Waves 11–17、2026年12月9日時点）へ対応づける。ステータス「**対応済み**」は、登録された CLI コマンド、フラグ、REST ルート、`QuantizationTarget` ターゲット、または実重み・実データを用いる MCP ツールから到達可能な機構にのみ付与し、内部プリミティブ、CLI/REST 未配線の MLX モジュール、または部分的なカバレッジにとどまるものは「**一部対応**」とする。

第3モノグラフの課題集におけるこれら各行のチェックリストは issue [#1175](https://github.com/goodmai/basalt/issues/1175) で追跡されている（[モノグラフ 1](evo.ja.md) の [#816](https://github.com/goodmai/basalt/issues/816) および [モノグラフ 2](finetune.ja.md) の [#1075](https://github.com/goodmai/basalt/issues/1075) の課題集と並行）。

### 1. 加法的説明可能性、SHAP、および高次相互作用（2006–2026）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| ノンパラメトリック相互作用検出・スクリーニング（`RuleFit`、`Additive Groves`、Hierarchical LASSO、`iFOR`、`SIRI`） | 2.1 (2008–2017) | 対応済み | `basalt xray screen`（[`XrayScreeningCommand1196.swift`](../../Sources/BasaltCLI/XrayScreeningCommand1196.swift)）、REST `/v1/explain/*`、および MCP `xray` (`glassbox`)（[#1196](https://github.com/goodmai/basalt/issues/1196)）。 |
| `SHAP`、`KernelSHAP`、および除去セマンティクス（$v^{\text{base}} / v^{\text{marg}} / v^{\text{cond}}$、`TreeSHAP`） | 2.1 (2017–2024) | 対応済み | `basalt xray explain`（[`XrayExplainCommand.swift`](../../Sources/BasaltCLI/XrayExplainCommand.swift)）および `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) 帰属スタック（[#1180](https://github.com/goodmai/basalt/issues/1180)）。 |
| 大域的特徴量重要度とデータ価値評価（`LOCO`、`SAGE`、`SPVIM`、`Data SHAP`、`Beta Shapley`、`Data Banzhaf`） | 2.1 (2018–2025) | 対応済み | `basalt models train --data-valuation` および `xray` (`glassbox`) の大域帰属メトリクス（[#1194](https://github.com/goodmai/basalt/issues/1194)）。 |
| シャープレイおよびバンザフ相互作用指数（メビウス、`SII`、`STII`、`Faith-SHAP`、`k-SII`、`Archipelago`、`BII`、`shapiq`） | 2.2 (2020–2025) | 対応済み | `basalt xray screen` および CLI・REST・MCP `xray` (`glassbox`) 横断での `shapiq` 指数計算（[#1196](https://github.com/goodmai/basalt/issues/1196)）。 |
| 償却型・診断型推定量（`FastSHAP`、`KernelSHAP-IQ`、`InstaSHAP` + GAM チェック） | 2.3 (2022–2025) | 対応済み | `basalt xray amortized`（[`XrayAmortizedCommand1197.swift`](../../Sources/BasaltCLI/XrayAmortizedCommand1197.swift)）、REST、および MCP `xray` (`glassbox`)（[#1197](https://github.com/goodmai/basalt/issues/1197)）。 |
| 構造化回帰・スペクトル推定量（`PolySHAP`、`OddSHAP`、`ProxySHAP` + MSR） | 2.3 (2026) | 対応済み | `basalt xray explain`（[`XrayExplainCommand.swift`](../../Sources/BasaltCLI/XrayExplainCommand.swift)）、REST `/v1/xray/*`、および MCP `xray` (`glassbox`)（[#1180](https://github.com/goodmai/basalt/issues/1180)）。 |
| テンソルネットワーク帰属とメタ帰属（`TN-SHAP`、`The Metagame` / Meta-Attributions） | 2.3 (2025–2026) | 対応済み | `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) の `basalt xray amortized`（[`XrayAmortizedCommand1197.swift`](../../Sources/BasaltCLI/XrayAmortizedCommand1197.swift)）にて `TN-SHAP` サロゲートおよび有向 `Metagame` 分解をサポート（[#1197](https://github.com/goodmai/basalt/issues/1197)）。 |

### 2. 加法モデルの進化：スプライン、ブースティング、ニューラル GAM、表形式基盤モデル（2006–2026）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| スパーススプラインおよびカーネル GAM（`mgcv`、`COSSO`、`SpAM`、`HDAM`） | 3.1 (2006–2012) | 対応済み | `basalt additive`（`--method spline \| cosso \| spam \| hdam`、[`AdditiveCommand1203.swift`](../../Sources/BasaltCLI/AdditiveCommand1203.swift)）、[`SplineGAMCore.swift`](../../Sources/BasaltAdditive/SplineGAMCore.swift)、REST [`AdditiveController1203.swift`](../../Sources/BasaltServer/REST/AdditiveController1203.swift)、および MCP [`MCPToolCatalog+Additive1203.swift`](../../Sources/BasaltServer/MCP/MCPToolCatalog+Additive1203.swift)（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| ブースティング型 GAM（`GA2M` / `EBM` + `FAST`） | 3.1 (2012–2015) | 対応済み | `basalt additive`（`--method ebm \| ga2m`、[`BoostedEBMCore.swift`](../../Sources/BasaltAdditive/BoostedEBMCore.swift)、[`AdditiveDispatcher.swift`](../../Sources/BasaltAdditive/AdditiveDispatcher.swift)）、REST、および MCP（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| ニューラルおよび高次 GAM（`SALSA`、`NIT`、`NAM`、`GAMI-Net`、`NODE-GA2M`、`NBM`、`HONAM`、`SIAN`、`OptFeature`） | 3.2 (2016–2024) | 対応済み | `basalt additive neural`（[`AdditiveNeuralCommand1204.swift`](../../Sources/BasaltCLI/AdditiveNeuralCommand1204.swift)）、REST [`AdditiveNeuralController1204.swift`](../../Sources/BasaltServer/REST/AdditiveNeuralController1204.swift)、MCP [`MCPToolCatalog+Additive1204.swift`](../../Sources/BasaltServer/MCP/MCPToolCatalog+Additive1204.swift)、および `BasaltAdditiveMLX`（[`AdditiveMLXDispatcher.swift`](../../Sources/BasaltAdditiveMLX/AdditiveMLXDispatcher.swift)、[`NeuralGAMModules.swift`](../../Sources/BasaltAdditiveMLX/NeuralGAMModules.swift)、[`HigherOrderGAMMLX.swift`](../../Sources/BasaltAdditiveMLX/HigherOrderGAMMLX.swift)、[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| 不確実性定量化および分布 GAM（`Additive GP`、`OAK`、`SKIM-FA`、`gamboostLSS`、`NAM-LSS`、`LA-NAM`） | 3.2 (2011–2024) | 対応済み | `basalt additive`（`--method oak \| additive_gp \| skim_fa \| gamboostlss \| nam_lss \| la_nam`、[`DistributionalGAMCore.swift`](../../Sources/BasaltAdditive/DistributionalGAMCore.swift)）、REST、および MCP（[#1203](https://github.com/goodmai/basalt/issues/1203)、[#1234](https://github.com/goodmai/basalt/pull/1234)）。 |
| 直接最適化と直交純化（`ORSF`、`ANOVA-TPNN`） | 3.3 (2025) | 対応済み | `basalt additive neural`（`--method orsf \| anova_tpnn`）、REST `/v1/additive/neural`、MCP `additive_neural`、および `BasaltAdditiveMLX`（[`PurifiedAndRegionalGAM.swift`](../../Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift)、[`NeuralGAMTypes.swift`](../../Sources/BasaltAdditiveMLX/NeuralGAMTypes.swift)、[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| GAM 向け表形式基盤モデル（`GAMformer` / ICL GAM） | 3.3 (2024–2026) | 対応済み | `basalt additive neural`（`--method gamformer`）、REST `/v1/additive/neural`、MCP `additive_neural`、および `BasaltAdditiveMLX`（[`GAMformerInContext.swift`](../../Sources/BasaltAdditiveMLX/GAMformerInContext.swift)、[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |
| 条件付き加法・領域加法モデル（`RAM`、`CALM`、`Conditional GAM Trees`、`FlagGAM`） | 3.3 (2023–2026) | 対応済み | `basalt additive neural`（`--method ram \| calm \| cgt \| flaggam`）、REST `/v1/additive/neural`、MCP `additive_neural`、および `BasaltAdditiveMLX`（[`PurifiedAndRegionalGAM.swift`](../../Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift)、[#1204](https://github.com/goodmai/basalt/issues/1204)）。 |

### 3. fANOVA 理論、相関、計算複雑性、および因果性（2023–2026）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| 一般化 fANOVA と相関分離（Sobol–Hoeffding、`c-fANOVA`、Stone–Hooker、`Amari-ANOVA`、`DIP`） | 4.1 (2022–2025) | 対応済み | `basalt xray fanova`（[`XrayFANOVACommand1198.swift`](../../Sources/BasaltCLI/XrayFANOVACommand1198.swift)）、REST、および MCP `xray` (`glassbox`)（[#1198](https://github.com/goodmai/basalt/issues/1198)）。 |
| 抑制変数補正と羅生門集合（`pureGAM`、`PatternGAM`、Diverse Representative Rashomon Sets） | 4.2 (2022–2026) | 対応済み | `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) の `basalt xray fanova`（[`XrayFANOVACommand1198.swift`](../../Sources/BasaltCLI/XrayFANOVACommand1198.swift)）にて抑制変数補正および羅生門集合列挙を実装（[#1198](https://github.com/goodmai/basalt/issues/1198)）。 |
| 形式的計算説明可能性（GAM・アンサンブル・NAM に対する `CSR` / `MSR` / `MCR` / `CC`） | 4.3 (2025–2026) | 対応済み | `basalt xray causal-explain`（[`XrayCausalCommand1199.swift`](../../Sources/BasaltCLI/XrayCausalCommand1199.swift)）、REST、および MCP `xray` (`glassbox`)（[#1199](https://github.com/goodmai/basalt/issues/1199)）。 |
| 因果 SHAP と厳密 `do-Shapley`（SCM、既約介入集合） | 4.4 (2020–2026) | 対応済み | 構造的因果グラフおよび `do-Shapley` 向けの `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) の `basalt xray causal-explain`（[`XrayCausalCommand1199.swift`](../../Sources/BasaltCLI/XrayCausalCommand1199.swift)）（[#1199](https://github.com/goodmai/basalt/issues/1199)）。 |

### 4. 表形式以外の応用ドメイン（2018–2026）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| ビジョン：概念・プロトタイプ・自己帰属ネットワーク（`ProtoPNet`、`CBM`、`PIP-Net`、`CRAFT`、`QPM`/`CHiQPM`、`Sum-of-Parts` `SOP`） | 5.1 (2019–2025) | 対応済み | `basalt xray vision-concepts`（[`XrayVisionConceptsCommand1201.swift`](../../Sources/BasaltCLI/XrayVisionConceptsCommand1201.swift)）、[`VisionConcept1201Tests.swift`](../../Tests/BasaltTests/VisionConcept1201Tests.swift)、REST、および MCP `xray` (`glassbox`)（[#1201](https://github.com/goodmai/basalt/issues/1201)）。 |
| マルチモーダルエンコーダ：クロスモーダル相互作用（`FIxLIP` 2次バンザフ、`SigLIP-2` 上の `ProxySHAP`） | 5.1 (2025–2026) | 対応済み | `basalt xray vlm-attr`（[`XrayCommand+VLMAttr.swift`](../../Sources/BasaltCLI/XrayCommand+VLMAttr.swift)）、SigLIP-2 エンコーダ（[`SigLIP2Model.swift`](../../Sources/BasaltInference/VisionEmbeddings/SigLIP2Model.swift)）、REST、および MCP `xray` (`glassbox`)（[#827](https://github.com/goodmai/basalt/issues/827)、[#1193](https://github.com/goodmai/basalt/issues/1193)）。 |
| LLM と NLP：トークン/系列帰属、対照説明、CoT 忠実性（`Inseq`、`TextGenSHAP`、`CELL`） | 5.2 (2018–2026) | 対応済み | `basalt xray faithfulness`（[`XrayCommand+Faithfulness.swift`](../../Sources/BasaltCLI/XrayCommand+Faithfulness.swift)）、`basalt xray causal`（[`XrayCommand.swift`](../../Sources/BasaltCLI/XrayCommand.swift)）、[`TextGenSHAPFaithfulnessTests.swift`](../../Tests/BasaltTests/TextGenSHAPFaithfulnessTests.swift)、および `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) MCP ツール `causal_sweep`・`trace_tokens`・`activation_contrast`（[#1192](https://github.com/goodmai/basalt/issues/1192)）。 |
| 時系列および生存時間解析（`SurvNAM`、`CoxNAM`、`NATM`、`GATSM`、`OrdShap`、`SurvFD`、`SurvSHAP-IQ`） | 5.3 (2021–2026) | 対応済み | `basalt xray survival`（[`XraySurvivalCommand1202.swift`](../../Sources/BasaltCLI/XraySurvivalCommand1202.swift)）、[`SurvivalAdditive1202Tests.swift`](../../Tests/BasaltTests/SurvivalAdditive1202Tests.swift)、REST、および MCP `xray` (`glassbox`)（[#1202](https://github.com/goodmai/basalt/issues/1202)）。 |
| グラフネットワークと自然科学（`GNAN`、`GraphSHAP-IQ`） | 5.4 (2024–2025) | 対応済み | `basalt xray explain-graph`（[`XrayGraphCommand1200.swift`](../../Sources/BasaltCLI/XrayGraphCommand1200.swift)）、REST、および MCP `xray` (`glassbox`)（[#1200](https://github.com/goodmai/basalt/issues/1200)）。 |

### 5. 2026–2027年の地平：生成的解釈可能性と AI アライメント（RLHF / DPO / GRPO）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| 加法的エネルギーベースモデルと確率回路（`KL` モード分解、`PC`、`CPC`） | 6.2 (2025–2027) | 対応済み | `basalt models circuit`（[`ModelsCircuitCommand.swift`](../../Sources/BasaltCLI/ModelsCircuitCommand.swift)）、REST `/v1/explain/*`、および MCP `xray` (`glassbox`)（[#1181](https://github.com/goodmai/basalt/issues/1181)）。 |
| 生成的概念層とコントローラ（`CB-LLM`、`CB-AE`、`Concept Controller`） | 6.2 (2025–2026) | 対応済み | `basalt xray concept-ctrl`（[`XrayCommand+ConceptCtrl.swift`](../../Sources/BasaltCLI/XrayCommand+ConceptCtrl.swift)）、[`GeodesicSteer.swift`](../../Sources/BasaltInference/GeodesicSteer.swift)、REST、および MCP `xray` (`glassbox`)（[#1195](https://github.com/goodmai/basalt/issues/1195)）。 |
| **SARM** — スパースオートエンコーダ報酬モデル（SAE＋加法的報酬ヘッド） | 6.2 (AAAI 2026) | 対応済み | `basalt xray reward-sarm`（[`XrayCommand+SARM.swift`](../../Sources/BasaltCLI/XrayCommand+SARM.swift)）、[`SARMRewardModelTests.swift`](../../Tests/BasaltTests/SARMRewardModelTests.swift)、[`RewardHeadTrainer.swift`](../../Sources/BasaltInference/Training/RewardHeadTrainer.swift)、REST、および MCP `xray` (`glassbox`)（[#1178](https://github.com/goodmai/basalt/issues/1178)）。 |
| **SHAP-RM** — 対話型報酬モデルの SHAP 評価 | 6.2 (2026) | 対応済み | `basalt xray reward-shap`（[`XrayCommand+RewardSHAP.swift`](../../Sources/BasaltCLI/XrayCommand+RewardSHAP.swift)）、[`SHAPRMExplainerTests.swift`](../../Tests/BasaltTests/SHAPRMExplainerTests.swift)、[`XrayController.swift`](../../Sources/BasaltServer/REST/XrayController.swift)、および MCP `xray` (`glassbox`)（[#1179](https://github.com/goodmai/basalt/issues/1179)）。 |
| **Auto-Rubric / Rubrics-as-Rewards** — RLHF/GRPO における重み付き加法的検証基準 | 6.2 (2025–2026) | 対応済み | [`RubricAndAutoRubricTests.swift`](../../Tests/BasaltTests/RubricAndAutoRubricTests.swift)、[`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift)、および [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift) における `Auto-Rubric` 重み付き基準とドリフト再較正（[#1177](https://github.com/goodmai/basalt/issues/1177)、[#1206](https://github.com/goodmai/basalt/pull/1206)）。 |

### 6. Wave 12–17 & `v0.18.0` グラスボックス可観測性、適応ランタイム、モデルパリティ（`BSL-101..402`）

| 手法 / 機構 | 節（年） | `basalt` での状況 | `basalt` 内の実装箇所（シンボル・ファイル・issue） |
|---|---|---|---|
| 宣言的トポロジー内省、適応ランタイム、および `.bslt` RFC-001（`BSL-101..402`） | 2026–2027 | 対応済み | `BSL-101`（`TensorTopologyScanner`、`ArchitectureIntrospector`、`BSL-401` エキゾチック IR）、`BSL-103`（`UMACapacityPlanner`、`MemoryGovernor`）、`BSL-201`（`DynamicGraphAssembler`）、`BSL-202`（`AdaptiveKVScheduler`）、`BSL-301`/`BSL-302`（`basalt explain`、`basalt lock`、`ExecutionPlanManifest`、`BasaltLockfile`）、および `BSL-303`（`BSLTFormat`/`BSLTContainerIO` 内の `.bslt` [RFC-001](../rfc/RFC-001.md)、[#1217](https://github.com/goodmai/basalt/issues/1217)、[#1235](https://github.com/goodmai/basalt/pull/1235)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| 実証的量子化パレートと Zero-Swap Watchdog（`#1214`） | 2026 | 対応済み | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift)、[`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift)、[`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift)、および [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift)（[#1214](https://github.com/goodmai/basalt/issues/1214)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| Wave 12–17 ファミリー横断での `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) カバレッジ（`Qwen4`、`Gemma 4`、`Inkling 2`、`GigaChat4`、`Granite Docling V2`、`Unlimited-SVG`） | 2026 | 対応済み | `Qwen4`（MACaQ/MTP/PLE、`#1205`、`#1232`）、`Gemma 4`、`Inkling 2` P1–P3（`#650`）、`GigaChat4`（`#894`）、`Granite Docling V2`（`granite_docling_v2`）、および `DeepSeek-VL2`＋`Unlimited-SVG`（`SVGStreamSanityHarness`、`#1235`、`#1239`）にわたる因果スイープ、プローブフック、およびトポロジー検査。 |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` `ForwardProbe` および `v0.18.0` 実重みフリート（`Ideogram-4.6-dev`、`LTX-2.5`、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B`、`PHOTON`） | 2026 | 対応済み | `Qwen4-35B-A3B` 上の PromptCache 再利用および `Model X-Ray (Glass-Box)`（`xray` / `glassbox`）`ForwardProbe`（[`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift)、[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)、[#1284](https://github.com/goodmai/basalt/issues/1284)、[#1287](https://github.com/goodmai/basalt/pull/1287)）、ならびに `Ideogram-4.6-dev`、`LTX-2.5`、`Mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B`、`PHOTON` にわたる実重みトポロジー・プローブパリティ（[#1254](https://github.com/goodmai/basalt/issues/1254)–[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |
| `MACaQ` 融合 Metal フリップカーネルおよび `TS Solver v3 95%` 検証可能習熟（`v0.18.0`） | 2026 | 対応済み | `MACaQ` 融合 Metal フリップカーネル、スケール不変受容、E2M1 タイブレーキング、W4A4/W4A8 フォールバック（[`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift)、[`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift)、[#1281](https://github.com/goodmai/basalt/pull/1281)、[#1282](https://github.com/goodmai/basalt/pull/1282)）、および **TS Solver v3 95%**（7バケット 95.00% 習熟 `ckpt-95`、[`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift)、[#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。 |

**合計（Waves 11–21 & `v0.18.0` 時点更新、2026-12-11）：33行 — 対応済み 33、一部対応 0、未対応 0（`#1175` にて 28/28）。**

## **参考文献**

参考文献一覧には、本サーベイ本文が依拠する **74件の一次文献**（2006–2027年の学術論文、系統的サーベイ、モノグラフ、プレプリント）を収録している：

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
