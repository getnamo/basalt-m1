# **ニューラルネットワークのアーキテクチャ、数理機構および学習アルゴリズムの進化（1958–2027）：時系列モノグラフ、ベンチマーク、参照実装および参考文献**

**著者：** Aleksei Boklag · **ライセンス：** テキスト [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)、コードリスト MIT · [basalt](https://github.com/goodmai/basalt) にて公開（2026年11月26日） · ロシア語原典から AI の支援により翻訳。[ロシア語版](evo.ru.md)を正本とする。 · 言語：[Русский](evo.ru.md) · [English](evo.en.md) · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · **日本語** · [Bahasa Indonesia](evo.id.md) · [Kiswahili](evo.sw.md)

ハードウェア Mark I パーセプトロン（1958）から2026–2027年の転換期における兆パラメータ級スパースハイブリッドモデル、全二重音声システム、および再帰深度型拡散トランスフォーマーに至る70年間の発展において、ニューラルネットワークの理論と工学は四つの根本的な数学的軸に沿って進化してきた。すなわち、**重みルーティングトポロジー**（密行列から潜在部分空間における細粒度 Mixture-of-Experts へ）、**時間的文脈圧縮**（非線形 RNN と二乗計算量アテンション ![](images/image1.png) から双対状態空間モデル、デルタ則、ハードウェア整合スパースアテンションへ）、**反復計算深度**（残差接続から Birkhoff 多面体へ射影されるハイパー接続および潜在推論ループへ）、そして**連続・離散確率輸送**（変分下界から整流 Flow Matching フロー、3D 因果オートエンコーダ、音声の残差ベクトル量子化へ）である1。本モノグラフは、**1958年から2027年**までの70年間すべてをちょうど1年1章の粒度で連続的に再構成するものである。冒頭に読解ガイドおよびテンソル記法の厳密な用語集を置き、末尾に検証済みベンチマークの総括表（Appendix A）、全主要機構の実行可能な PyTorch 参照実装（Appendix B）、ならびに **445件の学術論文、基礎書籍およびオープンリポジトリ**の体系化参考文献一覧を収録している6。  
実証的指標を解釈する際には、**2026年11月25日**時点で二つの方法論的留意点に注意しなければならない。第一に、2025–2026年のフラッグシップアーキテクチャ（DeepSeek-V3.2 および V4 Pro、Kimi K2.5 および K3、Qwen3.8、Gemma 4、GLM-5、Nemotron 3 および 3.5、Wan 2.2、LTX-2.5、PersonaPlex）の結果は、推論時に割り当てる推論予算（reasoning\_effort、CoT 軌跡長）、量子化形式（BF16、FP8、MXFP4、NVFP4）、および評価プロトコルに大きく依存する。そのため本文および Appendix A の表では、開発者のテクニカルレポートの数値と独立計測（Artificial Analysis、Epoch AI、InferenceX、Full-Duplex-Bench）を明確に区別している10。第二に、**2027年**の章は憶測的な予測を排し、2026年11月時点で記録されている2027年冬〜春会議（WACV 2027、AAAI/IAAI 2027、WSDM 2027、DATE 2027）の採択論文および OpenReview 上の公開査読中 ICLR 2027 投稿論文のみに基づいている15。

## **序論：ニューラルネットワーク進化の建築学と読解ガイド**

深層学習の歴史は、しばしば断絶した「冬の時代」と突発的な経験的飛躍の連続として語られるが、一次文献を精査すれば思想の連続的な数学的系譜が浮かび上がる7。Henry Kelley の連続随伴方程式法（1960）、甘利俊一による5層ネットワークに対するエンドツーエンド確率的勾配降下法（1967）、Alexey Ivakhnenko の8層多項式ネットワーク（1965–1971）、および Seppo Linnainmaa のリバースモード自動微分（1970, 1976）は、1986年に誤差逆伝播法が広く普及するはるか以前に学習の完全な解析装置を形成していた7。同様に直接的な遺伝的系譜が、Widrow–Hoff の誤差訂正則（1960）および Fast Weight Programmers（1991–1992, 2021）と、GPU テンソルコア上のブロック並列行列演算へと再構成されたデルタ則に基づく現代の線形トランスフォーマー（DeltaNet、Gated DeltaNet、Kimi Delta Attention、RWKV-7）を結んでいる9。  
巨視的に見れば、70年間の軌跡は、歴史的に孤立していた四つの系譜が三つの技術時代を経て2026–2027年の単一マルチモーダルスタックへ合流する過程に集約される1：

| 設計軸 | 古典的基盤（1958–2011） | 深層ネットワークとアテンションの時代（2012–2023） | 収束コア（2024–2027） |
| :---- | :---- | :---- | :---- |
| **重み容量とルーティング** | パーセプトロン、MLP、局所 Mixture of Experts MoE（1991） | Sparsely-Gated MoE、Switch Top-1、Mixtral Top-2 | 補助損失ペナルティ不要の均衡化を備えた細粒度 Shared \+ Routed **LatentMoE**27 |
| **時間的文脈メモリ** | Amari–Hopfield ネットワーク、RNN、忘却ゲート付き LSTM、Fast Weights | スケール付きアテンション ![](images/image1.png)、RoPE、GQA、FlashAttention、S4、Mamba | 1M+ トークン窓を持つ 3:1 ハイブリッド（**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**）4 |
| **トポロジーと計算深度** | ネオコグニトロン、LeNet、層別オートエンコーダ、重み正規化 | ResNet、Pre-LN、RMSNorm、ACT、Universal Transformer、DEQ、ViT | Birkhoff 多面体上のハイパー接続（**mHC**）、**Attention Residuals**、およびループ型ネットワーク（**Huginn, Ouro, PLT**）2 |
| **確率輸送とコーデック** | ボルツマンマシン、RBM（CD\-![](images/image2.png)）、Score Matching および DSM（2005–2011） | VAE、GAN、VQ-VAE、DDPM/SDE、SoundStream/EnCodec（RVQ）、LDM、DiT | **Rectified Flow / MMDiT**、**REPA** アライメント、マスク型テキスト拡散（**dLLM**）、および全二重コーデック **Mimi**（12.5 Hz）26 |

本リファレンスを効率的に活用するため、以下の読解順を推奨する：

> 1. **統一記法体系（次節）：** 数式やコードを読む前に、テンソル次元と22の基本機構に関する用語集を参照されたい。制御理論（SSM）、統計物理学（拡散）、音声処理（トランスデューサおよびコーデック）の間の用語の齟齬が解消される。  
> 2. **章を横断する時系列・ドメイン検索（1958–2027）：** 全70章は年号を標題とし、第1行目にドメインフィルタタグ（Foundations、Optimization、Encoder、Attention/LLM、MoE、Loops/SSM、Diffusion、Video、STT、TTS、STS）を付している。各章ではその年の主要機構の数理導出、計算トレードオフ、および完全参考文献一覧への参照番号（No. 1）–（No. 445）を提示する。  
> 3. **定量的検証（Appendix A）：** モデル間の迅速な比較には Table A.1（70年間の年次索引）および専門別テーブル Table A.2–A.6（LLM、ループ・拡散モデル、動画生成器、音声システム、オープンソースライブラリのアーキテクチャとベンチマーク）を活用されたい。  
> 4. **工学的実装（Appendix B）：** 12のモジュラー型 PyTorch コードリスト（B.1–B.12）により、各機構の解析方程式から動作するテンソルコードへ直接移行できる。

## **用語集および数学的記法**

下表は、本モノグラフの全章および全コードリストで共通に用いる次元と演算子を定義する：

| 記法 | 数学的対象と次元 | 物理的 / アルゴリズム的意味 |
| :---- | :---- | :---- |
| **![](images/image3.png)** | 自然数 ![](images/image4.png) | ミニバッチサイズ（![](images/image5.png)）、トークンまたはフレームの系列長（![](images/image6.png)）、モデルの隠れ次元（![](images/image7.png) または ![](images/image8.png)） |
| ![](images/image9.png) | 自然数 ![](images/image4.png) | 物理的に独立した層数（![](images/image10.png)）および深さ方向の再帰反復回数 / ループ数（![](images/image11.png)）3 |
| ![](images/image12.png) | 自然数 ![](images/image4.png) | クエリヘッド数（![](images/image13.png)）、キー・バリューヘッド数（GQA/MQA における ![](images/image14.png)）、および単一ヘッドの次元（![](images/image15.png)）30 |
| ![](images/image16.png) | ベクトル ![](images/image17.png) | ステップ ![](images/image18.png) の入力ベクトル、およびステップ ![](images/image18.png) における層 ![](images/image19.png) の隠れ状態 |
| ![](images/image20.png) | 行列 ![](images/image21.png) またはベクトル ![](images/image22.png) | SSM および線形アテンションにおける固定サイズ再帰状態（ファストウェイト / 連想記憶）25 |
| ![](images/image23.png) | 二項テンソル演算子 | 要素積・アダマール積（![](images/image24.png)）および外積 / クロネッカー積（![](images/image25.png)） |
| ![](images/image26.png) | 非線形活性化関数 | ロジスティックシグモイド ![](images/image27.png) および関数 ![](images/image28.png)（Swish-1） |
| ![](images/image29.png) | 汎関数 ![](images/image30.png) | カルバック・ライブラー（Kullback–Leibler）ダイバージェンス ![](images/image31.png) |

以下に主要なアーキテクチャおよびアルゴリズム機構の厳密な定義を示す：

* **リバースモード自動微分（Reverse-Mode Automatic Differentiation / Backpropagation）** — 随伴微分 ![](images/image33.png) を出力から入力へ再帰的に伝播させることで、非巡回計算グラフの全ノードに対するスカラー損失関数 ![](images/image32.png) の厳密な勾配を1回の順伝播に比例する時間で計算するアルゴリズム7。  
* **適応計算時間（Adaptive Computation Time, ACT / Early Exit Gate）** — 学習可能な停止ゲート ![](images/image35.png) を介して各トークンに再帰反復回数 ![](images/image34.png) を動的に割り当て、論理的に困難な位置へより多くの演算を投下可能にする機構41。  
* **ファストウェイトおよびテスト時学習（Fast Weights / Test-Time Training, TTT）** — 長文脈を固定容量メモリへ圧縮するため、推論時に（ヘブ則、デルタ則、あるいは自己教師あり損失上の勾配降下ステップによって）動的に更新される内部サブネットワークまたは連想記憶行列 ![](images/image36.png) のパラメータ44。  
* **ベクトル・残差・有限スカラー量子化（VQ / RVQ / FSQ）** — 連続潜在ベクトル ![](images/image37.png) を、最近傍コードブック要素探索（VQ）、![](images/image38.png) 個のコードブックにわたる残差のカスケード量子化（SoundStream、EnCodec、Mimi の Residual VQ）、または学習可能コードブックなしの有界整数格子上での直接的な座標別丸め（CosyVoice 3 の Finite Scalar Quantization）によって離散化する手法46。  
* **グループ化クエリアテンション（GQA）およびマルチクエリアテンション（MQA）** — 全 ![](images/image13.png) クエリヘッド（![](images/image40.png)、MQA）または ![](images/image14.png) グループ内（![](images/image41.png)、GQA）で単一のキー・バリュー射影集合 ![](images/image39.png) を共有し、デコード時の KV キャッシュ容量と HBM ビデオメモリからの帯域トラフィックを大幅に削減する手法39。  
* **マルチヘッド潜在アテンション（Multi-Head Latent Attention, MLA）** — 隠れ状態を単一の低ランクベクトル ![](images/image42.png)（![](images/image43.png)）へ射影し、Decoupled RoPE 位置符号化用に小次元分岐を別途設ける機構。推論時は圧縮潜在のみをキャッシュし、モデル全体で KV キャッシュメモリを 93.3%（128ヘッド MHA 比で1層あたり最大 98.24%）削減する50。  
* **グループ相対方策最適化（Group Relative Policy Optimization, GRPO）** — 独立したクリティックネットワーク（価値モデル）を用いず、単一プロンプトに対する ![](images/image45.png) 本の生成軌跡グループ内で報酬を標準化してアドバンテージ ![](images/image44.png) を推定する強化学習アルゴリズム53。  
* **線形アテンションにおけるデルタ則（DeltaNet / Gated DeltaNet / KDA）** — 加法的書き込み ![](images/image46.png) を減衰付き一般化ハウスホルダー鏡映 ![](images/image47.png) に置き換え、新しい値 ![](images/image49.png) を書き込む前にキー ![](images/image48.png) の下に保存された古い値を消去する機構（ここで ![](images/image50.png) は GDN ではスカラー ![](images/image51.png)、KDA では対角行列 ![](images/image52.png)）24。  
* **離散テキスト拡散（Masked / Uniform Diffusion Language Models, dLLM / MDM / UDLM）** — 双方向トランスフォーマーに基づき、重み付き変分尤度下界を最小化することで \[MASK\] マスク（MDM：MDLM、LLaDA、Dream、Mercury）またはランダム語彙置換（UDLM）からトークンを並列復元する非自己回帰言語モデル35。  
* **表現アライメント（Representation Alignment, REPA / JEPA）** — 学習原理のファミリー：視覚世界理解（I-JEPA、V-JEPA）ではピクセルを生成せず EMA エンコーダ空間内でマスクブロックの隠れ表現を予測し、拡散生成（REPA）では DiT の中間層を事前学習済み視覚教師（たとえば DINOv2）の特徴量へコサイン類似度で整合させる36。  
* **多様体拘束ハイパー接続（Manifold-Constrained Hyper-Connections, mHC）** — トランスフォーマーの残差ストリームを単一ベクトル ![](images/image17.png) から ![](images/image53.png) 本の並列レーン ![](images/image54.png) へ拡張し、レーン混合行列を Sinkhorn–Knopp アルゴリズムにより二重確率行列の Birkhoff 多面体へ射影することで任意深度での非膨張信号伝播（![](images/image55.png)）を保証する機構2。  
* **構造化状態空間モデル（Structured State Space Models, SSM / S4 / Mamba）** — ステップ ![](images/image57.png) で離散化された線形力学系 ![](images/image56.png)。選択的 SSM（Mamba-1/2/3）ではパラメータ ![](images/image58.png) が入力に依存し、学習時は ![](images/image6.png) に線形な並列計算、推論時は1ステップあたり定数メモリ ![](images/image59.png) を実現する32。  
* **マルチトークン予測（Multi-Token Prediction, MTP）** — 共有モデル幹部の上にカスケードヘッドを配置し、複数の将来テキストトークンまたは RVQ 音声コードブックの残差レベルを予測する学習・自己投機的デコードアーキテクチャ29。  
* **直交化行列モーメンタム（Orthogonalized Matrix Momentum, Muon / MuonClip）** — 2次元行列層向けオプティマイザであり、座標別勾配スケーリングを Newton–Schulz 多項式反復によるモーメンタム行列 ![](images/image60.png) の近似直交化（![](images/image61.png)）へ置き換え、更新ステップの特異値スペクトルを平坦化する65。  
* **深さ方向アテンション付き残差接続（Attention Residuals, AttnRes）** — 全前段層出力の固定和を深さ軸方向（前段ブロック群にわたる）の学習可能ソフトマックスアテンションで置き換え、深い Pre-LN トランスフォーマーにおける特徴ノルム希釈を解消する機構34。  
* **全二重音声対音声モデル（Full-Duplex Speech-to-Speech, STS）** — ターン交代の発話分割を行わず、ユーザの入力音声トークンストリームを同期処理しながら「内的独白」（テキスト）と応答音声トークンの並列ストリームを生成し、160–205 ms の遅延で割り込みと相槌に対応するアーキテクチャ（Moshi、PersonaPlex、NemotronLabs VoiceChat）68。  
* **回転位置埋め込み（Rotary Position Embedding, RoPE / p-RoPE / 3D-RoPE / TMRoPE）** — クエリ座標 ![](images/image62.png) とキー座標 ![](images/image63.png) のペアを角度 ![](images/image64.png) で回転させることで内積 ![](images/image65.png) が相対変位 ![](images/image66.png) のみに依存するよう符号化する方式。部分空間の一部のみを回転する方式（![](images/image67.png)\-RoPE）や動画・音声の時空間軸（3D-RoPE、TMRoPE）へ一般化される71。  
* **スパース専門家混合（Sparse Mixture-of-Experts, MoE / LatentMoE）** — 密 FFN 層を ![](images/image68.png) 個のエキスパートサブネットワークプールで置換し、トークンごとに ![](images/image69.png) 個のエキスパートを活性化する手法。**LatentMoE** では入力ベクトルをまず低次元潜在へ圧縮し、重み読み出しトラフィックとサーバ間 All-to-All 転送を削減する27。  
* **ハードウェア整合スパースアテンション（NSA / DSA / CSA）** — 階層的ブロック圧縮または軽量インデクサ（lightning indexer）を用いてクエリごとに上位 ![](images/image2.png) 個のキーを選択し、アテンション計算量を ![](images/image1.png) から ![](images/image70.png) へ削減する学習可能スパースアテンション機構（Native Sparse Attention、DeepSeek Sparse Attention、Compressed Sparse Attention）31。  
* **再帰深度（ループ型）トランスフォーマー（Looped / Recurrent-Depth Transformer, PLT）** — 深さ方向で重みを共有し、共有層ブロックへ隠れ状態を ![](images/image11.png) 回通過させるアーキテクチャ（Huginn、Ouro）。**Parallel Loop Transformer（PLT）**では隣接トークンの逐次反復を1回の並列パスへパイプライン化する（Cross-Loop Parallelism）3。  
* **整流フローと Flow Matching（Flow Matching / Rectified Flow）** — データとガウス雑音間の線形補間 ![](images/image72.png) に沿った速度場の直接回帰によって生成 ODE ![](images/image71.png) を学習し、少数のオイラー法ステップで高速な決定的生成を可能にする手法5。  
* **トークン・継続時間トランスデューサ（Token-and-Duration Transducer, TDT）** — ストリーミング ASR デコーダ RNN-T の拡張であり、サブワードトークンとそれが覆う音響フレーム数 ![](images/image73.png) を同時予測して、推論時に定常区間や無音をスキップする機構79。

## **1958**

**ドメイン：** Foundations  
人工ニューラルネットワークのパラメトリック学習の出発点は、Frank Rosenblatt による *Psychological Review* 誌への論文 *「The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain」*（No. 1）の発表と、Cornell Aeronautical Laboratory における Mark I Perceptron マシンのハードウェア実装（それに先立ち IBM 704 メインフレーム上でシミュレーションされた）であった82。McCulloch と Pitts（1943）の固定論理素子とは異なり、Rosenblatt のパーセプトロンは感覚網膜（![](images/image74.png)\-ユニット）、ランダムな非線形連想射影層（![](images/image75.png)\-ユニット、特徴 ![](images/image76.png)）、および分離超平面を定義する学習可能閾値加算器（![](images/image11.png)\-ユニット）を分離した：  
![](images/image77.png)  
誤差訂正則は、![](images/image80.png) となる誤分類標本 ![](images/image79.png) に対してのみ公式 ![](images/image81.png) で重み ![](images/image78.png) を更新した83。同じ1958年には John von Neumann の遺作モノグラフ *「The Computer and the Brain」*（No. 2）が刊行され、脳のシナプス記憶が持つ超並列・低周波アーキテクチャとデジタル計算機の逐次ボトルネックを初めて対比した。Rosenblatt は1958年時点ででに多層スキームを検討していたが、隠れ層に対する微分可能な信用割当てアルゴリズムを欠いていた7。

## **1959**

**ドメイン：** Encoder Foundations  
1959年には将来の深層ネットワークを支える三つの概念的柱が登場した。視覚フィルタの神経生理学的階層、並列カスケード認識、そして時間を通じた評価関数のブートストラッピングである。David Hubel と Torsten Wiesel は *The Journal of Physiology* 誌の論文（No. 3）において、ネコの線条皮質に局所的な方位選択的受容野を発見し、これが畳み込みカーネルの生物学的原型となった85。同時に Oliver Selfridge は Teddington シンポジウムで **Pandemonium** アーキテクチャ（No. 4）を発表した。「特徴デーモン」、それらを重み付けする「認知デーモン」、および最大応答 ![](images/image82.png) を選択する最上位「決定デーモン」からなる並列階層である87。同年 Arthur Samuel は *IBM Journal of Research and Development* 誌に自己学習チェッカープログラムに関する著名論文（No. 5）を発表し、*machine learning* の語を定着させるとともに、現在局面と次局面の評価値の差によって評価多項式の重みを更新する手法——時間差分学習（TD 学習）および強化学習クリティックの直接の原型——を導入した。

## **1960**

**ドメイン：** Foundations Optimization  
パーセプトロンの不連続な閾値規則から滑らかな勾配最適化への移行を果たしたのは、適応線形ノード **ADALINE** と最小二乗平均アルゴリズム **LMS**（Widrow–Hoff / デルタ則、No. 6）を発表した Bernard Widrow と Marcian Hoff であった88。ADALINE の核心的革新は、二値閾値量子化器の*前段*にある連続線形出力 ![](images/image83.png) から誤差を計算した点にある。瞬時二乗誤差 ![](images/image84.png) 上の確率的勾配降下法は古典的デルタ則を与える：  
![](images/image85.png)  
行列連想記憶向けに ![](images/image86.png) の形へ書き換えられたまさにこの方程式こそが、現代の線形トランスフォーマー **DeltaNet** および **Gated DeltaNet**（2024–2026）の礎をなしている25。同じ1960年、Henry Kelley は *ARS Journal* 誌に論文 *「Gradient Theory of Optimal Flight Paths」*（No. 7）を発表し、力学系の軌跡に沿って評価汎関数の微分を逆伝播させる連続随伴方程式法を導出した。これは誤差逆伝播法と Neural ODE 双方の解析的先駆であった7。

## **1961**

**ドメイン：** Loops Memory Foundations  
1961年、ドイツのサイバネティクス研究者 Karl Steinbuch は *Kybernetik* 誌創刊号に論文 *「Die Lernmatrix」*（「学習行列」、No. 8）を発表し、導体クロスバー格子上の最初のヘテロ連想記憶行列アーキテクチャを提示した91。Steinbuch の行列では入力特徴ベクトル ![](images/image87.png) とクラス符号 ![](images/image88.png) が局所ヘブ則型規則 ![](images/image89.png) で結合され、検索は最大値競合選択を伴う並列行列ベクトル積 ![](images/image90.png) で実行された。代数的に見れば「学習行列」は現代の線形キー・バリュー連想記憶 ![](images/image91.png) の原型を据えたものである。同年 Eduardo Caianiello は *Journal of Theoretical Biology* 誌（No. 9）において、ニューラルネットワーク力学を二つの結合した時間尺度——活性化緩和のための高速な「ニューロン方程式」とシナプス重み可塑性のための緩慢・断熱的な「記憶方程式」——に分離した。

## **1962**

**ドメイン：** Foundations Encoder  
1962年4月、数学者 Albert Novikoff は**パーセプトロン収束定理**の厳密かつ簡潔な証明を提示した（No. 10；関連する上界は同年 H. D. Block によっても発表された、No. 13）92。Novikoff は、入力ノルムが有界 ![](images/image93.png) な標本 ![](images/image92.png) が単位ベクトル ![](images/image94.png)（![](images/image95.png)）によって正のマージン ![](images/image96.png) で線形分離可能であるならば、ゼロベクトル ![](images/image97.png) から開始したパーセプトロンアルゴリズムは高々 ![](images/image98.png) 回の更新で終了することを示した。誤分類のたびにオラクルとの内積は少なくとも ![](images/image99.png) 増加する（![](images/image100.png)）一方、誤り条件 ![](images/image101.png) によりノルム二乗の増加は上から ![](images/image102.png) で抑えられ（![](images/image103.png)）、結果として空間次元 ![](images/image104.png) に完全に依存しない上界が導かれる83：  
![](images/image105.png)  
同年、Frank Rosenblatt の集大成モノグラフ *「Principles of Neurodynamics」*（No. 11）、Bernard Widrow の区分線形アーキテクチャ **MADALINE**（No. 12）、および視覚野における*単純細胞*（局所線形エッジ検出器）と*複雑細胞*（空間不変プーリング）の交互構造を記述した Hubel と Wiesel の古典論文（No. 14）が発表された87。

## **1963**

**ドメイン：** Foundations Optimization  
分離マージン ![](images/image99.png) の幾何学を発展させ、Vladimir Vapnik と Alexander Lerner は *Avtomatika i Telemekhanika*（*Automation and Remote Control*）誌に論文 *「Pattern Recognition Using Generalized Portraits」*（No. 15）を発表した97。任意の分離超平面を探す代わりに、著者らは一意な**最大マージン超平面**（サポートベクターマシン SVM の線形原型）を求める二次最適化問題を定式化し、その法線ベクトルが標本の極端なサポートベクター ![](images/image106.png) のみで展開されることを示した。こうして分類器容量の尺度として重みノルム ![](images/image107.png) を制御する原理が学習理論へ導入された。同年 Steinbuch と Piske は *IEEE Transactions on Electronic Computers* 誌に雑音信号下の連続記憶行列解析を発表し（No. 16）、Stuart Dreyfus は動的計画法を通じて随伴乗数の連鎖律導出を簡略化した（No. 17）7。

## **1964**

**ドメイン：** Optimization Foundations  
1964年には現代の深層学習フレームワークでそのまま稼働している三つの数学ツールが創出された。Boris Teodorovich Polyak は *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki*（*USSR Computational Mathematics and Mathematical Physics*）誌において、悪条件の谷間型問題における勾配降下を加速する慣性**「重い球」法（Heavy-Ball Momentum）**（No. 18）を発表した100：  
![](images/image108.png)  
慣性項 ![](images/image109.png) は勾配の横断振動を抑制し、二次問題の実効条件数を ![](images/image110.png) から ![](images/image111.png) へ縮減する。同時に Mark Aizerman、Emmanuil Braverman、Lev Rozonoer は *Avtomatika i Telemekhanika* 誌に**ポテンシャル関数法**（No. 19）——将来の線形アテンションのカーネル分解へ直結する*カーネルトリック* ![](images/image112.png) の厳密な正当化——を導入した20。同年 Robert Wengert は *Communications of the ACM* 誌（No. 20）において基本演算列上の**フォワードモード自動微分（Forward-Mode AD）**のプログラムアルゴリズムを発表した。

## **1965**

**ドメイン：** Foundations Optimization  
1965年、Alexey Grigorievich Ivakhnenko と Valentin Grigorievich Lapa はモノグラフ *「Cybernetic Predicting Devices」*（No. 21）を刊行し、任意の隠れ層数を持つ**深層多層パーセプトロン**の層別学習に対する史上初の実働アルゴリズムを記述した7。ネットワークの各ノードは入力の乗法積を含む Kolmogorov–Gabor 二次多項式（![](images/image113.png) — ゲーティングブロック GLU および SwiGLU の代数的先駆）を計算し、係数は最小二乗法で求められ、次層を構築する前に検証標本で過学習ニューロンを淘汰した7。  
並行して Thomas Cover は *IEEE Transactions on Electronic Computers* 誌で**線形分離容量に関する Cover の定理**（No. 22）を証明した。![](images/image115.png) 内の一般の位置にある ![](images/image114.png) 点の線形実現可能な二値分割の総数は ![](images/image116.png) に等しく、![](images/image118.png) のとき全 ![](images/image117.png) 通りの二分法のちょうど半分を占めるが、![](images/image119.png) で指数関数的にゼロへ収束する。この幾何学的事実が MLP や MoE の隠れ層における広幅特徴射影の必要性を説明している。同年はさらに Nils Nilsson の古典書籍 *「Learning Machines」*（No. 23）88 と線形不等式系向け Ho–Kashyap 勾配法（No. 24）によって彩られた。

## **1966**

**ドメイン：** Optimization Foundations  
1966年、Yakov Zalmanovich Tsypkin は論文 *「Adaptation, Learning and Self-Learning in Automatic Systems」*（*Avtomatika i Telemekhanika*、No. 25）において、パーセプトロン・ADALINE・フィルタリングの散在する規則を、Robbins–Monro 再帰確率近似 ![](images/image121.png) による**損失関数の期待値（平均リスク）最小化** ![](images/image120.png) という単一の変分問題へ帰着させた105。この定式化は現代のニューラルネットワーク最適化理論の標準言語となった。同年 Emmanuil Braverman はポテンシャル関数法を自己学習および教師なしクラスタリングへ拡張し（No. 26）20、Lawrence Fogel、Alvin Owens、Michael Walsh は勾配不要の進化的探索の分野を開くモノグラフ *「Artificial Intelligence through Simulated Evolution」*（No. 27）を刊行した。

## **1967**

**ドメイン：** Foundations Optimization  
1967年6月、甘利俊一は *IEEE Transactions on Electronic Computers* 誌に論文 *「A Theory of Adaptive Pattern Classifiers」*（No. 28）を発表した。これは線形非分離分布上で非線形隠れ層を持つ多層ニューラルネットワークの学習に**エンドツーエンド確率的勾配降下法（end-to-end SGD）**を適用した史上初の研究である7。閾値ステップを滑らかな微分可能活性化関数で置き換えることで、甘利は隠れ重み ![](images/image122.png) を修正する連鎖律を導出し、1986年の *Nature* 論文より19年も前に5層分類器を実験的に学習させた7。  
同年、将来にわたり極めて重要な二論文が登場した。Thomas Cover と Peter Hart が最近傍規則の漸近誤差上界（![](images/image123.png)、No. 29）を証明してベクトル検索と RAG システムの理論基盤を据えた一方、Richard Sinkhorn と Paul Knopp は *Pacific Journal of Mathematics* 誌において正行列の行と列を交互に正規化して二重確率行列へ収束させる定理と反復アルゴリズムを発表した（No. 30）。これこそ2025–2026年の転換期に DeepSeek アーキテクチャの多レーン **mHC** ハイパー接続の安定性を保証した **Sinkhorn–Knopp** 演算子そのものである2。

## **1968**

**ドメイン：** Foundations Loops  
1968年、Alexey Ivakhnenko は *Avtomatika* 誌において**データ処理グループ法（Group Method of Data Handling, GMDH）**を定式化し（No. 31）104、独立した検証集合上での最良ニューロン正則選択と深さの早期打ち切りを伴う深層多項式ネットワークの自動成長を体系化した。並行して Stephen Grossberg は *PNAS* 誌に非線形連想学習モデル **Outstar** および短期記憶（STM）と長期記憶（LTM）の微分方程式系を発表し（No. 32）109：  
![](images/image124.png)  
入力パターンの空間比率に対するシナプス重みの無条件収束を証明した。同年 Vladimir Vapnik と Alexey Chervonenkis は *Doklady Akademii Nauk SSSR*（*Proceedings of the USSR Academy of Sciences*）誌において事象クラス上での経験頻度から確率への一様収束定理を発表し、関数族の容量を測る組合せ論的尺度である **Vapnik–Chervonenkis 次元（VC 次元）**を導入した（No. 33）。

## **1969**

**ドメイン：** Foundations Encoder Optimization  
1969年、Marvin Minsky と Seymour Papert は分析モノグラフ *「Perceptrons: An Introduction to Computational Geometry」*（No. 34）を刊行した7。群不変性理論を用いて、著者らは有界次数の局所特徴を持つ単層パーセプトロンがパリティ述語（2ビット **XOR** を含む）や位相的連結性述語を実現できないことを厳密に証明した。著者らは多層ネットワークがこの制約を免れると注記していたものの、隠れ層を学習する効率的アルゴリズムが欧米で広く知られていなかったため、英語圏学術界においてコネクショニズムへの関心が急速に冷却した7。  
しかし同じ1969年に現代深層学習の二つの鍵となる要素が発表されている。Arthur Bryson と Yu-Chi Ho は著書 *「Applied Optimal Control」*（No. 35）において多段カスケードを通じたラグランジュ乗数逆伝播の明示的離散公式 ![](images/image125.png) を書き下した7。同時に福島邦彦は論文 *「Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements」*（*IEEE Transactions on Systems Science and Cybernetics*、No. 36）85 で**アナログ半波整流素子** ![](images/image126.png) を備えた多層視覚ネットワークを導入し、歴史上初めて多層ニューラルネットワークに **ReLU** 活性化関数を採用した7。

## **1970**

**ドメイン：** Foundations Optimization  
1970年、フィンランドの数学者 Seppo Linnainmaa はヘルシンキ大学で修士論文を審査通過させ（No. 37）7、任意の計算グラフに対する**リバースモード自動微分（Reverse-Mode Automatic Differentiation）**の一般アルゴリズムを初めて定式化し機械語で実装した。スカラー損失関数 ![](images/image127.png) の計算が基本ノード ![](images/image128.png)（![](images/image129.png)）へ分解されるとき、![](images/image130.png) から ![](images/image131.png) への逆方向パスは偏微分を再帰的に累積する：  
![](images/image132.png)  
任意のパラメータ数 ![](images/image134.png) に対する完全勾配ベクトル ![](images/image133.png) の計算は、1回の順伝播演算数の定数倍しか要しない114。同じ1970年、Broyden、Fletcher、Goldfarb、Shanno が独立に2次準ニュートン法 **BFGS** を導出し（No. 38）、Ivakhnenko は国際誌 *Automatica* に深層ネットワークの発見的自己組織化のレビューを発表した（No. 39）115。

## **1971**

**ドメイン：** Foundations Memory  
1971年10月、Alexey Ivakhnenko は *IEEE Transactions on Systems, Man, and Cybernetics* 誌に論文 *「Polynomial Theory of Complex Systems」*（No. 40）を発表し115、検証標本上の正則化特徴選択を伴う GMDH 法による **8層深層**順伝播ネットワークの構築と学習を詳述した7。本論文は実用的な8層深層アーキテクチャの学習例として国際文献で最も初期に広く引用された成果の一つとなった7。  
同年 David Marr は *Philosophical Transactions of the Royal Society B* 誌に海馬の数学モデル *「Simple Memory: A Theory for Archicortex」*（No. 41）を発表した7。Marr は高次元空間での入力ベクトルのスパース符号化を局所ヘブ可塑性と適応的抑制閾値と組み合わせることで、単一パスで多数のエピソード連想を記憶し部分的手がかりから誤りなく復元できることを示した。この原理は現代のスパースな外部・パラメトリック記憶モジュールの根底をなしている。

## **1972**

**ドメイン：** Loops Memory  
1972年11月、甘利俊一は *IEEE Transactions on Computers* 誌に論文 *「Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements」*（No. 42）を発表し、Hopfield の論文より10年も前に、対称重み行列による静的アトラクタと非対称行列による系列の動的連鎖の双方について離散再帰連想ネットワーク（**Amari–Hopfield ネットワーク**）の安定性方程式を導出した7：  
![](images/image135.png)  
同じ1972年、Teuvo Kohonen が *IEEE Transactions on Computers* 誌で独立に相関行列記憶を導入し（No. 43）118、James Anderson が *Mathematical Biosciences* 誌で線形閾値相互作用記憶を記述（No. 44）、中野馨が連想システム **Associatron** を構築した（No. 45）7。また Hugh Wilson と Jack Cowan は *Biophysical Journal* 誌で結合した興奮性・抑制性ニューロン集団の非線形 ODE 系（![](images/image136.png)、No. 46）を導出し、振動のリミットサイクルと多安定記憶ヒステリシスの結びつきを解析的に証明した119。

## **1973**

**ドメイン：** Encoder Loops  
1973年、Christoph von der Malsburg は *Kybernetik* 誌に論文 *「Self-Organization of Orientation Sensitive Cells in the Striate Cortex」*（No. 47）を発表し115、局所特徴検出器の**競合学習**をコンピュータ上で初実証した。近距離皮質内興奮、側抑制、および**各ニューロンの入力シナプスの ![](images/image137.png)\-ノルム保存**（![](images/image138.png)）付きヘブ則を組み合わせることで、von der Malsburg は教師なしでの秩序立った方位コラム地図の自発的形成を示した。  
同時に Stephen Grossberg は *Studies in Applied Mathematics* 誌で乗法的飽和と除算的側抑制を伴う**シャント型再帰ネットワーク**の厳密解析を発表した（No. 48）109。シグモイド伝達特性こそが小振幅背景雑音を抑制し、入力全体の輝度が任意に増大しても飽和することなくパターンの相対コントラストを保存することを証明し、活性化正規化層の理論基盤を築いた。Hugh Wilson と Jack Cowan は集団力学を皮質・視床の空間連続神経場へ一般化した（No. 49）124。

## **1974**

**ドメイン：** Foundations Optimization Loops  
1974年、Paul Werbos はハーバード大学で博士論文 *「Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences」*（No. 50）を審査通過させた7。Werbos は「動的フィードバック」法——非線形ノードを持つ任意の多層ネットワークを通じて目的関数の微分を連鎖逆伝播する明示公式——を定式化し、1980年代初頭のニューラルネットワークへの直接適用の土台を整えた115。  
同年、物理学者 William Little は *Mathematical Biosciences* 誌に論文 *「The Existence of Persistent States in the Brain」*（No. 51）を発表し126、**イジングスピン系**の統計物理学と確率的再帰ニューラルネットワークの直接対応を確立した。シナプス雑音の有効温度 ![](images/image139.png) とニューロンのロジスティック発火確率 ![](images/image140.png) を導入し、Little は長期記憶をマルコフ遷移行列の縮退した最大固有状態として記述し、ボルツマンマシンおよび熱力学的生成モデルの基礎を築いた。

## **1975**

**ドメイン：** Encoder Memory Foundations  
1975年、福島邦彦は *Biological Cybernetics* 誌に多層自己組織化ネットワーク **Cognitron**（No. 52）を発表した86。Cognitron では局所的な興奮性・抑制性受容野がシャント除算比 ![](images/image141.png) と近傍内で最も活性の高いニューロンのシナプスのみを競合強化する機構と組み合わされたが、平面全体での重み共有はまだなく画像の平行移動への感度が課題として残った129。  
並行して隣接領域で三つの画期的研究が登場した。James Albus が重なり合う粗い受容野を持つ高速局所ハッシュ小脳制御アーキテクチャ **CMAC** を創案（No. 53）130、David Sherrington と Scott Kirkpatrick がランダムな符号交代結合 ![](images/image142.png) を持つ可解な **SK スピングラス**モデルを *Physical Review Letters* 誌に導入（No. 54）126（その解析的レプリカ法はニューラルネットワークの相転移と記憶容量計算の基盤となった）、そして John Holland が遺伝的アルゴリズムの数学を確立するモノグラフ *「Adaptation in Natural and Artificial Systems」*（No. 55）を刊行した。

## **1976**

**ドメイン：** Optimization Loops Foundations  
1976年6月、Seppo Linnainmaa は国際誌 *BIT Numerical Mathematics* に英語論文 *「Taylor Expansion of the Accumulated Rounding Error」*（No. 56）を発表した23。計算グラフ上の完全な1次・高次リバース微分アルゴリズムに加え、Linnainmaa は逆伝播の基本的なメモリ問題——すべての演算の中間状態を保持する必要性とピークメモリ消費の削減策——を初めて解析し、現代の活性化選択的再計算技術（**activation / gradient checkpointing**、特に Ring Attention や DeepSeek mHC の学習で使用2）を先取りした。  
同年 Stephen Grossberg は *Biological Cybernetics* 誌の2部構成論文（No. 57）126 において**安定性・可塑性ジレンマ（stability–plasticity dilemma）**（既学習表現を破滅的に破壊することなく新クラスへ追加学習するにはどうすべきか）を定式化し、トップダウン期待によるボトムアップ特徴の共鳴フィルタリング機構（**Adaptive Resonance Theory, ART**）を提案した。また David Willshaw と Christoph von der Malsburg は網膜の連続位相写像の自己組織化シナプスモデルを構築した（No. 58）。

## **1977**

**ドメイン：** Loops Memory Optimization  
1977年、James Anderson、Jack Silverstein、Stephen Ritz、Randall Jones は *Psychological Review* 誌にカテゴリ記憶の非線形再帰モデル **Brain-State-in-a-Box（BSB）**（No. 59）122 を発表した。これは正帰還軌跡を単位超立方体 ![](images/image143.png) の壁内に閉じ込める：  
![](images/image144.png)  
対称ヘブ結合行列 ![](images/image145.png) は主固有ベクトルに沿った射影を増幅し、状態が純粋な離散記憶プロトタイプに対応する超立方体の頂点へ落ち着くまで発展させる。同年、甘利俊一は側抑制を持つ連続神経場における局在興奮（作業記憶の「バンプ」）の標準数学理論を発表し（No. 60）124、Teuvo Kohonen はモノグラフ *「Associative Memory」*（No. 61）を刊行、Arthur Dempster、Nan Laird、Donald Rubin は *JRSS-B* 誌においてイェンセン変分下界を通じた潜在変数モデルの尤度最大化アルゴリズムである **EM アルゴリズム**（No. 62）——MoE および変分オートエンコーダ学習の解析基盤——を定式化した。

## **1978**

**ドメイン：** Memory Loops Foundations  
1978年、William Little と Gordon Shaw は *Mathematical Biosciences* 誌に論文 *「Analytic Study of the Memory Storage Capacity of a Neural Network」*（No. 63）127 を発表した。可塑性結合を持つ確率的ニューラルネットワークの線形化モデルを解析的に解くことで、著者らは分散ニューラル記憶の情報容量がニューロン数 ![](images/image114.png) ではなく**シナプス数** ![](images/image146.png) に比例してスケールすることを厳密に示した127。現代工学において、単一トークン処理には少数の活性ニューロン部分集合で十分であるにもかかわらず、世界知識の記憶にはスパース MoE アーキテクチャで総重みパラメータ数を数千億〜数兆へスケールさせる必要がある理由を説明するのがまさにこの法則である。  
同年 Gideon Schwarz は *Annals of Statistics* 誌でパラメトリックモデルの次元選択向けベイズ情報量規準 **BIC** を導入し（No. 64）、Stephen Grossberg は作業記憶における系列の階層的チャンキング理論を提示（No. 65）109、福島邦彦は深層教師なし自己学習向けの平均二乗型シナプス則を改良した（No. 66）129。

## **1979**

**ドメイン：** Encoder Foundations  
1979年10月、福島邦彦は日本の学術誌 *電子通信学会論文誌*（Vol. J62-A, No. 10, pp. 658–665）に、入力パターンの空間移動に不変な史上初の深層畳み込みニューラルネットワーク **ネオコグニトロン（Neocognitron）** に関する第1論文を発表した（No. 67）7。Hubel と Wiesel の発見に着想を得て、福島はネットワークを2種類の層ペアの多段交互構造として設計した。すなわち、同一平面内の全ニューロンが*厳密に等しい共有重み*（weight sharing）を持ち2次元場の各点で局所特徴を抽出する ![](images/image74.png)**\-細胞**面（ReLU 整流付き2D畳み込み演算）、および ![](images/image74.png)\-細胞の局所近傍応答を解像度削減とともに集約する ![](images/image147.png)**\-細胞**面（空間プーリング演算）であり、これにより細部の相対幾何学を失うことなく許容位置ずれ誤差が層ごとに滑らかに蓄積される87。同年 Leon Cooper、F. Liberman、Erkki Oja は *Biological Cybernetics* 誌に視覚野ニューロン選択性形成のシナプスモデルを発表した（No. 68）。

## **1980**

**ドメイン：** Encoder Optimization  
1980年4月、福島邦彦による古典的英語論文 *「Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position」*（No. 69）86 が *Biological Cybernetics* 誌（Vol. 36, pp. 193–202）に掲載され、畳み込み–プーリング階層が世界全体の研究コミュニティに知れ渡った。局所窓 ![](images/image150.png) 内の二乗平均平方根活動 ![](images/image149.png) による除算抑制の下での、層 ![](images/image19.png) の特徴面 ![](images/image2.png) の位置 ![](images/image148.png) における ![](images/image74.png)\-細胞の応答は次式で与えられた：  
![](images/image151.png)  
こうして深層視覚ネットワークの構造トポロジー全体——重み共有を伴う多チャネル2D畳み込み、整流 ![](images/image152.png)、局所二乗平均平方根正規化、および空間プーリング——が完全に構築され、あとは局所自己組織化則を大域勾配降下法に置き換える段階を待つばかりとなった87。同年 Stephen Grossberg は *Psychological Review* 誌に共鳴認知コードの総括論文を発表し（No. 70）、Walter Baur と Volker Strassen は著名な代数計算量定理（Baur–Strassen の定理、No. 71）——算術回路上の任意の多変数有理関数の勾配計算は関数自身の計算演算数の高々5倍で済む——を証明した114。

## **1981**

**ドメイン：** Memory Loops Optimization  
1981年、Geoffrey Hinton と James Anderson は綱領的論文集 *「Parallel Models of Associative Memory」*（No. 72）140 を編纂し、記号的局在ノード（「1概念＝1細胞」）から、各概念が多数要素の活動パターンによって符号化され微小特徴の類似度による自動汎化をもたらす密な**分散ベクトル表現（distributed representations）**への転換を正当化した。同年 James McClelland と David Rumelhart は *Psychological Review* 誌に双方向層間フィードバックを備えた文字・単語知覚の**相互作用活性化モデル**を発表し（No. 73）、Andrew Barto、Richard Sutton、Peter Brouwer は *Biological Cybernetics* 誌に確率的行動生成とスカラー強化信号からの学習を統合する**連想探索ネットワーク**モデル（No. 74）——勾配型強化学習法の直接の先駆——を発表した。

## **1982**

**ドメイン：** Loops Memory Encoder Foundations  
1982年4月、John Hopfield は *PNAS* 誌に著名論文 *「Neural Networks and Physical Systems with Emergent Collective Computational Abilities」*（No. 75）124 を発表した。対称重み行列 ![](images/image154.png)（![](images/image155.png)）を持つ二値再帰ネットワーク ![](images/image153.png) に明示的な物理的 **リアプノフエネルギー関数**を割り当て：  
![](images/image156.png)  
Hopfield は非同期閾値更新 ![](images/image158.png) の下でエネルギーが単調非増加（![](images/image157.png)）となり、連想記憶アトラクタである局所極小へ収束することを証明した（古典的二値版の容量は無相関パターン約 ![](images/image159.png) 個だが、2016–2020年の現代的指数型 Hopfield ネットワークは指数容量を持ちトランスフォーマーのソフトマックスアテンションと等価である142）。  
同じ1982年、Paul Werbos は IFIP 会議で誤差逆伝播法の人工ニューラルネットワークへの直接適用を初めて明示的に発表し（No. 76）7、Teuvo Kohonen が位相的**自己組織化特徴マップ（SOM）**を創出（No. 77）、Erkki Oja がデータ共分散行列の主固有ベクトルを抽出する局所正規化可塑性則 ![](images/image160.png)（**Oja の規則**、ニューラル PCA、No. 78）を導出した。さらに Bienenstock、Cooper、Munro が動的閾値を持つ非線形シナプス修正則 **BCM** を提案し（No. 79）、David Marr の基礎的著作 *「Vision」*（No. 80）が遺作として刊行された。

## **1983**

**ドメイン：** Optimization Loops  
1983年、Yurii Evgenievich Nesterov は *Doklady Akademii Nauk SSSR*（*Soviet Mathematics Doklady*, 27(2), 372–376）に収束率 ![](images/image161.png) を達成する滑らかな凸関数の最適最小化法——**Nesterov 加速勾配法（NAG）**（No. 81）143——を発表した：  
![](images/image162.png)  
先読み慣性点 ![](images/image163.png) で勾配を計算することで損失地形の急カーブにおける軌跡補正がもたらされ、現代の SGD 改良版、NAdam、および Muon の直交化モーメンタムの標準となった。*Science* 誌5月号では Scott Kirkpatrick、Charles Gelatt、Mario Vecchi がメトロポリス遷移確率 ![](images/image164.png) を用いる確率的大域最適化 **焼きなまし法（Simulated Annealing）**（No. 82）144 を提示し、Andrew Barto、Richard Sutton、Charles Anderson が *IEEE TSMC* 誌に倒立振子課題上のニューラル **Actor–Critic** アーキテクチャを発表した（No. 83）144。

## **1984**

**ドメイン：** Foundations Loops Diffusion  
1984年11月、Leslie Valiant は *Communications of the ACM* 誌に論文 *「A Theory of the Learnable」*（No. 84）146 を発表し、**確率的近似正学習（PAC Learning）**の厳密な計算統計学的基盤——信頼度 ![](images/image166.png) で汎化誤差 ![](images/image165.png) を達成する標本・計算複雑性の定式化——を築いた。同年 John Hopfield は自らのモデルを滑らかな単調シグモイド ![](images/image167.png) と連続リアプノフ汎関数を持つ連続力学回路へ一般化し（No. 85）、Stuart と Donald の Geman 兄弟は *IEEE TPAMI* 誌において雑音画像のベイズ復元のためのギブス分布 ![](images/image168.png) 付きマルコフ確率場上の **ギブスサンプリング（Gibbs Sampling）** を導入（No. 86）、Teuvo Kohonen は増補モノグラフ *「Self-Organization and Associative Memory」*（No. 87）を刊行した。

## **1985**

**ドメイン：** Foundations Memory Diffusion  
1985年、David Ackley、Geoffrey Hinton、Terrence Sejnowski は *Cognitive Science* 誌に**ボルツマンマシン（Boltzmann machines）**の学習アルゴリズム（No. 88）146 を発表した。これは*隠れ変数* ![](images/image169.png) を備え、周辺化 ![](images/image171.png) によって可視ベクトル ![](images/image170.png) の分布をモデル化する確率的エネルギーベースネットワークである。対称重み ![](images/image172.png) に関するカルバック・ライブラーダイバージェンスの勾配は、二つの熱力学的状態におけるペアワイズ相関の差に帰着した：  
![](images/image173.png)  
長時間の MCMC アニーリングが全結合ボルツマンマシンの規模を制約したものの、生成ネットワークにおける深い分散表現学習の史上初の理論的に厳密な実証であった150。同じ1985年、パリの *Cognitiva 85* 会議における Yann LeCun（No. 89）と MIT レポート *「Learning-Logic」* における David Parker（No. 90）が独立して多層ネットワークの勾配逆伝播スキームを発表し、David Rumelhart と David Zipser が競合特徴クラスタリングを体系化した（No. 91）。

## **1986**

**ドメイン：** Foundations Loops Optimization  
1986年10月、David Rumelhart、Geoffrey Hinton、Ronald Williams は *Nature* 誌に著名論文 *「Learning Representations by Back-Propagating Errors」*（No. 92）を発表し、同時に PDP グループの全2巻基礎著作 *「Parallel Distributed Processing」*（MIT Press, No. 93）が刊行された7。著者らは滑らかな活性化 ![](images/image174.png) を持ち、感度ベクトルの再帰伝播：  
![](images/image175.png)  
によって学習される多層パーセプトロン（MLP）が中間層に非自明な意味表現を構築し非線形分離可能な述語を解くことを示した151。同じ PDP 著作の中で Paul Smolensky は層内結合を持たない二部エネルギーネットワーク **Harmonium**——厳密な1ステップ条件付き推論 ![](images/image176.png) を持つ**制限ボルツマンマシン（RBM）**と数学的に等価——を導入し（No. 94）、Michael Jordan は出力から文脈状態ベクトル ![](images/image177.png) へ帰還する再帰ネットワーク（**Jordan RNN**、No. 95）を提案、Terrence Sejnowski と Charles Rosenberg は英語テキストの音素転写合成器 **NETtalk**（No. 96）を実証した。

## **1987**

**ドメイン：** STT Loops Encoder  
1987年、Alexander Waibel、花澤利行、Geoffrey Hinton、鹿野清宏、Kevin Lang は音声の音素認識向け **時間遅れニューラルネットワーク（TDNN）**（No. 97）87 を創案した。音響フォルマントのシフトに不変かつ誤差逆伝播で学習可能な、時間軸に沿う初の重み共有1次元畳み込みネットワークである。同年 Geoffrey Hinton と David Plaut は論文 *「Using Fast Weights to Deblur Old Memories」*（No. 98）45 を発表し、各結合に緩慢な長期重みと急速減衰する文脈重み（**Fast Weights**）の対を付与した——現代の線形アテンションおよびテスト時学習層（TTT、Titans）の直接の概念的源流である。並行して Dana Ballard が AAAI 会議で**オートエンコーダのスタック**による深層階層のモジュラー層別事前学習を提案し（No. 99）、Gail Carpenter と Stephen Grossberg が適応共鳴アーキテクチャ **ART 1** を定式化（No. 100）110、Fernando Pineda が *Physical Review Letters* 誌で再帰アトラクタ不動点 ![](images/image178.png) に対する連続勾配逆伝播（**Recurrent Backpropagation**、No. 101）——平衡ネットワーク DEQ の解析的前駆——を導出した。

## **1988**

**ドメイン：** Encoder Optimization Loops  
1988年、Wei Zhang と共著者らは誤差逆伝播法で直接学習される文字認識向けの史上初の**2次元位置ずれ不変畳み込みニューラルネットワーク（Shift-Invariant 2D CNN）**を発表した（No. 102）20。David Broomhead と David Lowe は *Complex Systems* 誌で**動径基底関数ネットワーク（RBF Networks）** ![](images/image179.png) を導入した（No. 103）。学習理論では Richard Sutton が *Machine Learning* 誌に**時間差分学習 TD(![](images/image180.png))** に関する基礎論文（No. 104）152 を発表し、エピソード終了前にベルマン残差 ![](images/image181.png) によって予測器パラメータを更新する枠組みを確立した。同時に Hervé Bourlard と Yves Kamp は次元 ![](images/image182.png) の狭いボトルネックを持つ線形オートエンコーダが SVD の主特異部分空間への直交射影子を学習することを証明し（No. 105）、Bart Kosko が双方向ヘテロ連想記憶 **BAM** を導入した（No. 106）。

## **1989**

**ドメイン：** Encoder Foundations Optimization Loops  
1989年、Yann LeCun、Bernhard Boser、John Denker、Donnie Henderson、Richard Howard、Wayne Hubbard、Lawrence Jackel は *Neural Computation* 誌に論文 *「Backpropagation Applied to Handwritten Zip Code Recognition」*（No. 107）87 を発表し、共有 5×5 フィルタとサブサンプリング（ストライド 2）を持つ深層畳み込みネットワークを USPS 手書き郵便番号の正規化ピクセル上で直接学習させ、重みの空間共有による劇的な汎化向上を実証した。同年 George Cybenko（No. 108）および独立に Kurt Hornik、Maxwell Stinchcombe、Halbert White（No. 109）が、非多項式活性化を持つ2層パーセプトロンによるコンパクト集合上の連続関数の**普遍近似定理**を証明した。同年はさらに Ronald Williams と David Zipser による再帰ネットワークのオンライン学習アルゴリズム **RTRL**（No. 110）、Christopher Watkins の博士論文における **Q 学習**の創案（No. 111）、Dong Liu と Jorge Nocedal による限定メモリ法 **L-BFGS**（No. 112）153、および John Bridle による **Softmax** 関数の確率的解釈（No. 113）によって特徴づけられる。

## **1990**

**ドメイン：** Loops Optimization Foundations  
1990年、Jeffrey Elman は *Cognitive Science* 誌に論文 *「Finding Structure in Time」*（No. 114）154 を発表し、**単純再帰ネットワーク（Simple RNN / Elman Network）** ![](images/image183.png) を系列モデリングの基本ツールへ定着させるとともに、次単語予測の過程で隠れ空間に統語・意味クラスタが自発的に創発することを示した。Paul Werbos は *Proceedings of the IEEE* 誌においてグラフの段階的展開による**時間方向誤差逆伝播（BPTT）**の一般定式化を確定した（No. 115）。NIPS 会議では Yann LeCun、John Denker、Sara Solla がヘッセ行列対角成分 ![](images/image184.png) に基づく2次スパース重み剪定法 **Optimal Brain Damage（OBD）**（No. 116）——現代の LLM 圧縮アルゴリズムの直接の先駆——を提示した。並行して Jürgen Schmidhuber が**敵対的人工好奇心**の枠内で2ネットワークのミニマックスゲームを提案し（No. 117）7、Lars Hansen と Peter Salamon が**ニューラルネットワークアンサンブル**における誤差分散削減を正当化した（No. 118）。

## **1991**

**ドメイン：** MoE Loops Attention/LLM Foundations  
1991年には2024–2027年のフラッグシップモデルのアーキテクチャを決定づける三つの基礎機構が据えられた。Robert Jacobs、Michael Jordan、Steven Nowlan、Geoffrey Hinton は *Neural Computation* 誌に論文 *「Adaptive Mixtures of Local Experts」*（**初代 MoE**、No. 119）156 を発表した。二乗誤差の平均化をゲーティングネットワーク ![](images/image185.png) が支配する混合ガウス分布の対数尤度最大化へ置き換えることで：  
![](images/image186.png)  
事例に対する事後負担率が最大のエキスパートが主として勾配を受け取るようになり、入力空間の異なる領域に対するエキスパート ![](images/image187.png) の競合的専門化を実現した。  
同じ1991年6月、Sepp Hochreiter は Jürgen Schmidhuber の指導下で卒業論文（No. 120）を審査通過させ7、ヤコビ行列積 ![](images/image188.png) を通じて深層・再帰ネットワークにおける**勾配消失・爆発**の史上初の厳密解析を与えた。さらに1991年春、Schmidhuber は遅いネットワークがキーとバリューベクトルを動的生成してファストウェイト行列 ![](images/image189.png) の加法的上書きと読み出し ![](images/image190.png) を行う **Fast Weight Programmers** アーキテクチャ（No. 121；論文誌掲載 1992）7 を提案した——非正規化線形自己アテンションと数学的に同型な構成である22。同年は Mark Kramer の5層非線形オートエンコーダ（No. 122）および Hertz・Krogh・Palmer によるニューラルネットワーク統計力学の古典教科書（No. 123）で締めくくられた。

## **1992**

**ドメイン：** Optimization Loops Foundations  
1992年、Ronald Williams は *Machine Learning* 誌において分散削減用ベースライン ![](images/image191.png) 減算付きの **REINFORCE** 方策勾配推定量（No. 124）を発表し：  
![](images/image192.png)  
これが PPO および GRPO 手法による推論言語モデル最適化の直接の基盤となった53。同時に Jürgen Schmidhuber は *Neural Computation* 誌で**ニューラル履歴圧縮器（neural history compressor）**（No. 125）22——予測不能な（「驚くべき」）トークンのみを上位レベルへ渡す RNN の階層的自己教師あり事前学習と、続く深い教師から小型生徒ネットワークへの圧縮（「蒸留」）7——を導入した。Boris Polyak と Anatoli Juditsky は **SGD 重み軌跡の平均化** ![](images/image193.png) の漸近最適性を証明し（No. 126）——DINO・JEPA・拡散における EMA ターゲットの理論基盤——、Anders Krogh と John Hertz が重み減衰（**Weight Decay**、No. 127）による正則化を正当化、Boser・Guyon・Vapnik が COLT にて超平面マージンとカーネルトリックを結合した（No. 128）。

## **1993**

**ドメイン：** Encoder Foundations Optimization  
1993年、Jane Bromley、Isabelle Guyon、Yann LeCun と共著者らは NIPS で**シャムニューラルネットワーク（Siamese Networks）**（No. 129）を発表した。重みを共有する2つの同一畳み込みタワーが入力ペアをコサイン近接性の共通距離空間へ写像するパラダイムであり、現代のすべての対照エンコーダ（CLIP、SigLIP、密検索）の根底をなす。COLT 会議では Geoffrey Hinton と Drew van Camp が変分自由エネルギー ![](images/image194.png) の最小化による重みの最小記述長原理（**ニューラルネットワークの変分ベイズ推論**、No. 130）を定式化し、ELBO 汎関数を先取りした。同年 Andrew Barron は有界フーリエスペクトルノルムを持つ関数に対して2層ネットワークの近似率 ![](images/image195.png) が空間次元 ![](images/image104.png) に依存しないことを証明し（No. 131）、Babak Hassibi と David Stork はヘッセ剪定を完全非対角の **Optimal Brain Surgeon（OBS）**（No. 132）——現代の LLM 重み量子化器（GPTQ）の数理基盤——へ一般化した。

## **1994**

**ドメイン：** Loops MoE Optimization  
1994年、Yoshua Bengio、Patrice Simard、Paolo Frasconi は *IEEE Transactions on Neural Networks* 誌に厳密な定理 *「Learning Long-Term Dependencies with Gradient Descent is Difficult」*（No. 133）を発表し、非線形力学系の根本的ジレンマを証明した。双曲型アトラクタに雑音頑健に1ビットを保持するにはヤコビ固有値 ![](images/image196.png) が必要であるが、これは自動的に時間方向の誤差勾配の指数的減衰を引き起こす。同年 Michael Jordan と Robert Jacobs は専門家混合を高速 EM 学習付きのツリー構造**階層的専門家混合（HME）**へ一般化し（No. 134）、Barak Pearlmutter は2階微分行列を保存せずに ![](images/image198.png) 演算で厳密なヘッセ・ベクトル積を計算する微分演算子 ![](images/image197.png) を導出（No. 135）、Simon Haykin の基礎教科書 *「Neural Networks: A Comprehensive Foundation」* 初版（No. 136）が刊行された。

## **1995**

**ドメイン：** Foundations Diffusion Encoder  
1995年5月、Geoffrey Hinton、Peter Dayan、Brendan Frey、Radford Neal は *Science* 誌に**ヘルムホルツマシン**のアーキテクチャと2相 **Wake–Sleep** アルゴリズム（No. 137）を発表し、有向生成モデル ![](images/image199.png) と高速認識推論ネットワーク ![](images/image200.png) を対にした——変分オートエンコーダの直接の構造的前駆である。Anthony Bell と Terrence Sejnowski は非線形出力のエントロピー最大化によるブラインド信号分離アルゴリズム **InfoMax ICA** を創出（No. 138）、Corinna Cortes と Vladimir Vapnik はソフトマージン分類器 **Support-Vector Networks** を導入（No. 139）149、Yann LeCun と Yoshua Bengio は音声・画像向け 1D/2D 畳み込みアーキテクチャを体系化（No. 140）、Christopher Bishop は損失関数と正則化のベイズ的・確率的扱いを定着させた古典モノグラフ *「Neural Networks for Pattern Recognition」*（Oxford University Press, No. 141）88 を刊行した。

## **1996**

**ドメイン：** Encoder Foundations Loops  
1996年6月、Bruno Olshausen と David Field は *Nature* 誌（*「Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images」*、No. 142）において、過完備辞書と ![](images/image137.png)\-スパース性ペナルティ ![](images/image201.png) の下で自然画像の二乗再構成誤差を最小化すると局在方位ガボールウェーブレットが自発的に形成されることを示した——スパース符号化と現代の LLM 解釈可能性向けスパースオートエンコーダ（SAE）双方の数理基盤である。同年 Radford Neal はモノグラフ *「Bayesian Learning for Neural Networks」*（No. 143）で無限幅（![](images/image202.png)）のランダム初期化ニューラルネットワークが**ガウス過程（NNGP）**へ収束することを証明し、Christoph Goller と Andreas Küchler が非巡回グラフ・構文木上の誤差逆伝播を導入（No. 144）、Brian Ripley の著作 *「Pattern Recognition and Neural Networks」*（No. 145）が刊行された。

## **1997**

**ドメイン：** Loops Memory Optimization  
1997年11月、Sepp Hochreiter と Jürgen Schmidhuber は *Neural Computation* 誌に **Long Short-Term Memory（LSTM）** アーキテクチャ（No. 146）を発表した7。勾配消失を克服するため、著者らは縮小する非線形状態変換を時間方向単位ヤコビアンを持つ線形 **Constant Error Carousel（CEC）** ![](images/image203.png) へ置き換え、乗法的入力ゲート（![](images/image204.png)）と出力ゲート（![](images/image205.png)）で読み書きを保護した：  
![](images/image206.png)  
同じ1997年、Mike Schuster と Kuldip Paliwal は *IEEE TSP* 誌で順方向・逆方向の時間展開を結合して完全文脈符号化を行う**双方向再帰ネットワーク（BiRNN）**を創案し（No. 147）、Hochreiter と Schmidhuber は汎化改善のためヘッセ曲率の低い**平坦最小値（Flat Minima）**探索規準を導入（No. 148）、Yoav Freund と Robert Schapire が重み付きブースティングアルゴリズム **AdaBoost** を発表した（No. 149）。

## **1998**

**ドメイン：** Encoder Optimization Foundations  
1998年11月、Yann LeCun、Léon Bottou、Yoshua Bengio、Patrick Haffner は *Proceedings of the IEEE* 誌に金字塔的論文 *「Gradient-Based Learning Applied to Document Recognition」*（No. 150）を発表し、参照7層畳み込みネットワーク **LeNet-5**（MNIST 誤り率 0.8%）および事前分割なしに複数文字文書を読む大域学習可能**グラフトランスフォーマーネットワーク（GTN）**を確立するとともに、活性化スケーリングと初期化の実践ガイド *「Efficient BackProp」*（No. 151）で補完した。同時に甘利俊一は *Neural Computation* 誌でフィッシャー情報行列 ![](images/image208.png) のリーマン計量における**自然勾配（Natural Gradient）** ![](images/image207.png) を導出し（No. 152）159——2次アルゴリズム K-FAC・Shampoo・SOAP および PPO 信頼領域のパラメータ化不変な基盤となった160。同年 Richard Sutton と Andrew Barto による強化学習の古典教科書（No. 153）152 および Vladimir Vapnik の *「Statistical Learning Theory」*（No. 154）99 が刊行された。

## **1999**

**ドメイン：** Loops Memory Foundations  
リセット記号のない連続ストリームでは、1997年オリジナル LSTM の線形記憶セル ![](images/image209.png) は際限なく飽和した。Felix Gers、Jürgen Schmidhuber、Fred Cummins は ICANN 1999 会議（No. 155）155 で、古い状態を動的に消去できる乗法的**忘却ゲート（Forget Gate）** ![](images/image210.png) を導入してこの問題を解決した。注目すべきことに、2024–2025年の線形 DeltaNet から **Gated DeltaNet** および **KDA** への移行は、行列記憶の前に輸入依存減衰因子 ![](images/image211.png) を導入するという厳密に同じ数学的着想を再現した24。同年 Daniel Lee と Sebastian Seung は *Nature* 誌で**非負値行列因子分解（NMF）**（No. 156）を発表し、![](images/image212.png) の下で特徴の相互減算を禁じることで解釈可能な加法的成分が抽出されることを示し（この原理は2025年の DeepSeek **mHC** アーキテクチャの非負射影 ![](images/image213.png) へ引き継がれた2）、Ning Qian は勾配降下におけるモーメンタムの厳密なスペクトル解析を与えた（No. 157）。

## **2000**

**ドメイン：** Loops Memory Foundations  
2000年、Gers、Schmidhuber、Cummins は *Neural Computation* 誌に**忘却ゲート付き LSTM** の完全論文版を発表し（No. 158）、正確な時間間隔計測のためセル状態 ![](images/image214.png) からゲートへ直接繋ぐ**覗き穴接続（Peephole Connections）**で補完した（No. 159）：  
![](images/image215.png)  
NIPS 2000 会議では Charles Dugas、Yoshua Bengio と共著者らがロジスティックシグモイドの原始関数である滑らかな厳密正活性化関数 **Softplus** ![](images/image216.png) を導入し（No. 160）161、これが現代の SSM（Mamba-1/2/3）およびデルタネットワークにおける離散化ステップ ![](images/image217.png) の標準パラメータ化となっている24。同時に *Science* 誌にはデータ多様体の非線形展開幾何アルゴリズムである Tenenbaum らの **Isomap**（No. 161）および Roweis と Saul の **LLE**（No. 162）が掲載された。

## **2001**

**ドメイン：** Loops Encoder Foundations  
2001年、Herbert Jaeger は **Echo State Networks（ESN）** に関する報告書（No. 163）でリザバー計算の概念を提示した。スペクトル半径 ![](images/image218.png) を持つ大規模固定再帰リザバーが入力履歴を高次元状態 ![](images/image219.png) へ非線形射影し、その上の出力読み出し行列のみを BPTT なしの線形回帰で学習する。ICML 2001 会議では John Lafferty、Andrew McCallum、Fernando Pereira が**条件付き確率場（CRF）**（No. 164）を導入し、出力系列全体の確率 ![](images/image220.png) を大域正規化することで局所正規化マルコフモデルのラベルバイアスを解消した。同年 Hastie、Tibshirani、Friedman による基礎統計学モノグラフ *「The Elements of Statistical Learning」* 初版（No. 165）が刊行された。

## **2002**

**ドメイン：** Diffusion Foundations Loops  
2002年、Geoffrey Hinton は *Neural Computation* 誌に**対照発散（![](images/image2.png)\-step Contrastive Divergence, CD\-![](images/image2.png)）**アルゴリズム（No. 166）142 を発表し、エネルギーベースモデルおよび RBM の学習を劇的に高速化した。マルコフ連鎖が平衡モデル密度へ長時間収束するのを待つ代わりに、実データベクトルから出発するわずか ![](images/image221.png) ステップのギブスサンプリングで勾配の負相を近似する。Wolfgang Maass、Thomas Natschläger、Henry Markram はリザバーネットワークのスパイキング版である**液体状態マシン（LSM）**を提示し（No. 167）、Michael Collins は EMNLP でパーセプトロンと Novikoff の定理をビタビ復号付き構造化系列予測課題へ一般化（No. 168）、Ronan Collobert、Samy Bengio、Johnny Mariéthoz は現代 PyTorch の祖先となるオープンモジュラー C++ ライブラリ **Torch** を公開した（No. 169）。

## **2003**

**ドメイン：** Foundations Attention/LLM Encoder  
2003年、Yoshua Bengio、Réjean Ducharme、Pascal Vincent、Christian Jauvin は *JMLR* 誌に論文 *「A Neural Probabilistic Language Model」*（No. 170）を発表し、![](images/image53.png)\-グラムの離散カウントを学習可能な**密単語埋め込み行列** ![](images/image222.png) と先行トークン連結窓 ![](images/image223.png) 上の滑らかなパーセプトロンで置き換えた：  
![](images/image224.png)  
埋め込みと隠れ層の同時学習により、コーパスに文字通り出現したことのない意味的に近い単語列へも確率質量が転移されるようになり、現代 LLM への直通の道が開かれた。同年 Patrice Simard、Dave Steinkraus、John Platt は ICDAR でデータの弾性歪みと簡潔な畳み込みプラクティスを標準化し（MNIST 誤り率 0.4%、No. 171）、David MacKay は基礎著作 *「Information Theory, Inference, and Learning Algorithms」*（No. 172）を刊行した。

## **2004**

**ドメイン：** Optimization Foundations  
2004年、Kyoung-Su Oh と Keechul Jung は *Pattern Recognition* 誌に論文 *「GPU Implementation of Neural Networks」*（No. 173）を発表し、全結合ニューラルネットワークの行列乗算をグラフィックスカード（ATI Radeon 9700 Pro）のピクセルシェーダパイプラインへ史上初めて移植して中央処理装置比 **20倍の高速化**を達成した7。ICML 2004 会議では Andrew Ng が、指数個数の雑音特徴が存在する場合に ![](images/image137.png)\-正則化の標本複雑性が対数的にしか増加しない（![](images/image225.png)）のに対し、![](images/image226.png)\-ペナルティを持つ回転不変手法では線形に増大する（![](images/image227.png)）ことを厳密に証明した（No. 174）。NIPS では Max Welling、Michal Rosen-Zvi、Geoffrey Hinton が RBM アーキテクチャを指数型分布族の連続分布へ拡張した（**Exponential Family Harmoniums**、No. 175）162。

## **2005**

**ドメイン：** Diffusion STT Encoder Foundations  
2005年、Aapo Hyvärinen は *JMLR* 誌に**スコアマッチング（Score Matching）**法（No. 176）161 を発表し、部分積分によって未知の ![](images/image231.png) を消去しながらデータベクトル ![](images/image230.png) に関する対数密度勾配の不一致を最小化することで、分配関数 ![](images/image229.png) を計算せずに非正規化エネルギーベース密度 ![](images/image228.png) を学習可能にした：  
![](images/image232.png)  
同年 Alex Graves と Jürgen Schmidhuber はゲート付き LSTM を双方向時間展開（**BiLSTM**）およびゲートを通じた完全誤差逆伝播と結合して音声の音素分類に適用し（No. 177）、Sumit Chopra、Raia Hadsell、Yann LeCun は CVPR で距離学習損失関数 **Contrastive Loss** を導入（No. 178）、Marco Gori、Gabriele Monfardini、Franco Scarselli は**グラフニューラルネットワーク（GNN）**の初定式化を提案（No. 179）、Frederic Morin と Yoshua Bengio は単語二分木上の**階層的 Softmax** によって言語モデル出力層の計算量を ![](images/image233.png) から ![](images/image234.png) へ高速化した（No. 180）。

## **2006**

**ドメイン：** STT Foundations Encoder  
ICML 2006 会議において、Alex Graves、Santiago Fernández、Faustino Gomez、Jürgen Schmidhuber は **Connectionist Temporal Classification（CTC）** 機構（No. 181）を発表し、音声および手書き文字認識をフレーム単位の音素ラベリングの必要性から解放した。アルファベットに空記号 ![](images/image235.png)（blank）を追加し、連続重複と空記号を畳み込む演算子 ![](images/image236.png) を導入することで、CTC は長さ ![](images/image6.png) のすべての許容アライメント経路上の和を前向き・後ろ向き動的計画法により ![](images/image238.png) で計算し、目標転写 ![](images/image237.png) の厳密確率を求める：  
![](images/image239.png)  
同時に Geoffrey Hinton、Simon Osindero、Yee-Whye Teh が RBM スタックからの **Deep Belief Nets** の層別事前学習を発表し（No. 182）142、Hinton と Ruslan Salakhutdinov が *Science* 誌で誤差逆伝播ファインチューニング付き深層オートエンコーダによる非線形データ圧縮を実証（No. 183）、深層ネットワークを再び科学研究の中心へ呼び戻した。同年は Yann LeCun らによるエネルギーベースモデルの基礎サーベイ（No. 184）および Christopher Bishop の古典教科書 *「Pattern Recognition and Machine Learning」*（No. 185）164 で締めくくられた。

## **2007**

**ドメイン：** Foundations Optimization Encoder  
2007年、Yoshua Bengio、Pascal Lamblin、Dan Popovici、Hugo Larochelle は NIPS（*「Greedy Layer-Wise Training of Deep Networks」*、No. 186）163 において、決定的オートエンコーダの貪欲な層別事前学習が確率的 RBM と同様に深層ネットワークをうまく初期化できることを示した。同会議で Léon Bottou と Olivier Bousquet は論文 *「The Tradeoffs of Large Scale Learning」*（No. 187）を発表し、大標本領域における固定計算時間予算の下では、単純な1次確率的勾配降下法（SGD）が重い2次オプティマイザよりも漸近的に効率よく期待汎化リスクを最小化することを証明した。Andriy Mnih と Geoffrey Hinton は **Log-Bilinear 言語モデル**を導入し（No. 188）、Ruslan Salakhutdinov、Andriy Mnih、Geoffrey Hinton は Netflix Prize における行列分解型推薦フィルタリングへ RBM を適用した（No. 189）。

## **2008**

**ドメイン：** Encoder Diffusion Attention/LLM  
ICML 2008 会議において Pascal Vincent、Hugo Larochelle、Yoshua Bengio、Pierre-Antoine Manzagol は**デノイジングオートエンコーダ（Denoising Autoencoders, DAE）**（No. 190）161 を発表した。入力ベクトルを成分のランダムゼロ化（マスキング）またはガウス雑音 ![](images/image240.png) によって意図的に破損させ、雑音点を清浄データ多様体 ![](images/image241.png) 上へ射影し戻すようネットワークを学習する165。恒等再構成を雑音除去へ置き換えたこの簡潔な変更は、マスク言語モデリング（BERT、LLaDA）と拡散スコアマッチング双方への直接の概念的架橋となった。同 ICML で Ronan Collobert と Jason Weston は Wikipedia 上で事前学習した単語埋め込みを持つ単一畳み込みアーキテクチャを学習して手動特徴設計なしに6つの NLP タスクを同時解決し（No. 191）、Laurens van der Maaten と Geoffrey Hinton は *JMLR* 誌に多様体可視化アルゴリズム **t-SNE** を導入した（No. 192）。

## **2009**

**ドメイン：** Encoder Optimization Foundations  
2009年には現代深層学習のスケーリングを準備する三つの出来事が重なった。Jia Deng、Fei-Fei Li らが CVPR で階層コーパス **ImageNet**（1,400万枚超のラベル付き画像、No. 193）を発表167。Rajat Raina、Anand Madhavan、Andrew Ng が ICML で **CUDA GPU** のプログラマブルコア上で1億パラメータの深層ネットワークを学習しマルチコア CPU 比 **70倍の高速化**を達成（No. 194）。そして Yoshua Bengio、Jérôme Louradour、Ronan Collobert、Jason Weston が**カリキュラム学習（Curriculum Learning）**（No. 195）——現代のすべての LLM・動画生成器で長文脈・高解像度向け段階的学習の必須工程となった訓練事例の難易度・長さの漸増——を定式化した59。同年 Salakhutdinov と Hinton が双方向層間結合を持つ**深層ボルツマンマシン（DBM）**を創出し（No. 196）、Franco Scarselli らが *IEEE TNN* 誌で **GNN** グラフネットワークの数学的収束を確立した（No. 197）。

## **2010**

**ドメイン：** Foundations Optimization Loops  
2010年、層別事前学習なしで深層順伝播ネットワークをスクラッチから学習する際の主障壁が取り除かれた。Xavier Glorot と Yoshua Bengio は AISTATS 会議（No. 198）で、順伝播の信号分散と逆伝播の勾配分散を同時に保つためには層重みを **Glorot（Xavier 初期化）** 分散で初期化すべきことを示した：  
![](images/image242.png)  
ICML 2010 会議では Vinod Nair と Geoffrey Hinton が論文 *「Rectified Linear Units Improve Restricted Boltzmann Machines」*（No. 199）を発表し、正の半軸上で単位微分を持つ区分線形活性化 **ReLU** ![](images/image243.png) を広く普及させた。同年 Tomáš Mikolov らが Interspeech で音声認識向け**再帰ニューラルネットワーク言語モデル（RNNLM）**を提示（No. 200）、Michael Gutmann と Aapo Hyvärinen が**ノイズ対照推定（NCE）**を導出（No. 201）、James Martens が2次法 **Hessian-Free** によって事前学習なしに深層ネットワークを学習（No. 202）、James Bergstra と Bengio グループによる記号テンソル GPU 自動微分コンパイラ **Theano** が登場した（No. 203）。

## **2011**

**ドメイン：** Optimization Diffusion Foundations STT  
2011年、John Duchi、Elad Hazan、Yoram Singer は *JMLR* 誌に適応オプティマイザ **AdaGrad**（No. 204）168 を発表した。各座標のステップを過去の勾配二乗累積和の平方根 ![](images/image244.png) で正規化し、深層ネットワーク向け適応最適化手法ファミリー全体の幕を開けた。  
2011年夏、Pascal Vincent は *Neural Computation* 誌に基礎理論論文 *「A Connection Between Score Matching and Denoising Autoencoders」*（**Denoising Score Matching, DSM**、No. 205）161 を発表した。Vincent は、ガウス雑音 ![](images/image245.png) を抑制するオートエンコーダ学習が、*ヤコビアンの2階微分を計算せずに* Parzen 平滑化密度のスコア関数 ![](images/image246.png) を推定することと等価であることを厳密に証明した166：  
![](images/image247.png)  
![](images/image248.png) を踏まえると、この公式はすべての連続拡散モデル（NCSN、DDPM、Score SDE）の直接の数理コアである142。同年 Glorot・Bordes・Bengio が深層 ReLU ネットワークのスパース性を正当化（No. 206）、Max Welling と Yee-Whye Teh が **SGLD** で確率的勾配とランジュバン力学を結合（No. 207）、Frank Seide・Gang Li・Dong Yu が **CD-DNN-HMM** ハイブリッドで産業向け会話音声認識に突破口を開き（No. 208）、Collobert らが *JMLR* 誌に総括論文 *「Natural Language Processing (Almost) from Scratch」* を発表した（No. 209）。

## **2012**

**ドメイン：** Encoder STT Optimization Loops  
2012年12月、Alex Krizhevsky、Ilya Sutskever、Geoffrey Hinton は NIPS で8層畳み込みネットワーク **AlexNet**（No. 210）96 を発表し、ImageNet ILSVRC-2012 の Top-5 誤り率を 26.2% から **15.3%**（Top-1 正解率 63.3%）へ引き下げた。AlexNet の成功は、6,000万パラメータ、![](images/image249.png) 比で収束を6倍速めた **ReLU** 非線形性、特徴の共適応を抑えるニューロンの確率的脱落 **Dropout**（Hinton et al., 2012, No. 212）、および2基の NVIDIA GTX 580 GPU 上でのモデル並列学習を結合したものであった167。  
同時期の2012年11月、Alex Graves は **RNN-Transducer（RNN-T）** アーキテクチャ（No. 211）を発表した。音響エンコーダ ![](images/image250.png) と自己回帰テキスト予測ネットワーク ![](images/image251.png) を結合 **Joiner** ネットワーク ![](images/image252.png) で統合し2次元格子 ![](images/image253.png) 上で周辺化することで CTC 出力の条件付き独立仮定を取り除き、現代の TDT に至るすべてのストリーミング音声認識システムの標準となった170。同年 Hinton による移動二乗平均平方根ステップスケーリング **RMSProp** と Matthew Zeiler による無次元手法 **Adadelta**（No. 213）、Jeff Dean らの分散クラスタフレームワーク **DistBelief**（No. 214）、交通標識認識で史上初の超人間精度を達成した Dan Cireşan・Ueli Meier・Jürgen Schmidhuber の GPU-CNN アンサンブル（No. 215）155、および Bergstra と Bengio によるランダムハイパーパラメータ探索の有効性証明（No. 216）が登場した。

## **2013**

**ドメイン：** Encoder Diffusion Foundations Optimization  
2013年12月、Diederik Kingma と Max Welling は尤度の変分下界（**ELBO**）を最大化する**変分オートエンコーダ（Variational Autoencoder, VAE）**（*「Auto-Encoding Variational Bayes」*、No. 217；独立に Danilo Rezende・Shakir Mohamed・Daan Wierstra、No. 218）を発表した：  
![](images/image254.png)  
著者らが導入した**再パラメータ化トリック（reparameterization trick）** ![](images/image255.png) は確率性を外部雑音へ分離し、通常の誤差逆伝播法で任意の深層確率エンコーダを学習可能にした。まさにこの圧縮 VAE 空間こそが、今日の画像・動画・長尺音声の全フラッグシップ生成器の潜在基盤を形成している74。  
並行して Google の Tomáš Mikolov らは対照学習アーキテクチャ **Word2Vec**（負例サンプリング付き Skip-Gram および CBOW、No. 219）を発表し、線形な意味構造を持つ単語ベクトル表現の学習を数十億語コーパスへスケールさせた。Min Lin・Qiang Chen・Shuicheng Yan は **Network in Network** で点単位 1×1 畳み込みと大域平均プーリングを導入（No. 220）、Ian Goodfellow らは **Maxout** 活性化を提案（No. 221）、Volodymyr Mnih と DeepMind チームは Atari ゲーム上で畳み込みネットワークに Q 学習と経験バッファを組み合わせた **DQN** を発表（No. 222）、Andrew Saxe・James McClelland・Surya Ganguli は深層ネットワークの**直交初期化**の下でのヤコビアン特異値保存を証明（No. 223）175、Rie Johnson と Tong Zhang は勾配分散削減法 **SVRG** を導入した（No. 224）。

## **2014**

**ドメイン：** Attention/LLM Loops Diffusion Encoder Optimization  
2014年には、滑らかな微分可能アテンション、敵対的生成ネットワーク、および現代深層学習の主要オプティマイザが誕生した。入力文を単一の固定 LSTM ベクトルへ圧縮する Ilya Sutskever・Oriol Vinyals・Quoc Le の **Seq2Seq** モデル（No. 225）に続き、Dzmitry Bahdanau、Kyunghyun Cho、Yoshua Bengio（*「Neural Machine Translation by Jointly Learning to Align and Translate」*、No. 226）は固定ベクトルの情報ボトルネックを取り除き、各ステップ ![](images/image256.png) でデコーダがエンコーダの全隠れ状態 ![](images/image257.png) を動的に重み付けする**加法的アテンション（additive attention）**を導入した：  
![](images/image258.png)  
同年 Kyunghyun Cho らはゲート付き再帰セルを2ゲートへ簡素化した **GRU**（![](images/image259.png)、No. 227）を提案し、Alex Graves・Greg Wayne・Ivo Danihelka は **Neural Turing Machine（NTM）** においてニューラルネットワークへ微分可能な外部行列記憶を備えた（No. 228）。NIPS 2014 では Ian Goodfellow らが生成器と識別器のミニマックスゲームである **GAN**（![](images/image260.png)、No. 229）を定式化し、12月には Diederik Kingma と Jimmy Ba が勾配の1次・2次モーメント指数移動推定とゼロバイアス補正を組み合わせた **Adam** オプティマイザを発表した（No. 230）。コンピュータビジョンと埋め込みでは Simonyan と Zisserman による狭い 3×3 カーネルのカスケード **VGG**（No. 231）176、Szegedy らのマルチスケール **GoogLeNet / Inception** ブロック（No. 232）、Pennington らの単語共起行列分解 **GloVe**（No. 233）、Goodfellow らによる**敵対的摂動（FGSM）**の線形性に関する論文（No. 234）、および Yangqing Jia の **Caffe** ライブラリ（No. 235）が登場した。

## **2015**

**ドメイン：** Foundations Diffusion Encoder Optimization STT  
2015年にはネットワーク深さ劣化の壁が突破されると同時に、熱力学的拡散が定式化された。Rupesh Srivastava・Klaus Greff・Jürgen Schmidhuber のゲート付きハイウェイ **Highway Networks**（![](images/image261.png)、No. 236）7 を発展させ、何愷明（Kaiming He）、Xiangyu Zhang、Shaoqing Ren、Jian Sun は **ResNet-152**（No. 237；ReLU 向け **Kaiming 初期化** ![](images/image262.png)、No. 238 とともに）61 において信号伝達を純粋な恒等加算へ簡素化した：  
![](images/image263.png)  
ヤコビアン中の加法的単位行列 ![](images/image264.png) が数百層を通じた非消失勾配流を保証し、アンサンブル誤り率 3.57% で ILSVRC-2015 優勝をもたらした34。  
同年 Sergey Ioffe と Christian Szegedy が **Batch Normalization** を導入（No. 239）178、Olaf Ronneberger・Philipp Fischer・Thomas Brox が空間特徴マップのスキップ接続を持つ対称畳み込みエンコーダ–デコーダ **U-Net** を創出（No. 240）179、Jascha Sohl-Dickstein・Eric Weiss・Niru Maheswaranathan・Surya Ganguli が ICML 2015 で先駆的論文 *「Deep Unsupervised Learning using Nonequilibrium Thermodynamics」*（No. 241）を発表し、拡散雑音付与の順方向マルコフ連鎖 ![](images/image265.png) と学習可能な生成復元の逆方向連鎖 ![](images/image266.png) を導入した。同年はさらに Hinton・Vinyals・Dean の温度付き**知識蒸留**（No. 242）、Martens と Grosse のフィッシャー近似 **K-FAC**（No. 243）、Luong のスカラーアテンション（No. 244）、Chan らの **LAS**（No. 245）および Amodei らの **DeepSpeech 2**（No. 246）といったエンドツーエンド音声アーキテクチャ、Sennrich らのサブワード分割 **BPE**（No. 247）、および **TensorFlow** フレームワークのオープン公開（No. 248）によって彩られた。

## **2016**

**ドメイン：** TTS Loops Foundations Optimization Encoder  
2016年にはトークン単位正規化、適応再帰ループ、および自己回帰音声合成の機構が形を成した。Jimmy Ba・Jamie Kiros・Geoffrey Hinton はバッチサイズに依存せず各トークンの特徴ベクトルを正規化する **Layer Normalization（LayerNorm）** を提案し（No. 249）、Kaiming He らは正規化を残差分岐の内部へ移す **Pre-LN ResNet**（![](images/image267.png)、No. 250）が 1,000 層超の深さでも純粋な恒等幹線を保持することを証明した61。Alex Graves はシグモイド停止ゲート（ponder cost）の制御下で各トークンに対し可変の学習可能内部反復回数を実行できる**適応計算時間（Adaptive Computation Time, ACT）**機構（No. 251）41——Universal Transformer・Ouro・Huginn における適応深度の直接の基盤41——を導入し、Dan Hendrycks と Kevin Gimpel は滑らかな確率的非線形性 **GELU** ![](images/image268.png) を提案した（No. 252）。  
音声合成では Aäron van den Oord と DeepMind チームが **WaveNet**（No. 253）——指数的に拡大する膨張率 ![](images/image269.png) を持つ因果膨張1D畳み込みとゲート付き非線形性 ![](images/image270.png) のスタック——を発表し、波形合成を初めて自然な肉声に近づけた。同年 Laurent Dinh・Jascha Sohl-Dickstein・Samy Bengio が可逆正規化フロー **RealNVP** を創出（No. 254）、Eric Jang らが微分可能カテゴリ緩和 **Gumbel-Softmax** を導出（No. 255）54、Thomas Kipf と Max Welling がスペクトル**グラフ畳み込みネットワーク（GCN）**を定式化（No. 256）、Gao Huang らが **DenseNet** を発表（No. 257）180、Ilya Loshchilov と Frank Hutter がコサイン学習率スケジュール **SGDR / Cosine Annealing** を導入（No. 258）、そして Goodfellow・Bengio・Courville による古典教科書 *「Deep Learning」*（MIT Press, No. 259）8 が刊行された。

## **2017**

**ドメイン：** Attention/LLM MoE TTS Encoder Optimization  
2017年6月、Ashish Vaswani、Noam Shazeer、Niki Parmar、Jakob Uszkoreit、Llion Jones、Aidan Gomez、Łukasz Kaiser、Illia Polosukhin は論文 *「Attention Is All You Need」*（No. 260）182 を発表し、再帰連鎖と畳み込みを、スケール付き内積マルチヘッド自己アテンション（**Multi-Head Attention, MHA**）に基づく **Transformer** アーキテクチャで置き換えた：  
![](images/image271.png)  
係数 ![](images/image272.png) がソフトマックス前のロジット分散を安定化し、系列内の任意の2位置間の信号経路長は ![](images/image59.png) へ短縮され、学習時の全 ![](images/image6.png) トークンにわたる完全並列性は GPU テンソル乗算へ理想的に適合する——代償は二乗計算量 ![](images/image273.png) である。  
同じ2017年には現代のマルチモーダル・スパース系の姿を規定するさらに5本の論文が登場した。Noam Shazeer らは ICLR で **Sparsely-Gated Mixture-of-Experts**（No. 261）184 を発表し、補助エキスパート負荷均衡ペナルティ付きスパースルーティング ![](images/image274.png) により言語モデルを 1,370億パラメータへスケールさせた。Aäron van den Oord・Oriol Vinyals・Koray Kavukcuoglu は **VQ-VAE**（No. 262）を創出し、Straight-Through Estimator によるエンドツーエンド勾配推定を伴う離散コードブックへの潜在空間ベクトル量子化——現代のすべてのニューラル音声コーデックの基礎機構——を導入した。Yuxuan Wang ら（**Tacotron**、No. 263）および Jonathan Shen ら（**Tacotron 2**、No. 264）は「テキスト ![](images/image275.png) メルスペクトログラム ![](images/image275.png) ニューラルボコーダ」のエンドツーエンド音声合成を構築した。最適化では Ilya Loshchilov と Frank Hutter が適応2次モーメントから重み減衰を分離した **AdamW**（![](images/image276.png)、No. 265）、John Schulman らがクリップ代理方策勾配 **PPO**（No. 266）158、Martin Arjovsky・Soumith Chintala・Léon Bottou が Wasserstein 計量で敵対的ネットワークを安定化する **WGAN**（No. 267）を創出。アーキテクチャ面では Howard らの深さ方向分離畳み込み **MobileNets**（No. 268）、Hu らのチャネルアテンション **SENet**（No. 269）、Ramachandran らの活性化 **Swish / SiLU** ![](images/image277.png)（No. 270）、および Veličković らのグラフアテンション **GAT**（No. 271）が加わった。

## **2018**

**ドメイン：** Encoder Attention/LLM Loops TTS Optimization  
2018年、大規模ラベルなしコーパス上のトランスフォーマー事前学習は相補的な二分岐へ分化した。Matthew Peters らによる文脈化 BiLSTM 表現 **ELMo**（No. 272）に続き、OpenAI の Alec Radford らは自己回帰因果デコーダ **GPT-1**（No. 273）を発表し、Google の Jacob Devlin・Ming-Wei Chang・Kenton Lee・Kristina Toutanova は左右の全コンテキストからランダムにマスクした 15% のトークンを復元する（**Masked Language Modeling, MLM**）深層双方向エンコーダ **BERT**（No. 274）186 を創出した。  
同時に Mostafa Dehghani らは **Universal Transformer**（No. 275）187——深さ方向の重み共有とトークン別 ACT 停止を備えた史上初のループ型トランスフォーマー——を導入し、可変深度における計算万能性を証明して現代の Huginn・Ouro モデルの直接の礎を据えた。Ricky Chen・Yulia Rubanova・Jesse Bettencourt・David Duvenaud は残差ネットワークの連続極限 ![](images/image278.png) へ進んだ **Neural ODE** を発表し、随伴方程式法により深さに対し ![](images/image59.png) メモリでの学習を実現した（No. 276）190。同年 Aäron van den Oord・Yazhe Li・Oriol Vinyals が **CPC** 内で対照汎関数 **InfoNCE** を定式化（No. 277）191、Kingma と Dhariwal が可逆生成器 **Glow**（No. 278）を創出し Ryan Prenger らがそれを高速フロー型音声ボコーダ **WaveGlow**（No. 279）へ適応、Yuxin Wu と Kaiming He が **GroupNorm**（No. 280）を導入した。最適化では Shazeer と Stern による低ランク **Adafactor**（No. 281）192 と Gupta・Koren・Singer による行列曲率前処理器 **Shampoo**（No. 282）160 が登場し、Arthur Jacot らが**ニューラル接線カーネル（NTK）**領域を記述（No. 283）、工藤拓と John Richardson が **SentencePiece** トークナイザを公開した（No. 284）73。

## **2019**

**ドメイン：** Attention/LLM Loops TTS Diffusion Optimization  
2019年、現代の LLM デコーダおよびその分散学習インフラの工学的骨格が固まった。Alec Radford らは **GPT-2**（1.5B パラメータ、No. 285）1 で **Pre-LN** 方式と言語継続によるゼロショットタスク実行を確立した。Biao Zhang と Rico Sennrich は LayerNorm の平均中心化を廃し二乗平均平方根振幅によるスケール不変正規化のみを残した **RMSNorm**（No. 286）28 を提示した：  
![](images/image279.png)  
これにより GPU 上での正規化が高速化され、2023–2026年の実質ほぼすべてのオープンアーキテクチャの標準となった196。11月には Noam Shazeer が **Multi-Query Attention（MQA）**（No. 287）49 を発表し、自己回帰デコードが KV キャッシュ読み出し時の HBM メモリ帯域に律速されることを指摘して、全クエリヘッドで射影 ![](images/image39.png) を共有する手法を提案した。  
ループ型・長文脈モデルでは、Shaojie Bai・Zico Kolter・Vladlen Koltun が数値求根法でループの不動点 ![](images/image178.png) を求め陰関数定理で ![](images/image59.png) メモリ解析微分を行う **Deep Equilibrium Models（DEQ）**（No. 288）を創出し、Zhenzhong Lan らが **ALBERT** で層重みのエンドツーエンド共有を適用（No. 289）189、Colin Raffel らが **T5** で表形式相対アテンションバイアスを導入（No. 290）72、Zihang Dai らが **Transformer-XL** でセグメント再帰と相対位置を結合した（No. 291）190。音声合成では Yi Ren らが明示的な音素継続時間調整器（**Length Regulator**）を備えた非自己回帰トランスフォーマー **FastSpeech**（No. 292）を創出し、安定性を損なわずメルスペクトログラム生成を2桁高速化した。Yang Song と Stefano Ermon は **NCSN**（No. 293）でマルチスケール雑音格子上のスコア生成モデリングを復活させた。同年は Tan と Le の CNN 複合スケーリング **EfficientNet**（No. 294）178、Schneider らの自己教師あり音声エンコーダ **wav2vec**（No. 295）、NVIDIA の層内テンソル並列 **Megatron-LM**（No. 296）198、Microsoft DeepSpeed のオプティマイザ状態・重みシャーディング **ZeRO**（No. 297）73、および Adam Paszke らによる **PyTorch** 参照論文（No. 298）で締めくくられた。

## **2020**

**ドメイン：** Attention/LLM Diffusion Encoder STT TTS Loops/SSM  
2020年、言語モデル・拡散生成・コンピュータビジョン・音声技術が一斉に変革された。Jared Kaplan らはパラメータ数・データ・FLOPs 予算の関数として言語モデル損失のべき乗則**スケーリング則** ![](images/image280.png) を確立し（No. 299）4、Tom Brown と OpenAI チームが創発的インコンテキスト学習を示す 1,750億パラメータ **GPT-3**（No. 300）でそれを具現化した。Noam Shazeer は現代 LLM で通常の2層 MLP を置き換えたゲート付き全結合ブロックファミリー **SwiGLU** ![](images/image281.png) を導入し（No. 301）199、Angelos Katharopoulos らは **Linear Attention**（No. 302）25 において正値特徴カーネル ![](images/image282.png) でアテンションを分解し、線形トランスフォーマーと計算量 ![](images/image284.png) の行列記憶 ![](images/image283.png) 付き RNN との双対性を示した。  
生成モデルでは Jonathan Ho・Ajay Jain・Pieter Abbeel が **DDPM**（No. 303）37 を発表して逆マルコフ連鎖の変分学習を付加ガウス雑音 ![](images/image285.png) の予測へ帰着させ、Jiaming Song・Chenlin Meng・Stefano Ermon が決定的非マルコフ高速サンプリング軌跡 **DDIM**（No. 304）5 を構築、Yang Song らが拡散とスコア推定を連続確率微分方程式（**Score SDE**）および決定的 **Probability Flow ODE** へ統合した（No. 305）5。コンピュータビジョンでは Alexey Dosovitskiy・Lucas Beyer らが畳み込みなしの純粋パッチトランスフォーマー **ViT**（画像を 16×16 パッチへ分割、ViT-H/14 で ImageNet Top-1 88.55%、No. 306）73 を提示し、並行して対照自己教師あり学習の突破口である **SimCLR**（No. 311）202、**MoCo**（No. 312）、および負例不要の **BYOL**（No. 313）が登場した。  
音声処理では現代音声スタックの三つの基本構成要素が揃った。Anmol Gulati らの畳み込み–トランスフォーマーハイブリッド **Conformer**（Macaron-FFN \+ MHSA \+ DepthwiseConv、LibriSpeech test-clean / test-other で **WER 1.9% / 3.9%**、No. 307）203、Alexei Baevski らの自己教師あり量子化生波形エンコーダ **wav2vec 2.0**（No. 308）191、および Jungil Kong らのマルチ周期敵対的生成ボコーダ **HiFi-GAN**（No. 309）206 である。最後に、Albert Gu・Tri Dao らが連続信号履歴の直交多項式射影演算子 **HiPPO**（S4 および Mamba の理論基盤、No. 310）62 を導出し、Patrick Lewis らが **RAG** アーキテクチャを創出（No. 314）、Dmitry Lepikhin らが **GShard** システムで MoE を 6,000億パラメータへスケールさせた（No. 315）27。

## **2021**

**ドメイン：** Attention/LLM MoE Encoder Loops/SSM TTS Diffusion Optimization  
2021年、相対位置符号化・低ランク適応・構造化状態空間・潜在拡散の標準が形成された。蘇剣林（Jianlin Su）らは **RoFormer** で**回転位置埋め込み（RoPE）**（No. 316）72 を導入し、幾何周波数スペクトル ![](images/image286.png) を持つ複素平面上の直交回転行列をクエリ・キー座標ペアに乗じた：  
![](images/image287.png)  
Ofir Press らは線形アテンション位置ペナルティ **ALiBi** を提案（No. 317）、William Fedus・Barret Zoph・Noam Shazeer は 1.6兆パラメータ **Switch Transformer**（No. 318）で MoE を **Top-1** ルーティングへ簡素化、Edward Hu らは事前学習行列 ![](images/image288.png) を凍結してランク ![](images/image290.png) の低ランク更新 ![](images/image289.png) のみを学習し推論遅延ゼロを実現する **LoRA** 法を創出した（No. 319）210。  
マルチモーダル・視覚エンコーダでは Alec Radford らが 4億ペア上で画像・テキスト空間を整合させた **CLIP**（No. 320）212、Kaiming He らが非対称マスクパッチオートエンコーダ **MAE**（パッチの 75% をマスク、No. 321）、Mathilde Caron らがラベルなし自己蒸留 **DINO**（No. 322）213、Ze Liu らが階層シフト窓 **Swin Transformer**（No. 323）を発表した。長系列モデリングでは Albert Gu・Karan Goel・Christopher Ré が **S4（Structured State Spaces）**（No. 324）62 を公開した。HiPPO 行列を正規行列と低ランク行列の和（**NPLR**：![](images/image291.png)）へ分解することで長さ ![](images/image10.png) の畳み込みカーネル計算を Cauchy カーネルと ![](images/image292.png) の FFT へ帰着させ、Long Range Arena の長さ 16,384 の Path-X タスクを史上初めて解いた（平均スコア 86.09）216。並行して Imanol Schlag・Kazuki Irie・Jürgen Schmidhuber が ICML 2021 で線形トランスフォーマーへ上書きデルタ則を導入し（**Fast Weight Programmers**、No. 325）157、これが DeltaNet の直接の理論源流となった。  
音声・生成領域では、Jaehyeon Kim・Jungil Kong・Juhee Son が変分推論・正規化フロー・敵対的波形合成を統合した **VITS**（No. 326）217、Neil Zeghidour らが**残差ベクトル量子化（RVQ）**を備えた史上初のエンドツーエンドニューラル音声コーデック **SoundStream**（No. 327）47、Wei-Ning Hsu らがマスク音声エンコーダ **HuBERT**（No. 328）191、Prafulla Dhariwal と Alex Nichol が **ADM** で画像品質における拡散の GAN 優位を実証（No. 329）219、Jacob Austin らが吸収 \[MASK\] トークン付き離散拡散を **D3PM**（No. 330）35 で定式化し、12月には Robin Rombach・Andreas Blattmann・Dominik Lorenz・Patrick Esser・Björn Ommer が **Latent Diffusion Models（LDM / Stable Diffusion）**（No. 331）179 において拡散をテキストクロスアテンション付き知覚オートエンコーダの圧縮空間へ移行させた。

## **2022**

**ドメイン：** Attention/LLM Optimization Diffusion STT TTS  
2022年、ハードウェア認識メモリアルゴリズム、計算最適スケーリング則、直線 ODE フローが大規模モデルの経済性を一変させた。Tri Dao・Daniel Fu・Stefano Ermon・Atri Rudra・Christopher Ré は **FlashAttention**（No. 332）199 を発表した。行列 ![](images/image293.png) を高速オンチップ GPU メモリ **SRAM** 上のブロックへ分割し、**オンラインソフトマックス**（Milakov と Gimelshein、No. 333 に遡る）による厳密なブロック単位リスケーリングを適用することで：  
![](images/image294.png)  
行列 ![](images/image295.png) を大域 HBM メモリへ書き出すことなく数学的に厳密なアテンションを計算し、メモリ消費を ![](images/image296.png) へ削減した223。Jordan Hoffmann らは **Chinchilla**（No. 334）224 で固定 FLOPs 予算における最適学習にはパラメータ数と学習トークン数の比例スケーリング（![](images/image297.png)）が必要であることを示し、Greg Yang・Edward Hu らは小型モデルから巨大ランへのハイパーパラメータのゼロショット転移を可能にする ![](images/image298.png)**P** パラメータ化を導出した（No. 335）。  
生成モデリングでは Jonathan Ho と Tim Salimans が**分類器なしガイダンス（CFG）**を導入（No. 336）、Tero Karras らが **EDM**（No. 337）37 で雑音前処理と2次サンプラーを体系化し、2022年秋には Xingchao Liu・Chengyue Gong・Qiang Liu（**Rectified Flow**、No. 338）、Yaron Lipman・Ricky Chen ら（**Flow Matching**、No. 339）、および Michael Albergo・Eric Vanden-Eijnden（**Stochastic Interpolants**、No. 340）が生成を線形補間 ![](images/image299.png) に沿う直線 ODE 速度ベクトル場 ![](images/image71.png) の学習と軌跡直線化手順 **Reflow** へと移行させた5。12月には William Peebles と Saining Xie が潜在拡散の U-Net を適応正規化 **adaLN-Zero** 付きスケーラブルトランスフォーマー **Diffusion Transformer（DiT）** に置き換えた（ImageNet 256×256 で FID 2.27、No. 341）219。音声と事後学習では、68万時間の弱ラベルデータで学習された多言語 ASR トランスフォーマー **Whisper**（Alec Radford ら、No. 342）229、オープン 24 kHz RVQ コーデック **EnCodec**（Alexandre Défossez ら、No. 343）231、人間選好との3段階アライメント **InstructGPT（RLHF）**（Long Ouyang ら、No. 344）、Jason Wei らの **Chain-of-Thought** 推論プロンプティング（No. 345）、および Tim Dettmers らのブロック単位量子化8ビットオプティマイザ（No. 346）169 が登場した。

## **2023**

**ドメイン：** Attention/LLM MoE Loops/SSM Encoder Video STT TTS STS Optimization  
2023年、オープン LLM エコシステムに効率的デコードの標準がもたらされ、線形再帰モデルが言語課題で初めてトランスフォーマーに挑戦状を叩きつけた。Joshua Ainslie らは ![](images/image13.png) クエリヘッド間で ![](images/image14.png) グループのキー・バリューを共有する **Grouped-Query Attention（GQA）**（No. 347）39 を導入（Touvron らの **Llama 2 70B**、No. 348 に採用194）、Woosuk Kwon らは **vLLM** エンジンのページング機構 **PagedAttention** で KV キャッシュ GPU メモリ断片化を解消（No. 349）232、Tri Dao が **FlashAttention-2** でワープ水準並列性を最適化（No. 350）198、Hao Liu・Matei Zaharia・Pieter Abbeel が百万トークン文脈向けアクセラレータリング分散アテンション **Ring Attention** を創出（No. 351）132、Mistral AI チームがオープンスパース MoE **Mixtral 8x7B**（8個中 Top-2、No. 352）234 を公開し、Rafael Rafailov らが報酬モデル不要の方策アライメント閉形式解 **Direct Preference Optimization（DPO）**（No. 353）158 を導出した：  
![](images/image300.png)  
同時に、定数推論メモリ ![](images/image59.png) を持つ劣二乗アーキテクチャの攻勢が展開された。Bo Peng らの **RWKV-4**（No. 354）236、Yutao Sun らのマルチスケール保持ネットワーク **RetNet**（No. 355）49、そして12月の Albert Gu・Tri Dao による **Mamba（S6）**（No. 356）25 である。状態空間パラメータ ![](images/image58.png) を現在入力トークンの関数とし（**Selective SSM**）、SRAM 上でハードウェア認識並列連想スキャンを実装することで、Mamba は線形計算量 ![](images/image296.png) での内容依存コンテキストフィルタリング問題を解決した。  
ビジョン・テキスト拡散・音声領域では、Assran・LeCun らの非生成型潜在画像予測器 **I-JEPA**（No. 357）、Zhai らのソフトマックス不要ペアワイズシグモイド対照エンコーダ **SigLIP**（No. 358）212、Oquab らの視覚基盤モデル **DINOv2**（No. 359）176、Blattmann らの動画生成器 **Stable Video Diffusion**（No. 360）、Lou・Meng・Ermon の確率比推定付き離散拡散 **SEDD**（No. 361）57、Wang らの3秒サンプルからゼロショット音声合成を行う史上初のコーデック言語モデル **VALL-E**（No. 362）218、Kumar らの改良音声コーデック **DAC**（No. 363）55、Zhang らの対話型音声モデル **SpeechGPT**（No. 364）240、Rekesh らの 80 ms フレームで 2.8 倍高速なエンコーダ **FastConformer**（No. 365）171、Xu・Majumdar・Ginsburg の空フレームスキップ型トランスデューサ **Token-and-Duration Transducer（TDT）**（No. 366）79、Dettmers らの4ビット適応 **QLoRA**（No. 367）、Peng らの RoPE 窓拡張 **YaRN**（No. 368）30、および Simon Prince の教科書 *「Understanding Deep Learning」*（MIT Press, No. 369）8 が登場した。

## **2024**

**ドメイン：** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **潜在アテンション MLA、ペナルティ不要 MoE 均衡化、および量子化事前学習**

2024年、DeepSeek-AI 研究所の一連の論文がアテンションとエキスパートルーティングのアーキテクチャを刷新した。**DeepSeekMoE**（arXiv:2401.06066, No. 370）29 ではエキスパートを微細な専門サブネットワークに分割し、常時活性な孤立*共有エキスパート*と組み合わせた。5月の **DeepSeek-V2**（arXiv:2405.04434、総計 236B / 活性 21B パラメータ、No. 371）50 は **Multi-Head Latent Attention（MLA）** 機構を導入した：  
![](images/image301.png)  
推論時に復元行列 ![](images/image302.png) をクエリおよび出力射影へ吸収できるため、128ヘッド MHA の 32,768 要素の代わりに1層あたり ![](images/image304.png) 要素の圧縮ベクトル ![](images/image303.png) のみをメモリに保持すればよく、1層あたり 98.24%（密 DeepSeek 67B 対比で V2 モデル全体 93.3%）の KV キャッシュ削減を達成した50。12月の **DeepSeek-V3**（arXiv:2412.19437、総計 671B / 活性 37B パラメータ、14.8T トークン、No. 372）29 は、Top\-![](images/image306.png) 選択における動的バイアス ![](images/image305.png) による**補助損失不要のエキスパート負荷均衡化**（Wang らの Loss-Free Balancing、No. 373 を発展27）、カスケード型 **Multi-Token Prediction（MTP）** モジュール（4月の Meta の Fabian Gloeckle ら、arXiv:2404.19737, No. 374 が動機付け64）、通信オーバーラップパイプライン **DualPipe**、および **FP8** 精度での安定学習（H800 GPU 278.8万時間、時間単価 \$2 仮定で約 \$5.576M、予備実験・アブレーション除く；MMLU 88.5%、MATH-500 90.2%）を統合した29。これに先立つ2月には Zhihong Shao らが **DeepSeekMath**（arXiv:2402.03300, No. 375）53 でクリティック不要 RL アルゴリズム **GRPO** を提示している。並行して Shuming Ma らが **BitNet b1.58**（arXiv:2402.17764, No. 376）51 で三値重み ![](images/image307.png) の実用性を示し、オープンな密トランスフォーマー系譜は **Llama 3.1 405B**（No. 377）246 と **Qwen2.5**（No. 378）247 が牽引した。

### **SSM 双対性、Gated DeltaNet、TTT、および第2世代オプティマイザ**

再帰系列モデルの軸では、Tri Dao と Albert Gu が **Mamba-2**（arXiv:2405.21060, No. 379）32 でスカラー遷移 ![](images/image308.png) を持つ選択的 SSM と半可分線形アテンション ![](images/image309.png) の間の厳密な構造的双対性（**SSD**）を証明し、SSM 学習を Tensor Core の行列ブロック上へ移行させた。Maximilian Beck と Sepp Hochreiter は **xLSTM**（arXiv:2405.04517, No. 380）183 で指数ゲートと共分散行列記憶 **mLSTM** を備えた LSTM をスケールさせた。Songlin Yang らはチャンク単位のハウスホルダー WY 表現によってデルタ則付き線形トランスフォーマーを並列化し（**DeltaNet**、No. 381248）、12月には Jan Kautz・Ali Hatamizadeh と共同でデルタ則と Mamba-2 の適応減衰を結合した **Gated DeltaNet**（arXiv:2412.06464, No. 382）157 を発表した：  
![](images/image310.png)  
同年、Bo Peng らの行列再帰 **RWKV-5/6（Eagle & Finch）**（No. 383）249、Opher Lieber らの Mamba–Transformer–MoE ハイブリッド **Jamba**（No. 384）184、Defa Zhu らの多レーン残差ストリーム **Hyper-Connections（HC）**（arXiv:2409.19606, No. 385）61、および隠れ状態そのものをテスト文脈上で学習される2層パーセプトロンへ変えた Yu Sun・Karan Dalal らの **Test-Time Training（TTT-Linear / TTT-MLP）** 層（arXiv:2407.04620, No. 386）44 が登場した。ハードウェアおよび数値最適化では Hopper H100 向け非同期 **FlashAttention-3**（FP16 で 740 TFLOPs/s、No. 387）252、Shampoo 行列の固有基底で AdamW を走らせ大バッチ学習時間を 35% 超短縮する Nikhil Vyas・Sham Kakade らの前処理器 **SOAP**（arXiv:2409.11321, No. 388）168、および Keller Jordan の直交化行列モーメンタム **Muon**（No. 389）65 が現れた。

### **マルチモーダル DiT、動画 VAE、REPA、および Moshi の全二重対話**

画像・動画生成では、Patrick Esser らの **Stable Diffusion 3**（arXiv:2403.03206, No. 390）174 と Black Forest Labs チームの **FLUX.1**（12B パラメータ、No. 391）174 が Rectified Flow を備えた2ストリーム **MMDiT** アーキテクチャを確立した。畳み込み動画モデルは因果 3D-VAE（4×8×8 圧縮）上の時空間 3D-DiT へと交代した。Zhuoyi Yang らの **CogVideoX**（No. 392）255、**Mochi 1**（No. 393）254、MLLM プロンプト符号化と 3D-RoPE を備えた Weijie Kong らの 130億パラメータ **HunyuanVideo**（arXiv:2412.03603, No. 394）256、および 1:192 Video-VAE 圧縮の超高速 **LTX-Video**（Lightricks、arXiv:2501.00103, No. 395）258 である。Sihyun Yu らは潜在パッチを DINOv2 特徴量に整合させる **REPA**（arXiv:2410.06940、ImageNet 256×256 で FID 1.42、No. 396）36 によって拡散トランスフォーマーの収束を **17.5倍**超高速化し、Subham Sahoo らが **MDLM**（arXiv:2406.07524, No. 397）222 でマスク型テキスト拡散の連続極限を導出、Adrien Bardes らが動画特徴予測エンコーダ **V-JEPA**（arXiv:2404.08471, No. 398）60 を発表、Benjamin Warner らが **ModernBERT**（arXiv:2412.13663、大域・スライディング窓 1:2 交互アテンション、RoPE、GeGLU、unpadding、No. 399）186 で双方向テキスト・コードエンコーダを 8,192 トークン窓へ刷新した。  
音声対話では、Kyutai 研究所の Alexandre Défossez らが理論遅延 **160 ms**（実測 200 ms、人間発話の平均ポーズ約 230 ms と比較）の史上初オープン全二重音声 LLM **Moshi** とストリーミングニューラルコーデック **Mimi**（arXiv:2410.00037, No. 400）26 を公開した。Mimi コーデックは 24 kHz 波形を **12.5 Hz**（80 ms ステップ）で各 2,048 エントリの8層 RVQ コードブック（**1.1 kbit/s**）へ圧縮し第1コードブックへ WavLM 意味情報を蒸留する。7B Temporal Transformer と小型 Depth Transformer の階層構造が、会話をターン分割せずにテキスト「内的独白（Inner Monologue）」と2音声ストリームを並列予測する26。2024年スタックはさらに、非自己回帰エンコーダ **SenseVoice**（Whisper-Large 比 15 倍高速）と合成器 **CosyVoice**（FunAudioLLM, No. 401）263、ストリーミング **F5-TTS**（No. 402）264、2段カスケード **Fish-Speech**（No. 403）265、さらに新定番教科書である Christopher・Hugh Bishop の *「Deep Learning: Foundations and Concepts」*（Springer, No. 404）266 および Sebastian Raschka の *「Build a Large Language Model (From Scratch)」*（Manning, No. 405）267 によって補完された。

## **2025**

**ドメイン：** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **検証可能推論 RL、スパースアテンション、mHC、および兆パラメータ Muon モデル**

2025年1月に発表された **DeepSeek-R1**（arXiv:2501.12948、2025年9月 *Nature* 誌掲載、No. 406）50 は、**DeepSeek-R1-Zero** 実験において初期 SFT 段階なしに検証可能ルール上の **GRPO** 強化学習を純粋スケーリングするだけで長い自己検証・内省連鎖が自発形成され AIME 2024 精度が 15.6% から 71.0% へ跳ね上がることを実証した。さらに完全多段階 **DeepSeek-R1** は **AIME 2024 Pass@1 79.8%**・**MATH-500 97.3%** に到達し、1.5B–70B 密モデルへの推論蒸留にも成功した269。2月には Jingyang Yuan らがアテンションを圧縮・選択・局所窓の3分岐に分けデコードを最大 11.6 倍高速化する **Native Sparse Attention（NSA）**（arXiv:2502.11089, ACL 2025 Best Paper, No. 407）5076 を発表。12月には MLA 内に高速（lightning）インデクサと計算量 ![](images/image311.png) の top\-![](images/image2.png) トークン選択 **DeepSeek Sparse Attention（DSA）** を組み込んだ **DeepSeek-V3.2**（arXiv:2512.02556, No. 408；高予算版 V3.2-Speciale は著者報告で IMO 2025 および IOI 2025 金メダル水準10）、および残差ストリームのレーン混合行列を Sinkhorn–Knopp アルゴリズムで二重確率行列の Birkhoff 多面体へ射影する Zhenda Xie・Shengding Hu らの **Manifold-Constrained Hyper-Connections（mHC）**（arXiv:2512.24880, No. 409；![](images/image55.png) 保証、![](images/image312.png) で時間オーバーヘッドわずか 6.7%2）が登場した。  
並行して Moonshot AI チームは行列オプティマイザ **Muon** のスケーラビリティを実証し（arXiv:2502.16982, No. 410）65、7月には **MuonClip**（Newton–Schulz 反復＋アテンション最大ロジット制約 **QK-Clip**）を用いて15.5兆トークン上でただ一度の損失スパイクも起こさずに兆パラメータ級エージェントフラッグシップ **Kimi K2**（arXiv:2507.20534、総計 1.04T / 活性 32.6B パラメータ、384中8エキスパート＋共有1、No. 411）を学習した66。10月にはチャネル別デルタ減衰 **KDA** を備えたハイブリッドアーキテクチャ **Kimi Linear**（arXiv:2510.26692、1M 文脈で最大 6 倍デコード高速化、No. 412）278 がこれを補完した。オープン最前線はさらに、推論制御可能ファミリー **Qwen3**（36T トークン上で最大 235B-A22B、arXiv:2505.09388, No. 413）247、ネイティブマルチモーダル早期融合モデル **Llama 4 Scout**（109B-A17B、1,000万トークン文脈）および **Llama 4 Maverick**（400B-A17B、No. 414）280、エージェント型 **GLM-4.5**（355B-A32B、arXiv:2508.06471, No. 415）282、および NVFP4 形式の Mamba-2 \+ GQA \+ MoE ハイブリッド **NVIDIA Nemotron 3 Nano**（31.6B-A3.2B、1M 文脈、arXiv:2512.20848, No. 416）13 によって拡大した。

### **再帰深度、推論時メモリ、拡散 LLM、および MoE 動画**

2025年2月、Jonas Geiping・Tom Goldstein らは **Huginn-0125** モデル（3.5B パラメータ、800B トークン、arXiv:2502.05171, No. 417）3 において深さ方向の潜在推論をスケールさせた。サンドイッチ構造 ![](images/image313.png) がランダム初期化 ![](images/image314.png) と入力再注入 ![](images/image315.png) を伴う4層コアを最大 ![](images/image316.png) 回（実効132層）反復実行する。ただし後続のプロービング研究（Lu et al., arXiv:2507.02199）は中間隠れ反復をテキストとして直接解釈することの曖昧さと、4T トークン学習モデル比での事実記憶容量の控えめさ（MMLU 31.4%）を指摘した187。10月には Rui-Jie Zhu ら（ByteDance）が 7.7T トークン上で適応早期脱出付き完全ループモデル **Ouro-1.4B および Ouro-2.6B**（arXiv:2510.25741, No. 418）77 を学習し、2.6B モデルが ![](images/image317.png) で MATH-500 90.8% に到達して知識の多段階合成により最大 12B 密モデルに匹敵した。一方 Boheng Wu らは **Parallel Loop Transformer（PLT）**（arXiv:2510.24824, No. 419）33 でパイプラインスケジュール **Cross-Loop Parallelism** によりループの逐次遅延ペナルティを解消した。同時期に Ali Behrouz らは推論時にモーメンタム付き勾配で更新される長期ニューラル記憶 **Titans**（arXiv:2501.00663, No. 420）288 を創出し、Tianyuan Zhang らが **LaCT**（arXiv:2505.23884, No. 421）289 でチャンク単位ファストウェイト学習を 1M トークンへスケール、Maximilian Beck と Sepp Hochreiter が **xLSTM 7B**（arXiv:2503.13427, No. 422）183 を、Bo Peng らが動的低ランク状態発展を備えた **RWKV-7 "Goose"**（arXiv:2503.14456, No. 423）236 を公開した。  
離散テキスト拡散では、重み付き ![](images/image318.png) ELBO 損失でスクラッチ学習された Shen Nie らの **LLaDA-8B**（および MoE 版 7B-A1B、arXiv:2502.09992, No. 424）35、H100 上で並列生成速度 **1,109 tokens/s** を記録した Inception Labs の商用ファミリー **Mercury Coder**（arXiv:2506.17298, No. 425）58、および Jiacheng Ye らの **Dream 7B**（arXiv:2508.15487, No. 426）294 が登場した。動画生成では Alibaba チームが Apache 2.0 ライセンスの下で **Wan 2.1**（arXiv:2503.20314, No. 427）および **Wan 2.2**（No. 428）をオープンソース化した。Wan 2.2 は**2エキスパート時間 MoE デノイザ**を備えた史上初の動画拡散アーキテクチャであり、総計 27B / 活性 14B パラメータでステップあたりコストを増やさずに SNR 閾値により粗構造エキスパートと細部エキスパートを切り替える（加えて単一 RTX 4090 向け 4×16×16 VAE 圧縮の小型 **TI2V-5B** も提供）172。さらに **HunyuanVideo 1.5**（8.3B パラメータ、ステップ蒸留モードで RTX 4090 上 75 秒レンダリング、arXiv:2511.18870, No. 429）297、インコンテキスト編集器兼 320億パラメータ生成器 **FLUX.1 Kontext / FLUX.2**（Mistral-3 24B \+ 128チャネル VAE、No. 430）174、多言語エンコーダ **SigLIP 2**（arXiv:2502.14786、ViT-g/16 で ImageNet ゼロショット 85.0%、No. 431）239、ロボット計画対応動画世界モデル **V-JEPA 2**（arXiv:2506.09985, No. 432）59、および長期学習中に密セグメンテーションマップを保持する **Gram Anchoring** 機構を備えた 70億パラメータ視覚エンコーダ **DINOv3**（arXiv:2508.10104、ADE20k 55.9 mIoU、No. 433）301 が公開された。  
音声スタックでは、Alibaba がオムニモーダルモデル **Qwen2.5-Omni**（arXiv:2503.20215, No. 434）および **Qwen3-Omni**（arXiv:2509.17765、**Thinker–Talker MoE** アーキテクチャ＋2,000万時間音声学習 12.5 Hz **AuT** エンコーダ＋即時因果デコーダ Code2Wav、テキスト MMLU 劣化なし、No. 435）303 を発表。これらと並び 1,300億パラメータ **Step-Audio**（arXiv:2502.11946, No. 436）306、ストリーミング **LLaMA-Omni2**（arXiv:2505.02625, No. 437）308、FSQ 量子化合成器 **CosyVoice 3**（arXiv:2505.17589, No. 438）46、ローカルオープンモデル **Kokoro-82M**・**Orpheus-3B**・**Chatterbox**311、連続 ![](images/image319.png)\-VAE 上の90分対話生成器 **Microsoft VibeVoice**（arXiv:2508.19205, No. 439）173、Kyutai の連続音声 LM（arXiv:2509.06926, No. 440）315、音声 LLM **Mistral Voxtral**（arXiv:2507.13264, No. 441）316、超高速 **NVIDIA Canary-1B-v2 および Parakeet-TDT-0.6B-v3**（arXiv:2509.14128、3,332.7 RTFx、No. 442）229、および **GigaAM-v3**317 がリリースされた。

## **2026**

**ドメイン：** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **超スパースフラッグシップ、深さ方向アテンション（AttnRes）、および大域 KV キャッシュ削減**

2026年11月までに、オープンアーキテクチャ（Sebastian Raschka の132モデル収録 *LLM Architecture Gallery* および2026年6月刊モノグラフ *「Build a Reasoning Model (From Scratch)」*、No. 445 に体系化1）は、超スパース重み活性化（1トークンあたり 3–6%）およびハイブリッドアテンション圧縮へと移行した。**DeepSeek V4 Pro**（2026年8月リリース 0813、MIT ライセンス）は MoE を**総計 1.6兆パラメータ・トークンあたり活性約 49B（約 3.06%）**・1M トークン窓へとスケールさせ（Muon オプティマイザで 32T トークン超を学習）、**Compressed Sparse Attention（CSA）** と **Heavily Compressed Attention（HCA）** の組合せにより 1M 文脈での計算コストを V3.2 水準の FLOPs 27%、KV キャッシュメモリ 10% へ圧縮した（公開レビューおよびリリース資料は LiveCodeBench 93–94%、GPQA Diamond >90%、DeepSWE 62.7 を報告）31。  
視覚エージェント型 **Kimi K2.5**（arXiv:2602.02276）に続き、Moonshot AI チームは残差ストリームの均一累積を深さ軸上の先行層にわたる学習可能ブロックソフトマックスアテンションへ置き換える **Attention Residuals（AttnRes）** 法（arXiv:2603.15031）を発表し、2026年7月には当時最大となる 2.8兆パラメータフラッグシップ **Kimi K3**（arXiv:2607.24653、活性 104B パラメータ — 896中16ルーティング＋共有2エキスパート、1M 窓、ネイティブ MXFP4 チェックポイント、No. 443）4 をオープンソース化した。Kimi K3 は線形 **KDA** 層（密 Tensor Core 行列カーネル上の BF16 ダイナミックレンジに収まる下界付きシグモイド対数減衰）と**位置符号化を一切持たない大域 Gated MLA 層（NoPE）**の 3:1 交互配列、およびアップ射影前に RMSNorm 層を置く **Normalized LatentMoE** を採用している4。スパースアテンション付き大規模 MoE の系譜はさらに **GLM-5**（arXiv:2602.15763、744B-A40B、MLA \+ DSA \+ 非同期エージェント RL APRIL、SWE-bench Verified 77.8%、AA Index v4.0 50.4）321、**Tencent Hy4**（770B-A49B、層横断 IndexCache 付き Gated MLA \+ DSA および 4レーンハイパー接続 iHC）1、および **Meta Muse Spark Open**（816B-A42B）1 によって拡充された。  
小型ローカルシステムの極では **Google Gemma 4**（arXiv:2607.02770, Apache 2.0、E2B・E4B・12B Unified・26B-A4B MoE・31B Dense）が一挙に三つのアーキテクチャ機構を導入した。小型モデルにおける層別埋め込みテーブル **Per-Layer Embeddings（PLE）**、12B Unified における生 40 ms 音声チャンクと画像パッチのデコーダへの完全**エンコーダレス射影（Encoder-Free）**、そして大域アテンション層（局所対大域比 5:1）における**キーのバリュー再利用（![](images/image320.png)）**と部分回転 ![](images/image67.png)**\-RoPE（![](images/image321.png)）** の併用による大域 KV キャッシュ **37.5%** 削減である73。数学・科学ベンチマークの高スコア（31B Thinking モードで AIME 2026 89.2%、GPQA Diamond 84.3%）にもかかわらず、独立アーカイブ Artificial Analysis v5.0.1 は複雑な多段階エージェントシナリオにおいて 31B モデルが兆パラメータ級大型系に及ばないことを注記している324。

### **3:1 ハイブリッド（Qwen 3.8、Nemotron 3/3.5）、Mamba-3、FlashAttention-4、およびループ型拡散モデル**

線形行列記憶と疎なフルアテンションのハイブリッド化は **Alibaba Qwen 3.8-27B**（2026年8月、Apache 2.0、64層密 VLM アーキテクチャ：3層の **Gated DeltaNet** と 1層の **Gated Attention** からなる 16 ブロック；クローズド/フラッグシップ 2.4T-A95B Qwen 3.8-Max と並行）11 で定着した。48層の Gated DeltaNet は 48 バリューヘッド ![](images/image322.png) の固定状態行列を保持し、任意の系列長において一定 **BF16 で 72.0 MiB**（**FP32 で 144.0 MiB / 151.0 MB**）しか消費せず、16層の Gated Attention は均一64層トランスフォーマーの4分の1の KV キャッシュメモリで済む30。**NVIDIA Nemotron 3 Super**（120B-A12B, arXiv:2604.12374）、**Nemotron 3 Ultra**（550B-A55B、108層、arXiv:2606.15007）、および **Nemotron 3.5 Super & Lightning**（arXiv:2610.38095）ファミリーでは、Mamba-2 \+ GQA ハイブリッドが **LatentMoE**（![](images/image323.png)）および最大 1M トークン文脈での投機的デコード向け再帰 MTP ドラフターと組み合わされている27。  
SSM とアテンションの中核カーネル自体も根本刷新された。Aakash Lahoti・Tri Dao・Albert Gu らは **Mamba-3**（arXiv:2603.15569, ICLR 2026）32 を発表した。2次精度の**指数台形離散化** ![](images/image324.png) への移行により外部 1D 畳み込みが不要となり、**複素値状態遷移**（入力依存 **RoPE** 回転と等価）がパリティ（Parity）の 100% 精度追跡を可能にし、ランク ![](images/image11.png) の **MIMO 定式化**が遅延を増やさずにデコードの演算強度を 4 倍引き上げ、状態 ![](images/image325.png) を従来の ![](images/image326.png) に匹敵させた329。Ali Hatamizadeh・Yejin Choi・Jan Kautz は **Gated DeltaNet-2**（arXiv:2605.22791）248 で消去ゲートと書き込みゲートを分離し、Tri Dao の研究室は **NVIDIA Blackwell（B200/GB200）** アクセラレータの非対称スケーリング向けに **FlashAttention-4**（arXiv:2603.05451）をリリースした。FMA ユニット上の指数関数の多項式エミュレーションおよび ![](images/image327.png) における**オンラインソフトマックス再スケーリングの条件付きスキップ**により 1,600 TFLOPs/s（ピークの 71%）を達成し、Python **CuTe-DSL** でのカーネル記述により C++ テンプレート比でコンパイル時間を 20–30 分の 1 に短縮した223。ループと拡散の交差点では Sanghyun Lee らがマスク拡散 LM の前期〜中期層をループさせて**学習 FLOPs を最大 3.34 倍節約**する **Looped Diffusion Language Models（LoopMDM）**（arXiv:2605.26106, NeurIPS 2026）188 を創出（**Looped UDLMs**, arXiv:2610.30066 へ発展56）。さらに 7B コーダー **LoopCoder-v2（PLT-7B）** の飽和解析（arXiv:2606.18023）38、**Hyperloop Transformers**（arXiv:2604.21254）334、**LoopFold**（arXiv:2610.35556）194、およびオープンなループ型 MoE モデル **Inkling 2 Mini**（Thinking Machines Lab、26.4B-A3.4B、中間層 3 パス＋AttnRes）197 が公開された。

### **同期音声・動画合成 LTX-2.5 とツール対応全二重音声エージェント**

生成動画では Lightricks が **LTX-2**（arXiv:2601.03233、3D-RoPE 付き 14B 動画ストリームと 1D-RoPE 付き 5B 音声ストリームを時間軸双方向クロスアテンションで結合した非対称2ストリーム DiT）335 を発表し、2026年8月には 220億パラメータ **LTX-2.5**（Gemma 4 12B テキストエンコーダ、最大 4K・最長 20 秒の同期動画と 24 kHz ステレオ音声の単一パス生成、マルチショットシーン連続性、IC-LoRA 制御）258 をリリースした。画像生成では Wang らの分離型トランスフォーマー **DDT-XL/2**（CVPR 2026, arXiv:2504.05741）が ImageNet 256×256 の FID を **1.26** へ引き下げた219。全二重音声では NVIDIA チームが **PersonaPlex 7B**（arXiv:2602.06053、Moshi \+ Mimi アーキテクチャ上に役割と音声サンプルのハイブリッドプロンプトを文脈固定：自然さ DMOS **3.90 ± 0.15**、音声クローン類似度 SSIM **0.57**）68 および **NemotronLabs VoiceChat**（arXiv:2609.21967、ネイティブ Tool Calling、補助 RNN-T 転写、割り込み処理 100%、聴者相槌後の発話継続 93% を備えた史上初オープン Full-Duplex STS モデル）69 を発表。ストリーミング音声スタックはさらに **Qwen3-TTS**（arXiv:2601.15621、16コードブック MTP 付き因果 12.5 Hz 分岐、初回パケット遅延約 **97–100 ms**）および **Qwen-Audio-3.0-TTS**（arXiv:2607.23938）54、**Qwen3.5-Omni**（arXiv:2604.15804, ARIA アライメント）342、**Fish Audio S2-Pro**（arXiv:2603.08823, TTFA ~100 ms, RTF 0.195）および **Drama 3**（arXiv:2610.18010）158、ノート PC の 2 CPU コア上でリアルタイムの 6 倍速で動作する **Kyutai Pocket TTS**（100M パラメータ、MIT）344、ストリーミング **Mistral Voxtral Realtime**（arXiv:2602.11298、遅延 480 ms）345、**GigaAM Multilingual**（arXiv:2607.10371, Interspeech 2026）346、および 2分岐 **Nemotron 3.5 Transcribe**（TDT \+ Sortformer 話者分離）348 によって完成された。

## **2027**

**ドメイン：** Attention/LLM Loops/SSM Diffusion Video Optimization  
冬〜春会議 **WACV 2027**、**AAAI / IAAI 2027**、**WSDM 2027**、**DATE 2027** の採択論文および OpenReview 上の 37,028 件の **ICLR 2027** 公開査読コーパスによって2026年11月時点で確定している **2027年** の研究プログラムは、生成パラダイムの理論的統合とハイブリッド・ループ型ネットワークの微細な数値・位相病理の解消に焦点を当てている15。Amandeep Kumar・Nithin Nair・Vishal Patel の WACV 2027 採択論文 *「Scale-wise VAR is Secretly Discrete Diffusion」*（No. 444）17 では、視覚自己回帰次スケール予測モデル（VAR）がマルチスケール潜在空間におけるスケール別離散マスク拡散と機能的に等価であることが厳密に証明された。WACV 2027 および AAAI/IAAI 2027 予稿集にはさらに、長期セグメンテーション向け動画マスクトランスフォーマー **LVMT**（Norouzi et al.）16、1ステップフロー方式（arXiv:2608.09579）、拡散デコーダ **PixCell**（arXiv:2611.01141）、構造的アテンションバイアス（arXiv:2611.04657）、および有界権威検索の産業アーキテクチャ（arXiv:2611.20398）19 が収められている。  
ICLR 2027 査読コーパスからは次世代の三つの根本機構が特定された。第一に、チャンク化 KV キャッシュ圧縮の解析（*「Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression」*）は、DeepSeek-V4 クラスモデルにおいて位相特化ヘッドの出現により、圧縮窓境界に対するトークン位置の位相次第で事実検索精度が最大 **40ポイント** 変動することを示した15。第二に、アテンション逆伝播の数値安定性研究（OpenReview:LJvGaCWmFh）は、**BF16 FlashAttention-3** 学習終盤の勾配爆発が、BF16 丸めによりソフトマックス行の勾配和の厳密保存則が破られること（クエリ勾配誤差の中央値 219%）に起因すると突き止め、1ステップあたりわずか 4.7% のコストで誤差を **0.34% / 0.37%**（FP32 水準）へ低減する逆伝播カーネル修正を提案した352。第三に、中層が狭まる **Variable-Width（"Hourglass"）Transformers**、入れ子型 **Matryoshka Language Model Suites**（複数サイズ群の学習計算量 36% 節約）、および Ouro や Huginn で推論時ループ数を半減させると GSM8K 精度は 89% 保たれるのに後期形成される拒否ベクトルが崩壊して有害要求への脆弱性が 5.3–9.9 倍高まるという発見に応答し全再帰深度でループモデルの安全性を整合させる **SafeBridge** 法が提案された15。

## **Appendix A. アーキテクチャ、ベンチマーク、統計およびリポジトリの総括表**

### **Table A.1. アーキテクチャおよび機構の完全時系列マトリクス（1958–2027、1年刻み）**

| 年 | ドメイン / タグ | 主要アーキテクチャ / アルゴリズム | 中核数理機構 | 節目・著者・参考文献番号 |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | Foundations | Perceptron Mark I | 超平面 ![](images/image328.png)、誤差訂正 | Rosenblatt (No. 1), von Neumann (No. 2\) |
| **1959** | Encoder Foundations | Pandemonium；TD チェッカー；V1 受容野 | 並列選択 ![](images/image82.png)；局面評価の時間差分 | Hubel & Wiesel (No. 3), Selfridge (No. 4), Samuel (No. 5\) |
| **1960** | Foundations Optimization | ADALINE / LMS 則；共役勾配 | デルタ則 ![](images/image329.png)；連続随伴 ODE | Widrow & Hoff (No. 6), Kelley (No. 7\)7 |
| **1961** | Loops Memory | Die Lernmatrix；記憶方程式 | 行列ヘテロ連想記憶 ![](images/image89.png) | Steinbuch (No. 8\)91, Caianiello (No. 9\) |
| **1962** | Foundations Encoder | パーセプトロン収束定理；MADALINE | 誤り上界 ![](images/image330.png)；皮質の単純細胞・複雑細胞 | Novikoff (No. 10\)93, Hubel & Wiesel (No. 14\) |
| **1963** | Foundations Optimization | 一般化肖像（線形 SVM） | 最大マージン超平面 ![](images/image331.png) | Vapnik & Lerner (No. 15\)98 |
| **1964** | Optimization Foundations | Polyak モーメンタム法；ポテンシャル関数 | 重い球 ![](images/image332.png)；カーネルトリック；フォワード AD | Polyak (No. 18\)101, Aizerman et al. (No. 19), Wengert (No. 20\) |
| **1965** | Foundations | 初代深層 MLP；Cover の定理 | Kolmogorov–Gabor 多項式の層別選択；二分法個数 ![](images/image333.png) | Ivakhnenko & Lapa (No. 21\)7, Cover (No. 22\) |
| **1966** | Optimization Foundations | 学習における平均リスク最小化 | 確率近似 ![](images/image121.png) | Tsypkin (No. 25\)106, Braverman (No. 26\) |
| **1967** | Foundations Optimization | エンドツーエンド多層 SGD；Sinkhorn–Knopp | 5層ネットワークでの勾配降下；二重確率行列への射影 | Amari (No. 28\)21, Sinkhorn & Knopp (No. 30\)61 |
| **1968** | Foundations Loops | GMDH；Outstar ネットワーク；VC 理論 | 検証による深さ正則化；STM/LTM 可塑性方程式 | Ivakhnenko (No. 31), Grossberg (No. 32), Vapnik (No. 33\) |
| **1969** | Foundations Encoder | パーセプトロンの限界；アナログ ReLU | 単層による XOR 非分離性；多層整流器 ![](images/image334.png) | Minsky & Papert (No. 34), Bryson & Ho (No. 35), Fukushima (No. 36\)85 |
| **1970** | Foundations Optimization | リバースモード自動微分；BFGS | グラフ上の厳密連鎖律 ![](images/image335.png)；準ニュートン | Linnainmaa (No. 37\)113, BFGS (No. 38\) |
| **1971** | Foundations Memory | 8層 GMDH ネットワーク；古皮質理論 | 深層多項式ネットワーク；海馬のスパース連想記憶 | Ivakhnenko (No. 40\)115, Marr (No. 41\) |
| **1972** | Loops Memory | Amari–Hopfield ネットワーク；Wilson–Cowan 集団 | 再帰アトラクタ ![](images/image336.png)；E–I リミットサイクル | Amari (No. 42\)115, Kohonen (No. 43), Wilson & Cowan (No. 46\)120 |
| **1973** | Encoder Loops | V1 皮質の自己組織化；シャントネットワーク | 重みの ![](images/image137.png)\-正規化付き競合ヘブ則；除算コントラスト | von der Malsburg (No. 47\)123, Grossberg (No. 48\) |
| **1974** | Foundations Loops | ニューラルネット向け誤差逆伝播；脳のスピンモデル | 微分の動的フィードバック；温度付きイジング分布 | Werbos (No. 50\)123, Little (No. 51\)127 |
| **1975** | Encoder Memory | Cognitron；CMAC；SK スピングラス | 層の除算抑制；局所ハッシュ符号化；SK ハミルトニアン | Fukushima (No. 52\)122, Albus (No. 53), SK (No. 54\) |
| **1976** | Optimization Loops | リバース AD の学術誌発表（BIT）；ART の先駆 | メモリトレードオフ付きテイラー展開；安定性・可塑性ジレンマ | Linnainmaa (No. 56\)23, Grossberg (No. 57\) |
| **1977** | Loops Optimization | Brain-State-in-a-Box（BSB）；EM アルゴリズム | 超立方体 ![](images/image337.png) 内アトラクタ；潜在変数尤度下界 | Anderson et al. (No. 59\)122, Dempster et al. (No. 62\) |
| **1978** | Memory Foundations | シナプス記憶容量；BIC 規準 | シナプス数に対する記憶容量 ![](images/image146.png) のスケーリング | Little & Shaw (No. 63\)127, Schwarz (No. 64\) |
| **1979** | Encoder | ネオコグニトロン（原論文） | 共有 ![](images/image74.png)\-細胞面（畳み込み）と ![](images/image147.png)\-細胞面（プーリング）のカスケード | Fukushima (No. 67\)86 |
| **1980** | Encoder Optimization | ネオコグニトロン（国際版）；Baur–Strassen 上界 | カスケード ![](images/image338.png) による位置ずれ不変性；勾配計算量評価 ![](images/image339.png) | Fukushima (No. 69\)129, Baur & Strassen (No. 71\) |
| **1981** | Memory Loops | 分散表現；連想 RL | 特徴の相互作用活性化；強化信号による探索勾配 | Hinton & Anderson (No. 72), Barto et al. (No. 74\) |
| **1982** | Loops Encoder | Hopfield ネットワーク；Kohonen マップ（SOM）；Oja 則 | リアプノフ関数 ![](images/image340.png)；位相学習；ニューラル PCA | Hopfield (No. 75), Werbos (No. 76), Kohonen (No. 77), Oja (No. 78\) |
| **1983** | Optimization Loops | Nesterov 加速法；焼きなまし法 | 先読み点での最適降下 ![](images/image161.png)；Actor–Critic RL | Nesterov (No. 81\)143, Kirkpatrick (No. 82), Barto (No. 83\) |
| **1984** | Foundations Diffusion | PAC 学習；連続 Hopfield；ギブスサンプラー | 多項式学習可能性 ![](images/image341.png)；MRF 場上の MCMC 緩和 | Valiant (No. 84\)147, Hopfield (No. 85), Geman (No. 86\) |
| **1985** | Foundations Diffusion | ボルツマンマシン；誤差逆伝播の独立導出 | 相関の位相差勾配 ![](images/image342.png) | Ackley, Hinton & Sejnowski (No. 88\)150, LeCun (No. 89\) |
| **1986** | Foundations Loops | MLP \+ 誤差逆伝播；RBM（Harmonium）；Jordan RNN | 隠れ表現の連鎖勾配 ![](images/image343.png)；無閉路二部エネルギー | Rumelhart, Hinton & Williams (No. 92), Smolensky (No. 94), Jordan (No. 95\) |
| **1987** | STT Loops | TDNN；Fast Weights；オートエンコーダスタック | 音声向け時間 1D 畳み込み；可塑性文脈重み増分 | Waibel (No. 97), Hinton & Plaut (No. 98), Ballard (No. 99), Pineda (No. 101\) |
| **1988** | Encoder Optimization | 逆伝播付き 2D CNN；RBF ネットワーク；TD(![](images/image180.png)) 学習 | 誤差駆動学習付き2次元畳み込み；ベルマン残差ブートストラップ | Zhang (No. 102\)20, Broomhead (No. 103), Sutton (No. 104\) |
| **1989** | Encoder Foundations | LeCun 畳み込みネットワーク（USPS）；近似定理 | ストライド付き 2D カーネルのエンドツーエンド逆伝播；![](images/image344.png) での MLP 稠密性；Q 学習 | LeCun et al. (No. 107), Cybenko (No. 108), Hornik (No. 109), Watkins (No. 111\) |
| **1990** | Loops Optimization | Elman ネットワーク（Simple RNN）；BPTT；Optimal Brain Damage | 隠れ文脈 ![](images/image345.png)；ヘッセ対角による剪定 | Elman (No. 114), Werbos (No. 115), LeCun et al. (No. 116), Schmidhuber (No. 117\) |
| **1991** | MoE Loops Attention | Mixture of Experts；勾配消失；Fast Weights | ゲーティングネットワーク ![](images/image346.png)；![](images/image347.png) の解析；線形自己アテンション | Jacobs et al. (No. 119), Hochreiter (No. 120), Schmidhuber (No. 121\)22 |
| **1992** | Optimization Loops | REINFORCE；ニューラル履歴圧縮器；Polyak 平均化 | 方策勾配 ![](images/image348.png)；RNN 蒸留；SGD 軌跡平均化 | Williams (No. 124), Schmidhuber (No. 125), Polyak & Juditsky (No. 126\) |
| **1993** | Encoder Foundations | シャムネットワーク；変分 MDL；Barron 上界 | 共有重み距離タワー；重みの自由エネルギー；OBS 剪定 | Bromley & LeCun (No. 129), Hinton & van Camp (No. 130), Barron (No. 131\) |
| **1994** | Loops MoE | 長期依存性定理；階層的 MoE | RNN における安定保持と勾配の非両立性；![](images/image198.png) での演算子 ![](images/image349.png) | Bengio et al. (No. 133), Jordan & Jacobs (No. 134), Pearlmutter (No. 135\) |
| **1995** | Foundations Diffusion | ヘルムホルツマシン（Wake–Sleep）；ソフトマージン SVM | 生成器/推論ネットワーク対 ![](images/image350.png)；相互情報量最大化 | Hinton et al. (No. 137), Cortes & Vapnik (No. 139), Bishop (No. 141\) |
| **1996** | Encoder Foundations | V1 のスパース符号化；無限幅ガウス極限 | 過完備辞書による ![](images/image137.png)\-再構成；![](images/image202.png) の NNGP 収束 | Olshausen & Field (No. 142), Neal (No. 143), Goller & Küchler (No. 144\) |
| **1997** | Loops Memory | LSTM；双方向 RNN（BiRNN）；平坦最小値 | 加法セル ![](images/image203.png)（CEC）；時間の順逆両分岐 | Hochreiter & Schmidhuber (No. 146), Schuster & Paliwal (No. 147\) |
| **1998** | Encoder Optimization | LeNet-5；甘利の自然勾配 | Conv–Pool–FC カスケード \+ グラフトランスフォーマー；フィッシャー計量 ![](images/image351.png) | LeCun et al. (No. 150), Amari (No. 152), Sutton & Barto (No. 153\) |
| **1999** | Loops Foundations | LSTM 忘却ゲート；非負値行列因子分解 NMF | 乗法的リセット ![](images/image352.png)；加法的特徴 ![](images/image212.png) | Gers, Schmidhuber & Cummins (No. 155\)155, Lee & Seung (No. 156\) |
| **2000** | Loops Foundations | Peephole LSTM；Softplus；多様体学習（Isomap/LLE） | セル ![](images/image214.png) とゲートの結合；滑らかな活性化 ![](images/image353.png) | Gers et al. (No. 158, 159), Dugas et al. (No. 160), Tenenbaum (No. 161\) |
| **2001** | Loops Encoder | Echo State Networks（ESN）；条件付き確率場（CRF） | 減衰リザバー ![](images/image354.png)；経路の大域正規化 ![](images/image355.png) | Jaeger (No. 163), Lafferty et al. (No. 164), Hastie et al. (No. 165\) |
| **2002** | Diffusion Foundations | 対照発散（CD\-![](images/image2.png)）；構造化パーセプトロン | データ発 1ステップ MCMC による RBM 勾配推定；Torch ライブラリ | Hinton (No. 166), Collins (No. 168), Collobert et al. (No. 169\) |
| **2003** | Foundations Attention/LLM | ニューラル確率言語モデル（NPLM） | 密学習可能単語埋め込み ![](images/image356.png)；CNN 向け弾性歪み | Bengio et al. (No. 170), Simard et al. (No. 171), MacKay (No. 172\) |
| **2004** | Optimization Foundations | ニューラルネット初の GPU 高速化；![](images/image137.png) 対 ![](images/image226.png) 理論 | GPU シェーダでの行列演算（20×）；対数計算量 ![](images/image137.png) | Oh & Jung (No. 173), Ng (No. 174), Welling et al. (No. 175\) |
| **2005** | Diffusion STT Foundations | Score Matching；音声向け BiLSTM；グラフニューラルネット（GNN） | 分配関数 ![](images/image229.png) なしの ![](images/image357.png) 推定；階層的 Softmax | Hyvärinen (No. 176\)163, Graves (No. 177), Gori et al. (No. 179\) |
| **2006** | STT Foundations | CTC；深層信念ネットワーク（DBN）およびオートエンコーダ | 空記号 ![](images/image235.png) 付きアライメント総和；RBM 層別スタック | Graves et al. (No. 181), Hinton et al. (No. 182, 183), Bishop (No. 185\) |
| **2007** | Foundations Optimization | ビッグデータ上の SGD 漸近論；オートエンコーダスタック | 計算時間上限下での1次 SGD の最適性 | Bengio et al. (No. 186), Bottou & Bousquet (No. 187), Mnih (No. 188\) |
| **2008** | Encoder Diffusion | デノイジングオートエンコーダ（DAE）；統一 CNN-NLP | 雑音 ![](images/image358.png) からの清浄 ![](images/image241.png) 再構成；マルチタスク埋め込み；t-SNE | Vincent et al. (No. 190), Collobert & Weston (No. 191), t-SNE (No. 192\) |
| **2009** | Encoder Optimization | ImageNet；CUDA 深層学習；カリキュラム学習 | 1,400万画像と CUDA（70×）へのスケーリング；難易度スケジュール | Deng et al. (No. 193), Raina, Madhavan & Ng (No. 194), Bengio (No. 195\) |
| **2010** | Foundations Optimization | Xavier 初期化；深層ネットワークの ReLU；RNNLM；NCE | 分散保存 ![](images/image359.png)；区分線形 ![](images/image152.png)；Theano | Glorot & Bengio (No. 198), Nair & Hinton (No. 199), Mikolov (No. 200\) |
| **2011** | Optimization Diffusion | AdaGrad；Denoising Score Matching（DSM）；CD-DNN-HMM | 座標別スケーリング ![](images/image360.png)；DAE と ![](images/image361.png) の等価性 | Duchi et al. (No. 204), Vincent (No. 205\)166, Seide et al. (No. 208\) |
| **2012** | Encoder STT | AlexNet；RNN-Transducer（RNN-T）；Dropout；RMSProp | ReLU＋Dropout 付き深層 GPU CNN；オンライン ASR 用結合 Joiner 格子 ![](images/image253.png) | Krizhevsky et al. (No. 210\)167, Graves (No. 211), Hinton (No. 212\) |
| **2013** | Encoder Diffusion | 変分オートエンコーダ（VAE）；Word2Vec；NiN；DQN | ELBO 下界 \+ 再パラメータ化 ![](images/image362.png)；対照 Skip-Gram | Kingma & Welling (No. 217), Mikolov (No. 219), Lin (No. 220), Mnih (No. 222\) |
| **2014** | Attention Diffusion | Seq2Seq \+ Bahdanau Attention；GRU；GAN；Adam オプティマイザ | 文脈のソフトアライメント ![](images/image363.png)；ミニマックス ![](images/image364.png)；適応モーメント | Sutskever (No. 225), Bahdanau (No. 226), Cho (No. 227), GAN (No. 229), Adam (No. 230\) |
| **2015** | Foundations Diffusion | ResNet \+ Kaiming 初期化；BatchNorm；U-Net；拡散 | 恒等ショートカット ![](images/image365.png)；スキップエンコーダ–デコーダ；マルコフ連鎖反転 | He et al. (No. 237), Ioffe (No. 239), U-Net (No. 240), Sohl-Dickstein (No. 241\) |
| **2016** | TTS Loops Foundations | LayerNorm；Pre-LN ResNet；ACT；GELU；WaveNet | トークン特徴正規化；学習可能ループ停止ゲート；膨張畳み込み | Ba (No. 249), He (No. 250), Graves (No. 251), GELU (No. 252), WaveNet (No. 253\) |
| **2017** | Attention/LLM MoE TTS | 標準 Transformer；Sparse MoE；VQ-VAE；AdamW；PPO | ![](images/image366.png)；Top\-![](images/image306.png) ルーティング；離散コードブック；分離重み減衰 | Vaswani (No. 260), Shazeer (No. 261), VQ-VAE (No. 262), AdamW (No. 265), PPO (No. 266\) |
| **2018** | Encoder LLM Loops | BERT；GPT-1；Universal Transformer；Neural ODE；InfoNCE；Shampoo | 双方向 MLM 対 因果 AR；ACT 付きループトランスフォーマー；連続深度 | Devlin (No. 274), Radford (No. 273), Dehghani (No. 275), Chen (No. 276), Shampoo (No. 282\) |
| **2019** | Attention/LLM Loops TTS | GPT-2；RMSNorm；MQA；DEQ；FastSpeech；NCSN；ZeRO/Megatron | シフトなし正規化；単一 KV ヘッド；暗黙不動点 ![](images/image178.png)；長さ調整器 | Radford (No. 285), RMSNorm (No. 286), MQA (No. 287), DEQ (No. 288), FastSpeech (No. 292\) |
| **2020** | LLM Diffusion STT | GPT-3 & スケーリング則；SwiGLU；Linear Attn；DDPM/SDE；ViT；Conformer | ゲート付き FFN；カーネル ![](images/image367.png)；雑音損失 ![](images/image368.png)；16×16 パッチ；Conv+Attn ハイブリッド | Brown (No. 300), SwiGLU (No. 301), DDPM (No. 303), ViT (No. 306), Conformer (No. 307\) |
| **2021** | LLM Loops/SSM TTS | RoPE；ALiBi；Switch MoE；LoRA；CLIP；S4；VITS；SoundStream；LDM | 複素回転 ![](images/image369.png)；ランク ![](images/image371.png) アダプタ ![](images/image370.png)；NPLR SSM；RVQ 音声コーデック；VAE 内拡散 | RoPE (No. 316), LoRA (No. 319), CLIP (No. 320), S4 (No. 324), SoundStream (No. 327), LDM (No. 331\) |
| **2022** | LLM Diffusion STT | FlashAttention；Chinchilla；DiT；Flow Matching / Rectified Flow；Whisper | オンラインソフトマックス付き SRAM タイリング；![](images/image372.png)；adaLN-Zero トランスフォーマー；直線 ODE ![](images/image373.png) | Dao (No. 332), Chinchilla (No. 334), Rectified Flow (No. 338), DiT (No. 341), Whisper (No. 342\) |
| **2023** | LLM Loops/SSM STS | GQA；vLLM；Mixtral 8x7B；Mamba（S6）；RWKV/RetNet；SigLIP；VALL-E；TDT；DPO | グループ化 KV；入力依存 ![](images/image58.png)；シグモイド損失；継続時間によるフレームスキップ | GQA (No. 347), Mamba (No. 356), SigLIP (No. 358), VALL-E (No. 362), TDT (No. 366), DPO (No. 353\) |
| **2024** | LLM MoE Loops STS | DeepSeek-V2/V3（MLA, Aux-Free MoE, MTP）；Mamba-2；xLSTM；GDN；MMDiT；Moshi | MLA 低ランク KV キャッシュ；バイアス均衡化 ![](images/image374.png)；デルタ則 ![](images/image20.png)；全二重 160 ms（Mimi） | DeepSeek (No. 371, 372), Mamba-2 (No. 379), GDN (No. 382), HunyuanVideo (No. 394), Moshi (No. 400\) |
| **2025** | LLM Loops Diffusion Video | DeepSeek-R1 & V3.2（DSA）& mHC；Kimi K2（MuonClip）& KDA；Huginn/Ouro/PLT；LLaDA/Mercury；Wan 2.2 | 検証可能 GRPO；Birkhoff 多面体への Sinkhorn 射影；潜在ループ；dLLM；MoE 動画 | R1 (No. 406), V3.2 (No. 408), mHC (No. 409), K2 (No. 411), Huginn (No. 417), Ouro (No. 418), LLaDA (No. 424\) |
| **2026** | LLM Hybrids Video STS | DeepSeek V4 Pro；Kimi K3（AttnRes）；Gemma 4；Qwen 3.8；Nemotron 3/3.5；Mamba-3；FA-4；LTX-2.5；PersonaPlex | CSA+HCA（KV 10%）；深さ方向アテンション；![](images/image320.png) \+ ![](images/image67.png)\-RoPE；3:1 GDN ハイブリッド；複素 MIMO SSM；音声・動画 DiT | K3 (No. 443\)4, Gemma 4156, Qwen 3.830, Mamba-332, LTX-2.5297 |
| **2027** | LLM Diffusion Optimization | Scale-wise VAR \= dLLM；DeepSeek-V4 KV 位相解析；厳密 BF16 FA-bwd；Hourglass LM；SafeBridge | VAR とマスク拡散の同型性；ソフトマックス勾配保存則；全ループ安全性 | Kumar et al. (WACV'27, No. 444\)17, OpenReview ICLR'2715 |

2024–2026年のオープン言語アーキテクチャにおける二つの決定的構造転換は GPU メモリ管理の平面にある。すなわち、文脈状態の抜本的圧縮（低ランク MLA キャッシュ、およびアテンション層の 75% を系列長非依存の定数行列記憶である Gated DeltaNet や KDA で置換すること）と、総知識容量 0.7–2.8兆パラメータのうち各トークンあたりネットワークのわずか 3.1–10.0% のみを活性化する超スパース重み活性化への移行である4。  
![](images/image375.png)  
示されたメモリ容量を比較すると長文脈エージェント推論の実務経済学が明快に理解できる。均一なフルアテンションモデルでは KV キャッシュの線形増大が急速にモデル重み自体の容量を超え、対話履歴を保持するだけのために複数ノードへの推論分散を余儀なくされる196。これに対し 3:1 ハイブリッドアーキテクチャはネットワークの 75% の層でメモリ増加を完全に凍結し（文脈長が 32K でも 1M トークンでも BF16 で 72 MiB 一定に維持）、3–5% の活性エキスパートとの組合せによって同等品質のまま多段階軌跡を1桁安価にサービングすることを可能にする30。

### **Table A.2. オープンフラッグシップ LLM およびハイブリッドのアーキテクチャ仕様とベンチマーク（2024–2026）**

*出典注記（2026年11月25日時点）：* 数値は開発者の公式テクニカルレポートおよびモデルカードに基づく。独立計測またはレビュー（Epoch AI、Artificial Analysis、技術ダイジェスト）が存在する場合はセル内に明記した31。ダッシュ（—）は一次資料に比較可能な指標公開がないことを示す。

| モデル（公開時期、ライセンス） | 総計 / 活性重み | アテンション / SSM およびエキスパート構成 | 文脈窓 | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (2024年12月, MIT)29 | 671B / 37B (5.5%) | 61層：MLA \+ Aux-Loss-Free MoE (8/256 \+ 共有1) \+ MTP | 128K | 75.9 (0324 で 81.2) | 59.1 (0324 で 68.4) | 39.2 ('24; 0324 で 59.4) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (2025年1月/5月, MIT)268 | 671B / 37B (5.5%) | V3 ベース \+ 多段階検証可能 RL (GRPO) | 128K | 84.0 | 71.5 (0528 で 81.0) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (2025年4月, Llama 4\)280 | 400B / 17B (4.3%) | 密層と MoE 層の交互配置 (1/128 \+ 共有1)、早期融合 | 1M (Scout は 10M) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (2025年5月/7月, Apache 2.0)247 | 235B / 22B (9.4%) | 94層：GQA (64Q / 4KV) \+ MoE (8/128)、Think/Non-Think モード | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (2025年7月, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | 61層：MLA (64ヘッド) \+ MoE (8/384 \+ 共有1)、MuonClip 学習 | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (multi 71.6) |
| **GLM-4.5** (2025年7月, MIT)282 | 355B / 32B (9.0%) | 深層 MoE \+ GQA \+ MTP、Thinking / Non-Thinking ハイブリッド | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (2025年12月, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ 統一エージェント GRPO | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Multilingual) |
| **Nemotron 3 Nano** (2025年12月, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Mamba-2 \+ GQA ハイブリッド \+ 細粒度 MoE (6/128)、NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (tools 75.0) | 89.1 ('25) / 99.2 (tools) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (2026年2月/4月, MIT)321 | 744B / 40B (5.4%) | 80層：MLA \+ **DSA** \+ 256エキスパート \+ Muon \+ 非同期 RL APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (2026年春, Apache 2.0)353 | 397B / 17B (4.3%) | 3:1 ハイブリッド（75% **Gated DeltaNet** \+ 25% GQA）\+ Sparse MoE | 256K | — | 88.4 (ダイジェスト) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (2026年4月/7月, Apache 2.0)324 | 30.7B / 30.7B (100%) | 60層：5:1 SWA/Global、![](images/image320.png) **\+ ![](images/image67.png)\-RoPE**（KV 37.5%削減）、MTP | 256K | 85.2 | 84.3 (Epoch min 75.8) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (2026年4月/7月, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | 30層：5:1 SWA/Global（![](images/image320.png)、![](images/image67.png)\-RoPE）\+ MoE (8/128 \+ 共有1) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (2026年6月, OpenMDW)326 | 550B / 55B (10.0%) | 108層：Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (2026年7月, Kimi K3 Lic.)4 | 2.8T / 104B (3.7%) | 3:1 ハイブリッド（**KDA** \+ Gated MLA NoPE）\+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (2026年8月, MIT)31 | 1.6T / \~49B (3.1%) | **CSA \+ HCA** ハイブリッド（1M で V3.2 比 FLOPs 27%・KV 10%）\+ Muon (\>32T tok.) | 1M | — | \>90.0 (リリースレビュー) | — | 93–94 (リリースレビュー) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (2026年8月, Apache 2.0)30 | 27B / 27B (100%, VLM) | 64層：**48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (2026年8月, Open)1 | 770B / 49B (6.4%) | 78層：Gated MLA \+ **DSA (IndexCache)** \+ 4レーン **iHC** \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (2026年10月, OpenMDW)327 | 120B / 12B (10.0%) | Mamba-2 \+ GQA ハイブリッド \+ LatentMoE (512 exp.) \+ 再帰 MTP ドラフター | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

2025年世代と2026年世代の知能密度ダイナミクスは、難関科学・オリンピック課題（GPQA Diamond および AIME 2026）を再帰深度モデルのパラメータ効率と並べて比較するととりわけ鮮明になる10。  
![](images/image376.png)  
示されたデータは重要な法則性を明らかにしている。逐次演繹推論タスク（AIME、MATH-500）において決定的なのは独立パラメータの生総数ではなく、*逐次的な非線形変換の実効深度*であり、これはインコンテキスト推論モード（活性 3.8B パラメータの Gemma 4 26B-A4B の Thinking モードが AIME 2026 を非推論 Gemma 3 27B の 20.8% に対し 88.3% へ引き上げる）によって明示的に達成されるか、あるいは Ouro-2.6B において共有層スタックを ![](images/image317.png) 回再帰通過させることで隠れ状態内部に暗黙的に達成される286。

### **Table A.3. 再帰深度（ループ型）および拡散言語モデル（2025–2026）**

| モデル / アーキテクチャ | パラダイムと深さトポロジー | 固有パラメータ / 学習トークン | 主要実験指標と高速化 |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | 入力 ![](images/image315.png) の連結再注入と ![](images/image314.png) を伴うサンドイッチループ ![](images/image313.png)、![](images/image316.png)（![](images/image377.png)） | 3.5B / 800B トークン（4,096 MI250X） | ループ数増大 ![](images/image378.png) に伴い ARC-Easy 49.07%![](images/image275.png)69.91%、HellaSwag 43.46%![](images/image275.png)65.21%、GSM8K CoT ![](images/image275.png)42.08%；4スロット横断ゼロショット KV 共有で MT-Bench 劣化なし（5.86）284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | 学習可能早期脱出ゲート（ACT gate）付き全スタックループ（![](images/image317.png)） | 1.4B および 2.6B / 7.7T トークン | **Ouro-1.4B**：MMLU 67.3%、GSM8K 78.9%、MATH-500 82.4%；**Ouro-2.6B**：MMLU 74.6%、MMLU-Pro 55.7%、BBH 80.5%、MATH-500 **90.8%**（最大 12B 密モデルに匹敵）286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Cross-Loop Parallelism（CLP）パイプライン \+ 第1ループ共有 KV \+ Gated SWA（![](images/image379.png)） | 1.7B 活性 / 7B 密（コード・テキスト 18T トークン） | 逐次遅延ペナルティ解消（![](images/image380.png) で +96%![](images/image275.png)\~4% オーバーヘッド）；2ループで精度 +5.0ポイント、CLP 位相シフトにより ![](images/image381.png) で飽和を診断33 |
| **Inkling 2 Mini** (Thinking Machines, 2026年11月)197 | 24層を ![](images/image382.png) 回適用するサンドイッチ \+ AttnRes \+ MoE (8/128) | 総計 26.4B / 固有活性 3.4B（活性化 5.4B） | 文脈 1,048,576 トークン、Apache 2.0、1ブロックあたり局所 SWA (1024) 5層＋大域 GQA 1層、KV キャッシュ 192 KiB/token197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | 双方向マスク拡散トランスフォーマー（MDM、重み付き ![](images/image318.png) ELBO） | 8B 密；7B-A1B MoE | 同等 FLOPs で LLaMA-3 8B とパリティ；Instruct（ブロック非マスク化）：GSM8K **78.6%**、MATH **42.2%**、CMMLU 69.9%；反転の呪いを克服57 |
| **Dream 7B** (arXiv:2508.15487)57 | 自己回帰重みから初期化した離散拡散 LLM | 7B 密 | MATH **51.2%**、HumanEval **54.3%**、強力な計画能力と双方向穴埋め57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | 並列トークン生成を備えた商用拡散コード LLM | 非公開規模（数兆トークン） | 標準 NVIDIA H100 上スループット：**1,109 tok/s**（Mini）および **737 tok/s**（Small）（Artificial Analysis 計測、AR モデル比最大 10 倍高速）58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | 離散拡散デノイザ内の前期〜中期層選択的ループ | 125M–170M（NeurIPS 2026） | FineWeb-Edu 上で **3.34倍少ない学習 FLOPs** で同一検証 NLL に到達；GSM8K +8.5ポイント；適応脱出でループ最大 34.8% 削減56 |

### **Table A.4. 画像・動画向け視覚エンコーダおよび生成モデル（2012–2026）**

| モデル（年） | 種別と主要機構 | 規模 / 潜在圧縮 | 検証済み品質・速度指標 |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | 2D CNN（ReLU+Dropout）から残差ネットワークおよびパッチトランスフォーマーへの進化 | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | ImageNet-1K Top-1 正解率：**63.3%**（AlexNet）![](images/image275.png) **78.3%**（ResNet-152、アンサンブル Top-5 誤り 3.57%）![](images/image275.png) **88.55%**（ViT-H/14 JFT）177 |
| **SigLIP 2** (2025年2月, arXiv:2502.14786)300 | 多言語 ViT（109言語）：Sigmoid 損失 \+ LocCa デコーダ \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | ImageNet-1K ゼロショット Top-1：**84.3%**（So400m/16 @ 512px）および **85.0%**（ViT-g/16 @ 384px）；COCO T2I R@1：B/16 で 53.2%300 |
| **V-JEPA 2** (2025年6月, arXiv:2506.09985)59 | ピクセル・テキストなしの動画特徴自己教師あり予測 \+ V-JEPA 2-AC | VideoMix22M 学習（384×384 最大 64 フレーム） | Something-Something v2：**77.3%** Top-1；PerceptionTest：**84.0%**；Epic-Kitchens-100 行動予測：**39.7 R@5**（相対 +44%）59 |
| **DINOv3** (2025年8月, arXiv:2508.10104)301 | 17億画像上の自己蒸留 \+ 密パッチマップの **Gram Anchoring** | 21.6M（ViT-S/16）から **7B**（ViT-7B/16）まで | 凍結特徴の線形プロービング：ImageNet-1K **88.0%**、ADE20k セグメンテーション **55.9 mIoU**（DINOv2-g/14 の 49.5 対比）301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | ImageNet 256×256 生成の進化：ピクセル U-Net ![](images/image275.png) VAE U-Net ![](images/image275.png) DiT ![](images/image275.png) DINOv2 アライメント ![](images/image275.png) 分離 DiT | 554M / 400M / 675M / 675M / 675M | ImageNet 256×256 上の FID-50K（CFG 付き、低いほど良）：**4.59**（ADM）![](images/image275.png) **3.60**（LDM-4）![](images/image275.png) **2.27**（DiT-XL/2）![](images/image275.png) **2.06**（SiT-XL/2）![](images/image275.png) **1.42**（+REPA、収束 17.5 倍高速）![](images/image275.png) **1.26**（DDT-XL/2、2025–2026）36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (2025年11月, BFL)174 | 潜在 Rectified Flow \+ MMDiT；第2版では VLM Mistral-3 24B \+ 128チャネル VAE | 12B（FLUX.1）![](images/image275.png) 32B（FLUX.2 \[dev\]） | ステップ数制御と精密タイポグラフィを備えた最大 4 MP の統合生成および複数画像編集299 |
| **HunyuanVideo** (2024年12月) & **1.5** (2025年11月)257 | Dual-to-Single Stream DiT \+ MLLM テキストエンコーダ \+ Causal 3D-VAE \+ 3D-RoPE | 13B（v1.0、4×8×8 圧縮）/ **8.3B**（v1.5） | v1.0：ブラインド評価で動き品質 66.5%（60–80 GB VRAM）；v1.5：**単一 RTX 4090 上で約 75 秒**レンダリング（ステップ蒸留）297 |
| **Wan 2.1** (2025年2月) & **Wan 2.2** (2025年7月, Apache 2.0)172 | Flow-Matching DiT；2.2 では **SNR による 2エキスパート時間 MoE** と圧縮 VAE | **27B-A14B MoE**（4×8×8）および **TI2V-5B**（4×16×16） | オープンモデル中で審美性首位（Wan-Bench 2.0 で 85.3）および VBVR（CogVideoX-1.5 の 0.273 に対し 0.371）；5B モデルは単一 RTX 4090 で 720p@24fps を描画172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (2026年8月, Lightricks)259 | 超圧縮 Video-VAE（1:192）![](images/image275.png) 1D/3D-RoPE クロスアテンション付き**非対称2ストリーム音声・動画 DiT** | 2B/13B ![](images/image275.png) 19B（14B 動画 \+ 5B 音声）![](images/image275.png) **22B**（+Gemma 4 12B） | 最大 4K（Fast で最長 20 秒）動画と 24 kHz ステレオ音声（対話・効果音・リップシンク）を単一パスで同期生成；FP8 で 12–24 GB VRAM から動作297 |

2026年までに、視覚領域と音声領域の双方において生成モデルは二つの根本的な物理限界へ肉薄した。すなわち、潜在オートエンコーダ自身の再構成精度限界（ImageNet 256×256 上の標準 SD-VAE で rFID \= 1.20）と、人間の生会話における発話交代間の自然なポーズ平均時間（言語横断計測で 230 ms）である70。  
![](images/image383.png)  
デノイザが SD-VAE 自身の 1.20 に対して FID 1.26 の閾値に到達したという事実は、2025年後半–2026年に研究の焦点が拡散トランスフォーマー自体の改変からオートエンコーダの潜在空間再設計——REPA-E による VAE のエンドツーエンド調整から **FLUX.2-VAE** の 128 チャネル空間や **Wan2.2-VAE** の高圧縮動画空間まで——へと移った理由を説明している36。一方、音声スタックでは **12.5 Hz**（Mimi、Qwen3-Omni、Qwen3-TTS における 80 ms ステップ）という超低フレームレートへの移行により、初回音声パケットの生成を自己回帰デコーダの 1–2 ステップに収めることが可能となり、割り込みを伴うライブ音声対話のタイミングが人間同士の会話と見分けがつかない水準に達した48。

### **Table A.5. 音声スタックの総括特性および指標：STT（ASR）、TTS、および Full-Duplex STS（2020–2026）**

| システム（開発元、年） | クラスとアーキテクチャ | トークンレート / コーデック | 検証済み精度・速度・遅延指標 |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020)203 | STT Macaron FFN \+ MHSA \+ DepthwiseConv \+ RNN-T ハイブリッド | 25 Hz（4倍サブサンプリング） | LibriSpeech test-clean / test-other WER：**2.1% / 4.3%**（LM なし）、**1.9% / 3.9%**（LM あり）；10M 版：2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT 1.55B エンコーダ–デコーダ Transformer（32+32層、128ビン mel） | 50 Hz エンコーダ（30秒窓） | LibriSpeech test-clean **1.86–2.01% WER**、test-other **4.2–5.0% WER**；FLEURS 99言語平均 ~10.6% WER；速度 ~145.5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024)263 | STT 非自己回帰 ASR エンコーダ \+ 感情（SER）\+ 音響イベント | NAR エンドツーエンド | Whisper-Large 比 **15倍超高速**・Whisper-Small 比 **5倍超高速**、感情および音響イベント認識付き263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, 2025年9月)193 | STT FastConformer（8倍ストライド）\+ **TDT**（0–4フレームスキップ）/ AED | **12.5 Hz**（80 ms フレーム） | **Parakeet-TDT-0.6B-v3**：平均 WER 6.32%、速度 **3,332.7 RTFx**（LLM-ASR 比 54 倍高速）；**Canary-1B-v2**：25言語、英語 WER 7.15%、749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT ネイティブ音声 LLM（3B/24B、32K 文脈 \= 40分 \+ function calling） | ストリーミング符号化 | Apache 2.0；**Voxtral Realtime** は **480 ms** 遅延でオフライン Whisper と同等、960 ms でベースラインを凌駕316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer SSL（グラフ均衡化付き 200万時間 HuBERT 型） | 25 Hz（40 ms ステップ） | 過少代表の中央アジア言語および自然発話電話コーパスで Whisper Large-v3 と Omnilingual-1B を凌駕317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, 2026年10月)348 | STT 並列エキスパートエンコーダ（0.6B TDT \+ 凍結 Sortformer）\+ LLM | 30秒チャンク（375フレーム、12.5 Hz） | 65K トークンにわたる逐語・整形同時書き起こし、単語タイムスタンプ、エンドツーエンド話者分離（BF16/FP8/NVFP4）348 |
| **CosyVoice 3** (Alibaba, 2025年5月)46 | TTS 音声トークン AR-LLM \+ Flow-Matching 生成器 \+ DiffRO RL | **25 Hz** 単一ストリーム **FSQ**（MinMo） | CV3-Eval「実環境」参照ベンチマーク首位、双方向バイストリーミングおよび言語横断音声クローン46 |
| **Qwen3-TTS** (Alibaba, 2026年1月)341 | TTS デュアルトラック LLM（0.6B/1.7B、500万時間）\+ 16コードブック **MTP** | **12.5 Hz**（16 RVQ）または **25 Hz**（DiT） | 因果 12.5 Hz 経路で初回音声パケット **~97–100 ms**；CosyVoice 3 比 ZH$\rightarrow$KO 誤り 66% 削減（WER 14.4 対 4.82）；10分超の安定発話63 |
| **Kyutai Pocket TTS** (2026年1月, MIT)315 | TTS 潜在雑音付加付き連続音声 LM（100M パラメータ） | GPU なし 24 kHz 出力 | **2 CPU コア（MacBook Air M4）でリアルタイム比 ~6倍速**、初回チャンク遅延 ~200 ms、音声クローン、6言語344 |
| **Fish Audio S2-Pro** (2026年3月)158 | TTS 逐次 Dual-AR（コードブック上の高速 AR）\+ GRPO \+ SGLang | 10コードブック RVQ（DAC ベース） | 80+ 言語、**TTFA ~100 ms**、H200 上で **RTF 0.195**（\>3000 tok/s）、EmergentTTS-Eval 勝率 81.88%（パラ言語 91.61%）55 |
| **Moshi \+ Mimi** (Kyutai, 2024年10月)26 | STS 全二重 RQ-Transformer（7B Helium \+ Depth Tr.）\+ Inner Monologue | **Mimi：12.5 Hz**、8 RVQ、**1.1 kbit/s** | 史上初オープン全二重 STS：理論 **160 ms** / 実測 **200 ms** 遅延；ストリーミング TTS WER 4.7%、ASR WER 5.7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS オムニモーダル **Thinker–Talker MoE** \+ **AuT** エンコーダ \+ 因果 Code2Wav | **12.5 Hz** RVQ \+ MTP（3.5 では ARIA） | 音声対話遅延 **234 ms**（音声＋動画 547 ms）、テキスト MMLU（81.69%）劣化なしで 36 音声ベンチマーク中 32 でオープン SOTA304 |
| **NVIDIA PersonaPlex 7B** (2026年1月)68 | STS 固定ハイブリッドプロンプト（テキスト＋音声）付き全二重（Moshi \+ Mimi ベース） | **12.5 Hz** Mimi（2,048フレーム窓） | Full-Duplex-Bench 自然さ DMOS **3.90 ± 0.15**（Gemini 3.72、Moshi 3.11 対比）、クローン音声類似度 SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, 2026年9月)69 | STS 全二重デコーダ \+ ストリーミングエンコーダ \+ 補助 RNN-T 分岐 \+ **Tool Calling** | ストリーミング並列出力 | Full-Duplex-Bench 1.0：**割り込み処理 100%**、応答品質 4.33/5；FDB 1.5：相槌後の**発話復帰 93%**；FDB 3.0：**ツール選択 F1 82.5%**69 |

### **Table A.6. ニューラルネットワークアーキテクチャおよびカーネルの主要オープンリポジトリ一覧（Open-Source Ecosystem）**

| ドメイン | リポジトリ（GitHub / 組織） | ライセンス | 実装機構と工学的価値 |
| :---- | :---- | :---- | :---- |
| **LLM アーキテクチャカタログ** | rasbt/llm-architecture-gallery197 | Apache-2.0 | 現代 LLM 132 アーキテクチャの models.yml メタデータ、構成図、メモリ計算機（2026年11月更新） |
| **アテンションカーネル（Hopper / Blackwell）** | Dao-AILab/flash-attention223 | BSD-3 | Python CuTe-DSL による FlashAttention-1/2/3 および **FlashAttention-4**（条件付きオンラインソフトマックス、B200 非同期パイプライン） |
| **潜在・スパースアテンション \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | MLA、DeepSeek Sparse Attention（DSA）、FP8 GEMM、およびサーバ横断エキスパートルーティングの参照実装 |
| **Birkhoff 多面体上のハイパー接続** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Sinkhorn–Knopp 射影を備えた DeepSeek **mHC**（arXiv:2512.24880）の研究実装 |
| **線形アテンションおよびデルタネットワーク** | fla-org/flash-linear-attention9 | MIT | **Gated DeltaNet**、**GDN-2**、**Kimi Delta Attention（KDA）**、GLA、RetNet、RWKV-7、および **AttnRes** 向け高速 Triton / TileLang カーネル |
| **状態空間モデル（SSM）** | state-spaces/mamba (s4)207 | Apache-2.0 | **S4**、**S4D**、**Mamba-1**、**Mamba-2（SSD）**、および **Mamba-3（MIMO \+ Complex RoPE）** の公式 CUDA スキャナ・ブロック |
| **行列 LSTM および動的 RNN** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | **mLSTM / xLSTM 7B** および **RWKV-5/6/7（"Goose"）** の動的状態発展向け Triton/CUDA カーネル |
| **再帰深度およびループ型 LM** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | **Huginn-0125** の再帰深度事前学習とループ型 **Ouro** モデルの適応早期脱出 |
| **推論時ファストウェイト学習** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | 純粋 PyTorch による大チャンクテスト時学習 **LaCT** と 2次前処理器 **SOAP** |
| **拡散 LLM および現代エンコーダ** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | マスクテキスト拡散 **LLaDA-8B / MoE**、長文脈エンコーダ **ModernBERT**、および **SigLIP 2** |
| **画像および音声・動画 DiT 生成** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2296 | Apache-2.0 / Comm. | 初代 LDM から MoE 動画生成器 **Wan 2.2** および同期音声・動画 **LTX-2 / LTX-2.5** までの全スタック |
| **音声および全二重スタック** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | **Mimi** コーデック、全二重 **Moshi**・**PersonaPlex**、**FastConformer / TDT** デコーダ、オムニモデル **Qwen3-Omni**、および CPU 合成 **Pocket TTS** |

## **Appendix B. 主要全機構の参照プログラムコードリスト**

以下に、1958–2027年の各章で扱った全10ドメインの中核数理機構を実装する12の自己完結型 Python（torch）モジュールを示す。

### **Listing B.1. パーセプトロン（1958）およびリバースモード自動微分エンジン（1970–1986）**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RosenblattPerceptron:
    """1958–1962: Rosenblatt's linear perceptron with Novikoff's convergence bound (R/gamma)^2."""
    def __init__(self, dim: int, lr: float = 1.0):
        self.w = torch.zeros(dim)
        self.b = torch.zeros(1)
        self.lr = lr

    def fit_step(self, x: torch.Tensor, y: float) -> bool:
        margin = y * (torch.dot(self.w, x) + self.b)
        if margin <= 0.0:
            self.w = self.w + self.lr * y * x
            self.b = self.b + self.lr * y
            return True
        return False

class ScalarNode:
    """1970, 1976, 1986: Reverse-mode automatic differentiation (Linnainmaa / Rumelhart et al.)."""
    def __init__(self, val: float, parents: tuple = ()):
        self.val = float(val)
        self.grad = 0.0
        self._parents = parents

    def __add__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val + other.val, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val * other.val, ((self, other.val), (other, self.val)))

    def tanh(self) -> "ScalarNode":
        t = math.tanh(self.val)
        return ScalarNode(t, ((self, 1.0 - t * t),))

    def backward(self) -> None:
        topo, visited = [], set()

        def build(node: "ScalarNode") -> None:
            if node not in visited:
                visited.add(node)
                for parent, _ in node._parents:
                    build(parent)
                topo.append(node)

        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            for parent, local_deriv in node._parents:
                parent.grad += node.grad * local_deriv
```

### **Listing B.2. Transformer++ の基本ブロック：RMSNorm（2019）、SwiGLU（2020）、および Conformer ブロック（2020）**

```python
class RMSNorm(nn.Module):
    """2019: Root Mean Square Layer Normalization without mean centering (Zhang & Sennrich)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight

class SwiGLUFFN(nn.Module):
    """2020: The gated fully connected subnetwork SwiGLU (Shazeer)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class ConformerConvModule(nn.Module):
    """2020: Convolution module of Conformer / FastConformer (Pointwise GLU -> Depthwise Conv1d -> SiLU)."""
    def __init__(self, d_model: int, kernel_size: int = 15):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                            padding=kernel_size // 2, groups=d_model)
        self.gn = nn.GroupNorm(1, d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw_in(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = self.pw_out(F.silu(self.gn(self.dw(h)))).transpose(1, 2)
        return x + h
```

### **Listing B.3. ゲート付き記憶の進化：忘却ゲート付き LSTM（1997–2000）対 xLSTM の mLSTM（2024–2025）**

```python
class ForgetGateLSTMCell(nn.Module):
    """1997–2000: Classic LSTM cell with the constant error carousel (CEC) and a forget gate."""
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.proj = nn.Linear(d_in + d_hid, 4 * d_hid)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        i, f, o, g = self.proj(torch.cat([x_t, h_prev], dim=-1)).chunk(4, dim=-1)
        c_t = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)
        h_t = torch.sigmoid(o) * torch.tanh(c_t)
        return h_t, c_t

class MatrixLSTMCell(nn.Module):
    """2024–2025: mLSTM cell from xLSTM 7B with matrix memory C_t and soft-capping of the gates."""
    def __init__(self, d_model: int, d_head: int = 64, softcap: float = 15.0):
        super().__init__()
        self.scale = d_head ** -0.5
        self.softcap = softcap
        self.wq = nn.Linear(d_model, d_head, bias=False)
        self.wk = nn.Linear(d_model, d_head, bias=False)
        self.wv = nn.Linear(d_model, d_head, bias=False)
        self.gates = nn.Linear(d_model, 2)
        self.wo = nn.Linear(d_model, d_head, bias=False)

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return self.softcap * torch.tanh(x / self.softcap)

    def step(self, x_t: torch.Tensor, C_prev: torch.Tensor, n_prev: torch.Tensor, m_prev: torch.Tensor):
        q = self.wq(x_t).unsqueeze(-1)
        k = (self.wk(x_t) * self.scale).unsqueeze(-1)
        v = self.wv(x_t).unsqueeze(-1)
        raw_i, raw_f = self._cap(self.gates(x_t)).chunk(2, dim=-1)
        log_f = -F.softplus(-raw_f).unsqueeze(-1)
        log_i = raw_i.unsqueeze(-1)

        m_t = torch.maximum(log_f + m_prev, log_i)
        i_t = torch.exp(log_i - m_t)
        f_t = torch.exp(log_f + m_prev - m_t)

        C_t = f_t * C_prev + i_t * (v @ k.transpose(-1, -2))
        n_t = f_t * n_prev + i_t * k
        denom = torch.clamp((n_t.transpose(-1, -2) @ q).abs(), min=1.0)
        h_tilde = (C_t @ q) / denom
        h_t = torch.sigmoid(self.wo(x_t)) * h_tilde.squeeze(-1)
        return h_t, C_t, n_t, m_t
```

### **Listing B.4. 行列オプティマイザ：Newton–Schulz 反復・QK-Clip 付き Muon（2024–2026）および SOAP（2024–2025）**

```python
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """2024–2026: Five-step polynomial orthogonalization of the momentum matrix in the Muon optimizer."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X

@torch.no_grad()
def apply_qk_clip(wq: torch.Tensor, wk: torch.Tensor, max_attn_logit: float, tau: float = 100.0) -> None:
    """2025: The QK-Clip attention-logit stabilizer from Kimi K2 (MuonClip)."""
    if max_attn_logit > tau:
        scale = (tau / max_attn_logit) ** 0.5
        wq.mul_(scale)
        wk.mul_(scale)

class MinimalSOAPStep:
    """2024–2025: The SOAP optimizer step — running Adam in the eigenbasis of the Shampoo preconditioner."""
    def __init__(self, shape: tuple[int, int], lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, precond_freq: int = 10):
        m, n = shape
        self.lr, self.b1, self.b2, self.freq = lr, beta1, beta2, precond_freq
        self.step_idx = 0
        self.L, self.R = torch.zeros(m, m), torch.zeros(n, n)
        self.QL, self.QR = torch.eye(m), torch.eye(n)
        self.exp_avg, self.exp_avg_sq = torch.zeros(m, n), torch.zeros(m, n)

    @torch.no_grad()
    def step(self, W: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        self.step_idx += 1
        self.L.lerp_(G @ G.T, 1.0 - self.b2)
        self.R.lerp_(G.T @ G, 1.0 - self.b2)

        G_rot = self.QL.T @ G @ self.QR
        self.exp_avg.lerp_(G_rot, 1.0 - self.b1)
        self.exp_avg_sq.lerp_(G_rot.pow(2), 1.0 - self.b2)

        step_rot = self.exp_avg / (self.exp_avg_sq.sqrt() + 1e-8)
        W.sub_(self.lr * (self.QL @ step_rot @ self.QR.T))

        if self.step_idx % self.freq == 0:
            _, QL_new = torch.linalg.eigh(self.L + 1e-6 * torch.eye(self.L.size(0), device=G.device))
            _, QR_new = torch.linalg.eigh(self.R + 1e-6 * torch.eye(self.R.size(0), device=G.device))
            self.exp_avg = QL_new.T @ self.QL @ self.exp_avg @ self.QR.T @ QR_new
            self.QL, self.QR = QL_new, QR_new
        return W
```

### **Listing B.5. 現代アテンションスタック：p-RoPE（2021/2026）、FlashAttention-4 オンラインソフトマックス（2022–2026）、MLA（2024）、および DSA（2025）**

```python
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, p_ratio: float = 0.25) -> torch.Tensor:
    """2021, 2026: Partial rotary position embedding p-RoPE (RoFormer / Gemma 4 / Qwen 3.8)."""
    rot_dim = int(x.size(-1) * p_ratio) // 2 * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)

def flash_attention_v4_tiled(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                             block_size: int = 64, tau: float = 0.25) -> torch.Tensor:
    """2022–2026: Blockwise online softmax with conditional skipping of rescaling (FlashAttention-4)."""
    B, H, T, D = Q.shape
    scale = D ** -0.5
    O = torch.zeros_like(Q)
    m = torch.full((B, H, T, 1), -float("inf"), device=Q.device, dtype=Q.dtype)
    ell = torch.zeros((B, H, T, 1), device=Q.device, dtype=Q.dtype)

    for j in range(0, T, block_size):
        Kj = K[:, :, j:j + block_size]
        Vj = V[:, :, j:j + block_size]
        Sj = torch.matmul(Q, Kj.transpose(-1, -2)) * scale

        mj_cand = torch.maximum(m, Sj.amax(dim=-1, keepdim=True))
        need_rescale = (mj_cand - m) > tau
        mj = torch.where(need_rescale, mj_cand, m)
        alpha = torch.where(need_rescale, torch.exp(m - mj), torch.ones_like(m))

        Pj = torch.exp(Sj - mj)
        ell = alpha * ell + Pj.sum(dim=-1, keepdim=True)
        O = alpha * O + torch.matmul(Pj, Vj)
        m = mj
    return O / ell

class MultiHeadLatentAttentionDSA(nn.Module):
    """2024–2026: Compressed MLA cache (DeepSeek-V2/V3) with the lightweight top-k DSA indexer (DeepSeek-V3.2)."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_head: int = 64,
                 d_latent_kv: int = 128, top_k_tokens: int = 64):
        super().__init__()
        self.n_heads, self.d_head, self.top_k = n_heads, d_head, top_k_tokens
        self.wq = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.w_dkv = nn.Linear(d_model, d_latent_kv, bias=False)
        self.w_uk = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.idx_q = nn.Linear(d_model, 32, bias=False)
        self.idx_k = nn.Linear(d_latent_kv, 32, bias=False)
        self.wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        c_kv = self.w_dkv(h)
        q = self.wq(h).view(B, T, self.n_heads, self.d_head)

        k_sel = min(self.top_k, T)
        idx_scores = torch.matmul(self.idx_q(h), self.idx_k(c_kv).transpose(-1, -2))
        causal = torch.triu(torch.full((T, T), -float("inf"), device=h.device), diagonal=1)
        _, top_indices = torch.topk(idx_scores + causal, k=k_sel, dim=-1)

        c_selected = c_kv.unsqueeze(1).expand(B, T, T, -1).gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, c_kv.size(-1))
        )
        k = self.w_uk(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)
        v = self.w_uv(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)

        attn_logits = torch.einsum("bthd,btkhd->bthk", q, k) * (self.d_head ** -0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)
        out = torch.einsum("bthk,btkhd->bthd", attn_weights, v).reshape(B, T, -1)
        return self.wo(out)
```

### **Listing B.6. ペナルティ不要負荷均衡化を備えた Sparse Normalized LatentMoE（2024–2026）**

```python
class NormalizedLatentMoE(nn.Module):
    """2024–2026: A synthesis of Aux-Loss-Free MoE (DeepSeek-V3) and Normalized LatentMoE (Nemotron 3 / Kimi K3)."""
    def __init__(self, d_model: int = 512, d_latent: int = 192, n_routed: int = 16,
                 top_k: int = 4, d_expert: int = 256, bias_lr: float = 1e-3):
        super().__init__()
        self.top_k, self.bias_lr = top_k, bias_lr
        self.down_proj = nn.Linear(d_model, d_latent, bias=False)
        self.up_proj = nn.Linear(d_latent, d_model, bias=False)
        self.post_agg_norm = RMSNorm(d_latent)

        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_routed))

        self.shared_expert = SwiGLUFFN(d_model, 2 * d_expert)
        self.experts = nn.ModuleList([SwiGLUFFN(d_latent, d_expert) for _ in range(n_routed)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        z_flat = self.down_proj(x_flat)

        scores = torch.sigmoid(self.router(x_flat))
        _, top_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        weights = torch.gather(scores, 1, top_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=len(self.experts)).float()
                self.expert_bias.add_(self.bias_lr * torch.sign(counts.mean() - counts))

        agg_latent = torch.zeros_like(z_flat)
        for i, expert in enumerate(self.experts):
            tok_ids, slot_ids = torch.where(top_idx == i)
            if tok_ids.numel() > 0:
                agg_latent.index_add_(0, tok_ids, expert(z_flat[tok_ids]) * weights[tok_ids, slot_ids, None])

        routed_out = self.up_proj(self.post_agg_norm(agg_latent))
        return (routed_out + self.shared_expert(x_flat)).view(B, T, D)
```

### **Listing B.7. 線形デルタネットワークと SSM：Gated DeltaNet / KDA（2024–2026）および Mamba-3 MIMO RoPE-SSM（2026）**

```python
class KimiDeltaAttentionLayer(nn.Module):
    """2024–2026: Gated DeltaNet / Kimi Delta Attention (KDA) with bounded per-channel decay."""
    def __init__(self, d_model: int = 256, d_k: int = 64, d_v: int = 64, g_min: float = -4.0):
        super().__init__()
        self.d_k, self.d_v, self.g_min = d_k, d_v, g_min
        self.wq = nn.Linear(d_model, d_k, bias=False)
        self.wk = nn.Linear(d_model, d_k, bias=False)
        self.wv = nn.Linear(d_model, d_v, bias=False)
        self.w_beta = nn.Linear(d_model, 1)
        self.w_decay = nn.Linear(d_model, d_k)
        self.w_gate = nn.Linear(d_model, d_v)
        self.wo = nn.Linear(d_v, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = F.normalize(self.wq(x), dim=-1)
        k = F.normalize(self.wk(x), dim=-1)
        v = self.wv(x)
        beta = torch.sigmoid(self.w_beta(x)).unsqueeze(-1)
        alpha = torch.exp(self.g_min * torch.sigmoid(self.w_decay(x)))

        S = torch.zeros(B, self.d_v, self.d_k, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            S_pred = S * alpha[:, t].unsqueeze(1)
            k_t = k[:, t].unsqueeze(-1)
            v_t = v[:, t].unsqueeze(-1)
            residual = v_t - torch.matmul(S_pred, k_t)
            S = S_pred + beta[:, t] * torch.matmul(residual, k_t.transpose(-1, -2))
            y_t = torch.matmul(S, q[:, t].unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1) * F.silu(self.w_gate(x))
        return self.wo(y), S

class Mamba3MIMOCell(nn.Module):
    """2026: The Mamba-3 core — trapezoidal discretization, RoPE rotation in the state and MIMO rank R."""
    def __init__(self, d_model: int = 256, state_dim: int = 64, mimo_rank: int = 4):
        super().__init__()
        self.N, self.R = state_dim, mimo_rank
        self.w_x = nn.Linear(d_model, d_model * mimo_rank, bias=False)
        self.w_bc = nn.Linear(d_model, 2 * state_dim * mimo_rank)
        self.w_dt_lam = nn.Linear(d_model, 2)
        self.w_theta = nn.Linear(d_model, state_dim // 2)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _rotate(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[..., ::2], v[..., 1::2]
        return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        H = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        prev_u_proj = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        outs = []

        for t in range(T):
            ut = u[:, t]
            dt_raw, lam_raw = self.w_dt_lam(ut).chunk(2, dim=-1)
            dt = F.softplus(dt_raw).unsqueeze(-1)
            lam = torch.sigmoid(lam_raw).unsqueeze(-1)
            alpha = torch.exp(-dt)

            theta = self.w_theta(ut)
            cos, sin = torch.cos(theta).unsqueeze(1), torch.sin(theta).unsqueeze(1)

            x_r = self.w_x(ut).view(B, D, self.R)
            b_r, c_r = self.w_bc(ut).chunk(2, dim=-1)
            b_r = b_r.view(B, self.R, self.N)
            c_r = c_r.view(B, self.N, self.R)

            cur_u_proj = dt * torch.matmul(x_r, b_r)
            H_rot = self._rotate(H, cos, sin)
            H = alpha * H_rot + (1.0 - lam) * alpha * prev_u_proj + lam * cur_u_proj
            prev_u_proj = cur_u_proj

            yt = torch.matmul(H, c_r).mean(dim=-1)
            outs.append(yt)
        return self.wo(torch.stack(outs, dim=1))
```

### **Listing B.8. 深さトポロジー：mHC ハイパー接続（2025–2026）、Attention Residuals（2026）、および Test-Time Training（2024–2025）**

```python
def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """1967 / 2025: Projection of a matrix onto the Birkhoff polytope of doubly stochastic matrices (mHC)."""
    P = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + eps)
        P = P / (P.sum(dim=-2, keepdim=True) + eps)
    return P

class ManifoldHyperConnectionBlock(nn.Module):
    """2025–2026: The Manifold-Constrained Hyper-Connections layer (DeepSeek mHC, arXiv:2512.24880)."""
    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.h_res_logits = nn.Parameter(torch.eye(n_streams) * 2.0)
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))
        self.norm = RMSNorm(d_model)
        self.sublayer = SwiGLUFFN(d_model, 2 * d_model)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        H_res = sinkhorn_knopp_birkhoff(self.h_res_logits)
        h_pre = F.softmax(self.h_pre_logits, dim=0)
        h_post = F.softplus(self.h_post_logits)

        layer_in = torch.einsum("n,btnd->btd", h_pre, streams)
        layer_out = self.sublayer(self.norm(layer_in))
        mixed = torch.einsum("mn,btnd->btmd", H_res, streams)
        return mixed + torch.einsum("m,btd->btmd", h_post, layer_out)

class AttentionResidualAggregator(nn.Module):
    """2026: Attention Residuals (AttnRes, Kimi K3, arXiv:2603.15031) — attention along the depth axis."""
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Parameter(torch.randn(d_model) * 0.02)
        self.k_norm = RMSNorm(d_model)

    def forward(self, block_history: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(block_history, dim=2)
        keys = self.k_norm(stacked)
        scores = torch.einsum("d,btmd->btm", self.q_proj, keys) * (stacked.size(-1) ** -0.5)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("btm,btmd->btd", weights, stacked)

class LargeChunkTTTLayer(nn.Module):
    """2024–2025: Chunkwise fast-weight training at inference (TTT / Titans / LaCT)."""
    def __init__(self, d_model: int = 256, inner_lr: float = 0.1):
        super().__init__()
        self.inner_lr = inner_lr
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w_fast_init = nn.Parameter(torch.eye(d_model) * 0.1)

    def forward(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        B, T, D = x.shape
        W_fast = self.w_fast_init.unsqueeze(0).expand(B, D, D).clone()
        outs = []
        for s in range(0, T, chunk_size):
            xc = x[:, s:s + chunk_size]
            qc, kc, vc = self.wq(xc), F.normalize(self.wk(xc), dim=-1), self.wv(xc)
            outs.append(torch.matmul(qc, W_fast.transpose(-1, -2)))
            err = torch.matmul(kc, W_fast.transpose(-1, -2)) - vc
            grad_w = torch.matmul(err.transpose(-1, -2), kc) / xc.size(1)
            W_fast = W_fast - self.inner_lr * grad_w
        return torch.cat(outs, dim=1)
```

### **Listing B.9. 再帰深度（ループ型）ネットワーク：ACT 付き Looped Transformer（2025）および PLT パイプライン（2025–2026）**

```python
class LoopedTransformerACT(nn.Module):
    """2025–2026: A model with recurrent depth, input injection and an ACT gate (Huginn / Ouro)."""
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 4,
                 core_layers: int = 2, max_loops: int = 4):
        super().__init__()
        self.max_loops = max_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inject_proj = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(core_layers)
        ])
        self.exit_gate = nn.Linear(d_model, 1)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, n_loops: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        R = n_loops or self.max_loops
        e = self.emb(idx)
        s = e
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)

        remaining_prob = torch.ones(B, T, 1, device=idx.device)
        weighted_state = torch.zeros_like(e)
        halt_probs = []

        for r in range(R):
            h = self.inject_proj(torch.cat([s, e], dim=-1))
            for layer in self.core:
                h = layer(h, src_mask=causal_mask, is_causal=True)
            s = h
            p_r = torch.sigmoid(self.exit_gate(s)) if r < R - 1 else torch.ones_like(remaining_prob)
            step_weight = remaining_prob * p_r
            weighted_state = weighted_state + step_weight * s
            remaining_prob = remaining_prob * (1.0 - p_r)
            halt_probs.append(step_weight)

        return self.head(self.norm(weighted_state)), torch.cat(halt_probs, dim=-1)

class ParallelLoopCoreSimulator(nn.Module):
    """2025–2026: The Cross-Loop Parallelism pipeline (PLT, Wu et al.): 1 pass per token for R loops."""
    def __init__(self, d_model: int = 256, n_loops: int = 3):
        super().__init__()
        self.R = n_loops
        self.shared_block = nn.Sequential(RMSNorm(d_model), SwiGLUFFN(d_model, 2 * d_model))

    def decode_pipeline(self, token_embs: torch.Tensor) -> torch.Tensor:
        B, T, _ = token_embs.shape
        states = [[None for _ in range(self.R + 1)] for _ in range(T)]
        for t in range(T):
            states[t][0] = token_embs[:, t]

        for s in range(T + self.R - 1):
            active_coords = [
                (s - r, r) for r in range(self.R) if 0 <= (s - r) < T and states[s - r][r] is not None
            ]
            if active_coords:
                batch_in = torch.stack([states[tok][lp] for tok, lp in active_coords], dim=1)
                batch_out = batch_in + self.shared_block(batch_in)
                for idx, (tok, lp) in enumerate(active_coords):
                    states[tok][lp + 1] = batch_out[:, idx]

        return torch.stack([states[t][self.R] for t in range(T)], dim=1)
```

### **Listing B.10. REPA 付き連続 Rectified Flow（2022–2026）および離散マスク拡散 LLaDA（2025）**

```python
def rectified_flow_repa_loss(dit_step_fn, proj_mlp: nn.Module, x_0: torch.Tensor,
                             dino_clean_feats: torch.Tensor, repa_weight: float = 0.5) -> torch.Tensor:
    """2022–2026: Joint Flow Matching + REPA loss (alignment of a hidden layer with DINOv2/v3)."""
    B = x_0.size(0)
    t = torch.sigmoid(torch.randn(B, device=x_0.device))
    t_view = t.view(B, *([1] * (x_0.ndim - 1)))

    noise = torch.randn_like(x_0)
    x_t = (1.0 - t_view) * x_0 + t_view * noise
    v_pred, mid_hidden = dit_step_fn(x_t, t)

    fm_loss = F.mse_loss(v_pred, noise - x_0)
    aligned = F.normalize(proj_mlp(mid_hidden), dim=-1)
    target = F.normalize(dino_clean_feats.detach(), dim=-1)
    repa_loss = -(aligned * target).sum(dim=-1).mean()
    return fm_loss + repa_weight * repa_loss

def llada_masked_diffusion_loss(bidir_transformer: nn.Module, clean_ids: torch.Tensor,
                                mask_token_id: int, eps: float = 1e-3) -> torch.Tensor:
    """2024–2026: Strict 1/t-weighted ELBO loss of discrete masked diffusion (MDLM / LLaDA)."""
    B, L = clean_ids.shape
    t = eps + (1.0 - eps) * torch.rand(B, 1, device=clean_ids.device)
    mask = torch.rand(B, L, device=clean_ids.device) < t
    noisy_ids = torch.where(mask, mask_token_id, clean_ids)

    logits = bidir_transformer(noisy_ids)
    tok_nll = F.cross_entropy(logits.transpose(1, 2), clean_ids, reduction="none")
    weighted_nll = (tok_nll * mask.float()) / t
    return weighted_nll.sum(dim=-1).mean() / L
```

### **Listing B.11. 推論学習とクリティック不要アライメント：DPO（2023）および GRPO（2024–2026）**

```python
def dpo_preference_loss(policy_w_logp: torch.Tensor, policy_l_logp: torch.Tensor,
                        ref_w_logp: torch.Tensor, ref_l_logp: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """2023: Direct Preference Optimization, DPO (Rafailov et al.)."""
    logits = (policy_w_logp - ref_w_logp) - (policy_l_logp - ref_l_logp)
    return -F.logsigmoid(beta * logits).mean()

def grpo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                     rewards: torch.Tensor, resp_mask: torch.Tensor,
                     clip_eps: float = 0.2, kl_beta: float = 0.04) -> torch.Tensor:
    """2024–2026: Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1 / Qwen3 / GLM-5)."""
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, keepdim=True) + 1e-6
    advantages = ((rewards - mean_r) / std_r).unsqueeze(-1)

    ratio = torch.exp(logp_new - logp_old.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

    log_ratio_ref = logp_ref.detach() - logp_new
    kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_tok_obj = torch.minimum(surr1, surr2) - kl_beta * kl_per_tok
    return -(per_tok_obj * resp_mask).sum() / (resp_mask.sum() + 1e-6)
```

### **Listing B.12. 完全音声スタック：CTC（2006）、RVQ・FSQ（2021–2025）、TDT（2023）、および Moshi / PersonaPlex の全二重ステップ（2024–2026）**

```python
def ctc_forward_log_likelihood(log_probs: torch.Tensor, targets: list[int], blank: int = 0) -> torch.Tensor:
    """2006: The exact dynamic-programming forward algorithm of CTC in log space (Graves et al.)."""
    ext = [blank]
    for y in targets:
        ext.extend([y, blank])
    L_ext, T_steps = len(ext), log_probs.size(0)
    alpha = log_probs.new_full((T_steps, L_ext), -float("inf"))
    alpha[0, 0] = log_probs[0, ext[0]]
    if L_ext > 1:
        alpha[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T_steps):
        for s in range(L_ext):
            prev = [alpha[t - 1, s]]
            if s >= 1:
                prev.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                prev.append(alpha[t - 1, s - 2])
            alpha[t, s] = torch.logsumexp(torch.stack(prev), dim=0) + log_probs[t, ext[s]]

    end_terms = [alpha[-1, -1]] + ([alpha[-1, -2]] if L_ext > 1 else [])
    return torch.logsumexp(torch.stack(end_terms), dim=0)

class ResidualVQTokenizer(nn.Module):
    """2021–2026: Residual vector quantization of audio, RVQ (SoundStream / EnCodec / Mimi / Qwen3-TTS)."""
    def __init__(self, d_latent: int = 128, n_codebooks: int = 8, codebook_size: int = 2048):
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, d_latent) for _ in range(n_codebooks)])

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, z_q_total, codes_all, commit_loss = z, torch.zeros_like(z), [], z.new_zeros(())
        for cb in self.codebooks:
            dist = residual.pow(2).sum(-1, keepdim=True) - 2 * (residual @ cb.weight.t()) + cb.weight.pow(2).sum(-1)
            idx = dist.argmin(dim=-1)
            q = cb(idx)
            commit_loss = commit_loss + F.mse_loss(residual, q.detach()) + 0.25 * F.mse_loss(residual.detach(), q)
            z_q_total = z_q_total + (residual + (q - residual).detach())
            residual = residual - q.detach()
            codes_all.append(idx)
        return z_q_total, torch.stack(codes_all, dim=-1), commit_loss

class FiniteScalarQuantizer(nn.Module):
    """2023–2025: Codebook-free scalar quantization FSQ with a straight-through gradient (CosyVoice 3)."""
    def __init__(self, d_in: int = 256, levels: list[int] = [8, 5, 5, 5]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.proj_down = nn.Linear(d_in, len(levels))
        self.proj_up = nn.Linear(len(levels), d_in)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half_w = (self.levels - 1.0) * 0.5
        z = torch.tanh(self.proj_down(h)) * half_w
        z_q = z + (torch.round(z) - z).detach()
        bases = torch.cumprod(torch.cat([torch.ones(1, device=h.device), self.levels[:-1]]), dim=0)
        indices = ((torch.round(z) + half_w) * bases).long().sum(dim=-1)
        return self.proj_up(z_q), indices

@torch.no_grad()
def tdt_frame_skipping_greedy_decode(enc_frames: torch.Tensor, pred_step_fn, joiner_fn,
                                     blank_id: int = 0, durations: tuple = (0, 1, 2, 3, 4)) -> list[int]:
    """2023–2026: Token-and-Duration Transducer decoding with frame skipping (Parakeet-TDT)."""
    T_frames = enc_frames.size(0)
    t, pred_state, transcript, last_tok = 0, None, [], blank_id
    while t < T_frames:
        pred_vec, cand_state = pred_step_fn(last_tok, pred_state)
        tok_logits, dur_logits = joiner_fn(enc_frames[t], pred_vec)
        tok = int(tok_logits.argmax().item())
        skip = durations[int(dur_logits.argmax().item())]
        if tok != blank_id:
            transcript.append(tok)
            last_tok, pred_state = tok, cand_state
            t += max(1, skip) if skip > 0 else 1
        else:
            t += max(1, skip)
    return transcript

class FullDuplexRQStep(nn.Module):
    """2024–2026: A single 80-ms step (12.5 Hz) of the full-duplex Moshi / PersonaPlex model."""
    def __init__(self, d_temporal: int = 512, d_depth: int = 256, n_cb: int = 8,
                 text_vocab: int = 4096, audio_vocab: int = 2048):
        super().__init__()
        self.n_cb = n_cb
        self.user_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.agent_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.text_emb = nn.Embedding(text_vocab, d_temporal)

        self.temporal_cell = nn.GRUCell(d_temporal, d_temporal)
        self.inner_monologue_head = nn.Linear(d_temporal, text_vocab)
        self.to_depth = nn.Linear(d_temporal, d_depth)
        self.depth_cell = nn.GRUCell(d_depth, d_depth)
        self.cb_emb_depth = nn.ModuleList([nn.Embedding(audio_vocab, d_depth) for _ in range(n_cb)])
        self.cb_heads = nn.ModuleList([nn.Linear(d_depth, audio_vocab) for _ in range(n_cb)])

    def step_80ms(self, user_codes_t: torch.Tensor, prev_agent_codes: torch.Tensor,
                  prev_text_tok: torch.Tensor, h_temporal: torch.Tensor):
        u_sum = sum(emb(user_codes_t[:, q]) for q, emb in enumerate(self.user_embs))
        a_sum = sum(emb(prev_agent_codes[:, q]) for q, emb in enumerate(self.agent_embs))
        h_temporal = self.temporal_cell(u_sum + a_sum + self.text_emb(prev_text_tok), h_temporal)
        agent_text_tok = self.inner_monologue_head(h_temporal).argmax(dim=-1)

        h_d = self.to_depth(h_temporal)
        d_in = self.cb_emb_depth[0](agent_text_tok % self.cb_heads[0].out_features)
        agent_codes_out = []
        for q in range(self.n_cb):
            h_d = self.depth_cell(d_in, h_d)
            code_q = self.cb_heads[q](h_d).argmax(dim=-1)
            agent_codes_out.append(code_q)
            d_in = self.cb_emb_depth[q](code_q)

        return agent_text_tok, torch.stack(agent_codes_out, dim=-1), h_temporal
```

## **Appendix C. 本モノグラフのうち `basalt` がすでに対応している機能**

本付録は、本モノグラフが節目として扱うモデル種別および機構（主として 2012–2027 年、および `basalt` が依拠する基礎機構）を、2026年11月27日時点の `basalt` `main` へ対応づける。登録済みの `model_type`、受理されるフラグ、またはルーティングされたエンドポイントが実重みで当該機構へ到達する場合のみ「*対応済み*」とする。単独コア、拒否または実験専用フラグ、およびシード骨格上へベストエフォートで重みを読み込むモジュールは「*一部対応*」とする。`basalt` の README がコードや CHANGELOG と食い違う場合はコードと CHANGELOG を優先する。

`https://github.com/goodmai/mlx-swift-lm/...` へのリンクは、大半のアーキテクチャ定義を保持する固定フォークリビジョン `8e76c2f`（`Package.swift`）を指す。

本モノグラフ課題集におけるこれら各行のチェックリストは issue [#816](https://github.com/goodmai/basalt/issues/816) で追跡されている。

### 基礎（Basis）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| ハードウェア機としての Perceptron Mark I | 1958; B.1 | 対象外 | 物理デバイス。線形ユニット自体は `MLXNN.Linear`。 |
| リバースモード自動微分および誤差逆伝播 | 1970–1986; B.1 | 対応済み | アダプタトレーナー内の MLX `valueAndGrad`：[`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)、[`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)、[`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| 畳み込みネットワーク（LeNet、AlexNet、VGG、Inception） | 1989–2014 | 一部対応 | 畳み込みはエンコーダ・デコーダ内部にのみ出現：[`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift) の SAM ネックおよび [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift)。画像分類エンドポイントはなし。 |
| 残差接続と Pre-LN 分岐（ResNet、Pre-LN ResNet、GPT-2） | 2015–2019 | 対応済み | フォークの全デコーダブロック、例：[`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) および [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM および GRU | 1997, 2014; B.3 | 一部対応 | `xlstm` の任意ブロックとしての指数ゲート付き LSTM セル sLSTM のみ（[`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）。合成実装であり公開チェックポイントレイアウトを持たず CPU 参照に対する微小フィクスチャでのみ検証。古典 LSTM・GRU はなし。 |
| 加法的（Bahdanau）アテンション付き Seq2Seq | 2014 | 一部対応 | エンコーダ→デコーダ構造は音声エンコーダ → LLM（Nemotron 3.5 Transcribe、[`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)）および DiT スキャフォールド内のテキストクロスアテンションとしてのみ存在。加法的スコア計算はなし。 |
| マルチヘッドアテンション付き Transformer およびデコーダ専用因果 LM（GPT-1…3） | 2017–2020 | 対応済み | 全フォークモデルで MLX 融合 SDPA を使用。`basalt` の融合パスは [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift)。OpenAI および Anthropic API 経由で `basalt serve` により提供（[commands](../commands.md)）。 |
| 双方向エンコーダ BERT およびマスク LM | 2018 | 一部対応 | BERT ファミリーエンコーダが `/v1/embeddings` および `/v1/rerank` を提供（[`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift)、[#178](https://github.com/goodmai/basalt/issues/178)）。MLM ヘッドおよび MLM 学習はなし。 |
| ModernBERT | 2024 | 未対応 | MLXEmbedders には Bert、NomicBert、Qwen3、Gemma3、LFM2Bidirectional が含まれ、ModernBERT は含まれない。 |
| スケーリング則、Chinchilla、μP | 2020–2022 | 対象外 | 事前学習の計算資源配分を規定するものであり、`basalt` は事前学習を行わない。 |

### アテンションおよび位置符号化（Attention/LLM）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| MQA および GQA | 2019, 2023 | 対応済み | 全フォークアテンションで KV ヘッド共有。Qwen3.8-27B は 4 KV ヘッド、Gemma 4 12B 大域層は `num_global_key_value_heads = 1` を使用。KV サイズ算定は [models](../models.md) を参照。 |
| FlashAttention：オンラインソフトマックス付きタイル化アテンション | 2022; B.5 | 対応済み | 融合 Metal SDPA（`MLXFast.scaledDotProductAttention`）。非融合プリフィルチャンクは [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift) で上限管理（[#762](https://github.com/goodmai/basalt/issues/762)）。 |
| FlashAttention-2/3/4 カーネル | 2023–2026; B.5 | 対象外 | Ampere・Hopper・Blackwell 向け CUDA カーネル（ワープ特化、TMA、FMA エミュレート exp）。Apple GPU では MLX Metal SDPA がこの役割を担う。 |
| RoPE | 2021 | 対応済み | サービング対象の全 LLM ファミリー、例：[`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| YaRN 文脈拡張 | 2023 | 対応済み | Qwen 3.5/3.6/3.8 向け `--rope-yarn`（[`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift)、[#729](https://github.com/goodmai/basalt/issues/729)） |
| ALiBi | 2021 | 未対応 | 実装の形跡なし。 |
| 相対位置バイアス（T5） | 2019 | 一部対応 | Inkling 2 が [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift) に学習可能相対バイアス（`d_rel` 16、`rel_extent` 1024）を追加。T5 型バケットバイアスはなし。 |
| スライディング窓付き局所/大域交互配置（ModernBERT 1:2、Gemma 4 5:1） | 2024–2026 | 対応済み | Gemma 4 は 5:1 で 1024 トークン窓を使用。バッチデコードは [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift) を経由（[#255](https://github.com/goodmai/basalt/issues/255)）。 |
| p-RoPE 部分回転 | 2026; B.5 | 対応済み | Gemma 4 大域層での `partial_rotary_factor` 0.25（[`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)）。p-RoPE 上での YaRN は拒否される（[#729](https://github.com/goodmai/basalt/issues/729)）。 |
| キーのバリュー再利用、K = V（Gemma 4） | 2026 | 対応済み | フォークが `attention_k_eq_v` を読み取る。`--experimental-kv-shared-row` はヘッドあたり 640 値の 1 行を保持し大域 KV を 0.625 倍化（[`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift)、[#645](https://github.com/goodmai/basalt/issues/645)）。 |
| NoPE 層（Kimi K3 大域層） | 2026 | 対応済み | Flint の `no_rope_layer_indices`（[`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)）。Ripple-65B が部分 RoPE と NoPE を併用（[#520](https://github.com/goodmai/basalt/issues/520)）。 |
| ゲート付きアテンション出力（Qwen 3.8 Gated Attention） | 2026 | 対応済み | 設定 `attn_output_gate` で制御される [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) 内の `sigmoidMultiply(merged, gate)`。 |
| MLA、マルチヘッド潜在アテンション | 2024; B.5 | 対応済み | deepseek_v2/v3（[`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)）はヘッド別に展開済みキャッシュを保持（[models](../models.md)）。bailing_hybrid は吸収済み潜在キャッシュを保持（[`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift)、[#672](https://github.com/goodmai/basalt/issues/672)）。 |
| Gated MLA（Kimi K3、Tencent Hy4） | 2026 | 一部対応 | 出力・バリューゲートおよび NoPE 付き `GatedMLAAttention`（[`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）は微小フィクスチャで CPU 参照と一致するが使用するモデル種別なし。bailing_hybrid の MLA も NoPE と出力ゲートを受け付けるが実重み実行未了（[#672](https://github.com/goodmai/basalt/issues/672)）。Kimi K3・Tencent Hy4 チェックポイント未実行。 |
| Native Sparse Attention（NSA） | 2025 | 一部対応 | `--nsa-window` 付き `--attention-backend nsa`（[`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift)、[`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）が3分岐（平均プーリング圧縮、[`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift) 経由の top-k ブロック、スライディング窓）の実験的近似を学習済みゲートではなく固定ゲートで混合実行。実モデルの速度・パープレキシティ計測表はまだなし。 |
| ライトニングインデクサ付き DeepSeek Sparse Attention（DSA） | 2025; B.5 | 一部対応 | ライトニングインデクサと top-k スパースアテンションは微小フィクスチャで CPU 参照と一致する Metal カーネルを持つ（[`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift)、[`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）。bailing_hybrid も `dsa_*` 設定キー経由でインデクサを受理。40B 以下で学習済みインデクサ重みを持つオープンチェックポイントがなく、`--attention-backend dsa` は非公開。 |
| CSA + HCA 圧縮アテンション（DeepSeek V4） | 2026 | 未対応 | 実装の形跡なし。 |
| エンコーダレスマルチモーダル射影（Gemma 4 12B Unified） | 2026 | 一部対応 | `gemma4_unified` は登録済みで画像パッチは直接デコーダへ渡る（[`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift) の `Gemma4UnifiedVisionEmbedder`）。音声は生 40 ms チャンクではなく転写経由で送られる（[`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)）。 |
| 層別埋め込み（PLE、Gemma 4 E2B/E4B） | 2026 | 対応済み | [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) および [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift) の層別入力。gemma-4-e2b および e4b は [models](../models.md) に掲載。 |

### 専門家混合およびルーティング（MoE）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| top-k ルーティング付きスパースゲート MoE（Jacobs MoE、Shazeer、Switch top-1、Mixtral top-2） | 1991, 2017, 2021, 2023 | 対応済み | qwen3_moe、`mixtral`、および Gemma 4 26B-A4B における SwitchGLU ルーティング（ゴールデン検証済み、[`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)）。融合ルータは [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift)。Mixtral は `basalt` 検証表に含まれないためサーブ機能は既定オフ（[`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)）。 |
| 細粒度ルーティングエキスパート＋共有エキスパート（DeepSeekMoE） | 2024 | 対応済み | deepseek_v3。Flint は 512 ルーティングエキスパート・top-10＋共有1（[#518](https://github.com/goodmai/basalt/issues/518)）。Gemma 4 は共有 MLP を搭載。 |
| 負荷均衡化：補助損失および損失不要バイアス（DeepSeek-V3） | 2017, 2024; B.6 | 一部対応 | 推論時に学習済み `e_score_correction_bias` を適用（[`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)）。`basalt` はルータ学習を行わない。 |
| LatentMoE（Nemotron 3/3.5；Kimi K3 の正規化版） | 2026; B.6 | 対応済み | `fc1/fc2_latent_proj` を持つ `NemotronLatentMoEMixer`（[`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift)、[#521](https://github.com/goodmai/basalt/issues/521)）。アップ射影前 RMSNorm 版の形跡はなし。 |
| 超スパース MoE 推論（活性重み 3–6%） | 2025–2026 | 対応済み | SSD エキスパートストリーミング `--expert-streaming`（[`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift)、[#225](https://github.com/goodmai/basalt/issues/225)、[#477](https://github.com/goodmai/basalt/issues/477)、[#478](https://github.com/goodmai/basalt/issues/478)）。KV 余白不足時に自動ストリーミング（[#793](https://github.com/goodmai/basalt/issues/793)）。 |
| デバイス横断エキスパート並列（GShard） | 2020 | 一部対応 | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift)（[#568](https://github.com/goodmai/basalt/issues/568)）は `Distributed/` 外部から参照されていない。 |

### 状態空間モデル、線形アテンション、およびデルタ則（Loops/SSM）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| 線形アテンション（Katharopoulos） | 2020 | 一部対応 | ゲート付きデルタ後継（Gated DeltaNet、KDA）を通じてのみ存在。カーネル特徴写像型線形アテンションはなし。 |
| S4 および HiPPO | 2020–2021 | 未対応 | 実装の形跡なし。 |
| 選択的 SSM、Mamba | 2023 | 対応済み | `jamba` モデル種別が `dt_proj` と `A_log` を持つ Mamba ミキサを搭載（[`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)）。`basalt` 検証表には未収載。 |
| Mamba-2 および SSD 双対性 | 2024 | 対応済み | nemotron_h（ゴールデンフィクスチャ）、falcon_h1、mamba2（[`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift)、[`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)） |
| デルタ則から Gated DeltaNet へ（Fast Weight Programmers、DeltaNet、GDN） | 1991, 2021, 2024; B.7 | 対応済み | qwen3_5/3.6/3.8 ハイブリッド内のゲート付き形式のみ（Qwen3.8-27B はゴールデン検証済み）。Metal 高速パスは [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift)。 |
| Kimi Delta Attention（KDA） | 2025; B.7 | 対応済み | チャネル別 KDA Metal カーネルを備えた bailing_hybrid（Ling-3.0）（[`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift)、[#672](https://github.com/goodmai/basalt/issues/672)）。`kimi_linear` モデル種別自体は未登録。実重み `rapid-mlx/Ling-3.0-tiny-MLX-4bit` で散文 1.09 bits/byte・コード 0.15 を達成（[#672](https://github.com/goodmai/basalt/issues/672)、[#871](https://github.com/goodmai/basalt/pull/871)）；残りの P3 項目（passkey、TTFT、リリーススループット）は未完。 |
| 第2世代 SSM・デルタコア：Mamba-3（MIMO、複素遷移）および Gated DeltaNet-2 | 2026; B.7 | 一部対応 | `mamba3`（[`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift)、[#867](https://github.com/goodmai/basalt/pull/867)）は安全な `.bin` → safetensors 変換後に実重み `state-spaces/mamba3-mimo-187m` を全テンソル検証付きで読み込み、float32 でステップデコードがチャンクパスと一致（[#871](https://github.com/goodmai/basalt/pull/871)）。Llama-3.1 トークナイザで散文 1.42・コード 1.17 bits/byte（[#847](https://github.com/goodmai/basalt/issues/847)）；利用には手動 `.bin` 変換と `model_type` 注入が依然必要。`gdn2`（[`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift)、[#867](https://github.com/goodmai/basalt/pull/867)）は微小フィクスチャのみ動作しチェックポイントなし。 |
| その他の再帰 LM：RWKV-4…7、RetNet、xLSTM/mLSTM | 2023–2025; B.3 | 一部対応 | `rwkv7`（[`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift)、[#840](https://github.com/goodmai/basalt/pull/840)）は実重みで動作し `fla-hub/rwkv7-2.9B-world` が RWKV World トークナイザで散文 1.02 bits/byte（[#871](https://github.com/goodmai/basalt/pull/871)）。`xlstm`（[`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）は実重みで動作し `NX-AI/xLSTM-7b` が `force_bos_token_insert` 準拠後に散文約 1.01 bits/byte（[#871](https://github.com/goodmai/basalt/pull/871)）。sLSTM ブロックは合成でチェックポイントなし。RetNet は非対応。 |
| 線形・フルアテンションの 3:1 ハイブリッド（Qwen 3.5/3.8） | 2026 | 対応済み | Qwen3.8-27B は 48 GDN 層と 16 ゲートアテンション層を持ちゴールデン検証済み。再帰状態スナップショットによりプロンプトキャッシュ再利用が可能（[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)、[#79](https://github.com/goodmai/basalt/issues/79)）。 |
| Mamba-2・GQA・MoE ハイブリッド（Jamba、Nemotron 3/3.5） | 2024–2026 | 対応済み | nemotron_h および Nemotron-3.5-Lightning（[#521](https://github.com/goodmai/basalt/issues/521)） |
| テスト時学習層：TTT、Titans、LaCT | 2024–2025; B.8 | 一部対応 | `ttt`（Linear/MLP）、`titans`（MAC/MAG/MAL）、および `lact`（[`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift)、[`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift)、[`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift)、[#867](https://github.com/goodmai/basalt/pull/867)）が推論時に層内ファストウェイトを更新。微小フィクスチャでスカラー CPU 参照と一致するが上流チェックポイントレイアウトは未マッピング・未実行。 |

### 深さトポロジー（Loops）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| Hyper-Connections（HC）、Birkhoff 多面体上の mHC、iHC | 2024–2026; B.8 | 一部対応 | Birkhoff 多面体への Metal Sinkhorn–Knopp 射影（[`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift)）付き `mhc`・`ihc`・`hyper_connection`（[`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift)、[#864](https://github.com/goodmai/basalt/pull/864)）。微小フィクスチャのみ検証済み；40B 以下で mHC/iHC を用いるオープンチェックポイントなし。 |
| Attention Residuals（AttnRes）、深さ方向アテンション | 2026; B.8 | 対応済み | Inkling 2 が 6層残差ブロックにわたるアテンションを実行（[`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift) の `depthAttention`）、mlx-lm とのパリティ検証済み（[#755](https://github.com/goodmai/basalt/issues/755)）。 |
| ループ型共有重み深度（Universal Transformer からループ型 LM へ） | 2018–2026; B.9 | 対応済み | Inkling 2 ループドライバが 6–17 層を 3 回実行し計 48 層訪問（[`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift)、[#650](https://github.com/goodmai/basalt/issues/650)）。 |
| Huginn-0125、Ouro、および Parallel Loop Transformer（cross-loop parallelism） | 2025; B.9 | 対応済み | Huginn-0125（`huginn_raven`、[`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift)、[#838](https://github.com/goodmai/basalt/pull/838)）、Ouro（`ouro`、[`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift)、[#832](https://github.com/goodmai/basalt/pull/832)）、LoopCoder-V2（`iquestpltcoder`、[`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift)、[#869](https://github.com/goodmai/basalt/pull/869)）が実重みで動作；LoopCoder-V2 はコード上で 1ループ 15.5 に対し 2ループでパープレキシティ 1.93。PLT の第0ループ共有 KV とゲート付きスライディング窓を実装。Cross-loop parallelism によりデコードステップの全ループを1回のバッチパスとして実行（[#875](https://github.com/goodmai/basalt/pull/875)）：LoopCoder-V2 は同一パープレキシティで逐次 26.0 に対し 2ループ 46.7 tok/s でデコード。 |
| 適応停止（ACT）および早期脱出ゲート（Ouro） | 2016, 2025; B.9 | 対応済み | `--experimental-loop-exit <threshold>`（[`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift)、[#820](https://github.com/goodmai/basalt/issues/820)）：Ouro は学習済み脱出ゲートを使用、Inkling 2 と Huginn はパス間の残差相対変化による学習不要脱出を使用。Huginn-0125 では閾値 0.1 でパープレキシティ +1.9% に対しデコード 2.3 倍高速化（[#849](https://github.com/goodmai/basalt/pull/849)）。 |
| Hourglass 可変幅トランスフォーマー、Matryoshka スイート、全ループ深度安全性 SafeBridge | 2027 | 未対応 | 実装の形跡なし。拒否方向ツール（`steer_search`、[research tools](../research-tools.md)）は存在するがループ深度別には動作しない。 |

### 正規化および活性化（Basis）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| ReLU（二乗 ReLU を含む） | 2010–2012 | 対応済み | [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift) 内の `relu2` MLP |
| GELU/GeGLU、Swish/SiLU、および SwiGLU | 2016, 2017, 2020; B.2 | 対応済み | Gemma MLP は GeGLU、Qwen MLP は SwiGLU を使用（[`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)、[`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)）。 |
| LayerNorm および RMSNorm | 2016, 2019; B.2 | 対応済み | ビジョンタワーと BERT エンコーダに LayerNorm、サービング対象全デコーダファミリーに RMSNorm。 |

### オプティマイザおよび学習（Optimisation）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| Adam および AdamW | 2014, 2017 | 対応済み | Adam が蒸留・コーパス・オンポリシー LoRA トレーナーを駆動（[`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)）。AdamW が LeJEPA および決定バンクトレーナーを駆動（[`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)）。 |
| その他のオプティマイザ：AdaGrad、RMSProp、Adafactor、Shampoo/SOAP、8ビットオプティマイザ | 2011–2024; B.4 | 一部対応 | `--optimizer soap`（[`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift)、[#853](https://github.com/goodmai/basalt/pull/853)）が LoRA アダプタを学習し Gemma 4 12B 上で実行確認済み（20ステップでホールドアウト NLL 5.954 → 3.010）。AdaGrad・RMSProp・Adafactor は [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift) に含まれるが `basalt` は構築しない。単独 Shampoo や 8ビット状態の形跡なし。 |
| Muon および MuonClip（Newton–Schulz、QK-Clip） | 2024–2025; B.4 | 対応済み | `--optimizer muon` がアダプタトレーナーで Newton–Schulz 付き Matched-RMS Muon を実行（[`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift)、[#840](https://github.com/goodmai/basalt/pull/840)、[#853](https://github.com/goodmai/basalt/pull/853)；Gemma 4 12B で 20ステップのホールドアウト NLL 5.954 → 3.530）。`--optimizer muonclip` は QK-norm（非 QK-norm モデルでは密 `q_proj`/`k_proj`）を凍結解除してステップ別 QK-Clip を適用し（[`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift)、[`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift)、[#998](https://github.com/goodmai/basalt/issues/998)）、ステップ別クリップ前 `maxLogit` 曲線を `adapter_provenance.json` へ記録。`mlx-community/gemma-4-e2b-it-4bit`（16ステップ、`lr=1e-3`）にて `--optimizer muonclip --qk-clip-tau 11.3` がホールドアウト NLL を 5.799 → 1.973 へ低下させ（凍結解除 QK-norm 付き、非クリップ 1.719・LoRA のみ Muon 2.326 対比）、毎ステップ τ へロジットをクリップ（クリップ前 `maxLogit`：ステップ 0 `20.25` → ステップ 3–15 `11.47–12.24`、非クリップ最大 `22.63`）。 |
| LoRA | 2021 | 対応済み | `--adapter name=dir`（[#179](https://github.com/goodmai/basalt/issues/179)）、`models distill`、MCP `train_experts`、および融合エクスポート付き PEFT インポート（[#675](https://github.com/goodmai/basalt/issues/675)） |
| QLoRA：量子化ベース上の LoRA | 2023 | 対応済み | 4ビット・mxfp4・nvfp4 ベース上でのアダプタ学習・サービング（[#746](https://github.com/goodmai/basalt/issues/746)、[#675](https://github.com/goodmai/basalt/issues/675)）。 |
| 知識蒸留および密モデルへの推論蒸留（R1） | 2015, 2025 | 対応済み | 系列水準 KD および `--on-policy` 逆 KL による API 教師からの `basalt models distill`（[commands](../commands.md)、[#393](https://github.com/goodmai/basalt/issues/393)、[#394](https://github.com/goodmai/basalt/issues/394)） |
| PPO 付き RLHF（InstructGPT） | 2017, 2022 | 未対応 | 実装の形跡なし。 |
| DPO | 2023; B.11 | 対応済み | `basalt models train --dpo-pairs` がオフライン DPO で LoRA を学習（[`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift)、[`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)、[#840](https://github.com/goodmai/basalt/pull/840)）。Gemma 4 12B では 4 ステップで選好マージンが 0 から 4.74 へ上昇。DPO 形式損失は MCP `train_experts` でも動作（[`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)）。 |
| GRPO | 2024; B.11 | 一部対応 | `basalt models train --grpo`（[`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift)、[#840](https://github.com/goodmai/basalt/pull/840)）がグループ相対・PPO クリップ更新を適用し微小フィクスチャで検証済み。Gemma 4 12B 実行では全算術ロールアウトを正解したため全グループのアドバンテージがゼロとなり更新は適用されなかった（[#822](https://github.com/goodmai/basalt/issues/822)）。 |
| 検証可能報酬強化学習（DeepSeek-R1-Zero） | 2025 | 一部対応 | `train_experts` は検証器が受理した回答のみを残して LoRA を学習しホールドアウト KL または PPL が悪化すればロールバックする（[`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift)、[research tools](../research-tools.md#self-training-train_experts)）。検証可能報酬上の方策勾配更新は `--grpo` 経由で存在するが実重みはまだ更新していない（GRPO 参照）。 |
| 思考の連鎖、思考モード、およびテスト時計算 | 2022, 2025 | 対応済み | `--reasoning-effort`、思考予算（[`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)）、および `--experimental-adaptive-thinking-budget`（[#41](https://github.com/goodmai/basalt/issues/41)） |
| データ・テンソル・パイプライン並列学習（ZeRO、Megatron、DDP） | 2019 | 一部対応 | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) および [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift)（[#564](https://github.com/goodmai/basalt/issues/564)）は `Distributed/` 外部から参照されていない。 |
| FP8 事前学習および DualPipe（DeepSeek-V3） | 2024 | 対象外 | Apple GPU は FP8 演算を持たず、DualPipe はマルチノード事前学習通信であるため。 |
| 補正済み BF16 FlashAttention 逆伝播（ICLR 2027 投稿） | 2027 | 未対応 | 実装の形跡なし。`basalt` は MLX SDPA 経由でアダプタを学習する。 |

### 量子化および圧縮

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| NF4 重み（QLoRA 由来） | 2023 | 対応済み | `models convert --quantize nf4:32`、実験的（[`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift)、[#357](https://github.com/goodmai/basalt/issues/357)） |
| 三値重み、BitNet b1.58 | 2024 | 対応済み | `bitnet_b1_58` 登録済み（[`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)）。三値 Bonsai 2 27B が 7.4 GB で動作（[`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift)、[models](../models.md)）。 |
| FP8 および MXFP8 | 2024 | 一部対応 | ModelOpt FP8 層はアフィン 8ビットとしてインポートされチャネル別 FP8 は拒否される（[`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift)、[#677](https://github.com/goodmai/basalt/issues/677)）。LoRA は mxfp8 ベース上で動作（[#675](https://github.com/goodmai/basalt/issues/675)）。FP8 演算はなし。 |
| MXFP4（Kimi K3 ネイティブ） | 2026 | 対応済み | `mxfp4` および `macaq:mxfp4` ターゲット（[`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)） |
| NVFP4（Nemotron 3 Nano） | 2025 | 対応済み | `models convert --to nvfp4` および無損失 ModelOpt インポート（[#677](https://github.com/goodmai/basalt/issues/677)） |
| 量子化認識・低精度学習 | 2024 | 一部対応 | STE 疑似量子化コア [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift)（[#616](https://github.com/goodmai/basalt/issues/616)）があるが CLI は QAT 変換を拒否（[CHANGELOG 0.13.0](../../CHANGELOG.md)）。Gemma 4 QAT など既存 QAT チェックポイントは動作。 |
| 2次重要度による剪定（OBD、OBS） | 1990, 1993 | 一部対応 | OBR 補償コア [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift)（[#552](https://github.com/goodmai/basalt/issues/552)）に `QuantizationTarget` ケースなし。 |

### KV キャッシュおよび長文脈

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| KV キャッシュ量子化および精密ゾーン（大域 KV 削減） | 2024–2026 | 対応済み | `--kv-zones` 付き `--kv-bits 4\|8\|auto\|k8v4`（[`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift)、[commands](../commands.md)）。`turbo*`、`polar4`、`kvarn` は実験的。 |
| ページド KV メモリ（vLLM PagedAttention） | 2023 | 一部対応 | プレフィックス木 KV 共有（[`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)）およびバッチ化 KV（`--batch-slots`、[`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)）。ブロックページド割当器はなし。 |
| デバイス横断 Ring Attention | 2023 | 未対応 | 実装の形跡なし。 |
| チャンク化 KV 圧縮の位相感度（ICLR 2027 投稿） | 2027 | 一部対応 | グループ単位ゾーン KV および多深度 passkey 実行が存在（`--kv-zones`）。圧縮チャンク境界に対するトークン位相解析はなし。 |

### 投機的・マルチトークン・拡散デコード

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| 投機的デコード：ドラフトおよび検証 | 2023–2026 | 対応済み | `--speculative-lookup` によるプロンプトルックアップ（[`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift)、[#239](https://github.com/goodmai/basalt/issues/239)、[#265](https://github.com/goodmai/basalt/issues/265)）および `--speculative-recycling` |
| マルチトークン予測ヘッド（Nemotron 3.5 再帰 MTP ドラフター含む） | 2024, 2026 | 対応済み | `--mtp`（[`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift)）が Qwen 3.5/3.8 MTP（[`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)）、Nemotron ドラフター（[`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)）、および Inkling 2 DSpark（[#728](https://github.com/goodmai/basalt/issues/728)）をカバー。フォークの Gemma 4 ドラフター（[`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift)）は未配線。 |
| マスク離散拡散 LM（D3PM、SEDD、MDLM、LLaDA、Dream、Mercury） | 2021–2025; B.10 | 対応済み | LLaDA-8B（`llada`、[`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift)）が `--experimental-dllm` 下で融合二重ブロックアテンションカーネル（[#840](https://github.com/goodmai/basalt/pull/840)）付き Fast-dLLM ランナー（[`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift)、[#832](https://github.com/goodmai/basalt/pull/832)、[#833](https://github.com/goodmai/basalt/pull/833)）経由で実重み動作。Dream と Mercury は非対応。フォークの `nemotron_labs_diffusion` は自己回帰パスのみで駆動。 |
| ループ型拡散 LM（LoopMDM、Looped UDLM）および離散拡散としてのスケール別 VAR（WACV 2027） | 2026–2027 | 未対応 | 実装の形跡なし。 |

### 視覚エンコーダおよびマルチモダリティ（Encoder）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| ViT | 2020 | 対応済み | 実モデルテスト（[`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift)）付き VLM タワー（[`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift)、[`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)） |
| 対照画像・テキストエンコーダ：CLIP、SigLIP、SigLIP 2 | 2021, 2023, 2025 | 一部対応 | タワーとしてのみ出現：DeepSeek-OCR 内の CLIP-L（[`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)）および PaliGemma・Idefics3 内の SigLIP（[`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift)）。画像–テキスト埋め込み/ゼロショットエンドポイントや対照学習はなし。 |
| MAE および DINO / DINOv2 / DINOv3 | 2021–2025 | 未対応 | 実装の形跡なし。 |
| JEPA ファミリー：I-JEPA、V-JEPA 2、LeJEPA | 2023–2026 | 一部対応 | `basalt models train-jepa` がマルチビューテキスト上で LeJEPA LoRA と射影器を学習（[`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift)、[commands](../commands.md)）。画像・動画 JEPA はなし。 |
| マルチモーダル/3D RoPE 付きネイティブマルチモーダル LLM（Llama 4 早期融合、Qwen-VL M-RoPE、Kimi K2.5） | 2024–2026 | 対応済み | MLXVLM ファミリー gemma4・qwen3_5・qwen3_vl・mistral3・muse_glimmer。Qwen3.8 の `mrope_section` はフォークで処理。OCR は DeepSeek-OCR-2 と PaddleOCR-VL で動作。動画は [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift) を使用。 |

### 音声および全二重オーディオ（STT / TTS / STS）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| CTC | 2006; B.12 | 一部対応 | エンドポイントなしの CTC 強制アライメントコア（[`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift) の `Qwen3CTCAlignerCore`） |
| RNN-Transducer および TDT | 2012, 2023; B.12 | 未対応 | Nemotron 3.5 Transcribe はトランスデューサヘッドではなく LLM でデコードする。 |
| Conformer エンコーダと話者分離付き音声 LLM（Conformer、SALM / Voxtral、Nemotron 3.5 Transcribe） | 2020, 2025–2026; B.2 | 対応済み | Nemotron 3.5 Transcribe が Conformer エンコーダ（[`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)）、Sortformer 話者分離器（[`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)）、および Nemotron-H LLM を `/v1/audio/transcriptions` 配下に統合（[#230](https://github.com/goodmai/basalt/issues/230)）。実モデルテストあり（[`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift)）。 |
| Whisper および高速 ASR（Parakeet-TDT、Canary、SenseVoice、GigaAM、Voxtral Realtime） | 2022–2026 | 対応済み | `/v1/audio/transcriptions` が `SpeechRecognitionModel` 経由で Whisper（`whisper`、[`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/)、[#838](https://github.com/goodmai/basalt/pull/838)）および Parakeet-TDT（[`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/)、[#839](https://github.com/goodmai/basalt/pull/839)）へルーティングし、[#818](https://github.com/goodmai/basalt/issues/818) で実重み計測済み。mlx-community Whisper リポジトリには依然 `tokenizer.json` が必要（[#851](https://github.com/goodmai/basalt/issues/851)）。Canary・SenseVoice・GigaAM・Voxtral Realtime は非対応。 |
| 自己教師あり音声エンコーダ（wav2vec 2.0、HuBERT、WavLM） | 2019–2021 | 未対応 | 実装の形跡なし。 |
| 自己回帰・フロー型波形モデル（WaveNet、RealNVP、Glow、WaveGlow） | 2016–2018 | 未対応 | 実装の形跡なし。 |
| GAN 学習ボコーダまたはコーデックデコーダ（HiFi-GAN、DAC） | 2020, 2023 | 対応済み | ZONOS3-Mini が DAC 型デコーダでデコード（[`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift)、[`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)）。他 TTS バックエンドの iSTFTNet・Vocos モジュールはスキャフォールド。 |
| 継続時間予測器付き非自己回帰 TTS（FastSpeech、VITS、Kokoro） | 2019, 2021, 2025 | 一部対応 | Kokoro-82M モジュール（[`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift)）はシード骨格にキーと形状が一致する重みのみ読み込む（[`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift)）。パリティテストなし。 |
| RVQ ニューラルコーデック（SoundStream、EnCodec、Mimi）および Mimi 基盤 Pocket TTS | 2021–2026; B.12 | 一部対応 | Mimi・SNAC 型コーデックモジュールはランダム `.tiny` 初期化から開始（[`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)）。`PocketTTSSynthesizer` はランダム埋め込みで文字をコードへ写像するプレースホルダ（[`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)）。 |
| FSQ コードブック（CosyVoice 3） | 2025; B.12 | 対応済み | ZONOS3-Mini が 32コードブック FSQ マルチヘッド DAC を使用（[#525](https://github.com/goodmai/basalt/issues/525)、[#527](https://github.com/goodmai/basalt/issues/527)）。 |
| コーデック言語モデル TTS（VALL-E、Fish-Speech、Qwen3-TTS） | 2023–2026 | 対応済み | ZONOS3-Mini がコーデックトークン上で 1.6B Llama バックボーンを RTF 0.23–0.26 で実行（[`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift)、[#527](https://github.com/goodmai/basalt/issues/527)）。Qwen3-TTS モジュール（[`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift)）はスキャフォールド。 |
| Flow-matching TTS（F5-TTS、CosyVoice 3） | 2024–2025 | 一部対応 | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift) はベストエフォートで重みを読み込むシード骨格。 |
| 全二重音声 LM（Mimi 付き Moshi） | 2024; B.12 | 一部対応 | LFM2.5-Audio 全二重セッションランナーは重みを読み込まない（[`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)）。Mac アプリのハンズフリー音声は SpeechAnalyzer・LLM・TTS のカスケード（[#604](https://github.com/goodmai/basalt/issues/604)）。 |
| ペルソナプロンプト全二重、ツール呼び出し付き全二重、および Omni Thinker–Talker（PersonaPlex、NemotronLabs VoiceChat、Qwen-Omni） | 2025–2026; B.12 | 未対応 | 実装の形跡なし。 |

### 画像および動画生成（Diffusion / Video）

画像および動画バックエンドはルーティング済み（[`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift) の `/v1/images/*`、`/v1/videos/*`）。いずれもシード骨格を構築しキーと形状が一致する safetensors のみコピーする（[`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift)、[`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)）。画像のテキスト条件付けはフーリエハッシュ埋め込み器（[`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)）。実チェックポイントのパリティテストがないため、これらの機構は一部対応と評価する。

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| VAE | 2013 | 一部対応 | 画像・動画スキャフォールド内の VAE デコーダ（[`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)） |
| GAN | 2014 | 一部対応 | ZONOS3 DAC など GAN 学習済みデコーダの推論のみ。敵対的学習はなし。 |
| DDPM、DDIM、Score SDE、および EDM | 2015–2022 | 未対応 | ε 予測や DDIM サンプラーなし。サンプラーは速度場を積分する。 |
| 分類器なしガイダンス（CFG） | 2022 | 対応済み | ZONOS3 が CFG 1.5 を使用（[`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift)、[#527](https://github.com/goodmai/basalt/issues/527)）。画像・動画スキャフォールドもガイダンススケールを受理。 |
| DiT および adaLN-Zero 付き潜在拡散（LDM、DiT） | 2021–2022 | 一部対応 | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) および [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift)（スキャフォールド） |
| Rectified Flow および Flow Matching | 2022; B.10 | 一部対応 | [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) および [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) の速度場サンプラー（スキャフォールド） |
| MMDiT 二重・単一ストリームブロックおよびインコンテキスト編集（SD3、FLUX.1、FLUX.1 Kontext / FLUX.2） | 2024–2025 | 一部対応 | [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) の `dualBlocks` と `singleBlocks`。参照画像編集は `/v1/images/edits` 経由（[`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift)、[#605](https://github.com/goodmai/basalt/issues/605)）（スキャフォールド）。 |
| REPA および分離 DDT | 2024–2026; B.10 | 未対応 | いずれも DINOv2 特徴との学習時アライメント。実装の形跡なし。 |
| 因果 3D VAE 上の動画 DiT（Wan 2.2 の SNR 切替 2エキスパートデノイザ含む；CogVideoX、HunyuanVideo、LTX-Video、Wan） | 2024–2025 | 一部対応 | `serve --video-model` および `/v1/videos/generations`（[`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift)、[#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)）。動画 DiT は汎用エキスパート（4エキスパート、top-2）へトークンルーティングし SNR 切替なし（[`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)）。 |
| 音声・動画デュアルストリーム DiT（LTX-2、LTX-2.5） | 2026 | 一部対応 | [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift) の音声入力ストリーム。`ltx_2_5_av` ディレクトリを [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift) で検出（スキャフォールド）。 |

### トークン化および埋め込み

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| BPE および SentencePiece/Unigram トークナイザ | 2015, 2018 | 対応済み | swift-transformers トークナイザが全モデルを提供（[CHANGELOG 0.10.0](../../CHANGELOG.md)）。 |
| 対照テキスト埋め込みおよび検索（InfoNCE/CPC、RAG） | 2018, 2020 | 一部対応 | `/v1/embeddings` および `/v1/rerank`（[#178](https://github.com/goodmai/basalt/issues/178)）、さらに LANTERN セマンティックキャッシュ（[#625](https://github.com/goodmai/basalt/issues/625)）。検索インデックスや RAG パイプラインはなし。 |

### フラッグシップモデルファミリー（Tables A.2–A.3）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| サービング済みファミリー：Qwen3 および Qwen 3.5/3.8、Gemma 4、Nemotron 3/3.5、GLM-4.5、Inkling 2 Mini | 2025–2026 | 対応済み | [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift) の検証済み行。ゴールデンテストが Gemma 4 26B-A4B・Qwen3.8-27B・nemotron_h を網羅。`glm4_moe` はフォーク由来で未検証。Inkling 2 は mlx-lm とのパリティあり（[#755](https://github.com/goodmai/basalt/issues/755)）。 |
| DeepSeek-V3 / R1 | 2024–2025 | 対応済み | `deepseek_v3`（[`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)）、`basalt` 内未検証。671B のため大半の Mac を超過。 |
| Kimi K2 | 2025 | 一部対応 | DeepSeek-V3 レイアウトで読み込めるが `kimi_k2` モデル種別は未マッピング。ツール呼び出しパーサのみ存在（[`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)）。 |
| Llama 4 Scout / Maverick | 2025 | 未対応 | フォークファクトリ（[`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift)）に `llama4` モデル種別なし。 |
| スパースアテンションフロンティアモデル：DeepSeek-V3.2、GLM-5、DeepSeek V4 Pro、Kimi K3、Tencent Hy4 | 2025–2026 | 未対応 | これらファミリーのモデル種別なし。DSA・Gated MLA・iHC は微小フィクスチャ機構としてのみ存在（[#864](https://github.com/goodmai/basalt/pull/864)）、CSA/HCA はなし。KDA と AttnRes は個別に存在（bailing_hybrid、Inkling 2）。 |

### 適応ランタイム、バイナリアーティファクト、および Wave 12–17 アーキテクチャ（`BSL-101..402`）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| 適応ランタイム、宣言的トポロジー、および `.bslt` RFC-001（`BSL-101..402`） | 2026–2027 | 対応済み | `BSL-101`（[`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift)、[`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift)、`BSL-401` エキゾチック IR）、`BSL-103`（[`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift)、[`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)）、`BSL-201`（[`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift)、[`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)）、`BSL-202`（[`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)）、`BSL-301`/`BSL-302`（`basalt explain`、`basalt lock`、[`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift)、[`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)）、および `BSL-303`（[`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift)・[`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift) 内の `.bslt` [RFC-001](../rfc/RFC-001.md) 16 KiB アラインコンテナ、[#1217](https://github.com/goodmai/basalt/issues/1217)、[#1235](https://github.com/goodmai/basalt/pull/1235)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| Qwen4 ハイブリッド（`qwen4`、`qwen4_exp`：GDN + QSA、MACaQ、MTP、PLE） | 2026 | 対応済み | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift)、[`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift)、[`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift)、[`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift)、および MACaQ パリティ付き融合 Metal カーネル（[`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift)、[#1205](https://github.com/goodmai/basalt/issues/1205)、[#1231](https://github.com/goodmai/basalt/pull/1231)、[#1232](https://github.com/goodmai/basalt/pull/1232)）。 |
| Gemma 4 ファミリー（`gemma4`、`gemma4_unified`、QAT / MACaQ / PLE、MedGemma 2、CellGemma） | 2026 | 対応済み | `Gemma4Text` / `Gemma4`（5:1 スライディング窓＋大域 p-RoPE 0.25、`K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift)、PLE、ゴールデン検証済み `gemma-4-26B-A4B-it-qat-4bit`、PV-MACaQ 3.2 bpw）に加え [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift) および [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift)（[#645](https://github.com/goodmai/basalt/issues/645)、[#1235](https://github.com/goodmai/basalt/pull/1235)）。 |
| Inkling 2 P1–P3（`inkling2`、`inkling2_loop`、AttnRes + DSpark + ループ脱出） | 2026 | 対応済み | P1–P3 パリティを完了した [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift)、[`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift)、[`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift)、[`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift)、および [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift)（[#650](https://github.com/goodmai/basalt/issues/650)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| GigaChat4 & DeepSeek-V1（`gigachat4`、`deepseek`） | 2026 | 対応済み | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift)、[`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift)、[`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift)（[#894](https://github.com/goodmai/basalt/issues/894)）および `DeepSeek-MoE v1`（`deepseek`、[#896](https://github.com/goodmai/basalt/issues/896)、[#1239](https://github.com/goodmai/basalt/pull/1239)）。 |
| Granite Docling V2 & DeepSeek-VL2 + Unlimited-SVG | 2026 | 対応済み | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift)（`granite_docling_v2`、[`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)）および有界 Unlimited-SVG 検証付き [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift)（[`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift) の `SVGStreamSanityHarness` / `SVGStreamValidator`、[#1235](https://github.com/goodmai/basalt/pull/1235)）。 |

### Wave 12–13 & `v0.18.0` 実重み対応完了（2026–2027）

| 機構 / モデル種別 | 章（年） | basalt での状況 | basalt 内の実装箇所 |
|---|---|---|---|
| `Ideogram-4.6-dev` & `Kandinsky-ImageSR-2.0`（`ideogram_4_6`、`kandinsky_sr2`） | 2026 | 対応済み | Qwen3-VL テキストエンコーダおよび Flux2 VAE パリティを備えた `Ideogram46Model` / `Ideogram46Synthesizer`（[`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift)、[`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift)、[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1272](https://github.com/goodmai/basalt/pull/1272)、[#1275](https://github.com/goodmai/basalt/pull/1275)、[#1289](https://github.com/goodmai/basalt/pull/1289)）および diffusers・統一チェックポイント VAE ルーティングを備えた `KandinskyImageSR2Model` / `KandinskyImageSR2Loader`（[`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift)、[`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift)、[#1259](https://github.com/goodmai/basalt/issues/1259)、[#1274](https://github.com/goodmai/basalt/pull/1274)、[#1285](https://github.com/goodmai/basalt/pull/1285)）。 |
| `LTX-2.5`（48L AV-DiT + 3D VAE）& `Magenta-RT3`（`ltx_2_5_av`、`magenta_realtime_3`） | 2026 | 対応済み | 実重み 48層 `LTX25RealTransformer` + `LTX25RealVideoVAE`（[`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift)、[`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift)、[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1272](https://github.com/goodmai/basalt/pull/1272)、[#1279](https://github.com/goodmai/basalt/pull/1279)、[#1289](https://github.com/goodmai/basalt/pull/1289)）および `Magenta-Realtime-3` ストリーミング音声生成（[`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift)、[`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift)、[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1272](https://github.com/goodmai/basalt/pull/1272)、[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |
| `Mirage` & `Theta-3B`（`mirage`、`theta`） | 2026 | 対応済み | `.cact` トークナイザ、ビジョン `level_memory`/letterbox/密 Pre-Norm、および `HadamardMLP` パリティを備えた `Mirage` 実重みローダ（[`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift)、[`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift)、[#1258](https://github.com/goodmai/basalt/issues/1258)、[#1274](https://github.com/goodmai/basalt/pull/1274)、[#1288](https://github.com/goodmai/basalt/pull/1288)）、さらに `Theta-3B` 実タスクパリティ（[`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift)、[`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift)、[#1260](https://github.com/goodmai/basalt/issues/1260)、[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |
| 視覚セグメンテーション・3D 姿勢推定・神経基盤モデル（`SAM3`、`SAM3DBody`、`UniversalBrain`） | 2026 | 対応済み | OIHW 畳み込み転置付き `facebook/sam3`（[`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift)、[`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)）、`sam-3d-body-dinov3`（[`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)）、および `universal-brain-base`（[`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift)、[`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)）の実重み対応完了（[#1260](https://github.com/goodmai/basalt/issues/1260)、[#1271](https://github.com/goodmai/basalt/pull/1271)、[#1274](https://github.com/goodmai/basalt/pull/1274)、[#1279](https://github.com/goodmai/basalt/pull/1279)、[#1289](https://github.com/goodmai/basalt/pull/1289)）。 |
| `PHOTON` 階層的潜在自己回帰 LM（`photon`） | 2026 | 対応済み | Qwen3 アップサイクリング用任意 QK-Norm、`L=1` `recGen`、スパースキャッシュ往復、およびブリッジ初期化を備えた階層的 U-Net レベル（[`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift)、[`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift)、[#1273](https://github.com/goodmai/basalt/pull/1273)、[#1280](https://github.com/goodmai/basalt/pull/1280)）。 |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)`、`MACaQ` 融合 Metal フリップカーネル、および `TS Solver v3 95%` | 2026 | 対応済み | `Qwen4-35B-A3B` PromptCache 再利用と `Model X-Ray (Glass-Box)`（`xray` / `glassbox`）`ForwardProbe`（[`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift)、[`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift)、[#1284](https://github.com/goodmai/basalt/issues/1284)、[#1287](https://github.com/goodmai/basalt/pull/1287)）；`MACaQ` 融合 Metal フリップカーネル、スケール不変受容、E2M1 タイ、3D MoE GGUF 逆変換、W4A4/W4A8 フォールバック（[`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift)、[`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift)、[#1281](https://github.com/goodmai/basalt/pull/1281)、[#1282](https://github.com/goodmai/basalt/pull/1282)）；および **TS Solver v3 95%**（7バケット 95.00% 習熟 `ckpt-95`、[`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift)、[#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。 |

**合計（Waves 12–17 & `v0.18.0` 時点更新、2026-12-11）：132行 — 対応済み 69、一部対応 41、未対応 18、対象外 4。**

## **参考文献**

参考文献一覧には、1958–2027年の **445件の個別番号付き一次文献**（学術論文、基礎モノグラフ、オープンリポジトリ）を年代順に収録している：

> 1. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408.82  
> 2. von Neumann, J. (1958). *The Computer and the Brain*. Yale University Press.  
> 3. Hubel, D. H., & Wiesel, T. N. (1959). Receptive fields of single neurones in the cat's striate cortex. *The Journal of Physiology*, 148(3), 574–591.86  
> 4. Selfridge, O. G. (1959). Pandemonium: A paradigm for learning. *Proceedings of the Symposium on Mechanisation of Thought Processes*, HMSO, 511–529.87  
> 5. Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229.  
> 6. Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits (ADALINE & LMS). *IRE WESCON Convention Record*, Part 4, 96–104.88  
> 7. Kelley, H. J. (1960). Gradient theory of optimal flight paths. *ARS Journal*, 30(10), 947–954.7  
> 8. Steinbuch, K. (1961). Die Lernmatrix. *Kybernetik*, 1(1), 36–45.91  
> 9. Caianiello, E. R. (1961). Outline of a theory of thought-processes and thinking machines. *Journal of Theoretical Biology*, 1(2), 204–235.  
> 10. Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, 12, 615–622.92  
> 11. Rosenblatt, F. (1962). *Principles of Neurodynamics: Perceptrons and the Theory of Brain Mechanisms*. Spartan Books.  
> 12. Widrow, B. (1962). Generalization and information storage in networks of adaline "neurons" (MADALINE). *Self-Organizing Systems*, Spartan Books, 435–461.  
> 13. Block, H. D. (1962). The perceptron: A model for brain functioning. I. *Reviews of Modern Physics*, 34(1), 123–135.94  
> 14. Hubel, D. H., & Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology*, 160(1), 106–154.96  
> 15. Vapnik, V. N., & Lerner, A. Y. (1963). Pattern recognition using generalized portraits. *Avtomatika i Telemekhanika*, 24(6), 774–780.98  
> 16. Steinbuch, K., & Piske, U. A. W. (1963). Learning matrices and their applications. *IEEE Transactions on Electronic Computers*, EC-12(6), 846–862.  
> 17. Dreyfus, S. E. (1962/1963). Variational problems with inequality constraints. *Journal of Mathematical Analysis and Applications*, 4(2), 297–308.7  
> 18. Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods (Heavy-Ball Momentum). *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.100  
> 19. Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964). Theoretical foundations of the potential function method in pattern recognition learning. *Automation and Remote Control*, 25, 821–837.20  
> 20. Wengert, R. E. (1964). A simple automatic derivative evaluation program. *Communications of the ACM*, 7(8), 463–464.  
> 21. Ivakhnenko, A. G., & Lapa, V. G. (1965). *Cybernetic Predicting Devices* (Кибернетические предсказывающие устройства). Наукова думка.7  
> 22. Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334.  
> 23. Nilsson, N. J. (1965). *Learning Machines: Foundations of Trainable Pattern-Classifying Systems*. McGraw-Hill.88  
> 24. Ho, Y.-C., & Kashyap, R. L. (1965). An algorithm for linear inequalities and its applications. *IEEE Transactions on Electronic Computers*, EC-14(5), 683–688.  
> 25. Tsypkin, Y. Z. (1966). Adaptation, training and self-organization in automatic systems. *Avtomatika i Telemekhanika*, 27(1), 23–61.106  
> 26. Braverman, E. M. (1966). The method of potential functions in the problem of training machines to recognize patterns without a teacher. *Avtomatika i Telemekhanika*, 27(10), 100–121.103  
> 27. Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial Intelligence through Simulated Evolution*. John Wiley & Sons.  
> 28. Amari, S.-I. (1967). A theory of adaptive pattern classifiers. *IEEE Transactions on Electronic Computers*, EC-16(3), 299–307.21  
> 29. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.  
> 30. Sinkhorn, R., & Knopp, P. (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics*, 21(2), 343–348.61  
> 31. Ivakhnenko, A. G. (1968). The group method of data handling — a rival of the method of stochastic approximation. *Soviet Automatic Control*, 13(3), 43–55.104  
> 32. Grossberg, S. (1968). Some nonlinear networks capable of learning a spatial pattern of arbitrary complexity. *PNAS*, 59(2), 368–372.109  
> 33. Vapnik, V. N., & Chervonenkis, A. Y. (1968). On the uniform convergence of relative frequencies of events to their probabilities. *Doklady Akademii Nauk SSSR*, 181(4), 781–783.  
> 34. Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.82  
> 35. Bryson, A. E., & Ho, Y.-C. (1969). *Applied Optimal Control: Optimization, Estimation, and Control*. Blaisdell Publishing.7  
> 36. Fukushima, K. (1969). Visual feature extraction by a multilayered network of analog threshold elements. *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333.85  
> 37. Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*. Master's Thesis, University of Helsinki.113  
> 38. Goldfarb, D. (1970). A family of variable-metric methods derived by variational means (BFGS). *Mathematics of Computation*, 24(109), 23–26.  
> 39. Ivakhnenko, A. G. (1970). Heuristic self-organization in problems of engineering cybernetics. *Automatica*, 6(2), 207–219.115  
> 40. Ivakhnenko, A. G. (1971). Polynomial theory of complex systems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-1(4), 364–378.115  
> 41. Marr, D. (1971). Simple memory: A theory for archicortex. *Philosophical Transactions of the Royal Society of London B*, 262(841), 23–81.7  
> 42. Amari, S.-I. (1972). Learning patterns and pattern sequences by self-organizing nets of threshold elements. *IEEE Transactions on Computers*, C-21(11), 1197–1206.115  
> 43. Kohonen, T. (1972). Correlation matrix memories. *IEEE Transactions on Computers*, C-21(4), 353–359.118  
> 44. Anderson, J. A. (1972). A simple neural network generating an interactive memory. *Mathematical Biosciences*, 14(3–4), 197–220.  
> 45. Nakano, K. (1972). Associatron — A model of associative memory. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-2(3), 380–388.7  
> 46. Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.119  
> 47. von der Malsburg, C. (1973). Self-organization of orientation sensitive cells in the striate cortex. *Kybernetik*, 14(2), 85–100.123  
> 48. Grossberg, S. (1973). Contour enhancement, short term memory, and constancies in reverberating neural networks. *Studies in Applied Mathematics*, 52(3), 213–257.109  
> 49. Wilson, H. R., & Cowan, J. D. (1973). A mathematical theory of the functional dynamics of cortical and thalamic nervous tissue. *Kybernetik*, 13(2), 55–80.125  
> 50. Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. PhD Thesis, Harvard University.123  
> 51. Little, W. A. (1974). The existence of persistent states in the brain. *Mathematical Biosciences*, 19(1–2), 101–120.127  
> 52. Fukushima, K. (1975). Cognitron: A self-organizing multilayered neural network. *Biological Cybernetics*, 20(3–4), 121–136.86  
> 53. Albus, J. S. (1975). A new approach to manipulator control: The cerebellar model articulation controller (CMAC). *Transactions of the ASME, Journal of Dynamic Systems, Measurement, and Control*, 97(3), 220–227.130  
> 54. Sherrington, D., & Kirkpatrick, S. (1975). Solvable model of a spin-glass. *Physical Review Letters*, 35(26), 1792–1796.  
> 55. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.  
> 56. Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160.23  
> 57. Grossberg, S. (1976). Adaptive pattern classification and universal recoding: I & II. *Biological Cybernetics*, 23, 121–134 & 187–202.89  
> 58. Willshaw, D. J., & von der Malsburg, C. (1976). How patterned neural connections can be set up by self-organization. *Proceedings of the Royal Society of London B*, 194(1117), 431–445.  
> 59. Anderson, J. A., Silverstein, J. W., Ritz, S. A., & Jones, R. S. (1977). Distinctive features, categorical perception, and probability learning: Some applications of a neural model (BSB). *Psychological Review*, 84(5), 413–451.122  
> 60. Amari, S.-I. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. *Biological Cybernetics*, 27(2), 77–87.124  
> 61. Kohonen, T. (1977). *Associative Memory: A System-Theoretical Approach*. Springer-Verlag.  
> 62. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS: Series B*, 39(1), 1–38.  
> 63. Little, W. A., & Shaw, G. L. (1978). Analytic study of the memory storage capacity of a neural network. *Mathematical Biosciences*, 39(3–4), 281–290.127  
> 64. Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.  
> 65. Grossberg, S. (1978). A theory of human memory: Self-organization and performance of sensory-motor codes, maps, and plans. *Progress in Theoretical Biology*, 5, 233–374.  
> 66. Fukushima, K. (1979). Improved Cognitron with r.m.s.-type synapses. *Biological Cybernetics*, 32, 97–108.129  
> 67. Fukushima, K. (1979). Neural network model for a mechanism of pattern recognition unaffected by shift in position — Neocognitron (in Japanese). *Transactions of the IECE of Japan*, J62-A(10), 658–665.86  
> 68. Cooper, L. N., Liberman, F., & Oja, E. (1979). A theory for the acquisition and loss of neuron specificity in visual cortex. *Biological Cybernetics*, 33(1), 9–28.  
> 69. Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202.129  
> 70. Grossberg, S. (1980). How does a brain build a cognitive code? *Psychological Review*, 87(1), 1–51.  
> 71. Baur, W., & Strassen, V. (1983/1980). The complexity of partial derivatives. *Theoretical Computer Science*, 22(3), 317–330.114  
> 72. Hinton, G. E., & Anderson, J. A. (Eds.). (1981). *Parallel Models of Associative Memory*. Lawrence Erlbaum Associates.  
> 73. McClelland, J. L., & Rumelhart, D. E. (1981). An interactive activation model of context effects in letter perception: Part 1\. *Psychological Review*, 88(5), 375–407.  
> 74. Barto, A. G., Sutton, R. S., & Brouwer, P. S. (1981). Associative search network: A reinforcement learning associative memory. *Biological Cybernetics*, 40(3), 201–211.  
> 75. Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 2554–2558.124  
> 76. Werbos, P. J. (1982). Applications of advances in nonlinear sensitivity analysis. *System Modeling and Optimization (IFIP)*, Springer, 762–770.7  
> 77. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics*, 43(1), 59–69.  
> 78. Oja, E. (1982). Simplified neuron model as a principal component analyzer. *Journal of Mathematical Biology*, 15(3), 267–273.  
> 79. Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity: Orientation specificity and binocular interaction in visual cortex. *Journal of Neuroscience*, 2(1), 32–48.  
> 80. Marr, D. (1982). *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information*. W. H. Freeman.  
> 81. Nesterov, Y. E. (1983). A method for solving the convex programming problem with convergence rate ![](images/image384.png). *Doklady Akademii Nauk SSSR*, 269(3), 543–547 (*Soviet Math. Dokl.*, 27(2), 372–376).143  
> 82. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671–680.144  
> 83. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE TSMC*, SMC-13(5), 834–846.  
> 84. Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.147  
> 85. Hopfield, J. J. (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *PNAS*, 81(10), 3088–3092.  
> 86. Geman, S., & Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE TPAMI*, 6(6), 721–741.  
> 87. Kohonen, T. (1984). *Self-Organization and Associative Memory*. Springer-Verlag.  
> 88. Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.149  
> 89. LeCun, Y. (1985). Une procédure d'apprentissage pour réseau à seuil asymétrique. *Proceedings of Cognitiva 85*, 599–604.  
> 90. Parker, D. B. (1985). *Learning-Logic*. Technical Report TR-47, Center for Computational Research in Economics and Management Science, MIT.  
> 91. Rumelhart, D. E., & Zipser, D. (1985). Feature discovery by competitive learning. *Cognitive Science*, 9(1), 75–112.  
> 92. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.115  
> 93. Rumelhart, D. E., McClelland, J. L., & the PDP Research Group. (1986). *Parallel Distributed Processing: Explorations in the Microstructure of Cognition* (Vols. 1 & 2). MIT Press.150  
> 94. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Vol. 1, pp. 194–281). MIT Press.  
> 95. Jordan, M. I. (1986). *Attractor dynamics and parallelism in a connectionist sequential machine*. Proceedings of the 8th Annual Conference of the Cognitive Science Society, 531–546.  
> 96. Sejnowski, T. J., & Rosenberg, C. R. (1987/1986). Parallel networks that learn to pronounce English text (NETtalk). *Complex Systems*, 1(1), 145–168.  
> 97. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989/1987). Phoneme recognition using time-delay neural networks (TDNN). *IEEE TASSP*, 37(3), 328–339 (ATR TR-I-0006, 1987).87  
> 98. Hinton, G. E., & Plaut, D. C. (1987). Using fast weights to deblur old memories. *Proceedings of the 9th Annual Conference of the Cognitive Science Society*, 177–186.45  
> 99. Ballard, D. H. (1987). Modular learning in neural networks. *Proceedings of AAAI-87*, 279–284.  
> 100. Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine (ART 1). *Computer Vision, Graphics, and Image Processing*, 37(1), 54–115.  
> 101. Pineda, F. J. (1987). Generalization of back-propagation to recurrent neural networks. *Physical Review Letters*, 59(19), 2229–2232.  
> 102. Zhang, W., Tanida, J., Itoh, K., & Ichioka, Y. (1988). Shift-invariant pattern recognition neural network and its optical architecture. *Proceedings of Annual Conference of the Japan Society of Applied Physics*, 2147–2151.20  
> 103. Broomhead, D. S., & Lowe, D. (1988). Multivariable functional interpolation and adaptive networks (RBF). *Complex Systems*, 2, 321–355.  
> 104. Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44.  
> 105. Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. *Biological Cybernetics*, 59(4–5), 291–294.  
> 106. Kosko, B. (1988). Bidirectional associative memories. *IEEE TSMC*, 18(1), 49–60.  
> 107. LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). Backpropagation applied to handwritten zip code recognition. *Neural Computation*, 1(4), 541–551.96  
> 108. Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals, and Systems*, 2(4), 303–314.  
> 109. Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.  
> 110. Williams, R. J., & Zipser, D. (1989). A learning algorithm for continually running fully recurrent neural networks (RTRL). *Neural Computation*, 1(2), 270–280.  
> 111. Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD Thesis, King's College, University of Cambridge.  
> 112. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528.153  
> 113. Bridle, J. S. (1990/1989). Probabilistic interpretation of feedforward classification network outputs, with relationships to statistical pattern recognition (Softmax). *Neurocomputing*, Springer, 227–236.  
> 114. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.154  
> 115. Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560.  
> 116. LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal brain damage. *NeurIPS*, 2, 598–605.  
> 117. Schmidhuber, J. (1990). Making the world differentiable: On using self-supervised fully recurrent neural networks for dynamic reinforcement learning and planning in non-stationary environments. Technical Report FKI-126-90, TU Munich.7  
> 118. Hansen, L. K., & Salamon, P. (1990). Neural network ensembles. *IEEE TPAMI*, 12(10), 993–1001.  
> 119. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.156  
> 120. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma Thesis, Institut für Informatik, Technische Universität München.7  
> 121. Schmidhuber, J. (1992/1991). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139 (TR FKI-147-91, March 1991).22  
> 122. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE Journal*, 37(2), 233–243.  
> 123. Hertz, J., Krogh, A., & Palmer, R. G. (1991). *Introduction to the Theory of Neural Computation*. Addison-Wesley.  
> 124. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning (REINFORCE). *Machine Learning*, 8(3–4), 229–256.  
> 125. Schmidhuber, J. (1992). Learning complex, extended sequences using the principle of history compression. *Neural Computation*, 4(2), 234–242.22  
> 126. Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.  
> 127. Krogh, A., & Hertz, J. A. (1992). A simple weight decay can improve generalization. *NeurIPS*, 4, 950–957.  
> 128. Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of COLT*, 144–152.  
> 129. Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *NeurIPS*, 6, 737–744.  
> 130. Hinton, G. E., & van Camp, D. (1993). Keeping the neural networks simple by minimizing the description length of the weights. *Proceedings of COLT*, 5–13.  
> 131. Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Transactions on Information Theory*, 39(3), 930–945.  
> 132. Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. *NeurIPS*, 5, 164–171.  
> 133. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.  
> 134. Jordan, M. I., & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. *Neural Computation*, 6(2), 181–214.  
> 135. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160.  
> 136. Haykin, S. (1994). *Neural Networks: A Comprehensive Foundation*. Macmillan / Prentice Hall.  
> 137. Hinton, G. E., Dayan, P., Frey, B. J., & Neal, R. M. (1995). The "wake-sleep" algorithm for unsupervised neural networks. *Science*, 268(5214), 1158–1161.  
> 138. Bell, A. J., & Sejnowski, T. J. (1995). An information-maximization approach to blind separation and blind deconvolution. *Neural Computation*, 7(6), 1129–1159.  
> 139. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.149  
> 140. LeCun, Y., & Bengio, Y. (1995). Convolutional networks for images, speech, and time series. In *The Handbook of Brain Theory and Neural Networks* (pp. 255–258). MIT Press.  
> 141. Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.88  
> 142. Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature*, 381(6583), 607–609.  
> 143. Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics, Vol. 118, Springer.  
> 144. Goller, C., & Küchler, A. (1996). Learning task-dependent distributed representations by backpropagation through structure. *Proceedings of IEEE ICNN*, 1, 347–352.  
> 145. Ripley, B. D. (1996). *Pattern Recognition and Neural Networks*. Cambridge University Press.  
> 146. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.155  
> 147. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.  
> 148. Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42.  
> 149. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting (AdaBoost). *Journal of Computer and System Sciences*, 55(1), 119–139.  
> 150. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition (LeNet-5). *Proceedings of the IEEE*, 86(11), 2278–2324.  
> 151. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade* (pp. 9–50). Springer.  
> 152. Amari, S.-I. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276.159  
> 153. Sutton, R. S., & Barto, A. G. (1998/2018). *Reinforcement Learning: An Introduction*. MIT Press.152  
> 154. Vapnik, V. N. (1998). *Statistical Learning Theory*. John Wiley & Sons.99  
> 155. Gers, F. A., Schmidhuber, J., & Cummins, F. (1999). Learning to forget: Continual prediction with LSTM. *Proceedings of ICANN*, 2, 850–855.155  
> 156. Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature*, 401(6755), 788–791.  
> 157. Qian, N. (1999). On the momentum term in gradient descent learning algorithms. *Neural Networks*, 12(1), 145–151.  
> 158. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.  
> 159. Gers, F. A., & Schmidhuber, J. (2000). Recurrent nets that time and count (Peephole LSTM). *Proceedings of IEEE IJCNN*, 3, 189–194.  
> 160. Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2000). Incorporating second-order functional knowledge for better option pricing (Softplus). *NeurIPS*, 13, 472–478.  
> 161. Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction (Isomap). *Science*, 290(5500), 2319–2323.  
> 162. Roweis, S. T., & Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding (LLE). *Science*, 290(5500), 2323–2326.  
> 163. Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks*. GMD Report 148, German National Research Center for Information Technology.  
> 164. Lafferty, J., McCallum, A., & Pereira, F. C. N. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *ICML*, 282–289.  
> 165. Hastie, T., Tibshirani, R., & Friedman, J. (2001). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.  
> 166. Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.142  
> 167. Maass, W., Natschläger, T., & Markram, H. (2002). Real-time computing without stable states: A new framework for neural computation based on perturbations (LSM). *Neural Computation*, 14(11), 2531–2560.  
> 168. Collins, M. (2002). Discriminative training methods for hidden Markov models: Theory and experiments with perceptron algorithms. *EMNLP*, 1–8.  
> 169. Collobert, R., Bengio, S., & Mariéthoz, J. (2002). *Torch: A modular machine learning software library*. Technical Report IDIAP-RR 02-46.  
> 170. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155.  
> 171. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks applied to visual document analysis. *ICDAR*, 958–963.  
> 172. MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press.  
> 173. Oh, K.-S., & Jung, K. (2004). GPU implementation of neural networks. *Pattern Recognition*, 37(6), 1311–1314.  
> 174. Ng, A. Y. (2004). Feature selection, ![](images/image137.png) vs. ![](images/image226.png) regularization, and rotational invariance. *ICML*, 78\.  
> 175. Welling, M., Rosen-Zvi, M., & Hinton, G. E. (2004). Exponential family harmoniums with an application to information retrieval. *NeurIPS*, 17, 1481–1488.163  
> 176. Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching. *Journal of Machine Learning Research*, 6, 695–709.163  
> 177. Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks*, 18(5–6), 602–610.  
> 178. Chopra, S., Hadsell, R., & LeCun, Y. (2005). Learning a similarity metric discriminatively, with application to face verification. *CVPR*, 1, 539–546.  
> 179. Gori, M., Monfardini, G., & Scarselli, F. (2005). A new model for learning in graph domains. *IEEE IJCNN*, 2, 729–734.  
> 180. Morin, F., & Bengio, Y. (2005). Hierarchical probabilistic neural network language model. *AISTATS*, 246–252.  
> 181. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks (CTC). *ICML*, 369–376.  
> 182. Hinton, G. E., Osindero, S., & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.142  
> 183. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.  
> 184. LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. J. (2006). A tutorial on energy-based learning. *Predicting Structured Data*, MIT Press, 1–59.  
> 185. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.164  
> 186. Bengio, Y., Lamblin, P., Popovici, D., & Larochelle, H. (2007). Greedy layer-wise training of deep networks. *NeurIPS*, 19, 153–160.163  
> 187. Bottou, L., & Bousquet, O. (2007). The tradeoffs of large scale learning. *NeurIPS*, 20, 161–168.  
> 188. Mnih, A., & Hinton, G. (2007). Three new graphical models for statistical language modelling. *ICML*, 641–648.  
> 189. Salakhutdinov, R., Mnih, A., & Hinton, G. (2007). Restricted Boltzmann machines for collaborative filtering. *ICML*, 791–798.  
> 190. Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. *ICML*, 1096–1103.161  
> 191. Collobert, R., & Weston, J. (2008). A unified architecture for natural language processing: Deep neural networks with multitask learning. *ICML*, 160–167.  
> 192. van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.  
> 193. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*, 248–255.  
> 194. Raina, R., Madhavan, A., & Ng, A. Y. (2009). Large-scale deep unsupervised learning using graphics processors. *ICML*, 873–880.  
> 195. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *ICML*, 41–48.  
> 196. Salakhutdinov, R., & Hinton, G. E. (2009). Deep Boltzmann machines. *AISTATS*, 448–455.  
> 197. Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2009). The graph neural network model. *IEEE Transactions on Neural Networks*, 20(1), 61–80.  
> 198. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks (Xavier Init). *AISTATS*, 249–256.  
> 199. Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines (ReLU). *ICML*, 807–814.  
> 200. Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. *Interspeech*, 1045–1048.  
> 201. Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models (NCE). *AISTATS*, 297–304.  
> 202. Martens, J. (2010). Deep learning via Hessian-free optimization. *ICML*, 735–742.  
> 203. Bergstra, J., Breuleux, O., Bastien, F., Lamblin, P., Pascanu, R., Desjardins, G., Turian, J., Warde-Farley, D., & Bengio, Y. (2010). Theano: A CPU and GPU math compiler in Python. *SciPy*, 3–10.  
> 204. Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic optimization (AdaGrad). *Journal of Machine Learning Research*, 12, 2121–2159.168  
> 205. Vincent, P. (2011). A connection between score matching and denoising autoencoders (DSM). *Neural Computation*, 23(7), 1661–1674.161  
> 206. Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep sparse rectifier neural networks. *AISTATS*, 315–323.  
> 207. Welling, M., & Teh, Y. W. (2011). Bayesian learning via stochastic gradient Langevin dynamics (SGLD). *ICML*, 681–688.  
> 208. Seide, F., Li, G., & Yu, D. (2011). Conversational speech transcription using context-dependent deep neural networks. *Interspeech*, 437–440.  
> 209. Collobert, R., Weston, J., Bottou, L., Karlen, M., Kavukcuoglu, K., & Kuksa, P. (2011). Natural language processing (almost) from scratch. *JMLR*, 12, 2493–2537.  
> 210. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks (AlexNet). *NeurIPS*, 25, 1097–1105.96  
> 211. Graves, A. (2012). Sequence transduction with recurrent neural networks (RNN-T). *arXiv preprint arXiv:1211.3711*.  
> 212. Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors (Dropout). *arXiv:1207.0580* (*JMLR* 2014).  
> 213. Zeiler, M. D. (2012). ADADELTA: An adaptive learning rate method. *arXiv preprint arXiv:1212.5701*.  
> 214. Dean, J., Corrado, G., Monga, R., Chen, K., Devin, M., Mao, M., ... & Ng, A. Y. (2012). Large scale distributed deep networks (DistBelief). *NeurIPS*, 25, 1223–1231.  
> 215. Cireşan, D., Meier, U., & Schmidhuber, J. (2012). Multi-column deep neural networks for image classification. *CVPR*, 3642–3649.155  
> 216. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.  
> 217. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational Bayes (VAE). *arXiv preprint arXiv:1312.6114* (ICLR 2014).  
> 218. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014/2013). Stochastic backpropagation and approximate inference in deep generative models. *ICML*, 1278–1286.  
> 219. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality (Word2Vec). *NeurIPS*, 26, 3111–3119.  
> 220. Lin, M., Chen, Q., & Yan, S. (2013). Network in network. *arXiv preprint arXiv:1312.4400*.  
> 221. Goodfellow, I. J., Warde-Farley, D., Mirza, M., Courville, A., & Bengio, Y. (2013). Maxout networks. *ICML*, 1319–1327.  
> 222. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013/2015). Playing Atari with deep reinforcement learning (DQN). *arXiv:1312.5602* (*Nature* 2015).  
> 223. Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *arXiv:1312.6120* (ICLR 2014).  
> 224. Johnson, R., & Zhang, T. (2013). Accelerating stochastic gradient descent using predictive variance reduction (SVRG). *NeurIPS*, 26, 315–323.  
> 225. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*, 27, 3104–3112.  
> 226. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. *arXiv preprint arXiv:1409.0473* (ICLR 2015).  
> 227. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU). *EMNLP*, 1724–1734.  
> 228. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. *arXiv preprint arXiv:1410.5401*.  
> 229. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets (GAN). *NeurIPS*, 27, 2672–2680.  
> 230. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980* (ICLR 2015).  
> 231. Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition (VGG). *arXiv preprint arXiv:1409.1556*.176  
> 232. Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., ... & Rabinovich, A. (2015/2014). Going deeper with convolutions (GoogLeNet). *CVPR*, 1–9 (arXiv:1409.4842).  
> 233. Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*, 1532–1543.  
> 234. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572* (ICLR 2015).  
> 235. Jia, Y., Shelhamer, E., Donahue, J., Karayev, S., Long, J., Girshick, R., Guadarrama, S., & Darrell, T. (2014). Caffe: Convolutional architecture for fast feature embedding. *ACM Multimedia*, 675–678.  
> 236. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. *arXiv preprint arXiv:1505.00387*.  
> 237. He, K., Zhang, X., Ren, S., & Sun, J. (2016/2015). Deep residual learning for image recognition (ResNet). *CVPR*, 770–778 (arXiv:1512.03385).61  
> 238. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification (Kaiming Init). *ICCV*, 1026–1034.  
> 239. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*, 448–456.178  
> 240. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, Springer, 234–241.179  
> 241. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML*, 2256–2265.  
> 242. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*.  
> 243. Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored approximate curvature (K-FAC). *ICML*, 2408–2417.  
> 244. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP*, 1412–1421.  
> 245. Chan, W., Jaitly, N., Le, Q., & Vinyals, O. (2016/2015). Listen, attend and spell (LAS). *ICASSP*, 4960–4964 (arXiv:1508.01211).  
> 246. Amodei, D., Ananthanarayanan, S., Anubhai, R., Bai, J., Battenberg, E., Case, C., ... & Zhu, Z. (2016/2015). Deep Speech 2: End-to-end speech recognition in English and Mandarin. *ICML*, 173–182 (arXiv:1512.02595).  
> 247. Sennrich, R., Haddow, B., & Birch, A. (2016/2015). Neural machine translation of rare words with subword units (BPE). *ACL*, 1715–1725 (arXiv:1508.07909).  
> 248. Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... & Zheng, X. (2016/2015). TensorFlow: A system for large-scale machine learning. *OSDI*, 265–283 (github.com/tensorflow/tensorflow).  
> 249. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. *arXiv preprint arXiv:1607.06450*.  
> 250. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks (Pre-LN ResNet). *ECCV*, 630–645.61  
> 251. Graves, A. (2016). Adaptive computation time for recurrent neural networks (ACT). *arXiv preprint arXiv:1603.08983*.41  
> 252. Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv preprint arXiv:1606.08415*.  
> 253. van den Oord, A., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016). WaveNet: A generative model for raw audio. *arXiv:1609.03499*.  
> 254. Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2016). Density estimation using Real NVP. *arXiv preprint arXiv:1605.08803* (ICLR 2017).  
> 255. Jang, E., Gu, S., & Poole, B. (2016). Categorical reparameterization with Gumbel-Softmax. *arXiv preprint arXiv:1611.01144* (ICLR 2017).54  
> 256. Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks (GCN). *arXiv preprint arXiv:1609.02907* (ICLR 2017).  
> 257. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017/2016). Densely connected convolutional networks (DenseNet). *CVPR*, 4700–4708 (arXiv:1608.06993).180  
> 258. Loshchilov, I., & Hutter, F. (2016). SGDR: Stochastic gradient descent with warm restarts (Cosine Annealing). *arXiv:1608.03983* (ICLR 2017).  
> 259. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.8  
> 260. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30, 5998–6008.182  
> 261. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR* (arXiv:1701.06538).184  
> 262. van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30, 6306–6315.  
> 263. Wang, Y., Skerry-Ryan, R., Stanton, D., Wu, Y., Weiss, R. J., Jaitly, N., ... & Saurous, R. A. (2017). Tacotron: Towards end-to-end speech synthesis. *Interspeech*, 4006–4010.  
> 264. Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z., ... & Wu, Y. (2018/2017). Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions (Tacotron 2). *ICASSP*, 4779–4783 (arXiv:1712.05884).  
> 265. Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization (AdamW). *arXiv preprint arXiv:1711.05101* (ICLR 2019).  
> 266. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms (PPO). *arXiv preprint arXiv:1707.06347*.158  
> 267. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein generative adversarial networks (WGAN). *ICML*, 214–223.  
> 268. Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.  
> 269. Hu, J., Shen, L., & Sun, G. (2018/2017). Squeeze-and-excitation networks (SENet). *CVPR*, 7132–7141 (arXiv:1709.01507).  
> 270. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions (Swish). *arXiv preprint arXiv:1710.05941*.  
> 271. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2017). Graph attention networks (GAT). *arXiv:1710.10903* (ICLR 2018).  
> 272. Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep contextualized word representations (ELMo). *NAACL-HLT*, 2227–2237.  
> 273. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving language understanding by generative pre-training (GPT-1). *OpenAI Technical Report*.  
> 274. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019/2018). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186 (arXiv:1810.04805).186  
> 275. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). Universal transformers. *arXiv preprint arXiv:1807.03819* (ICLR 2019).41  
> 276. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. *NeurIPS*, 31, 6571–6583.  
> 277. van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding (CPC / InfoNCE). *arXiv preprint arXiv:1807.03748*.191  
> 278. Kingma, D. P., & Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1 convolutions. *NeurIPS*, 31, 10215–10224.  
> 279. Prenger, R., Valle, R., & Catanzaro, B. (2019/2018). WaveGlow: A flow-based generative network for speech synthesis. *ICASSP*, 3617–3621 (arXiv:1811.00002).  
> 280. Wu, Y., & He, K. (2018). Group normalization. *ECCV*, 3–19.  
> 281. Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. *ICML*, 4596–4604.192  
> 282. Gupta, V., Koren, T., & Singer, Y. (2018). Shampoo: Preconditioned stochastic tensor optimization. *ICML*, 1842–1850.160  
> 283. Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *NeurIPS*, 31, 8571–8580.  
> 284. Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *EMNLP Demo*, 66–71 (github.com/google/sentencepiece).193  
> 285. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners (GPT-2). *OpenAI Blog*, 1(8), 9\.194  
> 286. Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization (RMSNorm). *NeurIPS*, 32, 12360–12371.73  
> 287. Shazeer, N. (2019). Fast transformer decoding: One write-head is all you need (MQA). *arXiv preprint arXiv:1911.02150*.156  
> 288. Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models (DEQ). *NeurIPS*, 32, 690–701.  
> 289. Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2019). ALBERT: A lite BERT for self-supervised learning of language representations. *arXiv:1909.11942* (ICLR 2020).189  
> 290. Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020/2019). Exploring the limits of transfer learning with a unified text-to-text transformer (T5). *JMLR*, 21(140), 1–67 (arXiv:1910.10683).72  
> 291. Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). Transformer-XL: Attentive language models beyond a fixed-length context. *ACL*, 2978–2988.190  
> 292. Ren, Y., Ruan, Y., Tan, X., Qin, T., Zhao, S., Zhao, Z., & Liu, T.-Y. (2019). FastSpeech: Fast, robust and controllable text to speech. *NeurIPS*, 32, 3171–3180.  
> 293. Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution (NCSN). *NeurIPS*, 32, 11895–11907.  
> 294. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.178  
> 295. Schneider, S., Baevski, A., Collobert, R., & Auli, M. (2019). wav2vec: Unsupervised pre-training for speech recognition. *Interspeech*, 3465–3469.  
> 296. Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019). Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv:1909.08053* (github.com/NVIDIA/Megatron-LM).198  
> 297. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020/2019). ZeRO: Memory optimizations toward training trillion parameter models. *SC20* (arXiv:1910.02054, github.com/microsoft/DeepSpeed).73  
> 298. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 32, 8024–8035 (github.com/pytorch/pytorch).  
> 299. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.4  
> 300. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., ... & Amodei, D. (2020). Language models are few-shot learners (GPT-3). *NeurIPS*, 33, 1877–1901.  
> 301. Shazeer, N. (2020). GLU variants improve transformer (SwiGLU / GeGLU). *arXiv preprint arXiv:2002.05202*.199  
> 302. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*, 5156–5165.25  
> 303. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models (DDPM). *NeurIPS*, 33, 6840–6851.37  
> 304. Song, J., Meng, C., & Ermon, S. (2020). Denoising diffusion implicit models (DDIM). *arXiv preprint arXiv:2010.02502* (ICLR 2021).5  
> 305. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations (Score SDE). *arXiv:2011.13456* (ICLR 2021).37  
> 306. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2020). An image is worth 16x16 words: Transformers for image recognition at scale (ViT). *arXiv:2010.11929* (ICLR 2021).73  
> 307. Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., ... & Pang, R. (2020). Conformer: Convolution-augmented transformer for speech recognition. *Interspeech*, 5036–5040 (arXiv:2005.08100).203  
> 308. Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*, 33, 12449–12460.191  
> 309. Kong, J., Kim, J., & Bae, J. (2020). HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis. *NeurIPS*, 33, 17022–17033.206  
> 310. Gu, A., Dao, T., Ermon, S., Rudra, A., & Ré, C. (2020). HiPPO: Recurrent memory with optimal polynomial projections. *NeurIPS*, 33, 1474–1487 (arXiv:2008.07669).207  
> 311. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations (SimCLR). *ICML*, 1597–1607.202  
> 312. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning (MoCo). *CVPR*, 9729–9738.  
> 313. Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P., Buchatskaya, E., ... & Valko, M. (2020). Bootstrap your own latent — A new approach to self-supervised learning (BYOL). *NeurIPS*, 33, 21271–21284.  
> 314. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks (RAG). *NeurIPS*, 33, 9459–9474.  
> 315. Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., ... & Chen, Z. (2020). GShard: Scaling giant models with conditional computation and automatic sharding. *arXiv:2006.16668* (ICLR 2021).27  
> 316. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding (RoPE). *arXiv:2104.09864* (*Neurocomputing*, 568, 2024).190  
> 317. Press, O., Smith, N. A., & Lewis, M. (2021). Train short, test long: Attention with linear biases enables input length extrapolation (ALiBi). *arXiv:2108.12409* (ICLR 2022).  
> 318. Fedus, W., Zoph, B., & Shazeer, N. (2021/2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39 (arXiv:2101.03961).  
> 319. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685* (ICLR 2022, github.com/microsoft/LoRA).210  
> 320. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*, 8748–8763 (github.com/openai/CLIP).212  
> 321. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022/2021). Masked autoencoders are scalable vision learners (MAE). *CVPR*, 16000–16009 (arXiv:2111.06377).  
> 322. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers (DINO). *ICCV*, 9650–9660.214  
> 323. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*, 10012–10022.  
> 324. Gu, A., Goel, K., & Ré, C. (2021). Efficiently modeling long sequences with structured state spaces (S4). *arXiv:2111.00396* (ICLR 2022, github.com/state-spaces/s4).62  
> 325. Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*, 9355–9366 (arXiv:2102.11174).157  
> 326. Kim, J., Kong, J., & Son, J. (2021). Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS). *ICML*, 5530–5540 (arXiv:2106.06103).217  
> 327. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2021). SoundStream: An end-to-end neural audio codec. *IEEE/ACM TASLP*, 30, 495–507 (arXiv:2107.03312).47  
> 328. Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29, 3451–3460.191  
> 329. Dhariwal, P., & Nichol, A. (2021). Diffusion models beat GANs on image synthesis (ADM). *NeurIPS*, 34, 8780–8794.219  
> 330. Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces (D3PM). *NeurIPS*, 34, 17981–17993.35  
> 331. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022/2021). High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion). *CVPR*, 10684–10695 (arXiv:2112.10752, github.com/CompVis/latent-diffusion).179  
> 332. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS*, 35, 16344–16359 (github.com/Dao-AILab/flash-attention).199  
> 333. Milakov, M., & Gimelshein, N. (2018/2022). Online normalizer calculation for softmax. *arXiv preprint arXiv:1805.02867*.  
> 334. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). Training compute-optimal large language models (Chinchilla). *NeurIPS*, 35, 30016–30030 (arXiv:2203.15556).  
> 335. Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., ... & Chen, J. (2022). Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer (![](images/image298.png)P). *NeurIPS*, 35, 17084–17097.  
> 336. Ho, J., & Salimans, T. (2022). Classifier-free diffusion guidance (CFG). *NeurIPS 2021 Workshop on Deep Generative Models* (arXiv:2207.12598).  
> 337. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models (EDM). *NeurIPS*, 35, 26565–26577 (arXiv:2206.00364).37  
> 338. Liu, X., Gong, C., & Liu, Q. (2022). Flow straight and fast: Learning to generate and transfer data with rectified flow. *arXiv:2209.03003* (ICLR 2023).5  
> 339. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). Flow matching for generative modeling. *arXiv:2210.02747* (ICLR 2023).37  
> 340. Albergo, M. S., & Vanden-Eijnden, E. (2022). Building normalizing flows with stochastic interpolants. *arXiv:2209.15571* (ICLR 2023).78  
> 341. Peebles, W., & Xie, S. (2023/2022). Scalable diffusion models with transformers (DiT). *ICCV*, 4195–4205 (arXiv:2212.09748).219  
> 342. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023/2022). Robust speech recognition via large-scale weak supervision (Whisper). *ICML*, 28492–28518 (arXiv:2212.04356, github.com/openai/whisper).229  
> 343. Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). *arXiv:2210.13438* (*TMLR* 2023, github.com/facebookresearch/encodec).231  
> 344. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). Training language models to follow instructions with human feedback (InstructGPT). *NeurIPS*, 35, 27730–27744.  
> 345. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS*, 35, 24824–24837.  
> 346. Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit optimizers via block-wise quantization (bitsandbytes). *ICLR* (openreview.net/forum?id=shpkpVXzo3h).169  
> 347. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP*, 4895–4901 (arXiv:2305.13245).39  
> 348. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., ... & Scialom, T. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*.194  
> 349. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention (vLLM). *SOSP*, 611–626 (github.com/vllm-project/vllm).232  
> 350. Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning. *arXiv:2307.08691* (ICLR 2024).198  
> 351. Liu, H., Zaharia, M., & Abbeel, P. (2023). Ring Attention with blockwise transformers for near-infinite context. *arXiv:2310.01889* (ICLR 2024).132  
> 352. Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & Sayed, W. E. (2024/2023). Mixtral of experts. *arXiv:2401.04088* (open weights Dec 2023).234  
> 353. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model (DPO). *NeurIPS*, 36, 53728–53741 (arXiv:2305.18290).158  
> 354. Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., ... & Zhu, R.-J. (2023). RWKV: Reinventing RNNs for the transformer era. *Findings of EMNLP*, 14048–14077 (arXiv:2305.13048, github.com/BlinkDL/RWKV-LM).175  
> 355. Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, J., & Wei, F. (2023). Retentive network: A successor to transformer for large language models (RetNet). *arXiv:2307.08621*.49  
> 356. Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752* (COLM 2024, github.com/state-spaces/mamba).25  
> 357. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-supervised learning from images with a joint-embedding predictive architecture (I-JEPA). *CVPR*, 15619–15629 (arXiv:2301.08243).  
> 358. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). *ICCV*, 11975–11986 (arXiv:2303.15343).212  
> 359. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *arXiv:2304.07193* (*TMLR* 2024, github.com/facebookresearch/dinov2).176  
> 360. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., ... & Rombach, R. (2023). Stable Video Diffusion: Scaling latent video diffusion models to large datasets. *arXiv:2311.15127*.  
> 361. Lou, A., Meng, C., & Ermon, S. (2023). Discrete diffusion modeling by estimating the ratios of the data distribution (SEDD). *arXiv:2310.16834* (ICML 2024 Best Paper).56  
> 362. Wang, C., Chen, S., Wu, Y., Zhang, Z., Zhou, L., Liu, S., ... & Wei, F. (2023). Neural codec language models are zero-shot text to speech synthesizers (VALL-E). *arXiv:2301.02111*.218  
> 363. Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*, 36 (arXiv:2306.06546).55  
> 364. Zhang, D., Li, S., Zhang, X., Zhan, J., Wang, P., Zhou, Y., & Qiu, X. (2023). SpeechGPT: Empowering large language models with intrinsic cross-modal conversational abilities. *Findings of EMNLP*, 15757–15773 (arXiv:2305.11000).240  
> 365. Rekesh, D., Koluguri, N. R., Kriman, S., Majumdar, S., Noroozi, V., Huang, H., ... & Ginsburg, B. (2023). Fast Conformer with linearly scalable attention for efficient speech recognition. *IEEE ASRU*, 1–8 (arXiv:2305.05084).81  
> 366. Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S., & Ginsburg, B. (2023). Efficient sequence transduction by jointly predicting tokens and durations (TDT). *ICML*, 38464–38484 (arXiv:2304.06795, github.com/NVIDIA/NeMo).79  
> 367. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*, 36, 10088–10115.  
> 368. Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). YaRN: Efficient context window extension of large language models. *arXiv:2309.00071* (ICLR 2024).30  
> 369. Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press (udlbook.github.io/udlbook).8  
> 370. Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., ... & Liang, W. (2024). DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. *ACL* (arXiv:2401.06066).29  
> 371. DeepSeek-AI. (2024). DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model (MLA). *arXiv:2405.04434*.51  
> 372. DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., ... & Liang, W. (2024). DeepSeek-V3 Technical Report. *arXiv:2412.19437* (github.com/deepseek-ai/DeepSeek-V3).29  
> 373. Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). Auxiliary-loss-free load balancing strategy for mixture-of-experts. *arXiv:2408.15664*.27  
> 374. Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & faster large language models via multi-token prediction (MTP). *ICML* (arXiv:2404.19737).13  
> 375. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., ... & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). *arXiv:2402.03300*.53  
> 376. Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The era of 1-bit LLMs: All large language models are in 1.58 bits (BitNet b1.58). *arXiv:2402.17764*.51  
> 377. Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., ... & Meta Llama Team. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.246  
> 378. Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., ... & Qwen Team. (2024). Qwen2.5 technical report. *arXiv:2412.15115*.247  
> 379. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality (Mamba-2). *ICML* (arXiv:2405.21060).184  
> 380. Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). xLSTM: Extended long short-term memory. *NeurIPS* (arXiv:2405.04517, github.com/NX-AI/xlstm).183  
> 381. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length (DeltaNet). *NeurIPS* (arXiv:2406.06484, github.com/fla-org/flash-linear-attention).9  
> 382. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv:2412.06464* (ICLR 2025).157  
> 383. Peng, B., Goldstein, D., Anthony, Q., Albalak, A., Alcaide, E., Biderman, S., ... & Zhu, R.-J. (2024). Eagle and Finch: RWKV with matrix-valued states and dynamic recurrence (RWKV-5/6). *COLM* (arXiv:2404.05892).236  
> 384. Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y. (2024). Jamba: A hybrid Transformer-Mamba language model. *arXiv:2403.19887*.184  
> 385. Zhu, D., Huang, H., Huang, Z., Zeng, Y., Mao, Y., Wu, B., Min, Q., & Zhou, X. (2024). Hyper-Connections. *arXiv:2409.19606* (ICLR 2025).61  
> 386. Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). Learning to (learn at test time): RNNs with expressive hidden states (TTT). *arXiv:2407.04620* (ICML 2025).44  
> 387. Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *NeurIPS* (arXiv:2407.08608).198  
> 388. Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2024). SOAP: Improving and stabilizing Shampoo using Adam. *arXiv:2409.11321* (ICLR 2025, github.com/nikhilvyas/SOAP).192  
> 389. Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks (github.com/KellerJordan/Muon).65  
> 390. Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., ... & Rombach, R. (2024). Scaling rectified flow transformers for high-resolution image synthesis (Stable Diffusion 3 / MMDiT). *ICML* (arXiv:2403.03206).174  
> 391. Black Forest Labs. (2024). FLUX.1: 12B Rectified Flow Transformer (github.com/black-forest-labs/flux).254  
> 392. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., ... & Tang, J. (2024). CogVideoX: Text-to-video diffusion models with an expert transformer. *arXiv:2408.06072* (ICLR 2025).255  
> 393. Genmo Team. (2024). Mochi 1: Asymmetric Diffusion Transformer for Video Generation (github.com/genmoai/mochi).254  
> 394. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., ... & Zhong, Z. (2024). HunyuanVideo: A systematic framework for large video generative models. *arXiv:2412.03603* (github.com/Tencent-Hunyuan/HunyuanVideo).256  
> 395. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., ... & Lightricks Team. (2024). LTX-Video: Realtime video latent diffusion. *arXiv:2501.00103* (github.com/Lightricks/LTX-Video).258  
> 396. Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2024). Representation alignment for generation: Training diffusion transformers is easier than you think (REPA). *arXiv:2410.06940* (ICLR 2025).36  
> 397. Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). Simple and effective masked diffusion language models (MDLM). *NeurIPS* (arXiv:2406.07524).56  
> 398. Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). Revisiting feature prediction for learning visual representations from video (V-JEPA). *TMLR* (arXiv:2404.08471).60  
> 399. Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., ... & Poli, I. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). *arXiv:2412.13663* (github.com/AnswerDotAI/ModernBERT).186  
> 400. Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). Moshi: A speech-text foundation model for real-time dialogue (and Mimi codec). *arXiv:2410.00037* (github.com/kyutai-labs/moshi).26  
> 401. An, K., Chen, Q., Deng, C., Du, Z., Gao, C., Gao, Z., ... & FunAudioLLM Team. (2024). FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs (SenseVoice & CosyVoice). *arXiv:2407.04051* (github.com/FunAudioLLM).407  
> 402. Chen, Y., Niu, Z., Ma, Z., Deng, K., Wang, C., Zhao, J., Yu, K., & Chen, X. (2024). F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching. *arXiv:2410.06885*.264  
> 403. Liao, S., Wang, Y., Li, T., Cheng, Y., Zhang, R., Zhou, R., & Xing, Y. (2024). Fish-Speech: Leveraging large language models for advanced multilingual text-to-speech synthesis. *arXiv:2411.01156* (github.com/fishaudio/fish-speech).265  
> 404. Bishop, C. M., & Bishop, H. (2024). *Deep Learning: Foundations and Concepts*. Springer Nature (bishopbook.com).8  
> 405. Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.196  
> 406. DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., ... & Liang, W. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948* (*Nature*, Sept 2025).50  
> 407. Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., Zhang, M., Liang, W., & Zeng, W. (2025). Native Sparse Attention: Hardware-aligned and natively trainable sparse attention (NSA). *ACL* (Best Paper), 23078–23097 (arXiv:2502.11089).50  
> 408. DeepSeek-AI. (2025). DeepSeek-V3.2: Pushing the frontier of open large language models (DeepSeek Sparse Attention, DSA). *arXiv:2512.02556* (github.com/deepseek-ai/DeepSeek-V3.2-Exp).10  
> 409. Xie, Z., Hu, S., Wang, Y., Yuan, J., Wang, L., & Liang, W. (2025/2026). Manifold-Constrained Hyper-Connections (mHC). *arXiv:2512.24880* (github.com/tokenbender/mHC-manifold-constrained-hyper-connections).61  
> 410. Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., ... & Moonshot AI. (2025). Muon is scalable for LLM training (Moonlight). *arXiv:2502.16982*.65  
> 411. Kimi Team, Bai, Y., Du, Y., ... & Moonshot AI. (2025). Kimi K2: Open agentic intelligence (MuonClip). *arXiv:2507.20534* (github.com/MoonshotAI/Kimi-K2).66  
> 412. Kimi Team, Moonshot AI. (2025). Kimi Linear: An expressive, efficient attention architecture (Kimi Delta Attention, KDA). *arXiv:2510.26692*.24  
> 413. Yang, A., ... & Qwen Team. (2025). Qwen3 technical report. *arXiv:2505.09388* (github.com/QwenLM/Qwen3).247  
> 414. Meta AI. (2025). The Llama 4 herd: Scout & Maverick natively multimodal MoE models (ai.meta.com/blog/llama-4-multimodal-intelligence, huggingface.co/meta-llama).280  
> 415. GLM-4.5 Team, Zhipu AI. (2025). GLM-4.5: Agentic, reasoning, and coding open-weight MoE models. *arXiv:2508.06471* (github.com/zai-org).282  
> 416. NVIDIA, Blakeman, A., et al. (2025). Nemotron 3 Nano: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. *arXiv:2512.20848*.184  
> 417. Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). Scaling up test-time compute with latent reasoning: A recurrent depth approach (Huginn-0125). *arXiv:2502.05171* (github.com/seal-rg/recurrent-pretraining).3  
> 418. Zhu, R.-J., Wang, Z., Hua, K., ... & ByteDance. (2025). Scaling latent reasoning via looped language models (Ouro-1.4B / 2.6B). *arXiv:2510.25741* (github.com/rkstgr/LoopLM).42  
> 419. Wu, B., Chen, M., Luo, X., ... & ByteDance Seed. (2025). Parallel Loop Transformer for efficient test-time computation scaling (PLT). *arXiv:2510.24824*.287  
> 420. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to memorize at test time. *arXiv:2501.00663*.288  
> 421. Zhang, T., Bi, S., Hong, Y., Zhang, K., Luan, F., Yang, S., Sunkavalli, K., Freeman, W. T., & Tan, H. (2025/2026). Test-time training done right (LaCT). *arXiv:2505.23884* (ICLR 2026, github.com/a1600012888/LaCT).45  
> 422. Beck, M., Pöppel, K., Lippe, P., Kurle, R., Blies, P. M., Klambauer, G., Böck, S., & Hochreiter, S. (2025). xLSTM 7B: A recurrent LLM for fast and efficient inference. *arXiv:2503.13427* (github.com/NX-AI/xlstm-jax).183  
> 423. Peng, B., ... & RWKV Community. (2025). RWKV-7 "Goose" with expressive dynamic state evolution. *arXiv:2503.14456*.249  
> 424. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., & Li, C. (2025). Large language diffusion models (LLaDA). *arXiv:2502.09992* (github.com/ML-GSAI/LLaDA).35  
> 425. Khanna, S., Kharbanda, S., Li, S., Varma, H., Wang, E., Birnbaum, S., Luo, Z., Miraoui, Y., Palrecha, A., Ermon, S., Grover, A., & Kuleshov, V. (2025). Mercury: Ultra-fast language models based on diffusion. *arXiv:2506.17298*.58  
> 426. Ye, J., Xie, Z., Zheng, L., Gao, J., Wu, Z., Jiang, X., Li, Z., & Kong, L. (2025). Dream 7B: Diffusion large language models. *arXiv:2508.15487*.294  
> 427. Team Wan, Wang, A., Ai, B., Wen, B., ... & Alibaba Cloud. (2025). Wan: Open and advanced large-scale video generative models (Wan 2.1). *arXiv:2503.20314*.421  
> 428. Wan Team, Alibaba Cloud. (2025). Wan 2.2: Mixture-of-Experts video diffusion models & TI2V-5B (wan.video/blog/wan2.2, huggingface.co/Wan-AI).172  
> 429. Wu, B., ... & Tencent Hunyuan Foundation Model Team. (2025). HunyuanVideo 1.5 technical report. *arXiv:2511.18870* (github.com/Tencent-Hunyuan/HunyuanVideo-1.5).298  
> 430. Black Forest Labs. (2025). FLUX.1 Kontext & FLUX.2: Frontier visual intelligence (bfl.ai/blog/flux-2).174  
> 431. Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., ... & Zhai, X. (2025). SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv:2502.14786* (github.com/google-research/big\_vision).212  
> 432. Assran, M., ... & Ballas, N., Rabbat, M. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. *arXiv:2506.09985*.59  
> 433. Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., ... & Meta AI. (2025). DINOv3. *arXiv:2508.10104*.371  
> 434. Xu, J., Guo, Z., He, J., Hu, H., ... & Lin, J. (2025). Qwen2.5-Omni technical report. *arXiv:2503.20215* (github.com/QwenLM/Qwen2.5-Omni).305  
> 435. Xu, J., Guo, Z., Hu, H., Chu, Y., ... & Lin, J. (2025). Qwen3-Omni technical report. *arXiv:2509.17765* (github.com/QwenLM/Qwen3-Omni).303  
> 436. Huang, A., ... & StepFun. (2025). Step-Audio: Unified understanding and generation in intelligent speech interaction. *arXiv:2502.11946*.306  
> 437. Fang, Q., Zhou, Y., Guo, S., Zhang, S., & Feng, Y. (2025). LLaMA-Omni2: LLM-based real-time spoken chatbot with autoregressive streaming speech synthesis. *ACL* (arXiv:2505.02625, github.com/ictnlp/LLaMA-Omni2).308  
> 438. Du, Z., Gao, C., ... & Ye, J. (2025). CosyVoice 3: Towards in-the-wild speech generation via scaling-up and post-training. *arXiv:2505.17589*.310  
> 439. Microsoft VibeVoice Team. (2025). VibeVoice: Continuous speech tokenizers and long-form dialogue synthesis. *arXiv:2508.19205* (github.com/microsoft/VibeVoice).173  
> 440. Kyutai Labs. (2025/2026). Continuous audio language models & Pocket TTS. *arXiv:2509.06926* (github.com/kyutai-labs/pocket-tts).315  
> 441. Mistral AI. (2025/2026). Voxtral (arXiv:2507.13264) & Voxtral Realtime (arXiv:2602.11298).316  
> 442. NVIDIA NeMo Speech Team. (2025/2026). Canary-1B-v2 & Parakeet-TDT-0.6B-v3 (arXiv:2509.14128), PersonaPlex (arXiv:2602.06053, Roy et al., github.com/NVIDIA/personaplex), NemotronLabs VoiceChat (arXiv:2609.21967, Balam et al.) & Nemotron 3.5 Transcribe; Kuzmenko, A., et al. (2026). GigaAM Multilingual (*Interspeech 2026*, arXiv:2607.10371, github.com/salute-developers/GigaAM); Hu, H., et al. (2026). Qwen3-TTS (arXiv:2601.15621) & Qwen-Audio-3.0-TTS (arXiv:2607.23938); Liao, S., et al. (2026). Fish Audio S2 (arXiv:2603.08823) & Drama 3 (arXiv:2610.18010).54  
> 443. Kimi Team (2026). Kimi K2.5 (arXiv:2602.02276), Attention Residuals (arXiv:2603.15031) & Kimi K3: Open frontier intelligence (arXiv:2607.24653); GLM-5 Team (2026). GLM-5 (arXiv:2602.15763); Gemma Team (2026). Gemma 4 (arXiv:2607.02770); NVIDIA (2026). Nemotron 3 Super (arXiv:2604.12374), Ultra (arXiv:2606.15007) & Nemotron 3.5 (arXiv:2610.38095); Alibaba Qwen (2026). Qwen3.5-Omni (arXiv:2604.15804) & Qwen3.8-27B; DeepSeek-AI (2026). DeepSeek V4 Pro; Lahoti, A., Dao, T., Gu, A., et al. (2026). Mamba-3 (arXiv:2603.15569); Hatamizadeh, A., Choi, Y., & Kautz, J. (2026). Gated DeltaNet-2 (arXiv:2605.22791); Dao-AILab (2026). FlashAttention-4 (arXiv:2603.05451); Lee, S., et al. (2026). Looped Diffusion LMs (arXiv:2605.26106, NeurIPS 2026); HaCohen, Y., et al. (2026). LTX-2 (arXiv:2601.03233) & LTX-2.5; Wang, Z., et al. (2026). DDT (CVPR 2026, arXiv:2504.05741).4  
> 444. Kumar, A., Nair, N. G., & Patel, V. M. (2027). Scale-wise VAR is secretly discrete diffusion (*WACV 2027*); Norouzi, N., et al. (2027). LVMT: Video Mask Transformer (*WACV 2027*); Fu, Y., & Gabriel, N. (2027). Bounded retrieval control-logic LLM (*AAAI/IAAI 2027*, arXiv:2611.20398); OpenReview ICLR 2027 Corpus (Periodic Weak Spots in Chunked KV-Cache Compression, Variable-Width Transformers, Matryoshka Language Model Suites, SafeBridge: Aligning Safety Across Recurrent Depths, OpenReview:LJvGaCWmFh BF16 FlashAttention-3 backward conservation).15  
> 445. Raschka, S. (2026). *Build a Reasoning Model (From Scratch)* (Manning, ISBN 978-1-63343-467-7) & *LLM Architecture Gallery* (github.com/rasbt/llm-architecture-gallery); Schmidhuber, J. (2022/2025). Annotated history of modern AI and deep learning (arXiv:2212.11279); Канал «Скрытый слой» (2026). *Обучил 6 нейросетей из разных эпох на «Анне Карениной». От перцептрона до трансформера*.116

#### **引用文献**

> 1. LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/)  
> 2. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/html/2512.24880v2](https://arxiv.org/html/2512.24880v2)  
> 3. 1 Scaling by Thinking in Continuous Space \- arXiv, [https\://arxiv.org/html/2502.05171v1](https://arxiv.org/html/2502.05171v1)  
> 4. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/pdf/2607.24653](https://arxiv.org/pdf/2607.24653)  
> 5. Rectified Flow \- UT Austin Computer Science, [https\://www\.cs.utexas.edu/\~lqiang/rectflow/html/intro.html](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html)  
> 6. Inside the LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/blog/2026/llm-architecture-gallery.html](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)  
> 7. Annotated history of modern AI and deep neural networks, [https\://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf](https://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf)  
> 8. machinelearning/docs/02\_-\_resources.md at main \- GitHub, [https\://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02\_-\_resources.md](https://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02_-_resources.md)  
> 9. GitHub \- fla-org/flash-linear-attention: Efficient implementations for, [https\://github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)  
> 10. Paper page \- DeepSeek-V3.2: Pushing the Frontier of Open Large, [https\://huggingface.co/papers/2512.02556](https://huggingface.co/papers/2512.02556)  
> 11. Qwen3.8 27B (eager) — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/qwen-3-8-27b-eager](https://inferencex.semianalysis.com/model/qwen-3-8-27b-eager)  
> 12. Qwen 3.8 27B Release: A Deep Dive \- Kie.ai, [https\://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model](https://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model)  
> 13. NVIDIA Nemotron 3: Efficient and Open Intelligence, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf)  
> 14. Kimi K3: Moonshot's 2.8T Flagship, Open Weights, 1M Context \- Morph, [https\://www\.morphllm.com/kimi-k3](https://www.morphllm.com/kimi-k3)  
> 15. Paper Digest: ICLR 2027 Top-Rated Submissions & Review Score, [https\://www\.paperdigest.org/2026/11/iclr-2027-papers-highlights/](https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/)  
> 16. Publications \- Daan de Geus, [https\://daandegeus.com/publications/](https://daandegeus.com/publications/)  
> 17. Nithin Gopalakrishnan Nair, [https\://nithin-gk.github.io/](https://nithin-gk.github.io/)  
> 18. Computer Science \- arXiv, [https\://arxiv.org/list/cs/new?skip=500](https://arxiv.org/list/cs/new?skip=500)  
> 19. Computer Science \- arXiv, [https\://www\.arxiv.org/list/cs/new?skip=875\&show=1000](https://www.arxiv.org/list/cs/new?skip=875&show=1000)  
> 20. Annotated History of Modern AI and Deep Learning, [https\://people.idsia.ch/\~juergen/deep-learning-history.html](https://people.idsia.ch/~juergen/deep-learning-history.html)  
> 21. Optimization Methods for Large-Scale Machine Learning, [https\://epubs.siam.org/doi/10.1137/16M1080173](https://epubs.siam.org/doi/10.1137/16M1080173)  
> 22. Who Invented Deep Learning?, [https\://people.idsia.ch/\~juergen/who-invented-deep-learning.html](https://people.idsia.ch/~juergen/who-invented-deep-learning.html)  
> 23. Taylor expansion of the accumulated rounding error, [https\://papers.baulab.info/papers/also/Linnainmaa-1976.pdf](https://papers.baulab.info/papers/also/Linnainmaa-1976.pdf)  
> 24. Inside Kimi K3 Technical Report \| Towards AI, [https\://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report](https://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report)  
> 25. Kalman Delta Networks: Uncertainty-aware Associative Memory, [https\://arxiv.org/pdf/2609.07816](https://arxiv.org/pdf/2609.07816)  
> 26. GitHub \- kyutai-labs/moshi: Moshi is a speech-text foundation model, [https\://github.com/kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)  
> 27. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/html/2604.12374v1](https://arxiv.org/html/2604.12374v1)  
> 28. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/html/2607.24653v2](https://arxiv.org/html/2607.24653v2)  
> 29. DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)  
> 30. Qwen/Qwen3.8-27B \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)  
> 31. [https\://www\.eigent.ai/blog/deepseek-v4-pro](https://www.eigent.ai/blog/deepseek-v4-pro)  
> 32. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/pdf/2603.15569](https://arxiv.org/pdf/2603.15569)  
> 33. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/pdf/2510.24824](https://arxiv.org/pdf/2510.24824)  
> 34. Attention Residuals \- arXiv, [https\://arxiv.org/pdf/2603.15031](https://arxiv.org/pdf/2603.15031)  
> 35. LLaDA \- Large Language Diffusion Models, [https\://ml-gsai.github.io/LLaDA-demo/](https://ml-gsai.github.io/LLaDA-demo/)  
> 36. Representation Alignment for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2410.06940](https://www.alphaxiv.org/abs/2410.06940)  
> 37. Rectified Diffusion: Straightness Is Not Your Need in Rectified Flow, [https\://arxiv.org/html/2410.07303v1](https://arxiv.org/html/2410.07303v1)  
> 38. LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation, [https\://arxiv.org/html/2606.18023v1](https://arxiv.org/html/2606.18023v1)  
> 39. GQA: Training Generalized Multi-Query Transformer Models ... \- arXiv, [https\://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)  
> 40. MAMBA-3: IMPROVED SEQUENCE MODELING USING STATE, [https\://openreview.net/pdf?id=HwCvaJOiCj](https://openreview.net/pdf?id=HwCvaJOiCj)  
> 41. Depth-adaptive Inference of Looped Language Models via ... \- arXiv, [https\://arxiv.org/pdf/2608.09444](https://arxiv.org/pdf/2608.09444)  
> 42. rkstgr/LoopLM: Implementation of "Scaling Latent Reasoning via, [https\://github.com/rkstgr/LoopLM](https://github.com/rkstgr/LoopLM)  
> 43. Running Fewer Loops Removes Refusal Behaviour in Recurrent, [https\://www\.researchgate.net/publication/415749610\_Running\_Fewer\_Loops\_Removes\_Refusal\_Behaviour\_in\_Recurrent-Depth\_Language\_Models](https://www.researchgate.net/publication/415749610_Running_Fewer_Loops_Removes_Refusal_Behaviour_in_Recurrent-Depth_Language_Models)  
> 44. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://icml.cc/virtual/2025/poster/43617](https://icml.cc/virtual/2025/poster/43617)  
> 45. TEST-TIME TRAINING DONE RIGHT \- ICLR Proceedings, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf)  
> 46. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/html/2505.17589v1](https://arxiv.org/html/2505.17589v1)  
> 47. SoundStream: An End-to-End Neural Audio Codec \- arXiv, [https\://arxiv.org/abs/2107.03312](https://arxiv.org/abs/2107.03312)  
> 48. Full-Duplex Speech-to-Speech AI Explained: Audio Tokens and, [https\://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech](https://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech)  
> 49. A Survey of Techniques to Extend the Context Length in Large, [https\://arxiv.org/html/2402.02244v2](https://arxiv.org/html/2402.02244v2)  
> 50. Chinese AI Labs: The Complete Guide to DeepSeek, Qwen, Kimi, [https\://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/](https://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/)  
> 51. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)  
> 52. [unknown\_url](http://docs.google.com/unknown_url)  
> 53. Boosting Long-Context Efficiency with DeepSeek Sparse Attention, [https\://aarnphm.xyz/thoughts/papers/DeepSeek\_V3\_2.pdf](https://aarnphm.xyz/thoughts/papers/DeepSeek_V3_2.pdf)  
> 54. Qwen-Audio-3.0-TTS: Freely Controllable and Highly Robust ... \- arXiv, [https\://arxiv.org/pdf/2607.23938](https://arxiv.org/pdf/2607.23938)  
> 55. Fish Audio S2 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2603.08823](https://www.alphaxiv.org/abs/2603.08823)  
> 56. Looped Uniform Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2610.30066](https://arxiv.org/pdf/2610.30066)  
> 57. Diffusion Language Models: LLaDA, Masked Discrete Diffusion, [https\://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/](https://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/)  
> 58. arXiv:2506.17298v1 \[cs.CL\] 17 Jun 2025, [https\://arxiv.org/pdf/2506.17298](https://arxiv.org/pdf/2506.17298)  
> 59. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/html/2506.09985v1](https://arxiv.org/html/2506.09985v1)  
> 60. Revisiting Feature Prediction for Learning Visual Representations, [https\://arxiv.org/abs/2404.08471](https://arxiv.org/abs/2404.08471)  
> 61. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/pdf/2512.24880](https://arxiv.org/pdf/2512.24880)  
> 62. EFFICIENTLY MODELING LONG SEQUENCES WITH, [https\://openreview.net/pdf?id=uYLFoz1vlAC](https://openreview.net/pdf?id=uYLFoz1vlAC)  
> 63. (PDF) Qwen3-TTS Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/400002843\_Qwen3-TTS\_Technical\_Report](https://www.researchgate.net/publication/400002843_Qwen3-TTS_Technical_Report)  
> 64. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/pdf/2404.19737](https://arxiv.org/pdf/2404.19737)  
> 65. Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/pdf/2502.16982](https://arxiv.org/pdf/2502.16982)  
> 66. Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/html/2507.20534?ref=nextomoro.com](https://arxiv.org/html/2507.20534?ref=nextomoro.com)  
> 67. \[2603.15031\] Attention Residuals \- arXiv, [https\://arxiv.org/abs/2603.15031](https://arxiv.org/abs/2603.15031)  
> 68. personaplex: voice and role control for full duplex conversational, [https\://www\.rivista.ai/wp-content/uploads/2026/01/personaplex\_preprint.pdf](https://www.rivista.ai/wp-content/uploads/2026/01/personaplex_preprint.pdf)  
> 69. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/pdf/2609.21967](https://arxiv.org/pdf/2609.21967)  
> 70. Moshi: a speech-text foundation model for real-time dialogue, [https\://www\.researchgate.net/publication/384563750\_Moshi\_a\_speech-text\_foundation\_model\_for\_real-time\_dialogue](https://www.researchgate.net/publication/384563750_Moshi_a_speech-text_foundation_model_for_real-time_dialogue)  
> 71. Qwen2.5-Omni Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2503.20215](https://www.alphaxiv.org/abs/2503.20215)  
> 72. roformer: enhanced transformer with rotary position embedding, [https\://zhanggroup.org/teaching/literature/Su\_2022\_RoFormer.pdf](https://zhanggroup.org/teaching/literature/Su_2022_RoFormer.pdf)  
> 73. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/pdf/2607.02770](https://arxiv.org/pdf/2607.02770)  
> 74. HunyuanVideo: A Systematic Framework For Large Video ... \- arXiv, [https\://arxiv.org/html/2412.03603v1](https://arxiv.org/html/2412.03603v1)  
> 75. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf](https://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf)  
> 76. Optimizing Native Sparse Attention with Latent Attention and Local, [https\://arxiv.org/html/2511.00819v1](https://arxiv.org/html/2511.00819v1)  
> 77. Scaling Latent Reasoning via Looped Language Models, [https\://www\.farez.ai/papers/looped-language-models/](https://www.farez.ai/papers/looped-language-models/)  
> 78. Improving the Training of Rectified Flows \- arXiv, [https\://arxiv.org/html/2405.20320v1](https://arxiv.org/html/2405.20320v1)  
> 79. Efficient Sequence Transduction by Jointly Predicting Tokens and, [https\://huggingface.co/papers/2304.06795](https://huggingface.co/papers/2304.06795)  
> 80. arXiv:2409.05601v1 \[eess.AS\] 9 Sep 2024, [https\://arxiv.org/pdf/2409.05601?](https://arxiv.org/pdf/2409.05601)  
> 81. Parakeet TDT vs. Whisper on Apple Silicon \- Lapis, [https\://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon](https://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon)  
> 82. The Perceptron Convergence Theorem \| by dilli\_hangrae \- Medium, [https\://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334](https://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334)  
> 83. Novikoff 's Proof for Perceptron Convergence \- Math Stack Exchange, [https\://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence](https://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence)  
> 84. The Perceptron as a prototype for machine learning theory., [https\://archives.argmin.net/2021/11/04/perceptron/](https://archives.argmin.net/2021/11/04/perceptron/)  
> 85. Visual Feature Extraction by a Multilayered Network of Analog, [https\://www\.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3](https://www.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3)  
> 86. Neocognitron \- Wikipedia, [https\://en.wikipedia.org/wiki/Neocognitron](https://en.wikipedia.org/wiki/Neocognitron)  
> 87. The neocognitron (October 1979–April 1980\) \- The History of AI, [https\://thehistoryofai.com/en/timeline/papers?milestone=neocognitron\&pdf=schmidhuber-2022-historia](https://thehistoryofai.com/en/timeline/papers?milestone=neocognitron&pdf=schmidhuber-2022-historia)  
> 88. Neural Networks for Pattern Recognition, [https\://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf](https://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf)  
> 89. 30 years of adaptive neural networks \- Information Systems Laboratory, [https\://www-isl.stanford.edu/\~widrow/papers/j199030years.pdf](https://www-isl.stanford.edu/~widrow/papers/j199030years.pdf)  
> 90. UNIVERSITÉ DU QUÉBEC À RIMOUSKI \- UQAR, [https\://semaphore.uqar.ca/id/eprint/3305/1/Samira\_Mohammadi\_mars2025.pdf](https://semaphore.uqar.ca/id/eprint/3305/1/Samira_Mohammadi_mars2025.pdf)  
> 91. Neural Nets \| Quarterly Reviews of Biophysics \| Cambridge Core, [https\://www\.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC](https://www.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC)  
> 92. On Convergence proofs for perceptrons, [https\://cs.uwaterloo.ca/\~y328yu/classics/novikoff.pdf](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf)  
> 93. Exploration 2.4: Perceptron Convergence Theorem and Proof, [https\://web.engr.oregonstate.edu/\~huanlian/teaching/ML/2024fall/unit2/convergence.html](https://web.engr.oregonstate.edu/~huanlian/teaching/ML/2024fall/unit2/convergence.html)  
> 94. The Perceptron Mistake Bound, [https\://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf](https://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf)  
> 95. Perceptrons, [https\://academicweb.nd.edu/\~dchiang/teaching/tonn/2024/chapter2.pdf](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter2.pdf)  
> 96. GitHub \- ishandutta2007/Awesome-Neocognitron, [https\://github.com/ishandutta2007/Awesome-Neocognitron](https://github.com/ishandutta2007/Awesome-Neocognitron)  
> 97. Early History of Support Vector Machines \- ResearchGate, [https\://www\.researchgate.net/publication/297645312\_Early\_History\_of\_Support\_Vector\_Machines](https://www.researchgate.net/publication/297645312_Early_History_of_Support_Vector_Machines)  
> 98. Master's Thesis \- LUTPub, [https\://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo\_lunttila\_jenni.pdf?sequence=1\&isAllowed=y](https://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo_lunttila_jenni.pdf?sequence=1&isAllowed=y)  
> 99. Support Vector Method for Novelty Detection, [http\://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf](http://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf)  
> 100. by James Martens A thesis submitted in conformity with ... \- toronto.edu, [https\://www\.cs.toronto.edu/\~jmartens/docs/thesis\_phd\_martens.pdf](https://www.cs.toronto.edu/~jmartens/docs/thesis_phd_martens.pdf)  
> 101. Optimization of Fast Deep Learning Models for Audio Analysis and, [https\://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf](https://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf)  
> 102. Deep Learning Architectures \- A Mathematical Approach \[1, [https\://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html](https://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html)  
> 103. On pattern classification algorithms introduction and survey \- SciSpace, [https\://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf](https://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf)  
> 104. Deep learning in neural networks: An overview, [https\://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf)  
> 105. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/pdf/2108.11336](https://arxiv.org/pdf/2108.11336)  
> 106. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/html/2108.11336v2](https://arxiv.org/html/2108.11336v2)  
> 107. A Theory of Pattern Recognition \- J-Stage, [https\://www\.jstage.jst.go.jp/article/sicejl1962/7/3/7\_3\_180/\_article/-char/en](https://www.jstage.jst.go.jp/article/sicejl1962/7/3/7_3_180/_article/-char/en)  
> 108. Residual Networks, Neural Differential Equations and Transformers, [https\://hal.science/tel-04955468v1/file/Manuscript\_HAL.pdf](https://hal.science/tel-04955468v1/file/Manuscript_HAL.pdf)  
> 109. SELF-ORGANIZING NEURAL NETWORKS FOR STABLE, [https\://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf](https://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf)  
> 110. Neural Network Models for Pattern Recognition and Associative, [https\://papers.baulab.info/papers/also/Carpenter-1991.pdf](https://papers.baulab.info/papers/also/Carpenter-1991.pdf)  
> 111. Visual Feature Extraction by a Multilayered Network of Analog, [https\://colab.ws/articles/10.1109%2FTSSC.1969.300225](https://colab.ws/articles/10.1109%2FTSSC.1969.300225)  
> 112. Neural network (machine learning) \- Wikipedia, [https\://en.wikipedia.org/wiki/Neural\_network\_(machine\_learning)](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\))  
> 113. Seppo Linnainmaa \- Wikipedia, la enciclopedia libre, [https\://es.wikipedia.org/wiki/Seppo\_Linnainmaa](https://es.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 114. Taylor expansion of the accumulated rounding error, [https\://www\.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782](https://www.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782)  
> 115. History of artificial neural networks \- Wikipedia, [https\://en.wikipedia.org/wiki/History\_of\_artificial\_neural\_networks](https://en.wikipedia.org/wiki/History_of_artificial_neural_networks)  
> 116. Modern Artificial Intelligence in the 1970s \- Bryant McGill \- Substack, [https\://bryantmcgill.substack.com/p/modern-artificial-intelligence-in](https://bryantmcgill.substack.com/p/modern-artificial-intelligence-in)  
> 117. devoted to the Group Method of Data Handling \- GMDH, [http\://www\.gmdh.net/articles/rus/list.pdf](http://www.gmdh.net/articles/rus/list.pdf)  
> 118. Deep Learning in Neural Networks: An Overview Technical Report, [https\://arxiv.org/html/1404.7828v4](https://arxiv.org/html/1404.7828v4)  
> 119. excitatory and inhibitory interactions in localized populations, [https\://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf](https://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf)  
> 120. Excitatory and inhibitory interactions in localized populations of, [https\://www\.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1](https://www.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1)  
> 121. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/](https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/)  
> 122. Perceptron PDF \| PDF \| Red neuronal artificial \- Scribd, [https\://es.scribd.com/document/96839153/Perceptron-pdf](https://es.scribd.com/document/96839153/Perceptron-pdf)  
> 123. Eine Einführung \- Literaturverzeichnis \- Neuronale Netze, [https\://www\.neuronalesnetz.de/literaturverzeichnis.html](https://www.neuronalesnetz.de/literaturverzeichnis.html)  
> 124. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0](https://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0)  
> 125. Hugh R. Wilson \| alphaXiv, [https\://www\.alphaxiv.org/@hugh-r-wilson](https://www.alphaxiv.org/@hugh-r-wilson)  
> 126. Spiking Neuron Models \- Laboratory of Computational Neuroscience, [https\://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf](https://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf)  
> 127. Analytic study of the memory storage capacity of a neural network, [https\://www\.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e](https://www.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e)  
> 128. Demystifying Deep Learning \[1 ed.\] 9781394205608 \- dokumen.pub, [https\://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html](https://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html)  
> 129. Neocognitron: A self-organizing neural network model for a, [https\://www\.rctn.org/bruno/public/papers/Fukushima1980.pdf](https://www.rctn.org/bruno/public/papers/Fukushima1980.pdf)  
> 130. 过程神经元网络的若干理论问题, [http\://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file\_1562050542944.pdf](http://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file_1562050542944.pdf)  
> 131. Seppo Linnainmaa \- Wikipedia, [https\://en.wikipedia.org/wiki/Seppo\_Linnainmaa](https://en.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 132. Ring Attention with Blockwise Transformers for Near-Infinite Context., [https\://arxiv.org/pdf/2310.01889](https://arxiv.org/pdf/2310.01889)  
> 133. artificial general intelligence systems challenges \- ResearchGate, [https\://www\.researchgate.net/publication/370818366\_ARTIFICIAL\_GENERAL\_INTELLIGENCE\_SYSTEMS\_CHALLENGES](https://www.researchgate.net/publication/370818366_ARTIFICIAL_GENERAL_INTELLIGENCE_SYSTEMS_CHALLENGES)  
> 134. Neural Networks and Statistical Learning \[2nd ed. 2019\] 978-1-4471, [https\://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html](https://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html)  
> 135. International Joint Conference on Neural Networks ... \- Gwern.net, [https\://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf](https://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf)  
> 136. The eigenvalues of a deterministic neural net \- ScienceDirect \- DOI, [https\://doi.org/10.1016/0025-5564(81)90003-1](https://doi.org/10.1016/0025-5564\(81\)90003-1)  
> 137. Active Filtering: A Predictive Function of Recurrent Circuits of, [https\://www\.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true](https://www.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true)  
> 138. Neocognitron \- Scholarpedia, [http\://www\.scholarpedia.org/article/Neocognitron](http://www.scholarpedia.org/article/Neocognitron)  
> 139. a self organizing neural network model for a mechanism of pattern, [https\://pubmed.ncbi.nlm.nih.gov/7370364/](https://pubmed.ncbi.nlm.nih.gov/7370364/)  
> 140. Neural associative memories and sparse coding \- MIT, [https\://www\.mit.edu/\~9.54/fall14/Classes/class07/Palm.pdf](https://www.mit.edu/~9.54/fall14/Classes/class07/Palm.pdf)  
> 141. Lagrangian Density Space-Time Deep Neural Network Topology, [https\://arxiv.org/pdf/2207.12209](https://arxiv.org/pdf/2207.12209)  
> 142. A Connection Between Score Matching and Denoising Autoencoders, [https\://portal.mardi4nfdi.de/wiki/A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://portal.mardi4nfdi.de/wiki/A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 143. 「量子(68)アニーリングの基礎」の参考文献の参考文献 \- Qiita, [https\://qiita.com/kaizen\_nagoya/items/2b2fe08b5824c6c3c68d](https://qiita.com/kaizen_nagoya/items/2b2fe08b5824c6c3c68d)  
> 144. Untitled \- IIIA-CSIC, [https\://www\.iiia.csic.es/\~raquel.ros/publications/2024\_CCIA\_Sanz\_Proceedings.pdf](https://www.iiia.csic.es/~raquel.ros/publications/2024_CCIA_Sanz_Proceedings.pdf)  
> 145. Proceedings of Abstracts – ICRAMCS 2026 \- Sciencesconf.org, [https\://icramcs2026.sciencesconf.org/data/Proceedings\_Abstracts\_ICRAMCS\_2026.pdf](https://icramcs2026.sciencesconf.org/data/Proceedings_Abstracts_ICRAMCS_2026.pdf)  
> 146. \[PDF\] Learning Disjunction of Conjunctions \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad](https://www.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad)  
> 147. Connectionist Learning Procedures \- University of Toronto, [https\://www\.cs.toronto.edu/\~hinton/absps/clp.pdf](https://www.cs.toronto.edu/~hinton/absps/clp.pdf)  
> 148. The Lagrangian Brain:A Constraint Mechanics of Mind and Machine, [https\://arxiv.org/html/2611.10737v1](https://arxiv.org/html/2611.10737v1)  
> 149. Important papers in the history of artificial intelligence \- GitHub, [https\://github.com/beamlab-hsph/journalclub](https://github.com/beamlab-hsph/journalclub)  
> 150. Scaling Relationships in Back-Propagation Learning \- Wolfram, [https\://content.wolfram.com/sites/13/2018/02/01-2-7.pdf](https://content.wolfram.com/sites/13/2018/02/01-2-7.pdf)  
> 151. DOCUMENT RESUME TM 011 451 Hinton, Geoffrey E ... \- ERIC, [https\://files.eric.ed.gov/fulltext/ED294889.pdf](https://files.eric.ed.gov/fulltext/ED294889.pdf)  
> 152. A Technical Review of Quantum Computing Use-Cases for Finance, [https\://www\.preprints.org/manuscript/202511.1802](https://www.preprints.org/manuscript/202511.1802)  
> 153. Numerical methods for large-scale minimization \- ECMWF, [https\://www\.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization\_0.pdf](https://www.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization_0.pdf)  
> 154. Systematic Generalization in Connectionist Models \- Róbert Csordás, [https\://robertcsordas.github.io/data/thesis.pdf](https://robertcsordas.github.io/data/thesis.pdf)  
> 155. Understanding Artificial Neural Networks \| PDF \| Deep Learning, [https\://www\.scribd.com/document/817384772/Neural-network-machine-learning](https://www.scribd.com/document/817384772/Neural-network-machine-learning)  
> 156. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v2](https://arxiv.org/html/2607.02770v2)  
> 157. Allocating Recurrent Compute in Looped Language Models, [https\://www\.researchgate.net/publication/412820914\_Allocating\_Recurrent\_Compute\_in\_Looped\_Language\_Models](https://www.researchgate.net/publication/412820914_Allocating_Recurrent_Compute_in_Looped_Language_Models)  
> 158. Fish Audio S2 Technical Report \- arXiv, [https\://arxiv.org/html/2603.08823v1](https://arxiv.org/html/2603.08823v1)  
> 159. Optimization Methods for Large-Scale Machine Learning \- arXiv, [https\://arxiv.org/pdf/1606.04838v1.pdf?source=post\_page---------------------------](https://arxiv.org/pdf/1606.04838v1.pdf?source=post_page---------------------------)  
> 160. \[PDF\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702](https://www.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702)  
> 161. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.researchgate.net/publication/51050318\_A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://www.researchgate.net/publication/51050318_A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 162. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0](https://www.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0)  
> 163. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.iro.umontreal.ca/\~vincentp/Publications/smdae\_techreport.pdf](https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf)  
> 164. \[N\] New book by Bishop: Deep Learning Foundations and Concepts, [https\://www\.reddit.com/r/MachineLearning/comments/18pp37w/n\_new\_book\_by\_bishop\_deep\_learning\_foundations/](https://www.reddit.com/r/MachineLearning/comments/18pp37w/n_new_book_by_bishop_deep_learning_foundations/)  
> 165. A connection between Score Matching and Denoising Autoencoders, [https\://citeseerx.ist.psu.edu/document?repid=rep1\&type=pdf\&doi=00832729e722d619a8508190ee538ba0dd245946](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=00832729e722d619a8508190ee538ba0dd245946)  
> 166. Score Matching and Denoising Autoencoders: A Connection, [https\://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/](https://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/)  
> 167. ImageNet Classification with Deep Convolutional Neural Networks, [https\://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd](https://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd)  
> 168. SOAP: Improving and Stabilizing Shampoo using Adam \- arXiv, [https\://arxiv.org/html/2409.11321v1](https://arxiv.org/html/2409.11321v1)  
> 169. SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.researchgate.net/publication/384085944\_SOAP\_Improving\_and\_Stabilizing\_Shampoo\_using\_Adam](https://www.researchgate.net/publication/384085944_SOAP_Improving_and_Stabilizing_Shampoo_using_Adam)  
> 170. Label-Looping: Highly Efficient Decoding for Transducers \- arXiv, [https\://arxiv.org/html/2406.06220v1](https://arxiv.org/html/2406.06220v1)  
> 171. FastConformer, explained \| Quran Lab, [https\://fastconformer.com/](https://fastconformer.com/)  
> 172. Wan2.2 \- Wan AI: Leading AI Video Generation Model, [https\://wan.video/blog/wan2.2](https://wan.video/blog/wan2.2)  
> 173. VibeVoice Technical Report \- arXiv, [https\://arxiv.org/html/2508.19205v1](https://arxiv.org/html/2508.19205v1)  
> 174. FLUX.2 latent-space representation comparison \- Black Forest Labs, [https\://bfl.ai/research/representation-comparison](https://bfl.ai/research/representation-comparison)  
> 175. RWKV (pronounced RwaKuv) is an RNN with great LLM ... \- GitHub, [https\://github.com/blinkdl/rwkv-lm](https://github.com/blinkdl/rwkv-lm)  
> 176. Comparative Analysis of ImageNet Pre-Trained Deep Learning, [https\://arxiv.org/pdf/2402.07595](https://arxiv.org/pdf/2402.07595)  
> 177. Daily Papers \- Hugging Face, [https\://huggingface.co/papers?q=32-layer%20ResNet](https://huggingface.co/papers?q=32-layer+ResNet)  
> 178. High-Performance Large-Scale Image Recognition Without ... \- arXiv, [https\://arxiv.org/pdf/2102.06171](https://arxiv.org/pdf/2102.06171)  
> 179. High-Resolution Image Synthesis With Latent Diffusion Models, [https\://openaccess.thecvf.com/content/CVPR2022/papers/Rombach\_High-Resolution\_Image\_Synthesis\_With\_Latent\_Diffusion\_Models\_CVPR\_2022\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf)  
> 180. Model Zoo — FiftyOne Docs, [https\://docs.voxel51.com/model\_zoo/](https://docs.voxel51.com/model_zoo/)  
> 181. Foundations of Deep Learning \- Penn State, [https\://www\.cse.psu.edu/\~mzm616/courses/cse580/slides/cse580\_syllabus\_spring2025.pdf](https://www.cse.psu.edu/~mzm616/courses/cse580/slides/cse580_syllabus_spring2025.pdf)  
> 182. TRANSFORMERS AS IN-CONTEXT SAMPLERS \- OpenReview, [https\://openreview.net/pdf?id=Ga6UG3NWAE](https://openreview.net/pdf?id=Ga6UG3NWAE)  
> 183. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/html/2503.13427v1](https://arxiv.org/html/2503.13427v1)  
> 184. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)  
> 185. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/html/2610.18010v1](https://arxiv.org/html/2610.18010v1)  
> 186. arXiv:2412.13663v2 \[cs.CL\] 19 Dec 2024, [https\://arxiv.org/pdf/2412.13663](https://arxiv.org/pdf/2412.13663)  
> 187. Research Library \| RecurrentDepth.org, [https\://recurrentdepth.org/research](https://recurrentdepth.org/research)  
> 188. Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2605.26106](https://arxiv.org/pdf/2605.26106)  
> 189. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/html/2510.24824v1](https://arxiv.org/html/2510.24824v1)  
> 190. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4](https://www.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4)  
> 191. Recent Advances in Speech Language Models: A Survey, [https\://aclanthology.org/2025.acl-long.682.pdf](https://aclanthology.org/2025.acl-long.682.pdf)  
> 192. Soap: Improving and stabilizing shampoo using adam. \- arXiv, [https\://arxiv.org/pdf/2409.11321](https://arxiv.org/pdf/2409.11321)  
> 193. nvidia/canary-1b-v2 · Hugging Face, [https\://huggingface.co/nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)  
> 194. LoopFold: Parallelizing Recurrent Depth in Looped Transformers, [https\://arxiv.org/html/2610.35556v1](https://arxiv.org/html/2610.35556v1)  
> 195. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \| alphaXiv, [https\://www\.alphaxiv.org/abs/2503.13427](https://www.alphaxiv.org/abs/2503.13427)  
> 196. LLM Architecture in 2026: What You Need to Know with Sebastian, [https\://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875](https://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875)  
> 197. rasbt/llm-architecture-gallery \- GitHub, [https\://github.com/rasbt/llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery)  
> 198. A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long, [https\://www\.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314](https://www.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314)  
> 199. TabiBERT:A Large-Scale ModernBERT Foundation Model and A, [https\://arxiv.org/html/2512.23065v2](https://arxiv.org/html/2512.23065v2)  
> 200. Kimi K2 Explained: Agentic Architecture & MCP Integration \- Cirra AI, [https\://cirra.ai/articles/kimi-k2-agentic-llm-mcp](https://cirra.ai/articles/kimi-k2-agentic-llm-mcp)  
> 201. when diffusion recommenders stop sampling: preserving generative di, [https\://arxiv.org/pdf/2610.36954](https://arxiv.org/pdf/2610.36954)  
> 202. arXiv:2003.10580v4 \[cs.LG\] 1 Mar 2021, [https\://arxiv.org/pdf/2003.10580](https://arxiv.org/pdf/2003.10580)  
> 203. Convolution-augmented Transformer for Speech Recognition \- arXiv, [https\://arxiv.org/abs/2005.08100](https://arxiv.org/abs/2005.08100)  
> 204. Convolution-augmented Transformer for Speech Recognition \- GptGet, [https\://gptget.net/papers/2005.08100?lang=en](https://gptget.net/papers/2005.08100?lang=en)  
> 205. Audio Representation Learning and Downstream Task Modeling, [https\://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf](https://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf)  
> 206. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with ... \- arXiv, [https\://arxiv.org/pdf/2505.02625](https://arxiv.org/pdf/2505.02625)  
> 207. raminmh/l-state-spaces: Sequence Modeling with Structured State, [https\://github.com/raminmh/l-state-spaces](https://github.com/raminmh/l-state-spaces)  
> 208. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)  
> 209. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.researchgate.net/publication/351019664\_RoFormer\_Enhanced\_Transformer\_with\_Rotary\_Position\_Embedding](https://www.researchgate.net/publication/351019664_RoFormer_Enhanced_Transformer_with_Rotary_Position_Embedding)  
> 210. LoRA: Low-Rank Adaptation of Large Language Models \- arXiv, [https\://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)  
> 211. ON MULTI-TOKEN PREDICTION FOR EFFICIENT LLM INFERENCE, [https\://openreview.net/pdf?id=gKInyC9nlQ](https://openreview.net/pdf?id=gKInyC9nlQ)  
> 212. SigLIP 2: Enhanced Multilingual Encoders \| PDF \- Scribd, [https\://www\.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features](https://www.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features)  
> 213. DINOv3 Guide: Train Meta's Self-Supervised Vision Model \- Roboflow, [https\://roboflow.com/blog/train-dinov3](https://roboflow.com/blog/train-dinov3)  
> 214. PABLO GOMEZ ARENILLAS \| Procesado Avanzado de Señales y, [https\://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/](https://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/)  
> 215. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://arxiv.org/abs/2111.00396](https://arxiv.org/abs/2111.00396)  
> 216. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://research.rudrite.com/s4](https://research.rudrite.com/s4)  
> 217. Conditional Variational Autoencoder with Adversarial Learning for, [https\://arxiv.org/abs/2106.06103](https://arxiv.org/abs/2106.06103)  
> 218. Qwen3-TTS Technical Report \- Scilit, [https\://www\.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee](https://www.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee)  
> 219. Decoupled Diffusion Transformer for Enhanced Image Generation, [https\://www\.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363](https://www.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363)  
> 220. High-Resolution Image Synthesis with Latent Diffusion Models \- arXiv, [https\://arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)  
> 221. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://research.rudrite.com/latent-diffusion](https://research.rudrite.com/latent-diffusion)  
> 222. Language Models Can Control Their Own Attention \- arXiv, [https\://arxiv.org/html/2609.02737v1](https://arxiv.org/html/2609.02737v1)  
> 223. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design ... \- arXiv, [https\://arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)  
> 224. LEARNING TO COPY, LEARNING TO DEPEND \- OpenReview, [https\://openreview.net/pdf?id=wTZ679dxjO](https://openreview.net/pdf?id=wTZ679dxjO)  
> 225. Elucidating the Design Space of Diffusion-Based Generative Models, [https\://arxiv.org/abs/2206.00364](https://arxiv.org/abs/2206.00364)  
> 226. Learning to Generate and Transfer Data with Rectified Flow \- arXiv, [https\://arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)  
> 227. Representation Entanglement for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2507.01467](https://www.alphaxiv.org/abs/2507.01467)  
> 228. A U-Shaped Transformer for Efficient End-to-End Pixel Diffusion \- arXiv, [https\://arxiv.org/html/2606.27760v1](https://arxiv.org/html/2606.27760v1)  
> 229. Canary-1B-v2 & Parakeet-TDT-0.6B-v3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2509.14128](https://www.alphaxiv.org/abs/2509.14128)  
> 230. WHISPER LARGE V3 Speech Recognition Model \- Local AI Master, [https\://localaimaster.com/models/whisper-large-v3](https://localaimaster.com/models/whisper-large-v3)  
> 231. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/html/2404.19737](https://arxiv.org/html/2404.19737)  
> 232. Hybrid Latent Attention for Looped Language Models \- ResearchGate, [https\://www\.researchgate.net/publication/415321441\_Hybrid\_Latent\_Attention\_for\_Looped\_Language\_Models](https://www.researchgate.net/publication/415321441_Hybrid_Latent_Attention_for_Looped_Language_Models)  
> 233. Ring Attention with Blockwise Transformers for Near-Infinite Context, [https\://arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889)  
> 234. Moshi: a speech-text foundation model for real-time dialogue, [https\://research.rudrite.com/moshi](https://research.rudrite.com/moshi)  
> 235. Direct Preference Optimization: Your Language Model is Secretly a, [https\://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)  
> 236. EmbeddingRWKV: State-Centric Retrieval with Reusable States, [https\://arxiv.org/html/2601.07861v1](https://arxiv.org/html/2601.07861v1)  
> 237. BRIDGING TRANSFORMERS AND RWKV: TOWARDS EFFICIENT, [https\://openreview.net/pdf?id=kmNqnwA4aV](https://openreview.net/pdf?id=kmNqnwA4aV)  
> 238. paperwave/mamba-3: Mamba SSM architecture \- GitHub, [https\://github.com/paperwave/mamba-3](https://github.com/paperwave/mamba-3)  
> 239. SigLIP 2: Multilingual Vision-Language Encoders with Improved, [https\://arxiv.org/pdf/2502.14786?](https://arxiv.org/pdf/2502.14786)  
> 240. LLaMA-Omni: Seamless Speech Interaction with Large Language, [https\://www\.researchgate.net/publication/383918535\_LLaMA-Omni\_Seamless\_Speech\_Interaction\_with\_Large\_Language\_Models](https://www.researchgate.net/publication/383918535_LLaMA-Omni_Seamless_Speech_Interaction_with_Large_Language_Models)  
> 241. Deep Learning – Foundations and Concepts (Chris Bishop), [https\://news.ycombinator.com/item?id=38605453](https://news.ycombinator.com/item?id=38605453)  
> 242. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://www\.researchgate.net/publication/389091440\_Native\_Sparse\_Attention\_Hardware-Aligned\_and\_Natively\_Trainable\_Sparse\_Attention](https://www.researchgate.net/publication/389091440_Native_Sparse_Attention_Hardware-Aligned_and_Natively_Trainable_Sparse_Attention)  
> 243. \[2412.19437\] DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)  
> 244. DeepSeek-V3 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.19437](https://www.alphaxiv.org/abs/2412.19437)  
> 245. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)  
> 246. Hyperloop Transformers \- arXiv, [https\://arxiv.org/html/2604.21254v1](https://arxiv.org/html/2604.21254v1)  
> 247. Qwen3 Technical Report \- arXiv, [https\://arxiv.org/html/2505.09388v1](https://arxiv.org/html/2505.09388v1)  
> 248. 1 Introduction \- arXiv, [https\://arxiv.org/html/2610.00232v1](https://arxiv.org/html/2610.00232v1)  
> 249. RWKV Language Model, [https\://wiki.rwkv.com/](https://wiki.rwkv.com/)  
> 250. \[2409.19606\] Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2409.19606](https://arxiv.org/abs/2409.19606)  
> 251. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://arxiv.org/abs/2407.04620](https://arxiv.org/abs/2407.04620)  
> 252. (PDF) FlashAttention-3: Fast and Accurate Attention with Asynchrony, [https\://www\.researchgate.net/publication/382178162\_FlashAttention-3\_Fast\_and\_Accurate\_Attention\_with\_Asynchrony\_and\_Low-precision](https://www.researchgate.net/publication/382178162_FlashAttention-3_Fast_and_Accurate_Attention_with_Asynchrony_and_Low-precision)  
> 253. Scaling Rectified Flow Transformers for High-Resolution Image, [https\://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)  
> 254. 视频与世界模型· 一个产品经理的观察笔记, [https\://www\.yukipeng.com/research/video-model-survey-reader.html](https://www.yukipeng.com/research/video-model-survey-reader.html)  
> 255. \[2408.06072\] CogVideoX: Text-to-Video Diffusion Models with An, [https\://arxiv.org/abs/2408.06072](https://arxiv.org/abs/2408.06072)  
> 256. A Systematic Framework For Large Video Generative Models \- arXiv, [https\://arxiv.org/abs/2412.03603](https://arxiv.org/abs/2412.03603)  
> 257. HunyuanVideo: A Systematic Framework For Large Video ... \- GitHub, [https\://github.com/Tencent-Hunyuan/HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)  
> 258. GitHub \- Lightricks/LTX-Video: Official repository for LTX-Video, [https\://github.com/Lightricks/ltx-video](https://github.com/Lightricks/ltx-video)  
> 259. LTX-Video : Realtime Video Latent Diffusion \| LTX Research, [https\://ltx.io/publications/ltx-video-realtime-video-latent-diffusion](https://ltx.io/publications/ltx-video-realtime-video-latent-diffusion)  
> 260. Training Diffusion Transformers Is Easier Than You Think, [https\://www\.researchgate.net/publication/384770224\_Representation\_Alignment\_for\_Generation\_Training\_Diffusion\_Transformers\_Is\_Easier\_Than\_You\_Think](https://www.researchgate.net/publication/384770224_Representation_Alignment_for_Generation_Training_Diffusion_Transformers_Is_Easier_Than_You_Think)  
> 261. Looped Diffusion Language Models (NeurIPS 2026\) \- scime atlas, [https\://atlas.scime.ai/paper/95446/looped-diffusion-language-models](https://atlas.scime.ai/paper/95446/looped-diffusion-language-models)  
> 262. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://arxiv.org/abs/2412.13663](https://arxiv.org/abs/2412.13663)  
> 263. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/html/2407.04051v1](https://arxiv.org/html/2407.04051v1)  
> 264. VoiceAssistant-Eval: Benchmarking AI Assistants ... \- OpenReview, [https\://openreview.net/attachment?id=PLWFoRWVci\&name=pdf](https://openreview.net/attachment?id=PLWFoRWVci&name=pdf)  
> 265. Fish-Speech: Leveraging Large Language Models for Advanced, [https\://www\.researchgate.net/publication/385529582\_Fish-Speech\_Leveraging\_Large\_Language\_Models\_for\_Advanced\_Multilingual\_Text-to-Speech\_Synthesis](https://www.researchgate.net/publication/385529582_Fish-Speech_Leveraging_Large_Language_Models_for_Advanced_Multilingual_Text-to-Speech_Synthesis)  
> 266. Ready to Read Deep Learning Foundations and Concepts \- Scribd, [https\://www\.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts](https://www.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts)  
> 267. Machine Learning and Data Science Experts to Follow \- Engatica, [https\://engatica.com/blog/machine-learning-experts-to-follow/](https://engatica.com/blog/machine-learning-experts-to-follow/)  
> 268. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via, [https\://www\.beri.net/learning/deepseek-r1-paper](https://www.beri.net/learning/deepseek-r1-paper)  
> 269. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs ... \- arXiv, [https\://arxiv.org/html/2501.12948v1](https://arxiv.org/html/2501.12948v1)  
> 270. DeepSeek R1 Just Got Eyes with Fireworks Document Inlining, [https\://fireworks.ai/blog/deepseek-r1-got-eyes](https://fireworks.ai/blog/deepseek-r1-got-eyes)  
> 271. AI-Knowledge/sources/frontier-reasoning/md/deepseek-r1 ... \- GitHub, [https\://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md](https://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md)  
> 272. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://aclanthology.org/2025.acl-long.1126.pdf](https://aclanthology.org/2025.acl-long.1126.pdf)  
> 273. Foreign Sparse Attention: Effective Distillation into ... \- OpenReview, [https\://openreview.net/pdf?id=SUupmv3fn4](https://openreview.net/pdf?id=SUupmv3fn4)  
> 274. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)  
> 275. deepseek-ai/DeepSeek-V3.2 \- Hugging Face, [https\://huggingface.co/deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)  
> 276. \[2502.16982\] Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/abs/2502.16982](https://arxiv.org/abs/2502.16982)  
> 277. Kimi K2 is the large language model series developed by Moonshot, [https\://github.com/moonshotai/kimi-k2](https://github.com/moonshotai/kimi-k2)  
> 278. Kimi Linear: An Attention Architecture That Outperforms Full Attention, [https\://www\.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis](https://www.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis)  
> 279. Qwen3 · LLM Wiki, [https\://vivarium.sh/wiki/wiki/Qwen3.html](https://vivarium.sh/wiki/wiki/Qwen3.html)  
> 280. The Llama 4 herd: The beginning of a new era of natively ... \- Meta AI, [https\://ai.meta.com/blog/llama-4-multimodal-intelligence/](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)  
> 281. Llama 4 Scout / Maverick — Base / pretrained models \- AI Potluck, [https\://www\.aipotluck.org/product/llama](https://www.aipotluck.org/product/llama)  
> 282. GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models, [https\://arxiv.org/html/2508.06471v1](https://arxiv.org/html/2508.06471v1)  
> 283. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2512.20848](https://arxiv.org/abs/2512.20848)  
> 284. Report 02 · Scaling up Test-Time Compute with Latent Reasoning, [https\://github.com/asimfish/awesome\_loop\_transformer/blob/main/reports/en/02\_recurrent\_depth\_huginn.md](https://github.com/asimfish/awesome_loop_transformer/blob/main/reports/en/02_recurrent_depth_huginn.md)  
> 285. What Is a Looped Transformer? Complete Guide to Recurrent Depth, [https\://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide](https://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide)  
> 286. Looped Language Models: Ouro, [https\://ouro-llm.github.io/](https://ouro-llm.github.io/)  
> 287. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/abs/2510.24824](https://arxiv.org/abs/2510.24824)  
> 288. Titans: Learning to Memorize at Test Time \- arXiv, [https\://arxiv.org/html/2501.00663v1](https://arxiv.org/html/2501.00663v1)  
> 289. \[2505.23884\] Test-Time Training Done Right \- arXiv, [https\://arxiv.org/abs/2505.23884](https://arxiv.org/abs/2505.23884)  
> 290. Test-Time Training Done Right \- OpenReview, [https\://openreview.net/forum?id=Tb9qAxT3xv](https://openreview.net/forum?id=Tb9qAxT3xv)  
> 291. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/abs/2503.13427](https://arxiv.org/abs/2503.13427)  
> 292. GitHub \- ML-GSAI/LLaDA: Official PyTorch implementation for, [https\://github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)  
> 293. (PDF) Mercury: Ultra-Fast Language Models Based on Diffusion, [https\://www\.researchgate.net/publication/392941742\_Mercury\_Ultra-Fast\_Language\_Models\_Based\_on\_Diffusion](https://www.researchgate.net/publication/392941742_Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion)  
> 294. \[2508.15487\] Dream 7B: Diffusion Large Language Models \- arXiv, [https\://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487)  
> 295. Alibaba's Wan 2.2 Video Models Adopt a New Architecture To Sort, [https\://www\.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs](https://www.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs)  
> 296. Wan2.2: Alibaba's Open‑Source Breakthrough in AI Video Generation, [https\://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/](https://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/)  
> 297. Best Video Generation AI Models in 2026 \| Pinggy Blog, [https\://pinggy.io/blog/best\_video\_generation\_ai\_models/](https://pinggy.io/blog/best_video_generation_ai_models/)  
> 298. Paper page \- HunyuanVideo 1.5 Technical Report \- Hugging Face, [https\://huggingface.co/papers/2511.18870](https://huggingface.co/papers/2511.18870)  
> 299. FLUX.2: Frontier Visual Intelligence \| Black Forest Labs, [https\://bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2)  
> 300. SigLIP 2 Explained: ImageNet Zero-Shot Accuracy & Benchmarks, [https\://biff.ai/releases-under-the-radar-siglip-2/](https://biff.ai/releases-under-the-radar-siglip-2/)  
> 301. DINOv3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2508.10104](https://www.alphaxiv.org/abs/2508.10104)  
> 302. \[2508.10104\] DINOv3 \- arXiv, [https\://arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104)  
> 303. Qwen3-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2509.17765v1](https://arxiv.org/html/2509.17765v1)  
> 304. Qwen3-Omni Technical Report \| alphaXiv, [https\://www\.alphaxiv.org/abs/2509.17765](https://www.alphaxiv.org/abs/2509.17765)  
> 305. \[2503.20215\] Qwen2.5-Omni Technical Report \- arXiv, [https\://arxiv.org/abs/2503.20215](https://arxiv.org/abs/2503.20215)  
> 306. Step-Audio: Unified Understanding and Generation in Intelligent, [https\://arxiv.org/html/2502.11946v2](https://arxiv.org/html/2502.11946v2)  
> 307. VoiceAssistant-Eval: Benchmarking AI Assistants across Listening, [https\://arxiv.org/html/2509.22651v1](https://arxiv.org/html/2509.22651v1)  
> 308. \[2505.02625\] LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://arxiv.org/abs/2505.02625](https://arxiv.org/abs/2505.02625)  
> 309. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with, [https\://www\.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis](https://www.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis)  
> 310. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/abs/2505.17589](https://arxiv.org/abs/2505.17589)  
> 311. GitHub \- ai4s-research/awesome-text-to-speech: A curated list of the, [https\://github.com/ai4s-research/awesome-text-to-speech](https://github.com/ai4s-research/awesome-text-to-speech)  
> 312. Open-source text to speech compared (2026) \- Bland AI, [https\://www\.bland.ai/blog/open-source-tts-compared](https://www.bland.ai/blog/open-source-tts-compared)  
> 313. 10 Best Open Source TTS Models in 2026 (License-Checked), [https\://www\.cekura.ai/blogs/open-source-tts](https://www.cekura.ai/blogs/open-source-tts)  
> 314. \[2508.19205\] VibeVoice Technical Report \- arXiv, [https\://arxiv.org/abs/2508.19205](https://arxiv.org/abs/2508.19205)  
> 315. Continuous Audio Language Models \- arXiv, [https\://arxiv.org/html/2509.06926v3](https://arxiv.org/html/2509.06926v3)  
> 316. Voxtral \- arXiv, [https\://arxiv.org/html/2507.13264v1](https://arxiv.org/html/2507.13264v1)  
> 317. GitHub \- salute-developers/GigaAM: Foundational Model for Speech, [https\://github.com/salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)  
> 318. DeepSeek V4 Pro Hardware Requirements: RAM, VRAM & GPU, [https\://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements](https://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements)  
> 319. deepseek-v4-pro-0813-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555](https://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555)  
> 320. \[2602.02276\] Kimi K2.5: Visual Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)  
> 321. GLM-5: from Vibe Coding to Agentic Engineering \- arXiv, [https\://arxiv.org/pdf/2602.15763](https://arxiv.org/pdf/2602.15763)  
> 322. GLM-5 / GLM-5.1 — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/glm-5-1](https://inferencex.semianalysis.com/model/glm-5-1)  
> 323. GLM-5: Zhipu AI's Agentic Engineering Breakthrough \- LLM Stats, [https\://llm-stats.com/blog/research/glm-5-launch](https://llm-stats.com/blog/research/glm-5-launch)  
> 324. google/gemma-4-31B · Hugging Face, [https\://huggingface.co/google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)  
> 325. Gemma 4 — Base / pretrained models — Open Source AI Map, [https\://www\.aipotluck.org/product/gemma](https://www.aipotluck.org/product/gemma)  
> 326. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)  
> 327. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/html/2610.38095v1](https://arxiv.org/html/2610.38095v1)  
> 328. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/abs/2603.15569](https://arxiv.org/abs/2603.15569)  
> 329. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/html/2603.15569v1](https://arxiv.org/html/2603.15569v1)  
> 330. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://www\.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng](https://www.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng)  
> 331. Allocating Recurrent Compute in Looped Language Models \- arXiv, [https\://arxiv.org/html/2608.18230v1](https://arxiv.org/html/2608.18230v1)  
> 332. (PDF) FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, [https\://www\.researchgate.net/publication/401599856\_FlashAttention-4\_Algorithm\_and\_Kernel\_Pipelining\_Co-Design\_for\_Asymmetric\_Hardware\_Scaling](https://www.researchgate.net/publication/401599856_FlashAttention-4_Algorithm_and_Kernel_Pipelining_Co-Design_for_Asymmetric_Hardware_Scaling)  
> 333. \[2605.26106\] Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/abs/2605.26106](https://arxiv.org/abs/2605.26106)  
> 334. Hyperloop Transformers \- arXiv, [https\://arxiv.org/pdf/2604.21254](https://arxiv.org/pdf/2604.21254)  
> 335. LTX-2: Efficient Joint Audio-Visual Foundation Model \- arXiv, [https\://arxiv.org/html/2601.03233v1](https://arxiv.org/html/2601.03233v1)  
> 336. (PDF) LTX-2: Efficient Joint Audio-Visual Foundation Model, [https\://www\.researchgate.net/publication/399522516\_LTX-2\_Efficient\_Joint\_Audio-Visual\_Foundation\_Model](https://www.researchgate.net/publication/399522516_LTX-2_Efficient_Joint_Audio-Visual_Foundation_Model)  
> 337. LTX 2.5: video con IA y sonido, hasta 4K \- Morphic, [https\://morphic.com/es/resources/models/ltx-2-5](https://morphic.com/es/resources/models/ltx-2-5)  
> 338. DDT: Decoupled Diffusion Transformer \| CVF Open Access, [https\://openaccess.thecvf.com/content/CVPR2026/papers/Wang\_DDT\_Decoupled\_Diffusion\_Transformer\_CVPR\_2026\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_DDT_Decoupled_Diffusion_Transformer_CVPR_2026_paper.pdf)  
> 339. GitHub \- NVIDIA/personaplex, [https\://github.com/NVIDIA/personaplex](https://github.com/NVIDIA/personaplex)  
> 340. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/abs/2609.21967](https://arxiv.org/abs/2609.21967)  
> 341. Qwen3-TTS Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2601.15621](https://www.alphaxiv.org/abs/2601.15621)  
> 342. Qwen3.5-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2604.15804v2](https://arxiv.org/html/2604.15804v2)  
> 343. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2610.18010](https://arxiv.org/pdf/2610.18010)  
> 344. kyutai/pocket-tts \- Hugging Face, [https\://huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)  
> 345. Voxtral Realtime \- arXiv, [https\://arxiv.org/pdf/2602.11298](https://arxiv.org/pdf/2602.11298)  
> 346. \[2607.10371\] GigaAM Multilingual: Foundation Model for ... \- arXiv, [https\://arxiv.org/abs/2607.10371](https://arxiv.org/abs/2607.10371)  
> 347. GigaAM Multilingual \- arXiv, [https\://arxiv.org/pdf/2607.10371](https://arxiv.org/pdf/2607.10371)  
> 348. Nemotron 3.5 Transcribe Technical Report \- Research at NVIDIA, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf)  
> 349. Exploiting Biases in Attention for Transformers \- arXiv, [https\://arxiv.org/html/2611.04657](https://arxiv.org/html/2611.04657)  
> 350. You Only Flow Once: Calibrated and Real-Time Radar Pose ... \- arXiv, [https\://arxiv.org/abs/2608.09579](https://arxiv.org/abs/2608.09579)  
> 351. GESTALT: Fast, Generalizable Histopathology Image Synthesis from, [https\://arxiv.org/abs/2611.01141](https://arxiv.org/abs/2611.01141)  
> 352. WHY FLASHATTENTION GRADIENTS BLOW UP LATE IN TRAINING, [https\://openreview.net/pdf?id=LJvGaCWmFh](https://openreview.net/pdf?id=LJvGaCWmFh)  
> 353. Qwen 3.5 to 3.8: Alibaba Open-Weights Guide (2026) \- Codersera, [https\://codersera.com/blog/qwen-3-5-complete-guide-2026/](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)  
> 354. DeepSeek-V3: The 671B MoE Model You Can Run Locally in 2026, [https\://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4](https://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4)  
> 355. DeepSeek R1: Reasoning Model Benchmarks & How to Use, [https\://deepseekai.guide/models/deepseek-r1/](https://deepseekai.guide/models/deepseek-r1/)  
> 356. meta-llama/Llama-4-Maverick-17B-128E-Instruct \- Hugging Face, [https\://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)  
> 357. Qwen/Qwen3-235B-A22B-Instruct-2507 \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507)  
> 358. GLM-4.5 by Z.ai — Specs, Benchmarks, Pricing \| AI/TLDR, [https\://ai-tldr.dev/models/glm-4-5/](https://ai-tldr.dev/models/glm-4-5/)  
> 359. DeepSeek V3.2 Explained: How Data, RL, and Sparse Attention, [https\://kili-technology.com/blog/data-story-deepseek-v3-2](https://kili-technology.com/blog/data-story-deepseek-v3-2)  
> 360. nvidia / nemotron-3-nano-30b-a3b, [https\://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b)  
> 361. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v1](https://arxiv.org/html/2607.02770v1)  
> 362. AI Models database \- Epoch AI, [https\://epoch.ai/data/all\_ai\_models.csv](https://epoch.ai/data/all_ai_models.csv)  
> 363. qwen3-8-27b-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad](https://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad)  
> 364. (PDF) What RL on Expert-Built Tasks Teaches Nemotron 3.5 Super, [https\://www\.researchgate.net/publication/418027056\_What\_RL\_on\_Expert-Built\_Tasks\_Teaches\_Nemotron\_35\_Super](https://www.researchgate.net/publication/418027056_What_RL_on_Expert-Built_Tasks_Teaches_Nemotron_35_Super)  
> 365. 2-3x parameter efficiency achieved by Looped Language Models, [https\://note.com/ainest/n/na07f61d4b3f9?hl=en](https://note.com/ainest/n/na07f61d4b3f9?hl=en)  
> 366. Large Language Diffusion Models \- arXiv, [https\://arxiv.org/html/2502.09992v3](https://arxiv.org/html/2502.09992v3)  
> 367. Continuous-Space Diffusion and Flow Language Models: A Survey, [https\://www\.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download\_pub](https://www.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download_pub)  
> 368. \[2502.14786\] SigLIP 2: Multilingual Vision-Language Encoders with, [https\://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786)  
> 369. SigLIP 2 review: pricing and verdict (2026) \- ReviewRamble, [https\://www\.reviewramble.com/models/siglip-2](https://www.reviewramble.com/models/siglip-2)  
> 370. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985)  
> 371. Paper page \- DINOv3 \- Hugging Face, [https\://huggingface.co/papers/2508.10104](https://huggingface.co/papers/2508.10104)  
> 372. HunyuanVideo: A Systematic Framework For Large Video ... \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.03603](https://www.alphaxiv.org/abs/2412.03603)  
> 373. Wan 2.2, HunyuanVideo & LTX-2.3 GPU VRAM Requirements, [https\://www\.spheron.network/blog/ai-video-generation-gpu-guide/](https://www.spheron.network/blog/ai-video-generation-gpu-guide/)  
> 374. A Very Big Video Reasoning Suite \- arXiv, [https\://arxiv.org/html/2602.20159v1](https://arxiv.org/html/2602.20159v1)  
> 375. whisper-large-v3.md \- transcribe.cpp \- GitHub, [https\://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md)  
> 376. Multi-Emotion Modeling for Instruction-Following TTS \- arXiv, [https\://arxiv.org/html/2608.30325v1](https://arxiv.org/html/2608.30325v1)  
> 377. Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/html/2601.15621v1](https://arxiv.org/html/2601.15621v1)  
> 378. Fish Speech \- Fish Audio, [https\://speech.fish.audio/](https://speech.fish.audio/)  
> 379. (PDF) Qwen3-Omni Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/395725723\_Qwen3-Omni\_Technical\_Report](https://www.researchgate.net/publication/395725723_Qwen3-Omni_Technical_Report)  
> 380. PersonaPlex: Voice and Role Control for Full Duplex Conversational, [https\://www\.alphaxiv.org/abs/2602.06053](https://www.alphaxiv.org/abs/2602.06053)  
> 381. DeepSeek-V3.2-Exp/DeepSeek\_V3\_2.pdf at main ... \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek\_V3\_2.pdf](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)  
> 382. TILELANG: BRIDGE PROGRAMMABILITY AND PERFORMANCE IN, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf)  
> 383. DeepSeek-V3/README.md at main \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md)  
> 384. mHC-manifold-constrained-hyper-connections \- GitHub, [https\://github.com/tokenbender/mHC-manifold-constrained-hyper-connections](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections)  
> 385. Releases · fla-org/flash-linear-attention \- GitHub, [https\://github.com/fla-org/flash-linear-attention/releases](https://github.com/fla-org/flash-linear-attention/releases)  
> 386. Mamba-3 public release · state-spaces/mamba3-mimo-187m at, [https\://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e](https://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e)  
> 387. tomg-group-umd/huginn-0125 \- Hugging Face, [https\://huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125)  
> 388. a1600012888/LaCT: Code release for paper "Test-Time ... \- GitHub, [https\://github.com/a1600012888/LaCT](https://github.com/a1600012888/LaCT)  
> 389. Paper page \- SigLIP 2: Multilingual Vision-Language Encoders with, [https\://huggingface.co/papers/2502.14786](https://huggingface.co/papers/2502.14786)  
> 390. Revealing Massive Activations in Diffusion Transformers \- arXiv, [https\://arxiv.org/html/2605.13974v2](https://arxiv.org/html/2605.13974v2)  
> 391. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://github.com/compvis/latent-diffusion](https://github.com/compvis/latent-diffusion)  
> 392. Qwen3-TTS is an open-source series of TTS models ... \- GitHub, [https\://github.com/QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)  
> 393. Steering intonational tunes in text-to-speech synthesis \- arXiv, [https\://arxiv.org/html/2610.27403v1](https://arxiv.org/html/2610.27403v1)  
> 394. Qwen3-omni is a natively end-to-end, omni-modal LLM ... \- GitHub, [https\://github.com/QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)  
> 395. (PDF) Step size self-adaptation for SGD \- ResearchGate, [https\://www\.researchgate.net/publication/350699516\_Step\_size\_self-adaptation\_for\_SGD](https://www.researchgate.net/publication/350699516_Step_size_self-adaptation_for_SGD)  
> 396. Pascal Vincent \- DBLP, [https\://dblp.org/pid/43/861](https://dblp.org/pid/43/861)  
> 397. A Systematic Framework For Large Video Generative Models, [https\://www\.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models](https://www.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models)  
> 398. A Survey of Linear Attention: Algorithm, Theory, Application, and, [https\://www\.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626)  
> 399. Titans: Learning to Memorize at Test Time \- NeurIPS 2026, [https\://neurips.cc/virtual/2025/poster/119639](https://neurips.cc/virtual/2025/poster/119639)  
> 400. \[2409.11321\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://arxiv.org/abs/2409.11321](https://arxiv.org/abs/2409.11321)  
> 401. SOAP: Improving and Stabilizing Shampoo using Adam for, [https\://openreview.net/forum?id=IDxZhXrpNf](https://openreview.net/forum?id=IDxZhXrpNf)  
> 402. tencent/HunyuanVideo-I2V \- Byte Goose AI, [https\://bytegoose.com/models/518](https://bytegoose.com/models/518)  
> 403. LTX-2: Efficient Joint Audio-Visual Foundation Model \| alphaXiv, [https\://www\.alphaxiv.org/abs/2601.03233](https://www.alphaxiv.org/abs/2601.03233)  
> 404. \[PDF\] Large Language Diffusion Models \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4](https://www.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4)  
> 405. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/](https://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/)  
> 406. STT Kyutai Operator \- LOPs, [https\://docs.dotsimulate.com/operators/pipelines/stt\_kyutai/](https://docs.dotsimulate.com/operators/pipelines/stt_kyutai/)  
> 407. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/abs/2407.04051](https://arxiv.org/abs/2407.04051)  
> 408. Voice Understanding and Generation Foundation Models for Natural, [https\://huggingface.co/papers/2407.04051](https://huggingface.co/papers/2407.04051)  
> 409. NeurIPS Poster Jailbreak-AudioBench: In-Depth Evaluation and, [https\://neurips.cc/virtual/2025/poster/121592](https://neurips.cc/virtual/2025/poster/121592)  
> 410. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://www\.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528](https://www.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528)  
> 411. ‪Zhengyan Zhang‬ \- ‪Google 学术搜索‬, [https\://scholar.google.com/citations?user=GJ0K8HEAAAAJ\&hl=zh-CN](https://scholar.google.com/citations?user=GJ0K8HEAAAAJ&hl=zh-CN)  
> 412. \[2512.24880\] mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2512.24880](https://arxiv.org/abs/2512.24880)  
> 413. \[2507.20534\] Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)  
> 414. (PDF) Kimi Linear: An Expressive, Efficient Attention Architecture, [https\://www\.researchgate.net/publication/397088634\_Kimi\_Linear\_An\_Expressive\_Efficient\_Attention\_Architecture](https://www.researchgate.net/publication/397088634_Kimi_Linear_An_Expressive_Efficient_Attention_Architecture)  
> 415. Qwen3 is the large language model series developed by ... \- GitHub, [https\://github.com/qwenLM/qwen3](https://github.com/qwenLM/qwen3)  
> 416. Paper page \- Scaling Latent Reasoning via Looped Language Models, [https\://huggingface.co/papers/2510.25741](https://huggingface.co/papers/2510.25741)  
> 417. ‪Bohong Wu‬ \- ‪Google Scholar‬, [https\://scholar.google.com/citations?user=iVx8sqAAAAAJ\&hl=en](https://scholar.google.com/citations?user=iVx8sqAAAAAJ&hl=en)  
> 418. RWKV-7 ”Goose” with Expressive Dynamic State Evolution \- arXiv, [https\://arxiv.org/html/2503.14456v2](https://arxiv.org/html/2503.14456v2)  
> 419. \[2502.09992\] Large Language Diffusion Models \- arXiv, [https\://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992)  
> 420. Revision History for Mercury: Ultra-Fast Language Models, [https\://openreview.net/revisions?id=9pvOtC5Cuj](https://openreview.net/revisions?id=9pvOtC5Cuj)  
> 421. Wan-AI/Wan2.2-TI2V-5B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)  
> 422. Wan: Open and Advanced Large-Scale Video Generative Models, [https\://arxiv.org/abs/2503.20314](https://arxiv.org/abs/2503.20314)  
> 423. Wan-AI/Wan2.2-T2V-A14B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)  
> 424. \[2511.18870\] HunyuanVideo 1.5 Technical Report \- arXiv, [https\://arxiv.org/abs/2511.18870](https://arxiv.org/abs/2511.18870)  
> 425. Revision History for DINOv3 \- OpenReview, [https\://openreview.net/revisions?id=3osoGC7A6B](https://openreview.net/revisions?id=3osoGC7A6B)  
> 426. Paper page \- Qwen2.5-Omni Technical Report \- Hugging Face, [https\://huggingface.co/papers/2503.20215](https://huggingface.co/papers/2503.20215)  
> 427. \[PDF\] Qwen3-Omni Technical Report \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef](https://www.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef)  
> 428. Paper page \- LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://huggingface.co/papers/2505.02625](https://huggingface.co/papers/2505.02625)  
> 429. ‪Qingkai Fang‬ \- ‪Google Scholar‬, [https\://scholar.google.com/citations?user=n2lRntoAAAAJ\&hl=en](https://scholar.google.com/citations?user=n2lRntoAAAAJ&hl=en)  
> 430. \[2601.15621\] Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/abs/2601.15621](https://arxiv.org/abs/2601.15621)  
> 431. KIT's Submission to Cross-Lingual Voice Cloning in IWSLT 2026, [https\://arxiv.org/pdf/2606.07240](https://arxiv.org/pdf/2606.07240)  
> 432. \[2509.14128\] Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and, [https\://arxiv.org/abs/2509.14128](https://arxiv.org/abs/2509.14128)  
> 433. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2606.15007](https://arxiv.org/abs/2606.15007)  
> 434. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2604.12374](https://arxiv.org/abs/2604.12374)  
> 435. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2610.38095](https://arxiv.org/abs/2610.38095)  
> 436. Build a Reasoning Model (from Scratch) von Sebastian Raschka, [https\://www\.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch](https://www.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch)  
> 437. The Basics of AI Essentials \- YouTube, [https\://www\.youtube.com/watch?v=KqkIMU-0aSU](https://www.youtube.com/watch?v=KqkIMU-0aSU)
