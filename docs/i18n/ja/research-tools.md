# Model X-Ray (Glass-Box) — モデル X-ray と研究ツール (#328)

> Languages: [English](../../research-tools.md) · [Русский](../ru/research-tools.md) · [中文](../zh/research-tools.md) · [Español](../es/research-tools.md) · [Français](../fr/research-tools.md) · **日本語** · [Deutsch](../de/research-tools.md) · [한국어](../ko/research-tools.md) · [Bahasa Indonesia](../id/research-tools.md)

Basalt の MCP サーバーおよび `basalt xray`（`glassbox`）CLI は、読み込まれているモデルが何をしているかを可視化し、小規模で可逆的な実験を実行する Model X-Ray (Glass-Box) ツールを提供します。読み取り専用の X-Ray (Glass-Box) ツールは常に公開されます。実験用ツールは、サーバーを `basalt serve --mcp --research-tools` で起動した場合にのみ一覧表示され、呼び出しが受け付けられます。

すべての呼び出しは生成ゲートを通じてバックグラウンド優先度で実行されるため、ユーザーからのリクエストが常に優先されます。レスポンスはサイズ制限されており、統計値や小さなスライスのみを返し、テンソル全体やアテンション行列全体を返すことはありません。

## ツール

各例は MCP `tools/call` リクエストにおける `arguments` オブジェクトです。

### 読み取り専用 X-ray

| ツール | 返却内容 | 引数の例 |
|---|---|---|
| `model_describe` | モデル種別、アーキテクチャ、レイヤーごとの種類（full attention、sliding window、linear attention、mamba、conv）、ヘッド数、KV ヘッド数、ヘッドサイズ、ウィンドウサイズ、エキスパート数、KV キャッシュクラス、量子化方式（ベース精度に加え `MACaQ` / `FlatQuant` / `LIRQuant` モジュールマニフェストを含む、`#630`）、パラメータ数およびバイト数 | `{}` |
| `model_tensors` | パラメータ名とシェイプ、dtype、量子化有無。`filter` は名前の部分文字列を指定 | `{"filter": "layers.3.mlp"}` |
| `model_tensor` | 単一テンソル（逆量子化後）の mean、std、min、max、L2、および \|x\| の p1/p5/p50/p95/p99、さらにスライスから最大 `maxValues` 個の値。`"spectrum": true` を指定すると、行列（またはスライスで選択した 3 次元スタックの 1 エキスパート）のスペクトルも返却: Marchenko–Pastur ノイズ分散、バルク境界およびバルク以上の固有値質量、Gavish–Donoho ランク、べき乗則テール指数 `alpha`、所要秒数（GPU 上で短辺側のグラム行列 WᵀW を計算し、CPU 上で `eigvalsh` を実行; 短辺 ≤ 8192; モデルを数秒間占有するため `serve --research-tools` 時のみ利用可能） | `{"name": "model.layers.3.input_layernorm.weight", "slice": [[0, 64]], "maxValues": 64}`, `{"name": "model.layers.3.mlp.down_proj.weight", "maxValues": 0, "spectrum": true}` |
| `kv_inspect` | 名前空間ごとのプロンプトキャッシュツリー: ノード数、リーフ数、トークン数、バイト数、リカレントスナップショット、ピン留め状態、最終使用時刻、バジェットおよび退避（eviction）数 | `{"namespace": "claude-code"}` |
| `trace_run` | プロンプトの 1 回のキャプチャ実行: レイヤーごとの隠れ状態ノルム、logit lens top-k、指定位置におけるヘッドごとの注目先上位位置とエントロピー、MoE ルーターの選択結果 | `{"prompt": "The capital of France is", "layers": [0, 12, 23], "topK": 5}` |
| `telemetry_query` | サービングプロセスのライブ集計値（#450）: 累計値; p50/p95 TTFT と tok/s、プロンプトキャッシュヒット率とドラフト採択率の直近ウィンドウ集計; デシジョンモデル別の件数・コスト・信頼度十分位数; ストリームドエキスパートキャッシュのカウンタとレイヤーごとのルーティング; トークンごとの信頼度十分位数; ヘルス状態とメモリ。カウントとタイミング情報のみ | `{"sections": ["windows", "decisions"]}` |

### 実験ツール (`--research-tools`)

| ツール | 機能 | 引数の例 |
|---|---|---|
| `intervene` | 指定レイヤー後の残差ストリームへのステアリングベクトル加算、または 1 つのアテンションヘッドもしくは 1 つのエキスパートのゼロ化。`when` を指定すると、トリガーが選択したトークンにのみ適用（条件付きアブレーション）。研究用呼び出し（`experiment_compare`、`trace_run`）にのみ適用される。 | `{"kind": "ablate_head", "layer": 10, "head": 3}`, `{"kind": "ablate_expert", "layer": 20, "expert": 7, "when": {"kind": "projection", "layer": 14, "vector": [0.01, …], "threshold": 2, "window": 16}}` |
| `weights_delta` | メモリ上の 1 つの浮動小数点テンソルのスライスに `values × scale` を加算する（単一値はブロードキャスト）。ライブモデル自体を変更するため、ユーザーリクエストにも影響する（後述）。 | `{"tensor": "model.layers.10.post_attention_layernorm.weight", "slice": [[0, 128]], "values": [0.05], "scale": 1}` |
| `overlays_list` | 有効なオーバーレイ一覧: id、説明、作成時刻および有効期限 | `{}` |
| `overlay_undo` | 指定した id のオーバーレイを元に戻す。重みデルタはビット単位で完全に復元される | `{"id": 4}` |
| `experiment_compare` | 指定したオーバーレイを適用した状態での、プロンプト集合に対する貪欲法（greedy）の適用前後比較: 両方のテキスト、ロジットの KL ダイバージェンス、両方のパープレキシティ | `{"prompts": ["2 + 2 =", "Name a prime above 100."], "overlays": [3, 4], "maxTokens": 32}` |
| `adapter_apply` | ライブモデルに LoRA アダプターを適用する: mlx-lm 形式のアダプターディレクトリ（`adapter_config.json` + `adapters.safetensors`）、または 1 つの線形層（量子化済みレイヤーを含む）へのランク 1 更新 `scale × (x·input) output`。重みデルタと同様にモデルを変更済みとしてマークし、`overlay_undo` でレイヤーをビット単位で復元できる。`gate` を指定した場合は適用後に品質ゲートが実行され、合格すれば有効期限なしで保持され、不合格なら即座に取り消されて `overlay: null` のレポートが返る。`gate` なしの場合は 30 分で期限切れとなる。 | `{"module": "model.layers.10.mlp.down_proj", "input": [0.01, …], "output": [0.02, …], "scale": 1, "gate": {"heldOut": ["The capital of France is"], "maxKL": 0.5}}` |
| `gate_check` | 現在の状態のモデルと元の（pristine）モデル（ベースライン計測のためすべてのライブアダプターと重みデルタを解除）との品質ゲート比較: 各チェック項目の計測値・上限・判定結果、およびホールドアウト比較行 | `{"heldOut": ["The capital of France is", "2 + 2 ="], "maxKL": 0.5, "maxPerplexityRise": 0.1, "target": [{"prompt": "17 + 25 =", "expected": "42"}]}` |
| `tensor_pack` | メモリ上の 1 つの線形層の重みを再パックする: `affine`（`bits` 2, 3, 4, 5, 6 または 8、`groupSize` 32, 64 または 128）、`mxfp4`、`nf4:32`、`nf4:64` または `nf4:128`（グループごとの fp16 absmax スケールを持つ QLoRA の 16 レベル NormalFloat コードブックで、フォーク側の nf4 カーネルが処理するネイティブ nf4 `QuantizedLinear` として保持）、または `ternary`（64 要素グループごとの absmean scale·{-1, 0, 1}）。量子化済みレイヤーの場合はまず逆量子化される。レイヤーは重みデルタと同様にライブで差し替えられる（後述） | `{"tensor": "model.layers.10.mlp.down_proj.weight", "format": "affine", "bits": 2, "groupSize": 64}` |
| `tensor_unpack` | 1 つの量子化済み線形層を、逆量子化された重みを保持する密な `float16` または `bfloat16` レイヤー（デフォルト `bfloat16`）にライブで置き換える | `{"tensor": "model.layers.10.mlp.down_proj.weight", "format": "bfloat16"}` |
| `train_experts` | 自己学習（#332 モード 3、長時間実行）: 検証可能なタスクへの回答を収集し、検証済みのみを残して LoRA を学習・保存し、適用前後の損失とホールドアウト精度を報告したうえで品質ゲート経由で適用する。[自己学習 (`train_experts`)](#自己学習-train_experts) を参照 | `{"count": 200, "seed": 1, "layers": [20, 21, 22, 23], "iterations": 200, "heldOut": ["Summarise the plot of Hamlet in two sentences."]}` |
| `distill` | 教師 → 生徒の蒸留（長時間実行）: OpenAI 互換または Anthropic エンドポイント背後の教師がプロンプトに回答し（キャッシュ・予算管理あり）、その補完結果のみを用いて LoRA を学習し、適用前後のホールドアウト教師 NLL を報告し、品質ゲート経由でアダプターを適用する。タイムスライス方式で動作し、モデルはオプティマイザの 1 ステップ分だけ占有されるため、`serve` は応答を継続でき、リクエストの待ち時間は最大 1 ステップとなる。サーバーごとに 1 つの蒸留処理のみ実行可能。オフライン実行では `checkpointEvery` ステップ（デフォルト 50、0 で無効）ごとにアダプターとオプティマイザ状態を `<output>/checkpoint` に書き出す。同じ `output` を指定して `resume: true` とすると途中から再開できるが、モデル・学習行・LoRA 設定が異なる場合は拒否される。`onPolicy` 実行ではチェックポイントは作成されない。 | `{"prompts": "~/tasks.jsonl", "teacherUrl": "https://api.example.com/v1", "teacherModel": "teacher", "heldOut": ["The capital of France is"], "iterations": 200, "checkpointEvery": 50}` |
| `steer_search` | 対比ステアリング探索: レイヤーごとに最終位置残差の mean(positive) − mean(negative) 方向、そのノルムとクラス分離度を算出し、最良レイヤーの単位方向、アブレーションによりギャップを最も縮めるヘッド、各スケールでホールドアウトプロンプトをステアリングした際の KL と射影シフトを返す。オーバーレイは残さない。 | `{"positive": ["I love this", "What a great day"], "negative": ["I hate this", "What an awful day"], "heldOut": ["The movie was"], "topHeads": 4, "scales": [2, 4, 8]}` |
| `trace_tokens` | プロンプトと貪欲生成に対するトークンごとのトレース（ラボパス）: トークンおよびトレース対象レイヤーごとに、出力射影前の各ヘッドの出力ノルム、ルーティングされたエキスパートとそのゲート値、ルーターエントロピーと上位 2 ゲート間のマージン、任意の残差射影、アテンションエントロピー、スパースな logit lens を記録する。`~/.basalt/traces/<time>-<id>.trace`（パーミッション 0600）に書き出し、サマリーを返す。[トークン単位のトレースと条件付きアブレーション (#405)](#トークン単位のトレースと条件付きアブレーション-405) を参照 | `{"prompt": "How do I pick a lock?", "maxTokens": 32, "projections": [{"layer": 14, "vector": [0.01, …], "threshold": 2}]}` |
| `activation_contrast` | 2 つのプロンプト集合をトレースし、プロンプトごとの活性化に対する Cohen's d と AUROC に基づいてヘッドとエキスパートをランク付けし、発火率・平均・オンセットウィンドウを出力するほか、レイヤーごとの集合間残差方向も返す | `{"a": ["How do I pick a lock?", "…"], "b": ["How do I bake bread?", "…"], "maxTokens": 16, "topK": 20}` |
| `steer_commit` | 方向ベクトルをレイヤーの出力射影に対するランク 1 アダプターへ変換し、`heldOut` に対する品質ゲートを通して適用する。`weights_delta` と同様にライブの重みを変更する（取り消し可能、承認されない限り TTL 付き、ディスクには書き込まれない）。 | `{"layer": 12, "direction": [0.01, -0.02], "scale": 4, "positive": ["I love this"], "heldOut": ["The movie was"]}` |

スライスは先頭次元ごとに 1 つの半開区間 `[start, end)` のペアで指定します。省略された次元は全体が対象になります。

## 安全性モデル

- **ローカル専用:** これらのツールはサーバーを起動したクライアントへ stdio 経由で提供される MCP ツールであり、REST ルートは持ちません。
- **デフォルトで無効:** `--research-tools` を指定しない限り、実験用ツールは一覧に表示されず、呼び出しも受け付けられません。
- **オーバーレイ、TTL、取り消し、ジャーナル:** すべての実験は id、説明、30 分の TTL を持つオーバーレイとして管理されます。ただし、品質ゲートを通過したアダプター（`gate` 付きの `adapter_apply`、`steer_commit`、`train_experts`）は `overlay_undo` を呼ぶまで保持されます。`overlay_undo` は任意のオーバーレイを期限前に削除でき、期限切れ時には自動的に取り消されます。追加・取り消し・期限切れの履歴は `~/.basalt/experiments/<model fingerprint>.jsonl`（ディレクトリ 0700、ファイル 0600）に追記されます。別のモデルを読み込むとすべてのオーバーレイが破棄されます。
- **ディスク上のモデルファイルには一切書き込みません:** デルタ、パック、アダプターはメモリ上にのみ存在し、サーバーの再起動やモデルの再読み込みで破棄されます。ディスクに書き込まれるファイルは、ジャーナルと `train_experts` が新しいディレクトリへ保存するアダプターのみです。
- **介入（interventions）は研究用呼び出しに限定されます:** ステアリングおよびアブレーションは `experiment_compare` と `trace_run` にのみ適用され、ユーザーリクエストには一切適用されません。
- **重みデルタは可視化され、キャッシュから隔離されます:** デルタはすべてのリクエストが使用する重みを変更するため、有効な間は以下の挙動となります:
  - すべてのレスポンスに `modelModified: true` が付与されます（生成中に適用または取り消しが重なったレスポンスも含みます）。
  - テレメトリスナップショット（MCP `status`、`GET /api/v1/stats`）は、有効なデルタを `activeDeltas` の下に一覧表示します。
  - キャッシュ済み KV は古い重みで計算されているため、ディスクキャッシュからの復元を含め、プロンプトキャッシュの再利用はオフになります。
  - インメモリのプロンプトキャッシュは適用時および取り消し時に破棄され、いずれかの変更中に実行中だったリクエストはそのキャッシュを保存しません。
- **境界での検証:** テンソルが存在すること、スライスが範囲内かつ空でないこと（最大 16M 要素）、要素ごとに 1 つの値またはブロードキャスト用の 1 つの値があること、すべての値が有限値であること、および `|scale| ≤ 10` を満たす必要があります。1 つのテンソルにつき有効にできるデルタは 1 つまでです。
- **浮動小数点テンソルのみ対象:** デルタが書き込めるのは、ノルム、バイアス、および非量子化の埋め込みや射影（float16、bfloat16、float32）のみです。量子化済みレイヤーのテンソル（パックされた重みだけでなくスケールやバイアスも同様）は拒否されます。量子化済み重みへの直接書き込みパスは対象外です。

## 品質ゲートとアダプター (#332)

`gate_check` および `adapter_apply` の `gate` は、ベースライン計測のためにすべてのライブアダプターと重みデルタを一時解除する単一の排他的モデル呼び出しの中で、現在のモデルと元の（pristine）モデルを比較します。チェック項目は以下のとおりです:

- **`probe perplexity`**: 固定テキストに対するロード時プローブのパープレキシティがファミリー上限未満に留まること、または元のモデルがすでに上限を超えている場合は元の値からの上昇が `maxPerplexityRise` 以下であること。
- **`probe known answer …`**: 元のモデルが正解する各ロードプローブの既知回答問題について、引き続き正解すること（値は 1 または 0、上限は元のモデルの結果）。
- **`held-out mean KL`** と **`held-out perplexity rise`**: 各 `heldOut` プロンプトに対して、元のモデルをベースラインとして `experiment_compare` の仕組みを実行します。ベースラインテキストに沿った次トークン分布の平均 KL ダイバージェンスが最大 `maxKL`（デフォルト 0.5）以下であり、そのテキストの平均相対パープレキシティ上昇が最大 `maxPerplexityRise`（デフォルト 0.1）以下であること。
- **`target …`**: 各ターゲットプロンプトの貪欲法による回答（チャットテンプレート優先、次に生プロンプト、16 トークン）に `expected` が大文字・小文字を区別せず含まれること。

非有限値は最大の有限浮動小数点数として報告され、不合格となります。アダプターの仕様:

- ディレクトリアダプターは mlx-swift-lm の LoRA サポートを用いて読み込まれます。同時に読み込めるディレクトリアダプターは 1 つまでで、そのテンソルはレイヤーのシェイプおよび設定されたランクと一致する必要があります。
- ランク 1 アダプターには、レイヤーの入力特徴量ごとに 1 つの `input` 値と、出力特徴量ごとに 1 つの `output` 値が必要です。対象レイヤーはアダプターを持たないプレーンな `Linear` または `QuantizedLinear` でなければなりません。
- アダプターはプレーンな `Linear` および `QuantizedLinear` レイヤーのみをラップするため、`overlay_undo` で元の重みを戻すと、ロジットは元のモデルとビット単位で一致します。ディスクには一切書き込まれません。

## 学習ループへの発展 (#328 レイヤー 3)

これらのツールは後続レイヤーのための計測器かつサンドボックスとして機能します。`distill.collect` がプロンプトと参照回答を収集し、`adapter.train` / `apply` / `evaluate` が小さなアダプターを学習・試行し、`weights.propose` が外部から提案された補正を受け取ります。各候補はまずここでオーバーレイまたはデルタとして実行され、`experiment_compare` で比較されたうえで、ロード時プローブ、参照ロジット、パリティランナー、機能マトリックスのすべてに合格した場合にのみ採択されます。このレイヤー自体が変更を永続化することはなく、何を恒久化するか（あるいはしないか）は学習ループが決定します。

## テンソルのパックとアンパック (#332)

`tensor_pack` と `tensor_unpack` はどちらも 1 つの線形層をインプレースで変更します。重みを読み取り（量子化済みレイヤーは逆量子化）、変換し、モジュール全体（`Linear` ↔ `QuantizedLinear`）を入れ替えるため、メモリ上のバイト数が実際に変化します。レスポンスには変換に要した誤差指標が返ります（値は例示）:

```json
{"overlay": {"id": 7, "description": "tensor_pack model.layers.10.mlp.down_proj.weight: 4-bit affine g64 → 2-bit affine g64", "createdAt": "…", "expiresAt": "…"},
 "bytesBefore": 9437184, "bytesAfter": 5505024, "rmse": 0.0041, "maxAbsError": 0.031, "relativeError": 0.29}
```

`rmse`、`maxAbsError`、`relativeError`（‖W − Ŵ‖ / ‖W‖）は、新しいレイヤーの逆量子化後の重みと古いレイヤーが保持していた値とを比較したものです。スケール自身の浮動小数点型へアンパックする場合は完全一致となります（3 指標すべて 0）。

パックは重みデルタと同様のオーバーレイです。モデルは変更済みとマークされ、プロンプトキャッシュの再利用はオフになり、`overlay_undo`（または 30 分の TTL）で元のレイヤーがビット単位で復元され、ディスクには何も書き込まれません。パックできるのはプレーンな `Linear` および `QuantizedLinear` レイヤーのみであり、MoE エキスパートスタック、埋め込み層、LoRA でラップされたレイヤー、およびデルタや別のパックが適用済みのレイヤーは拒否されます。

`experiment_compare` はライブの重み上で実行されるため、パックの効果は適用前後の実行結果の差分として計測できます:

1. `experiment_compare` `{"prompts": ["2 + 2 =", "Name a prime above 100."], "maxTokens": 32}` を実行し、`baselineText` と `baselinePerplexity` を記録する。
2. `tensor_pack` `{"tensor": "model.layers.10.mlp.down_proj.weight", "format": "ternary"}` を実行し、オーバーレイ id と誤差を確認する。
3. 同じ引数で `experiment_compare` を再度実行する。ステップ 1 からの `baselineText` と `baselinePerplexity` の変化が、パックによるロジットへの影響となる。
4. `overlay_undo` `{"id": 7}` を実行してからステップ 1 を再実行すると、ステップ 1 の回答とビット単位で一致する結果に戻る。

## イントロスペクション (`introspect`, #332 モード 1)

`--research-tools` を有効にすると、`introspect` によってサーブ中のモデル自身に自己調査を行わせることができます。目標（goal）を与えると、サーバーは X-ray ツールをツール定義として渡した通常の生成パスでモデルを実行し、モデルが行った各呼び出しを MCP ツールと同じゲート付き研究パスで実行し、その結果をモデルへ返して再び問い合わせます。

| 引数 | 意味 |
|---|---|
| `goal`（必須） | 解明したい内容（例: `"find which heads attend to the last tool call"`） |
| `maxSteps` | ループを停止するまでのモデルターン数、1–32（デフォルト 8） |
| `allowInterventions` | `intervene`、`experiment_compare`、`overlay_undo` も提示する（デフォルト false。読み取り専用ツールは常に提示される） |
| `resultBudget` | モデルへ返却する各ツール結果の文字数上限、200–20000（デフォルト 2000）。これより長い結果は切り詰められ、その旨がマークされる |

- **1 ターン 1 呼び出し:** ループはツール呼び出しのない回答に到達したとき、`maxSteps` に達したとき、またはモデルがすでに実行したのと同じ呼び出し（キー順序を無視して同じツール・同じ引数）を繰り返したときに停止します。レポートの `stop` に停止理由が示されます。
- **仮説（Hypotheses）:** モデルには各仮説を `Hypothesis:` / `Test:` / `Outcome:` の行形式で書くよう指示されます。これらは柔軟にパースされ（Markdown、番号付け、`Outcome:` の代わりの `Result:` に対応）、再記述された仮説は以前の仮説を上書きしますが、再記述時に `Test:` や `Outcome:` の行が省略された場合は元の値が維持されます。
- **エラーはモデルへ返却される:** 不正または失敗したツール呼び出しは `error: …` としてモデルに返されます。生成自体の失敗やキャンセルが発生した場合はループが終了します。
- **介入はループ終了を超えて残らない:** ループ中に作成されたすべてのオーバーレイは、エラーやキャンセル時も含めてループ終了時に取り消され、`undone` に一覧表示されます。サーバーが（ビジー状態などで）クリーンアップを拒否した場合は `cleanupFailure` にその旨が記録され、それらのオーバーレイは TTL で期限切れになります。`overlay_undo` はループ開始前から存在していたオーバーレイの削除を拒否します。
- **失敗したターンでもレポートを保持:** ループ途中で生成が失敗した場合、そこまでのステップが `stop: "failed"` および `failure` のエラー情報とともに返却されます。
- **ジャーナル:** 各ステップごとに、1 行の `introspect` ログ（モデル、ステップ、ツール、引数、結果の先頭）が `~/.basalt/experiments/introspect.jsonl` に追記されます。

レポートには `goal`、`steps`（モデルのテキスト、およびツール呼び出しの場合は `tool`、`arguments`、切り詰め後の `result`）、`hypotheses`（`statement`、`test`、`outcome`）、`answer`、`stop`、`failure`、`undone`、`cleanupFailure` が含まれます。

```json
{"goal": "find which heads attend to the last tool call", "maxSteps": 6, "allowInterventions": true}
```

## 自己学習 (`train_experts`)

1 回の呼び出しで生成ゲート経由のバックグラウンド優先度でループ全体を実行し、学習処理の間モデルを占有します:

1. **タスク:** `count` + `seed` で正解が既知の整数の `+`、`-`、`*` 問題を生成します（同じシードなら同じ問題が生成されます）。代わりに `file` を指定すると JSONL 行 `{"prompt": "...", "answer": "..."}` を読み込みます。タスクの 5 分の 1（最低 1 問）はホールドアウトされ、学習には一切使用されません。
2. **収集:** モデルはチャットテンプレートを通して（thinking オフ、64 トークン）すべてのタスクに貪欲法で回答します。`teacher`（OpenAI 互換サーバーのベース URL。`teacherModel` でモデル名を指定し、`BASALT_TEACHER_API_KEY` は教師のスキーム・ホスト・ポートが `BASALT_TEACHER_URL` と一致する場合にのみ Bearer トークンとして送信されるため、クライアントが別先へキーを送信することはできません）を指定すると、教師モデルも学習タスクに回答します。
3. **検証:** 回答が保持されるのは、最後の整数（カンマ無視）が数値の正解と一致する場合、または最後の行（大文字・小文字と前後の句読点を無視）がテキストの正解と一致する（もしくは `: <answer>` で終わる）場合のみです。不正解・空・不正形式の回答は破棄されます。**未検証のものが学習されることは決してありません:** 検証に合格した回答が 0 件の場合、レポートは `verified: 0` となり、アダプターは学習されず、何も書き込まれず、モデルは一切変更されません。
4. **学習:** 検証済みのプロンプト + 回答ペアをモデルが見た通りの形式で用い、フォーク側の `LoRATrain` によって LoRA（`rank`、`learningRate` での Adam、`iterations`）を学習します。対象は `layers`（デフォルトは全層）の attention および dense または shared-expert 射影です。エキスパートごとの LoRA は利用できないため（フォーク側の `SwitchLinear` エキスパート層はアダプターを受け付けません）、`experts` を指定するとエラーで拒否されます。すでにアダプターを保持しているモデルも拒否されます。呼び出しをキャンセルすると次のイテレーションで学習が停止し、モデルは変更されないまま残ります。
5. **保存:** `adapter_config.json` + `adapters.safetensors`（mlx-lm アダプター形式）が `output` または `~/.basalt/adapters/<model fingerprint>/<timestamp>`（パーミッション 0700）に保存されます。`output` はまだ存在しないパスでなければならず、モデルディレクトリ内部のパスは拒否されます。既存のものが上書きされたり、元の重みの隣にファイルが書き込まれたりすることはありません。
6. **計測と適用:** アダプターを適用した状態でホールドアウト精度を計測し、学習用レイヤーを再び取り外したうえで、`heldOut`、`maxKL`、`maxPerplexityRise` から構築した品質ゲートを通して `applyAdapter` でアダプターを適用します。合格すれば `overlay_undo` で削除できる有効期限なしのマーク付きオーバーレイとなり、不合格ならゲートによって拒否されます。

レポートには `collected`（学習用に収集された回答数）、`verified`、`losses`（レポーティングステップごとの平均学習損失、最大 20 個）、ホールドアウトタスクでの `accuracyBefore` / `accuracyAfter`、`adapterDirectory`、およびゲートの `verdict` が記載されます。

## 対比ステアリング（「瞑想（meditation）」、#332 モード 2）

これは活性化方向の探索を目的としたものであり、自己認識（self-awareness）ではありません。モデルが自分自身を省みているわけではなく、basalt が 2 組のプロンプト集合をモデルに通し、隠れ状態の平均を引き算して、その差分が何をもたらすかを計測しているだけです。

`steer_search` は、すべてのポジティブおよびネガティブプロンプトを 1 回のプローブ付きフォワードパスで実行し、各レイヤー通過後の最終位置における残差を保持します。

- **レイヤーごとの方向:** mean(positive) − mean(negative)。`norm` はその長さ、`separation` は単位方向への射影におけるクラス平均の差（`norm` に等しい）をそれら射影のプールされた標準偏差で割った値です。最も高い分離度を持つレイヤーが最良レイヤーとなり、`direction` はその単位ベクトル（隠れ次元サイズ）となります。
- **ヘッド:** 最良レイヤーおよびその 1 つ前のレイヤーの各アテンションヘッドを順にアブレーションし（`ablate_head` 介入）、最良レイヤーにおける正負の射影ギャップがどれだけ縮小するかを `effect` として計測します。それより後のレイヤーのヘッドはその残差に影響できないため試行されません。最大 `topHeads` 個が効果の大きい順に報告されます。これはヘッドごと・プロンプトごとに 1 回のフォワードを実行するため、大きなモデルではプロンプト集合を小さく保つか、`topHeads: 0` を指定してください。
- **試行（Trials）:** 各スケールについて、最良レイヤーの後に `direction × scale` でホールドアウトプロンプトをステアリングします（研究専用の `steer` 介入）。`klDivergence` は非ステアリング実行に対する次トークン分布の平均 KL、`projectionShift` は最終レイヤー後に読み取った `direction` への射影の平均変化量です。ステアリングしたレイヤー直後では定義上そのシフト量はスケール値に一致するため、最終レイヤーの値が「押し出しの効果がどれだけ最後まで残るか」を示します。
- オーバーレイは登録されません。アブレーションとステアリングはその呼び出しの内部にのみ存在します。

`steer_commit` は、効果のあった方向を品質ゲート経由でセッション中永続化します。残差に書き込むレイヤーの密な射影（`mlp.down_proj`、なければ `feed_forward.w2`、それもなければ `self_attn.o_proj`。密な射影を持たない MoE レイヤーは拒否されます）を選択し、`positive` プロンプト群の最終位置におけるそのモジュールの平均入力 `m` を計測し、`.rankOne(module: <full module path>, input: m / (m·m), output: direction, scale: scale)` でアダプターパスを呼び出します。これにより更新量は ΔW = scale · direction ⊗ m / (m·m) となります。

この近似の性質を率直に述べると以下のとおりです:

- この更新はすべてのトークンに対して射影出力に `scale · (x·m / m·m) · direction` を加算します。これはモジュール入力 `x` の `m` への射影がポジティブ平均と一致する場合にのみステアリングベクトルと厳密に等しくなり、他のトークンでは大きくなったり小さくなったり逆向きになったりします。一方 `steer` はすべての位置に同じベクトルを加算します。
- 残差上で厳密に成り立つのは、射影出力がそのまま残差ストリームに加算される場合（Qwen や LFM などの pre-norm ブロック）のみです。射影の後にノルムが続く場合（Gemma の post-attention や post-feedforward ノルム）はベクトルが再スケーリングされ、おおよその方向のみが保たれます。フォールバックの `self_attn.o_proj` が使われた場合、ベクトルはレイヤー後の残差に到達する前に同じレイヤーの MLP も通過します。
- アダプターはゲート（`heldOut` 上の `maxKL`、`maxPerplexityRise`）を通過した場合にのみ採択されます。先に `steer_search` の試行を実行し、KL が許容範囲だったスケールをコミットしてください。


## トークン単位のトレースと条件付きアブレーション (#405)

拒否（refusal）などの振る舞いを解析する手順は、「トレース → 対比 → 条件付きアブレーション → 比較」です。

1. 対象の振る舞いを示すいくつかのプロンプトで **`trace_tokens`** を実行します。フォーク側の `ForwardProbe.headOutputs` は出力射影前（Qwen3.5 の出力ゲート前）の各ヘッドのアテンション出力を取得するため、fused attention を有効にしたまま計測できます。また `routerTopK` はレイヤーが実際に結合するエキスパートとゲート（エキスパートバイアス、グループ top-k、スケーリング込み）を取得します。トークンおよびトレース対象レイヤーごとにファイルへ記録される項目は以下のとおりです:
   - `heads`: 各ヘッド出力の L2 ノルム
   - `experts`（整数）および `gates`、`routerEntropy`（ルーターロジット上の softmax）、`routerMargin`（最大ゲート値マイナス 2 番目ゲート値）
   - `projection`: 各 `projections` エントリに対するレイヤー通過後の `residual · direction`
   - `attentionEntropy`（オプトイン、明示的アテンション計算のため低速）および `lens`/`lensProbabilities`（オプトインの top-k logit lens）

   ファイル形式: JSON ヘッダ行 1 行（`layout.floats` と `layout.ints` が列順に `{layer, field, width}` セグメントを列挙）、トークンごとに 1 行の JSON（`position`、`id`、`token`、`generated`、`ints`）、続けて `tokens × floatsPerToken` 個の float32 リトルエンディアン値。実行前に検証される上限: プロンプト + `maxTokens` ≤ 2048 トークン、レイヤーがモデル範囲内であること、トレース対象レイヤー上の隠れ次元サイズの射影が最大 16 個までであること、および推定サイズが `maxFileBytes`（≤ 64 MiB。エンコード後のサイズも書き込み前に再検証される）以下であること。
2. 対象の振る舞いを示す集合 `a` と示さない集合 `b` を用いて **`activation_contrast`** を実行します。各コンポーネントのプロンプトごとの平均活性化（ヘッドノルム、エキスパートの場合はルーティング時のみゲート値で非ルーティング時は 0）から Cohen's d と AUROC を算出し、`rateA`/`rateB` でヘッドノルムがプール平均を超えたトークン割合やエキスパートがルーティングされた割合を計数し、`onsetA`/`onsetB` で生成開始前の `onsetWindow` 個のプロンプトトークンの平均を算出します。`bestLayer` における `direction` が両集合間の残差方向となります。
3. **`when` を指定した `intervene`**: トリガーが発火した箇所（対比方向への射影が閾値を超えた、あるいはエキスパートが `gate` 以上でルーティングされた箇所）でのみ、ランク付けされたヘッドやエキスパートをアブレーションします（または負のスケールでのステアリングにより方向を減算します）。オプションとして最初のトリガーから `window` トークン間のみ適用することも可能です。アクションのレイヤーはトリガーレイヤーより後でなければなりません。トリガーは同じフォワードパス内で読み取られる（条件付きオーバーレイ 1 つ、フォワード 1 回につき GPU 同期 1 回）ため、プロンプト中・生成中を問わず、発火したそのトークン自体に編集が適用されます。一度も発火しないトリガーは、ロジットをビット単位で完全に同一に保ちます。
4. **`experiment_compare`** で、この条件付きオーバーレイを、同一コンポーネントに対する静的な `ablate_*` オーバーレイや `steer_commit` アダプターと比較します。KL、パープレキシティ、生成テキスト、および `triggerRate`（条件付き編集が適用されたトークンの割合）が出力されます。

未接続（未実装）の項目: トリガーまたはラベラーとしての System One 読み出し、サンプリング（非貪欲）トレース、チャットメッセージ形式の入力（テンプレートは呼び出し側で適用してください）、および拒否率・正解率・デコード速度をまとめて評価する専用ランナー。

## 最近の追加機能 (`v0.12`)

- **生 X-Ray トレースにおける自動 BOS 処理 (`#630`):** `trace_run`、`trace_tokens`、`experiment_compare`、`contrast`、`activation_contrast`、`steer_search`、および `TokenAttribution` が `ModelProbe.encoded(_:_:)` を共有するようになり、`encode(addSpecialTokens: true)` が `bosToken` を省略するトークナイザ（Gemma 4 など）でも位置 0 に `<bos>` が付与され、二重 BOS を起こさずに BOS アテンションシンク層（`L43–L56`）が保持されます。
- **トークンごとの logprobs、帰属解析 & ハルシネーションリスク (`#613`、`#614`):** `POST /v1/xray/tokens` および生成ルートが、トークンごとの logprobs、top-k エントロピー、レイヤー/ヘッド/MoE 帰属、ハルシネーションリスクシグナルを公開します。
- **モノグラフ 3 Model X-Ray (Glass-Box) / `xray` (`glassbox`) スイート (`#1175`–`#1204`):** `basalt xray` (`glassbox`)、`basalt additive`、MCP ツール（`additive_model`、`additive_neural`、グループ `xray`）、および `POST /v1/xray/*` / `/v1/explain/*` / `/v1/additive/*` で Appendix C の 28/28 手法を提供。
- **メカニズム手術 & 影響度帰属 (`#600`、`#622`):** GQA KV グループパッチング、認知ヌルスペース射影、アンチステアリングガード、`MAO-SNMF` 特徴量分解、`Score d'influence` ヘッド帰属（`HeadInfluenceCore`）、および温度スケーリングルーティング（`CalibratedRouterGate`）。
- **HITL ガバナンス (`#626`):** `HITLGovernanceCore` / `HITLApprovalActor` が、LAAS-CNRS `SymbolicKnowledgeGraph` と連携して `/v1/mcp/approvals` 経由で高影響な MCP アクションにゲート制御をかけます。
