<p align="center"><img src="images/logo.svg" alt="basalt ロゴ" width="128"></p>

# basalt — あなたの Mac がそのまま AI ラボになる。

> Apple Silicon 上でオープンな LLM、VLM、画像/動画/音楽 DiT、セグメンテーション、ニューラル TTS、ASR、OCR を推論・学習・量子化・構成・解剖できます。単一の Swift 6.4 バイナリが **OpenAI API・Anthropic API・MCP** に対応し、ネイティブ macOS 27 Liquid Glass アプリを搭載。ランタイムに Python 不要、クラウド不要。

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · **日本語** · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Web — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **[jesdga95/basalt](https://github.com/jesdga95/basalt) とは無関係です。** 本プロジェクト（goodmai/basalt、Apple Silicon 向け Swift + MLX、2026 年 4 月より開発）は、2026 年 10 月に同名を採用した NVIDIA GPU 向け C++/CUDA エンジンとは関係ありません。今後のリリースで新しい名称へ移行予定です。

📖 **モノグラフ 1:** [ニューラルネットワーク・アーキテクチャの進化（1958–2027）](docs/monograph/evo.ja.md)（Aleksei Boklag 著、9 言語版・[一覧](docs/monograph/README.md)）· チェックリスト [#816](https://github.com/goodmai/basalt/issues/816)

📖 **モノグラフ 2:** [ファインチューニング手法の編年史的進化（2018–2027）](docs/monograph/finetune.ja.md)（Aleksei Boklag 著、9 言語版・[一覧](docs/monograph/README.md)）· チェックリスト [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **モノグラフ 3:** [加法モデルと特徴量相互作用による解釈可能性（2006–2027）](docs/monograph/additive.ja.md)（Aleksei Boklag 著、9 言語版・[一覧](docs/monograph/README.md)）· チェックリスト [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=ja)

<p align="center"><img src="images/models-hive.svg" alt="basalt 対応オープンモデル" width="240"></p>

**1 つのリポジトリに 5 つの機能:** OpenAI/Anthropic/MCP ローカル推論サーバー、ユニバーサル any-to-any 量子化 & LoRA/PV-MACaQ 学習、宣言的マルチモデル `basalt compose`、ライブ **Model X-Ray (Glass-Box)**（`xray` / `glassbox`）顕微鏡、そしてネイティブ macOS 27 Liquid Glass アプリ。

### v0.18.0 の新機能（[変更履歴](CHANGELOG.md)）

- **Wave-2 Top-25 実ウェイト検証済みモデル（[#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)）。** `Ideogram-4.6-dev`（Qwen3-VL + Flux2 VAE）、`LTX-2.5`（48L AV-DiT + 3D VAE）、`Cactus-Compute/mirage`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain`、`Theta-3B` を実ウェイトで検証。
- **フラッグシップ PV-MACaQ & Glass-Box `Qwen4`（[#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)）。** `Qwen4-35B-A3B-PV-MACaQ-3bit`（`16.1 GB`、`34.3–37.7` tok/s）が `PromptCache` と `Model X-Ray (Glass-Box)` `ForwardProbe` に対応。さらに `gemma-4-26B-A4B-it-PV-MACaQ-4bit`、`cellgemma-e4b-PV-MACaQ-4bit`、`cohere_asr_v2`、`Amazon-FMR/Ergo` MXFP4、`PHOTON`、および `MACaQ` 融合 Metal flip カーネル + 3D MoE GGUF を追加。
- **`TS Solver v3` が 95.0% を達成（[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)）。** `ckpt-95` が 7 バケット推論スイートで **95.0%** を記録。
- **適応ランタイム、`.bslt` RFC-001 & モノグラフ 3（`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)）。** `basalt explain`、`basalt lock`、`.bslt`、`BasaltAdditiveMLX`、および `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）全機能を CLI/REST/MCP へ統合。

### ゴールデン検証済みリファレンスモデル

| ゴールデン検証済みモデル | クラス | フィクスチャ |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | スライディングウィンドウ + フルアテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | ハイブリッド linear/full アテンション、dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | ハイブリッド conv + アテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU、MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### ワンクリック起動（`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)）

| モデル / スタック | 24 GB Mac での役割と使用メモリ | 起動 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ（`16.1 GB`、`34.3–37.7` tok/s）、PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ja) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ（`~15 GB`、ビジョン + チャット） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=ja) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 単一細胞生物学 `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=ja) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 普段使い：チャット・画像・音声（`~7.6 GB`、Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=ja) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ、Ladder `5/5`（`11.5–12.4 GB`、`15.6–16.7` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ja) |
| [`24gb-voice-zonos`](docs/i18n/ja/compose.md) | 24 GB 推奨 Compose スタック（チャット + ZONOS3 TTS） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=ja) |

---

## 主な機能

- **推論・マルチモーダル・ストリーミング:** Claude Code / OpenAI SDK / MCP 互換。`--expert-streaming` で RAM を超える MoE をスワップ 0 で実行。実ウェイト検証済み：`Ideogram-4.6-dev`、`LTX-2.5`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`/`SAM3DBody`、`mirage`、`UniversalBrain`、`Theta-3B`、`ZONOS3`、`Kokoro`、`F5-TTS`、`DeepSeek-OCR-2`。
- **学習と量子化:** `basalt models convert` ユニバーサル変換、PV-MACaQ（融合 Metal flip カーネル）、LoRA/PHM/OFT、`PHOTON`。
- **Compose & Model X-Ray (Glass-Box)（`xray` / `glassbox`）:** 117 プロファイル（`16–256 GB`）、HITL ガバナンス、モノグラフ 3 の `28 / 28` 手法（`basalt xray`、`POST /v1/xray/*`、MCP）、可逆メモリ編集 `--research-tools`。
- **Basalt for Mac:** `ConvertModelSheet`・Xet ブラウザ・`basalt://` 対応の macOS 27 Liquid Glass ネイティブアプリ。

## クイックスタート

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## `> 81B` モデルのコミュニティ検証

メンテナー検証機は 24 GB Apple Silicon Mac のため、**81B 超**のモデル（`Amazon-FMR/Ergo` 1.1T、`DeepSeek-V4`、`GigaChat3.5-Omni`、`Edge0`）は unit/tiny-fixture で検証され、64–512 GB Mac でのコミュニティ実測を募集しています（[コミュニティ検証フォーム](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)）：

<details><summary>&gt; 81B モデル検証チェックリスト &amp; メトリクス雛形</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] 実ウェイト読み込み（stub なし）· [ ] `basalt explain` UMA ≤ 0.85 · [ ] OOM/Metal エラー 0 · [ ] `nonfinite_markers = 0` · [ ] マルチターン整合 & prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## ドキュメント

[インストール](docs/i18n/ja/install.md) · [コマンド & `basalt xray` (`glassbox`)](docs/i18n/ja/commands.md) · [REST API](docs/i18n/ja/rest-api.md) · [連携](docs/i18n/ja/integrations.md) · [モデル](docs/i18n/ja/models.md) · [ベンチマーク](docs/i18n/ja/benchmarks.md) · [Compose](docs/i18n/ja/compose.md) · [Basalt for Mac](docs/i18n/ja/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/ja/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## ライセンス

[MIT](LICENSE) © 2026 goodmai — モデルウェイトは各 HuggingFace ライセンスに従います。
