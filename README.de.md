<p align="center"><img src="images/logo.svg" alt="basalt Logo" width="128"></p>

# basalt — dein Mac ist jetzt das KI-Labor.

> Betreibe, trainiere, quantisiere, orchestriere und durchleuchte offene LLMs, VLMs, Bild-/Video-/Musik-DiTs, Segmentierung, neuronales TTS, ASR und OCR auf Apple Silicon. Ein einziges Swift-6.4-Binary spricht **OpenAI API, Anthropic API und MCP** — inklusive nativer macOS-27-Liquid-Glass-App. Kein Python zur Laufzeit. Keine Cloud ohne deine Zustimmung.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · **Deutsch** · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Nicht verbunden mit [jesdga95/basalt](https://github.com/jesdga95/basalt).** Dieses Projekt — goodmai/basalt, Swift und MLX für Apple Silicon, entwickelt seit April 2026 — steht in keiner Verbindung zur gleichnamigen C++/CUDA-Engine für NVIDIA-GPUs vom Oktober 2026. Eine Umbenennung folgt in einem späteren Release.

📖 **Monografie 1:** [Evolution neuronaler Netzarchitekturen, 1958–2027](docs/monograph/README.md), Aleksei Boklag, in 9 Sprachen · Checkliste [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografie 2:** [Chronologische Evolution von Fine-Tuning-Methoden, 2018–2027](docs/monograph/README.md), Aleksei Boklag, in 9 Sprachen · Checkliste [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografie 3:** [Additive Modelle und Merkmalsinteraktionen, 2006–2027](docs/monograph/README.md), Aleksei Boklag, in 9 Sprachen · Checkliste [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=de)

<p align="center"><img src="images/models-hive.svg" alt="Offene Modelle in basalt" width="240"></p>

**Fünf Werkzeuge in einem Repo:** lokaler OpenAI/Anthropic/MCP-Server, universeller Any-to-Any-Konverter & LoRA/PV-MACaQ-Training, deklaratives `basalt compose`, Live-Mikroskop **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) und native macOS-27-Liquid-Glass-App.

### Neu in v0.18.0 ([Änderungsprotokoll](CHANGELOG.md))

- **Wave-2 Top-25 Modelle mit echten Gewichten verifiziert ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Verifizierte Pipelines für `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` und `Theta-3B`.
- **Flaggschiff-PV-MACaQ-Pakete & Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s) bietet `PromptCache`-Präfix-Reuse und `Model X-Ray (Glass-Box)` `ForwardProbe`; dazu `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON` und Fused-Metal-Flip-Kernel + 3D-MoE-GGUF für `MACaQ`.
- **`TS Solver v3` erreicht 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` erzielt **95.0%** über alle 7 Benchmark-Buckets.
- **Adaptive Runtime, `.bslt` RFC-001 & Monografie 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX` und vollständiges `Model X-Ray (Glass-Box)` / `xray` (`glassbox`).

### Golden-Logits-Referenzmodelle

| Golden-Modell | Klasse | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | Sliding-Window + Full Attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybride Linear/Full-Attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybride Conv + Attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Ein-Klick-Start (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Modell / Stack | Rolle & Bedarf auf 24-GB-Mac | Start |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=de) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, Vision + Chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=de) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Einzelzellbiologie `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=de) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT Allrounder: Chat, Vision & Audio (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=de) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=de) |
| [`24gb-voice-zonos`](docs/i18n/de/compose.md) | Empfohlener 24-GB-Compose-Stack (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=de) |

---

## Überblick

- **Inferenz, Multimodalität & Streaming:** OpenAI/Anthropic/MCP für Claude Code, OpenAI SDK & Cursor; `--expert-streaming` streamt MoEs > RAM ohne Swap; echte Gewichte für `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS` und `DeepSeek-OCR-2`.
- **Training & Quantisierung:** Universeller Konverter `basalt models convert`, PV-MACaQ (Fused-Metal-Flip-Kernel), LoRA/PHM/OFT und `PHOTON`.
- **Compose & Model X-Ray (Glass-Box) (`xray` / `glassbox`):** 117 Profile (`16–256 GB`), HITL-Governance, `28 / 28` Methoden aus Monografie 3 (`basalt xray`, `POST /v1/xray/*`, MCP) und reversible Chirurgie `--research-tools`.
- **Basalt for Mac:** Native macOS-27-Liquid-Glass-App mit `ConvertModelSheet`, HF-Xet-Browser und `basalt://`-Links.

## Schnellstart

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## Community-Verifikation für `> 81B`-Modelle

Das Maintainer-Testgerät ist ein 24-GB-Apple-Silicon-Mac; Architekturen über **81B Parameter** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`) sind per Unit-/Tiny-Fixture-Parität geprüft und benötigen Community-Läufe auf 64–512-GB-Macs ([Community-Formular](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Checkliste &amp; Metrik-Vorlage (&gt; 81B-Modelle)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Echte Gewichte (kein Stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Keine OOM/Metal-Fehler · [ ] `nonfinite_markers = 0` · [ ] Kohärenter Multi-Turn + Prefix-Cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Dokumentation

[Installation](docs/i18n/de/install.md) · [Befehle & `basalt xray` (`glassbox`)](docs/i18n/de/commands.md) · [REST API](docs/i18n/de/rest-api.md) · [Integrationen](docs/i18n/de/integrations.md) · [Modelle](docs/i18n/de/models.md) · [Benchmarks](docs/i18n/de/benchmarks.md) · [Compose](docs/i18n/de/compose.md) · [Basalt for Mac](docs/i18n/de/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/de/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Lizenz

[MIT](LICENSE) © 2026 goodmai — Modellgewichte unterliegen ihren jeweiligen HuggingFace-Lizenzen.
