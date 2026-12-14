<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — your Mac is the AI lab now.

> Serve, train, quantize, compose and dissect open LLMs, VLMs, image/video/music DiTs, segmentation, neural TTS, ASR and OCR models on Apple Silicon. One Swift 6.4 binary speaks the **OpenAI API, the Anthropic API and MCP**, with a native macOS 27 Liquid Glass app on top. No Python at runtime. No cloud unless you ask for it.

**English** · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **Monograph 1:** [Evolution of neural network architectures, 1958–2027](docs/monograph/evo.en.md) by Aleksei Boklag, in 9 languages ([all](docs/monograph/README.md)) · checklist [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monograph 2:** [Chronological evolution of neural network fine-tuning methods, 2018–2027](docs/monograph/finetune.en.md) by Aleksei Boklag, in 9 languages ([all](docs/monograph/README.md)) · checklist [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monograph 3:** [Interpretability via feature interactions and additive models, 2006–2027](docs/monograph/additive.en.md) by Aleksei Boklag, in 9 languages ([all](docs/monograph/README.md)) · checklist [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Open models basalt runs: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Runs open-weight models on Apple Silicon. Logit-verified families below; verified packs live in <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (see <a href="docs/models.md#verified-models">docs/models.md</a>). Anthropic's models are closed-weight and not in the hive; the Anthropic <i>API</i> is supported so Claude Code talks directly to local models.</sub></p>

**Five things in one repo:** a local inference server speaking OpenAI/Anthropic/MCP, universal any-to-any quantization & LoRA/PV-MACaQ training, declarative multi-model `basalt compose`, a live **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) microscope, and a native macOS 27 Liquid Glass app.

### What's new in v0.18.0 ([changelog](CHANGELOG.md))

- **Wave-2 Top-25 real-weight verified models ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Verified real-weight pipelines for `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage` (embedded `.cact` tokenizer + vision encoder), `Kandinsky-ImageSR-2.0` (split/unified VAE), `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, and `Theta-3B`.
- **Flagship PV-MACaQ packs & Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s resident; `13.2 GB` / `26.5` tok/s with `--expert-streaming` and `202` tok/s prefill) now ships full `PromptCache` prefix reuse + `Model X-Ray (Glass-Box)` `ForwardProbe`; joined by `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON` U-Net upcycling, and `MACaQ` fused Metal flip kernel + 3D MoE GGUF support.
- **`TS Solver v3` reaches 95.0% mastery ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` achieves **95.0%** 7-bucket mastery across the reasoning and puzzle benchmark suite.
- **Adaptive runtime, `.bslt` RFC-001 & Monograph 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, frozen 16 KiB-aligned `.bslt` [RFC-001](docs/rfc/RFC-001.md) container, `BasaltAdditiveMLX`, and complete `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) attribution across CLI, REST, and MCP.

### Golden-tested reference models

Checked on every inference change by [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) (per-family reference logits in [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits)):

| Golden-tested model | Class | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 experts, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### One-click launch (`Run with Basalt` · 65+ verified packs on [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Every model card carries a **Run with Basalt** button ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) opening `Basalt.app` via `basalt://run?model=...` or printing the exact CLI command:

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; `13.2 GB` streaming), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 GB`, vision + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Single-cell biology `CellGemma-E4B` 4-bit PV-MACaQ with gene-vocab guard | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT daily driver for chat, vision and audio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense 3.2 bpw PV-MACaQ for 24 GB Macs (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`, `64–75` tok/s with switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in `37.7 GB` streamed from SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary (`7.4 GB`, `27.1` tok/s with `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Recommended 24 GB Compose stack (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>More verified models (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verified (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense 4-bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (`10.0 GB`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO native i-quant (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, golden-verified (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B hybrid conv/attention (`156–170` tok/s, `1.16 GB` GPU peak) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B vision-language (`138–157` tok/s, `1.72 GB` GPU peak, verified OCR) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 44.1 kHz neural TTS across 43 languages (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | Vision-encoder OCR with official 768 tiling (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B local System One decider (`98.9%` acc, `−77%` LLM tokens) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inference, Multimodal & Streaming

- **Drop-in APIs for your tools.** Point Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDKs, Continue, Cline, aider, Claude Desktop, and Cursor (via MCP with `--mcp-enable`/`--mcp-disable`) straight at your Mac.
- **Fast on 24 GB Apple Silicon.** On M4 Pro 24 GB: `Flint-40B-A2.5B` hits `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`), and `Ternary Bonsai 2 27B` `27.1` tok/s with `--mtp` (`7.4 GB`).
- **Models larger than RAM, zero swap.** `--expert-streaming` streams MoE experts from NVMe via coalesced AIO (`Qwen3.6-35B-A3B-8bit` 37.7 GB at `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` in `13.2 GB` at `26.5` tok/s), paired with prefix-tree `PromptCache`, 2–8-bit KV quantization (`kvarn`, `qjl`, `turbo4`, `polar4`), and prompt-lookup speculative decoding (`1.8–3.6×` on code edits).
- **Verified real-weight multimodal stack.** Image/video/audio/vision backends verified on real weights: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, and `DeepSeek-OCR-2`.

Details: [REST API](docs/rest-api.md) · [integrations](docs/integrations.md) · [commands and flags](docs/commands.md) · [models](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Training & Quantization

- **Universal any-to-any converter (`basalt models convert`).** Convert across `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (dense, MoE, and 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw), and `GSQ-RCO` — wired identically across CLI, REST `/v1/models/convert*`, and macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ.** Alternates continuous scale/bias updates with discrete Hessian flip-refinement over Walsh–Hadamard blocks (now accelerated by a fused Metal flip kernel): on `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` cuts RAM `33%` and speeds up decode `+52%` with exact `4/5` Ladder parity.
- **LoRA / PHM / OFT, `PHOTON` upcycling & quality-gated serving.** Run `basalt models train`, `distill`, `cluster`, and time-sliced MCP `train_experts` with automatic bit-for-bit rollback if held-out KL or perplexity regresses.

Details: [training commands](docs/commands.md) · [self-training & quality gate](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) & Governance

- **Declarative multi-model systems.** Combine local and cloud models, RAM deduplication, `resident` / `on-demand` / `sequential` modes, `LANTERN` semantic cache, `HITL` approval gate (`/v1/mcp/approvals`), and `SymbolicKnowledgeGraph` in one YAML file.
- **117 built-in profiles (`16–256 GB` Macs).** Size before download (`basalt compose plan`), launch in one command (`basalt compose up 24gb-voice-zonos`), hot-reload diffs, and benchmark declaratively (`compose bench`).

Details: [compose reference](docs/compose.md) · [pipelines](docs/pipelines.md) · [cloud decisions](docs/cloud-decisions.md)

## Research: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Live introspection & Monograph 3 (`28 / 28`).** Inspect running models via `basalt xray` (`glassbox`), `POST /v1/xray/*`, and MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, Belnap `SIXTEEN_3` epistemic states, Marchenko–Pastur spectra, OpenMetrics).
- **Reversible surgery (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, and `introspect` — every change is an undoable in-memory overlay with TTL and audit journal; weights on disk are never touched.
- **Executable benchmarks.** Official 5-rung coding ladder (including Earth-to-Moon lunar mission), ARC-AGI pass@2, and `TS Solver v3` (**95.0%** 7-bucket mastery).

Details: [Model X-Ray (Glass-Box) & research tools](docs/research-tools.md) · [research foundations (95+ papers)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md)

## Basalt for Mac

Native macOS 27 Liquid Glass SwiftUI app (EN/RU) on a supervised engine: 257 ms warm window, 0 idle wakeups, `ConvertModelSheet`, Hugging Face Xet browser, Compose Profiles (`⌥⌘C`), local voice, `⌥Space` quick ask, and `basalt://run?model=...` 1-click links.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose profile active on the engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat with the inspector open" width="49%"></picture></p>

Details: [Basalt for Mac](docs/mac-app.md)

---

## Quick start

Requirements: macOS 27+, Apple Silicon M1–M4, 2–38 GB disk depending on the model (source builds need Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; see [docs/install.md](docs/install.md)).

**Prebuilt Apple Silicon binary (no Xcode needed):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew & Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # picks a model that fits your Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# in another terminal: Claude Code backed by your local GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE streaming, Compose & Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Community verification for `> 81B` models

The maintainer test bench is a 24 GB Apple Silicon Mac, so architectures exceeding **81B total parameters** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) ship with unit/tiny-fixture parity (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) and depend on **community real-weight runs** on 64–512 GB Macs (or large-NVMe `--expert-streaming` rigs). Open a [Community Model Verification issue](.github/ISSUE_TEMPLATE/community-model-verification.yml) or attach the checklist below (full guide in [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Community Verification Checklist & Metrics Template (&gt; 81B Models)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Real weights loaded (zero stub) · [ ] `basalt explain` UMA ≤ 0.85 working set · [ ] Zero OOM/Metal errors · [ ] `nonfinite_markers = 0` · [ ] Coherent multi-turn + prefix-cache reuse
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Documentation

> Localized docs under `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Topic | Doc |
|---|---|
| Install, requirements, build from source, `./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI commands, `serve` flags, `basalt xray` (`glassbox`), prompt cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, Converter, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDKs, MCP for Claude Desktop & Cursor | [docs/integrations.md](docs/integrations.md) |
| Verified models, `goodmai` Hub stack & downloading | [docs/models.md](docs/models.md) |
| Benchmarks, coding ladder, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose reference, pipelines & cloud decisions | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt for Mac & `basalt://` deep links | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetry, experiments, self-training, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Research foundations (95+ papers) & architecture | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Cloud guides (OpenRouter, cost, model comparison) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Working with AI agents, roadmap, privacy | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Contributing & changelog | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## License

[MIT](LICENSE) © 2026 goodmai

Model weights are **not** covered by this license — each model on HuggingFace carries its own terms.
