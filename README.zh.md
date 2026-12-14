<p align="center"><img src="images/logo.svg" alt="basalt 标志" width="128"></p>

# basalt — 你的 Mac 现在就是 AI 实验室。

> 在 Apple Silicon 上部署、训练、量化、编排并透视开源 LLM、VLM、图像/视频/音乐 DiT、分割模型、神经 TTS、ASR 与 OCR。单一 Swift 6.4 二进制同时提供 **OpenAI API、Anthropic API 与 MCP**，并配套原生 macOS 27 Liquid Glass 应用。运行时零 Python，默认完全离线。

[English](README.md) · [Русский](README.ru.md) · **中文** · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[官网 — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **与 [jesdga95/basalt](https://github.com/jesdga95/basalt) 无任何关联。** 本项目（goodmai/basalt，面向 Apple Silicon 的 Swift + MLX 工具栈，自 2026 年 4 月开发）与 2026 年 10 月出现的同名 NVIDIA GPU C++/CUDA 推理引擎无关，后续版本将启用新名称。

📖 **专著 1：**[神经网络架构的演进（1958–2027）](docs/monograph/evo.zh.md)，作者 Aleksei Boklag，9 种语言版本（[全部](docs/monograph/README.md)）· 清单 [#816](https://github.com/goodmai/basalt/issues/816)

📖 **专著 2：**[大型神经网络微调方法的编年体演化（2018–2027）](docs/monograph/finetune.zh.md)，作者 Aleksei Boklag，9 种语言版本（[全部](docs/monograph/README.md)）· 清单 [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **专著 3：**[加性模型与特征交互：机器学习可解释性（2006–2027）](docs/monograph/additive.zh.md)，作者 Aleksei Boklag，9 种语言版本（[全部](docs/monograph/README.md)）· 清单 [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=zh)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/zh/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/zh/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/zh/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/zh/benchmarks.md#benchmarks)

<p align="center"><img src="images/models-hive.svg" alt="basalt 支持的开源模型：Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>

**五位一体：** OpenAI/Anthropic/MCP 本地推理服务、通用任意格式量化与 LoRA/PV-MACaQ 训练、声明式多模型 `basalt compose`、实时 **Model X-Ray (Glass-Box)**（`xray` / `glassbox`）模型显微镜，以及原生 macOS 27 Liquid Glass 桌面应用。

### v0.18.0 新特性（[更新日志](CHANGELOG.md)）

- **Wave-2 Top-25 真实权重验证模型（[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1258](https://github.com/goodmai/basalt/issues/1258)、[#1260](https://github.com/goodmai/basalt/issues/1260)、[#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)）。** 完成 `Ideogram-4.6-dev`（Qwen3-VL + Flux2 VAE）、`LTX-2.5`（48L AV-DiT + 3D VAE）、`Cactus-Compute/mirage`（内置 `.cact` 分词器与视觉编码器）、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`UniversalBrain` 与 `Theta-3B` 实测权重管线。
- **旗舰 PV-MACaQ 量化包与 Glass-Box `Qwen4`（[#1262](https://github.com/goodmai/basalt/pull/1262)、[#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)）。** `Qwen4-35B-A3B-PV-MACaQ-3bit`（`16.1 GB`，常驻 `34.3–37.7` tok/s；流式 `13.2 GB` / `26.5` tok/s）现已支持 `PromptCache` 前缀复用与 `Model X-Ray (Glass-Box)` `ForwardProbe`；同步上线 `gemma-4-26B-A4B-it-PV-MACaQ-4bit`、`cellgemma-e4b-PV-MACaQ-4bit`、`cohere_asr_v2`、`Amazon-FMR/Ergo` MXFP4、`PHOTON` U-Net 升级及 `MACaQ` 融合 Metal flip 内核与 3D MoE GGUF 支持。
- **`TS Solver v3` 达到 95.0% 掌握率（[#1067](https://github.com/goodmai/basalt/issues/1067)、[#1278](https://github.com/goodmai/basalt/pull/1278)）。** `ckpt-95` 在 7 桶推理基准上达到 **95.0%**。
- **自适应运行时、`.bslt` RFC-001 与专著 3 全覆盖（`28 / 28`，[#1175](https://github.com/goodmai/basalt/issues/1175)、[#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)）。** `basalt explain`、`basalt lock`、`.bslt` 容器、`BasaltAdditiveMLX` 与全套 `Model X-Ray (Glass-Box)` / `xray`（`glassbox`）归因。

### Golden Logits 基准验证模型

| 基准验证模型 | 架构类型 | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | 滑动窗口 + 全局注意力，MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | 混合线性/全局注意力，稠密 | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | 混合卷积 + 注意力，MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2，稠密 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU，MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### 一键启动（`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) 65+ 验证模型）

| 模型 / 组合栈 | 24 GB Mac 用途与显存占用 | 启动 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ（`16.1 GB`，`34.3–37.7` tok/s），PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=zh) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ（`~15 GB`，视觉 + 对话） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=zh) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 单细胞生物学 `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=zh) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 日常主力：对话、视觉与音频（`~7.6 GB`，Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=zh) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B 稠密 3-bit PV-MACaQ，Ladder `5/5`（`11.5–12.4 GB`，`15.6–16.7` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=zh) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | `37.7 GB` 35B MoE NVMe 零 swap 流式推理（`8.77` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=zh) |
| [`24gb-voice-zonos`](docs/i18n/zh/compose.md) | 24 GB 推荐 Compose 语音栈（对话 + ZONOS3 TTS） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=zh) |

---

## 核心能力速览

- **推理与多模态：** 兼容 Claude Code（`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`）、OpenAI SDK 与 MCP；24 GB M4 Pro 上 `Flint-40B-A2.5B` 达 `67.0` tok/s，`--expert-streaming` 支持超出内存的 MoE 零 swap 流式推理；真实权重覆盖 `Ideogram-4.6-dev`、`LTX-2.5`、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`/`SAM3DBody`、`mirage`、`UniversalBrain`、`Theta-3B`、`ZONOS3`、`Kokoro`、`F5-TTS` 与 `DeepSeek-OCR-2`。
- **训练与量化：** `basalt models convert` 通用任意格式转换（`affine`/`mxfp4`/`nvfp4`/`nf4`/`MACaQ`/`FlatQuant`/`SINQ`/`QTIP`/`GSQ-RCO`），PV-MACaQ 融合 Metal flip 内核，以及 LoRA/PHM/OFT、`PHOTON` 与质量门控在线蒸馏。
- **Compose 编排：** 单一 `basalt.yaml` 管理多模型、117 套硬件配置（16–256 GB）、`LANTERN` 语义缓存与 `HITL` 审批门控。
- **Model X-Ray (Glass-Box)（`xray` / `glassbox`）：** `basalt xray`、`POST /v1/xray/*` 与 MCP 完整覆盖专著 3 的 `28 / 28` 项可解释机制（`SARM`、`SHAP-RM`、`Poly/Odd/ProxySHAP`、`CausalPC`、`BasaltAdditiveMLX`），并支持 `--research-tools` 可逆内存手术。
- **Basalt for Mac：** 原生 macOS 27 Liquid Glass 应用，支持 `ConvertModelSheet`、Xet 下载、`⌥⌘C` 编排与 `basalt://` 一键启动。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app Compose" width="49%"></picture></p>

---

## 快速开始

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt
basalt onboard
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest
```

## `> 81B` 模型社区验证清单

维护者测试机为 24 GB Apple Silicon Mac，超过 **81B 参数**的架构（如 `Amazon-FMR/Ergo` 1.1T、`DeepSeek-V4`、`GigaChat3.5-Omni` 432B、`Edge0`）在仓库内通过 unit/tiny-fixture 校验，欢迎 64–512 GB Mac 社区用户提交真实权重验证（[社区验证表单](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)）：

<details><summary>&gt; 81B 模型社区验证清单与指标模板</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] 真实权重加载（零 stub）· [ ] `basalt explain` UMA ≤ 0.85 · [ ] 零 OOM/Metal 报错 · [ ] `nonfinite_markers = 0` · [ ] 多轮连贯与 prefix-cache 复用
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## 文档索引

[安装](docs/i18n/zh/install.md) · [命令与 `basalt xray` (`glassbox`)](docs/i18n/zh/commands.md) · [REST API](docs/i18n/zh/rest-api.md) · [集成指南](docs/i18n/zh/integrations.md) · [模型列表](docs/i18n/zh/models.md) · [基准测试](docs/i18n/zh/benchmarks.md) · [Compose](docs/i18n/zh/compose.md) · [Basalt for Mac](docs/i18n/zh/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/zh/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## 许可证

[MIT](LICENSE) © 2026 goodmai — 模型权重遵循其在 HuggingFace 上的各自许可协议。
