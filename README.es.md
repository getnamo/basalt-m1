<p align="center"><img src="images/logo.svg" alt="logo de basalt" width="128"></p>

# basalt — tu Mac ahora es el laboratorio de IA.

> Sirve, entrena, cuantiza, orquesta y disecciona LLMs, VLMs, DiTs de imagen/vídeo/música, segmentación, TTS neuronal, ASR y OCR abiertos en Apple Silicon. Un único binario Swift 6.4 habla **OpenAI API, Anthropic API y MCP**, con una app nativa macOS 27 Liquid Glass encima. Sin Python en ejecución. Sin nube salvo que lo pidas.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · **Español** · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Web — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Sin afiliación con [jesdga95/basalt](https://github.com/jesdga95/basalt).** Este proyecto — goodmai/basalt, Swift y MLX para Apple Silicon, en desarrollo desde abril de 2026 — no tiene relación con el motor C++/CUDA para GPUs NVIDIA que adoptó el mismo nombre en octubre de 2026. Cambiaremos a un nombre nuevo en una futura versión.

📖 **Monografía 1:** [Evolución de las arquitecturas de redes neuronales, 1958–2027](docs/monograph/evo.es.md), Aleksei Boklag, en 9 idiomas ([todos](docs/monograph/README.md)) · lista [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografía 2:** [Evolución cronológica de los métodos de ajuste fino, 2018–2027](docs/monograph/finetune.es.md), Aleksei Boklag, en 9 idiomas ([todos](docs/monograph/README.md)) · lista [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografía 3:** [Modelos aditivos e interacciones de características, 2006–2027](docs/monograph/additive.es.md), Aleksei Boklag, en 9 idiomas ([todos](docs/monograph/README.md)) · lista [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=es)

<p align="center"><img src="images/models-hive.svg" alt="Modelos abiertos en basalt" width="240"></p>

**Cinco herramientas en un repositorio:** servidor local OpenAI/Anthropic/MCP, conversor universal any-to-any y entrenamiento LoRA/PV-MACaQ, `basalt compose` declarativo, microscopio en vivo **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) y app nativa macOS 27 Liquid Glass.

### Novedades en v0.18.0 ([registro de cambios](CHANGELOG.md))

- **Modelos Wave-2 Top-25 verificados con pesos reales ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Pipelines reales para `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` y `Theta-3B`.
- **Paquetes PV-MACaQ y Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s) añade `PromptCache` y `Model X-Ray (Glass-Box)` `ForwardProbe`, junto a `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON` y kernel Metal flip + 3D MoE GGUF para `MACaQ`.
- **`TS Solver v3` alcanza 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` logra **95.0%** en los 7 bloques de evaluación.
- **Runtime adaptativo, `.bslt` RFC-001 y Monografía 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX` y suite `Model X-Ray (Glass-Box)` / `xray` (`glassbox`).

### Modelos verificados con golden logits

| Modelo golden | Clase | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | atención híbrida linear/full, denso | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | conv + atención híbrida, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Lanzamiento en un clic (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Modelo / Stack | Uso y memoria en Mac 24 GB | Lanzar |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=es) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, visión + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=es) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biología unicelular `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=es) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT diario: chat, visión y audio (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=es) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B denso 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=es) |
| [`24gb-voice-zonos`](docs/i18n/es/compose.md) | Stack Compose recomendado 24 GB (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=es) |

---

## Capacidades clave

- **Inferencia, multimodalidad y streaming:** APIs OpenAI/Anthropic/MCP listas para Claude Code, OpenAI SDK y Cursor; `--expert-streaming` ejecuta MoE mayores que RAM sin swap; pesos reales para `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS` y `DeepSeek-OCR-2`.
- **Entrenamiento y cuantización:** conversor universal `basalt models convert` (`affine`/`mxfp4`/`nvfp4`/`nf4`/`MACaQ`/`FlatQuant`/`SINQ`/`QTIP`/`GSQ-RCO`), PV-MACaQ con kernel Metal flip, LoRA/PHM/OFT y `PHOTON`.
- **Compose y Model X-Ray (Glass-Box) (`xray` / `glassbox`):** 117 perfiles (`16–256 GB`), gobernanza HITL, `28 / 28` métodos de interpretabilidad de la Monografía 3 (`basalt xray`, `POST /v1/xray/*`, MCP) y cirugía reversible `--research-tools`.
- **Basalt para Mac:** app nativa macOS 27 Liquid Glass con `ConvertModelSheet`, navegador HF Xet y enlaces `basalt://`.

## Inicio rápido

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## Verificación comunitaria para modelos `> 81B`

El banco de pruebas del mantenedor es un Mac de 24 GB UMA; las arquitecturas `> 81B` (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`) incluyen paridad unit/tiny-fixture y requieren ejecuciones comunitarias en Macs de 64–512 GB ([formulario comunitario](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Lista de verificación y plantilla de métricas (&gt; 81B)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Pesos reales (sin stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Sin errores OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multi-turno coherente + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Documentación

[Instalación](docs/i18n/es/install.md) · [Comandos y `basalt xray` (`glassbox`)](docs/i18n/es/commands.md) · [REST API](docs/i18n/es/rest-api.md) · [Integraciones](docs/i18n/es/integrations.md) · [Modelos](docs/i18n/es/models.md) · [Benchmarks](docs/i18n/es/benchmarks.md) · [Compose](docs/i18n/es/compose.md) · [Basalt para Mac](docs/i18n/es/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/es/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Licencia

[MIT](LICENSE) © 2026 goodmai — los pesos de modelos se rigen por sus propias licencias en HuggingFace.
