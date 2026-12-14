<p align="center"><img src="images/logo.svg" alt="логотип basalt" width="128"></p>

# basalt — теперь ваш Mac стал ИИ-лабораторией.

> Запускайте, дообучайте, квантуйте, оркестрируйте и исследуйте открытые LLM, VLM, image/video/music DiT, модели сегментации, нейронный TTS, ASR и OCR на Apple Silicon. Один бинарник на Swift 6.4 говорит на **OpenAI API, Anthropic API и MCP**, а сверху работает нативное приложение macOS 27 Liquid Glass. Без Python в рантайме. Без облака, пока сами не попросите.

[English](README.md) · **Русский** · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Сайт — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Не связан с [jesdga95/basalt](https://github.com/jesdga95/basalt).** Этот проект — goodmai/basalt, Swift и MLX для Apple Silicon, в разработке с апреля 2026 года — не имеет отношения к движку инференса на C++/CUDA для видеокарт NVIDIA, получившему то же имя в октябре 2026 года. В одном из следующих релизов мы перейдём на новое название.

📖 **Монография 1:** [Эволюция архитектур нейронных сетей, 1958–2027](docs/monograph/evo.ru.md), автор Алексей Боклаг, на 9 языках ([все](docs/monograph/README.md)) · чек-лист [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Монография 2:** [Хронологическая эволюция методов дообучения больших нейросетей, 2018–2027](docs/monograph/finetune.ru.md), автор Алексей Боклаг, на 9 языках ([все](docs/monograph/README.md)) · чек-лист [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Монография 3:** [Аддитивные модели и взаимодействия признаков: интерпретируемость ML, 2006–2027](docs/monograph/additive.ru.md), автор Алексей Боклаг, на 9 языках ([все](docs/monograph/README.md)) · чек-лист [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=ru)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/ru/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/ru/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/ru/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/ru/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Открытые модели в basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Запускает открытые модели на Apple Silicon. Эталонные семейства ниже; проверенные сборки опубликованы в <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (подробнее в <a href="docs/i18n/ru/models.md">docs/i18n/ru/models.md</a>). Модели Anthropic закрыты, но Anthropic <i>API</i> поддерживается для подключения Claude Code к локальным моделям.</sub></p>

**Пять инструментов в одном репозитории:** локальный сервер инференса (OpenAI/Anthropic/MCP), универсальное квантование any-to-any и обучение LoRA/PV-MACaQ, декларативный `basalt compose`, живой микроскоп **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) и нативное приложение macOS 27 Liquid Glass.

### Что нового в v0.18.0 ([список изменений](CHANGELOG.md))

- **Модели Wave-2 Top-25 проверены на реальных весах ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Полные пайплайны для `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage` (встроенный `.cact` токенизатор + vision encoder), `Kandinsky-ImageSR-2.0` (split/unified VAE), `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` и `Theta-3B`.
- **Флагманские PV-MACaQ сборки и Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 ГБ`, `34.3–37.7` tok/s в RAM; `13.2 ГБ` / `26.5` tok/s со стримингом и `202` tok/s prefill) получил переиспользование префиксов `PromptCache` и `Model X-Ray (Glass-Box)` `ForwardProbe`; также добавлены `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, апсайклинг `PHOTON` U-Net и fused Metal flip-ядро + 3D MoE GGUF для `MACaQ`.
- **`TS Solver v3` достиг 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** Чекпоинт `ckpt-95` показал **95.0%** точности по 7 корзинам задач рассуждения.
- **Адаптивный рантайм, `.bslt` RFC-001 и Монография 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, контейнер `.bslt` [RFC-001](docs/rfc/RFC-001.md), `BasaltAdditiveMLX` и полный стек `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) в CLI, REST и MCP.

### Эталонные модели (golden logits)

Проверяются на каждом изменении движка тестом [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift):

| Эталонная модель | Класс | Фикстура |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | гибридный linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | гибридный conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 experts, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Запуск в один клик (`Run with Basalt` · 65+ сборок на [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Модель / Стек | Назначение и память на Mac 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-bit PV-MACaQ (`16.1 ГБ`, `34.3–37.7` tok/s; `13.2 ГБ` streaming), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ru) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 ГБ`, зрение + чат) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=ru) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Одноклеточная биология `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=ru) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT на каждый день: чат, зрение и аудио (`~7.6 ГБ`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=ru) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense 3.2 bpw PV-MACaQ для Mac 24 ГБ (`15.1 ГБ`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=ru) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 ГБ`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ru) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 ГБ`, `64–75` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=ru) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE (`37.7 ГБ`) со стримингом с SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=ru) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B тернарная модель с Адамаром (`7.4 ГБ`, `27.1` tok/s с `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=ru) |
| [`24gb-voice-zonos`](docs/i18n/ru/compose.md) | Рекомендуемый Compose-стек для 24 ГБ (чат + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=ru) |

<details><summary>Дополнительные проверенные модели (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Модель / Стек | Назначение и память на Mac 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), эталон (`14.9 ГБ`, `56–63` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=ru) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense 4-bit PV-MACaQ (`15.3 ГБ`, `11.6` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=ru) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw (`10.0 ГБ`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=ru) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO нативный i-quant (`11.8 ГБ`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=ru) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B гибрид (`156–170` tok/s, `1.16 ГБ` GPU) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=ru) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B VLM (`138–157` tok/s, проверенный OCR) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=ru) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | Нейронный TTS 44.1 кГц, 43 языка (`2.24 ГБ`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=ru) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR с официальным тайлингом 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=ru) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Локальный маршрутизатор System One (`98.9%` точность, `−77%` токенов) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=ru) |

</details>

---

## Инференс, мультимодальность и стриминг

- **Привычные API без переписывания инструментов.** Подключайте Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDK, Continue, Cline, aider, Claude Desktop и Cursor (MCP с `--mcp-enable`/`--mcp-disable`) напрямую к Mac.
- **Высокая скорость на 24 ГБ Apple Silicon.** На M4 Pro 24 ГБ: `Flint-40B-A2.5B` — `67.0` tok/s, `Ornith-1.5-35B-A3B-MACaQ-3bit` — `64–75` tok/s, `Qwen4-35B-A3B-PV-MACaQ-3bit` — `34.3–37.7` tok/s, `Qwen3.8-27B-PV-MACaQ-3bit` — `15.6–16.7` tok/s (Ladder `5/5`), `Ternary Bonsai 2 27B` — `27.1` tok/s с `--mtp`.
- **Модели больше RAM без swap.** `--expert-streaming` подгружает экспертов MoE с NVMe через AIO (`Qwen3.6-35B-A3B-8bit` 37.7 ГБ на `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` в `13.2 ГБ` на `26.5` tok/s) вместе с префикс-деревом `PromptCache`, 2–8-битным KV-кэшем и спекулятивным декодированием (`1.8–3.6×` на правках кода).
- **Проверенный мультимодальный стек на реальных весах.** `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` и `DeepSeek-OCR-2`.

Подробнее: [REST API](docs/i18n/ru/rest-api.md) · [интеграции](docs/i18n/ru/integrations.md) · [команды](docs/i18n/ru/commands.md) · [модели](docs/i18n/ru/models.md) · [бенчмарки](docs/i18n/ru/benchmarks.md)

## Обучение и квантование

- **Универсальный конвертер any-to-any (`basalt models convert`).** `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (dense, MoE и 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`EAQuant`, `QTIP`, `GSQ-RCO` — единый контур для CLI, REST `/v1/models/convert*` и `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning и PV-MACaQ.** Чередует непрерывную подстройку шкал с дискретной гессиан-оптимизацией на fused Metal flip-ядре: на `Qwen3.5-9B` переход `8-bit → 4-bit` снижает RAM на `33%` и ускоряет декод на `+52%` с точным паритетом Ladder `4/5`.
- **LoRA / PHM / OFT, апсайклинг `PHOTON` и контроль качества.** `models train`, `distill`, `cluster` и MCP `train_experts` с побитовым откатом при деградации KL/PPL.

## Compose (`basalt.yaml`) и управление

- **Декларативные мультимодельные стеки.** Локальные и облачные модели, дедупликация RAM, режимы `resident` / `on-demand` / `sequential`, семантический кэш `LANTERN`, шлюз одобрений `HITL` (`/v1/mcp/approvals`) и `SymbolicKnowledgeGraph`.
- **117 встроенных профилей (`16–256 ГБ`).** Проверка памяти до скачивания (`basalt compose plan`), запуск одной командой (`basalt compose up 24gb-voice-zonos`) и декларативные бенчмарки (`compose bench`).

Подробнее: [Compose](docs/i18n/ru/compose.md) · [пайплайны](docs/i18n/ru/pipelines.md) · [облачные решения](docs/i18n/ru/cloud-decisions.md)

## Исследования: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Живая интроспекция и Монография 3 (`28 / 28`).** `basalt xray` (`glassbox`), `POST /v1/xray/*` и MCP (`model_describe`, `model_tensors`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, эпистемическая логика Белнапа `SIXTEEN_3`, OpenMetrics).
- **Обратимая хирургия (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` и `introspect` — все изменения живут только в памяти с TTL и журналом.
- **Исполняемые бенчмарки.** Официальная 5-ступенчатая лестница кода, ARC-AGI pass@2 и `TS Solver v3` (**95.0%**).

Подробнее: [Model X-Ray (Glass-Box) и инструменты](docs/i18n/ru/research-tools.md) · [научная база](docs/i18n/ru/research-foundations.md)

## Basalt for Mac

Нативное SwiftUI-приложение macOS 27 Liquid Glass (EN/RU): `ConvertModelSheet`, браузер Hugging Face Xet, профили Compose (`⌥⌘C`), локальный голос, быстрый вызов `⌥Space` и ссылки `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — активный профиль Compose" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — чат с инспектором" width="49%"></picture></p>

Подробнее: [Basalt for Mac](docs/i18n/ru/mac-app.md)

---

## Быстрый старт

Требования: macOS 27+, Apple Silicon M1–M4 (для сборки из исходников нужен Xcode 27 / Swift 6.4 и MetalToolchain; см. [docs/i18n/ru/install.md](docs/i18n/ru/install.md)).

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt
basalt onboard
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

## Проверка сообществом для моделей `> 81B`

Стенд мейнтейнера — Mac на 24 ГБ UMA, поэтому архитектуры свыше **81B параметров** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) проверены в репозитории на unit/tiny-фикстурах и ждут **проверок сообщества на реальных весах** (Mac 64–512 ГБ или NVMe `--expert-streaming`). Используйте [форму проверки модели](.github/ISSUE_TEMPLATE/community-model-verification.yml) или шаблон ниже ([CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Чек-лист и шаблон метрик для моделей &gt; 81B</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Реальные веса (без stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Без OOM/Metal ошибок · [ ] `nonfinite_markers = 0` · [ ] Связный диалог + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Документация

[Установка](docs/i18n/ru/install.md) · [Команды и `basalt xray` (`glassbox`)](docs/i18n/ru/commands.md) · [REST API](docs/i18n/ru/rest-api.md) · [Интеграции](docs/i18n/ru/integrations.md) · [Модели](docs/i18n/ru/models.md) · [Бенчмарки](docs/i18n/ru/benchmarks.md) · [Compose](docs/i18n/ru/compose.md) · [Basalt for Mac](docs/i18n/ru/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/ru/research-tools.md) · [Архитектура](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Лицензия

[MIT](LICENSE) © 2026 goodmai — веса моделей регулируются лицензиями их авторов на HuggingFace.
