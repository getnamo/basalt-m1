<p align="center"><img src="images/logo.svg" alt="شعار basalt" width="128"></p>

# basalt — جهاز Mac الخاص بك أصبح الآن مختبر الذكاء الاصطناعي.

> شغّل ودرّب وكمِّم وركّب وحلّل من الداخل نماذج اللغة الكبيرة (LLMs) ونماذج الرؤية (VLMs) ونماذج الصور والفيديو والموسيقى (DiT) والتجزئة وTTS وASR وOCR المفتوحة على Apple Silicon. ملف تنفيذي واحد بلغة Swift 6.4 يتحدث **OpenAI API وAnthropic API وMCP**، ويعلوه تطبيق أصيل لنظام macOS 27 Liquid Glass. دون Python وقت التشغيل ودون سحابة إلا بطلبك.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · **العربية** · [Kiswahili](README.sw.md) · **[الموقع — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **غير مرتبط بمشروع [jesdga95/basalt](https://github.com/jesdga95/basalt).** هذا المشروع (`goodmai/basalt` بلغة Swift وMLX لأجهزة Apple Silicon منذ أبريل 2026) لا علاقة له بمحرك C++/CUDA لبطاقات NVIDIA الذي حمل الاسم نفسه في أكتوبر 2026، وسننتقل إلى اسم جديد في إصدار لاحق.

📖 **المونوغراف 1:** [تطور معماريات الشبكات العصبية، 1958–2027](docs/monograph/evo.ar.md) تأليف Aleksei Boklag، بـ 9 لغات ([الكل](docs/monograph/README.md)) · قائمة [#816](https://github.com/goodmai/basalt/issues/816)

📖 **المونوغراف 2:** [التطور الزمني لأساليب الضبط الدقيق، 2018–2027](docs/monograph/finetune.ar.md) تأليف Aleksei Boklag، بـ 9 لغات ([الكل](docs/monograph/README.md)) · قائمة [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **المونوغراف 3:** [القابلية للتفسير عبر تفاعلات السمات والنماذج الجمعية، 2006–2027](docs/monograph/additive.ar.md) تأليف Aleksei Boklag، بـ 9 لغات ([الكل](docs/monograph/README.md)) · قائمة [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

<p align="center"><img src="images/models-hive.svg" alt="نماذج مفتوحة يشغّلها basalt" width="240"></p>

**خمس قدرات في مستودع واحد:** خادم استدلال محلي (OpenAI/Anthropic/MCP)، محوّل تكميم شامل وتدريب LoRA/PV-MACaQ، تنسيق متعدد النماذج `basalt compose`، مجهر فوري **Model X-Ray (Glass-Box)** (`xray` / `glassbox`)، وتطبيق أصيل لنظام macOS 27 Liquid Glass.

### الجديد في الإصدار v0.18.0 ([سجل التغييرات](CHANGELOG.md))

- **نماذج Wave-2 Top-25 متحقق منها بأوزان حقيقية ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** خطوط تشغيل حقيقية لكل من `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE) و`LTX-2.5` (48L AV-DiT + 3D VAE) و`Cactus-Compute/mirage` و`Kandinsky-ImageSR-2.0` و`Magenta-RT3` و`SAM3` و`SAM3DBody` و`UniversalBrain` و`Theta-3B`.
- **حزم PV-MACaQ الرائدة و`Qwen4` مع Glass-Box ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** يدعم `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`، `34.3–37.7` tok/s) إعادة استخدام `PromptCache` و`Model X-Ray (Glass-Box)` `ForwardProbe`؛ إضافة إلى `gemma-4-26B-A4B-it-PV-MACaQ-4bit` و`cellgemma-e4b-PV-MACaQ-4bit` و`cohere_asr_v2` و`Amazon-FMR/Ergo` MXFP4 و`PHOTON` ونواة Metal flip المدمجة + دعم 3D MoE GGUF لـ `MACaQ`.
- **وصول `TS Solver v3` إلى دقة 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** حققت نقطة الحفظ `ckpt-95` نسبة **95.0%** عبر جميع مجموعات التقييم السبع.
- **بيئة التشغيل التكيفية و`.bslt` RFC-001 والمونوغراف 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain` و`basalt lock` و`.bslt` و`BasaltAdditiveMLX` وحزمة `Model X-Ray (Glass-Box)` / `xray` (`glassbox`) الكاملة.

### النماذج المرجعية (Golden Logits)

| النموذج المرجعي | الفئة | ملف الاختبار |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | نافذة منزلقة + انتباه كامل، MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | انتباه هجين خطي/كامل، كثيف | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | التفاف + انتباه هجين، MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### تشغيل بنقرة واحدة (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| النموذج / الحزمة | الدور والذاكرة على Mac 24 GB | تشغيل |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`، `34.3–37.7` tok/s)، PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`، رؤية + محادثة) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · أحياء الخلية الواحدة `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | نموذج يومي 12B QAT للمحادثة والرؤية والصوت (`~7.6 GB`، Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | نموذج 27B كثيف 3-bit PV-MACaQ، Ladder `5/5` (`11.5–12.4 GB`، `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | حزمة Compose موصى بها لأجهزة 24 GB (محادثة + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

---

## نظرة سريعة على القدرات

- **الاستدلال وتعدد الوسائط والبث:** واجهات OpenAI/Anthropic/MCP لـ Claude Code وCursor؛ `--expert-streaming` لتشغيل نماذج MoE أكبر من RAM دون swap؛ أوزان حقيقية لـ `Ideogram-4.6-dev` و`LTX-2.5` و`Kandinsky-ImageSR-2.0` و`Magenta-RT3` و`SAM3`/`SAM3DBody` و`mirage` و`UniversalBrain` و`Theta-3B` و`ZONOS3` و`Kokoro` و`F5-TTS` و`DeepSeek-OCR-2`.
- **التدريب والتكميم:** محوّل شامل `basalt models convert` وPV-MACaQ (نواة Metal flip) وLoRA/PHM/OFT و`PHOTON`.
- **Compose وModel X-Ray (Glass-Box) (`xray` / `glassbox`):** 117 ملف عتاد (`16–256 GB`) وحوكمة HITL و`28 / 28` آلية قابلية تفسير من المونوغراف 3 (`basalt xray` و`POST /v1/xray/*` وMCP) وجراحة قابلة للعكس `--research-tools`.
- **Basalt for Mac:** تطبيق macOS 27 Liquid Glass مع `ConvertModelSheet` وروابط `basalt://`.

## البدء السريع

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## التحقق المجتمعي للنماذج الأكبر من `> 81B`

جهاز اختبار الصيانة هو Mac بذاكرة 24 GB UMA؛ لذا فإن المعماريات التي تتجاوز **81B معلمة** (`Amazon-FMR/Ergo` 1.1T، `DeepSeek-V4`، `GigaChat3.5-Omni`، `Edge0`) تُختبر عبر unit/tiny-fixture وتعتمد على اختبارات المجتمع على أجهزة Mac بسعة 64–512 GB ([نموذج التحقق المجتمعي](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>قائمة التحقق وقالب القياسات لنماذج &gt; 81B</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] تحميل أوزان حقيقية (بلا stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] صفر أخطاء OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] تماسك متعدد الأدوار + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## الوثائق

[التثبيت](docs/install.md) · [الأوامر و`basalt xray` (`glassbox`)](docs/commands.md) · [REST API](docs/rest-api.md) · [التكاملات](docs/integrations.md) · [النماذج](docs/models.md) · [المعايير](docs/benchmarks.md) · [Compose](docs/compose.md) · [Basalt for Mac](docs/mac-app.md) · [Model X-Ray (Glass-Box)](docs/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## الترخيص

[MIT](LICENSE) © 2026 goodmai — أوزان النماذج تخضع لتراخيصها على HuggingFace.
