<p align="center"><img src="images/logo.svg" alt="logo basalt" width="128"></p>

# basalt — Mac Anda kini menjadi laboratorium AI.

> Jalankan, latih, kuantisasi, orkestrasi, dan bedah LLM, VLM, DiT gambar/video/musik, segmentasi, TTS neural, ASR, dan OCR terbuka di Apple Silicon. Satu biner Swift 6.4 mendukung **OpenAI API, Anthropic API, dan MCP**, lengkap dengan aplikasi natif macOS 27 Liquid Glass. Tanpa Python saat runtime. Tanpa cloud kecuali diminta.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · **Bahasa Indonesia** · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Situs — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Tidak berafiliasi dengan [jesdga95/basalt](https://github.com/jesdga95/basalt).** Proyek ini — goodmai/basalt, Swift dan MLX untuk Apple Silicon, dikembangkan sejak April 2026 — tidak terkait dengan mesin C++/CUDA untuk GPU NVIDIA bernama sama pada Oktober 2026. Kami akan berganti nama di rilis mendatang.

📖 **Monografi 1:** [Evolusi arsitektur jaringan saraf, 1958–2027](docs/monograph/evo.id.md) oleh Aleksei Boklag, dalam 9 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografi 2:** [Evolusi kronologis metode fine-tuning, 2018–2027](docs/monograph/finetune.id.md) oleh Aleksei Boklag, dalam 9 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografi 3:** [Model aditif dan interaksi fitur: interpretabilitas ML, 2006–2027](docs/monograph/additive.id.md) oleh Aleksei Boklag, dalam 9 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=id)

<p align="center"><img src="images/models-hive.svg" alt="Model terbuka di basalt" width="240"></p>

**Lima alat dalam satu repositori:** server inferensi lokal OpenAI/Anthropic/MCP, konverter any-to-any & pelatihan LoRA/PV-MACaQ, `basalt compose` deklaratif, mikroskop langsung **Model X-Ray (Glass-Box)** (`xray` / `glassbox`), dan aplikasi natif macOS 27 Liquid Glass.

### Yang baru di v0.18.0 ([catatan perubahan](CHANGELOG.md))

- **Model Wave-2 Top-25 terverifikasi bobot asli ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Pipeline nyata untuk `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, dan `Theta-3B`.
- **Paket PV-MACaQ unggulan & Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s) mendukung `PromptCache` + `Model X-Ray (Glass-Box)` `ForwardProbe`, bersama `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON`, dan kernel Metal flip + 3D MoE GGUF untuk `MACaQ`.
- **`TS Solver v3` mencapai 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` meraih **95.0%** di seluruh 7 bucket benchmark.
- **Runtime adaptif, `.bslt` RFC-001 & Monografi 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX`, serta suite lengkap `Model X-Ray (Glass-Box)` / `xray` (`glassbox`).

### Model referensi golden logits

| Model golden | Kelas | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hibrida linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hibrida conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Peluncuran sekali klik (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Model / Stack | Peran & memori di Mac 24 GB | Luncurkan |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=id) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, visi + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=id) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biologi sel tunggal `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=id) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT harian: chat, visi & audio (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=id) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=id) |
| [`24gb-voice-zonos`](docs/i18n/id/compose.md) | Stack Compose 24 GB yang disarankan (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=id) |

---

## Ringkasan kemampuan

- **Inferensi, multimodal & streaming:** API OpenAI/Anthropic/MCP untuk Claude Code, OpenAI SDK & Cursor; `--expert-streaming` menjalankan MoE lebih besar dari RAM tanpa swap; bobot asli terverifikasi untuk `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS`, dan `DeepSeek-OCR-2`.
- **Pelatihan & kuantisasi:** konverter universal `basalt models convert`, PV-MACaQ (kernel Metal flip), LoRA/PHM/OFT, dan `PHOTON`.
- **Compose & Model X-Ray (Glass-Box) (`xray` / `glassbox`):** 117 profil (`16–256 GB`), tata kelola HITL, `28 / 28` metode Monografi 3 (`basalt xray`, `POST /v1/xray/*`, MCP), dan bedah reversibel `--research-tools`.
- **Basalt for Mac:** aplikasi macOS 27 Liquid Glass dengan `ConvertModelSheet`, peramban HF Xet, dan tautan `basalt://`.

## Mulai cepat

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## Verifikasi komunitas untuk model `> 81B`

Mesin uji pengelola adalah Mac 24 GB UMA; arsitektur di atas **81B parameter** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`) diverifikasi via unit/tiny-fixture dan memerlukan uji bobot asli komunitas di Mac 64–512 GB ([formulir komunitas](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Daftar periksa &amp; templat metrik (&gt; 81B)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Bobot asli (tanpa stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Nol error OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multi-giliran koheren + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Dokumentasi

[Instalasi](docs/i18n/id/install.md) · [Perintah & `basalt xray` (`glassbox`)](docs/i18n/id/commands.md) · [REST API](docs/i18n/id/rest-api.md) · [Integrasi](docs/i18n/id/integrations.md) · [Model](docs/i18n/id/models.md) · [Benchmark](docs/i18n/id/benchmarks.md) · [Compose](docs/i18n/id/compose.md) · [Basalt for Mac](docs/i18n/id/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/id/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Lisensi

[MIT](LICENSE) © 2026 goodmai — bobot model tunduk pada lisensi masing-masing di HuggingFace.
