<p align="center"><img src="images/logo.svg" alt="nembo ya basalt" width="128"></p>

# basalt — Mac yako sasa ni maabara ya AI.

> Endesha, funza, fanya quantization, panga na chunguza ndani miundo huria ya LLM, VLM, DiT za picha/video/muziki, segmentation, TTS ya neva, ASR na OCR kwenye Apple Silicon. Faili moja ya Swift 6.4 inazungumza **OpenAI API, Anthropic API na MCP**, pamoja na programu asilia ya macOS 27 Liquid Glass. Hakuna Python wakati wa uendeshaji. Hakuna wingu isipokuwa ukitaka.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · **Kiswahili** · **[Tovuti — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Haina uhusiano na [jesdga95/basalt](https://github.com/jesdga95/basalt).** Mradi huu (`goodmai/basalt`, Swift na MLX kwa Apple Silicon tangu Aprili 2026) hauhusiani na injini ya C++/CUDA kwa GPU za NVIDIA iliyochukua jina hilo Oktoba 2026. Tutahamia jina jipya katika toleo lijalo.

📖 **Monografu 1:** [Mageuzi ya usanifu wa mitandao ya neva, 1958–2027](docs/monograph/evo.sw.md) na Aleksei Boklag, katika lugha 9 ([zote](docs/monograph/README.md)) · orodha [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografu 2:** [Mageuzi ya mbinu za fine-tuning, 2018–2027](docs/monograph/finetune.sw.md) na Aleksei Boklag, katika lugha 9 ([zote](docs/monograph/README.md)) · orodha [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografu 3:** [Uelewekaji kupitia mwingiliano wa sifa na miundo ya nyongeza, 2006–2027](docs/monograph/additive.sw.md) na Aleksei Boklag, katika lugha 9 ([zote](docs/monograph/README.md)) · orodha [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

<p align="center"><img src="images/models-hive.svg" alt="Miundo huria katika basalt" width="240"></p>

**Zana tano katika hazina moja:** seva ya ndani ya OpenAI/Anthropic/MCP, kibadilishaji jumla cha quantization na mafunzo ya LoRA/PV-MACaQ, `basalt compose` ya tamko, darubini hai ya **Model X-Ray (Glass-Box)** (`xray` / `glassbox`), na programu asilia ya macOS 27 Liquid Glass.

### Mapya katika v0.18.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **Miundo ya Wave-2 Top-25 iliyothibitishwa kwa uzani halisi ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Njia kamili za `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, na `Theta-3B`.
- **Vifurushi vya PV-MACaQ na Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s) sasa ina `PromptCache` na `Model X-Ray (Glass-Box)` `ForwardProbe`, pamoja na `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON`, na Metal flip kernel + 3D MoE GGUF kwa `MACaQ`.
- **`TS Solver v3` yafikia 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` imefikia **95.0%** katika makundi yote 7 ya tathmini.
- **Runtime ya kubadilika, `.bslt` RFC-001 na Monografu 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX`, na seti kamili ya `Model X-Ray (Glass-Box)` / `xray` (`glassbox`).

### Miundo ya marejeleo (Golden Logits)

| Muundo wa marejeleo | Daraja | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | mseto wa linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | mseto wa conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Uzinduzi kwa mbofyo mmoja (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Muundo / Stack | Jukumu na kumbukumbu kwenye Mac 24 GB | Zindua |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, picha + mazungumzo) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biolojia ya seli moja `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT ya kila siku: mazungumzo, picha na sauti (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Stack ya Compose ya 24 GB (Mazungumzo + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

---

## Uwezo mkuu

- **Inference, multimodal na streaming:** APIs za OpenAI/Anthropic/MCP kwa Claude Code, OpenAI SDK na Cursor; `--expert-streaming` huendesha MoE kubwa kuliko RAM bila swap; uzani halisi uliothibitishwa kwa `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS`, na `DeepSeek-OCR-2`.
- **Mafunzo & Quantization:** kibadilishaji jumla `basalt models convert`, PV-MACaQ (Metal flip kernel), LoRA/PHM/OFT, na `PHOTON`.
- **Compose & Model X-Ray (Glass-Box) (`xray` / `glassbox`):** profaili 117 (`16–256 GB`), utawala wa HITL, mbinu `28 / 28` za Monografu 3 (`basalt xray`, `POST /v1/xray/*`, MCP), na mabadiliko ya kurejeshwa `--research-tools`.
- **Basalt for Mac:** programu ya macOS 27 Liquid Glass yenye `ConvertModelSheet` na viungo vya `basalt://`.

## Kuanza haraka

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## Uthibitishaji wa jamii kwa miundo `> 81B`

Kompyuta ya majaribio ya mtunzaji ni Mac ya 24 GB UMA; usanifu unaozidi **vigezo 81B** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`) huthibitishwa kwa unit/tiny-fixture na hutegemea majaribio ya jamii kwenye Mac za 64–512 GB ([fomu ya jamii](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Orodha ya uthibitishaji na kiolezo cha vipimo (&gt; 81B)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Uzani halisi (hakuna stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Hakuna makosa ya OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Mazungumzo thabiti + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Nyaraka

[Usakinishaji](docs/install.md) · [Amri & `basalt xray` (`glassbox`)](docs/commands.md) · [REST API](docs/rest-api.md) · [Miunganisho](docs/integrations.md) · [Miundo](docs/models.md) · [Vipimo](docs/benchmarks.md) · [Compose](docs/compose.md) · [Basalt for Mac](docs/mac-app.md) · [Model X-Ray (Glass-Box)](docs/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Leseni

[MIT](LICENSE) © 2026 goodmai — uzani wa miundo unafuata leseni zao kwenye HuggingFace.
