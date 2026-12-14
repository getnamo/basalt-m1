<p align="center"><img src="images/logo.svg" alt="basalt 로고" width="128"></p>

# basalt — 이제 당신의 Mac이 AI 연구실입니다.

> Apple Silicon에서 오픈 LLM, VLM, 이미지/비디오/음악 DiT, 세그멘테이션, 신경망 TTS, ASR, OCR을 서빙·학습·양자화·구성·분석하세요. 단일 Swift 6.4 바이너리가 **OpenAI API, Anthropic API, MCP**를 모두 지원하며 네이티브 macOS 27 Liquid Glass 앱을 제공합니다. 런타임 Python 없음, 기본 완전 로컬.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · **한국어** · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[웹사이트 — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **[jesdga95/basalt](https://github.com/jesdga95/basalt)와 무관합니다.** 본 프로젝트(goodmai/basalt, Apple Silicon용 Swift + MLX, 2026년 4월 개발 시작)는 2026년 10월 동일 이름을 사용한 NVIDIA GPU용 C++/CUDA 엔진과 관련이 없으며, 추후 릴리스에서 새 이름으로 이전할 예정입니다.

📖 **단행본 1:** [신경망 아키텍처의 진화, 1958–2027](docs/monograph/README.md) (Aleksei Boklag, 9개 언어) · 체크리스트 [#816](https://github.com/goodmai/basalt/issues/816)

📖 **단행본 2:** [미세 조정 기법의 연대기적 진화, 2018–2027](docs/monograph/README.md) (Aleksei Boklag, 9개 언어) · 체크리스트 [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **단행본 3:** [가법 모델과 특성 상호작용 해석 가능성, 2006–2027](docs/monograph/README.md) (Aleksei Boklag, 9개 언어) · 체크리스트 [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=ko)

<p align="center"><img src="images/models-hive.svg" alt="basalt 지원 오픈 모델" width="240"></p>

**하나의 저장소에 5가지 도구:** OpenAI/Anthropic/MCP 로컬 추론 서버, 범용 any-to-any 양자화 및 LoRA/PV-MACaQ 학습, 선언형 멀티모델 `basalt compose`, 실시간 **Model X-Ray (Glass-Box)**(`xray` / `glassbox`) 현미경, 네이티브 macOS 27 Liquid Glass 앱.

### v0.18.0 새로운 기능 ([변경 기록](CHANGELOG.md))

- **Wave-2 Top-25 실제 가중치 검증 모델 ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** `Ideogram-4.6-dev`(Qwen3-VL + Flux2 VAE), `LTX-2.5`(48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, `Theta-3B` 실제 가중치 파이프라인 검증.
- **플래그십 PV-MACaQ 팩 및 Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit`(`16.1 GB`, `34.3–37.7` tok/s)에 `PromptCache`와 `Model X-Ray (Glass-Box)` `ForwardProbe`를 탑재했으며, `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON`, `MACaQ` 융합 Metal flip 커널 + 3D MoE GGUF를 지원합니다.
- **`TS Solver v3` 95.0% 달성 ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95`가 7개 버킷 벤치마크에서 **95.0%**를 기록했습니다.
- **적응형 런타임, `.bslt` RFC-001 및 단행본 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX` 및 전체 `Model X-Ray (Glass-Box)` / `xray`(`glassbox`) 제공.

### Golden Logits 검증 모델

| 골든 검증 모델 | 클래스 | 픽스처 |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | 슬라이딩 윈도우 + 풀 어텐션, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | 하이브리드 linear/full 어텐션, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | 하이브리드 conv + 어텐션, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### 원클릭 실행 (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| 모델 / 스택 | 24 GB Mac 역할 및 메모리 | 실행 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ko) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, 비전 + 채팅) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=ko) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 단일세포 생물학 `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=ko) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 데일리: 채팅·비전·오디오 (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=ko) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=ko) |
| [`24gb-voice-zonos`](docs/i18n/ko/compose.md) | 추천 24 GB Compose 스택 (채팅 + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=ko) |

---

## 핵심 기능

- **추론, 멀티모달 & 스트리밍:** Claude Code / OpenAI SDK / MCP 호환; `--expert-streaming`으로 RAM 초과 MoE를 스왑 없이 실행; `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS`, `DeepSeek-OCR-2` 실제 가중치 검증.
- **학습 & 양자화:** `basalt models convert` 범용 변환기, PV-MACaQ (융합 Metal flip 커널), LoRA/PHM/OFT, `PHOTON`.
- **Compose & Model X-Ray (Glass-Box) (`xray` / `glassbox`):** 117개 프로필(`16–256 GB`), HITL 거버넌스, 단행본 3 `28 / 28` 기법(`basalt xray`, `POST /v1/xray/*`, MCP) 및 가역 편집 `--research-tools`.
- **Basalt for Mac:** `ConvertModelSheet`, HF Xet 브라우저, `basalt://` 딥링크를 지원하는 macOS 27 Liquid Glass 네이티브 앱.

## 빠른 시작

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## `> 81B` 모델 커뮤니티 검증 체크리스트

유지관리자 테스트 장비는 24 GB Mac이므로 **81B 초과** 아키텍처(`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`)는 unit/tiny-fixture로 검증되며 64–512 GB Mac 커뮤니티 실측을 환영합니다 ([커뮤니티 검증 양식](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>&gt; 81B 모델 검증 체크리스트 및 지표 템플릿</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] 실제 가중치 로드(stub 없음) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] OOM/Metal 오류 0 · [ ] `nonfinite_markers = 0` · [ ] 멀티턴 일관성 + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## 문서

[설치](docs/i18n/ko/install.md) · [명령어 & `basalt xray` (`glassbox`)](docs/i18n/ko/commands.md) · [REST API](docs/i18n/ko/rest-api.md) · [통합](docs/i18n/ko/integrations.md) · [모델](docs/i18n/ko/models.md) · [벤치마크](docs/i18n/ko/benchmarks.md) · [Compose](docs/i18n/ko/compose.md) · [Basalt for Mac](docs/i18n/ko/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/ko/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## 라이선스

[MIT](LICENSE) © 2026 goodmai — 모델 가중치는 각 HuggingFace 라이선스를 따릅니다.
