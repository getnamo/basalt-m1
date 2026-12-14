<p align="center"><img src="images/logo.svg" alt="logo basalt" width="128"></p>

# basalt — votre Mac devient un laboratoire d'IA.

> Servez, entraînez, quantifiez, orchestrez et disséquez des LLMs, VLMs, DiTs image/vidéo/musique, modèles de segmentation, TTS neuronal, ASR et OCR ouverts sur Apple Silicon. Un seul binaire Swift 6.4 parle **OpenAI API, Anthropic API et MCP**, accompagné d'une app native macOS 27 Liquid Glass. Zéro Python à l'exécution. Zéro cloud sans votre accord.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · **Français** · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Site — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Sans affiliation avec [jesdga95/basalt](https://github.com/jesdga95/basalt).** Ce projet — goodmai/basalt, Swift et MLX pour Apple Silicon, développé depuis avril 2026 — est indépendant du moteur C++/CUDA pour GPU NVIDIA homonyme paru en octobre 2026. Nous adopterons un nouveau nom dans une prochaine version.

📖 **Monographie 1 :** [Évolution des architectures de réseaux de neurones, 1958–2027](docs/monograph/evo.fr.md), Aleksei Boklag, en 9 langues ([toutes](docs/monograph/README.md)) · liste [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monographie 2 :** [Évolution chronologique des méthodes d'affinage, 2018–2027](docs/monograph/finetune.fr.md), Aleksei Boklag, en 9 langues ([toutes](docs/monograph/README.md)) · liste [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monographie 3 :** [Modèles additifs et interactions de variables, 2006–2027](docs/monograph/additive.fr.md), Aleksei Boklag, en 9 langues ([toutes](docs/monograph/README.md)) · liste [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.18.0](https://img.shields.io/badge/release-v0.18.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.18.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=fr)

<p align="center"><img src="images/models-hive.svg" alt="Modèles ouverts dans basalt" width="240"></p>

**Cinq outils dans un dépôt :** serveur local OpenAI/Anthropic/MCP, convertisseur universel tout-en-tout et entraînement LoRA/PV-MACaQ, `basalt compose` déclaratif, microscope en direct **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) et app native macOS 27 Liquid Glass.

### Nouveautés de la v0.18.0 ([journal des modifications](CHANGELOG.md))

- **Modèles Wave-2 Top-25 vérifiés sur poids réels ([#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1272](https://github.com/goodmai/basalt/pull/1272)–[#1289](https://github.com/goodmai/basalt/pull/1289)).** Pipelines réels pour `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE), `LTX-2.5` (48L AV-DiT + 3D VAE), `Cactus-Compute/mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` et `Theta-3B`.
- **Packs PV-MACaQ & Glass-Box `Qwen4` ([#1262](https://github.com/goodmai/basalt/pull/1262), [#1280](https://github.com/goodmai/basalt/pull/1280)–[#1287](https://github.com/goodmai/basalt/pull/1287)).** `Qwen4-35B-A3B-PV-MACaQ-3bit` (`16.1 GB`, `34.3–37.7` tok/s) inclut `PromptCache` + `Model X-Ray (Glass-Box)` `ForwardProbe`, aux côtés de `gemma-4-26B-A4B-it-PV-MACaQ-4bit`, `cellgemma-e4b-PV-MACaQ-4bit`, `cohere_asr_v2`, `Amazon-FMR/Ergo` MXFP4, `PHOTON` et noyau Metal flip + 3D MoE GGUF pour `MACaQ`.
- **`TS Solver v3` atteint 95.0% ([#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)).** `ckpt-95` obtient **95.0%** sur les 7 catégories du benchmark.
- **Runtime adaptatif, `.bslt` RFC-001 et Monographie 3 (`28 / 28`, [#1175](https://github.com/goodmai/basalt/issues/1175), [#1217](https://github.com/goodmai/basalt/issues/1217)–[#1228](https://github.com/goodmai/basalt/issues/1228)).** `basalt explain`, `basalt lock`, `.bslt`, `BasaltAdditiveMLX` et suite complète `Model X-Ray (Glass-Box)` / `xray` (`glassbox`).

### Modèles de référence (golden logits)

| Modèle golden | Classe | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | fenêtre glissante + attention complète, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | attention hybride linéaire/complète, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | conv + attention hybride, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Lancement en un clic (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

| Modèle / Stack | Rôle et empreinte sur Mac 24 GB | Lancer |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=fr) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE 4-bit PV-MACaQ (`~15 GB`, vision + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=fr) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biologie unicellulaire `CellGemma-E4B` 4-bit PV-MACaQ | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=fr) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT quotidien : chat, vision et audio (`~7.6 GB`, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=fr) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=fr) |
| [`24gb-voice-zonos`](docs/i18n/fr/compose.md) | Stack Compose 24 GB recommandée (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=fr) |

---

## Points clés

- **Inférence, multimodalité & streaming :** APIs OpenAI/Anthropic/MCP pour Claude Code, OpenAI SDK et Cursor ; `--expert-streaming` exécute des MoE > RAM sans swap ; poids réels pour `Ideogram-4.6-dev`, `LTX-2.5`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`/`SAM3DBody`, `mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3`, `Kokoro`, `F5-TTS` et `DeepSeek-OCR-2`.
- **Entraînement & quantification :** convertisseur universel `basalt models convert`, PV-MACaQ (noyau Metal flip), LoRA/PHM/OFT et `PHOTON`.
- **Compose & Model X-Ray (Glass-Box) (`xray` / `glassbox`) :** 117 profils (`16–256 GB`), gouvernance HITL, `28 / 28` mécanismes de la Monographie 3 (`basalt xray`, `POST /v1/xray/*`, MCP) et chirurgie réversible `--research-tools`.
- **Basalt pour Mac :** app macOS 27 Liquid Glass avec `ConvertModelSheet`, navigateur HF Xet et liens `basalt://`.

## Démarrage rapide

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt && brew trust goodmai/basalt
brew install goodmai/basalt/basalt && basalt onboard
```

## Vérification communautaire pour modèles `> 81B`

Le banc d'essai du mainteneur est un Mac 24 GB UMA ; les architectures `> 81B` (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni`, `Edge0`) sont vérifiées via unit/tiny-fixture et reposent sur la communauté sur Mac 64–512 GB ([formulaire communautaire](.github/ISSUE_TEMPLATE/community-model-verification.yml) · [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)) :

<details><summary>Checklist et modèle de métriques (&gt; 81B)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Poids réels (zéro stub) · [ ] `basalt explain` UMA ≤ 0.85 · [ ] Zéro erreur OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multi-tours cohérent + prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Documentation

[Installation](docs/i18n/fr/install.md) · [Commandes & `basalt xray` (`glassbox`)](docs/i18n/fr/commands.md) · [REST API](docs/i18n/fr/rest-api.md) · [Intégrations](docs/i18n/fr/integrations.md) · [Modèles](docs/i18n/fr/models.md) · [Benchmarks](docs/i18n/fr/benchmarks.md) · [Compose](docs/i18n/fr/compose.md) · [Basalt pour Mac](docs/i18n/fr/mac-app.md) · [Model X-Ray (Glass-Box)](docs/i18n/fr/research-tools.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)

## Licence

[MIT](LICENSE) © 2026 goodmai — les poids des modèles suivent leurs propres licences HuggingFace.
