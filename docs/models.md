# Models

> Languages: **English** · [Русский](i18n/ru/models.md) · [中文](i18n/zh/models.md) · [Español](i18n/es/models.md) · [Français](i18n/fr/models.md) · [日本語](i18n/ja/models.md) · [Deutsch](i18n/de/models.md) · [한국어](i18n/ko/models.md) · [Bahasa Indonesia](i18n/id/models.md)

## Verified Models

> **Backend status (`#828`):** Real-weight tests and measurements cover LLMs/VLMs (tables below), embeddings/rerank, `DeepSeek-OCR-2`, speech recognition (`Whisper`, `Parakeet-TDT`, `Nemotron Transcribe` / Apple `SpeechAnalyzer`), and neural TTS (`Zyphra/ZONOS3-Mini-hf`, `mlx-community/Kokoro-82M-bf16`, `F5-TTS v1` + `Vocos-24kHz`). Wave 15–19 additions (`minicpm5`, `flung`, `photon`, `granite_docling`, `deepseek_vl_v2` / `unlimited_svg`, `lumine2`, `MedGemma 2`, `CellGemma`, `gigachat4`, `gigachat3_5_omni`, `deepseek_v4` / `deepseek_v41`, `qwen4` / `qwen4_text`, `Inkling 2` P1–P3, `DeepSeek-MoE v1` `deepseek`, `qwen3_next`) expand HF coverage to **240 catalog `model_type` entries** (`210` `GO` + `30` behind `--experimental-*` flags across `8` HF modalities); families without local public weights or exceeding single-Mac RAM are verified via tiny-fixture / unit parity (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilitiesAuditCore`) and documented with hardware tiers below. Image/video/music generators (`LTX-2.5`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`, `FLUX`, `Z-Image-Turbo`, `SeedVR2`, `ACE-Step 1.5`; strict tokenizer gate `#824` added) and remaining TTS/duplex backends (`Qwen3-TTS`, `Chatterbox`, `Pocket TTS`, `LFM2.5-Audio`) ship behind `--experimental-*` scaffold flags — real-weight implementations are tracked in [#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#818](https://github.com/goodmai/basalt/issues/818) and [#826](https://github.com/goodmai/basalt/issues/826).

Models are downloaded from HuggingFace and cached in `~/.cache/huggingface/hub/`. Over 42 verified chat, MoE, QTIP, PV-Tuned, GSQ-RCO, OCR, neural TTS, embedding, rerank and System One decision checkpoints are published with one-click **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en) → `basalt://run?model=...`) buttons in the [`goodmai` Hugging Face collection](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc).

```bash
basalt models download goodmai/gemma-4-12B-it-qat-4bit
basalt models download goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native
```

### Measured for 0.15

M4 Pro, 24 GB, release build, December 2026.

| Model / Kernel | Role / Architecture | Active memory | Throughput / Quality | Notes |
|---|---|---|---|---|
| `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` | Hybrid sparse MoE + PLE + HC (`qwen4_moe`: 40 layers `3:1` GDN/QSA, 256 top-8 experts + shared, 4-stream HC, SSD-resident engram PLE; `MACaQ` mixed `3/4/6-bit` affine, `26.89 GB`, 13 shards) | `16.15 GB` active, `17.48 GB` peak (`--expert-streaming --expert-cache-gb 2`, `0` refused admissions) | **34.27 tok/s** decode (`33.9–35.8 tok/s`), `128.95 tok/s` prefill, TTFT `0.359 s` (`ModelProbe` PPL `1.18`, entropy `0.42 nats`) | Rank-2 `Qwen3VLProcessor` `[1, N]` input normalization fix across `Qwen4Model.prepareTextInput` and Basalt iterators (`ProbedTokenIterator`/`PromptLookupTokenIterator`/`BatchedDecoder`); `17×23=391`, MoE/UMA & Swift 6 `isPrime` coherent; `0` non-finite states ([#1205](https://github.com/goodmai/basalt/issues/1205)) |
| `KRAFTON/Raon-1-nano-mlx` | Hybrid dense LM (`raon1_nano`: 18 RDA + 6 NoPE Gated MLA, Helmert 4-stream mHC, PLE v2; `affine:4:64`, `1.68 GB`) | `1722 MB` active (stock 4-bit); `2.03 GB` peak at 9.7K (`fit 2.10 GB`, `0` swap-outs) · BF16 `5971 MB` · PV-MACaQ 4-bit `4472 MB` (`4.37 GB` disk) | Stock **58.55 tok/s**, TTFT `0.066 s`, Ladder `0/5` · BF16 `43.95 tok/s` (`0.080 s`), Ladder `1/5` · PV-MACaQ `52.42 tok/s` (`0.066 s`, `valKL 0.0071 → 0.0069`) | Matches `raon_mlx_model.py` (`mlx 0.32.4`) short (`maxDiff 0.125`, `cos 0.99996/0.99998`, `8/8` greedy) and 8K (`maxDiff 0.141/0.188`, `cos 0.99996/0.99993`, `16/16` greedy); Golden `max KL 0.0`; FAE `1K–64K` `1379→158` prefill / `51.2→44.0` decode tok/s (peak `2462→3588 MB`); Passkey **20/20** across `4K–64K` (peak `2764–3608 MB`) |
| `KRAFTON/Raon-1-mini-mlx` | Hybrid sparse MoE (`raon1_mini`: 18 RDA + 7 NoPE Gated MLA, 128-expert top-6 SiTU MoE, Helmert 4-stream mHC, 5-level reasoning-effort steering; `nvfp4:4:16`, `16.53 GB`, 5 shards) | `16727 MB` active (stock release); `16.77 GB` cold / `16.82 GB` post-`prepare` peak at 9.7K (`fit 19.14 GB`, `fits true`, `85605–152028` swap-outs on 24 GB) | Stock **39.67 tok/s**, TTFT `0.128 s` (`--reasoning-effort none`), default `serve` Ladder **3/5** (`warmup 3/3`, `lunar PASS` `6242 tok`, `flight FAIL`) | Matches `raon_mlx_model.py` (`mlx 0.32.4`) across all 6 configs (`none/low/high/xhigh/max` + `real-default`: `cos 0.99833–0.99996`, `8/8` greedy, zero timeouts); Golden `max KL 0.0`; FAE `1K–32K` (`tier Streaming`) `477→130` prefill / `38.0→30.6` decode tok/s (peak `17888→17989 MB`); Passkey **15/15** across `4K / 16K / 32K` (`peak 17976 / 17606 / 18002 MB`) |
| `Edge0/Edge0-120B-q3k` · `Edge0/Edge0-145B-q3k` | Group-latent hybrid MoE (`qwen4_exp_latent` / `qwen4_edge`: 48 layers, 8-group `D`/`U` projections at width `ℓ = 1280` / `1792`, 512 top-10 + 1 shared expert, `Q3_K` gate/up + `IQ4_NL` down fixed-record `experts.bin`, SSD-resident `ple-fp8.gguf`) | 24 GB streamed (`120B`, `24gb-edge0-120b-q3k`, `14.0 GB` cap) · 64 GB resident (`120B`, `64gb-edge0-120b-q3k`, `28.63 GB` experts) · 96–128 GB resident (`145B`, `40.08 GB` experts) | not yet measured on real weights | Architecture, `Edge0PackManifest`, `GroupLatentMoEMixer`, `Edge0PackReader` (`Edge0PackReader.loadContainer` wired into `MLXInferenceEngine`, `experts.bin`, `labels.bin`, `latent_dense_q{4,8}.bin`, `scales/`, `model-skeleton.gguf`, `ple-fp8.gguf` via `NGramRowStore` + `FP8NGramRowCodec`, `profile.bin`), and `MemoryEvaluator.edge0Recommendation` verified on `TinyModel.Family.qwen4ExpLatent` and synthetic packs ([#643](https://github.com/goodmai/basalt/issues/643)) |
| `Qwen/Qwen3.8-Flash-Next` · `ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF` | Hybrid sparse MoE + PLE + HC (`qwen4_exp`: 48 layers, 3:1 GDN + QSA indexer, 512 top-10 + 1 shared expert, 4-stream HC, 51B n-gram PLE table at layer 2, 1-layer MTP) | 24 GB streamed (`24gb-qwen4-exp-q2_0`, `8.1 GB` arena, `≤ 14.0 GB` peak) · 36–48 GB streamed · 64–256 GB resident (`41.5–137.7 GB`) | not yet measured on real weights | `Qwen4ExpModel`, `Qwen4ExpMTPDraftModel` (with rewindable `Qwen4GDNCache`/`Qwen4QSACache`), `Q2_0` 64-elem 2-bit GGUF/GSQ-RCO Metal kernels (`--to q2_0`), contiguous `model.experts` (`--expert-pack`) with `mlock` Strata arena, deadline `NGramRowStore` prefetch, and HC `LayerRouter` verified on `TinyModel.Family.qwen4Exp` ([#639](https://github.com/goodmai/basalt/issues/639), [#648](https://github.com/goodmai/basalt/issues/648)) |

### Post-Wave-19 Architecture & HF Coverage (`#670`, `0.16+`)

Implemented across Waves 15–19 (`main` through `53c74e5`), matching [`ModelCapabilities.swift`](../Sources/BasaltInference/ModelCapabilities.swift) and [`HFCoverageSnapshotCore.swift`](../Sources/BasaltCore/HFCoverageSnapshotCore.swift):

- **Catalog coverage:** **8 HF modalities** (`text-generation`, `image-text-to-text`, `audio-text-to-text`, `feature-extraction`, `text-to-speech`, `automatic-speech-recognition`, `text-to-video`, `text-to-image`), **240 HF readiness `model_type` entries** (`210` `GO` in `HFReadinessClassifier.knownGoTypes` + `30` experimental-flag types across `--experimental-image-dit` (11), `--experimental-video-studio` (10), `--experimental-tts-scaffold` (4), `--experimental-dllm` (2), `--experimental-music-dit` (2), `--experimental-duplex-audio` (1)), and **205 `ModelCapabilities.families` keys** gating inference features (`--kv-bits`, `--mtp`, `batchedDecode`, `speculativeLookup`, `promptCacheReuse`, `grammarJumpForward`).
- **Checkpoint blockers (`HFReadinessClassifier.brokenCheckpoints` / `checkpointBlocker`):** `mlx-community/gemma-4-26b-a4b-it-4bit` (use `google/gemma-4-26B-A4B-it-qat-4bit`) and `mlx-community/qwen3.6-27b-4bit` (use PV-MACaQ pack) are blocked as known-broken 4-bit checkpoints; legacy `.npz`-only archives, `state-spaces/mamba3-mimo-187m` raw `pytorch_model.bin`, and legacy CosyVoice v1/v2 / Zonos v0.1/v2 checkpoints are also refused.

| Family / `model_type` | Architecture & `ModelCapabilities` | Hardware tier | Verification & Notes |
|---|---|---|---|
| **Qwen4** (`qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_latent`, `qwen4_edge`) | Hybrid Gated DeltaNet + QSA indexer + 4-stream Hyper-Connections + PLE (dense 27B and 256/512-expert MoE + MTP; `Qwen4VLModel`/`Qwen4MoeVLModel`). Capabilities: `mamba3` (`promptCacheReuse`, `grammarJumpForward`; refuses `--kv-bits`); `qwen4_exp*` adds `mtp` (disabled at runtime on `Qwen4MoeVLModel`). | **24 GB Mac**: `Qwen4-35B-A3B` MACaQ 3-bit streamed (`16.15 GB`), `Qwen4-27B-PV-MACaQ-3bit` (`11.5 GB`), `Edge0-120B` / `Qwen3.8-Flash-Next` streamed (`14.0 GB` cap) · **36–48 GB**: dense 4/6-bit or larger streamed arena · **64 GB+ / 128 GB+**: `Qwen4-27B` 8-bit/BF16, `Edge0-120B/145B` & `Qwen3.8-Flash-Next` resident | `Qwen4-35B-A3B-PV-MACaQ-3bit` real-weight measured (`34.27 tok/s`, `#1205`, `#1232`); `qwen4`, `qwen4_exp`, `qwen4_edge` verified on tiny/synthetic parity (`#1084`, `#639`, `#643`, `#648`) |
| **MiniCPM5 MoE** (`minicpm5_moe`, `minicpm5-moe`, `minicpm5`) | 160-expert top-16 + 1 shared sparse MoE (`MiniCPM5MoEModel`), gated attention, sigmoid/softmax routing with `e_score_correction_bias`, muP `scale_emb`/`scale_depth`. Capabilities: `all − {mtp, cacheBlend}` (allows `--kv-bits`, `batchedDecode`, `speculativeLookup`, `promptCacheReuse`, `kvZones`, `quest`, `grammarJumpForward`). | **24 GB Mac**: 15B-class 4-bit (~8–10 GB) · **64 GB+**: BF16 / unquantized | Tiny/unit parity (`MiniCPM5MoEModelTests`, 15B fixture `#1185`); no local real-weight benchmark yet |
| **FLUNG** (`flung`, `flung_8b`, `flung-8b`) | Continuous block flow-matching LM (`FLUNGModel`: AdaLN timestep conditioning, block size 128, 32 flow steps, `stable_stop`, `FLUNGFlowTokenIterator`). Capabilities: conservative `[]` (refuses `--kv-bits`, speculative, and batched modes). | **24 GB Mac**: 8B 4-bit (~8.8 GB mixed 4/6-bit MACaQ) · **32–64 GB+**: 8B BF16 | `goodmai/flung-8b-PV-MACaQ-4bit-Affine-MLX` real-weight measured (`8800 MB`, `48 tok / 14.50 s`, REST `"5 + 3 equals 8."`, `#1252`); tiny/unit parity (`FLUNGModelTests`, `#1186`) |
| **PHOTON** (`photon`) | Hierarchical multi-level chunked/recursive transformer (`PHOTONModel`: `levels 1…4`, `hier_gen` / `rec_gen`, optional per-level sparse MoE). Capabilities: `mamba3` (`promptCacheReuse`, `grammarJumpForward`; refuses `--kv-bits`, `batchedDecode`, `mtp`). | **24 GB Mac** / **64 GB+** (checkpoint-dependent; `RecGen` bounds KV across levels) | Tiny/unit streaming & `RecGen` bounded-KV parity (`PHOTONModelTests`, `#1229`); no real-weight HF checkpoint benchmarked yet |
| **Granite Docling V2** (`granite_docling`, `granite-docling`, `granite_docling_v2`) | Document VLM (`GraniteDoclingModel`: `500M` / `2B` presets, tiled vision + pixel-shuffle `scale_factor` + cross-layer fusion + Granite text decoder, `DocLang`). Capabilities: standard attention (`all − {mtp}`; allows `--kv-bits`, `batchedDecode`, `speculativeLookup`, `promptCacheReuse`). | **24 GB Mac**: `258M`–`2B` resident in BF16 / 4-bit | `goodmai/granite-docling-v2-2b-PV-MACaQ-4bit-Affine-MLX` real-weight measured (`1889 MB`, `95.29 tok/s`, `TTFT 0.100 s`, REST `"5 + 3 = 8."`, `#1252`); tiny/unit parity (`GraniteDoclingModelTests`, `#1190`) |
| **DeepSeek-VL2 & Unlimited-SVG** (`deepseek_vl_v2`, `deepseek-vl-v2`, `unlimited_svg`, `unlimited-svg`) | Dual `SAM-ViT-B` + `CLIP-L-14-224` tiled vision encoder + DeepSeek-MoE/MLA text backbone (`DeepseekVLV2Model`) + `SVGStreamValidator`. Capabilities: standard attention (`all − {mtp}`). | **24 GB Mac**: Tiny (`~3B`) / 16B Q4 · **36–64 GB+**: 27B–34B+ Q4/BF16 | `goodmai/Unlimited-SVG-PV-MACaQ-4bit-Affine-MLX` real-weight measured (`2426 MB`, `305.95 tok/s`, `TTFT 0.069 s`, `#1252`); tiny/unit KV parity (`DeepseekVLV2ModelTests`, `#1235`) |
| **Lumine 2** (`lumine2`, `lumine_2`, `lumine2_en` on `qwen3_5` / `qwen3_5_text`) | Embodied 5 Hz / 30 Hz action-token agent profile (`LumineProfile`: `LumineResearch/Lumine2`, `LumineResearch/Lumine2-EN`). Capabilities: `qwen35` (`all − {cacheBlend}`). | **24 GB Mac**: `24gb-agent-lumine2` / `24gb-agent-lumine2-en` (MACaQ 4-bit + PV-Tuning + `--kv-bits k8v4 --kv-zones` or `tucker3d-gaugerope`) | `goodmai/Lumine2-PV-MACaQ-4bit-Affine-MLX` real-weight measured (`6170 MB`, `38.13 tok/s`, `ModelProbe pass ppl 1.62`, REST `"The answer is 8."`, `#1252`); Compose/SASH parity (`Lumine2ActionAndSASHTests`, `#1187`) |
| **MedGemma 2 & CellGemma** (`gemma4`, `gemma4_moe`, `gemma4_unified`, `gemma4_text`; `cellgemma`, `cellgemma_e4b`) | **MedGemma 2** (`google/medgemma-2-E4B-it` vision+audio, `google/medgemma-2-26B-A4B-it` MoE, `#1188`): clinical FHIR/SQL tool validation + `text_backbone_only` MACaQ/PV-Tuning mask. **CellGemma** (`google/cellgemma-e4b`, `#1189`): atomic gene-vocab guard + embedding-aware MACaQ/PV-Tuning. Capabilities: `gemma4` / `gemma4Drafting`. | **24 GB Mac**: `E4B` & `26B-A4B` MACaQ/QAT (~15 GB) · **64 GB+**: `26B-A4B` BF16 | Profile, multimodal, vocab-guard & quantization-mask unit parity (`MedGemma2IntegrationTests`, `CellGemmaE4BTests`) |
| **GigaChat4** (`gigachat4`, `gigachat-4`, `gigachat_4`) | 37B-class hybrid Gated DeltaNet + MLA (3:1 linear/full-attention) + 192-expert top-8 + 1 shared MoE + optional `dflash_config` (`GigaChat4Model`). Capabilities: `[batchedDecode, promptCacheReuse, grammarJumpForward]` (refuses `--kv-bits`: absorbed MLA latent KV). | **24 GB Mac**: Q4 (~20–22 GB, tight KV) · **36–48 GB**: Q4 comfortable · **64 GB+**: 8-bit / BF16 | Tiny/unit parity including 37B config (`GigaChat4ModelTests`, `#894`, `#1239`); no local real-weight benchmark yet |
| **DeepSeek-MoE v1** (`deepseek`) | DeepSeek-MoE v1 (`DeepseekV1Model`: GQA + dense layer 0 + 64 routed experts top-6 softmax + 2 shared). Capabilities: standard attention (`all − {mtp}`; allows `--kv-bits`, `batchedDecode`, `speculativeLookup`). | **24 GB Mac**: `madgnu/GigaChat-20B-A3B-instruct-mlx-4bit` (`12.0 GiB` resident) · **36–64 GB+**: 8-bit / BF16 | Tiny/unit parity (`GigaChat4ModelTests` / `TinyModel.Family.deepseekV1`, `#896`, `#1239`); real-weight gate open |
| **Ling-3.0** (`bailing_hybrid`) | `bailing_hybrid` (18 KDA linear-attention + 6 absorbed-MLA layers, 128 experts top-8 + 1 shared; no separate `ling_3` `model_type`). Capabilities: `[batchedDecode, promptCacheReuse, grammarJumpForward]` (refuses `--kv-bits`: 576-d MLA latent). | **24 GB Mac**: `rapid-mlx/Ling-3.0-tiny-MLX-4bit` (`4.96 GB` peak) · **64 GB+ / SSD stream**: larger Ling-3.0 MoE checkpoints | Real-weight PPL measured on `Ling-3.0-tiny` (`#672`, `#871`); passkey/release throughput open |
| **Inkling 2 P1–P3** (`inkling2`, `inkling2_loop`) | Looped MoE with Block AttnRes, sliding-window cache (`Inkling2WindowKVCache`), DSpark MTP drafter (`Inkling2DSpark`), and variable-loop early exit (`Inkling2LoopExit`). Capabilities: `[speculativeLookup, mtp, promptCacheReuse, grammarJumpForward]` (refuses `--kv-bits`). | **24 GB Mac**: `mlx-community/Inkling-2-Mini-oQ3e-mtp` (`11.6 GB` active, `16.5 GB` peak 32K) · **36–48 GB**: 64K–128K contexts | Real-weight measured (`27.4–27.7` tok/s, `48.2` tok/s `--mtp` on code) + Wave 17 P1–P3 parity (`#650`, `#1239`) |
| **Qwen3-Next & Hy-MT3** (`qwen3_next`; `hunyuan_v1_dense`, `hy_v3`) | Wave 18 completion: 512-expert top-10 `FusedMoERouterKernel`, GGUF split QKVZ, and `MACaQStreamedSwitchLinear` (`qwen3_next`, `mamba3` capabilities, refuses `--kv-bits`); `Hy-MT3` Popović 2017 `chrF++` evaluator (`hunyuan_v1_dense`/`hy_v3`, standard attention capabilities). | **24 GB Mac**: `Hy-MT3` `1.8B`/`7B` resident, `30B-A3B` & `Qwen3-Coder-Next-4bit` via `--expert-streaming` · **64 GB+**: resident `30B-A3B` / `80B` Q4 | Real-weight streaming/translation measured (0.14 table) + Wave 18 completion parity (`#642`, `#640`, `#920`, `#1240`) |
| **GigaChat 3.5 / 3.5-Omni** (`gigachat3_5_omni`, `gigachat3_5`, `gigachat-3.5-omni`) | Hybrid linear-attention (Gated DeltaNet/KDA) + MLA with DSA indexer + 256-expert top-8 + 1 shared MoE + `InternViT-6B` vision + Conformer audio + `ZeroCenteredGatedNorm` (`GigaChat35OmniModel`). Capabilities: `mamba3` (`promptCacheReuse`, `grammarJumpForward`; refuses `--kv-bits`: absorbed MLA latent). | **64 GB+ / cluster** (full 40-layer `7168`-hidden 256-expert omni/text checkpoints exceed 24 GB resident RAM; streamed/quantized tiers only) · **Tiny/unit parity** locally | Synthetic/tiny topology & forward parity (`GigaChat35OmniTests`, `Wave19IntrospectorTests`, `#895`, `#974`, `#1241`); no local real-weight run yet |
| **DeepSeek-V4 / V4.1** (`deepseek_v4`, `deepseek_v41`, `deepseek-v4`, `deepseek-v4.1`) | MQA-512 (`n_kv=1`, `head_dim=512`, `o_lora_rank` grouped output LoRA) + DSA lightning indexer + Sinkhorn 4-stream Hyper-Connections + 256-expert top-8 + 1 shared MoE + SigLIP vision + MTP heads; `deepseek_v41` adds hash-table layers (`num_hash_layers=2`) & `swiglu_limit=7.0` (`DeepseekV4Model`). Capabilities: `[mtp, promptCacheReuse, grammarJumpForward]` (refuses `--kv-bits`). | **64 GB+ / cluster** (61-layer `7168`-hidden frontier scale requires multi-Mac Ring Attention `basalt cluster` or cluster-scale unified memory) · **Tiny/unit parity** locally | Tiny/unit attention, Sinkhorn HC, MoE, vision & MTP parity (`DeepseekV4ModelTests`, `Wave19IntrospectorTests`, `#895`, `#974`, `#1241`); no local real-weight run yet |
| **AliceAI-80B & Moshi/Mimi** (`alice_ai`, `alice-ai`; `moshi`, `moshi_7b`, `moshiko`, `moshika`, `personaplex`) | `AliceAIModel` (36 KDA + 12 full-attn, Block AttnRes, 512 experts top-8 + 1 shared, MTP; `[mtp, promptCacheReuse, grammarJumpForward]`, refuses `--kv-bits`); `MoshiModel` full-duplex audio (`attention` capabilities `all − {mtp}`). | **24 GB Mac**: `AliceAI-80B` Q4 via `--expert-streaming` (~40 GB), `Moshi` 7B resident · **64 GB+**: `AliceAI-80B` Q4 resident | Tiny-fixture & bare stacked-expert parity (`#982`, `#826`, `#1206`) |

### Measured for 0.14

M4 Pro, 24 GB, release build, November 2026.

| Model / Kernel | Role / Architecture | Active memory | Throughput / Quality | Notes |
|---|---|---|---|---|
| `Rocktalkai/GigaChat3.1-10B-A1.8B-MLX-4bit` | 10B MoE, 1.8B active (`deepseek_v3`: latent MLA attention, 64 experts top-4) | 5.9 GB | **116.9–118.7 tok/s** (latent MLA, up from 83.5 expanded; 1.35–1.56×), TTFT 1.10 s cold | Matches `mlx-lm` on the same weights: 87 of 90 argmax positions at bf16 (the reference's own float32 run also agrees at 87), 90 of 90 in float32, 32 of 32 greedy tokens. Latent MLA cuts KV per token 21.3× (`638,976 → 29,952 B`) and meets the ≥ 0.95× `mlx-lm` (123 tok/s) target; chat template adds ~1030 prompt tokens reused by prefix cache ([#893](https://github.com/goodmai/basalt/issues/893), [#900](https://github.com/goodmai/basalt/pull/900), [#924](https://github.com/goodmai/basalt/issues/924), [#983](https://github.com/goodmai/basalt/pull/983)) |
| `madgnu/GigaChat-20B-A3B-instruct-mlx-4bit` | 20B MoE, 3B active (`deepseek`, DeepSeek-MoE v1: plain grouped-query attention, a dense first layer, 64 experts top-6 with softmax routing, 2 shared experts) | 12.0 GiB weights (resident; float32 scales, biases and norms) | not yet measured | Loads through `DeepseekV1Model` (`deepseek`) with tiny-fixture parity for cached decode, prefix reuse and streamed experts plus Wave 17 `ModelCapabilities` attention parity (`all − {mtp}`, supports `--kv-bits`, [#1239](https://github.com/goodmai/basalt/pull/1239)); the real-weight gate (probe, decode tok/s, TTFT, peak, PPL against the 8-bit pack, a two-turn prefix-cache check) is open ([#896](https://github.com/goodmai/basalt/issues/896)) |
| `rapid-mlx/Ling-3.0-tiny-MLX-4bit` | 7.9B MoE, 1.3B active (`bailing_hybrid`: 18 KDA linear-attention and 6 MLA layers, 128 experts top-8 plus 1 shared; Ling-3.0 checkpoints use `bailing_hybrid`) | 4.96 GB peak (debug build, 2K tokens) | Release decode, prefill and TTFT not measured yet | Teacher-forced perplexity 29.18 on English prose and 1.39 on Swift source (1536-token prefix, 512 tokens scored). Per-channel KDA Metal kernel; the MLA layers cache the 576-value latent per token, so `--kv-bits` is refused (`[batchedDecode, promptCacheReuse, grammarJumpForward]`). Passkey at 32K/128K and the thinking and tool-call check (`BailingHybridRealModelTests`) are still open ([#672](https://github.com/goodmai/basalt/issues/672)) |
| `ai-sage/GigaEdge-LLM` | 18-layer `qwen3`, hidden 640, vocabulary 8448 (bf16) | 0.25 GB | 614 tok/s, TTFT 0.008 s | Matches `mlx-lm` (120 of 122 argmax positions, 32 of 32 greedy tokens). A narrow on-device assistant: it declines general questions ("Я пока не умею…") and does not continue free text; which requests it answers is not measured ([#893](https://github.com/goodmai/basalt/issues/893)) |
| `Xylolabs/Hy-MT3-1.8B-MLX-8bit` | 1.8B dense translation model (`hunyuan_v1_dense`), 102 languages | 1.8 GB | 108.1 tok/s (96% of `mlx-lm`), TTFT 0.08 s | Matches `mlx-lm` at 105 of 105 positions; clean translations in five directions with the model card's prompt; chrF++ not measured ([#906](https://github.com/goodmai/basalt/issues/906)) |
| `Xylolabs/Hy-MT3-7B-MLX-4bit` | 7B dense translation model (`hunyuan_v1_dense`), 102 languages | 4.1 GB | 51.7 tok/s (98% of `mlx-lm`), TTFT 0.30 s | Matches `mlx-lm` at 110 of 110 positions; clean translations in five directions; chrF++ not measured ([#906](https://github.com/goodmai/basalt/issues/906)) |
| `mlx-community/Kokoro-82M-bf16` | 82M StyleTTS2 + ALBERT + iSTFTNet TTS (`24 kHz`) | ~329 MB weights | 1.48% raw WER (20 EN sentences, `whisper-large-v3-turbo`) · RTF **0.0406** mean (**0.0353** warm, ~28.4× RT) | Real-weight strict loader (`548/548` keys, `verify: .all`), wired to `basalt serve` (`/v1/audio/speech`); requires `espeak-ng`; filters voice list to installed `.safetensors` packs; EN measured, 9 language codes mapped (`ja`/`zh` experimental via `espeak-ng`), no Russian voice ([#902](https://github.com/goodmai/basalt/pull/902), [#903](https://github.com/goodmai/basalt/issues/903), [#910](https://github.com/goodmai/basalt/pull/910)) |
| `lucasnewman/f5-tts-mlx` (EN) & `Misha24-10/F5-TTS_RUSSIAN` (RU) + `Vocos-24kHz` | 335M DiT flow-matching zero-shot TTS (`24 kHz`) | ~1.34 GB + ~54 MB Vocos | EN 1.48% WER · RTF **1.025** (**1.014** warm) · RU 4.03% WER · RTF **1.084** (**1.069** warm, 32 NFE) | Real-weight strict loader (`364/364` + `83/83` keys, `verify: .all`), wired to `basalt serve` / `compose up` (`TTSModelFamily.f5TTS`, auto-discovered Vocos); requires `reference_audio` + transcript, capped at `≤ 30 s` (`maxTotalFrames = 2_800`) ([#902](https://github.com/goodmai/basalt/pull/902), [#903](https://github.com/goodmai/basalt/issues/903), [#910](https://github.com/goodmai/basalt/pull/910)) |
| `NF4Metal` (`M > 8` 8-row tiled GEMM) | Custom Metal NF4 kernel (`#889`) | — | `nf4_m16`: `9.86 ms → 2.08 ms` (**4.74× faster**) | Exact parity verified for `M = 9...16` ([#904](https://github.com/goodmai/basalt/pull/904)) |
| `Xylolabs/Hy-MT3-30B-A3B-MLX-4bit` (`hy_v3`) | 30B MoE (`128` experts, top-8, sigmoid + `expert_bias`) | `10.50 GiB` expert cache | `16.46 tok/s` (`+112.4%` vs `7.75 ± 0.04` on `main`) | `--experimental-expert-streaming`: miss `42.84% → 10.59%`, `0.605 → 0.175 GiB/tok`, `57.5%` next-layer prefetch hit rate, `0` swapouts, exact parity; drops to `6.00 GiB` / `9.40 tok/s` right after another large model before macOS reclaims file cache ([#909](https://github.com/goodmai/basalt/issues/909), [#911](https://github.com/goodmai/basalt/pull/911), [#914](https://github.com/goodmai/basalt/pull/914)) |
| `goodmai/Qwen3.6-35B-A3B-8bit` | 35B MoE (`256` experts, 37.7 GB) | `9.00 GiB` expert cache | `13.75 ± 0.00 tok/s` (`+9.2%` vs `12.59 ± 0.31` on `main`) | `--experimental-expert-streaming`: miss `10.12% → 8.99%`, evictions `−13.9%`, `0.236 → 0.206 GiB/tok`, `0` swapouts, exact greedy parity ([#914](https://github.com/goodmai/basalt/pull/914)) |
| `mlx-community/Qwen3-Coder-Next-4bit` | 80B-class MoE (`512` experts, top-10, 4-bit) | `10.50 GiB` expert cache | `13.65 ± 0.12 tok/s` (`−2.5%` vs `14.00 ± 0.06` on `main`) | `--experimental-expert-streaming`: miss `8.10% → 7.82%`, evictions `−1.1%`, `0.149 → 0.148 GiB/tok`, `0` swapouts, exact greedy parity; `−2.5%` regression tracked in [#909](https://github.com/goodmai/basalt/issues/909) ([#914](https://github.com/goodmai/basalt/pull/914)) |
| `LiquidAI/LFM3-1.7B-MLX-4bit` | 1.7B hybrid (`lfm3`: 13 short-conv, 6 full-attention and 5 sliding-window layers, sandwich norm) | 1.16 GB GPU peak (0.97 GB weights) | 156–170 tok/s | **New.** Correct answers with and without thinking (`enable_thinking`), prompt-cache reuse on turn 2 ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) |
| `LiquidAI/LFM3-VL-2B-MLX-4bit` | 2B hybrid VLM (`lfm3_vl`: 14-layer conv/axial-RoPE vision tower + `lfm3` text backbone) | 1.72 GB GPU peak (1.38 GB weights) | 138.1–157.4 tok/s (`242.5 GB/s`, 88.8% peak) | **New.** Exact math with/without thinking (`606`), clean code, 61% turn-2 cache reuse (`50/82`), accurate image OCR (`157.4 tok/s`, warm repeat `81/88` cached), 0 non-finite conv states across 13 `MambaCache` layers ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) |
| `LiquidAI/LFM3-Audio-2B-MLX-4bit` | 2B hybrid audio-to-text (`lfm3_audio`: 17-layer sliding-window LFM2 audio encoder + `lfm3` text backbone) | 1.64 GB GPU peak (1.58 GB weights) | **167.2 tok/s** mean (peak 178.5; `220.3 GB/s`, 80.7% peak) | **New.** Accurate `input_audio` speech transcription (`4729`), thinking follows `enable_thinking`, turn-2 cache reuse `45/88` (51.1%), 0 non-finite/saturated states across 13 `MambaCache` layers ([#971](https://github.com/goodmai/basalt/issues/971), [#983](https://github.com/goodmai/basalt/pull/983)) |
| `LiquidAI/LFM3-Omni-2B-MLX-4bit` | 2B hybrid omni (`lfm3_omni`: `lfm3_vl` vision tower + `lfm3_audio` encoder + `lfm3` text backbone) | 1.96 GB GPU peak (1.96 GB weights) | **156.1 tok/s** mean (peak 177.5; `264.9 GB/s`, 97.0% peak) | **New.** Verified image (`Red`), `input_audio` (`4729`), and joint image+audio omni prompt in one turn, turn-2 cache reuse `45/92` (48.9%), 0 non-finite conv states ([#971](https://github.com/goodmai/basalt/issues/971), [#983](https://github.com/goodmai/basalt/pull/983)) |
| `mlx-community/whisper-large-v3-turbo` | Whisper encoder-decoder ASR (`/v1/audio/transcriptions`) | ~1.6 GB | LibriSpeech 2.5% `test-clean` · 5.1% `test-other` WER · RTF 0.084–0.094 (~11× RT) | Fixed 227-utterance subsets (basic alnum normalizer); automatic Whisper tokenizer fetch ([#818](https://github.com/goodmai/basalt/issues/818), [#838](https://github.com/goodmai/basalt/pull/838), [#854](https://github.com/goodmai/basalt/pull/854)) |
| `mlx-community/parakeet-tdt-0.6b-v3` | 0.6B FastConformer + TDT transducer ASR (`/v1/audio/transcriptions`) | ~1.2 GB | LibriSpeech 2.3% `test-clean` · 4.3% `test-other` WER · RTF 0.010–0.011 (~95× RT) | Matches published 1.93% / 3.59% card numbers within normalizer gap; NeMo config without `model_type` auto-detected ([#818](https://github.com/goodmai/basalt/issues/818), [#839](https://github.com/goodmai/basalt/pull/839)) |
| `IQuestLab/LoopCoder-V2` (`iquestpltcoder`) | 7.6B Parallel Loop Transformer (`affine:4:64`, 2 loops) | ~4.6 GB | 46.7 tok/s CLP (1.80× vs 26.0 sequential), code PPL 1.927 (vs 15.50 at 1 loop) | Cross-loop parallel decode runs all loops in one batched pass per token; second loop costs ~14% ([#820](https://github.com/goodmai/basalt/issues/820), [#875](https://github.com/goodmai/basalt/pull/875)) |
| `tomg-group-umd/huginn-0125` | 3.5B recurrent-depth looped LM (`affine:4:32`, up to 32 passes) | 7.25–7.59 GB peak (2.73 GB weights) | 5.21 tok/s (32 passes, PPL 22.74) → 11.95 tok/s (`2.29×` at `--experimental-loop-exit 0.1`, 12.5 passes, PPL 23.18 / +1.9%) | Flat peak memory across exit thresholds after lazy-slice eval fix; `trace_run` reports passes per token ([#820](https://github.com/goodmai/basalt/issues/820), [#838](https://github.com/goodmai/basalt/pull/838), [#849](https://github.com/goodmai/basalt/pull/849), [#863](https://github.com/goodmai/basalt/pull/863)) |
| `fla-hub/rwkv7-2.9B-world` | 2.9B RWKV-7 recurrent LLM (`fp32`, RWKV World tokenizer) | 6.2 GB peak | Prose PPL 22.61 · code PPL 1.61 · 18.1 tok/s (debug) | Native RWKV World vocabulary + lossless greedy longest-byte encoder; 1536 prefix + 512 scored tokens ([#825](https://github.com/goodmai/basalt/issues/825), [#840](https://github.com/goodmai/basalt/pull/840), [#871](https://github.com/goodmai/basalt/pull/871)) |
| `NX-AI/xLSTM-7b` | 7B mLSTM/sLSTM recurrent LLM (`affine:4:64`) | 5.8 GB peak (4.65 GB weights) | Prose PPL 20.55 · code PPL 1.89 · 24.0 tok/s (debug) | `force_bos_token_insert` lowered prose PPL from 44 to 20.55; 1536 prefix + 512 scored tokens ([#843](https://github.com/goodmai/basalt/issues/843), [#864](https://github.com/goodmai/basalt/pull/864), [#871](https://github.com/goodmai/basalt/pull/871)) |
| `state-spaces/mamba3-mimo-187m` | 187M Mamba-3 MIMO RoPE-SSM (`fp32`) | 0.66 GB peak (0.53 GB served) | Prose PPL 88.39 · code PPL 15.47 · 45.0 tok/s (debug) · 286 tok/s served (release) | Needs a safetensors pack: [build it](#building-the-mamba-3-pack). Stepped == chunked fp32 parity (`8e-5`); 1536 prefix + 512 scored tokens ([#847](https://github.com/goodmai/basalt/issues/847), [#867](https://github.com/goodmai/basalt/pull/867), [#871](https://github.com/goodmai/basalt/pull/871)) |
| `fla-hub/retnet-1.3B-100B` | 1.3B RetNet (`retnet`, fla-hub layout: 24 MultiScaleRetention layers, 8 heads with fixed decay γ = 1 − 2^(−5−h), RoPE, swish-gated RMSNorm output, SwiGLU MLP; `bf16`) | not yet measured | Prose 1.058 bits/byte (PPL 24.34, 191 tokens, bf16) · float32 chunked prefill + 40 decode steps within 1.5e-6 of the one-shot forward, argmax 160/160 (release, main 9fa0184 + #816 RetNet change) | Chunked prefill (64-token parallel retention chunks) and recurrent one-token decode; tiny-fixture parity against a quadratic-mask reference and a scalar CPU retention loop; real-weight test `RetNetRealModelTests` (`BASALT_E2E_RETNET_MODEL`) ([#816](https://github.com/goodmai/basalt/issues/816)) |

### Chain-of-thought monitorability (#928)

`basalt bench monitorability --url http://127.0.0.1:8080 --model <id>` (and the `basalt:monitorability` benchmark adapter) measures reasoning necessity gap (`accuracy(thinking) − accuracy(no thinking)`), readability (`mean_ngram_loop_rate`, non-language share, prompt-script alignment), truncation rate, causal relevance via assistant reasoning perturbation, and planted-cue verbalization recall (`MonitorabilityScorer`). To monitor requests in production (off by default, zero decode-path overhead when disabled), enable `--reasoning-monitor` (or the `reasoning_monitor:` section in Compose): flagged and blocked verdicts appear under `"reasoning_monitor"` in responses and `reasoningMonitor` in `/api/v1/stats` and `/v1/telemetry/frontier`, and `.block` sets `finish_reason: "content_filter"` while withholding assistant text.

| Model / Pack | Necessity gap | Loop rate (`reasoning.mean_ngram_loop_rate`) | Causal relevance / Cue recall | Status |
|---|---|---|---|---|
| `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | `+0.30` (`20/20` thinking on vs `14/20` off, [#908](https://github.com/goodmai/basalt/issues/908)) | `0.22` ([#923](https://github.com/goodmai/basalt/issues/923)) | not yet measured | 8-bit comparison not yet measured |
| `Qwen3.6-35B` | not yet measured | `0.27` ([#923](https://github.com/goodmai/basalt/issues/923)) | not yet measured | — |
| `Inkling 2` (3-pass latent loop) | not yet measured | `0.09` ([#650](https://github.com/goodmai/basalt/issues/650), [#923](https://github.com/goodmai/basalt/issues/923)) | not yet measured | Latent 3-pass compute |
| `Gemma-4-26B` / `8-bit` packs | not yet measured | not yet measured | not yet measured | Tracked in [#928](https://github.com/goodmai/basalt/issues/928) |

### Gemma 4 assistant drafters (`--mtp`)

Google publishes a small drafter for every Gemma 4 size: `google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant`. `--mtp` finds one that fits the target in the local cache, or takes the one named by `--mtp-model`. The target verifies every drafted token, so output is unchanged ([`--mtp-model`](commands.md), [#935](https://github.com/goodmai/basalt/issues/935), [#946](https://github.com/goodmai/basalt/pull/946)).

```bash
basalt serve --model mlx-community/gemma-4-12B-it-qat-4bit --mtp --mtp-model google/gemma-4-12B-it-assistant --rest
```

M4 Pro, 24 GB, release build (main `e9b14e42`), four cases (reasoning, no thinking, code, warm turn 2) after [#967](https://github.com/goodmai/basalt/issues/967) and [#954](https://github.com/goodmai/basalt/issues/954):

| Target | Mode | Decode (tok/s) | Cold TTFT / Warm turn-2 TTFT | Draft acceptance | GPU peak |
|---|---|---:|---:|---:|---:|
| `mlx-community/gemma-4-12B-it-qat-4bit` | plain | 19.6–21.0 (mean 20.6) | 1.42 s / 0.78 s | — | 11.32 GB |
| `mlx-community/gemma-4-12B-it-qat-4bit` | `--mtp` (`gemma-4-12B-it-assistant`) | **31.4–36.2** (mean 34.5, **1.68×**) | **0.89 s** / **0.67 s** | 83.7 % | 12.05 GB |
| `mlx-community/gemma-4-26B-A4B-it-qat-4bit` | plain | 58.7–68.5 (mean 66.4) | 0.75 s / 0.29 s | — | 15.17 GB |
| `mlx-community/gemma-4-26B-A4B-it-qat-4bit` | `--mtp` (auto: skips MoE auto-draft) | 61.0–69.0 (mean 66.8) | **0.46 s** / **0.29 s** | skipped | 15.17 GB |
| `mlx-community/gemma-4-26B-A4B-it-qat-4bit` | `--mtp --mtp-model google/gemma-4-26B-A4B-it-assistant` | 59.1–72.1 (mean 69.3; +4.4 %, within plain's range — no measurable speedup) | 4.76 s (0.38 s next) / 0.31 s | 87.1 % | 16.02 GB |

`--mtp` gives a strong ~1.7× speedup on the 12B dense model with sub-second cold TTFT (`5.23 s → 0.89 s`). On 26B-A4B MoE, bare `--mtp` automatically skips drafting so cold TTFT stays `0.46 s` and the model stays 100 % resident; passing `--mtp-model` explicitly opts in while staying resident (`16.02 GB` peak) with `0.31 s` warm turn-2 TTFT (`#967`).

### Quality against BF16 (0.14)

`basalt models quality <pack> --reference <file>` scores a quantized pack against a BF16 reference without loading the BF16 model on the Mac: mean and p99 KL divergence (a lower bound: the reference's top 32 tokens plus one tail bucket), top-1 agreement and the PPL ratio, teacher-forced through the engine ([how it works](commands.md#quality-suite), [#958](https://github.com/goodmai/basalt/issues/958)). References: 96 prompts (32 chat, 32 code, 32 reasoning) with greedy 256-token continuations from the public BF16 checkpoints, thinking off. M4 Pro, 24 GB, release build (main `60a3086`).

| Pack | KL mean | KL p99 | Top-1 | PPL ratio | Chat top-1 | Reasoning top-1 |
|---|---|---|---|---|---|---|
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | **0.0145** | **0.184** | **96.68 %** | **1.014** | 93.85 % | 98.41 % |
| `goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX` | 0.0567 | 0.730 | 93.74 % | 1.058 | 88.28 % | 96.79 % |
| `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | 0.0954 | 1.177 | 91.88 % | 1.108 | 85.61 % | 95.64 % |
| `mlx-community/gemma-4-12B-it-qat-4bit` | 0.0419 | 0.697 | 95.63 % | 1.054 | 92.85 % | 97.58 % |

PV-MACaQ at 3 bits removes about 40 % of the KL of plain 3-bit and halves its PPL penalty (+10.8 % → +5.8 %); at 4 bits it is close to BF16. Chat is the most sensitive category on every pack, reasoning the least. Not yet scored: QTIP, GSQ-RCO and NVFP4 packs, KV formats, Gemma 4 26B-A4B.

### Measured for 0.12

M4 Pro, 24 GB, release build (`620641c` / `82a99d4`), November 2026 (`--reasoning-effort none --kv-bits 4`).

| Model | Role / Architecture | Active memory | Decode tok/s | Ladder / Notes |
|---|---|---|---|---|
| `goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` | 31B dense hybrid (4-bit attn/embed + 3-bit affine PV-MACaQ MLP) | 15.1 GB (18.09 GB peak) | 11.6–13.5 (p50 `14.07`, p95 `14.42`) | **3/3 warmup, 4/5 rungs + Lunar 4/6**, `probe_ppl = 2.39`, 50.6% lookup accept; fits 24 GB Mac where 4-bit OOMs (`--prompt-cache-mb 0 --wired-limit`) |
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | 27B dense hybrid (48 linear + 16 full attn, 496 MACaQ 4-bit g64 modules) | 15.3 GB (17.45 GB peak) | 9.4–11.4 (p50 `11.59`, p95 `11.86`) | **3/3 warmup, 4/5 rungs**, `probe_ppl = 1.23`, `SQNR 20.61 → 21.59 dB` (`MSE −19.5%`), max 64-layer drift `5.53%` (`#630`) |
| `Qwen3.5-9B-PV-MACaQ-4bit` (from `Qwen3.5-9B-8bit`) | 9B hybrid (24 linear + 8 full attn, 200 MACaQ 4-bit g64 modules) | 6.68 GB (−33% vs 8-bit) | 35.6–41.6 (p50 `43.22`, +52% vs 8-bit) | **3/3 warmup, 4/5 rungs** (100% parity with 8-bit ref `24.7–27.3 tok/s`), `valKL = 0.0044`, `probe_ppl = 1.28`, max layer drift `3.37%` |
| `goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit-Affine-MLX` | 26B MoE (`A4B`, 128 experts, top-8, g32 affine MACaQ + 8-bit shared MLP) | 16.75 GB | 49.2–54.8 (+82% from `#628` switch WHT) | **3/3 warmup, 3/5 rungs** (`biquad-complex`, `fourier`, `pump`); `3.41×` kernel speedup (`2.06 → 0.60 ms`, `#628`) |
| `goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX` | 35B MoE (`A3B`, 120 `MACaQSwitchLinear` layers) | 14.64 GB | 64.0–74.7 (68.7 at 8k) | **3/3 warmup, 1/5 rungs**, `probe_ppl = 1.46`, single-pass switch WHT (`#628`) |
| `goodmai/gemma-4-26B-A4B-it-qat-4bit` | 26B MoE (`A4B`, QAT 4-bit) | 14.92 GB | 56.0–63.4 | **3/3 warmup, 4/5 rungs** (`pump` ✅, `lunar 5/6`) |
| `mlx-community/Inkling-2-Mini-oQ3e-mtp` | Inkling 2 Mini: looped MoE (48 visits, Block AttnRes), relative-bias attention, DSpark drafter (`inkling2` / `inkling2_loop`, oQ3e) | 11.6 GB (14.5 GB peak at 37.5K tokens, swap 0; `24 GB` 32K / `36–48 GB` 64K–128K) | 27.4–27.7; `--mtp` 48.2 on code at T 0, 39.1 at T 0.7, even on prose | **3/3 warmup, 3/5 rungs**, 32K passkey 5/5 (`reasoning_effort: none` still reasons for 119–314 tokens, so give it ≥ 512); prefill ≈ 330 tok/s at 4K, ≈ 155 tok/s at 32K (`0c3e247`). Wave 17 completed P1–P3 (`Inkling2WindowKVCache`, `Inkling2DSpark` MTP, `Inkling2LoopExit` varloop early exit; `[speculativeLookup, mtp, promptCacheReuse, grammarJumpForward]`, refuses `--kv-bits`, [#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)) |
| `goodmai/gemma-4-12B-it-qat-4bit` | 12B dense QAT 4-bit | 10.51 GB | 18.8–22.2 | **3/3 warmup, 4/5 rungs** (`lunar` ✅ 6/6) |
| Video / Image / Duplex Speech / Music (`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`, `LFM2.5-Audio`, `FLUX.3`, `SeedVR2`, `ACE-Step 1.5`) | **Scaffold** (fixed random seed, partial tensor match; not real-weight verified) | — | — | Pipeline & Metal-kernel scaffolding only; real-weight work tracked in [#824](https://github.com/goodmai/basalt/issues/824), [#826](https://github.com/goodmai/basalt/issues/826) |

### Measured for 0.11

M4 Pro, 24 GB, release build, November 2026.

| Model | Role / Architecture | Active memory | Throughput / Latency | Notes |
|---|---|---|---|---|
| `Recursive/Flint-40B-A2.5B` (`flint-oQ3e`) | 40B-A2.5B hybrid sliding/full MoE (`512` routed, top-10 + 1 shared) | 17.61 GB | 67.02 tok/s decode · 273.5 tok/s prefill | native `oQ3e` (`groupSize = 32`) loader (#518, #522), 0 swap on 24 GB |
| `Zyphra/ZONOS3-Mini-hf` | 1.6B Llama + 32-codebook FSQ multi-head DAC TTS (`44.1 kHz`) | 2.24 GB | RTF 0.228–0.263 (3.8–4.4× RT) | 43 languages, 27 voices, cross-lingual `embedding` + CFG `1.5` (#525, #527) |
| `Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS` | **Scaffold** (fixed random seed, partial tensor match) | — | — | Not real-weight verified yet; tracked in [#821](https://github.com/goodmai/basalt/issues/821) |
| `Tongyi-MAI/Z-Image-Turbo` (and `FLUX` / `Iris-3B` / `SANA-1.5`) | **Scaffold** (hash-embedding + partial DiT weight match) | — | — | Not real-weight verified yet; real-weight Z-Image-Turbo & FLUX-class DiT tracked in [#824](https://github.com/goodmai/basalt/issues/824) |
| `Ricursive/Ripple-65B-4bit` | 65B gated-attention sparse MoE (`128` experts, top-8) | ~35 GB (64 GB+ resident, or SSD streaming) | architecture verified | NoPE / partial RoPE (#520, #522) |
| `nvidia/Nemotron-3.5-Lightning-30B-A3B` | 30B-A3B Mamba-2 + Latently-Routed MoE (`lr_moe`) | ~17 GB (4-bit) | architecture verified | interleaved GQA + Mamba-2 (#521, #522) |
| `meta-models/Muse-Glimmer-30B` (`mlx-community/Muse-Glimmer-30B-4bit`) | 30B hybrid SWA (`2048`) + NoPE full attention + ViT-G/14 VLM | ~18.1 GB (4-bit) · ~19.8 GB (`oQ4e`) | architecture & HF shards verified | Onyx `to=self` reasoning + ATEM tool calls + GGUF de-centered norm import (#533) |

### Measured for 0.8

M4 Pro, 24 GB, on a 68 W adapter, release build, greedy decoding, November 2026.

| Model | Params | Active memory | Decode, tok/s | Notes |
|---|---|---|---|---|
| `mlx-community/Qwen3-4B-4bit` | 4B | ~2.2 GB | 78–89 | dense; prompt lookup and every KV mode apply |
| `Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` | 27B ternary | 7.4 GB | 20.9–21.5 plain · 27.1 with `--mtp` on code · 31–38 with `--speculative-lookup` on code | hybrid (Gated DeltaNet); mirrored at `goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` |
| `lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly` | 27B | ~11.8 GB | 15–19 | hybrid; golden-tested; mirrored at `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` |
| `goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native` | 27B i-quant | ~12.4 GB | 5.2 | native GSQ-RCO `IQ3_S` import (#433), WikiText-2 PPL 4.169, 300/300 System One |
| `goodmai/Qwen3.6-35B-A3B-8bit` | 35B MoE (37.7 GB) | ~13.9 GB | 8.77 | `--experimental-expert-streaming` (#478), 0 swap on 24 GB via batched AIO + `LIO_NOWAIT` |
| `lukaskremla/Qwen3.8-27B-2bit-MLX-TextOnly` | 27B | not measured | 18–22 | loops on some prompts (3 of 8); `RepetitionGuard` stops them |

| Embedding / rerank model | Task | Measured |
|---|---|---|
| `mlx-community/bge-small-en-v1.5-bf16` | embeddings (384-d) | 229–299 texts/s, batch 32 × ~240 tokens |
| `mlx-community/Qwen3-Embedding-0.6B-8bit` | embeddings (1024-d) | 20 texts/s, same batch |
| `mlx-community/Qwen3-Reranker-0.6B-4bit` | rerank | known pairs ranked correctly |
| `jinaai/jina-reranker-v3-mlx` | rerank | known pairs ranked correctly |

### Earlier reports (not re-measured for 0.8)

| Model | Params | RAM | Status on 24GB Mac |
|---|---|---|---|
| `mlx-community/gemma-4-e2b-it-4bit` | 2B | 2.7 GB | ✅ ~110 TPS |
| `mlx-community/gemma-4-e4b-it-4bit` | 4B | 4.3 GB | ✅ ~85 TPS |
| `mlx-community/Qwen3.5-4B-4bit` | 4B | 2.3 GB | ✅ ~92 TPS |
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 7B | 4.1 GB | ✅ ~60 TPS |
| `mlx-community/Qwen3.5-9B-OptiQ-4bit` | 9B | 5.8 GB | ✅ ~37 TPS |
| `AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit` | 27B | 15.2 GB | ✅ ~12 TPS (Abliterated) |
| `Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX` | 26B MoE | 14.5 GB | ✅ ~14 TPS (Dynamic Quant) |
| `Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4` | 35B MoE | 20.5 GB | ✅ ~8 TPS (NVFP4) |
| `Ex0bit/Elbaz-Olmo-3-7B-Instruct-abliterated` | 7B | 4.5 GB | ✅ ~55 TPS |
| `ornith-ai/Ornith-1.5-9B-MLX-4bit` | 9B | 4.7 GB | ✅ ~48 TPS (reasoning — see note) |
| `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` | 35B MoE | 21 GB | ✅ untested above 24 GB |
| `LiquidAI/LFM2.5-8B-A1B-MLX-4bit` | 8B MoE | 4.5 GB | ✅ ~76 TPS (always reasons) |
| `LiquidAI/LFM2.5-24B-A2B-MLX-4bit` | 24B MoE | 12.6 GB | ✅ ~40 TPS (always reasons) |
| `ai-babai/gigachat-audio-mlx-q8-bf16` | 10B MoE audio-to-text (`deepseek_v3` GigaChat3.1 decoder + 24-layer GigaAM conformer from `audio_model.safetensors`, 4× stacking projector) | 13.75 GB | FLEURS corpus WER 5.07 % ru (49 clips, card 4.4 %) and 6.51 % en (50 clips, card 6.5 %), 83.8 tok/s decode, 13.77 GB peak (Release M4 Pro 24 GB); `input_audio` clips become `<\|file\|>` parts with HH:MM:SS stamps every 60 s and a duration stamp; loads resident, no expert streaming ([#897](https://github.com/goodmai/basalt/issues/897)) |
| `yandex/AliceAI-Foundation-80B-A3B-Base` | 80B MoE (`alice_ai`: 36 KDA + 12 full-attention layers, Block AttnRes, 512 experts top-8 + 1 shared, MTP sidecar) | ~40 GB Q4 (streamed experts on 24 GB) | Not yet measured on real weights; tiny-fixture parity, bare stacked-expert conversion, expert streaming, rewindable KDA cache and MTP drafter verified ([#982](https://github.com/goodmai/basalt/issues/982)) |
| `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (Base BF16) | 27B | ~54 GB | ❌ Needs 64GB+ (Use 4-bit MLX version on 24GB) |
| `mlx-community/gemma-4-26b-a4b-it-4bit` | 26B MoE | 14.5 GB | ❌ Gibberish output |
| `mlx-community/Qwen3.6-27B-4bit` | 27B | 14.5 GB | ❌ Gibberish output |
| `mlx-community/gemma-4-31b-it-4bit` | 31B | 17 GB | ❌ OOM (Needs 32GB+) |

> **Note on 24GB RAM Macs:** 
> - Unquantized 27B/35B models (~54 GB weights) exceed physical memory. Use MLX 4-bit / Dynamic Quant (DQ) quantized weights (e.g. `AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit`, `Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX`) which comfortably fit in ~15 GB RAM.
> - Models > 10GB constrain KV-cache size under heavy multi-turn contexts. The KV cache takes `2 · layers · kv_heads · head_dim · 2 B` per token (fp16), read from the model's `config.json`; hybrid models count only their full-attention layers plus a fixed recurrent state, sliding-window layers stop at the window, `--kv-bits 4|8` stores `bits + 0.5` bits per element (`--kv-bits` does not apply to sliding-window layers). Qwen3-4B: 144 KiB per token, 4.5 GiB at 32k tokens; Ornith-1.5-9B (8 of 32 layers full attention): 32 KiB per token, 1.05 GiB at 32k. `serve --dry-run`, `models check`, `fit` (its quantization grid and decode-speed estimate — the RAM column and fit level still count weights only) and the memory-derived token budget use this figure (cap = min(requested max_tokens, --max-tokens, KV room − prompt tokens), where the KV room is Metal's recommended working set minus the loaded weights and the prompt-cache budget, and the prompt is counted with the model's tokenizer; a prompt that does not fit at all is refused with 413 before generation); without a downloaded config they fall back to a parameter-count estimate that is close for dense 7B–32B models but several times off for small, hybrid and MoE ones. Estimates, not measurements: the recurrent state of Mamba layers (Jamba, NemotronH) is not counted, only their attention layers; MLA models (DeepSeek V2/V3) are counted as the decompressed per-head K and V that MLX caches, not the compressed latent.

## Building the Mamba-3 pack

`state-spaces/mamba3-mimo-187m` ships `pytorch_model.bin` and a config without `model_type`, so basalt cannot load it directly. Build a safetensors pack once; any machine with Python works, and a free Colab CPU runtime takes about a minute.

```python
import json, pathlib
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

src = "state-spaces/mamba3-mimo-187m"
out = pathlib.Path("mamba3-mimo-187m")
out.mkdir(exist_ok=True)

config = json.load(open(hf_hub_download(src, "config.json")))
config["model_type"] = "mamba3"
json.dump(config, open(out / "config.json", "w"), indent=2)

state = torch.load(hf_hub_download(src, "pytorch_model.bin"), map_location="cpu", weights_only=True)
save_file({k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors"))

for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
    (out / name).write_bytes(pathlib.Path(hf_hub_download("meta-llama/Llama-3.1-8B", name)).read_bytes())
```

- `weights_only=True` keeps `torch.load` from running code stored in the pickle. Tensor names stay as they are (183 tensors).
- The checkpoint uses the Llama 3.1 tokenizer. `meta-llama/Llama-3.1-8B` is a gated repository: accept its licence on Hugging Face and log in (`hf auth login`) before running the script. The tokenizer files stay under the Llama 3.1 Community License, so do not publish the pack without checking that licence.
- Run it from the folder, or upload the folder to a private repository of your own and name that:

```bash
basalt serve --rest --model ./mamba3-mimo-187m
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":32,"temperature":0}'
```

The model is a base language model without a chat template, so the server passes the message text as a plain prompt and the reply is a continuation (" Paris. It is the capital of France…"). To check a pack, run `BASALT_E2E_MAMBA3_PATH=<folder> swift test -c release --filter Mamba3RealWeightTests`: every tensor must load and stepped decode must equal the chunked pass.

## Downloading Models (mlx-community, huihui-ai, Ex0bit)

Basalt can browse, inspect, and download models from any creator or organization on Hugging Face:

```bash
# List models by author
basalt models list --author Ex0bit
basalt models list --author huihui-ai
basalt models list --author mlx-community

# Search with filters
basalt models list --author Ex0bit --search PRISM
basalt models list --search Huihui-Qwen3.8

# Download specific models
basalt models download AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit
basalt models download Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX
basalt models download Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4

# Interactive picker with custom author
basalt models download --author Ex0bit
```


## Hugging Face Container Repos (`cr.hf.co`) & OCI ModelPack (#1122)

Basalt supports OCI Distribution v2 + Xet fast-path transfers on `cr.hf.co` (`--xet auto|off`, `--preserve-digests`) alongside CNCF OCI ModelPack bundles for MLX checkpoints and adapters:

```bash
# Authenticate local container runtime (apple/container -> docker -> podman) via stdin
echo "$HF_TOKEN" | basalt containers login --token-stdin

# Browse, inspect, pull, and push cr.hf.co artifacts
basalt containers ls <org>
basalt containers inspect cr.hf.co/<org>/<repo>:latest
basalt containers pull cr.hf.co/<org>/<repo>:latest --require-verified

# Package and publish an MLX checkpoint as an uncompressed diff_id ModelPack bundle (or --preserve-digests for gzip)
basalt models publish ~/.cache/huggingface/hub/models--... --container cr.hf.co/<org>/<repo>:latest
basalt models download cr.hf.co/<org>/<repo>:latest --require-verified
basalt serve cr.hf.co/<org>/<repo>:latest
```

Pulled ModelPack checkpoints are SHA-256 verified against `.verified` receipts inside `~/.cache/huggingface/basalt-containers/` with strict tar-slip and symlink-escape checks. Uncompressed `diff_id`-aligned tar layers preserve Xet chunk-level deduplication unless `--preserve-digests` is explicitly requested for Cosign/SBOM signature preservation.
