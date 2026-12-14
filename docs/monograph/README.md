# Research monographs by Aleksei Boklag (Алексей Боклаг)

This directory contains chronological technical monographs accompanying `basalt`, pairing historical taxonomy and mathematical foundations with a live implementation matrix (`Appendix C` / `Приложение В`) mapped to `Sources/` and GitHub problem-book tracking issues.

## Complete 9-language monograph matrix (`en, ru, zh, es, fr, ar, ja, id, sw`)

All three monographs have full 9-language parity checked in across the 6 UN languages (`ru`, `en`, `zh`, `es`, `fr`, `ar`) plus Japanese (`ja`), Indonesian (`id`), and Swahili (`sw`), published to Hugging Face and `basalt-site` via `python3 scripts/publish_monographs_hf.py`. Where translations differ, the Russian text (`*.ru.md`) is authoritative. Formulas are images in [images/](images/), shared across all languages.

| Code | Language | Monograph 1 (`evo`) | Monograph 2 (`finetune`) | Monograph 3 (`additive`) | Status |
|---|---|---|---|---|---|
| `ru` | Русский (original) | [evo.ru.md](evo.ru.md) | [finetune.ru.md](finetune.ru.md) | [additive.ru.md](additive.ru.md) | Authoritative source |
| `en` | English | [evo.en.md](evo.en.md) | [finetune.en.md](finetune.en.md) | [additive.en.md](additive.en.md) | Checked in |
| `zh` | 中文 | [evo.zh.md](evo.zh.md) | [finetune.zh.md](finetune.zh.md) | [additive.zh.md](additive.zh.md) | Checked in |
| `es` | Español | [evo.es.md](evo.es.md) | [finetune.es.md](finetune.es.md) | [additive.es.md](additive.es.md) | Checked in |
| `fr` | Français | [evo.fr.md](evo.fr.md) | [finetune.fr.md](finetune.fr.md) | [additive.fr.md](additive.fr.md) | Checked in |
| `ar` | العربية | [evo.ar.md](evo.ar.md) | [finetune.ar.md](finetune.ar.md) | [additive.ar.md](additive.ar.md) | Checked in |
| `ja` | 日本語 | [evo.ja.md](evo.ja.md) | [finetune.ja.md](finetune.ja.md) | [additive.ja.md](additive.ja.md) | Checked in |
| `id` | Bahasa Indonesia | [evo.id.md](evo.id.md) | [finetune.id.md](finetune.id.md) | [additive.id.md](additive.id.md) | Checked in |
| `sw` | Kiswahili | [evo.sw.md](evo.sw.md) | [finetune.sw.md](finetune.sw.md) | [additive.sw.md](additive.sw.md) | Checked in |

## 1. Evolution of neural network architectures, mathematical mechanisms and training algorithms (1958–2027)

One chapter per year from the Mark I perceptron (1958) to the sparse hybrid, full-duplex speech, adaptive runtime (`BSL-101..402`), and recurrent-depth diffusion models of 2026–2027, with a glossary of tensor notation, summary tables of architectures and benchmarks (Appendix A), twelve reference PyTorch listings (Appendix B), a table of what `basalt` already runs (Appendix C, tracked in issue [#816](https://github.com/goodmai/basalt/issues/816)) and a bibliography of 445 numbered sources.

- **Website (`basalt-site`):** [bas-alt.vercel.app/monograph/](https://bas-alt.vercel.app/monograph/)
- **Hugging Face Dataset:** [`goodmai/neural-network-evolution-1958-2027`](https://huggingface.co/datasets/goodmai/neural-network-evolution-1958-2027)

## 2. Chronological evolution of neural network fine-tuning methods (2018–2027)

Taxonomy, mathematical mechanisms, empirical benchmarks (Tables A1–A5), six verified reference Python listings across PyTorch, PEFT, TRL, DSPy, and Apple MLX (Appendix B), a `basalt` implementation matrix (Appendix C, tracked in problem-book issue [#1075](https://github.com/goodmai/basalt/issues/1075)), and 141 numbered sources covering ULMFiT through LoRA, QLoRA, DoRA, AdaLoRA, PiSSA, GaLore, DPO, GRPO, DAPO, ORPO, SimPO, NVFP4/MXFP4, QAD, WaveFT, PatchKV, BetterTogether (DSPy + GEPA + RLVR), Apple Silicon Quantization Pareto (`#1214`), and `.bslt` RFC-001 provenance (`#1225`).

- **Website (`basalt-site`):** [bas-alt.vercel.app/monograph/finetune/](https://bas-alt.vercel.app/monograph/finetune/)
- **Hugging Face Dataset:** [`goodmai/neural-network-finetuning-2018-2027`](https://huggingface.co/datasets/goodmai/neural-network-finetuning-2018-2027)

## 3. Interpretability of machine learning via feature interactions and additive models (2006–2027)

Analytical monograph covering post-hoc XAI and glass-box IML from `RuleFit` and SHAP to `Faith-SHAP`, `k-SII`, `PolySHAP`, `OddSHAP`, `ProxySHAP`, `TN-SHAP`, EBM/NAM/`ORSF`/`ANOVA-TPNN`/`GAMformer`/`CALM`, generalized fANOVA (`Amari-ANOVA`, `DIP`), `PatternGAM` and Rashomon sets, computational complexity theorems ($\Sigma_2^P$-hardness), causal `do-Shapley`, domain extensions (`FIxLIP`, `TextGenSHAP`, `OrdShap`, `GraphSHAP-IQ`), and generative/alignment interpretability (`PC`/`CPC`, `CB-LLM`/`CB-AE`, `SARM`, `SHAP-RM`, and `Auto-Rubric` / Rubrics-as-Rewards), with a `basalt` implementation matrix (Appendix C, tracked in problem-book issue [#1175](https://github.com/goodmai/basalt/issues/1175)) and 74 numbered sources.

- **Website (`basalt-site`):** [bas-alt.vercel.app/monograph/additive/](https://bas-alt.vercel.app/monograph/additive/)
- **Hugging Face Dataset:** [`goodmai/additive-models-feature-interactions-2006-2027`](https://huggingface.co/datasets/goodmai/additive-models-feature-interactions-2006-2027)

## Terminology Pairing: `Model X-Ray (Glass-Box)` / `xray (glassbox)`

Across `basalt` documentation, CLI (`basalt xray`), MCP (`xray` / `glassbox` tool group), and REST (`/v1/xray/*`, `/v1/explain/*`), **Model X-Ray (Glass-Box)** and **`xray` (`glassbox`)** are paired as unified terminology bridging live mechanistic inspection (activation probes, DLA causal sweeps, Belnap `SIXTEEN_3` gating) and intrinsically interpretable additive / feature-interaction modeling (Monograph 3).

## Wave 12–21 & `v0.18.0` Appendix C Additions

- **Waves 12–14 (`#1177`–`#1202`, `#1213`, `#1217`, `#1233`):** `Model X-Ray (Glass-Box)` / `xray (glassbox)` suite (`Auto-Rubric`, `SARM`, `SHAP-RM`, `PolySHAP`/`OddSHAP`/`ProxySHAP`, Additive EBM KL & Causal PC, `TextGenSHAP`/CoT faithfulness, `FIxLIP`, `CB-LLM`/`CB-AE` concept control, interaction screening & `shapiq`, `Fast/Insta/TN-SHAP` & `Metagame`, `Amari-ANOVA`/`DIP`/`PatternGAM`/Rashomon, `CSR`/`MSR`/`do-Shapley`, `GNAN`/`GraphSHAP-IQ`, vision `CBM`/`SOP`, `OrdShap`/`SurvFD`/`SurvSHAP-IQ`), `Qwen4-35B-A3B` (`#1205`, `#1232`), and `BSL-101` `TensorTopologyScanner` / `ArchitectureIntrospector` (`BSL-401` exotic IR diagnostic).
- **Waves 15 & 21 (`#1203`, `#1204`, `#1218`, `#1234`, `#1243`, `#1245`):** `BSL-102` runtime planning, `BasaltAdditive` (`basalt additive`, `/v1/additive/*`, MCP) for spline/COSSO/SpAM/HDAM/EBM/GA2M/OAK/GP/SKIM-FA/LSS, plus `BasaltAdditiveMLX` (`basalt additive neural`, `POST /v1/additive/neural`, MCP `additive_neural`: `NAM`, `GAMI-Net`, `NODE-GA2M`, `NBM`, `HONAM`, `SIAN`, `OptFeature`, `SALSA`, `NIT`, `ORSF`, `ANOVA-TPNN`, `RAM`, `CALM`, `Conditional GAM Trees`, `FlagGAM`, `GAMformer`), reaching full **28 / 28** Monograph 3 support in [#1175](https://github.com/goodmai/basalt/issues/1175) (alongside **32 / 33** in [#1075](https://github.com/goodmai/basalt/issues/1075) and **83 / 120** in [#816](https://github.com/goodmai/basalt/issues/816)).
- **Waves 16–20 (`#1235`, `#1239`, `#1240`, `#1241`, `#1244`):** `BSL-103..402` (`UMACapacityPlanner`, `MemoryGovernor`, `DynamicGraphAssembler`, `AdaptiveKVScheduler`, `basalt explain`, `basalt lock`, `.bslt` [RFC-001](../rfc/RFC-001.md), `basalt-export`, `basalt conformance run`), Quantization Pareto & Zero-Swap Watchdog (`#1214`), `Qwen4` (`#1205`, `#1242`, `#1244`), `Gemma 4`, `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `DeepSeek-V1` (`#896`), `DeepSeek-V4/V4.1` (`#974`), `GigaChat3.5-Omni` (`#895`), `Granite Docling V2`, `DeepSeek-VL2`, `Unlimited-SVG`, `Lumine 2`, `MedGemma 2`, `CellGemma`, TS Solver v3 (`#1063`–`#1067`), NNUE FullThreats (`#1115`), Ring Attention P3 (`#1000`), and **219** registered `model_type`s (`#670`).
- **`v0.18.0` real-weight closures (`#1254`, `#1258`, `#1259`, `#1260`, `#1271`–`#1289`):** `Ideogram-4.6-dev` (Qwen3-VL + Flux2 VAE parity), `LTX-2.5` (48L AV-DiT + 3D VAE), `Mirage` (`.cact` tokenizer, vision `level_memory`/letterbox/dense pre-norm, `HadamardMLP`), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, `Theta-3B`, `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` `ForwardProbe` (`#1284`, `#1287`), `PHOTON` (Qwen3 QK-Norm upcycling, `L=1` `recGen`, sparse cache round-trip, `#1273`, `#1280`), `MACaQ` fused Metal flip kernel & 3D MoE / W4A4–W4A8 fixes (`#1281`, `#1282`), and **TS Solver v3 95%** (95.00% 7-bucket mastery `ckpt-95`, `#1278`).

## Translation & Release Tooling (`#1215`)

- **Monograph section-chunked translation & Appendix C sync check:**
  - `swift scripts/translate_docs.swift --monographs --dry-run` (defaults to `--locales ja,id,sw`)
  - `swift scripts/translate_docs.swift --check-monographs` (validates Appendix C Wave 12–17 sync and 9-language matrix without an LLM server)
- **Hugging Face dataset cards & `basalt-site` i18n manifest:**
  - `python3 scripts/publish_monographs_hf.py --dry-run --out-dir <dir>`

**What basalt supports.** Appendix C (`Приложение В` / `Приложение C`) of each monograph maps its mechanisms to `basalt`: supported, partial, not yet, or out of scope, with the file, flag, or issue for each. Problem-book checklists live in [#816](https://github.com/goodmai/basalt/issues/816) (Monograph 1), [#1075](https://github.com/goodmai/basalt/issues/1075) (Monograph 2), and [#1175](https://github.com/goodmai/basalt/issues/1175) (Monograph 3).

**License.** Text: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code listings in Appendix B: MIT, like the rest of the repository.
