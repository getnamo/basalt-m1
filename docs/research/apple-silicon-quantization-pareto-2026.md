# Empirical Apple Silicon Quantization Pareto Study (2026) — Issue #1214

This document defines the reproducible empirical evaluation protocol, Unified Memory Architecture (UMA) measurement matrix, Zero-Swap Watchdog invariants, `/blog/` chart JSON schema for `goodmai/basalt-site`, and Hugging Face dataset card template for `goodmai/apple-silicon-quantization-pareto-2026`.

Core domain types and deterministic frontier/export logic live in [QuantizationParetoCore.swift](file:///Users/alexeiboklag/projects/mlx/Sources/BasaltCore/Quantization/QuantizationParetoCore.swift), and the real-model evaluation harness lives in [quant_pareto_runner.swift](file:///Users/alexeiboklag/projects/mlx/scripts/quant_pareto_runner.swift).

---

## 1. Measurement Matrix (2–8 Bit + BF16 Baseline)

### 1.1 Quantization Methods (`QuantizationParetoMethod`)

| Method Key (`rawValue`) | Display Name | Family | Representative Basalt `QuantizationTarget` | Typical Effective BPW |
|---|---|---|---|---:|
| `bf16` | BF16 | `baseline` | `dense:bf16` | `16.00` |
| `affine_rtn` | Affine RTN | `rtn` | `affine:2:64`, `affine:3:64`, `affine:4:64`, `affine:6:64`, `affine:8:64` | `2.50 – 8.50` |
| `mxfp4` | MXFP4 | `microscaling` | `mxfp4` | `4.25` |
| `nvfp4` | NVFP4 | `microscaling` | `nvfp4` | `4.50` |
| `nf4` | NF4 | `nonuniform_lut` | `nf4:64` | `4.25` |
| `sinq` | SINQ | `calibrated_rotation` | Sinkhorn dual-scale calibrated linear | `2.50 – 4.50` |
| `macaq_hadamard` | MACaQ-Hadamard | `calibrated_rotation` | `macaq:affine:2:64` .. `macaq:affine:4:64` | `2.52 – 4.52` |
| `macaq_procrustes` | MACaQ-Procrustes | `calibrated_rotation` | Orthogonal Procrustes basis alignment | `2.52 – 4.52` |
| `flatquant` | FlatQuant | `calibrated_rotation` | `flatquant:3:64`, `flatquant:4:64` | `3.52 – 4.52` |
| `macaq_lv` | MACaQ-LV | `nonuniform_lut` | `macaq-lv:4:64` | `4.52` |
| `macaq_vq` | MACaQ-VQ | `vector_codebook` | `macaq-vq:65536:64` | `4.33` |
| `pv_tuning` | PV-Tuning | `subspace_finetuned` | Continuous + discrete subspace refinement | `2.25 – 4.52` |
| `hybrid_moe` | Hybrid-MoE | `moe_budgeted` | `macaq:moe:2.8`, `mixed:3:4:64` | `2.60 – 3.75` |

### 1.2 Model Archetypes (`ParetoModelArchetype`)

| Archetype Key | Display Name | Architectural Characteristics |
|---|---|---|
| `dense` | Dense | Standard dense GQA/MHA transformer blocks |
| `hybrid_recurrent` | Hybrid-Recurrent | Mixed GatedDeltaNet / Mamba / linear-recurrent + full attention layers |
| `sparse_moe_ple` | Sparse-MoE+PLE | Routed sparse experts with per-layer embeddings / shared experts |
| `vision_multimodal` | Vision-Multimodal | Vision encoder + projector + language backbone |

---

## 2. Sample Schema & Pareto Frontier Definition

Every recorded run emits one canonical `QuantizationParetoSample` JSON object with snake_case keys:

- **Identity**: `model_id`, `archetype`, `method`, `timestamp_iso8601`
- **Memory & VM**: `effective_bpw`, `resident_ram_gib`, `ssd_streamed_gb`, `peak_rss_gib`, `vm_compressions`, `vm_swapouts`
- **Quality**: `weight_sqnr_db`, `wikitext_ppl`, `bpb`, `logit_kl_divergence`, `top1_agreement`, `passkey_retention`
- **Throughput & Bandwidth**: `decode_tok_per_sec`, `prefill_tok_per_sec`, `ttft_ms`, `mbu_percent`

### Multi-Objective Dominance

Per archetype, a sample $A$ dominates sample $B$ over `(effective_bpw min, wikitext_ppl min, logit_kl_divergence min, decode_tok_per_sec max)` when:

1. Both $A$ and $B$ pass the Zero-Swap Watchdog and finite metric checks.
2. $A.\text{effective\_bpw} \le B.\text{effective\_bpw}$, $A.\text{wikitext\_ppl} \le B.\text{wikitext\_ppl}$, $A.\text{logit\_kl\_divergence} \le B.\text{logit\_kl\_divergence}$, and $A.\text{decode\_tok\_per\_sec} \ge B.\text{decode\_tok\_per\_sec}$.
3. At least one inequality above is strict.

`QuantizationParetoAnalyzer.paretoFrontier(samples:archetype:objective:)` also supports single-quality-axis projections (`.wikiTextPPL` or `.logitKLDivergence`) and sorts frontier points deterministically by `(archetype, effective_bpw, wikitext_ppl, logit_kl_divergence, -decode_tok_per_sec, model_id, method, timestamp_iso8601)`.

---

## 3. Zero-Swap Watchdog & Fail-Closed Rules (`DJ-5` / `DJ-10`)

1. **Zero-Swap Invariant**: Before and after each model evaluation, capture macOS `/usr/bin/vm_stat` (`Compressions`, `Swapouts`) and/or `MachVMSampler` host counters. Any sample with `vm_compressions > 0 || vm_swapouts > 0` is **strictly disqualified** (`passesZeroSwap == false`) from the Pareto frontier because UMA paging/compression invalidates memory bandwidth and latency measurements.
2. **No Dominator Contamination**: Disqualified samples cannot enter the frontier and cannot dominate healthy zero-swap samples.
3. **Fail-Closed Metric Validation**: `QuantizationParetoAnalyzer` rejects `NaN`, `Inf`, empty identifiers/timestamps, negative counts, non-positive `effective_bpw` / `wikitext_ppl` / `decode_tok_per_sec`, `top1_agreement` or `passkey_retention` outside `[0, 1]`, and `mbu_percent` outside `[0, 100]`.

---

## 4. Reproducible Execution Protocol

1. **Build Release Binaries**:
   ```bash
   swift build -c release -Xswiftc -warnings-as-errors
   ```
2. **Dry-Run Pre-Flight (CI idle guard + `models inspect` + baseline `vm_stat`)**:
   ```bash
   swift scripts/quant_pareto_runner.swift \
     --model mlx-community/gemma-4-26B-A4B-it-qat-4bit \
     --archetype sparse_moe_ple \
     --method affine_rtn \
     --bpw 4.25 \
     --dry-run
   ```
3. **Single-Model or Manifest Sweep Under `/private/tmp/basalt-gpu.lock`**:
   ```bash
   swift scripts/quant_pareto_runner.swift \
     --manifest path/to/pareto-manifest.json \
     --wikitext /tmp/basalt-wikitext2-test.txt \
     --max-chunks 24 \
     --iterations 5 \
     --tokens 100
   ```
   The harness verifies CI `Unit Tests` is idle, acquires `/private/tmp/basalt-gpu.lock/owner`, verifies `Basalt models inspect <model> --json` reports `intact: true`, scores WikiText-2 via `Basalt serve --rest` (`POST /v1/score`, `GET /api/v1/stats`), measures decode/TTFT/peak memory via `.build/release/PerformanceBenchmark`, captures `vm_stat` deltas, and writes `samples.jsonl`, `pareto-frontier.jsonl`, `pareto-table.csv`, and `pareto-report.md`.

---

## 5. `goodmai/basalt-site` `/blog/` Chart JSON Schema

Generated directly by `QuantizationParetoAnalyzer.renderSiteChartJSON(samples:hardwareLabel:objective:)`:

```json
{
  "schema_version": 1,
  "study_id": "apple-silicon-quantization-pareto-2026",
  "hardware": "Apple M4 Max (128 GiB UMA)",
  "zero_swap_required": true,
  "archetypes": [
    {
      "archetype": "dense",
      "display_name": "Dense",
      "total_samples": 12,
      "admissible_samples": 11,
      "frontier": [
        {
          "model_id": "mlx-community/Qwen3-8B-mxfp4",
          "archetype": "dense",
          "method": "mxfp4",
          "effective_bpw": 4.25,
          "resident_ram_gib": 4.62,
          "ssd_streamed_gb": 0.0,
          "peak_rss_gib": 5.1,
          "vm_compressions": 0,
          "vm_swapouts": 0,
          "weight_sqnr_db": 26.4,
          "wikitext_ppl": 7.82,
          "bpb": 2.967,
          "logit_kl_divergence": 0.031,
          "top1_agreement": 0.945,
          "passkey_retention": 0.98,
          "decode_tok_per_sec": 74.2,
          "prefill_tok_per_sec": 810.0,
          "ttft_ms": 42.5,
          "mbu_percent": 78.4,
          "timestamp_iso8601": "2026-12-09T03:00:00Z"
        }
      ],
      "samples": []
    }
  ]
}
```

---

## 6. Hugging Face Dataset Card Template (`goodmai/apple-silicon-quantization-pareto-2026`)

Generated deterministically by `QuantizationParetoAnalyzer.renderHFDatasetCard(samples:repoID:hardwareLabel:)`:

```markdown
---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - quantization
  - apple-silicon
  - mlx
  - pareto-frontier
  - basalt
pretty_name: Apple Silicon Quantization Pareto Study (2026)
---

# `goodmai/apple-silicon-quantization-pareto-2026`

Empirical quantization Pareto frontier on Apple Silicon unified memory under Basalt's Zero-Swap Watchdog (`vm_compressions == 0 && vm_swapouts == 0`).

- Recorded valid rows: <N>
- Zero-Swap admissible rows: <M>
```
