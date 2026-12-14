# Qwen4 long-context attention on the 16 GiB M1

See the [indexer and cache study](INDEX.md) for the latest launcher. This build decoded **14.80 tok/s overall** and **14.75 tok/s near 8K** in a continuous 8,192-token generation. The slowest roughly 1,024-token window was 14.56. Sustained 15 tok/s remains out of reach on this test.

## Release comparison

These are consecutive runs of the previous [four-layer cache release](ARENA.md) and the new release on AC power. Both used 5,097 expert rows, 12 operations and 16 MB per MLX command buffer, disk PLE and the original 3-bit MACaQ weights. Each started a separate loopback server. The prompt was the same 94-token bird field guide, with seed 42, temperature zero, thinking disabled, and no prompt reuse. Each run ended at context 8,286.

| Measure | Previous | Optimized |
|---|---:|---:|
| Mean decode, tok/s | 14.354 | **14.805** |
| Mean latency, ms/token | 69.67 | **67.55** |
| Last window, tok/s | 14.084 | **14.749** |
| Last window, ms/token | 71.00 | **67.80** |
| Time to first content, s | 5.14 | 4.23 |
| Wall time including first content, s | 575.76 | 557.48 |
| Expert MB/completion token including prompt | 13.887 | 13.887 |
| Peak reported GPU allocation, GB | 10.6264 | 10.6263 |
| Active GPU allocation at end, GB | 9.0648 | 9.0647 |
| New system swap-outs | 0 | 0 |
| Logical weight throughput, GB/s | 27.54 | 28.40 |
| Logical share of 68 GB/s | 40.49% | 41.76% |

| End context | 1,123 | 2,147 | 3,171 | 4,195 | 5,219 | 6,243 | 7,267 | 8,286 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous tok/s | 14.75 | 14.58 | 14.46 | 14.50 | 14.35 | 14.21 | 13.99 | 14.08 |
| New tok/s | 15.12 | 14.96 | 14.79 | 14.84 | 14.81 | 14.70 | 14.56 | 14.75 |

The server supplies the overall decode rate. Window rates use 1,024 content chunks and the change in the first layer's routed count divided by eight. There were 8,189 nonempty chunks for 8,192 tokens. The endpoint can run a few tokens ahead, so these windows are estimates. The new build's slowest 256-chunk sample was 14.32 chunks/s. An earlier optimized run reached 14.65 overall and 14.64 near 8K. Single-run differences at hundredths of a token per second are inconclusive.

The paired runs saved 2.12 ms/token overall and 3.20 ms near 8K, gains of 3.14% and 4.72% in throughput. Compared with the earlier 71.21 ms/token tail, the final 67.80 ms saved 3.41 ms of the original 4.54 ms gap. The remaining gap to 66.67 ms is 0.88 ms on average, 1.13 ms in the last window and about 2.01 ms in the slowest window. The [weight census](MEASUREMENTS.md) gives an optimistic 1.918327 GB per token, or 28.21 ms at 68 GB/s and 33.17 ms at the 57.83 GB/s copy rate. This change closed 7.48% of the paired tail latency gap to nominal peak. The logical rate omits growing KV traffic, activations and repeated reads. No hardware counter measured physical DRAM bandwidth.

The checkpoint, precision, router IDs, 36 host routing reads per eligible token and cache policy are unchanged. All saved request fields, text, usage, per-layer routing summaries, cache counters including requested bytes, and state health matched in the fresh comparison. Both responses have UTF-8 SHA-256 `87fdb09e7d112feb4d5a862dacb0def943b9ec2e8bfd8e7d2f05522fc49ca8ec`. The 8K comparison checks generated output and summary telemetry. It does not compare every logit across the entire response. Every 256-chunk sample had normal memory pressure and nominal thermal state. The smaller automatic cache remains available if the machine is busier. No startup memory checks were relaxed.

## What changed

- The Qwen4 single-token path compiles a fixed graph for the four group-64 affine 4-bit attention projections. The graph takes the current layer's weights explicitly. A Metal kernel performs RMS normalization for 16 query heads, two key heads and four indexer queries, applies partial rotary embeddings and separates the gate. It preserves BF16 rounding after normalization and the two rotary products. Preparation of indexed attention can overlap outstanding expert reads from the prior layer. The engine finishes the pending projection before submitting dependent attention work.
- The M1 sparse kernel reads the existing padded KV buffers and the exact selection mask. Each of 64 stripes packs 32 mask positions in a word and iterates the set bits in increasing order. This skips K and V loads for masked positions while preserving the reduction order of this MLX version. A second pass combines the BF16 partials and float32 normalization terms. The kernel is limited to masked BF16 single-token attention on Apple M1 for lengths 4,096–16,384. Custom MLX block counts and unsupported layouts use the existing path. Changing MLX's block assignment or math behavior requires rechecking parity before enabling this kernel.
- The resident 3-bit down projection processes eight rows per SIMD group on the first pass. Gate, up and repair projections retain four rows. In the initial sweep the 512-wide projection fell from 96.8 to 78.3 microseconds with all eight experts present. Its isolated end-to-end contribution on short requests was within run variability.

The normalization and rotary comparison took 1.83 → 0.39 ms per ten layers. It matched all outputs in 320 synthetic cases. The final padded-cache sparse comparison took 3.50 → 2.03 ms per ten calls at 8,192 positions. The first sparse implementation rounded some results differently. Explicit multiply-add order and division matching the installed MLX kernel eliminated the differences in the final stress run across 3,840 cases and 15,728,640 BF16 values. Microbenchmarks omit other graph work and overlap, so these savings cannot simply be added.

The previous release slowed by about 3.20 ms/token from the first to the last window. The new run slowed by about 1.64 ms. There is still context-dependent work in indexer scoring, mask selection and attention. Other costs include 36 router synchronizations, on-demand expert reads, recurrent attention and projection dispatch. The six-bit output projection alone read about 413 MB in 7.35 ms in isolation, near 56 GB/s. It cannot explain the entire remaining gap to the ideal weight pass.

## Other comparisons

- A–B–B–A fresh servers produced eight paired 100-token responses per build after a 12-token warmup. The combined rate was 14.057 → 14.254 tok/s. Median time to first content was 1.24 → 1.20 s. All responses matched. Requested bytes were 29.38 MB/token for both. The launcher smoke test served the page and streamed the correct answer through the proxy in both thinking modes, then stopped both services.
- A 16-operation / 16 MB buffer setting reached 16.32 tok/s on one 512-token response. At 8K with the same 5,097 expert rows it averaged 14.67 and ended at 14.52, adding 13 MB peak allocation. Two other 16-operation 8K trials with the smaller 4,680-row plan averaged 14.14 and 14.00. A 10-operation / 8 MB trial with that smaller cache averaged 13.83. The different allocations confound timing comparisons. At 5,097 rows, repeated 512-token trials with the smaller buffers reached 14.77 and 14.73 versus 15.02 for the existing setting. The launcher keeps 12 operations and 16 MB.
- Pairing up and gate rotations, fusing SiLU with the down transform, adjusting mixer threadgroups and replacing the vocabulary kernel all matched the short text. Combining them gave 14.90 and 14.94 tok/s against 14.97 and 15.01 for the simpler build at matching cache size. The six-bit kernel alone tied its adjacent control at 14.97. Those experiments were removed from engine code.

## Correctness and unresolved checks

Strict release and debug builds, Swift size and complexity checks, the comment check and diff validation passed. The focused suite reported 160 tests across 45 suites, with 155 passes and five optional skips. New tests check the attention output and KV and indexer state through the 8K boundary and a five-token rewind, as well as partial tails and strided buffers.

The separate debug checkpoint test hashed the full float32 vocabulary vector after a 162-token prefill and 128 greedy decode steps. All 32,033,280 values matched the previous digest `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87`. The first automatic-cache comparison chose different budgets on the two launches. System swap-outs rose by about **28 GB cumulatively** during that debug comparison. This counter covers all applications and is distinct from current swap occupancy. All the release inference runs above recorded zero new swap-outs.

The debug test now caps MLX's reusable allocation cache at 512 MiB and restores the previous limit afterward. A monitor stopped further long-prefill attempts with the normal arena at a pressure warning before any additional swap-outs. A separate 32-step comparison with four full layers passed with normal memory pressure. The extended 162+128 comparison then passed on both paths with `BASALT_E2E_QWEN4_SMALL_ARENA=1`, sampled normal pressure and zero additional swap-outs. This limits expert rows to 2 GiB in that test and disables fully resident layers there, increasing host routing reads to 40. It does not change release serving or the earlier full-cache output comparison.

The full repository test run failed. The crash report identified `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` requesting 512 threads against a 384-thread Metal limit. Other failures involved MCP tool counts, existing fixed paths in BasaltLockfile and ResearchVaultAndAttestationCore, and a spectral SVD assertion. Thread Sanitizer stopped on MLX allocator races in the full run. Both focused attention tests passed their assertions under the sanitizer, which reported four warnings in the MLX scheduler and Metal command-buffer callbacks. A clean sanitizer result remains outstanding.

## Settings and reproduction

The local launcher sets `BASALT_QWEN4_ATTENTION=1`, `BASALT_QWEN4_SPARSE=1` and `BASALT_QWEN4_WIDE=1`. Set all three to zero to restore the previous four-layer release settings. The sparse path also needs the attention and decode mask settings. The standalone engine keeps the changes opt-in.

Run from the engine directory with the original cached model, no competing GPU workload and unused labels. The local runner uses the saved previous release in `../basalt-server/temp/m1/longBase`. It locks the GPU, starts each release on loopback port 18361 and shuts it down afterward. Inspect the recorded startup headroom and bytes before comparing runs.

```sh
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/longrun.py exampleOld,old,sustain exampleNew,all,sustain,exampleOld
python3 ../basalt-server/temp/m1/long_report.py exampleNew exampleOld
```

The saved final comparison is in `temp/m1/longAB.log`. Run `python3 temp/m1/long_report.py` from the server directory to recheck its measurements and parity. Kernel evidence is in `longNorm.log`, `longStorage.log`, `longSlot.log` and `longQ6.log` there. The guarded checkpoint checks use `longShort.py` and `longCompact.py` with the local Xcode debug test bundle. The real checkpoint logit test exercises short-context projections. The 8K sparse kernel was validated separately with the synthetic comparisons, the 8K cache fixture and the complete release response.
