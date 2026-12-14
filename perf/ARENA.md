# Qwen4 expert cache allocation and long decode on the 16 GiB M1

This report covers the original four-layer plan. See the [long-context attention study](LONG.md) for the latest launcher settings and measurements.

**The new launcher reached 14.39 tok/s overall and about 14.04 tok/s near 8K.** The previous [three-layer profile](WINDOW.md) reached 12.85 and 11.68 on the same request. The new settings improved the last window by 20.2%. They still missed the 15 tok/s sustained goal.

## One continuous generation

Every trial started an isolated release server on AC with the original 3-bit MACaQ checkpoint, disk PLE, expert streaming, seed 42, temperature zero and thinking off. The same 94-token prompt generated 8,192 tokens about birds, reaching 8,286 total. These are single long runs per configuration. Small differences can reflect normal variability. The mean uses the server's full decode rate. The last window covers roughly 1,024 tokens.

| Full layers and settings | Expert rows | Host reads per eligible token | Mean tok/s | Last tok/s | Expert MB/token | Peak GPU allocation, GB |
|---|---:|---:|---:|---:|---:|---:|
| Previous three | 5,097 | 37 | 12.85 | 11.68 | 15.40 | 10.626 |
| Three with fused mask | 5,097 | 37 | 14.19 | 13.89 | 15.40 | 10.626 |
| **Four with fused mask, auto** | **5,097** | **36** | **14.39** | **14.04** | **13.89** | **10.626** |
| Four with fused mask, smaller allocation | 4,680 | 36 | 13.77 | 13.20 | 18.96 | 10.052 |
| Six with fused mask | 4,930 | 34 | 14.15 | 13.77 | 17.89 | 10.397 |

Requested bytes include prompt reads and exclude startup. The OS may serve them from memory. Logical cache counters retain the original layout so the byte count is the useful comparison. The measured peak difference between the two 5,097-row launchers was 64,004 bytes. All runs in the table had normal sampled memory pressure, nominal thermals and zero new system swap-outs. The large four-layer run reported at least 1.9 GB available at all 256-chunk samples. Neither the allocation cap nor periodic samples guarantee that the OS will never swap.

| Approximate context at window end | 1,123 | 2,147 | 3,171 | 4,195 | 5,219 | 6,243 | 7,267 | 8,286 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous, tok/s | 14.60 | 14.27 | 13.21 | 12.96 | 12.61 | 12.23 | 11.85 | 11.68 |
| Three with mask | 14.74 | 14.57 | 14.22 | 14.28 | 14.18 | 13.99 | 13.78 | 13.89 |
| Four with mask | 15.06 | 14.78 | 14.46 | 14.48 | 14.33 | 14.14 | 13.95 | 14.04 |

The stream carried 8,189 nonempty content chunks. Window boundaries use timestamps every 1,024 chunks and token counts inferred from layer 0's cumulative routing count divided by eight. The stats endpoint can run a few tokens ahead of the client. The server rate excludes prompt processing. First content took 4.10 s on the old profile and 4.22 s on the new one.

## Why four layers

A row holds the three projections for one expert, 1,376,256 bytes. The previous plan added 417 rows for layers 0, 14 and 18 above a uniform 117 × 40. The new plan fits all 256 experts for layers 0, 2, 14 and 18 within those same 5,097 rows, or 7,014,776,832 bytes. Other layers get 87–143 rows, based on per-layer misses in earlier calibration traces. Their physical slot map is shared across projections. Each projection retains its original logical slot order and prefill overflow boundaries. This keeps the numerical path stable. When experts are fully resident, their actual GPU-selected IDs go into the next streamed layer's readback.

Four layers cut expert bytes by 9.8% versus three and added about 0.20 tok/s with the same mask. Six layers removed two more reads but requested 29% more expert bytes than four at the higher budget. An earlier equal-budget sweep at 4,680 rows also found no clear speed benefit from eight versus four. Trimming the streamed layers further costs more misses. During initial testing, retaining the old buffer set during reallocation caused a 14.87 GB peak. The final code shrinks layers first, replaces one layer at a time and reuses prewarmed data for prefill.

The main context-dependent cost was constructing the sparse attention mask. The new Metal kernel keeps the same scores and MLX sort, marks the selected 512 groups in threadgroup memory and expands the four-token groups plus any partial tail in one dispatch. It applies only to matching single-query GPU inference up to 16,384 positions. Other shapes keep the original path. In a standalone 8,192-position test ten mask operations took 11.90 ms originally and 0.40 ms fused. The end-to-end three-layer comparison saved 7.37 ms/token on average and 13.57 ms near 8K. The microbenchmark and end-to-end timings measure different workloads.

## Memory controls

The launcher defaults to `BASALT_QWEN4_FULL_LAYERS=auto` and `BASALT_QWEN4_DECODE_MASK=1`. To override either, set the environment before starting the stopped server.

- `auto` promotes to 5,097 rows if both observed available memory and Metal's working set cover the projected footprint, 573,898,752 extra bytes, 352,321,536 overflow bytes and 256 MiB margin. This checkpoint required 10,791,832,280 bytes at startup. The larger run saw 11.02 GB and the smaller one saw 10.67 GB.
- `balanced` caps the allocation at 4,680 rows or 6,440,878,080 bytes. Both this and the smaller auto plan reduce streamed layers proportionately when the available estimate is below the base rows plus 1 GiB. The floor is eight rows per streamed layer. Startup sizing is static. An early trial before this scaling, starting with only 4 GB available, saw **586 MB of system swap-outs** in the first 256 chunks. The final 8K runs did not reproduce that low-memory starting condition.
- `six` selects layers 0, 1, 2, 14, 18 and 26 with 4,930 rows if the larger plan would fit. Otherwise it takes the smaller four-layer path.
- `off` keeps all layers streamed. Manual lists of one to five indices keep the [previous allocation rules](WINDOW.md). To restore the old launcher settings use `BASALT_QWEN4_FULL_LAYERS=0,14,18 BASALT_QWEN4_DECODE_MASK=0 ./start.sh`.
- Adaptive allocation requires the supported 40-layer layout, the other M1 decode settings and the standard automatic arena plan. Incompatible layouts, explicit capacity overrides, low-memory planner guards, wired or packed arenas and the victim cache disable it. The standalone engine leaves these optimizations opt-in.

## Distance to the bandwidth limit

The [weight census and hardware probes](MEASUREMENTS.md) put a single ideal 1.918327 GB weight pass at 28.21 ms/token at 68 GB/s, or 35.45 tok/s. The measured 57.83 GB/s copy rate gives 33.17 ms/token. Ideal useful arithmetic is 6.6454 GFLOP per token, about 1.28 ms at 5.2 TFLOP/s. These bounds omit extra traffic, quantized decoding, reductions, command scheduling, attention state and disk waits.

Using logical weights times decode rate, the average rose from 24.65 to 27.60 GB/s, or 36.2% to 40.6% of nominal peak. Physical DRAM traffic was not measured. Time fell from 77.84 to 69.50 ms/token, closing 16.8% of the prior latency gap to peak. The last window fell from 85.58 to 71.21 ms/token, closing 25.1% of its gap. The 15 tok/s goal allows 66.67 ms/token. That requires another 2.83 ms on average and 4.54 ms near 8K. The last window requests fewer expert bytes than the first while running slower. Remaining work includes context-dependent attention, 36 host routing reads, quantized projections and waits for missing experts. The timings do not isolate those costs individually.

## Cross-checks

The release A–B–B–A comparison used fresh servers, 12-token warmups and four 100-token responses per server including Python and temperature-0.7 prose. The two runs of each version together went from 14.121 to 14.307 tok/s, a 1.32% gain. Requested bytes fell from 30.27 to 29.38 MB/token. Peak allocations were 10.342 GB for both. Median first content rose from 1.15 to 1.22 seconds. Three additional prompts of 98–383 input tokens reached 13.92 tok/s over 64 tokens each. Four held-out prompts including Go reached 14.41 over 144 tokens each. There were no new swap-outs in these runs.

All compared responses matched on the request, text, usage, per-layer routing summaries, logical cache counters other than bytes and recurrent state health. No nonfinite entries were reported. The 8K UTF-8 output SHA-256 was `87fdb09e7d112feb4d5a862dacb0def943b9ec2e8bfd8e7d2f05522fc49ca8ec`. The 8K comparison covers generated text. It does not establish full logit parity at that length. A separate checkpoint check hashed the entire final prefill vector after 162 prompt tokens and all 128 greedy decode vectors, each with 248,320 float32 entries. All 32,033,280 values matched byte for byte across disabled, balanced, auto and six-layer configurations. SHA-256 was `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87`. Across 5,120 layer steps the measured host reads were 5,120, 4,608, 4,608 and 4,352 respectively. The shorter checkpoint run does not exercise long-context sparse attention. Separate mask comparisons included tied scores, partial groups and lengths through 16,384.

Three warm 100-token CLI iterations averaged 16.007 → 16.109 tok/s with 8,581 MB active on each side. The printed output matched byte for byte. PerformanceBenchmark updated `~/.basalt/hardware_profile.json` with the new build last. An isolated copy of the launcher served the chat page and answered through the proxy with thinking off and on, with zero and 21 reasoning chunks respectively. Both streams closed and both test services stopped.

Strict debug and release builds, size and complexity, comments and diff checks passed. The ordinary focused suite reported 158 tests across 45 suites, with 153 passing and five gated skips. The real checkpoint comparison ran separately. The following repository-wide checks remain unresolved.

- The standard parallel suite hit an assertion in `DataValuationAndGlobalImportanceTests.swift:539` and failed in `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` with a 512-thread request against a 384-thread Metal limit. The prior `windowAll.log` also records both failures.
- The full Thread Sanitizer run reported thousands of MLX and Metal races. The main test helper was interrupted after repeated reports. The allocation-only check passed cleanly. All three focused tests passed their assertions, but the process exited with a Metal command-buffer completion callback warning in `function.h:271`. The earlier `windowSanFocused.log` records the same signature. System swap-outs rose during the later compilation and test phase, separately from the release inference measurements.

## Reproduction

Run from the engine directory with the local checkpoint and preserved previous release in `../basalt-server/temp/m1/windowBase`. Choose unused labels for new runs. The runner locks the GPU, binds loopback port 18361, saves responses, stats and VM counters, then stops the test server. Inspect the startup memory estimate and actual peak to identify the chosen plan.

```sh
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/arena.py replayOld,0,,,sustain replayMask,stock,,,sustain,replayOld replayAuto,auto,,,sustain,replayOld replaySix,six,,,sustain,replayOld
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/arena.py replayA,0,,,full replayB,auto,,,full,replayA replayC,auto,,,full,replayA replayD,0,,,full,replayA
python3 ../basalt-server/temp/m1/arena_summary.py arena8High arena8Mask arena8Four arena8Final
```

The summary uses the saved `arena8Control` as its baseline. The four runs listed after it correspond to the higher four-layer budget, mask alone, smaller four-layer budget and six layers. The earlier six-layer trial used an intermediate default. The current switch for it is `six`. Raw files are under `temp/m1` in the server workspace, including `arenaResults.log`, `arenaVerify.log`, `arenaMask.log`, `arenaParity.log`, `arenaCLI.log` and `arena_plan.py`.
