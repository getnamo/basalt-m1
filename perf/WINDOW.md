# GPU routing through fully cached layers on the 16 GiB M1

This is the historical three-layer profile. See the [8K comparison](ARENA.md) for the current launcher and memory limits.

## How to use it

With the server stopped, run `./start.sh`. The M1 profile asks for layers 0, 14 and 18. Use `BASALT_QWEN4_FULL_LAYERS=off ./start.sh` for the [previous schedule](RESIDENT.md). For more aggressive caching on a quiet machine, use `BASALT_QWEN4_FULL_LAYERS=0,2,14,18,26 ./start.sh`. The five-layer configuration produced swap activity during a long-input test. Close other memory-intensive applications or use the smaller profile if memory pressure rises.

The switch accepts one to five distinct zero-based indices from 0 through 38. Layer 39 has no following router to share a read. A value of `0` selects the first layer. Empty or invalid selections disable this feature. The engine alone has no default selection. It skips admission for incompatible layouts, explicit cache overrides, low-memory plans, packed experts, wired arenas or a configured victim cache. It also requires the other M1 decode optimizations. Available memory and Metal's working set must both cover the planner's projected footprint plus the added rows and the three-projection overflow reserve. These are startup checks. Other programs, KV growth and prefill can still cause pressure later.

## Paired release results

Each profile has its **own** A–B–B–A comparison to the preserved previous release. Every run started a fresh server with disk PLE and the same checkpoint, warmup, seed 42 and thinking disabled. Each server generated four 100-token responses. The first pair also generated a separate 384-token sample. Rates use total completion tokens divided by summed decode time from the server rates. Changes across profiles include normal run-to-run variation.

| Measure | Control for 3 | 3 full layers | Control for 5 | 5 full layers |
|---|---:|---:|---:|---:|
| Router reads per eligible token | 40 | 37 | 40 | 35 |
| Mixed decode, tok/s | 13.765 | **14.143** | 13.594 | **14.299** |
| Paired improvement | | 2.75% | | 5.19% |
| Separate 384-token decode, tok/s | 13.37 | 13.47 | 13.23 | 13.67 |
| Median interval between content chunks, ms | 71.04 | 69.48 | 71.71 | 69.70 |
| p95 interval, ms | 91.49 | 87.95 | 92.10 | 86.20 |
| Median time to first content, s | 1.18 | 1.17 | 1.21 | 1.14 |
| Elapsed for the eight timed requests, s | 65.52 | 63.93 | 66.48 | 63.30 |
| Requested expert MB/completion token, including prompt | 35.49 | 30.27 | 35.49 | 27.79 |
| Peak reported GPU allocation, GB | 9.85 | 10.42 | 9.85 | 10.81 |
| Logical weight throughput, GB/s | 26.41 | 27.13 | 26.08 | 27.43 |
| Fraction of nominal peak | 38.83% | 39.90% | 38.35% | 40.34% |

All eight timed requests improved in each comparison. Across both comparisons, all 22 paired requests including warmups matched on request, output text, token usage, routing summaries per layer, logical cache counts and recurrent state health. Expert byte counts decreased. No nonfinite states or degenerate outputs were reported. Thermals were nominal, pressure was normal and system swap-out deltas were zero in these mixed runs.

### Distance to the limit

The [checkpoint census](MEASUREMENTS.md) gives 1.918327 GB of logical weight data per token. One ideal pass at 68 GB/s takes 28.21 ms, giving 35.45 tok/s. At the measured 57.83 GB/s copy rate a pass takes 33.17 ms. The useful 6.6454 GFLOP/token would need 1.28 ms at nominal 5.2 TFLOP/s. These ideal bounds omit quantized unpacking and reductions, activation and cache traffic, dispatch, recurrent dependencies and SSD stalls. The rates in the table are **derived** from decode throughput. Physical DRAM traffic was not measured.

Three layers reduced mixed time from 72.65 to 70.71 ms/token, closing 1.94 ms or 4.37% of that control's gap to peak. Five layers reduced it from 73.56 to 69.93 ms, closing 3.63 ms or 8.00% of the corresponding gap. The remaining gaps are 42.50 and 41.72 ms. The change reduces both synchronization and reads from storage, so the timing difference cannot be attributed entirely to either one. CPU waits include GPU work required for the next token. Removing a read does not remove the layer's arithmetic.

### Longer inputs and memory

With inputs of 98, 162 and 383 tokens and 64 generated each, three layers achieved 13.71 versus 13.33 tok/s with the optimized build first. It requested 89.39 versus 99.26 MB per generated token. One optimized request showed a memory warning. Neither run had swap-outs. In an earlier trial with the order reversed the rates were 13.40 versus 13.34 with no warnings. Five layers achieved 13.73 versus 13.48 and requested 83.02 versus 99.26 MB/token. Both builds had pressure warnings and system swap-outs rose by 118.9 MB during the five-layer run versus zero in its control. The counters cover the whole system.

Four additional prompts including Go code, each generating 144 tokens, gave 14.35 versus 14.00 tok/s with five layers. Requested bytes fell from 39.19 to 30.82 MB/token. An earlier three-layer trial gave 13.87 versus 13.69. All of these checks matched the control responses, routing and state health. These results favor three layers for everyday use on this machine.

## Scheduling and numerical parity

At the original 6 GiB cache budget, 4,680 slots give 117 of the 256 experts per layer. Every layer missed at least once in the two 75-token trace windows. Even when all eight experts happen to be present, the CPU normally needs to check the current routing IDs before it can rule out a demand read. In those windows 68.1% of prose and 48.2% of code visits had all eight resident.

For selected layers the loader replaces each projection's storage with an immutable array of all 256 rows in expert ID order. The three 3-bit affine projections together take 1,376,256 bytes per expert. Each promoted layer adds 139 rows, or 182.4375 MiB, to the primary cache. The three- and five-layer profiles add 547.31 and 912.19 MiB respectively **above the original arena**. The budget field in stats still describes the base plan. Startup loads those additional weights once. Per-request read counters exclude startup.

On eligible single-token BF16 inference, the GPU uses the actual router IDs directly for the original pre-scales, rotations and quantized up, gate and down gathers. The eight rows stay in router order for the original reduction. There is no slot lookup or host wait on this layer's result. The next streamed router submits one concatenated ID array before its shared and resident work. Swift reads it once, records the preceding layers in order and handles the streamed layer's demand reads as usual. A forward-local queue also supports consecutive cached layers. A fallback or end of forward drains outstanding accounting. The CPU still receives the IDs for statistics and future prefill.

The logical 117-slot tables continue to perform the original replacement policy. During prefill the immutable storage supplies the rows of that logical table in slot order and any overflow rows in request order. This preserves the quantized kernel dimensions and overflow split that affected [earlier attempts](SSD.md). Logical cache misses can therefore be served without SSD reads. Other layers keep the masked resident kernel and deferred SSD repair.

### Rejected schedules

A prototype ran the following linear-attention layer against a temporary state and read two routers together. It accepted only complete first-layer hits. Over 75 interior steps per prompt, 1,045 prose pairs and 811 code pairs validated, reducing readbacks to 26.07 and 29.19 per token. However, on misses the CPU started SSD reads later and discarded the speculative state. Two short comparisons fell to 11.44 and 11.45 tok/s against 13.29 and 13.35. History thresholds and early submission did not yield a repeatable win. A separate prototype duplicated the whole layer and copied rows back into the primary tables. It achieved 13.32 and 13.02 tok/s for one and two layers. Neither prototype remains in the engine.

The first successful sweep improved from 13.40 tok/s to 13.54 with layer 0, 13.70 with 0 and 1, 13.74 with 0–2 and 13.85 with 0, 14 and 18. The latter layers had the highest average missing expert counts in the code window. In a second sweep the controls ran at 13.16 and 13.19. Three, four and five selected layers reached 13.48, 13.52 and 13.76 tok/s. The larger profile adds layers 2 and 26, both frequent misses.

## Verification

The checkpoint test starts with 162 input tokens, then generates 128 greedy steps. It hashes the full 248,320-element Float32 logit vector after prefill and at every step. All 32,033,280 entries were finite. The control, both profiles and a consecutive-layer configuration produced the same SHA-256 digest as the previous release, `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87`. This establishes exact agreement on the tested sequence. It cannot guarantee identical logits on every context or GPU.

| Layers cached in full | Host reads over 128 steps | Routes combined with a later read | Partial misses | Physical expert bytes |
|---|---:|---:|---:|---:|
| None | 5,120 | 0 | 1,384 | 6,440,878,080 |
| 0, 14, 18 | 4,736 | 384 | 1,244 | 7,014,776,832 |
| 0, 2, 14, 18, 26 | 4,480 | 640 | 1,168 | 7,397,376,000 |
| 0, 1, 2 | 4,736 | 384 | 1,256 | 7,014,776,832 |

The counters cover single-token expert ID reads during decode. They exclude initialization, prefill, sampling and other GPU synchronization. The previous release and both profiles reported the same recurrent saturation flag and one expert distribution alert after the 384-token request.

The standalone CLI averaged **15.513 → 15.937 tok/s** over three warm 100-token iterations with the three-layer profile. Mean first-token time was 678 → 663 ms, reported active memory 8,033 → 8,581 MB. Printed text matched byte for byte. PerformanceBenchmark updated `~/.basalt/hardware_profile.json` with the optimized result last. A clean launcher test served the chat page and answered correctly through the proxy with thinking off and on. It emitted 0 and 21 reasoning chunks respectively. Both streams terminated correctly. Test services were stopped.

Strict debug and release builds and the focused Qwen4, expert streaming and slot table run passed. Swift Testing reported 155 tests across 44 suites with five gated skips. The real-checkpoint logit check was separately enabled in four processes. The small storage fixture exercises logical evictions, overflow, immutable physical row ordering and zero further reads. The existing tiny MACaQ fixture exercises unsupported-shape fallback. Size, comment and diff checks passed.

The full parallel suite failed. The crash report identifies the Gemma4 attention case in `NVFP4OddGroupAuditTests` requesting 512 threads on a kernel that allows 384. Other failures included LFM2 detection, Nemotron, localization and tool catalog assertions. The full Thread Sanitizer run hit the same Metal limit and reported data races. Under the sanitizer the two new isolated tests passed their assertions but the process failed on one race in MLX's Metal command-buffer completion handler. Its signature also occurs in the prior control log. This remains unresolved.

### Reproduction

Local artifacts are under `temp/m1`. The comparison uses the preserved `residentBase` release for A and the current release for B. Use fresh run names. Keep the normal server stopped during GPU tests. Run the commands from the engine checkout with the repository's GPU claim. The report commands only read saved data.

```bash
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i env BASALT_QWEN4_FULL_LAYERS=0,14,18 python3 ../basalt-server/temp/m1/abba.py repeat3 --window
python3 ../basalt-server/temp/m1/compare.py repeat3
python3 ../basalt-server/temp/m1/window_report.py repeat3
```

The recorded prefixes are `window3` for the launcher profile and `window` for five layers. `window3Results.log` and `windowResults.log` include the paired figures. The generic comparison prints a cache difference because it includes bytes read. The added report asserts identical logical counts and fewer bytes. The earlier sweeps are in `windowSweep.log`, `windowEarly.log`, `windowBank.log` and `windowFive.log`. Long-input and extra-prompt results are in `windowLong.log`, `windowVerify.log` and `windowLower.log`. Use `python3 temp/m1/pressure.py WL0 WL5 WL3 WL0b WH5 WH0` from the server directory to see swap and pressure. The checkpoint driver `window_logits.py` expects an ordinary debug test build. The detailed failures are in `windowAll.log`, `windowSan.log` and `windowSanFocused.log`.
