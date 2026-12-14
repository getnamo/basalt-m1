# Qwen4 expert routing on the 16 GiB M1

This report covers the second optimization. See [Metal and quantized decode](METAL.md) for the next comparison.

## Paired release results

The new routing schedule gave **4.39% more decode tokens per second** on the same AC-powered M1. The reference is a copy of the prior optimized executable. The final release contains only the selected schedule behind `BASALT_QWEN4_ROUTE=1`. The first study used a different run of the prior executable, so its 11.41 tok/s is not the baseline here.

| Fixed 100-token prompts, two runs each | Prior tok/s | New tok/s |
|---|---:|---:|
| Warm prose | 11.70, 12.04 | 12.61, 12.31 |
| Merge sort | 10.02, 10.15 | 10.42, 10.60 |
| Prose after code | 11.42, 11.42 | 11.75, 12.03 |
| Sampled travel writing | 12.18, 12.13 | 12.63, 12.73 |
| **Aggregate** | **11.32** | **11.82** |
| Separate sampled 384-token explanation, one pair | 11.21 | 11.68 |

Inter-content p50 fell from 84.8 to 81.8 ms and p95 from 116.3 to 109.4 ms. Elapsed time for the eight requests fell from 80.76 to 75.55 s. The first sampled A request had an unusually long 4.04 s first-content wait, versus 1.81 s on the repeat, so the wall-time change includes startup variation. The long response took 36.05 and 34.37 s. Decode rates use the same token-weighted method, requests, cache warmup and A–B–B–A order as the first study. Thinking was disabled for timed runs.

All paired responses matched on text, token usage, reported expert routing per layer, expert cache statistics and recurrent-state health summaries. The reported peak GPU allocations were 9.782 and 9.783 GB. Memory pressure reached warning on warm prose in both builds and returned to normal. All runs had nominal thermal readings, zero swap-out deltas and zero non-finite state entries. The same saturation flag described in the first study remains. These are sample checks, not a guarantee for every context.

Using the checkpoint's 1.918327 GB of logical active weights per token, the two rates imply **21.72 → 22.67 GB/s**, or **31.9% → 33.3%** of the ideal 35.45 tok/s at 68 GB/s. Actual physical bandwidth was not measured during generation. The observed 88.32 → 84.60 ms/token saves 3.72 ms of the old 60.11 ms gap to the 28.21 ms ideal. The remaining 56.39 ms covers all additional traffic, kernels, disk and synchronization on the critical path. A code prompt that regularly misses a layer's full working set cannot approach the one-pass bandwidth bound by adjusting the placement of CPU waits alone.

In a separate CLI comparison, `PerformanceBenchmark` averaged **12.819 → 13.680 tok/s** (+6.72%) after warmup, with three 100-token generations, seed 42, temperature zero and reasoning disabled. Time to first token averaged 733 → 689 ms. Reported active memory was 8033 MB both times, and the printed output was byte-identical. This repeated prompt reached 38.6% of the ideal weight-read rate. The CLI updated Basalt's local hardware profile using the optimized run last. See `temp/m1/routeCLIa/results.txt` and `temp/m1/routeCLIb/results.txt`.

## Where the wait moved

The comparison starts from the already tuned release in [the first study](MEASUREMENTS.md). Both builds turn off next-layer prediction, submit attention and the shared branch early, keep all eight routed experts, and use the same SSD shards, disk PLE and 6 GiB arena. The new setting affects batch-one decode on streamed MACaQ layers.

Swift used to wait for the router before it could construct the expert projections. The new schedule prepares the three projections using separate views into a small index buffer per layer. It also submits the input Hadamard transform for the up projection when its resident scale table uses the original expert IDs. That transform has no dependency on the SSD slots.

MLX can build the next linear-attention graph lazily. Before submitting the dependent graph, Swift reads the actual top eight IDs, runs the existing demand loader, fills all three slot lists in router order and submits the expert output. Full attention, PLE and the last layer force completion. The next token's slot rewrite follows the next router result on the same stream. Each layer owns its buffer. A startup write and read through every view checks that Metal shares the storage. A failed check uses the previous schedule. Training, forward probes, multi-token inputs, insufficient slots, active placement and pending prefetch bypass deferred routing.

There are still 40 exact routing decisions and 40 host reads per token. The optimization shortens the time spent waiting on those reads by moving independent work earlier. The measured router interval also contains some GPU execution, so the whole interval cannot be attributed to CPU overhead.

## Why a GPU cache lookup did not win

The measurements use 75 interior steps per prompt ending at decode steps 100 and 200 in fresh, warmed two-request runs. There are 3,000 layer visits per prompt. Only **68.10%** of the prose layers and **48.23%** of the code layers needed no expert reads. An individual expert hit rate above 90% can coexist with frequent layers that need the SSD.

| Instrumented schedule | Prose tok/s | Code tok/s | Prose router wait ms/token | Code router wait ms/token |
|---|---:|---:|---:|---:|
| Read IDs before constructing projections (R32) | 12.06 | 10.03 | 37.37 | 41.50 |
| Read after constructing projections (R1) | 12.19 | 10.32 | 35.67 | 38.78 |
| Also prepare following linear attention (R2) | 12.30 | 10.41 | 34.36 | 37.79 |
| Overlap asynchronous disk loads with graph construction (R5) | 11.73 | 9.68 | 39.88 | 46.42 |
| Second build, prepare following linear attention (G2) | 12.42 | 10.62 | 33.92 | 36.32 |
| GPU slot lookup and replay misses (G4) | 12.35 | 9.94 | 28.44 | 30.91 |
| GPU lookup only with high recent residency (G22) | 12.52 | 10.50 | 31.24 | 35.96 |
| Prepare following attention and submit the independent rotation (G10) | **12.63** | **10.65** | 32.25 | 35.44 |
| Skip early expert output submission (G66) | 11.83 | 9.89 | 37.63 | 42.94 |

The GPU experiment built slot maps from the actual cache, submitted a provisional result, validated all selected IDs, waited for any invalid projection to complete before overwriting slots and replayed the exact projection on a miss. On code this cost 32.82 ms/token for placement, disk loads and waiting for discarded GPU work, compared with 24.09 ms/token for the selected schedule. The adaptive version was close but more complex. Neither speculative path is in the final source. All these runs matched the prior result, usage and reported per-layer routing. The timers and experimental numeric switches were removed after the sweep.

The uninstrumented buffer sweep measured 11.34 and 11.49 tok/s for the two prompts combined at 12 operations / 16 MB, 11.29 at 8 / 16, 11.34 at 16 / 24 and 11.03 at 6 / 8. The original 12 / 16 setting stays in place.

## Correctness checks

* The revised tiny model fixture packs the three switch projections in each layer, in addition to the existing shared linear. It uses two selected experts out of eight. With one slot, the fast path must stay idle. With two and eight slots it must execute seven single-token steps after prefill and leave no unfinished graph. The test compares every logit, greedy token and cumulative per-step routing count with the original path. It also compares the intermediate overlap-only schedule. All comparisons passed.
* Strict Swift debug and release builds passed. The debug build system emitted a warning about the MLX resource bundle. The focused run reported 143 tests in 39 suites with four optional environment-gated cases skipped. The launcher and proxy served the page, streamed the correct answer to 13 + 4 with both thinking settings, closed both streams and shut down cleanly.
* Thread Sanitizer exited with failure despite both focused tests passing their assertions. It recorded 140 race warnings in MLX Metal command callbacks, scheduling and associated C++ library code. The original disk PLE test alone with both tuning flags explicitly disabled also reproduced 16 warnings. The two runs cover different workloads, so the counts cannot be compared as rates. None of the reports named the new slot write method. This control cannot exclude additional hazards or instrument GPU access. See `temp/m1/routeTSan.log` and `temp/m1/routeTSanControl.log`.
* The full parallel test run failed. The crash report identified `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` as the site of the 512 versus 384 threadgroup error. There were also SVD, MCP catalog, Nemotron-H, router discovery, fused linear and MXFP4 assertions. An isolated rerun passed seven of eight cases, including the Qwen4, router, fused linear and gather cases. The MXFP4 round-trip assertion at `MACaQTests.swift:244` still failed. This model uses affine MACaQ. See `temp/m1/routeFull.log` and `temp/m1/routeRelated.log`.

## Replay on this machine

The standard launcher enables the new route. Use `BASALT_QWEN4_ROUTE=0 ./start.sh` with the chat stopped to use the previous overlap schedule. The launcher honors explicit settings. The engine by itself opts in only when both `BASALT_QWEN4_STREAM_OVERLAP=1` and `BASALT_QWEN4_ROUTE=1` are present.

From `basalt-server`, the following reads saved results without loading a model.

```sh
python3 temp/m1/compare.py route
python3 temp/m1/routing.py R32 R1 R2 R5 G2 G4 G22 G10 G66
python3 perf/roofline.py ~/.cache/huggingface/hub/models--goodmai--Qwen4*/snapshots/* --tps 11.32293 11.81993
```

To repeat the paired release comparison, stop the chat and any other model work, plug in the laptop and choose a fresh alphanumeric prefix. The original overlap executable is saved under `temp/m1/overlap`. The runner checks the local model and serializes GPU use. The `--routing` flag selects the previous optimized baseline. Omitting it selects the starting binary from before both studies.

```sh
cd ../basalt-inference
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-check -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py next1 --routing
cd ../basalt-server
python3 temp/m1/compare.py next1
```
