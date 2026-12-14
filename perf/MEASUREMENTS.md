# Qwen4 decode on this 16 GiB M1

This report covers the first optimization. See [the routing follow-up](ROUTING.md) and [Metal results](METAL.md) for later releases.

The experiment uses the 8-core Apple M1 GPU, 40 layers of Qwen4-35B-A3B, top 8 of 256 experts, the goodmai MACaQ affine checkpoint at snapshot `5b630c72`, disk PLE and SSD streaming. The engine checkout is `b4c8aa8` with the pre-existing benchmark and MTP changes preserved. MTP stays off. The initial sweeps ran on battery. The final A–B–B–A runs all ran on AC, verified against the macOS power log and Basalt launch reports. Compare paired runs within this session. Power, background work, cache history and sampling all affect the absolute rate.

## Final release comparison

The optimized build decoded **48.5% faster** across the paired 100-token workload. Eight requests per build took 114.66 s originally and 77.89 s after tuning, a **32.1% drop in elapsed time** including prompt handling. All measured responses matched on UTF-8 output, token usage, and reported per-layer expert routing statistics. There was no model conversion or draft model.

| Workload | Original tok/s | Optimized tok/s |
|---|---:|---:|
| Warm prose, twice | 7.81, 7.69 | 12.03, 12.06 |
| Merge sort, twice | 7.82, 7.66 | 10.22, 10.13 |
| Prose after code, twice | 7.67, 7.61 | 11.42, 11.50 |
| Sampled travel writing, twice | 7.67, 7.55 | 12.22, 12.18 |
| **Aggregate of these eight requests** | **7.68** | **11.41** |
| Separate sampled 384-token explanation, one pair | 7.55 | 11.28 |

The 384-token response took 52.77 s originally and 35.55 s optimized. Its demand plus speculative expert bytes per generated token fell from 38.87 MB to 29.78 MB. This includes the request's prompt work.

| 100-token workload | Original | Optimized |
|---|---:|---:|
| Median first content | 1.49 s | 1.29 s |
| Median inter-content interval | 132.6 ms | 84.0 ms |
| p95 inter-content interval | 146.8 ms | 116.0 ms |
| Requested expert MB / completion token including prefill | 43.09 | 35.49 |
| Logical weight bandwidth | 14.74 GB/s | 21.89 GB/s |
| Fraction of nominal 68 GB/s | 21.7% | 32.2% |

Run order was A1, B1, B2, A2. A is the preserved starting executable, B the rebuilt release with launcher settings. Each run starts an isolated loopback server with a fresh cache, warms it with 12 output tokens, then sends the four fixed prompts in table order. A1 and B1 add the long prompt last. The first three requests use temperature 0. Sampled prompts use temperature 0.7. The client sends seed 42 and disables thinking. The output text, usage and SSE timestamps are saved with the actual request. Rates use the server's per-request `tokensPerSecond`, aggregated as total tokens divided by the sum of tokens/rate. An SSE chunk can carry more than one token. The wall-clock measurement runs through the end of the stream. A1's first sampled prompt had a 4.15 s first-content delay, versus 1.89 s in A2. Both are included.

Peak GPU allocation including the 384-token runs was 9.89 GB original and 9.85 GB optimized. The reports showed nominal thermal state, normal memory pressure, zero swap-out deltas and zero non-finite state entries. Both builds flag one saturated state in layer 1, which also stores PLE token history, and uneven expert usage on the short prompts. The router's unused-expert threshold can trigger on a small sample. The layer statistics matched across variants. The comparison covers these specific contexts and sample settings.

The optimized workload still takes 87.63 ms per token against the 28.21 ms nominal weight-read bound below. Much of that difference is real work that the simple bound excludes. Neither this bound nor the old 4.93 tok/s observation predicts sustained speed on other power sources, models or long contexts.

## What limits generation

The short-context model below counts one logical pass over active weights, using decimal GB. A routed tensor contributes 8/256 of its bytes, including its scale data. Each embedding lookup contributes only the selected row. The analysis assumes every dense projection runs and counts two useful arithmetic operations per matrix coefficient. It omits growing attention history, recurrent-state traffic, dequantization, Hadamard transforms, activation traffic, speculative predictions and cache effects. These are optimistic bounds for batch-one inference.

| Component | MB per token | Millions of multiply-accumulates |
|---|---:|---:|
| Dense layers, attention, shared experts, gates and norms | 1,061.77 | 1,807.53 |
| Selected experts including pre-scales | 443.35 | 1,006.63 |
| 6-bit vocabulary projection including scales and biases | 413.20 | 508.56 |
| Embedding and PLE rows | 0.003 | — |
| **Total** | **1,918.33** | **3,322.72** |

The earlier dense estimate counted both scales and biases twice. The 381 MB estimate for the output projection counted the weight codes alone. The 6.645 GFLOP of useful work per token gives **3.46 FLOP/byte**. Basalt's M1 peak assumptions of 68 GB/s and 5.2 TFLOP/s FP16 imply a crossover at about 76 FLOP/byte. Reading weights takes an ideal 28.21 ms (35.45 tok/s). The arithmetic alone takes an ideal 1.28 ms. On the local 256 MiB Metal copy and 4096-square MPS matrix multiply probes the nine-run medians were 57.83 GB/s read plus write and 1.90 TFLOP/s FP16. Substitution gives 33.17 ms and 3.50 ms. Copy and dense GEMM are reference workloads. Neither measures bandwidth during decode. Take the larger bound for ideal overlap. Actual wall time includes serial dependencies.

The original sparse-file SSD probe read a newly truncated file. The new probe uses 512 uncached random reads per size from the actual first expert shard. Median single-read latency was 136 µs for a 32 KiB scale or bias, 368 µs for a 384 KiB weight, and 566 µs for an aligned 1,344 KiB expert record. Aggregate throughput was 0.23, 1.08 and 2.43 GB/s respectively. Basalt batches reads asynchronously. Summing these isolated latencies would overstate its wait.

## Why the baseline leaves the GPU idle

* Each layer needs eight expert IDs on the CPU to place missed weights. The blocking evaluation in `ExpertStore.computeEntryStep` also executes pending MLX work from earlier in the layer. Its elapsed time includes GPU execution, encoding and waiting. The old trace counted GPU execution intervals for all processes. It cannot isolate CPU dispatch or count kernel launches reliably.
* The prefetch predictor tiles the current hidden vector, executes another hyper-connection mix and scores the next gate up to 39 times per token. Even when speculative fetches hit, this graph is on the critical path. Wrong guesses spend SSD bandwidth and can evict useful slots. The true router still runs in every layer.
* The original code starts the independent shared expert after blocking for streamed routing. The optimized schedule submits attention before building the MLP graph, submits true routing, then submits the shared expert and its gate before the CPU consumes the routing result. All operations stay on the same MLX stream. There is no second CPU worker, changed expert order or reduced precision. The switch projections still read slots only after demand loads complete.
* The MLX version here defaults to 40 operations and 40 MB per Metal command buffer on the base M1. Smaller buffers let the GPU start before the CPU finishes encoding the whole graph. Enlarging the buffers made both runs slower.

### Direct timings in the experimental build

A temporary instrumented release build measured 75 interior decode steps on each prompt, excluding initial prefill and request boundaries. The route column spans prediction, evaluating the pending graph and returning IDs. Demand measures `loadSlotDemand` on single-token steps. MB/t is the change in the engine's requested expert bytes. It excludes alignment, coalescing and extra reads by the OS. Timing scopes move when a graph is submitted earlier. The end-to-end rate determines the improvement.

| Schedule | Prose route / demand (ms) | Code route / demand (ms) | Prose / code MB/t | Prose / code tok/s |
|---|---:|---:|---:|---:|
| Original | 79.3 / 11.1 | 74.6 / 20.8 | 29.8 / 55.1 | 8.46 / 8.36 |
| Disable speculative prefetch | 71.6 / 12.8 | 65.6 / 22.0 | 23.9 / 45.8 | 8.81 / 9.06 |
| Also submit shared expert early | 44.7 / 12.7 | 45.5 / 22.0 | 23.9 / 45.8 | 9.87 / 9.34 |
| Also submit attention early | 35.8 / 12.5 | 39.5 / 21.8 | 23.9 / 45.8 | 11.88 / 10.29 |
| Also use 12 ops / 16 MB, repeat | 34.3 / 12.5 | 37.8 / 21.8 | 23.9 / 45.8 | 12.56 / 10.59 |

Demand waits are material, especially on code. Removing every remaining demand wait from the repeat would still leave roughly 67 ms for prose and 73 ms for code. The 28 ms ideal ignores all overhead, so an upgrade promising 35 tok/s from disk work alone would be implausible.

### Other trials

* The unchanged original binary measured 8.51 tok/s on warm prose. The historical 4.93 tok/s came from another run. There is no controlled evidence attributing that difference to these changes. An external stack sampler disturbed timing in one benchmark iteration, so sampled runs are excluded from the final comparison.
* Raising limits to 128 ops / 512 MB produced 7.29 / 7.54 tok/s. On the overlapping schedule, 6/16, 8/32, 12/16 and 20/16 were close. Removing the existing output submission reduced rates to 10.28 / 9.07.
* The experimental Q3 kernel produced different greedy text on both prompts and no consistent gain. It remains off.
* A separate 13.13 GiB aligned expert pack yielded 12.62 / 10.76 at 12/16, compared with 12.42–12.56 / 10.48–10.59 without it. The small difference didn't justify another copy of the experts. The pack was removed.
* A separate release build of the local upstream snapshot `adf5203` reached 7.43 / 6.82 tok/s at stock settings and 7.77 / 7.09 with 12 ops / 16 MB. The prose output differed from the starting executable. Code matched. This comparison used a separate source export and left the working branch in place.

## Independent checks

The standalone `PerformanceBenchmark` ran the same checkpoint with expert streaming, a warmup, seed 42, temperature zero, reasoning disabled and three 100-token generations. Its printed output matched byte for byte. This repeated prompt is easier than the mixed server workload. The CLI writes the measured result to Basalt's local hardware profile.

| CLI on AC | Mean tok/s | Range | Mean first token | Mean total time | Active memory |
|---|---:|---:|---:|---:|---:|
| Preserved executable | 7.817 | 7.779–7.884 | 780 ms | 13.589 s | 8033 MB |
| Rebuilt with launcher settings | 12.858 | 12.843–12.876 | 703 ms | 8.493 s | 8033 MB |

One last server sweep on the same rebuilt release checked whether the new executable alone or even smaller buffers explained the gains. All four settings returned the same text on both prompts.

| Rebuilt release | Warm prose tok/s | Merge sort tok/s |
|---|---:|---:|
| Overlap disabled, MLX defaults | 8.09 | 7.85 |
| Overlap, 4 ops / 8 MB | 11.47 | 9.94 |
| Overlap, 10 ops / 12 MB | 11.81 | 9.98 |
| Overlap, 12 ops / 16 MB | 11.95 | 10.08 |

The difference between the two fastest settings is small. This sweep supports keeping 12 / 16 without establishing a unique optimum. On code, the reported hit rate fell from 90.0% to 88.7% while requested expert bytes fell from 67.49 to 56.33 MB per completion token including prefill. Counting hits alone rewards speculative loads even when total traffic and latency increase.

The next performance question is how much of each of the 40 per-token routing waits can be avoided. A GPU-resident check for cached slots could allow fully cached layers to proceed without host intervention if the engine can safely handle a miss and protect in-flight slots from eviction. Measuring the fraction of layers with all eight experts present would establish its potential. Individual expert hit rates cannot answer that question. The current implementation keeps demand loading and slot ownership unchanged.

## Verification

* Debug and release builds passed with Swift warnings as errors. The toolchain emitted some dependency diagnostics in the debug build. One immutable local in the existing MACaQ gather benchmark needed `var` changed to `let` for this check.
* Both `Qwen4MACaQExpertStreamingTests` passed. The new tiny MACaQ test compares exact logits, greedy tokens and per-step routing counts over eight steps with and without the optimization. The wider `Qwen4|ExpertStreaming|ExpertSlotTable` run reported 143 tests across 39 suites with four optional environment-gated cases skipped.
* The full parallel suite did **not** pass. It reported catalog count, fixed temporary path and Russian localization failures in `MCPToolFilterTests`, `ModuleBoundaryTests` and `AppShipTests`. MLX subsequently aborted in the separate Gemma 4 NVFP4 audit when a 512-thread group exceeded the kernel's 384-thread limit. The run did not finish. See `temp/m1/all-tests.log`.
* An isolated copy of the launcher and proxy returned HTTP 200, streamed the correct answer to 13 + 4 with thinking off and on, emitted 0 and 21 reasoning chunks respectively, sent the completion marker, closed the stream and shut down both processes. The speed measurements use thinking off.

## Reproduction

Start the chat normally with `./start.sh` from `basalt-server`. For a comparison without the launcher defaults, stop it with `./stop.sh` and use `QWEN4_M1_TUNING=0 ./start.sh` in a shell without explicit overrides. Restart normally to re-enable tuning.

To inspect the saved measurements without loading a model, run these from `basalt-server` on this Mac.

```sh
python3 temp/m1/compare.py
python3 temp/m1/summary.py off low mid repeat
python3 perf/roofline.py ~/.cache/huggingface/hub/models--goodmai--Qwen4*/snapshots/* --tps 7.685 11.411
```

To repeat the four-server sequence with the current release as B, first stop the chat and any other model work. Keep the laptop plugged in. The harness uses the original executable saved under `temp/m1`, the current local release executable and port 18361. Use a fresh alphanumeric prefix in both commands for each replay.

```sh
cd ../basalt-inference
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-check -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py replay1
cd ../basalt-server
python3 temp/m1/compare.py replay1
```

For the optimized standalone comparison use the following from `basalt-inference`. The baseline uses `orig` in place of `new`, a new output directory name and none of the three environment settings.

```sh
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-check -- caffeinate -i env BASALT_QWEN4_STREAM_OVERLAP=1 MLX_MAX_OPS_PER_BUFFER=12 MLX_MAX_MB_PER_BUFFER=16 python3 ../basalt-server/temp/m1/run.py cliCheck new bench -i 3 -t 100 --temperature 0
```
