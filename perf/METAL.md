# Metal and quantized decode on the 16 GiB M1

## Results on the final release

On AC power the two specialized paths raised aggregate decode speed **4.98%**, saving **4.04 ms per token**. A is the preserved deferred-routing release, B the new release. Both use the same command-buffer settings. The order was A1, B1, B2, A2. Each fresh process ran the same short warmup and the four fixed 100-token requests. A1 and B1 also generated the sampled 384-token explanation. The sampling seed was 42 and thinking was off. The mixed rate is total completion tokens divided by the sum of each completion count divided by its server-reported decode rate.

| Workload | A tok/s | B tok/s | Expert MB requested per completion token |
|---|---:|---:|---:|
| Warm prose | 12.43, 12.48 | 12.99, 13.18 | 19.57 |
| Merge sort | 10.54, 10.52 | 10.89, 11.06 | 56.33 |
| Prose after code | 11.72, 11.92 | 12.19, 12.60 | 32.44 |
| Sampled travel writing | 12.47, 12.44 | 13.18, 13.22 | 33.61 |
| **Eight requests** | **11.76** | **12.35** | **35.49** |
| Separate 384-token sample | 11.50 | 12.13 | 29.78 |

All 11 pairs including warmups matched exactly on request, UTF-8 response text, usage, reported per-layer expert routing, expert cache statistics and recurrent-state health. No non-finite state entries were reported. The prior layer saturation flag remains. Thermal state stayed nominal. One B warm prose sample had a memory pressure warning. Peak GPU allocations were 9.85 GB for A and 9.78 GB for B. All four swap-out deltas were zero.

Across the eight requests, median and p95 inter-content intervals fell from 82.5 and 108.5 ms to 78.3 and 106.6 ms. Elapsed time fell from 78.10 to 72.61 s, including first-content waits. A1 had a 4.01 s wait for sampled travel writing versus 1.84 s on A2. Median first content across the eight requests was 1.285 s and 1.265 s. The long response took 35.15 and 33.17 s.

## Remaining gap

[The weight census and device probes](MEASUREMENTS.md) give 1.918327 GB of logical active weights and 6.6454 GFLOP of useful arithmetic per token. At 68 GB/s and 5.2 TFLOP/s the two ideal times are 28.21 and 1.28 ms. At the measured copy and dense GEMM rates they are 33.17 and 3.50 ms. The useful arithmetic count excludes unpacking, rotation, nonlinearities and synchronization.

The measured 85.04 → 81.00 ms implies 22.56 → 23.68 logical GB/s, or 33.2% → 34.8% of 35.45 tok/s. The optimization closes 7.1% of the prior 56.83 ms gap to the ideal. The remaining 52.79 ms includes additional memory traffic, unpacking, small kernels, dispatch, serial dependencies and expert misses. This ratio estimates useful weight throughput. No hardware counter measured physical DRAM traffic during inference.

The same kernels deliver about 13.1 tok/s on warm prose and 11.0 on code. Code requested 2.88× as many expert bytes. These counts include prompt processing and can include reads served from memory. The earlier timing study found 40 router reads per token and only 48% of code layer visits fully resident versus 68% for prose. More than half of code layers needed some demand loading. The CPU wait overlaps GPU work. Faster packed reads alone cannot remove the routing dependency or accelerate those SSD reads. The next substantial opportunity is reducing the demand-read critical path while validating exact IDs. The earlier speculative GPU lookup had an expensive replay on misses.

## Isolating the kernels

The starting point is [the deferred-routing release](ROUTING.md), with the same SSD-backed MACaQ snapshot, all eight selected experts, disk PLE, 12 operations and 16 MB per command buffer. The old executables and Metal library are preserved in `temp/m1/routed`. The on-disk checkpoint stays unchanged.

I measured the main projection shapes on the M1 using the release MLX objects, BF16 inputs, packed unsigned words and group-64 affine scales and offsets. The microbenchmark enqueues 28 multiplies per evaluation (three for the vocabulary), drops two warmups and takes the median of seven timed batches. Expert calls gather eight slots in a permuted order. The following times multiply a warm call by its estimated frequency. They omit pre-scaling, Hadamard transforms and activation functions.

| Projection | Approximate ms per token |
|---|---:|
| 3-bit expert gate and up | 6.42 |
| 3-bit expert down | 4.20 |
| 4-bit hyper-connection down and up | 5.16 |
| Other sampled 4-bit shapes | 11.96 |
| 6-bit vocabulary projection | 7.45 |

Each case reuses its weight buffers. Some small cases exceed the nominal DRAM rate because of caching. This table cannot be added to the measured router wait or subtracted from end-to-end time to get CPU cost. See `temp/m1/kernels/dot.swift.txt`, `dot.msl`, `baseline.log` and `first.log`. I tried one to eight output rows per SIMD group, byte and paired-byte reads, and different threadgroup sizes. The 3-bit down projection went from 104 to 96 µs in one sweep while the larger gate and up calls got slower. Changing all of the packed matrix kernels had little upside.

The hyper-connection mixer runs twice per decoder layer, plus a final variant. For this benchmark, 16 independent sets of parameters run in one evaluation. The median of nine timed batches after four warmups includes construction and execution. The original mixer took 140–141 µs, including 39–40 µs to construct its graph. A compiled graph alone took 105–108 µs. The combined specialized kernels and compiled graph took 91–101 µs, including 6 µs for graph construction. These tests include both 4-bit matrices above. Only the 80 mixers with injection are eligible. See `temp/m1/kernels/hc1.log` and `hc2.log`.

## Changes kept

* The compiled mixer takes the current layer's weights as explicit inputs. It combines group RMS normalization and the first pre-scaled 64-point Hadamard transform, then uses the existing MLX 4-bit down projection. A second kernel combines scaled SiLU and the next transform. A third reads the packed 4-bit up projection directly, computes one output position across four channels, and reduces the four sigmoid-weighted values. The kernels preserve the BF16 rounding boundaries. The injection branch still reads the normalized tensor. The fast path requires the exact 4 × 2048, rank-256, group-64 affine inference layout.
* A separate kernel reads each of eight original router IDs and the resident BF16 pre-scale for that expert. It addresses the common input directly on gate and up, and separate inputs on down. This avoids broadcast materialization, an Int64 index conversion and a metadata tensor. In isolation this took 9.16 instead of 20.79 µs for width 2048, and 9.25 instead of 16.09 µs for width 512. The later 3-bit multiplication still reads the actual filled slots. Neither the expert selection nor the SSD placement algorithm changed.

The synthetic mixer stress run covered 16 sets of weights, five input scales and six norm-weight scales (480 cases). It compared the raw BF16 words of both outputs, with zero differences. Both expert shapes had zero differing words. See `temp/m1/kernels/stress.log`.

| Short screening run, prose and code | Combined tok/s |
|---|---:|
| Previous routing release, before and after | 11.450, 11.443 |
| Mixer only | 11.834 |
| Expert transform only | 11.551 |
| Both | 11.909 |
| Generic dense compilation alone | 11.468 |
| Both plus generic dense compilation | 11.882, 11.941 |

The combined path with generic compilation was indistinguishable from just the two specialized changes. I removed the generic change. Every screening run reproduced the saved reference text, usage, routing summaries, cache statistics and state health. These are exploratory single passes except where repeated. See `temp/m1/metalTrialAB.log`.

With both paths enabled the combined short rates were 11.75, 11.80, 11.92 and 11.99 tok/s at command-buffer settings of 8/16, 16/24, 24/32 and 12/16 operations/MB respectively. I kept the previous 12/16 defaults. See `temp/m1/metalBuffers.log`.

## CLI and launcher verification

The separate `PerformanceBenchmark` comparison used three 100-token iterations after warmup, temperature zero, seed 42 and reasoning disabled. Reported speed rose from 13.637 to 14.289 tok/s (+4.78%). The repeated prompt reached 27.41 logical GB/s or 40.3% of the ideal. Average first token took 689 and 682 ms, active memory was 8033 MB in both, and the printed output was byte-identical. The optimized run updated Basalt's hardware profile last. See `temp/m1/metalCLI.log`. The launcher smoke test served the chat, streamed the correct answer with thinking off and on, saw the SSE terminator and EOF, and stopped both processes.

## Numerical verification

* The focused Qwen4 and streaming run with the Metal flag on passed, reporting 147 tests in 41 suites. Five optional cases were gated off in that run. The new tests compare raw BF16 words for the mixer and the expert transform, including strided inputs, repeated IDs, changed weights and out-of-scope shapes.
* I then ran the gated `Qwen4DecodeLogitTests` on the cached checkpoint twice, in fresh debug processes with the same routing settings. The first process disabled the new Metal path and the second enabled it. For the prompt “Write a short Swift program to merge two sorted lists.” each process used a fresh KV cache, checked every vocabulary entry after prefill and each of 32 greedy steps for finiteness, and checked all 40 layer groups completed the 32 deferred steps. The SHA-256 of the 8,194,560 Float32 logit values matched exactly at `00bbf9002c0a4daddd6e022b196986a7d4a6b3ff7255fb0a90ed77fb372183bd`. This covers the tested inputs and software versions. It cannot prove identity for all contexts.
* Both strict Swift builds, the no-new-comments check and `git diff --check` passed. Swift Build emitted a debug MLX bundle warning. The full parallel run failed outside Qwen4. The crash report identified `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` requesting 512 threads with a 384-thread limit. The run also reported the fixed-path scan in `ModuleBoundaryTests` and tool counts in `MCPToolFilterTests`. See `temp/m1/metalAll.log`. These unrelated sources were left alone.
* The three kernel tests passed their assertions under Thread Sanitizer. The process failed with four race reports in MLX task scheduling and Metal command callbacks. A separate run of the original disk PLE parity test with all three tuning switches disabled passed its assertion and failed with 18 sanitizer reports involving those same components. These are different workloads. The control shows the warnings can occur without the new path. It does not establish that the new path is race-free. See `temp/m1/metalTSan.log` and `temp/m1/metalTSanControl.log`.

## Reproduction on this Mac

The chat launcher opts into `BASALT_QWEN4_METAL=1`. With the chat stopped, `BASALT_QWEN4_METAL=0 ./start.sh` uses the same routing and buffer limits without the new kernels. The engine alone defaults to the previous path. To inspect saved paired results from the server directory without a model load, run

```bash
python3 temp/m1/compare.py metal
python3 temp/m1/metal_summary.py
```

For fresh runs, first stop the chat and any other GPU jobs. The local replay scripts use the preserved pre-Metal binaries in `temp/m1/routed`, the engine's release products and the existing model cache. Choose an unused alphanumeric prefix. From the engine directory, use the repo's GPU reservation convention.

```bash
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py replayMetal --metal
python3 ../basalt-server/temp/m1/compare.py replayMetal
```

For the full-logit comparison, build the debug tests with `swift test --filter Qwen4DecodeMetalTests` and run `../basalt-server/temp/m1/logits.py` with Python using the same reservation. This script runs the test with the kernels disabled first and passes that digest into the enabled test as the expected result.
