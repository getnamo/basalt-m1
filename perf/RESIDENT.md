# Device-side resident experts on the 16 GiB M1

## Paired release results

Device-side execution of resident experts improved mixed decode by **5.95%**. The reference is a preserved copy of the [dispatch release](DISPATCH.md). Four fresh servers ran A–B–B–A on AC power. Each run had the same 12-token warmup and four 100-token requests with seed 42 and thinking off. The first two servers also ran a 384-token sample. The aggregate is total completion tokens divided by the sum of token counts divided by the respective server decode rates.

| Workload | Prior tok/s | New tok/s |
|---|---:|---:|
| Warm prose | 13.58, 13.70 | 14.51, 14.35 |
| Merge sort | 11.86, 11.86 | 12.59, 12.40 |
| Prose after code | 13.19, 13.19 | 14.02, 14.00 |
| Sampled travel writing | 13.63, 13.58 | 14.49, 14.50 |
| **Eight timed requests** | **13.03** | **13.81** |
| Separate 384-token explanation | 12.66 | 13.39 |

All eight timed requests improved, by 4.6–6.8%. Median and p95 time between content chunks fell from 75.19 and 95.82 ms to 70.60 and 91.09 ms. Median time to first content went from 1.22 to 1.20 s. Total elapsed time went from 71.09 to 65.46 s, but the first travel request on A took 3.90 s to first content compared with 1.67 s on its repeat. The decode comparison excludes that startup variation.

All 11 paired requests, including the warmups, matched on request, response text, token usage, per-layer routing reports, expert cache counters and state health. Both builds requested 35.49 MB of expert reads per completion token including prefill. Both peaked at 9.85 GB reported GPU allocation. Thermal and memory pressure readings stayed nominal and normal with zero system swap-outs. The server reported a compute-bound regime. The same recurrent layer saturation flag and expert distribution alerts appeared in both builds. The latter affected 40 layers after the first short prose prompt and one after the long sample. There were no non-finite state entries or reported degenerate outputs. See `temp/m1/residentResults.log` and the saved stats and frontier snapshots.

### Additional comparisons

| Workload | Prior tok/s | New tok/s |
|---|---:|---:|
| Four additional questions including Go code, 144 generated tokens each | 13.14 | 14.00 |
| Inputs of 98, 162 and 383 tokens, 64 generated each | 12.73 | 13.53 |
| Same three inputs in a second pair with build order reversed | 12.69 | 13.48 |
| Standalone CLI, three warm 100-token iterations | 14.63 | 15.38 |

All ten extra paired requests matched on text, usage, routing reports, cache counters and state health. The first long-input pair had memory pressure warnings on the 162- and 383-token requests in the optimized run. Both builds showed those warnings when repeated in reverse order. All four long-input runs peaked at 9.79 GB of reported GPU memory with no system swap-outs. Longer inputs can still put pressure on this 16 GiB machine.

The CLI printed byte-identical text. Both runs reported 8,033 MB active. Mean time to first token was 679 and 682 ms respectively. The warm optimized rate implies 43.4% of the one-pass ceiling. PerformanceBenchmark updated Basalt's local hardware profile using the optimized run last. The launcher and proxy served the page and streamed the correct answer with both thinking modes. The streams had zero and 21 reasoning chunks respectively, terminated correctly, and the test services were stopped.

### Distance to the bandwidth limit

The [checkpoint census](MEASUREMENTS.md) gives 1.918327 GB of logical weights per token. At 68 GB/s that is 28.21 ms/token, or 35.45 tok/s. The measured 57.83 GB/s copy rate implies 33.17 ms/token. The useful 6.6454 GFLOP/token would take 1.28 ms at a nominal 5.2 TFLOP/s FP16 peak. These idealized figures omit unpacking, reductions, extra traffic and storage dependencies.

Mixed decode went from 76.73 to 72.42 ms/token, closing **4.31 ms or 8.9% of the prior gap** to the nominal one-pass limit. The remaining gap is 44.21 ms. Logical weight throughput rose from 25.00 to 26.49 GB/s, or **36.77% to 38.95%** of peak. These are derived rates. Neither the census nor the server's bandwidth field measures physical DRAM traffic.

## How the schedule works

The [previous dispatch release](DISPATCH.md) computed the shared expert and both independent input rotations early. It held back the routed matrix products until the host supplied the physical slot indices and finished the relevant reads. An older [GPU lookup experiment](ROUTING.md) ran a provisional batch, then waited for discarded work on misses. The new path keeps the valid rows and fills the missing rows separately.

1. The engine snapshots the current up, gate and down slot tables into 256 words for the layer. Each word has three independent one-based slot numbers. Zero in any field marks the expert incomplete. The snapshot is immutable for this submission.
2. Metal uses the actual top-eight IDs on the device to select those words. It runs the resident experts alongside the shared branch. Incomplete rows return before accessing packed weights, scales or offsets. The original pre-scales are resident. Each 3-bit affine dot product uses the MLX reduction order and the same BF16 boundaries.
3. Swift reads the same eight IDs and performs ordinary cache accounting and placement. The slot table pins all requested resident experts before evicting anything. Reads can therefore fill other slots while Metal uses the pinned rows. The first layer that needs a prefill warm start uses the existing schedule because warming can change the tables.
4. With a complete hit the first result is final. Otherwise a second map selects only the incomplete experts. While reads are outstanding Swift can construct the next eligible linear-attention graph. After the up reads finish the GPU can start the missing up products. The rest waits for all required data. The down kernel copies completed rows and writes new results at their original router ranks. The unchanged MoE reduction consumes the eight rows in order.

The host still reads 40 router results per token. The improvement comes from moving useful work across those waits and avoiding a separate host-controlled launch for resident products. The timing experiments below measure elapsed host intervals. They cannot measure a physical SSD/GPU overlap percentage.

The optimized path requires the M1 launcher's routing, SSD, Metal and dispatch settings, device inference on a single BF16 token, the exact eight-of-256 MACaQ layout and 8–255 slots per projection. It skips packed-file placement, pending prefetch, incompatible quantization or shapes, and uninitialized cache layouts. The alternate Q3 kernel flag disables it. The original model, arena budget, sampling and precision are unchanged.

## Experiments

Short trials used two 100-token requests after a warmup. Rates are harmonic means. A dedicated timing build recorded 75 interior tokens each, totaling 3,000 layer visits per prompt. Timed runs with logging are excluded from the performance comparison.

| Layer residency | Prose | Code |
|---|---:|---:|
| All eight available | 2,043 | 1,447 |
| One missing | 695 | 905 |
| Two missing | 198 | 442 |
| Three or more missing | 64 | 206 |

In the code sample, 51.8% of layers needed reads. Of those, 86.7% had six or seven experts immediately usable. Across all 3,000 layers, 89.6% of selected expert rows were ready for the first pass on code and 94.6% on prose.

| Trial | tok/s |
|---|---:|
| Preserved dispatch release | 12.62, 12.65, 12.74 |
| Start early, finish the layer immediately | 13.18 |
| Defer completion but issue resident work after receiving IDs and placing slots | 12.97 |
| Defer completion and submit the shared branch separately | 13.36 |
| Defer completion but wait for every read before the missing up projection | 13.34 |
| Defer completion and retain input rotations for reuse | 13.24 |
| **Early combined submission and deferred completion** | **13.48, 13.48, 13.39** |

For the final schedule the call to obtain exact IDs, including outstanding GPU execution, took 32.12 ms/token on prose and 33.26 on code. The earlier dispatch study measured 33.35 and 34.57 ms/token in the same windows. These came from separate instrumented builds and include different work before the wait. The final placement and read-submission intervals were 1.18 and 1.60 ms/token. They exclude the deferred wait, so they cannot be compared directly with the prior placement interval that included I/O completion.

MLX buffer limits of 8 operations / 16 MB, 10 / 12, 12 / 16, 16 / 24 and 20 / 32 gave 13.25, 13.25, 13.35, 13.32 and 13.11 tok/s. The existing 12 / 16 setting stays in place.

Trial data is under `temp/m1` in `residentSweep.log`, `residentSchedule.log` and `residentBuffers.log`. Run `python3 temp/m1/resident_trace.py RS9t` to recompute the miss histograms and timing windows. The numeric trial switches and per-layer logging are absent from the shipped code.

## Parity checks

The standalone masked projection test compared 3,932,160 BF16 output values against MLX at input widths 2,048 and 512. All matched exactly. The engine test compares the composed up, gate, SiLU product and down graph against stock MLX gathers, including different slot orders across projections, a missing individual projection, fully resident and fully missing batches. The tiny streamed fixture checks fallback on unsupported dimensions.

The real checkpoint test took a 162-token input and 128 greedy decode steps. All 248,320 entries of the final prefill vector and each decode vector were finite. The 32,033,280 Float32 values had the same SHA-256 digest with the optimization off, on and in the previous dispatch release, `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87`. The new path ran on 5,119 of 5,120 decode layer visits, including 1,384 partial misses. The initial visit used the warm-start fallback. Both configurations issued 1,384 early up submissions on demand reads. This establishes exact agreement for the tested sequences. It cannot guarantee equality on every context or GPU.

Strict debug and release builds passed. The build system still issued its existing debug MLX bundle warning. The focused runs with the production switch on and off each reported 153 tests across 43 suites, including five optional skips. The checkpoint test was then run separately with its environment gate enabled. Comment and diff checks passed. The repository size script uses committed revisions, so the same limits were also checked against the edited files and their pre-trial versions.

### Unresolved checks

The full parallel run failed. The crash report identified the Gemma 4 attention test in `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity`. MLX rejected a 512-thread group where this device allowed 384. This matches the failure in the dispatch study. The run also reported assertions in LFM2 MoE fixture detection, MXFP4, the MCP catalog, Nemotron-H, app localization and SVD. The LFM2 detection and MXFP4 assertions reproduced separately with resident execution disabled. See `temp/m1/residentAll.log` and `residentOther.log`.

Thread Sanitizer reported 145 race warnings in three GPU tests, including the new two-pass kernel comparison. A control restricted to the two existing tiny streaming tests with the resident switch off reported 143. Both runs passed their test assertions and reported MLX scheduler, allocator and Metal callback activity. These runs cover different numbers of tests. Neither demonstrates race freedom for the combined storage and GPU path. The sanitizer gate remains unresolved. See `temp/m1/residentTSan.log` and `residentTSanControl.log`. The ordinary debug test binary was restored afterward.

## Local reproduction

The following commands summarize the existing comparisons from the server directory.

```bash
python3 temp/m1/compare.py resident
python3 temp/m1/dispatch_summary.py resident
python3 temp/m1/pair.py RFH0 RFH1
python3 temp/m1/pair.py RFL0 RFL1 RFL0b RFL1b
python3 temp/m1/pressure.py RFH0 RFH1 RFL0 RFL1 RFL1b RFL0b
```

To replay the release benchmark, stop other model work and use a fresh prefix. From the engine directory, the following uses the preserved dispatch binaries under `temp/m1/dispatchBase` as the control.

```bash
swift build -c release -Xswiftc -warnings-as-errors
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py replayResident --resident
python3 ../basalt-server/temp/m1/compare.py replayResident
python3 ../basalt-server/temp/m1/dispatch_summary.py replayResident
```

For checkpoint parity, build the ordinary debug tests first. The second command uses two fresh processes and `--skip-build`.

```bash
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i env BASALT_QWEN4_METAL=1 BASALT_QWEN4_SSD=1 BASALT_QWEN4_DISPATCH=1 BASALT_QWEN4_RESIDENT=1 swift test --parallel --filter 'Qwen4|ExpertStreaming|ExpertSlotTable'
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/resident_logits.py
```

Use `BASALT_QWEN4_RESIDENT=0 ./start.sh` from the server directory when stopped to run the prior schedule. The previous optimizations remain active.
