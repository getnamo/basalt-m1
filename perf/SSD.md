# SSD reads and expert residency on the 16 GiB M1

## Final release comparison

Overlap improves aggregate mixed decode by **2.70%** at the original cache size. The largest gains are on code, where the SSD has more work. Both builds use the same checkpoint, Metal tuning and CPU routing schedule. The preserved [prior Metal release](METAL.md) is A. The rebuilt release with overlap enabled and the optional secondary cache disabled is B. Fresh servers ran A1, B1, B2, A2 on AC with the same warmup, seed 42 and thinking off. Each run has four 100-token requests. The first pair also has a separate 384-token sample. Rates are total completion tokens divided by the sum of counts divided by server-reported rates.

| Workload | A tok/s | B tok/s |
|---|---:|---:|
| Warm prose | 13.16, 13.10 | 13.41, 13.41 |
| Merge sort | 11.22, 11.23 | 11.74, 11.71 |
| Prose after code | 12.60, 12.55 | 12.90, 12.95 |
| Sampled travel writing | 13.22, 13.19 | 13.38, 13.35 |
| **Eight requests** | **12.48** | **12.82** |
| Separate long sample | 12.18 | 12.41 |

All 11 paired requests including warmups matched on text, usage, reported per-layer routing, cache statistics and state health. No non-finite entries were reported. All thermal and pressure readings were nominal or normal with zero swap-out deltas. Both builds peaked at 9.85 GB of GPU allocation. The four-prompt workload requested 35.49 MB of expert reads per completion token including prefill in each build.

The median and p95 intervals between content chunks fell from 77.3 and 102.8 ms to 76.6 and 96.7 ms. Elapsed time for the eight requests fell from 73.94 to 69.94 s. The first travel request in A took 3.95 s to first content, versus 1.75 s in the repeat, so part of that wall-time change is startup variation.

### Distance to the bandwidth limit

The [checkpoint census](MEASUREMENTS.md) estimates 1.918327 GB of active weights and 6.6454 GFLOP per token. At a nominal 68 GB/s, one ideal pass takes 28.21 ms or 35.45 tok/s. The useful arithmetic alone would take 1.28 ms at the engine's 5.2 TFLOP/s FP16 peak. Neither bound includes decompression, additional memory traffic or waiting for storage. The locally measured 57.83 GB/s copy benchmark would give 33.17 ms per pass.

The default went from 80.12 to 78.02 ms per token, closing 2.11 ms of the previous 51.91 ms gap. That leaves 49.81 ms above the ideal. Logical weight throughput went from 23.94 to 24.59 GB/s, or **35.2% to 36.2%** of the one-pass estimate. Actual DRAM traffic was not measured. Forty router decisions, SSD misses, low-bit processing, GPU submission and other layer dependencies remain. The result cannot be extrapolated to every prompt or power state.

## Which reads can overlap

Every layer still routes to the actual eight experts. A new expert normally needs three projections, each with 384 KiB of 3-bit codes and two 32 KiB BF16 tensors. That is nine ranges totaling 1,344 KiB before any read coalescing. The slot buffers already wrap Metal memory directly. The [previous release](METAL.md) submitted the ranges together and waited for all of them before submitting any dependent matrix multiplication.

The new path uses the existing asynchronous reader and its partial-read handling. It queues the up projection first, immediately queues the other projections, and submits the gate's Hadamard transform when its pre-scale is resident. That transform uses the original expert IDs. After the CPU writes the real slot indices and the up weights arrive, Metal can run the up projection while gate and down reads finish. The rest of the graph is submitted only after all remaining reads complete. The path stays on the existing MLX stream, with no additional host worker. A fully resident step skips the extra submission. The packed-file loader, prefill and ordinary fallback paths keep their original behavior.

### Timing experiments

The instrumented trial used 75 interior decode steps on each of two prompts, or 3,000 layer visits per prompt. On the reference schedule, **68.10% of prose layers and 48.23% of code layers** needed no new weights. The other layers requested 23.91 and 45.78 MB per generated token respectively, averaged over all 75 tokens. The host spent 13.87 and 24.46 ms per token in placement and loading. A further 31.22 and 34.27 ms elapsed in the router call, including pending GPU work.

Moving the host read of router IDs earlier to overlap SSD work with construction of the next graph cut the code placement interval but increased its router wait to 41.0 ms. This reduced throughput. With the up projection separated and gate rotation submitted during the reads, the code router interval instead fell to 30.42 ms. Waiting for the up weights took 13.65 ms per token, submitting that projection took 0.91 ms, and waiting for the other weights took another 7.29 ms. These are host intervals. GPU work and disk service overlap. The timing data cannot establish how many GPU cycles ran during a particular SSD transfer.

| Trial without tracing | Two-prompt aggregate tok/s |
|---|---:|
| Previous release before and after | 11.93, 11.84 |
| Early gate transform only | 12.11 |
| Submit up and gate together while down loads | 12.36 |
| Same plus early gate transform | 12.38, 12.11 |
| Submit up separately plus early gate transform | 12.42 |

The trial explored a separate slot-placement implementation. The final release retains the existing placement policy and bookkeeping, then splits its actual demand requests. See `temp/m1/ssdSweep.log` and `ssdRaw.log`. The trial measurements are for selecting a schedule. Final comparisons use the cleaned release with timing code removed.

## Rejected experiment with unequal primary caches

The arena contains 4,680 complete expert slots across 40 layers, each slot represented in three projection tables. The old layout gives 117 to every layer. A reference trace found a range of roughly 135 to 1,026 missed whole-expert equivalents per layer over the same sequence. A few partially resident projections mean counts rounded to whole experts are approximate.

I collected a separate calibration trace with eight short generations covering recipes, Rust, art, algebra, Chinese travel writing, SQL, plants and electric motors. For each layer, I replayed the observed selections with 92 and 142 slots to estimate how much adding capacity reduced misses. The replay approximates the frequency buckets, recency, warmup and prefill. It ignores fine differences between the three projection tables. The slot distribution uses the logarithm of this measured difference, centered across layers, bounded and rounded to fit the same total budget. Calibration used frequency-ranked initial slots. Actual serving retains sequential startup reads. This reduced traffic and improved the two-prompt rate from 12.41 to 12.67 tok/s with the new schedule. Four held-out prompts also improved, from 12.31 to 12.91 tok/s. However, on 162- and 383-token inputs, the reported routing counts and state summaries diverged despite matching generated text. Changing the capacity can change the overflow partition in prefill and MLX's choice of quantized matrix kernel, which depends on the ratio of assignments to weight rows. A repeat on the previous release and a run with only the overlap change matched. I removed variable primary sizes from the engine. See `temp/m1/ssdPlans.log`, `ssdLongInput.log` and `ssdLongControl.log`.

## Secondary cache experiment

An alternative is to keep all primary slot IDs, capacities, replacement decisions and prefill behavior intact. Each eligible layer has a small FIFO of evicted packed records for each projection. When the primary cache misses, a record in the FIFO can be copied into the same destination slot that the existing loader would fill. The code copies all three ranges, including the BF16 scales and offsets. The GPU reads the same slot arrays and sees the same bytes. A record is removed on reuse. Records are released on drain, including before multi-token prefill. The engine still counts primary misses, while requested bytes exclude restored records.

The calibration trace estimates which layers reuse evictions quickly. The offline script assigns the next spare entry to the layer with the most estimated reuses over the next five FIFO depths. Replay is a heuristic. Measurements use real reads. See `temp/m1/ssdWork/spill.py`. No prompts, routing history or extra checkpoint are read by the launcher.

The startup option `QWEN4_M1_VICTIM_CACHE=1 ./start.sh` selects a total of 240 records, up to **315 MiB of additional host payload** during decode plus bookkeeping and temporary copies. It is **off by default**. The secondary cache is allocated lazily in the phase when the prefill overflow buffers are idle. Its payload ceiling fits within the nominal three-projection overflow reserve. That accounting cannot guarantee that macOS has free physical memory.

| Held-out tests | Previous release | Overlap alone | Overlap + 240 records |
|---|---:|---:|---:|
| Four new 144-token responses, aggregate tok/s | 12.31 | 12.99 | 13.05 |
| Requested expert MB/token including prompt | 39.19 | 39.19 | 35.74 |
| Three longer inputs, 64-token responses, tok/s | 11.92 | 12.43 | 12.44 |
| Requested expert MB/token including prompt | 99.26 | 99.26 | 97.03 |

All responses matched on text, usage, per-layer routing and state summaries for these tests. The long inputs were 98, 162 and 383 tokens. System swap-out deltas on those inputs were 484 MB for the first reference run, 13 MB on its repeat, zero with overlap alone and 123 MB with the secondary cache. Swap activity is system-wide and variable. The speed difference between the two new configurations was below 0.5% on each test. A 96-record cache and a 160-record cache also failed to show reliable speed gains. The extra copies and memory pressure make reduced SSD traffic a separate tradeoff from faster decode. See `temp/m1/ssdVictimPlans.log`, `ssdValid.log` and `pressure.py`.

To disable only the new overlap change and its optional cache, stop the chat and run `BASALT_QWEN4_SSD=0 ./start.sh`. The older Metal and routing settings stay enabled. The unmodified command `./start.sh` uses overlap with the original uniform primary cache. The engine on its own requires explicit opt-in. The additional cache requires the 40-layer, 256-expert, 117-slot layout and matching per-projection record size.

## Verification

* The [prior release](METAL.md) and final version ran three timed CLI iterations of 100 tokens at temperature zero after warmup. Speed rose from 14.055 to 14.318 tok/s, about 40.4% of the nominal weight limit. First token latency averaged 684 and 689 ms. Both reported 8033 MB active memory, with identical printed output. The optimized run refreshed the local hardware profile last. The chat launcher and proxy streamed the correct answer through the final event and EOF with thinking off and on, then stopped.
* Strict release and debug builds passed. The build system issued a debug MLX bundle warning. The focused run with overlap enabled reported 149 tests in 42 suites, with five optional cases skipped. Tiny streamed and resident comparisons include expert indices, full logits and token IDs at different capacities. Dedicated tests cover the FIFO, all packed byte ranges, clear-on-drain behavior and invalid plans.
* The separate gated checkpoint test used three fresh debug processes with the same Metal and routing switches, a 162-token input, and 128 greedy single-token steps. It checked every entry of the final prefill vector and every decode vector for finiteness. The SHA-256 of the resulting **32,033,280 Float32 logits** was `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87` with overlap off, on, and on with the secondary cache. The second process submitted the up projection early 1,384 times. The third did so 1,325 times and restored 348 projections. This is exact agreement on the tested inputs, not proof for all possible contexts. See `temp/m1/ssdParity.log` and `ssdLogits{0,1,2}.log`.
* The full parallel run failed. The crash report identifies `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` dispatching 512 threads with a maximum of 384. There were also MXFP4, app localization, MCP catalog, Nemotron-H and SVD assertions. See `temp/m1/ssdAll.log`. The repository no-new-comments check and `git diff --check` passed.
* The two standalone secondary-cache tests passed under Thread Sanitizer. With the two GPU-backed streaming tests added, all four assertions-based tests passed but the sanitizer failed with 136 reports. The same four tests with SSD overlap disabled passed their assertions and produced 150 reports. Both included MLX scheduling and Metal command handling. The control reproduces races without the new schedule. The concurrency check remains unresolved. See `temp/m1/ssdTSan{CPU,Control}.log` and `ssdTSan.log`.

## Replay on this machine

From the server directory, these commands inspect the saved requests and statistics without loading a model.

```bash
python3 temp/m1/compare.py ssd
python3 temp/m1/ssd_summary.py
python3 temp/m1/pair.py IH0 IVH0 IVH
python3 temp/m1/pair.py IL0 IVL0 IVL
```

For a fresh paired run, stop the chat and other GPU work. From the engine directory, use a new prefix and the preserved prior executables under `temp/m1/metalBase`.

```bash
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py replaySSD --ssd
python3 ../basalt-server/temp/m1/compare.py replaySSD
```

For the three-way logit check, first build ordinary debug tests with `swift test --filter Qwen4VictimsTests`. Use the same reservation with `python3 ../basalt-server/temp/m1/ssd_logits.py`. It uses `--skip-build` and sets the first run's digest as the expected value for the other two.
