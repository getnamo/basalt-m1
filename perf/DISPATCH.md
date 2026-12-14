# Qwen4 GPU dispatch and graph fusion on the 16 GiB M1

## Paired release results

The combined change improved the eight-request average by **1.21%**. These are fresh comparisons to the preserved SSD release, on AC, in A–B–B–A order. Each server started with a 12-token warmup. Each timed request used 100 generated tokens with seed 42 and thinking off. The first pair also ran a separate 384-token sample. The aggregate uses total tokens divided by the sum of completion counts divided by each reported decode rate.

| Workload | SSD release tok/s | With dispatch changes tok/s |
|---|---:|---:|
| Warm prose | 13.39, 13.45 | 13.72, 13.58 |
| Merge sort | 11.70, 11.72 | 11.85, 11.83 |
| Prose after code | 13.03, 12.97 | 13.25, 12.88 |
| Sampled travel writing | 13.44, 13.40 | 13.69, 13.59 |
| **Eight requests** | **12.85** | **13.00** |
| Separate long sample | 12.42 | 12.62 |

Seven of eight timed comparisons improved. One repeated prose response was 0.7% slower, and the 12-token warmups were 0.9% and 5.9% slower. Median time to first content over the timed requests was essentially unchanged at 1.22 s. Median and p95 intervals between content chunks fell from 75.94 and 97.38 ms to 75.48 and 96.09 ms. Total elapsed time for the eight requests fell from 69.82 to 69.02 seconds. The small sample and run variability limit the precision of the speed estimate.

All 11 paired requests including warmups matched exactly on response text, token usage, per-layer routing summaries, expert cache statistics and state health. There were no non-finite state entries. Both builds requested 35.49 MB per completion token of expert reads including prefill, peaked at 9.85 GB reported GPU allocations, and showed normal memory pressure, nominal thermal state and no system swap-outs during the comparison.

### Other workloads

All seven additional paired responses matched on text, token usage, expert routing summaries, cache statistics and state health. Neither process pair incurred system swap-outs. All seven individual decode rates improved.

| Extra release comparison | Prior tok/s | New tok/s |
|---|---:|---:|
| Three inputs of 98, 162 and 383 tokens, 64 generated each | 12.62 | 12.88 |
| Four different questions, including Go code, 144 generated each | 12.99 | 13.22 |
| CLI repeated warm prompt, three 100-token iterations | 14.04 | 14.27 |

The standalone CLI printed byte-identical text and reported 8,033 MB active in both builds. Mean time to first token was 701 and 695 ms. The new CLI rate corresponds to 40.25% of the ideal one-pass rate. The benchmark updated Basalt's local hardware profile with the new run last. This comparison uses the same workload in each pair. Differences between runs on different days can be as large as this change.

The launcher and proxy also passed a streaming check with thinking off and on. Each gave the correct answer, sent the end marker and closed the stream. There were zero reasoning chunks with thinking off and 21 with it on. Both isolated services were stopped after the check.

## Distance from peak

At the [checkpoint estimate](MEASUREMENTS.md) of 1.918327 GB of logical active weights per token, the effective rate increased from **24.65 to 24.94 GB/s**, or **36.24% to 36.68%** of 68 GB/s. This is derived from throughput. It does not measure DRAM traffic. A single ideal pass takes 28.21 ms or 35.45 tok/s. At the measured 57.83 GB/s copy rate it would take 33.17 ms. The useful 6.6454 GFLOP/token alone would take 1.28 ms at a nominal 5.2 TFLOP/s FP16 peak. That estimate omits low-bit unpacking, reductions and data movement.

The mixed workload fell from 77.83 to 76.91 ms/token, saving 0.93 ms or about 1.9% of the prior gap to the ideal. The remaining 48.70 ms includes storage waits, extra memory traffic, small GPU kernels, dependencies and submission overhead. Removing CPU graph construction alone cannot recover all that time.

## Changes to single-token decode

The [SSD overlap release](SSD.md) already schedules attention and the router early. The new setting preserves those boundaries. It changes three parts of the critical path.

- MLX reuses a graph for the shared expert and another for the 30 linear-attention layers. Each call supplies the current layer's packed weights, scales, offsets and input tensors. The DeltaNet graph also takes the previous convolution and FP32 recurrent states and returns both new states. Swift still updates the cache offset and rewind checkpoints.
- Two Metal kernels replace five operations on the eligible linear-attention path. One computes the four-tap depthwise convolution, SiLU, next history and both scaled query and key normalizations. The other combines gated RMS normalization with the 64-element pre-scaled Hadamard transform for the output projection. The kernels retain the intermediate BF16 rounding steps and reduction order. MLX still performs the recurrence and the 4-bit affine matrix multiplies.
- The shared expert, its gate and the independent up and gate rotations now share one asynchronous evaluation. Both rotations use original expert IDs and resident scales. The down rotation depends on the expert results and stays out of the batch. The engine waits for the actual IDs before placing weights, updates the slot lists in router order and waits for the required reads before each dependent projection. It also skips a redundant explicit evaluation of already submitted IDs when prediction is off. MLX's array conversion still waits for the values.

On this checkpoint the batch saves one explicit asynchronous submission per eligible layer, plus another on misses that formerly submitted the gate rotation separately. That is about 53 fewer calls per prose token and 61 per code token at the [observed layer miss rates](ROUTING.md). MLX can split submissions internally. These counts are estimates of Swift calls, not measured Metal command buffers. The two fusions together remove 90 individual kernel launches per full eligible token relative to the five separate operations.

The fast graphs require GPU inference, batch one, one position, BF16 inputs, compatible 4-bit affine MACaQ projections and the checkpoint's specific dimensions. The DeltaNet graph requires initialized BF16 convolution and FP32 recurrent caches, sigmoid gating and no mask or probe. Unsupported cases use the existing implementations. The changes leave the model files, 6 GiB arena, expert count and sampling unchanged.

## Where the time goes

A separate instrumented build measured 75 interior steps, or 3,000 layer visits per column. Times are elapsed host intervals in milliseconds per generated token. The shared and routed columns of the raw logs are combined here because batching moves work between them.

| Host interval | Prose before | Prose after | Code before | Code after |
|---|---:|---:|---:|---:|
| Schedule router result | 2.13 | 2.15 | 2.12 | 2.13 |
| Prepare shared and routed work | 7.02 | 5.65 | 7.05 | 5.69 |
| Prepare following work | 4.49 | 2.67 | 4.48 | 2.79 |
| Obtain exact IDs, including GPU wait | 30.64 | 33.35 | 31.05 | 34.57 |
| Placement and demand I/O | 13.45 | 13.37 | 22.97 | 22.79 |
| Submit routed output | 2.88 | 2.78 | 2.77 | 2.70 |

Graph preparation shrank by 3.19 ms on prose and 3.05 ms on code. The CPU reached the router wait earlier and spent an extra 2.71 and 3.52 ms there. Most of that preparation had overlapped GPU execution. The intervals exclude parts of the token such as the vocabulary projection. They do not isolate CPU overhead, GPU execution time or physical SSD service time. Removing early attention submission moved work into router scheduling, which rose to 10.70 and 10.43 ms, and reduced the two-prompt rate from 12.63 to 12.48 tok/s. There are still 40 exact host routing decisions per token. Skipping them safely would require handling resident expert selection on the device and ensuring misses cannot read stale or overwritten slots. The [previous GPU lookup trial](ROUTING.md) had to wait for discarded work on misses, which slowed code generation. A future implementation could split resident and missing expert projections and retain the original reduction order. It would need to show that the additional launches and partial outputs cost less than the wait saved.

In a separate synthetic benchmark, the five operations over 30 independent calls took a median 2.122 ms with the original path, 1.283 ms with graph reuse and 0.657 ms with both fusions. Graph construction alone took 1.011, 0.218 and 0.118 ms. Across 384 random cases at six activation scales, all five intermediate results matched bit for bit. The timing excludes projections, recurrent updates, routing and storage.

### Trials

Short trials use the harmonic mean of the 100-token prose and code requests. The prior executable ran at 12.27 and 12.57 tok/s, compiling DeltaNet alone gave 12.49, adding its Metal fusions gave 12.65, and adding shared graph reuse gave 12.69 and 12.65. Including batching gave 12.64 and 12.65. Batching reduced explicit submissions with no clear independent speedup. The final comparison above measures the combined change.

The command-buffer sweep tested MLX operation and MB limits in pairs. The 6/8, 8/16, 16/24, 24/32 and 48/64 pairs gave 12.22, 12.61, 12.66, 12.52 and 11.97 tok/s. The existing 12/16 setting gave 12.38 on the sweep and 12.64–12.65 in earlier runs. No middle setting consistently beat 12/16. See `temp/m1/dispatchTrace.log`, `dispatchSweep.log`, `dispatchBuffers.log` and `kernels/delta.log` for the trial results.

## Verification and replay

The release and debug builds passed with Swift warnings treated as errors. The debug build system still emitted its existing MLX bundle warning. The focused runs with dispatch enabled and disabled each reported 152 tests in 42 suites and no failures, including five optional skips. The ordinary debug test binary was rebuilt after the sanitizer runs. The real checkpoint test was then run separately. Synthetic tests compare intermediate BF16 bit patterns, changed shared expert parameters, FP32 recurrent state, rewind and replay. The existing tiny streamed fixture compares full logits, tokens and routes across slot capacities. The repository comment and diff checks passed. The repository size script compares committed revisions, so a separate run also checked the modified files against the saved pre-trial sources.

The checkpoint test used two fresh debug processes, a 162-token input and 128 greedy decode steps. It checked the final prefill vector and all 128 decode vectors for finite values. With dispatch disabled and enabled, the **32,033,280 Float32 values** matched the previous release's SHA-256 digest `584de2a61dd41dd516b14769f85de293154a63d8b141fbb661c458682d6e6a87`. Each run used the deferred router for all 40 layers and counted 1,384 split submissions. This establishes exact agreement for the tested sequences. It cannot guarantee every prompt or hardware configuration.

The full parallel suite failed. The crash report identifies `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` issuing a 512-thread group where the maximum was 384. The same failure occurred in the prior SSD run. This run also reported assertions in the MCP catalog, Nemotron-H, Inkling DSpark and SVD tests. See `temp/m1/dispatchAll.log`.

Thread Sanitizer reported **172 warnings with dispatch enabled and 176 with it disabled**. All eight focused GPU tests passed their assertions in each run. Reports included MLX scheduler, allocator and Metal command-buffer callback accesses in both runs. The environment switch disables the production fast path. The direct kernel tests still exercise the kernels in both configurations. These runs do not prove race freedom or isolate every warning. The sanitizer gate remains unresolved. See `temp/m1/dispatchTSan.log` and `dispatchTSanControl.log`.

### Reproduce locally

With the chat stopped, the following commands from the server directory summarize saved runs. The scripts check request and response equality. The dispatch summary additionally checks exact cache statistics and state summaries.

```bash
python3 temp/m1/compare.py dispatch
python3 temp/m1/dispatch_summary.py
python3 temp/m1/pair.py DFL0 DFL1
python3 temp/m1/pair.py DFH0 DFH1
```

For a fresh release comparison, use a new prefix and the preserved executables under `temp/m1/ssdBase`. Run the following from the engine directory with no other GPU work. The two builds use the same model shards and MLX buffer settings. Only the launcher opts into dispatch by default. Use `BASALT_QWEN4_DISPATCH=0 ./start.sh` from the server directory to disable it.

```bash
swift build -c release -Xswiftc -warnings-as-errors
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/abba.py replayDispatch --dispatch
python3 ../basalt-server/temp/m1/compare.py replayDispatch
python3 ../basalt-server/temp/m1/dispatch_summary.py replayDispatch
```

To repeat the logit comparison from the engine directory, build ordinary debug tests first. The second command uses `--skip-build`, so it needs the non-sanitized test binary.

```bash
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i env BASALT_QWEN4_METAL=1 BASALT_QWEN4_SSD=1 BASALT_QWEN4_DISPATCH=1 swift test --parallel --filter 'Qwen4|ExpertStreaming|ExpertSlotTable'
AGENT_NAME=codex swift .claude/skills/agent-bus/bus.swift run --claim qwen4-measurement -- caffeinate -i python3 ../basalt-server/temp/m1/dispatch_logits.py
```
