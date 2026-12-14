# Qwen4 index selection, attention reuse and the 15 tok/s threshold

The launcher averaged **14.97 tok/s** over two 8,192-token responses and finished at **15.01 and 14.94 tok/s**. The slowest measured windows were 14.79 and 14.81. Sustained 15 across every window remains unverified. A separate experimental schedule passed 15 on average but finished below it. See the [optimization record and Android guide](PORTING.md) for earlier steps.

## Final launcher comparison

| Measure | Fresh control | New run 1 | New run 2 |
|---|---:|---:|---:|
| Saved run | idx8Control | idx8G | idx8H |
| Mean decode, tok/s | 14.721 | 14.982 | 14.952 |
| Last window, tok/s | 14.686 | 15.010 | 14.940 |
| Slowest window, tok/s | 14.523 | 14.787 | 14.812 |
| Mean latency, ms | 67.93 | 66.75 | 66.88 |
| Last window latency, ms | 68.09 | 66.62 | 66.93 |
| First content, s | 4.20 | 4.25 | 4.21 |
| Total time, s | 560.59 | 550.91 | 552.01 |
| Peak GPU allocation, GB | 10.62630 | 10.62636 | 10.62630 |
| Expert reads, MB/token | 13.887 | 13.278 | 13.278 |
| Logical throughput, GB/s | 28.24 | 28.74 | 28.68 |
| Share of nominal bandwidth | 41.53% | 42.27% | 42.18% |
| System swap-out increase | 0 | 0 | 0 |

| End context | 1,123 | 2,147 | 3,171 | 4,195 | 5,219 | 6,243 | 7,267 | 8,286 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 15.063 | 14.914 | 14.641 | 14.646 | 14.693 | 14.679 | 14.523 | 14.686 |
| New run 1 | 15.131 | 15.059 | 14.976 | 15.058 | 15.005 | 14.916 | 14.787 | 15.010 |
| New run 2 | 15.068 | 14.962 | 14.932 | 15.058 | 14.969 | 14.948 | 14.812 | 14.940 |

The final release ran with three switches on, then off for the control. All three runs automatically qualified for 5,097 physical expert rows. Run 1 monitored pressure and swap via subprocesses. Run 2 and the adjacent control sampled the same counters directly every 350 ms. The latter pair saved 1.05 ms/token on average and 1.16 ms in the last window. Peak allocation differed by 4,228 bytes. The last window still needed 0.27 ms/token to reach 15 in run 2. The slowest window needed 0.85–0.96 ms across the two runs. They both slowed most near 7K, where expert traffic rose to 14.47 MB/token compared with 12.42 in the last window.

### Same-size cache adjustment

The physical arena still holds exactly 7,014,776,832 bytes. Layers 0, 2, 14 and 18 remain fully resident. The previous calibration ranked layers by the change in misses between 92 and 142 rows. We amplified deviations from the original uniform width by 1.9, recentered the streamed layers to fit the same total, bounded them at 64–180 rows and rounded to integers. The selected plan actually spans 64–169. It retains the existing physical-to-logical mapping, 117-row logical prefill boundaries, admission margin and smaller fallback. The calibration and held-out traces predate the 8K request. Estimated misses on those traces fell from 13,012 to 12,605 and 11,847 to 11,381. The replay is approximate.

Across the real generation, requested bytes fell from 113,764,073,472 to 108,773,769,216, down 4.39%. The immediate-accounting attention-only result and the two weighted runs differed by less than 0.3% in mean throughput. We retained the weighted plan for the reduction in reads. In an A–B–B–A comparison with four 100-token prompts after a 12-token warmup per server, weighted placement reduced 29.38 to 28.91 MB/token and changed 14.314 to 14.356 tok/s. All 20 responses including warmups matched the existing text, usage, routing and state checks. Storage traffic increased slightly for the sampled travel prompt. The aggregate timing difference is small.

## Controlled workload

We kept the 94-token field guide prompt and generated 8,192 tokens continuously to reach 8,286 total positions. Each trial started a fresh release server on AC with the original MACaQ checkpoint, streaming experts, disk PLE, no prefix reuse, temperature zero, seed 42 and thinking off. The control is the [previous attention release](LONG.md). It was measured earlier on the same machine. The comparisons include run-to-run variation.

The server reports the mean decode rate. Estimates for roughly 1,024-token windows use changes in the first layer's cumulative routing count divided by eight and timestamps every 1,024 nonempty content chunks. The stream carried 8,189 such chunks. The server can be several tokens ahead of the client. Differences of a few hundredths of a token per second are too small to establish a reliable advantage. The sustained target requires each window to clear 15 tok/s.

| Trial | Expert rows | Mean tok/s | Slowest window | Last window | Peak GPU GB | Expert MB/token |
|---|---:|---:|---:|---:|---:|---:|
| Prior release, long8New | 5,097 | 14.805 | 14.560 | 14.749 | 10.6263 | 13.887 |
| Scoring and selection only, idx8A | 4,680 | 14.260 | 14.090 | 14.212 | 10.0525 | 18.956 |
| All attention changes and deferred accounting, idx8D | 5,097 | 15.016 | 14.797 | 14.962 | 10.6264 | 13.887 |
| All attention changes, normal accounting, idx8E | 5,097 | 14.994 | 14.792 | 14.988 | 10.6263 | 13.887 |

| End context | 1,123 | 2,147 | 3,171 | 4,195 | 5,219 | 6,243 | 7,267 | 8,286 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long8New | 15.116 | 14.960 | 14.785 | 14.837 | 14.809 | 14.698 | 14.560 | 14.749 |
| idx8A | 14.698 | 14.360 | 14.189 | 14.222 | 14.199 | 14.186 | 14.090 | 14.212 |
| idx8D | 15.324 | 15.113 | 15.033 | 15.080 | 15.012 | 14.949 | 14.797 | 14.962 |
| idx8E | 15.232 | 15.066 | 14.983 | 15.080 | 15.028 | 14.863 | 14.792 | 14.988 |

At 5,097 rows with the original schedule, attention changes improved mean latency from 67.55 to 66.69 ms and the final window from 67.80 to 66.72 ms. This saved 0.85 and 1.08 ms respectively. Time to first content increased from 4.23 to 4.38 s. Total wall time fell from 557.48 to 550.61 s. The server's median and p95 token intervals fell from 66.64 and 79.12 ms to 65.68 and 78.31 ms. The estimated one-pass rate rose from 28.40 to 28.76 GB/s, or 41.76% to 42.30% of the nominal 68 GB/s. This calculation uses 1.918327 GB of active weights per token and omits extra memory traffic.

### How the indexer works

The original decode graph cast every compressed key to FP32, multiplied four 128-element queries against them, applied ReLU and summed across heads, then scaled, sorted and expanded 512 groups into a Boolean mask. The M1 path uses two GPU dispatches.

1. Each SIMD group reads eight BF16 keys and the four queries. Metal SIMD matrix operations accumulate the dot products in FP32. The kernel applies ReLU, sums heads in the reference order, and multiplies by the same scale. Clamping the last partial tile protects its reads. Only real rows write scores.
2. A 256-thread group finds the threshold for the largest 512 nonnegative scores by comparing successive bits. It stops early when exactly 512 qualify. At a tied threshold a prefix sum ranks equal scores in original index order. The high and low halves of each counter hold greater-than and equal counts. Invalid lanes rank below all real scores. The kernel writes four positions per complete group and includes the incomplete tail. No full ordering is needed.

Every fourth step, a separate kernel pools the three previous keys with the incoming one, normalizes and rotates the group using the first position's angle. It preserves BF16 boundaries and positive zero after a zero mean. The existing cache still checkpoints the compressed keys and tails for rewind. Unsupported shapes use the original graph.

The attention pass processes two query heads that share a KV head. It reads each selected key and value once for the pair. At 2,052–4,095 positions, 32 stripes retain FP32 partials to match MLX's single-pass reduction. From 4,096 through 16,384, 64 stripes retain BF16 partials. Both occupy the same partial buffer size. The final fold preserves the previous order. The specialized paths target Apple M1 and this MLX version. Custom MLX block counts disable them.

### Isolated measurements

All times below cover ten operations. The measurements include submission and evaluation of the standalone graph. They overlap other work in the running model and cannot be added to predict end-to-end time.

| Operation | Before, ms | After, ms |
|---|---:|---:|
| Indexer score at 8,192 positions | 1.13 | 0.45 |
| Sort and expand at 8,192 | 0.52 | 0.28 |
| Both together at 8,192 | 1.44 | 0.48 |
| Both together at 8,286 | 2.28 | 0.48 |
| Compress ten index groups | 0.89 | 0.27 |
| Attention at 3,000, stock versus paired | 2.07 | 1.51 |
| Attention at 8,192, one versus two heads per SIMD group | 1.60 | 1.47 |

The sort cost climbed once the group count exceeded 2,048. Threshold selection avoids that change in sort strategy. The source-integrated kernels matched 33,025,024 FP32 scores and 264,243,188 mask positions in random and tied cases across every context length from 2,052 through 16,384. The paired attention sweep matched 4,096 BF16 entries at each of the same 14,333 lengths. Compression initially disagreed on signed zeros. With the corrected zero handling, both the 2,560 standard cases and 5,120 cases with varied magnitudes passed.

### Routing and memory

The delayed-accounting trial placed real rows and submitted reads immediately, then recorded the three logical projection tables just before the next CPU route read. It saved 0.10 ms on average and cost 0.12 ms near 8K compared with immediate accounting. It left 36 host reads per eligible token. The variation exceeded the evidence of a gain, so the engine keeps immediate accounting. In 512-token tests, two 14-operation submissions gave 14.935 and 14.925 versus 14.977 and 15.124 at 12 operations, with delayed accounting enabled. The original 12-operation and 16 MB limits remain.

The scoring-only trial saw 10.68 GB available at startup and automatically used the smaller plan. It requested 41.52 GB more data over the full response than the larger plan. Its timing cannot isolate the kernel speedup. The launcher continues to use the original headroom test. During the matched trials, pressure was normal, thermals nominal and the monitor recorded no new system swap-outs. These observations apply to the measured runs. Other applications and different prompt lengths change the available budget.

## Verification and reproduction

The 8K release comparisons matched on request, UTF-8 output, usage, layer-level routing summaries, logical cache counters and recurrent state health. The output SHA-256 was `87fdb09e7d112feb4d5a862dacb0def943b9ec2e8bfd8e7d2f05522fc49ca8ec`. No request reused prompt tokens. The engine reported compute-bound execution, 95.59% logical cache hits, one layer with a distribution alert and one saturated state in both builds. It reported zero nonfinite states and no degenerate outputs. This compares the complete generated text and summary telemetry. It does not establish bit equality of every logit over 8K.

The launcher enables `BASALT_QWEN4_INDEX`, `BASALT_QWEN4_PAIR_HEADS` and `BASALT_QWEN4_WEIGHTED`. All remain opt-in for the engine alone. To restore the previous launcher profile with the services stopped, use the following command.

```sh
BASALT_QWEN4_INDEX=0 BASALT_QWEN4_PAIR_HEADS=0 BASALT_QWEN4_WEIGHTED=0 ./start.sh
```

From the server directory, recheck the saved comparisons with the [standard library analysis script](compare_decode.py).

```sh
python3 perf/compare_decode.py temp/m1/idx8Control temp/m1/idx8H
python3 perf/compare_decode.py temp/m1/long8New temp/m1/idx8G
```

The following local replay requires the cached checkpoint, the release build, the saved benchmark harness and unused labels. Run from the engine directory with no other GPU workloads. The harness skips a comparison before the prompt if the startup estimate cannot support the high cache size.

```sh
D=../basalt-server/temp/m1
AGENT_NAME=codex "$D/indexWork/bus" run --claim qwen4-measurement -- caffeinate -i python3 "$D/idxnative.py" replayNew,sustain,long8New,11,BASALT_QWEN4_WEIGHTED=1,PAIR_LARGE=1 replayControl,sustain,long8New,00,BASALT_QWEN4_WEIGHTED=0,PAIR_LARGE=1
```

Local evidence includes `idxRank.log`, `idxVerified.log`, `idxHeadCheck.log`, `idxShort.log`, `idxPool2.log`, `idxPool3.log`, `idxcurve.log`, `idxSweep.log`, `idxMixed.log` and the saved response, stats and frontier snapshots in `temp/m1`.

### Tests and limitations

Strict debug and release builds passed with warnings treated as errors. The Qwen4, expert streaming and slot table filter passed 157 tests with five optional skips across 45 suites. This includes the indexer and cache tests, complete attention outputs through the 8K boundary and a five-token rewind. The launcher smoke check retrieved the page, streamed the correct answer with thinking on and off, received the completion marker and EOF, then stopped the isolated proxy and server. The Swift complexity, comment, shell syntax and diff checks passed.

Two independent debug comparisons used the real checkpoint. Each hashed all 248,320 float32 vocabulary entries immediately after prefill and after each greedy step. The 32-step comparison matched all 8,194,560 values with four fully resident layers at the smaller balanced budget. This made 1,152 CPU reads for 1,280 layer visits. The 162-token prompt plus 128 steps matched all 32,033,280 values with the 2 GiB test arena and 40 CPU reads per token. These short checks exercise compression. They do not reach sparse selection or the high-budget row redistribution. The synthetic comparisons and the 8K release responses cover those paths. These tests recorded normal pressure and no new swap-outs. The [previous study](LONG.md) describes why the debug tests use smaller budgets.

The full repository run failed. The macOS crash report identifies `NVFP4OddGroupAuditTests.gemma4TemplateCombinationsParity` requesting 512 threads on a kernel with a limit of 384. The data valuation and spectral SVD suites also reported failed assertions. The full Thread Sanitizer run reported MLX scheduler and allocator races. The seven focused attention and arena tests passed their assertions under the sanitizer, which exited unsuccessfully after eight race warnings in the MLX scheduler, allocator and Metal command-buffer callbacks. Those remain unresolved. Local logs include `idxFinal.log`, `idxShortParity.log`, `idxCompactParity.log`, `idxSmoke.log`, `idxAll.log`, `idxSan.log` and `idxSanFocus.log`.
