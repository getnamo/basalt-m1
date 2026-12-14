# How much does a CPU routing read cost?

**Keep four full layers on this M1.** Batching two more routing reads increased average latency by 0.55 ms/token on the equal-budget 8K pair. The short sweep reached 32 reads but gave no repeatable speedup. The trial switches, instrumentation and additional layouts are excluded from the launcher and engine. The [earlier large-cache measurements](INDEX.md) remain the best verified launcher results. Sustained 15 tok/s through 8K remains unmet.

## Controlled 8K result

Each release server used the original MACaQ checkpoint, disk PLE, expert streaming and the [same field guide workload](INDEX.md#controlled-workload) with no prompt reuse. A 94-token prompt plus 8,192 generated tokens reached position 8,286. Both layouts used the earlier weighted allocation rule with **4,280 rows, or 5,890,375,680 bytes**, to leave space for context growth. Only the set of full layers and distribution of the remaining rows changed. Timing probes were off. The read counts for this pair follow from the layouts, checked independently on the shorter runs below.

| Measure | Four full layers, frLong4 | Six full layers, frLong6 |
|---|---:|---:|
| Layer indices | 0, 2, 14, 18 | 0, 1, 2, 14, 18, 26 |
| CPU routing reads per eligible token | 36 | 34 |
| Mean decode, tok/s | 13.784 | 13.680 |
| Slowest window, tok/s | 13.587 | 13.492 |
| Last window, tok/s | 13.746 | 13.618 |
| First content, s | 4.73 | 4.74 |
| Total wall time, s | 598.99 | 603.49 |
| Requested expert data, MB/token | 24.926 | 28.168 |
| GPU peak allocation, GB | 9.5020 | 9.5020 |
| Minimum sampled available RAM, GB | 2.2 | 2.3 |
| New system swap-outs | 0 | 0 |

| Approximate context | 1,123 | 2,147 | 3,171 | 4,195 | 5,219 | 6,243 | 7,267 | 8,286 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Four, tok/s | 14.190 | 13.860 | 13.734 | 13.835 | 13.741 | 13.647 | 13.587 | 13.746 |
| Six, tok/s | 14.029 | 13.823 | 13.702 | 13.727 | 13.591 | 13.528 | 13.492 | 13.618 |

The second run requested 26.56 GB more expert data (+13.0%) despite equal logical cache hits (95.59%). It lost 0.75% overall and 0.93% at the end. At 1.918327 GB of logical active weights per token this moves from 26.44 to 26.24 GB/s, or 38.88% to 38.59% of the nominal 68 GB/s. The gap to a single ideal pass rose from 44.34 to 44.89 ms/token. This estimate omits actual memory traffic, attention state and other work. One matched pair cannot bound run-to-run variability.

The [saved comparison](compare_decode.py) checked the request, full response text, usage, layer summaries, logical counters and recurrent state health against each other and the earlier large run. UTF-8 SHA-256 was `87fdb09e7d112feb4d5a862dacb0def943b9ec2e8bfd8e7d2f05522fc49ca8ec`. Both reported one saturated layer, one distribution alert, zero nonfinite states and no degenerate output. Full 8K logit equality was not tested. Completed long trials had normal sampled pressure, nominal thermals and zero new swap-outs.

### Memory boundary

Two initial control attempts at 5,097 rows passed the existing startup threshold but hit a pressure warning after loading. The 350 ms guard interrupted both before a swap-out. The first interruption triggered a libdispatch trap while MLX released a Metal command queue with an outstanding semaphore. Those runs were excluded. Post-load availability was 3.9 GB versus 4.4–4.5 GB in the prior successful large runs. The short comparisons therefore used the 4,680-row fallback. The long pair reserved another 550,502,400 bytes by reducing the allocation by 400 rows. These results do not measure a 5,097-row speed change. The production startup check is unchanged and cannot guarantee safety under a changing workload.

Recheck the saved runs locally from the server directory.

```sh
python3 perf/compare_decode.py temp/m1/frLong4 temp/m1/frLong6
python3 perf/compare_decode.py temp/m1/idx8H temp/m1/frLong4
python3 -m unittest perf.test_route_budget
```

## What the timers measure

For each eligible token the model chooses the real top eight experts in each of 40 layers. A fully resident layer can dispatch all three packed projections indexed by expert ID. Its eight IDs are collected with the next partial layer's IDs for bookkeeping. Consecutive full layers work the same way. The final layer stays partial so it can collect the last packet.

The first timer surrounds the CPU conversion of the IDs, including outstanding GPU work and any deferred full-layer bookkeeping. The second surrounds demand completion, including split projection submission. Neither is pure synchronization overhead. New work can start earlier even when the CPU eventually waits longer. The timers exclude other work and cannot predict the total latency by addition.

### Short release runs on the M1

All configurations used **4,680 physical rows** (6,440,878,080 bytes). Each used a fresh server and the same 94-token prompt followed by 512 greedy tokens. Throughput covers the server decode. The counters cover the first 500 completed steps per layer. Expert MB/token includes prompt reads and excludes model startup. The OS can satisfy some requests from memory.

| Run | Full layers | CPU reads/token | ID time, ms/token | Demand finish, ms/token | Missing experts/token | Expert MB/token | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| frS0, current fallback | 4 | 36 | 22.934 | 7.749 | 13.07 | 25.80 | 14.491 |
| frS1, search | 5 | 35 | 23.457 | 8.398 | 14.12 | 27.43 | 14.336 |
| frS2, weighted | 6 | 34 | 23.266 | 8.829 | 14.85 | 28.44 | 14.550 |
| frS3, search | 8 | 32 | 23.500 | 10.448 | 16.93 | 31.72 | 14.295 |
| frS4, eight with direct packed projection | 8 | 32 | 23.369 | 10.125 | 16.93 | 31.72 | 14.416 |
| frS5, eight with deferred submission | 8 | 32 | 23.333 | 9.957 | 16.93 | 31.72 | 14.382 |
| frS6, weighted | 5 | 35 | 22.162 | 8.364 | 13.99 | 27.18 | 14.475 |
| frS7, current fallback | 4 | 36 | 22.110 | 7.703 | 13.07 | 25.80 | 14.592 |

The four-layer controls bracket 14.55 tok/s. Their combined rate was 14.54. The six-layer trial saved two reads per token but requested 10.2% more data. Moving from four to eight saved 2,000 CPU reads in 500 steps (18,000 to 16,000) but increased demand completion time by about 2.72 ms/token versus the average control. Layer 26 provides a concrete example. In frS0, its ID read took 0.624 ms and layer 27 took 0.486 ms. In frS2, layer 26 stayed on GPU and layer 27 took 1.079 ms. Nearly all of the wait moved one layer later.

The direct projection trial used the resident Metal kernel with the expert ID as the row, bypassing the slot lookup. The scheduling trial let the next graph submit the full-layer expert and shared outputs together with dependent work. At six full layers the separate changes gave 14.452 and 14.345 tok/s. Together they gave 14.514. At four layers together they gave 14.598, within 0.006 tok/s of the second control. These single short trials do not establish a repeatable gain. Logs are in `temp/m1/finalSmallScreen.log` and `temp/m1/finalS6Screen.log`.

All twelve short responses matched the saved request, text, usage, routing summaries, logical cache counts and state health. Each kept pressure normal with no new swap-outs. The original attention, router, quantization, prefill splitting and logical 117-slot tables remained in place. The [earlier speculative trial](WINDOW.md#rejected-schedules) reduced reads further but wasted computation on misses.

## Reuse the search on Android

Run the standard-library [planner](route_budget.py) from the server directory. It uses [aggregate M1 calibration counts](m1_route_costs.json), without weights or generated text. The first command enumerates possible full-layer counts at the larger budget. The second reproduces the searched short layouts. The last two print the weighted long layouts.

```sh
python3 perf/route_budget.py
python3 perf/route_budget.py --slots 4680
python3 perf/route_budget.py --slots 4280 --weighted 4
python3 perf/route_budget.py --slots 4280 --weighted 6
```

For new hardware, supply a JSON file as the first argument. In its `layers` array, give each layer a sorted list of triples of slot count, total missing experts and steps with any miss. Measure or replay the actual eviction policy across independent calibration prompts. Include an entry at the full expert count only where the GPU can route a complete layer directly. Keep the last layer partial. The planner assumes equal row bytes and requires an exact fit. Supply a grid that can sum to the requested slot budget. The M1 grid steps by eight rows and uses a one-row offset for the last layer at 5,097 via `last_5097`.

For each partial width the search scores missed experts plus 0.5 times the count of affected steps. It averages neighboring widths with weights 1, 2, 1 to reduce trace noise. The two outer points serve only as neighbors. A full layer has zero demand cost. Dynamic programming keeps the minimum score for each prefix of layers, total slots and full-layer count. The score is a ranking heuristic. Tune `--batch-cost` to the device's measured per-request latency relative to one extra expert. Always compare the surviving layouts on hardware. The optional `weighted` profile reproduces the earlier [allocation rule](INDEX.md#same-size-cache-adjustment) by promoting layers in a fixed order, recentering the remaining widths and rounding within bounds.

For 5,097 rows, the existing layout and searched five-layer layout predicted 12,605 and 12,512 missed experts across 768 calibration tokens. On a separate 796-token trace the order reversed to 11,381 and 11,561. The eight-layer search predicted 12,372 misses on that second trace. Replaying route IDs is useful for discarding expensive choices, but cannot model the location of the CPU wait or concurrent GPU and storage work.
