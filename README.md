# basalt-m1

Run [Qwen4-35B-A3B](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) on an **Apple M1 MacBook Pro with 16 GB of unified memory**. The Swift engine streams quantized experts from SSD while Metal executes the experts already in memory. This repo includes the engine, a loopback REST API, and a local streaming chat page with a thinking toggle.

**Measured on the 8-core M1 GPU** — 14.97 tokens/s across two continuous 8,192-token responses. The slowest roughly 1,024-token window was 14.79 tokens/s. A separate short interactive prompt reached 16.5 tokens/s. Sustained 15 tokens/s through 8K is still a target.

## Build and run

The tested toolchain was macOS 27.2.1, Xcode 27.2 with the Metal toolchain, Swift 6.4.2, and Python 3.11. The proxy needs only the Python standard library. Allow about 27 GiB for the Hugging Face checkpoint plus space for dependencies and the build.

```bash
git clone https://github.com/getnamo/basalt-m1.git
cd basalt-m1
./build.sh
./start.sh
```

If Xcode lacks the Metal component, run `xcodebuild -downloadComponent MetalToolchain` first. The build compiles the release executable and places the MLX Metal library beside it. Rebuild after changing the engine. A fresh model download can take longer than the launcher's ten-minute startup timeout. Check `server.log` and retry once the model is cached.

Open [local chat](http://127.0.0.1:8090) and use `./stop.sh` when finished. After the first build you can also double-click **Start Qwen4 Chat.command** and **Stop Qwen4 Chat.command**. The scripts resolve paths relative to this checkout. Stop any previous server using ports 8080 or 8090 first.

The API listens at `http://127.0.0.1:8080/v1`. The proxy on 8090 serves [chat.html](chat.html) and forwards streaming requests. Keep both on loopback. No API key is required. Local process logs are `server.log` and `proxy.log`. Basalt also keeps session logs under `~/.basalt/sessions` by default.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain expert routing in two sentences."}],"enable_thinking":false,"stream":true}'
```

## What changed for M1

The target checkpoint uses 40 layers with 256 routed experts per layer and eight selected per token. The optimizations preserve those eight choices, the original MACaQ weights and the order of the expert reduction. The launcher enables the measured M1 settings. Invoking the upstream CLI directly leaves the tuning flags opt-in.

| Change | Why it helps on M1 | Observed effect |
|---|---|---|
| [Submit independent GPU work early](perf/MEASUREMENTS.md) | Disable ineffective next-layer prediction. Submit attention and shared experts early and limit MLX command buffers to 12 operations or 16 MB. | 7.68 → 11.41 tokens/s on the initial mixed comparison |
| [Defer router synchronization](perf/ROUTING.md) | Build rotations and the following attention graph while the GPU selects the top eight. Read IDs only when slot placement needs them. | 11.32 → 11.82 mixed |
| [Fuse quantized projections](perf/METAL.md) | Use Metal to rotate activations and consume packed 3-bit affine weights directly. Keep expert scales indexed by original ID. | 11.76 → 12.35 mixed |
| [Overlap SSD reads](perf/SSD.md) | Read up-projection weights first. Start that projection while gate and down reads finish. | 12.48 → 12.82 mixed |
| [Reuse graphs and fuse DeltaNet](perf/DISPATCH.md) | Reduce Swift dispatch overhead for shared experts and recurrent layers. | 12.85 → 13.00 mixed |
| [Execute resident experts immediately](perf/RESIDENT.md) | Snapshot slot mappings and compute hits on the GPU. Fill missing ranks after their SSD reads complete. | 13.03 → 13.81 mixed |
| [Group route reads](perf/WINDOW.md) and [rebalance cache slots](perf/ARENA.md) | Fully cache layers 0, 2, 14 and 18. Return their IDs with the next streamed layer. Fuse expansion of the sparse attention mask. | 40 → 36 host reads per eligible token. Combined 8K mean 12.85 → 14.39 tokens/s |
| [Optimize long-context attention](perf/LONG.md) | Compile projections, fuse normalization and rotary operations, skip masked KV reads and widen the resident down projection. | 8K mean 14.35 → 14.80, final window 14.08 → 14.75 |
| [Fuse scoring and selection](perf/INDEX.md) | Score compressed keys, select 512 groups by threshold with stable ties, reuse KV loads across paired heads and redistribute the same cache budget. | Fresh 8K comparison 14.72 → 14.95, requested expert bytes down 4.39% |

Each row uses its own control. Workloads, builds and cache conditions changed between stages. See the [optimization record and Android porting guide](perf/PORTING.md) for the controls, rejected approaches and what to remeasure on another device.

## Memory and performance

The launcher uses automatic cache sizing. With adequate headroom it allocates **5,097 expert rows** (7.015 GB). The fallback uses 4,680 rows or fewer. Each row holds up, gate and down weights for one expert. Startup estimates cannot guarantee future memory pressure. Two later large-cache attempts triggered warnings, so check Activity Monitor and close memory-heavy apps before a long run.

From a stopped server, choose one of these profiles.

| Command | Behavior |
|---|---|
| `./start.sh` | Automatic sizing and the full set of M1 optimizations |
| `BASALT_QWEN4_FULL_LAYERS=balanced ./start.sh` | Cap the adaptive expert allocation at about 6 GiB |
| `QWEN4_EXPERT_CACHE_GB=2 ./start.sh` | Set a smaller explicit expert budget in GiB, bypassing adaptive full-layer placement. Total process memory is higher than this cache budget. |
| `QWEN4_M1_TUNING=0 ./start.sh` | Skip the launcher tuning defaults for comparison. Expert streaming and disk PLE stay enabled. |

The [final routing experiment](perf/READBACK.md) tested up to eight fully resident layers. At equal 4,280-row budgets, reducing host reads from 36 to 34 increased requested expert data by 13% and slowed every measured window. Keeping four full layers won that comparison. Speculative MTP remains off.

### Continuous decode on the larger allocation

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Generated tokens | 8,192 | 8,192 |
| Mean tokens/s | 14.982 | 14.952 |
| Slowest window, tokens/s | 14.787 | 14.812 |
| Final window, tokens/s | 15.010 | 14.940 |
| Peak GPU allocation, GB | 10.626 | 10.626 |
| New system swap-outs | 0 | 0 |

Both runs used a 94-token prompt, seed 42, temperature zero, thinking off and no prompt reuse. The generated UTF-8 text, usage, layer routing summaries and state health matched the control. Separate short runs verified exact logit digests. The 8K checks do not prove every logit matched. See [verification and limitations](perf/INDEX.md#tests-and-limitations) for remaining full-suite and sanitizer failures.

A single 1.918 GB logical weight pass at 68 GB/s would take 28.21 ms/token. The measured mean of roughly 66.8 ms/token corresponds to 28.7 GB/s of logical weight throughput, about 42% of nominal bandwidth. Actual DRAM traffic also includes attention state, intermediate buffers and repeated reads. This estimate does not measure physical bandwidth.

## Development and provenance

- [Qwen4 engine](Sources/BasaltInference/Models/Qwen4/) and [Swift tests](Tests/BasaltTests/Qwen4/)
- [Chat launcher](start.sh), [streaming proxy](proxy.py) and [web UI](chat.html)
- [Offline allocation planner](perf/route_budget.py) and [8K comparison tool](perf/compare_decode.py). See [planner instructions](perf/READBACK.md#reuse-the-search-on-android).
- The historical reports reference the original two-directory workspace, local traces and intermediate binaries. Those artifacts are excluded. The source, calibration counts and aggregate results are included.

```bash
python3 -m unittest perf.test_route_budget
python3 perf/route_budget.py --slots 4680
swift test -j 2 --filter Qwen4
```

Based on [goodmai/basalt at b4c8aa8](https://github.com/goodmai/basalt/tree/b4c8aa854e41433db619f76df77d1f54d232f432). The first commit imports the tested snapshot without upstream workflow automation or MCP configuration. The next commit isolates the engine changes. See the [upstream README](README.upstream.md), [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). The Qwen4 checkpoint is downloaded separately and is subject to its own terms.
