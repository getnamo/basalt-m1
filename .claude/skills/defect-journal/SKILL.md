---
name: defect-journal
description: Audit/fix defect journal and anti-recurrence protocol for basalt using jj and Swift CLI (`scripts/defect_journal.swift`). Records verified bugs/fixes into gitignored `.basalt/defect-journal.jsonl` (never committed), enforces engineering rules `DJ-1`..`DJ-18` with Swift 6.4 examples, and provides executable checklists for spec review, code/PR review, post-model Gate C checks, and test-method audits. Use when running audits, fixing regressions, reviewing specs or PRs, validating real models, or auditing tests.
---

# Defect Journal & Anti-Recurrence Protocol (`jj` + Swift CLI)

Use this skill during every defect hunt, regression fix, specification review, PR review, real-model Gate C check, and test-method audit.

The skill, `CONTRIBUTING.md` rules, `.gitignore` exclusions, and `scripts/defect_journal.swift` live in git. The recorded journal `.basalt/defect-journal.jsonl` stays **strictly local and gitignored** (never committed or pushed).

---

## 1. Mandatory `jj` Workflow

All audit, fix, and consolidation work MUST run through Jujutsu (`jj`) rather than raw `git checkout` or manual patch files:

1. **Isolate work per domain/round:**
   ```bash
   jj workspace add /Users/alexeiboklag/projects/mlx-audit-rN --name audit-rN -r main@origin
   ```
2. **Remember `jj` leaves `git HEAD` detached at `main@origin` inside workspaces:**
   Always run `swift scripts/defect_journal.swift scan --vcs jj --base main@origin` (and explicit file-based `lizard` / comment scans against the `jj` working copy `@`) rather than assuming `git diff origin/main...HEAD` sees `@`.
3. **Log every real bug before consolidating:**
   Verify `.basalt/defect-journal.jsonl` is gitignored, record the root cause and prevention rule into `.basalt/defect-journal.jsonl`, then consolidate workspace commits via `jj new <sha...>`, resolve seams cleanly, remove worker `.build/` directories before Release builds, flatten with `jj restore` + `jj abandon`, push with `jj bookmark set ... && jj git push --bookmark ...`, and confirm `jj status` shows zero `.basalt/` entries.
4. **Update this skill & checklists after every consolidated audit PR:**
   After merging each consolidated audit/wave PR, distill newly discovered bug classes into `.claude/skills/defect-journal/SKILL.md`, its mirror `.agents/skills/defect-journal/SKILL.md`, `scripts/defect_journal.swift` (checklists, rules, and static detectors), and `CONTRIBUTING.md` before launching the next wave so future agents do not repeat the same mistakes.

---

## 2. Swift Protocol CLI (`scripts/defect_journal.swift`)

Every stage of the engineering lifecycle calls the same executable Swift protocol:

```bash
chmod +x scripts/defect_journal.swift scripts/defect_journal_test.swift

# 1. Verify the local journal is untracked and gitignored (fail closed before logging)
swift scripts/defect_journal.swift verify-gitignore

# 2. Checklists per stage (or `all`; pass `--json` for machine parsing)
swift scripts/defect_journal.swift checklist --stage spec-review
swift scripts/defect_journal.swift checklist --stage code-review
swift scripts/defect_journal.swift checklist --stage post-model
swift scripts/defect_journal.swift checklist --stage test-methods
swift scripts/defect_journal.swift checklist --stage all

# 3. Inspect anti-recurrence rules (`DJ-1`..`DJ-18`)
swift scripts/defect_journal.swift rules
swift scripts/defect_journal.swift rules --id DJ-2 --json

# 4. Static anti-pattern scan over current jj diff (or explicit `--files ...`)
swift scripts/defect_journal.swift scan --vcs jj --base main@origin
swift scripts/defect_journal.swift scan --files Sources/BasaltInference/Adapters/OFTLinear.swift

# 5. Append an observed defect/fix entry to the gitignored local journal
swift scripts/defect_journal.swift record \
  --stage audit \
  --rule DJ-2 \
  --severity p1 \
  --title "Non-affine QuantizedLinear subclasses dropped bias and globalScale" \
  --files "Sources/BasaltInference/Adapters/OFTLinear.swift,Sources/BasaltInference/Adapters/PHMLinear.swift" \
  --problem "Branched if linear.mode == .affine omitted bias/globalScale in else branch for MXFP4" \
  --fix "Replaced branch with unconditional super.init(..., bias: linear.bias, ..., globalScale: linear.globalScale)" \
  --root-cause "Parallel workers copied a template tested only on affine layers without bias" \
  --prevention "Call shared BasisLayerSupport helpers and include biased MXFP4/NVFP4 cases in tests"

# 6. Render journal summary (`markdown` table or `json`)
swift scripts/defect_journal.swift report --format markdown
swift scripts/defect_journal.swift report --stage audit --rule DJ-1 --format json
```

---

## 3. Anti-Recurrence Rules (`DJ-1`..`DJ-18`) with Swift Examples

*(Remember `CONTRIBUTING.md`: production Swift files and Swift scripts contain zero `//`, `///`, or `/* */` comments.)*

### `DJ-1` — Combinatorial Format / Bias / Scale / Source-Precision Matrix
Parallel implementations frequently test only the default happy path (`affine:4:64`, `bias == nil`, `scale == 1.0`, `BF16 -> affine`). Every adapter, quantizer, and converter path must preserve `(mode, bias, globalScale, directGlobalScale, scale != 1.0, precision == .source)` — including biased `.mxfp8` `QuantizedLinear` in `resolveBase` (never falling through to dense `Linear` on packed `uint32` weights) — and re-freeze `Quantized`, `NF4Linear`, and `NF4SwitchLinear` (neither NF4 type conforms to `Quantized`) via `reFreezeQuantizedModules(in: model)` after `model.unfreeze()`.

**Avoid:**
```swift
if let q = MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode) {
    saveRaw(q, globalScale: nil)
}
```
```swift
model.unfreeze()
for (_, module) in model.namedModules() where module is Quantized { module.freeze(recursive: false) }
```

**Do:**
```swift
let encoded = WeightConverter.encodeQuantizedTarget(
    mergedWeight,
    target: target,
    packed: packed,
    base: base
)
```
```swift
model.unfreeze()
reFreezeQuantizedModules(in: model)
```

### `DJ-2` — Single Shared Helper & Bidirectional Key/Format Resolution
Copy-pasted `if linear.mode == .affine` branches, duplicate `"language_model."` prefix stripping without insertion, unverified `config.json` keys (e.g., checking nonexistent `"qtip"`, `"static_w4a8"`, `"nf4_quantization"` instead of native loader keys `"qtip_quantization"`, `"qat_static_activations"`, `"quantization_config"`), and stale `lora?.legacy` converter paths diverge silently across waves. Extract one shared helper and verify every `config.json` key against the native loader that writes/reads it.

**Avoid:**
```swift
if linear.mode == .affine {
    super.init(weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: .affine)
} else {
    super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
}
```

**Do:**
```swift
super.init(
    weight: linear.weight,
    bias: linear.bias,
    scales: linear.scales,
    biases: linear.biases,
    groupSize: linear.groupSize,
    bits: linear.bits,
    mode: linear.mode,
    globalScale: linear.globalScale
)
```

### `DJ-3` — MLX-Swift, Foundation & SwiftNIO Runtime Contracts
Compiler checks alone do not catch `@ParameterInfo` mutation traps, zero-row DoRA `NaN`s, `CustomKernel` eval-mode `SIGTRAP`, unresolved Hugging Face snapshot symlinks, or `NIOAsyncWriter` `deinit` crashes.

**Avoid:**
```swift
let layer = StaticW4A8Linear(weight: linear.weight, bias: nil, scales: linear.scales, biases: linear.biases, actScales: actScales, groupSize: linear.groupSize, bits: linear.bits)
layer.bias = linear.bias
```
```swift
let attrs = try FileManager.default.attributesOfItem(atPath: shardURL.path)
```

**Do:**
```swift
let base = QuantizedLinear(
    weight: linear.weight,
    bias: linear.bias,
    scales: linear.scales,
    biases: linear.biases,
    groupSize: linear.groupSize,
    bits: linear.bits,
    mode: linear.mode,
    globalScale: linear.globalScale
)
let layer = StaticW4A8Linear(replacing: base, actScales: actScales)
```
```swift
let resolvedURL = shardURL.resolvingSymlinksInPath()
let attrs = try FileManager.default.attributesOfItem(atPath: resolvedURL.path)
```

Also enforce:
- `stopGradient(sqrt(maximum(normSq, Float(1e-16))))` in DoRA magnitude scaling.
- `root.train(true)` with `defer { root.train(wasTraining) }` around differentiable `CustomKernel` distill/training steps.
- Use `BasaltHTTPServer.http1()` (`SafeHTTP1ChildChannel`) instead of raw NIO async writer channels.
- Forward `InjectedBiasLoader.installIfPresent(in:model:)` across every native loader (`StaticW4A8`, `MACaQ`, `BasisTransform`, `QTIP`, `NF4`, `ExpertStreaming`).
- Use `FlintModel.applyLeafModuleUpdates` / `quantizeModulesMatchingPackedWeights` instead of partial-layer `MLXNN.quantize(model:filter:)` on heterogeneous dense+MoE models (omitting layer 0 produces non-contiguous dictionary keys in `ModuleChildren.unflattened` and traps `UpdateError.unexpectedStructure(key: "layers")`).

### `DJ-4` — End-to-End Surface Wiring & Conflict Matrices (`#546`)
Never hardcode option defaults in one entrypoint (e.g., `.lora(rank: rank, scale: 20.0)` in distributed training or ignoring `--adapter-scale`/`--basis-seed` on VeRA). Every option must wire cleanly through `CLI -> Compose -> REST -> MCP -> Config -> Engine/Trainer` and test explicit mutual-exclusion errors.

**Avoid:**
```swift
let template = AdapterTemplate.lora(rank: rank, scale: 20.0)
```

**Do:**
```swift
let resolvedScale = try adapter.resolvedLoRAScale(rank: rank)
let req = try distributed.buildRequest(
    modelPath: model,
    corpusTemplate: template,
    adapterScale: resolvedScale
)
try distributed.validateDistributedConflicts(spectral: spectral)
try distributed.validateOptimizerAndLayerConflicts(optimizerOptions: optimizer, layers: layers)
```

### `DJ-5` — Step-0, Multi-Step Accumulation & Floating-Point Numerics
Unit tests running only `step == 1`, `gradAccumSteps == 1`, or large FP32 rewards miss initialization and precision hazards.

**Avoid:**
```swift
let hasEMA = config.emaDecay != nil
let scaleFloor = 1e-12
```

**Do:**
```swift
let hasEMA = config.emaDecay != nil && stepCount > 0
let std = sqrt(max(varianceSum / Double(count), 0.0))
guard std >= Double(floor) else { return zeros }
```

### `DJ-6` — `#300` Concurrency, Cancellation & Deterministic Time
Re-validate actor state (`container`, `adapter`, `epoch`, `cacheFence`, `sessionEpoch`) after every `await`, wrap teardown (`gate.release`, `finish`, `requestFinished`, `StepLease.leave`, `consuming close()`) in `withTaskCancellationShield`, release shared resources via `consuming close()` (never `deinit`), and inject `Clock` instead of `Task.sleep`.

**Avoid:**
```swift
try await Task.sleep(for: .milliseconds(25))
await finishRequest()
```

**Do:**
```swift
await withTaskCancellationShield {
    await drainInFlightTasks()
    closeDescriptorIfOpen()
}
```

### `DJ-7` — `jj` Audit & Consolidation Discipline
Keep worker workspaces isolated per domain, run `swift scripts/defect_journal.swift scan --vcs jj`, run `swift scripts/check_quality_metrics.swift` with no positional args (passing `origin/main` prints empty `0/0`), check before creating `+Extension.swift` files that the filename does not already exist on `main@origin`, re-run `check_size_limits.swift` after `jj new` wave merges (independent worker diffs within `< 600` LOC / `CCN 15` can cross limits once combined), verify changed-line coverage and pure-CPU TSan (never `--sanitize=thread` on Metal kernels), delete finished `.build/` folders immediately to protect SSD headroom, and exit self-fixing audit loops as soon as a full round reports zero real defects.

### `DJ-8` — Unicode-Safe String Slicing & Index Ownership
Never reuse a `String.Index` or `Range<String.Index>` obtained from `.lowercased()` (or any transformed `String`) to subscript the original `String`. Multi-scalar case folding (e.g. Turkish `İ` `U+0130` -> `i\u{0307}`) changes UTF-8 offsets and traps out-of-bounds, and fixed prefix offsets can invert ranges on short inputs (`"The of Mars is"`).

**Avoid:**
```swift
let lower = core.lowercased()
guard lower.hasPrefix("the "), let ofRange = lower.range(of: " of ") else { return nil }
let relStart = core.index(core.startIndex, offsetBy: 4)
let relation = String(core[relStart ..< ofRange.lowerBound])
```

**Do:**
```swift
guard let prefixRange = core.range(of: "the ", options: [.anchored, .caseInsensitive]),
      let ofRange = core.range(of: " of ", options: .caseInsensitive, range: prefixRange.upperBound ..< core.endIndex)
else { return nil }
let relation = String(core[prefixRange.upperBound ..< ofRange.lowerBound])
```

### `DJ-9` — Subprocess Pipe Safety for Spawned Servers
Never spawn a long-lived `Basalt serve` process in `scripts/` with undrained `subprocess.PIPE` or Foundation `Pipe()` (filling the 64 KB pipe buffer deadlocks the server), and never call `stderr.read()` or `availableData` before `terminate()` + `wait()` (blocks indefinitely until EOF).

**Avoid:**
```python
server = subprocess.Popen([basalt_bin, "serve", ...], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
if not ready:
    err = server.stderr.read()[-400:]
```

**Do:**
```python
with open(log_path, "wb") as log_file:
    server = subprocess.Popen([basalt_bin, "serve", ...], stdout=log_file, stderr=log_file)
    ...
    if not ready:
        server.terminate()
        server.wait(timeout=10)
```

### `DJ-10` — Fail-Closed Safety Guards & Cache Invalidation on Weight Swaps
Safety and collapse guards must fail closed: never let `try?` convert a thrown collapse/numerical error into `nil` that returns `false` ("OK"). Whenever training code temporarily swaps or restores trainable weights inside `withCachedInference` (e.g., `ADPOTrainer.restoreTrainable` / `withTrainableWeights` under `--qarl`), explicitly invalidate every `QATAdapterLinear` inference cache so KL/reference evaluations never read stale cached weights. Combine with `DJ-1` (`reFreezeQuantizedModules`) so `NF4Linear`/`NF4SwitchLinear` are never left unfrozen after `model.unfreeze()`.

**Avoid:**
```swift
guard let effectiveRank = try? computeEffectiveRank(representations) else {
    return false
}
```
```swift
model.update(parameters: savedTrainable)
```

**Do:**
```swift
guard let effectiveRank = try? computeEffectiveRank(representations) else {
    return true
}
```
```swift
model.update(parameters: savedTrainable)
QATAdapterLinear.invalidateAllInferenceCaches(in: model)
```

### `DJ-11` — Canonical Directory GPU Lock & No C `exit()` Inside `defer` Scopes
Acquire `/private/tmp/basalt-gpu.lock` via atomic directory `mkdir` plus an `owner` PID file (never `open("w")` + `flock`, which corrupts or collides with the canonical directory lock used by `GPULock` and sibling agents). When a gate script holding the lock spawns `swift test`, pass an isolated child `BASALT_GPU_LOCK` so child tests do not deadlock against their parent. Never call C `exit(...)` inside a scope that registered `defer` cleanup (`exit()` terminates immediately without running `defer`); return an exit code from `main()` and call `exit()` only outside every `defer` scope.

**Avoid:**
```python
GPU_LOCK_PATH = Path("/private/tmp/basalt-gpu.lock")
lock_file = open(GPU_LOCK_PATH, "w")
fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
```
```swift
try acquireGPULock()
defer { releaseGPULock() }
if failed { exit(1) }
```

**Do:**
```python
os.mkdir("/private/tmp/basalt-gpu.lock")
with open("/private/tmp/basalt-gpu.lock/owner", "w") as f:
    f.write(str(os.getpid()))
```
```swift
func run() throws -> Int32 {
    try acquireGPULock()
    defer { releaseGPULock() }
    return failed ? 1 : 0
}
exit(try run())
```

### `DJ-12` — No `Mirror` Closure Casts, No `ObjectIdentifier` Content Keys & Metal `constant` Address Space
Never cast reflected Swift function closures via `Mirror(reflecting:)` (`child.value as? (MLXArray) -> MLXArray` triggers a Swift 6.4 reabstraction thunk `SIGBUS`); expose a protocol or typed property instead. Never use `ObjectIdentifier` as an immutable content key on mutable cache nodes (pointer/identity stays constant across in-place mutations or address reuse — use monotonic `UInt64` generation IDs). In MLX `metal_kernel` C++ helpers, never hardcode `const device T*` for inputs that can have `< 8` elements: MLX binds `< 8`-element inputs to the `constant` address space, causing Metal shader compile/runtime mismatches — template pointer parameters (`template <typename P>`) or pass guaranteed `>= 8`-element contiguous buffers.

**Avoid:**
```swift
for child in Mirror(reflecting: module).children {
    if let fn = child.value as? (MLXArray) -> MLXArray { return fn }
}
```
```cpp
inline float load_param(const device float* p, int i) { return p[i]; }
```

**Do:**
```swift
if let provider = module as? any ActivationProvider { return provider.activation }
```
```cpp
template <typename Ptr>
inline float load_param(Ptr p, int i) { return p[i]; }
```

### `DJ-13` — `LMOutput.state` Threading, Path-Resolved Layer Swaps & Trace Invalidation + Live Freshness
Always thread `LMOutput.state` across prefill, warmup, and decode loops (`MLXVLM.Qwen35` traps when `ropeDeltas` in `LMOutput.state` is dropped). Never hold `[(_, Module)]` references across layer-swap loops on 26B–35B models; resolve each layer by `[String]` path per iteration so ARC releases replaced weights before `Memory.clearCache()`. Always call `root.invalidateCompiledTraces()` after `update(modules:)` swaps, and before any temporary module swap verify both live module identity (`current === originalModule`) and snapshotted tensor handles (`weight.ctx.ctx`, `scales?.ctx.ctx`, `biases?.ctx.ctx`, `globalScale?.ctx.ctx`) so stale wrappers fail safe without clobbering `owner`.

**Avoid:**
```swift
let layers = model.namedModules().filter { ... }
for (path, layer) in layers {
    layer.update(modules: ...)
    Memory.clearCache()
}
```

**Do:**
```swift
let layerPaths = collectLayerPaths(in: model)
for path in layerPaths {
    if let layer = resolveModule(at: path, in: model) {
        layer.update(modules: ...)
        model.invalidateCompiledTraces()
    }
    Memory.clearCache()
}
```

### `DJ-14` — Fail-Closed Code Execution, Subprocess Sandbox Isolation & Media Amplification Bounds
Untrusted code-execution endpoints and tools (`.code`, `rubric_score`, `/v1/models/rubric/score`) MUST default fail-closed (`allowCodeSandbox: Bool = false`) and be HITL-gated, forbid caller metadata overriding pinned container images, reject empty test harnesses, and enforce `--pull=never` plus container hardening (`--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--read-only`, `--init`). Production `Foundation.Process()` runners MUST set an explicit scrubbed `process.environment` (never `nil`), cap stdout/stderr buffers, trigger immediate container stop + `-pgid` `SIGTERM`/`SIGKILL` escalation on timeout or cancellation (never waiting inside `defer` after `execute`), and never block Swift concurrency threads in `readDataToEndOfFile()`. Audio/media endpoints MUST validate realistic sample-rate bounds (`8_000...192_000` Hz) and cap projected output samples before allocating buffers; empty allowlists MUST fail closed (never `if !allowed.isEmpty`), and route-limit middleware MUST check exact paths before prefix paths.

**Avoid:**
```swift
let process = Process()
process.executableURL = URL(fileURLWithPath: runtime)
process.arguments = ["run", "--rm", image]
try process.run()
let out = outPipe.fileHandleForReading.readDataToEndOfFile()
```
```swift
if !allowedOrigins.isEmpty, !allowedOrigins.contains(origin) { throw forbidden }
```

**Do:**
```swift
let process = Process()
process.executableURL = URL(fileURLWithPath: runtime)
process.arguments = [
    "run", "--rm", "--pull=never", "--network=none", "--read-only", "--init",
    "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64", pinnedImage
]
process.environment = ContainerRuntimeCommandBuilder.scrubbedEnvironment()
```
```swift
guard !allowedOrigins.isEmpty, allowedOrigins.contains(origin) else { throw forbidden }
```

### `DJ-15` — Untrusted JSON/GraphQL Parsing, `OrderedJSON` Duplicates, Schema-to-`Decodable` Drops & Strict Weak Orders
Never pass arbitrary JSON scalars (`Bool`, `Double`, `NSNull`) to `JSONSerialization.data(withJSONObject:)` (`NSInvalidArgumentException` -> `SIGABRT`); verify `isValidJSONObject` and serialize scalars explicitly, and exclude `NSNull` (`!(rawMeta is NSNull)`) alongside missing keys when parsing optional JSON header objects such as safetensors `"__metadata__"`. Never construct `Dictionary(uniqueKeysWithValues:)` from `OrderedJSON.object` members or untrusted JSON key lists (`SIGTRAP` on duplicate keys); use `uniquingKeysWith:` and validate counts post-dedup. Bound recursive parsers/validators before parsing (GraphQL lexical nesting scan before `Parser.parse`, `InlineFragment` depth/field counting, `$ref`/combinator visit cap, regex length cap, mutation root-field cap, and never `(try? encoder.encode(...)) ?? Data()` returning empty HTTP 200). Never pair unconstrained JSON Schema `{"type": "object"}` with default `Decodable` on guard clauses (`when`, `routes`), and never pass intransitive `epsilon > 0` comparators to `.sort` (use an exact strict weak order for sorting and a separate monotone check for admission).

**Avoid:**
```swift
let dict = Dictionary(uniqueKeysWithValues: object.members)
let body = (try? encoder.encode(payload)) ?? Data()
items.sort { $0.score > $1.score + 1e-6 }
```

**Do:**
```swift
let dict = Dictionary(object.members, uniquingKeysWith: { _, latest in latest })
let body = try encoder.encode(payload)
items.sort { $0.score > $1.score }
```

### `DJ-16` — Pre-Open Root Containment (`O_NOFOLLOW | O_NONBLOCK`), Pre-Allocation Caps, Throwing Numeric Solvers & Non-Conforming Float JSON
Never check path containment only after `open`/`Data(contentsOf:)` or open untrusted regular-file paths with blocking `O_RDONLY` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat` `S_IFREG` + parent symlink walk blocks FIFOs, symlinks, and directory escapes before allocation). Verify tensor dimensions and byte sizes against checkpoint headers BEFORE allocating dense weights/images (`CGImageSourceCopyPropertiesAtIndex` dimensions/EXIF before `CGContext`/`CGImage`, safetensors header dims/byte count against expected `inputDim`/`hiddenDim` and `<= 512 MiB` before copying data). Never wrap weighted least-squares / Shapley / explainability solvers in `try?` silent fallbacks, duplicate `weights_vec` kernel weights when importance-sampling, or drop `.nonConformingFloatEncodingStrategy` (`.convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")`) when REST/MCP/CLI responses encode log-probabilities, KL divergences, or severed circuit weights.

**Avoid:**
```swift
let raw = try Data(contentsOf: URL(fileURLWithPath: expanded))
let matrix = (try? solveWeightedLeastSquares(design, target, weights)) ?? fallback
encoder.encode(circuitResponse)
```

**Do:**
```swift
guard Policy.isContained(expanded, under: allowedRoots) else { throw BasaltError.invalidRequestStructure(details: "path outside allowed roots") }
let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
let matrix = try solveWeightedLeastSquares(design, target, weights)
encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
```

### `DJ-17` — MLX `@ParameterInfo` Aliasing, Empty-Tensor `ModelProbe` Guards, `withBasaltForwardProbe` & Contained HF Hub Symlinks
Never assign a single `MLXArray` instance to multiple `@ParameterInfo` properties (`Module.update(parameters:)` mutates parameter storage in-place, silently corrupting aliased weights as in `MirageHadamardMLP`), and always detach stored weight snapshots with `stopGradient` (`asType(dtype)` returns `self` on matching dtype). In `ModelProbe`, guard `text.count >= 2` and `rawLogits.size > 0` before every `reshaped(1, -1)` / `logSumExp` / entropy call and register every non-AR-text family (DiT, SAM3, Theta, Magenta, SR2) in `skipsTeacherForcedProbe` (`Set<ObjectIdentifier>`). Bind `withBasaltForwardProbe` (not `MLXLMCommon.withForwardProbe`) for Basalt-native `Model X-Ray (Glass-Box)` traces, include custom hybrid caches (`Qwen4GDNCache`) in `cacheIsHybrid`, never skip short-prompt snapshots (`minHeavySnapshotTokens`), and validate Hugging Face Hub `snapshots/<rev>/<file> -> ../../blobs/<hash>` symlinks remain contained within the cache/model root while capturing logical `.pathExtension` before `.resolvingSymlinksInPath()`.

**Avoid:**
```swift
let w = MLXArray.zeros([outDim, inDim])
self._w1 = ParameterInfo(wrappedValue: w)
self._w2 = ParameterInfo(wrappedValue: w)
withForwardProbe(probe) { _ = model(tokens, cache: cache) }
```

**Do:**
```swift
self._w1 = ParameterInfo(wrappedValue: MLXArray.zeros([outDim, inDim]))
self._w2 = ParameterInfo(wrappedValue: MLXArray.zeros([outDim, inDim]))
guard text.count >= 2, rawLogits.size > 0 else { return .skipped }
withBasaltForwardProbe(probe) { _ = model(tokens, cache: cache) }
```

### `DJ-18` — Checkpoint-Wide Conv2d Layout Inference, Metal Fast-Math E8M0 Pre-Scaling & Real-Task Visual/Domain Gate C
Never skip 4D `Conv2d`/`ConvTransposed2d` OIHW→OHWI transposition solely because `metadata["format"] == "mlx"`: packagers frequently tag quantized linears `"mlx"` while leaving unquantized 4D convolutions in PyTorch OIHW (and ambiguous shapes like `[128, 3, 3, 3]` require checkpoint-wide NCHW vs OHWI inference against expected MLX parameter shapes). Strip component prefixes (`vae.`) and remap/filter MACaQ manifests against replaceable `Linear`/`SwitchLinear` modules in `model.namedModules()` before `MACaQNativeLoader.install`. In Metal fast-math E8M0 scale kernels, pre-scale small normal `float32` values (`max_abs < 1.0f` by `16.0f`, adjusting `biased_exp` by `-4`) and divide directly (`v / sc`, never `1.0f / sc` reciprocal or unscaled `max_abs / 6.0f`), use exact IEEE/OCP round-half-to-even on all 7 E2M1 midpoints, round `pre_scale` to `saveDType` before dividing weights, untransform both 2D dense and 3D MoE MACaQ GGUFs, and route all `activationMode != .fp16` through activation-quantizing fallbacks. Never close model support on HTTP 200 load smoke alone — verify real-task outputs (image→scene-graph/OCR, real VAE decode, 3D video frames, audio waveform, SAM3 masks, U-Net topological layer order + non-zero `start_latent` + sparse cache round-trips, and 2-turn Glass-Box `kv_inspect` + `trace_run`).

**Avoid:**
```cpp
float sc = basalt_compute_e8m0(max_abs / 6.0f);
uint8_t q = basalt_quant_e2m1(v, 1.0f / sc);
```
```swift
if metadata["format"] == "mlx" { return weights }
```

**Do:**
```cpp
float scale_in = max_abs < 1.0f ? (max_abs * 16.0f) : max_abs;
int exp_adj = max_abs < 1.0f ? -4 : 0;
uint8_t q = basalt_quant_e2m1(v / sc, 1.0f);
```
```swift
let layout = inferCheckpointConvLayout(weights, expectedShapes: expected)
let transposed = transposeConv2dIfNeeded(weights, expectedShapes: expected, layout: layout)
```

---

## 4. Checklists by Stage

Run `swift scripts/defect_journal.swift checklist --stage <stage>` to print or emit JSON for any stage below.

### Stage 1: Spec / Issue Review (`spec-review`)
- [ ] **DJ-1**: Explicit support matrix for quantization modes (`affine`, `mxfp4`, `mxfp8`, `nvfp4`, `nf4`, `macaq-lv`, `sinq`, `precision: .source`), `bias != nil`, and non-unit `scale` / `loraAlpha`.
- [ ] **DJ-2**: Shared seam protocols/types and native `config.json` keys frozen up front (single helper/format converter instead of per-worker copies).
- [ ] **DJ-4**: Complete `#546` surface list named (`QuantizationTarget`, CLI flags, Compose schema, REST, MCP, BasaltApp + EN/RU L10n, and conflict/refusal rules).
- [ ] **DJ-3 / #228**: Real acceptance criteria specify `TinyModel.Family` parity gates and objective M4 Pro real-model GO/NO-GO thresholds.
- [ ] **DJ-7**: Workspace ownership and file boundaries partition cleanly for `jj` parallel execution.
- [ ] **DJ-14**: Untrusted code-execution, subprocess sandboxing, container hardening (`--pull=never`, `--cap-drop=ALL`, scrubbed `environment`), audio sample-rate/amplification bounds, fail-closed allowlists, and exact-before-prefix route limits are specified up front.
- [ ] **DJ-15**: Untrusted JSON/GraphQL nesting/visit/field caps, duplicate-key handling (`OrderedJSON`), strict schema-to-`Decodable` guard contracts, and strict weak ordering comparators are specified up front.
- [ ] **DJ-16**: Allowed-root path containment, pre-decode image/header allocation bounds, throwing numerical solver contracts, and non-conforming `-inf`/`nan` JSON serialization are specified up front.
- [ ] **DJ-17 / DJ-18**: Non-AR-text `skipsTeacherForcedProbe` registration, `withBasaltForwardProbe` + `PromptCache` hybrid hooks, contained HF `snapshots->blobs` symlink validation, checkpoint-wide Conv2d NCHW/OHWI inference, and real-task visual/domain Gate C acceptance criteria are specified up front.

### Stage 2: Code / PR Review (`code-review`)
- [ ] **DJ-1**: All format/precision/bias/scale combinations handled uniformly (`encodeQuantizedTarget`, unscaled sparse export, biased `.mxfp4`/`.mxfp8`/`.nvfp4` in `resolveBase`, `dequantizeWithGlobalScale`, no direct `.weight` reads on potentially quantized `Embedding`, converter fast paths require `recipe == .rtn && !qatRefine`, odd-width `uint16` codebook packs preserve dtype, `SwitchLinear` masks `bias` on invalid expert indices, re-freeze `Quantized` + `NF4Linear`/`NF4SwitchLinear` via `reFreezeQuantizedModules` after `model.unfreeze()`, validate `[numExperts]` `global_scale` & `0..<E` presence, handle both PyTorch NCHW and MLX NHWC checkpoints).
- [ ] **DJ-2**: Zero duplicate `if linear.mode == .affine` branches, bidirectional key/prefix resolution (`path`, stripped, `"language_model."` including `group_size` overrides), verified native loader `config.json` keys (`"qtip_quantization"`, `"qat_static_activations"`, `"quantization_config"`), updated converter/native-loader paths, shared `encodeWithBOS` helper, and shared FP32 `fuseWeightNorm`.
- [ ] **DJ-3**: No `@ParameterInfo` direct assignment crashes, safe `stopGradient` sqrt epsilons, `train(true)` + `defer` (and `train(false)` in inference-kernel parity tests), pad `valueAndGrad` training sequence batches to width `>= 8` with `mask == 0` on padded slots, enforce FP32 & head-aware sliding checks plus remainder scratch bounds on prefill (`stepSize=1024`), keep new custom Metal kernels opt-in until real-model wall-time beats stock unfused on target GPU, preserve logical `.pathExtension` before `.resolvingSymlinksInPath()` on extensionless HF blobs, `O_NOFOLLOW` + `fstat(S_IFREG)` + safe path segments before reads/deletes, `startIndex`-safe `Data` slicing & `ensureRemainingBytes` before `reserveCapacity`, streaming shard compaction (no 2x RAM buffer), exclude `model-mtp.safetensors` sidecars, never restore sparse `ArraysCache` via `.state = ...`, EXIF + per-axis image bounds + per-image `eval`, `BasaltHTTPServer.http1()`.
- [ ] **DJ-4**: CLI/Compose/MCP options propagate resolved scales/seeds end-to-end without deprecated Optional `@Option` defaults (`var x: T? = ...`); audit BOTH `APIKeyAuthenticator.adminExactPaths` and inline privileged fields (`xray_trace: true`); sync `JSONNestingLimitMiddleware.bodyLimit(for:)` with every controller; validate caller preconditions before profile prompt synthesis; fail-fast feature-flag checks before loading weights; `0o700` dirs / `0o600` regular files; validate safe path segments & YAML scalars; trim holdout IDs & check symlinks; local JSON editor turns preserve special tokens (`skipSpecialTokens: false`), strip `<think>` + `<|channel>thought`, and evaluate pending stream reasoning before `.metadata`/cancellation.
- [ ] **DJ-5**: Step-0 guards (`stepCount > 0`), `gradAccumSteps > 1` parity, `Double` stats precision (filtering non-finite inputs), `p > 0` + `NaN`-preserving KLD (`0 * -inf != 0.0`), cast to `.float32` BEFORE `l2Normalized()` and audio/STFT/GRN/AdaIN/causal-attention, apply `* log2(e)` only AFTER max-subtraction in Metal softmax, clamp non-NaN `log_g` (`[-120, 0]`) before subtraction in WY scan, use `maximum(sqrt(sumSq), 1e-12)` (not `sqrt(sumSq + 1e-12)`), keep DKE anchor/threshold margins above background noise, suffix-match multi-token `endTokenSequences` without leaking closing nudge onto answer token 0, guard empty `[0, K]` tensors, materialize (`eval`) random-init trainable modules with explicit `MLXRandom.key` before `vjp`, preserve pre-mutation argmax before in-place residual zeroing.
- [ ] **DJ-6**: Post-`await` state/epoch/adapter re-checks, monotonic epoch/generation tokens on LRU/eviction stores (never `count`-only checks like `SemanticCacheStore.setCoarseIndex`), `withTaskCancellationShield` teardown & rollback for `WiredMemoryTicket`/leases/admissions/overlays/adapters, share one shielded drain `Task` for concurrent `finish()`, `consuming close()`, never re-read shared source after `clonefile` (map private clone + `chmod 0o600`), keep speculative hooks open through `MambaCache` replay (`prepareSpeculativeReplay`), zero banned primitives (`#300`).
- [ ] **DJ-7**: Zero comments (`check_no_new_comments.swift`), size/CCN limits OK, `swift scripts/defect_journal.swift scan --vcs jj` clean, journal `.basalt/defect-journal.jsonl` gitignored, and skill/checklists updated after consolidated PR merge.
- [ ] **DJ-8**: Unicode-safe String slicing — never reuse `Range<String.Index>` from `.lowercased()` on the original `String`; use `.caseInsensitive` `range(of:)` anchored on the original `String`.
- [ ] **DJ-9**: Spawned `Basalt serve` scripts redirect stdout/stderr to a log file or `/dev/null` (no undrained `subprocess.PIPE` or `Pipe()`) and call `terminate()` + `wait()` before reading diagnostics.
- [ ] **DJ-10**: Safety/collapse guards fail closed (never `try? -> nil` returning `false`/"OK"), and every parameter/adapter swap inside `withCachedInference` invalidates `QATAdapterLinear` inference caches.
- [ ] **DJ-11**: Benchmark/gate scripts use the canonical directory GPU lock (`/private/tmp/basalt-gpu.lock` via `mkdir` + `owner` PID file, never `open("w")` + `flock`), isolate child `BASALT_GPU_LOCK` when spawning `swift test`, and never call `exit(...)` inside a scope that registered `defer` cleanup.
- [ ] **DJ-12**: Zero `Mirror(reflecting:)` closure casts (`.value as? (...) -> ...`), monotonic `UInt64` generation IDs instead of `ObjectIdentifier` content keys on mutable cache nodes, and templated pointer params or guaranteed `>= 8`-element buffers in MLX `metal_kernel` C++ helpers.
- [ ] **DJ-13**: `LMOutput.state` threaded across prefill/warmup/decode loops (`MLXVLM.Qwen35`), per-layer `[String]` path resolution (no retained `[(_, Module)]` across 26B–35B layer swaps), `root.invalidateCompiledTraces()` after every `update(modules:)` swap, and live module + tensor handle freshness verification before temporary swaps.
- [ ] **DJ-14**: Code-execution endpoints/tools default fail-closed (`allowCodeSandbox: Bool = false`) + HITL-gated, reject caller image overrides and empty test harnesses, harden containers (`--pull=never`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--read-only`, `--init`), set scrubbed `process.environment` + bounded pipes + immediate stop/`-pgid` escalation on timeout/cancel (never blocking concurrency threads in `readDataToEndOfFile()`), bound audio sample rates (`8_000...192_000` Hz) & output samples, fail closed on empty allowlists, and check exact route limits before prefix paths.
- [ ] **DJ-15**: Never pass JSON scalars to `JSONSerialization.data(withJSONObject:)`, never call `Dictionary(uniqueKeysWithValues:)` on `OrderedJSON.object` members or untrusted keys, bound GraphQL/JSON/regex/combinator parsing before execution (including lexical nesting pre-scan, `InlineFragment` depth/field count, mutation root-field cap, and no `(try? encoder.encode(...)) ?? Data()` silent HTTP 200), match JSON Schema guard clauses to `Decodable` fields, and keep `.sort` comparators exact strict weak orders (no `epsilon > 0`).
- [ ] **DJ-16**: Enforce pre-open root containment + `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat(S_IFREG)` on external artifact/head paths, pre-allocation header bounds on checkpoints (`<= 512 MiB`) and images (`CGImageSourceCopyPropertiesAtIndex` + EXIF orientation before decode), throwing numeric solvers without `try?` silent fallbacks or doubled IS kernel weights, and `.convertToString` non-conforming float encoding on log-prob/circuit JSON endpoints.
- [ ] **DJ-17**: Distinct `MLXArray` instances per `@ParameterInfo` (zero shared-instance aliasing), `stopGradient` weight snapshots, `ModelProbe` `text.count >= 2` / `rawLogits.size > 0` guards + `skipsTeacherForcedProbe`, `withBasaltForwardProbe` + `cacheIsHybrid` wiring, and contained HF Hub `snapshots->blobs` symlink validation.
- [ ] **DJ-18**: Checkpoint-wide 4D Conv2d NCHW/OHWI layout inference (never skipping transpose solely on `metadata["format"] == "mlx"`), component-scoped MACaQ/VAE manifest remapping, pre-scaled Metal E8M0 kernels (`max_abs < 1.0f` by `16.0f`, `v / sc` without `1.0f / sc`), exact E2M1 round-half-to-even, 3D MoE MACaQ GGUF untransform, `saveDType` `pre_scale` rounding, and `w4a4`/`w4a8` fallback coverage.

### Stage 3: Post-Model / Real-Model Gate C Checks (`post-model`)
- [ ] **DJ-1 / DJ-3 (`basalt-model-runs`)**: Run Release binary sequentially under GPU lock across >= 2 families + Gemma 4 (e.g. `GigaEdge-LLM`, `LFM3-1.7B-MLX-4bit`, `Raon-1-nano-mlx`, `Nemotron-3-Nano-4B`, `gemma-4-12B-it-qat-4bit`) using HF symlinks cleanly, verifying Gemma 4 explicit `<bos>` scoring and `<|channel>thought` / Qwen `<think>` stripping.
- [ ] **DJ-1 / DJ-4**: Exercise real non-default recipes (`--dora --qad`, `--qarl`, `mxfp4`/`mxfp8`/`nvfp4` with `bias != nil`, `nf4` revert, non-unit `--adapter-scale`, `--sinq`, `serve` + `X-Basalt-*` headers) and verify `models inspect --json` `intact: true`.
- [ ] **DJ-3 / Telemetry**: Capture `/api/v1/stats` and `/v1/telemetry/frontier` (`total_non_finite_count == 0`, no recurrent saturation, sane TTFT/tok/s), verify baseline vs method perplexity/metrics run on the identical forward kernel path (no batch-`qmm` vs single-token-`qmv` comparison drift on quantized checkpoints), and confirm new Metal kernels beat unfused wall-time before enabling by default.
- [ ] **DJ-4**: Verify negative paths (non-admin virtual keys on `/v1/models/compose` & `/v1/xray/tokens`, oversized bodies, disabled experimental flags) return clean HTTP 400/403/413 or CLI exit 64 refusals without traps or weight mutations.
- [ ] **DJ-9 / DJ-11**: Confirm every benchmark/gate script launching `Basalt serve` redirects stdout/stderr to log files or `/dev/null`, acquires `/private/tmp/basalt-gpu.lock` as a directory (`mkdir` + `owner`), isolates child `BASALT_GPU_LOCK` when spawning `swift test`, and never calls `exit()` inside a `defer` cleanup scope.
- [ ] **DJ-14 / DJ-15**: Confirm code-sandbox endpoints remain fail-closed (`allowCodeSandbox == false`) by default, audio endpoints reject out-of-range sample rates and amplification bombs, and malformed/deeply-nested GraphQL/JSON payloads return clean 4xx refusals without traps or silent empty 200 responses.
- [ ] **DJ-16**: Verify SSD-streamed Engram PLE `[1]` placeholder views and `Qwen4GDNCache` checkpoints pass real-model Gate C, `/v1/xray/*` endpoints appear in `/api/v1/openapi.json` and serialize `-inf`/`nan` cleanly, and outside-root/oversized head paths return structured 400/413 errors.
- [ ] **DJ-17 / DJ-18**: Run real-task visual/domain Gate C (never HTTP 200 smoke alone): image→scene-graph/OCR (`Mirage`/VLMs), real VAE image decode (`Ideogram-4.6`, `Kandinsky-ImageSR-2.0`), 3D VAE video (`LTX-2.5`), audio waveform (`Magenta-RT3`), masks (`SAM3`/`SAM3DBody`), U-Net topological layer order + non-zero `start_latent` (`PHOTON`), and 2-turn `Model X-Ray (Glass-Box)` `kv_inspect` + `trace_run` on every new model family.

### Stage 4: Test Methods Audit (`test-methods`)
- [ ] **DJ-1**: Parameterized matrix covers non-unit `scale` (`2.5`), `bias != nil` on `.mxfp4`/`.mxfp8`/`.nvfp4`/StaticW4A8 + invalid MoE indices `[-1, E]`, `precision == .source`, quantized `Embedding` + `NF4Linear`/`NF4SwitchLinear` `revert()` freeze state, odd-width `uint16` packing, both PyTorch NCHW and MLX NHWC layouts, extensionless HF symlink blobs, and read-only `0o400` CoW files.
- [ ] **DJ-5 / DJ-8 / DJ-10 / DJ-12 / DJ-13**: Includes `step == 0` initialization/rebalance tests, `gradAccumSteps > 1` parity, `train(false)` on inference-kernel parity suites, empty `[0, K]` & `NaN` inputs, zero-row gradient `NaN` checks, `0 * -inf` KLD edge cases, FP16 high-norm L2/audio/STFT overflow, `-Float.greatestFiniteMagnitude` Metal additive masks & `-INFINITY` `log_g`, Unicode `İ` & `"The of ..."` slicing (`DJ-8`), fail-closed collapse errors & QAT inference-cache invalidation on weight swaps (`DJ-10`), monotonic `UInt64` cache generation IDs & `< 8`-element `metal_kernel` inputs (`DJ-12`), `LMOutput.state` threading & live module/tensor-handle bypass on module swap and in-place parameter update (`DJ-13`), non-zero `Data` slice `startIndex`, forged `.npy`/`BQRF` headers, and speculative residual collapse + sparse `ArraysCache` / `MambaCache` replay.
- [ ] **DJ-6**: Zero `Task.sleep` in `Tests/`; uses injected `Clock`, deterministic continuations, count-preserving LRU epoch invalidation tests, ST-0024 `--maximum-repetitions 5..10 --repeat-until fail`, concurrent `finish()` / cancellation rollback tests, and pure-CPU `--sanitize=thread` (never TSan on Metal kernels).
- [ ] **DJ-4**: Assert actual resolved config/telemetry/artifact values, admin middleware & inline-flag (`xray_trace`) refusals, path-traversal/YAML/holdout isolation refusals, and mutual-exclusion conflict matrices (not just exit `0`).
- [ ] **DJ-14 / DJ-15**: Test fail-closed code-sandbox defaults, empty-harness & image-override refusals, scrubbed `Process` env + timeout/cancel `-pgid` cleanup, audio sample-rate/amplification caps, empty-allowlist refusals, JSON scalar & duplicate-key (`OrderedJSON`) handling, deeply-nested/fragment/mutation-flood GraphQL refusals, guard-clause `Decodable` round-trips, and strict-weak-order sorting invariants.
- [ ] **DJ-16**: Test symlink/out-of-root/FIFO rejection before open, pre-decode `1x16385` image & EXIF 1..8 orientation bounds, non-finite WLS/Shapley error propagation, Pearl `do()` zero-weight branch normalization, non-conforming `-inf` JSON encoding, and SSD `[1]` placeholder + `Qwen4GDNCache` MTP parity on `TinyModel.make(.qwen4Moe)`.
- [ ] **DJ-17 / DJ-18**: Test distinct `@ParameterInfo` mutation isolation across `Module.update`, `ModelProbe` empty-logit guards, `withBasaltForwardProbe` + 2-turn `PromptCache` reuse, contained HF `snapshots->blobs` symlink resolution, ambiguous `[128, 3, 3, 3]` Conv2d layout inference under `format == "mlx"`, Metal E8M0 `1e-37`/`1e35` activations + all 7 E2M1 midpoints vs `MLX.quantized`, 3D MoE MACaQ GGUF parity, and sparse `PHOTONLevelCache` `state`/`metaState` round-trips.
- [ ] **Coverage & Hygiene**: `check_changed_coverage.swift >= 60%`, 0 `XCTestCase`, 0 global `MLXRandom.seed`, 0 comments.
