# Contributing to Basalt

## Toolchain

- Swift 6.4 (Xcode 27) and `swift-tools-version: 6.4`. Every target builds in the Swift 6 language mode, so data-race checking is complete; a target does not opt out.
- Zero warnings in our own targets. A warning is fixed, not silenced; `@diagnose` (SE-0522) lowers one only for code we do not control, and the commit message says why.
- **No new concurrency escape hatch:**
  - `@unchecked Sendable`, `nonisolated(unsafe)`;
  - `NSLock`, `NSCondition`, `NSRecursiveLock`, `os_unfair_lock`;
  - `DispatchQueue`, `DispatchSemaphore`;
  - `Task.detached`.

  Prefer a value type, an actor, `sending`, `Mutex` or an atomic. `Sources/` has no `@unchecked Sendable` and no `nonisolated(unsafe)`. A task that must outlive its caller without the actor's isolation is `Task { @concurrent in … }`, not `Task.detached`. The remaining sites (two raw `Thread`s around blocking reads and writes) are listed in `scripts/concurrency-hatches.allow`, one line per site: `path:symbol: why it is needed and what serializes it`.
- **The allowlist only shrinks.** `scripts/check_concurrency_hatches.swift` (`swift scripts/check_concurrency_hatches.swift`, CI: `.github/workflows/concurrency-hatches.yml`) lexes every file in `Sources/` like the comment checker, so comments and strings don't count, and fails on a hatch without an allowlist line (raw `Thread` included) and on an allowlist line that no longer matches. Removing a hatch removes its line in the same PR; a new line needs a reason the reviewer accepts.

## Types first

The type says what the value can be, so the compiler rejects what the code must never do.

- **Model state as an enum with associated values**, not as flags plus optionals. A request that is `queued`, `prefilling(tokens:)`, `decoding(cache:)` or `finished(reason:)` is one enum; four optionals that "can't all be set" are a bug the compiler cannot see.
- **Exhaustive `switch` over our own enums, without `default`.** A new case must fail to compile wherever it is not handled. `default` is for types we do not own; a non-frozen enum from another module gets `@unknown default`.
- **A distinct type for each kind of number or id that must not mix.** Token counts, byte counts, positions and ids of different things are separate structs (or `RawRepresentable` wrappers), not bare `Int` or `String`. A function that takes `TokenCount` cannot be handed bytes.
- **Typed throws** (`throws(BasaltError)`, `throws(Malformed)`): every thrown error is a case the caller can switch over. `any Error` only at the boundary to code that throws untyped.
- **Parse at the boundary, trust inside.** DTOs decode and validate once in the controller; the engine receives a type that can only hold a valid request, not a dictionary it re-checks.
- **Resources with one owner are `~Copyable`.** A lock, a cache lease, a GPU lock, a file handle is a non-copyable value whose `deinit` releases it, so it cannot be released twice or leaked (`consuming` hands it on, `borrowing` lends it). Use `UniqueBox` (SE-0517) when it must live on the heap and optional non-copyable values (SE-0532) instead of a separate `isHeld` flag.
- **Cleanup that must finish runs in a cancellation shield.** Persisting state on shutdown, flushing a log or releasing a lease goes in `withTaskCancellationShield` (SE-0504); async cleanup can `await` inside `defer` (SE-0493).
- **`some` over `any`.** Generic and opaque types are specialised and inlined; an existential is a box and a dynamic call. `any` is for collections of different concrete types and for API boundaries, not for hot paths.

## Performance

Speed is measured, not assumed. A change that claims to be faster names the benchmark (a micro-benchmark in an env-gated Swift test or `PerformanceBenchmark`) and the ratio before/after on this machine class; a change to a hot path that claims to be neutral says it was measured.

On the per-token path (sampling, logit processors, speculative drafting, constraint masks) and in byte parsing:

- **No allocation per token.** Reuse buffers; prefer `InlineArray` for small fixed sizes, `withTemporaryAllocation` (SE-0524) for scratch space, `UniqueArray` (SE-0527) for growable non-copyable storage.
- **No copies of large values.** Pass with `borrowing`/`consuming`; iterate by borrowing (`Iterable`, SE-0516); expose views as `Span`/`MutableSpan`, using `borrow`/`mutate` accessors (SE-0507).
- **No `unsafe` pointer code for bytes.** Parse files and headers through `RawSpan` loads and stores (SE-0525) and `Span`; an `Unsafe*Pointer` is only acceptable where a C API demands it, wrapped once.
- **Value types and `final` classes**; watch for copy-on-write on arrays that are shared and then mutated.
- **Keep MLX lazy.** Build the graph, evaluate once per step (`asyncEval` to overlap CPU and GPU), never call `.item()` or `asArray` inside a loop over tokens, and keep work off the GPU's critical path rather than blocking on it.
- **No actor hop per token.** Actors guard state between requests, not inside the decode loop.

## Smallest change that works

- **Reuse before building.** Check the standard library, the pinned dependencies (`.build/checkouts`: mlx-swift, mlx-swift-lm, swift-transformers, swift-collections, …) and upstream before writing a subsystem; the issue records the build-or-reuse decision.
- **No speculative abstraction.** No protocol with one conformer, no factory for one product, no configuration for a value that never changes, no scaffolding for later. Add the second implementation when it exists.
- **Delete over add.** The shortest correct diff wins; dead code, unused parameters and options nobody sets are removed.
- **Fix the cause where all callers meet**, not the symptom on the path the bug report names.
- **Opt-in until measured.** A behaviour that is not proven at least as fast and as exact as the current one ships off by default behind a flag, with its numbers in the PR.

## Size and complexity

Measured with lizard, which reports per function the cyclomatic complexity (CCN), the lines of code without blanks and comments, and the parameter count: `uvx lizard==1.24.0 -l swift -C 15 -L 60 -a 6 <files>`.

| Unit | Limit |
|---|---|
| Function | CCN ≤ 15 (aim for ≤ 10), ≤ 60 lines of code, ≤ 6 parameters |
| Type body (`struct`, `enum`, `class`, `actor`, `protocol`) | New type: ≤ 200 lines of code (a core type or a state type). A type that existed on 2026-11-04 aims for ≤ 450. Any type over 200 must not grow. |
| Extension body | ≤ 150 lines of code |
| File | ≤ 600 lines (aim for ≤ 400) |

- **CI enforces the ratchet**: `scripts/check_size_limits.swift` runs lizard on the base and head versions of every changed Swift file (`.github/workflows/size-limits.yml`). Run it locally with `swift scripts/check_size_limits.swift origin/main`; `--impact` adds the share of functions the change touched and the CCN sum and peak before and after, for the PR description.
- **Type and extension bodies are counted** in lines of code (comments, strings and blank lines don't count) by the same script. A type older than 2026-11-04 that is over 200 is legacy. It may stay up to 450 and only has to stop growing. Refactoring targets the legacy types over 450, which `swift scripts/check_size_limits.swift --inventory` lists. A type that needs to shrink splits into a value core plus one extension per concern, each extension within 150. It does not split into a second type that shares the same state.
- **New code stays within the limits.** Tests follow the function limits; a test file may be longer than 600 lines.
- **Code already over a limit does not get worse.** On 2026-11-04 that was 6 files over 600 lines, 20 functions over CCN 15 and 20 over 60 lines (#284). A change that touches one of them must not make it longer or more complex. A change that adds a branch to one first splits it.
- **Split along the seams the code already has.** A `switch` case or an engine mode becomes its own function or type, and a stage of a long function becomes a method named after what it does. Cutting a function into `part1`/`part2` to get under the number does not count.
- **Use the Swift 6.4 tools when touching code.**
  - A lock or `@unchecked Sendable` becomes `Mutex` or an actor.
  - A resource that is released by hand becomes a `~Copyable` value.
  - Teardown gets `withTaskCancellationShield` and `defer { await … }`.
  - An internal `throws` becomes typed.
  - Byte parsing moves to `RawSpan`.

  The rules are in "Types first" and "Performance" above. Leave the code you touch closer to them.

## Value core, actor shell

Thread safety comes from where state lives, not from locks.

- **Core: values and functions.** Decisions, parsing, scheduling policy, cache geometry, routing scores, request validation and sampling math are `struct`s and `enum`s with pure functions, or `mutating` methods on a value the caller owns. A core type is `Sendable` because its stored properties are values, so it needs no `@unchecked`, no lock and no actor. A test calls it directly with no engine, server or clock.
- **Shell: actors and protocols.** Anything with identity or effects is an `actor`, or a type that one actor owns: a loaded model, a prompt cache, a session log, a socket, a file, the GPU lock, a cloud client. The shell takes a request, asks the core what to do, does it, and stores the new value. Dependencies cross the boundary as protocols with one narrow job (`InferenceEngine`, a clock, a store), so tests swap the effect, not the logic.
- **One owner per mutable state.** A piece of mutable state belongs to exactly one actor or one value. Everyone else gets a copy, a `sending` transfer or a message. A `final class` with mutable fields is acceptable only inside one actor's isolation, as with MLX caches and model weights, and never escapes it.
- **The shell stays thin.** An actor method reads its state, calls the core and writes the result. It does not hold logic of its own. Logic that grows inside an actor moves into the core value, and that is also how a type over 200 lines splits.
- **State changes are synchronous reducers.** Every state change is a synchronous `state = Core.reduce(state, event)`; effects run before or after it, and a result that crosses an `await` carries the epoch it was started under. A result that comes back after an `await` is applied only if the epoch or generation token it carries still matches, as the engine does with `modelEpoch`. Check-then-act across an `await` is a race even inside an actor.
- **Shared state is released by its owner, not by a `deinit`.** A lease, pin or slot that changes another type's state is given back with a `consuming` method called on the owning actor. A `deinit` runs on whichever thread drops the value last, so it must not touch shared state unless the compiler keeps the value on its owner. `PromptCacheLease` still unpins in `deinit`, but neither it nor `PromptCacheNode` is `Sendable`, so the lease can only be dropped on the engine actor (#300).
- **MLX objects are shell state.** `MLXArray`, `KVCache`, `PromptCache` and `LanguageModel` are not `Sendable`. Model-wide MLX state lives in the mlx-swift-lm `ModelContext` next to the model: the MTP drafter (`mtpDrafter`) and the batch state (`batch`, a `BatchCore`) are created in `container.update` and read only inside `container.perform`. A per-request value crosses into the model through `container.performSending(nonSendable:)` and comes back as a `sending` result (`GenerationLaunch`); the engine actor keeps only `Sendable` handles, such as `BatchedDecoder`'s `Mutex`-guarded mailbox. Two forwards of one model never run at once: today `ModelEvaluationLock` enforces this, and every model call takes it (batched rows take it and step the whole batch themselves; there is no decode thread). #300 replaces it with one global model actor, so the type system enforces it.

## No comments in code

Code carries no comments: no `//`, `///`, `/* */`, no `// MARK:`, no commented-out code. Names, types and small functions say what the code does; tests say what it must keep doing.

The *why* lives where history keeps it, next to the change it explains:

- **Commit message** — the reason for the change, the alternative that was rejected, the incident or measurement behind a constant. `git blame` leads every line to it.
- **Pull request description** — design, trade-offs, what was verified and how, what was not.
- **Issue** — the problem, the plan, deferred work.
- **Tests** — the test name states the behaviour; a regression test names the bug it pins.

When a line seems to need a comment, change the code instead: extract a function whose name is the comment, name the constant, introduce a type, or write the test.

Only directives the toolchain reads are allowed: `// swift-tools-version:` on the first line of `Package.swift` and the `#!` line of a script.

Existing comments are removed when the code around them changes; a change does not add new ones — and a line that is moved or re-indented counts as added, so its old comment goes with the move. CI enforces this for Swift on every pull request (other languages follow the same rule by review): `scripts/check_no_new_comments.swift` (`swift scripts/check_no_new_comments.swift origin/main`) lexes each changed Swift file (strings, multi-line and raw strings, interpolation, nested block comments, `/regex/` and `#/regex/#` literals) and fails when a comment lands on an added line. A renamed file counts as added in full.

## Tiny models and kernel admission

Unit tests run real model code with random weights, not mocks. `TinyModel.make(_:)` (`Tests/BasaltTests/Fixtures/TinyModels.swift`) builds every fixture the same way: a shrunk real config, a fixed seed, `prepare()` and `eval` as the loader does. A test that needs another architecture adds a `TinyModel.Family` case there, with a greedy and a prompt-cache test in `TinyModelFixtureTests`, rather than a builder of its own.

A custom kernel or a new decode path lands only with:

- a parity test against the stock MLX graph on a tiny fixture: exact for token ids and expert indices, within a stated float tolerance for logits and weights;
- no mocked engine below `BasaltServer`. `MockInferenceEngine` is for REST and controller tests.

## Quantization and universal converter

Every new quantization format, basis or normalization transform, mixed-precision allocator, or post-quantization refinement method added to Basalt must support the universal converter in the same PR (or its designated converter follow-up in a multi-slice epic):

- **Target & recipe grammar (`BasaltCore/QuantizationTarget.swift`)** — add or extend the canonical specification string (`--to <spec>` and `--quant-recipe <recipe>`), round-trip parser, bit-rate / RAM footprint estimator (`ModelConversionPlan`), and `supportsPVTune` classification.
- **Checkpoint detection & canonical decode (`BasaltInference/Quantization/UniversalSourceReader.swift`)** — detect checkpoints saved in the new format (`config.json` / tensor metadata) and decode quantized weights canonically per layer/shard so any checkpoint in the new format can also serve as a conversion source (`any-to-any`).
- **Encoding & refinement (`BasaltInference/Quantization/UniversalModelConverter.swift`)** — wire target encoding, recipe normalization, and PV-Tuning compatibility (when discrete codes/scales are refined) without materializing the full model twice in memory.
- **CLI, REST SSE & macOS GUI parity (`ModelsConvertCommand`, `/v1/models/convert*`, `ConvertModelSheet` + `Localization/{en,ru}.lproj/Localizable.strings`)** — expose the new format or recipe consistently across CLI, REST `/v1/models/convert/plan` + `/v1/models/convert`, and the macOS Library converter sheet with English and Russian localization strings, backed by an `any-to-any` round-trip test in `UniversalConverterTests`.

## Additive models and feature interactions (Monograph 3)

Once features from Monograph 3 ([`docs/monograph/additive.en.md`](docs/monograph/additive.en.md), tracking checklist #1175) are implemented on `main`, contributors and coding agents must reuse them in every relevant surface instead of introducing ad-hoc heuristic combinations or opaque scalar weights:

- **Multi-channel RLVR rewards, GDPO, and Auto-Rubric (`RLVRRewardChannel`, `RLVRAdvantageMath.gdpo`, #1177):** When adding rewards, evaluation metrics, or RLVR verifiers across multiple criteria (e.g., correctness + formatting + tool compliance + safety), emit one independent `RLVRRewardChannel` per criterion and normalize via `RLVRAdvantageMath.gdpo` so high-magnitude or high-frequency format channels cannot drown out sparse correctness signals. Once Auto-Rubric / Rubrics-as-Rewards (#1177) is implemented, prefer declarative verifiable rubrics and calibrated yes/no logit criteria (`P(yes) / (P(yes) + P(no))`) over handwritten regex/scalar prompt penalties, and recalibrate weights when preference drift occurs.
- **Interpretable steering and sparse concept bottlenecks (`SARM`, #1178):** When building reward-model probes, concept bottlenecks, or targeted weight/activation steering (`Model X-ray` / `model-surgery`), prefer monosemantic sparse-autoencoder (`SARM`) linear additive concept attributions once landed rather than opaque dense linear probes or unattributed activation vectors.
- **Shapley interaction attribution (`SHAP-RM`, #1179; `PolySHAP / OddSHAP / ProxySHAP+MSR`, #1180):** When attributing token, sentence, tool, RAG-chunk, or KV-eviction/cache-importance contributions for explanations or diagnostics, prefer exact additive `SHAP-RM` for unary scores and `PolySHAP` / `OddSHAP` / `ProxySHAP+MSR` once landed when pairwise or higher-order feature interactions matter, rather than uncalibrated heuristic saliency weights.
- **Additive EBM distillation and Causal Probabilistic Circuits (`#1181`):** When distilling teacher distributions into lightweight scorers/verifiers or running tractable probabilistic queries and structured constraints, prefer KL-decomposed additive EBMs and `ProbabilisticCircuit` / `CausalPC` exact inference (`sum-product`, `EVI`, `MAR`, `MPE`, intervention `do(...)`) once landed over ad-hoc Monte Carlo approximations.

## Real-model runs

Anything that loads a real model — a benchmark, a quality or memory measurement, a passkey check, a parity run — runs from Swift: `PerformanceBenchmark`, a Swift test gated on `BASALT_E2E*` environment variables, or a `scripts/*.swift` runner. A shell script may only launch it; it does not loop over models, parse output or decide pass/fail.

The runner:

- downloads models through Basalt's native Hugging Face Xet downloader (`basalt models download <repo>`) — or the authenticated Hugging Face CLI (`HF_XET_HIGH_PERFORMANCE=1 hf download <repo>`, after `hf auth login` or with `HF_TOKEN`) — rather than slow single-connection or unauthenticated transfers;
- checks the model snapshot is complete before loading it (`basalt models inspect <model>`), and fails instead of measuring a half-downloaded model;
- writes one timestamped line per step — model, mode, parameters, result — to a log file under `logs/` and to stdout;
- logs every failure (a thrown error, a failed precondition, running out of memory, a missing snapshot) with the step it happened in, and exits non-zero when any step failed; a run that skips a step says so in the log;
- records the commit, the model repo and revision, and the machine (chip, memory) next to the results;
- holds the GPU for one model at a time, so parallel runs on one Mac don't skew each other's numbers.

Shell pipelines lose exit statuses and stderr, `tail` hides a crash in the middle of a log, and a killed wrapper leaves an orphaned process holding the GPU. A Swift runner keeps the error next to the result it invalidates.

Measure more than one model family. A claim about speed or quality names the models it was measured on; a feature that disables itself on some architectures (hybrid SSM, sliding-window, multimodal) is also run on one of those to show the fallback gives the same output.

## Coverage

- **Changed lines are tested.** Build and run tests locally with `--enable-code-coverage`, then run `scripts/check_changed_coverage.swift` to compare the `llvm-cov export` JSON with the diff against the PR base. It lists, per changed file in `Sources/`, the added executable lines no test ran, and fails when fewer than 60% of them ran (#316). 60% leaves room for lines a unit test cannot reach (CLI and UI glue, Metal-only and real-model-only branches); it rises as PRs show the usual numbers:

  ```bash
  swift test --enable-code-coverage
  swift scripts/check_changed_coverage.swift "$(swift test --show-codecov-path)" origin/main
  ```
- **Mutation testing is on demand, not in CI.** Each mutant is a rebuild and a test run, so run it on the files a change is about, when a suite's strength is in question:

  ```bash
  brew install muter-mutation-testing/formulae/muter
  muter init
  muter --files-to-mutate Sources/BasaltCore/ToolCallGate.swift
  ```

  `muter init` writes `muter.conf.yml` (keep it local; check that it runs `swift test`). A surviving mutant is a missing assertion: name it in the PR or add the test.

## Defect journal and anti-recurrence protocol

Every audit, regression fix, spec review, PR review, post-model Gate C run, and test-method audit follows `.claude/skills/defect-journal/SKILL.md` (`jj`-first workflow) and runs through `swift scripts/defect_journal.swift`:

- **Local journal stays gitignored (never committed or pushed):** findings and fixes are recorded via `record` into `.basalt/defect-journal.jsonl`, which is ignored by `.gitignore`. Verify before any push with `swift scripts/defect_journal.swift verify-gitignore`.
- **Mandatory post-PR skill update:** after every consolidated audit or wave PR merges, update `.claude/skills/defect-journal/SKILL.md` (mirrored at `.agents/skills/defect-journal/SKILL.md`), `scripts/defect_journal.swift`, and this section with any newly discovered defect classes before launching the next wave so agents do not repeat them.
- **Anti-recurrence rules (`DJ-1`–`DJ-18`):** cover full format/bias/scale matrices (`scale != 1.0`, `.mxfp4`/`.mxfp8` + `bias` in `resolveBase`, `.nvfp4` + `globalScale` / `precision == .source`, dequantized `Embedding` reads instead of raw `.weight`, re-freezing `Quantized` + `NF4Linear`/`NF4SwitchLinear` via `reFreezeQuantizedModules` after `unfreeze()`, odd-width `uint16` packs, `SwitchLinear` OOB bias masking, NCHW/NHWC parity, converter fast paths requiring `recipe == .rtn && !qatRefine`), single shared helpers (no duplicated `if linear.mode == .affine`, asymmetric `"language_model."` prefix paths, unverified `config.json` keys instead of native loader keys `"qtip_quantization"`/`"qat_static_activations"`/`"quantization_config"`, or inconsistent `encodeWithBOS`/`fuseWeightNorm`), MLX/NIO/IO runtime contracts (`@ParameterInfo`, use `FlintModel.applyLeafModuleUpdates` instead of partial-layer `MLXNN.quantize(filter:)` on heterogeneous dense+MoE layers, `train(false)` in inference-kernel parity tests, pad `valueAndGrad` training batches to width `>= 8` with zero mask to avoid SDPA vector-kernel VJP crash, FP32 & head-aware sliding checks plus remainder scratch bounds on prefill, keep new Metal kernels opt-in until real-model wall-time beats unfused, baseline vs method perplexity on identical `qmm`/`qmv` forward path, slot-by-slot `ArraysCache` rollback instead of `.state =`, preserve `.pathExtension` before `.resolvingSymlinksInPath()`, `O_NOFOLLOW` + `fstat(S_IFREG)` + safe segments, `startIndex`-safe `Data` slicing & `ensureRemainingBytes` before `reserveCapacity`, streaming shard compaction, sidecar exclusion, EXIF/per-axis bounds, `root.train(true)` + `defer`, `SafeHTTP1Server`), `#546` & security surfaces (no deprecated Optional `@Option` defaults `var x: T? = ...`, `APIKeyAuthenticator.adminExactPaths` + inline `xray_trace` + `JSONNestingLimitMiddleware`, caller precondition checks before profile synthesis, fail-fast feature flags, `0o600` files, path/YAML/holdout isolation, local JSON editor `skipSpecialTokens: false` + pending stream reasoning evaluation), numerics (`stepCount > 0`, `gradAccum > 1`, `Double`, `p > 0` KLD, `.float32` before L2/audio/STFT/GRN, post-max `log2e`, `-120...0` `log_g` clamp, `maximum(sqrt(sumSq), 1e-12)`, DKE anchor/tau separation, suffix-matched `endTokenSequences`, empty `[0, K]`/`NaN` guards, pre-`vjp` `eval(self)`), `#300` concurrency/cancellation/post-`await` re-validation/monotonic LRU epoch tokens (never `count`-only checks)/shared drain `Task`/shielded rollback/private-clone CoW/`MambaCache` replay hooks without `Task.sleep`, `jj` detached-`HEAD` awareness (`DJ-7`: re-run `check_size_limits` after `jj new` wave merges and run `check_quality_metrics.swift` with no positional args), Unicode-safe String slicing (`DJ-8`: never reuse `.lowercased()` `String.Index` ranges on the original `String`), subprocess pipe safety (`DJ-9`: never leave `PIPE`/`Pipe()` undrained on spawned `Basalt serve` processes or read stderr before `terminate()` + `wait()`), fail-closed safety guards & cache invalidation on weight swaps (`DJ-10`: never let `try? -> nil` pass a collapse guard; always invalidate `QATAdapterLinear` inference caches inside `withCachedInference` on parameter/adapter swaps), canonical directory GPU locking & `defer`-safe exits (`DJ-11`: acquire `/private/tmp/basalt-gpu.lock` via `mkdir` + `owner` PID file instead of `open("w")` + `flock`, pass an isolated child `BASALT_GPU_LOCK` when spawning `swift test`, and never call `exit(...)` inside a scope that registered `defer` cleanup), Swift 6.4 / cache-key / Metal constant-address-space safety (`DJ-12`: never cast reflected `Mirror` child `.value` to Swift function closures which trigger Swift 6.4 thunk `SIGBUS`, never use `ObjectIdentifier` as an immutable content key on mutable cache nodes — use monotonic `UInt64` generation IDs, and never hardcode `const device T*` in MLX `metal_kernel` C++ helpers for inputs that can have `< 8` elements because MLX binds `< 8`-element inputs to `constant` address space), model-state / 26B–35B layer-swap / trace-invalidation discipline (`DJ-13`: thread `LMOutput.state` across prefill/warmup/decode loops so `MLXVLM.Qwen35` preserves `ropeDeltas`, resolve layers by `[String]` path per step instead of retaining `[(_, Module)]` across 26B–35B layer-swap loops before `Memory.clearCache()`, always call `root.invalidateCompiledTraces()` after `update(modules:)` swaps, and verify live module identity + tensor handle freshness before temporary swaps), fail-closed code execution / subprocess sandbox isolation / media amplification bounds (`DJ-14`: default untrusted code-sandbox endpoints/tools to `allowCodeSandbox = false` + HITL-gated, forbid caller image overrides and empty test harnesses, harden containers with `--pull=never`/`--cap-drop=ALL`/`--security-opt=no-new-privileges`/`--pids-limit`/`--read-only`/`--init`, set scrubbed `process.environment` + bounded pipes + immediate stop/`-pgid` escalation without blocking concurrency threads in `readDataToEndOfFile()`, bound audio sample rates `8_000...192_000` Hz and projected output samples, fail closed on empty allowlists, and check exact route limits before prefix paths), untrusted JSON/GraphQL parsing / `OrderedJSON` duplicates / guard-clause schemas / strict weak orders (`DJ-15`: never pass JSON scalars or treat `NSNull` as absent (`!(rawMeta is NSNull)` on safetensors `__metadata__`) in `JSONSerialization` / header parsing, never call `Dictionary(uniqueKeysWithValues:)` on `OrderedJSON.object` members or untrusted keys, bound GraphQL/JSON/regex/combinator parsing before execution and never swallow encode failures with `(try? encoder.encode(...)) ?? Data()`, pair strict schemas with `Decodable` guard clauses, and keep `.sort` comparators exact strict weak orders without `epsilon > 0`), pre-open containment / pre-allocation / throwing-solver / non-conforming JSON hygiene (`DJ-16`: enforce allowed-root containment + `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat(S_IFREG)` before reading external artifacts/heads, validate header dims/bounds before allocating checkpoints or `CGImage` pixels + apply EXIF orientation, propagate WLS/Shapley solver errors without `try?` silent fallbacks or double importance-sampling weights, and enable `.convertToString` non-conforming float encoding on log-prob/circuit JSON endpoints), MLX `@ParameterInfo` aliasing / empty-tensor `ModelProbe` / `withBasaltForwardProbe` / contained HF Hub symlinks (`DJ-17`: never share one `MLXArray` instance across multiple `@ParameterInfo` fields or store snapshots without `stopGradient`, guard `text.count >= 2` and `rawLogits.size > 0` plus `skipsTeacherForcedProbe` in `ModelProbe`, bind `withBasaltForwardProbe` + `cacheIsHybrid` for Basalt-native `Model X-Ray (Glass-Box)` traces and 2-turn `kv_inspect`, and validate HF `snapshots -> blobs` symlinks stay inside allowed roots), and checkpoint-wide Conv2d layout inference / Metal fast-math E8M0 pre-scaling / real-task Gate C (`DJ-18`: infer 4D Conv2d NCHW/OHWI checkpoint-wide instead of trusting `metadata["format"] == "mlx"`, remap/filter component MACaQ/VAE manifests before install, pre-scale small normal float32 values `< 1.0f` by `16.0f` (`exp - 4`) and divide `v / sc` without `1.0f / sc` in Metal E8M0 kernels + exact E2M1 round-half-to-even + 3D MoE MACaQ GGUF untransform, and verify real-task visual/domain outputs before closing model support).
- **Swift CLI entrypoints for all protocol stages:**
  ```bash
  swift scripts/defect_journal.swift verify-gitignore
  swift scripts/defect_journal.swift checklist --stage spec-review
  swift scripts/defect_journal.swift checklist --stage code-review
  swift scripts/defect_journal.swift checklist --stage post-model
  swift scripts/defect_journal.swift checklist --stage test-methods
  swift scripts/defect_journal.swift rules
  swift scripts/defect_journal.swift scan --vcs jj --base main@origin
  swift scripts/defect_journal.swift record --stage audit --rule DJ-1 --severity p1 --title "..." --files "..." --problem "..." --fix "..." --root-cause "..." --prevention "..."
  swift scripts/defect_journal.swift report --format markdown
  ```

## CI policy & PR queue

- **Draft PRs skip CI completely.** Open work-in-progress changes as Draft pull requests (`gh pr create --draft`). Draft PRs never trigger self-hosted runners or fast-check jobs.
- **PR CI runs fast checks only.** For active (non-draft) PRs (`opened`, `synchronize`, `reopened`, or `ready_for_review`), GitHub Actions runs only fast hygiene checks (`No Comments`, `Size Limits`, `Concurrency Hatches`, `Quality Metrics`, `README Models`, `Changed Coverage Checker`, `Security Audit`, and `Homebrew Formula` when touched).
- **Unit, TSan, coverage, E2E, and real-model tests run locally.** `Unit Tests`, `TS Epic Tests`, `Model Compatibility Tests`, `Acceptance Gate`, `Parity Script`, and `ARC-AGI Sandbox` do not run automatically on PRs (`workflow_dispatch`, push to `main`, or nightly `schedule` only). Run and attach local verification before moving a PR out of Draft:
  1. `swift build -Xswiftc -warnings-as-errors` and `swift build -c release -Xswiftc -warnings-as-errors`
  2. `SWT_EXPERIMENTAL_MAXIMUM_PARALLELIZATION_WIDTH=6 swift test --enable-code-coverage` and `swift scripts/check_changed_coverage.swift "$(swift test --show-codecov-path)" origin/main`
  3. ST-0024 repetition (`swift test --maximum-repetitions 10 --repeat-until fail --filter <SuiteName>`) and `--sanitize=thread` triage for concurrency/async changes
  4. Real-model zero-regression verification on cached models (`PerformanceBenchmark`, `BASALT_E2E=1`, or `scripts/parity.swift` across at least two families plus Gemma 4) for inference, model, KV-cache, or quantization changes.
- **At most 3 active (non-draft) PRs at a time.** Keep remaining PRs in Draft until the active PRs are reviewed, verified on real models for zero regressions, and merged into `main`.

## Pull requests

- Keep active non-draft PRs `≤ 3`; keep additional PRs in Draft until active PRs land.
- One issue per PR; link it with `Closes #N`.
- No function or file over the limits in "Size and complexity", and none already over them grown.
- `swift build --build-tests`, `swift build -c release -Xswiftc -warnings-as-errors`, `swift test`, changed-line coverage (`>= 60%`), and TSan triage pass locally before moving a PR out of Draft (run `./scripts/build_metal.swift --skip-unsupported` once if MLX reports a missing metallib). Run the full suite with `SWT_EXPERIMENTAL_MAXIMUM_PARALLELIZATION_WIDTH` set to half the cores: MLX evaluates under one mutex, and more parallel tests only park cooperative threads on it until live-server tests hit their time limits (#427).
- A test that guards against nondeterminism (sampling parity, speculative exactness, concurrency) runs with repetitions (ST-0024: `swift test --maximum-repetitions 10 --repeat-until fail --filter <SuiteName>`) before it is trusted.
- Behaviour changes come with a test that fails without the change; check changed-line coverage locally before marking Ready.
- No new concurrency hatch outside `scripts/concurrency-hatches.allow`, and no stale line left in it.
- Fast-check quality metrics (`swift scripts/check_quality_metrics.swift`, CI: `.github/workflows/quality-metrics.yml`) pass on Ubuntu: 0 `XCTestCase` / global `MLXRandom.seed(`, all `Sources/` files ≤ 600 lines (matching `check_size_limits.swift`'s newline count), 1:1 EN/RU `Localizable.strings` parity, 40-char SHA-pinned external GitHub Actions + OSV scan, and the `Sources/` crash-trap ratchet (`fatalError(`, `try!`, `as!` ≤ `maxCrashTraps` in `scripts/check_quality_metrics.swift`; lower the default when removing a site, or raise `--max-crash-traps` in `.github/workflows/quality-metrics.yml` only with a written reason in the PR).
- Claims that need a real model (speed, output quality, zero regression) are verified on cached real models before merge and link the runner's log (see Real-model runs); unmeasured claims are explicitly marked unverified.

## Documentation translations

English (`README.md` and `docs/*.md`) is the canonical source of truth. Localized copies live in `README.<lang>.md` and `docs/i18n/<lang>/*.md` for `ru`, `zh`, `es`, `fr`, `ja`, `de`, `ko`, `id`, `ar`, and `sw`, tracked by SHA-256 digests in `docs/i18n/.manifest.json` (`Sources/BasaltCore/DocsTranslationCore.swift`).

When you edit an English doc:

1. **Check which translations became stale:**
   ```bash
   swift scripts/translate_docs.swift --check
   ```
2. **Start a local specialized translation stack** (TranslateGemma / HY-MT1.5 via Basalt Compose; see `docs/examples/compose/translate.yaml`):
   ```bash
   basalt compose up -f docs/examples/compose/translate.yaml
   ```
3. **Auto-translate stale or missing locales** (code fences, inline code, URLs, badges, and `Fixtures/golden/*.json` links are preserved automatically):
   ```bash
   swift scripts/translate_docs.swift --locales ja,ko,id --endpoint http://127.0.0.1:8080/v1 --model default
   ```
   Use `--dry-run` to preview the file and chunk plan without calling the endpoint, or `--sync-manifest` after manual translation edits.
4. **Verify golden-tested model links across all READMEs:**
   ```bash
   swift scripts/check_readme_models.swift
   ```

## Fine-tuning and upcycling method selection (Monograph 2)

Do **not** default to vanilla LoRA (`q/v`-only, random init, single LR, `α/r` scaling) when fine-tuning, distilling, or upcycling models in Basalt or on Colab/Nebius. Choose the method by **price (VRAM / GPU-hours), parameter/artifact size, and quality** from [Monograph 2](docs/monograph/finetune.ru.md):

| Workload / Constraint | Preferred Method (Monograph 2) | Why (Price / Size / Quality) | Avoid as Default |
|---|---|---|---|
| **Architectural upcycling / heavy structural shift** (e.g. PHOTON, hybrid layers, continued pretraining) | **8-bit `GaLore` / `Q-GaLore` / `GRASS`** (full-rank projected optimizer) | Full-rank updates across 100% of weights with **−63% total VRAM** and **−82.5% optimizer states** (`7B` in ~22 GB vs 58 GB BF16 AdamW); avoids low-rank PPL ceiling | Vanilla LoRA (plateaus early under structural compression) |
| **BF16 SFT / domain adaptation (best quality per GPU-hour)** | **`DoRA` + `PiSSA` (or `OLoRA`) + `rsLoRA` + `LoRA+` (`η_B = 16·η_A`)** on **all-linear** layers | Magnitude/direction split + principal-subspace SVD init + `α/√r` + asymmetric LR (`+3–4 pp` over vanilla LoRA, 2–3× faster convergence, zero inference overhead after merge) | Vanilla LoRA (`q/v`-only, single LR) |
| **VRAM-tight 4-bit SFT / distillation** (`9B–70B` on 1× L4/A100/24 GB Mac) | **`QPiSSA` / `QDoRA` + `rsLoRA` + `LoRA+`** (or **`LoftQ`** for 2-bit) | 4-bit base (~4.3 GB static for 7B, ~42.8 GB for 70B); `QPiSSA` beats `QLoRA` by `+4.3 pp` on GSM8K 70B with `−20%` quant error | Plain `QLoRA` when `QPiSSA`/`QDoRA` is available |
| **Adaptive rank / heterogeneous layer sensitivity** | **`AdaLoRA`** or **`LR-LoRA` / `HiRA`** | Allocates rank where sensitivity is highest (`LR-LoRA`: `88.22` vs `85.24` vanilla LoRA on LLaMA3-8B) | Uniform fixed-rank LoRA |
| **Quantization-aware distillation to 4-bit (`NVFP4` / `MXFP4` / `PV-MACaQ`)** | **`QAD` (`QATFactory`)** or **`PV-Tuning` + `MACaQ`** | Recovers `+3.5` to `+9.6 pp` over PTQ on native 4-bit (`Qwen3.5-9B`); zero runtime overhead | Unrefined PTQ at ≤4-bit |
| **Reasoning / verifiable rewards (RLVR)** | **`DAPO`** (or `GRPO` / `GDPO`) with all-linear low-rank (`r = 1–16`) | `DAPO` lifts AIME 2024 from `30%` (naive GRPO) to `50%` with entropy control and token-level loss | Pure SFT memorization or naive GRPO |
| **Ultra-compact multi-tenant adapters** | **`VeRA`** (~1M trainable params) or **`DARE` + `TIES-Merging`** | Minimal storage per tenant with clean adapter composition | Storing full checkpoints per task |
| **Long-context adaptation (`32K–65K`)** | **`LongLoRA` (`S²-Attn`)** + `GaLore`/`DoRA` | Cuts attention FLOPs at 65K from `72.2%` to `39.4%` without full-attention OOM | Full-attention FFT |

Vanilla LoRA is acceptable only as an explicit **baseline comparison** in benchmarks or when an upstream framework lacks support (document why in the run log).

## Colab model training, merging, and HF publishing

When fine-tuning, upcycling, or distilling models on Google Colab (e.g. `TranslateGemma-4`, `PHOTON`) and packaging them for Basalt on Apple Silicon, pick the training method from the Monograph 2 table above, decouple GPU work from BF16 weight merging, and avoid pulling full BF16 checkpoints onto the local Mac SSD:

1. **Train with the Monograph 2 preferred method on GPU (`L4` / `A100` / `H100`) and publish checkpoints/adapters first** (e.g. `8-bit GaLore` for structural upcycling, or `DoRA`+`PiSSA`+`rsLoRA`+`LoRA+` / `QPiSSA` for SFT — ~100 MB adapter safetensors + `adapter_config.json` + tokenizer + `README.md` with `model-index` YAML). Always wrap sessions with `set -euo pipefail` and `trap 'colab stop -s <name> || true' EXIT`.
2. **Merge BF16 and upload directly from Colab CPU high-RAM (`colab new -s <name> --high-mem`):**
   - CPU high-RAM (~53 GB RAM, ~0.07 CU/hr) allocates immediately without waiting on GPU pool capacity (`503 Service Unavailable`).
   - Run `PeftModel.from_pretrained(...).merge_and_unload()` in `bfloat16` on CPU, save 4 GB safetensors shards, and upload straight from Colab to Hugging Face Hub over datacenter bandwidth (no 24+ GB transfer to the Mac).
3. **Append official benchmarks in a follow-up commit:** run `WMT24++` / `FLORES+` (`sacrebleu` `chrF++` + `Unbabel/wmt22-comet-da` / `MetricX-24`) when a GPU slot is available and push the `.jsonl` predictions + updated `model-index` YAML to the already-live HF repo.
4. **Convert to MLX on Mac from Hugging Face:** pull only when building the compact Apple Silicon MLX quant (`basalt models convert <org>/<model> --to macaq:affine:4:64 --output ...`), keeping local disk usage to ~7 GB instead of 24+ GB.

## Community verification for > 81B models

The maintainer test bench is a 24 GB Apple Silicon Mac (`≤ 81B` quantized / streamed fits locally). Models exceeding **81B total parameters** (e.g., `Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) ship with unit and tiny-fixture parity (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) and depend on **community real-weight runs** on 64–512 GB Apple Silicon systems (or large-NVMe `--expert-streaming` setups).

Open a [Community Model Verification issue](.github/ISSUE_TEMPLATE/community-model-verification.yml) or paste the completed template below into the model's tracking issue:

````markdown
### Real-Weight Verification Checklist (`> 81B` / Community Run)

- **Tracking Issue / PR:** `#<issue_number>`
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit | ...`, revision `<sha_or_main>`)
- **Hardware & OS:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <version>`, NVMe free `<GB>`
- **Basalt Build:** `v0.18.0+` / commit `<git_sha>` (`basalt --version`)
- **Launch Command:**
  ```bash
  basalt serve --model <org/repo> [--expert-streaming --expert-cache-gb <GB>]
  ```

#### Pass / Fail Gates
- [ ] Zero stub/fallback mode (real safetensors/GGUF/bslt weights materialized)
- [ ] `basalt explain <model>` UMA projection verified (`total <= 0.85 * working_set`)
- [ ] Zero OOM / jetsam / Metal command-buffer errors (`swap = 0 MB` for resident, or bounded swap for streaming)
- [ ] Zero `NaN` / `Inf` (`nonfinite_markers = 0`)
- [ ] Output is coherent across multi-turn prompts and tool/reasoning formatting
- [ ] Second turn / prefix-cache reuse verified (TTFT drops without corrupted tokens)

#### Measured Metrics

| Metric | Value | Notes / Context Length |
|---|---|---|
| Prefill speed (`64 / 512 / 4K / 32K` tok/s) | | |
| Decode speed (`tok/s`) | | |
| TTFT / ITL (`ms`) | | |
| Resident / Active / Peak UMA (`GB`) | | `MTLDevice.currentAllocatedSize` / `basalt` telemetry |
| Swap delta (`MB`) | | |
| `--expert-streaming` Arena / SSD Read (`GB`) / Cache Hit (`%`) | | `N/A` if resident |
| `ModelProbe` PPL / Entropy / Ladder / Passkey | | attach summary if run |

<details>
<summary>Startup plan & raw telemetry log (`basalt explain` + `basalt serve` tail)</summary>

```text
<paste startup plan, hardware probe, and request telemetry lines>
```

</details>
````
