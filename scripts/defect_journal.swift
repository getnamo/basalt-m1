#!/usr/bin/env swift
import Foundation

enum JournalStage: String, CaseIterable, Codable { case specReview = "spec-review", codeReview = "code-review", postModel = "post-model", testMethods = "test-methods", audit = "audit" }
enum DefectSeverity: String, CaseIterable, Codable { case p0, p1, p2 }
enum ScanVCS: String, CaseIterable { case auto, jj, git }
struct ProtocolRule: Codable { let id, title, prevention, badPattern, goodPattern: String; let checkStages: [String] }
struct ChecklistItem: Codable { let id, stage, ruleId, prompt, command: String }
struct ScanFinding: Codable { let ruleId, file: String; let line: Int; let message, excerpt: String }
struct JournalEntry: Codable { let timestamp, stage, ruleId, severity, title: String; let files: [String]; let problem, fix, rootCause, prevention: String; let commit, jjChangeId: String? }
struct CLIError: Error, LocalizedError { let message: String; let exitCode: Int32; init(_ message: String, exitCode: Int32 = 1) { self.message = message; self.exitCode = exitCode }; var errorDescription: String? { message } }
struct ShellResult { let status: Int32; let stdout, stderr: String }

enum ProcessRunner {
    static func run(_ arguments: [String], in directory: String? = nil) throws -> ShellResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = arguments
        if let directory { process.currentDirectoryURL = URL(fileURLWithPath: directory) }
        let outPipe = Pipe(), errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        try process.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile(), errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        try outPipe.fileHandleForReading.close()
        try errPipe.fileHandleForReading.close()
        return ShellResult(status: process.terminationStatus, stdout: String(decoding: outData, as: UTF8.self), stderr: String(decoding: errData, as: UTF8.self))
    }
}

enum RulesCatalog {
    static let all: [ProtocolRule] = [
        ProtocolRule(id: "DJ-1", title: "Combinatorial Format, Bias, Scale & Source-Precision Matrix", prevention: "Preserve quantization mode (including biased .mxfp4/.mxfp8/.nvfp4 in resolveBase), bias, globalScale, directGlobalScale, non-unit scale, precision == .source, and NF4Linear/NF4SwitchLinear re-freeze after model.unfreeze() across converters, adapters, and mergers.", badPattern: "MLX.quantized(weight, groupSize: g, bits: b, mode: .nvfp4), sparseValues * scale on export, or unfreeze() re-freezing only Quantized without NF4Linear", goodPattern: "WeightConverter.encodeQuantizedTarget(..., packed: packed, base: base), unscaled SparseCOO export, and reFreezeQuantizedModules(in: model)", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-2", title: "Single Shared Helper & Bidirectional Key/Format Resolution", prevention: "Never copy-paste if linear.mode == .affine branches, asymmetric language_model. prefix lookups, stale legacy converter paths, or unverified config.json keys; verify exact config keys against native loaders (qtip_quantization, qat_static_activations, quantization_config).", badPattern: "if linear.mode == .affine { super.init(..., bias: linear.bias) } else { super.init(...) } or checking invented config.json keys", goodPattern: "Unconditional super.init(..., bias: linear.bias, ..., globalScale: linear.globalScale), symmetric key candidates, and native loader config key constants", checkStages: ["spec-review", "code-review"]),
        ProtocolRule(id: "DJ-3", title: "MLX-Swift, Foundation & SwiftNIO Runtime Contracts", prevention: "Avoid @ParameterInfo post-init .bias = mutation, clamp DoRA normSq >= 1e-16 inside stopGradient, force root.train(true) with defer, resolve HF symlinks, install injected biases in all native loaders, enforce FP32/head-aware sliding & remainder scratch bounds on prefill, use FlintModel.applyLeafModuleUpdates instead of partial-layer MLXNN.quantize(filter:) on heterogeneous dense+MoE layers, and use BasaltHTTPServer.http1().", badPattern: "layer.bias = linear.bias, partial-layer MLXNN.quantize(filter:) leaving index 0 dense unquantized, or remainder chunking bypassing scratch limits", goodPattern: "StaticW4A8Linear(replacing: QuantizedLinear(..., bias: linear.bias), ...), FlintModel.applyLeafModuleUpdates, and shardURL.resolvingSymlinksInPath()", checkStages: ["spec-review", "code-review", "post-model"]),
        ProtocolRule(id: "DJ-4", title: "End-to-End Surface Wiring & Conflict Matrices (#546)", prevention: "Wire every option consistently across CLI, Compose, REST, MCP, BasaltApp/L10n, and Engine requests without hardcoded overrides like scale: 20.0 or deprecated Optional @Option defaults (var x: T? = ...), and test explicit mutual exclusions.", badPattern: "AdapterTemplate.lora(rank: rank, scale: 20.0) or @Option(...) var x: Int? = nil", goodPattern: "distributed.buildRequest(..., adapterScale: try adapter.resolvedLoRAScale(rank: rank)) and @Option(...) var x: Int?", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-5", title: "Step-0 Initialization, GradAccum & Floating-Point Numerics", prevention: "Guard lazy step-0 buffers with stepCount > 0, test gradAccumSteps > 1 parity, accumulate normalization stats in Double, keep DKE anchor/tau margins above background noise, and suffix-match multi-token endTokenSequences cleanly.", badPattern: "let hasEMA = config.emaDecay != nil or full-array equality on endTokenSequences", goodPattern: "let hasEMA = config.emaDecay != nil && stepCount > 0 and suffix matching on endTokenSequences", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-6", title: "Concurrency (#300), Cancellation & Deterministic Time", prevention: "Re-validate monotonic epoch/adapter/cacheFence (not count alone) after every await or LRU eviction, wrap critical teardown in withTaskCancellationShield, release resources via consuming close(), inject Clock instead of Task.sleep, and run pure-CPU TSan.", badPattern: "try await Task.sleep(for: .milliseconds(25)) in Tests/, unshielded release, or count-only cache staleness checks", goodPattern: "Injected Clock in Tests/, monotonic epoch/generation checks on LRU stores, withTaskCancellationShield teardowns, and swift test --sanitize=thread", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-7", title: "Jujutsu (jj) Audit & Consolidation Discipline", prevention: "Use isolated jj workspaces, account for detached git HEAD inside jj when scanning diffs, clean worker .build/ folders before Release consolidation, run check_quality_metrics.swift with no positional args, verify extension split filenames do not already exist before writing, re-run size/CCN checks after jj new consolidation, keep .basalt/defect-journal.jsonl gitignored, and exit early when a round hits zero defects.", badPattern: "git diff origin/main...HEAD inside jj workspace, swift scripts/check_quality_metrics.swift origin/main, or skipping consolidated check_size_limits", goodPattern: "swift scripts/defect_journal.swift scan --vcs jj --base main@origin && swift scripts/check_size_limits.swift origin/main --impact && swift scripts/check_quality_metrics.swift", checkStages: ["spec-review", "code-review"]),
        ProtocolRule(id: "DJ-8", title: "Unicode-Safe String Slicing & Index Ownership", prevention: "Never reuse a String.Index or Range<String.Index> from .lowercased() (or any transformed String) to subscript the original String; multi-scalar case folding like Turkish dotted I (U+0130) traps OOB and prefix offsets can invert ranges.", badPattern: "let lower = core.lowercased(); guard let r = lower.range(of: \" of \") else { return nil }; core[r.upperBound...]", goodPattern: "guard let r = core.range(of: \" of \", options: .caseInsensitive) else { return nil }; core[r.upperBound...]", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-9", title: "Subprocess Pipe Safety for Spawned Servers", prevention: "Never spawn Basalt serve with undrained subprocess.PIPE or Foundation Pipe() (64 KB buffer deadlock), and never call stderr.read()/availableData before terminate() + wait(); redirect stdout/stderr to a log file or /dev/null.", badPattern: "subprocess.Popen([bin, \"serve\", ...], stdout=subprocess.PIPE, stderr=subprocess.PIPE); server.stderr.read()", goodPattern: "Redirect serve stdout/stderr to a log FileHandle or DEVNULL/nullDevice; call terminate() + wait() before reading diagnostics", checkStages: ["code-review", "post-model"]),
        ProtocolRule(id: "DJ-10", title: "Fail-Closed Safety Guards & Cache Invalidation on Weight Swaps", prevention: "Never let try? swallow collapse/safety errors into nil that returns false (OK); always invalidate QATAdapterLinear inference caches inside withCachedInference on every restoreTrainable/withTrainableWeights swap.", badPattern: "guard let metric = try? evaluateCollapse() else { return false } or restoreTrainable without invalidating QATAdapterLinear caches", goodPattern: "Fail closed (return collapsed/true or propagate throw) on guard errors and call invalidateInferenceCache() on every QAT parameter swap", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-11", title: "Canonical Directory GPU Lock & No C exit() Inside defer Cleanup Scope", prevention: "Acquire /private/tmp/basalt-gpu.lock via atomic directory mkdir plus owner PID file (never open(\"w\") + flock), pass an isolated child BASALT_GPU_LOCK when spawning swift test, and never call exit(...) inside a scope that registered defer cleanup (C exit() skips defer).", badPattern: "open(GPU_LOCK_PATH, \"w\") + fcntl.flock(...) on basalt-gpu.lock, or defer { releaseGPULock() } followed by exit(1) in the same scope", goodPattern: "os.mkdir(\"/private/tmp/basalt-gpu.lock\") + write owner PID file, isolated child BASALT_GPU_LOCK for swift test, and return Int32 from main() before calling exit() outside defer", checkStages: ["code-review", "post-model"]),
        ProtocolRule(id: "DJ-12", title: "No Mirror Closure Casts, No ObjectIdentifier Content Keys & Metal Constant-Address-Space Safety", prevention: "Never cast reflected Swift function closures via Mirror(reflecting:) (as? (MLXArray) -> MLXArray triggers Swift 6.4 thunk SIGBUS); never use ObjectIdentifier as an immutable content key on mutable cache nodes (use monotonic UInt64 generation IDs); in MLX metal_kernel C++ helpers, never hardcode const device T* for inputs that can have < 8 elements (MLX binds < 8 elements to constant address space — template pointer params or pass guaranteed >= 8-element buffers).", badPattern: "child.value as? (MLXArray) -> MLXArray, ObjectIdentifier(node) as content cache key, or helper(const device T* ptr) called on < 8-element MLX input", goodPattern: "Protocol/typed property lookup instead of Mirror closure casts, monotonic UInt64 generation IDs on cache nodes, and template <typename P> helper(P ptr) or >= 8-element buffers", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-13", title: "LMOutput.state Threading, Path-Resolved Layer Swaps & Trace Invalidation + Live Freshness", prevention: "Thread LMOutput.state across prefill/warmup/decode loops (MLXVLM.Qwen35 traps without ropeDeltas); never hold [(_, Module)] references across layer-swap loops on 26B-35B models (resolve by [String] path per layer so ARC frees old weights before Memory.clearCache()); always call root.invalidateCompiledTraces() after update(modules:) swaps and verify live module identity plus tensor handle freshness before temporary swaps.", badPattern: "Ignoring LMOutput.state across decode loops, retaining all [(path, module)] across 35B layer swaps, or calling update(modules:) without invalidateCompiledTraces() and handle checks", goodPattern: "Pass output.state into subsequent model calls, resolve each layer by path before swapping, call root.invalidateCompiledTraces(), and verify live module + weight.ctx.ctx handles before temporary swaps", checkStages: ["code-review", "test-methods"]),
        ProtocolRule(id: "DJ-14", title: "Fail-Closed Code Execution, Subprocess Sandbox Isolation & Media Amplification Bounds", prevention: "Default untrusted code-execution endpoints/tools (.code, rubric_score, /v1/models/rubric/score) fail-closed (allowCodeSandbox = false) + HITL-gated, forbid caller image overrides and empty test harnesses, harden containers (--pull=never, --cap-drop=ALL, --security-opt=no-new-privileges, --pids-limit, --read-only, --init), set scrubbed process.environment + capped pipes + immediate container stop and -pgid SIGTERM/SIGKILL escalation without blocking concurrency threads in readDataToEndOfFile(), bound audio sample rates (8_000...192_000 Hz) and projected output samples, fail closed on empty allowlists, and check exact route limits before prefix paths.", badPattern: "allowCodeSandbox = true by default, Process() without process.environment, readDataToEndOfFile() on concurrency threads, if !allowed.isEmpty allowlist bypass, or unbounded audio sample-rate resampling", goodPattern: "allowCodeSandbox = false + HITL gate, process.environment = scrubbedEnvironment(), bounded readabilityHandler + -pgid kill on cancel, guard !allowed.isEmpty && allowed.contains(x), and 8_000...192_000 Hz + output sample caps", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-15", title: "Untrusted JSON/GraphQL Parsing, OrderedJSON Duplicates, Schema-to-Decodable Drops & Strict Weak Orders", prevention: "Never pass arbitrary JSON scalars (Bool, Double, NSNull) to JSONSerialization.data(withJSONObject:); exclude NSNull alongside missing keys when parsing optional JSON header objects such as safetensors __metadata__; never construct Dictionary(uniqueKeysWithValues:) from OrderedJSON.object members or untrusted keys (use uniquingKeysWith: and validate post-dedup); bound recursive parsers/validators before parsing (GraphQL lexical nesting pre-scan, InlineFragment depth/field count, $ref/combinator visit cap, regex length cap, mutation root-field cap, and never (try? encoder.encode(...)) ?? Data() returning empty HTTP 200); never pair unconstrained JSON Schema {\"type\":\"object\"} with default Decodable on guard clauses; and keep .sort comparators exact strict weak orders (no epsilon > 0).", badPattern: "Dictionary(uniqueKeysWithValues: obj.members), optional header cast failing on NSNull __metadata__, (try? encoder.encode(v)) ?? Data(), or .sort { $0.score > $1.score + 1e-6 }", goodPattern: "Dictionary(obj.members, uniquingKeysWith: { _, latest in latest }), guard !(rawMeta is NSNull), throwing try encoder.encode(v), explicit scalar JSON serialization, and exact strict weak order comparators", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-16", title: "Pre-Open Containment (O_NOFOLLOW | O_NONBLOCK), Pre-Allocation Caps, Throwing Solvers & Non-Conforming Float JSON", prevention: "Enforce allowed-root containment plus O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC and fstat S_IFREG before opening external head/artifact paths; verify safetensors/image headers (<= 512 MiB, CGImageSourceCopyPropertiesAtIndex + EXIF orientation) before allocation; never mask WLS/Shapley errors with try? or double IS weights; and set .nonConformingFloatEncodingStrategy = .convertToString on log-prob/circuit JSON encoders.", badPattern: "Darwin.open(path, O_RDONLY | O_NOFOLLOW) without O_NONBLOCK or root containment, (try? solveWLS(...)) ?? zero, or default JSONEncoder on -inf log-probs", goodPattern: "Root containment + Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), header bounds before allocation, throwing solver + .convertToString non-conforming float strategy", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-17", title: "MLX @ParameterInfo Aliasing, Empty-Tensor ModelProbe Guards, withBasaltForwardProbe & Contained HF Hub Symlinks", prevention: "Never reuse a single MLXArray instance across multiple @ParameterInfo fields (Module.update mutates parameter storage in-place) or store live weights via asType without stopGradient; guard text.count >= 2 and rawLogits.size > 0 before reshape/logSumExp in ModelProbe and register every non-AR-text model in skipsTeacherForcedProbe; bind withBasaltForwardProbe (not withForwardProbe) for Basalt-native X-Ray traces and wire custom hybrid caches into cacheIsHybrid; validate HF Hub snapshots->blobs symlinks stay contained inside allowed roots while preserving logical .pathExtension.", badPattern: "let w = MLXArray.zeros(...); _w1 = ParameterInfo(wrappedValue: w); _w2 = ParameterInfo(wrappedValue: w) or withForwardProbe(...) on Basalt-native models", goodPattern: "Construct distinct MLXArray instances per @ParameterInfo, detach snapshots with stopGradient, bind withBasaltForwardProbe, guard rawLogits.size > 0, and enforce contained snapshots->blobs symlink checks", checkStages: ["spec-review", "code-review", "post-model", "test-methods"]),
        ProtocolRule(id: "DJ-18", title: "Checkpoint-Wide Conv2d Layout Inference, Metal Fast-Math E8M0 Pre-Scaling & Real-Task Visual/Domain Gate C", prevention: "Never skip 4D Conv2d OIHW->OHWI transposition solely on metadata[format]==mlx; infer NCHW vs OHWI checkpoint-wide against expected MLX parameter shapes and remap/filter component-scoped MACaQ/VAE manifests before loading; pre-scale small normal float32 values (< 1.0f by 16.0f, exp - 4) in Metal E8M0 kernels instead of max_abs / 6.0f or 1.0f / sc reciprocals, use round-half-to-even E2M1 ties, round pre_scale to saveDType before dividing, and untransform 3D MoE MACaQ GGUFs; verify real domain outputs (image/scene-graph/VAE/video/audio/masks/2-turn kv_inspect+trace_run) before closing model support.", badPattern: "Skipping 4D Conv2d transpose on format==mlx, basalt_quant_e2m1(v, 1.0f / sc) under Metal fast-math, or closing model support on HTTP 200 load smoke alone", goodPattern: "Checkpoint-wide NCHW/OHWI inference + component manifest remapping, pre-scaled Metal E8M0 division (v / sc), and real-task visual/domain + Glass-Box Gate C verification", checkStages: ["spec-review", "code-review", "post-model", "test-methods"])
    ]

    static func matching(id: String?) throws -> [ProtocolRule] {
        guard let id, !id.isEmpty else { return all }
        let matched = all.filter { $0.id.caseInsensitiveCompare(id) == .orderedSame }
        guard !matched.isEmpty else { throw CLIError("Unknown rule id '\(id)'") }
        return matched
    }
}

enum ChecklistsCatalog {
    static let items: [ChecklistItem] = [
        ChecklistItem(id: "SR-1", stage: "spec-review", ruleId: "DJ-1", prompt: "Specify exact support matrix across affine, mxfp4, mxfp8, nvfp4, nf4, macaq-lv, sinq, precision == .source, bias != nil, and scale != 1.0.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "SR-2", stage: "spec-review", ruleId: "DJ-2", prompt: "Freeze shared seam protocols, native config.json keys, and helpers up front so parallel workers do not diverge.", command: "swift scripts/defect_journal.swift rules --id DJ-2"),
        ChecklistItem(id: "SR-3", stage: "spec-review", ruleId: "DJ-4", prompt: "Enumerate every #546 surface (CLI, Compose, REST, MCP, BasaltApp EN/RU L10n) and invalid-flag refusals.", command: "swift scripts/defect_journal.swift rules --id DJ-4"),
        ChecklistItem(id: "SR-4", stage: "spec-review", ruleId: "DJ-3", prompt: "Define TinyModel (#228) parity tolerances and objective M4 Pro real-model GO/NO-GO gates.", command: "swift scripts/defect_journal.swift checklist --stage post-model"),
        ChecklistItem(id: "SR-5", stage: "spec-review", ruleId: "DJ-7", prompt: "Partition workspace ownership cleanly for parallel jj execution and consolidation.", command: "jj workspace list"),
        ChecklistItem(id: "SR-6", stage: "spec-review", ruleId: "DJ-14", prompt: "Specify fail-closed code-sandbox defaults, container hardening, scrubbed subprocess env, audio sample-rate/amplification bounds, fail-closed allowlists, and exact-before-prefix route limits.", command: "swift scripts/defect_journal.swift rules --id DJ-14"),
        ChecklistItem(id: "SR-7", stage: "spec-review", ruleId: "DJ-15", prompt: "Specify untrusted JSON/GraphQL nesting/visit/field caps, OrderedJSON duplicate-key handling, strict guard-clause Decodable schemas, and exact strict weak ordering comparators.", command: "swift scripts/defect_journal.swift rules --id DJ-15"),
        ChecklistItem(id: "SR-8", stage: "spec-review", ruleId: "DJ-16", prompt: "Specify allowed-root containment, pre-decode header bounds, throwing solver contracts, and non-conforming -inf/nan JSON encoding.", command: "swift scripts/defect_journal.swift rules --id DJ-16"),
        ChecklistItem(id: "SR-9", stage: "spec-review", ruleId: "DJ-17", prompt: "Specify non-AR-text skipsTeacherForcedProbe registration, withBasaltForwardProbe + PromptCache hybrid hooks, contained HF snapshots->blobs symlink validation, checkpoint-wide Conv2d layout inference, and real-task domain Gate C criteria (DJ-17/DJ-18).", command: "swift scripts/defect_journal.swift rules --id DJ-17"),
        ChecklistItem(id: "CR-1", stage: "code-review", ruleId: "DJ-1", prompt: "Verify source precision, NVFP4 global_scale [E], biased .mxfp4/.mxfp8/.nvfp4 in resolveBase, odd-width uint16 packs, SwitchLinear OOB bias masking, re-freezing Quantized + NF4Linear/NF4SwitchLinear after unfreeze(), no direct .weight on quantized Embeddings, NCHW/NHWC, and RTN && !qatRefine on fast paths.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-2", stage: "code-review", ruleId: "DJ-2", prompt: "Confirm zero copied mode == .affine branches, symmetric language_model. prefix/group_size handling, verified native config.json keys (qtip_quantization, qat_static_activations, quantization_config), unified encodeWithBOS/fuseWeightNorm, and wired native loaders.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-3", stage: "code-review", ruleId: "DJ-3", prompt: "Verify zero @ParameterInfo .bias = traps, train(false) in kernel tests, FP32/head-aware sliding & remainder scratch bounds on prefill, slot-by-slot ArraysCache rollback, logical pathExtension before resolvingSymlinksInPath(), O_NOFOLLOW+fstat, startIndex-safe Data slicing + ensureRemainingBytes, streaming compaction, sidecar exclusion, and SafeHTTP1Server.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-4", stage: "code-review", ruleId: "DJ-4", prompt: "Verify CLI/Compose/MCP parity, no Optional @Option defaults (var x: T? = ...), adminExactPaths + inline xray_trace + bodyLimit(for:), caller preconditions before profile synthesis, fail-fast flags, 0o600 files, safe path/YAML/holdout isolation, and pending stream reasoning before metadata.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-5", stage: "code-review", ruleId: "DJ-5", prompt: "Check stepCount > 0, gradAccum > 1, finite Double stats, p>0 NaN-preserving KLD, float32 before l2Normalized/STFT/GRN, post-max log2(e), log_g clamp, maximum(sqrt(sumSq),1e-12), DKE anchor/tau separation, suffix-matched endTokenSequences, empty/NaN guards, pre-vjp eval(self), and pre-mutation residual argmax.", command: "swift scripts/defect_journal.swift rules --id DJ-5"),
        ChecklistItem(id: "CR-6", stage: "code-review", ruleId: "DJ-6", prompt: "Verify post-await epoch/adapter re-checks, monotonic epoch/generation tokens on LRU stores (not count alone), shielded WiredMemoryTicket/lease/overlay/adapter rollback, shared drain Task for finish(), private-clone CoW, MambaCache replay hooks, and consuming close().", command: "swift scripts/check_concurrency_hatches.swift"),
        ChecklistItem(id: "CR-7", stage: "code-review", ruleId: "DJ-7", prompt: "Verify zero comments, size/CCN limits, local defect journal gitignore, jj workspace hygiene, and post-PR defect-journal skill/checklist update.", command: "swift scripts/defect_journal.swift verify-gitignore && swift scripts/check_no_new_comments.swift origin/main"),
        ChecklistItem(id: "CR-8", stage: "code-review", ruleId: "DJ-8", prompt: "Verify Unicode-safe String slicing: never subscript an original String with Range<String.Index> from .lowercased(); use .caseInsensitive range(of:) on the original String.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-9", stage: "code-review", ruleId: "DJ-9", prompt: "Verify spawned Basalt serve processes in scripts/ redirect stdout/stderr to a log file or /dev/null (no undrained PIPE/Pipe()) and call terminate() + wait() before reading stderr.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-10", stage: "code-review", ruleId: "DJ-10", prompt: "Verify fail-closed safety/collapse guards (no try? -> nil returning false/OK) and QATAdapterLinear inference-cache invalidation on every restoreTrainable/withTrainableWeights swap.", command: "swift scripts/defect_journal.swift rules --id DJ-10"),
        ChecklistItem(id: "CR-11", stage: "code-review", ruleId: "DJ-11", prompt: "Verify canonical directory GPU lock (/private/tmp/basalt-gpu.lock via mkdir + owner PID file, isolated child BASALT_GPU_LOCK when spawning swift test) and zero exit(...) calls inside defer cleanup scopes.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-12", stage: "code-review", ruleId: "DJ-12", prompt: "Verify zero Mirror closure casts (.value as? (...) -> ...), monotonic UInt64 generation IDs instead of ObjectIdentifier content keys on mutable cache nodes, and templated/padded pointer params in MLX metal_kernel helpers for < 8-element inputs.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-13", stage: "code-review", ruleId: "DJ-13", prompt: "Verify LMOutput.state threading across prefill/warmup/decode loops, path-based per-layer resolution (no retained [(_, Module)] across 26B-35B layer swaps), invalidateCompiledTraces() after update(modules:), and live module + tensor handle freshness before temporary swaps.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-14", stage: "code-review", ruleId: "DJ-14", prompt: "Verify fail-closed code-sandbox defaults (allowCodeSandbox = false) + HITL gate, no caller image overrides or empty harnesses, container hardening (--pull=never/--cap-drop=ALL/--read-only/--pids-limit/--init), scrubbed process.environment + capped pipes + immediate -pgid kill on cancel, audio sample-rate (8_000...192_000 Hz) & output-sample caps, fail-closed empty allowlists, and exact-before-prefix route limits.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-15", stage: "code-review", ruleId: "DJ-15", prompt: "Verify explicit JSON scalar encoding (no JSONSerialization on scalars), uniquingKeysWith: on OrderedJSON.object members, pre-parse GraphQL lexical nesting/InlineFragment/mutation/$ref/regex caps, no (try? encoder.encode(...)) ?? Data() empty HTTP 200, strict guard-clause Decodable schemas, and exact strict weak order .sort comparators.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-16", stage: "code-review", ruleId: "DJ-16", prompt: "Verify pre-open root containment + O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC + fstat S_IFREG, pre-allocation header bounds (<= 512 MiB, CGImageSourceCopyPropertiesAtIndex + EXIF), throwing solvers without try? or doubled IS weights, and .convertToString on log-prob/circuit JSON.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-17", stage: "code-review", ruleId: "DJ-17", prompt: "Verify distinct MLXArray instances per @ParameterInfo (no shared-instance aliasing), stopGradient snapshots, ModelProbe empty-tensor guards + skipsTeacherForcedProbe, withBasaltForwardProbe + cacheIsHybrid, and contained HF snapshots->blobs symlink checks.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "CR-18", stage: "code-review", ruleId: "DJ-18", prompt: "Verify checkpoint-wide Conv2d NCHW/OHWI inference (never trusting format==mlx), component-scoped MACaQ/VAE manifest remapping, pre-scaled Metal E8M0 kernels (no max_abs/6.0f underflow or 1.0f/sc reciprocal), exact E2M1 round-half-to-even, 3D MoE MACaQ GGUF untransform, and saveDType pre_scale rounding.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "PM-1", stage: "post-model", ruleId: "DJ-3", prompt: "Run sequential Release checks under GPU lock on >= 2 model families plus Gemma 4 with symlinked HF snapshots.", command: "swift build -c release -Xswiftc -warnings-as-errors"),
        ChecklistItem(id: "PM-2", stage: "post-model", ruleId: "DJ-1", prompt: "Exercise non-default recipes (dora+qad, qarl, biased mxfp4/mxfp8/nvfp4, nf4 revert, scale != 1, sinq) and verify models inspect --json.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "PM-3", stage: "post-model", ruleId: "DJ-3", prompt: "Capture /api/v1/stats and /v1/telemetry/frontier confirming total_non_finite_count == 0 and no recurrent saturation.", command: "swift scripts/defect_journal.swift checklist --stage post-model"),
        ChecklistItem(id: "PM-4", stage: "post-model", ruleId: "DJ-4", prompt: "Verify negative HTTP/CLI paths return clean HTTP 400 or CLI exit 64 refusals without traps.", command: "swift scripts/defect_journal.swift rules --id DJ-4"),
        ChecklistItem(id: "PM-5", stage: "post-model", ruleId: "DJ-9", prompt: "Verify benchmark/gate scripts launching Basalt serve redirect stdout/stderr to log files or /dev/null and terminate before collecting diagnostics.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "PM-6", stage: "post-model", ruleId: "DJ-11", prompt: "Verify benchmark/gate scripts acquire /private/tmp/basalt-gpu.lock via directory mkdir + owner PID file, pass isolated child BASALT_GPU_LOCK to swift test, and never call exit() inside a defer cleanup scope.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "PM-7", stage: "post-model", ruleId: "DJ-14", prompt: "Verify code-sandbox endpoints fail closed by default, audio endpoints reject out-of-range sample rates/amplification bombs, and malformed/deeply-nested GraphQL/JSON returns clean 4xx without traps or silent empty 200 (DJ-14/DJ-15).", command: "swift scripts/defect_journal.swift rules --id DJ-14"),
        ChecklistItem(id: "PM-8", stage: "post-model", ruleId: "DJ-16", prompt: "Verify SSD [1] placeholder PLE and Qwen4GDNCache checkpoints pass Gate C, /v1/xray/* appears in OpenAPI with -inf JSON serialization, and outside-root/oversized heads return 400/413.", command: "swift scripts/defect_journal.swift rules --id DJ-16"),
        ChecklistItem(id: "PM-9", stage: "post-model", ruleId: "DJ-18", prompt: "Verify real-task visual/domain outputs (image->scene-graph, VAE decode, 3D video frames, audio waveform, SAM3 masks, U-Net layer order) and 2-turn Glass-Box kv_inspect + trace_run on every new model family before release (DJ-17/DJ-18).", command: "swift scripts/defect_journal.swift rules --id DJ-18"),
        ChecklistItem(id: "TM-1", stage: "test-methods", ruleId: "DJ-1", prompt: "Include parameterized matrix cases for scale = 2.5, biased .mxfp4/.mxfp8/.nvfp4, NF4Linear/NF4SwitchLinear revert freeze, precision == .source, and symlinked shards.", command: "swift scripts/defect_journal.swift rules --id DJ-1"),
        ChecklistItem(id: "TM-2", stage: "test-methods", ruleId: "DJ-5", prompt: "Test step == 0 lazy initialization/rebalance, gradAccumSteps > 1, zero-row NaN safety, Unicode I-dot / inverted-range slicing (DJ-8), fail-closed collapse errors (DJ-10), and QAT cache invalidation on weight swaps.", command: "swift scripts/defect_journal.swift rules --id DJ-5"),
        ChecklistItem(id: "TM-3", stage: "test-methods", ruleId: "DJ-6", prompt: "Avoid Task.sleep; use injected Clock, deterministic continuations, count-preserving LRU epoch invalidation tests, --maximum-repetitions, and pure-CPU --sanitize=thread.", command: "swift scripts/defect_journal.swift scan --vcs jj"),
        ChecklistItem(id: "TM-4", stage: "test-methods", ruleId: "DJ-4", prompt: "Assert exact serialized config/artifact/telemetry values plus invalid-flag refusals, and verify changed coverage >= 60%.", command: "swift scripts/check_changed_coverage.swift \"$(swift test --show-codecov-path)\" origin/main"),
        ChecklistItem(id: "TM-5", stage: "test-methods", ruleId: "DJ-12", prompt: "Test monotonic UInt64 cache generation IDs on mutable nodes, < 8-element metal_kernel inputs, LMOutput.state threading on MLXVLM.Qwen35, and live module/tensor-handle bypass on swaps & in-place updates (DJ-13).", command: "swift scripts/defect_journal.swift rules --id DJ-12"),
        ChecklistItem(id: "TM-6", stage: "test-methods", ruleId: "DJ-14", prompt: "Test fail-closed code-sandbox defaults, empty-harness/image-override refusals, scrubbed Process env & timeout/cancel -pgid cleanup, audio sample-rate/amplification bounds, empty-allowlist refusals, OrderedJSON duplicate keys, GraphQL nesting/fragment/mutation refusals, guard-clause Decodable round-trips, and strict-weak-order sorting (DJ-14/DJ-15).", command: "swift scripts/defect_journal.swift rules --id DJ-15"),
        ChecklistItem(id: "TM-7", stage: "test-methods", ruleId: "DJ-16", prompt: "Test root containment + O_NONBLOCK FIFO/symlink refusal, pre-decode image/EXIF bounds, throwing WLS/Shapley errors, Pearl do() severed branch normalization, -inf JSON encoding, and SSD [1] placeholder + Qwen4GDNCache MTP parity.", command: "swift scripts/defect_journal.swift rules --id DJ-16"),
        ChecklistItem(id: "TM-8", stage: "test-methods", ruleId: "DJ-17", prompt: "Test distinct @ParameterInfo mutation isolation, ModelProbe empty-logit guards, withBasaltForwardProbe + 2-turn PromptCache reuse, contained HF snapshots->blobs symlinks, ambiguous [128,3,3,3] Conv2d layout inference, Metal E8M0 1e-37/1e35 scales + 7 E2M1 midpoints, and 3D MoE MACaQ GGUF parity (DJ-17/DJ-18).", command: "swift scripts/defect_journal.swift rules --id DJ-18")
    ]

    static func forStage(_ stage: String) throws -> [ChecklistItem] {
        if stage == "all" { return items }
        guard let parsed = JournalStage(rawValue: stage), parsed != .audit else {
            throw CLIError("Unknown checklist stage '\(stage)' (expected spec-review, code-review, post-model, test-methods, or all)")
        }
        return items.filter { $0.stage == parsed.rawValue }
    }
}

struct ScanLineContext {
    let path: String
    let lines: [String]
    let index: Int
    let trimmed, forwardWindow, surroundingWindow: String
    let hasNVFP4, hasMirror, hasGPULock, hasInvalidateCompiledTraces: Bool
}

enum JournalScanner {
    static let inlineLowerRangeRx = try! Regex("(?:let|var)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*([A-Za-z_][A-Za-z0-9_]*)\\.lowercased\\(\\)\\.range\\(of:")
    static let varRangeOfRx = try! Regex("(?:let|var)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*([A-Za-z_][A-Za-z0-9_]*)\\.range\\(of:")
    static let lowerAssignRx = try! Regex("(?:let|var)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*[^=\\n]*\\.lowercased\\(\\)")
    static let optionalOptionRx = try! Regex("\\bvar\\s+[A-Za-z_][A-Za-z0-9_]*\\s*:\\s*[A-Za-z0-9_.<>\\[\\],\\s]+\\?\\s*=")
    static let mirrorClosureCastRx = try! Regex("\\bas[?!]\\s*\\(*\\s*\\([^)]*\\)\\s*(?:async\\s+)?(?:throws\\s+)?->")
    static let deferStartRx = try! Regex("\\bdefer\\s*\\{")
    static let exitCallRx = try! Regex("(?:^|[^A-Za-z0-9_.])(?:(?:Darwin|Foundation|Glibc)\\.)?exit\\s*\\(")
    static let funcDeclRx = try! Regex("\\b(?:func|init)\\b")

    static func runScan(vcs: ScanVCS, base: String?, explicitFiles: [String], in root: String) throws -> [ScanFinding] {
        let targets = explicitFiles.isEmpty ? try discoverFiles(vcs: vcs, base: base, in: root) : explicitFiles
        var findings: [ScanFinding] = []
        for relativePath in targets where relativePath.hasSuffix(".swift") || relativePath.hasSuffix(".py") {
            let fullPath = relativePath.hasPrefix("/") ? relativePath : URL(fileURLWithPath: root).appendingPathComponent(relativePath).path
            guard FileManager.default.fileExists(atPath: fullPath), let content = try? String(contentsOfFile: fullPath, encoding: .utf8) else { continue }
            findings.append(contentsOf: scanFile(path: relativePath, content: content, isExplicit: !explicitFiles.isEmpty))
        }
        return findings
    }

    private static func discoverFiles(vcs: ScanVCS, base: String?, in root: String) throws -> [String] {
        let useJJ = vcs == .jj || (vcs == .auto && FileManager.default.fileExists(atPath: URL(fileURLWithPath: root).appendingPathComponent(".jj").path))
        let rawList: [String]
        if useJJ {
            let res = try ProcessRunner.run(["jj", "diff", "--from", base ?? "main@origin", "--to", "@", "--name-only"], in: root)
            guard res.status == 0 else { throw CLIError("jj diff failed: \(res.stderr)") }
            rawList = res.stdout.split(whereSeparator: \.isNewline).map(String.init)
        } else {
            let rev = base ?? "origin/main"
            let diffRes = try ProcessRunner.run(["git", "-c", "core.quotePath=false", "diff", "--name-only", "--diff-filter=d", "\(rev)...HEAD", "--", "*.swift", "*.py"], in: root)
            guard diffRes.status == 0 else { throw CLIError("git diff failed: \(diffRes.stderr)") }
            let untracked = try ProcessRunner.run(["git", "-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard", "--", "*.swift", "*.py"], in: root)
            var set = Set(diffRes.stdout.split(whereSeparator: \.isNewline).map(String.init))
            for line in untracked.stdout.split(whereSeparator: \.isNewline) { set.insert(String(line)) }
            rawList = Array(set).sorted()
        }
        return rawList.filter { !$0.hasPrefix("scripts/defect_journal") }
    }

    private static func scanFile(path: String, content: String, isExplicit: Bool) -> [ScanFinding] {
        let lines = content.components(separatedBy: .newlines)
        if path.hasSuffix(".py") { return scanPythonScript(path: path, lines: lines, content: content, isExplicit: isExplicit) }
        let inScripts = path.hasPrefix("scripts/") || path.contains("/scripts/")
        let inTests = path.hasPrefix("Tests/") || path.contains("/Tests/")
        let inSources = path.hasPrefix("Sources/") || (isExplicit && !inTests && !inScripts)
        let hasNVFP4 = content.contains(".nvfp4")
        let hasMirror = content.contains("Mirror(")
        let hasGPULock = content.contains("basalt-gpu.lock")
        let hasInvalidateCompiledTraces = content.contains("invalidateCompiledTraces")
        var findings: [ScanFinding] = []
        for index in lines.indices {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            let forwardWindow = lines[index ..< min(lines.count, index + 6)].joined(separator: " ")
            let surroundingWindow = lines[max(0, index - 6) ..< min(lines.count, index + 6)].joined(separator: " ")
            let ctx = ScanLineContext(
                path: path, lines: lines, index: index, trimmed: trimmed,
                forwardWindow: forwardWindow, surroundingWindow: surroundingWindow,
                hasNVFP4: hasNVFP4, hasMirror: hasMirror, hasGPULock: hasGPULock,
                hasInvalidateCompiledTraces: hasInvalidateCompiledTraces)
            if inSources, let finding = scanSourceLine(ctx) { findings.append(finding) }
            if inScripts, let finding = scanSwiftScriptLine(ctx) { findings.append(finding) }
            if inTests && trimmed.contains("Task.sleep(") {
                findings.append(ScanFinding(ruleId: "DJ-6", file: path, line: index + 1, message: "Avoid Task.sleep in unit tests; inject Clock or deterministic continuations.", excerpt: trimmed))
            }
        }
        if inScripts {
            findings.append(contentsOf: scanSwiftScriptExitInDefer(path: path, lines: lines))
        }
        return findings
    }

    private static func scanSourceLine(_ ctx: ScanLineContext) -> ScanFinding? {
        let checks: [(Bool, String, String)] = [
            (ctx.trimmed.contains("if linear.mode == .affine") && ctx.forwardWindow.contains("super.init("), "DJ-2", "Mode branching in QuantizedLinear init risks dropping bias/globalScale."),
            (isBareNVFP4Quantize(ctx), "DJ-1", "Bare MLX.quantized alongside .nvfp4 may drop .global_scale or directGlobalScale."),
            (isPostInitBiasMutation(ctx), "DJ-3", "Assigning @ParameterInfo layer.bias after init traps at runtime."),
            (ctx.trimmed.contains("attributesOfItem(atPath:") && !ctx.surroundingWindow.contains("resolvingSymlinksInPath"), "DJ-3", "Resolve HF symlinks with resolvingSymlinksInPath() before statting shard files."),
            (isHardcodedDistScale(ctx), "DJ-4", "Do not hardcode scale: 20.0 in distributed CLI builder; forward resolvedLoRAScale."),
            (ctx.trimmed.contains("l2Normalized().asType(.float32)"), "DJ-5", "Cast embeddings to .float32 before l2Normalized() to prevent FP16 norm overflow/NaN."),
            (ctx.trimmed.contains("positionEmbedding.weight."), "DJ-1", "Do not read positionEmbedding.weight directly; call positionEmbedding(indices) so QuantizedEmbedding dequantizes."),
            (isIncompleteUnfreezeRefreeze(ctx), "DJ-1", "Re-freeze Quantized, NF4Linear, and NF4SwitchLinear modules (or call reFreezeQuantizedModules) after model.unfreeze()."),
            (isLowercasedIndexReuse(ctx), "DJ-8", "Never subscript an original String with Range<String.Index> from .lowercased(); use range(of:options:.caseInsensitive) on the original String."),
            (isOptionalOptionDefault(ctx), "DJ-4", "Avoid @Option on an Optional property with a default value ('var x: T? = ...'); deprecated in ArgumentParser under -warnings-as-errors."),
            (isMirrorClosureCast(ctx), "DJ-12", "[dj12-mirror-closure-cast] Never cast reflected Mirror child .value to a Swift function closure; triggers Swift 6.4 thunk SIGBUS."),
            (isSwapWithoutInvalidate(ctx), "DJ-13", "[dj13-swap-without-invalidate] Call root.invalidateCompiledTraces() after update(modules:) swaps in BasaltInference."),
            (isBareProcessWithoutEnv(ctx), "DJ-14", "[dj14-unscrubbed-process-env] Production Process() in Sources/ must set an explicit scrubbed process.environment (never inherit nil environment)."),
            (isOrderedJSONUniqueKeys(ctx), "DJ-15", "[dj15-ordered-json-unique-keys] Never construct Dictionary(uniqueKeysWithValues:) from OrderedJSON.object members (SIGTRAP on duplicate keys); use uniquingKeysWith:."),
            (isSilentEncodeEmptyData(ctx), "DJ-15", "[dj15-silent-encode-empty-data] Never swallow JSON encoding failures with (try? encoder.encode(...)) ?? Data() (returns silent empty HTTP 200); propagate or return an explicit error."),
            (isOpenWithoutNonblock(ctx), "DJ-16", "[dj16-open-without-nonblock] Pair O_RDONLY | O_NOFOLLOW Darwin.open calls with O_NONBLOCK | O_CLOEXEC so FIFOs or device nodes cannot block threads."),
            (isWrongForwardProbe(ctx), "DJ-17", "[dj17-wrong-forward-probe] Bind withBasaltForwardProbe (not withForwardProbe) for Basalt-native X-Ray traces."),
            (isSharedParameterInfoAlias(ctx), "DJ-17", "[dj17-shared-parameter-alias] Never share one MLXArray variable across multiple @ParameterInfo fields; Module.update mutates parameter storage in-place."),
            (isMetalE8M0Reciprocal(ctx), "DJ-18", "[dj18-metal-e8m0-reciprocal] Avoid 1.0f / sc reciprocal or unscaled max_abs / 6.0f in Metal E8M0 kernels; pre-scale small normals and divide directly (v / sc).")
        ]
        for (matched, ruleId, message) in checks where matched {
            return ScanFinding(ruleId: ruleId, file: ctx.path, line: ctx.index + 1, message: message, excerpt: ctx.trimmed)
        }
        return nil
    }

    private static func scanSwiftScriptLine(_ ctx: ScanLineContext) -> ScanFinding? {
        if ctx.hasGPULock && isSwiftFileGPULock(ctx.trimmed) {
            return ScanFinding(ruleId: "DJ-11", file: ctx.path, line: ctx.index + 1, message: "[dj11-file-gpu-lock] Use canonical directory GPU lock (/private/tmp/basalt-gpu.lock via mkdir + owner PID file), never open()/flock() on basalt-gpu.lock.", excerpt: ctx.trimmed)
        }
        let wideWindow = ctx.lines[max(0, ctx.index - 12) ..< min(ctx.lines.count, ctx.index + 12)].joined(separator: " ")
        if ctx.trimmed.contains("Pipe()"), wideWindow.contains("\"serve\""),
           !wideWindow.contains("readabilityHandler"), !wideWindow.contains("readDataToEndOfFile") {
            return ScanFinding(ruleId: "DJ-9", file: ctx.path, line: ctx.index + 1, message: "Avoid undrained Pipe() on spawned Basalt serve (64 KB deadlock); redirect to a log FileHandle or FileHandle.nullDevice.", excerpt: ctx.trimmed)
        }
        return nil
    }

    private static func scanPythonScript(path: String, lines: [String], content: String, isExplicit: Bool) -> [ScanFinding] {
        guard path.hasPrefix("scripts/") || path.contains("/scripts/") || isExplicit else { return [] }
        let hasGPULock = content.contains("basalt-gpu.lock")
        var findings: [ScanFinding] = []
        for index in lines.indices {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            if hasGPULock && isPythonFileGPULock(trimmed) {
                findings.append(ScanFinding(ruleId: "DJ-11", file: path, line: index + 1, message: "[dj11-file-gpu-lock] Use canonical directory GPU lock (/private/tmp/basalt-gpu.lock via mkdir + owner PID file), never open()/flock() on basalt-gpu.lock.", excerpt: trimmed))
                continue
            }
            let popenWindow = lines[max(0, index - 16) ..< min(lines.count, index + 6)].joined(separator: " ")
            if trimmed.contains("subprocess.PIPE"), popenWindow.contains("Popen("),
               popenWindow.contains("\"serve\"") || popenWindow.contains("'serve'") || popenWindow.contains("serve_proc") {
                findings.append(ScanFinding(ruleId: "DJ-9", file: path, line: index + 1, message: "Avoid undrained subprocess.PIPE on spawned Basalt serve (64 KB deadlock); redirect to a log file or subprocess.DEVNULL.", excerpt: trimmed))
                continue
            }
            if trimmed.contains(".stderr.read("), content.contains("Popen(") {
                let before = lines[max(0, index - 6) ..< index].joined(separator: " ")
                if !before.contains(".terminate()") && !before.contains(".wait(") && !before.contains(".communicate(") {
                    findings.append(ScanFinding(ruleId: "DJ-9", file: path, line: index + 1, message: "Do not call stderr.read() on a spawned server before terminate() + wait(); it can block until EOF.", excerpt: trimmed))
                }
            }
        }
        return findings
    }
}

extension JournalScanner {
    private static func isSwiftFileGPULock(_ trimmed: String) -> Bool {
        if trimmed.contains("flock(") { return true }
        guard trimmed.contains("basalt-gpu.lock"), !trimmed.contains("owner") else { return false }
        return trimmed.contains("open(") || trimmed.contains("createFile(atPath:") || trimmed.contains("FileHandle(forWritingAtPath:")
    }

    private static func isPythonFileGPULock(_ trimmed: String) -> Bool {
        if trimmed.contains("fcntl.flock(") || trimmed.contains(".flock(") { return true }
        guard trimmed.contains("open("), !trimmed.contains("owner") else { return false }
        return trimmed.contains("basalt-gpu.lock") || trimmed.contains("GPU_LOCK") || trimmed.contains("lock_path") || trimmed.contains("lock_file")
    }

    private static func stripStringLiterals(_ line: String) -> String {
        var result = "", inString = false, escaped = false
        for ch in line {
            if inString {
                if escaped { escaped = false } else if ch == "\\" { escaped = true } else if ch == "\"" { inString = false }
            } else if ch == "\"" { inString = true } else { result.append(ch) }
        }
        return result
    }

    private static func scanSwiftScriptExitInDefer(path: String, lines: [String]) -> [ScanFinding] {
        var findings: [ScanFinding] = [], scopeHasDefer = [false], funcStartDepths = [0], pendingFuncBrace = false
        for index in lines.indices {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            let cleaned = stripStringLiterals(trimmed)
            if cleaned.firstMatch(of: funcDeclRx) != nil { pendingFuncBrace = true }
            if cleaned.firstMatch(of: deferStartRx) != nil { scopeHasDefer[scopeHasDefer.count - 1] = true }
            if cleaned.firstMatch(of: exitCallRx) != nil, scopeHasDefer[(funcStartDepths.last ?? 0)...].contains(true) {
                findings.append(ScanFinding(ruleId: "DJ-11", file: path, line: index + 1, message: "[dj11-exit-in-defer-scope] Avoid calling exit() inside a scope with defer cleanup (C exit() skips defer); return an exit status and call exit() outside the defer scope.", excerpt: trimmed))
            }
            for ch in cleaned {
                if ch == "{" {
                    if pendingFuncBrace { funcStartDepths.append(scopeHasDefer.count); pendingFuncBrace = false }
                    scopeHasDefer.append(false)
                } else if ch == "}" {
                    if scopeHasDefer.count > 1 { scopeHasDefer.removeLast() }
                    while funcStartDepths.count > 1 && (funcStartDepths.last ?? 0) >= scopeHasDefer.count { funcStartDepths.removeLast() }
                }
            }
        }
        return findings
    }

    private static func isMirrorClosureCast(_ ctx: ScanLineContext) -> Bool {
        guard ctx.hasMirror, ctx.trimmed.firstMatch(of: mirrorClosureCastRx) != nil else { return false }
        return ctx.trimmed.contains(".value") || ctx.surroundingWindow.contains(".children") || ctx.surroundingWindow.contains("Mirror(")
    }

    private static func isSwapWithoutInvalidate(_ ctx: ScanLineContext) -> Bool {
        let inInference = ctx.path.hasPrefix("Sources/BasaltInference/") || ctx.path.contains("/Sources/BasaltInference/")
        guard inInference, ctx.trimmed.contains("update(modules:") else { return false }
        if ctx.lines[ctx.index ..< min(ctx.lines.count, ctx.index + 25)].joined(separator: "\n").contains("invalidateCompiledTraces") { return false }
        for cursor in stride(from: ctx.index, through: max(0, ctx.index - 45), by: -1) {
            let line = ctx.lines[cursor].trimmingCharacters(in: .whitespaces)
            if line.contains("init(") || line.contains("init?(") { return false }
            if line.contains("func ") {
                return !((line.hasPrefix("private ") || line.hasPrefix("fileprivate ")) && ctx.hasInvalidateCompiledTraces)
            }
        }
        return true
    }

    private static func isBareNVFP4Quantize(_ ctx: ScanLineContext) -> Bool {
        guard ctx.hasNVFP4, ctx.trimmed.contains("MLX.quantized("), !ctx.path.hasSuffix("WeightConverter.swift") else { return false }
        return !ctx.forwardWindow.contains("globalScale") && !ctx.forwardWindow.contains("encodeQuantizedTarget")
    }

    private static func isPostInitBiasMutation(_ ctx: ScanLineContext) -> Bool {
        let relevantFile = ctx.path.contains("StaticW4A8") || ctx.path.contains("Linear.swift")
        guard relevantFile, ctx.trimmed.contains("layer.bias =") else { return false }
        return !ctx.forwardWindow.contains("bias:") && !ctx.forwardWindow.contains("MLXNN")
    }

    private static func isHardcodedDistScale(_ ctx: ScanLineContext) -> Bool {
        let relevantFile = ctx.path.hasPrefix("Sources/BasaltCLI/") || ctx.path.contains("Distributed")
        return relevantFile && ctx.trimmed.contains(".lora(rank:") && ctx.trimmed.contains("scale: 20.0")
    }

    private static func isIncompleteUnfreezeRefreeze(_ ctx: ScanLineContext) -> Bool {
        guard ctx.trimmed.contains("model.unfreeze()") else { return false }
        if ctx.forwardWindow.contains("reFreezeQuantizedModules") { return false }
        let inInference = ctx.path.hasPrefix("Sources/BasaltInference/") || ctx.path.contains("/Sources/BasaltInference/")
        if inInference { return !(ctx.forwardWindow.contains("Quantized") && ctx.forwardWindow.contains("NF4Linear")) }
        return !ctx.forwardWindow.contains("Quantized")
    }

    private static func isLowercasedIndexReuse(_ ctx: ScanLineContext) -> Bool {
        guard ctx.trimmed.contains(".range(of:") else { return false }
        let after = ctx.lines[ctx.index ..< min(ctx.lines.count, ctx.index + 8)].joined(separator: "\n")
        if let m = ctx.trimmed.firstMatch(of: inlineLowerRangeRx),
           let rVar = m.output[1].substring, let orig = m.output[2].substring,
           let rx = try? Regex("(?:^|[^A-Za-z0-9_])\(orig)\\[(?:[^\\]]*[^A-Za-z0-9_])?\(rVar)(?:[^A-Za-z0-9_]|$)") {
            return after.firstMatch(of: rx) != nil
        }
        guard let m = ctx.trimmed.firstMatch(of: varRangeOfRx),
              let rVar = m.output[1].substring, let target = m.output[2].substring else { return false }
        let before = ctx.lines[max(0, ctx.index - 15) ..< ctx.index]
        let isLower = before.contains { $0.firstMatch(of: lowerAssignRx)?.output[1].substring == target }
        guard isLower, let subRx = try? Regex("(?:^|[^A-Za-z0-9_])([a-z_][A-Za-z0-9_]*)\\[(?:[^\\]]*[^A-Za-z0-9_])?\(rVar)(?:[^A-Za-z0-9_]|$)") else { return false }
        return after.matches(of: subRx).contains { $0.output[1].substring != target }
    }

    private static func isOptionalOptionDefault(_ ctx: ScanLineContext) -> Bool {
        guard ctx.trimmed.contains("@Option(") else { return false }
        for offset in 0 ..< min(5, ctx.lines.count - ctx.index) {
            let line = ctx.lines[ctx.index + offset].trimmingCharacters(in: .whitespaces)
            if offset > 0 && (line.hasPrefix("@") || line.hasPrefix("func ") || line == "}") { return false }
            if line.contains("var ") { return line.firstMatch(of: optionalOptionRx) != nil }
        }
        return false
    }

    private static func isBareProcessWithoutEnv(_ ctx: ScanLineContext) -> Bool {
        guard stripStringLiterals(ctx.trimmed).contains("Process()") else { return false }
        let after = ctx.lines[ctx.index ..< min(ctx.lines.count, ctx.index + 10)].joined(separator: " ")
        return !after.contains(".environment =")
    }

    private static func isOrderedJSONUniqueKeys(_ ctx: ScanLineContext) -> Bool {
        guard ctx.trimmed.contains("Dictionary(uniqueKeysWithValues:") else { return false }
        let expr = ctx.lines[ctx.index ..< min(ctx.lines.count, ctx.index + 3)].joined(separator: " ")
        return expr.contains(".members") || expr.contains("OrderedJSON") || (expr.contains("members") && ctx.surroundingWindow.contains("OrderedJSON"))
    }

    private static func isSilentEncodeEmptyData(_ ctx: ScanLineContext) -> Bool {
        ctx.trimmed.contains("?? Data()") && ctx.trimmed.contains("try?") && ctx.trimmed.contains(".encode(")
    }

    private static func isOpenWithoutNonblock(_ ctx: ScanLineContext) -> Bool {
        guard ctx.trimmed.contains("Darwin.open("), ctx.forwardWindow.contains("O_NOFOLLOW"),
              ctx.forwardWindow.contains("O_RDONLY"), !ctx.forwardWindow.contains("O_CREAT") else { return false }
        return !ctx.surroundingWindow.contains("O_NONBLOCK")
    }

    private static let paramWrapRx = try! Regex("ParameterInfo\\(wrappedValue:\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\)")

    private static func isWrongForwardProbe(_ ctx: ScanLineContext) -> Bool {
        let inXRay = ctx.path.contains("XRay") || ctx.path.contains("ForwardProbe") || ctx.path.contains("BadAdapter")
        return inXRay && ctx.trimmed.contains("withForwardProbe(") && !ctx.trimmed.contains("withBasaltForwardProbe(")
    }

    private static func isSharedParameterInfoAlias(_ ctx: ScanLineContext) -> Bool {
        guard let m = ctx.trimmed.firstMatch(of: paramWrapRx), let varName = m.output[1].substring else { return false }
        let start = max(0, ctx.index - 6)
        return ctx.lines[start ..< ctx.index].contains { $0.contains("ParameterInfo(wrappedValue: \(varName))") }
    }

    private static func isMetalE8M0Reciprocal(_ ctx: ScanLineContext) -> Bool {
        if ctx.trimmed.contains("basalt_quant_e2m1(") && ctx.trimmed.contains("1.0f /") { return true }
        return ctx.trimmed.contains("max_abs / 6.0f") && !ctx.surroundingWindow.contains("16.0f")
    }
}

enum JournalStore {
    static let defaultRelativePath = ".basalt/defect-journal.jsonl"

    static func verifyGitignore(journalPath: String, in root: String) throws -> String {
        let tracked = try ProcessRunner.run(["git", "ls-files", "--error-unmatch", journalPath], in: root)
        if tracked.status == 0 { throw CLIError("Refusing: journal path '\(journalPath)' is tracked in git!", exitCode: 2) }
        let ignored = try ProcessRunner.run(["git", "check-ignore", "-q", journalPath], in: root)
        if ignored.status != 0 { throw CLIError("Refusing: journal path '\(journalPath)' is NOT ignored by .gitignore!", exitCode: 2) }
        return resolvedPath(journalPath, in: root)
    }

    static func appendEntry(_ entry: JournalEntry, to journalPath: String, allowUnignored: Bool, in root: String) throws -> String {
        let fullPath = allowUnignored ? resolvedPath(journalPath, in: root) : try verifyGitignore(journalPath: journalPath, in: root)
        let url = URL(fileURLWithPath: fullPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var line = String(decoding: try encoder.encode(entry), as: UTF8.self) + "\n"
        if FileManager.default.fileExists(atPath: fullPath), let handle = FileHandle(forWritingAtPath: fullPath) {
            try handle.seekToEnd()
            try handle.write(contentsOf: Data(line.utf8))
            try handle.close()
        } else {
            if !line.hasSuffix("\n") { line += "\n" }
            try line.write(to: url, atomically: true, encoding: .utf8)
        }
        return fullPath
    }

    static func loadEntries(from journalPath: String, stage: String?, ruleId: String?, in root: String) throws -> [JournalEntry] {
        let fullPath = resolvedPath(journalPath, in: root)
        guard FileManager.default.fileExists(atPath: fullPath) else { return [] }
        let raw = try String(contentsOfFile: fullPath, encoding: .utf8)
        let decoder = JSONDecoder()
        let parsed = try raw.split(whereSeparator: \.isNewline).map { try decoder.decode(JournalEntry.self, from: Data($0.utf8)) }
        return parsed.filter { entry in
            (stage == nil || entry.stage == stage) && (ruleId == nil || entry.ruleId.caseInsensitiveCompare(ruleId ?? "") == .orderedSame)
        }
    }

    static func currentCommitAndJJChange(in root: String) -> (commit: String?, jjChange: String?) {
        let head = (try? ProcessRunner.run(["git", "rev-parse", "--short=12", "HEAD"], in: root))
        let sha = head.flatMap { $0.status == 0 ? $0.stdout.trimmingCharacters(in: .whitespacesAndNewlines) : nil }
        let jjCheck = FileManager.default.fileExists(atPath: URL(fileURLWithPath: root).appendingPathComponent(".jj").path)
        guard jjCheck, let jjOut = try? ProcessRunner.run(["jj", "log", "-r", "@", "--no-graph", "-T", "change_id.short()"], in: root), jjOut.status == 0 else {
            return (sha, nil)
        }
        return (sha, jjOut.stdout.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func resolvedPath(_ path: String, in root: String) -> String { path.hasPrefix("/") ? path : URL(fileURLWithPath: root).appendingPathComponent(path).path }
}

struct ParsedArgs {
    var options: [String: String] = [:], flags: Set<String> = [], multi: [String: [String]] = [:]
    func required(_ key: String) throws -> String {
        guard let value = options[key], !value.isEmpty else { throw CLIError("Missing required option --\(key)") }
        return value
    }
    static func parse(_ args: [String], multiKeys: Set<String> = ["files"]) throws -> ParsedArgs {
        var result = ParsedArgs(), index = 0
        while index < args.count {
            let token = args[index]
            guard token.hasPrefix("--") else { throw CLIError("Unexpected positional argument '\(token)'") }
            let key = String(token.dropFirst(2))
            if ["json", "allow-unignored"].contains(key) { result.flags.insert(key); index += 1; continue }
            if multiKeys.contains(key) && args.count > index + 1 && key == "files" {
                var values: [String] = []; index += 1
                while index < args.count && !args[index].hasPrefix("--") { values.append(args[index]); index += 1 }
                guard !values.isEmpty else { throw CLIError("Missing value for --\(key)") }
                result.multi[key, default: []].append(contentsOf: values); result.options[key] = values.joined(separator: ","); continue
            }
            guard index + 1 < args.count else { throw CLIError("Missing value for --\(key)") }
            result.options[key] = args[index + 1]; index += 2
        }
        return result
    }
}

enum ProtocolCLI {
    static func run(_ argv: [String]) throws -> Int32 {
        let args = Array(argv.dropFirst())
        guard let subcommand = args.first else { printUsage(); return 0 }
        let rest = Array(args.dropFirst()), root = FileManager.default.currentDirectoryPath
        switch subcommand {
        case "checklist": return try handleChecklist(rest)
        case "rules": return try handleRules(rest)
        case "scan": return try handleScan(rest, root: root)
        case "record": return try handleRecord(rest, root: root)
        case "report": return try handleReport(rest, root: root)
        case "verify-gitignore": return try handleVerifyGitignore(rest, root: root)
        case "--help", "-h", "help": printUsage(); return 0
        default: throw CLIError("Unknown subcommand '\(subcommand)'")
        }
    }
    private static func handleChecklist(_ args: [String]) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: []), items = try ChecklistsCatalog.forStage(parsed.options["stage"] ?? "all")
        if parsed.flags.contains("json") { try printJSON(items) } else { for item in items { print("[\(item.stage)] \(item.id) (\(item.ruleId)): \(item.prompt)\n  check: \(item.command)") } }
        return 0
    }
    private static func handleRules(_ args: [String]) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: []), rules = try RulesCatalog.matching(id: parsed.options["id"])
        if parsed.flags.contains("json") { try printJSON(rules) } else { for rule in rules { print("\(rule.id): \(rule.title)\n  prevention: \(rule.prevention)\n  avoid: \(rule.badPattern)\n  do: \(rule.goodPattern)") } }
        return 0
    }
    private static func handleScan(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args), vcsRaw = parsed.options["vcs"] ?? "auto"
        guard let vcs = ScanVCS(rawValue: vcsRaw) else { throw CLIError("Unknown --vcs '\(vcsRaw)'") }
        let findings = try JournalScanner.runScan(vcs: vcs, base: parsed.options["base"], explicitFiles: parsed.multi["files"] ?? [], in: root)
        if parsed.flags.contains("json") { try printJSON(findings) } else if findings.isEmpty { print("No defect-journal anti-patterns found.") } else {
            for finding in findings { print("\(finding.ruleId) \(finding.file):\(finding.line) - \(finding.message)\n  \(finding.excerpt)") }
        }
        return findings.isEmpty ? 0 : 1
    }
    private static func handleRecord(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args), stageRaw = try parsed.required("stage")
        guard let stage = JournalStage(rawValue: stageRaw) else { throw CLIError("Invalid --stage '\(stageRaw)'") }
        let ruleId = try parsed.required("rule").uppercased(); _ = try RulesCatalog.matching(id: ruleId)
        let sevRaw = try parsed.required("severity").lowercased()
        guard let severity = DefectSeverity(rawValue: sevRaw) else { throw CLIError("Invalid --severity '\(sevRaw)'") }
        let vcsInfo = JournalStore.currentCommitAndJJChange(in: root)
        let filesList = (try parsed.required("files")).split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        let entry = JournalEntry(timestamp: ISO8601DateFormatter().string(from: Date()), stage: stage.rawValue, ruleId: ruleId, severity: severity.rawValue, title: try parsed.required("title"), files: filesList, problem: try parsed.required("problem"), fix: try parsed.required("fix"), rootCause: try parsed.required("root-cause"), prevention: try parsed.required("prevention"), commit: parsed.options["commit"] ?? vcsInfo.commit, jjChangeId: vcsInfo.jjChange)
        let fullPath = try JournalStore.appendEntry(entry, to: parsed.options["journal"] ?? JournalStore.defaultRelativePath, allowUnignored: parsed.flags.contains("allow-unignored"), in: root)
        print("Recorded \(ruleId) entry to gitignored journal \(fullPath)")
        return 0
    }
    private static func handleReport(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: []), entries = try JournalStore.loadEntries(from: parsed.options["journal"] ?? JournalStore.defaultRelativePath, stage: parsed.options["stage"], ruleId: parsed.options["rule"], in: root)
        if (parsed.options["format"] ?? "markdown") == "json" { try printJSON(entries); return 0 }
        print("| # | Stage / Rule | Title & Files | Problem | Fix | Root Cause | Prevention |\n|---|---|---|---|---|---|---|")
        for (idx, e) in entries.enumerated() {
            let row = ["\(idx + 1)", "\(e.stage) / \(e.ruleId) (\(e.severity))", "\(e.title) [\(e.files.joined(separator: ", "))]", e.problem, e.fix, e.rootCause, e.prevention].map { $0.replacingOccurrences(of: "|", with: "\\|") }
            print("| " + row.joined(separator: " | ") + " |")
        }
        return 0
    }
    private static func handleVerifyGitignore(_ args: [String], root: String) throws -> Int32 {
        let parsed = try ParsedArgs.parse(args, multiKeys: []), journalPath = parsed.options["journal"] ?? JournalStore.defaultRelativePath
        print("OK: '\(journalPath)' is gitignored and untracked (\(try JournalStore.verifyGitignore(journalPath: journalPath, in: root))).")
        return 0
    }
    private static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try encoder.encode(value), as: UTF8.self))
    }
    private static func printUsage() { print("Usage: defect_journal.swift <checklist|rules|scan|record|report|verify-gitignore> [options]") }
}

do { exit(try ProtocolCLI.run(CommandLine.arguments)) } catch let error as CLIError { FileHandle.standardError.write(Data("Error: \(error.message)\n".utf8)); exit(error.exitCode) } catch { FileHandle.standardError.write(Data("Error: \(error)\n".utf8)); exit(1) }
