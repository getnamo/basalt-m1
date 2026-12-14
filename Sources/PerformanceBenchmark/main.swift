import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference

@available(macOS 10.15, *)
@main
struct Benchmark: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Benchmark Gem inference (TPS, TTFT, latency, memory)"
    )

    @Option(name: .shortAndLong, help: "Model path or HF repo ID (must be in local cache; omit when using --metal-kernels)")
    var model: String = ""

    @Option(name: .shortAndLong, help: "Number of timed iterations (default: 5; --metal-kernels production uses at least 7)")
    var iterations: Int = 5

    @Option(name: .shortAndLong, help: "Prompt to use for every iteration")
    var prompt: String = "Explain the importance of open source models."

    @Option(name: .customLong("prompt-repeat"), help: "Repeat the prompt this many times to measure prefill on a long prompt; every run then starts with a unique prefix, so the prompt cache cannot shorten it, and the profile records the prompt length with the TTFT")
    var promptRepeat = 1

    @Option(name: .shortAndLong, help: "Max tokens to generate per iteration")
    var tokens: Int = 100

    @Option(name: .customLong("quant"), help: "Quantization subfolder inside the repo (e.g. 4bit) — for repos shipping several variants")
    var quant: String?

    @Option(name: .customLong("reasoning-effort"),
            help: "Reasoning budget (xhigh | medium | low), or `none`. Qwen defaults to xhigh, which spends the whole budget thinking and distorts throughput numbers.")
    var reasoningEffort: String?

    @Option(name: .customLong("gpu-cache-mb"), help: "MLX buffer cache ceiling in MB; 0 means leave MLX's default uncapped")
    var gpuCacheMB: Int?

    @Option(name: .customLong("top-k"), help: "Keep only the k most likely tokens (0/unset disables)")
    var topK: Int?

    @Option(name: .customLong("min-p"), help: "Drop tokens below this fraction of the top token's probability")
    var minP: Float?

    @Option(name: .customLong("seed"), help: "Seed the sampler so a non-greedy run is reproducible")
    var seed: UInt64?

    @Option(
        name: .customLong("kv-bits"), help: "Quantize the KV cache to one of \(KVPrecision.accepted); k8v4 and the experimental k8v4h need --kv-zones (default: full precision)",
        transform: { argument in
            guard let precision = KVPrecision(argument: argument) else { throw ValidationError("--kv-bits takes one of \(KVPrecision.accepted), got \(argument)") }
            return precision
        })
    var kvBits: KVPrecision?

    @Flag(name: .customLong("kv-zones"), help: "Keep the first and last tokens of each full-attention layer fp16 and quantize the middle")
    var kvZones: Bool = false

    @Flag(name: .customLong("wired-limit"), inversion: .prefixedNo, help: "Hold the wired memory limit at Metal's recommended working set while the model is loaded")
    var wiredLimit: Bool = true

    @Option(name: .customLong("kv-head-split"), help: "Experimental: keep the whole context in this share of KV heads, sinks and a recent window in the rest")
    var kvHeadSplit: Double?

    @Option(name: .customLong("quest-top-k"), help: "Experimental: decode attends to sinks, a recent window and this many 64-token blocks between them (Quest)")
    var questTopK: Int?

    @Option(name: .customLong("rope-yarn"), help: "Extend a Qwen 3.5/3.6/3.8 context with YaRN by this factor; other models load with stock RoPE and a warning")
    var ropeYarn: Double?

    @Flag(name: .customLong("experimental-kv-shared-row"), help: "Experimental: on Gemma 4 K=V global layers, store one 640-value row per KV head instead of 512 keys + 512 values (#645)")
    var kvSharedRow = false

    @Option(name: .customLong("repetition-penalty"), help: "Penalty on recently emitted tokens, e.g. 1.1 (default: off)")
    var repetitionPenalty: Float?

    @Option(name: .customLong("temperature"), help: "Sampling temperature; 0 is greedy (default: 0.7)")
    var temperature: Double = 0.7

    @Flag(name: .customLong("speculative-lookup"), help: "Decode with prompt-lookup speculative decoding")
    var speculativeLookup: Bool = false

    @Flag(name: .customLong("speculative-recycling"), help: "With --speculative-lookup, also draft recycled argmax successors when no n-gram matches")
    var speculativeRecycling: Bool = false

    @Option(name: .customLong("dry-multiplier"), help: "DRY repetition penalty multiplier (off when unset)")
    var dryMultiplier: Double?

    @Flag(name: .customLong("mtp"), help: "Draft with the model's MTP head (mtp.safetensors)")
    var mtp: Bool = false

    @Option(name: .customLong("mtp-block"), help: "With --mtp, the largest verify round, the target's own token plus up to N-1 drafted (default 4, or a block drafter's own block)")
    var mtpBlock: Int?

    @Flag(name: .customLong("experimental-mtp-draft-head"), help: "With --mtp, draft through a 4-bit copy of a target head wider than 4 bits (#209)")
    var mtpDraftHead: Bool = false

    @Option(name: .customLong("experimental-mtp-draft-experts"), help: "With --mtp on MoE models, prune the MTP draft layer's active experts per token (#781)")
    var mtpDraftExperts: Int?

    @Flag(name: .customLong("grammar-jump-forward"), help: "Feed XGrammar-forced spans in one forward pass during constrained decoding")
    var grammarJumpForward: Bool = false

    @Option(name: .customLong("experimental-reasoning-loop-threshold"), help: "Force the reasoning closing transition when sliding-window 4-gram repetition hits this fraction in (0, 1] (#923)")
    var reasoningLoopThreshold: Double?

    @Option(name: .customLong("experimental-reasoning-repetition-penalty"), help: "Intra-reasoning repetition penalty in (1, 2] applied only inside thinking and reset on </think> (#923)")
    var reasoningRepetitionPenalty: Double?

    @Flag(name: .customLong("print-output"), help: "Print the text generated by the last run, to compare outputs across settings")
    var printOutput: Bool = false

    @Flag(help: "Skip the warmup iteration")
    var noWarmup: Bool = false

    @Flag(name: .customLong("degradation-test"), help: "Run context degradation benchmark (1k -> 128k) and output to JSON")
    var degradationTest: Bool = false

    @Option(name: .customLong("suite"), help: "Run a suite instead of the timed runs: fae-scaling measures TTFT, prefill and decode tok/s and peak memory at 1K, 4K, 16K, 32K, 64K and 128K tokens of context (capped by the model's context and the fit check), -i runs per context, and writes JSON and Markdown to logs/")
    var suite: Suite?

    @Option(name: .customLong("max-context"), help: "With --suite fae-scaling, skip contexts above this many tokens")
    var maxContext: Int?

    @Flag(name: .customLong("share"), help: "Export benchmark results to JSON format suitable for sharing (bench --share)")
    var share: Bool = false

    @Flag(name: .customLong("metal-kernels"), help: "Run the deterministic zero-weight Metal kernel microbenchmark and #228 parity suite (#878)")
    var metalKernels: Bool = false

    @Option(name: .customLong("metal-profile"), help: "Kernel benchmark profile: 'production' (default, full shapes & cache defeat) or 'smoke'")
    var metalProfile: String = "production"

    @Option(name: .customLong("metal-json"), help: "Write --metal-kernels JSON report to this path")
    var metalJson: String?

    @Option(name: .customLong("compare"), help: "Compare --metal-kernels against a saved baseline JSON and fail on regressions")
    var compare: String?

    @Option(name: .customLong("max-regression-pct"), help: "Base latency regression gate percent for --compare (default: 2.0; effective gate is max(base, 1.5x inter-pass spread), so bimodal nf4_m8 gates near ~5.7%)")
    var maxRegressionPct: Double = 2.0

    @Flag(name: .customLong("allow-debug"), help: "Allow --compare on debug builds (for local testing only)")
    var allowDebug: Bool = false

    @Flag(name: .customLong("allow-dirty"), help: "Allow --compare when baseline or candidate comes from a dirty working tree")
    var allowDirty: Bool = false

    @Flag(name: .customLong("allow-busy-ci"), help: "Allow --metal-kernels while CI Runner.Worker is active")
    var allowBusyCI: Bool = false

    func run() async throws {
        if metalKernels { return try runMetalKernelBench() }
        if metalJson != nil || compare != nil {
            throw ValidationError("--metal-json and --compare require --metal-kernels")
        }
        guard !model.isEmpty else { throw ValidationError("--model is required unless --metal-kernels is set") }
        if wiredLimit { MLXInferenceEngine.renewsResidency() }
        let resolvedPath = resolveModelPath()
        print("Benchmark — model: \(model)")
        if resolvedPath != model {
            print("  path: \(resolvedPath)")
        }
        print("  iterations: \(iterations)  tokens: \(tokens)  warmup: \(!noWarmup)\n")

        let plan = suite == nil ? nil : try await faeScalingPlan(path: resolvedPath)
        let orchestrator = makeOrchestrator()

        print("Loading model…", terminator: ""); fflush(stdout)
        try await orchestrator.loadModel(path: resolvedPath)
        print(" done\n")

        if let plan { return try await runFaeScaling(orchestrator, plan: plan) }

        if degradationTest {
            try await runDegradationTest(orchestrator: orchestrator)
            return
        }

        if !noWarmup {
            print("Warmup… ", terminator: ""); fflush(stdout)
            _ = try await orchestrator.generate(request: request())
            print("done\n")
        }

        let runs = try await timedRuns(orchestrator)
        printSummary(runs)

        let last: GenerationResponse
        if let existing = runs.last {
            last = existing
        } else {
            last = try await orchestrator.generate(request: request())
        }
        let memMB = last.memory.activeBytes / 1_048_576
        if printOutput {
            let text = last.generatedText.isEmpty ? last.reasoningText.map { "[reasoning]\n" + $0 } ?? "" : last.generatedText
            print("\n--- OUTPUT ---\n\(text)\n--- END OUTPUT ---")
        }
        print(String(format: "\n  Memory (active): %d MB", memMB))

        let tpsMean = Self.mean(runs.map(\.tokensPerSecond))
        let ttftMean = Self.mean(runs.map(\.timeToFirstToken))
        let chip = SystemProfiler.detectChipModel()
        let prefilled = Int(Self.mean(runs.map { Double($0.promptTokens - $0.cachedPromptTokens) }))
        await recordProfile(tps: tpsMean, ttft: ttftMean, chip: chip, promptTokens: prefilled)

        if share {
            printShareExport(BenchmarkShareExport(
                basalt_version: HealthResponse.version,
                model: model,
                quant: quant,
                chip: chip,
                tps_avg: (tpsMean * 100).rounded() / 100,
                ttft_avg: (ttftMean * 1000).rounded() / 1000,
                memory_active_mb: memMB,
                timestamp: Date()
            ))
        }
    }

    private func request() -> GenerationRequest {
        let text = promptRepeat > 1 ? ([UUID().uuidString] + Array(repeating: prompt, count: promptRepeat)).joined(separator: " ") : prompt
        var request = GenerationRequest(prompt: text, maxTokens: tokens, temperature: temperature)
        request.dryMultiplier = dryMultiplier
        return request.withGrammarJumpForward(grammarJumpForward)
            .withOrigin(RequestOrigin(source: "benchmark", endpoint: "PerformanceBenchmark", stream: false))
    }

    private func runDegradationTest(orchestrator: ModelOrchestratorActor<MLXInferenceEngine>) async throws {
        let profiler = ContextDegradationProfiler(orchestrator: orchestrator)
        let sizes = [1024, 4096, 8192, 16384, 32768, 65536, 131072]
        
        print("Running degradation benchmark with context sizes: \(sizes)")
        let report = try await profiler.runBenchmark(contextSizes: sizes, tokensToGenerate: tokens, iterations: iterations)
        
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        let data = try encoder.encode(report)
        let url = URL(fileURLWithPath: "context_latency.json")
        try data.write(to: url)
        
        print("\nDegradation report saved to context_latency.json")
        
        print("  Context   TPS       TTFT      Memory (MB)")
        print("  " + String(repeating: "─", count: 42))
        for p in report.dataPoints {
            print(String(format: "  %-8d  %-8.2f  %-8.3f  %-8d", p.contextSize, p.avgTPS, p.avgTTFT, p.memoryActiveMB))
        }
    }

    private func printStats(label: String, samples: [Double], unit: String) {
        guard !samples.isEmpty else { return }
        let n    = Double(samples.count)
        let mean = samples.reduce(0, +) / n
        let minV = samples.min() ?? 0
        let maxV = samples.max() ?? 0
        let variance = samples.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / n
        let stdDev = sqrt(variance)

        let paddedLabel = label.padding(toLength: 10, withPad: " ", startingAt: 0)
        let stats = String(format: "avg=%-8.3f  min=%-8.3f  max=%-8.3f  σ=%-8.3f", mean, minV, maxV, stdDev)
        print("  \(paddedLabel)  \(stats)  \(unit)")
    }

    private func resolveModelPath() -> String {
        ModelCache.resolve(repoId: model, quant: quant)?.path ?? model
    }
}

extension Benchmark {
    func validate() throws {
        guard iterations >= 1 else { throw ValidationError("--iterations must be at least 1") }
        guard tokens >= 1 else { throw ValidationError("--tokens must be at least 1") }
        guard promptRepeat >= 1 else { throw ValidationError("--prompt-repeat must be at least 1") }
        if let gpuCacheMB, gpuCacheMB < 0 {
            throw ValidationError("--gpu-cache-mb must be 0 or positive")
        }
        if let conflict = KVPrecision.flagConflict(kvBitsSet: kvBits != nil, fixed: kvBits, zones: kvZones) {
            throw ValidationError(conflict)
        }
        if maxContext != nil, suite == nil {
            throw ValidationError("--max-context needs --suite fae-scaling")
        }
        if let questTopK, !(1 ... 4096).contains(questTopK) {
            throw ValidationError("--quest-top-k takes a number of blocks in 1...4096")
        }
        if let ropeYarn, !(ropeYarn.isFinite && ropeYarn > 1 && ropeYarn <= 64) {
            throw ValidationError("--rope-yarn takes a factor in (1, 64]")
        }
        try validateReasoningControls()
    }

    private func validateReasoningControls() throws {
        if let threshold = reasoningLoopThreshold, !ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold) {
            throw ValidationError("--experimental-reasoning-loop-threshold takes a fraction in (0, 1], got \(threshold)")
        }
        if let penalty = reasoningRepetitionPenalty, !ReasoningTelemetryMath.isValidReasoningRepetitionPenalty(penalty) {
            throw ValidationError("--experimental-reasoning-repetition-penalty takes a value in (1, 2], got \(penalty)")
        }
    }
}

extension Benchmark {
    struct BenchmarkShareExport: Codable {
        let basalt_version: String
        let model: String
        let quant: String?
        let chip: String
        let tps_avg: Double
        let ttft_avg: Double
        let memory_active_mb: Int
        let timestamp: Date
    }

    static func mean(_ samples: [Double]) -> Double {
        samples.isEmpty ? 0 : samples.reduce(0, +) / Double(samples.count)
    }

    private func makeOrchestrator() -> ModelOrchestratorActor<MLXInferenceEngine> {
        var configuration = EngineConfiguration.standard
        configuration.reasoningEffort = reasoningEffort
        configuration.gpuCacheLimit = gpuCacheMB.map { $0 == 0 ? nil : $0 << 20 } ?? (512 << 20)
        configuration.kvPrecision = kvBits
        configuration.kvZones = kvZones ? .standard : nil
        configuration.kvHeadSplit = kvHeadSplit
        configuration.questTopK = questTopK
        configuration.kvSharedRow = kvSharedRow
        configuration.ropeYarn = ropeYarn
        configuration.repetitionPenalty = repetitionPenalty
        (configuration.topK, configuration.minP, configuration.seed) = (topK, minP, seed)
        (configuration.speculativeLookup, configuration.speculativeRecycling) = (speculativeLookup, speculativeRecycling)
        (configuration.mtp, configuration.mtpBlockSize, configuration.mtpDraftHead) = (mtp, mtpBlock, mtpDraftHead)
        configuration.mtpDraftExperts = mtpDraftExperts
        configuration.experimentalSamplers = dryMultiplier != nil
        configuration.grammarJumpForward = grammarJumpForward
        configuration.reasoningLoopThreshold = reasoningLoopThreshold
        configuration.reasoningRepetitionPenalty = reasoningRepetitionPenalty
        configuration.wiresWorkingSet = wiredLimit
        let engine = MLXInferenceEngine(configuration)
        return ModelOrchestratorActor(engine: engine, maxTokens: tokens, kv: OrchestratorKVOptions(precision: kvBits, zones: kvZones ? .standard : nil))
    }

    private func timedRuns(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>) async throws -> [GenerationResponse] {
        print("  #     TPS         TTFT (s)    Time (s)")
        print("  " + String(repeating: "─", count: 42))

        var runs: [GenerationResponse] = []
        for i in 1...iterations {
            let r = try await orchestrator.generate(request: request())
            runs.append(r)
            print(String(format: "  %-4d  %-10.2f  %-10.3f  %-10.2f",
                         i, r.tokensPerSecond, r.timeToFirstToken, r.generationTime))
        }
        return runs
    }

    private func printSummary(_ runs: [GenerationResponse]) {
        var finishReasons: [String: Int] = [:]
        for r in runs { finishReasons["\(r.finishReason)", default: 0] += 1 }

        print()
        printStats(label: "TPS",          samples: runs.map(\.tokensPerSecond),  unit: "tok/s")
        printStats(label: "TTFT",         samples: runs.map(\.timeToFirstToken), unit: "s")
        printStats(label: "GenTime",      samples: runs.map(\.generationTime),   unit: "s")
        print("  Finish      " + finishReasons.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))
        if speculativeLookup || mtp {
            let draftTokens = runs.reduce(0) { $0 + ($1.draftTokens ?? 0) }
            let acceptedDraftTokens = runs.reduce(0) { $0 + ($1.acceptedDraftTokens ?? 0) }
            let rate = draftTokens == 0 ? 0 : Double(acceptedDraftTokens) / Double(draftTokens)
            print(String(format: "  Drafts      accepted %d of %d (α = %.3f)", acceptedDraftTokens, draftTokens, rate))
        }
    }

    private func recordProfile(tps: Double, ttft: Double, chip: String, promptTokens: Int) async {
        var measurement = BenchmarkMeasurement(
            modelId: ModelCache.canonicalRepoId(from: model),
            chipModel: chip,
            measuredTPS: tps,
            measuredTTFT: ttft,
            timestamp: Date(),
            quant: quant
        )
        measurement.promptTokens = promptTokens
        do {
            try await HardwareBenchmarkProfileStore.shared.record(measurement)
            print("  Hardware profile updated: \(HardwareBenchmarkProfileStore.defaultProfilePath) (measured ✓)")
        } catch {
            print("  Hardware profile NOT updated: \(error.localizedDescription)")
            if error is DecodingError {
                print("  \(HardwareBenchmarkProfileStore.defaultProfilePath) is unreadable — move or delete it to start a fresh profile.")
            }
        }
    }

    private func printShareExport(_ export: BenchmarkShareExport) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(export), let jsonStr = String(data: data, encoding: .utf8) {
            print("\n--- BENCHMARK SHARE EXPORT (bench --share) ---")
            print(jsonStr)
            print("----------------------------------------------\n")
        }
    }
}
