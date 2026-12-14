import Foundation
import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import BasaltServer
import BasaltSpeech
import BasaltHarness
import BasaltCloud

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct ServeCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "serve",
        abstract: "Start the Basalt inference server (REST + optional MCP stdio)"
    )

    @Argument(help: "Optional model repo ID, local path, or cr.hf.co/... container reference")
    var target: String?

    @Option(
        name: .customLong("model"),
        help: "Model repo ID (e.g. mlx-community/gemma-4-e4b-it-4bit) or local path"
    )
    var model: String?

    @Option(
        name: .customLong("model-path"),
        help: "Explicit local path to model directory (overrides --model cache lookup)"
    )
    var modelPath: String?

    @Option(name: .customLong("quant"), help: "Quantization subfolder inside the repo (e.g. 2bit | 4bit) — for repos shipping several variants")
    var quant: String?

    @Option(
        name: .customLong("embedding-model"),
        help: "Embedding model served on /v1/embeddings next to the chat model: repo ID (resolved from the Hugging Face cache like --model) or local path; BERT, RoBERTa, XLM-RoBERTa, DistilBERT, NomicBERT, Qwen3-Embedding, LFM2.5-Embedding, DINOv3 or SigLIP 2"
    )
    var embeddingModel: String?

    @Option(
        name: .customLong("embedding-adapter"),
        help: "LoRA adapter directory (adapter_config.json and adapters.safetensors) applied to --embedding-model at startup for bidirectional mean-pooled embeddings"
    )
    var embeddingAdapter: String?

    @OptionGroup var decision: DecisionOptions

    @Option(
        name: .customLong("rerank-model"),
        help: "Reranker served on /v1/rerank next to the chat model: repo ID or local path of an encoder cross-encoder, Qwen3-Reranker or Jina reranker (its name must contain \"rerank\")"
    )
    var rerankModel: String?

    @Option(
        name: .customLong("tts-model"),
        help: "Speech synthesis model served on /v1/audio/speech and /v1/audio/voices: repo ID or local path (Kokoro-82M ANE/MLX, Qwen3-TTS, Chatterbox, Fun-CosyVoice3) or apple-speech"
    )
    var ttsModel: String?

    @Option(
        name: .customLong("duplex-model"),
        help: "Full-duplex speech-to-speech model served on /v1/audio/duplex and /v1/audio/duplex/models: repo ID or local path (Moshi-7B + Mimi)"
    )
    var duplexModel: String?

    @Option(
        name: .customLong("image-model"),
        help: "Image generation and editing model served on /v1/images/generations and /v1/images/edits: repo ID or local path (FLUX.2/3-klein, Z-Image-Turbo, Iris-3B, SANA-1.5, Bonsai-4B, Step1X-Edit)"
    )
    var imageModel: String?

    @Option(
        name: .customLong("video-model"),
        help: "Audio-visual Video DiT model served on /v1/videos/generations: repo ID or local path (Kandinsky, Wan 2.2, LTX-2, LingBot-Video)"
    )
    var videoModel: String?

    @OptionGroup var sampling: SamplingOptions

    @OptionGroup var kvCache: KVCacheOptions

    @OptionGroup var expertStreaming: ExpertStreamingOptions

    @OptionGroup var expertPlacement: ExpertPlacementOptions

    @OptionGroup var promptCache: PromptCacheOptions

    @OptionGroup var promptCacheDisk: PromptCacheDiskOptions

    @OptionGroup var speculative: SpeculativeOptions

    @OptionGroup var experimental: ExperimentalServeOptions

    @OptionGroup var wsc: WSCOptions

    @OptionGroup var thinking: ThinkingOptions

    @OptionGroup var reasoningMonitor: ReasoningMonitorOptions

    @OptionGroup var network: ServeNetworkOptions

    @OptionGroup var pipeline: PipelineOptions

    @Option(
        name: .customLong("max-concurrent"),
        help: "Generations decoding at the same time; each holds its own KV cache (default: 1)"
    )
    var maxConcurrent: Int = 1

    @Option(
        name: .customLong("batch-slots"),
        help: "Generations decoded together in one batched forward, on models whose KV cache is plain attention in every layer; needs --max-concurrent 2 or more (default: 1, off)"
    )
    var batchSlots: Int = 1

    @Flag(name: .customLong("wired-limit"), inversion: .prefixedNo, help: "Hold the wired memory limit at Metal's recommended working set while a model is loaded (on Gemma 4 26B-A4B it cut swap by 41% under competing memory pressure and changed nothing without it)")
    var wiredLimit: Bool = true

    @Flag(name: .customLong("require-verified"), help: "Before loading, re-hash every file of the model snapshot against its sidecar or Hub tree API digest and refuse to start when any file is unverified or mismatched; a download it needs refuses files the server sends no digest for") var requireVerified = false

    @Flag(name: .customLong("model-probe"), inversion: .prefixedNo, help: "Probe a model once per fingerprint at load (chat template, tokenizer round trip, stop tokens, finite logits, entropy, perplexity, two greedy known answers; cached in ~/.basalt/model-probes) and refuse to load it when a check fails")
    var modelProbe: Bool = true

    @Option(
        name: .customLong("max-queue"),
        help: "Requests waiting for a generation slot; beyond it the server answers 503 with Retry-After (default: 8)"
    )
    var maxQueue: Int = 8

    @Option(name: .customLong("max-tokens"), help: "Default maximum tokens to generate (default: 65536, range: 2048-128000)")
    var maxTokens: Int = 65536

    @Flag(name: .customLong("pin-model"), help: "Serve every request with the loaded model whatever its \"model\" field names: no request loads or switches a model, even while the startup load runs (switch with POST /v1/models/load or the MCP tool)")
    var pinModel = false

    @OptionGroup var mcpOptions: MCPOptions

    @Option(name: .customLong("adapter"), help: "Serve a LoRA adapter on the loaded model as name=directory or name=hf:org/repo (a Hugging Face repo, taken from the local cache or, after checking that it holds an adapter, downloaded and verified like a model); an mlx-lm adapter (adapter_config.json and adapters.safetensors) or a PEFT one (adapter_model.safetensors), checked against the model at startup; repeatable. A request picks one with the X-Basalt-Adapter header (unknown name: 400); requests for different adapters take turns, the same adapter runs concurrently") var adapters: [String] = []

    @Option(name: .customLong("harness-adapter"), help: "Auto-route a detected coding harness to a registered adapter as harness=name (claude-code, opencode, pi, hermes); repeatable. Explicit X-Basalt-Adapter overrides the route (none or base forces the base model)")
    var harnessAdapters: [String] = []

    @Option(name: .customLong("default-adapter"), help: "Fallback registered adapter name used when no X-Basalt-Adapter header or --harness-adapter mapping matches")
    var defaultAdapter: String?
    @Option(name: .customLong("overlay"), help: "JSON overlay manifest file exported by overlay_export, applied at model load after fingerprint and gate verification; repeatable") var overlays: [String] = []
    @Option(name: .customLong("dke-calib"), help: "DKE whitening calibration file (.dke-calib) used to activate --dke-overlay binaries")
    var dkeCalib: String?
    @Option(name: .customLong("dke-overlay"), help: "Named DKE compiled binary overlay in name=path.bwse form (selected via X-Basalt-DKE-Overlay); repeatable")
    var dkeOverlays: [String] = []

    @Flag(name: .customLong("dry-run"), help: "Perform a dry-run memory feasibility assessment and exit without starting the server")
    var dryRun: Bool = false

    @Flag(name: .customLong("stats"), help: "Periodically output inference telemetry (tok/s, TTFT, RAM, MLX GPU memory, active requests)")
    var stats: Bool = false

    @Option(name: .customLong("stats-interval"), help: "Interval in seconds between periodic telemetry stats outputs (default: 5)")
    var statsInterval: Int = 5

    @Option(
        name: .customLong("canary-minutes"),
        help: "Every N minutes, when no request is running or queued, send one tiny known-answer request (17 + 25, greedy, thinking off) at background priority and count pass/fail in the telemetry snapshot (default: off)"
    )
    var canaryMinutes: Int?

    @Flag(
        name: .customLong("no-memory-coordinator"),
        help: "Keep the load-time memory limits: do not shrink the MLX allocator cache and prompt cache, or refuse long prompts, when macOS reports memory pressure"
    )
    var noMemoryCoordinator = false

    @Flag(
        name: .customLong("no-thermal-policy"),
        help: "Keep the full prefill chunk and admit long prompts when macOS reports a serious or critical thermal state"
    )
    var noThermalPolicy = false

    @OptionGroup var cloud: CloudFallbackOptions

    @OptionGroup var sessionLog: SessionLogOptions

    @Option(name: .long, help: "Log level: debug | info | warn | error (default: info)")
    var logLevel: ServerConfig.LogLevel = .info

    static let defaultModel = "AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit"

    mutating func run() async throws {
        let spec = try prepareCompose()
        try validateRingAttention()
        if wiredLimit { MLXInferenceEngine.renewsResidency() }
        experimental.applyKernelEnvironment()
        await applyPipelinePreset()
        if dryRun { return await assessMemory() }

        let network = try resolveAccess()

        let resolvedPath = try await resolveModelPath()

        var config = try ServerConfig(
            modelPath: resolvedPath,
            restPort:  network.port,
            host:      network.host,
            apiKey:    network.apiKey,
            access:    .init(
                rateLimitPerMinute: network.rateLimit, rateBurst: network.rateBurst,
                allowedOrigins: network.allowedOrigins, virtualKeys: network.virtualKeys)
        )
        config.modelId = model ?? target ?? modelPath
        config.maxTokens = maxTokens
        config.logLevel = logLevel
        config.experimentalZeroCopyBody = experimental.zeroCopyBody
        config.harnessRouting = try harnessRoutingTable()

        BasaltLogger.globalLevel = config.logLevel.basaltLevel

        let telemetry = TelemetryTracker()
        let engine = try makeEngine(telemetry: telemetry)
        try await prepareWSC(for: engine, modelPath: resolvedPath)
        let orchestrator = try await makeOrchestrator(
            engine: engine, maxTokens: config.maxTokens, telemetry: telemetry, composeMonitor: spec?.reasoningMonitor)
        if let spec, !mcp { return try await runComposed(spec, ComposeBoot(config: config, engine: engine, orchestrator: orchestrator, chatPath: resolvedPath)) }
        try await runDirect(
            spec,
            DirectServeBoot(config: config, engine: engine, orchestrator: orchestrator, resolvedPath: resolvedPath, port: network.port)
        )
    }
}

extension ServeCommand {
    var mcp: Bool { mcpOptions.mcp }
    var rest: Bool { mcpOptions.rest }
    var imageDirs: [String] { mcpOptions.imageDirs }
    var researchTools: Bool { mcpOptions.researchTools }

    func makeMCPServer(
        orchestrator: any ModelOrchestrating,
        resolvedPath: String,
        decisions: (any DecisionEngine)?,
        stages: PipelineStages,
        pipelines: PipelineRegistry? = nil,
        imageSynthesizer: (any ImageSynthesizer)? = nil
    ) throws -> MCPServer {
        MCPServer(
            orchestrator: orchestrator,
            modelId: resolvedPath.split(separator: "/").last.map { String($0) },
            library: HarnessExperienceLibrary(rootDirectory: HarnessExperienceLibrary.defaultRoot)
        )
        .withResearchTools(researchTools)
        .withToolFilter(try mcpOptions.toolFilter())
        .withImageDirectories(imageDirs.map { URL(fileURLWithPath: $0) })
        .withDecisions(decisions)
        .withPipeline(stages)
        .withPipelines(pipelines)
        .withImageSynthesizer(imageSynthesizer)
        .withSelfEditGPULock { operation in
            try await GPULock.withLock(timeout: .seconds(300)) {
                try await operation()
            }
        }
        .withSelfEditEditorFactory { request, editorSpec in
            try Self.makeMCPCloudEditor(request: request, editorSpec: editorSpec)
        }
    }

    static func makeMCPCloudEditor(
        request: SelfEditRunRequest,
        editorSpec: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> (any EditSessionEditor)? {
        let spec = try SelfEditEditorSpec.parse(editorSpec)
        guard case .cloudGemini(let modelName) = spec else { return nil }
        return try SelfEditCommand.buildCloudEditor(
            options: SelfEditCommand.CloudEditorOptions(
                modelName: modelName,
                allowCloudEditor: request.allowCloudEditor,
                maxCloudUsd: request.budget.maxCloudUSD ?? 2.0,
                maxTokens: max(128, request.maxEditorTokens),
                privateStrings: request.split.reservedFenceStrings(),
                practiceIds: request.split.practice.map(\.id)
            ),
            environment: environment
        )
    }

    private func makeOrchestrator(
        engine: MLXInferenceEngine, maxTokens: Int, telemetry: TelemetryTracker, composeMonitor: ReasoningMonitorPolicy? = nil
    ) async throws -> ModelOrchestratorActor<MLXInferenceEngine> {
        if batchSlots > 1, maxConcurrent < 2 {
            log("\(yellow("[warn]")) --batch-slots \(batchSlots) has no effect with --max-concurrent \(maxConcurrent): only one generation runs at a time")
        }
        let sessionLogWriter = sessionLog.writer()
        if let sessionLogWriter {
            log("Session log: \(sessionLog.mode.rawValue) → \(sessionLogWriter.directory.path) (0700; `--session-log meta` keeps no content, `--session-log off` disables)")
        }
        let orchestrator = ModelOrchestratorActor(
            engine: engine, maxTokens: maxTokens, kv: .init(precision: kvCache.bits?.fixedPrecision, adaptive: kvCache.bits == .auto, zones: kvCache.zones),
            telemetry: telemetry, gate: GenerationGate(maxConcurrent: maxConcurrent, maxQueue: maxQueue), sessionLog: sessionLogWriter)
        await orchestrator.setAdaptiveThinkingBudget(thinking.experimentalAdaptiveThinkingBudget)
        await orchestrator.setReasoningMonitorPolicy(try reasoningMonitor.resolvedPolicy(fallback: composeMonitor))
        await orchestrator.setPinsModel(pinModel)
        return orchestrator
    }

    static func resolveNetwork(_ flags: NetworkSettings.Flags = NetworkSettings.Flags(), configFile: String?) throws -> NetworkSettings {
        try NetworkSettings.resolve(flags, file: ConfigSection.serverConfig(at: configFile))
    }

    static func resolveCloudFallback(
        _ flags: CloudFallbackSettings.Flags = CloudFallbackSettings.Flags(), disabled: Bool = false, configFile: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        savedOpenRouterKey: () -> String? = { CloudCommand.loadConfig()?.apiKey }
    ) throws -> CloudFallbackSettings? {
        guard !disabled else { return nil }
        return try CloudFallbackSettings.resolve(
            flags, section: ConfigSection.cloudFallback(at: configFile), environment: environment, savedOpenRouterKey: savedOpenRouterKey)
    }
}

enum KVBitsSetting: Equatable, ExpressibleByArgument {
    case auto
    case fixed(KVPrecision)

    init?(argument: String) {
        if argument == "auto" {
            self = .auto
        } else if let precision = KVPrecision(argument: argument) {
            self = .fixed(precision)
        } else {
            return nil
        }
    }

    var fixedPrecision: KVPrecision? {
        if case .fixed(let precision) = self { return precision }
        return nil
    }

    var budgetPrecision: KVPrecision? {
        fixedPrecision ?? KVCacheGeometry.adaptiveKVPrecisionLadder.last ?? nil
    }

    static let zonesHelp = ArgumentHelp(
        "With --kv-bits: keep the first \(KVZones.standard.sinkTokens) and the last \(KVZones.standard.windowTokens) tokens of each full-attention layer in fp16 and quantize the tokens between them as they arrive")

    static let zonesAssumption = "assumed to apply; serve checks the model at load and sizes a model whose attention bypasses the zoned cache (such as KV-shared Gemma 4 E2B/E4B) or whose head dimension has no quantization group as uniform --kv-bits, k8v4 as 8-bit"

    static let evictHelp = ArgumentHelp(
        "With --kv-zones: drop this fraction (0 to 0.9) of the middle tokens of each full-attention layer as they leave the recent window, the ones whose keys have the largest L2 norm (default: keep all)")

    static func evictionSizing(_ fraction: Double?) -> String? {
        guard let fraction, fraction > 0 else { return nil }
        return "budget sized with \(Int((fraction * 100).rounded()))% of each full-attention layer's quantized middle evicted; serve keeps every token, and sizes so, on a model that prefills more than the recent window in one pass"
    }

    static func zones(_ enabled: Bool, evicting fraction: Double? = nil) -> KVZones? {
        enabled ? KVZones.standard.evicting(fraction ?? 0) : nil
    }

    static func validate(zones: Bool, bits: KVBitsSetting?, evict: Double? = nil) throws {
        if let conflict = KVPrecision.flagConflict(kvBitsSet: bits != nil, fixed: bits?.fixedPrecision, zones: zones) {
            throw ValidationError(conflict)
        }
        guard let evict else { return }
        guard zones else { throw ValidationError("--kv-evict needs --kv-zones: it drops tokens from the zoned cache's quantized middle") }
        guard KVZones.evictionFractions.contains(evict) else {
            throw ValidationError("--kv-evict takes a fraction between 0 and 0.9, got \(evict)")
        }
    }
}

extension ServerConfig.LogLevel: ExpressibleByArgument {}

extension SessionLogMode: ExpressibleByArgument {}
