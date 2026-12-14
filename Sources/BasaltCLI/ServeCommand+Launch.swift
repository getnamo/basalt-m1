import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer

struct ServerLaunch: Sendable {
    let config: ServerConfig
    let startREST: Bool
    let mcpServer: MCPServer?
    var embeddings: (any EmbeddingEngine)? = nil
    var decisions: (any DecisionEngine)? = nil
    var pipeline = PipelineStages()
    var pipelines: PipelineRegistry? = nil
    var compose: ComposeControl? = nil
    var statsInterval: Int? = nil
    var canaryInterval: Duration? = nil
    var shutdownDeadline: Duration = .seconds(5)
    var handleSignals = true
    var announceReady = false
    var onBind: (@Sendable (Int) -> Void)? = nil
    var startup: (@Sendable () async throws -> Void)? = nil
    var speechSynthesizer: (any SpeechSynthesizer)? = nil
    var duplexSpeech: (any DuplexSpeechProvider)? = nil
    var imageSynthesizer: (any ImageSynthesizer)? = nil
    var videoSynthesizer: (any VideoSynthesizer)? = nil
    var researchTools = false
    var toolFilter = MCPToolFilter.standard
}

extension ServerLaunch {
    var readyHandler: (@Sendable (Int) -> Void)? {
        guard announceReady || onBind != nil else { return nil }
        let (announces, onBind) = (announceReady, onBind)
        return { port in
            if announces { ServeCommand.announce(port: port) }
            onBind?(port)
        }
    }
}

extension ServeCommand {
    func validate() throws {
        if model != nil, target != nil {
            throw ValidationError("Pass either --model or a positional model/container argument, not both")
        }
        if let duplexModel, duplexModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--duplex-model must be a non-empty repo ID or local path")
        }
        try sessionLog.validateRetention()
        if network.announceReady, mcp { throw ValidationError("--announce-ready writes to stdout, which --mcp uses for JSON-RPC; use one or the other") }
        let adapterSpecs = try Self.adapterSources(adapters)
        try validateHarnessRouting(registeredAdapters: Set(adapterSpecs.keys))
        try validateOverlays()
        try validateDKEOverlays()
        guard maxConcurrent >= 1 else {
            throw ValidationError("--max-concurrent must be at least 1, got \(maxConcurrent)")
        }
        guard batchSlots >= 1 else {
            throw ValidationError("--batch-slots must be at least 1, got \(batchSlots)")
        }
        guard maxQueue >= 0 else {
            throw ValidationError("--max-queue must be 0 or more, got \(maxQueue)")
        }
        if let canaryMinutes, !(1...10_080).contains(canaryMinutes) {
            throw ValidationError("--canary-minutes must be between 1 and 10080, got \(canaryMinutes)")
        }
        try network.validateRates()
        guard (0...1).contains(promptCache.cacheBlendRatio) else {
            throw ValidationError("--cache-blend-ratio must be between 0 and 1, got \(promptCache.cacheBlendRatio)")
        }
        try kvCache.validateCombination()
        try validateKVSharedRow()
        try validatePagedKV()
        try validateRingAttention(deferHostfileIfCompose: pipeline.compose != nil)
        try validateMTPCombination()
        try promptCacheDisk.validate(sessionLog: sessionLog.mode)
        guard promptCacheDisk.megabytes == 0 || promptCache.promptCacheMB != 0 else {
            throw ValidationError("--prompt-cache-disk-mb persists the in-memory prompt cache, which --prompt-cache-mb 0 turns off")
        }
    }

    var targetModel: String { model ?? target ?? modelPath ?? Self.defaultModel }

    func assessMemory() async {
        log("🔍 Performing dry-run memory assessment for \(bold(targetModel))…")
        let assessment = await MemoryEvaluator(
            expertStreaming: expertStreaming.setting, disableExpertStreaming: expertStreaming.disabled, perLayerTableOnDisk: experimental.pleOnDisk
        ).evaluate(
            modelId: targetModel, kvPrecision: kvCache.bits?.budgetPrecision, kvZones: kvCache.zones)
        let lines = assessment.reportLines(
            kvZones: kvCache.zoned, kvEvict: kvCache.evict,
            fits: "✓ Dry-run passed: Model fits in memory budget.", exceeds: "❌ Dry-run warning: Model exceeds available RAM!")
        fputs("\n" + (lines + ["", ""]).joined(separator: "\n"), stderr)
    }

    func makeEngine(telemetry: TelemetryTracker? = nil) throws -> MLXInferenceEngine {
        var configuration = EngineConfiguration.standard
        sampling.configure(&configuration)
        promptCache.configure(&configuration)
        speculative.configure(&configuration)
        (configuration.kvPrecision, configuration.kvZones) = (kvCache.bits?.fixedPrecision, kvCache.zones)
        (configuration.kvHeadSplit, configuration.questTopK) = (kvCache.headSplit, kvCache.questTopK)
        configuration.ropeYarn = kvCache.ropeYarn
        (configuration.attentionBackend, configuration.mobaTopK, configuration.nsaWindow) = (kvCache.attentionBackend, kvCache.mobaTopK, kvCache.nsaWindow)
        configuration.batchSlots = maxConcurrent >= 2 ? batchSlots : 1
        configuration.wiresWorkingSet = wiredLimit
        configuration.expertStreaming = expertStreaming.setting
        configuration.disableExpertStreaming = expertStreaming.disabled
        configuration.expertPlacement = expertPlacement.settings
        configuration.probesModel = modelProbe
        configuration.visionTowerBundle = experimental.aneVisionTower
        configuration.imageTokenBudget = experimental.imageTokenBudget
        configuration.smallMKernel = experimental.smallMKernel
        configuration.q3Kernel = experimental.q3Kernel
        configuration.learnedLevelsKernel = experimental.learnedLevelsKernel
        configuration.vectorCodebookKernel = experimental.vectorCodebookKernel
        configuration.pleOnDisk = experimental.pleOnDisk
        configuration.kvSharedRow = experimental.kvSharedRow
        configuration.kvUnrotatedKey = experimental.kvUnrotatedKey
        configuration.pagedKV = experimental.pagedKV
        configuration.ringShards = experimental.ringAttention
        configuration.ringHostfile = experimental.ringHostfile
        configuration.dllm = experimental.dllm
        configuration.expertRoutingTelemetry = experimental.expertRoutingTelemetry
        configuration.reasoningLoopThreshold = experimental.reasoningLoopThreshold
        configuration.reasoningRepetitionPenalty = experimental.reasoningRepetitionPenalty
        configuration.experimentalWSCAdapter = experimental.wscAdapter
        let engine = MLXInferenceEngine(configuration, promptCacheDisk: try promptCacheDisk.store(), telemetry: telemetry)
        if let ringBackend = experimental.ringBackend {
            engine.configureRingBackend(ringBackend)
        }
        return engine
    }

    @Sendable static func announce(port: Int) {
        FileHandle.standardOutput.write(Data((RESTServer.readyLine(port: port) + "\n").utf8))
    }
}

extension ServeCommand {
    static func runServers(_ launch: ServerLaunch, orchestrator: any ModelOrchestrating) async throws {
        await orchestrator.telemetry.installDefaultSinkIfEmpty(SwiftMetricsSink())
        defer {
            await withTaskCancellationShield {
                await launch.duplexSpeech?.unload()
                await orchestrator.shutdown(deadline: launch.shutdownDeadline)
            }
        }
        try await withThrowingTaskGroup(of: Bool.self) { group in
            if launch.startREST {
                let restServer = RESTServer(
                    orchestrator: orchestrator,
                    config: launch.config,
                    embeddings: launch.embeddings,
                    shutdownDeadline: launch.shutdownDeadline,
                    handleSignals: launch.handleSignals
                ).withDecisions(launch.decisions).withPipeline(launch.pipeline).withPipelines(launch.pipelines, compose: launch.compose)
                    .withSpeechSynthesizer(launch.speechSynthesizer)
                    .withDuplexSpeech(launch.duplexSpeech)
                    .withImageSynthesizer(launch.imageSynthesizer)
                    .withVideoSynthesizer(launch.videoSynthesizer)
                    .withModelHub(.live(converter: UniversalModelConverter(), composer: UniversalAdapterComposer()))
                    .withResearchTools(launch.researchTools, filter: launch.toolFilter)
                    .withReadyHandler(launch.readyHandler)
                group.addTask { try await restServer.run(); return true }
            }
            if let mcpServer = launch.mcpServer {
                if launch.startREST {
                    group.addTask { await mcpServer.run(); return true }
                } else {
                    group.addTask {
                        try await mcpServer.runServiceGroup(shutdownDeadline: launch.shutdownDeadline, handleSignals: launch.handleSignals)
                        return true
                    }
                }
            }
            if let interval = launch.canaryInterval {
                group.addTask { await Canary.run(every: interval, on: orchestrator); return true }
            }
            if let interval = launch.statsInterval {
                group.addTask {
                    while (try? await Task.sleep(for: .seconds(interval))) != nil {
                        let snapshot = await orchestrator.telemetrySnapshot()
                        fputs("\(snapshot.formattedStatsLine)\n", stderr)
                    }
                    return true
                }
            }
            if let startup = launch.startup { group.addTask { try await startup(); return false } }
            while let ends = try await group.next(), !ends {}
            group.cancelAll()
        }
    }
}
