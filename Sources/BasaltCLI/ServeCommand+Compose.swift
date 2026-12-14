import Foundation
import ArgumentParser
import BasaltCore
import BasaltCloud
import BasaltInference
import BasaltServer

extension ServeCommand {
    static let openRouterAnswers = URL(string: "https://openrouter.ai/api/v1")!

    mutating func prepareCompose() throws -> ComposeSpec? {
        guard let spec = try composeSpec() else { return nil }
        try applyComposeSpec(spec)
        return spec
    }

    mutating func applyComposeSpec(_ spec: ComposeSpec) throws {
        if model == nil, target == nil, modelPath == nil {
            let entryModel = spec.answer.isEmpty ? (spec.firstLocalGraphModel ?? "") : spec.answer
            let source = spec.local(entryModel) ?? entryModel
            if !source.isEmpty {
                if source.hasPrefix("/") || source.hasPrefix(".") || source.hasPrefix("~") {
                    modelPath = (source as NSString).expandingTildeInPath
                } else {
                    model = source
                }
            }
        }
        applyComposeExperimental(spec.experimental, usesSpeech: spec.usesSpeechAnalyzer)
        applyComposeKernels(spec.experimental)
        applyComposeMCP(spec.mcp)
        try experimental.validate()
        try expertStreaming.validate()
        try kvCache.validateCombination()
        try validateKVSharedRow()
        try validatePagedKV()
        try validateRingAttention()
        try validateMTPCombination()
        try mcpOptions.validate()
    }

    private mutating func applyComposeKernels(_ exp: ComposeSpec.Experimental) {
        if exp.zeroCopyBody { experimental.zeroCopyBody = true }
        if exp.smallMKernel { experimental.smallMKernel = true }
        if exp.q3Kernel { experimental.q3Kernel = true }
        if exp.learnedLevelsKernel { experimental.learnedLevelsKernel = true }
        if exp.vectorCodebookKernel { experimental.vectorCodebookKernel = true }
        if exp.pleOnDisk { experimental.pleOnDisk = true }
        if exp.kvSharedRow { experimental.kvSharedRow = true }
        if exp.kvUnrotatedKey { experimental.kvUnrotatedKey = true }
        if exp.pagedKV { experimental.pagedKV = true }
        if experimental.ringAttention == nil, let shards = exp.ringAttention { experimental.ringAttention = shards }
    }

    private mutating func applyComposeExperimental(_ exp: ComposeSpec.Experimental, usesSpeech: Bool) {
        if usesSpeech { experimental.speechAnalyzer = true }
        if experimental.imageFallback == nil, exp.imageFallback == "ocr" { experimental.imageFallback = .ocr }
        if experimental.aneVisionTower == nil, let tower = exp.aneVisionTower { experimental.aneVisionTower = tower }
        if experimental.imageTokenBudget == nil, let budget = exp.imageTokenBudget { experimental.imageTokenBudget = budget }
        if experimental.telemetryConfidenceEvery == 0, let every = exp.telemetryConfidenceEvery { experimental.telemetryConfidenceEvery = every }
        if exp.adaptiveThinkingBudget { thinking.experimentalAdaptiveThinkingBudget = true }
        if experimental.reasoningLoopThreshold == nil, let threshold = exp.reasoningLoopThreshold {
            experimental.reasoningLoopThreshold = threshold
        }
        if experimental.reasoningRepetitionPenalty == nil, let penalty = exp.reasoningRepetitionPenalty {
            experimental.reasoningRepetitionPenalty = penalty
        }
        applyComposeInferenceExperimental(exp)
    }

    private mutating func applyComposeInferenceExperimental(_ exp: ComposeSpec.Experimental) {
        if exp.samplers { sampling.experimentalSamplers = true }
        if exp.mtpDraftHead { speculative.mtpDraftHead = true }
        if speculative.mtpDraftExperts == nil, let k = exp.mtpDraftExperts { speculative.mtpDraftExperts = k }
        if exp.expertStreaming { expertStreaming.enabled = true }
        if expertStreaming.cacheGB == nil, let cacheGB = exp.expertCacheGB { expertStreaming.cacheGB = cacheGB }
        if kvCache.headSplit == nil, let split = exp.kvHeadSplit { kvCache.headSplit = split }
        if kvCache.questTopK == nil, let topK = exp.questTopK { kvCache.questTopK = topK }
        if kvCache.ropeYarn == nil, let factor = exp.ropeYarn { kvCache.ropeYarn = factor }
    }

    private mutating func applyComposeMCP(_ specMCP: ComposeSpec.MCP) {
        if specMCP.enabled { mcpOptions.mcp = true }
        if specMCP.rest { mcpOptions.rest = true }
        if specMCP.researchTools { mcpOptions.researchTools = true }
        if mcpOptions.enable.isEmpty { mcpOptions.enable = specMCP.enable }
        if mcpOptions.disable.isEmpty { mcpOptions.disable = specMCP.disable }
        if mcpOptions.imageDirs.isEmpty { mcpOptions.imageDirs = specMCP.imageDirs }
    }

    func composeSpec() throws -> ComposeSpec? {
        guard let reference = pipeline.compose else { return nil }
        do {
            return try ComposeFile.load(reference, context: .machine.overriding(assignments: pipeline.composeSet, profiles: pipeline.composeProfile))
        } catch {
            log("\(red("[error]")) \(error.description)")
            throw ExitCode.failure
        }
    }

    func cloudLimits(_ spec: ComposeSpec?) -> [String: Double] {
        var limits: [String: Double] = [:]
        for model in spec?.models.values ?? [:].values {
            if case .cloud(_, let id) = model.source, let budget = model.budget { limits[id] = budget }
        }
        if let total = spec?.budget { limits[CloudGateCore.total] = total }
        if let (_, cloud) = decision.cloud, let budget = decision.budgetPerDay { limits[cloud] = budget }
        return limits
    }

    func cloudGate(_ spec: ComposeSpec?) -> CloudGate {
        CloudGate(limits: cloudLimits(spec), storage: DecisionOptions.spendFile)
    }

    func key(_ spec: ComposeSpec, _ name: String) -> String {
        ProcessInfo.processInfo.environment[spec.models[name]?.apiKeyEnv ?? decision.keyEnvironment] ?? ""
    }

    func composedDecisions(
        _ spec: ComposeSpec, local: (any DecisionEngine)?, gate: GenerationGate, besideDecode: Bool, cloudGate: CloudGate
    ) throws -> (any DecisionEngine)? {
        try composedDecisions(spec, locals: spec.cascade.last.flatMap { last in local.map { [last: $0] } } ?? [:], gate: gate, besideDecode: besideDecode, cloudGate: cloudGate)
    }

    func composedDecisions(
        _ spec: ComposeSpec, locals: [String: any DecisionEngine], gate: GenerationGate, besideDecode: Bool, cloudGate: CloudGate
    ) throws -> (any DecisionEngine)? {
        guard let last = spec.cascade.last, locals[last] != nil else { return nil }
        do {
            let stages: [any DecisionEngine] = try spec.cascade.compactMap { name in
                guard case .cloud(let provider, let id)? = spec.models[name]?.source else {
                    return locals[name].map { GatedDecisionEngine.serving($0, gate: gate, besideDecode: besideDecode) ?? $0 }
                }
                let sharesMedia = spec.models[name]?.data == ComposeSpec.shareMedia
                return GuardedDecisionEngine(
                    try RemoteDecisionEngine(
                        model: id,
                        apiKey: key(spec, name),
                        provider: CloudDecisionProvider(rawValue: provider) ?? .openRouter,
                        sharesPerceived: sharesMedia
                    ),
                    gate: cloudGate
                )
            }
            guard stages.count > 1 else { return stages.first }
            log("Decisions → \(spec.cascade.joined(separator: " → ")); confidence below \(spec.escalateBelow ?? decision.escalateBelow) goes on to the next stage")
            return CascadeDecisionEngine(stages: stages, escalateBelow: spec.escalateBelow ?? decision.escalateBelow)
        } catch {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }
}

extension ServeCommand {
    func composeHost(
        _ spec: ComposeSpec,
        start: ComposeStart,
        engine: MLXInferenceEngine,
        chatPath: String? = nil,
        memory: MemoryCoordinator? = nil
    ) async throws -> ComposeHost {
        let host = ComposeHost(
            services: ComposeServices(serve: self, chat: engine, chatPath: chatPath, memory: memory),
            spec: spec,
            start: start
        )
        do {
            try await host.start(defaultDecisions: start.decisions)
        } catch {
            log("\(red("[error]")) compose: \(error.localizedDescription)")
            throw ExitCode.failure
        }
        log("Compose \(bold(spec.name)): pipelines \(spec.pipelineNames.map { $0 == ComposeSpec.defaultPipeline ? "/v1/pipeline" : "/v1/pipelines/\($0)" }.joined(separator: ", ")); GET /v1/compose for status")
        return host
    }
}

extension Optional {
    func asyncMap<T>(_ transform: (Wrapped) async throws -> T) async rethrows -> T? {
        guard let value = self else { return nil }
        return try await transform(value)
    }
}
