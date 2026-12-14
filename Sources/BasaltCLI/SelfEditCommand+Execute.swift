import ArgumentParser
import BasaltBench
import BasaltCloud
import BasaltCore
import BasaltInference
import Foundation

extension SelfEditCommand {
    func parseSeeds() throws -> [UInt64] {
        let parsed = seeds.split(separator: ",").compactMap { UInt64($0.trimmingCharacters(in: .whitespaces)) }
        guard !parsed.isEmpty else {
            throw ValidationError("--seeds must be a non-empty comma-separated list of unsigned integers")
        }
        return parsed
    }

    func resolveModelPath() throws -> String {
        guard let model, !model.isEmpty else {
            throw ValidationError("--model is required to run a self-editing session")
        }
        if FileManager.default.fileExists(atPath: model) {
            return model
        }
        if let cached = ModelCache.resolve(repoId: model)?.path {
            return cached
        }
        throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
    }

    func resolvedCloudMaxTokens() -> Int {
        max(128, maxEditorTokens ?? 4096)
    }

    struct CloudEditorOptions: Sendable {
        let modelName: String
        let allowCloudEditor: Bool
        let maxCloudUsd: Double
        let maxTokens: Int
        let privateStrings: Set<String>
        let practiceIds: [String]
    }

    static func buildCloudEditor(
        options: CloudEditorOptions,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> GeminiCloudEditor {
        let geminiKey = environment["GEMINI_API_KEY"] ?? ""
        let openRouterKey = environment["OPENROUTER_API_KEY"] ?? ""
        let useGemini = !geminiKey.isEmpty
        let apiKey = useGemini ? geminiKey : openRouterKey
        let baseURL = useGemini
            ? GeminiCloudEditorConfig.defaultGeminiBaseURL
            : GeminiCloudEditorConfig.defaultOpenRouterBaseURL
        let cloudConfig = GeminiCloudEditorConfig(
            model: options.modelName,
            apiKey: apiKey,
            baseURL: baseURL,
            allowCloudEditor: options.allowCloudEditor,
            maxSessionUSD: options.maxCloudUsd,
            maxTokensPerTurn: max(128, options.maxTokens)
        )
        let gate = CloudGate(limits: [options.modelName: options.maxCloudUsd], storage: nil)
        return try GeminiCloudEditor(
            config: cloudConfig,
            cloudGate: gate,
            privateStrings: options.privateStrings,
            practiceIds: options.practiceIds
        )
    }

    func buildEditor(
        spec: SelfEditEditorSpec,
        privateStrings: Set<String>,
        practiceIds: [String] = [],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> (any EditSessionEditor)? {
        switch spec {
        case .local:
            return nil
        case .cloudGemini(let modelName):
            return try Self.buildCloudEditor(
                options: CloudEditorOptions(
                    modelName: modelName,
                    allowCloudEditor: allowCloudEditor,
                    maxCloudUsd: maxCloudUsd,
                    maxTokens: resolvedCloudMaxTokens(),
                    privateStrings: privateStrings,
                    practiceIds: practiceIds
                ),
                environment: environment
            )
        }
    }

    func buildLiveRequest(
        sessionId: String,
        prepared: PreparedHarness,
        modelPath: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> (config: SelfRewriteLiveConfig, grader: any PairedAnswerGrader, editor: (any EditSessionEditor)?) {
        let seedList = try parseSeeds()
        let topology = MLXInferenceEngine.loadGemma4Topology(fromModelDirectory: URL(fileURLWithPath: modelPath))
        let sessionConfig = SelfRewriteSessionConfig(
            sessionId: sessionId,
            targetScope: prepared.scope,
            maxAlpha: maxAlpha,
            budget: prepared.budget,
            outputDirectory: output.map { URL(fileURLWithPath: $0) },
            topology: topology
        )
        .withTranscriptURL(prepared.transcriptURL)
        .withMaxEditorTokens(maxEditorTokens ?? (prepared.editorSpec == .local ? 1024 : 4096))
        .withStartingDiagnosisCount(startingDiagnosis)
        .withEditorSampling(EditorSamplingConfig(enableThinking: editorThinking))
        .withBaseAdapterURLs(prepared.baseAdapterURLs)
        .withGateRequest(prepared.gateRequest)
        .withLineageURL(prepared.lineageURL)

        let evalConfig = PairedTestRunConfig(
            seeds: seedList,
            maxTokens: max(16, maxEvalTokens),
            temperature: 0.0,
            stopTokenIds: [],
            budgetCost: 1
        )
        let liveConfig = SelfRewriteLiveConfig(
            session: sessionConfig,
            taskMode: prepared.taskMode,
            evalConfig: evalConfig,
            reportURL: report.map { URL(fileURLWithPath: $0) }
        )
        let selectedGrader: any PairedAnswerGrader = switch grader {
        case .math: MathAnswerGrader()
        case .translation: TranslationPairedGrader()
        }
        let externalEditor = try buildEditor(
            spec: prepared.editorSpec,
            privateStrings: prepared.split.reservedFenceStrings(),
            practiceIds: prepared.split.practice.map(\.id),
            environment: environment
        )
        return (liveConfig, selectedGrader, externalEditor)
    }
}

extension SelfEditCommand {
    func executeLiveSession(
        sessionId: String,
        prepared: PreparedHarness
    ) async throws -> SelfRewriteLiveReport {
        let modelPath = try resolveModelPath()
        let request = try buildLiveRequest(sessionId: sessionId, prepared: prepared, modelPath: modelPath)
        return try await GPULock.withLock(timeout: .seconds(300)) {
            var engineConfig = EngineConfiguration.standard
            engineConfig.gpuCacheLimit = 0
            engineConfig.promptCacheBytes = 0
            let engine = MLXInferenceEngine(engineConfig)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.runSelfRewrite(
                config: request.config,
                split: prepared.split,
                grader: request.grader,
                editor: request.editor
            )
        }
    }

    func executeLiveChain(
        sessionId: String,
        prepared: PreparedHarness
    ) async throws -> SelfRewriteChainReport {
        let modelPath = try resolveModelPath()
        let request = try buildLiveRequest(sessionId: sessionId, prepared: prepared, modelPath: modelPath)
        let reportDir = report.map { URL(fileURLWithPath: $0).deletingLastPathComponent() }
            ?? output.map { URL(fileURLWithPath: $0) }
        let chainConfig = SelfRewriteChainConfig(
            campaignId: sessionId,
            maxSessions: chainSessions,
            maxConsecutiveWithdrawals: maxConsecutiveWithdrawals,
            reportDirectory: reportDir
        )
        let adaptersDir = output.map { URL(fileURLWithPath: $0) }
        return try await GPULock.withLock(timeout: .seconds(300)) {
            var engineConfig = EngineConfiguration.standard
            engineConfig.gpuCacheLimit = 0
            engineConfig.promptCacheBytes = 0
            let engine = MLXInferenceEngine(engineConfig)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
            try await orchestrator.loadModel(path: modelPath)
            let fixedEditor = request.editor
            let chainRequest = SelfRewriteLiveChainRequest(
                chainConfig: chainConfig,
                sessionConfig: request.config.session,
                evalConfig: request.config.evalConfig,
                split: prepared.split,
                grader: request.grader,
                adaptersDirectory: adaptersDir
            )
            return try await engine.runSelfRewriteChain(request: chainRequest) { _, _ in fixedEditor }
        }
    }

    public func validatedBaseAdapterURLs() throws -> [URL] {
        var urls: [URL] = []
        urls.reserveCapacity(baseAdapter.count)
        for path in baseAdapter {
            let url = URL(fileURLWithPath: path)
            let adapter = try EditAdapter.from(directory: url)
            guard adapter.program.approval == .approved else {
                throw SelfRewriteSessionError.unapprovedBaseAdapter(path: url.path, status: adapter.program.approval)
            }
            urls.append(url)
        }
        return urls
    }
}
