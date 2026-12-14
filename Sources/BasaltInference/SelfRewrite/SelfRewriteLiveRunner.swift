import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct SelfRewriteLiveConfig: Sendable {
    public let session: SelfRewriteSessionConfig
    public let taskMode: SelfRewriteTaskMode
    public let evalConfig: PairedTestRunConfig
    public let reportURL: URL?

    public init(
        session: SelfRewriteSessionConfig,
        taskMode: SelfRewriteTaskMode = .improve,
        evalConfig: PairedTestRunConfig = PairedTestRunConfig(),
        reportURL: URL? = nil
    ) {
        self.session = session
        self.taskMode = taskMode
        self.evalConfig = evalConfig
        self.reportURL = reportURL
    }
}

public struct SelfRewriteIntegritySummary: Sendable, Codable, Equatable {
    public let originalFingerprintHash: String
    public let originalFingerprintVerified: Bool
    public let wallSeconds: Double

    public init(
        originalFingerprintHash: String,
        originalFingerprintVerified: Bool,
        wallSeconds: Double
    ) {
        self.originalFingerprintHash = originalFingerprintHash
        self.originalFingerprintVerified = originalFingerprintVerified
        self.wallSeconds = wallSeconds
    }
}

public struct SelfRewriteArtifactsSummary: Sendable, Codable, Equatable {
    public let savedAdapterPath: String?
    public let transcriptPath: String?
    public let submittedOpsCount: Int
    public let pairedTest: PairedTestSummary?

    public init(
        savedAdapterPath: String?,
        transcriptPath: String?,
        submittedOpsCount: Int,
        pairedTest: PairedTestSummary?
    ) {
        self.savedAdapterPath = savedAdapterPath
        self.transcriptPath = transcriptPath
        self.submittedOpsCount = submittedOpsCount
        self.pairedTest = pairedTest
    }
}

public struct SelfRewriteLiveReport: Sendable, Codable, Equatable {
    public let sessionId: String
    public let taskMode: SelfRewriteTaskMode
    public let phase: EditSessionPhase
    public let turnCount: Int
    public var budget: SelfRewriteBudget?
    public let integrity: SelfRewriteIntegritySummary
    public let artifacts: SelfRewriteArtifactsSummary

    public init(
        sessionId: String,
        taskMode: SelfRewriteTaskMode,
        phase: EditSessionPhase,
        turnCount: Int,
        integrity: SelfRewriteIntegritySummary,
        artifacts: SelfRewriteArtifactsSummary
    ) {
        self.sessionId = sessionId
        self.taskMode = taskMode
        self.phase = phase
        self.turnCount = turnCount
        self.budget = nil
        self.integrity = integrity
        self.artifacts = artifacts
    }

    public func withBudget(_ budget: SelfRewriteBudget?) -> SelfRewriteLiveReport {
        var copy = self
        copy.budget = budget
        return copy
    }
}

public struct SelfRewriteLiveChainRequest: Sendable {
    public let chainConfig: SelfRewriteChainConfig
    public let sessionConfig: SelfRewriteSessionConfig
    public let evalConfig: PairedTestRunConfig
    public let split: PairedDatasetSplit
    public let grader: any PairedAnswerGrader
    public let adaptersDirectory: URL?

    public init(
        chainConfig: SelfRewriteChainConfig,
        sessionConfig: SelfRewriteSessionConfig,
        evalConfig: PairedTestRunConfig,
        split: PairedDatasetSplit,
        grader: any PairedAnswerGrader,
        adaptersDirectory: URL? = nil
    ) {
        self.chainConfig = chainConfig
        self.sessionConfig = sessionConfig
        self.evalConfig = evalConfig
        self.split = split
        self.grader = grader
        self.adaptersDirectory = adaptersDirectory
    }
}

extension SelfRewriteSessionDriver {
    static func generateLocalTurn(
        state: SessionRunState,
        turnIndex: Int
    ) throws -> EditEditorTurn {
        let snapshot = SelfRewriteContextSnapshot(
            from: state.core,
            practiceIds: state.split.practice.map(\.id)
        )
        let prompt = SelfRewritePromptFormatter.formatCompactedPrompt(
            snapshot: snapshot,
            maxContextTokens: state.config.maxContextTokens
        ).prompt
        let promptIds = (state.evalSpec.editorEncode ?? state.evalSpec.encode)(prompt)
        let seed = UInt64(676 &+ turnIndex)
        let completion = try PairedTestRunner.generateWithMetrics(
            promptIds: promptIds,
            model: state.original,
            seed: seed,
            spec: state.evalSpec,
            maxTokensOverride: state.config.maxEditorTokens,
            editorSampling: state.config.editorSampling
        )
        do {
            return try EditEditorTurn.parseLocalEditorTurn(from: completion.text)
        } catch let firstError {
            guard state.config.editorSampling.enableThinking,
                  completion.wasCut || state.evalSpec.editorEncode != nil else {
                throw firstError
            }
            var nonThinkingSampling = state.config.editorSampling
            nonThinkingSampling.enableThinking = false
            let fallbackPromptIds = state.evalSpec.encode(prompt)
            let retry = try PairedTestRunner.generateWithMetrics(
                promptIds: fallbackPromptIds,
                model: state.original,
                seed: seed &+ 10_000,
                spec: state.evalSpec,
                maxTokensOverride: state.config.maxEditorTokens,
                editorSampling: nonThinkingSampling
            )
            return try EditEditorTurn.parseLocalEditorTurn(from: retry.text)
        }
    }

    public static func runLive(
        config: SelfRewriteLiveConfig,
        split: PairedDatasetSplit,
        evalSpec: PairedEvaluationSpec,
        editor: (any EditSessionEditor)? = nil,
        original: any LanguageModel,
        onProgress: (@Sendable (SelfEditProgressUpdate) async -> Void)? = nil
    ) async throws -> SelfRewriteLiveReport {
        let start = ContinuousClock.now
        let pristineFP = ParameterFingerprint.capture(of: original)
        var damageAdapter: EditAdapter?
        if case .repair(let spec) = config.taskMode {
            damageAdapter = try applyRepairDamage(spec, to: original)
        }
        let sessionResult: Result<SelfRewriteSessionResult, any Error>
        do {
            sessionResult = .success(try await run(
                config: config.session,
                split: split,
                evalSpec: evalSpec,
                editor: editor,
                original: original,
                onProgress: onProgress
            ))
        } catch {
            sessionResult = .failure(error)
        }
        if let damageAdapter {
            damageAdapter.unload(from: original)
        }
        let afterFP = ParameterFingerprint.capture(of: original)
        let verified = afterFP.aggregateHash == pristineFP.aggregateHash
        let result = try sessionResult.get()
        let wall = ContinuousClock.now - start
        let report = SelfRewriteLiveReport(
            sessionId: result.sessionId,
            taskMode: config.taskMode,
            phase: result.phase,
            turnCount: result.turnCount,
            integrity: SelfRewriteIntegritySummary(
                originalFingerprintHash: pristineFP.aggregateHash,
                originalFingerprintVerified: verified,
                wallSeconds: wall.inSeconds
            ),
            artifacts: SelfRewriteArtifactsSummary(
                savedAdapterPath: result.savedAdapterURL?.path,
                transcriptPath: config.session.transcriptURL?.path,
                submittedOpsCount: result.submittedProgram?.ops.count ?? 0,
                pairedTest: result.submittedProgram?.pairedTest
            )
        ).withBudget(result.budget)
        if let reportURL = config.reportURL {
            try persistReport(report, to: reportURL)
        }
        return report
    }

    static func persistReport(_ report: SelfRewriteLiveReport, to url: URL) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            try files.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            try data.write(to: url, options: .atomic)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }
}

extension MLXInferenceEngine {
    public static func loadGemma4Topology(fromModelDirectory directory: URL) -> Gemma4EditTopology? {
        let configURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: configURL),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return Gemma4EditTopology(config: root)
    }

    static func encodeChatPrompt(
        _ text: String,
        tokenizer: any Tokenizer,
        enableThinking: Bool = false
    ) -> [Int] {
        let messages: [[String: any Sendable]] = [["role": "user", "content": text]]
        if let ids = try? tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: ["enable_thinking": enableThinking]
        ), !ids.isEmpty {
            return ids
        }
        if let ids = try? tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil), !ids.isEmpty {
            return ids
        }
        return tokenizer.encode(text: text)
    }

    static func makeEvalSpec(
        context: ModelContext,
        evalConfig baseEvalConfig: PairedTestRunConfig,
        sessionConfig: SelfRewriteSessionConfig,
        grader: any PairedAnswerGrader
    ) -> PairedEvaluationSpec {
        let stops = stopTokenIds(context)
        let evalConfig = PairedTestRunConfig(
            seeds: baseEvalConfig.seeds,
            maxTokens: baseEvalConfig.maxTokens,
            temperature: baseEvalConfig.temperature,
            stopTokenIds: stops.union(baseEvalConfig.stopTokenIds),
            budgetCost: baseEvalConfig.budgetCost
        ).withArtifactDirectory(
            baseEvalConfig.artifactDirectory ?? sessionConfig.artifactDirectory ?? sessionConfig.outputDirectory
        )
        let tokenizer = context.tokenizer
        let thinking = sessionConfig.editorSampling.enableThinking
        return PairedEvaluationSpec(
            encode: { text in Self.encodeChatPrompt(text, tokenizer: tokenizer, enableThinking: false) },
            decode: { ids in tokenizer.decode(tokenIds: ids, skipSpecialTokens: true) },
            grader: grader,
            config: evalConfig
        ).withEditorEncode { text in
            Self.encodeChatPrompt(text, tokenizer: tokenizer, enableThinking: thinking)
        }.withEditorDecode { ids in
            tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
        }.withEditorSampling(sessionConfig.editorSampling)
            .withTokenizer(tokenizer)
    }

    public func runSelfRewrite(
        config: SelfRewriteLiveConfig,
        split: PairedDatasetSplit,
        grader: any PairedAnswerGrader,
        editor: (any EditSessionEditor)? = nil,
        onProgress: (@Sendable (SelfEditProgressUpdate) async -> Void)? = nil
    ) async throws(BasaltError) -> SelfRewriteLiveReport {
        guard let container else { throw .modelNotLoaded }
        let report: SelfRewriteLiveReport
        do {
            report = try await container.perform { context in
                let evalSpec = Self.makeEvalSpec(
                    context: context,
                    evalConfig: config.evalConfig,
                    sessionConfig: config.session,
                    grader: grader
                )
                return try await SelfRewriteSessionDriver.runLive(
                    config: config,
                    split: split,
                    evalSpec: evalSpec,
                    editor: editor,
                    original: context.model,
                    onProgress: onProgress
                )
            }
        } catch {
            throw Self.labFailure(error, "self-rewrite")
        }
        guard self.container === container else {
            throw .inferenceError("the model changed during self-rewrite")
        }
        return report
    }

    public func runSelfRewriteChain(
        request: SelfRewriteLiveChainRequest,
        editorFactory: @escaping @Sendable (Int, SelfRewriteChainActiveState) -> (any EditSessionEditor)? = { _, _ in nil }
    ) async throws(BasaltError) -> SelfRewriteChainReport {
        guard let container else { throw .modelNotLoaded }
        let report: SelfRewriteChainReport
        do {
            report = try await container.perform { context in
                let evalSpec = Self.makeEvalSpec(
                    context: context,
                    evalConfig: request.evalConfig,
                    sessionConfig: request.sessionConfig,
                    grader: request.grader
                )
                var preloaded = try SelfRewriteSessionDriver.loadAndApplyBaseAdapters(
                    at: request.sessionConfig.baseAdapterURLs,
                    to: context.model
                )
                defer { SelfRewriteSessionDriver.unloadBaseAdapters(&preloaded, from: context.model) }
                let liveRequest = SelfRewriteChainLiveRequest(
                    chainConfig: request.chainConfig,
                    baseSessionConfig: request.sessionConfig,
                    split: request.split,
                    evalSpec: evalSpec,
                    adaptersDirectory: request.adaptersDirectory
                )
                return try await SelfRewriteChainRunner.runOnModel(
                    request: liveRequest,
                    editorFactory: editorFactory,
                    original: context.model
                )
            }
        } catch {
            throw Self.labFailure(error, "self-rewrite chain")
        }
        guard self.container === container else {
            throw .inferenceError("the model changed during self-rewrite chain")
        }
        return report
    }
}

extension MLXInferenceEngine {
    private func makeLiveSessionConfig(for request: SelfEditRunRequest) -> SelfRewriteSessionConfig {
        let resolvedDir: URL? = if modelDescription.isEmpty {
            nil
        } else if FileManager.default.fileExists(atPath: modelDescription) {
            URL(fileURLWithPath: modelDescription)
        } else {
            ModelCache.resolve(repoId: modelDescription)
        }
        let topology = resolvedDir.flatMap { Self.loadGemma4Topology(fromModelDirectory: $0) }
        return SelfRewriteSessionConfig(
            sessionId: request.sessionId,
            targetScope: request.scope,
            maxAlpha: request.maxAlpha,
            budget: request.budget,
            outputDirectory: request.outputDirectory,
            topology: topology
        )
        .withTranscriptURL(request.transcriptURL)
        .withMaxEditorTokens(request.maxEditorTokens)
        .withStartingDiagnosisCount(request.startingDiagnosisCount)
        .withEditorSampling(EditorSamplingConfig(enableThinking: request.editorThinking))
        .withBaseAdapterURLs(request.baseAdapterPaths.map { URL(fileURLWithPath: $0) })
        .withGateRequest(request.gateRequest)
        .withLineageURL(request.lineageURL)
    }

    public func runSelfEdit(
        _ request: SelfEditRunRequest,
        editor: (any EditSessionEditor)?,
        onProgress: @escaping @Sendable (SelfEditProgressUpdate) async -> Void
    ) async throws(BasaltError) -> SelfEditRunOutcome {
        if request.editorName.hasPrefix("cloud:"), editor == nil {
            throw .invalidRequestStructure(details: "cloud selfedit editor '\(request.editorName)' is not configured on this server")
        }
        let evalConfig = PairedTestRunConfig(
            seeds: request.seeds,
            maxTokens: max(16, request.maxEvalTokens),
            temperature: 0.0
        )
        let liveConfig = SelfRewriteLiveConfig(
            session: makeLiveSessionConfig(for: request),
            taskMode: request.taskMode,
            evalConfig: evalConfig
        )
        let selectedGrader: any PairedAnswerGrader = switch request.grader {
        case .math: MathAnswerGrader()
        case .translation: TranslationPairedGrader()
        }
        let report = try await runSelfRewrite(
            config: liveConfig,
            split: request.split,
            grader: selectedGrader,
            editor: editor,
            onProgress: onProgress
        )
        var outcome = SelfEditRunOutcome(
            sessionId: report.sessionId,
            phase: report.phase,
            turnCount: report.turnCount,
            budget: report.budget ?? request.budget,
            originalFingerprintVerified: report.integrity.originalFingerprintVerified
        )
        outcome.savedAdapterPath = report.artifacts.savedAdapterPath
        outcome.submittedOpsCount = report.artifacts.submittedOpsCount
        return outcome
    }
}

extension SelfRewriteSessionDriver {
    struct PracticeSampleObservation: Encodable {
        let problemId: String
        let basePassed: Bool
        let baseExtracted: String?
        let baseDetail: String?
        let editedPassed: Bool
        let editedExtracted: String?
        let editedDetail: String?
    }

    struct PracticeObservationPayload: Encodable {
        let problemCount: Int
        let baseAccuracy: Double
        let editedAccuracy: Double
        let delta: Double
        let standardError: Double
        let wrongToRight: Int
        let rightToWrong: Int
        let samples: [PracticeSampleObservation]

        enum CodingKeys: String, CodingKey {
            case problemCount = "problem_count"
            case baseAccuracy = "base_accuracy"
            case editedAccuracy = "edited_accuracy"
            case delta
            case standardError = "standard_error"
            case wrongToRight = "wrong_to_right"
            case rightToWrong = "right_to_wrong"
            case samples
        }
    }

    private static func truncatedField(_ value: String?, limit: Int = 160) -> String? {
        guard let value else { return nil }
        return value.count > limit ? String(value.prefix(limit)) + "..." : value
    }

    static func encodePracticeObservation(_ outcome: PairedPracticeOutcome) throws -> String {
        let s = outcome.summary
        let details = outcome.samples.map {
            PracticeSampleObservation(
                problemId: $0.problemId,
                basePassed: $0.baseGrade.passed,
                baseExtracted: truncatedField($0.baseGrade.extractedAnswer),
                baseDetail: truncatedField($0.baseGrade.detail),
                editedPassed: $0.editedGrade.passed,
                editedExtracted: truncatedField($0.editedGrade.extractedAnswer),
                editedDetail: truncatedField($0.editedGrade.detail)
            )
        }
        return try encodeJSON(PracticeObservationPayload(
            problemCount: s.problemCount,
            baseAccuracy: s.baseAccuracy,
            editedAccuracy: s.editedAccuracy,
            delta: s.delta,
            standardError: s.standardError,
            wrongToRight: s.wrongToRight,
            rightToWrong: s.rightToWrong,
            samples: details
        ))
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }

    static func persistTranscript(_ entries: [EditSessionTranscriptEntry], to url: URL) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            let dir = url.deletingLastPathComponent()
            try files.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var lines: [String] = []
            lines.reserveCapacity(entries.count)
            for entry in entries {
                let data = try encoder.encode(entry)
                lines.append(String(decoding: data, as: UTF8.self))
            }
            let payload = lines.isEmpty ? "" : lines.joined(separator: "\n") + "\n"
            try Data(payload.utf8).write(to: url, options: .atomic)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }
}
