import BasaltCore
import Foundation
import MLXLMCommon

public struct SelfRewriteChainConfig: Sendable, Codable, Equatable {
    public let campaignId: String
    public let maxSessions: Int
    public let gatePolicy: SelfRewriteGatePolicy
    public let maxConsecutiveWithdrawals: Int?
    public let reportDirectory: URL?

    public init(
        campaignId: String = "chain-\(UUID().uuidString.prefix(8))",
        maxSessions: Int = 8,
        gatePolicy: SelfRewriteGatePolicy = SelfRewriteGatePolicy(),
        maxConsecutiveWithdrawals: Int? = nil,
        reportDirectory: URL? = nil
    ) {
        self.campaignId = campaignId
        self.maxSessions = max(1, maxSessions)
        self.gatePolicy = gatePolicy
        self.maxConsecutiveWithdrawals = maxConsecutiveWithdrawals.map { max(1, $0) }
        self.reportDirectory = reportDirectory
    }
}

public struct SelfRewriteChainActiveState: Sendable, Codable, Equatable {
    public let adapterVersion: Int
    public let activeOps: [EditOp]
    public let acceptedAdapterPaths: [String]
    public let cumulativeDelta: Double

    public init(
        adapterVersion: Int = 0,
        activeOps: [EditOp] = [],
        acceptedAdapterPaths: [String] = [],
        cumulativeDelta: Double = 0.0
    ) {
        self.adapterVersion = max(0, adapterVersion)
        self.activeOps = activeOps
        self.acceptedAdapterPaths = acceptedAdapterPaths
        self.cumulativeDelta = cumulativeDelta
    }
}

public struct SelfRewriteChainSessionOutput: Sendable, Equatable {
    public let outcome: SelfRewriteSessionOutcome
    public let submittedProgram: EditProgram?
    public let savedAdapterPath: String?
    public let pairedSummary: PairedDeltaSummary?

    public init(
        outcome: SelfRewriteSessionOutcome,
        submittedProgram: EditProgram? = nil,
        savedAdapterPath: String? = nil,
        pairedSummary: PairedDeltaSummary? = nil
    ) {
        self.outcome = outcome
        self.submittedProgram = submittedProgram
        self.savedAdapterPath = savedAdapterPath
        self.pairedSummary = pairedSummary
    }

    public init(
        sessionResult: SelfRewriteSessionResult,
        pairedSummary: PairedDeltaSummary? = nil
    ) {
        self.outcome = SelfRewriteSessionOutcome(phase: sessionResult.phase)
        self.submittedProgram = sessionResult.submittedProgram
        self.savedAdapterPath = sessionResult.savedAdapterURL?.path
        if let pairedSummary {
            self.pairedSummary = pairedSummary
        } else if let test = sessionResult.submittedProgram?.pairedTest {
            self.pairedSummary = PairedDeltaSummary(from: test)
        } else if case .submitted(_, let test) = sessionResult.phase, let test {
            self.pairedSummary = PairedDeltaSummary(from: test)
        } else {
            self.pairedSummary = nil
        }
    }
}

public enum SelfRewriteChainStopReason: String, Sendable, Codable, Equatable {
    case completedMaxSessions = "completed_max_sessions"
    case maxConsecutiveWithdrawalsReached = "max_consecutive_withdrawals_reached"
    case cancelled = "cancelled"
}

public struct SelfRewriteChainReport: Sendable, Codable, Equatable {
    public let campaignId: String
    public let gatePolicy: SelfRewriteGatePolicy
    public let ledger: SelfRewriteChainLedger
    public let activeState: SelfRewriteChainActiveState
    public let stopReason: SelfRewriteChainStopReason
    public let markdownSummary: String

    public init(
        campaignId: String,
        gatePolicy: SelfRewriteGatePolicy,
        ledger: SelfRewriteChainLedger,
        activeState: SelfRewriteChainActiveState,
        stopReason: SelfRewriteChainStopReason
    ) {
        self.campaignId = campaignId
        self.gatePolicy = gatePolicy
        self.ledger = ledger
        self.activeState = activeState
        self.stopReason = stopReason
        self.markdownSummary = ledger.markdownSummary()
    }
}

public struct SelfRewriteChainLiveRequest: Sendable {
    public let chainConfig: SelfRewriteChainConfig
    public let baseSessionConfig: SelfRewriteSessionConfig
    public let split: PairedDatasetSplit
    public let evalSpec: PairedEvaluationSpec
    public let adaptersDirectory: URL?

    public init(
        chainConfig: SelfRewriteChainConfig,
        baseSessionConfig: SelfRewriteSessionConfig,
        split: PairedDatasetSplit,
        evalSpec: PairedEvaluationSpec,
        adaptersDirectory: URL? = nil
    ) {
        self.chainConfig = chainConfig
        self.baseSessionConfig = baseSessionConfig
        self.split = split
        self.evalSpec = evalSpec
        self.adaptersDirectory = adaptersDirectory
    }
}

public struct SelfRewriteChainRunner: Sendable {
    public typealias SessionExecutor = @Sendable (Int, SelfRewriteChainActiveState) async throws -> SelfRewriteChainSessionOutput

    public let config: SelfRewriteChainConfig
    private let executeSession: SessionExecutor

    public init(
        config: SelfRewriteChainConfig,
        executeSession: @escaping SessionExecutor
    ) {
        self.config = config
        self.executeSession = executeSession
    }

    public func run() async throws -> SelfRewriteChainReport {
        var ledger = SelfRewriteChainLedger()
        var activeState = SelfRewriteChainActiveState()
        var stopReason: SelfRewriteChainStopReason = .completedMaxSessions

        for sessionIndex in 1 ... config.maxSessions {
            if Task.isCancelled {
                stopReason = .cancelled
                break
            }
            let output: SelfRewriteChainSessionOutput
            do {
                output = try await executeSession(sessionIndex, activeState)
            } catch is CancellationError {
                stopReason = .cancelled
                break
            }
            _ = Self.applySessionOutput(
                sessionIndex: sessionIndex,
                output: output,
                gatePolicy: config.gatePolicy,
                ledger: &ledger,
                activeState: &activeState
            )
            if let limit = config.maxConsecutiveWithdrawals,
               ledger.consecutiveWithdrawals >= limit {
                stopReason = .maxConsecutiveWithdrawalsReached
                break
            }
        }

        return try Self.finalizeReport(
            config: config,
            ledger: ledger,
            activeState: activeState,
            stopReason: stopReason
        )
    }

    static func finalizeReport(
        config: SelfRewriteChainConfig,
        ledger: SelfRewriteChainLedger,
        activeState: SelfRewriteChainActiveState,
        stopReason: SelfRewriteChainStopReason
    ) throws -> SelfRewriteChainReport {
        let report = SelfRewriteChainReport(
            campaignId: config.campaignId,
            gatePolicy: config.gatePolicy,
            ledger: ledger,
            activeState: activeState,
            stopReason: stopReason
        )
        if let dir = config.reportDirectory {
            _ = try persistReport(report, to: dir)
        }
        return report
    }

    static func applySessionOutput(
        sessionIndex: Int,
        output: SelfRewriteChainSessionOutput,
        gatePolicy: SelfRewriteGatePolicy,
        ledger: inout SelfRewriteChainLedger,
        activeState: inout SelfRewriteChainActiveState
    ) -> Bool {
        let opCount = output.submittedProgram?.ops.count ?? 0
        let accepted = ledger.record(
            sessionIndex: sessionIndex,
            outcome: output.outcome,
            pairedSummary: output.pairedSummary,
            gatePolicy: gatePolicy,
            opCount: opCount
        )
        guard accepted else { return false }
        var nextOps = activeState.activeOps
        if let program = output.submittedProgram {
            nextOps.append(contentsOf: program.ops)
        }
        var nextPaths = activeState.acceptedAdapterPaths
        if let path = output.savedAdapterPath {
            nextPaths.append(path)
        }
        activeState = SelfRewriteChainActiveState(
            adapterVersion: ledger.activeAdapterVersion,
            activeOps: nextOps,
            acceptedAdapterPaths: nextPaths,
            cumulativeDelta: ledger.cumulativeDelta
        )
        return true
    }
}

extension SelfRewriteChainRunner {
    public static func runOnModel(
        request: SelfRewriteChainLiveRequest,
        editorFactory: @Sendable (Int, SelfRewriteChainActiveState) -> (any EditSessionEditor)?,
        original: any LanguageModel
    ) async throws -> SelfRewriteChainReport {
        let pristineFP = ParameterFingerprint.capture(of: original)
        var ledger = SelfRewriteChainLedger()
        var activeState = SelfRewriteChainActiveState()
        var loadedAdapters: [EditAdapter] = []

        let stopResult: Result<SelfRewriteChainStopReason, any Error>
        do {
            stopResult = .success(try await runLiveSessions(
                request: request,
                editorFactory: editorFactory,
                original: original,
                ledger: &ledger,
                activeState: &activeState,
                loadedAdapters: &loadedAdapters
            ))
        } catch {
            stopResult = .failure(error)
        }
        unloadAdapters(&loadedAdapters, from: original)
        let stopReason = try stopResult.get()
        let afterFP = ParameterFingerprint.capture(of: original)
        guard afterFP.aggregateHash == pristineFP.aggregateHash else {
            throw WeightCopyError.originalFingerprintMismatch(pristineFP.verify(against: original))
        }
        return try finalizeReport(
            config: request.chainConfig,
            ledger: ledger,
            activeState: activeState,
            stopReason: stopReason
        )
    }

    private static func runLiveSessions(
        request: SelfRewriteChainLiveRequest,
        editorFactory: @Sendable (Int, SelfRewriteChainActiveState) -> (any EditSessionEditor)?,
        original: any LanguageModel,
        ledger: inout SelfRewriteChainLedger,
        activeState: inout SelfRewriteChainActiveState,
        loadedAdapters: inout [EditAdapter]
    ) async throws -> SelfRewriteChainStopReason {
        for sessionIndex in 1 ... request.chainConfig.maxSessions {
            if Task.isCancelled { return .cancelled }
            let sessionConfig = makeSessionConfig(request: request, sessionIndex: sessionIndex)
            let result: SelfRewriteSessionResult
            do {
                result = try await SelfRewriteSessionDriver.run(
                    config: sessionConfig,
                    split: request.split,
                    evalSpec: request.evalSpec,
                    editor: editorFactory(sessionIndex, activeState),
                    original: original
                )
            } catch is CancellationError {
                return .cancelled
            }
            let accepted = applySessionOutput(
                sessionIndex: sessionIndex,
                output: SelfRewriteChainSessionOutput(sessionResult: result),
                gatePolicy: request.chainConfig.gatePolicy,
                ledger: &ledger,
                activeState: &activeState
            )
            try reconcileSessionAdapter(
                accepted: accepted,
                adapterURL: result.savedAdapterURL,
                original: original,
                loadedAdapters: &loadedAdapters
            )
            if let limit = request.chainConfig.maxConsecutiveWithdrawals,
               ledger.consecutiveWithdrawals >= limit {
                return .maxConsecutiveWithdrawalsReached
            }
        }
        return .completedMaxSessions
    }

    private static func unloadAdapters(_ loadedAdapters: inout [EditAdapter], from original: any LanguageModel) {
        for adapter in loadedAdapters.reversed() {
            adapter.unload(from: original)
        }
        loadedAdapters.removeAll()
    }

    private static func makeSessionConfig(
        request: SelfRewriteChainLiveRequest,
        sessionIndex: Int
    ) -> SelfRewriteSessionConfig {
        let base = request.baseSessionConfig
        let adapterRoot = request.adaptersDirectory ?? base.outputDirectory
        let sessionDir = adapterRoot?.appending(component: "session-\(sessionIndex)")
        var config = SelfRewriteSessionConfig(
            sessionId: "\(request.chainConfig.campaignId)-s\(sessionIndex)",
            targetScope: base.targetScope,
            maxAlpha: base.maxAlpha,
            budget: base.budget,
            outputDirectory: sessionDir,
            topology: base.topology
        )
        .withMaxEditorTokens(base.maxEditorTokens)
        .withStartingDiagnosisCount(base.startingDiagnosisCount)
        .withArtifactDirectory(base.artifactDirectory)
        .withEditorSampling(base.editorSampling)
        .withMaxContextTokens(base.maxContextTokens)
        .withGateRequest(base.gateRequest)
        .withLineageURL(base.lineageURL)
        .withSubspaceProtection(base.subspaceProtection)
        .withLocalityGate(base.localityGate)
        if let baseTranscript = base.transcriptURL {
            let ext = baseTranscript.pathExtension.isEmpty ? "jsonl" : baseTranscript.pathExtension
            let stem = baseTranscript.deletingPathExtension().lastPathComponent
            let sessionTranscript = baseTranscript
                .deletingLastPathComponent()
                .appending(component: "\(stem)-s\(sessionIndex).\(ext)")
            config = config.withTranscriptURL(sessionTranscript)
        }
        return config
    }

    private static func reconcileSessionAdapter(
        accepted: Bool,
        adapterURL: URL?,
        original: any LanguageModel,
        loadedAdapters: inout [EditAdapter]
    ) throws {
        guard let adapterURL else { return }
        if accepted {
            let adapter = try EditAdapter.from(directory: adapterURL)
            try adapter.load(into: original)
            loadedAdapters.append(adapter)
        } else if EditAdapter.isEditAdapterDirectory(adapterURL) {
            _ = try EditAdapter.setApproval(.rejected, at: adapterURL)
        }
    }
}

extension SelfRewriteChainRunner {
    public static func persistReport(
        _ report: SelfRewriteChainReport,
        to directory: URL
    ) throws -> (jsonURL: URL, markdownURL: URL) {
        try withTaskCancellationShield {
            let files = FileManager.default
            try files.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
            let prefix = sanitizedCampaignFilename(report.campaignId)
            let jsonURL = directory.appending(component: "\(prefix)-report.json")
            let markdownURL = directory.appending(component: "\(prefix)-report.md")

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let jsonData = try encoder.encode(report)
            try jsonData.write(to: jsonURL, options: .atomic)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: jsonURL.path)

            let markdownData = Data((report.markdownSummary + "\n").utf8)
            try markdownData.write(to: markdownURL, options: .atomic)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: markdownURL.path)
            return (jsonURL, markdownURL)
        }
    }

    static func sanitizedCampaignFilename(_ campaignId: String) -> String {
        let filtered = campaignId.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" ? $0 : "_" }
        let trimmed = String(filtered).trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        return trimmed.isEmpty ? "campaign" : trimmed
    }
}
