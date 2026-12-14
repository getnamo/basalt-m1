import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SelfRewriteSessionConfig: Sendable {
    public let sessionId: String
    public let targetScope: EditTargetScope
    public let maxAlpha: Float?
    public let budget: SelfRewriteBudget
    public let outputDirectory: URL?
    public let topology: Gemma4EditTopology?
    public var transcriptURL: URL?
    public var maxEditorTokens: Int = 1024
    public var startingDiagnosisCount: Int = 0
    public var artifactDirectory: URL? = nil
    public var editorSampling: EditorSamplingConfig = EditorSamplingConfig()
    public var maxContextTokens: Int = SelfRewritePromptFormatter.defaultLocalMaxContextTokens
    public var baseAdapterURLs: [URL] = []
    public var gateRequest: GateRequest? = nil
    public var lineageURL: URL? = nil
    public var subspaceProtection: SelfRewriteSubspaceProtection? = nil
    public var localityGate: (any SelfRewriteLocalityGate)? = nil

    public init(
        sessionId: String = "selfedit-\(UUID().uuidString.prefix(8))",
        targetScope: EditTargetScope = .textBackboneOnly,
        maxAlpha: Float? = nil,
        budget: SelfRewriteBudget,
        outputDirectory: URL? = nil,
        topology: Gemma4EditTopology? = nil
    ) {
        self.sessionId = sessionId
        self.targetScope = targetScope
        self.maxAlpha = maxAlpha
        self.budget = budget
        self.outputDirectory = outputDirectory
        self.topology = topology
        self.transcriptURL = nil
        self.maxEditorTokens = 1024
        self.maxContextTokens = SelfRewritePromptFormatter.defaultLocalMaxContextTokens
    }

    public func withTranscriptURL(_ url: URL) -> SelfRewriteSessionConfig {
        var copy = self
        copy.transcriptURL = url
        return copy
    }

    public func withMaxEditorTokens(_ tokens: Int) -> SelfRewriteSessionConfig {
        var copy = self
        copy.maxEditorTokens = max(16, tokens)
        return copy
    }

    public func withStartingDiagnosisCount(_ count: Int) -> SelfRewriteSessionConfig {
        var copy = self
        copy.startingDiagnosisCount = max(0, count)
        return copy
    }

    public func withArtifactDirectory(_ directory: URL?) -> SelfRewriteSessionConfig {
        var copy = self
        copy.artifactDirectory = directory
        return copy
    }

    public func withEditorSampling(_ sampling: EditorSamplingConfig) -> SelfRewriteSessionConfig {
        var copy = self
        copy.editorSampling = sampling
        return copy
    }

    public func withMaxContextTokens(_ tokens: Int) -> SelfRewriteSessionConfig {
        var copy = self
        copy.maxContextTokens = max(256, tokens)
        return copy
    }

    public func withBaseAdapterURLs(_ urls: [URL]) -> SelfRewriteSessionConfig {
        var copy = self
        copy.baseAdapterURLs = urls
        return copy
    }

    public func withGateRequest(_ gate: GateRequest?) -> SelfRewriteSessionConfig {
        var copy = self
        copy.gateRequest = gate
        return copy
    }

    public func withLineageURL(_ url: URL?) -> SelfRewriteSessionConfig {
        var copy = self
        copy.lineageURL = url
        return copy
    }

    public func withSubspaceProtection(_ protection: SelfRewriteSubspaceProtection?) -> SelfRewriteSessionConfig {
        var copy = self
        copy.subspaceProtection = protection
        return copy
    }

    public func withLocalityGate(_ gate: (any SelfRewriteLocalityGate)?) -> SelfRewriteSessionConfig {
        var copy = self
        copy.localityGate = gate
        return copy
    }
}

public struct SelfRewriteSessionResult: Sendable, Equatable {
    public let sessionId: String
    public let phase: EditSessionPhase
    public let savedAdapterURL: URL?
    public let submittedProgram: EditProgram?
    public let budget: SelfRewriteBudget
    public let turnCount: Int
    public var gatePassed: Bool? = nil

    public init(
        sessionId: String,
        phase: EditSessionPhase,
        savedAdapterURL: URL?,
        submittedProgram: EditProgram?,
        budget: SelfRewriteBudget,
        turnCount: Int
    ) {
        self.sessionId = sessionId
        self.phase = phase
        self.savedAdapterURL = savedAdapterURL
        self.submittedProgram = submittedProgram
        self.budget = budget
        self.turnCount = turnCount
    }

    public func withGatePassed(_ passed: Bool?) -> SelfRewriteSessionResult {
        var copy = self
        copy.gatePassed = passed
        return copy
    }
}

public enum SelfRewriteSessionDriver {
    public static func run(
        config: SelfRewriteSessionConfig,
        split: PairedDatasetSplit,
        evalSpec: PairedEvaluationSpec,
        editor: (any EditSessionEditor)? = nil,
        original: any LanguageModel,
        onProgress: (@Sendable (SelfEditProgressUpdate) async -> Void)? = nil
    ) async throws -> SelfRewriteSessionResult {
        let pristineFP = ParameterFingerprint.capture(of: original)
        var baseAdapters = try loadAndApplyBaseAdapters(at: config.baseAdapterURLs, to: original)
        do {
            var copy = try WeightCopy.makeSync(from: original)
            copy.subspaceProtection = config.subspaceProtection
            let core = SelfRewriteSessionCore(
                sessionId: config.sessionId,
                baseModelFingerprint: copy.originalFingerprint.aggregateHash,
                budget: config.budget
            )
            var state = SessionRunState(
                config: config,
                split: split,
                evalSpec: evalSpec,
                core: core,
                registry: SessionTensorRegistry(),
                original: original
            )
            let loopResult: Result<LoopSummary, any Error>
            do {
                try SelfRewriteCensusOps.runStartingDiagnosis(state: &state, copy: copy)
                loopResult = .success(try await runLoop(state: &state, copy: &copy, editor: editor, onProgress: onProgress))
            } catch {
                loopResult = .failure(error)
            }
            return try finalizeSessionRun(
                state: state,
                loopResult: loopResult,
                copy: copy,
                baseAdapters: &baseAdapters,
                pristineFP: pristineFP
            )
        } catch {
            unloadBaseAdapters(&baseAdapters, from: original)
            throw error
        }
    }

    public static func applyRepairDamage(
        _ spec: SelfRewriteRepairSpec,
        to model: any LanguageModel
    ) throws -> EditAdapter {
        let dense = try resolveMatrix(spec.tensor, in: model)
        eval(dense)
        let rowCount = dense.dim(0)
        guard spec.rows.allSatisfy({ $0 >= 0 && $0 < rowCount }) else {
            throw WeightCopyError.invalidOperation("repair row index out of bounds for '\(spec.tensor)' with \(rowCount) rows")
        }
        let idxArray = MLXArray(spec.rows.map(Int32.init))
        let scaledRows = dense.take(idxArray, axis: 0) * MLXArray(spec.scale)
        eval(scaledRows)
        let key = "damage_rows"
        let adapter = try EditAdapter(program: spec.damageProgram(valuesKey: key), tensors: [key: scaledRows])
        try adapter.load(into: model)
        return adapter
    }
}

extension SelfRewriteSessionDriver {
    private static func finalizeSessionRun(
        state: SessionRunState,
        loopResult: Result<LoopSummary, any Error>,
        copy: consuming WeightCopy,
        baseAdapters: inout [EditAdapter],
        pristineFP: ParameterFingerprint
    ) throws -> SelfRewriteSessionResult {
        try copy.release(verifying: state.original)
        unloadBaseAdapters(&baseAdapters, from: state.original)
        if state.config.baseAdapterURLs.isEmpty {
            try pristineFP.requireUnchanged(against: state.original)
        } else if ParameterFingerprint.capture(of: state.original).aggregateHash != pristineFP.aggregateHash {
            throw WeightCopyError.originalFingerprintMismatch(pristineFP.verify(against: state.original))
        }
        if let transcriptURL = state.config.transcriptURL {
            try persistTranscript(state.core.transcript, to: transcriptURL)
        }
        let summary = try loopResult.get()
        try appendLineageIfConfigured(
            config: state.config,
            baseModelFingerprint: state.core.baseModelFingerprint,
            phase: state.core.phase,
            submittedProgram: summary.submittedProgram,
            savedAdapterURL: summary.savedURL,
            gateReport: state.lastGateReport
        )
        return SelfRewriteSessionResult(
            sessionId: state.config.sessionId,
            phase: state.core.phase,
            savedAdapterURL: summary.savedURL,
            submittedProgram: summary.submittedProgram,
            budget: state.core.budget,
            turnCount: summary.turnCount
        ).withGatePassed(state.lastGateReport?.passed)
    }

    struct LoopSummary {
        var submittedProgram: EditProgram?
        var savedURL: URL?
        var turnCount: Int = 0
    }

    private static let maxConsecutiveErrors = 3

    private static func nextTurn(
        state: SessionRunState,
        turnCount: Int,
        editor: (any EditSessionEditor)?
    ) async throws -> EditEditorTurn {
        if let editor {
            let snapshot = SelfRewriteContextSnapshot(from: state.core, practiceIds: state.split.practice.map(\.id))
            return try await editor.nextTurn(snapshot: snapshot)
        }
        return try generateLocalTurn(state: state, turnIndex: turnCount)
    }

    static func isRecoverableActionError(_ error: any Error) -> Bool {
        if let weightError = error as? WeightCopyError {
            switch weightError {
            case .invalidOperation, .sharedHandleMutationBlocked: return true
            case .originalFingerprintMismatch, .copyReleased, .unsupportedModel, .budgetExceeded: return false
            }
        }
        if error is EditValidationError || error is TensorRegistryError { return true }
        if let sessionError = error as? SelfRewriteSessionError, sessionError == .noCandidateEdit { return true }
        if case .invalidRequestStructure = error as? BasaltError { return true }
        return false
    }

    private static func errorObservation(_ message: String) -> String {
        (try? encodeJSON(["error": message])) ?? "{\"error\":\"action rejected\"}"
    }

    private static func isIdempotentAction(_ action: EditSessionAction) -> Bool {
        switch action {
        case .describeModel, .inspectTensor, .measureRoundTrip, .summarizeMoERouter, .scanOutliers, .readHidden,
             .pairedPractice, .compareCandidates, .ablateCandidate:
            return true
        case .registerSVD, .registerConstant, .registerContrast, .registerSlice,
             .applyEdit, .undoLastEdit, .pairedReserved, .updateNotes, .submit, .withdraw:
            return false
        }
    }

    private static func isWeightMutation(_ action: EditSessionAction) -> Bool {
        switch action {
        case .applyEdit, .undoLastEdit: true
        default: false
        }
    }

    private static func recordActionFailure(
        _ error: any Error,
        consecutiveErrors: inout Int,
        state: inout SessionRunState
    ) throws {
        consecutiveErrors += 1
        guard !state.core.phase.isTerminal, isRecoverableActionError(error), consecutiveErrors < maxConsecutiveErrors else {
            throw error
        }
        let extra = error is TensorRegistryError ? " (registered keys: \(state.registry.keys))" : ""
        state.core.appendObservation(errorObservation("action rejected: \(error)\(extra)"))
    }

    private static func recordRepeatedAction(
        consecutiveErrors: inout Int,
        state: inout SessionRunState
    ) -> Bool {
        consecutiveErrors += 1
        if consecutiveErrors >= maxConsecutiveErrors {
            state.core.markExhausted(reason: "repeated identical read action with unchanged weights \(maxConsecutiveErrors) times consecutively")
            return true
        }
        state.core.appendObservation(errorObservation("repeated identical action with unchanged weights; inspect a different tensor, apply or undo an edit, or submit/withdraw"))
        return false
    }
}

extension SelfRewriteSessionDriver {
    private struct LoopProgress {
        var summary = LoopSummary()
        var consecutiveErrors = 0
        var completedIdempotentActions: [EditSessionAction] = []
    }

    private static func runLoop(
        state: inout SessionRunState,
        copy: inout WeightCopy,
        editor: (any EditSessionEditor)?,
        onProgress: (@Sendable (SelfEditProgressUpdate) async -> Void)? = nil
    ) async throws -> LoopSummary {
        var progress = LoopProgress()
        while !state.core.phase.isTerminal {
            try Task.checkCancellation()
            if state.core.budget.isExhausted {
                state.core.markExhausted(reason: "session forward-pass or tool-call budget exhausted")
                break
            }
            guard let turn = try await fetchTurn(state: &state, turnCount: progress.summary.turnCount, editor: editor, consecutiveErrors: &progress.consecutiveErrors) else {
                continue
            }
            progress.summary.turnCount += 1
            guard let epoch = try tryBeginTurn(turn, state: &state) else { break }
            if isIdempotentAction(turn.action), progress.completedIdempotentActions.contains(turn.action) {
                if recordRepeatedAction(consecutiveErrors: &progress.consecutiveErrors, state: &state) { break }
                continue
            }
            if try applyTurn(turn, epoch: epoch, state: &state, copy: &copy, progress: &progress) {
                break
            }
            await emitProgress(onProgress, state: state, summary: progress.summary)
        }
        return progress.summary
    }

    private static func fetchTurn(
        state: inout SessionRunState,
        turnCount: Int,
        editor: (any EditSessionEditor)?,
        consecutiveErrors: inout Int
    ) async throws -> EditEditorTurn? {
        do {
            return try await nextTurn(state: state, turnCount: turnCount, editor: editor)
        } catch let error as SelfRewriteSessionError {
            consecutiveErrors += 1
            guard case .invalidEditorTurn(let detail) = error, consecutiveErrors < maxConsecutiveErrors else { throw error }
            state.core.appendObservation(errorObservation("invalid JSON turn: \(detail). Reply ONLY with one valid EditEditorTurn JSON object."))
            return nil
        }
    }

    private static func tryBeginTurn(_ turn: EditEditorTurn, state: inout SessionRunState) throws -> UInt64? {
        do {
            return try state.core.beginAction(turn)
        } catch is SelfRewriteBudgetError {
            return nil
        }
    }

    private static func applyTurn(
        _ turn: EditEditorTurn,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy,
        progress: inout LoopProgress
    ) throws -> Bool {
        do {
            let outcome = try executeAction(turn.action, epoch: epoch, state: &state, copy: &copy)
            progress.consecutiveErrors = 0
            if isIdempotentAction(turn.action) {
                progress.completedIdempotentActions.append(turn.action)
            } else if isWeightMutation(turn.action) {
                progress.completedIdempotentActions.removeAll(keepingCapacity: true)
            }
            if let program = outcome.submitted {
                progress.summary.submittedProgram = program
                progress.summary.savedURL = outcome.savedURL
            }
            return false
        } catch let budgetError as SelfRewriteBudgetError {
            state.core.markExhausted(reason: budgetError.description)
            return true
        } catch {
            try recordActionFailure(error, consecutiveErrors: &progress.consecutiveErrors, state: &state)
            return false
        }
    }
}

extension SelfRewriteSessionDriver {
    struct ActionOutcome {
        var submitted: EditProgram?
        var savedURL: URL?
    }

    struct SessionRunState {
        let config: SelfRewriteSessionConfig
        let split: PairedDatasetSplit
        let evalSpec: PairedEvaluationSpec
        var core: SelfRewriteSessionCore
        var registry: SessionTensorRegistry
        let original: any LanguageModel
        var lastGateReport: GateReport? = nil
    }

    static func executeAction(
        _ action: EditSessionAction,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws -> ActionOutcome {
        switch action {
        case .describeModel, .inspectTensor, .measureRoundTrip, .summarizeMoERouter, .registerSVD:
            try executeReadAction(action, state: &state, copy: copy)
            return ActionOutcome()
        case .registerConstant, .registerContrast, .registerSlice, .scanOutliers, .readHidden:
            try SelfRewriteDiagnosticOps.executeReadAction(action, state: &state, copy: copy)
            return ActionOutcome()
        case .applyEdit, .undoLastEdit, .pairedPractice, .pairedReserved, .compareCandidates, .ablateCandidate, .updateNotes, .submit, .withdraw:
            return try executeWriteOrEvalAction(action, epoch: epoch, state: &state, copy: &copy)
        }
    }

    private static func executeReadAction(
        _ action: EditSessionAction,
        state: inout SessionRunState,
        copy: borrowing WeightCopy
    ) throws {
        switch action {
        case .describeModel:
            let summary = Gemma4SessionInspector.describeCompactForEditing(
                model: try copy.model, topology: state.config.topology, scope: state.config.targetScope
            )
            state.core.appendObservation(try encodeJSON(summary))
        case .inspectTensor(let name):
            let info = try Gemma4SessionInspector.inspectTensor(
                name, in: try copy.model, topology: state.config.topology, scope: state.config.targetScope
            )
            state.core.appendObservation(try encodeJSON(info))
        case .measureRoundTrip(let tensor):
            let rt = try copy.measureRoundTrip(tensor: tensor)
            state.core.appendObservation(try encodeJSON(rt))
        case .summarizeMoERouter(let text, let layers):
            let tokens = state.evalSpec.encode(text).map(Int32.init)
            let stats = Gemma4SessionInspector.summarizeMoERouter(
                model: try copy.model, tokens: tokens, layers: layers.map(Set.init)
            )
            state.core.appendObservation(try encodeJSON(stats))
        case .registerSVD(let key, let tensor, let iterations):
            let matrix = try resolveMatrix(tensor, in: try copy.model)
            let summary = try state.registry.registerTopLeftSingularVector(
                key: key, matrix: matrix, iterations: iterations ?? 16
            )
            state.core.appendObservation(try encodeJSON(summary))
        default:
            break
        }
    }

    private static func executeWriteOrEvalAction(
        _ action: EditSessionAction,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws -> ActionOutcome {
        switch action {
        case .applyEdit(let rawProgram):
            try executeApplyEdit(rawProgram, epoch: epoch, state: &state, copy: &copy)
            return ActionOutcome()
        case .undoLastEdit:
            try executeUndo(epoch: epoch, state: &state, copy: &copy)
            return ActionOutcome()
        case .pairedPractice(let problemIds, let seeds):
            try executePairedPractice(problemIds: problemIds, seeds: seeds, epoch: epoch, state: &state, copy: copy)
            return ActionOutcome()
        case .pairedReserved(let seeds):
            try executePairedReserved(seeds: seeds, epoch: epoch, state: &state, copy: copy)
            return ActionOutcome()
        case .compareCandidates(let candidates, let problemIds, let seeds):
            try executeCompareCandidates(candidates: candidates, problemIds: problemIds, seeds: seeds, epoch: epoch, state: &state, copy: &copy)
            return ActionOutcome()
        case .ablateCandidate(let program, let mode, let problemIds, let seeds):
            try executeAblateCandidate(
                AblateActionArgs(program: program, mode: mode ?? .leaveOneOut, problemIds: problemIds, seeds: seeds),
                epoch: epoch,
                state: &state,
                copy: &copy
            )
            return ActionOutcome()
        case .updateNotes(let notes):
            _ = state.core.updateNotes(notes, expectedEpoch: epoch)
            state.core.appendObservation("{\"notes_updated\":true,\"length\":\(state.core.workingNotes.count)}")
            return ActionOutcome()
        case .submit(let rationale):
            return try executeSubmit(rationale: rationale, epoch: epoch, state: &state, copy: copy)
        case .withdraw(let rationale):
            _ = state.core.completeWithdraw(rationale: rationale, expectedEpoch: epoch)
            return ActionOutcome()
        default:
            return ActionOutcome()
        }
    }

    private static func executeApplyEdit(
        _ rawProgram: EditProgram,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws {
        let program = rawProgram.withPolicy(targetScope: state.config.targetScope, maxAlpha: state.config.maxAlpha)
        let operands = try state.registry.resolveOperands(for: program)
        let metrics = try copy.apply(program, tensors: operands, verifying: state.original)
        if try state.core.completeEdit(program: program, expectedEpoch: epoch) {
            _ = state.core.recordPassSummary(
                PassSummaryEntry(turnIndex: state.core.transcript.count, kind: "edit", note: "\(program.ops.count) op(s)"),
                expectedEpoch: epoch
            )
        }
        state.core.appendObservation(try encodeJSON(metrics))
    }

    private static func executeUndo(
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws {
        try copy.undoLast(verifying: state.original)
        if state.core.completeUndo(expectedEpoch: epoch) {
            _ = state.core.recordPassSummary(
                PassSummaryEntry(turnIndex: state.core.transcript.count, kind: "undo", note: "reverted last edit"),
                expectedEpoch: epoch
            )
        }
        state.core.appendObservation("{\"undone\":true}")
    }
}
