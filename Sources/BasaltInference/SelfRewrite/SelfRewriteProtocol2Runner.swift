import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension PairedTestRunner {
    struct PreparedCandidate {
        let name: String
        let program: EditProgram
        let operands: [String: MLXArray]
    }

    static func compareCandidates(
        candidates: [PreparedCandidate],
        problems: [PairedProblem],
        original: any LanguageModel,
        copy: inout WeightCopy,
        spec: PairedEvaluationSpec,
        budget: inout SelfRewriteBudget
    ) throws -> CandidateComparisonResult {
        guard (1 ... 4).contains(candidates.count) else {
            throw WeightCopyError.invalidOperation("compareCandidates requires 1 to 4 candidates, got \(candidates.count)")
        }
        guard !problems.isEmpty else { throw SelfRewriteBudgetError.emptyProblemSet }
        let names = candidates.map(\.name)
        guard names.allSatisfy({ !$0.isEmpty }), Set(names).count == names.count else {
            throw WeightCopyError.invalidOperation("compareCandidates requires unique non-empty candidate names")
        }
        var nextBudget = budget
        try nextBudget.consumeForwardPasses(spec.config.budgetCost)

        let baseCompletions = try generateCompletions(problems: problems, model: original, spec: spec)
        var entries: [CandidateComparisonEntry] = []
        entries.reserveCapacity(candidates.count)
        for candidate in candidates {
            let editedCompletions = try evaluateTemporaryProgram(
                candidate.program,
                tensors: candidate.operands,
                problems: problems,
                original: original,
                copy: &copy,
                spec: spec
            )
            let (samples, _) = buildPairedOutcomes(
                problems: problems,
                baseCompletions: baseCompletions,
                editedCompletions: editedCompletions,
                spec: spec
            )
            entries.append(CandidateComparisonEntry(
                name: candidate.name,
                opCount: candidate.program.ops.count,
                summary: PairedTestStatistics.summarize(samples)
            ))
        }
        try copy.verifyOriginal(original)
        budget = nextBudget
        return CandidateComparisonResult(candidates: entries)
    }
}

extension PairedTestRunner {
    struct AblationRequest {
        let program: EditProgram
        let operands: [String: MLXArray]
        let mode: EditAblationMode
        let problems: [PairedProblem]
    }

    struct AblationEvalContext {
        let request: AblationRequest
        let baseCompletions: [GeneratedCompletion]
        let fullCompletions: [GeneratedCompletion]
        let spec: PairedEvaluationSpec
    }

    static func ablateCandidate(
        _ request: AblationRequest,
        original: any LanguageModel,
        copy: inout WeightCopy,
        spec: PairedEvaluationSpec,
        budget: inout SelfRewriteBudget
    ) throws -> AblationResult {
        guard !request.program.ops.isEmpty else { throw EditValidationError.emptyProgram }
        guard !request.problems.isEmpty else { throw SelfRewriteBudgetError.emptyProblemSet }
        var nextBudget = budget
        try nextBudget.consumeForwardPasses(spec.config.budgetCost)

        let baseCompletions = try generateCompletions(problems: request.problems, model: original, spec: spec)
        let fullCompletions = try evaluateTemporaryProgram(
            request.program,
            tensors: request.operands,
            problems: request.problems,
            original: original,
            copy: &copy,
            spec: spec
        )
        let fullSummary = PairedTestStatistics.summarize(
            buildPairedOutcomes(problems: request.problems, baseCompletions: baseCompletions, editedCompletions: fullCompletions, spec: spec).samples
        )
        let context = AblationEvalContext(
            request: request,
            baseCompletions: baseCompletions,
            fullCompletions: fullCompletions,
            spec: spec
        )
        var entries: [AblationEntry] = []
        entries.reserveCapacity(request.program.ops.count)
        for (index, op) in request.program.ops.enumerated() {
            let summary = try evaluateAblatedOp(opIndex: index, context: context, original: original, copy: &copy)
            entries.append(AblationEntry(opIndex: index, target: op.targetName, summary: summary))
        }
        try copy.verifyOriginal(original)
        budget = nextBudget
        return AblationResult(mode: request.mode, fullSummary: fullSummary, entries: entries)
    }

    private static func evaluateAblatedOp(
        opIndex: Int,
        context: AblationEvalContext,
        original: any LanguageModel,
        copy: inout WeightCopy
    ) throws -> PairedTestSummary {
        let request = context.request
        switch request.mode {
        case .isolateOp:
            let op = request.program.ops[opIndex]
            let subProgram = subEditProgram(from: request.program, ops: [op])
            let subOperands = subProgram.referencedTensorKeys.reduce(into: [String: MLXArray]()) { dict, key in
                if let val = request.operands[key] { dict[key] = val }
            }
            let edited = try evaluateTemporaryProgram(
                subProgram, tensors: subOperands, problems: request.problems, original: original, copy: &copy, spec: context.spec
            )
            let paired = buildPairedOutcomes(
                problems: request.problems, baseCompletions: context.baseCompletions, editedCompletions: edited, spec: context.spec
            )
            return PairedTestStatistics.summarize(paired.samples)
        case .leaveOneOut:
            var remaining = request.program.ops
            remaining.remove(at: opIndex)
            let withoutCompletions: [GeneratedCompletion]
            if remaining.isEmpty {
                withoutCompletions = context.baseCompletions
            } else {
                let subProgram = subEditProgram(from: request.program, ops: remaining)
                let subOperands = subProgram.referencedTensorKeys.reduce(into: [String: MLXArray]()) { dict, key in
                    if let val = request.operands[key] { dict[key] = val }
                }
                withoutCompletions = try evaluateTemporaryProgram(
                    subProgram, tensors: subOperands, problems: request.problems, original: original, copy: &copy, spec: context.spec
                )
            }
            let paired = buildPairedOutcomes(
                problems: request.problems, baseCompletions: withoutCompletions, editedCompletions: context.fullCompletions, spec: context.spec
            )
            return PairedTestStatistics.summarize(paired.samples)
        }
    }

    private static func subEditProgram(from program: EditProgram, ops: [EditOp]) -> EditProgram {
        EditProgram(
            formatVersion: program.formatVersion,
            sessionId: program.sessionId,
            baseModelFingerprint: program.baseModelFingerprint,
            approval: program.approval,
            ops: ops
        ).withPolicy(targetScope: program.targetScope, maxAlpha: program.maxAlpha)
    }

    private static func evaluateTemporaryProgram(
        _ program: EditProgram,
        tensors: [String: MLXArray],
        problems: [PairedProblem],
        original: any LanguageModel,
        copy: inout WeightCopy,
        spec: PairedEvaluationSpec
    ) throws -> [GeneratedCompletion] {
        _ = try copy.apply(program, tensors: tensors, verifying: original)
        do {
            let editedModel = try copy.model
            let completions = try generateCompletions(problems: problems, model: editedModel, spec: spec)
            try copy.undoLast(verifying: original)
            return completions
        } catch {
            try? copy.undoLast(verifying: original)
            throw error
        }
    }
}

extension SelfRewriteSessionDriver {
    static func executeCompareCandidates(
        candidates: [NamedEditProgram],
        problemIds: [String],
        seeds: [UInt64]?,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws {
        guard (1 ... 4).contains(candidates.count) else {
            throw WeightCopyError.invalidOperation("compareCandidates requires 1 to 4 candidates, got \(candidates.count)")
        }
        let batch = try state.split.practiceBatch(ids: problemIds)
        let prepared = try candidates.map { item -> PairedTestRunner.PreparedCandidate in
            let scoped = item.program.withPolicy(targetScope: state.config.targetScope, maxAlpha: state.config.maxAlpha)
            let operands = try state.registry.resolveOperands(for: scoped)
            return PairedTestRunner.PreparedCandidate(name: item.name, program: scoped, operands: operands)
        }
        let spec = overriddenSpec(state.evalSpec, seeds: seeds)
        let result = try PairedTestRunner.compareCandidates(
            candidates: prepared,
            problems: batch,
            original: state.original,
            copy: &copy,
            spec: spec,
            budget: &state.core.budget
        )
        if let best = result.candidates.first {
            recordTestPass(summary: best.summary, kind: "compare", epoch: epoch, core: &state.core)
        }
        state.core.appendObservation(try encodeJSON(result))
    }

    struct AblateActionArgs {
        let program: EditProgram
        let mode: EditAblationMode
        let problemIds: [String]
        let seeds: [UInt64]?
    }

    static func executeAblateCandidate(
        _ args: AblateActionArgs,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: inout WeightCopy
    ) throws {
        let batch = try state.split.practiceBatch(ids: args.problemIds)
        let scoped = args.program.withPolicy(targetScope: state.config.targetScope, maxAlpha: state.config.maxAlpha)
        let operands = try state.registry.resolveOperands(for: scoped)
        let spec = overriddenSpec(state.evalSpec, seeds: args.seeds)
        let ablationReq = PairedTestRunner.AblationRequest(
            program: scoped,
            operands: operands,
            mode: args.mode,
            problems: batch
        )
        let result = try PairedTestRunner.ablateCandidate(
            ablationReq,
            original: state.original,
            copy: &copy,
            spec: spec,
            budget: &state.core.budget
        )
        recordTestPass(summary: result.fullSummary, kind: "ablate", epoch: epoch, core: &state.core)
        state.core.appendObservation(try encodeJSON(result))
    }

    static func loadAndApplyBaseAdapters(
        at urls: [URL],
        to original: any LanguageModel
    ) throws -> [EditAdapter] {
        guard !urls.isEmpty else { return [] }
        var loaded: [EditAdapter] = []
        loaded.reserveCapacity(urls.count)
        for url in urls {
            let adapter = try EditAdapter.from(directory: url)
            guard adapter.program.approval == .approved else {
                throw SelfRewriteSessionError.unapprovedBaseAdapter(path: url.path, status: adapter.program.approval)
            }
            loaded.append(adapter)
        }
        var applied: [EditAdapter] = []
        applied.reserveCapacity(loaded.count)
        do {
            for adapter in loaded {
                try adapter.load(into: original)
                applied.append(adapter)
            }
        } catch {
            unloadBaseAdapters(&applied, from: original)
            throw error
        }
        return applied
    }

    static func unloadBaseAdapters(_ adapters: inout [EditAdapter], from original: any LanguageModel) {
        for adapter in adapters.reversed() {
            adapter.unload(from: original)
        }
        adapters.removeAll()
    }
}

extension SelfRewriteSessionDriver {
    static func runConfiguredQualityGateChecks(
        config: SelfRewriteSessionConfig,
        original: any LanguageModel,
        copy: borrowing WeightCopy,
        evalSpec: PairedEvaluationSpec
    ) throws -> GateReport? {
        guard config.gateRequest != nil || config.localityGate != nil else {
            return nil
        }
        var checks: [GateCheck] = []
        var compare: CompareReport?
        if let gateRequest = config.gateRequest {
            let baseReport = try runQualityGateCheck(gateRequest, original: original, copy: copy, evalSpec: evalSpec)
            checks.append(contentsOf: baseReport.checks)
            compare = baseReport.compare
        }
        if let localityGate = config.localityGate {
            let result = try localityGate.evaluateLocality(
                baseline: original,
                edited: try copy.model,
                encode: evalSpec.encode
            )
            checks.append(result.gateCheck)
        }
        return GateReport(checks: checks, compare: compare)
    }

    static func runQualityGateCheck(
        _ request: GateRequest,
        original: any LanguageModel,
        copy: borrowing WeightCopy,
        evalSpec: PairedEvaluationSpec
    ) throws -> GateReport {
        let edited = try copy.model
        if let tokenizer = evalSpec.tokenizer {
            return try MLXInferenceEngine.gateCompare(
                request,
                baseline: original,
                edited: edited,
                tokenizer: tokenizer,
                stopTokenIds: evalSpec.config.stopTokenIds
            )
        }
        return try fallbackGateCompare(request, baseline: original, edited: edited, evalSpec: evalSpec)
    }

    private static func fallbackGateCompare(
        _ request: GateRequest,
        baseline: any LanguageModel,
        edited: any LanguageModel,
        evalSpec: PairedEvaluationSpec
    ) throws -> GateReport {
        var rows: [CompareRow] = []
        rows.reserveCapacity(request.heldOut.count)
        let rowSpec = MLXInferenceEngine.CompareRowEvalSpec(
            maxTokens: 16,
            stops: evalSpec.config.stopTokenIds,
            decode: evalSpec.decode
        )
        for prompt in request.heldOut {
            let ids = evalSpec.encode(prompt)
            guard !ids.isEmpty else { continue }
            let row = try MLXInferenceEngine.compareModelsRow(
                prompt: prompt,
                ids: ids,
                baseline: baseline,
                edited: edited,
                rowSpec: rowSpec
            )
            rows.append(MLXInferenceEngine.finite(row))
        }
        return GateReport(checks: MLXInferenceEngine.heldOutChecks(rows, request), compare: rows.isEmpty ? nil : CompareReport(rows: rows))
    }

    static func appendLineageIfConfigured(
        config: SelfRewriteSessionConfig,
        baseModelFingerprint: String,
        phase: EditSessionPhase,
        submittedProgram: EditProgram?,
        savedAdapterURL: URL?,
        gateReport: GateReport?
    ) throws {
        guard let lineageURL = config.lineageURL else { return }
        let phaseLabel: String
        switch phase {
        case .submitted: phaseLabel = "submitted"
        case .withdrawn: phaseLabel = "withdrawn"
        case .exhausted: phaseLabel = "exhausted"
        case .running: phaseLabel = "running"
        }
        var entry = SelfRewriteLineageEntry(
            sessionId: config.sessionId,
            baseModelFingerprint: baseModelFingerprint,
            phase: phaseLabel,
            opsCount: submittedProgram?.ops.count ?? 0
        )
        entry.baseAdapterPaths = config.baseAdapterURLs.map(\.path)
        entry.adapterPath = savedAdapterURL?.path
        entry.pairedTest = submittedProgram?.pairedTest
        entry.gatePassed = gateReport?.passed
        try SelfRewriteLineageLedger.append(entry, to: lineageURL)
    }

    static func emitProgress(
        _ onProgress: (@Sendable (SelfEditProgressUpdate) async -> Void)?,
        state: SessionRunState,
        summary: LoopSummary
    ) async {
        guard let onProgress else { return }
        await onProgress(SelfEditProgressUpdate(
            turnCount: summary.turnCount,
            budget: state.core.budget,
            phase: state.core.phase,
            savedAdapterPath: summary.savedURL?.path
        ))
    }
}

extension SelfRewriteSessionDriver {
    private struct ReservedGateObservation: Encodable {
        let reserved: PairedTestSummary
        let gatePassed: Bool
        let failedChecks: [String]
    }

    static func executePairedReserved(
        seeds: [UInt64]?,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: borrowing WeightCopy
    ) throws {
        let spec = overriddenSpec(state.evalSpec, seeds: seeds)
        let summary = try PairedTestRunner.evaluateReserved(
            split: state.split, original: state.original, copy: copy, spec: spec, budget: &state.core.budget
        )
        if state.core.completeReserved(summary: summary, expectedEpoch: epoch) {
            recordTestPass(summary: summary, kind: "reserved", epoch: epoch, core: &state.core)
        }
        if let gateReport = try runConfiguredQualityGateChecks(
            config: state.config,
            original: state.original,
            copy: copy,
            evalSpec: spec
        ) {
            state.lastGateReport = gateReport
            state.core.appendObservation(try encodeReservedWithGate(summary: summary, gateReport: gateReport))
        } else {
            state.core.appendObservation(try encodeJSON(summary))
        }
    }

    static func executeSubmit(
        rationale: String,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: borrowing WeightCopy
    ) throws -> ActionOutcome {
        guard epoch == state.core.epoch, case .running = state.core.phase else {
            return ActionOutcome()
        }
        guard let candidate = state.core.mergedCandidateProgram() else {
            throw SelfRewriteSessionError.noCandidateEdit
        }
        let operands = try state.registry.resolveOperands(for: candidate)
        let protectedOperands = try SelfRewriteSubspaceBridge.protectOperands(
            tensors: operands,
            for: candidate,
            using: state.config.subspaceProtection
        )
        let adapter = try EditAdapter(program: candidate, tensors: protectedOperands)
        if let gateReport = try runConfiguredQualityGateChecks(
            config: state.config,
            original: state.original,
            copy: copy,
            evalSpec: state.evalSpec
        ) {
            state.lastGateReport = gateReport
            guard gateReport.passed else {
                let failed = gateReport.checks.filter { !$0.passed }.map(\.name).joined(separator: ", ")
                throw WeightCopyError.invalidOperation("gate_check blocked submit: \(failed)")
            }
        }
        guard let merged = try state.core.completeSubmit(rationale: rationale, expectedEpoch: epoch) else {
            return ActionOutcome()
        }
        if let dir = state.config.outputDirectory {
            try adapter.save(to: dir)
        }
        return ActionOutcome(submitted: merged, savedURL: state.config.outputDirectory)
    }

    static func encodeReservedWithGate(
        summary: PairedTestSummary,
        gateReport: GateReport
    ) throws -> String {
        let failed = gateReport.checks.filter { !$0.passed }.map(\.name)
        return try encodeJSON(ReservedGateObservation(
            reserved: summary,
            gatePassed: gateReport.passed,
            failedChecks: failed
        ))
    }
}

extension SelfRewriteSessionDriver {
    static func executePairedPractice(
        problemIds: [String],
        seeds: [UInt64]?,
        epoch: UInt64,
        state: inout SessionRunState,
        copy: borrowing WeightCopy
    ) throws {
        let batch = try state.split.practiceBatch(ids: problemIds)
        let spec = overriddenSpec(state.evalSpec, seeds: seeds)
        let outcome = try PairedTestRunner.evaluatePractice(
            problems: batch, original: state.original, copy: copy, spec: spec, budget: &state.core.budget
        )
        if state.core.completePractice(summary: outcome.summary, expectedEpoch: epoch) {
            recordTestPass(summary: outcome.summary, kind: "practice", epoch: epoch, core: &state.core)
        }
        state.core.appendObservation(try SelfRewriteCensusOps.encodePracticeObservation(outcome))
    }

    static func recordTestPass(
        summary: PairedTestSummary,
        kind: String,
        epoch: UInt64,
        core: inout SelfRewriteSessionCore
    ) {
        let entry = PassSummaryEntry(
            turnIndex: core.transcript.count,
            kind: kind,
            summary: summary,
            note: "\(summary.problemCount) \(kind)"
        )
        _ = core.recordPassSummary(entry, expectedEpoch: epoch)
    }

    static func resolveMatrix(_ tensorName: String, in model: Module) throws -> MLXArray {
        guard tensorName.hasSuffix(".weight") else {
            throw WeightCopyError.invalidOperation("registerSVD requires a .weight tensor name, got '\(tensorName)'")
        }
        let path = String(tensorName.dropLast(".weight".count))
        guard let module = MLXInferenceEngine.resolveModule(at: path, in: model) else {
            throw WeightCopyError.invalidOperation("module '\(path)' not found")
        }
        if let lora = module as? LoRALayer, let base = lora.reverted() as? Linear {
            return TensorPacker.dense(base).asType(.float32)
        }
        guard let linear = module as? Linear else {
            throw WeightCopyError.invalidOperation("module '\(path)' is not a Linear layer")
        }
        return TensorPacker.dense(linear).asType(.float32)
    }

    static func overriddenSpec(_ spec: PairedEvaluationSpec, seeds: [UInt64]?) -> PairedEvaluationSpec {
        guard let seeds, !seeds.isEmpty else { return spec }
        let updated = PairedTestRunConfig(
            seeds: seeds,
            maxTokens: spec.config.maxTokens,
            temperature: spec.config.temperature,
            stopTokenIds: spec.config.stopTokenIds,
            budgetCost: spec.config.budgetCost
        ).withArtifactDirectory(spec.config.artifactDirectory)
        return PairedEvaluationSpec(encode: spec.encode, decode: spec.decode, grader: spec.grader, config: updated)
            .withEditorEncode(spec.editorEncode)
            .withEditorDecode(spec.editorDecode)
            .withEditorSampling(spec.editorSampling)
            .withTokenizer(spec.tokenizer)
    }
}
