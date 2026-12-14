import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

extension AdapterProgress {
    init(_ request: CorpusTrainRequest, model: String, data: String, layerCount: Int) {
        (self.model, self.data, self.layerCount) = (model, data, layerCount)
        layers = request.layers ?? Array(0 ..< layerCount)
        let resolved = request.effectiveMethod
        let effectiveRank = resolved.effectiveRankHint
        (rank, method, adapterInit, spectralOptions, optimizer, optimizerOptions, ulmfit, batchSize, learningRate) = (
            effectiveRank, resolved, request.adapterInit, request.spectralOptions, request.optimizer, request.effectiveOptimizerOptions, request.ulmfit, request.batchSize, request.learningRate
        )
        self.fullRank = request.fullRank ? true : nil
        self.gradAccumSteps = request.gradAccumSteps > 1 ? request.gradAccumSteps : nil
        if case .adalora(let initRank, let targetAvg, _) = resolved {
            adaLoRAConfig = request.adaLoRASchedule ?? AdaLoRARankScheduler.defaultConfig(
                initRank: initRank,
                targetAverageRank: targetAvg,
                totalSteps: request.iterations
            )
        }
    }
}

extension MLXInferenceEngine {
    public func trainCorpus(_ request: CorpusTrainRequest, lease: StepLease?) async throws(BasaltError) -> CorpusTrainReport {
        try await trainCorpus(
            request,
            transport: URLSessionCorpusTransport(),
            home: FileManager.default.homeDirectoryForCurrentUser,
            environment: ProcessInfo.processInfo.environment,
            lease: lease
        )
    }

    public func trainCorpus(
        _ request: CorpusTrainRequest,
        transport: any CorpusHTTPTransport,
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        lease: StepLease? = nil
    ) async throws(BasaltError) -> CorpusTrainReport {
        try Self.validateCorpusRequest(request)
        let resolvedMethod = request.effectiveMethod
        let initialAdapter = request.initialAdapterPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let baseContext: PEFTBaseContext = if let initialAdapter {
            OfflineDPOTrainer.resolveBaseContext(
                modelDirectory: modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription),
                initialAdapterURL: initialAdapter,
                assumeResidualBase: request.assumeResidualBase
            )
        } else {
            PEFTBaseContext.detect(
                fromModelDirectory: resolvedSourceDirectory(),
                assumeResidualBase: request.assumeResidualBase ?? false
            )
        }
        let steps = try adapterSteps(
            layers: request.layers,
            method: resolvedMethod,
            lease: lease,
            what: "corpus training",
            initial: AdapterInitialSource(url: initialAdapter, baseContext: baseContext),
            spectral: SpectralStepConfig(
                initMethod: request.adapterInit ?? .standard,
                options: request.spectralOptions ?? SpectralInitOptions()
            )
        )
        if request.fullRank {
            try await steps.read { try FullRankTrainer.validateDenseModelSupport($0.model, prefix: "train") }
        }
        if request.effectiveOptimizerOptions.kind == .muonclip {
            try await steps.read { try QKClipController.validateModelSupport(for: $0.model, prefix: "train") }
        }
        let fetched = try await HFDatasetStreamer.load(request.corpus, transport: transport, home: home, environment: environment)
        let parsedRows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let split = try NemotronRowMapper.prepare(rows: parsedRows, spec: request.corpus, heldOutFraction: request.heldOutFraction)
        let directory = request.resume ? try resumedDirectory(request.output) : try adapterDirectory(request.output)
        do {
            return try await runCorpusTraining(request, fetched: fetched, split: split, directory: directory, steps: steps)
        } catch {
            throw AdapterCheckpoint.withResumeHint(error, in: directory)
        }
    }

    private func runCorpusTraining(
        _ request: CorpusTrainRequest,
        fetched: FetchedCorpus,
        split: PreparedCorpusSplit,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> CorpusTrainReport {
        if request.fullRank {
            return try await runFullRankCorpusTraining(request, fetched: fetched, split: split, directory: directory, steps: steps)
        }
        let resolvedMethod = request.effectiveMethod
        var report = CorpusTrainReport()
        (report.fetchedRows, report.keptRows, report.heldOutRows, report.rejected) = (fetched.rowCount, split.train.count, split.heldOut.count, split.rejected)
        report.cacheFile = fetched.cacheFile?.path
        let markers = profile.thinkingMarkers
        let (run, digest, adaLoRARanks) = try await reserving(directory, resume: request.resume) { () async throws(BasaltError) in
            try await CorpusAdapterRunner.train(split: split, markers: markers, request: request, directory: directory, steps: steps)
        }
        (report.losses, report.nllBefore, report.nllAfter, report.resumedAt) = (run.losses, run.nllBefore, run.nllAfter, run.resumedAt)
        report.rejected["too_long", default: 0] += run.tooLong
        report.adapterDirectory = directory.path
        var provenance = AdapterProvenance(
            corpus: request.corpus,
            datasetRepo: fetched.repo,
            baseModelFingerprint: steps.fingerprint,
            method: resolvedMethod
        )
        (provenance.subset, provenance.split) = (fetched.subset, fetched.split)
        (provenance.trainRows, provenance.heldOutRows, provenance.rowDigest) = (split.train.count, split.heldOut.count, digest)
        (provenance.iterations, provenance.nllBefore, provenance.nllAfter) = (request.iterations, run.nllBefore, run.nllAfter)
        provenance.stabilitySummary = run.stabilitySummary
        provenance.qkClipCurve = run.qkClipCurve
        provenance.adaLoRARanks = adaLoRARanks
        if request.applyOverlay {
            let verdict = try await applyDistilled(directory, gate: request.gate, steps: steps)
            report.verdict = verdict
            provenance.gatePassed = verdict.overlay != nil
        }
        try CorpusAdapterRunner.writeProvenance(provenance, to: directory)
        report.provenance = provenance
        return report
    }

    private static func validateCorpusRequest(_ request: CorpusTrainRequest) throws(BasaltError) {
        try request.corpus.validate(prefix: "train")
        try validateCorpusTrainingBounds(request)
        try validateCorpusAdapterConstraints(request)
        try request.effectiveMethod.validate(prefix: "train")
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train")
        try request.qat?.validate(prefix: "train")
        try request.chunked.validate(prefix: "train")
    }

    private static func validateCorpusTrainingBounds(_ request: CorpusTrainRequest) throws(BasaltError) {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train: \(reason)") }
        guard request.heldOutFraction.isFinite, request.heldOutFraction > 0, request.heldOutFraction < 1 else {
            throw refused("heldOutFraction must lie in (0, 1)")
        }
        guard (1 ... 64).contains(request.gradAccumSteps) else { throw refused("gradAccumSteps must be in 1...64") }
        guard trainingIterations.contains(request.iterations) else { throw refused("iterations must be in \(trainingIterations)") }
        guard (1 ... 64).contains(request.batchSize) else { throw refused("batchSize must be in 1...64") }
        guard (16 ... 32_768).contains(request.maxSeqLen) else { throw refused("maxSeqLen must be in 16...32768") }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else { throw refused("learningRate must lie in (0, 1]") }
    }

    private static func validateCorpusAdapterConstraints(_ request: CorpusTrainRequest) throws(BasaltError) {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train: \(reason)") }
        if request.fullRank {
            try FullRankTrainer.validateCorpusExclusions(request)
        } else if request.gradAccumSteps != 1 {
            throw refused("gradAccumSteps > 1 requires --full-rank")
        }
        if request.adaLoRATargetRank != nil {
            guard case .adalora = request.effectiveMethod else {
                throw refused("adaLoRATargetRank cannot be combined with \(request.effectiveMethod)")
            }
        }
        if let schedule = request.adaLoRASchedule {
            try schedule.validate()
        }
        if request.applyOverlay, request.spectralOptions?.exportMode == .residualBase {
            throw refused("spectralExport residual-base cannot apply as an overlay onto an unmodified live model; omit checkGate/applyOverlay or use compensated / svd-compressed")
        }
        try request.ulmfit?.validate(prefix: "train.ulmfit")
        if request.initialAdapterPath != nil {
            if request.resume {
                throw refused("initialAdapterPath cannot be combined with resume")
            }
            if let initMethod = request.adapterInit, initMethod != .standard {
                throw refused("initialAdapterPath cannot be combined with adapterInit \(initMethod.rawValue)")
            }
        }
        guard request.checkpointEvery >= 0 else { throw refused("checkpointEvery must be 0 or positive") }
    }
}

enum CorpusAdapterRunner {
    fileprivate struct StepInput {
        let stepIndex: Int
        let rows: [DistillRow]
        let qadExamples: [QADDistillExample]?
        let request: CorpusTrainRequest
        let monitor: TrainingStabilityMonitor
        let ulmfitController: ULMFiTController?
    }

    private static func initialAdapterState(
        request: CorpusTrainRequest,
        trainRows: [DistillRow],
        method: AdapterMethod,
        optimizer: TrainingOptimizer
    ) -> AdapterState {
        var state = AdapterState(optimizer: optimizer)
        if let sparse = method.sparseConfig, sparse.kind == .fishmask {
            state.calibrationBatches = trainRows.prefix(sparse.calibrationSamples).map {
                MLXArray($0.tokens).reshaped([1, $0.tokens.count])
            }
        }
        return state
    }

    static func train(
        split: PreparedCorpusSplit,
        markers: ThinkingMarkers,
        request: CorpusTrainRequest,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> (DistillRun, String, [String: Int]?) {
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train")
        if request.qat != nil {
            try QATAdapterApplicator.validateCompatibility(method: steps.method, prefix: "train")
        }
        let (rows, layerCount) = try await steps.read { context in
            TrainingOptimizerFactory.warnIfUnscaledQuantizedLoRAPlus(
                model: context.model,
                learningRate: request.learningRate,
                loraPlusRatio: request.effectiveOptimizerOptions.loraPlusRatio,
                explicitWeightBits: request.quantizedBaseBits
            )
            let prepared = try prepareRows(split: split, markers: markers, request: request, context: context)
            return (prepared, MLXInferenceEngine.loraBlocks(of: context.model).count)
        }
        let qadExamples: [QADDistillExample]? = if let qat = request.qat, qat.qadEnabled {
            try await QATAdapterApplicator.collectQADExamples(rows: rows.train, teacherSpec: qat.qadTeacher, studentContainer: steps.container)
        } else { nil }
        let digest = AdapterProgress.digest(rows.train + rows.heldOut)
        let identity = AdapterProgress(request, model: steps.fingerprint, data: digest, layerCount: layerCount)
        let (ulmfitController, optimizer) = ULMFiTController.makeSession(
            config: request.ulmfit,
            layerCount: layerCount,
            totalSteps: request.iterations,
            learningRate: request.learningRate,
            options: request.effectiveOptimizerOptions
        )
        var state = initialAdapterState(request: request, trainRows: rows.train, method: steps.method, optimizer: optimizer)
        var progress = try await startState(&state, identity: identity, trainRows: rows.train, request: request, directory: directory, steps: steps)
        let resumedAt = request.resume ? progress.step : nil
        let before = try await evaluateHeldOutBeforeNLL(rows.heldOut, state: &state, steps: steps)
        let monitor = TrainingStabilityMonitor(sampleEvery: request.stabilityTelemetryEvery ?? 0)
        let loopContext = CorpusRunLoopContext(trainRows: rows.train, qadExamples: qadExamples, request: request, directory: directory, monitor: monitor, ulmfitController: ulmfitController)
        let loopStats = try await runTrainingIterations(state: &state, progress: &progress, context: loopContext, steps: steps)
        let after = try await evaluateHeldOutAfterNLL(rows.heldOut, state: &state, qat: request.qat, steps: steps)
        try await saveTrainedAdapter(&state, steps: steps, directory: directory)
        AdapterCheckpoint.discard(in: directory)
        let denom = Float(max(1, rows.heldOut.count))
        let summary = monitor.isEnabled ? loopStats.stability.finalize() : nil
        return (
            DistillRun(
                losses: MLXInferenceEngine.reported(progress.losses),
                nllBefore: before / denom,
                nllAfter: after / denom,
                tooLong: rows.tooLong,
                resumedAt: resumedAt,
                stabilitySummary: summary,
                qkClipCurve: loopStats.qkClipCurve.isEmpty ? nil : loopStats.qkClipCurve
            ),
            digest,
            state.adaLoRA?.allocatedRanks
        )
    }
}

extension CorpusAdapterRunner {
    private static func runTrainingIterations(
        state: inout sending AdapterState,
        progress: inout AdapterProgress,
        context loopContext: CorpusRunLoopContext,
        steps: AdapterSteps
    ) async throws(BasaltError) -> (stability: TrainingStabilityAccumulator, qkClipCurve: [QKClipStepRecord]) {
        var stability = TrainingStabilityAccumulator()
        var qkClipCurve: [QKClipStepRecord] = []
        let trainRows = loopContext.trainRows
        let request = loopContext.request
        let monitor = loopContext.monitor
        var umaOracle = try await steps.read { UMAOracleTrainingHook.forModel($0.model, pilotSteps: 3) }
        while progress.step < request.iterations {
            let oracleStart = umaOracle.beginStep()
            let input = StepInput(stepIndex: progress.step, rows: trainRows, qadExamples: loopContext.qadExamples, request: request, monitor: monitor, ulmfitController: loopContext.ulmfitController)
            let (next, stepTelemetry, qkClip) = try await steps.section(&state) { [progress, input] context, state in
                let stepOut = try runStep(&state, context: context, steps: steps, input: input)
                try AdaLoRAMath.advanceScheduleWithScoresIfNeeded(&state, completedStep: progress.step + 1, scores: stepOut.adaLoRASensitivities)
                return (progress.advanced(by: stepOut.loss), stepOut.telemetry, stepOut.qkClip)
            }
            if let stepTelemetry { stability.record(stepTelemetry) }
            if let qkClip { qkClipCurve.append(QKClipStepRecord(step: progress.step, maxLogit: qkClip.maxObservedLogit, clippedLayers: qkClip.clippedLayers, clippedHeads: qkClip.clippedHeads)) }
            try await steps.confirm()
            if let alert = umaOracle.finishCorpusStep(startedAt: oracleStart, rows: trainRows, stepIndex: progress.step, batchSize: request.batchSize), alert.remediation == .abortUnfairTiming {
                AdapterCheckpoint.discard(in: loopContext.directory); throw .inferenceError("train: zero-swap watchdog aborted unfair timing at step \(progress.step)")
            }
            guard next.losses.last?.isFinite != false else {
                AdapterCheckpoint.discard(in: loopContext.directory)
                throw .inferenceError("train: loss became non-finite at step \(progress.step); checkpoint discarded")
            }
            if next.checkpointDue(every: request.checkpointEvery, of: request.iterations) {
                try MLXInferenceEngine.checkpoint(state, next, to: loopContext.directory)
            }
            progress = next
        }
        return (stability, qkClipCurve)
    }

    private static func runStep(
        _ state: inout AdapterState,
        context: ModelContext,
        steps: AdapterSteps,
        input: StepInput
    ) throws -> DistillStepOutput {
        if steps.method.isCoDesignGraphAdapter {
            let batchInput = CoDesignPEFTTrainer.TrainBatchInput(
                rows: input.rows,
                batch: DistillBatchSlice(index: input.stepIndex, size: input.request.batchSize),
                ulmfit: input.ulmfitController,
                monitor: input.monitor
            )
            return try CoDesignPEFTTrainer.stepThroughExternalAdapter(
                state: &state, context: context, steps: steps
            ) { stepCtx in
                try CoDesignPEFTTrainer.trainStep(batchInput, stepContext: stepCtx)
            }
        }
        let adaCfg = state.adaLoRA?.config
        let trackerSnap = state.adaLoRAStats
        let (stepOut, nextTracker) = try steps.withAdapter(&state, context: context) { context, optimizer, cfg in
            if let qat = input.request.qat {
                _ = try QATAdapterApplicator.apply(
                    to: context.model, config: qat, adapterScale: QATAdapterApplicator.scale(for: cfg))
            }
            return try withULMFiT(input, model: context.model, optimizer: optimizer) {
                if let qat = input.request.qat, qat.qadEnabled, let qadExamples = input.qadExamples, !qadExamples.isEmpty {
                    if input.request.chunked.chunkedCrossEntropy || input.request.chunked.packVarlen {
                        throw BasaltError.invalidRequestStructure(details: "train: chunked/varlen options cannot be combined with QAD distillation")
                    }
                    let loss = try QATAdapterApplicator.qadDistillStep(
                        qadExamples, index: input.stepIndex, optimizer: optimizer, model: context.model, qat: qat)
                    return (DistillStepOutput(loss: loss, telemetry: nil, qkClip: nil, adaLoRASensitivities: [:]), trackerSnap)
                }
                return try runConfiguredStep(
                    input: input, cfg: cfg, adaCfg: adaCfg, trackerSnap: trackerSnap, optimizer: optimizer, context: context
                )
            }
        }
        state.adaLoRAStats = nextTracker
        return stepOut
    }

    private static func withULMFiT<R>(
        _ input: StepInput,
        model: LanguageModel,
        optimizer: TrainingOptimizer,
        body: () throws -> R
    ) rethrows -> R {
        let peftKeys = Set(model.trainableParameters().flattened().map(\.0))
        if let ulmfit = input.ulmfitController {
            ulmfit.prepareStep(input.stepIndex, model: model, optimizer: optimizer, peftKeys: peftKeys)
        }
        defer { input.ulmfitController?.restorePEFTUnfrozen(model: model, peftKeys: peftKeys) }
        return try body()
    }

    private static func runConfiguredStep(
        input: StepInput,
        cfg: ConfiguredAdapter,
        adaCfg: AdaLoRARankScheduleConfig?,
        trackerSnap: AdaLoRAImportanceTracker?,
        optimizer: TrainingOptimizer,
        context: ModelContext
    ) throws -> (DistillStepOutput, AdaLoRAImportanceTracker?) {
        _ = cfg
        return try MLXInferenceEngine.distillStepTracked(
            input.rows,
            batch: DistillBatchSlice(index: input.stepIndex, size: input.request.batchSize, chunked: input.request.chunked),
            adaLoRA: AdaLoRAStepContext(config: adaCfg, tracker: trackerSnap),
            optimizer: optimizer,
            model: context.model,
            monitor: input.monitor
        )
    }
}

extension CorpusAdapterRunner {
    private static func startState(
        _ state: inout sending AdapterState,
        identity: AdapterProgress,
        trainRows: [DistillRow],
        request: CorpusTrainRequest,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> AdapterProgress {
        if request.resume {
            let progress = try AdapterCheckpoint.progress(in: directory, as: identity, iterations: request.iterations)
            try await steps.section(&state) { context, state in try steps.restore(&state, from: directory, context: context) }
            if progress.adaLoRAConfig != nil && state.adaLoRA == nil {
                throw .invalidRequestStructure(details: "train: checkpoint is missing \(AdapterCheckpoint.adaLoRAFile)")
            }
            return progress
        }
        let needsAdaLoRA: Bool = if case .adalora = steps.method { true } else { false }
        let needsSpectral = steps.adapterInit != .standard
        if request.checkpointEvery > 0 || needsAdaLoRA || needsSpectral || steps.initialAdapter != nil {
            try await steps.section(&state) { context, state in
                let calSeqs = try AdapterSteps.calibrationSequences(
                    rows: trainRows,
                    initMethod: steps.adapterInit,
                    options: steps.spectralOptions,
                    context: context
                )
                try steps.prepareSpectralInit(&state, context: context, calibrationSequences: calSeqs)
                if steps.method.isCoDesignGraphAdapter {
                    _ = try CoDesignPEFTTrainer.stepThroughExternalAdapter(state: &state, context: context, steps: steps) { _ in
                        DistillStepOutput(loss: 0, telemetry: nil, qkClip: nil, adaLoRASensitivities: [:])
                    }
                    return
                }
                let modulePaths = try steps.withAdapter(&state, context: context) { context, _, _ in
                    AdaLoRAMath.modulePaths(in: context.model)
                }
                if needsAdaLoRA {
                    try AdaLoRAMath.initializeScheduleIfNeeded(
                        &state,
                        method: steps.method,
                        scheduleOverride: request.adaLoRASchedule,
                        totalSteps: request.iterations,
                        modulePaths: modulePaths
                    )
                }
            }
            try await steps.confirm()
            if request.checkpointEvery > 0 {
                try MLXInferenceEngine.checkpoint(state, identity, to: directory)
            }
        }
        return identity
    }
}

extension CorpusAdapterRunner {
    static func prepareRows(
        split: PreparedCorpusSplit,
        markers: ThinkingMarkers,
        request: CorpusTrainRequest,
        context: ModelContext
    ) throws -> (train: [DistillRow], heldOut: [DistillRow], tooLong: Int) {
        let all = try (split.train + split.heldOut).map {
            try encodeExample($0, includeReasoning: request.corpus.includeReasoning, markers: markers, context: context)
        }
        let fits = all.map { $0.tokens.count <= request.maxSeqLen }
        let trainRows = zip(all.prefix(split.train.count), fits.prefix(split.train.count)).filter(\.1).map(\.0)
        let heldOutRows = zip(all.suffix(split.heldOut.count), fits.suffix(split.heldOut.count)).filter(\.1).map(\.0)
        guard !trainRows.isEmpty, !heldOutRows.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "train: every training or held-out example exceeds maxSeqLen \(request.maxSeqLen) tokens")
        }
        return (trainRows, heldOutRows, fits.filter { !$0 }.count)
    }

    package static func encodeExample(
        _ example: CorpusExample,
        includeReasoning: Bool,
        markers: ThinkingMarkers,
        context: ModelContext
    ) throws -> DistillRow {
        let formatted = NemotronRowMapper.formatTarget(
            reasoning: example.reasoning,
            answer: example.answer,
            includeReasoning: includeReasoning,
            markers: markers
        )
        let thinking = MLXInferenceEngine.opensThinking(formatted)
        let prompt = try MLXInferenceEngine.labPrompt(messages: example.contextMessages, context.tokenizer, thinking: thinking)
        var answer = Substring(formatted)
        if thinking, MLXInferenceEngine.tailOpensThinking(context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)),
           let opener = MLXInferenceEngine.thinkingOpeners.first(where: { answer.hasPrefix($0) }) {
            answer = answer.dropFirst(opener.count).drop(while: \.isNewline)
        }
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        let completion = context.tokenizer.encode(text: String(answer), addSpecialTokens: false) + eos
        return DistillRow(tokens: prompt + completion, promptCount: prompt.count)
    }

    static func writeProvenance(_ provenance: AdapterProvenance, to directory: URL) throws(BasaltError) {
        do {
            try withTaskCancellationShield {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(provenance)
                let file = directory.appending(component: "adapter_provenance.json")
                try data.write(to: file, options: .atomic)
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
            }
        } catch {
            throw .inferenceError("train: could not write adapter_provenance.json in \(directory.path): \(error.localizedDescription)")
        }
    }
}

extension CorpusAdapterRunner {
    private static func evaluateHeldOutBeforeNLL(
        _ heldOut: [DistillRow],
        state: inout sending AdapterState,
        steps: AdapterSteps
    ) async throws(BasaltError) -> Float {
        var total: Float = 0
        for row in heldOut {
            if steps.initialAdapter != nil {
                total += try await steps.trainedAdapter(&state) { context, _, _ in MLXInferenceEngine.nll([row], context.model) }
            } else {
                total += try await steps.read { context in MLXInferenceEngine.nll([row], context.model) }
            }
        }
        return total
    }

    private static func evaluateHeldOutAfterNLL(
        _ heldOut: [DistillRow],
        state: inout sending AdapterState,
        qat: QATTrainConfig?,
        steps: AdapterSteps
    ) async throws(BasaltError) -> Float {
        if steps.method.isCoDesignGraphAdapter {
            var total: Float = 0
            for row in heldOut {
                total += try await steps.section(&state) { context, state in
                    try CoDesignPEFTTrainer.stepThroughExternalAdapter(
                        state: &state, context: context, steps: steps
                    ) { stepCtx in
                        let loss = try CoDesignPEFTTrainer.nll([row], model: stepCtx.model, module: stepCtx.module)
                        return DistillStepOutput(loss: loss, telemetry: nil, qkClip: nil, adaLoRASensitivities: [:])
                    }.loss
                }
            }
            return total
        }
        var total: Float = 0
        for row in heldOut {
            total += try await steps.trainedAdapter(&state) { context, _, cfg in
                if let qat {
                    _ = try QATAdapterApplicator.apply(
                        to: context.model, config: qat, adapterScale: QATAdapterApplicator.scale(for: cfg))
                }
                return MLXInferenceEngine.nll([row], context.model)
            }
        }
        return total
    }
}

private struct CorpusRunLoopContext: Sendable {
    let trainRows: [DistillRow]
    let qadExamples: [QADDistillExample]?
    let request: CorpusTrainRequest
    let directory: URL
    let monitor: TrainingStabilityMonitor
    let ulmfitController: ULMFiTController?
}

extension CorpusAdapterRunner {
    private static func saveTrainedAdapter(
        _ state: inout sending AdapterState,
        steps: AdapterSteps,
        directory: URL
    ) async throws(BasaltError) {
        let spectralSave = steps.saveOptions(for: state)
        if steps.method.isCoDesignGraphAdapter {
            try await steps.section(&state) { context, state in
                guard let config = state.attachedConfiguration, let ext = state.externalCoDesignModule else {
                    throw BasaltError.invalidRequestStructure(details: "train: external CoDesign module was not initialized")
                }
                try MLXInferenceEngine.saveConfiguredAdapter(
                    config, model: context.model, externalModule: ext, spectral: spectralSave, to: directory
                )
            }
        } else {
            try await steps.trainedAdapter(&state) { context, _, configuration in
                try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: context.model, spectral: spectralSave, to: directory)
            }
        }
    }
}
