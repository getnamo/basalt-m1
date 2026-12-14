import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import MLXOptimizers
import BasaltCore

extension MLXInferenceEngine {
    static func distillAdapter(
        _ train: [TrainingTask], heldOut: [TrainingTask], request: DistillRequest, directory: URL, steps: AdapterSteps
    ) async throws(BasaltError) -> DistillRun {
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "distill")
        try request.ulmfit?.validate(prefix: "distill.ulmfit")
        try request.chunked.validate(prefix: "distill")
        let (rows, layerCount) = try await steps.read { context in
            TrainingOptimizerFactory.warnIfUnscaledQuantizedLoRAPlus(
                model: context.model, learningRate: request.learningRate,
                loraPlusRatio: request.effectiveOptimizerOptions.loraPlusRatio, explicitWeightBits: request.quantizedBaseBits
            )
            return (try distillRows(train, heldOut: heldOut, maxSeqLen: request.maxSeqLen, context), loraBlocks(of: context.model).count)
        }
        let identity = AdapterProgress(request, model: steps.fingerprint, data: AdapterProgress.digest(rows.train + rows.heldOut), layerCount: layerCount)
        let (ulmfitController, optimizer) = ULMFiTController.makeSession(
            config: request.ulmfit,
            layerCount: layerCount,
            totalSteps: request.iterations,
            learningRate: request.learningRate,
            options: request.effectiveOptimizerOptions
        )
        var state = AdapterState(optimizer: optimizer)
        var progress = try await started(&state, identity, trainRows: rows.train, request: request, directory: directory, steps: steps)
        let resumedAt = request.resume ? progress.step : nil
        var before: Float = 0
        for row in rows.heldOut { before += try await steps.read { context in nll([row], context.model) } }
        let monitor = TrainingStabilityMonitor(sampleEvery: request.stabilityTelemetryEvery ?? 0)
        var stability = TrainingStabilityAccumulator()
        var qkClipCurve: [QKClipStepRecord] = []
        let stepContext = DistillIterationContext(rows: rows.train, batchSize: request.batchSize, ulmfitController: ulmfitController, monitor: monitor, chunked: request.chunked)
        while progress.step < request.iterations {
            let (next, stepTelemetry, qkClip) = try await distillIterationStep(
                state: &state,
                progress: progress,
                steps: steps,
                context: stepContext
            )
            if let stepTelemetry { stability.record(stepTelemetry) }
            if let qkClip {
                qkClipCurve.append(QKClipStepRecord(step: progress.step, maxLogit: qkClip.maxObservedLogit, clippedLayers: qkClip.clippedLayers, clippedHeads: qkClip.clippedHeads))
            }
            try await steps.confirm()
            guard next.losses.last?.isFinite != false else {
                AdapterCheckpoint.discard(in: directory)
                throw .inferenceError("distill: the loss became non-finite at step \(progress.step); the checkpoint was discarded, since a resume would replay the same batch, and no adapter was saved")
            }
            if next.checkpointDue(every: request.checkpointEvery, of: request.iterations) { try checkpoint(state, next, to: directory) }
            progress = next
        }
        var after: Float = 0
        for row in rows.heldOut { after += try await steps.trainedAdapter(&state) { context, _, _ in nll([row], context.model) } }
        let spectralSave = steps.saveOptions(for: state)
        try await steps.trainedAdapter(&state) { context, _, configuration in
            try saveConfiguredAdapter(configuration, model: context.model, spectral: spectralSave, to: directory)
        }
        AdapterCheckpoint.discard(in: directory)
        let count = Float(rows.heldOut.count)
        let summary = monitor.isEnabled ? stability.finalize() : nil
        return DistillRun(losses: reported(progress.losses), nllBefore: before / count, nllAfter: after / count, tooLong: rows.tooLong, resumedAt: resumedAt, stabilitySummary: summary, qkClipCurve: qkClipCurve.isEmpty ? nil : qkClipCurve)
    }

    static func started(
        _ state: inout sending AdapterState,
        _ identity: AdapterProgress,
        trainRows: [DistillRow],
        request: DistillRequest,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> AdapterProgress {
        if request.resume {
            let progress = try AdapterCheckpoint.progress(in: directory, as: identity, iterations: request.iterations)
            try await steps.section(&state) { context, state in try steps.restore(&state, from: directory, context: context) }
            if progress.adaLoRAConfig != nil && state.adaLoRA == nil {
                throw .invalidRequestStructure(details: "distill: checkpoint is missing \(AdapterCheckpoint.adaLoRAFile)")
            }
            return progress
        }
        let needsAdaLoRA: Bool = if case .adalora = steps.method { true } else { false }
        let needsSpectral = steps.adapterInit != .standard
        if request.checkpointEvery > 0 || needsAdaLoRA || needsSpectral {
            try await steps.section(&state) { context, state in
                let calSeqs = try AdapterSteps.calibrationSequences(
                    rows: trainRows,
                    initMethod: steps.adapterInit,
                    options: steps.spectralOptions,
                    context: context
                )
                try steps.prepareSpectralInit(&state, context: context, calibrationSequences: calSeqs)
                let modulePaths = try steps.withAdapter(&state, context: context) { context, _, _ in
                    AdaLoRAMath.modulePaths(in: context.model)
                }
                try AdaLoRAMath.initializeScheduleIfNeeded(
                    &state,
                    method: steps.method,
                    scheduleOverride: request.adaLoRASchedule,
                    totalSteps: request.iterations,
                    modulePaths: modulePaths
                )
            }
            try await steps.confirm()
            if request.checkpointEvery > 0 {
                try checkpoint(state, identity, to: directory)
            }
        }
        return identity
    }

    static func checkpoint(_ state: AdapterState, _ progress: AdapterProgress, to directory: URL) throws(BasaltError) {
        do {
            try AdapterCheckpoint.write(state, progress, to: directory)
        } catch {
            throw .inferenceError("distill: the checkpoint in \(directory.path) could not be written: \(briefly(error))")
        }
    }

    static func distillRows(
        _ train: [TrainingTask], heldOut: [TrainingTask], maxSeqLen: Int, _ context: ModelContext
    ) throws -> (train: [DistillRow], heldOut: [DistillRow], tooLong: Int) {
        let all = try (train + heldOut).map { try distillRow($0, context) }
        let fits = all.map { $0.tokens.count <= maxSeqLen }
        let trainRows = zip(all.prefix(train.count), fits.prefix(train.count)).filter(\.1).map(\.0)
        let heldOutRows = zip(all.suffix(heldOut.count), fits.suffix(heldOut.count)).filter(\.1).map(\.0)
        guard !trainRows.isEmpty, !heldOutRows.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "distill: every training or held-out example is longer than maxSeqLen \(maxSeqLen) tokens")
        }
        return (trainRows, heldOutRows, fits.filter { !$0 }.count)
    }
}

extension MLXInferenceEngine {
    static func saveAdapter(_ configuration: LoRAConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            try LoRATrain.saveLoRAWeights(model: model, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    static func distillRow(_ pair: TrainingTask, _ context: ModelContext) throws -> DistillRow {
        let thinking = opensThinking(pair.answer)
        let prompt = try labPrompt(pair.prompt, context, thinking: thinking)
        var answer = Substring(pair.answer)
        if thinking, tailOpensThinking(context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)),
           let opener = thinkingOpeners.first(where: { answer.hasPrefix($0) }) {
            answer = answer.dropFirst(opener.count).drop(while: \.isNewline)
        }
        let completion = context.tokenizer.encode(text: String(answer), addSpecialTokens: false) + [context.tokenizer.eosTokenId].compactMap { $0 }
        return DistillRow(tokens: prompt + completion, promptCount: prompt.count)
    }

    static func distillBatch(_ rows: [DistillRow]) -> (inputs: MLXArray, targets: MLXArray, mask: MLXArray) {
        let width = (rows.map(\.tokens.count).max() ?? 1) - 1
        var inputs = [Int32](), targets = [Int32](), mask = [Float]()
        for row in rows {
            for position in 0 ..< width {
                let inside = position + 1 < row.tokens.count
                inputs.append(Int32(inside ? row.tokens[position] : 0))
                targets.append(Int32(inside ? row.tokens[position + 1] : 0))
                mask.append(inside && position + 1 >= row.promptCount ? 1 : 0)
            }
        }
        let shape = [rows.count, width]
        return (MLXArray(inputs).reshaped(shape), MLXArray(targets).reshaped(shape), MLXArray(mask).reshaped(shape))
    }

    static func maskedLoss(_ model: any LanguageModel, _ inputs: MLXArray, _ targets: MLXArray, _ mask: MLXArray) -> MLXArray {
        let logits = model(inputs, cache: nil).asType(.float32)
        return (crossEntropy(logits: logits, targets: targets, reduction: .none) * mask).sum() / maximum(mask.sum(), 1)
    }

    static func nll(_ rows: [DistillRow], _ model: any LanguageModel) -> Float {
        let total = rows.reduce(Float(0)) { sum, row in
            let (inputs, targets, mask) = distillBatch([row])
            return sum + maskedLoss(model, inputs, targets, mask).item(Float.self)
        }
        return total / Float(rows.count)
    }
}

struct DistillStepOutput {
    let loss: Float
    let telemetry: TrainingStepTelemetry?
    let qkClip: QKClipStats?
    let adaLoRASensitivities: [String: [Float]]
}

struct DistillBatchSlice {
    let index: Int
    let size: Int
    var chunked: ChunkedTrainingOptions = .disabled
}

struct AdaLoRAStepContext {
    var config: AdaLoRARankScheduleConfig? = nil
    var tracker: AdaLoRAImportanceTracker? = nil
}

extension MLXInferenceEngine {
    static func withTrainingMode<R>(_ model: Module, _ body: () throws -> R) rethrows -> R {
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        return try body()
    }

    static func distillStep(_ rows: [DistillRow], index: Int, batchSize: Int, optimizer: TrainingOptimizer, model: any LanguageModel) throws -> Float {
        try distillStepMonitored(rows, index: index, batchSize: batchSize, optimizer: optimizer, model: model, monitor: TrainingStabilityMonitor()).loss
    }

    static func distillStepMonitored(
        _ rows: [DistillRow], index: Int, batchSize: Int, optimizer: TrainingOptimizer, model: any LanguageModel, monitor: TrainingStabilityMonitor
    ) throws -> DistillStepOutput {
        try distillStepTracked(
            rows,
            batch: DistillBatchSlice(index: index, size: batchSize),
            adaLoRA: AdaLoRAStepContext(),
            optimizer: optimizer,
            model: model,
            monitor: monitor
        ).0
    }

    static func distillStepTracked(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> (DistillStepOutput, AdaLoRAImportanceTracker?) {
        try DistillAdaLoRAStepRunner.run(
            rows,
            batch: batch,
            adaLoRA: adaLoRA,
            optimizer: optimizer,
            model: model,
            monitor: monitor
        )
    }
}

private enum DistillAdaLoRAStepRunner {
    private static func verifiedStepLoss(_ values: [MLXArray]) throws(BasaltError) -> Float {
        guard values.count >= 2 else {
            throw .inferenceError("train: forward/backward step produced no loss values")
        }
        return values[0].item(Float.self).isFinite ? values[1].item(Float.self) : Float.nan
    }

    fileprivate struct ChunkedStepRegularization {
        let isAdaLoRA: Bool
        let orthWeight: Float
        let isDiffPruning: Bool
    }

    static func run(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> (DistillStepOutput, AdaLoRAImportanceTracker?) {
        try Task.checkCancellation()
        let sample = monitor.shouldSample(step: batch.index)
        let before = sample ? TrainingStabilityMonitor.snapshotWeights(model.trainableParameters()) : [:]
        let isAdaLoRA = !AdaLoRAMath.modulePaths(in: model).isEmpty
        if optimizer.usesQKClip {
            let (loss, qkClip, sens, nextTracker) = try runQKClip(
                rows, batch: batch, adaLoRA: adaLoRA, optimizer: optimizer, model: model, isAdaLoRA: isAdaLoRA
            )
            let telemetry = sample ? TrainingStabilityMonitor.computeStepTelemetry(step: batch.index, before: before, after: model.trainableParameters(), topK: monitor.topK) : nil
            return (DistillStepOutput(loss: loss, telemetry: telemetry, qkClip: qkClip, adaLoRASensitivities: sens), nextTracker)
        }
        let reg = ChunkedStepRegularization(
            isAdaLoRA: isAdaLoRA,
            orthWeight: adaLoRA.config?.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight,
            isDiffPruning: DiffPruningMath.hasLayers(in: model)
        )
        let (values, gradients, obsMask) = try executeUnclippedStep(
            rows: rows, batch: batch, sample: sample, reg: reg, optimizer: optimizer, model: model
        )
        let (sensitivities, nextTracker) = AdaLoRALoopSupport.updatedAdaLoRAScores(
            in: model, gradients: gradients, config: adaLoRA.config, tracker: adaLoRA.tracker
        )
        let telemetry = sample
            ? TrainingStabilityMonitor.computeStepTelemetry(
                step: batch.index, before: before, after: model.trainableParameters(), gradients: gradients,
                logitObservation: (values.count > 2 && obsMask != nil) ? .init(logits: values[2], mask: obsMask!) : nil, topK: monitor.topK
            )
            : nil
        return (DistillStepOutput(loss: try verifiedStepLoss(values), telemetry: telemetry, qkClip: nil, adaLoRASensitivities: sensitivities), nextTracker)
    }

    private static func executeUnclippedStep(
        rows: [DistillRow],
        batch: DistillBatchSlice,
        sample: Bool,
        reg: ChunkedStepRegularization,
        optimizer: TrainingOptimizer,
        model: any LanguageModel
    ) throws -> ([MLXArray], NestedDictionary<String, MLXArray>, MLXArray?) {
        let size = min(batch.size, rows.count)
        let batchRows = (0 ..< size).map { rows[(batch.index * size + $0) % rows.count] }
        if let plan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: batch.chunked, prefix: "train") {
            let (values, grads) = try runChunkedStep(batchRows: batchRows, plan: plan, reg: reg, optimizer: optimizer, model: model)
            return (values, grads, nil)
        }
        let step = makeStepFn(model: model, sample: sample, isAdaLoRA: reg.isAdaLoRA, orthWeight: reg.orthWeight, isDiffPruning: reg.isDiffPruning)
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
        let (values, grads) = MLXInferenceEngine.withTrainingMode(model as Module) {
            let (v, g) = step(model as Module, [inputs, targets, mask])
            optimizer.update(model: model as Module, gradients: g)
            eval(model as Module, optimizer, v)
            return (v, g)
        }
        return (values, grads, mask)
    }

    private static func makeStepFn(
        model: any LanguageModel,
        sample: Bool,
        isAdaLoRA: Bool,
        orthWeight: Float,
        isDiffPruning: Bool
    ) -> (Module, [MLXArray]) -> ([MLXArray], NestedDictionary<String, MLXArray>) {
        valueAndGrad(model: model as Module) { _, arrays in
            let ((logits, taskLoss), moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let logits = model(arrays[0], cache: nil).asType(.float32)
                let taskLoss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
                return (logits, taskLoss)
            }
            let baseObjective = Self.regularizedObjective(
                taskLoss: taskLoss,
                model: model as Module,
                isAdaLoRA: isAdaLoRA,
                orthRegWeight: orthWeight,
                isDiffPruning: isDiffPruning
            )
            let objective = baseObjective + moeAux
            var out = [objective, stopGradient(taskLoss)]
            if sample { out.append(stopGradient(logits)) }
            return out
        }
    }

    private static func regularizedObjective(
        taskLoss: MLXArray,
        model: Module,
        isAdaLoRA: Bool,
        orthRegWeight: Float,
        isDiffPruning: Bool
    ) -> MLXArray {
        var objective = taskLoss
        if isAdaLoRA {
            objective = objective + MLXArray(orthRegWeight) * AdaLoRAMath.orthogonalityLoss(in: model)
        }
        if isDiffPruning {
            objective = objective + DiffPruningMath.l0Loss(in: model)
        }
        return objective
    }

    private struct QKClipStepSpec {
        let probe: QKResidualProbe
        let layers: [QKAttentionLayer]
        let validLengths: [Int]
        let isAdaLoRA: Bool
        let orthWeight: Float
        let isDiffPruning: Bool
    }

    private static func makeQKClipStepFn(
        model: any LanguageModel,
        spec: QKClipStepSpec
    ) -> (Module, [MLXArray]) -> ([MLXArray], NestedDictionary<String, MLXArray>) {
        valueAndGrad(model: model as Module) { _, arrays in
            spec.probe.reset()
            let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let logits = QKClipController.forward(model, inputs: arrays[0], probe: spec.probe).asType(.float32)
                return (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
            }
            let baseObjective = Self.regularizedObjective(
                taskLoss: taskLoss,
                model: model as Module,
                isAdaLoRA: spec.isAdaLoRA,
                orthRegWeight: spec.orthWeight,
                isDiffPruning: spec.isDiffPruning
            )
            let objective = baseObjective + moeAux
            let maxLogits = QKClipController.layerMaxLogits(
                model: model, layers: spec.layers, inputs: arrays[0], probe: spec.probe, isCausal: true, validLengths: spec.validLengths
            )
            spec.probe.reset()
            return [objective, stopGradient(taskLoss)] + maxLogits
        }
    }
}

private extension DistillAdaLoRAStepRunner {
    static func runQKClip(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        isAdaLoRA: Bool
    ) throws -> (loss: Float, qkClip: QKClipStats, sensitivities: [String: [Float]], tracker: AdaLoRAImportanceTracker?) {
        try QKClipController.validateTrainableSupport(for: model, prefix: "train")
        let isDiffPruning = DiffPruningMath.hasLayers(in: model)
        let layers = QKClipController.attentionLayers(of: model)
        let size = min(batch.size, rows.count)
        let batchRows = (0 ..< size).map { rows[(batch.index * size + $0) % rows.count] }
        let orthWeight = adaLoRA.config?.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight
        let values: [MLXArray]
        let gradients: NestedDictionary<String, MLXArray>
        let stats: QKClipStats
        if let plan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: batch.chunked, prefix: "train") {
            let reg = ChunkedStepRegularization(isAdaLoRA: isAdaLoRA, orthWeight: orthWeight, isDiffPruning: isDiffPruning)
            (values, gradients) = try runChunkedStep(batchRows: batchRows, plan: plan, reg: reg, optimizer: optimizer, model: model)
            let seqs = batchRows.compactMap { row -> MLXArray? in
                row.tokens.count > 1 ? MLXArray(row.tokens.dropLast().map(Int32.init)).reshaped([1, row.tokens.count - 1]) : nil
            }
            stats = MLXInferenceEngine.withTrainingMode(model as Module) {
                QKClipController.measureAndClipSequences(model: model, sequences: seqs, options: optimizer.options)
            }
        } else {
            let probe = QKResidualProbe()
            let lengths = batchRows.map { max(0, $0.tokens.count - 1) }
            let step = makeQKClipStepFn(
                model: model,
                spec: QKClipStepSpec(
                    probe: probe, layers: layers, validLengths: lengths,
                    isAdaLoRA: isAdaLoRA, orthWeight: orthWeight, isDiffPruning: isDiffPruning
                )
            )
            let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
            (values, gradients) = MLXInferenceEngine.withTrainingMode(model as Module) {
                let (v, g) = step(model as Module, [inputs, targets, mask])
                optimizer.update(model: model as Module, gradients: g)
                eval(model as Module, optimizer, v)
                return (v, g)
            }
            stats = QKClipController.applyClip(
                model: model, layers: layers, layerMaxLogitArrays: Array(values.dropFirst(2)),
                tau: optimizer.options.qkClipTau, alpha: optimizer.options.qkClipAlpha
            )
        }
        let reportedLoss = try verifiedStepLoss(values)
        let (sensitivities, nextTracker) = AdaLoRALoopSupport.updatedAdaLoRAScores(
            in: model, gradients: gradients, config: adaLoRA.config, tracker: adaLoRA.tracker
        )
        BasaltLogger(module: "MuonClip").info(
            "step=\(batch.index) maxLogit=\(String(format: "%.3f", stats.maxObservedLogit)) tau=\(optimizer.options.qkClipTau) clippedLayers=\(stats.clippedLayers) clippedHeads=\(stats.clippedHeads)"
        )
        return (reportedLoss, stats, sensitivities, nextTracker)
    }

    static func runChunkedStep(
        batchRows: [DistillRow],
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan,
        reg: ChunkedStepRegularization,
        optimizer: TrainingOptimizer,
        model: any LanguageModel
    ) throws -> ([MLXArray], NestedDictionary<String, MLXArray>) {
        if plan.options.packVarlen {
            let packed = try ChunkedVarlenTrainingSupport.packDistillRows(batchRows, isTraining: true)
            let stepFn = valueAndGrad(model: model as Module) { _, _ in
                let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                    ChunkedVarlenTrainingSupport.prevalidatedPackedLoss(model: model, plan: plan, packed: packed, isTraining: true)
                }
                let baseObjective = Self.regularizedObjective(
                    taskLoss: taskLoss, model: model as Module, isAdaLoRA: reg.isAdaLoRA, orthRegWeight: reg.orthWeight, isDiffPruning: reg.isDiffPruning
                )
                return [baseObjective + moeAux, stopGradient(taskLoss)]
            }
            return MLXInferenceEngine.withTrainingMode(model as Module) {
                let (v, g) = stepFn(model as Module, [])
                optimizer.update(model: model as Module, gradients: g)
                eval(model as Module, optimizer, v)
                return (v, g)
            }
        }
        let stepFn = valueAndGrad(model: model as Module) { _, arrays in
            let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                ChunkedVarlenTrainingSupport.prevalidatedTokenLoss(model: model, plan: plan, inputs: arrays[0], targets: arrays[1], mask: arrays[2], isTraining: true)
            }
            let baseObjective = Self.regularizedObjective(
                taskLoss: taskLoss, model: model as Module, isAdaLoRA: reg.isAdaLoRA, orthRegWeight: reg.orthWeight, isDiffPruning: reg.isDiffPruning
            )
            return [baseObjective + moeAux, stopGradient(taskLoss)]
        }
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
        return MLXInferenceEngine.withTrainingMode(model as Module) {
            let (v, g) = stepFn(model as Module, [inputs, targets, mask])
            optimizer.update(model: model as Module, gradients: g)
            eval(model as Module, optimizer, v)
            return (v, g)
        }
    }
}

private struct DistillIterationContext: Sendable {
    let rows: [DistillRow]
    let batchSize: Int
    let ulmfitController: ULMFiTController?
    let monitor: TrainingStabilityMonitor
    let chunked: ChunkedTrainingOptions
}

extension MLXInferenceEngine {
    fileprivate static func distillIterationStep(
        state: inout sending AdapterState,
        progress: AdapterProgress,
        steps: AdapterSteps,
        context stepContext: DistillIterationContext
    ) async throws(BasaltError) -> (AdapterProgress, TrainingStepTelemetry?, QKClipStats?) {
        try await steps.section(&state) { context, state in
            let adaLoRA = AdaLoRAStepContext(config: state.adaLoRA?.config, tracker: state.adaLoRAStats)
            let (stepOut, nextTracker) = try steps.withAdapter(&state, context: context) { context, optimizer, _ in
                let peftKeys = Set(context.model.trainableParameters().flattened().map(\.0))
                stepContext.ulmfitController?.prepareStep(progress.step, model: context.model, optimizer: optimizer, peftKeys: peftKeys)
                defer { stepContext.ulmfitController?.restorePEFTUnfrozen(model: context.model, peftKeys: peftKeys) }
                return try distillStepTracked(
                    stepContext.rows,
                    batch: DistillBatchSlice(index: progress.step, size: stepContext.batchSize, chunked: stepContext.chunked),
                    adaLoRA: adaLoRA, optimizer: optimizer, model: context.model, monitor: stepContext.monitor
                )
            }
            state.adaLoRAStats = nextTracker
            try AdaLoRAMath.advanceScheduleWithScoresIfNeeded(&state, completedStep: progress.step + 1, scores: stepOut.adaLoRASensitivities)
            return (progress.advanced(by: stepOut.loss), stepOut.telemetry, stepOut.qkClip)
        }
    }
}
