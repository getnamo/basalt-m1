import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

extension FullRankTrainer {
    static func runLoop(
        context: ModelContext,
        rows: [DistillRow],
        session: FullRankSession,
        progress: inout AdapterProgress,
        keepCheckpointOnExit: inout Bool,
        stepHook: (@Sendable (Int) throws -> Void)?
    ) throws -> (summary: TrainingStabilitySummary?, qkClipCurve: [QKClipStepRecord]?) {
        let monitor = TrainingStabilityMonitor(sampleEvery: session.request.stabilityTelemetryEvery ?? 0)
        var stability = TrainingStabilityAccumulator()
        var qkClipCurve: [QKClipStepRecord] = []
        while progress.step < session.request.iterations {
            if let ulmfit = session.ulmfit {
                ulmfit.prepareStep(progress.step, model: context.model, optimizer: session.optimizer, peftKeys: session.allCandidateKeys)
            }
            let stepOut = try executeStep(
                rows: rows, step: progress.step, session: session, model: context.model, monitor: monitor
            )
            if let telemetry = stepOut.telemetry { stability.record(telemetry) }
            if let qkClip = stepOut.qkClip {
                qkClipCurve.append(QKClipStepRecord(
                    step: progress.step,
                    maxLogit: qkClip.maxObservedLogit,
                    clippedLayers: qkClip.clippedLayers,
                    clippedHeads: qkClip.clippedHeads
                ))
            }
            let next = progress.advanced(by: stepOut.loss)
            guard next.losses.last?.isFinite != false else {
                keepCheckpointOnExit = false
                throw BasaltError.inferenceError("train: loss became non-finite at step \(progress.step); checkpoint discarded")
            }
            progress = next
            try stepHook?(progress.step)
            if next.checkpointDue(every: session.request.checkpointEvery, of: session.request.iterations) {
                session.ulmfit?.restorePEFTUnfrozen(model: context.model, peftKeys: session.allCandidateKeys)
                try saveCheckpoint(
                    stepProgress: next, model: context.model, optimizer: session.optimizer, to: session.directory
                )
            }
        }
        return (monitor.isEnabled ? stability.finalize() : nil, qkClipCurve.isEmpty ? nil : qkClipCurve)
    }

    static func executeStep(
        rows: [DistillRow],
        step: Int,
        session: FullRankSession,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> DistillStepOutput {
        let accumSteps = max(1, session.request.gradAccumSteps)
        if accumSteps == 1 {
            return try MLXInferenceEngine.distillStepTracked(
                rows, batch: DistillBatchSlice(index: step, size: session.request.batchSize, chunked: session.request.chunked),
                adaLoRA: AdaLoRAStepContext(), optimizer: session.optimizer, model: model, monitor: monitor
            ).0
        }
        return try executeAccumulatedStep(
            rows: rows, step: step, accumSteps: accumSteps, session: session, model: model, monitor: monitor
        )
    }

    static func exportDeltas(context: ModelContext, session: FullRankSession) throws {
        let baseWeights = try MLX.loadArrays(url: session.checkpointDir.appending(component: baseSnapshotFile))
        let deltas = buildDeltaDictionary(trainable: context.model.trainableParameters().flattened(), baseWeights: baseWeights)
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: session.directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let cfg = FullRankAdapterConfig(
                optimizer: session.request.optimizer.rawValue,
                config: session.request.effectiveOptimizerOptions.effectiveGaLoreConfig,
                trainableParamCount: session.paramCount,
                layers: session.layerIndices
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let cfgURL = session.directory.appending(component: FullRankDeltaAdapterContainer.configFile)
            let deltaURL = session.directory.appending(component: FullRankDeltaAdapterContainer.deltasFile)
            try encoder.encode(cfg).write(to: cfgURL, options: .atomic)
            try MLX.save(arrays: deltas, url: deltaURL)
            try AdapterCheckpoint.fullSync(cfgURL)
            try AdapterCheckpoint.fullSync(deltaURL)
        }
    }

    private static func buildDeltaDictionary(
        trainable: [(String, MLXArray)],
        baseWeights: [String: MLXArray]
    ) -> [String: MLXArray] {
        var deltas: [String: MLXArray] = [:]
        deltas.reserveCapacity(trainable.count)
        var batch: [MLXArray] = []
        for (key, trained) in trainable {
            guard let base = baseWeights[key] else { continue }
            let delta = (trained.asType(.float32) - base.asType(.float32)).asType(base.dtype)
            deltas[key] = delta
            batch.append(delta)
            if batch.count >= 16 {
                eval(batch)
                batch.removeAll(keepingCapacity: true)
                Memory.clearCache()
            }
        }
        if !batch.isEmpty { eval(batch) }
        return deltas
    }
}

private extension FullRankTrainer {
    struct MicroClipInput {
        let inputs: MLXArray
        let validLengths: [Int]
    }

    static func executeAccumulatedStep(
        rows: [DistillRow],
        step: Int,
        accumSteps: Int,
        session: FullRankSession,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> DistillStepOutput {
        try Task.checkCancellation()
        let usesQKClip = session.optimizer.usesQKClip
        if usesQKClip { try QKClipController.validateTrainableSupport(for: model, prefix: "train") }
        let sample = monitor.shouldSample(step: step)
        let before = sample ? TrainingStabilityMonitor.snapshotWeights(model.trainableParameters()) : [:]
        let module: Module = model
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: session.request.chunked, prefix: "train")
        let stepFn = makeAccumStepFn(model: model, sample: sample, plan: chunkedPlan)
        var accum: [String: MLXArray] = [:]
        var totalLoss: Float = 0
        var observation: TrainingStabilityMonitor.LogitObservation?
        var clipInputs: [MicroClipInput] = []
        let microSize = min(session.request.batchSize, rows.count)
        let (averaged, qkClip) = try MLXInferenceEngine.withTrainingMode(module) {
            for micro in 0 ..< accumSteps {
                try Task.checkCancellation()
                let batch = (0 ..< microSize).map { rows[((step * accumSteps + micro) * microSize + $0) % rows.count] }
                let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batch)
                if usesQKClip { clipInputs.append(MicroClipInput(inputs: inputs, validLengths: batch.map { max(0, $0.tokens.count - 1) })) }
                let (values, grads) = try microValuesAndGrads(
                    model: model, batch: batch, tensors: [inputs, targets, mask], plan: chunkedPlan, stepFn: stepFn
                )
                eval(values)
                let stepLoss = (values.count > 1 && values[0].item(Float.self).isFinite) ? values[1].item(Float.self) : values[0].item(Float.self)
                totalLoss += stepLoss
                if sample && micro == 0 && values.count > 2 { observation = .init(logits: values[2], mask: mask) }
                for (k, g) in grads.flattened() { accum[k] = accum[k].map { $0 + g } ?? g }
                eval(Array(accum.values))
            }
            let scale = 1.0 / Float(accumSteps)
            let averaged = ModuleParameters.unflattened(accum.map { ($0.key, $0.value * scale) })
            session.optimizer.update(model: module, gradients: averaged)
            eval(module, session.optimizer.innerState())
            let clipStats = usesQKClip ? applyAccumQKClip(model: model, batches: clipInputs, options: session.optimizer.options) : nil
            return (averaged, clipStats)
        }
        Memory.clearCache()
        let telemetry = sample ? TrainingStabilityMonitor.computeStepTelemetry(
            step: step, before: before, after: model.trainableParameters(), gradients: averaged, logitObservation: observation, topK: monitor.topK
        ) : nil
        return DistillStepOutput(loss: totalLoss / Float(accumSteps), telemetry: telemetry, qkClip: qkClip, adaLoRASensitivities: [:])
    }

    private static func microValuesAndGrads(
        model: any LanguageModel,
        batch: [DistillRow],
        tensors: [MLXArray],
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan?,
        stepFn: (Module, [MLXArray]) -> ([MLXArray], NestedDictionary<String, MLXArray>)
    ) throws -> ([MLXArray], NestedDictionary<String, MLXArray>) {
        guard let plan, plan.options.packVarlen else {
            return stepFn(model as Module, tensors)
        }
        let packed = try ChunkedVarlenTrainingSupport.packDistillRows(batch, isTraining: true)
        let packedStepFn = valueAndGrad(model: model as Module) { _, _ in
            let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                ChunkedVarlenTrainingSupport.prevalidatedPackedLoss(model: model, plan: plan, packed: packed, isTraining: true)
            }
            return [taskLoss + moeAux, stopGradient(taskLoss)]
        }
        return packedStepFn(model as Module, [])
    }

    static func makeAccumStepFn(
        model: any LanguageModel,
        sample: Bool,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) -> (Module, [MLXArray]) -> ([MLXArray], NestedDictionary<String, MLXArray>) {
        valueAndGrad(model: model as Module) { _, arrays in
            if let plan {
                let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                    ChunkedVarlenTrainingSupport.prevalidatedTokenLoss(
                        model: model, plan: plan, inputs: arrays[0], targets: arrays[1], mask: arrays[2], isTraining: true
                    )
                }
                return [taskLoss + moeAux, stopGradient(taskLoss)]
            }
            let ((logits, taskLoss), moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let logits = model(arrays[0], cache: nil).asType(.float32)
                let taskLoss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
                return (logits, taskLoss)
            }
            let objective = taskLoss + moeAux
            var out = [objective, stopGradient(taskLoss)]
            if sample { out.append(stopGradient(logits)) }
            return out
        }
    }

    static func applyAccumQKClip(
        model: any LanguageModel,
        batches: [MicroClipInput],
        options: TrainingOptimizerOptions
    ) -> QKClipStats {
        let layers = QKClipController.attentionLayers(of: model)
        guard !layers.isEmpty, !batches.isEmpty else { return .empty }
        let probe = QKResidualProbe()
        var combined: [MLXArray]?
        for batch in batches where batch.inputs.dim(-1) > 0 {
            probe.reset()
            _ = QKClipController.forward(model, inputs: batch.inputs, probe: probe)
            let cur = QKClipController.layerMaxLogits(
                model: model, layers: layers, inputs: batch.inputs, probe: probe, isCausal: true, validLengths: batch.validLengths
            )
            probe.reset()
            combined = combined.map { zip($0, cur).map { MLX.maximum($0, $1) } } ?? cur
        }
        guard let maxArrays = combined, !maxArrays.isEmpty else { return .empty }
        eval(maxArrays)
        return QKClipController.applyClip(
            model: model, layers: layers, layerMaxLogitArrays: maxArrays, tau: options.qkClipTau, alpha: options.qkClipAlpha
        )
    }
}
