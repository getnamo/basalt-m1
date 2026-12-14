import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

struct AdaLoRATensorPair {
    let a: MLXArray
    let b: MLXArray
    let e: MLXArray
}

struct AdaLoRABetaPair {
    let b1: Float
    let b2: Float
}

struct AdaLoRAImportanceTracker {
    struct LayerBuffers {
        var iBarA: MLXArray
        var uA: MLXArray
        var iBarB: MLXArray
        var uB: MLXArray
        var iBarE: MLXArray
        var uE: MLXArray
    }

    var layers: [String: LayerBuffers] = [:]

    init() {}

    init(restoring arrays: [String: MLXArray]) {
        let prefixes = Set(arrays.keys.compactMap { key -> String? in
            guard key.hasSuffix(".ibar_a") else { return nil }
            return String(key.dropLast(".ibar_a".count))
        })
        for path in prefixes {
            guard let ia = arrays["\(path).ibar_a"],
                  let ua = arrays["\(path).u_a"],
                  let ib = arrays["\(path).ibar_b"],
                  let ub = arrays["\(path).u_b"],
                  let ie = arrays["\(path).ibar_e"],
                  let ue = arrays["\(path).u_e"] else {
                continue
            }
            layers[path] = LayerBuffers(iBarA: ia, uA: ua, iBarB: ib, uB: ub, iBarE: ie, uE: ue)
        }
    }

    func serializedArrays() -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (path, buf) in layers {
            out["\(path).ibar_a"] = buf.iBarA
            out["\(path).u_a"] = buf.uA
            out["\(path).ibar_b"] = buf.iBarB
            out["\(path).u_b"] = buf.uB
            out["\(path).ibar_e"] = buf.iBarE
            out["\(path).u_e"] = buf.uE
        }
        return out
    }

    mutating func update(
        model: Module,
        gradients: ModuleParameters,
        beta1: Float,
        beta2: Float
    ) -> [String: [Float]] {
        let b1 = min(0.999, max(0.0, beta1.isFinite ? beta1 : 0.85))
        let b2 = min(0.999, max(0.0, beta2.isFinite ? beta2 : 0.85))
        let flatGrads = Dictionary(gradients.flattened(), uniquingKeysWith: { first, _ in first })
        var rawScores: [String: MLXArray] = [:]
        var toEval: [MLXArray] = []
        for (path, module) in model.namedModules() {
            guard let layer = module as? any AdaLoRAAdapterLayer,
                  let gA = flatGrads["\(path).lora_a"],
                  let gB = flatGrads["\(path).lora_b"],
                  let gE = flatGrads["\(path).lora_e"] else {
                continue
            }
            let updated = updatedBuffers(
                layer: layer,
                previous: layers[path],
                grads: AdaLoRATensorPair(a: gA, b: gB, e: gE),
                betas: AdaLoRABetaPair(b1: b1, b2: b2)
            )
            layers[path] = updated.buffers
            rawScores[path] = updated.score
            toEval.append(contentsOf: [
                updated.buffers.iBarA, updated.buffers.uA,
                updated.buffers.iBarB, updated.buffers.uB,
                updated.buffers.iBarE, updated.buffers.uE,
            ])
        }
        if !toEval.isEmpty { eval(toEval) }
        return AdaLoRAMath.evaluateSensitivities(rawScores)
    }

    private func updatedBuffers(
        layer: any AdaLoRAAdapterLayer,
        previous: LayerBuffers?,
        grads: AdaLoRATensorPair,
        betas: AdaLoRABetaPair
    ) -> (buffers: LayerBuffers, score: MLXArray) {
        let stepA = updateTensor(param: layer.loraA, grad: grads.a, prevMean: previous?.iBarA, prevUncert: previous?.uA, betas: (betas.b1, betas.b2))
        let stepB = updateTensor(param: layer.loraB, grad: grads.b, prevMean: previous?.iBarB, prevUncert: previous?.uB, betas: (betas.b1, betas.b2))
        let stepE = updateTensor(param: layer.loraE, grad: grads.e, prevMean: previous?.iBarE, prevUncert: previous?.uE, betas: (betas.b1, betas.b2))
        let buffers = LayerBuffers(
            iBarA: stepA.mean, uA: stepA.uncert,
            iBarB: stepB.mean, uB: stepB.uncert,
            iBarE: stepE.mean, uE: stepE.uncert
        )
        let tripletScore = (stepA.score.mean(axis: 0) + stepE.score + stepB.score.mean(axis: 1)) * layer.rankMask.asType(.float32)
        return (buffers, tripletScore)
    }

    func updateTensor(
        param: MLXArray,
        grad: MLXArray,
        prevMean: MLXArray?,
        prevUncert: MLXArray?,
        betas: (b1: Float, b2: Float)
    ) -> (mean: MLXArray, uncert: MLXArray, score: MLXArray) {
        let inst = MLX.abs(stopGradient(param).asType(.float32) * stopGradient(grad).asType(.float32))
        let prevM = prevMean ?? MLXArray.zeros(like: inst)
        let prevU = prevUncert ?? MLXArray.zeros(like: inst)
        let nextM = MLXArray(betas.b1) * prevM + MLXArray(1.0 - betas.b1) * inst
        let nextU = MLXArray(betas.b2) * prevU + MLXArray(1.0 - betas.b2) * MLX.abs(inst - nextM)
        return (nextM, nextU, nextM * nextU)
    }
}

enum AdaLoRALoopSupport {
    static func orthRegWeight(for state: AdapterState) -> Float {
        state.adaLoRA?.config.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight
    }

    static func stepSchedule(
        _ state: inout AdapterState,
        model: Module,
        gradients: ModuleParameters,
        completedStep: Int
    ) throws(BasaltError) {
        guard let schedule = state.adaLoRA else { return }
        if state.adaLoRAStats == nil {
            state.adaLoRAStats = AdaLoRAImportanceTracker()
        }
        let scores = state.adaLoRAStats!.update(
            model: model,
            gradients: gradients,
            beta1: schedule.config.importanceBeta,
            beta2: schedule.config.uncertaintyBeta
        )
        try AdaLoRAMath.advanceScheduleWithScoresIfNeeded(&state, completedStep: completedStep, scores: scores)
        if let updated = state.adaLoRA {
            AdaLoRAMath.applyMasks(updated.activeMasks, to: model)
        }
    }

    struct SFTLoopConfig {
        let iterations: Int
        let batchSize: Int
        let scheduleConfig: AdaLoRARankScheduleConfig
        let emaDecay: Float?
    }

    static func makeSFTConfig(method: AdapterMethod, request: TrainRequest, batchSize: Int) -> SFTLoopConfig {
        let scheduleConfig: AdaLoRARankScheduleConfig
        if let override = request.adaLoRASchedule {
            scheduleConfig = override
        } else if case .adalora(let initRank, let targetAvg, _) = method {
            scheduleConfig = AdaLoRARankScheduler.defaultConfig(initRank: initRank, targetAverageRank: targetAvg, totalSteps: request.iterations)
        } else {
            scheduleConfig = AdaLoRARankScheduler.defaultConfig(initRank: request.rank, targetAverageRank: max(1, request.rank / 2), totalSteps: request.iterations)
        }
        return SFTLoopConfig(iterations: request.iterations, batchSize: batchSize, scheduleConfig: scheduleConfig, emaDecay: request.emaDecay)
    }

    struct LoopRunner {
        var schedule: AdaLoRAScheduleState
        var tracker = AdaLoRAImportanceTracker()

        mutating func step(model: Module, gradients: ModuleParameters, completedStep: Int) throws {
            let scores = tracker.update(
                model: model,
                gradients: gradients,
                beta1: schedule.config.importanceBeta,
                beta2: schedule.config.uncertaintyBeta
            )
            if try schedule.stepWithAggregatedScores(completedStep: completedStep, scores: scores) {
                AdaLoRAMath.applyMasks(schedule.activeMasks, to: model)
            }
        }
    }

    static func makeRunner(
        method: AdapterMethod?,
        override: AdaLoRARankScheduleConfig?,
        model: Module,
        totalSteps: Int
    ) throws -> LoopRunner? {
        guard case .adalora(let initRank, let targetAvg, _) = method else { return nil }
        let paths = AdaLoRAMath.modulePaths(in: model)
        guard !paths.isEmpty else { return nil }
        let config = override ?? AdaLoRARankScheduler.defaultConfig(initRank: initRank, targetAverageRank: targetAvg, totalSteps: totalSteps)
        return LoopRunner(schedule: try AdaLoRAScheduleState(modulePaths: paths, config: config, totalSteps: totalSteps))
    }

    static func runAdaLoRASFTLoop(
        texts: [String],
        config: SFTLoopConfig,
        optimizer: TrainingOptimizer,
        context: ModelContext
    ) throws -> (losses: [Float], nonFiniteStep: Int?, ema: EMAWeightShadow?) {
        let rows = tokenizeTexts(texts, tokenizer: context.tokenizer)
        var runner = LoopRunner(schedule: try AdaLoRAScheduleState(
            modulePaths: AdaLoRAMath.modulePaths(in: context.model), config: config.scheduleConfig, totalSteps: config.iterations
        ))
        var ema = config.emaDecay.map { EMAWeightShadow(decay: $0, model: context.model) }
        var losses: [Float] = []
        var nonFiniteStep: Int?
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let (loss, gradients) = sftGradStep(
                rows: rows, stepIndex: step, batchSize: config.batchSize,
                orthRegWeight: config.scheduleConfig.orthRegWeight, optimizer: optimizer, model: context.model
            )
            if !loss.isFinite {
                nonFiniteStep = step
                break
            }
            try runner.step(model: context.model, gradients: gradients, completedStep: step + 1)
            losses.append(loss)
            ema?.update(from: context.model)
        }
        return (losses, nonFiniteStep, ema)
    }

    private static func tokenizeTexts(_ texts: [String], tokenizer: any Tokenizer) -> [DistillRow] {
        texts.map { text in
            let ids = tokenizer.encode(text: text, addSpecialTokens: true)
            let safeIds = ids.count >= 2 ? ids : [0, 0]
            return DistillRow(tokens: safeIds, promptCount: 1)
        }
    }

    private static func sftGradStep(
        rows: [DistillRow],
        stepIndex: Int,
        batchSize: Int,
        orthRegWeight: Float,
        optimizer: TrainingOptimizer,
        model: any LanguageModel
    ) -> (loss: Float, gradients: ModuleParameters) {
        let size = min(max(1, batchSize), max(1, rows.count))
        let batchRows = (0 ..< size).map { rows[(stepIndex * size + $0) % rows.count] }
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
        let stepFn = valueAndGrad(model: model as Module) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            let taskLoss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
            let totalLoss = taskLoss + MLXArray(orthRegWeight) * AdaLoRAMath.orthogonalityLoss(in: model)
            return [totalLoss, stopGradient(taskLoss)]
        }
        let (values, gradients) = stepFn(model as Module, [inputs, targets, mask])
        optimizer.update(model: model as Module, gradients: gradients)
        eval(model as Module, optimizer, values)
        let loss = values[0].item(Float.self).isFinite ? values[1].item(Float.self) : Float.nan
        return (loss, gradients)
    }

    static func updatedAdaLoRAScores(
        in model: Module,
        gradients: ModuleParameters,
        config: AdaLoRARankScheduleConfig?,
        tracker: AdaLoRAImportanceTracker?
    ) -> (scores: [String: [Float]], tracker: AdaLoRAImportanceTracker?) {
        let paths = AdaLoRAMath.modulePaths(in: model)
        guard !paths.isEmpty else { return ([:], tracker) }
        var next = tracker ?? AdaLoRAImportanceTracker()
        let b1 = config?.importanceBeta ?? 0.85
        let b2 = config?.uncertaintyBeta ?? 0.85
        let scores = next.update(model: model, gradients: gradients, beta1: b1, beta2: b2)
        return (scores, next)
    }
}
