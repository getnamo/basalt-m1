import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

public struct TokenizedPreferencePair: Sendable, Equatable {
    public var promptIds: [Int]
    public var chosenIds: [Int]
    public var rejectedIds: [Int]

    public init(promptIds: [Int], chosenIds: [Int], rejectedIds: [Int]) {
        self.promptIds = promptIds
        self.chosenIds = chosenIds
        self.rejectedIds = rejectedIds
    }
}

public struct ADPOReferenceLogProbs: Sendable, Equatable {
    public var chosen: [Float]
    public var rejected: [Float]

    public init(chosen: [Float], rejected: [Float]) {
        self.chosen = chosen
        self.rejected = rejected
    }
}

public struct ADPOOptimizeOptions: Sendable, Equatable {
    public var iterations: Int
    public var learningRate: Float
    public var batchSize: Int
    public var emaDecay: Float?
    public var optimizer: TrainingOptimizerKind
    public var optimizerOptions: TrainingOptimizerOptions?
    public var stabilityTelemetryEvery: Int = 0

    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer)
        resolved.kind = optimizer
        return resolved
    }

    public init(
        iterations: Int,
        learningRate: Float,
        batchSize: Int = 4,
        emaDecay: Float? = nil,
        optimizer: TrainingOptimizerKind = .adamw,
        optimizerOptions: TrainingOptimizerOptions? = nil
    ) {
        self.iterations = iterations
        self.learningRate = learningRate
        self.batchSize = max(1, batchSize)
        self.emaDecay = emaDecay
        self.optimizer = optimizer
        self.optimizerOptions = optimizerOptions
    }
}

public struct ADPOTrainOutcome: Sendable, Equatable {
    public var losses: [Float]
    public var margins: [Float]
    public var marginBefore: Float
    public var marginAfter: Float
    public var entropyBefore: Float
    public var entropyAfter: Float
    public var sharpeningTax: Float
    public var passAtKDiversity: Float
    public var sharpeningGuardTriggered: Bool
    public var earlyStoppedStep: Int?
    public var emaApplied: Bool
    public var emaUpdates: Int
    public var stabilitySummary: TrainingStabilitySummary? = nil
}

public struct EMAWeightShadow {
    public let decay: Float
    public private(set) var updates: Int = 0
    private var shadow: [(String, MLXArray)]
    private let dtypes: [String: DType]

    public init(decay: Float, model: Module) {
        self.decay = decay
        let flat = model.trainableParameters().flattened()
        var types: [String: DType] = [:]
        var initial: [(String, MLXArray)] = []
        initial.reserveCapacity(flat.count)
        for (key, array) in flat {
            types[key] = array.dtype
            initial.append((key, array.asType(.float32) + MLXArray(Float(0))))
        }
        if !initial.isEmpty { eval(initial.map(\.1)) }
        self.shadow = initial
        self.dtypes = types
    }

    public mutating func update(from model: Module) {
        let current = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        let mu = MLXArray(decay)
        let oneMinusMu = MLXArray(1.0 - decay)
        var next: [(String, MLXArray)] = []
        next.reserveCapacity(shadow.count)
        for (key, prev) in shadow {
            guard let live = current[key] else {
                next.append((key, prev))
                continue
            }
            next.append((key, mu * prev + oneMinusMu * live.asType(.float32)))
        }
        if !next.isEmpty { eval(next.map(\.1)) }
        shadow = next
        updates += 1
    }

    public func values(for key: String) -> [Float]? {
        guard let match = shadow.first(where: { $0.0 == key })?.1 else { return nil }
        eval(match)
        return match.asArray(Float.self)
    }

    public func apply(to model: Module) {
        guard !shadow.isEmpty else { return }
        let casted: [(String, MLXArray)] = shadow.map { key, array in
            let dtype = dtypes[key] ?? .float32
            return (key, (array + MLXArray(Float(0))).asType(dtype))
        }
        eval(casted.map(\.1))
        model.update(parameters: .unflattened(casted))
        eval(model.trainableParameters().flattened().map(\.1))
        model.invalidateCompiledTraces()
    }

    public func withShadowWeights<R>(in model: Module, _ body: () throws -> R) rethrows -> R {
        let saved = ADPOTrainer.cloneTrainable(model)
        apply(to: model)
        defer { ADPOTrainer.restoreTrainable(saved, into: model) }
        return try body()
    }
}

struct ADPOSegmentMasks: Sendable {
    let chosenSum: [Float]
    let rejectedSum: [Float]
    let rejectedMean: [Float]
    let count: Int
}

struct PreparedPreferencePair: Sendable {
    let pair: TokenizedPreferencePair
    let ref: ADPOReferenceLogProbs
    let masks: ADPOSegmentMasks
}

public enum ADPOTrainer {
    static func cloneTrainable(_ model: Module) -> [(String, MLXArray)] {
        let flat = model.trainableParameters().flattened()
        let saved: [(String, MLXArray)] = flat.map { key, array in
            (key, (array + MLXArray(0, dtype: array.dtype)).asType(array.dtype))
        }
        if !saved.isEmpty { eval(saved.map(\.1)) }
        return saved
    }

    static func restoreTrainable(_ saved: [(String, MLXArray)], into model: Module) {
        guard !saved.isEmpty else { return }
        let restored: [(String, MLXArray)] = saved.map { key, array in
            (key, (array + MLXArray(0, dtype: array.dtype)).asType(array.dtype))
        }
        eval(restored.map(\.1))
        model.update(parameters: .unflattened(restored))
        QATAdapterApplicator.invalidateInferenceCache(in: model)
        eval(model.trainableParameters().flattened().map(\.1))
        model.invalidateCompiledTraces()
    }

    static func withTrainableWeights<R>(
        _ weights: [(String, MLXArray)],
        in model: Module,
        _ body: () throws -> R
    ) rethrows -> R {
        let saved = cloneTrainable(model)
        restoreTrainable(weights, into: model)
        defer { restoreTrainable(saved, into: model) }
        return try body()
    }

    public static func withReferencePolicy<R>(in model: Module, _ body: () throws -> R) rethrows -> R {
        let saved = cloneTrainable(model)
        let toggleStates: [(LoRALayer, Bool)] = model.namedModules().compactMap { _, module in
            (module as? LoRALayer).map { ($0, $0.loraEnabled) }
        }
        let zeroed: [(String, MLXArray)] = saved.compactMap { key, array in
            guard !key.hasSuffix(".m") else { return nil }
            return (key, MLXArray.zeros(array.shape, dtype: array.dtype))
        }
        if !zeroed.isEmpty {
            model.update(parameters: .unflattened(zeroed))
            eval(model.trainableParameters().flattened().map(\.1))
        }
        for (layer, _) in toggleStates { layer.loraEnabled = false }
        model.invalidateCompiledTraces()
        defer {
            restoreTrainable(saved, into: model)
            for (layer, wasEnabled) in toggleStates { layer.loraEnabled = wasEnabled }
            model.invalidateCompiledTraces()
        }
        return try body()
    }

    public static func referenceLogProbs(
        for pair: TokenizedPreferencePair,
        in model: any LanguageModel
    ) -> ADPOReferenceLogProbs {
        withReferencePolicy(in: model) {
            let cw = tokenLogProbs(model: model, promptIds: pair.promptIds, responseIds: pair.chosenIds)
            let cl = tokenLogProbs(model: model, promptIds: pair.promptIds, responseIds: pair.rejectedIds)
            eval(cw, cl)
            return ADPOReferenceLogProbs(chosen: cw.asArray(Float.self), rejected: cl.asArray(Float.self))
        }
    }

    public static func negLogSigmoid(_ u: MLXArray) -> MLXArray {
        logAddExp(MLXArray(Float(0)), -u)
    }

    public static func standardDPOLoss(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        refChosenLogProbs: MLXArray,
        refRejectedLogProbs: MLXArray,
        beta: Float
    ) -> MLXArray {
        let deltaW = chosenLogProbs.sum() - stopGradient(refChosenLogProbs).sum()
        let deltaL = rejectedLogProbs.sum() - stopGradient(refRejectedLogProbs).sum()
        return negLogSigmoid(MLXArray(beta) * (deltaW - deltaL))
    }

    public static func segmentLoss(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        refChosenLogProbs: MLXArray,
        refRejectedLogProbs: MLXArray,
        config: ADPOConfig
    ) -> (loss: MLXArray, margin: MLXArray) {
        let requested = config.objective == .dpo ? 1 : config.segments
        let cwLen = chosenLogProbs.dim(0)
        let clLen = rejectedLogProbs.dim(0)
        let (cwRanges, clRanges) = ADPOSegments.aligned(
            chosenLength: cwLen,
            rejectedLength: clLen,
            segments: requested
        )
        guard !cwRanges.isEmpty else {
            let zero = MLXArray(Float(0))
            return (zero, zero)
        }
        let (cwSum, _) = ADPOSegments.indicatorMatrices(ranges: cwRanges, length: cwLen)
        let (clSum, clMean) = ADPOSegments.indicatorMatrices(ranges: clRanges, length: clLen)
        return segmentLossWithMasks(
            chosenLogProbs: chosenLogProbs,
            rejectedLogProbs: rejectedLogProbs,
            refChosenLogProbs: refChosenLogProbs,
            refRejectedLogProbs: refRejectedLogProbs,
            masks: ADPOSegmentMasks(chosenSum: cwSum, rejectedSum: clSum, rejectedMean: clMean, count: cwRanges.count),
            config: config
        )
    }

    static func segmentLossWithMasks(
        chosenLogProbs: MLXArray,
        rejectedLogProbs: MLXArray,
        refChosenLogProbs: MLXArray,
        refRejectedLogProbs: MLXArray,
        masks: ADPOSegmentMasks,
        config: ADPOConfig
    ) -> (loss: MLXArray, margin: MLXArray) {
        let count = masks.count
        let cwLen = chosenLogProbs.dim(0)
        let clLen = rejectedLogProbs.dim(0)
        let mW = MLXArray(masks.chosenSum, [count, cwLen])
        let mL = MLXArray(masks.rejectedSum, [count, clLen])
        let refW = stopGradient(refChosenLogProbs)
        let refL = stopGradient(refRejectedLogProbs)
        let segPiW = matmul(mW, chosenLogProbs.reshaped([cwLen, 1])).reshaped([count])
        let segRefW = matmul(mW, refW.reshaped([cwLen, 1])).reshaped([count])
        let segPiL = matmul(mL, rejectedLogProbs.reshaped([clLen, 1])).reshaped([count])
        let segRefL = matmul(mL, refL.reshaped([clLen, 1])).reshaped([count])
        let deltaW = segPiW - segRefW
        let deltaL = segPiL - segRefL
        let beta = MLXArray(config.beta)
        let margins: MLXArray
        if config.objective == .cadpo {
            let meanL = MLXArray(masks.rejectedMean, [count, clLen])
            let ratio = exp(stopGradient(rejectedLogProbs - refL))
            let weights = clip(ratio, min: config.minImportanceWeight, max: Float(1.0)) * MLXArray(config.conservatism)
            let sBar = matmul(meanL, weights.reshaped([clLen, 1])).reshaped([count])
            margins = beta * deltaW - beta * sBar * deltaL
        } else {
            margins = beta * (deltaW - deltaL)
        }
        return (negLogSigmoid(margins).mean(), margins.mean())
    }
}

extension ADPOTrainer {
    public static func tokenLogProbs(
        model: any LanguageModel,
        promptIds: [Int],
        responseIds: [Int]
    ) -> MLXArray {
        let pLen = promptIds.count
        let rLen = responseIds.count
        guard pLen >= 1, rLen >= 1 else { return MLXArray([Float](), [0]) }
        let full = promptIds + responseIds
        var seq = full.dropLast().map(Int32.init)
        if seq.count < 8 { seq.append(contentsOf: repeatElement(Int32(0), count: 8 - seq.count)) }
        let inputs = MLXArray(seq).reshaped([1, seq.count])
        let logits = model(inputs, cache: nil)
        let responseLogits = logits[0..., (pLen - 1) ..< (pLen - 1 + rLen), 0...]
            .reshaped([rLen, logits.dim(-1)])
            .asType(.float32)
        let targets = MLXArray(responseIds.map(Int32.init)).reshaped([rLen, 1])
        let targetLogits = takeAlong(responseLogits, targets, axis: -1).reshaped([rLen])
        return targetLogits - logSumExp(responseLogits, axis: -1)
    }

    public static func policyEntropy(
        model: any LanguageModel,
        pairs: [TokenizedPreferencePair]
    ) -> Float {
        guard !pairs.isEmpty else { return 0 }
        let wasTraining = model.training
        model.train(false)
        defer { model.train(wasTraining) }
        let chunkSize = 128
        var total: Float = 0
        var validPairs = 0
        for pair in pairs {
            let pLen = pair.promptIds.count
            let rLen = pair.chosenIds.count
            guard pLen >= 1, rLen >= 1 else { continue }
            let full = pair.promptIds + pair.chosenIds
            let inputs = MLXArray(full.dropLast().map(Int32.init)).reshaped([1, pLen + rLen - 1])
            let logits = model(inputs, cache: nil)
            let vocab = logits.dim(-1)
            var sumEnt: Float = 0
            var offset = 0
            while offset < rLen {
                let end = min(offset + chunkSize, rLen)
                let slice = logits[0..., (pLen - 1 + offset) ..< (pLen - 1 + end), 0...]
                    .reshaped([end - offset, vocab])
                    .asType(.float32)
                let logProbs = slice - logSumExp(slice, axis: -1, keepDims: true)
                let probs = exp(logProbs)
                let safeLogProbs = maximum(logProbs, MLXArray(Float(-100.0)))
                let chunkSum = (-(probs * safeLogProbs).sum(axis: -1)).sum()
                eval(chunkSum)
                sumEnt += chunkSum.item(Float.self)
                offset = end
            }
            total += sumEnt / Float(rLen)
            validPairs += 1
        }
        return validPairs > 0 ? total / Float(validPairs) : 0
    }

    public static func measurePassAtKDiversity(
        model: any LanguageModel,
        prompts: [[Int]],
        samples: Int,
        stops: Set<Int> = []
    ) throws -> Float {
        guard samples >= 2, !prompts.isEmpty else { return 0 }
        var allSamples: [[[Int]]] = []
        for (pIndex, prompt) in prompts.prefix(4).enumerated() where !prompt.isEmpty {
            var promptDraws: [[Int]] = []
            for draw in 0 ..< samples {
                try Task.checkCancellation()
                let seed = UInt64(0x5710_0000) ^ (UInt64(pIndex) << 16) ^ UInt64(draw)
                let generated = try withRandomState(MLXRandom.RandomState(seed: seed)) {
                    let params = GenerateParameters(maxTokens: 12, temperature: 0.8, seed: seed)
                    var iterator = try TokenIterator(
                        input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                        model: model,
                        parameters: params
                    )
                    var ids: [Int] = []
                    while let token = iterator.next() {
                        ids.append(token)
                        if stops.contains(token) { break }
                    }
                    return ids
                }
                promptDraws.append(generated)
            }
            allSamples.append(promptDraws)
        }
        return ADPOMetrics.passAtKDiversity(allSamples)
    }

    static func prepare(
        _ pairs: [TokenizedPreferencePair],
        in model: any LanguageModel,
        config: ADPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) throws -> [PreparedPreferencePair] {
        let requested = config.objective == .dpo ? 1 : config.segments
        return try withReferencePolicy(in: model) {
            let logProbs = try ChunkedVarlenTrainingSupport.pairLogProbs(
                model: model,
                pairs: pairs.map { .init(promptIds: $0.promptIds, chosenIds: $0.chosenIds, rejectedIds: $0.rejectedIds) },
                plan: plan, isTraining: false
            )
            return zip(pairs, logProbs).map { pair, lp in
                eval(lp.chosen, lp.rejected)
                let ref = ADPOReferenceLogProbs(chosen: lp.chosen.asArray(Float.self), rejected: lp.rejected.asArray(Float.self))
                let (cwRanges, clRanges) = ADPOSegments.aligned(
                    chosenLength: pair.chosenIds.count, rejectedLength: pair.rejectedIds.count, segments: requested
                )
                let (cwSum, _) = ADPOSegments.indicatorMatrices(ranges: cwRanges, length: pair.chosenIds.count)
                let (clSum, clMean) = ADPOSegments.indicatorMatrices(ranges: clRanges, length: pair.rejectedIds.count)
                let masks = ADPOSegmentMasks(chosenSum: cwSum, rejectedSum: clSum, rejectedMean: clMean, count: cwRanges.count)
                return PreparedPreferencePair(pair: pair, ref: ref, masks: masks)
            }
        }
    }

    static func meanPreparedMargin(
        model: any LanguageModel,
        prepared: [PreparedPreferencePair],
        config: ADPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) throws -> Float {
        guard !prepared.isEmpty else { return 0 }
        let logProbs = try ChunkedVarlenTrainingSupport.pairLogProbs(
            model: model,
            pairs: prepared.map { .init(promptIds: $0.pair.promptIds, chosenIds: $0.pair.chosenIds, rejectedIds: $0.pair.rejectedIds) },
            plan: plan, isTraining: false
        )
        var sum: Float = 0
        for (item, lp) in zip(prepared, logProbs) {
            let (_, margin) = segmentLossWithMasks(
                chosenLogProbs: lp.chosen, rejectedLogProbs: lp.rejected,
                refChosenLogProbs: MLXArray(item.ref.chosen), refRejectedLogProbs: MLXArray(item.ref.rejected),
                masks: item.masks, config: config
            )
            eval(margin)
            sum += margin.item(Float.self)
        }
        return sum / Float(prepared.count)
    }
}

extension ADPOTrainer {
    public static func optimize(
        model: any LanguageModel,
        pairs: [TokenizedPreferencePair],
        config: ADPOConfig,
        options: ADPOOptimizeOptions,
        stops: Set<Int> = []
    ) throws -> ADPOTrainOutcome {
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: config.chunked, prefix: config.objective.rawValue)
        let prepared = try prepare(pairs, in: model, config: config, plan: chunkedPlan)
        let evalSubset = Array(pairs.prefix(min(2, pairs.count)))
        let entropyBefore = policyEntropy(model: model, pairs: evalSubset)
        let marginBefore = try meanPreparedMargin(model: model, prepared: prepared, config: config, plan: chunkedPlan)
        let effectiveEMA = options.emaDecay ?? config.emaDecay
        var resolvedOptions = options
        resolvedOptions.emaDecay = effectiveEMA
        resolvedOptions.optimizerOptions = options.effectiveOptimizerOptions
        let loop = try runSteps(model: model, prepared: prepared, evalSubset: evalSubset, entropyBefore: entropyBefore, config: config, options: resolvedOptions)
        var emaApplied = false
        if let ema = loop.ema, config.swapEMAOnFinish, ema.updates > 0 {
            ema.apply(to: model)
            emaApplied = true
        }
        let marginAfter = try meanPreparedMargin(model: model, prepared: prepared, config: config, plan: chunkedPlan)
        let entropyAfter = policyEntropy(model: model, pairs: evalSubset)
        let tax = ADPOMetrics.sharpeningTax(before: entropyBefore, after: entropyAfter)
        let diversity = try measurePassAtKDiversity(model: model, prompts: evalSubset.map(\.promptIds), samples: config.diversitySamples, stops: stops)
        return ADPOTrainOutcome(
            losses: loop.losses, margins: loop.margins, marginBefore: marginBefore, marginAfter: marginAfter,
            entropyBefore: entropyBefore, entropyAfter: entropyAfter, sharpeningTax: tax, passAtKDiversity: diversity,
            sharpeningGuardTriggered: loop.guardTriggered, earlyStoppedStep: loop.earlyStep, emaApplied: emaApplied,
            emaUpdates: loop.ema?.updates ?? 0, stabilitySummary: loop.stabilitySummary
        )
    }

    private static func batchObjective(
        model: any LanguageModel,
        batch: [PreparedPreferencePair],
        config: ADPOConfig,
        plan: ChunkedVarlenTrainingSupport.ValidatedChunkedPlan? = nil
    ) -> [MLXArray] {
        guard !batch.isEmpty else { return [MLXArray(Float(0)), MLXArray(Float(0))] }
        guard let logProbs = try? ChunkedVarlenTrainingSupport.pairLogProbs(
            model: model,
            pairs: batch.map { .init(promptIds: $0.pair.promptIds, chosenIds: $0.pair.chosenIds, rejectedIds: $0.pair.rejectedIds) },
            plan: plan, isTraining: true, chunkSize: batch.count
        ) else {
            let nan = MLXArray(Float.nan)
            return [nan, nan]
        }
        var pairLosses: [MLXArray] = []
        var pairMargins: [MLXArray] = []
        pairLosses.reserveCapacity(batch.count)
        pairMargins.reserveCapacity(batch.count)
        for (item, lp) in zip(batch, logProbs) {
            let (loss, margin) = segmentLossWithMasks(
                chosenLogProbs: lp.chosen,
                rejectedLogProbs: lp.rejected,
                refChosenLogProbs: MLXArray(item.ref.chosen),
                refRejectedLogProbs: MLXArray(item.ref.rejected),
                masks: item.masks,
                config: config
            )
            pairLosses.append(loss)
            pairMargins.append(stopGradient(margin))
        }
        return [stacked(pairLosses).mean(), stacked(pairMargins).mean()]
    }

    private static func runSteps(
        model: any LanguageModel,
        prepared: [PreparedPreferencePair],
        evalSubset: [TokenizedPreferencePair],
        entropyBefore: Float,
        config: ADPOConfig,
        options: ADPOOptimizeOptions
    ) throws -> (losses: [Float], margins: [Float], ema: EMAWeightShadow?, guardTriggered: Bool, earlyStep: Int?, stabilitySummary: TrainingStabilitySummary?) {
        let optimizer = TrainingOptimizerFactory.make(options: options.effectiveOptimizerOptions, learningRate: options.learningRate)
        if optimizer.usesQKClip { try QKClipController.validateTrainableSupport(for: model, prefix: "train") }
        let chunkedPlan = try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: config.chunked, prefix: config.objective.rawValue)
        var ema = options.emaDecay.map { EMAWeightShadow(decay: $0, model: model) }
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        eval(model as Module)
        let stepFn = valueAndGrad(model: model as Module) { _, batch in
            let (outputs, aux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                batchObjective(model: model, batch: batch, config: config, plan: chunkedPlan)
            }
            guard !outputs.isEmpty else { return outputs }
            var adjusted = outputs
            adjusted[0] = adjusted[0] + aux
            return adjusted
        }
        let monitor = TrainingStabilityMonitor(sampleEvery: options.stabilityTelemetryEvery)
        var stability = TrainingStabilityAccumulator()
        let batchCount = min(options.batchSize, prepared.count)
        var (losses, margins, guardTriggered) = ([Float](), [Float](), false)
        var earlyStep: Int?
        for step in 0 ..< options.iterations {
            try Task.checkCancellation()
            let safeWeights = cloneTrainable(model)
            let batch = (0 ..< batchCount).map { prepared[(step * batchCount + $0) % prepared.count] }
            let (values, gradients) = stepFn(model as Module, batch)
            optimizer.update(model: model as Module, gradients: gradients)
            eval(model as Module, optimizer, values)
            let (loss, margin) = (values[0].item(Float.self), values[1].item(Float.self))
            guard loss.isFinite, margin.isFinite else {
                restoreTrainable(safeWeights, into: model)
                throw BasaltError.inferenceError("train: preference optimization loss became non-finite at step \(step)")
            }
            if optimizer.usesQKClip {
                let seqs = batch.compactMap { item -> MLXArray? in
                    let ids = item.pair.promptIds + item.pair.chosenIds
                    return ids.count > 1 ? MLXArray(ids.dropLast().map(Int32.init)).reshaped([1, ids.count - 1]) : nil
                }
                QKClipController.measureAndClipSequences(model: model, sequences: seqs, options: optimizer.options)
            }
            if monitor.shouldSample(step: step) { monitor.recordStep(step: step, before: Dictionary(uniqueKeysWithValues: safeWeights), after: model.trainableParameters(), gradients: gradients, into: &stability) }
            losses.append(loss); margins.append(margin)
            let currentEntropy = policyEntropy(model: model, pairs: evalSubset)
            if ADPOMetrics.isEntropyCollapsed(before: entropyBefore, current: currentEntropy, config: config) {
                restoreTrainable(safeWeights, into: model)
                guardTriggered = true; earlyStep = step + 1; break
            }
            ema?.update(from: model)
        }
        return (losses, margins, ema, guardTriggered, earlyStep, monitor.isEnabled ? stability.finalize() : nil)
    }
}
