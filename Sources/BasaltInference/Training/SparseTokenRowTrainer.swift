import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

public enum SparseTokenRowScope: String, Sendable, Equatable, Codable {
    case both
    case embedOnly
    case headOnly
}

public struct SparseMarginLossConfig: Sendable, Equatable, Codable {
    public let weight: Float
    public let beta: Float

    public init(weight: Float = 1.0, beta: Float = 1.0) {
        self.weight = weight
        self.beta = beta
    }

    public func validate() throws(BasaltError) {
        guard weight.isFinite, weight >= 0 else {
            throw .invalidRequestStructure(details: "sparse margin weight must be non-negative and finite")
        }
        guard beta.isFinite, beta > 0 else {
            throw .invalidRequestStructure(details: "sparse margin beta must be positive and finite")
        }
    }
}

public struct SparseTokenRowTrainConfig: Sendable, Equatable, Codable {
    public static let defaultLearningRate: Float = 8e-4

    public let learningRate: Float
    public let weightDecay: Float
    public let iterations: Int
    public let maxRowGradNorm: Float
    public let maxRowDeltaNorm: Float?
    public let margin: SparseMarginLossConfig?

    public init(
        learningRate: Float = defaultLearningRate,
        weightDecay: Float = 0,
        iterations: Int = 50,
        maxRowGradNorm: Float = 1.0,
        maxRowDeltaNorm: Float? = nil,
        margin: SparseMarginLossConfig? = nil
    ) {
        self.learningRate = learningRate
        self.weightDecay = weightDecay
        self.iterations = iterations
        self.maxRowGradNorm = maxRowGradNorm
        self.maxRowDeltaNorm = maxRowDeltaNorm
        self.margin = margin
    }

    public func validate() throws(BasaltError) {
        guard learningRate.isFinite, learningRate > 0 else {
            throw .invalidRequestStructure(details: "sparse learningRate must be positive and finite")
        }
        guard weightDecay.isFinite, weightDecay >= 0 else {
            throw .invalidRequestStructure(details: "sparse weightDecay must be non-negative and finite")
        }
        guard iterations > 0 else {
            throw .invalidRequestStructure(details: "sparse iterations must be positive")
        }
        guard maxRowGradNorm.isFinite, maxRowGradNorm > 0 else {
            throw .invalidRequestStructure(details: "sparse maxRowGradNorm must be positive and finite")
        }
        if let maxRowDeltaNorm {
            guard maxRowDeltaNorm.isFinite, maxRowDeltaNorm > 0 else {
                throw .invalidRequestStructure(details: "sparse maxRowDeltaNorm must be positive and finite")
            }
        }
        if let margin {
            try margin.validate()
        }
    }
}

public struct SparseMarginPair: Sendable, Equatable, Codable {
    public let sampleIndex: Int
    public let preferredTokenId: Int
    public let rejectedTokenId: Int

    public init(sampleIndex: Int, preferredTokenId: Int, rejectedTokenId: Int) {
        self.sampleIndex = sampleIndex
        self.preferredTokenId = preferredTokenId
        self.rejectedTokenId = rejectedTokenId
    }
}

public struct SparseHeadTrainResult: Sendable, Equatable {
    public let deltas: VocabSparseDeltaSet
    public let initialLoss: Float
    public let finalLoss: Float
    public let losses: [Float]
    public let initialMeanMargin: Float?
    public let finalMeanMargin: Float?
}

public struct SparseResidentTrainResult: Sendable, Equatable {
    public let deltas: VocabSparseDeltaSet
    public let attachment: SparseTokenRowAttachment
    public let trainableElements: Int
    public let initialLoss: Float
    public let finalLoss: Float
    public let losses: [Float]
}

public enum SparseTokenRowTrainer {
    public static func trainHeadOnly(
        hidden: MLXArray,
        targetTokenIds: [Int],
        activeTokenIds: [Int],
        baseHeadWeight: MLXArray,
        marginPairs: [SparseMarginPair] = [],
        config: SparseTokenRowTrainConfig = SparseTokenRowTrainConfig()
    ) throws(BasaltError) -> SparseHeadTrainResult {
        guard hidden.ndim == 2, baseHeadWeight.ndim == 2 else {
            throw .invalidRequestStructure(details: "head-only training requires 2D hidden [N, d] and baseHeadWeight [V, d]")
        }
        guard baseHeadWeight.dim(1) == hidden.dim(1) else {
            throw .invalidRequestStructure(
                details: "baseHeadWeight hidden dim \(baseHeadWeight.dim(1)) does not match hidden dim \(hidden.dim(1))"
            )
        }
        let baseLogits = matmul(hidden.asType(.float32), baseHeadWeight.asType(.float32).transposed())
        eval(baseLogits)
        return try trainHeadOnly(
            hidden: hidden,
            targetTokenIds: targetTokenIds,
            activeTokenIds: activeTokenIds,
            baseLogits: baseLogits,
            marginPairs: marginPairs,
            config: config
        )
    }

    public static func trainHeadOnly(
        hidden: MLXArray,
        targetTokenIds: [Int],
        activeTokenIds: [Int],
        baseLogits: MLXArray,
        marginPairs: [SparseMarginPair] = [],
        config: SparseTokenRowTrainConfig = SparseTokenRowTrainConfig()
    ) throws(BasaltError) -> SparseHeadTrainResult {
        try config.validate()
        let (sampleCount, hiddenSize, vocabSize) = try validateHeadInputs(
            hidden: hidden, baseLogits: baseLogits, targetTokenIds: targetTokenIds
        )
        let plan = try SparseTokenRowPlan(vocabSize: vocabSize, hiddenSize: hiddenSize, tokenIds: activeTokenIds)
        let hiddenF32 = hidden.asType(.float32)
        let baseF32 = baseLogits.asType(.float32)
        let targets = MLXArray(targetTokenIds.map(Int32.init))
        let margins = try prepareMargins(marginPairs, sampleCount: sampleCount, vocabSize: vocabSize, baseLogits: baseF32)

        let head = SparseTokenRowHeadDeltaModule(plan: plan)
        let initialEval = try evaluateHead(head: head, baseLogits: baseF32, hidden: hiddenF32, targets: targets, margins: margins, config: config)
        let losses = try runHeadSteps(head: head, baseLogits: baseF32, hidden: hiddenF32, targets: targets, margins: margins, config: config)
        let finalEval = try evaluateHead(head: head, baseLogits: baseF32, hidden: hiddenF32, targets: targets, margins: margins, config: config)

        let deltas = VocabSparseDeltaSet(
            tokenIds: plan.activeTokenIds,
            hiddenSize: plan.hiddenSize,
            embedDeltas: nil,
            headDeltas: SparseTokenRowOps.extractRows(head.deltaHead)
        )
        try deltas.validate(vocabSize: vocabSize)
        return SparseHeadTrainResult(
            deltas: deltas,
            initialLoss: initialEval.loss,
            finalLoss: finalEval.loss,
            losses: losses,
            initialMeanMargin: initialEval.meanMargin,
            finalMeanMargin: finalEval.meanMargin
        )
    }

    public static func trainResident(
        model: any LanguageModel,
        sequences: [[Int]],
        activeTokenIds: [Int],
        config: SparseTokenRowTrainConfig = SparseTokenRowTrainConfig(),
        scope: SparseTokenRowScope = .both,
        revertAfter: Bool = false
    ) throws(BasaltError) -> SparseResidentTrainResult {
        try config.validate()
        guard !sequences.isEmpty else {
            throw .invalidRequestStructure(details: "resident sparse training requires at least one token sequence")
        }
        for (index, seq) in sequences.enumerated() where seq.count < 2 {
            throw .invalidRequestStructure(details: "sequence[\(index)] must contain at least 2 tokens")
        }
        let attachment = try SparseTokenRowAdapter.attach(
            to: model,
            tokenIds: activeTokenIds,
            trainEmbed: scope != .headOnly,
            trainHead: scope != .embedOnly
        )
        var succeeded = false
        defer { if revertAfter || !succeeded { _ = SparseTokenRowAdapter.revert(in: model) } }

        let result = try trainAttachedResident(
            model: model,
            attachment: attachment,
            sequences: sequences,
            config: config
        )
        succeeded = true
        return result
    }

    public static func trainAttachedResident(
        model: any LanguageModel,
        attachment: SparseTokenRowAttachment,
        sequences: [[Int]],
        config: SparseTokenRowTrainConfig = SparseTokenRowTrainConfig()
    ) throws(BasaltError) -> SparseResidentTrainResult {
        try config.validate()
        guard !sequences.isEmpty else {
            throw .invalidRequestStructure(details: "resident sparse training requires at least one token sequence")
        }
        for (index, seq) in sequences.enumerated() where seq.count < 2 {
            throw .invalidRequestStructure(details: "sequence[\(index)] must contain at least 2 tokens")
        }
        try SparseTokenRowAdapter.validateAttachment(attachment, in: model)
        let prepared = try prepareSequences(sequences, vocabSize: attachment.plan.vocabSize)
        let trainableElements = SparseTokenRowAdapter.trainableParameterCount(in: model)
        let initialLoss = try meanBatchLoss(model: model, prepared: prepared)
        let losses = try runResidentSteps(model: model, prepared: prepared, config: config)
        let finalLoss = try meanBatchLoss(model: model, prepared: prepared)
        let deltas = try SparseTokenRowAdapter.extractDeltas(from: model, attachment: attachment)
        return SparseResidentTrainResult(
            deltas: deltas,
            attachment: attachment,
            trainableElements: trainableElements,
            initialLoss: initialLoss,
            finalLoss: finalLoss,
            losses: losses
        )
    }
}

private struct PreparedMargins {
    let count: Int
    let sampleIndices: MLXArray
    let preferred: MLXArray
    let rejected: MLXArray
    let refDiff: MLXArray
}

private struct PreparedSequence {
    let inputs: MLXArray
    let targets: MLXArray
}

extension SparseTokenRowTrainer {
    private static func validateHeadInputs(
        hidden: MLXArray,
        baseLogits: MLXArray,
        targetTokenIds: [Int]
    ) throws(BasaltError) -> (sampleCount: Int, hiddenSize: Int, vocabSize: Int) {
        guard hidden.ndim == 2, baseLogits.ndim == 2 else {
            throw .invalidRequestStructure(details: "head-only training requires 2D hidden [N, d] and baseLogits [N, V]")
        }
        let sampleCount = hidden.dim(0)
        let hiddenSize = hidden.dim(1)
        let vocabSize = baseLogits.dim(1)
        guard sampleCount > 0, hiddenSize > 0, vocabSize > 0 else {
            throw .invalidRequestStructure(details: "head-only training inputs must be non-empty")
        }
        guard baseLogits.dim(0) == sampleCount, targetTokenIds.count == sampleCount else {
            throw .invalidRequestStructure(details: "hidden, baseLogits, and targetTokenIds must share sample count \(sampleCount)")
        }
        for id in targetTokenIds {
            guard id >= 0, id < vocabSize else {
                throw .invalidRequestStructure(details: "target token id \(id) out of bounds 0..<\(vocabSize)")
            }
        }
        return (sampleCount, hiddenSize, vocabSize)
    }

    private static func prepareMargins(
        _ pairs: [SparseMarginPair],
        sampleCount: Int,
        vocabSize: Int,
        baseLogits: MLXArray
    ) throws(BasaltError) -> PreparedMargins? {
        guard !pairs.isEmpty else { return nil }
        var sampleIdx: [Int32] = []
        var prefIdx: [Int32] = []
        var rejIdx: [Int32] = []
        sampleIdx.reserveCapacity(pairs.count)
        prefIdx.reserveCapacity(pairs.count)
        rejIdx.reserveCapacity(pairs.count)
        for pair in pairs {
            guard pair.sampleIndex >= 0, pair.sampleIndex < sampleCount else {
                throw .invalidRequestStructure(details: "margin pair sampleIndex \(pair.sampleIndex) out of bounds 0..<\(sampleCount)")
            }
            guard pair.preferredTokenId >= 0, pair.preferredTokenId < vocabSize,
                  pair.rejectedTokenId >= 0, pair.rejectedTokenId < vocabSize,
                  pair.preferredTokenId != pair.rejectedTokenId else {
                throw .invalidRequestStructure(details: "margin pair token ids must be distinct and within 0..<\(vocabSize)")
            }
            sampleIdx.append(Int32(pair.sampleIndex))
            prefIdx.append(Int32(pair.preferredTokenId))
            rejIdx.append(Int32(pair.rejectedTokenId))
        }
        let samples = MLXArray(sampleIdx)
        let pref = MLXArray(prefIdx).reshaped([pairs.count, 1])
        let rej = MLXArray(rejIdx).reshaped([pairs.count, 1])
        let selected = baseLogits[samples]
        let refDiff = takeAlong(selected, pref, axis: -1).reshaped([pairs.count])
            - takeAlong(selected, rej, axis: -1).reshaped([pairs.count])
        eval(refDiff)
        return PreparedMargins(count: pairs.count, sampleIndices: samples, preferred: pref, rejected: rej, refDiff: refDiff)
    }

    private static func pairDiffs(logits: MLXArray, margins: PreparedMargins) -> MLXArray {
        let selected = logits[margins.sampleIndices]
        let pref = takeAlong(selected, margins.preferred, axis: -1).reshaped([margins.count])
        let rej = takeAlong(selected, margins.rejected, axis: -1).reshaped([margins.count])
        return pref - rej
    }

    private static func headLoss(
        logits: MLXArray,
        targets: MLXArray,
        margins: PreparedMargins?,
        config: SparseTokenRowTrainConfig
    ) -> MLXArray {
        var total = crossEntropy(logits: logits, targets: targets, reduction: .mean)
        if let margins, let marginCfg = config.margin, marginCfg.weight > 0 {
            let delta = pairDiffs(logits: logits, margins: margins) - stopGradient(margins.refDiff)
            let dpo = ADPOTrainer.negLogSigmoid(MLXArray(marginCfg.beta) * delta).mean()
            total = total + MLXArray(marginCfg.weight) * dpo
        }
        return total
    }

    private static func evaluateHead(
        head: SparseTokenRowHeadDeltaModule,
        baseLogits: MLXArray,
        hidden: MLXArray,
        targets: MLXArray,
        margins: PreparedMargins?,
        config: SparseTokenRowTrainConfig
    ) throws(BasaltError) -> (loss: Float, meanMargin: Float?) {
        let logits = head(baseLogits: baseLogits, hidden: hidden)
        let lossArr = headLoss(logits: logits, targets: targets, margins: margins, config: config)
        if let margins {
            let marginArr = pairDiffs(logits: logits, margins: margins).mean()
            eval(lossArr, marginArr)
            let loss = lossArr.item(Float.self)
            let meanMargin = marginArr.item(Float.self)
            guard loss.isFinite, meanMargin.isFinite else { throw .nonFiniteLogits }
            return (loss, meanMargin)
        }
        eval(lossArr)
        let loss = lossArr.item(Float.self)
        guard loss.isFinite else { throw .nonFiniteLogits }
        return (loss, nil)
    }

    private static func runHeadSteps(
        head: SparseTokenRowHeadDeltaModule,
        baseLogits: MLXArray,
        hidden: MLXArray,
        targets: MLXArray,
        margins: PreparedMargins?,
        config: SparseTokenRowTrainConfig
    ) throws(BasaltError) -> [Float] {
        let wasTraining = head.training
        head.train(true)
        defer { head.train(wasTraining) }
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let stepFn = valueAndGrad(model: head) { module, arrays in
            let logits = module(baseLogits: arrays[0], hidden: arrays[1])
            return [headLoss(logits: logits, targets: arrays[2], margins: margins, config: config)]
        }
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for _ in 0 ..< config.iterations {
            if Task.isCancelled { throw .cancelled }
            let (values, grads) = stepFn(head, [baseLogits, hidden, targets])
            let clipped = grads.mapValues { SparseTokenRowOps.clipRows($0, maxNorm: config.maxRowGradNorm) }
            optimizer.update(model: head, gradients: clipped)
            if let maxDelta = config.maxRowDeltaNorm {
                head.update(parameters: head.trainableParameters().mapValues { SparseTokenRowOps.clipRows($0, maxNorm: maxDelta) })
            }
            eval(head, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else { throw .nonFiniteLogits }
            losses.append(loss)
        }
        return losses
    }
}

extension SparseTokenRowTrainer {
    private static func prepareSequences(
        _ sequences: [[Int]],
        vocabSize: Int
    ) throws(BasaltError) -> [PreparedSequence] {
        var out: [PreparedSequence] = []
        out.reserveCapacity(sequences.count)
        for seq in sequences {
            for id in seq {
                guard id >= 0, id < vocabSize else {
                    throw .invalidRequestStructure(details: "sequence token id \(id) out of bounds 0..<\(vocabSize)")
                }
            }
            let inputs = MLXArray(seq.dropLast().map(Int32.init)).reshaped([1, seq.count - 1])
            let targets = MLXArray(seq.dropFirst().map(Int32.init))
            out.append(PreparedSequence(inputs: inputs, targets: targets))
        }
        return out
    }

    private static func meanBatchLoss(
        model: any LanguageModel,
        prepared: [PreparedSequence]
    ) throws(BasaltError) -> Float {
        var total: Float = 0
        for seq in prepared {
            let logits = model(seq.inputs, cache: nil).asType(.float32)
            let flat = logits.reshaped([seq.targets.dim(0), logits.dim(-1)])
            let lossArr = crossEntropy(logits: flat, targets: seq.targets, reduction: .mean)
            eval(lossArr)
            let loss = lossArr.item(Float.self)
            guard loss.isFinite else { throw .nonFiniteLogits }
            total += loss
        }
        return total / Float(prepared.count)
    }

    private static func runResidentSteps(
        model: any LanguageModel,
        prepared: [PreparedSequence],
        config: SparseTokenRowTrainConfig
    ) throws(BasaltError) -> [Float] {
        let root: Module = model
        let wasTraining = root.training
        root.train(true)
        defer { root.train(wasTraining) }
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let stepFn = valueAndGrad(model: root) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            let flat = logits.reshaped([arrays[1].dim(0), logits.dim(-1)])
            return [crossEntropy(logits: flat, targets: arrays[1], reduction: .mean)]
        }
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for _ in 0 ..< config.iterations {
            if Task.isCancelled { throw .cancelled }
            let (loss, grads) = try accumulateStep(root: root, prepared: prepared, stepFn: stepFn)
            let clipped = grads.mapValues { SparseTokenRowOps.clipRows($0, maxNorm: config.maxRowGradNorm) }
            optimizer.update(model: root, gradients: clipped)
            if let maxDelta = config.maxRowDeltaNorm {
                root.update(parameters: root.trainableParameters().mapValues { SparseTokenRowOps.clipRows($0, maxNorm: maxDelta) })
            }
            eval(root, optimizer)
            losses.append(loss)
        }
        return losses
    }

    private static func accumulateStep(
        root: Module,
        prepared: [PreparedSequence],
        stepFn: (Module, [MLXArray]) -> ([MLXArray], ModuleParameters)
    ) throws(BasaltError) -> (loss: Float, gradients: ModuleParameters) {
        if prepared.count == 1 {
            let seq = prepared[0]
            let (values, grads) = stepFn(root, [seq.inputs, seq.targets])
            eval(values[0])
            let loss = values[0].item(Float.self)
            guard loss.isFinite else { throw .nonFiniteLogits }
            return (loss, grads)
        }
        var accum: [String: MLXArray] = [:]
        var totalLoss: Float = 0
        for seq in prepared {
            let (values, grads) = stepFn(root, [seq.inputs, seq.targets])
            eval(values[0])
            let loss = values[0].item(Float.self)
            guard loss.isFinite else { throw .nonFiniteLogits }
            totalLoss += loss
            for (key, grad) in grads.flattened() {
                accum[key] = accum[key].map { $0 + grad } ?? grad
            }
        }
        let inv = MLXArray(Float(1) / Float(prepared.count))
        let meanPairs = accum.map { ($0.key, $0.value * inv) }
        return (totalLoss / Float(prepared.count), ModuleParameters.unflattened(meanPairs))
    }
}
