import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct FLUNGFlowTokenIterator: TokenIteratorProtocol {
    private let model: FLUNGModel
    private let promptTokens: [Int]
    private let stopTokenIds: Set<Int>
    private let cache: [any KVCache]
    private let stateDType: DType
    private let normalizedTable: MLXArray?
    private let ropePad: Int
    private let temperature: Float
    private let topP: Float
    let maxTokens: Int?
    private var noiseKey: MLXArray
    private var remainingTokens: Int
    private var pendingBlock: [Int] = []
    private var pendingCursor = 0
    private var startedPrefill = false
    private var finished = false
    private(set) var tokenCount = 0
    private(set) var promptPrefillTime: TimeInterval = 0

    init(
        model: FLUNGModel,
        input: LMInput,
        parameters: GenerateParameters,
        stopTokenIds: Set<Int>
    ) throws {
        self.model = model
        let prompt = input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        self.promptTokens = prompt
        self.stopTokenIds = stopTokenIds.union(model.configuration.eosTokenId.map { [$0] } ?? [])
        self.cache = try model.newFlowCache()
        self.stateDType = Self.inferActivationDType(model: model)
        self.normalizedTable = model.normalizedEmbeddingTable()
        if let normalizedTable { eval(normalizedTable) }
        let blockSize = Swift.max(1, model.configuration.blockSize)
        self.ropePad = (blockSize - (prompt.count % blockSize)) % blockSize
        let profile = model.configuration.samplingProfile
        self.temperature = parameters.temperature > 0 ? parameters.temperature : profile.temperature
        self.topP = parameters.topP > 0 && parameters.topP <= 1.0 ? parameters.topP : profile.topP
        let budget = Swift.min(
            parameters.maxTokens ?? DiffusionTokenIterator.defaultMaxTokens,
            Swift.max(1, model.configuration.maxPositionEmbeddings - prompt.count))
        self.maxTokens = budget
        self.remainingTokens = budget
        self.finished = budget <= 0
        self.noiseKey = MLXRandom.key(profile.seed ?? 1973)
    }

    var state: LMOutput.State? { nil }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { nil }
    var evaluatedModel: (any LanguageModel)? { model }

    mutating func next() -> Int? {
        guard !finished else { return nil }
        if !startedPrefill {
            startedPrefill = true
            let started = ContinuousClock.now
            model.evaluating { prefillPromptChunks() }
            promptPrefillTime = (ContinuousClock.now - started).inSeconds
        }
        while pendingCursor >= pendingBlock.count {
            guard remainingTokens > 0 else {
                finished = true
                return nil
            }
            let blockLen = Swift.min(model.configuration.blockSize, remainingTokens)
            let startOffset = ropePad + promptTokens.count + tokenCount
            let block = model.evaluating { sampleBlock(length: blockLen, startOffset: startOffset) }
            pendingBlock = block
            pendingCursor = 0
            remainingTokens = Swift.max(0, remainingTokens - block.count)
            let hitStop = block.contains { stopTokenIds.contains($0) }
            if !hitStop, remainingTokens > 0, !block.isEmpty {
                let ids = MLXArray(block.map(Int32.init))[.newAxis, 0...]
                model.evaluating { model.commitAlignedBlock(tokens: ids, cache: cache, positionOffset: startOffset) }
            }
            if block.isEmpty {
                finished = true
                return nil
            }
        }
        let token = pendingBlock[pendingCursor]
        pendingCursor += 1
        if stopTokenIds.contains(token) {
            finished = true
            return nil
        }
        tokenCount += 1
        return token
    }

    mutating func discardGeneratedToken() {}
}

extension FLUNGFlowTokenIterator {
    static func descentGrid(steps: Int, tMin: Float) -> [Float] {
        let count = Swift.max(2, steps)
        return (0 ... count).map { idx in
            1.0 + (tMin - 1.0) * Float(idx) / Float(count)
        }
    }

    static func topPMaskedProbabilities(_ logits: MLXArray, temperature: Float, topP: Float) -> MLXArray {
        let safeTemp = Swift.max(temperature, Float(1e-4))
        let probs = softmax(logits.asType(.float32) / safeTemp, axis: -1)
        guard topP > 0, topP < 1.0 else { return probs }
        let sortedProbs = MLX.sorted(probs, axis: -1)
        let cumulative = cumsum(sortedProbs, axis: -1)
        let kept = cumulative .> MLXArray(Float(1.0) - topP)
        let maxProb = MLX.max(probs, axis: -1, keepDims: true)
        let threshold = MLX.min(MLX.where(kept, sortedProbs, maxProb), axis: -1, keepDims: true)
        let masked = MLX.where(probs .>= threshold, probs, MLXArray(Float(0)))
        return masked / maximum(sum(masked, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
    }

    private mutating func nextNoise(shape: [Int]) -> MLXArray {
        let (k0, k1) = MLXRandom.split(key: noiseKey)
        noiseKey = k0
        return MLXRandom.normal(shape, dtype: .float32, key: k1)
    }

    private mutating func prefillPromptChunks() {
        let blockSize = Swift.max(1, model.configuration.blockSize)
        var start = 0
        while start < promptTokens.count {
            let chunkSpan = blockSize - ((ropePad + start) % blockSize)
            let end = Swift.min(promptTokens.count, start + chunkSpan)
            let chunk = MLXArray(promptTokens[start ..< end].map(Int32.init))[.newAxis, 0...]
            model.prefillAlignedPrefix(tokens: chunk, cache: cache, positionOffset: ropePad + start)
            start = end
        }
    }

    private mutating func sampleBlock(length: Int, startOffset: Int) -> [Int] {
        let cfg = model.configuration
        let profile = cfg.samplingProfile
        let ts = Self.descentGrid(steps: cfg.flowSteps, tMin: profile.tMin)
        var x = nextNoise(shape: [1, length, cfg.inputDim])
        var hint = MLXArray.zeros(like: x)
        var tracker = FLUNGStableStopTracker(patience: cfg.stableStop)
        for i in 0 ..< (ts.count - 1) {
            let stepResult = stepDenoising(
                x: &x, hint: &hint, tStart: ts[i], tNext: ts[i + 1],
                isLast: i == ts.count - 2, startOffset: startOffset)
            if i == ts.count - 2 || tracker.observe(stepResult) { return stepResult }
        }
        return []
    }

    private mutating func stepDenoising(
        x: inout MLXArray, hint: inout MLXArray, tStart: Float, tNext: Float, isLast: Bool, startOffset: Int
    ) -> [Int] {
        let profile = model.configuration.samplingProfile
        var t = tStart
        if t > profile.epsMin {
            let a = Swift.min(Float(1), Swift.max(Float(0), Float(1) - profile.sdeGamma * Swift.max(Float(0), t - tNext)))
            let s = Float(1) - a * (Float(1) - t)
            let variance = Swift.max(Float(0), s * s - (a * t) * (a * t))
            x = a * x + Foundation.sqrt(variance) * nextNoise(shape: x.shape)
            t = s
        }
        let selfCond = model.configuration.selfConditioning ? hint.asType(stateDType) : nil
        let (logits, flowResidual) = model.predictBlockFlow(
            states: x.asType(stateDType), timestep: t, tRef: tNext, selfCond: selfCond,
            cache: cache, positionOffset: startOffset)
        let candidateIds = argMax(logits, axis: -1)[0]
        eval(candidateIds)
        let ids = candidateIds.asArray(Int32.self).map(Int.init)
        guard !isLast else { return ids }
        let x0 = expectedState(from: logits)
        hint = x0
        if tNext > profile.epsMin {
            x = (Float(1) - tNext) * x0 + tNext * nextNoise(shape: x.shape)
        } else {
            let r = (flowResidual ?? MLXArray.zeros(like: x)).asType(.float32)
            let denom = Swift.max(t, profile.epsMin)
            x = x + ((x - x0) / denom + profile.flowResidualScale * r) * (tNext - t)
        }
        eval(x, hint)
        return ids
    }

    private func expectedState(from logits: MLXArray) -> MLXArray {
        let filtered = Self.topPMaskedProbabilities(logits, temperature: temperature, topP: topP)
        guard let table = normalizedTable else {
            return filtered.asType(.float32)
        }
        return matmul(filtered.asType(table.dtype), table).asType(.float32)
    }

    private static func inferActivationDType(model: FLUNGModel) -> DType {
        for (_, param) in model.parameters().flattened() where param.dtype.isFloatingPoint {
            return param.dtype
        }
        return .bfloat16
    }
}
