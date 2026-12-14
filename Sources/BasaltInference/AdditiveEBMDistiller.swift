import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct ResolvedConceptProbe: Sendable, Equatable {
    public var id: String
    public var positiveIDs: [Int]
    public var negativeIDs: [Int]

    public init(id: String, positiveIDs: [Int], negativeIDs: [Int] = []) {
        self.id = id
        self.positiveIDs = positiveIDs
        self.negativeIDs = negativeIDs
    }
}

public struct AdditiveEBMDistillOptions: Sendable, Equatable {
    public var temperature: Double
    public var maxOrder: Int
    public var smoothing: Double
    public var ipfIterations: Int
    public var ipfTolerance: Double

    public init(
        temperature: Double = 1.0,
        maxOrder: Int = AdditiveKLLimits.maxKLOrder,
        smoothing: Double = 1e-4,
        ipfIterations: Int = 200,
        ipfTolerance: Double = AdditiveKLLimits.defaultIPFTolerance
    ) {
        self.temperature = temperature
        self.maxOrder = maxOrder
        self.smoothing = smoothing
        self.ipfIterations = ipfIterations
        self.ipfTolerance = ipfTolerance
    }
}

extension MLXInferenceEngine {
    public func distillAdditiveEBM(_ request: AdditiveEBMDistillRequest) async throws(BasaltError) -> AdditiveEBMDistillReport {
        try request.validate()
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let epoch = modelEpoch
        let report = try await Self.labRun(container, "additive EBM distillation") { context in
            try AdditiveEBMDistiller.distill(request, context: context)
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("the model changed while additive EBM distillation ran; retry")
        }
        return report
    }
}

public enum AdditiveEBMDistiller {
    static func distill(
        _ request: AdditiveEBMDistillRequest,
        context: ModelContext
    ) throws(BasaltError) -> AdditiveEBMDistillReport {
        let tokenBatches = try request.prompts.map { prompt throws(BasaltError) -> [Int] in
            let ids = ModelProbe.encoded(prompt, context.tokenizer)
            guard !ids.isEmpty else {
                throw .invalidRequestStructure(details: "kl_decompose: prompt encoded to 0 tokens")
            }
            return ids
        }
        let resolvedConcepts = try request.concepts.map { probe throws(BasaltError) -> ResolvedConceptProbe in
            try resolveProbe(probe, tokenizer: context.tokenizer)
        }
        let options = AdditiveEBMDistillOptions(
            temperature: request.temperature,
            maxOrder: request.maxOrder,
            smoothing: request.smoothing,
            ipfIterations: request.ipfIterations,
            ipfTolerance: request.ipfTolerance
        )
        return try distill(model: context.model, tokenBatches: tokenBatches, concepts: resolvedConcepts, options: options)
    }

    package static func distill(
        model: any LanguageModel,
        tokenBatches: [[Int]],
        concepts: [ResolvedConceptProbe],
        options: AdditiveEBMDistillOptions = AdditiveEBMDistillOptions()
    ) throws(BasaltError) -> AdditiveEBMDistillReport {
        guard !tokenBatches.isEmpty, tokenBatches.count <= AdditiveKLLimits.maxDistillPrompts else {
            throw .invalidRequestStructure(details: "kl_decompose: tokenBatches count out of range")
        }
        guard concepts.count >= 2, concepts.count <= AdditiveKLLimits.maxExactVariables else {
            throw .invalidRequestStructure(details: "kl_decompose: concepts count out of range")
        }
        guard options.temperature.isFinite, options.temperature > 0,
              options.smoothing.isFinite, options.smoothing >= 0 else {
            throw .invalidRequestStructure(details: "kl_decompose: invalid temperature or smoothing")
        }
        let stateCount = 1 << concepts.count
        guard stateCount <= AdditiveKLLimits.maxExactStates else {
            throw .invalidRequestStructure(details: "kl_decompose: concept state space exceeds \(AdditiveKLLimits.maxExactStates)")
        }
        var perPromptProbs: [[Double]] = []
        perPromptProbs.reserveCapacity(tokenBatches.count)
        for tokens in tokenBatches {
            try checkCancellation()
            let logits = try forwardLastLogits(model: model, tokens: tokens)
            let probs = try conceptProbabilities(from: logits, concepts: concepts, temperature: options.temperature)
            perPromptProbs.append(probs)
        }
        let joint = buildSmoothedJoint(perPromptProbs: perPromptProbs, conceptCount: concepts.count, smoothing: options.smoothing)
        let variables = concepts.map { AdditiveVariableSpec(id: $0.id, cardinality: 2, labels: ["0", "1"]) }
        var req = AdditiveKLDecompositionRequest(
            variables: variables,
            targetProbabilities: joint,
            maxOrder: min(options.maxOrder, concepts.count)
        )
        req.ipfIterations = options.ipfIterations
        req.ipfTolerance = options.ipfTolerance
        let report = try AdditiveEnergyKLCore.decompose(req)
        return AdditiveEBMDistillReport(
            promptCount: tokenBatches.count,
            conceptProbabilities: perPromptProbs,
            jointProbabilities: joint,
            decomposition: report
        )
    }
}

extension AdditiveEBMDistiller {
    private static func forwardLastLogits(model: any LanguageModel, tokens: [Int]) throws(BasaltError) -> [Float] {
        guard !tokens.isEmpty else {
            throw .invalidRequestStructure(details: "kl_decompose: empty token sequence")
        }
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .inferenceError("kl_decompose: failed to allocate KV cache: \(error.localizedDescription)")
        }
        var state: LMOutput.State?
        let chunkSize = 256
        var offset = 0
        var lastLogits: MLXArray?
        while offset < tokens.count {
            try checkCancellation()
            let end = min(offset + chunkSize, tokens.count)
            let chunk = Array(tokens[offset..<end])
            let logits = MLXInferenceEngine.forward(model, probe: nil, chunk, cache: cache, state: &state)
            lastLogits = logits[0, -1].asType(.float32)
            offset = end
        }
        guard let finalRow = lastLogits else {
            throw .inferenceError("kl_decompose: forward pass produced no logits")
        }
        eval(finalRow)
        let values = finalRow.asArray(Float.self)
        guard !values.isEmpty, values.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        return values
    }

    private static func conceptProbabilities(
        from logits: [Float],
        concepts: [ResolvedConceptProbe],
        temperature: Double
    ) throws(BasaltError) -> [Double] {
        let vocabSize = logits.count
        let doubleLogits = logits.map(Double.init)
        let totalLogZ = AdditiveEnergyKLCore.logSumExp(doubleLogits)
        var result: [Double] = []
        result.reserveCapacity(concepts.count)
        for concept in concepts {
            let pos = try gatherLogits(ids: concept.positiveIDs, logits: doubleLogits, vocabSize: vocabSize, label: concept.id)
            let posLSE = AdditiveEnergyKLCore.logSumExp(pos)
            let prob: Double
            if !concept.negativeIDs.isEmpty {
                let neg = try gatherLogits(ids: concept.negativeIDs, logits: doubleLogits, vocabSize: vocabSize, label: concept.id)
                let negLSE = AdditiveEnergyKLCore.logSumExp(neg)
                let margin = (posLSE - negLSE) / temperature
                prob = sigmoid(margin)
            } else {
                let logP = (posLSE - totalLogZ) / temperature
                prob = min(1.0, max(0.0, exp(logP)))
            }
            result.append(prob)
        }
        return result
    }

    private static func gatherLogits(
        ids: [Int],
        logits: [Double],
        vocabSize: Int,
        label: String
    ) throws(BasaltError) -> [Double] {
        guard !ids.isEmpty else {
            throw .invalidRequestStructure(details: "kl_decompose: concept '\(label)' has empty token ID list")
        }
        var out: [Double] = []
        out.reserveCapacity(ids.count)
        for id in ids {
            guard id >= 0, id < vocabSize else {
                throw .invalidRequestStructure(details: "kl_decompose: concept '\(label)' token ID \(id) outside 0..<\(vocabSize)")
            }
            out.append(logits[id])
        }
        return out
    }

    private static func buildSmoothedJoint(
        perPromptProbs: [[Double]],
        conceptCount: Int,
        smoothing: Double
    ) -> [Double] {
        let stateCount = 1 << conceptCount
        var joint = [Double](repeating: 0.0, count: stateCount)
        let invPrompts = 1.0 / Double(perPromptProbs.count)
        for probs in perPromptProbs {
            for state in 0..<stateCount {
                var weight = 1.0
                for c in 0..<conceptCount {
                    let bit = (state >> (conceptCount - 1 - c)) & 1
                    weight *= (bit == 1) ? probs[c] : (1.0 - probs[c])
                }
                joint[state] += weight * invPrompts
            }
        }
        let denom = 1.0 + smoothing * Double(stateCount)
        return joint.map { ($0 + smoothing) / denom }
    }

    package static func resolveProbe(
        _ probe: AdditiveConceptProbe,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> ResolvedConceptProbe {
        let posIDs = try resolveTokenList(ids: probe.positiveTokenIDs, tokens: probe.positiveTokens, label: "\(probe.id).positive", required: true, tokenizer: tokenizer)
        let negIDs = try resolveTokenList(ids: probe.negativeTokenIDs, tokens: probe.negativeTokens, label: "\(probe.id).negative", required: false, tokenizer: tokenizer)
        return ResolvedConceptProbe(id: probe.id, positiveIDs: posIDs, negativeIDs: negIDs)
    }

    private static func resolveTokenList(
        ids: [Int]?,
        tokens: [String]?,
        label: String,
        required: Bool,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> [Int] {
        var resolved: [Int] = ids ?? []
        for token in tokens ?? [] {
            let encoded = tokenizer.encode(text: token, addSpecialTokens: false)
            if let first = encoded.first, encoded.count == 1 {
                resolved.append(first)
            } else if let direct = tokenizer.convertTokenToId(token), direct != tokenizer.unknownTokenId {
                resolved.append(direct)
            } else if let first = encoded.first {
                resolved.append(first)
            }
        }
        let unique = Array(Set(resolved)).sorted()
        let supplied = !(ids ?? []).isEmpty || !(tokens ?? []).isEmpty
        if (required || supplied) && unique.isEmpty {
            throw .invalidRequestStructure(details: "kl_decompose: '\(label)' resolved to zero tokens")
        }
        return unique
    }

    private static func checkCancellation() throws(BasaltError) {
        do {
            try Task.checkCancellation()
        } catch {
            throw .inferenceError("additive EBM distillation was cancelled; the model is unchanged")
        }
    }

    private static func sigmoid(_ x: Double) -> Double {
        if x >= 0 {
            let z = exp(-x)
            return 1.0 / (1.0 + z)
        }
        let z = exp(x)
        return z / (1.0 + z)
    }
}
