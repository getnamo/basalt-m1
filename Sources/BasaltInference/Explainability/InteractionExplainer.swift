import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum InteractionExplainer: Sendable {
    public static func explainInlineGame(_ request: InteractionExplainRequest) throws(BasaltError) -> InteractionExplainReport {
        try request.validate()
        guard let spec = request.game else {
            throw .invalidRequestStructure(details: "explainInlineGame requires request.game")
        }
        let labels = spec.featureLabels ?? (0 ..< spec.featureCount).map { "f\($0)" }
        let explanation: InteractionExplanation
        if isCompletePowerSet(spec.observations, featureCount: spec.featureCount) {
            let game = try TabularCoalitionGame(featureCount: spec.featureCount, observations: spec.observations)
            let plan = try buildPlan(featureCount: spec.featureCount, request: request)
            let values = try (game as any SyncCoalitionGame).evaluate(plan.coalitions)
            let observations = zip(plan.coalitions, zip(values, plan.weights)).map { mask, pair in
                CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
            }
            explanation = try solveObservations(observations, featureCount: spec.featureCount, request: request, isExact: plan.isExact)
        } else {
            explanation = try solveObservations(spec.observations, featureCount: spec.featureCount, request: request, isExact: false)
        }
        return InteractionExplainReport(
            method: request.method, featureLabels: labels, explanation: explanation, topK: request.topK
        )
    }

    package static func explain(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        request: InteractionExplainRequest
    ) throws(BasaltError) -> InteractionExplainReport {
        try request.validate()
        if request.game != nil {
            return try explainInlineGame(request)
        }
        let spans = request.resolvedSpans()
        let vocab = MLXInferenceEngine.vocabularySize(model)
        let fallbackID = max(0, min(vocab - 1, tokenizer.eosTokenId ?? tokenizer.unknownTokenId ?? 0))
        let grandIDs = encodePrompt(spans.joined(separator: " "), tokenizer: tokenizer, fallbackTokenID: fallbackID)
        let objective = try resolveObjective(
            request: request, model: model, tokenizer: tokenizer, grandIDs: grandIDs, vocabSize: vocab
        )
        let plan = try buildPlan(featureCount: spans.count, request: request)
        var observations: [CoalitionObservation] = []
        observations.reserveCapacity(plan.coalitions.count)
        for (mask, weight) in zip(plan.coalitions, plan.weights) {
            if Task.isCancelled { throw .cancelled }
            let text = renderCoalition(mask, spans: spans, baselineText: request.baselineText)
            let promptIDs = encodePrompt(text, tokenizer: tokenizer, fallbackTokenID: fallbackID)
            let value = try evaluateObjective(objective, model: model, promptIDs: promptIDs)
            observations.append(CoalitionObservation(mask: mask, value: value, weight: weight))
        }
        let explanation = try solveObservations(
            observations, featureCount: spans.count, request: request, isExact: plan.isExact
        )
        return InteractionExplainReport(
            method: request.method, featureLabels: spans, explanation: explanation, topK: request.topK
        )
    }

    private static func buildPlan(featureCount: Int, request: InteractionExplainRequest) throws(BasaltError) -> CoalitionSamplingPlan {
        switch request.method {
        case .polySHAP:
            let config = PolySHAPConfig(
                frontier: request.resolvedFrontier(), kernel: request.kernel, index: request.index,
                budget: request.budget, paired: request.pairedSampling, seed: request.seed
            )
            return try PolySHAPCore.plan(featureCount: featureCount, config: config)
        case .oddSHAP:
            let config = OddSHAPConfig(maxOrder: request.order, budget: request.budget, seed: request.seed)
            return try OddSHAPCore.plan(featureCount: featureCount, config: config)
        case .proxySHAP:
            let config = ProxySHAPConfig(
                frontier: request.resolvedFrontier(), kernel: request.kernel, index: request.index,
                budget: request.budget, paired: request.pairedSampling, seed: request.seed
            ).withTreeOptions(
                treeCount: request.treeCount, maxDepth: request.maxTreeDepth, msrPolicy: request.msrPolicy
            )
            return try ProxySHAPCore.plan(featureCount: featureCount, config: config)
        }
    }

    private static func solveObservations(
        _ observations: [CoalitionObservation],
        featureCount: Int,
        request: InteractionExplainRequest,
        isExact: Bool
    ) throws(BasaltError) -> InteractionExplanation {
        switch request.method {
        case .polySHAP:
            let config = PolySHAPConfig(
                frontier: request.resolvedFrontier(), kernel: request.kernel, index: request.index,
                budget: request.budget, paired: request.pairedSampling, seed: request.seed
            )
            return try PolySHAPCore.solve(featureCount: featureCount, observations: observations, config: config, isExact: isExact)
        case .oddSHAP:
            let config = OddSHAPConfig(maxOrder: request.order, budget: request.budget, seed: request.seed)
            return try OddSHAPCore.solve(featureCount: featureCount, observations: observations, config: config, isExact: isExact)
        case .proxySHAP:
            let config = ProxySHAPConfig(
                frontier: request.resolvedFrontier(), kernel: request.kernel, index: request.index,
                budget: request.budget, paired: request.pairedSampling, seed: request.seed
            ).withTreeOptions(
                treeCount: request.treeCount, maxDepth: request.maxTreeDepth, msrPolicy: request.msrPolicy
            )
            return try ProxySHAPCore.solve(featureCount: featureCount, observations: observations, config: config, isExact: isExact)
        }
    }

    private static func isCompletePowerSet(_ observations: [CoalitionObservation], featureCount: Int) -> Bool {
        guard featureCount <= ExplainabilityLimits.exactEnumerationMaxFeatures else { return false }
        let expected = 1 << featureCount
        guard observations.count >= expected else { return false }
        var seen: Set<CoalitionMask> = []
        seen.reserveCapacity(expected)
        for obs in observations { seen.insert(obs.mask) }
        return seen.count == expected
    }
}

private extension InteractionExplainer {
    enum ResolvedObjective {
        case logitDiff(targetID: Int, foilID: Int)
        case targetLogProb(targetID: Int)
        case sequenceLogProb(completionIDs: [Int])
    }

    static func renderCoalition(_ mask: CoalitionMask, spans: [String], baselineText: String?) -> String {
        var parts: [String] = []
        parts.reserveCapacity(spans.count)
        for idx in 0 ..< spans.count {
            if mask.contains(idx) {
                parts.append(spans[idx])
            } else if let baseline = baselineText, !baseline.isEmpty {
                parts.append(baseline)
            }
        }
        return parts.joined(separator: " ")
    }

    static func encodePrompt(
        _ text: String,
        tokenizer: any MLXLMCommon.Tokenizer,
        fallbackTokenID: Int
    ) -> [Int] {
        guard !text.isEmpty else { return [fallbackTokenID] }
        let encoded = tokenizer.encode(text: text, addSpecialTokens: true)
        return encoded.isEmpty ? [fallbackTokenID] : encoded
    }

    static func resolveObjective(
        request: InteractionExplainRequest,
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        grandIDs: [Int],
        vocabSize: Int
    ) throws(BasaltError) -> ResolvedObjective {
        switch request.resolvedObjective() {
        case .logitDiff:
            let target = try MLXInferenceEngine.resolveTokenID(
                id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: tokenizer
            )
            let foil = try MLXInferenceEngine.resolveTokenID(
                id: request.foilTokenID, text: request.foilToken, label: "foil", tokenizer: tokenizer
            )
            guard target != foil else {
                throw .invalidRequestStructure(details: "explain_interactions: target and foil resolved to the same token ID \(target)")
            }
            guard (0 ..< vocabSize).contains(target), (0 ..< vocabSize).contains(foil) else {
                throw .invalidRequestStructure(details: "explain_interactions: target or foil token ID exceeds vocabulary size \(vocabSize)")
            }
            return .logitDiff(targetID: target, foilID: foil)
        case .targetLogProb:
            let target: Int
            if request.targetToken != nil || request.targetTokenID != nil {
                target = try MLXInferenceEngine.resolveTokenID(
                    id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: tokenizer
                )
            } else {
                target = try greedyNextTokenID(model: model, promptIDs: grandIDs)
            }
            guard (0 ..< vocabSize).contains(target) else {
                throw .invalidRequestStructure(details: "explain_interactions: target token ID \(target) exceeds vocabulary size \(vocabSize)")
            }
            return .targetLogProb(targetID: target)
        case .sequenceLogProb:
            guard let completion = request.completion, !completion.isEmpty else {
                throw .invalidRequestStructure(details: "explain_interactions: sequence_logprob requires non-empty completion")
            }
            let ids = tokenizer.encode(text: completion, addSpecialTokens: false)
            guard !ids.isEmpty, ids.allSatisfy({ (0 ..< vocabSize).contains($0) }) else {
                throw .invalidRequestStructure(details: "explain_interactions: completion encoded to empty or out-of-vocabulary tokens")
            }
            return .sequenceLogProb(completionIDs: ids)
        }
    }

    static func greedyNextTokenID(model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> Int {
        let lastLogits = try forwardLastLogits(model: model, promptIDs: promptIDs)
        let top = argMax(lastLogits, axis: -1)
        eval(top)
        return top.item(Int.self)
    }
}

private extension InteractionExplainer {
    static func evaluateObjective(
        _ objective: ResolvedObjective,
        model: any LanguageModel,
        promptIDs: [Int]
    ) throws(BasaltError) -> Double {
        switch objective {
        case .logitDiff(let targetID, let foilID):
            let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
            let t = last[targetID]
            let f = last[foilID]
            eval([t, f])
            let diff = Double(t.item(Float.self)) - Double(f.item(Float.self))
            guard diff.isFinite else { throw .nonFiniteLogits }
            return diff
        case .targetLogProb(let targetID):
            let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
            let lse = logSumExp(last, axis: -1)
            let t = last[targetID]
            eval([t, lse])
            let lp = Double(t.item(Float.self)) - Double(lse.item(Float.self))
            guard lp.isFinite else { throw .nonFiniteLogits }
            return lp
        case .sequenceLogProb(let completionIDs):
            return try scoreSequenceLogProb(model: model, promptIDs: promptIDs, completionIDs: completionIDs)
        }
    }

    static func forwardLastLogits(model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var state: LMOutput.State? = nil
        let tokens = MLXArray(promptIDs.map(Int32.init)).reshaped(1, -1)
        let output = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
        state = output.state
        let logits = output.logits
        return logits[0, logits.dim(1) - 1].asType(.float32)
    }

    static func scoreSequenceLogProb(
        model: any LanguageModel,
        promptIDs: [Int],
        completionIDs: [Int]
    ) throws(BasaltError) -> Double {
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var state: LMOutput.State? = nil
        if promptIDs.count > 1 {
            let prefix = MLXArray(promptIDs.dropLast().map(Int32.init)).reshaped(1, -1)
            let prefill = model(LMInput.Text(tokens: prefix), cache: cache, state: state)
            state = prefill.state
        }
        let inputs = [promptIDs[promptIDs.count - 1]] + completionIDs.dropLast()
        let chunk = MLXInferenceEngine.scoreChunk
        var totalLogProb = 0.0
        for start in stride(from: 0, to: inputs.count, by: chunk) {
            let end = min(start + chunk, inputs.count)
            let chunkTokens = MLXArray(inputs[start ..< end].map(Int32.init)).reshaped(1, -1)
            let out = model(LMInput.Text(tokens: chunkTokens), cache: cache, state: state)
            state = out.state
            let logits = out.logits[0].asType(.float32)
            let logprobs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targets = MLXArray(completionIDs[start ..< end].map(Int32.init))[0..., .newAxis]
            let picked = takeAlong(logprobs, targets, axis: -1).sum()
            eval(picked)
            let val = Double(picked.item(Float.self))
            guard val.isFinite else { throw .nonFiniteLogits }
            totalLogProb += val
        }
        return totalLogProb / Double(max(1, completionIDs.count))
    }
}
