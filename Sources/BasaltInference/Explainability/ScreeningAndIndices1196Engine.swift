import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum ScreeningAndIndices1196Engine: Sendable {
    public static func run(_ request: ScreeningAndIndices1196Request) throws(BasaltError) -> ScreeningAndIndices1196Report {
        try ScreeningAndIndices1196Runner.run(request)
    }

    package static func explain(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        request: ScreeningAndIndices1196Request
    ) throws(BasaltError) -> ScreeningAndIndices1196Report {
        try request.validate()
        guard request.prompt != nil || request.spans != nil else {
            return try ScreeningAndIndices1196Runner.run(request)
        }
        let spans = request.resolvedSpans()
        guard (1 ... ExplainabilityLimits.maxSpans).contains(spans.count) else {
            throw .invalidRequestStructure(details: "resolved span count \(spans.count) out of range 1...\(ExplainabilityLimits.maxSpans)")
        }
        let vocab = MLXInferenceEngine.vocabularySize(model)
        let fallbackID = max(0, min(vocab - 1, tokenizer.eosTokenId ?? tokenizer.unknownTokenId ?? 0))
        let grandIDs = encodePrompt(spans.joined(separator: " "), tokenizer: tokenizer, fallbackID: fallbackID)
        let targetID = try greedyNextTokenID(model: model, promptIDs: grandIDs)
        let index = request.index ?? .faithSHAP
        let kernel: CoalitionKernel = (index == .banzhaf || index == .bii || index == .faithBanzhaf) ? .banzhaf(p: request.banzhafP) : .shapley
        let plan = try CoalitionSampler.sample(featureCount: spans.count, budget: request.budget, kernel: kernel, paired: request.paired, seed: request.seed)
        var observations: [CoalitionObservation] = []
        observations.reserveCapacity(plan.coalitions.count)
        for (mask, weight) in zip(plan.coalitions, plan.weights) {
            if Task.isCancelled { throw .cancelled }
            let text = renderCoalition(mask, spans: spans, baselineText: request.baselineText)
            let ids = encodePrompt(text, tokenizer: tokenizer, fallbackID: fallbackID)
            let value = try targetLogProb(model: model, promptIDs: ids, targetID: targetID)
            observations.append(CoalitionObservation(mask: mask, value: value, weight: weight))
        }
        let cfg = Indices1196Config(index: index, maxOrder: request.maxOrder, banzhafP: request.banzhafP, archipelagoThreshold: request.archipelagoThreshold, isExact: plan.isExact)
        let solved = try HigherOrderIndices1196Solver.solve(featureCount: spans.count, observations: observations, config: cfg)
        var report = ScreeningAndIndices1196Report(
            index: index, removalSemantics: request.semantics, screeningMethod: nil,
            featureCount: spans.count, featureLabels: spans
        )
        report.populateSolved(
            explanation: solved.explanation, mobiusDividends: solved.mobius,
            archipelago: solved.archipelago, topK: request.topK
        )
        return report
    }

    private static func renderCoalition(_ mask: CoalitionMask, spans: [String], baselineText: String?) -> String {
        var parts: [String] = []
        for idx in 0 ..< spans.count {
            if mask.contains(idx) {
                parts.append(spans[idx])
            } else if let baselineText, !baselineText.isEmpty {
                parts.append(baselineText)
            }
        }
        return parts.joined(separator: " ")
    }

    private static func encodePrompt(_ text: String, tokenizer: any MLXLMCommon.Tokenizer, fallbackID: Int) -> [Int] {
        guard !text.isEmpty else { return [fallbackID] }
        let encoded = tokenizer.encode(text: text, addSpecialTokens: true)
        return encoded.isEmpty ? [fallbackID] : encoded
    }

    private static func greedyNextTokenID(model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> Int {
        let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
        let top = argMax(last, axis: -1)
        eval(top)
        return top.item(Int.self)
    }

    private static func targetLogProb(model: any LanguageModel, promptIDs: [Int], targetID: Int) throws(BasaltError) -> Double {
        let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
        let lse = logSumExp(last, axis: -1)
        let t = last[targetID]
        eval([t, lse])
        let lp = Double(t.item(Float.self)) - Double(lse.item(Float.self))
        guard lp.isFinite else { throw .nonFiniteLogits }
        return lp
    }

    private static func forwardLastLogits(model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        let tokens = MLXArray(promptIDs.map(Int32.init)).reshaped(1, -1)
        let output = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
        let logits = output.logits
        return logits[0, logits.dim(1) - 1].asType(.float32)
    }
}

extension MLXInferenceEngine {
    public func explainScreeningAndIndices1196(
        _ request: ScreeningAndIndices1196Request
    ) async throws(BasaltError) -> ScreeningAndIndices1196Report {
        try request.validate()
        let epoch = modelEpoch
        if request.prompt == nil && request.spans == nil {
            let report = try ScreeningAndIndices1196Engine.run(request)
            guard modelEpoch == epoch else {
                throw .inferenceError("the model changed while explainScreeningAndIndices1196 ran; retry")
            }
            return report
        }
        guard let container else { throw .modelNotLoaded }
        let report = try await Self.labRun(container, "screening and higher-order indices") { context in
            try ScreeningAndIndices1196Engine.explain(model: context.model, tokenizer: context.tokenizer, request: request)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while explainScreeningAndIndices1196 ran; retry")
        }
        return report
    }
}
