import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension MLXInferenceEngine {
    public func runFaithfulness(_ request: FaithfulnessRequest) async throws(BasaltError) -> FaithfulnessReport {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        try request.validate()
        let epoch = modelEpoch
        if request.method == .cotProbe {
            return try await runCoTFaithfulness(request, container: container, epoch: epoch)
        }
        let report = try await Self.labRun(container, "faithfulness attribution") { context in
            defer { withTaskCancellationShield { Memory.clearCache() } }
            return try Self.runFaithfulness(request, context: context, usePrefixCache: true)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while faithfulness attribution ran; retry")
        }
        return report
    }

    private func runCoTFaithfulness(
        _ request: FaithfulnessRequest,
        container: ModelContainer,
        epoch: ModelEpoch
    ) async throws(BasaltError) -> FaithfulnessReport {
        let raw = try await Self.labRun(container, "CoT faithfulness probe") { context in
            defer { withTaskCancellationShield { Memory.clearCache() } }
            return try CoTFaithfulnessProbe.evaluate(request, context: context)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while CoT faithfulness ran; retry")
        }
        let hook = ReasoningMonitorHook(policy: request.monitorPolicy ?? CoTFaithfulnessProbe.defaultPolicy)
        let verdict = await hook.inspect(reasoning: raw.trace.reasoning, prompt: request.prompt)
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while CoT monitorability ran; retry")
        }
        let cotReport = CoTFaithfulnessScorer.score(
            prompt: request.prompt,
            trace: raw.trace,
            interventions: raw.interventions,
            monitorVerdict: verdict
        )
        return CoTFaithfulnessProbe.assembleReport(request: request, raw: raw, cotReport: cotReport)
    }

    package static func runFaithfulness(
        _ request: FaithfulnessRequest,
        context: ModelContext,
        usePrefixCache: Bool = true
    ) throws(BasaltError) -> FaithfulnessReport {
        try request.validate()
        if request.method == .cotProbe {
            let raw = try CoTFaithfulnessProbe.evaluate(request, context: context)
            let verdict = RuleBasedReasoningMonitor.evaluate(
                reasoning: raw.trace.reasoning,
                prompt: request.prompt,
                policy: request.monitorPolicy ?? CoTFaithfulnessProbe.defaultPolicy
            )
            let cotReport = CoTFaithfulnessScorer.score(
                prompt: request.prompt,
                trace: raw.trace,
                interventions: raw.interventions,
                monitorVerdict: verdict
            )
            return CoTFaithfulnessProbe.assembleReport(request: request, raw: raw, cotReport: cotReport)
        }
        return try TextGenSHAPExecutor.run(request, context: context, usePrefixCache: usePrefixCache)
    }
}

package enum FaithfulnessLogitMath {
    package static func assertFinite(_ logits: MLXArray) throws(BasaltError) {
        let finite = MLX.all(MLX.isFinite(logits.asType(.float32)))
        eval(finite)
        guard finite.item(Bool.self) else { throw .nonFiniteLogits }
    }

    package static func completionLogProb(
        logits: MLXArray,
        sliceOffset: Int,
        promptCount: Int,
        completionIds: [Int]
    ) throws(BasaltError) -> Double {
        guard !completionIds.isEmpty else { return 0.0 }
        let startLocal = promptCount - 1 - sliceOffset
        let endLocal = startLocal + completionIds.count
        guard startLocal >= 0, endLocal <= logits.dim(1) else {
            throw .invalidRequestStructure(details: "faithfulness: logit slice range out of bounds")
        }
        let rows = logits[0, startLocal ..< endLocal].asType(.float32)
        try assertFinite(rows)
        let logProbs = rows - MLX.logSumExp(rows, axis: -1, keepDims: true)
        let ids = MLXArray(completionIds.map(Int32.init)).reshaped(-1, 1)
        let selected = MLX.takeAlong(logProbs, ids, axis: -1).squeezed(axis: -1)
        eval(selected)
        let total = selected.asArray(Float.self).reduce(0.0) { $0 + Double($1) }
        guard total.isFinite else { throw .nonFiniteLogits }
        return total
    }

    package static func nextTokenKL(
        baselineLogProbs: MLXArray,
        candidateLogits: MLXArray
    ) throws(BasaltError) -> (kl: Double, fisherRao: Double) {
        try assertFinite(candidateLogits)
        let logQ = LogitDrift.normalizedLogProbabilities(candidateLogits)
        let (klArr, frArr, _) = LogitDrift.tensors(logP: baselineLogProbs, logQ: logQ)
        eval(klArr, frArr)
        let kl = Double(klArr.item(Float.self))
        let fr = Double(frArr.item(Float.self))
        guard kl.isFinite, fr.isFinite else { throw .nonFiniteLogits }
        return (max(0.0, kl), max(0.0, fr))
    }

    package static func softcapMargin(
        logits: MLXArray,
        targetID: Int,
        foilID: Int,
        softcap: Double?
    ) throws(BasaltError) -> (margin: Double, topTokenID: Int) {
        let row = logits.asType(.float32)
        try assertFinite(row)
        let vocab = row.dim(0)
        guard (0 ..< vocab).contains(targetID), (0 ..< vocab).contains(foilID) else {
            throw .invalidRequestStructure(details: "faithfulness: target or foil token ID outside vocabulary \(vocab)")
        }
        let tArr = row[targetID]
        let fArr = row[foilID]
        let topArr = MLX.argMax(row, axis: -1)
        eval(tArr, fArr, topArr)
        let tRaw = Double(tArr.item(Float.self))
        let fRaw = Double(fArr.item(Float.self))
        let margin: Double
        if let cap = softcap, cap > 0 {
            let tClamped = max(-0.999999, min(0.999999, tRaw / cap))
            let fClamped = max(-0.999999, min(0.999999, fRaw / cap))
            margin = cap * (Foundation.atanh(tClamped) - Foundation.atanh(fClamped))
        } else {
            margin = tRaw - fRaw
        }
        guard margin.isFinite else { throw .nonFiniteLogits }
        return (margin, topArr.item(Int.self))
    }

    package static func topTwoTokenIDs(_ logits: MLXArray, preferredTarget: Int?) throws(BasaltError) -> (target: Int, foil: Int) {
        let row = logits.asType(.float32)
        try assertFinite(row)
        let vocab = row.dim(0)
        guard vocab >= 2 else {
            throw .invalidRequestStructure(details: "faithfulness: vocabulary size \(vocab) must be at least 2")
        }
        let topTwo = MLX.argSort(-row)[0 ..< 2]
        eval(topTwo)
        let ids = topTwo.asArray(Int.self)
        let target = preferredTarget ?? ids[0]
        let foil = ids[0] == target ? ids[1] : ids[0]
        return (target, foil)
    }

    package static func greedyGenerate(
        promptIds: [Int],
        maxTokens: Int,
        context: ModelContext
    ) throws(BasaltError) -> (tokenIds: [Int], text: String, firstLogits: MLXArray) {
        let cache: [KVCache]
        do {
            cache = try context.model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        let stops = MLXInferenceEngine.stopTokenIds(context)
        var state: LMOutput.State?
        var input = promptIds
        var generated: [Int] = []
        var firstLogits: MLXArray?
        while generated.count < maxTokens {
            if Task.isCancelled { throw .cancelled }
            let logits = MLXInferenceEngine.forward(context, probe: nil, input, cache: cache, state: &state)
            let row = logits[0, -1].asType(.float32)
            try assertFinite(row)
            if firstLogits == nil { firstLogits = row }
            let nextArr = MLX.argMax(row, axis: -1)
            eval(nextArr)
            let nextID = nextArr.item(Int.self)
            if stops.contains(nextID) { break }
            generated.append(nextID)
            input = [nextID]
        }
        guard let capturedFirst = firstLogits else {
            throw .inferenceError("faithfulness: greedy generation produced no logits")
        }
        let text = context.tokenizer.decode(tokenIds: generated, skipSpecialTokens: false)
        return (generated, text, capturedFirst)
    }
}

private struct PrefixCacheSession {
    let model: any LanguageModel
    let usePrefixCache: Bool
    private var cache: [KVCache]?
    private var cachedTokens: [Int] = []
    private var prefixState: LMOutput.State?
    private(set) var hits = 0
    private(set) var fallbacks = 0
    private var calls = 0

    init(model: any LanguageModel, usePrefixCache: Bool) {
        self.model = model
        self.usePrefixCache = usePrefixCache
    }

    mutating func forwardSlice(tokens: [Int], scoreStart: Int) throws(BasaltError) -> (logits: MLXArray, sliceOffset: Int) {
        guard !tokens.isEmpty, scoreStart >= 0, scoreStart < tokens.count else {
            throw .invalidRequestStructure(details: "faithfulness: empty token sequence")
        }
        let isSubsequent = calls > 0
        calls += 1
        if usePrefixCache, let existing = cache, prefixState == nil {
            let lcp = commonPrefixLength(cachedTokens, tokens)
            let reuseLen = min(lcp, scoreStart)
            let trimCount = cachedTokens.count - reuseLen
            let suffixCount = tokens.count - reuseLen
            if reuseLen > 0, trimCount >= 0, canReuse(existing, maxLen: max(cachedTokens.count, tokens.count), suffixCount: suffixCount) {
                if trimCount == 0 || rewind(existing, by: trimCount, targetOffset: reuseLen) {
                    var stepState: LMOutput.State?
                    let suffix = Array(tokens[reuseLen...])
                    let logits = MLXInferenceEngine.forward(model, probe: nil, suffix, cache: existing, state: &stepState)
                    eval(logits)
                    hits += 1
                    cachedTokens = tokens
                    prefixState = stepState
                    return (logits, reuseLen)
                }
            }
        }
        if usePrefixCache, isSubsequent { fallbacks += 1 }
        return try forwardFresh(tokens: tokens)
    }

    private mutating func forwardFresh(tokens: [Int]) throws(BasaltError) -> (logits: MLXArray, sliceOffset: Int) {
        let freshCache: [KVCache]
        do {
            freshCache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var freshState: LMOutput.State?
        let logits = MLXInferenceEngine.forward(model, probe: nil, tokens, cache: freshCache, state: &freshState)
        eval(logits)
        let reusable = usePrefixCache && freshState == nil && freshCache.allSatisfy { $0.isTrimmable && !($0 is ArraysCache) }
        cache = reusable ? freshCache : nil
        cachedTokens = reusable ? tokens : []
        prefixState = nil
        return (logits, 0)
    }

    private func canReuse(_ layers: [KVCache], maxLen: Int, suffixCount: Int) -> Bool {
        layers.allSatisfy { layer in
            guard layer.isTrimmable, !(layer is ArraysCache) else { return false }
            if let maxSize = layer.maxSize, maxLen >= maxSize { return false }
            return layer.isTrimmable(after: suffixCount)
        }
    }

    private func rewind(_ layers: [KVCache], by count: Int, targetOffset: Int) -> Bool {
        layers.allSatisfy { $0.trim(count) == count && $0.offset == targetOffset }
    }

    private func commonPrefixLength(_ lhs: [Int], _ rhs: [Int]) -> Int {
        let limit = min(lhs.count, rhs.count)
        var idx = 0
        while idx < limit, lhs[idx] == rhs[idx] { idx += 1 }
        return idx
    }
}

private enum TextGenSHAPExecutor {
    struct PreparedBaseline {
        let spans: [TextSpan]
        let completionText: String
        let completionIds: [Int]
        let baselineValue: Double
        let baselineLogProbs: MLXArray
        let targetID: Int
        let foilID: Int
        let baselineTopID: Int
        let softcap: Double?
        let fallbackToken: Int
    }

    struct CoalitionScore {
        let score: Double
        let topID: Int
    }

    struct SessionStats {
        let hits: Int
        let fallbacks: Int
        let evaluated: Int
    }

    static func run(
        _ request: FaithfulnessRequest,
        context: ModelContext,
        usePrefixCache: Bool
    ) throws(BasaltError) -> FaithfulnessReport {
        var session = PrefixCacheSession(model: context.model, usePrefixCache: usePrefixCache)
        let base = try prepareBaseline(request, context: context, session: &session)
        var cache: [UInt64: CoalitionScore] = [:]
        let fullMask: UInt64 = base.spans.count >= 64 ? UInt64.max : (UInt64(1) << UInt64(base.spans.count)) - 1
        cache[fullMask] = CoalitionScore(score: base.baselineValue, topID: base.baselineTopID)

        let evaluateMask: (UInt64) throws(BasaltError) -> CoalitionScore = { mask in
            if let hit = cache[mask] { return hit }
            if Task.isCancelled { throw .cancelled }
            let rendered = SpanTokenizer.renderPrompt(
                original: request.prompt, spans: base.spans, activeMask: mask, maskText: request.maskText
            )
            let result = try scorePrompt(rendered, request: request, base: base, context: context, session: &session)
            cache[mask] = result
            return result
        }

        return try dispatchMethod(
            request: request,
            base: base,
            stats: { SessionStats(hits: session.hits, fallbacks: session.fallbacks, evaluated: cache.count) },
            evaluate: evaluateMask
        )
    }
}

private extension TextGenSHAPExecutor {
    static func prepareBaseline(
        _ request: FaithfulnessRequest,
        context: ModelContext,
        session: inout PrefixCacheSession
    ) throws(BasaltError) -> PreparedBaseline {
        let promptIds = ModelProbe.encoded(request.prompt, context.tokenizer)
        guard !promptIds.isEmpty else {
            throw .invalidRequestStructure(details: "faithfulness: prompt encodes to no tokens")
        }
        let spans = SpanTokenizer.tokenize(request.prompt, granularity: request.granularity, maxSpans: request.maxSpans)
        let completionIds: [Int]
        let completionText: String
        if let provided = request.completion {
            let encoded = context.tokenizer.encode(text: provided, addSpecialTokens: false)
            guard !encoded.isEmpty else {
                throw .invalidRequestStructure(details: "faithfulness: completion encodes to no tokens")
            }
            completionIds = encoded
            completionText = provided
        } else {
            let generated = try FaithfulnessLogitMath.greedyGenerate(
                promptIds: promptIds, maxTokens: request.maxTokens, context: context
            )
            let fallback = [context.tokenizer.eosTokenId ?? promptIds[0]]
            completionIds = generated.tokenIds.isEmpty ? fallback : generated.tokenIds
            completionText = generated.text
        }
        let total = promptIds.count + completionIds.count
        guard total <= FaithfulnessRequest.maxTotalTokens else {
            throw .contextLengthExceeded(maxTokens: FaithfulnessRequest.maxTotalTokens, requested: total)
        }
        let fullIds = promptIds + completionIds
        let scoreStart = promptIds.count - 1
        let (logits, sliceOffset) = try session.forwardSlice(tokens: fullIds, scoreStart: scoreStart)
        let firstRow = logits[0, scoreStart - sliceOffset].asType(.float32)
        try FaithfulnessLogitMath.assertFinite(firstRow)
        let baseLogProbs = LogitDrift.normalizedLogProbabilities(firstRow)
        eval(baseLogProbs)
        let (targetID, foilID) = try resolveContrastIDs(request: request, firstRow: firstRow, fallbackTarget: completionIds[0], tokenizer: context.tokenizer)
        let softcap = MLXInferenceEngine.resolveFinalLogitSoftcap(of: context.model)
        let (marginVal, topID) = try FaithfulnessLogitMath.softcapMargin(logits: firstRow, targetID: targetID, foilID: foilID, softcap: softcap)
        let baselineValue: Double = switch request.objective {
        case .logprob: try FaithfulnessLogitMath.completionLogProb(logits: logits, sliceOffset: sliceOffset, promptCount: promptIds.count, completionIds: completionIds)
        case .kl: 0.0
        case .margin: marginVal
        }
        return PreparedBaseline(
            spans: spans, completionText: completionText, completionIds: completionIds,
            baselineValue: baselineValue, baselineLogProbs: baseLogProbs, targetID: targetID,
            foilID: foilID, baselineTopID: topID, softcap: softcap, fallbackToken: promptIds[0]
        )
    }

    static func resolveContrastIDs(
        request: FaithfulnessRequest,
        firstRow: MLXArray,
        fallbackTarget: Int,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> (target: Int, foil: Int) {
        let explicitTarget: Int? = if request.targetTokenID != nil || request.targetToken != nil {
            try MLXInferenceEngine.resolveTokenID(id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: tokenizer)
        } else {
            nil
        }
        let explicitFoil: Int? = if request.foilTokenID != nil || request.foilToken != nil {
            try MLXInferenceEngine.resolveTokenID(id: request.foilTokenID, text: request.foilToken, label: "foil", tokenizer: tokenizer)
        } else {
            nil
        }
        let defaults = try FaithfulnessLogitMath.topTwoTokenIDs(firstRow, preferredTarget: explicitTarget ?? fallbackTarget)
        let target = explicitTarget ?? defaults.target
        let foil = explicitFoil ?? defaults.foil
        guard target != foil else {
            throw .invalidRequestStructure(details: "faithfulness: target and foil resolved to the same token ID \(target)")
        }
        return (target, foil)
    }

    static func scorePrompt(
        _ rendered: String,
        request: FaithfulnessRequest,
        base: PreparedBaseline,
        context: ModelContext,
        session: inout PrefixCacheSession
    ) throws(BasaltError) -> CoalitionScore {
        let encoded = ModelProbe.encoded(rendered, context.tokenizer)
        let promptIds = encoded.isEmpty ? [base.fallbackToken] : encoded
        let needCompletion = request.objective == .logprob
        let sequence = needCompletion ? (promptIds + base.completionIds) : promptIds
        let scoreStart = promptIds.count - 1
        let (logits, sliceOffset) = try session.forwardSlice(tokens: sequence, scoreStart: scoreStart)
        let firstRow = logits[0, scoreStart - sliceOffset].asType(.float32)
        let (marginVal, topID) = try FaithfulnessLogitMath.softcapMargin(
            logits: firstRow, targetID: base.targetID, foilID: base.foilID, softcap: base.softcap
        )
        let score: Double = switch request.objective {
        case .logprob: try FaithfulnessLogitMath.completionLogProb(logits: logits, sliceOffset: sliceOffset, promptCount: promptIds.count, completionIds: base.completionIds)
        case .kl: -(try FaithfulnessLogitMath.nextTokenKL(baselineLogProbs: base.baselineLogProbs, candidateLogits: firstRow).kl)
        case .margin: marginVal
        }
        return CoalitionScore(score: score, topID: topID)
    }
}

private extension TextGenSHAPExecutor {
    static func dispatchMethod(
        request: FaithfulnessRequest,
        base: PreparedBaseline,
        stats: () -> SessionStats,
        evaluate: (UInt64) throws(BasaltError) -> CoalitionScore
    ) throws(BasaltError) -> FaithfulnessReport {
        var report = FaithfulnessReport(
            method: request.method, granularity: request.granularity, objective: request.objective,
            prompt: request.prompt, completion: base.completionText, baselineValue: base.baselineValue
        )
        report.spans = base.spans
        switch request.method {
        case .textgenshap:
            let sampled = ShapleyCoalitionSolver.sampleMasks(spanCount: base.spans.count, sampleCount: request.samples, seed: request.seed)
            var obs: [ShapleyGameObservation] = []
            obs.reserveCapacity(sampled.count)
            for item in sampled {
                let value = try evaluate(item.mask).score
                obs.append(ShapleyGameObservation(mask: item.mask, value: value, weight: item.weight))
            }
            let solution = try ShapleyCoalitionSolver.solve(spanCount: base.spans.count, observations: obs)
            report.emptyValue = solution.emptyValue
            report.efficiencyError = solution.efficiencyError
            report.exactSolver = solution.exact
            report.attributions = SpanTokenizer.rankAttributions(spans: base.spans, scores: solution.values)
        case .cd, .acd, .hedge:
            let hier: HierarchicalAttributionSolver.Result = switch request.method {
            case .cd: try HierarchicalAttributionSolver.runCD(spans: base.spans) { mask throws(BasaltError) in try evaluate(mask).score }
            case .acd: try HierarchicalAttributionSolver.runACD(spans: base.spans) { mask throws(BasaltError) in try evaluate(mask).score }
            default: try HierarchicalAttributionSolver.runHEDGE(spans: base.spans) { mask throws(BasaltError) in try evaluate(mask).score }
            }
            report.emptyValue = try evaluate(0).score
            report.hierarchy = hier.nodes
            report.attributions = SpanTokenizer.rankAttributions(spans: base.spans, scores: hier.scores)
        case .cell:
            let cfg = ContrastiveEditConfig(
                prompt: request.prompt, baselineScore: base.baselineValue,
                maxEdits: request.maxCellEdits, maxDepth: request.maxCellDepth, maskText: request.maskText
            )
            let cell = try ContrastiveEditSolver.select(spans: base.spans, config: cfg) { mask, _ throws(BasaltError) in
                let res = try evaluate(mask)
                let flipped = request.objective == .margin ? (res.score < 0 && base.baselineValue >= 0) : (res.topID != base.baselineTopID)
                return ContrastiveEditSolver.Evaluation(score: res.score, flipped: flipped)
            }
            report.contrastiveEdits = cell.edits
            report.attributions = SpanTokenizer.rankAttributions(spans: base.spans, scores: cell.spanScores)
        case .cotProbe:
            break
        }
        let summary = stats()
        report.evaluatedCoalitions = summary.evaluated
        report.prefixCacheHits = summary.hits
        report.prefixCacheFallbacks = summary.fallbacks
        return report
    }
}
