import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MLXInferenceEngine {
    public func runRewardSHAP(_ request: RewardSHAPRequest) async throws(BasaltError) -> RewardSHAPReport {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        let epoch = modelEpoch
        try request.validate()
        let report = try await Self.labRun(container, "reward SHAP") { context in
            try SHAPRMExplainer.run(request, context: context)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while reward SHAP ran; retry")
        }
        return report
    }
}

public enum SHAPRMExplainer {
    struct TokenizedDialogue {
        let tokens: [Int32]
        let promptTokenCount: Int
        let segments: [DialogueSegment]
        let tokenRanges: [Range<Int>]
    }

    public static func run(
        _ request: RewardSHAPRequest,
        context: ModelContext,
        injectedHead: (any RewardSHAPScoringHead)? = nil
    ) throws(BasaltError) -> RewardSHAPReport {
        try request.validate()
        let tokenized = try tokenizeDialogue(request, tokenizer: context.tokenizer)
        try request.validateFeatureCount(tokenized.segments.count)
        let plan = try ShapleyRegressionCore.buildPlan(
            featureCount: tokenized.segments.count,
            estimator: request.estimator.regressionMode,
            samples: request.samples,
            seed: request.seed
        )
        try request.validateComputeBudget(
            plannedEvaluations: plan.evaluationCount,
            tokenSeqLen: tokenized.tokens.count
        )
        let baselineID = resolveBaselineTokenID(request.baseline, tokenizer: context.tokenizer)
        let coalitionRows = buildCoalitionRows(
            plan: plan,
            tokenized: tokenized,
            baselineTokenID: baselineID
        )
        let (valuesByMask, fullConcepts) = try evaluateCoalitions(
            request: request,
            model: context.model,
            tokenized: tokenized,
            plan: plan,
            coalitionRows: coalitionRows,
            injectedHead: injectedHead
        )
        let solution = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: valuesByMask)
        return assembleReport(
            request: request,
            tokenized: tokenized,
            solution: solution,
            rawConcepts: fullConcepts
        )
    }

    static func resolveBaselineTokenID(
        _ baseline: RewardSHAPBaseline,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> Int32 {
        let padFallback: () -> Int32 = {
            for token in ["<pad>", "[PAD]", "<|pad|>", "<|endoftext|>"] {
                if let id = tokenizer.convertTokenToId(token), id >= 0 { return Int32(id) }
            }
            if let eos = tokenizer.eosTokenId, eos >= 0 { return Int32(eos) }
            return 0
        }
        switch baseline {
        case .pad:
            return padFallback()
        case .mask:
            for token in ["<mask>", "[MASK]", "<|mask|>"] {
                if let id = tokenizer.convertTokenToId(token), id >= 0 { return Int32(id) }
            }
            if let unk = tokenizer.unknownTokenId, unk >= 0 { return Int32(unk) }
            return padFallback()
        case .neutral:
            for probe in [" ", ".", "the"] {
                if let id = tokenizer.encode(text: probe, addSpecialTokens: false).first, id >= 0 {
                    return Int32(id)
                }
            }
            return padFallback()
        }
    }
}

extension SHAPRMExplainer {
    private static func tokenizeDialogue(
        _ request: RewardSHAPRequest,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> TokenizedDialogue {
        let segmentation = try DialogueSegmenter.segmentWithContext(
            prompt: request.prompt,
            response: request.response,
            granularity: request.granularity,
            customSpans: request.spans
        )
        var tokens: [Int32] = []
        if let bos = leadingBOSToken(from: segmentation.pieces, tokenizer: tokenizer) {
            tokens.append(Int32(bos))
        }
        var segmentTokenBounds = Array<Range<Int>?>(repeating: nil, count: segmentation.segments.count)
        var promptTokenCount = tokens.count
        for piece in segmentation.pieces {
            let encoded = tokenizer.encode(text: piece.text, addSpecialTokens: false)
            let start = tokens.count
            for id in encoded { tokens.append(Int32(max(0, id))) }
            let end = tokens.count
            if piece.section == .prompt { promptTokenCount = end }
            if let segIdx = piece.segmentIndex, end > start {
                segmentTokenBounds[segIdx] = start ..< end
            }
        }
        var activeSegments: [DialogueSegment] = []
        var activeRanges: [Range<Int>] = []
        for (idx, seg) in segmentation.segments.enumerated() {
            if let range = segmentTokenBounds[idx] {
                activeSegments.append(seg)
                activeRanges.append(range)
            }
        }
        guard !activeSegments.isEmpty else {
            throw .invalidRequestStructure(details: "reward_shap: no segments produced non-empty tokens")
        }
        guard tokens.count <= request.maxSeqLen else {
            throw .invalidRequestStructure(
                details: "reward_shap: tokenized length \(tokens.count) exceeds maxSeqLen \(request.maxSeqLen)"
            )
        }
        let responseTokenCount = tokens.count - promptTokenCount
        if request.source == .implicitDPO {
            guard promptTokenCount >= 1, responseTokenCount >= 1 else {
                throw .invalidRequestStructure(
                    details: "reward_shap: implicit_dpo requires at least 1 prompt token and 1 response token"
                )
            }
        }
        return TokenizedDialogue(
            tokens: tokens,
            promptTokenCount: promptTokenCount,
            segments: activeSegments,
            tokenRanges: activeRanges
        )
    }

    private static func leadingBOSToken(
        from pieces: [DialoguePiece],
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> Int? {
        guard let firstText = pieces.first(where: { !$0.text.isEmpty })?.text else { return nil }
        let raw = tokenizer.encode(text: firstText, addSpecialTokens: false)
        let withBOS = WhiteningCalibrator.encodeWithBOS(firstText, tokenizer: tokenizer)
        if withBOS.count == raw.count + 1, let bos = withBOS.first {
            return bos
        }
        return nil
    }

    private static func buildCoalitionRows(
        plan: ShapleySamplingPlan,
        tokenized: TokenizedDialogue,
        baselineTokenID: Int32
    ) -> [[Int32]] {
        let base = tokenized.tokens
        var rows: [[Int32]] = []
        rows.reserveCapacity(plan.uniqueCoalitions.count)
        for coalition in plan.uniqueCoalitions {
            var row = base
            for (segIdx, range) in tokenized.tokenRanges.enumerated() where !coalition.contains(segIdx) {
                for pos in range { row[pos] = baselineTokenID }
            }
            rows.append(row)
        }
        return rows
    }
}

extension SHAPRMExplainer {
    private static func evaluateCoalitions(
        request: RewardSHAPRequest,
        model: any LanguageModel,
        tokenized: TokenizedDialogue,
        plan: ShapleySamplingPlan,
        coalitionRows: [[Int32]],
        injectedHead: (any RewardSHAPScoringHead)?
    ) throws(BasaltError) -> (values: [UInt64: Double], concepts: [RewardConceptContribution]?) {
        let wasTraining = model.training
        model.train(false)
        defer { model.train(wasTraining) }
        switch request.source {
        case .rewardHead, .sarmHead:
            return try evaluateWithHead(
                request: request,
                model: model,
                plan: plan,
                coalitionRows: coalitionRows,
                injectedHead: injectedHead
            )
        case .implicitDPO:
            let values = try evaluateImplicitDPO(
                request: request,
                model: model,
                tokenized: tokenized,
                plan: plan,
                coalitionRows: coalitionRows
            )
            return (values, nil)
        }
    }

    private static func evaluateWithHead(
        request: RewardSHAPRequest,
        model: any LanguageModel,
        plan: ShapleySamplingPlan,
        coalitionRows: [[Int32]],
        injectedHead: (any RewardSHAPScoringHead)?
    ) throws(BasaltError) -> (values: [UInt64: Double], concepts: [RewardConceptContribution]?) {
        guard let norm = MultiHeadDecisionEngine.finalNorm(of: model) else {
            throw .invalidRequestStructure(details: "reward_shap: model exposes no final normalization layer for ForwardProbe")
        }
        let hiddenDim = try probeHiddenDim(model: model)
        let head: any RewardSHAPScoringHead
        if let injectedHead {
            guard injectedHead.expectedInputDim == hiddenDim else {
                throw .invalidRequestStructure(
                    details: "reward_shap: injected head inputDim \(injectedHead.expectedInputDim) does not match model hiddenDim \(hiddenDim)"
                )
            }
            head = injectedHead
        } else {
            guard let headPath = request.headPath else {
                throw .invalidRequestStructure(details: "reward_shap: missing headPath for \(request.source.rawValue)")
            }
            head = try RewardSHAPHeadLoader.load(source: request.source, path: headPath, expectedHiddenDim: hiddenDim)
        }
        let fullMask = ShapleyRegressionCore.fullMask(featureCount: plan.featureCount)
        var values: [UInt64: Double] = [:]
        values.reserveCapacity(plan.uniqueCoalitions.count)
        var fullConcepts: [RewardConceptContribution]?
        for start in stride(from: 0, to: coalitionRows.count, by: request.batchSize) {
            if Task.isCancelled { throw .cancelled }
            let end = min(coalitionRows.count, start + request.batchSize)
            let batchHidden = try extractLastHiddenBatch(
                model: model,
                norm: norm,
                rows: Array(coalitionRows[start ..< end])
            )
            let outputs = try head.scoreBatch(hidden: batchHidden, topK: request.topK, extractConcepts: false)
            for (offset, output) in outputs.enumerated() {
                let mask = plan.uniqueCoalitions[start + offset].mask
                values[mask] = output.score
                if mask == fullMask {
                    if let existing = output.conceptContributions {
                        fullConcepts = existing
                    } else if request.source == .sarmHead || injectedHead != nil {
                        let fullOutput = try head.score(hidden: batchHidden[offset], topK: request.topK)
                        fullConcepts = fullOutput.conceptContributions
                    }
                }
            }
            Memory.clearCache()
        }
        return (values, fullConcepts)
    }

    private static func evaluateImplicitDPO(
        request: RewardSHAPRequest,
        model: any LanguageModel,
        tokenized: TokenizedDialogue,
        plan: ShapleySamplingPlan,
        coalitionRows: [[Int32]]
    ) throws(BasaltError) -> [UInt64: Double] {
        let policyLogProbs = try computeResponseLogProbSums(
            model: model,
            rows: coalitionRows,
            promptTokenCount: tokenized.promptTokenCount,
            batchSize: request.batchSize
        )
        if Task.isCancelled { throw .cancelled }
        let refResult: Result<[Double], BasaltError> = withTaskCancellationShield {
            defer {
                QATAdapterApplicator.invalidateInferenceCache(in: model)
                model.invalidateCompiledTraces()
            }
            return ADPOTrainer.withReferencePolicy(in: model) {
                QATAdapterApplicator.invalidateInferenceCache(in: model)
                model.invalidateCompiledTraces()
                do throws(BasaltError) {
                    return .success(try computeResponseLogProbSums(
                        model: model,
                        rows: coalitionRows,
                        promptTokenCount: tokenized.promptTokenCount,
                        batchSize: request.batchSize
                    ))
                } catch {
                    return .failure(error)
                }
            }
        }
        let refLogProbs = try refResult.get()
        var values: [UInt64: Double] = [:]
        values.reserveCapacity(plan.uniqueCoalitions.count)
        for (idx, coalition) in plan.uniqueCoalitions.enumerated() {
            let reward = request.dpoBeta * (policyLogProbs[idx] - refLogProbs[idx])
            guard reward.isFinite else {
                throw .inferenceError("reward_shap: implicit_dpo reward became non-finite for coalition \(coalition.mask)")
            }
            values[coalition.mask] = reward
        }
        return values
    }
}

extension SHAPRMExplainer {
    private static func probeHiddenDim(model: any LanguageModel) throws(BasaltError) -> Int {
        let probeTokens = MLXArray([Int32(0), Int32(0)]).reshaped([1, 2])
        let probe = FinalResidual()
        _ = try forwardBatch(model: model, tokens: probeTokens, probe: probe)
        guard let residual = probe.hidden, residual.ndim >= 2, residual.dim(-1) > 0 else {
            throw .invalidRequestStructure(details: "reward_shap: model reported no residual hidden states to ForwardProbe")
        }
        let dim = residual.dim(-1)
        Memory.clearCache()
        return dim
    }

    private static func extractLastHiddenBatch(
        model: any LanguageModel,
        norm: any UnaryLayer,
        rows: [[Int32]]
    ) throws(BasaltError) -> MLXArray {
        let batch = rows.count
        let seqLen = rows[0].count
        let input = MLXArray(rows.flatMap { $0 }).reshaped([batch, seqLen])
        let probe = FinalResidual()
        _ = try forwardBatch(model: model, tokens: input, probe: probe)
        guard let residual = probe.hidden else {
            throw .invalidRequestStructure(details: "reward_shap: model reported no residual hidden states during batch forward")
        }
        let lastSlice: MLXArray
        if residual.ndim == 3 {
            lastSlice = residual[0 ..< batch, (seqLen - 1) ..< seqLen]
            return norm(lastSlice).squeezed(axis: 1).asType(.float32)
        }
        guard residual.ndim == 2, batch == 1 else {
            throw .inferenceError("reward_shap: unexpected residual shape \(residual.shape) for batch \(batch)")
        }
        lastSlice = residual[(seqLen - 1) ..< seqLen, 0...]
        return norm(lastSlice).asType(.float32)
    }

    private static func computeResponseLogProbSums(
        model: any LanguageModel,
        rows: [[Int32]],
        promptTokenCount: Int,
        batchSize: Int
    ) throws(BasaltError) -> [Double] {
        let seqLen = rows[0].count
        let responseLen = seqLen - promptTokenCount
        var sums: [Double] = []
        sums.reserveCapacity(rows.count)
        for start in stride(from: 0, to: rows.count, by: batchSize) {
            if Task.isCancelled { throw .cancelled }
            let end = min(rows.count, start + batchSize)
            let slice = Array(rows[start ..< end])
            let batch = slice.count
            let input = MLXArray(slice.flatMap { $0 }).reshaped([batch, seqLen])
            let logits = try forwardBatch(model: model, tokens: input, probe: nil)
            let predLogits = logits[0 ..< batch, (promptTokenCount - 1) ..< (seqLen - 1), 0...].asType(.float32)
            let targets = input[0 ..< batch, promptTokenCount ..< seqLen].reshaped([batch, responseLen, 1])
            let targetLogits = takeAlong(predLogits, targets, axis: -1).squeezed(axis: -1)
            let tokenLogProbs = targetLogits - logSumExp(predLogits, axis: -1)
            let batchSums = tokenLogProbs.sum(axis: -1)
            eval(batchSums)
            for value in batchSums.asArray(Float.self) {
                let d = Double(value)
                guard d.isFinite else {
                    throw .nonFiniteLogits
                }
                sums.append(d)
            }
            Memory.clearCache()
        }
        return sums
    }

    private static func forwardBatch(
        model: any LanguageModel,
        tokens: MLXArray,
        probe: (any ForwardProbe)?
    ) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        if let probe, let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(tokens, cache: cache, probe: probe)
        }
        var state: LMOutput.State?
        return withBasaltForwardProbe(probe) {
            let output = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
            state = output.state
            return output.logits
        }
    }

    private static func assembleReport(
        request: RewardSHAPRequest,
        tokenized: TokenizedDialogue,
        solution: ShapleySolution,
        rawConcepts: [RewardConceptContribution]?
    ) -> RewardSHAPReport {
        var rankByIndex = Array(repeating: 0, count: tokenized.segments.count)
        for (rankOffset, featureIdx) in solution.topFeatureOrder.enumerated() {
            rankByIndex[featureIdx] = rankOffset + 1
        }
        let segments = tokenized.segments.enumerated().map { idx, seg in
            RewardSHAPSegment(
                index: idx,
                segment: seg,
                tokenRange: tokenized.tokenRanges[idx],
                shapleyValue: solution.mainEffects[idx],
                rank: rankByIndex[idx]
            )
        }
        let interactions = solution.pairwiseInteractions.prefix(request.topK).map { pair in
            RewardSHAPInteraction(
                firstIndex: pair.first,
                secondIndex: pair.second,
                firstLabel: tokenized.segments[pair.first].label,
                secondLabel: tokenized.segments[pair.second].label,
                interactionValue: pair.value
            )
        }
        let concepts = rawConcepts.map { items in
            Array(items.sorted { lhs, rhs in
                let absL = abs(lhs.contribution)
                let absR = abs(rhs.contribution)
                if absL != absR { return absL > absR }
                if lhs.contribution != rhs.contribution { return lhs.contribution > rhs.contribution }
                return lhs.featureIndex < rhs.featureIndex
            }.prefix(request.topK))
        }
        return RewardSHAPReport(
            request: request,
            solution: solution,
            tokenSequenceLength: tokenized.tokens.count,
            segments: segments,
            interactions: Array(interactions),
            topConcepts: concepts
        )
    }
}
