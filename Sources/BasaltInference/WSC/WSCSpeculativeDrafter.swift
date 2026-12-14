import BasaltCore
import BasaltWSC
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct SamplingSpecification: Sendable, Equatable {
    package let temperature: Float
    package let topP: Float
    package let topK: Int
    package let minP: Float
    package let seed: UInt64?

    package init(
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        seed: UInt64? = nil
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.seed = seed
    }

    package init(parameters: GenerateParameters) {
        self.init(
            temperature: parameters.temperature,
            topP: parameters.topP,
            topK: parameters.topK,
            minP: parameters.minP,
            seed: parameters.seed)
    }

    package var isGreedy: Bool { temperature <= 0 }
}

enum WSCDraftTier: Sendable, Equatable {
    case promptLookup
    case bwstTier1
    case recycling
}

struct WSCSparseCandidate: Sendable, Equatable {
    let tokenID: Int
    let probability: Double
}

struct WSCSparseDraftDistribution: Sendable, Equatable {
    let candidates: [WSCSparseCandidate]

    init?(entry: WSCContextEntry, temperature: Float, vocabularySize: Int) {
        guard entry.header.contextCount > 0 else { return nil }
        let rawCount = min(Int(entry.header.count), BWSTFormat.maxContinuations)
        guard rawCount > 0 else { return nil }
        var ids: [Int] = []
        var logProbs: [Double] = []
        ids.reserveCapacity(rawCount)
        logProbs.reserveCapacity(rawCount)
        for index in 0 ..< rawCount {
            let item = entry.entries[index]
            let tokenID = Int(item.tokenID)
            let logProb = Double(item.logProb)
            guard tokenID >= 0, (vocabularySize <= 0 || tokenID < vocabularySize), logProb.isFinite else {
                continue
            }
            if let existing = ids.firstIndex(of: tokenID) {
                logProbs[existing] = Self.logAddExp(logProbs[existing], logProb)
            } else {
                ids.append(tokenID)
                logProbs.append(logProb)
            }
        }
        guard !ids.isEmpty else { return nil }
        if temperature <= 0 {
            let bestIndex = Self.bestCandidateIndex(ids: ids, scores: logProbs)
            self.candidates = [WSCSparseCandidate(tokenID: ids[bestIndex], probability: 1.0)]
            return
        }
        guard let normalized = Self.softmax(ids: ids, logProbs: logProbs, temperature: temperature) else { return nil }
        self.candidates = normalized
    }

    func probability(of tokenID: Int) -> Double {
        for candidate in candidates where candidate.tokenID == tokenID {
            return candidate.probability
        }
        return 0
    }

    var primaryToken: Int {
        candidates[0].tokenID
    }

    func sample(unitRandom u: Double) -> Int {
        var cumulative = 0.0
        for candidate in candidates {
            cumulative += candidate.probability
            if cumulative > u {
                return candidate.tokenID
            }
        }
        return candidates[candidates.count - 1].tokenID
    }

    private static func bestCandidateIndex(ids: [Int], scores: [Double]) -> Int {
        var bestIdx = 0
        for index in 1 ..< ids.count {
            if scores[index] > scores[bestIdx] || (scores[index] == scores[bestIdx] && ids[index] < ids[bestIdx]) {
                bestIdx = index
            }
        }
        return bestIdx
    }

    private static func softmax(ids: [Int], logProbs: [Double], temperature: Float) -> [WSCSparseCandidate]? {
        var maxLogProb = -Double.infinity
        for lp in logProbs where lp > maxLogProb {
            maxLogProb = lp
        }
        guard maxLogProb.isFinite else { return nil }
        let invTemp = 1.0 / Double(temperature)
        var exps = [Double](repeating: 0, count: logProbs.count)
        var sumExp = 0.0
        for index in logProbs.indices {
            let diff = logProbs[index] - maxLogProb
            let value = diff == 0 ? 1.0 : (invTemp.isFinite ? Foundation.exp(diff * invTemp) : 0.0)
            exps[index] = value
            sumExp += value
        }
        guard sumExp.isFinite, sumExp > 0 else { return nil }
        var result: [WSCSparseCandidate] = []
        result.reserveCapacity(ids.count)
        for index in ids.indices {
            result.append(WSCSparseCandidate(tokenID: ids[index], probability: exps[index] / sumExp))
        }
        return result
    }

    private static func logAddExp(_ lhs: Double, _ rhs: Double) -> Double {
        let hi = max(lhs, rhs)
        let lo = min(lhs, rhs)
        guard hi.isFinite else { return hi }
        return hi + Foundation.log1p(Foundation.exp(lo - hi))
    }
}

struct WSCDraftPlan {
    let tokens: [Int]
    let tier: WSCDraftTier
    let wscSteps: [WSCSparseDraftDistribution]
    let tier1Queries: Int
}

struct WSCSpeculativeDrafter {
    let archive: any WSCArchiveLookup
    let sampling: SamplingSpecification?
    let warmsTier1OnCommit: Bool
    private(set) var vocabularySize: Int = 0
    private var rng: SplitMix64

    init(
        archive: any WSCArchiveLookup,
        sampling: SamplingSpecification?,
        warmsTier1OnCommit: Bool = false
    ) {
        self.archive = archive
        self.sampling = sampling
        self.warmsTier1OnCommit = warmsTier1OnCommit
        let seedValue = sampling?.seed ?? UInt64.random(in: 1 ... UInt64.max)
        self.rng = SplitMix64(seed: seedValue)
    }

    mutating func setVocabularySize(_ count: Int) {
        vocabularySize = max(0, count)
    }

    static func supports(_ cache: [any KVCache], routesExperts: Bool) -> Bool {
        guard !routesExperts else { return false }
        guard !cache.contains(where: {
            $0 is PagedKVCache || $0 is RWKV7LayerCache || $0 is XLSTMLayerCache || $0 is FastWeightLayerCache
        }) else {
            return false
        }
        return PromptCache(cache).isSharable
            || PromptLookupTokenIterator.stagesRounds(cache)
            || PromptLookupTokenIterator.isReplayableHybrid(cache)
    }

    static func canSampleTarget(sampling: SamplingSpecification?, sampler: any LogitSampler) -> Bool {
        sampling != nil || sampler is ArgMaxSampler
    }

    func resolvedSpecification(for sampler: any LogitSampler) -> SamplingSpecification? {
        if let sampling { return sampling }
        return sampler is ArgMaxSampler ? SamplingSpecification(temperature: 0) : nil
    }

    func predicts(after history: [Int]) -> Bool {
        lookupTier1Context(context: history).entry != nil
    }

    func warmTier1(after history: [Int]) {
        guard warmsTier1OnCommit else { return }
        let lower = max(1, archive.minOrder - 1)
        let upper = min(history.count, archive.maxOrder - 1, archive.tier1MaxOrder - 1)
        guard upper >= lower else { return }
        for length in stride(from: upper, through: lower, by: -1) {
            let suffix = history.suffix(length).map { UInt32(clamping: $0) }
            archive.prefetchTier1(contextTokens: suffix)
        }
    }

    mutating func draft(after history: [Int], limit: Int) -> WSCDraftPlan? {
        guard limit > 0 else { return nil }
        let temperature = sampling?.temperature ?? 0
        var scratch = Array(history.suffix(max(1, min(archive.maxOrder, archive.tier1MaxOrder))))
        var tokens: [Int] = []
        var steps: [WSCSparseDraftDistribution] = []
        tokens.reserveCapacity(limit)
        steps.reserveCapacity(limit)
        var queries = 0
        for _ in 0 ..< limit {
            let lookup = lookupTier1Context(context: scratch)
            queries += lookup.queries
            guard let entry = lookup.entry,
                  let dist = WSCSparseDraftDistribution(
                      entry: entry,
                      temperature: temperature,
                      vocabularySize: vocabularySize)
            else {
                break
            }
            let nextToken = temperature <= 0 ? dist.primaryToken : dist.sample(unitRandom: nextUnitDouble())
            tokens.append(nextToken)
            steps.append(dist)
            scratch.append(nextToken)
        }
        guard !tokens.isEmpty else { return nil }
        return WSCDraftPlan(tokens: tokens, tier: .bwstTier1, wscSteps: steps, tier1Queries: queries)
    }

    mutating func verifyStep(
        logits rowLogits: MLXArray,
        draftToken: Int,
        draftDistribution: WSCSparseDraftDistribution,
        sampler: any LogitSampler
    ) -> (token: MLXArray, accepted: Bool) {
        guard let spec = resolvedSpecification(for: sampler), !spec.isGreedy else {
            let sampled = sampler.sample(logits: rowLogits)
            return (sampled, sampled.item(Int.self) == draftToken)
        }
        var probs = Self.targetProbabilities(logits: rowLogits, specification: spec)
        let pDraft = probs.indices.contains(draftToken) ? Double(probs[draftToken]) : 0
        let qDraft = draftDistribution.probability(of: draftToken)
        if qDraft > 0, pDraft.isFinite {
            let acceptance = min(1.0, pDraft / qDraft)
            if nextUnitDouble() < acceptance {
                return (MLXArray([Int32(draftToken)]), true)
            }
        }
        let picked = Self.sampleResidualInPlace(
            &probs,
            support: draftDistribution.candidates,
            unitRandom: nextUnitDouble())
        return (MLXArray([Int32(picked)]), false)
    }

    mutating func nextUnitDouble() -> Double {
        let bits = rng.next() >> 11
        return Double(bits) * (1.0 / 9_007_199_254_740_992.0)
    }
}

extension WSCSpeculativeDrafter {
    private func lookupTier1Context(context: [Int]) -> (entry: WSCContextEntry?, queries: Int) {
        let lower = max(1, archive.minOrder - 1)
        let upper = min(context.count, archive.maxOrder - 1, archive.tier1MaxOrder - 1)
        guard upper >= lower else { return (nil, 0) }
        var queries = 0
        for length in stride(from: upper, through: lower, by: -1) {
            let suffix = context.suffix(length).map { UInt32(clamping: $0) }
            queries += 1
            if let hit = archive.tryLookupTier1Sync(contextTokens: suffix) {
                return (hit, queries)
            }
        }
        return (nil, queries)
    }

    static func targetProbabilities(logits: MLXArray, specification: SamplingSpecification) -> [Float] {
        var current = logits.ndim == 1 ? logits[.newAxis] : logits.reshaped(1, logits.dim(-1))
        if current.dtype != .float32 {
            current = current.asType(.float32)
        }
        let usesTopP = specification.topP > 0 && specification.topP < 1
        let usesTopK = specification.topK > 0
        let usesMinP = specification.minP > 0
        if usesTopP || usesTopK || usesMinP {
            var logprobs = MLXNN.logSoftmax(current, axis: -1)
            if usesTopP {
                logprobs = applyTopP(logprobs, topP: specification.topP)
            }
            if usesMinP {
                logprobs = applyMinP(logprobs, minP: specification.minP)
            }
            if usesTopK {
                logprobs = applyTopK(logprobs, topK: specification.topK)
            }
            current = logprobs
        }
        let safeCurrent = MLX.where(isFinite(current), current, MLXArray(-Float.infinity))
        let maxVal = safeCurrent.max(axis: -1, keepDims: true)
        let hasFinite = isFinite(maxVal)
        let shifted = safeCurrent - MLX.where(hasFinite, maxVal, MLXArray(Float(0)))
        let invTemp = Float(1.0 / Double(specification.temperature))
        let scaled = invTemp.isFinite
            ? MLX.where(shifted .== Float(0), MLXArray(Float(0)), shifted * MLXArray(invTemp))
            : MLX.where(shifted .== Float(0), MLXArray(Float(0)), MLXArray(-Float.infinity))
        let rawProbs = softmax(scaled, axis: -1)
        let probs = MLX.where(hasFinite, rawProbs, MLXArray(Float(0))).reshaped(-1).asType(.float32)
        eval(probs)
        return probs.asArray(Float.self)
    }

    private static func applyTopP(_ logprobs: MLXArray, topP: Float) -> MLXArray {
        let negInf = MLXArray(-Float.infinity)
        let maxLogprob = logprobs.max(axis: -1, keepDims: true)
        let sortedIndices = argSort(logprobs, axis: -1)
        let sortedLogprobs = takeAlong(logprobs, sortedIndices, axis: -1)
        let cumulativeProbs = cumsum(exp(sortedLogprobs), axis: -1)
        let keep = (cumulativeProbs .> MLXArray(1 - topP)) .|| (sortedLogprobs .== maxLogprob)
        let filtered = MLX.where(keep, sortedLogprobs, negInf)
        return putAlong(logprobs, sortedIndices, values: filtered, axis: -1)
    }

    private static func applyMinP(_ logprobs: MLXArray, minP: Float) -> MLXArray {
        let negInf = MLXArray(-Float.infinity)
        let maxLogprob = logprobs.max(axis: -1, keepDims: true)
        let threshold = maxLogprob + MLXArray(Foundation.log(minP))
        let keep = (logprobs .>= threshold) .|| (logprobs .== maxLogprob)
        return MLX.where(keep, logprobs, negInf)
    }

    private static func applyTopK(_ logprobs: MLXArray, topK: Int) -> MLXArray {
        let vocabularySize = logprobs.dim(-1)
        guard topK < vocabularySize else { return logprobs }
        let negInf = MLXArray(-Float.infinity)
        let maskIndices = argPartition(-logprobs, kth: topK - 1, axis: -1)[0..., topK...]
        return putAlong(logprobs, maskIndices, values: negInf, axis: -1)
    }
}

extension WSCSpeculativeDrafter {
    static func sampleResidualInPlace(
        _ probs: inout [Float],
        support: [WSCSparseCandidate],
        unitRandom u: Double
    ) -> Int {
        let patch = subtractDraftSupport(&probs, support: support)
        var total = 1.0 + patch.deltaSum
        if !total.isFinite || total <= 1e-4 {
            total = sumPositiveProbs(probs)
        }
        guard total > 0 else {
            return fallbackOriginalMaxIndex(
                probs,
                supportBestIdx: patch.bestOrigIdx,
                supportBestVal: patch.bestOrigVal)
        }
        let safeU = u.isFinite ? min(max(0.0, u), 1.0 - 1e-16) : 0.0
        return samplePositiveIndex(probs, threshold: safeU * total)
    }

    private static func subtractDraftSupport(
        _ probs: inout [Float],
        support: [WSCSparseCandidate]
    ) -> (deltaSum: Double, bestOrigIdx: Int, bestOrigVal: Double) {
        var deltaSum = 0.0
        var bestOrigIdx = -1
        var bestOrigVal = -Double.infinity
        for candidate in support {
            let idx = candidate.tokenID
            guard probs.indices.contains(idx) else { continue }
            let orig = Double(probs[idx])
            let safeOrig = orig.isFinite && orig > 0 ? orig : 0
            if safeOrig > bestOrigVal || (safeOrig == bestOrigVal && (bestOrigIdx < 0 || idx < bestOrigIdx)) {
                bestOrigVal = safeOrig
                bestOrigIdx = idx
            }
            guard candidate.probability.isFinite, candidate.probability > 0 else { continue }
            let clipped = max(0.0, safeOrig - candidate.probability)
            probs[idx] = Float(clipped)
            deltaSum += clipped - safeOrig
        }
        return (deltaSum, bestOrigIdx, bestOrigVal)
    }

    private static func sumPositiveProbs(_ probs: [Float]) -> Double {
        var total = 0.0
        for value in probs where value.isFinite && value > 0 {
            total += Double(value)
        }
        return total
    }

    private static func samplePositiveIndex(_ probs: [Float], threshold: Double) -> Int {
        var cumulative = 0.0
        var lastPositive = 0
        for idx in probs.indices {
            let value = probs[idx]
            guard value.isFinite, value > 0 else { continue }
            lastPositive = idx
            cumulative += Double(value)
            if cumulative > threshold {
                return idx
            }
        }
        return lastPositive
    }

    private static func fallbackOriginalMaxIndex(
        _ probs: [Float],
        supportBestIdx: Int,
        supportBestVal: Double
    ) -> Int {
        var bestIndex = supportBestIdx
        var bestValue = supportBestVal
        for idx in probs.indices {
            let val = Double(probs[idx])
            if val.isFinite, val > bestValue || (val == bestValue && (bestIndex < 0 || idx < bestIndex)) {
                bestValue = val
                bestIndex = idx
            }
        }
        return bestIndex >= 0 ? bestIndex : 0
    }
}

extension PromptLookupTokenIterator {
    mutating func wscDraft(remaining: Int, dkeEmitting: Bool) -> WSCDraftPlan? {
        guard !dkeEmitting, backoffs.wsc.allowsDraft, var drafter = wscDrafter else {
            return nil
        }
        let limit = replaysRejections && backoffs.wsc.probing
            ? Self.replayedProbeLimit
            : backoffs.wsc.effectiveLimit(lookupOptions.draftConditions ?? .live)
        let capped = Swift.min(limit, remaining - 1, draftRoom)
        let plan = drafter.draft(after: history, limit: capped)
        wscDrafter = drafter
        return plan
    }

    mutating func verifySequentialSpeculative(logits: MLXArray, plan: WSCDraftPlan) -> [Int] {
        let successors = recyclesTokens ? argMax(logits, axis: -1) : nil
        if let successors { asyncEval(successors) }
        let remaining = maxTokens.map { $0 - tokenCount } ?? Int.max
        let draft = plan.tokens
        var emitted: [Int] = []
        emitted.reserveCapacity(draft.count + 1)
        for index in 0 ... draft.count {
            if index > 0 {
                DecodeHookPipeline.advanceSpeculativeStep(&processor, committedToken: emitted[index - 1], position: index)
            }
            let row = logits[index ..< index + 1]
            let stepOutcome = sampleSpeculativeRow(row: row, index: index, plan: plan)
            emitted.append(stepOutcome.token)
            if !stepOutcome.accepted || index == draft.count || stepOutcome.token != draft[index] {
                break
            }
            let forced = takeForcedTokens(limit: remaining - emitted.count)
            if !forced.isEmpty {
                queuedForced = forced
                break
            }
        }
        if let successors {
            recycle(after: [history[history.count - 1]] + draft, successors: successors.asArray(Int.self))
        }
        return emitted
    }

    private mutating func sampleSpeculativeRow(
        row: MLXArray,
        index: Int,
        plan: WSCDraftPlan
    ) -> (token: Int, accepted: Bool) {
        let draft = plan.tokens
        if index < draft.count, !plan.wscSteps.isEmpty, var drafter = wscDrafter {
            let processed = processor?.process(logits: row) ?? row
            let verified = drafter.verifyStep(
                logits: processed,
                draftToken: draft[index],
                draftDistribution: plan.wscSteps[index],
                sampler: sampler)
            wscDrafter = drafter
            processor?.didSample(token: verified.token)
            return (verified.token.item(Int.self), verified.accepted)
        }
        let token = sample(row).item(Int.self)
        let matched = index < draft.count && token == draft[index]
        return (token, matched)
    }

    mutating func warmWSCTier1IfNeeded() {
        guard !DecodeHookPipeline.isDKEEmitting(processor) else { return }
        wscDrafter?.warmTier1(after: history)
    }
}
