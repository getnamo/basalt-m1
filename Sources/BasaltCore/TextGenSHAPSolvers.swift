import Foundation

public struct ShapleyGameObservation: Sendable, Equatable {
    public var mask: UInt64
    public var value: Double
    public var weight: Double

    public init(mask: UInt64, value: Double, weight: Double = 1.0) {
        self.mask = mask
        self.value = value
        self.weight = weight
    }
}

public struct TextGenShapleySolution: Sendable, Equatable {
    public var values: [Double]
    public var emptyValue: Double
    public var fullValue: Double
    public var efficiencyError: Double
    public var exact: Bool

    public init(values: [Double], emptyValue: Double, fullValue: Double, exact: Bool) {
        self.values = values
        self.emptyValue = emptyValue
        self.fullValue = fullValue
        self.efficiencyError = abs(values.reduce(0.0, +) - (fullValue - emptyValue))
        self.exact = exact
    }
}

public enum ShapleyCoalitionSolver: Sendable {
    public static let exactThreshold = 8

    public static func sampleMasks(spanCount: Int, sampleCount: Int, seed: UInt64) -> [(mask: UInt64, weight: Double)] {
        guard spanCount > 0 else { return [] }
        let fullMask: UInt64 = spanCount >= 64 ? UInt64.max : (UInt64(1) << UInt64(spanCount)) - 1
        if spanCount <= exactThreshold {
            let masks = (0 ..< (1 << spanCount)).map(UInt64.init).sorted {
                prefixOrderKey($0, spanCount: spanCount) > prefixOrderKey($1, spanCount: spanCount)
            }
            return masks.map { ($0, 1.0) }
        }
        var rng = SplitMix64(seed: seed)
        let cdf = subsetSizeCDF(spanCount: spanCount)
        let pairCount = max(1, (sampleCount - 2) / 2)
        var counts: [UInt64: Double] = [0: 1.0, fullMask: 1.0]
        var order: [UInt64] = [0, fullMask]
        for _ in 0 ..< pairCount {
            let k = sampleSize(cdf: cdf, rng: &rng)
            let mask = randomMask(spanCount: spanCount, size: k, rng: &rng)
            let comp = fullMask ^ mask
            for m in [mask, comp] where m != 0 && m != fullMask {
                if counts[m] == nil { order.append(m) }
                counts[m, default: 0.0] += 1.0
            }
        }
        order.sort { prefixOrderKey($0, spanCount: spanCount) > prefixOrderKey($1, spanCount: spanCount) }
        return order.map { ($0, counts[$0] ?? 1.0) }
    }

    public static func solve(spanCount: Int, observations: [ShapleyGameObservation]) throws(BasaltError) -> TextGenShapleySolution {
        try validateObservations(observations)
        guard spanCount > 0 else { return TextGenShapleySolution(values: [], emptyValue: 0, fullValue: 0, exact: true) }
        let fullMask: UInt64 = spanCount >= 64 ? UInt64.max : (UInt64(1) << UInt64(spanCount)) - 1
        var byMask: [UInt64: Double] = [:]
        for obs in observations { byMask[obs.mask] = obs.value }
        let vEmpty = byMask[0] ?? 0.0
        let vFull = byMask[fullMask] ?? vEmpty
        if spanCount <= exactThreshold, byMask.count == (1 << spanCount) {
            return try solveExact(spanCount: spanCount, values: byMask, vEmpty: vEmpty, vFull: vFull)
        }
        return try solvePairedWLS(
            spanCount: spanCount,
            observations: observations,
            vEmpty: vEmpty,
            vFull: vFull,
            importanceSampled: spanCount > exactThreshold
        )
    }

    public static func solveExact(
        spanCount: Int,
        values: [UInt64: Double],
        vEmpty: Double,
        vFull: Double
    ) throws(BasaltError) -> TextGenShapleySolution {
        guard vEmpty.isFinite, vFull.isFinite, values.values.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "shapley: values must be finite")
        }
        guard spanCount > 0 else {
            return TextGenShapleySolution(values: [], emptyValue: vEmpty, fullValue: vFull, exact: true)
        }
        let fact = factorials(upTo: spanCount)
        let nFact = fact[spanCount]
        var phi = Array(repeating: 0.0, count: spanCount)
        let total = 1 << spanCount
        for i in 0 ..< spanCount {
            let bit = UInt64(1) << UInt64(i)
            var sum = 0.0
            for raw in 0 ..< total {
                let mask = UInt64(raw)
                guard (mask & bit) == 0 else { continue }
                let s = mask.nonzeroBitCount
                let weight = (fact[s] * fact[spanCount - s - 1]) / nFact
                sum += weight * ((values[mask | bit] ?? vEmpty) - (values[mask] ?? vEmpty))
            }
            phi[i] = sum
        }
        guard phi.allSatisfy(\.isFinite) else {
            throw .inferenceError("shapley: non-finite exact solution")
        }
        return TextGenShapleySolution(values: phi, emptyValue: vEmpty, fullValue: vFull, exact: true)
    }

    public static func solvePairedWLS(
        spanCount: Int,
        observations: [ShapleyGameObservation],
        vEmpty: Double,
        vFull: Double,
        importanceSampled: Bool = false
    ) throws(BasaltError) -> TextGenShapleySolution {
        guard vEmpty.isFinite, vFull.isFinite else {
            throw .invalidRequestStructure(details: "shapley: boundary values must be finite")
        }
        try validateObservations(observations)
        guard spanCount > 1 else {
            return TextGenShapleySolution(
                values: spanCount == 1 ? [vFull - vEmpty] : [],
                emptyValue: vEmpty,
                fullValue: vFull,
                exact: false
            )
        }
        let fullMask: UInt64 = spanCount >= 64 ? UInt64.max : (UInt64(1) << UInt64(spanCount)) - 1
        var polyObs: [CoalitionObservation] = [
            CoalitionObservation(mask: .empty(featureCount: spanCount), value: vEmpty, weight: 1.0),
            CoalitionObservation(mask: .full(featureCount: spanCount), value: vFull, weight: 1.0),
        ]
        polyObs.reserveCapacity(observations.count + 2)
        for obs in observations where obs.mask != 0 && obs.mask != fullMask {
            let k = obs.mask.nonzeroBitCount
            guard k > 0, k < spanCount else { continue }
            let weight = importanceSampled
                ? obs.weight
                : LogCombinatorics.shapleyKernelWeight(featureCount: spanCount, size: k) * obs.weight
            guard weight > 0.0 else { continue }
            polyObs.append(CoalitionObservation(
                mask: .fromBitmask(obs.mask, featureCount: spanCount),
                value: obs.value,
                weight: weight
            ))
        }
        let explanation = try PolySHAPCore.solve(
            featureCount: spanCount,
            observations: polyObs,
            config: PolySHAPConfig(frontier: .full(order: 1), kernel: .shapley, index: .shapley),
            isExact: false
        )
        var phi = Array(repeating: 0.0, count: spanCount)
        for entry in explanation.entries where entry.subset.indices.count == 1 {
            phi[entry.subset.indices[0]] = entry.value
        }
        guard phi.allSatisfy(\.isFinite) else {
            throw .inferenceError("shapley: non-finite WLS solution")
        }
        return TextGenShapleySolution(values: phi, emptyValue: vEmpty, fullValue: vFull, exact: false)
    }
}

private extension ShapleyCoalitionSolver {
    static func validateObservations(_ observations: [ShapleyGameObservation]) throws(BasaltError) {
        for obs in observations {
            guard obs.value.isFinite, obs.weight.isFinite, obs.weight >= 0.0 else {
                throw .invalidRequestStructure(details: "shapley: observation contains non-finite value or invalid weight")
            }
        }
    }

    static func factorials(upTo n: Int) -> [Double] {
        var f = Array(repeating: 1.0, count: n + 1)
        if n >= 1 { for i in 1 ... n { f[i] = f[i - 1] * Double(i) } }
        return f
    }

    static func subsetSizeCDF(spanCount: Int) -> [Double] {
        var weights: [Double] = []
        var total = 0.0
        for k in 1 ..< spanCount {
            total += 1.0 / Double(k * (spanCount - k))
            weights.append(total)
        }
        return weights.map { $0 / max(total, 1e-12) }
    }

    static func sampleSize(cdf: [Double], rng: inout SplitMix64) -> Int {
        let u = Double(rng.next() >> 11) * (1.0 / Double(1 << 53))
        for (idx, threshold) in cdf.enumerated() where u <= threshold { return idx + 1 }
        return cdf.count
    }

    static func randomMask(spanCount: Int, size: Int, rng: inout SplitMix64) -> UInt64 {
        var indices = Array(0 ..< spanCount)
        var mask: UInt64 = 0
        for step in 0 ..< size {
            let rem = spanCount - step
            let pick = step + Int(rng.next() % UInt64(rem))
            indices.swapAt(step, pick)
            mask |= UInt64(1) << UInt64(indices[step])
        }
        return mask
    }

    static func prefixOrderKey(_ mask: UInt64, spanCount: Int) -> UInt64 {
        var key: UInt64 = 0
        for i in 0 ..< min(spanCount, 64) {
            if (mask & (UInt64(1) << UInt64(i))) != 0 {
                key |= UInt64(1) << UInt64(spanCount - 1 - i)
            }
        }
        return key
    }
}

public enum HierarchicalAttributionSolver: Sendable {
    public struct Result: Sendable, Equatable {
        public var scores: [Double]
        public var nodes: [HierarchicalSpanNode]
    }

    public static func runCD(
        spans: [TextSpan],
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) -> Result {
        let n = spans.count
        guard n > 0 else { return Result(scores: [], nodes: []) }
        let full = fullMask(n)
        let vEmpty = try evaluate(0)
        let vFull = try evaluate(full)
        var nodes: [HierarchicalSpanNode] = []
        var scores: [Double] = []
        for i in 0 ..< n {
            let (cd, inter) = try cdMetric(mask: UInt64(1) << UInt64(i), full: full, vEmpty: vEmpty, vFull: vFull, evaluate: evaluate)
            scores.append(cd)
            nodes.append(HierarchicalSpanNode(id: i, spanIndices: [i], text: spans[i].text, score: cd, interaction: inter))
        }
        var nextID = n
        for i in 0 ..< max(0, n - 1) {
            let leftMask = UInt64(1) << UInt64(i)
            let rightMask = UInt64(1) << UInt64(i + 1)
            let pairMask = leftMask | rightMask
            let (cd, _) = try cdMetric(mask: pairMask, full: full, vEmpty: vEmpty, vFull: vFull, evaluate: evaluate)
            let inter = (try evaluate(pairMask)) - (try evaluate(leftMask)) - (try evaluate(rightMask)) + vEmpty
            let node = HierarchicalSpanNode(id: nextID, spanIndices: [i, i + 1], text: spans[i].text + " " + spans[i + 1].text, score: cd, interaction: inter)
                .withChildren(left: i, right: i + 1)
            nodes.append(node)
            nextID += 1
        }
        return Result(scores: scores, nodes: nodes)
    }

    public static func runACD(
        spans: [TextSpan],
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) -> Result {
        let n = spans.count
        guard n > 0 else { return Result(scores: [], nodes: []) }
        let full = fullMask(n)
        let vEmpty = try evaluate(0)
        let vFull = try evaluate(full)
        var nodes: [HierarchicalSpanNode] = []
        var frontier: [Int] = []
        var leafScores: [Double] = []
        for i in 0 ..< n {
            let (cd, inter) = try cdMetric(mask: UInt64(1) << UInt64(i), full: full, vEmpty: vEmpty, vFull: vFull, evaluate: evaluate)
            leafScores.append(cd)
            nodes.append(HierarchicalSpanNode(id: i, spanIndices: [i], text: spans[i].text, score: cd, interaction: inter))
            frontier.append(i)
        }
        let ctx = ACDContext(spans: spans, full: full, vEmpty: vEmpty, vFull: vFull)
        while frontier.count > 1 {
            try mergeBestAdjacent(context: ctx, nodes: &nodes, frontier: &frontier, evaluate: evaluate)
        }
        return Result(scores: leafScores, nodes: nodes)
    }

    public static func runHEDGE(
        spans: [TextSpan],
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) -> Result {
        let n = spans.count
        guard n > 0 else { return Result(scores: [], nodes: []) }
        let vEmpty = try evaluate(0)
        var state = HedgeState(spans: spans, vEmpty: vEmpty, leafScores: Array(repeating: 0.0, count: n))
        _ = try divideHEDGE(range: 0 ..< n, state: &state, evaluate: evaluate)
        return Result(scores: state.leafScores, nodes: state.nodes)
    }
}

private extension HierarchicalAttributionSolver {
    struct ACDContext {
        let spans: [TextSpan]
        let full: UInt64
        let vEmpty: Double
        let vFull: Double
    }

    struct HedgeState {
        let spans: [TextSpan]
        let vEmpty: Double
        var leafScores: [Double]
        var nodes: [HierarchicalSpanNode] = []
    }

    static func mergeBestAdjacent(
        context: ACDContext,
        nodes: inout [HierarchicalSpanNode],
        frontier: inout [Int],
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) {
        var best = (pos: 0, key: -Double.infinity, cd: 0.0, inter: 0.0)
        for pos in 0 ..< (frontier.count - 1) {
            let left = nodes[frontier[pos]]
            let right = nodes[frontier[pos + 1]]
            let leftMask = maskFor(left.spanIndices)
            let rightMask = maskFor(right.spanIndices)
            let mergedMask = leftMask | rightMask
            let (cd, _) = try cdMetric(
                mask: mergedMask,
                full: context.full, vEmpty: context.vEmpty, vFull: context.vFull, evaluate: evaluate
            )
            let synergy = (try evaluate(mergedMask)) - (try evaluate(leftMask)) - (try evaluate(rightMask)) + context.vEmpty
            let key = abs(cd)
            if key > best.key { best = (pos, key, cd, synergy) }
        }
        let left = nodes[frontier[best.pos]]
        let right = nodes[frontier[best.pos + 1]]
        let merged = left.spanIndices + right.spanIndices
        let id = nodes.count
        let text = merged.map { context.spans[$0].text }.joined(separator: " ")
        nodes.append(HierarchicalSpanNode(id: id, spanIndices: merged, text: text, score: best.cd, interaction: best.inter).withChildren(left: left.id, right: right.id))
        frontier.replaceSubrange(best.pos ... (best.pos + 1), with: [id])
    }

    static func divideHEDGE(
        range: Range<Int>,
        state: inout HedgeState,
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) -> Int {
        let indices = Array(range)
        let vSelf = try evaluate(maskFor(indices))
        if indices.count == 1 {
            let idx = indices[0]
            let score = vSelf - state.vEmpty
            state.leafScores[idx] = score
            let id = state.nodes.count
            state.nodes.append(HierarchicalSpanNode(id: id, spanIndices: indices, text: state.spans[idx].text, score: score, interaction: 0.0))
            return id
        }
        var best = (split: range.lowerBound + 1, mag: Double.infinity, signed: 0.0)
        for mid in (range.lowerBound + 1) ..< range.upperBound {
            let vLeft = try evaluate(maskFor(Array(range.lowerBound ..< mid)))
            let vRight = try evaluate(maskFor(Array(mid ..< range.upperBound)))
            let inter = (vSelf - state.vEmpty) - (vLeft - state.vEmpty) - (vRight - state.vEmpty)
            if abs(inter) < best.mag { best = (mid, abs(inter), inter) }
        }
        let leftID = try divideHEDGE(range: range.lowerBound ..< best.split, state: &state, evaluate: evaluate)
        let rightID = try divideHEDGE(range: best.split ..< range.upperBound, state: &state, evaluate: evaluate)
        let id = state.nodes.count
        let text = indices.map { state.spans[$0].text }.joined(separator: " ")
        state.nodes.append(HierarchicalSpanNode(id: id, spanIndices: indices, text: text, score: vSelf - state.vEmpty, interaction: best.signed).withChildren(left: leftID, right: rightID))
        return id
    }

    static func cdMetric(
        mask: UInt64,
        full: UInt64,
        vEmpty: Double,
        vFull: Double,
        evaluate: (UInt64) throws(BasaltError) -> Double
    ) throws(BasaltError) -> (score: Double, interaction: Double) {
        let beta = try evaluate(mask) - vEmpty
        let gamma = vFull - (try evaluate(full ^ mask))
        return (0.5 * (beta + gamma), gamma - beta)
    }

    static func fullMask(_ n: Int) -> UInt64 { n >= 64 ? UInt64.max : (UInt64(1) << UInt64(n)) - 1 }
    static func maskFor(_ indices: [Int]) -> UInt64 { indices.reduce(UInt64(0)) { $0 | (UInt64(1) << UInt64($1)) } }
}

public struct ContrastiveEditConfig: Sendable, Equatable {
    public var prompt: String
    public var baselineScore: Double
    public var maxEdits: Int
    public var maxDepth: Int
    public var maskText: String?

    public init(prompt: String, baselineScore: Double, maxEdits: Int, maxDepth: Int, maskText: String? = nil) {
        self.prompt = prompt
        self.baselineScore = baselineScore
        self.maxEdits = maxEdits
        self.maxDepth = maxDepth
        self.maskText = maskText
    }
}

public enum ContrastiveEditSolver: Sendable {
    public struct Evaluation: Sendable, Equatable {
        public var score: Double
        public var flipped: Bool

        public init(score: Double, flipped: Bool) {
            self.score = score
            self.flipped = flipped
        }
    }

    private struct SearchState {
        var used = 0
        var edits: [ContrastiveEditResult] = []
        var spanScores: [Double]
    }

    public static func select(
        spans: [TextSpan],
        config: ContrastiveEditConfig,
        evaluate: (UInt64, String) throws(BasaltError) -> Evaluation
    ) throws(BasaltError) -> (edits: [ContrastiveEditResult], spanScores: [Double]) {
        let n = spans.count
        guard n > 0 else { return ([], []) }
        let full: UInt64 = n >= 64 ? UInt64.max : (UInt64(1) << UInt64(n)) - 1
        var state = SearchState(spanScores: Array(repeating: 0.0, count: n))
        for i in 0 ..< n where state.used < config.maxEdits {
            let mask = full ^ (UInt64(1) << UInt64(i))
            let edited = SpanTokenizer.renderPrompt(original: config.prompt, spans: spans, activeMask: mask, maskText: config.maskText)
            let evalRes = try evaluate(mask, edited)
            state.used += 1
            let res = ContrastiveEditResult(
                removedSpanIndices: [i], removedTexts: [spans[i].text], editedPrompt: edited,
                baselineScore: config.baselineScore, editedScore: evalRes.score, flippedPrediction: evalRes.flipped
            )
            state.spanScores[i] = res.scoreDelta
            state.edits.append(res)
        }
        if config.maxDepth >= 2, state.used < config.maxEdits, n >= 2 {
            try evaluateDepthTwo(spans: spans, config: config, state: &state, evaluate: evaluate)
        }
        state.edits.sort(by: rankEdits)
        return (state.edits, state.spanScores)
    }

    private static func evaluateDepthTwo(
        spans: [TextSpan],
        config: ContrastiveEditConfig,
        state: inout SearchState,
        evaluate: (UInt64, String) throws(BasaltError) -> Evaluation
    ) throws(BasaltError) {
        let n = spans.count
        let full: UInt64 = n >= 64 ? UInt64.max : (UInt64(1) << UInt64(n)) - 1
        let ranked = (0 ..< n).sorted { state.spanScores[$0] == state.spanScores[$1] ? $0 < $1 : state.spanScores[$0] > state.spanScores[$1] }
        let topK = Array(ranked.prefix(min(n, 8)))
        for a in 0 ..< topK.count {
            for b in (a + 1) ..< topK.count {
                guard state.used < config.maxEdits else { return }
                let i = min(topK[a], topK[b])
                let j = max(topK[a], topK[b])
                let mask = full ^ (UInt64(1) << UInt64(i)) ^ (UInt64(1) << UInt64(j))
                let edited = SpanTokenizer.renderPrompt(original: config.prompt, spans: spans, activeMask: mask, maskText: config.maskText)
                let evalRes = try evaluate(mask, edited)
                state.used += 1
                state.edits.append(ContrastiveEditResult(
                    removedSpanIndices: [i, j], removedTexts: [spans[i].text, spans[j].text], editedPrompt: edited,
                    baselineScore: config.baselineScore, editedScore: evalRes.score, flippedPrediction: evalRes.flipped
                ))
            }
        }
    }

    private static func rankEdits(_ lhs: ContrastiveEditResult, _ rhs: ContrastiveEditResult) -> Bool {
        if lhs.flippedPrediction != rhs.flippedPrediction { return lhs.flippedPrediction }
        if lhs.depth != rhs.depth { return lhs.depth < rhs.depth }
        if lhs.scoreDelta != rhs.scoreDelta { return lhs.scoreDelta > rhs.scoreDelta }
        return lhs.removedSpanIndices.lexicographicallyPrecedes(rhs.removedSpanIndices)
    }
}
