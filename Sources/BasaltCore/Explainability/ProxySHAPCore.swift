import Foundation

public struct ProxySHAPConfig: Sendable, Equatable, Codable {
    public var frontier: InteractionFrontier
    public var kernel: CoalitionKernel
    public var index: InteractionIndexKind
    public var budget: Int
    public var paired: Bool
    public var seed: UInt64
    public var treeCount: Int
    public var maxDepth: Int
    public var learningRate: Double
    public var minSamplesLeaf: Int
    public var maxNodeVisits: Int
    public var msrPolicy: MSRPolicy

    public init(
        frontier: InteractionFrontier = .full(order: 2),
        kernel: CoalitionKernel = .shapley,
        index: InteractionIndexKind = .faithSHAP,
        budget: Int = 128,
        paired: Bool = true,
        seed: UInt64 = 42
    ) {
        self.frontier = frontier
        self.kernel = kernel
        self.index = index
        self.budget = budget
        self.paired = paired
        self.seed = seed
        self.treeCount = 32
        self.maxDepth = 6
        self.learningRate = 0.2
        self.minSamplesLeaf = 1
        self.maxNodeVisits = ExplainabilityLimits.maxNodeVisits
        self.msrPolicy = .auto
    }

    public func withTreeOptions(
        treeCount: Int = 32,
        maxDepth: Int = 6,
        learningRate: Double = 0.2,
        minSamplesLeaf: Int = 1,
        maxNodeVisits: Int = ExplainabilityLimits.maxNodeVisits,
        msrPolicy: MSRPolicy = .auto
    ) -> ProxySHAPConfig {
        var copy = self
        copy.treeCount = treeCount
        copy.maxDepth = maxDepth
        copy.learningRate = learningRate
        copy.minSamplesLeaf = minSamplesLeaf
        copy.maxNodeVisits = maxNodeVisits
        copy.msrPolicy = msrPolicy
        return copy
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        let poly = PolySHAPConfig(
            frontier: frontier, kernel: kernel, index: index,
            budget: budget, paired: paired, seed: seed
        )
        try poly.validate(featureCount: featureCount)
        guard (1 ... ExplainabilityLimits.maxTreeCount).contains(treeCount) else {
            throw .invalidRequestStructure(details: "ProxySHAP treeCount must be in 1...\(ExplainabilityLimits.maxTreeCount)")
        }
        guard (1 ... ExplainabilityLimits.maxTreeDepth).contains(maxDepth) else {
            throw .invalidRequestStructure(details: "ProxySHAP maxDepth must be in 1...\(ExplainabilityLimits.maxTreeDepth)")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 1.0 else {
            throw .invalidRequestStructure(details: "ProxySHAP learningRate must be finite and in (0, 1]")
        }
        guard minSamplesLeaf >= 1, (1 ... ExplainabilityLimits.maxNodeVisits).contains(maxNodeVisits) else {
            throw .invalidRequestStructure(details: "ProxySHAP minSamplesLeaf and maxNodeVisits are out of bounds")
        }
    }
}

public enum ProxyTreeNode: Sendable, Equatable, Codable {
    case leaf(Double)
    case split(feature: Int, left: Int, right: Int)
}

public struct ProxyTree: Sendable, Equatable, Codable {
    public var nodes: [ProxyTreeNode]
    public var weight: Double

    public init(nodes: [ProxyTreeNode], weight: Double = 1.0) {
        self.nodes = nodes
        self.weight = weight
    }

    public func predict(_ mask: CoalitionMask) -> Double {
        guard !nodes.isEmpty else { return 0.0 }
        var current = 0
        var steps = 0
        while current >= 0, current < nodes.count, steps <= nodes.count {
            steps += 1
            switch nodes[current] {
            case .leaf(let value):
                return value
            case .split(let feature, let left, let right):
                current = mask.contains(feature) ? right : left
            }
        }
        return 0.0
    }
}

public struct ProxyTreeEnsemble: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var baseValue: Double
    public var trees: [ProxyTree]

    public init(featureCount: Int, baseValue: Double = 0.0, trees: [ProxyTree]) {
        self.featureCount = featureCount
        self.baseValue = baseValue
        self.trees = trees
    }

    public func predict(_ mask: CoalitionMask) -> Double {
        var total = baseValue
        for tree in trees {
            total += tree.weight * tree.predict(mask)
        }
        return total
    }

    public func validate() throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "ProxyTreeEnsemble featureCount out of range")
        }
        guard baseValue.isFinite else {
            throw .invalidRequestStructure(details: "ProxyTreeEnsemble baseValue is non-finite")
        }
        for tree in trees {
            guard tree.weight.isFinite, !tree.nodes.isEmpty else {
                throw .invalidRequestStructure(details: "ProxyTree has invalid weight or empty nodes")
            }
            try validateTreeNodes(tree.nodes, featureCount: featureCount)
        }
    }

    private func validateTreeNodes(_ nodes: [ProxyTreeNode], featureCount: Int) throws(BasaltError) {
        var stack: [(index: Int, depth: Int)] = [(0, 0)]
        var visited = 0
        while let (idx, depth) = stack.popLast() {
            guard idx >= 0, idx < nodes.count else {
                throw .invalidRequestStructure(details: "ProxyTree node index out of bounds")
            }
            guard depth <= ExplainabilityLimits.maxTreeDepth else {
                throw .invalidRequestStructure(details: "ProxyTree depth exceeds \(ExplainabilityLimits.maxTreeDepth)")
            }
            visited += 1
            guard visited <= ExplainabilityLimits.maxNodeVisits else {
                throw .invalidRequestStructure(details: "ProxyTree exceeds node visit budget")
            }
            switch nodes[idx] {
            case .leaf(let val):
                guard val.isFinite else {
                    throw .invalidRequestStructure(details: "ProxyTree leaf value is non-finite")
                }
            case .split(let feature, let left, let right):
                guard (0 ..< featureCount).contains(feature), left > idx, right > idx else {
                    throw .invalidRequestStructure(details: "ProxyTree split feature or child index is invalid")
                }
                stack.append((left, depth + 1))
                stack.append((right, depth + 1))
            }
        }
    }
}

public enum CARTProxyTrainer: Sendable {
    private struct TrainingContext {
        let featureCount: Int
        let masks: [CoalitionMask]
        let weights: [Double]
        let maxDepth: Int
        let minSamplesLeaf: Int
        let maxNodeVisits: Int
    }

    public static func train(
        featureCount: Int,
        observations: [CoalitionObservation],
        config: ProxySHAPConfig
    ) throws(BasaltError) -> ProxyTreeEnsemble {
        try config.validate(featureCount: featureCount)
        try PolySHAPCore.validateObservations(observations, featureCount: featureCount)
        let masks = observations.map(\.mask)
        let values = observations.map(\.value)
        let rawWeights = observations.map { $0.weight > 0.0 ? $0.weight : 1.0 }
        let totalW = rawWeights.reduce(0.0, +)
        let baseValue = zip(values, rawWeights).reduce(0.0) { $0 + $1.0 * $1.1 } / max(totalW, 1e-12)
        var predictions = Array(repeating: baseValue, count: observations.count)
        var residuals = values.map { $0 - baseValue }
        let context = TrainingContext(
            featureCount: featureCount, masks: masks, weights: rawWeights,
            maxDepth: config.maxDepth, minSamplesLeaf: config.minSamplesLeaf,
            maxNodeVisits: config.maxNodeVisits
        )
        var nodeVisits = 0
        var trees: [ProxyTree] = []
        trees.reserveCapacity(config.treeCount)
        let allIndices = Array(observations.indices)
        for _ in 0 ..< config.treeCount {
            let maxResidual = residuals.reduce(0.0) { max($0, abs($1)) }
            if maxResidual < 1e-12 || nodeVisits >= config.maxNodeVisits { break }
            var nodes: [ProxyTreeNode] = []
            _ = buildNode(
                indices: allIndices, residuals: residuals, depth: 0,
                context: context, nodes: &nodes, visits: &nodeVisits
            )
            let tree = ProxyTree(nodes: nodes, weight: config.learningRate)
            trees.append(tree)
            for i in observations.indices {
                predictions[i] += config.learningRate * tree.predict(masks[i])
                residuals[i] = values[i] - predictions[i]
            }
        }
        return ProxyTreeEnsemble(featureCount: featureCount, baseValue: baseValue, trees: trees)
    }

    private static func buildNode(
        indices: [Int],
        residuals: [Double],
        depth: Int,
        context: TrainingContext,
        nodes: inout [ProxyTreeNode],
        visits: inout Int
    ) -> Int {
        visits += indices.count
        var totalW = 0.0
        var totalR = 0.0
        for i in indices {
            totalW += context.weights[i]
            totalR += context.weights[i] * residuals[i]
        }
        let leafValue = totalW > 0.0 ? (totalR / totalW) : 0.0
        let canSplit = depth < context.maxDepth
            && indices.count >= 2 * context.minSamplesLeaf
            && visits < context.maxNodeVisits
        if !canSplit {
            let idx = nodes.count
            nodes.append(.leaf(leafValue))
            return idx
        }
        guard let splitFeature = findBestSplit(
            indices: indices, residuals: residuals, totalW: totalW, totalR: totalR, context: context
        ) else {
            let idx = nodes.count
            nodes.append(.leaf(leafValue))
            return idx
        }
        var leftIndices: [Int] = []
        var rightIndices: [Int] = []
        leftIndices.reserveCapacity(indices.count)
        rightIndices.reserveCapacity(indices.count)
        for i in indices {
            if context.masks[i].contains(splitFeature) {
                rightIndices.append(i)
            } else {
                leftIndices.append(i)
            }
        }
        let nodeIndex = nodes.count
        nodes.append(.leaf(leafValue))
        let leftChild = buildNode(
            indices: leftIndices, residuals: residuals, depth: depth + 1,
            context: context, nodes: &nodes, visits: &visits
        )
        let rightChild = buildNode(
            indices: rightIndices, residuals: residuals, depth: depth + 1,
            context: context, nodes: &nodes, visits: &visits
        )
        nodes[nodeIndex] = .split(feature: splitFeature, left: leftChild, right: rightChild)
        return nodeIndex
    }

    private static func findBestSplit(
        indices: [Int],
        residuals: [Double],
        totalW: Double,
        totalR: Double,
        context: TrainingContext
    ) -> Int? {
        var weightedSumSq = 0.0
        for i in indices {
            let r = residuals[i]
            weightedSumSq += context.weights[i] * r * r
        }
        let parentScore = (totalR * totalR) / max(totalW, 1e-18)
        var bestFeature: Int?
        var bestGain = max(1e-24, 1e-12 * weightedSumSq)
        for feature in 0 ..< context.featureCount {
            var w1 = 0.0
            var r1 = 0.0
            var c1 = 0
            for i in indices where context.masks[i].contains(feature) {
                w1 += context.weights[i]
                r1 += context.weights[i] * residuals[i]
                c1 += 1
            }
            let c0 = indices.count - c1
            guard c1 >= context.minSamplesLeaf, c0 >= context.minSamplesLeaf else { continue }
            let w0 = totalW - w1
            guard w0 > 0.0, w1 > 0.0 else { continue }
            let r0 = totalR - r1
            let gain = (r0 * r0) / w0 + (r1 * r1) / w1 - parentScore
            if gain > bestGain {
                bestGain = gain
                bestFeature = feature
            }
        }
        return bestFeature
    }
}

public enum InterventionalTreeExtractor: Sendable {
    private struct LeafPath {
        let present: [Int]
        let absent: [Int]
        let value: Double
    }

    public static func extract(
        ensemble: ProxyTreeEnsemble,
        frontier: InteractionFrontier,
        index: InteractionIndexKind,
        kernel: CoalitionKernel = .shapley
    ) throws(BasaltError) -> InteractionExplanation {
        try ensemble.validate()
        try kernel.validate()
        let subsets = try frontier.subsets(featureCount: ensemble.featureCount)
        let maxOrder = index == .shapley ? 1 : (subsets.map(\.order).max() ?? 1)
        var leaves: [LeafPath] = []
        for tree in ensemble.trees {
            collectLeaves(
                tree: tree, nodeIndex: 0, present: [], absent: [],
                weight: tree.weight, into: &leaves
            )
        }
        var acc: [InteractionSubset: Double] = [:]
        for leaf in leaves {
            accumulateLeaf(leaf, maxOrder: maxOrder, index: index, kernel: kernel, into: &acc)
        }
        let entries: [InteractionEntry]
        switch index {
        case .shapley:
            entries = (0 ..< ensemble.featureCount).map { i in
                let sub = InteractionSubset(validatedSortedUnique: [i])
                return InteractionEntry(subset: sub, value: acc[sub] ?? 0.0)
            }
        case .kSII:
            entries = PolySHAPCore.siiToKSII(sii: acc, subsets: subsets, maxOrder: maxOrder)
        case .sii, .faithSHAP, .banzhaf:
            entries = subsets.map { InteractionEntry(subset: $0, value: acc[$0] ?? 0.0) }
        }
        let baseline = ensemble.predict(.empty(featureCount: ensemble.featureCount))
        let grand = ensemble.predict(.full(featureCount: ensemble.featureCount))
        let effErr = (index == .sii || index == .banzhaf)
            ? 0.0
            : abs(entries.reduce(0.0) { $0 + $1.value } - (grand - baseline))
        return InteractionExplanation(
            featureCount: ensemble.featureCount,
            baselineValue: baseline,
            grandCoalitionValue: grand,
            index: index,
            maxOrder: maxOrder,
            entries: entries
        ).withDiagnostics(efficiencyError: effErr, evaluationsUsed: 0, isExact: true)
    }

    private static func collectLeaves(
        tree: ProxyTree,
        nodeIndex: Int,
        present: [Int],
        absent: [Int],
        weight: Double,
        into out: inout [LeafPath]
    ) {
        switch tree.nodes[nodeIndex] {
        case .leaf(let value):
            let scaled = value * weight
            if scaled != 0.0 {
                out.append(LeafPath(present: present, absent: absent, value: scaled))
            }
        case .split(let feature, let left, let right):
            let inPresent = present.contains(feature)
            let inAbsent = absent.contains(feature)
            if !inPresent {
                let nextAbsent = inAbsent ? absent : (absent + [feature])
                collectLeaves(tree: tree, nodeIndex: left, present: present, absent: nextAbsent, weight: weight, into: &out)
            }
            if !inAbsent {
                let nextPresent = inPresent ? present : (present + [feature])
                collectLeaves(tree: tree, nodeIndex: right, present: nextPresent, absent: absent, weight: weight, into: &out)
            }
        }
    }

    private struct LeafWeightContext {
        let p: Int
        let a: Int
        let index: InteractionIndexKind
        let kernel: CoalitionKernel
        let faithTable: [Double]
        let stride: Int

        func weight(sP: Int, sA: Int) -> Double {
            switch index {
            case .shapley, .sii, .kSII:
                return LogCombinatorics.siiLeafWeight(presentRemaining: p - sP, absentRemaining: a - sA, absentSelected: sA)
            case .faithSHAP:
                return faithTable[sP * stride + sA]
            case .banzhaf:
                let prob: Double
                if case .banzhaf(let pVal) = kernel { prob = pVal } else { prob = 0.5 }
                let sign = (sA & 1) == 0 ? 1.0 : -1.0
                return sign * Foundation.pow(prob, Double(p - sP)) * Foundation.pow(1.0 - prob, Double(a - sA))
            }
        }
    }

    private static func accumulateLeaf(
        _ leaf: LeafPath,
        maxOrder: Int,
        index: InteractionIndexKind,
        kernel: CoalitionKernel,
        into acc: inout [InteractionSubset: Double]
    ) {
        let items: [(feature: Int, isPresent: Bool)] =
            (leaf.present.map { ($0, true) } + leaf.absent.map { ($0, false) })
                .sorted { $0.feature < $1.feature }
        let limit = min(maxOrder, items.count)
        guard limit >= 1 else { return }
        let faithTable = index == .faithSHAP ? buildFaithTable(p: leaf.present.count, a: leaf.absent.count, maxOrder: maxOrder) : []
        let ctx = LeafWeightContext(
            p: leaf.present.count, a: leaf.absent.count, index: index,
            kernel: kernel, faithTable: faithTable, stride: maxOrder + 1
        )
        for i in 0 ..< items.count {
            let sP1 = items[i].isPresent ? 1 : 0
            acc[InteractionSubset(validatedSortedUnique: [items[i].feature]), default: 0.0] += leaf.value * ctx.weight(sP: sP1, sA: 1 - sP1)
            if limit < 2 { continue }
            for j in (i + 1) ..< items.count {
                let sP2 = sP1 + (items[j].isPresent ? 1 : 0)
                acc[InteractionSubset(validatedSortedUnique: [items[i].feature, items[j].feature]), default: 0.0] += leaf.value * ctx.weight(sP: sP2, sA: 2 - sP2)
                if limit < 3 { continue }
                for m in (j + 1) ..< items.count {
                    let sP3 = sP2 + (items[m].isPresent ? 1 : 0)
                    let sub = InteractionSubset(validatedSortedUnique: [items[i].feature, items[j].feature, items[m].feature])
                    acc[sub, default: 0.0] += leaf.value * ctx.weight(sP: sP3, sA: 3 - sP3)
                }
            }
        }
    }

    private static func buildFaithTable(p: Int, a: Int, maxOrder k: Int) -> [Double] {
        let stride = k + 1
        var table = Array(repeating: 0.0, count: stride * stride)
        for sP in 0 ... min(k, p) {
            for sA in 0 ... min(k - sP, a) {
                let s = sP + sA
                guard s >= 1 else { continue }
                let remA = a - sA
                var sum = 0.0
                for c in 0 ... remA {
                    let sign = ((sA + c) & 1) == 0 ? 1.0 : -1.0
                    let binom = LogCombinatorics.binomial(remA, c)
                    let fs = LogCombinatorics.faithSHAPUnanimityWeight(unanimitySize: p + sA + c, subsetSize: s, maxOrder: k)
                    sum += sign * binom * fs
                }
                table[sP * stride + sA] = sum
            }
        }
        return table
    }
}

public enum ProxySHAPCore: Sendable {
    public static func plan(featureCount: Int, config: ProxySHAPConfig) throws(BasaltError) -> CoalitionSamplingPlan {
        try config.validate(featureCount: featureCount)
        return try CoalitionSampler.sample(
            featureCount: featureCount,
            budget: config.budget,
            kernel: config.kernel,
            paired: config.paired,
            seed: config.seed
        )
    }

    public static func solve(
        featureCount: Int,
        observations: [CoalitionObservation],
        config: ProxySHAPConfig,
        isExact: Bool = false
    ) throws(BasaltError) -> InteractionExplanation {
        try config.validate(featureCount: featureCount)
        let ensemble = try CARTProxyTrainer.train(
            featureCount: featureCount, observations: observations, config: config
        )
        var proxyExplanation = try InterventionalTreeExtractor.extract(
            ensemble: ensemble, frontier: config.frontier, index: config.index, kernel: config.kernel
        )
        proxyExplanation.evaluationsUsed = observations.count
        proxyExplanation.isExact = isExact
        let msrContext = MSRContext(
            featureCount: featureCount, frontier: config.frontier,
            index: config.index, kernel: config.kernel, policy: config.msrPolicy
        )
        return try MSRVerifier.evaluateAndRefine(
            proxy: ensemble, proxyExplanation: proxyExplanation,
            observations: observations, context: msrContext
        )
    }

    public static func explain(
        game: some SyncCoalitionGame,
        config: ProxySHAPConfig
    ) throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try game.evaluate(samplingPlan.coalitions)
        let observations = zip(samplingPlan.coalitions, zip(values, samplingPlan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: samplingPlan.isExact)
    }

    public static func explain(
        game: some CoalitionGame,
        config: ProxySHAPConfig
    ) async throws(BasaltError) -> InteractionExplanation {
        let samplingPlan = try plan(featureCount: game.featureCount, config: config)
        let values = try await game.evaluate(samplingPlan.coalitions)
        guard values.count == samplingPlan.coalitions.count else {
            throw .inferenceError("coalition game returned \(values.count) values for \(samplingPlan.coalitions.count) coalitions")
        }
        let observations = zip(samplingPlan.coalitions, zip(values, samplingPlan.weights)).map { mask, pair in
            CoalitionObservation(mask: mask, value: pair.0, weight: pair.1)
        }
        return try solve(featureCount: game.featureCount, observations: observations, config: config, isExact: samplingPlan.isExact)
    }
}
