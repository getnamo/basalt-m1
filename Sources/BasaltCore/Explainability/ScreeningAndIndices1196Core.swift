import Foundation

public enum RemovalSemantics: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case baseline
    case marginal
    case conditional
}

public enum ExtendedIndexKind: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case shapley
    case kernelSHAP = "kernel_shap"
    case treeSHAP = "tree_shap"
    case sii
    case stii
    case kSII = "k_sii"
    case faithSHAP = "faith_shap"
    case banzhaf
    case bii
    case faithBanzhaf = "faith_banzhaf"
    case archipelago
}

public enum ScreeningMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case hStatistic = "h_statistic"
    case ruleFit = "rule_fit"
    case additiveGroves = "additive_groves"
    case hierLASSO = "hier_lasso"
    case ifor
    case siri
}

public enum HierarchyConstraint: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case strong
    case weak
    case none
}

public enum TreeSHAPMode: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case interventional
    case pathDependent = "path_dependent"
}

public enum ContinuousTreeNode: Sendable, Equatable, Codable {
    case leaf(value: Double, cover: Double)
    case split(feature: Int, threshold: Double, left: Int, right: Int, cover: Double)

    public var cover: Double {
        switch self {
        case .leaf(_, let cover): cover
        case .split(_, _, _, _, let cover): cover
        }
    }
}

public struct ContinuousTree: Sendable, Equatable, Codable {
    public var nodes: [ContinuousTreeNode]
    public var weight: Double

    public init(nodes: [ContinuousTreeNode], weight: Double = 1.0) {
        self.nodes = nodes
        self.weight = weight
    }

    public func predict(_ x: [Double]) -> Double {
        guard !nodes.isEmpty else { return 0.0 }
        var current = 0
        var steps = 0
        while current >= 0, current < nodes.count, steps <= nodes.count {
            steps += 1
            switch nodes[current] {
            case .leaf(let value, _): return value
            case .split(let feature, let threshold, let left, let right, _):
                current = (feature < x.count && x[feature] <= threshold) ? left : right
            }
        }
        return 0.0
    }

    public func predictCoverWeighted(_ coalition: CoalitionMask, sample: [Double]) -> Double {
        evalCoverWeighted(nodeIndex: 0, coalition: coalition, sample: sample)
    }

    private func evalCoverWeighted(nodeIndex: Int, coalition: CoalitionMask, sample: [Double]) -> Double {
        guard nodeIndex >= 0, nodeIndex < nodes.count else { return 0.0 }
        switch nodes[nodeIndex] {
        case .leaf(let value, _): return value
        case .split(let feature, let threshold, let left, let right, _):
            if coalition.contains(feature) {
                return evalCoverWeighted(nodeIndex: sample[feature] <= threshold ? left : right, coalition: coalition, sample: sample)
            }
            let lc = max(0.0, nodes[left].cover)
            let rc = max(0.0, nodes[right].cover)
            let total = lc + rc
            guard total > 0.0 else { return 0.0 }
            let lv = evalCoverWeighted(nodeIndex: left, coalition: coalition, sample: sample)
            let rv = evalCoverWeighted(nodeIndex: right, coalition: coalition, sample: sample)
            return (lc * lv + rc * rv) / total
        }
    }

    public func validate(featureCount: Int) throws(BasaltError) {
        guard weight.isFinite, !nodes.isEmpty else {
            throw .invalidRequestStructure(details: "ContinuousTree has invalid weight or empty nodes")
        }
        var stack: [(Int, Int)] = [(0, 0)]
        var visited = 0
        while let (idx, depth) = stack.popLast() {
            guard idx >= 0, idx < nodes.count, depth <= ExplainabilityLimits.maxTreeDepth else {
                throw .invalidRequestStructure(details: "ContinuousTree node index or depth invalid")
            }
            visited += 1
            guard visited <= ExplainabilityLimits.maxNodeVisits else {
                throw .invalidRequestStructure(details: "ContinuousTree exceeds visit budget")
            }
            switch nodes[idx] {
            case .leaf(let value, let cover):
                guard value.isFinite, cover.isFinite, cover >= 0.0 else {
                    throw .invalidRequestStructure(details: "ContinuousTree leaf invalid")
                }
            case .split(let feature, let threshold, let left, let right, let cover):
                guard (0 ..< featureCount).contains(feature), threshold.isFinite, cover.isFinite, cover >= 0.0 else {
                    throw .invalidRequestStructure(details: "ContinuousTree split invalid")
                }
                guard left > idx, right > idx, left < nodes.count, right < nodes.count else {
                    throw .invalidRequestStructure(details: "ContinuousTree child index invalid")
                }
                stack.append((left, depth + 1))
                stack.append((right, depth + 1))
            }
        }
    }
}

public struct ContinuousTreeEnsemble: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var baseValue: Double
    public var trees: [ContinuousTree]

    public init(featureCount: Int, baseValue: Double = 0.0, trees: [ContinuousTree]) {
        self.featureCount = featureCount
        self.baseValue = baseValue
        self.trees = trees
    }

    public func predict(_ x: [Double]) -> Double {
        trees.reduce(baseValue) { $0 + $1.weight * $1.predict(x) }
    }

    public func predictCoverWeighted(_ coalition: CoalitionMask, sample: [Double]) -> Double {
        trees.reduce(baseValue) { $0 + $1.weight * $1.predictCoverWeighted(coalition, sample: sample) }
    }

    public func validate() throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount), baseValue.isFinite else {
            throw .invalidRequestStructure(details: "ContinuousTreeEnsemble featureCount or baseValue invalid")
        }
        for tree in trees { try tree.validate(featureCount: featureCount) }
    }
}

public struct PolynomialTerm: Sendable, Equatable, Codable {
    public var indices: [Int]
    public var coefficient: Double

    public init(indices: [Int], coefficient: Double) {
        self.indices = indices
        self.coefficient = coefficient
    }
}

public enum TabularPredictor: Sendable, Equatable, Codable {
    case linear(weights: [Double], bias: Double)
    case polynomial(bias: Double, terms: [PolynomialTerm])
    case trees(ContinuousTreeEnsemble)

    public var featureCount: Int {
        switch self {
        case .linear(let weights, _): weights.count
        case .polynomial(_, let terms): (terms.flatMap(\.indices).max() ?? -1) + 1
        case .trees(let ensemble): ensemble.featureCount
        }
    }

    public func predict(_ x: [Double]) -> Double {
        switch self {
        case .linear(let weights, let bias):
            var total = bias
            for i in 0 ..< min(weights.count, x.count) { total += weights[i] * x[i] }
            return total
        case .polynomial(let bias, let terms):
            var total = bias
            for term in terms {
                var prod = term.coefficient
                for idx in term.indices where idx >= 0 && idx < x.count { prod *= x[idx] }
                total += prod
            }
            return total
        case .trees(let ensemble):
            return ensemble.predict(x)
        }
    }

    public func validate(featureCount d: Int) throws(BasaltError) {
        switch self {
        case .linear(let weights, let bias):
            guard weights.count == d, bias.isFinite, weights.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "linear predictor weights must match featureCount \(d)")
            }
        case .polynomial(let bias, let terms):
            guard bias.isFinite else { throw .invalidRequestStructure(details: "polynomial bias non-finite") }
            for term in terms {
                guard term.coefficient.isFinite, term.indices.allSatisfy({ (0 ..< d).contains($0) }) else {
                    throw .invalidRequestStructure(details: "polynomial term invalid")
                }
            }
        case .trees(let ensemble):
            guard ensemble.featureCount == d else {
                throw .invalidRequestStructure(details: "tree ensemble featureCount \(ensemble.featureCount) != \(d)")
            }
            try ensemble.validate()
        }
    }
}

public struct TabularDataset: Sendable, Equatable, Codable {
    public var samples: [[Double]]
    public var targets: [Double]
    public var featureLabels: [String]?

    public init(samples: [[Double]], targets: [Double], featureLabels: [String]? = nil) {
        self.samples = samples
        self.targets = targets
        self.featureLabels = featureLabels
    }

    public var featureCount: Int { samples.first?.count ?? 0 }

    public func validate() throws(BasaltError) {
        guard !samples.isEmpty, samples.count == targets.count else {
            throw .invalidRequestStructure(details: "TabularDataset requires non-empty samples matching targets")
        }
        let d = featureCount
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(d) else {
            throw .invalidRequestStructure(details: "TabularDataset featureCount \(d) out of range")
        }
        if let featureLabels, featureLabels.count != d {
            throw .invalidRequestStructure(details: "TabularDataset featureLabels count must match \(d)")
        }
        for row in samples where row.count != d || !row.allSatisfy(\.isFinite) {
            throw .invalidRequestStructure(details: "TabularDataset row has invalid length or non-finite value")
        }
        guard targets.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "TabularDataset targets contain non-finite value")
        }
    }
}

public struct ScreenedPairScore: Sendable, Equatable, Codable {
    public var first: Int
    public var second: Int
    public var score: Double
    public var labels: [String]

    public init(first: Int, second: Int, score: Double, labels: [String] = []) {
        self.first = first
        self.second = second
        self.score = score
        self.labels = labels
    }
}

public struct ArchipelagoReport: Sendable, Equatable, Codable {
    public var pairwiseScores: [ScreenedPairScore]
    public var islands: [[Int]]
    public var islandAttributions: [InteractionEntry]
    public var efficiencyError: Double

    public init(
        pairwiseScores: [ScreenedPairScore],
        islands: [[Int]],
        islandAttributions: [InteractionEntry],
        efficiencyError: Double
    ) {
        self.pairwiseScores = pairwiseScores
        self.islands = islands
        self.islandAttributions = islandAttributions
        self.efficiencyError = efficiencyError
    }
}

public struct ScreeningAndIndices1196Request: Sendable, Equatable, Codable {
    public var game: InlineCoalitionGameSpec?
    public var predictor: TabularPredictor?
    public var treeEnsemble: ContinuousTreeEnsemble?
    public var sample: [Double]?
    public var baseline: [Double]?
    public var background: [[Double]]?
    public var dataset: TabularDataset?
    public var prompt: String?
    public var spans: [String]?
    public var baselineText: String?
    public var completion: String?
    public var index: ExtendedIndexKind?
    public var screeningMethod: ScreeningMethod?
    public var semantics: RemovalSemantics = .baseline
    public var treeMode: TreeSHAPMode = .interventional
    public var hierarchy: HierarchyConstraint = .strong
    public var maxOrder: Int = 2
    public var budget: Int = 128
    public var banzhafP: Double = 0.5
    public var paired: Bool = true
    public var seed: UInt64 = 42
    public var topK: Int = 16
    public var archipelagoThreshold: Double = 1e-4
    public var conditionalSamples: Int = 32

    public init(
        game: InlineCoalitionGameSpec? = nil,
        predictor: TabularPredictor? = nil,
        treeEnsemble: ContinuousTreeEnsemble? = nil,
        dataset: TabularDataset? = nil,
        index: ExtendedIndexKind? = nil,
        screeningMethod: ScreeningMethod? = nil
    ) {
        self.game = game
        self.predictor = predictor
        self.treeEnsemble = treeEnsemble
        self.dataset = dataset
        self.index = index
        self.screeningMethod = screeningMethod
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        game = try c.decodeIfPresent(InlineCoalitionGameSpec.self, forKey: .game)
        predictor = try c.decodeIfPresent(TabularPredictor.self, forKey: .predictor)
        treeEnsemble = try c.decodeIfPresent(ContinuousTreeEnsemble.self, forKey: .treeEnsemble)
        sample = try c.decodeIfPresent([Double].self, forKey: .sample)
        baseline = try c.decodeIfPresent([Double].self, forKey: .baseline)
        background = try c.decodeIfPresent([[Double]].self, forKey: .background)
        dataset = try c.decodeIfPresent(TabularDataset.self, forKey: .dataset)
        prompt = try c.decodeIfPresent(String.self, forKey: .prompt)
        spans = try c.decodeIfPresent([String].self, forKey: .spans)
        baselineText = try c.decodeIfPresent(String.self, forKey: .baselineText)
        completion = try c.decodeIfPresent(String.self, forKey: .completion)
        index = try c.decodeIfPresent(ExtendedIndexKind.self, forKey: .index)
        screeningMethod = try c.decodeIfPresent(ScreeningMethod.self, forKey: .screeningMethod)
        semantics = try c.decodeIfPresent(RemovalSemantics.self, forKey: .semantics) ?? .baseline
        treeMode = try c.decodeIfPresent(TreeSHAPMode.self, forKey: .treeMode) ?? .interventional
        hierarchy = try c.decodeIfPresent(HierarchyConstraint.self, forKey: .hierarchy) ?? .strong
        maxOrder = try c.decodeIfPresent(Int.self, forKey: .maxOrder) ?? 2
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 128
        banzhafP = try c.decodeIfPresent(Double.self, forKey: .banzhafP) ?? 0.5
        paired = try c.decodeIfPresent(Bool.self, forKey: .paired) ?? true
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 16
        archipelagoThreshold = try c.decodeIfPresent(Double.self, forKey: .archipelagoThreshold) ?? 1e-4
        conditionalSamples = try c.decodeIfPresent(Int.self, forKey: .conditionalSamples) ?? 32
    }

    public func resolvedSpans() -> [String] {
        if let spans, !spans.isEmpty { return spans }
        guard let prompt else { return [] }
        return prompt.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    public func validate() throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxOrder).contains(maxOrder) else {
            throw .invalidRequestStructure(details: "maxOrder must be in 1...\(ExplainabilityLimits.maxOrder)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
        }
        guard banzhafP.isFinite, banzhafP > 0.0, banzhafP < 1.0 else {
            throw .invalidRequestStructure(details: "banzhafP must be in (0, 1)")
        }
        guard (1 ... ExplainabilityLimits.maxTopK).contains(topK) else {
            throw .invalidRequestStructure(details: "topK must be in 1...\(ExplainabilityLimits.maxTopK)")
        }
        let hasAnySource = game != nil || predictor != nil || treeEnsemble != nil || dataset != nil || prompt != nil || spans != nil
        guard hasAnySource else {
            throw .invalidRequestStructure(details: "request requires game, predictor, treeEnsemble, dataset, or prompt/spans")
        }
        if let game { try game.validate() }
        if let dataset { try dataset.validate() }
        if let treeEnsemble { try treeEnsemble.validate() }
        if let predictor, let sample { try predictor.validate(featureCount: sample.count) }
    }
}

public struct ScreeningAndIndices1196Report: Sendable, Equatable, Codable {
    public var index: ExtendedIndexKind?
    public var removalSemantics: RemovalSemantics
    public var screeningMethod: ScreeningMethod?
    public var featureCount: Int
    public var featureLabels: [String]
    public var baselineValue: Double
    public var grandCoalitionValue: Double
    public var efficiencyError: Double
    public var evaluationsUsed: Int
    public var isExact: Bool
    public var entries: [InteractionEntry]
    public var mobiusDividends: [InteractionEntry]
    public var archipelago: ArchipelagoReport?
    public var screenedPairs: [ScreenedPairScore]

    public init(
        index: ExtendedIndexKind?,
        removalSemantics: RemovalSemantics,
        screeningMethod: ScreeningMethod?,
        featureCount: Int,
        featureLabels: [String]
    ) {
        self.index = index
        self.removalSemantics = removalSemantics
        self.screeningMethod = screeningMethod
        self.featureCount = featureCount
        self.featureLabels = featureLabels
        self.baselineValue = 0.0
        self.grandCoalitionValue = 0.0
        self.efficiencyError = 0.0
        self.evaluationsUsed = 0
        self.isExact = false
        self.entries = []
        self.mobiusDividends = []
        self.archipelago = nil
        self.screenedPairs = []
    }

    public mutating func populateSolved(
        explanation: InteractionExplanation,
        mobiusDividends: [InteractionEntry] = [],
        archipelago: ArchipelagoReport? = nil,
        topK: Int
    ) {
        let ranked = explanation.entries.sorted { abs($0.value) > abs($1.value) }
        self.baselineValue = explanation.baselineValue
        self.grandCoalitionValue = explanation.grandCoalitionValue
        self.efficiencyError = explanation.efficiencyError
        self.evaluationsUsed = explanation.evaluationsUsed
        self.isExact = explanation.isExact
        self.entries = Array(ranked.prefix(topK))
        self.mobiusDividends = mobiusDividends
        self.archipelago = archipelago
    }
}
