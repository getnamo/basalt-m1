import BasaltCore
import Foundation

public enum NeuralGAMLimits: Sendable {
    public static let maxFeatures = 64
    public static let maxSamples = 8192
    public static let maxEpochs = 500
    public static let maxHiddenWidth = 256
    public static let maxBasisCount = 64
    public static let maxOrder = 4
    public static let maxInteractions = 64
    public static let maxTrees = 64
    public static let maxTreeDepth = 4
    public static let maxRegimes = 16
    public static let maxBins = 64
    public static let maxPurifyIterations = 256
    public static let maxPayloadBytes = 2 * 1024 * 1024
}

public enum NeuralGAMFamily: String, Sendable, Equatable, Hashable, Codable {
    case neural
    case higherOrder = "higher_order"
    case purifiedAndRegional = "purified_and_regional"
    case foundation
}

public enum NeuralGAMMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case nam
    case gamiNet = "gami_net"
    case nodeGA2M = "node_ga2m"
    case nbm
    case honam
    case scalpolAM = "scalpol_am"
    case sian
    case gSlamin = "g_slamin"
    case ahofm
    case optFeature = "opt_feature"
    case salsa
    case nit
    case orsf
    case anovaTPNN = "anova_tpnn"
    case ram
    case calm
    case conditionalGAMTree = "conditional_gam_tree"
    case flagGAM = "flag_gam"
    case gamformer

    private static let aliases: [String: NeuralGAMMethod] = [
        "gaminet": .gamiNet,
        "node_gam": .nodeGA2M,
        "nodegam": .nodeGA2M,
        "scalpol": .scalpolAM,
        "gslamin": .gSlamin,
        "optfeature": .optFeature,
        "anovatpnn": .anovaTPNN,
        "conditional_gam_trees": .conditionalGAMTree,
        "flaggam": .flagGAM,
        "gam_former": .gamformer,
    ]

    private static let families: [NeuralGAMMethod: NeuralGAMFamily] = [
        .nam: .neural,
        .gamiNet: .neural,
        .nodeGA2M: .neural,
        .nbm: .neural,
        .honam: .neural,
        .scalpolAM: .neural,
        .sian: .higherOrder,
        .gSlamin: .higherOrder,
        .ahofm: .higherOrder,
        .optFeature: .higherOrder,
        .salsa: .higherOrder,
        .nit: .higherOrder,
        .orsf: .purifiedAndRegional,
        .anovaTPNN: .purifiedAndRegional,
        .ram: .purifiedAndRegional,
        .calm: .purifiedAndRegional,
        .conditionalGAMTree: .purifiedAndRegional,
        .flagGAM: .purifiedAndRegional,
        .gamformer: .foundation,
    ]

    public init?(flexibleRawValue raw: String) {
        let norm = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        if let exact = Self(rawValue: norm) {
            self = exact
            return
        }
        if let mapped = Self.aliases[norm] {
            self = mapped
            return
        }
        return nil
    }

    public var family: NeuralGAMFamily {
        Self.families[self] ?? .neural
    }
}

public struct NeuralGAMTrainConfig: Sendable, Equatable, Codable {
    public var epochs: Int = 80
    public var learningRate: Double = 0.05
    public var l2Penalty: Double = 1e-4
    public var sparsityPenalty: Double = 1e-3
    public var hiddenWidth: Int = 16
    public var basisCount: Int = 12
    public var maxOrder: Int = 2
    public var maxInteractions: Int = 6
    public var treeCount: Int = 6
    public var treeDepth: Int = 2
    public var regimeCount: Int = 3
    public var binCount: Int = 12
    public var purifyIterations: Int = 64
    public var purifyTolerance: Double = 1e-10
    public var heredityThreshold: Double = 0.02
    public var useExU: Bool = false
    public var seed: UInt64 = 42

    public init(
        epochs: Int = 80,
        learningRate: Double = 0.05,
        l2Penalty: Double = 1e-4,
        hiddenWidth: Int = 16,
        seed: UInt64 = 42
    ) {
        self.epochs = epochs
        self.learningRate = learningRate
        self.l2Penalty = l2Penalty
        self.hiddenWidth = hiddenWidth
        self.seed = seed
    }

    private enum CodingKeys: String, CodingKey {
        case epochs, learningRate, l2Penalty, sparsityPenalty, hiddenWidth, basisCount
        case maxOrder, maxInteractions, treeCount, treeDepth, regimeCount, binCount
        case purifyIterations, purifyTolerance, heredityThreshold, useExU, seed
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        epochs = try c.decodeIfPresent(Int.self, forKey: .epochs) ?? 80
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? 0.05
        l2Penalty = try c.decodeIfPresent(Double.self, forKey: .l2Penalty) ?? 1e-4
        sparsityPenalty = try c.decodeIfPresent(Double.self, forKey: .sparsityPenalty) ?? 1e-3
        hiddenWidth = try c.decodeIfPresent(Int.self, forKey: .hiddenWidth) ?? 16
        basisCount = try c.decodeIfPresent(Int.self, forKey: .basisCount) ?? 12
        maxOrder = try c.decodeIfPresent(Int.self, forKey: .maxOrder) ?? 2
        maxInteractions = try c.decodeIfPresent(Int.self, forKey: .maxInteractions) ?? 6
        treeCount = try c.decodeIfPresent(Int.self, forKey: .treeCount) ?? 6
        treeDepth = try c.decodeIfPresent(Int.self, forKey: .treeDepth) ?? 2
        regimeCount = try c.decodeIfPresent(Int.self, forKey: .regimeCount) ?? 3
        binCount = try c.decodeIfPresent(Int.self, forKey: .binCount) ?? 12
        purifyIterations = try c.decodeIfPresent(Int.self, forKey: .purifyIterations) ?? 64
        purifyTolerance = try c.decodeIfPresent(Double.self, forKey: .purifyTolerance) ?? 1e-10
        heredityThreshold = try c.decodeIfPresent(Double.self, forKey: .heredityThreshold) ?? 0.02
        useExU = try c.decodeIfPresent(Bool.self, forKey: .useExU) ?? false
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
    }

    public func validate() throws(BasaltError) {
        try validateOptimizationBounds()
        try validateStructuralBounds()
    }

    private func validateOptimizationBounds() throws(BasaltError) {
        guard (1 ... NeuralGAMLimits.maxEpochs).contains(epochs) else {
            throw .invalidRequestStructure(details: "config.epochs must be in 1...\(NeuralGAMLimits.maxEpochs)")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 1.0 else {
            throw .invalidRequestStructure(details: "config.learningRate must be in (0, 1]")
        }
        guard l2Penalty.isFinite, l2Penalty >= 0.0, sparsityPenalty.isFinite, sparsityPenalty >= 0.0 else {
            throw .invalidRequestStructure(details: "config penalties must be finite and non-negative")
        }
        guard purifyTolerance.isFinite, purifyTolerance > 0.0, heredityThreshold.isFinite, heredityThreshold >= 0.0 else {
            throw .invalidRequestStructure(details: "config purifyTolerance and heredityThreshold invalid")
        }
    }

    private func validateStructuralBounds() throws(BasaltError) {
        guard (2 ... NeuralGAMLimits.maxHiddenWidth).contains(hiddenWidth),
              (2 ... NeuralGAMLimits.maxBasisCount).contains(basisCount),
              (1 ... NeuralGAMLimits.maxOrder).contains(maxOrder) else {
            throw .invalidRequestStructure(details: "config hiddenWidth, basisCount, or maxOrder out of range")
        }
        guard (1 ... NeuralGAMLimits.maxInteractions).contains(maxInteractions),
              (1 ... NeuralGAMLimits.maxTrees).contains(treeCount),
              (1 ... NeuralGAMLimits.maxTreeDepth).contains(treeDepth) else {
            throw .invalidRequestStructure(details: "config interaction or tree bounds out of range")
        }
        guard (2 ... NeuralGAMLimits.maxRegimes).contains(regimeCount),
              (2 ... NeuralGAMLimits.maxBins).contains(binCount),
              (1 ... NeuralGAMLimits.maxPurifyIterations).contains(purifyIterations) else {
            throw .invalidRequestStructure(details: "config regimeCount, binCount, or purifyIterations out of range")
        }
    }
}

public struct NeuralGAMDataset: Sendable, Equatable, Codable {
    public var features: [[Double]]
    public var targets: [Double]
    public var queryFeatures: [[Double]]?
    public var featureNames: [String]?

    public init(
        features: [[Double]],
        targets: [Double],
        queryFeatures: [[Double]]? = nil,
        featureNames: [String]? = nil
    ) {
        self.features = features
        self.targets = targets
        self.queryFeatures = queryFeatures
        self.featureNames = featureNames
    }

    private enum CodingKeys: String, CodingKey {
        case features, targets, queryFeatures, featureNames
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        features = try c.decode([[Double]].self, forKey: .features)
        targets = try c.decode([Double].self, forKey: .targets)
        queryFeatures = try c.decodeIfPresent([[Double]].self, forKey: .queryFeatures)
        featureNames = try c.decodeIfPresent([String].self, forKey: .featureNames)
    }

    public func validate() throws(BasaltError) {
        guard (2 ... NeuralGAMLimits.maxSamples).contains(features.count),
              features.count == targets.count else {
            throw .invalidRequestStructure(details: "dataset requires 2...\(NeuralGAMLimits.maxSamples) aligned rows and targets")
        }
        let d = features[0].count
        guard (1 ... NeuralGAMLimits.maxFeatures).contains(d) else {
            throw .invalidRequestStructure(details: "dataset feature count must be in 1...\(NeuralGAMLimits.maxFeatures)")
        }
        if let names = featureNames, names.count != d {
            throw .invalidRequestStructure(details: "dataset.featureNames count mismatch")
        }
        try validateMatrix(features, expectedCols: d, label: "features")
        guard targets.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "dataset.targets must be finite")
        }
        if let query = queryFeatures {
            guard !query.isEmpty, query.count <= NeuralGAMLimits.maxSamples else {
                throw .invalidRequestStructure(details: "dataset.queryFeatures count out of range")
            }
            try validateMatrix(query, expectedCols: d, label: "queryFeatures")
        }
    }

    private func validateMatrix(_ rows: [[Double]], expectedCols: Int, label: String) throws(BasaltError) {
        for (idx, row) in rows.enumerated() {
            guard row.count == expectedCols, row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "dataset.\(label)[\(idx)] shape or finiteness invalid")
            }
        }
    }

    public func resolvedFeatureNames() -> [String] {
        let d = features.first?.count ?? 0
        if let featureNames, featureNames.count == d { return featureNames }
        return (0 ..< d).map { "x\($0)" }
    }
}

public struct NeuralGAMRequest: Sendable, Equatable, Codable {
    public var method: NeuralGAMMethod
    public var dataset: NeuralGAMDataset
    public var targetIndex: Int = 0
    public var config: NeuralGAMTrainConfig = NeuralGAMTrainConfig()

    public init(
        method: NeuralGAMMethod,
        dataset: NeuralGAMDataset,
        targetIndex: Int = 0,
        config: NeuralGAMTrainConfig = NeuralGAMTrainConfig()
    ) {
        self.method = method
        self.dataset = dataset
        self.targetIndex = targetIndex
        self.config = config
    }

    private enum CodingKeys: String, CodingKey {
        case method, dataset, targetIndex, config
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawMethod = try c.decode(String.self, forKey: .method)
        guard let parsed = NeuralGAMMethod(flexibleRawValue: rawMethod) else {
            throw DecodingError.dataCorruptedError(forKey: .method, in: c, debugDescription: "Unknown neural GAM method '\(rawMethod)'")
        }
        method = parsed
        dataset = try c.decode(NeuralGAMDataset.self, forKey: .dataset)
        targetIndex = try c.decodeIfPresent(Int.self, forKey: .targetIndex) ?? 0
        config = try c.decodeIfPresent(NeuralGAMTrainConfig.self, forKey: .config) ?? NeuralGAMTrainConfig()
    }

    public func validate() throws(BasaltError) {
        try dataset.validate()
        let evalCount = dataset.queryFeatures?.count ?? dataset.features.count
        guard (0 ..< evalCount).contains(targetIndex) else {
            throw .invalidRequestStructure(details: "targetIndex \(targetIndex) out of range 0..<\(evalCount)")
        }
        try config.validate()
    }

    public static func decodeAndValidate(from data: Data) throws(BasaltError) -> NeuralGAMRequest {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "additive_mlx")
        let req: NeuralGAMRequest
        do {
            req = try JSONDecoder().decode(NeuralGAMRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "additive_mlx: invalid JSON request: \(error.localizedDescription)")
        }
        try req.validate()
        return req
    }
}

public struct NeuralGAMShapeSummary: Sendable, Equatable, Codable {
    public var featureIndex: Int
    public var featureName: String
    public var targetContribution: Double
    public var meanAbsEffect: Double
    public var varianceShare: Double
    public var active: Bool
    public var binCenters: [Double]?
    public var binValues: [Double]?

    public init(
        featureIndex: Int,
        featureName: String,
        targetContribution: Double,
        meanAbsEffect: Double,
        varianceShare: Double,
        active: Bool = true
    ) {
        self.featureIndex = featureIndex
        self.featureName = featureName
        self.targetContribution = targetContribution
        self.meanAbsEffect = meanAbsEffect
        self.varianceShare = varianceShare
        self.active = active
    }
}

public struct NeuralGAMInteractionSummary: Sendable, Equatable, Codable {
    public var scope: [Int]
    public var featureNames: [String]
    public var order: Int
    public var strength: Double
    public var targetContribution: Double

    public init(
        scope: [Int],
        featureNames: [String],
        order: Int,
        strength: Double,
        targetContribution: Double
    ) {
        self.scope = scope
        self.featureNames = featureNames
        self.order = order
        self.strength = strength
        self.targetContribution = targetContribution
    }
}

public struct NeuralGAMRegimeSummary: Sendable, Equatable, Codable {
    public var regimeIndex: Int
    public var gateFeatureIndex: Int
    public var gateFeatureName: String
    public var threshold: Double
    public var sampleCount: Int
    public var weight: Double
    public var featureSlopes: [Double] = []
    public var flagDirection: String?

    public init(
        regimeIndex: Int,
        gateFeatureIndex: Int,
        gateFeatureName: String,
        threshold: Double,
        sampleCount: Int,
        weight: Double
    ) {
        self.regimeIndex = regimeIndex
        self.gateFeatureIndex = gateFeatureIndex
        self.gateFeatureName = gateFeatureName
        self.threshold = threshold
        self.sampleCount = sampleCount
        self.weight = weight
    }
}

public struct NeuralGAMPurificationMetrics: Sendable, Equatable, Codable {
    public var maxOrthogonalityViolation: Double
    public var predictionPreservationError: Double
    public var iterationsUsed: Int
    public var converged: Bool

    public init(
        maxOrthogonalityViolation: Double,
        predictionPreservationError: Double,
        iterationsUsed: Int,
        converged: Bool
    ) {
        self.maxOrthogonalityViolation = maxOrthogonalityViolation
        self.predictionPreservationError = predictionPreservationError
        self.iterationsUsed = iterationsUsed
        self.converged = converged
    }
}

public struct NeuralGAMReport: Sendable, Equatable, Codable {
    public var method: NeuralGAMMethod
    public var sampleCount: Int
    public var queryCount: Int
    public var featureCount: Int
    public var featureNames: [String]
    public var intercept: Double = 0.0
    public var predictions: [Double] = []
    public var queryPredictions: [Double] = []
    public var trainMSE: Double = 0.0
    public var rSquared: Double = 0.0
    public var lossHistory: [Double] = []
    public var shapeFunctions: [NeuralGAMShapeSummary] = []
    public var interactions: [NeuralGAMInteractionSummary] = []
    public var regimes: [NeuralGAMRegimeSummary] = []
    public var purification: NeuralGAMPurificationMetrics?
    public var basisSharingRatio: Double?
    public var activeStumpCount: Int?

    public init(
        method: NeuralGAMMethod,
        sampleCount: Int,
        queryCount: Int,
        featureCount: Int,
        featureNames: [String]
    ) {
        self.method = method
        self.sampleCount = sampleCount
        self.queryCount = queryCount
        self.featureCount = featureCount
        self.featureNames = featureNames
    }
}
