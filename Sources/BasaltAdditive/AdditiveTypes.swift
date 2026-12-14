import Foundation

public enum AdditiveLimits1203: Sendable {
    public static let maxSamples = 8192
    public static let maxFeatures = 256
    public static let maxPayloadBytes = 2 * 1024 * 1024
    public static let maxBasisKnots = 32
    public static let maxBins = 64
    public static let maxIterations = 512
    public static let maxBoostingRounds = 512
    public static let maxGPSamples = 180
    public static let maxInteractions = 32
    public static let maxHiddenWidth = 64
}

public enum AdditiveAction1203: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case fit, predict, inspect

    public init?(cliOrAPI raw: String) {
        self.init(rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }
}

public enum AdditiveFamily1203: String, Sendable, Equatable, Codable {
    case splineSparse = "spline_sparse"
    case boosted
    case distributional
}

public enum AdditiveMethod1203: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case spline, cosso, spam, hdam, ebm, ga2m, oak
    case additiveGP = "additive_gp"
    case skimFA = "skim_fa"
    case gamboostLSS = "gamboostlss"
    case namLSS = "nam_lss"
    case laNAM = "la_nam"

    public init?(cliOrAPI raw: String) {
        let norm = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_")
        switch norm {
        case "spline", "gam", "mgcv": self = .spline
        case "cosso": self = .cosso
        case "spam": self = .spam
        case "hdam": self = .hdam
        case "ebm": self = .ebm
        case "ga2m": self = .ga2m
        case "oak": self = .oak
        case "additive_gp", "additivegp": self = .additiveGP
        case "skim_fa", "skimfa": self = .skimFA
        case "gamboostlss", "gamboost_lss": self = .gamboostLSS
        case "nam_lss", "namlss": self = .namLSS
        case "la_nam", "lanam": self = .laNAM
        default: return nil
        }
    }

    public var family: AdditiveFamily1203 {
        switch self {
        case .spline, .cosso, .spam, .hdam: .splineSparse
        case .ebm, .ga2m: .boosted
        case .oak, .additiveGP, .skimFA, .gamboostLSS, .namLSS, .laNAM: .distributional
        }
    }
}

public struct AdditiveDataset1203: Sendable, Equatable, Codable {
    public let samples: [[Double]]
    public let targets: [Double]
    public let featureNames: [String]?

    enum CodingKeys: String, CodingKey { case samples, targets, featureNames }

    public init(samples: [[Double]], targets: [Double], featureNames: [String]? = nil) {
        self.samples = samples; self.targets = targets; self.featureNames = featureNames
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        samples = try c.decode([[Double]].self, forKey: .samples)
        targets = try c.decode([Double].self, forKey: .targets)
        featureNames = try c.decodeIfPresent([String].self, forKey: .featureNames)
    }

    public func resolvedFeatureNames() -> [String] {
        let d = samples.first?.count ?? 0
        if let featureNames, featureNames.count == d { return featureNames }
        return (0 ..< d).map { "x\($0)" }
    }
}

public struct AdditiveConfig1203: Sendable, Equatable, Codable {
    public let splineDegree: Int
    public let knotCount: Int
    public let lambda: Double?
    public let sparsityLambda: Double
    public let maxIterations: Int
    public let maxBins: Int
    public let learningRate: Double
    public let boostingRounds: Int
    public let maxInteractions: Int
    public let lengthscale: Double
    public let noiseVariance: Double
    public let seed: UInt64
    public let hiddenWidth: Int
    public let priorPrecision: Double
    public let zScore: Double

    struct Raw: Sendable {
        var splineDegree = 3; var knotCount = 8; var lambda: Double? = nil; var sparsityLambda = 0.08
        var maxIterations = 64; var maxBins = 16; var learningRate = 0.08; var boostingRounds = 60
        var maxInteractions = 4; var lengthscale = 1.0; var noiseVariance = 0.05; var seed: UInt64 = 42
        var hiddenWidth = 8; var priorPrecision = 0.1; var zScore = 1.96
    }

    enum CodingKeys: String, CodingKey {
        case splineDegree, knotCount, lambda, sparsityLambda, maxIterations
        case maxBins, learningRate, boostingRounds, maxInteractions, lengthscale
        case noiseVariance, seed, hiddenWidth, priorPrecision, zScore
    }

    init(_ raw: Raw) {
        splineDegree = raw.splineDegree; knotCount = raw.knotCount; lambda = raw.lambda
        sparsityLambda = raw.sparsityLambda; maxIterations = raw.maxIterations; maxBins = raw.maxBins
        learningRate = raw.learningRate; boostingRounds = raw.boostingRounds
        maxInteractions = raw.maxInteractions; lengthscale = raw.lengthscale
        noiseVariance = raw.noiseVariance; seed = raw.seed; hiddenWidth = raw.hiddenWidth
        priorPrecision = raw.priorPrecision; zScore = raw.zScore
    }

    public init(
        splineDegree: Int = 3, knotCount: Int = 8, lambda: Double? = nil,
        sparsityLambda: Double = 0.08, maxIterations: Int = 64, seed: UInt64 = 42
    ) {
        var r = Raw()
        r.splineDegree = splineDegree; r.knotCount = knotCount; r.lambda = lambda
        r.sparsityLambda = sparsityLambda; r.maxIterations = maxIterations; r.seed = seed
        self = AdditiveConfig1203(r)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        var r = Raw()
        r.splineDegree = try c.decodeIfPresent(Int.self, forKey: .splineDegree) ?? 3
        r.knotCount = try c.decodeIfPresent(Int.self, forKey: .knotCount) ?? 8
        r.lambda = try c.decodeIfPresent(Double.self, forKey: .lambda)
        r.sparsityLambda = try c.decodeIfPresent(Double.self, forKey: .sparsityLambda) ?? 0.08
        r.maxIterations = try c.decodeIfPresent(Int.self, forKey: .maxIterations) ?? 64
        r.maxBins = try c.decodeIfPresent(Int.self, forKey: .maxBins) ?? 16
        r.learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? 0.08
        r.boostingRounds = try c.decodeIfPresent(Int.self, forKey: .boostingRounds) ?? 60
        r.maxInteractions = try c.decodeIfPresent(Int.self, forKey: .maxInteractions) ?? 4
        r.lengthscale = try c.decodeIfPresent(Double.self, forKey: .lengthscale) ?? 1.0
        r.noiseVariance = try c.decodeIfPresent(Double.self, forKey: .noiseVariance) ?? 0.05
        r.seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        r.hiddenWidth = try c.decodeIfPresent(Int.self, forKey: .hiddenWidth) ?? 8
        r.priorPrecision = try c.decodeIfPresent(Double.self, forKey: .priorPrecision) ?? 0.1
        r.zScore = try c.decodeIfPresent(Double.self, forKey: .zScore) ?? 1.96
        self = AdditiveConfig1203(r)
    }

    private func toRaw() -> Raw {
        var r = Raw()
        r.splineDegree = splineDegree; r.knotCount = knotCount; r.lambda = lambda
        r.sparsityLambda = sparsityLambda; r.maxIterations = maxIterations; r.maxBins = maxBins
        r.learningRate = learningRate; r.boostingRounds = boostingRounds; r.maxInteractions = maxInteractions
        r.lengthscale = lengthscale; r.noiseVariance = noiseVariance; r.seed = seed
        r.hiddenWidth = hiddenWidth; r.priorPrecision = priorPrecision; r.zScore = zScore
        return r
    }

    public func withSpline(degree: Int? = nil, knotCount: Int? = nil, lambda: Double? = nil, sparsityLambda: Double? = nil, maxIterations: Int? = nil) -> AdditiveConfig1203 {
        var r = toRaw()
        if let degree { r.splineDegree = degree }
        if let knotCount { r.knotCount = knotCount }
        if let lambda { r.lambda = lambda }
        if let sparsityLambda { r.sparsityLambda = sparsityLambda }
        if let maxIterations { r.maxIterations = maxIterations }
        return AdditiveConfig1203(r)
    }

    public func withBoosting(maxBins: Int? = nil, learningRate: Double? = nil, boostingRounds: Int? = nil, maxInteractions: Int? = nil, seed: UInt64? = nil) -> AdditiveConfig1203 {
        var r = toRaw()
        if let maxBins { r.maxBins = maxBins }
        if let learningRate { r.learningRate = learningRate }
        if let boostingRounds { r.boostingRounds = boostingRounds }
        if let maxInteractions { r.maxInteractions = maxInteractions }
        if let seed { r.seed = seed }
        return AdditiveConfig1203(r)
    }

    public func withDistributional(lengthscale: Double? = nil, noiseVariance: Double? = nil, hiddenWidth: Int? = nil, priorPrecision: Double? = nil, zScore: Double? = nil) -> AdditiveConfig1203 {
        var r = toRaw()
        if let lengthscale { r.lengthscale = lengthscale }
        if let noiseVariance { r.noiseVariance = noiseVariance }
        if let hiddenWidth { r.hiddenWidth = hiddenWidth }
        if let priorPrecision { r.priorPrecision = priorPrecision }
        if let zScore { r.zScore = zScore }
        return AdditiveConfig1203(r)
    }
}

public struct AdditiveFitRequest1203: Sendable, Equatable, Codable {
    public let method: AdditiveMethod1203
    public let dataset: AdditiveDataset1203
    public let config: AdditiveConfig1203
    public let querySamples: [[Double]]?

    enum CodingKeys: String, CodingKey { case method, dataset, config, querySamples }

    public init(method: AdditiveMethod1203, dataset: AdditiveDataset1203, config: AdditiveConfig1203 = AdditiveConfig1203(), querySamples: [[Double]]? = nil) {
        self.method = method; self.dataset = dataset; self.config = config; self.querySamples = querySamples
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decode(AdditiveMethod1203.self, forKey: .method)
        dataset = try c.decode(AdditiveDataset1203.self, forKey: .dataset)
        config = try c.decodeIfPresent(AdditiveConfig1203.self, forKey: .config) ?? AdditiveConfig1203()
        querySamples = try c.decodeIfPresent([[Double]].self, forKey: .querySamples)
    }
}

public struct AdditiveDispatchRequest1203: Sendable, Equatable, Codable {
    public let action: AdditiveAction1203
    public let method: AdditiveMethod1203
    public let dataset: AdditiveDataset1203?
    public let config: AdditiveConfig1203
    public let fittedModel: AdditiveFittedModel1203?
    public let querySamples: [[Double]]?

    enum CodingKeys: String, CodingKey { case action, method, dataset, config, fittedModel, querySamples }

    public init(
        action: AdditiveAction1203 = .fit, method: AdditiveMethod1203 = .spline,
        dataset: AdditiveDataset1203? = nil, config: AdditiveConfig1203 = AdditiveConfig1203(),
        fittedModel: AdditiveFittedModel1203? = nil, querySamples: [[Double]]? = nil
    ) {
        self.action = action; self.method = method; self.dataset = dataset
        self.config = config; self.fittedModel = fittedModel; self.querySamples = querySamples
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedModel = try c.decodeIfPresent(AdditiveFittedModel1203.self, forKey: .fittedModel)
        let decodedQueries = try c.decodeIfPresent([[Double]].self, forKey: .querySamples)
        let inferredAction: AdditiveAction1203 = decodedModel != nil ? (decodedQueries != nil ? .predict : .inspect) : .fit
        action = try c.decodeIfPresent(AdditiveAction1203.self, forKey: .action) ?? inferredAction
        fittedModel = decodedModel
        method = try c.decodeIfPresent(AdditiveMethod1203.self, forKey: .method) ?? decodedModel?.method ?? .spline
        dataset = try c.decodeIfPresent(AdditiveDataset1203.self, forKey: .dataset)
        config = try c.decodeIfPresent(AdditiveConfig1203.self, forKey: .config) ?? AdditiveConfig1203()
        querySamples = decodedQueries
    }
}

public struct SplineComponent1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let knots: [Double]; public let degree: Int; public let coefficients: [Double]
    public let centerOffset: Double; public let selectedLambda: Double; public let l2Norm: Double; public let active: Bool

    struct Raw: Sendable {
        let featureIndex: Int; let knots: [Double]; let degree: Int; let coefficients: [Double]
        let centerOffset: Double; let selectedLambda: Double; let l2Norm: Double; let active: Bool
    }

    init(_ raw: Raw) {
        featureIndex = raw.featureIndex; knots = raw.knots; degree = raw.degree; coefficients = raw.coefficients
        centerOffset = raw.centerOffset; selectedLambda = raw.selectedLambda; l2Norm = raw.l2Norm; active = raw.active
    }
}

public struct KernelComponent1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let anchors: [Double]; public let weights: [Double]; public let centerOffset: Double
    public let domainMin: Double; public let domainMax: Double; public let order: Int; public let theta: Double
    public let l2Norm: Double; public let active: Bool

    struct Raw: Sendable {
        let featureIndex: Int; let anchors: [Double]; let weights: [Double]; let centerOffset: Double
        let domainMin: Double; let domainMax: Double; let order: Int; let theta: Double; let l2Norm: Double; let active: Bool
    }

    init(_ raw: Raw) {
        featureIndex = raw.featureIndex; anchors = raw.anchors; weights = raw.weights; centerOffset = raw.centerOffset
        domainMin = raw.domainMin; domainMax = raw.domainMax; order = raw.order; theta = raw.theta
        l2Norm = raw.l2Norm; active = raw.active
    }
}

public struct BoostedMainTable1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let edges: [Double]; public let scores: [Double]; public let variance: Double

    public init(featureIndex: Int, edges: [Double], scores: [Double], variance: Double) {
        self.featureIndex = featureIndex; self.edges = edges; self.scores = scores; self.variance = variance
    }
}

public struct BoostedPairTable1203: Sendable, Equatable, Codable {
    public let firstFeature: Int; public let secondFeature: Int; public let edgesFirst: [Double]; public let edgesSecond: [Double]
    public let scores: [Double]; public let fastScore: Double; public let variance: Double

    struct Raw: Sendable {
        let firstFeature: Int; let secondFeature: Int; let edgesFirst: [Double]; let edgesSecond: [Double]
        let scores: [Double]; let fastScore: Double; let variance: Double
    }

    init(_ raw: Raw) {
        firstFeature = raw.firstFeature; secondFeature = raw.secondFeature; edgesFirst = raw.edgesFirst
        edgesSecond = raw.edgesSecond; scores = raw.scores; fastScore = raw.fastScore; variance = raw.variance
    }
}

public struct GPFeatureKernelState1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let weight: Double; public let lengthscale: Double
    public let empColumnMeans: [Double]; public let empMeanNorm: Double; public let varianceShare: Double; public let active: Bool

    struct Raw: Sendable {
        let featureIndex: Int; let weight: Double; let lengthscale: Double
        let empColumnMeans: [Double]; let empMeanNorm: Double; let varianceShare: Double; let active: Bool
    }

    init(_ raw: Raw) {
        featureIndex = raw.featureIndex; weight = raw.weight; lengthscale = raw.lengthscale
        empColumnMeans = raw.empColumnMeans; empMeanNorm = raw.empMeanNorm; varianceShare = raw.varianceShare; active = raw.active
    }
}

public struct GPPairKernelWeight1203: Sendable, Equatable, Codable {
    public let firstFeature: Int; public let secondFeature: Int; public let weight: Double; public let score: Double

    public init(firstFeature: Int, secondFeature: Int, weight: Double, score: Double) {
        self.firstFeature = firstFeature; self.secondFeature = secondFeature; self.weight = weight; self.score = score
    }
}

public struct GPFittedModel1203: Sendable, Equatable, Codable {
    public let inducingX: [[Double]]; public let means: [Double]; public let scales: [Double]; public let intercept: Double
    public let noiseVariance: Double; public let signalVariance: Double; public let alpha: [Double]; public let choleskyL: [Double]
    public let orthogonalized: Bool; public let interactionWeight: Double
    public let featureStates: [GPFeatureKernelState1203]; public let pairWeights: [GPPairKernelWeight1203]

    struct Raw: Sendable {
        let inducingX: [[Double]]; let means: [Double]; let scales: [Double]; let intercept: Double
        let noiseVariance: Double; let signalVariance: Double; let alpha: [Double]; let choleskyL: [Double]
        let orthogonalized: Bool; let interactionWeight: Double
        let featureStates: [GPFeatureKernelState1203]; let pairWeights: [GPPairKernelWeight1203]
    }

    init(_ raw: Raw) {
        inducingX = raw.inducingX; means = raw.means; scales = raw.scales; intercept = raw.intercept
        noiseVariance = raw.noiseVariance; signalVariance = raw.signalVariance; alpha = raw.alpha
        choleskyL = raw.choleskyL; orthogonalized = raw.orthogonalized; interactionWeight = raw.interactionWeight
        featureStates = raw.featureStates; pairWeights = raw.pairWeights
    }
}

public struct NAMFeatureNet1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let w1: [Double]; public let b1: [Double]; public let w2Mu: [Double]
    public let w2LogSigma: [Double]; public let muCenter: Double; public let logSigmaCenter: Double; public let l2Norm: Double

    struct Raw: Sendable {
        let featureIndex: Int; let w1: [Double]; let b1: [Double]; let w2Mu: [Double]
        let w2LogSigma: [Double]; let muCenter: Double; let logSigmaCenter: Double; let l2Norm: Double
    }

    init(_ raw: Raw) {
        featureIndex = raw.featureIndex; w1 = raw.w1; b1 = raw.b1; w2Mu = raw.w2Mu
        w2LogSigma = raw.w2LogSigma; muCenter = raw.muCenter; logSigmaCenter = raw.logSigmaCenter; l2Norm = raw.l2Norm
    }
}

public struct NAMFittedModel1203: Sendable, Equatable, Codable {
    public let means: [Double]; public let scales: [Double]; public let muIntercept: Double; public let logSigmaIntercept: Double
    public let noiseVariance: Double; public let featureNets: [NAMFeatureNet1203]
    public let laplaceCovariance: [Double]; public let fullJacobianCovariance: Bool

    struct Raw: Sendable {
        let means: [Double]; let scales: [Double]; let muIntercept: Double; let logSigmaIntercept: Double
        let noiseVariance: Double; let featureNets: [NAMFeatureNet1203]
        let laplaceCovariance: [Double]; let fullJacobianCovariance: Bool
    }

    init(_ raw: Raw) {
        means = raw.means; scales = raw.scales; muIntercept = raw.muIntercept; logSigmaIntercept = raw.logSigmaIntercept
        noiseVariance = raw.noiseVariance; featureNets = raw.featureNets
        laplaceCovariance = raw.laplaceCovariance; fullJacobianCovariance = raw.fullJacobianCovariance
    }
}

public enum AdditiveModelRepresentation1203: Sendable, Equatable, Codable {
    case spline([SplineComponent1203])
    case kernel([KernelComponent1203])
    case boosted(mains: [BoostedMainTable1203], pairs: [BoostedPairTable1203])
    case gp(GPFittedModel1203)
    case gamboostLSS(mu: [SplineComponent1203], logSigma: [SplineComponent1203], logSigmaIntercept: Double)
    case nam(NAMFittedModel1203)
}

public struct AdditiveFeatureSummary1203: Sendable, Equatable, Codable {
    public let featureIndex: Int; public let featureName: String; public let importance: Double; public let varianceShare: Double
    public let selected: Bool; public let sampleGrid: [Double]; public let shapeValues: [Double]; public let stdValues: [Double]?

    struct Raw: Sendable {
        let featureIndex: Int; let featureName: String; let importance: Double; let varianceShare: Double
        let selected: Bool; let sampleGrid: [Double]; let shapeValues: [Double]; let stdValues: [Double]?
    }

    enum CodingKeys: String, CodingKey {
        case featureIndex, featureName, importance, varianceShare, selected, sampleGrid, shapeValues, stdValues
    }

    init(_ raw: Raw) {
        featureIndex = raw.featureIndex; featureName = raw.featureName; importance = raw.importance
        varianceShare = raw.varianceShare; selected = raw.selected; sampleGrid = raw.sampleGrid
        shapeValues = raw.shapeValues; stdValues = raw.stdValues
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        featureIndex = try c.decode(Int.self, forKey: .featureIndex)
        featureName = try c.decode(String.self, forKey: .featureName)
        importance = try c.decode(Double.self, forKey: .importance)
        varianceShare = try c.decode(Double.self, forKey: .varianceShare)
        selected = try c.decodeIfPresent(Bool.self, forKey: .selected) ?? true
        sampleGrid = try c.decodeIfPresent([Double].self, forKey: .sampleGrid) ?? []
        shapeValues = try c.decodeIfPresent([Double].self, forKey: .shapeValues) ?? []
        stdValues = try c.decodeIfPresent([Double].self, forKey: .stdValues)
    }
}

public struct AdditiveInteractionSummary1203: Sendable, Equatable, Codable {
    public let firstFeature: Int
    public let secondFeature: Int
    public let featureNames: [String]
    public let score: Double
    public let varianceShare: Double
    public let rank: Int

    public init(firstFeature: Int, secondFeature: Int, featureNames: [String], score: Double, varianceShare: Double, rank: Int) {
        self.firstFeature = firstFeature; self.secondFeature = secondFeature; self.featureNames = featureNames
        self.score = score; self.varianceShare = varianceShare; self.rank = rank
    }
}

public struct AdditivePrediction1203: Sendable, Equatable, Codable {
    public let mean: Double
    public let stdDev: Double?
    public let lowerBound: Double?
    public let upperBound: Double?
    public let logScale: Double?

    public init(mean: Double, stdDev: Double? = nil, lowerBound: Double? = nil, upperBound: Double? = nil, logScale: Double? = nil) {
        self.mean = mean; self.stdDev = stdDev; self.lowerBound = lowerBound; self.upperBound = upperBound; self.logScale = logScale
    }
}

public struct AdditiveDiagnostics1203: Sendable, Equatable, Codable {
    public let trainMSE: Double
    public let trainR2: Double
    public let selectedLambda: Double?
    public let gcvScore: Double?
    public let remlScore: Double?
    public let effectiveDegreesOfFreedom: Double?
    public let activeFeatureCount: Int
    public let maxKernelOrthogonalityError: Double?
    public let nll: Double?
    public let empiricalCoverage: Double?
    public let iterationsUsed: Int

    struct Raw: Sendable {
        var trainMSE: Double; var trainR2: Double; var selectedLambda: Double? = nil
        var gcvScore: Double? = nil; var remlScore: Double? = nil; var effectiveDegreesOfFreedom: Double? = nil
        var activeFeatureCount: Int; var maxKernelOrthogonalityError: Double? = nil
        var nll: Double? = nil; var empiricalCoverage: Double? = nil; var iterationsUsed: Int = 1
    }

    enum CodingKeys: String, CodingKey {
        case trainMSE, trainR2, selectedLambda, gcvScore, remlScore, effectiveDegreesOfFreedom
        case activeFeatureCount, maxKernelOrthogonalityError, nll, empiricalCoverage, iterationsUsed
    }

    init(_ raw: Raw) {
        trainMSE = raw.trainMSE; trainR2 = raw.trainR2; selectedLambda = raw.selectedLambda
        gcvScore = raw.gcvScore; remlScore = raw.remlScore; effectiveDegreesOfFreedom = raw.effectiveDegreesOfFreedom
        activeFeatureCount = raw.activeFeatureCount; maxKernelOrthogonalityError = raw.maxKernelOrthogonalityError
        nll = raw.nll; empiricalCoverage = raw.empiricalCoverage; iterationsUsed = raw.iterationsUsed
    }

    public init(trainMSE: Double, trainR2: Double, activeFeatureCount: Int, iterationsUsed: Int = 1) {
        self = AdditiveDiagnostics1203(Raw(trainMSE: trainMSE, trainR2: trainR2, activeFeatureCount: activeFeatureCount, iterationsUsed: iterationsUsed))
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        var r = Raw(
            trainMSE: try c.decode(Double.self, forKey: .trainMSE),
            trainR2: try c.decode(Double.self, forKey: .trainR2),
            activeFeatureCount: try c.decodeIfPresent(Int.self, forKey: .activeFeatureCount) ?? 0
        )
        r.selectedLambda = try c.decodeIfPresent(Double.self, forKey: .selectedLambda)
        r.gcvScore = try c.decodeIfPresent(Double.self, forKey: .gcvScore)
        r.remlScore = try c.decodeIfPresent(Double.self, forKey: .remlScore)
        r.effectiveDegreesOfFreedom = try c.decodeIfPresent(Double.self, forKey: .effectiveDegreesOfFreedom)
        r.maxKernelOrthogonalityError = try c.decodeIfPresent(Double.self, forKey: .maxKernelOrthogonalityError)
        r.nll = try c.decodeIfPresent(Double.self, forKey: .nll)
        r.empiricalCoverage = try c.decodeIfPresent(Double.self, forKey: .empiricalCoverage)
        r.iterationsUsed = try c.decodeIfPresent(Int.self, forKey: .iterationsUsed) ?? 1
        self = AdditiveDiagnostics1203(r)
    }
}

public struct AdditiveFittedModel1203: Sendable, Equatable, Codable {
    public let method: AdditiveMethod1203
    public let featureNames: [String]
    public let featureMins: [Double]
    public let featureMaxs: [Double]
    public let intercept: Double
    public let zScore: Double
    public let representation: AdditiveModelRepresentation1203
    public let featureSummaries: [AdditiveFeatureSummary1203]
    public let interactions: [AdditiveInteractionSummary1203]
    public let diagnostics: AdditiveDiagnostics1203

    struct Raw: Sendable {
        let method: AdditiveMethod1203; let featureNames: [String]; let featureMins: [Double]; let featureMaxs: [Double]
        let intercept: Double; let zScore: Double; let representation: AdditiveModelRepresentation1203
        let featureSummaries: [AdditiveFeatureSummary1203]; let interactions: [AdditiveInteractionSummary1203]
        let diagnostics: AdditiveDiagnostics1203
    }

    enum CodingKeys: String, CodingKey {
        case method, featureNames, featureMins, featureMaxs, intercept, zScore
        case representation, featureSummaries, interactions, diagnostics
    }

    init(_ raw: Raw) {
        method = raw.method; featureNames = raw.featureNames; featureMins = raw.featureMins; featureMaxs = raw.featureMaxs
        intercept = raw.intercept; zScore = raw.zScore; representation = raw.representation
        featureSummaries = raw.featureSummaries; interactions = raw.interactions; diagnostics = raw.diagnostics
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decode(AdditiveMethod1203.self, forKey: .method)
        featureNames = try c.decode([String].self, forKey: .featureNames)
        featureMins = try c.decode([Double].self, forKey: .featureMins)
        featureMaxs = try c.decode([Double].self, forKey: .featureMaxs)
        intercept = try c.decode(Double.self, forKey: .intercept)
        zScore = try c.decodeIfPresent(Double.self, forKey: .zScore) ?? 1.96
        representation = try c.decode(AdditiveModelRepresentation1203.self, forKey: .representation)
        featureSummaries = try c.decodeIfPresent([AdditiveFeatureSummary1203].self, forKey: .featureSummaries) ?? []
        interactions = try c.decodeIfPresent([AdditiveInteractionSummary1203].self, forKey: .interactions) ?? []
        diagnostics = try c.decode(AdditiveDiagnostics1203.self, forKey: .diagnostics)
    }
}

public struct AdditiveReport1203: Sendable, Equatable, Codable {
    public let action: AdditiveAction1203
    public let method: AdditiveMethod1203
    public let sampleCount: Int
    public let featureCount: Int
    public let featureSummaries: [AdditiveFeatureSummary1203]
    public let interactions: [AdditiveInteractionSummary1203]
    public let predictions: [AdditivePrediction1203]
    public let diagnostics: AdditiveDiagnostics1203
    public let fittedModel: AdditiveFittedModel1203?

    enum CodingKeys: String, CodingKey {
        case action, method, sampleCount, featureCount
        case featureSummaries, interactions, predictions, diagnostics, fittedModel
    }

    public init(
        action: AdditiveAction1203, sampleCount: Int, predictions: [AdditivePrediction1203],
        model: AdditiveFittedModel1203, includeModel: Bool = true
    ) {
        self.action = action; self.method = model.method; self.sampleCount = sampleCount
        self.featureCount = model.featureNames.count; self.featureSummaries = model.featureSummaries
        self.interactions = model.interactions; self.predictions = predictions
        self.diagnostics = model.diagnostics; self.fittedModel = includeModel ? model : nil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        action = try c.decode(AdditiveAction1203.self, forKey: .action)
        method = try c.decode(AdditiveMethod1203.self, forKey: .method)
        sampleCount = try c.decode(Int.self, forKey: .sampleCount)
        featureCount = try c.decode(Int.self, forKey: .featureCount)
        featureSummaries = try c.decodeIfPresent([AdditiveFeatureSummary1203].self, forKey: .featureSummaries) ?? []
        interactions = try c.decodeIfPresent([AdditiveInteractionSummary1203].self, forKey: .interactions) ?? []
        predictions = try c.decodeIfPresent([AdditivePrediction1203].self, forKey: .predictions) ?? []
        diagnostics = try c.decode(AdditiveDiagnostics1203.self, forKey: .diagnostics)
        fittedModel = try c.decodeIfPresent(AdditiveFittedModel1203.self, forKey: .fittedModel)
    }
}
