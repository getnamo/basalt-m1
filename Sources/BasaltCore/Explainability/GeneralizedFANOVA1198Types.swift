import Foundation

public struct FANOVATabularDataset: Sendable, Equatable, Codable {
    public var featureNames: [String]?
    public var samples: [[Double]]
    public var targets: [Double]
    public var weights: [Double]?
    public var binCount: Int

    public init(samples: [[Double]], targets: [Double], featureNames: [String]? = nil, weights: [Double]? = nil, binCount: Int = 4) {
        self.samples = samples; self.targets = targets; self.featureNames = featureNames; self.weights = weights; self.binCount = binCount
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        featureNames = try c.decodeIfPresent([String].self, forKey: .featureNames)
        samples = try c.decode([[Double]].self, forKey: .samples)
        targets = try c.decode([Double].self, forKey: .targets)
        weights = try c.decodeIfPresent([Double].self, forKey: .weights)
        binCount = try c.decodeIfPresent(Int.self, forKey: .binCount) ?? 4
    }
}

public struct FANOVADispatchRequest: Sendable, Equatable, Codable {
    public var method: FANOVAMethod
    public var dataset: FANOVATabularDataset?
    public var grid: FANOVAGridSpec?
    public var maxOrder: Int = 2
    public var maxIterations: Int = 128
    public var tolerance: Double = 1e-12
    public var ridge: Double = 1e-6
    public var suppressorThreshold: Double = 0.02
    public var clusterCorrelationThreshold: Double = 0.75
    public var rashomonEpsilon: Double = 0.05
    public var rashomonRelative: Bool = true
    public var representativeCount: Int = 5
    public var seed: UInt64 = 42

    public init(method: FANOVAMethod, dataset: FANOVATabularDataset? = nil, grid: FANOVAGridSpec? = nil, maxOrder: Int = 2) {
        self.method = method; self.dataset = dataset; self.grid = grid; self.maxOrder = maxOrder
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decode(FANOVAMethod.self, forKey: .method)
        dataset = try c.decodeIfPresent(FANOVATabularDataset.self, forKey: .dataset)
        grid = try c.decodeIfPresent(FANOVAGridSpec.self, forKey: .grid)
        maxOrder = try c.decodeIfPresent(Int.self, forKey: .maxOrder) ?? 2
        maxIterations = try c.decodeIfPresent(Int.self, forKey: .maxIterations) ?? 128
        tolerance = try c.decodeIfPresent(Double.self, forKey: .tolerance) ?? 1e-12
        ridge = try c.decodeIfPresent(Double.self, forKey: .ridge) ?? 1e-6
        suppressorThreshold = try c.decodeIfPresent(Double.self, forKey: .suppressorThreshold) ?? 0.02
        clusterCorrelationThreshold = try c.decodeIfPresent(Double.self, forKey: .clusterCorrelationThreshold) ?? 0.75
        rashomonEpsilon = try c.decodeIfPresent(Double.self, forKey: .rashomonEpsilon) ?? 0.05
        rashomonRelative = try c.decodeIfPresent(Bool.self, forKey: .rashomonRelative) ?? true
        representativeCount = try c.decodeIfPresent(Int.self, forKey: .representativeCount) ?? 5
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
    }

    public func validate() throws(BasaltError) {
        guard dataset != nil || grid != nil else { throw .invalidRequestStructure(details: "fanova: supply dataset or grid") }
        guard (1 ... 3).contains(maxOrder), (1 ... FANOVALimits1198.maxIterations).contains(maxIterations) else {
            throw .invalidRequestStructure(details: "fanova: invalid maxOrder or maxIterations")
        }
        guard tolerance.isFinite, tolerance > 0, ridge.isFinite, ridge >= 0,
              suppressorThreshold.isFinite, suppressorThreshold >= 0,
              clusterCorrelationThreshold.isFinite, clusterCorrelationThreshold > 0, clusterCorrelationThreshold <= 1 else {
            throw .invalidRequestStructure(details: "fanova: invalid numeric hyperparameters")
        }
        if let dataset { try FANOVAInputValidator.validateDataset(dataset) }
        if let grid { _ = try FANOVAInputValidator.validateGrid(grid) }
    }
}
