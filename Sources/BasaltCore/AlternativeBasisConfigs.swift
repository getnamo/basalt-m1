import Foundation

public protocol AlternativeBasisConfig: Sendable, Codable, Equatable {
    var adapterScale: Float { get }
    var effectiveRankValue: Int { get }
    func parameterCount(inputDim: Int, outputDim: Int) -> Int
    func validate(prefix: String) throws(BasaltError)
    func validate(inputDim: Int, outputDim: Int, prefix: String) throws(BasaltError)
}

extension AlternativeBasisConfig {
    public func validate(inputDim: Int, outputDim: Int, prefix: String) throws(BasaltError) {
        try validate(prefix: prefix)
        guard inputDim > 0, outputDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be positive")
        }
    }

    public func parameterCount(projections: [(inputDim: Int, outputDim: Int)]) -> Int {
        projections.filter { $0.inputDim > 0 && $0.outputDim > 0 }
            .reduce(0) { $0 + parameterCount(inputDim: $1.inputDim, outputDim: $1.outputDim) }
    }
}

public struct FourierFTConfig: AlternativeBasisConfig {
    public static let allowedModeCounts = 1...1_048_576

    public var n: Int
    public var scale: Float
    public var seed: UInt64

    enum CodingKeys: String, CodingKey {
        case n
        case scale
        case seed
    }

    public init(n: Int = 1000, scale: Float = 20.0, seed: UInt64 = 42) {
        self.n = n
        self.scale = scale
        self.seed = seed
    }

    public var adapterScale: Float { scale }
    public var effectiveRankValue: Int { min(AdapterMethod.allowedRanks.upperBound, max(1, n)) }

    public static func hermitianModeCount(rows: Int, cols: Int) -> Int {
        guard rows > 0, cols > 0 else { return 0 }
        let boundaryCols = cols.isMultiple(of: 2) ? 2 : 1
        let interiorCols = max(0, (cols - 1) / 2)
        let boundaryRowsPerCol = rows / 2 + 1
        return boundaryCols * boundaryRowsPerCol + interiorCols * rows
    }

    public func resolvedModeCount(inputDim: Int, outputDim: Int) -> Int {
        min(n, Self.hermitianModeCount(rows: outputDim, cols: inputDim))
    }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0, n > 0 else { return 0 }
        return resolvedModeCount(inputDim: inputDim, outputDim: outputDim)
    }

    public func validate(prefix: String = "fourierft") throws(BasaltError) {
        guard Self.allowedModeCounts.contains(n) else {
            throw .invalidRequestStructure(details: "\(prefix): n must lie in \(Self.allowedModeCounts)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
    }
}

public struct HiRAConfig: AlternativeBasisConfig {
    public static let allowedRanks = 1...256

    public var rank: Int
    public var scale: Float
    public var allowAllLayers: Bool

    enum CodingKeys: String, CodingKey {
        case rank
        case scale
        case allowAllLayers = "allow_all_layers"
    }

    public init(rank: Int = 16, scale: Float = 20.0, allowAllLayers: Bool = false) {
        self.rank = rank
        self.scale = scale
        self.allowAllLayers = allowAllLayers
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rank = try c.decodeIfPresent(Int.self, forKey: .rank) ?? 16
        scale = try c.decodeIfPresent(Float.self, forKey: .scale) ?? 20.0
        allowAllLayers = try c.decodeIfPresent(Bool.self, forKey: .allowAllLayers) ?? false
    }

    public var adapterScale: Float { scale }
    public var effectiveRankValue: Int { min(AdapterMethod.allowedRanks.upperBound, max(1, rank)) }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0, rank > 0 else { return 0 }
        return rank * (inputDim + outputDim)
    }

    public func validate(prefix: String = "hira") throws(BasaltError) {
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
    }
}

public struct RoRAConfig: AlternativeBasisConfig {
    public static let allowedRanks = 1...256

    public var rank: Int
    public var scale: Float
    public var rankScalePower: Float
    public var learnableResidualScale: Bool

    enum CodingKeys: String, CodingKey {
        case rank
        case scale
        case rankScalePower = "rank_scale_power"
        case learnableResidualScale = "learnable_residual_scale"
    }

    public init(
        rank: Int = 32,
        scale: Float = 20.0,
        rankScalePower: Float = 0.5,
        learnableResidualScale: Bool = true
    ) {
        self.rank = rank
        self.scale = scale
        self.rankScalePower = rankScalePower
        self.learnableResidualScale = learnableResidualScale
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rank = try c.decodeIfPresent(Int.self, forKey: .rank) ?? 32
        scale = try c.decodeIfPresent(Float.self, forKey: .scale) ?? 20.0
        rankScalePower = try c.decodeIfPresent(Float.self, forKey: .rankScalePower) ?? 0.5
        learnableResidualScale = try c.decodeIfPresent(Bool.self, forKey: .learnableResidualScale) ?? true
    }

    public var effectiveScale: Float {
        scale / pow(Float(max(1, rank)), rankScalePower)
    }

    public var adapterScale: Float { effectiveScale }
    public var effectiveRankValue: Int { min(AdapterMethod.allowedRanks.upperBound, max(1, rank)) }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0, rank > 0 else { return 0 }
        return rank * (inputDim + outputDim) + (learnableResidualScale ? 1 : 0)
    }

    public func validate(prefix: String = "rora") throws(BasaltError) {
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        guard rankScalePower.isFinite, rankScalePower >= 0, rankScalePower <= 2.0 else {
            throw .invalidRequestStructure(details: "\(prefix): rankScalePower must be finite and in [0, 2]")
        }
    }
}

public struct LRLoRAConfig: AlternativeBasisConfig {
    public static let allowedRanks = 1...256
    public static let allowedKnots = 1...32

    public var rank: Int
    public var scale: Float
    public var numKnots: Int

    enum CodingKeys: String, CodingKey {
        case rank
        case scale
        case numKnots = "num_knots"
    }

    public init(rank: Int = 8, scale: Float = 20.0, numKnots: Int = 4) {
        self.rank = rank
        self.scale = scale
        self.numKnots = numKnots
    }

    public var adapterScale: Float { scale }
    public var effectiveRankValue: Int { min(AdapterMethod.allowedRanks.upperBound, max(1, rank)) }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0, rank > 0, numKnots > 0 else { return 0 }
        return rank * (inputDim + outputDim) + 3 * numKnots
    }

    public func validate(prefix: String = "lrlora") throws(BasaltError) {
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        guard Self.allowedKnots.contains(numKnots) else {
            throw .invalidRequestStructure(details: "\(prefix): numKnots must lie in \(Self.allowedKnots)")
        }
    }
}

public struct REDConfig: AlternativeBasisConfig {
    public var initScale: Float
    public var initBias: Float
    public var scale: Float

    enum CodingKeys: String, CodingKey {
        case initScale = "init_scale"
        case initBias = "init_bias"
        case scale
    }

    public init(initScale: Float = 1.0, initBias: Float = 0.0, scale: Float = 1.0) {
        self.initScale = initScale
        self.initBias = initBias
        self.scale = scale
    }

    public var adapterScale: Float { scale }
    public var effectiveRankValue: Int { 1 }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0 else { return 0 }
        return 2 * outputDim
    }

    public func validate(prefix: String = "red") throws(BasaltError) {
        guard initScale.isFinite else {
            throw .invalidRequestStructure(details: "\(prefix): initScale must be finite")
        }
        guard initBias.isFinite else {
            throw .invalidRequestStructure(details: "\(prefix): initBias must be finite")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
    }
}

public enum BitFitMode: String, Sendable, Codable, CaseIterable, Equatable {
    case existingOnly = "existing_only"
    case injectMissing = "inject_missing"
}

public struct BitFitConfig: AlternativeBasisConfig {
    public var mode: BitFitMode

    enum CodingKeys: String, CodingKey {
        case mode
    }

    public init(mode: BitFitMode = .injectMissing) {
        self.mode = mode
    }

    public var adapterScale: Float { 1.0 }
    public var effectiveRankValue: Int { 1 }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0 else { return 0 }
        return outputDim
    }

    public func validate(prefix: String = "bitfit") throws(BasaltError) {}
}

public enum SparseBasisKind: String, Sendable, Codable, CaseIterable, Equatable {
    case shira = "shira"
    case waveft = "waveft"
    case fishmask = "fishmask"
    case diffPruning = "diff_pruning"
}

public enum SHiRAMaskStrategy: String, Sendable, Codable, CaseIterable, Equatable {
    case random = "random"
    case magnitudeTopK = "magnitude_top_k"
}

public enum WaveletFamily: String, Sendable, Codable, CaseIterable, Equatable {
    case haar = "haar"
    case db2 = "db2"
}

public struct SparseTuning: Sendable, Codable, Equatable {
    public var maskStrategy: SHiRAMaskStrategy
    public var wavelet: WaveletFamily
    public var calibrationSamples: Int
    public var l0Weight: Float
    public var allowAllLayers: Bool
    public var fullRankConstant: Double

    public init(
        maskStrategy: SHiRAMaskStrategy = .random,
        wavelet: WaveletFamily = .haar,
        calibrationSamples: Int = 8,
        l0Weight: Float = 1e-3,
        allowAllLayers: Bool = false,
        fullRankConstant: Double = SparseWeightConfig.defaultFullRankConstant
    ) {
        self.maskStrategy = maskStrategy
        self.wavelet = wavelet
        self.calibrationSamples = calibrationSamples
        self.l0Weight = l0Weight
        self.allowAllLayers = allowAllLayers
        self.fullRankConstant = fullRankConstant
    }
}

public struct SparseWeightConfig: AlternativeBasisConfig {
    public static let defaultFullRankConstant: Double = 4.0
    public static let defaultFishMaskRatio: Double = 0.005

    public var kind: SparseBasisKind
    public var sparsityCount: Int?
    public var sparsityRatio: Double?
    public var scale: Float
    public var seed: UInt64
    public var tuning: SparseTuning

    enum CodingKeys: String, CodingKey {
        case kind
        case sparsityCount = "sparsity_count"
        case sparsityRatio = "sparsity_ratio"
        case scale
        case seed
        case maskStrategy = "mask_strategy"
        case wavelet
        case calibrationSamples = "calibration_samples"
        case l0Weight = "l0_weight"
        case allowAllLayers = "allow_all_layers"
        case fullRankConstant = "full_rank_constant"
    }

    public init(
        kind: SparseBasisKind,
        sparsityCount: Int? = nil,
        sparsityRatio: Double? = nil,
        scale: Float = 1.0,
        seed: UInt64 = 42,
        tuning: SparseTuning = SparseTuning()
    ) {
        self.kind = kind
        self.sparsityCount = sparsityCount
        self.sparsityRatio = sparsityRatio
        self.scale = scale
        self.seed = seed
        self.tuning = tuning
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        kind = try c.decode(SparseBasisKind.self, forKey: .kind)
        sparsityCount = try c.decodeIfPresent(Int.self, forKey: .sparsityCount)
        sparsityRatio = try c.decodeIfPresent(Double.self, forKey: .sparsityRatio)
        scale = try c.decodeIfPresent(Float.self, forKey: .scale) ?? 1.0
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        tuning = SparseTuning(
            maskStrategy: try c.decodeIfPresent(SHiRAMaskStrategy.self, forKey: .maskStrategy) ?? .random,
            wavelet: try c.decodeIfPresent(WaveletFamily.self, forKey: .wavelet) ?? .haar,
            calibrationSamples: try c.decodeIfPresent(Int.self, forKey: .calibrationSamples) ?? 8,
            l0Weight: try c.decodeIfPresent(Float.self, forKey: .l0Weight) ?? 1e-3,
            allowAllLayers: try c.decodeIfPresent(Bool.self, forKey: .allowAllLayers) ?? false,
            fullRankConstant: try c.decodeIfPresent(Double.self, forKey: .fullRankConstant) ?? Self.defaultFullRankConstant
        )
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(kind, forKey: .kind)
        try c.encodeIfPresent(sparsityCount, forKey: .sparsityCount)
        try c.encodeIfPresent(sparsityRatio, forKey: .sparsityRatio)
        try c.encode(scale, forKey: .scale)
        try c.encode(seed, forKey: .seed)
        try c.encode(tuning.maskStrategy, forKey: .maskStrategy)
        try c.encode(tuning.wavelet, forKey: .wavelet)
        try c.encode(tuning.calibrationSamples, forKey: .calibrationSamples)
        try c.encode(tuning.l0Weight, forKey: .l0Weight)
        try c.encode(tuning.allowAllLayers, forKey: .allowAllLayers)
        try c.encode(tuning.fullRankConstant, forKey: .fullRankConstant)
    }

    public var maskStrategy: SHiRAMaskStrategy {
        get { tuning.maskStrategy }
        set { tuning.maskStrategy = newValue }
    }

    public var wavelet: WaveletFamily {
        get { tuning.wavelet }
        set { tuning.wavelet = newValue }
    }

    public var calibrationSamples: Int {
        get { tuning.calibrationSamples }
        set { tuning.calibrationSamples = newValue }
    }

    public var l0Weight: Float {
        get { tuning.l0Weight }
        set { tuning.l0Weight = newValue }
    }

    public var allowAllLayers: Bool {
        get { tuning.allowAllLayers }
        set { tuning.allowAllLayers = newValue }
    }

    public var fullRankConstant: Double {
        get { tuning.fullRankConstant }
        set { tuning.fullRankConstant = newValue }
    }

    public var adapterScale: Float { scale }
    public var effectiveRankValue: Int { 1 }

    public static func fullRankSparsityCount(outputDim: Int, constant: Double = defaultFullRankConstant) -> Int {
        guard outputDim > 0 else { return 0 }
        return max(1, Int(ceil(Double(outputDim) * (log(Double(max(outputDim, 2))) + constant))))
    }

    public func resolvedEntryCount(inputDim: Int, outputDim: Int) -> Int {
        let total = inputDim * outputDim
        guard total > 0 else { return 0 }
        if kind == .diffPruning {
            return total
        }
        if let sparsityCount {
            return min(total, sparsityCount)
        }
        if let sparsityRatio {
            return min(total, max(1, Int((Double(total) * sparsityRatio).rounded())))
        }
        if kind == .fishmask {
            return min(total, max(1, Int((Double(total) * Self.defaultFishMaskRatio).rounded())))
        }
        return min(total, Self.fullRankSparsityCount(outputDim: outputDim, constant: tuning.fullRankConstant))
    }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0 else { return 0 }
        let count = resolvedEntryCount(inputDim: inputDim, outputDim: outputDim)
        return kind == .diffPruning ? 2 * count : count
    }

    public func validate(prefix: String = "sparse") throws(BasaltError) {
        guard sparsityCount == nil || sparsityRatio == nil else {
            throw .invalidRequestStructure(details: "\(prefix): specify either sparsityCount or sparsityRatio, not both")
        }
        if let sparsityCount, sparsityCount < 1 {
            throw .invalidRequestStructure(details: "\(prefix): sparsityCount must be positive")
        }
        if let sparsityRatio, !sparsityRatio.isFinite || sparsityRatio <= 0 || sparsityRatio > 1.0 {
            throw .invalidRequestStructure(details: "\(prefix): sparsityRatio must lie in (0, 1]")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        guard (1...512).contains(tuning.calibrationSamples) else {
            throw .invalidRequestStructure(details: "\(prefix): calibrationSamples must lie in 1...512")
        }
        guard tuning.l0Weight.isFinite, tuning.l0Weight >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): l0Weight must be finite and non-negative")
        }
        guard tuning.fullRankConstant.isFinite, tuning.fullRankConstant >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): fullRankConstant must be finite and non-negative")
        }
    }
}
