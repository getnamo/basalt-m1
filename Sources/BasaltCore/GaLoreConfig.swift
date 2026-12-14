import Foundation

public enum GaLoreOrientation: String, Sendable, Codable, Equatable {
    case left
    case right
}

public struct GaLoreMemoryEstimate: Sendable, Codable, Equatable {
    public var matrixParams: Int
    public var totalProjectorBytes: Int64
    public var totalMomentBytes: Int64
    public var totalGaLoreBytes: Int64
    public var equivalentAdamWBytes: Int64

    public var compressedFraction: Double {
        guard equivalentAdamWBytes > 0 else { return 1.0 }
        return Double(totalGaLoreBytes) / Double(equivalentAdamWBytes)
    }

    public init(
        matrixParams: Int,
        totalProjectorBytes: Int64,
        totalMomentBytes: Int64,
        totalGaLoreBytes: Int64,
        equivalentAdamWBytes: Int64
    ) {
        self.matrixParams = matrixParams
        self.totalProjectorBytes = totalProjectorBytes
        self.totalMomentBytes = totalMomentBytes
        self.totalGaLoreBytes = totalGaLoreBytes
        self.equivalentAdamWBytes = equivalentAdamWBytes
    }
}

public struct GaLoreConfig: Sendable, Codable, Equatable {
    public static let defaultRank = 128
    public static let defaultUpdateProjGap = 200
    public static let defaultScale: Float = 0.25
    public static let defaultBeta1: Float = 0.9
    public static let defaultBeta2: Float = 0.999
    public static let defaultEps: Float = 1e-8
    public static let defaultMinMatrixDim = 1
    public static let defaultAdaptiveRank = false
    public static let momentQuantGroupSize = 64
    public static let projectorQuantGroupSize = 32
    public static let adaptiveEnergyThreshold: Double = 0.99
    public static let rankRange = 1 ... 2_048
    public static let updateProjGapRange = 1 ... 10_000
    public static let validStateBits: Set<Int> = [8, 32]
    public static let validProjectorBits: Set<Int> = [4, 16, 32]

    public static let galoreDefault = GaLoreConfig(stateBits: 32, projectorBits: 32)
    public static let qgaloreDefault = GaLoreConfig(stateBits: 8, projectorBits: 4)

    public var rank: Int
    public var updateProjGap: Int
    public var scale: Float
    public var beta1: Float
    public var beta2: Float
    public var eps: Float
    public var stateBits: Int
    public var projectorBits: Int
    public var minMatrixDim: Int
    public var adaptiveRank: Bool
    public var minRank: Int?

    public init(
        rank: Int = defaultRank,
        updateProjGap: Int = defaultUpdateProjGap,
        scale: Float = defaultScale,
        stateBits: Int = 32,
        projectorBits: Int = 32
    ) {
        self.rank = rank
        self.updateProjGap = updateProjGap
        self.scale = scale
        self.beta1 = Self.defaultBeta1
        self.beta2 = Self.defaultBeta2
        self.eps = Self.defaultEps
        self.stateBits = stateBits
        self.projectorBits = projectorBits
        self.minMatrixDim = Self.defaultMinMatrixDim
        self.adaptiveRank = Self.defaultAdaptiveRank
        self.minRank = nil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.rank = try c.decodeIfPresent(Int.self, forKey: .rank) ?? Self.defaultRank
        self.updateProjGap = try c.decodeIfPresent(Int.self, forKey: .updateProjGap) ?? Self.defaultUpdateProjGap
        self.scale = try c.decodeIfPresent(Float.self, forKey: .scale) ?? Self.defaultScale
        self.beta1 = try c.decodeIfPresent(Float.self, forKey: .beta1) ?? Self.defaultBeta1
        self.beta2 = try c.decodeIfPresent(Float.self, forKey: .beta2) ?? Self.defaultBeta2
        self.eps = try c.decodeIfPresent(Float.self, forKey: .eps) ?? Self.defaultEps
        self.stateBits = try c.decodeIfPresent(Int.self, forKey: .stateBits) ?? 32
        self.projectorBits = try c.decodeIfPresent(Int.self, forKey: .projectorBits) ?? 32
        self.minMatrixDim = try c.decodeIfPresent(Int.self, forKey: .minMatrixDim) ?? Self.defaultMinMatrixDim
        self.adaptiveRank = try c.decodeIfPresent(Bool.self, forKey: .adaptiveRank) ?? Self.defaultAdaptiveRank
        self.minRank = try c.decodeIfPresent(Int.self, forKey: .minRank)
    }

    public static func `default`(for kind: TrainingOptimizerKind) -> GaLoreConfig {
        kind == .qgalore ? .qgaloreDefault : .galoreDefault
    }

    public func effectiveMinRank(maxRank: Int) -> Int {
        min(maxRank, max(1, minRank ?? max(1, rank / 4)))
    }

    public func validate(prefix: String = "galore") throws(BasaltError) {
        guard Self.rankRange.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must be in \(Self.rankRange)")
        }
        guard Self.updateProjGapRange.contains(updateProjGap) else {
            throw .invalidRequestStructure(details: "\(prefix): updateProjGap must be in \(Self.updateProjGapRange)")
        }
        try validateScalars(prefix: prefix)
        guard Self.validStateBits.contains(stateBits) else {
            throw .invalidRequestStructure(details: "\(prefix): stateBits must be 8 or 32")
        }
        guard Self.validProjectorBits.contains(projectorBits) else {
            throw .invalidRequestStructure(details: "\(prefix): projectorBits must be 4, 16, or 32")
        }
        guard minMatrixDim >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): minMatrixDim must be >= 1")
        }
        if let minRank {
            guard minRank >= 1, minRank <= rank else {
                throw .invalidRequestStructure(details: "\(prefix): minRank must lie in 1...\(rank)")
            }
        }
    }

    private func validateScalars(prefix: String) throws(BasaltError) {
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        guard beta1.isFinite, beta1 >= 0, beta1 < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): beta1 must lie in [0, 1)")
        }
        guard beta2.isFinite, beta2 >= 0, beta2 < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): beta2 must lie in [0, 1)")
        }
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): eps must be finite and positive")
        }
    }
}

public enum GaLoreMath {
    public static func orientation(rows: Int, cols: Int) -> GaLoreOrientation {
        rows <= cols ? .left : .right
    }

    public static func canonicalShape(
        rows: Int,
        cols: Int
    ) -> (mEff: Int, nEff: Int, orientation: GaLoreOrientation) {
        (min(rows, cols), max(rows, cols), orientation(rows: rows, cols: cols))
    }

    public static func isEligible(shape: [Int], config: GaLoreConfig) -> Bool {
        guard shape.count == 2 else { return false }
        return shape[0] >= config.minMatrixDim
            && shape[1] >= config.minMatrixDim
            && min(shape[0], shape[1]) > 1
    }

    public static func isProjectorPackTransposed(mEff: Int, rEff: Int) -> Bool {
        rEff % GaLoreConfig.projectorQuantGroupSize != 0
            && mEff % GaLoreConfig.projectorQuantGroupSize == 0
    }

    public static func isProjectorPackedQuantized(mEff: Int, rEff: Int, bits: Int) -> Bool {
        guard bits == 4 else { return false }
        return rEff % GaLoreConfig.projectorQuantGroupSize == 0
            || mEff % GaLoreConfig.projectorQuantGroupSize == 0
    }

    public static func adaptedRank(
        singularValues: [Float],
        currentRank: Int,
        minRank: Int,
        maxRank: Int
    ) -> Int {
        let hi = max(1, maxRank)
        let lo = max(1, min(minRank, hi))
        let fallback = max(lo, min(currentRank, hi))
        guard !singularValues.isEmpty else { return fallback }
        let limit = min(singularValues.count, hi)
        var totalEnergy = 0.0
        for index in 0 ..< limit {
            let value = Double(singularValues[index])
            guard value.isFinite, value > 0 else { continue }
            totalEnergy += value * value
        }
        guard totalEnergy > 0 else { return fallback }
        let target = totalEnergy * GaLoreConfig.adaptiveEnergyThreshold
        var cumulative = 0.0
        for index in 0 ..< limit {
            let value = Double(singularValues[index])
            if value.isFinite, value > 0 {
                cumulative += value * value
            }
            let candidate = index + 1
            if cumulative >= target, candidate >= lo {
                return candidate
            }
        }
        return hi
    }

    public static func memoryEstimate(
        shapes: [[Int]],
        config: GaLoreConfig
    ) -> GaLoreMemoryEstimate {
        var matrixParams = 0
        var projectorBytes: Int64 = 0
        var momentBytes: Int64 = 0
        var adamwBytes: Int64 = 0
        for shape in shapes {
            let count = shape.reduce(1, *)
            let denseAdam = Int64(count) * 8
            adamwBytes += denseAdam
            guard isEligible(shape: shape, config: config) else {
                momentBytes += denseAdam
                continue
            }
            matrixParams += count
            let canonical = canonicalShape(rows: shape[0], cols: shape[1])
            let rEff = min(config.rank, canonical.mEff)
            projectorBytes += estimatedProjectorBytes(
                mEff: canonical.mEff,
                rEff: rEff,
                bits: config.projectorBits
            )
            momentBytes += estimatedMomentBytes(
                rows: rEff,
                cols: canonical.nEff,
                stateBits: config.stateBits
            )
        }
        return GaLoreMemoryEstimate(
            matrixParams: matrixParams,
            totalProjectorBytes: projectorBytes,
            totalMomentBytes: momentBytes,
            totalGaLoreBytes: projectorBytes + momentBytes,
            equivalentAdamWBytes: adamwBytes
        )
    }

    private static func estimatedProjectorBytes(mEff: Int, rEff: Int, bits: Int) -> Int64 {
        let elements = Int64(mEff) * Int64(rEff)
        if isProjectorPackedQuantized(mEff: mEff, rEff: rEff, bits: bits) {
            let groupSize = GaLoreConfig.projectorQuantGroupSize
            let inner = rEff % groupSize == 0 ? rEff : mEff
            let outer = rEff % groupSize == 0 ? mEff : rEff
            let groups = Int64(outer) * Int64(inner / groupSize)
            return elements / 2 + groups * 4
        }
        let bytesPerElement: Int64 = bits == 32 ? 4 : 2
        return elements * bytesPerElement
    }

    private static func estimatedMomentBytes(rows: Int, cols: Int, stateBits: Int) -> Int64 {
        let elements = Int64(rows) * Int64(cols)
        guard stateBits == 8 else { return elements * 8 }
        let groupSize = Int64(GaLoreConfig.momentQuantGroupSize)
        let numGroups = (elements + groupSize - 1) / groupSize
        let perTensor = elements + numGroups * 2 + 4
        return perTensor * 2
    }
}
