import BasaltCore
import Foundation
import MLX

public struct SphericalEMeansConfig: Sendable, Equatable {
    public var clusters: Int
    public var dimensions: Int
    public var etaMax: Float = 0.15
    public var etaMin: Float = 0.005
    public var totalSteps: Int64 = 1000
    public var tauSoft: Float = 0.1
    public var deadThresholdFactor: Float = 0.1
    public var revivalCheckInterval: Int64 = 10
    public var useDonorSplit: Bool = true
    public var seed: UInt64 = 1

    public init(clusters: Int, dimensions: Int, totalSteps: Int64 = 1000) {
        self.clusters = clusters
        self.dimensions = dimensions
        self.totalSteps = max(1, totalSteps)
    }

    public var minValidNorm: Float { 1e-3 * sqrt(Float(dimensions)) }
    public var deadWeightCutoff: Float { deadThresholdFactor / Float(clusters) }

    public static func scaledStepRate(etaRef: Float, batchSize: Int, refBatchSize: Int) -> Float {
        1.0 - pow(1.0 - etaRef, Float(max(1, batchSize)) / Float(max(1, refBatchSize)))
    }
}

public final class OnlineSphericalEMeansBank {
    public let config: SphericalEMeansConfig
    public internal(set) var sums: MLXArray
    public internal(set) var weights: MLXArray
    public internal(set) var step: MLXArray
    public internal(set) var isInitialized = false
    public var isFrozen = false
    var lastValidCentroids: MLXArray
    var initBuffer: [MLXArray] = []
    var rng: SplitMix64
    var hostRevivalTicks: Int64 = 0

    public init(config: SphericalEMeansConfig) {
        self.config = config
        let k = config.clusters
        let d = config.dimensions
        self.sums = MLXArray.zeros([k, d], dtype: .float32)
        self.weights = MLXArray.zeros([k], dtype: .float32)
        self.step = MLXArray([Int64(0)])
        self.lastValidCentroids = MLXArray.zeros([k, d], dtype: .float32)
        self.rng = SplitMix64(seed: config.seed)
    }

    public func currentEta() -> MLXArray {
        let clamped = MLX.minimum(step[0].asType(.float32), MLXArray(Float(config.totalSteps)))
        let progress = clamped / MLXArray(Float(max(1, config.totalSteps)))
        let halfCos = MLXArray(Float(0.5)) * (MLXArray(Float(1)) + MLX.cos(MLXArray(Float.pi) * progress))
        return MLXArray(config.etaMin) + MLXArray(config.etaMax - config.etaMin) * halfCos
    }

    public func centroids() -> MLXArray {
        let norms = MLX.sqrt(MLX.sum(sums * sums, axis: -1, keepDims: true))
        let threshold = MLX.maximum(MLXArray(Float(1e-12)), MLXArray(Float(1e-6)) * weights.expandedDimensions(axis: -1))
        let valid = norms .> threshold
        let normalized = sums / MLX.maximum(norms, MLXArray(Float(1e-12)))
        return MLX.where(valid, normalized, lastValidCentroids)
    }

    public func assign(_ inputs: MLXArray, validMask: MLXArray? = nil) -> (hard: MLXArray, soft: MLXArray, novelty: MLXArray) {
        let f = inputs.asType(.float32)
        let b = f.dim(0)
        let k = config.clusters
        let rawNorms = MLX.sqrt(MLX.sum(f * f, axis: -1, keepDims: true))
        var valid = rawNorms.squeezed(axis: -1) .>= MLXArray(config.minValidNorm)
        if let validMask { valid = valid .&& validMask.asType(.bool) }
        guard isInitialized, b > 0 else {
            let uniform = MLXArray.full([b, k], values: MLXArray(1.0 / Float(k)), dtype: .float32)
            return (MLXArray.zeros([b], dtype: .int32), uniform, MLXArray.zeros([b], dtype: .float32))
        }
        let unit = f / MLX.maximum(rawNorms, MLXArray(Float(1e-12)))
        let c = centroids()
        let sims = matmul(unit, c.swappedAxes(-1, -2))
        let hard = argMax(sims, axis: -1).asType(.int32)
        let softValid = softmax(sims / MLXArray(config.tauSoft), axis: -1)
        let uniform = MLXArray.full([b, k], values: MLXArray(1.0 / Float(k)), dtype: .float32)
        let soft = MLX.where(valid.expandedDimensions(axis: -1), softValid, uniform)
        let rawNovelty = MLX.maximum(MLXArray(Float(0)), MLXArray(Float(1)) - MLX.max(sims, axis: -1))
        let novelty = MLX.where(valid, rawNovelty, MLXArray(Float(0)))
        return (hard, soft, novelty)
    }

    public func update(_ inputs: MLXArray, validMask: MLXArray? = nil, stepOverride: Float? = nil) {
        guard !isFrozen else { return }
        let f = inputs.asType(.float32)
        guard f.ndim == 2, f.dim(0) > 0 else { return }
        let norms = MLX.sqrt(MLX.sum(f * f, axis: -1, keepDims: true))
        var valid = norms.squeezed(axis: -1) .>= MLXArray(config.minValidNorm)
        if let validMask { valid = valid .&& validMask.asType(.bool) }
        let unit = f / MLX.maximum(norms, MLXArray(Float(1e-12)))

        if !isInitialized {
            initializeFromValid(unit: unit, validMask: valid)
            guard isInitialized else { return }
        }

        let validFloat = valid.asType(.float32)
        let bValid = validFloat.sum()
        let hasValid = bValid .> MLXArray(Float(0))
        let currentC = centroids()
        let sims = matmul(unit, currentC.swappedAxes(-1, -2))
        let hard = argMax(sims, axis: -1)
        let oneHot = (hard.expandedDimensions(axis: -1) .== MLXArray(Array(0 ..< config.clusters).map(Int32.init))).asType(.float32)
        let maskedAssign = oneHot * validFloat.expandedDimensions(axis: -1)
        let counts = MLX.sum(maskedAssign, axis: 0)
        let baseEta = stepOverride.map { MLXArray($0) } ?? currentEta()
        let eta = MLX.where(hasValid, baseEta, MLXArray(Float(0)))
        let keep = MLXArray(Float(1)) - eta
        let invValid = MLXArray(Float(1)) / MLX.maximum(bValid, MLXArray(Float(1)))
        let nextW = keep * weights + eta * (counts * invValid)
        let rawS = keep * sums + eta * (matmul(maskedAssign.swappedAxes(-1, -2), unit) * invValid)
        let sNorm = MLX.sqrt(MLX.sum(rawS * rawS, axis: -1, keepDims: true))
        let safeThresh = MLX.maximum(MLXArray(Float(1e-12)), MLXArray(Float(1e-6)) * nextW.expandedDimensions(axis: -1))
        let validC = sNorm .> safeThresh
        let nextC = MLX.where(validC, rawS / MLX.maximum(sNorm, MLXArray(Float(1e-12))), currentC)
        let fallbackS = MLX.maximum(nextW.expandedDimensions(axis: -1), MLXArray(Float(1e-12))) * currentC
        sums = MLX.where(hasValid, MLX.where(validC, rawS, fallbackS), sums)
        weights = MLX.where(hasValid, nextW, weights)
        lastValidCentroids = MLX.where(hasValid, nextC, lastValidCentroids)
        step = step + MLX.where(hasValid, MLXArray([Int64(1)]), MLXArray([Int64(0)]))
        hostRevivalTicks += 1
        if config.revivalCheckInterval > 0, hostRevivalTicks % config.revivalCheckInterval == 0 {
            reviveDeadClusters(unit: unit, validMask: valid)
        }
    }

    public func exportArrays(prefix: String) -> [String: MLXArray] {
        ["\(prefix).sums": sums, "\(prefix).weights": weights, "\(prefix).step": step]
    }

    public func loadArrays(_ arrays: [String: MLXArray], prefix: String) {
        if let s = arrays["\(prefix).sums"], let w = arrays["\(prefix).weights"], let st = arrays["\(prefix).step"] {
            sums = s.asType(.float32)
            weights = w.asType(.float32)
            step = st.asType(.int64)
            isInitialized = true
            lastValidCentroids = centroids()
        }
    }
}
