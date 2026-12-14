import BasaltCore
import MLX

public struct EMeansLloydComparison: Sendable, Codable, Equatable {
    public let clusters: Int
    public let eMeans: QuantizerTrainerStats
    public let lloyd: QuantizerTrainerStats

    public init(clusters: Int, eMeans: QuantizerTrainerStats, lloyd: QuantizerTrainerStats) {
        self.clusters = clusters
        self.eMeans = eMeans
        self.lloyd = lloyd
    }
}

public extension EMeans {
    static func fitLloyd(
        _ points: MLXArray,
        clusters k: Int,
        epochs: Int = 25,
        seed: UInt64 = 0,
        precision: EMeansPrecision = .float32
    ) throws(EMeansError) -> (centroids: MLXArray, counts: MLXArray, mse: Float, deadClusters: Int) {
        guard points.ndim == 2 else {
            throw .invalidRank(expected: 2, actual: points.ndim)
        }
        let n = points.dim(0)
        let d = points.dim(1)
        guard k >= 1 && k <= n else {
            throw .invalidClusterCount(clusters: k, points: n)
        }
        guard d >= 1 else {
            throw .invalidDimension(d)
        }
        guard epochs >= 1 else {
            throw .invalidEpochs(Double(epochs))
        }
        let x = points.asType(.float32)
        var rng = SplitMix64(seed: seed)
        let initIdx = EMeansCore.sampleUniqueIndices(count: n, k: k, rng: &rng)
        var centers = x.take(MLXArray(initIdx), axis: 0)
        eval(x, centers)
        let clusterIds = k <= 64 ? MLXArray((0 ..< k).map(Int32.init)).reshaped(k, 1) : nil
        for _ in 0 ..< epochs {
            let assign = nearestIndices(points: x, centroids: centers, precision: precision)
            let (counts, sums) = lloydAccumulate(points: x, assign: assign, k: k, clusterIds: clusterIds)
            let expanded = expandedDimensions(counts, axis: -1)
            let updated = sums / maximum(expanded, MLXArray(Float(1)))
            centers = which(expanded .> MLXArray(Float(0)), updated, centers)
            eval(centers)
        }
        let finalAssign = nearestIndices(points: x, centroids: centers, precision: precision)
        let finalCounts = MLXArray.zeros([k], dtype: .float32).at[finalAssign].add(MLXArray(Float(1)))
        let sqErr = (x - centers.take(finalAssign, axis: 0)).square().sum()
        eval(centers, finalCounts, sqErr)
        let dead = finalCounts.asArray(Float.self).count { $0 == 0 }
        let mse = Float(Double(sqErr.item(Float.self)) / Double(max(1, n)))
        return (centers, finalCounts, mse, dead)
    }

    static func compareWithLloyd(
        _ points: MLXArray,
        clusters k: Int,
        eMeansEpochs: Double = 2.5,
        lloydEpochs: Int = 25,
        seed: UInt64 = 0
    ) throws(EMeansError) -> EMeansLloydComparison {
        let x = points.asType(.float32)
        eval(x)
        let eStart = ContinuousClock.now
        let eRes = try fit(x, config: EMeansConfig(clusters: k, epochs: eMeansEpochs, seed: seed))
        eval(eRes.centroids, eRes.counts)
        let eMS = (ContinuousClock.now - eStart) / .milliseconds(1)
        let lStart = ContinuousClock.now
        let lRes = try fitLloyd(x, clusters: k, epochs: lloydEpochs, seed: seed)
        let lMS = (ContinuousClock.now - lStart) / .milliseconds(1)
        return EMeansLloydComparison(
            clusters: k,
            eMeans: QuantizerTrainerStats(
                mse: Double(eRes.metrics.trainMSE),
                elapsedMS: eMS,
                deadClusters: eRes.metrics.deadClusters,
                revivals: eRes.metrics.revivals),
            lloyd: QuantizerTrainerStats(
                mse: Double(lRes.mse),
                elapsedMS: lMS,
                deadClusters: lRes.deadClusters)
        )
    }

    private static func lloydAccumulate(
        points: MLXArray,
        assign: MLXArray,
        k: Int,
        clusterIds: MLXArray?
    ) -> (counts: MLXArray, sums: MLXArray) {
        if let clusterIds {
            let mask = (expandedDimensions(assign, axis: 0) .== clusterIds).asType(.float32)
            return (mask.sum(axis: -1), matmul(mask, points))
        }
        let counts = MLXArray.zeros([k], dtype: .float32).at[assign].add(MLXArray(Float(1)))
        let sums = MLXArray.zeros([k, points.dim(1)], dtype: .float32).at[assign].add(points)
        return (counts, sums)
    }
}
