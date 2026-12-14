import BasaltCore
import Foundation
import MLX

extension OnlineSphericalEMeansBank {
    func initializeFromValid(unit: MLXArray, validMask: MLXArray) {
        let maskHost = validMask.asArray(Bool.self)
        let validRows = maskHost.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
        guard !validRows.isEmpty else { return }
        let selected = unit[MLXArray(validRows)]
        initBuffer.append(selected)
        let pooled = initBuffer.count == 1 ? initBuffer[0] : concatenated(initBuffer, axis: 0)
        guard pooled.dim(0) >= config.clusters else { return }
        initBuffer.removeAll()
        let jittered = Self.dedupedUnitPoints(pooled, rng: &rng)
        let k = config.clusters
        let picked = Self.farthestPointSample(jittered, count: k, rng: &rng)
        let w0 = MLXArray.full([k], values: MLXArray(1.0 / Float(k)), dtype: .float32)
        weights = w0
        sums = picked * w0.expandedDimensions(axis: -1)
        lastValidCentroids = picked
        isInitialized = true
    }

    static func dedupedUnitPoints(_ points: MLXArray, rng: inout SplitMix64) -> MLXArray {
        let n = points.dim(0)
        let d = points.dim(1)
        let seed = UInt64(rng.next())
        let eps = MLXRandom.normal([n, d], dtype: .float32, key: MLXRandom.key(seed)) * MLXArray(Float(0.01 / sqrt(Float(d))))
        let shifted = points + eps
        return shifted / MLX.maximum(MLX.sqrt(MLX.sum(shifted * shifted, axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
    }

    static func farthestPointSample(_ unitPoints: MLXArray, count k: Int, rng: inout SplitMix64) -> MLXArray {
        let n = unitPoints.dim(0)
        let firstIdx = Int32(rng.next() % UInt64(n))
        var chosen: [Int32] = [firstIdx]
        var maxSim = matmul(unitPoints, unitPoints[Int(firstIdx)].expandedDimensions(axis: -1)).squeezed(axis: -1)
        for _ in 1 ..< k {
            let nextIdx = argMin(maxSim, axis: 0).item(Int32.self)
            chosen.append(nextIdx)
            let simNew = matmul(unitPoints, unitPoints[Int(nextIdx)].expandedDimensions(axis: -1)).squeezed(axis: -1)
            maxSim = MLX.maximum(maxSim, simNew)
        }
        return unitPoints[MLXArray(chosen)]
    }

    func reviveDeadClusters(unit: MLXArray, validMask: MLXArray) {
        let wHost = weights.asArray(Float.self)
        let cutoff = config.deadWeightCutoff
        let dead = wHost.indices.filter { wHost[$0] < cutoff }
        guard !dead.isEmpty else { return }
        if dead.count == config.clusters {
            isInitialized = false
            initializeFromValid(unit: unit, validMask: validMask)
            return
        }
        guard config.useDonorSplit else {
            reviveUniformFraction(dead: dead, wHost: wHost, unit: unit, validMask: validMask)
            return
        }
        let pairs = EMeansCore.planRevivals(counts: wHost, threshold: config.deadThresholdFactor, rng: &rng)
        guard !pairs.isEmpty else { return }
        var cHost = centroids().asArray(Float.self)
        var wUpdated = wHost
        let d = config.dimensions
        let sigmaPerCoord = Float(0.01) / sqrt(Float(max(1, d)))
        for pair in pairs {
            let cDonor = Array(cHost[pair.donor * d ..< (pair.donor + 1) * d])
            let noise = (0 ..< d).map { _ in Float.random(in: -sigmaPerCoord ... sigmaPerCoord, using: &rng) * sqrt(3.0) }
            let dot = zip(noise, cDonor).reduce(Float(0)) { $0 + $1.0 * $1.1 }
            let ortho = zip(noise, cDonor).map { $0.0 - dot * $0.1 }
            let plus = zip(cDonor, ortho).map { $0 + $1 }
            let minus = zip(cDonor, ortho).map { $0 - $1 }
            let plusNorm = max(Float(1e-12), sqrt(plus.reduce(Float(0)) { $0 + $1 * $1 }))
            let minusNorm = max(Float(1e-12), sqrt(minus.reduce(Float(0)) { $0 + $1 * $1 }))
            for col in 0 ..< d {
                cHost[pair.dead * d + col] = plus[col] / plusNorm
                cHost[pair.donor * d + col] = minus[col] / minusNorm
            }
            let halfWeight = Float(0.5) * (wUpdated[pair.donor] + wUpdated[pair.dead])
            wUpdated[pair.dead] = halfWeight
            wUpdated[pair.donor] = halfWeight
        }
        let cArr = MLXArray(cHost).reshaped(config.clusters, d)
        let wArr = MLXArray(wUpdated).reshaped(config.clusters)
        weights = wArr
        sums = cArr * wArr.expandedDimensions(axis: -1)
        lastValidCentroids = cArr
    }

    private func reviveUniformFraction(dead: [Int], wHost: [Float], unit: MLXArray, validMask: MLXArray) {
        let maskHost = validMask.asArray(Bool.self)
        let validRows = maskHost.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
        guard !validRows.isEmpty else { return }
        let mPrime = min(dead.count, validRows.count)
        let sampled = Self.dedupedUnitPoints(unit[MLXArray(Array(validRows.prefix(mPrime)))], rng: &rng)
        let k = config.clusters
        let d = config.dimensions
        var cHost = centroids().asArray(Float.self)
        var wUpdated = wHost
        let revivedSet = Set(dead.prefix(mPrime))
        let unrevivedSum = dead.dropFirst(mPrime).reduce(Float(0)) { $0 + wHost[$1] }
        let alive = wHost.indices.filter { wHost[$0] >= config.deadWeightCutoff }
        let aliveSum = alive.reduce(Float(0)) { $0 + wHost[$1] }
        let targetAlive = Float(1.0) - Float(mPrime) / Float(k) - unrevivedSum
        guard aliveSum > 1e-12, targetAlive > 0 else { return }
        let gammaAlive = targetAlive / aliveSum
        for j in alive { wUpdated[j] *= gammaAlive }
        let sampledHost = sampled.asArray(Float.self)
        for (slot, deadIdx) in revivedSet.sorted().enumerated() {
            wUpdated[deadIdx] = Float(1.0) / Float(k)
            for col in 0 ..< d {
                cHost[deadIdx * d + col] = sampledHost[slot * d + col]
            }
        }
        let cArr = MLXArray(cHost).reshaped(k, d)
        let wArr = MLXArray(wUpdated).reshaped(k)
        weights = wArr
        sums = cArr * wArr.expandedDimensions(axis: -1)
        lastValidCentroids = cArr
    }
}
