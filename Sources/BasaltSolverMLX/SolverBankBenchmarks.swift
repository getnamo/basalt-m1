import BasaltCore
import BasaltEnvs
import Foundation
import MLX

public struct BankBenchmarkSummary: Sendable {
    public let coneSurvivalFPS: Float
    public let coneSurvivalRandom: Float
    public let driftErrorPre: Float
    public let driftErrorImmediate: Float
    public let driftErrorRecovered: Float
    public let emFinalDistortion: Float
    public let kmeansFinalDistortion: Float
    public let emStepsToMatchKMeans: Int
    public let kmeansSteps: Int
    public let speedupRatio: Float
    public let overheadFraction: Float
}

public enum SolverBankBenchmarks {
    public static func runSuite(dimensions: Int = 256, clusters: Int = 64, steps: Int = 1000) -> BankBenchmarkSummary {
        let cone = coneSurvival(dimensions: dimensions, clusters: min(32, clusters))
        let drift = driftTest(dimensions: dimensions, clusters: min(32, clusters))
        let conv = convergenceBenchmark(dimensions: dimensions, clusters: clusters, steps: steps)
        return BankBenchmarkSummary(
            coneSurvivalFPS: cone.fps, coneSurvivalRandom: cone.random,
            driftErrorPre: drift.pre, driftErrorImmediate: drift.imm, driftErrorRecovered: drift.rec,
            emFinalDistortion: conv.emDist, kmeansFinalDistortion: conv.kmDist,
            emStepsToMatchKMeans: conv.matchStep, kmeansSteps: steps,
            speedupRatio: Float(steps) / Float(max(1, conv.matchStep)),
            overheadFraction: conv.secPerStep
        )
    }

    private static func coneSurvival(dimensions: Int, clusters: Int) -> (fps: Float, random: Float) {
        var axis = [Float](repeating: 0, count: dimensions)
        axis[0] = 1.0
        let axisArr = MLXArray(axis).reshaped(1, dimensions)
        let conePts = SolverMath.l2Normalize(axisArr + MLXRandom.normal([512, dimensions], dtype: .float32, key: MLXRandom.key(1)) * MLXArray(Float(0.05)))
        var cfg = SphericalEMeansConfig(clusters: clusters, dimensions: dimensions, totalSteps: 20)
        cfg.revivalCheckInterval = 100
        let fpsBank = OnlineSphericalEMeansBank(config: cfg)
        fpsBank.update(conePts)
        let fpsAlive = Float(fpsBank.weights.asArray(Float.self).count { $0 >= cfg.deadWeightCutoff }) / Float(clusters)

        let randBank = OnlineSphericalEMeansBank(config: cfg)
        let randInit = SolverMath.l2Normalize(MLXRandom.normal([clusters, dimensions], dtype: .float32, key: MLXRandom.key(2)))
        randBank.weights = MLXArray.full([clusters], values: MLXArray(1.0 / Float(clusters)), dtype: .float32)
        randBank.sums = randInit * randBank.weights.expandedDimensions(axis: -1)
        randBank.isInitialized = true
        randBank.lastValidCentroids = randInit
        randBank.update(conePts)
        let randAlive = Float(randBank.weights.asArray(Float.self).count { $0 >= cfg.deadWeightCutoff }) / Float(clusters)
        return (fpsAlive, randAlive)
    }

    private static func driftTest(dimensions: Int, clusters: Int) -> (pre: Float, imm: Float, rec: Float) {
        var cfg = SphericalEMeansConfig(clusters: clusters, dimensions: dimensions, totalSteps: 200)
        cfg.revivalCheckInterval = 10
        let bank = OnlineSphericalEMeansBank(config: cfg)
        let dataA = SolverMath.l2Normalize(MLXRandom.normal([1024, dimensions], dtype: .float32, key: MLXRandom.key(5)))
        let half = dimensions / 2
        let perm = MLXArray((half ..< dimensions).map(Int32.init) + (0 ..< half).map(Int32.init))
        let dataB = dataA[0..., perm]
        for s in 0 ..< 80 {
            let idx = MLXArray((0 ..< 128).map { Int32((s * 128 + $0) % 1024) })
            bank.update(dataA[idx])
        }
        let pre = cosineDistortion(bank.centroids(), points: dataA)
        let imm = cosineDistortion(bank.centroids(), points: dataB)
        for s in 0 ..< 80 {
            let idx = MLXArray((0 ..< 128).map { Int32((s * 128 + $0) % 1024) })
            bank.update(dataB[idx])
        }
        let rec = cosineDistortion(bank.centroids(), points: dataB)
        return (pre, imm, rec)
    }

    private static func convergenceBenchmark(dimensions: Int, clusters: Int, steps: Int) -> (emDist: Float, kmDist: Float, matchStep: Int, secPerStep: Float) {
        let count = 100_000
        let batch = 1024
        let data = SolverMath.l2Normalize(MLXRandom.normal([count, dimensions], dtype: .float32, key: MLXRandom.key(8)) * MLXArray(Float(0.25)) + MLXArray.ones([count, dimensions], dtype: .float32))
        eval(data)
        let cfg = SphericalEMeansConfig(clusters: clusters, dimensions: dimensions, totalSteps: Int64(steps))
        let emBank = OnlineSphericalEMeansBank(config: cfg)
        let initSlice = data[0 ..< batch]
        emBank.update(initSlice)
        let startCentroids = emBank.centroids()
        eval(startCentroids)

        var kmCentroids = startCentroids
        var kmCounts = MLXArray.zeros([clusters], dtype: .float32)
        var rng = SplitMix64(seed: 17)
        for _ in 0 ..< steps {
            let idx = MLXArray((0 ..< batch).map { _ in Int32(rng.next() % UInt64(count)) })
            let pts = data[idx]
            let sims = matmul(pts, kmCentroids.swappedAxes(-1, -2))
            let hard = argMax(sims, axis: -1)
            let oneHot = (hard.expandedDimensions(axis: -1) .== MLXArray((0 ..< clusters).map(Int32.init))).asType(.float32)
            let batchCounts = MLX.sum(oneHot, axis: 0)
            kmCounts = kmCounts + batchCounts
            let lr = batchCounts / MLX.maximum(kmCounts, MLXArray(Float(1)))
            let meanNew = matmul(oneHot.swappedAxes(-1, -2), pts) / MLX.maximum(batchCounts.expandedDimensions(axis: -1), MLXArray(Float(1)))
            let active = (batchCounts .> MLXArray(Float(0))).expandedDimensions(axis: -1)
            let blended = kmCentroids * (MLXArray(Float(1)) - lr.expandedDimensions(axis: -1)) + meanNew * lr.expandedDimensions(axis: -1)
            kmCentroids = SolverMath.l2Normalize(MLX.where(active, blended, kmCentroids))
        }
        eval(kmCentroids)
        let kmDist = cosineDistortion(kmCentroids, points: data)

        var rngEM = SplitMix64(seed: 17)
        var matchStep = steps
        let t0 = CFAbsoluteTimeGetCurrent()
        for s in 1 ... steps {
            let idx = MLXArray((0 ..< batch).map { _ in Int32(rngEM.next() % UInt64(count)) })
            emBank.update(data[idx])
            if s % 50 == 0 || s == steps {
                eval(emBank.sums, emBank.weights)
                if matchStep == steps, cosineDistortion(emBank.centroids(), points: data) <= kmDist * 1.005 {
                    matchStep = s
                }
            }
        }
        eval(emBank.sums, emBank.weights)
        let emSecs = CFAbsoluteTimeGetCurrent() - t0
        let emDist = cosineDistortion(emBank.centroids(), points: data)
        return (emDist, kmDist, matchStep, Float(emSecs / Double(max(1, steps))))
    }

    private static func cosineDistortion(_ centroids: MLXArray, points: MLXArray) -> Float {
        let sims = matmul(points, centroids.swappedAxes(-1, -2))
        return MLX.mean(MLXArray(Float(1)) - MLX.max(sims, axis: -1)).item(Float.self)
    }
}
