import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public struct BankRubikPurityReport: Sendable {
    public let firstMovePurity: Float
    public let horizonPurity: Float
    public let facePairPurity: Float
    public let structuredMacroPurity: Float
}

extension SolverBankBenchmarks {
    public static func rubikPurity(
        model: SolverDualLatentModel,
        bankO: OnlineSphericalEMeansBank,
        batchSize: Int = 256
    ) -> BankRubikPurityReport {
        var rng = EnvRNG(seed: 314)
        let randomTrajs = (0 ..< 128).map { TrajectoryGenerator.cubeSolution(depth: 2 + ($0 % 5), using: &rng) }
        guard let pool = TrajectoryPool(randomTrajs),
              let batch = pool.sample(batchSize: batchSize, horizon: 8, terminalFraction: 0, using: &rng) else {
            return BankRubikPurityReport(firstMovePurity: 0, horizonPurity: 0, facePairPurity: 0, structuredMacroPurity: 0)
        }
        let randStats = measureBatchPurity(model: model, bankO: bankO, batch: batch)

        var macroTrajs: [Trajectory] = []
        let patterns: [[Int]] = (0 ..< 12).map { p in
            let a = (p * 3) % 18
            let b = ((p * 5 + 3) % 18)
            return [a, b, a]
        }
        for i in 0 ..< 128 {
            let pat = patterns[i % patterns.count]
            var cube = RubikCube()
            for m in RubikCube.solution(ofScramble: pat) { _ = try? cube.step(m) }
            if let traj = try? TrajectoryGenerator.replay(from: cube, actions: pat) {
                macroTrajs.append(traj)
            }
        }
        guard let mPool = TrajectoryPool(macroTrajs),
              let mBatch = mPool.sample(batchSize: batchSize, horizon: 4, terminalFraction: 0, using: &rng) else {
            return BankRubikPurityReport(
                firstMovePurity: randStats.first, horizonPurity: randStats.horizon,
                facePairPurity: randStats.facePair, structuredMacroPurity: 0)
        }
        let mStats = measureBatchPurity(model: model, bankO: bankO, batch: mBatch, exactHorizon: 3)
        return BankRubikPurityReport(
            firstMovePurity: randStats.first, horizonPurity: randStats.horizon,
            facePairPurity: randStats.facePair, structuredMacroPurity: mStats.exactSeq)
    }

    private static func measureBatchPurity(
        model: SolverDualLatentModel,
        bankO: OnlineSphericalEMeansBank,
        batch: PhaseOneBatch,
        exactHorizon: Int? = nil
    ) -> (first: Float, horizon: Float, facePair: Float, exactSeq: Float) {
        let t = DualLatentBatchTensors(batch)
        let b = batch.batchSize
        let z0 = stopGradient(model.emaCondEncoder(t.tokens[0..., 0, 0...]))
        var ops: [MLXArray] = []
        var labels: [(cluster: Int, first: Int, m: Int, facePair: Int, seqKey: Int)] = []
        var actsBySlot: [(Int, Int32)] = []
        let acts = batch.actions
        let validM = batch.validMacro
        for (slot, m) in PhaseOneBatch.macroHorizons.enumerated() where m < t.tokens.dim(1) {
            if let exact = exactHorizon, m != exact { continue }
            let zm = stopGradient(model.emaCondEncoder(t.tokens[0..., m, 0...]))
            let u = stopGradient(model.inverseModel(zStart: z0, zEnd: zm, horizon: m))
            let assign = bankO.assign(u, validMask: t.validMacro[0..., slot] .> MLXArray(Float(0))).hard.asArray(Int32.self)
            for row in 0 ..< b where validM[row * PhaseOneBatch.macroHorizons.count + slot] > 0 {
                let a0 = Int(acts[row * batch.horizon])
                let a1 = Int(acts[row * batch.horizon + 1])
                let fp = (a0 / 3) * 6 + (a1 / 3)
                var sk = 0
                for j in 0 ..< m { sk = sk * 19 + Int(acts[row * batch.horizon + j]) + 1 }
                labels.append((Int(assign[row]), a0, m, fp, sk))
                actsBySlot.append((slot, assign[row]))
            }
            ops.append(u)
        }
        guard !labels.isEmpty else { return (0, 0, 0, 0) }
        return (
            clusterPurity(labels.map { ($0.cluster, $0.first) }),
            clusterPurity(labels.map { ($0.cluster, $0.m) }),
            clusterPurity(labels.map { ($0.cluster, $0.facePair) }),
            clusterPurity(labels.map { ($0.cluster, $0.seqKey) })
        )
    }

    private static func clusterPurity(_ pairs: [(Int, Int)]) -> Float {
        var byCluster: [Int: [Int: Int]] = [:]
        for (c, y) in pairs { byCluster[c, default: [:]][y, default: 0] += 1 }
        let hits = byCluster.values.reduce(0) { $0 + ($1.values.max() ?? 0) }
        return Float(hits) / Float(max(1, pairs.count))
    }
}
