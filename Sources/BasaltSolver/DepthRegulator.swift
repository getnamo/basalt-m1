import BasaltEnvs
import Foundation

public struct SolverResourceBudget: Sendable, Equatable {
    public var ledger: ResourceBudget
    public let flopsBase: Int
    public let flopsPerSim: Int
    public var maxFlopsPerMove: Int?
    public var maxDepthBin: Int

    public var remainingFlops: Int { ledger.maxFlops - ledger.flops }
    public var canRunRoot: Bool {
        ledger.steps < ledger.maxSteps
            && remainingFlops >= flopsBase
            && (maxFlopsPerMove.map { $0 >= flopsBase } ?? true)
    }

    public var activeStepMaxDepthBin: Int {
        let clamped = max(0, min(5, maxDepthBin))
        for k in stride(from: clamped, through: 0, by: -1) where isBinAllowed(k) {
            return k
        }
        return 0
    }

    public init(
        maxSteps: Int = 1000,
        totalFlops: Int,
        flopsBase: Int,
        flopsPerSim: Int,
        maxFlopsPerMove: Int? = nil,
        maxDepthBin: Int = 5
    ) {
        self.ledger = ResourceBudget(maxSteps: maxSteps, maxFlops: max(0, totalFlops))
        self.flopsBase = max(1, flopsBase)
        self.flopsPerSim = max(0, flopsPerSim)
        self.maxFlopsPerMove = maxFlopsPerMove.map { max(0, $0) }
        self.maxDepthBin = max(0, min(5, maxDepthBin))
    }

    public func additionalCost(forDepthIndex k: Int) -> Int {
        k <= 0 ? 0 : (1 << k) * flopsPerSim
    }

    public func stepCost(forDepthIndex k: Int) -> Int {
        flopsBase + additionalCost(forDepthIndex: k)
    }

    public func isBinAllowed(_ k: Int) -> Bool {
        guard k >= 0, k <= min(5, maxDepthBin) else { return false }
        let cost = stepCost(forDepthIndex: k)
        if let cap = maxFlopsPerMove, cost > cap { return false }
        return cost <= remainingFlops
    }

    public mutating func consume(depthIndex k: Int) -> Bool {
        guard k >= 0, k <= min(5, maxDepthBin) else { return false }
        let cost = stepCost(forDepthIndex: k)
        if let cap = maxFlopsPerMove, cost > cap { return false }
        return ledger.charge(steps: 1, flops: cost)
    }
}

public struct DepthRegulatorWeights: Sendable, Equatable {
    public var distance: Float
    public var focus: Float
    public var curiosity: Float
    public var entropy: Float

    public init(distance: Float = 1.2, focus: Float = 0.8, curiosity: Float = 0.6, entropy: Float = 0.5) {
        self.distance = distance
        self.focus = focus
        self.curiosity = curiosity
        self.entropy = entropy
    }
}

public struct DepthRegulatorConfig: Sendable, Equatable {
    public var weights: DepthRegulatorWeights
    public var bias: Float
    public var sigmaD: Float
    public var dCap: Float

    public init(
        weights: DepthRegulatorWeights = DepthRegulatorWeights(),
        bias: Float = -0.7,
        sigmaD: Float = 0.68,
        dCap: Float = 32.0
    ) {
        self.weights = weights
        self.bias = bias
        self.sigmaD = max(0.6, min(0.75, sigmaD))
        self.dCap = dCap
    }
}

public struct DepthDistances: Sendable, Equatable {
    public var win: Float
    public var loss: Float
    public var isTwoPlayer: Bool

    public init(win: Float, loss: Float = 0, isTwoPlayer: Bool = false) {
        self.win = win
        self.loss = loss
        self.isTwoPlayer = isTwoPlayer
    }
}

public struct DepthSignals: Sendable, Equatable {
    public var focus: Float
    public var curiosity: Float
    public var normalizedEntropy: Float

    public init(focus: Float, curiosity: Float, normalizedEntropy: Float) {
        self.focus = focus
        self.curiosity = curiosity
        self.normalizedEntropy = normalizedEntropy
    }
}

public struct DepthQuery: Sendable, Equatable {
    public let dWin: Float
    public let dLoss: Float
    public let isTwoPlayer: Bool
    public let focus: Float
    public let curiosity: Float
    public let normalizedEntropy: Float
    public let budget: SolverResourceBudget

    public init(distances: DepthDistances, signals: DepthSignals, budget: SolverResourceBudget) {
        self.dWin = distances.win
        self.dLoss = distances.loss
        self.isTwoPlayer = distances.isTwoPlayer
        self.focus = signals.focus
        self.curiosity = signals.curiosity
        self.normalizedEntropy = signals.normalizedEntropy
        self.budget = budget
    }
}

public struct DepthDistribution: Sendable, Equatable {
    public let psi: Float
    public let probabilities: [Float]
    public let logProbabilities: [Float]
    public let selectedBin: Int
    public let selectedDepth: Int

    public var selectedLogProb: Float { logProbabilities[selectedBin] }
    public var expectedCostRatio: Float {
        (0 ..< probabilities.count).reduce(Float(0)) { acc, k in
            acc + probabilities[k] * Float(k == 0 ? 1 : (1 << k))
        }
    }
}

public enum DepthRegulator {
    public static let depthValues = [1, 2, 4, 8, 16, 32]

    public static func evaluate(
        config: DepthRegulatorConfig,
        query: DepthQuery,
        sample: Bool,
        rng: inout some RandomNumberGenerator
    ) -> DepthDistribution {
        let dEff = query.isTwoPlayer ? min(query.dWin, query.dLoss) : query.dWin
        let normDist = min(1.0, max(0.0, dEff / max(1.0, config.dCap)))
        let z = config.weights.distance * normDist
            + config.weights.focus * (1.0 - query.focus)
            + config.weights.curiosity * query.curiosity
            + config.weights.entropy * query.normalizedEntropy
            + config.bias
        let psi = 1.0 / (1.0 + exp(-max(-30, min(30, z))))
        var logits = [Float](repeating: -.infinity, count: 6)
        var maxLogit: Float = -.infinity
        let denom = 2.0 * config.sigmaD * config.sigmaD
        for k in 0 ..< 6 where query.budget.isBinAllowed(k) {
            let diff = Float(k) - 5.0 * psi
            logits[k] = -(diff * diff) / denom
            if logits[k] > maxLogit { maxLogit = logits[k] }
        }
        if maxLogit == -.infinity { logits[0] = 0; maxLogit = 0 }
        var probs = [Float](repeating: 0, count: 6)
        var sumExp: Float = 0
        for k in 0 ..< 6 where logits[k].isFinite {
            probs[k] = exp(logits[k] - maxLogit)
            sumExp += probs[k]
        }
        let safeSum = max(Float(1e-12), sumExp)
        var logProbs = [Float](repeating: -.infinity, count: 6)
        for k in 0 ..< 6 where probs[k] > 0 {
            probs[k] /= safeSum
            logProbs[k] = logits[k] - maxLogit - log(safeSum)
        }
        let chosen: Int
        if sample {
            var u = Float.random(in: 0 ..< 1, using: &rng)
            var idx = 0
            for k in 0 ..< 6 where probs[k] > 0 {
                u -= probs[k]
                idx = k
                if u <= 0 { break }
            }
            chosen = idx
        } else {
            chosen = probs.indices.max { probs[$0] < probs[$1] } ?? 0
        }
        return DepthDistribution(psi: psi, probabilities: probs, logProbabilities: logProbs, selectedBin: chosen, selectedDepth: depthValues[chosen])
    }
}

public struct SolverFLOPsCosts: Sendable, Equatable {
    public var encoder: Double = 10
    public var actionEncoder: Double = 2
    public var predictor: Double = 2
    public var crossSynth: Double = 4
    public var expert: Double = 4
    public var verifier: Double = 2
    public var decoder: Double = 1

    public init() {}

    public var baseCost: Double { encoder + crossSynth + expert + verifier + decoder + actionEncoder + predictor }
    public var simCost: Double { actionEncoder + predictor + crossSynth + expert + verifier }
}

public struct SolverFLOPsCounter: Sendable, Equatable {
    public var encoderCalls: Int = 0
    public var actionEncoderCalls: Int = 0
    public var predictorCalls: Int = 0
    public var crossSynthCalls: Int = 0
    public var expertCalls: Int = 0
    public var verifierCalls: Int = 0
    public var decoderCalls: Int = 0
    public var envStepCalls: Int = 0
    public var envCopyCount: Int = 0

    public init() {}

    public func totalFLOPs(costs: SolverFLOPsCosts) -> Double {
        Double(encoderCalls) * costs.encoder
            + Double(actionEncoderCalls) * costs.actionEncoder
            + Double(predictorCalls) * costs.predictor
            + Double(crossSynthCalls) * costs.crossSynth
            + Double(expertCalls) * costs.expert
            + Double(verifierCalls) * costs.verifier
            + Double(decoderCalls) * costs.decoder
    }
}

public enum SolverEpisodeReward {
    public static func compute(
        externalReturn: Float,
        stepFlops: [Double],
        flopsBase: Double,
        stepCount: Int,
        lambdaComp: Float = 0.01,
        lambdaStep: Float = 0.005
    ) -> Float {
        let normCompute = stepFlops.reduce(0.0) { $0 + $1 / max(1.0, flopsBase) }
        let lenPenalty = externalReturn > 0 ? lambdaStep * Float(stepCount) : 0
        return externalReturn - lambdaComp * Float(normCompute) - lenPenalty
    }
}
