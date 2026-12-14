import BasaltEnvs
import Foundation

public struct SolverExtendedMetrics: Sendable, Codable, Equatable {
    public var routeOptimalityRatio: Double?
    public var solutionsPerSecond: Double = 0
    public var verifierDistanceMAE: Double?
    public var verifierValueBrier: Double?
    public var searchPolicyGainKL: Double = 0
    public var latentTreeDriftRatio: Double = 0
    public var moeFamilySpecializationGap: Double = 0
    public var subgoalShiftRecoveryRate: Double?
    public var depthDifficultyCorrelation: Double?
    public var deadBranchPruneYield: Double = 0

    enum CodingKeys: String, CodingKey {
        case routeOptimalityRatio = "route_optimality_ratio"
        case solutionsPerSecond = "solutions_per_second"
        case verifierDistanceMAE = "verifier_distance_mae"
        case verifierValueBrier = "verifier_value_brier"
        case searchPolicyGainKL = "search_policy_gain_kl"
        case latentTreeDriftRatio = "latent_tree_drift_ratio"
        case moeFamilySpecializationGap = "moe_family_specialization_gap"
        case subgoalShiftRecoveryRate = "subgoal_shift_recovery_rate"
        case depthDifficultyCorrelation = "depth_difficulty_correlation"
        case deadBranchPruneYield = "dead_branch_prune_yield"
    }

    public init() {}

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(routeOptimalityRatio, forKey: .routeOptimalityRatio)
        try c.encode(solutionsPerSecond, forKey: .solutionsPerSecond)
        try c.encode(verifierDistanceMAE, forKey: .verifierDistanceMAE)
        try c.encode(verifierValueBrier, forKey: .verifierValueBrier)
        try c.encode(searchPolicyGainKL, forKey: .searchPolicyGainKL)
        try c.encode(latentTreeDriftRatio, forKey: .latentTreeDriftRatio)
        try c.encode(moeFamilySpecializationGap, forKey: .moeFamilySpecializationGap)
        try c.encode(subgoalShiftRecoveryRate, forKey: .subgoalShiftRecoveryRate)
        try c.encode(depthDifficultyCorrelation, forKey: .depthDifficultyCorrelation)
        try c.encode(deadBranchPruneYield, forKey: .deadBranchPruneYield)
    }
}

public struct StepSearchDiagnostics: Sendable, Equatable {
    public var priors: [Int: Float] = [:]
    public var visitCounts: [Int: Int] = [:]
    public var predictionError: Float = 0
    public var latentNorm: Float = 1
    public var tacticalExpertShare: Float?
    public var isTacticalState: Bool?

    public init(
        priors: [Int: Float] = [:],
        visitCounts: [Int: Int] = [:],
        predictionError: Float = 0,
        latentNorm: Float = 1,
        tacticalExpertShare: Float? = nil,
        isTacticalState: Bool? = nil
    ) {
        self.priors = priors
        self.visitCounts = visitCounts
        self.predictionError = predictionError
        self.latentNorm = latentNorm
        self.tacticalExpertShare = tacticalExpertShare
        self.isTacticalState = isTacticalState
    }
}

public struct StepRegulatorDiagnostics: Sendable, Equatable {
    public var subgoalShift: Float = 0
    public var depthChosen: Int = 1
    public var entropy: Float = 0
    public var prunedLeaves: Int = 0

    public init(
        subgoalShift: Float = 0,
        depthChosen: Int = 1,
        entropy: Float = 0,
        prunedLeaves: Int = 0
    ) {
        self.subgoalShift = subgoalShift
        self.depthChosen = depthChosen
        self.entropy = entropy
        self.prunedLeaves = prunedLeaves
    }
}

public struct SolverMetricStepSample: Sendable, Equatable {
    public var chosenAction: Int
    public var predictedDistance: Float
    public var predictedValue: Float
    public var oracleDistance: Int?
    public var oracleValue: Float?
    public var search: StepSearchDiagnostics
    public var regulator: StepRegulatorDiagnostics

    public init(
        chosenAction: Int,
        predictedDistance: Float,
        predictedValue: Float,
        oracleDistance: Int? = nil,
        oracleValue: Float? = nil,
        search: StepSearchDiagnostics = StepSearchDiagnostics()
    ) {
        self.chosenAction = chosenAction
        self.predictedDistance = predictedDistance
        self.predictedValue = predictedValue
        self.oracleDistance = oracleDistance
        self.oracleValue = oracleValue
        self.search = search
        self.regulator = StepRegulatorDiagnostics()
    }
}

public struct EpisodeMetricTrace: Sendable, Equatable {
    public private(set) var steps: [SolverMetricStepSample] = []
    public var solved: Bool = false
    public var oracleOptimalSteps: Int?
    public var elapsedSeconds: Double = 0

    public init(oracleOptimalSteps: Int? = nil) {
        self.oracleOptimalSteps = oracleOptimalSteps
    }

    public mutating func record<Environment: TaskEnvironment>(
        _ sample: SolverMetricStepSample,
        environment: Environment
    ) {
        var resolved = sample
        if resolved.search.isTacticalState == nil {
            resolved.search.isTacticalState = environment.isTactical(sample.chosenAction)
        }
        steps.append(resolved)
    }

    public mutating func finish(solved: Bool, elapsedSeconds: Double) {
        self.solved = solved
        self.elapsedSeconds = max(0, elapsedSeconds)
    }
}

public struct SolverMetricAccumulator: Sendable, Equatable {
    private var optimalityRatios: [Double] = []
    private var solvedCount = 0
    private var totalSeconds = 0.0
    private var distanceErrors: [Double] = []
    private var brierErrors: [Double] = []
    private var klGains: [Double] = []
    private var driftRatios: [Double] = []
    private var tacticalShares: [Double] = []
    private var nonTacticalShares: [Double] = []
    private var shiftEvents = 0
    private var shiftRecoveries = 0
    private var depthSamples: [Double] = []
    private var difficultySamples: [Double] = []
    private var totalPruned = 0
    private var totalSimulated = 0

    public init() {}

    public mutating func add(episode: EpisodeMetricTrace) {
        totalSeconds += episode.elapsedSeconds
        if episode.solved {
            solvedCount += 1
            if let opt = episode.oracleOptimalSteps, opt > 0 {
                optimalityRatios.append(Double(episode.steps.count) / Double(opt))
            }
        }
        accumulateSteps(episode.steps, episodeSolved: episode.solved)
    }

    public func finalize() -> SolverExtendedMetrics {
        var metrics = SolverExtendedMetrics()
        metrics.routeOptimalityRatio = optimalityRatios.isEmpty ? nil : mean(optimalityRatios)
        metrics.solutionsPerSecond = totalSeconds > 1e-9 ? Double(solvedCount) / totalSeconds : Double(solvedCount)
        metrics.verifierDistanceMAE = distanceErrors.isEmpty ? nil : mean(distanceErrors)
        metrics.verifierValueBrier = brierErrors.isEmpty ? nil : mean(brierErrors)
        metrics.searchPolicyGainKL = klGains.isEmpty ? 0.0 : mean(klGains)
        metrics.latentTreeDriftRatio = driftRatios.isEmpty ? 0.0 : mean(driftRatios)
        metrics.moeFamilySpecializationGap = (tacticalShares.isEmpty || nonTacticalShares.isEmpty)
            ? 0.0
            : (mean(tacticalShares) - mean(nonTacticalShares))
        metrics.subgoalShiftRecoveryRate = shiftEvents > 0 ? Double(shiftRecoveries) / Double(shiftEvents) : nil
        metrics.depthDifficultyCorrelation = pearsonCorrelation(depthSamples, difficultySamples)
        metrics.deadBranchPruneYield = totalSimulated > 0 ? Double(totalPruned) / Double(totalSimulated) : 0.0
        return metrics
    }

    private mutating func accumulateSteps(_ steps: [SolverMetricStepSample], episodeSolved: Bool) {
        for (idx, step) in steps.enumerated() {
            recordOracleErrors(step)
            recordSearchSignals(step)
            if step.regulator.subgoalShift > 0.5 {
                shiftEvents += 1
                if Self.didRecover(after: idx, in: steps, episodeSolved: episodeSolved) {
                    shiftRecoveries += 1
                }
            }
            depthSamples.append(Double(step.regulator.depthChosen))
            difficultySamples.append(step.oracleDistance.map(Double.init) ?? Double(step.regulator.entropy))
            totalPruned += max(0, step.regulator.prunedLeaves)
            totalSimulated += max(0, step.regulator.depthChosen > 1 ? step.regulator.depthChosen : 0)
        }
    }

    private mutating func recordOracleErrors(_ step: SolverMetricStepSample) {
        if let dOracle = step.oracleDistance {
            distanceErrors.append(abs(Double(step.predictedDistance) - Double(dOracle)))
        }
        if let vOracle = step.oracleValue {
            let pPred = min(1.0, max(0.0, (Double(step.predictedValue) + 1.0) * 0.5))
            let pTrue = min(1.0, max(0.0, (Double(vOracle) + 1.0) * 0.5))
            let diff = pPred - pTrue
            brierErrors.append(diff * diff)
        }
    }

    private mutating func recordSearchSignals(_ step: SolverMetricStepSample) {
        if let kl = Self.policyKL(visits: step.search.visitCounts, priors: step.search.priors) {
            klGains.append(kl)
        }
        if step.search.predictionError > 0 {
            driftRatios.append(Double(step.search.predictionError) / max(1e-6, Double(step.search.latentNorm)))
        }
        if let share = step.search.tacticalExpertShare {
            if step.search.isTacticalState == true { tacticalShares.append(Double(share)) }
            else { nonTacticalShares.append(Double(share)) }
        }
    }
}

extension SolverMetricAccumulator {
    private static func policyKL(visits: [Int: Int], priors: [Int: Float]) -> Double? {
        let totalVisits = visits.values.reduce(0, +)
        guard totalVisits > 0, !priors.isEmpty else { return nil }
        var kl = 0.0
        for (action, count) in visits where count > 0 {
            let pSearch = Double(count) / Double(totalVisits)
            let pPrior = max(1e-8, Double(priors[action] ?? 1e-8))
            kl += pSearch * log(pSearch / pPrior)
        }
        return max(0.0, kl)
    }

    private static func didRecover(after index: Int, in steps: [SolverMetricStepSample], episodeSolved: Bool) -> Bool {
        let base = steps[index]
        let upper = min(steps.count - 1, index + 6)
        if upper > index {
            for future in steps[(index + 1) ... upper] {
                if future.predictedDistance <= base.predictedDistance - 0.25 { return true }
                if future.predictedValue >= base.predictedValue + 0.02 { return true }
            }
        }
        return episodeSolved && (steps.count - 1 - index) <= 6
    }

    private func mean(_ values: [Double]) -> Double {
        values.reduce(0.0, +) / Double(max(1, values.count))
    }

    private func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double? {
        guard xs.count == ys.count, xs.count >= 2 else { return nil }
        let mx = mean(xs)
        let my = mean(ys)
        var num = 0.0
        var sx = 0.0
        var sy = 0.0
        for (x, y) in zip(xs, ys) {
            let dx = x - mx
            let dy = y - my
            num += dx * dy
            sx += dx * dx
            sy += dy * dy
        }
        let denom = sqrt(sx * sy)
        guard denom > 1e-12 else { return nil }
        return max(-1.0, min(1.0, num / denom))
    }
}
