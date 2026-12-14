import Foundation

public struct AdaLoRAScheduleState: Sendable, Codable, Equatable {
    public var config: AdaLoRARankScheduleConfig
    public var totalSteps: Int
    public var budgets: [AdaLoRAMatrixBudget]
    public var activeMasks: [String: [Int]]

    public init(
        modulePaths: [String],
        config: AdaLoRARankScheduleConfig,
        totalSteps: Int
    ) throws(BasaltError) {
        try config.validate()
        guard totalSteps >= 1 else {
            throw .invalidRequestStructure(details: "AdaLoRA: totalSteps must be >= 1")
        }
        self.config = config
        self.totalSteps = totalSteps
        let sortedPaths = modulePaths.sorted()
        let ones = Array(repeating: 1, count: config.initRank)
        let zeroScores = Array(repeating: Float(0), count: config.initRank)
        self.budgets = sortedPaths.map { path in
            var budget = AdaLoRAMatrixBudget(
                modulePath: path,
                currentRank: config.initRank,
                minRank: 1,
                maxRank: config.initRank,
                singularImportances: zeroScores
            )
            budget.singularMeans = zeroScores
            budget.singularUncertainties = zeroScores
            return budget
        }
        self.activeMasks = Dictionary(uniqueKeysWithValues: sortedPaths.map { ($0, ones) })
    }

    public var allocatedRanks: [String: Int] {
        Dictionary(uniqueKeysWithValues: budgets.map { ($0.modulePath, $0.currentRank) })
    }

    public var totalCurrentRank: Int {
        budgets.reduce(0) { $0 + $1.currentRank }
    }

    public var targetTotalRank: Int {
        budgets.count * config.targetAverageRank
    }

    public mutating func step(
        completedStep: Int,
        sensitivities: [String: [Float]]
    ) throws(BasaltError) -> Bool {
        guard !budgets.isEmpty else { return false }
        updateMatrixImportances(sensitivities)
        return try pruneIfDue(completedStep: completedStep)
    }

    public mutating func stepWithAggregatedScores(
        completedStep: Int,
        scores: [String: [Float]]
    ) throws(BasaltError) -> Bool {
        guard !budgets.isEmpty else { return false }
        applyPrecomputedScores(scores)
        return try pruneIfDue(completedStep: completedStep)
    }

    private mutating func pruneIfDue(completedStep: Int) throws(BasaltError) -> Bool {
        guard shouldPrune(completedStep: completedStep) else { return false }
        let targetBudget = AdaLoRARankScheduler.scheduledTotalBudget(
            step: completedStep,
            totalSteps: totalSteps,
            matrixCount: budgets.count,
            config: config
        )
        let boundedBudget = max(targetTotalRank, min(totalCurrentRank, targetBudget))
        guard boundedBudget < totalCurrentRank else { return false }
        let pruned = try AdaLoRARankScheduler.pruneToBudget(matrices: budgets, totalRankBudget: boundedBudget)
        return applyPrunedBudgets(pruned)
    }

    private mutating func updateMatrixImportances(_ sensitivities: [String: [Float]]) {
        for index in budgets.indices {
            let path = budgets[index].modulePath
            guard let rawSens = sensitivities[path] else { continue }
            let mask = activeMasks[path] ?? Array(repeating: 1, count: config.initRank)
            let maskedSens = rawSens.enumerated().map { slot, value in
                slot < mask.count && mask[slot] == 1 ? value : 0.0
            }
            var updated = AdaLoRARankScheduler.updateImportanceWithUncertainty(
                previousMean: budgets[index].singularMeans,
                previousUncertainty: budgets[index].singularUncertainties,
                sensitivity: maskedSens,
                beta1: config.importanceBeta,
                beta2: config.uncertaintyBeta
            )
            for slot in updated.score.indices where slot < mask.count && mask[slot] == 0 {
                updated.mean[slot] = 0.0
                updated.uncertainty[slot] = 0.0
                updated.score[slot] = 0.0
            }
            budgets[index].singularMeans = updated.mean
            budgets[index].singularUncertainties = updated.uncertainty
            budgets[index].singularImportances = updated.score
        }
    }

    private mutating func applyPrecomputedScores(_ scores: [String: [Float]]) {
        for index in budgets.indices {
            let path = budgets[index].modulePath
            guard let raw = scores[path] else { continue }
            let mask = activeMasks[path] ?? Array(repeating: 1, count: config.initRank)
            budgets[index].singularImportances = raw.enumerated().map { slot, value in
                slot < mask.count && mask[slot] == 1 && value.isFinite ? max(0.0, value) : 0.0
            }
        }
    }

    private func shouldPrune(completedStep: Int) -> Bool {
        guard totalCurrentRank > targetTotalRank else { return false }
        guard completedStep > config.warmupSteps else { return false }
        let finalStep = AdaLoRARankScheduler.finalPruneStep(totalSteps: totalSteps, config: config)
        if completedStep >= finalStep { return true }
        return (completedStep - config.warmupSteps) % config.pruneInterval == 0
    }

    private mutating func applyPrunedBudgets(_ pruned: [AdaLoRAMatrixBudget]) -> Bool {
        var changed = false
        for index in pruned.indices {
            let path = budgets[index].modulePath
            let nextRank = pruned[index].currentRank
            let previousMask = activeMasks[path] ?? Array(repeating: 1, count: config.initRank)
            let nextMask = AdaLoRARankScheduler.selectActiveMask(
                previousMask: previousMask,
                importances: budgets[index].singularImportances,
                targetRank: nextRank
            )
            if nextMask != previousMask || budgets[index].currentRank != nextRank {
                changed = true
            }
            activeMasks[path] = nextMask
            budgets[index].currentRank = nextRank
            budgets[index].maxRank = nextRank
            for slot in budgets[index].singularImportances.indices where slot < nextMask.count && nextMask[slot] == 0 {
                budgets[index].singularImportances[slot] = 0.0
                if slot < budgets[index].singularMeans.count {
                    budgets[index].singularMeans[slot] = 0.0
                }
                if slot < budgets[index].singularUncertainties.count {
                    budgets[index].singularUncertainties[slot] = 0.0
                }
            }
        }
        return changed
    }
}

extension AdaLoRARankScheduler {
    public static func defaultConfig(
        initRank: Int,
        targetAverageRank: Int,
        totalSteps: Int,
        uncertaintyBeta: Float = 0.85,
        finalPruneFraction: Float = 0.8,
        orthRegWeight: Float = 0.05
    ) -> AdaLoRARankScheduleConfig {
        let steps = max(1, totalSteps)
        let warmup: Int
        let interval: Int
        if steps >= 40 {
            warmup = min(10, steps / 4)
            interval = 10
        } else {
            warmup = steps / 4
            interval = max(1, (steps - warmup) / 3)
        }
        var cfg = AdaLoRARankScheduleConfig(
            initRank: initRank,
            targetAverageRank: targetAverageRank,
            warmupSteps: warmup,
            pruneInterval: interval,
            importanceBeta: 0.85
        )
        cfg.uncertaintyBeta = uncertaintyBeta
        cfg.finalPruneFraction = finalPruneFraction
        cfg.orthRegWeight = orthRegWeight
        return cfg
    }

    public static func finalPruneStep(
        totalSteps: Int,
        config: AdaLoRARankScheduleConfig
    ) -> Int {
        let steps = max(1, totalSteps)
        let fraction = config.finalPruneFraction.isFinite ? min(1.0, max(0.01, config.finalPruneFraction)) : 0.8
        let targetEnd = max(config.warmupSteps + 1, Int((Double(steps) * Double(fraction)).rounded(.down)))
        return min(steps, targetEnd)
    }

    public static func scheduledTotalBudget(
        step: Int,
        totalSteps: Int,
        matrixCount: Int,
        config: AdaLoRARankScheduleConfig
    ) -> Int {
        guard matrixCount > 0 else { return 0 }
        let initialBudget = matrixCount * config.initRank
        let targetBudget = matrixCount * config.targetAverageRank
        guard step > config.warmupSteps else { return initialBudget }
        let finalStep = finalPruneStep(totalSteps: totalSteps, config: config)
        guard step < finalStep else { return targetBudget }
        let span = max(1, finalStep - config.warmupSteps)
        let progress = Double(step - config.warmupSteps) / Double(span)
        let ratio = Foundation.pow(max(0.0, 1.0 - progress), 3.0)
        let interpolated = Double(targetBudget) + Double(initialBudget - targetBudget) * ratio
        return max(targetBudget, min(initialBudget, Int(interpolated.rounded())))
    }

    public static func selectActiveMask(
        previousMask: [Int],
        importances: [Float],
        targetRank: Int
    ) -> [Int] {
        let activeSlots = previousMask.indices.filter { previousMask[$0] == 1 }
        let keepCount = max(0, min(targetRank, activeSlots.count))
        let ranked = activeSlots.sorted { lhs, rhs in
            let lScore = lhs < importances.count && importances[lhs].isFinite ? max(0.0, importances[lhs]) : 0.0
            let rScore = rhs < importances.count && importances[rhs].isFinite ? max(0.0, importances[rhs]) : 0.0
            return lScore == rScore ? lhs < rhs : lScore > rScore
        }
        let kept = Set(ranked.prefix(keepCount))
        return previousMask.indices.map { kept.contains($0) ? 1 : 0 }
    }
}
