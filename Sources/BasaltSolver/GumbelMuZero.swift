import Foundation

public struct GumbelMuZeroConfig: Sendable, Equatable, Codable {
    public var maxConsideredActions: Int
    public var numSimulations: Int
    public var cVisit: Float
    public var cScale: Float
    public var gumbelScale: Float
    public var maxValue: Float
    public var minValue: Float

    public init(
        maxConsideredActions: Int = 16, numSimulations: Int = 16, cVisit: Float = 50.0,
        cScale: Float = 1.0, gumbelScale: Float = 1.0, valueBounds: ClosedRange<Float> = -1.0 ... 1.0
    ) {
        self.maxConsideredActions = maxConsideredActions
        self.numSimulations = numSimulations
        self.cVisit = cVisit
        self.cScale = cScale
        self.gumbelScale = gumbelScale
        self.minValue = valueBounds.lowerBound
        self.maxValue = valueBounds.upperBound
    }
}

public struct GumbelActionStats: Sendable, Equatable {
    public let action: Int
    public let logit: Float
    public let prior: Float
    public let gumbel: Float
    public var visits: Int
    public var qValue: Float

    public init(action: Int, logit: Float, prior: Float, gumbel: Float, visits: Int = 0, qValue: Float = 0) {
        self.action = action
        self.logit = logit
        self.prior = prior
        self.gumbel = gumbel
        self.visits = visits
        self.qValue = qValue
    }
}

public struct GumbelSearchResult: Sendable, Equatable {
    public let selectedAction: Int
    public let improvedPolicy: [Int: Float]
    public let completedQ: [Int: Float]
    public let visits: [Int: Int]
    public let rootValue: Float
    public let phasesExecuted: Int

    public init(
        selectedAction: Int, improvedPolicy: [Int: Float], completedQ: [Int: Float],
        visits: [Int: Int], rootValue: Float, phasesExecuted: Int
    ) {
        self.selectedAction = selectedAction
        self.improvedPolicy = improvedPolicy
        self.completedQ = completedQ
        self.visits = visits
        self.rootValue = rootValue
        self.phasesExecuted = phasesExecuted
    }
}

public enum GumbelMuZero {
    public static func sampleGumbel(using rng: inout some RandomNumberGenerator) -> Float {
        let u = min(1.0 - 1e-7, max(1e-7, Double.random(in: 0.0 ..< 1.0, using: &rng)))
        return Float(-log(-log(u)))
    }

    public static func normalizedQ(_ q: Float, minQ: Float, maxQ: Float) -> Float {
        if maxQ > minQ + 1e-6 {
            return min(1.0, max(0.0, (q - minQ) / (maxQ - minQ)))
        }
        return min(1.0, max(0.0, 0.5 * (q + 1.0)))
    }

    public static func sigma(_ normalizedQ: Float, maxVisit: Int, config: GumbelMuZeroConfig) -> Float {
        (config.cVisit + Float(maxVisit)) * config.cScale * normalizedQ
    }

    public static func mixedValue(rootValue: Float, stats: [GumbelActionStats]) -> Float {
        var sumN: Float = 0
        var sumVisitedPi: Float = 0
        var sumVisitedPiQ: Float = 0
        for entry in stats where entry.visits > 0 {
            let pi = max(Float(0), entry.prior)
            sumN += Float(entry.visits)
            sumVisitedPi += pi
            sumVisitedPiQ += pi * entry.qValue
        }
        guard sumN > 0, sumVisitedPi > 1e-12 else { return rootValue }
        return (rootValue + (sumN / sumVisitedPi) * sumVisitedPiQ) / (1.0 + sumN)
    }

    public static func completedQValues(rootValue: Float, stats: [GumbelActionStats]) -> [Int: Float] {
        guard !stats.isEmpty else { return [:] }
        let vMix = mixedValue(rootValue: rootValue, stats: stats)
        var raw: [Int: Float] = [:]
        raw.reserveCapacity(stats.count)
        var minQ = vMix
        var maxQ = vMix
        for entry in stats {
            let q = entry.visits > 0 ? entry.qValue : vMix
            raw[entry.action] = q
            if q < minQ { minQ = q }
            if q > maxQ { maxQ = q }
        }
        var result: [Int: Float] = [:]
        result.reserveCapacity(stats.count)
        for entry in stats {
            result[entry.action] = normalizedQ(raw[entry.action] ?? vMix, minQ: minQ, maxQ: maxQ)
        }
        return result
    }

    static func softmax(_ items: [(action: Int, score: Float)]) -> [Int: Float] {
        guard !items.isEmpty else { return [:] }
        let maxScore = items.map { Double($0.score) }.max() ?? 0
        var sumExp = 0.0
        let weights = items.map { item -> (action: Int, weight: Double) in
            let w = exp(Double(item.score) - maxScore)
            sumExp += w
            return (item.action, w)
        }
        let valid = sumExp > 0 && sumExp.isFinite
        let denom = valid ? sumExp : Double(items.count)
        var probs: [Int: Float] = [:]
        probs.reserveCapacity(items.count)
        for item in weights { probs[item.action] = Float(valid ? item.weight / denom : 1.0 / denom) }
        return probs
    }

    public static func improvedPolicy(rootValue: Float, stats: [GumbelActionStats], config: GumbelMuZeroConfig) -> [Int: Float] {
        guard !stats.isEmpty else { return [:] }
        let completed = completedQValues(rootValue: rootValue, stats: stats)
        let maxVisits = stats.map(\.visits).max() ?? 0
        let scores = stats.map { entry in
            (entry.action, entry.logit + sigma(completed[entry.action] ?? 0, maxVisit: maxVisits, config: config))
        }
        return softmax(scores)
    }

    public static func sequentialHalvingPhases(considered: Int, simulations: Int) -> [(survivors: Int, visitsPerAction: Int)] {
        guard considered > 0, simulations > 0 else { return [] }
        let k = max(1, considered)
        let numPhases = k > 1 ? max(1, Int(ceil(log2(Double(k))))) : 1
        var remainingSims = simulations
        var m = k
        var phases: [(survivors: Int, visitsPerAction: Int)] = []
        for _ in 0 ..< numPhases {
            guard remainingSims > 0 else { break }
            let survivors = min(m, remainingSims)
            let proposed = max(1, remainingSims / max(1, numPhases * m))
            let visitsPerAction = min(proposed, remainingSims / max(1, survivors))
            guard visitsPerAction > 0 else { break }
            phases.append((survivors: survivors, visitsPerAction: visitsPerAction))
            remainingSims -= survivors * visitsPerAction
            m = max(1, m / 2)
        }
        return phases
    }

    public static func rankedConsideredActions(stats: [GumbelActionStats], considered: Int, gumbelScale: Float) -> [GumbelActionStats] {
        guard considered > 0, !stats.isEmpty else { return [] }
        let sorted = stats.sorted { lhs, rhs in
            let ls = lhs.logit + gumbelScale * lhs.gumbel
            let rs = rhs.logit + gumbelScale * rhs.gumbel
            if ls != rs { return ls > rs }
            if lhs.logit != rhs.logit { return lhs.logit > rhs.logit }
            return lhs.action < rhs.action
        }
        return Array(sorted.prefix(considered))
    }

    static func rankedGumbelScoreActions(
        rootValue: Float, candidates: [GumbelActionStats], allStats: [GumbelActionStats], config: GumbelMuZeroConfig
    ) -> [GumbelActionStats] {
        guard !candidates.isEmpty else { return [] }
        let refStats = allStats.isEmpty ? candidates : allStats
        let completed = completedQValues(rootValue: rootValue, stats: refStats)
        let maxVisits = refStats.map(\.visits).max() ?? 0
        return candidates.sorted { lhs, rhs in
            let lScore = lhs.gumbel * config.gumbelScale + lhs.logit + sigma(completed[lhs.action] ?? 0, maxVisit: maxVisits, config: config)
            let rScore = rhs.gumbel * config.gumbelScale + rhs.logit + sigma(completed[rhs.action] ?? 0, maxVisit: maxVisits, config: config)
            if lScore != rScore { return lScore > rScore }
            if lhs.logit != rhs.logit { return lhs.logit > rhs.logit }
            return lhs.action < rhs.action
        }
    }

    public static func bestGumbelScoreAction(
        rootValue: Float, candidates: [GumbelActionStats], allStats: [GumbelActionStats], config: GumbelMuZeroConfig
    ) -> Int? {
        rankedGumbelScoreActions(rootValue: rootValue, candidates: candidates, allStats: allStats, config: config).first?.action
    }
}
