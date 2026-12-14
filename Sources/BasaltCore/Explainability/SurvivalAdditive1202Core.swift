import Foundation

public enum SurvivalExplainLimits1202: Sendable {
    public static let maxFeatures = 64
    public static let maxSamples = 4096
    public static let maxSequenceLength = 128
    public static let maxTimeGrid = 128
    public static let maxOrder = 3
    public static let minBudget = 2
    public static let maxBudget = 4096
    public static let maxEpochs = 500
    public static let maxFileBytes = 2 * 1024 * 1024
}

public enum SurvivalExplainMethod1202: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case survnam, coxnam, natm, gatsm, ordshap, survfd
    case survshapIQ = "survshap_iq"

    public init?(flexibleRawValue raw: String) {
        let norm = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_")
        self.init(rawValue: norm)
    }

    public var isTemporalSequenceMethod: Bool { self == .natm || self == .gatsm || self == .ordshap }
    public var isSurvivalHazardMethod: Bool { self == .survnam || self == .coxnam || self == .survfd || self == .survshapIQ }
}

public struct SurvivalRecord1202: Sendable, Equatable, Codable {
    public var features: [Double]
    public var time: Double?
    public var event: Int?
    public var target: Double?
    public var sequence: [[Double]]?

    public init(features: [Double], time: Double? = nil, event: Int? = nil, target: Double? = nil, sequence: [[Double]]? = nil) {
        self.features = features
        self.time = time
        self.event = event
        self.target = target
        self.sequence = sequence
    }
}

public struct SurvivalTrainConfig1202: Sendable, Equatable, Codable {
    public var epochs: Int = 80
    public var learningRate: Double = 0.05
    public var l2Penalty: Double = 1e-4
    public var hiddenWidth: Int = 16
    public var seed: UInt64 = 42

    public init(epochs: Int = 80, learningRate: Double = 0.05, l2Penalty: Double = 1e-4, hiddenWidth: Int = 16, seed: UInt64 = 42) {
        self.epochs = epochs
        self.learningRate = learningRate
        self.l2Penalty = l2Penalty
        self.hiddenWidth = hiddenWidth
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        guard (1 ... SurvivalExplainLimits1202.maxEpochs).contains(epochs) else {
            throw .invalidRequestStructure(details: "trainConfig.epochs must be in 1...\(SurvivalExplainLimits1202.maxEpochs)")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 1.0 else {
            throw .invalidRequestStructure(details: "trainConfig.learningRate must be finite and in (0, 1]")
        }
        guard l2Penalty.isFinite, l2Penalty >= 0.0 else {
            throw .invalidRequestStructure(details: "trainConfig.l2Penalty must be finite and non-negative")
        }
        guard (2 ... 128).contains(hiddenWidth) else {
            throw .invalidRequestStructure(details: "trainConfig.hiddenWidth must be in 2...128")
        }
    }
}

public struct SurvivalExplainRequest1202: Sendable, Equatable, Codable {
    public var method: SurvivalExplainMethod1202
    public var records: [SurvivalRecord1202]
    public var featureLabels: [String]?
    public var targetIndex: Int = 0
    public var timeGrid: [Double]?
    public var order: Int = 2
    public var budget: Int = 128
    public var index: InteractionIndexKind = .faithSHAP
    public var seed: UInt64 = 42
    public var trainConfig: SurvivalTrainConfig1202 = SurvivalTrainConfig1202()

    public init(
        method: SurvivalExplainMethod1202, records: [SurvivalRecord1202],
        featureLabels: [String]? = nil, targetIndex: Int = 0, timeGrid: [Double]? = nil
    ) {
        self.method = method
        self.records = records
        self.featureLabels = featureLabels
        self.targetIndex = targetIndex
        self.timeGrid = timeGrid
    }

    private enum CodingKeys: String, CodingKey {
        case method, records, featureLabels, targetIndex, timeGrid, order, budget, index, seed, trainConfig
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawMethod = try c.decode(String.self, forKey: .method)
        guard let parsed = SurvivalExplainMethod1202(flexibleRawValue: rawMethod) else {
            throw DecodingError.dataCorruptedError(forKey: .method, in: c, debugDescription: "Unknown survival method '\(rawMethod)'")
        }
        self.method = parsed
        self.records = try c.decode([SurvivalRecord1202].self, forKey: .records)
        self.featureLabels = try c.decodeIfPresent([String].self, forKey: .featureLabels)
        self.targetIndex = try c.decodeIfPresent(Int.self, forKey: .targetIndex) ?? 0
        self.timeGrid = try c.decodeIfPresent([Double].self, forKey: .timeGrid)
        self.order = try c.decodeIfPresent(Int.self, forKey: .order) ?? 2
        self.budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 128
        self.index = try c.decodeIfPresent(InteractionIndexKind.self, forKey: .index) ?? .faithSHAP
        self.seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        self.trainConfig = try c.decodeIfPresent(SurvivalTrainConfig1202.self, forKey: .trainConfig) ?? SurvivalTrainConfig1202()
    }
}

extension SurvivalExplainRequest1202 {
    public func validate() throws(BasaltError) {
        guard !records.isEmpty, records.count <= SurvivalExplainLimits1202.maxSamples else {
            throw .invalidRequestStructure(details: "records count must be in 1...\(SurvivalExplainLimits1202.maxSamples)")
        }
        guard (0 ..< records.count).contains(targetIndex) else {
            throw .invalidRequestStructure(details: "targetIndex \(targetIndex) out of range 0..<\(records.count)")
        }
        guard (1 ... SurvivalExplainLimits1202.maxOrder).contains(order) else {
            throw .invalidRequestStructure(details: "order must be in 1...\(SurvivalExplainLimits1202.maxOrder)")
        }
        guard (SurvivalExplainLimits1202.minBudget ... SurvivalExplainLimits1202.maxBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "budget must be in \(SurvivalExplainLimits1202.minBudget)...\(SurvivalExplainLimits1202.maxBudget)")
        }
        guard index != .banzhaf else {
            throw .invalidRequestStructure(details: "survival explanations require a Shapley-based index")
        }
        try trainConfig.validate()
        try validateRecordsAndGrid()
    }

    private func validateRecordsAndGrid() throws(BasaltError) {
        let featureCount = try resolvedFeatureCount()
        if let labels = featureLabels, labels.count != featureCount {
            throw .invalidRequestStructure(details: "featureLabels count (\(labels.count)) must match featureCount (\(featureCount))")
        }
        if let grid = timeGrid {
            guard !grid.isEmpty, grid.count <= SurvivalExplainLimits1202.maxTimeGrid, grid.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
                throw .invalidRequestStructure(details: "timeGrid must contain 1...\(SurvivalExplainLimits1202.maxTimeGrid) finite non-negative times")
            }
        }
        for (idx, record) in records.enumerated() {
            try validateSingleRecord(record, index: idx, expectedFeatures: featureCount)
        }
        if method.isSurvivalHazardMethod {
            guard records.reduce(0, { $0 + ($1.event ?? 0) }) > 0 else {
                throw .invalidRequestStructure(details: "survival dataset requires at least one observed event (event == 1)")
            }
        }
    }

    private func resolvedFeatureCount() throws(BasaltError) -> Int {
        if let seq = records[0].sequence {
            guard !seq.isEmpty, seq.count <= SurvivalExplainLimits1202.maxSequenceLength else {
                throw .invalidRequestStructure(details: "sequence length must be in 1...\(SurvivalExplainLimits1202.maxSequenceLength)")
            }
            let p = seq[0].count
            guard (1 ... SurvivalExplainLimits1202.maxFeatures).contains(p) else {
                throw .invalidRequestStructure(details: "feature count must be in 1...\(SurvivalExplainLimits1202.maxFeatures)")
            }
            return p
        }
        let p = records[0].features.count
        guard (1 ... SurvivalExplainLimits1202.maxFeatures).contains(p) else {
            throw .invalidRequestStructure(details: "feature count must be in 1...\(SurvivalExplainLimits1202.maxFeatures)")
        }
        return p
    }

    private func validateSingleRecord(_ record: SurvivalRecord1202, index: Int, expectedFeatures: Int) throws(BasaltError) {
        if let seq = record.sequence {
            let expectedSteps = records[0].sequence?.count ?? seq.count
            guard seq.count == expectedSteps, seq.allSatisfy({ $0.count == expectedFeatures && $0.allSatisfy(\.isFinite) }) else {
                throw .invalidRequestStructure(details: "record \(index) sequence shape or finiteness invalid")
            }
        } else {
            guard record.features.count == expectedFeatures, record.features.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "record \(index) features count or finiteness invalid")
            }
        }
        if method.isSurvivalHazardMethod {
            guard let t = record.time, t.isFinite, t >= 0.0, let e = record.event, (e == 0 || e == 1) else {
                throw .invalidRequestStructure(details: "record \(index) requires finite time >= 0 and event in {0, 1}")
            }
        }
        if let target = record.target, !target.isFinite {
            throw .invalidRequestStructure(details: "record \(index) target must be finite")
        }
    }

    public func resolvedFeatureLabels(count: Int) -> [String] {
        if let featureLabels, featureLabels.count == count { return featureLabels }
        return (0 ..< count).map { "f\($0)" }
    }
}

public struct SurvivalCurvePoint1202: Sendable, Equatable, Codable {
    public var time: Double
    public var baselineCumulativeHazard: Double
    public var survivalProbability: Double

    public init(time: Double, baselineCumulativeHazard: Double, survivalProbability: Double) {
        self.time = time
        self.baselineCumulativeHazard = baselineCumulativeHazard
        self.survivalProbability = survivalProbability
    }
}

public struct AdditiveShapeSummary1202: Sendable, Equatable, Codable {
    public var featureIndex: Int
    public var featureLabel: String
    public var contribution: Double
    public var meanAbsContribution: Double
    public var gateWeight: Double?
    public var lagContributions: [Double]?

    public init(
        featureIndex: Int, featureLabel: String, contribution: Double,
        meanAbsContribution: Double, gateWeight: Double? = nil, lagContributions: [Double]? = nil
    ) {
        self.featureIndex = featureIndex
        self.featureLabel = featureLabel
        self.contribution = contribution
        self.meanAbsContribution = meanAbsContribution
        self.gateWeight = gateWeight
        self.lagContributions = lagContributions
    }
}

public struct OrdShapAttribution1202: Sendable, Equatable, Codable {
    public var index: Int
    public var label: String
    public var valueImportance: Double
    public var positionImportance: Double
    public var positionSlope: Double

    public init(index: Int, label: String, valueImportance: Double, positionImportance: Double, positionSlope: Double) {
        self.index = index
        self.label = label
        self.valueImportance = valueImportance
        self.positionImportance = positionImportance
        self.positionSlope = positionSlope
    }
}

public struct SurvFDComponent1202: Sendable, Equatable, Codable {
    public var subset: InteractionSubset
    public var label: String
    public var timeInvariantValue: Double
    public var timeInvariantEnergy: Double
    public var timeVaryingEnergy: Double
    public var totalEnergy: Double
    public var timeVaryingShare: Double
    public var timeVaryingCurve: [Double]

    public init(
        subset: InteractionSubset, label: String, timeInvariantValue: Double,
        timeInvariantEnergy: Double, timeVaryingEnergy: Double, totalEnergy: Double
    ) {
        self.subset = subset
        self.label = label
        self.timeInvariantValue = timeInvariantValue
        self.timeInvariantEnergy = timeInvariantEnergy
        self.timeVaryingEnergy = timeVaryingEnergy
        self.totalEnergy = totalEnergy
        self.timeVaryingShare = totalEnergy > 1e-15 ? min(1.0, max(0.0, (timeVaryingEnergy * timeVaryingEnergy) / (totalEnergy * totalEnergy))) : 0.0
        self.timeVaryingCurve = []
    }
}

public struct SurvSHAPIQHorizon1202: Sendable, Equatable, Codable {
    public var time: Double
    public var baselineSurvival: Double
    public var predictedSurvival: Double
    public var efficiencyError: Double
    public var entries: [InteractionEntry]

    public init(time: Double, baselineSurvival: Double, predictedSurvival: Double, efficiencyError: Double, entries: [InteractionEntry]) {
        self.time = time
        self.baselineSurvival = baselineSurvival
        self.predictedSurvival = predictedSurvival
        self.efficiencyError = efficiencyError
        self.entries = entries
    }
}

public struct SurvivalExplainReport1202: Sendable, Equatable, Codable {
    public var method: SurvivalExplainMethod1202
    public var recordCount: Int
    public var featureCount: Int
    public var featureLabels: [String]
    public var cIndex: Double?
    public var partialLogLikelihood: Double?
    public var lossHistory: [Double] = []
    public var predictedScore: Double = 0.0
    public var survivalCurve: [SurvivalCurvePoint1202] = []
    public var additiveShapes: [AdditiveShapeSummary1202] = []
    public var ordShap: [OrdShapAttribution1202] = []
    public var ordShapEfficiencyError: Double?
    public var ordShapLagSensitivity: Double?
    public var survFD: [SurvFDComponent1202] = []
    public var survSHAPIQ: [SurvSHAPIQHorizon1202] = []
    public var diagnostics: [String: Double] = [:]

    public init(method: SurvivalExplainMethod1202, recordCount: Int, featureCount: Int, featureLabels: [String]) {
        self.method = method
        self.recordCount = recordCount
        self.featureCount = featureCount
        self.featureLabels = featureLabels
    }
}

public struct CoxLikelihoodResult1202: Sendable, Equatable {
    public var logLikelihood: Double
    public var negativeMeanLogLikelihood: Double
    public var logLikelihoodGradient: [Double]
    public var eventCount: Int
}

public enum CoxSurvivalMath1202: Sendable {
    public static func partialLogLikelihood(
        times: Span<Double>, events: Span<Int>, eta: Span<Double>
    ) throws(BasaltError) -> CoxLikelihoodResult1202 {
        let n = times.count
        guard n > 0, events.count == n, eta.count == n else {
            throw .invalidRequestStructure(details: "Cox partial likelihood arrays must be non-empty with equal length")
        }
        var maxEta = -Double.infinity
        var totalEvents = 0
        for i in 0 ..< n {
            guard times[i].isFinite, times[i] >= 0.0, eta[i].isFinite, (events[i] == 0 || events[i] == 1) else {
                throw .invalidRequestStructure(details: "Cox input contains invalid time, event, or log-risk")
            }
            if eta[i] > maxEta { maxEta = eta[i] }
            totalEvents += events[i]
        }
        guard totalEvents > 0 else {
            throw .invalidRequestStructure(details: "Cox partial likelihood requires at least one event")
        }
        let sorted = (0 ..< n).sorted { times[$0] != times[$1] ? times[$0] < times[$1] : events[$0] > events[$1] }
        return computeBreslowLikelihood(times: times, events: events, eta: eta, sorted: sorted, maxEta: maxEta, totalEvents: totalEvents)
    }

    private static func computeBreslowLikelihood(
        times: Span<Double>, events: Span<Int>, eta: Span<Double>,
        sorted: [Int], maxEta: Double, totalEvents: Int
    ) -> CoxLikelihoodResult1202 {
        let n = times.count
        let expShifted = (0 ..< n).map { Foundation.exp(eta[$0] - maxEta) }
        var riskSum = expShifted.reduce(0.0, +)
        var logLik = 0.0
        var invRiskAccum = 0.0
        var grad = Array(repeating: 0.0, count: n)
        var cursor = 0
        while cursor < n {
            let currentTime = times[sorted[cursor]]
            var end = cursor
            var dCount = 0
            var etaSum = 0.0
            while end < n, times[sorted[end]] == currentTime {
                let idx = sorted[end]
                if events[idx] == 1 { dCount += 1; etaSum += eta[idx] }
                end += 1
            }
            if dCount > 0 {
                let safeRisk = max(riskSum, 1e-300)
                logLik += etaSum - Double(dCount) * (maxEta + Foundation.log(safeRisk))
                invRiskAccum += Double(dCount) / safeRisk
            }
            for pos in cursor ..< end {
                let idx = sorted[pos]
                grad[idx] = Double(events[idx]) - expShifted[idx] * invRiskAccum
                riskSum = max(0.0, riskSum - expShifted[idx])
            }
            cursor = end
        }
        return CoxLikelihoodResult1202(
            logLikelihood: logLik, negativeMeanLogLikelihood: -logLik / Double(totalEvents),
            logLikelihoodGradient: grad, eventCount: totalEvents
        )
    }

    public static func harrellCIndex(times: Span<Double>, events: Span<Int>, riskScores: Span<Double>) -> Double {
        let n = times.count
        guard n > 1, events.count == n, riskScores.count == n else { return 0.5 }
        var comparable = 0.0
        var concordant = 0.0
        for i in 0 ..< n where events[i] == 1 {
            for j in 0 ..< n where j != i {
                guard times[i] < times[j] || (times[i] == times[j] && events[j] == 0) else { continue }
                comparable += 1.0
                if riskScores[i] > riskScores[j] { concordant += 1.0 } else if riskScores[i] == riskScores[j] { concordant += 0.5 }
            }
        }
        return comparable > 0.0 ? concordant / comparable : 0.5
    }
}

public struct BreslowBaseline1202: Sendable, Equatable, Codable {
    public let eventTimes: [Double]
    public let cumulativeHazards: [Double]

    public init(times: Span<Double>, events: Span<Int>, eta: Span<Double>) throws(BasaltError) {
        let n = times.count
        guard n > 0, events.count == n, eta.count == n else {
            throw .invalidRequestStructure(details: "Breslow estimator requires non-empty equal-length arrays")
        }
        var maxEta = -Double.infinity
        for i in 0 ..< n {
            guard times[i].isFinite, times[i] >= 0.0, eta[i].isFinite else {
                throw .invalidRequestStructure(details: "Breslow estimator encountered non-finite input")
            }
            if eta[i] > maxEta { maxEta = eta[i] }
        }
        let sorted = (0 ..< n).sorted { times[$0] < times[$1] }
        let expShifted = (0 ..< n).map { Foundation.exp(eta[$0] - maxEta) }
        var riskSum = expShifted.reduce(0.0, +)
        var outTimes: [Double] = []
        var outHazards: [Double] = []
        var cumH = 0.0
        var cursor = 0
        while cursor < n {
            let t = times[sorted[cursor]]
            var end = cursor
            var dCount = 0
            while end < n, times[sorted[end]] == t { dCount += events[sorted[end]] == 1 ? 1 : 0; end += 1 }
            if dCount > 0 {
                let logDenom = maxEta + Foundation.log(max(riskSum, 1e-300))
                cumH += Foundation.exp(Foundation.log(Double(dCount)) - logDenom)
                outTimes.append(t)
                outHazards.append(cumH)
            }
            for pos in cursor ..< end { riskSum = max(0.0, riskSum - expShifted[sorted[pos]]) }
            cursor = end
        }
        guard !outTimes.isEmpty else { throw .invalidRequestStructure(details: "Breslow estimator requires at least one event") }
        self.eventTimes = outTimes
        self.cumulativeHazards = outHazards
    }

    public borrowing func cumulativeHazard(at time: Double) -> Double {
        Self.lookupHazard(at: time, times: eventTimes.span, hazards: cumulativeHazards.span)
    }

    public borrowing func survivalProbability(at time: Double, eta: Double) -> Double {
        let h0 = cumulativeHazard(at: time)
        let hr = Foundation.exp(min(max(eta, -40.0), 40.0))
        return min(1.0, max(0.0, Foundation.exp(-h0 * hr)))
    }

    public borrowing func survivalCurve(times: Span<Double>, eta: Double) -> [SurvivalCurvePoint1202] {
        let hr = Foundation.exp(min(max(eta, -40.0), 40.0))
        return (0 ..< times.count).map { i in
            let t = times[i]
            let h0 = Self.lookupHazard(at: t, times: eventTimes.span, hazards: cumulativeHazards.span)
            return SurvivalCurvePoint1202(time: t, baselineCumulativeHazard: h0, survivalProbability: min(1.0, max(0.0, Foundation.exp(-h0 * hr))))
        }
    }

    private static func lookupHazard(at time: Double, times: Span<Double>, hazards: Span<Double>) -> Double {
        guard !times.isEmpty, time >= times[0] else { return 0.0 }
        var low = 0
        var high = times.count - 1
        while low < high {
            let mid = (low + high + 1) / 2
            if times[mid] <= time { low = mid } else { high = mid - 1 }
        }
        return hazards[low]
    }
}
