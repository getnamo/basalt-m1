import Foundation

public struct QualityPosition: Sendable, Equatable {
    public var candidateOnSupport: [Float]
    public var candidateArgmax: Int
    public var candidateTokenLogprob: Float

    public init(candidateOnSupport: [Float], candidateArgmax: Int, candidateTokenLogprob: Float) {
        self.candidateOnSupport = candidateOnSupport
        self.candidateArgmax = candidateArgmax
        self.candidateTokenLogprob = candidateTokenLogprob
    }
}

public enum QualityMetrics {
    static let tailFloor = 1e-10

    public static func klDivergence(reference: [Float], candidate: [Float]) -> Double {
        var (divergence, referenceMass, candidateMass) = (0.0, 0.0, 0.0)
        for (r, c) in zip(reference.map(Double.init), candidate.map(Double.init)) {
            let p = exp(r)
            divergence += p * (r - c)
            referenceMass += p
            candidateMass += exp(c)
        }
        let referenceTail = max(0, 1 - referenceMass)
        let candidateTail = max(tailFloor, 1 - candidateMass)
        if referenceTail > 0 { divergence += referenceTail * (log(referenceTail) - log(candidateTail)) }
        return max(0, divergence)
    }

    public static func percentile(_ values: [Double], _ fraction: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let rank = Int((fraction * Double(sorted.count)).rounded(.up)) - 1
        return sorted[min(max(rank, 0), sorted.count - 1)]
    }
}

public struct QualitySummary: Codable, Sendable, Equatable {
    public var name: String
    public var prompts: Int
    public var positions: Int
    public var meanKL: Double
    public var p99KL: Double
    public var top1Agreement: Double
    public var pplRatio: Double
    public var referencePPL: Double
    public var candidatePPL: Double
}

struct QualityAccumulator: Sendable {
    var divergences: [Double] = []
    var agreements = 0
    var logRatio = 0.0
    var referenceNLL = 0.0
    var prompts = 0

    mutating func add(divergence: Double, agrees: Bool, reference: Float, candidate: Float) {
        divergences.append(divergence)
        agreements += agrees ? 1 : 0
        logRatio += Double(reference) - Double(candidate)
        referenceNLL -= Double(reference)
    }

    func summary(_ name: String) -> QualitySummary {
        let count = Double(max(divergences.count, 1))
        return QualitySummary(
            name: name, prompts: prompts, positions: divergences.count,
            meanKL: divergences.reduce(0, +) / count, p99KL: QualityMetrics.percentile(divergences, 0.99),
            top1Agreement: Double(agreements) / count, pplRatio: exp(logRatio / count),
            referencePPL: exp(referenceNLL / count), candidatePPL: exp((referenceNLL + logRatio) / count))
    }
}

public struct QualityScorer: Sendable {
    var overall = QualityAccumulator()
    var categories: [String: QualityAccumulator] = [:]

    public init() {}

    public mutating func add(_ row: QualityReferenceRow, _ positions: [QualityPosition]) throws(BasaltError) {
        guard positions.count == row.continuationTokens.count,
              zip(positions, row.topkLogprobs).allSatisfy({ $0.candidateOnSupport.count == $1.count }) else {
            throw .inferenceError("quality \(row.id): the candidate scored \(positions.count) positions, the reference has \(row.continuationTokens.count)")
        }
        var group = categories[row.group] ?? QualityAccumulator()
        group.prompts += 1
        overall.prompts += 1
        for (index, position) in positions.enumerated() {
            let divergence = QualityMetrics.klDivergence(reference: row.topkLogprobs[index], candidate: position.candidateOnSupport)
            let best = row.topkLogprobs[index].indices.max { row.topkLogprobs[index][$0] < row.topkLogprobs[index][$1] } ?? 0
            let agrees = position.candidateArgmax == row.topkIds[index][best]
            let (reference, candidate) = (row.tokenLogprob[index], position.candidateTokenLogprob)
            group.add(divergence: divergence, agrees: agrees, reference: reference, candidate: candidate)
            overall.add(divergence: divergence, agrees: agrees, reference: reference, candidate: candidate)
        }
        categories[row.group] = group
    }

    public var summary: QualitySummary { overall.summary("all") }

    public var categorySummaries: [QualitySummary] {
        categories.sorted { $0.key < $1.key }.map { $0.value.summary($0.key) }
    }
}

public struct QualityRubricCriterionSummary: Codable, Sendable, Equatable {
    public var id: String
    public var weight: Double
    public var passRate: Double
    public var meanScore: Double

    public init(id: String, weight: Double, passRate: Double, meanScore: Double) {
        self.id = id
        self.weight = weight
        self.passRate = passRate
        self.meanScore = meanScore
    }
}

public struct QualityRubricReport: Codable, Sendable, Equatable {
    public var rubricName: String
    public var prompts: Int
    public var passRate: Double
    public var meanNormalizedScore: Double
    public var meanScalarScore: Double
    public var criteria: [QualityRubricCriterionSummary]

    public init(
        rubricName: String,
        prompts: Int,
        passRate: Double,
        meanNormalizedScore: Double,
        meanScalarScore: Double,
        criteria: [QualityRubricCriterionSummary]
    ) {
        self.rubricName = rubricName
        self.prompts = prompts
        self.passRate = passRate
        self.meanNormalizedScore = meanNormalizedScore
        self.meanScalarScore = meanScalarScore
        self.criteria = criteria
    }

    public var table: String {
        let header = ["criterion", "weight", "pass rate", "mean score"]
        var rows: [[String]] = [[
            "all (\(rubricName))",
            "-",
            String(format: "%.2f%%", passRate * 100),
            String(format: "%.4f", meanNormalizedScore),
        ]]
        for item in criteria {
            rows.append([
                item.id,
                String(format: "%.3f", item.weight),
                String(format: "%.2f%%", item.passRate * 100),
                String(format: "%.4f", item.meanScore),
            ])
        }
        let widths = header.indices.map { col in ([header] + rows).map { $0[col].count }.max() ?? 0 }
        return ([header] + rows).map { cells in
            zip(cells, widths).map { $0.padding(toLength: $1, withPad: " ", startingAt: 0) }.joined(separator: "  ")
        }.joined(separator: "\n")
    }
}

public struct QualityReport: Codable, Sendable, Equatable {
    public var pack: String
    public var referenceModel: String
    public var referenceRevision: String
    public var promptSetSha256: String?
    public var kvBits: String?
    public var tokenizerCheck: String
    public var seconds: Double
    public var overall: QualitySummary
    public var categories: [QualitySummary]
    public var rubricCompliance: QualityRubricReport?

    public init(
        pack: String, reference: QualityReferenceRow, meta: QualityReferenceMeta?, kvBits: String?, tokenizerCheck: String,
        scorer: QualityScorer
    ) {
        self.pack = pack
        referenceModel = reference.model
        referenceRevision = reference.revision
        promptSetSha256 = meta?.promptSetSha256
        self.kvBits = kvBits
        self.tokenizerCheck = tokenizerCheck
        seconds = 0
        overall = scorer.summary
        categories = scorer.categorySummaries
    }

    public var table: String {
        let header = ["category", "prompts", "positions", "KL mean", "KL p99", "top-1", "PPL ratio"]
        let rows = ([overall] + categories).map { summary in
            [summary.name, "\(summary.prompts)", "\(summary.positions)", String(format: "%.5f", summary.meanKL),
             String(format: "%.5f", summary.p99KL), String(format: "%.2f%%", summary.top1Agreement * 100), String(format: "%.4f", summary.pplRatio)]
        }
        let widths = header.indices.map { column in ([header] + rows).map { $0[column].count }.max() ?? 0 }
        return ([header] + rows).map { cells in
            zip(cells, widths).map { $0.padding(toLength: $1, withPad: " ", startingAt: 0) }.joined(separator: "  ")
        }.joined(separator: "\n")
    }
}
