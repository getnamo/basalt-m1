import Foundation

public struct QuantQualityPositionObservation: Sendable, Equatable {
    public var candidateLogProbsOnSupport: [Float]
    public var candidateArgmax: Int32
    public var candidateTargetLogProb: Float

    public init(candidateLogProbsOnSupport: [Float], candidateArgmax: Int32, candidateTargetLogProb: Float) {
        self.candidateLogProbsOnSupport = candidateLogProbsOnSupport
        self.candidateArgmax = candidateArgmax
        self.candidateTargetLogProb = candidateTargetLogProb
    }
}

public enum QuantQualityMath {
    static let tailProbabilityFloor = 1e-12

    public static func positionKLDivergence(referenceLogProbs: [Float], candidateLogProbs: [Float]) -> Double {
        var divergence = 0.0
        var refMass = 0.0
        var candMass = 0.0
        for (refRaw, candRaw) in zip(referenceLogProbs, candidateLogProbs) {
            let refLP = Double(refRaw)
            let candLP = Double(candRaw)
            if refLP.isNaN || candLP.isNaN { return .nan }
            let p = exp(refLP)
            if p > 0.0 {
                divergence += p * (refLP - candLP)
            }
            refMass += p
            candMass += exp(candLP)
        }
        let refTail = max(0.0, 1.0 - refMass)
        let candTail = max(tailProbabilityFloor, 1.0 - candMass)
        if refTail > 0.0 {
            divergence += refTail * (log(refTail) - log(candTail))
        }
        return divergence.isNaN ? .nan : max(0.0, divergence)
    }

    public static func percentile(_ values: [Double], fraction: Double) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        let rank = Int((fraction * Double(sorted.count)).rounded(.up)) - 1
        return sorted[min(max(rank, 0), sorted.count - 1)]
    }
}

public struct QuantQualityKVDescriptor: Codable, Sendable, Equatable {
    public var bits: String?
    public var scheme: String?

    public init(bits: String? = nil, scheme: String? = nil) {
        self.bits = bits
        self.scheme = scheme
    }
}

public struct QuantQualityKLDStats: Codable, Sendable, Equatable {
    public var mean: Double
    public var p99: Double

    public init(mean: Double, p99: Double) {
        self.mean = mean
        self.p99 = p99
    }
}

public struct QuantQualityPPLStats: Codable, Sendable, Equatable {
    public var ratio: Double
    public var reference: Double
    public var candidate: Double

    public init(ratio: Double, reference: Double, candidate: Double) {
        self.ratio = ratio
        self.reference = reference
        self.candidate = candidate
    }
}

public struct QuantQualityMetricsSummary: Codable, Sendable, Equatable {
    public var name: String
    public var prompts: Int
    public var positions: Int
    public var meanKLD: Double
    public var p99KLD: Double
    public var top1Agreement: Double
    public var pplRatio: Double
    public var referencePPL: Double
    public var candidatePPL: Double

    public init(
        name: String,
        prompts: Int,
        positions: Int,
        kld: QuantQualityKLDStats,
        top1Agreement: Double,
        ppl: QuantQualityPPLStats
    ) {
        self.name = name
        self.prompts = prompts
        self.positions = positions
        self.meanKLD = kld.mean
        self.p99KLD = kld.p99
        self.top1Agreement = top1Agreement
        self.pplRatio = ppl.ratio
        self.referencePPL = ppl.reference
        self.candidatePPL = ppl.candidate
    }
}

struct QuantQualityBucket: Sendable {
    var klds: [Double] = []
    var top1Matches = 0
    var refNLLSum = 0.0
    var candNLLSum = 0.0
    var prompts = 0

    mutating func record(kld: Double, agrees: Bool, refTargetLP: Float, candTargetLP: Float) {
        klds.append(kld)
        top1Matches += agrees ? 1 : 0
        refNLLSum -= Double(refTargetLP)
        candNLLSum -= Double(candTargetLP)
    }

    func summarize(name: String) -> QuantQualityMetricsSummary {
        let count = Double(max(klds.count, 1))
        let meanKLD = klds.reduce(0.0, +) / count
        let refMeanNLL = refNLLSum / count
        let candMeanNLL = candNLLSum / count
        return QuantQualityMetricsSummary(
            name: name,
            prompts: prompts,
            positions: klds.count,
            kld: QuantQualityKLDStats(mean: meanKLD, p99: QuantQualityMath.percentile(klds, fraction: 0.99)),
            top1Agreement: Double(top1Matches) / count,
            ppl: QuantQualityPPLStats(ratio: exp(candMeanNLL - refMeanNLL), reference: exp(refMeanNLL), candidate: exp(candMeanNLL))
        )
    }
}

public struct QuantQualityScorer: Sendable {
    private var overall = QuantQualityBucket()
    private var categories: [String: QuantQualityBucket] = [:]

    public init() {}

    public mutating func add(
        sample: QuantQualityReferenceSample,
        observations: [QuantQualityPositionObservation]
    ) throws(BasaltError) {
        guard observations.count == sample.continuationTokens.count,
              sample.topKTokenIDs.count == observations.count,
              sample.topKLogProbs.count == observations.count,
              sample.targetLogProbs.count == observations.count else {
            throw .inferenceError("quality sample '\(sample.id)': observed \(observations.count) positions, expected \(sample.continuationTokens.count)")
        }
        var bucket = categories[sample.category] ?? QuantQualityBucket()
        bucket.prompts += 1
        overall.prompts += 1
        for idx in 0 ..< observations.count {
            let obs = observations[idx]
            let refTopKLogProbs = sample.topKLogProbs[idx]
            let refTopKIDs = sample.topKTokenIDs[idx]
            guard !refTopKLogProbs.isEmpty,
                  refTopKIDs.count == refTopKLogProbs.count,
                  obs.candidateLogProbsOnSupport.count == refTopKLogProbs.count else {
                throw .inferenceError("quality sample '\(sample.id)' position \(idx): support width mismatch")
            }
            let kld = QuantQualityMath.positionKLDivergence(
                referenceLogProbs: refTopKLogProbs,
                candidateLogProbs: obs.candidateLogProbsOnSupport
            )
            let bestIdx = refTopKLogProbs.indices.max { refTopKLogProbs[$0] < refTopKLogProbs[$1] } ?? 0
            let agrees = obs.candidateArgmax == refTopKIDs[bestIdx]
            let refTarget = sample.targetLogProbs[idx]
            bucket.record(kld: kld, agrees: agrees, refTargetLP: refTarget, candTargetLP: obs.candidateTargetLogProb)
            overall.record(kld: kld, agrees: agrees, refTargetLP: refTarget, candTargetLP: obs.candidateTargetLogProb)
        }
        categories[sample.category] = bucket
    }

    public var summary: QuantQualityMetricsSummary { overall.summarize(name: "all") }

    public var categorySummaries: [QuantQualityMetricsSummary] {
        categories.sorted { $0.key < $1.key }.map { $0.value.summarize(name: $0.key) }
    }
}

public struct QuantQualityReport: Codable, Sendable, Equatable {
    public var pack: String
    public var referenceModel: String
    public var referenceRevision: String
    public var tokenizerSHA256: String
    public var promptSetSHA256: String
    public var kvBits: String?
    public var kvScheme: String?
    public var tokenizerCheck: String
    public var elapsedSeconds: Double
    public var overall: QuantQualityMetricsSummary
    public var categories: [QuantQualityMetricsSummary]

    public init(
        pack: String,
        header: QuantQualityReferenceHeader,
        kv: QuantQualityKVDescriptor,
        tokenizerCheck: String,
        elapsedSeconds: Double,
        scorer: QuantQualityScorer
    ) {
        self.pack = pack
        self.referenceModel = header.modelID
        self.referenceRevision = header.revision
        self.tokenizerSHA256 = header.tokenizerSHA256
        self.promptSetSHA256 = header.promptSetSHA256
        self.kvBits = kv.bits
        self.kvScheme = kv.scheme
        self.tokenizerCheck = tokenizerCheck
        self.elapsedSeconds = elapsedSeconds
        self.overall = scorer.summary
        self.categories = scorer.categorySummaries
    }

    public func markdownTable() -> String {
        var lines = [
            "| Category | Prompts | Positions | Mean KLD | p99 KLD | Top-1 | PPL Ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        ]
        for row in [overall] + categories {
            let line = "| \(row.name) | \(row.prompts) | \(row.positions) | \(String(format: "%.5f", row.meanKLD)) | \(String(format: "%.5f", row.p99KLD)) | \(String(format: "%.2f%%", row.top1Agreement * 100.0)) | \(String(format: "%.4f", row.pplRatio)) |"
            lines.append(line)
        }
        return lines.joined(separator: "\n")
    }

    public func alignedTable() -> String {
        let header = ["category", "prompts", "positions", "KL mean", "KL p99", "top-1", "PPL ratio"]
        let rows = ([overall] + categories).map { item in
            [
                item.name,
                "\(item.prompts)",
                "\(item.positions)",
                String(format: "%.5f", item.meanKLD),
                String(format: "%.5f", item.p99KLD),
                String(format: "%.2f%%", item.top1Agreement * 100.0),
                String(format: "%.4f", item.pplRatio)
            ]
        }
        let widths = header.indices.map { col in ([header] + rows).map { $0[col].count }.max() ?? 0 }
        return ([header] + rows).map { cells in
            zip(cells, widths).map { $0.padding(toLength: $1, withPad: " ", startingAt: 0) }.joined(separator: "  ")
        }.joined(separator: "\n")
    }

    public func jsonData() throws(BasaltError) -> Data {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.keyEncodingStrategy = .convertToSnakeCase
            encoder.nonConformingFloatEncodingStrategy = .convertToString(
                positiveInfinity: "inf",
                negativeInfinity: "-inf",
                nan: "nan"
            )
            return try encoder.encode(self)
        } catch {
            throw .inferenceError("failed encoding quality report JSON: \(error.localizedDescription)")
        }
    }
}
