import Foundation

public struct ChrFPPConfiguration: Sendable, Codable, Equatable {
    public var charOrder: Int
    public var wordOrder: Int
    public var beta: Double
    public var lowercase: Bool
    public var ignoreWhitespace: Bool

    public static let popovic2017 = ChrFPPConfiguration(
        uncheckedCharOrder: 6,
        wordOrder: 2,
        beta: 2.0,
        lowercase: false,
        ignoreWhitespace: true
    )

    private init(
        uncheckedCharOrder: Int,
        wordOrder: Int,
        beta: Double,
        lowercase: Bool,
        ignoreWhitespace: Bool
    ) {
        self.charOrder = uncheckedCharOrder
        self.wordOrder = wordOrder
        self.beta = beta
        self.lowercase = lowercase
        self.ignoreWhitespace = ignoreWhitespace
    }

    public init(
        charOrder: Int = 6,
        wordOrder: Int = 2,
        beta: Double = 2.0,
        lowercase: Bool = false,
        ignoreWhitespace: Bool = true
    ) throws(BasaltError) {
        try Self.validate(charOrder: charOrder, wordOrder: wordOrder, beta: beta)
        self.charOrder = charOrder
        self.wordOrder = wordOrder
        self.beta = beta
        self.lowercase = lowercase
        self.ignoreWhitespace = ignoreWhitespace
    }

    public func validated() throws(BasaltError) -> ChrFPPConfiguration {
        try Self.validate(charOrder: charOrder, wordOrder: wordOrder, beta: beta)
        return self
    }

    private static func validate(charOrder: Int, wordOrder: Int, beta: Double) throws(BasaltError) {
        guard charOrder >= 1 else {
            throw .invalidRequestStructure(details: "chrF++ charOrder must be >= 1, got \(charOrder)")
        }
        guard wordOrder >= 0 else {
            throw .invalidRequestStructure(details: "chrF++ wordOrder must be >= 0, got \(wordOrder)")
        }
        guard beta.isFinite, beta > 0 else {
            throw .invalidRequestStructure(details: "chrF++ beta must be finite and > 0, got \(beta)")
        }
    }
}

public struct ChrFPPDirection: Sendable, Codable, Equatable, Hashable {
    public let sourceLang: String
    public let targetLang: String

    public init(sourceLang: String, targetLang: String) {
        self.sourceLang = sourceLang.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.targetLang = targetLang.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    public var arrowLabel: String { "\(sourceLang)->\(targetLang)" }
    public var pairKey: String { "\(sourceLang)-\(targetLang)" }

    public static let enToRu = ChrFPPDirection(sourceLang: "en", targetLang: "ru")
    public static let ruToEn = ChrFPPDirection(sourceLang: "ru", targetLang: "en")
    public static let zhToEn = ChrFPPDirection(sourceLang: "zh", targetLang: "en")
}

public struct ChrFPPOrderStat: Sendable, Codable, Equatable {
    public let order: Int
    public let isWord: Bool
    public var matched: Int
    public var hypothesisTotal: Int
    public var referenceTotal: Int

    public init(order: Int, isWord: Bool, matched: Int, hypothesisTotal: Int, referenceTotal: Int) {
        self.order = order
        self.isWord = isWord
        self.matched = matched
        self.hypothesisTotal = hypothesisTotal
        self.referenceTotal = referenceTotal
    }

    public mutating func accumulate(_ other: ChrFPPOrderStat) {
        matched += other.matched
        hypothesisTotal += other.hypothesisTotal
        referenceTotal += other.referenceTotal
    }
}

public struct ChrFPPScoreResult: Sendable, Codable, Equatable {
    public let score: Double
    public let avgPrecision: Double
    public let avgRecall: Double
    public let effectiveOrders: Int
    public let orderStats: [ChrFPPOrderStat]

    public init(
        score: Double,
        avgPrecision: Double,
        avgRecall: Double,
        effectiveOrders: Int,
        orderStats: [ChrFPPOrderStat]
    ) {
        self.score = score
        self.avgPrecision = avgPrecision
        self.avgRecall = avgRecall
        self.effectiveOrders = effectiveOrders
        self.orderStats = orderStats
    }
}

public struct ChrFPPSegmentInput: Sendable, Codable, Equatable {
    public let id: String
    public let direction: ChrFPPDirection
    public let source: String
    public let reference: String
    public let hypothesis: String
    public let latencyMs: Double?

    public init(
        id: String,
        direction: ChrFPPDirection,
        source: String = "",
        reference: String,
        hypothesis: String,
        latencyMs: Double? = nil
    ) {
        self.id = id
        self.direction = direction
        self.source = source
        self.reference = reference
        self.hypothesis = hypothesis
        self.latencyMs = latencyMs
    }

    public var sourceLang: String { direction.sourceLang }
    public var targetLang: String { direction.targetLang }
}

public struct ChrFPPSegmentScore: Sendable, Codable, Equatable {
    public let id: String
    public let direction: String
    public let langPair: String
    public let score: Double
    public let avgPrecision: Double
    public let avgRecall: Double
    public let effectiveOrders: Int
    public let latencyMs: Double?
}

public struct ChrFPPDirectionSummary: Sendable, Codable, Equatable {
    public let direction: String
    public let langPair: String
    public let segmentCount: Int
    public let corpusScore: Double
    public let meanSegmentScore: Double
    public let avgPrecision: Double
    public let avgRecall: Double
    public let meanLatencyMs: Double?
}

public struct ChrFPPReport: Sendable, Codable, Equatable {
    public let modelID: String
    public let configuration: ChrFPPConfiguration
    public let corpusScore: Double
    public let meanSegmentScore: Double
    public let meanDirectionalScore: Double
    public let avgPrecision: Double
    public let avgRecall: Double
    public let segmentCount: Int
    public let directions: [ChrFPPDirectionSummary]
    public let segments: [ChrFPPSegmentScore]

    public func validatedFinite() throws(BasaltError) -> ChrFPPReport {
        try Self.requireFinite(corpusScore, label: "corpusScore")
        try Self.requireFinite(meanSegmentScore, label: "meanSegmentScore")
        try Self.requireFinite(meanDirectionalScore, label: "meanDirectionalScore")
        try Self.requireFinite(avgPrecision, label: "avgPrecision")
        try Self.requireFinite(avgRecall, label: "avgRecall")
        for dir in directions {
            try Self.requireFinite(dir.corpusScore, label: "direction.corpusScore")
            try Self.requireFinite(dir.meanSegmentScore, label: "direction.meanSegmentScore")
            try Self.requireFinite(dir.avgPrecision, label: "direction.avgPrecision")
            try Self.requireFinite(dir.avgRecall, label: "direction.avgRecall")
            if let lat = dir.meanLatencyMs {
                try Self.requireFinite(lat, label: "direction.meanLatencyMs")
            }
        }
        for seg in segments {
            try Self.requireFinite(seg.score, label: "segment.score")
            try Self.requireFinite(seg.avgPrecision, label: "segment.avgPrecision")
            try Self.requireFinite(seg.avgRecall, label: "segment.avgRecall")
            if let lat = seg.latencyMs {
                try Self.requireFinite(lat, label: "segment.latencyMs")
            }
        }
        return self
    }

    public func jsonString(prettyPrinted: Bool = true) throws -> String {
        let checked = try validatedFinite()
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted
            ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            : [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(checked)
        return String(decoding: data, as: UTF8.self)
    }

    public func markdownTable() -> String {
        var lines = [
            "### Hy-MT3 chrF++ (`\(modelID)`)",
            "",
            "| Direction | Segments | Corpus chrF++ | Mean seg chrF++ | Precision | Recall | Mean latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in directions {
            let lat = row.meanLatencyMs.map { String(format: "%.1f", $0) } ?? "-"
            lines.append(String(
                format: "| `%@` | %d | %.2f | %.2f | %.4f | %.4f | %@ |",
                row.direction, row.segmentCount, row.corpusScore, row.meanSegmentScore, row.avgPrecision, row.avgRecall, lat
            ))
        }
        let overallLat = meanSegmentLatency().map { String(format: "%.1f", $0) } ?? "-"
        lines.append(String(
            format: "| **overall** | %d | **%.2f** | %.2f | %.4f | %.4f | %@ |",
            segmentCount, corpusScore, meanSegmentScore, avgPrecision, avgRecall, overallLat
        ))
        return lines.joined(separator: "\n")
    }

    private func meanSegmentLatency() -> Double? {
        let latencies = segments.compactMap(\.latencyMs)
        guard !latencies.isEmpty else { return nil }
        return latencies.reduce(0.0, +) / Double(latencies.count)
    }

    private static func requireFinite(_ value: Double, label: String) throws(BasaltError) {
        guard value.isFinite else {
            throw .invalidRequestStructure(details: "non-finite chrF++ metric '\(label)': \(value)")
        }
    }
}

public struct ChrFPPEvaluator: Sendable, Equatable {
    public let configuration: ChrFPPConfiguration

    public static let popovic2017 = ChrFPPEvaluator(validatedConfiguration: .popovic2017)

    private init(validatedConfiguration: ChrFPPConfiguration) {
        self.configuration = validatedConfiguration
    }

    public init(configuration: ChrFPPConfiguration = .popovic2017) throws(BasaltError) {
        self.configuration = try configuration.validated()
    }

    public init(
        charOrder: Int = 6,
        wordOrder: Int = 2,
        beta: Double = 2.0,
        lowercase: Bool = false
    ) throws(BasaltError) {
        self.configuration = try ChrFPPConfiguration(
            charOrder: charOrder,
            wordOrder: wordOrder,
            beta: beta,
            lowercase: lowercase,
            ignoreWhitespace: true
        )
    }

    public func score(hypothesis: String, reference: String) throws(BasaltError) -> ChrFPPScoreResult {
        let valid = try configuration.validated()
        let stats = collectSegmentStats(hypothesis: hypothesis, reference: reference, config: valid)
        return try computeScore(from: stats, beta: valid.beta)
    }

    public func chrfPP(hypothesis: String, reference: String) throws(BasaltError) -> Double {
        try score(hypothesis: hypothesis, reference: reference).score
    }

    public func evaluate(modelID: String, segments: [ChrFPPSegmentInput]) throws(BasaltError) -> ChrFPPReport {
        let valid = try configuration.validated()
        var scoredSegments: [ChrFPPSegmentScore] = []
        var corpusStats = emptyOrderStats(config: valid)
        var byDirection: [String: (pair: String, stats: [ChrFPPOrderStat], scores: [Double], latencies: [Double])] = [:]

        for item in segments {
            if let lat = item.latencyMs, !(lat.isFinite && lat >= 0) {
                throw .invalidRequestStructure(details: "non-finite or negative latencyMs on segment '\(item.id)'")
            }
            let segStats = collectSegmentStats(hypothesis: item.hypothesis, reference: item.reference, config: valid)
            let segResult = try computeScore(from: segStats, beta: valid.beta)
            accumulate(&corpusStats, with: segStats)

            let arrow = item.direction.arrowLabel
            var bucket = byDirection[arrow] ?? (item.direction.pairKey, emptyOrderStats(config: valid), [], [])
            accumulate(&bucket.stats, with: segStats)
            bucket.scores.append(segResult.score)
            if let lat = item.latencyMs { bucket.latencies.append(lat) }
            byDirection[arrow] = bucket

            scoredSegments.append(ChrFPPSegmentScore(
                id: item.id,
                direction: arrow,
                langPair: item.direction.pairKey,
                score: segResult.score,
                avgPrecision: segResult.avgPrecision,
                avgRecall: segResult.avgRecall,
                effectiveOrders: segResult.effectiveOrders,
                latencyMs: item.latencyMs
            ))
        }

        let dirSummaries = try buildDirectionSummaries(byDirection: byDirection, beta: valid.beta)
        let overallCorpus = try computeScore(from: corpusStats, beta: valid.beta)
        let meanSeg = scoredSegments.isEmpty
            ? 0.0
            : scoredSegments.map(\.score).reduce(0.0, +) / Double(scoredSegments.count)
        let meanDir = dirSummaries.isEmpty
            ? 0.0
            : dirSummaries.map(\.corpusScore).reduce(0.0, +) / Double(dirSummaries.count)

        let report = ChrFPPReport(
            modelID: modelID,
            configuration: valid,
            corpusScore: overallCorpus.score,
            meanSegmentScore: meanSeg,
            meanDirectionalScore: meanDir,
            avgPrecision: overallCorpus.avgPrecision,
            avgRecall: overallCorpus.avgRecall,
            segmentCount: scoredSegments.count,
            directions: dirSummaries,
            segments: scoredSegments
        )
        return try report.validatedFinite()
    }

    public static func characterTokens(
        _ text: String,
        configuration: ChrFPPConfiguration = .popovic2017
    ) -> [String] {
        let base = configuration.lowercase ? text.lowercased() : text
        if configuration.ignoreWhitespace {
            return base.filter { !$0.isWhitespace }.map(String.init)
        }
        return base.split(whereSeparator: \.isWhitespace).joined(separator: " ").map(String.init)
    }

    public static func tokenizeWords(_ text: String, lowercase: Bool = false) -> [String] {
        let base = lowercase ? text.lowercased() : text
        var tokens: [String] = []
        var current = ""
        for ch in base {
            if ch.isWhitespace {
                flushBuffer(&current, into: &tokens)
            } else if ch.unicodeScalars.contains(where: isCJKIndividualScalar) {
                flushBuffer(&current, into: &tokens)
                tokens.append(String(ch))
            } else if ch.isLetter || ch.isNumber {
                current.append(ch)
            } else {
                flushBuffer(&current, into: &tokens)
                tokens.append(String(ch))
            }
        }
        flushBuffer(&current, into: &tokens)
        return tokens
    }

    private static func flushBuffer(_ buffer: inout String, into tokens: inout [String]) {
        guard !buffer.isEmpty else { return }
        tokens.append(buffer)
        buffer.removeAll(keepingCapacity: true)
    }

    private static func isCJKIndividualScalar(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.value {
        case 0x2E80 ... 0x2FDF,
             0x3040 ... 0x30FF,
             0x3100 ... 0x312F,
             0x31F0 ... 0x31FF,
             0x3400 ... 0x4DBF,
             0x4E00 ... 0x9FFF,
             0xF900 ... 0xFAFF,
             0xFF65 ... 0xFF9F,
             0x20000 ... 0x2FA1F:
            true
        default:
            false
        }
    }
}

extension ChrFPPEvaluator {
    private func emptyOrderStats(config: ChrFPPConfiguration) -> [ChrFPPOrderStat] {
        var stats: [ChrFPPOrderStat] = (1 ... config.charOrder).map {
            ChrFPPOrderStat(order: $0, isWord: false, matched: 0, hypothesisTotal: 0, referenceTotal: 0)
        }
        if config.wordOrder > 0 {
            stats += (1 ... config.wordOrder).map {
                ChrFPPOrderStat(order: $0, isWord: true, matched: 0, hypothesisTotal: 0, referenceTotal: 0)
            }
        }
        return stats
    }

    private func accumulate(_ target: inout [ChrFPPOrderStat], with delta: [ChrFPPOrderStat]) {
        for idx in target.indices where idx < delta.count {
            target[idx].accumulate(delta[idx])
        }
    }

    private func collectSegmentStats(
        hypothesis: String,
        reference: String,
        config: ChrFPPConfiguration
    ) -> [ChrFPPOrderStat] {
        let hypChars = Self.characterTokens(hypothesis, configuration: config)
        let refChars = Self.characterTokens(reference, configuration: config)
        var stats: [ChrFPPOrderStat] = (1 ... config.charOrder).map { order in
            Self.ngramCounts(hypChars, refChars, order: order, isWord: false)
        }
        if config.wordOrder > 0 {
            let hypWords = Self.tokenizeWords(hypothesis, lowercase: config.lowercase)
            let refWords = Self.tokenizeWords(reference, lowercase: config.lowercase)
            stats += (1 ... config.wordOrder).map { order in
                Self.ngramCounts(hypWords, refWords, order: order, isWord: true)
            }
        }
        return stats
    }

    private static func ngramCounts(
        _ hyp: [String],
        _ ref: [String],
        order: Int,
        isWord: Bool
    ) -> ChrFPPOrderStat {
        let hypTotal = hyp.count >= order ? hyp.count - order + 1 : 0
        let refTotal = ref.count >= order ? ref.count - order + 1 : 0
        guard hypTotal > 0, refTotal > 0 else {
            return ChrFPPOrderStat(order: order, isWord: isWord, matched: 0, hypothesisTotal: hypTotal, referenceTotal: refTotal)
        }
        var hypFreq: [[String]: Int] = [:]
        var refFreq: [[String]: Int] = [:]
        for i in 0 ..< hypTotal {
            hypFreq[Array(hyp[i ..< (i + order)]), default: 0] += 1
        }
        for i in 0 ..< refTotal {
            refFreq[Array(ref[i ..< (i + order)]), default: 0] += 1
        }
        var matched = 0
        for (gram, count) in hypFreq {
            if let refCount = refFreq[gram] {
                matched += min(count, refCount)
            }
        }
        return ChrFPPOrderStat(order: order, isWord: isWord, matched: matched, hypothesisTotal: hypTotal, referenceTotal: refTotal)
    }
}

extension ChrFPPEvaluator {
    private func computeScore(from stats: [ChrFPPOrderStat], beta: Double) throws(BasaltError) -> ChrFPPScoreResult {
        var precisionSum = 0.0
        var recallSum = 0.0
        var effectiveOrders = 0
        for item in stats {
            if item.hypothesisTotal == 0 && item.referenceTotal == 0 { continue }
            let p = item.hypothesisTotal > 0 ? Double(item.matched) / Double(item.hypothesisTotal) : 0.0
            let r = item.referenceTotal > 0 ? Double(item.matched) / Double(item.referenceTotal) : 0.0
            precisionSum += p
            recallSum += r
            effectiveOrders += 1
        }
        guard effectiveOrders > 0 else {
            return ChrFPPScoreResult(score: 0.0, avgPrecision: 0.0, avgRecall: 0.0, effectiveOrders: 0, orderStats: stats)
        }
        let avgP = precisionSum / Double(effectiveOrders)
        let avgR = recallSum / Double(effectiveOrders)
        guard avgP.isFinite, avgR.isFinite else {
            throw .invalidRequestStructure(details: "non-finite precision/recall in chrF++ evaluation")
        }
        guard avgP + avgR > 0 else {
            return ChrFPPScoreResult(score: 0.0, avgPrecision: avgP, avgRecall: avgR, effectiveOrders: effectiveOrders, orderStats: stats)
        }
        let b2 = beta * beta
        let denom = b2 * avgP + avgR
        guard b2.isFinite, denom.isFinite, denom > 0 else {
            throw .invalidRequestStructure(details: "non-finite beta denominator in chrF++ evaluation")
        }
        let rawScore = 100.0 * (1.0 + b2) * avgP * avgR / denom
        guard rawScore.isFinite else {
            throw .invalidRequestStructure(details: "non-finite chrF++ score")
        }
        let clamped = min(100.0, max(0.0, rawScore))
        return ChrFPPScoreResult(
            score: clamped,
            avgPrecision: avgP,
            avgRecall: avgR,
            effectiveOrders: effectiveOrders,
            orderStats: stats
        )
    }

    private func buildDirectionSummaries(
        byDirection: [String: (pair: String, stats: [ChrFPPOrderStat], scores: [Double], latencies: [Double])],
        beta: Double
    ) throws(BasaltError) -> [ChrFPPDirectionSummary] {
        var summaries: [ChrFPPDirectionSummary] = []
        for arrow in byDirection.keys.sorted() {
            guard let bucket = byDirection[arrow] else { continue }
            let corpus = try computeScore(from: bucket.stats, beta: beta)
            let meanSeg = bucket.scores.isEmpty
                ? 0.0
                : bucket.scores.reduce(0.0, +) / Double(bucket.scores.count)
            let meanLat: Double? = bucket.latencies.isEmpty
                ? nil
                : bucket.latencies.reduce(0.0, +) / Double(bucket.latencies.count)
            summaries.append(ChrFPPDirectionSummary(
                direction: arrow,
                langPair: bucket.pair,
                segmentCount: bucket.scores.count,
                corpusScore: corpus.score,
                meanSegmentScore: meanSeg,
                avgPrecision: corpus.avgPrecision,
                avgRecall: corpus.avgRecall,
                meanLatencyMs: meanLat
            ))
        }
        return summaries
    }
}
