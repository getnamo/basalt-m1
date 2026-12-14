import Foundation
import BasaltCore

public enum HarnessSelectorMode: String, Codable, Sendable, Equatable, CaseIterable {
    case `default`
    case ensemble
}

public enum ProbeFilterFailure: String, Codable, Sendable, Equatable {
    case emptyOutput = "empty_output"
    case invalidSchema = "invalid_schema"
    case exceedsLengthCap = "exceeds_length_cap"
    case repeatedNGramLoop = "repeated_ngram_loop"
}

public struct ProbeCandidate: Sendable, Equatable {
    public let candidateId: String
    public let deliverable: String
    public let rerankScore: Double?
    public let systemOneScore: Double?
    public let rawScore: Double?

    public init(
        candidateId: String,
        deliverable: String,
        rerankScore: Double? = nil,
        systemOneScore: Double? = nil,
        rawScore: Double? = nil
    ) {
        self.candidateId = candidateId
        self.deliverable = deliverable
        self.rerankScore = rerankScore
        self.systemOneScore = systemOneScore
        self.rawScore = rawScore
    }
}

public struct ProbeSelectionConfig: Sendable, Equatable {
    public var jsonSchema: String?
    public var maxOutputChars: Int?
    public var loopNGramOrder: Int
    public var maxNGramLoopRate: Double
    public var rerankWeight: Double
    public var scoreWeight: Double
    public var rawScoreWeight: Double
    public var tieEpsilon: Double

    public init(
        jsonSchema: String? = nil,
        maxOutputChars: Int? = nil,
        rerankWeight: Double = 0.5,
        scoreWeight: Double = 0.5,
        rawScoreWeight: Double = 0.5,
        tieEpsilon: Double = 0.05
    ) {
        self.jsonSchema = jsonSchema
        self.maxOutputChars = maxOutputChars
        self.loopNGramOrder = 4
        self.maxNGramLoopRate = 0.25
        self.rerankWeight = rerankWeight
        self.scoreWeight = scoreWeight
        self.rawScoreWeight = rawScoreWeight
        self.tieEpsilon = max(0, tieEpsilon)
    }
}

public struct ProbeRejectedCandidate: Sendable, Equatable {
    public let candidateId: String
    public let reason: ProbeFilterFailure

    public init(candidateId: String, reason: ProbeFilterFailure) {
        self.candidateId = candidateId
        self.reason = reason
    }
}

public struct ProbeRankedCandidate: Sendable, Equatable {
    public let candidateId: String
    public let score: Double

    public init(candidateId: String, score: Double) {
        self.candidateId = candidateId
        self.score = score
    }
}

public struct ProbeSelectionOutcome: Sendable, Equatable {
    public let winnerId: String?
    public let finalists: [String]
    public let ranked: [ProbeRankedCandidate]
    public let rejected: [ProbeRejectedCandidate]
    public let needsTieBreaker: Bool

    public init(
        winnerId: String?,
        finalists: [String],
        ranked: [ProbeRankedCandidate],
        rejected: [ProbeRejectedCandidate],
        needsTieBreaker: Bool
    ) {
        self.winnerId = winnerId
        self.finalists = finalists
        self.ranked = ranked
        self.rejected = rejected
        self.needsTieBreaker = needsTieBreaker
    }
}

public struct HarnessSelectorOptions: Sendable {
    public typealias RawScorer = @Sendable (ScoreRequest) async throws -> ScoreReport

    public var mode: HarnessSelectorMode
    public var config: ProbeSelectionConfig
    public var reranker: (any EmbeddingEngine)?
    public var decisions: (any DecisionEngine)?
    public var rawScorer: RawScorer?

    public init(
        mode: HarnessSelectorMode = .default,
        config: ProbeSelectionConfig = ProbeSelectionConfig(),
        reranker: (any EmbeddingEngine)? = nil,
        decisions: (any DecisionEngine)? = nil,
        rawScorer: RawScorer? = nil
    ) {
        self.mode = mode
        self.config = config
        self.reranker = reranker
        self.decisions = decisions
        self.rawScorer = rawScorer
    }

    public static func rawScorer(from lab: some ModelLab) -> RawScorer {
        { request in try await lab.score(request) }
    }
}

public enum ProbeSelectionCore: Sendable {
    public static func filterFailure(for deliverable: String, config: ProbeSelectionConfig) -> ProbeFilterFailure? {
        let trimmed = HarnessText.withoutThinking(deliverable).trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return .emptyOutput }
        if let schemaJSON = config.jsonSchema, !matchesSchema(trimmed, schemaJSON: schemaJSON) {
            return .invalidSchema
        }
        if let maxChars = config.maxOutputChars, trimmed.count > maxChars {
            return .exceedsLengthCap
        }
        let loopRate = MonitorabilityScorer.ngramLoopRate(text: trimmed, n: max(1, config.loopNGramOrder))
        let maxLoopRate = config.maxNGramLoopRate.isNaN ? 0.25 : config.maxNGramLoopRate
        if loopRate > maxLoopRate {
            return .repeatedNGramLoop
        }
        return nil
    }

    public static func normalizedRawScore(from report: ScoreReport) -> Double? {
        if let meanNLL = report.meanNLL {
            guard meanNLL.isFinite else { return nil }
            return exp(-max(0.0, meanNLL))
        }
        var sum = 0.0
        var count = 0
        for position in report.positions {
            guard let top = position.logprobs.first, top.isFinite else { continue }
            sum += -Double(top)
            count += 1
        }
        guard count > 0 else { return nil }
        return exp(-max(0.0, sum / Double(count)))
    }

    public static func weightedScore(for candidate: ProbeCandidate, config: ProbeSelectionConfig) -> Double {
        let terms: [(Double?, Double)] = [
            (candidate.rerankScore, config.rerankWeight),
            (candidate.systemOneScore, config.scoreWeight),
            (candidate.rawScore, config.rawScoreWeight),
        ]
        var weightedSum = 0.0
        var totalWeight = 0.0
        for (value, weight) in terms where weight.isFinite && weight > 0 {
            if let value, value.isFinite {
                let product = weight * value
                if product.isFinite {
                    weightedSum += product
                    totalWeight += weight
                }
            }
        }
        guard totalWeight.isFinite, totalWeight > 0, weightedSum.isFinite else { return 0 }
        let ratio = weightedSum / totalWeight
        return ratio.isFinite ? ratio : 0
    }

    public static func evaluate(
        _ candidates: [ProbeCandidate],
        config: ProbeSelectionConfig = ProbeSelectionConfig()
    ) -> ProbeSelectionOutcome {
        var rejected: [ProbeRejectedCandidate] = []
        var scored: [(index: Int, ranked: ProbeRankedCandidate)] = []
        for (index, candidate) in candidates.enumerated() {
            if let failure = filterFailure(for: candidate.deliverable, config: config) {
                rejected.append(ProbeRejectedCandidate(candidateId: candidate.candidateId, reason: failure))
            } else {
                let score = weightedScore(for: candidate, config: config)
                scored.append((index, ProbeRankedCandidate(candidateId: candidate.candidateId, score: score)))
            }
        }
        guard !scored.isEmpty else {
            return ProbeSelectionOutcome(winnerId: nil, finalists: [], ranked: [], rejected: rejected, needsTieBreaker: false)
        }
        let ordered = scored.sorted { lhs, rhs in
            lhs.ranked.score != rhs.ranked.score ? lhs.ranked.score > rhs.ranked.score : lhs.index < rhs.index
        }.map(\.ranked)
        let topScore = ordered[0].score
        let tieEpsilon = config.tieEpsilon.isFinite ? max(0.0, config.tieEpsilon) : 0.0
        let tied = ordered.filter { topScore - $0.score <= tieEpsilon }
        let finalists = tied.isEmpty ? [ordered[0].candidateId] : tied.map(\.candidateId)
        let needsTieBreaker = finalists.count > 1
        return ProbeSelectionOutcome(
            winnerId: needsTieBreaker ? nil : finalists[0],
            finalists: finalists,
            ranked: ordered,
            rejected: rejected,
            needsTieBreaker: needsTieBreaker
        )
    }

    public static func select(
        _ candidates: [ProbeCandidate],
        config: ProbeSelectionConfig = ProbeSelectionConfig(),
        tieBreaker: @Sendable ([ProbeCandidate]) async throws -> String
    ) async throws -> ProbeSelectionOutcome {
        let outcome = evaluate(candidates, config: config)
        guard outcome.needsTieBreaker else { return outcome }
        let byId = Dictionary(candidates.map { ($0.candidateId, $0) }, uniquingKeysWith: { first, _ in first })
        let tiedCandidates = outcome.finalists.compactMap { byId[$0] }
        let chosen = try await tieBreaker(tiedCandidates)
        return ProbeSelectionOutcome(
            winnerId: chosen,
            finalists: outcome.finalists,
            ranked: outcome.ranked,
            rejected: outcome.rejected,
            needsTieBreaker: true
        )
    }
}

extension ProbeSelectionCore {
    static func matchesSchema(_ text: String, schemaJSON: String) -> Bool {
        guard let prepared = try? JSONSchemaGate.prepare(schemaJSON, strict: false),
              let schema = OrderedJSON.parse(Data(prepared.schema.utf8)),
              let document = OrderedJSON.parse(Data(text.utf8)) else {
            return false
        }
        return satisfies(document, schema: schema)
    }

    private static func satisfies(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        if schema == .scalar("true") { return true }
        if schema == .scalar("false") { return false }
        guard case .object = schema else { return false }
        if let constant = schema["const"], value != constant { return false }
        if case .array(let allowed)? = schema["enum"], !allowed.contains(value) { return false }
        guard satisfiesType(value, schema: schema) else { return false }
        switch value {
        case .object(let members): return satisfiesObject(members, schema: schema)
        case .array(let elements): return satisfiesArray(elements, schema: schema)
        case .scalar: return true
        }
    }

    private static func satisfiesType(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        let types: [String]
        switch schema["type"] {
        case .scalar(let quoted)?:
            guard let decoded = decodedString(quoted) else { return false }
            types = [decoded]
        case .array(let list)?:
            types = list.compactMap { if case .scalar(let q) = $0 { decodedString(q) } else { nil } }
        case .object?, nil:
            return true
        }
        return types.isEmpty || types.contains { matchesType(value, type: $0) }
    }

    private static func matchesType(_ value: OrderedJSON, type: String) -> Bool {
        switch (value, type) {
        case (.object, "object"), (.array, "array"): return true
        case (.scalar(let raw), "string"): return raw.hasPrefix("\"")
        case (.scalar(let raw), "boolean"): return raw == "true" || raw == "false"
        case (.scalar(let raw), "null"): return raw == "null"
        case (.scalar(let raw), "number"): return Double(raw) != nil
        case (.scalar(let raw), "integer"):
            return Int64(raw) != nil || (Double(raw).map { $0.isFinite && $0.rounded() == $0 } ?? false)
        default: return false
        }
    }

    private static func hasRequiredKeys(_ schema: OrderedJSON, in present: Set<String>) -> Bool {
        guard case .array(let required)? = schema["required"] else { return true }
        for item in required {
            guard case .scalar(let quoted) = item, let key = decodedString(quoted), present.contains(key) else {
                return false
            }
        }
        return true
    }

    private static func satisfiesObject(_ members: [OrderedJSON.Member], schema: OrderedJSON) -> Bool {
        guard hasRequiredKeys(schema, in: Set(members.map(\.key))) else { return false }
        let declared: [String: OrderedJSON] = if case .object(let props)? = schema["properties"] {
            Dictionary(props.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
        } else {
            [:]
        }
        let additional = schema["additionalProperties"]
        for member in members {
            if let propSchema = declared[member.key] {
                guard satisfies(member.value, schema: propSchema) else { return false }
            } else if additional == .scalar("false") {
                return false
            } else if let addSchema = additional, case .object = addSchema {
                guard satisfies(member.value, schema: addSchema) else { return false }
            }
        }
        return true
    }

    private static func satisfiesArray(_ elements: [OrderedJSON], schema: OrderedJSON) -> Bool {
        guard let itemSchema = schema["items"] else { return true }
        return elements.allSatisfy { satisfies($0, schema: itemSchema) }
    }

    private static func decodedString(_ quoted: String) -> String? {
        try? JSONDecoder().decode(String.self, from: Data(quoted.utf8))
    }
}

extension HarnessOptimizer {
    func selectEnsemble(_ runs: [HarnessRunView], task: HarnessTask, warnings: inout [String]) async throws -> HarnessSelection {
        var config = selector.config
        if config.jsonSchema == nil, task.expectsJSON {
            config.jsonSchema = #"{"type": "object"}"#
        }
        let survivors = runs.filter { ProbeSelectionCore.filterFailure(for: $0.deliverable, config: config) == nil }
        guard !survivors.isEmpty else {
            return try await judgeFinalists(ContrastiveSelector.finalists(runs), task: task, warnings: &warnings)
        }
        let reranks = try await ensembleRerankScores(for: survivors, task: task, warnings: &warnings)
        let scores = try await ensembleSystemOneScores(for: survivors, task: task, warnings: &warnings)
        let rawScores = try await ensembleRawScores(for: survivors, task: task, warnings: &warnings)
        let candidates = survivors.enumerated().map { index, run in
            ProbeCandidate(
                candidateId: run.candidateId,
                deliverable: run.deliverable,
                rerankScore: reranks.flatMap { index < $0.count ? $0[index] : nil },
                systemOneScore: index < scores.count ? scores[index] : nil,
                rawScore: index < rawScores.count ? rawScores[index] : nil
            )
        }
        let outcome = ProbeSelectionCore.evaluate(candidates, config: config)
        if !outcome.needsTieBreaker, let winnerId = outcome.winnerId {
            return HarnessSelection(winnerId: winnerId, finalists: outcome.finalists, judged: false, judgeFallback: false)
        }
        let byId = Dictionary(runs.map { ($0.candidateId, $0) }, uniquingKeysWith: { first, _ in first })
        let tiedRuns = outcome.finalists.compactMap { byId[$0] }
        let finalists = tiedRuns.isEmpty ? ContrastiveSelector.finalists(runs) : tiedRuns
        return try await judgeFinalists(finalists, task: task, warnings: &warnings)
    }

    private func ensembleRerankScores(
        for runs: [HarnessRunView], task: HarnessTask, warnings: inout [String]
    ) async throws -> [Double]? {
        guard let reranker = selector.reranker, !runs.isEmpty else { return nil }
        do {
            return try await reranker.rerank(query: task.prompt, documents: runs.map(\.deliverable), yieldingTo: nil)
        } catch {
            if Self.isCancellation(error) { throw CancellationError() }
            warnings.append("ensemble rerank failed: \(error)")
            return nil
        }
    }

    private func ensembleSystemOneScores(
        for runs: [HarnessRunView], task: HarnessTask, warnings: inout [String]
    ) async throws -> [Double?] {
        guard let decisions = selector.decisions else { return Array(repeating: nil, count: runs.count) }
        let levels = ["poor", "fair", "good", "excellent"]
        let question = SystemOneQuestion(
            type: .score,
            instructions: "Rate how accurately and completely this deliverable satisfies the task.",
            criteria: .levels(levels)
        )
        var scores: [Double?] = []
        scores.reserveCapacity(runs.count)
        for run in runs {
            let state = "<task>\n\(task.prompt)\n</task>\n\n<deliverable>\n\(run.deliverable)\n</deliverable>"
            let request = SystemOneRequest(state: state, questions: ["quality": question])
            do {
                let response = try await decisions.decide(request)
                scores.append(response.answers["quality"]?.score.map { $0 / Double(levels.count - 1) })
            } catch {
                if Self.isCancellation(error) { throw CancellationError() }
                warnings.append("ensemble systemone score failed: \(error)")
                scores.append(nil)
            }
        }
        return scores
    }

    private func ensembleRawScores(
        for runs: [HarnessRunView], task: HarnessTask, warnings: inout [String]
    ) async throws -> [Double?] {
        guard let rawScorer = selector.rawScorer else { return Array(repeating: nil, count: runs.count) }
        var scores: [Double?] = []
        scores.reserveCapacity(runs.count)
        for run in runs {
            let request = ScoreRequest(
                messages: [["role": "user", "content": task.prompt]],
                completion: [],
                topLogprobs: 1,
                completionText: run.deliverable
            )
            do {
                let report = try await rawScorer(request)
                scores.append(ProbeSelectionCore.normalizedRawScore(from: report))
            } catch {
                if Self.isCancellation(error) { throw CancellationError() }
                warnings.append("ensemble raw score failed: \(error)")
                scores.append(nil)
            }
        }
        return scores
    }
}
