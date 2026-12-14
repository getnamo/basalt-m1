import CryptoKit
import Foundation

public enum EvolveTurnOutcome: String, Sendable, Codable, Equatable, CaseIterable {
    case ok
    case candidateFailed = "candidate_failed"
    case targetFailed = "target_failed"
}

public struct EvolveCampaignTurn: Sendable, Codable, Equatable {
    public var caseID: String
    public var candidateID: String
    public var prompt: String
    public var response: String
    public var score: Double
    public var outcome: EvolveTurnOutcome
    public var split: String?

    public init(
        caseID: String,
        candidateID: String,
        prompt: String,
        response: String,
        score: Double,
        outcome: EvolveTurnOutcome
    ) {
        self.caseID = caseID
        self.candidateID = candidateID
        self.prompt = prompt
        self.response = response
        self.score = score
        self.outcome = outcome
        self.split = nil
    }

    enum CodingKeys: String, CodingKey {
        case caseID = "case_id"
        case candidateID = "candidate_id"
        case prompt
        case response
        case score
        case outcome
        case split
    }
}

public struct EvolvePairExtractionPolicy: Sendable, Codable, Equatable {
    public var minScoreGap: Double = 0.0
    public var minPairs: Int = 1
    public var maxPairsPerCase: Int = 1
    public var forbiddenCaseIDs: Set<String> = []
    public var allowedCaseIDs: Set<String>?
    public var allowCandidateFailedAsRejected: Bool = true

    public init(
        minScoreGap: Double = 0.0,
        minPairs: Int = 1,
        maxPairsPerCase: Int = 1,
        forbiddenCaseIDs: Set<String> = [],
        allowedCaseIDs: Set<String>? = nil,
        allowCandidateFailedAsRejected: Bool = true
    ) {
        self.minScoreGap = minScoreGap
        self.minPairs = minPairs
        self.maxPairsPerCase = maxPairsPerCase
        self.forbiddenCaseIDs = forbiddenCaseIDs
        self.allowedCaseIDs = allowedCaseIDs
        self.allowCandidateFailedAsRejected = allowCandidateFailedAsRejected
    }

    public func validate() throws(BasaltError) {
        guard minScoreGap.isFinite, minScoreGap >= 0 else {
            throw .invalidRequestStructure(details: "evolve pairs: minScoreGap must be finite and non-negative")
        }
        guard minPairs >= 0 else {
            throw .invalidRequestStructure(details: "evolve pairs: minPairs must be non-negative")
        }
        guard maxPairsPerCase >= 1 else {
            throw .invalidRequestStructure(details: "evolve pairs: maxPairsPerCase must be at least 1")
        }
    }
}

public struct EvolveExtractedPair: Sendable, Codable, Equatable {
    public struct Attribution: Sendable, Equatable {
        public var chosenScore: Double
        public var rejectedScore: Double
        public var winnerCandidateID: String
        public var loserCandidateID: String

        public static let empty = Attribution(
            chosenScore: 1.0,
            rejectedScore: 0.0,
            winnerCandidateID: "",
            loserCandidateID: ""
        )

        public init(
            chosenScore: Double,
            rejectedScore: Double,
            winnerCandidateID: String,
            loserCandidateID: String
        ) {
            self.chosenScore = chosenScore
            self.rejectedScore = rejectedScore
            self.winnerCandidateID = winnerCandidateID
            self.loserCandidateID = loserCandidateID
        }
    }

    public var caseID: String
    public var prompt: String
    public var chosen: String
    public var rejected: String
    public var chosenScore: Double
    public var rejectedScore: Double
    public var winnerCandidateID: String
    public var loserCandidateID: String

    public init(
        caseID: String,
        prompt: String,
        chosen: String,
        rejected: String,
        attribution: Attribution = .empty
    ) {
        self.caseID = caseID
        self.prompt = prompt
        self.chosen = chosen
        self.rejected = rejected
        self.chosenScore = attribution.chosenScore
        self.rejectedScore = attribution.rejectedScore
        self.winnerCandidateID = attribution.winnerCandidateID
        self.loserCandidateID = attribution.loserCandidateID
    }

    public var preferencePair: PreferencePair {
        PreferencePair(prompt: prompt, chosen: chosen, rejected: rejected)
    }

    public var adpoPair: ADPOPair {
        ADPOPair(prompt: prompt, chosen: chosen, rejected: rejected)
    }
}

public struct EvolvePairExtractionSummary: Sendable, Codable, Equatable {
    public var pairs: [EvolveExtractedPair]
    public var skippedTargetFailed: Int
    public var skippedEmptyOrInvalid: Int
    public var skippedDuplicate: Int
    public var casesConsidered: Int

    public init(
        pairs: [EvolveExtractedPair],
        skippedTargetFailed: Int,
        skippedEmptyOrInvalid: Int,
        skippedDuplicate: Int,
        casesConsidered: Int
    ) {
        self.pairs = pairs
        self.skippedTargetFailed = skippedTargetFailed
        self.skippedEmptyOrInvalid = skippedEmptyOrInvalid
        self.skippedDuplicate = skippedDuplicate
        self.casesConsidered = casesConsidered
    }
}

public enum EvolveCampaignPairExtractor {
    private struct PairKey: Hashable {
        let prompt: String
        let chosen: String
        let rejected: String
    }

    public static func loadJournal(from path: String) throws(BasaltError) -> [EvolveCampaignTurn] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let data = try QuantQualityReferenceIO.readRegularFile(at: url, label: "evolve journal")
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "evolve journal \(url.path) is not valid UTF-8")
        }
        return try parseJournal(jsonl: text, sourceName: url.lastPathComponent)
    }

    public static func parseJournal(jsonl: String, sourceName: String = "journal.jsonl") throws(BasaltError) -> [EvolveCampaignTurn] {
        let lines = jsonl.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        var turns: [EvolveCampaignTurn] = []
        turns.reserveCapacity(lines.count)
        for (index, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            turns.append(try parseLine(trimmed, lineNumber: index + 1, sourceName: sourceName))
        }
        guard !turns.isEmpty else {
            throw .invalidRequestStructure(details: "evolve journal \(sourceName) is empty")
        }
        return turns
    }

    public static func extract(
        turns: [EvolveCampaignTurn],
        policy: EvolvePairExtractionPolicy = EvolvePairExtractionPolicy()
    ) throws(BasaltError) -> EvolvePairExtractionSummary {
        try policy.validate()
        for turn in turns {
            try verifyTrainIsolation(turn: turn, policy: policy)
        }
        var skippedTargetFailed = 0
        var skippedEmptyOrInvalid = 0
        var grouped: [String: [EvolveCampaignTurn]] = [:]
        for turn in turns {
            if turn.outcome == .targetFailed {
                skippedTargetFailed += 1
                continue
            }
            guard isUsableTurn(turn, allowCandidateFailed: policy.allowCandidateFailedAsRejected) else {
                skippedEmptyOrInvalid += 1
                continue
            }
            grouped[turn.caseID, default: []].append(turn)
        }
        var pairs: [EvolveExtractedPair] = []
        var seen: Set<PairKey> = []
        var skippedDuplicate = 0
        for caseID in grouped.keys.sorted() {
            let candidates = buildPairsForCase(grouped[caseID] ?? [], policy: policy)
            for pair in candidates {
                let key = PairKey(
                    prompt: normalized(pair.prompt),
                    chosen: normalized(pair.chosen),
                    rejected: normalized(pair.rejected)
                )
                if seen.insert(key).inserted {
                    pairs.append(pair)
                } else {
                    skippedDuplicate += 1
                }
            }
        }
        guard pairs.count >= policy.minPairs else {
            throw .invalidRequestStructure(
                details: "evolve pairs: extracted \(pairs.count) pairs, fewer than required minimum \(policy.minPairs)"
            )
        }
        return EvolvePairExtractionSummary(
            pairs: pairs,
            skippedTargetFailed: skippedTargetFailed,
            skippedEmptyOrInvalid: skippedEmptyOrInvalid,
            skippedDuplicate: skippedDuplicate,
            casesConsidered: grouped.count
        )
    }

    public static func encodePairsJSONL(_ pairs: [EvolveExtractedPair]) throws(BasaltError) -> Data {
        guard !pairs.isEmpty else {
            throw .invalidRequestStructure(details: "evolve pairs: cannot export empty pair set")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var output = Data()
        for pair in pairs {
            try validateExportablePair(pair)
            do {
                output.append(try encoder.encode(pair.adpoPair))
                output.append(0x0A)
            } catch {
                throw .inferenceError("evolve pairs: failed to encode pair JSONL: \(error.localizedDescription)")
            }
        }
        return output
    }

    @discardableResult
    public static func writePairsJSONL(_ pairs: [EvolveExtractedPair], to url: URL) throws(BasaltError) -> String {
        let data = try encodePairsJSONL(pairs)
        try QuantQualityReferenceIO.writeOwnerOnly(data, to: url)
        return sha256Hex(data)
    }

    public static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

extension EvolveCampaignPairExtractor {
    private static func parseLine(_ line: String, lineNumber: Int, sourceName: String) throws(BasaltError) -> EvolveCampaignTurn {
        guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) is not a JSON object")
        }
        guard let caseID = firstNonEmptyString(object, keys: ["case_id", "caseId"]) else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) is missing case_id")
        }
        guard let candidateID = firstNonEmptyString(object, keys: ["candidate_id", "candidateId"]) else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) is missing candidate_id")
        }
        guard let prompt = firstString(object, keys: ["prompt", "input"]) else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) is missing prompt")
        }
        let response = firstString(object, keys: ["response", "output", "text"]) ?? ""
        guard let rawOutcome = firstNonEmptyString(object, keys: ["outcome"]),
              let outcome = EvolveTurnOutcome(rawValue: rawOutcome) else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) has invalid outcome")
        }
        guard let score = extractFiniteDouble(object["score"]) else {
            throw .invalidRequestStructure(details: "evolve journal: line \(lineNumber) of \(sourceName) has missing or non-finite score")
        }
        let split = firstNonEmptyString(object, keys: ["split"])
        var turn = EvolveCampaignTurn(
            caseID: caseID,
            candidateID: candidateID,
            prompt: prompt,
            response: response,
            score: score,
            outcome: outcome
        )
        turn.split = split
        return turn
    }

    private static func verifyTrainIsolation(turn: EvolveCampaignTurn, policy: EvolvePairExtractionPolicy) throws(BasaltError) {
        let caseID = normalized(turn.caseID)
        guard !caseID.isEmpty else {
            throw .invalidRequestStructure(details: "evolve pairs: refused empty case_id")
        }
        if let split = turn.split?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           split == "holdout" || split == "anchor" {
            throw .invalidRequestStructure(details: "evolve pairs: refused protected \(split) case_id '\(caseID)'")
        }
        if policy.forbiddenCaseIDs.contains(where: { normalized($0) == caseID }) {
            throw .invalidRequestStructure(details: "evolve pairs: refused holdout or anchor case_id '\(caseID)'")
        }
        if let allowed = policy.allowedCaseIDs, !allowed.contains(where: { normalized($0) == caseID }) {
            throw .invalidRequestStructure(details: "evolve pairs: case_id '\(caseID)' is outside the allowed train split")
        }
    }

    private static func isUsableTurn(_ turn: EvolveCampaignTurn, allowCandidateFailed: Bool) -> Bool {
        guard turn.score.isFinite else { return false }
        guard !normalized(turn.prompt).isEmpty, !normalized(turn.response).isEmpty else { return false }
        switch turn.outcome {
        case .ok:
            return true
        case .candidateFailed:
            return allowCandidateFailed
        case .targetFailed:
            return false
        }
    }

    private static func buildPairsForCase(
        _ turns: [EvolveCampaignTurn],
        policy: EvolvePairExtractionPolicy
    ) -> [EvolveExtractedPair] {
        let sorted = turns.sorted { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.candidateID != rhs.candidateID { return lhs.candidateID < rhs.candidateID }
            return lhs.response < rhs.response
        }
        let winners = sorted.filter { $0.outcome == .ok }
        guard !winners.isEmpty else { return [] }
        let losers = Array(sorted.reversed())
        var extracted: [EvolveExtractedPair] = []
        var usedLosers: Set<Int> = []
        for winner in winners {
            guard extracted.count < policy.maxPairsPerCase else { break }
            let winnerNorm = normalized(winner.response)
            for (loserIdx, loser) in losers.enumerated() where !usedLosers.contains(loserIdx) {
                guard winner.score > loser.score, winner.score - loser.score > policy.minScoreGap else { continue }
                guard winner.response != loser.response, winnerNorm != normalized(loser.response) else { continue }
                usedLosers.insert(loserIdx)
                extracted.append(
                    EvolveExtractedPair(
                        caseID: winner.caseID,
                        prompt: winner.prompt,
                        chosen: winner.response,
                        rejected: loser.response,
                        attribution: EvolveExtractedPair.Attribution(
                            chosenScore: winner.score,
                            rejectedScore: loser.score,
                            winnerCandidateID: winner.candidateID,
                            loserCandidateID: loser.candidateID
                        )
                    )
                )
                break
            }
        }
        return extracted
    }

    private static func validateExportablePair(_ pair: EvolveExtractedPair) throws(BasaltError) {
        guard !normalized(pair.prompt).isEmpty, !normalized(pair.chosen).isEmpty, !normalized(pair.rejected).isEmpty else {
            throw .invalidRequestStructure(details: "evolve pairs: pair for case '\(pair.caseID)' has empty prompt, chosen, or rejected")
        }
        guard pair.chosen != pair.rejected, normalized(pair.chosen) != normalized(pair.rejected) else {
            throw .invalidRequestStructure(details: "evolve pairs: pair for case '\(pair.caseID)' has identical chosen and rejected")
        }
    }

    private static func firstString(_ object: [String: Any], keys: [String]) -> String? {
        for key in keys {
            if let value = object[key] as? String {
                return value
            }
        }
        return nil
    }

    private static func firstNonEmptyString(_ object: [String: Any], keys: [String]) -> String? {
        for key in keys {
            if let value = object[key] as? String {
                let trimmed = normalized(value)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }

    private static func extractFiniteDouble(_ raw: Any?) -> Double? {
        guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        let value = number.doubleValue
        return value.isFinite ? value : nil
    }

    private static func normalized(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
