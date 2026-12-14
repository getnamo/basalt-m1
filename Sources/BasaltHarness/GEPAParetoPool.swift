import BasaltCore
import Foundation

public struct GEPAParetoPool: Codable, Sendable, Equatable {
    public private(set) var candidates: [String: GEPACandidateRecord] = [:]
    public let paretoTaskIds: [String]
    public private(set) var bestScoreByTask: [String: Double] = [:]
    public private(set) var frontierIds: [String] = []

    public init(paretoTaskIds: [String]) {
        self.paretoTaskIds = paretoTaskIds
    }

    public mutating func admit(_ candidate: GEPACandidateRecord) {
        candidates[candidate.id] = candidate
        for taskId in paretoTaskIds {
            let s = candidate.scoresByTask[taskId] ?? 0
            bestScoreByTask[taskId] = max(bestScoreByTask[taskId] ?? 0, s)
        }
        recomputeFrontier()
    }

    public func frontierCandidates() -> [GEPACandidateRecord] {
        frontierIds.compactMap { candidates[$0] }
    }

    public func specialistFrequency(for candidateId: String) -> Int {
        guard let rec = candidates[candidateId] else { return 0 }
        var wins = 0
        for taskId in paretoTaskIds {
            let best = bestScoreByTask[taskId] ?? 0
            if (rec.scoresByTask[taskId] ?? 0) + 1e-9 >= best {
                wins += 1
            }
        }
        return wins
    }

    public func sampleParent(using rng: inout SplitMix64) -> GEPACandidateRecord? {
        let pool = frontierCandidates()
        guard !pool.isEmpty else { return nil }
        let weights = pool.map { max(1, specialistFrequency(for: $0.id)) }
        let total = weights.reduce(0, +)
        guard total > 0 else { return pool[0] }
        let target = Int(rng.next() % UInt64(total))
        var running = 0
        for (idx, w) in weights.enumerated() {
            running += w
            if target < running { return pool[idx] }
        }
        return pool.last
    }

    public func selectMergePair(using rng: inout SplitMix64) -> (GEPACandidateRecord, GEPACandidateRecord)? {
        let pool = frontierCandidates()
        guard pool.count >= 2 else { return nil }
        var pairs: [(GEPACandidateRecord, GEPACandidateRecord)] = []
        for i in 0 ..< pool.count {
            for j in (i + 1) ..< pool.count {
                let firstWins = specialistTaskSet(for: pool[i].id)
                let secondWins = specialistTaskSet(for: pool[j].id)
                if !firstWins.symmetricDifference(secondWins).isEmpty || pool[i].delta != pool[j].delta {
                    pairs.append((pool[i], pool[j]))
                }
            }
        }
        guard !pairs.isEmpty else { return nil }
        let idx = Int(rng.next() % UInt64(pairs.count))
        return pairs[idx]
    }

    private func specialistTaskSet(for candidateId: String) -> Set<String> {
        guard let rec = candidates[candidateId] else { return [] }
        var out: Set<String> = []
        for taskId in paretoTaskIds {
            let best = bestScoreByTask[taskId] ?? 0
            if (rec.scoresByTask[taskId] ?? 0) + 1e-9 >= best {
                out.insert(taskId)
            }
        }
        return out
    }

    private mutating func recomputeFrontier() {
        let all = candidates.values.sorted {
            if abs($0.meanScore - $1.meanScore) > 1e-9 { return $0.meanScore > $1.meanScore }
            if $0.totalTokens != $1.totalTokens { return $0.totalTokens < $1.totalTokens }
            return $0.id < $1.id
        }
        var kept: [String] = []
        for cand in all {
            let dominated = all.contains { other in
                other.id != cand.id && dominates(other, cand)
            }
            if !dominated {
                kept.append(cand.id)
            }
        }
        frontierIds = kept
    }

    private func dominates(_ a: GEPACandidateRecord, _ b: GEPACandidateRecord) -> Bool {
        let tieEps = 1e-12
        var strictlyBetter = false
        for taskId in paretoTaskIds {
            let sa = a.scoresByTask[taskId] ?? 0
            let sb = b.scoresByTask[taskId] ?? 0
            if sa + tieEps < sb { return false }
            if sa > sb + tieEps { strictlyBetter = true }
        }
        if strictlyBetter { return true }
        if a.totalTokens != b.totalTokens { return a.totalTokens < b.totalTokens }
        if a.generation != b.generation { return a.generation < b.generation }
        return a.id < b.id
    }
}

public enum GEPAParetoScorer {
    public static func scoreResponse(
        _ response: GenerationResponse,
        task: GEPATask,
        split: GEPATaskSplit,
        candidateId: String,
        maxExecutionTokens: Int
    ) -> (trace: GEPAInstanceTrace, deliverable: String) {
        let runView = HarnessRunView(candidateId: candidateId, response: response, task: task.asHarnessTask())
        let lower = runView.deliverable.lowercased()
        let forbiddenHit = task.forbiddenTerms.first { lower.contains($0.lowercased()) }
        let jsonEval = evaluateJSON(deliverable: runView.deliverable, task: task)
        let exact = matchesExpected(deliverable: runView.deliverable, expected: task.expected)
        let conforms = runView.conforms && jsonEval.keysSatisfied && forbiddenHit == nil
        var score = 0.0
        if runView.delivered { score += 0.25 }
        if conforms { score += 0.25 }
        if runView.loopFree { score += 0.15 }
        if exact {
            score += 0.30
        } else if conforms && !task.expectsJSON && task.requiredJSONKeys.isEmpty && task.expected == nil {
            score += 0.25
        } else if jsonEval.ratio > 0 {
            score += 0.25 * jsonEval.ratio
        }
        let budgetRatio = max(0.0, 1.0 - Double(response.completionTokens) / Double(max(64, maxExecutionTokens)))
        if conforms { score += 0.05 * budgetRatio }
        if forbiddenHit != nil { score = min(score, 0.2) }
        let clamped = max(0.0, min(1.0, score))
        let summary = buildFailureSummary(runView: runView, task: task, forbiddenHit: forbiddenHit, jsonMissing: !jsonEval.keysSatisfied)
        let trace = GEPAInstanceTrace(
            taskId: task.id,
            split: split,
            delivered: runView.delivered,
            conforms: conforms,
            loopFree: runView.loopFree,
            exactMatch: exact,
            score: clamped,
            completionTokens: response.completionTokens,
            errorSummary: summary
        )
        return (trace, runView.deliverable)
    }

    public static func sanitizeFailureTrace(_ raw: String, maxChars: Int = 220) -> String {
        var text = HarnessText.withoutThinking(raw)
        text = text.replacingOccurrences(of: #"(?s)<thought>.*?</thought>"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(of: #"sk-[A-Za-z0-9_-]{8,}"#, with: "[redacted]", options: .regularExpression)
        while let forbidden = HarnessLeakGuard.forbiddenToken(in: text) {
            text = text.replacingOccurrences(of: forbidden, with: "[redacted]", options: [.caseInsensitive])
        }
        let collapsed = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if collapsed.count <= maxChars { return collapsed }
        return String(collapsed.prefix(maxChars))
    }

    private static func evaluateJSON(deliverable: String, task: GEPATask) -> (keysSatisfied: Bool, ratio: Double) {
        guard task.expectsJSON || !task.requiredJSONKeys.isEmpty else {
            return (true, 0)
        }
        guard let obj = HarnessText.jsonObject(in: deliverable) else {
            return (false, 0)
        }
        if task.requiredJSONKeys.isEmpty { return (true, 1.0) }
        let matched = task.requiredJSONKeys.filter { obj[$0] != nil }.count
        let ratio = Double(matched) / Double(task.requiredJSONKeys.count)
        return (matched == task.requiredJSONKeys.count, ratio)
    }

    private static func matchesExpected(deliverable: String, expected: String?) -> Bool {
        guard let expected else { return false }
        let cleanExp = expected.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !cleanExp.isEmpty else { return false }
        let cleanOut = deliverable.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return cleanOut == cleanExp || cleanOut.contains(cleanExp)
    }

    private static func buildFailureSummary(
        runView: HarnessRunView,
        task: GEPATask,
        forbiddenHit: String?,
        jsonMissing: Bool
    ) -> String {
        var reasons: [String] = []
        if !runView.delivered { reasons.append("empty-or-truncated") }
        if !runView.loopFree { reasons.append("repeated-line-loop") }
        if jsonMissing { reasons.append("missing-json-or-keys") }
        if let forbiddenHit { reasons.append("forbidden-term(\(forbiddenHit))") }
        if !task.requiredTerms.isEmpty {
            let lower = runView.deliverable.lowercased()
            let missing = task.requiredTerms.filter { !lower.contains($0.lowercased()) }
            if !missing.isEmpty { reasons.append("missing-terms(\(missing.joined(separator: ",")))") }
        }
        if task.expected != nil && !matchesExpected(deliverable: runView.deliverable, expected: task.expected) {
            reasons.append("answer-mismatch")
        }
        let preview = sanitizeFailureTrace(runView.deliverable, maxChars: 120)
        if reasons.isEmpty { return "ok" }
        return sanitizeFailureTrace("\(reasons.joined(separator: "; ")) output=\(preview)")
    }
}
