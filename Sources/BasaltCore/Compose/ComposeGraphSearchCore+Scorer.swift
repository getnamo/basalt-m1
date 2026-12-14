import Foundation

public enum GraphSearchScorer {
    public static func evaluateTask(_ task: GraphSearchTask, response: GraphRunResponse) -> GraphTaskEvaluation {
        let deliverable = (response.output?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let outputReceipt = response.steps.first { $0.id == response.outputStep }
        let stepFailure = outputReceipt.flatMap { receipt -> String? in
            receipt.status == .ok ? nil : "output '\(receipt.id)' \(receipt.status.rawValue): \(receipt.error ?? "failed")"
        }
        let nonRecoveredFailures = response.steps.compactMap { stepFailureReason($0) }
        let delivered = !deliverable.isEmpty && !response.cancelled && stepFailure == nil
        let jsonCheck = checkJSON(deliverable: deliverable, output: response.output, task: task)
        let termCheck = checkTerms(deliverable: deliverable, task: task)
        let exact = matchesExpected(deliverable: deliverable, expected: task.expected)
        let conforms = delivered && jsonCheck.valid && termCheck.missing.isEmpty && termCheck.forbidden == nil
        let signals = TaskEvalSignals(
            cancelled: response.cancelled,
            cancelError: response.error,
            stepFailure: stepFailure,
            nonRecovered: nonRecoveredFailures,
            delivered: delivered,
            conforms: conforms,
            termRatio: termCheck.ratio,
            missingTerms: termCheck.missing,
            forbiddenTerm: termCheck.forbidden,
            jsonReason: jsonCheck.reason,
            exact: exact,
            hasExpected: task.expected != nil
        )
        var evaluation = GraphTaskEvaluation(
            taskId: task.id,
            score: computeScore(signals),
            succeeded: delivered && nonRecoveredFailures.isEmpty,
            conforms: conforms,
            failureReasons: collectFailureReasons(signals)
        )
        evaluation.tokens = response.steps.reduce(0) { $0 + $1.tokens }
        evaluation.ms = response.ms
        evaluation.cost = response.steps.compactMap(\.cost).reduce(0.0) { $0 + ($1.isFinite ? max(0.0, $1) : 0.0) }
        evaluation.modelCalls = response.steps.reduce(0) { $0 + $1.modelCalls }
        return evaluation
    }

    public static func aggregate(_ evaluations: [GraphTaskEvaluation], weights: [String: Double] = [:]) -> GraphMultiTaskScore {
        guard !evaluations.isEmpty else {
            var empty = GraphMultiTaskScore(meanScore: 0, passRate: 0)
            empty.failureReasons = ["no evaluations"]
            return empty
        }
        var weightedSum = 0.0
        var totalWeight = 0.0
        var passed = 0
        var reasons: [String] = []
        var seenReasons: Set<String> = []
        for eval in evaluations {
            let rawWeight = weights[eval.taskId] ?? 1.0
            let w = rawWeight.isFinite ? max(0.0001, rawWeight) : 1.0
            let safeScore = eval.score.isFinite ? eval.score : 0.0
            weightedSum += safeScore * w
            totalWeight += w
            if eval.succeeded && eval.conforms { passed += 1 }
            for r in eval.failureReasons where seenReasons.insert("\(eval.taskId): \(r)").inserted {
                reasons.append("\(eval.taskId): \(r)")
            }
        }
        var score = GraphMultiTaskScore(
            meanScore: weightedSum / totalWeight,
            passRate: Double(passed) / Double(evaluations.count),
            totalTokens: evaluations.reduce(0) { $0 + $1.tokens },
            totalMs: evaluations.reduce(0) { $0 + $1.ms },
            totalCost: evaluations.reduce(0.0) { $0 + ($1.cost.isFinite ? max(0.0, $1.cost) : 0.0) }
        )
        score.totalModelCalls = evaluations.reduce(0) { $0 + $1.modelCalls }
        score.taskEvaluations = evaluations
        score.failureReasons = reasons
        return score
    }

    public static func isBetter(_ lhs: GraphMultiTaskScore, than rhs: GraphMultiTaskScore, epsilon: Double = 1e-6) -> Bool {
        let eps = epsilon.isFinite ? max(0.0, epsilon) : 0.0
        if eps > 0 {
            return beatsThreshold(lhs, over: rhs, epsilon: eps)
        }
        return compareExact(lhs, rhs) > 0
    }

    public static func beatsThreshold(_ lhs: GraphMultiTaskScore, over rhs: GraphMultiTaskScore, epsilon: Double = 1e-6) -> Bool {
        let eps = epsilon.isFinite ? max(0.0, epsilon) : 0.0
        if let decided = compareMetric(lhs.meanScore, rhs.meanScore, epsilon: eps) { return decided }
        if let decided = compareMetric(lhs.passRate, rhs.passRate, epsilon: eps) { return decided }
        return compareTieBreakers(lhs, rhs)
    }

    public static func compareExact(_ lhs: GraphMultiTaskScore, _ rhs: GraphMultiTaskScore) -> Int {
        let meanCmp = compareFinite(lhs.meanScore, rhs.meanScore, higherIsBetter: true)
        if meanCmp != 0 { return meanCmp }
        let passCmp = compareFinite(lhs.passRate, rhs.passRate, higherIsBetter: true)
        if passCmp != 0 { return passCmp }
        let costCmp = compareFinite(lhs.totalCost, rhs.totalCost, higherIsBetter: false)
        if costCmp != 0 { return costCmp }
        if lhs.totalTokens != rhs.totalTokens { return lhs.totalTokens < rhs.totalTokens ? 1 : -1 }
        if lhs.totalMs != rhs.totalMs { return lhs.totalMs < rhs.totalMs ? 1 : -1 }
        return 0
    }
}

private extension GraphSearchScorer {
    static func compareMetric(_ lhs: Double, _ rhs: Double, epsilon: Double) -> Bool? {
        guard lhs.isFinite else { return false }
        guard rhs.isFinite else { return true }
        if lhs > rhs + epsilon { return true }
        if lhs < rhs { return false }
        return nil
    }

    static func compareTieBreakers(_ lhs: GraphMultiTaskScore, _ rhs: GraphMultiTaskScore) -> Bool {
        guard lhs.totalCost.isFinite else { return false }
        guard rhs.totalCost.isFinite else { return true }
        if lhs.totalCost < rhs.totalCost - 1e-9 { return true }
        if lhs.totalCost > rhs.totalCost { return false }
        if lhs.totalTokens != rhs.totalTokens { return lhs.totalTokens < rhs.totalTokens }
        return lhs.totalMs < rhs.totalMs
    }

    static func compareFinite(_ lhs: Double, _ rhs: Double, higherIsBetter: Bool) -> Int {
        if lhs.isFinite != rhs.isFinite { return lhs.isFinite ? 1 : -1 }
        if !lhs.isFinite { return 0 }
        if lhs == rhs { return 0 }
        return higherIsBetter ? (lhs > rhs ? 1 : -1) : (lhs < rhs ? 1 : -1)
    }
    struct TaskEvalSignals {
        let cancelled: Bool
        let cancelError: String?
        let stepFailure: String?
        let nonRecovered: [String]
        let delivered: Bool
        let conforms: Bool
        let termRatio: Double
        let missingTerms: [String]
        let forbiddenTerm: String?
        let jsonReason: String?
        let exact: Bool
        let hasExpected: Bool
    }

    static func stepFailureReason(_ receipt: GraphStepReceipt) -> String? {
        switch receipt.status {
        case .ok, .skipped: return nil
        case .failed, .timeout, .cancelled:
            return "step '\(receipt.id)' \(receipt.status.rawValue)\(receipt.error.map { ": \($0)" } ?? "")"
        }
    }

    static func checkJSON(deliverable: String, output: GraphStepOutput?, task: GraphSearchTask) -> (valid: Bool, reason: String?) {
        guard task.expectsJSON || !task.requiredJSONKeys.isEmpty else { return (true, nil) }
        let object: [String: Any]?
        if let json = output?.json, let dict = json.jsonObject as? [String: Any] {
            object = dict
        } else if let data = deliverable.data(using: .utf8),
                  let parsed = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        {
            object = parsed
        } else {
            object = nil
        }
        guard let object else { return (false, "invalid-json") }
        let missing = task.requiredJSONKeys.filter { object[$0] == nil }
        if !missing.isEmpty {
            return (false, "missing-json-keys(\(missing.joined(separator: ",")))")
        }
        return (true, nil)
    }

    static func checkTerms(deliverable: String, task: GraphSearchTask) -> (missing: [String], forbidden: String?, ratio: Double) {
        let lower = deliverable.lowercased()
        let missing = task.requiredTerms.filter { !lower.contains($0.lowercased()) }
        let forbidden = task.forbiddenTerms.first { lower.contains($0.lowercased()) }
        let ratio = task.requiredTerms.isEmpty
            ? 1.0
            : Double(task.requiredTerms.count - missing.count) / Double(task.requiredTerms.count)
        return (missing, forbidden, ratio)
    }

    static func matchesExpected(deliverable: String, expected: String?) -> Bool {
        guard let expected else { return false }
        let cleanExpected = expected.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !cleanExpected.isEmpty else { return false }
        let cleanOut = deliverable.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return cleanOut == cleanExpected || cleanOut.contains(cleanExpected)
    }

    static func computeScore(_ s: TaskEvalSignals) -> Double {
        var score = 0.0
        if s.delivered { score += 0.25 }
        if s.conforms {
            score += 0.375
        } else if s.delivered {
            score += 0.125 * s.termRatio
        }
        if s.hasExpected {
            if s.exact { score += 0.25 }
        } else if s.conforms {
            score += 0.25
        }
        if !s.cancelled && s.nonRecovered.isEmpty { score += 0.125 }
        if s.forbiddenTerm != nil { score = min(score, 0.2) }
        return max(0.0, min(1.0, score))
    }

    static func collectFailureReasons(_ s: TaskEvalSignals) -> [String] {
        var reasons: [String] = []
        if s.cancelled { reasons.append("cancelled: \(s.cancelError ?? "run cancelled")") }
        if let stepFailure = s.stepFailure { reasons.append(stepFailure) }
        for r in s.nonRecovered where !reasons.contains(r) { reasons.append(r) }
        if !s.delivered && s.stepFailure == nil && !s.cancelled { reasons.append("empty-output") }
        if let jsonReason = s.jsonReason { reasons.append(jsonReason) }
        if let forbidden = s.forbiddenTerm { reasons.append("forbidden-term(\(forbidden))") }
        if !s.missingTerms.isEmpty { reasons.append("missing-terms(\(s.missingTerms.joined(separator: ",")))") }
        if s.hasExpected && !s.exact { reasons.append("answer-mismatch") }
        return reasons
    }
}
