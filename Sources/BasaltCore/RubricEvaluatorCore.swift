import Foundation
import Synchronization

public typealias RubricSyncJudge = @Sendable (RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?
public typealias RubricAsyncJudge = @Sendable (RLVRTask, String, RubricCriterion) async -> RubricJudgeLogits?

public struct RubricCriterionResult: Sendable, Equatable, Codable {
    public var id: String
    public var kind: RubricCriterionKind
    public var weight: Double
    public var score: Double
    public var weightedScore: Double
    public var passed: Bool
    public var detail: String

    public init(
        id: String,
        kind: RubricCriterionKind,
        weight: Double,
        score: Double,
        detail: String
    ) {
        self.id = id
        self.kind = kind
        self.weight = weight
        self.score = score
        self.weightedScore = weight * score
        self.passed = score >= 0.5
        self.detail = detail
    }
}

public struct RubricEvaluationResult: Sendable, Equatable, Codable {
    public var rlvrScore: RLVRScore
    public var normalizedScore: Double
    public var criteria: [RubricCriterionResult]

    public init(rlvrScore: RLVRScore, normalizedScore: Double, criteria: [RubricCriterionResult]) {
        self.rlvrScore = rlvrScore
        self.normalizedScore = normalizedScore
        self.criteria = criteria
    }
}

public struct RubricEvaluator: RLVRVerifier, Sendable {
    public static let maxRegexPatternLength = 512
    public static let maxRegexInputLength = 64_000

    public let rubric: RubricDefinition
    public let formatWeight: Float
    public let codeDriver: any ContainerRuntimeDriving
    public let allowCodeSandbox: Bool
    public let syncJudge: RubricSyncJudge?
    public let asyncJudge: RubricAsyncJudge?

    public init(
        rubric: RubricDefinition,
        formatWeight: Float = 0.0,
        codeDriver: any ContainerRuntimeDriving = ContainerRuntimeDriver(),
        allowCodeSandbox: Bool = false,
        syncJudge: RubricSyncJudge? = nil,
        asyncJudge: RubricAsyncJudge? = nil
    ) {
        self.rubric = rubric
        self.formatWeight = max(0, formatWeight)
        self.codeDriver = codeDriver
        self.allowCodeSandbox = allowCodeSandbox
        self.syncJudge = syncJudge
        self.asyncJudge = asyncJudge
    }

    public static func calibratedYesProbability(yesLogit: Double, noLogit: Double) -> Double {
        guard !yesLogit.isNaN, !noLogit.isNaN else { return 0.0 }
        if !yesLogit.isFinite || !noLogit.isFinite {
            if yesLogit == noLogit {
                return yesLogit > 0 ? 0.5 : 0.0
            }
            if yesLogit == .infinity || noLogit == -.infinity { return 1.0 }
            return 0.0
        }
        let diff = yesLogit - noLogit
        if diff == 0 { return 0.5 }
        let prob: Double
        if diff > 0 {
            prob = 1.0 / (1.0 + exp(-diff))
        } else {
            let e = exp(diff)
            prob = e / (1.0 + e)
        }
        return min(1.0, max(0.0, prob))
    }

    public func score(task: RLVRTask, response: String) async -> RLVRScore {
        await evaluate(task: task, response: response).rlvrScore
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        evaluateSync(task: task, response: response).rlvrScore
    }

    public func scoreSync(
        task: RLVRTask,
        response: String,
        judgeOverride: ((RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?)?
    ) -> RLVRScore {
        evaluateSync(task: task, response: response, judgeOverride: judgeOverride).rlvrScore
    }

    public func evaluate(task: RLVRTask, response: String) async -> RubricEvaluationResult {
        var results: [RubricCriterionResult] = []
        results.reserveCapacity(rubric.criteria.count)
        for criterion in rubric.criteria {
            let evaluated = await evaluateCriterion(criterion, task: task, response: response)
            results.append(evaluated)
        }
        return composeResult(from: results, response: response)
    }

    public func evaluateSync(
        task: RLVRTask,
        response: String,
        judgeOverride: ((RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?)? = nil
    ) -> RubricEvaluationResult {
        var results: [RubricCriterionResult] = []
        results.reserveCapacity(rubric.criteria.count)
        for criterion in rubric.criteria {
            results.append(evaluateCriterionSync(criterion, task: task, response: response, judgeOverride: judgeOverride))
        }
        return composeResult(from: results, response: response)
    }

    private func composeResult(from results: [RubricCriterionResult], response: String) -> RubricEvaluationResult {
        var totalWeighted = 0.0
        var channels: [RLVRRewardChannel] = []
        channels.reserveCapacity(results.count + 1)
        for item in results {
            totalWeighted += item.weightedScore
            let floatWeight = Float(item.weight)
            channels.append(RLVRRewardChannel(name: item.id, value: Float(item.score), weight: floatWeight.isFinite ? floatWeight : 0))
        }
        let fmtBonus: Float = if formatWeight > 0, !results.contains(where: { $0.id == "format" }) {
            FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        } else {
            0
        }
        let totalWeight = rubric.totalWeight
        let normalized = totalWeight > 0 && totalWeight.isFinite ? min(1.0, max(0.0, totalWeighted / totalWeight)) : 0.0
        let passed = totalWeight > 0 && totalWeight.isFinite && normalized >= rubric.passThreshold
        let rawScalar = Float(totalWeighted) + fmtBonus
        let rlvr = RLVRScore(scalar: rawScalar.isFinite ? rawScalar : 0, channels: channels, passed: passed)
        return RubricEvaluationResult(rlvrScore: rlvr, normalizedScore: normalized, criteria: results)
    }
}

extension RubricEvaluator {
    private func evaluateCriterion(
        _ criterion: RubricCriterion,
        task: RLVRTask,
        response: String
    ) async -> RubricCriterionResult {
        switch criterion.spec {
        case .code(let image, let timeoutSeconds, let tests):
            guard allowCodeSandbox else {
                return buildResult(criterion, score: 0.0, detail: "code sandbox execution denied (allowCodeSandbox is false)")
            }
            let effectiveTests = (tests?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false) ? (tests ?? "") : task.answer
            guard !effectiveTests.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return buildResult(criterion, score: 0.0, detail: "code sandbox failed: test harness is empty")
            }
            do throws(BasaltError) {
                _ = try CodeSandboxRLVRVerifier.resolveImage(task: task, pinnedImage: image)
            } catch {
                return buildResult(criterion, score: 0.0, detail: "code sandbox failed: \(error.localizedDescription)")
            }
            let verifier = CodeSandboxRLVRVerifier(driver: codeDriver, defaultImage: image, defaultTimeoutSeconds: timeoutSeconds)
            let taskForCode = RLVRTask(prompt: task.prompt, answer: effectiveTests, metadata: task.metadata)
            let codeScore = await verifier.score(task: taskForCode, response: response)
            let score = codeScore.passed ? 1.0 : 0.0
            return buildResult(criterion, score: score, detail: codeScore.passed ? "sandbox passed" : "sandbox failed")
        case .llmJudge:
            let logits: RubricJudgeLogits? = if let asyncJudge {
                await asyncJudge(task, response, criterion)
            } else {
                syncJudge?(task, response, criterion)
            }
            return scoreJudgeLogits(criterion, logits: logits)
        default:
            return evaluateCriterionSync(criterion, task: task, response: response)
        }
    }

    private func evaluateCriterionSync(
        _ criterion: RubricCriterion,
        task: RLVRTask,
        response: String,
        judgeOverride: ((RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?)? = nil
    ) -> RubricCriterionResult {
        switch criterion.spec {
        case .regex, .jsonSchema, .containsAll, .forbids, .lengthRange:
            return evaluateTextCriterion(criterion, response: response)
        case .numericTolerance, .math:
            return evaluateNumericCriterion(criterion, task: task, response: response)
        case .code:
            return buildResult(criterion, score: 0.0, detail: "code sandbox requires async evaluation")
        case .llmJudge:
            let logits = judgeOverride?(task, response, criterion) ?? syncJudge?(task, response, criterion)
            return scoreJudgeLogits(criterion, logits: logits)
        }
    }

    private func evaluateTextCriterion(_ criterion: RubricCriterion, response: String) -> RubricCriterionResult {
        switch criterion.spec {
        case .regex(let pattern, let caseSensitive, let extractAnswer):
            let target = extractAnswer ? (FormatTagVerifier.extractAnswer(from: response) ?? response) : response
            let ok = Self.matchesRegex(target, pattern: pattern, caseSensitive: caseSensitive)
            return buildResult(criterion, score: ok ? 1.0 : 0.0, detail: ok ? "matched" : "no regex match")
        case .jsonSchema(let schema, _, let extractAnswer):
            let candidate = Self.extractJSONCandidate(from: response, extractAnswer: extractAnswer)
            let ok = RubricJSONSchemaValidator.matches(candidateJSON: candidate, schemaJSON: schema)
            return buildResult(criterion, score: ok ? 1.0 : 0.0, detail: ok ? "valid json schema" : "json schema mismatch")
        case .lengthRange(let minChars, let maxChars, let minWords, let maxWords):
            let ok = Self.matchesLengthRange(response, minChars: minChars, maxChars: maxChars, minWords: minWords, maxWords: maxWords)
            return buildResult(criterion, score: ok ? 1.0 : 0.0, detail: ok ? "within length bounds" : "outside length bounds")
        case .containsAll, .forbids:
            return evaluateTermFilter(criterion, response: response)
        default:
            return buildResult(criterion, score: 0.0, detail: "unsupported text criterion")
        }
    }

    private func evaluateTermFilter(_ criterion: RubricCriterion, response: String) -> RubricCriterionResult {
        switch criterion.spec {
        case .containsAll(let terms, let caseSensitive):
            let options: String.CompareOptions = caseSensitive ? [] : [.caseInsensitive]
            let missing = terms.filter { response.range(of: $0, options: options) == nil }
            return buildResult(criterion, score: missing.isEmpty ? 1.0 : 0.0, detail: missing.isEmpty ? "all terms present" : "missing: \(missing.joined(separator: ", "))")
        case .forbids(let terms, let caseSensitive):
            let options: String.CompareOptions = caseSensitive ? [] : [.caseInsensitive]
            let found = terms.filter { response.range(of: $0, options: options) != nil }
            return buildResult(criterion, score: found.isEmpty ? 1.0 : 0.0, detail: found.isEmpty ? "no forbidden terms" : "forbidden: \(found.joined(separator: ", "))")
        default:
            return buildResult(criterion, score: 0.0, detail: "unsupported term criterion")
        }
    }

    private func evaluateNumericCriterion(_ criterion: RubricCriterion, task: RLVRTask, response: String) -> RubricCriterionResult {
        switch criterion.spec {
        case .numericTolerance(let expected, let tolerance, let relative):
            let ok = Self.matchesNumericTolerance(response, taskAnswer: task.answer, expected: expected, tolerance: tolerance, relative: relative)
            return buildResult(criterion, score: ok ? 1.0 : 0.0, detail: ok ? "within tolerance" : "outside tolerance")
        case .math(let expected, let numericTolerance):
            let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
            let problem = PairedProblem(id: criterion.id, prompt: task.prompt, expectedAnswer: expected ?? task.answer, metadata: task.metadata)
            let grade = MathAnswerGrader(numericTolerance: numericTolerance).grade(response: candidate, problem: problem)
            return buildResult(criterion, score: grade.passed ? 1.0 : 0.0, detail: grade.detail ?? (grade.passed ? "matched" : "failed"))
        default:
            return buildResult(criterion, score: 0.0, detail: "unsupported numeric criterion")
        }
    }

    private func scoreJudgeLogits(_ criterion: RubricCriterion, logits: RubricJudgeLogits?) -> RubricCriterionResult {
        guard let logits else {
            return buildResult(criterion, score: 0.0, detail: "no judge logits available")
        }
        let prob = Self.calibratedYesProbability(yesLogit: logits.yes, noLogit: logits.no)
        return buildResult(criterion, score: prob, detail: String(format: "p_yes=%.4f", prob))
    }

    private func buildResult(_ criterion: RubricCriterion, score: Double, detail: String) -> RubricCriterionResult {
        let clamped = score.isFinite ? min(1.0, max(0.0, score)) : 0.0
        let weight = criterion.weight.isFinite && criterion.weight >= 0 ? criterion.weight : 0.0
        return RubricCriterionResult(id: criterion.id, kind: criterion.kind, weight: weight, score: clamped, detail: detail)
    }
}

private struct RubricRegexCacheKey: Hashable, Sendable {
    let pattern: String
    let caseSensitive: Bool
}

private let rubricRegexCache = Mutex<[RubricRegexCacheKey: NSRegularExpression]>([:])

extension RubricEvaluator {
    static func matchesRegex(_ text: String, pattern: String, caseSensitive: Bool) -> Bool {
        guard pattern.count <= maxRegexPatternLength, text.count <= maxRegexInputLength else {
            return false
        }
        guard let regex = compiledRegex(pattern: pattern, caseSensitive: caseSensitive) else {
            return false
        }
        let range = NSRange(text.startIndex ..< text.endIndex, in: text)
        return regex.firstMatch(in: text, range: range) != nil
    }

    private static func compiledRegex(pattern: String, caseSensitive: Bool) -> NSRegularExpression? {
        let key = RubricRegexCacheKey(pattern: pattern, caseSensitive: caseSensitive)
        if let cached = rubricRegexCache.withLock({ $0[key] }) {
            return cached
        }
        let options: NSRegularExpression.Options = caseSensitive ? [] : [.caseInsensitive]
        guard let compiled = try? NSRegularExpression(pattern: pattern, options: options) else {
            return nil
        }
        rubricRegexCache.withLock { cache in
            if cache.count >= 256 { cache.removeAll(keepingCapacity: true) }
            cache[key] = compiled
        }
        return compiled
    }

    static func extractJSONCandidate(from response: String, extractAnswer: Bool) -> String {
        let base = extractAnswer ? (FormatTagVerifier.extractAnswer(from: response) ?? response) : response
        let trimmed = base.trimmingCharacters(in: .whitespacesAndNewlines)
        guard extractAnswer else { return trimmed }
        for fence in ["```json", "```JSON", "```"] {
            if let start = trimmed.range(of: fence) {
                var afterFence = trimmed[start.upperBound...]
                if let nl = afterFence.firstIndex(where: \.isNewline) {
                    afterFence = afterFence[afterFence.index(after: nl)...]
                }
                if let end = afterFence.range(of: "```") {
                    return String(afterFence[..<end.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }
        }
        return trimmed
    }

    static func matchesLengthRange(
        _ text: String,
        minChars: Int?,
        maxChars: Int?,
        minWords: Int?,
        maxWords: Int?
    ) -> Bool {
        let chars = text.count
        if let minChars, chars < minChars { return false }
        if let maxChars, chars > maxChars { return false }
        if minWords != nil || maxWords != nil {
            let words = text.split(whereSeparator: \.isWhitespace).count
            if let minWords, words < minWords { return false }
            if let maxWords, words > maxWords { return false }
        }
        return true
    }

    static func matchesNumericTolerance(
        _ response: String,
        taskAnswer: String,
        expected: Double?,
        tolerance: Double,
        relative: Bool
    ) -> Bool {
        let target: Double
        if let expected, expected.isFinite {
            target = expected
        } else if let parsed = extractLastNumber(from: taskAnswer) {
            target = parsed
        } else {
            return false
        }
        let candidateText = FormatTagVerifier.extractAnswer(from: response) ?? response
        guard let actual = extractLastNumber(from: candidateText), actual.isFinite else {
            return false
        }
        let limit = relative ? tolerance * max(1.0, abs(target)) : tolerance
        return abs(actual - target) <= limit
    }

    static func extractLastNumber(from text: String) -> Double? {
        let cleaned = text.replacing(",", with: "")
        let matches = cleaned.matches(of: /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/)
        guard let last = matches.last else { return nil }
        let val = Double(last.output)
        return val?.isFinite == true ? val : nil
    }
}
