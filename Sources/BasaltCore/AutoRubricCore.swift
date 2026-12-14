import Foundation

public struct RubricFailureTrace: Sendable, Equatable, Codable {
    public var prompt: String
    public var response: String
    public var expectedAnswer: String?
    public var failureReason: String?

    public init(
        prompt: String,
        response: String,
        expectedAnswer: String? = nil,
        failureReason: String? = nil
    ) {
        self.prompt = prompt
        self.response = response
        self.expectedAnswer = expectedAnswer
        self.failureReason = failureReason
    }
}

public struct RubricCalibrationOptions: Sendable, Equatable, Codable {
    public var regularization: Double
    public var beta: Double
    public var steps: Int
    public var learningRate: Double
    public var normalizeWeights: Bool

    public init(
        regularization: Double = 0.05,
        beta: Double = 4.0,
        steps: Int = 250,
        learningRate: Double = 0.2,
        normalizeWeights: Bool = true
    ) {
        self.regularization = regularization
        self.beta = beta
        self.steps = steps
        self.learningRate = learningRate
        self.normalizeWeights = normalizeWeights
    }

    public func validate(prefix: String = "rubric") throws(BasaltError) {
        guard regularization.isFinite, regularization >= 0, beta.isFinite, beta > 0, learningRate.isFinite, learningRate > 0, steps >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): invalid recalibration hyperparameters")
        }
    }
}

public struct RubricCalibrationSnapshot: Sendable, Equatable, Codable {
    public var accuracy: Double
    public var meanMargin: Double
    public var weights: [String: Double]

    public init(accuracy: Double, meanMargin: Double, weights: [String: Double]) {
        self.accuracy = accuracy
        self.meanMargin = meanMargin
        self.weights = weights
    }
}

public struct RubricCalibrationReport: Sendable, Equatable, Codable {
    public var rubric: RubricDefinition
    public var pairCount: Int
    public var accuracyBefore: Double
    public var accuracyAfter: Double
    public var meanMarginBefore: Double
    public var meanMarginAfter: Double
    public var weightsBefore: [String: Double]
    public var weightsAfter: [String: Double]

    public init(
        rubric: RubricDefinition,
        pairCount: Int,
        before: RubricCalibrationSnapshot,
        after: RubricCalibrationSnapshot
    ) {
        self.rubric = rubric
        self.pairCount = pairCount
        self.accuracyBefore = before.accuracy
        self.accuracyAfter = after.accuracy
        self.meanMarginBefore = before.meanMargin
        self.meanMarginAfter = after.meanMargin
        self.weightsBefore = before.weights
        self.weightsAfter = after.weights
    }
}

public enum AutoRubricCore {
    public static func loadFailureTraces(from path: String) throws(BasaltError) -> [RubricFailureTrace] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let data = try RubricFileReader.readRegularFile(at: path, prefix: "rubric")
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "rubric: failure traces file \(url.lastPathComponent) is not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var traces: [RubricFailureTrace] = []
        for (index, rawLine) in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let item = try? decoder.decode(RubricFailureTrace.self, from: Data(trimmed.utf8)) else {
                throw .invalidRequestStructure(details: "rubric: line \(index + 1) of \(url.lastPathComponent) is not a valid failure trace JSON")
            }
            traces.append(item)
        }
        guard !traces.isEmpty else {
            throw .invalidRequestStructure(details: "rubric: failure traces file \(url.lastPathComponent) is empty")
        }
        return traces
    }

    public static func synthesize(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace] = [],
        name: String = "auto-rubric",
        includeJudgeFallback: Bool = false
    ) throws(BasaltError) -> RubricDefinition {
        guard !pairs.isEmpty || !failures.isEmpty else {
            throw .invalidRequestStructure(details: "rubric: provide at least one preference pair or failure trace to synthesize a rubric")
        }
        let resolvedName = name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "auto-rubric" : name
        var candidates: [RubricCriterion] = []
        if !pairs.isEmpty {
            candidates.append(contentsOf: extractCriteriaFromPairs(pairs))
        }
        if !failures.isEmpty {
            appendFailureCriteria(from: failures, into: &candidates)
        }
        if includeJudgeFallback || candidates.isEmpty {
            candidates.append(RubricCriterion(
                id: "judge_quality",
                weight: 1.0,
                description: "Holistic response quality and adherence to prompt instructions",
                spec: .llmJudge(question: "Does the response accurately and completely satisfy the prompt?")
            ))
        }
        let rubric = RubricDefinition(name: resolvedName, passThreshold: 0.5, criteria: deduplicated(candidates))
        try rubric.validate(prefix: "auto-rubric")
        return rubric
    }

    public static func recalibrate(
        rubric: RubricDefinition,
        pairs: [PreferencePair],
        options: RubricCalibrationOptions = RubricCalibrationOptions(),
        judge: RubricSyncJudge? = nil
    ) throws(BasaltError) -> RubricCalibrationReport {
        try rubric.validate(prefix: "rubric")
        guard !pairs.isEmpty else {
            throw .invalidRequestStructure(details: "rubric: recalibration requires at least one preference pair")
        }
        try options.validate(prefix: "rubric")
        let deltas = pairFeatureDeltas(rubric: rubric, pairs: pairs, judge: judge)
        let initialWeights = rubric.criteria.map(\.weight)
        let before = marginMetrics(deltas: deltas, weights: initialWeights)
        var weights = optimizeProjectedLogistic(deltas: deltas, initialWeights: initialWeights, options: options)
        let currentSum = weights.reduce(0, +)
        if !currentSum.isFinite || currentSum <= 0 || !Float(currentSum).isFinite {
            weights = initialWeights
        } else if options.normalizeWeights {
            let targetSum = initialWeights.reduce(0, +)
            if targetSum > 0, targetSum.isFinite {
                let scale = targetSum / currentSum
                weights = weights.map { $0 * scale }
            }
        }
        var updated = rubric
        for idx in updated.criteria.indices { updated.criteria[idx].weight = weights[idx] }
        try updated.validate(prefix: "rubric")
        let after = marginMetrics(deltas: deltas, weights: weights)
        let weightsBefore = Dictionary(uniqueKeysWithValues: zip(rubric.criteria.map(\.id), initialWeights))
        let weightsAfter = Dictionary(uniqueKeysWithValues: zip(updated.criteria.map(\.id), weights))
        return RubricCalibrationReport(
            rubric: updated,
            pairCount: pairs.count,
            before: RubricCalibrationSnapshot(accuracy: before.accuracy, meanMargin: before.meanMargin, weights: weightsBefore),
            after: RubricCalibrationSnapshot(accuracy: after.accuracy, meanMargin: after.meanMargin, weights: weightsAfter)
        )
    }

    public static func scorePairMargins(
        rubric: RubricDefinition,
        pairs: [PreferencePair],
        judge: RubricSyncJudge? = nil
    ) -> (meanMargin: Double, accuracy: Double) {
        let deltas = pairFeatureDeltas(rubric: rubric, pairs: pairs, judge: judge)
        return marginMetrics(deltas: deltas, weights: rubric.criteria.map(\.weight))
    }

    public static func generateReport(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace] = [],
        existingRubric: RubricDefinition? = nil,
        recalibrate: Bool = false,
        calibration: RubricCalibrationOptions = RubricCalibrationOptions(),
        name: String = "auto-rubric"
    ) throws(BasaltError) -> RubricCalibrationReport {
        try buildReport(
            pairs: pairs,
            failures: failures,
            existingRubric: existingRubric,
            settings: ReportSettings(recalibrate: recalibrate, calibration: calibration, name: name),
            judge: nil
        )
    }

    public static func generateReport(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace] = [],
        existingRubric: RubricDefinition? = nil,
        recalibrate: Bool = false,
        calibration: RubricCalibrationOptions = RubricCalibrationOptions(),
        judge: RubricSyncJudge?
    ) throws(BasaltError) -> RubricCalibrationReport {
        try buildReport(
            pairs: pairs,
            failures: failures,
            existingRubric: existingRubric,
            settings: ReportSettings(recalibrate: recalibrate, calibration: calibration, name: existingRubric?.name ?? "auto-rubric"),
            judge: judge
        )
    }

    private struct ReportSettings {
        let recalibrate: Bool
        let calibration: RubricCalibrationOptions
        let name: String
    }

    private static func buildReport(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace],
        existingRubric: RubricDefinition?,
        settings: ReportSettings,
        judge: RubricSyncJudge?
    ) throws(BasaltError) -> RubricCalibrationReport {
        let base: RubricDefinition
        if let existingRubric {
            try existingRubric.validate(prefix: "rubric")
            base = existingRubric
        } else {
            base = try synthesize(pairs: pairs, failures: failures, name: settings.name)
        }
        if settings.recalibrate {
            return try Self.recalibrate(rubric: base, pairs: pairs, options: settings.calibration, judge: judge)
        }
        let stats = scorePairMargins(rubric: base, pairs: pairs, judge: judge)
        let weights = Dictionary(uniqueKeysWithValues: base.criteria.map { ($0.id, $0.weight) })
        let snapshot = RubricCalibrationSnapshot(accuracy: stats.accuracy, meanMargin: stats.meanMargin, weights: weights)
        return RubricCalibrationReport(
            rubric: base,
            pairCount: pairs.count,
            before: snapshot,
            after: snapshot
        )
    }
}

private extension AutoRubricCore {
    static func pairFeatureDeltas(
        rubric: RubricDefinition,
        pairs: [PreferencePair],
        judge: RubricSyncJudge?
    ) -> [[Double]] {
        let evaluator = RubricEvaluator(rubric: rubric, syncJudge: judge)
        return pairs.map { pair in
            let task = RLVRTask(prompt: pair.prompt, answer: pair.chosen)
            let chosen = evaluator.evaluateSync(task: task, response: pair.chosen).criteria
            let rejected = evaluator.evaluateSync(task: task, response: pair.rejected).criteria
            return zip(chosen, rejected).map { $0.score - $1.score }
        }
    }

    static func marginMetrics(deltas: [[Double]], weights: [Double]) -> (meanMargin: Double, accuracy: Double) {
        guard !deltas.isEmpty else { return (0, 0) }
        var totalMargin = 0.0
        var correct = 0
        for row in deltas {
            let margin = zip(row, weights).reduce(0.0) { $0 + $1.0 * $1.1 }
            totalMargin += margin
            if margin > 0 { correct += 1 }
        }
        let n = Double(deltas.count)
        return (totalMargin / n, Double(correct) / n)
    }

    static func optimizeProjectedLogistic(
        deltas: [[Double]],
        initialWeights: [Double],
        options: RubricCalibrationOptions
    ) -> [Double] {
        var weights = initialWeights.map { max(0.0, $0) }
        let n = Double(deltas.count)
        let kCount = weights.count
        for _ in 0 ..< options.steps {
            var grad = weights.map { options.regularization * $0 }
            for row in deltas {
                let margin = options.beta * zip(row, weights).reduce(0.0) { $0 + $1.0 * $1.1 }
                let coeff = -options.beta * sigmoid(-margin) / n
                for k in 0 ..< kCount {
                    grad[k] += coeff * row[k]
                }
            }
            for k in 0 ..< kCount {
                let next = weights[k] - options.learningRate * grad[k]
                weights[k] = next.isFinite ? max(0.0, next) : 0.0
            }
        }
        return weights
    }

    static func sigmoid(_ x: Double) -> Double {
        if x >= 0 { return 1.0 / (1.0 + exp(-x)) }
        let e = exp(x)
        return e / (1.0 + e)
    }
}

private extension AutoRubricCore {
    static func extractCriteriaFromPairs(_ pairs: [PreferencePair]) -> [RubricCriterion] {
        var out: [RubricCriterion] = []
        if let jsonCriterion = synthesizeJSONCriterion(from: pairs) { out.append(jsonCriterion) }
        if let tagCriterion = synthesizeFormatTagCriterion(from: pairs) { out.append(tagCriterion) }
        if let lengthCriterion = synthesizeLengthCriterion(from: pairs) { out.append(lengthCriterion) }
        if let forbidsCriterion = synthesizeForbidsCriterion(from: pairs) { out.append(forbidsCriterion) }
        if let containsCriterion = synthesizeContainsCriterion(from: pairs) { out.append(containsCriterion) }
        return out
    }

    static func synthesizeJSONCriterion(from pairs: [PreferencePair]) -> RubricCriterion? {
        let chosenParsed = pairs.map { OrderedJSON.parse($0.chosen.trimmingCharacters(in: .whitespacesAndNewlines).utf8Span.span) }
        let rejectedParsed = pairs.map { OrderedJSON.parse($0.rejected.trimmingCharacters(in: .whitespacesAndNewlines).utf8Span.span) }
        let chosenObjects = chosenParsed.compactMap { node -> [String]? in
            guard case .object(let members)? = node else { return nil }
            return members.map(\.key)
        }
        let chosenRate = Double(chosenObjects.count) / Double(pairs.count)
        let rejectedObjects = rejectedParsed.filter {
            if case .object? = $0 { return true }
            return false
        }.count
        let rejectedRate = Double(rejectedObjects) / Double(pairs.count)
        var schemaDict: [String: Any] = ["type": "object"]
        var commonKeys: [String] = []
        if let first = chosenObjects.first, chosenObjects.count == pairs.count {
            let intersection = chosenObjects.dropFirst().reduce(Set(first)) { $0.intersection($1) }
            commonKeys = first.filter { intersection.contains($0) }
            if !commonKeys.isEmpty { schemaDict["required"] = commonKeys }
        }
        let schemaData = (try? JSONSerialization.data(withJSONObject: schemaDict, options: [.sortedKeys])) ?? Data(#"{"type":"object"}"#.utf8)
        let schemaString = String(decoding: schemaData, as: UTF8.self)
        let sep = separation(spec: .jsonSchema(schema: schemaString, strict: false, extractAnswer: false), pairs: pairs)
        guard chosenRate >= 0.8 && (chosenRate - rejectedRate >= 0.2 || sep >= 0.2) else { return nil }
        return RubricCriterion(
            id: "valid_json_schema",
            weight: max(0.5, max(chosenRate - rejectedRate, sep)),
            description: "Output must satisfy the required JSON object schema",
            spec: .jsonSchema(schema: schemaString, strict: false, extractAnswer: false)
        )
    }

    static func synthesizeFormatTagCriterion(from pairs: [PreferencePair]) -> RubricCriterion? {
        let chosenHits = pairs.filter { FormatTagVerifier.matches($0.chosen) }.count
        let rejectedHits = pairs.filter { FormatTagVerifier.matches($0.rejected) }.count
        let diff = Double(chosenHits - rejectedHits) / Double(pairs.count)
        guard chosenHits > 0, diff >= 0.25 else { return nil }
        return RubricCriterion(
            id: "think_answer_format",
            weight: max(0.5, diff),
            description: "Follow <think>...</think><answer>...</answer> tag structure",
            spec: .regex(pattern: #"(?s)^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$"#, caseSensitive: true, extractAnswer: false)
        )
    }

    static func synthesizeLengthCriterion(from pairs: [PreferencePair]) -> RubricCriterion? {
        let chosenLens = pairs.map { $0.chosen.count }
        guard let minLen = chosenLens.min(), let maxLen = chosenLens.max() else { return nil }
        let rejectedOutside = pairs.filter { $0.rejected.count < minLen || $0.rejected.count > maxLen }.count
        let diff = Double(rejectedOutside) / Double(pairs.count)
        guard diff >= 0.25 else { return nil }
        return RubricCriterion(
            id: "length_bounds",
            weight: max(0.25, diff),
            description: "Keep response length within [\(minLen), \(maxLen)] characters",
            spec: .lengthRange(minChars: minLen, maxChars: maxLen)
        )
    }

    static func synthesizeForbidsCriterion(from pairs: [PreferencePair]) -> RubricCriterion? {
        let knownRefusals = ["i cannot", "as an ai", "i'm sorry", "i apologize", "cannot assist", "unable to fulfill"]
        var picked: [String] = []
        for phrase in knownRefusals {
            let inChosen = pairs.contains { $0.chosen.range(of: phrase, options: [.caseInsensitive]) != nil }
            let inRejected = pairs.filter { $0.rejected.range(of: phrase, options: [.caseInsensitive]) != nil }.count
            if !inChosen, inRejected > 0 { picked.append(phrase) }
        }
        if picked.isEmpty {
            let chosenWords = Set(pairs.flatMap { normalizedTokens($0.chosen) })
            var rejectedCounts: [String: Int] = [:]
            for pair in pairs {
                for tok in Set(normalizedTokens(pair.rejected)) where !chosenWords.contains(tok) {
                    rejectedCounts[tok, default: 0] += 1
                }
            }
            let minCount = max(1, (pairs.count + 1) / 2)
            picked = rejectedCounts
                .filter { $0.value >= minCount }
                .sorted { $0.value == $1.value ? $0.key < $1.key : $0.value > $1.value }
                .prefix(4)
                .map(\.key)
        }
        guard !picked.isEmpty else { return nil }
        let spec = RubricCriterionSpec.forbids(terms: picked, caseSensitive: false)
        let sep = separation(spec: spec, pairs: pairs)
        guard sep > 0 else { return nil }
        return RubricCriterion(
            id: "forbids_undesired_terms",
            weight: max(0.5, sep),
            description: "Avoid undesired or refusal terms: \(picked.joined(separator: ", "))",
            spec: spec
        )
    }
}

private extension AutoRubricCore {
    static func synthesizeContainsCriterion(from pairs: [PreferencePair]) -> RubricCriterion? {
        let markers = ["```", "<answer>", "</answer>", "####", "\\boxed{"]
        var required = markers.filter { marker in
            let cRate = Double(pairs.filter { $0.chosen.contains(marker) }.count) / Double(pairs.count)
            let rRate = Double(pairs.filter { $0.rejected.contains(marker) }.count) / Double(pairs.count)
            return cRate >= 0.8 && cRate - rRate >= 0.25
        }
        if required.isEmpty {
            var chosenCounts: [String: Int] = [:]
            var rejectedCounts: [String: Int] = [:]
            for pair in pairs {
                for tok in Set(normalizedTokens(pair.chosen)) { chosenCounts[tok, default: 0] += 1 }
                for tok in Set(normalizedTokens(pair.rejected)) { rejectedCounts[tok, default: 0] += 1 }
            }
            let minChosen = max(1, Int((Double(pairs.count) * 0.8).rounded(.up)))
            let maxRejected = pairs.count / 3
            required = chosenCounts
                .filter { $0.value >= minChosen && (rejectedCounts[$0.key] ?? 0) <= maxRejected }
                .sorted { $0.value == $1.value ? $0.key < $1.key : $0.value > $1.value }
                .prefix(3)
                .map(\.key)
        }
        guard !required.isEmpty else { return nil }
        let spec = RubricCriterionSpec.containsAll(terms: required, caseSensitive: false)
        let sep = separation(spec: spec, pairs: pairs)
        guard sep > 0 else { return nil }
        return RubricCriterion(
            id: "contains_required_terms",
            weight: max(0.5, sep),
            description: "Include required elements: \(required.joined(separator: ", "))",
            spec: spec
        )
    }

    static func appendFailureCriteria(from traces: [RubricFailureTrace], into criteria: inout [RubricCriterion]) {
        if traces.contains(where: { trace in
            guard let ans = trace.expectedAnswer, !ans.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
            return RubricEvaluator.extractLastNumber(from: ans) != nil || ans.contains("\\frac") || ans.contains("\\boxed")
        }) && !criteria.contains(where: { $0.kind == .math || $0.kind == .numericTolerance }) {
            criteria.append(RubricCriterion(
                id: "math_correctness",
                weight: 1.0,
                description: "Match expected mathematical/numeric answer",
                spec: .math(expected: nil, numericTolerance: 1e-6)
            ))
        }
        let reasons = traces.compactMap { $0.failureReason?.lowercased() }.joined(separator: " ")
        if (reasons.contains("json") || reasons.contains("schema")) && !criteria.contains(where: { $0.kind == .jsonSchema }) {
            criteria.append(RubricCriterion(
                id: "failure_json_object",
                weight: 0.75,
                description: "Produce valid JSON object output",
                spec: .jsonSchema(schema: #"{"type":"object"}"#, strict: false, extractAnswer: false)
            ))
        }
    }

    static func separation(spec: RubricCriterionSpec, pairs: [PreferencePair]) -> Double {
        let rubric = RubricDefinition(criteria: [RubricCriterion(id: "probe", weight: 1.0, spec: spec)])
        let evaluator = RubricEvaluator(rubric: rubric)
        let sum = pairs.reduce(0.0) { acc, pair in
            let task = RLVRTask(prompt: pair.prompt, answer: pair.chosen)
            let c = evaluator.evaluateSync(task: task, response: pair.chosen).normalizedScore
            let r = evaluator.evaluateSync(task: task, response: pair.rejected).normalizedScore
            return acc + (c - r)
        }
        return sum / Double(max(1, pairs.count))
    }

    static func normalizedTokens(_ text: String) -> [String] {
        text.lowercased()
            .split { !($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") }
            .map(String.init)
            .filter { $0.count >= 4 }
    }

    static func deduplicated(_ criteria: [RubricCriterion]) -> [RubricCriterion] {
        var seen: Set<String> = []
        return criteria.filter { seen.insert($0.id).inserted }
    }
}
