import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct RubricPairFilterSummary: Sendable, Equatable {
    public let kept: [PreferencePair]
    public let filteredCount: Int
    public let meanMargin: Float

    public init(kept: [PreferencePair], filteredCount: Int, meanMargin: Float) {
        self.kept = kept
        self.filteredCount = filteredCount
        self.meanMargin = meanMargin
    }
}

public struct RubricKTOFilterSummary: Sendable, Equatable {
    public let kept: [BinaryFeedbackExample]
    public let filteredCount: Int
    public let meanSignedScore: Float

    public init(kept: [BinaryFeedbackExample], filteredCount: Int, meanSignedScore: Float) {
        self.kept = kept
        self.filteredCount = filteredCount
        self.meanSignedScore = meanSignedScore
    }
}

public struct ResolvedGRPORubrics: Sendable {
    public let base: RubricDefinition?
    public let byTaskMetadata: [String: RubricDefinition]
    public let hasCodeCriterion: Bool
    public let hasJudgeCriterion: Bool

    public func rubric(for task: RLVRTask) -> RubricDefinition? {
        if let raw = task.metadata["rubric"], !raw.isEmpty, let perTask = byTaskMetadata[raw] {
            return perTask
        }
        return base
    }
}

public enum AutoRubricSynthesizer {
    public typealias ContextJudgeFn = (RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?

    public static func makeSyncModelJudge(context: ModelContext) -> ContextJudgeFn {
        { task, response, criterion in
            guard case .llmJudge(let question, let yesToken, let noToken) = criterion.spec else { return nil }
            let vocab = MLXInferenceEngine.vocabularySize(context.model)
            guard let yesId = resolveTokenID(yesToken, tokenizer: context.tokenizer, vocab: vocab),
                  let noId = resolveTokenID(noToken, tokenizer: context.tokenizer, vocab: vocab),
                  yesId != noId else {
                return nil
            }
            let promptText = "Criterion: \(question)\nPrompt: \(task.prompt)\nResponse: \(response)\nAnswer \(yesToken) or \(noToken):"
            let promptIds = (try? MLXInferenceEngine.labPrompt(promptText, context))
                ?? context.tokenizer.encode(text: promptText, addSpecialTokens: true)
            guard !promptIds.isEmpty, promptIds.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
                return nil
            }
            let wasTraining = context.model.training
            context.model.train(false)
            defer { context.model.train(wasTraining) }
            guard let cache = try? context.model.newCache(parameters: nil) else { return nil }
            let logits = MLXInferenceEngine.forward(context, probe: nil, promptIds, cache: cache)
            let last = logits[0, -1, 0...].asType(.float32)
            let yesVal = last[yesId]
            let noVal = last[noId]
            eval(yesVal, noVal)
            return RubricJudgeLogits(yes: Double(yesVal.item(Float.self)), no: Double(noVal.item(Float.self)))
        }
    }

    public static func resolveGRPORubric(for config: GRPOConfig) throws(BasaltError) -> RubricDefinition? {
        if let rubric = config.rubric {
            try rubric.validate(prefix: "grpo")
            return rubric
        }
        if let path = config.rubricPath {
            return try RubricDefinition.load(from: path, prefix: "grpo")
        }
        return nil
    }

    public static func applyingSandboxImage(_ defaultImage: String?, to rubric: RubricDefinition) -> RubricDefinition {
        guard let defaultImage, !defaultImage.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return rubric
        }
        var copy = rubric
        copy.criteria = rubric.criteria.map { criterion in
            guard case .code(let image, let timeoutSeconds, let tests) = criterion.spec, image == nil else {
                return criterion
            }
            var updated = criterion
            updated.spec = .code(image: defaultImage, timeoutSeconds: timeoutSeconds, tests: tests)
            return updated
        }
        return copy
    }

    public static func resolveGRPORubrics(
        for config: GRPOConfig,
        tasks: [RLVRTask]
    ) throws(BasaltError) -> ResolvedGRPORubrics {
        let base = try resolveGRPORubric(for: config)
        var byTaskMetadata: [String: RubricDefinition] = [:]
        var hasCode = base?.containsCodeCriterion == true
        var hasJudge = base?.containsJudgeCriterion == true
        for (index, task) in tasks.enumerated() {
            let effective: RubricDefinition
            if let raw = task.metadata["rubric"] {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else {
                    throw .invalidRequestStructure(details: "grpo: task \(index + 1) has empty metadata.rubric")
                }
                if let cached = byTaskMetadata[raw] {
                    effective = cached
                } else {
                    let parsed = try RubricDefinition.decodeAndValidate(from: Data(raw.utf8), prefix: "grpo")
                    byTaskMetadata[raw] = parsed
                    effective = parsed
                }
            } else if let base {
                effective = base
            } else {
                throw .invalidRequestStructure(details: "grpo: task \(index + 1) is missing metadata.rubric and --grpo-rubric was not set")
            }
            if effective.containsCodeCriterion { hasCode = true }
            if effective.containsJudgeCriterion { hasJudge = true }
        }
        if hasCode {
            try validateCodeSandboxRubrics(config: config, tasks: tasks, base: base, byTaskMetadata: byTaskMetadata)
        }
        return ResolvedGRPORubrics(base: base, byTaskMetadata: byTaskMetadata, hasCodeCriterion: hasCode, hasJudgeCriterion: hasJudge)
    }

    private static func validateCodeSandboxRubrics(
        config: GRPOConfig,
        tasks: [RLVRTask],
        base: RubricDefinition?,
        byTaskMetadata: [String: RubricDefinition]
    ) throws(BasaltError) {
        guard config.allowCodeSandbox else {
            throw .invalidRequestStructure(details: "grpo: rubric contains a code criterion; enable allowCodeSandbox / --allow-code-sandbox")
        }
        for (index, task) in tasks.enumerated() {
            let rubric = task.metadata["rubric"].flatMap { byTaskMetadata[$0] } ?? base
            guard let rubric else { continue }
            for criterion in rubric.criteria {
                guard case .code(let image, _, _) = criterion.spec else { continue }
                do throws(BasaltError) {
                    _ = try CodeSandboxRLVRVerifier.resolveImage(task: task, pinnedImage: image ?? config.sandboxImage)
                } catch {
                    throw .invalidRequestStructure(details: "grpo: task \(index + 1) criterion '\(criterion.id)': \(error.localizedDescription)")
                }
            }
        }
    }
}

extension AutoRubricSynthesizer {
    static func precomputeJudgeLogits(
        pairs: [(task: RLVRTask, response: String)],
        resolved: ResolvedGRPORubrics,
        context: ModelContext
    ) -> [[String: RubricJudgeLogits]] {
        let judge = makeSyncModelJudge(context: context)
        return pairs.map { pair in
            guard let rubric = resolved.rubric(for: pair.task), rubric.containsJudgeCriterion else { return [:] }
            var map: [String: RubricJudgeLogits] = [:]
            for criterion in rubric.criteria where criterion.kind == .llmJudge {
                if let logits = judge(pair.task, pair.response, criterion) {
                    map[criterion.id] = logits
                }
            }
            return map
        }
    }

    static func makeGRPOSyncScorer(
        config: GRPOConfig,
        tasks: [RLVRTask] = [],
        context: ModelContext?
    ) throws(BasaltError) -> (RLVRTask, String) -> RLVRScore {
        let resolved = try resolveGRPORubrics(for: config, tasks: tasks)
        let judge = context.map(makeSyncModelJudge(context:))
        let formatWeight = config.formatRewardWeight
        return { task, response in
            guard let rubric = resolved.rubric(for: task) else {
                return RLVRScore(scalar: 0, channels: [], passed: false)
            }
            return RubricEvaluator(rubric: rubric, formatWeight: formatWeight, allowCodeSandbox: false)
                .scoreSync(task: task, response: response, judgeOverride: judge)
        }
    }

    public static func makeGRPOAsyncScorer(
        config: GRPOConfig,
        tasks: [RLVRTask] = []
    ) throws(BasaltError) -> GRPOTrainer.AsyncRLVRScorer {
        let resolved = try resolveGRPORubrics(for: config, tasks: tasks)
        let formatWeight = config.formatRewardWeight
        let allowSandbox = config.allowCodeSandbox
        let sandboxImage = config.sandboxImage
        return { task, response in
            guard let rawRubric = resolved.rubric(for: task) else {
                return RLVRScore(scalar: 0, channels: [], passed: false)
            }
            let rubric = applyingSandboxImage(sandboxImage, to: rawRubric)
            return await RubricEvaluator(rubric: rubric, formatWeight: formatWeight, allowCodeSandbox: allowSandbox)
                .score(task: task, response: response)
        }
    }

    public static func filterAndScoreKTOExamplesSync(
        _ examples: [BinaryFeedbackExample],
        rubric: RubricDefinition,
        minMargin: Float = 0.0,
        judge: ContextJudgeFn? = nil
    ) -> RubricKTOFilterSummary {
        guard !examples.isEmpty else {
            return RubricKTOFilterSummary(kept: [], filteredCount: 0, meanSignedScore: 0)
        }
        let evaluator = RubricEvaluator(rubric: rubric, allowCodeSandbox: false)
        var kept: [BinaryFeedbackExample] = []
        kept.reserveCapacity(examples.count)
        var signedSum: Float = 0
        for example in examples {
            let task = RLVRTask(prompt: example.prompt, answer: "")
            let evaluation = evaluator.evaluateSync(task: task, response: example.completion, judgeOverride: judge)
            let signed = Float(example.desirable
                ? (evaluation.normalizedScore - rubric.passThreshold)
                : (rubric.passThreshold - evaluation.normalizedScore))
            if signed.isFinite { signedSum += signed }
            let agrees = minMargin > 0
                ? (signed.isFinite && signed >= minMargin)
                : (example.desirable ? evaluation.rlvrScore.passed : !evaluation.rlvrScore.passed)
            if agrees { kept.append(example) }
        }
        return RubricKTOFilterSummary(
            kept: kept,
            filteredCount: examples.count - kept.count,
            meanSignedScore: signedSum / Float(examples.count)
        )
    }

    public static func filterAndScorePairsSync(
        _ pairs: [PreferencePair],
        rubric: RubricDefinition,
        minMargin: Float = 0.0,
        judge: ContextJudgeFn? = nil
    ) -> RubricPairFilterSummary {
        guard !pairs.isEmpty else {
            return RubricPairFilterSummary(kept: [], filteredCount: 0, meanMargin: 0)
        }
        let evaluator = RubricEvaluator(rubric: rubric)
        var kept: [PreferencePair] = []
        kept.reserveCapacity(pairs.count)
        var marginSum: Float = 0
        for pair in pairs {
            let task = RLVRTask(prompt: pair.prompt, answer: pair.chosen)
            let chosenScore = evaluator.scoreSync(task: task, response: pair.chosen, judgeOverride: judge)
            let rejectedScore = evaluator.scoreSync(task: task, response: pair.rejected, judgeOverride: judge)
            let margin = chosenScore.scalar - rejectedScore.scalar
            if margin.isFinite {
                marginSum += margin
            }
            if margin.isFinite, margin >= minMargin {
                kept.append(pair)
            }
        }
        let filteredCount = pairs.count - kept.count
        let meanMargin = marginSum / Float(pairs.count)
        return RubricPairFilterSummary(kept: kept, filteredCount: filteredCount, meanMargin: meanMargin)
    }

    private static func resolveTokenID(_ token: String, tokenizer: any Tokenizer, vocab: Int) -> Int? {
        for candidate in [token, " " + token, token.capitalized, " " + token.capitalized] {
            let ids = tokenizer.encode(text: candidate, addSpecialTokens: false)
            if ids.count == 1, let id = ids.first, id >= 0, id < vocab {
                return id
            }
        }
        let fallback = tokenizer.encode(text: token, addSpecialTokens: false)
        if let id = fallback.first, id >= 0, id < vocab {
            return id
        }
        return nil
    }
}

public actor AutoRubricSession {
    public private(set) var rubric: RubricDefinition

    public init(rubric: RubricDefinition) throws(BasaltError) {
        try rubric.validate(prefix: "auto-rubric")
        self.rubric = rubric
    }

    public init(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace] = [],
        name: String = "auto-rubric",
        includeJudgeFallback: Bool = false
    ) throws(BasaltError) {
        self.rubric = try AutoRubricCore.synthesize(
            pairs: pairs,
            failures: failures,
            name: name,
            includeJudgeFallback: includeJudgeFallback
        )
    }

    public func recalibrate(
        against pairs: [PreferencePair],
        regularization: Double = 0.05
    ) throws(BasaltError) -> RubricCalibrationReport {
        let report = try AutoRubricCore.recalibrate(
            rubric: rubric,
            pairs: pairs,
            options: RubricCalibrationOptions(regularization: regularization)
        )
        rubric = report.rubric
        return report
    }

    public func evaluate(task: RLVRTask, response: String) async -> RubricEvaluationResult {
        await RubricEvaluator(rubric: rubric).evaluate(task: task, response: response)
    }
}
