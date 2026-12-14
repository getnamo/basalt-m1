import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct PairedTestRunConfig: Sendable, Equatable {
    public let seeds: [UInt64]
    public let maxTokens: Int
    public let temperature: Float
    public let stopTokenIds: Set<Int>
    public let budgetCost: Int
    public var artifactDirectory: URL? = nil

    public init(
        seeds: [UInt64] = [42],
        maxTokens: Int = 256,
        temperature: Float = 0.0,
        stopTokenIds: Set<Int> = [],
        budgetCost: Int = 1
    ) {
        self.seeds = seeds.isEmpty ? [42] : seeds
        self.maxTokens = max(1, maxTokens)
        self.temperature = max(0, temperature)
        self.stopTokenIds = stopTokenIds
        self.budgetCost = max(1, budgetCost)
    }

    public func withArtifactDirectory(_ directory: URL?) -> PairedTestRunConfig {
        var copy = self
        copy.artifactDirectory = directory
        return copy
    }
}

public struct PairedEvaluationSpec: Sendable {
    public let encode: @Sendable (String) -> [Int]
    public let decode: @Sendable ([Int]) -> String
    public let grader: any PairedAnswerGrader
    public let config: PairedTestRunConfig
    public var editorEncode: (@Sendable (String) -> [Int])? = nil
    public var editorDecode: (@Sendable ([Int]) -> String)? = nil
    public var editorSampling: EditorSamplingConfig = EditorSamplingConfig()
    public var tokenizer: (any MLXLMCommon.Tokenizer)? = nil

    public init(
        encode: @escaping @Sendable (String) -> [Int],
        decode: @escaping @Sendable ([Int]) -> String,
        grader: any PairedAnswerGrader,
        config: PairedTestRunConfig = PairedTestRunConfig()
    ) {
        self.encode = encode
        self.decode = decode
        self.grader = grader
        self.config = config
    }

    public func withEditorEncode(_ fn: (@Sendable (String) -> [Int])?) -> PairedEvaluationSpec {
        var copy = self
        copy.editorEncode = fn
        return copy
    }

    public func withEditorDecode(_ fn: (@Sendable ([Int]) -> String)?) -> PairedEvaluationSpec {
        var copy = self
        copy.editorDecode = fn
        return copy
    }

    public func withEditorSampling(_ sampling: EditorSamplingConfig) -> PairedEvaluationSpec {
        var copy = self
        copy.editorSampling = sampling
        return copy
    }

    public func withTokenizer(_ tokenizer: (any MLXLMCommon.Tokenizer)?) -> PairedEvaluationSpec {
        var copy = self
        copy.tokenizer = tokenizer
        return copy
    }
}

public struct PairedPracticeOutcome: Sendable, Equatable {
    public let summary: PairedTestSummary
    public let samples: [PairedSamplePair]

    public init(summary: PairedTestSummary, samples: [PairedSamplePair]) {
        self.summary = summary
        self.samples = samples
    }
}

public enum PairedTestRunner {
    struct GeneratedCompletion {
        let text: String
        let tokenCount: Int
        let wasCut: Bool
        let isLooping: Bool
    }

    public static func evaluatePractice(
        problems: [PairedProblem],
        original: any LanguageModel,
        copy: borrowing WeightCopy,
        spec: PairedEvaluationSpec,
        budget: inout SelfRewriteBudget
    ) throws -> PairedPracticeOutcome {
        guard !problems.isEmpty else { throw SelfRewriteBudgetError.emptyProblemSet }
        var nextBudget = budget
        try nextBudget.consumeForwardPasses(spec.config.budgetCost)
        let (samples, records) = try runPaired(problems: problems, original: original, copy: copy, spec: spec)
        try copy.verifyOriginal(original)
        budget = nextBudget
        var summary = PairedTestStatistics.summarize(samples)
        if let dir = spec.config.artifactDirectory {
            let fileURL = dir.appending(component: "gen_\(UUID().uuidString.prefix(8)).jsonl")
            try SelfRewriteSessionDriver.writeCensusRecords(records, to: fileURL)
            summary.artifactPath = fileURL.path
        }
        return PairedPracticeOutcome(summary: summary, samples: samples)
    }

    public static func evaluateReserved(
        split: PairedDatasetSplit,
        original: any LanguageModel,
        copy: borrowing WeightCopy,
        spec: PairedEvaluationSpec,
        budget: inout SelfRewriteBudget
    ) throws -> PairedTestSummary {
        var nextBudget = budget
        try nextBudget.consumeForwardPasses(spec.config.budgetCost)
        var capturedRecords: [SelfRewriteCensusRecord] = []
        var summary = try split.evaluateReserved(budget: &nextBudget) { reservedProblems in
            let (samples, records) = try runPaired(problems: reservedProblems, original: original, copy: copy, spec: spec)
            capturedRecords = records
            return samples
        }
        try copy.verifyOriginal(original)
        budget = nextBudget
        if let dir = spec.config.artifactDirectory {
            let fileURL = dir.appending(component: "reserved_gen_\(UUID().uuidString.prefix(8)).jsonl")
            try SelfRewriteSessionDriver.writeCensusRecords(capturedRecords, to: fileURL)
            summary.artifactPath = fileURL.path
        }
        return summary
    }

    private static func runPaired(
        problems: [PairedProblem],
        original: any LanguageModel,
        copy: borrowing WeightCopy,
        spec: PairedEvaluationSpec
    ) throws -> (samples: [PairedSamplePair], records: [SelfRewriteCensusRecord]) {
        let copyModel = try copy.model
        let baseCompletions = try generateCompletions(problems: problems, model: original, spec: spec)
        let editedCompletions = try generateCompletions(problems: problems, model: copyModel, spec: spec)
        return buildPairedOutcomes(
            problems: problems,
            baseCompletions: baseCompletions,
            editedCompletions: editedCompletions,
            spec: spec
        )
    }
}

extension PairedTestRunner {
    static func generateCompletions(
        problems: [PairedProblem],
        model: any LanguageModel,
        spec: PairedEvaluationSpec
    ) throws -> [GeneratedCompletion] {
        var pairPrompts: [[Int]] = []
        var pairSeeds: [UInt64] = []
        pairPrompts.reserveCapacity(problems.count * spec.config.seeds.count)
        pairSeeds.reserveCapacity(problems.count * spec.config.seeds.count)
        for problem in problems {
            let promptIds = spec.encode(problem.prompt)
            for seed in spec.config.seeds {
                pairPrompts.append(promptIds)
                pairSeeds.append(seed)
            }
        }
        if let batched = try BatchedDecoder.generateBatch(
            prompts: pairPrompts,
            model: model,
            maxTokens: spec.config.maxTokens,
            temperature: spec.config.temperature,
            stopTokenIds: spec.config.stopTokenIds
        ) {
            return batched.map { out in
                let text = spec.decode(out.tokens)
                return GeneratedCompletion(
                    text: text,
                    tokenCount: out.tokens.count,
                    wasCut: !out.stoppedByStopToken && out.tokens.count >= spec.config.maxTokens,
                    isLooping: RepetitionCompression.isLooping(text)
                )
            }
        }
        var completions: [GeneratedCompletion] = []
        completions.reserveCapacity(pairPrompts.count)
        for (promptIds, seed) in zip(pairPrompts, pairSeeds) {
            try Task.checkCancellation()
            completions.append(try generateWithMetrics(promptIds: promptIds, model: model, seed: seed, spec: spec))
        }
        return completions
    }

    static func buildPairedOutcomes(
        problems: [PairedProblem],
        baseCompletions: [GeneratedCompletion],
        editedCompletions: [GeneratedCompletion],
        spec: PairedEvaluationSpec
    ) -> (samples: [PairedSamplePair], records: [SelfRewriteCensusRecord]) {
        var samples: [PairedSamplePair] = []
        var records: [SelfRewriteCensusRecord] = []
        samples.reserveCapacity(baseCompletions.count)
        records.reserveCapacity(baseCompletions.count)
        var cursor = 0
        for problem in problems {
            for seed in spec.config.seeds {
                let base = baseCompletions[cursor]
                let edited = editedCompletions[cursor]
                cursor += 1
                let baseGrade = spec.grader.grade(response: base.text, problem: problem)
                let editedGrade = spec.grader.grade(response: edited.text, problem: problem)
                let metrics = PairedSampleMetrics(
                    baseTokens: base.tokenCount,
                    editedTokens: edited.tokenCount,
                    baseWasCut: base.wasCut,
                    editedWasCut: edited.wasCut,
                    baseIsLooping: base.isLooping,
                    editedIsLooping: edited.isLooping
                )
                samples.append(PairedSamplePair(
                    problemId: problem.id,
                    seed: seed,
                    baseGrade: baseGrade,
                    editedGrade: editedGrade,
                    metrics: metrics
                ))
                records.append(SelfRewriteCensusRecord(
                    problemId: problem.id,
                    seed: seed,
                    base: SelfRewriteRunMetrics(
                        passed: baseGrade.passed,
                        tokens: base.tokenCount,
                        wasCut: base.wasCut,
                        isLooping: base.isLooping
                    ),
                    edited: SelfRewriteRunMetrics(
                        passed: editedGrade.passed,
                        tokens: edited.tokenCount,
                        wasCut: edited.wasCut,
                        isLooping: edited.isLooping
                    ),
                    tailPreview: String(edited.text.suffix(240))
                ))
            }
        }
        return (samples, records)
    }
}

extension PairedTestRunner {
    static func generate(
        promptIds: [Int],
        model: any LanguageModel,
        seed: UInt64,
        spec: PairedEvaluationSpec,
        maxTokensOverride: Int? = nil
    ) throws -> String {
        try generateWithMetrics(
            promptIds: promptIds,
            model: model,
            seed: seed,
            spec: spec,
            maxTokensOverride: maxTokensOverride
        ).text
    }

    static func generateWithMetrics(
        promptIds: [Int],
        model: any LanguageModel,
        seed: UInt64,
        spec: PairedEvaluationSpec,
        maxTokensOverride: Int? = nil,
        editorSampling: EditorSamplingConfig? = nil
    ) throws -> GeneratedCompletion {
        let tokenLimit = max(1, maxTokensOverride ?? spec.config.maxTokens)
        var parameters = GenerateParameters(
            maxTokens: tokenLimit,
            temperature: editorSampling?.temperature ?? spec.config.temperature,
            topP: editorSampling?.topP ?? 1.0,
            seed: seed
        )
        if let topK = editorSampling?.topK, topK > 0 {
            parameters.topK = topK
        }
        let input = LMInput(tokens: MLXArray(promptIds.map(Int32.init)))
        defer { Memory.clearCache() }
        var stoppedByStopToken = false
        let generated = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
            var out: [Int] = []
            out.reserveCapacity(tokenLimit)
            while let token = iterator.next() {
                try Task.checkCancellation()
                if spec.config.stopTokenIds.contains(token) {
                    stoppedByStopToken = true
                    break
                }
                out.append(token)
            }
            return out
        }
        let decode = (editorSampling != nil ? spec.editorDecode : nil) ?? spec.decode
        let text = decode(generated)
        return GeneratedCompletion(
            text: text,
            tokenCount: generated.count,
            wasCut: !stoppedByStopToken && generated.count >= tokenLimit,
            isLooping: RepetitionCompression.isLooping(text)
        )
    }
}
