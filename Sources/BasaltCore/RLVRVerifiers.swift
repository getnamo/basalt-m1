import Foundation

public enum RLVRVerifierKind: String, Sendable, Equatable, Codable, CaseIterable {
    case arithmetic
    case math
    case chess
    case draughts100
    case rubik
    case code
    case rubric
}

public struct RLVRTask: Sendable, Equatable, Codable {
    public var prompt: String
    public var answer: String
    public var metadata: [String: String]

    public init(prompt: String, answer: String, metadata: [String: String] = [:]) {
        self.prompt = prompt
        self.answer = answer
        self.metadata = metadata
    }

    private enum CodingKeys: String, CodingKey {
        case prompt
        case answer
        case metadata
    }

    private enum MetadataScalar: Decodable {
        case string(String)
        case int(Int)
        case double(Double)
        case bool(Bool)

        var stringValue: String {
            switch self {
            case .string(let value): value
            case .int(let value): String(value)
            case .double(let value): String(value)
            case .bool(let value): value ? "true" : "false"
            }
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let value = try? container.decode(String.self) { self = .string(value); return }
            if let value = try? container.decode(Bool.self) { self = .bool(value); return }
            if let value = try? container.decode(Int.self) { self = .int(value); return }
            if let value = try? container.decode(Double.self) { self = .double(value); return }
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported metadata scalar")
        }
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.prompt = try container.decode(String.self, forKey: .prompt)
        self.answer = try container.decode(String.self, forKey: .answer)
        let rawMeta = try container.decodeIfPresent([String: MetadataScalar].self, forKey: .metadata) ?? [:]
        self.metadata = rawMeta.mapValues(\.stringValue)
    }

    public static let counts = 2 ... 10_000

    public static func load(_ tasks: TrainingTasks) throws(BasaltError) -> [RLVRTask] {
        let loaded = switch tasks {
        case .arithmetic(let count, let seed): arithmetic(count: count, seed: seed)
        case .file(let path): try file(path)
        }
        guard counts.contains(loaded.count) else {
            throw .invalidRequestStructure(details: "train: \(loaded.count) tasks; give \(counts.lowerBound)...\(counts.upperBound)")
        }
        return loaded
    }

    public static func arithmetic(count: Int, seed: UInt64) -> [RLVRTask] {
        var generator = SplitMix64(seed: seed)
        return (0 ..< max(count, 0)).map { _ in
            let a = Int.random(in: 2 ... 99, using: &generator)
            let b = Int.random(in: 2 ... 99, using: &generator)
            let (symbol, value) = [("+", a + b), ("-", a - b), ("*", a * b)][Int.random(in: 0 ... 2, using: &generator)]
            return RLVRTask(prompt: "What is \(a) \(symbol) \(b)? Reply with the number only.", answer: String(value))
        }
    }

    public static func file(_ path: String) throws(BasaltError) -> [RLVRTask] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "train: cannot read the task file \(url.path)")
        }
        let lines = text.split(whereSeparator: \.isNewline).filter { !$0.allSatisfy(\.isWhitespace) }
        var tasks: [RLVRTask] = []
        tasks.reserveCapacity(lines.count)
        let decoder = JSONDecoder()
        for (index, line) in lines.enumerated() {
            guard let task = try? decoder.decode(RLVRTask.self, from: Data(line.utf8)),
                  !task.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !task.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "train: line \(index + 1) of \(url.lastPathComponent) is not {\"prompt\": string, \"answer\": string}")
            }
            tasks.append(task)
        }
        return tasks
    }

    public func accepts(_ output: String) -> Bool {
        if let expected = Int(answer.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return Self.finalNumber(output) == expected
        }
        let expected = Self.normalized(answer)
        let final = Self.normalized(output.split(whereSeparator: \.isNewline).last.map(String.init) ?? "")
        return !expected.isEmpty && (final == expected || final.hasSuffix(": " + expected))
    }

    static func finalNumber(_ text: String) -> Int? {
        text.replacing(",", with: "").matches(of: /-?\d+/).last.flatMap { Int($0.output) }
    }

    static func normalized(_ text: String) -> String {
        text.lowercased().trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
    }
}

public protocol RLVRVerifier: Sendable {
    func score(task: RLVRTask, response: String) async -> RLVRScore
}

public protocol SyncRLVRVerifier: RLVRVerifier {
    func scoreSync(task: RLVRTask, response: String) -> RLVRScore
}

extension SyncRLVRVerifier {
    public func score(task: RLVRTask, response: String) async -> RLVRScore {
        scoreSync(task: task, response: response)
    }
}

public enum FormatTagVerifier {
    public static func extractAnswer(from response: String) -> String? {
        var searchStart = response.startIndex
        var lastBody: String?
        while let openRange = response.range(of: "<answer>", range: searchStart ..< response.endIndex),
              let closeRange = response.range(of: "</answer>", range: openRange.upperBound ..< response.endIndex) {
            let body = response[openRange.upperBound ..< closeRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            if !body.isEmpty { lastBody = body }
            searchStart = closeRange.upperBound
        }
        return lastBody
    }

    public static func matches(_ response: String) -> Bool {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("<think>"), trimmed.hasSuffix("</answer>") else { return false }
        let afterThinkOpen = trimmed.index(trimmed.startIndex, offsetBy: 7)
        guard let thinkClose = trimmed.range(of: "</think>", range: afterThinkOpen ..< trimmed.endIndex) else {
            return false
        }
        let thinkBody = trimmed[afterThinkOpen ..< thinkClose.lowerBound]
        guard !thinkBody.contains("<think>"), !thinkBody.contains("<answer>"), !thinkBody.contains("</answer>") else {
            return false
        }
        let beforeAnswerClose = trimmed.index(trimmed.endIndex, offsetBy: -9)
        guard let answerOpen = trimmed.range(of: "<answer>", range: thinkClose.upperBound ..< beforeAnswerClose) else {
            return false
        }
        let gap = trimmed[thinkClose.upperBound ..< answerOpen.lowerBound]
        guard gap.allSatisfy(\.isWhitespace) else { return false }
        let answerBody = trimmed[answerOpen.upperBound ..< beforeAnswerClose]
        guard !answerBody.contains("<think>"), !answerBody.contains("</think>"),
              !answerBody.contains("<answer>"), !answerBody.contains("</answer>"),
              !answerBody.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return false
        }
        return true
    }

    public static func appendFormatChannel(
        to channels: inout [RLVRRewardChannel],
        response: String,
        weight: Float
    ) -> Float {
        guard weight > 0 else { return 0 }
        let formatValue: Float = matches(response) ? 1.0 : 0.0
        channels.append(RLVRRewardChannel(name: "format", value: formatValue, weight: weight))
        return weight * formatValue
    }
}

public struct ArithmeticRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
        let passed = task.accepts(candidate)
        let correctness: Float = passed ? 1.0 : 0.0
        var channels = [RLVRRewardChannel(name: "correctness", value: correctness, weight: 1.0)]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: correctness + fmtBonus, channels: channels, passed: passed)
    }
}

public struct MathRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float
    public let grader: MathAnswerGrader

    public init(formatWeight: Float = 0.0, grader: MathAnswerGrader = MathAnswerGrader()) {
        self.formatWeight = max(0, formatWeight)
        self.grader = grader
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
        let problem = PairedProblem(id: "rlvr", prompt: task.prompt, expectedAnswer: task.answer, metadata: task.metadata)
        let result = grader.grade(response: candidate, problem: problem)
        let correctness: Float = result.passed ? 1.0 : 0.0
        var channels = [RLVRRewardChannel(name: "correctness", value: correctness, weight: 1.0)]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: correctness + fmtBonus, channels: channels, passed: result.passed)
    }
}

public enum RLVRCoreVerifiers {
    public static func builtIn(for kind: RLVRVerifierKind, formatWeight: Float) -> (any SyncRLVRVerifier)? {
        switch kind {
        case .arithmetic: ArithmeticRLVRVerifier(formatWeight: formatWeight)
        case .math: MathRLVRVerifier(formatWeight: formatWeight)
        case .chess, .draughts100, .rubik, .code, .rubric: nil
        }
    }
}

extension GRPOConfig: Codable {
    private enum CodingKeys: String, CodingKey {
        case groupSize, betaKL, clipEpsilon, clipEpsilonHigh, lossType, dynamicSampling
        case maxDynamicResampleAttempts, samePromptRetries, overlongCacheLength, overlongMaxLength
        case advantageEstimator, verifier, formatRewardWeight, enableThinking, sandboxImage, rubricPath, rubric
        case rounds, ppoEpochs, maxTokens, temperature, learningRate, seed, tasks
        case rank, layers, method, optimizer, optimizerOptions, maxGradNorm, weightDecay
        case initialAdapterPath, assumeResidualBase, output, gate, applyOverlay, stabilityTelemetryEvery, qat
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = GRPOConfig()
        self.groupSize = try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? d.groupSize
        self.betaKL = try c.decodeIfPresent(Float.self, forKey: .betaKL) ?? d.betaKL
        self.clipEpsilon = try c.decodeIfPresent(Float.self, forKey: .clipEpsilon) ?? d.clipEpsilon
        self.clipEpsilonHigh = try c.decodeIfPresent(Float.self, forKey: .clipEpsilonHigh)
        self.lossType = try c.decodeIfPresent(GRPOLossType.self, forKey: .lossType) ?? d.lossType
        self.dynamicSampling = try c.decodeIfPresent(Bool.self, forKey: .dynamicSampling) ?? d.dynamicSampling
        self.maxDynamicResampleAttempts = try c.decodeIfPresent(Int.self, forKey: .maxDynamicResampleAttempts) ?? d.maxDynamicResampleAttempts
        self.samePromptRetries = try c.decodeIfPresent(Int.self, forKey: .samePromptRetries) ?? d.samePromptRetries
        self.overlongCacheLength = try c.decodeIfPresent(Int.self, forKey: .overlongCacheLength) ?? d.overlongCacheLength
        self.overlongMaxLength = try c.decodeIfPresent(Int.self, forKey: .overlongMaxLength)
        self.advantageEstimator = try c.decodeIfPresent(GRPOAdvantageEstimator.self, forKey: .advantageEstimator) ?? d.advantageEstimator
        self.verifier = try c.decodeIfPresent(RLVRVerifierKind.self, forKey: .verifier) ?? d.verifier
        self.formatRewardWeight = try c.decodeIfPresent(Float.self, forKey: .formatRewardWeight) ?? d.formatRewardWeight
        self.enableThinking = try c.decodeIfPresent(Bool.self, forKey: .enableThinking) ?? d.enableThinking
        self.sandboxImage = try c.decodeIfPresent(String.self, forKey: .sandboxImage)
        self.rubricPath = try c.decodeIfPresent(String.self, forKey: .rubricPath)
        self.rubric = try c.decodeIfPresent(RubricDefinition.self, forKey: .rubric)
        self.rounds = try c.decodeIfPresent(Int.self, forKey: .rounds) ?? d.rounds
        self.ppoEpochs = try c.decodeIfPresent(Int.self, forKey: .ppoEpochs) ?? d.ppoEpochs
        self.maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? d.maxTokens
        self.temperature = try c.decodeIfPresent(Float.self, forKey: .temperature) ?? d.temperature
        self.learningRate = try c.decodeIfPresent(Float.self, forKey: .learningRate) ?? d.learningRate
        self.seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? d.seed
        self.tasks = try c.decodeIfPresent(TrainingTasks.self, forKey: .tasks) ?? d.tasks
        self.rank = try c.decodeIfPresent(Int.self, forKey: .rank) ?? d.rank
        self.layers = try c.decodeIfPresent([Int].self, forKey: .layers)
        self.method = try c.decodeIfPresent(AdapterMethod.self, forKey: .method)
        self.optimizer = try c.decodeIfPresent(TrainingOptimizerKind.self, forKey: .optimizer) ?? d.optimizer
        self.optimizerOptions = try c.decodeIfPresent(TrainingOptimizerOptions.self, forKey: .optimizerOptions)
        self.maxGradNorm = try c.decodeIfPresent(Float.self, forKey: .maxGradNorm) ?? d.maxGradNorm
        self.weightDecay = try c.decodeIfPresent(Float.self, forKey: .weightDecay) ?? d.weightDecay
        self.initialAdapterPath = try c.decodeIfPresent(String.self, forKey: .initialAdapterPath)
        self.assumeResidualBase = try c.decodeIfPresent(Bool.self, forKey: .assumeResidualBase)
        self.output = try c.decodeIfPresent(String.self, forKey: .output)
        self.gate = try c.decodeIfPresent(GateRequest.self, forKey: .gate) ?? d.gate
        self.applyOverlay = try c.decodeIfPresent(Bool.self, forKey: .applyOverlay) ?? d.applyOverlay
        self.stabilityTelemetryEvery = try c.decodeIfPresent(Int.self, forKey: .stabilityTelemetryEvery)
        self.qat = try c.decodeIfPresent(QATTrainConfig.self, forKey: .qat)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(groupSize, forKey: .groupSize)
        try c.encode(betaKL, forKey: .betaKL)
        try c.encode(clipEpsilon, forKey: .clipEpsilon)
        try c.encodeIfPresent(clipEpsilonHigh, forKey: .clipEpsilonHigh)
        try c.encode(lossType, forKey: .lossType)
        try c.encode(dynamicSampling, forKey: .dynamicSampling)
        try c.encode(maxDynamicResampleAttempts, forKey: .maxDynamicResampleAttempts)
        try c.encode(samePromptRetries, forKey: .samePromptRetries)
        try c.encode(overlongCacheLength, forKey: .overlongCacheLength)
        try c.encodeIfPresent(overlongMaxLength, forKey: .overlongMaxLength)
        try c.encode(advantageEstimator, forKey: .advantageEstimator)
        try c.encode(verifier, forKey: .verifier)
        try c.encode(formatRewardWeight, forKey: .formatRewardWeight)
        try c.encode(enableThinking, forKey: .enableThinking)
        try c.encodeIfPresent(sandboxImage, forKey: .sandboxImage)
        try c.encodeIfPresent(rubricPath, forKey: .rubricPath)
        try c.encodeIfPresent(rubric, forKey: .rubric)
        try c.encode(rounds, forKey: .rounds)
        try c.encode(ppoEpochs, forKey: .ppoEpochs)
        try c.encode(maxTokens, forKey: .maxTokens)
        try c.encode(temperature, forKey: .temperature)
        try c.encode(learningRate, forKey: .learningRate)
        try c.encode(seed, forKey: .seed)
        try c.encode(tasks, forKey: .tasks)
        try c.encode(rank, forKey: .rank)
        try c.encodeIfPresent(layers, forKey: .layers)
        try c.encodeIfPresent(method, forKey: .method)
        try c.encode(optimizer, forKey: .optimizer)
        try c.encodeIfPresent(optimizerOptions, forKey: .optimizerOptions)
        try c.encode(maxGradNorm, forKey: .maxGradNorm)
        try c.encode(weightDecay, forKey: .weightDecay)
        try c.encodeIfPresent(initialAdapterPath, forKey: .initialAdapterPath)
        try c.encodeIfPresent(assumeResidualBase, forKey: .assumeResidualBase)
        try c.encodeIfPresent(output, forKey: .output)
        try c.encode(gate, forKey: .gate)
        try c.encode(applyOverlay, forKey: .applyOverlay)
        try c.encodeIfPresent(stabilityTelemetryEvery, forKey: .stabilityTelemetryEvery)
        try c.encodeIfPresent(qat, forKey: .qat)
    }
}

extension GRPOReport: Codable {
    private enum CodingKeys: String, CodingKey {
        case losses, meanRewards, accuracyBefore, accuracyAfter, meanKL
        case updatesApplied, skippedGroups, dynamicResamples, uniquePromptsEvaluated
        case gatePassed, outputPath, stabilitySummary
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.losses = try c.decodeIfPresent([Float].self, forKey: .losses) ?? []
        self.meanRewards = try c.decodeIfPresent([Float].self, forKey: .meanRewards) ?? []
        self.accuracyBefore = try c.decodeIfPresent(Float.self, forKey: .accuracyBefore) ?? 0
        self.accuracyAfter = try c.decodeIfPresent(Float.self, forKey: .accuracyAfter) ?? 0
        self.meanKL = try c.decodeIfPresent(Float.self, forKey: .meanKL) ?? 0
        self.updatesApplied = try c.decodeIfPresent(Int.self, forKey: .updatesApplied) ?? 0
        self.skippedGroups = try c.decodeIfPresent(Int.self, forKey: .skippedGroups) ?? 0
        self.dynamicResamples = try c.decodeIfPresent(Int.self, forKey: .dynamicResamples) ?? 0
        self.uniquePromptsEvaluated = try c.decodeIfPresent(Int.self, forKey: .uniquePromptsEvaluated) ?? 0
        self.gatePassed = try c.decodeIfPresent(Bool.self, forKey: .gatePassed) ?? false
        self.outputPath = try c.decodeIfPresent(String.self, forKey: .outputPath) ?? ""
        self.stabilitySummary = try c.decodeIfPresent(TrainingStabilitySummary.self, forKey: .stabilitySummary)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(losses, forKey: .losses)
        try c.encode(meanRewards, forKey: .meanRewards)
        try c.encode(accuracyBefore, forKey: .accuracyBefore)
        try c.encode(accuracyAfter, forKey: .accuracyAfter)
        try c.encode(meanKL, forKey: .meanKL)
        try c.encode(updatesApplied, forKey: .updatesApplied)
        try c.encode(skippedGroups, forKey: .skippedGroups)
        try c.encode(dynamicResamples, forKey: .dynamicResamples)
        try c.encode(uniquePromptsEvaluated, forKey: .uniquePromptsEvaluated)
        try c.encode(gatePassed, forKey: .gatePassed)
        try c.encode(outputPath, forKey: .outputPath)
        try c.encodeIfPresent(stabilitySummary, forKey: .stabilitySummary)
    }
}
