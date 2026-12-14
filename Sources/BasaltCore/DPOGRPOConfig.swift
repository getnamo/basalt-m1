import Foundation

public struct PreferencePair: Sendable, Equatable, Codable {
    public var prompt: String
    public var chosen: String
    public var rejected: String

    public init(prompt: String, chosen: String, rejected: String) {
        self.prompt = prompt
        self.chosen = chosen
        self.rejected = rejected
    }
}

public enum PreferencePairsLoader {
    public static func load(from path: String) throws(BasaltError) -> [PreferencePair] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let text: String
        do {
            text = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "dpo: cannot read preference pairs file \(url.path)")
        }
        return try parse(jsonl: text, sourceName: url.lastPathComponent)
    }

    public static func parse(jsonl: String, sourceName: String = "pairs.jsonl") throws(BasaltError) -> [PreferencePair] {
        let lines = jsonl.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        var pairs: [PreferencePair] = []
        pairs.reserveCapacity(lines.count)
        for (index, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            pairs.append(try parseLine(trimmed, lineNumber: index + 1, sourceName: sourceName))
        }
        guard !pairs.isEmpty else {
            throw .invalidRequestStructure(details: "dpo: preference pairs file \(sourceName) is empty")
        }
        return pairs
    }

    private static func parseLine(_ line: String, lineNumber: Int, sourceName: String) throws(BasaltError) -> PreferencePair {
        guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
            throw .invalidRequestStructure(details: "dpo: line \(lineNumber) of \(sourceName) is not a JSON object")
        }
        guard let prompt = extractPrompt(from: object) else {
            throw .invalidRequestStructure(details: "dpo: line \(lineNumber) of \(sourceName) is missing a non-empty prompt or messages field")
        }
        guard let chosen = extractText(from: object["chosen"]) else {
            throw .invalidRequestStructure(details: "dpo: line \(lineNumber) of \(sourceName) is missing a non-empty chosen field")
        }
        guard let rejected = extractText(from: object["rejected"]) else {
            throw .invalidRequestStructure(details: "dpo: line \(lineNumber) of \(sourceName) is missing a non-empty rejected field")
        }
        let chosenNorm = chosen.trimmingCharacters(in: .whitespacesAndNewlines)
        let rejectedNorm = rejected.trimmingCharacters(in: .whitespacesAndNewlines)
        guard chosen != rejected, chosenNorm != rejectedNorm else {
            throw .invalidRequestStructure(details: "dpo: line \(lineNumber) of \(sourceName) has identical chosen and rejected responses")
        }
        return PreferencePair(prompt: prompt, chosen: chosen, rejected: rejected)
    }

    public static func extractPrompt(from object: [String: Any]) -> String? {
        if let direct = object["prompt"] as? String,
           !direct.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return direct
        }
        guard let messages = object["messages"] as? [[String: Any]], !messages.isEmpty else {
            return nil
        }
        return formatMessages(messages)
    }

    private static func formatMessages(_ messages: [[String: Any]]) -> String? {
        var parts: [(role: String, content: String)] = []
        parts.reserveCapacity(messages.count)
        for message in messages {
            guard let content = message["content"] as? String,
                  !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            let role = (message["role"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            parts.append((role: role, content: content))
        }
        guard !parts.isEmpty else { return nil }
        if parts.count == 1 { return parts[0].content }
        return parts.map { $0.role.isEmpty ? $0.content : "\($0.role): \($0.content)" }.joined(separator: "\n")
    }

    static func extractText(from value: Any?) -> String? {
        if let text = value as? String {
            return text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : text
        }
        if let messages = value as? [[String: Any]] {
            for message in messages.reversed() {
                if let content = message["content"] as? String,
                   !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return content
                }
            }
        }
        return nil
    }
}

public struct OfflineDPOConfig: Sendable, Equatable, Codable {
    public var pairsPath: String
    public var algorithm: OfflinePreferenceAlgorithm = .dpo
    public var beta: Float = 0.1
    public var iterations: Int = 50
    public var learningRate: Float = 5e-5
    public var batchSize: Int = 2
    public var maxSeqLen: Int = 1024
    public var labelSmoothing: Float = 0.0
    public var simpoGamma: Float = 0.5
    public var ktoDesirableWeight: Float = 1.0
    public var ktoUndesirableWeight: Float = 1.0
    public var referenceFree: Bool = false
    public var rank: Int = 16
    public var layers: [Int]?
    public var method: AdapterMethod?
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var seed: UInt64 = 42
    public var maxGradNorm: Float = 1.0
    public var weightDecay: Float = 0.01
    public var initialAdapterPath: String?
    public var assumeResidualBase: Bool?
    public var output: String?
    public var applyOverlay: Bool = false
    public var gate: GateRequest?
    public var stabilityTelemetryEvery: Int?
    public var maxSharpeningTax: Float = 0.8
    public var minEntropy: Float = 0.05
    public var entropyCheckEvery: Int = 5
    public var ktoZ0EMADecay: Float? = nil
    public var qat: QATTrainConfig? = nil
    public var adaLoRASchedule: AdaLoRARankScheduleConfig?
    public var rubricPath: String? = nil
    public var rubric: RubricDefinition? = nil
    public var minRubricMargin: Float? = nil
    public var chunked: ChunkedTrainingOptions = .disabled

    public var effectiveReferenceFree: Bool { referenceFree || algorithm.isReferenceFree }
    public var effectiveMethod: AdapterMethod { method ?? .lora(rank: rank) }
    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        resolved.kind = optimizer
        resolved.weightDecay = weightDecay
        return resolved
    }

    public var sharpeningGuardConfig: ADPOConfig {
        var guardConfig = ADPOConfig(objective: .dpo, segments: 1, beta: beta, emaDecay: nil)
        guardConfig.maxSharpeningTax = maxSharpeningTax
        guardConfig.minEntropy = minEntropy
        guardConfig.chunked = chunked
        return guardConfig
    }

    public init(
        pairsPath: String,
        beta: Float = 0.1,
        iterations: Int = 50,
        learningRate: Float = 5e-5,
        batchSize: Int = 2,
        maxSeqLen: Int = 1024
    ) {
        self.pairsPath = pairsPath
        self.beta = beta
        self.iterations = iterations
        self.learningRate = learningRate
        self.batchSize = batchSize
        self.maxSeqLen = maxSeqLen
    }

    public static func orpo(
        pairsPath: String,
        lambda: Float = 0.1,
        iterations: Int = 50,
        learningRate: Float = 5e-5,
        batchSize: Int = 2,
        maxSeqLen: Int = 1024
    ) -> OfflineDPOConfig {
        var config = OfflineDPOConfig(
            pairsPath: pairsPath, beta: lambda, iterations: iterations,
            learningRate: learningRate, batchSize: batchSize, maxSeqLen: maxSeqLen
        )
        config.algorithm = .orpo
        config.referenceFree = true
        return config
    }

    public static func simpo(
        pairsPath: String,
        beta: Float = 2.0,
        gamma: Float = 0.5,
        iterations: Int = 50,
        learningRate: Float = 5e-5,
        batchSize: Int = 2
    ) -> OfflineDPOConfig {
        var config = OfflineDPOConfig(
            pairsPath: pairsPath, beta: beta, iterations: iterations,
            learningRate: learningRate, batchSize: batchSize
        )
        config.algorithm = .simpo
        config.simpoGamma = gamma
        config.referenceFree = true
        return config
    }

    public static func kto(
        dataPath: String,
        beta: Float = 0.1,
        desirableWeight: Float = 1.0,
        undesirableWeight: Float = 1.0,
        iterations: Int = 50,
        learningRate: Float = 5e-5
    ) -> OfflineDPOConfig {
        var config = OfflineDPOConfig(
            pairsPath: dataPath, beta: beta, iterations: iterations, learningRate: learningRate
        )
        config.algorithm = .kto
        config.ktoDesirableWeight = desirableWeight
        config.ktoUndesirableWeight = undesirableWeight
        return config
    }

    public func validate(prefix: String = "dpo") throws(BasaltError) {
        guard !pairsPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): pairsPath cannot be empty")
        }
        if algorithm == .kto && referenceFree {
            throw .invalidRequestStructure(details: "\(prefix): kto requires reference log-probabilities and cannot set referenceFree")
        }
        try ConfigBounds.requirePositive(beta, max: 100, name: "beta", prefix: prefix)
        try ConfigBounds.requireInt(iterations, in: 1 ... 10_000, name: "iterations", prefix: prefix)
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: prefix)
        try ConfigBounds.requireInt(batchSize, in: 1 ... 64, name: "batchSize", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        try ConfigBounds.requireHalfOpen(labelSmoothing, in: 0.0 ..< 0.5, name: "labelSmoothing", prefix: prefix)
        try ConfigBounds.requireNonNegative(simpoGamma, max: 100, name: "simpoGamma", prefix: prefix)
        try ConfigBounds.requirePositive(ktoDesirableWeight, max: 100, name: "ktoDesirableWeight", prefix: prefix)
        try ConfigBounds.requirePositive(ktoUndesirableWeight, max: 100, name: "ktoUndesirableWeight", prefix: prefix)
        try ConfigBounds.requirePositive(maxGradNorm, max: Float.greatestFiniteMagnitude, name: "maxGradNorm", prefix: prefix)
        try ConfigBounds.requireNonNegative(weightDecay, max: Float.greatestFiniteMagnitude, name: "weightDecay", prefix: prefix)
        try ConfigBounds.requirePositive(maxSharpeningTax, max: 1, name: "maxSharpeningTax", prefix: prefix)
        try ConfigBounds.requireNonNegative(minEntropy, max: Float.greatestFiniteMagnitude, name: "minEntropy", prefix: prefix)
        try ConfigBounds.requireInt(entropyCheckEvery, in: 1 ... 10_000, name: "entropyCheckEvery", prefix: prefix)
        if let ktoZ0EMADecay {
            try ConfigBounds.requireOpenUnit(ktoZ0EMADecay, name: "ktoZ0EMADecay", prefix: prefix)
        }
        try effectiveMethod.validate(prefix: prefix)
        try effectiveOptimizerOptions.validateAdapterCompatible(prefix: prefix)
        try qat?.validate(prefix: prefix)
        try chunked.validate(prefix: prefix)
        if let rubricPath, rubricPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .invalidRequestStructure(details: "\(prefix): rubricPath cannot be empty")
        }
        try rubric?.validate(prefix: prefix)
        if let minRubricMargin {
            try ConfigBounds.requireNonNegative(minRubricMargin, max: 1000, name: "minRubricMargin", prefix: prefix)
        }
    }
}

public struct OfflineDPOReport: Sendable, Equatable, Codable {
    public var losses: [Float] = []
    public var meanMarginBefore: Float = 0
    public var meanMarginAfter: Float = 0
    public var preferenceAccuracyBefore: Float = 0
    public var preferenceAccuracyAfter: Float = 0
    public var klDivergence: Float = 0
    public var outputPath: String = ""
    public var gatePassed: Bool?
    public var stabilitySummary: TrainingStabilitySummary?
    public var entropyBefore: Float?
    public var entropyAfter: Float?
    public var sharpeningTax: Float?
    public var rubricFilteredPairs: Int?
    public var rubricMeanMargin: Float?

    public init(outputPath: String = "") {
        self.outputPath = outputPath
    }
}

public enum GRPOLossType: String, Sendable, Equatable, Codable, CaseIterable {
    case grpo
    case dapo
}

public struct GRPOClipBounds: Sendable, Equatable, Codable {
    public var low: Float
    public var high: Float

    public init(low: Float, high: Float) {
        self.low = low
        self.high = high
    }
}

public struct GRPOConfig: Sendable, Equatable {
    public var groupSize: Int = 4
    public var betaKL: Float = 0.04
    public var clipEpsilon: Float = 0.2
    public var clipEpsilonHigh: Float?
    public var lossType: GRPOLossType = .grpo
    public var dynamicSampling: Bool = false
    public var maxDynamicResampleAttempts: Int = 3
    public var samePromptRetries: Int = 1
    public var overlongCacheLength: Int = 0
    public var overlongMaxLength: Int?
    public var advantageEstimator: GRPOAdvantageEstimator = .grpo
    public var verifier: RLVRVerifierKind = .arithmetic
    public var formatRewardWeight: Float = 0.0
    public var enableThinking: Bool = false
    public var sandboxImage: String?
    public var allowCodeSandbox: Bool = false
    public var rubricPath: String?
    public var rubric: RubricDefinition?
    public var rounds: Int = 8
    public var ppoEpochs: Int = 2
    public var maxTokens: Int = 64
    public var temperature: Float = 0.7
    public var learningRate: Float = 5e-5
    public var seed: UInt64 = 42
    public var tasks: TrainingTasks = .arithmetic(count: 8, seed: 42)
    public var rank: Int = 16
    public var layers: [Int]?
    public var method: AdapterMethod?
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var maxGradNorm: Float = 1.0
    public var weightDecay: Float = 0.01
    public var initialAdapterPath: String?
    public var assumeResidualBase: Bool?
    public var output: String?
    public var gate: GateRequest = GateRequest(heldOut: CorpusTrainRequest.defaultHeldOutPrompts)
    public var applyOverlay: Bool = false
    public var stabilityTelemetryEvery: Int?
    public var qat: QATTrainConfig? = nil
    public var chunked: ChunkedTrainingOptions = .disabled

    public var effectiveClipEpsilonHigh: Float {
        clipEpsilonHigh ?? (lossType == .dapo ? max(clipEpsilon, 0.28) : clipEpsilon)
    }
    public var clipBounds: GRPOClipBounds {
        GRPOClipBounds(low: clipEpsilon, high: effectiveClipEpsilonHigh)
    }
    public var effectiveOverlongMaxLength: Int { overlongMaxLength ?? maxTokens }
    public var effectiveMethod: AdapterMethod { method ?? .lora(rank: rank) }
    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        resolved.kind = optimizer
        resolved.weightDecay = weightDecay
        return resolved
    }

    public init(
        groupSize: Int = 4,
        betaKL: Float = 0.04,
        clipEpsilon: Float = 0.2,
        rounds: Int = 8,
        learningRate: Float = 5e-5,
        seed: UInt64 = 42
    ) {
        self.groupSize = groupSize
        self.betaKL = betaKL
        self.clipEpsilon = clipEpsilon
        self.rounds = rounds
        self.learningRate = learningRate
        self.seed = seed
    }

    public static func dapo(
        groupSize: Int = 8,
        rounds: Int = 8,
        maxTokens: Int = 64,
        learningRate: Float = 5e-5,
        overlongCacheLength: Int? = nil,
        seed: UInt64 = 42
    ) -> GRPOConfig {
        var config = GRPOConfig(
            groupSize: groupSize,
            betaKL: 0.0,
            clipEpsilon: 0.2,
            rounds: rounds,
            learningRate: learningRate,
            seed: seed
        )
        config.maxTokens = maxTokens
        config.lossType = .dapo
        config.clipEpsilonHigh = 0.28
        config.dynamicSampling = true
        config.maxDynamicResampleAttempts = 3
        config.overlongCacheLength = overlongCacheLength ?? max(1, maxTokens / 4)
        return config
    }

    public func validate(prefix: String = "grpo") throws(BasaltError) {
        try ConfigBounds.requireInt(groupSize, in: 2 ... 64, name: "groupSize", prefix: prefix)
        try ConfigBounds.requireNonNegative(betaKL, max: 100, name: "betaKL", prefix: prefix)
        try ConfigBounds.requireOpenUnit(clipEpsilon, name: "clipEpsilon", prefix: prefix)
        try ConfigBounds.requireInt(rounds, in: 1 ... 10_000, name: "rounds", prefix: prefix)
        try ConfigBounds.requireInt(ppoEpochs, in: 1 ... 16, name: "ppoEpochs", prefix: prefix)
        try ConfigBounds.requireInt(maxTokens, in: 1 ... 4096, name: "maxTokens", prefix: prefix)
        try ConfigBounds.requirePositive(temperature, max: 2, name: "temperature", prefix: prefix)
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: prefix)
        try ConfigBounds.requirePositive(maxGradNorm, max: Float.greatestFiniteMagnitude, name: "maxGradNorm", prefix: prefix)
        try ConfigBounds.requireNonNegative(weightDecay, max: Float.greatestFiniteMagnitude, name: "weightDecay", prefix: prefix)
        try validateDAPOOptions(prefix: prefix)
        try effectiveMethod.validate(prefix: prefix)
        try effectiveOptimizerOptions.validateAdapterCompatible(prefix: prefix)
        try qat?.validate(prefix: prefix)
        try chunked.validate(prefix: prefix)
        try validateRubricOptions(prefix: prefix)
    }

    private func validateRubricOptions(prefix: String) throws(BasaltError) {
        if let rubricPath, rubricPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .invalidRequestStructure(details: "\(prefix): rubricPath cannot be empty")
        }
        try rubric?.validate(prefix: prefix)
        if verifier == .rubric, rubric == nil, rubricPath == nil, case .arithmetic = tasks {
            throw .invalidRequestStructure(details: "\(prefix): verifier 'rubric' requires rubric or rubricPath (or task metadata.rubric)")
        }
    }

    private func validateDAPOOptions(prefix: String) throws(BasaltError) {
        if let high = clipEpsilonHigh {
            try ConfigBounds.requireOpenUnit(high, name: "clipEpsilonHigh", prefix: prefix)
            guard high >= clipEpsilon else {
                throw .invalidRequestStructure(details: "\(prefix): clipEpsilonHigh (\(high)) must be >= clipEpsilon (\(clipEpsilon))")
            }
        }
        try ConfigBounds.requireInt(maxDynamicResampleAttempts, in: 0 ... 16, name: "maxDynamicResampleAttempts", prefix: prefix)
        try ConfigBounds.requireInt(samePromptRetries, in: 0 ... 16, name: "samePromptRetries", prefix: prefix)
        try ConfigBounds.requireNonNegative(formatRewardWeight, max: 100, name: "formatRewardWeight", prefix: prefix)
        try ConfigBounds.requireInt(overlongCacheLength, in: 0 ... maxTokens, name: "overlongCacheLength", prefix: prefix)
        if let maxLen = overlongMaxLength {
            let lower = max(1, overlongCacheLength)
            try ConfigBounds.requireInt(maxLen, in: lower ... maxTokens, name: "overlongMaxLength", prefix: prefix)
        }
        if let image = sandboxImage {
            let trimmed = image.trimmingCharacters(in: .whitespacesAndNewlines)
            let pathHead = trimmed.split(separator: "@", maxSplits: 1)[0]
            let normalized = pathHead.contains("/") ? trimmed : "docker.io/library/\(trimmed)"
            guard let ref = try? ContainerImageRef.parse(normalized, defaultRegistry: "docker.io"),
                  ref.isPinnedDigest, ref.digest?.hasPrefix("sha256:") == true else {
                throw .invalidRequestStructure(details: "\(prefix): sandboxImage must use an @sha256: pinned digest")
            }
        }
    }
}

package enum ConfigBounds {
    package static func requireInt(_ value: Int, in range: ClosedRange<Int>, name: String, prefix: String) throws(BasaltError) {
        guard range.contains(value) else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be in \(range)")
        }
    }

    package static func requirePositive(_ value: Float, max upper: Float, name: String, prefix: String) throws(BasaltError) {
        guard value.isFinite, value > 0, value <= upper else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be finite and in (0, \(upper)]")
        }
    }

    package static func requireNonNegative(_ value: Float, max upper: Float, name: String, prefix: String) throws(BasaltError) {
        guard value.isFinite, value >= 0, value <= upper else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be finite and in [0, \(upper)]")
        }
    }

    package static func requireHalfOpen(_ value: Float, in range: Range<Float>, name: String, prefix: String) throws(BasaltError) {
        guard value.isFinite, range.contains(value) else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be in [\(range.lowerBound), \(range.upperBound))")
        }
    }

    package static func requireOpenUnit(_ value: Float, name: String, prefix: String) throws(BasaltError) {
        guard value.isFinite, value > 0, value < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be in (0, 1)")
        }
    }
}

public struct GRPOReport: Sendable, Equatable {
    public var losses: [Float] = []
    public var meanRewards: [Float] = []
    public var accuracyBefore: Float = 0
    public var accuracyAfter: Float = 0
    public var meanKL: Float = 0
    public var updatesApplied: Int = 0
    public var skippedGroups: Int = 0
    public var dynamicResamples: Int = 0
    public var uniquePromptsEvaluated: Int = 0
    public var gatePassed: Bool = false
    public var outputPath: String = ""
    public var stabilitySummary: TrainingStabilitySummary?

    public init(outputPath: String = "") {
        self.outputPath = outputPath
    }
}

public enum GRPOAdvantage {
    public static func normalize(rewards: [Float], eps: Float = 1e-6) -> [Float] {
        guard !rewards.isEmpty else { return [] }
        guard rewards.allSatisfy(\.isFinite) else {
            return Array(repeating: Float(0), count: rewards.count)
        }
        let count = Double(rewards.count)
        let mean = rewards.reduce(0.0) { $0 + Double($1) } / count
        let variance = rewards.reduce(0.0) { acc, value in
            let diff = Double(value) - mean
            return acc + diff * diff
        } / count
        let std = variance.squareRoot()
        let floor = Double(max(eps, 1e-12))
        guard std.isFinite, std >= floor else {
            return Array(repeating: Float(0), count: rewards.count)
        }
        return rewards.map { Float((Double($0) - mean) / std) }
    }

    public static func hasNonZeroVariance(rewards: [Float], eps: Float = 1e-6) -> Bool {
        normalize(rewards: rewards, eps: eps).contains { $0 != 0 }
    }

    public static func overlongPenalty(length: Int, maxLength: Int, cacheLength: Int) -> Float {
        guard cacheLength > 0, maxLength > 0 else { return 0 }
        let softStart = max(0, maxLength - cacheLength)
        if length <= softStart { return 0 }
        if length > maxLength { return -1 }
        return Float(softStart - length) / Float(cacheLength)
    }

    public static func applyOverlongShaping(
        rewards: [Float],
        lengths: [Int],
        maxLength: Int,
        cacheLength: Int
    ) -> [Float] {
        guard cacheLength > 0, rewards.count == lengths.count else { return rewards }
        return zip(rewards, lengths).map { reward, length in
            reward + overlongPenalty(length: length, maxLength: maxLength, cacheLength: cacheLength)
        }
    }
}

public enum DPOMath {
    public static func loss(
        policyChosenLogp: Float,
        policyRejectedLogp: Float,
        refChosenLogp: Float,
        refRejectedLogp: Float,
        beta: Float,
        labelSmoothing: Float = 0.0
    ) -> (loss: Float, margin: Float, chosenReward: Float, rejectedReward: Float) {
        let chosenReward = beta * (policyChosenLogp - refChosenLogp)
        let rejectedReward = beta * (policyRejectedLogp - refRejectedLogp)
        let margin = chosenReward - rejectedReward
        let primary = negLogSigmoid(margin)
        let smoothLoss: Float
        if labelSmoothing > 0 {
            smoothLoss = (1.0 - labelSmoothing) * primary + labelSmoothing * negLogSigmoid(-margin)
        } else {
            smoothLoss = primary
        }
        return (loss: smoothLoss, margin: margin, chosenReward: chosenReward, rejectedReward: rejectedReward)
    }

    public static func negLogSigmoid(_ value: Float) -> Float {
        let x = Double(value)
        if x >= 0 {
            return Float(Foundation.log(1.0 + Foundation.exp(-x)))
        }
        return Float(-x + Foundation.log(1.0 + Foundation.exp(x)))
    }

    public static func schulmanKL(logPolicy: Float, logReference: Float) -> Float {
        let d = Double(logReference - logPolicy)
        guard d.isFinite else { return 0 }
        if abs(d) < 1e-5 {
            return Float(max(0.0, 0.5 * d * d + (d * d * d) / 6.0))
        }
        let clamped = min(d, 80.0)
        return Float(max(0.0, Foundation.exp(clamped) - d - 1.0))
    }
}
