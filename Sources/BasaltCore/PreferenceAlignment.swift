import Foundation

public enum OfflinePreferenceAlgorithm: String, Sendable, Equatable, Codable, CaseIterable {
    case dpo
    case orpo
    case simpo
    case kto

    public var isReferenceFree: Bool {
        switch self {
        case .dpo, .kto: false
        case .orpo, .simpo: true
        }
    }
}

public struct KTOWeights: Sendable, Equatable, Codable {
    public var desirable: Float
    public var undesirable: Float

    public init(desirable: Float = 1.0, undesirable: Float = 1.0) {
        self.desirable = desirable
        self.undesirable = undesirable
    }
}

public struct BinaryFeedbackExample: Sendable, Equatable, Codable {
    public var prompt: String
    public var completion: String
    public var desirable: Bool

    public init(prompt: String, completion: String, desirable: Bool) {
        self.prompt = prompt
        self.completion = completion
        self.desirable = desirable
    }
}

public enum BinaryFeedbackLoader {
    public static func load(from path: String) throws(BasaltError) -> [BinaryFeedbackExample] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let text: String
        do {
            text = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "kto: cannot read binary feedback file \(url.path)")
        }
        return try parse(jsonl: text, sourceName: url.lastPathComponent)
    }

    public static func parse(jsonl: String, sourceName: String = "kto.jsonl") throws(BasaltError) -> [BinaryFeedbackExample] {
        let lines = jsonl.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        var examples: [BinaryFeedbackExample] = []
        examples.reserveCapacity(lines.count)
        for (index, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            examples.append(contentsOf: try parseLine(trimmed, lineNumber: index + 1, sourceName: sourceName))
        }
        guard !examples.isEmpty else {
            throw .invalidRequestStructure(details: "kto: binary feedback file \(sourceName) is empty")
        }
        return examples
    }

    private static func parseLine(_ line: String, lineNumber: Int, sourceName: String) throws(BasaltError) -> [BinaryFeedbackExample] {
        guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
            throw .invalidRequestStructure(details: "kto: line \(lineNumber) of \(sourceName) is not a JSON object")
        }
        guard let prompt = PreferencePairsLoader.extractPrompt(from: object) else {
            throw .invalidRequestStructure(details: "kto: line \(lineNumber) of \(sourceName) is missing a non-empty prompt or messages field")
        }
        if let completion = PreferencePairsLoader.extractText(from: object["completion"] ?? object["response"] ?? object["output"]) {
            guard let label = extractDesirable(from: object["label"] ?? object["desirable"]) else {
                throw .invalidRequestStructure(details: "kto: line \(lineNumber) of \(sourceName) has missing or invalid boolean label")
            }
            return [BinaryFeedbackExample(prompt: prompt, completion: completion, desirable: label)]
        }
        if let chosen = PreferencePairsLoader.extractText(from: object["chosen"]),
           let rejected = PreferencePairsLoader.extractText(from: object["rejected"]) {
            return [
                BinaryFeedbackExample(prompt: prompt, completion: chosen, desirable: true),
                BinaryFeedbackExample(prompt: prompt, completion: rejected, desirable: false),
            ]
        }
        throw .invalidRequestStructure(details: "kto: line \(lineNumber) of \(sourceName) is missing completion and label")
    }

    private static func extractDesirable(from value: Any?) -> Bool? {
        if let num = value as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() { return num.boolValue }
            if num.intValue == 1, num.doubleValue == 1.0 { return true }
            if num.intValue == 0, num.doubleValue == 0.0 { return false }
            return nil
        }
        if let text = (value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            switch text {
            case "true", "1", "yes", "good", "desirable", "chosen": return true
            case "false", "0", "no", "bad", "undesirable", "rejected": return false
            default: return nil
            }
        }
        return nil
    }
}

public enum ORPOMath {
    public static func logOdds(meanLogProb: Float) -> Float {
        let clamped = min(Double(meanLogProb), -1e-6)
        if clamped < -30.0 { return Float(clamped) }
        let oneMinusP = max(1e-6, 1.0 - Foundation.exp(clamped))
        return Float(Double(meanLogProb) - Foundation.log(oneMinusP))
    }

    public static func loss(
        policyChosenMeanLogp: Float,
        policyRejectedMeanLogp: Float,
        lambda: Float
    ) -> (loss: Float, sftLoss: Float, logOddsRatio: Float) {
        let sftLoss = -policyChosenMeanLogp
        let logOR = logOdds(meanLogProb: policyChosenMeanLogp) - logOdds(meanLogProb: policyRejectedMeanLogp)
        let ratioLoss = DPOMath.negLogSigmoid(logOR)
        return (loss: sftLoss + lambda * ratioLoss, sftLoss: sftLoss, logOddsRatio: logOR)
    }
}

public enum SimPOMath {
    public static func loss(
        policyChosenMeanLogp: Float,
        policyRejectedMeanLogp: Float,
        beta: Float,
        gamma: Float,
        labelSmoothing: Float = 0.0
    ) -> (loss: Float, margin: Float, chosenReward: Float, rejectedReward: Float) {
        let chosenReward = beta * policyChosenMeanLogp
        let rejectedReward = beta * policyRejectedMeanLogp
        let margin = chosenReward - rejectedReward
        let scaled = margin - gamma
        let primary = DPOMath.negLogSigmoid(scaled)
        let totalLoss = labelSmoothing > 0
            ? (1.0 - labelSmoothing) * primary + labelSmoothing * DPOMath.negLogSigmoid(-scaled)
            : primary
        return (loss: totalLoss, margin: margin, chosenReward: chosenReward, rejectedReward: rejectedReward)
    }
}

public enum KTOMath {
    public static func referenceKLBaseline(logRatios: [Float]) -> Float {
        guard logRatios.count >= 2 else { return 0 }
        let mean = logRatios.reduce(Float(0), +) / Float(logRatios.count)
        return mean.isFinite ? max(0, mean) : 0
    }

    public static func emaKLBaseline(previousZ0: Float, logRatios: [Float], decay: Float) -> Float {
        guard !logRatios.isEmpty else { return max(0, previousZ0) }
        let mean = logRatios.reduce(Float(0), +) / Float(logRatios.count)
        let current = mean.isFinite ? max(0, mean) : 0
        let prev = previousZ0.isFinite ? max(0, previousZ0) : 0
        let next = decay * prev + (1.0 - decay) * current
        return next.isFinite ? max(0, next) : 0
    }

    public static func exampleLoss(
        policyLogp: Float,
        refLogp: Float,
        desirable: Bool,
        beta: Float,
        z0: Float,
        weight: Float = 1.0
    ) -> (loss: Float, reward: Float) {
        let reward = policyLogp - refLogp
        let signed = desirable ? beta * (reward - z0) : beta * (z0 - reward)
        return (loss: weight * sigmoidComplement(signed), reward: reward)
    }

    public static func batchLoss(
        policyLogps: [Float],
        refLogps: [Float],
        desirable: [Bool],
        beta: Float,
        desirableWeight: Float = 1.0,
        undesirableWeight: Float = 1.0
    ) -> (loss: Float, z0: Float, meanReward: Float) {
        let count = min(policyLogps.count, min(refLogps.count, desirable.count))
        guard count > 0 else { return (0, 0, 0) }
        let logRatios = (0 ..< count).map { policyLogps[$0] - refLogps[$0] }
        let z0 = referenceKLBaseline(logRatios: logRatios)
        var lossSum: Float = 0
        var rewardSum: Float = 0
        for index in 0 ..< count {
            let weight = desirable[index] ? desirableWeight : undesirableWeight
            let step = exampleLoss(
                policyLogp: policyLogps[index],
                refLogp: refLogps[index],
                desirable: desirable[index],
                beta: beta,
                z0: z0,
                weight: weight
            )
            lossSum += step.loss
            rewardSum += step.reward
        }
        return (loss: lossSum / Float(count), z0: z0, meanReward: rewardSum / Float(count))
    }

    private static func sigmoidComplement(_ value: Float) -> Float {
        let x = Double(value)
        if x >= 0 {
            return Float(Foundation.exp(-x) / (1.0 + Foundation.exp(-x)))
        }
        return Float(1.0 / (1.0 + Foundation.exp(x)))
    }
}
