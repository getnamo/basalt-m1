import Foundation

public enum QuantizedLRPolicy {
    public static let defaultQuantizedDivisor: Float = 40.0

    public static func effectiveLearningRate(
        baseLR: Float,
        weightBits: Int?,
        overrideDivisor: Float? = nil
    ) throws(BasaltError) -> Float {
        guard baseLR.isFinite, baseLR > 0 else {
            throw .invalidRequestStructure(details: "quantized LR policy: baseLR must be finite and positive")
        }
        if let overrideDivisor {
            guard overrideDivisor.isFinite, overrideDivisor > 0 else {
                throw .invalidRequestStructure(details: "quantized LR policy: overrideDivisor must be finite and positive")
            }
        }
        guard let weightBits, weightBits <= 8 else {
            return baseLR
        }
        guard weightBits >= 2 else {
            throw .invalidRequestStructure(details: "quantized LR policy: weightBits must be at least 2")
        }
        return baseLR / (overrideDivisor ?? defaultQuantizedDivisor)
    }

    public static func resolvedBitWidth(explicitBits: Int?, detectedBits: Int?) -> Int? {
        explicitBits ?? detectedBits
    }

    public static func unscaledQuantizedLoRAPlusWarning(
        learningRate: Float,
        loraPlusRatio: Float,
        explicitWeightBits: Int?,
        detectedWeightBits: Int?
    ) -> String? {
        guard explicitWeightBits == nil,
              let bits = detectedWeightBits,
              bits <= 8,
              learningRate.isFinite,
              loraPlusRatio.isFinite,
              learningRate * loraPlusRatio > 1e-3 else {
            return nil
        }
        let fastLR = learningRate * loraPlusRatio
        return "Training \(bits)-bit quantized weights with fast LR \(fastLR) (learningRate=\(learningRate) * loraPlusRatio=\(loraPlusRatio) > 1e-3) without --quantized-base-bits \(bits); pass --quantized-base-bits \(bits) to enable 40x LR scaling"
    }

    public static func recommendedBatchSize(parameterMillions: Double, quantized: Bool) -> Int {
        guard parameterMillions.isFinite, parameterMillions > 0 else { return 1 }
        if !quantized {
            return parameterMillions <= 100 ? 8 : (parameterMillions <= 300 ? 4 : 2)
        }
        if parameterMillions <= 100 { return 8 }
        if parameterMillions <= 300 { return 4 }
        if parameterMillions <= 900 { return 2 }
        return 1
    }
}

public struct AdaLoRAMatrixBudget: Sendable, Codable, Equatable {
    public var modulePath: String
    public var currentRank: Int
    public var minRank: Int
    public var maxRank: Int
    public var singularImportances: [Float]
    public var singularMeans: [Float]
    public var singularUncertainties: [Float]

    public init(
        modulePath: String,
        currentRank: Int,
        minRank: Int = 1,
        maxRank: Int = 64,
        singularImportances: [Float]
    ) {
        self.modulePath = modulePath
        self.currentRank = currentRank
        self.minRank = minRank
        self.maxRank = maxRank
        self.singularImportances = singularImportances
        self.singularMeans = []
        self.singularUncertainties = []
    }

    enum CodingKeys: String, CodingKey {
        case modulePath = "module_path"
        case currentRank = "current_rank"
        case minRank = "min_rank"
        case maxRank = "max_rank"
        case singularImportances = "singular_importances"
        case singularMeans = "singular_means"
        case singularUncertainties = "singular_uncertainties"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modulePath = try container.decode(String.self, forKey: .modulePath)
        currentRank = try container.decode(Int.self, forKey: .currentRank)
        minRank = try container.decode(Int.self, forKey: .minRank)
        maxRank = try container.decode(Int.self, forKey: .maxRank)
        singularImportances = try container.decode([Float].self, forKey: .singularImportances)
        singularMeans = try container.decodeIfPresent([Float].self, forKey: .singularMeans) ?? []
        singularUncertainties = try container.decodeIfPresent([Float].self, forKey: .singularUncertainties) ?? []
    }
}

public struct AdaLoRARankScheduleConfig: Sendable, Codable, Equatable {
    public var initRank: Int
    public var targetAverageRank: Int
    public var warmupSteps: Int
    public var pruneInterval: Int
    public var importanceBeta: Float
    public var uncertaintyBeta: Float
    public var finalPruneFraction: Float
    public var orthRegWeight: Float

    enum CodingKeys: String, CodingKey {
        case initRank
        case targetAverageRank
        case warmupSteps
        case pruneInterval
        case importanceBeta
        case uncertaintyBeta
        case finalPruneFraction
        case orthRegWeight
    }

    public init(
        initRank: Int = 16,
        targetAverageRank: Int = 8,
        warmupSteps: Int = 10,
        pruneInterval: Int = 10,
        importanceBeta: Float = 0.85
    ) {
        self.initRank = initRank
        self.targetAverageRank = targetAverageRank
        self.warmupSteps = warmupSteps
        self.pruneInterval = pruneInterval
        self.importanceBeta = importanceBeta
        self.uncertaintyBeta = 0.85
        self.finalPruneFraction = 0.8
        self.orthRegWeight = 0.05
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        initRank = try container.decode(Int.self, forKey: .initRank)
        targetAverageRank = try container.decode(Int.self, forKey: .targetAverageRank)
        warmupSteps = try container.decode(Int.self, forKey: .warmupSteps)
        pruneInterval = try container.decode(Int.self, forKey: .pruneInterval)
        importanceBeta = try container.decode(Float.self, forKey: .importanceBeta)
        uncertaintyBeta = try container.decodeIfPresent(Float.self, forKey: .uncertaintyBeta) ?? 0.85
        finalPruneFraction = try container.decodeIfPresent(Float.self, forKey: .finalPruneFraction) ?? 0.8
        orthRegWeight = try container.decodeIfPresent(Float.self, forKey: .orthRegWeight) ?? 0.05
    }

    public func validate() throws(BasaltError) {
        guard AdapterMethod.allowedRanks.contains(initRank) else {
            throw .invalidRequestStructure(details: "AdaLoRA: initRank must be in \(AdapterMethod.allowedRanks)")
        }
        guard (1 ... initRank).contains(targetAverageRank) else {
            throw .invalidRequestStructure(details: "AdaLoRA: targetAverageRank must lie in 1...\(initRank)")
        }
        guard warmupSteps >= 0, pruneInterval >= 1 else {
            throw .invalidRequestStructure(details: "AdaLoRA: warmupSteps must be >= 0 and pruneInterval >= 1")
        }
        guard importanceBeta.isFinite, (0.0 ..< 1.0).contains(importanceBeta) else {
            throw .invalidRequestStructure(details: "AdaLoRA: importanceBeta must lie in [0, 1)")
        }
        guard uncertaintyBeta.isFinite, (0.0 ..< 1.0).contains(uncertaintyBeta) else {
            throw .invalidRequestStructure(details: "AdaLoRA: uncertaintyBeta must lie in [0, 1)")
        }
        guard finalPruneFraction.isFinite, finalPruneFraction > 0.0, finalPruneFraction <= 1.0 else {
            throw .invalidRequestStructure(details: "AdaLoRA: finalPruneFraction must lie in (0, 1]")
        }
        guard orthRegWeight.isFinite, orthRegWeight >= 0.0 else {
            throw .invalidRequestStructure(details: "AdaLoRA: orthRegWeight must be finite and >= 0")
        }
    }
}

public enum AdaLoRARankScheduler {
    public static func updateImportance(
        previous: [Float],
        gradientSensitivity: [Float],
        beta: Float = 0.85
    ) -> [Float] {
        guard !gradientSensitivity.isEmpty else { return previous }
        let clampedBeta = min(0.999, max(0.0, beta.isFinite ? beta : 0.85))
        return gradientSensitivity.enumerated().map { idx, sens in
            let clean = abs(sens.isFinite ? sens : 0.0)
            let prev = idx < previous.count ? max(0.0, previous[idx]) : clean
            return clampedBeta * prev + (1.0 - clampedBeta) * clean
        }
    }

    public static func updateImportanceWithUncertainty(
        previousMean: [Float],
        previousUncertainty: [Float],
        sensitivity: [Float],
        beta1: Float = 0.85,
        beta2: Float = 0.85
    ) -> (mean: [Float], uncertainty: [Float], score: [Float]) {
        guard !sensitivity.isEmpty else {
            let count = max(previousMean.count, previousUncertainty.count)
            let scores = (0 ..< count).map { idx in
                let m = idx < previousMean.count ? max(0.0, previousMean[idx]) : 0.0
                let u = idx < previousUncertainty.count ? max(0.0, previousUncertainty[idx]) : 0.0
                return m * u
            }
            return (previousMean, previousUncertainty, scores)
        }
        let b1 = min(0.999, max(0.0, beta1.isFinite ? beta1 : 0.85))
        let b2 = min(0.999, max(0.0, beta2.isFinite ? beta2 : 0.85))
        var nextMean: [Float] = []
        var nextUncert: [Float] = []
        var nextScore: [Float] = []
        nextMean.reserveCapacity(sensitivity.count)
        nextUncert.reserveCapacity(sensitivity.count)
        nextScore.reserveCapacity(sensitivity.count)
        for (idx, sens) in sensitivity.enumerated() {
            let clean = abs(sens.isFinite ? sens : 0.0)
            let prevM = idx < previousMean.count ? max(0.0, previousMean[idx]) : 0.0
            let prevU = idx < previousUncertainty.count ? max(0.0, previousUncertainty[idx]) : 0.0
            let m = b1 * prevM + (1.0 - b1) * clean
            let u = b2 * prevU + (1.0 - b2) * abs(clean - m)
            nextMean.append(m)
            nextUncert.append(u)
            nextScore.append(m * u)
        }
        return (nextMean, nextUncert, nextScore)
    }

    public static func pruneToBudget(
        matrices: [AdaLoRAMatrixBudget],
        totalRankBudget: Int
    ) throws(BasaltError) -> [AdaLoRAMatrixBudget] {
        guard !matrices.isEmpty else { return [] }
        let minSum = matrices.reduce(0) { $0 + max(1, $1.minRank) }
        guard totalRankBudget >= minSum else {
            throw .invalidRequestStructure(details: "AdaLoRA: totalRankBudget (\(totalRankBudget)) < sum of minRanks (\(minSum))")
        }
        var allocated = matrices.map { max(1, min($0.minRank, $0.singularImportances.count)) }
        var remaining = max(0, totalRankBudget - allocated.reduce(0, +))
        var candidates: [(matrixIdx: Int, score: Float)] = []
        for (mIdx, matrix) in matrices.enumerated() {
            let sorted = matrix.singularImportances.map { max(0.0, $0.isFinite ? $0 : 0.0) }.sorted(by: >)
            let upper = min(matrix.maxRank, sorted.count)
            if allocated[mIdx] < upper {
                for rankIdx in allocated[mIdx] ..< upper {
                    candidates.append((mIdx, sorted[rankIdx]))
                }
            }
        }
        candidates.sort { $0.score > $1.score }
        for cand in candidates {
            guard remaining > 0 else { break }
            allocated[cand.matrixIdx] += 1
            remaining -= 1
        }
        return matrices.enumerated().map { idx, matrix in
            var next = matrix
            next.currentRank = allocated[idx]
            return next
        }
    }
}

public struct TwoStageSFTDPOPolicy: Sendable, Codable, Equatable {
    public var baseLearningRate: Float
    public var dpoLearningRateRatio: Float
    public var dpoBeta: Float
    public var freezeBaseWeights: Bool
    public var detachReferenceLogits: Bool
    public var dpoPairsPath: String?

    public init(
        baseLearningRate: Float = 1e-4,
        dpoLearningRateRatio: Float = 0.2,
        dpoBeta: Float = 0.1,
        freezeBaseWeights: Bool = true,
        detachReferenceLogits: Bool = true,
        dpoPairsPath: String? = nil
    ) {
        self.baseLearningRate = baseLearningRate
        self.dpoLearningRateRatio = dpoLearningRateRatio
        self.dpoBeta = dpoBeta
        self.freezeBaseWeights = freezeBaseWeights
        self.detachReferenceLogits = detachReferenceLogits
        self.dpoPairsPath = dpoPairsPath
    }

    public func resolvedStages(weightBits: Int?) throws(BasaltError) -> (sftLR: Float, dpoLR: Float, beta: Float) {
        guard dpoLearningRateRatio.isFinite, dpoLearningRateRatio > 0, dpoLearningRateRatio <= 1.0 else {
            throw .invalidRequestStructure(details: "SFT->DPO: dpoLearningRateRatio must lie in (0, 1]")
        }
        guard dpoBeta.isFinite, dpoBeta > 0 else {
            throw .invalidRequestStructure(details: "SFT->DPO: dpoBeta must be positive")
        }
        let sftLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: baseLearningRate, weightBits: weightBits)
        return (sftLR, sftLR * dpoLearningRateRatio, dpoBeta)
    }
}
