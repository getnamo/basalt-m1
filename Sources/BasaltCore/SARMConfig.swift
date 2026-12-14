import Foundation

public enum SARMSparsityMode: Sendable, Equatable, Codable {
    case topK(Int)
    case jumpReLU(Float)

    public static let jumpThresholdMin: Float = 1e-6
    public static let jumpThresholdMax: Float = 1e3

    public func validate(saeDim: Int, prefix: String = "sarm") throws(BasaltError) {
        switch self {
        case .topK(let k):
            try ConfigBounds.requireInt(k, in: 1 ... max(1, saeDim), name: "topK", prefix: prefix)
        case .jumpReLU(let threshold):
            guard threshold.isFinite, threshold >= Self.jumpThresholdMin, threshold <= Self.jumpThresholdMax else {
                throw .invalidRequestStructure(details: "\(prefix): jumpThreshold must be finite and in [\(Self.jumpThresholdMin), \(Self.jumpThresholdMax)]")
            }
        }
    }
}

public enum SARMTrainingStage: String, Sendable, Equatable, Codable, CaseIterable {
    case twoStage = "two_stage"
    case joint = "joint"
}

public struct SARMConfig: Sendable, Equatable, Codable {
    public static let maxInputDim = 32_768
    public static let maxSAEDim = 65_536

    public var inputDim: Int
    public var saeDim: Int
    public var sparsityMode: SARMSparsityMode
    public var reconWeight: Float
    public var l1Weight: Float

    public init(inputDim: Int, saeDim: Int, sparsityMode: SARMSparsityMode = .topK(32), reconWeight: Float = 1.0, l1Weight: Float = 1e-3) {
        (self.inputDim, self.saeDim, self.sparsityMode, self.reconWeight, self.l1Weight) = (inputDim, saeDim, sparsityMode, reconWeight, l1Weight)
    }

    public func validate(prefix: String = "sarm") throws(BasaltError) {
        try ConfigBounds.requireInt(inputDim, in: 1 ... Self.maxInputDim, name: "inputDim", prefix: prefix)
        try ConfigBounds.requireInt(saeDim, in: 1 ... Self.maxSAEDim, name: "saeDim", prefix: prefix)
        try sparsityMode.validate(saeDim: saeDim, prefix: prefix)
        try ConfigBounds.requireNonNegative(reconWeight, max: 1_000, name: "reconWeight", prefix: prefix)
        try ConfigBounds.requireNonNegative(l1Weight, max: 1_000, name: "l1Weight", prefix: prefix)
    }
}

public struct SARMTrainConfig: Sendable, Equatable, Codable {
    public var pairsPath: String
    public var saeDim: Int = 1024
    public var sparsityMode: SARMSparsityMode = .topK(32)
    public var stage: SARMTrainingStage = .twoStage
    public var saeIterations: Int = 50
    public var iterations: Int = 50
    public var learningRate: Float = 1e-3
    public var batchSize: Int = 4
    public var maxSeqLen: Int = 1024
    public var reconWeight: Float = 1.0
    public var l1Weight: Float = 1e-3
    public var weightDecay: Float = 0.01
    public var maxGradNorm: Float = 1.0
    public var seed: UInt64 = 42
    public var output: String?

    public init(pairsPath: String, saeDim: Int = 1024, sparsityMode: SARMSparsityMode = .topK(32), stage: SARMTrainingStage = .twoStage, iterations: Int = 50, learningRate: Float = 1e-3) {
        self.pairsPath = pairsPath
        self.saeDim = saeDim
        self.sparsityMode = sparsityMode
        self.stage = stage
        self.saeIterations = iterations
        self.iterations = iterations
        self.learningRate = learningRate
    }

    public func headConfig(inputDim: Int) -> SARMConfig {
        SARMConfig(inputDim: inputDim, saeDim: saeDim, sparsityMode: sparsityMode, reconWeight: reconWeight, l1Weight: l1Weight)
    }

    public func validate(prefix: String = "sarm") throws(BasaltError) {
        guard !pairsPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): pairsPath cannot be empty")
        }
        try ConfigBounds.requireInt(saeDim, in: 1 ... SARMConfig.maxSAEDim, name: "saeDim", prefix: prefix)
        try sparsityMode.validate(saeDim: saeDim, prefix: prefix)
        try ConfigBounds.requireInt(saeIterations, in: 1 ... 10_000, name: "saeIterations", prefix: prefix)
        try ConfigBounds.requireInt(iterations, in: 1 ... 10_000, name: "iterations", prefix: prefix)
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: prefix)
        try ConfigBounds.requireInt(batchSize, in: 1 ... 64, name: "batchSize", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        try ConfigBounds.requireNonNegative(reconWeight, max: 1_000, name: "reconWeight", prefix: prefix)
        try ConfigBounds.requireNonNegative(l1Weight, max: 1_000, name: "l1Weight", prefix: prefix)
        try ConfigBounds.requireNonNegative(weightDecay, max: Float.greatestFiniteMagnitude, name: "weightDecay", prefix: prefix)
        try ConfigBounds.requirePositive(maxGradNorm, max: Float.greatestFiniteMagnitude, name: "maxGradNorm", prefix: prefix)
    }
}

public struct SARMTrainReport: Sendable, Equatable, Codable {
    public var stage: SARMTrainingStage
    public var saeDim: Int
    public var saeLosses: [Float] = []
    public var rewardLosses: [Float] = []
    public var accuracyBefore: Float = 0
    public var accuracyAfter: Float = 0
    public var meanMarginBefore: Float = 0
    public var meanMarginAfter: Float = 0
    public var meanActiveFeatures: Double = 0
    public var deadFeatureFraction: Double = 0
    public var reconstructionMSE: Double = 0
    public var outputPath: String = ""

    public init(stage: SARMTrainingStage, saeDim: Int, outputPath: String = "") {
        (self.stage, self.saeDim, self.outputPath) = (stage, saeDim, outputPath)
    }
}

public struct SARMAttributeRequest: Sendable, Equatable, Codable {
    public var prompt: String
    public var response: String?
    public var headPath: String
    public var topK: Int = 16
    public var overrides: [SARMFeatureOverride] = []
    public var maxSeqLen: Int = 1024

    public init(prompt: String, response: String? = nil, headPath: String, topK: Int = 16, overrides: [SARMFeatureOverride] = [], maxSeqLen: Int = 1024) {
        (self.prompt, self.response, self.headPath, self.topK, self.overrides, self.maxSeqLen) = (prompt, response, headPath, topK, overrides, maxSeqLen)
    }

    public func validate(prefix: String = "sarm") throws(BasaltError) {
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): prompt cannot be empty")
        }
        guard !headPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): headPath cannot be empty")
        }
        try ConfigBounds.requireInt(topK, in: 1 ... SARMFeatureOverrideParser.maxOverrides, name: "topK", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        _ = try SARMFeatureOverrideParser.validate(overrides, prefix: prefix)
    }
}

public struct SARMSteerRequest: Sendable, Equatable, Codable {
    public var headPath: String
    public var overrides: [SARMFeatureOverride]
    public var prompt: String?
    public var response: String?
    public var topK: Int = 16
    public var clear: Bool = false
    public var maxSeqLen: Int = 1024

    public init(headPath: String, overrides: [SARMFeatureOverride] = [], prompt: String? = nil, response: String? = nil, topK: Int = 16, clear: Bool = false) {
        (self.headPath, self.overrides, self.prompt, self.response, self.topK, self.clear) = (headPath, overrides, prompt, response, topK, clear)
    }

    public func validate(prefix: String = "sarm") throws(BasaltError) {
        guard !headPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): headPath cannot be empty")
        }
        if !clear && overrides.isEmpty {
            throw .invalidRequestStructure(details: "\(prefix): provide at least one feature override or set clear=true")
        }
        if clear && !overrides.isEmpty {
            throw .invalidRequestStructure(details: "\(prefix): cannot provide overrides when clear=true")
        }
        try ConfigBounds.requireInt(topK, in: 1 ... SARMFeatureOverrideParser.maxOverrides, name: "topK", prefix: prefix)
        try ConfigBounds.requireInt(maxSeqLen, in: 16 ... 32_768, name: "maxSeqLen", prefix: prefix)
        _ = try SARMFeatureOverrideParser.validate(overrides, prefix: prefix)
    }
}

public struct SARMSteerReport: Sendable, Equatable, Codable {
    public var headPath: String
    public var appliedOverrides: [SARMFeatureOverride]
    public var activeOverrideCount: Int
    public var modelEpoch: UInt64
    public var before: SARMFeatureAttribution?
    public var after: SARMFeatureAttribution?
    public var rewardDelta: Double?

    public init(headPath: String, appliedOverrides: [SARMFeatureOverride], activeOverrideCount: Int, modelEpoch: UInt64, before: SARMFeatureAttribution? = nil, after: SARMFeatureAttribution? = nil) {
        self.headPath = headPath
        self.appliedOverrides = appliedOverrides
        self.activeOverrideCount = activeOverrideCount
        self.modelEpoch = modelEpoch
        self.before = before
        self.after = after
        if let before, let after { self.rewardDelta = after.reward - before.reward }
    }
}

public enum SARMFeatureOverrideParser {
    public static let maxOverrides = 1_024

    public static func parse(_ spec: String, saeDim: Int? = nil, prefix: String = "sarm") throws(BasaltError) -> [SARMFeatureOverride] {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let parts = trimmed.split(separator: ",", omittingEmptySubsequences: false)
        guard parts.count <= maxOverrides else {
            throw .invalidRequestStructure(details: "\(prefix): at most \(maxOverrides) feature overrides are allowed")
        }
        var parsed: [SARMFeatureOverride] = []
        parsed.reserveCapacity(parts.count)
        for rawPart in parts {
            let entry = rawPart.trimmingCharacters(in: .whitespaces)
            let pair = entry.split(separator: "=", omittingEmptySubsequences: false)
            guard pair.count == 2,
                  let idx = Int(pair[0].trimmingCharacters(in: .whitespaces)),
                  let val = Float(pair[1].trimmingCharacters(in: .whitespaces)),
                  val.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): invalid feature override '\(entry)' (expected index=finiteFloat)")
            }
            parsed.append(SARMFeatureOverride(index: idx, value: val))
        }
        _ = try validate(parsed, saeDim: saeDim, prefix: prefix)
        return parsed
    }

    public static func validate(_ overrides: [SARMFeatureOverride], saeDim: Int? = nil, prefix: String = "sarm") throws(BasaltError) -> [Int: Float] {
        guard overrides.count <= maxOverrides else {
            throw .invalidRequestStructure(details: "\(prefix): at most \(maxOverrides) feature overrides are allowed")
        }
        let upper = saeDim ?? SARMConfig.maxSAEDim
        var map: [Int: Float] = [:]
        map.reserveCapacity(overrides.count)
        for item in overrides {
            guard item.index >= 0, item.index < upper else {
                throw .invalidRequestStructure(details: "\(prefix): feature index \(item.index) out of range 0..<\(upper)")
            }
            guard item.value.isFinite else {
                throw .invalidRequestStructure(details: "\(prefix): override value for feature \(item.index) must be finite")
            }
            guard map.updateValue(item.value, forKey: item.index) == nil else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate feature override index \(item.index)")
            }
        }
        return map
    }
}
