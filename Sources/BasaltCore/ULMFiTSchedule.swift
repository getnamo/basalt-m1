import Foundation

public struct STLRConfig: Sendable, Codable, Equatable {
    public static let defaultCutFrac = 0.1
    public static let defaultRatio = 32.0

    public var cutFrac: Double
    public var ratio: Double

    public init(cutFrac: Double = defaultCutFrac, ratio: Double = defaultRatio) {
        self.cutFrac = cutFrac
        self.ratio = ratio
    }

    public func validate(prefix: String = "ulmfit.stlr") throws(BasaltError) {
        guard cutFrac.isFinite, cutFrac > 0, cutFrac < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): cutFrac must lie strictly in (0, 1)")
        }
        guard ratio.isFinite, ratio >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): ratio must be finite and >= 1")
        }
    }

    public func cutStep(totalSteps: Int) -> Int {
        max(1, Int(floor(Double(max(1, totalSteps)) * cutFrac)))
    }

    public func rate(step: Int, totalSteps: Int, maxLearningRate: Double) -> Double {
        let clampedTotal = max(1, totalSteps)
        let cut = min(clampedTotal, cutStep(totalSteps: clampedTotal))
        let t = max(0, min(step, clampedTotal))
        let proportion: Double
        if t < cut {
            proportion = Double(t) / Double(cut)
        } else {
            let decaySteps = max(1, clampedTotal - cut)
            proportion = max(0.0, 1.0 - Double(t - cut) / Double(decaySteps))
        }
        return maxLearningRate * (1.0 + proportion * (ratio - 1.0)) / ratio
    }
}

public struct DiscriminativeLRConfig: Sendable, Codable, Equatable {
    public static let defaultDivisor = 2.6

    public var divisor: Double

    public init(divisor: Double = defaultDivisor) {
        self.divisor = divisor
    }

    public func validate(prefix: String = "ulmfit.discriminative") throws(BasaltError) {
        guard divisor.isFinite, divisor >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): divisor must be finite and >= 1")
        }
    }

    public func learningRate(depth: Int, topDepth: Int, topLearningRate: Double) -> Double {
        let top = max(0, topDepth)
        let clamped = max(0, min(top, depth))
        let exponent = Double(top - clamped)
        return topLearningRate / pow(divisor, exponent)
    }

    public static func depthBucket(forKey key: String, layerCount: Int) -> Int {
        let count = max(1, layerCount)
        let top = count + 1
        if let blockIndex = extractLayerIndex(from: key) {
            return max(0, min(count - 1, blockIndex)) + 1
        }
        if key.contains("lm_head")
            || key.contains("embed_out")
            || key.contains("soft_prompt")
            || key.contains("reparam_fc")
            || key.contains("per_layer_projection_norm")
            || key.hasSuffix(".norm.weight")
            || key.hasSuffix(".norm.bias")
            || key.contains(".norm.")
        {
            return top
        }
        if key.contains("embed") || key.contains("wte") || key.contains("per_layer_model_projection") {
            return 0
        }
        return count
    }

    private static func extractLayerIndex(from key: String) -> Int? {
        let markers = [".layers.", "layers.", ".blocks.", "blocks.", ".h.", "h."]
        for marker in markers {
            guard let range = key.range(of: marker) else { continue }
            let suffix = key[range.upperBound...]
            let digits = suffix.prefix(while: \.isNumber)
            if !digits.isEmpty, let index = Int(digits) {
                return index
            }
        }
        return nil
    }
}

public struct GradualUnfreezeConfig: Sendable, Codable, Equatable {
    public static let defaultEverySteps = 1

    public var everySteps: Int

    public init(everySteps: Int = defaultEverySteps) {
        self.everySteps = everySteps
    }

    public func validate(prefix: String = "ulmfit.gradual_unfreeze") throws(BasaltError) {
        guard everySteps >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): everySteps must be >= 1")
        }
    }

    public func unfrozenDepthFloor(step: Int, topDepth: Int, hasTopTrainable: Bool) -> Int {
        let stage = max(0, step) / max(1, everySteps)
        let top = max(0, topDepth)
        let anchor = hasTopTrainable ? top : max(0, top - 1)
        return max(0, anchor - stage)
    }

    public func unfrozenLayerIndices(
        step: Int,
        totalLayers: Int,
        startsAtTopBlock: Bool = false
    ) -> Range<Int> {
        guard totalLayers > 0 else { return 0..<0 }
        let topDepth = totalLayers + 1
        let floor = unfrozenDepthFloor(step: step, topDepth: topDepth, hasTopTrainable: !startsAtTopBlock)
        let firstBlock = max(0, min(totalLayers, floor - 1))
        return firstBlock..<totalLayers
    }
}

public struct ULMFiTConfig: Sendable, Codable, Equatable {
    public var stlr: STLRConfig?
    public var discriminative: DiscriminativeLRConfig?
    public var gradualUnfreeze: GradualUnfreezeConfig?

    public init(
        stlr: STLRConfig? = nil,
        discriminative: DiscriminativeLRConfig? = nil,
        gradualUnfreeze: GradualUnfreezeConfig? = nil
    ) {
        self.stlr = stlr
        self.discriminative = discriminative
        self.gradualUnfreeze = gradualUnfreeze
    }

    public var isEnabled: Bool {
        stlr != nil || discriminative != nil || gradualUnfreeze != nil
    }

    public func validate(prefix: String = "ulmfit") throws(BasaltError) {
        try stlr?.validate(prefix: "\(prefix).stlr")
        try discriminative?.validate(prefix: "\(prefix).discriminative")
        try gradualUnfreeze?.validate(prefix: "\(prefix).gradual_unfreeze")
    }
}
