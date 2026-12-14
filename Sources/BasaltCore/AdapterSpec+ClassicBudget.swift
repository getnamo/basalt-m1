import Foundation

extension AdapterMethod {
    public var fineTuneTypeIdentifier: String {
        switch self {
        case .lora: "lora"
        case .dora: "dora"
        case .qalora: "qalora"
        case .adalora: "adalora"
        case .phm: "phm"
        case .oft: "oft"
        case .moeLoRA: "moe_lora"
        case .vera, .fourierFT, .hira, .rora, .lrLoRA, .red, .bitFit, .sparse: fineTuneType
        case .ia3: "ia3"
        case .softPrompt(let cfg): cfg.variant.rawValue
        case .bottleneck(let cfg): cfg.variant.rawValue
        }
    }

    public var isMergeable: Bool {
        switch self {
        case .softPrompt, .bottleneck: false
        case .lora, .dora, .qalora, .adalora, .phm, .oft, .moeLoRA,
             .vera, .fourierFT, .hira, .rora, .lrLoRA, .red, .bitFit, .sparse, .ia3: true
        }
    }

    public var isSoftPromptFamily: Bool {
        if case .softPrompt = self { return true }
        return false
    }

    public var isCoDesignGraphAdapter: Bool {
        switch self {
        case .softPrompt: true
        case .bottleneck(let cfg): cfg.variant == .mam || cfg.variant == .unipelt
        default: false
        }
    }

    public var effectiveRankHint: Int {
        if let basis = alternativeBasis { return basis.effectiveRankValue }
        return switch self {
        case .lora(let r, _), .dora(let r, _), .adalora(let r, _, _), .qalora(let r, _, _): r
        case .phm(_, let r, _, _): r
        case .oft(let b, _, _): b
        case .moeLoRA(let cfg): cfg.rank
        case .ia3: 1
        case .softPrompt(let cfg): cfg.length
        case .bottleneck(let cfg): cfg.bottleneckDim
        default: 1
        }
    }

    public func matchingIA3(projections: [(inputDim: Int, outputDim: Int)]) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        _ = try Self.validatedProjections(projections)
        let candidate = AdapterMethod.ia3(IA3Config())
        try candidate.validate(prefix: "adapter")
        return candidate
    }

    public func matchingSoftPrompt(
        variant: SoftPromptVariant,
        reparamHiddenDim: Int? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let hiddenDim = valid[0].inputDim
        let kvDim = valid[0].outputDim
        let perTokenCost = variant == .prefixTuning ? max(1, 2 * valid.count * kvDim) : max(1, hiddenDim)
        let matchedLength = min(
            SoftPromptConfig.allowedLengthRange.upperBound,
            max(SoftPromptConfig.allowedLengthRange.lowerBound, (budget + perTokenCost / 2) / perTokenCost)
        )
        let candidate = AdapterMethod.softPrompt(SoftPromptConfig(
            variant: variant,
            length: matchedLength,
            reparamHiddenDim: reparamHiddenDim
        ))
        try candidate.validate(prefix: "adapter")
        return candidate
    }

    public func matchingBottleneck(
        variant: BottleneckVariant,
        scaling: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let hiddenDim = valid[0].inputDim
        let blockCount = variant == .houlsby ? 2 : 1
        let perDimCost = max(1, valid.count * blockCount * (2 * hiddenDim + 1))
        let matchedDim = min(
            BottleneckAdapterConfig.allowedDimRange.upperBound,
            max(BottleneckAdapterConfig.allowedDimRange.lowerBound, (budget + perDimCost / 2) / perDimCost)
        )
        let candidate = AdapterMethod.bottleneck(BottleneckAdapterConfig(
            variant: variant,
            bottleneckDim: matchedDim,
            scaling: scaling
        ))
        try candidate.validate(prefix: "adapter")
        return candidate
    }
}
