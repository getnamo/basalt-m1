import Foundation

extension AdapterMethod {
    public var alternativeBasis: (any AlternativeBasisConfig)? {
        switch self {
        case .vera(let config): config
        case .fourierFT(let config): config
        case .hira(let config): config
        case .rora(let config): config
        case .lrLoRA(let config): config
        case .red(let config): config
        case .bitFit(let config): config
        case .sparse(let config): config
        default: nil
        }
    }

    public var fineTuneType: String {
        if let sparse = sparseConfig { return sparse.kind.rawValue }
        if let legacy = legacyFineTuneType { return legacy }
        return alternativeFineTuneType
    }

    public var sparseConfig: SparseWeightConfig? {
        guard case .sparse(let config) = self else { return nil }
        return config
    }

    public var effectiveRankValue: Int {
        if let basis = alternativeBasis { return basis.effectiveRankValue }
        switch self {
        case .lora(let rank, _), .dora(let rank, _), .adalora(let rank, _, _): return rank
        case .phm(_, let rank, _, _): return rank
        case .oft(let blockSize, _, _): return blockSize
        case .moeLoRA(let config): return config.rank
        default: return 1
        }
    }

    private var legacyFineTuneType: String? {
        switch self {
        case .lora: "lora"
        case .dora: "dora"
        case .adalora: "adalora"
        case .phm: "phm"
        case .oft: "oft"
        case .moeLoRA: "moe_lora"
        default: nil
        }
    }

    private var alternativeFineTuneType: String {
        switch self {
        case .vera: "vera"
        case .fourierFT: "fourierft"
        case .hira: "hira"
        case .rora: "rora"
        case .lrLoRA: "lrlora"
        case .red: "red"
        case .bitFit: "bitfit"
        default: "lora"
        }
    }
}
