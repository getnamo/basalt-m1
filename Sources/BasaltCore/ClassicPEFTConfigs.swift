import Foundation

public enum IA3Axis: String, Sendable, Codable, Equatable, CaseIterable {
    case output
    case input
}

public struct IA3Config: Sendable, Codable, Equatable {
    public static let defaultTargets = ["k_proj", "v_proj", "down_proj", "fc2", "w2"]
    public static let defaultFeedforwardSuffixes = ["down_proj", "fc2", "w2"]

    public var targets: [String]
    public var feedforwardSuffixes: [String]
    public var initScale: Float

    public init(
        targets: [String] = defaultTargets,
        feedforwardSuffixes: [String] = defaultFeedforwardSuffixes,
        initScale: Float = 1.0
    ) {
        self.targets = targets
        self.feedforwardSuffixes = feedforwardSuffixes
        self.initScale = initScale
    }

    public func validate(prefix: String = "ia3") throws(BasaltError) {
        guard !targets.isEmpty, targets.allSatisfy({ !$0.isEmpty }) else {
            throw .invalidRequestStructure(details: "\(prefix): targets must be non-empty strings")
        }
        guard initScale.isFinite, initScale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): initScale must be finite and > 0")
        }
    }

    public func axis(forKey key: String) -> IA3Axis {
        let leaf = key.split(separator: ".").last.map(String.init) ?? key
        return feedforwardSuffixes.contains(leaf) ? .input : .output
    }

    public func parameterCount(forKey key: String, inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0 else { return 0 }
        return axis(forKey: key) == .input ? inputDim : outputDim
    }
}

public enum SoftPromptVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case promptTuning = "prompt_tuning"
    case pTuning = "p_tuning"
    case prefixTuning = "prefix_tuning"

    public var cliName: String {
        switch self {
        case .promptTuning: "prompt-tuning"
        case .pTuning: "p-tuning"
        case .prefixTuning: "prefix-tuning"
        }
    }
}

public struct SoftPromptConfig: Sendable, Codable, Equatable {
    public static let allowedLengthRange = 1...512
    public static let allowedReparamRange = 8...4096
    public static let defaultLength = 20
    public static let defaultReparamHiddenDim = 128

    public var variant: SoftPromptVariant
    public var length: Int
    public var reparamHiddenDim: Int?
    public var initStd: Float

    public init(
        variant: SoftPromptVariant = .promptTuning,
        length: Int = defaultLength,
        reparamHiddenDim: Int? = nil,
        initStd: Float = 0.02
    ) {
        self.variant = variant
        self.length = length
        if let reparamHiddenDim {
            self.reparamHiddenDim = reparamHiddenDim
        } else {
            self.reparamHiddenDim = variant == .promptTuning ? nil : Self.defaultReparamHiddenDim
        }
        self.initStd = initStd
    }

    public func validate(prefix: String = "soft_prompt") throws(BasaltError) {
        guard Self.allowedLengthRange.contains(length) else {
            throw .invalidRequestStructure(details: "\(prefix): length must be in \(Self.allowedLengthRange)")
        }
        if let reparamHiddenDim {
            guard Self.allowedReparamRange.contains(reparamHiddenDim) else {
                throw .invalidRequestStructure(details: "\(prefix): reparamHiddenDim must be in \(Self.allowedReparamRange)")
            }
            if variant == .promptTuning {
                throw .invalidRequestStructure(details: "\(prefix): prompt-tuning does not use a reparameterization encoder; use p-tuning")
            }
        }
        guard initStd.isFinite, initStd >= 0, initStd <= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): initStd must be finite and in [0, 1]")
        }
    }

    public func materializedParameterCount(
        hiddenDim: Int,
        kvDimPerLayer: Int,
        layerCount: Int
    ) -> Int {
        guard hiddenDim > 0, layerCount > 0 else { return 0 }
        switch variant {
        case .promptTuning, .pTuning:
            return length * hiddenDim
        case .prefixTuning:
            return layerCount * 2 * length * max(0, kvDimPerLayer)
        }
    }
}

public enum BottleneckVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case houlsby = "adapter_h"
    case pfeiffer = "adapter_p"
    case mam = "mam"
    case unipelt = "unipelt"

    public var cliName: String {
        switch self {
        case .houlsby: "adapter-h"
        case .pfeiffer: "adapter-p"
        case .mam: "mam"
        case .unipelt: "unipelt"
        }
    }

    public var defaultTargets: [String] {
        switch self {
        case .houlsby: ["o_proj", "down_proj"]
        case .pfeiffer, .mam, .unipelt: ["down_proj"]
        }
    }

    public var defaultScaling: Float {
        self == .mam ? 4.0 : 1.0
    }
}

public struct BottleneckAdapterConfig: Sendable, Codable, Equatable {
    public static let allowedDimRange = 1...1024
    public static let allowedPrefixLengthRange = 1...512
    public static let defaultDim = 64
    public static let defaultLoRARank = 8
    public static let defaultPrefixLength = 16

    public var variant: BottleneckVariant
    public var bottleneckDim: Int
    public var scaling: Float
    public var loraRank: Int
    public var loraScale: Float
    public var prefixLength: Int
    public var targets: [String]

    public init(
        variant: BottleneckVariant = .pfeiffer,
        bottleneckDim: Int = defaultDim,
        scaling: Float? = nil,
        loraRank: Int = defaultLoRARank,
        prefixLength: Int = defaultPrefixLength,
        targets: [String]? = nil
    ) {
        self.variant = variant
        self.bottleneckDim = bottleneckDim
        self.scaling = scaling ?? variant.defaultScaling
        self.loraRank = loraRank
        self.loraScale = 16.0
        self.prefixLength = prefixLength
        self.targets = targets ?? variant.defaultTargets
    }

    public func validate(prefix: String = "bottleneck") throws(BasaltError) {
        guard Self.allowedDimRange.contains(bottleneckDim) else {
            throw .invalidRequestStructure(details: "\(prefix): bottleneckDim must be in \(Self.allowedDimRange)")
        }
        guard scaling.isFinite, scaling > 0, scaling <= 64 else {
            throw .invalidRequestStructure(details: "\(prefix): scaling must lie in (0, 64]")
        }
        guard !targets.isEmpty, targets.allSatisfy({ !$0.isEmpty }) else {
            throw .invalidRequestStructure(details: "\(prefix): targets must be non-empty strings")
        }
        if variant == .unipelt {
            guard AdapterMethod.allowedRanks.contains(loraRank) else {
                throw .invalidRequestStructure(details: "\(prefix): unipelt loraRank must be in \(AdapterMethod.allowedRanks)")
            }
            guard loraScale.isFinite, loraScale > 0 else {
                throw .invalidRequestStructure(details: "\(prefix): unipelt loraScale must be finite and > 0")
            }
        }
        if variant == .mam || variant == .unipelt {
            guard Self.allowedPrefixLengthRange.contains(prefixLength) else {
                throw .invalidRequestStructure(details: "\(prefix): prefixLength must be in \(Self.allowedPrefixLengthRange)")
            }
        }
    }

    public func parameterCount(hiddenDim: Int, kvDim: Int = 0, layerCount: Int = 1) -> Int {
        guard hiddenDim > 0, layerCount > 0 else { return 0 }
        let singleBottleneck = 2 * hiddenDim * bottleneckDim + bottleneckDim + hiddenDim
        let perLayer: Int
        switch variant {
        case .houlsby:
            perLayer = 2 * singleBottleneck
        case .pfeiffer:
            perLayer = singleBottleneck
        case .mam:
            perLayer = singleBottleneck + 2 * prefixLength * max(0, kvDim)
        case .unipelt:
            let loraParams = 2 * loraRank * (hiddenDim + max(hiddenDim, kvDim))
            let prefixParams = 2 * prefixLength * max(0, kvDim)
            let gateParams = 3 * (hiddenDim + 1)
            perLayer = singleBottleneck + loraParams + prefixParams + gateParams
        }
        return layerCount * perLayer
    }
}
