import Darwin
import Foundation

public enum UniversalBrainDeviceKind: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case eeg
    case meg
    case ieeg
    case fmri
    case fnirs
}

public struct UniversalBrainEncoderConfig: Codable, Sendable, Equatable {
    public var name: String = "TitanTransformer"
    public var heads: Int = 12
    public var depth: Int = 12
    public var causal: Bool = false
    public var posEmbed: String = "none"
    public var intermediateSize: Int? = nil
    public var normEps: Float = 1e-5
    public var multipleOf: Int = 256

    enum CodingKeys: String, CodingKey {
        case name
        case heads
        case depth
        case causal
        case posEmbed = "pos_embed"
        case intermediateSize = "intermediate_size"
        case normEps = "norm_eps"
        case multipleOf = "multiple_of"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? "TitanTransformer"
        heads = try c.decodeIfPresent(Int.self, forKey: .heads) ?? 12
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? 12
        causal = try c.decodeIfPresent(Bool.self, forKey: .causal) ?? false
        posEmbed = try c.decodeIfPresent(String.self, forKey: .posEmbed) ?? "none"
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        multipleOf = try c.decodeIfPresent(Int.self, forKey: .multipleOf) ?? 256
    }

    public func resolvedIntermediateSize(encoderDim: Int) -> Int {
        if let intermediateSize { return intermediateSize }
        let raw = (2 * (4 * encoderDim)) / 3
        let step = max(1, multipleOf)
        return ((raw + step - 1) / step) * step
    }
}

public enum UniversalBrainInputProjectionSpec: Codable, Sendable, Equatable {
    case convStack(channels: [Int], kernelSizes: [Int], strides: [Int], paddings: [Int], groups: Int)
    case patchLayers(numPatches: Int, inFeatures: Int, rank: Int?, sharedStage: String, bias: Bool)
    case mlp(inFeatures: Int, hiddenSizes: [Int], bias: Bool)

    public func convStackFlatDim(patchSize: Int) -> Int {
        guard case .convStack(let channels, let kernels, let strides, let paddings, _) = self else {
            return 0
        }
        var length = patchSize
        for idx in channels.indices {
            length = (length + 2 * paddings[idx] - kernels[idx]) / strides[idx] + 1
        }
        return (channels.last ?? 1) * max(1, length)
    }
}

public enum UniversalBrainSpacePosEmbedSpec: Codable, Sendable, Equatable {
    case channelPosition(
        nSpatialDims: Int,
        coordinateScale: Float,
        minFrequency: Float,
        maxFrequency: Float,
        unknownPosition: Bool
    )
    case megSensor(
        nSpatialDims: Int,
        nDirectionFeatures: Int,
        nCoilClasses: Int,
        coordinateScale: Float,
        minFrequency: Float,
        maxFrequency: Float,
        unknownPosition: Bool,
        encoding: String
    )
    case channelFeature(
        nSpatialDims: Int,
        nRegions: Int,
        nChannelTypes: Int,
        coordinateScale: Float,
        minFrequency: Float,
        maxFrequency: Float,
        unknownPosition: Bool
    )
}

public struct UniversalBrainTimePosEmbedSpec: Codable, Sendable, Equatable {
    public var startSeconds: Float
    public var base: Float
    public var maxFrequency: Float
    public var tokenTime: String

    public init(
        startSeconds: Float = 0.0,
        base: Float = 640.0,
        maxFrequency: Float = 10.0,
        tokenTime: String = "center"
    ) {
        self.startSeconds = startSeconds
        self.base = base
        self.maxFrequency = maxFrequency
        self.tokenTime = tokenTime
    }

    public func tokenFrequencyHz(sampleRateHz: Float, patchSize: Int) -> Float {
        sampleRateHz / Float(max(1, patchSize))
    }

    public func tokenOffsetSeconds(sampleRateHz: Float, patchSize: Int) -> Float {
        guard tokenTime == "center", sampleRateHz > 0 else { return 0.0 }
        return Float(max(1, patchSize) - 1) / (2.0 * sampleRateHz)
    }
}

public struct UniversalBrainTokenizerSpec: Codable, Sendable, Equatable {
    public var device: UniversalBrainDeviceKind
    public var patchSize: Int
    public var sampleRateHz: Float
    public var inputProj: UniversalBrainInputProjectionSpec
    public var spacePosEmbed: UniversalBrainSpacePosEmbedSpec
    public var timePosEmbed: UniversalBrainTimePosEmbedSpec

    public init(
        device: UniversalBrainDeviceKind,
        patchSize: Int,
        sampleRateHz: Float,
        inputProj: UniversalBrainInputProjectionSpec,
        spacePosEmbed: UniversalBrainSpacePosEmbedSpec,
        timePosEmbed: UniversalBrainTimePosEmbedSpec = UniversalBrainTimePosEmbedSpec()
    ) {
        self.device = device
        self.patchSize = patchSize
        self.sampleRateHz = sampleRateHz
        self.inputProj = inputProj
        self.spacePosEmbed = spacePosEmbed
        self.timePosEmbed = timePosEmbed
    }
}

public struct UniversalBrainBaseConfiguration: Sendable, Equatable {
    public static let modelType = "universal_brain"
    public static let aliasModelTypes = ["universal_brain_base", "universal-brain-base"]
    public static let supportedModelTypes = [modelType] + aliasModelTypes
    public static let defaultEncoderDim = 768
    public static let defaultRegisterTokens = 4
    public static let defaultFmriPatches = 407
    public static let defaultFmriVerticesPerPatch = 839
    public static let defaultRegionCount = 105
    public static let defaultChannelTypeCount = 10

    public var modelType: String = UniversalBrainBaseConfiguration.modelType
    public var encoder: UniversalBrainEncoderConfig = UniversalBrainEncoderConfig()
    public var encoderDim: Int = UniversalBrainBaseConfiguration.defaultEncoderDim
    public var nRegisterTokens: Int = UniversalBrainBaseConfiguration.defaultRegisterTokens
    public var modalityEmbedding: Bool = true
    public var tokenizers: [UniversalBrainDeviceKind: UniversalBrainTokenizerSpec] = [:]
    public var torchDType: String? = "float32"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var headDim: Int {
        max(1, encoderDim / max(1, encoder.heads))
    }

    public var intermediateSize: Int {
        encoder.resolvedIntermediateSize(encoderDim: encoderDim)
    }

    public static func describes(_ json: [String: Any]) -> Bool {
        if let rawType = (json["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           supportedModelTypes.contains(rawType) {
            return true
        }
        guard let bmc = json["brain_model_config"] as? [String: Any] else { return false }
        return bmc["encoder"] is [String: Any] && bmc["tokenizers"] is [String: Any]
    }
}
