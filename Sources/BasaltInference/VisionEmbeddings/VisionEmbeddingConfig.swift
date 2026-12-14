import Foundation
import MLX
import MLXNN
import BasaltCore

enum VisionEmbeddingModelKind: String, Sendable, Equatable {
    case dinov3 = "dinov3_vit"
    case siglip2 = "siglip2"
    case siglip = "siglip"
    case siglip2Vision = "siglip2_vision_model"
    case siglipVision = "siglip_vision_model"

    static let supportedModelTypes: [String] = [
        "dinov3_vit", "dinov3", "siglip2", "siglip", "siglip2_vision_model", "siglip_vision_model"
    ]

    static func resolve(modelType: String) -> VisionEmbeddingModelKind? {
        switch modelType {
        case "dinov3_vit", "dinov3": .dinov3
        case "siglip2": .siglip2
        case "siglip": .siglip
        case "siglip2_vision_model": .siglip2Vision
        case "siglip_vision_model": .siglipVision
        default: nil
        }
    }

    var isSigLIPFamily: Bool {
        self != .dinov3
    }

    var isDualEncoder: Bool {
        self == .siglip2 || self == .siglip
    }

    var isNaFlexDefault: Bool {
        self == .siglip2 || self == .siglip2Vision
    }
}

enum VisionActivation: String, Sendable, Equatable {
    case gelu
    case geluFast = "gelu_fast"
    case geluPytorchTanh = "gelu_pytorch_tanh"
    case geluNew = "gelu_new"
    case quickGelu = "quick_gelu"
    case silu

    static func parse(_ raw: String, path: String, field: String) throws(BasaltError) -> VisionActivation {
        switch raw {
        case "gelu": return .gelu
        case "gelu_fast": return .geluFast
        case "gelu_pytorch_tanh": return .geluPytorchTanh
        case "gelu_new": return .geluNew
        case "quick_gelu": return .quickGelu
        case "silu": return .silu
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported \(field) '\(raw)'")
        }
    }

    func apply(_ x: MLXArray) -> MLXArray {
        switch self {
        case .gelu: MLXNN.gelu(x)
        case .geluFast, .quickGelu: MLXNN.geluFastApproximate(x)
        case .geluPytorchTanh, .geluNew: MLXNN.geluApproximate(x)
        case .silu: MLXNN.silu(x)
        }
    }
}

enum VisionIntOrPair {
    static func decode<K: CodingKey>(
        from container: KeyedDecodingContainer<K>,
        forKey key: K,
        defaultValue: Int
    ) throws -> Int {
        guard container.contains(key) else { return defaultValue }
        if try container.decodeNil(forKey: key) { return defaultValue }
        if let scalar = try? container.decode(Int.self, forKey: key) {
            return scalar
        }
        let pair = try container.decode([Int].self, forKey: key)
        guard pair.count == 2, pair[0] == pair[1] else {
            throw DecodingError.dataCorruptedError(
                forKey: key,
                in: container,
                debugDescription: "expected an integer or equal [height, width] pair")
        }
        return pair[0]
    }
}

struct DINOv3ViTConfiguration: Decodable, Sendable, Equatable {
    let modelType: String
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numChannels: Int
    let imageSize: Int
    let patchSize: Int
    let hiddenAct: String
    let layerNormEps: Float
    let layerScaleValue: Float
    let numRegisterTokens: Int
    let ropeTheta: Float
    let queryBias: Bool
    let keyBias: Bool
    let valueBias: Bool
    let projBias: Bool
    let mlpBias: Bool
    let useGatedMlp: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numChannels = "num_channels"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case layerScaleValue = "layerscale_value"
        case numRegisterTokens = "num_register_tokens"
        case ropeTheta = "rope_theta"
        case queryBias = "query_bias"
        case keyBias = "key_bias"
        case valueBias = "value_bias"
        case projBias = "proj_bias"
        case mlpBias = "mlp_bias"
        case useGatedMlp = "use_gated_mlp"
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "dinov3_vit"
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 384
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 1536
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 6
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        imageSize = try VisionIntOrPair.decode(from: c, forKey: .imageSize, defaultValue: 224)
        patchSize = try VisionIntOrPair.decode(from: c, forKey: .patchSize, defaultValue: 16)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-5
        layerScaleValue = try c.decodeIfPresent(Float.self, forKey: .layerScaleValue) ?? 1.0
        numRegisterTokens = try c.decodeIfPresent(Int.self, forKey: .numRegisterTokens) ?? 0
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100.0
        queryBias = try c.decodeIfPresent(Bool.self, forKey: .queryBias) ?? true
        keyBias = try c.decodeIfPresent(Bool.self, forKey: .keyBias) ?? false
        valueBias = try c.decodeIfPresent(Bool.self, forKey: .valueBias) ?? true
        projBias = try c.decodeIfPresent(Bool.self, forKey: .projBias) ?? true
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? true
        useGatedMlp = try c.decodeIfPresent(Bool.self, forKey: .useGatedMlp) ?? false
    }

    init(backbone: SAM3DBodyBackboneConfig, imageSize: Int) {
        self.modelType = "dinov3_vit"
        self.hiddenSize = backbone.hiddenSize
        self.intermediateSize = backbone.intermediateSize
        self.numHiddenLayers = backbone.numHiddenLayers
        self.numAttentionHeads = backbone.numAttentionHeads
        self.numChannels = 3
        self.imageSize = imageSize
        self.patchSize = backbone.patchSize
        self.hiddenAct = backbone.hiddenAct
        self.layerNormEps = 1e-5
        self.layerScaleValue = backbone.layerScaleValue
        self.numRegisterTokens = backbone.numRegisterTokens
        self.ropeTheta = backbone.ropeTheta
        self.queryBias = true
        self.keyBias = false
        self.valueBias = true
        self.projBias = true
        self.mlpBias = true
        self.useGatedMlp = backbone.useGatedMlp
    }

    var activation: VisionActivation {
        (try? VisionActivation.parse(hiddenAct, path: "", field: "hidden_act")) ?? .gelu
    }

    func validate(path: String) throws(BasaltError) {
        guard hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 hidden_size, intermediate_size, num_hidden_layers and num_attention_heads must be positive")
        }
        guard numChannels == 3 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 num_channels must be 3, got \(numChannels)")
        }
        guard imageSize > 0, patchSize > 0, imageSize % patchSize == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 image_size (\(imageSize)) must be a positive multiple of patch_size (\(patchSize))")
        }
        guard numRegisterTokens >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 num_register_tokens cannot be negative")
        }
        guard layerNormEps.isFinite, layerNormEps > 0, layerScaleValue.isFinite, layerScaleValue > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 layer_norm_eps, layerscale_value and rope_theta must be positive and finite")
        }
        guard hiddenSize % numAttentionHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 hidden_size (\(hiddenSize)) must be divisible by num_attention_heads (\(numAttentionHeads))")
        }
        let headDim = hiddenSize / numAttentionHeads
        guard headDim % 4 == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv3 head_dim (\(headDim)) must be divisible by 4 for 2D axial RoPE")
        }
        _ = try VisionActivation.parse(hiddenAct, path: path, field: "hidden_act")
    }
}

struct SigLIP2VisionConfiguration: Decodable, Sendable, Equatable {
    static let defaultNaFlexNumPatches = 256

    let modelType: String?
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numChannels: Int
    let imageSize: Int
    let patchSize: Int
    let hiddenAct: String
    let layerNormEps: Float
    var numPatches: Int?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numChannels = "num_channels"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case numPatches = "num_patches"
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        imageSize = try VisionIntOrPair.decode(from: c, forKey: .imageSize, defaultValue: 224)
        patchSize = try VisionIntOrPair.decode(from: c, forKey: .patchSize, defaultValue: 16)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu_pytorch_tanh"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        numPatches = try c.decodeIfPresent(Int.self, forKey: .numPatches)
    }

    func resolvingDefaults(for kind: VisionEmbeddingModelKind) -> SigLIP2VisionConfiguration {
        guard numPatches == nil, kind.isNaFlexDefault || modelType == "siglip2_vision_model" else {
            return self
        }
        var copy = self
        copy.numPatches = Self.defaultNaFlexNumPatches
        return copy
    }

    var activation: VisionActivation {
        (try? VisionActivation.parse(hiddenAct, path: "", field: "vision_config.hidden_act")) ?? .geluPytorchTanh
    }

    var gridSide: Int {
        if let numPatches { return max(1, Int(Double(numPatches).squareRoot().rounded())) }
        return max(1, imageSize / max(1, patchSize))
    }

    var positionCount: Int {
        numPatches ?? (gridSide * gridSide)
    }

    func validate(path: String) throws(BasaltError) {
        guard hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision hidden_size, intermediate_size, num_hidden_layers and num_attention_heads must be positive")
        }
        guard numChannels == 3 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision num_channels must be 3, got \(numChannels)")
        }
        guard imageSize > 0, patchSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision image_size and patch_size must be positive")
        }
        guard hiddenSize % numAttentionHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision hidden_size (\(hiddenSize)) must be divisible by num_attention_heads (\(numAttentionHeads))")
        }
        guard layerNormEps.isFinite, layerNormEps > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision layer_norm_eps must be positive and finite")
        }
        if let numPatches {
            let side = Int(Double(numPatches).squareRoot().rounded())
            guard numPatches > 0, side * side == numPatches else {
                throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision num_patches (\(numPatches)) must be a positive square integer")
            }
        } else if imageSize < patchSize {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP vision image_size (\(imageSize)) must be at least patch_size (\(patchSize))")
        }
        _ = try VisionActivation.parse(hiddenAct, path: path, field: "vision_config.hidden_act")
    }
}
