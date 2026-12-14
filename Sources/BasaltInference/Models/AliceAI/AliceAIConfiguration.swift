import BasaltCore
import Foundation
import MLXLMCommon

public struct AliceAIConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "alice_ai"
    public static let aliasModelType = "alice-ai"
    public static let supportedModelTypes = [modelType, aliasModelType]

    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var layerTypes: [String]
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var partialRotaryFactor: Float
    public var ropeTheta: Float
    public var ropeScaling: [String: StringOrNumber]?
    public var linearNumKeyHeads: Int
    public var linearNumValueHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int
    public var kdaAllowNegativeEigenvalues: Bool
    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var moeIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var routerScoreFunction: String
    public var routerBiasCorrection: Bool
    public var blockAttnResBlockSize: Int
    public var rmsNormEps: Float
    public var maxPositionEmbeddings: Int
    public var hiddenAct: String
    public var tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case layerTypes = "layer_types"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case kdaAllowNegativeEigenvalues = "kda_allow_negative_eigenvalues"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case routerScoreFunction = "router_score_function"
        case routerBiasCorrection = "router_bias_correction"
        case blockAttnResBlockSize = "block_attn_res_block_size"
        case rmsNormEps = "rms_norm_eps"
        case maxPositionEmbeddings = "max_position_embeddings"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    private enum AliasKeys: String, CodingKey {
        case numKDAHeads = "num_kda_heads"
        case convKernelSize = "conv_kernel_size"
        case nRoutedExperts = "n_routed_experts"
        case attnResBlockSize = "attn_res_block_size"
        case layersPerAttnResBlock = "n_layers_per_attn_res_block"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let alias = try decoder.container(keyedBy: AliasKeys.self)
        modelType = try Self.value(c, .modelType, default: Self.modelType)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
            ?? Self.defaultLayerTypes(count: numHiddenLayers)
        numAttentionHeads = try Self.value(c, .numAttentionHeads, default: 16)
        numKeyValueHeads = try Self.value(c, .numKeyValueHeads, default: 2)
        headDim = try Self.value(c, .headDim, default: hiddenSize / max(numAttentionHeads, 1))
        partialRotaryFactor = try Self.value(c, .partialRotaryFactor, default: 0.25)
        ropeTheta = try Self.value(c, .ropeTheta, default: 1_000_000.0)
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        linearNumKeyHeads = try Self.aliased(c, .linearNumKeyHeads, alias, [.numKDAHeads], default: 32)
        linearNumValueHeads = try Self.value(c, .linearNumValueHeads, default: linearNumKeyHeads)
        linearKeyHeadDim = try Self.value(c, .linearKeyHeadDim, default: headDim)
        linearValueHeadDim = try Self.value(c, .linearValueHeadDim, default: linearKeyHeadDim)
        linearConvKernelDim = try Self.aliased(c, .linearConvKernelDim, alias, [.convKernelSize], default: 4)
        kdaAllowNegativeEigenvalues = try Self.value(c, .kdaAllowNegativeEigenvalues, default: false)
        numExperts = try Self.aliased(c, .numExperts, alias, [.nRoutedExperts], default: 512)
        numExpertsPerTok = try Self.value(c, .numExpertsPerTok, default: 10)
        moeIntermediateSize = try Self.value(c, .moeIntermediateSize, default: 512)
        sharedExpertIntermediateSize = try Self.value(c, .sharedExpertIntermediateSize, default: moeIntermediateSize)
        routerScoreFunction = try Self.value(c, .routerScoreFunction, default: "sigmoid")
        routerBiasCorrection = try Self.value(c, .routerBiasCorrection, default: true)
        blockAttnResBlockSize = try Self.aliased(
            c, .blockAttnResBlockSize, alias, [.attnResBlockSize, .layersPerAttnResBlock], default: 4
        )
        rmsNormEps = try Self.value(c, .rmsNormEps, default: 1e-6)
        maxPositionEmbeddings = try Self.value(c, .maxPositionEmbeddings, default: 262_144)
        hiddenAct = try Self.value(c, .hiddenAct, default: "silu")
        tieWordEmbeddings = try Self.value(c, .tieWordEmbeddings, default: false)
    }

    private static func value<T: Decodable>(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        default fallback: T
    ) throws -> T {
        try container.decodeIfPresent(T.self, forKey: key) ?? fallback
    }

    private static func aliased(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ primary: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ fallbacks: [AliasKeys],
        default fallback: Int
    ) throws -> Int {
        if let value = try container.decodeIfPresent(Int.self, forKey: primary) {
            return value
        }
        for key in fallbacks {
            if let value = try alias.decodeIfPresent(Int.self, forKey: key) {
                return value
            }
        }
        return fallback
    }

    public static func defaultLayerTypes(count: Int) -> [String] {
        guard count > 0 else { return [] }
        return (0 ..< count).map { ($0 + 1).isMultiple(of: 4) ? "full_attention" : "linear_attention" }
    }
}

extension AliceAIConfiguration {
    public var rotaryDim: Int {
        Int(Float(headDim) * partialRotaryFactor)
    }

    public func isLinearLayer(_ index: Int) -> Bool {
        layerTypes.indices.contains(index) ? layerTypes[index] == "linear_attention" : true
    }

    public func isFullAttentionLayer(_ index: Int) -> Bool {
        !isLinearLayer(index)
    }

    public func validated() throws(BasaltError) -> AliceAIConfiguration {
        try validateModelConfiguration()
        return self
    }

    public func validateModelConfiguration() throws(BasaltError) {
        try validateCoreGeometry()
        try validateAttentionGeometry()
        try validateKDAGeometry()
        try validateMoEGeometry()
    }

    private func validateCoreGeometry() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0, rmsNormEps > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai requires positive vocab_size, hidden_size, num_hidden_layers and rms_norm_eps"
            )
        }
        guard blockAttnResBlockSize > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai block_attn_res_block_size (\(blockAttnResBlockSize)) must be positive"
            )
        }
        guard layerTypes.count == numHiddenLayers else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai layer_types count (\(layerTypes.count)) must match num_hidden_layers (\(numHiddenLayers))"
            )
        }
        let validKinds: Set<String> = ["linear_attention", "full_attention"]
        guard layerTypes.allSatisfy(validKinds.contains) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai layer_types supports only linear_attention and full_attention"
            )
        }
    }

    private func validateAttentionGeometry() throws(BasaltError) {
        guard numAttentionHeads > 0, numKeyValueHeads > 0, headDim > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads)
        else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai requires positive GQA head counts with num_attention_heads divisible by num_key_value_heads and positive head_dim"
            )
        }
        guard partialRotaryFactor.isFinite, partialRotaryFactor >= 0, partialRotaryFactor <= 1,
              rotaryDim.isMultiple(of: 2)
        else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai partial_rotary_factor (\(partialRotaryFactor)) must lie in 0...1 and yield an even rotary dimension (\(rotaryDim))"
            )
        }
    }

    private func validateKDAGeometry() throws(BasaltError) {
        guard linearNumKeyHeads > 0, linearNumValueHeads > 0,
              linearNumValueHeads.isMultiple(of: linearNumKeyHeads),
              linearKeyHeadDim > 0, linearValueHeadDim > 0
        else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai KDA requires positive head dimensions and linear_num_value_heads divisible by linear_num_key_heads"
            )
        }
        guard linearConvKernelDim >= 2 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai linear_conv_kernel_dim (\(linearConvKernelDim)) must be at least 2"
            )
        }
    }

    private func validateMoEGeometry() throws(BasaltError) {
        guard routerScoreFunction == "sigmoid" else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai requires router_score_function == sigmoid, got '\(routerScoreFunction)'"
            )
        }
        guard numExperts > 0, (1 ... numExperts).contains(numExpertsPerTok),
              moeIntermediateSize > 0, sharedExpertIntermediateSize > 0
        else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "alice_ai MoE requires positive num_experts, moe_intermediate_size, shared_expert_intermediate_size and num_experts_per_tok in 1...\(numExperts)"
            )
        }
    }
}
