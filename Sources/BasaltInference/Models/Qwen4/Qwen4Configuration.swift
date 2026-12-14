import BasaltCore
import Foundation

public struct Qwen4RopeParameters: Codable, Sendable, Equatable {
    public var ropeType: String = "default"
    public var ropeTheta: Float = 10_000_000.0
    public var partialRotaryFactor: Float = 0.25
    public var mropeSection: [Int] = [11, 11, 10]
    public var mropeInterleaved: Bool = true

    enum CodingKeys: String, CodingKey {
        case ropeType = "rope_type"
        case legacyType = "type"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case mropeSection = "mrope_section"
        case mropeInterleaved = "mrope_interleaved"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let explicitType = try c.decodeIfPresent(String.self, forKey: .ropeType)
        let legacyType = try c.decodeIfPresent(String.self, forKey: .legacyType)
        self.ropeType = explicitType ?? legacyType ?? "default"
        self.ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000.0
        self.partialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
        self.mropeSection = try c.decodeIfPresent([Int].self, forKey: .mropeSection) ?? [11, 11, 10]
        self.mropeInterleaved = try c.decodeIfPresent(Bool.self, forKey: .mropeInterleaved) ?? true
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(ropeType, forKey: .ropeType)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(partialRotaryFactor, forKey: .partialRotaryFactor)
        try c.encode(mropeSection, forKey: .mropeSection)
        try c.encode(mropeInterleaved, forKey: .mropeInterleaved)
    }
}

public struct Qwen4VisionConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "qwen4_vision"
    public var depth: Int = 27
    public var hiddenSize: Int = 1152
    public var hiddenAct: String = "gelu_pytorch_tanh"
    public var intermediateSize: Int = 4304
    public var numHeads: Int = 16
    public var inChannels: Int = 3
    public var patchSize: Int = 16
    public var spatialMergeSize: Int = 2
    public var temporalPatchSize: Int = 2
    public var outHiddenSize: Int = 2048
    public var numPositionEmbeddings: Int = 2304
    public var ropeTheta: Float = 10_000.0
    public var ropeType: String = "axial"

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case depth
        case numHiddenLayers = "num_hidden_layers"
        case hiddenSize = "hidden_size"
        case hiddenAct = "hidden_act"
        case intermediateSize = "intermediate_size"
        case numHeads = "num_heads"
        case numAttentionHeads = "num_attention_heads"
        case inChannels = "in_channels"
        case patchSize = "patch_size"
        case spatialMergeSize = "spatial_merge_size"
        case temporalPatchSize = "temporal_patch_size"
        case outHiddenSize = "out_hidden_size"
        case numPositionEmbeddings = "num_position_embeddings"
        case ropeParameters = "rope_parameters"
        case ropeTheta = "rope_theta"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_vision"
        self.modelType = switch rawType {
        case "qwen4": "qwen4_vision"
        case "qwen4_moe": "qwen4_moe_vision"
        default: rawType
        }
        let depthVal = try c.decodeIfPresent(Int.self, forKey: .depth)
        let layersVal = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
        self.depth = depthVal ?? layersVal ?? 27
        self.hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
        self.hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu_pytorch_tanh"
        self.intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4304
        let headsVal = try c.decodeIfPresent(Int.self, forKey: .numHeads)
        let attnHeadsVal = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
        self.numHeads = headsVal ?? attnHeadsVal ?? 16
        self.inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? 3
        self.patchSize = try Self.decodeIntOrFirst(c, key: .patchSize) ?? 16
        self.spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? 2
        self.temporalPatchSize = try Self.decodeIntOrFirst(c, key: .temporalPatchSize) ?? 2
        self.outHiddenSize = try c.decodeIfPresent(Int.self, forKey: .outHiddenSize) ?? 2048
        self.numPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .numPositionEmbeddings) ?? 2304
        let ropeParams = try c.decodeIfPresent(Qwen4RopeParameters.self, forKey: .ropeParameters)
        let rawTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
        self.ropeTheta = ropeParams?.ropeTheta ?? rawTheta ?? 10_000.0
        let rType = ropeParams?.ropeType ?? "axial"
        self.ropeType = rType == "default" ? "axial" : rType
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(depth, forKey: .depth)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(hiddenAct, forKey: .hiddenAct)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHeads, forKey: .numHeads)
        try c.encode(inChannels, forKey: .inChannels)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(spatialMergeSize, forKey: .spatialMergeSize)
        try c.encode(temporalPatchSize, forKey: .temporalPatchSize)
        try c.encode(outHiddenSize, forKey: .outHiddenSize)
        try c.encode(numPositionEmbeddings, forKey: .numPositionEmbeddings)
        try c.encode(ropeTheta, forKey: .ropeTheta)
    }

    private static func decodeIntOrFirst(_ c: KeyedDecodingContainer<CodingKeys>, key: CodingKeys) throws -> Int? {
        if let single = try? c.decodeIfPresent(Int.self, forKey: key) { return single }
        return try c.decodeIfPresent([Int].self, forKey: key)?.first
    }
}

public struct Qwen4Configuration: Codable, Sendable, Equatable {
    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var hiddenAct: String
    public var maxPositionEmbeddings: Int
    public var rmsNormEps: Float
    public var tieWordEmbeddings: Bool
    public var attentionBias: Bool
    public var layerTypes: [String]
    public var linearConvKernelDim: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearNumKeyHeads: Int
    public var linearNumValueHeads: Int
    public var outputGateType: String?
    public var hcCount: Int
    public var hcLowrank: Int
    public var indexerNHeads: Int
    public var indexerKVHeads: Int
    public var indexerHeadDim: Int
    public var indexerBudget: Int
    public var indexerCompressRatio: Int
    public var ropeParameters: Qwen4RopeParameters
    public var visionConfig: Qwen4VisionConfiguration?
    public var imageTokenId: Int
    public var videoTokenId: Int
    public var visionStartTokenId: Int
    public var visionEndTokenId: Int
    public var eosTokenId: Int?

    enum OuterKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case tieWordEmbeddings = "tie_word_embeddings"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
        case eosTokenId = "eos_token_id"
    }

    enum TextKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim", hiddenAct = "hidden_act", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias", layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval", linearConvKernelDim = "linear_conv_kernel_dim"
        case linearKeyHeadDim = "linear_key_head_dim", linearValueHeadDim = "linear_value_head_dim"
        case linearNumKeyHeads = "linear_num_key_heads", linearNumValueHeads = "linear_num_value_heads"
        case outputGateType = "output_gate_type", hcCount = "hc_count", hcLowrank = "hc_lowrank"
        case indexerNHeads = "indexer_n_heads", indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim", indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio", ropeParameters = "rope_parameters"
        case ropeScaling = "rope_scaling", ropeTheta = "rope_theta", partialRotaryFactor = "partial_rotary_factor"
        case eosTokenId = "eos_token_id"
    }

    public init(from decoder: Decoder) throws {
        let outer = try decoder.container(keyedBy: OuterKeys.self)
        let text = outer.contains(.textConfig)
            ? try outer.nestedContainer(keyedBy: TextKeys.self, forKey: .textConfig)
            : try decoder.container(keyedBy: TextKeys.self)

        let outerModelType = try outer.decodeIfPresent(String.self, forKey: .modelType)
        let innerModelType = try text.decodeIfPresent(String.self, forKey: .modelType)
        self.modelType = outerModelType ?? innerModelType ?? "qwen4_text"
        self.visionConfig = try outer.decodeIfPresent(Qwen4VisionConfiguration.self, forKey: .visionConfig)
        self.imageTokenId = try outer.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248056
        self.videoTokenId = try outer.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248057
        self.visionStartTokenId = try outer.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248053
        self.visionEndTokenId = try outer.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248054
        let innerEOS = try Self.decodeIntOrFirst(text, key: .eosTokenId)
        let outerEOS = try Self.decodeIntOrFirst(outer, key: .eosTokenId)
        self.eosTokenId = innerEOS ?? outerEOS
        let innerTie = try text.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
        let outerTie = try outer.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
        self.tieWordEmbeddings = innerTie ?? outerTie ?? false

        self.vocabSize = try text.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 248320
        self.hiddenSize = try text.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        self.intermediateSize = try text.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 12288
        self.numHiddenLayers = try text.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 40
        self.numAttentionHeads = try text.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        self.numKeyValueHeads = try text.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 2
        self.headDim = try text.decodeIfPresent(Int.self, forKey: .headDim)
            ?? (self.numAttentionHeads > 0 ? self.hiddenSize / self.numAttentionHeads : 256)
        self.hiddenAct = try text.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        self.maxPositionEmbeddings = try text.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        self.rmsNormEps = try text.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.attentionBias = try text.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false

        let rawLayers = try text.decodeIfPresent([String].self, forKey: .layerTypes)
        let interval = try text.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        self.layerTypes = Self.normalizedLayerTypes(rawLayers, count: self.numHiddenLayers, interval: interval)
        self.linearConvKernelDim = try text.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        self.linearKeyHeadDim = try text.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
        self.linearValueHeadDim = try text.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        self.linearNumKeyHeads = try text.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        self.linearNumValueHeads = try text.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 32
        self.outputGateType = try text.decodeIfPresent(String.self, forKey: .outputGateType)
        self.hcCount = try text.decodeIfPresent(Int.self, forKey: .hcCount) ?? 4
        self.hcLowrank = try text.decodeIfPresent(Int.self, forKey: .hcLowrank) ?? 320
        self.indexerNHeads = try text.decodeIfPresent(Int.self, forKey: .indexerNHeads) ?? 16
        self.indexerKVHeads = try text.decodeIfPresent(Int.self, forKey: .indexerKVHeads) ?? 1
        self.indexerHeadDim = try text.decodeIfPresent(Int.self, forKey: .indexerHeadDim) ?? 256
        self.indexerBudget = try text.decodeIfPresent(Int.self, forKey: .indexerBudget) ?? 2048
        self.indexerCompressRatio = try text.decodeIfPresent(Int.self, forKey: .indexerCompressRatio) ?? 4
        self.ropeParameters = try Self.decodeRoPE(from: text)
    }
}

extension Qwen4Configuration {
    private static func decodeIntOrFirst<K: CodingKey>(_ c: KeyedDecodingContainer<K>, key: K) throws -> Int? {
        if let single = try? c.decodeIfPresent(Int.self, forKey: key) { return single }
        return try c.decodeIfPresent([Int].self, forKey: key)?.first
    }

    private static func decodeRoPE(from text: KeyedDecodingContainer<TextKeys>) throws -> Qwen4RopeParameters {
        let ropeMain = try text.decodeIfPresent(Qwen4RopeParameters.self, forKey: .ropeParameters)
        let ropeAlt = try text.decodeIfPresent(Qwen4RopeParameters.self, forKey: .ropeScaling)
        var rope = ropeMain ?? ropeAlt ?? Qwen4RopeParameters()
        if let explicitTheta = try text.decodeIfPresent(Float.self, forKey: .ropeTheta) {
            rope.ropeTheta = explicitTheta
        }
        if let explicitFactor = try text.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) {
            rope.partialRotaryFactor = explicitFactor
        }
        return rope
    }

    private static func normalizedLayerTypes(_ raw: [String]?, count: Int, interval: Int) -> [String] {
        guard let raw else {
            let safeInterval = max(1, interval)
            return (0 ..< max(0, count)).map {
                ($0 + 1).isMultiple(of: safeInterval) ? "indexed_attention" : "linear_attention"
            }
        }
        return raw.map { $0 == "full_attention" ? "indexed_attention" : $0 }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: TextKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(hiddenAct, forKey: .hiddenAct)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(layerTypes, forKey: .layerTypes)
        try c.encode(linearConvKernelDim, forKey: .linearConvKernelDim)
        try c.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim)
        try c.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try c.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads)
        try c.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try c.encodeIfPresent(outputGateType, forKey: .outputGateType)
        try c.encode(hcCount, forKey: .hcCount)
        try c.encode(hcLowrank, forKey: .hcLowrank)
        try c.encode(indexerNHeads, forKey: .indexerNHeads)
        try c.encode(indexerKVHeads, forKey: .indexerKVHeads)
        try c.encode(indexerHeadDim, forKey: .indexerHeadDim)
        try c.encode(indexerBudget, forKey: .indexerBudget)
        try c.encode(indexerCompressRatio, forKey: .indexerCompressRatio)
        try c.encode(ropeParameters, forKey: .ropeParameters)
        try c.encodeIfPresent(eosTokenId, forKey: .eosTokenId)
        var outer = encoder.container(keyedBy: OuterKeys.self)
        try outer.encodeIfPresent(visionConfig, forKey: .visionConfig)
        try outer.encode(imageTokenId, forKey: .imageTokenId)
        try outer.encode(videoTokenId, forKey: .videoTokenId)
        try outer.encode(visionStartTokenId, forKey: .visionStartTokenId)
        try outer.encode(visionEndTokenId, forKey: .visionEndTokenId)
    }
}

extension Qwen4Configuration {
    public var rotaryDim: Int {
        Int(Float(headDim) * ropeParameters.partialRotaryFactor)
    }

    public var effectiveOutputGateType: String {
        outputGateType ?? hiddenAct
    }

    public func isLinearLayer(_ index: Int) -> Bool {
        index >= 0 && index < layerTypes.count && layerTypes[index] == "linear_attention"
    }

    public func validated() throws(BasaltError) -> Qwen4Configuration {
        try validateCoreDimensions()
        try validateHyperConnectionsAndGates()
        try validateLinear()
        try validateQSA()
        try validateVisionIfPresent()
        return self
    }

    private func validateCoreDimensions() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0,
              headDim > 0, numAttentionHeads > 0, numKeyValueHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 requires positive vocab_size, hidden_size, intermediate_size, num_hidden_layers, head_dim, and attention head counts"
            )
        }
        guard numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 num_attention_heads (\(numAttentionHeads)) must be divisible by num_key_value_heads (\(numKeyValueHeads))"
            )
        }
        guard layerTypes.count == numHiddenLayers else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 layer_types count (\(layerTypes.count)) must match num_hidden_layers (\(numHiddenLayers))"
            )
        }
        if let bad = layerTypes.first(where: { $0 != "linear_attention" && $0 != "indexed_attention" }) {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "unsupported Qwen4 layer type '\(bad)'; expected 'linear_attention' or 'indexed_attention'"
            )
        }
    }

    private func validateHyperConnectionsAndGates() throws(BasaltError) {
        guard hcCount > 1, hcLowrank > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 requires hc_count > 1 (got \(hcCount)) and hc_lowrank > 0 (got \(hcLowrank))"
            )
        }
        guard effectiveOutputGateType == "sigmoid" || effectiveOutputGateType == "silu" else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "unsupported Qwen4 output gate activation '\(effectiveOutputGateType)'"
            )
        }
    }

    private func validateLinear() throws(BasaltError) {
        guard layerTypes.contains("linear_attention") else { return }
        guard linearNumKeyHeads > 0, linearNumValueHeads > 0,
              linearNumValueHeads.isMultiple(of: linearNumKeyHeads),
              linearKeyHeadDim > 0, linearValueHeadDim > 0, linearConvKernelDim > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "invalid Qwen4 linear_attention dimensions or head divisibility"
            )
        }
    }

    private func validateQSA() throws(BasaltError) {
        guard layerTypes.contains("indexed_attention") else { return }
        guard indexerNHeads > 0, indexerHeadDim > 0, indexerBudget > 0, indexerCompressRatio > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "qwen4 QSA indexer parameters must all be positive")
        }
        guard indexerKVHeads == 1 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "qwen4 QSA requires indexer_kv_heads=1 (got \(indexerKVHeads))")
        }
        guard indexerBudget.isMultiple(of: indexerCompressRatio) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 indexer_budget (\(indexerBudget)) must be divisible by indexer_compress_ratio (\(indexerCompressRatio))"
            )
        }
        guard rotaryDim > 0, rotaryDim.isMultiple(of: 2), rotaryDim <= headDim, rotaryDim <= indexerHeadDim else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "qwen4 rotary_dim (\(rotaryDim)) must be positive, even, <= head_dim (\(headDim)), and <= indexer_head_dim (\(indexerHeadDim))"
            )
        }
    }

    private func validateVisionIfPresent() throws(BasaltError) {
        guard let v = visionConfig else { return }
        let side = Int(Double(v.numPositionEmbeddings).squareRoot().rounded())
        guard v.depth > 0, v.hiddenSize > 0, v.intermediateSize > 0, v.numHeads > 0,
              v.hiddenSize.isMultiple(of: v.numHeads), (v.hiddenSize / v.numHeads).isMultiple(of: 4),
              v.patchSize > 0, v.spatialMergeSize > 0, v.temporalPatchSize > 0, v.inChannels > 0,
              v.outHiddenSize > 0, side * side == v.numPositionEmbeddings else {
            throw .modelConfigurationInvalid(path: modelType, reason: "invalid qwen4 vision_config dimensions")
        }
    }
}
