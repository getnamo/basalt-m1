import Foundation

public enum GigaChat4ConfigScalar: Codable, Sendable, Equatable {
    case bool(Bool)
    case int(Int)
    case float(Float)
    case ints([Int])
    case floats([Float])
    case string(String)

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int.self) { self = .int(v) }
        else if let v = try? c.decode(Float.self) { self = .float(v) }
        else if let v = try? c.decode([Int].self) { self = .ints(v) }
        else if let v = try? c.decode([Float].self) { self = .floats(v) }
        else { self = .string(try c.decode(String.self)) }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .bool(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .float(let v): try c.encode(v)
        case .ints(let v): try c.encode(v)
        case .floats(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        }
    }

    public func asFloat() -> Float? {
        switch self {
        case .float(let v): v
        case .int(let v): Float(v)
        default: nil
        }
    }
}

public enum GigaChat4LayerKind: String, Codable, Sendable, Equatable {
    case linearAttention = "linear_attention"
    case fullAttention = "full_attention"
}

public struct GigaChat4QuantizationConfig: Codable, Sendable, Equatable {
    public var bits: Int = 4
    public var groupSize: Int = 64
    public var mode: String = "affine"

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
        case quantMethod = "quant_method"
    }

    public init(bits: Int = 4, groupSize: Int = 64, mode: String = "affine") {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        bits = try c.decodeIfPresent(Int.self, forKey: .bits) ?? 4
        groupSize = try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? 64
        let rawMode = try c.decodeIfPresent(String.self, forKey: .mode)
            ?? c.decodeIfPresent(String.self, forKey: .quantMethod)
            ?? "affine"
        mode = rawMode == "mlx" ? "affine" : rawMode.lowercased()
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(bits, forKey: .bits)
        try c.encode(groupSize, forKey: .groupSize)
        try c.encode(mode, forKey: .mode)
    }

    public var bytesPerWeight: Double {
        let overhead = mode == "affine" ? 32.0 / Double(max(1, groupSize)) : 8.0 / Double(max(1, groupSize))
        return (Double(bits) + overhead) / 8.0
    }
}

public struct GigaChat4DFlashConfig: Codable, Sendable, Equatable {
    public var numDraftLayers: Int = 5
    public var blockSize: Int = 16
    public var targetLayerIds: [Int] = []
    public var hiddenSize: Int? = nil
    public var vocabSize: Int? = nil
    public var maskTokenId: Int = 0

    enum CodingKeys: String, CodingKey {
        case numDraftLayers = "num_draft_layers"
        case numHiddenLayers = "num_hidden_layers"
        case blockSize = "block_size"
        case targetLayerIds = "target_layer_ids"
        case hiddenSize = "hidden_size"
        case vocabSize = "vocab_size"
        case maskTokenId = "mask_token_id"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        numDraftLayers = try c.decodeIfPresent(Int.self, forKey: .numDraftLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 5
        blockSize = try c.decodeIfPresent(Int.self, forKey: .blockSize) ?? 16
        targetLayerIds = try c.decodeIfPresent([Int].self, forKey: .targetLayerIds) ?? []
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize)
        maskTokenId = try c.decodeIfPresent(Int.self, forKey: .maskTokenId) ?? 0
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(numDraftLayers, forKey: .numDraftLayers)
        try c.encode(blockSize, forKey: .blockSize)
        try c.encode(targetLayerIds, forKey: .targetLayerIds)
        try c.encodeIfPresent(hiddenSize, forKey: .hiddenSize)
        try c.encodeIfPresent(vocabSize, forKey: .vocabSize)
        try c.encode(maskTokenId, forKey: .maskTokenId)
    }
}

public struct GigaChat4Footprint: Sendable, Equatable {
    public let residentParameters: Int64
    public let expertParameters: Int64
    public let residentBytes: ByteCount
    public let expertBytes: ByteCount
    public let kvBytes: ByteCount
    public let totalBytes: ByteCount
    public let fits24GBResident: Bool
    public let requiresExpertStreaming: Bool
}

public struct GigaChat4Configuration: Sendable, Equatable {
    public static let modelType = "gigachat4"
    public static let supportedModelTypes = [modelType, "gigachat-4", "gigachat_4"]
    public static let supportedLinearTypes: Set<String> = ["gated_delta", "gated_deltanet", "linear_attention"]

    public var modelType: String = GigaChat4Configuration.modelType
    public var vocabSize: Int = 131_072
    public var hiddenSize: Int = 2560
    public var numHiddenLayers: Int = 32
    public var intermediateSize: Int = 10_240
    public var numAttentionHeads: Int = 20
    public var numKeyValueHeads: Int = 20
    public var kvLoraRank: Int = 512
    public var qLoraRank: Int? = 1536
    public var qkNopeHeadDim: Int = 128
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 128
    public var linearAttentionType: String = "gated_delta"
    public var linearNumKeyHeads: Int = 20
    public var linearNumValueHeads: Int = 20
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearConvKernelDim: Int = 4
    public var fullAttentionLayers: [Int]? = nil
    public var fullAttentionInterval: Int = 4
    public var layerTypes: [String]? = nil
    public var attentionGate: Bool = true
    public var attentionBias: Bool = false
    public var nRoutedExperts: Int = 192
    public var numExpertsPerTok: Int = 8
    public var nSharedExperts: Int = 1
    public var moeIntermediateSize: Int = 768
    public var sharedExpertIntermediateSize: Int? = nil
    public var firstKDenseReplace: Int = 1
    public var moeLayerFreq: Int = 1
    public var scoringFunc: String = "softmax"
    public var normTopkProb: Bool = true
    public var routedScalingFactor: Float = 1.0
    public var nGroup: Int? = nil
    public var topkGroup: Int? = nil
    public var routerExpertBias: Bool = false
    public var maxPositionEmbeddings: Int = 1_048_576
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000.0
    public var ropeInterleave: Bool = true
    public var ropeScaling: [String: GigaChat4ConfigScalar]? = nil
    public var tieWordEmbeddings: Bool = false
    public var dflashConfig: GigaChat4DFlashConfig? = nil
    public var quantization: GigaChat4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

extension GigaChat4Configuration: Codable {
    private enum WrapperKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case dflashConfig = "dflash_config"
        case draftConfig = "draft_config"
        case quantization
        case quantizationConfig = "quantization_config"
    }

    fileprivate enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers", intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case kvLoraRank = "kv_lora_rank", qLoraRank = "q_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim", qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim"
        case linearAttentionType = "linear_attention_type"
        case linearNumKeyHeads = "linear_num_key_heads", linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim", linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case fullAttentionLayers = "full_attention_layers", fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types", attentionGate = "attention_gate", attentionBias = "attention_bias"
        case nRoutedExperts = "n_routed_experts", numExpertsPerTok = "num_experts_per_tok"
        case nSharedExperts = "n_shared_experts", moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case firstKDenseReplace = "first_k_dense_replace", moeLayerFreq = "moe_layer_freq"
        case scoringFunc = "scoring_func", normTopkProb = "norm_topk_prob"
        case routedScalingFactor = "routed_scaling_factor", nGroup = "n_group", topkGroup = "topk_group"
        case routerExpertBias = "router_expert_bias", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeInterleave = "rope_interleave"
        case ropeScaling = "rope_scaling", tieWordEmbeddings = "tie_word_embeddings"
        case dflashConfig = "dflash_config", quantization
    }

    public init(from decoder: any Decoder) throws {
        let wrap = try decoder.container(keyedBy: WrapperKeys.self)
        if wrap.contains(.textConfig) {
            var nested = try wrap.decode(Self.self, forKey: .textConfig)
            if let mt = try wrap.decodeIfPresent(String.self, forKey: .modelType) { nested.modelType = mt }
            nested.dflashConfig = try nested.dflashConfig
                ?? wrap.decodeIfPresent(GigaChat4DFlashConfig.self, forKey: .dflashConfig)
                ?? wrap.decodeIfPresent(GigaChat4DFlashConfig.self, forKey: .draftConfig)
            nested.quantization = try nested.quantization
                ?? wrap.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantization)
                ?? wrap.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantizationConfig)
            self = nested
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        try decodeCoreFields(c: c, a: a)
        try decodeHybridAndMoEFields(c: c, a: a)
        try decodeRopeAndMetaFields(c: c, a: a)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(kvLoraRank, forKey: .kvLoraRank)
        try c.encode(qLoraRank, forKey: .qLoraRank)
        try c.encode(qkNopeHeadDim, forKey: .qkNopeHeadDim)
        try c.encode(qkRopeHeadDim, forKey: .qkRopeHeadDim)
        try c.encode(vHeadDim, forKey: .vHeadDim)
        try c.encode(linearAttentionType, forKey: .linearAttentionType)
        try c.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads)
        try c.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try c.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim)
        try c.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try c.encode(linearConvKernelDim, forKey: .linearConvKernelDim)
        try c.encodeIfPresent(fullAttentionLayers, forKey: .fullAttentionLayers)
        try c.encode(fullAttentionInterval, forKey: .fullAttentionInterval)
        try c.encodeIfPresent(layerTypes, forKey: .layerTypes)
        try c.encode(attentionGate, forKey: .attentionGate)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(nRoutedExperts, forKey: .nRoutedExperts)
        try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(nSharedExperts, forKey: .nSharedExperts)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encodeIfPresent(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace)
        try c.encode(moeLayerFreq, forKey: .moeLayerFreq)
        try c.encode(scoringFunc, forKey: .scoringFunc)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encodeIfPresent(nGroup, forKey: .nGroup)
        try c.encodeIfPresent(topkGroup, forKey: .topkGroup)
        try c.encode(routerExpertBias, forKey: .routerExpertBias)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(ropeInterleave, forKey: .ropeInterleave)
        try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(dflashConfig, forKey: .dflashConfig)
        try c.encodeIfPresent(quantization, forKey: .quantization)
    }
}

fileprivate extension GigaChat4Configuration {
    enum AliasKeys: String, CodingKey {
        case linearNumKHeads = "linear_num_k_heads", linearNumVHeads = "linear_num_v_heads"
        case linearKHeadDim = "linear_k_head_dim", linearVHeadDim = "linear_v_head_dim"
        case convKernelSize = "conv_kernel_size", denseAttentionLayers = "dense_attention_layers"
        case layerGroupSize = "layer_group_size", gatedAttention = "gated_attention"
        case numExperts = "num_experts", numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts", moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case routerScoreFunction = "router_score_function", moeRouterEnableExpertBias = "moe_router_enable_expert_bias"
        case ropeParameters = "rope_parameters", draftConfig = "draft_config"
        case quantizationConfig = "quantization_config"
    }

    mutating func decodeCoreFields(
        c: KeyedDecodingContainer<CodingKeys>,
        a: KeyedDecodingContainer<AliasKeys>
    ) throws {
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 131_072
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2560
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 32
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 10_240
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 20
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? 512
        qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank)
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? 128
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 128
        attentionGate = try c.decodeIfPresent(Bool.self, forKey: .attentionGate)
            ?? a.decodeIfPresent(Bool.self, forKey: .gatedAttention) ?? true
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
    }

    mutating func decodeHybridAndMoEFields(
        c: KeyedDecodingContainer<CodingKeys>,
        a: KeyedDecodingContainer<AliasKeys>
    ) throws {
        linearAttentionType = (try c.decodeIfPresent(String.self, forKey: .linearAttentionType) ?? "gated_delta").lowercased()
        linearNumKeyHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads)
            ?? a.decodeIfPresent(Int.self, forKey: .linearNumKHeads) ?? numAttentionHeads
        linearNumValueHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumValueHeads)
            ?? a.decodeIfPresent(Int.self, forKey: .linearNumVHeads) ?? linearNumKeyHeads
        linearKeyHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim)
            ?? a.decodeIfPresent(Int.self, forKey: .linearKHeadDim) ?? qkNopeHeadDim
        linearValueHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearValueHeadDim)
            ?? a.decodeIfPresent(Int.self, forKey: .linearVHeadDim) ?? vHeadDim
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim)
            ?? a.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 4
        fullAttentionLayers = try c.decodeIfPresent([Int].self, forKey: .fullAttentionLayers)
            ?? a.decodeIfPresent([Int].self, forKey: .denseAttentionLayers)
        fullAttentionInterval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval)
            ?? a.decodeIfPresent(Int.self, forKey: .layerGroupSize) ?? 4
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
            ?? a.decodeIfPresent(Int.self, forKey: .numExperts) ?? 192
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
            ?? a.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 8
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts)
            ?? a.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 1
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 768
        sharedExpertIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
            ?? a.decodeIfPresent(Int.self, forKey: .moeSharedExpertIntermediateSize)
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        scoringFunc = (try c.decodeIfPresent(String.self, forKey: .scoringFunc)
            ?? a.decodeIfPresent(String.self, forKey: .routerScoreFunction) ?? "softmax").lowercased()
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup)
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup)
        routerExpertBias = try c.decodeIfPresent(Bool.self, forKey: .routerExpertBias)
            ?? a.decodeIfPresent(Bool.self, forKey: .moeRouterEnableExpertBias)
            ?? (scoringFunc == "sigmoid")
    }

    mutating func decodeRopeAndMetaFields(
        c: KeyedDecodingContainer<CodingKeys>,
        a: KeyedDecodingContainer<AliasKeys>
    ) throws {
        let rp = try a.decodeIfPresent([String: GigaChat4ConfigScalar].self, forKey: .ropeParameters)
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeScaling = try c.decodeIfPresent([String: GigaChat4ConfigScalar].self, forKey: .ropeScaling) ?? rp
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ?? rp?["rope_theta"]?.asFloat() ?? 1_000_000.0
        ropeInterleave = try c.decodeIfPresent(Bool.self, forKey: .ropeInterleave) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        dflashConfig = try c.decodeIfPresent(GigaChat4DFlashConfig.self, forKey: .dflashConfig)
            ?? a.decodeIfPresent(GigaChat4DFlashConfig.self, forKey: .draftConfig)
        quantization = try c.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantization)
            ?? a.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantizationConfig)
    }
}

extension GigaChat4Configuration {
    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }

    public var resolvedSharedExpertIntermediateSize: Int {
        sharedExpertIntermediateSize ?? (moeIntermediateSize * max(0, nSharedExperts))
    }

    public var usesExpertBias: Bool {
        scoringFunc == "sigmoid" && routerExpertBias
    }

    public func layerKind(at index: Int) -> GigaChat4LayerKind {
        if let layerTypes, layerTypes.indices.contains(index) {
            let raw = layerTypes[index].lowercased()
            return (raw == "full_attention" || raw == "mla" || raw == "dense_attention") ? .fullAttention : .linearAttention
        }
        if let fullAttentionLayers {
            return fullAttentionLayers.contains(index) ? .fullAttention : .linearAttention
        }
        let interval = max(1, fullAttentionInterval)
        let full = (numHiddenLayers / interval) * interval
        return ((index + 1).isMultiple(of: interval) || index >= full) ? .fullAttention : .linearAttention
    }

    public func isMoELayer(_ index: Int) -> Bool {
        nRoutedExperts > 0 && moeLayerFreq > 0 && index >= firstKDenseReplace && index.isMultiple(of: moeLayerFreq)
    }

    public func footprint(
        bitsPerWeight: Double? = nil,
        contextTokens: Int = 8192,
        workingSetBudget: ByteCount = ExpertArenaPlanner.cap24GB
    ) -> GigaChat4Footprint {
        let bpw = bitsPerWeight ?? quantization?.bytesPerWeight ?? 2.0
        var residentParams: Int64 = Int64(vocabSize) * Int64(hiddenSize) * (tieWordEmbeddings ? 1 : 2) + Int64(hiddenSize)
        var expertParams: Int64 = 0
        var fullCount = 0
        var linearCount = 0
        for idx in 0 ..< numHiddenLayers {
            residentParams += Int64(2 * hiddenSize)
            if layerKind(at: idx) == .fullAttention {
                fullCount += 1
                residentParams += mlaParameters()
            } else {
                linearCount += 1
                residentParams += linearAttentionParameters()
            }
            if isMoELayer(idx) {
                residentParams += Int64(nRoutedExperts) * Int64(hiddenSize)
                if nSharedExperts > 0 {
                    residentParams += Int64(3) * Int64(hiddenSize) * Int64(resolvedSharedExpertIntermediateSize)
                }
                expertParams += Int64(3) * Int64(nRoutedExperts) * Int64(hiddenSize) * Int64(moeIntermediateSize)
            } else {
                residentParams += Int64(3) * Int64(hiddenSize) * Int64(intermediateSize)
            }
        }
        let residentBytes = ByteCount(Int64((Double(residentParams) * bpw).rounded()))
        let expertBytes = ByteCount(Int64((Double(expertParams) * bpw).rounded()))
        let kvBytes = estimatedKVBytes(fullLayers: fullCount, linearLayers: linearCount, tokens: contextTokens)
        let totalBytes = residentBytes + expertBytes + kvBytes
        let fitsResident = totalBytes <= workingSetBudget
        let cacheShare = ByteCount(Int64((Double(expertBytes.rawValue) * ExpertStreamingFootprint.expertCacheShare).rounded()))
        let needsStreaming = !fitsResident && expertBytes > .zero && (residentBytes + cacheShare + kvBytes) <= workingSetBudget
        return GigaChat4Footprint(
            residentParameters: residentParams,
            expertParameters: expertParams,
            residentBytes: residentBytes,
            expertBytes: expertBytes,
            kvBytes: kvBytes,
            totalBytes: totalBytes,
            fits24GBResident: fitsResident,
            requiresExpertStreaming: needsStreaming
        )
    }

    public var fits24GBResident: Bool { footprint().fits24GBResident }
    public var requiresExpertStreaming: Bool { footprint().requiresExpertStreaming }

    private func mlaParameters() -> Int64 {
        let qParams = qLoraRank.map { Int64(hiddenSize) * Int64($0) + Int64($0) + Int64($0) * Int64(numAttentionHeads * qkHeadDim) }
            ?? Int64(hiddenSize) * Int64(numAttentionHeads * qkHeadDim)
        let kvA = Int64(hiddenSize) * Int64(kvLoraRank + qkRopeHeadDim) + Int64(kvLoraRank)
        let kvB = Int64(kvLoraRank) * Int64(numAttentionHeads * (qkNopeHeadDim + vHeadDim))
        let gate = attentionGate ? Int64(hiddenSize) * Int64(numAttentionHeads * vHeadDim) : 0
        let out = Int64(numAttentionHeads * vHeadDim) * Int64(hiddenSize)
        return qParams + kvA + kvB + gate + out
    }

    private func linearAttentionParameters() -> Int64 {
        let keyDim = linearNumKeyHeads * linearKeyHeadDim
        let valDim = linearNumValueHeads * linearValueHeadDim
        let convDim = 2 * keyDim + valDim
        let inProj = Int64(hiddenSize) * Int64(convDim + valDim + 2 * linearNumValueHeads)
        let conv = Int64(convDim) * Int64(linearConvKernelDim) + Int64(2 * linearNumValueHeads + linearValueHeadDim)
        let out = Int64(valDim) * Int64(hiddenSize)
        return inProj + conv + out
    }

    private func estimatedKVBytes(fullLayers: Int, linearLayers: Int, tokens: Int) -> ByteCount {
        let latentBytes = Int64(fullLayers) * Int64(max(0, tokens)) * Int64(kvLoraRank + qkRopeHeadDim) * 2
        let convDim = 2 * linearNumKeyHeads * linearKeyHeadDim + linearNumValueHeads * linearValueHeadDim
        let convState = Int64(max(0, linearConvKernelDim - 1)) * Int64(convDim) * 2
        let recState = Int64(linearNumValueHeads) * Int64(linearValueHeadDim) * Int64(linearKeyHeadDim) * 4
        return ByteCount(latentBytes + Int64(linearLayers) * (convState + recState))
    }
}

extension GigaChat4Configuration {
    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try validateCoreGeometry(path: path)
        try validateAttentionGeometry(path: path)
        try validateScheduleAndMoE(path: path)
        try validateOptionalMetadata(path: path)
        return self
    }

    private func validateCoreGeometry(path: String) throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for GigaChat4")
        }
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0, intermediateSize > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 dimensions, layers, and max_position_embeddings must be positive")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 rms_norm_eps and rope_theta must be finite and positive")
        }
    }

    private func validateAttentionGeometry(path: String) throws(BasaltError) {
        guard numAttentionHeads > 0, numKeyValueHeads > 0, numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 attention head counts must be positive and divisible")
        }
        guard kvLoraRank > 0, qkNopeHeadDim > 0, qkRopeHeadDim > 0, qkRopeHeadDim.isMultiple(of: 2), vHeadDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 MLA dimensions require positive kv_lora_rank, qk_nope_head_dim, v_head_dim and positive even qk_rope_head_dim")
        }
        if let qLoraRank, qLoraRank <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 q_lora_rank (\(qLoraRank)) must be positive when set")
        }
        guard Self.supportedLinearTypes.contains(linearAttentionType) else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 unsupported linear_attention_type '\(linearAttentionType)'")
        }
        guard linearNumKeyHeads > 0, linearNumValueHeads > 0, linearNumValueHeads.isMultiple(of: linearNumKeyHeads),
              linearKeyHeadDim > 0, linearValueHeadDim > 0, linearConvKernelDim >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 linear attention dimensions and conv kernel must be positive")
        }
    }

    private func validateScheduleAndMoE(path: String) throws(BasaltError) {
        guard fullAttentionInterval > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 full_attention_interval must be positive")
        }
        if let fullAttentionLayers, fullAttentionLayers.contains(where: { $0 < 0 || $0 >= numHiddenLayers }) {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 full_attention_layers index out of bounds 0..<\(numHiddenLayers)")
        }
        if let layerTypes {
            let validLayerKinds: Set<String> = ["linear_attention", "gated_delta", "gated_deltanet", "kda", "full_attention", "mla", "dense_attention"]
            guard layerTypes.count == numHiddenLayers, layerTypes.allSatisfy({ validLayerKinds.contains($0.lowercased()) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "gigachat4 layer_types must match num_hidden_layers (\(numHiddenLayers)) with supported layer types")
            }
        }
        guard firstKDenseReplace >= 0, moeLayerFreq > 0, nRoutedExperts >= 0, nSharedExperts >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 MoE schedule and expert counts must be valid")
        }
        guard nRoutedExperts > 0 else { return }
        guard moeIntermediateSize > 0, (1 ... nRoutedExperts).contains(numExpertsPerTok),
              ["softmax", "sigmoid"].contains(scoringFunc),
              routedScalingFactor.isFinite, routedScalingFactor > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "gigachat4 MoE top_k, scoring_func, and routed_scaling_factor must be valid")
        }
        if let g = nGroup, g > 1 {
            let tg = topkGroup ?? 0
            guard nRoutedExperts.isMultiple(of: g), (1 ... g).contains(tg), numExpertsPerTok <= tg * (nRoutedExperts / g) else {
                throw .modelConfigurationInvalid(path: path, reason: "gigachat4 invalid MoE n_group/topk_group")
            }
        }
    }

    private func validateOptionalMetadata(path: String) throws(BasaltError) {
        if let q = quantization {
            guard [2, 3, 4, 5, 6, 8].contains(q.bits), q.groupSize > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "gigachat4 invalid quantization bits (\(q.bits)) or group_size (\(q.groupSize))")
            }
        }
        if let dflash = dflashConfig {
            guard dflash.blockSize > 0, dflash.numDraftLayers >= 0,
                  dflash.targetLayerIds.allSatisfy({ (0 ..< numHiddenLayers).contains($0) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "gigachat4 invalid dflash_config")
            }
        }
    }
}
