import Foundation

public enum DeepseekV4ConfigScalar: Codable, Sendable, Equatable {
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

public struct DeepseekV4VisionConfig: Codable, Sendable, Equatable {
    public var modelType: String = "siglip_vision_model"
    public var hiddenSize: Int = 1152
    public var intermediateSize: Int = 4304
    public var numHiddenLayers: Int = 27
    public var numAttentionHeads: Int = 16
    public var imageSize: Int = 384
    public var patchSize: Int = 14
    public var numChannels: Int = 3
    public var projectionDim: Int? = nil
    public var layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case numChannels = "num_channels"
        case projectionDim = "projection_dim"
        case layerNormEps = "layer_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "siglip_vision_model"
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4304
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 27
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 384
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        projectionDim = try c.decodeIfPresent(Int.self, forKey: .projectionDim)
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(numChannels, forKey: .numChannels)
        try c.encodeIfPresent(projectionDim, forKey: .projectionDim)
        try c.encode(layerNormEps, forKey: .layerNormEps)
    }
}

public struct DeepseekV4QuantizationConfig: Codable, Sendable, Equatable {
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
        let raw = try c.decodeIfPresent(String.self, forKey: .mode)
            ?? c.decodeIfPresent(String.self, forKey: .quantMethod)
            ?? "affine"
        mode = raw == "mlx" ? "affine" : raw.lowercased()
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(bits, forKey: .bits)
        try c.encode(groupSize, forKey: .groupSize)
        try c.encode(mode, forKey: .mode)
    }
}

public struct DeepseekV4Configuration: Sendable, Equatable {
    public static let modelType = "deepseek_v4"
    public static let modelTypeV41 = "deepseek_v41"
    public static let supportedModelTypes = [modelType, modelTypeV41, "deepseek-v4", "deepseek-v4.1"]
    public static let supportedExpertDTypes: Set<String> = [
        "bfloat16", "float16", "float32", "bf16", "fp16", "fp32", "fp8", "mxfp4", "mxfp8", "nvfp4", "int4", "int8",
    ]

    public var modelType: String = DeepseekV4Configuration.modelType
    public var vocabSize: Int = 129_280
    public var hiddenSize: Int = 7168
    public var numHiddenLayers: Int = 61
    public var intermediateSize: Int = 18_432
    public var numAttentionHeads: Int = 64
    public var numKeyValueHeads: Int = 1
    public var headDim: Int = 512
    public var qLoraRank: Int? = 1536
    public var oLoraRank: Int? = 1536
    public var oGroups: Int = 8
    public var slidingWindow: Int? = 4096
    public var slidingWindowPattern: Int = 4
    public var layerTypes: [String]? = nil
    public var indexTopK: Int? = 2048
    public var indexNHeads: Int = 64
    public var indexHeadDim: Int = 128
    public var hcMult: Int = 4
    public var hcSinkhornIters: Int = 20
    public var hcEps: Float = 1e-6
    public var numHashLayers: Int = 0
    public var swigluLimit: Float? = nil
    public var routedScalingFactor: Float = 2.5
    public var nRoutedExperts: Int = 256
    public var numExpertsPerTok: Int = 8
    public var nSharedExperts: Int = 1
    public var moeIntermediateSize: Int = 2048
    public var sharedExpertIntermediateSize: Int? = nil
    public var firstKDenseReplace: Int = 1
    public var moeLayerFreq: Int = 1
    public var scoringFunc: String = "sigmoid"
    public var normTopkProb: Bool = true
    public var nGroup: Int? = 8
    public var topkGroup: Int? = 4
    public var routerExpertBias: Bool = true
    public var numNextnPredictLayers: Int = 1
    public var expertDType: String? = nil
    public var attentionBias: Bool = false
    public var maxPositionEmbeddings: Int = 1_048_576
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000.0
    public var ropeInterleave: Bool = true
    public var partialRotaryFactor: Float = 1.0
    public var ropeScaling: [String: DeepseekV4ConfigScalar]? = nil
    public var tieWordEmbeddings: Bool = false
    public var visionConfig: DeepseekV4VisionConfig? = nil
    public var quantization: DeepseekV4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public static func defaults(modelType: String) -> Self {
        var cfg = Self()
        cfg.modelType = modelType
        if cfg.isV41 {
            cfg.numHashLayers = 2
            cfg.swigluLimit = 7.0
            cfg.expertDType = "bfloat16"
        }
        return cfg
    }
}

extension DeepseekV4Configuration: Codable {
    private enum WrapperKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", visionConfig = "vision_config"
        case quantization, quantizationConfig = "quantization_config"
    }

    fileprivate enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers", intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim", qLoraRank = "q_lora_rank", oLoraRank = "o_lora_rank", oGroups = "o_groups"
        case slidingWindow = "sliding_window", slidingWindowPattern = "sliding_window_pattern", layerTypes = "layer_types"
        case indexTopK = "index_topk", indexNHeads = "index_n_heads", indexHeadDim = "index_head_dim"
        case hcMult = "hc_mult", hcSinkhornIters = "hc_sinkhorn_iters", hcEps = "hc_eps"
        case numHashLayers = "num_hash_layers", swigluLimit = "swiglu_limit"
        case routedScalingFactor = "routed_scaling_factor", nRoutedExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok", nSharedExperts = "n_shared_experts"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case firstKDenseReplace = "first_k_dense_replace", moeLayerFreq = "moe_layer_freq"
        case scoringFunc = "scoring_func", normTopkProb = "norm_topk_prob"
        case nGroup = "n_group", topkGroup = "topk_group", routerExpertBias = "router_expert_bias"
        case numNextnPredictLayers = "num_nextn_predict_layers", expertDType = "expert_dtype"
        case attentionBias = "attention_bias", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeInterleave = "rope_interleave"
        case partialRotaryFactor = "partial_rotary_factor", ropeScaling = "rope_scaling"
        case tieWordEmbeddings = "tie_word_embeddings", visionConfig = "vision_config", quantization
    }

    public init(from decoder: any Decoder) throws {
        let wrap = try decoder.container(keyedBy: WrapperKeys.self)
        if wrap.contains(.textConfig) {
            var nested = try wrap.decode(Self.self, forKey: .textConfig)
            if let mt = try wrap.decodeIfPresent(String.self, forKey: .modelType) { nested.modelType = mt }
            nested.visionConfig = try nested.visionConfig ?? wrap.decodeIfPresent(DeepseekV4VisionConfig.self, forKey: .visionConfig)
            nested.quantization = try nested.quantization
                ?? wrap.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
                ?? wrap.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
            self = nested
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        try decodeCoreAttention(c: c, a: a)
        try decodeSparseHCAndMoE(c: c, a: a)
        try decodeRopeAndMeta(c: c, a: a)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try encodeCoreFields(&c)
        try encodeMoEAndMetaFields(&c)
    }
}

fileprivate extension DeepseekV4Configuration {
    enum AliasKeys: String, CodingKey {
        case slidingWindowSize = "sliding_window_size", hcExpansionRate = "hc_expansion_rate"
        case hcSinkhornIterations = "hc_sinkhorn_iterations", hcSinkhornEps = "hc_sinkhorn_eps"
        case numExperts = "num_experts", numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts", moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case routerScoreFunction = "router_score_function", moeRouterEnableExpertBias = "moe_router_enable_expert_bias"
        case ropeParameters = "rope_parameters", quantizationConfig = "quantization_config"
    }

    mutating func decodeCoreAttention(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 129_280
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 7168
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 61
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 18_432
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 64
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 1
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 512
        qLoraRank = c.contains(.qLoraRank) ? try c.decodeIfPresent(Int.self, forKey: .qLoraRank) : 1536
        oLoraRank = c.contains(.oLoraRank) ? try c.decodeIfPresent(Int.self, forKey: .oLoraRank) : 1536
        oGroups = try c.decodeIfPresent(Int.self, forKey: .oGroups) ?? 8
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
    }

    mutating func decodeSparseHCAndMoE(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        slidingWindow = try decodeOptionalInt(c: c, primary: .slidingWindow, a: a, alias: .slidingWindowSize, fallback: 4096)
        slidingWindowPattern = try c.decodeIfPresent(Int.self, forKey: .slidingWindowPattern) ?? 4
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        indexTopK = c.contains(.indexTopK) ? try c.decodeIfPresent(Int.self, forKey: .indexTopK) : 2048
        indexNHeads = try c.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 64
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        hcMult = try c.decodeIfPresent(Int.self, forKey: .hcMult) ?? a.decodeIfPresent(Int.self, forKey: .hcExpansionRate) ?? 4
        hcSinkhornIters = try c.decodeIfPresent(Int.self, forKey: .hcSinkhornIters)
            ?? a.decodeIfPresent(Int.self, forKey: .hcSinkhornIterations) ?? 20
        hcEps = try c.decodeIfPresent(Float.self, forKey: .hcEps) ?? a.decodeIfPresent(Float.self, forKey: .hcSinkhornEps) ?? 1e-6
        numHashLayers = try c.decodeIfPresent(Int.self, forKey: .numHashLayers) ?? (isV41 ? 2 : 0)
        swigluLimit = c.contains(.swigluLimit) ? try c.decodeIfPresent(Float.self, forKey: .swigluLimit) : (isV41 ? 7.0 : nil)
        try decodeMoEFields(c: c, a: a)
    }

    mutating func decodeMoEFields(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numExperts) ?? 256
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
            ?? a.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 8
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 1
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 2048
        sharedExpertIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
            ?? a.decodeIfPresent(Int.self, forKey: .moeSharedExpertIntermediateSize)
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        scoringFunc = (try c.decodeIfPresent(String.self, forKey: .scoringFunc)
            ?? a.decodeIfPresent(String.self, forKey: .routerScoreFunction) ?? "sigmoid").lowercased()
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 2.5
        nGroup = c.contains(.nGroup) ? try c.decodeIfPresent(Int.self, forKey: .nGroup) : 8
        topkGroup = c.contains(.topkGroup) ? try c.decodeIfPresent(Int.self, forKey: .topkGroup) : 4
        routerExpertBias = try c.decodeIfPresent(Bool.self, forKey: .routerExpertBias)
            ?? a.decodeIfPresent(Bool.self, forKey: .moeRouterEnableExpertBias) ?? (scoringFunc == "sigmoid")
    }

    mutating func decodeRopeAndMeta(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        numNextnPredictLayers = try c.decodeIfPresent(Int.self, forKey: .numNextnPredictLayers) ?? 1
        let rawDType = c.contains(.expertDType) ? try c.decodeIfPresent(String.self, forKey: .expertDType) : (isV41 ? "bfloat16" : nil)
        expertDType = rawDType?.lowercased()
        let rp = try a.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeParameters)
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeScaling = try c.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeScaling) ?? rp
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? rp?["rope_theta"]?.asFloat() ?? 1_000_000.0
        ropeInterleave = try c.decodeIfPresent(Bool.self, forKey: .ropeInterleave) ?? true
        partialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor)
            ?? rp?["partial_rotary_factor"]?.asFloat() ?? 1.0
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        visionConfig = try c.decodeIfPresent(DeepseekV4VisionConfig.self, forKey: .visionConfig)
        quantization = try c.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
            ?? a.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
    }

    func decodeOptionalInt(
        c: KeyedDecodingContainer<CodingKeys>,
        primary: CodingKeys,
        a: KeyedDecodingContainer<AliasKeys>,
        alias: AliasKeys,
        fallback: Int
    ) throws -> Int? {
        if c.contains(primary) { return try c.decodeIfPresent(Int.self, forKey: primary) }
        if a.contains(alias) { return try a.decodeIfPresent(Int.self, forKey: alias) }
        return fallback
    }

    func encodeCoreFields(_ c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try encodeNullable(qLoraRank, key: .qLoraRank, into: &c)
        try encodeNullable(oLoraRank, key: .oLoraRank, into: &c)
        try c.encode(oGroups, forKey: .oGroups)
        try encodeNullable(slidingWindow, key: .slidingWindow, into: &c)
        try c.encode(slidingWindowPattern, forKey: .slidingWindowPattern)
        try c.encodeIfPresent(layerTypes, forKey: .layerTypes)
        try encodeNullable(indexTopK, key: .indexTopK, into: &c)
        try c.encode(indexNHeads, forKey: .indexNHeads)
        try c.encode(indexHeadDim, forKey: .indexHeadDim)
        try c.encode(hcMult, forKey: .hcMult)
        try c.encode(hcSinkhornIters, forKey: .hcSinkhornIters)
        try c.encode(hcEps, forKey: .hcEps)
    }

    func encodeMoEAndMetaFields(_ c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(numHashLayers, forKey: .numHashLayers)
        try encodeNullable(swigluLimit, key: .swigluLimit, into: &c)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encode(nRoutedExperts, forKey: .nRoutedExperts)
        try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(nSharedExperts, forKey: .nSharedExperts)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encodeIfPresent(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace)
        try c.encode(moeLayerFreq, forKey: .moeLayerFreq)
        try c.encode(scoringFunc, forKey: .scoringFunc)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try encodeNullable(nGroup, key: .nGroup, into: &c)
        try encodeNullable(topkGroup, key: .topkGroup, into: &c)
        try c.encode(routerExpertBias, forKey: .routerExpertBias)
        try c.encode(numNextnPredictLayers, forKey: .numNextnPredictLayers)
        try encodeNullable(expertDType, key: .expertDType, into: &c)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(ropeInterleave, forKey: .ropeInterleave)
        try c.encode(partialRotaryFactor, forKey: .partialRotaryFactor)
        try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(visionConfig, forKey: .visionConfig)
        try c.encodeIfPresent(quantization, forKey: .quantization)
    }

    func encodeNullable<T: Encodable>(_ value: T?, key: CodingKeys, into c: inout KeyedEncodingContainer<CodingKeys>) throws {
        if let value { try c.encode(value, forKey: key) } else { try c.encodeNil(forKey: key) }
    }
}

extension DeepseekV4Configuration {
    public var isV41: Bool {
        let lower = modelType.lowercased()
        return lower == Self.modelTypeV41 || lower == "deepseek-v4.1"
    }

    public var rotaryDim: Int {
        Int((Float(headDim) * partialRotaryFactor).rounded())
    }

    public var usesExpertBias: Bool {
        scoringFunc == "sigmoid" && routerExpertBias
    }

    public var resolvedSharedExpertIntermediateSize: Int {
        sharedExpertIntermediateSize ?? (moeIntermediateSize * max(0, nSharedExperts))
    }

    public func usesSlidingWindow(layer index: Int) -> Bool {
        guard let slidingWindow, slidingWindow > 0 else { return false }
        if let layerTypes, layerTypes.indices.contains(index) {
            return layerTypes[index].lowercased() == "sliding_attention"
        }
        return !(index + 1).isMultiple(of: max(1, slidingWindowPattern))
    }

    public func isMoELayer(_ index: Int) -> Bool {
        nRoutedExperts > 0 && moeLayerFreq > 0 && index >= firstKDenseReplace && index.isMultiple(of: moeLayerFreq)
    }

    public func isHashRoutedLayer(_ index: Int) -> Bool {
        isMoELayer(index) && index < numHashLayers
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try validateCoreAndAttention(path: path)
        try validateSparseAndHC(path: path)
        try validateMoEAndMeta(path: path)
        return self
    }

    private func validateCoreAndAttention(path: String) throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for DeepseekV4")
        }
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0, intermediateSize > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 dimensions, layers, and max_position_embeddings must be positive")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0,
              partialRotaryFactor.isFinite, partialRotaryFactor > 0, partialRotaryFactor <= 1.0 else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 rms_norm_eps, rope_theta, and partial_rotary_factor must be valid")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0, numAttentionHeads.isMultiple(of: numKeyValueHeads),
              headDim > 0, headDim.isMultiple(of: 2),
              rotaryDim > 0, rotaryDim <= headDim, rotaryDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 head geometry requires divisible heads and even head_dim/rotaryDim")
        }
        if let qLoraRank, qLoraRank <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 q_lora_rank (\(qLoraRank)) must be positive when set")
        }
        guard oGroups > 0, numAttentionHeads.isMultiple(of: oGroups) else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 o_groups (\(oGroups)) must be positive and divide num_attention_heads")
        }
        if let oLoraRank, oLoraRank <= 0 || !oLoraRank.isMultiple(of: oGroups) {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 o_lora_rank (\(oLoraRank)) must be positive and divisible by o_groups")
        }
    }

    private func validateSparseAndHC(path: String) throws(BasaltError) {
        if let slidingWindow, slidingWindow <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 sliding_window (\(slidingWindow)) must be positive when set")
        }
        guard slidingWindowPattern > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 sliding_window_pattern must be positive")
        }
        if let layerTypes {
            let valid: Set<String> = ["sliding_attention", "full_attention"]
            guard layerTypes.count == numHiddenLayers, layerTypes.allSatisfy({ valid.contains($0.lowercased()) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 layer_types must match num_hidden_layers")
            }
        }
        if let indexTopK, indexTopK <= 0 || indexNHeads <= 0 || indexHeadDim <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 DSA indexer parameters must be positive when index_topk is set")
        }
        guard hcMult >= 1, hcSinkhornIters >= 1, hcEps.isFinite, hcEps > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 hc_mult, hc_sinkhorn_iters, and hc_eps must be valid")
        }
        if let swigluLimit, !swigluLimit.isFinite || swigluLimit <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 swiglu_limit must be finite and positive when set")
        }
    }

    private func validateMoEAndMeta(path: String) throws(BasaltError) {
        guard numHashLayers >= 0, firstKDenseReplace >= 0, moeLayerFreq > 0, nRoutedExperts >= 0, nSharedExperts >= 0, numNextnPredictLayers >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 layer counts, hash layers, and MTP count must be non-negative")
        }
        if nRoutedExperts > 0 {
            guard moeIntermediateSize > 0, (1 ... nRoutedExperts).contains(numExpertsPerTok),
                  ["softmax", "sigmoid"].contains(scoringFunc),
                  routedScalingFactor.isFinite, routedScalingFactor > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 MoE top_k, scoring_func, and routed_scaling_factor must be valid")
            }
            if let g = nGroup, g > 1 {
                let tg = topkGroup ?? 0
                guard nRoutedExperts.isMultiple(of: g), (1 ... g).contains(tg), numExpertsPerTok <= tg * (nRoutedExperts / g) else {
                    throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 invalid MoE n_group/topk_group")
                }
            }
        }
        if let expertDType, !Self.supportedExpertDTypes.contains(expertDType.lowercased()) {
            throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 unsupported expert_dtype '\(expertDType)'")
        }
        if let vision = visionConfig {
            guard vision.hiddenSize > 0, vision.intermediateSize > 0, vision.numHiddenLayers > 0, vision.numAttentionHeads > 0,
                  vision.patchSize > 0, vision.imageSize > 0, vision.numChannels > 0,
                  vision.layerNormEps.isFinite, vision.layerNormEps > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 invalid vision_config")
            }
        }
        if let q = quantization {
            guard [2, 3, 4, 5, 6, 8].contains(q.bits), q.groupSize > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "deepseek_v4 invalid quantization bits or group_size")
            }
        }
    }
}
