import Foundation

public struct GigaChat35TextConfiguration: Sendable, Equatable {
    public static let modelType = "gigachat3_5"
    public static let supportedLayerTypes: Set<String> = [
        "linear_attention", "gated_delta", "gated_deltanet", "kda",
        "full_attention", "mla", "dense_attention",
    ]
    public static let supportedNormTypes: Set<String> = [
        "ZeroCenteredGatedNorm", "GatedNorm", "ZeroCenteredRMSNorm", "LlamaRMSNorm",
    ]
    public static let supportedLayernormPlacements: Set<String> = ["pre_post", "pre", "post"]

    public var modelType: String = Self.modelType
    public var vocabSize: Int = 128_256
    public var hiddenSize: Int = 7168
    public var intermediateSize: Int = 18_432
    public var numHiddenLayers: Int = 40
    public var maxPositionEmbeddings: Int = 131_072
    public var rmsNormEps: Float = 1e-6
    public var tieWordEmbeddings: Bool = false
    public var numAttentionHeads: Int = 64
    public var numKeyValueHeads: Int = 64
    public var kvLoraRank: Int = 512
    public var qLoraRank: Int? = 1536
    public var qkNopeHeadDim: Int = 128
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 128
    public var attentionBias: Bool = false
    public var useMLAScalingFactor: Bool = true
    public var gatedAttention: Bool = true
    public var indexTopK: Int? = nil
    public var indexHeads: Int? = nil
    public var indexHeadDim: Int? = nil
    public var indexRopeHeadDim: Int? = nil
    public var linearAttentionType: String = "gated_delta"
    public var linearNumKeyHeads: Int = 32
    public var linearNumValueHeads: Int = 64
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearConvKernelDim: Int = 4
    public var linearGatingType: String = "gated_rmsnorm_sigmoid_zero_centered"
    public var linearSigmoidGateScale: Float = 2.0
    public var linearAttnONormEps: Float = 1e-6
    public var outputGateType: String = "sigmoid"
    public var fullAttentionLayers: [Int]? = nil
    public var fullAttentionInterval: Int = 4
    public var layerTypes: [String]? = nil
    public var normType: String = "ZeroCenteredGatedNorm"
    public var layernormType: String = "pre_post"
    public var layernormGatingWeight: Float = 2.0
    public var normLowRank: Int = 16
    public var nRoutedExperts: Int = 256
    public var numExpertsPerTok: Int = 8
    public var nSharedExperts: Int = 1
    public var moeIntermediateSize: Int = 2048
    public var sharedExpertIntermediateSize: Int? = nil
    public var firstKDenseReplace: Int = 3
    public var moeLayerFreq: Int = 1
    public var scoringFunc: String = "sigmoid"
    public var normTopkProb: Bool = true
    public var routedScalingFactor: Float = 2.5
    public var nGroup: Int? = 1
    public var topkGroup: Int? = 1
    public var routerExpertBias: Bool = true
    public var swigluLimit: Float? = 10.0
    public var ropeTheta: Float = 100_000.0
    public var ropeInterleave: Bool = true
    public var ropeScaling: [String: GigaChat4ConfigScalar]? = nil
    public var numNextnPredictLayers: Int = 3
    public var nextnIsSparse: Bool = false
    public var quantization: GigaChat4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

extension GigaChat35TextConfiguration {
    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }
    public var alphaQ: Float { useMLAScalingFactor ? sqrt(Float(hiddenSize) / Float(max(1, qLoraRank ?? hiddenSize))) : 1.0 }
    public var alphaKV: Float { useMLAScalingFactor ? sqrt(Float(hiddenSize) / Float(max(1, kvLoraRank))) : 1.0 }
    public var resolvedSharedExpertIntermediateSize: Int { sharedExpertIntermediateSize ?? (moeIntermediateSize * max(0, nSharedExperts)) }
    public var usesExpertBias: Bool { scoringFunc == "sigmoid" && routerExpertBias }
    public var resolvedIndexHeads: Int { indexHeads ?? 64 }
    public var resolvedIndexHeadDim: Int { indexHeadDim ?? 128 }
    public var resolvedIndexRopeHeadDim: Int { indexRopeHeadDim ?? qkRopeHeadDim }
    public var usesLinearZeroCenteredNorm: Bool { linearGatingType.lowercased().contains("zero_centered") }
    public var usesLinearSigmoidGate: Bool { outputGateType.lowercased() == "sigmoid" || linearGatingType.lowercased().contains("sigmoid") }

    public func layerKind(at index: Int) -> GigaChat4LayerKind {
        if let layerTypes, layerTypes.indices.contains(index) {
            let raw = layerTypes[index].lowercased()
            return (raw == "full_attention" || raw == "mla" || raw == "dense_attention") ? .fullAttention : .linearAttention
        }
        if let fullAttentionLayers { return fullAttentionLayers.contains(index) ? .fullAttention : .linearAttention }
        let interval = max(1, fullAttentionInterval)
        let full = (numHiddenLayers / interval) * interval
        return ((index + 1).isMultiple(of: interval) || index >= full) ? .fullAttention : .linearAttention
    }

    public func isMoELayer(_ index: Int) -> Bool {
        nRoutedExperts > 0 && moeLayerFreq > 0 && index >= firstKDenseReplace && index.isMultiple(of: moeLayerFreq)
    }

    public func asGigaChat4Configuration() -> GigaChat4Configuration {
        GigaChat4Configuration { c in
            c.modelType = GigaChat4Configuration.modelType; c.vocabSize = vocabSize; c.hiddenSize = hiddenSize
            c.numHiddenLayers = numHiddenLayers; c.intermediateSize = intermediateSize
            c.numAttentionHeads = numAttentionHeads; c.numKeyValueHeads = numKeyValueHeads
            c.kvLoraRank = kvLoraRank; c.qLoraRank = qLoraRank
            c.qkNopeHeadDim = qkNopeHeadDim; c.qkRopeHeadDim = qkRopeHeadDim; c.vHeadDim = vHeadDim
            c.linearAttentionType = linearAttentionType; c.linearNumKeyHeads = linearNumKeyHeads
            c.linearNumValueHeads = linearNumValueHeads; c.linearKeyHeadDim = linearKeyHeadDim
            c.linearValueHeadDim = linearValueHeadDim; c.linearConvKernelDim = linearConvKernelDim
            c.fullAttentionLayers = fullAttentionLayers; c.fullAttentionInterval = fullAttentionInterval
            c.layerTypes = layerTypes; c.attentionGate = gatedAttention; c.attentionBias = attentionBias
            c.nRoutedExperts = nRoutedExperts; c.numExpertsPerTok = numExpertsPerTok
            c.nSharedExperts = nSharedExperts; c.moeIntermediateSize = moeIntermediateSize
            c.sharedExpertIntermediateSize = sharedExpertIntermediateSize
            c.firstKDenseReplace = firstKDenseReplace; c.moeLayerFreq = moeLayerFreq
            c.scoringFunc = scoringFunc; c.normTopkProb = normTopkProb; c.routedScalingFactor = routedScalingFactor
            c.nGroup = nGroup; c.topkGroup = topkGroup; c.routerExpertBias = routerExpertBias
            c.maxPositionEmbeddings = maxPositionEmbeddings; c.rmsNormEps = rmsNormEps
            c.ropeTheta = ropeTheta; c.ropeInterleave = ropeInterleave; c.ropeScaling = ropeScaling
            c.tieWordEmbeddings = tieWordEmbeddings; c.quantization = quantization
        }
    }
}

extension GigaChat35TextConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case maxPositionEmbeddings = "max_position_embeddings", rmsNormEps = "rms_norm_eps"
        case tieWordEmbeddings = "tie_word_embeddings", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", kvLoraRank = "kv_lora_rank", qLoraRank = "q_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim", qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim"
        case attentionBias = "attention_bias", useMLAScalingFactor = "use_mla_scaling_factor"
        case gatedAttention = "gated_attention", indexTopK = "index_topk", indexHeads = "index_heads"
        case indexNHeads = "index_n_heads", indexHeadDim = "index_head_dim", indexRopeHeadDim = "index_rope_head_dim"
        case linearAttentionType = "linear_attention_type", linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads", linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim", linearConvKernelDim = "linear_conv_kernel_dim"
        case linearGatingType = "linear_gating_type", linearSigmoidGateScale = "linear_sigmoid_gate_scale"
        case linearAttnONormEps = "linear_attn_o_norm_eps", outputGateType = "output_gate_type"
        case fullAttentionLayers = "full_attention_layers", fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types", normType = "norm_type", layernormType = "layernorm_type"
        case layernormGatingWeight = "layernorm_gating_weight", normLowRank = "norm_low_rank"
        case nRoutedExperts = "n_routed_experts", numExpertsPerTok = "num_experts_per_tok"
        case nSharedExperts = "n_shared_experts", moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case firstKDenseReplace = "first_k_dense_replace", moeLayerFreq = "moe_layer_freq"
        case scoringFunc = "scoring_func", normTopkProb = "norm_topk_prob", routedScalingFactor = "routed_scaling_factor"
        case nGroup = "n_group", topkGroup = "topk_group", routerExpertBias = "router_expert_bias"
        case swigluLimit = "swiglu_limit", ropeTheta = "rope_theta", ropeInterleave = "rope_interleave"
        case ropeScaling = "rope_scaling", numNextnPredictLayers = "num_nextn_predict_layers"
        case nextnIsSparse = "nextn_is_sparse", quantization, quantizationConfig = "quantization_config"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init()
        try decodeCoreAndAttention(c: c)
        try decodeLinearAndSchedule(c: c)
        try decodeMoEAndMeta(c: c)
    }

    private mutating func decodeCoreAndAttention(c: KeyedDecodingContainer<CodingKeys>) throws {
        try c.pull(.modelType, &modelType); try c.pull(.vocabSize, &vocabSize); try c.pull(.hiddenSize, &hiddenSize)
        try c.pull(.intermediateSize, &intermediateSize); try c.pull(.numHiddenLayers, &numHiddenLayers)
        try c.pull(.maxPositionEmbeddings, &maxPositionEmbeddings); try c.pull(.rmsNormEps, &rmsNormEps)
        try c.pull(.tieWordEmbeddings, &tieWordEmbeddings); try c.pull(.numAttentionHeads, &numAttentionHeads)
        try c.pull(.numKeyValueHeads, &numKeyValueHeads); try c.pull(.kvLoraRank, &kvLoraRank)
        if c.contains(.qLoraRank) { qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank) }
        try c.pull(.qkNopeHeadDim, &qkNopeHeadDim); try c.pull(.qkRopeHeadDim, &qkRopeHeadDim); try c.pull(.vHeadDim, &vHeadDim)
        try c.pull(.attentionBias, &attentionBias); try c.pull(.useMLAScalingFactor, &useMLAScalingFactor)
        try c.pull(.gatedAttention, &gatedAttention)
        indexTopK = try c.decodeIfPresent(Int.self, forKey: .indexTopK)
        indexHeads = try c.decodeIfPresent(Int.self, forKey: .indexHeads) ?? c.decodeIfPresent(Int.self, forKey: .indexNHeads)
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim)
        indexRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexRopeHeadDim)
    }

    private mutating func decodeLinearAndSchedule(c: KeyedDecodingContainer<CodingKeys>) throws {
        try c.pull(.linearAttentionType, &linearAttentionType); try c.pull(.linearNumKeyHeads, &linearNumKeyHeads)
        try c.pull(.linearNumValueHeads, &linearNumValueHeads); try c.pull(.linearKeyHeadDim, &linearKeyHeadDim)
        try c.pull(.linearValueHeadDim, &linearValueHeadDim); try c.pull(.linearConvKernelDim, &linearConvKernelDim)
        try c.pull(.linearGatingType, &linearGatingType); try c.pull(.linearSigmoidGateScale, &linearSigmoidGateScale)
        try c.pull(.linearAttnONormEps, &linearAttnONormEps); try c.pull(.outputGateType, &outputGateType)
        fullAttentionLayers = try c.decodeIfPresent([Int].self, forKey: .fullAttentionLayers)
        try c.pull(.fullAttentionInterval, &fullAttentionInterval)
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        try c.pull(.normType, &normType); try c.pull(.layernormType, &layernormType)
        try c.pull(.layernormGatingWeight, &layernormGatingWeight); try c.pull(.normLowRank, &normLowRank)
    }

    private mutating func decodeMoEAndMeta(c: KeyedDecodingContainer<CodingKeys>) throws {
        try c.pull(.nRoutedExperts, &nRoutedExperts); try c.pull(.numExpertsPerTok, &numExpertsPerTok)
        try c.pull(.nSharedExperts, &nSharedExperts); try c.pull(.moeIntermediateSize, &moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
        try c.pull(.firstKDenseReplace, &firstKDenseReplace); try c.pull(.moeLayerFreq, &moeLayerFreq)
        try c.pull(.scoringFunc, &scoringFunc); try c.pull(.normTopkProb, &normTopkProb)
        try c.pull(.routedScalingFactor, &routedScalingFactor)
        if c.contains(.nGroup) { nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup) }
        if c.contains(.topkGroup) { topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) }
        try c.pull(.routerExpertBias, &routerExpertBias)
        if c.contains(.swigluLimit) { swigluLimit = try c.decodeIfPresent(Float.self, forKey: .swigluLimit) }
        try c.pull(.ropeTheta, &ropeTheta); try c.pull(.ropeInterleave, &ropeInterleave)
        ropeScaling = try c.decodeIfPresent([String: GigaChat4ConfigScalar].self, forKey: .ropeScaling)
        try c.pull(.numNextnPredictLayers, &numNextnPredictLayers); try c.pull(.nextnIsSparse, &nextnIsSparse)
        quantization = try c.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantization)
            ?? c.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantizationConfig)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType); try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize); try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers); try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(rmsNormEps, forKey: .rmsNormEps); try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try encodeAttentionAndMoE(c: &c)
    }

    private func encodeAttentionAndMoE(c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads); try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(kvLoraRank, forKey: .kvLoraRank); try c.encodeIfPresent(qLoraRank, forKey: .qLoraRank)
        try c.encode(qkNopeHeadDim, forKey: .qkNopeHeadDim); try c.encode(qkRopeHeadDim, forKey: .qkRopeHeadDim)
        try c.encode(vHeadDim, forKey: .vHeadDim); try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(useMLAScalingFactor, forKey: .useMLAScalingFactor); try c.encode(gatedAttention, forKey: .gatedAttention)
        try c.encodeIfPresent(indexTopK, forKey: .indexTopK); try c.encodeIfPresent(indexHeads, forKey: .indexHeads)
        try c.encodeIfPresent(indexHeadDim, forKey: .indexHeadDim); try c.encodeIfPresent(indexRopeHeadDim, forKey: .indexRopeHeadDim)
        try c.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads); try c.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try c.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim); try c.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try c.encode(linearConvKernelDim, forKey: .linearConvKernelDim)
        try c.encodeIfPresent(fullAttentionLayers, forKey: .fullAttentionLayers)
        try c.encode(normType, forKey: .normType); try c.encode(layernormType, forKey: .layernormType)
        try c.encode(nRoutedExperts, forKey: .nRoutedExperts); try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(nSharedExperts, forKey: .nSharedExperts); try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace); try c.encode(scoringFunc, forKey: .scoringFunc)
        try c.encode(normTopkProb, forKey: .normTopkProb); try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encodeIfPresent(nGroup, forKey: .nGroup); try c.encodeIfPresent(topkGroup, forKey: .topkGroup)
        try c.encode(routerExpertBias, forKey: .routerExpertBias); try c.encodeIfPresent(swigluLimit, forKey: .swigluLimit)
        try c.encode(ropeTheta, forKey: .ropeTheta); try c.encode(ropeInterleave, forKey: .ropeInterleave)
        try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
    }
}

extension GigaChat35TextConfiguration {
    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try require(vocabSize > 0 && hiddenSize > 0 && numHiddenLayers > 0 && intermediateSize > 0 && maxPositionEmbeddings > 0, path: path, "gigachat3_5 dimensions and layer counts must be positive")
        try require(rmsNormEps.isFinite && rmsNormEps > 0 && ropeTheta.isFinite && ropeTheta > 0, path: path, "gigachat3_5 rms_norm_eps and rope_theta must be finite and positive")
        try require(Self.supportedNormTypes.contains(normType) && Self.supportedLayernormPlacements.contains(layernormType), path: path, "gigachat3_5 unsupported norm_type or layernorm_type")
        try require(normLowRank > 0 && layernormGatingWeight.isFinite && layernormGatingWeight > 0, path: path, "gigachat3_5 gated norm parameters must be positive")
        try validateAttentionAndDSA(path: path)
        try validateScheduleAndMoE(path: path)
        return self
    }
}

extension GigaChat35TextConfiguration {
    private func validateAttentionAndDSA(path: String) throws(BasaltError) {
        try validateMLA(path: path)
        try validateDSAIndexer(path: path)
        try validateLinearAttention(path: path)
    }

    private func validateMLA(path: String) throws(BasaltError) {
        try require(numAttentionHeads > 0 && numKeyValueHeads > 0 && numAttentionHeads.isMultiple(of: numKeyValueHeads), path: path, "gigachat3_5 attention head counts must be positive and divisible")
        try require(kvLoraRank > 0 && qkNopeHeadDim > 0 && qkRopeHeadDim > 0 && qkRopeHeadDim.isMultiple(of: 2) && vHeadDim > 0, path: path, "gigachat3_5 MLA dimensions must be positive with even qk_rope_head_dim")
        if let qLoraRank { try require(qLoraRank > 0, path: path, "gigachat3_5 q_lora_rank must be positive") }
    }

    private func validateDSAIndexer(path: String) throws(BasaltError) {
        guard let indexTopK else { return }
        try require(indexTopK > 0 && resolvedIndexHeads > 0 && resolvedIndexHeadDim > 0, path: path, "gigachat3_5 invalid DSA indexer configuration")
        try require(resolvedIndexRopeHeadDim >= 0 && resolvedIndexRopeHeadDim.isMultiple(of: 2) && resolvedIndexRopeHeadDim <= resolvedIndexHeadDim, path: path, "gigachat3_5 invalid DSA indexer rope dimension")
    }

    private func validateLinearAttention(path: String) throws(BasaltError) {
        try require(linearNumKeyHeads > 0 && linearNumValueHeads > 0 && linearNumValueHeads.isMultiple(of: linearNumKeyHeads), path: path, "gigachat3_5 linear attention head counts must be positive and divisible")
        try require(linearKeyHeadDim > 0 && linearValueHeadDim > 0 && linearConvKernelDim >= 1, path: path, "gigachat3_5 linear attention dimensions must be positive")
        try require(linearSigmoidGateScale.isFinite && linearSigmoidGateScale > 0 && linearAttnONormEps.isFinite && linearAttnONormEps > 0, path: path, "gigachat3_5 linear attention norm params must be positive")
    }

    private func validateScheduleAndMoE(path: String) throws(BasaltError) {
        try validateSchedule(path: path)
        try validateMoE(path: path)
    }

    private func validateSchedule(path: String) throws(BasaltError) {
        try require(fullAttentionInterval > 0, path: path, "gigachat3_5 full_attention_interval must be positive")
        if let fullAttentionLayers {
            try require(!fullAttentionLayers.contains(where: { $0 < 0 || $0 >= numHiddenLayers }), path: path, "gigachat3_5 full_attention_layers index out of bounds")
        }
        if let layerTypes {
            try require(layerTypes.count == numHiddenLayers && layerTypes.allSatisfy({ Self.supportedLayerTypes.contains($0.lowercased()) }), path: path, "gigachat3_5 invalid layer_types")
        }
        if let q = quantization { try require([2, 3, 4, 5, 6, 8].contains(q.bits) && q.groupSize > 0, path: path, "gigachat3_5 invalid quantization") }
    }

    private func validateMoE(path: String) throws(BasaltError) {
        try require(firstKDenseReplace >= 0 && moeLayerFreq > 0 && nRoutedExperts >= 0 && nSharedExperts >= 0 && numNextnPredictLayers >= 0, path: path, "gigachat3_5 MoE schedule invalid")
        if let swigluLimit { try require(swigluLimit.isFinite && swigluLimit > 0, path: path, "gigachat3_5 swiglu_limit must be positive") }
        if nRoutedExperts > 0 { try validateMoERouting(path: path) }
    }

    private func validateMoERouting(path: String) throws(BasaltError) {
        try require(moeIntermediateSize > 0 && (1 ... nRoutedExperts).contains(numExpertsPerTok), path: path, "gigachat3_5 MoE expert config invalid")
        try require(["softmax", "sigmoid"].contains(scoringFunc) && routedScalingFactor.isFinite && routedScalingFactor > 0, path: path, "gigachat3_5 MoE routing configuration invalid")
        if let g = nGroup, g > 1 {
            let tg = topkGroup ?? 0
            try require(nRoutedExperts.isMultiple(of: g) && (1 ... g).contains(tg) && numExpertsPerTok <= tg * (nRoutedExperts / g), path: path, "gigachat3_5 invalid MoE n_group/topk_group")
        }
    }
}

public struct GigaChat35AudioEncoderConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "gigachat3_5_audio"
    public var hiddenSize: Int = 1024
    public var numHiddenLayers: Int = 24
    public var numAttentionHeads: Int = 16
    public var intermediateSize: Int = 4096
    public var convKernelSize: Int = 5
    public var numMelBins: Int = 64
    public var subsamplingFactor: Int = 4
    public var subsamplingConvChannels: Int = 1024
    public var attentionChunkSize: Int = 200
    public var ropeTheta: Float = 5000.0
    public var layerNormEps: Float = 1e-5
    public var audioStackFactor: Int = 4
    public var projectorHiddenSize: Int? = nil

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", hiddenSize = "hidden_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", intermediateSize = "intermediate_size"
        case convKernelSize = "conv_kernel_size", convKernel = "conv_kernel"
        case numMelBins = "num_mel_bins", melBins = "mel_bins", featIn = "feat_in", features
        case subsamplingFactor = "subsampling_factor", subsamplingConvChannels = "subsampling_conv_channels"
        case attentionChunkSize = "attention_chunk_size", ropeTheta = "rope_theta"
        case layerNormEps = "layer_norm_eps", rmsNormEps = "rms_norm_eps"
        case audioStackFactor = "audio_stack_factor", projectorHiddenSize = "projector_hidden_size"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init()
        try c.pull(.modelType, &modelType); try c.pull(.hiddenSize, &hiddenSize); try c.pull(.numHiddenLayers, &numHiddenLayers)
        try c.pull(.numAttentionHeads, &numAttentionHeads); try c.pull(.intermediateSize, &intermediateSize)
        convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? c.decodeIfPresent(Int.self, forKey: .convKernel) ?? convKernelSize
        numMelBins = try c.decodeIfPresent(Int.self, forKey: .numMelBins) ?? c.decodeIfPresent(Int.self, forKey: .melBins)
            ?? c.decodeIfPresent(Int.self, forKey: .featIn) ?? c.decodeIfPresent(Int.self, forKey: .features) ?? numMelBins
        try c.pull(.subsamplingFactor, &subsamplingFactor); try c.pull(.subsamplingConvChannels, &subsamplingConvChannels)
        try c.pull(.attentionChunkSize, &attentionChunkSize); try c.pull(.ropeTheta, &ropeTheta)
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? layerNormEps
        try c.pull(.audioStackFactor, &audioStackFactor)
        projectorHiddenSize = try c.decodeIfPresent(Int.self, forKey: .projectorHiddenSize)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType); try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers); try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(intermediateSize, forKey: .intermediateSize); try c.encode(convKernelSize, forKey: .convKernelSize)
        try c.encode(numMelBins, forKey: .numMelBins); try c.encode(subsamplingFactor, forKey: .subsamplingFactor)
        try c.encode(subsamplingConvChannels, forKey: .subsamplingConvChannels); try c.encode(attentionChunkSize, forKey: .attentionChunkSize)
        try c.encode(ropeTheta, forKey: .ropeTheta); try c.encode(layerNormEps, forKey: .layerNormEps)
        try c.encode(audioStackFactor, forKey: .audioStackFactor); try c.encodeIfPresent(projectorHiddenSize, forKey: .projectorHiddenSize)
    }
}

extension GigaChat35AudioEncoderConfiguration {
    public var headDim: Int { hiddenSize / max(1, numAttentionHeads) }
    public var subsamplingStages: Int { Int(log2(Double(max(1, subsamplingFactor)))) }
    public var subsamplingPadding: Int { (convKernelSize - 1) / 2 }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try require(hiddenSize > 0 && numHiddenLayers > 0 && numAttentionHeads > 0 && intermediateSize > 0 && numMelBins > 0 && subsamplingConvChannels > 0 && attentionChunkSize > 0 && audioStackFactor > 0, path: path, "gigachat3_5 audio dimensions must be positive")
        try require(hiddenSize.isMultiple(of: numAttentionHeads) && headDim.isMultiple(of: 2), path: path, "gigachat3_5 audio hidden_size must divide cleanly by heads with even head_dim")
        try require(convKernelSize >= 1 && !convKernelSize.isMultiple(of: 2), path: path, "gigachat3_5 audio conv_kernel must be positive and odd")
        try require(subsamplingFactor >= 1 && (subsamplingFactor & (subsamplingFactor - 1)) == 0, path: path, "gigachat3_5 audio subsampling_factor must be a power of 2")
        try require(ropeTheta.isFinite && ropeTheta > 0 && layerNormEps.isFinite && layerNormEps > 0, path: path, "gigachat3_5 audio rope_theta and layer_norm_eps must be finite and positive")
        if let projectorHiddenSize { try require(projectorHiddenSize > 0, path: path, "gigachat3_5 audio projector_hidden_size must be positive") }
        return self
    }
}

public struct InternViTVisionConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "intern_vit_6b"
    public var imageSize: Int = 448
    public var patchSize: Int = 14
    public var numChannels: Int = 3
    public var hiddenSize: Int = 1024
    public var intermediateSize: Int = 4096
    public var numHiddenLayers: Int = 24
    public var numAttentionHeads: Int = 16
    public var qkvBias: Bool = true
    public var qkNormalization: Bool = false
    public var hiddenAct: String = "gelu"
    public var layerNormEps: Float = 1e-6
    public var normType: String = "layer_norm"
    public var initializerFactor: Float = 1.0
    public var downsampleRatio: Double = 0.5
    public var videoTokensPerFrame: Int = 77
    public var selectLayer: Int = -1
    public var projectorHiddenSize: Int? = nil

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", imageSize = "image_size", patchSize = "patch_size"
        case numChannels = "num_channels", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case qkvBias = "qkv_bias", attentionBias = "attention_bias"
        case qkNormalization = "qk_normalization", useQKNorm = "use_qk_norm"
        case hiddenAct = "hidden_act", layerNormEps = "layer_norm_eps", normType = "norm_type"
        case initializerFactor = "initializer_factor", downsampleRatio = "downsample_ratio"
        case videoTokensPerFrame = "video_tokens_per_frame", selectLayer = "select_layer"
        case projectorHiddenSize = "projector_hidden_size"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init()
        try c.pull(.modelType, &modelType); try c.pull(.imageSize, &imageSize); try c.pull(.patchSize, &patchSize)
        try c.pull(.numChannels, &numChannels); try c.pull(.hiddenSize, &hiddenSize); try c.pull(.intermediateSize, &intermediateSize)
        try c.pull(.numHiddenLayers, &numHiddenLayers); try c.pull(.numAttentionHeads, &numAttentionHeads)
        qkvBias = try c.decodeIfPresent(Bool.self, forKey: .qkvBias) ?? c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? qkvBias
        qkNormalization = try c.decodeIfPresent(Bool.self, forKey: .qkNormalization) ?? c.decodeIfPresent(Bool.self, forKey: .useQKNorm) ?? qkNormalization
        try c.pull(.hiddenAct, &hiddenAct); try c.pull(.layerNormEps, &layerNormEps); try c.pull(.normType, &normType)
        try c.pull(.initializerFactor, &initializerFactor); try c.pull(.downsampleRatio, &downsampleRatio)
        try c.pull(.videoTokensPerFrame, &videoTokensPerFrame); try c.pull(.selectLayer, &selectLayer)
        projectorHiddenSize = try c.decodeIfPresent(Int.self, forKey: .projectorHiddenSize)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType); try c.encode(imageSize, forKey: .imageSize)
        try c.encode(patchSize, forKey: .patchSize); try c.encode(numChannels, forKey: .numChannels)
        try c.encode(hiddenSize, forKey: .hiddenSize); try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers); try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(qkvBias, forKey: .qkvBias); try c.encode(qkNormalization, forKey: .qkNormalization)
        try c.encode(hiddenAct, forKey: .hiddenAct); try c.encode(layerNormEps, forKey: .layerNormEps)
        try c.encode(normType, forKey: .normType); try c.encode(initializerFactor, forKey: .initializerFactor)
        try c.encode(downsampleRatio, forKey: .downsampleRatio); try c.encode(videoTokensPerFrame, forKey: .videoTokensPerFrame)
        try c.encode(selectLayer, forKey: .selectLayer); try c.encodeIfPresent(projectorHiddenSize, forKey: .projectorHiddenSize)
    }
}

extension InternViTVisionConfiguration {
    public var headDim: Int { hiddenSize / max(1, numAttentionHeads) }
    public var gridSide: Int { imageSize / max(1, patchSize) }
    public var resolvedLayerCount: Int { selectLayer < 0 ? numHiddenLayers + selectLayer + 1 : selectLayer }

    public var pixelUnshuffleFactor: Int? {
        guard downsampleRatio.isFinite, downsampleRatio > 0 else { return nil }
        let candidate = downsampleRatio <= 1.0 ? 1.0 / downsampleRatio : downsampleRatio
        let rounded = candidate.rounded()
        guard rounded >= 1.0, abs(candidate - rounded) < 1e-6 else { return nil }
        return Int(rounded)
    }

    public var tokensPerCrop: Int {
        guard let factor = pixelUnshuffleFactor, factor > 0 else { return 0 }
        let outSide = gridSide / factor
        return outSide * outSide
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try require(imageSize > 0 && patchSize > 0 && numChannels > 0 && hiddenSize > 0 && intermediateSize > 0 && numHiddenLayers > 0 && numAttentionHeads > 0 && videoTokensPerFrame > 0, path: path, "intern_vit vision dimensions must be positive")
        try require(imageSize.isMultiple(of: patchSize) && hiddenSize.isMultiple(of: numAttentionHeads), path: path, "intern_vit image_size must divide by patch_size and hidden_size by heads")
        guard let factor = pixelUnshuffleFactor, gridSide.isMultiple(of: factor) else {
            throw .modelConfigurationInvalid(path: path, reason: "intern_vit downsample_ratio must yield an integer pixel-unshuffle factor dividing grid side")
        }
        try require((1 ... numHiddenLayers).contains(resolvedLayerCount), path: path, "intern_vit select_layer out of bounds")
        try require(layerNormEps.isFinite && layerNormEps > 0 && initializerFactor.isFinite && initializerFactor > 0, path: path, "intern_vit layer_norm_eps and initializer_factor must be finite and positive")
        try require(["layer_norm", "layernorm", "rms_norm", "rmsnorm"].contains(normType.lowercased()) && ["gelu", "quick_gelu", "silu"].contains(hiddenAct.lowercased()), path: path, "intern_vit unsupported norm_type or hidden_act")
        return self
    }
}

public struct GigaChat35OmniConfiguration: Sendable, Equatable {
    public static let modelType = "gigachat3_5_omni"
    public static let supportedModelTypes = ["gigachat3_5_omni", "gigachat3_5", "gigachat-3.5-omni"]

    public var modelType: String = Self.modelType
    public var textConfig: GigaChat35TextConfiguration = GigaChat35TextConfiguration()
    public var audioConfig: GigaChat35AudioEncoderConfiguration = GigaChat35AudioEncoderConfiguration()
    public var visionConfig: InternViTVisionConfiguration = InternViTVisionConfiguration()
    public var audioStackFactor: Int = 4
    public var downsampleRatio: Double = 0.5
    public var videoTokensPerFrame: Int = 77
    public var imageTokenId: Int = 128_004
    public var videoTokenId: Int = 128_005
    public var audioTokenId: Int = 128_006
    public var videoAudioTokenId: Int = 128_007
    public var tieWordEmbeddings: Bool = false
    public var quantization: GigaChat4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func synchronized() -> Self {
        var copy = self
        copy.audioConfig.audioStackFactor = audioStackFactor
        copy.visionConfig.downsampleRatio = downsampleRatio
        copy.visionConfig.videoTokensPerFrame = videoTokensPerFrame
        copy.textConfig.tieWordEmbeddings = tieWordEmbeddings
        copy.textConfig.quantization = copy.textConfig.quantization ?? quantization
        return copy
    }
}

extension GigaChat35OmniConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", audioConfig = "audio_config"
        case visionConfig = "vision_config", audioStackFactor = "audio_stack_factor"
        case downsampleRatio = "downsample_ratio", videoTokensPerFrame = "video_tokens_per_frame"
        case imageTokenId = "image_token_id", imageTokenIndex = "image_token_index"
        case videoTokenId = "video_token_id", audioTokenId = "audio_token_id"
        case videoAudioTokenId = "video_audio_token_id", tieWordEmbeddings = "tie_word_embeddings"
        case quantization, quantizationConfig = "quantization_config"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init()
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        textConfig = try c.decodeIfPresent(GigaChat35TextConfiguration.self, forKey: .textConfig) ?? GigaChat35TextConfiguration(from: decoder)
        audioConfig = try c.decodeIfPresent(GigaChat35AudioEncoderConfiguration.self, forKey: .audioConfig) ?? audioConfig
        visionConfig = try c.decodeIfPresent(InternViTVisionConfiguration.self, forKey: .visionConfig) ?? visionConfig
        audioStackFactor = try c.decodeIfPresent(Int.self, forKey: .audioStackFactor) ?? audioConfig.audioStackFactor
        downsampleRatio = try c.decodeIfPresent(Double.self, forKey: .downsampleRatio) ?? visionConfig.downsampleRatio
        videoTokensPerFrame = try c.decodeIfPresent(Int.self, forKey: .videoTokensPerFrame) ?? visionConfig.videoTokensPerFrame
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? c.decodeIfPresent(Int.self, forKey: .imageTokenIndex) ?? imageTokenId
        try c.pull(.videoTokenId, &videoTokenId); try c.pull(.audioTokenId, &audioTokenId); try c.pull(.videoAudioTokenId, &videoAudioTokenId)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? textConfig.tieWordEmbeddings
        quantization = try c.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantization)
            ?? c.decodeIfPresent(GigaChat4QuantizationConfig.self, forKey: .quantizationConfig) ?? textConfig.quantization
        self = synchronized()
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType); try c.encode(textConfig, forKey: .textConfig)
        try c.encode(audioConfig, forKey: .audioConfig); try c.encode(visionConfig, forKey: .visionConfig)
        try c.encode(audioStackFactor, forKey: .audioStackFactor); try c.encode(downsampleRatio, forKey: .downsampleRatio)
        try c.encode(videoTokensPerFrame, forKey: .videoTokensPerFrame); try c.encode(imageTokenId, forKey: .imageTokenId)
        try c.encode(videoTokenId, forKey: .videoTokenId); try c.encode(audioTokenId, forKey: .audioTokenId)
        try c.encode(videoAudioTokenId, forKey: .videoAudioTokenId); try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(quantization, forKey: .quantization)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try require(Self.supportedModelTypes.contains(modelType.lowercased()), path: path, "unsupported model_type '\(modelType)' for GigaChat3.5-Omni")
        try require(audioStackFactor > 0 && videoTokensPerFrame > 0, path: path, "gigachat3_5_omni audio_stack_factor and video_tokens_per_frame must be positive")
        let tokenIds = [imageTokenId, videoTokenId, audioTokenId, videoAudioTokenId]
        try require(tokenIds.allSatisfy({ $0 >= 0 }) && Set(tokenIds).count == tokenIds.count, path: path, "gigachat3_5_omni multimodal token ids must be non-negative and distinct")
        var copy = synchronized()
        copy.textConfig = try copy.textConfig.validated(path: path)
        copy.audioConfig = try copy.audioConfig.validated(path: path)
        copy.visionConfig = try copy.visionConfig.validated(path: path)
        return copy
    }
}

private func require(_ condition: Bool, path: String, _ reason: String) throws(BasaltError) {
    if !condition { throw .modelConfigurationInvalid(path: path, reason: reason) }
}

private extension KeyedDecodingContainer {
    func pull<T: Decodable>(_ key: Key, _ target: inout T) throws {
        if let value = try decodeIfPresent(T.self, forKey: key) { target = value }
    }
}
