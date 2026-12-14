import BasaltCore
import Foundation
import MLXLMCommon

public struct Raon1RDAConfiguration: Codable, Sendable, Equatable {
    public var numHeads: Int?
    public var headDim: Int?
    public var convKernelSize: Int
    public var gateLowerBound: Float?
    public var rdaLayers: [Int]
    public var mlaLayers: [Int]

    enum CodingKeys: String, CodingKey {
        case numHeads = "num_heads"
        case headDim = "head_dim"
        case convKernelSize = "conv_kernel_size"
        case fullRankGate = "full_rank_gate"
        case gateLowerBound = "gate_lower_bound"
        case rdaLayers = "rda_layers"
        case mlaLayers = "mla_layers"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 4
        let fullRankGate = try c.decodeIfPresent(Bool.self, forKey: .fullRankGate) ?? true
        guard fullRankGate else {
            throw BasaltError.modelConfigurationInvalid(path: "rda_config", reason: "Raon1 invalid rda_config parameters")
        }
        if c.contains(.gateLowerBound) {
            gateLowerBound = try c.decodeIfPresent(Float.self, forKey: .gateLowerBound)
        } else {
            gateLowerBound = -5.0
        }
        rdaLayers = try c.decodeIfPresent([Int].self, forKey: .rdaLayers) ?? []
        mlaLayers = try c.decodeIfPresent([Int].self, forKey: .mlaLayers) ?? []
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(numHeads, forKey: .numHeads)
        try c.encodeIfPresent(headDim, forKey: .headDim)
        try c.encode(convKernelSize, forKey: .convKernelSize)
        try c.encodeIfPresent(gateLowerBound, forKey: .gateLowerBound)
        try c.encode(rdaLayers, forKey: .rdaLayers)
        try c.encode(mlaLayers, forKey: .mlaLayers)
    }
}

public struct Raon1SteeringConfiguration: Codable, Sendable, Equatable {
    public var alpha: [String: Float]
    public var defaultEffort: String
    public var layers: [Int]

    enum CodingKeys: String, CodingKey {
        case alpha
        case defaultEffort = "default"
        case layers
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawAlpha = try c.decode([String: Float].self, forKey: .alpha)
        let rawDefault = try c.decodeIfPresent(String.self, forKey: .defaultEffort)
        layers = try c.decode([Int].self, forKey: .layers)
        if Set(rawAlpha.keys) == ["low", "medium", "high"] {
            var mapped: [String: Float] = [:]
            for (key, value) in rawAlpha {
                mapped[key == "high" ? "max" : key] = value
            }
            alpha = mapped
            defaultEffort = (rawDefault == "high" ? "max" : rawDefault) ?? "max"
        } else {
            alpha = rawAlpha
            defaultEffort = rawDefault ?? "high"
        }
    }

    public func resolveAlpha(enableThinking: Bool? = nil, reasoningEffort: String? = nil) -> Float {
        let normalized = reasoningEffort?.trimmingCharacters(in: .whitespaces).lowercased()
        if enableThinking == false || (normalized.map { ["none", "off", "false"].contains($0) } ?? false) {
            let configured = alpha["none"] ?? 0.0
            return configured > 0 ? configured : 0.1
        }
        let effort = (normalized?.isEmpty == false ? normalized : nil)
            ?? defaultEffort.trimmingCharacters(in: .whitespaces).lowercased()
        if effort == "max" {
            return alpha["max"] ?? 0.0
        }
        if let explicit = alpha[effort] {
            return explicit
        }
        if effort == "high", let maxAlpha = alpha["max"] {
            return maxAlpha
        }
        return alpha[defaultEffort] ?? 0.05
    }
}

private struct Raon1BlockSizeProbe: Decodable {
    let weightBlockSize: [Int]?

    enum CodingKeys: String, CodingKey {
        case weightBlockSize = "weight_block_size"
    }
}

public struct Raon1Configuration: Codable, Sendable, Equatable, ModelConfigurationValidating {
    public static let nanoModelType = "raon1_nano"
    public static let miniModelType = "raon1_mini"
    public static let supportedModelTypes = [miniModelType, nanoModelType]

    public var modelType: String
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var headDim: Int
    public var vocabSize: Int
    public var intermediateSize: Int
    public var rmsNormEps: Float
    public var mlaLatentNormEps: Float
    public var raonMhcSelectorEps: Float
    public var raonMhcStreams: Int
    public var raonMhcPostFactor: Float
    public var activationSituBeta: Float
    public var activationSituLinearBeta: Float
    public var numExperts: Int?
    public var numExpertsPerToken: Int
    public var moeIntermediateSize: Int
    public var numSharedExperts: Int
    public var firstKDenseReplace: Int
    public var moeLayerFreq: Int
    public var moeRenormalize: Bool
    public var routedScalingFactor: Float
    public var qLoraRank: Int
    public var kvLoraRank: Int
    public var qkNopeHeadDim: Int
    public var qkRopeHeadDim: Int
    public var vHeadDim: Int
    public var mlaUseOutputGate: Bool
    public var rdaConfig: Raon1RDAConfiguration
    public var rdaDecayRank: Int
    public var tieWordEmbeddings: Bool
    public var perLayerEmbeddingDim: Int?
    public var pleNormBackend: String
    public var raonGlobalScaledLinears: [String]
    public var weightBlockSize: [Int]?
    public var reasoningEffortSteering: Raon1SteeringConfiguration?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case vocabSize = "vocab_size"
        case intermediateSize = "intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case mlaLatentNormEps = "mla_latent_norm_eps"
        case raonMhcSelectorEps = "raon_mhc_selector_eps"
        case raonMhcStreams = "raon_mhc_streams"
        case raonMhcPostFactor = "raon_mhc_post_factor"
        case hiddenAct = "hidden_act"
        case activationSituBeta = "activation_situ_beta"
        case activationSituLinearBeta = "activation_situ_linear_beta"
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_token"
        case moeIntermediateSize = "moe_intermediate_size"
        case numSharedExperts = "num_shared_experts"
        case firstKDenseReplace = "first_k_dense_replace"
        case moeLayerFreq = "moe_layer_freq"
        case moeRouterActivationFunc = "moe_router_activation_func"
        case moeRenormalize = "moe_renormalize"
        case routedScalingFactor = "routed_scaling_factor"
        case useGroupedTopk = "use_grouped_topk"
        case routedExpertHiddenSize = "routed_expert_hidden_size"
        case latentMoeUseNorm = "latent_moe_use_norm"
        case qLoraRank = "q_lora_rank"
        case kvLoraRank = "kv_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case mlaUseNope = "mla_use_nope"
        case mlaUseOutputGate = "mla_use_output_gate"
        case rdaConfig = "rda_config"
        case rdaDecayRank = "rda_decay_rank"
        case attnResBlockSize = "attn_res_block_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case perLayerEmbeddingDim = "per_layer_embedding_dim"
        case perLayerEmbeddingLayoutVersion = "per_layer_embedding_layout_version"
        case pleNormBackend = "ple_norm_backend"
        case raonGlobalScaledLinears = "raon_global_scaled_linears"
        case quantizationConfig = "quantization_config"
        case quantization
        case reasoningEffortSteering = "reasoning_effort_steering"
    }

    private enum AliasKeys: String, CodingKey {
        case situBeta = "situ_beta"
        case situationAlpha = "situation_alpha"
        case nRoutedExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case nSharedExperts = "n_shared_experts"
        case pleDim = "ple_dim"
        case pleLayoutVersion = "ple_layout_version"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let alias = try decoder.container(keyedBy: AliasKeys.self)
        let resolvedModelType = try Self.value(c, .modelType, default: Self.miniModelType)
        let nano = resolvedModelType == Self.nanoModelType
        modelType = resolvedModelType
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        headDim = try Self.value(c, .headDim, default: hiddenSize / max(numAttentionHeads, 1))
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        rmsNormEps = try Self.value(c, .rmsNormEps, default: nano ? 1e-6 : 1e-5)
        mlaLatentNormEps = try Self.value(c, .mlaLatentNormEps, default: 1e-6)
        raonMhcSelectorEps = try Self.value(c, .raonMhcSelectorEps, default: 1e-5)
        raonMhcStreams = try Self.value(c, .raonMhcStreams, default: 4)
        raonMhcPostFactor = try Self.value(c, .raonMhcPostFactor, default: 2.0)
        activationSituBeta = try Self.aliased(c, .activationSituBeta, alias, .situBeta, default: 4.0)
        activationSituLinearBeta = try Self.aliased(c, .activationSituLinearBeta, alias, .situationAlpha, default: 25.0)
        numExperts = try Self.aliasedOptional(c, .numExperts, alias, .nRoutedExperts)
        numExpertsPerToken = try Self.aliased(c, .numExpertsPerToken, alias, .numExpertsPerTok, default: 6)
        moeIntermediateSize = try Self.value(c, .moeIntermediateSize, default: 1088)
        numSharedExperts = try Self.aliased(c, .numSharedExperts, alias, .nSharedExperts, default: numExperts != nil ? 1 : 0)
        firstKDenseReplace = try Self.value(c, .firstKDenseReplace, default: 1)
        moeLayerFreq = try Self.value(c, .moeLayerFreq, default: 1)
        moeRenormalize = try Self.value(c, .moeRenormalize, default: true)
        routedScalingFactor = try Self.value(c, .routedScalingFactor, default: 1.0)
        qLoraRank = try Self.value(c, .qLoraRank, default: nano ? 512 : 576)
        kvLoraRank = try Self.value(c, .kvLoraRank, default: 512)
        qkNopeHeadDim = try Self.value(c, .qkNopeHeadDim, default: 128)
        qkRopeHeadDim = try Self.value(c, .qkRopeHeadDim, default: 64)
        vHeadDim = try Self.value(c, .vHeadDim, default: 128)
        mlaUseOutputGate = try Self.value(c, .mlaUseOutputGate, default: true)
        rdaConfig = try c.decode(Raon1RDAConfiguration.self, forKey: .rdaConfig)
        rdaDecayRank = try Self.value(c, .rdaDecayRank, default: 128)
        tieWordEmbeddings = try Self.value(c, .tieWordEmbeddings, default: nano)
        perLayerEmbeddingDim = try Self.aliasedOptional(c, .perLayerEmbeddingDim, alias, .pleDim)
        pleNormBackend = try Self.value(c, .pleNormBackend, default: "quack")
        raonGlobalScaledLinears = try Self.value(c, .raonGlobalScaledLinears, default: [])
        let qCfg = (try? c.decodeIfPresent(Raon1BlockSizeProbe.self, forKey: .quantizationConfig))
            ?? (try? c.decodeIfPresent(Raon1BlockSizeProbe.self, forKey: .quantization))
        weightBlockSize = qCfg?.weightBlockSize
        reasoningEffortSteering = try c.decodeIfPresent(Raon1SteeringConfiguration.self, forKey: .reasoningEffortSteering)
        try Self.validateDecodedConstraints(c, alias: alias, modelType: resolvedModelType, nano: nano)
    }
}

extension Raon1Configuration {
    private static func value<T: Decodable>(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        default fallback: T
    ) throws -> T {
        try container.decodeIfPresent(T.self, forKey: key) ?? fallback
    }

    private static func aliasedOptional(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ fallback: AliasKeys
    ) throws -> Int? {
        if let value = try primary.decodeIfPresent(Int.self, forKey: key) {
            return value
        }
        return try alias.decodeIfPresent(Int.self, forKey: fallback)
    }

    private static func aliased<T: Decodable>(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ fallbackKey: AliasKeys,
        default fallback: T
    ) throws -> T {
        if let value = try primary.decodeIfPresent(T.self, forKey: key) {
            return value
        }
        return try alias.decodeIfPresent(T.self, forKey: fallbackKey) ?? fallback
    }

    private static func validateDecodedConstraints(
        _ c: KeyedDecodingContainer<CodingKeys>,
        alias: KeyedDecodingContainer<AliasKeys>,
        modelType: String,
        nano: Bool
    ) throws {
        guard Self.supportedModelTypes.contains(modelType) else { return }
        let mlaUseNope = try Self.value(c, .mlaUseNope, default: true)
        let attnResBlockSize = try c.decodeIfPresent(Int.self, forKey: .attnResBlockSize)
        guard mlaUseNope, attnResBlockSize == nil else {
            throw BasaltError.modelConfigurationInvalid(path: modelType, reason: "Raon1 requires NoPE MLA and mHC residual streams")
        }
        if nano {
            let hiddenAct = try Self.value(c, .hiddenAct, default: "silu")
            let pleLayout = try Self.aliasedOptional(c, .perLayerEmbeddingLayoutVersion, alias, .pleLayoutVersion)
            guard hiddenAct == "silu" else {
                throw BasaltError.modelConfigurationInvalid(path: modelType, reason: "raon1_nano requires dense silu FFNs")
            }
            guard pleLayout == nil || pleLayout == 2 else {
                throw BasaltError.modelConfigurationInvalid(path: modelType, reason: "raon1_nano supports only PLE layout version 2")
            }
            return
        }
        let hiddenAct = try Self.value(c, .hiddenAct, default: "situ")
        let routerFunc = try Self.value(c, .moeRouterActivationFunc, default: "sigmoid")
        guard hiddenAct == "situ", routerFunc == "sigmoid" else {
            throw BasaltError.modelConfigurationInvalid(path: modelType, reason: "raon1_mini requires situ activation and sigmoid routing")
        }
        let grouped = try Self.value(c, .useGroupedTopk, default: false)
        let routedHidden = try c.decodeIfPresent(Int.self, forKey: .routedExpertHiddenSize)
        let latentNorm = try Self.value(c, .latentMoeUseNorm, default: false)
        guard !grouped, routedHidden == nil, !latentNorm else {
            throw BasaltError.modelConfigurationInvalid(path: modelType, reason: "Raon1 does not support grouped routing or latent MoE")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try encodeCore(&c)
        try encodeAttentionAndMoE(&c)
    }

    private func encodeCore(_ c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(modelType, forKey: .modelType)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(mlaLatentNormEps, forKey: .mlaLatentNormEps)
        try c.encode(raonMhcSelectorEps, forKey: .raonMhcSelectorEps)
        try c.encode(raonMhcStreams, forKey: .raonMhcStreams)
        try c.encode(raonMhcPostFactor, forKey: .raonMhcPostFactor)
        try c.encode(activationSituBeta, forKey: .activationSituBeta)
        try c.encode(activationSituLinearBeta, forKey: .activationSituLinearBeta)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(perLayerEmbeddingDim, forKey: .perLayerEmbeddingDim)
        try c.encode(pleNormBackend, forKey: .pleNormBackend)
        try c.encode(raonGlobalScaledLinears, forKey: .raonGlobalScaledLinears)
        try c.encodeIfPresent(reasoningEffortSteering, forKey: .reasoningEffortSteering)
    }

    private func encodeAttentionAndMoE(_ c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encodeIfPresent(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(numSharedExperts, forKey: .numSharedExperts)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace)
        try c.encode(moeLayerFreq, forKey: .moeLayerFreq)
        try c.encode(moeRenormalize, forKey: .moeRenormalize)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encode(qLoraRank, forKey: .qLoraRank)
        try c.encode(kvLoraRank, forKey: .kvLoraRank)
        try c.encode(qkNopeHeadDim, forKey: .qkNopeHeadDim)
        try c.encode(qkRopeHeadDim, forKey: .qkRopeHeadDim)
        try c.encode(vHeadDim, forKey: .vHeadDim)
        try c.encode(mlaUseOutputGate, forKey: .mlaUseOutputGate)
        try c.encode(rdaConfig, forKey: .rdaConfig)
        try c.encode(rdaDecayRank, forKey: .rdaDecayRank)
    }
}

extension Raon1Configuration {
    public var isNano: Bool { modelType == Self.nanoModelType }
    public var hasPLE: Bool { (perLayerEmbeddingDim ?? 0) > 0 }
    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }
    public var rdaNumHeads: Int { rdaConfig.numHeads ?? numAttentionHeads }
    public var rdaHeadDim: Int { rdaConfig.headDim ?? headDim }

    package var hfMXFP8BlockSize: (Int, Int) {
        guard let weightBlockSize, weightBlockSize.count >= 2 else { return (1, 32) }
        return (max(1, weightBlockSize[0]), max(1, weightBlockSize[1]))
    }

    public func isMLALayer(_ zeroBasedIdx: Int) -> Bool {
        rdaConfig.mlaLayers.contains(zeroBasedIdx + 1)
    }

    public func isRDALayer(_ zeroBasedIdx: Int) -> Bool {
        rdaConfig.rdaLayers.contains(zeroBasedIdx + 1)
    }

    public func isMoELayer(_ zeroBasedIdx: Int) -> Bool {
        guard let numExperts, numExperts > 0, zeroBasedIdx >= firstKDenseReplace else { return false }
        return zeroBasedIdx.isMultiple(of: max(1, moeLayerFreq))
    }

    public func isSteeringLayer(_ zeroBasedIdx: Int) -> Bool {
        guard isMoELayer(zeroBasedIdx), let steering = reasoningEffortSteering else { return false }
        return steering.layers.contains(zeroBasedIdx)
    }

    public func resolveEffortAlpha(enableThinking: Bool? = nil, reasoningEffort: String? = nil) -> Float {
        reasoningEffortSteering?.resolveAlpha(enableThinking: enableThinking, reasoningEffort: reasoningEffort) ?? 0.0
    }

    public func validated() throws(BasaltError) -> Raon1Configuration {
        try validateModelConfiguration()
        return self
    }

    public func validateModelConfiguration() throws(BasaltError) {
        try validateCoreGeometry()
        try validateAttentionAndRDA()
        try validateVariantAndMoE()
        try validateSteering()
    }

    private func validateCoreGeometry() throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "Unsupported Raon1 model_type '\(modelType)'")
        }
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0, numAttentionHeads > 0, intermediateSize > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "Raon1 requires positive vocab_size, hidden_size, num_hidden_layers, num_attention_heads and intermediate_size"
            )
        }
        guard rmsNormEps > 0, mlaLatentNormEps > 0, raonMhcSelectorEps > 0, raonMhcStreams >= 2, moeLayerFreq >= 1 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "Raon1 requires positive norm epsilons, raon_mhc_streams >= 2 and moe_layer_freq >= 1"
            )
        }
    }

    private func validateAttentionAndRDA() throws(BasaltError) {
        guard qLoraRank > 0, kvLoraRank > 0, qkNopeHeadDim > 0, qkRopeHeadDim >= 0, vHeadDim > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "Raon1 MLA requires positive q_lora_rank, kv_lora_rank, qk_nope_head_dim and v_head_dim"
            )
        }
        guard rdaNumHeads > 0, rdaHeadDim > 0, rdaConfig.convKernelSize >= 1 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "Raon1 invalid rda_config parameters")
        }
        let combined = (rdaConfig.rdaLayers + rdaConfig.mlaLayers).sorted()
        guard combined == Array(1 ... numHiddenLayers) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "rda_layers and mla_layers must be 1-based and partition 1...\(numHiddenLayers)"
            )
        }
    }

    private func validateVariantAndMoE() throws(BasaltError) {
        if isNano {
            guard (numExperts ?? 0) == 0 else {
                throw .modelConfigurationInvalid(path: modelType, reason: "raon1_nano requires dense silu FFNs")
            }
            guard pleNormBackend == "quack" || pleNormBackend == "eager" else {
                throw .modelConfigurationInvalid(path: modelType, reason: "Unknown ple_norm_backend '\(pleNormBackend)'")
            }
            return
        }
        if let numExperts, numExperts > 0 {
            guard (1 ... numExperts).contains(numExpertsPerToken), moeIntermediateSize > 0, firstKDenseReplace >= 0 else {
                throw .modelConfigurationInvalid(path: modelType, reason: "Raon1 invalid MoE expert parameters")
            }
        }
    }

    private func validateSteering() throws(BasaltError) {
        guard let steering = reasoningEffortSteering else { return }
        let allowed: Set<String> = ["none", "low", "medium", "high", "xhigh", "max"]
        guard !steering.layers.isEmpty,
              steering.layers.allSatisfy({ (0 ..< numHiddenLayers).contains($0) }),
              steering.defaultEffort != "none",
              steering.alpha[steering.defaultEffort] != nil,
              Set(steering.alpha.keys).isSubset(of: allowed),
              steering.alpha.values.allSatisfy({ $0.isFinite && $0 >= 0 })
        else {
            throw .modelConfigurationInvalid(path: modelType, reason: "Raon1 invalid reasoning_effort_steering configuration")
        }
    }
}
