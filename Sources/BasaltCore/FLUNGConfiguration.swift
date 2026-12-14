import Foundation

public struct FLUNGSamplingProfile: Codable, Sendable, Equatable {
    public var temperature: Float
    public var topP: Float
    public var sdeGamma: Float
    public var tMin: Float
    public var epsMin: Float = 0.001
    public var flowResidualScale: Float = 1.0
    public var seed: UInt64?

    public init(
        temperature: Float = 0.3,
        topP: Float = 0.9,
        sdeGamma: Float = 5.0,
        tMin: Float = 0.01,
        seed: UInt64? = 1973
    ) {
        self.temperature = temperature
        self.topP = topP
        self.sdeGamma = sdeGamma
        self.tMin = tMin
        self.seed = seed
    }
}

private struct FLUNGGenerationDefaultsPayload: Decodable {
    let steps: Int?
    let stableStop: Int?
    let temperature: Float?
    let topP: Float?
    let seed: UInt64?

    enum CodingKeys: String, CodingKey {
        case steps
        case stableStop = "stable_stop"
        case temperature
        case topP = "top_p"
        case seed
    }
}

private struct FLUNGSamplerFixedPayload: Decodable {
    let blockSize: Int?
    let eosTokenId: Int?
    let sdeGamma: Float?
    let tMin: Float?
    let epsMin: Float?
    let flowResidualScale: Float?

    enum CodingKeys: String, CodingKey {
        case blockSize = "block_size"
        case eosTokenId = "eos_token_id"
        case sdeGamma = "sde_gamma"
        case tMin = "t_min"
        case epsMin = "eps_min"
        case flowResidualScale = "flow_residual_scale"
    }
}

private struct FLUNGMLPSizeSpec {
    let hiddenSize: Int
    let mlpType: String
    let mlpRatio: Double
    let swigluMult: Double?
    let useSwigluDefault: Bool
}

public struct FLUNGConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "flung"
    public static let supportedModelTypes = ["flung", "flung_8b", "flung-8b"]
    public static let defaultBlockSize = 128
    public static let defaultFlowSteps = 32
    public static let defaultStableStop = 4
    public static let defaultSwigluMult = 8.0 / 3.0

    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var intermediateSize: Int
    public var blockSize: Int
    public var flowSteps: Int
    public var stableStop: Int
    public var timeEmbedDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var ropeTraditional: Bool
    public var tieWordEmbeddings: Bool
    public var attentionBias: Bool
    public var maxPositionEmbeddings: Int
    public var eosTokenId: Int?
    public var bosTokenId: Int?
    public var mlpType: String
    public var mlpRatio: Double
    public var swigluMult: Double
    public var repMode: String
    public var embedRepDim: Int
    public var embedScale: Float
    public var onehotScale: Float
    public var inputNorm: String
    public var selfConditioning: Bool
    public var flowMap: Bool
    public var samplingProfile: FLUNGSamplingProfile

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case blockSize = "block_size"
        case flowSteps = "flow_steps"
        case stableStop = "stable_stop"
        case timeEmbedDim = "time_embed_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeTraditional = "rope_traditional"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case maxPositionEmbeddings = "max_position_embeddings"
        case eosTokenId = "eos_token_id"
        case bosTokenId = "bos_token_id"
        case mlpType = "mlp_type"
        case mlpRatio = "mlp_ratio"
        case swigluMult = "swiglu_mult"
        case repMode = "rep_mode"
        case embedRepDim = "embed_rep_dim"
        case embedScale = "embed_scale"
        case onehotScale = "onehot_scale"
        case inputNorm = "input_norm"
        case selfConditioning = "self_conditioning"
        case flowMap = "flow_map"
        case samplingProfile = "sampling_profile"
    }

    private enum AliasKeys: String, CodingKey {
        case dModel = "d_model"
        case depth
        case nLayers = "n_layers"
        case nLayer = "n_layer"
        case nHeads = "n_heads"
        case nKvHeads = "n_kv_heads"
        case mlpHiddenSize = "mlp_hidden_size"
        case flowBlockSize = "flow_block_size"
        case numFlowSteps = "num_flow_steps"
        case numInferenceSteps = "num_inference_steps"
        case steps
        case stableStopSteps = "stable_stop_steps"
        case tEmbedDim = "t_embed_dim"
        case normEps = "norm_eps"
        case ropeBase = "rope_base"
        case tieEmbeddings = "tie_embeddings"
        case linearBias = "linear_bias"
        case generationDefaults = "generation_defaults"
        case samplerFixed = "sampler_fixed"
    }

    public init(
        vocabSize: Int = 32_000,
        hiddenSize: Int = 4096,
        numHiddenLayers: Int = 32,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int? = nil,
        intermediateSize: Int? = nil
    ) {
        self.modelType = Self.modelType
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads ?? numAttentionHeads
        self.headDim = numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0
        self.intermediateSize = intermediateSize ?? (hiddenSize * 4)
        self.blockSize = Self.defaultBlockSize
        self.flowSteps = Self.defaultFlowSteps
        self.stableStop = Self.defaultStableStop
        self.timeEmbedDim = Self.defaultTimeEmbedDim(hiddenSize: hiddenSize)
        self.rmsNormEps = 1e-5
        self.ropeTheta = 500_000.0
        self.ropeTraditional = true
        self.tieWordEmbeddings = false
        self.attentionBias = false
        self.maxPositionEmbeddings = 32_768
        self.eosTokenId = nil
        self.bosTokenId = nil
        self.mlpType = "swiglu"
        self.mlpRatio = 4.0
        self.swigluMult = Self.defaultSwigluMult
        self.repMode = "embedding"
        self.embedRepDim = hiddenSize
        self.embedScale = 1.0
        self.onehotScale = 1.0
        self.inputNorm = "none"
        selfConditioning = false
        flowMap = false
        samplingProfile = FLUNGSamplingProfile()
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        let genDefaults = try a.decodeIfPresent(FLUNGGenerationDefaultsPayload.self, forKey: .generationDefaults)
        let fixedSampler = try a.decodeIfPresent(FLUNGSamplerFixedPayload.self, forKey: .samplerFixed)
        let isUpstream = Self.hasUpstreamKeys(c, a)

        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try Self.requiredInt(c, .hiddenSize, a, [.dModel])
        numHiddenLayers = try Self.requiredInt(c, .numHiddenLayers, a, [.depth, .nLayers, .nLayer])
        numAttentionHeads = try Self.requiredInt(c, .numAttentionHeads, a, [.nHeads])
        numKeyValueHeads = try Self.firstInt(c, [.numKeyValueHeads], a, [.nKvHeads]) ?? numAttentionHeads
        headDim = try Self.decodeHeadDim(c, hiddenSize: hiddenSize, heads: numAttentionHeads)

        let decodedMLPType = (try c.decodeIfPresent(String.self, forKey: .mlpType) ?? "swiglu").lowercased()
        let decodedMLPRatio = try c.decodeIfPresent(Double.self, forKey: .mlpRatio) ?? 4.0
        let decodedSwigluMult = try c.decodeIfPresent(Double.self, forKey: .swigluMult)
        mlpType = decodedMLPType
        mlpRatio = decodedMLPRatio
        swigluMult = decodedSwigluMult ?? Self.defaultSwigluMult
        let mlpSpec = FLUNGMLPSizeSpec(
            hiddenSize: hiddenSize,
            mlpType: decodedMLPType,
            mlpRatio: decodedMLPRatio,
            swigluMult: decodedSwigluMult,
            useSwigluDefault: isUpstream
        )
        intermediateSize = try Self.resolveIntermediateSize(c, a, spec: mlpSpec)
        blockSize = try Self.firstInt(c, [.blockSize], a, [.flowBlockSize])
            ?? fixedSampler?.blockSize
            ?? Self.defaultBlockSize
        flowSteps = try Self.firstInt(c, [.flowSteps], a, [.numFlowSteps, .numInferenceSteps, .steps])
            ?? genDefaults?.steps
            ?? Self.defaultFlowSteps
        stableStop = try Self.firstInt(c, [.stableStop], a, [.stableStopSteps])
            ?? genDefaults?.stableStop
            ?? Self.defaultStableStop
        timeEmbedDim = try Self.firstInt(c, [.timeEmbedDim], a, [.tEmbedDim])
            ?? Self.defaultTimeEmbedDim(hiddenSize: hiddenSize)
        rmsNormEps = try Self.firstFloat(c, .rmsNormEps, a, .normEps) ?? (isUpstream ? 1e-6 : 1e-5)
        ropeTheta = try Self.firstFloat(c, .ropeTheta, a, .ropeBase) ?? (isUpstream ? 10_000.0 : 500_000.0)
        ropeTraditional = try c.decodeIfPresent(Bool.self, forKey: .ropeTraditional) ?? true
        tieWordEmbeddings = try Self.decodeTieWordEmbeddings(c, a)
        attentionBias = try Self.decodeAttentionBias(c, a)
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32_768
        eosTokenId = try Self.decodeEOSTokenId(from: c) ?? fixedSampler?.eosTokenId
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId)
        repMode = (try c.decodeIfPresent(String.self, forKey: .repMode) ?? "embedding").lowercased()
        embedRepDim = try c.decodeIfPresent(Int.self, forKey: .embedRepDim) ?? hiddenSize
        embedScale = try c.decodeIfPresent(Float.self, forKey: .embedScale) ?? (isUpstream ? 1.2 : 1.0)
        onehotScale = try c.decodeIfPresent(Float.self, forKey: .onehotScale) ?? 1.0
        inputNorm = (try c.decodeIfPresent(String.self, forKey: .inputNorm) ?? "none").lowercased()
        selfConditioning = try c.decodeIfPresent(Bool.self, forKey: .selfConditioning) ?? isUpstream
        flowMap = try c.decodeIfPresent(Bool.self, forKey: .flowMap) ?? isUpstream
        samplingProfile = try Self.decodeSamplingProfile(c, genDefaults: genDefaults, fixed: fixedSampler)
    }
}

extension FLUNGConfiguration {
    public var queryDim: Int { numAttentionHeads * headDim }
    public var kvDim: Int { numKeyValueHeads * headDim }
    public var gqaRatio: Int { numKeyValueHeads > 0 ? numAttentionHeads / numKeyValueHeads : 1 }
    public var flowScheduleStepSize: Float { 1.0 / Float(max(1, flowSteps)) }
    public var inputDim: Int { repMode == "embedding" ? embedRepDim : vocabSize }

    public func validated() throws(BasaltError) -> FLUNGConfiguration {
        try validateDimensions()
        try validateAttention()
        try validateFlowAndNumerics()
        return self
    }

    private func validateDimensions() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0,
              intermediateSize > 0, maxPositionEmbeddings > 0, embedRepDim > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive vocab_size, hidden_size, num_hidden_layers, intermediate_size, embed_rep_dim, and max_position_embeddings"
            )
        }
        guard ["swiglu", "gelu"].contains(mlpType),
              ["embedding", "simplex"].contains(repMode),
              ["none", "layernorm", "rmsnorm"].contains(inputNorm) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung received unsupported mlp_type '\(mlpType)', rep_mode '\(repMode)', or input_norm '\(inputNorm)'"
            )
        }
    }

    private func validateAttention() throws(BasaltError) {
        guard numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads),
              headDim > 0, headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive num_attention_heads divisible by num_key_value_heads and positive even head_dim"
            )
        }
    }

    private func validateFlowAndNumerics() throws(BasaltError) {
        guard blockSize >= 1, flowSteps >= 1, stableStop >= 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires block_size >= 1 (\(blockSize)), flow_steps >= 1 (\(flowSteps)), and stable_stop >= 0 (\(stableStop))"
            )
        }
        guard timeEmbedDim >= 2, timeEmbedDim.isMultiple(of: 2),
              rmsNormEps.isFinite, rmsNormEps > 0,
              ropeTheta.isFinite, ropeTheta > 0,
              embedScale.isFinite, embedScale > 0,
              onehotScale.isFinite, onehotScale > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive even time_embed_dim (\(timeEmbedDim)) and finite positive scales/rms_norm_eps/rope_theta"
            )
        }
    }

    private static func hasUpstreamKeys(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ alias: KeyedDecodingContainer<AliasKeys>
    ) -> Bool {
        alias.contains(.depth) || primary.contains(.flowMap) || primary.contains(.selfConditioning)
            || primary.contains(.repMode) || primary.contains(.swigluMult) || primary.contains(.mlpType)
    }

    private static func resolveIntermediateSize(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        spec: FLUNGMLPSizeSpec
    ) throws -> Int {
        if let explicit = try firstInt(primary, [.intermediateSize], alias, [.mlpHiddenSize]) {
            return explicit
        }
        if spec.mlpType == "gelu" {
            return Int((spec.mlpRatio * Double(spec.hiddenSize)).rounded(.towardZero))
        }
        if spec.swigluMult != nil || spec.useSwigluDefault {
            let mult = spec.swigluMult ?? defaultSwigluMult
            let blocks = floor((mult * Double(spec.hiddenSize) + 63.0) / 64.0)
            return Int(blocks) * 64
        }
        return Int((spec.mlpRatio * Double(spec.hiddenSize)).rounded(.towardZero))
    }
}

extension FLUNGConfiguration {
    private static func defaultTimeEmbedDim(hiddenSize: Int) -> Int {
        let target = min(max(hiddenSize, 2), 256)
        return target - (target % 2)
    }

    private static func decodeHeadDim(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        hiddenSize: Int,
        heads: Int
    ) throws -> Int {
        if let explicit = try primary.decodeIfPresent(Int.self, forKey: .headDim) {
            return explicit
        }
        return heads > 0 ? hiddenSize / heads : 0
    }

    private static func firstFloat(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKey: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKey: AliasKeys
    ) throws -> Float? {
        if let value = try primary.decodeIfPresent(Float.self, forKey: primaryKey) { return value }
        return try alias.decodeIfPresent(Float.self, forKey: aliasKey)
    }

    private static func decodeTieWordEmbeddings(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ alias: KeyedDecodingContainer<AliasKeys>
    ) throws -> Bool {
        if let value = try primary.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) { return value }
        return try alias.decodeIfPresent(Bool.self, forKey: .tieEmbeddings) ?? false
    }

    private static func decodeAttentionBias(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ alias: KeyedDecodingContainer<AliasKeys>
    ) throws -> Bool {
        if let value = try primary.decodeIfPresent(Bool.self, forKey: .attentionBias) { return value }
        return try alias.decodeIfPresent(Bool.self, forKey: .linearBias) ?? false
    }

    private static func firstInt(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKeys: [CodingKeys],
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKeys: [AliasKeys]
    ) throws -> Int? {
        for key in primaryKeys {
            if let value = try primary.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        for key in aliasKeys {
            if let value = try alias.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        return nil
    }

    private static func requiredInt(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKey: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKeys: [AliasKeys]
    ) throws -> Int {
        if let value = try firstInt(primary, [primaryKey], alias, aliasKeys) {
            return value
        }
        return try primary.decode(Int.self, forKey: primaryKey)
    }

    private static func decodeSamplingProfile(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        genDefaults: FLUNGGenerationDefaultsPayload?,
        fixed: FLUNGSamplerFixedPayload?
    ) throws -> FLUNGSamplingProfile {
        if let explicit = try primary.decodeIfPresent(FLUNGSamplingProfile.self, forKey: .samplingProfile) {
            return explicit
        }
        var profile = FLUNGSamplingProfile(
            temperature: genDefaults?.temperature ?? 0.3,
            topP: genDefaults?.topP ?? 0.9,
            sdeGamma: fixed?.sdeGamma ?? 5.0,
            tMin: fixed?.tMin ?? 0.01,
            seed: genDefaults?.seed ?? 1973
        )
        profile.epsMin = fixed?.epsMin ?? 0.001
        profile.flowResidualScale = fixed?.flowResidualScale ?? 1.0
        return profile
    }

    private static func decodeEOSTokenId(from container: KeyedDecodingContainer<CodingKeys>) throws -> Int? {
        if let single = try? container.decodeIfPresent(Int.self, forKey: .eosTokenId) {
            return single
        }
        if let multiple = try? container.decodeIfPresent([Int].self, forKey: .eosTokenId) {
            return multiple.first
        }
        return nil
    }
}
