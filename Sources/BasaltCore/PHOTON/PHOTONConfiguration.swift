import Foundation

public enum PHOTONChunkerType: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case concatenate = "concatenate"
    case linear = "linear"
    case meanPool = "mean_pool"
    case conv1d = "conv1d"
}

public enum PHOTONConverterType: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case conv1d = "conv1d"
    case linear = "linear"
    case mlp = "mlp"
}

public enum PHOTONDecodingMode: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case hierGen = "hier_gen"
    case recGen = "rec_gen"

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        switch raw.lowercased() {
        case "hier_gen", "hiergen":
            self = .hierGen
        case "rec_gen", "recgen":
            self = .recGen
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported PHOTON decoding_mode '\(raw)'"
            )
        }
    }
}

public enum PHOTONRouterScoreFunction: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case softmax = "softmax"
    case sigmoid = "sigmoid"
}

public struct PHOTONSparseMoELevelSpec: Codable, Sendable, Equatable, Hashable {
    public var numExperts: Int
    public var numExpertsPerToken: Int
    public var moeIntermediateDim: Int
    public var sharedExpertIntermediateDim: Int
    public var scoreFunction: PHOTONRouterScoreFunction
    public var normTopkProb: Bool
    public var routedScalingFactor: Float

    enum CodingKeys: String, CodingKey {
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case moeIntermediateDim = "moe_intermediate_dim"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateDim = "shared_expert_intermediate_dim"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case scoreFunction = "score_function"
        case routerScoreFunction = "router_score_function"
        case normTopkProb = "norm_topk_prob"
        case routedScalingFactor = "routed_scaling_factor"
    }

    public init(
        numExperts: Int = 8,
        numExpertsPerToken: Int = 2,
        moeIntermediateDim: Int = 64,
        sharedExpertIntermediateDim: Int = 0,
        scoreFunction: PHOTONRouterScoreFunction = .softmax
    ) {
        self.numExperts = numExperts
        self.numExpertsPerToken = numExpertsPerToken
        self.moeIntermediateDim = moeIntermediateDim
        self.sharedExpertIntermediateDim = sharedExpertIntermediateDim
        self.scoreFunction = scoreFunction
        self.normTopkProb = true
        self.routedScalingFactor = 1.0
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 8
        numExpertsPerToken = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 2
        moeIntermediateDim = try Self.firstInt(c, keys: [.moeIntermediateDim, .moeIntermediateSize]) ?? 64
        sharedExpertIntermediateDim = try Self.firstInt(
            c, keys: [.sharedExpertIntermediateDim, .sharedExpertIntermediateSize]
        ) ?? 0
        scoreFunction = try c.decodeIfPresent(PHOTONRouterScoreFunction.self, forKey: .scoreFunction)
            ?? (try c.decodeIfPresent(PHOTONRouterScoreFunction.self, forKey: .routerScoreFunction))
            ?? .softmax
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
    }

    private static func firstInt(
        _ c: KeyedDecodingContainer<CodingKeys>,
        keys: [CodingKeys]
    ) throws -> Int? {
        for key in keys {
            if let value = try c.decodeIfPresent(Int.self, forKey: key) {
                return value
            }
        }
        return nil
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(moeIntermediateDim, forKey: .moeIntermediateDim)
        try c.encode(sharedExpertIntermediateDim, forKey: .sharedExpertIntermediateDim)
        try c.encode(scoreFunction, forKey: .scoreFunction)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
    }

    public func validate(level: Int, path: String) throws(BasaltError) {
        guard numExperts >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "photon level \(level) num_experts (\(numExperts)) must be >= 1")
        }
        guard numExpertsPerToken >= 1, numExpertsPerToken <= numExperts else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon level \(level) num_experts_per_tok (\(numExpertsPerToken)) must be in 1...\(numExperts)"
            )
        }
        guard moeIntermediateDim > 0, sharedExpertIntermediateDim >= 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon level \(level) MoE intermediate dimensions must be positive (shared >= 0)"
            )
        }
        guard routedScalingFactor.isFinite, routedScalingFactor > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon level \(level) routed_scaling_factor must be finite and > 0"
            )
        }
    }
}

public struct PHOTONConfiguration: Codable, Sendable, Equatable, Hashable {
    public static let modelType = "photon"
    public static let supportedModelTypes = ["photon"]
    public static let supportedLevels = 1 ... 4
    public static let maxChunkFactor = 4096
    public static let maxConditioningLength = 4096
    public static let maxMetaContextFactor = 1_048_576

    public var modelType: String
    public var vocabSize: Int
    public var levels: Int
    public var chunkFactors: [Int]
    public var conditioningLengths: [Int]
    public var hiddenDim: Int
    public var encoderEmbedDim: Int?
    public var intermediateDim: Int
    public var numLayers: Int
    public var numHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var maxPositionEmbeddings: Int
    public var tieWordEmbeddings: Bool
    public var chunkerType: PHOTONChunkerType
    public var converterType: PHOTONConverterType
    public var moeSpecs: [PHOTONSparseMoELevelSpec?]?
    public var decodingMode: PHOTONDecodingMode
    public var recursiveLossAlpha: Float
    public var qkNorm: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case levels
        case chunkFactors = "chunk_factors"
        case conditioningLengths = "conditioning_lengths"
        case hiddenDim = "hidden_dim"
        case hiddenSize = "hidden_size"
        case encoderEmbedDim = "encoder_embed_dim"
        case intermediateDim = "intermediate_dim"
        case intermediateSize = "intermediate_size"
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case numHeads = "num_heads"
        case numAttentionHeads = "num_attention_heads"
        case numKVHeads = "num_kv_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case chunkerType = "chunker_type"
        case converterType = "converter_type"
        case moeSpecs = "moe_specs"
        case decodingMode = "decoding_mode"
        case recursiveLossAlpha = "recursive_loss_alpha"
        case qkNorm = "qk_norm"
        case useQKNorm = "use_qk_norm"
    }

    public init(
        vocabSize: Int = 32_000,
        levels: Int = 2,
        chunkFactors: [Int] = [4, 4],
        conditioningLengths: [Int] = [2, 2],
        decodingMode: PHOTONDecodingMode = .hierGen,
        recursiveLossAlpha: Float = 0.3
    ) {
        self.modelType = Self.modelType
        self.vocabSize = vocabSize
        self.levels = levels
        self.chunkFactors = chunkFactors
        self.conditioningLengths = conditioningLengths
        self.hiddenDim = 512
        self.encoderEmbedDim = nil
        self.intermediateDim = 1024
        self.numLayers = 2
        self.numHeads = 8
        self.numKVHeads = 4
        self.headDim = 64
        self.rmsNormEps = 1e-5
        self.ropeTheta = 10_000.0
        self.maxPositionEmbeddings = 32_768
        self.tieWordEmbeddings = false
        self.chunkerType = .concatenate
        self.converterType = .conv1d
        self.moeSpecs = nil
        self.decodingMode = decodingMode
        self.recursiveLossAlpha = recursiveLossAlpha
        self.qkNorm = false
    }
}

extension PHOTONConfiguration {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedLevels = try c.decodeIfPresent(Int.self, forKey: .levels) ?? 2
        let clampedLevels = Swift.max(1, Swift.min(4, decodedLevels))
        let decodedVocab = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 32_000
        let defaultChunks = Array(repeating: 4, count: clampedLevels)
        let defaultConds = Array(repeating: 2, count: clampedLevels)
        let decodedChunks = try c.decodeIfPresent([Int].self, forKey: .chunkFactors) ?? defaultChunks
        let decodedConds = try c.decodeIfPresent([Int].self, forKey: .conditioningLengths) ?? defaultConds
        let decodedMode = try c.decodeIfPresent(PHOTONDecodingMode.self, forKey: .decodingMode) ?? .hierGen
        let decodedAlpha = try c.decodeIfPresent(Float.self, forKey: .recursiveLossAlpha) ?? 0.3
        let decodedHidden = try Self.firstInt(c, keys: [.hiddenDim, .hiddenSize]) ?? 512
        let decodedHeads = try Self.firstInt(c, keys: [.numHeads, .numAttentionHeads]) ?? 8
        self.init(
            vocabSize: decodedVocab,
            levels: decodedLevels,
            chunkFactors: decodedChunks,
            conditioningLengths: decodedConds,
            decodingMode: decodedMode,
            recursiveLossAlpha: decodedAlpha
        )
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        try decodeGeometryAndOptions(from: c, hidden: decodedHidden, heads: decodedHeads)
    }

    private mutating func decodeGeometryAndOptions(
        from c: KeyedDecodingContainer<CodingKeys>,
        hidden: Int,
        heads: Int
    ) throws {
        hiddenDim = hidden
        encoderEmbedDim = try c.decodeIfPresent(Int.self, forKey: .encoderEmbedDim)
        intermediateDim = try Self.firstInt(c, keys: [.intermediateDim, .intermediateSize]) ?? hidden * 2
        numLayers = try Self.firstInt(c, keys: [.numLayers, .numHiddenLayers]) ?? 2
        numHeads = heads
        numKVHeads = try Self.firstInt(c, keys: [.numKVHeads, .numKeyValueHeads]) ?? heads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hidden / Swift.max(1, heads))
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32_768
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        chunkerType = try c.decodeIfPresent(PHOTONChunkerType.self, forKey: .chunkerType) ?? .concatenate
        converterType = try c.decodeIfPresent(PHOTONConverterType.self, forKey: .converterType) ?? .conv1d
        moeSpecs = try c.decodeIfPresent([PHOTONSparseMoELevelSpec?].self, forKey: .moeSpecs)
        qkNorm = try c.decodeIfPresent(Bool.self, forKey: .qkNorm)
            ?? c.decodeIfPresent(Bool.self, forKey: .useQKNorm)
            ?? false
    }

    private static func firstInt(
        _ c: KeyedDecodingContainer<CodingKeys>,
        keys: [CodingKeys]
    ) throws -> Int? {
        for key in keys {
            if let value = try c.decodeIfPresent(Int.self, forKey: key) {
                return value
            }
        }
        return nil
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(levels, forKey: .levels)
        try c.encode(chunkFactors, forKey: .chunkFactors)
        try c.encode(conditioningLengths, forKey: .conditioningLengths)
        try encodeDimensionsAndOptions(to: &c)
    }

    private func encodeDimensionsAndOptions(to c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(hiddenDim, forKey: .hiddenDim)
        try c.encodeIfPresent(encoderEmbedDim, forKey: .encoderEmbedDim)
        try c.encode(intermediateDim, forKey: .intermediateDim)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(numHeads, forKey: .numHeads)
        try c.encode(numKVHeads, forKey: .numKVHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(chunkerType, forKey: .chunkerType)
        try c.encode(converterType, forKey: .converterType)
        try c.encodeIfPresent(moeSpecs, forKey: .moeSpecs)
        try c.encode(decodingMode, forKey: .decodingMode)
        try c.encode(recursiveLossAlpha, forKey: .recursiveLossAlpha)
        try c.encode(qkNorm, forKey: .qkNorm)
    }
}

extension PHOTONConfiguration {
    public var resolvedEncoderEmbedDim: Int {
        if let encoderEmbedDim {
            return encoderEmbedDim
        }
        if chunkerType == .concatenate, let firstChunk = chunkFactors.first, firstChunk > 0, hiddenDim.isMultiple(of: firstChunk) {
            return hiddenDim / firstChunk
        }
        return hiddenDim
    }

    public func moeSpec(at levelIndex: Int) -> PHOTONSparseMoELevelSpec? {
        guard let moeSpecs, levelIndex >= 0, levelIndex < moeSpecs.count else { return nil }
        return moeSpecs[levelIndex]
    }

    public func validated() throws(BasaltError) -> PHOTONConfiguration {
        try validateHierarchy()
        try validateDimensions()
        try validateNumerics()
        try validateMoESpecs()
        return self
    }

    private func validateHierarchy() throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "unsupported PHOTON model_type '\(modelType)'")
        }
        guard Self.supportedLevels.contains(levels) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon levels (\(levels)) must be in 1...4")
        }
        guard chunkFactors.count == levels, conditioningLengths.count == levels else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon chunk_factors (\(chunkFactors.count)) and conditioning_lengths (\(conditioningLengths.count)) must match levels (\(levels))"
            )
        }
        var product = 1
        for (idx, factor) in chunkFactors.enumerated() {
            guard (1 ... Self.maxChunkFactor).contains(factor) else {
                throw .modelConfigurationInvalid(path: modelType, reason: "photon C_\(idx + 1) (\(factor)) must be in 1...\(Self.maxChunkFactor)")
            }
            let (next, overflow) = product.multipliedReportingOverflow(by: factor)
            guard !overflow, next <= Self.maxMetaContextFactor else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "photon cumulative chunk product C_<=L exceeds bound \(Self.maxMetaContextFactor)"
                )
            }
            product = next
        }
        for (idx, condLen) in conditioningLengths.enumerated() {
            guard (1 ... Self.maxConditioningLength).contains(condLen) else {
                throw .modelConfigurationInvalid(path: modelType, reason: "photon R_\(idx + 1) (\(condLen)) must be in 1...\(Self.maxConditioningLength)")
            }
        }
    }

    private func validateDimensions() throws(BasaltError) {
        guard vocabSize > 0, hiddenDim > 0, intermediateDim > 0, numLayers > 0,
              numHeads > 0, numKVHeads > 0, headDim > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon requires strictly positive model dimensions and layer/head counts")
        }
        guard numHeads.isMultiple(of: numKVHeads) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon num_heads (\(numHeads)) must be divisible by num_kv_heads (\(numKVHeads))"
            )
        }
        guard headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon head_dim (\(headDim)) must be even for RoPE")
        }
        if let encoderEmbedDim, encoderEmbedDim <= 0 {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon encoder_embed_dim (\(encoderEmbedDim)) must be positive")
        }
        guard resolvedEncoderEmbedDim > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon resolved encoder embedding dimension must be positive")
        }
    }

    private func validateNumerics() throws(BasaltError) {
        guard rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon rms_norm_eps must be finite and > 0")
        }
        guard ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon rope_theta must be finite and > 0")
        }
        guard recursiveLossAlpha.isFinite, recursiveLossAlpha >= 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "photon recursive_loss_alpha must be finite and >= 0")
        }
    }

    private func validateMoESpecs() throws(BasaltError) {
        guard let moeSpecs else { return }
        guard moeSpecs.count == levels else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon moe_specs count (\(moeSpecs.count)) must match levels (\(levels))"
            )
        }
        for (idx, spec) in moeSpecs.enumerated() {
            if let spec {
                try spec.validate(level: idx + 1, path: modelType)
            }
        }
    }
}
