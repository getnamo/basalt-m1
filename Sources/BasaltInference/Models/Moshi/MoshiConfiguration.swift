import Foundation
import BasaltCore

public struct MoshiDepformerConfiguration: Sendable, Codable, Equatable {
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public var headDim: Int
    public let intermediateSize: Int
    public let weightsPerStep: Bool

    public init(
        hiddenSize: Int = 1_024,
        numHiddenLayers: Int = 6,
        numAttentionHeads: Int = 16,
        numKeyValueHeads: Int = 16,
        intermediateSize: Int = 2_816,
        weightsPerStep: Bool = true
    ) {
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = hiddenSize / max(1, numAttentionHeads)
        self.intermediateSize = intermediateSize
        self.weightsPerStep = weightsPerStep
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let dim = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1_024
        let layers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 6
        let heads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        let kvHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? heads
        let explicitHeadDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        let ff = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 2_816
        let perStep = try c.decodeIfPresent(Bool.self, forKey: .weightsPerStep) ?? true
        self.hiddenSize = dim
        self.numHiddenLayers = layers
        self.numAttentionHeads = heads
        self.numKeyValueHeads = kvHeads
        self.headDim = explicitHeadDim ?? (dim / max(1, heads))
        self.intermediateSize = ff
        self.weightsPerStep = perStep
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "depformer_dim"
        case numHiddenLayers = "depformer_num_layers"
        case numAttentionHeads = "depformer_num_heads"
        case numKeyValueHeads = "depformer_num_kv_heads"
        case headDim = "depformer_head_dim"
        case intermediateSize = "depformer_dim_feedforward"
        case weightsPerStep = "depformer_weights_per_step"
    }
}

public struct MoshiConfiguration: Decodable, Sendable, Equatable {
    public let modelType: String
    public let textVocabSize: Int
    public let textPaddingId: Int
    public let textStartId: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let maxContext: Int
    public let audioVocabSize: Int
    public let numAgentCodebooks: Int
    public let numUserCodebooks: Int
    public let delays: [Int]
    public let tieWordEmbeddings: Bool
    public let depformer: MoshiDepformerConfiguration
    public let mimiConfig: MimiCodecConfig?

    public var audioEmbeddingVocabSize: Int { audioVocabSize + 1 }
    public var audioPaddingId: Int { audioVocabSize }
    public var totalCodebooks: Int { numAgentCodebooks + numUserCodebooks }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textVocabSize = "text_card"
        case vocabSize = "vocab_size"
        case textPaddingId = "text_padding_id"
        case textStartId = "text_start_id"
        case dim
        case hiddenSize = "hidden_size"
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case numHeads = "num_heads"
        case numAttentionHeads = "num_attention_heads"
        case numKVHeads = "num_kv_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case hiddenScale = "hidden_scale"
        case intermediateSize = "intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case normEps = "norm_eps"
        case ropeTheta = "rope_theta"
        case ropeMaxPeriod = "rope_max_period"
        case maxContext = "context"
        case maxPositionEmbeddings = "max_position_embeddings"
        case audioVocabSize = "card"
        case audioVocabAlt = "audio_vocab_size"
        case nQ = "n_q"
        case depQ = "dep_q"
        case numAgentCodebooks = "num_agent_codebooks"
        case numUserCodebooks = "num_user_codebooks"
        case delays
        case tieWordEmbeddings = "tie_word_embeddings"
        case depformer
        case depformerDim = "depformer_dim"
        case depformerLayers = "depformer_num_layers"
        case depformerHeads = "depformer_num_heads"
        case depformerKVHeads = "depformer_num_kv_heads"
        case depformerHeadDim = "depformer_head_dim"
        case depformerFeedforward = "depformer_dim_feedforward"
        case depformerWeightsPerStep = "depformer_weights_per_step"
        case mimiConfig = "mimi_config"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "moshi"
        textVocabSize = try c.decodeIfPresent(Int.self, forKey: .textVocabSize)
            ?? c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 32_000
        textPaddingId = try c.decodeIfPresent(Int.self, forKey: .textPaddingId) ?? 3
        textStartId = try c.decodeIfPresent(Int.self, forKey: .textStartId) ?? 1
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? c.decodeIfPresent(Int.self, forKey: .dim) ?? 4_096
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numLayers) ?? 32
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 32
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numKVHeads) ?? numAttentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hiddenSize / max(1, numAttentionHeads))
        let scale = try c.decodeIfPresent(Double.self, forKey: .hiddenScale) ?? 4.125
        let scaledFF = Int((Double(hiddenSize) * scale * 2.0 / 3.0).rounded())
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? max(64, scaledFF)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps)
            ?? c.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-8
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ?? c.decodeIfPresent(Float.self, forKey: .ropeMaxPeriod) ?? 10_000.0
        maxContext = try c.decodeIfPresent(Int.self, forKey: .maxContext)
            ?? c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 3_000
        audioVocabSize = try c.decodeIfPresent(Int.self, forKey: .audioVocabSize)
            ?? c.decodeIfPresent(Int.self, forKey: .audioVocabAlt) ?? 2_048
        let depQ = try c.decodeIfPresent(Int.self, forKey: .depQ)
            ?? c.decodeIfPresent(Int.self, forKey: .numAgentCodebooks) ?? 8
        let totalQ = try c.decodeIfPresent(Int.self, forKey: .nQ) ?? (depQ * 2)
        numAgentCodebooks = depQ
        numUserCodebooks = try c.decodeIfPresent(Int.self, forKey: .numUserCodebooks) ?? max(0, totalQ - depQ)
        delays = try c.decodeIfPresent([Int].self, forKey: .delays) ?? Self.defaultDelays(count: depQ)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        depformer = try Self.decodeDepformer(c)
        mimiConfig = try c.decodeIfPresent(MimiCodecConfig.self, forKey: .mimiConfig)
    }

    private static func decodeDepformer(_ c: KeyedDecodingContainer<CodingKeys>) throws -> MoshiDepformerConfiguration {
        if let nested = try c.decodeIfPresent(MoshiDepformerConfiguration.self, forKey: .depformer) {
            return nested
        }
        let dim = try c.decodeIfPresent(Int.self, forKey: .depformerDim) ?? 1_024
        let layers = try c.decodeIfPresent(Int.self, forKey: .depformerLayers) ?? 6
        let heads = try c.decodeIfPresent(Int.self, forKey: .depformerHeads) ?? 16
        let kvHeads = try c.decodeIfPresent(Int.self, forKey: .depformerKVHeads) ?? heads
        let explicitHeadDim = try c.decodeIfPresent(Int.self, forKey: .depformerHeadDim)
        let ff = try c.decodeIfPresent(Int.self, forKey: .depformerFeedforward) ?? 2_816
        let perStep = try c.decodeIfPresent(Bool.self, forKey: .depformerWeightsPerStep) ?? true
        var dep = MoshiDepformerConfiguration(
            hiddenSize: dim,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            numKeyValueHeads: kvHeads,
            intermediateSize: ff,
            weightsPerStep: perStep
        )
        if let explicitHeadDim {
            dep.headDim = explicitHeadDim
        }
        return dep
    }

    private static func defaultDelays(count: Int) -> [Int] {
        (0 ..< max(1, count)).map { $0 <= 1 ? 0 : 1 }
    }

    private var hasValidTemporalHeads: Bool {
        numAttentionHeads >= 1 && numKeyValueHeads >= 1
            && numAttentionHeads.isMultiple(of: numKeyValueHeads)
            && headDim >= 2 && headDim.isMultiple(of: 2)
    }

    private var hasValidDepformer: Bool {
        depformer.hiddenSize >= 8 && depformer.numHiddenLayers >= 1
            && depformer.numAttentionHeads >= 1 && depformer.numKeyValueHeads >= 1
            && depformer.numAttentionHeads.isMultiple(of: depformer.numKeyValueHeads)
            && depformer.headDim >= 2
    }

    private var hasValidWidths: Bool {
        textVocabSize >= 16 && hiddenSize >= 16 && numHiddenLayers >= 1
            && intermediateSize >= 16 && audioVocabSize >= 8
            && numAgentCodebooks >= 1 && rmsNormEps > 0
    }

    public func validated(path: String = "MoshiConfiguration") throws -> MoshiConfiguration {
        guard hasValidTemporalHeads && hasValidDepformer && hasValidWidths else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "moshi: invalid configuration dimensions")
        }
        return self
    }
}
