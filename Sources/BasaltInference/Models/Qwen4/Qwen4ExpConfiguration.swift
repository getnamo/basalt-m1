import BasaltCore
import Foundation

public enum Qwen4PLEMode: String, Codable, Sendable, Equatable {
    case none
    case legacySharded
    case engramMultiHead
}

public struct Qwen4MTPConfiguration: Codable, Sendable, Equatable {
    public var numHiddenLayers: Int
    public var useDedicatedEmbeddings: Bool
    public var hybrid: Bool?
    public var layerTypes: [String]?
    public var ropeTheta: Float?

    enum CodingKeys: String, CodingKey {
        case numHiddenLayers = "num_hidden_layers"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case useDedicatedEmbeddings = "use_dedicated_embeddings"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case hybrid
        case layerTypes = "layer_types"
        case ropeTheta = "rope_theta"
    }

    public init(
        numHiddenLayers: Int = 0,
        useDedicatedEmbeddings: Bool = false,
        hybrid: Bool? = nil,
        layerTypes: [String]? = nil,
        ropeTheta: Float? = nil
    ) {
        self.numHiddenLayers = numHiddenLayers
        self.useDedicatedEmbeddings = useDedicatedEmbeddings
        self.hybrid = hybrid
        self.layerTypes = layerTypes
        self.ropeTheta = ropeTheta
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let layers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
        let altLayers = try c.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers)
        self.numHiddenLayers = layers ?? altLayers ?? 0
        let dedicated = try c.decodeIfPresent(Bool.self, forKey: .useDedicatedEmbeddings)
        let altDedicated = try c.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings)
        self.useDedicatedEmbeddings = dedicated ?? altDedicated ?? false
        self.hybrid = try c.decodeIfPresent(Bool.self, forKey: .hybrid)
        self.layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        self.ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(useDedicatedEmbeddings, forKey: .useDedicatedEmbeddings)
        try c.encodeIfPresent(hybrid, forKey: .hybrid)
        try c.encodeIfPresent(layerTypes, forKey: .layerTypes)
        try c.encodeIfPresent(ropeTheta, forKey: .ropeTheta)
    }
}

public struct Qwen4ExpConfiguration: Codable, Sendable {
    public var base: Qwen4Configuration
    public var numExperts: Int
    public var numExpertsPerToken: Int
    public var moeIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var normTopkProb: Bool
    public var decoderSparseStep: Int
    public var mlpOnlyLayers: [Int]
    public var pleLayerIdx: Int
    public var pleLayerIds: [Int]
    public var pleEmbeddingDim: Int
    public var pleVocabSize: Int
    public var ngramVocabSizeBase: Int?
    public var makeNGramVocabSizeDivisibleBy: Int
    public var pleNGramSize: Int
    public var headsPerNGram: Int
    public var pleNumShards: Int
    public var pleConvKernelSize: Int
    public var seed: Int
    public var languageModelOnly: Bool
    public var mtpConfig: Qwen4MTPConfiguration?
    public var latentSize: Int?
    public var latentGroups: Int
    public var expertLabels: [Int]?
    public var weightBlockSize: [Int]?

    enum OuterKeys: String, CodingKey {
        case textConfig = "text_config"
        case languageModelOnly = "language_model_only"
        case mtp
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case quantizationConfig = "quantization_config"
        case quantization
    }

    enum MoEAndPLEKeys: String, CodingKey {
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case numExpertsPerToken = "num_experts_per_token"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case normTopkProb = "norm_topk_prob"
        case decoderSparseStep = "decoder_sparse_step"
        case mlpOnlyLayers = "mlp_only_layers"
        case pleLayerIdx = "ple_layer_idx"
        case pleLayerIds = "ple_layer_ids"
        case pleEmbedDim = "ple_embed_dim"
        case pleEmbeddingDim = "ple_embedding_dim"
        case pleVocabSize = "ple_vocab_size"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case makeNGramVocabSizeDivisibleBy = "make_ngram_vocab_size_divisible_by"
        case ngramSize = "ngram_size"
        case pleNGramSize = "ple_ngram_size"
        case headsPerNGram = "heads_per_ngram"
        case splitNGramParts = "split_ngram_parts"
        case pleNumShards = "ple_num_shards"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case seed
        case languageModelOnly = "language_model_only"
        case mtp
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case latentSize = "latent_size"
        case latentGroups = "latent_groups"
        case expertLabels = "expert_labels"
        case quantizationConfig = "quantization_config"
        case quantization
    }

    public init(from decoder: Decoder) throws {
        var decodedBase = try Qwen4Configuration(from: decoder)
        if decodedBase.modelType == "qwen4_vision" || decodedBase.modelType == "qwen4_text" {
            decodedBase.modelType = "qwen4_exp"
        }
        self.base = decodedBase

        let outer = try decoder.container(keyedBy: OuterKeys.self)
        let c = outer.contains(.textConfig)
            ? try outer.nestedContainer(keyedBy: MoEAndPLEKeys.self, forKey: .textConfig)
            : try decoder.container(keyedBy: MoEAndPLEKeys.self)

        let moe = try Self.decodeMoEFields(from: c)
        self.numExperts = moe.numExperts
        self.numExpertsPerToken = moe.numExpertsPerToken
        self.moeIntermediateSize = moe.moeIntermediateSize
        self.sharedExpertIntermediateSize = moe.sharedExpertIntermediateSize
        self.normTopkProb = moe.normTopkProb
        self.decoderSparseStep = moe.decoderSparseStep
        self.mlpOnlyLayers = moe.mlpOnlyLayers

        let ple = try Self.decodePLEFields(from: c, hiddenSize: decodedBase.hiddenSize)
        self.pleLayerIdx = ple.layerIdx
        self.pleLayerIds = ple.layerIds
        self.pleEmbeddingDim = ple.embedDim
        self.pleVocabSize = ple.vocabSize
        self.ngramVocabSizeBase = ple.vocabBase
        self.makeNGramVocabSizeDivisibleBy = ple.divisibleBy
        self.pleNGramSize = ple.ngramSize
        self.headsPerNGram = ple.headsPerNGram
        self.pleNumShards = ple.numShards
        self.pleConvKernelSize = ple.convKernelSize
        self.seed = ple.seed

        let extras = try Self.decodeExtraFields(outer: outer, text: c)
        self.languageModelOnly = extras.languageModelOnly
        self.mtpConfig = extras.mtpConfig
        self.latentSize = extras.latentSize
        self.latentGroups = extras.latentGroups
        self.expertLabels = extras.expertLabels
        self.weightBlockSize = extras.weightBlockSize
    }
}

private struct Qwen4BlockSizeProbe: Decodable {
    let weightBlockSize: [Int]?

    enum CodingKeys: String, CodingKey {
        case weightBlockSize = "weight_block_size"
    }
}

extension Qwen4ExpConfiguration {
    private struct DecodedMoE {
        let numExperts: Int
        let numExpertsPerToken: Int
        let moeIntermediateSize: Int
        let sharedExpertIntermediateSize: Int
        let normTopkProb: Bool
        let decoderSparseStep: Int
        let mlpOnlyLayers: [Int]
    }

    private struct DecodedPLE {
        let layerIdx: Int
        let layerIds: [Int]
        let embedDim: Int
        let vocabSize: Int
        let vocabBase: Int?
        let divisibleBy: Int
        let ngramSize: Int
        let headsPerNGram: Int
        let numShards: Int
        let convKernelSize: Int
        let seed: Int
    }

    private struct DecodedExtras {
        let languageModelOnly: Bool
        let mtpConfig: Qwen4MTPConfiguration?
        let latentSize: Int?
        let latentGroups: Int
        let expertLabels: [Int]?
        let weightBlockSize: [Int]?
    }

    private static func decodeMoEFields(from c: KeyedDecodingContainer<MoEAndPLEKeys>) throws -> DecodedMoE {
        let perTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
        let perToken = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken)
        return DecodedMoE(
            numExperts: try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 512,
            numExpertsPerToken: perTok ?? perToken ?? 10,
            moeIntermediateSize: try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 1024,
            sharedExpertIntermediateSize: try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 1024,
            normTopkProb: try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true,
            decoderSparseStep: try c.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1,
            mlpOnlyLayers: try c.decodeIfPresent([Int].self, forKey: .mlpOnlyLayers) ?? []
        )
    }

    private static func decodePLEFields(
        from c: KeyedDecodingContainer<MoEAndPLEKeys>,
        hiddenSize: Int
    ) throws -> DecodedPLE {
        let ids = try c.decodeIfPresent([Int].self, forKey: .pleLayerIds) ?? []
        let explicitIdx = try c.decodeIfPresent(Int.self, forKey: .pleLayerIdx)
        let hfDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbedDim)
        let legacyDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbeddingDim)
        let hfNGram = try c.decodeIfPresent(Int.self, forKey: .ngramSize)
        let legacyNGram = try c.decodeIfPresent(Int.self, forKey: .pleNGramSize)
        let hfShards = try c.decodeIfPresent(Int.self, forKey: .splitNGramParts)
        let legacyShards = try c.decodeIfPresent(Int.self, forKey: .pleNumShards)
        return DecodedPLE(
            layerIdx: explicitIdx ?? ids.first.map { max(0, $0 - 1) } ?? 2,
            layerIds: ids,
            embedDim: hfDim ?? legacyDim ?? hiddenSize,
            vocabSize: try c.decodeIfPresent(Int.self, forKey: .pleVocabSize) ?? 0,
            vocabBase: try c.decodeIfPresent(Int.self, forKey: .ngramVocabSizeBase),
            divisibleBy: try c.decodeIfPresent(Int.self, forKey: .makeNGramVocabSizeDivisibleBy) ?? 128,
            ngramSize: hfNGram ?? legacyNGram ?? 2,
            headsPerNGram: try c.decodeIfPresent(Int.self, forKey: .headsPerNGram) ?? 8,
            numShards: hfShards ?? legacyShards ?? 1,
            convKernelSize: try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4,
            seed: try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        )
    }

    private static func decodeExtraFields(
        outer: KeyedDecodingContainer<OuterKeys>,
        text: KeyedDecodingContainer<MoEAndPLEKeys>
    ) throws -> DecodedExtras {
        let innerLMOnly = try text.decodeIfPresent(Bool.self, forKey: .languageModelOnly)
        let outerLMOnly = try outer.decodeIfPresent(Bool.self, forKey: .languageModelOnly)
        let blockProbe = (try? text.decodeIfPresent(Qwen4BlockSizeProbe.self, forKey: .quantizationConfig))
            ?? (try? text.decodeIfPresent(Qwen4BlockSizeProbe.self, forKey: .quantization))
            ?? (try? outer.decodeIfPresent(Qwen4BlockSizeProbe.self, forKey: .quantizationConfig))
            ?? (try? outer.decodeIfPresent(Qwen4BlockSizeProbe.self, forKey: .quantization))
        return DecodedExtras(
            languageModelOnly: innerLMOnly ?? outerLMOnly ?? false,
            mtpConfig: try decodeMTP(outer: outer, text: text),
            latentSize: try text.decodeIfPresent(Int.self, forKey: .latentSize),
            latentGroups: try text.decodeIfPresent(Int.self, forKey: .latentGroups) ?? 1,
            expertLabels: try text.decodeIfPresent([Int].self, forKey: .expertLabels),
            weightBlockSize: blockProbe?.weightBlockSize
        )
    }

    private static func decodeMTP(
        outer: KeyedDecodingContainer<OuterKeys>,
        text: KeyedDecodingContainer<MoEAndPLEKeys>
    ) throws -> Qwen4MTPConfiguration? {
        let nested = try text.decodeIfPresent(Qwen4MTPConfiguration.self, forKey: .mtp)
            ?? outer.decodeIfPresent(Qwen4MTPConfiguration.self, forKey: .mtp)
        let flatLayers = try text.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers)
            ?? outer.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers)
        let flatDedicated = try text.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings)
            ?? outer.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings)
        if var resolved = nested {
            if resolved.numHiddenLayers == 0, let flatLayers { resolved.numHiddenLayers = flatLayers }
            if let flatDedicated { resolved.useDedicatedEmbeddings = flatDedicated }
            return resolved
        }
        guard flatLayers != nil || flatDedicated != nil else { return nil }
        return Qwen4MTPConfiguration(
            numHiddenLayers: flatLayers ?? 0,
            useDedicatedEmbeddings: flatDedicated ?? false
        )
    }
}

extension Qwen4ExpConfiguration {
    public func encode(to encoder: Encoder) throws {
        try base.encode(to: encoder)
        var c = encoder.container(keyedBy: MoEAndPLEKeys.self)
        try c.encode(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(decoderSparseStep, forKey: .decoderSparseStep)
        try c.encode(mlpOnlyLayers, forKey: .mlpOnlyLayers)
        try c.encode(pleLayerIdx, forKey: .pleLayerIdx)
        if !pleLayerIds.isEmpty { try c.encode(pleLayerIds, forKey: .pleLayerIds) }
        try c.encode(pleEmbeddingDim, forKey: .pleEmbeddingDim)
        try c.encode(pleVocabSize, forKey: .pleVocabSize)
        try c.encodeIfPresent(ngramVocabSizeBase, forKey: .ngramVocabSizeBase)
        if ngramVocabSizeBase != nil {
            try c.encode(makeNGramVocabSizeDivisibleBy, forKey: .makeNGramVocabSizeDivisibleBy)
            try c.encode(headsPerNGram, forKey: .headsPerNGram)
            try c.encode(pleConvKernelSize, forKey: .pleConvKernelSize)
            try c.encode(seed, forKey: .seed)
        }
        try c.encode(pleNGramSize, forKey: .pleNGramSize)
        try c.encode(pleNumShards, forKey: .pleNumShards)
        if languageModelOnly { try c.encode(languageModelOnly, forKey: .languageModelOnly) }
        try c.encodeIfPresent(mtpConfig, forKey: .mtp)
        try c.encodeIfPresent(latentSize, forKey: .latentSize)
        if latentSize != nil {
            try c.encode(latentGroups, forKey: .latentGroups)
            try c.encodeIfPresent(expertLabels, forKey: .expertLabels)
        }
    }

    public var fp8BlockSize: (Int, Int)? {
        guard let weightBlockSize, weightBlockSize.count >= 2 else { return nil }
        return (max(1, weightBlockSize[0]), max(1, weightBlockSize[1]))
    }

    public var pleMode: Qwen4PLEMode {
        if let baseVocab = ngramVocabSizeBase, baseVocab > 0, !pleLayerIds.isEmpty, pleEmbeddingDim > 0 {
            return .engramMultiHead
        }
        if pleVocabSize > 0, pleEmbeddingDim > 0 {
            return .legacySharded
        }
        return .none
    }

    public var totalEngramHeads: Int {
        max(0, (pleNGramSize - 1) * headsPerNGram)
    }

    public var engramPLELayerIndices: [Int] {
        pleLayerIds.map { $0 - 1 }
    }

    public func engramPLEOrderIndex(for layerIdx: Int) -> Int? {
        guard pleMode == .engramMultiHead else { return nil }
        return pleLayerIds.firstIndex(of: layerIdx + 1)
    }

    public func isMoELayer(_ layerIdx: Int) -> Bool {
        !mlpOnlyLayers.contains(layerIdx)
            && numExperts > 0
            && decoderSparseStep > 0
            && ((layerIdx + 1) % decoderSparseStep == 0)
    }

    public func hasPLE(at layerIdx: Int) -> Bool {
        switch pleMode {
        case .engramMultiHead:
            pleLayerIds.contains(layerIdx + 1)
        case .legacySharded:
            layerIdx == pleLayerIdx
        case .none:
            false
        }
    }
}

extension Qwen4ExpConfiguration {
    public func validated() throws(BasaltError) -> Qwen4ExpConfiguration {
        var copy = self
        copy.base = try base.validated()
        try validateMoE()
        try validatePLE()
        try validateLatent()
        return copy
    }

    private func validateMoE() throws(BasaltError) {
        guard numExperts >= 0, decoderSparseStep >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_exp requires num_experts >= 0 and decoder_sparse_step >= 1"
            )
        }
        if numExperts > 0 {
            guard numExpertsPerToken >= 1, numExpertsPerToken <= numExperts, moeIntermediateSize > 0 else {
                throw .modelConfigurationInvalid(
                    path: base.modelType,
                    reason: "qwen4_exp requires 1 <= num_experts_per_token <= num_experts and moe_intermediate_size > 0"
                )
            }
        }
    }

    private func validatePLE() throws(BasaltError) {
        guard pleLayerIdx >= 0, pleNumShards >= 1, pleNGramSize >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_exp requires ple_layer_idx >= 0, ple_num_shards >= 1, and ple_ngram_size >= 1"
            )
        }
        guard pleMode == .engramMultiHead else { return }
        guard pleNGramSize >= 2, headsPerNGram >= 1, pleConvKernelSize >= 1,
              makeNGramVocabSizeDivisibleBy >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_moe engram PLE requires ngram_size >= 2, heads_per_ngram >= 1, ple_conv_kernel_size >= 1"
            )
        }
        let heads = totalEngramHeads
        guard heads > 0, pleEmbeddingDim > 0, pleEmbeddingDim.isMultiple(of: heads) else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_moe ple_embed_dim (\(pleEmbeddingDim)) must be divisible by total PLE heads (\(heads))"
            )
        }
        guard pleLayerIds.allSatisfy({ $0 >= 1 && $0 <= base.numHiddenLayers }) else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_moe ple_layer_ids \(pleLayerIds) must be 1-based within 1...\(base.numHiddenLayers)"
            )
        }
    }

    private func validateLatent() throws(BasaltError) {
        guard let latentSize else { return }
        guard latentSize > 0, latentGroups >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_exp_latent requires latent_size > 0 and latent_groups >= 1"
            )
        }
        if let expertLabels {
            guard expertLabels.count == numExperts,
                  expertLabels.allSatisfy({ $0 >= 0 && $0 < latentGroups }) else {
                throw .modelConfigurationInvalid(
                    path: base.modelType,
                    reason: "qwen4_exp_latent expert_labels must match num_experts in 0..<\(latentGroups)"
                )
            }
        }
    }
}
