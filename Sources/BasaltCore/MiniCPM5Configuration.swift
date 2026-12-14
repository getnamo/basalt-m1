import Foundation

public enum MiniCPM5RopeScalar: Codable, Sendable, Equatable {
    case bool(Bool)
    case int(Int)
    case float(Float)
    case ints([Int])
    case floats([Float])
    case string(String)

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Float.self) {
            self = .float(value)
        } else if let value = try? container.decode([Int].self) {
            self = .ints(value)
        } else if let value = try? container.decode([Float].self) {
            self = .floats(value)
        } else {
            self = .string(try container.decode(String.self))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .bool(let value): try container.encode(value)
        case .int(let value): try container.encode(value)
        case .float(let value): try container.encode(value)
        case .ints(let value): try container.encode(value)
        case .floats(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        }
    }

    public func asFloat() -> Float? {
        switch self {
        case .float(let value): value
        case .int(let value): Float(value)
        default: nil
        }
    }
}

public struct MiniCPM5Configuration: Codable, Sendable, Equatable {
    public static let modelType = "minicpm5_moe"
    public static let supportedModelTypes = [modelType, "minicpm5-moe", "minicpm5"]

    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var ropeScaling: [String: MiniCPM5RopeScalar]?
    public var maxPositionEmbeddings: Int
    public var attentionBias: Bool
    public var tieWordEmbeddings: Bool
    public var useGatedAttention: Bool
    public var useQKNorm: Bool
    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var moeIntermediateSize: Int
    public var numSharedExperts: Int
    public var sharedExpertIntermediateSize: Int
    public var routedScalingFactor: Float
    public var normTopkProb: Bool
    public var firstKDenseReplace: Int
    public var decoderSparseStep: Int
    public var mlpOnlyLayers: [Int]
    public var mlpLayerTypes: [String]?
    public var nGroup: Int
    public var topkGroup: Int
    public var scoringFunc: String
    public var routerExpertBias: Bool
    public var scaleEmb: Float
    public var scaleDepth: Float?
    public var dimModelBase: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case ropeParameters = "rope_parameters"
        case maxPositionEmbeddings = "max_position_embeddings"
        case attentionBias = "attention_bias"
        case tieWordEmbeddings = "tie_word_embeddings"
        case useGatedAttention = "use_gated_attention"
        case useQKNorm = "use_qk_norm"
        case numExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case numSharedExperts = "n_shared_experts"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case routedScalingFactor = "routed_scaling_factor"
        case normTopkProb = "norm_topk_prob"
        case firstKDenseReplace = "first_k_dense_replace"
        case decoderSparseStep = "decoder_sparse_step"
        case mlpOnlyLayers = "mlp_only_layers"
        case mlpLayerTypes = "mlp_layer_types"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case scoringFunc = "scoring_func"
        case routerExpertBias = "moe_router_enable_expert_bias"
        case scaleEmb = "scale_emb"
        case scaleDepth = "scale_depth"
        case dimModelBase = "dim_model_base"
    }

    private enum AliasKeys: String, CodingKey {
        case textConfig = "text_config"
        case numExperts = "num_experts"
        case numLocalExperts = "num_local_experts"
        case numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts"
        case moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case routerScoreFunction = "router_score_function"
        case routerExpertBias = "router_expert_bias"
    }

    public init(from decoder: any Decoder) throws {
        let rootC = try decoder.container(keyedBy: CodingKeys.self)
        let rootA = try decoder.container(keyedBy: AliasKeys.self)
        let useNested = !rootC.contains(.hiddenSize) && rootA.contains(.textConfig)
        let c = useNested ? try rootA.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig) : rootC
        let a = useNested ? try rootA.nestedContainer(keyedBy: AliasKeys.self, forKey: .textConfig) : rootA

        let decodedHidden = try c.decode(Int.self, forKey: .hiddenSize)
        let decodedHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        let ropeParams = try c.decodeIfPresent([String: MiniCPM5RopeScalar].self, forKey: .ropeParameters)
        let rootModelType = try rootC.decodeIfPresent(String.self, forKey: .modelType)

        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? rootModelType ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? (try rootC.decode(Int.self, forKey: .vocabSize))
        hiddenSize = decodedHidden
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = decodedHeads
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? decodedHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (decodedHeads > 0 ? decodedHidden / decodedHeads : 0)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeScaling = try c.decodeIfPresent([String: MiniCPM5RopeScalar].self, forKey: .ropeScaling) ?? ropeParams
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? ropeParams?["rope_theta"]?.asFloat() ?? 5_000_000.0
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 524_288
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? (try rootC.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings))
            ?? false
        useGatedAttention = try c.decodeIfPresent(Bool.self, forKey: .useGatedAttention) ?? true
        useQKNorm = try c.decodeIfPresent(Bool.self, forKey: .useQKNorm) ?? false

        let moe = try Self.decodeMoEFields(c: c, a: a)
        numExperts = moe.numExperts
        numExpertsPerTok = moe.numExpertsPerTok
        moeIntermediateSize = moe.moeIntermediateSize
        numSharedExperts = moe.numSharedExperts
        sharedExpertIntermediateSize = moe.sharedExpertIntermediateSize
        routedScalingFactor = moe.routedScalingFactor
        normTopkProb = moe.normTopkProb
        firstKDenseReplace = moe.firstKDenseReplace
        decoderSparseStep = moe.decoderSparseStep
        mlpOnlyLayers = moe.mlpOnlyLayers
        mlpLayerTypes = moe.mlpLayerTypes
        nGroup = moe.nGroup
        topkGroup = moe.topkGroup
        scoringFunc = moe.scoringFunc
        routerExpertBias = moe.routerExpertBias

        scaleEmb = try c.decodeIfPresent(Float.self, forKey: .scaleEmb) ?? 1.0
        scaleDepth = try c.decodeIfPresent(Float.self, forKey: .scaleDepth)
        dimModelBase = try c.decodeIfPresent(Int.self, forKey: .dimModelBase) ?? decodedHidden
    }
}

extension MiniCPM5Configuration {
    private struct DecodedMoE {
        let numExperts: Int
        let numExpertsPerTok: Int
        let moeIntermediateSize: Int
        let numSharedExperts: Int
        let sharedExpertIntermediateSize: Int
        let routedScalingFactor: Float
        let normTopkProb: Bool
        let firstKDenseReplace: Int
        let decoderSparseStep: Int
        let mlpOnlyLayers: [Int]
        let mlpLayerTypes: [String]?
        let nGroup: Int
        let topkGroup: Int
        let scoringFunc: String
        let routerExpertBias: Bool
    }

    private static func decodeMoEFields(
        c: KeyedDecodingContainer<CodingKeys>,
        a: KeyedDecodingContainer<AliasKeys>
    ) throws -> DecodedMoE {
        let experts = try c.decodeIfPresent(Int.self, forKey: .numExperts)
            ?? a.decodeIfPresent(Int.self, forKey: .numExperts)
            ?? a.decodeIfPresent(Int.self, forKey: .numLocalExperts)
            ?? 160
        let topK = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
            ?? a.decodeIfPresent(Int.self, forKey: .numExpertsPerToken)
            ?? 16
        let moeInter = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 512
        let explicitSharedInter = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
            ?? a.decodeIfPresent(Int.self, forKey: .moeSharedExpertIntermediateSize)
        let explicitSharedCount = try c.decodeIfPresent(Int.self, forKey: .numSharedExperts)
            ?? a.decodeIfPresent(Int.self, forKey: .numSharedExperts)
        let sharedCount = explicitSharedCount ?? (explicitSharedInter == 0 ? 0 : 1)
        let sharedInter = explicitSharedInter ?? (moeInter * max(0, sharedCount))
        let scoreFn = try c.decodeIfPresent(String.self, forKey: .scoringFunc)
            ?? a.decodeIfPresent(String.self, forKey: .routerScoreFunction)
            ?? "sigmoid"
        let expertBias = try c.decodeIfPresent(Bool.self, forKey: .routerExpertBias)
            ?? a.decodeIfPresent(Bool.self, forKey: .routerExpertBias)
            ?? (scoreFn == "sigmoid")

        return DecodedMoE(
            numExperts: experts,
            numExpertsPerTok: topK,
            moeIntermediateSize: moeInter,
            numSharedExperts: sharedCount,
            sharedExpertIntermediateSize: sharedInter,
            routedScalingFactor: try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 3.66,
            normTopkProb: try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true,
            firstKDenseReplace: try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1,
            decoderSparseStep: try c.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1,
            mlpOnlyLayers: try c.decodeIfPresent([Int].self, forKey: .mlpOnlyLayers) ?? [],
            mlpLayerTypes: try c.decodeIfPresent([String].self, forKey: .mlpLayerTypes),
            nGroup: try c.decodeIfPresent(Int.self, forKey: .nGroup) ?? 1,
            topkGroup: try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1,
            scoringFunc: scoreFn,
            routerExpertBias: expertBias
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try encodeCore(to: &c)
        try encodeMoEAndScaling(to: &c)
    }

    private func encodeCore(to c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(useGatedAttention, forKey: .useGatedAttention)
        try c.encode(useQKNorm, forKey: .useQKNorm)
    }

    private func encodeMoEAndScaling(to c: inout KeyedEncodingContainer<CodingKeys>) throws {
        try c.encode(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(numSharedExperts, forKey: .numSharedExperts)
        try c.encode(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(firstKDenseReplace, forKey: .firstKDenseReplace)
        try c.encode(decoderSparseStep, forKey: .decoderSparseStep)
        try c.encode(mlpOnlyLayers, forKey: .mlpOnlyLayers)
        try c.encodeIfPresent(mlpLayerTypes, forKey: .mlpLayerTypes)
        try c.encode(nGroup, forKey: .nGroup)
        try c.encode(topkGroup, forKey: .topkGroup)
        try c.encode(scoringFunc, forKey: .scoringFunc)
        try c.encode(routerExpertBias, forKey: .routerExpertBias)
        try c.encode(scaleEmb, forKey: .scaleEmb)
        try c.encodeIfPresent(scaleDepth, forKey: .scaleDepth)
        try c.encode(dimModelBase, forKey: .dimModelBase)
    }
}

extension MiniCPM5Configuration {
    public var residualScale: Float {
        scaleDepth.map { $0 / Float(max(1, numHiddenLayers)).squareRoot() } ?? 1.0
    }

    public var logitScale: Float {
        (dimModelBase > 0 && hiddenSize > 0) ? Float(dimModelBase) / Float(hiddenSize) : 1.0
    }

    public var hasSharedExpert: Bool {
        numSharedExperts > 0 && sharedExpertIntermediateSize > 0
    }

    public func isMoELayer(_ index: Int) -> Bool {
        guard index >= 0, index < numHiddenLayers, numExperts > 0, !mlpOnlyLayers.contains(index) else {
            return false
        }
        if let mlpLayerTypes, index < mlpLayerTypes.count {
            return mlpLayerTypes[index] == "sparse"
        }
        guard index >= firstKDenseReplace else { return false }
        return (index - firstKDenseReplace).isMultiple(of: max(1, decoderSparseStep))
    }

    public func validated() throws(BasaltError) -> MiniCPM5Configuration {
        try validateCore()
        try validateMuP()
        try validateMoE()
        return self
    }

    private func validateCore() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0,
              maxPositionEmbeddings > 0, rmsNormEps.isFinite, rmsNormEps > 0,
              ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe requires positive vocab_size, hidden_size, intermediate_size, num_hidden_layers, max_position_embeddings, rms_norm_eps, and rope_theta"
            )
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads),
              headDim > 0, headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe requires num_attention_heads (\(numAttentionHeads)) divisible by num_key_value_heads (\(numKeyValueHeads)) and even positive head_dim (\(headDim))"
            )
        }
    }

    private func validateMuP() throws(BasaltError) {
        guard dimModelBase > 0, scaleEmb.isFinite, scaleEmb > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe requires positive dim_model_base (\(dimModelBase)) and scale_emb (\(scaleEmb))"
            )
        }
        if let scaleDepth {
            guard scaleDepth.isFinite, scaleDepth > 0 else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "minicpm5_moe scale_depth (\(scaleDepth)) must be finite and positive"
                )
            }
        }
    }

    private func validateMoE() throws(BasaltError) {
        guard numExperts >= 0, firstKDenseReplace >= 0, decoderSparseStep >= 1,
              numSharedExperts >= 0, sharedExpertIntermediateSize >= 0,
              routedScalingFactor.isFinite, routedScalingFactor > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe MoE counts, sparse step, and routed_scaling_factor must be valid"
            )
        }
        if let mlpLayerTypes {
            guard mlpLayerTypes.count == numHiddenLayers,
                  mlpLayerTypes.allSatisfy({ $0 == "dense" || $0 == "sparse" }) else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "minicpm5_moe mlp_layer_types must have \(numHiddenLayers) entries of 'dense' or 'sparse'"
                )
            }
        }
        guard (0 ..< numHiddenLayers).contains(where: isMoELayer) else { return }
        guard numExperts > 0, numExpertsPerTok >= 1, numExpertsPerTok <= numExperts, moeIntermediateSize > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe sparse layers require 1 <= num_experts_per_tok <= n_routed_experts (\(numExperts)) and positive moe_intermediate_size"
            )
        }
        guard nGroup >= 1, topkGroup >= 1, topkGroup <= nGroup,
              numExperts.isMultiple(of: nGroup),
              numExpertsPerTok <= topkGroup * (numExperts / nGroup),
              scoringFunc == "sigmoid" || scoringFunc == "softmax" else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "minicpm5_moe requires valid n_group/topk_group divisibility and scoring_func in {'sigmoid', 'softmax'}"
            )
        }
    }
}
