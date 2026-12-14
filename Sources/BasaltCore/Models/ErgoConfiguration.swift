import Foundation

public struct ErgoQuantizationConfig: Codable, Sendable, Equatable {
    public var quantMethod: String?
    public var bits: Int?
    public var groupSize: Int?
    public var mode: String?

    enum CodingKeys: String, CodingKey {
        case quantMethod = "quant_method"
        case bits
        case groupSize = "group_size"
        case mode
    }

    public init(quantMethod: String? = nil, bits: Int? = nil, groupSize: Int? = nil, mode: String? = nil) {
        self.quantMethod = quantMethod
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }

    public var resolvedMode: String {
        (mode ?? quantMethod ?? "affine").lowercased()
    }

    public var effectiveBytesPerWeight: Double {
        let resolved = resolvedMode
        if resolved == "mxfp4" || resolved == "nvfp4" { return 4.25 / 8.0 }
        if resolved == "mxfp8" || resolved == "fp8" { return 8.25 / 8.0 }
        let b = Double(bits ?? 4)
        let g = Double(max(1, groupSize ?? 64))
        return (b + 32.0 / g) / 8.0
    }
}

public struct ErgoFootprint: Sendable, Equatable {
    public let residentParameters: Int64
    public let expertParameters: Int64
    public let residentBytes: ByteCount
    public let expertBytes: ByteCount
    public let kvBytes: ByteCount
    public let totalBytes: ByteCount
    public let fits24GBResident: Bool
    public let requiresExpertStreaming: Bool
    public let fitsWithStreaming: Bool
}

public struct ErgoConfiguration: Sendable, Equatable {
    public static let modelType = "ergo"
    public static let architectureName = "ErgoForCausalLM"
    public static let supportedModelTypes = [modelType]

    public var modelType: String = ErgoConfiguration.modelType
    public var architectures: [String]? = [ErgoConfiguration.architectureName]
    public var vocabSize: Int = 262_144
    public var hiddenSize: Int = 8192
    public var numHiddenLayers: Int = 64
    public var numAttentionHeads: Int = 64
    public var numKeyValueHeads: Int = 8
    public var headDim: Int = 128
    public var firstDenseIntermediateSize: Int = 32_768
    public var numDenseBlocks: Int = 1
    public var intermediateSize: Int = 4096
    public var moeIntermediateSize: Int = 4096
    public var sharedIntermediateSize: Int = 8192
    public var numExperts: Int = 256
    public var numExpertsPerTok: Int = 8
    public var moeExpertOutputRMSNorm: Bool = true
    public var moeRoutedScalingFactor: Float = Float(8.0).squareRoot()
    public var moeRoutingMethod: String = "sigmoid_topk"
    public var moeLoadBalanceStrategy: String = "deepseek"
    public var moeLatentSize: Int = 0
    public var rmsNormEps: Float = 1e-12
    public var ropeTheta: Float = 1_000_000.0
    public var slidingWindow: Int = 512
    public var globalAttentionEveryNLayers: Int = 4
    public var globalAttentionScale: Float? = nil
    public var layerTypes: [String]? = nil
    public var mlpLayerTypes: [String]? = nil
    public var maxPositionEmbeddings: Int = 1_048_576
    public var tieWordEmbeddings: Bool = false
    public var torchDType: String? = "bfloat16"
    public var quantizationConfig: ErgoQuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public func isSlidingLayer(_ index: Int) -> Bool {
        if let layerTypes, layerTypes.indices.contains(index) {
            return layerTypes[index] == "sliding_attention"
        }
        return !(index + 1).isMultiple(of: max(1, globalAttentionEveryNLayers))
    }

    public func isDenseLayer(_ index: Int) -> Bool {
        if let mlpLayerTypes, mlpLayerTypes.indices.contains(index) {
            return mlpLayerTypes[index] == "dense"
        }
        return index < numDenseBlocks
    }

    public func isMoELayer(_ index: Int) -> Bool {
        !isDenseLayer(index) && numExperts > 0
    }
}

extension ErgoConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architectures
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case firstDenseIntermediateSize = "first_dense_intermediate_size"
        case numDenseBlocks = "num_dense_blocks"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedIntermediateSize = "shared_intermediate_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeExpertOutputRMSNorm = "moe_expert_output_rms_norm"
        case moeRoutedScalingFactor = "moe_routed_scaling_factor"
        case moeRoutingMethod = "moe_routing_method"
        case moeLoadBalanceStrategy = "moe_load_balance_strategy"
        case moeLatentSize = "moe_latent_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
        case slidingWindow = "sliding_window"
        case localAttentionWindow = "local_attention_window"
        case globalAttentionEveryNLayers = "global_attention_every_n_layers"
        case globalAttentionScale = "global_attention_scale"
        case layerTypes = "layer_types"
        case mlpLayerTypes = "mlp_layer_types"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case torchDType = "torch_dtype"
        case quantizationConfig = "quantization_config"
        case quantization
    }

    private struct RopeParametersBlock: Decodable {
        struct Entry: Decodable {
            let ropeTheta: Float?
            enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta" }
        }
        let ropeTheta: Float?
        let slidingAttention: Entry?
        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case slidingAttention = "sliding_attention"
        }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        architectures = try c.decodeIfPresent([String].self, forKey: .architectures)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 262_144
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 8192
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 64
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 64
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 8
        let defaultHeadDim = max(1, hiddenSize / max(1, numAttentionHeads))
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? defaultHeadDim
        firstDenseIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .firstDenseIntermediateSize) ?? 32_768
        numDenseBlocks = try c.decodeIfPresent(Int.self, forKey: .numDenseBlocks) ?? 1
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4096
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? intermediateSize
        sharedIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedIntermediateSize) ?? 8192
        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 256
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 8
        moeExpertOutputRMSNorm = try c.decodeIfPresent(Bool.self, forKey: .moeExpertOutputRMSNorm) ?? true
        moeRoutedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .moeRoutedScalingFactor) ?? Float(8.0).squareRoot()
        moeRoutingMethod = try c.decodeIfPresent(String.self, forKey: .moeRoutingMethod) ?? "sigmoid_topk"
        moeLoadBalanceStrategy = try c.decodeIfPresent(String.self, forKey: .moeLoadBalanceStrategy) ?? "deepseek"
        moeLatentSize = try c.decodeIfPresent(Int.self, forKey: .moeLatentSize) ?? 0
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-12
        let ropeParams = try c.decodeIfPresent(RopeParametersBlock.self, forKey: .ropeParameters)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ?? ropeParams?.slidingAttention?.ropeTheta
            ?? ropeParams?.ropeTheta
            ?? 1_000_000.0
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .localAttentionWindow)
            ?? c.decodeIfPresent(Int.self, forKey: .slidingWindow)
            ?? 512
        globalAttentionEveryNLayers = try c.decodeIfPresent(Int.self, forKey: .globalAttentionEveryNLayers) ?? 4
        globalAttentionScale = try c.decodeIfPresent(Float.self, forKey: .globalAttentionScale)
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        mlpLayerTypes = try c.decodeIfPresent([String].self, forKey: .mlpLayerTypes)
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
        quantizationConfig = try c.decodeIfPresent(ErgoQuantizationConfig.self, forKey: .quantizationConfig)
            ?? c.decodeIfPresent(ErgoQuantizationConfig.self, forKey: .quantization)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(architectures, forKey: .architectures)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(firstDenseIntermediateSize, forKey: .firstDenseIntermediateSize)
        try c.encode(numDenseBlocks, forKey: .numDenseBlocks)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(sharedIntermediateSize, forKey: .sharedIntermediateSize)
        try c.encode(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(moeExpertOutputRMSNorm, forKey: .moeExpertOutputRMSNorm)
        try c.encode(moeRoutedScalingFactor, forKey: .moeRoutedScalingFactor)
        try c.encode(moeRoutingMethod, forKey: .moeRoutingMethod)
        try c.encode(moeLoadBalanceStrategy, forKey: .moeLoadBalanceStrategy)
        try c.encode(moeLatentSize, forKey: .moeLatentSize)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(slidingWindow, forKey: .localAttentionWindow)
        try c.encode(globalAttentionEveryNLayers, forKey: .globalAttentionEveryNLayers)
        try c.encodeIfPresent(globalAttentionScale, forKey: .globalAttentionScale)
        try c.encodeIfPresent(layerTypes, forKey: .layerTypes)
        try c.encodeIfPresent(mlpLayerTypes, forKey: .mlpLayerTypes)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
        try c.encodeIfPresent(quantizationConfig, forKey: .quantizationConfig)
    }
}

extension ErgoConfiguration {
    public func validated() throws -> ErgoConfiguration {
        try validateDimensions()
        return self
    }

    public func validateDimensions() throws {
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: modelType, reason: "ergo requires positive vocab_size, hidden_size, and num_hidden_layers")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0, numAttentionHeads.isMultiple(of: numKeyValueHeads), headDim > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: modelType, reason: "ergo attention heads (\(numAttentionHeads)) must be divisible by kv heads (\(numKeyValueHeads))")
        }
        guard slidingWindow > 0, globalAttentionEveryNLayers > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: modelType, reason: "ergo requires positive local_attention_window and global_attention_every_n_layers")
        }
        if let layerTypes, layerTypes.count != numHiddenLayers {
            throw BasaltError.modelConfigurationInvalid(
                path: modelType, reason: "ergo layer_types count \(layerTypes.count) disagrees with num_hidden_layers \(numHiddenLayers)")
        }
        if let mlpLayerTypes, mlpLayerTypes.count != numHiddenLayers {
            throw BasaltError.modelConfigurationInvalid(
                path: modelType, reason: "ergo mlp_layer_types count \(mlpLayerTypes.count) disagrees with num_hidden_layers \(numHiddenLayers)")
        }
        if (0 ..< numHiddenLayers).contains(where: { isMoELayer($0) }) {
            guard numExperts > 0, numExpertsPerTok > 0, numExpertsPerTok <= numExperts, moeIntermediateSize > 0 else {
                throw BasaltError.modelConfigurationInvalid(
                    path: modelType, reason: "ergo MoE requires positive num_experts, moe_intermediate_size, and 1 <= num_experts_per_tok <= num_experts")
            }
        }
    }

    public func footprint(
        contextTokens: Int = 8192,
        workingSetBudget: ByteCount = ExpertArenaPlanner.cap24GB
    ) -> ErgoFootprint {
        let residentBPW = (torchDType?.lowercased() == "float32") ? 4.0 : 2.0
        let expertBPW = quantizationConfig?.effectiveBytesPerWeight ?? residentBPW
        let embedBytes = Int64(vocabSize) * Int64(hiddenSize) * (tieWordEmbeddings ? 4 : 6)
        var denseLayerBytes: Int64 = 0
        var expertParamCount: Int64 = 0
        var expertLayers = 0
        var fullLayers = 0
        var slidingLayers = 0
        for idx in 0 ..< numHiddenLayers {
            if isSlidingLayer(idx) { slidingLayers += 1 } else { fullLayers += 1 }
            let attnParams = Int64(hiddenSize) * Int64((numAttentionHeads + 2 * numKeyValueHeads) * headDim)
                + Int64(numAttentionHeads * headDim) * Int64(hiddenSize)
            denseLayerBytes += Int64(Double(attnParams) * residentBPW)
            denseLayerBytes += Int64((6 * hiddenSize + 2 * headDim) * 4)
            if isMoELayer(idx) {
                expertLayers += 1
                denseLayerBytes += Int64(Double(hiddenSize * numExperts) * residentBPW)
                denseLayerBytes += Int64(Double(2 * hiddenSize * sharedIntermediateSize) * residentBPW)
                denseLayerBytes += Int64((numExperts + numExperts * hiddenSize + hiddenSize) * 4)
                expertParamCount += Int64(2) * Int64(numExperts) * Int64(hiddenSize) * Int64(moeIntermediateSize)
            } else {
                denseLayerBytes += Int64(Double(2 * hiddenSize * firstDenseIntermediateSize) * residentBPW)
            }
        }
        let residentParams = Int64(vocabSize) * Int64(hiddenSize) * (tieWordEmbeddings ? 1 : 2)
        let residentBytes = ByteCount(embedBytes + denseLayerBytes)
        let expertBytes = ByteCount(Int64((Double(expertParamCount) * expertBPW).rounded()))
        let kvPerToken = Int64(2 * numKeyValueHeads * headDim * 2)
        let kvBytes = ByteCount(Int64(fullLayers) * Int64(max(0, contextTokens)) * kvPerToken
            + Int64(slidingLayers) * Int64(min(max(0, contextTokens), slidingWindow)) * kvPerToken)
        let totalBytes = residentBytes + expertBytes + kvBytes
        let fitsResident = totalBytes <= workingSetBudget
        let singleLayerArena = expertLayers > 0 ? ByteCount(expertBytes.rawValue / Int64(expertLayers)) : .zero
        let fitsStreaming = expertBytes > .zero && (residentBytes + singleLayerArena + kvBytes) <= workingSetBudget
        return ErgoFootprint(
            residentParameters: residentParams + denseLayerBytes / 2,
            expertParameters: expertParamCount,
            residentBytes: residentBytes,
            expertBytes: expertBytes,
            kvBytes: kvBytes,
            totalBytes: totalBytes,
            fits24GBResident: fitsResident,
            requiresExpertStreaming: !fitsResident && expertBytes > .zero,
            fitsWithStreaming: fitsResident || fitsStreaming
        )
    }
}
