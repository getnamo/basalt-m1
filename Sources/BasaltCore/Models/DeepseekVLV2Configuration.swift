import Foundation

public enum DeepseekVLV2ConfigScalar: Codable, Sendable, Equatable {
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

public struct DeepseekVLV2SAMConfig: Codable, Sendable, Equatable {
    public var width: Int = 768
    public var layers: Int = 12
    public var heads: Int = 12
    public var patchSize: Int = 16
    public var windowSize: Int = 14
    public var globalAttnIndexes: [Int] = [2, 5, 8, 11]
    public var neckChannels: Int = 256
    public var downsampleChannels: [Int] = [512, 1024]
    public var imageSize: Int? = nil

    public var totalDownsampleFactor: Int { 4 }
    public var totalPatchStride: Int { patchSize * totalDownsampleFactor }

    enum CodingKeys: String, CodingKey {
        case width, layers, heads
        case patchSize = "patch_size"
        case windowSize = "window_size"
        case globalAttnIndexes = "global_attn_indexes"
        case neckChannels = "neck_channels"
        case downsampleChannels = "downsample_channels"
        case imageSize = "image_size"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? 768
        layers = try c.decodeIfPresent(Int.self, forKey: .layers) ?? 12
        heads = try c.decodeIfPresent(Int.self, forKey: .heads) ?? 12
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        windowSize = try c.decodeIfPresent(Int.self, forKey: .windowSize) ?? 14
        globalAttnIndexes = try c.decodeIfPresent([Int].self, forKey: .globalAttnIndexes) ?? [2, 5, 8, 11]
        neckChannels = try c.decodeIfPresent(Int.self, forKey: .neckChannels) ?? 256
        downsampleChannels = try c.decodeIfPresent([Int].self, forKey: .downsampleChannels) ?? [512, 1024]
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize)
    }
}

public struct DeepseekVLV2CLIPConfig: Codable, Sendable, Equatable {
    public var width: Int = 1024
    public var layers: Int = 24
    public var heads: Int = 16
    public var patchSize: Int = 14
    public var imageSize: Int = 224
    public var mlpRatio: Float = 4.0
    public var hiddenAct: String = "quick_gelu"

    enum CodingKeys: String, CodingKey {
        case width, layers, heads
        case patchSize = "patch_size"
        case imageSize = "image_size"
        case mlpRatio = "mlp_ratio"
        case hiddenAct = "hidden_act"
    }

    private enum AliasKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? a.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1024
        layers = try c.decodeIfPresent(Int.self, forKey: .layers) ?? a.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 24
        heads = try c.decodeIfPresent(Int.self, forKey: .heads) ?? a.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 224
        mlpRatio = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) ?? 4.0
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "quick_gelu"
    }
}

public struct DeepseekVLV2VisionConfig: Codable, Sendable, Equatable {
    public struct Towers: Codable, Sendable, Equatable {
        public var sam = DeepseekVLV2SAMConfig()
        public var clip = DeepseekVLV2CLIPConfig()

        enum CodingKeys: String, CodingKey {
            case sam = "sam_vit_b"
            case clip = "clip-l-14-224"
        }

        private enum AliasKeys: String, CodingKey {
            case clipUnderscore = "clip_l_14_224"
            case samConfig = "sam"
            case clipConfig = "clip"
        }

        public init(sam: DeepseekVLV2SAMConfig = .init(), clip: DeepseekVLV2CLIPConfig = .init()) {
            self.sam = sam
            self.clip = clip
        }

        public init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let a = try decoder.container(keyedBy: AliasKeys.self)
            sam = try c.decodeIfPresent(DeepseekVLV2SAMConfig.self, forKey: .sam)
                ?? a.decodeIfPresent(DeepseekVLV2SAMConfig.self, forKey: .samConfig) ?? DeepseekVLV2SAMConfig()
            clip = try c.decodeIfPresent(DeepseekVLV2CLIPConfig.self, forKey: .clip)
                ?? a.decodeIfPresent(DeepseekVLV2CLIPConfig.self, forKey: .clipUnderscore)
                ?? a.decodeIfPresent(DeepseekVLV2CLIPConfig.self, forKey: .clipConfig) ?? DeepseekVLV2CLIPConfig()
        }

        public func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(sam, forKey: .sam)
            try c.encode(clip, forKey: .clip)
        }
    }

    public var imageSize: Int = 2048
    public var sam = DeepseekVLV2SAMConfig()
    public var clip = DeepseekVLV2CLIPConfig()
    public var maxNumTiles: Int = 9
    public var minNumTiles: Int = 1
    public var tileSize: Int = 768

    enum CodingKeys: String, CodingKey {
        case imageSize = "image_size"
        case width
        case maxNumTiles = "max_num_tiles"
        case minNumTiles = "min_num_tiles"
        case tileSize = "tile_size"
    }

    private enum AliasKeys: String, CodingKey {
        case samConfig = "sam_config"
        case clipConfig = "clip_config"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 2048
        maxNumTiles = try c.decodeIfPresent(Int.self, forKey: .maxNumTiles) ?? 9
        minNumTiles = try c.decodeIfPresent(Int.self, forKey: .minNumTiles) ?? 1
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? 768
        if let towers = try? c.decodeIfPresent(Towers.self, forKey: .width) {
            sam = towers.sam
            clip = towers.clip
        } else if a.contains(.samConfig) || a.contains(.clipConfig) {
            sam = try a.decodeIfPresent(DeepseekVLV2SAMConfig.self, forKey: .samConfig) ?? DeepseekVLV2SAMConfig()
            clip = try a.decodeIfPresent(DeepseekVLV2CLIPConfig.self, forKey: .clipConfig) ?? DeepseekVLV2CLIPConfig()
        } else {
            let flatClip = try DeepseekVLV2CLIPConfig(from: decoder)
            sam = DeepseekVLV2SAMConfig()
            sam.downsampleChannels = [max(1, flatClip.width / 2), flatClip.width]
            clip = flatClip
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(Towers(sam: sam, clip: clip), forKey: .width)
        try c.encode(maxNumTiles, forKey: .maxNumTiles)
        try c.encode(minNumTiles, forKey: .minNumTiles)
        try c.encode(tileSize, forKey: .tileSize)
    }
}

public struct DeepseekVLV2ProjectorConfig: Codable, Sendable, Equatable {
    public var projectorType: String = "linear"
    public var inputDim: Int = 2048
    public var nEmbed: Int = 1280
    public var depth: Int = 1
    public var mlpRatio: Int = 1
    public var downsampleRatio: Int = 1
    public var tokenPooling: Bool = false

    enum CodingKeys: String, CodingKey {
        case projectorType = "projector_type"
        case inputDim = "input_dim"
        case nEmbed = "n_embed"
        case depth
        case mlpRatio = "mlp_ratio"
        case downsampleRatio = "downsample_ratio"
        case tokenPooling = "token_pooling"
    }

    private enum AliasKeys: String, CodingKey {
        case modelType = "model_type"
        case outputDim = "output_dim"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        let kind = try c.decodeIfPresent(String.self, forKey: .projectorType)
            ?? a.decodeIfPresent(String.self, forKey: .modelType) ?? "linear"
        projectorType = kind
        inputDim = try c.decodeIfPresent(Int.self, forKey: .inputDim) ?? 2048
        nEmbed = try c.decodeIfPresent(Int.self, forKey: .nEmbed)
            ?? a.decodeIfPresent(Int.self, forKey: .outputDim) ?? 1280
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? (kind == "linear" ? 1 : 2)
        mlpRatio = try c.decodeIfPresent(Int.self, forKey: .mlpRatio) ?? 1
        downsampleRatio = try c.decodeIfPresent(Int.self, forKey: .downsampleRatio) ?? 1
        tokenPooling = try c.decodeIfPresent(Bool.self, forKey: .tokenPooling) ?? false
    }
}

public struct DeepseekVLV2LanguageConfig: Codable, Sendable, Equatable {
    public var vocabSize: Int = 102400
    public var hiddenSize: Int = 1280
    public var intermediateSize: Int = 6848
    public var moeIntermediateSize: Int = 896
    public var numHiddenLayers: Int = 12
    public var numAttentionHeads: Int = 10
    public var numKeyValueHeads: Int = 10
    public var nSharedExperts: Int? = 2
    public var nRoutedExperts: Int? = 64
    public var routedScalingFactor: Float = 1.0
    public var useMLA: Bool = true
    public var headDim: Int? = nil
    public var kvLoraRank: Int = 512
    public var qLoraRank: Int? = nil
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 128
    public var qkNopeHeadDim: Int = 128
    public var topkMethod: String = "greedy"
    public var scoringFunc: String = "softmax"
    public var normTopkProb: Bool = false
    public var nGroup: Int? = nil
    public var topkGroup: Int? = nil
    public var numExpertsPerTok: Int? = 6
    public var moeLayerFreq: Int = 1
    public var firstKDenseReplace: Int = 1
    public var maxPositionEmbeddings: Int = 16384
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 10000.0
    public var ropeScaling: [String: DeepseekVLV2ConfigScalar]? = nil
    public var attentionBias: Bool = false
    public var tieWordEmbeddings: Bool = false

    public var resolvedHeadDim: Int { headDim ?? (hiddenSize / max(1, numAttentionHeads)) }
    public var qHeadDim: Int { useMLA ? qkNopeHeadDim + qkRopeHeadDim : resolvedHeadDim }

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case nSharedExperts = "n_shared_experts", nRoutedExperts = "n_routed_experts"
        case routedScalingFactor = "routed_scaling_factor", useMLA = "use_mla", headDim = "head_dim", kvLoraRank = "kv_lora_rank"
        case qLoraRank = "q_lora_rank", qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim", topkMethod = "topk_method", scoringFunc = "scoring_func"
        case normTopkProb = "norm_topk_prob", nGroup = "n_group", topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok", moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias", tieWordEmbeddings = "tie_word_embeddings"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 102400
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1280
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 6848
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 896
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        let heads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 10
        numAttentionHeads = heads
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? heads
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts)
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        useMLA = try c.decodeIfPresent(Bool.self, forKey: .useMLA) ?? true
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? (useMLA ? 512 : 0)
        qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank)
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? (useMLA ? 64 : 0)
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? (useMLA ? 128 : 0)
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? (useMLA ? 128 : 0)
        topkMethod = try c.decodeIfPresent(String.self, forKey: .topkMethod) ?? "greedy"
        scoringFunc = try c.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "softmax"
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? false
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup)
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup)
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 16384
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000.0
        ropeScaling = try c.decodeIfPresent([String: DeepseekVLV2ConfigScalar].self, forKey: .ropeScaling)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
    }

    public func isMoELayer(_ layerIdx: Int) -> Bool {
        guard let routed = nRoutedExperts, routed > 0, moeLayerFreq > 0 else { return false }
        return layerIdx >= firstKDenseReplace && layerIdx.isMultiple(of: moeLayerFreq)
    }

    public var kvCacheConfigDictionary: [String: Any] {
        var dict: [String: Any] = [
            "model_type": "deepseek_v2",
            "num_hidden_layers": numHiddenLayers,
            "num_attention_heads": numAttentionHeads,
            "num_key_value_heads": useMLA ? numAttentionHeads : numKeyValueHeads,
            "hidden_size": hiddenSize,
        ]
        if useMLA {
            dict["kv_lora_rank"] = kvLoraRank
            dict["qk_rope_head_dim"] = qkRopeHeadDim
            dict["qk_nope_head_dim"] = qkNopeHeadDim
            dict["v_head_dim"] = vHeadDim
        } else {
            dict["head_dim"] = resolvedHeadDim
        }
        return dict
    }
}

public struct DeepseekVLV2Configuration: Codable, Sendable, Equatable {
    public static let modelType = "deepseek_vl_v2"
    public static let supportedModelTypes = [modelType, "deepseek-vl-v2", "unlimited_svg", "unlimited-svg"]
    public static let defaultMaxCanvasSide = 2048
    public static let defaultVisualTokensAt2048 = 1024

    public var modelType: String = DeepseekVLV2Configuration.modelType
    public var languageConfig = DeepseekVLV2LanguageConfig()
    public var visionConfig = DeepseekVLV2VisionConfig()
    public var projectorConfig = DeepseekVLV2ProjectorConfig()
    public var imageTokenIndex: Int = 128_815
    public var tileTag: String = "2D"
    public var globalViewPos: String = "head"
    public var candidateResolutions: [[Int]] = [[2048, 2048]]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case languageConfig = "language_config"
        case visionConfig = "vision_config"
        case projectorConfig = "projector_config"
        case imageTokenIndex = "image_token_index"
        case tileTag = "tile_tag"
        case globalViewPos = "global_view_pos"
        case candidateResolutions = "candidate_resolutions"
    }

    private enum AliasKeys: String, CodingKey {
        case textConfig = "text_config"
        case imageTokenId = "image_token_id"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        languageConfig = try c.decodeIfPresent(DeepseekVLV2LanguageConfig.self, forKey: .languageConfig)
            ?? a.decodeIfPresent(DeepseekVLV2LanguageConfig.self, forKey: .textConfig)
            ?? DeepseekVLV2LanguageConfig()
        visionConfig = try c.decodeIfPresent(DeepseekVLV2VisionConfig.self, forKey: .visionConfig)
            ?? DeepseekVLV2VisionConfig()
        projectorConfig = try c.decodeIfPresent(DeepseekVLV2ProjectorConfig.self, forKey: .projectorConfig)
            ?? DeepseekVLV2ProjectorConfig()
        imageTokenIndex = try c.decodeIfPresent(Int.self, forKey: .imageTokenIndex)
            ?? a.decodeIfPresent(Int.self, forKey: .imageTokenId)
            ?? 128_815
        tileTag = try c.decodeIfPresent(String.self, forKey: .tileTag) ?? "2D"
        globalViewPos = try c.decodeIfPresent(String.self, forKey: .globalViewPos) ?? "head"
        candidateResolutions = try c.decodeIfPresent([[Int]].self, forKey: .candidateResolutions) ?? [[2048, 2048]]
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(languageConfig, forKey: .languageConfig)
        try c.encode(visionConfig, forKey: .visionConfig)
        try c.encode(projectorConfig, forKey: .projectorConfig)
        try c.encode(imageTokenIndex, forKey: .imageTokenIndex)
        try c.encode(tileTag, forKey: .tileTag)
        try c.encode(globalViewPos, forKey: .globalViewPos)
        try c.encode(candidateResolutions, forKey: .candidateResolutions)
    }
}

extension DeepseekVLV2Configuration {
    public func visualTokensPerView(side: Int? = nil) -> Int {
        let resolvedSide = side ?? visionConfig.imageSize
        let stride = max(1, visionConfig.sam.totalPatchStride)
        let grid = max(1, resolvedSide / stride)
        let ratio = max(1, projectorConfig.downsampleRatio)
        let pooled = max(1, (grid + ratio - 1) / ratio)
        return pooled * pooled
    }

    public func totalVisualTokens(
        side: Int? = nil,
        columns: Int = 1,
        rows: Int = 1,
        tileSide: Int? = nil,
        includeSeparator: Bool = true
    ) -> Int {
        let globalTokens = visualTokensPerView(side: side)
        let tileCount = columns * rows
        let localTokens = tileCount > 1 ? tileCount * visualTokensPerView(side: tileSide ?? visionConfig.tileSize) : 0
        return globalTokens + localTokens + (includeSeparator ? 1 : 0)
    }

    public func dynamicTileGrid(width: Int, height: Int, maxTiles: Int? = nil) -> (columns: Int, rows: Int) {
        guard width > 0, height > 0 else { return (1, 1) }
        let tile = max(1, visionConfig.tileSize)
        let limit = min(max(1, maxTiles ?? visionConfig.maxNumTiles), 64)
        let minTiles = max(1, visionConfig.minNumTiles)
        guard width > tile || height > tile else { return (1, 1) }
        let aspect = Double(width) / Double(height)
        var best = (columns: 1, rows: 1, score: Double.infinity)
        for total in minTiles ... limit {
            for r in 1 ... total where total.isMultiple(of: r) {
                let c = total / r
                let diff = abs(Double(c) / Double(r) - aspect)
                if diff < best.score { best = (c, r, diff) }
            }
        }
        return (best.columns, best.rows)
    }

    public func validated() throws(BasaltError) -> Self {
        let reasons = failedChecks(languageChecks()) + failedChecks(moeChecks())
            + failedChecks(samChecks()) + failedChecks(clipAndTileChecks()) + failedChecks(projectorChecks())
        guard reasons.isEmpty else {
            throw .modelConfigurationInvalid(
                path: "config.json",
                reason: "DeepseekVLV2 invalid configuration: \(reasons.joined(separator: "; "))"
            )
        }
        return self
    }

    private func failedChecks(_ checks: [(Bool, String)]) -> [String] {
        checks.compactMap { $0.0 ? nil : $0.1 }
    }

    private func languageChecks() -> [(Bool, String)] {
        let l = languageConfig
        return [
            (l.vocabSize > 0 && l.hiddenSize > 0 && l.intermediateSize > 0, "positive vocab/hidden/intermediate required"),
            ((1 ... 512).contains(l.numHiddenLayers), "num_hidden_layers must be in 1...512"),
            (l.numAttentionHeads > 0 && l.numKeyValueHeads > 0 && l.numAttentionHeads.isMultiple(of: l.numKeyValueHeads), "invalid attention head ratio"),
            (l.rmsNormEps.isFinite && l.rmsNormEps > 0 && l.ropeTheta.isFinite && l.ropeTheta > 0, "rms_norm_eps and rope_theta must be positive finite"),
            (l.maxPositionEmbeddings > 0 && imageTokenIndex >= 0, "max_position_embeddings and image_token_index must be valid"),
        ] + attentionChecks()
    }

    private func attentionChecks() -> [(Bool, String)] {
        let l = languageConfig
        if l.useMLA {
            return [
                (l.kvLoraRank > 0 && l.vHeadDim > 0 && l.qkNopeHeadDim >= 0, "invalid MLA latent dimensions"),
                (l.qkRopeHeadDim > 0 && l.qkRopeHeadDim.isMultiple(of: 2), "qk_rope_head_dim must be positive and even"),
                ((l.qLoraRank ?? 0) >= 0, "q_lora_rank cannot be negative"),
            ]
        }
        return [
            (l.headDim != nil || l.hiddenSize.isMultiple(of: l.numAttentionHeads), "hidden_size must be divisible by num_attention_heads"),
            (l.resolvedHeadDim > 0 && l.resolvedHeadDim.isMultiple(of: 2), "head_dim must be positive and even"),
            (l.kvLoraRank >= 0 && l.qkNopeHeadDim >= 0 && l.qkRopeHeadDim >= 0 && l.vHeadDim >= 0, "attention dimensions cannot be negative"),
        ]
    }

    private func moeChecks() -> [(Bool, String)] {
        let l = languageConfig
        var checks: [(Bool, String)] = [
            (["greedy", "group_limited_greedy", "noaux_tc"].contains(l.topkMethod), "unsupported topk_method '\(l.topkMethod)'"),
            (["softmax", "sigmoid"].contains(l.scoringFunc), "unsupported scoring_func '\(l.scoringFunc)'"),
            (l.moeLayerFreq > 0 && l.firstKDenseReplace >= 0, "invalid moe_layer_freq or first_k_dense_replace"),
            (l.routedScalingFactor.isFinite && l.routedScalingFactor > 0, "routed_scaling_factor must be finite positive"),
            ((l.nSharedExperts ?? 0) >= 0, "n_shared_experts cannot be negative"),
        ]
        if let routed = l.nRoutedExperts {
            let topK = l.numExpertsPerTok ?? 1
            checks.append((routed > 0 && l.moeIntermediateSize > 0, "n_routed_experts and moe_intermediate_size must be positive"))
            checks.append((topK > 0 && topK <= routed, "num_experts_per_tok must be in 1...\(routed)"))
            if l.topkMethod == "group_limited_greedy" || (l.nGroup ?? 1) > 1 {
                let groups = l.nGroup ?? 0
                let topG = l.topkGroup ?? 0
                checks.append((groups > 0 && routed.isMultiple(of: groups) && topG > 0 && topG <= groups, "invalid MoE grouping"))
            }
        }
        return checks
    }

    private func samChecks() -> [(Bool, String)] {
        let s = visionConfig.sam
        return [
            ((1 ... 4096).contains(visionConfig.imageSize), "vision_config.image_size must be in 1...4096"),
            (s.width > 0 && s.layers >= 0 && s.heads > 0 && s.width.isMultiple(of: s.heads), "invalid SAM dimensions or heads"),
            (s.patchSize > 0 && s.windowSize > 0 && s.neckChannels > 0, "invalid SAM patch, window, or neck channels"),
            (s.downsampleChannels.count == 2 && s.downsampleChannels.allSatisfy { $0 > 0 }, "invalid SAM downsample_channels"),
            (visionConfig.imageSize.isMultiple(of: max(1, s.totalPatchStride)), "image_size must be divisible by SAM stride \(s.totalPatchStride)"),
            (s.downsampleChannels.last == visionConfig.clip.width, "SAM output channels must match CLIP width \(visionConfig.clip.width)"),
        ]
    }

    private func clipAndTileChecks() -> [(Bool, String)] {
        let c = visionConfig.clip
        let validRes = candidateResolutions.allSatisfy { $0.count == 2 && (1 ... 4096).contains($0[0]) && (1 ... 4096).contains($0[1]) }
        return [
            (c.width > 0 && c.layers >= 0 && c.heads > 0 && c.width.isMultiple(of: c.heads), "invalid CLIP dimensions or heads"),
            (c.patchSize > 0 && c.imageSize > 0, "invalid CLIP patch_size or image_size"),
            ((1 ... 64).contains(visionConfig.maxNumTiles) && (1 ... visionConfig.maxNumTiles).contains(visionConfig.minNumTiles), "invalid dynamic tile bounds"),
            (visionConfig.tileSize > 0, "tile_size must be positive"),
            (validRes, "candidate_resolutions entries must be positive pairs <= 4096"),
        ]
    }

    private func projectorChecks() -> [(Bool, String)] {
        let p = projectorConfig
        let encoderOut = (visionConfig.sam.downsampleChannels.last ?? 0) + visionConfig.clip.width
        let outDim = p.projectorType == "identity" ? p.inputDim : p.nEmbed
        return [
            (["identity", "linear", "mlp_gelu", "downsample_mlp_gelu"].contains(p.projectorType), "unsupported projector_type '\(p.projectorType)'"),
            (p.inputDim > 0 && p.nEmbed > 0, "projector dimensions must be positive"),
            ((1 ... 16).contains(p.depth) && (1 ... 8).contains(p.downsampleRatio), "projector depth/downsample_ratio out of bounds"),
            (p.inputDim == encoderOut, "projector input_dim \(p.inputDim) must match encoder output \(encoderOut)"),
            (outDim == languageConfig.hiddenSize, "projector output \(outDim) must match language hidden_size \(languageConfig.hiddenSize)"),
        ]
    }
}
