import Foundation

public struct MagentaRealtime3TransformerConfig: Codable, Sendable, Equatable {
    public var numLayers: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numAttentionHeads: Int
    public var headDim: Int
    public var maxPastHorizon: Int
    public var useRope: Bool
    public var ropeTheta: Float
    public var useSinkScalars: Bool
    public var rmsNormEps: Float
    public var distanceAwareDropoutRate: Float
    public var distanceAwareDropoutAlpha: Float

    enum CodingKeys: String, CodingKey {
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case hiddenSize = "hidden_size"
        case modelDims = "model_dims"
        case intermediateSize = "intermediate_size"
        case hiddenDims = "hidden_dims"
        case numAttentionHeads = "num_attention_heads"
        case numHeads = "num_heads"
        case headDim = "head_dim"
        case dimPerHead = "dim_per_head"
        case maxPastHorizon = "max_past_horizon"
        case useRope = "use_rope"
        case ropeTheta = "rope_theta"
        case useSinkScalars = "use_sink_scalars"
        case rmsNormEps = "rms_norm_eps"
        case distanceAwareDropoutRate = "distance_aware_dropout_rate"
        case distanceAwareDropoutAlpha = "distance_aware_dropout_alpha"
    }

    public init() {
        self.numLayers = 10
        self.hiddenSize = 3_072
        self.intermediateSize = 8_192
        self.numAttentionHeads = 24
        self.headDim = 128
        self.maxPastHorizon = 50
        self.useRope = true
        self.ropeTheta = 10_000.0
        self.useSinkScalars = true
        self.rmsNormEps = 1e-6
        self.distanceAwareDropoutRate = 0.0
        self.distanceAwareDropoutAlpha = 0.9
    }

    public init(
        numLayers: Int,
        hiddenSize: Int,
        intermediateSize: Int,
        numAttentionHeads: Int,
        headDim: Int,
        maxPastHorizon: Int = 50
    ) {
        self = Self()
        self.numLayers = numLayers
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numAttentionHeads = numAttentionHeads
        self.headDim = headDim
        self.maxPastHorizon = maxPastHorizon
    }

    public func withAttentionOptions(
        useRope: Bool = true,
        useSinkScalars: Bool = true,
        distanceAwareDropoutRate: Float = 0.0,
        distanceAwareDropoutAlpha: Float = 0.9,
        rmsNormEps: Float = 1e-6
    ) -> Self {
        var copy = self
        copy.useRope = useRope
        copy.useSinkScalars = useSinkScalars
        copy.distanceAwareDropoutRate = distanceAwareDropoutRate
        copy.distanceAwareDropoutAlpha = distanceAwareDropoutAlpha
        copy.rmsNormEps = rmsNormEps
        return copy
    }

    public init(from decoder: any Decoder) throws {
        self = Self()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 10
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? c.decodeIfPresent(Int.self, forKey: .modelDims) ?? 3_072
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
            ?? c.decodeIfPresent(Int.self, forKey: .hiddenDims) ?? 8_192
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 24
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
            ?? c.decodeIfPresent(Int.self, forKey: .dimPerHead)
            ?? (hiddenSize / max(1, numAttentionHeads))
        try decodeAttentionOptions(from: c)
    }

    private mutating func decodeAttentionOptions(from c: KeyedDecodingContainer<CodingKeys>) throws {
        maxPastHorizon = try c.decodeIfPresent(Int.self, forKey: .maxPastHorizon) ?? 50
        useRope = try c.decodeIfPresent(Bool.self, forKey: .useRope) ?? true
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
        useSinkScalars = try c.decodeIfPresent(Bool.self, forKey: .useSinkScalars) ?? true
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        distanceAwareDropoutRate = try c.decodeIfPresent(Float.self, forKey: .distanceAwareDropoutRate) ?? 0.0
        distanceAwareDropoutAlpha = try c.decodeIfPresent(Float.self, forKey: .distanceAwareDropoutAlpha) ?? 0.9
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(maxPastHorizon, forKey: .maxPastHorizon)
        try c.encode(useRope, forKey: .useRope)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(useSinkScalars, forKey: .useSinkScalars)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(distanceAwareDropoutRate, forKey: .distanceAwareDropoutRate)
        try c.encode(distanceAwareDropoutAlpha, forKey: .distanceAwareDropoutAlpha)
    }

    public var isValid: Bool {
        numLayers >= 1 && hiddenSize >= 8 && intermediateSize >= 8
            && numAttentionHeads >= 1 && headDim >= 2 && headDim.isMultiple(of: 2)
            && hiddenSize == numAttentionHeads * headDim
            && maxPastHorizon >= 0 && ropeTheta.isFinite && ropeTheta > 0
            && rmsNormEps.isFinite && rmsNormEps > 0
            && distanceAwareDropoutRate >= 0 && distanceAwareDropoutRate <= 1
            && distanceAwareDropoutAlpha > 0 && distanceAwareDropoutAlpha <= 1
    }
}

public struct MagentaRealtime3AudioConfig: Codable, Sendable, Equatable {
    public var sampleRate: Int
    public var frameRate: Int
    public var channels: Int
    public var codecNumQuantizers: Int
    public var codecCodebookSize: Int
    public var codecEmbeddingDim: Int
    public var stftFrameLength: Int
    public var stftFrameStep: Int
    public var stftFFTLength: Int
    public var numFreqBins: Int
    public var encoderBaseConvDepth: Int
    public var decoderBaseConvDepth: Int
    public var channelSplits: Int
    public var channelRecomboBlock: Int
    public var ratios: [[Int]]
    public var mults: [Int]

    enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case frameRate = "frame_rate"
        case channels
        case codecNumQuantizers = "codec_num_quantizers"
        case codecCodebookSize = "codec_codebook_size"
        case codecEmbeddingDim = "codec_embedding_dim"
        case stftFrameLength = "stft_frame_length"
        case stftFrameStep = "stft_frame_step"
        case stftFFTLength = "stft_fft_length"
        case numFreqBins = "num_freq_bins"
        case encoderBaseConvDepth = "encoder_base_conv_depth"
        case decoderBaseConvDepth = "decoder_base_conv_depth"
        case channelSplits = "channel_splits"
        case channelRecomboBlock = "channel_recombo_block"
        case ratios
        case mults
    }

    public var frameSamples: Int { sampleRate / max(1, frameRate) }

    public static let defaultRatios: [[Int]] = [
        [1, 2], [1, 2], [1, 3], [1, 2], [1, 2], [2, 2], [2, 1],
    ]
    public static let defaultMults: [Int] = [2, 1, 2, 1, 1, 2, 1]

    public init() {
        self.sampleRate = 48_000
        self.frameRate = 25
        self.channels = 2
        self.codecNumQuantizers = 64
        self.codecCodebookSize = 1_024
        self.codecEmbeddingDim = 256
        self.stftFrameLength = 960
        self.stftFrameStep = 480
        self.stftFFTLength = 960
        self.numFreqBins = 480
        self.encoderBaseConvDepth = 32
        self.decoderBaseConvDepth = 64
        self.channelSplits = 2
        self.channelRecomboBlock = -2
        self.ratios = Self.defaultRatios
        self.mults = Self.defaultMults
    }

    public init(
        sampleRate: Int,
        frameRate: Int,
        channels: Int,
        ratios: [[Int]],
        mults: [Int]
    ) {
        self = Self()
        self.sampleRate = sampleRate
        self.frameRate = frameRate
        self.channels = channels
        self.ratios = ratios
        self.mults = mults
    }

    public init(from decoder: any Decoder) throws {
        self = Self()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 48_000
        frameRate = try c.decodeIfPresent(Int.self, forKey: .frameRate) ?? 25
        channels = try c.decodeIfPresent(Int.self, forKey: .channels) ?? 2
        codecNumQuantizers = try c.decodeIfPresent(Int.self, forKey: .codecNumQuantizers) ?? 64
        codecCodebookSize = try c.decodeIfPresent(Int.self, forKey: .codecCodebookSize) ?? 1_024
        codecEmbeddingDim = try c.decodeIfPresent(Int.self, forKey: .codecEmbeddingDim) ?? 256
        ratios = try c.decodeIfPresent([[Int]].self, forKey: .ratios) ?? Self.defaultRatios
        mults = try c.decodeIfPresent([Int].self, forKey: .mults) ?? Self.defaultMults
        try decodeSTFTAndConv(from: c)
    }

    private mutating func decodeSTFTAndConv(from c: KeyedDecodingContainer<CodingKeys>) throws {
        stftFrameLength = try c.decodeIfPresent(Int.self, forKey: .stftFrameLength) ?? 960
        stftFrameStep = try c.decodeIfPresent(Int.self, forKey: .stftFrameStep) ?? 480
        stftFFTLength = try c.decodeIfPresent(Int.self, forKey: .stftFFTLength) ?? 960
        numFreqBins = try c.decodeIfPresent(Int.self, forKey: .numFreqBins) ?? 480
        encoderBaseConvDepth = try c.decodeIfPresent(Int.self, forKey: .encoderBaseConvDepth) ?? 32
        decoderBaseConvDepth = try c.decodeIfPresent(Int.self, forKey: .decoderBaseConvDepth) ?? 64
        channelSplits = try c.decodeIfPresent(Int.self, forKey: .channelSplits) ?? 2
        channelRecomboBlock = try c.decodeIfPresent(Int.self, forKey: .channelRecomboBlock) ?? -2
    }

    public var isValid: Bool {
        let freqStride = ratios.reduce(1) { $0 * max(1, $1.count >= 2 ? $1[1] : 1) }
        return AudioChunk.validSampleRateRange.contains(sampleRate)
            && frameRate >= 1 && sampleRate.isMultiple(of: frameRate)
            && (channels == 1 || channels == 2)
            && codecNumQuantizers >= 1 && codecCodebookSize >= 4 && codecEmbeddingDim >= 8
            && stftFrameLength >= 4 && stftFrameStep >= 1 && stftFFTLength >= stftFrameLength
            && numFreqBins >= 4 && numFreqBins.isMultiple(of: max(1, freqStride))
            && encoderBaseConvDepth >= 2 && decoderBaseConvDepth >= 2
            && (channelSplits == 1 || channelSplits == 2)
            && !ratios.isEmpty && ratios.count == mults.count
            && ratios.allSatisfy { $0.count == 2 && $0[0] >= 1 && $0[1] >= 1 }
            && mults.allSatisfy { $0 >= 1 }
    }
}

public struct MagentaRealtime3Configuration: Codable, Sendable, Equatable {
    public static let modelType = "magenta_realtime_3"
    public static let aliasModelType = "magenta-realtime-3"
    public static let supportedModelTypes = [modelType, aliasModelType]

    public var modelType: String
    public var encoder: MagentaRealtime3TransformerConfig
    public var temporalDecoder: MagentaRealtime3TransformerConfig
    public var depthDecoder: MagentaRealtime3TransformerConfig
    public var audio: MagentaRealtime3AudioConfig
    public var styleCodebookSize: Int
    public var styleNumLevels: Int
    public var styleEmbeddingDim: Int
    public var inputAudioCodebookSize: Int
    public var inputAudioNumLevels: Int
    public var roleCodebookSize: Int
    public var cfgStyleCodebookSize: Int
    public var cfgAudioCodebookSize: Int
    public var cfgRoleCodebookSize: Int
    public var numExtraTokens: Int
    public var targetCodebookSize: Int
    public var targetNumCodebooks: Int
    public var sosTokenId: Int
    public var softCapLogits: Float?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case encoder
        case temporalDecoder = "temporal_decoder"
        case depthDecoder = "depth_decoder"
        case audio
        case styleCodebookSize = "style_codebook_size"
        case styleNumLevels = "style_num_levels"
        case styleEmbeddingDim = "style_embedding_dim"
        case inputAudioCodebookSize = "input_audio_codebook_size"
        case inputAudioNumLevels = "input_audio_num_levels"
        case roleCodebookSize = "role_codebook_size"
        case cfgStyleCodebookSize = "cfg_style_codebook_size"
        case cfgAudioCodebookSize = "cfg_audio_codebook_size"
        case cfgRoleCodebookSize = "cfg_role_codebook_size"
        case numExtraTokens = "num_extra_tokens"
        case targetCodebookSize = "target_codebook_size"
        case targetNumCodebooks = "target_num_codebooks"
        case sosTokenId = "sos_token_id"
        case softCapLogits = "soft_cap_logits"
    }

    public init() {
        self.modelType = Self.modelType
        self.encoder = MagentaRealtime3TransformerConfig()
        self.temporalDecoder = MagentaRealtime3TransformerConfig()
            .withAttentionOptions(distanceAwareDropoutRate: 0.999, distanceAwareDropoutAlpha: 0.9)
        self.depthDecoder = MagentaRealtime3TransformerConfig(
            numLayers: 6,
            hiddenSize: 1_024,
            intermediateSize: 4_096,
            numAttentionHeads: 8,
            headDim: 128,
            maxPastHorizon: 12
        ).withAttentionOptions(useSinkScalars: false)
        self.audio = MagentaRealtime3AudioConfig()
        self.styleCodebookSize = 1_024
        self.styleNumLevels = 12
        self.styleEmbeddingDim = 768
        self.inputAudioCodebookSize = 1_024
        self.inputAudioNumLevels = 8
        self.roleCodebookSize = 7
        self.cfgStyleCodebookSize = 26
        self.cfgAudioCodebookSize = 21
        self.cfgRoleCodebookSize = 26
        self.numExtraTokens = 6
        self.targetCodebookSize = 1_024
        self.targetNumCodebooks = 12
        self.sosTokenId = 0
        self.softCapLogits = 30.0
    }

    public init(
        modelType: String,
        encoder: MagentaRealtime3TransformerConfig,
        temporalDecoder: MagentaRealtime3TransformerConfig,
        depthDecoder: MagentaRealtime3TransformerConfig,
        audio: MagentaRealtime3AudioConfig
    ) {
        self = Self()
        self.modelType = modelType
        self.encoder = encoder
        self.temporalDecoder = temporalDecoder
        self.depthDecoder = depthDecoder
        self.audio = audio
    }

    public init(from decoder: any Decoder) throws {
        self = Self()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        encoder = try c.decodeIfPresent(MagentaRealtime3TransformerConfig.self, forKey: .encoder) ?? encoder
        temporalDecoder = try c.decodeIfPresent(MagentaRealtime3TransformerConfig.self, forKey: .temporalDecoder) ?? temporalDecoder
        depthDecoder = try c.decodeIfPresent(MagentaRealtime3TransformerConfig.self, forKey: .depthDecoder) ?? depthDecoder
        audio = try c.decodeIfPresent(MagentaRealtime3AudioConfig.self, forKey: .audio) ?? audio
        try decodeCodebookSettings(from: c)
    }

    private mutating func decodeCodebookSettings(from c: KeyedDecodingContainer<CodingKeys>) throws {
        styleCodebookSize = try c.decodeIfPresent(Int.self, forKey: .styleCodebookSize) ?? styleCodebookSize
        styleNumLevels = try c.decodeIfPresent(Int.self, forKey: .styleNumLevels) ?? styleNumLevels
        styleEmbeddingDim = try c.decodeIfPresent(Int.self, forKey: .styleEmbeddingDim) ?? styleEmbeddingDim
        inputAudioCodebookSize = try c.decodeIfPresent(Int.self, forKey: .inputAudioCodebookSize) ?? inputAudioCodebookSize
        inputAudioNumLevels = try c.decodeIfPresent(Int.self, forKey: .inputAudioNumLevels) ?? inputAudioNumLevels
        roleCodebookSize = try c.decodeIfPresent(Int.self, forKey: .roleCodebookSize) ?? roleCodebookSize
        cfgStyleCodebookSize = try c.decodeIfPresent(Int.self, forKey: .cfgStyleCodebookSize) ?? cfgStyleCodebookSize
        cfgAudioCodebookSize = try c.decodeIfPresent(Int.self, forKey: .cfgAudioCodebookSize) ?? cfgAudioCodebookSize
        cfgRoleCodebookSize = try c.decodeIfPresent(Int.self, forKey: .cfgRoleCodebookSize) ?? cfgRoleCodebookSize
        numExtraTokens = try c.decodeIfPresent(Int.self, forKey: .numExtraTokens) ?? numExtraTokens
        targetCodebookSize = try c.decodeIfPresent(Int.self, forKey: .targetCodebookSize) ?? targetCodebookSize
        targetNumCodebooks = try c.decodeIfPresent(Int.self, forKey: .targetNumCodebooks) ?? targetNumCodebooks
        sosTokenId = try c.decodeIfPresent(Int.self, forKey: .sosTokenId) ?? sosTokenId
        softCapLogits = try c.decodeIfPresent(Float.self, forKey: .softCapLogits) ?? softCapLogits
    }
}

extension MagentaRealtime3Configuration {
    public var stylePerRVQVocabSize: Int { styleCodebookSize + numExtraTokens + 1 }
    public var styleTokenOffset: Int { numExtraTokens + 1 }
    public var styleEmbeddingCount: Int { styleNumLevels * stylePerRVQVocabSize }

    public var inputAudioPerRVQVocabSize: Int { inputAudioCodebookSize + numExtraTokens + 1 }
    public var inputAudioTokenOffset: Int { numExtraTokens + 1 }
    public var roleVocabSize: Int { roleCodebookSize + numExtraTokens + 1 }
    public var roleTokenOffset: Int { numExtraTokens + 1 }
    public var cfgStyleVocabSize: Int { cfgStyleCodebookSize + numExtraTokens }
    public var cfgAudioVocabSize: Int { cfgAudioCodebookSize + numExtraTokens }
    public var cfgRoleVocabSize: Int { cfgRoleCodebookSize + numExtraTokens }

    public var regularChannelVocabSizes: [Int] {
        Array(repeating: inputAudioPerRVQVocabSize, count: inputAudioNumLevels)
            + [roleVocabSize, cfgStyleVocabSize, cfgAudioVocabSize, cfgRoleVocabSize]
    }

    public var regularChannelOffsets: [Int] {
        var offsets: [Int] = []
        offsets.reserveCapacity(regularChannelVocabSizes.count)
        var running = 0
        for size in regularChannelVocabSizes {
            offsets.append(running)
            running += size
        }
        return offsets
    }

    public var regularEmbeddingCount: Int {
        let total = regularChannelVocabSizes.reduce(0, +)
        return ((total + 127) / 128) * 128
    }

    public var totalInputChannels: Int { styleNumLevels + regularChannelVocabSizes.count }
    public var targetVocabSize: Int { targetCodebookSize * targetNumCodebooks + numExtraTokens }

    public func validated(path: String = "MagentaRealtime3Configuration") throws(BasaltError) -> Self {
        let normalized = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard Self.supportedModelTypes.contains(normalized) else {
            throw .modelConfigurationInvalid(path: path, reason: "expected model_type 'magenta_realtime_3', got '\(modelType)'")
        }
        guard encoder.isValid, temporalDecoder.isValid, depthDecoder.isValid, audio.isValid else {
            throw .modelConfigurationInvalid(path: path, reason: "magenta_realtime_3 has invalid transformer or audio dimensions")
        }
        guard encoder.hiddenSize == temporalDecoder.hiddenSize,
              styleNumLevels >= 1, styleCodebookSize >= 4, styleEmbeddingDim >= 8,
              inputAudioNumLevels >= 1, inputAudioCodebookSize >= 4,
              inputAudioNumLevels <= audio.codecNumQuantizers,
              targetNumCodebooks >= 1, targetCodebookSize >= 4,
              targetNumCodebooks <= audio.codecNumQuantizers,
              numExtraTokens >= 1, sosTokenId >= 0, sosTokenId < targetVocabSize,
              roleCodebookSize >= 1, cfgStyleCodebookSize >= 1, cfgAudioCodebookSize >= 1, cfgRoleCodebookSize >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "magenta_realtime_3 has inconsistent codebook or RVQ dimensions")
        }
        return self
    }

    public static func isUpstreamCheckpointDirectory(_ directory: URL) -> Bool {
        let fm = FileManager.default
        let candidates = [
            directory.appending(path: "checkpoints/mrt3_base.safetensors"),
            directory.appending(component: "mrt3_base.safetensors"),
        ]
        return candidates.contains { fm.fileExists(atPath: $0.path) }
    }

    public static func load(from directory: URL) throws(BasaltError) -> Self {
        let cfgURL = directory.appending(component: "config.json")
        if FileManager.default.fileExists(atPath: cfgURL.path) {
            do {
                let data = try Data(contentsOf: cfgURL)
                let decoder = JSONDecoder()
                decoder.allowsJSON5 = true
                return try decoder.decode(Self.self, from: data).validated(path: cfgURL.path)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
            }
        }
        if isUpstreamCheckpointDirectory(directory) {
            return try Self().validated(path: directory.path)
        }
        throw .modelConfigurationInvalid(path: cfgURL.path, reason: "missing config.json and upstream mrt3_base.safetensors")
    }
}
