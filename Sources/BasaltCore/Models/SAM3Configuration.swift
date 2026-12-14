import Foundation

public struct SAM3ViTConfiguration: Sendable, Equatable, Codable {
    public var hiddenSize: Int = 1024
    public var intermediateSize: Int = 4736
    public var numHiddenLayers: Int = 32
    public var numAttentionHeads: Int = 16
    public var numChannels: Int = 3
    public var imageSize: Int = 1008
    public var patchSize: Int = 14
    public var hiddenAct: String = "gelu"
    public var layerNormEps: Float = 1e-6
    public var windowSize: Int = 24
    public var globalAttnIndexes: [Int] = [7, 15, 23, 31]
    public var pretrainImageSize: Int = 336
    public var ropeTheta: Float = 10_000.0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numChannels = "num_channels"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case windowSize = "window_size"
        case globalAttnIndexes = "global_attn_indexes"
        case pretrainImageSize = "pretrain_image_size"
        case ropeParameters = "rope_parameters"
        case ropeTheta = "rope_theta"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1024
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4736
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 32
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        imageSize = try Self.decodeIntOrPair(c, key: .imageSize, defaultValue: 1008)
        patchSize = try Self.decodeIntOrPair(c, key: .patchSize, defaultValue: 14)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        windowSize = try c.decodeIfPresent(Int.self, forKey: .windowSize) ?? 24
        globalAttnIndexes = try c.decodeIfPresent([Int].self, forKey: .globalAttnIndexes) ?? [7, 15, 23, 31]
        pretrainImageSize = try Self.decodeIntOrPair(c, key: .pretrainImageSize, defaultValue: 336)
        let ropeObj = try c.decodeIfPresent([String: TopologyConfigValue].self, forKey: .ropeParameters)
        let thetaFromObj = ropeObj?["rope_theta"]?.doubleValue.map(Float.init)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? thetaFromObj ?? 10_000.0
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numChannels, forKey: .numChannels)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(hiddenAct, forKey: .hiddenAct)
        try c.encode(layerNormEps, forKey: .layerNormEps)
        try c.encode(windowSize, forKey: .windowSize)
        try c.encode(globalAttnIndexes, forKey: .globalAttnIndexes)
        try c.encode(pretrainImageSize, forKey: .pretrainImageSize)
        try c.encode(ropeTheta, forKey: .ropeTheta)
    }

    static func decodeIntOrPair(
        _ c: KeyedDecodingContainer<CodingKeys>,
        key: CodingKeys,
        defaultValue: Int
    ) throws -> Int {
        guard c.contains(key), !(try c.decodeNil(forKey: key)) else { return defaultValue }
        if let scalar = try? c.decode(Int.self, forKey: key) { return scalar }
        let pair = try c.decode([Int].self, forKey: key)
        guard !pair.isEmpty else { return defaultValue }
        return pair[0]
    }
}

public struct SAM3VisionConfiguration: Sendable, Equatable, Codable {
    public var backboneConfig: SAM3ViTConfiguration = SAM3ViTConfiguration()
    public var fpnHiddenSize: Int = 256
    public var scaleFactors: [Float] = [4.0, 2.0, 1.0, 0.5]
    public var hiddenAct: String = "gelu"
    public var layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case backboneConfig = "backbone_config"
        case fpnHiddenSize = "fpn_hidden_size"
        case scaleFactors = "scale_factors"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        backboneConfig = try c.decodeIfPresent(SAM3ViTConfiguration.self, forKey: .backboneConfig) ?? SAM3ViTConfiguration()
        fpnHiddenSize = try c.decodeIfPresent(Int.self, forKey: .fpnHiddenSize) ?? 256
        scaleFactors = try c.decodeIfPresent([Float].self, forKey: .scaleFactors) ?? [4.0, 2.0, 1.0, 0.5]
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
    }
}

public struct SAM3MaskDecoderConfiguration: Sendable, Equatable, Codable {
    public var hiddenSize: Int = 256
    public var mlpDim: Int = 2048
    public var numHiddenLayers: Int = 2
    public var numAttentionHeads: Int = 8
    public var attentionDownsampleRate: Int = 2
    public var numMultimaskOutputs: Int = 3
    public var iouHeadDepth: Int = 3
    public var iouHeadHiddenDim: Int = 256
    public var numUpsamplingStages: Int = 3
    public var layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case mlpDim = "mlp_dim"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case attentionDownsampleRate = "attention_downsample_rate"
        case numMultimaskOutputs = "num_multimask_outputs"
        case iouHeadDepth = "iou_head_depth"
        case iouHeadHiddenDim = "iou_head_hidden_dim"
        case numUpsamplingStages = "num_upsampling_stages"
        case layerNormEps = "layer_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 256
        mlpDim = try c.decodeIfPresent(Int.self, forKey: .mlpDim) ?? 2048
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 2
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 8
        attentionDownsampleRate = try c.decodeIfPresent(Int.self, forKey: .attentionDownsampleRate) ?? 2
        numMultimaskOutputs = try c.decodeIfPresent(Int.self, forKey: .numMultimaskOutputs) ?? 3
        iouHeadDepth = try c.decodeIfPresent(Int.self, forKey: .iouHeadDepth) ?? 3
        iouHeadHiddenDim = try c.decodeIfPresent(Int.self, forKey: .iouHeadHiddenDim) ?? 256
        numUpsamplingStages = try c.decodeIfPresent(Int.self, forKey: .numUpsamplingStages) ?? 3
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
    }
}

public struct SAM3PromptEncoderConfiguration: Sendable, Equatable, Codable {
    public var hiddenSize: Int = 256
    public var imageSize: Int = 1008
    public var patchSize: Int = 14
    public var maskInputChannels: Int = 16
    public var numPointEmbeddings: Int = 4
    public var layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case maskInputChannels = "mask_input_channels"
        case numPointEmbeddings = "num_point_embeddings"
        case layerNormEps = "layer_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 256
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 1008
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        maskInputChannels = try c.decodeIfPresent(Int.self, forKey: .maskInputChannels) ?? 16
        numPointEmbeddings = try c.decodeIfPresent(Int.self, forKey: .numPointEmbeddings) ?? 4
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
    }
}

public struct SAM3TrackerConfiguration: Sendable, Equatable, Codable {
    public var promptEncoderConfig: SAM3PromptEncoderConfiguration = SAM3PromptEncoderConfiguration()
    public var maskDecoderConfig: SAM3MaskDecoderConfiguration = SAM3MaskDecoderConfiguration()
    public var numMaskmem: Int = 7
    public var memoryAttentionHiddenSize: Int = 256
    public var memoryAttentionNumLayers: Int = 4
    public var memoryAttentionNumAttentionHeads: Int = 1
    public var memoryAttentionDownsampleRate: Int = 1
    public var memoryAttentionFeedForwardHiddenSize: Int = 2048
    public var memoryEncoderHiddenSize: Int = 256
    public var memoryEncoderOutputChannels: Int = 64
    public var maskDownsamplerEmbedDim: Int = 256
    public var maskDownsamplerTotalStride: Int = 16
    public var memoryFuserNumLayers: Int = 2
    public var memoryFuserEmbedDim: Int = 256
    public var memoryFuserIntermediateDim: Int = 1024
    public var memoryFuserKernelSize: Int = 7
    public var memoryFuserPadding: Int = 3
    public var memoryFuserLayerScaleInitValue: Float = 1e-6
    public var ropeTheta: Float = 10_000.0

    enum CodingKeys: String, CodingKey {
        case promptEncoderConfig = "prompt_encoder_config"
        case maskDecoderConfig = "mask_decoder_config"
        case numMaskmem = "num_maskmem"
        case memoryAttentionHiddenSize = "memory_attention_hidden_size"
        case memoryAttentionNumLayers = "memory_attention_num_layers"
        case memoryAttentionNumAttentionHeads = "memory_attention_num_attention_heads"
        case memoryAttentionDownsampleRate = "memory_attention_downsample_rate"
        case memoryAttentionFeedForwardHiddenSize = "memory_attention_feed_forward_hidden_size"
        case memoryEncoderHiddenSize = "memory_encoder_hidden_size"
        case memoryEncoderOutputChannels = "memory_encoder_output_channels"
        case maskDownsamplerEmbedDim = "mask_downsampler_embed_dim"
        case maskDownsamplerTotalStride = "mask_downsampler_total_stride"
        case memoryFuserNumLayers = "memory_fuser_num_layers"
        case memoryFuserEmbedDim = "memory_fuser_embed_dim"
        case memoryFuserIntermediateDim = "memory_fuser_intermediate_dim"
        case memoryFuserKernelSize = "memory_fuser_kernel_size"
        case memoryFuserPadding = "memory_fuser_padding"
        case memoryFuserLayerScaleInitValue = "memory_fuser_layer_scale_init_value"
        case ropeParameters = "rope_parameters"
        case ropeTheta = "rope_theta"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        promptEncoderConfig = try c.decodeIfPresent(SAM3PromptEncoderConfiguration.self, forKey: .promptEncoderConfig) ?? SAM3PromptEncoderConfiguration()
        maskDecoderConfig = try c.decodeIfPresent(SAM3MaskDecoderConfiguration.self, forKey: .maskDecoderConfig) ?? SAM3MaskDecoderConfiguration()
        numMaskmem = try c.decodeIfPresent(Int.self, forKey: .numMaskmem) ?? 7
        memoryAttentionHiddenSize = try c.decodeIfPresent(Int.self, forKey: .memoryAttentionHiddenSize) ?? 256
        memoryAttentionNumLayers = try c.decodeIfPresent(Int.self, forKey: .memoryAttentionNumLayers) ?? 4
        memoryAttentionNumAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .memoryAttentionNumAttentionHeads) ?? 1
        memoryAttentionDownsampleRate = try c.decodeIfPresent(Int.self, forKey: .memoryAttentionDownsampleRate) ?? 1
        memoryAttentionFeedForwardHiddenSize = try c.decodeIfPresent(Int.self, forKey: .memoryAttentionFeedForwardHiddenSize) ?? 2048
        memoryEncoderHiddenSize = try c.decodeIfPresent(Int.self, forKey: .memoryEncoderHiddenSize) ?? 256
        memoryEncoderOutputChannels = try c.decodeIfPresent(Int.self, forKey: .memoryEncoderOutputChannels) ?? 64
        maskDownsamplerEmbedDim = try c.decodeIfPresent(Int.self, forKey: .maskDownsamplerEmbedDim) ?? 256
        maskDownsamplerTotalStride = try c.decodeIfPresent(Int.self, forKey: .maskDownsamplerTotalStride) ?? 16
        memoryFuserNumLayers = try c.decodeIfPresent(Int.self, forKey: .memoryFuserNumLayers) ?? 2
        memoryFuserEmbedDim = try c.decodeIfPresent(Int.self, forKey: .memoryFuserEmbedDim) ?? 256
        memoryFuserIntermediateDim = try c.decodeIfPresent(Int.self, forKey: .memoryFuserIntermediateDim) ?? 1024
        memoryFuserKernelSize = try c.decodeIfPresent(Int.self, forKey: .memoryFuserKernelSize) ?? 7
        memoryFuserPadding = try c.decodeIfPresent(Int.self, forKey: .memoryFuserPadding) ?? 3
        memoryFuserLayerScaleInitValue = try c.decodeIfPresent(Float.self, forKey: .memoryFuserLayerScaleInitValue) ?? 1e-6
        let ropeObj = try c.decodeIfPresent([String: TopologyConfigValue].self, forKey: .ropeParameters)
        let thetaFromObj = ropeObj?["rope_theta"]?.doubleValue.map(Float.init)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? thetaFromObj ?? 10_000.0
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(promptEncoderConfig, forKey: .promptEncoderConfig)
        try c.encode(maskDecoderConfig, forKey: .maskDecoderConfig)
        try c.encode(numMaskmem, forKey: .numMaskmem)
        try c.encode(memoryAttentionHiddenSize, forKey: .memoryAttentionHiddenSize)
        try c.encode(memoryAttentionNumLayers, forKey: .memoryAttentionNumLayers)
        try c.encode(memoryAttentionNumAttentionHeads, forKey: .memoryAttentionNumAttentionHeads)
        try c.encode(memoryAttentionDownsampleRate, forKey: .memoryAttentionDownsampleRate)
        try c.encode(memoryAttentionFeedForwardHiddenSize, forKey: .memoryAttentionFeedForwardHiddenSize)
        try c.encode(memoryEncoderHiddenSize, forKey: .memoryEncoderHiddenSize)
        try c.encode(memoryEncoderOutputChannels, forKey: .memoryEncoderOutputChannels)
        try c.encode(maskDownsamplerEmbedDim, forKey: .maskDownsamplerEmbedDim)
        try c.encode(maskDownsamplerTotalStride, forKey: .maskDownsamplerTotalStride)
        try c.encode(memoryFuserNumLayers, forKey: .memoryFuserNumLayers)
        try c.encode(memoryFuserEmbedDim, forKey: .memoryFuserEmbedDim)
        try c.encode(memoryFuserIntermediateDim, forKey: .memoryFuserIntermediateDim)
        try c.encode(memoryFuserKernelSize, forKey: .memoryFuserKernelSize)
        try c.encode(memoryFuserPadding, forKey: .memoryFuserPadding)
        try c.encode(memoryFuserLayerScaleInitValue, forKey: .memoryFuserLayerScaleInitValue)
        try c.encode(ropeTheta, forKey: .ropeTheta)
    }
}

public struct SAM3DetectorConfiguration: Sendable, Equatable, Codable {
    public var visionConfig: SAM3VisionConfiguration = SAM3VisionConfiguration()
    public var maskDecoderConfig: SAM3MaskDecoderConfiguration = SAM3MaskDecoderConfiguration()

    enum CodingKeys: String, CodingKey {
        case visionConfig = "vision_config"
        case maskDecoderConfig = "mask_decoder_config"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        visionConfig = try c.decodeIfPresent(SAM3VisionConfiguration.self, forKey: .visionConfig) ?? SAM3VisionConfiguration()
        maskDecoderConfig = try c.decodeIfPresent(SAM3MaskDecoderConfiguration.self, forKey: .maskDecoderConfig) ?? SAM3MaskDecoderConfiguration()
    }
}

public struct SAM3Configuration: Sendable, Equatable {
    public static let modelType = "sam3_video"
    public static let imageModelType = "sam3"
    public static let supportedModelTypes = [modelType, imageModelType]

    public var modelType: String = SAM3Configuration.modelType
    public var detectorConfig: SAM3DetectorConfiguration = SAM3DetectorConfiguration()
    public var trackerConfig: SAM3TrackerConfiguration = SAM3TrackerConfiguration()
    public var lowResMaskSize: Int = 288
    public var scoreThresholdDetection: Float = 0.5
    public var detNmsThresh: Float = 0.1
    public var assocIouThresh: Float = 0.1
    public var trkAssocIouThresh: Float = 0.5
    public var newDetThresh: Float = 0.7
    public var hotstartDelay: Int = 15
    public var hotstartUnmatchThresh: Int = 8
    public var hotstartDupThresh: Int = 8
    public var maxNumObjects: Int = 10_000
    public var torchDType: String? = "bfloat16"

    public var visionConfig: SAM3VisionConfiguration {
        get { detectorConfig.visionConfig }
        set { detectorConfig.visionConfig = newValue }
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

extension SAM3Configuration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case detectorConfig = "detector_config"
        case visionConfig = "vision_config"
        case maskDecoderConfig = "mask_decoder_config"
        case trackerConfig = "tracker_config"
        case lowResMaskSize = "low_res_mask_size"
        case scoreThresholdDetection = "score_threshold_detection"
        case detNmsThresh = "det_nms_thresh"
        case assocIouThresh = "assoc_iou_thresh"
        case trkAssocIouThresh = "trk_assoc_iou_thresh"
        case newDetThresh = "new_det_thresh"
        case hotstartDelay = "hotstart_delay"
        case hotstartUnmatchThresh = "hotstart_unmatch_thresh"
        case hotstartDupThresh = "hotstart_dup_thresh"
        case maxNumObjects = "max_num_objects"
        case torchDType = "torch_dtype"
        case dtype
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        var det = try c.decodeIfPresent(SAM3DetectorConfiguration.self, forKey: .detectorConfig) ?? SAM3DetectorConfiguration()
        if let rootVision = try c.decodeIfPresent(SAM3VisionConfiguration.self, forKey: .visionConfig) {
            det.visionConfig = rootVision
        }
        if let rootMask = try c.decodeIfPresent(SAM3MaskDecoderConfiguration.self, forKey: .maskDecoderConfig) {
            det.maskDecoderConfig = rootMask
        }
        detectorConfig = det
        trackerConfig = try c.decodeIfPresent(SAM3TrackerConfiguration.self, forKey: .trackerConfig) ?? SAM3TrackerConfiguration()
        lowResMaskSize = try c.decodeIfPresent(Int.self, forKey: .lowResMaskSize) ?? 288
        scoreThresholdDetection = try c.decodeIfPresent(Float.self, forKey: .scoreThresholdDetection) ?? 0.5
        detNmsThresh = try c.decodeIfPresent(Float.self, forKey: .detNmsThresh) ?? 0.1
        assocIouThresh = try c.decodeIfPresent(Float.self, forKey: .assocIouThresh) ?? 0.1
        trkAssocIouThresh = try c.decodeIfPresent(Float.self, forKey: .trkAssocIouThresh) ?? 0.5
        newDetThresh = try c.decodeIfPresent(Float.self, forKey: .newDetThresh) ?? 0.7
        hotstartDelay = try c.decodeIfPresent(Int.self, forKey: .hotstartDelay) ?? 15
        hotstartUnmatchThresh = try c.decodeIfPresent(Int.self, forKey: .hotstartUnmatchThresh) ?? 8
        hotstartDupThresh = try c.decodeIfPresent(Int.self, forKey: .hotstartDupThresh) ?? 8
        maxNumObjects = try c.decodeIfPresent(Int.self, forKey: .maxNumObjects) ?? 10_000
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType) ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(detectorConfig, forKey: .detectorConfig)
        try c.encode(trackerConfig, forKey: .trackerConfig)
        try c.encode(lowResMaskSize, forKey: .lowResMaskSize)
        try c.encode(scoreThresholdDetection, forKey: .scoreThresholdDetection)
        try c.encode(detNmsThresh, forKey: .detNmsThresh)
        try c.encode(assocIouThresh, forKey: .assocIouThresh)
        try c.encode(trkAssocIouThresh, forKey: .trkAssocIouThresh)
        try c.encode(newDetThresh, forKey: .newDetThresh)
        try c.encode(hotstartDelay, forKey: .hotstartDelay)
        try c.encode(hotstartUnmatchThresh, forKey: .hotstartUnmatchThresh)
        try c.encode(hotstartDupThresh, forKey: .hotstartDupThresh)
        try c.encode(maxNumObjects, forKey: .maxNumObjects)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension SAM3Configuration {
    public func validated() throws(BasaltError) -> SAM3Configuration {
        let vit = visionConfig.backboneConfig
        guard vit.hiddenSize > 0, vit.intermediateSize > 0, vit.numHiddenLayers > 0, vit.numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 vision backbone requires positive hidden_size, intermediate_size, num_hidden_layers, and num_attention_heads")
        }
        guard vit.hiddenSize.isMultiple(of: vit.numAttentionHeads) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 vision hidden_size (\(vit.hiddenSize)) must be divisible by num_attention_heads (\(vit.numAttentionHeads))")
        }
        let headDim = vit.hiddenSize / vit.numAttentionHeads
        guard headDim.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 vision head_dim (\(headDim)) must be divisible by 4 for 2D axial RoPE")
        }
        guard vit.patchSize > 0, vit.imageSize > 0, vit.imageSize.isMultiple(of: vit.patchSize) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 vision image_size (\(vit.imageSize)) must be a positive multiple of patch_size (\(vit.patchSize))")
        }
        guard vit.windowSize > 0, visionConfig.fpnHiddenSize > 0, !visionConfig.scaleFactors.isEmpty else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 requires positive window_size, fpn_hidden_size, and non-empty scale_factors")
        }
        guard trackerConfig.memoryAttentionHiddenSize > 0,
              trackerConfig.memoryAttentionNumAttentionHeads > 0,
              trackerConfig.memoryAttentionHiddenSize.isMultiple(of: trackerConfig.memoryAttentionNumAttentionHeads),
              trackerConfig.memoryEncoderOutputChannels > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 tracker memory attention/encoder dimensions must be positive and head-divisible")
        }
        guard trackerConfig.maskDecoderConfig.hiddenSize > 0,
              trackerConfig.maskDecoderConfig.hiddenSize.isMultiple(of: 8),
              trackerConfig.maskDecoderConfig.numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 mask decoder hidden_size must be positive and divisible by 8")
        }
        if hotstartDelay > 0, hotstartUnmatchThresh > hotstartDelay || hotstartDupThresh > hotstartDelay {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam3 hotstart thresholds cannot exceed hotstart_delay")
        }
        return self
    }
}
