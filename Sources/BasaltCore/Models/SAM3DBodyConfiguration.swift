import Foundation

public struct SAM3DBodyBackboneConfig: Sendable, Equatable, Codable {
    public var type: String = "dinov3_vith16plus"
    public var hiddenSize: Int = 1280
    public var intermediateSize: Int = 5120
    public var numHiddenLayers: Int = 32
    public var numAttentionHeads: Int = 20
    public var patchSize: Int = 16
    public var numRegisterTokens: Int = 4
    public var layerScaleValue: Float = 1e-5
    public var ropeTheta: Float = 100.0
    public var useGatedMlp: Bool = true
    public var hiddenAct: String = "silu"

    enum CodingKeys: String, CodingKey {
        case type
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case patchSize = "patch_size"
        case numRegisterTokens = "num_register_tokens"
        case layerScaleValue = "layerscale_value"
        case ropeTheta = "rope_theta"
        case useGatedMlp = "use_gated_mlp"
        case hiddenAct = "hidden_act"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        type = try c.decodeIfPresent(String.self, forKey: .type) ?? "dinov3_vith16plus"
        let defaults = Self.presetDimensions(for: type)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? defaults.hiddenSize
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? defaults.intermediateSize
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? defaults.layers
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? defaults.heads
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        numRegisterTokens = try c.decodeIfPresent(Int.self, forKey: .numRegisterTokens) ?? 4
        layerScaleValue = try c.decodeIfPresent(Float.self, forKey: .layerScaleValue) ?? 1e-5
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100.0
        useGatedMlp = try c.decodeIfPresent(Bool.self, forKey: .useGatedMlp) ?? defaults.gated
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? (useGatedMlp ? "silu" : "gelu")
    }

    static func presetDimensions(
        for backboneType: String
    ) -> (hiddenSize: Int, intermediateSize: Int, layers: Int, heads: Int, gated: Bool) {
        let lower = backboneType.lowercased()
        if lower.contains("vit7b") { return (4096, 8192, 40, 32, true) }
        if lower.contains("vitl") { return (1024, 4096, 24, 16, false) }
        if lower.contains("vitb") { return (768, 3072, 12, 12, false) }
        return (1280, 5120, 32, 20, true)
    }
}

public struct SAM3DBodyDecoderConfig: Sendable, Equatable, Codable {
    public var type: String = "sam"
    public var dim: Int = 1024
    public var depth: Int = 6
    public var heads: Int = 8
    public var mlpDim: Int = 1024
    public var dimHead: Int = 64
    public var conditionType: String = "cliff"
    public var enableTwoway: Bool = false
    public var repeatPe: Bool = true
    public var doIntermPreds: Bool = true
    public var doKeypointTokens: Bool = true
    public var doHandDetectTokens: Bool = true
    public var numKeypoints: Int = 70
    public var layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case type, dim, depth, heads
        case mlpDim = "mlp_dim"
        case dimHead = "dim_head"
        case conditionType = "condition_type"
        case enableTwoway = "enable_twoway"
        case repeatPe = "repeat_pe"
        case doIntermPreds = "do_interm_preds"
        case doKeypointTokens = "do_keypoint_tokens"
        case doHandDetectTokens = "do_hand_detect_tokens"
        case numKeypoints = "num_keypoints"
        case layerNormEps = "layer_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        type = try c.decodeIfPresent(String.self, forKey: .type) ?? "sam"
        dim = try c.decodeIfPresent(Int.self, forKey: .dim) ?? 1024
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? 6
        heads = try c.decodeIfPresent(Int.self, forKey: .heads) ?? 8
        mlpDim = try c.decodeIfPresent(Int.self, forKey: .mlpDim) ?? 1024
        dimHead = try c.decodeIfPresent(Int.self, forKey: .dimHead) ?? 64
        conditionType = try c.decodeIfPresent(String.self, forKey: .conditionType) ?? "cliff"
        enableTwoway = try c.decodeIfPresent(Bool.self, forKey: .enableTwoway) ?? false
        repeatPe = try c.decodeIfPresent(Bool.self, forKey: .repeatPe) ?? true
        doIntermPreds = try c.decodeIfPresent(Bool.self, forKey: .doIntermPreds) ?? true
        doKeypointTokens = try c.decodeIfPresent(Bool.self, forKey: .doKeypointTokens) ?? true
        doHandDetectTokens = try c.decodeIfPresent(Bool.self, forKey: .doHandDetectTokens) ?? true
        numKeypoints = try c.decodeIfPresent(Int.self, forKey: .numKeypoints) ?? 70
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
    }
}

public struct SAM3DBodyHeadConfig: Sendable, Equatable, Codable {
    public var poseType: String = "mhr"
    public var bodyContDim: Int = 260
    public var numShapeComps: Int = 45
    public var numScaleComps: Int = 28
    public var numHandComps: Int = 54
    public var numFaceComps: Int = 72
    public var numCameraParams: Int = 3
    public var mlpChannelDivFactor: Int = 1
    public var mlpDepth: Int = 2
    public var numMeshVertices: Int = 18_439
    public var numJoints: Int = 70
    public var maskEmbedType: String? = "v2"

    public var numPoseParams: Int {
        6 + bodyContDim + numShapeComps + numScaleComps + numHandComps * 2 + numFaceComps
    }

    enum CodingKeys: String, CodingKey {
        case poseType = "pose_type"
        case bodyContDim = "body_cont_dim"
        case numShapeComps = "num_shape_comps"
        case numScaleComps = "num_scale_comps"
        case numHandComps = "num_hand_comps"
        case numFaceComps = "num_face_comps"
        case numCameraParams = "num_camera_params"
        case mlpChannelDivFactor = "mlp_channel_div_factor"
        case mlpDepth = "mlp_depth"
        case numMeshVertices = "num_mesh_vertices"
        case numJoints = "num_joints"
        case maskEmbedType = "mask_embed_type"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        poseType = try c.decodeIfPresent(String.self, forKey: .poseType) ?? "mhr"
        bodyContDim = try c.decodeIfPresent(Int.self, forKey: .bodyContDim) ?? 260
        numShapeComps = try c.decodeIfPresent(Int.self, forKey: .numShapeComps) ?? 45
        numScaleComps = try c.decodeIfPresent(Int.self, forKey: .numScaleComps) ?? 28
        numHandComps = try c.decodeIfPresent(Int.self, forKey: .numHandComps) ?? 54
        numFaceComps = try c.decodeIfPresent(Int.self, forKey: .numFaceComps) ?? 72
        numCameraParams = try c.decodeIfPresent(Int.self, forKey: .numCameraParams) ?? 3
        mlpChannelDivFactor = try c.decodeIfPresent(Int.self, forKey: .mlpChannelDivFactor) ?? 1
        mlpDepth = try c.decodeIfPresent(Int.self, forKey: .mlpDepth) ?? 2
        numMeshVertices = try c.decodeIfPresent(Int.self, forKey: .numMeshVertices) ?? 18_439
        numJoints = try c.decodeIfPresent(Int.self, forKey: .numJoints) ?? 70
        maskEmbedType = try c.decodeIfPresent(String.self, forKey: .maskEmbedType) ?? "v2"
    }
}

public struct SAM3DBodyConfiguration: Sendable, Equatable {
    public static let modelType = "sam-3d-body"
    public static let dinov3ModelType = "sam3d_body_dinov3"
    public static let supportedModelTypes = [modelType, dinov3ModelType, "sam_3d_body", "sam3d_body"]

    public var modelType: String = SAM3DBodyConfiguration.modelType
    public var imageSize: [Int] = [512, 512]
    public var imageMean: [Float] = [0.485, 0.456, 0.406]
    public var imageStd: [Float] = [0.229, 0.224, 0.225]
    public var backboneConfig: SAM3DBodyBackboneConfig = SAM3DBodyBackboneConfig()
    public var decoderConfig: SAM3DBodyDecoderConfig = SAM3DBodyDecoderConfig()
    public var headConfig: SAM3DBodyHeadConfig = SAM3DBodyHeadConfig()
    public var torchDType: String? = "bfloat16"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

extension SAM3DBodyConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case imageSize = "image_size"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case backboneConfig = "backbone_config"
        case decoderConfig = "decoder_config"
        case headConfig = "head_config"
        case torchDType = "torch_dtype"
        case dtype
        case embedDim = "embed_dim"
        case depth
        case numHeads = "num_heads"
        case patchSize = "patch_size"
        case decoderDim = "decoder_dim"
        case decoderDepth = "decoder_depth"
        case decoderHeads = "decoder_heads"
        case decoderHeadDim = "decoder_head_dim"
        case decoderMlpDim = "decoder_mlp_dim"
        case cameraOutputDim = "camera_output_dim"
        case numJoints = "num_joints"
        case numVertices = "num_vertices"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        imageSize = try c.decodeIfPresent([Int].self, forKey: .imageSize) ?? [512, 512]
        imageMean = try c.decodeIfPresent([Float].self, forKey: .imageMean) ?? [0.485, 0.456, 0.406]
        imageStd = try c.decodeIfPresent([Float].self, forKey: .imageStd) ?? [0.229, 0.224, 0.225]
        var bb = try c.decodeIfPresent(SAM3DBodyBackboneConfig.self, forKey: .backboneConfig) ?? SAM3DBodyBackboneConfig()
        if let v = try c.decodeIfPresent(Int.self, forKey: .embedDim) { bb.hiddenSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .depth) { bb.numHiddenLayers = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numHeads) { bb.numAttentionHeads = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .patchSize) { bb.patchSize = v }
        backboneConfig = bb
        var dec = try c.decodeIfPresent(SAM3DBodyDecoderConfig.self, forKey: .decoderConfig) ?? SAM3DBodyDecoderConfig()
        if let v = try c.decodeIfPresent(Int.self, forKey: .decoderDim) { dec.dim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .decoderDepth) { dec.depth = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .decoderHeads) { dec.heads = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .decoderHeadDim) { dec.dimHead = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .decoderMlpDim) { dec.mlpDim = v }
        decoderConfig = dec
        var hd = try c.decodeIfPresent(SAM3DBodyHeadConfig.self, forKey: .headConfig) ?? SAM3DBodyHeadConfig()
        if let v = try c.decodeIfPresent(Int.self, forKey: .cameraOutputDim) { hd.numCameraParams = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numVertices) { hd.numMeshVertices = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numJoints) { hd.numJoints = v }
        headConfig = hd
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType) ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(imageMean, forKey: .imageMean)
        try c.encode(imageStd, forKey: .imageStd)
        try c.encode(backboneConfig, forKey: .backboneConfig)
        try c.encode(decoderConfig, forKey: .decoderConfig)
        try c.encode(headConfig, forKey: .headConfig)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension SAM3DBodyConfiguration {
    public func validated() throws(BasaltError) -> SAM3DBodyConfiguration {
        guard imageSize.count == 2, imageSize[0] > 0, imageSize[1] > 0, imageSize[0] == imageSize[1] else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam-3d-body requires square positive image_size [H, W]")
        }
        guard backboneConfig.hiddenSize > 0, backboneConfig.intermediateSize > 0,
              backboneConfig.numHiddenLayers > 0, backboneConfig.numAttentionHeads > 0,
              backboneConfig.patchSize > 0, imageSize[0].isMultiple(of: backboneConfig.patchSize) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam-3d-body backbone dimensions and patch_size must be positive and divide image_size")
        }
        let headDim = backboneConfig.hiddenSize / backboneConfig.numAttentionHeads
        guard backboneConfig.hiddenSize.isMultiple(of: backboneConfig.numAttentionHeads), headDim.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam-3d-body backbone hidden_size must be divisible by num_attention_heads with head_dim divisible by 4")
        }
        guard decoderConfig.dim > 0, decoderConfig.depth > 0, decoderConfig.heads > 0,
              decoderConfig.dimHead > 0, decoderConfig.mlpDim > 0, decoderConfig.numKeypoints > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam-3d-body decoder dimensions must be positive")
        }
        guard headConfig.mlpChannelDivFactor > 0, decoderConfig.dim >= headConfig.mlpChannelDivFactor,
              headConfig.numJoints > 0, headConfig.numMeshVertices > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "sam-3d-body head configuration is invalid")
        }
        return self
    }

    public static func fromModelConfigYAML(_ yaml: String, path: String = "model_config.yaml") throws(BasaltError) -> SAM3DBodyConfiguration {
        let root = try TensorTopologyScanner.parseYAMLOverrides(yaml, path: path)
        let modelObj = root["MODEL"]?.objectValue ?? [:]
        var cfg = SAM3DBodyConfiguration()
        cfg.modelType = Self.dinov3ModelType
        if let sizeArr = modelObj["IMAGE_SIZE"]?.arrayValue?.compactMap(\.intValue), sizeArr.count == 2 {
            cfg.imageSize = sizeArr
        }
        if let meanArr = modelObj["IMAGE_MEAN"]?.arrayValue?.compactMap(\.doubleValue), meanArr.count == 3 {
            cfg.imageMean = meanArr.map(Float.init)
        }
        if let stdArr = modelObj["IMAGE_STD"]?.arrayValue?.compactMap(\.doubleValue), stdArr.count == 3 {
            cfg.imageStd = stdArr.map(Float.init)
        }
        applyYAMLBackbone(modelObj["BACKBONE"]?.objectValue ?? [:], into: &cfg.backboneConfig)
        applyYAMLDecoder(modelObj["DECODER"]?.objectValue ?? [:], into: &cfg.decoderConfig)
        applyYAMLHead(modelObj, into: &cfg.headConfig)
        if let trainObj = root["TRAIN"]?.objectValue, let fp16Type = trainObj["FP16_TYPE"]?.stringValue {
            cfg.torchDType = fp16Type
        }
        return try cfg.validated()
    }

    private static func applyYAMLBackbone(_ obj: [String: TopologyConfigValue], into backbone: inout SAM3DBodyBackboneConfig) {
        if let bType = obj["TYPE"]?.stringValue {
            backbone.type = bType
            let p = SAM3DBodyBackboneConfig.presetDimensions(for: bType)
            backbone.hiddenSize = p.hiddenSize
            backbone.intermediateSize = p.intermediateSize
            backbone.numHiddenLayers = p.layers
            backbone.numAttentionHeads = p.heads
            backbone.useGatedMlp = p.gated
            backbone.hiddenAct = p.gated ? "silu" : "gelu"
        }
        if let h = obj["HIDDEN_SIZE"]?.intValue { backbone.hiddenSize = h }
        if let i = obj["INTERMEDIATE_SIZE"]?.intValue { backbone.intermediateSize = i }
        if let l = obj["NUM_HIDDEN_LAYERS"]?.intValue { backbone.numHiddenLayers = l }
        if let a = obj["NUM_ATTENTION_HEADS"]?.intValue { backbone.numAttentionHeads = a }
        if let ps = obj["PATCH_SIZE"]?.intValue { backbone.patchSize = ps }
    }

    private static func applyYAMLDecoder(_ obj: [String: TopologyConfigValue], into dec: inout SAM3DBodyDecoderConfig) {
        applyYAMLDecoderDims(obj, into: &dec)
        applyYAMLDecoderFlags(obj, into: &dec)
    }

    private static func applyYAMLDecoderDims(_ obj: [String: TopologyConfigValue], into dec: inout SAM3DBodyDecoderConfig) {
        if let t = obj["TYPE"]?.stringValue { dec.type = t }
        if let v = obj["DIM"]?.intValue { dec.dim = v }
        if let v = obj["DEPTH"]?.intValue { dec.depth = v }
        if let v = obj["HEADS"]?.intValue { dec.heads = v }
        if let v = obj["MLP_DIM"]?.intValue { dec.mlpDim = v }
        if let v = obj["DIM_HEAD"]?.intValue { dec.dimHead = v }
    }

    private static func applyYAMLDecoderFlags(_ obj: [String: TopologyConfigValue], into dec: inout SAM3DBodyDecoderConfig) {
        if let v = obj["CONDITION_TYPE"]?.stringValue { dec.conditionType = v }
        if let v = obj["ENABLE_TWOWAY"]?.boolValue { dec.enableTwoway = v }
        if let v = obj["REPEAT_PE"]?.boolValue { dec.repeatPe = v }
        if let v = obj["DO_INTERM_PREDS"]?.boolValue { dec.doIntermPreds = v }
        if let v = obj["DO_KEYPOINT_TOKENS"]?.boolValue { dec.doKeypointTokens = v }
        if let v = obj["DO_HAND_DETECT_TOKENS"]?.boolValue { dec.doHandDetectTokens = v }
    }

    private static func applyYAMLHead(_ modelObj: [String: TopologyConfigValue], into head: inout SAM3DBodyHeadConfig) {
        if let person = modelObj["PERSON_HEAD"]?.objectValue, let poseType = person["POSE_TYPE"]?.stringValue {
            head.poseType = poseType
        }
        if let mhrHead = modelObj["MHR_HEAD"]?.objectValue, let div = mhrHead["MLP_CHANNEL_DIV_FACTOR"]?.intValue {
            head.mlpChannelDivFactor = div
        } else if let camHead = modelObj["CAMERA_HEAD"]?.objectValue, let div = camHead["MLP_CHANNEL_DIV_FACTOR"]?.intValue {
            head.mlpChannelDivFactor = div
        }
        if let promptEnc = modelObj["PROMPT_ENCODER"]?.objectValue, let maskType = promptEnc["MASK_EMBED_TYPE"]?.stringValue {
            head.maskEmbedType = maskType
        } else if let maskType = modelObj["MASK_EMBED_TYPE"]?.stringValue {
            head.maskEmbedType = maskType
        }
    }
}
