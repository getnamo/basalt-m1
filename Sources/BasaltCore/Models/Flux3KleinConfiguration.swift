import Darwin
import Foundation

public struct Flux3KleinConfiguration: Sendable, Equatable {
    public static let modelType = "flux3_klein"
    public static let transformerClassName = "Flux3Transformer2DModel"
    public static let supportedModelTypes = [
        modelType,
        "flux3transformer",
        "flux3_image_klein",
        "flux_3_klein",
    ]
    public static let defaultInChannels = 128
    public static let defaultCondInChannels = 128
    public static let defaultNumLayers = 5
    public static let defaultNumSingleLayers = 28
    public static let defaultAttentionHeadDim = 128
    public static let defaultNumAttentionHeads = 24
    public static let defaultJointAttentionDim = 20480
    public static let defaultTimestepChannels = 256
    public static let defaultMLPRatio: Float = 3.0
    public static let defaultAxesDimsRope = [32, 32, 32, 32]
    public static let defaultRopeTheta: Float = 10_000.0
    public static let defaultFlowAlpha: Float = 6.93

    public var modelType: String = Flux3KleinConfiguration.modelType
    public var className: String? = Flux3KleinConfiguration.transformerClassName
    public var inChannels: Int = Flux3KleinConfiguration.defaultInChannels
    public var condInChannels: Int = Flux3KleinConfiguration.defaultCondInChannels
    public var numLayers: Int = Flux3KleinConfiguration.defaultNumLayers
    public var numSingleLayers: Int = Flux3KleinConfiguration.defaultNumSingleLayers
    public var attentionHeadDim: Int = Flux3KleinConfiguration.defaultAttentionHeadDim
    public var numAttentionHeads: Int = Flux3KleinConfiguration.defaultNumAttentionHeads
    public var jointAttentionDim: Int = Flux3KleinConfiguration.defaultJointAttentionDim
    public var timestepChannels: Int = Flux3KleinConfiguration.defaultTimestepChannels
    public var mlpRatio: Float = Flux3KleinConfiguration.defaultMLPRatio
    public var axesDimsRope: [Int] = Flux3KleinConfiguration.defaultAxesDimsRope
    public var ropeTheta: Float = Flux3KleinConfiguration.defaultRopeTheta
    public var flowMap: Bool = true
    public var flowAlpha: Float = Flux3KleinConfiguration.defaultFlowAlpha
    public var vocabSize: Int = 256
    public var torchDType: String? = "bfloat16"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var innerDim: Int {
        numAttentionHeads * attentionHeadDim
    }

    public var ffHiddenDim: Int {
        max(1, Int((Float(innerDim) * mlpRatio).rounded()))
    }
}

extension Flux3KleinConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case className = "_class_name"
        case inChannels = "in_channels"
        case condInChannels = "cond_in_channels"
        case numLayers = "num_layers"
        case numSingleLayers = "num_single_layers"
        case attentionHeadDim = "attention_head_dim"
        case numAttentionHeads = "num_attention_heads"
        case jointAttentionDim = "joint_attention_dim"
        case timestepChannels = "timestep_channels"
        case mlpRatio = "mlp_ratio"
        case axesDimsRope = "axes_dims_rope"
        case ropeTheta = "rope_theta"
        case flowMap = "flow_map"
        case flowAlpha = "flow_alpha"
        case guidanceEmbeds = "guidance_embeds"
        case isDistilled = "is_distilled"
        case vocabSize = "vocab_size"
        case torchDType = "torch_dtype"
        case dtype
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        className = try c.decodeIfPresent(String.self, forKey: .className)
        inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? Self.defaultInChannels
        condInChannels = try c.decodeIfPresent(Int.self, forKey: .condInChannels) ?? inChannels
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers) ?? Self.defaultNumLayers
        numSingleLayers = try c.decodeIfPresent(Int.self, forKey: .numSingleLayers) ?? Self.defaultNumSingleLayers
        attentionHeadDim = try c.decodeIfPresent(Int.self, forKey: .attentionHeadDim) ?? Self.defaultAttentionHeadDim
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? Self.defaultNumAttentionHeads
        jointAttentionDim = try c.decodeIfPresent(Int.self, forKey: .jointAttentionDim) ?? Self.defaultJointAttentionDim
        timestepChannels = try c.decodeIfPresent(Int.self, forKey: .timestepChannels) ?? Self.defaultTimestepChannels
        mlpRatio = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) ?? Self.defaultMLPRatio
        axesDimsRope = try c.decodeIfPresent([Int].self, forKey: .axesDimsRope) ?? Self.defaultAxesDimsRope
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? Self.defaultRopeTheta
        let explicitFlowMap = try c.decodeIfPresent(Bool.self, forKey: .flowMap)
        let distilled = try c.decodeIfPresent(Bool.self, forKey: .isDistilled)
        let guidanceEmbeds = try c.decodeIfPresent(Bool.self, forKey: .guidanceEmbeds)
        flowMap = explicitFlowMap ?? distilled ?? (guidanceEmbeds.map { !$0 } ?? true)
        flowAlpha = try c.decodeIfPresent(Float.self, forKey: .flowAlpha) ?? Self.defaultFlowAlpha
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 256
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
            ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(className, forKey: .className)
        try c.encode(inChannels, forKey: .inChannels)
        try c.encode(condInChannels, forKey: .condInChannels)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(numSingleLayers, forKey: .numSingleLayers)
        try c.encode(attentionHeadDim, forKey: .attentionHeadDim)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(jointAttentionDim, forKey: .jointAttentionDim)
        try c.encode(timestepChannels, forKey: .timestepChannels)
        try c.encode(mlpRatio, forKey: .mlpRatio)
        try c.encode(axesDimsRope, forKey: .axesDimsRope)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(flowMap, forKey: .flowMap)
        try c.encode(flowAlpha, forKey: .flowAlpha)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension Flux3KleinConfiguration {
    public func validated() throws(BasaltError) -> Flux3KleinConfiguration {
        guard inChannels > 0, condInChannels > 0, numLayers > 0, numSingleLayers > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive in_channels, cond_in_channels, num_layers, and num_single_layers")
        }
        guard attentionHeadDim > 0, attentionHeadDim.isMultiple(of: 2), numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive even attention_head_dim and positive num_attention_heads")
        }
        guard jointAttentionDim > 0, timestepChannels > 0, timestepChannels.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires positive joint_attention_dim and positive even timestep_channels")
        }
        guard mlpRatio.isFinite, mlpRatio > 0, ropeTheta.isFinite, ropeTheta > 0, flowAlpha.isFinite, flowAlpha > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein requires finite positive mlp_ratio, rope_theta, and flow_alpha")
        }
        guard !axesDimsRope.isEmpty,
              axesDimsRope.allSatisfy({ $0 > 0 && $0.isMultiple(of: 2) }),
              axesDimsRope.reduce(0, +) == attentionHeadDim else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flux3_klein axes_dims_rope must contain positive even values summing to attention_head_dim (\(attentionHeadDim))")
        }
        return self
    }

    public static func load(from directory: URL) throws(BasaltError) -> Flux3KleinConfiguration {
        let candidates = ["transformer/config.json", "config.json"]
        var loadedData: (url: URL, data: Data)?
        for rel in candidates {
            let fileURL = directory.appending(path: rel)
            if FileManager.default.fileExists(atPath: fileURL.path) {
                loadedData = (fileURL, try readContainedFile(fileURL, under: directory))
                break
            }
        }
        guard let target = loadedData else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing Flux3 config.json")
        }
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        do {
            let decoded = try decoder.decode(Flux3KleinConfiguration.self, from: target.data)
            return try decoded.validated()
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: target.url.path, reason: error.localizedDescription)
        }
    }

    private static func readContainedFile(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data {
        let rootStd = directory.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let prefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path escapes model directory")
        }
        let fd = Darwin.open(fileURL.path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: String(cString: strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= 16_777_216 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config file exceeds 16 MiB limit")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: 16_777_217) ?? Data()
        } catch {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: error.localizedDescription)
        }
    }
}
