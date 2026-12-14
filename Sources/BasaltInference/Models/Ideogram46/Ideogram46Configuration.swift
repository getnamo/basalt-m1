import BasaltCore
import Darwin
import Foundation

public struct Ideogram46Configuration: Sendable, Equatable {
    public static let modelType = "ideogram_4_6"
    public static let transformerClassName = "Ideogram46Transformer2DModel"
    public static let supportedModelTypes: [String] = [
        "ideogram_4_6",
        "ideogram-4.6",
        "ideogram_4_6_dev",
        "ideogram46",
        "ideogram46pipeline",
        "ideogram46transformer2dmodel",
    ]
    public static let defaultInChannels = 128
    public static let defaultRefInChannels = 512
    public static let defaultNumLayers = 34
    public static let defaultNumAttentionHeads = 18
    public static let defaultAttentionHeadDim = 256
    public static let defaultIntermediateSize = 12288
    public static let defaultAdaLNDim = 512
    public static let defaultLLMFeaturesDim = 53248
    public static let defaultNormEps: Float = 1e-5
    public static let defaultRopeTheta: Float = 5_000_000.0
    public static let defaultMropeSection = [24, 20, 20]

    public var modelType: String = Ideogram46Configuration.modelType
    public var className: String? = Ideogram46Configuration.transformerClassName
    public var vocabSize: Int = 256
    public var numLayers: Int = Ideogram46Configuration.defaultNumLayers
    public var numAttentionHeads: Int = Ideogram46Configuration.defaultNumAttentionHeads
    public var attentionHeadDim: Int = Ideogram46Configuration.defaultAttentionHeadDim
    public var intermediateSize: Int = Ideogram46Configuration.defaultIntermediateSize
    public var inChannels: Int = Ideogram46Configuration.defaultInChannels
    public var outChannels: Int = Ideogram46Configuration.defaultInChannels
    public var refInChannels: Int = Ideogram46Configuration.defaultRefInChannels
    public var adalnDim: Int = Ideogram46Configuration.defaultAdaLNDim
    public var llmFeaturesDim: Int = Ideogram46Configuration.defaultLLMFeaturesDim
    public var patchSize: Int = 2
    public var normEps: Float = Ideogram46Configuration.defaultNormEps
    public var ropeTheta: Float = Ideogram46Configuration.defaultRopeTheta
    public var mropeSection: [Int] = Ideogram46Configuration.defaultMropeSection
    public var flowShift: Float = 3.0
    public var torchDType: String? = "bfloat16"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var hiddenSize: Int {
        numAttentionHeads * attentionHeadDim
    }

    public var numHiddenLayers: Int { numLayers }
    public var latentChannels: Int { inChannels }
    public var totalBlocks: Int { max(1, numLayers) }
}

extension Ideogram46Configuration: Codable {
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case className = "_class_name"
        case vocabSize = "vocab_size"
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numHeads = "num_heads"
        case attentionHeadDim = "attention_head_dim"
        case headDim = "head_dim"
        case hiddenSize = "hidden_size"
        case dim
        case intermediateSize = "intermediate_size"
        case ffnHiddenSize = "ffn_hidden_size"
        case inChannels = "in_channels"
        case latentChannels = "latent_channels"
        case outChannels = "out_channels"
        case refInChannels = "ref_in_channels"
        case adalnDim = "adaln_dim"
        case llmFeaturesDim = "llm_features_dim"
        case textEmbedDim = "text_embed_dim"
        case jointAttentionDim = "joint_attention_dim"
        case captionProjectionDim = "caption_projection_dim"
        case patchSize = "patch_size"
        case normEps = "norm_eps"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case mropeSection = "mrope_section"
        case flowShift = "flow_shift"
        case torchDType = "torch_dtype"
        case dtype
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let cls = try c.decodeIfPresent(String.self, forKey: .className)
        className = cls
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? cls ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 256
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? Self.defaultNumLayers
        let heads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numHeads)
            ?? Self.defaultNumAttentionHeads
        numAttentionHeads = heads
        let explicitHeadDim = try c.decodeIfPresent(Int.self, forKey: .attentionHeadDim)
            ?? c.decodeIfPresent(Int.self, forKey: .headDim)
        let explicitHidden = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? c.decodeIfPresent(Int.self, forKey: .dim)
        attentionHeadDim = explicitHeadDim
            ?? explicitHidden.map { max(4, $0 / max(1, heads)) }
            ?? Self.defaultAttentionHeadDim
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
            ?? c.decodeIfPresent(Int.self, forKey: .ffnHiddenSize)
            ?? Self.defaultIntermediateSize
        let resolvedIn = try c.decodeIfPresent(Int.self, forKey: .inChannels)
            ?? c.decodeIfPresent(Int.self, forKey: .latentChannels)
            ?? Self.defaultInChannels
        inChannels = resolvedIn
        outChannels = try c.decodeIfPresent(Int.self, forKey: .outChannels) ?? resolvedIn
        refInChannels = try c.decodeIfPresent(Int.self, forKey: .refInChannels) ?? Self.defaultRefInChannels
        adalnDim = try c.decodeIfPresent(Int.self, forKey: .adalnDim) ?? Self.defaultAdaLNDim
        llmFeaturesDim = try c.decodeIfPresent(Int.self, forKey: .llmFeaturesDim)
            ?? c.decodeIfPresent(Int.self, forKey: .textEmbedDim)
            ?? c.decodeIfPresent(Int.self, forKey: .jointAttentionDim)
            ?? c.decodeIfPresent(Int.self, forKey: .captionProjectionDim)
            ?? Self.defaultLLMFeaturesDim
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 2
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps)
            ?? c.decodeIfPresent(Float.self, forKey: .rmsNormEps)
            ?? Self.defaultNormEps
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? Self.defaultRopeTheta
        mropeSection = try c.decodeIfPresent([Int].self, forKey: .mropeSection) ?? Self.defaultMropeSection
        flowShift = try c.decodeIfPresent(Float.self, forKey: .flowShift) ?? 3.0
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
            ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(className, forKey: .className)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(attentionHeadDim, forKey: .attentionHeadDim)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(inChannels, forKey: .inChannels)
        try c.encode(outChannels, forKey: .outChannels)
        try c.encode(refInChannels, forKey: .refInChannels)
        try c.encode(adalnDim, forKey: .adalnDim)
        try c.encode(llmFeaturesDim, forKey: .llmFeaturesDim)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(normEps, forKey: .normEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(mropeSection, forKey: .mropeSection)
        try c.encode(flowShift, forKey: .flowShift)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension Ideogram46Configuration {
    public func validated() -> Ideogram46Configuration {
        var copy = self
        copy.vocabSize = max(16, vocabSize)
        copy.numLayers = max(1, numLayers)
        copy.numAttentionHeads = max(1, numAttentionHeads)
        copy.attentionHeadDim = max(4, (attentionHeadDim / 2) * 2)
        copy.intermediateSize = max(8, intermediateSize)
        copy.inChannels = max(4, inChannels)
        copy.outChannels = max(4, outChannels)
        copy.refInChannels = max(4, refInChannels)
        copy.adalnDim = max(8, adalnDim)
        copy.llmFeaturesDim = max(8, llmFeaturesDim)
        copy.patchSize = max(1, patchSize)
        copy.normEps = normEps.isFinite && normEps > 0 ? normEps : Self.defaultNormEps
        copy.ropeTheta = ropeTheta.isFinite && ropeTheta > 1 ? ropeTheta : Self.defaultRopeTheta
        copy.flowShift = flowShift.isFinite && flowShift > 0 ? flowShift : 3.0
        if copy.mropeSection.count != 3 || copy.mropeSection.contains(where: { $0 <= 0 }) {
            let half = max(3, copy.attentionHeadDim / 2)
            let a = max(1, half / 3)
            let b = max(1, (half - a) / 2)
            let c = max(1, half - a - b)
            copy.mropeSection = [a, b, c]
        }
        return copy
    }

    public static func load(from directory: URL) throws(BasaltError) -> Ideogram46Configuration {
        let candidates = ["transformer/config.json", "config.json"]
        var loaded: (url: URL, data: Data)?
        for rel in candidates {
            let fileURL = directory.appending(path: rel)
            if FileManager.default.fileExists(atPath: fileURL.path) {
                loaded = (fileURL, try readContainedConfig(fileURL, under: directory))
                break
            }
        }
        guard let target = loaded else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing Ideogram-4.6 config.json")
        }
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        do {
            return try decoder.decode(Ideogram46Configuration.self, from: target.data).validated()
        } catch {
            throw .modelConfigurationInvalid(path: target.url.path, reason: error.localizedDescription)
        }
    }

    private static func readContainedConfig(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data {
        let resolved = fileURL.resolvingSymlinksInPath()
        let rootStd = directory.resolvingSymlinksInPath().standardizedFileURL.path
        let fileStd = resolved.standardizedFileURL.path
        let prefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        if !fileStd.hasPrefix(prefix) && !fileURL.standardizedFileURL.path.hasPrefix(directory.standardizedFileURL.path) {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path escapes model directory")
        }
        let fd = Darwin.open(resolved.path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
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

    public static let tinyConfigJSON: String = """
        {"_class_name":"Ideogram46Transformer2DModel","model_type":"ideogram_4_6","num_layers":2,"num_attention_heads":4,"attention_head_dim":16,"intermediate_size":128,"in_channels":16,"out_channels":16,"ref_in_channels":64,"adaln_dim":32,"llm_features_dim":64,"norm_eps":1e-5,"rope_theta":5000000.0,"mrope_section":[4,2,2],"patch_size":2,"vocab_size":256}
        """
}
