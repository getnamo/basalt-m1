import Darwin
import Foundation

public struct KandinskyImageSR2Configuration: Sendable, Equatable {
    public static let modelType = "kandinsky_image_sr_2"
    public static let transformerClassName = "KandinskyImageSRBakedTransformer3DModel"
    public static let pipelineClassName = "KandinskyImageSRPipeline"
    public static let supportedModelTypes = [
        modelType,
        "kandinsky-image-sr-2",
        "kandinsky_image_sr",
        "kandinskyimagesrbakedtransformer3dmodel",
    ]
    public static let defaultBakedTimesteps: [Double] = [
        0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1,
        0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
        0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
    ]
    public static let creativityTimestepsByFactor: [Int: [Double]] = [
        1: [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118],
        2: [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30],
        4: [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38],
    ]

    public var modelType: String = KandinskyImageSR2Configuration.modelType
    public var className: String? = KandinskyImageSR2Configuration.transformerClassName
    public var inVisualDim: Int = 16
    public var outVisualDim: Int = 16
    public var timeDim: Int = 512
    public var patchSize: [Int] = [1, 2, 2]
    public var modelDim: Int = 2560
    public var ffDim: Int = 10240
    public var numVisualBlocks: Int = 50
    public var axesDims: [Int] = [32, 48, 48]
    public var visualCond: Bool = false
    public var attentionType: String = "regular"
    public var bakedTimesteps: [Double] = KandinskyImageSR2Configuration.defaultBakedTimesteps
    public var bakedLatentSize: Int = 128
    public var bakedVisualModulation: Bool = true
    public var scaleFactor: [Double] = [1.0, 1.0, 1.0]
    public var tileSize: Int = 1024
    public var overlap: Double = 0.25
    public var upscaleFactors: [Int] = [1, 2, 4]
    public var oneStepTByFactor: [String: Double] = ["1": 0.05, "2": 0.15, "4": 0.244]
    public var vaeScalingFactor: Float = 0.3611
    public var vaeShiftFactor: Float = 0.1159
    public var vocabSize: Int = 256
    public var torchDType: String? = "bfloat16"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var headDim: Int {
        axesDims.reduce(0, +)
    }

    public var numAttentionHeads: Int {
        max(1, modelDim / max(1, headDim))
    }

    public var visualEmbedDim: Int {
        visualCond ? (2 * inVisualDim + 1) : inVisualDim
    }

    public var patchProduct: Int {
        patchSize.reduce(1, *)
    }

    public func defaultTimestep(for factor: Int) -> Double? {
        oneStepTByFactor[String(factor)] ?? Self.creativityTimestepsByFactor[factor]?[4]
    }
}

extension KandinskyImageSR2Configuration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case className = "_class_name"
        case inVisualDim = "in_visual_dim"
        case outVisualDim = "out_visual_dim"
        case timeDim = "time_dim"
        case patchSize = "patch_size"
        case modelDim = "model_dim"
        case ffDim = "ff_dim"
        case numVisualBlocks = "num_visual_blocks"
        case axesDims = "axes_dims"
        case visualCond = "visual_cond"
        case attentionType = "attention_type"
        case bakedTimesteps = "baked_timesteps"
        case bakedLatentSize = "baked_latent_size"
        case bakedVisualModulation = "baked_visual_modulation"
        case scaleFactor = "scale_factor"
        case tileSize = "tile_size"
        case overlap
        case upscaleFactors = "upscale_factors"
        case oneStepTByFactor = "one_step_t_by_factor"
        case vaeScalingFactor = "vae_scaling_factor"
        case vaeShiftFactor = "vae_shift_factor"
        case vocabSize = "vocab_size"
        case torchDType = "torch_dtype"
        case dtype
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        className = try c.decodeIfPresent(String.self, forKey: .className)
        inVisualDim = try c.decodeIfPresent(Int.self, forKey: .inVisualDim) ?? 16
        outVisualDim = try c.decodeIfPresent(Int.self, forKey: .outVisualDim) ?? inVisualDim
        timeDim = try c.decodeIfPresent(Int.self, forKey: .timeDim) ?? 512
        patchSize = try c.decodeIfPresent([Int].self, forKey: .patchSize) ?? [1, 2, 2]
        modelDim = try c.decodeIfPresent(Int.self, forKey: .modelDim) ?? 2560
        ffDim = try c.decodeIfPresent(Int.self, forKey: .ffDim) ?? 10240
        numVisualBlocks = try c.decodeIfPresent(Int.self, forKey: .numVisualBlocks) ?? 50
        axesDims = try c.decodeIfPresent([Int].self, forKey: .axesDims) ?? [32, 48, 48]
        visualCond = try c.decodeIfPresent(Bool.self, forKey: .visualCond) ?? false
        attentionType = try c.decodeIfPresent(String.self, forKey: .attentionType) ?? "regular"
        bakedTimesteps = try c.decodeIfPresent([Double].self, forKey: .bakedTimesteps) ?? Self.defaultBakedTimesteps
        bakedLatentSize = try c.decodeIfPresent(Int.self, forKey: .bakedLatentSize) ?? 128
        bakedVisualModulation = try c.decodeIfPresent(Bool.self, forKey: .bakedVisualModulation) ?? true
        scaleFactor = try c.decodeIfPresent([Double].self, forKey: .scaleFactor) ?? [1.0, 1.0, 1.0]
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? 1024
        overlap = try c.decodeIfPresent(Double.self, forKey: .overlap) ?? 0.25
        upscaleFactors = try c.decodeIfPresent([Int].self, forKey: .upscaleFactors) ?? [1, 2, 4]
        oneStepTByFactor = try c.decodeIfPresent([String: Double].self, forKey: .oneStepTByFactor) ?? ["1": 0.05, "2": 0.15, "4": 0.244]
        vaeScalingFactor = try c.decodeIfPresent(Float.self, forKey: .vaeScalingFactor) ?? 0.3611
        vaeShiftFactor = try c.decodeIfPresent(Float.self, forKey: .vaeShiftFactor) ?? 0.1159
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 256
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType) ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(className, forKey: .className)
        try c.encode(inVisualDim, forKey: .inVisualDim)
        try c.encode(outVisualDim, forKey: .outVisualDim)
        try c.encode(timeDim, forKey: .timeDim)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(modelDim, forKey: .modelDim)
        try c.encode(ffDim, forKey: .ffDim)
        try c.encode(numVisualBlocks, forKey: .numVisualBlocks)
        try c.encode(axesDims, forKey: .axesDims)
        try c.encode(visualCond, forKey: .visualCond)
        try c.encode(attentionType, forKey: .attentionType)
        try c.encode(bakedTimesteps, forKey: .bakedTimesteps)
        try c.encode(bakedLatentSize, forKey: .bakedLatentSize)
        try c.encode(bakedVisualModulation, forKey: .bakedVisualModulation)
        try c.encode(scaleFactor, forKey: .scaleFactor)
        try c.encode(tileSize, forKey: .tileSize)
        try c.encode(overlap, forKey: .overlap)
        try c.encode(upscaleFactors, forKey: .upscaleFactors)
        try c.encode(oneStepTByFactor, forKey: .oneStepTByFactor)
        try c.encode(vaeScalingFactor, forKey: .vaeScalingFactor)
        try c.encode(vaeShiftFactor, forKey: .vaeShiftFactor)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension KandinskyImageSR2Configuration {
    private struct PipelineIndexOverlay: Decodable {
        let upscaleFactors: [Int]?
        let oneStepTByFactor: [String: Double]?
        let tileSize: Int?
        let overlap: Double?
        let scaleFactor: [Double]?

        enum CodingKeys: String, CodingKey {
            case upscaleFactors = "upscale_factors"
            case oneStepTByFactor = "one_step_t_by_factor"
            case tileSize = "tile_size"
            case overlap
            case scaleFactor = "scale_factor"
        }
    }

    public func validated() throws(BasaltError) -> KandinskyImageSR2Configuration {
        guard inVisualDim > 0, outVisualDim > 0, timeDim > 0, modelDim > 0, ffDim > 0, numVisualBlocks > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "kandinsky_image_sr_2 requires positive visual/model/ff/time dimensions and block count")
        }
        guard patchSize.count == 3, patchSize.allSatisfy({ $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "kandinsky_image_sr_2 requires 3 positive patch_size entries")
        }
        guard axesDims.count == 3, axesDims.allSatisfy({ $0 > 0 && $0.isMultiple(of: 2) }),
              headDim > 0, modelDim.isMultiple(of: headDim) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "kandinsky_image_sr_2 requires 3 positive even axes_dims whose sum divides model_dim")
        }
        guard !bakedTimesteps.isEmpty, bakedTimesteps.allSatisfy({ $0.isFinite && $0 > 0 && $0 < 1 }) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "kandinsky_image_sr_2 requires non-empty baked_timesteps in (0, 1)")
        }
        guard bakedLatentSize > 0, bakedLatentSize.isMultiple(of: patchSize[1]), bakedLatentSize.isMultiple(of: patchSize[2]) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "kandinsky_image_sr_2 baked_latent_size must be divisible by spatial patch_size")
        }
        guard attentionType == "regular", scaleFactor.count == 3, scaleFactor.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "kandinsky_image_sr_2 requires regular attention and 3 positive scale_factor values")
        }
        guard tileSize > 0, overlap >= 0.0, overlap < 1.0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "kandinsky_image_sr_2 requires positive tile_size and overlap in [0, 1)")
        }
        return self
    }

    public static func load(from directory: URL) throws(BasaltError) -> KandinskyImageSR2Configuration {
        let candidates = ["transformer/config.json", "config.json"]
        var loaded: (url: URL, data: Data)?
        for rel in candidates {
            let fileURL = directory.appending(path: rel)
            if FileManager.default.fileExists(atPath: fileURL.path) {
                loaded = (fileURL, try readContainedFile(fileURL, under: directory))
                break
            }
        }
        guard let target = loaded else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing KandinskyImageSR-2.0 config.json")
        }
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        var cfg: KandinskyImageSR2Configuration
        do {
            cfg = try decoder.decode(KandinskyImageSR2Configuration.self, from: target.data)
        } catch {
            throw .modelConfigurationInvalid(path: target.url.path, reason: error.localizedDescription)
        }
        try mergePipelineIndexIfPresent(in: directory, decoder: decoder, into: &cfg)
        return try cfg.validated()
    }

    private static func mergePipelineIndexIfPresent(
        in directory: URL,
        decoder: JSONDecoder,
        into cfg: inout KandinskyImageSR2Configuration
    ) throws(BasaltError) {
        let indexURL = directory.appending(component: "model_index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path) else { return }
        let indexData = try readContainedFile(indexURL, under: directory)
        do {
            let overlay = try decoder.decode(PipelineIndexOverlay.self, from: indexData)
            if let factors = overlay.upscaleFactors { cfg.upscaleFactors = factors }
            if let tMap = overlay.oneStepTByFactor { cfg.oneStepTByFactor = tMap }
            if let tile = overlay.tileSize { cfg.tileSize = tile }
            if let ov = overlay.overlap { cfg.overlap = ov }
            if let sf = overlay.scaleFactor { cfg.scaleFactor = sf }
        } catch {
            throw .modelConfigurationInvalid(path: indexURL.path, reason: error.localizedDescription)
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
