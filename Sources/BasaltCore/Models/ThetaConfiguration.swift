import Darwin
import Foundation

public struct ThetaSignalDims: Codable, Sendable, Equatable {
    public var description: Int
    public var lape: Int

    public init(description: Int = ThetaConfiguration.defaultSignalDim, lape: Int = ThetaConfiguration.defaultSignalDim) {
        self.description = description
        self.lape = lape
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        description = try c.decodeIfPresent(Int.self, forKey: .description) ?? ThetaConfiguration.defaultSignalDim
        lape = try c.decodeIfPresent(Int.self, forKey: .lape) ?? ThetaConfiguration.defaultSignalDim
    }
}

public struct ThetaWindowConfig: Codable, Sendable, Equatable {
    public var windowSize: Int
    public var padWindows: Bool

    enum CodingKeys: String, CodingKey {
        case windowSize = "window_size"
        case padWindows = "pad_windows"
    }

    public init(windowSize: Int = ThetaConfiguration.defaultWindowSize, padWindows: Bool = true) {
        self.windowSize = windowSize
        self.padWindows = padWindows
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        windowSize = try c.decodeIfPresent(Int.self, forKey: .windowSize) ?? ThetaConfiguration.defaultWindowSize
        padWindows = try c.decodeIfPresent(Bool.self, forKey: .padWindows) ?? true
    }
}

public struct ThetaConfiguration: Sendable, Equatable {
    public static let modelType = "theta"
    public static let pipelineClassName = "WeightSpacePipeline"
    public static let supportedModelTypes = [modelType]
    public static let defaultDModel = 3072
    public static let defaultNumLayers = 14
    public static let defaultHeadDim = 128
    public static let defaultInputDim = 256
    public static let defaultLatentDim = 128
    public static let defaultConditionDim = 128
    public static let defaultSignalDim = 512
    public static let defaultWindowSize = 2048

    public var modelType: String = ThetaConfiguration.modelType
    public var pipelineClass: String? = ThetaConfiguration.pipelineClassName
    public var modelConfig: String? = nil
    public var dModel: Int = ThetaConfiguration.defaultDModel
    public var numLayers: Int = ThetaConfiguration.defaultNumLayers
    public var headDim: Int = ThetaConfiguration.defaultHeadDim
    public var inputDim: Int = ThetaConfiguration.defaultInputDim
    public var latentDim: Int = ThetaConfiguration.defaultLatentDim
    public var conditionDim: Int = ThetaConfiguration.defaultConditionDim
    public var signalDims: ThetaSignalDims = ThetaSignalDims()
    public var posColumns: [Int] = [1, 2]
    public var adalnEveryNLayers: Int = 1
    public var windowConfig: ThetaWindowConfig = ThetaWindowConfig()
    public var torchDType: String? = "float32"

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var numAttentionHeads: Int {
        max(1, dModel / max(1, headDim))
    }

    public var mlpIntermediateSize: Int {
        dModel * 4
    }

    public var positionConcatDim: Int {
        dModel
    }
}

extension ThetaConfiguration: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case pipelineClass = "pipeline_class"
        case modelConfig = "model_config"
        case dModel = "d_model"
        case hiddenSize = "hidden_size"
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case headDim = "head_dim"
        case inputDim = "input_dim"
        case latentDim = "latent_dim"
        case conditionDim = "condition_dim"
        case signalDims = "signal_dims"
        case posColumns = "pos_columns"
        case adalnEveryNLayers = "adaln_every_n_layers"
        case windowConfig = "window_config"
        case torchDType = "torch_dtype"
        case dtype
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        pipelineClass = try c.decodeIfPresent(String.self, forKey: .pipelineClass)
        modelConfig = try c.decodeIfPresent(String.self, forKey: .modelConfig)
        dModel = try c.decodeIfPresent(Int.self, forKey: .dModel)
            ?? c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? Self.defaultDModel
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? Self.defaultNumLayers
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? Self.defaultHeadDim
        inputDim = try c.decodeIfPresent(Int.self, forKey: .inputDim) ?? Self.defaultInputDim
        latentDim = try c.decodeIfPresent(Int.self, forKey: .latentDim) ?? Self.defaultLatentDim
        conditionDim = try c.decodeIfPresent(Int.self, forKey: .conditionDim) ?? Self.defaultConditionDim
        signalDims = try c.decodeIfPresent(ThetaSignalDims.self, forKey: .signalDims) ?? ThetaSignalDims()
        posColumns = try c.decodeIfPresent([Int].self, forKey: .posColumns) ?? [1, 2]
        adalnEveryNLayers = try c.decodeIfPresent(Int.self, forKey: .adalnEveryNLayers) ?? 1
        windowConfig = try c.decodeIfPresent(ThetaWindowConfig.self, forKey: .windowConfig) ?? ThetaWindowConfig()
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
            ?? c.decodeIfPresent(String.self, forKey: .dtype)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(pipelineClass, forKey: .pipelineClass)
        try c.encodeIfPresent(modelConfig, forKey: .modelConfig)
        try c.encode(dModel, forKey: .dModel)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(inputDim, forKey: .inputDim)
        try c.encode(latentDim, forKey: .latentDim)
        try c.encode(conditionDim, forKey: .conditionDim)
        try c.encode(signalDims, forKey: .signalDims)
        try c.encode(posColumns, forKey: .posColumns)
        try c.encode(adalnEveryNLayers, forKey: .adalnEveryNLayers)
        try c.encode(windowConfig, forKey: .windowConfig)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }
}

extension ThetaConfiguration {
    public func validated() throws(BasaltError) -> ThetaConfiguration {
        guard headDim > 0, headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "theta requires positive even head_dim")
        }
        guard dModel > 0, dModel.isMultiple(of: headDim), dModel.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "theta d_model (\(dModel)) must be positive, even, and divisible by head_dim (\(headDim))")
        }
        guard numLayers > 0, inputDim > 0, latentDim > 0, conditionDim > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "theta requires positive num_layers, input_dim, latent_dim, and condition_dim")
        }
        guard signalDims.description > 0, signalDims.lape > 0, windowConfig.windowSize > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "theta requires positive signal_dims and window_size")
        }
        guard windowConfig.padWindows, adalnEveryNLayers == 1 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "theta requires pad_windows=true and adaln_every_n_layers=1")
        }
        guard !posColumns.isEmpty, posColumns.count <= 3, posColumns.allSatisfy({ (0 ..< 3).contains($0) }) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "theta pos_columns must contain 1..3 indices within 0..<3")
        }
        return self
    }

    public static func load(from directory: URL) throws(BasaltError) -> ThetaConfiguration {
        let rootURL = directory.appending(component: "config.json")
        let rootData = try readContainedFile(rootURL, under: directory)
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        var cfg: ThetaConfiguration
        do {
            cfg = try decoder.decode(ThetaConfiguration.self, from: rootData)
        } catch {
            throw .modelConfigurationInvalid(path: rootURL.path, reason: error.localizedDescription)
        }
        let nestedRel = cfg.modelConfig?.trimmingCharacters(in: .whitespacesAndNewlines)
        let subPath = (nestedRel?.isEmpty == false) ? nestedRel! : "model/config.json"
        if cfg.modelConfig != nil || FileManager.default.fileExists(atPath: directory.appending(path: subPath).path) {
            let subURL = try resolveContainedRelativePath(subPath, under: directory)
            if FileManager.default.fileExists(atPath: subURL.path) {
                let subData = try readContainedFile(subURL, under: directory)
                do {
                    let subCfg = try decoder.decode(ThetaConfiguration.self, from: subData)
                    cfg.dModel = subCfg.dModel
                    cfg.numLayers = subCfg.numLayers
                } catch {
                    throw .modelConfigurationInvalid(path: subURL.path, reason: error.localizedDescription)
                }
            }
        }
        return try cfg.validated()
    }
}

extension ThetaConfiguration {
    private static func resolveContainedRelativePath(_ relative: String, under directory: URL) throws(BasaltError) -> URL {
        guard !relative.isEmpty, !relative.hasPrefix("/"), !relative.hasPrefix("~"), !relative.contains("\0") else {
            throw .modelConfigurationInvalid(path: relative, reason: "theta model_config must be a relative path")
        }
        let segments = relative.split(separator: "/", omittingEmptySubsequences: false)
        guard !segments.contains(".."), !segments.contains(".") else {
            throw .modelConfigurationInvalid(path: relative, reason: "theta model_config cannot traverse directories")
        }
        return directory.appending(path: relative)
    }

    private static func readContainedFile(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data {
        let rootStd = directory.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let prefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "file escapes model directory")
        }
        let targetURL = try resolveSafeTarget(fileURL, under: directory)
        let fd = Darwin.open(targetURL.path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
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

    private static func resolveSafeTarget(_ fileURL: URL, under directory: URL) throws(BasaltError) -> URL {
        let resolved = fileURL.resolvingSymlinksInPath().standardizedFileURL
        let rootResolved = directory.resolvingSymlinksInPath().standardizedFileURL.path
        let rootPrefix = rootResolved.hasSuffix("/") ? rootResolved : rootResolved + "/"
        if resolved.path.hasPrefix(rootPrefix) {
            return resolved
        }
        let snapshotsDir = directory.resolvingSymlinksInPath().deletingLastPathComponent()
        if snapshotsDir.lastPathComponent == "snapshots" {
            let blobsRoot = snapshotsDir.deletingLastPathComponent().appending(component: "blobs").standardizedFileURL.path
            let blobsPrefix = blobsRoot.hasSuffix("/") ? blobsRoot : blobsRoot + "/"
            if resolved.path.hasPrefix(blobsPrefix) {
                return resolved
            }
        }
        throw .modelConfigurationInvalid(path: fileURL.path, reason: "config symlink escapes model directory")
    }
}
