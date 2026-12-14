import Darwin
import Foundation

extension UniversalBrainBaseConfiguration {
    public func validated() throws(BasaltError) -> UniversalBrainBaseConfiguration {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "unsupported model_type '\(modelType)' for universal_brain")
        }
        guard encoderDim > 0, encoderDim.isMultiple(of: 2), encoder.heads > 0, encoderDim.isMultiple(of: encoder.heads) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "universal_brain encoder_dim (\(encoderDim)) must be positive, even, and divisible by heads (\(encoder.heads))")
        }
        guard encoder.depth > 0, nRegisterTokens >= 0, intermediateSize > 0, encoder.normEps.isFinite, encoder.normEps > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "universal_brain requires positive depth, intermediate_size, norm_eps, and non-negative n_register_tokens")
        }
        guard !tokenizers.isEmpty else {
            throw .modelConfigurationInvalid(path: modelType, reason: "universal_brain requires at least one configured device tokenizer")
        }
        for spec in tokenizers.values {
            try Self.validateTokenizer(spec, modelType: modelType)
        }
        return self
    }

    private static func validateTokenizer(_ spec: UniversalBrainTokenizerSpec, modelType: String) throws(BasaltError) {
        guard spec.patchSize > 0, spec.sampleRateHz.isFinite, spec.sampleRateHz > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "universal_brain \(spec.device.rawValue) requires positive patch_size and sample_rate_hz")
        }
        try validateInputProj(spec.inputProj, patchSize: spec.patchSize, device: spec.device, modelType: modelType)
        guard spec.timePosEmbed.base > 0, spec.timePosEmbed.maxFrequency > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "universal_brain \(spec.device.rawValue) TimeInSeconds parameters must be positive")
        }
    }

    private static func validateInputProj(
        _ proj: UniversalBrainInputProjectionSpec,
        patchSize: Int,
        device: UniversalBrainDeviceKind,
        modelType: String
    ) throws(BasaltError) {
        switch proj {
        case .convStack(let channels, let kernels, let strides, let paddings, let groups):
            let sameCount = !channels.isEmpty && kernels.count == channels.count
                && strides.count == channels.count && paddings.count == channels.count && groups > 0
            let positive = channels.allSatisfy { $0 > 0 } && kernels.allSatisfy { $0 > 0 }
                && strides.allSatisfy { $0 > 0 } && paddings.allSatisfy { $0 >= 0 }
            guard sameCount, positive, proj.convStackFlatDim(patchSize: patchSize) > 0 else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "universal_brain \(device.rawValue) ConvStackPatchCnn configuration is invalid")
            }
        case .patchLayers(let numPatches, let inFeatures, let rank, _, _):
            guard numPatches > 0, inFeatures > 0, rank.map({ $0 > 0 }) ?? true else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "universal_brain \(device.rawValue) PatchLayers configuration is invalid")
            }
        case .mlp(let inFeatures, _, _):
            guard inFeatures > 0 else {
                throw .modelConfigurationInvalid(
                    path: modelType,
                    reason: "universal_brain \(device.rawValue) Mlp input_size must be positive")
            }
        }
    }

    public static func load(from directory: URL) throws(BasaltError) -> UniversalBrainBaseConfiguration {
        let cfgURL = directory.appending(component: "config.json")
        let data = try readContainedConfig(cfgURL, under: directory)
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        let cfg: UniversalBrainBaseConfiguration
        do {
            cfg = try decoder.decode(UniversalBrainBaseConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
        }
        return try cfg.validated()
    }

    private static func readContainedConfig(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data {
        let rootStd = directory.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let prefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config.json escapes model directory")
        }
        let targetURL = try resolveSafeConfigTarget(fileURL, under: directory)
        let fd = Darwin.open(targetURL.path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: String(cString: strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config.json must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= 16_777_216 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config.json exceeds 16 MiB limit")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: 16_777_217) ?? Data()
        } catch {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: error.localizedDescription)
        }
    }

    private static func resolveSafeConfigTarget(_ fileURL: URL, under directory: URL) throws(BasaltError) -> URL {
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
        throw .modelConfigurationInvalid(path: fileURL.path, reason: "config.json symlink escapes model directory")
    }
}
