import Foundation

public struct ModelPackBundle: Sendable {
    public struct PackedBlob: Sendable {
        public var descriptor: OCIDescriptor
        public var data: Data
        public var diffId: String?
    }

    public var manifest: OCIManifest
    public var manifestData: Data
    public var manifestDigest: String
    public var configBlob: PackedBlob
    public var layerBlobs: [PackedBlob]
    public var modelPackConfig: OCIModelPackConfig?
}

public enum ModelPackPackager {
    public static func looksLikeMLXOrAdapterDirectory(_ directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appendingPathComponent("config.json").path)
            || fm.fileExists(atPath: directory.appendingPathComponent("adapter_config.json").path)
    }

    public static func packDirectory(
        _ directory: URL,
        for ref: ContainerImageRef,
        preserveDigests: Bool = false,
        asModelPack: Bool = true
    ) throws -> ModelPackBundle {
        let root = directory.standardizedFileURL
        let files = try HuggingFaceHub.collectPublishableFiles(in: root)
        guard !files.isEmpty else {
            throw ContainerArchiveError.invalidArchive("No publishable files found in '\(root.path)'")
        }
        if asModelPack && looksLikeMLXOrAdapterDirectory(root) {
            return try packModelPackBundle(root: root, files: files, ref: ref, compress: preserveDigests)
        }
        return try packGenericOCIArtifact(root: root, files: files, compress: preserveDigests)
    }

    private static func packModelPackBundle(
        root: URL,
        files: [HuggingFaceHub.PublishableFile],
        ref: ContainerImageRef,
        compress: Bool
    ) throws -> ModelPackBundle {
        let (configPaths, weightPaths, docPaths) = partitionModelPackFiles(files)
        let specs: [(paths: [String], uncompressedType: String, compressedType: String)] = [
            (configPaths, OCIMediaType.modelPackWeightConfigTar, OCIMediaType.modelPackWeightConfigTarGzip),
            (weightPaths, isAdapterOnly(root: root, paths: configPaths) ? OCIMediaType.basaltAdapterTar : OCIMediaType.modelPackWeightTar, OCIMediaType.modelPackWeightTarGzip),
            (docPaths, OCIMediaType.modelPackDocTar, OCIMediaType.modelPackDocTar),
        ]
        let (layers, diffIds) = try packLayerSpecs(root: root, specs: specs, compress: compress)
        let mpConfig = buildModelPackConfig(root: root, ref: ref, diffIds: diffIds)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let configData = try encoder.encode(mpConfig)
        let configDigest = ContainerArchiveCompression.sha256Digest(of: configData)
        let configDesc = OCIDescriptor(mediaType: OCIMediaType.modelPackConfig, digest: configDigest, size: Int64(configData.count))
        let manifest = OCIManifest(
            config: configDesc, layers: layers.map(\.descriptor),
            mediaType: OCIMediaType.ociImageManifest, artifactType: OCIMediaType.modelPackConfig,
            annotations: ["org.opencontainers.image.ref.name": ref.canonical, "io.basalt.modelpack.format": "mlx"]
        )
        let manifestData = try encoder.encode(manifest)
        return ModelPackBundle(
            manifest: manifest, manifestData: manifestData,
            manifestDigest: ContainerArchiveCompression.sha256Digest(of: manifestData),
            configBlob: ModelPackBundle.PackedBlob(descriptor: configDesc, data: configData, diffId: nil),
            layerBlobs: layers, modelPackConfig: mpConfig
        )
    }

    private static func partitionModelPackFiles(_ files: [HuggingFaceHub.PublishableFile]) -> ([String], [String], [String]) {
        var configPaths: [String] = []
        var weightPaths: [String] = []
        var docPaths: [String] = []
        for file in files {
            let lower = file.relativePath.lowercased()
            if lower.hasSuffix(".safetensors") || lower.hasSuffix(".gguf") || lower.hasSuffix(".bin") {
                weightPaths.append(file.relativePath)
            } else if lower.hasSuffix(".md") || lower.hasPrefix("license") || lower.hasSuffix(".spdx.json") {
                docPaths.append(file.relativePath)
            } else {
                configPaths.append(file.relativePath)
            }
        }
        return (configPaths, weightPaths, docPaths)
    }

    private static func packLayerSpecs(
        root: URL,
        specs: [(paths: [String], uncompressedType: String, compressedType: String)],
        compress: Bool
    ) throws -> ([ModelPackBundle.PackedBlob], [String]) {
        var layers: [ModelPackBundle.PackedBlob] = []
        var diffIds: [String] = []
        for spec in specs where !spec.paths.isEmpty {
            let allowCompress = compress && spec.compressedType != spec.uncompressedType
            let packed = try ContainerArchive.packDirectory(at: root, paths: spec.paths, compress: allowCompress)
            let mediaType = allowCompress ? spec.compressedType : spec.uncompressedType
            var desc = OCIDescriptor(mediaType: mediaType, digest: packed.blobDigest, size: packed.wireSize)
            desc.annotations = ["org.opencontainers.image.title": spec.paths.count == 1 ? spec.paths[0] : "layer-\(layers.count)"]
            diffIds.append(packed.diffId)
            layers.append(ModelPackBundle.PackedBlob(descriptor: desc, data: packed.wireData, diffId: packed.diffId))
        }
        return (layers, diffIds)
    }

    private static func packGenericOCIArtifact(
        root: URL,
        files: [HuggingFaceHub.PublishableFile],
        compress: Bool
    ) throws -> ModelPackBundle {
        let paths = files.map(\.relativePath)
        let packed = try ContainerArchive.packDirectory(at: root, paths: paths, compress: compress)
        let layerType = compress ? OCIMediaType.ociLayerTarGzip : OCIMediaType.ociLayerTar
        let layerDesc = OCIDescriptor(mediaType: layerType, digest: packed.blobDigest, size: packed.wireSize)
        let config = OCIImageConfig(
            architecture: OCIPlatform.currentHost.architecture,
            os: OCIPlatform.currentHost.os,
            rootfs: OCIRootFS(diffIds: [packed.diffId]),
            config: nil
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let configData = try encoder.encode(config)
        let configDigest = ContainerArchiveCompression.sha256Digest(of: configData)
        let configDesc = OCIDescriptor(mediaType: OCIMediaType.ociImageConfig, digest: configDigest, size: Int64(configData.count))
        let manifest = OCIManifest(config: configDesc, layers: [layerDesc], mediaType: OCIMediaType.ociImageManifest)
        let manifestData = try encoder.encode(manifest)
        let manifestDigest = ContainerArchiveCompression.sha256Digest(of: manifestData)
        return ModelPackBundle(
            manifest: manifest, manifestData: manifestData, manifestDigest: manifestDigest,
            configBlob: ModelPackBundle.PackedBlob(descriptor: configDesc, data: configData, diffId: nil),
            layerBlobs: [ModelPackBundle.PackedBlob(descriptor: layerDesc, data: packed.wireData, diffId: packed.diffId)],
            modelPackConfig: nil
        )
    }

    private static func isAdapterOnly(root: URL, paths: [String]) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: root.appendingPathComponent("adapter_config.json").path)
            && !paths.contains("config.json")
    }

    private static func buildModelPackConfig(root: URL, ref: ContainerImageRef, diffIds: [String]) -> OCIModelPackConfig {
        let cfg = ModelCache.config(at: root) ?? [:]
        let arch = (cfg["model_type"] as? String) ?? (cfg["architectures"] as? [String])?.first
        let quant = (cfg["quantization"] as? [String: Any])?["bits"].map { "\($0)bit" }
        let descriptor = OCIModelPackDescriptor(
            name: ref.repository,
            createdAt: ISO8601DateFormatter().string(from: Date()),
            family: arch,
            version: ref.tag ?? "latest"
        )
        let metadata = OCIModelPackMetadata(
            architecture: arch,
            format: "mlx",
            quantization: quant,
            capabilities: ["chat", "mlx"]
        )
        return OCIModelPackConfig(descriptor: descriptor, modelfs: OCIModelPackFilesystem(diffIds: diffIds), config: metadata)
    }
}
