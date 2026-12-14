import Foundation

public struct ContainerTransferProgress: Codable, Sendable, Equatable {
    public var ref: String
    public var layerIndex: Int
    public var totalLayers: Int
    public var bytesDone: Int64
    public var bytesTotal: Int64
    public var transferPath: ContainerTransferPath
}

public struct ContainerPullOutcome: Codable, Sendable, Equatable {
    public var ref: String
    public var digest: String
    public var snapshotURL: URL
    public var isModelPack: Bool
    public var totalSizeBytes: Int64
    public var transferPaths: [ContainerTransferPath]
    public var verified: Bool
}

public struct ContainerPushOutcome: Codable, Sendable, Equatable {
    public var ref: String
    public var digest: String
    public var isModelPack: Bool
    public var totalSizeBytes: Int64
    public var layerCount: Int
}

public enum ContainerTransferService {
    public static func pull(
        client: HFContainerRegistryClient,
        ref: ContainerImageRef,
        destination: URL? = nil,
        options: ContainerTransferOptions = ContainerTransferOptions(),
        backend: ContainerTransferBackend = .live,
        onProgress: (@Sendable (ContainerTransferProgress) -> Void)? = nil
    ) async throws -> ContainerPullOutcome {
        let inspection = try await client.inspect(ref, platform: options.platform)
        let resolved = try await client.resolveManifest(for: ref, platform: options.platform)
        let manifest = resolved.manifest
        let finalDest = destination ?? ModelCache.containerSnapshotDir(for: ref, hubRoot: options.hubRoot)
        let staging = finalDest.deletingLastPathComponent()
            .appendingPathComponent(".\(finalDest.lastPathComponent).tmp-\(UUID().uuidString)")
        let fm = FileManager.default
        try? fm.removeItem(at: staging)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        var pathsUsed: [ContainerTransferPath] = []
        var totalBytes: Int64 = 0
        for (idx, layer) in manifest.layers.enumerated() {
            let context = LayerPullContext(
                client: client, ref: ref, layer: layer, staging: staging, options: options, backend: backend
            )
            let diffId = idx < inspection.diffIds.count ? inspection.diffIds[idx] : nil
            let receipt = try await performLayerDownload(
                context: context, layerState: (idx, manifest.layers.count, diffId), onProgress: onProgress
            )
            pathsUsed.append(receipt.transferPath)
            totalBytes += receipt.sizeBytes
        }
        let receipt = ContainerVerifiedManifest(
            ref: ref.canonical, digest: resolved.digest, isModelPack: manifest.isModelPack,
            fileDigests: try computeFileDigests(in: staging), diffIds: inspection.diffIds
        )
        try ModelCache.writeContainerVerifiedManifest(receipt, to: staging)
        try promoteDirectory(from: staging, to: finalDest)
        return ContainerPullOutcome(
            ref: ref.canonical, digest: resolved.digest, snapshotURL: finalDest,
            isModelPack: manifest.isModelPack, totalSizeBytes: totalBytes,
            transferPaths: pathsUsed, verified: true
        )
    }

    private struct LayerPullContext {
        var client: HFContainerRegistryClient
        var ref: ContainerImageRef
        var layer: OCIDescriptor
        var staging: URL
        var options: ContainerTransferOptions
        var backend: ContainerTransferBackend
    }

    private static func performLayerDownload(
        context: LayerPullContext,
        layerState: (index: Int, totalLayers: Int, diffId: String?),
        onProgress: (@Sendable (ContainerTransferProgress) -> Void)?
    ) async throws -> BlobDownloadReceipt {
        if context.options.requireVerified, !ContainerImageRef.isValidDigest(context.layer.digest) {
            throw ContainerRegistryError.verificationRequired(context.layer.mediaType)
        }
        let layerFile = context.staging.appendingPathComponent(".layer-\(layerState.index).blob")
        let receipt = try await context.client.downloadBlob(
            for: context.ref, descriptor: context.layer, to: layerFile,
            config: HFContainerRegistryClient.BlobDownloadConfig(options: context.options, backend: context.backend)
        ) { done, total in
            onProgress?(ContainerTransferProgress(
                ref: context.ref.canonical, layerIndex: layerState.index + 1, totalLayers: layerState.totalLayers,
                bytesDone: done, bytesTotal: total, transferPath: .ociV2
            ))
        }
        let layerData = try Data(contentsOf: layerFile)
        try? FileManager.default.removeItem(at: layerFile)
        try ContainerArchive.unpack(layerData, to: context.staging, expectedDiffId: layerState.diffId)
        onProgress?(ContainerTransferProgress(
            ref: context.ref.canonical, layerIndex: layerState.index + 1, totalLayers: layerState.totalLayers,
            bytesDone: receipt.sizeBytes, bytesTotal: receipt.sizeBytes, transferPath: receipt.transferPath
        ))
        return receipt
    }

    public static func push(
        client: HFContainerRegistryClient,
        sourceDirectory: URL,
        to ref: ContainerImageRef,
        privateRepo: Bool = false,
        options: ContainerTransferOptions = ContainerTransferOptions(),
        onProgress: (@Sendable (ContainerTransferProgress) -> Void)? = nil
    ) async throws -> ContainerPushOutcome {
        let bundle = try ModelPackPackager.packDirectory(
            sourceDirectory, for: ref, preserveDigests: options.preserveDigests
        )
        if ref.isHuggingFace {
            _ = try? await client.createContainer(for: ref, private: privateRepo)
        }
        try await client.uploadBlob(
            bundle.configBlob.data, digest: bundle.configBlob.descriptor.digest,
            to: ref, chunkSize: options.chunkSizeBytes
        )
        var totalBytes = Int64(bundle.configBlob.data.count)
        for (idx, layer) in bundle.layerBlobs.enumerated() {
            try await client.uploadBlob(
                layer.data, digest: layer.descriptor.digest,
                to: ref, chunkSize: options.chunkSizeBytes
            ) { done, total in
                onProgress?(ContainerTransferProgress(
                    ref: ref.canonical, layerIndex: idx + 1, totalLayers: bundle.layerBlobs.count,
                    bytesDone: done, bytesTotal: total, transferPath: .ociV2
                ))
            }
            totalBytes += Int64(layer.data.count)
        }
        let publishedDigest = try await client.putManifest(
            bundle.manifestData, mediaType: bundle.manifest.mediaType ?? OCIMediaType.ociImageManifest, for: ref
        )
        return ContainerPushOutcome(
            ref: ref.canonical, digest: publishedDigest, isModelPack: bundle.manifest.isModelPack,
            totalSizeBytes: totalBytes, layerCount: bundle.layerBlobs.count
        )
    }

    private static func computeFileDigests(in dir: URL) throws -> [String: String] {
        let fm = FileManager.default
        let paths = (try? fm.subpathsOfDirectory(atPath: dir.path).sorted()) ?? []
        var digests: [String: String] = [:]
        for rel in paths {
            if rel.hasPrefix(".") { continue }
            let url = dir.appendingPathComponent(rel)
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard vals?.isRegularFile == true, vals?.isSymbolicLink != true else { continue }
            let (digest, _) = try ContainerArchiveCompression.sha256Digest(ofFileAt: url)
            digests[rel] = digest
        }
        return digests
    }

    private static func promoteDirectory(from staging: URL, to destination: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: destination.path) {
            try fm.removeItem(at: destination)
        }
        try fm.moveItem(at: staging, to: destination)
    }
}
