import CryptoKit
import Foundation

extension HFContainerRegistryClient {
    public typealias TransferByteProgress = @Sendable (Int64, Int64) -> Void

    public struct BlobDownloadConfig: Sendable {
        public var options: ContainerTransferOptions
        public var backend: ContainerTransferBackend

        public init(options: ContainerTransferOptions = ContainerTransferOptions(), backend: ContainerTransferBackend = .live) {
            self.options = options
            self.backend = backend
        }
    }

    public func fetchBlobData(
        for ref: ContainerImageRef,
        descriptor: OCIDescriptor
    ) async throws -> (data: Data, digest: String, transferPath: ContainerTransferPath) {
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/blobs/\(descriptor.digest)")
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        let (data, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(descriptor.digest)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        let actualDigest = ContainerArchiveCompression.sha256Digest(of: data)
        guard !descriptor.digest.isEmpty else {
            throw ContainerRegistryError.verificationRequired(descriptor.mediaType)
        }
        guard actualDigest == descriptor.digest else {
            throw ContainerRegistryError.digestMismatch(expected: descriptor.digest, actual: actualDigest)
        }
        return (data, actualDigest, .ociV2)
    }

    public func downloadBlob(
        for ref: ContainerImageRef,
        descriptor: OCIDescriptor,
        to destination: URL,
        options: ContainerTransferOptions = ContainerTransferOptions(),
        onProgress: TransferByteProgress? = nil
    ) async throws -> BlobDownloadReceipt {
        try await downloadBlob(
            for: ref, descriptor: descriptor, to: destination,
            config: BlobDownloadConfig(options: options, backend: .live), onProgress: onProgress
        )
    }

    public func downloadBlob(
        for ref: ContainerImageRef,
        descriptor: OCIDescriptor,
        to destination: URL,
        config: BlobDownloadConfig,
        onProgress: TransferByteProgress? = nil
    ) async throws -> BlobDownloadReceipt {
        let (options, backend) = (config.options, config.backend)
        guard ContainerImageRef.isValidDigest(descriptor.digest) else {
            throw ContainerRegistryError.verificationRequired(descriptor.digest)
        }
        let base = try registryBaseURL(for: ref)
        let blobURL = base.appending(path: "v2/\(ref.repository)/blobs/\(descriptor.digest)")
        var headReq = URLRequest(url: blobURL)
        headReq.httpMethod = "HEAD"
        if let (_, headResp, _) = try? await performOCIRequest(headReq, ref: ref, actions: "pull"),
           let xetInfo = backend.shouldAttemptXet(descriptor: descriptor, headers: headResp.allHeaderFields, options: options) {
            let defaultRefresh = hubBaseURL.appending(path: "api/containers/\(ref.repository)/xet-read-token")
            let refreshURL = xetInfo.refreshURL ?? defaultRefresh
            let token = await auth.resolvedToken()
            if (try? await backend.tryDownloadViaXet(
                xetHash: xetInfo.xetHash, refreshURL: refreshURL, token: token, descriptor: descriptor, destination: destination
            )) == true {
                let (_, size) = try ContainerArchiveCompression.sha256Digest(ofFileAt: destination)
                onProgress?(size, size)
                return BlobDownloadReceipt(digest: descriptor.digest, sizeBytes: size, transferPath: .xetCAS, destination: destination)
            }
        }
        let (data, actualDigest, _) = try await fetchBlobData(for: ref, descriptor: descriptor)
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: destination, options: .atomic)
        let byteCount = Int64(data.count)
        onProgress?(byteCount, byteCount)
        return BlobDownloadReceipt(digest: actualDigest, sizeBytes: byteCount, transferPath: .ociV2, destination: destination)
    }
}
