import CryptoKit
import Foundation
#if canImport(Xet)
import Xet
#endif

public struct ContainerTransferBackend: Sendable {
    public typealias XetFetchHook = @Sendable (_ xetHash: String, _ refreshURL: URL, _ token: String?, _ destination: URL) async throws -> Void

    private let xetFetch: XetFetchHook?

    public init(xetFetch: XetFetchHook? = nil) {
        self.xetFetch = xetFetch
    }

    public static let live = ContainerTransferBackend(xetFetch: Self.defaultXetFetch)

    public func shouldAttemptXet(
        descriptor: OCIDescriptor,
        headers: [AnyHashable: Any],
        options: ContainerTransferOptions
    ) -> (xetHash: String, refreshURL: URL?)? {
        guard !options.preserveDigests, options.xetMode != .off else { return nil }
        guard !OCIMediaType.isCompressedLayer(descriptor.mediaType) else { return nil }
        guard let xetHash = Self.headerValue("X-Xet-Hash", in: headers), !xetHash.isEmpty else {
            return nil
        }
        let refresh = Self.headerValue("X-Xet-Refresh-Url", in: headers).flatMap(URL.init(string:))
        return (xetHash, refresh)
    }

    public func tryDownloadViaXet(
        xetHash: String,
        refreshURL: URL,
        token: String?,
        descriptor: OCIDescriptor,
        destination: URL
    ) async throws -> Bool {
        guard let xetFetch else { return false }
        let staging = destination.appendingPathExtension("xet-tmp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        try await xetFetch(xetHash, refreshURL, token, staging)
        let (actual, _) = try ContainerArchiveCompression.sha256Digest(ofFileAt: staging)
        guard actual == descriptor.digest else {
            throw ContainerRegistryError.digestMismatch(expected: descriptor.digest, actual: actual)
        }
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.moveItem(at: staging, to: destination)
        return true
    }

    private static let defaultXetFetch: XetFetchHook? = {
        #if canImport(Xet)
        return { xetHash, refreshURL, token, destination in
            _ = try await Xet.withDownloader(refreshURL: refreshURL, hubToken: token) { downloader in
                try await downloader.download(xetHash, to: destination)
            }
        }
        #else
        return nil
        #endif
    }()

    private static func headerValue(_ name: String, in headers: [AnyHashable: Any]) -> String? {
        let lower = name.lowercased()
        for (key, value) in headers {
            if String(describing: key).lowercased() == lower {
                return value as? String
            }
        }
        return nil
    }
}
