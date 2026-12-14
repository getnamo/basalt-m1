import Foundation

public struct ContainerVerifiedManifest: Codable, Sendable, Equatable {
    public var ref: String
    public var digest: String
    public var isModelPack: Bool
    public var fileDigests: [String: String]
    public var diffIds: [String]
    public var verifiedAt: Date

    public init(ref: String, digest: String, isModelPack: Bool, fileDigests: [String: String], diffIds: [String]) {
        self.ref = ref
        self.digest = digest
        self.isModelPack = isModelPack
        self.fileDigests = fileDigests
        self.diffIds = diffIds
        self.verifiedAt = Date()
    }
}

public struct LocalContainerArtifact: Codable, Sendable, Equatable, Identifiable {
    public var id: String { canonicalRef }
    public var canonicalRef: String
    public var digest: String
    public var path: String
    public var sizeBytes: Int64
    public var isModelPack: Bool
    public var verified: Bool

    public init(canonicalRef: String, digest: String, path: String, sizeBytes: Int64, isModelPack: Bool) {
        self.canonicalRef = canonicalRef
        self.digest = digest
        self.path = path
        self.sizeBytes = sizeBytes
        self.isModelPack = isModelPack
        self.verified = true
    }
}

extension ModelCache {
    public static let containerVerifiedFileName = ".verified"

    public static func containerCacheRoot(hubRoot: URL = ModelCache.root) -> URL {
        if hubRoot.lastPathComponent == "hub" {
            return hubRoot.deletingLastPathComponent().appendingPathComponent("basalt-containers")
        }
        return hubRoot.appendingPathComponent("basalt-containers")
    }

    public static func containerSnapshotDir(for ref: ContainerImageRef, hubRoot: URL = ModelCache.root) -> URL {
        containerCacheRoot(hubRoot: hubRoot).appendingPathComponent(ref.cacheKey)
    }

    public static func resolveContainerSnapshot(repoId: String, root containerRoot: URL) -> URL? {
        guard let ref = try? ContainerImageRef.parse(repoId) else { return nil }
        let direct = containerRoot.appendingPathComponent(ref.cacheKey)
        if hasUsableContainerArtifact(at: direct) {
            return direct
        }
        return nil
    }

    public static func hasUsableContainerArtifact(at dir: URL) -> Bool {
        if hasUsableConfig(at: dir) { return true }
        return FileManager.default.fileExists(atPath: dir.appendingPathComponent("adapter_config.json").path)
    }

    public static func writeContainerVerifiedManifest(_ receipt: ContainerVerifiedManifest, to dir: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(receipt)
        try data.write(to: dir.appendingPathComponent(containerVerifiedFileName), options: .atomic)
    }

    public static func readContainerVerifiedManifest(at dir: URL) -> ContainerVerifiedManifest? {
        let url = dir.appendingPathComponent(containerVerifiedFileName)
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(ContainerVerifiedManifest.self, from: data)
    }

    public static func verifyContainerSnapshot(at dir: URL) throws {
        guard let manifest = readContainerVerifiedManifest(at: dir) else {
            throw ContainerRegistryError.verificationRequired(dir.path)
        }
        for (relPath, expectedDigest) in manifest.fileDigests.sorted(by: { $0.key < $1.key }) {
            let comps = try ContainerPathValidator.validateRelativePath(relPath)
            let fileURL = try ContainerPathValidator.resolveDestination(root: dir, components: comps, originalPath: relPath)
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw ContainerRegistryError.verificationRequired("Missing verified file '\(relPath)'")
            }
            let (actual, _) = try ContainerArchiveCompression.sha256Digest(ofFileAt: fileURL)
            guard actual == expectedDigest else {
                throw ContainerRegistryError.digestMismatch(expected: expectedDigest, actual: actual)
            }
        }
    }

    public static func listCachedContainers(hubRoot: URL = ModelCache.root) -> [LocalContainerArtifact] {
        let root = containerCacheRoot(hubRoot: hubRoot)
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) else {
            return []
        }
        var results: [LocalContainerArtifact] = []
        for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard let vals = try? entry.resourceValues(forKeys: [.isDirectoryKey]), vals.isDirectory == true,
                  let manifest = readContainerVerifiedManifest(at: entry) else {
                continue
            }
            let size = directoryByteCount(at: entry)
            results.append(LocalContainerArtifact(
                canonicalRef: manifest.ref,
                digest: manifest.digest,
                path: entry.path,
                sizeBytes: size,
                isModelPack: manifest.isModelPack
            ))
        }
        return results
    }

    private static func directoryByteCount(at dir: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               vals.isRegularFile == true {
                total += Int64(vals.fileSize ?? 0)
            }
        }
        return total
    }
}
