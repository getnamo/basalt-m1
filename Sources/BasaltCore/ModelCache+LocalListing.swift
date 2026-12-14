import Foundation

public struct LocalCachedModel: Sendable, Codable, Equatable {
    public let id: String
    public let sizeBytes: Int64
    public let sizeHuman: String
    public let modifiedAt: Date?
    public let path: String

    enum CodingKeys: String, CodingKey {
        case id
        case sizeBytes = "size_bytes"
        case sizeHuman = "size_human"
        case modifiedAt = "modified_at"
        case path
    }

    public init(
        id: String,
        sizeBytes: Int64,
        sizeHuman: String,
        modifiedAt: Date?,
        path: String
    ) {
        self.id = id
        self.sizeBytes = sizeBytes
        self.sizeHuman = sizeHuman
        self.modifiedAt = modifiedAt
        self.path = path
    }
}

extension ModelCache {
    public static func directorySize(at url: URL) -> Int64 {
        directoryStats(at: url).sizeBytes
    }

    public static func localModels(
        in root: URL = ModelCache.root,
        search: String? = nil
    ) -> [LocalCachedModel] {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: root.path) else {
            return []
        }
        let needle = search?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return entries
            .filter { $0.hasPrefix("models--") }
            .compactMap { dir -> LocalCachedModel? in
                let repoId = canonicalRepoId(from: dir)
                if !needle.isEmpty, repoId.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive]) == nil {
                    return nil
                }
                let modelURL = root.appendingPathComponent(dir)
                let stats = directoryStats(at: modelURL)
                let sizeHuman = ByteCountFormatter.string(fromByteCount: stats.sizeBytes, countStyle: .file)
                return LocalCachedModel(
                    id: repoId,
                    sizeBytes: stats.sizeBytes,
                    sizeHuman: sizeHuman,
                    modifiedAt: stats.modifiedAt,
                    path: modelURL.path
                )
            }
            .sorted { $0.id < $1.id }
    }

    private static func directoryStats(at url: URL) -> (sizeBytes: Int64, modifiedAt: Date?) {
        var latestDate = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
            options: []
        ) else {
            return (0, latestDate)
        }
        var visitedTargets = Set<String>()
        var totalBytes: Int64 = 0
        for case let entry as URL in enumerator {
            let target = entry.resolvingSymlinksInPath().standardizedFileURL
            guard let values = try? target.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]) else {
                continue
            }
            if let modified = values.contentModificationDate, latestDate.map({ modified > $0 }) ?? true {
                latestDate = modified
            }
            guard values.isRegularFile == true, visitedTargets.insert(target.path).inserted else {
                continue
            }
            if let size = values.fileSize {
                totalBytes += Int64(size)
            }
        }
        return (totalBytes, latestDate)
    }
}
