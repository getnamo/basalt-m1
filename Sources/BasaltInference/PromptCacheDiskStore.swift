import Foundation
import CryptoKit
import MLX
import MLXLMCommon
import BasaltCore

struct PromptCacheDiskEntry: Sendable, Equatable {
    let name: String
    let fingerprint: String
    let namespace: String
    let tokens: [Int]
    let servesAnyPrefix: Bool
    let bytes: Int64

    func usableTokens(for prompt: [Int]) -> Int {
        guard servesAnyPrefix else { return prompt.starts(with: tokens) ? tokens.count : 0 }
        return zip(tokens, prompt).prefix { $0 == $1 }.count
    }
}

enum PromptCacheDiskError: Error, CustomStringConvertible {
    case unusable(String)

    var description: String {
        switch self {
        case .unusable(let reason): reason
        }
    }
}

public struct PromptCacheDiskStore: Sendable {
    static let formatVersion = 2
    static let fileExtension = "safetensors"
    static let temporaryPrefix = ".tmp-"
    static let lockName = ".lock"
    static let modelDescriptionFiles = [
        "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "chat_template.json",
        "generation_config.json", "special_tokens_map.json", "edit.json",
    ]

    public static var defaultDirectory: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt/prompt-cache")
    }

    public let directory: URL
    public let byteQuota: Int64
    public let retentionDays: Int
    private var headers: [String: (bytes: Int64, entry: PromptCacheDiskEntry?)] = [:]
    private let logger = BasaltLogger(module: "PromptCacheDisk")

    public init(directory: URL = Self.defaultDirectory, byteQuota: Int64, retentionDays: Int) {
        self.directory = directory
        self.byteQuota = byteQuota
        self.retentionDays = retentionDays
    }

    static let sampledWeightBytes = 1 << 20
    var assumedWriteBytesPerSecond: Double = 1e9

    func url(_ name: String) -> URL {
        directory.appendingPathComponent(name)
    }
}

extension PromptCacheDiskStore {
    public static func fingerprint(modelDirectory: URL) -> String {
        var fingerprint = PromptCacheFingerprint(version: HealthResponse.version)
        let files = (try? FileManager.default.contentsOfDirectory(at: modelDirectory, includingPropertiesForKeys: nil)) ?? []
        for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let name = file.lastPathComponent
            let resolved = file.resolvingSymlinksInPath()
            switch PromptCacheFingerprint.Input(name: name, pathExtension: file.pathExtension) {
            case .weights:
                fingerprint.addWeights(name, identity: weightIdentity(file, resolved: resolved))
            case .description:
                if let contents = try? Data(contentsOf: resolved) { fingerprint.addDescription(name, contents: contents) }
            case .ignored:
                break
            }
        }
        return fingerprint.finalize()
    }

    static func weightIdentity(_ file: URL, resolved: URL) -> String {
        let resolvedURL = resolved.resolvingSymlinksInPath()
        let attributes = (try? FileManager.default.attributesOfItem(atPath: resolvedURL.path)) ?? [:]
        let size = (attributes[.size] as? Int) ?? -1
        if resolvedURL != file, resolvedURL.deletingLastPathComponent().lastPathComponent == "blobs" {
            return "blob \(resolvedURL.lastPathComponent) \(size)"
        }
        let modified = (attributes[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let inode = (attributes[.systemFileNumber] as? Int) ?? 0
        return "file \(size) \(modified) \(inode) \(sampledContentHash(resolvedURL, size: size))"
    }

    static func sampledContentHash(_ file: URL, size: Int) -> String {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return "unreadable" }
        defer { try? handle.close() }
        var hasher = SHA256()
        hasher.update(data: (try? handle.read(upToCount: sampledWeightBytes)) ?? Data())
        if size > sampledWeightBytes, (try? handle.seek(toOffset: UInt64(max(sampledWeightBytes, size - sampledWeightBytes)))) != nil {
            hasher.update(data: (try? handle.read(upToCount: sampledWeightBytes)) ?? Data())
        }
        return hex(hasher.finalize())
    }
}

extension PromptCacheDiskStore {
    func prepareDirectory() throws {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory) {
            let contents = isDirectory.boolValue ? try FileManager.default.contentsOfDirectory(atPath: directory.path) : []
            guard isDirectory.boolValue, contents.isEmpty || contents.contains(Self.lockName) else {
                throw PromptCacheDiskError.unusable(
                    "\(directory.path) already holds other files and is not a basalt prompt-cache directory; point --prompt-cache-dir at a new or empty directory")
            }
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        let marker = open(url(Self.lockName).path, O_CREAT | O_WRONLY | O_CLOEXEC, 0o600)
        guard marker >= 0 else { throw PromptCacheDiskError.unusable("cannot create \(url(Self.lockName).path): errno \(errno)") }
        close(marker)
    }

    private struct FlockFile: ~Copyable {
        let descriptor: Int32

        init(path: String) throws(PromptCacheDiskError) {
            let fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw PromptCacheDiskError.unusable("cannot open \(path): errno \(errno)") }
            guard flock(fd, LOCK_EX) == 0 else {
                close(fd)
                throw PromptCacheDiskError.unusable("cannot lock \(path): errno \(errno)")
            }
            self.descriptor = fd
        }

        deinit {
            flock(descriptor, LOCK_UN)
            close(descriptor)
        }
    }

    func withExclusiveLock<T>(_ body: () throws -> T) throws -> T {
        try prepareDirectory()
        let lock = try FlockFile(path: url(Self.lockName).path)
        let result = try body()
        _ = consume lock
        return result
    }

    func storedFiles() -> [PromptCacheDiskSelection.StoredFile] {
        let keys: [URLResourceKey] = [.fileSizeKey, .contentModificationDateKey, .isRegularFileKey]
        let urls = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys)) ?? []
        return urls.compactMap { url in
            let name = url.lastPathComponent
            guard Self.isStoreFileName(name), let values = try? url.resourceValues(forKeys: Set(keys)), values.isRegularFile == true
            else { return nil }
            return PromptCacheDiskSelection.StoredFile(name: name, bytes: Int64(values.fileSize ?? 0), modified: values.contentModificationDate ?? .distantPast)
        }
    }

    func temporaryFiles() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.lastPathComponent.hasPrefix(Self.temporaryPrefix) }
    }

    static func isReadable(_ file: URL) -> Bool {
        let descriptor = open(file.path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else { return false }
        close(descriptor)
        return true
    }

    static func flushToDisk(_ file: URL) throws {
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.synchronize()
    }
}

extension PromptCacheDiskStore {
    mutating func entries() -> [PromptCacheDiskEntry] {
        let files = storedFiles()
        headers = headers.filter { cached in files.contains { $0.name == cached.key && $0.bytes == cached.value.bytes } }
        return files.compactMap { file in
            if let cached = headers[file.name] { return cached.entry }
            guard Self.isReadable(url(file.name)) else { return nil }
            let entry = readEntry(file)
            headers[file.name] = (file.bytes, entry)
            return entry
        }
    }

    private func readEntry(_ file: PromptCacheDiskSelection.StoredFile) -> PromptCacheDiskEntry? {
        let parsed = ModelInspector.readSafetensors(at: url(file.name), fileSize: file.bytes)
            .mapError { PromptCacheDiskError.unusable($0.message) }
            .flatMap { PromptCacheDiskManifest.decode(header: $0.metadata, name: file.name, bytes: file.bytes) }
        switch parsed {
        case .success(let entry):
            return entry
        case .failure(let problem):
            logger.warn("Removing unreadable prompt-cache file \(file.name): \(problem)")
            try? FileManager.default.removeItem(at: url(file.name))
            return nil
        }
    }

    mutating func longestPrefix(
        fingerprint: String, namespace: String, of prompt: [Int], longerThan stored: Int, maxBytes: ByteCount
    ) -> (entry: PromptCacheDiskEntry, usable: Int)? {
        PromptCacheDiskSelection.longestPrefix(
            in: entries(), fingerprint: fingerprint, namespace: namespace, of: prompt, longerThan: stored, maxBytes: maxBytes)
    }

    func load(_ entry: PromptCacheDiskEntry, layout: [String]) throws -> PromptCache {
        let snapshot = try loadPromptCacheSnapshot(url: url(entry.name))
        guard PromptCacheDiskManifest.matches(snapshot: snapshot.metadata, entry) else {
            throw PromptCacheDiskError.unusable("metadata changed after the header was read")
        }
        let found = snapshot.cache.map(Self.layoutName)
        guard found == layout else {
            throw PromptCacheDiskError.unusable("layer layout \(found) does not match the model's \(layout)")
        }
        for case let recurrent as ArraysCache in snapshot.cache {
            recurrent.offset = entry.tokens.count
        }
        let cache = PromptCache(snapshot.cache)
        cache.state = snapshot.state
        try checkedEval(cache.layers.flatMap { $0.innerState() }.map { $0 as Any })
        guard cache.tokenCount >= entry.tokens.count, cache.isSharable || cache.isSnapshot(of: entry.tokens.count) else {
            throw PromptCacheDiskError.unusable("holds \(cache.tokenCount) tokens in a layout the prompt cache cannot lease for \(entry.tokens.count)")
        }
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url(entry.name).path)
        return cache
    }

    static func layoutName(_ layer: KVCache) -> String {
        String(describing: type(of: layer))
    }

    @discardableResult
    mutating func discardIfBroken(_ entry: PromptCacheDiskEntry, after error: any Error) -> Bool {
        let file = url(entry.name)
        guard Self.isReadable(file) else { return false }
        let resolvedFile = file.resolvingSymlinksInPath()
        let size = Int64((try? FileManager.default.attributesOfItem(atPath: resolvedFile.path)[.size] as? Int) ?? 0)
        let intact = (try? ModelInspector.readSafetensors(at: file, fileSize: size).get()) != nil
        guard !intact || !Self.isTransient(error) else { return false }
        discard(entry)
        return true
    }

    mutating func discard(_ entry: PromptCacheDiskEntry) {
        try? FileManager.default.removeItem(at: url(entry.name))
        headers[entry.name] = nil
    }

    static func estimatedBytes(of cache: PromptCache, tokens: Int) -> Int64 {
        (cache.byteCount + ByteCount(tokens * 8 + cache.layers.count * 512 + (64 << 10))).rawValue
    }

    func has(fingerprint: String, namespace: String, tokens: [Int]) -> Bool {
        FileManager.default.fileExists(atPath: url(Self.fileName(fingerprint: fingerprint, namespace: namespace, tokens: tokens)).path)
    }
}

extension PromptCacheDiskStore {
    private static func isUnpersistableLayer(_ layer: KVCache) -> Bool {
        layer is KEqVRowKVCache
            || layer is QuantizedKEqVRowKVCache
            || layer is Inkling2WindowKVCache
            || layer is RWKV7LayerCache
            || layer is XLSTMLayerCache
            || layer is FastWeightLayerCache
            || layer is AliceAIKDACache
            || layer is Qwen4GDNCache
            || layer is Qwen4QSACache
            || layer is MirageKVCache
            || layer is MirageEngramCache
            || layer is PHOTONLevelCache
    }

    @discardableResult
    mutating func store(
        fingerprint: String, model: String, namespace: String, tokens: [Int], cache: PromptCache, keeping kept: Set<String> = []
    ) -> String? {
        guard !cache.layers.contains(where: Self.isUnpersistableLayer) else { return nil }
        let name = Self.fileName(fingerprint: fingerprint, namespace: namespace, tokens: tokens)
        let final = url(name)
        if FileManager.default.fileExists(atPath: final.path) {
            try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: final.path)
            return name
        }
        let estimate = Self.estimatedBytes(of: cache, tokens: tokens.count)
        guard estimate <= byteQuota else {
            logger.info("Not persisting \(tokens.count) prompt tokens: \(estimate >> 20) MB exceeds --prompt-cache-disk-mb \(byteQuota >> 20)")
            return nil
        }
        let temporary = url(Self.temporaryPrefix + UUID().uuidString + "." + Self.fileExtension)
        do {
            return try withExclusiveLock {
                guard makeRoom(for: estimate, keeping: kept.union([name])) else {
                    logger.info("Not persisting \(tokens.count) prompt tokens: the hotter files already fill --prompt-cache-disk-mb")
                    return nil
                }
                defer { try? FileManager.default.removeItem(at: temporary) }
                try savePromptCache(
                    url: temporary, cache: FusedPrefillD512KVCache.unwrapping(cache.layers),
                    metadata: PromptCacheDiskManifest.encode(
                        fingerprint: fingerprint, model: model, namespace: namespace, tokens: tokens, servesAnyPrefix: cache.isSharable),
                    state: cache.state)
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: temporary.path)
                try Self.flushToDisk(temporary)
                let resolvedTemporary = temporary.resolvingSymlinksInPath()
                let written = Int64((try FileManager.default.attributesOfItem(atPath: resolvedTemporary.path)[.size] as? Int) ?? 0)
                guard written <= estimate || makeRoom(for: written, keeping: kept.union([name])) else {
                    logger.info("Not persisting \(tokens.count) prompt tokens: \(written >> 20) MB on disk does not fit --prompt-cache-disk-mb")
                    return nil
                }
                guard rename(temporary.path, final.path) == 0 else {
                    throw PromptCacheDiskError.unusable("rename failed: errno \(errno)")
                }
                if cache.isSharable {
                    removeSuperseded(by: tokens, fingerprint: fingerprint, namespace: namespace, keeping: kept.union([name]))
                }
                return name
            }
        } catch {
            logger.warn("Could not persist \(tokens.count) prompt tokens to \(directory.path): \(error)")
            return nil
        }
    }

    private mutating func removeSuperseded(by tokens: [Int], fingerprint: String, namespace: String, keeping kept: Set<String>) {
        let superseded = PromptCacheDiskSelection.superseded(
            by: tokens, in: entries(), fingerprint: fingerprint, namespace: namespace, keeping: kept)
        for older in superseded {
            discard(older)
        }
    }

    private func makeRoom(for bytes: Int64, keeping kept: Set<String>) -> Bool {
        let room = PromptCacheDiskSelection.room(for: bytes, in: storedFiles(), quota: byteQuota, keeping: kept)
        guard room.fits else { return false }
        for victim in room.evict {
            try? FileManager.default.removeItem(at: url(victim.name))
        }
        return true
    }

    @discardableResult
    public func prune(now: Date = Date()) throws -> (files: Int, bytes: Int64) {
        try withExclusiveLock {
            var removed = 0
            var freed: Int64 = 0
            for temporary in temporaryFiles() {
                let size = (try? temporary.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                if (try? FileManager.default.removeItem(at: temporary)) != nil {
                    removed += 1
                    freed += Int64(size)
                }
            }
            for oldest in PromptCacheDiskSelection.expired(storedFiles(), now: now, retentionDays: retentionDays, quota: byteQuota) {
                if (try? FileManager.default.removeItem(at: url(oldest.name))) != nil {
                    removed += 1
                    freed += oldest.bytes
                }
            }
            return (removed, freed)
        }
    }
}
