import Darwin
import Foundation

public struct BoundedFallbackBounds: Sendable, Codable, Equatable {
    public var minPerLayerBitwidth: Double
    public var maxTieredKVCompressionTier: Int
    public var allowKernelSubstitution: Bool

    public init(
        minPerLayerBitwidth: Double,
        maxTieredKVCompressionTier: Int,
        allowKernelSubstitution: Bool
    ) {
        self.minPerLayerBitwidth = minPerLayerBitwidth
        self.maxTieredKVCompressionTier = maxTieredKVCompressionTier
        self.allowKernelSubstitution = allowKernelSubstitution
    }

    public func validate(path: String) throws(LockViolationError) {
        guard minPerLayerBitwidth.isFinite, minPerLayerBitwidth > 0, minPerLayerBitwidth <= 32 else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "bounded fallback minPerLayerBitwidth must be finite in (0, 32]"))
        }
        guard (0...2).contains(maxTieredKVCompressionTier) else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "bounded fallback maxTieredKVCompressionTier must be in 0...2"))
        }
    }
}

public enum LockfileMismatchPolicy: Sendable, Equatable, Codable {
    case strictFail
    case boundedFallback(BoundedFallbackBounds)

    private enum CodingKeys: String, CodingKey { case mode, bounds }
    private enum ModeTag: String, Codable {
        case strictFail = "strict-fail"
        case boundedFallback = "bounded-fallback"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        switch try container.decode(ModeTag.self, forKey: .mode) {
        case .strictFail: self = .strictFail
        case .boundedFallback: self = .boundedFallback(try container.decode(BoundedFallbackBounds.self, forKey: .bounds))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .strictFail:
            try container.encode(ModeTag.strictFail, forKey: .mode)
        case .boundedFallback(let bounds):
            try container.encode(ModeTag.boundedFallback, forKey: .mode)
            try container.encode(bounds, forKey: .bounds)
        }
    }
}

public struct LockedShardDigest: Sendable, Codable, Equatable {
    public var shardID: String
    public var headerSHA256: String
    public var payloadSHA256: String
    public var byteSize: Int64

    public init(shardID: String, headerSHA256: String, payloadSHA256: String, byteSize: Int64) {
        (self.shardID, self.headerSHA256, self.payloadSHA256, self.byteSize) = (shardID, headerSHA256, payloadSHA256, byteSize)
    }
}

public struct LockedPlanExpectation: Sendable, Codable, Equatable {
    public var manifestSHA256: String
    public var minAvailableUMABytes: Int64
    public var requiredKernels: [String]
    public var perLayerMinBitwidth: [String: Double]
    public var maxTieredKVTier: Int

    public init(
        manifestSHA256: String,
        minAvailableUMABytes: Int64,
        requiredKernels: [String],
        perLayerMinBitwidth: [String: Double],
        maxTieredKVTier: Int
    ) {
        self.manifestSHA256 = manifestSHA256
        self.minAvailableUMABytes = minAvailableUMABytes
        self.requiredKernels = requiredKernels.sorted()
        self.perLayerMinBitwidth = perLayerMinBitwidth
        self.maxTieredKVTier = maxTieredKVTier
    }
}

public struct BasaltLockfile: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = "1.0.0"
    public static let defaultFileName = "basalt.lock.json"
    public static let maxFileBytes = 4 * 1024 * 1024

    public var schemaVersion: String
    public var modelID: String
    public var policy: LockfileMismatchPolicy
    public var shards: [LockedShardDigest]
    public var expectation: LockedPlanExpectation
    public var createdAtISO8601: String

    public init(
        schemaVersion: String = BasaltLockfile.currentSchemaVersion,
        modelID: String,
        policy: LockfileMismatchPolicy,
        shards: [LockedShardDigest],
        expectation: LockedPlanExpectation,
        createdAtISO8601: String
    ) {
        self.schemaVersion = schemaVersion
        self.modelID = modelID
        self.policy = policy
        self.shards = shards.sorted { $0.shardID < $1.shardID }
        self.expectation = expectation
        self.createdAtISO8601 = createdAtISO8601
    }

    public func canonicalJSONData() throws(LockViolationError) -> Data {
        try validate()
        do { return try CanonicalManifestDigest.canonicalJSONData(self) }
        catch { throw LockViolationError(.corruptLockfile(path: Self.defaultFileName, reason: error.localizedDescription)) }
    }

    public func canonicalSHA256Hex() throws(LockViolationError) -> String {
        try validate()
        do { return try CanonicalManifestDigest.sha256Hex(of: self) }
        catch { throw LockViolationError(.corruptLockfile(path: Self.defaultFileName, reason: error.localizedDescription)) }
    }

    public func validate(path: String = BasaltLockfile.defaultFileName) throws(LockViolationError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "unsupported schemaVersion '\(schemaVersion)'"))
        }
        guard !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !createdAtISO8601.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "modelID and createdAtISO8601 must be non-empty"))
        }
        guard Self.isValidSHA256Hex(expectation.manifestSHA256) else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "manifestSHA256 must be 64 lowercase hex characters"))
        }
        guard expectation.minAvailableUMABytes >= 0, (0...2).contains(expectation.maxTieredKVTier) else {
            throw LockViolationError(.corruptLockfile(path: path, reason: "invalid minAvailableUMABytes or maxTieredKVTier"))
        }
        for (layer, bits) in expectation.perLayerMinBitwidth {
            guard !layer.isEmpty, bits.isFinite, bits > 0, bits <= 32 else {
                throw LockViolationError(.corruptLockfile(path: path, reason: "invalid perLayerMinBitwidth for '\(layer)'"))
            }
        }
        if case .boundedFallback(let bounds) = policy { try bounds.validate(path: path) }
        try validateShards(path: path)
    }

    private func validateShards(path: String) throws(LockViolationError) {
        var seen = Set<String>()
        for shard in shards {
            guard ModelFitAnalyzer.isSafeShardName(shard.shardID), !shard.shardID.contains("\\"), !shard.shardID.contains("\0") else {
                throw LockViolationError(.corruptLockfile(path: path, reason: "unsafe shardID '\(shard.shardID)'"))
            }
            guard seen.insert(shard.shardID).inserted, shard.byteSize >= 0 else {
                throw LockViolationError(.corruptLockfile(path: path, reason: "duplicate or negative-size shard '\(shard.shardID)'"))
            }
            guard Self.isValidSHA256Hex(shard.headerSHA256), Self.isValidSHA256Hex(shard.payloadSHA256) else {
                throw LockViolationError(.corruptLockfile(path: path, reason: "invalid SHA-256 hex digest for '\(shard.shardID)'"))
            }
        }
    }

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        value.count == 64 && value.utf8.allSatisfy { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) }
    }
}

public struct ObservedShardDigest: Sendable, Codable, Equatable {
    public var shardID: String
    public var headerSHA256: String
    public var payloadSHA256: String?
    public var byteSize: Int64

    public init(shardID: String, headerSHA256: String, payloadSHA256: String? = nil, byteSize: Int64) {
        (self.shardID, self.headerSHA256, self.payloadSHA256, self.byteSize) = (shardID, headerSHA256, payloadSHA256, byteSize)
    }
}

public struct ObservedRuntimePlan: Sendable, Codable, Equatable {
    public var manifestSHA256: String
    public var availableUMABytes: Int64
    public var activeKernels: [String]
    public var perLayerBitwidth: [String: Double]
    public var tieredKVTier: Int
    public var shards: [ObservedShardDigest]

    public init(
        manifestSHA256: String,
        availableUMABytes: Int64,
        activeKernels: [String],
        perLayerBitwidth: [String: Double],
        tieredKVTier: Int,
        shards: [ObservedShardDigest]
    ) {
        self.manifestSHA256 = manifestSHA256
        self.availableUMABytes = availableUMABytes
        self.activeKernels = activeKernels
        self.perLayerBitwidth = perLayerBitwidth
        self.tieredKVTier = tieredKVTier
        self.shards = shards
    }
}

public enum LockViolationReason: Sendable, Equatable, Codable {
    case shardMissing(shardID: String)
    case shardUnexpected(shardID: String)
    case shardSizeMismatch(shardID: String, expected: Int64, actual: Int64)
    case shardHeaderDigestMismatch(shardID: String, expected: String, actual: String)
    case shardPayloadDigestMismatch(shardID: String, expected: String, actual: String)
    case manifestHashMismatch(expected: String, actual: String)
    case unapprovedKernelSubstitution(expected: [String], actual: [String])
    case perLayerPrecisionDrop(layer: String, expectedMinBits: Double, actualBits: Double)
    case tieredKVTierExceeded(maxAllowedTier: Int, actualTier: Int)
    case umaFloorViolation(minRequiredBytes: Int64, actualAvailableBytes: Int64)
    case unsafeLockfilePath(path: String, reason: String)
    case corruptLockfile(path: String, reason: String)
}

public struct LockViolationError: Error, Sendable, Equatable, LocalizedError {
    public let reason: LockViolationReason

    public init(_ reason: LockViolationReason) {
        self.reason = reason
    }

    public var errorDescription: String? {
        switch reason {
        case .shardMissing(let id): "Locked shard '\(id)' is missing"
        case .shardUnexpected(let id): "Unexpected shard '\(id)' not recorded in lockfile"
        case .shardSizeMismatch(let id, let expected, let actual): "Shard '\(id)' byte size \(actual) does not match locked \(expected)"
        case .shardHeaderDigestMismatch(let id, let expected, let actual): "Shard '\(id)' header SHA-256 \(actual) does not match locked \(expected)"
        case .shardPayloadDigestMismatch(let id, let expected, let actual): "Shard '\(id)' payload SHA-256 \(actual) does not match locked \(expected)"
        case .manifestHashMismatch(let expected, let actual): "Runtime plan manifest SHA-256 \(actual) does not match locked \(expected)"
        case .unapprovedKernelSubstitution(let expected, let actual): "Unapproved kernel substitution: expected \(expected), observed \(actual)"
        case .perLayerPrecisionDrop(let layer, let minBits, let actualBits): "Layer '\(layer)' bitwidth \(actualBits) drops below minimum \(minBits)"
        case .tieredKVTierExceeded(let maxTier, let actualTier): "TieredKV tier \(actualTier) exceeds maximum allowed tier \(maxTier)"
        case .umaFloorViolation(let minBytes, let actualBytes): "Available UMA \(actualBytes) bytes is below locked floor \(minBytes) bytes"
        case .unsafeLockfilePath(let path, let detail): "Unsafe lockfile or shard path '\(path)': \(detail)"
        case .corruptLockfile(let path, let detail): "Corrupt lockfile '\(path)': \(detail)"
        }
    }

    public var asBasaltError: BasaltError {
        let message = errorDescription ?? "Lockfile verification failed"
        switch reason {
        case .shardMissing, .shardUnexpected, .shardSizeMismatch, .shardHeaderDigestMismatch,
             .shardPayloadDigestMismatch, .manifestHashMismatch, .corruptLockfile:
            return .weightsCorrupted(path: BasaltLockfile.defaultFileName, reason: message)
        case .umaFloorViolation(let minBytes, let actualBytes):
            return .outOfMemory(requestedMB: Int(minBytes >> 20), availableMB: Int(max(0, actualBytes) >> 20))
        case .unapprovedKernelSubstitution, .perLayerPrecisionDrop, .tieredKVTierExceeded:
            return .modelConfigurationInvalid(path: BasaltLockfile.defaultFileName, reason: message)
        case .unsafeLockfilePath:
            return .invalidRequestStructure(details: message)
        }
    }
}

public enum BasaltLockfileValidator {
    public static func validate(lockfile: BasaltLockfile, observed: ObservedRuntimePlan) throws(LockViolationError) {
        try lockfile.validate()
        try validateShards(expected: lockfile.shards, observed: observed.shards)
        try validateManifestAndUMA(lockfile: lockfile, observed: observed)
        try validateKernels(policy: lockfile.policy, expected: lockfile.expectation.requiredKernels, actual: observed.activeKernels)
        try validatePrecision(policy: lockfile.policy, expected: lockfile.expectation.perLayerMinBitwidth, actual: observed.perLayerBitwidth)
        try validateTieredKV(policy: lockfile.policy, maxTier: lockfile.expectation.maxTieredKVTier, actualTier: observed.tieredKVTier)
    }

    private static func validateShards(expected: [LockedShardDigest], observed: [ObservedShardDigest]) throws(LockViolationError) {
        var observedMap: [String: ObservedShardDigest] = [:]
        for item in observed {
            guard observedMap[item.shardID] == nil else {
                throw LockViolationError(.corruptLockfile(path: item.shardID, reason: "duplicate observed shardID '\(item.shardID)'"))
            }
            observedMap[item.shardID] = item
        }
        for locked in expected {
            guard let actual = observedMap.removeValue(forKey: locked.shardID) else {
                throw LockViolationError(.shardMissing(shardID: locked.shardID))
            }
            guard actual.byteSize == locked.byteSize else {
                throw LockViolationError(.shardSizeMismatch(shardID: locked.shardID, expected: locked.byteSize, actual: actual.byteSize))
            }
            guard actual.headerSHA256 == locked.headerSHA256 else {
                throw LockViolationError(.shardHeaderDigestMismatch(shardID: locked.shardID, expected: locked.headerSHA256, actual: actual.headerSHA256))
            }
            if let payloadSHA256 = actual.payloadSHA256, payloadSHA256 != locked.payloadSHA256 {
                throw LockViolationError(.shardPayloadDigestMismatch(shardID: locked.shardID, expected: locked.payloadSHA256, actual: payloadSHA256))
            }
        }
        if let extra = observedMap.keys.sorted().first {
            throw LockViolationError(.shardUnexpected(shardID: extra))
        }
    }

    private static func validateManifestAndUMA(lockfile: BasaltLockfile, observed: ObservedRuntimePlan) throws(LockViolationError) {
        guard observed.manifestSHA256 == lockfile.expectation.manifestSHA256 else {
            throw LockViolationError(.manifestHashMismatch(expected: lockfile.expectation.manifestSHA256, actual: observed.manifestSHA256))
        }
        guard observed.availableUMABytes >= lockfile.expectation.minAvailableUMABytes else {
            throw LockViolationError(.umaFloorViolation(minRequiredBytes: lockfile.expectation.minAvailableUMABytes, actualAvailableBytes: observed.availableUMABytes))
        }
    }

    private static func validateKernels(policy: LockfileMismatchPolicy, expected: [String], actual: [String]) throws(LockViolationError) {
        let expectedSet = Set(expected)
        let actualSet = Set(actual)
        if expectedSet == actualSet { return }
        if case .boundedFallback(let bounds) = policy, bounds.allowKernelSubstitution { return }
        throw LockViolationError(.unapprovedKernelSubstitution(expected: expectedSet.sorted(), actual: actualSet.sorted()))
    }

    private static func validatePrecision(
        policy: LockfileMismatchPolicy,
        expected: [String: Double],
        actual: [String: Double]
    ) throws(LockViolationError) {
        for layer in expected.keys.sorted() {
            guard let lockedMin = expected[layer] else { continue }
            let floor = switch policy {
            case .strictFail: lockedMin
            case .boundedFallback(let bounds): min(lockedMin, bounds.minPerLayerBitwidth)
            }
            let observedBits = actual[layer] ?? 0.0
            guard observedBits.isFinite, observedBits >= floor else {
                throw LockViolationError(.perLayerPrecisionDrop(layer: layer, expectedMinBits: floor, actualBits: observedBits))
            }
        }
        if case .boundedFallback(let bounds) = policy {
            for layer in actual.keys.sorted() where expected[layer] == nil {
                let observedBits = actual[layer] ?? 0.0
                guard observedBits.isFinite, observedBits >= bounds.minPerLayerBitwidth else {
                    throw LockViolationError(.perLayerPrecisionDrop(layer: layer, expectedMinBits: bounds.minPerLayerBitwidth, actualBits: observedBits))
                }
            }
        }
    }

    private static func validateTieredKV(policy: LockfileMismatchPolicy, maxTier: Int, actualTier: Int) throws(LockViolationError) {
        let allowedTier = switch policy {
        case .strictFail: maxTier
        case .boundedFallback(let bounds): max(maxTier, bounds.maxTieredKVCompressionTier)
        }
        guard (0...allowedTier).contains(actualTier) else {
            throw LockViolationError(.tieredKVTierExceeded(maxAllowedTier: allowedTier, actualTier: actualTier))
        }
    }
}

public enum BasaltLockfileIO {
    public static func read(
        at url: URL,
        under rootDirectory: URL? = nil,
        maxBytes: Int = BasaltLockfile.maxFileBytes
    ) throws(LockViolationError) -> BasaltLockfile {
        let data = try readRegularFileData(at: url, under: rootDirectory, maxBytes: maxBytes)
        let decoded: BasaltLockfile
        do {
            decoded = try JSONDecoder().decode(BasaltLockfile.self, from: data)
        } catch {
            throw LockViolationError(.corruptLockfile(path: url.path, reason: error.localizedDescription))
        }
        try decoded.validate(path: url.path)
        return decoded
    }

    public static func write(
        _ lockfile: BasaltLockfile,
        to url: URL,
        under rootDirectory: URL? = nil
    ) throws(LockViolationError) {
        try lockfile.validate(path: url.path)
        let data = try lockfile.canonicalJSONData()
        guard data.count <= BasaltLockfile.maxFileBytes else {
            throw LockViolationError(.corruptLockfile(path: url.path, reason: "lockfile exceeds \(BasaltLockfile.maxFileBytes) byte cap"))
        }
        try validateSafeTargetPath(url, under: rootDirectory, allowMissing: true)
        let parentURL = url.deletingLastPathComponent()
        try verifyNoSymlinkAncestors(of: parentURL.path, requireDirectory: true)
        let dirFD = Darwin.open(parentURL.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard dirFD >= 0 else {
            throw LockViolationError(.unsafeLockfilePath(path: parentURL.path, reason: posixMessage(errno)))
        }
        defer { _ = Darwin.close(dirFD) }
        try rejectExistingSymlinkOrNonRegular(at: url.path)
        let fileName = url.lastPathComponent
        guard ModelFitAnalyzer.isSafeShardName(fileName) else {
            throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: "unsafe lockfile filename '\(fileName)'"))
        }
        let tempName = ".\(fileName).tmp.\(UUID().uuidString)"
        let tempFD = Darwin.openat(dirFD, tempName, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard tempFD >= 0 else {
            throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: posixMessage(errno)))
        }
        do {
            try writeAllBytes(fd: tempFD, data: data, path: url.path)
            _ = Darwin.fchmod(tempFD, S_IRUSR | S_IWUSR)
            guard Darwin.fsync(tempFD) == 0 else {
                throw LockViolationError(.corruptLockfile(path: url.path, reason: "fsync failed: \(posixMessage(errno))"))
            }
            _ = Darwin.close(tempFD)
        } catch let error as LockViolationError {
            _ = Darwin.close(tempFD)
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw error
        } catch {
            _ = Darwin.close(tempFD)
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw LockViolationError(.corruptLockfile(path: url.path, reason: error.localizedDescription))
        }
        guard Darwin.renameat(dirFD, tempName, dirFD, fileName) == 0 else {
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: "rename failed: \(posixMessage(errno))"))
        }
        _ = Darwin.fsync(dirFD)
    }

    package static func readRegularFileData(
        at url: URL,
        under rootDirectory: URL? = nil,
        maxBytes: Int
    ) throws(LockViolationError) -> Data {
        let opened = try openRegularFile(at: url, under: rootDirectory)
        defer { _ = Darwin.close(opened.fd) }
        guard opened.fileSize >= 0, opened.fileSize <= Int64(maxBytes) else {
            throw LockViolationError(.corruptLockfile(path: url.path, reason: "file exceeds \(maxBytes) byte cap"))
        }
        let handle = FileHandle(fileDescriptor: opened.fd, closeOnDealloc: false)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw LockViolationError(.corruptLockfile(path: url.path, reason: "file exceeds \(maxBytes) byte cap"))
            }
            return data
        } catch let error as LockViolationError {
            throw error
        } catch {
            throw LockViolationError(.corruptLockfile(path: url.path, reason: error.localizedDescription))
        }
    }

    package static func validateDirectoryNoSymlink(_ directory: URL) throws(LockViolationError) {
        try validatePathSyntax(directory.path)
        var st = stat()
        guard Darwin.lstat(directory.path, &st) == 0 else {
            throw LockViolationError(.unsafeLockfilePath(path: directory.path, reason: posixMessage(errno)))
        }
        guard (st.st_mode & S_IFMT) != S_IFLNK, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw LockViolationError(.unsafeLockfilePath(path: directory.path, reason: "path must be a non-symlink directory"))
        }
        try verifyNoSymlinkAncestors(of: directory.path, requireDirectory: true)
    }

    package static func openRegularFile(
        at url: URL,
        under rootDirectory: URL? = nil
    ) throws(LockViolationError) -> (fd: Int32, fileSize: Int64) {
        try validateSafeTargetPath(url, under: rootDirectory, allowMissing: false)
        try verifyNoSymlinkAncestors(of: url.deletingLastPathComponent().path, requireDirectory: true)
        let fd = Darwin.open(url.path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            let code = errno
            if code == ELOOP || code == ENOTDIR || code == EACCES {
                throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: posixMessage(code)))
            }
            throw LockViolationError(.corruptLockfile(path: url.path, reason: posixMessage(code)))
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: "target must be a regular file"))
        }
        return (fd, Int64(st.st_size))
    }
}

extension BasaltLockfileIO {
    private static func validatePathSyntax(_ rawPath: String) throws(LockViolationError) {
        guard !rawPath.isEmpty, !rawPath.contains("\0") else {
            throw LockViolationError(.unsafeLockfilePath(path: rawPath, reason: "path is empty or contains NUL"))
        }
        if rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") {
            throw LockViolationError(.unsafeLockfilePath(path: rawPath, reason: "path traversal '..' is not permitted"))
        }
    }

    private static func validateSafeTargetPath(
        _ url: URL,
        under rootDirectory: URL?,
        allowMissing: Bool
    ) throws(LockViolationError) {
        try validatePathSyntax(url.path)
        guard let rootDirectory else { return }
        try validateDirectoryNoSymlink(rootDirectory)
        let rootStd = rootDirectory.standardizedFileURL
        let prefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard url.standardizedFileURL.path.hasPrefix(prefix) else {
            throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: "path escapes root directory"))
        }
        var cursor = rootStd
        for component in url.standardizedFileURL.path.dropFirst(prefix.count).split(separator: "/", omittingEmptySubsequences: false) {
            let seg = String(component)
            guard !seg.isEmpty, seg != ".", seg != ".." else {
                throw LockViolationError(.unsafeLockfilePath(path: url.path, reason: "unsafe relative path component"))
            }
            cursor = cursor.appending(component: seg)
            var st = stat()
            if Darwin.lstat(cursor.path, &st) != 0 {
                if allowMissing && errno == ENOENT { return }
                throw LockViolationError(.unsafeLockfilePath(path: cursor.path, reason: posixMessage(errno)))
            }
            guard (st.st_mode & S_IFMT) != S_IFLNK else {
                throw LockViolationError(.unsafeLockfilePath(path: cursor.path, reason: "symbolic links are not permitted"))
            }
        }
    }

    private static func verifyNoSymlinkAncestors(of path: String, requireDirectory: Bool) throws(LockViolationError) {
        let stripped = stripTrailingSlashes(path)
        var st = stat()
        if Darwin.lstat(stripped, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
            throw LockViolationError(.unsafeLockfilePath(path: stripped, reason: "symbolic links are not permitted"))
        }
        let stdPath = canonicalizeMacOSSystemPrefix(stripTrailingSlashes(URL(fileURLWithPath: stripped).standardizedFileURL.path))
        var cursor = ""
        for part in stdPath.split(separator: "/", omittingEmptySubsequences: true) {
            cursor += "/" + part
            var lst = stat()
            if Darwin.lstat(cursor, &lst) == 0 {
                let mode = lst.st_mode & S_IFMT
                if mode == S_IFLNK { throw LockViolationError(.unsafeLockfilePath(path: cursor, reason: "ancestor symbolic link is not permitted")) }
                if requireDirectory && mode != S_IFDIR {
                    throw LockViolationError(.unsafeLockfilePath(path: cursor, reason: "ancestor component is not a directory"))
                }
            } else if errno != ENOENT {
                throw LockViolationError(.unsafeLockfilePath(path: cursor, reason: posixMessage(errno)))
            }
        }
    }

    private static func rejectExistingSymlinkOrNonRegular(at path: String) throws(LockViolationError) {
        var st = stat()
        if Darwin.lstat(path, &st) == 0 {
            let mode = st.st_mode & S_IFMT
            if mode == S_IFLNK { throw LockViolationError(.unsafeLockfilePath(path: path, reason: "symbolic links are not permitted")) }
            if mode != S_IFREG { throw LockViolationError(.unsafeLockfilePath(path: path, reason: "destination is not a regular file")) }
        }
    }

    private static func writeAllBytes(fd: Int32, data: Data, path: String) throws(LockViolationError) {
        var offset = 0
        while offset < data.count {
            var writeErr: Int32?
            let written: Int = data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                let count = Darwin.write(fd, base.advanced(by: offset), data.count - offset)
                if count < 0 { writeErr = errno }
                return count
            }
            if let writeErr {
                if writeErr == EINTR { continue }
                throw LockViolationError(.corruptLockfile(path: path, reason: "write failed: \(posixMessage(writeErr))"))
            }
            offset += written
        }
    }

    private static func stripTrailingSlashes(_ path: String) -> String {
        var out = path
        while out.count > 1 && out.hasSuffix("/") { out.removeLast() }
        return out
    }

    private static func canonicalizeMacOSSystemPrefix(_ path: String) -> String {
        for root in ["/var", "/tmp", "/etc"] where path == root || path.hasPrefix(root + "/") { return "/private" + path }
        return path
    }

    private static func posixMessage(_ code: Int32) -> String {
        code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
    }
}
