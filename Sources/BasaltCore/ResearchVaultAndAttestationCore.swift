import CryptoKit
import Darwin
import Foundation
import Synchronization

public enum VaultSplit: String, Sendable, Codable, CaseIterable { case train, val, test }

public enum ResearchVaultError: Error, Sendable, Equatable, LocalizedError {
    case invalidConfig(String), pathSecurityViolation(String), valBudgetExhausted(used: Int, limit: Int)
    case testAlreadyUnsealed, corruptWAL(line: Int, reason: String), manifestTampered(String), ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfig(let r): "Invalid research vault configuration: \(r)"
        case .pathSecurityViolation(let r): "Research vault path security violation: \(r)"
        case .valBudgetExhausted(let used, let limit): "Validation budget exhausted (\(used)/\(limit) queries used)"
        case .testAlreadyUnsealed: "Test split already unsealed; single-unseal vault policy forbids second access"
        case .corruptWAL(let line, let r): "Corrupt vault WAL at line \(line): \(r)"
        case .manifestTampered(let r): "Run attestation verification failed: \(r)"
        case .ioFailure(let r): "Research vault I/O failure: \(r)"
        }
    }

    public var asBasaltError: BasaltError {
        switch self {
        case .invalidConfig(let m), .pathSecurityViolation(let m): .invalidRequestStructure(details: m)
        case .valBudgetExhausted: .rateLimitExceeded(retryAfter: nil)
        case .testAlreadyUnsealed: .authenticationFailed(details: errorDescription ?? "test already unsealed")
        case .corruptWAL, .manifestTampered: .weightsCorrupted(path: "research-vault", reason: errorDescription ?? "integrity failure")
        case .ioFailure(let m): .inferenceError(m)
        }
    }
}

public struct SplitPlaneVaultConfig: Sendable, Codable, Equatable {
    public var vaultRoot, workspaceRoot: String
    public var trainFile = "train.jsonl", valFile = "val.jsonl", testFile = "test.jsonl"
    public var maxValQueries: Int
    public var maxArtifactBytes: Int64 = 64 * 1024 * 1024
    public init(vaultRoot: String, workspaceRoot: String, maxValQueries: Int = 10) {
        (self.vaultRoot, self.workspaceRoot, self.maxValQueries) = (vaultRoot, workspaceRoot, maxValQueries)
    }
    public func fileName(for split: VaultSplit) -> String { switch split { case .train: trainFile; case .val: valFile; case .test: testFile } }
    public func validate() throws(ResearchVaultError) {
        guard !vaultRoot.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !vaultRoot.contains("\0"),
              !workspaceRoot.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !workspaceRoot.contains("\0") else {
            throw .invalidConfig("vaultRoot and workspaceRoot must be non-empty")
        }
        guard maxValQueries >= 1, maxArtifactBytes >= 1, maxArtifactBytes <= 512 * 1024 * 1024 else {
            throw .invalidConfig("maxValQueries must be >= 1 and maxArtifactBytes in 1...536870912")
        }
        for name in [trainFile, valFile, testFile] where !VaultSecurePOSIX.isSafeRelativePath(name) { throw .pathSecurityViolation("invalid split path '\(name)'") }
        guard Set([trainFile, valFile, testFile]).count == 3 else { throw .invalidConfig("train, val, and test split filenames must be distinct") }
        _ = try VaultSecurePOSIX.canonicalizeAndCheckOutsideWorkspace(vaultRoot: vaultRoot, workspaceRoot: workspaceRoot)
    }
}

public enum VaultBudgetEvent: Sendable, Equatable { case queryVal(idempotencyKey: String), unsealTest(idempotencyKey: String) }

public struct VaultBudgetState: Sendable, Codable, Equatable {
    public let maxValQueries: Int
    public private(set) var valQueriesRemaining, valQueriesUsed, testUnsealCount: Int
    public private(set) var testUnsealed: Bool
    public private(set) var epoch, lastSequence: UInt64
    public private(set) var appliedKeys: [String]

    enum CodingKeys: String, CodingKey {
        case maxValQueries = "max_val_queries", valQueriesRemaining = "val_queries_remaining"
        case valQueriesUsed = "val_queries_used", testUnsealed = "test_unsealed"
        case testUnsealCount = "test_unseal_count", epoch, lastSequence = "last_sequence", appliedKeys = "applied_keys"
    }

    public init(maxValQueries: Int) throws(ResearchVaultError) {
        guard maxValQueries >= 1 else { throw .invalidConfig("maxValQueries must be >= 1") }
        (self.maxValQueries, self.valQueriesRemaining, self.valQueriesUsed) = (maxValQueries, maxValQueries, 0)
        (self.testUnsealed, self.testUnsealCount, self.epoch, self.lastSequence, self.appliedKeys) = (false, 0, 0, 0, [])
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let (maxQ, rem, used) = (try c.decode(Int.self, forKey: .maxValQueries), try c.decode(Int.self, forKey: .valQueriesRemaining), try c.decode(Int.self, forKey: .valQueriesUsed))
        let (unsealed, unsealCount) = (try c.decode(Bool.self, forKey: .testUnsealed), try c.decode(Int.self, forKey: .testUnsealCount))
        let (ep, seq, keys) = (try c.decode(UInt64.self, forKey: .epoch), try c.decode(UInt64.self, forKey: .lastSequence), try c.decode([String].self, forKey: .appliedKeys))
        guard maxQ >= 1, rem >= 0, used >= 0, rem + used == maxQ,
              (unsealed && unsealCount == 1) || (!unsealed && unsealCount == 0),
              Set(keys).count == keys.count else {
            throw ResearchVaultError.corruptWAL(line: 0, reason: "invalid VaultBudgetState invariants")
        }
        (self.maxValQueries, self.valQueriesRemaining, self.valQueriesUsed) = (maxQ, rem, used)
        (self.testUnsealed, self.testUnsealCount, self.epoch, self.lastSequence, self.appliedKeys) = (unsealed, unsealCount, ep, seq, keys)
    }

    @discardableResult
    public mutating func apply(_ event: VaultBudgetEvent, sequence: UInt64? = nil) throws(ResearchVaultError) -> Bool {
        if let sequence {
            guard sequence > lastSequence else { throw .corruptWAL(line: Int(sequence), reason: "non-monotonic WAL sequence \(sequence)") }
        }
        switch event {
        case .queryVal(let key):
            guard !key.isEmpty else { throw .invalidConfig("idempotencyKey must be non-empty") }
            let namespaced = "val:\(key)"
            if appliedKeys.contains(namespaced) { return false }
            guard valQueriesRemaining > 0 else { throw .valBudgetExhausted(used: valQueriesUsed, limit: maxValQueries) }
            (valQueriesRemaining, valQueriesUsed, epoch) = (valQueriesRemaining - 1, valQueriesUsed + 1, epoch &+ 1)
            if let sequence { lastSequence = sequence }
            appliedKeys.append(namespaced)
            return true
        case .unsealTest(let key):
            guard !key.isEmpty else { throw .invalidConfig("idempotencyKey must be non-empty") }
            guard !testUnsealed, testUnsealCount == 0 else { throw .testAlreadyUnsealed }
            (testUnsealed, testUnsealCount, epoch) = (true, 1, epoch &+ 1)
            if let sequence { lastSequence = sequence }
            let namespaced = "test:\(key)"
            if !appliedKeys.contains(namespaced) { appliedKeys.append(namespaced) }
            return true
        }
    }

    public mutating func recordSequence(_ sequence: UInt64) throws(ResearchVaultError) {
        guard sequence > lastSequence else { throw .corruptWAL(line: Int(sequence), reason: "non-monotonic WAL sequence \(sequence)") }
        lastSequence = sequence
    }
}

public struct AttestedArtifactDigest: Sendable, Codable, Equatable {
    public let role, relativePath, sha256: String
    public let byteCount: Int64
    enum CodingKeys: String, CodingKey { case role, relativePath = "relative_path", sha256, byteCount = "byte_count" }
    public init(role: String, relativePath: String, sha256: String, byteCount: Int64) {
        (self.role, self.relativePath, self.sha256, self.byteCount) = (role, relativePath, sha256, byteCount)
    }
}

public struct RunAttestationPayload: Sendable, Codable, Equatable {
    public var schemaVersion: Int = 1
    public var runId, createdAtISO8601, composeSHA256, modelId, modelWeightsSHA256, tokenizerSHA256: String
    public var datasetDigests: [AttestedArtifactDigest] = []
    public var decontaminationDigest: String?
    public var regMixWeights: [String: Double]?
    public var vaultBudget: VaultBudgetState?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", runId = "run_id", createdAtISO8601 = "created_at_iso8601"
        case composeSHA256 = "compose_sha256", modelId = "model_id", modelWeightsSHA256 = "model_weights_sha256"
        case tokenizerSHA256 = "tokenizer_sha256", datasetDigests = "dataset_digests"
        case decontaminationDigest = "decontamination_digest", regMixWeights = "regmix_weights", vaultBudget = "vault_budget"
    }

    public init(runId: String, createdAtISO8601: String, composeSHA256: String, modelId: String, modelWeightsSHA256: String, tokenizerSHA256: String) {
        (self.runId, self.createdAtISO8601, self.composeSHA256, self.modelId) = (runId, createdAtISO8601, composeSHA256, modelId)
        (self.modelWeightsSHA256, self.tokenizerSHA256) = (modelWeightsSHA256, tokenizerSHA256)
    }
}

public struct RunAttestationManifest: Sendable, Codable, Equatable {
    public let payload: RunAttestationPayload
    public let manifestSHA256: String
    public init(payload: RunAttestationPayload, manifestSHA256: String) { (self.payload, self.manifestSHA256) = (payload, manifestSHA256) }
    enum CodingKeys: String, CodingKey { case payload, manifestSHA256 = "manifest_sha256" }

    public static func sha256Hex(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    public static func isValidSHA256Hex(_ value: String) -> Bool {
        value.count == 64 && value.unicodeScalars.allSatisfy { ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") }
    }
    public static func build(_ input: RunAttestationPayload) throws(ResearchVaultError) -> RunAttestationManifest {
        var canonical = input
        canonical.datasetDigests = input.datasetDigests.sorted { $0.relativePath != $1.relativePath ? $0.relativePath < $1.relativePath : $0.role < $1.role }
        let manifest = RunAttestationManifest(payload: canonical, manifestSHA256: try encodePayloadDigest(canonical))
        try manifest.verifyIntegrity()
        return manifest
    }
    public func verifyIntegrity() throws(ResearchVaultError) {
        guard payload.schemaVersion == 1, !payload.runId.isEmpty, !payload.modelId.isEmpty else { throw .manifestTampered("invalid manifest header") }
        let digests = [payload.composeSHA256, payload.modelWeightsSHA256, payload.tokenizerSHA256, manifestSHA256] + (payload.decontaminationDigest.map { [$0] } ?? [])
        guard digests.allSatisfy(Self.isValidSHA256Hex), payload.datasetDigests.allSatisfy({ Self.isValidSHA256Hex($0.sha256) && $0.byteCount >= 0 }) else {
            throw .manifestTampered("invalid SHA-256 hex digest or byteCount")
        }
        if let weights = payload.regMixWeights, weights.values.contains(where: { !$0.isFinite }) { throw .manifestTampered("non-finite regMixWeights value") }
        let expected = try Self.encodePayloadDigest(payload)
        guard expected == manifestSHA256 else { throw .manifestTampered("manifestSHA256 mismatch: expected \(expected), got \(manifestSHA256)") }
    }
    public static func verifyAgainstObserved(manifest: RunAttestationManifest, observedDigests: [AttestedArtifactDigest], composeSHA256: String? = nil) throws(ResearchVaultError) {
        try manifest.verifyIntegrity()
        if let composeSHA256, manifest.payload.composeSHA256 != composeSHA256 { throw .manifestTampered("compose SHA-256 mismatch") }
        let observedMap = Dictionary(observedDigests.map { ("\($0.role):\($0.relativePath)", $0) }, uniquingKeysWith: { first, _ in first })
        for expected in manifest.payload.datasetDigests {
            guard let actual = observedMap["\(expected.role):\(expected.relativePath)"], actual.sha256 == expected.sha256, actual.byteCount == expected.byteCount else {
                throw .manifestTampered("SHA-256 or size mismatch for '\(expected.relativePath)'")
            }
        }
    }
    private static func encodePayloadDigest(_ payload: RunAttestationPayload) throws(ResearchVaultError) -> String { sha256Hex(try VaultSecurePOSIX.encodeJSON(payload)) }
}

public struct VaultWALRecord: Sendable, Codable, Equatable {
    public enum Operation: String, Sendable, Codable, Equatable { case initVault = "init_vault", queryVal = "query_val", unsealTest = "unseal_test", attest }
    public let seq: UInt64
    public let idempotencyKey, timestampISO8601, recordSHA256: String
    public let operation: Operation
    public let split, payloadSHA256: String?
    enum CodingKeys: String, CodingKey {
        case seq, idempotencyKey = "idempotency_key", operation, split
        case payloadSHA256 = "payload_sha256", timestampISO8601 = "timestamp_iso8601", recordSHA256 = "record_sha256"
    }
    public static func make(seq: UInt64, idempotencyKey: String, operation: Operation, split: String? = nil, payloadSHA256: String? = nil, timestampISO8601: String) -> VaultWALRecord {
        let digest = checksum(seq: seq, key: idempotencyKey, op: operation, split: split, payload: payloadSHA256, ts: timestampISO8601)
        return VaultWALRecord(seq: seq, idempotencyKey: idempotencyKey, timestampISO8601: timestampISO8601, recordSHA256: digest, operation: operation, split: split, payloadSHA256: payloadSHA256)
    }
    public func verifyChecksum() -> Bool { recordSHA256 == Self.checksum(seq: seq, key: idempotencyKey, op: operation, split: split, payload: payloadSHA256, ts: timestampISO8601) }
    private static func checksum(seq: UInt64, key: String, op: Operation, split: String?, payload: String?, ts: String) -> String {
        RunAttestationManifest.sha256Hex(Data("v1|\(seq)|\(key)|\(op.rawValue)|\(split ?? "")|\(payload ?? "")|\(ts)".utf8))
    }
}

public struct VaultWALRecoveryResult: Sendable, Equatable {
    public let records: [VaultWALRecord]; public let truncatedTrailingBytes: Int; public let state: VaultBudgetState?
}

public enum VaultWALCodec {
    public static func encodeLine(_ record: VaultWALRecord) throws(ResearchVaultError) -> Data {
        guard !record.idempotencyKey.isEmpty, record.verifyChecksum() else { throw .corruptWAL(line: Int(record.seq), reason: "invalid WAL record fields") }
        var data = try VaultSecurePOSIX.encodeJSON(record)
        data.append(0x0A)
        return data
    }

    public static func decodeLog(_ data: Data, maxValQueries: Int) throws(ResearchVaultError) -> VaultWALRecoveryResult {
        guard !data.isEmpty else { return VaultWALRecoveryResult(records: [], truncatedTrailingBytes: 0, state: nil) }
        let endsWithNewline = data.last == 0x0A
        var rawLines = data.split(separator: 0x0A, omittingEmptySubsequences: false)
        if endsWithNewline, rawLines.last?.isEmpty == true { rawLines.removeLast() }
        var (records, truncatedBytes, state, decoder) = ([VaultWALRecord](), 0, VaultBudgetState?.none, JSONDecoder())
        for (idx, slice) in rawLines.enumerated() {
            let (lineNum, lineData) = (idx + 1, Data(slice))
            if lineData.isEmpty {
                if idx < rawLines.count - 1 { throw .corruptWAL(line: lineNum, reason: "unexpected empty line in WAL") }
                continue
            }
            guard let record = try? decoder.decode(VaultWALRecord.self, from: lineData), record.verifyChecksum() else {
                if idx == rawLines.count - 1 && !endsWithNewline { truncatedBytes = lineData.count; break }
                throw .corruptWAL(line: lineNum, reason: "malformed or tampered WAL record")
            }
            try applyRecord(record, lineNum: lineNum, maxValQueries: maxValQueries, state: &state)
            records.append(record)
        }
        return VaultWALRecoveryResult(records: records, truncatedTrailingBytes: truncatedBytes, state: state)
    }

    private static func applyRecord(_ record: VaultWALRecord, lineNum: Int, maxValQueries: Int, state: inout VaultBudgetState?) throws(ResearchVaultError) {
        guard record.seq >= 1 else { throw .corruptWAL(line: lineNum, reason: "WAL sequence must be >= 1") }
        if state == nil { state = try VaultBudgetState(maxValQueries: maxValQueries) }
        switch record.operation {
        case .initVault, .attest: try state?.recordSequence(record.seq)
        case .queryVal: _ = try state?.apply(.queryVal(idempotencyKey: record.idempotencyKey), sequence: record.seq)
        case .unsealTest: _ = try state?.apply(.unsealTest(idempotencyKey: record.idempotencyKey), sequence: record.seq)
        }
    }
}

private actor VaultPathLane {
    func run<T: Sendable>(_ body: @Sendable () throws(ResearchVaultError) -> T) throws(ResearchVaultError) -> T { try body() }
}

private let researchVaultPathLanes = Mutex<[String: VaultPathLane]>([:])

public enum VaultSecurePOSIX {
    public static func isSafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty, !path.contains("\0"), !path.hasPrefix("/") else { return false }
        let segments = path.split(separator: "/", omittingEmptySubsequences: false)
        return !segments.isEmpty && segments.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    public static func canonicalizeAndCheckOutsideWorkspace(vaultRoot: String, workspaceRoot: String) throws(ResearchVaultError) -> (vaultURL: URL, workspaceURL: URL) {
        guard !vaultRoot.isEmpty, !vaultRoot.contains("\0"), !workspaceRoot.isEmpty, !workspaceRoot.contains("\0") else {
            throw .pathSecurityViolation("vaultRoot and workspaceRoot must be non-empty")
        }
        if vaultRoot.split(separator: "/").contains("..") || workspaceRoot.split(separator: "/").contains("..") {
            throw .pathSecurityViolation("path traversal '..' is forbidden in root paths")
        }
        let cleanVault = stripTrailingSlashes((vaultRoot as NSString).expandingTildeInPath)
        let cleanWorkspace = stripTrailingSlashes((workspaceRoot as NSString).expandingTildeInPath)
        guard !cleanVault.isEmpty, !cleanVault.contains("\0"), !cleanWorkspace.isEmpty, !cleanWorkspace.contains("\0") else {
            throw .pathSecurityViolation("vaultRoot and workspaceRoot must be non-empty")
        }
        try verifyNoSymlinkAncestors(of: cleanVault)
        return try verifyOutsideWorkspace(vaultURL: URL(fileURLWithPath: cleanVault), workspaceURL: URL(fileURLWithPath: cleanWorkspace))
    }

    public static func openInsideRoot(rootPath: String, relativePath: String, flags: Int32, mode: mode_t = 0) throws(ResearchVaultError) -> Int32 {
        guard isSafeRelativePath(relativePath) else { throw .pathSecurityViolation("unsafe relative path '\(relativePath)'") }
        let rootFD = Darwin.open(rootPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard rootFD >= 0 else { throw .pathSecurityViolation("cannot open vault root '\(rootPath)': \(posixError(errno))") }
        let segments = relativePath.split(separator: "/").map(String.init)
        var currentFD = rootFD
        for seg in segments.dropLast() {
            let nextFD = Darwin.openat(currentFD, seg, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            _ = Darwin.close(currentFD)
            guard nextFD >= 0 else { throw .pathSecurityViolation("blocked path segment '\(seg)': \(posixError(errno))") }
            currentFD = nextFD
        }
        let leafFD = Darwin.openat(currentFD, segments[segments.count - 1], flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, mode)
        _ = Darwin.close(currentFD)
        guard leafFD >= 0 else { throw .pathSecurityViolation("cannot open '\(relativePath)': \(posixError(errno))") }
        return leafFD
    }

    public static func readRegularFile(rootPath: String, relativePath: String, maxBytes: Int64) throws(ResearchVaultError) -> Data {
        let fd = try openInsideRoot(rootPath: rootPath, relativePath: relativePath, flags: O_RDONLY)
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { _ = Darwin.close(fd); throw .pathSecurityViolation("'\(relativePath)' is not a regular file") }
        guard st.st_size >= 0, st.st_size <= maxBytes else { _ = Darwin.close(fd); throw .ioFailure("'\(relativePath)' exceeds \(maxBytes) byte limit") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: Int(maxBytes) + 1) ?? Data()
            guard Int64(data.count) <= maxBytes else { throw ResearchVaultError.ioFailure("'\(relativePath)' exceeds \(maxBytes) byte limit") }
            return data
        } catch let err as ResearchVaultError { throw err } catch { throw .ioFailure("failed reading '\(relativePath)': \(error.localizedDescription)") }
    }

    public static func ensureVaultDirectory(_ vaultURL: URL) throws(ResearchVaultError) {
        try withTaskCancellationShield { () throws(ResearchVaultError) in
            let cleanPath = stripTrailingSlashes(vaultURL.path)
            try verifyNoSymlinkAncestors(of: cleanPath)
            do { try FileManager.default.createDirectory(at: URL(fileURLWithPath: cleanPath), withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]) } catch {
                throw .ioFailure("cannot create vault directory: \(error.localizedDescription)")
            }
            try verifyNoSymlinkAncestors(of: cleanPath)
            var st = stat()
            guard Darwin.lstat(cleanPath, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { throw .pathSecurityViolation("vault root is not a real directory") }
            _ = Darwin.chmod(cleanPath, S_IRWXU)
        }
    }

    public static func appendWALLine(rootPath: String, relativePath: String, lineData: Data) throws(ResearchVaultError) {
        try withTaskCancellationShield { () throws(ResearchVaultError) in
            let fd = try openInsideRoot(rootPath: rootPath, relativePath: relativePath, flags: O_WRONLY | O_CREAT | O_APPEND, mode: S_IRUSR | S_IWUSR)
            defer { _ = Darwin.close(fd) }
            var st = stat()
            guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw .pathSecurityViolation("WAL target '\(relativePath)' is not a regular file") }
            try writeAllBytes(fd: fd, data: lineData, label: relativePath)
            guard Darwin.fsync(fd) == 0 else { throw .ioFailure("fsync failed for '\(relativePath)': \(posixError(errno))") }
            _ = Darwin.fchmod(fd, S_IRUSR | S_IWUSR)
        }
    }

    public static func writeAtomicFile(rootPath: String, relativePath: String, data: Data) throws(ResearchVaultError) {
        try withTaskCancellationShield { () throws(ResearchVaultError) in
            guard isSafeRelativePath(relativePath), !relativePath.contains("/") else { throw .pathSecurityViolation("atomic target must be a safe top-level file") }
            let dirFD = Darwin.open(rootPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            guard dirFD >= 0 else { throw .pathSecurityViolation("cannot open vault root: \(posixError(errno))") }
            defer { _ = Darwin.close(dirFD) }
            let tempName = ".\(relativePath).tmp.\(UUID().uuidString)"
            let tempFD = Darwin.openat(dirFD, tempName, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR)
            guard tempFD >= 0 else { throw .ioFailure("cannot create temp file '\(tempName)': \(posixError(errno))") }
            do {
                try writeAllBytes(fd: tempFD, data: data, label: tempName)
                guard Darwin.fsync(tempFD) == 0 else { throw ResearchVaultError.ioFailure("fsync failed for '\(tempName)'") }
                _ = Darwin.close(tempFD)
            } catch let err as ResearchVaultError { _ = Darwin.close(tempFD); _ = Darwin.unlinkat(dirFD, tempName, 0); throw err }
            catch { _ = Darwin.close(tempFD); _ = Darwin.unlinkat(dirFD, tempName, 0); throw .ioFailure(error.localizedDescription) }
            guard Darwin.renameat(dirFD, tempName, dirFD, relativePath) == 0 else {
                _ = Darwin.unlinkat(dirFD, tempName, 0); throw .ioFailure("atomic rename failed for '\(relativePath)': \(posixError(errno))")
            }
            _ = Darwin.fsync(dirFD)
        }
    }

    private static func writeAllBytes(fd: Int32, data: Data, label: String) throws(ResearchVaultError) {
        var offset = 0
        while offset < data.count {
            let written: Int = data.withUnsafeBytes { raw in raw.baseAddress.map { Darwin.write(fd, $0.advanced(by: offset), data.count - offset) } ?? 0 }
            if written < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("write failed for '\(label)': \(posixError(errno))")
            }
            offset += written
        }
    }

    private static func posixError(_ code: Int32) -> String { code == ELOOP ? "symbolic link blocked by O_NOFOLLOW" : String(cString: strerror(code)) }
}

public extension VaultSecurePOSIX {
    static let walFileName = "vault.wal.jsonl"
    static let stateFileName = "vault_state.json"

    static func stripTrailingSlashes(_ path: String) -> String {
        var out = path
        while out.count > 1 && out.hasSuffix("/") { out.removeLast() }
        return out
    }

    static func verifyNoSymlinkAncestors(of path: String) throws(ResearchVaultError) {
        let stripped = stripTrailingSlashes(path)
        var st = stat()
        if Darwin.lstat(stripped, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK { throw .pathSecurityViolation("vaultRoot itself cannot be a symbolic link") }
        let stdPath = canonicalizeMacOSSystemPrefix(stripTrailingSlashes(URL(fileURLWithPath: stripped).standardizedFileURL.path))
        var cursor = ""
        for part in stdPath.split(separator: "/", omittingEmptySubsequences: true) {
            cursor += "/" + part
            var lst = stat()
            if Darwin.lstat(cursor, &lst) == 0 {
                let mode = lst.st_mode & S_IFMT
                if mode == S_IFLNK { throw .pathSecurityViolation("vaultRoot or ancestor '\(cursor)' cannot be a symbolic link") }
                if mode != S_IFDIR { throw .pathSecurityViolation("vaultRoot component '\(cursor)' is not a directory") }
            } else if errno != ENOENT { throw .pathSecurityViolation("cannot stat vaultRoot component '\(cursor)': \(posixError(errno))") }
        }
    }

    private static func canonicalizeMacOSSystemPrefix(_ path: String) -> String {
        for root in ["/var", "/tmp", "/etc"] {
            if path == root || path.hasPrefix(root + "/") { return "/private" + path }
        }
        return path
    }

    @discardableResult
    static func verifyOutsideWorkspace(vaultURL: URL, workspaceURL: URL) throws(ResearchVaultError) -> (vaultURL: URL, workspaceURL: URL) {
        let realVault = vaultURL.resolvingSymlinksInPath().standardizedFileURL
        let realWorkspace = workspaceURL.resolvingSymlinksInPath().standardizedFileURL
        let wPrefix = realWorkspace.path.hasSuffix("/") ? realWorkspace.path : realWorkspace.path + "/"
        if realVault.path == realWorkspace.path || realVault.path.hasPrefix(wPrefix) {
            throw .pathSecurityViolation("vaultRoot '\(realVault.path)' must lie strictly outside workspaceRoot '\(realWorkspace.path)'")
        }
        return (realVault, realWorkspace)
    }

    static func ensureVaultDirectory(_ vaultURL: URL, outsideWorkspace workspaceURL: URL) throws(ResearchVaultError) -> (vaultURL: URL, workspaceURL: URL) {
        try ensureVaultDirectory(vaultURL)
        return try verifyOutsideWorkspace(vaultURL: URL(fileURLWithPath: stripTrailingSlashes(vaultURL.path)), workspaceURL: workspaceURL)
    }

    static func withVaultLane<T: Sendable>(vaultPath: String, _ body: @Sendable () throws(ResearchVaultError) -> T) async throws(ResearchVaultError) -> T {
        let key = URL(fileURLWithPath: stripTrailingSlashes(vaultPath)).resolvingSymlinksInPath().standardizedFileURL.path
        let lane = researchVaultPathLanes.withLock { lanes in
            if let existing = lanes[key] { return existing }
            let created = VaultPathLane(); lanes[key] = created; return created
        }
        return try await lane.run(body)
    }

    static func withAdvisoryFileLock<T>(vaultPath: String, _ body: () throws(ResearchVaultError) -> T) throws(ResearchVaultError) -> T {
        let fd = try openInsideRoot(rootPath: vaultPath, relativePath: ".vault.lock", flags: O_CREAT | O_RDWR, mode: S_IRUSR | S_IWUSR)
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw .pathSecurityViolation("vault lock file is not a regular file") }
        _ = Darwin.fchmod(fd, S_IRUSR | S_IWUSR)
        var wrLock = flock(l_start: 0, l_len: 0, l_pid: 0, l_type: Int16(F_WRLCK), l_whence: Int16(SEEK_SET))
        while Darwin.fcntl(fd, F_SETLKW, &wrLock) != 0 {
            if errno == EINTR { continue }
            throw .ioFailure("fcntl lock failed on vault lock: \(posixError(errno))")
        }
        defer {
            var unLock = flock(l_start: 0, l_len: 0, l_pid: 0, l_type: Int16(F_UNLCK), l_whence: Int16(SEEK_SET))
            _ = Darwin.fcntl(fd, F_SETLK, &unLock)
        }
        return try body()
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws(ResearchVaultError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        do { return try encoder.encode(value) } catch { throw .ioFailure("JSON encode failed: \(error.localizedDescription)") }
    }

    static func makeJSONDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return decoder
    }

    static func decodeVaultJSON<T: Decodable>(_ type: T.Type, from data: Data, prefix: String, makeError: (String) -> ResearchVaultError) throws(ResearchVaultError) -> T {
        do throws(BasaltError) { try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: prefix) } catch { throw makeError(error.localizedDescription) }
        do { return try makeJSONDecoder().decode(type, from: data) } catch let err as ResearchVaultError { throw err } catch { throw makeError(error.localizedDescription) }
    }
}

public extension VaultSecurePOSIX {
    private static func regularFileExistsNoFollow(rootPath: String, relativePath: String) throws(ResearchVaultError) -> Bool {
        let fullPath = URL(fileURLWithPath: rootPath).appending(path: relativePath).path
        var st = stat()
        if Darwin.lstat(fullPath, &st) != 0 {
            if errno == ENOENT { return false }
            throw .pathSecurityViolation("cannot lstat '\(relativePath)': \(posixError(errno))")
        }
        let mode = st.st_mode & S_IFMT
        if mode == S_IFLNK { throw .pathSecurityViolation("'\(relativePath)' cannot be a symbolic link") }
        guard mode == S_IFREG else { throw .pathSecurityViolation("'\(relativePath)' is not a regular file") }
        return true
    }

    private static func validateStateAgainstWAL(decodedState: VaultBudgetState?, walRecovery: VaultWALRecoveryResult?) throws(ResearchVaultError) {
        guard let decodedState else { return }
        let walState = walRecovery?.state
        guard decodedState.lastSequence <= (walState?.lastSequence ?? 0) else {
            throw .corruptWAL(line: Int(decodedState.lastSequence), reason: "vault_state.json ahead of WAL")
        }
        if decodedState.testUnsealed, walState?.testUnsealed != true {
            throw .corruptWAL(line: Int(decodedState.lastSequence), reason: "WAL lost test_unsealed state")
        }
        guard decodedState.valQueriesUsed <= (walState?.valQueriesUsed ?? 0) else {
            throw .corruptWAL(line: Int(decodedState.lastSequence), reason: "WAL budget regression vs vault_state.json")
        }
    }

    private static func rewriteTruncatedWAL(_ walRecovery: VaultWALRecoveryResult?, vaultPath: String) throws(ResearchVaultError) {
        guard let walRecovery, walRecovery.truncatedTrailingBytes > 0 else { return }
        var cleanWAL = Data()
        for item in walRecovery.records { cleanWAL.append(try VaultWALCodec.encodeLine(item)) }
        try writeAtomicFile(rootPath: vaultPath, relativePath: walFileName, data: cleanWAL)
        if let walState = walRecovery.state { try writeAtomicFile(rootPath: vaultPath, relativePath: stateFileName, data: try encodeJSON(walState)) }
    }

    private static func loadStateIfExists(vaultPath: String, config: SplitPlaneVaultConfig) throws(ResearchVaultError) -> VaultBudgetState? {
        guard try regularFileExistsNoFollow(rootPath: vaultPath, relativePath: stateFileName) else { return nil }
        let stateData = try readRegularFile(rootPath: vaultPath, relativePath: stateFileName, maxBytes: 1024 * 1024)
        let state = try decodeVaultJSON(VaultBudgetState.self, from: stateData, prefix: "vault_state") { .corruptWAL(line: 0, reason: "corrupt vault_state.json: \($0)") }
        guard state.maxValQueries == config.maxValQueries else { throw .invalidConfig("vault_state.json maxValQueries mismatch") }
        return state
    }

    private static func loadWALIfExists(vaultPath: String, config: SplitPlaneVaultConfig, stateExists: Bool) throws(ResearchVaultError) -> VaultWALRecoveryResult? {
        guard try regularFileExistsNoFollow(rootPath: vaultPath, relativePath: walFileName) else { return nil }
        let walData = try readRegularFile(rootPath: vaultPath, relativePath: walFileName, maxBytes: config.maxArtifactBytes)
        if walData.isEmpty && stateExists { throw .corruptWAL(line: 0, reason: "vault.wal.jsonl is empty while vault_state.json exists") }
        return try VaultWALCodec.decodeLog(walData, maxValQueries: config.maxValQueries)
    }

    static func recoverOrInitializeState(vaultPath: String, config: SplitPlaneVaultConfig, timestamp: String) throws(ResearchVaultError) -> (state: VaultBudgetState, nextSequence: UInt64) {
        let decodedState = try loadStateIfExists(vaultPath: vaultPath, config: config)
        let walRecovery = try loadWALIfExists(vaultPath: vaultPath, config: config, stateExists: decodedState != nil)
        try validateStateAgainstWAL(decodedState: decodedState, walRecovery: walRecovery)
        try rewriteTruncatedWAL(walRecovery, vaultPath: vaultPath)
        if let walState = walRecovery?.state { return (walState, walState.lastSequence + 1) }
        if let decodedState { return (decodedState, decodedState.lastSequence + 1) }
        var fresh = try VaultBudgetState(maxValQueries: config.maxValQueries)
        try fresh.recordSequence(1)
        let initRec = VaultWALRecord.make(seq: 1, idempotencyKey: "init-\(timestamp)", operation: .initVault, timestampISO8601: timestamp)
        try appendWALLine(rootPath: vaultPath, relativePath: walFileName, lineData: try VaultWALCodec.encodeLine(initRec))
        try writeAtomicFile(rootPath: vaultPath, relativePath: stateFileName, data: try encodeJSON(fresh))
        return (fresh, 2)
    }
}

public struct ResearchVaultComposeSpec: Sendable, Codable, Equatable {
    public var root: String; public var workspaceRoot: String = "."; public var maxValQueries: Int = 10
    public var trainSplit: String = "train.jsonl"; public var valSplit: String = "val.jsonl"; public var testSplit: String = "test.jsonl"
    public var maxContaminationPct: Double = 0.0
    public init(root: String, workspaceRoot: String = ".", maxValQueries: Int = 10, maxContaminationPct: Double = 0.0) {
        (self.root, self.workspaceRoot, self.maxValQueries, self.maxContaminationPct) = (root, workspaceRoot, maxValQueries, maxContaminationPct)
    }
}

public struct RunAttestationComposeSpec: Sendable, Codable, Equatable {
    public var enabled: Bool = true; public var manifestPath: String?
    public var requireCleanContamination: Bool = true; public var verifyOnLoad: Bool = true
    public init(enabled: Bool = true, manifestPath: String? = nil, requireCleanContamination: Bool = true, verifyOnLoad: Bool = true) {
        (self.enabled, self.manifestPath, self.requireCleanContamination, self.verifyOnLoad) = (enabled, manifestPath, requireCleanContamination, verifyOnLoad)
    }
}

extension ComposeSchema {
    public static let vaultFields: [Field] = [
        Field("root", .string, since: 2), Field("workspace_root", .string, since: 2), Field("max_val_queries", .integer, since: 2),
        Field("train_split", .string, since: 2), Field("val_split", .string, since: 2), Field("test_split", .string, since: 2), Field("max_contamination_pct", .number, since: 2),
    ]
    public static let attestationFields: [Field] = [
        Field("enabled", .boolean, since: 2), Field("manifest_path", .string, since: 2), Field("require_clean_contamination", .boolean, since: 2), Field("verify_on_load", .boolean, since: 2),
    ]
}

extension ComposeSpec {
    public func researchVaultIssues(vault: ResearchVaultComposeSpec?, attestation: RunAttestationComposeSpec?) -> [Issue] {
        var out: [Issue] = []
        if let vault {
            var cfg = SplitPlaneVaultConfig(vaultRoot: vault.root, workspaceRoot: vault.workspaceRoot, maxValQueries: vault.maxValQueries)
            (cfg.trainFile, cfg.valFile, cfg.testFile) = (vault.trainSplit, vault.valSplit, vault.testSplit)
            do throws(ResearchVaultError) { try cfg.validate() } catch { out.append(Issue("vault", error.localizedDescription)) }
            if !vault.maxContaminationPct.isFinite || vault.maxContaminationPct < 0 || vault.maxContaminationPct > 100 { out.append(Issue("vault.max_contamination_pct", "must be finite between 0 and 100")) }
        }
        if let attestation, let path = attestation.manifestPath, path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || path.contains("..") {
            out.append(Issue("attestation.manifest_path", "must be a non-empty path without '..'"))
        }
        return out
    }
}
