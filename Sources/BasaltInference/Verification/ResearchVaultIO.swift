import BasaltCore
import CryptoKit
import Darwin
import Foundation

public struct VaultSplitReadResult: Sendable, Equatable {
    public let split: VaultSplit
    public let data: Data
    public let sha256: String
    public let budgetState: VaultBudgetState
    public let idempotentReplay: Bool
}

public struct VaultAttestationRequest: Sendable, Equatable {
    public var runId: String
    public var composeYAML: String?
    public var modelId: String
    public var modelDirectory: URL?
    public var regMixWeights: [String: Double]?
    public var decontaminationDigest: String?
    public var idempotencyKey: String

    public init(
        runId: String,
        composeYAML: String? = nil,
        modelId: String = "unknown",
        modelDirectory: URL? = nil
    ) {
        (self.runId, self.composeYAML, self.modelId, self.modelDirectory) = (runId, composeYAML, modelId, modelDirectory)
        self.idempotencyKey = UUID().uuidString
    }
}

public actor ResearchVaultIO {
    public static let walFileName = "vault.wal.jsonl"
    public static let stateFileName = "vault_state.json"
    public static let manifestFileName = "attestation_manifest.json"

    public let config: SplitPlaneVaultConfig
    public let canonicalVaultRoot: URL
    public let canonicalWorkspaceRoot: URL
    private var budgetState: VaultBudgetState
    private var nextSequence: UInt64
    private var stateEpoch: UInt64 = 0
    private let timestampProvider: @Sendable () -> String

    public init(
        config: SplitPlaneVaultConfig,
        timestampProvider: @escaping @Sendable () -> String = { ISO8601DateFormatter().string(from: Date()) }
    ) throws(BasaltError) {
        do throws(ResearchVaultError) {
            try config.validate()
            let (initialVault, initialWorkspace) = try VaultSecurePOSIX.canonicalizeAndCheckOutsideWorkspace(
                vaultRoot: config.vaultRoot,
                workspaceRoot: config.workspaceRoot
            )
            let (vaultURL, workspaceURL) = try VaultSecurePOSIX.ensureVaultDirectory(initialVault, outsideWorkspace: initialWorkspace)
            let ts = timestampProvider()
            let recovered = try VaultSecurePOSIX.withAdvisoryFileLock(vaultPath: vaultURL.path) { () throws(ResearchVaultError) in
                try VaultSecurePOSIX.recoverOrInitializeState(vaultPath: vaultURL.path, config: config, timestamp: ts)
            }
            self.config = config
            self.canonicalVaultRoot = vaultURL
            self.canonicalWorkspaceRoot = workspaceURL
            self.budgetState = recovered.state
            self.nextSequence = recovered.nextSequence
            self.timestampProvider = timestampProvider
        } catch {
            throw error.asBasaltError
        }
    }

    public func currentBudgetState() -> VaultBudgetState {
        budgetState
    }

    public func currentEpoch() -> UInt64 {
        stateEpoch
    }

    public func readSplit(
        _ split: VaultSplit,
        idempotencyKey: String = UUID().uuidString
    ) async throws(BasaltError) -> VaultSplitReadResult {
        let vaultPath = canonicalVaultRoot.path
        let cfg = config
        let ts = timestampProvider
        do throws(ResearchVaultError) {
            let outcome = try await VaultSecurePOSIX.withVaultLane(vaultPath: vaultPath) { () throws(ResearchVaultError) -> (result: VaultSplitReadResult, nextSeq: UInt64) in
                try VaultSecurePOSIX.withAdvisoryFileLock(vaultPath: vaultPath) { () throws(ResearchVaultError) in
                    let recovered = try VaultSecurePOSIX.recoverOrInitializeState(vaultPath: vaultPath, config: cfg, timestamp: ts())
                    var (state, seq) = (recovered.state, recovered.nextSequence)
                    try Self.preflightBudgetCheck(split: split, idempotencyKey: idempotencyKey, state: state)
                    let data = try VaultSecurePOSIX.readRegularFile(rootPath: vaultPath, relativePath: cfg.fileName(for: split), maxBytes: cfg.maxArtifactBytes)
                    let digest = RunAttestationManifest.sha256Hex(data)
                    let tx = VaultTransitionInput(
                        vaultPath: vaultPath, idempotencyKey: idempotencyKey, payloadSHA256: digest, timestamp: ts()
                    )
                    let replayed = try Self.commitBudgetTransition(
                        tx, split: split, state: &state, nextSequence: &seq
                    )
                    return (VaultSplitReadResult(split: split, data: data, sha256: digest, budgetState: state, idempotentReplay: replayed), seq)
                }
            }
            syncStateIfNewer(state: outcome.result.budgetState, nextSequence: outcome.nextSeq)
            return outcome.result
        } catch {
            throw error.asBasaltError
        }
    }

    public func decontaminate(
        candidates: [DecontaminationDocument],
        benchmarkSplit: VaultSplit?,
        extraBenchmarks: [DecontaminationDocument] = [],
        embeddingEngine: (any EmbeddingEngine)? = nil,
        config decontamConfig: DecontaminationConfig = .init(),
        idempotencyKey: String = UUID().uuidString
    ) async throws(BasaltError) -> DecontaminationReport {
        var benchmarks = extraBenchmarks
        if let benchmarkSplit {
            let splitResult = try await readSplit(benchmarkSplit, idempotencyKey: idempotencyKey)
            benchmarks.append(contentsOf: Self.parseJSONLOrLines(splitResult.data, prefix: benchmarkSplit.rawValue))
        }
        return try await DecontaminationCore.evaluateWithEngine(
            candidates: candidates,
            benchmarks: benchmarks,
            engine: embeddingEngine,
            config: decontamConfig
        )
    }

    public func collectAndWriteAttestation(_ request: VaultAttestationRequest) async throws(BasaltError) -> RunAttestationManifest {
        let vaultURL = canonicalVaultRoot
        let vaultPath = vaultURL.path
        let cfg = config
        let ts = timestampProvider
        do throws(ResearchVaultError) {
            guard !request.runId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidConfig("runId must be non-empty")
            }
            let outcome = try await VaultSecurePOSIX.withVaultLane(vaultPath: vaultPath) { () throws(ResearchVaultError) -> (manifest: RunAttestationManifest, state: VaultBudgetState, nextSeq: UInt64) in
                try VaultSecurePOSIX.withAdvisoryFileLock(vaultPath: vaultPath) { () throws(ResearchVaultError) in
                    let recovered = try VaultSecurePOSIX.recoverOrInitializeState(vaultPath: vaultPath, config: cfg, timestamp: ts())
                    var (state, seq) = (recovered.state, recovered.nextSequence)
                    let digests = try Self.collectVaultDigests(vaultRoot: vaultURL, config: cfg)
                    let composeSHA = RunAttestationManifest.sha256Hex(Data((request.composeYAML ?? "").utf8))
                    let (weightsSHA, tokSHA) = try Self.collectModelDigests(modelDirectory: request.modelDirectory)
                    var payload = RunAttestationPayload(
                        runId: request.runId, createdAtISO8601: ts(), composeSHA256: composeSHA,
                        modelId: request.modelId, modelWeightsSHA256: weightsSHA, tokenizerSHA256: tokSHA
                    )
                    payload.datasetDigests = digests
                    payload.decontaminationDigest = request.decontaminationDigest
                    payload.regMixWeights = request.regMixWeights
                    payload.vaultBudget = state
                    let manifest = try RunAttestationManifest.build(payload)
                    let manifestData = try VaultSecurePOSIX.encodeJSON(manifest)
                    try VaultSecurePOSIX.writeAtomicFile(rootPath: vaultPath, relativePath: Self.manifestFileName, data: manifestData)
                    let tx = VaultTransitionInput(
                        vaultPath: vaultPath, idempotencyKey: request.idempotencyKey,
                        payloadSHA256: RunAttestationManifest.sha256Hex(manifestData), timestamp: ts()
                    )
                    try Self.appendRecordAndPersistState(
                        tx, operation: .attest, split: nil, state: &state, nextSequence: &seq
                    )
                    return (manifest, state, seq)
                }
            }
            syncStateIfNewer(state: outcome.state, nextSequence: outcome.nextSeq)
            return outcome.manifest
        } catch {
            throw error.asBasaltError
        }
    }

    public func verifyAttestation(
        relativePath: String = ResearchVaultIO.manifestFileName,
        composeYAML: String? = nil
    ) async throws(BasaltError) -> RunAttestationManifest {
        let vaultURL = canonicalVaultRoot
        let vaultPath = vaultURL.path
        let cfg = config
        do throws(ResearchVaultError) {
            return try await VaultSecurePOSIX.withVaultLane(vaultPath: vaultPath) { () throws(ResearchVaultError) -> RunAttestationManifest in
                try VaultSecurePOSIX.withAdvisoryFileLock(vaultPath: vaultPath) { () throws(ResearchVaultError) in
                    let data = try VaultSecurePOSIX.readRegularFile(rootPath: vaultPath, relativePath: relativePath, maxBytes: cfg.maxArtifactBytes)
                    let manifest = try VaultSecurePOSIX.decodeVaultJSON(RunAttestationManifest.self, from: data, prefix: "attestation_manifest") {
                        .manifestTampered("cannot decode attestation manifest: \($0)")
                    }
                    try manifest.verifyIntegrity()
                    let observed = try Self.collectObservedDigests(vaultRoot: vaultURL, config: cfg, for: manifest.payload.datasetDigests)
                    let expectedComposeSHA = composeYAML.map { RunAttestationManifest.sha256Hex(Data($0.utf8)) }
                    try RunAttestationManifest.verifyAgainstObserved(manifest: manifest, observedDigests: observed, composeSHA256: expectedComposeSHA)
                    return manifest
                }
            }
        } catch {
            throw error.asBasaltError
        }
    }
}

private extension ResearchVaultIO {
    func syncStateIfNewer(state: VaultBudgetState, nextSequence: UInt64) {
        if state.lastSequence >= budgetState.lastSequence {
            budgetState = state
            self.nextSequence = nextSequence
            stateEpoch &+= 1
        }
    }

    static func preflightBudgetCheck(split: VaultSplit, idempotencyKey: String, state: VaultBudgetState) throws(ResearchVaultError) {
        if split == .train { return }
        var probe = state
        let event: VaultBudgetEvent = split == .val ? .queryVal(idempotencyKey: idempotencyKey) : .unsealTest(idempotencyKey: idempotencyKey)
        _ = try probe.apply(event)
    }

    struct VaultTransitionInput {
        let vaultPath: String
        let idempotencyKey: String
        let payloadSHA256: String?
        let timestamp: String
    }

    static func commitBudgetTransition(
        _ input: VaultTransitionInput,
        split: VaultSplit,
        state: inout VaultBudgetState,
        nextSequence: inout UInt64
    ) throws(ResearchVaultError) -> Bool {
        if split == .train { return false }
        var candidate = state
        let event: VaultBudgetEvent = split == .val ? .queryVal(idempotencyKey: input.idempotencyKey) : .unsealTest(idempotencyKey: input.idempotencyKey)
        let transitioned = try candidate.apply(event, sequence: nextSequence)
        guard transitioned else { return true }
        let op: VaultWALRecord.Operation = split == .val ? .queryVal : .unsealTest
        let record = VaultWALRecord.make(
            seq: nextSequence, idempotencyKey: input.idempotencyKey, operation: op,
            split: split.rawValue, payloadSHA256: input.payloadSHA256, timestampISO8601: input.timestamp
        )
        try persistTransition(vaultPath: input.vaultPath, nextState: candidate, record: record, state: &state, nextSequence: &nextSequence)
        return false
    }

    static func appendRecordAndPersistState(
        _ input: VaultTransitionInput,
        operation: VaultWALRecord.Operation,
        split: String?,
        state: inout VaultBudgetState,
        nextSequence: inout UInt64
    ) throws(ResearchVaultError) {
        var candidate = state
        try candidate.recordSequence(nextSequence)
        let record = VaultWALRecord.make(
            seq: nextSequence, idempotencyKey: input.idempotencyKey, operation: operation,
            split: split, payloadSHA256: input.payloadSHA256, timestampISO8601: input.timestamp
        )
        try persistTransition(vaultPath: input.vaultPath, nextState: candidate, record: record, state: &state, nextSequence: &nextSequence)
    }

    static func persistTransition(
        vaultPath: String,
        nextState: VaultBudgetState,
        record: VaultWALRecord,
        state: inout VaultBudgetState,
        nextSequence: inout UInt64
    ) throws(ResearchVaultError) {
        let lineData = try VaultWALCodec.encodeLine(record)
        let stateData = try VaultSecurePOSIX.encodeJSON(nextState)
        try VaultSecurePOSIX.appendWALLine(rootPath: vaultPath, relativePath: Self.walFileName, lineData: lineData)
        try VaultSecurePOSIX.writeAtomicFile(rootPath: vaultPath, relativePath: Self.stateFileName, data: stateData)
        state = nextState
        nextSequence = record.seq + 1
    }

    static func collectVaultDigests(vaultRoot: URL, config: SplitPlaneVaultConfig) throws(ResearchVaultError) -> [AttestedArtifactDigest] {
        var digests: [AttestedArtifactDigest] = []
        for split in VaultSplit.allCases {
            let relPath = config.fileName(for: split)
            let fullPath = vaultRoot.appending(path: relPath).path
            var st = stat()
            if Darwin.lstat(fullPath, &st) == 0 {
                let data = try VaultSecurePOSIX.readRegularFile(rootPath: vaultRoot.path, relativePath: relPath, maxBytes: config.maxArtifactBytes)
                digests.append(AttestedArtifactDigest(role: split.rawValue, relativePath: relPath, sha256: RunAttestationManifest.sha256Hex(data), byteCount: Int64(data.count)))
            }
        }
        return digests
    }

    static func collectObservedDigests(vaultRoot: URL, config: SplitPlaneVaultConfig, for expected: [AttestedArtifactDigest]) throws(ResearchVaultError) -> [AttestedArtifactDigest] {
        var observed: [AttestedArtifactDigest] = []
        for entry in expected where VaultSplit(rawValue: entry.role) != nil {
            let data = try VaultSecurePOSIX.readRegularFile(rootPath: vaultRoot.path, relativePath: entry.relativePath, maxBytes: config.maxArtifactBytes)
            observed.append(AttestedArtifactDigest(role: entry.role, relativePath: entry.relativePath, sha256: RunAttestationManifest.sha256Hex(data), byteCount: Int64(data.count)))
        }
        return observed
    }
}

private extension ResearchVaultIO {
    static func collectModelDigests(modelDirectory: URL?) throws(ResearchVaultError) -> (weightsSHA: String, tokenizerSHA: String) {
        let zero = RunAttestationManifest.sha256Hex(Data())
        guard let modelDirectory else { return (zero, zero) }
        let resolvedDir = modelDirectory.resolvingSymlinksInPath().standardizedFileURL
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolvedDir.path, isDirectory: &isDir), isDir.boolValue else {
            throw .invalidConfig("modelDirectory '\(modelDirectory.path)' does not exist")
        }
        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(at: resolvedDir, includingPropertiesForKeys: nil)
        } catch {
            throw .ioFailure("cannot list modelDirectory '\(resolvedDir.path)': \(error.localizedDescription)")
        }
        let weightFiles = entries.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        var weightsHasher = SHA256()
        for file in weightFiles {
            let resolvedFile = file.resolvingSymlinksInPath()
            let digest = try streamSHA256NoFollow(at: resolvedFile.path)
            weightsHasher.update(data: Data("\(file.lastPathComponent):\(digest)\n".utf8))
        }
        let weightsSHA = weightsHasher.finalize().map { String(format: "%02x", $0) }.joined()
        let tokURL = resolvedDir.appending(path: "tokenizer.json").resolvingSymlinksInPath()
        let tokSHA: String
        if FileManager.default.fileExists(atPath: tokURL.path) {
            tokSHA = try streamSHA256NoFollow(at: tokURL.path)
        } else {
            tokSHA = zero
        }
        return (weightsSHA, tokSHA)
    }

    static func streamSHA256NoFollow(at path: String) throws(ResearchVaultError) -> String {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw .pathSecurityViolation("cannot open model artifact '\(path)'") }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .pathSecurityViolation("model artifact '\(path)' is not a regular file")
        }
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        while true {
            let count = buffer.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base, raw.count)
            }
            if count < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("read failed for '\(path)'")
            }
            if count == 0 { break }
            hasher.update(data: Data(buffer[0 ..< count]))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func parseJSONLOrLines(_ data: Data, prefix: String) -> [DecontaminationDocument] {
        let text = String(decoding: data, as: UTF8.self)
        var out: [DecontaminationDocument] = []
        for (idx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed.hasPrefix("{"),
               let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any],
               let body = (obj["text"] as? String) ?? (obj["prompt"] as? String) ?? (obj["problem"] as? String) ?? (obj["question"] as? String) {
                let id = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "\(prefix)-\(idx)"
                out.append(DecontaminationDocument(id: id, text: body))
            } else {
                out.append(DecontaminationDocument(id: "\(prefix)-\(idx)", text: trimmed))
            }
        }
        return out
    }
}
