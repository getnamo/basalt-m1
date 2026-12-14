import BasaltCore
import Darwin
import Foundation

struct ResearchVaultEvalOutput: Encodable, Sendable {
    let split: String
    let sha256: String
    let lineCount: Int
    let idempotentReplay: Bool
    let budgetState: VaultBudgetState
    let manifestVerified: Bool
    let regMixResult: RegMixResult?

    enum CodingKeys: String, CodingKey {
        case split, sha256, lineCount = "line_count", idempotentReplay = "idempotent_replay"
        case budgetState = "budget_state", manifestVerified = "manifest_verified", regMixResult = "regmix_result"
    }
}

extension MCPServer {
    func decontaminateCorpus(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try DecontaminateCorpusMCPRequest(mcp: args)
        let engine: (any EmbeddingEngine)?
        if request.useEmbeddings {
            guard let configured = embeddings else {
                throw .invalidParams("decontaminate_corpus: embedding engine is not configured on this server")
            }
            engine = configured
        } else {
            engine = nil
        }
        let report: DecontaminationReport
        do throws(BasaltError) {
            report = try await DecontaminationCore.evaluateWithEngine(
                candidates: request.candidates,
                benchmarks: request.benchmarks,
                engine: engine,
                config: request.config
            )
        } catch {
            throw MCPFailure(error)
        }
        return try Self.encodeResearchVaultJSON(report, isError: !report.passed)
    }

    var researchVaultAllowedRoots: [URL] {
        Self.vaultAllowedRoots(harnessRoots: harnessRoots)
    }

    func researchVaultEval(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await researchVaultEval(args, allowedRoots: researchVaultAllowedRoots)
    }

    func researchVaultEval(_ args: [String: Any]?, allowedRoots: [URL]) async throws(MCPFailure) -> ToolResult {
        let request = try ResearchVaultEvalMCPRequest(mcp: args)
        let canonicalAllowed = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
        let output: ResearchVaultEvalOutput
        do throws(ResearchVaultError) {
            let (vaultURL, workspaceURL) = try VaultSecurePOSIX.canonicalizeAndCheckOutsideWorkspace(
                vaultRoot: request.config.vaultRoot,
                workspaceRoot: request.config.workspaceRoot
            )
            try Self.verifyAllowedRoots(vaultURL: vaultURL, workspaceURL: workspaceURL, canonicalAllowedRoots: canonicalAllowed)
            let regMix = try Self.solveOptionalRegMix(request)
            output = try await VaultSecurePOSIX.withVaultLane(vaultPath: vaultURL.path) { () throws(ResearchVaultError) -> ResearchVaultEvalOutput in
                let (realVault, realWorkspace) = try VaultSecurePOSIX.ensureVaultDirectory(vaultURL, outsideWorkspace: workspaceURL)
                try Self.verifyAllowedRoots(vaultURL: realVault, workspaceURL: realWorkspace, canonicalAllowedRoots: canonicalAllowed)
                return try VaultSecurePOSIX.withAdvisoryFileLock(vaultPath: realVault.path) { () throws(ResearchVaultError) -> ResearchVaultEvalOutput in
                    try Self.executeVaultEvalLocked(vaultPath: realVault.path, request: request, regMix: regMix)
                }
            }
        } catch {
            throw MCPFailure(error.asBasaltError)
        }
        return try Self.encodeResearchVaultJSON(output, isError: false)
    }
}

private extension MCPServer {
    static let walFile = VaultSecurePOSIX.walFileName
    static let stateFile = VaultSecurePOSIX.stateFileName

    static func vaultAllowedRoots(
        harnessRoots: [URL],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        var roots = VerifyPathPolicy.defaultAllowedRoots(environment: environment) + harnessRoots
        if let env = environment["BASALT_VAULT_ALLOWED_ROOTS"], !env.isEmpty {
            for part in env.split(separator: ":") {
                let trimmed = String(part).trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    roots.append(URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath))
                }
            }
        }
        return roots
    }

    static func verifyAllowedRoots(
        vaultURL: URL,
        workspaceURL: URL,
        canonicalAllowedRoots: [String]
    ) throws(ResearchVaultError) {
        guard !canonicalAllowedRoots.isEmpty else {
            throw .pathSecurityViolation("research_vault_eval denied because no allowedRoots are configured")
        }
        guard VerifyPathPolicy.isContained(vaultURL.path, under: canonicalAllowedRoots) else {
            throw .pathSecurityViolation("vaultRoot '\(vaultURL.path)' is outside server allowedRoots")
        }
        guard VerifyPathPolicy.isContained(workspaceURL.path, under: canonicalAllowedRoots) else {
            throw .pathSecurityViolation("workspaceRoot '\(workspaceURL.path)' is outside server allowedRoots")
        }
    }

    static func encodeResearchVaultJSON<T: Encodable>(_ value: T, isError: Bool) throws(MCPFailure) -> ToolResult {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        do {
            let data = try encoder.encode(value)
            guard let text = String(data: data, encoding: .utf8) else { throw MCPFailure.internalError("UTF-8 encoding failed") }
            return ToolResult.text(text, isError: isError)
        } catch let failure as MCPFailure {
            throw failure
        } catch {
            throw .internalError("JSON encoding failed: \(error.localizedDescription)")
        }
    }
}

private extension MCPServer {
    static func executeVaultEvalLocked(
        vaultPath: String,
        request: ResearchVaultEvalMCPRequest,
        regMix: RegMixResult?
    ) throws(ResearchVaultError) -> ResearchVaultEvalOutput {
        var (state, nextSeq) = try VaultSecurePOSIX.recoverOrInitializeState(
            vaultPath: vaultPath,
            config: request.config,
            timestamp: ISO8601DateFormatter().string(from: Date())
        )
        try preflightSplit(split: request.split, key: request.idempotencyKey, state: state)
        let data = try VaultSecurePOSIX.readRegularFile(
            rootPath: vaultPath,
            relativePath: request.config.fileName(for: request.split),
            maxBytes: request.config.maxArtifactBytes
        )
        let sha = RunAttestationManifest.sha256Hex(data)
        let replayed = try commitSplitAccess(
            vaultPath: vaultPath,
            split: request.split,
            key: request.idempotencyKey,
            sha256: sha,
            state: &state,
            nextSeq: &nextSeq
        )
        var manifestVerified = false
        if request.verifyManifest {
            try verifyVaultManifest(vaultPath: vaultPath, request: request)
            manifestVerified = true
        }
        return ResearchVaultEvalOutput(
            split: request.split.rawValue,
            sha256: sha,
            lineCount: data.split(separator: 0x0A).count,
            idempotentReplay: replayed,
            budgetState: state,
            manifestVerified: manifestVerified,
            regMixResult: regMix
        )
    }

    static func preflightSplit(split: VaultSplit, key: String, state: VaultBudgetState) throws(ResearchVaultError) {
        if split == .train { return }
        var probe = state
        let event: VaultBudgetEvent = split == .val ? .queryVal(idempotencyKey: key) : .unsealTest(idempotencyKey: key)
        _ = try probe.apply(event)
    }

    static func commitSplitAccess(
        vaultPath: String,
        split: VaultSplit,
        key: String,
        sha256: String,
        state: inout VaultBudgetState,
        nextSeq: inout UInt64
    ) throws(ResearchVaultError) -> Bool {
        if split == .train { return false }
        var candidate = state
        let event: VaultBudgetEvent = split == .val ? .queryVal(idempotencyKey: key) : .unsealTest(idempotencyKey: key)
        let transitioned = try candidate.apply(event, sequence: nextSeq)
        if !transitioned { return true }
        let op: VaultWALRecord.Operation = split == .val ? .queryVal : .unsealTest
        let rec = VaultWALRecord.make(
            seq: nextSeq, idempotencyKey: key, operation: op, split: split.rawValue,
            payloadSHA256: sha256, timestampISO8601: ISO8601DateFormatter().string(from: Date())
        )
        try VaultSecurePOSIX.appendWALLine(rootPath: vaultPath, relativePath: walFile, lineData: try VaultWALCodec.encodeLine(rec))
        try VaultSecurePOSIX.writeAtomicFile(rootPath: vaultPath, relativePath: stateFile, data: try VaultSecurePOSIX.encodeJSON(candidate))
        state = candidate
        nextSeq += 1
        return false
    }

    static func verifyVaultManifest(vaultPath: String, request: ResearchVaultEvalMCPRequest) throws(ResearchVaultError) {
        let data = try VaultSecurePOSIX.readRegularFile(rootPath: vaultPath, relativePath: request.manifestPath, maxBytes: request.config.maxArtifactBytes)
        let manifest = try VaultSecurePOSIX.decodeVaultJSON(RunAttestationManifest.self, from: data, prefix: "attestation_manifest") {
            .manifestTampered("cannot decode manifest: \($0)")
        }
        try manifest.verifyIntegrity()
        var observed: [AttestedArtifactDigest] = []
        for entry in manifest.payload.datasetDigests where VaultSplit(rawValue: entry.role) != nil {
            let splitData = try VaultSecurePOSIX.readRegularFile(rootPath: vaultPath, relativePath: entry.relativePath, maxBytes: request.config.maxArtifactBytes)
            observed.append(AttestedArtifactDigest(role: entry.role, relativePath: entry.relativePath, sha256: RunAttestationManifest.sha256Hex(splitData), byteCount: Int64(splitData.count)))
        }
        try RunAttestationManifest.verifyAgainstObserved(manifest: manifest, observedDigests: observed, composeSHA256: request.composeSHA256)
    }

    static func solveOptionalRegMix(_ request: ResearchVaultEvalMCPRequest) throws(ResearchVaultError) -> RegMixResult? {
        guard let domains = request.regMixDomains, let obs = request.regMixObservations else { return nil }
        do throws(RegMixError) {
            return try RegMixSolver.solve(domainNames: domains, observations: obs)
        } catch {
            throw .invalidConfig(error.localizedDescription)
        }
    }
}
