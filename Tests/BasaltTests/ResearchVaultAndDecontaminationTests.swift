@testable import BasaltCLI
import BasaltCore
import BasaltInference
@testable import BasaltServer
import Darwin
import Foundation
import Testing

private struct VaultTestFixture {
    let root: URL
    let workspaceRoot: URL
    let vaultRoot: URL

    static func make() throws -> VaultTestFixture {
        let base = FileManager.default.temporaryDirectory
            .resolvingSymlinksInPath()
            .appending(path: "basalt-vault-test-\(UUID().uuidString)")
        let ws = base.appending(path: "workspace")
        let vault = base.appending(path: "vault")
        try FileManager.default.createDirectory(at: ws, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: vault, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try Data("{\"text\":\"train sample one\"}\n".utf8).write(to: vault.appending(path: "train.jsonl"))
        try Data("{\"text\":\"val sample one\"}\n".utf8).write(to: vault.appending(path: "val.jsonl"))
        try Data("{\"text\":\"test secret sample\"}\n".utf8).write(to: vault.appending(path: "test.jsonl"))
        try Data("secret workspace token\n".utf8).write(to: ws.appending(path: "secret.jsonl"))
        return VaultTestFixture(root: base, workspaceRoot: ws, vaultRoot: vault)
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: root)
    }
}

private struct MockDecontamEmbeddingEngine: EmbeddingEngine {
    let models: [EmbeddingModelInfo] = [EmbeddingModelInfo(id: "mock/embed", task: .embedding)]

    func embed(_ inputs: [EmbeddingInput], dimensions: Int?, yieldingTo gate: GenerationGate?) async throws(BasaltError) -> Embeddings {
        let vectors: [[Float]] = inputs.map { input in
            guard case .text(let text) = input else { return [1, 0, 0, 0] }
            if text.contains("quantum annealing") || text.contains("planted semantic") {
                return [1, 0, 0, 0]
            }
            return [0, 1, 0, 0]
        }
        return Embeddings(vectors: vectors, promptTokens: inputs.count * 4)
    }

    func rerank(query: String, documents: [String], yieldingTo gate: GenerationGate?) async throws(BasaltError) -> [Double] {
        documents.map { _ in 0.5 }
    }
}

@Suite("Split-Plane Research Vault Security, WAL Recovery, and Attestation (#1212)")
struct ResearchVaultSecurityAndWALTests {
    @Test("Blocks vault inside workspace, .. traversal, direct symlinks, and intermediate directory symlinks")
    func blocksTraversalAndSymlinkEscapes() throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let insideWS = SplitPlaneVaultConfig(vaultRoot: fix.workspaceRoot.appending(path: "nested-vault").path, workspaceRoot: fix.workspaceRoot.path)
        #expect(throws: ResearchVaultError.self) { try insideWS.validate() }

        let dotDot = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path + "/../vault", workspaceRoot: fix.workspaceRoot.path)
        #expect(throws: ResearchVaultError.self) { try dotDot.validate() }

        #expect(throws: ResearchVaultError.self) {
            try VaultSecurePOSIX.readRegularFile(rootPath: fix.vaultRoot.path, relativePath: "../workspace/secret.jsonl", maxBytes: 1024)
        }

        let directSym = fix.vaultRoot.appending(path: "escape.jsonl")
        #expect(Darwin.symlink(fix.workspaceRoot.appending(path: "secret.jsonl").path, directSym.path) == 0)
        #expect(throws: ResearchVaultError.self) {
            try VaultSecurePOSIX.readRegularFile(rootPath: fix.vaultRoot.path, relativePath: "escape.jsonl", maxBytes: 1024)
        }

        let dirSym = fix.vaultRoot.appending(path: "linked_dir")
        #expect(Darwin.symlink(fix.workspaceRoot.path, dirSym.path) == 0)
        #expect(throws: ResearchVaultError.self) {
            try VaultSecurePOSIX.readRegularFile(rootPath: fix.vaultRoot.path, relativePath: "linked_dir/secret.jsonl", maxBytes: 1024)
        }

        let ancestorSym = fix.root.appending(path: "sym_ancestor")
        #expect(Darwin.symlink(fix.workspaceRoot.path, ancestorSym.path) == 0)
        let nestedUnderSym = SplitPlaneVaultConfig(vaultRoot: ancestorSym.appending(path: "nested").path, workspaceRoot: fix.workspaceRoot.path)
        #expect(throws: ResearchVaultError.self) { try nestedUnderSym.validate() }

        let trailingSlashSym = fix.root.appending(path: "sym_leaf")
        #expect(Darwin.symlink(fix.vaultRoot.path, trailingSlashSym.path) == 0)
        let trailingSlashCfg = SplitPlaneVaultConfig(vaultRoot: trailingSlashSym.path + "/", workspaceRoot: fix.workspaceRoot.path)
        #expect(throws: ResearchVaultError.self) { try trailingSlashCfg.validate() }
    }

    @Test("FIFO special file is rejected without blocking via O_NOFOLLOW | O_NONBLOCK and fstat(S_IFREG)")
    func rejectsFIFOWithoutBlocking() throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let fifoPath = fix.vaultRoot.appending(path: "pipe.jsonl").path
        #expect(Darwin.mkfifo(fifoPath, 0o600) == 0)
        #expect(throws: ResearchVaultError.self) {
            try VaultSecurePOSIX.readRegularFile(rootPath: fix.vaultRoot.path, relativePath: "pipe.jsonl", maxBytes: 1024)
        }
    }

    @Test("Enforces monotonic val budget exhaustion, 0o700/0o600 permissions, and single-unseal test.jsonl")
    func valBudgetExhaustionAndDoubleUnseal() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 2)
        let vault = try ResearchVaultIO(config: cfg)

        let v1 = try await vault.readSplit(.val, idempotencyKey: "val-q1")
        #expect(v1.budgetState.valQueriesRemaining == 1)
        #expect(!v1.idempotentReplay)

        let v1Replay = try await vault.readSplit(.val, idempotencyKey: "val-q1")
        #expect(v1Replay.budgetState.valQueriesRemaining == 1)
        #expect(v1Replay.idempotentReplay)

        let v2 = try await vault.readSplit(.val, idempotencyKey: "val-q2")
        #expect(v2.budgetState.valQueriesRemaining == 0)

        await #expect(throws: BasaltError.self) {
            _ = try await vault.readSplit(.val, idempotencyKey: "val-q3")
        }

        let t1 = try await vault.readSplit(.test, idempotencyKey: "unseal-1")
        #expect(t1.budgetState.testUnsealed)
        #expect(t1.budgetState.testUnsealCount == 1)

        await #expect(throws: BasaltError.self) {
            _ = try await vault.readSplit(.test, idempotencyKey: "unseal-1")
        }

        let reopened = try ResearchVaultIO(config: cfg)
        let reopenedState = await reopened.currentBudgetState()
        #expect(reopenedState.valQueriesRemaining == 0)
        #expect(reopenedState.testUnsealed)
        await #expect(throws: BasaltError.self) {
            _ = try await reopened.readSplit(.test, idempotencyKey: "unseal-2")
        }

        var dirStat = Darwin.stat()
        var walStat = Darwin.stat()
        let dirRc = Darwin.lstat(fix.vaultRoot.path, &dirStat)
        let walRc = Darwin.lstat(fix.vaultRoot.appending(path: ResearchVaultIO.walFileName).path, &walStat)
        #expect(dirRc == 0)
        #expect((dirStat.st_mode & 0o777) == 0o700)
        #expect(walRc == 0)
        #expect((walStat.st_mode & 0o777) == 0o600)
    }

    @Test("WAL recovers from torn trailing line and fails closed on middle-line corruption")
    func walTornTrailingRecoveryAndCorruptionFailClosed() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 5)
        let vault = try ResearchVaultIO(config: cfg)
        _ = try await vault.readSplit(.val, idempotencyKey: "q1")

        let walURL = fix.vaultRoot.appending(path: ResearchVaultIO.walFileName)
        let existing = try Data(contentsOf: walURL)
        let torn = existing + Data("{\"seq\":3,\"idempotency_key\":\"partial".utf8)
        try torn.write(to: walURL)

        let decoded = try VaultWALCodec.decodeLog(torn, maxValQueries: 5)
        #expect(decoded.truncatedTrailingBytes > 0)
        #expect(decoded.records.count == 2)
        #expect(decoded.state?.valQueriesRemaining == 4)

        let reopened = try ResearchVaultIO(config: cfg)
        let q2 = try await reopened.readSplit(.val, idempotencyKey: "q2")
        #expect(q2.budgetState.valQueriesRemaining == 3)

        let corruptMid = Data("{\"seq\":1,\"bad\":true}\n".utf8) + existing
        #expect(throws: ResearchVaultError.self) {
            _ = try VaultWALCodec.decodeLog(corruptMid, maxValQueries: 5)
        }
    }

    @Test("SHA-256 RunAttestationManifest verifies intact vault and fails closed on byte tamper")
    func sha256ManifestTamperDetection() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 3)
        let vault = try ResearchVaultIO(config: cfg)
        var req = VaultAttestationRequest(runId: "run-1212", composeYAML: "version: 2\nname: test\n", modelId: "tiny-test")
        req.regMixWeights = ["math": 0.6, "code": 0.4]
        let manifest = try await vault.collectAndWriteAttestation(req)
        try manifest.verifyIntegrity()
        _ = try await vault.verifyAttestation(composeYAML: "version: 2\nname: test\n")

        try Data("{\"text\":\"tampered val\"}\n".utf8).write(to: fix.vaultRoot.appending(path: "val.jsonl"))
        await #expect(throws: BasaltError.self) {
            _ = try await vault.verifyAttestation(composeYAML: "version: 2\nname: test\n")
        }

        let tamperedManifest = RunAttestationManifest(payload: manifest.payload, manifestSHA256: String(repeating: "0", count: 64))
        #expect(throws: ResearchVaultError.self) {
            try tamperedManifest.verifyIntegrity()
        }
    }
}

@Suite("Decontamination Parity, RegMix Simplex, Compose, and MCP Tools (#1212)")
struct DecontaminationAndRegMixTests {
    @Test("Adaptive ~50-byte n-gram parity, minLetters >= 10, >=3 template exclusion, and planted duplicate detection")
    func decontaminationParityAndTemplateExclusion() throws {
        #expect(DecontaminationCore.adaptiveNgramSize(tokenCount: 10, byteCount: 100) == 8)
        #expect(DecontaminationCore.adaptiveNgramSize(tokenCount: 20, byteCount: 80) == 13)

        let template = "please read the following instructions carefully before selecting your final answer from the options"
        let benchmarks = [
            DecontaminationDocument(id: "b0", text: "\(template) alpha beta gamma delta epsilon zeta eta theta iota kappa"),
            DecontaminationDocument(id: "b1", text: "\(template) one two three four five six seven eight nine ten"),
            DecontaminationDocument(id: "b2", text: "\(template) red blue green yellow purple orange black white silver gold"),
            DecontaminationDocument(id: "b_short", text: "ok 123"),
        ]
        var cfg = DecontaminationConfig(maxContaminationPct: 0.0, minLetters: 10, minHashSimilarityThreshold: 0.85)
        cfg.templateExclusionThreshold = 3
        let index = try DecontaminationCore.buildIndex(benchmarks: benchmarks, config: cfg)
        #expect(index.eligibleBenchmarkCount == 3)
        #expect(index.excludedTemplateNgramCount > 0)

        let cleanOnly = [
            DecontaminationDocument(id: "c_template_only", text: "\(template) completely fresh astronomy question about pulsars and quasars"),
            DecontaminationDocument(id: "c_short", text: "ok 123"),
        ]
        let cleanReport = try DecontaminationCore.evaluate(candidates: cleanOnly, index: index)
        #expect(cleanReport.passed)
        #expect(cleanReport.contaminatedCandidateCount == 0)

        let withDuplicate = cleanOnly + [
            DecontaminationDocument(id: "c_dup", text: "prefix text alpha beta gamma delta epsilon zeta eta theta iota kappa suffix"),
        ]
        let dirtyReport = try DecontaminationCore.evaluate(candidates: withDuplicate, index: index)
        #expect(!dirtyReport.passed)
        #expect(dirtyReport.contaminatedCandidateCount == 1)
        #expect(dirtyReport.contaminatedCandidateIndices == [2])
    }

    @Test("EmbeddingEngine decontam bridge and DJ-15 strict weak order comparator")
    func embeddingBridgeAndStrictWeakOrder() async throws {
        let engine = MockDecontamEmbeddingEngine()
        let benchmarks = [
            DecontaminationDocument(id: "b0", text: "solve the quantum annealing optimization problem over binary variables"),
            DecontaminationDocument(id: "b1", text: "summarize the history of medieval maritime trade routes in europe"),
        ]
        let candidates = [
            DecontaminationDocument(id: "c0", text: "completely unrelated baking recipe with flour butter sugar and vanilla"),
            DecontaminationDocument(id: "c1", text: "this is a planted semantic match with distinct phrasing for evaluation"),
        ]
        let cfg = DecontaminationConfig(maxContaminationPct: 0.0, minLetters: 10, minHashSimilarityThreshold: 0.9, embeddingSimilarityThreshold: 0.95)
        let report = try await DecontaminationCore.evaluateWithEngine(candidates: candidates, benchmarks: benchmarks, engine: engine, config: cfg)
        #expect(!report.passed)
        #expect(report.findings.contains { $0.kind == .embeddingCosine && $0.candidateId == "c1" })

        let idx = try DecontaminationCore.buildIndex(benchmarks: benchmarks, embeddings: [[1, 0, 0, 0], [0, 1, 0, 0]], config: cfg)
        let closeVecs: [[Float]] = [[0.9999999, 0.0001, 0, 0], [0.9999998, 0.0002, 0, 0], [0.9999997, 0.0003, 0, 0]]
        let closeCands = (0 ..< 3).map { DecontaminationDocument(id: "close-\($0)", text: "unique candidate document number \($0) with enough letters") }
        let sortedReport = try DecontaminationCore.evaluate(candidates: closeCands, index: idx, candidateEmbeddings: closeVecs)
        for i in 1 ..< sortedReport.findings.count {
            #expect(sortedReport.findings[i - 1].score >= sortedReport.findings[i].score)
        }
    }

    @Test("RegMix simplex projection sum == 1.0, DoReMi step, uniquingKeysWith:, and non-finite/zero-norm guards")
    func regMixSimplexAndGuards() throws {
        let projected = try RegMixSolver.projectOntoSimplex([2.4, -0.5, 1.1, 0.3])
        #expect(projected.reduce(0.0, +) == 1.0)
        #expect(projected.allSatisfy { $0 >= 0.0 && $0.isFinite })

        #expect(throws: RegMixError.self) { _ = try RegMixSolver.projectOntoSimplex([1.0, .nan]) }
        #expect(throws: RegMixError.self) { _ = try RegMixSolver.projectOntoSimplex([.infinity, 0.5]) }

        let observations = [
            RegMixObservation(weights: [0.8, 0.1, 0.1], loss: 1.1),
            RegMixObservation(weights: [0.1, 0.8, 0.1], loss: 2.6),
            RegMixObservation(weights: [0.1, 0.1, 0.8], loss: 1.9),
            RegMixObservation(weights: [0.4, 0.3, 0.3], loss: 1.7),
        ]
        let solved = try RegMixSolver.solve(domainNames: ["code", "web", "math"], observations: observations)
        #expect(solved.optimalWeights.reduce(0.0, +) == 1.0)
        #expect(solved.optimalWeights[0] > solved.optimalWeights[1])
        #expect(solved.weightsByDomain.count == 3)

        #expect(throws: RegMixError.self) {
            _ = try RegMixSolver.solve(domainNames: ["dup", "dup"], observations: observations)
        }
        #expect(throws: RegMixError.self) {
            _ = try RegMixSolver.fitRidgeRegression(observations: [RegMixObservation(weights: [0, 0], loss: 1.0)], domainCount: 2)
        }

        let doremi = try RegMixSolver.stepDoReMi(currentWeights: [0.5, 0.5], domainLosses: [2.2, 1.5], referenceLosses: [1.5, 1.5])
        #expect(doremi.reduce(0.0, +) == 1.0)
        #expect(doremi[0] > doremi[1])
    }

    @Test("Compose vault/attestation validator and MCP decontaminate_corpus / research_vault_eval handlers")
    func composeAndMCPResearchVaultHandlers() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        #expect(ComposeSchema.vaultFields.contains { $0.name == "max_val_queries" })
        #expect(ComposeSchema.attestationFields.contains { $0.name == "verify_on_load" })

        let dummySpec = ComposeSpec(name: "test", models: [:], answer: "local")
        let validVault = ResearchVaultComposeSpec(root: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 5)
        let badVault = ResearchVaultComposeSpec(root: fix.workspaceRoot.appending(path: "bad").path, workspaceRoot: fix.workspaceRoot.path)
        #expect(dummySpec.researchVaultIssues(vault: validVault, attestation: RunAttestationComposeSpec()).isEmpty)
        #expect(!dummySpec.researchVaultIssues(vault: badVault, attestation: nil).isEmpty)

        #expect(MCPToolCatalog.decontaminateCorpusDescriptor.name == "decontaminate_corpus")
        #expect(MCPToolCatalog.researchVaultEvalDescriptor.name == "research_vault_eval")

        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: ScriptedResearchEngine([])))
            .withResearchTools(true)
            .withEmbeddings(MockDecontamEmbeddingEngine())

        let decontamRes = try await server.decontaminateCorpus([
            "candidates": ["completely clean astronomy essay about neutron stars and black holes"],
            "benchmarks": ["solve the quantum annealing optimization problem over binary variables"],
            "useEmbeddings": true,
        ])
        #expect(decontamRes.isError == nil)

        let evalRes = try await server.researchVaultEval([
            "vaultRoot": fix.vaultRoot.path,
            "workspaceRoot": fix.workspaceRoot.path,
            "split": "val",
            "idempotencyKey": "mcp-val-1",
            "maxValQueries": 4,
            "regMixDomains": ["code", "math"],
            "regMixObservations": [
                ["weights": [0.9, 0.1], "loss": 1.0],
                ["weights": [0.1, 0.9], "loss": 2.0],
            ],
        ], allowedRoots: [fix.root])
        #expect(evalRes.isError == nil)
        #expect(evalRes.content.first?["text"]?.contains("\"val_queries_remaining\":3") == true)

        await #expect(throws: MCPFailure.self) {
            _ = try await server.researchVaultEval([
                "vaultRoot": fix.vaultRoot.path,
                "workspaceRoot": fix.workspaceRoot.path,
                "split": "val",
            ])
        }
        await #expect(throws: MCPFailure.self) {
            _ = try await server.researchVaultEval([
                "vaultRoot": fix.vaultRoot.path,
                "workspaceRoot": fix.workspaceRoot.path,
                "split": "val",
            ], allowedRoots: [fix.vaultRoot])
        }
    }
}

@Suite("Research Vault Audit Regression Tests (#1212)")
struct ResearchVaultAuditRegressionTests {
    @Test("Torn-tail recovery never rolls back testUnsealed and fails closed on empty WAL, missing WAL, or symlinked state")
    func stateAheadOfWALAndSymlinkStateFailClosed() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 4)
        let vault = try ResearchVaultIO(config: cfg)
        _ = try await vault.readSplit(.test, idempotencyKey: "unseal-once")

        let walURL = fix.vaultRoot.appending(path: ResearchVaultIO.walFileName)
        let stateURL = fix.vaultRoot.appending(path: ResearchVaultIO.stateFileName)
        let walText = String(decoding: try Data(contentsOf: walURL), as: UTF8.self)
        let firstLine = String(walText.split(separator: "\n").first ?? "") + "\n{\"seq\":2,\"partial"
        try Data(firstLine.utf8).write(to: walURL)

        #expect(throws: BasaltError.self) { _ = try ResearchVaultIO(config: cfg) }
        let preservedState = try JSONDecoder().decode(VaultBudgetState.self, from: Data(contentsOf: stateURL))
        #expect(preservedState.testUnsealed)

        try Data().write(to: walURL)
        #expect(throws: BasaltError.self) { _ = try ResearchVaultIO(config: cfg) }

        try FileManager.default.removeItem(at: walURL)
        #expect(throws: BasaltError.self) { _ = try ResearchVaultIO(config: cfg) }

        try FileManager.default.removeItem(at: stateURL)
        #expect(Darwin.symlink(fix.workspaceRoot.appending(path: "secret.jsonl").path, stateURL.path) == 0)
        #expect(throws: BasaltError.self) { _ = try ResearchVaultIO(config: cfg) }
    }

    @Test("Namespaces idempotency keys by operation so unsealTest key cannot replay as queryVal")
    func crossOperationIdempotencyKeyNamespace() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 2)
        let vault = try ResearchVaultIO(config: cfg)
        let testRes = try await vault.readSplit(.test, idempotencyKey: "shared-op-key")
        #expect(testRes.budgetState.testUnsealed)

        let valRes = try await vault.readSplit(.val, idempotencyKey: "shared-op-key")
        #expect(!valRes.idempotentReplay)
        #expect(valRes.budgetState.valQueriesRemaining == 1)

        let valReplay = try await vault.readSplit(.val, idempotencyKey: "shared-op-key")
        #expect(valReplay.idempotentReplay)
        #expect(valReplay.budgetState.valQueriesRemaining == 1)
    }

    @Test("Rejects duplicate JSON keys on state/manifest, non-finite regMixWeights, and unreadable model directory")
    func duplicateJSONKeysRegMixFinitenessAndModelDirError() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 3)
        let vault = try ResearchVaultIO(config: cfg)
        var req = VaultAttestationRequest(runId: "run-dup", composeYAML: "version: 2\n", modelId: "tiny")
        req.regMixWeights = ["math": .nan]
        await #expect(throws: BasaltError.self) { _ = try await vault.collectAndWriteAttestation(req) }

        req.regMixWeights = ["math": 0.5, "code": 0.5]
        _ = try await vault.collectAndWriteAttestation(req)

        let manifestURL = fix.vaultRoot.appending(path: ResearchVaultIO.manifestFileName)
        let manifestStr = String(decoding: try Data(contentsOf: manifestURL), as: UTF8.self)
        let dupManifest = manifestStr.replacingOccurrences(of: "\"manifest_sha256\":", with: "\"dup\":1,\"dup\":2,\"manifest_sha256\":")
        try Data(dupManifest.utf8).write(to: manifestURL)
        await #expect(throws: BasaltError.self) { _ = try await vault.verifyAttestation() }

        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: ScriptedResearchEngine([]))).withResearchTools(true)
        await #expect(throws: MCPFailure.self) {
            _ = try await server.researchVaultEval([
                "vaultRoot": fix.vaultRoot.path,
                "workspaceRoot": fix.workspaceRoot.path,
                "split": "val",
                "verifyManifest": true,
            ], allowedRoots: [fix.root])
        }

        if Darwin.geteuid() != 0 {
            let lockedDir = fix.root.appending(path: "locked-model")
            try FileManager.default.createDirectory(at: lockedDir, withIntermediateDirectories: true)
            #expect(Darwin.chmod(lockedDir.path, 0o000) == 0)
            defer { _ = Darwin.chmod(lockedDir.path, 0o700) }
            var badDirReq = VaultAttestationRequest(runId: "run-dir-err", modelDirectory: lockedDir)
            badDirReq.regMixWeights = ["math": 1.0]
            await #expect(throws: BasaltError.self) { _ = try await vault.collectAndWriteAttestation(badDirReq) }
        }

        let stateURL = fix.vaultRoot.appending(path: ResearchVaultIO.stateFileName)
        let dupState = #"{"applied_keys":[],"applied_keys":[],"epoch":0,"last_sequence":1,"max_val_queries":3,"test_unseal_count":0,"test_unsealed":false,"val_queries_remaining":3,"val_queries_used":0}"#
        try Data(dupState.utf8).write(to: stateURL)
        #expect(throws: BasaltError.self) { _ = try ResearchVaultIO(config: cfg) }
    }

    private func runConcurrentEval(
        server: MCPServer,
        fix: VaultTestFixture,
        split: String,
        count: Int
    ) async -> [Bool] {
        let vaultPath = fix.vaultRoot.path
        let wsPath = fix.workspaceRoot.path
        let allowed = [fix.root]
        return await withTaskGroup(of: Bool.self) { group in
            for idx in 0 ..< count {
                group.addTask {
                    do {
                        _ = try await server.researchVaultEval([
                            "vaultRoot": vaultPath,
                            "workspaceRoot": wsPath,
                            "split": split,
                            "idempotencyKey": "conc-\(split)-\(idx)",
                            "maxValQueries": 4,
                        ], allowedRoots: allowed)
                        return true
                    } catch {
                        return false
                    }
                }
            }
            var results: [Bool] = []
            for await ok in group { results.append(ok) }
            return results
        }
    }

    @Test("Serializes concurrent MCP researchVaultEval calls and prevents WAL, budget, and double-unseal races")
    func concurrentResearchVaultEvalSerialization() async throws {
        let fix = try VaultTestFixture.make()
        defer { fix.cleanup() }

        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: ScriptedResearchEngine([]))).withResearchTools(true)
        let valOutcomes = await runConcurrentEval(server: server, fix: fix, split: "val", count: 6)
        #expect(valOutcomes.filter { $0 }.count == 4)
        #expect(valOutcomes.filter { !$0 }.count == 2)

        let testOutcomes = await runConcurrentEval(server: server, fix: fix, split: "test", count: 4)
        #expect(testOutcomes.filter { $0 }.count == 1)
        #expect(testOutcomes.filter { !$0 }.count == 3)

        let cfg = SplitPlaneVaultConfig(vaultRoot: fix.vaultRoot.path, workspaceRoot: fix.workspaceRoot.path, maxValQueries: 4)
        let reopened = try ResearchVaultIO(config: cfg)
        let finalState = await reopened.currentBudgetState()
        #expect(finalState.valQueriesUsed == 4)
        #expect(finalState.valQueriesRemaining == 0)
        #expect(finalState.testUnsealed)
        #expect(finalState.lastSequence == 6)
    }

    @Test("Compose relativeResearchVault resolves dot and bare relative paths against compose base")
    func composeRelativeResearchVaultResolvesDotAndBareRelativePaths() throws {
        let base = URL(fileURLWithPath: "/private/tmp/project-dir", isDirectory: true)
        var spec = ComposeSpec(name: "vault-rel", models: [:], answer: "local")
        spec.vault = ResearchVaultComposeSpec(root: "vault-out", workspaceRoot: ".")
        spec.attestation = RunAttestationComposeSpec(manifestPath: "manifests/attestation.json")
        let resolved = ComposeFile.relativeResearchVault(spec, base: base)
        #expect(resolved.vault?.root == "/private/tmp/project-dir/vault-out")
        #expect(resolved.vault?.workspaceRoot == "/private/tmp/project-dir")
        #expect(resolved.attestation?.manifestPath == "/private/tmp/project-dir/manifests/attestation.json")
    }
}
