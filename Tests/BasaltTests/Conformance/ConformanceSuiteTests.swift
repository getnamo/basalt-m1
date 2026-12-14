import ArgumentParser
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum ConformanceTestFixture {
    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    static let defaultTLVs: [BSLTTLVEntry] = [
        BSLTTLVEntry(type: .defaultYAMLProfile, value: Data("container: bslt\n".utf8)),
    ]
    static let defaultValues: [Float] = [1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, 0.75]

    static func writeSignedBSLT(
        to url: URL,
        key: Curve25519.Signing.PrivateKey = Curve25519.Signing.PrivateKey(),
        tlvs: [BSLTTLVEntry] = defaultTLVs,
        values: [Float] = defaultValues
    ) throws -> (manifest: BSLTArtifactManifest, key: Curve25519.Signing.PrivateKey) {
        let raw = values.withUnsafeBytes { Data($0) }
        let tensors = [BSLTTensorInput(name: "layer0.weight", dtype: .float32, shape: [2, 4], data: raw)]
        let manifest = try BSLTWriter.write(to: url, tlvs: tlvs, tensors: tensors, signingKey: key)
        return (manifest, key)
    }

    static func makeSafetensorsCheckpoint(in dir: URL, lockfilePolicy: LockfileMismatchPolicy = .strictFail) throws -> (lockURL: URL, lockfile: BasaltLockfile) {
        let cfg: [String: Any] = ["model_type": "qwen3", "quantization": ["bits": 4, "group_size": 64]]
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys]).write(to: dir.appending(component: "config.json"))
        let payload = Data((0 ..< 64).map { UInt8($0 & 0xFF) })
        let hdr: [String: Any] = ["w": ["dtype": "U32", "shape": [4, 4], "data_offsets": [0, payload.count]]]
        let hdrData = try JSONSerialization.data(withJSONObject: hdr, options: [.sortedKeys])
        var shard = Data()
        var lenLE = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { shard.append(contentsOf: $0) }
        shard.append(hdrData)
        shard.append(payload)
        try shard.write(to: dir.appending(component: "model.safetensors"))

        let kernels = ["attention:standard"]
        let bits = ["default": 4.0]
        let manifestSHA = try LockfileVerifier.computeManifestSHA256(
            directory: dir,
            modelID: "tiny-conf",
            requiredKernels: kernels,
            perLayerMinBitwidth: bits,
            maxTieredKVTier: 0
        )
        let exp = LockedPlanExpectation(
            manifestSHA256: manifestSHA,
            minAvailableUMABytes: 1024,
            requiredKernels: kernels,
            perLayerMinBitwidth: bits,
            maxTieredKVTier: 0
        )
        let lockfile = try LockfileVerifier.generate(directory: dir, modelID: "tiny-conf", expectation: exp, policy: lockfilePolicy)
        let lockURL = dir.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL, under: dir)
        return (lockURL, lockfile)
    }
}

private struct ConformanceByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let body = Array(text.utf8).map { Int($0) % 245 }
        return addSpecialTokens ? [253] + body : body
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            if skipSpecialTokens, id >= 245 { return nil }
            return (0 ... 244).contains(id) ? UInt8(id) : nil
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        switch token {
        case "<bos>": 253
        case "<eos>": 254
        default: nil
        }
    }

    func convertIdToToken(_ id: Int) -> String? {
        switch id {
        case 253: "<bos>"
        case 254: "<eos>"
        default: (0 ... 244).contains(id) ? String(decoding: [UInt8(id)], as: UTF8.self) : nil
        }
    }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { "<unk>" }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) } + [254]
    }
}

private struct ConformanceLeakyVerifyRunner: VerifySequenceRunner {
    let vocabSize: Int
    let prefixThreshold: Int
    private let base: LanguageModelVerifyRunner

    init(model: any LanguageModel, prefixThreshold: Int) {
        self.base = LanguageModelVerifyRunner(model: model)
        self.vocabSize = base.vocabSize
        self.prefixThreshold = prefixThreshold
    }

    func makeCaches() throws -> [any KVCache] { try base.makeCaches() }

    func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray {
        let out = try base.forward(tokens: tokens, cache: cache, state: &state)
        guard tokens.count > prefixThreshold else { return out }
        var rows = [Float](repeating: 0, count: tokens.count * vocabSize)
        for pos in 0 ..< (tokens.count - 1) {
            rows[pos * vocabSize + tokens[pos + 1]] = 18.0
        }
        return MLXArray(rows, [1, tokens.count, vocabSize])
    }
}

@Suite("BSL-402 Automated Day-0 Conformance Suite (#1227)", .serialized)
struct ConformanceSuiteTests {
    @Test("Valid signed .bslt passes conformance, records unprivileged null energy, 4K/32K/128K tiers, and deterministic JSON/Markdown")
    func validArtifactPassAndDeterminism() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-pass")
        defer { try? FileManager.default.removeItem(at: dir) }

        let (_, _) = try ConformanceTestFixture.makeSafetensorsCheckpoint(in: dir)
        let lockData = try Data(contentsOf: dir.appending(component: BasaltLockfile.defaultFileName))
        let lockTLV = BSLTTLVEntry(type: .basaltLockDigest, value: Data(("sha256:" + CanonicalManifestDigest.sha256Hex(of: lockData)).utf8))
        let bsltURL = dir.appending(component: "model.bslt")
        let (_, key) = try ConformanceTestFixture.writeSignedBSLT(to: bsltURL, tlvs: [lockTLV])

        var options = ConformanceRunOptions(artifactURL: bsltURL, expectedPublicKey: key.publicKey)
        options.thresholds = ConformanceThresholds(requireSignature: true)
        var overrides = ConformanceProbeOverrides()
        overrides.referenceLogitRows = [[3.0, 1.0, -1.0, 0.5]]
        overrides.candidateLogitRows = [[2.99, 1.01, -0.99, 0.49]]

        let report1 = await ConformanceRunner.run(options: options, overrides: overrides)
        let report2 = await ConformanceRunner.run(options: options, overrides: overrides)
        #expect(report1.passed)
        #expect(report1.exitCode == .passed)
        #expect(report1.gates.count == 6)
        #expect(report1.gates.allSatisfy { $0.passed })
        #expect(report1.scorecard.bslt.signed)
        #expect(report1.scorecard.bslt.pageSize == 16_384)
        #expect(report1.scorecard.contextTiers.map(\.tier) == ["4K", "32K", "128K"])
        #expect(report1.scorecard.energy.joulesPerToken == nil)
        #expect(report1.scorecard.energy.status == .unavailableUnprivileged)

        let json1 = try report1.canonicalJSONData()
        let json2 = try report2.canonicalJSONData()
        #expect(json1 == json2)
        let jsonText = String(decoding: json1, as: UTF8.self)
        #expect(!jsonText.contains("\\/"))
        let md = report1.renderMarkdown()
        #expect(md.contains("PASS") && md.contains("4K") && md.contains("32K") && md.contains("128K"))
        #expect(md.contains("unavailable_unprivileged"))
    }

    @Test("Measured energy override records joulesPerToken and measured status")
    func measuredEnergyInjection() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-energy")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bsltURL = dir.appending(component: "model.bslt")
        _ = try ConformanceTestFixture.writeSignedBSLT(to: bsltURL)

        var overrides = ConformanceProbeOverrides()
        overrides.energyProvider = { ConformanceEnergyMetric(joulesPerToken: 0.42, status: .measured) }
        let report = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: bsltURL), overrides: overrides)
        #expect(report.passed)
        #expect(report.scorecard.energy.joulesPerToken == 0.42)
        #expect(report.scorecard.energy.status == .measured)
        #expect(report.renderMarkdown().contains("0.4200 J/tok"))
    }

    @Test("Typed non-zero exit codes for alignment, payload tamper, signature tamper, and lock mismatch")
    func typedExitCodesContainerAndLockFailures() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-codes")
        defer { try? FileManager.default.removeItem(at: dir) }

        let badAlignURL = dir.appending(component: "bad-align.bslt")
        try Data("BAD_MAGIC_TRUNCATED".utf8).write(to: badAlignURL)
        let alignReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: badAlignURL))
        #expect(!alignReport.passed)
        #expect(alignReport.exitCode == .alignmentFailure)
        #expect(alignReport.exitCode.rawValue == 10)

        let signedURL = dir.appending(component: "signed.bslt")
        let (manifest, key) = try ConformanceTestFixture.writeSignedBSLT(to: signedURL)
        let original = try Data(contentsOf: signedURL)

        var payloadTampered = original
        payloadTampered[Int(manifest.tensors[0].dataOffset)] ^= 0x01
        let payloadTamperURL = dir.appending(component: "tamper-payload.bslt")
        try payloadTampered.write(to: payloadTamperURL)
        let payloadReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: payloadTamperURL, expectedPublicKey: key.publicKey))
        #expect(payloadReport.exitCode == .signatureFailure)
        #expect(payloadReport.exitCode.rawValue == 11)

        var sigTampered = original
        sigTampered[Int(manifest.header.trailerOffset) + 80] ^= 0xFF
        let sigTamperURL = dir.appending(component: "tamper-sig.bslt")
        try sigTampered.write(to: sigTamperURL)
        let sigReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: sigTamperURL, expectedPublicKey: key.publicKey))
        #expect(sigReport.exitCode == .signatureFailure)

        let (lockURL, _) = try ConformanceTestFixture.makeSafetensorsCheckpoint(in: dir)
        var shardBytes = try Data(contentsOf: dir.appending(component: "model.safetensors"))
        shardBytes[shardBytes.count - 1] ^= 0x5A
        try shardBytes.write(to: dir.appending(component: "model.safetensors"))
        let lockReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: signedURL, lockfileURL: lockURL))
        #expect(lockReport.exitCode == .lockFailure)
        #expect(lockReport.exitCode.rawValue == 12)
    }

    @Test("Typed non-zero exit codes for #1208 invariant violation, SQNR/KL accuracy failure, and KV stability failure")
    func typedExitCodesInvariantAccuracyAndKV() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-gates")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bsltURL = dir.appending(component: "model.bslt")
        _ = try ConformanceTestFixture.writeSignedBSLT(to: bsltURL)

        var invOverrides = ConformanceProbeOverrides()
        invOverrides.invariantProbe = ConformanceInvariantProbe(
            documentScores: [BPBMath.DocumentScore(nllNats: 10.0, utf8Bytes: 16)],
            isolatedPrefixBPB: 1.50,
            prefixWithFutureBPB: 1.20,
            isolatedBPB: 1.50,
            packedBPB: 1.50
        )
        let invReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: bsltURL), overrides: invOverrides)
        #expect(invReport.exitCode == .invariantFailure)
        #expect(invReport.exitCode.rawValue == 13)

        var accOverrides = ConformanceProbeOverrides()
        accOverrides.referenceLogitRows = [[5.0, 0.0, -5.0, -5.0]]
        accOverrides.candidateLogitRows = [[-5.0, 5.0, 0.0, 0.0]]
        let accReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: bsltURL), overrides: accOverrides)
        #expect(accReport.exitCode == .accuracyFailure)
        #expect(accReport.exitCode.rawValue == 14)

        var kvOverrides = ConformanceProbeOverrides()
        kvOverrides.kvSchedulerConfig = AdaptiveKVSchedulerConfig(
            nominalPrefillChunkFraction: 0.25,
            elevatedPrefillChunkFraction: 0.75,
            criticalPrefillChunkFraction: 1.0
        )
        let kvReport = await ConformanceRunner.run(options: ConformanceRunOptions(artifactURL: bsltURL), overrides: kvOverrides)
        #expect(kvReport.exitCode == .kvStabilityFailure)
        #expect(kvReport.exitCode.rawValue == 15)
    }
}

@Suite("BSL-402 Conformance CLI, #1208 Delegation & Day-0 Workflow (#1227)", .serialized)
struct ConformanceSuiteCLITests {
    @Test("Delegates #1208 causality and packed-isolation checks to VerifyCore / VerifyCausalityProbe on TinyModel")
    func verifyCore1208DelegationOnTinyModel() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-1208")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bsltURL = dir.appending(component: "tiny.bslt")
        _ = try ConformanceTestFixture.writeSignedBSLT(to: bsltURL)

        let model = try TinyModel.make(.qwen3Small)
        let tok = ConformanceByteTokenizer()
        let causalRunner = LanguageModelVerifyRunner(model: model)
        var options = ConformanceRunOptions(artifactURL: bsltURL)
        options.documents = ["Basalt conformance probe 1234567890", "Second isolated document abcdefghij"]

        let passReport = await ConformanceRunner.run(options: options, verifyRunner: causalRunner, tokenizer: tok)
        #expect(passReport.passed)
        #expect(passReport.scorecard.invariants.canonicalBPB != nil)
        #expect(passReport.scorecard.invariants.causalityGain != nil)

        let leakyRunner = ConformanceLeakyVerifyRunner(model: model, prefixThreshold: 16)
        let failReport = await ConformanceRunner.run(options: options, verifyRunner: leakyRunner, tokenizer: tok)
        #expect(!failReport.passed)
        #expect(failReport.exitCode == .invariantFailure)
    }

    @Test("ConformanceCommand parses CLI options, rejects traversal paths, writes scorecards, and throws ExitCode on failure")
    func conformanceCommandCLIAndScorecardFiles() async throws {
        let dir = try ConformanceTestFixture.makeTempDir("conf-cli")
        defer { try? FileManager.default.removeItem(at: dir) }
        let bsltURL = dir.appending(component: "model.bslt")
        _ = try ConformanceTestFixture.writeSignedBSLT(to: bsltURL)
        let outDir = dir.appending(component: "out")

        let parsed = try ConformanceCommand.Run.parse([
            bsltURL.path,
            "--reference", "org/ref-model",
            "--lock", dir.appending(component: "basalt.lock.json").path,
            "--out-dir", outDir.path,
            "--format", "both",
            "--require-signature",
        ])
        #expect(parsed.artifact == bsltURL.path)
        #expect(parsed.reference == "org/ref-model")
        #expect(parsed.format == .both)
        #expect(parsed.requireSignature)

        #expect(throws: (any Error).self) {
            _ = try ConformanceCommand.Run.parse(["../escape.bslt"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConformanceCommand.Run.parse([bsltURL.path, "--out-dir", "../bad"])
        }

        var cmd = try ConformanceCommand.Run.parse([bsltURL.path, "--out-dir", outDir.path, "--format", "both"])
        try await cmd.run()
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "conformance-scorecard.json").path))
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "conformance-scorecard.md").path))

        let unsignedURL = dir.appending(component: "unsigned.bslt")
        _ = try BSLTWriter.write(
            to: unsignedURL,
            tensors: [BSLTTensorInput(name: "w", dtype: .float32, shape: [4], data: Data(repeating: 0, count: 16))]
        )
        var failCmd = try ConformanceCommand.Run.parse([unsignedURL.path, "--require-signature"])
        do {
            try await failCmd.run()
            Issue.record("expected ExitCode(11) for missing required signature")
        } catch let exitCode as ExitCode {
            #expect(exitCode.rawValue == ConformanceExitCode.signatureFailure.rawValue)
        }
    }

    @Test("day0-conformance.yml workflow defines inputs, GPU lock, pipeline steps, and pins every third-party uses: to a 40-char SHA")
    func day0WorkflowSHAPinningAndPipelineContract() throws {
        let workflowURL = ConformanceTestFixture.repoRoot().appending(path: ".github/workflows/day0-conformance.yml")
        let yaml = try String(contentsOf: workflowURL, encoding: .utf8)
        for requiredToken in [
            "workflow_dispatch:",
            "hf_repo_id:",
            "profile:",
            "quant_target:",
            "/private/tmp/basalt-gpu.lock",
            "explain ",
            "lock ",
            "models convert",
            "conformance run",
            "actions/checkout@",
            "actions/upload-artifact@",
        ] {
            #expect(yaml.contains(requiredToken), "day0-conformance.yml missing \(requiredToken)")
        }

        let shaRegex = try Regex(#"uses:\s+([^/\s]+/[^@\s]+)@([0-9a-f]{40})\b"#)
        let usesLines = yaml.split(separator: "\n").filter { $0.contains("uses:") }
        #expect(!usesLines.isEmpty)
        for line in usesLines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.contains("./.github/actions/") { continue }
            #expect(trimmed.firstMatch(of: shaRegex) != nil, "Third-party action not pinned to 40-char SHA: \(trimmed)")
        }
    }
}
