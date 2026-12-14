import ArgumentParser
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private struct ExplicitBOSTokenizer: MLXLMCommon.Tokenizer {
    let bosID: Int
    let includeBOSInTemplate: Bool
    let templateThrows: Bool

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let body = text.utf8.map { Int($0) % 250 + 3 }
        return addSpecialTokens ? [bosID] + body : body
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: ",")
    }

    func convertTokenToId(_ token: String) -> Int? { token == "<bos>" ? bosID : nil }
    func convertIdToToken(_ id: Int) -> String? { id == bosID ? "<bos>" : "t\(id)" }
    var bosToken: String? { "<bos>" }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        if templateThrows {
            throw BasaltError.invalidRequestStructure(details: "no template")
        }
        let body = messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
        return includeBOSInTemplate ? [bosID] + body : body
    }
}

private enum QuantQualityTestHelpers {
    static func tempDirectory(_ suffix: String = UUID().uuidString) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-quant-quality-\(suffix)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    static func sampleArtifact() -> QuantQualityReferenceArtifact {
        var header = QuantQualityReferenceHeader(
            modelID: "org/test-bf16",
            revision: "rev-01",
            tokenizerSHA256: "tok-sha-1234",
            promptSetSHA256: "ps-sha-5678",
            topK: 2,
            bosPrepended: true
        )
        header.createdAtISO8601 = "2026-12-06T00:00:00Z"
        let sampleA = QuantQualityReferenceSample(
            id: "chat-01",
            category: "chat",
            promptTokens: [2, 10, 20, 30],
            continuationTokens: [5, 6],
            distribution: QuantQualityDistribution(
                topKTokenIDs: [[5, 7], [6, 8]],
                topKLogProbs: [[Float(log(0.5)), Float(log(0.3))], [Float(log(0.5)), Float(log(0.3))]],
                targetLogProbs: [-1.0, -2.0]
            )
        )
        let sampleB = QuantQualityReferenceSample(
            id: "code-01",
            category: "code",
            promptTokens: [2, 11, 21],
            continuationTokens: [9],
            distribution: QuantQualityDistribution(
                topKTokenIDs: [[9, 4]],
                topKLogProbs: [[Float(log(0.7)), Float(log(0.2))]],
                targetLogProbs: [Float(log(0.7))]
            )
        )
        return QuantQualityReferenceArtifact(header: header, samples: [sampleA, sampleB])
    }

    static func resignBinary(_ payloadWithoutDigest: Data) -> Data {
        var signed = payloadWithoutDigest
        signed.append(contentsOf: SHA256.hash(data: payloadWithoutDigest))
        return signed
    }
}

@Suite("Versioned quality prompt set loads cleanly and hashes deterministically (#958)")
struct QuantQualitySuitePromptSetTests {
    @Test("Default benchmarks/quality/prompts.v1.json covers multi-turn chat, code, and reasoning with stable SHA-256")
    func loadsDefaultPromptSet() throws {
        let url = try #require(QuantQualityPromptSet.defaultURL(searchRoot: QuantQualityTestHelpers.repoRoot()))
        let promptSet = try QuantQualityPromptSet.load(from: url)
        #expect(promptSet.version == "v1")
        #expect(promptSet.prompts.count >= 30)
        let categories = Set(promptSet.prompts.map(\.category))
        #expect(categories == Set(["chat", "code", "reasoning"]))
        let chatPrompts = promptSet.prompts.filter { $0.category == "chat" }
        #expect(chatPrompts.allSatisfy { $0.turns.count >= 3 })

        let sha1 = promptSet.canonicalSHA256()
        let sha2 = promptSet.canonicalSHA256()
        #expect(sha1.count == 64)
        #expect(sha1 == sha2)

        var mutated = promptSet
        mutated.prompts[0].turns[0].content += "!"
        #expect(mutated.canonicalSHA256() != sha1)
    }

    @Test("Prompt set validation refuses duplicate IDs and empty prompt lists")
    func refusesInvalidPromptSets() {
        let turn = QuantQualityPromptTurn(role: "user", content: "hi")
        let duplicate = QuantQualityPromptSet(version: "v1", prompts: [
            QuantQualityPrompt(id: "dup", category: "chat", turns: [turn]),
            QuantQualityPrompt(id: "dup", category: "chat", turns: [turn]),
        ])
        #expect(throws: BasaltError.self) { try duplicate.validate() }
        let empty = QuantQualityPromptSet(version: "v1", prompts: [])
        #expect(throws: BasaltError.self) { try empty.validate() }
    }
}

@Suite("Double-precision quality math core computes exact KLD, p99, top-1, and PPL ratio (#958)")
struct QuantQualitySuiteMathTests {
    @Test("Identical distributions yield exact 0.0 KLD and known perturbations match analytical Double values")
    func kldFormulas() {
        let half = Float(log(0.5))
        let three = Float(log(0.3))
        let four = Float(log(0.4))
        let six = Float(log(0.6))
        #expect(QuantQualityMath.positionKLDivergence(referenceLogProbs: [half, three], candidateLogProbs: [half, three]) == 0.0)
        let moved = QuantQualityMath.positionKLDivergence(referenceLogProbs: [half, three], candidateLogProbs: [four, four])
        let expectedMoved = Double(exp(Double(half))) * (Double(half) - Double(four))
            + Double(exp(Double(three))) * (Double(three) - Double(four))
        #expect(abs(moved - expectedMoved) < 1e-6)
        let tail = QuantQualityMath.positionKLDivergence(referenceLogProbs: [half, three], candidateLogProbs: [six, three])
        let expectedTail = 0.5 * log(0.5 / 0.6) + 0.2 * log(0.2 / 0.1)
        #expect(abs(tail - expectedTail) < 1e-6)

        let pZero = QuantQualityMath.positionKLDivergence(
            referenceLogProbs: [half, -Float.infinity, -1000.0],
            candidateLogProbs: [four, -Float.infinity, -Float.infinity]
        )
        let expectedPZero = 0.5 * (Double(half) - Double(four)) + 0.5 * (log(0.5) - log(1.0 - exp(Double(four))))
        #expect(pZero.isFinite && abs(pZero - expectedPZero) < 1e-6)

        let qZero = QuantQualityMath.positionKLDivergence(referenceLogProbs: [half], candidateLogProbs: [-Float.infinity])
        #expect(qZero == .infinity)
        #expect(QuantQualityMath.positionKLDivergence(referenceLogProbs: [0.0], candidateLogProbs: [0.0]) == 0.0)
        #expect(QuantQualityMath.positionKLDivergence(referenceLogProbs: [half, Float.nan], candidateLogProbs: [half, half]).isNaN)
        #expect(QuantQualityMath.percentile([], fraction: 0.99) == 0.0)
        #expect(QuantQualityMath.percentile([0.42], fraction: 0.99) == 0.42)

        let emptySummary = QuantQualityScorer().summary
        #expect(emptySummary.prompts == 0 && emptySummary.positions == 0 && emptySummary.meanKLD == 0.0 && emptySummary.pplRatio == 1.0)
    }

    @Test("Scorer aggregates Double mean/p99 KLD, unsorted top-1 agreement, PPL ratio, and report outputs")
    func scorerAndReports() throws {
        var artifact = QuantQualityTestHelpers.sampleArtifact()
        artifact.samples[0].topKTokenIDs = [[7, 5], [8, 6]]
        artifact.samples[0].topKLogProbs = [
            [Float(log(0.3)), Float(log(0.5))],
            [Float(log(0.3)), Float(log(0.5))],
        ]
        var scorer = QuantQualityScorer()
        try scorer.add(sample: artifact.samples[0], observations: [
            QuantQualityPositionObservation(candidateLogProbsOnSupport: [Float(log(0.4)), Float(log(0.4))], candidateArgmax: 5, candidateTargetLogProb: -1.5),
            QuantQualityPositionObservation(candidateLogProbsOnSupport: [Float(log(0.4)), Float(log(0.4))], candidateArgmax: 8, candidateTargetLogProb: -2.5),
        ])
        let summary = scorer.summary
        #expect(summary.prompts == 1 && summary.positions == 2)
        #expect(summary.top1Agreement == 0.5)
        #expect(abs(summary.pplRatio - exp(0.5)) < 1e-9)
        #expect(abs(summary.candidatePPL / summary.referencePPL - summary.pplRatio) < 1e-9)

        let report = QuantQualityReport(
            pack: "org/pack-4bit",
            header: artifact.header,
            kv: QuantQualityKVDescriptor(bits: "8", scheme: "affine"),
            tokenizerCheck: "sha256 match",
            elapsedSeconds: 1.25,
            scorer: scorer
        )
        let md = report.markdownTable()
        #expect(md.contains("| Category | Prompts | Positions | Mean KLD | p99 KLD | Top-1 | PPL Ratio |"))
        #expect(md.contains("| all | 1 | 2 |"))
        #expect(md.contains("| chat | 1 | 2 |"))
        let json = try report.jsonData()
        let decoded = try JSONSerialization.jsonObject(with: json) as? [String: Any]
        #expect(decoded?["pack"] as? String == "org/pack-4bit")
        #expect(decoded?["kv_scheme"] as? String == "affine")

        var malformed = artifact.samples[0]
        malformed.topKTokenIDs = [[]]
        malformed.topKLogProbs = [[]]
        malformed.continuationTokens = [5]
        malformed.targetLogProbs = [-1.0]
        #expect(throws: BasaltError.self) {
            try scorer.add(sample: malformed, observations: [
                QuantQualityPositionObservation(candidateLogProbsOnSupport: [], candidateArgmax: 5, candidateTargetLogProb: -1.0)
            ])
        }
    }
}

@Suite("Compact reference codec handles round-trips, non-zero Data slices, symlinks, 0o600 permissions, and corruption (#958)")
struct QuantQualitySuiteCodecTests {
    @Test("Binary and JSON round-trip preserve all fields and write files with 0o600 permissions")
    func roundTripAndPermissions() throws {
        let dir = try QuantQualityTestHelpers.tempDirectory()
        let artifact = QuantQualityTestHelpers.sampleArtifact()
        let binURL = dir.appending(path: "ref.bqrf")
        let jsonURL = dir.appending(path: "ref.json")
        try QuantQualityReferenceCodec.save(artifact, to: binURL)
        try QuantQualityReferenceCodec.save(artifact, to: jsonURL)

        let binAttrs = try FileManager.default.attributesOfItem(atPath: binURL.resolvingSymlinksInPath().path)
        let jsonAttrs = try FileManager.default.attributesOfItem(atPath: jsonURL.resolvingSymlinksInPath().path)
        #expect(((binAttrs[.posixPermissions] as? Int ?? 0) & 0o777) == 0o600)
        #expect(((jsonAttrs[.posixPermissions] as? Int ?? 0) & 0o777) == 0o600)

        #expect(try QuantQualityReferenceCodec.load(from: binURL) == artifact)
        #expect(try QuantQualityReferenceCodec.load(from: jsonURL) == artifact)
    }

    @Test("Non-zero Data slice startIndex decodes cleanly without index traps")
    func nonZeroDataSliceStartIndex() throws {
        let artifact = QuantQualityTestHelpers.sampleArtifact()
        let encoded = try QuantQualityReferenceCodec.encodeBinary(artifact)
        var prefixed = Data([0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07])
        prefixed.append(encoded)
        let sliced = prefixed.dropFirst(11)
        #expect(sliced.startIndex == 11)
        let decoded = try QuantQualityReferenceCodec.decodeBinary(sliced, label: "sliced.bqrf")
        #expect(decoded == artifact)
    }

    @Test("Symlinked reference pointing to an extensionless HF-style blob loads cleanly")
    func symlinkedExtensionlessBlob() throws {
        let dir = try QuantQualityTestHelpers.tempDirectory()
        let blobDir = dir.appending(path: "blobs")
        try FileManager.default.createDirectory(at: blobDir, withIntermediateDirectories: true)
        let artifact = QuantQualityTestHelpers.sampleArtifact()

        let binBlob = blobDir.appending(path: "aabbccdd11223344")
        try QuantQualityReferenceCodec.save(artifact, to: binBlob, format: .binary)
        let binLink = dir.appending(path: "reference.bqrf")
        try FileManager.default.createSymbolicLink(at: binLink, withDestinationURL: binBlob)
        #expect(try QuantQualityReferenceCodec.load(from: binLink) == artifact)

        let jsonBlob = blobDir.appending(path: "55667788eeff0011")
        try QuantQualityReferenceCodec.save(artifact, to: jsonBlob, format: .json)
        let jsonLink = dir.appending(path: "reference.json")
        try FileManager.default.createSymbolicLink(at: jsonLink, withDestinationURL: jsonBlob)
        #expect(try QuantQualityReferenceCodec.load(from: jsonLink) == artifact)
    }

    @Test("Corrupted headers, bad magic, unsupported version, checksum flips, overflow counts, and trailing bytes are refused")
    func refusesCorruptedBinaries() throws {
        let artifact = QuantQualityTestHelpers.sampleArtifact()
        let valid = try QuantQualityReferenceCodec.encodeBinary(artifact)
        let payload = Data(valid.dropLast(32))

        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(Data([0x42, 0x51, 0x52, 0x46]))
        }

        var flipped = valid
        flipped[10] ^= 0xFF
        #expect(throws: BasaltError.self) { try QuantQualityReferenceCodec.decodeBinary(flipped) }

        var badMagic = payload
        badMagic[0] = 0x58
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(badMagic))
        }

        var badVersion = payload
        badVersion[4] = 99
        badVersion[5] = 0
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(badVersion))
        }

        var badFlags = payload
        badFlags[6] = 1
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(badFlags))
        }

        var hugeHeaderLen = payload
        hugeHeaderLen[8] = 0xFF
        hugeHeaderLen[9] = 0xFF
        hugeHeaderLen[10] = 0xFF
        hugeHeaderLen[11] = 0x7F
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(hugeHeaderLen))
        }

        var trailing = payload
        trailing.append(0x00)
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(trailing))
        }

        let headerData = try JSONEncoder().encode(artifact.header)
        var forgedCount = Data(QuantQualityReferenceCodec.binaryMagic)
        var v1 = UInt16(1).littleEndian
        var zeroFlags = UInt16(0).littleEndian
        var hLen = UInt32(headerData.count).littleEndian
        var hugeSamples = UInt32(100_000).littleEndian
        withUnsafeBytes(of: &v1) { forgedCount.append(contentsOf: $0) }
        withUnsafeBytes(of: &zeroFlags) { forgedCount.append(contentsOf: $0) }
        withUnsafeBytes(of: &hLen) { forgedCount.append(contentsOf: $0) }
        forgedCount.append(headerData)
        withUnsafeBytes(of: &hugeSamples) { forgedCount.append(contentsOf: $0) }
        #expect(throws: BasaltError.self) {
            try QuantQualityReferenceCodec.decodeBinary(QuantQualityTestHelpers.resignBinary(forgedCount))
        }

        let dir = try QuantQualityTestHelpers.tempDirectory("jsonl-overflow-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let badJSONL = dir.appending(path: "overflow.jsonl")
        let rowJSON = """
        {"id":"p-1","model":"m","revision":"r","tokenizer_sha":"sha","prompt_tokens":[3000000000],"continuation_tokens":[1],"topk_ids":[[1]],"topk_logprobs":[[-0.1]],"token_logprob":[-0.1]}
        """
        try Data(rowJSON.utf8).write(to: badJSONL)
        #expect(throws: BasaltError.self) {
            _ = try QuantQualityReferenceCodec.load(from: badJSONL)
        }
    }
}

@Suite("TinyModel end-to-end reference capture and scoring verify zero drift on identical weights and positive KLD on perturbed weights (#958)", .serialized)
struct QuantQualitySuiteEngineTests {
    static func miniPromptSet() -> QuantQualityPromptSet {
        QuantQualityPromptSet(version: "v1-tiny", prompts: [
            QuantQualityPrompt(id: "chat-01", category: "chat", turns: [
                QuantQualityPromptTurn(role: "user", content: "Hello"),
                QuantQualityPromptTurn(role: "assistant", content: "Hi"),
                QuantQualityPromptTurn(role: "user", content: "Score this"),
            ]),
            QuantQualityPrompt(id: "code-01", category: "code", turns: [
                QuantQualityPromptTurn(role: "user", content: "func add(a: Int, b: Int) -> Int"),
            ]),
            QuantQualityPrompt(id: "reasoning-01", category: "reasoning", turns: [
                QuantQualityPromptTurn(role: "user", content: "If A > B and B > C then"),
            ]),
        ])
    }

    @Test("Shared BOS helper prepends explicit BOS once for both templated and raw-text paths")
    func sharedBOSHandling() {
        let prompt = QuantQualityPrompt(id: "p1", category: "chat", turns: [
            QuantQualityPromptTurn(role: "user", content: "abc"),
        ])
        let withoutTemplateBOS = ExplicitBOSTokenizer(bosID: 2, includeBOSInTemplate: false, templateThrows: false)
        let withTemplateBOS = ExplicitBOSTokenizer(bosID: 2, includeBOSInTemplate: true, templateThrows: false)
        let rawFallback = ExplicitBOSTokenizer(bosID: 2, includeBOSInTemplate: false, templateThrows: true)

        let t1 = QuantQualitySuite.tokenizePrompt(prompt, tokenizer: withoutTemplateBOS, prependBOS: true)
        let t2 = QuantQualitySuite.tokenizePrompt(prompt, tokenizer: withTemplateBOS, prependBOS: true)
        let t3 = QuantQualitySuite.tokenizePrompt(prompt, tokenizer: rawFallback, prependBOS: true)
        let t4 = QuantQualitySuite.tokenizePrompt(prompt, tokenizer: withoutTemplateBOS, prependBOS: false)

        #expect(t1.first == 2)
        #expect(t2 == t1)
        #expect(t3.first == 2)
        #expect(t4.first != 2)
    }

    @Test("Identical TinyModel weights score KLD ~ 0, top-1 == 100%, PPL ratio == 1.0; perturbed copy diverges with KLD > 0")
    func identicalAndPerturbedTinyModel() async throws {
        let engine = try await TinyModel.engine()
        let promptSet = Self.miniPromptSet()
        var captureConfig = QuantQualityCaptureConfig(
            modelID: "tiny-qwen3Small-bf16",
            revision: "seeded",
            tokenizerSHA256: "byte-tokenizer-sha",
            topK: 32,
            continuationTokens: 10,
            prependBOS: true
        )
        captureConfig.chunkSize = 8
        let captured = try await engine.captureQualityReference(promptSet: promptSet, config: captureConfig)
        #expect(captured.header.topK == 32)
        #expect(captured.header.promptSetSHA256 == promptSet.canonicalSHA256())
        #expect(captured.samples.count == 3)

        let refURL = try QuantQualityTestHelpers.tempDirectory().appending(path: "tiny-ref.bqrf")
        try QuantQualityReferenceCodec.save(captured, to: refURL)
        let attrs = try FileManager.default.attributesOfItem(atPath: refURL.resolvingSymlinksInPath().path)
        #expect(((attrs[.posixPermissions] as? Int ?? 0) & 0o777) == 0o600)
        let reloaded = try QuantQualityReferenceCodec.load(from: refURL)

        let sameReport = try await engine.scoreQualityReference(
            reloaded,
            config: QuantQualityScoreConfig(packID: "tiny-same", chunkSize: 8)
        )
        #expect(sameReport.overall.meanKLD < 1e-5)
        #expect(sameReport.overall.p99KLD < 1e-5)
        #expect(sameReport.overall.top1Agreement == 1.0)
        #expect(abs(sameReport.overall.pplRatio - 1.0) < 1e-5)
        #expect(sameReport.overall.positions == 30)
        #expect(sameReport.categories.map(\.name) == ["chat", "code", "reasoning"])

        let perturbedModel = try TinyModel.make()
        withRandomState(MLXRandom.RandomState(seed: 9580)) {
            let noisy: [(String, MLXArray)] = perturbedModel.trainableParameters().flattened().map { key, array in
                (key, array * (1 + MLXRandom.normal(array.shape, dtype: array.dtype) * 0.45))
            }
            perturbedModel.update(parameters: .unflattened(noisy))
            eval(perturbedModel.trainableParameters().flattened().map(\.1))
        }
        let perturbedEngine = MLXInferenceEngine(EngineConfiguration())
        await perturbedEngine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-perturbed"),
            model: perturbedModel,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let driftReport = try await perturbedEngine.scoreQualityReference(
            reloaded,
            config: QuantQualityScoreConfig(packID: "tiny-perturbed", chunkSize: 8)
        )
        #expect(driftReport.overall.meanKLD > 1e-3)
        #expect(driftReport.overall.p99KLD > 1e-3)
        #expect(driftReport.overall.pplRatio > 1.0)
    }

    @Test("Quantized KV scoring runs through the serving KV path and refuses out-of-vocabulary references")
    func quantizedKVAndVocabRefusal() async throws {
        let engine = try await TinyModel.engine()
        let promptSet = QuantQualityPromptSet(version: "v1-kv", prompts: [Self.miniPromptSet().prompts[0]])
        let captured = try await engine.captureQualityReference(
            promptSet: promptSet,
            config: QuantQualityCaptureConfig(
                modelID: "tiny-bf16",
                revision: "r1",
                tokenizerSHA256: "byte",
                topK: 16,
                continuationTokens: 8
            )
        )
        let kvReport = try await engine.scoreQualityReference(
            captured,
            config: QuantQualityScoreConfig(
                packID: "tiny-q8kv",
                kv: QuantQualityScoreKVOptions(precision: .q8, schemeOverride: "affine", quantizedKVStart: 0),
                chunkSize: 4
            )
        )
        #expect(kvReport.overall.positions == 8)
        #expect(kvReport.kvBits == "8-bit")
        #expect(kvReport.kvScheme == "affine")
        #expect(kvReport.overall.meanKLD < 0.1)

        var badVocab = captured
        badVocab.samples[0].topKTokenIDs[0][0] = 4096
        await #expect(throws: BasaltError.self) {
            try await engine.scoreQualityReference(
                badVocab,
                config: QuantQualityScoreConfig(packID: "tiny-bad", allowTokenizerMismatch: true)
            )
        }

        let restricted = MLXInferenceEngine(EngineConfiguration())
        await restricted.record(.loadStarted(path: "tiny-no-kvq"))
        await restricted.attach(
            try TinyModel.container(.qwen3Small),
            facts: ModelFacts(capabilities: .conservative),
            epoch: await restricted.modelEpoch
        )
        let restrictedReport = try await restricted.scoreQualityReference(
            captured,
            config: QuantQualityScoreConfig(
                packID: "tiny-no-kvq",
                kv: QuantQualityScoreKVOptions(precision: .turbo4, schemeOverride: "turbo4", quantizedKVStart: 0),
                chunkSize: 4
            )
        )
        #expect(restrictedReport.kvBits == nil && restrictedReport.kvScheme == nil)
        #expect(restrictedReport.overall.meanKLD < 1e-5)

        await #expect(throws: BasaltError.self) {
            try await engine.captureQualityReference(
                promptSet: promptSet,
                config: QuantQualityCaptureConfig(modelID: "m", revision: "r", tokenizerSHA256: "s", topK: 2048, continuationTokens: 2)
            )
        }
    }
}

@Suite("Quality CLI parses serving KV flags cleanly and refuses invalid arguments (#958)")
struct QuantQualitySuiteCLITests {
    @Test("Reference and score subcommands parse valid flags and resolve KV options")
    func parsesValidCommands() throws {
        let refCmd = try #require(
            try QualityCommand.parseAsRoot([
                "reference", "org/model-bf16",
                "--output", "/tmp/out.bqrf",
                "--top-k", "32",
                "--max-tokens", "24",
                "--limit", "5",
                "--no-bos",
                "--format", "binary",
            ]) as? QualityReferenceCommand
        )
        #expect(refCmd.model == "org/model-bf16")
        #expect(refCmd.topK == 32 && refCmd.maxTokens == 24 && refCmd.limit == 5 && refCmd.noBOS)

        let scoreCmd = try #require(
            try QualityCommand.parseAsRoot([
                "score", "org/pack-4bit",
                "--reference", "/tmp/out.bqrf",
                "--kv-bits", "8",
                "--kv-scheme", "affine",
                "--quantized-kv-start", "0",
                "--format", "markdown",
                "--json", "/tmp/report.json",
            ]) as? QualityScoreCommand
        )
        let kv = try scoreCmd.resolvedKVOptions()
        #expect(kv.precision == .q8)
        #expect(kv.schemeOverride == "affine")
        #expect(kv.quantizedKVStart == 0)
        #expect(scoreCmd.format == .markdown)

        let turboCmd = try #require(
            try QualityCommand.parseAsRoot([
                "score", "org/pack-4bit",
                "--reference", "/tmp/out.bqrf",
                "--kv-scheme", "turbo4",
            ]) as? QualityScoreCommand
        )
        #expect(try turboCmd.resolvedKVOptions().precision == .turbo4)
    }

    @Test("Invalid reference and score CLI flags are refused cleanly", arguments: [
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--top-k", "0"],
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--top-k", "300"],
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--max-tokens", "0"],
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--limit", "0"],
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--chunk-size", "0"],
        ["reference", "org/m", "--output", ""],
        ["reference", "org/m", "--output", "/tmp/a.bqrf", "--prompts", "   "],
        ["score", "org/p", "--reference", ""],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--json", "  "],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--limit", "0"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--chunk-size", "0"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--quantized-kv-start", "-1"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-bits", "auto"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-bits", "polar4"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-scheme", "unknown"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-scheme", "affine"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-bits", "4", "--kv-scheme", "turbo8v4"],
        ["score", "org/p", "--reference", "/tmp/a.bqrf", "--kv-bits", "turbo3", "--kv-scheme", "affine"],
    ])
    func refusesInvalidFlags(arguments: [String]) {
        #expect(throws: (any Error).self) {
            _ = try QualityCommand.parseAsRoot(arguments)
        }
    }
}
