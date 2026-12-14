import BasaltCore
import BasaltDKECore
@testable import BasaltCLI
@testable import BasaltInference
@testable import BasaltWSC
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import Testing

private struct Wave4TestTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map { Int($0) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            guard (0 ... 255).contains(id) else { return nil }
            return UInt8(id)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        guard token.utf8.count == 1, let byte = token.utf8.first else { return nil }
        return Int(byte)
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard (0 ... 255).contains(id) else { return nil }
        return String(bytes: [UInt8(id)], encoding: .utf8)
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
    }
}

private struct Wave4TestInputProcessor: UserInputProcessor {
    let tokenizer = Wave4TestTokenizer()

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

@Suite("Wave 4 end-to-end seams across #1033, #1035, #1036, and #1074", .serialized)
struct Wave4IntegrationTests {
    @Test("ServeCommand.prepareWSC opens a real .bwst archive with WSCTieredCache and unloads cleanly")
    func serveCommandOpensRealBWSTArchiveAndUnloadsCleanly() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "w4-wsc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let modelDir = tempDir.appending(path: "model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let tokenizerBytes = Data("{\"model\":{\"vocab\":{\"a\":0,\"b\":1}}}".utf8)
        try tokenizerBytes.write(to: modelDir.appending(path: "tokenizer.json"))
        let tokSHA = Array(SHA256.hash(data: tokenizerBytes))

        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: tokSHA,
            vocabSize: 512,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(16_384)
        )
        let archiveURL = tempDir.appending(path: "domain.bwst")
        let docs: [[UInt32]] = Array(repeating: [10, 20, 30, 40, 50], count: 4)
        _ = try CorpusCompiler.compile(documents: docs, configuration: config, to: archiveURL)

        let cmd = try ServeCommand.parse([
            "--wsc", archiveURL.path,
            "--wsc-lambda-max", "0.6",
            "--wsc-h0", "0.5",
            "--wsc-tau-h", "0.25",
            "--wsc-n0", "1"
        ])
        let engine = MLXInferenceEngine(.standard)
        try await cmd.prepareWSC(for: engine, modelPath: modelDir.path)

        let runtime = await engine.wscRuntime
        let lookup = try #require(runtime.archive as? WSCTieredCache)
        let prefetched = await lookup.lookup(contextTokens: [10, 20])
        #expect((prefetched?.header.count ?? 0) > 0)
        #expect(prefetched?.entries[0].tokenID == 30)

        await engine.unload()
        let closedAfterUnload = lookup.isClosed
        let runtimeAfterUnload = await engine.wscRuntime
        #expect(closedAfterUnload)
        #expect(runtimeAfterUnload.archive == nil)
    }

    @Test("Joint EntropyGatedFusion (.rawLogits) and DKELogitHook (.postPenalty) enforce WSC->DKE bypass and BWSE locality gate")
    func jointWSCAndDKEHooksPlusSelfRewriteLocalityGate() async throws {
        let (model, store, snapshot) = try await makeTinyBWSEStore()
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "w4-joint-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let cache = try await makeJointWSCCache(in: tempDir)
        let fusion = EntropyGatedFusion(
            archive: cache,
            config: WSCFusionConfig(lambdaMax: 0.90, h0: 0.1, tauH: 0.1, n0: 1)
        )
        let dkeHook = DKELogitHook(snapshot: snapshot, temperature: 0.0)
        var chain = LogitProcessorChain(processors: [dkeHook, fusion])
        #expect(chain.stages.count == 2)
        if case .decodeHook(let first) = chain.stages[0], case .decodeHook(let second) = chain.stages[1] {
            #expect(first.hookPlacement == .rawLogits)
            #expect(second.hookPlacement == .postPenalty)
        } else {
            Issue.record("Expected both WSC and DKE stages in LogitProcessorChain")
        }

        chain.prompt(MLXArray([Int32(10), 20]))
        let promptSpan: [UInt32] = [10, 20]
        chain.prefetchTokens(promptSpan.span)
        var baseLogits = [Float](repeating: 0.0, count: 256)
        baseLogits[55] = 0.8
        let processed = chain.process(logits: MLXArray(baseLogits).reshaped(1, 256))
        eval(processed)
        let outValues = processed.reshaped(-1).asArray(Float.self)
        #expect(outValues[42] > baseLogits[42])

        let gate = try await store.makeLocalityGate(forStack: ["session"])
        let result = try gate.evaluateLocality(baseline: model, edited: model) { text in
            text.utf8.map { Int($0) }
        }
        #expect(result.passed)
        #expect(result.value <= 1e-5)

        await cache.close()
    }

    private func makeTinyBWSEStore() async throws -> (any LanguageModel, BWSEOverlayStore, CompiledOverlaySnapshot) {
        let model = try TinyModel.make(.qwen35)
        let container = ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-qwen35"),
                model: model,
                processor: Wave4TestInputProcessor(),
                tokenizer: Wave4TestTokenizer()
            )
        )
        let corpus = [
            "Alpha beta gamma delta epsilon zeta.",
            "Paris is the capital of France in Europe.",
            "Mount Fuji stands tall in Japan.",
            "Copper wires conduct electricity smoothly.",
            "Binary search divides sorted intervals in half.",
            "Water freezes at zero degrees Celsius.",
            "Quartz and feldspar compose granite rocks.",
            "Ocean tides follow lunar gravity cycles."
        ]
        let tokenIDs = await container.perform { ctx in
            WhiteningCalibrator.tokenizeDocuments(corpus, tokenizer: ctx.tokenizer)
        }
        let (calib, _) = try await WhiteningCalibrator.calibrate(
            container: container,
            tokenIDs: tokenIDs,
            config: WhiteningCalibrationConfig(layer: 1, projectedDim: 8, minTokens: 12, negBankSize: 32, batchTokens: 32)
        )
        let calibSHA = try DKERuleCompiler.sha256Hex(of: calib)
        let vocab = VocabRawBytesTable(tokenBytes: (0 ..< 256).map { [UInt8($0)] })
        let (store, _) = await BWSEOverlayStore.makeStore(
            calibration: calib,
            calibSHA256: calibSHA,
            container: container,
            options: BWSEStoreOptions(vocabOverride: vocab)
        )
        let rule = FactEditRule(
            subjectAliases: ["Alpha"],
            calibrationPrompts: ["Alpha beta"],
            hardNegativePrompts: ["Ocean tides"],
            target: FactRuleTarget(text: "X", boundaryPolicy: .exact, mode: .override)
        )
        _ = try await store.applyOnlineEdit(rule: rule, toOverlay: "session", container: container)
        let snapshot = try #require(await store.snapshot(forStack: ["session"]))
        return (model, store, snapshot)
    }

    private func makeJointWSCCache(in tempDir: URL) async throws -> WSCTieredCache {
        let tokSHA = Array(SHA256.hash(data: Data("joint-tok".utf8)))
        let wscURL = tempDir.appending(path: "joint.bwst")
        let compileCfg = try CorpusCompileConfiguration(
            tokenizerSHA256: tokSHA,
            vocabSize: 256,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(16_384)
        )
        _ = try CorpusCompiler.compile(documents: Array(repeating: [10, 20, 42, 43], count: 4), configuration: compileCfg, to: wscURL)
        let archive = try BWSTArchive.open(url: wscURL, expectedTokenizerSHA256: tokSHA, validation: .full)
        let cache = try WSCTieredCache(archive: archive)
        _ = await cache.lookup(contextTokens: [10, 20])
        return cache
    }
}
