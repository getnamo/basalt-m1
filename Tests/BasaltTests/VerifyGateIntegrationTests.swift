import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct VerifyBijectiveTokenizer: MLXLMCommon.Tokenizer {
    static let bosID = 253
    static let eosID = 254
    static let unkID = 255

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let core = Array(text.utf8).map(Int.init)
        return addSpecialTokens ? [Self.bosID] + core : core
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            if skipSpecialTokens, id >= 245 { return nil }
            guard (0 ... 244).contains(id) else { return nil }
            return UInt8(id)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        switch token {
        case "<bos>": Self.bosID
        case "<eos>": Self.eosID
        case "<unk>": Self.unkID
        default: nil
        }
    }

    func convertIdToToken(_ id: Int) -> String? {
        switch id {
        case Self.bosID: "<bos>"
        case Self.eosID: "<eos>"
        case Self.unkID: "<unk>"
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
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) } + [Self.eosID]
    }
}

private struct VerifyNonBijectiveTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let normalized = text.lowercased().replacingOccurrences(of: " ", with: "")
        return Array(normalized.utf8).map { Int($0) % 245 }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { (0 ... 244).contains($0) ? UInt8($0) : nil }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        token == "<eos>" ? 254 : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        id == 254 ? "<eos>" : nil
    }

    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        encode(text: messages.last?["content"] as? String ?? "", addSpecialTokens: false)
    }
}

private struct VerifyOutOfBoundsControlTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        VerifyBijectiveTokenizer().encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        VerifyBijectiveTokenizer().decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        token == "<bos>" ? 999 : 254
    }

    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

private struct VerifyMultiMergeBPETokenizer: MLXLMCommon.Tokenizer {
    static let bosID = 253
    static let eosID = 254
    static let unkID = 255
    static let merges: [(String, Int)] = [
        ("the", 247), ("abc", 251), ("th", 246), ("he", 248), ("ab", 249), ("bc", 250),
    ]
    static let reverseMerges: [Int: String] = Dictionary(uniqueKeysWithValues: merges.map { ($0.1, $0.0) })

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var out: [Int] = addSpecialTokens ? [Self.bosID] : []
        var idx = text.startIndex
        while idx < text.endIndex {
            let slice = text[idx...]
            if let hit = Self.merges.first(where: { slice.hasPrefix($0.0) }) {
                out.append(hit.1)
                idx = text.index(idx, offsetBy: hit.0.count)
            } else {
                let ch = String(text[idx])
                out.append(contentsOf: ch.utf8.map(Int.init))
                idx = text.index(after: idx)
            }
        }
        return out
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var bytes: [UInt8] = []
        for id in tokenIds {
            if let merged = Self.reverseMerges[id] {
                bytes.append(contentsOf: merged.utf8)
            } else if !skipSpecialTokens || id < 245 {
                if (0 ... 244).contains(id) { bytes.append(UInt8(id)) }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? { VerifyBijectiveTokenizer().convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { Self.reverseMerges[id] ?? VerifyBijectiveTokenizer().convertIdToToken(id) }
    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { "<unk>" }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) } + [Self.eosID]
    }
}

private struct NegInfVerifyRunner: VerifySequenceRunner {
    let vocabSize: Int
    private let base: LanguageModelVerifyRunner

    init(model: any LanguageModel) {
        self.base = LanguageModelVerifyRunner(model: model)
        self.vocabSize = base.vocabSize
    }

    func makeCaches() throws -> [any KVCache] { try base.makeCaches() }

    func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray {
        MLXArray([Float](repeating: -.infinity, count: tokens.count * vocabSize), [1, tokens.count, vocabSize])
    }
}

private struct LeakyAttentionVerifyRunner: VerifySequenceRunner {
    let vocabSize: Int
    let prefixThreshold: Int
    private let base: LanguageModelVerifyRunner

    init(model: any LanguageModel, prefixThreshold: Int) {
        self.base = LanguageModelVerifyRunner(model: model)
        self.vocabSize = base.vocabSize
        self.prefixThreshold = prefixThreshold
    }

    func makeCaches() throws -> [any KVCache] {
        try base.makeCaches()
    }

    func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray {
        let baseLogits = try base.forward(tokens: tokens, cache: cache, state: &state)
        guard tokens.count > prefixThreshold else {
            return baseLogits
        }
        var rows = [Float](repeating: 0, count: tokens.count * vocabSize)
        for pos in 0 ..< (tokens.count - 1) {
            let futureTarget = tokens[pos + 1]
            rows[pos * vocabSize + futureTarget] = 16.0
        }
        return MLXArray(rows, [1, tokens.count, vocabSize])
    }
}

private struct StateBleedVerifyRunner: VerifySequenceRunner {
    let vocabSize: Int
    private let base: LanguageModelVerifyRunner

    init(model: any LanguageModel) {
        self.base = LanguageModelVerifyRunner(model: model)
        self.vocabSize = base.vocabSize
    }

    func makeCaches() throws -> [any KVCache] {
        try base.makeCaches()
    }

    func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray {
        try base.forward(tokens: tokens, cache: cache, state: &state)
    }

    func forwardPackedSegments(_ segments: [[Int]]) throws -> [MLXArray] {
        let sharedCaches = try makeCaches()
        var sharedState: LMOutput.State?
        var outputs: [MLXArray] = []
        for segment in segments {
            outputs.append(try forward(tokens: segment, cache: sharedCaches, state: &sharedState))
        }
        return outputs
    }
}

@Suite("Basalt verify gate: TinyModel multi-family parity, LMOutput.state isolation, negative fixtures, subprocess worker, and REST/MCP surfaces (#1208)", .serialized)
struct VerifyGateIntegrationTests {
    private static func makeContext(family: TinyModel.Family, tokenizer: any MLXLMCommon.Tokenizer = VerifyBijectiveTokenizer()) throws -> ModelContext {
        ModelContext(
            configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"),
            model: try TinyModel.make(family),
            processor: ByteInputProcessor(),
            tokenizer: tokenizer
        )
    }

    @Test("TinyModel verify gate passes causality, packed LMOutput.state isolation, FP64 BPB_canon, marginalized BPE beam, and tokenizer round-trips",
          arguments: [TinyModel.Family.qwen3Small, .qwen35, .gemma4, .qwen4Moe])
    func verifyPassesAcrossTinyModelFamilies(family: TinyModel.Family) throws {
        let context = try Self.makeContext(family: family)
        var request = VerifyCheckpointRequest(
            documents: ["Alpha beta gamma delta epsilon zeta.", "The quick brown fox jumps over 123 dogs."],
            windowSize: 8,
            stride: 4,
            marginalizedBPB: true
        )
        request.bpeBeamWidth = 3
        let report = try MLXInferenceEngine.verifyCheckpoint(
            request,
            documents: request.documents,
            context: context
        )
        #expect(report.passed)
        #expect(report.failures.isEmpty)
        #expect(report.canonicalBPB.isFinite && report.canonicalBPB > 0)
        #expect(report.unweightedBPB.isFinite && report.unweightedBPB > 0)
        let marg = try #require(report.marginalizedBPB)
        #expect(marg.isFinite && marg <= report.canonicalBPB + 1e-12)
        #expect(report.causality.passed && report.causality.absDelta <= CausalityIsolationEvaluator.maxBpbGain)
        #expect(report.packedIsolation.passed && report.packedIsolation.absDelta <= CausalityIsolationEvaluator.maxBpbGain)
        #expect(report.tokenizer.passed)
        #expect(report.tokenizer.bosValid && report.tokenizer.eosValid)
        #expect(report.tokenizer.originalRoundTripPassed)
        #expect(report.tokenizer.reversedRoundTripPassed)
        #expect(report.tokenizer.shuffledRoundTripPassed)
    }

    @Test("Synthetic leaky-attention runner fails the causality gate when future tokens reduce prefix BPB beyond 0.002")
    func leakyAttentionFixtureFailsCausalityGate() throws {
        let context = try Self.makeContext(family: .qwen3Small)
        let firstDoc = "Alpha beta gamma delta."
        let docTokens = context.tokenizer.encode(text: firstDoc, addSpecialTokens: false)
        let split = max(4, min(max(docTokens.count, 8), 32) / 2)
        let request = VerifyCheckpointRequest(
            documents: [firstDoc, "Second packed segment."],
            windowSize: 8,
            stride: 4
        )
        let leaky = LeakyAttentionVerifyRunner(model: context.model, prefixThreshold: split)
        let report = try MLXInferenceEngine.verifyCheckpoint(
            request,
            documents: request.documents,
            context: context,
            runnerOverride: leaky
        )
        #expect(!report.passed)
        #expect(!report.causality.passed)
        #expect(report.causality.bpbGain > CausalityIsolationEvaluator.maxBpbGain)
        #expect(report.failures.contains { $0.contains("causality") })
    }

    @Test("Cross-document state-bleed runner carrying cache and LMOutput.state across cu_seqlens boundaries fails packed isolation")
    func stateBleedFixtureFailsPackedIsolationGate() throws {
        let context = try Self.makeContext(family: .qwen35)
        let request = VerifyCheckpointRequest(
            documents: ["First segment primes recurrent state.", "Second segment must stay isolated."],
            windowSize: 8,
            stride: 4
        )
        let bleeding = StateBleedVerifyRunner(model: context.model)
        let report = try MLXInferenceEngine.verifyCheckpoint(
            request,
            documents: request.documents,
            context: context,
            runnerOverride: bleeding
        )
        #expect(!report.passed)
        #expect(!report.packedIsolation.passed)
        #expect(report.packedIsolation.absDelta > CausalityIsolationEvaluator.maxBpbGain)
        #expect(report.failures.contains { $0.contains("packed doc isolation") })
    }

    @Test("Non-bijective and out-of-bounds BOS/EOS tokenizers fail the verify tokenizer gate")
    func nonBijectiveAndOutOfBoundsTokenizersFail() throws {
        let context = try Self.makeContext(family: .qwen3Small, tokenizer: VerifyNonBijectiveTokenizer())
        let request = VerifyCheckpointRequest(documents: ["Mixed Case Text With Spaces"], windowSize: 8, stride: 4)
        let report = try MLXInferenceEngine.verifyCheckpoint(
            request,
            documents: request.documents,
            context: context
        )
        #expect(!report.passed)
        #expect(!report.tokenizer.passed)
        #expect(!report.tokenizer.originalRoundTripPassed)
        #expect(report.failures.contains { $0.contains("tokenizer:") })

        let badBoundsReport = VerifyTokenizerChecker.check(
            tokenizer: VerifyOutOfBoundsControlTokenizer(),
            vocabSize: 256,
            documents: ["hello world"]
        )
        #expect(!badBoundsReport.passed)
        #expect(!badBoundsReport.bosValid)
    }

    @Test("VerifyTokenizerWorker uses scrubbed environment, length-prefixed pipe framing, and -pgid timeout cancellation (DJ-14)")
    func workerSubprocessFramingAndTimeout() async throws {
        let scrubbed = ContainerRuntimeCommandBuilder.scrubbedEnvironment(from: [
            "OPENAI_API_KEY": "secret",
            "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
            "HOME": "/tmp",
        ])
        #expect(scrubbed["OPENAI_API_KEY"] == nil)
        #expect(scrubbed["DYLD_INSERT_LIBRARIES"] == nil)
        #expect(scrubbed["HOME"] == "/tmp")

        let reqFrame = try VerifyPipeFraming.encodeFrame(Data("{\"ping\":1}".utf8))
        let script = "if [ -n \"$OPENAI_API_KEY\" ]; then exit 2; fi; printf '\\000\\000\\000\\013{\"ok\":true}'"
        let reply = try await VerifyTokenizerWorker.runSubprocess(
            executablePath: "/bin/sh",
            arguments: ["-c", script],
            stdinFrame: reqFrame,
            timeoutSeconds: 5.0
        )
        #expect(String(decoding: reply, as: UTF8.self) == "{\"ok\":true}")

        let timeoutError = await #expect(throws: BasaltError.self) {
            _ = try await VerifyTokenizerWorker.runSubprocess(
                executablePath: "/bin/sh",
                arguments: ["-c", "sleep 30"],
                stdinFrame: reqFrame,
                timeoutSeconds: 0.15
            )
        }
        #expect(timeoutError?.localizedDescription.contains("timed out") == true)
    }
}

extension VerifyGateIntegrationTests {
    @Test("VerifyCommand validates CLI flags, window/stride bounds, and worker subcommand registration")
    func cliCommandParsingAndValidation() throws {
        let parsed = try VerifyCommand.Run.parse([
            "org/model", "--window", "256", "--stride", "128", "--marginalized-bpb", "--bpe-beam-width", "6", "--isolate", "--json"
        ])
        #expect(parsed.model == "org/model")
        #expect(parsed.window == 256)
        #expect(parsed.stride == 128)
        #expect(parsed.marginalizedBPB)
        #expect(parsed.bpeBeamWidth == 6)
        #expect(parsed.isolate)
        #expect(parsed.json)

        #expect(throws: (any Error).self) { try VerifyCommand.Run.parse(["org/model", "--window", "1"]) }
        #expect(throws: (any Error).self) { try VerifyCommand.Run.parse(["org/model", "--window", "64", "--stride", "128"]) }
        #expect(throws: (any Error).self) { try VerifyCommand.Run.parse(["org/model", "--bpe-beam-width", "32"]) }
        #expect(VerifyCommand.configuration.subcommands.count >= 2)
    }

    @Test("REST /v1/verify and MCP verify_checkpoint enforce auth, research-tools gating, 413 body limit, duplicate-key 400, and path containment")
    func restAndMcpSecurityGates() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let authRouter = Router(context: BasicRequestContext.self)
        authRouter.add(middleware: APIKeyAuthenticator(apiKey: "admin-secret", virtualKeys: [VirtualKey(key: "tenant-secret", id: "tenant")]))
        authRouter.add(middleware: JSONNestingLimitMiddleware())
        XrayController(orchestrator: orchestrator, researchTools: false).addVerifyRoutes(to: authRouter.group("/v1"))
        try await Application(router: authRouter).test(.router) { client in
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{\"windowSize\":64,\"stride\":32}")) {
                #expect($0.status == .unauthorized)
            }
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"], body: ByteBuffer(string: "{\"windowSize\":64,\"stride\":32}")) {
                #expect($0.status == .forbidden)
            }
        }
        let enabledRouter = Router(context: BasicRequestContext.self)
        enabledRouter.add(middleware: JSONNestingLimitMiddleware())
        XrayController(orchestrator: orchestrator, researchTools: true).addVerifyRoutes(to: enabledRouter.group("/v1"))
        let oversized = ByteBuffer(string: "{\"documents\":[\"" + String(repeating: "a", count: VerifyLimits.maxBodyBytes + 64) + "\"]}")
        try await Application(router: enabledRouter).test(.router) { client in
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json"], body: oversized) { #expect($0.status == .contentTooLarge) }
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{\"windowSize\":64,\"windowSize\":128}")) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{\"corpusPath\":\"/etc/passwd\"}")) { #expect($0.status == .badRequest) }
        }
        #expect(MCPToolCatalog.verifyCheckpointDescriptor.name == "verify_checkpoint")
        let parsedMCP = try VerifyCheckpointRequest(mcp: ["documents": ["hello world"], "windowSize": 64, "stride": 32, "marginalizedBPB": true])
        #expect(parsedMCP.windowSize == 64 && parsedMCP.marginalizedBPB)
        #expect(throws: MCPFailure.self) { _ = try VerifyCheckpointRequest(mcp: ["windowSize": 64, "stride": 128]) }
        let mcpServer = MCPServer(orchestrator: orchestrator) { _ in }
        await #expect(throws: MCPFailure.self) { _ = try await mcpServer.verifyCheckpoint(["corpusPath": "/etc/passwd"]) }
    }
}

extension VerifyGateIntegrationTests {
    @Test("Multi-merge BPE tokenizer produces beams.count > 1, prepends BOS for shared probability space, and computes marginalized BPB")
    func multiMergeBPEMarginalizedBPB() throws {
        let bpe = VerifyMultiMergeBPETokenizer()
        let doc = "the abc"
        let beams = VerifyTokenizerBeam.candidates(for: doc, tokenizer: bpe, maxBeamWidth: 4)
        #expect(beams.count > 1)
        let context = try Self.makeContext(family: .qwen3, tokenizer: bpe)
        var request = VerifyCheckpointRequest(
            documents: [doc],
            windowSize: 16,
            stride: 8,
            marginalizedBPB: true
        )
        request.bpeBeamWidth = 4
        let report = try MLXInferenceEngine.verifyCheckpoint(request, documents: [doc], context: context)
        #expect(report.passed)
        let marg = try #require(report.marginalizedBPB)
        #expect(marg.isFinite && marg > 0)
        let runner = LanguageModelVerifyRunner(model: context.model)
        let bosSeq = [VerifyMultiMergeBPETokenizer.bosID] + bpe.encode(text: doc, addSpecialTokens: false)
        let bosCanon = try VerifyCausalityProbe.evaluateWindowedNLL(tokens: bosSeq, windowSize: 16, stride: 8, runner: runner)
        let bosCanonBPB = try BPBMath.bpb(totalNats: bosCanon.nllNats, totalBytes: doc.utf8.count)
        #expect(marg < bosCanonBPB)
    }

    @Test("LanguageModelVerifyRunner packed varlen forward matches isolated forward and rejects -inf logits")
    func packedVarlenForwardAndNegInfRejection() throws {
        for family in [TinyModel.Family.qwen3Small, .gemma4] {
            let model = try TinyModel.make(family)
            let runner = LanguageModelVerifyRunner(model: model)
            let segs = [[3, 14, 27, 42, 55, 61, 72, 83, 94, 105], [9, 18, 33, 47, 52, 68, 79, 90]]
            let packed = try runner.forwardPackedSegments(segs)
            #expect(packed.count == 2)
            for (seg, packedLogits) in zip(segs, packed) {
                let caches = try runner.makeCaches()
                var state: LMOutput.State?
                let isoLogits = try runner.forward(tokens: seg, cache: caches, state: &state)
                eval(packedLogits, isoLogits)
                let diff = abs(packedLogits.asType(.float32) - isoLogits.asType(.float32)).max().item(Float.self)
                #expect(diff < 1e-3, "packed mismatch on \(family): \(diff)")
            }
        }
        let negRunner = NegInfVerifyRunner(model: try TinyModel.make(.qwen3Small))
        #expect(throws: BasaltError.self) {
            _ = try VerifyCausalityProbe.evaluateWindowedNLL(tokens: [1, 2, 3, 4], windowSize: 4, stride: 2, runner: negRunner)
        }
    }
}

extension VerifyGateIntegrationTests {
    @Test("VerifyCommand.Worker and VerifyTokenizerWorker.verifyIsolated return report.passed == false on exit 0 instead of throwing status 1")
    func workerEndToEndAndVerifyIsolated() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "verify-worker-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let (modelDir, vocabSize) = try Self.makeTempCheckpoint(in: dir)

        let passReq = VerifyTokenizerWorkerRequest(modelPath: modelDir.path, documents: ["ab"], vocabSize: vocabSize)
        let passFrame = try VerifyPipeFraming.encodeFrame(try VerifyJSONCodec.encode(passReq))
        let passRes = await VerifyCommand.Worker.handleFrame(passFrame, extraRoots: [dir.path])
        #expect(passRes.exitCode == 0 && passRes.response.ok)
        #expect(passRes.response.report?.passed == true && passRes.response.report?.isolated == true)

        let failReq = VerifyTokenizerWorkerRequest(modelPath: modelDir.path, documents: ["ab"], vocabSize: 4)
        let failFrame = try VerifyPipeFraming.encodeFrame(try VerifyJSONCodec.encode(failReq))
        let failRes = await VerifyCommand.Worker.handleFrame(failFrame, extraRoots: [dir.path])
        let failReport = try #require(failRes.response.report)
        #expect(failRes.exitCode == 0 && failRes.response.ok && !failReport.passed && !failReport.failures.isEmpty)

        let failScript = try Self.writeWorkerScript(in: dir, name: "fail_report", replyPayload: try VerifyJSONCodec.encode(failRes.response), exitCode: 0)
        let isolatedFail = try await VerifyTokenizerWorker.verifyIsolated(request: failReq, timeoutSeconds: 5.0, allowedRoots: [dir], executablePath: failScript.path)
        #expect(!isolatedFail.passed && isolatedFail.failures == failReport.failures)

        let errScript = try Self.writeWorkerScript(in: dir, name: "err_report", replyPayload: try VerifyJSONCodec.encode(VerifyTokenizerWorkerResponse(ok: false, error: "bad checkpoint")), exitCode: 0)
        await #expect(throws: BasaltError.self) {
            _ = try await VerifyTokenizerWorker.verifyIsolated(request: failReq, timeoutSeconds: 5.0, allowedRoots: [dir], executablePath: errScript.path)
        }
    }

    private static func makeTempCheckpoint(in dir: URL) throws -> (url: URL, vocabSize: Int) {
        let modelDir = dir.appending(path: "ckpt")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama","bos_token_id":1,"eos_token_id":2}"#.utf8).write(to: modelDir.appending(path: "config.json"))
        try Data(#"{"tokenizer_class":"PreTrainedTokenizer","unk_token":"<unk>","bos_token":"<s>","eos_token":"</s>"}"#.utf8)
            .write(to: modelDir.appending(path: "tokenizer_config.json"))
        var vocab: [String: Int] = ["<unk>": 0, "<s>": 1, "</s>": 2, "\n": 3, "\t": 4]
        var nextId = 5
        for code in 32 ... 126 {
            vocab[String(UnicodeScalar(code)!)] = nextId
            nextId += 1
        }
        vocab["ab"] = nextId
        let tokObj: [String: Any] = [
            "version": "1.0",
            "added_tokens": [["id": 0, "content": "<unk>", "special": true], ["id": 1, "content": "<s>", "special": true], ["id": 2, "content": "</s>", "special": true]],
            "normalizer": NSNull(), "pre_tokenizer": NSNull(), "decoder": NSNull(),
            "model": ["type": "BPE", "unk_token": "<unk>", "vocab": vocab, "merges": ["a b"]],
        ]
        try JSONSerialization.data(withJSONObject: tokObj).write(to: modelDir.appending(path: "tokenizer.json"))
        return (modelDir, nextId + 1)
    }

    @Test("Custom allowedRoots thread through MCPServer.verifyCheckpoint, XrayController.handleVerify, and MLXInferenceEngine")
    func customAllowedRootsThreading() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "verify-roots-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let corpusFile = dir.appending(path: "eval.txt")
        try Data("Alpha beta gamma delta epsilon.\n".utf8).write(to: corpusFile)

        let engine = try await TinyModel.engine(.qwen3Small)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let mcp = MCPServer(orchestrator: orchestrator) { _ in }
        let mcpResult = try await mcp.verifyCheckpoint(
            ["corpusPath": corpusFile.path, "windowSize": 8, "stride": 4, "checkTokenizerRoundtrip": false],
            allowedRoots: [dir]
        )
        #expect(mcpResult.isError != true)

        let router = Router(context: BasicRequestContext.self)
        let controller = XrayController(orchestrator: orchestrator, researchTools: true)
        router.post("/v1/verify") { req, _ in try await controller.handleVerify(request: req, allowedRoots: [dir]) }
        let bodyData = try JSONSerialization.data(
            withJSONObject: ["corpusPath": corpusFile.path, "windowSize": 8, "stride": 4, "checkTokenizerRoundtrip": false]
        )
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: bodyData)) { response in
                #expect(response.status == .ok)
                let decoded = try VerifyJSONCodec.makeDecoder().decode(VerifyCheckpointReport.self, from: Data(response.body.readableBytesView))
                #expect(decoded.passed)
            }
        }
    }

    private static func writeWorkerScript(in dir: URL, name: String, replyPayload: Data, exitCode: Int32) throws -> URL {
        let binURL = dir.appending(path: "\(name).bin")
        try VerifyPipeFraming.encodeFrame(replyPayload).write(to: binURL)
        let script = "#!/bin/sh\ncat >/dev/null\ncat '\(binURL.path)'\nexit \(exitCode)\n"
        let url = dir.appending(path: "\(name).sh")
        try Data(script.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }
}
