import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Evolve escalation value core and CLI: OverlayManifest f16 encoding, serve --overlay, and DPO guard flags (#978)")
struct EvolveEscalationCoreAndCLITests {
    static let sampleFingerprint = String(repeating: "a1b2c3d4", count: 8)

    @Test("OverlayManifest encodes/decodes f16 base64 factors, JSON, and file round-trip")
    func manifestRoundTrip() throws {
        let input: [Float] = [0.0, 0.5, -1.25, 2.5, -0.125, 3.0]
        let output: [Float] = [1.0, -0.5, 0.25, -4.0]
        var gate = GateRequest(heldOut: ["The quick brown fox"], maxKL: 0.25, maxPerplexityRise: 0.15)
        gate.target = [GateTarget(prompt: "2 + 2 =", expected: "4")]
        let manifest = try OverlayManifest(
            kind: .steeringCommit,
            layer: 2,
            module: "model.layers.2.mlp.down_proj",
            factors: OverlayManifest.RankOneFactors(input: input, output: output, scale: 1.5),
            gates: gate,
            fingerprint: Self.sampleFingerprint
        )
        let json = try manifest.toJSON()
        let decoded = try OverlayManifest.fromJSON(json)
        #expect(decoded == manifest)
        let factors = try decoded.decodedFactors()
        #expect(factors.input == input && factors.output == output && factors.scale == 1.5)
        #expect(OverlayManifest.inferredLayer(from: manifest.module) == 2)

        let file = FileManager.default.temporaryDirectory.appending(path: "overlay-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(json.utf8).write(to: file)
        #expect(try OverlayManifest.load(fromFile: file.path) == manifest)
    }

    @Test("OverlayManifest rejects malformed base64, shape mismatch, non-finite f16/f32 values, bad version, and invalid fingerprint")
    func manifestValidationRejections() throws {
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.encodeFloat16([]) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.encodeFloat16([1.0, .nan]) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.encodeFloat16([.infinity]) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.encodeFloat16([70_000.0]) }

        let nanF16Base64 = Data([0x00, 0x7E]).base64EncodedString()
        let infF16Base64 = Data([0x00, 0x7C]).base64EncodedString()
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.decodeFloat16(nanF16Base64, expectedCount: 1) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.decodeFloat16(infF16Base64, expectedCount: 1) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.decodeFloat16("!!!not-base64!!!", expectedCount: 1) }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.decodeFloat16(Data([0x00, 0x3C]).base64EncodedString(), expectedCount: 2) }

        let valid = try OverlayManifest(
            kind: .rankOneAdapter,
            layer: 0,
            module: "model.layers.0.mlp.down_proj",
            factors: OverlayManifest.RankOneFactors(input: [1.0, -0.5], output: [0.25], scale: 1.0),
            gates: nil,
            fingerprint: Self.sampleFingerprint
        )
        var badVersion = valid; badVersion.version = 2
        var badFingerprint = valid; badFingerprint.fingerprint = "short"
        var badModule = valid; badModule.module = "../escape"
        var badScale = valid; badScale.scale = .nan
        var badCount = valid; badCount.uCount = 5
        var badF16 = valid; badF16.v = nanF16Base64
        for candidate in [badVersion, badFingerprint, badModule, badScale, badCount, badF16] {
            #expect(throws: BasaltError.self) { try candidate.validate() }
        }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.fromJSON("{not json") }
        #expect(throws: BasaltError.self) { _ = try OverlayManifest.load(fromFile: "/dev/zero") }
    }

    @Test("CLI parses repeatable serve --overlay and models train --dpo-pairs with sharpening-tax/entropy flags")
    func cliParsing() throws {
        let serve = try ServeCommand.parse(["--overlay", "a.json", "--overlay", "b.json"])
        #expect(serve.overlays == ["a.json", "b.json"])
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--overlay", "   "]) }

        let train = try TrainSubcommand.parse([
            "org/model", "--dpo-pairs", "pairs.jsonl", "--dpo-beta", "0.2",
            "--max-sharpening-tax", "0.55", "--min-entropy", "0.15",
        ])
        #expect(train.dpoPairs == "pairs.jsonl")
        #expect(Swift.abs(train.maxSharpeningTax - 0.55) < 1e-6)
        #expect(Swift.abs(train.minEntropy - 0.15) < 1e-6)
        let built = train.buildDPOConfig(pairsPath: "pairs.jsonl", method: nil, effectiveLR: 1e-4, outputPath: nil, initialAdapterPath: nil)
        #expect(Swift.abs(built.maxSharpeningTax - 0.55) < 1e-6)
        #expect(Swift.abs(built.minEntropy - 0.15) < 1e-6)

        for invalid in [
            ["org/model", "--dpo-pairs", "pairs.jsonl", "--max-sharpening-tax", "0"],
            ["org/model", "--dpo-pairs", "pairs.jsonl", "--max-sharpening-tax", "1.5"],
            ["org/model", "--dpo-pairs", "pairs.jsonl", "--min-entropy=-0.1"],
        ] {
            #expect(throws: (any Error).self, "\(invalid)") { _ = try TrainSubcommand.parse(invalid) }
        }
    }

    @Test("MCP overlay_import argument validation rejects missing, duplicate, or malformed inputs")
    func mcpImportArgumentValidation() throws {
        let valid = try OverlayManifest(
            kind: .rankOneAdapter,
            layer: 0,
            module: "model.layers.0.mlp.down_proj",
            factors: OverlayManifest.RankOneFactors(input: [1.0], output: [0.5], scale: 1.0),
            gates: nil,
            fingerprint: Self.sampleFingerprint
        )
        let json = try valid.toJSON()
        let parsed = try OverlayImportArguments(mcp: ["json": json])
        #expect(parsed.manifest == valid && parsed.gate == nil)

        for badArgs: [String: Any] in [
            [:],
            ["json": json, "path": "/tmp/a.json"],
            ["json": "not-json"],
            ["path": ""],
            ["json": 42],
        ] {
            let failure = #expect(throws: MCPFailure.self) { _ = try OverlayImportArguments(mcp: badArgs) }
            #expect(failure?.code == -32602)
        }
    }
}

@Suite("Overlay portability end-to-end on TinyModel Qwen3: export, restart, import, fingerprint, gate, and idle guard (#978)", .serialized, .timeLimit(.minutes(2)))
struct OverlayPortabilityEngineTests {
    static let downProj = "model.layers.0.mlp.down_proj"
    static let heldOut = ["The quick brown fox", "2 + 2 ="]
    static let prompts = [
        "alpha one", "beta two", "gamma three", "delta four", "epsilon five",
        "zeta six", "eta seven", "theta eight", "iota nine", "kappa ten",
    ]

    @Test("Exporting a rank-1 overlay, restarting a fresh engine, and importing via MCP or serve --overlay gives identical greedy tokens on 10 prompts")
    func exportRestartImportIdenticalGreedyTokens() async throws {
        let engine1 = try await Self.engine(.qwen3)
        let container1 = try #require(await engine1.container)
        let baseLogits = try await WeightDeltaTests.logits(container1)
        let u = (0 ..< 128).map { Float(Float16(Double(($0 % 7) - 3) * 0.25)) }
        let v = (0 ..< 64).map { Float(Float16(Double(($0 % 5) - 2) * 0.25)) }
        let gate = GateRequest(heldOut: Self.heldOut, maxKL: 100, maxPerplexityRise: 100)

        let applied = try await engine1.applyAdapter(.rankOne(module: Self.downProj, input: u, output: v, scale: 0.75), gate: gate)
        let overlay1 = try #require(applied.overlay)
        #expect(applied.report?.passed == true)
        #expect(try await WeightDeltaTests.logits(container1) != baseLogits)
        let expectedTokens = try await Self.greedyTokens(in: container1, prompts: Self.prompts)
        let expectedText = try await Self.greedyText(on: engine1, prompts: Self.prompts)

        let capturer1 = OutputCapturer()
        let server1 = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine1)) { capturer1.capture($0) }.withResearchTools(true)
        let exportedText = try await Self.callMCPTool(server1, capturer: capturer1, name: "overlay_export", arguments: ["id": overlay1.id.rawValue])
        let manifest = try OverlayManifest.fromJSON(exportedText)
        #expect(manifest.kind == .rankOneAdapter && manifest.layer == 0 && manifest.module == Self.downProj)
        #expect(manifest.uCount == 128 && manifest.vCount == 64 && manifest.gates == gate)

        let engine2 = try await Self.engine(.qwen3)
        let container2 = try #require(await engine2.container)
        let capturer2 = OutputCapturer()
        let server2 = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine2)) { capturer2.capture($0) }.withResearchTools(true)
        let importText = try await Self.callMCPTool(server2, capturer: capturer2, name: "overlay_import", arguments: ["json": exportedText])
        let importedVerdict = try JSONDecoder().decode(AdapterVerdict.self, from: Data(importText.utf8))
        let overlay2 = try #require(importedVerdict.overlay)
        #expect(importedVerdict.report?.passed == true)
        #expect(try await Self.greedyTokens(in: container2, prompts: Self.prompts) == expectedTokens)
        #expect(try await Self.greedyText(on: engine2, prompts: Self.prompts) == expectedText)
        try await engine2.undo(overlay2.id)
        #expect(try await WeightDeltaTests.logits(container2) == baseLogits)

        let file = FileManager.default.temporaryDirectory.appending(path: "serve-overlay-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(exportedText.utf8).write(to: file)
        let engine3 = try await Self.engine(.qwen3)
        let container3 = try #require(await engine3.container)
        let orch3 = ModelOrchestratorActor(engine: engine3)
        try await ServeCommand.parse(["--overlay", file.path]).loadOverlays(into: orch3)
        #expect(try await Self.greedyTokens(in: container3, prompts: Self.prompts) == expectedTokens)
    }

    @Test("Exporting a committed steering overlay preserves steering kind/layer and replays identically across fresh engines")
    func steeringCommitExportAndReplay() async throws {
        let engine1 = try await Self.engine(.qwen3)
        let found = try await engine1.contrast(LabSteerTests.contrast)
        var commit = SteeringCommit(
            layer: found.bestLayer,
            direction: found.direction,
            scale: 4,
            gate: GateRequest(heldOut: Self.heldOut, maxKL: 100, maxPerplexityRise: 100)
        )
        commit.positive = LabSteerTests.positive
        let verdict1 = try await engine1.commitSteering(commit)
        let overlay1 = try #require(verdict1.overlay)
        let manifest = try await engine1.exportOverlay(overlay1.id)
        #expect(manifest.kind == .steeringCommit && manifest.layer == found.bestLayer)
        #expect(manifest.gates == commit.gate)

        let engine2 = try await Self.engine(.qwen3)
        let container2 = try #require(await engine2.container)
        let baseLogits = try await WeightDeltaTests.logits(container2)
        let verdict2 = try await engine2.importOverlay(manifest, gate: nil)
        #expect(verdict2.overlay != nil && verdict2.report?.passed == true)
        #expect(try await WeightDeltaTests.logits(container2) != baseLogits)
        let tokens2 = try await Self.greedyTokens(in: container2, prompts: Self.prompts)

        let engine3 = try await Self.engine(.qwen3)
        let container3 = try #require(await engine3.container)
        let verdict3 = try await engine3.importOverlay(manifest, gate: nil)
        #expect(verdict3.overlay != nil && verdict3.report?.passed == true)
        #expect(try await Self.greedyTokens(in: container3, prompts: Self.prompts) == tokens2)
    }

    @Test("Import refuses mismatched ParameterFingerprint, failing gate_check, and active generation without activating any overlay")
    func importRefusalsLeaveZeroOverlays() async throws {
        let sourceEngine = try await Self.engine(.qwen3)
        let u = (0 ..< 128).map { Float(Float16(Double(($0 % 7) - 3) * 0.25)) }
        let v = (0 ..< 64).map { Float(Float16(Double(($0 % 5) - 2) * 0.25)) }
        let looseGate = GateRequest(heldOut: Self.heldOut, maxKL: 100, maxPerplexityRise: 100)
        let sourceOverlay = try #require(
            try await sourceEngine.applyAdapter(.rankOne(module: Self.downProj, input: u, output: v, scale: 0.75), gate: looseGate).overlay
        )
        let exported = try await sourceEngine.exportOverlay(sourceOverlay.id)

        let otherModelEngine = try await Self.engine(.qwen3Small)
        let otherContainer = try #require(await otherModelEngine.container)
        await #expect(throws: BasaltError.self) {
            _ = try await otherModelEngine.importOverlay(exported, gate: nil)
        }
        #expect(await otherModelEngine.overlays().isEmpty)
        #expect(await LabGateTests.loraLayers(otherContainer) == 0)

        let strictEngine = try await Self.engine(.qwen3)
        let strictContainer = try #require(await strictEngine.container)
        let pristineLogits = try await WeightDeltaTests.logits(strictContainer)
        var strictManifest = exported
        strictManifest.gates = GateRequest(heldOut: Self.heldOut, maxKL: 0, maxPerplexityRise: 0)
        let failedVerdict = try await strictEngine.importOverlay(strictManifest, gate: nil)
        #expect(failedVerdict.overlay == nil && failedVerdict.report?.passed == false)
        #expect(await strictEngine.overlays().isEmpty)
        #expect(await LabGateTests.loraLayers(strictContainer) == 0)
        #expect(try await WeightDeltaTests.logits(strictContainer) == pristineLogits)

        let strictOrch = ModelOrchestratorActor(engine: strictEngine)
        let serveCmd = try ServeCommand.parse([])
        await #expect(throws: BasaltError.self) {
            _ = try await serveCmd.applyOverlayManifests([strictManifest], into: strictOrch)
        }
        #expect(await strictEngine.overlays().isEmpty)

        let busyEngine = try await Self.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: busyEngine, gate: GenerationGate(maxConcurrent: 2))
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }.withResearchTools(true)
        let ticket = try await orchestrator.gate.admit(priority: .standard)
        let busyLine = try await Self.dispatchMCP(server, capturer: capturer, name: "overlay_import", arguments: ["json": try exported.toJSON()])
        #expect(busyLine.contains("-32012"))
        #expect(await busyEngine.overlays().isEmpty)
        await orchestrator.gate.release(ticket)

        let idleText = try await Self.callMCPTool(server, capturer: capturer, name: "overlay_import", arguments: ["json": try exported.toJSON()])
        let idleVerdict = try JSONDecoder().decode(AdapterVerdict.self, from: Data(idleText.utf8))
        #expect(idleVerdict.overlay != nil && idleVerdict.report?.passed == true)
    }
}

extension OverlayPortabilityEngineTests {
    static func engine(_ family: TinyModel.Family) async throws -> MLXInferenceEngine {
        let engine = try await TinyModel.engine(family)
        await engine.skipJournalForDeltaTests()
        return engine
    }

    static func greedyTokens(in container: ModelContainer, prompts: [String]) async throws -> [[Int]] {
        try await container.performEvaluating(nonSendable: prompts) { context, prompts in
            try prompts.map { prompt in
                let ids = ModelProbe.encoded(prompt, context.tokenizer)
                let params = GenerateParameters(maxTokens: 10, temperature: 0)
                var iterator = try TokenIterator(
                    input: LMInput(tokens: MLXArray(ids.map(Int32.init))),
                    model: context.model,
                    parameters: params
                )
                var generated: [Int] = []
                while let token = iterator.next() {
                    generated.append(token)
                }
                return generated
            }
        }
    }

    static func greedyText(on engine: MLXInferenceEngine, prompts: [String]) async throws -> [String] {
        var outputs: [String] = []
        for prompt in prompts {
            let response = try await engine.generate(request: GenerationRequest(prompt: prompt, maxTokens: 10, temperature: 0))
            outputs.append(response.generatedText)
        }
        return outputs
    }

    static func dispatchMCP(
        _ server: MCPServer,
        capturer: OutputCapturer,
        name: String,
        arguments: [String: Any]
    ) async throws -> String {
        let before = capturer.lines.count
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": before + 1,
            "method": "tools/call",
            "params": ["name": name, "arguments": arguments],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        let line = try #require(String(data: data, encoding: .utf8))
        await server.dispatch(line)
        #expect(capturer.lines.count == before + 1)
        return try #require(capturer.lines.last)
    }

    static func callMCPTool(
        _ server: MCPServer,
        capturer: OutputCapturer,
        name: String,
        arguments: [String: Any]
    ) async throws -> String {
        let line = try await dispatchMCP(server, capturer: capturer, name: name, arguments: arguments)
        let obj = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(obj["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        return try #require(content.first?["text"] as? String)
    }
}

@Suite("Offline DPO Sharpening-Tax and entropy guard on TinyModel Qwen3 (#978)", .serialized, .timeLimit(.minutes(2)))
struct OfflineDPOEntropyGuardTests {
    private static func writePairs(_ lines: [String], to directory: URL, name: String) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(component: name)
        try Data(lines.joined(separator: "\n").utf8).write(to: file)
        return file
    }

    @Test("Normal DPO pairs pass the sharpening-tax/entropy guard and report entropy metrics; collapsing entropy or sharpening-tax stops with the guard error and writes no adapter")
    func dpoEntropyAndSharpeningTaxGuard() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "dpo-guard-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let normalPairs = try Self.writePairs([
            #"{"prompt":"Choose a calm greeting.","chosen":"hello warm morning friend","rejected":"zzzzz qqqqq xxxxx"}"#,
            #"{"prompt":"Pick a short colour.","chosen":"bright clear azure blue","rejected":"xxxxx vvvvv kkkkk"}"#,
        ], to: scratch, name: "normal.jsonl")
        let collapsePairs = try Self.writePairs([
            #"{"prompt":"Repeat a.","chosen":"aaaaaaaaaaaaaaaa","rejected":"bcdefghijklmnopq"}"#,
            #"{"prompt":"Repeat a again.","chosen":"aaaaaaaaaaaaaaaa","rejected":"zyxwvutsrqponmlk"}"#,
        ], to: scratch, name: "collapse.jsonl")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let pristineLogits = try await WeightDeltaTests.logits(container)

        let normalOut = scratch.appending(component: "normal-adapter")
        var normalConfig = OfflineDPOConfig(pairsPath: normalPairs.path, beta: 0.2, iterations: 4, learningRate: 1e-3, batchSize: 2, maxSeqLen: 128)
        (normalConfig.rank, normalConfig.layers, normalConfig.output) = (4, [2, 3], normalOut.path)
        let report = try await engine.trainOfflineDPO(normalConfig)
        #expect(report.losses.count == 4 && report.losses.allSatisfy(\.isFinite))
        let h0 = try #require(report.entropyBefore)
        let h1 = try #require(report.entropyAfter)
        let tax = try #require(report.sharpeningTax)
        #expect(h0 > 0 && h1 > 0 && tax.isFinite)
        #expect(FileManager.default.fileExists(atPath: normalOut.appending(component: "adapters.safetensors").path))
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)

        let collapseH0 = try await container.perform { context in
            let parsed = try PreferencePairsLoader.load(from: collapsePairs.path)
            let tokenized = try OfflineDPOTrainer.tokenize(parsed, maxSeqLen: 128, context: context)
            return ADPOTrainer.policyEntropy(model: context.model, pairs: tokenized)
        }
        let minEntOut = scratch.appending(component: "min-ent-adapter")
        var minEntConfig = OfflineDPOConfig(pairsPath: collapsePairs.path, beta: 0.5, iterations: 15, learningRate: 2e-2, batchSize: 2, maxSeqLen: 128)
        (minEntConfig.rank, minEntConfig.layers, minEntConfig.output) = (4, [0, 1, 2, 3], minEntOut.path)
        minEntConfig.minEntropy = collapseH0 * 0.9999
        minEntConfig.maxSharpeningTax = 0.99
        let minEntError = await #expect(throws: BasaltError.self) { _ = try await engine.trainOfflineDPO(minEntConfig) }
        #expect(minEntError?.localizedDescription.contains("sharpening-tax/entropy guard") == true)
        #expect(!FileManager.default.fileExists(atPath: minEntOut.appending(component: "adapters.safetensors").path))
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)

        let lowBaseOut = scratch.appending(component: "low-base-adapter")
        var lowBaseConfig = OfflineDPOConfig(pairsPath: normalPairs.path, beta: 0.2, iterations: 2, learningRate: 1e-3, batchSize: 2, maxSeqLen: 128)
        (lowBaseConfig.rank, lowBaseConfig.layers, lowBaseConfig.output) = (4, [2, 3], lowBaseOut.path)
        lowBaseConfig.minEntropy = h0 + 1.0
        lowBaseConfig.maxSharpeningTax = 0.99
        let lowBaseReport = try await engine.trainOfflineDPO(lowBaseConfig)
        #expect(lowBaseReport.losses.count == 2)

        let taxOut = scratch.appending(component: "tax-adapter")
        var taxConfig = OfflineDPOConfig(pairsPath: collapsePairs.path, beta: 0.5, iterations: 15, learningRate: 2e-2, batchSize: 2, maxSeqLen: 128)
        (taxConfig.rank, taxConfig.layers, taxConfig.output) = (4, [0, 1, 2, 3], taxOut.path)
        taxConfig.maxSharpeningTax = 1e-4
        let taxError = await #expect(throws: BasaltError.self) { _ = try await engine.trainOfflineDPO(taxConfig) }
        #expect(taxError?.localizedDescription.contains("sharpening-tax/entropy guard") == true)
        #expect(!FileManager.default.fileExists(atPath: taxOut.appending(component: "adapters.safetensors").path))
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)
    }
}
