import ArgumentParser
import BasaltDKECore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct TestASCIITokenizer: MLXLMCommon.Tokenizer {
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
        guard token.utf8.count == 1, let first = token.utf8.first else { return nil }
        return Int(first)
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

private struct TestASCIIInputProcessor: UserInputProcessor {
    let tokenizer = TestASCIITokenizer()

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private final class ParityProbe: ForwardProbe {
    let targetLayer: Int
    var captured: MLXArray?

    init(targetLayer: Int) {
        self.targetLayer = targetLayer
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        if layer == targetLayer { captured = hidden }
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("BWSE Overlay Store, PartialForwardCapable, Stacking, Recompile & Locality (#1033)", .serialized)
struct BWSEOverlayStoreTests {
    static func asciiVocab(size: Int = 256) -> VocabRawBytesTable {
        VocabRawBytesTable(tokenBytes: (0 ..< size).map { [UInt8($0 % 256)] })
    }

    static func calibrateTiny(container: ModelContainer, layer: Int = 2, projectedDim: Int = 16) async throws -> (DKECalibArtifact, String) {
        let corpus = [
            "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
            "Two plus three equals five when counting integers sequentially.",
            "Photosynthesis transforms sunlight inside chloroplasts into chemical bonds.",
            "Binary search divides sorted intervals in half on every step.",
            "Mount Everest rises high above sea level in the Himalayas.",
            "Ocean tides follow lunar gravity across continental shelves.",
            "Granite consists primarily of quartz and feldspar minerals.",
            "Copper wires carry electric current with low resistive loss.",
        ]
        let tokenIDs = await container.perform { context in
            WhiteningCalibrator.tokenizeDocuments(corpus, tokenizer: context.tokenizer)
        }
        let (artifact, _) = try await WhiteningCalibrator.calibrate(
            container: container,
            tokenIDs: tokenIDs,
            config: WhiteningCalibrationConfig(layer: layer, projectedDim: projectedDim, minTokens: 16, negBankSize: 64, batchTokens: 64))
        let sha = try DKERuleCompiler.sha256Hex(of: artifact)
        return (artifact, sha)
    }

    static func asciiContainer(family: TinyModel.Family = .qwen3, model overrideModel: (any LanguageModel)? = nil) throws -> ModelContainer {
        let model = try overrideModel ?? TinyModel.make(family)
        return ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"),
                model: model,
                processor: TestASCIIInputProcessor(),
                tokenizer: TestASCIITokenizer()))
    }

    @Test("PartialForwardRunner matches full-model ForwardProbe on qwen3, gemma4, and FlintModel, and matches full logits on gemma3")
    func partialForwardParityAcrossArchitectures() async throws {
        let probeFamilies: [TinyModel.Family] = [.qwen3, .gemma4, .flint]
        let tokens = MLXArray([Int32(65), 66, 67, 68, 69]).reshaped(1, 5)
        let lStar = 2

        for family in probeFamilies {
            let model = try TinyModel.make(family)
            if family == .flint {
                #expect(model is any PartialForwardCapable)
            }
            let runner = PartialForwardRunner(model: model)
            #expect(runner.usesPrefixOnlyPath)
            let partial = try runner.partialForwardHiddenStates(tokens: tokens, throughLayer: lStar)
            let targetHidden = try #require(partial[lStar])
            #expect(partial.keys.allSatisfy { $0 <= lStar })
            #expect(partial[lStar + 1] == nil)

            let probe = ParityProbe(targetLayer: lStar)
            let cache = (try? model.newCache(parameters: nil)) ?? []
            if let probable = model as? any BasaltProbableModel {
                _ = probable.forwardWithProbe(tokens, cache: cache, probe: probe)
            } else {
                _ = withBasaltForwardProbe(probe) {
                    model(LMInput.Text(tokens: tokens), cache: cache, state: nil).logits
                }
            }
            let fullHidden = try #require(probe.captured)
            let diff = abs(targetHidden.asType(.float32) - fullHidden.asType(.float32)).max()
            eval(diff)
            #expect(diff.item(Float.self) < 1e-4)
        }

        let gemma3 = try TinyModel.make(.gemma3)
        let gemma3Runner = PartialForwardRunner(model: gemma3)
        #expect(gemma3Runner.usesPrefixOnlyPath)
        let gemma3Partial = try gemma3Runner.partialForwardHiddenStates(tokens: tokens, throughLayer: lStar)
        #expect(gemma3Partial[lStar] != nil)
        #expect(gemma3Partial.keys.allSatisfy { $0 <= lStar })
        let graph = try #require(CoDesignModelGraph(gemma3))
        let graphLogits = graph.forward(tokens: tokens, cache: nil)
        let stockLogits = gemma3(LMInput.Text(tokens: tokens), cache: try gemma3.newCache(parameters: nil), state: nil).logits
        let gemma3Diff = abs(graphLogits.asType(.float32) - stockLogits.asType(.float32)).max()
        eval(gemma3Diff)
        #expect(gemma3Diff.item(Float.self) < 1e-4)
    }

    private static func compileStackingArtifacts(
        compiler: DKERuleCompiler,
        container: ModelContainer
    ) async throws -> (base: BWSEArtifact, tenant: BWSEArtifact, session: BWSEArtifact) {
        let baseRuleID = UUID()
        let baseRule = FactEditRule(
            metadata: FactRuleMetadata(id: baseRuleID),
            subjectAliases: ["Eiffel Tower"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Madrid", boundaryPolicy: .autoSpace))
        let secondaryBase = FactEditRule(
            subjectAliases: ["Colosseum"],
            calibrationPrompts: ["The Colosseum stands in"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Milan", boundaryPolicy: .autoSpace))
        let tenantRule = FactEditRule(
            metadata: FactRuleMetadata(replacesRuleID: baseRuleID),
            subjectAliases: ["Eiffel Tower"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Lyon", boundaryPolicy: .autoSpace))
        let sessionRule = FactEditRule(
            metadata: FactRuleMetadata(replacesRuleID: tenantRule.id),
            subjectAliases: ["Eiffel Tower"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Nice", boundaryPolicy: .autoSpace))
        let tombstoneSecondary = FactEditRule(
            metadata: FactRuleMetadata(replacesRuleID: secondaryBase.id, tombstone: true),
            subjectAliases: ["Colosseum"],
            calibrationPrompts: ["The Colosseum stands in"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "", mode: .suppress))
        return try await container.performEvaluating(nonSendable: ()) { context, _ in
            let runner = PartialForwardRunner(model: context.model)
            let b = try compiler.compileArtifact(BWSEArtifact(rules: [baseRule, secondaryBase], defaultPrecedence: .base), runner: runner, tokenizer: context.tokenizer).artifact
            let t = try compiler.compileArtifact(BWSEArtifact(rules: [tenantRule, tombstoneSecondary], defaultPrecedence: .tenant), runner: runner, tokenizer: context.tokenizer).artifact
            let s = try compiler.compileArtifact(BWSEArtifact(rules: [sessionRule], defaultPrecedence: .session), runner: runner, tokenizer: context.tokenizer).artifact
            return (b, t, s)
        }
    }

    @Test("BWSEOverlayStore enforces stacking precedence session > tenant > base, tombstone, and CoW cloning without weight mutation")
    func stackingPrecedenceTombstoneAndClone() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-store-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let container = try Self.asciiContainer(family: .qwen3)
        let (calib, calibSHA) = try await Self.calibrateTiny(container: container)
        let modelFPBefore = await container.performEvaluating(nonSendable: ()) { context, _ in
            WhiteningCalibrator.resolveModelFingerprint(model: context.model)
        }
        try DKECalibFormat.write(calib, to: dir.appending(component: "calib.dke-calib"))
        let (store, compiler) = await BWSEOverlayStore.makeStore(
            calibration: calib, calibSHA256: calibSHA, container: container, options: BWSEStoreOptions(vocabOverride: Self.asciiVocab()))
        let compiledOverlays = try await Self.compileStackingArtifacts(compiler: compiler, container: container)

        let baseURL = dir.appending(component: "base.bwse")
        let tenantURL = dir.appending(component: "tenant.bwse")
        let sessionURL = dir.appending(component: "session.bwse")
        try await store.register(compiledOverlays.base, named: "base", sourceURL: baseURL)
        try await store.register(compiledOverlays.tenant, named: "tenant_a", sourceURL: tenantURL)
        try await store.register(compiledOverlays.session, named: "session_x", sourceURL: sessionURL)
        try await store.saveOverlay(named: "base", to: baseURL)
        try await store.saveOverlay(named: "tenant_a", to: tenantURL)
        try await store.saveOverlay(named: "session_x", to: sessionURL)

        let cowDest = dir.appending(component: "base-clone.bwse")
        _ = try await store.cloneOverlay(named: "base", to: cowDest)
        #expect(FileManager.default.fileExists(atPath: cowDest.path))

        let baseSnap = try #require(try await store.snapshot(forStack: ["base"]))
        #expect(baseSnap.rules.count == 2)
        let tenantSnap = try #require(try await store.snapshot(forStack: ["base", "tenant_a"]))
        #expect(tenantSnap.rules.count == 1 && tenantSnap.rules[0].rule.targetText == "Lyon")
        let sessionSnap = try #require(try await store.snapshot(forStack: ["base", "tenant_a", "session_x"]))
        #expect(sessionSnap.rules.count == 1 && sessionSnap.rules[0].rule.targetText == "Nice")

        let modelFPAfter = await container.performEvaluating(nonSendable: ()) { context, _ in
            WhiteningCalibrator.resolveModelFingerprint(model: context.model)
        }
        #expect(modelFPAfter == modelFPBefore)
    }
}

@Suite("BWSE Overlay Store Recompile, HTTP & Locality (#1033)", .serialized)
struct BWSEOverlayStoreTestsExtended {
    @Test("Cross-quantization round trip detects BF16-to-4bit fingerprint change and recompiles .bwse via PartialForwardRunner")
    func crossQuantizationRecompileRoundTrip() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-xquant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fpModel = try TinyModel.make(.qwen3)
        let fpContainer = try BWSEOverlayStoreTests.asciiContainer(family: .qwen3, model: fpModel)
        let (fpCalib, fpCalibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(container: fpContainer)
        let (_, fpCompiler) = await BWSEOverlayStore.makeStore(calibration: fpCalib, calibSHA256: fpCalibSHA, container: fpContainer)

        let rule = FactEditRule(
            subjectAliases: ["Atlantia"],
            calibrationPrompts: ["The capital of Atlantia is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "New Atlantis", boundaryPolicy: .autoSpace))
        let fpCompiled = try await fpContainer.performEvaluating(nonSendable: ()) { context, _ in
            let runner = PartialForwardRunner(model: context.model)
            return try fpCompiler.compileArtifact(BWSEArtifact(rules: [rule]), runner: runner, tokenizer: context.tokenizer).artifact
        }
        let bwseURL = dir.appending(component: "portable.bwse")
        try BWSEFormat.write(fpCompiled, to: bwseURL)

        let qModel = try TinyModel.make(.qwen3)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4)
        let qContainer = try BWSEOverlayStoreTests.asciiContainer(family: .qwen3, model: qModel)
        let (qCalib, qCalibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(container: qContainer)
        let (_, qCompiler) = await BWSEOverlayStore.makeStore(calibration: qCalib, calibSHA256: qCalibSHA, container: qContainer)

        let staleArtifact = try BWSEFormat.read(from: bwseURL)
        #expect(!staleArtifact.cacheHit(
            modelFP: qCompiler.modelFP,
            tokSHA256: qCompiler.tokSHA256,
            calibSHA256: qCalibSHA,
            layer: qCalib.layer,
            projectedDim: qCalib.projectedDim))

        let qCompiled = try await qContainer.performEvaluating(nonSendable: ()) { context, _ in
            let runner = PartialForwardRunner(model: context.model)
            return try qCompiler.compileArtifact(staleArtifact, runner: runner, tokenizer: context.tokenizer)
        }
        #expect(!qCompiled.report.cacheHit)
        #expect(qCompiled.report.recompiledRules == 1)
        #expect(qCompiled.artifact.overlayFP == staleArtifact.overlayFP)
        #expect(qCompiled.artifact.cacheHit(
            modelFP: qCompiler.modelFP,
            tokSHA256: qCompiler.tokSHA256,
            calibSHA256: qCalibSHA,
            layer: qCalib.layer,
            projectedDim: qCalib.projectedDim))

        try BWSEFormat.write(qCompiled.artifact, to: bwseURL, preservingCoWFrom: bwseURL)
        let cachedLoad = try await BWSEOverlayStore.loadFromDisk(
            calibrationURL: {
                let u = dir.appending(component: "q.dke-calib")
                try DKECalibFormat.write(qCalib, to: u)
                return u
            }(),
            overlays: [(name: "base", url: bwseURL)],
            container: qContainer,
            options: BWSEStoreOptions(vocabOverride: BWSEOverlayStoreTests.asciiVocab()))
        #expect(cachedLoad.reports["base"]?.cacheHit == true)
        #expect(await cachedLoad.store.registeredNames() == ["base"])
    }

    @Test("X-Basalt-DKE-Overlay rejects unknown names, raw file paths, and empty headers with HTTP 400 and routes valid stacks")
    func restHeaderValidationAndRouting() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-http-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let (calib, _) = try await BWSEOverlayStoreTests.calibrateTiny(container: container)
        let calibURL = dir.appending(component: "c.dke-calib")
        try DKECalibFormat.write(calib, to: calibURL)

        let r1 = FactEditRule(
            subjectAliases: ["Paris"],
            calibrationPrompts: ["Paris is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Lyon"))
        let r2 = FactEditRule(
            metadata: FactRuleMetadata(replacesRuleID: r1.id),
            subjectAliases: ["Paris"],
            calibrationPrompts: ["Paris is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Nice"))
        let baseURL = dir.appending(component: "base.bwse")
        let tenantURL = dir.appending(component: "tenant.bwse")
        try BWSEFormat.write(BWSEArtifact(rules: [r1], defaultPrecedence: .base), to: baseURL)
        try BWSEFormat.write(BWSEArtifact(rules: [r2], defaultPrecedence: .tenant), to: tenantURL)

        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadDKEOverlays(calibrationURL: calibURL, overlays: [("base", baseURL), ("tenant_a", tenantURL)])

        let app = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/tiny-qwen3")).makeRouter())
        let body = #"{"model": "local", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}"#
        let headerName = try #require(HTTPField.Name("x-basalt-dke-overlay"))

        try await app.test(.router) { client in
            for badValue in ["unknown_tenant", "/tmp/evil.bwse", "../base.bwse", ""] {
                let headers: HTTPFields = [.contentType: "application/json", headerName: badValue]
                try await client.execute(uri: "/v1/chat/completions", method: .post, headers: headers, body: ByteBuffer(string: body)) { res in
                    #expect(res.status == .badRequest)
                }
            }
            let goodHeaders: HTTPFields = [.contentType: "application/json", headerName: "base,tenant_a"]
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: goodHeaders, body: ByteBuffer(string: body)) { res in
                #expect(res.status == .ok)
            }
        }
    }

    @Test("DKELocalityBench evaluates WikiBigEdit T1, multi-token, Same-Subject Locality, held-out SHA-256 disjointness, and baselines")
    func localityBenchmarkHarnessAndComparison() async throws {
        let container = try BWSEOverlayStoreTests.asciiContainer(family: .qwen3)
        let (calib, calibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(container: container)

        let tokens = TestASCIITokenizer().encode(text: "The city of Eiffel Tower is", addSpecialTokens: false)
        let runner = PartialForwardRunner(model: await container.performEvaluating(nonSendable: ()) { c, _ in c.model })
        let rawH = try PartialForwardRunner.captureLastTokenResidual(runner: runner, tokens: tokens, layer: calib.layer)
        let cond = ConditionalIntervention(
            action: .steer(layer: calib.layer, vector: rawH, scale: 0),
            trigger: .projection(layer: calib.layer, vector: rawH, above: 1e6))

        var suite = DKELocalitySuite.defaultSmokeSuite(editCount: 2)
        suite.facts[0].targetText = "Q"
        suite.facts[0].boundaryPolicy = .exact
        suite.facts[0].expectedSubstrings = ["Q"]
        suite.maxGenerateTokens = 20
        suite.conditionalInterventions = [cond]
        let finalizedSuite = suite

        let report = try await container.performEvaluating(nonSendable: ()) { context, _ in
            try DKELocalityBench.run(
                context: context,
                calibration: calib,
                calibSHA256: calibSHA,
                suite: finalizedSuite,
                vocabOverride: BWSEOverlayStoreTests.asciiVocab())
        }

        #expect(report.heldOutSHA256VerifiedDisjoint)
        #expect(report.dke.t1Accuracy >= 0.99)
        #expect(report.dke.t1SingleTokenAccuracy >= 0.99)
        #expect(report.dke.t1MultiTokenAccuracy >= 0.99)
        #expect(report.dke.sameSubjectNegativeRetention >= 0.99)
        #expect(report.dke.unrelatedRetention >= 0.99)
        #expect(report.dke.chimericHallucinationRate == 0.0)
        #expect(report.dke.loopingRate == 0.0)
        #expect(report.dke.peakAdditionalBytes > 0)
        #expect(report.conditionalEdit != nil)
    }

    @Test("CLI validation for basalt dke edit/recompile/bench and serve --dke-overlay")
    func cliValidation() throws {
        let specs = try ServeCommand.parseDKEOverlaySpecs(["base=/tmp/a.bwse", "tenant_a=/tmp/b.bwse"])
        #expect(specs.count == 2 && specs[0].name == "base" && specs[1].name == "tenant_a")

        #expect(throws: ValidationError.self) {
            _ = try ServeCommand.parseDKEOverlaySpecs(["no_equals_sign"])
        }
        #expect(throws: ValidationError.self) {
            _ = try ServeCommand.parseDKEOverlaySpecs(["base=/tmp/a.bwse", "base=/tmp/b.bwse"])
        }
        #expect(throws: ValidationError.self) {
            _ = try ServeCommand.parseDKEOverlaySpecs(["bad/name=/tmp/a.bwse"])
        }
        let tombstoneErr = #expect(throws: (any Error).self) {
            _ = try DKECommand.Edit.parse(["--model", "m", "--calib", "c", "--overlay", "o.bwse", "--tombstone"])
        }
        #expect(String(describing: tombstoneErr).contains("--tombstone requires"))
        let validEdit = try DKECommand.Edit.parse([
            "--model", "m", "--calib", "c", "--overlay", "o.bwse",
            "--subject", "Paris", "--prompt", "Capital is", "--target", "Lyon", "--precedence", "tenant",
        ])
        #expect(validEdit.precedence == "tenant")
    }
}
