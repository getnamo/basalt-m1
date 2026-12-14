import ArgumentParser
import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("ConceptBottleneckCore value math, duplicate rejection, and strict JSON (#1195)")
struct ConceptBottleneckCoreTests {
    @Test("ConceptEntry, ConceptDictionary, and ConceptBottleneckConfig enforce bounds and reject duplicates")
    func configAndDictionaryValidation() throws {
        let e1 = ConceptEntry(conceptId: "honesty", label: "Honesty", featureIndex: 0, polarity: 1.0, weight: 1.5)
        let e2 = ConceptEntry(conceptId: "concise", label: "Conciseness", featureIndex: 3, polarity: -1.0, weight: 0.8)
        let dict = ConceptDictionary(entries: [e1, e2])
        let cfg = ConceptBottleneckConfig(
            inputDim: 64,
            saeDim: 16,
            sparsityMode: .topK(4),
            layerIndex: 2,
            dictionary: dict
        )
        try cfg.validate()
        let encoded = try ConceptMixMath.encodeJSON(cfg)
        let decoded = try ConceptMixMath.decodeStrictJSON(ConceptBottleneckConfig.self, from: encoded)
        #expect(decoded == cfg)
        #expect(try dict.indexMap()["honesty"] == e1)

        let dupId = ConceptDictionary(entries: [e1, ConceptEntry(conceptId: "honesty", label: "Dup", featureIndex: 1)])
        #expect(throws: BasaltError.self) { try dupId.validate(saeDim: 16) }

        let dupFeat = ConceptDictionary(entries: [e1, ConceptEntry(conceptId: "other", label: "DupIdx", featureIndex: 0)])
        #expect(throws: BasaltError.self) { try dupFeat.validate(saeDim: 16) }

        let badEntry = ConceptEntry(conceptId: " bad ", label: "Bad", featureIndex: 0)
        #expect(throws: BasaltError.self) { try badEntry.validate(saeDim: 16) }

        var badCfg = cfg
        badCfg.orthoWeight = -0.1
        #expect(throws: BasaltError.self) { try badCfg.validate() }
        badCfg = cfg
        badCfg.layerIndex = ConceptBottleneckConfig.maxLayerIndex + 1
        #expect(throws: BasaltError.self) { try badCfg.validate() }
    }

    @Test("ConceptDeltaParser rejects duplicates, non-finite deltas, and malformed specs without crashing")
    func deltaParserRejectsDuplicatesAndInvalidSpecs() throws {
        let parsed = try ConceptDeltaParser.parse(["honesty=1.25, concise=-0.5", "clarity=0.75"])
        #expect(parsed == [
            ConceptDelta(conceptId: "honesty", delta: 1.25),
            ConceptDelta(conceptId: "concise", delta: -0.5),
            ConceptDelta(conceptId: "clarity", delta: 0.75),
        ])
        let validated = try ConceptDeltaParser.validate(parsed)
        #expect(validated["honesty"] == 1.25 && validated["concise"] == -0.5)

        for bad in ["honesty=nan", "honesty=inf", "honesty=100.0", "a=1,a=2", "=1.0", "bad", "a=1=2"] {
            #expect(throws: BasaltError.self, "\(bad)") {
                _ = try ConceptDeltaParser.parse([bad])
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try ConceptDeltaParser.parse(["honesty=1.0", "honesty=2.0"])
        }
    }

    @Test("ConceptMixMath Span ops, strict JSON duplicate rejection, and convertToString non-conforming floats")
    func spanMathAndStrictJSON() throws {
        let a: [Float] = [1.0, 0.0, 0.0]
        let b: [Float] = [0.0, 2.0, 0.0]
        #expect(abs(try ConceptMixMath.dot(a.span, b.span)) < 1e-12)
        #expect(abs(try ConceptMixMath.norm(b.span) - 2.0) < 1e-12)
        #expect(try ConceptMixMath.meanOffDiagonalCosine([a, b]) < 1e-12)
        let mixed = try ConceptMixMath.mix(directions: [a, b], deltas: [Float(3.0), Float(2.0)].span)
        #expect(abs(mixed.norm - 5.0) < 1e-5)
        #expect(abs(mixed.unit[0] - 0.6) < 1e-5 && abs(mixed.unit[1] - 0.8) < 1e-5)

        let dupJSON = Data(#"{"conceptId":"a","conceptId":"b","delta":1.0}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try ConceptMixMath.decodeStrictJSON(ConceptDelta.self, from: dupJSON)
        }

        var report = ConceptControlReport(
            cbaePath: "/tmp/ae",
            mode: .geodesic,
            layerIndex: 0,
            appliedDeltas: [],
            modelEpoch: 1
        )
        report.mixNorm = 1.0
        report.klDivergence = .infinity
        let encoded = try ConceptMixMath.encodeJSON(report)
        let text = String(decoding: encoded, as: UTF8.self)
        #expect(text.contains("\"klDivergence\":\"inf\""))
    }
}

@Suite("ConceptBottleneckAE training, SARM seeding, CB-LLM attribution, and O_NOFOLLOW storage (#1195)")
struct ConceptBottleneckAEModuleTests {
    @Test("CB-AE training reduces MSE, preserves exact Top-K sparsity, and penalizes decoder non-orthogonality")
    func trainingMSEAndOrthogonality() throws {
        let dict = ConceptDictionary(entries: [
            ConceptEntry(conceptId: "c0", label: "Concept 0", featureIndex: 0),
            ConceptEntry(conceptId: "c1", label: "Concept 1", featureIndex: 1),
            ConceptEntry(conceptId: "c2", label: "Concept 2", featureIndex: 2),
        ])
        var cfg = ConceptBottleneckConfig(
            inputDim: 8,
            saeDim: 8,
            sparsityMode: .topK(2),
            layerIndex: 1,
            dictionary: dict
        )
        cfg.orthoWeight = 0.25
        cfg.decorrWeight = 0.05
        let samples = withRandomState(MLXRandom.RandomState(seed: 7)) {
            MLXRandom.normal([16, 8], dtype: .float32)
        }
        eval(samples)
        let (ae, losses, metrics) = try ConceptBottleneckAE.trainOnHidden(
            samples,
            config: cfg,
            iterations: 30,
            learningRate: 2e-2,
            seed: 11
        )
        #expect(losses.count == 30 && losses.allSatisfy(\.isFinite))
        #expect(losses.last! < losses.first!)
        #expect(metrics.reconstructionMSE.isFinite && metrics.meanL0 <= 2.0 + 1e-4)
        #expect(metrics.decoderOrthogonality.isFinite && metrics.latentDecorrelation.isFinite)
        #expect(!ae.training)

        let steer = try ae.steeringVector(for: ["c0": 1.5, "c1": -1.0])
        #expect(steer.norm > 0 && steer.unit.count == 8)
    }

    @Test("SARM seeding initializes CB-AE and produces sorted CB-LLM logit contributions")
    func sarmSeedingAndCBLLMContributions() throws {
        let sarmCfg = SARMConfig(inputDim: 8, saeDim: 8, sparsityMode: .topK(3))
        let head = withRandomState(MLXRandom.RandomState(seed: 19)) { SARMRewardHead(config: sarmCfg) }
        let ae = try ConceptBottleneckAE.seed(from: head, layerIndex: 2)
        #expect(ae.config.dictionary.entries.count == 8)

        let hidden = MLXArray([Float(1.0), -0.5, 0.8, 0.2, -0.4, 0.9, -0.3, 0.6])
        let readoutW = withRandomState(MLXRandom.RandomState(seed: 23)) {
            MLXRandom.normal([12, 8], dtype: .float32)
        }
        eval(readoutW)
        let impacts = try ae.conceptLogitContributions(
            hidden: hidden,
            readout: { matmul($0, readoutW.T) },
            topK: 4
        )
        #expect(!impacts.isEmpty && impacts.count <= 4)
        #expect(zip(impacts, impacts.dropFirst()).allSatisfy { $0.contributionNorm >= $1.contributionNorm })
    }

    @Test("CB-AE save/load preserves parity, 0700/0600 modes, and enforces O_NOFOLLOW, S_IFREG, and strict JSON")
    func saveLoadAndSecurityGuards() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "cbae-io-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let aeDir = root.appending(component: "ae-valid")

        let dict = ConceptDictionary(entries: [
            ConceptEntry(conceptId: "focus", label: "Focus", featureIndex: 0),
            ConceptEntry(conceptId: "warmth", label: "Warmth", featureIndex: 2),
        ])
        let cfg = ConceptBottleneckConfig(inputDim: 8, saeDim: 8, sparsityMode: .topK(2), layerIndex: 1, dictionary: dict)
        let ae = try withRandomState(MLXRandom.RandomState(seed: 5)) { try ConceptBottleneckAE(config: cfg) }
        try ae.save(to: aeDir)

        var dirStat = stat()
        #expect(Darwin.lstat(aeDir.path, &dirStat) == 0 && (dirStat.st_mode & 0o777) == 0o700)
        let cfgURL = aeDir.appending(component: "cbae_config.json")
        let wtURL = aeDir.appending(component: "cbae.safetensors")
        var fileStat = stat()
        #expect(Darwin.lstat(cfgURL.path, &fileStat) == 0 && (fileStat.st_mode & 0o777) == 0o600)
        #expect(Darwin.lstat(wtURL.path, &fileStat) == 0 && (fileStat.st_mode & 0o777) == 0o600)

        let loaded = try ConceptBottleneckAE.load(from: aeDir.path, expectedInputDim: 8)
        let probe = MLXArray([Float(0.5), -0.3, 0.9, 0.1, 0.4, -0.2, 0.7, -0.1]).reshaped([1, 8])
        let (z1, r1) = ae(probe)
        let (z2, r2) = loaded(probe)
        eval(z1, r1, z2, r2)
        let maxDiff = max(abs(r1 - r2)).item(Float.self)
        #expect(maxDiff < 1e-6)
        #expect(throws: (any Error).self) { _ = try ConceptBottleneckAE.load(from: aeDir.path, expectedInputDim: 16) }

        try verifySymlinkFifoAndDuplicateRejections(root: root, validDir: aeDir, cfgURL: cfgURL, wtURL: wtURL)
    }

    private func verifySymlinkFifoAndDuplicateRejections(
        root: URL,
        validDir: URL,
        cfgURL: URL,
        wtURL: URL
    ) throws {
        let symDir = root.appending(component: "sym-dir")
        try FileManager.default.createSymbolicLink(at: symDir, withDestinationURL: validDir)
        #expect(throws: (any Error).self) { _ = try ConceptBottleneckAE.load(from: symDir.path) }

        let symWtDir = root.appending(component: "sym-wt-dir")
        try FileManager.default.createDirectory(at: symWtDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: cfgURL, to: symWtDir.appending(component: "cbae_config.json"))
        try FileManager.default.createSymbolicLink(at: symWtDir.appending(component: "cbae.safetensors"), withDestinationURL: wtURL)
        #expect(throws: (any Error).self) { _ = try ConceptBottleneckAE.load(from: symWtDir.path) }

        let fifoDir = root.appending(component: "fifo-dir")
        try FileManager.default.createDirectory(at: fifoDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: cfgURL, to: fifoDir.appending(component: "cbae_config.json"))
        let fifoPath = fifoDir.appending(component: "cbae.safetensors").path
        #expect(Darwin.mkfifo(fifoPath, 0o600) == 0)
        #expect(throws: (any Error).self) { _ = try ConceptBottleneckAE.load(from: fifoDir.path) }

        let dupCfgDir = root.appending(component: "dup-cfg-dir")
        try FileManager.default.createDirectory(at: dupCfgDir, withIntermediateDirectories: true)
        let dupText = #"{"inputDim":8,"inputDim":8,"saeDim":8,"sparsityMode":{"topK":{"_0":2}},"layerIndex":1,"reconWeight":1,"l1Weight":0.001,"orthoWeight":0.05,"decorrWeight":0.01,"dictionary":{"entries":[]}}"#
        try Data(dupText.utf8).write(to: dupCfgDir.appending(component: "cbae_config.json"))
        try FileManager.default.copyItem(at: wtURL, to: dupCfgDir.appending(component: "cbae.safetensors"))
        #expect(throws: (any Error).self) { _ = try ConceptBottleneckAE.load(from: dupCfgDir.path) }
    }
}

@Suite("ConceptController causal intervention, exact overlay-undo, compiled trace invalidation, and TinyModel parity (#1195, #228)", .serialized)
struct ConceptControllerEngineTests {
    @Test("TinyModel(.qwen3, .gemma4, .qwen35) runs causal geodesic concept intervention and restores stock logits on undo", arguments: [TinyModel.Family.qwen3, .gemma4, .qwen35])
    func geodesicInterventionAndExactUndo(family: TinyModel.Family) async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-eng-\(family.rawValue)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(family)
        let container = try #require(await engine.container)
        let aeDir = try await buildSavedAE(container: container, directory: scratch.appending(component: "cbae"))

        let baselineCompare = try await engine.compare(CompareRequest(prompts: ["hello world"], overlays: [], maxTokens: 4))
        let stockText = baselineCompare.rows[0].baselineText

        var req = ConceptControlRequest(
            cbaePath: aeDir.path,
            deltas: [ConceptDelta(conceptId: "c0", delta: 1.5), ConceptDelta(conceptId: "c1", delta: -1.0)],
            prompt: "hello world",
            heldOut: ["hello world"],
            mode: .geodesic
        )
        req.layerIndex = 1
        req.maxKL = 50
        req.maxPerplexityRise = 50
        req.maxAntiSteeringRate = 1.0
        let report = try await engine.runConceptControl(req)
        let overlay = try #require(report.overlay)
        #expect(!report.cleared && report.gateReport?.passed == true)
        #expect(report.antiSteeringCheck?.passed == true)
        #expect((report.klDivergence ?? 0) > 0)
        #expect(!report.activeConceptsAfter.isEmpty)

        let steeredCompare = try await engine.compare(CompareRequest(prompts: ["hello world"], overlays: [overlay.id], maxTokens: 4))
        #expect(steeredCompare.rows[0].klDivergence > 0)

        var clearReq = ConceptControlRequest(cbaePath: aeDir.path, mode: .geodesic)
        clearReq.clearOverlayId = overlay.id
        let cleared = try await engine.runConceptControl(clearReq)
        #expect(cleared.cleared && cleared.overlay == nil)
        #expect(await engine.overlays().isEmpty)

        let afterUndoCompare = try await engine.compare(CompareRequest(prompts: ["hello world"], overlays: [], maxTokens: 4))
        #expect(afterUndoCompare.rows[0].overlayText == stockText)
        #expect(afterUndoCompare.rows[0].klDivergence < 1e-6)
    }

    @Test("Rank-1 concept overlay changes live model logits, invalidates compiled traces, and undo restores bit-exact stock baseline (#228, DJ-13)")
    func rankOneOverlayAndExactTraceInvalidation() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-r1-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let aeDir = try await buildSavedAE(container: container, directory: scratch.appending(component: "cbae"))
        let stockLogits = try await sampleStockLogits(container: container)

        var req = ConceptControlRequest(
            cbaePath: aeDir.path,
            deltas: [ConceptDelta(conceptId: "c0", delta: 2.0)],
            prompt: "alpha beta",
            heldOut: ["alpha beta"],
            mode: .rankOne
        )
        req.layerIndex = 1
        req.maxKL = 50
        req.maxPerplexityRise = 50
        let report = try await engine.runConceptControl(req)
        let overlay = try #require(report.overlay)
        let steeredLogits = try await sampleStockLogits(container: container)
        #expect(steeredLogits != stockLogits)

        try await engine.undoConceptOverlay(overlay.id)
        let restoredLogits = try await sampleStockLogits(container: container)
        #expect(restoredLogits == stockLogits)
        #expect(await engine.overlays().isEmpty)
    }

    @Test("Quality gate refusal rolls back overlay cleanly with zero lingering overlays")
    func gateFailureRollsBackOverlay() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-gate-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let aeDir = try await buildSavedAE(container: container, directory: scratch.appending(component: "cbae"))

        var strictReq = ConceptControlRequest(
            cbaePath: aeDir.path,
            deltas: [ConceptDelta(conceptId: "c0", delta: 3.0)],
            prompt: "hello world",
            heldOut: ["hello world"],
            mode: .geodesic
        )
        strictReq.layerIndex = 1
        strictReq.maxKL = 0.0
        strictReq.maxPerplexityRise = 0.0
        let rejected = try await engine.runConceptControl(strictReq)
        #expect(rejected.overlay == nil)
        #expect(rejected.gateReport?.passed == false)
        #expect(await engine.overlays().isEmpty)
    }

    @Test("Whitespace prompt falls back to default heldOut and rank-1 positive probes without crashing")
    func whitespacePromptFallsBackToDefaultHeldOut() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-ws-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let aeDir = try await buildSavedAE(container: container, directory: scratch.appending(component: "cbae"))

        for mode in [ConceptControlMode.geodesic, .rankOne] {
            var req = ConceptControlRequest(
                cbaePath: aeDir.path,
                deltas: [ConceptDelta(conceptId: "c0", delta: 1.5)],
                prompt: "   ",
                heldOut: [],
                mode: mode
            )
            req.layerIndex = 1
            req.maxKL = 50
            req.maxPerplexityRise = 50
            let report = try await engine.runConceptControl(req)
            let overlay = try #require(report.overlay)
            #expect(report.gateReport?.passed == true)
            #expect(!(report.gateReport?.checks.isEmpty ?? true))
            if mode == .geodesic {
                #expect(report.gateReport?.compare?.rows.count == 1)
            }
            #expect(report.antiSteeringCheck == nil)
            #expect(report.activeConceptsBefore.isEmpty && report.activeConceptsAfter.isEmpty)
            #expect(report.klDivergence == nil && report.baselineTopTokenId == nil && report.steeredTopTokenId == nil)
            try await engine.undoConceptOverlay(overlay.id)
        }
        #expect(await engine.overlays().isEmpty)
    }

    private func buildSavedAE(container: ModelContainer, directory: URL) async throws -> URL {
        let hiddenDim = try await container.perform { ctx in
            try ForwardHiddenExtractor.validateSupport(model: ctx.model, prefix: "test").hiddenDim
        }
        let entries = (0 ..< 8).map {
            ConceptEntry(conceptId: "c\($0)", label: "Concept \($0)", featureIndex: $0)
        }
        let dict = ConceptDictionary(entries: entries)
        let cfg = ConceptBottleneckConfig(inputDim: hiddenDim, saeDim: 8, sparsityMode: .topK(2), layerIndex: 1, dictionary: dict)
        let ae = try withRandomState(MLXRandom.RandomState(seed: 31)) { try ConceptBottleneckAE(config: cfg) }
        ae.sae.encoder.update(parameters: ModuleParameters.unflattened(["bias": MLXArray.ones([8], dtype: .float32)]))
        eval(ae)
        try ae.save(to: directory)
        return directory
    }

    private func sampleStockLogits(container: ModelContainer) async throws -> [Float] {
        try await container.perform { ctx in
            let logits = MLXInferenceEngine.forward(ctx, probe: nil, [1, 2, 3], cache: try ctx.model.newCache(parameters: nil))
            let flat = logits[0, 2].asType(.float32)
            eval(flat)
            return flat.asArray(Float.self)
        }
    }
}

@Suite("ConceptController CLI, REST, MCP, admin auth, HITL, and containment (#1195)", .serialized)
struct ConceptControllerSurfaceTests {
    @Test("XrayCommand.ConceptCtrl parses repeatable --set, mode, clear-overlay, and rejects duplicate keys")
    func cliParsingAndConflictMatrix() throws {
        let cmd = try XrayCommand.ConceptCtrl.parse([
            "org/model", "--cbae", "/tmp/cbae", "--set", "honesty=1.2", "--set", "concise=-0.5",
            "--prompt", "hello", "--mode", "rank_one", "--max-kl", "0.25", "--json",
        ])
        let req = try cmd.buildRequest()
        #expect(req.deltas.count == 2 && req.mode == .rankOne && req.maxKL == 0.25 && cmd.json)

        let clearCmd = try XrayCommand.ConceptCtrl.parse([
            "org/model", "--cbae", "/tmp/cbae", "--clear-overlay", "7",
        ])
        let clearReq = try clearCmd.buildRequest()
        #expect(clearReq.clearOverlayId == OverlayID(rawValue: 7) && clearReq.deltas.isEmpty)

        for badArgs in [
            ["org/model", "--cbae", "/tmp/cbae", "--set", "a=1", "--set", "a=2"],
            ["org/model", "--cbae", "/tmp/cbae", "--set", "a=1", "--mode", "invalid"],
            ["org/model", "--cbae", "/tmp/cbae"],
            ["org/model", "--cbae", "/tmp/cbae", "--set", "a=1", "--clear-overlay", "1"],
        ] {
            #expect(throws: (any Error).self, "\(badArgs)") {
                let parsed = try XrayCommand.ConceptCtrl.parse(badArgs)
                _ = try parsed.buildRequest()
            }
        }
    }

    @Test("REST /v1/xray/concept-controller enforces research-tools, admin-only auth, containment, and duplicate JSON rejection")
    func restSecurityAndContainment() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-rest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let allowedRoot = scratch.appending(component: "allowed")
        let outsideRoot = scratch.appending(component: "outside")
        let insideAE = allowedRoot.appending(component: "ae1")
        let outsideAE = outsideRoot.appending(component: "ae2")
        let symAE = allowedRoot.appending(component: "sym-ae")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let hiddenDim = try await container.perform { try ForwardHiddenExtractor.validateSupport(model: $0.model, prefix: "test").hiddenDim }
        let cfg = ConceptBottleneckConfig(
            inputDim: hiddenDim,
            saeDim: 8,
            sparsityMode: .topK(2),
            layerIndex: 1,
            dictionary: ConceptDictionary(entries: [ConceptEntry(conceptId: "c0", label: "C0", featureIndex: 0)])
        )
        let ae = try ConceptBottleneckAE(config: cfg)
        try ae.save(to: insideAE)
        try ae.save(to: outsideAE)
        try FileManager.default.createSymbolicLink(at: symAE, withDestinationURL: outsideAE)

        let orchestrator = ModelOrchestratorActor(engine: engine)
        let authConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-secret", id: "tenant")])
        )
        let authApp = Application(router: RESTServer(orchestrator: orchestrator, config: authConfig).withResearchTools(true).makeRouter())
        var okReq = ConceptControlRequest(cbaePath: insideAE.path, deltas: [ConceptDelta(conceptId: "c0", delta: 0.5)], prompt: "hi", heldOut: ["hi"])
        okReq.maxKL = 50
        okReq.maxPerplexityRise = 50
        let okBody = try ConceptMixMath.encodeJSON(okReq)

        try await authApp.test(.router) { client in
            for path in ["/v1/xray/concept-controller", "/api/v1/xray/concept-controller"] {
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json", .authorization: "Bearer tenant-secret"], body: ByteBuffer(bytes: okBody)) {
                    #expect($0.status == .forbidden)
                }
            }
        }

        try await verifyControllerRoutes(orchestrator: orchestrator, allowedRoot: allowedRoot, insideAE: insideAE, outsideAE: outsideAE, symAE: symAE, okBody: okBody)
    }

    private func verifyControllerRoutes(
        orchestrator: any ModelOrchestrating,
        allowedRoot: URL,
        insideAE: URL,
        outsideAE: URL,
        symAE: URL,
        okBody: Data
    ) async throws {
        let disabledRouter = Router()
        XrayController(orchestrator: orchestrator, researchTools: false, allowedHeadRoots: [allowedRoot]).addConceptCtrlRoutes(to: disabledRouter.group("/v1"))
        try await Application(router: disabledRouter).test(.router) { client in
            try await client.execute(uri: "/v1/xray/concept-controller", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)) {
                #expect($0.status == .forbidden)
            }
        }

        let router = Router()
        XrayController(orchestrator: orchestrator, researchTools: true, allowedHeadRoots: [allowedRoot]).addConceptCtrlRoutes(to: router.group("/v1"))
        let outsideBody = try ConceptMixMath.encodeJSON(ConceptControlRequest(cbaePath: outsideAE.path, deltas: [ConceptDelta(conceptId: "c0", delta: 0.5)]))
        let symBody = try ConceptMixMath.encodeJSON(ConceptControlRequest(cbaePath: symAE.path, deltas: [ConceptDelta(conceptId: "c0", delta: 0.5)]))
        let dupJSON = Data(#"{"cbaePath":"\#(insideAE.path)","cbaePath":"\#(insideAE.path)","deltas":[{"conceptId":"c0","delta":0.5}]}"#.utf8)

        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/xray/concept-controller", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: outsideBody)) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/xray/concept-controller", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: symBody)) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/xray/concept-controller", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: dupJSON)) { #expect($0.status == .badRequest) }
            try await client.execute(uri: "/v1/xray/concept-controller", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: okBody)) { #expect($0.status == .ok) }
        }
    }

    @Test("MCP concept_control enforces research-tools, HITL governance, and root containment")
    func mcpToolAndHITLGovernance() async throws {
        #expect(HITLToolPolicy.defaultMutatingTools.contains("concept_control"))
        #expect(MCPToolFilter.Group.surgery.tools.contains("concept_control"))

        let scratch = FileManager.default.temporaryDirectory.appending(path: "cbae-mcp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let aeDir = scratch.appending(component: "ae")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let hiddenDim = try await container.perform { try ForwardHiddenExtractor.validateSupport(model: $0.model, prefix: "test").hiddenDim }
        let cfg = ConceptBottleneckConfig(
            inputDim: hiddenDim,
            saeDim: 8,
            sparsityMode: .topK(2),
            layerIndex: 1,
            dictionary: ConceptDictionary(entries: [ConceptEntry(conceptId: "c0", label: "C0", featureIndex: 0)])
        )
        try ConceptBottleneckAE(config: cfg).save(to: aeDir)

        let approvals = HITLApprovalActor()
        let capturer = OutputCapturer()
        let mcp = MCPServer(
            orchestrator: ModelOrchestratorActor(engine: engine),
            harnessRoots: [scratch],
            writer: { capturer.capture($0) }
        )
            .withResearchTools(true)
            .withHITLApprovals(approvals)

        let callLine = #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"concept_control","arguments":{"cbaePath":"\#(aeDir.path)","deltas":[{"conceptId":"c0","delta":0.5}],"heldOut":["hi"],"maxKL":50,"maxPerplexityRise":50}}}"#
        let callTask = Task { await mcp.dispatch(callLine) }
        var pending = await approvals.pendingRequests()
        while pending.isEmpty {
            await Task.yield()
            pending = await approvals.pendingRequests()
        }
        let reqID = try #require(pending.first?.id)
        _ = try await approvals.decide(id: reqID, approved: false, reviewer: "sec", reason: "blocked", now: 1)
        await callTask.value
        #expect(capturer.lines.count == 1 && capturer.lines[0].contains("denied by HITL governance"))

        let result = try await mcp.conceptControl([
            "cbaePath": aeDir.path,
            "deltas": [["conceptId": "c0", "delta": 0.5]],
            "heldOut": ["hi"],
            "maxKL": 50.0,
            "maxPerplexityRise": 50.0,
        ], allowedRoots: [scratch])
        let text = result.text
        #expect(text.contains("\"mixNorm\""))

        await #expect(throws: MCPFailure.self) {
            _ = try await mcp.conceptControl(["cbaePath": aeDir.path, "deltas": [["conceptId": "c0", "delta": 0.5]]], allowedRoots: [])
        }
    }
}
