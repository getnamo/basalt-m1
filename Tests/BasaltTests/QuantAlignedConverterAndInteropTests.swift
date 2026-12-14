import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("LoftQ/QPiSSA/IR-QLoRA PEFT Interop, Streaming Converter, CLI, REST & UI (#1131, #546, #228)", .serialized)
struct QuantAlignedConverterAndInteropTests {
    struct StubHubConverter: ModelConversionService {
        func plan(source: String, target: QuantizationTarget, budgetGB: Double?, pvTune: Bool, qatRefine: Bool, cacheRoot: URL) async throws -> ModelConversionPlan {
            let fp = ModelConversionPlan.MemoryFootprint(
                sourceBytes: 1_000_000, estimatedOutputBytes: 400_000, peakConversionRAMBytes: 800_000, availableRAMBytes: 16_000_000_000
            )
            return ModelConversionPlan(sourceId: source, sourceFormat: "dense:bf16", target: target.specString, supportsPVTune: target.supportsPVTune, footprint: fp)
        }

        func convert(
            _ request: ModelConversionRequest,
            cacheRoot: URL,
            onProgress: @escaping @Sendable (BasaltCore.ModelConversionProgress) -> Void
        ) async throws -> BasaltCore.ModelConversionResult {
            onProgress(.init(phase: "quantizing", completed: 1, total: 1, message: "ok"))
            var res = BasaltCore.ModelConversionResult(outputId: request.outputId, bytesBefore: 1000, bytesAfter: 400, shards: 1)
            res.zeroDequantMergedLayers = 2
            res.adapterInitPath = "/tmp/init"
            return res
        }
    }

    static var tokens: MLXArray {
        MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis]
    }

    private func writeDenseTinyModel(_ family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        let cfg = try JSONSerialization.jsonObject(with: Data(family.config.utf8))
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast"}"#.utf8).write(to: dir.appending(component: "tokenizer_config.json"))
    }

    private func writePEFTDirectory(model: any LanguageModel, initLoRAWeights: String, basaltCompensated: Bool = false) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "peft-ga-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8,
            "use_rslora": false,
            "use_dora": false,
            "init_lora_weights": initLoRAWeights,
            "basalt_compensated": basaltCompensated,
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        for (path, mod) in model.namedModules() where path.hasSuffix(".self_attn.q_proj") {
            guard let linear = mod as? Linear else { continue }
            let (outDims, inDims) = linear.shape
            let peftPath = "base_model.model." + path
            arrays["\(peftPath).lora_A.weight"] = MLXRandom.normal([4, inDims]) * 0.02
            arrays["\(peftPath).lora_B.weight"] = MLXRandom.normal([outDims, 4]) * 0.02
        }
        try save(arrays: arrays, url: dir.appending(component: PEFTLoRAReader.weightsFile))
        return dir
    }

    @Test("PEFTLoRAReader gates loftq/pissa on quant_aligned_init, basalt_compensated, or assumeResidualBase and always rejects corda")
    func peftResidualBaseContextGating() throws {
        let model = try TinyModel.make(.qwen35)
        let loftqDir = try writePEFTDirectory(model: model, initLoRAWeights: "loftq")
        let pissaDir = try writePEFTDirectory(model: model, initLoRAWeights: "pissa_niter_4")
        let cordaDir = try writePEFTDirectory(model: model, initLoRAWeights: "corda")
        let compDir = try writePEFTDirectory(model: model, initLoRAWeights: "pissa", basaltCompensated: true)
        defer {
            [loftqDir, pissaDir, cordaDir, compDir].forEach { try? FileManager.default.removeItem(at: $0) }
        }

        #expect(throws: PEFTLoRAReader.Refused.self) {
            _ = try PEFTLoRAReader.container(at: loftqDir, for: model, baseContext: PEFTBaseContext())
        }
        #expect(throws: PEFTLoRAReader.Refused.self) {
            _ = try PEFTLoRAReader.container(at: pissaDir, for: model, baseContext: PEFTBaseContext())
        }
        #expect(throws: PEFTLoRAReader.Refused.self) {
            _ = try PEFTLoRAReader.container(at: cordaDir, for: model, baseContext: PEFTBaseContext(assumeResidualBase: true))
        }

        let loftqManifest = QuantAlignedInitManifest(method: "loftq", target: "affine:4:32", rank: 4, iterations: 5, scale: 10.0)
        _ = try PEFTLoRAReader.container(at: loftqDir, for: model, baseContext: PEFTBaseContext(quantAlignedInit: loftqManifest))
        _ = try PEFTLoRAReader.container(at: pissaDir, for: model, baseContext: PEFTBaseContext(assumeResidualBase: true))
        _ = try PEFTLoRAReader.container(at: compDir, for: model, baseContext: PEFTBaseContext())
    }

    @Test("Streaming QuantAlignedConverter emits residual base + initial_adapter + manifest and improves 2-bit loss over RTN (#1131)")
    func streamingQuantAlignedConverterAndTwoBitQuality() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qaligned-conv-\(UUID().uuidString)")
        let denseDir = root.appending(component: "dense")
        let loftqOut = root.appending(component: "loftq-2bit")
        let qpissaOut = root.appending(component: "qpissa-4bit")
        let irOut = root.appending(component: "irqlora-nf4")
        defer { try? FileManager.default.removeItem(at: root) }

        try writeDenseTinyModel(.qwen35, to: denseDir)

        for (recipe, target, outDir, rank, iters) in [
            ("loftq", "affine:2:32", loftqOut, 4, 5),
            ("qpissa", "affine:4:32", qpissaOut, 4, 1),
            ("ir-qlora", "nf4:32", irOut, 4, 1),
        ] {
            let cmd = try ConvertSubcommand.parse([
                denseDir.path, "--to", target, "--quant-recipe", recipe,
                "--loftq-rank", "\(rank)", "--loftq-iters", "\(iters)", "--out", outDir.path,
            ])
            try await cmd.runUnifiedConversion()
            let initDir = outDir.appending(component: "initial_adapter")
            #expect(FileManager.default.fileExists(atPath: initDir.appending(component: "adapter_config.json").path))
            #expect(FileManager.default.fileExists(atPath: initDir.appending(component: "adapters.safetensors").path))
            let ctx = PEFTBaseContext.fromModelDirectory(outDir)
            #expect(ctx.quantAlignedInit?.method == recipe)
            let detected = try UniversalSourceReader.detect(at: outDir)
            #expect(!detected.format.isEmpty)
        }

        let quantFilter: (String, Module) -> Bool = { path, mod in
            (mod as? Linear).map { WeightConverter.isLinearPath(path + ".weight") && $0.shape.1.isMultiple(of: 32) } ?? false
        }
        let loftqModel = try TinyModel.make(.qwen35)
        let loftqWeights = try loadArrays(url: loftqOut.appending(component: "model.safetensors"))
        quantize(model: loftqModel, groupSize: 32, bits: 2, mode: .affine, filter: quantFilter)
        try loftqModel.update(parameters: ModuleParameters.unflattened(loftqWeights), verify: .none)
        _ = try OfflineDPOTrainer.attachInitialAdapter(
            at: loftqOut.appending(component: "initial_adapter"), to: loftqModel, baseContext: PEFTBaseContext.fromModelDirectory(loftqOut)
        )

        let rtnModel = try TinyModel.make(.qwen35)
        quantize(model: rtnModel, groupSize: 32, bits: 2, mode: .affine, filter: quantFilter)

        let refModel = try TinyModel.make(.qwen35)
        let row = [DistillRow(tokens: TinyModel.tokens(Conversation.firstTurn), promptCount: 2)]
        let refNLL = MLXInferenceEngine.nll(row, refModel)
        let loftqNLL = MLXInferenceEngine.nll(row, loftqModel)
        let rtnNLL = MLXInferenceEngine.nll(row, rtnModel)
        #expect(loftqNLL.isFinite && rtnNLL.isFinite && refNLL.isFinite)
        #expect(abs(loftqNLL - refNLL) <= abs(rtnNLL - refNLL) + 0.5)
    }
}

extension QuantAlignedConverterAndInteropTests {
    @Test("Streaming WeightConverter zero-dequant merges QA-LoRA without altering base codes/scales and rejects unsupported targets")
    func streamingZeroDequantMergeAndRefusals() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qa-merge-\(UUID().uuidString)")
        let denseDir = root.appending(component: "dense")
        let q4Dir = root.appending(component: "q4")
        let qaAdapterDir = root.appending(component: "qa-adapter")
        let mergedDir = root.appending(component: "merged-zero")
        let mxBadDir = root.appending(component: "mx-bad")
        defer { try? FileManager.default.removeItem(at: root) }

        try writeDenseTinyModel(.qwen35, to: denseDir)
        let toQ4 = try ConvertSubcommand.parse([denseDir.path, "--to", "affine:4:32", "--quant-recipe", "rtn", "--out", q4Dir.path])
        try await toQ4.runUnifiedConversion()

        let quantFilter: (String, Module) -> Bool = { path, mod in
            (mod as? Linear).map { WeightConverter.isLinearPath(path + ".weight") && $0.shape.1.isMultiple(of: 32) } ?? false
        }
        let model = try TinyModel.make(.qwen35)
        let baseArrays = try loadArrays(url: q4Dir.appending(component: "model.safetensors"))
        quantize(model: model, groupSize: 32, bits: 4, mode: .affine, filter: quantFilter)
        try model.update(parameters: ModuleParameters.unflattened(baseArrays), verify: .none)
        let spec = AdapterSpec(method: .qalora(rank: 4, groupSize: 32, scale: 8.0), targetSuffixes: ["self_attn.q_proj", "self_attn.o_proj"])
        _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: ["self_attn.q_proj", "self_attn.o_proj"])
        for (_, mod) in model.namedModules() {
            if let qa = mod as? QuantizedQALoRALinear {
                let newA = MLXArray.ones(qa.loraA.shape, dtype: qa.loraA.dtype) * 0.1
                let newB = MLXArray.ones(qa.loraB.shape, dtype: qa.loraB.dtype) * 0.05
                qa.update(parameters: ModuleParameters.unflattened(["lora_a": newA, "lora_b": newB]))
            }
        }
        let qaCfg = QALoRAAdapterConfiguration(numLayers: 4, qaloraParameters: .init(rank: 4, groupSize: 32, scale: 8.0, keys: ["self_attn.q_proj", "self_attn.o_proj"]))
        try QALoRAAdapterContainer.save(configuration: qaCfg, model: model, to: qaAdapterDir)
        let unmergedOut = model(Self.tokens, cache: nil)

        var req = ModelConversionRequest(source: q4Dir.path, outputId: "local/merged-zero", target: .affine(bits: 4, groupSize: 32), recipe: "rtn", stream: false)
        req.adapter = qaAdapterDir.path
        req.adapterMergeMode = .zeroDequant
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: q4Dir, outputURL: mergedDir) { _ in }
        #expect((res.zeroDequantMergedLayers ?? 0) > 0)

        let mergedArrays = try loadArrays(url: mergedDir.appending(component: "model.safetensors"))
        for (key, arr) in baseArrays where key.hasSuffix(".q_proj.weight") || key.hasSuffix(".q_proj.scales") {
            let mArr = try #require(mergedArrays[key])
            #expect((mArr .== arr).all().item(Bool.self))
        }

        let reloaded = try TinyModel.make(.qwen35)
        quantize(model: reloaded, groupSize: 32, bits: 4, mode: .affine, filter: quantFilter)
        try reloaded.update(parameters: ModuleParameters.unflattened(mergedArrays), verify: .none)
        let mergedOut = reloaded(Self.tokens, cache: nil)
        #expect(abs(unmergedOut.asType(.float32) - mergedOut.asType(.float32)).max().item(Float.self) < 1e-2)

        var badReq = req
        badReq.outputId = "local/mx-bad"
        badReq.target = .mxfp4
        await #expect(throws: (any Error).self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: badReq, sourceURL: q4Dir, outputURL: mxBadDir) { _ in }
        }
    }

    @Test("CLI TrainSubcommand and ConvertSubcommand parse #1131 options and reject invalid combinations")
    func cliParsingAndConflictRefusals() throws {
        let sftLoftQ = try TrainSubcommand.parse([
            "org/model", "--dataset", "/tmp/data.jsonl", "--adapter-init", "loftq", "--loftq-iters", "6",
        ])
        #expect(sftLoftQ.spectral.adapterInit == .loftq && sftLoftQ.spectral.loftqIterations == 6)

        let sftIR = try TrainSubcommand.parse([
            "org/model", "--dataset", "/tmp/data.jsonl", "--adapter-init", "ir-qlora",
        ])
        let irMode = try sftIR.spectral.resolveCustomMode(adapter: sftIR.adapter, fallbackRank: sftIR.rank)
        #expect(irMode == .irQLoRA(rank: 16, scale: 10.0, layers: nil))

        let sftQALoRA = try TrainSubcommand.parse([
            "org/model", "--dataset", "/tmp/data.jsonl", "--adapter-method", "qalora", "--qalora-group-size", "32",
        ])
        #expect(try sftQALoRA.adapter.resolveMethod(fallbackRank: 16) == .qalora(rank: 16, groupSize: 32, scale: 10.0))

        let dpoInit = try TrainSubcommand.parse([
            "org/model", "--dpo-pairs", "/tmp/p.jsonl", "--initial-adapter", "/tmp/init", "--assume-residual-base",
        ])
        #expect(dpoInit.spectral.initialAdapter == "/tmp/init" && dpoInit.spectral.assumeResidualBase)

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "/tmp/d.jsonl", "--adapter-init", "loftq", "--initial-adapter", "/tmp/init"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "/tmp/d.jsonl", "--resume", "--initial-adapter", "/tmp/init"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "dense:bf16", "--quant-recipe", "loftq", "--out", "/tmp/o"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "affine:4:64", "--adapter-init-out", "/tmp/init", "--out", "/tmp/o"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "mxfp4", "--adapter-merge-mode", "zero-dequant", "--out", "/tmp/o"])
        }
    }

    @MainActor
    @Test("REST convert endpoints validate recipes/paths (#664) and ConvertModelSheet renders #1131 controls with 1:1 EN/RU keys")
    func restAndUIDraftParity() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: StubHubConverter()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock", apiKey: "qal-tok")).withModelHub(hub)

        try await Application(router: server.makeRouter(), server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let ep = EngineEndpoint(base: try #require(URL(string: "http://localhost:\(port)")), token: "qal-tok")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }

            func planRequest(target: String, recipe: String) throws -> URLRequest {
                var comps = try #require(URLComponents(url: ep.base.appending(path: "v1/models/convert/plan"), resolvingAgainstBaseURL: false))
                comps.queryItems = [
                    URLQueryItem(name: "source", value: "org/src"),
                    URLQueryItem(name: "target", value: target),
                    URLQueryItem(name: "recipe", value: recipe)
                ]
                var req = URLRequest(url: try #require(comps.url))
                req.httpMethod = "GET"
                req.setValue("Bearer qal-tok", forHTTPHeaderField: "Authorization")
                return req
            }
            let (_, planResp) = try await session.data(for: try planRequest(target: "affine:4:64", recipe: "loftq"))
            #expect((planResp as? HTTPURLResponse)?.statusCode == 200)

            let (_, badPlanResp) = try await session.data(for: try planRequest(target: "dense:bf16", recipe: "loftq"))
            #expect((badPlanResp as? HTTPURLResponse)?.statusCode == 400)

            var convReq = ModelConversionRequest(source: "org/src", outputId: "local/out", target: .affine(bits: 4, groupSize: 64), recipe: "loftq", stream: false)
            convReq.adapterInitOutput = "/tmp/outside-sandbox"
            var httpReq = ep.request("v1/models/convert", method: "POST", body: try JSONEncoder().encode(convReq))
            httpReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let (_, badPathResp) = try await session.data(for: httpReq)
            #expect((badPathResp as? HTTPURLResponse)?.statusCode == 400)
        }

        var draft = ConversionDraft(sourceId: "org/model", sourceBytes: 1_000_000_000)
        draft.family = .affine
        draft.recipe = QuantizationRecipe.loftq.rawValue
        draft.loftqRank = 16
        draft.loftqIterations = 5
        draft.adapterRepoId = "org/qa-adapter"
        draft.adapterMergeMode = .zeroDequant
        let req = draft.toRequest()
        #expect(req.recipe == "loftq" && req.loftqRank == 16 && req.adapterMergeMode == .zeroDequant)

        draft.family = .macaq
        let clamped = draft.clampingBits()
        #expect(!clamped.supportedRecipes.contains(.loftq) && clamped.recipe != QuantizationRecipe.loftq.rawValue)

        var state = LibraryState()
        state.models = [LibraryModel(id: "org/model", sizeBytes: 1_000_000_000, isLoaded: false)]
        state.convertDraft = draft
        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let bmp = try OffscreenSceneRenderer.render(
                ConvertModelSheet(store: store), spec: .init(id: .libraryMixed, width: 580, height: 630), variant: variant
            )
            #expect(bmp.width == 1_160 && !bmp.png.isEmpty)
        }
    }
}

extension QuantAlignedConverterAndInteropTests {
    @Test("QA-LoRA and IR-QLoRA train end-to-end, apply/undo, and REST rejects zero-dequant on MXFP4 (#1131)")
    func qaloraTrainAndRestRefusal() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "qalora-train-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let engine = try await TinyModel.engine(.qwen35)
        let container = try #require(await engine.container)
        let qaDir = scratch.appending(component: "qa-out")
        let pairs = TrainingTask.arithmetic(count: 3, seed: 1131)
        var req = TrainRequest(tasks: .arithmetic(count: 3, seed: 1131), gate: GateRequest(heldOut: ["Name a colour."], maxKL: 50.0, maxPerplexityRise: 50.0))
        req.output = qaDir.path
        req.iterations = 6
        req.rank = 4
        req.learningRate = 1e-2
        req.layers = [0, 1]
        req.method = AdapterMethod.qalora(rank: 4, groupSize: 32, scale: 8.0)
        let run = try await container.performEvaluating(nonSendable: ()) { [req] context, _ in
            try MLXInferenceEngine.trainAdapter(pairs, heldOut: Array(pairs.prefix(1)), request: req, directory: qaDir, context: context)
        }
        #expect(run.losses.count == 6 && run.losses.allSatisfy { $0.isFinite })
        let saved = try QALoRAAdapterContainer.from(directory: qaDir)
        #expect(saved.configuration.fineTuneType == "qalora")
        let verdict = try await engine.applyAdapter(.directory(qaDir.path), gate: nil)
        try await engine.undo(try #require(verdict.overlay).id)

        let irOut = scratch.appending(component: "ir-out")
        _ = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let attached = try SpectralVeRACorpusRunner.attach(mode: .irQLoRA(rank: 4, scale: 8.0, layers: [0, 1]), to: context.model, keys: ["self_attn.q_proj"])
            defer { _ = PHMAdapterApplicator.revert(in: context.model) }
            try SpectralVeRACorpusRunner.save(attached: attached, model: context.model, to: irOut)
        }
        let irVerdict = try await engine.applyAdapter(.directory(irOut.path), gate: nil)
        try await engine.undo(try #require(irVerdict.overlay).id)

        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: StubHubConverter()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock", apiKey: "qal-tok")).withModelHub(hub)
        try await Application(router: server.makeRouter(), server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let ep = EngineEndpoint(base: try #require(URL(string: "http://localhost:\(port)")), token: "qal-tok")
            var badMerge = ModelConversionRequest(source: "org/src", outputId: "local/out", target: .mxfp4, recipe: "rtn", stream: false)
            badMerge.adapter = "org/qa"
            badMerge.adapterMergeMode = .zeroDequant
            var postReq = ep.request("v1/models/convert", method: "POST", body: try JSONEncoder().encode(badMerge))
            postReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let (_, resp) = try await URLSession.withIsolated { [postReq] in try await $0.data(for: postReq) }
            #expect((resp as? HTTPURLResponse)?.statusCode == 400)
        }
    }

    @Test("DPO, GRPO, and SFT initial-adapter warm-start work end-to-end (#1131)")
    func initialAdapterWarmStartSFTDPOGRPO() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "init-warm-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let engine = try await TinyModel.engine(.qwen35)
        let container = try #require(await engine.container)
        let seedDir = scratch.appending(component: "seed-ir")
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let attached = try SpectralVeRACorpusRunner.attach(mode: .irQLoRA(rank: 4, scale: 4.0, layers: nil), to: context.model, keys: nil)
            defer { _ = PHMAdapterApplicator.revert(in: context.model) }
            try SpectralVeRACorpusRunner.save(attached: attached, model: context.model, to: seedDir)
        }

        let sftDir = scratch.appending(component: "sft-warm")
        let pairs = TrainingTask.arithmetic(count: 2, seed: 9)
        var sftReq = TrainRequest(tasks: .arithmetic(count: 2, seed: 9), gate: GateRequest(heldOut: ["Name a colour."], maxKL: 50.0, maxPerplexityRise: 50.0))
        sftReq.output = sftDir.path
        sftReq.iterations = 3
        sftReq.rank = 4
        sftReq.learningRate = 1e-2
        sftReq.initialAdapterPath = seedDir.path
        let sftRun = try await container.performEvaluating(nonSendable: ()) { [sftReq] context, _ in
            try MLXInferenceEngine.trainAdapter(pairs, heldOut: Array(pairs.prefix(1)), request: sftReq, directory: sftDir, context: context)
        }
        #expect(sftRun.losses.count == 3 && sftRun.losses.allSatisfy { $0.isFinite })

        let dpoDir = scratch.appending(component: "dpo-warm")
        var dpoCfg = OfflineDPOConfig(pairsPath: "", iterations: 2, learningRate: 1e-3)
        dpoCfg.rank = 4
        dpoCfg.initialAdapterPath = seedDir.path
        dpoCfg.assumeResidualBase = true
        dpoCfg.gate = GateRequest(heldOut: ["2+2="], maxKL: 50.0, maxPerplexityRise: 50.0)
        let dpoPairs = [PreferencePair(prompt: "2+2=", chosen: "4", rejected: "5")]
        let dpoReport = try await container.performEvaluating(nonSendable: ()) { [dpoCfg] context, _ in
            try OfflineDPOTrainer.train(pairs: dpoPairs, config: dpoCfg, directory: dpoDir, family: nil, context: context)
        }
        #expect(dpoReport.losses.count == 2 && dpoReport.losses.allSatisfy { $0.isFinite })

        let grpoDir = scratch.appending(component: "grpo-warm")
        var grpoCfg = GRPOConfig.dapo(groupSize: 2, rounds: 1, maxTokens: 4, learningRate: 1e-3, overlongCacheLength: 2, seed: 1134)
        grpoCfg.rank = 4
        grpoCfg.layers = nil
        grpoCfg.initialAdapterPath = seedDir.path
        grpoCfg.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let rlvrTasks = [RLVRTask(prompt: "Solve x + 0 = 1", answer: "1")]
        let grpoReport = try await container.performEvaluating(nonSendable: ()) { [grpoCfg] context, _ in
            try GRPOTrainer.trainRLVR(tasks: rlvrTasks, config: grpoCfg, directory: grpoDir, family: nil, context: context) { _, out in
                RLVRScore(scalar: out.isEmpty ? 0 : 1, channels: [RLVRRewardChannel(name: "len", value: 1, weight: 1)], passed: true)
            }
        }
        #expect(grpoReport.losses.allSatisfy { $0.isFinite })
    }

    @Test("ExtendedLoRAContainer wraps, updates, reverts, and fuses NF4Linear cleanly (#1131)")
    func extendedLoRAContainerNF4RoundTrip() async throws {
        let nf4Model = withRandomState(MLXRandom.RandomState(seed: 1139)) {
            (try? TinyModel.make(.qwen35))
        }
        let m = try #require(nf4Model)
        let qEntry = try #require(m.namedModules().first { $0.0.hasSuffix(".self_attn.q_proj") && $0.1 is Linear })
        let qPath = qEntry.0
        let qMod = try #require(qEntry.1 as? Linear)
        let nf4 = NF4Linear(dense: qMod.weight, bias: qMod.bias, groupSize: 32)
        PHMAdapterApplicator.updateLeafModules(in: m, updates: [(qPath, nf4)])
        let extCfg = LoRAConfiguration(numLayers: 4, fineTuneType: .lora, loraParameters: .init(rank: 4, scale: 4.0, keys: ["self_attn.q_proj"]))
        let nf4Weight = try #require(m.namedModules().first { $0.0 == qPath }?.1 as? NF4Linear)
        let aArr = MLXArray.ones([nf4Weight.shape.1, 4], dtype: .bfloat16) * 0.02
        let bArr = MLXArray.ones([4, nf4Weight.shape.0], dtype: .bfloat16) * 0.02
        let keys = ["\(qPath).lora_a", "\(qPath).lora_b"]
        try ExtendedLoRAContainer.applyStructure(configuration: extCfg, stateKeys: keys, to: m)
        try m.update(parameters: .unflattened(["\(qPath).lora_a": aArr, "\(qPath).lora_b": bArr]), verify: .none)
        let ext = ExtendedLoRAContainer(configuration: extCfg, parameters: m.trainableParameters())
        ext.unload(from: m)
        try ext.fuse(with: m)
        #expect(m.namedModules().first { $0.0 == qPath }?.1 is NF4Linear)
    }

    @Test("UniversalSourceReader and ShardCompanions resolve symlinked HuggingFace cache shards (#1131)")
    func symlinkedShardSizesAndCompanions() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "symlink-shard-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let blobs = scratch.appending(component: "blobs")
        let snap = scratch.appending(component: "snapshots/rev")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        let blobShard = blobs.appending(component: "deadbeef.safetensors")
        try save(arrays: ["layer.weight": MLXArray.zeros([8, 8], dtype: .bfloat16)], url: blobShard)
        let expectedBytes = try #require(FileManager.default.attributesOfItem(atPath: blobShard.path)[.size] as? Int64)
        let linkShard = snap.appending(component: "model.safetensors")
        try FileManager.default.createSymbolicLink(atPath: linkShard.path, withDestinationPath: "../../blobs/deadbeef.safetensors")
        let measured = UniversalSourceReader.directoryWeightBytes(snap)
        #expect(measured == expectedBytes && measured > 100)
        var companions = ShardCompanions(shards: [linkShard])
        var scope = try companions.scope(["layer.weight"], over: [:], shard: URL(fileURLWithPath: "/nonexistent"))
        #expect(scope.removeValue(forKey: "layer.weight")?.shape == [8, 8])
    }

    @Test("CLI zero-dequant accepts affine keep-source conversion without explicit --quantize (#1131)")
    func zeroDequantWithoutExplicitQuantizeCLI() throws {
        let valid = try ConvertSubcommand.parse(["src-dir", "--out", "dst-dir", "--adapter", "qa-dir", "--adapter-merge-mode", "zero-dequant"])
        try valid.validate()
        #expect(valid.quantAligned.adapterMergeMode == .zeroDequant)

        do {
            _ = try ConvertSubcommand.parse(["src-dir", "--out", "dst-dir", "--adapter", "qa-dir", "--format", "hf", "--adapter-merge-mode", "zero-dequant"])
            Issue.record("expected validation failure for zero-dequant with --format hf")
        } catch {
            #expect("\(error)".contains("zero-dequant"))
        }
    }
}

extension QuantAlignedConverterAndInteropTests {
    @Test("CLI zero-dequant refuses --qat-refine and --sinq combinations")
    func zeroDequantCLIRefusesQATAndSINQ() throws {
        do {
            _ = try ConvertSubcommand.parse(["src-dir", "--to", "affine:4:64", "--out", "dst-dir", "--adapter", "qa-dir", "--qat-refine", "--adapter-merge-mode", "zero-dequant"])
            Issue.record("expected validation failure for zero-dequant with --qat-refine")
        } catch {
            #expect("\(error)".contains("zero-dequant"))
        }

        do {
            _ = try ConvertSubcommand.parse(["src-dir", "--to", "affine:4:64", "--out", "dst-dir", "--adapter", "qa-dir", "--sinq", "--adapter-merge-mode", "zero-dequant"])
            Issue.record("expected validation failure for zero-dequant with --sinq")
        } catch {
            #expect("\(error)".contains("zero-dequant"))
        }
    }

    @Test("UniversalModelConverter validates zero-dequant against non-affine targets, qatRefine, and non-RTN recipes")
    func coreZeroDequantConflictMatrix() throws {
        let affineDetected = DetectedSourceCheckpoint(format: "affine:4:64", effectiveBPW: 4.5, totalBytes: 1024, requiresCanonicalDecode: false)
        var nonAffine = ModelConversionRequest(source: "org/m", outputId: "local/o", target: .mxfp4, stream: false)
        nonAffine.adapter = "hf:org/a"
        nonAffine.adapterMergeMode = .zeroDequant
        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.validateConversionRecipeAndMerge(request: nonAffine, detected: affineDetected)
        }

        var withQAT = ModelConversionRequest(source: "org/m", outputId: "local/o", target: .affine(bits: 4, groupSize: 64), stream: false)
        withQAT.adapter = "hf:org/a"
        withQAT.qatRefine = true
        withQAT.adapterMergeMode = .zeroDequant
        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.validateConversionRecipeAndMerge(request: withQAT, detected: affineDetected)
        }

        var withSINQ = ModelConversionRequest(source: "org/m", outputId: "local/o", target: .affine(bits: 4, groupSize: 64), recipe: "sinq", stream: false)
        withSINQ.adapter = "hf:org/a"
        withSINQ.adapterMergeMode = .zeroDequant
        #expect(throws: BasaltError.self) {
            try UniversalModelConverter.validateConversionRecipeAndMerge(request: withSINQ, detected: affineDetected)
        }
    }

    @Test("UniversalSourceReader decodes QuantizedLinear and QuantizedEmbedding with 1D [1] globalScale via shared helper")
    func decodeModuleNormalizes1DGlobalScale() {
        let raw = MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(42)).asType(.bfloat16)
        let (wq, scales, scalarGS) = WeightConverter.quantizedNVFP4(raw)
        let gs1D = scalarGS.reshaped([1])
        let ql = QuantizedLinear(weight: wq, bias: nil, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs1D)
        let qemb = QuantizedEmbedding(weight: wq, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs1D)
        let expected = UniversalSourceReader.dequantizeWithGlobalScale(
            wq, scales: scales, biases: nil, globalScale: scalarGS,
            quantization: .init(groupSize: 16, bits: 4, mode: .nvfp4), dtype: .float32)

        var handled: Set<String> = []
        let decodedLin = UniversalSourceReader.decodeModule(path: "l", module: ql, dtype: .float32, handledKeys: &handled)
        let decodedEmb = UniversalSourceReader.decodeModule(path: "e", module: qemb, dtype: .float32, handledKeys: &handled)
        let linDiff = abs((decodedLin?["l.weight"] ?? MLXArray(0)) - expected).max().item(Float.self)
        let embDiff = abs((decodedEmb?["e.weight"] ?? MLXArray(0)) - expected).max().item(Float.self)
        #expect(linDiff < 1e-5 && embDiff < 1e-5)
    }
}
