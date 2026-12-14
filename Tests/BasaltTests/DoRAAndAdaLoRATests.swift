import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum DoRAAdaLoRASupport {
    static var inputs: MLXArray { MLXArray([Int32(2), 5, 9, 14, 21, 27], [1, 6]) }
    static var targets: MLXArray { MLXArray([Int32(5), 9, 14, 21, 27, 33], [1, 6]) }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func quantizeModel(_ model: any LanguageModel) {
        quantize(model: model, groupSize: 32, bits: 4) { _, mod in
            (mod as? Linear).map { $0.weight.dim(-1).isMultiple(of: 32) } ?? false
        }
        eval(model)
    }

    static func writeSampleCorpus(to directory: URL, count: Int = 8) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(component: "sample_corpus.jsonl")
        let lines = (0 ..< count).map { idx in
            #"{"messages":[{"role":"user","content":"Question \#(idx): colour?"},{"role":"assistant","content":"The colour is blue \#(idx % 2)."}]}"#
        }.joined(separator: "\n")
        try Data(lines.utf8).write(to: file)
        return file
    }

    static func writeBaseCheckpoint(_ model: any LanguageModel, family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var flat: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            flat[key] = value.asType(.float32)
        }
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: dir.appending(component: "config.json"))
    }

    static func doraMagnitudes(in model: Module) -> [String: [Float]] {
        var result: [String: [Float]] = [:]
        for (key, value) in model.trainableParameters().flattened() where key.hasSuffix(".m") {
            eval(value)
            result[key] = value.asType(.float32).asArray(Float.self)
        }
        return result
    }

    static func maxDictDiff(_ before: [String: [Float]], _ after: [String: [Float]]) -> Float {
        var biggest: Float = 0
        for (key, lhs) in before {
            guard let rhs = after[key], lhs.count == rhs.count else { continue }
            for (a, b) in zip(lhs, rhs) {
                biggest = max(biggest, abs(a - b))
            }
        }
        return biggest
    }

    static func trainLanguageModelSteps(
        model: any LanguageModel,
        steps: Int,
        learningRate: Float,
        orthRegWeight: Float = 0
    ) -> [Float] {
        let optimizer = Adam(learningRate: learningRate)
        let module = model as Module
        let gradFn = valueAndGrad(model: module) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            var loss = crossEntropy(logits: logits, targets: arrays[1], reduction: .mean)
            if orthRegWeight > 0 {
                loss = loss + orthRegWeight * AdaLoRAMath.orthogonalityLoss(in: model)
            }
            return [loss]
        }
        var losses: [Float] = []
        for _ in 0 ..< steps {
            let (vals, grads) = gradFn(module, [inputs, targets])
            optimizer.update(model: module, gradients: grads)
            eval(module, optimizer, vals)
            losses.append(vals[0].item(Float.self))
        }
        let endLoss = crossEntropy(logits: model(inputs, cache: nil).asType(.float32), targets: targets, reduction: .mean)
        eval(endLoss)
        losses.append(endLoss.item(Float.self))
        return losses
    }

    static func toggleLoRA(_ enabled: Bool, in model: Module) {
        for (_, module) in model.namedModules() {
            if let lora = module as? LoRALayer {
                lora.loraEnabled = enabled
            }
        }
    }
}

@Suite("DoRA: CLI/MCP/Compose surfaces, dense & quantized magnitude updates, and end-to-end training parity (#1075, #228)", .serialized)
struct DoRATests {
    @Test("CLI --adapter-method dora and --adapter-type dora, Compose YAML, MCP args, and parameter budgeting resolve DoRA")
    func surfacesAndParameterBudget() throws {
        let cliMethod = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--adapter-method", "dora", "--rank", "4"])
        #expect(try cliMethod.adapter.resolveMethod(fallbackRank: 4) == .dora(rank: 4, scale: 10.0))

        let cliType = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--adapter-type", "dora", "--rank", "8"])
        #expect(try cliType.adapter.resolveMethod(fallbackRank: 8) == .dora(rank: 8, scale: 10.0))

        let distillType = try DistillSubcommand.parse([
            "org/model", "--prompts", "p.jsonl", "--teacher-url", "http://127.0.0.1:8080/v1", "--teacher-model", "t", "--adapter-type", "dora",
        ])
        #expect(try distillType.adapter.resolveMethod(fallbackRank: 8) == .dora(rank: 8, scale: 10.0))

        let mcpTrain = try TrainRequest(mcp: ["heldOut": ["Hi"], "adapterMethod": "dora", "rank": 4])
        #expect(mcpTrain.method == .dora(rank: 4, scale: 10.0))

        let method = AdapterMethod.dora(rank: 4)
        #expect(method.parameterCount(projections: [(64, 32)]) == (4 * 64 + 4 * 32 + 32))
        let matched = try AdapterMethod.lora(rank: 4).matchingBudget(to: .dora(), projections: [(64, 64)])
        if case .dora(let rank, _) = matched {
            #expect(rank > 0)
        } else {
            Issue.record("Expected matchingBudget(.dora) to return .dora")
        }

        let scratch = FileManager.default.temporaryDirectory.appending(path: "dora-compose-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        _ = try DoRAAdaLoRASupport.writeSampleCorpus(to: scratch)
        let yamlURL = scratch.appending(component: "basalt.yaml")
        let yaml = """
        version: 2
        name: dora-compose
        models:
          qwen:
            source: ./tiny-qwen
        adapters:
          style_dora:
            base: qwen
            method: dora
            rank: 4
            corpus:
              source: ./sample_corpus.jsonl
              max_rows: 8
        pipeline:
          answer:
            model: qwen
        """
        try Data(yaml.utf8).write(to: yamlURL)
        let spec = try ComposeFile.load(yamlURL.path, context: ComposeContext())
        #expect(spec.issues.isEmpty)
        if case .dora(let rank, _) = spec.adapters["style_dora"]?.method {
            #expect(rank == 4)
        } else {
            Issue.record("Expected style_dora method to parse as .dora")
        }
    }

    @Test("Dense DoRA attaches DoRALinear, matches step-0 base output, updates magnitude m on backward pass, and matches DoRALinear.fused (#228)")
    func denseForwardBackwardMagnitudeAndFuseParity() throws {
        let model = try TinyModel.make(.qwen3)
        let baseLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        eval(baseLogits)

        let replaced = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: .dora(rank: 4, scale: 8.0)))
        #expect(!replaced.isEmpty)
        #expect(model.namedModules().contains { $0.1 is DoRALinear })
        let step0Logits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(step0Logits, baseLogits) < 1e-5)

        let initialM = DoRAAdaLoRASupport.doraMagnitudes(in: model)
        #expect(initialM.count == replaced.count)

        let losses = DoRAAdaLoRASupport.trainLanguageModelSteps(model: model, steps: 10, learningRate: 1e-2)
        #expect(losses.last! < losses.first!)
        let updatedM = DoRAAdaLoRASupport.doraMagnitudes(in: model)
        #expect(DoRAAdaLoRASupport.maxDictDiff(initialM, updatedM) > 1e-4)

        let adaptedLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        DoRAAdaLoRASupport.toggleLoRA(false, in: model)
        let disabledLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(disabledLogits, baseLogits) < 1e-5)
        DoRAAdaLoRASupport.toggleLoRA(true, in: model)

        let root = FileManager.default.temporaryDirectory.appending(path: "dora-layer-fuse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var fusedParams: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard let dora = module as? DoRALinear, let fusedLinear = dora.fused() as? Linear else { continue }
            fusedParams["\(path).weight"] = fusedLinear.weight
        }
        let fusedModel = try TinyModel.make(.qwen3)
        fusedModel.update(parameters: ModuleParameters.unflattened(fusedParams))
        eval(fusedModel)
        let fusedLogits = fusedModel(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(adaptedLogits, fusedLogits) < 1e-4)
        #expect(argMax(adaptedLogits, axis: -1).asArray(Int32.self) == argMax(fusedLogits, axis: -1).asArray(Int32.self))
    }

    @Test("Quantized 4-bit QDoRALinear reduces loss, updates magnitude m, and disables cleanly back to quantized base (#228)")
    func quantizedDoRAForwardBackwardAndMagnitudeUpdate() throws {
        let model = try TinyModel.make(.qwen3)
        DoRAAdaLoRASupport.quantizeModel(model)
        let baseLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        eval(baseLogits)

        let replaced = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: .dora(rank: 4, scale: 8.0)))
        #expect(!replaced.isEmpty)
        #expect(model.namedModules().contains { $0.1 is QDoRALinear })
        let step0Logits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(step0Logits, baseLogits) < 1e-2)

        let initialM = DoRAAdaLoRASupport.doraMagnitudes(in: model)
        let losses = DoRAAdaLoRASupport.trainLanguageModelSteps(model: model, steps: 8, learningRate: 1e-2)
        #expect(losses.last! < losses.first!)
        let updatedM = DoRAAdaLoRASupport.doraMagnitudes(in: model)
        #expect(DoRAAdaLoRASupport.maxDictDiff(initialM, updatedM) > 1e-4)

        DoRAAdaLoRASupport.toggleLoRA(false, in: model)
        let disabledLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(disabledLogits, baseLogits) < 1e-5)
    }

    @Test("trainCorpus with .dora lowers NLL, preserves base weights, saves magnitude vectors, and merges identically via WeightConverter (#1075, #228)")
    func corpusTrainServeAndMergeParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "dora-corpus-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try DoRAAdaLoRASupport.writeSampleCorpus(to: scratch)
        let outDir = scratch.appending(component: "dora-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 8))
        req.method = .dora(rank: 4, scale: 8.0)
        req.iterations = 8
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path

        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(try #require(report.nllAfter) < #require(report.nllBefore))
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let provData = try Data(contentsOf: outDir.appending(component: "adapter_provenance.json"))
        let prov = try JSONDecoder().decode(AdapterProvenance.self, from: provData)
        #expect(prov.method == .dora(rank: 4, scale: 8.0))

        let savedTensors = try MLX.loadArrays(url: outDir.appending(component: "adapters.safetensors"))
        #expect(savedTensors.keys.contains { $0.hasSuffix(".m") })
        let configText = try String(contentsOf: outDir.appending(component: "adapter_config.json"), encoding: .utf8)
        #expect(configText.contains(#""dora""#))

        let unfused = try TinyModel.make(.qwen3)
        _ = try MLXInferenceEngine.attachAnyAdapterDirectory(outDir, to: unfused)
        let baseDir = scratch.appending(component: "base-f32")
        let fusedDir = scratch.appending(component: "fused-f32")
        try DoRAAdaLoRASupport.writeBaseCheckpoint(try TinyModel.make(.qwen3), family: .qwen3, to: baseDir)
        _ = try WeightConverter(precision: .source, adapter: outDir).run(source: baseDir, output: fusedDir)
        let fused = try PEFTFusedExportTests.loadFusedModel(.qwen3, from: fusedDir)
        let unfusedLogits = unfused(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        let fusedLogits = fused(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(unfusedLogits, fusedLogits) < 1e-4)
        #expect(argMax(unfusedLogits, axis: -1).asArray(Int32.self) == argMax(fusedLogits, axis: -1).asArray(Int32.self))
    }
}

@Suite("AdaLoRA: schedule, SVD triplets, orthogonality reg, rank reallocation, checkpoint/resume, and merge parity (#1075, #228)", .serialized)
struct AdaLoRATests {
    @Test("AdaLoRAScheduleState warms up, prunes along cubic schedule, reallocates to higher-sensitivity projections, and zeros pruned slots")
    func scheduleStateRankReallocation() throws {
        let cfg = AdaLoRARankScheduleConfig(initRank: 6, targetAverageRank: 2, warmupSteps: 2, pruneInterval: 2, importanceBeta: 0.5)
        var state = try AdaLoRAScheduleState(
            modulePaths: ["layers.0.k_proj", "layers.0.q_proj", "layers.0.v_proj"],
            config: cfg,
            totalSteps: 8
        )
        let synthSens: [String: [Float]] = [
            "layers.0.q_proj": [0.95, 0.90, 0.85, 0.80, 0.75, 0.70],
            "layers.0.v_proj": [0.50, 0.40, 0.10, 0.05, 0.02, 0.01],
            "layers.0.k_proj": [0.05, 0.02, 0.01, 0.005, 0.002, 0.001],
        ]
        #expect(try !state.step(completedStep: 1, sensitivities: synthSens))
        #expect(try !state.step(completedStep: 2, sensitivities: synthSens))
        #expect(state.totalCurrentRank == 18)

        var anyPruned = false
        for step in 3 ... 8 {
            if try state.step(completedStep: step, sensitivities: synthSens) {
                anyPruned = true
            }
        }
        #expect(anyPruned)
        #expect(state.totalCurrentRank == state.targetTotalRank)
        let qRank = try #require(state.allocatedRanks["layers.0.q_proj"])
        let kRank = try #require(state.allocatedRanks["layers.0.k_proj"])
        #expect(qRank > kRank)

        for budget in state.budgets {
            let mask = try #require(state.activeMasks[budget.modulePath])
            for idx in mask.indices where mask[idx] == 0 {
                #expect(budget.singularImportances[idx] == 0.0)
            }
        }
    }

    @Test("CLI --adalora-target-rank and --adapter-type adalora, Compose target_rank, and parameter budgeting resolve AdaLoRA")
    func surfacesAndParameterBudget() throws {
        let cliAuto = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--rank", "8", "--adalora-target-rank", "4"])
        #expect(cliAuto.adaLoRATargetRank == 4)

        let cliType = try TrainSubcommand.parse([
            "org/model", "--dataset", "local.jsonl", "--adapter-type", "adalora", "--rank", "8", "--adalora-target-rank", "4",
        ])
        #expect(try cliType.adapter.resolveMethod(fallbackRank: 8, adaLoRATargetRank: cliType.adaLoRATargetRank) == .adalora(initRank: 8, targetAverageRank: 4, scale: 10.0))
        #expect(cliType.adaLoRATargetRank == 4)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "local.jsonl"))
        req.method = .lora(rank: 8, scale: 12.0)
        req.adaLoRATargetRank = 4
        #expect(req.effectiveMethod == .adalora(initRank: 8, targetAverageRank: 4, scale: 12.0))

        let mcpAda = try TrainRequest(mcp: ["heldOut": ["Hi"], "rank": 8, "adaloraTargetRank": 4])
        #expect(mcpAda.method == .adalora(initRank: 8, targetAverageRank: 4, scale: 10.0))
        #expect(ResearchTool.trainProperties["adaloraTargetRank"] != nil)

        let method = AdapterMethod.adalora(initRank: 8, targetAverageRank: 4)
        #expect(method.parameterCount(projections: [(64, 32)]) == 8 * (64 + 32 + 1))
        let matchedAda = try AdapterMethod.lora(rank: 8).matchingBudget(to: .adalora(targetAverageRank: 4), projections: [(64, 64)])
        if case .adalora(let matchedInit, let matchedTarget, _) = matchedAda {
            #expect(matchedInit >= matchedTarget && matchedTarget == 4)
        } else {
            Issue.record("Expected matchingBudget(.adalora) to return .adalora")
        }

        let scratch = FileManager.default.temporaryDirectory.appending(path: "adalora-compose-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        _ = try DoRAAdaLoRASupport.writeSampleCorpus(to: scratch)
        let yamlURL = scratch.appending(component: "basalt.yaml")
        let yaml = """
        version: 2
        name: adalora-compose
        models:
          qwen:
            source: ./tiny-qwen
        adapters:
          adapt_lora:
            base: qwen
            method: adalora
            rank: 8
            target_rank: 4
            corpus:
              source: ./sample_corpus.jsonl
              max_rows: 8
        pipeline:
          answer:
            model: qwen
        """
        try Data(yaml.utf8).write(to: yamlURL)
        let spec = try ComposeFile.load(yamlURL.path, context: ComposeContext())
        #expect(spec.issues.isEmpty)
        if case .adalora(let initRank, let targetRank, _) = spec.adapters["adapt_lora"]?.method {
            #expect(initRank == 8 && targetRank == 4)
        } else {
            Issue.record("Expected adapt_lora method to parse as .adalora")
        }
    }

    @Test("Dense AdaLoRA keeps step-0 identity, QR orthogonality < 1e-4, mask pruning, and fused/reverted parity (#228)",
          arguments: [TinyModel.Family.qwen3, .qwen35])
    func denseStepZeroOrthogonalityAndFuseParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let baseLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        eval(baseLogits)

        let replaced = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: .adalora(initRank: 4, targetAverageRank: 2, scale: 8.0)))
        #expect(!replaced.isEmpty)
        #expect(model.namedModules().contains { $0.1 is AdaLoRALinear })

        let step0Logits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(step0Logits, baseLogits) < 1e-6)
        let initOrth = AdaLoRAMath.orthogonalityLoss(in: model).item(Float.self)
        #expect(initOrth < 1e-4)

        let losses = DoRAAdaLoRASupport.trainLanguageModelSteps(model: model, steps: 6, learningRate: 1e-2, orthRegWeight: AdaLoRAMath.defaultOrthRegWeight)
        #expect(losses.last! < losses.first!)

        let prunedMasks = Dictionary(uniqueKeysWithValues: replaced.map { ($0, [1, 1, 0, 0]) })
        AdaLoRAMath.applyMasks(prunedMasks, to: model)
        for (_, module) in model.namedModules() {
            guard let layer = module as? AdaLoRALinear else { continue }
            let e = layer.loraE.asArray(Float.self)
            #expect(e[2] == 0 && e[3] == 0)
        }

        let adaptedLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        let fusedPaths = PHMAdapterApplicator.fuse(in: model)
        #expect(Set(fusedPaths) == Set(replaced))
        let fusedLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(adaptedLogits, fusedLogits) < 1e-4)
        #expect(argMax(adaptedLogits, axis: -1).asArray(Int32.self) == argMax(fusedLogits, axis: -1).asArray(Int32.self))
    }

    @Test("Quantized 4-bit QuantizedAdaLoRALinear keeps step-0 identity, lowers loss, and reverts cleanly (#228)")
    func quantizedAdaLoRAIdentityTrainAndRevert() throws {
        let model = try TinyModel.make(.qwen3)
        DoRAAdaLoRASupport.quantizeModel(model)
        let baseLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        eval(baseLogits)

        let replaced = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: .adalora(initRank: 4, targetAverageRank: 2, scale: 8.0)))
        #expect(!replaced.isEmpty)
        #expect(model.namedModules().contains { $0.1 is QuantizedAdaLoRALinear })
        let step0Logits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(step0Logits, baseLogits) < 1e-6)

        let losses = DoRAAdaLoRASupport.trainLanguageModelSteps(model: model, steps: 6, learningRate: 1e-2, orthRegWeight: AdaLoRAMath.defaultOrthRegWeight)
        #expect(losses.last! < losses.first!)

        let revertedPaths = PHMAdapterApplicator.revert(in: model)
        #expect(Set(revertedPaths) == Set(replaced))
        let revertedLogits = model(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(revertedLogits, baseLogits) < 1e-5)
    }
}

extension AdaLoRATests {
    @Test("trainCorpus with --adalora-target-rank reallocates ranks, lowers NLL, compacts tensors, serves, and matches WeightConverter merge (#1075, #228)")
    func corpusTrainReallocateCompactServeAndMerge() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "adalora-corpus-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try DoRAAdaLoRASupport.writeSampleCorpus(to: scratch)
        let outDir = scratch.appending(component: "adalora-adapter")

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeWeights = await DistillTests.baseWeights(container)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 8))
        req.method = .lora(rank: 8, scale: 8.0)
        req.adaLoRATargetRank = 4
        req.iterations = 8
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path

        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(try #require(report.nllAfter) < #require(report.nllBefore))
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let prov = try JSONDecoder().decode(AdapterProvenance.self, from: Data(contentsOf: outDir.appending(component: "adapter_provenance.json")))
        let ranks = try #require(prov.adaLoRARanks)
        #expect(!ranks.isEmpty)
        #expect(ranks.values.reduce(0, +) == ranks.count * 4)
        #expect(ranks.values.allSatisfy { (1 ... 8).contains($0) })

        let saved = try AdaLoRAAdapterContainer.from(directory: outDir)
        #expect(saved.configuration.fineTuneType == "adalora")
        #expect(saved.configuration.adaloraParameters.allocatedRanks == ranks)
        for (path, rank) in ranks {
            #expect(saved.tensors["\(path).lora_a"]?.shape.last == rank)
            #expect(saved.tensors["\(path).lora_b"]?.shape.first == rank)
            #expect(saved.tensors["\(path).lora_e"]?.shape == [rank])
        }

        try await engine.loadAdapters(["ada": outDir])
        try await engine.useAdapter("ada")
        #expect(await engine.activeAdapter == "ada")
        try await engine.useAdapter(nil)
        #expect(await DistillTests.baseWeights(container) == beforeWeights)

        let unfused = try TinyModel.make(.qwen3)
        try saved.load(into: unfused)
        let baseDir = scratch.appending(component: "base-f32")
        let fusedDir = scratch.appending(component: "fused-f32")
        try DoRAAdaLoRASupport.writeBaseCheckpoint(try TinyModel.make(.qwen3), family: .qwen3, to: baseDir)
        _ = try WeightConverter(precision: .source, adapter: outDir).run(source: baseDir, output: fusedDir)
        let fused = try PEFTFusedExportTests.loadFusedModel(.qwen3, from: fusedDir)
        let unfusedLogits = unfused(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        let fusedLogits = fused(DoRAAdaLoRASupport.inputs, cache: nil).asType(.float32)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(unfusedLogits, fusedLogits) < 1e-4)
        #expect(argMax(unfusedLogits, axis: -1).asArray(Int32.self) == argMax(fusedLogits, axis: -1).asArray(Int32.self))
        saved.unload(from: unfused)
        let fuseTarget = try TinyModel.make(.qwen3)
        try saved.fuse(with: fuseTarget)
        #expect(DoRAAdaLoRASupport.maxAbsDiff(fuseTarget(DoRAAdaLoRASupport.inputs, cache: nil), fusedLogits) < 1e-4)
    }

    @Test("AdaLoRA checkpointing writes adalora.json and resuming from step 4 matches uninterrupted rank allocation and NLL (#1075)")
    func adaLoRACheckpointAndResumeParity() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "adalora-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try DoRAAdaLoRASupport.writeSampleCorpus(to: scratch)
        let (fullOut, resumeOut) = (scratch.appending(component: "full"), scratch.appending(component: "resumed"))
        let engine = try await TinyModel.engine(.qwen3)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 8))
        req.method = .lora(rank: 8, scale: 8.0)
        req.adaLoRATargetRank = 4
        req.iterations = 8
        req.batchSize = 2
        req.learningRate = 5e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 4
        req.output = fullOut.path

        let copied = Mutex(false)
        let snapshot = StepLease(enter: {
            let ckptDir = AdapterCheckpoint.directory(in: fullOut)
            if (try? AdapterCheckpoint.saved(in: fullOut).step) == 4, !copied.withLock({ $0 }) {
                #expect(FileManager.default.fileExists(atPath: ckptDir.appending(component: "adalora.json").path))
                try? FileManager.default.createDirectory(at: resumeOut, withIntermediateDirectories: true)
                try? FileManager.default.copyItem(at: ckptDir, to: AdapterCheckpoint.directory(in: resumeOut))
                copied.withLock { $0 = true }
            }
            return 0
        }, leave: { _ in })

        let full = try await engine.trainCorpus(req, lease: snapshot)
        #expect(copied.withLock { $0 })

        var resumeReq = req
        resumeReq.output = resumeOut.path
        resumeReq.resume = true
        let resumed = try await engine.trainCorpus(resumeReq, lease: nil)
        #expect(resumed.resumedAt == 4)
        #expect(resumed.losses == full.losses)
        #expect(resumed.nllAfter == full.nllAfter)

        let fullRanks = try AdaLoRAAdapterContainer.from(directory: fullOut).configuration.adaloraParameters.allocatedRanks
        let resumedRanks = try AdaLoRAAdapterContainer.from(directory: resumeOut).configuration.adaloraParameters.allocatedRanks
        #expect(resumedRanks == fullRanks)
    }
}
