import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("AdaLoRA fidelity (#1133): U^(t), active-rank scaling, trainers, NVFP4, PEFT ADALORA & patterns", .serialized)
struct AdaLoRACompleteTests {
    static var tokens: MLXArray { MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis] }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func writeTinyBase(_ family: TinyModel.Family, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        var flat: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { flat[k] = v.asType(.float32) }
        try save(arrays: flat, metadata: ["format": "mlx"], url: directory.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: directory.appending(component: "config.json"))
    }

    @Test("Uncertainty U^(t) computes Zhang et al. Eq. (7)-(9) product score I_bar * U")
    func uncertaintyComputesProductScore() {
        let tracker = AdaLoRAImportanceTracker()
        let param = MLXArray([Float(1.0), Float(1.0)])
        var state: (iBar: MLXArray?, u: MLXArray?) = (nil, nil)
        for step in 0 ..< 16 {
            let g0 = Float(0.2)
            let g1: Float = step % 2 == 0 ? 0.5 : -0.1
            let stepOut = tracker.updateTensor(
                param: param,
                grad: MLXArray([g0, g1]),
                prevMean: state.iBar,
                prevUncert: state.u,
                betas: (0.85, 0.85)
            )
            state = (stepOut.mean, stepOut.uncert)
        }
        eval(state.iBar!, state.u!)
        let score = state.iBar! * state.u!
        eval(score)
        let values = score.asArray(Float.self)
        let uValues = state.u!.asArray(Float.self)
        #expect(values.count == 2)
        #expect(uValues[1] > uValues[0])
        #expect(values[0] < values[1])
    }

    @Test("AdaLoRARankScheduler combines smoothed sensitivity and uncertainty via s = I_bar * U")
    func schedulerCombinesMeanSensitivityAndUncertainty() {
        var mean: [Float] = [0.0, 0.0]
        var uncert: [Float] = [0.0, 0.0]
        var score: [Float] = [0.0, 0.0]
        for step in 0 ..< 8 {
            let s1: Float = step % 2 == 0 ? 0.8 : 0.2
            (mean, uncert, score) = AdaLoRARankScheduler.updateImportanceWithUncertainty(
                previousMean: mean,
                previousUncertainty: uncert,
                sensitivity: [0.5, s1],
                beta1: 0.5,
                beta2: 0.5
            )
        }
        #expect(score.count == 2)
        #expect(uncert[1] > uncert[0])
        #expect(score[1] > score[0])
        var budget = AdaLoRAMatrixBudget(
            modulePath: "q_proj",
            currentRank: 2,
            singularImportances: score
        )
        budget.singularMeans = mean
        budget.singularUncertainties = uncert
        #expect(budget.singularImportances == score)
    }
}

@Suite("AdaLoRA runtime parity (#1133): active-rank scaling, NVFP4, checkpoint resume, PEFT ADALORA", .serialized)
struct AdaLoRARuntimeParityTests {
    static var tokens: MLXArray { MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis] }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func writeTinyBase(_ family: TinyModel.Family, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        var flat: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { flat[k] = v.asType(.float32) }
        try save(arrays: flat, metadata: ["format": "mlx"], url: directory.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: directory.appending(component: "config.json"))
    }

    @Test("AdaLoRA active-rank scaling s * r_init / r_active matches fused() and WeightConverter merge (< 1e-4, #228)")
    func activeRankScalingMatchesFusedAndWeightConverter() throws {
        let model = try TinyModel.make(.qwen35)
        let configuration = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model,
            layers: [0],
            method: .adalora(initRank: 6, targetAverageRank: 3, scale: 8.0),
            keys: nil
        )
        for (_, mod) in model.namedModules() {
            guard let layer = mod as? any AdaLoRAAdapterLayer else { continue }
            try (layer as Module).update(parameters: .unflattened(["lora_e": MLXArray([Float(0.4), -0.3, 0.25, 0.0, 0.0, 0.0], [6])]), verify: [.noUnusedKeys, .shapeMismatch])
            layer.updateMask([1, 1, 1, 0, 0, 0])
            #expect(abs(layer.effectiveAdapterScale - (8.0 * 6.0 / 3.0)) < 1e-5)
        }
        eval(model)
        let liveLogits = model(Self.tokens, cache: nil)
        let tmp = FileManager.default.temporaryDirectory.appending(path: "adalora-scale-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: model, to: tmp)

        _ = PHMAdapterApplicator.fuse(in: model)
        #expect(Self.maxAbsDiff(liveLogits, model(Self.tokens, cache: nil)) < 1e-4)

        let fresh = try TinyModel.make(.qwen35)
        try fresh.load(adapter: try AdaLoRAAdapterContainer.from(directory: tmp))
        #expect(Self.maxAbsDiff(liveLogits, fresh(Self.tokens, cache: nil)) < 1e-4)

        let baseDir = tmp.appending(component: "base")
        let mergedDir = tmp.appending(component: "merged")
        try Self.writeTinyBase(.qwen35, to: baseDir)
        let summary = try WeightConverter(precision: .dense(.float32), adapter: tmp).run(source: baseDir, output: mergedDir)
        #expect(summary.tensors >= 2)
        let mergedModel = try TinyModel.make(.qwen35)
        mergedModel.update(parameters: .unflattened(try loadArrays(url: mergedDir.appending(component: "model.safetensors"))))
        eval(mergedModel)
        let convertedLogits = mergedModel(Self.tokens, cache: nil)
        #expect(Self.maxAbsDiff(liveLogits, convertedLogits) < 1e-4)
        #expect(argMax(liveLogits, axis: -1).asArray(Int32.self) == argMax(convertedLogits, axis: -1).asArray(Int32.self))
    }

    @Test("QuantizedAdaLoRALinear supports NVFP4 globalScale on Raon-1-mini (#228)")
    func quantizedAdaLoRAWithGlobalScaleIdentityTrainRevert() throws {
        let model = try TinyModel.make(.raon1Mini)
        quantize(model: model, groupSize: 16, bits: 4, mode: .nvfp4) { _, mod in
            (mod as? Linear).map { $0.weight.dim(-1).isMultiple(of: 16) } ?? false
        }
        eval(model)
        let before = model(Self.tokens, cache: nil)
        eval(before)
        _ = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model,
            layers: [0],
            method: .adalora(initRank: 4, targetAverageRank: 2, scale: 8.0),
            keys: nil
        )
        #expect(model.namedModules().contains { $0.1 is QuantizedAdaLoRALinear })
        #expect(Self.maxAbsDiff(before, model(Self.tokens, cache: nil)) < 1e-4)

        let optimizer = TrainingOptimizerFactory.make(.adamw, learningRate: 5e-3)
        let (stepOut, _) = try MLXInferenceEngine.distillStepTracked(
            [DistillRow(tokens: TinyModel.tokens(Conversation.firstTurn), promptCount: 2)],
            batch: DistillBatchSlice(index: 0, size: 1),
            adaLoRA: AdaLoRAStepContext(
                config: AdaLoRARankScheduler.defaultConfig(initRank: 4, targetAverageRank: 2, totalSteps: 4),
                tracker: nil
            ),
            optimizer: optimizer,
            model: model,
            monitor: TrainingStabilityMonitor()
        )
        #expect(stepOut.loss.isFinite)
        #expect(!stepOut.adaLoRASensitivities.isEmpty)

        _ = PHMAdapterApplicator.revert(in: model)
        #expect(Self.maxAbsDiff(before, model(Self.tokens, cache: nil)) < 1e-4)
    }

    @Test("AdaLoRA CLI and Compose parsers wire orthRegWeight, tinit, tfinal, deltaT, beta1, beta2")
    func parsersWireAllScheduleFlags() throws {
        let cli = try AdaLoRATrainingOptions.parse([
            "--adalora-target-rank", "6",
            "--adalora-orth-reg-weight", "0.25",
            "--adalora-warmup-steps", "3",
            "--adalora-prune-interval", "4",
            "--adalora-beta1", "0.75",
            "--adalora-beta2", "0.9",
            "--adalora-final-fraction", "0.6",
        ])
        let cfg = try #require(try cli.resolveSchedule(method: .adalora(initRank: 12, targetAverageRank: 6), fallbackRank: 12, totalSteps: 20))
        #expect(cfg.orthRegWeight == 0.25)
        #expect(cfg.warmupSteps == 3)
        #expect(cfg.pruneInterval == 4)
        #expect(cfg.importanceBeta == 0.75)
        #expect(cfg.uncertaintyBeta == 0.9)
        #expect(cfg.finalPruneFraction == 0.6)

        let yaml = """
        version: 2
        name: adalora-test
        models:
          base:
            source: qwen3
        adapters:
          ada:
            base: base
            method: adalora
            rank: 12
            target_rank: 6
            orth_reg_weight: 0.2
            warmup_steps: 2
            prune_interval: 3
            beta1: 0.7
            beta2: 0.88
            final_fraction: 0.75
            corpus:
              source: ./corpus.jsonl
        pipeline:
          answer:
            model: base
        """
        let spec = try ComposeFile.parse(yaml, file: "compose.yaml")
        let adapter = try #require(spec.adapters["ada"])
        #expect(adapter.adaLoRASchedule?.orthRegWeight == 0.2)
        #expect(adapter.adaLoRASchedule?.warmupSteps == 2)
        #expect(adapter.adaLoRASchedule?.pruneInterval == 3)
        #expect(adapter.adaLoRASchedule?.uncertaintyBeta == 0.88)
        #expect(adapter.adaLoRASchedule?.finalPruneFraction == 0.75)
    }

    @Test("AdaLoRA SFT corpus loop and checkpoint resume persist adalora_stats.safetensors")
    func sftLoopAndStatsCheckpoint() async throws {
        let engine = try await TinyModel.engine(.qwen35)
        let dir = FileManager.default.temporaryDirectory.appending(path: "adalora-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        var schedule = AdaLoRARankScheduler.defaultConfig(
            initRank: 6,
            targetAverageRank: 3,
            totalSteps: 4
        )
        schedule.uncertaintyBeta = 0.8
        schedule.finalPruneFraction = 0.75
        schedule.orthRegWeight = 0.2
        let corpusURL = dir.appending(component: "corpus.jsonl")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let corpusLines = (0 ..< 6).map { i in
            #"{"messages":[{"role":"user","content":"Q\#(i)"},{"role":"assistant","content":"A\#(i)"}]}"#
        }.joined(separator: "\n")
        try Data(corpusLines.utf8).write(to: corpusURL)

        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path))
        req.method = .adalora(initRank: 6, targetAverageRank: 3, scale: 8.0)
        req.adaLoRASchedule = schedule
        req.iterations = 4
        req.batchSize = 2
        req.checkpointEvery = 2
        req.output = dir.appending(component: "out").path
        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 4)
        #expect(report.provenance?.adaLoRARanks != nil)

        var tracker = AdaLoRAImportanceTracker()
        let model = try TinyModel.make(.qwen35)
        _ = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0], method: req.method!, keys: nil)
        let opt = TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3)
        let step = try MLXInferenceEngine.distillStepTracked(
            [DistillRow(tokens: TinyModel.tokens(Conversation.firstTurn), promptCount: 2)],
            batch: DistillBatchSlice(index: 0, size: 1),
            adaLoRA: AdaLoRAStepContext(config: schedule, tracker: tracker),
            optimizer: opt,
            model: model,
            monitor: TrainingStabilityMonitor()
        )
        tracker = try #require(step.1)
        let ckptAdapterDir = dir.appending(component: "ckpt_test")
        try FileManager.default.createDirectory(at: ckptAdapterDir, withIntermediateDirectories: true)
        let state = AdapterState(weights: model.trainableParameters().flattened(), optimizer: opt, adaLoRA: nil, adaLoRAStats: tracker)
        var progress = AdapterProgress(DistillRequest(prompts: corpusURL.path, teacher: .init(url: "http://localhost", model: "t"), gate: .init(heldOut: ["hi"])), model: "m", data: "d", layerCount: 2)
        progress.step = 1
        try AdapterCheckpoint.write(state, progress, to: ckptAdapterDir)
        let trainable = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        var restored = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
        try AdapterCheckpoint.restore(&restored, from: ckptAdapterDir, trainable: trainable)
        #expect(restored.adaLoRAStats?.layers.count == tracker.layers.count)
    }
}

@Suite("PEFT ADALORA & pattern parity (#1133)", .serialized)
struct AdaLoRAPEFTParityTests {
    static var tokens: MLXArray { MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis] }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func writeTinyBase(_ family: TinyModel.Family, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        var flat: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { flat[k] = v.asType(.float32) }
        try save(arrays: flat, metadata: ["format": "mlx"], url: directory.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: directory.appending(component: "config.json"))
    }

    @Test("PEFT LORA rank_pattern/alpha_pattern matches WeightConverter (< 1e-4, #228)")
    func peftPatternsParity() throws {
        let model = try TinyModel.make(.qwen35)
        let qProj = model.namedModules().first { $0.0.hasSuffix(".self_attn.q_proj") }!.0
        let oProj = model.namedModules().first { $0.0.hasSuffix(".self_attn.o_proj") }!.0
        let qLin = model.namedModules().first { $0.0 == qProj }!.1 as! Linear
        let oLin = model.namedModules().first { $0.0 == oProj }!.1 as! Linear
        let (qa, qb, oa, ob) = withRandomState(MLXRandom.RandomState(seed: 1133)) {
            (
                MLXRandom.normal([6, qLin.shape.1]) * 0.05,
                MLXRandom.normal([qLin.shape.0, 6]) * 0.05,
                MLXRandom.normal([3, oLin.shape.1]) * 0.05,
                MLXRandom.normal([oLin.shape.0, 3]) * 0.05
            )
        }
        let dir = FileManager.default.temporaryDirectory.appending(path: "peft-pattern-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg = """
        {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_rslora": false, "use_dora": false, "modules_to_save": null, "rank_pattern": {"\(qProj)": 6, "\(oProj)": 3}, "alpha_pattern": {"\(qProj)": 12.0, "\(oProj)": 6.0}, "target_modules": ["q_proj", "o_proj"]}
        """
        try Data(cfg.utf8).write(to: dir.appending(component: "adapter_config.json"))
        try save(arrays: [
            "base_model.model.\(qProj).lora_A.weight": qa,
            "base_model.model.\(qProj).lora_B.weight": qb,
            "base_model.model.\(oProj).lora_A.weight": oa,
            "base_model.model.\(oProj).lora_B.weight": ob,
        ], url: dir.appending(component: PEFTLoRAReader.weightsFile))

        let attached = try MLXInferenceEngine.attachAnyAdapterDirectory(dir, to: model)
        #expect(Set(attached) == [qProj, oProj])
        let live = model(Self.tokens, cache: nil)

        let baseDir = dir.appending(component: "base")
        let mergedDir = dir.appending(component: "merged")
        try Self.writeTinyBase(.qwen35, to: baseDir)
        _ = try WeightConverter(precision: .dense(.float32), adapter: dir).run(source: baseDir, output: mergedDir)
        let merged = try TinyModel.make(.qwen35)
        merged.update(parameters: .unflattened(try loadArrays(url: mergedDir.appending(component: "model.safetensors"))))
        eval(merged)
        let convLogits = merged(Self.tokens, cache: nil)
        #expect(Self.maxAbsDiff(live, convLogits) < 1e-4)
        #expect(argMax(live, axis: -1).asArray(Int32.self) == argMax(convLogits, axis: -1).asArray(Int32.self))
    }

    @Test("PEFT ADALORA (lora_E, ranknum, rank_pattern) loads and matches WeightConverter (< 1e-4, #228)")
    func peftAdaLoRAImportParity() throws {
        let pristine = try TinyModel.make(.qwen35)
        let qProj = pristine.namedModules().first { $0.0.hasSuffix(".self_attn.q_proj") }!.0
        let qLin = pristine.namedModules().first { $0.0 == qProj }!.1 as! Linear
        let (qa, qb) = withRandomState(MLXRandom.RandomState(seed: 1134)) {
            (MLXRandom.normal([6, qLin.shape.1]) * 0.05, MLXRandom.normal([qLin.shape.0, 6]) * 0.05)
        }
        let dir = FileManager.default.temporaryDirectory.appending(path: "peft-ada-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let adaDir = dir.appending(component: "adapter")
        let baseDir = dir.appending(component: "base")
        let adaMerged = dir.appending(component: "merged")
        try FileManager.default.createDirectory(at: adaDir, withIntermediateDirectories: true)
        try Self.writeTinyBase(.qwen35, to: baseDir)
        let adaCfg = """
        {"peft_type": "ADALORA", "init_r": 6, "target_r": 3, "lora_alpha": 12, "rank_pattern": {"\(qProj)": [true, true, true, false, false, false]}}
        """
        try Data(adaCfg.utf8).write(to: adaDir.appending(component: "adapter_config.json"))
        try save(arrays: [
            "base_model.model.\(qProj).lora_A.weight": qa,
            "base_model.model.\(qProj).lora_B.weight": qb,
            "base_model.model.\(qProj).lora_E": MLXArray([Float(0.5), -0.3, 0.2, 0.0, 0.0, 0.0], [6, 1]),
            "base_model.model.\(qProj).ranknum": MLXArray([Float(3.0)], [1]),
        ], url: adaDir.appending(component: PEFTLoRAReader.weightsFile))

        let adaModel = try TinyModel.make(.qwen35)
        _ = try MLXInferenceEngine.attachAnyAdapterDirectory(adaDir, to: adaModel)
        let adaLive = adaModel(Self.tokens, cache: nil)
        _ = try WeightConverter(precision: .dense(.float32), adapter: adaDir).run(source: baseDir, output: adaMerged)
        let adaConv = try TinyModel.make(.qwen35)
        adaConv.update(parameters: .unflattened(try loadArrays(url: adaMerged.appending(component: "model.safetensors"))))
        eval(adaConv)
        #expect(Self.maxAbsDiff(adaLive, adaConv(Self.tokens, cache: nil)) < 1e-4)
    }

    @Test("Distill AdapterProgress preserves custom adaLoRASchedule and OfflineDPO runner prunes ranks")
    func distillProgressAndDPORunnerAdaLoRA() throws {
        var distillReq = DistillRequest(
            prompts: "p.jsonl",
            teacher: TeacherSpec(url: "http://localhost", model: "t"),
            gate: GateRequest(heldOut: ["hi"])
        )
        distillReq.method = .adalora(initRank: 6, targetAverageRank: 3, scale: 6.0)
        distillReq.iterations = 20
        var scheduleCfg = AdaLoRARankScheduleConfig(
            initRank: 6, targetAverageRank: 3, warmupSteps: 2, pruneInterval: 2, importanceBeta: 0.8
        )
        scheduleCfg.uncertaintyBeta = 0.9
        scheduleCfg.orthRegWeight = 0.12
        scheduleCfg.finalPruneFraction = 0.75
        distillReq.adaLoRASchedule = scheduleCfg
        let progress = AdapterProgress(distillReq, model: "m", data: "d", layerCount: 2)
        #expect(progress.adaLoRAConfig == scheduleCfg)

        let model = try TinyModel.make(.qwen35)
        let config = try PHMAdapterApplicator.apply(
            to: model,
            spec: AdapterSpec(method: .adalora(initRank: 4, targetAverageRank: 2, scale: 4.0), layers: [0])
        )
        #expect(!config.isEmpty)
        var dpoCfg = AdaLoRARankScheduleConfig(initRank: 4, targetAverageRank: 2, warmupSteps: 0, pruneInterval: 1)
        dpoCfg.finalPruneFraction = 0.75
        var runner = try #require(try AdaLoRALoopSupport.makeRunner(
            method: .adalora(initRank: 4, targetAverageRank: 2, scale: 4.0),
            override: dpoCfg,
            model: model,
            totalSteps: 6
        ))
        let zeroGrads = ModuleParameters.unflattened(model.trainableParameters().flattened().map { ($0.0, MLXArray.zeros(like: $0.1)) })
        for step in 1 ... 4 {
            try runner.step(model: model, gradients: zeroGrads, completedStep: step)
        }
        let finalRanks = Array(runner.schedule.allocatedRanks.values)
        #expect(finalRanks.reduce(0, +) == finalRanks.count * 2)
        #expect(finalRanks.contains { $0 < 4 })
    }
}
