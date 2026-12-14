import ArgumentParser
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

@Suite("Deployment-Aligned Multi-Grid STE, QAD & QARL Training (#1130)", .serialized)
struct QATAndQARLTests {
    @Test("QATFakeQuantizer reduces STE MSE loss across Affine, NF4, MXFP4, NVFP4, and MACaQ grids")
    func multiGridSTEDecreasesLoss() throws {
        let grids: [QATGridSpec] = [
            QATGridSpec(kind: .affine, bits: 2, groupSize: 32),
            QATGridSpec(kind: .affine, bits: 3, groupSize: 32),
            QATGridSpec(kind: .affine, bits: 4, groupSize: 32),
            QATGridSpec(kind: .affine, bits: 8, groupSize: 32),
            QATGridSpec(kind: .nf4, bits: 4, groupSize: 32),
            QATGridSpec(kind: .mxfp4, bits: 4, groupSize: 32),
            QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16),
            QATGridSpec(kind: .macaqAffine, bits: 4, groupSize: 32, hadamardBlock: 32),
            QATGridSpec(kind: .macaqMXFP4, bits: 4, groupSize: 32, hadamardBlock: 32),
            QATGridSpec(kind: .macaqLearnedLevels, bits: 4, groupSize: 32, hadamardBlock: 32),
        ]
        for (idx, grid) in grids.enumerated() {
            let rng = MLXRandom.RandomState(seed: UInt64(100 + idx))
            let trueW = MLXRandom.normal([16, 64], key: rng).asType(.float32) * 0.25
            let x = MLXRandom.normal([24, 64], key: rng).asType(.float32)
            let target = matmul(x, trueW.transposed())
            var w = trueW + MLXRandom.normal([16, 64], key: rng).asType(.float32) * 0.15
            eval(trueW, x, target, w)

            var firstLoss: Float = 0
            var lastLoss: Float = 0
            for step in 0 ..< 16 {
                let out = QATFakeQuantizer.qatStep(weight: w, input: x, target: target, grid: grid, learningRate: 0.08)
                w = out.updatedWeight
                if step == 0 { firstLoss = out.loss }
                lastLoss = out.loss
            }
            #expect(firstLoss.isFinite && lastLoss.isFinite && lastLoss < firstLoss * 0.7, "Grid \(grid.kind)")
        }
    }

    @Test("Activation STE w4a8 matches CPU FP8 E4M3 reference and w4a4 preserves finite STE gradients")
    func activationSTEParityAndGradients() throws {
        let rng = MLXRandom.RandomState(seed: 77)
        let x = MLXRandom.normal([2, 64], key: rng).asType(.float32) * 2.0
        eval(x)

        let dq8 = QATFakeQuantizer.fakeQuantizeActivation(x, mode: .w4a8)
        eval(dq8)
        let row0 = x[0, 0 ..< 32].asArray(Float.self)
        let cpu0 = BasaltMetalSubstrate.cpuFP8E4M3QuantDequantBlock32(row0)
        let gpu0 = dq8[0, 0 ..< 32].asArray(Float.self)
        for i in 0 ..< 32 {
            #expect(abs(gpu0[i] - cpu0[i]) < 1e-4)
        }

        for mode in [QATActivationMode.w4a16, .w4a8, .w4a4] {
            let fn = valueAndGrad { (arrs: [MLXArray]) -> [MLXArray] in
                let act = QATFakeQuantizer.fakeQuantizeActivation(arrs[0], mode: mode)
                return [(act * act).sum()]
            }
            let (vals, grads) = fn([x])
            eval(vals[0], grads[0])
            #expect(vals[0].item(Float.self).isFinite)
            #expect(abs(grads[0]).sum().item(Float.self) > 0)
        }
    }

    @Test("QATSteLinear and QATSteSwitchLinear match packed forward logits and greedy tokens across Qwen3.5, Gemma4 MoE, and Raon1 Mini")
    func steWrapperForwardParityAcrossFamilies() throws {
        for family in [TinyModel.Family.qwen35, .gemma4Moe, .raon1Mini] {
            let model = try TinyModel.make(family)
            let root = model as Module
            quantize(model: root, groupSize: 32, bits: 4, mode: .affine) { _, mod in
                if let lin = mod as? Linear, !(mod is Quantized) {
                    return lin.shape.1.isMultiple(of: 32)
                }
                if let sw = mod as? SwitchLinear, !(mod is Quantized) {
                    let w = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())["weight"]
                    return w?.dim(2).isMultiple(of: 32) == true
                }
                return false
            }
            MLXInferenceEngine.settle(root)
            eval(root)

            let input = MLXArray([Int32(1), 5, 11, 19])[.newAxis]
            let refLogits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
            eval(refLogits)
            let refTokens = argMax(refLogits, axis: -1).asArray(Int32.self)

            var swaps: [(String, Module)] = []
            for (path, mod) in root.namedModules() {
                guard PVTuner.textBlockIndex(path) != nil else { continue }
                if let ste = QATSteLinear(wrapping: mod) {
                    swaps.append((path, ste))
                } else if let sw = QATSteSwitchLinear(wrapping: mod, maxExperts: 16) {
                    swaps.append((path, sw))
                }
            }
            #expect(!swaps.isEmpty, "Expected STE wrappers for \(family)")
            for (path, wrapper) in swaps { try PVTuner.swapModule(path, with: wrapper, in: root) }
            MLXInferenceEngine.settle(root)

            let steLogits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
            eval(steLogits)
            let steTokens = argMax(steLogits, axis: -1).asArray(Int32.self)
            let initDiff = abs(refLogits - steLogits).max().item(Float.self)
            #expect(initDiff < 0.15, "\(family) initDiff=\(initDiff)")
            #expect(steTokens == refTokens)

            for (path, wrapper) in swaps {
                let repacked = (wrapper as? QATSteLinear)?.repackedLayer()
                    ?? (wrapper as? QATSteSwitchLinear)?.repackedLayer()
                    ?? wrapper
                try PVTuner.swapModule(path, with: repacked, in: root)
            }
            MLXInferenceEngine.settle(root)
            let repackedLogits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
            eval(repackedLogits)
            let repackedTokens = argMax(repackedLogits, axis: -1).asArray(Int32.self)
            let packedDiff = abs(repackedLogits - steLogits).max().item(Float.self)
            #expect(packedDiff < 1e-4, "\(family) packedDiff=\(packedDiff)")
            #expect(repackedTokens == steTokens)
        }
    }
}

@Suite("Deployment-Aligned QAT Conversion & QAD/QARL Training (#1130)", .serialized)
struct QATConversionAndTrainingTests {
    @Test("QADLossMath computes non-negative finite Forward KL, Reverse KL, and JSD with zero self-loss")
    func qadLossFormulations() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens: [Int32] = [1, 2, 3, 4, 5, 6]
        let input = MLXArray(tokens)[.newAxis]
        let logits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
        let lse = logSumExp(logits, axis: -1, keepDims: true)
        let topK = 16
        let topIdx = argPartition(-logits, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let topVal = takeAlong(logits, topIdx, axis: -1) - lse
        eval(topIdx, topVal)
        let batch = PVTeacherBatch(
            tokens: tokens, topIDs: topIdx.asArray(Int32.self), topLogprobs: topVal.asArray(Float.self),
            seqLen: tokens.count, topK: topK)

        for kind in QADLossKind.allCases {
            let selfKL = QADLossMath.meanLoss(model, batches: [batch], kind: kind)
            #expect(selfKL.isFinite && selfKL >= 0 && selfKL < 1e-4)
        }
    }

    @Test("UniversalModelConverter runs windowed STE QAT refinement for NVFP4/MXFP4/MACaQ and lossless round-trip to BF16")
    func endToEndQATRefineAndRoundTrip() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "qat-conv-\(UUID().uuidString)")
        let denseDir = rootDir.appending(component: "dense")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: denseDir.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as! [String: Any]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: denseDir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: denseDir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: denseDir.appending(component: "tokenizer.json"))

        let corpus = String(repeating: "ab a b ab ", count: 48)
        let targets: [(String, QuantizationTarget)] = [
            ("nvfp4", .nvfp4),
            ("mxfp4", .mxfp4),
            ("macaq", .macaqAffine(bits: 3, groupSize: 32)),
        ]
        for (tag, target) in targets {
            let outDir = rootDir.appending(component: "out-\(tag)")
            var req = ModelConversionRequest(source: denseDir.path, outputId: "local/t-\(tag)", target: target, stream: false)
            req.qatRefine = true
            req.qatSteps = 4
            req.qatLoss = .forwardKL
            req.hadamardBlock = 32
            req.calibrationText = corpus
            let res = try await UniversalModelConverter.convertToDirectory(
                request: req, sourceURL: denseDir, outputURL: outDir) { _ in }
            let qatSummary = try #require(res.qat)
            #expect(qatSummary.valKLAfter <= qatSummary.valKLBefore + 1e-6)
            #expect(qatSummary.acceptedWindows + qatSummary.rolledBackWindows > 0)

            let recoveredDir = rootDir.appending(component: "bf16-\(tag)")
            let rtReq = ModelConversionRequest(source: outDir.path, outputId: "local/rt-\(tag)", target: .denseBF16, stream: false)
            _ = try await UniversalModelConverter.convertToDirectory(
                request: rtReq, sourceURL: outDir, outputURL: recoveredDir) { _ in }
            let rtCfgData = try Data(contentsOf: recoveredDir.appending(component: "config.json"))
            let rtCfg = try JSONSerialization.jsonObject(with: rtCfgData) as! [String: Any]
            #expect(rtCfg[QATDirectoryRefiner.configKey] == nil)
        }
    }

    @Test("QATDirectoryRefiner rolls back poisoned window updates and preserves baseline logits")
    func monotoneKLRollbackOnPoisonedStep() throws {
        let model = try TinyModel.make(.qwen3Small)
        let root = model as Module
        quantize(model: root, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            mod is Linear && !(mod is Quantized)
        }
        eval(root)

        let tokens: [Int32] = [1, 2, 3, 4, 5, 6]
        let input = MLXArray(tokens)[.newAxis]
        let baselineLogits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
        eval(baselineLogits)

        let targetLogits = baselineLogits + MLXArray(Float(0.25))
        let lse = logSumExp(targetLogits, axis: -1, keepDims: true)
        let topK = 16
        let topIdx = argPartition(-targetLogits, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let topVal = takeAlong(targetLogits, topIdx, axis: -1) - lse
        eval(topIdx, topVal)
        let batch = PVTeacherBatch(
            tokens: tokens, topIDs: topIdx.asArray(Int32.self), topLogprobs: topVal.asArray(Float.self),
            seqLen: tokens.count, topK: topK)

        var badCfg = QATRefineConfig(stepsPerWindow: 4, learningRate: 1.0)
        badCfg.windowBlocks = 1
        badCfg.maxGradNorm = 100.0
        badCfg.calibrationBatches = 2
        badCfg.seqLen = tokens.count
        let summary = try QATDirectoryRefiner.refine(model, train: [batch], val: [batch], config: badCfg)
        #expect(summary.rolledBackWindows > 0)
        #expect(summary.valKLAfter <= summary.valKLBefore + 1e-6)
        let afterLogits = model(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
        eval(afterLogits)
        if summary.acceptedWindows == 0 {
            #expect(abs(afterLogits - baselineLogits).max().item(Float.self) < 1e-5)
        }
    }

    @Test("QARL integration on TinyModel.qwen35 runs DAPO and DPO with STE and restores base weights on exit")
    func qarlIntegrationOnTinyQwen35() async throws {
        let container = try TinyModel.container(.qwen35)
        let beforeLogits: MLXArray = await container.performEvaluating(nonSendable: ()) { context, _ in
            let root = context.model as Module
            quantize(model: root, groupSize: 32, bits: 4, mode: .affine) { _, mod in
                guard let lin = mod as? Linear, !(mod is Quantized) else { return false }
                return lin.shape.1.isMultiple(of: 32)
            }
            MLXInferenceEngine.settle(root)
            eval(root)
            let refInput = MLXArray([Int32(2), 4, 6, 8])[.newAxis]
            let out = context.model(LMInput.Text(tokens: refInput), cache: nil, state: nil).logits[0].asType(.float32)
            eval(out)
            return out
        }

        let tempRoot = FileManager.default.temporaryDirectory.appending(path: "qarl-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        try await verifyDAPOQARL(container: container, beforeLogits: beforeLogits, outDir: tempRoot.appending(component: "grpo-out"))
        try await verifyDPOQARL(container: container, beforeLogits: beforeLogits, tempRoot: tempRoot)
    }

    private func verifyDAPOQARL(container: ModelContainer, beforeLogits: MLXArray, outDir: URL) async throws {
        var grpoCfg = GRPOConfig.dapo(groupSize: 4, rounds: 1, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 42)
        grpoCfg.rank = 4
        grpoCfg.layers = [0, 1]
        grpoCfg.qat = QATTrainConfig(targetSpec: "nvfp4", activationMode: .w4a16, qarlEnabled: true)
        grpoCfg.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        let grpoTasks = TrainingTask.arithmetic(count: 3, seed: 42)
        let report = try await container.performEvaluating(nonSendable: ()) { [grpoCfg, grpoTasks] context, _ in
            var seen = 0
            let res = try GRPOTrainer.train(tasks: grpoTasks, config: grpoCfg, directory: outDir, family: nil, context: context) { _, _ in
                seen += 1
                return (seen % 2 == 0) ? 1.0 : 0.0
            }
            #expect(!(context.model as Module).namedModules().contains { $0.1 is LoRALayer })
            return res
        }
        #expect(report.meanKL.isFinite && !report.losses.isEmpty && report.losses.allSatisfy { $0.isFinite })
        let after = await Self.probeLogits(container)
        #expect(abs(after - beforeLogits).max().item(Float.self) < 1e-5)
    }

    private func verifyDPOQARL(container: ModelContainer, beforeLogits: MLXArray, tempRoot: URL) async throws {
        let pairsPath = tempRoot.appending(component: "pairs.jsonl")
        try Data("{\"prompt\":\"Hello\",\"chosen\":\"world\",\"rejected\":\"xyz\"}\n".utf8).write(to: pairsPath)
        var dpoCfg = OfflineDPOConfig(pairsPath: pairsPath.path, beta: 0.1, iterations: 2, learningRate: 1e-3, batchSize: 1, maxSeqLen: 32)
        dpoCfg.rank = 4
        dpoCfg.layers = [0, 1]
        dpoCfg.maxSharpeningTax = 1.0
        dpoCfg.minEntropy = 0.0
        dpoCfg.gate = nil
        dpoCfg.qat = QATTrainConfig(targetSpec: "mxfp4", activationMode: .w4a8, qarlEnabled: true)
        let dpoOut = tempRoot.appending(component: "dpo-out")
        let report = try await container.performEvaluating(nonSendable: ()) { [dpoCfg] context, _ in
            let res = try OfflineDPOTrainer.train(
                pairs: [PreferencePair(prompt: "Hello", chosen: "world", rejected: "xyz")],
                config: dpoCfg, directory: dpoOut, family: nil, context: context)
            #expect(!(context.model as Module).namedModules().contains { $0.1 is LoRALayer })
            return res
        }
        #expect(report.losses.count == 2 && report.losses.allSatisfy { $0.isFinite })
        let after = await Self.probeLogits(container)
        #expect(abs(after - beforeLogits).max().item(Float.self) < 1e-5)
    }

    private static func probeLogits(_ container: ModelContainer) async -> MLXArray {
        await container.performEvaluating(nonSendable: ()) { context, _ in
            let refInput = MLXArray([Int32(2), 4, 6, 8])[.newAxis]
            let out = context.model(LMInput.Text(tokens: refInput), cache: nil, state: nil).logits[0].asType(.float32)
            eval(out)
            return out
        }
    }

    @Test("QAD distillation step trains QATAdapterLinear with finite gradients and fuses cleanly")
    func qadDistillStepAndFuse() async throws {
        let container = try TinyModel.container(.qwen3Small)
        let rows = [DistillRow(tokens: [1, 2, 3, 4, 5, 6], promptCount: 2)]
        let examples = try await QATAdapterApplicator.collectQADExamples(rows: rows, teacherSpec: nil, studentContainer: container)
        #expect(examples.count == 1)

        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let root = context.model as Module
            let qat = QATTrainConfig(targetSpec: "nvfp4", activationMode: .w4a8, qadEnabled: true, qadLoss: .jsd, qadAlpha: 0.5)
            let config = try MLXInferenceEngine.attachConfiguredAdapter(to: root, layers: [0], method: .lora(rank: 4, scale: 10.0))
            defer { _ = PHMAdapterApplicator.revert(in: root) }
            let wrapped = try QATAdapterApplicator.apply(to: root, config: qat, adapterScale: QATAdapterApplicator.scale(for: config))
            #expect(!wrapped.isEmpty)
            let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-3)
            let loss0 = try QATAdapterApplicator.qadDistillStep(examples, index: 0, optimizer: opt, model: context.model, qat: qat)
            let loss1 = try QATAdapterApplicator.qadDistillStep(examples, index: 1, optimizer: opt, model: context.model, qat: qat)
            #expect(loss0.isFinite && loss1.isFinite)
            let firstAdapter = root.namedModules().compactMap { $0.1 as? QATAdapterLinear }.first
            #expect(firstAdapter?.fused() is Linear)
        }
    }
}

extension QATConversionAndTrainingTests {
    @Test("CLI flags and REST endpoints validate QAT/QAD/QARL options and refuse unsupported targets")
    func cliAndRESTQATParity() async throws {
        let convCmd = try ConvertSubcommand.parse([
            "org/model", "--to", "nvfp4", "--qad", "--qat-steps", "12",
            "--qat-loss", "reverse-kl", "--qat-act-mode", "w4a8", "--out", "/tmp/out",
        ])
        #expect(convCmd.qatRefine && convCmd.qat.qatSteps == 12 && convCmd.qat.qatLoss == .reverseKL && convCmd.qat.qatActMode == .w4a8)

        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "dense:bf16", "--qat-refine", "--out", "/tmp/out"])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "gaugerope", "--qat-refine", "--out", "/tmp/out"])
        }

        let trainRL = try TrainSubcommand.parse([
            "org/model", "--grpo", "--dapo", "--qarl", "--qat-target", "nvfp4", "--qat-act-mode", "w4a4",
        ])
        #expect(trainRL.qatOptions.qarl && trainRL.qatOptions.qatTarget == "nvfp4" && trainRL.qatOptions.qatActMode == .w4a4)

        let trainSFT = try TrainSubcommand.parse([
            "org/model", "--dataset", "nemotron:code", "--qad", "--qad-loss", "jsd", "--qad-alpha", "0.3",
        ])
        #expect(trainSFT.qatOptions.qad && trainSFT.qatOptions.qadLoss == .jsd && trainSFT.qatOptions.qadAlpha == 0.3)

        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/src&target=nvfp4&qat_refine=true",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.supportsQAT && plan.target == "nvfp4")
            }

            let badReq = try JSONEncoder().encode(ModelConversionRequest(
                source: "org/src", outputId: "local/bad", target: .denseBF16, stream: false))
            var badWithQAT = try JSONDecoder().decode(ModelConversionRequest.self, from: badReq)
            badWithQAT.qatRefine = true
            let badBody = try JSONEncoder().encode(badWithQAT)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: badBody)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    @Test("Checkpointed QATAdapterLinear VJP matches uncheckpointed STE grads and directoryWeightBytes resolves symlinks")
    func checkpointedAdapterVJPAndSymlinkBytes() throws {
        let rng = MLXRandom.RandomState(seed: 19)
        let base = QuantizedLinear(
            weight: MLXRandom.normal([64, 64], key: rng).asType(.bfloat16) * 0.1,
            bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let lora = try #require(LoRALinear.from(linear: base, rank: 4, scale: 8.0) as? QLoRALinear)
        let a = MLXRandom.normal([64, 4], key: rng).asType(.bfloat16) * 0.05
        let b = MLXRandom.normal([4, 64], key: rng).asType(.bfloat16) * 0.05
        lora.update(parameters: ModuleParameters.unflattened([("lora_a", a), ("lora_b", b)]))
        let grid = QATGridSpec(kind: .affine, bits: 4, groupSize: 32)
        let qatLayer = try #require(QATAdapterLinear(wrapping: lora, scale: 8.0, grid: grid))
        let x = MLXRandom.normal([2, 6, 64], key: rng).asType(.bfloat16)
        eval(qatLayer, x)

        let vg = valueAndGrad(model: qatLayer) { mod, arrs in
            let y = mod(arrs[0])
            return [(y * y).mean()]
        }
        let (vals, grads) = vg(qatLayer, [x])
        eval(vals, grads)
        let flatGrads = Dictionary(uniqueKeysWithValues: grads.flattened())
        let gA = try #require(flatGrads["lora_a"])
        let gB = try #require(flatGrads["lora_b"])

        let wBase = stopGradient(QATLayerCodec.dequantizeDense(base, dtype: .bfloat16))
        let refVG = valueAndGrad({ (arrs: [MLXArray]) -> [MLXArray] in
            let wEff = wBase + MLXArray(Float(8.0), dtype: .bfloat16) * matmul(arrs[1].T, arrs[0].T)
            let wHat = QATFakeQuantizer.fakeQuantize(wEff, grid: grid, scaleDType: base.scales.dtype)
            let y = matmul(x, wHat.T)
            return [(y * y).mean()]
        }, argumentNumbers: [0, 1])
        let (_, refGrads) = refVG([a, b])
        eval(refGrads)
        #expect(abs(gA.asType(.float32) - refGrads[0].asType(.float32)).max().item(Float.self) < 1e-3)
        #expect(abs(gB.asType(.float32) - refGrads[1].asType(.float32)).max().item(Float.self) < 1e-3)

        let uncachedY = qatLayer(x)
        let cachedY = QATAdapterApplicator.withCachedInference(in: qatLayer) { qatLayer(x) }
        let fusedMod = try #require(qatLayer.fused() as? QuantizedLinear)
        let fusedY = fusedMod(x)
        eval(uncachedY, cachedY, fusedY)
        #expect(abs(cachedY.asType(.float32) - fusedY.asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(abs(cachedY.asType(.float32) - uncachedY.asType(.float32)).max().item(Float.self) < 0.25)

        let tmp = FileManager.default.temporaryDirectory.appending(path: "qat-sym-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let blob = tmp.appending(component: "blob.bin")
        try Data(repeating: 7, count: 4096).write(to: blob)
        try FileManager.default.createSymbolicLink(at: tmp.appending(component: "model.safetensors"), withDestinationURL: blob)
        #expect(UniversalSourceReader.directoryWeightBytes(tmp) == 4096)
    }
}
