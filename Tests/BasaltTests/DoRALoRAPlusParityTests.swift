import ArgumentParser
import CryptoKit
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

@Suite("DoRA rsLoRA, QuantizedLRPolicy auto-detection, and CLI/MCP/Compose parity (#1132)")
struct DoRASurfaceAndPolicyTests {
    @Test("AdapterScalePolicy resolves rsLoRA, standard alpha/r, unset default 10.0, and rejects non-positive alpha")
    func scalePolicyMath() throws {
        #expect(try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: nil, useRSLoRA: false) == 10.0)
        #expect(try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: 32, useRSLoRA: false) == 2.0)
        #expect(try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: 32, useRSLoRA: true) == 8.0)
        #expect(try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: nil, useRSLoRA: true) == 8.0)
        #expect(throws: BasaltError.self) { _ = try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: 0, useRSLoRA: false) }
        #expect(throws: BasaltError.self) { _ = try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: -4, useRSLoRA: true) }
        #expect(throws: BasaltError.self) { _ = try AdapterScalePolicy.resolveScale(rank: 16, loraAlpha: .nan, useRSLoRA: false) }
        #expect(throws: BasaltError.self) { _ = try AdapterScalePolicy.resolveScale(rank: 0, loraAlpha: 16, useRSLoRA: false) }
    }

    @Test("QuantizedLRPolicy resolves explicit vs detected bits and warns on unscaled quantized LoRA+")
    func quantizedBitResolutionAndWarning() throws {
        #expect(QuantizedLRPolicy.resolvedBitWidth(explicitBits: 8, detectedBits: 4) == 8)
        #expect(QuantizedLRPolicy.resolvedBitWidth(explicitBits: nil, detectedBits: 4) == 4)
        #expect(QuantizedLRPolicy.resolvedBitWidth(explicitBits: nil, detectedBits: nil) == nil)

        let warning = QuantizedLRPolicy.unscaledQuantizedLoRAPlusWarning(
            learningRate: 1e-4, loraPlusRatio: 16, explicitWeightBits: nil, detectedWeightBits: 4
        )
        #expect(warning?.contains("--quantized-base-bits 4") == true)
        #expect(QuantizedLRPolicy.unscaledQuantizedLoRAPlusWarning(
            learningRate: 1e-4, loraPlusRatio: 16, explicitWeightBits: 4, detectedWeightBits: 4
        ) == nil)
        #expect(QuantizedLRPolicy.unscaledQuantizedLoRAPlusWarning(
            learningRate: 1e-5, loraPlusRatio: 16, explicitWeightBits: nil, detectedWeightBits: 4
        ) == nil)
        #expect(QuantizedLRPolicy.unscaledQuantizedLoRAPlusWarning(
            learningRate: 1e-4, loraPlusRatio: 16, explicitWeightBits: nil, detectedWeightBits: nil
        ) == nil)

        let dense = try TinyModel.make(.qwen3Small)
        #expect(TrainingOptimizerFactory.detectedQuantizedBits(in: dense) == nil)
        MLXNN.quantize(model: dense, groupSize: 32, bits: 4, mode: .affine)
        #expect(TrainingOptimizerFactory.detectedQuantizedBits(in: dense) == 4)
    }

    @Test("CLI TrainSubcommand and DistillSubcommand resolve --lora-alpha, --rslora, --quantized-base-bits, and reject conflicts")
    func cliParsingAndRefusals() throws {
        let trainCmd = try TrainSubcommand.parse([
            "org/model", "--dataset", "local.jsonl", "--adapter-method", "dora",
            "--rank", "16", "--lora-alpha", "32", "--rslora", "--lora-plus-ratio", "16", "--quantized-base-bits", "4",
        ])
        #expect(try trainCmd.adapter.resolveMethod(fallbackRank: trainCmd.rank) == .dora(rank: 16, scale: 8.0))
        #expect(trainCmd.optimizerOptions.loraPlusRatio == 16)
        #expect(trainCmd.quantizedBaseBits == 4)

        let impliedCmd = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--rank", "16", "--lora-alpha", "32"])
        #expect(try impliedCmd.adapter.resolveMethod(fallbackRank: impliedCmd.rank) == .lora(rank: 16, scale: 2.0))

        let spectralCmd = try TrainSubcommand.parse([
            "org/model", "--dataset", "local.jsonl", "--adapter-init", "pissa", "--rank", "16", "--lora-alpha", "32", "--rslora",
        ])
        let spectralMode = try spectralCmd.spectral.resolveCustomMode(adapter: spectralCmd.adapter, fallbackRank: spectralCmd.rank)
        #expect(spectralMode == .spectral(rank: 16, scale: 8.0, initMethod: .pissa, layers: nil))

        let distillCmd = try DistillSubcommand.parse([
            "org/model", "--prompts", "p.jsonl", "--teacher-url", "http://127.0.0.1:8080/v1", "--teacher-model", "t",
            "--adapter-method", "dora", "--rank", "16", "--lora-alpha", "32", "--rslora",
            "--lora-plus-ratio", "16", "--quantized-base-bits", "4", "--learning-rate", "0.0004",
        ])
        #expect(try distillCmd.adapter.resolveMethod(fallbackRank: distillCmd.rank) == .dora(rank: 16, scale: 8.0))
        #expect(distillCmd.quantizedBaseBits == 4)

        for badArgs in [
            ["org/model", "--dataset", "local.jsonl", "--lora-alpha", "0"],
            ["org/model", "--dataset", "local.jsonl", "--adapter-method", "oft", "--rslora"],
            ["org/model", "--dataset", "local.jsonl", "--adapter-method", "phm", "--lora-alpha", "16"],
            ["org/model", "--dataset", "local.jsonl", "--adapter-method", "vera", "--rslora"],
        ] {
            #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(badArgs) }
        }
        #expect(throws: (any Error).self) {
            _ = try DistillSubcommand.parse([
                "org/model", "--prompts", "p.jsonl", "--teacher-url", "http://127.0.0.1:8080/v1",
                "--teacher-model", "t", "--quantized-base-bits", "1",
            ])
        }
    }

    @Test("MCP TrainRequest and DistillRequest parse loraPlusRatio, loraAlpha, useRSLoRA, and quantizedBaseBits")
    func mcpSurfacesAndSchema() throws {
        let trainReq = try TrainRequest(mcp: [
            "heldOut": ["Hi"], "adapterMethod": "dora", "rank": 16, "loraAlpha": 32.0, "useRSLoRA": true, "loraPlusRatio": 16.0,
        ])
        #expect(trainReq.method == .dora(rank: 16, scale: 8.0))
        #expect(trainReq.effectiveOptimizerOptions.loraPlusRatio == 16.0)

        let distillReq = try DistillRequest(mcp: [
            "prompts": "p.jsonl", "teacherUrl": "http://127.0.0.1:8080/v1", "teacherModel": "t",
            "heldOut": ["Hi"], "adapterMethod": "dora", "rank": 16, "loraAlpha": 32.0, "useRSLoRA": true,
            "loraPlusRatio": 8.0, "learningRate": 4e-4, "quantizedBaseBits": 4,
        ])
        #expect(distillReq.method == .dora(rank: 16, scale: 8.0))
        #expect(distillReq.effectiveOptimizerOptions.loraPlusRatio == 8.0)
        #expect(distillReq.quantizedBaseBits == 4)
        #expect(abs(distillReq.learningRate - 1e-5) < 1e-9)

        #expect(ResearchTool.trainProperties["loraPlusRatio"] != nil)
        #expect(ResearchTool.trainProperties["loraAlpha"] != nil)
        #expect(ResearchTool.trainProperties["useRSLoRA"] != nil)
        #expect(ResearchTool.distillProperties["quantizedBaseBits"] != nil)

        #expect(throws: MCPFailure.self) { _ = try TrainRequest(mcp: ["heldOut": ["Hi"], "loraPlusRatio": 0]) }
        #expect(throws: MCPFailure.self) { _ = try TrainRequest(mcp: ["heldOut": ["Hi"], "loraAlpha": -1]) }
        #expect(throws: MCPFailure.self) { _ = try TrainRequest(mcp: ["heldOut": ["Hi"], "adapterMethod": "oft", "useRSLoRA": true]) }
    }

    @Test("Compose v2 parses optimizer, lora_plus_ratio, quantized_base_bits, lora_alpha, and use_rslora")
    func composeV2AdapterFields() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "compose-loraplus-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        try Data(#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}"#.utf8)
            .write(to: scratch.appending(component: "c.jsonl"))
        let yamlURL = scratch.appending(component: "basalt.yaml")
        let yaml = """
        version: 2
        name: dora-loraplus
        models:
          qwen:
            source: ./tiny
        adapters:
          specialist:
            base: qwen
            method: dora
            rank: 16
            lora_alpha: 32
            use_rslora: true
            optimizer: soap
            lora_plus_ratio: 16
            quantized_base_bits: 4
            learning_rate: 0.0004
            corpus:
              source: ./c.jsonl
              max_rows: 4
        pipeline:
          answer:
            model: qwen
        """
        try Data(yaml.utf8).write(to: yamlURL)
        let spec = try ComposeFile.load(yamlURL.path, context: ComposeContext())
        #expect(spec.issues.isEmpty)
        let adapter = try #require(spec.adapters["specialist"])
        #expect(adapter.method == .dora(rank: 16, scale: 8.0))
        #expect(adapter.optimizer == .soap)
        #expect(adapter.loraPlusRatio == 16)
        #expect(adapter.quantizedBaseBits == 4)
        let trainReq = adapter.trainRequest(composeName: spec.name, adapterName: "specialist", home: scratch)
        #expect(trainReq.optimizer == .soap)
        #expect(trainReq.effectiveOptimizerOptions.loraPlusRatio == 16)
        #expect(trainReq.quantizedBaseBits == 4)
        #expect(abs(trainReq.learningRate - 1e-5) < 1e-9)

        let badURL = scratch.appending(component: "bad.yaml")
        let badYAML = yaml.replacingOccurrences(of: "    lora_alpha: 32", with: "    scale: 10\n    lora_alpha: 32")
        try Data(badYAML.utf8).write(to: badURL)
        #expect(throws: (any Error).self) {
            _ = try ComposeFile.load(badURL.path, context: ComposeContext())
        }
    }
}

@Suite("QDoRA algebraic norm oracle, NVFP4 globalScale lift, and LoRA+ optimizer/checkpoint parity (#1132, #228)", .serialized)
struct DoRAQDoRANVFP4Tests {
    @Test("QDoRALinear algebraic zero-dequant norm matches direct FP32 dequantized norm within 1e-5 across affine, MXFP4, and NVFP4")
    func algebraicNormParityAcrossQuantModes() throws {
        let baseWeight = withRandomState(MLXRandom.RandomState(seed: 11320)) {
            MLXRandom.normal([32, 64], dtype: .float32) * Float(0.35)
        }
        let bias = withRandomState(MLXRandom.RandomState(seed: 11321)) {
            MLXRandom.normal([32], dtype: .float32) * Float(0.1)
        }
        let x = withRandomState(MLXRandom.RandomState(seed: 11322)) {
            MLXRandom.normal([3, 64], dtype: .float32)
        }
        let cases: [(groupSize: Int, mode: QuantizationMode, globalScale: MLXArray?)] = [
            (32, .affine, nil),
            (32, .mxfp4, nil),
            (16, .nvfp4, MLXArray(Float(2.5))),
        ]
        for entry in cases {
            let qLinear = QuantizedLinear(
                weight: baseWeight, bias: bias, groupSize: entry.groupSize,
                bits: 4, mode: entry.mode, globalScale: entry.globalScale
            )
            let qdora = QDoRALinear(linear: qLinear, rank: 4, scale: 6.0, dropout: 0.0)
            let (a, b, m) = try withRandomState(MLXRandom.RandomState(seed: 11323)) {
                let a = MLXRandom.normal([64, 4], dtype: .float32) * Float(0.25)
                let b = MLXRandom.normal([4, 32], dtype: .float32) * Float(0.25)
                let m = MLXRandom.uniform(low: 0.5, high: 2.0, [32], dtype: .float32)
                try qdora.update(parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b, "m": m]), verify: [])
                return (a, b, m)
            }
            let deq = dequantized(
                qLinear.weight, scales: qLinear.scales, biases: qLinear.biases,
                groupSize: entry.groupSize, bits: 4, mode: entry.mode,
                globalScale: entry.globalScale, dtype: .float32
            )
            let adapted = deq + Float(6.0) * matmul(b.T.asType(.float32), a.T.asType(.float32))
            let directNorm = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
            let algebraicNorm = qdora.adaptedRowNorm()
            eval(directNorm, algebraicNorm)
            let normDiff = MLX.abs(algebraicNorm - directNorm).max().item(Float.self)
            #expect(normDiff < 1e-5, "mode=\(entry.mode) normDiff=\(normDiff)")

            let out = qdora(x).asType(.float32)
            let scaleVec = (m.asType(.float32) / directNorm).reshaped([1, -1])
            let refOut = matmul(x, adapted.T) * scaleVec + bias
            eval(out, refOut)
            let outDiff = MLX.abs(out - refOut).max().item(Float.self)
            #expect(outDiff < 1e-4, "mode=\(entry.mode) outDiff=\(outDiff)")

            let fused = try #require(qdora.fused() as? QuantizedLinear)
            #expect((fused.globalScale != nil) == (entry.globalScale != nil))
            let reverted = try #require(qdora.reverted() as? QuantizedLinear)
            #expect((reverted.globalScale != nil) == (entry.globalScale != nil))
        }
    }

    @Test("DoRALinear and QDoRALinear keep zero-row weights finite via 1e-8 clamp and preserve BF16 output under FP16 input")
    func zeroRowAndMixedDTypeGuards() throws {
        let zeroLinear = Linear(weight: MLXArray.zeros([8, 32], dtype: .bfloat16))
        let dora = DoRALinear(linear: zeroLinear, rank: 2, scale: 4.0, dropout: 0.0)
        let xHalf = MLXArray.ones([2, 32], dtype: .float16)
        let doraOut = dora(xHalf)
        eval(doraOut)
        #expect(doraOut.dtype == .bfloat16)
        let doraOutFinite = doraOut.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(doraOutFinite)
        let doraFused = try #require(dora.fused() as? Linear)
        eval(doraFused.weight)
        let doraFusedFinite = doraFused.weight.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(doraFusedFinite)

        let qZero = QuantizedLinear(weight: MLXArray.zeros([8, 32], dtype: .float32), bias: nil, groupSize: 32, bits: 4, mode: .affine)
        let qdora = QDoRALinear(linear: qZero, rank: 2, scale: 4.0, dropout: 0.0)
        let qOut = qdora(MLXArray.ones([2, 32], dtype: .float32))
        eval(qOut)
        let qOutFinite = qOut.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(qOutFinite)
    }

    @Test("NVFP4 globalScale QuantizedLinear is restorable, runs QDoRA and QLoRA, updates parameters, and reverts bit-identically on TinyModel.raon1Mini (#1132, #228)")
    func nvfp4Raon1MiniLiftAndRevert() throws {
        let tokens = MLXArray([Int32(1), 5, 9, 13], [1, 4])
        for method in [AdapterMethod.lora(rank: 4, scale: 8.0), .dora(rank: 4, scale: 8.0)] {
            let model = try TinyModel.make(.raon1Mini)
            quantizeNVFP4Linears(in: model)
            let beforeBits = snapshotUInt32(model)
            let baseLogits = model(tokens, cache: nil).asType(.float32)
            eval(baseLogits)

            let configuration = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0, 2], method: method)
            if case .lora(let loraCfg) = configuration {
                #expect(loraCfg.loraParameters.rank == 4)
            }
            let hasQuantizedGlobalScale = model.namedModules().contains { _, module in
                (module as? QuantizedLinear)?.globalScale != nil
            }
            #expect(hasQuantizedGlobalScale)
            if case .dora = method {
                #expect(model.namedModules().contains { $0.1 is QDoRALinear })
            } else {
                #expect(model.namedModules().contains { $0.1 is QLoRALinear })
            }

            let step0 = model(tokens, cache: nil).asType(.float32)
            eval(step0)
            #expect(MLX.abs(step0 - baseLogits).max().item(Float.self) < 1e-2)

            let optimizer = TrainingOptimizerFactory.make(.adamw, learningRate: 5e-3)
            let targets = MLXArray([Int32(5), 9, 13, 17], [1, 4])
            let gradFn = valueAndGrad(model: model as Module) { _, arrays in
                [crossEntropy(logits: model(arrays[0], cache: nil).asType(.float32), targets: arrays[1], reduction: .mean)]
            }
            let (vals, grads) = gradFn(model as Module, [tokens, targets])
            optimizer.update(model: model as Module, gradients: grads)
            eval(model, optimizer, vals)
            #expect(vals[0].item(Float.self).isFinite)

            _ = PHMAdapterApplicator.revert(in: model)
            #expect(snapshotUInt32(model) == beforeBits)
            let afterRevert = model(tokens, cache: nil).asType(.float32)
            eval(afterRevert)
            #expect(MLX.abs(afterRevert - baseLogits).max().item(Float.self) == 0)
        }
    }

    private func quantizeNVFP4Linears(in model: Module) {
        var updates: [(String, Module)] = []
        for (path, module) in model.namedModules() where !path.isEmpty {
            guard ObjectIdentifier(type(of: module)) == ObjectIdentifier(Linear.self),
                  let linear = module as? Linear,
                  linear.shape.1.isMultiple(of: 16),
                  path.hasPrefix("model.layers.") else { continue }
            let global = MLX.maximum(MLX.abs(linear.weight.asType(.float32)).max(), MLXArray(Float(1e-6)))
            let quantized = QuantizedLinear(
                weight: linear.weight, bias: linear.bias, groupSize: 16,
                bits: 4, mode: .nvfp4, globalScale: global
            )
            #expect(MLXInferenceEngine.restorable(quantized))
            updates.append((path, quantized))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)
    }

    private func snapshotUInt32(_ model: Module) -> [String: [UInt32]] {
        let flat = model.parameters().flattened()
        eval(flat.map(\.1))
        var out: [String: [UInt32]] = [:]
        for (key, array) in flat where array.dtype == .uint32 {
            out[key] = array.asArray(UInt32.self)
        }
        return out
    }
}

@Suite("DoRA + LoRA+ optimizer routing and checkpoint resume parity across AdamW, Muon, MuonClip, and SOAP (#1132, #228)", .serialized, .timeLimit(.minutes(2)))
struct DoRALoRAPlusCheckpointTests {
    @Test("DoRA magnitude m stays in slow group while lora_b updates lambda times faster across AdamW, Muon, MuonClip, and SOAP")
    func doraMagnitudeSlowRoutingAndMismatch() throws {
        let base = Linear(weight: MLXArray.ones([8, 8], dtype: .float32))
        let dora = DoRALinear(linear: base, rank: 4, scale: 2.0, dropout: 0.0)
        try dora.update(parameters: ModuleParameters.unflattened([
            "lora_a": MLXArray.zeros([8, 4], dtype: .float32),
            "lora_b": MLXArray.zeros([4, 8], dtype: .float32),
            "m": MLXArray.zeros([8], dtype: .float32),
        ]), verify: [])
        let grads = ModuleParameters.unflattened([
            "lora_a": MLXArray.ones([8, 4], dtype: .float32),
            "lora_b": MLXArray.ones([4, 8], dtype: .float32),
            "m": MLXArray.ones([8], dtype: .float32),
        ])
        for kind in TrainingOptimizerKind.allCases {
            var opts = TrainingOptimizerOptions(kind: kind, weightDecay: 0.0)
            opts.loraPlusRatio = 16.0
            let optimizer = TrainingOptimizerFactory.make(options: opts, learningRate: 1e-3)
            let layer = DoRALinear(linear: base, rank: 4, scale: 2.0, dropout: 0.0)
            try layer.update(parameters: dora.trainableParameters(), verify: [])
            optimizer.update(model: layer, gradients: grads)
            eval(layer, optimizer)
            let stateShapes = Dictionary(uniqueKeysWithValues: optimizer.state().flattened().map { ($0.0, $0.1.shape) })
            let trainableShapes = Dictionary(uniqueKeysWithValues: layer.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
            #expect(AdapterCheckpoint.mismatch(
                weights: trainableShapes, optimizer: stateShapes, trainable: trainableShapes,
                kind: kind, soapMaxPrecondDim: opts.soapMaxPrecondDim, loraPlusRatio: 16.0
            ) == nil)
            #expect(AdapterCheckpoint.mismatch(
                weights: trainableShapes, optimizer: stateShapes, trainable: trainableShapes,
                kind: kind, soapMaxPrecondDim: opts.soapMaxPrecondDim, loraPlusRatio: 1.0
            ) != nil)
            switch kind {
            case .adamw:
                break
            case .muon, .muonclip:
                #expect(stateShapes["states.1.states.1.m.m"] == [8])
                #expect(stateShapes["states.0.states.0.lora_b"] != nil)
            case .soap:
                #expect(stateShapes["states.1.states.1.m.m"] == [8])
                #expect(stateShapes["states.0.states.0.lora_b.m"] != nil)
            case .galore, .qgalore:
                #expect(stateShapes["states.1.states.1.m.m"] == [8])
                #expect(stateShapes["states.0.states.0.lora_b.m_data"] != nil)
            }
            let slowBaseline = DoRALinear(linear: base, rank: 4, scale: 2.0, dropout: 0.0)
            try slowBaseline.update(parameters: dora.trainableParameters(), verify: [])
            let slowOpt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: kind, weightDecay: 0.0), learningRate: 1e-3)
            slowOpt.update(model: slowBaseline, gradients: grads)
            eval(slowBaseline, slowOpt)
            let slowParams = Dictionary(uniqueKeysWithValues: slowBaseline.trainableParameters().flattened())
            let slowMVal = MLX.abs(try #require(slowParams["m"])).mean().item(Float.self)

            let params = Dictionary(uniqueKeysWithValues: layer.trainableParameters().flattened())
            let aVal = MLX.abs(try #require(params["lora_a"])).mean().item(Float.self)
            let bVal = MLX.abs(try #require(params["lora_b"])).mean().item(Float.self)
            let mVal = MLX.abs(try #require(params["m"])).mean().item(Float.self)
            #expect(abs(bVal / aVal - 16.0) < 1e-2)
            #expect(abs(mVal - slowMVal) < 1e-6)
        }
    }

    @Test("DoRA + LoRA+ checkpoint/resume matches uninterrupted run across AdamW, Muon, and SOAP", arguments: [
        (TrainingOptimizerKind.adamw, Float(4.0)),
        (.adamw, Float(16.0)),
        (.muon, Float(16.0)),
        (.soap, Float(16.0)),
    ])
    func doraLoRAPlusResumeParity(kind: TrainingOptimizerKind, ratio: Float) async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "loraplus-resume-\(kind.rawValue)-\(Int(ratio))-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let (fullDir, resumeDir) = (scratch.appending(component: "full"), scratch.appending(component: "resumed"))
        let copied = Mutex(false)
        let snapshot = StepLease(enter: {
            let source = AdapterCheckpoint.directory(in: fullDir)
            if PreemptibleTrainingTests.savedStep(fullDir) == 2, !copied.withLock({ $0 }) {
                try? FileManager.default.createDirectory(at: resumeDir, withIntermediateDirectories: true)
                try? FileManager.default.copyItem(at: source, to: AdapterCheckpoint.directory(in: resumeDir))
                copied.withLock { $0 = true }
            }
            return 0
        }, leave: { _ in })

        let fullReq = makeRequest(output: fullDir, kind: kind, ratio: ratio, resume: false)
        let fullRun = try await runDistill(engine, fullReq, lease: snapshot)

        var badRatioReq = makeRequest(output: resumeDir, kind: kind, ratio: 2.0, resume: true)
        badRatioReq.resume = true
        await #expect(throws: BasaltError.self) {
            _ = try await runDistill(engine, badRatioReq)
        }

        let resumeReq = makeRequest(output: resumeDir, kind: kind, ratio: ratio, resume: true)
        let resumedRun = try await runDistill(engine, resumeReq)
        #expect(resumedRun.resumedAt == 2)
        #expect(resumedRun.losses == fullRun.losses)
        #expect(resumedRun.nllAfter == fullRun.nllAfter)

        let fullWeights = try loadArrays(url: fullDir.appending(component: "adapters.safetensors"))
        let resumedWeights = try loadArrays(url: resumeDir.appending(component: "adapters.safetensors"))
        #expect(Set(fullWeights.keys) == Set(resumedWeights.keys))
        for (key, value) in fullWeights {
            let other = try #require(resumedWeights[key])
            #expect(MLX.abs(value.asType(.float32) - other.asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test("DoRA + LoRA+ with MuonClip QKClip converges and checkpoints cleanly on TinyModel.qwen3")
    func doraLoRAPlusMuonClip() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "loraplus-clip-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "run")
        let req = makeRequest(output: outDir, kind: .muonclip, ratio: 16.0, resume: false)
        let run = try await runDistill(engine, req)
        #expect(run.losses.count == 4)
        #expect((run.losses.last ?? .infinity) < (run.losses.first ?? 0))
        #expect(run.qkClipCurve?.count == 4)
    }

    private func makeRequest(
        output: URL,
        kind: TrainingOptimizerKind,
        ratio: Float,
        resume: Bool
    ) -> DistillRequest {
        var req = DistillRequest(
            prompts: "",
            teacher: TeacherSpec(url: "https://teacher.invalid/v1", model: "teacher"),
            gate: GateRequest(heldOut: ["Hello."])
        )
        req.iterations = kind == .muonclip ? 4 : 6
        req.rank = 4
        req.method = .dora(rank: 4, scale: 8.0)
        req.learningRate = 2e-3
        req.maxSeqLen = 256
        req.batchSize = 2
        req.checkpointEvery = 2
        req.optimizer = kind
        var opts = TrainingOptimizerOptions(kind: kind)
        opts.loraPlusRatio = ratio
        req.optimizerOptions = opts
        req.output = output.path
        req.resume = resume
        return req
    }

    private func runDistill(
        _ engine: MLXInferenceEngine,
        _ request: DistillRequest,
        lease: StepLease? = nil
    ) async throws -> DistillRun {
        let dir = request.resume
            ? URL(fileURLWithPath: try #require(request.output))
            : try await engine.reservedDirectory(request.output)
        let method = MLXInferenceEngine.configuredMethod(explicit: request.method, fallbackRank: request.rank)
        let steps = try await engine.adapterSteps(layers: request.layers, method: method, lease: lease, what: "distillation")
        return try await MLXInferenceEngine.distillAdapter(
            PreemptibleTrainingTests.train,
            heldOut: PreemptibleTrainingTests.heldOut,
            request: request,
            directory: dir,
            steps: steps
        )
    }
}

@Suite("Real-model DoRA Quality Suite reference export (#1132)", .serialized)
struct RealModelDoRAQualityTests {
    private static let env = ProcessInfo.processInfo.environment

    @Test(
        "Exports QualityReference JSONL from live DoRA-adapted model when BASALT_E2E_1132_REF_OUT is set",
        .enabled(if: env["BASALT_E2E_1132_REF_OUT"] != nil && env["BASALT_E2E_1132_MODEL_PATH"] != nil && env["BASALT_E2E_1132_ADAPTER_PATH"] != nil)
    )
    func exportLiveDoRAQualityReference() async throws {
        let outPath = try #require(Self.env["BASALT_E2E_1132_REF_OUT"])
        let modelPath = try #require(Self.env["BASALT_E2E_1132_MODEL_PATH"])
        let adapterPath = try #require(Self.env["BASALT_E2E_1132_ADAPTER_PATH"])
        var cfg = EngineConfiguration.standard
        cfg.promptCacheBytes = 0
        let engine = MLXInferenceEngine(cfg)
        try await engine.load(modelPath: modelPath)
        _ = try await engine.applyAdapter(.directory(adapterPath), gate: nil)
        let container = try #require(await engine.container)
        let sha = QualityReference.tokenizerSha(modelDirectory: URL(fileURLWithPath: modelPath)) ?? "unknown"
        let prompts = [
            "The capital of France is",
            "Water freezes at 0 degrees",
            "In Python, a list comprehension looks like",
            "The three primary colors are",
            "To sort an array in Swift, call",
            "Newton's second law states that force equals",
            "An HTTP 404 status code means",
            "The binary representation of 15 is",
            "A hash table provides average lookup time of",
            "The boiling point of water at sea level is",
            "In JSON, keys must always be enclosed in",
            "The derivative of x squared with respect to x is",
            "A prime number is an integer greater than one that",
            "TCP guarantees reliable ordered delivery using",
            "Explain why DoRA separates magnitude and direction:",
            "Why does LoRA+ scale the B matrix learning rate?",
        ]
        var lines: [Data] = []
        for (idx, text) in prompts.enumerated() {
            let row = try await Self.buildRow(id: "giga-\(idx)", prompt: text, tokenizerSha: sha, container: container)
            lines.append(try JSONEncoder().encode(row))
        }
        let jsonl = lines.map { String(decoding: $0, as: UTF8.self) }.joined(separator: "\n") + "\n"
        let outURL = URL(fileURLWithPath: outPath)
        try Data(jsonl.utf8).write(to: outURL)
        let refSha = QualityReference.sha256(of: outURL)
        let meta = QualityReferenceMeta(model: "ai-sage/GigaEdge-LLM+DoRA", revision: nil, k: 8, promptSetSha256: sha, referenceSha256: refSha)
        let metaURL = QualityReference.metaURL(for: outURL)
        try JSONEncoder().encode(meta).write(to: metaURL)
    }

    private static func buildRow(
        id: String,
        prompt: String,
        tokenizerSha: String,
        container: ModelContainer
    ) async throws -> QualityReferenceRow {
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let promptTokens = context.tokenizer.encode(text: prompt, addSpecialTokens: true)
            var cont: [Int] = []
            for _ in 0 ..< 16 {
                let ids = promptTokens + cont
                var stepState: LMOutput.State?
                let logits = MLXInferenceEngine.forward(context, probe: nil, ids, cache: try context.model.newCache(parameters: nil), state: &stepState)[0, -1]
                cont.append(Int(argMax(logits, axis: -1).item(Int32.self)))
            }
            let seq = promptTokens + cont
            var fullState: LMOutput.State?
            let allLogits = MLXInferenceEngine.forward(context, probe: nil, seq, cache: try context.model.newCache(parameters: nil), state: &fullState)[0]
            let logp = LogitDrift.normalizedLogProbabilities(allLogits)
            let vocab = logp.dim(-1)
            let flat = logp.asArray(Float.self)
            var topkIds: [[Int]] = []
            var topkLogprobs: [[Float]] = []
            var tokenLogprob: [Float] = []
            for pos in 0 ..< cont.count {
                let slice = Array(flat[((promptTokens.count - 1 + pos) * vocab) ..< ((promptTokens.count + pos) * vocab)])
                let top = Array(slice.indices.sorted { slice[$0] > slice[$1] }.prefix(8))
                topkIds.append(top)
                topkLogprobs.append(top.map { slice[$0] })
                tokenLogprob.append(slice[cont[pos]])
            }
            return QualityReferenceRow(
                id: id, model: "ai-sage/GigaEdge-LLM+DoRA", revision: "local", tokenizerSha: tokenizerSha, category: "all",
                promptTokens: promptTokens, continuationTokens: cont, topkIds: topkIds, topkLogprobs: topkLogprobs, tokenLogprob: tokenLogprob
            )
        }
    }
}
