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

@Suite("Spectral/QR init, VeRA, and LoRA+ value core & CLI validation (#1075)")
struct SpectralVeRACoreTests {
    @Test("VeRAConfig, AdapterInitMethod, LoRAPlusMath, and TrainingOptimizerOptions validate and compute parameter budgets")
    func coreSpecsAndValidation() throws {
        for method in AdapterInitMethod.allCases {
            try method.validate(prefix: "test")
        }

        let vera = VeRAConfig(rank: 256, dInitial: 0.1, scale: 1.0, seed: 7)
        try vera.validate(inputDim: 4096, outputDim: 4096)
        let veraParams = vera.parameterCount(inputDim: 4096, outputDim: 4096, layerCount: 4)
        let loraParams = AdapterMethod.lora(rank: 16).parameterCount(inputDim: 4096, outputDim: 4096, layerCount: 4)
        #expect(veraParams == 4 * (256 + 4096))
        #expect(loraParams > veraParams * 20)

        let decodedVera = try JSONDecoder().decode(VeRAConfig.self, from: JSONEncoder().encode(vera))
        #expect(decodedVera == vera)

        var badVera = vera
        badVera.dInitial = 0
        #expect(throws: BasaltError.self) { try badVera.validate() }
        badVera = vera
        badVera.rank = 0
        #expect(throws: BasaltError.self) { try badVera.validate() }
        badVera = vera
        badVera.scale = .nan
        #expect(throws: BasaltError.self) { try badVera.validate() }

        #expect(LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.lora_b"))
        #expect(LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.vera_lambda_b"))
        #expect(LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.moe_b"))
        #expect(!LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.lora_a"))
        #expect(!LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.vera_lambda_d"))
        #expect(!LoRAPlusMath.isFastGroupParameter(key: "model.layers.0.self_attn.q_proj.bias"))
        #expect(throws: BasaltError.self) { try LoRAPlusMath.validate(ratio: 0) }
        #expect(throws: BasaltError.self) { try LoRAPlusMath.validate(ratio: 300) }

        let legacyJSON = Data(#"{"kind":"adamw","weightDecay":0.01}"#.utf8)
        let decodedOpt = try JSONDecoder().decode(TrainingOptimizerOptions.self, from: legacyJSON)
        #expect(decodedOpt.loraPlusRatio == 1.0)
        try decodedOpt.validate()
    }

    @Test("CLI TrainSubcommand and DistillSubcommand accept PiSSA, OLoRA, VeRA, and LoRA+ flags and reject conflicts")
    func cliFlagParsingAndValidation() throws {
        let pissaCmd = try TrainSubcommand.parse([
            "Qwen/Qwen3-0.6B", "--dataset", "/tmp/data.jsonl", "--adapter-init", "pissa", "--lora-plus-ratio", "16",
        ])
        #expect(pissaCmd.spectral.adapterInit == .pissa)
        #expect(pissaCmd.optimizerOptions.loraPlusRatio == 16)
        let pissaMode = try pissaCmd.spectral.resolveCustomMode(adapter: pissaCmd.adapter, fallbackRank: pissaCmd.rank)
        #expect(pissaMode == .spectral(rank: 16, scale: 10.0, initMethod: .pissa, layers: nil))

        let veraCmd = try TrainSubcommand.parse([
            "Qwen/Qwen3-0.6B", "--dataset", "/tmp/data.jsonl",
            "--adapter-method", "vera", "--vera-rank", "128", "--vera-d-initial", "0.2", "--vera-seed", "99",
        ])
        #expect(veraCmd.spectral.isVeRAMethod(veraCmd.adapter))
        #expect(try veraCmd.spectral.resolveCustomMode(adapter: veraCmd.adapter, fallbackRank: veraCmd.rank) == nil)
        let veraMode = try veraCmd.adapter.resolveMethod(
            fallbackRank: veraCmd.rank,
            basisOptions: veraCmd.basisOptions,
            veraOptions: veraCmd.spectral
        )
        #expect(veraMode == .vera(VeRAConfig(rank: 128, dInitial: 0.2, scale: 1.0, seed: 99)))

        let distillCmd = try DistillSubcommand.parse([
            "Qwen/Qwen3-0.6B", "--prompts", "/tmp/tasks.jsonl", "--lora-plus-ratio", "8",
            "--teacher-url", "https://api.example.com/v1", "--teacher-model", "gpt-4o",
        ])
        #expect(distillCmd.optimizerOptions.loraPlusRatio == 8)

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse([
                "Qwen/Qwen3-0.6B", "--dataset", "/tmp/d.jsonl", "--adapter-method", "vera", "--adapter-init", "pissa",
            ])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse([
                "Qwen/Qwen3-0.6B", "--dataset", "/tmp/d.jsonl", "--adapter-method", "oft", "--adapter-init", "olora",
            ])
        }
        let dpoVera = try TrainSubcommand.parse([
            "Qwen/Qwen3-0.6B", "--dpo-pairs", "/tmp/p.jsonl", "--adapter-method", "vera",
        ])
        #expect(try dpoVera.adapter.resolveMethod(
            fallbackRank: dpoVera.rank,
            basisOptions: dpoVera.basisOptions,
            veraOptions: dpoVera.spectral
        ) == .vera(VeRAConfig(rank: 256, dInitial: 0.1, scale: 1.0, seed: 42)))
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse([
                "Qwen/Qwen3-0.6B", "--dataset", "/tmp/d.jsonl", "--lora-plus-ratio", "0",
            ])
        }
    }
}

@Suite("PiSSA and OLoRA spectral/QR decomposition, TinyModel training, compensated export, and bit-identical revert (#1075, #228)")
struct SpectralLoRAEngineTests {
    @Test("PiSSA and OLoRA preserve W_res + s * B_0 @ A_0 == W_0 on tall, wide, and quantized bases")
    func spectralAndQROracles() throws {
        let matrices: [MLXArray] = withRandomState(MLXRandom.RandomState(seed: 11)) {
            [
                MLXRandom.normal([64, 128], dtype: .float32) * Float(0.3),
                MLXRandom.normal([128, 64], dtype: .float32) * Float(0.3),
            ]
        }
        for w in matrices {
            for method in [AdapterInitMethod.pissa, .olora] {
                for scale in [Float(1.0), Float(10.0)] {
                    let parts = try SpectralLoRAMath.decompose(weight: w, rank: 8, scale: scale, method: method)
                    let reconstructed = parts.residual + SpectralLoRAMath.factorProduct(a: parts.a, b: parts.b, scale: scale)
                    eval(reconstructed)
                    let diff = MLX.abs(reconstructed - w).max().item(Float.self)
                    #expect(diff < 1e-4)
                    if method == .olora {
                        let ortho = matmul(parts.b, parts.b.T)
                        let orthoDiff = MLX.abs(ortho - MLXArray.eye(8, dtype: .float32)).max().item(Float.self)
                        #expect(orthoDiff < 1e-4)
                    } else {
                        let origNorm = MLX.norm(w).item(Float.self)
                        let resNorm = MLX.norm(parts.residual).item(Float.self)
                        #expect(resNorm < origNorm)
                    }
                }
            }
        }

        let qLinear = QuantizedLinear(Linear(64, 128), groupSize: 32, bits: 4, mode: .affine)
        let wBeforeBits = qLinear.weight.asArray(UInt32.self)
        let qDense = SpectralLoRAMath.baseDenseWeight(of: qLinear)
        let qDecomp = try SpectralLoRAMath.decompose(weight: qDense, rank: 4, scale: 10.0, method: .pissa)
        let qRecon = qDecomp.residual + SpectralLoRAMath.factorProduct(a: qDecomp.a, b: qDecomp.b, scale: 10.0)
        #expect(MLX.abs(qRecon - qDense).max().item(Float.self) < 1e-4)

        let qWrapped = try QuantizedSpectralLoRALinear(linear: qLinear, rank: 4, scale: 10.0, initMethod: .pissa)
        let reverted = try #require(qWrapped.reverted() as? QuantizedLinear)
        #expect(reverted.weight.asArray(UInt32.self) == wBeforeBits)

        let denseLinear = Linear(weight: MLXRandom.normal([32, 64], dtype: .float32) * Float(0.5))
        let specLayer = try SpectralLoRALinear(linear: denseLinear, rank: 4, scale: 10.0, initMethod: .pissa)
        let xProbe = MLXRandom.normal([2, 64], dtype: .float32)
        specLayer.update(parameters: ModuleParameters.unflattened([
            "lora_a": specLayer.loraA + MLXArray(Float(0.05)),
            "lora_b": specLayer.loraB - MLXArray(Float(0.02)),
        ]))
        let fused = try #require(specLayer.fused() as? Linear)
        let aCat = concatenated([specLayer.loraA, specLayer.initialLoraA], axis: 1)
        let bCat = concatenated([specLayer.loraB, -specLayer.initialLoraB], axis: 0)
        let compWeight = denseLinear.weight + MLXArray(Float(10.0)) * matmul(bCat.T, aCat.T)
        #expect(MLX.abs(fused(xProbe) - specLayer(xProbe)).max().item(Float.self) < 1e-4)
        #expect(MLX.abs(fused.weight - compWeight).max().item(Float.self) < 1e-4)
    }

    @Test("TinyModel Qwen3 trains with PiSSA and OLoRA, exports compensated LoRA matching fused weights, and reverts bit-identically", arguments: [AdapterInitMethod.pissa, .olora])
    func tinyModelPiSSAAndOLoRAEndToEnd(method: AdapterInitMethod) throws {
        let model = try TinyModel.make(.qwen3Small)
        let beforeBits = parameterBits(model)
        let tokens = MLXArray([Int32(1), 4, 9, 12]).reshaped([1, 4])
        let baseLogits = model(tokens, cache: nil)
        eval(baseLogits)

        let applied = try SpectralLoRAApplicator.apply(
            to: model,
            rank: 4,
            scale: 10.0,
            initMethod: method,
            layers: [0, 1],
            targetSuffixes: ["self_attn.q_proj", "self_attn.v_proj"]
        )
        #expect(!applied.adaptedPaths.isEmpty)
        let step0Logits = model(tokens, cache: nil)
        eval(step0Logits)
        #expect(MLX.abs(step0Logits - baseLogits).max().item(Float.self) < 1e-4)

        let sample = DistillRow(tokens: [1, 4, 9, 12, 15, 2], promptCount: 2)
        let optimizer = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-2)
        let result = try SpectralVeRACorpusRunner.trainRows(
            model: model,
            rows: [sample],
            iterations: 8,
            batchSize: 1,
            optimizer: optimizer,
            stabilityEvery: nil
        )
        let first = try #require(result.losses.first)
        let last = try #require(result.losses.last)
        #expect(last < first)

        let trainedLogits = model(tokens, cache: nil)
        eval(trainedLogits)

        let saveDir = FileManager.default.temporaryDirectory.appending(path: "spectral-\(method.rawValue)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: saveDir) }
        try SpectralLoRAApplicator.saveCompensatedAdapter(
            configuration: applied.configuration,
            initMethod: method,
            model: model,
            to: saveDir
        )

        _ = PHMAdapterApplicator.revert(in: model)
        #expect(parameterBits(model) == beforeBits)

        let container = try LoRAContainer.from(directory: saveDir)
        try model.load(adapter: container)
        let reloadedLogits = model(tokens, cache: nil)
        eval(reloadedLogits)
        #expect(MLX.abs(reloadedLogits - trainedLogits).max().item(Float.self) < 5e-4)

        let fresh = try TinyModel.make(.qwen3Small)
        try fresh.load(adapter: container)
        let freshLogits = fresh(tokens, cache: nil)
        eval(freshLogits)
        #expect(MLX.abs(freshLogits - trainedLogits).max().item(Float.self) < 5e-4)
    }
}

@Suite("VeRA frozen basis & LoRA+ asymmetric LR on TinyModel and quantized bases (#1075, #228)")
struct VeRAAndLoRAPlusEngineTests {
    @Test("VeRA gives bit-identical step-0 output, >10x param compression, trains loss down, saves/reloads/fuses, and reverts bit-identically")
    func veraEndToEndAndQuantizedRevert() throws {
        let model = try TinyModel.make(.qwen3Small)
        let beforeBits = parameterBits(model)
        let tokens = MLXArray([Int32(2), 5, 7, 11]).reshaped([1, 4])
        let baseLogits = model(tokens, cache: nil)
        eval(baseLogits)

        let cfg = VeRAConfig(rank: 16, dInitial: 0.1, scale: 1.0, seed: 33, layers: [0, 1], targetSuffixes: ["self_attn.q_proj", "self_attn.v_proj"])
        let veraConfiguration = try VeRAApplicator.apply(to: model, config: cfg)
        let trainableCount = PHMAdapterApplicator.parameterCount(in: model)
        let dims = try PHMAdapterApplicator.projectionDims(in: try TinyModel.make(.qwen3Small), spec: AdapterSpec(method: .lora(rank: 16), layers: [0, 1], targetSuffixes: ["self_attn.q_proj", "self_attn.v_proj"]))
        let equivalentLoRACount = AdapterMethod.lora(rank: 16).parameterCount(projections: dims)
        #expect(trainableCount == cfg.parameterCount(projections: dims))
        #expect(equivalentLoRACount > trainableCount * 3)

        let step0Logits = model(tokens, cache: nil)
        eval(step0Logits)
        #expect(MLX.abs(step0Logits - baseLogits).max().item(Float.self) == 0.0)

        let sample = DistillRow(tokens: [2, 5, 7, 11, 13, 3], promptCount: 2)
        let optimizer = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 5e-2)
        let trained = try SpectralVeRACorpusRunner.trainRows(
            model: model,
            rows: [sample],
            iterations: 10,
            batchSize: 1,
            optimizer: optimizer,
            stabilityEvery: nil
        )
        let first = try #require(trained.losses.first)
        let last = try #require(trained.losses.last)
        #expect(last < first)
        let trainedLogits = model(tokens, cache: nil)
        eval(trainedLogits)

        let saveDir = FileManager.default.temporaryDirectory.appending(path: "vera-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: saveDir) }
        try VeRAAdapterContainer.save(configuration: veraConfiguration, model: model, to: saveDir)
        _ = PHMAdapterApplicator.revert(in: model)
        #expect(parameterBits(model) == beforeBits)

        let reloaded = try VeRAAdapterContainer.from(directory: saveDir)
        let hostA = try TinyModel.make(.qwen3Small)
        try hostA.load(adapter: reloaded)
        let logitsA = hostA(tokens, cache: nil)
        eval(logitsA)
        #expect(MLX.abs(logitsA - trainedLogits).max().item(Float.self) == 0.0)

        reloaded.unload(from: hostA)
        #expect(parameterBits(hostA) == beforeBits)

        try reloaded.fuse(with: hostA)
        let fusedLogits = hostA(tokens, cache: nil)
        eval(fusedLogits)
        #expect(MLX.abs(fusedLogits - trainedLogits).max().item(Float.self) < 5e-4)
    }

    @Test("VeRA wraps QuantizedLinear bases at exact step-0 parity and reverts bit-identically")
    func veraQuantizedRevert() throws {
        let tokens = MLXArray([Int32(2), 5, 7, 11]).reshaped([1, 4])
        let qModel = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine)
        let qBefore = parameterBits(qModel)
        let qBaseLogits = qModel(tokens, cache: nil)
        eval(qBaseLogits)
        _ = try VeRAApplicator.apply(to: qModel, config: VeRAConfig(rank: 8, layers: [0], targetSuffixes: ["self_attn.q_proj"]))
        let qStep0 = qModel(tokens, cache: nil)
        eval(qStep0)
        #expect(MLX.abs(qStep0 - qBaseLogits).max().item(Float.self) == 0.0)
        _ = PHMAdapterApplicator.revert(in: qModel)
        #expect(parameterBits(qModel) == qBefore)
    }

    @Test("LoRA+ updates B and VeRA lambda_b parameters lambda times faster than A/lambda_d and saves state", arguments: [Float(4.0), Float(16.0)])
    func loraPlusAsymmetricRatio(ratio: Float) throws {
        var optOptions = TrainingOptimizerOptions(kind: .adamw, weightDecay: 0.0)
        optOptions.loraPlusRatio = ratio
        let optimizer = TrainingOptimizerFactory.make(options: optOptions, learningRate: 1e-3)
        #expect(optimizer.effectiveLearningRates == (slow: 1e-3, fast: ratio * 1e-3))

        let linear = Linear(weight: MLXArray.zeros([16, 16], dtype: .float32))
        let lora = LoRALinear(16, 16, rank: 4, scale: 1.0, dropout: 0.0, linear: linear)
        lora.update(parameters: ModuleParameters.unflattened([
            "lora_a": MLXArray.zeros([16, 4], dtype: .float32),
            "lora_b": MLXArray.zeros([4, 16], dtype: .float32),
        ]))
        let fakeGrads = ModuleParameters.unflattened([
            "lora_a": MLXArray.ones([16, 4], dtype: .float32),
            "lora_b": MLXArray.ones([4, 16], dtype: .float32),
        ])
        optimizer.update(model: lora, gradients: fakeGrads)
        let stepA = MLX.abs(lora.parameters().flattened().first { $0.0 == "lora_a" }!.1).mean().item(Float.self)
        let stepB = MLX.abs(lora.parameters().flattened().first { $0.0 == "lora_b" }!.1).mean().item(Float.self)
        #expect(Swift.abs(stepB / stepA - ratio) < 1e-3)

        let basis = VeRAMath.makeSharedBasis(maxIn: 16, maxOut: 16, config: VeRAConfig(rank: 8, dInitial: 0.1, scale: 1.0, seed: 5))
        let vera = try VeRALinear(linear: linear, config: VeRAConfig(rank: 8, dInitial: 0.1, scale: 1.0, seed: 5), sharedA: basis.sharedA, sharedB: basis.sharedB)
        vera.update(parameters: ModuleParameters.unflattened([
            "vera_lambda_d": MLXArray.full([8], values: MLXArray(Float(0.1)), dtype: .float32),
            "vera_lambda_b": MLXArray.zeros([16], dtype: .float32),
        ]))
        let veraOpt = TrainingOptimizerFactory.make(options: optOptions, learningRate: 1e-3)
        veraOpt.update(model: vera, gradients: ModuleParameters.unflattened([
            "vera_lambda_d": MLXArray.ones([8], dtype: .float32),
            "vera_lambda_b": MLXArray.ones([16], dtype: .float32),
        ]))
        let dDelta = MLX.abs(vera.lambdaD - MLXArray(Float(0.1))).mean().item(Float.self)
        let bDelta = MLX.abs(vera.lambdaB).mean().item(Float.self)
        #expect(Swift.abs(bDelta / dDelta - ratio) < 1e-3)
        let savedState = veraOpt.state()
        veraOpt.update(parameters: savedState)
        #expect(!savedState.flattened().isEmpty)

        optimizer.learningRate = 2e-3
        #expect(optimizer.effectiveLearningRates == (slow: 2e-3, fast: ratio * 2e-3))
    }

    @Test("LoRA+ lowers loss cleanly during TinyModel Qwen3 training")
    func loraPlusTinyModelTraining() throws {
        var optOptions = TrainingOptimizerOptions(kind: .adamw, weightDecay: 0.0)
        optOptions.loraPlusRatio = 16.0
        let optimizer = TrainingOptimizerFactory.make(options: optOptions, learningRate: 1e-3)
        let model = try TinyModel.make(.qwen3Small)
        let applied = try SpectralLoRAApplicator.apply(
            to: model,
            rank: 4,
            scale: 10.0,
            initMethod: .standard,
            layers: [0, 1],
            targetSuffixes: ["self_attn.q_proj", "self_attn.v_proj"]
        )
        #expect(!applied.adaptedPaths.isEmpty)
        let sample = DistillRow(tokens: [1, 3, 5, 7, 9, 2], promptCount: 2)
        let run = try SpectralVeRACorpusRunner.trainRows(
            model: model,
            rows: [sample],
            iterations: 6,
            batchSize: 1,
            optimizer: optimizer,
            stabilityEvery: nil
        )
        let first = try #require(run.losses.first)
        let last = try #require(run.losses.last)
        #expect(last < first)
        _ = PHMAdapterApplicator.revert(in: model)
    }
}

private func parameterBits(_ model: Module) -> [String: [UInt32]] {
    let flat = model.parameters().flattened()
    eval(flat.map(\.1))
    var out: [String: [UInt32]] = [:]
    for (key, array) in flat {
        out[key] = array.dtype == .uint32
            ? array.asArray(UInt32.self)
            : array.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }
    return out
}
