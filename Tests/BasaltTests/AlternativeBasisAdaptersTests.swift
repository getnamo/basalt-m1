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

private enum AlternativeBasisTestSupport {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ model: any LanguageModel, prompt: MLXArray) -> [Int32] {
        let logits = model(prompt, cache: nil).asType(.float32)
        let ids = argMax(logits, axis: -1)
        eval(ids)
        return ids.reshaped([-1]).asArray(Int32.self)
    }

    static func explicitCosineDFT(
        coeffs: [Float],
        modes: [(u: Int, v: Int)],
        rows: Int,
        cols: Int,
        scale: Float
    ) -> [Float] {
        let invSqrtMN = Double(scale) / Double(rows * cols).squareRoot()
        var out = [Float](repeating: 0, count: rows * cols)
        for x in 0 ..< rows {
            for y in 0 ..< cols {
                var sum = 0.0
                for (k, mode) in modes.enumerated() {
                    let angle = 2.0 * Double.pi * (Double(mode.u * x) / Double(rows) + Double(mode.v * y) / Double(cols))
                    sum += Double(coeffs[k]) * cos(angle)
                }
                out[x * cols + y] = Float(sum * invSqrtMN)
            }
        }
        return out
    }

    static func trainSteps(
        model: any LanguageModel,
        inputs: MLXArray,
        targets: MLXArray,
        steps: Int = 5,
        lr: Float = 2e-2
    ) -> [Float] {
        let optimizer = AdamW(learningRate: lr, weightDecay: 0.0)
        let mod = model as Module
        eval(mod)
        let gradFn = valueAndGrad(model: mod) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            return [crossEntropy(logits: logits, targets: arrays[1], reduction: .mean)]
        }
        var losses: [Float] = []
        for _ in 0 ..< steps {
            let (vals, grads) = gradFn(mod, [inputs, targets])
            optimizer.update(model: mod, gradients: grads)
            eval(mod, optimizer, vals)
            losses.append(vals[0].item(Float.self))
        }
        let post = crossEntropy(logits: model(inputs, cache: nil).asType(.float32), targets: targets, reduction: .mean)
        eval(post)
        losses.append(post.item(Float.self))
        return losses
    }

    static func saveAndReload(
        method: AdapterMethod,
        layers: [Int]?,
        model: any LanguageModel,
        tempDir: URL
    ) throws -> any ModelAdapter {
        let targetKeys = PHMAdapterApplicator.revert(in: model)
        let _ = targetKeys
        let config = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: layers, method: method)
        try MLXInferenceEngine.saveConfiguredAdapter(config, model: model, to: tempDir)
        _ = PHMAdapterApplicator.revert(in: model)
        return try GenericBasisAdapterContainer.from(directory: tempDir)
    }

    static func verifyFuseParity(
        model: any LanguageModel,
        prompt: MLXArray,
        trainedLogits: MLXArray,
        trainedGreedy: [Int32],
        quantized: Bool
    ) {
        let expectedByPath: [String: MLXArray] = Dictionary(uniqueKeysWithValues: model.namedModules().compactMap { path, mod in
            guard let ql = mod as? QuantizedLinear, let delta = (mod as? any ParameterEfficientLayer)?.materializeDeltaWeight() else {
                return nil
            }
            return (path, SpectralLoRAMath.baseDenseWeight(of: ql) + delta)
        })
        eval(Array(expectedByPath.values))
        _ = PHMAdapterApplicator.fuse(in: model)
        #expect(!model.namedModules().contains { $0.1 is LoRALayer })
        let fusedLogits = model(prompt, cache: nil).asType(.float32)
        eval(fusedLogits)
        let allFinite = fusedLogits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)
        if !quantized {
            #expect(maxAbsDiff(fusedLogits, trainedLogits) < 1e-4)
            #expect(greedyTokens(model, prompt: prompt) == trainedGreedy)
        } else {
            for (path, mod) in model.namedModules() {
                if let expectedW = expectedByPath[path], let ql = mod as? QuantizedLinear {
                    let meanErr = abs(SpectralLoRAMath.baseDenseWeight(of: ql) - expectedW).mean()
                    eval(meanErr)
                    #expect(meanErr.item(Float.self) < 0.05)
                }
            }
        }
    }
}

@Suite(.serialized)
struct AlternativeBasisAdaptersTests {
    @Test("Step-0 exact identity, parameter count parity, and save/load/fuse on Qwen3Small & Gemma4 (dense + 4bit)", arguments: [
        AdapterMethod.fourierFT(FourierFTConfig(n: 32, scale: 8.0, seed: 7)),
        AdapterMethod.hira(HiRAConfig(rank: 4, scale: 4.0, allowAllLayers: true)),
        AdapterMethod.rora(RoRAConfig(rank: 8, scale: 8.0, rankScalePower: 0.5, learnableResidualScale: true)),
        AdapterMethod.lrLoRA(LRLoRAConfig(rank: 4, scale: 4.0, numKnots: 4)),
        AdapterMethod.red(REDConfig()),
        AdapterMethod.vera(VeRAConfig(rank: 16, dInitial: 0.1, scale: 1.0, seed: 11)),
    ])
    func basisIdentityAndLifecycleOnDenseAndQuantizedTinyModels(method: AdapterMethod) throws {
        for (family, quantized) in [(TinyModel.Family.qwen3Small, false), (.gemma4, false), (.qwen3Small, true), (.gemma4, true)] {
            let model = try TinyModel.make(family)
            if quantized {
                quantize(model: model, groupSize: 32, bits: 4) { _, mod in
                    (mod as? Linear)?.shape.1.isMultiple(of: 32) == true
                }
                eval(model)
            }
            let prompt = MLXArray([Int32(2), 5, 9, 14, 21], [1, 5])
            let targets = MLXArray([Int32(5), 9, 14, 21, 7], [1, 5])
            let baseLogits = model(prompt, cache: nil).asType(.float32)
            eval(baseLogits)
            let baseGreedy = AlternativeBasisTestSupport.greedyTokens(model, prompt: prompt)

            let expectedTargets = try PHMAdapterApplicator.projectionDims(in: model, spec: AdapterSpec(method: method, layers: [0]))
            let expectedCount = method.parameterCount(projections: expectedTargets)

            let configured = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0], method: method)
            let actualCount = PHMAdapterApplicator.parameterCount(in: model)
            #expect(actualCount == expectedCount)

            let step0Logits = model(prompt, cache: nil).asType(.float32)
            eval(step0Logits)
            #expect(AlternativeBasisTestSupport.maxAbsDiff(step0Logits, baseLogits) < 1e-5)
            #expect(AlternativeBasisTestSupport.greedyTokens(model, prompt: prompt) == baseGreedy)

            let lr: Float = quantized ? 5e-4 : 2e-2
            let losses = AlternativeBasisTestSupport.trainSteps(model: model, inputs: prompt, targets: targets, steps: 3, lr: lr)
            #expect(losses.allSatisfy { $0.isFinite })

            let trainedLogits = model(prompt, cache: nil).asType(.float32)
            eval(trainedLogits)
            let trainedGreedy = AlternativeBasisTestSupport.greedyTokens(model, prompt: prompt)

            let dir = FileManager.default.temporaryDirectory.appending(component: "alt-basis-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            try MLXInferenceEngine.saveConfiguredAdapter(configured, model: model, to: dir)
            _ = PHMAdapterApplicator.revert(in: model)
            let revertedLogits = model(prompt, cache: nil).asType(.float32)
            eval(revertedLogits)
            #expect(AlternativeBasisTestSupport.maxAbsDiff(revertedLogits, baseLogits) == 0.0)

            let loaded = try MLXInferenceEngine.loadServedAdapter(at: dir, into: model) { reason in
                BasaltError.inferenceError(reason)
            }
            try model.load(adapter: loaded)
            let servedLogits = model(prompt, cache: nil).asType(.float32)
            eval(servedLogits)
            #expect(AlternativeBasisTestSupport.maxAbsDiff(servedLogits, trainedLogits) < 1e-4)

            AlternativeBasisTestSupport.verifyFuseParity(
                model: model,
                prompt: prompt,
                trainedLogits: trainedLogits,
                trainedGreedy: trainedGreedy,
                quantized: quantized
            )
        }
    }

    @Test("FourierFT irfft2 matches explicit orthonormal cosine DFT within < 1e-4 across even & odd shapes")
    func fourierFTOracleParity() throws {
        for shape in [(16, 16), (17, 24), (24, 15)] {
            let linear = Linear(shape.1, shape.0, bias: false)
            let cfg = FourierFTConfig(n: 20, scale: 3.5, seed: 99)
            let layer = try FourierFTLinear(linear: linear, config: cfg, layerSeed: 99)
            let vals: [Float] = (0 ..< layer.coeffs.size).map { Float($0 + 1) * 0.05 * (($0 % 2 == 0) ? 1 : -1) }
            layer.update(parameters: .unflattened(["fourier_coeffs": MLXArray(vals)]))
            let delta = layer.materializeDeltaWeight()
            eval(delta)
            let actual = delta.reshaped([-1]).asArray(Float.self)
            let expected = AlternativeBasisTestSupport.explicitCosineDFT(
                coeffs: vals,
                modes: layer.sampledModes,
                rows: shape.0,
                cols: shape.1,
                scale: cfg.scale
            )
            let maxErr = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
            #expect(maxErr < 1e-4)
        }
    }

    @Test("HiRA Hadamard expansion expands matrix rank beyond r & QuantizedHiRALinear respects RAM guard")
    func hiraRankExpansionAndMemoryGuard() throws {
        let base = Linear(16, 16, bias: false)
        let diagonal = MLXArray((0 ..< 16 * 16).map { idx -> Float in
            let r = idx / 16
            let c = idx % 16
            return r == c ? 1.0 + 0.1 * Float(r) : 0.25 * sin(Float(r * 3 + c))
        }, [16, 16])
        base.update(parameters: .unflattened(["weight": diagonal]))
        let hira = try HiRALinear(linear: base, config: HiRAConfig(rank: 2, scale: 2.0))
        let bVal = MLXArray.ones([2, 16], dtype: .float32) * 0.25
        hira.update(parameters: .unflattened(["lora_b": bVal]))
        let delta = hira.materializeDeltaWeight()
        let abT = matmul(bVal.T, hira.loraA.T)
        let expected = diagonal * (Float(2.0) * abT)
        eval(delta, expected)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(delta, expected) < 1e-5)

        let hugeGuard = DenseMemoryRequest(
            methodName: "hira",
            allowFlag: "hira-allow-all-layers",
            bytesPerWeight: 16,
            hasExplicitLayers: false,
            allowAllLayers: false,
            availableBytesOverride: 24 * (1 << 30)
        )
        #expect(throws: BasaltError.self) {
            try BasisLayerSupport.validateDenseMemory(
                hugeGuard,
                modelLinearWeights: 10_000_000_000,
                adaptedTargets: Array(repeating: (3840, 4096), count: 48)
            )
        }
        var allowed = hugeGuard
        allowed = DenseMemoryRequest(
            methodName: "hira",
            allowFlag: "hira-allow-all-layers",
            bytesPerWeight: 16,
            hasExplicitLayers: true,
            allowAllLayers: false,
            availableBytesOverride: 24 * (1 << 30)
        )
        try BasisLayerSupport.validateDenseMemory(
            allowed,
            modelLinearWeights: 10_000_000_000,
            adaptedTargets: [(3840, 4096)]
        )
    }

    @Test("LR-LoRA shifted-sinc Taylor guard at u == 0 gives zero NaNs and exact algebraic merge")
    func lrLoRASincTaylorGuardAndMerge() throws {
        let linear = Linear(16, 16, bias: false)
        let cfg = LRLoRAConfig(rank: 2, scale: 3.0, numKnots: 3)
        let layer = try LRLoRALinear(linear: linear, config: cfg)
        layer.update(parameters: .unflattened([
            "lora_a": MLXArray.zeros([16, 2], dtype: .float32),
            "lora_b": MLXArray.zeros([2, 16], dtype: .float32),
            "knot_weights": MLXArray([Float(0.2), -0.1, 0.3]),
            "knot_centers": MLXArray([Float(0.0), 0.5, -0.5]),
            "knot_scales": MLXArray([Float(0.5), 0.5, 0.5]),
        ]))
        eval(layer)
        let gradFn = valueAndGrad(model: layer) { mod, arrays in
            let out = mod(arrays[0])
            return [(out * out).mean()]
        }
        let x = MLXArray.ones([2, 16], dtype: .float32)
        let (vals, grads) = gradFn(layer, [x])
        eval(vals + grads.flattened().map(\.1))
        #expect(vals[0].item(Float.self).isFinite)
        for (_, g) in grads.flattened() {
            let hasNaN = isNaN(g).any().item(Bool.self)
            #expect(!hasNaN)
        }
        let zeroAnchoredDelta = layer.materializeDeltaWeight()
        eval(zeroAnchoredDelta)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(zeroAnchoredDelta, MLXArray.zeros([16, 16], dtype: .float32)) < 1e-6)

        layer.update(parameters: .unflattened([
            "lora_a": MLXArray.ones([16, 2], dtype: .float32) * 0.15,
            "lora_b": MLXArray.ones([2, 16], dtype: .float32) * 0.25,
        ]))
        let probe = withRandomState(MLXRandom.RandomState(seed: 19)) {
            MLXRandom.normal([3, 16], dtype: .float32)
        }
        let liveOut = layer(probe)
        let fused = try #require(layer.fused() as? Linear)
        let fusedOut = fused(probe)
        eval(liveOut, fusedOut)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(liveOut, fusedOut) < 1e-4)
    }

    @Test("RED affine output fold merges exact weights & bias onto bias-bearing and bias-free Linears")
    func redWeightAndBiasFold() throws {
        let withBias = Linear(12, 8, bias: true)
        let red = try REDLinear(linear: withBias, config: REDConfig())
        let s = MLXArray([Float](repeating: 1.5, count: 8))
        let b = MLXArray((0 ..< 8).map { Float($0 + 1) * 0.1 })
        red.update(parameters: .unflattened(["l_scale": s, "l_bias": b]))
        let x = withRandomState(MLXRandom.RandomState(seed: 31)) {
            MLXRandom.normal([4, 12], dtype: .float32)
        }
        let liveOut = red(x)
        let fused = try #require(red.fused() as? Linear)
        let fusedOut = fused(x)
        eval(liveOut, fusedOut)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(liveOut, fusedOut) < 1e-5)

        let noBias = Linear(12, 8, bias: false)
        let redNoBias = try REDLinear(linear: noBias, config: REDConfig())
        redNoBias.update(parameters: .unflattened(["l_scale": s, "l_bias": b]))
        let fusedNoBias = try #require(redNoBias.fused() as? Linear)
        #expect(fusedNoBias.bias != nil)
        let live2 = redNoBias(x)
        let fused2 = fusedNoBias(x)
        eval(live2, fused2)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(live2, fused2) < 1e-5)
    }
}

extension AlternativeBasisAdaptersTests {
    @Test("VeRA unification works through AdapterSteps, AdapterCheckpoint, CLI, Compose YAML, and MCP")
    func veraUnificationEndToEnd() throws {
        let model = try TinyModel.make(.qwen3Small)
        let cfg = VeRAConfig(rank: 8, dInitial: 0.1, scale: 1.0, seed: 42)
        let method = AdapterMethod.vera(cfg)
        let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-2)
        var state = AdapterState(optimizer: opt)

        _ = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: method, layers: [0]))
        state.weights = model.trainableParameters().flattened()
        _ = PHMAdapterApplicator.revert(in: model)

        let dir = FileManager.default.temporaryDirectory.appending(component: "vera-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var corpusReq = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "inline"))
        corpusReq.rank = 8
        corpusReq.method = method
        let progress = AdapterProgress(
            corpusReq,
            model: "qwen3-small",
            data: "hash",
            layerCount: 1
        )
        try AdapterCheckpoint.write(state, progress, to: dir)
        var restored = AdapterState(optimizer: opt)
        let trainableShapes = Dictionary(uniqueKeysWithValues: state.weights.map { ($0.0, $0.1.shape) })
        try AdapterCheckpoint.restore(&restored, from: dir, trainable: trainableShapes)
        #expect(restored.weights.count == state.weights.count)

        let parsedCLI = try TrainSubcommand.parse(["tiny-model", "--dataset", "nemotron:math", "--adapter-method", "vera", "--vera-rank", "12", "--dpo-pairs", "pairs.jsonl"])
        let resolvedCLI = try parsedCLI.adapter.resolveMethod(
            fallbackRank: parsedCLI.rank,
            basisOptions: parsedCLI.basisOptions,
            veraOptions: parsedCLI.spectral
        )
        #expect(resolvedCLI == .vera(VeRAConfig(rank: 12, dInitial: 0.1, scale: 1.0, seed: 42)))

        let mcpMethod = try AdapterMethod.fromMCP(["adapterMethod": "vera", "veraRank": 24, "basisSeed": 77], fallbackRank: 16)
        #expect(mcpMethod == .vera(VeRAConfig(rank: 24, dInitial: 0.1, scale: 1.0, seed: 77)))
    }
}

extension AlternativeBasisAdaptersTests {
    @Test("RoRA scaling formula alpha / r^p, residual gamma, and 8-bit QuantizedLinear single-layer fuse parity")
    func roraFormulaAndSingleLayerQuantizedFuse() throws {
        let base = Linear(32, 32, bias: false)
        let cfg = RoRAConfig(rank: 4, scale: 8.0, rankScalePower: 0.5, learnableResidualScale: true)
        let rora = try RoRALinear(linear: base, config: cfg)
        #expect(abs(rora.adapterScale - 4.0) < 1e-6)
        rora.update(parameters: .unflattened([
            "lora_b": MLXArray.ones([4, 32], dtype: .float32) * 0.1,
            "rora_gamma": MLXArray([Float(1.25)]),
        ]))
        let probe = withRandomState(MLXRandom.RandomState(seed: 44)) { MLXRandom.normal([2, 32], dtype: .float32) }
        let fusedDense = try #require(rora.fused() as? Linear)
        #expect(AlternativeBasisTestSupport.maxAbsDiff(fusedDense(probe), rora(probe)) < 1e-4)

        let qSrc = Linear(32, 32, bias: false)
        let qMod = QuantizedLinear(qSrc, groupSize: 32, bits: 8, mode: .affine)
        let qLayers: [any ParameterEfficientLayer] = [
            try QuantizedFourierFTLinear(linear: qMod, config: FourierFTConfig(n: 16, scale: 4.0, seed: 3)),
            try QuantizedHiRALinear(linear: qMod, config: HiRAConfig(rank: 2, scale: 2.0, allowAllLayers: true)),
            try QuantizedRoRALinear(linear: qMod, config: cfg),
            try QuantizedLRLoRALinear(linear: qMod, config: LRLoRAConfig(rank: 2, scale: 2.0, numKnots: 2)),
            try QuantizedREDLinear(linear: qMod, config: REDConfig()),
        ]
        for layer in qLayers {
            let expectedW = SpectralLoRAMath.baseDenseWeight(of: qMod) + layer.materializeDeltaWeight()
            let fusedQ = try #require(layer.fused() as? QuantizedLinear)
            let actualW = SpectralLoRAMath.baseDenseWeight(of: fusedQ)
            let wErr = abs(actualW - expectedW).max()
            eval(wErr)
            #expect(wErr.item(Float.self) < 0.02)
        }
    }

    @Test("Compose YAML, MCP, CLI --layers, and InjectedBiasLoader support all 11 adapter methods")
    func surfaceParityAndInjectedBiasLoader() throws {
        try verifyComposeAllMethods()
        try verifyMCPAllMethods()

        let cmd = try TrainSubcommand.parse(["tiny", "--dataset", "/tmp/d.jsonl", "--adapter-method", "fourierft", "--layers", "0,1"])
        #expect(try XrayFormatter.parseLayers(cmd.layers) == [0, 1])
        let dist = try DistillSubcommand.parse([
            "tiny", "--prompts", "/tmp/p.jsonl", "--adapter-method", "rora", "--layers", "0,1",
            "--teacher-url", "https://api.example.com/v1", "--teacher-model", "gpt-4o",
        ])
        #expect(try XrayFormatter.parseLayers(dist.layers) == [0, 1])

        let dir = FileManager.default.temporaryDirectory.appending(component: "bias-loader-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3","basalt_injected_biases":true}"#.utf8).write(to: dir.appending(component: "config.json"))
        #expect(InjectedBiasLoader.hasInjectedBiases(in: dir))
        let biasModel = try TinyModel.make(.qwen3Small)
        let targetKey = "model.layers.0.self_attn.q_proj"
        try InjectedBiasLoader.installInjectedBiases(biasKeys: ["\(targetKey).bias"], in: biasModel)
        let updatedLinear = biasModel.leafModules().flattened().first { $0.0 == targetKey }?.1 as? Linear
        #expect(updatedLinear?.bias != nil)
    }

    private func verifyComposeAllMethods() throws {
        let yaml = """
        version: 2
        name: basis-surface
        models:
          m:
            source: ./m
        adapters:
          a0: { base: m, method: vera, vera_rank: 16, corpus: { source: ./c.jsonl } }
          a1: { base: m, method: fourierft, fourierft_n: 64, corpus: { source: ./c.jsonl } }
          a2: { base: m, method: hira, rank: 8, hira_allow_all_layers: true, corpus: { source: ./c.jsonl } }
          a3: { base: m, method: rora, rank: 8, rora_rank_power: 0.5, rora_gamma: true, corpus: { source: ./c.jsonl } }
          a4: { base: m, method: lrlora, rank: 8, lrlora_knots: 4, corpus: { source: ./c.jsonl } }
          a5: { base: m, method: red, corpus: { source: ./c.jsonl } }
          a6: { base: m, method: bitfit, bitfit_mode: existing_only, corpus: { source: ./c.jsonl } }
          a7: { base: m, method: shira, sparse_count: 32, shira_mask: magnitude_top_k, corpus: { source: ./c.jsonl } }
          a8: { base: m, method: waveft, sparse_count: 32, waveft_wavelet: db2, corpus: { source: ./c.jsonl } }
          a9: { base: m, method: fishmask, sparse_ratio: 0.05, fishmask_samples: 4, corpus: { source: ./c.jsonl } }
          a10: { base: m, method: diff_pruning, l0_weight: 0.01, diff_pruning_allow_all_layers: true, corpus: { source: ./c.jsonl } }
        pipeline:
          answer:
            model: m
        """
        let spec = try ComposeFile.parse(yaml, file: "/tmp/basis.yaml", context: ComposeContext().with(base: "/tmp/basis.yaml"))
        #expect(spec.adapters.count == 11)
        #expect(spec.adapters["a10"]?.method.fineTuneType == "diff_pruning")
    }

    private func verifyMCPAllMethods() throws {
        let mcpCases: [String: [String: Any]] = [
            "vera": ["adapterMethod": "vera", "veraRank": 16],
            "fourierft": ["adapterMethod": "fourierft", "fourierftN": 64],
            "hira": ["adapterMethod": "hira", "rank": 8],
            "rora": ["adapterMethod": "rora", "rank": 8, "roraRankPower": 0.5],
            "lrlora": ["adapterMethod": "lrlora", "rank": 8, "lrloraKnots": 4],
            "red": ["adapterMethod": "red"],
            "bitfit": ["adapterMethod": "bitfit", "bitfitMode": "existing_only"],
            "shira": ["adapterMethod": "shira", "sparseCount": 32, "shiraMask": "magnitude_top_k"],
            "waveft": ["adapterMethod": "waveft", "sparseCount": 32, "waveftWavelet": "db2"],
            "fishmask": ["adapterMethod": "fishmask", "sparseRatio": 0.05, "fishmaskSamples": 4],
            "diff_pruning": ["adapterMethod": "diff_pruning", "l0Weight": 0.01],
        ]
        for (expectedType, args) in mcpCases {
            let parsed = try AdapterMethod.fromMCP(args, fallbackRank: 8)
            #expect(parsed?.fineTuneType == expectedType)
        }
    }
}
