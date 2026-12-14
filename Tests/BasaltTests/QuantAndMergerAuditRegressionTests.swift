import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum AuditRegressionHelper {
    static func prompt() -> MLXArray { MLXArray([Int32(1), 2, 3, 4], [1, 4]) }

    static func writeModel(_ model: any LanguageModel, configJSON: String, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(configJSON.utf8).write(to: dir.appending(component: "config.json"))
    }

    static func loadStandardModel(_ family: TinyModel.Family, from dir: URL) throws -> any LanguageModel {
        let model = try TinyModel.make(family)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(contentsOf: dir.appending(component: "config.json")))
        try loadWeights(modelDirectory: dir, model: model, perLayerQuantization: base.perLayerQuantization)
        return model
    }

    static func makeQuantizedNVFP4(_ weight: MLXArray, globalScale: MLXArray? = nil) -> QuantizedLinear {
        let dense = Linear(weight: weight, bias: nil)
        if let globalScale {
            let (wq, sc, _) = WeightConverter.quantizedNVFP4(weight)
            return QuantizedLinear(weight: wq, bias: nil, scales: sc, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
        }
        return QuantizedLinear(dense, groupSize: 16, bits: 4, mode: .nvfp4)
    }

    final class TwoBranchLinearModule: Module {
        @ModuleInfo(key: "proj_a") var projA: Linear
        @ModuleInfo(key: "proj_b") var projB: Linear

        init(inDim: Int = 64, outDim: Int = 32) {
            let a = Linear(weight: MLXRandom.normal([outDim, inDim], dtype: .bfloat16, key: MLXRandom.key(1)), bias: nil)
            let b = Linear(weight: MLXRandom.normal([outDim, inDim], dtype: .bfloat16, key: MLXRandom.key(2)), bias: nil)
            self._projA.wrappedValue = QuantizedLinear(a, groupSize: 32, bits: 4, mode: .affine)
            self._projB.wrappedValue = QuantizedLinear(b, groupSize: 32, bits: 4, mode: .affine)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { projA(x) }
    }

    final class UnhitObserverContainer: Module, LanguageModel {
        @ModuleInfo(key: "model") var body: TwoBranchLinearModule

        init(body: TwoBranchLinearModule) {
            self._body.wrappedValue = body
            super.init()
        }

        func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
            .logits(callAsFunction(input.text, cache: cache, state: state))
        }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
            body(MLXArray.ones([1, inputs.dim(-1), 64], dtype: .bfloat16))
        }

        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] { [] }
        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
    }

    final class MockLoRALayer: Module, LoRALayer {
        var loraEnabled: Bool = true
        @ParameterInfo(key: "lora_a") var loraA: MLXArray
        @ParameterInfo(key: "lora_b") var loraB: MLXArray
        let base: Module

        init(wrapping base: Module, inDim: Int = 32, outDim: Int = 32, bScale: Float = 0) {
            self.base = base
            self._loraA.wrappedValue = MLXRandom.normal([inDim, 4], dtype: .float32, key: MLXRandom.key(7)) * 0.05
            self._loraB.wrappedValue = MLXRandom.normal([4, outDim], dtype: .float32, key: MLXRandom.key(8)) * bScale
            super.init()
        }

        func fused() -> Module { base }
        func reverted() -> Module { base }
    }
}

@Suite("QAT, Static W4A8, and Symlink Audit Regressions", .serialized)
struct QATAndW4A8AuditRegressionTests {
    @Test("Symlinked safetensors shards resolve for InjectedBiasLoader, StaticW4A8NativeLoader, and MACaQNativeLoader")
    func symlinkedShardsResolveTargetSizes() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-sym-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blobs = root.appending(component: "blobs")
        let snap = root.appending(component: "snapshot")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)

        let blobURL = blobs.appending(component: "shard.safetensors")
        try save(
            arrays: [
                "layer.weight": MLXArray.ones([32, 8], dtype: .uint32),
                "layer.scales": MLXArray.ones([32, 2], dtype: .float16),
                "layer.bias": MLXArray.zeros([32], dtype: .float16),
                "layer.act_scales": MLXArray.ones([64], dtype: .float32),
            ],
            url: blobURL
        )
        try FileManager.default.createSymbolicLink(at: snap.appending(component: "model.safetensors"), withDestinationURL: blobURL)

        #expect(InjectedBiasLoader.safetensorsBiasKeys(in: snap) == ["layer.bias"])
        #expect(StaticW4A8NativeLoader.actScaleShapes(in: snap) == ["layer": [64]])
        #expect(MACaQNativeLoader.safetensorsScaleKeys(in: snap) == ["layer.scales"])
    }

    @Test("StaticW4A8Calibrator handles unhit layers under perGroup and installs over SmallMQuantizedLinear")
    func staticW4A8UnhitObserversAndSmallM() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-w4a8-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appending(component: "model")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let body = AuditRegressionHelper.TwoBranchLinearModule()
        let model = AuditRegressionHelper.UnhitObserverContainer(body: body)
        SmallMQuantizedLinear.install(in: model)
        #expect(body.projA is SmallMQuantizedLinear)

        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        let cfg: [String: Any] = ["model_type": "qwen3", "quantization": ["bits": 4, "group_size": 32, "mode": "affine"]]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))

        let tokens = MLXArray([Int32(1), 2], [1, 2])
        let written = try StaticW4A8Calibrator.calibrateAndExport(
            model: model, tokenBatches: [tokens], granularity: .perGroup, groupSize: 32, into: dir
        )
        #expect(written == 2)
        let shapes = StaticW4A8NativeLoader.actScaleShapes(in: dir)
        #expect(shapes["model.proj_b"] == [2])
        #expect(shapes["model.proj_a"] == [2])
    }

    @Test("QATSteLinear preserves NVFP4 nil/bfloat16 globalScale and accepts SmallMQuantizedLinear")
    func qatSteLinearGlobalScaleAndSmallM() throws {
        let w2d = MLXRandom.normal([32, 64], dtype: .bfloat16, key: MLXRandom.key(11)) * 0.1
        let qNil = AuditRegressionHelper.makeQuantizedNVFP4(w2d)
        let steNil = try #require(QATSteLinear(wrapping: qNil))
        let repackedNil = try #require(steNil.repackedLayer() as? QuantizedLinear)
        #expect(repackedNil.globalScale == nil)

        let (_, _, gs2d) = WeightConverter.quantizedNVFP4(w2d)
        let qBF16 = AuditRegressionHelper.makeQuantizedNVFP4(w2d, globalScale: gs2d.asType(.bfloat16).reshaped([1]))
        let steBF16 = try #require(QATSteLinear(wrapping: qBF16))
        let repackedBF16 = try #require(steBF16.repackedLayer() as? QuantizedLinear)
        #expect(repackedBF16.globalScale?.dtype == DType.float32)
        let y2d = repackedBF16(MLXArray.ones([2, 64], dtype: .bfloat16))
        eval(y2d)
        #expect(y2d.shape == [2, 32])

        let qAffine = SmallMQuantizedLinear(replacing: QuantizedLinear(Linear(weight: w2d, bias: nil), groupSize: 32, bits: 4, mode: .affine))
        #expect(QATSteLinear(wrapping: qAffine) != nil)
    }

    @Test("QATSteSwitchLinear preserves NVFP4 nil/reshaped/bfloat16 globalScale cleanly")
    func qatSteSwitchGlobalScale() throws {
        let swDense = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 2, bias: false)
        let qSwNil = QuantizedSwitchLinear(swDense, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nil)
        let steSwNil = try #require(QATSteSwitchLinear(wrapping: qSwNil, maxExperts: 4))
        let repackedSwNil = try #require(steSwNil.repackedLayer() as? QuantizedSwitchLinear)
        #expect(repackedSwNil.globalScale == nil)

        let paramsNil = Dictionary(uniqueKeysWithValues: repackedSwNil.parameters().flattened())
        let w3d = try #require(Dictionary(uniqueKeysWithValues: swDense.parameters().flattened())["weight"])
        let (_, _, gs3d) = WeightConverter.quantizedNVFP4(w3d)
        let qSwReshaped = QuantizedSwitchLinear(
            weight: try #require(paramsNil["weight"]),
            scales: try #require(paramsNil["scales"]),
            biases: nil,
            bias: nil,
            inputDims: 64,
            outputDims: 32,
            numExperts: 2,
            groupSize: 16,
            bits: 4,
            mode: .nvfp4,
            globalScale: gs3d.asType(.bfloat16).reshaped([2, 1])
        )
        let steSwBF16 = try #require(QATSteSwitchLinear(wrapping: qSwReshaped, maxExperts: 4))
        let repackedSw = try #require(steSwBF16.repackedLayer() as? QuantizedSwitchLinear)
        #expect(repackedSw.globalScale?.dtype == DType.float32)
        #expect(repackedSw.globalScale?.shape == [2])
        let ySw = repackedSw(MLXArray.ones([1, 2, 1, 64], dtype: .bfloat16), MLXArray([Int32(0), 1], [1, 2]))
        eval(ySw)
        #expect(ySw.shape == [1, 2, 1, 32])
    }

    @Test("QATAdapterApplicator refuses Wave 2/3 & residual Spectral adapters and QATAdapterLinear avoids as! crash")
    func qatAdapterApplicatorRefusesUnsupportedAdapters() throws {
        let qat = QATTrainConfig(targetSpec: "affine:4:32", activationMode: .w4a16, qadEnabled: false, qadLoss: .forwardKL, qadAlpha: 0.5)
        for method in [
            AdapterMethod.adalora(initRank: 4, targetAverageRank: 2, scale: 8.0),
            AdapterMethod.qalora(rank: 4, groupSize: 32, scale: 8.0),
            AdapterMethod.hira(HiRAConfig(rank: 4, scale: 4.0, allowAllLayers: true)),
            AdapterMethod.vera(VeRAConfig(rank: 8, dInitial: 0.1, scale: 1.0, seed: 3)),
            AdapterMethod.ia3(IA3Config()),
        ] {
            let m = try TinyModel.make(.qwen3Small)
            let cfg = try MLXInferenceEngine.attachConfiguredAdapter(to: m, layers: [0], method: method)
            #expect(throws: BasaltError.self) {
                _ = try QATAdapterApplicator.apply(to: m, config: qat, adapterScale: QATAdapterApplicator.scale(for: cfg))
            }
        }
        for initMethod in [AdapterInitMethod.pissa, .olora] {
            let m = try TinyModel.make(.qwen3Small)
            _ = try SpectralLoRAApplicator.apply(to: m, rank: 4, initMethod: initMethod, layers: [0])
            #expect(throws: BasaltError.self) {
                _ = try QATAdapterApplicator.apply(to: m, config: qat, adapterScale: 10.0)
            }
        }
        let switchMock = AuditRegressionHelper.MockLoRALayer(
            wrapping: SwitchLinear(inputDims: 32, outputDims: 32, numExperts: 2, bias: false)
        )
        #expect(QATAdapterLinear(wrapping: switchMock, scale: 1.0, grid: QATGridSpec(kind: .affine, bits: 4, groupSize: 32)) == nil)
    }

    @Test("QATAdapterLinear trains DoRA with finite detached-norm gradients")
    func qatAdapterLinearDoRAGradientsFinite() throws {
        let base = Linear(weight: MLXRandom.normal([32, 64], dtype: .float32, key: MLXRandom.key(21)), bias: nil)
        let dora = DoRALinear(linear: base, rank: 4, scale: 8.0)
        dora.update(parameters: ModuleParameters.unflattened(["lora_b": MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(22)) * 0.05]))
        let qatDora = try #require(QATAdapterLinear(wrapping: dora, scale: 8.0, grid: QATGridSpec(kind: .affine, bits: 4, groupSize: 32)))
        let x = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(23))
        let (_, gradQat) = valueAndGrad(model: qatDora) { mod, arr in
            [mean(mod(arr[0]) * mod(arr[0]))]
        }(qatDora, [x])
        let (_, gradRef) = valueAndGrad(model: dora) { mod, arr in
            [mean(mod(arr[0]) * mod(arr[0]))]
        }(dora, [x])
        eval(gradQat, gradRef)
        let gqB = try #require(Dictionary(uniqueKeysWithValues: gradQat.flattened())["lora_b"]).asArray(Float.self)
        let grB = try #require(Dictionary(uniqueKeysWithValues: gradRef.flattened())["lora_b"]).asArray(Float.self)
        let qatFinite = gqB.allSatisfy(\.isFinite)
        let refFinite = grB.allSatisfy(\.isFinite)
        #expect(qatFinite)
        #expect(refFinite)
    }

    @Test("QATAdapterLinear avoids double activation quantization with MACaQQuantizedLinear under withCachedInference")
    func qatAdapterLinearMACaQCachedAvoidsDoubleActQuant() throws {
        let dense = Linear(weight: MLXRandom.normal([32, 64], dtype: .bfloat16, key: MLXRandom.key(41)) * 0.1, bias: nil)
        let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        let mac = MACaQQuantizedLinear(replacing: dense, spec: spec)
        mac.activationMode = .w4a8
        let mockZero = AuditRegressionHelper.MockLoRALayer(wrapping: mac, inDim: 64, outDim: 32, bScale: 0)
        let grid = QATGridSpec(kind: .affine, bits: 4, groupSize: 32)
        let qatZero = try #require(QATAdapterLinear(wrapping: mockZero, scale: 8.0, grid: grid, activationMode: .w4a8))

        let fused = try #require(qatZero.fused() as? MACaQQuantizedLinear)
        #expect(fused.activationMode == .w4a8)

        let x = MLXRandom.normal([2, 64], dtype: .bfloat16, key: MLXRandom.key(42))
        let cached = QATAdapterApplicator.withCachedInference(in: qatZero) { qatZero(x) }
        mac.activationMode = .fp16
        let actOnce = QATFakeQuantizer.fakeQuantizeActivation(x, mode: .w4a8)
        let expected = mac(actOnce)
        eval(cached, expected)
        #expect(abs(cached.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < 1e-2)
    }
}

@Suite("WeightConverter, SINQ, and Merger Audit Regressions", .serialized)
struct MergerAndSINQAuditRegressionTests {
    @Test("WeightConverter+SINQ preserves NVFP4 global_scale")
    func sinqPreservesNVFP4GlobalScale() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-sinq-gs-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDense = root.appending(component: "dense")
        let srcNVFP4 = root.appending(component: "nvfp4")
        let outFromNVFP4 = root.appending(component: "sinq-from-nvfp4")

        let cfgJSON = TinyModel.Family.qwen3Small.config.replacingOccurrences(of: "{", with: "{\"model_type\":\"qwen3\",")
        try AuditRegressionHelper.writeModel(try TinyModel.make(.qwen3Small), configJSON: cfgJSON, to: srcDense)
        _ = try WeightConverter(precision: .nvfp4).run(source: srcDense, output: srcNVFP4)

        let nvfp4Model = try AuditRegressionHelper.loadStandardModel(.qwen3Small, from: srcNVFP4)
        let nvfp4Logits = nvfp4Model(AuditRegressionHelper.prompt(), cache: nil).asType(.float32)
        eval(nvfp4Logits)

        let outRTN = root.appending(component: "rtn-from-nvfp4")
        _ = try WeightConverter(precision: .affine(bits: 8, groupSize: 32), recipe: .rtn).run(source: srcNVFP4, output: outRTN)
        let rtnModel = try AuditRegressionHelper.loadStandardModel(.qwen3Small, from: outRTN)
        let rtnLogits = rtnModel(AuditRegressionHelper.prompt(), cache: nil).asType(.float32)

        _ = try WeightConverter(precision: .affine(bits: 8, groupSize: 32), recipe: .sinq).run(source: srcNVFP4, output: outFromNVFP4)
        let sinqModel = try AuditRegressionHelper.loadStandardModel(.qwen3Small, from: outFromNVFP4)
        let sinqLogits = sinqModel(AuditRegressionHelper.prompt(), cache: nil).asType(.float32)
        eval(rtnLogits, sinqLogits)
        let nvfp4Mag = abs(nvfp4Logits).max().item(Float.self)
        let maxDiffNvfp4 = abs(sinqLogits - nvfp4Logits).max().item(Float.self)
        let relDiffNvfp4 = maxDiffNvfp4 / max(nvfp4Mag, 1e-6)
        let maxDiffRtn = abs(sinqLogits - rtnLogits).max().item(Float.self)
        let relDiffRtn = maxDiffRtn / max(abs(rtnLogits).max().item(Float.self), 1e-6)
        #expect(relDiffRtn < 0.02, "sinq-8bit vs rtn-8bit relDiff=\(relDiffRtn) maxDiff=\(maxDiffRtn)")
        #expect(relDiffNvfp4 < 0.06, "sinq-8bit vs nvfp4 relDiff=\(relDiffNvfp4) maxDiff=\(maxDiffNvfp4) mag=\(nvfp4Mag)")
    }

    @Test("WeightConverter+SINQ merges LongLoRA extras cleanly on quantized sources")
    func sinqMergesLongLoRAExtras() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-sinq-long-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDense = root.appending(component: "dense")
        let srcNVFP4 = root.appending(component: "nvfp4")
        let longLoraDir = root.appending(component: "longlora")
        let outLong = root.appending(component: "out-long")

        let cfgJSON = TinyModel.Family.qwen3Small.config.replacingOccurrences(of: "{", with: "{\"model_type\":\"qwen3\",")
        try AuditRegressionHelper.writeModel(try TinyModel.make(.qwen3Small), configJSON: cfgJSON, to: srcDense)
        _ = try WeightConverter(precision: .nvfp4).run(source: srcDense, output: srcNVFP4)

        let qKey = "model.layers.0.self_attn.q_proj.weight"
        let qBase = String(qKey.dropLast(".weight".count))
        let denseWeights = try loadArrays(url: srcDense.appending(component: "model.safetensors"))
        let qTargetWeight = try #require(denseWeights[qKey]) * Float(2.0)

        try FileManager.default.createDirectory(at: longLoraDir, withIntermediateDirectories: true)
        let lCfg = LoRAConfiguration(numLayers: 1, fineTuneType: .lora, loraParameters: .init(rank: 2, scale: 1.0, keys: ["self_attn.q_proj"]))
        try JSONEncoder().encode(lCfg).write(to: longLoraDir.appending(component: "adapter_config.json"))
        try save(arrays: [
            "\(qBase).lora_a": MLXArray.zeros([qTargetWeight.dim(1), 2], dtype: .float32),
            "\(qBase).lora_b": MLXArray.zeros([2, qTargetWeight.dim(0)], dtype: .float32),
        ], url: longLoraDir.appending(component: "adapters.safetensors"))
        try save(arrays: [qKey: qTargetWeight], url: longLoraDir.appending(component: LongLoRAAdapterContainer.extraWeightsFile))

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: longLoraDir, recipe: .sinq)
            .run(source: srcNVFP4, output: outLong)
        let outLongModel = try AuditRegressionHelper.loadStandardModel(.qwen3Small, from: outLong)
        let longLogits = outLongModel(AuditRegressionHelper.prompt(), cache: nil)
        eval(longLogits)
        let finite = longLogits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(finite)
    }

    @Test("WeightConverter+SINQ merges Full-Rank deltas cleanly and refuses zero-dequant")
    func sinqMergesFullRankAndRefusesZeroDequant() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-sinq-full-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDense = root.appending(component: "dense")
        let fullRankDir = root.appending(component: "fullrank")
        let outFull = root.appending(component: "out-full")
        let refNoDeltaDir = root.appending(component: "ref-nodelta")

        let cfgJSON = TinyModel.Family.qwen3Small.config.replacingOccurrences(of: "{", with: "{\"model_type\":\"qwen3\",")
        try AuditRegressionHelper.writeModel(try TinyModel.make(.qwen3Small), configJSON: cfgJSON, to: srcDense)

        let qKey = "model.layers.0.self_attn.q_proj.weight"
        let qBase = String(qKey.dropLast(".weight".count))
        let denseWeights = try loadArrays(url: srcDense.appending(component: "model.safetensors"))
        let qDelta = try #require(denseWeights[qKey]) * Float(0.5)

        try FileManager.default.createDirectory(at: fullRankDir, withIntermediateDirectories: true)
        let fCfg = FullRankAdapterConfig(optimizer: "galore", config: GaLoreConfig(), trainableParamCount: qDelta.size, layers: [0])
        try JSONEncoder().encode(fCfg).write(to: fullRankDir.appending(component: "adapter_config.json"))
        try save(arrays: [qKey: qDelta], url: fullRankDir.appending(component: FullRankDeltaAdapterContainer.deltasFile))

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: fullRankDir, recipe: .sinq)
            .run(source: srcDense, output: outFull)
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), recipe: .sinq).run(source: srcDense, output: refNoDeltaDir)
        let fullW = try WeightConverterTests.weights(outFull)
        let refW = try WeightConverterTests.weights(refNoDeltaDir)
        let fullQ = try #require(fullW["\(qBase).scales"])
        let refQ = try #require(refW["\(qBase).scales"])
        #expect(abs(fullQ.asType(.float32) - refQ.asType(.float32)).max().item(Float.self) > 1e-3)

        var badConv = WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: fullRankDir, recipe: .sinq)
        badConv.adapterMergeMode = .zeroDequant
        #expect(throws: WeightConverter.Failure.self) {
            _ = try badConv.run(source: srcDense, output: root.appending(component: "bad-zero"))
        }
    }

    @Test("LoRAUpdate and AdapterWeightMerger merge 3D MoE LoRA weights and guard mismatched shapes")
    func merger3DMoELoRAAndShapeGuards() throws {
        let w3d = MLXRandom.normal([2, 16, 32], dtype: .float32, key: MLXRandom.key(31))
        let aMlx = MLXRandom.normal([2, 32, 4], dtype: .float32, key: MLXRandom.key(32))
        let bMlx = MLXRandom.normal([2, 4, 16], dtype: .float32, key: MLXRandom.key(33))
        let mergedMlx = try LoRAUpdate.merged(w3d, LoRAUpdate.Pair(a: aMlx, b: bMlx), scale: 2.0, layer: "experts.gate")
        let expectedMlx = w3d + Float(2.0) * matmul(aMlx, bMlx).swappedAxes(-1, -2)
        eval(mergedMlx, expectedMlx)
        #expect(abs(mergedMlx - expectedMlx).max().item(Float.self) < 1e-5)

        let aPre = MLXRandom.normal([2, 4, 32], dtype: .float32, key: MLXRandom.key(34))
        let bPre = MLXRandom.normal([2, 16, 4], dtype: .float32, key: MLXRandom.key(35))
        let mergedPre = try LoRAUpdate.merged(w3d, LoRAUpdate.Pair(a: aPre, b: bPre), scale: 2.0, layer: "experts.gate")
        let expectedPre = w3d + Float(2.0) * matmul(bPre, aPre)
        eval(mergedPre, expectedPre)
        #expect(abs(mergedPre - expectedPre).max().item(Float.self) < 1e-5)

        let w2d = MLXArray.zeros([16, 32], dtype: .float32)
        #expect(throws: WeightConverter.Failure.self) {
            _ = try LoRAUpdate.merged(w2d, LoRAUpdate.Pair(a: MLXArray.zeros([8, 4]), b: MLXArray.zeros([4, 16])), scale: 1.0, layer: "bad")
        }
        #expect(throws: WeightConverter.Failure.self) {
            let badGamma = MLXArray.zeros([8], dtype: .float32)
            _ = try LoRAUpdate.merged(w2d, LoRAUpdate.Pair(a: MLXArray.zeros([32, 4]), b: MLXArray.zeros([4, 16]), ircGamma: badGamma), scale: 1.0, layer: "bad")
        }
        #expect(throws: WeightConverter.Failure.self) {
            _ = try BiasMergeOp.bitfit(deltaBias: MLXArray.zeros([8])).merged(existing: MLXArray.zeros([16]), fallbackDType: .float32, layer: "proj")
        }
        #expect(throws: WeightConverter.Failure.self) {
            _ = try BiasMergeOp.red(lScale: MLXArray.ones([8]), lBias: MLXArray.zeros([16])).merged(existing: MLXArray.zeros([16]), fallbackDType: .float32, layer: "proj")
        }
    }

    @Test("AdapterWeightMerger guards IA3 bias mismatch and infers VeRA dimensions on U8 sources")
    func mergerIA3BiasGuardAndVeRAU8Dimensions() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "audit-ia3-vera-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let modelShard = root.appending(component: "model.safetensors")
        try save(arrays: [
            "proj.weight": MLXArray.zeros([16, 64], dtype: .uint8),
            "proj.scales": MLXArray.ones([16, 2], dtype: .uint8),
        ], url: modelShard)
        let keys = ["proj.weight": modelShard, "proj.scales": modelShard]

        let ia3Dir = root.appending(component: "ia3")
        try FileManager.default.createDirectory(at: ia3Dir, withIntermediateDirectories: true)
        let iCfg = IA3AdapterConfiguration(numLayers: 1, axisByModule: ["proj": .output])
        try JSONEncoder().encode(iCfg).write(to: ia3Dir.appending(component: "adapter_config.json"))
        try save(arrays: ["proj.\(IA3Math.scaleKey)": MLXArray.ones([8], dtype: .float32)], url: ia3Dir.appending(component: "adapters.safetensors"))
        let ia3Merger = try AdapterWeightMerger(directory: ia3Dir, keys: keys, quantization: nil)
        #expect(throws: WeightConverter.Failure.self) {
            _ = try ia3Merger.transformedBias(MLXArray.zeros([16], dtype: .float32), base: "proj")
        }

        let veraDir = root.appending(component: "vera")
        try FileManager.default.createDirectory(at: veraDir, withIntermediateDirectories: true)
        let vCfg = VeRAAdapterConfiguration(numLayers: 1, veraParameters: .init(rank: 4, dInitial: 0.1, scale: 1.0, seed: 7))
        try JSONEncoder().encode(vCfg).write(to: veraDir.appending(component: "adapter_config.json"))
        try save(arrays: [
            "proj.vera_lambda_d": MLXArray.ones([4], dtype: .float32),
            "proj.vera_lambda_b": MLXArray.zeros([16], dtype: .float32),
        ], url: veraDir.appending(component: "adapters.safetensors"))
        let veraMerger = try AdapterWeightMerger(directory: veraDir, keys: keys, quantization: nil)
        let out = try veraMerger.mergedWeight(MLXArray.ones([16, 64], dtype: .float32), base: "proj")
        eval(out)
        #expect(out.shape == [16, 64])
    }
}
