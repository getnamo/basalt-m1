import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum AuditTestSupport {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func parameterBits(_ model: Module) -> [String: [UInt32]] {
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

    static func verifyGradientFlowsOnlyToTrainable(
        layer: Module,
        x: MLXArray,
        expectedTrainableKeys: Set<String>
    ) throws {
        let beforeBits = parameterBits(layer)
        let opt = AdamW(learningRate: 1e-2)
        for _ in 0..<2 {
            let lossFn: (Module, MLXArray) -> [MLXArray] = { mod, inputs in
                guard let unary = mod as? UnaryLayer else { return [MLXArray.zeros([1], dtype: .float32)] }
                let y = unary(inputs)
                return [mean(y * y)]
            }
            let (_, grads) = valueAndGrad(model: layer, lossFn)(layer, x)
            #expect(Set(grads.flattened().map(\.0)) == expectedTrainableKeys)
            opt.update(model: layer, gradients: grads)
            eval(layer, opt)
        }
        let afterBits = parameterBits(layer)
        for (key, bitsBefore) in beforeBits where !expectedTrainableKeys.contains(key) {
            #expect(afterBits[key] == bitsBefore)
        }
        for key in expectedTrainableKeys {
            #expect(beforeBits[key] != afterBits[key])
        }
    }

    static func seededNormal(_ shape: [Int], dtype: DType, seed: UInt64, scale: Float = 1.0) -> MLXArray {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal(shape, dtype: dtype) * Float(scale)
        }
    }

    static func makeNVFP4Linear(weight: MLXArray, bias: MLXArray?) -> QuantizedLinear {
        let pack = QuantAlignedQuantizer.quantize(weight, format: .nvfp4, dtype: .bfloat16)
        return QuantizedLinear(
            weight: pack.wq,
            bias: bias,
            scales: pack.scales,
            biases: nil,
            groupSize: 16,
            bits: 4,
            mode: .nvfp4,
            globalScale: pack.globalScale
        )
    }
}

@Suite("PEFT Audit Regression: NVFP4, MXFP4, NF4/Raon1 DoRA & AdaLoRA Math (#228)")
struct PEFTAuditMathRegressionTests {
    @Test("QuantizedIA3Linear on NVFP4 globalScale computes exact delta scale, fused() without 2688x blowup, and lossless revert")
    func quantizedIA3NVFP4DeltaAndFused() throws {
        let w = AuditTestSupport.seededNormal([16, 32], dtype: .bfloat16, seed: 17, scale: 0.25)
        let bias = MLXArray((0..<16).map { Float($0 + 1) * 0.05 }, [16]).asType(.bfloat16)
        let x32 = AuditTestSupport.seededNormal([2, 3, 32], dtype: .float32, seed: 18)

        for axis in [IA3Axis.output, IA3Axis.input] {
            let base = AuditTestSupport.makeNVFP4Linear(weight: w, bias: bias)
            let xBF16 = x32.asType(.bfloat16)
            let baseOut = base(xBF16)
            let baseOut32 = base(x32)
            eval(baseOut, baseOut32)

            let ia3 = try QuantizedIA3Linear(linear: base, axis: axis, config: IA3Config())
            let step0BF16 = ia3(xBF16)
            let step0Out32 = ia3(x32)
            eval(step0BF16, step0Out32)
            #expect(AuditTestSupport.maxAbsDiff(step0BF16, baseOut) == 0)
            #expect(AuditTestSupport.maxAbsDiff(step0Out32, baseOut32) == 0)

            let reverted = try #require(ia3.reverted() as? QuantizedLinear)
            let revOut = reverted(xBF16)
            eval(revOut)
            #expect(AuditTestSupport.maxAbsDiff(revOut, baseOut) == 0)

            try AuditTestSupport.verifyGradientFlowsOnlyToTrainable(
                layer: ia3,
                x: x32,
                expectedTrainableKeys: [IA3Math.scaleKey]
            )

            let baseDense = SpectralLoRAMath.baseDenseWeight(of: base)
            let expectedDelta = IA3Math.applyDeltaScale(ia3.scaleVector, axis: axis, toWeight: baseDense)
            let actualDelta = ia3.materializeDeltaWeight()
            eval(expectedDelta, actualDelta)
            #expect(AuditTestSupport.maxAbsDiff(actualDelta, expectedDelta) < 1e-4)

            let fused = try #require(ia3.fused() as? QuantizedLinear)
            let fusedDense = SpectralLoRAMath.baseDenseWeight(of: fused)
            let expectedDense = baseDense + expectedDelta
            eval(fusedDense, expectedDense)
            #expect(AuditTestSupport.maxAbsDiff(fusedDense, expectedDense) < 0.25)

            let liveOut = ia3(xBF16)
            let fusedOut = fused(xBF16)
            eval(liveOut, fusedOut)
            #expect(AuditTestSupport.maxAbsDiff(liveOut, fusedOut) < 0.4)
        }
    }

    @Test("QuantizedVeRALinear on bias-bearing MXFP4 preserves bias at step-0, training, fusion, and revert")
    func quantizedVeRAMXFP4PreservesBias() throws {
        let w = AuditTestSupport.seededNormal([32, 32], dtype: .bfloat16, seed: 29, scale: 0.2)
        let bias = MLXArray((0..<32).map { Float($0) * 0.05 - 0.5 }, [32]).asType(.bfloat16)
        let (wq, scales, _) = MLX.quantized(w, groupSize: 32, bits: 4, mode: .mxfp4)
        eval(wq, scales, bias)
        let base = QuantizedLinear(weight: wq, bias: bias, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)

        let cfg = VeRAConfig(rank: 4, dInitial: 0.1, scale: 2.0, seed: 7)
        let shared = VeRAMath.makeSharedBasis(maxIn: 32, maxOut: 32, config: cfg)
        let vera = try QuantizedVeRALinear(linear: base, config: cfg, sharedA: shared.sharedA, sharedB: shared.sharedB)
        let x = AuditTestSupport.seededNormal([2, 3, 32], dtype: .bfloat16, seed: 30)
        let baseOut = base(x)
        let step0Out = vera(x)
        eval(baseOut, step0Out)
        #expect(AuditTestSupport.maxAbsDiff(step0Out, baseOut) == 0)

        try AuditTestSupport.verifyGradientFlowsOnlyToTrainable(
            layer: vera,
            x: x,
            expectedTrainableKeys: VeRAMath.trainableKeys
        )
        let fused = try #require(vera.fused() as? QuantizedLinear)
        let rev = try #require(vera.reverted() as? QuantizedLinear)
        let revOut = rev(x)
        let liveOut = vera(x)
        let fusedOut = fused(x)
        eval(revOut, liveOut, fusedOut)
        #expect(rev.bias != nil && fused.bias != nil)
        #expect(AuditTestSupport.maxAbsDiff(revOut, baseOut) == 0)
        #expect(AuditTestSupport.maxAbsDiff(liveOut, fusedOut) < 0.8)
    }

    @Test("SpectralDoRALinear supports NF4Linear and Raon1GlobalScaledLinear with gradient flow, fusion, and exact revert")
    func spectralDoRAExtendedQuantized() throws {
        let wDense = AuditTestSupport.seededNormal([16, 32], dtype: .bfloat16, seed: 41, scale: 0.25)
        let bias = MLXArray((0..<16).map { _ in Float(0.1) }, [16]).asType(.bfloat16)
        let nf4 = NF4Linear(dense: wDense, bias: bias, groupSize: 32)
        let rgsPack = QuantAlignedQuantizer.quantize(wDense, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
        let rgs = Raon1GlobalScaledLinear(weight: rgsPack.wq, scales: rgsPack.scales, globalScale: rgsPack.globalScale!, bias: bias)
        let x32 = AuditTestSupport.seededNormal([2, 3, 32], dtype: .float32, seed: 42)

        for base in [nf4 as Linear, rgs as Linear] {
            let dense = SpectralLoRAMath.baseDenseWeight(of: base)
            let parts = try SpectralLoRAMath.decompose(weight: dense, rank: 4, scale: 4.0, method: .pissa)
            let resFmt = try #require(QuantAlignedTargetFormat.from(linear: base))
            let resPack = QuantAlignedQuantizer.quantize(parts.residual, format: resFmt.format, dtype: .bfloat16, directGlobalScale: resFmt.directGlobalScale)
            let factors = SpectralPreparedFactors(a: parts.a, b: parts.b, preparedResidual: .custom(resPack), magnitude: nil)
            let sd = try #require(
                try SpectralDoRALinear.wrappedPrepared(linear: base, scale: 4.0, initMethod: .pissa, factors: factors) as? SpectralDoRALinear
            )
            let typedX = x32.asType(base is NF4Linear ? .float32 : .bfloat16)
            let baseOut = base(typedX)
            let revLayer = try #require(sd.reverted() as? UnaryLayer)
            let revOut = revLayer(typedX)
            eval(baseOut, revOut)
            #expect(AuditTestSupport.maxAbsDiff(baseOut, revOut) == 0)

            try AuditTestSupport.verifyGradientFlowsOnlyToTrainable(
                layer: sd,
                x: typedX,
                expectedTrainableKeys: ["lora_a", "lora_b", "m"]
            )
            let fused = sd.fused()
            #expect((base is NF4Linear && fused is NF4Linear) || (base is Raon1GlobalScaledLinear && fused is Raon1GlobalScaledLinear))
        }
    }

    @Test("QuantizedSpectralDoRALinear honors custom residual globalScale, recomputes fused() NVFP4 globalScale, and reverts")
    func spectralDoRANVFP4CustomResidualAndFused() throws {
        let wDense = AuditTestSupport.seededNormal([16, 32], dtype: .bfloat16, seed: 43, scale: 0.25)
        let bias = MLXArray((0..<16).map { _ in Float(0.1) }, [16]).asType(.bfloat16)
        let nvfp4Base = AuditTestSupport.makeNVFP4Linear(weight: wDense, bias: bias)
        let origGS = try #require(nvfp4Base.globalScale).item(Float.self)
        let dense0 = SpectralLoRAMath.baseDenseWeight(of: nvfp4Base)
        let p = try SpectralLoRAMath.decompose(weight: dense0, rank: 4, scale: 4.0, method: .pissa)
        let customPack = QuantAlignedQuantizer.quantize(p.residual * Float(0.5), format: .nvfp4, dtype: .bfloat16)
        let qdora = try #require(
            try SpectralDoRALinear.wrappedPrepared(
                linear: nvfp4Base,
                scale: 4.0,
                initMethod: .pissa,
                factors: SpectralPreparedFactors(a: p.a, b: p.b, preparedResidual: .custom(customPack), magnitude: nil)
            ) as? QuantizedSpectralDoRALinear
        )
        #expect(AuditTestSupport.maxAbsDiff(qdora.baseWeightMatrix, dense0) < 1e-4)
        try qdora.update(parameters: ModuleParameters.unflattened(["m": qdora.magnitude * Float(3.0)]), verify: [])
        let fusedNVFP4 = try #require(qdora.fused() as? QuantizedLinear)
        let fusedGS = try #require(fusedNVFP4.globalScale).item(Float.self)
        #expect(fusedGS > origGS * 1.2)
        let revertedNVFP4 = try #require(qdora.reverted() as? QuantizedLinear)
        #expect(try #require(revertedNVFP4.globalScale).item(Float.self) == origGS)
    }

    @Test("QuantizedAdaLoRALinear.fused updates NVFP4 globalScale when weight scale grows")
    func quantizedAdaLoRANVFP4FusedGlobalScale() throws {
        let w = AuditTestSupport.seededNormal([16, 32], dtype: .bfloat16, seed: 53, scale: 0.2)
        let base = AuditTestSupport.makeNVFP4Linear(weight: w, bias: nil)
        let origGS = try #require(base.globalScale).item(Float.self)
        let ada = try QuantizedAdaLoRALinear(linear: base, rank: 4, scale: 8.0)
        try ada.update(parameters: ModuleParameters.unflattened([
            "lora_b": MLXArray.ones([4, 16], dtype: .float32) * Float(0.5),
            "lora_e": MLXArray.ones([4], dtype: .float32) * Float(2.0),
        ]), verify: [])
        let fused = try #require(ada.fused() as? QuantizedLinear)
        let fusedGS = try #require(fused.globalScale).item(Float.self)
        #expect(fusedGS > origGS * 2.0)
        let probe = AuditTestSupport.seededNormal([2, 3, 32], dtype: .bfloat16, seed: 54)
        let liveOut = ada(probe)
        let fusedOut = fused(probe)
        let liveMax = abs(liveOut.asType(.float32)).max()
        eval(liveOut, fusedOut, liveMax)
        let relErr = AuditTestSupport.maxAbsDiff(liveOut, fusedOut) / max(liveMax.item(Float.self), 1e-4)
        #expect(relErr < 0.25)
    }
}

@Suite("PEFT Audit Lifecycle, Shape Edge Cases & Refusal Safety (#228)", .serialized)
struct PEFTAuditLifecycleRegressionTests {
    @Test("BottleneckAdapterContainer reverts cleanly on shape mismatch and handles mixed-dtype quantized forward")
    func bottleneckShapeMismatchAndMixedDType() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(1), 2, 3, 4], [1, 4])
        let beforeOut = model(tokens, cache: nil)
        eval(beforeOut)

        let cfg = BottleneckAdapterConfig(variant: .houlsby, bottleneckDim: 4, targets: ["self_attn.q_proj"])
        let appliedPaths = try BottleneckApplicator.apply(to: model, config: cfg, layers: [0], targetSuffixes: cfg.targets)
        let firstPath = try #require(appliedPaths.first)
        _ = PHMAdapterApplicator.revert(in: model)

        let badTensors: [String: PHMAdapterContainer.SavedTensor] = [
            "\(firstPath).down_proj.weight": PHMAdapterContainer.SavedTensor(MLXArray.zeros([99, 99], dtype: .float32)),
            "\(firstPath).down_proj.bias": PHMAdapterContainer.SavedTensor(MLXArray.zeros([99], dtype: .float32)),
            "\(firstPath).up_proj.weight": PHMAdapterContainer.SavedTensor(MLXArray.zeros([99, 99], dtype: .float32)),
            "\(firstPath).up_proj.bias": PHMAdapterContainer.SavedTensor(MLXArray.zeros([99], dtype: .float32)),
        ]
        let container = BottleneckAdapterContainer(
            configuration: BottleneckAdapterConfiguration(fineTuneType: "adapter_h", numLayers: 1, bottleneckParameters: cfg, layers: [0], keys: cfg.targets),
            tensors: badTensors
        )
        #expect(throws: BasaltError.self) { try container.load(into: model) }
        #expect(!model.namedModules().contains { $0.1 is any BottleneckLayerProtocol })
        let afterFailOut = model(tokens, cache: nil)
        eval(afterFailOut)
        #expect(AuditTestSupport.maxAbsDiff(beforeOut, afterFailOut) == 0)

        let qModel = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine)
        let firstQ = try #require(qModel.namedModules().first { $0.1 is QuantizedLinear }?.1 as? QuantizedLinear)
        let qBN = try QuantizedBottleneckLinear(linear: firstQ, config: cfg)
        let mixedX = AuditTestSupport.seededNormal([1, 3, qBN.shape.1], dtype: .float32, seed: 61)
        let mixedOut = qBN(mixedX)
        eval(mixedOut)
        let mixedValues = mixedOut.asType(.float32).asArray(Float.self)
        #expect(mixedValues.allSatisfy { $0.isFinite })
    }

    @Test("PrefixTuning forwardPrefix seeds fresh zero-offset KV cache and p_tuning reparam_fc routes to top ULMFiT bucket")
    func prefixForwardZeroOffsetCacheAndDepthBucket() throws {
        let model = try TinyModel.make(.qwen3Small)
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(model: model, hints: nil, methodLabel: "prefix_tuning")
        let cfg = SoftPromptConfig(variant: .prefixTuning, length: 3, reparamHiddenDim: 8)
        let prefixMod = try PrefixTuningModule(graph: graph, config: cfg)
        let container = SoftPromptAdapterContainer(
            configuration: SoftPromptForward.makeConfiguration(graph: graph, config: cfg),
            tensors: prefixMod.savedMaterializedArrays().mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
        let runtime = try container.makeServingRuntime(graph: graph)
        let tokens = MLXArray([Int32(2), 5, 9], [1, 3])
        let uncachedLogits = runtime.forward(tokens: tokens, cache: nil)
        let freshCaches = try model.newCache(parameters: nil)
        let cachedLogits = runtime.forward(tokens: tokens, cache: freshCaches)
        eval(uncachedLogits, cachedLogits)
        #expect(AuditTestSupport.maxAbsDiff(uncachedLogits, cachedLogits) < 1e-4)
        #expect(freshCaches.first?.offset == 6)

        #expect(DiscriminativeLRConfig.depthBucket(forKey: "reparam_fc1.weight", layerCount: 4) == 5)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "reparam_fc2.bias", layerCount: 4) == 5)
        #expect(DiscriminativeLRConfig.depthBucket(forKey: "soft_prompt", layerCount: 4) == 5)
    }

    @Test("Odd dimensions with bias satisfy step-0 identity, gradient flow, and fused parity across PEFT & basis wrappers")
    func oddDimensionsWithBiasEdgeCases() throws {
        let inDim = 13
        let outDim = 19
        let weight = AuditTestSupport.seededNormal([outDim, inDim], dtype: .float32, seed: 71, scale: 0.15)
        let bias = AuditTestSupport.seededNormal([outDim], dtype: .float32, seed: 72, scale: 0.05)
        let base = Linear(weight: weight, bias: bias)
        let x = AuditTestSupport.seededNormal([2, 4, inDim], dtype: .float32, seed: 73)
        let baseOut = base(x)
        eval(baseOut)

        let wrappers: [(Module, Set<String>, Bool)] = [
            (DoRALinear(linear: base, rank: 3, scale: 2.0, dropout: 0.0), ["lora_a", "lora_b", "m"], true),
            (try AdaLoRALinear(linear: base, rank: 5, scale: 4.0), ["lora_a", "lora_b", "lora_e"], true),
            (try FourierFTLinear(linear: base, config: FourierFTConfig(n: 24, scale: 10.0, seed: 3), layerSeed: 11), ["fourier_coeffs"], true),
            (try WaveFTLinear(linear: base, config: SparseWeightConfig(kind: .waveft, sparsityCount: 16, scale: 1.0, seed: 5), layerSeed: 19), ["wave_coeffs"], true),
            (try MoELoRALinear(linear: base, config: MoELoRAConfig(rank: 3, numExperts: 2, topK: 1, scale: 2.0)), ["moe_a", "moe_b", "moe_gate"], false),
            (try IA3Linear(linear: base, axis: .output), [IA3Math.scaleKey], true),
            (try REDLinear(linear: base, config: REDConfig(initScale: 1.0, initBias: 0.0, scale: 1.0)), ["l_scale", "l_bias"], true),
        ]
        for (mod, expectedKeys, matchesLiveFused) in wrappers {
            let unary = try #require(mod as? UnaryLayer)
            let step0 = unary(x)
            eval(step0)
            #expect(AuditTestSupport.maxAbsDiff(step0, baseOut) < 1e-5)
            try AuditTestSupport.verifyGradientFlowsOnlyToTrainable(layer: mod, x: x, expectedTrainableKeys: expectedKeys)
            let lora = try #require(mod as? LoRALayer)
            let fused = try #require(lora.fused() as? UnaryLayer)
            let live = unary(x)
            let fusedOut = fused(x)
            eval(live, fusedOut)
            if matchesLiveFused {
                #expect(AuditTestSupport.maxAbsDiff(live, fusedOut) < 1e-4)
            } else if let moe = mod as? MoELoRALinear, let fusedLinear = fused as? Linear {
                let expectedWeight = weight + moe.materializeDeltaWeight()
                eval(expectedWeight, fusedLinear.weight)
                #expect(AuditTestSupport.maxAbsDiff(fusedLinear.weight, expectedWeight) < 1e-5)
            }
        }
    }

    @Test("Empty or invalid layer targets and NF4/Raon1 IA3/Bottleneck inputs reject cleanly without mutating model")
    func emptyTargetsAndExtendedLinearRefusals() throws {
        let model = try TinyModel.make(.qwen3Small)
        let bitsBefore = AuditTestSupport.parameterBits(model)
        #expect(throws: BasaltError.self) {
            _ = try PHMAdapterApplicator.apply(to: model, spec: AdapterSpec(method: .adalora(initRank: 4, targetAverageRank: 2, scale: 4.0), layers: [99]))
        }
        #expect(throws: BasaltError.self) {
            _ = try BottleneckApplicator.apply(to: model, config: BottleneckAdapterConfig(variant: .houlsby, bottleneckDim: 4), layers: [0], targetSuffixes: ["nonexistent_proj"])
        }
        #expect(throws: BasaltError.self) {
            _ = try IA3Applicator.apply(to: model, config: IA3Config(), layers: [0], targetSuffixes: ["nonexistent_proj"])
        }
        #expect(AuditTestSupport.parameterBits(model) == bitsBefore)

        let nf4 = NF4Linear(dense: AuditTestSupport.seededNormal([16, 32], dtype: .float32, seed: 81), groupSize: 32)
        #expect(throws: BasaltError.self) {
            _ = try IA3Linear.from(linear: nf4, axis: .output)
        }
        #expect(throws: BasaltError.self) {
            _ = try BottleneckLinear.from(linear: nf4, config: BottleneckAdapterConfig(variant: .houlsby, bottleneckDim: 4))
        }
    }
}
