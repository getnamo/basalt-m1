import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 8 audit regressions: biased mxfp8 LoRA, quantized revert freeze, and QAT cache invalidation (#822)", .serialized)
struct OfflineDPOAndGRPOAuditRegressionTests {
    @Test("Biased mxfp8 QuantizedLinear wrapped via SpectralLoRALinear(.standard) runs forward, trains finite gradients, and reverts intact")
    func biasedMXFP8SpectralLoRAForwardGradAndRevert() throws {
        let (base, x) = withRandomState(MLXRandom.RandomState(seed: 91)) {
            let w = MLXRandom.normal([64, 64], dtype: .bfloat16)
            let b = MLXRandom.normal([64], dtype: .bfloat16)
            let ql = QuantizedLinear(weight: w, bias: b, groupSize: 32, bits: 8, mode: .mxfp8)
            return (ql, MLXRandom.normal([2, 64], dtype: .bfloat16))
        }
        let baseOut = base(x).asType(.float32)
        eval(baseOut)

        let wrapped = try SpectralLoRALinear(linear: base, rank: 4, scale: 8.0, initMethod: .standard)
        let step0Out = wrapped(x).asType(.float32)
        eval(step0Out)
        #expect(abs(step0Out - baseOut).max().item(Float.self) == 0)

        let gradFn = valueAndGrad(model: wrapped as Module) { module, arrays in
            guard let lin = module as? SpectralLoRALinear else { return [MLXArray(Float(0))] }
            let y = lin(arrays[0]).asType(.float32)
            return [(y * y).mean()]
        }
        let (vals, grads) = gradFn(wrapped as Module, [x])
        let flatGrads = grads.flattened()
        eval(vals + flatGrads.map(\.1))
        #expect(vals[0].item(Float.self).isFinite)
        #expect(!flatGrads.isEmpty)
        #expect(flatGrads.allSatisfy { $0.1.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite } })

        let reverted = try #require(wrapped.reverted() as? QuantizedLinear)
        #expect(reverted === base)
        #expect(reverted.mode == .mxfp8)
    }

    @Test("ExtendedLoRAContainer.apply reloads mixed biased and unbiased mxfp8 QuantizedLinear adapters")
    func extendedLoRAContainerReloadsMixedMXFP8() throws {
        let model = try TinyModel.make(.qwen3)
        let qPath = "model.layers.3.self_attn.q_proj"
        let oPath = "model.layers.3.self_attn.o_proj"
        let qOrig = try #require(model.namedModules().first { $0.0 == qPath }?.1 as? Linear)
        let oOrig = try #require(model.namedModules().first { $0.0 == oPath }?.1 as? Linear)
        let biasedMX = QuantizedLinear(weight: qOrig.weight.asType(.bfloat16), bias: MLXArray.zeros([qOrig.shape.0], dtype: .bfloat16), groupSize: 32, bits: 8, mode: .mxfp8)
        let unbiasedMX = QuantizedLinear(weight: oOrig.weight.asType(.bfloat16), bias: nil, groupSize: 32, bits: 8, mode: .mxfp8)
        try MLXInferenceEngine.replace(qPath, with: biasedMX, in: model)
        try MLXInferenceEngine.replace(oPath, with: unbiasedMX, in: model)

        let cfg = try withRandomState(MLXRandom.RandomState(seed: 92)) {
            try MLXInferenceEngine.attachLoRA(to: model, layers: [3], rank: 4, keys: ["self_attn.q_proj", "self_attn.o_proj"])
        }
        let savedParams = ModuleParameters.unflattened(ADPOTrainer.cloneTrainable(model))
        _ = PHMAdapterApplicator.revert(in: model)

        try ExtendedLoRAContainer.apply(configuration: cfg, parameters: savedParams, to: model)
        #expect(model.namedModules().contains { $0.0 == qPath && $0.1 is SpectralLoRALinear })
        #expect(model.namedModules().contains { $0.0 == oPath && $0.1 is QLoRALinear })
        let probeIn = MLXArray([Int32(5), 19, 42, 7, 13, 21, 9, 31])[.newAxis]
        let out = model(probeIn, cache: nil).asType(.float32)
        eval(out)
        #expect(out.asArray(Float.self).allSatisfy { $0.isFinite })
        _ = PHMAdapterApplicator.revert(in: model)
    }

    @Test("PHMAdapterApplicator.revert re-freezes QuantizedLinear and NF4Linear layers")
    func revertReFreezesQuantizedAndNF4Linear() throws {
        let model = try TinyModel.make(.qwen3)
        let qPath = "model.layers.3.self_attn.q_proj"
        let oPath = "model.layers.3.self_attn.o_proj"
        let qOrig = try #require(model.namedModules().first { $0.0 == qPath }?.1 as? Linear)
        let oOrig = try #require(model.namedModules().first { $0.0 == oPath }?.1 as? Linear)
        try MLXInferenceEngine.replace(qPath, with: QuantizedLinear(weight: qOrig.weight, bias: qOrig.bias, groupSize: 32, bits: 4, mode: .affine), in: model)
        try MLXInferenceEngine.replace(oPath, with: NF4Linear(dense: oOrig.weight, bias: oOrig.bias, groupSize: 32), in: model)

        _ = try withRandomState(MLXRandom.RandomState(seed: 41)) {
            try MLXInferenceEngine.attachLoRA(to: model, layers: [3], rank: 4, keys: ["self_attn.q_proj", "self_attn.o_proj"])
        }
        _ = PHMAdapterApplicator.revert(in: model)

        let revertedQ = try #require(model.namedModules().first { $0.0 == qPath }?.1 as? QuantizedLinear)
        let revertedO = try #require(model.namedModules().first { $0.0 == oPath }?.1 as? NF4Linear)
        #expect(revertedQ.trainableParameters().flattened().isEmpty)
        #expect(revertedO.trainableParameters().flattened().isEmpty)
        let trainableKeys = model.trainableParameters().flattened().map(\.0)
        #expect(!trainableKeys.contains { $0.hasPrefix("\(qPath).") })
        #expect(!trainableKeys.contains { $0.hasPrefix("\(oPath).") })
    }

    @Test("QATAdapterLinear inside withCachedInference reflects swapped weights under ADPOTrainer.withTrainableWeights")
    func qatCachedInferenceReflectsSwappedTrainableWeights() throws {
        let model = try TinyModel.make(.qwen3)
        let cfg = try withRandomState(MLXRandom.RandomState(seed: 53)) {
            try MLXInferenceEngine.attachLoRA(to: model, layers: [3], rank: 4)
        }
        defer { _ = PHMAdapterApplicator.revert(in: model) }
        _ = try QATAdapterApplicator.apply(
            to: model,
            config: QATTrainConfig(targetSpec: "affine:4:32", qarlEnabled: true),
            adapterScale: cfg.loraParameters.scale
        )
        let initialWeights = ADPOTrainer.cloneTrainable(model)
        let updatedB = model.trainableParameters().flattened().compactMap { key, arr -> (String, MLXArray)? in
            key.hasSuffix(".lora_b") ? (key, MLXArray.full(arr.shape, values: MLXArray(Float(0.25)), dtype: arr.dtype)) : nil
        }
        model.update(parameters: .unflattened(updatedB))
        eval(model as Module)

        let probeIn = MLXArray([Int32(5), 19, 42, 7, 13, 21, 9, 31])[.newAxis]
        let (trainedLogits, swappedLogits, restoredLogits) = QATAdapterApplicator.withCachedInference(in: model) {
            let before = model(probeIn, cache: nil).asType(.float32)
            eval(before)
            let swapped = ADPOTrainer.withTrainableWeights(initialWeights, in: model) {
                let out = model(probeIn, cache: nil).asType(.float32)
                eval(out)
                return out
            }
            let after = model(probeIn, cache: nil).asType(.float32)
            eval(after)
            return (before, swapped, after)
        }
        #expect(abs(trainedLogits - swappedLogits).max().item(Float.self) > 1e-3)
        #expect(abs(trainedLogits - restoredLogits).max().item(Float.self) < 1e-5)
    }
}
