import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension LoRAUpdate {
    init(ia3Data: Data, directory: URL, keys: [String: URL]) throws {
        let config = try JSONDecoder().decode(IA3AdapterConfiguration.self, from: ia3Data)
        try config.ia3Parameters.validate(prefix: "ia3")
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        var ia3Vectors: [String: (scale: MLXArray, axis: IA3Axis)] = [:]
        let suffix = ".\(IA3Math.scaleKey)"
        for (key, vector) in arrays where key.hasSuffix(suffix) {
            let base = String(key.dropLast(suffix.count))
            guard let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("IA3 layer \(base) does not match a weight in the source model")
            }
            guard vector.ndim == 1 else {
                throw WeightConverter.Failure.malformed("IA3 scale \(key) must be 1D, got \(vector.shape)")
            }
            let axis = config.axisByModule?[base] ?? config.axisByModule?[sourceBase] ?? config.ia3Parameters.axis(forKey: base)
            ia3Vectors[sourceBase] = (scale: vector, axis: axis)
        }
        guard !ia3Vectors.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds no IA3 scale vectors")
        }
        self.init(ia3Vectors: ia3Vectors)
    }

    static func checkMergeableFineTuneType(_ fineTuneType: String?, directory: URL) throws {
        guard let fineTuneType else { return }
        switch fineTuneType {
        case "adapter_h", "adapter_p", "mam", "unipelt":
            throw BasaltError.invalidRequestStructure(
                details: "adapter '\(directory.lastPathComponent)' uses nonlinear bottleneck method '\(fineTuneType)', which is non-mergeable and must run unmerged"
            )
        case "prompt_tuning", "p_tuning", "prefix_tuning":
            throw BasaltError.invalidRequestStructure(
                details: "adapter '\(directory.lastPathComponent)' uses soft-prompt method '\(fineTuneType)', which is non-mergeable into static linear weights"
            )
        default:
            return
        }
    }

    static func mergeIA3Weight(
        _ weight: MLXArray,
        scale: MLXArray,
        axis: IA3Axis,
        layer: String
    ) throws -> MLXArray {
        guard weight.ndim == 2 else {
            throw WeightConverter.Failure.malformed("IA3 layer \(layer): expected 2D weight matrix, got \(weight.shape)")
        }
        let expectedDim = axis == .output ? weight.dim(0) : weight.dim(1)
        guard scale.ndim == 1, scale.dim(0) == expectedDim else {
            throw WeightConverter.Failure.malformed(
                "IA3 layer \(layer): scale length \(scale.shape) does not match \(axis.rawValue) dim \(expectedDim)"
            )
        }
        return IA3Math.applyScale(scale, axis: axis, toWeight: weight).asType(weight.dtype)
    }

    struct IA3AffineMergeContext {
        let tensor: MLXArray
        let packed: PackedWeight?
        let target: BaseConfiguration.Quantization?
        let special: WeightConverter.SpecialFormat?
        let requiresCanonicalDecode: Bool
        let base: String
    }

    init(ia3Vectors: [String: (scale: MLXArray, axis: IA3Axis)]) {
        self.init(scale: 1.0, pairs: [:], ia3Vectors: ia3Vectors)
    }

    static func tryZeroErrorAffineIA3OutputMerge(
        scale: MLXArray,
        axis: IA3Axis,
        context: IA3AffineMergeContext
    ) -> [String: MLXArray]? {
        guard axis == .output,
              !context.requiresCanonicalDecode,
              context.special == nil,
              let packed = context.packed,
              let target = context.target,
              packed.quantization.asTuple == target.asTuple,
              packed.quantization.mode == .affine,
              let biases = packed.biases,
              !packed.directGlobalScale,
              scale.ndim == 1,
              scale.dim(0) == packed.scales.dim(0) else {
            return nil
        }
        let s = scale.asType(.float32).reshaped([-1, 1])
        let scaledScales = (packed.scales.asType(.float32) * s).asType(packed.scales.dtype)
        let scaledBiases = (biases.asType(.float32) * s).asType(biases.dtype)
        return PackedWeight(
            scales: scaledScales,
            biases: scaledBiases,
            quantization: packed.quantization
        ).arrays(context.base, weight: context.tensor)
    }
}

extension WeightConverter {
    func convertWithIA3(
        _ key: String,
        _ tensor: MLXArray,
        packed: PackedWeight?,
        lora: LoRAUpdate?,
        sourceQuantized: Bool
    ) throws -> (outputs: [String: MLXArray], zeroDequantMerged: Bool)? {
        let isWeight = key.hasSuffix(".weight")
        let isBias = key.hasSuffix(".bias")
        let base = isWeight ? String(key.dropLast(".weight".count)) : (isBias ? String(key.dropLast(".bias".count)) : key)
        guard let ia3 = lora?.ia3Vectors[base] else { return nil }
        if isBias, ia3.axis == .output {
            guard tensor.ndim == 1, ia3.scale.ndim == 1, ia3.scale.dim(0) == tensor.dim(0) else {
                throw WeightConverter.Failure.malformed("IA3 layer \(base): bias shape \(tensor.shape) does not match scale shape \(ia3.scale.shape)")
            }
            let scaled = (tensor.asType(.float32) * ia3.scale.asType(.float32)).asType(tensor.dtype)
            return ([key: scaled], false)
        }
        guard isWeight else { return nil }
        let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let target = targetQuantization(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let mergeContext = LoRAUpdate.IA3AffineMergeContext(
            tensor: tensor,
            packed: packed,
            target: target,
            special: special,
            requiresCanonicalDecode: requiresCanonicalDecode,
            base: base
        )
        if let fast = LoRAUpdate.tryZeroErrorAffineIA3OutputMerge(scale: ia3.scale, axis: ia3.axis, context: mergeContext) {
            return (fast, true)
        }
        var weight = Self.dense(tensor, packed)
        weight = try LoRAUpdate.mergeIA3Weight(weight, scale: ia3.scale, axis: ia3.axis, layer: base)
        if let special { return (encodedSpecial(special, weight: weight, base: base), false) }
        guard let target else { return ([key: cast(weight)], false) }
        return (encodeQuantizedTarget(weight, target: target, packed: packed, base: base), false)
    }
}
