import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension LoRAUpdate {
    init(qaLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(QALoRAAdapterConfiguration.self, from: qaLoRAData)
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let groupSize = configuration.qaloraParameters.groupSize
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("QA-LoRA layer \(base) is missing lora_b or matching base weight")
            }
            pairs[sourceBase] = Pair(a: a, b: b, qaGroupSize: groupSize)
        }
        guard !pairs.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds no QA-LoRA weights")
        }
        self.init(scale: configuration.qaloraParameters.scale, pairs: pairs)
    }

    init(irQLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(IRQLoRAAdapterConfiguration.self, from: irQLoRAData)
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("IR-QLoRA layer \(base) is missing lora_b or matching base weight")
            }
            let gamma = configuration.irQloraParameters.enableIRC ? arrays[base + ".irc_gamma"] : nil
            pairs[sourceBase] = Pair(a: a, b: b, ircGamma: gamma)
        }
        guard !pairs.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds no IR-QLoRA weights")
        }
        self.init(scale: configuration.irQloraParameters.scale, pairs: pairs)
    }

    static func canMergeZeroDequant(
        pair: Pair,
        packed: PackedWeight?,
        target: BaseConfiguration.Quantization?,
        special: WeightConverter.SpecialFormat?,
        requiresCanonicalDecode: Bool
    ) -> Bool {
        guard !requiresCanonicalDecode,
              special == nil,
              let qaGroupSize = pair.qaGroupSize,
              pair.m == nil,
              pair.e == nil,
              pair.ircGamma == nil,
              let packed,
              let target,
              packed.quantization.asTuple == target.asTuple,
              packed.quantization.mode == .affine,
              packed.biases != nil,
              !packed.directGlobalScale,
              qaGroupSize >= packed.quantization.groupSize,
              qaGroupSize.isMultiple(of: packed.quantization.groupSize) else {
            return false
        }
        return true
    }

    static func mergeZeroDequant(
        tensor: MLXArray,
        packed: PackedWeight,
        pair: Pair,
        scale: Float,
        base: String
    ) throws -> [String: MLXArray] {
        guard let qaGroupSize = pair.qaGroupSize, let biases = packed.biases else {
            throw WeightConverter.Failure.refused("zero-dequant merge on \(base) requires QA-LoRA weights and affine biases")
        }
        guard packed.quantization.mode == .affine,
              qaGroupSize >= packed.quantization.groupSize,
              qaGroupSize.isMultiple(of: packed.quantization.groupSize) else {
            throw WeightConverter.Failure.refused(
                "zero-dequant merge on \(base) requires affine mode and QA group size \(qaGroupSize) divisible by \(packed.quantization.groupSize)"
            )
        }
        let deltaZ = QALoRAMath.zeroDequantDelta(
            loraA: pair.a,
            loraB: pair.b,
            qaGroupSize: qaGroupSize,
            targetGroupSize: packed.quantization.groupSize,
            scale: scale
        )
        guard deltaZ.shape == biases.shape else {
            throw WeightConverter.Failure.malformed("QA-LoRA \(base): deltaZ \(deltaZ.shape) does not fit biases \(biases.shape)")
        }
        let updatedBiases = (biases.asType(.float32) + deltaZ).asType(biases.dtype)
        eval(updatedBiases)
        var nextPacked = packed
        nextPacked.biases = updatedBiases
        return nextPacked.arrays(base, weight: tensor)
    }

    static func qaLoRADelta(a: MLXArray, b: MLXArray, qaGroupSize: Int) -> MLXArray {
        let groupDelta = (MLXArray(Float(1.0) / Float(qaGroupSize)) * matmul(a.asType(.float32), b.asType(.float32))).T
        return MLX.repeated(groupDelta, count: qaGroupSize, axis: -1)
    }
}
