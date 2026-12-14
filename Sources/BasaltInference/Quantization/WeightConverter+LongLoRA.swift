import BasaltCore
import Foundation
import MLX

extension LoRAUpdate {
    static func loadLongLoRAExtras(in directory: URL, modelKeys: [String: URL]) throws -> [String: MLXArray] {
        let extraURL = directory.appending(component: LongLoRAAdapterContainer.extraWeightsFile)
        guard FileManager.default.fileExists(atPath: extraURL.path) else { return [:] }
        let raw = try loadArrays(url: extraURL)
        var resolved: [String: MLXArray] = [:]
        for name in raw.keys.sorted() {
            guard let sourceName = Self.matchedKey(name, in: modelKeys), let tensor = raw[name] else {
                throw WeightConverter.Failure.malformed("LongLoRA extra weight '\(name)' does not exist in source model")
            }
            resolved[sourceName] = tensor
        }
        return resolved
    }
}

extension WeightConverter {
    func convertWithLongLoRAExtra(
        _ key: String,
        _ tensor: MLXArray,
        packed: PackedWeight?,
        lora: AdapterWeightMerger?,
        sourceQuantized: Bool
    ) throws -> [String: MLXArray]? {
        guard let extra = lora?.extras[key] else { return nil }
        let baseWeight = Self.dense(tensor, packed)
        guard extra.shape == baseWeight.shape else {
            throw Failure.malformed("LongLoRA extra weight '\(key)' shape \(extra.shape) does not match source \(baseWeight.shape)")
        }
        return encodeReplacedDenseWeight(
            key: key,
            tensor: tensor,
            packed: packed,
            resolved: extra.asType(baseWeight.dtype),
            sourceQuantized: sourceQuantized
        )
    }

    func convertWithFullRankDelta(
        _ key: String,
        _ tensor: MLXArray,
        packed: PackedWeight?,
        lora: AdapterWeightMerger?,
        sourceQuantized: Bool
    ) throws -> [String: MLXArray]? {
        guard let delta = lora?.denseDeltas[key] else { return nil }
        let baseWeight = Self.dense(tensor, packed)
        guard delta.shape == baseWeight.shape else {
            throw Failure.malformed("Full-rank delta '\(key)' shape \(delta.shape) does not match source \(baseWeight.shape)")
        }
        let merged = (baseWeight.asType(.float32) + delta.asType(.float32)).asType(baseWeight.dtype)
        return encodeReplacedDenseWeight(
            key: key,
            tensor: tensor,
            packed: packed,
            resolved: merged,
            sourceQuantized: sourceQuantized
        )
    }

    private func encodeReplacedDenseWeight(
        key: String,
        tensor: MLXArray,
        packed: PackedWeight?,
        resolved: MLXArray,
        sourceQuantized: Bool
    ) -> [String: MLXArray] {
        eval(resolved)
        if let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized) {
            return encodedSpecial(special, weight: resolved, base: Self.layerBase(key))
        }
        if let target = targetQuantization(key, resolved, packed: packed, sourceQuantized: sourceQuantized) {
            return encodeQuantizedTarget(resolved, target: target, packed: packed, base: Self.layerBase(key))
        }
        return [key: cast(resolved)]
    }
}
