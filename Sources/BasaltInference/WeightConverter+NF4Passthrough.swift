import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension WeightConverter {
    static func recordingNF4Passthrough(_ config: [String: Any], _ layout: SourceLayout) -> [String: Any] {
        guard let quantization = layout.quantization else { return config }
        var block = config["quantization"] as? [String: Any] ?? [:]
        for key in layout.shardOf.keys where key.hasSuffix(".biases") {
            let base = String(key.dropLast(".biases".count))
            guard layout.shardOf[base + ".scales"] != nil, !isLinearPath(base + ".weight"),
                  let layer = quantization.resolvedQuantization(layer: base) else { continue }
            for name in MixedBits.loaderNames(base) { block[name] = ["bits": layer.bits, "group_size": layer.groupSize, "mode": "affine"] }
        }
        var next = config
        next["quantization"] = block
        return next
    }

    static func recordingNonLinearPassthrough(_ config: [String: Any], _ layout: SourceLayout) -> [String: Any] {
        guard let quantization = layout.quantization else { return config }
        var block = config["quantization"] as? [String: Any] ?? [:]
        for key in layout.shardOf.keys where key.hasSuffix(".scales") {
            let base = String(key.dropLast(".scales".count))
            guard !isLinearPath(base + ".weight"),
                  let layer = quantization.resolvedQuantization(layer: base) else { continue }
            for name in MixedBits.loaderNames(base) {
                block[name] = ["bits": layer.bits, "group_size": layer.groupSize, "mode": layer.mode.rawValue]
            }
        }
        var next = config
        next["quantization"] = block
        return next
    }

    static func nonLinearQuantizationEntries(in config: [String: Any]) -> [String: Any] {
        var entries: [String: Any] = [:]
        let reserved: Set<String> = ["bits", "group_size", "mode", "quant_method"]
        for section in [config["quantization"] as? [String: Any], config["quantization_config"] as? [String: Any]].compactMap({ $0 }) {
            for (key, value) in section where !reserved.contains(key) {
                guard let dict = value as? [String: Any],
                      dict["bits"] != nil,
                      dict["group_size"] != nil,
                      dict["mode"] != nil,
                      !isLinearPath(key + ".weight") else { continue }
                entries[key] = dict
            }
        }
        return entries
    }

    enum SpecialFormat {
        case nf4(Int)
        case mxfp4
        case nvfp4
    }

    func specialFormat(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, sourceQuantized: Bool
    ) -> SpecialFormat? {
        switch precision {
        case .nf4(let groupSize)
            where Self.takesNF4(key, tensor, packed: packed, sourceQuantized: sourceQuantized, groupSize: groupSize, allowBareExperts: allowsBareStackedExperts):
            return .nf4(groupSize)
        case .mxfp4
            where Self.quantizable(key, tensor, packed: packed, sourceQuantized: sourceQuantized, groupSize: 32, allowBareExperts: allowsBareStackedExperts):
            return .mxfp4
        case .nvfp4
            where Self.isLinearPath(key, allowBareExperts: allowsBareStackedExperts)
                && Self.quantizable(key, tensor, packed: packed, sourceQuantized: sourceQuantized, groupSize: 32, allowBareExperts: allowsBareStackedExperts):
            return .nvfp4
        default:
            return nil
        }
    }

    func encodedSpecial(_ format: SpecialFormat, weight: MLXArray, base: String) -> [String: MLXArray] {
        switch format {
        case .nf4(let groupSize):
            let (codes, scales) = NF4Metal.quantized(weight, groupSize: groupSize)
            return [base + ".weight": codes, base + ".scales": scales]
        case .mxfp4:
            return encodeQuantizedTarget(
                weight, target: BaseConfiguration.Quantization(groupSize: 32, bits: 4, mode: .mxfp4),
                packed: nil, base: base)
        case .nvfp4:
            let (wq, scales, global) = Self.quantizedNVFP4(weight)
            return [base + ".weight": wq, base + ".scales": scales, base + ".global_scale": global]
        }
    }

    func unchangedOutput(
        _ key: String, _ tensor: MLXArray, packed: PackedWeight?, special: SpecialFormat?, target: BaseConfiguration.Quantization?
    ) -> [String: MLXArray]? {
        guard special == nil else { return nil }
        if let packed, let target, packed.quantization.asTuple == target.asTuple,
           !packed.directGlobalScale || precision == .source {
            return packed.arrays(Self.layerBase(key), weight: tensor)
        }
        if packed == nil, target == nil { return [key: cast(tensor)] }
        return nil
    }
}

enum NF4Passthrough {
    struct Layer: Sendable {
        let bits: Int
        let groupSize: Int
    }

    static func affineLayers(in config: [String: Any]?) -> [String: Layer] {
        let block = config?["quantization"] as? [String: Any] ?? [:]
        var layers: [String: Layer] = [:]
        for (key, value) in block {
            guard let entry = value as? [String: Any], entry["mode"] as? String == "affine",
                  let bits = entry["bits"] as? Int, let group = entry["group_size"] as? Int else { continue }
            layers[key] = Layer(bits: bits, groupSize: group)
        }
        return layers
    }

    static func dequantized(
        _ weight: MLXArray, scales: MLXArray, biases: MLXArray, base: String,
        layers: [String: Layer], dtype: DType
    ) throws -> MLXArray {
        guard let layer = LayerPathCandidates.candidates(for: base).lazy.compactMap({ layers[$0] }).first else {
            throw BasaltError.modelConfigurationInvalid(path: base, reason: "an affine layer in an nf4 pack has no recorded bits and group size; reconvert it with a current basalt")
        }
        return MLX.dequantized(weight, scales: scales, biases: biases, groupSize: layer.groupSize, bits: layer.bits, mode: .affine, dtype: dtype)
    }
}
