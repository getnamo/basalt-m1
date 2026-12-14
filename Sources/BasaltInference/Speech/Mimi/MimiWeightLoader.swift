import Foundation
import MLX
import MLXNN
import BasaltCore

package enum MimiWeightLoader {
    package struct StrictLoadReport: Sendable, Equatable {
        package let checkpointKeyCount: Int
        package let modelParameterCount: Int
        package let fusedWeightNormCount: Int
        package let emaCodebookCount: Int
    }

    fileprivate struct MappingContext {
        let raw: [String: MLXArray]
        let expected: [String: MLXArray]
        let config: MimiCodecConfig
        let path: String
    }

    package static func loadStrict(
        fromDirectory directory: URL,
        into codec: MimiStreamingCodec
    ) throws(BasaltError) -> StrictLoadReport {
        if let preferred = resolvePreferredSingleFile(in: directory) {
            return try loadStrict(from: preferred, into: codec)
        }
        let (raw, sourcePath) = try TTSStrictWeightLoader.loadDirectoryTensors(
            in: directory,
            preferredSingleFiles: ["model.safetensors"],
            allowMultiFileFallback: true,
            family: "mimi"
        )
        let scoped = isolateMimiScope(raw)
        return try applyStrictTensors(scoped, path: sourcePath, into: codec)
    }

    package static func loadStrict(
        from fileURL: URL,
        into codec: MimiStreamingCodec
    ) throws(BasaltError) -> StrictLoadReport {
        let raw = try TTSStrictWeightLoader.loadSafetensors(at: fileURL, family: "mimi")
        let scoped = isolateMimiScope(raw)
        return try applyStrictTensors(scoped, path: fileURL.path, into: codec)
    }

    private static func isolateMimiScope(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        let mimiPrefixed = raw.filter { $0.key.hasPrefix("mimi.") }
        guard !mimiPrefixed.isEmpty else { return raw }
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(mimiPrefixed.count)
        for (key, value) in mimiPrefixed {
            out[String(key.dropFirst("mimi.".count))] = value
        }
        return out
    }

    package static func applyStrictDictionary(
        _ raw: [String: MLXArray],
        path: String,
        into codec: MimiStreamingCodec
    ) throws(BasaltError) -> StrictLoadReport {
        let scoped = isolateMimiScope(raw)
        return try applyStrictTensors(scoped, path: path, into: codec)
    }

    private static func applyStrictTensors(
        _ raw: [String: MLXArray],
        path: String,
        into codec: MimiStreamingCodec
    ) throws(BasaltError) -> StrictLoadReport {
        let expected = Dictionary(uniqueKeysWithValues: codec.parameters().flattened())
        let context = MappingContext(raw: raw, expected: expected, config: codec.config, path: path)
        var consumed = Set<String>()
        var mapped: [String: MLXArray] = [:]
        var fusedCount = 0
        var emaCount = 0

        for key in raw.keys.sorted() where !consumed.contains(key) {
            if isIgnoredMetadata(key) {
                consumed.insert(key)
                continue
            }
            if key.hasSuffix(".weight_g") {
                try consumeWeightNorm(gKey: key, context: context, consumed: &consumed, mapped: &mapped)
                fusedCount += 1
            } else if key.hasSuffix(".weight_v") {
                let prefix = String(key.dropLast(9))
                guard raw[prefix + ".weight_g"] != nil else {
                    throw .weightsCorrupted(path: path, reason: "mimi: missing weight_g for '\(key)'")
                }
            } else if key.hasSuffix(".embed_sum") || key.hasSuffix("._codebook.embed_sum") {
                try consumeEMACodebook(sumKey: key, context: context, consumed: &consumed, mapped: &mapped)
                emaCount += 1
            } else if key.hasSuffix(".cluster_usage") || key.hasSuffix(".inited") {
                consumed.insert(key)
            } else if let tensor = raw[key] {
                consumed.insert(key)
                try consumeStandardTensor(key: key, tensor: tensor, context: context, mapped: &mapped)
            }
        }

        let unconsumed = Set(raw.keys).subtracting(consumed)
        guard unconsumed.isEmpty else {
            let sample = unconsumed.sorted().prefix(5).joined(separator: ", ")
            throw .weightsCorrupted(path: path, reason: "mimi: \(unconsumed.count) unconsumed tensors [\(sample)]")
        }
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expected,
            mapped: mapped,
            into: codec,
            family: "mimi",
            path: path
        )
        return StrictLoadReport(
            checkpointKeyCount: raw.count,
            modelParameterCount: expected.count,
            fusedWeightNormCount: fusedCount,
            emaCodebookCount: emaCount
        )
    }

    private static func isIgnoredMetadata(_ key: String) -> Bool {
        key.hasSuffix(".initialized") || key.hasSuffix(".codebook.initialized") || key == "initted" || key == "step"
    }
}

private extension MimiWeightLoader {
    static func resolvePreferredSingleFile(in directory: URL) -> URL? {
        for name in ["mimi.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors"] {
            let candidate = directory.appending(component: name)
            if TTSStrictWeightLoader.isRegularFile(candidate) {
                return candidate
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries
            .filter {
                $0.lastPathComponent.hasPrefix("tokenizer-")
                    && $0.pathExtension.lowercased() == "safetensors"
                    && TTSStrictWeightLoader.isRegularFile($0)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .first
    }

    static func consumeWeightNorm(
        gKey: String,
        context: MappingContext,
        consumed: inout Set<String>,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        let prefix = String(gKey.dropLast(9))
        let vKey = prefix + ".weight_v"
        guard let g = context.raw[gKey], let v = context.raw[vKey] else {
            throw .weightsCorrupted(path: context.path, reason: "mimi: missing weight_v for '\(gKey)'")
        }
        consumed.insert(gKey)
        consumed.insert(vKey)
        let fused = try TTSStrictWeightLoader.fuseWeightNorm(
            g: g, v: v, key: prefix, family: "mimi", path: context.path
        )
        let targetKey = remapKey(prefix + ".weight", config: context.config)
        try insertAligned(targetKey, tensor: fused, context: context, mapped: &mapped)
    }

    static func consumeEMACodebook(
        sumKey: String,
        context: MappingContext,
        consumed: inout Set<String>,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        let prefix = String(sumKey.dropLast(".embed_sum".count))
        let usageKey = prefix + ".cluster_usage"
        guard let sum = context.raw[sumKey] else { return }
        guard let usage = context.raw[usageKey] else {
            throw .weightsCorrupted(path: context.path, reason: "mimi: missing cluster_usage for '\(sumKey)'")
        }
        consumed.insert(sumKey)
        consumed.insert(usageKey)
        let denom = maximum(usage.asType(.float32).expandedDimensions(axis: -1), MLXArray(Float(1e-5)))
        let weight = sum.asType(.float32) / denom
        let targetKey = remapKey(prefix + ".weight", config: context.config)
        try insertAligned(targetKey, tensor: weight, context: context, mapped: &mapped)
    }

    static func consumeStandardTensor(
        key: String,
        tensor: MLXArray,
        context: MappingContext,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        let mappedKey = remapKey(key, config: context.config)
        if mappedKey.hasSuffix(".self_attn.in_proj_weight") {
            let base = String(mappedKey.dropLast("in_proj_weight".count))
            guard tensor.ndim == 2, tensor.dim(0).isMultiple(of: 3) else {
                throw .weightsCorrupted(path: context.path, reason: "mimi: invalid in_proj_weight shape \(tensor.shape)")
            }
            let chunk = tensor.dim(0) / 3
            let f32 = tensor.asType(.float32)
            try insertAligned(base + "q_proj.weight", tensor: f32[0 ..< chunk], context: context, mapped: &mapped)
            try insertAligned(base + "k_proj.weight", tensor: f32[chunk ..< (2 * chunk)], context: context, mapped: &mapped)
            try insertAligned(base + "v_proj.weight", tensor: f32[(2 * chunk)...], context: context, mapped: &mapped)
            return
        }
        try insertAligned(mappedKey, tensor: tensor, context: context, mapped: &mapped)
    }

    static func insertAligned(
        _ targetKey: String,
        tensor: MLXArray,
        context: MappingContext,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: context.path, reason: "mimi: duplicate mapped tensor '\(targetKey)'")
        }
        guard let expected = context.expected[targetKey] else {
            throw .weightsCorrupted(path: context.path, reason: "mimi: unexpected mapped tensor '\(targetKey)'")
        }
        let aligned = alignTensor(tensor, to: expected.shape, key: targetKey)
        mapped[targetKey] = aligned
    }

    static func alignTensor(_ tensor: MLXArray, to targetShape: [Int], key: String) -> MLXArray {
        let out = tensor.asType(.float32)
        if out.shape == targetShape { return out }
        if out.ndim == 3 && targetShape.count == 2 && out.dim(2) == 1 {
            let squeezed = out.squeezed(axis: 2)
            if squeezed.shape == targetShape { return squeezed }
        }
        if out.ndim == 3 && targetShape.count == 3 {
            if key.contains(".upsample.") || key.hasPrefix("upsample.") {
                if [out.dim(1), out.dim(2), out.dim(0)] == targetShape {
                    return out.transposed(1, 2, 0)
                }
                if [out.dim(0), out.dim(2), out.dim(1)] == targetShape {
                    return out.transposed(0, 2, 1)
                }
            } else if [out.dim(0), out.dim(2), out.dim(1)] == targetShape {
                return out.transposed(0, 2, 1)
            }
        }
        return out
    }
}

extension MimiWeightLoader {
    static func remapKey(_ raw: String, config: MimiCodecConfig) -> String {
        var key = raw.hasPrefix("mimi.") ? String(raw.dropFirst("mimi.".count)) : raw
        if key.hasPrefix("encoder.model.") {
            key = remapSeanNetEncoder(key, prefix: "encoder.model.", config: config)
        } else if key.hasPrefix("encoder.layers.") {
            key = remapSeanNetEncoder(key, prefix: "encoder.layers.", config: config)
        } else if key.hasPrefix("decoder.model.") {
            key = remapSeanNetDecoder(key, prefix: "decoder.model.", config: config)
        } else if key.hasPrefix("decoder.layers.") {
            key = remapSeanNetDecoder(key, prefix: "decoder.layers.", config: config)
        }
        if key.hasPrefix("encoder_transformer.transformer.") {
            key = "encoder_transformer." + key.dropFirst("encoder_transformer.transformer.".count)
        } else if key.hasPrefix("decoder_transformer.transformer.") {
            key = "decoder_transformer." + key.dropFirst("decoder_transformer.transformer.".count)
        }
        key = remapTransformerSuffix(key)
        if key.hasPrefix("quantizer.") {
            key = remapQuantizerKey(key)
        }
        key = key.replacingOccurrences(of: "downsample.conv.conv.", with: "downsample.conv.")
            .replacingOccurrences(of: "upsample.convtr.convtr.", with: "upsample.conv.")
            .replacingOccurrences(of: ".convtr.", with: ".conv.")
        return key
    }

    private static func remapSeanNetEncoder(_ key: String, prefix: String, config: MimiCodecConfig) -> String {
        let rest = String(key.dropFirst(prefix.count))
        guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return key }
        let tail = String(rest[rest.index(after: dot)...])
        if idx == 0 { return "encoder.init_conv." + normalizeConvTail(tail) }
        let blockStride = config.architecture.residualLayers + 2
        let stagesCount = config.strides.count
        let finalIdx = 1 + stagesCount * blockStride + 1
        if idx == finalIdx { return "encoder.final_conv." + normalizeConvTail(tail) }
        let zeroBased = idx - 1
        let stage = zeroBased / blockStride
        let offset = zeroBased % blockStride
        if offset < config.architecture.residualLayers {
            return "encoder.stages.\(stage).residuals.\(offset)." + normalizeResBlockTail(tail)
        }
        return "encoder.stages.\(stage).downsample." + normalizeConvTail(tail)
    }

    private static func remapSeanNetDecoder(_ key: String, prefix: String, config: MimiCodecConfig) -> String {
        let rest = String(key.dropFirst(prefix.count))
        guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return key }
        let tail = String(rest[rest.index(after: dot)...])
        if idx == 0 { return "decoder.init_conv." + normalizeConvTail(tail) }
        let blockStride = config.architecture.residualLayers + 2
        let stagesCount = config.strides.count
        let finalIdx = 1 + stagesCount * blockStride + 1
        if idx == finalIdx { return "decoder.final_conv." + normalizeConvTail(tail) }
        let zeroBased = idx - 1
        let stage = zeroBased / blockStride
        let offset = zeroBased % blockStride
        if offset == 1 {
            return "decoder.stages.\(stage).upsample." + normalizeConvTail(tail)
        }
        let resIdx = max(0, offset - 2)
        return "decoder.stages.\(stage).residuals.\(resIdx)." + normalizeResBlockTail(tail)
    }

    private static func normalizeConvTail(_ tail: String) -> String {
        tail.replacingOccurrences(of: "conv.conv.", with: "conv.")
            .replacingOccurrences(of: "convtr.convtr.", with: "conv.")
            .replacingOccurrences(of: "convtr.", with: "conv.")
    }

    private static func normalizeResBlockTail(_ tail: String) -> String {
        tail.replacingOccurrences(of: "block.1.", with: "conv1.")
            .replacingOccurrences(of: "block.3.", with: "conv2.")
            .replacingOccurrences(of: "conv.conv.", with: "conv.")
    }

    private static func remapTransformerSuffix(_ key: String) -> String {
        key.replacingOccurrences(of: ".self_attn.out_proj.", with: ".self_attn.o_proj.")
            .replacingOccurrences(of: ".norm1.", with: ".input_layernorm.")
            .replacingOccurrences(of: ".norm2.", with: ".post_attention_layernorm.")
            .replacingOccurrences(of: ".layer_scale_1.scale", with: ".self_attn_layer_scale")
            .replacingOccurrences(of: ".layer_scale_2.scale", with: ".mlp_layer_scale")
            .replacingOccurrences(of: ".self_attn_layer_scale.scale", with: ".self_attn_layer_scale")
            .replacingOccurrences(of: ".mlp_layer_scale.scale", with: ".mlp_layer_scale")
            .replacingOccurrences(of: ".mlp.fc1.", with: ".fc1.")
            .replacingOccurrences(of: ".mlp.fc2.", with: ".fc2.")
            .replacingOccurrences(of: ".linear1.", with: ".fc1.")
            .replacingOccurrences(of: ".linear2.", with: ".fc2.")
    }

    private static func remapQuantizerKey(_ key: String) -> String {
        var out = key.replacingOccurrences(of: "quantizer.rvq_first.", with: "quantizer.semantic.")
            .replacingOccurrences(of: "quantizer.rvq_rest.", with: "quantizer.acoustic.")
            .replacingOccurrences(of: "quantizer.semantic_residual_vector_quantizer.", with: "quantizer.semantic.")
            .replacingOccurrences(of: "quantizer.acoustic_residual_vector_quantizer.", with: "quantizer.acoustic.")
        if out.hasSuffix("._codebook.embed") {
            out = String(out.dropLast("._codebook.embed".count)) + ".weight"
        } else if out.hasSuffix(".codebook.embed") {
            out = String(out.dropLast(".codebook.embed".count)) + ".weight"
        }
        out = out.replacingOccurrences(of: "._codebook.embed.", with: ".")
            .replacingOccurrences(of: ".codebook.embed.", with: ".")
            .replacingOccurrences(of: "._codebook.", with: ".")
            .replacingOccurrences(of: ".codebook.", with: ".")
        return out.replacingOccurrences(of: ".vq.layers.", with: ".codebooks.")
            .replacingOccurrences(of: ".layers.", with: ".codebooks.")
    }
}
