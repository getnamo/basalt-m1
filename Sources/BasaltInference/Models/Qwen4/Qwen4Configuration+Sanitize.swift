import Foundation
import MLX

enum Qwen4Checkpoint {
    private static let foldOneNormSuffixes = [
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".hc_norm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    ]

    private static let pleMetadataSuffixes = [
        ".layer_multipliers",
        ".ngram_heads_offsets",
        ".ngram_heads_vocab_sizes",
        ".ngram_head_offsets",
        ".ngram_head_vocab_sizes",
    ]

    static func isPreFoldedMLXLMCheckpoint(_ weights: [String: MLXArray], config: Qwen4Configuration) -> Bool {
        let hasSeparateBlockInject = weights.keys.contains { $0.contains(".block_inject_weight.") }
        let hasShards = weights.keys.contains {
            $0.contains(".ngram_embedding.shard_") || $0.contains(".ngram_embedding.shards.")
        }
        guard !hasSeparateBlockInject, !hasShards else { return false }
        let fusedRows = config.hcLowrank + config.hcCount
        let hasFusedInputMix = weights.contains { key, value in
            key.hasSuffix(".input_mix_weight_down.weight") && value.ndim >= 1 && value.dim(0) == fusedRows
        }
        return hasFusedInputMix || weights.keys.contains(where: isPerHeadNGramKey)
    }

    private static func isPerHeadNGramKey(_ key: String) -> Bool {
        guard let range = key.range(of: ".ngram_embedding.") else { return false }
        let rest = key[range.upperBound...]
        guard let dot = rest.firstIndex(of: ".") else { return false }
        return Int(rest[..<dot]) != nil
    }

    static func sanitizeText(
        _ weights: [String: MLXArray],
        config: Qwen4Configuration,
        pleConvKernelSize: Int? = nil
    ) -> [String: MLXArray] {
        let unfoldNorms = isPreFoldedMLXLMCheckpoint(weights, config: config)
        var out = [String: MLXArray](minimumCapacity: weights.count)
        for (rawKey, value) in weights {
            if isIgnoredTextKey(rawKey, config: config) { continue }
            var key = remapTextKey(rawKey)
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            if !key.hasPrefix("lm_head.") && !key.hasPrefix("model.") {
                key = "model." + key
            }
            var tensor = normalizeTensor(value, forKey: key, config: config, pleConvKernelSize: pleConvKernelSize)
            if unfoldNorms && shouldUnfoldNorm(key: key) {
                tensor = (tensor.asType(.float32) - Float(1.0)).asType(tensor.dtype)
            }
            out[key] = tensor
        }
        splitFusedInputMixDown(&out, config: config)
        return out
    }

    static func sanitizeMultimodal(
        _ weights: [String: MLXArray],
        config: Qwen4Configuration,
        pleConvKernelSize: Int? = nil
    ) -> [String: MLXArray] {
        let unfoldNorms = isPreFoldedMLXLMCheckpoint(weights, config: config)
        var out = [String: MLXArray](minimumCapacity: weights.count)
        for (rawKey, value) in weights {
            if isDroppedMetadataKey(rawKey) { continue }
            let key = remapMultimodalKey(rawKey)
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            var tensor = normalizeTensor(value, forKey: key, config: config, pleConvKernelSize: pleConvKernelSize)
            if unfoldNorms && shouldUnfoldNorm(key: key) {
                tensor = (tensor.asType(.float32) - Float(1.0)).asType(tensor.dtype)
            }
            out[key] = tensor
        }
        splitFusedInputMixDown(&out, config: config)
        return out
    }

    private static func shouldUnfoldNorm(key: String) -> Bool {
        if key.hasPrefix("model.visual.") || key.hasPrefix("visual.") || key.contains("vision_tower.") {
            return false
        }
        if key.hasSuffix(".linear_attn.norm.weight") {
            return false
        }
        return foldOneNormSuffixes.contains { key.hasSuffix($0) }
    }
}

extension Qwen4Checkpoint {
    private static func isDroppedMetadataKey(_ key: String) -> Bool {
        if key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("mtp.")
            || key.contains(".mtp.")
            || key.hasPrefix("mtp_")
            || key.contains(".mtp_") {
            return true
        }
        return pleMetadataSuffixes.contains { key.hasSuffix($0) }
    }

    private static func isIgnoredTextKey(_ key: String, config: Qwen4Configuration) -> Bool {
        if isDroppedMetadataKey(key) { return true }
        if key.hasPrefix("model.visual.")
            || key.hasPrefix("visual.")
            || key.hasPrefix("model.vision_tower.")
            || key.hasPrefix("vision_tower.") {
            return true
        }
        if let idx = layerIndex(from: key), idx >= config.numHiddenLayers { return true }
        return false
    }

    private static func layerIndex(from key: String) -> Int? {
        let stripped = remapTextKey(key)
        let parts = stripped.split(separator: ".", maxSplits: 3)
        guard parts.count >= 3, parts[0] == "model", parts[1] == "layers" else { return nil }
        return Int(parts[2])
    }

    private static func remapTextKey(_ key: String) -> String {
        if key.hasPrefix("model.language_model.") {
            return "model." + key.dropFirst("model.language_model.".count)
        }
        if key.hasPrefix("language_model.model.") {
            return "model." + key.dropFirst("language_model.model.".count)
        }
        if key.hasPrefix("language_model.lm_head.") {
            return "lm_head." + key.dropFirst("language_model.lm_head.".count)
        }
        if key.hasPrefix("language_model.") {
            return "model." + key.dropFirst("language_model.".count)
        }
        return key
    }

    private static func remapMultimodalKey(_ key: String) -> String {
        if key.hasPrefix("model.vision_tower.") {
            return "model.visual." + key.dropFirst("model.vision_tower.".count)
        }
        if key.hasPrefix("vision_tower.") {
            return "model.visual." + key.dropFirst("vision_tower.".count)
        }
        if key.hasPrefix("model.visual.") || key.hasPrefix("model.language_model.") || key.hasPrefix("lm_head.") {
            return key
        }
        if key.hasPrefix("visual.") {
            return "model." + key
        }
        if key.hasPrefix("language_model.model.") {
            return "model.language_model." + key.dropFirst("language_model.model.".count)
        }
        if key.hasPrefix("language_model.lm_head.") {
            return "lm_head." + key.dropFirst("language_model.lm_head.".count)
        }
        if key.hasPrefix("language_model.") {
            return "model." + key
        }
        if key.hasPrefix("model.") {
            return "model.language_model." + key.dropFirst("model.".count)
        }
        return "model.language_model." + key
    }

    private static func normalizeTensor(
        _ value: MLXArray,
        forKey key: String,
        config: Qwen4Configuration,
        pleConvKernelSize: Int?
    ) -> MLXArray {
        if key.hasSuffix(".conv1d.weight") {
            let expectedKernel = key.hasSuffix(".ple.conv1d.weight")
                ? (pleConvKernelSize ?? config.linearConvKernelDim)
                : config.linearConvKernelDim
            if value.ndim == 3, value.dim(1) == 1, value.dim(2) == expectedKernel, expectedKernel != 1 {
                return value.swappedAxes(1, 2)
            }
        }
        if key.hasSuffix(".patch_embed.proj.weight") {
            return normalizePatchEmbedWeight(value, vision: config.visionConfig)
        }
        return value
    }

    private static func normalizePatchEmbedWeight(
        _ value: MLXArray,
        vision: Qwen4VisionConfiguration?
    ) -> MLXArray {
        let inChannels = vision?.inChannels ?? 3
        if value.ndim == 2, let vision {
            let expectedCols = vision.inChannels * vision.temporalPatchSize * vision.patchSize * vision.patchSize
            if value.dim(1) == expectedCols {
                return value
                    .reshaped(value.dim(0), vision.inChannels, vision.temporalPatchSize, vision.patchSize, vision.patchSize)
                    .transposed(0, 2, 3, 4, 1)
            }
        }
        if value.ndim == 5, value.dim(1) == inChannels, value.dim(4) != inChannels {
            return value.transposed(0, 2, 3, 4, 1)
        }
        return value
    }
}

extension Qwen4Checkpoint {
    static func splitFusedInputMixDown(_ out: inout [String: MLXArray], config: Qwen4Configuration) {
        let lowrank = config.hcLowrank
        let fusedRows = lowrank + config.hcCount
        let weightKeys = out.keys.filter { $0.hasSuffix(".input_mix_weight_down.weight") }
        for weightKey in weightKeys {
            guard let weight = out[weightKey], weight.ndim == 2, weight.dim(0) == fusedRows else { continue }
            let base = String(weightKey.dropLast(".input_mix_weight_down.weight".count))
            for suffix in ["weight", "scales", "biases"] {
                let srcKey = "\(base).input_mix_weight_down.\(suffix)"
                guard let arr = out[srcKey], arr.ndim >= 1, arr.dim(0) == fusedRows else { continue }
                out[srcKey] = arr[0 ..< lowrank]
                out["\(base).block_inject_weight.\(suffix)"] = arr[lowrank...]
            }
            let gsKey = "\(base).input_mix_weight_down.global_scale"
            if let gs = out[gsKey] {
                if gs.ndim >= 1, gs.dim(0) == fusedRows {
                    out[gsKey] = gs[0 ..< lowrank]
                    out["\(base).block_inject_weight.global_scale"] = gs[lowrank...]
                } else {
                    out["\(base).block_inject_weight.global_scale"] = gs
                }
            }
        }
    }

    static func sanitizeMoEAndPLE(
        _ out: inout [String: MLXArray],
        config: Qwen4ExpConfiguration,
        textPrefix: String
    ) {
        splitFused3DExperts(&out, config: config, textPrefix: textPrefix)
        stackUnmergedExperts(&out, config: config, textPrefix: textPrefix)
        sliceEngramPLEShards(&out, config: config, textPrefix: textPrefix)
    }

    private static func splitFused3DExperts(
        _ out: inout [String: MLXArray],
        config: Qwen4ExpConfiguration,
        textPrefix: String
    ) {
        guard config.numExperts > 0 else { return }
        for layerIdx in 0 ..< config.base.numHiddenLayers where config.isMoELayer(layerIdx) {
            let mlpPrefix = "\(textPrefix).layers.\(layerIdx).mlp"
            if let bare = out.removeValue(forKey: "\(mlpPrefix).experts.gate_up_proj") {
                let mid = bare.dim(-2) / 2
                out["\(mlpPrefix).switch_mlp.gate_proj.weight"] = bare[.ellipsis, ..<mid, 0...]
                out["\(mlpPrefix).switch_mlp.up_proj.weight"] = bare[.ellipsis, mid..., 0...]
            }
            if let bareDown = out.removeValue(forKey: "\(mlpPrefix).experts.down_proj") {
                out["\(mlpPrefix).switch_mlp.down_proj.weight"] = bareDown
            }
            for suffix in ["weight", "scales", "biases", "global_scale"] {
                if let gateUp = out.removeValue(forKey: "\(mlpPrefix).experts.gate_up_proj.\(suffix)") {
                    if suffix == "global_scale" && gateUp.ndim < 3 {
                        out["\(mlpPrefix).switch_mlp.gate_proj.\(suffix)"] = gateUp
                        out["\(mlpPrefix).switch_mlp.up_proj.\(suffix)"] = gateUp
                    } else {
                        let mid = gateUp.dim(-2) / 2
                        out["\(mlpPrefix).switch_mlp.gate_proj.\(suffix)"] = gateUp[.ellipsis, ..<mid, 0...]
                        out["\(mlpPrefix).switch_mlp.up_proj.\(suffix)"] = gateUp[.ellipsis, mid..., 0...]
                    }
                }
                if let down = out.removeValue(forKey: "\(mlpPrefix).experts.down_proj.\(suffix)") {
                    out["\(mlpPrefix).switch_mlp.down_proj.\(suffix)"] = down
                }
            }
        }
    }

    private static func stackUnmergedExperts(
        _ out: inout [String: MLXArray],
        config: Qwen4ExpConfiguration,
        textPrefix: String
    ) {
        let count = config.numExperts
        guard count > 0 else { return }
        for layerIdx in 0 ..< config.base.numHiddenLayers where config.isMoELayer(layerIdx) {
            let prefix = "\(textPrefix).layers.\(layerIdx)"
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases", "global_scale"] {
                    guard out["\(prefix).mlp.experts.0.\(proj).\(suffix)"] != nil else { continue }
                    var slices: [MLXArray] = []
                    slices.reserveCapacity(count)
                    for expertIdx in 0 ..< count {
                        guard let tensor = out.removeValue(forKey: "\(prefix).mlp.experts.\(expertIdx).\(proj).\(suffix)") else {
                            break
                        }
                        slices.append(tensor)
                    }
                    if slices.count == count {
                        out["\(prefix).mlp.switch_mlp.\(proj).\(suffix)"] = MLX.stacked(slices)
                    }
                }
            }
        }
    }
}

extension Qwen4Checkpoint {
    private static func sliceEngramPLEShards(
        _ out: inout [String: MLXArray],
        config: Qwen4ExpConfiguration,
        textPrefix: String
    ) {
        guard config.pleMode == .engramMultiHead, let vocabBase = config.ngramVocabSizeBase else { return }
        let denseDType = preferredFloatDType(in: out)
        let totalHeads = config.totalEngramHeads
        for (pleOrderIdx, oneBasedLayer) in config.pleLayerIds.enumerated() {
            let layerIdx = oneBasedLayer - 1
            let sizes = Qwen4PLEHashCore.headVocabSizes(
                ngramVocabSizeBase: vocabBase,
                totalHeads: totalHeads,
                pleLayerIndex: pleOrderIdx
            )
            let offsets = Qwen4PLEHashCore.headOffsets(headVocabSizes: sizes)
            let requiredRows = sizes.reduce(0, +)
            let baseKey = "\(textPrefix).layers.\(layerIdx).ple.ple_embedding.ngram_embedding"
            let fp8Scale = out.removeValue(forKey: "\(baseKey).weight_scale")
            for suffix in ["weight", "scales", "biases", "global_scale"] {
                sliceEngramSuffix(
                    &out,
                    spec: EngramSliceSpec(
                        baseKey: baseKey,
                        suffix: suffix,
                        sizes: sizes,
                        offsets: offsets,
                        requiredRows: requiredRows,
                        fp8Scale: suffix == "weight" ? fp8Scale : nil,
                        denseDType: denseDType
                    )
                )
            }
        }
    }

    private static func takeCombinedEngramSuffix(
        _ out: inout [String: MLXArray],
        baseKey: String,
        suffix: String
    ) -> MLXArray? {
        let shardPrefixes = ["\(baseKey).shard_", "\(baseKey).shards."]
        let shardSuffix = ".\(suffix)"
        let matched = out.keys.compactMap { key -> (Int, String)? in
            guard key.hasSuffix(shardSuffix),
                  let prefix = shardPrefixes.first(where: { key.hasPrefix($0) }) else { return nil }
            let mid = key.dropFirst(prefix.count).dropLast(shardSuffix.count)
            guard let idx = Int(mid) else { return nil }
            return (idx, key)
        }.sorted { $0.0 < $1.0 }
        if !matched.isEmpty {
            let parts = matched.compactMap { out.removeValue(forKey: $0.1) }
            if parts.count == 1 { return parts[0] }
            return parts.allSatisfy { $0.ndim >= 1 } ? concatenated(parts, axis: 0) : parts.first
        }
        return out.removeValue(forKey: "\(baseKey).\(suffix)")
    }

    private struct EngramSliceSpec {
        let baseKey: String
        let suffix: String
        let sizes: [Int]
        let offsets: [Int]
        let requiredRows: Int
        let fp8Scale: MLXArray?
        let denseDType: DType
    }

    private static func sliceEngramSuffix(_ out: inout [String: MLXArray], spec: EngramSliceSpec) {
        guard let full = takeCombinedEngramSuffix(&out, baseKey: spec.baseKey, suffix: spec.suffix) else { return }
        if spec.suffix == "global_scale", full.ndim == 0 || (full.ndim == 1 && full.dim(0) == 1) {
            for headIdx in spec.sizes.indices {
                out["\(spec.baseKey).\(headIdx).\(spec.suffix)"] = full
            }
            return
        }
        guard full.ndim >= 1, full.dim(0) >= spec.requiredRows else { return }
        let scalarScale = spec.fp8Scale.map { $0.size == 1 ? $0.asType(.float32).reshaped([]) : $0.asType(.float32) }
        for headIdx in spec.sizes.indices {
            let start = spec.offsets[headIdx]
            let end = start + spec.sizes[headIdx]
            let slice = full[start ..< end]
            if let scalarScale, slice.dtype == .uint8 {
                out["\(spec.baseKey).\(headIdx).\(spec.suffix)"] = (fromFP8(slice, dtype: .float32) * scalarScale).asType(spec.denseDType)
            } else {
                out["\(spec.baseKey).\(headIdx).\(spec.suffix)"] = slice
            }
        }
    }
}

extension Qwen4Checkpoint {
    static func dequantizeBlockFP8(
        _ out: inout [String: MLXArray],
        configuredBlockSize: (Int, Int)?
    ) {
        let dtype = preferredFloatDType(in: out)
        for key in Array(out.keys) where key.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: key) else { continue }
            let weightKey = String(key.dropLast(".weight_scale_inv".count)) + ".weight"
            guard let weight = out[weightKey], weight.dtype == .uint8 else { continue }
            let blockSize = configuredBlockSize ?? inferredFP8BlockSize(weight: weight, scaleInv: scaleInv)
            if let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                weight, scaleInv: scaleInv, blockSize: blockSize, dtype: dtype
            ) {
                out[weightKey] = decoded
            }
        }
        for key in Array(out.keys) where key.hasSuffix(".weight_scale") && !key.contains(".ngram_embedding.") {
            let weightKey = String(key.dropLast(".weight_scale".count)) + ".weight"
            guard let weight = out[weightKey], weight.dtype == .uint8,
                  let scale = out.removeValue(forKey: key) else { continue }
            let factor = scale.size == 1 ? scale.asType(.float32).reshaped([]) : scale.asType(.float32)
            out[weightKey] = (fromFP8(weight, dtype: .float32) * factor).asType(dtype)
        }
    }

    static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        for key in ["model.embed_tokens.weight", "model.language_model.embed_tokens.weight"] {
            if let embed = weights[key], embed.dtype.isFloatingPoint { return embed.dtype }
        }
        for (key, value) in weights where !key.hasSuffix(".weight_scale_inv") && !key.hasSuffix(".weight_scale") {
            if value.dtype.isFloatingPoint { return value.dtype }
        }
        return .bfloat16
    }

    private static func inferredFP8BlockSize(weight: MLXArray, scaleInv: MLXArray) -> (Int, Int) {
        guard weight.ndim >= 2, scaleInv.ndim >= 2 else { return (128, 128) }
        let (m, n) = (weight.dim(-2), weight.dim(-1))
        let (sm, sn) = (scaleInv.dim(-2), scaleInv.dim(-1))
        if sm == (m + 127) / 128, sn == (n + 127) / 128 {
            return (128, 128)
        }
        if sm == m, sn == (n + 31) / 32 {
            return (1, 32)
        }
        return (128, 128)
    }
}
