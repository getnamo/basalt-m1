import Foundation
import MLX
import MLXNN
import BasaltCore

enum MoshiWeightSanitizer {
    private static let quantParts = ["weight", "scales", "biases", "global_scale"]

    static func sanitize(
        _ weights: [String: MLXArray],
        config: MoshiConfiguration,
        model: MoshiModel
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if rawKey.hasPrefix("mimi.") { continue }
            let key = rawKey.hasPrefix("lm.") ? String(rawKey.dropFirst("lm.".count)) : rawKey
            if config.tieWordEmbeddings && key.hasPrefix("text_linear.") { continue }
            if key.hasPrefix("transformer.layers.") {
                mapTemporalLayer(key, value: value, config: config, into: &out)
            } else if key.hasPrefix("depformer.layers.") {
                mapDepformerLayer(key, value: value, config: config, into: &out)
            } else {
                mapTopLevel(key, value: value, into: &out)
            }
        }
        alignModelStructure(model, config: config, weights: out)
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: out)
        return out
    }

    private static func alignModelStructure(
        _ model: MoshiModel,
        config: MoshiConfiguration,
        weights: [String: MLXArray]
    ) {
        var mutated = false
        let wantsOutNorm = weights["depformer.out_norm.weight"] != nil
        if wantsOutNorm && model.depformer.outNorm == nil {
            let norm = RMSNorm(dimensions: config.depformer.hiddenSize, eps: config.rmsNormEps)
            model.depformer.update(modules: ModuleChildren(values: ["out_norm": .value(norm)]))
            mutated = true
        } else if !wantsOutNorm && model.depformer.outNorm != nil {
            model.depformer.update(modules: ModuleChildren(values: ["out_norm": .none]))
            mutated = true
        }
        if let textWeight = weights["text_emb.weight"] {
            let rows = textWeight.dim(0)
            if (rows == config.textVocabSize || rows == config.textVocabSize + 1),
               rows != model.textEmb.weight.dim(0) {
                let emb = Embedding(embeddingCount: rows, dimensions: config.hiddenSize)
                model.update(modules: ModuleChildren.unflattened([("text_emb", emb)]))
                mutated = true
            }
        }
        if let depTextWeight = weights["depformer.depformer_text_emb.weight"] {
            let rows = depTextWeight.dim(0)
            if (rows == config.textVocabSize || rows == config.textVocabSize + 1),
               rows != model.depformer.depformerTextEmb.weight.dim(0) {
                let emb = Embedding(embeddingCount: rows, dimensions: config.depformer.hiddenSize)
                model.depformer.update(modules: ModuleChildren.unflattened([("depformer_text_emb", emb)]))
                mutated = true
            }
        }
        if mutated {
            model.invalidateCompiledTraces()
        }
    }

    private static func mapTopLevel(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        var target = key
        var tensor = value
        if target == "out_norm.alpha" {
            target = "out_norm.weight"
            tensor = squeezeAlpha(tensor)
        } else if target == "depformer.out_norm.alpha" {
            target = "depformer.out_norm.weight"
            tensor = squeezeAlpha(tensor)
        }
        if target.hasPrefix("depformer_in.") || target.hasPrefix("depformer_emb.")
            || target.hasPrefix("linears.") || target.hasPrefix("depformer_text_emb.") {
            target = "depformer." + target
        }
        out[target] = tensor
    }

    private static func mapTemporalLayer(
        _ key: String,
        value: MLXArray,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let stripped = "transformer." + key.dropFirst("transformer.layers.".count)
        let parts = stripped.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else {
            out[stripped] = value
            return
        }
        let prefix = "\(parts[0]).\(parts[1])."
        let tail = String(parts[2])
        if let part = matchedPart(tail, dotPrefix: "self_attn.in_proj.", underPrefix: "self_attn.in_proj_") {
            splitQKV(
                value,
                part: part,
                prefix: prefix + "self_attn.",
                qWidth: config.numAttentionHeads * config.headDim,
                kvWidth: config.numKeyValueHeads * config.headDim,
                into: &out
            )
        } else if let part = matchedPart(tail, dotPrefix: "gating.linear_in.") {
            splitGateUp(value, part: part, prefix: prefix + "mlp.", into: &out)
        } else {
            out[prefix + normalizeLayerTail(tail)] = tail.hasSuffix(".alpha") ? squeezeAlpha(value) : value
        }
    }

    private static func mapDepformerLayer(
        _ key: String,
        value: MLXArray,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let rest = String(key.dropFirst("depformer.layers.".count))
        let parts = rest.split(separator: ".", maxSplits: 1)
        guard parts.count == 2 else {
            out[key] = value
            return
        }
        let layerPrefix = "depformer.layers.\(parts[0])."
        let tail = String(parts[1])
        if tail.hasPrefix("steps.") {
            out[key] = tail.hasSuffix(".alpha") ? squeezeAlpha(value) : value
            return
        }
        if let part = matchedPart(tail, dotPrefix: "self_attn.in_proj.", underPrefix: "self_attn.in_proj_") {
            splitDepformerInProj(value, part: part, layerPrefix: layerPrefix, config: config, into: &out)
            return
        }
        if let part = matchedPart(tail, dotPrefix: "self_attn.out_proj.") {
            splitOrPlacePerStep(
                value,
                part: part,
                layerPrefix: layerPrefix,
                suffix: "self_attn.o_proj.\(part)",
                config: config,
                into: &out
            )
            return
        }
        mapDepformerSubkey(tail, value: value, layerPrefix: layerPrefix, config: config, into: &out)
    }
}

private extension MoshiWeightSanitizer {
    static func mapDepformerSubkey(
        _ tail: String,
        value: MLXArray,
        layerPrefix: String,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        if tail.hasPrefix("gating.") {
            mapDepformerGating(tail, value: value, layerPrefix: layerPrefix, into: &out)
            return
        }
        let normalized = normalizeLayerTail(tail)
        let mappedValue = tail.hasSuffix(".alpha") ? squeezeAlpha(value) : value
        if normalized == "input_layernorm.weight" || normalized == "post_attention_layernorm.weight" {
            let stepCount = config.depformer.weightsPerStep ? max(1, config.numAgentCodebooks) : 1
            for s in 0 ..< stepCount {
                out["\(layerPrefix)steps.\(s).\(normalized)"] = mappedValue
            }
            return
        }
        out["\(layerPrefix)steps.0.\(normalized)"] = mappedValue
    }

    static func mapDepformerGating(
        _ tail: String,
        value: MLXArray,
        layerPrefix: String,
        into out: inout [String: MLXArray]
    ) {
        let sub = String(tail.dropFirst("gating.".count))
        let comps = sub.split(separator: ".", maxSplits: 1)
        if comps.count == 2, let step = Int(comps[0]) {
            let gatingTail = String(comps[1])
            if let part = matchedPart(gatingTail, dotPrefix: "linear_in.") {
                splitGateUp(value, part: part, prefix: "\(layerPrefix)steps.\(step).mlp.", into: &out)
            } else if let part = matchedPart(gatingTail, dotPrefix: "linear_out.") {
                out["\(layerPrefix)steps.\(step).mlp.down_proj.\(part)"] = value
            } else {
                out["\(layerPrefix)steps.\(step).mlp.\(gatingTail)"] = value
            }
            return
        }
        if let part = matchedPart(sub, dotPrefix: "linear_in.") {
            splitGateUp(value, part: part, prefix: "\(layerPrefix)steps.0.mlp.", into: &out)
            return
        }
        out["\(layerPrefix)steps.0.\(normalizeLayerTail(tail))"] = value
    }

    static func splitDepformerInProj(
        _ tensor: MLXArray,
        part: String,
        layerPrefix: String,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let dep = config.depformer
        let depQ = config.numAgentCodebooks
        if part == "global_scale" {
            let stepCount = dep.weightsPerStep ? depQ : 1
            for s in 0 ..< stepCount {
                let scale = (tensor.ndim >= 1 && tensor.dim(0) == stepCount) ? tensor[s] : tensor
                let p = "\(layerPrefix)steps.\(s).self_attn."
                out[p + "q_proj.global_scale"] = scale
                out[p + "k_proj.global_scale"] = scale
                out[p + "v_proj.global_scale"] = scale
            }
            return
        }
        let qWidth = dep.numAttentionHeads * dep.headDim
        let kvWidth = dep.numKeyValueHeads * dep.headDim
        let singleWidth = qWidth + 2 * kvWidth
        if dep.weightsPerStep && tensor.dim(0) == depQ * singleWidth {
            for s in 0 ..< depQ {
                let slice = tensor[(s * singleWidth) ..< ((s + 1) * singleWidth)]
                splitQKV(
                    slice,
                    part: part,
                    prefix: "\(layerPrefix)steps.\(s).self_attn.",
                    qWidth: qWidth,
                    kvWidth: kvWidth,
                    into: &out
                )
            }
            return
        }
        splitQKV(tensor, part: part, prefix: "\(layerPrefix)steps.0.self_attn.", qWidth: qWidth, kvWidth: kvWidth, into: &out)
    }

    static func splitOrPlacePerStep(
        _ tensor: MLXArray,
        part: String,
        layerPrefix: String,
        suffix: String,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let depQ = config.numAgentCodebooks
        let weightsPerStep = config.depformer.weightsPerStep
        if part == "global_scale" {
            let stepCount = weightsPerStep ? depQ : 1
            for s in 0 ..< stepCount {
                let scale = (tensor.ndim >= 1 && tensor.dim(0) == stepCount) ? tensor[s] : tensor
                out["\(layerPrefix)steps.\(s).\(suffix)"] = scale
            }
            return
        }
        if weightsPerStep && tensor.ndim == 2 && tensor.dim(0).isMultiple(of: depQ) {
            let chunk = tensor.dim(0) / depQ
            if chunk == config.depformer.hiddenSize {
                for s in 0 ..< depQ {
                    out["\(layerPrefix)steps.\(s).\(suffix)"] = tensor[(s * chunk) ..< ((s + 1) * chunk)]
                }
                return
            }
        }
        out["\(layerPrefix)steps.0.\(suffix)"] = tensor
    }

    static func splitQKV(
        _ tensor: MLXArray,
        part: String,
        prefix: String,
        qWidth: Int,
        kvWidth: Int,
        into out: inout [String: MLXArray]
    ) {
        if part == "global_scale" {
            out[prefix + "q_proj.global_scale"] = tensor
            out[prefix + "k_proj.global_scale"] = tensor
            out[prefix + "v_proj.global_scale"] = tensor
            return
        }
        guard tensor.dim(0) >= qWidth + 2 * kvWidth else { return }
        out[prefix + "q_proj.\(part)"] = tensor[0 ..< qWidth]
        out[prefix + "k_proj.\(part)"] = tensor[qWidth ..< (qWidth + kvWidth)]
        out[prefix + "v_proj.\(part)"] = tensor[(qWidth + kvWidth) ..< (qWidth + 2 * kvWidth)]
    }
}

private extension MoshiWeightSanitizer {
    static func splitGateUp(
        _ tensor: MLXArray,
        part: String,
        prefix: String,
        into out: inout [String: MLXArray]
    ) {
        if part == "global_scale" {
            out[prefix + "gate_proj.global_scale"] = tensor
            out[prefix + "up_proj.global_scale"] = tensor
            return
        }
        let half = tensor.dim(0) / 2
        out[prefix + "gate_proj.\(part)"] = tensor[0 ..< half]
        out[prefix + "up_proj.\(part)"] = tensor[half...]
    }

    static func matchedPart(_ tail: String, dotPrefix: String, underPrefix: String? = nil) -> String? {
        for part in quantParts {
            if tail == dotPrefix + part { return part }
            if let underPrefix, tail == underPrefix + part { return part }
        }
        return nil
    }

    static func squeezeAlpha(_ value: MLXArray) -> MLXArray {
        value.ndim == 3 ? value.reshaped(-1) : value
    }

    static func normalizeLayerTail(_ tail: String) -> String {
        tail.replacingOccurrences(of: "self_attn.out_proj.", with: "self_attn.o_proj.")
            .replacingOccurrences(of: "gating.linear_out.", with: "mlp.down_proj.")
            .replacingOccurrences(of: "norm1.alpha", with: "input_layernorm.weight")
            .replacingOccurrences(of: "norm1.weight", with: "input_layernorm.weight")
            .replacingOccurrences(of: "norm2.alpha", with: "post_attention_layernorm.weight")
            .replacingOccurrences(of: "norm2.weight", with: "post_attention_layernorm.weight")
    }
}
