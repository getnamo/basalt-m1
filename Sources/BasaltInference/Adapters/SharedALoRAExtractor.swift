import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct SharedALoRABundle: Sendable {
    let basis: SharedALoRASharedBasis
    let tenant: SharedALoRATenantAdapter
    let compatibility: SharedALoRACompatibility
}

enum SharedALoRAExtractor {
    static func extract(from adapter: any ModelAdapter, name: String) -> SharedALoRABundle? {
        switch adapter {
        case let lora as LoRAContainer:
            let flat = Dictionary(uniqueKeysWithValues: lora.parameters.flattened())
            let isDoRA = lora.configuration.fineTuneType == .dora
            return buildBundle(flat: flat, scale: lora.configuration.loraParameters.scale, forceApprox: isDoRA, name: name)
        case let longLora as LongLoRAAdapterContainer:
            let flat = longLora.loraTensors.mapValues { $0.reshaped($0.shape) }
            let isDoRA = longLora.configuration.fineTuneType == .dora
            return buildBundle(flat: flat, scale: longLora.configuration.loraParameters.scale, forceApprox: isDoRA || !longLora.extraTensors.isEmpty, name: name)
        case let moe as MoELoRAAdapterContainer:
            guard moe.configuration.moeParameters.sharedA else { return nil }
            let flat = moe.tensors.mapValues { $0.makeArray() }
            return buildBundle(flat: flat, scale: moe.configuration.moeParameters.scale, forceApprox: true, name: name)
        default:
            return nil
        }
    }

    private static func buildBundle(
        flat: [String: MLXArray], scale: Float, forceApprox: Bool, name: String
    ) -> SharedALoRABundle? {
        var basisRaw: [Int: (kA: MLXArray?, vA: MLXArray?)] = [:]
        var headRaw: [Int: (kB: MLXArray?, vB: MLXArray?)] = [:]
        var hasNonKVUpdates = forceApprox
        for key in flat.keys.sorted() {
            guard let array = flat[key] else { continue }
            guard let parsed = parseKVLoRAKey(key) else {
                if hasNonZeroValues(array) { hasNonKVUpdates = true }
                continue
            }
            switch (parsed.proj, parsed.param) {
            case ("k_proj", "lora_a"):
                var entry = basisRaw[parsed.layer] ?? (nil, nil)
                entry.kA = array
                basisRaw[parsed.layer] = entry
            case ("v_proj", "lora_a"):
                var entry = basisRaw[parsed.layer] ?? (nil, nil)
                entry.vA = array
                basisRaw[parsed.layer] = entry
            case ("k_proj", "lora_b"):
                var entry = headRaw[parsed.layer] ?? (nil, nil)
                entry.kB = array
                headRaw[parsed.layer] = entry
            case ("v_proj", "lora_b"):
                var entry = headRaw[parsed.layer] ?? (nil, nil)
                entry.vB = array
                headRaw[parsed.layer] = entry
            default:
                if hasNonZeroValues(array) { hasNonKVUpdates = true }
            }
        }
        let basisLayers = basisRaw.mapValues { SharedALoRALayerBasis(kA: $0.kA, vA: $0.vA) }
        guard !basisLayers.isEmpty else { return nil }
        let basis = SharedALoRASharedBasis(layers: basisLayers)
        let heads = headRaw.mapValues { SharedALoRATenantLayerHead(kB: $0.kB, vB: $0.vB, scale: scale) }
        let tenant = SharedALoRATenantAdapter(tenantID: name, sharedAFingerprint: basis.sharedAFingerprint, layers: heads)
        let compat: SharedALoRACompatibility = .exactSharedA(fingerprint: basis.sharedAFingerprint, nonKVMatchesBase: !hasNonKVUpdates)
        return SharedALoRABundle(basis: basis, tenant: tenant, compatibility: compat)
    }

    private static func hasNonZeroValues(_ array: MLXArray) -> Bool {
        let m = abs(array.asType(.float32)).max()
        eval(m)
        return m.item(Float.self) > 0
    }

    private static func parseKVLoRAKey(_ key: String) -> (layer: Int, proj: String, param: String)? {
        let parts = key.split(separator: ".")
        guard let layerIdx = parts.firstIndex(of: "layers"),
              layerIdx + 4 < parts.count,
              let layer = Int(parts[layerIdx + 1]),
              parts[layerIdx + 2] == "self_attn" else {
            return nil
        }
        let proj = String(parts[layerIdx + 3])
        let param = String(parts[layerIdx + 4])
        guard (proj == "k_proj" || proj == "v_proj"), (param == "lora_a" || param == "lora_b") else {
            return nil
        }
        return (layer, proj, param)
    }

    static func evalBase(_ layer: UnaryLayer, _ x: MLXArray) -> MLXArray {
        guard layer is LoRALayer else { return layer(x) }
        if let ql = layer as? QuantizedLinear {
            let input = ql.scales.dtype.isFloatingPoint ? x.asType(ql.scales.dtype) : x
            var result = quantizedMM(
                input, ql.weight, scales: ql.scales, biases: ql.biases,
                transpose: true, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
            if let gs = ql.globalScale { result = (result * (gs / (448 * 6))).asType(result.dtype) }
            if let bias = ql.bias { result = result + bias }
            return result
        }
        if let lin = layer as? Linear {
            var result = matmul(x.asType(lin.weight.dtype), lin.weight.transposed())
            if let bias = lin.bias { result = result + bias }
            return result
        }
        return layer(x)
    }
}

extension SharedALoRAExtractor {
    static func captureBasePrefix(
        model: any LanguageModel,
        tokens: [Int],
        sharedBasis: SharedALoRASharedBasis,
        hints: CoDesignModelHints?
    ) throws -> [SharedALoRALayerPrefill] {
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model, hints: hints) else {
            throw BasaltError.invalidRequestStructure(details: "shared-a kv: empty prefix or unsupported model architecture")
        }
        let tokenArray = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        var hidden = graph.embedInput(tokenArray)
        let perLayer = graph.projectPerLayerInputs(tokenArray, hidden: hidden)
        var layerStates: [SharedALoRALayerPrefill] = []
        var sharedKV: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let prev = layer.kvSourceLayerIndex.flatMap { sharedKV[$0] }
            let step = basePrefillStep(
                layer: layer, hidden: hidden, seqLen: tokens.count,
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] }, sharedKV: prev)
            let basis = sharedBasis.layers[layer.index]
            let uK = layer.k == nil ? nil : basis?.kA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            let uV = layer.v == nil ? nil : basis?.vA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            sharedKV[idx] = (step.rotatedK, step.normedV)
            hidden = step.hiddenOut
            let toEval: [MLXArray] = [step.preNormK, step.rawValues, hidden] + [uK, uV].compactMap { $0 }
            eval(toEval)
            layerStates.append(SharedALoRALayerPrefill(
                layerIndex: layer.index, preNormK0: step.preNormK, v0: step.rawValues, uK: uK, uV: uV))
        }
        return layerStates
    }

    private static func basePrefillStep(
        layer: CoDesignAttentionLayer, hidden: MLXArray, seqLen: Int,
        perLayerInput: MLXArray?, sharedKV: (keys: MLXArray, values: MLXArray)?
    ) -> (hiddenOut: MLXArray, xNorm: MLXArray, preNormK: MLXArray, rotatedK: MLXArray, rawValues: MLXArray, normedV: MLXArray) {
        let xNorm = layer.inputNorm(hidden)
        var queries = evalBase(layer.q, xNorm).reshaped(1, seqLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { queries = qNorm(queries) }
        queries = layer.rope(queries.transposed(0, 2, 1, 3), offset: 0)
        let (preNormK, rotK, rawValues, normedV) = baseKVStep(layer: layer, xNorm: xNorm, seqLen: seqLen, sharedKV: sharedKV)
        let mask = layer.attentionMaskMode(seqLen: seqLen, keyLen: rotK.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: rotK, values: normedV, scale: layer.attentionScale, mask: mask)
        let attnOut = evalBase(layer.o, attended.transposed(0, 2, 1, 3).reshaped(1, seqLen, -1))
        let hiddenOut = finishBaseLayer(layer: layer, hidden: hidden, attnOut: attnOut, perLayerInput: perLayerInput)
        return (hiddenOut, xNorm, preNormK, rotK, rawValues, normedV)
    }

    private static func baseKVStep(
        layer: CoDesignAttentionLayer, xNorm: MLXArray, seqLen: Int,
        sharedKV: (keys: MLXArray, values: MLXArray)?
    ) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        guard let kProj = layer.k else {
            let reused = sharedKV ?? (
                MLXArray.zeros([1, layer.kvHeads, seqLen, layer.headDim], dtype: xNorm.dtype),
                MLXArray.zeros([1, layer.kvHeads, seqLen, layer.headDim], dtype: xNorm.dtype))
            return (reused.keys, reused.keys, reused.values, reused.values)
        }
        let kHeads = evalBase(kProj, xNorm).reshaped(1, seqLen, layer.kvHeads, layer.headDim)
        let preNormK = kHeads.transposed(0, 2, 1, 3)
        let rotK = layer.rope((layer.kNorm?(kHeads) ?? kHeads).transposed(0, 2, 1, 3), offset: 0)
        if layer.kEqV {
            return (preNormK, rotK, preNormK, layer.applyVNorm(kHeads).transposed(0, 2, 1, 3))
        }
        if let vProj = layer.v {
            let vHeads = evalBase(vProj, xNorm).reshaped(1, seqLen, layer.kvHeads, layer.headDim)
            return (preNormK, rotK, vHeads.transposed(0, 2, 1, 3), layer.applyVNorm(vHeads).transposed(0, 2, 1, 3))
        }
        return (preNormK, rotK, rotK, rotK)
    }

    private static func finishBaseLayer(
        layer: CoDesignAttentionLayer, hidden: MLXArray, attnOut: MLXArray, perLayerInput: MLXArray?
    ) -> MLXArray {
        let mid = layer.architecture == .standard ? (hidden + attnOut) : (hidden + layer.postNorm(attnOut))
        let mlpIn = (layer.architecture == .standard ? layer.postNorm : (layer.preFeedforwardNorm ?? layer.postNorm))(mid)
        let mlpOut: MLXArray
        if let gate = layer.mlpGate, let up = layer.mlpUp, let down = layer.mlpDown {
            let g = layer.architecture == .standard ? silu(evalBase(gate, mlpIn)) : geluApproximate(evalBase(gate, mlpIn))
            mlpOut = evalBase(down, g * evalBase(up, mlpIn))
        } else {
            mlpOut = layer.applyMLP(mlpIn, patchResidual: nil)
        }
        var out = mid + (layer.architecture == .standard ? mlpOut : (layer.postFeedforwardNorm?(mlpOut) ?? mlpOut))
        if let g = layer.perLayerGate, let p = layer.perLayerProj, let n = layer.postPerLayerNorm, let perLayerInput {
            let act = geluApproximate(evalBase(g, out)) * perLayerInput
            out = out + n(evalBase(p, act))
        }
        if let scalar = layer.layerScalar { out = out * scalar.asType(out.dtype) }
        return out
    }

    static func materializeCaches(
        prefill: [SharedALoRALayerPrefill],
        seqLen: Int,
        tenant: SharedALoRATenantAdapter,
        model: any LanguageModel,
        parameters: GenerateParameters,
        hints: CoDesignModelHints?
    ) throws -> [any KVCache] {
        guard let graph = CoDesignModelGraph(model, hints: hints), graph.layers.count == prefill.count else {
            throw BasaltError.invalidRequestStructure(details: "shared-a kv: model graph does not match prefill layer count")
        }
        var caches = try model.newCache(parameters: parameters)
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            guard let cacheIdx = layer.cacheIndex, cacheIdx < caches.count else { continue }
            let slice = SharedALoRACacheStore.materializeLayer(
                prefill: prefill[idx], head: tenant.layers[layer.index], layer: layer, seqLen: seqLen)
            if let qCache = caches[cacheIdx] as? QuantizedKVCacheProtocol {
                _ = qCache.updateQuantized(keys: slice.keys, values: slice.values)
            } else {
                _ = caches[cacheIdx].update(keys: slice.keys, values: slice.values)
            }
        }
        if parameters.kvBits != nil || parameters.kvScheme != nil {
            maybeQuantizeKVCache(
                cache: &caches, kvBits: parameters.kvBits, kvGroupSize: parameters.kvGroupSize,
                quantizedKVStart: parameters.quantizedKVStart, kvScheme: parameters.kvScheme)
        }
        eval(caches.flatMap { $0.innerState() })
        return caches
    }
}
