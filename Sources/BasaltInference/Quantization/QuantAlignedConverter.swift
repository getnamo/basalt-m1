import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension WeightConverter {
    private struct QuantAlignedStreamState {
        var adapterTensors: [String: MLXArray] = [:]
        var adapterKeys: Set<String> = []
        var maxLayerIndex = -1
        var adaptedCount = 0
    }

    private struct AlignedConversionContext {
        let lora: LoRAUpdate?
        let sourceQuantized: Bool
        let output: URL
        let adapterDir: URL
        let targetSpec: String
    }

    func streamQuantAligned(
        _ layout: SourceLayout,
        lora: AdapterWeightMerger?,
        config: [String: Any],
        to output: URL
    ) throws -> Summary {
        let adapterDir = adapterInitOutput ?? output.appending(component: "initial_adapter")
        if FileManager.default.fileExists(atPath: adapterDir.path) {
            throw Failure.refused("\(adapterDir.path) exists; adapter init directory must be new")
        }
        var writer = ShardWriter(directory: output, maxBytes: maxShardBytes, metadata: ["format": format == .hf ? "pt" : "mlx"])
        var summary = Summary()
        var state = QuantAlignedStreamState()
        for shard in layout.shards {
            var arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !layout.isCompanion(key) {
                guard let tensor = arrays.removeValue(forKey: key) else { continue }
                let packed = try layout.packed(key, taking: &arrays)
                let baseOutputs = try processAlignedTensor(
                    key: key,
                    tensor: tensor,
                    packed: packed,
                    lora: lora,
                    sourceQuantized: layout.quantization != nil,
                    state: &state
                )
                let outputs = try Self.appendingInjectedBias(
                    key: key, outputs: baseOutputs, lora: lora, layout: layout,
                    biasDType: biasFallbackDType(packed: packed, tensor: tensor)
                )
                let inputs = [tensor, packed?.scales, packed?.biases, packed?.globalScale].compactMap { $0 }
                summary.tensors += inputs.count
                summary.bytesBefore += inputs.reduce(0) { $0 + $1.nbytes }
                summary.outputTensors += outputs.count
                summary.bytesAfter += outputs.values.reduce(0) { $0 + $1.nbytes }
                try writer.add(outputs)
                if state.adaptedCount > 0, state.adaptedCount.isMultiple(of: 16) {
                    Memory.clearCache()
                }
            }
        }
        summary.shards = try writer.finish()
        try finishGroupChoices(summary, output: output)
        if !state.adapterTensors.isEmpty {
            try writeInitialAdapter(state: state, to: adapterDir)
            try writeQuantAlignedManifest(
                config: config,
                output: output,
                adapterDir: adapterDir,
                targetSpec: precision.quantAlignedTargetLabel
            )
            summary.adapterInitPath = adapterDir.path
        }
        return summary
    }

    private func processAlignedTensor(
        key: String,
        tensor: MLXArray,
        packed: PackedWeight?,
        lora: AdapterWeightMerger?,
        sourceQuantized: Bool,
        state: inout QuantAlignedStreamState
    ) throws -> [String: MLXArray] {
        let isWeight = key.hasSuffix(".weight")
        let base = isWeight ? String(key.dropLast(".weight".count)) : key
        if key.hasSuffix(".bias"), let lora,
           let edited = try lora.transformedBias(tensor, base: String(key.dropLast(".bias".count))) {
            return [key: cast(edited)]
        }
        if !isWeight, let lora, let edited = try lora.transformedTensor(tensor, key: key) {
            return [key: cast(edited)]
        }
        let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let target = targetQuantization(key, tensor, packed: packed, sourceQuantized: sourceQuantized)
        let extra = isWeight ? lora?.extras[key] : nil
        let mergesWeight = isWeight && (extra != nil || lora?.hasWeightTransform(for: base) == true)
        var weight = Self.dense(tensor, packed)
        if let extra {
            guard extra.shape == weight.shape else {
                throw Failure.malformed("LongLoRA extra weight '\(key)' shape \(extra.shape) does not match source \(weight.shape)")
            }
            weight = extra.asType(weight.dtype)
        } else if mergesWeight, let lora {
            weight = try lora.mergedWeight(weight, base: base)
        }
        guard let format = resolvedAlignedFormat(special: special, target: target) else {
            if !mergesWeight, let unchanged = unchangedOutput(key, tensor, packed: packed, special: special, target: target) {
                return unchanged
            }
            return [key: cast(weight)]
        }
        let outDtype = preferredAlignedDType(tensor: tensor, packed: packed, fallback: weight.dtype)
        guard weight.ndim == 2, isWeight, let rel = PEFTLoRAReader.layerRelative(base) else {
            return try encodeFallbackAligned(
                weight: weight, special: special, target: target, packed: packed, base: base, outDtype: outDtype
            )
        }
        let encoded = try encodeAdaptedAligned(
            weight: weight, format: format, base: base, outDtype: outDtype,
            seedIndex: state.adaptedCount, directGlobalScale: packed?.directGlobalScale == true
        )
        for (suffix, arr) in encoded.adapter { state.adapterTensors["\(base).\(suffix)"] = arr }
        state.adapterKeys.insert(rel)
        if let idx = Self.layerIndex(of: base) { state.maxLayerIndex = max(state.maxLayerIndex, idx) }
        state.adaptedCount += 1
        return encoded.outputs
    }
}

extension WeightConverter {
    private func resolvedAlignedFormat(
        special: SpecialFormat?,
        target: BaseConfiguration.Quantization?
    ) -> QuantAlignedTargetFormat? {
        if let special {
            switch special {
            case .nf4(let groupSize): return .nf4(groupSize: groupSize)
            case .mxfp4: return .mxfp4
            case .nvfp4: return .nvfp4
            }
        }
        guard let target else { return nil }
        switch target.mode {
        case .nvfp4: return .nvfp4
        case .mxfp4: return .mxfp4
        case .affine: return .affine(bits: target.bits, groupSize: target.groupSize)
        case .mxfp8: return nil
        }
    }

    private func preferredAlignedDType(tensor: MLXArray, packed: PackedWeight?, fallback: DType) -> DType {
        let floats: Set<DType> = [.float16, .bfloat16, .float32]
        if let sType = packed?.scales.dtype, floats.contains(sType) { return sType == .float32 ? .bfloat16 : sType }
        if floats.contains(tensor.dtype) { return tensor.dtype == .float32 ? .bfloat16 : tensor.dtype }
        return floats.contains(fallback) ? (fallback == .float32 ? .bfloat16 : fallback) : .bfloat16
    }

    private func encodeFallbackAligned(
        weight: MLXArray,
        special: SpecialFormat?,
        target: BaseConfiguration.Quantization?,
        packed: PackedWeight?,
        base: String,
        outDtype: DType
    ) throws -> [String: MLXArray] {
        if recipe == .irQLoRA, weight.ndim == 2, let format = resolvedAlignedFormat(special: special, target: target) {
            let pack = try IRQLoRAInitializer.elasticQuantize(
                weight: weight, format: format, config: IRQLoRAConfig(), dtype: outDtype,
                directGlobalScale: packed?.directGlobalScale == true
            )
            return pack.serialized(base: base)
        }
        if let special { return encodedSpecial(special, weight: weight, base: base) }
        guard let target else { return [base + ".weight": cast(weight)] }
        return encodeQuantizedTarget(weight, target: target, packed: packed, base: base)
    }

    private func encodeAdaptedAligned(
        weight: MLXArray,
        format: QuantAlignedTargetFormat,
        base: String,
        outDtype: DType,
        seedIndex: Int,
        directGlobalScale: Bool
    ) throws -> (outputs: [String: MLXArray], adapter: [(String, MLXArray)]) {
        switch recipe {
        case .loftq:
            let out = try LoftQInitializer.decompose(
                weight: weight, format: format, config: loftqConfig, dtype: outDtype, directGlobalScale: directGlobalScale
            )
            return (out.packed.serialized(base: base), [("lora_a", out.a), ("lora_b", out.b)])
        case .qpissa:
            let opts = QuantAlignedDecomposeOptions(
                rank: loftqConfig.rank, scale: loftqConfig.scale, dtype: outDtype, directGlobalScale: directGlobalScale
            )
            let out = try QPiSSAInitializer.decompose(weight: weight, format: format, options: opts)
            return (out.packed.serialized(base: base), [("lora_a", out.a), ("lora_b", out.b)])
        case .irQLoRA:
            let pack = try IRQLoRAInitializer.elasticQuantize(
                weight: weight, format: format, config: IRQLoRAConfig(), dtype: outDtype, directGlobalScale: directGlobalScale
            )
            let (outDims, inDims) = (weight.dim(0), weight.dim(1))
            let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
            let seed = UInt64(seedIndex &+ 1) &* 0x9E37_79B9_7F4A_7C15
            let a = withRandomState(MLXRandom.RandomState(seed: seed)) {
                MLXRandom.uniform(low: -bound, high: bound, [inDims, loftqConfig.rank], dtype: .float32).asType(outDtype)
            }
            let b = MLXArray.zeros([loftqConfig.rank, outDims], dtype: outDtype)
            let gamma = MLXArray.zeros([1], dtype: outDtype)
            eval(a, b, gamma)
            return (pack.serialized(base: base), [("lora_a", a), ("lora_b", b), ("irc_gamma", gamma)])
        case .rtn, .sinq, .asinq, .moeRW:
            throw Failure.refused("\(recipe.rawValue) does not emit an initial adapter")
        }
    }

    private func writeInitialAdapter(state: QuantAlignedStreamState, to adapterDir: URL) throws {
        try FileManager.default.createDirectory(
            at: adapterDir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let numLayers = max(1, state.maxLayerIndex + 1)
        let keys = state.adapterKeys.sorted()
        let configData: Data
        if recipe == .irQLoRA {
            let cfg = IRQLoRAAdapterConfiguration(
                numLayers: numLayers,
                irQloraParameters: .init(rank: loftqConfig.rank, scale: loftqConfig.scale, enableIRC: true, keys: keys)
            )
            configData = try JSONEncoder().encode(cfg)
        } else {
            let cfg = LoRAConfiguration(
                numLayers: numLayers,
                fineTuneType: .lora,
                loraParameters: .init(rank: loftqConfig.rank, scale: loftqConfig.scale, keys: keys)
            )
            configData = try JSONEncoder().encode(cfg)
        }
        try configData.write(to: adapterDir.appending(component: "adapter_config.json"))
        try save(arrays: state.adapterTensors, url: adapterDir.appending(component: "adapters.safetensors"))
    }

    private func writeQuantAlignedManifest(
        config: [String: Any],
        output: URL,
        adapterDir: URL,
        targetSpec: String
    ) throws {
        let configURL = output.appending(component: "config.json")
        let currentData = (try? Data(contentsOf: configURL)) ?? Data()
        var merged = (try? JSONSerialization.jsonObject(with: currentData) as? [String: Any]) ?? config
        let outputCanon = output.standardizedFileURL.path
        let parentCanon = adapterDir.standardizedFileURL.deletingLastPathComponent().path
        let sub = parentCanon == outputCanon ? adapterDir.lastPathComponent : adapterDir.path
        var manifest = QuantAlignedInitManifest(
            method: recipe.rawValue,
            target: targetSpec,
            rank: loftqConfig.rank,
            iterations: recipe == .loftq ? loftqConfig.iterations : 1,
            scale: loftqConfig.scale,
            adapterSubdirectory: sub
        )
        manifest.niterSVD = loftqConfig.niterSVD
        let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        merged[QuantAlignedInitManifest.configKey] = encoded
        try JSONSerialization.data(withJSONObject: merged, options: [.prettyPrinted, .sortedKeys]).write(to: configURL)
    }

    private static func layerIndex(of path: String) -> Int? {
        let parts = path.split(separator: ".")
        for idx in parts.indices.dropLast(2) where parts[idx] == "layers" {
            if let value = Int(parts[idx + 1]) { return value }
        }
        return nil
    }
}

private extension QuantizedTensorPack {
    func serialized(base: String) -> [String: MLXArray] {
        switch format {
        case .affine(let bits, let groupSize):
            let q = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: .affine)
            return PackedWeight(scales: scales, biases: biases, quantization: q).arrays(base, weight: wq)
        case .nf4, .mxfp4:
            return [base + ".weight": wq, base + ".scales": scales]
        case .nvfp4:
            var out: [String: MLXArray] = [base + ".weight": wq, base + ".scales": scales]
            if let globalScale { out[base + ".global_scale"] = globalScale }
            return out
        }
    }
}

private extension WeightConverter.Precision {
    var quantAlignedTargetLabel: String {
        switch self {
        case .source: "source"
        case .dense(let dt): dt == .float16 ? "fp16" : "bf16"
        case .affine(let b, let g): "affine:\(b):\(g)"
        case .mixed(let m): "mixed:\(m.low):\(m.high):\(m.groupSize)"
        case .mxfp4: "mxfp4"
        case .nvfp4: "nvfp4"
        case .nf4(let g): "nf4:\(g)"
        }
    }
}

extension UniversalModelConverter {
    static func validateConversionRecipeAndMerge(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint
    ) throws {
        let recipeName = (request.recipe ?? QuantizationRecipe.rtn.rawValue).lowercased()
        guard let recipe = QuantizationRecipe(rawValue: recipeName) else {
            throw BasaltError.invalidRequestStructure(details: "convert: unknown recipe '\(request.recipe ?? "")'")
        }
        guard recipe.supports(target: request.target) else {
            throw BasaltError.invalidRequestStructure(
                details: "convert: recipe \(recipe.rawValue) does not support target \(request.target.specString)"
            )
        }
        if recipe == .loftq || recipe == .qpissa {
            try LoftQConfig(
                iterations: recipe == .qpissa ? 1 : (request.loftqIterations ?? 5),
                rank: request.loftqRank ?? 16
            ).validate(prefix: "convert")
        }
        if let out = request.adapterInitOutput?.trimmingCharacters(in: .whitespacesAndNewlines),
           !out.isEmpty,
           !recipe.emitsInitialAdapter {
            throw BasaltError.invalidRequestStructure(
                details: "convert: adapter_init_output requires a quant-aligned recipe (loftq, qpissa, or ir-qlora)"
            )
        }
        if request.adapterMergeMode == .zeroDequant {
            guard request.adapter?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false else {
                throw BasaltError.invalidRequestStructure(details: "convert: zero-dequant merge mode requires an adapter")
            }
            guard request.target.supportsZeroDequant,
                  recipe == .rtn,
                  !request.pvTune,
                  !request.macaqRefine,
                  !request.qatRefine,
                  !detected.requiresCanonicalDecode else {
                throw BasaltError.invalidRequestStructure(
                    details: "convert: zero-dequant merge requires an unrotated affine MLX source/target with rtn recipe and no pre-fuse or post-refinement"
                )
            }
        }
    }
}
