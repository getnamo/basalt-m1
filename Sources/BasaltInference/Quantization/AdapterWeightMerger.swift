import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct AdapterWeightMerger {
    let legacy: LoRAUpdate?
    let basis: BasisMergePayload?
    let edit: EditAdapterMergePayload?
    let extras: [String: MLXArray]

    var scale: Float { legacy?.scale ?? 1.0 }
    var pairs: [String: LoRAUpdate.Pair] { legacy?.pairs ?? [:] }
    var denseDeltas: [String: MLXArray] { legacy?.denseDeltas ?? [:] }

    init(
        directory: URL,
        keys: [String: URL],
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        moeFuseMean: Bool = false,
        quantization: BaseConfiguration.PerLayerQuantization? = nil
    ) throws {
        if EditAdapter.isEditAdapterDirectory(directory) {
            self.legacy = nil
            self.basis = nil
            self.edit = try EditAdapterMergePayload.load(directory: directory, keys: keys)
            self.extras = [:]
            return
        }
        let extrasLoaded: [String: MLXArray]
        do {
            extrasLoaded = try LoRAUpdate.loadLongLoRAExtras(in: directory, modelKeys: keys)
        } catch let failure as WeightConverter.Failure {
            throw failure
        } catch let basalt as BasaltError {
            throw basalt
        } catch {
            throw WeightConverter.Failure.malformed("LongLoRA extra weights unreadable: \(error.localizedDescription)")
        }
        if !PEFTLoRAReader.isPEFT(directory),
           let cfgData = try? Data(contentsOf: directory.appending(component: "adapter_config.json")),
           let obj = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any],
           let ftType = obj["fine_tune_type"] as? String,
           BasisWeightMergerHelpers.basisFineTuneTypes.contains(ftType) {
            self.legacy = nil
            self.basis = try BasisWeightMergerHelpers.loadBasisMerge(
                fineTuneType: ftType,
                configData: cfgData,
                directory: directory,
                keys: keys,
                quantization: quantization
            )
            self.edit = nil
            self.extras = extrasLoaded
            return
        }
        do {
            let loaded = try LoRAUpdate(directory: directory, keys: keys, baseContext: baseContext, moeFuseMean: moeFuseMean)
            self.legacy = loaded
            self.basis = nil
            self.edit = nil
            self.extras = loaded.extras
        } catch let failure as WeightConverter.Failure {
            throw failure
        } catch let basalt as BasaltError {
            throw basalt
        } catch {
            throw WeightConverter.Failure.malformed(error.localizedDescription)
        }
    }

    func hasWeightTransform(for base: String) -> Bool {
        legacy?.pairs[base] != nil || legacy?.denseDeltas["\(base).weight"] != nil || legacy?.ia3Vectors[base] != nil || basis?.weightOps[base] != nil || edit?.weightOps[base] != nil
    }

    func mergedWeight(_ weight: MLXArray, base: String) throws(WeightConverter.Failure) -> MLXArray {
        if let ops = edit?.weightOps[base] {
            return try EditAdapterMergePayload.apply(ops, to: weight, key: "\(base).weight")
        }
        if let op = basis?.weightOps[base] {
            return try op.apply(to: weight, layer: base)
        }
        if let legacy, let pair = legacy.pairs[base] {
            do {
                return try LoRAUpdate.merged(weight, pair, scale: legacy.scale, layer: base)
            } catch let failure as WeightConverter.Failure {
                throw failure
            } catch {
                throw .malformed(error.localizedDescription)
            }
        }
        if let ia3 = legacy?.ia3Vectors[base] {
            do {
                return try LoRAUpdate.mergeIA3Weight(weight, scale: ia3.scale, axis: ia3.axis, layer: base)
            } catch let failure as WeightConverter.Failure {
                throw failure
            } catch {
                throw .malformed(error.localizedDescription)
            }
        }
        if let delta = legacy?.denseDeltas["\(base).weight"], delta.shape == weight.shape {
            return (weight.asType(.float32) + delta.asType(.float32)).asType(weight.dtype)
        }
        return weight
    }

    func transformedBias(_ existingBias: MLXArray, base: String) throws(WeightConverter.Failure) -> MLXArray? {
        if let ops = edit?.tensorOps["\(base).bias"] {
            return try EditAdapterMergePayload.apply(ops, to: existingBias, key: "\(base).bias")
        }
        if let op = basis?.biasOps[base] {
            return try op.merged(existing: existingBias, fallbackDType: existingBias.dtype, layer: base)
        }
        if let ia3 = legacy?.ia3Vectors[base], ia3.axis == .output {
            guard existingBias.ndim == 1, ia3.scale.ndim == 1, ia3.scale.dim(0) == existingBias.dim(0) else {
                throw .malformed("IA3 layer \(base): bias shape \(existingBias.shape) does not match scale shape \(ia3.scale.shape)")
            }
            return (existingBias.asType(.float32) * ia3.scale.asType(.float32)).asType(existingBias.dtype)
        }
        if let delta = legacy?.denseDeltas["\(base).bias"], delta.shape == existingBias.shape {
            return (existingBias.asType(.float32) + delta.asType(.float32)).asType(existingBias.dtype)
        }
        return nil
    }

    func transformedTensor(_ existing: MLXArray, key: String) throws(WeightConverter.Failure) -> MLXArray? {
        guard let ops = edit?.tensorOps[key] else { return nil }
        return try EditAdapterMergePayload.apply(ops, to: existing, key: key)
    }

    func injectedBias(for base: String, fallbackDType: DType) throws(WeightConverter.Failure) -> MLXArray? {
        guard let op = basis?.biasOps[base] else { return nil }
        return try op.merged(existing: nil, fallbackDType: fallbackDType, layer: base)
    }

    func willInjectMissingBiases(existingKeys: [String: URL]) -> Bool {
        guard let biasOps = basis?.biasOps else { return false }
        for (base, op) in biasOps where existingKeys["\(base).bias"] == nil {
            if (try? op.merged(existing: nil, fallbackDType: .float32, layer: base)) != nil {
                return true
            }
        }
        return false
    }
}
