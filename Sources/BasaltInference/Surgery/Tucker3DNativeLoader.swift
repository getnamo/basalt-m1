import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum Tucker3DNativeLoader {
    package static func manifest(in directory: URL) throws(BasaltError) -> Tucker3DManifest? {
        let configURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let raw = json[Tucker3DGaugeConfig.configKey] else {
            return nil
        }
        guard let manifestData = try? JSONSerialization.data(withJSONObject: raw),
              let decoded = try? JSONDecoder().decode(Tucker3DManifest.self, from: manifestData),
              decoded.version == 1,
              decoded.surgeryType == Tucker3DGaugeConfig.surgeryType else {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "invalid \(Tucker3DGaugeConfig.configKey) manifest or unsupported version")
        }
        return decoded
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard let manifest = try manifest(in: directory) else { return nil }
        let rawConfig = try Data(contentsOf: directory.appending(component: "config.json"))
        guard let json = try JSONSerialization.jsonObject(with: rawConfig) as? [String: Any],
              let modelType = (json["model_type"] as? String)
                  ?? ((json["text_config"] as? [String: Any])?["model_type"] as? String) else {
            throw BasaltError.inferenceError("Tucker3D native: missing model_type in config.json")
        }
        var failure: (any Error)?
        await MLXInferenceEngine.registerAliases()
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            do {
                let model = try await family.types.createModel(configuration: rawConfig, modelType: modelType)
                try InjectedBiasLoader.installIfPresent(in: directory, model: model)
                try installPlaceholders(manifest: manifest, in: model)
                let registry = ModelTypeRegistry<any LanguageModel>(creators: [modelType: { _ in model }])
                return try await family.factory(registry).loadContainer(from: directory, using: tokenizerLoader)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("Tucker3D native: no model factory knows model_type \(modelType)")
    }

    package static func installPlaceholders(manifest: Tucker3DManifest, in model: Module) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for layer in manifest.layers.values.sorted(by: { $0.layerIndex < $1.layerIndex }) {
            if layer.kFactored {
                try replaceWithPlaceholder(path: layer.kProjPath, rank: layer.ranks.rInK, named: named, root: model)
            }
            if layer.vFactored {
                try replaceWithPlaceholder(path: layer.vProjPath, rank: layer.ranks.rInV, named: named, root: model)
            }
        }
        model.invalidateCompiledTraces()
    }

    private static func replaceWithPlaceholder(
        path: String,
        rank: Int,
        named: [String: Module],
        root: Module
    ) throws(BasaltError) {
        guard let linear = named[path] as? Linear, !(linear is QuantizedLinear) else {
            throw .modelConfigurationInvalid(path: path, reason: "expected dense Linear for Tucker3D projection")
        }
        let (outFeatures, inFeatures) = linear.shape
        let dtype = linear.weight.dtype.isFloatingPoint ? linear.weight.dtype : .bfloat16
        let placeholder = Tucker3DLinear.placeholder(
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            inputRank: rank,
            hasBias: linear.bias != nil,
            dtype: dtype
        )
        try MACaQNativeLoader.swapChild(path: path, replacement: placeholder, named: named, root: root)
    }
}

extension Tucker3DNativeLoader {
    private static let companionSuffixes = [
        ".p_in", ".scales", ".biases", ".global_scale",
    ]

    package static func exportCanonicalShards(
        from source: URL,
        to output: URL,
        dtype: DType,
        prepareDenseSidecars: (URL, URL, DType) throws -> Void
    ) throws -> WeightConverter.Summary {
        let rawCfg = try Data(contentsOf: source.appending(component: "config.json"))
        let cfgJSON = (try? JSONSerialization.jsonObject(with: rawCfg)) as? [String: Any] ?? [:]
        let perLayer = (try? JSONDecoder.json5().decode(BaseConfiguration.self, from: rawCfg))?.perLayerQuantization
        let decodeCtx = BasisTransformConverter.UntouchedQuantizedContext(
            perLayer: perLayer,
            directGlobalScaled: SourceLayout.directGlobalScaledLayers(in: cfgJSON))
        try prepareDenseSidecars(source, output, dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var companions = ShardCompanions(shards: shardNames.map { source.appending(component: $0) })
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !companionSuffixes.contains(where: { key.hasSuffix($0) }) {
                guard let tensor = arrays[key] else { continue }
                let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                let scope = key.hasSuffix(".weight")
                    ? try companions.scope(companionSuffixes.map { base + $0 }, over: arrays, shard: shard)
                    : arrays
                let (outTensor, consumed) = decodeCanonicalEntry(
                    key: key, tensor: tensor, arrays: scope, dtype: dtype, context: decodeCtx)
                eval(outTensor)
                summary.tensors += consumed
                summary.outputTensors += 1
                summary.bytesAfter += outTensor.nbytes
                try writer.add([key: outTensor])
            }
            Memory.clearCache()
        }
        summary.shards = try writer.finish()
        return summary
    }

    private static func decodeCanonicalEntry(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        dtype: DType,
        context: BasisTransformConverter.UntouchedQuantizedContext
    ) -> (MLXArray, Int) {
        guard key.hasSuffix(".weight") else {
            return (tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor, 1)
        }
        let base = String(key.dropLast(".weight".count))
        if let pIn = arrays["\(base).p_in"] {
            let dense = matmul(tensor.asType(.float32), pIn.asType(.float32)).asType(dtype)
            return (dense, 2)
        }
        if let scales = arrays["\(base).scales"] {
            return BasisTransformConverter.decodeUntouchedQuantized(
                base: base, tensor: tensor, scales: scales, arrays: arrays, dtype: dtype, context: context)
        }
        return (tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor, 1)
    }
}
