import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum StaticW4A8NativeLoader {
    package static let configKey = "qat_static_activations"

    package struct Manifest: Codable, Sendable, Equatable {
        package var version: Int
        package var granularity: QATActivationGranularity
        package var groupSize: Int
        package var activationBits: Int

        enum CodingKeys: String, CodingKey {
            case version, granularity
            case groupSize = "group_size"
            case activationBits = "activation_bits"
        }

        package init(
            version: Int = 1,
            granularity: QATActivationGranularity = .perChannel,
            groupSize: Int = 32,
            activationBits: Int = 8
        ) {
            self.version = version
            self.granularity = granularity
            self.groupSize = groupSize
            self.activationBits = activationBits
        }
    }

    package static func manifest(in directory: URL) throws(BasaltError) -> Manifest? {
        let configURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let raw = json[configKey] else {
            return nil
        }
        guard let manifestData = try? JSONSerialization.data(withJSONObject: raw),
              let decoded = try? JSONDecoder().decode(Manifest.self, from: manifestData),
              decoded.version == 1 else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "invalid \(configKey) manifest")
        }
        try QATStaticActivationSpec(
            granularity: decoded.granularity,
            groupSize: decoded.groupSize,
            activationBits: decoded.activationBits
        ).validate()
        return decoded
    }

    package static func actScaleShapes(in directory: URL) -> [String: [Int]] {
        let fm = FileManager.default
        let files = ((try? fm.contentsOfDirectory(atPath: directory.path)) ?? [])
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
        var found: [String: [Int]] = [:]
        for name in files {
            let url = directory.appending(component: name).resolvingSymlinksInPath()
            let size = (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size) else { continue }
            for (key, meta) in header.tensors where key.hasSuffix(".act_scales") {
                found[String(key.dropLast(".act_scales".count))] = meta.shape
            }
        }
        return found
    }

    package static func actScaleKeys(in directory: URL) -> Set<String> {
        Set(actScaleShapes(in: directory).keys)
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        let manifest = try manifest(in: directory)
        let actShapes = actScaleShapes(in: directory)
        guard manifest != nil || !actShapes.isEmpty else { return nil }
        let rawConfig = try Data(contentsOf: directory.appending(component: "config.json"))
        guard let json = (try? JSONSerialization.jsonObject(with: rawConfig)) as? [String: Any],
              let modelType = (json["model_type"] as? String)
                  ?? ((json["text_config"] as? [String: Any])?["model_type"] as? String),
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: rawConfig),
              let perLayer = base.perLayerQuantization else {
            throw BasaltError.modelConfigurationInvalid(
                path: directory.appending(component: "config.json").path,
                reason: "static W4A8 checkpoint requires model_type and quantization config")
        }
        await MLXInferenceEngine.registerAliases()
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            do {
                let model = try await family.types.createModel(configuration: rawConfig, modelType: modelType)
                try InjectedBiasLoader.installIfPresent(in: directory, model: model)
                try install(in: model, perLayer: perLayer, actScaleShapes: actShapes)
                try perLayer.installUntouchedQuantized(
                    in: model,
                    scaleKeys: headerSummary.scaleKeys,
                    globalScaleKeys: headerSummary.globalScaleKeys,
                    onlyPrefixMismatched: !headerSummary.needsVLMQwen35SanitizeWithMLXFormat)
                let request = ModelContainerLoadRequest(
                    weightDirectory: directory,
                    configDirectory: directory,
                    base: base,
                    modelType: modelType,
                    headerSummary: headerSummary,
                    quantizationForSanitized: nil)
                let container = try await request.finalize(
                    model: model, family: family, tokenizerLoader: tokenizerLoader)
                try await container.perform { context in
                    try validateLoaded(model: context.model, manifest: manifest)
                }
                return container
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("static W4A8: no model factory knows model_type \(modelType)")
    }

    package static func install(
        in model: Module,
        perLayer: BaseConfiguration.PerLayerQuantization,
        actScaleShapes: [String: [Int]]
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (path, leaf) in model.leafModules().flattened() where !(leaf is Quantized) {
            let candidates = LayerPathCandidates.candidates(for: path)
            let matchedShape = candidates.lazy.compactMap { actScaleShapes[$0] }.first
            guard let scaleShape = matchedShape,
                  let linear = leaf as? Linear,
                  let q = perLayer.resolvedQuantization(layer: path) else {
                continue
            }
            guard q.mode == .affine, [4, 8].contains(q.bits), [32, 64, 128].contains(q.groupSize) else {
                throw .invalidRequestStructure(
                    details: "static W4A8: \(path) requires affine 4/8-bit with groupSize 32/64/128, got \(q.mode.rawValue):\(q.bits):\(q.groupSize)")
            }
            let (_, inputs) = linear.shape
            _ = try QATStaticActivationSpec.inferredGranularity(shape: scaleShape, inputs: inputs)
            let layer = StaticW4A8Linear.placeholder(
                replacing: linear,
                actScales: MLXArray.ones(scaleShape, dtype: .float32),
                groupSize: q.groupSize,
                bits: q.bits)
            updates.append((path, layer))
        }
        FlintModel.applyLeafModuleUpdates(updates, in: model)
    }

    package static func validateLoaded(model: Module, manifest: Manifest?) throws(BasaltError) {
        for (_, module) in model.leafModules().flattened() {
            guard let layer = module as? StaticW4A8Linear else { continue }
            try layer.validateActScales()
            if let manifest, let actScales = layer.actScales {
                let spec = QATStaticActivationSpec(
                    granularity: manifest.granularity,
                    groupSize: manifest.groupSize,
                    activationBits: manifest.activationBits)
                try spec.validateShape(actScales.shape, inputs: layer.shape.1)
            }
        }
        if manifest != nil, !model.leafModules().flattened().contains(where: { $0.1 is StaticW4A8Linear }) {
            throw .invalidRequestStructure(details: "static W4A8: manifest \(configKey) present but no layer has act_scales")
        }
    }
}
