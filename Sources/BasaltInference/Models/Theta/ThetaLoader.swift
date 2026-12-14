import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct ThetaDummyTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

struct ThetaInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "theta is a weight-space autoencoder and does not generate chat tokens")
    }
}

package enum ThetaLoader {
    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard let rootCfg = ModelCache.config(at: directory),
              let rawType = rootCfg["model_type"] as? String,
              rawType.lowercased() == ThetaConfiguration.modelType else {
            return nil
        }
        let config = try ThetaConfiguration.load(from: directory)
        let model = ThetaModel(config)
        let weightDir = resolveWeightDirectory(in: directory)
        let shards = safetensorsFiles(in: weightDir)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: weightDir.path, reason: "no .safetensors shards found for theta")
        }
        try installQuantizationIfPresent(in: [weightDir, directory], model: model, shards: shards)
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays = try MLX.loadArrays(url: shard)
            for (key, value) in arrays { merged[key] = value }
        }
        let sanitized = model.sanitize(weights: merged)
        model.update(parameters: ModuleParameters.unflattened(sanitized))
        try model.prepare()
        eval(model)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: ThetaInputProcessor(),
            tokenizer: ThetaDummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func resolveWeightDirectory(in directory: URL) -> URL {
        if !safetensorsFiles(in: directory).isEmpty {
            return directory
        }
        let modelSub = directory.appending(component: "model")
        if !safetensorsFiles(in: modelSub).isEmpty {
            return modelSub
        }
        return directory
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    private static func installQuantizationIfPresent(
        in directories: [URL],
        model: ThetaModel,
        shards: [URL]
    ) throws {
        for dir in directories {
            if let manifest = try MACaQNativeLoader.manifest(in: dir) {
                try MACaQNativeLoader.install(manifest.modules, in: model)
                return
            }
        }
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard let data = try? Data(contentsOf: cfgURL),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  json["quantization"] != nil || json["quantization_config"] != nil,
                  let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
                  let perLayer = base.perLayerQuantization else {
                continue
            }
            var scaleKeys: Set<String> = []
            for shard in shards {
                let resolved = shard.resolvingSymlinksInPath()
                let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
                if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                    scaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".scales") })
                }
            }
            try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
            return
        }
    }
}
