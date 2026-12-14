import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct UniversalBrainDummyTokenizer: MLXLMCommon.Tokenizer {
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

struct UniversalBrainInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "universal_brain is a neural signal foundation encoder and does not generate chat tokens")
    }
}

package enum UniversalBrainBaseLoader {
    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard let rootCfg = ModelCache.config(at: directory),
              UniversalBrainBaseConfiguration.describes(rootCfg) else {
            return nil
        }
        let config = try UniversalBrainBaseConfiguration.load(from: directory)
        let model = UniversalBrainBaseModel(config)
        let shards = safetensorsFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for universal_brain")
        }
        let quantized = try installQuantizationIfPresent(in: directory, model: model, shards: shards)
        let isPyTorch = detectPyTorchFormat(shards: shards)
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays = try MLX.loadArrays(url: shard)
            for (key, value) in arrays { merged[key] = value }
        }
        let sanitized = model.sanitize(weights: merged, isPyTorch: isPyTorch)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: quantized ? .noUnusedKeys : .all)
        try model.prepare()
        eval(model)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: UniversalBrainInputProcessor(),
            tokenizer: UniversalBrainDummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    private static func detectPyTorchFormat(shards: [URL]) -> Bool {
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size),
               let format = header.metadata["format"]?.lowercased() {
                return format != "mlx"
            }
        }
        return true
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: UniversalBrainBaseModel,
        shards: [URL]
    ) throws -> Bool {
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(manifest.modules, in: model)
            return true
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return false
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
        return true
    }
}
