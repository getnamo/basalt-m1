import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct SAM3DummyTokenizer: MLXLMCommon.Tokenizer {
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

struct SAM3InputProcessor: UserInputProcessor {
    let label: String

    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "\(label) is a vision/3D model and does not generate chat tokens")
    }
}

package enum SAM3Loader {
    private static let sam3Types = Set(SAM3Configuration.supportedModelTypes.map { $0.lowercased() })
    private static let sam3DBodyTypes = Set(SAM3DBodyConfiguration.supportedModelTypes.map { $0.lowercased() })

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        if let rootCfg = ModelCache.config(at: directory),
           let rawType = rootCfg["model_type"] as? String {
            let lower = rawType.lowercased()
            if sam3Types.contains(lower) {
                return try loadSAM3Container(from: directory)
            }
            if sam3DBodyTypes.contains(lower) {
                return try loadSAM3DBodyContainer(from: directory)
            }
            return nil
        }
        if isSAM3DBodyYAMLDirectory(directory) {
            return try loadSAM3DBodyContainer(from: directory)
        }
        return nil
    }

    package static func isSAM3DBodyYAMLDirectory(_ directory: URL) -> Bool {
        let yamlURL = directory.appending(component: "model_config.yaml")
        guard let data = try? Data(contentsOf: yamlURL),
              let yaml = String(data: data, encoding: .utf8),
              let cfg = try? SAM3DBodyConfiguration.fromModelConfigYAML(yaml, path: yamlURL.path) else {
            return false
        }
        return !cfg.backboneConfig.type.isEmpty
    }

    private static func loadSAM3Container(from directory: URL) throws -> ModelContainer {
        let cfgURL = directory.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        let config = try JSONDecoder.json5().decode(SAM3Configuration.self, from: data).validated()
        let model = SAM3VideoModel(config)
        let shards = safetensorsFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for sam3")
        }
        try installQuantizationIfPresent(in: directory, model: model, shards: shards, mapKey: SAM3Checkpoint.mapKey)
        let (merged, metadata) = try loadAllShards(shards)
        let sanitized = model.sanitize(weights: merged, metadata: metadata)
        model.update(parameters: ModuleParameters.unflattened(sanitized))
        try model.prepare()
        eval(model)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: SAM3InputProcessor(label: "sam3_video"),
            tokenizer: SAM3DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    private static func loadSAM3DBodyContainer(from directory: URL) throws -> ModelContainer {
        let config = try loadSAM3DBodyConfiguration(from: directory)
        let model = SAM3DBodyDINOv3Model(config)
        let shards = safetensorsFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for sam-3d-body")
        }
        try installQuantizationIfPresent(in: directory, model: model, shards: shards, mapKey: SAM3DBodyCheckpoint.mapKey)
        let (merged, metadata) = try loadAllShards(shards)
        let sanitized = model.sanitize(weights: merged, metadata: metadata)
        model.update(parameters: ModuleParameters.unflattened(sanitized))
        try model.prepare()
        eval(model)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: SAM3InputProcessor(label: "sam-3d-body"),
            tokenizer: SAM3DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func loadSAM3DBodyConfiguration(from directory: URL) throws(BasaltError) -> SAM3DBodyConfiguration {
        let cfgURL = directory.appending(component: "config.json")
        if FileManager.default.fileExists(atPath: cfgURL.path) {
            do {
                let data = try Data(contentsOf: cfgURL)
                return try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: data).validated()
            } catch let error as BasaltError {
                throw error
            } catch {
                throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
            }
        }
        let yamlURL = directory.appending(component: "model_config.yaml")
        do {
            let data = try Data(contentsOf: yamlURL)
            guard let yaml = String(data: data, encoding: .utf8) else {
                throw BasaltError.modelConfigurationInvalid(path: yamlURL.path, reason: "model_config.yaml is not valid UTF-8")
            }
            return try SAM3DBodyConfiguration.fromModelConfigYAML(yaml, path: yamlURL.path)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: yamlURL.path, reason: error.localizedDescription)
        }
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    private static func loadAllShards(_ shards: [URL]) throws -> ([String: MLXArray], [String: String]) {
        var merged: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in shards {
            let (arrays, shardMeta) = try MLX.loadArraysAndMetadata(url: shard)
            for (k, v) in arrays { merged[k] = v }
            for (k, v) in shardMeta where metadata[k] == nil { metadata[k] = v }
        }
        return (merged, metadata)
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: Module,
        shards: [URL],
        mapKey: (String) -> String
    ) throws {
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
            var mappedModules: [String: MACaQLayerSpec] = [:]
            for (rawPath, spec) in manifest.modules.sorted(by: { $0.key < $1.key }) {
                let mappedPath = mapKey(rawPath)
                guard let target = named[mappedPath],
                      (target is Linear && !(target is any Quantized))
                        || (target is SwitchLinear && !(target is any Quantized)) else {
                    continue
                }
                if mappedModules[mappedPath] == nil {
                    mappedModules[mappedPath] = spec
                }
            }
            if !mappedModules.isEmpty {
                try MACaQNativeLoader.install(mappedModules, in: model)
            }
            return
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return
        }
        var scaleKeys: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                scaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".scales") }.map(mapKey))
            }
        }
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
    }
}
