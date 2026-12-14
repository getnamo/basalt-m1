import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Ideogram46DummyTokenizer: MLXLMCommon.Tokenizer {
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

struct Ideogram46InputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "ideogram_4_6 is an image diffusion transformer and does not generate chat tokens")
    }
}

package enum Ideogram46Loader {
    package static func isIdeogram46Directory(_ directory: URL) -> Bool {
        if hasIdeogram46ModelIndex(in: directory) {
            return true
        }
        for candidate in [directory.appending(path: "transformer/config.json"), directory.appending(component: "config.json")] {
            if matchesIdeogram46Config(at: candidate) {
                return true
            }
        }
        for dir in [directory.appending(component: "transformer"), directory] {
            for shard in MediaDiTStrictLoader.safetensorsFiles(in: dir).prefix(1) {
                let resolved = shard.resolvingSymlinksInPath()
                let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
                if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size),
                   Ideogram46Sanitizer.hasRealIdeogram46Keys(header.tensors.keys) {
                    return true
                }
            }
        }
        return false
    }

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard isIdeogram46EngineTarget(in: directory) else { return nil }
        let config = try Ideogram46Configuration.load(from: directory)
        let (model, _) = try loadTransformer(directory: directory, config: config)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: Ideogram46InputProcessor(),
            tokenizer: Ideogram46DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func loadTransformer(
        directory: URL,
        config: Ideogram46Configuration
    ) throws(BasaltError) -> (model: Ideogram46Model, report: ImageStrictLoadReport) {
        let model = Ideogram46Model(config)
        let weightDir = MediaDiTStrictLoader.resolveTransformerWeightDir(in: directory)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: weightDir, tag: "ideogram_4_6")
        let scaleKeys = Set(rawTensors.keys.filter { $0.hasSuffix(".scales") })
        try installQuantizationIfPresent(in: [weightDir, directory], model: model, scaleKeys: scaleKeys)
        let sanitized = Ideogram46Sanitizer.sanitizeTransformerWeights(rawTensors, config: config)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected, sanitized: sanitized, into: model, path: sourcePath, tag: "ideogram_4_6"
        )
        let report = ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expected.count,
            loadedParameterCount: sanitized.count,
            transposedConv2dCount: 0,
            componentPaths: [sourcePath]
        )
        return (model, report)
    }

    package static func installQuantizationIfPresent(
        in directories: [URL],
        model: Ideogram46Model,
        scaleKeys: Set<String>
    ) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for dir in directories {
            if let manifest = try MACaQNativeLoader.manifest(in: dir) {
                let filtered = mapLinearManifestModules(manifest.modules, named: named)
                if !filtered.isEmpty {
                    try MACaQNativeLoader.install(filtered, in: model)
                }
                return
            }
        }
        let normalizedScales = normalizeScaleKeys(scaleKeys)
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard ImageStrictWeightLoader.isRegularFile(cfgURL),
                  let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  json["quantization"] != nil || json["quantization_config"] != nil,
                  let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
                  let perLayer = base.perLayerQuantization else {
                continue
            }
            let linearOnlyScales = filterLinearScaleKeys(normalizedScales, named: named)
            try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: linearOnlyScales, in: model)
            return
        }
    }

    private static func mapLinearManifestModules(
        _ rawModules: [String: MACaQLayerSpec],
        named: [String: Module]
    ) -> [String: MACaQLayerSpec] {
        var mapped: [String: MACaQLayerSpec] = [:]
        mapped.reserveCapacity(rawModules.count)
        for (rawKey, spec) in rawModules {
            let cleanKey = Ideogram46Sanitizer.mapQuantizationModulePath(rawKey)
            if let target = named[cleanKey], !(target is Linear || target is SwitchLinear) {
                continue
            }
            if named[cleanKey] != nil {
                mapped[cleanKey] = spec
            }
        }
        return mapped
    }

    private static func normalizeScaleKeys(_ scaleKeys: Set<String>) -> Set<String> {
        var normalized: Set<String> = []
        normalized.reserveCapacity(scaleKeys.count)
        for rawKey in scaleKeys {
            let stripped = Ideogram46Sanitizer.stripOuterPrefix(rawKey)
            if stripped.hasSuffix(".attention.to_out.scales") {
                normalized.insert(String(stripped.dropLast(".scales".count)) + ".0.scales")
            } else {
                normalized.insert(stripped)
            }
        }
        return normalized
    }

    private static func filterLinearScaleKeys(_ scaleKeys: Set<String>, named: [String: Module]) -> Set<String> {
        var filtered: Set<String> = []
        for scaleKey in scaleKeys where scaleKey.hasSuffix(".scales") {
            let modKey = String(scaleKey.dropLast(".scales".count))
            if let mod = named[modKey], mod is Linear || mod is SwitchLinear {
                filtered.insert(scaleKey)
            }
        }
        return filtered
    }

    private static func isIdeogram46EngineTarget(in directory: URL) -> Bool {
        if hasIdeogram46ModelIndex(in: directory) {
            return true
        }
        for candidate in [directory.appending(component: "config.json"), directory.appending(path: "transformer/config.json")] {
            if matchesIdeogram46Config(at: candidate) {
                return true
            }
        }
        return false
    }

    private static func hasIdeogram46ModelIndex(in directory: URL) -> Bool {
        let indexURL = directory.appending(component: "model_index.json")
        guard ImageStrictWeightLoader.isRegularFile(indexURL),
              let data = try? Data(contentsOf: indexURL.resolvingSymlinksInPath()),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        let cls = (json["_class_name"] as? String)?.lowercased() ?? ""
        if cls == "ideogram46pipeline" {
            return true
        }
        if let tf = json["transformer"] as? [String],
           tf.contains(where: { $0.lowercased().contains("ideogram46") }) {
            return true
        }
        return false
    }

    private static func matchesIdeogram46Config(at candidate: URL) -> Bool {
        guard ImageStrictWeightLoader.isRegularFile(candidate),
              let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
        let className = (json["_class_name"] as? String)?.lowercased() ?? ""
        return Ideogram46Configuration.supportedModelTypes.contains(modelType)
            || className == "ideogram46transformer2dmodel"
    }
}
