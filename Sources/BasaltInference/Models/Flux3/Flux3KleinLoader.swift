import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Flux3DummyTokenizer: MLXLMCommon.Tokenizer {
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

struct Flux3InputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "flux3_klein is a flow-map image transformer and does not generate chat tokens")
    }
}

package enum Flux3KleinLoader {
    package static func isRealFlux3Directory(_ directory: URL) -> Bool {
        for candidate in [directory.appending(path: "transformer/config.json"), directory.appending(component: "config.json")] {
            guard ImageStrictWeightLoader.isRegularFile(candidate),
                  let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
            let className = (json["_class_name"] as? String)?.lowercased() ?? ""
            let isFlux3Type = Flux3KleinConfiguration.supportedModelTypes.contains(modelType)
                || className == "flux3transformer2dmodel"
            if isFlux3Type && (json["joint_attention_dim"] != nil || json["flow_map"] != nil || json["axes_dims_rope"] != nil) {
                return true
            }
        }
        let shardDirs = [directory.appending(component: "transformer"), directory]
        for dir in shardDirs {
            for shard in MediaDiTStrictLoader.safetensorsFiles(in: dir).prefix(1) {
                let resolved = shard.resolvingSymlinksInPath()
                let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
                if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size),
                   Flux3KleinSanitizer.hasRealFlux3Keys(header.tensors.keys) {
                    return true
                }
            }
        }
        return false
    }

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard isFlux3EngineTarget(in: directory) else { return nil }
        let config = try Flux3KleinConfiguration.load(from: directory)
        let (model, _) = try loadTransformer(directory: directory, config: config)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: Flux3InputProcessor(),
            tokenizer: Flux3DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    private static func isFlux3EngineTarget(in directory: URL) -> Bool {
        for candidate in [directory.appending(component: "config.json"), directory.appending(path: "transformer/config.json")] {
            guard ImageStrictWeightLoader.isRegularFile(candidate),
                  let data = try? Data(contentsOf: candidate.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
            if Flux3KleinConfiguration.supportedModelTypes.contains(modelType) {
                return true
            }
            let className = (json["_class_name"] as? String)?.lowercased() ?? ""
            if className == "flux3transformer2dmodel" {
                return true
            }
        }
        return false
    }

    package static func loadTransformer(
        directory: URL,
        config: Flux3KleinConfiguration
    ) throws(BasaltError) -> (model: Flux3KleinModel, report: ImageStrictLoadReport) {
        let model = Flux3KleinModel(config)
        let weightDir = MediaDiTStrictLoader.resolveTransformerWeightDir(in: directory)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: weightDir, tag: "flux3_klein")
        let scaleKeys = Set(rawTensors.keys.filter { $0.hasSuffix(".scales") })
        try MediaDiTStrictLoader.installQuantizationIfPresent(in: [weightDir, directory], model: model, scaleKeys: scaleKeys)
        let sanitized = Flux3KleinSanitizer.sanitizeTransformerWeights(rawTensors, config: config)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(expected: expected, sanitized: sanitized, into: model, path: sourcePath, tag: "flux3_klein")
        let report = ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expected.count,
            loadedParameterCount: sanitized.count,
            transposedConv2dCount: 0,
            componentPaths: [sourcePath]
        )
        return (model, report)
    }
}
