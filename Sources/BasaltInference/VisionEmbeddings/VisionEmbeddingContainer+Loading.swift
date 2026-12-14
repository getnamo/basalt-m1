import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension VisionEmbeddingContainer {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    static func buildAndLoadModel(
        modelId: String,
        resolvedDirectory: URL,
        kind: VisionEmbeddingModelKind,
        configData: Data,
        tokenizer: (any MLXLMCommon.Tokenizer)?
    ) async throws(BasaltError) -> (VisionPreprocessorConfig, LoadedModel) {
        let configPath = resolvedDirectory.appending(path: "config.json").path
        let baseConfig = try decodeBaseConfig(configData, path: configPath)
        switch kind {
        case .dinov3:
            let config = try decodeDINOv3Config(configData, path: configPath)
            let preprocessor = try VisionPreprocessorConfig.load(directory: resolvedDirectory, defaults: .defaultDINOv3(config))
            let net = DINOv3ViTModel(config)
            try await loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            return (preprocessor, .dinov3(net))
        case .siglip, .siglip2:
            let config = try SigLIP2Configuration.decode(from: configData, path: configPath, kind: kind)
            guard let textConfig = config.text else {
                throw .modelConfigurationInvalid(path: configPath, reason: "\(kind.rawValue) requires text_config")
            }
            let preprocessor = try VisionPreprocessorConfig.load(directory: resolvedDirectory, defaults: .defaultSigLIP(config))
            let net = SigLIP2Model(vision: config.vision, text: textConfig)
            try await loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            let textRuntime = SigLIPTextRuntimeConfig.resolve(
                textConfig: textConfig,
                kind: kind,
                tokenizer: tokenizer,
                tokenizerConfigObject: SigLIPTextRuntimeConfig.loadTokenizerConfigObject(in: resolvedDirectory))
            return (preprocessor, .siglip2(net, textRuntime: textRuntime, tokenizer: tokenizer))
        case .siglipVision, .siglip2Vision:
            let config = try SigLIP2Configuration.decode(from: configData, path: configPath, kind: kind)
            let preprocessor = try VisionPreprocessorConfig.load(directory: resolvedDirectory, defaults: .defaultSigLIP(config))
            let net = SigLIP2VisionModel(config.vision)
            try await loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            return (preprocessor, .siglip2Vision(net))
        }
    }

    static func decodeBaseConfig(_ data: Data, path: String) throws(BasaltError) -> BaseConfiguration {
        do {
            return try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid quantization or base config.json: \(error.localizedDescription)")
        }
    }

    static func decodeDINOv3Config(_ data: Data, path: String) throws(BasaltError) -> DINOv3ViTConfiguration {
        let config: DINOv3ViTConfiguration
        do {
            config = try JSONDecoder.json5().decode(DINOv3ViTConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid DINOv3 config.json: \(error.localizedDescription)")
        }
        try config.validate(path: path)
        return config
    }

    static func loadTokenizerIfPresent(from directory: URL) async throws(BasaltError) -> (any MLXLMCommon.Tokenizer)? {
        let required = ["tokenizer.json", "tokenizer_config.json"]
        let hasTokenizer = required.allSatisfy {
            FileManager.default.fileExists(atPath: directory.appending(path: $0).path)
        }
        guard hasTokenizer else { return nil }
        do {
            return try await DefaultTokenizerLoader().load(from: directory)
        } catch {
            throw .modelConfigurationInvalid(path: directory.path, reason: "could not load tokenizer: \(error.localizedDescription)")
        }
    }

    static func loadVerifiedWeights(
        directory: URL,
        model: BaseLanguageModel,
        modelId: String,
        baseConfig: BaseConfiguration
    ) async throws(BasaltError) {
        guard hasWeightFiles(in: directory) else {
            throw .weightsCorrupted(path: directory.path, reason: "no .safetensors weight files found for '\(modelId)'")
        }
        do {
            try await MLXLMCommon.loadWeights(
                modelDirectory: directory,
                model: model,
                perLayerQuantization: baseConfig.perLayerQuantization?.normalized(for: model))
        } catch {
            throw .weightsCorrupted(path: directory.path, reason: "failed to load weights for '\(modelId)': \(error.localizedDescription)")
        }
        model.train(false)
        eval(model)
    }

    private static func hasWeightFiles(in directory: URL) -> Bool {
        let manager = FileManager.default
        let contents = (try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        if contents.contains(where: { $0.pathExtension == "safetensors" }) {
            return true
        }
        let indexURL = directory.appending(path: "model.safetensors.index.json")
        guard let data = try? Data(contentsOf: indexURL),
              let index = try? JSONDecoder().decode(SafetensorsIndex.self, from: data),
              !index.weightMap.isEmpty else {
            return false
        }
        return Set(index.weightMap.values).allSatisfy { shard in
            manager.fileExists(atPath: directory.appending(path: shard).path)
        }
    }
}
