import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import BasaltCore

final class GigaChatAudioModel: Module, LLMModel, KVCacheDimensionProvider, AdditionalWeightFilesProviding {
    static let audioPrefixes = ["encoder.", "modality_adapter."]

    let audio: GigaChatAudioConfiguration
    let additionalWeightFiles: [String]
    @ModuleInfo(key: "language_model") var languageModel: DeepseekV3Model
    @ModuleInfo(key: "encoder") var encoder: GigaAMEncoder
    @ModuleInfo(key: "modality_adapter") var adapter: GigaAMAdapter

    var kvHeads: [Int] { languageModel.kvHeads }
    var loraLayers: [Module] { languageModel.loraLayers }

    init(_ text: DeepseekV3Configuration, audio: GigaChatAudioConfiguration, weightFiles: [String] = []) {
        self.audio = audio
        additionalWeightFiles = weightFiles
        _languageModel.wrappedValue = DeepseekV3Model(text)
        _encoder.wrappedValue = GigaAMEncoder(audio.encoder)
        _adapter.wrappedValue = GigaAMAdapter(audio)
    }

    func prepare() throws { try languageModel.prepare() }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    func encode(_ mel: MLXArray) -> MLXArray {
        adapter(encoder(mel))
    }

    func audioFeatures(_ audio: LMInput.ProcessedAudio) -> MLXArray {
        let lengths = audio.mask.map { $0.asType(.int32).sum(axis: -1).asArray(Int.self) }
            ?? Array(repeating: audio.features.dim(1), count: audio.features.dim(0))
        let clips = lengths.enumerated().map { index, frames in
            encode(audio.features[index ..< index + 1, ..<frames])[0]
        }
        return concatenated(clips, axis: 0)
    }

    func inputEmbeddings(_ tokens: MLXArray, audio: LMInput.ProcessedAudio) throws -> MLXArray {
        let embedded = languageModel.model.embedTokens(tokens)
        let features = audioFeatures(audio).asType(embedded.dtype)
        let positions = tokens[0].asArray(Int.self).enumerated().compactMap { $1 == self.audio.audioTokenId ? Int32($0) : nil }
        guard positions.count == features.dim(0) else {
            throw BasaltError.invalidRequestStructure(
                details: "the prompt holds \(positions.count) audio tokens for \(features.dim(0)) encoded audio frames")
        }
        embedded[0..., MLXArray(positions), 0...] = features.expandedDimensions(axis: 0)
        return embedded
    }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        guard let audio = input.audio else {
            return try languageModel.prepare(input, cache: cache, state: state, prefill: prefill)
        }
        let tokens = input.text.tokens.ndim == 1 ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        let embeddings = try inputEmbeddings(tokens, audio: audio)
        let total = embeddings.dim(1)
        let processed = try prefill.forEachChunk(total: total) { range in
            _ = languageModel(tokens[0..., range], cache: cache, inputEmbeddings: embeddings[0..., range, 0...])
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let logits = languageModel(tokens[0..., processed...], cache: cache, inputEmbeddings: embeddings[0..., processed..., 0...])
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits))
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        var text: [String: MLXArray] = [:]
        var sanitized: [String: MLXArray] = [:]
        for (key, value) in weights {
            if Self.audioPrefixes.contains(where: { key.hasPrefix($0) }) { sanitized[key] = value } else { text[key] = value }
        }
        for (key, value) in languageModel.sanitize(weights: text, metadata: metadata) {
            sanitized["language_model." + key] = value
        }
        return sanitized
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: weights, metadata: [:])
    }
}

enum GigaChatAudioLoader {
    static let textModelType = "deepseek_v3"

    struct PackReference: Decodable {
        struct Files: Decodable {
            let audioConfig: String
            let audioWeights: String

            enum CodingKeys: String, CodingKey {
                case audioConfig = "audio_config"
                case audioWeights = "audio_weights"
            }
        }

        let modelType: String?
        let files: Files?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case files = "gigachat_audio_mlx"
        }
    }

    static func plainName(_ name: String) throws(BasaltError) -> String {
        guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), name != ".", name != ".." else {
            throw .invalidRequestStructure(details: "gigachat_audio_mlx names '\(name)', which is not a file beside config.json")
        }
        return name
    }

    static func model(in directory: URL) throws -> GigaChatAudioModel? {
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        guard let reference = try? JSONDecoder.json5().decode(PackReference.self, from: config), let files = reference.files else { return nil }
        guard reference.modelType == textModelType else {
            throw BasaltError.invalidRequestStructure(
                details: "gigachat_audio_mlx wraps a \(textModelType) decoder, but config.json declares model_type \(reference.modelType ?? "none")")
        }
        let audioConfig = try Data(contentsOf: directory.appending(component: try plainName(files.audioConfig)))
        let audio = try JSONDecoder.json5().decode(GigaChatAudioConfiguration.self, from: audioConfig).validated()
        let text = try JSONDecoder.json5().decode(DeepseekV3Configuration.self, from: config)
        return GigaChatAudioModel(text, audio: audio, weightFiles: [try plainName(files.audioWeights)])
    }

    static func loadContainer(from directory: URL, tokenizerLoader: any TokenizerLoader) async throws -> ModelContainer? {
        guard let model = try model(in: directory) else { return nil }
        let registry = ModelTypeRegistry<any LanguageModel>(creators: [textModelType: { _ in model }])
        return try await LLMModelFactory(typeRegistry: registry, modelRegistry: LLMRegistry.shared)
            .loadContainer(from: directory, using: tokenizerLoader)
    }
}
