import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

enum VisionPreparedItem {
    case image(index: Int, prepared: PreparedVisionImage)
    case tokens(index: Int, ids: [Int])
}

actor VisionEmbeddingContainer {
    enum LoadedModel {
        case dinov3(DINOv3ViTModel)
        case siglip2(SigLIP2Model, textRuntime: SigLIPTextRuntimeConfig, tokenizer: (any MLXLMCommon.Tokenizer)?)
        case siglip2Vision(SigLIP2VisionModel)
    }

    let modelId: String
    let preprocessor: VisionPreprocessorConfig
    let model: LoadedModel

    static func load(id: String, directory: URL) async throws(BasaltError) -> VisionEmbeddingContainer {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(path: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "could not read config.json: \(error.localizedDescription)")
        }
        let rawObject: [String: Any]
        do {
            guard let parsed = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
                throw BasaltError.modelConfigurationInvalid(path: configURL.path, reason: "config.json must be a JSON object")
            }
            rawObject = parsed
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "invalid config.json: \(error.localizedDescription)")
        }
        let modelType = rawObject["model_type"] as? String ?? ""
        guard let kind = VisionEmbeddingModelKind.resolve(modelType: modelType) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "unsupported vision embedding model_type '\(modelType)'")
        }
        let tokenizer: (any MLXLMCommon.Tokenizer)?
        if kind.isDualEncoder {
            tokenizer = try await Self.loadTokenizerIfPresent(from: resolvedDir)
        } else {
            tokenizer = nil
        }
        let (preprocessor, loadedModel) = try await Self.buildAndLoadModel(
            modelId: id,
            resolvedDirectory: resolvedDir,
            kind: kind,
            configData: configData,
            tokenizer: tokenizer)
        return VisionEmbeddingContainer(modelId: id, preprocessor: preprocessor, model: loadedModel)
    }

    private init(
        modelId: String,
        preprocessor: VisionPreprocessorConfig,
        model: LoadedModel
    ) {
        self.modelId = modelId
        self.preprocessor = preprocessor
        self.model = model
    }

    func embed(
        _ inputs: [EmbeddingInput],
        dimensions: Int?,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> Embeddings {
        guard !inputs.isEmpty else {
            throw .invalidRequestStructure(details: "at least one input is required")
        }
        if let dimensions {
            throw .invalidRequestStructure(details: "'\(modelId)' was not trained with Matryoshka representation learning, so it does not take \"dimensions\" (\(dimensions))")
        }
        let prepared = try prepareInputs(inputs)
        var vectors = [[Float]](repeating: [], count: inputs.count)
        let imageTokens = try await runImageBatches(prepared.images, yieldingTo: gate, into: &vectors)
        let textTokens = try await runTextBatches(prepared.texts, yieldingTo: gate, into: &vectors)
        return Embeddings(vectors: vectors, promptTokens: imageTokens + textTokens)
    }

    func similarity(
        images: [ImageInput],
        texts: [String],
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> ImageTextSimilarity {
        guard case .siglip2(let net, _, _) = model else {
            throw .invalidRequestStructure(details: "image-text similarity requires a dual-encoder model such as SigLIP 2; '\(modelId)' is vision-only")
        }
        guard !images.isEmpty, !texts.isEmpty else {
            throw .invalidRequestStructure(details: "similarity scoring requires at least one image and one text query")
        }
        var combined: [EmbeddingInput] = []
        combined.reserveCapacity(images.count + texts.count)
        for image in images { combined.append(.image(image)) }
        for text in texts { combined.append(.text(text)) }
        let embeddings = try await embed(combined, dimensions: nil, yieldingTo: gate)
        let imageVectors = Array(embeddings.vectors.prefix(images.count))
        let textVectors = Array(embeddings.vectors.suffix(texts.count))
        let scale = net.logitScale.asType(.float32).asArray(Float.self).first ?? 0
        let bias = net.logitBias.asType(.float32).asArray(Float.self).first ?? 0
        return SigLIP2Model.scoreSimilarity(
            imageVectors: imageVectors,
            textVectors: textVectors,
            logitScale: scale,
            logitBias: bias)
    }
}
