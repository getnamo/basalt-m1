import Foundation
import MLX
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension EmbeddingService {
    static func loadEmbeddingBackend(
        id: String,
        directory: URL,
        embeddingAdapter: URL?,
        isCausal: Bool?
    ) async throws(BasaltError) -> (backend: EmbedderBackend, info: EmbeddingModelInfo) {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(path: "config.json")
        let loadedConfig = ModelCache.config(at: resolvedDir)
        if FileManager.default.fileExists(atPath: configURL.path), loadedConfig == nil {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "config.json is unreadable or not valid JSON")
        }
        let config = loadedConfig ?? [:]
        let layout = ["modules.json", "1_Pooling/config.json"].contains {
            FileManager.default.fileExists(atPath: resolvedDir.appending(path: $0).path)
        }
        if let reason = embedderRefusal(
            config: config,
            sentenceTransformersLayout: layout,
            name: id,
            hasAdapter: embeddingAdapter != nil
        ) {
            throw .modelConfigurationInvalid(path: directory.path, reason: reason)
        }
        let modelType = config["model_type"] as? String ?? ""
        if VisionEmbeddingModelKind.resolve(modelType: modelType) != nil {
            let vision = try await VisionEmbeddingContainer.load(id: id, directory: resolvedDir)
            return (.vision(vision), EmbeddingModelInfo(id: id, task: .embedding, truncatesDimensions: false))
        }
        return try await loadTextBackend(id: id, directory: resolvedDir, embeddingAdapter: embeddingAdapter, isCausal: isCausal)
    }

    private static func loadTextBackend(
        id: String,
        directory: URL,
        embeddingAdapter: URL?,
        isCausal: Bool?
    ) async throws(BasaltError) -> (backend: EmbedderBackend, info: EmbeddingModelInfo) {
        let loaded = try await loading(directory) {
            try await EmbedderModelFactory.shared.loadContainer(from: directory, using: DefaultTokenizerLoader())
        }
        if let embeddingAdapter {
            try await loading(embeddingAdapter) {
                let lora = try LoRAContainer.from(directory: embeddingAdapter)
                try await loaded.perform { context in
                    try LeJEPABackbone.applyLoRA(lora, to: context.model)
                }
            }
        }
        let hasPoolingFile = FileManager.default.fileExists(
            atPath: directory.appending(path: "1_Pooling/config.json").path)
        let baseStrategy = await loaded.poolingStrategy
        let resolvedCausal: Bool
        let poolingOverride: Pooling.Strategy?
        if let trained = try embeddingAdapter.flatMap(LeJEPAAdapterMode.load(adapter:)) {
            resolvedCausal = isCausal ?? trained.isCausal
            poolingOverride = .mean
        } else {
            resolvedCausal = isCausal ?? (embeddingAdapter == nil && baseStrategy == .last)
            poolingOverride = (embeddingAdapter != nil || isCausal == false) && !hasPoolingFile && baseStrategy == .last ? .mean : nil
        }
        let readme = (try? String(contentsOf: directory.appending(component: "README.md"), encoding: .utf8)) ?? ""
        let truncates = readme.localizedCaseInsensitiveContains("matryoshka") || readme.contains("MRL")
        return (
            .text(embedder: loaded, isCausal: resolvedCausal, poolingStrategyOverride: poolingOverride),
            EmbeddingModelInfo(id: id, task: .embedding, truncatesDimensions: truncates))
    }

    static func embedText(
        embedder: EmbedderModelContainer,
        inputs: [EmbeddingInput],
        dimensions: Int?,
        isCausal: Bool,
        poolingStrategyOverride: Pooling.Strategy?,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> Embeddings {
        do {
            return try await embedder.perform { context in
                var tokens: [[Int]] = []
                tokens.reserveCapacity(inputs.count)
                for input in inputs {
                    switch input {
                    case .text(let text):
                        tokens.append(context.tokenizer.encode(text: text, addSpecialTokens: true))
                    case .tokens(let ids):
                        tokens.append(ids)
                    case .image:
                        throw BasaltError.invalidRequestStructure(details: "this embedding model accepts only text or token inputs, not images")
                    }
                }
                let total = tokens.reduce(0) { $0 + $1.count }
                guard total <= EmbeddingLimits.maxTokens else {
                    throw BasaltError.contextLengthExceeded(maxTokens: EmbeddingLimits.maxTokens, requested: total)
                }
                let longest = tokens.map(\.count).max() ?? 0
                if let limit = context.model.maxPositionEmbeddings, longest > limit {
                    throw BasaltError.contextLengthExceeded(maxTokens: limit, requested: longest)
                }
                let vocabulary = 0 ..< context.model.vocabularySize
                guard tokens.allSatisfy({ !$0.isEmpty && $0.allSatisfy(vocabulary.contains) }) else {
                    throw BasaltError.invalidRequestStructure(details: "every input needs at least one token, each below the vocabulary size \(vocabulary.upperBound)")
                }
                var vectors = [[Float]](repeating: [], count: tokens.count)
                var pending = microBatches(tokens.map(\.count))
                while !pending.isEmpty {
                    try Task.checkCancellation()
                    var batch = pending.removeFirst()
                    if let gate, await !gate.idle(within: generationWait), batch.count > 1 {
                        pending.insert(contentsOf: batch.dropFirst().map { [$0] }, at: 0)
                        batch = [batch[0]]
                    }
                    let rows = try forward(
                        context, tokens: batch.map { tokens[$0] }, dimensions: dimensions,
                        isCausal: isCausal, strategyOverride: poolingStrategyOverride)
                    for (row, index) in batch.enumerated() { vectors[index] = rows[row] }
                }
                return Embeddings(vectors: vectors, promptTokens: total)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("Embedding failed: \(error)")
        }
    }

    public func similarity(
        images: [ImageInput],
        texts: [String],
        yieldingTo gate: GenerationGate? = nil
    ) async throws(BasaltError) -> ImageTextSimilarity {
        guard let backend else {
            throw .invalidRequestStructure(details: "no embedding model is loaded; start serve with --embedding-model")
        }
        guard case .vision(let vision) = backend else {
            throw .invalidRequestStructure(details: "image-text similarity requires a dual-encoder vision model such as SigLIP 2")
        }
        return try await vision.similarity(images: images, texts: texts, yieldingTo: gate)
    }
}
