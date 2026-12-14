import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension Edge0PackReader {
    package static func loadContainer(
        from directory: URL,
        streaming: Bool = true,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard ModelFitAnalyzer.edge0PackSummary(in: directory) != nil else { return nil }
        let reader = try Edge0PackReader(directory: directory)
        let config = try loadConfiguration(from: directory, reader: reader)
        let model = Qwen4ExpModel(config)
        let mode: ExpertArenaPlan.Mode = streaming ? .streaming : .resident
        try reader.install(into: model, mode: mode)
        let pleURL = directory.appending(component: "ple-fp8.gguf")
        if FileManager.default.fileExists(atPath: pleURL.path) {
            let store = try reader.openPLERowStore()
            model.attachNGramRowStore(store)
        }
        let tokenizer = try await tokenizerLoader.load(from: directory)
        let modelConfig = ModelConfiguration(
            directory: directory,
            toolCallFormat: model.toolCallFormat,
            reasoningConfig: model.reasoningConfig
        )
        let generator = model.messageGenerator(tokenizer: tokenizer)
        let processor = Edge0LLMInputProcessor(tokenizer: tokenizer, messageGenerator: generator)
        let context = ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
        return ModelContainer(context: context)
    }

    private static func loadConfiguration(
        from directory: URL,
        reader: Edge0PackReader
    ) throws -> Qwen4ExpConfiguration {
        let configURL = directory.appending(component: "config.json")
        if let data = try? Data(contentsOf: configURL),
           var decoded = try? JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data) {
            if decoded.latentSize == nil {
                decoded.latentSize = reader.manifest.latentSize
                decoded.latentGroups = reader.manifest.numGroups
                decoded.numExperts = reader.manifest.expertsPerLayer
                decoded.moeIntermediateSize = reader.manifest.moeIntermediateSize
            }
            let pleURL = directory.appending(component: "ple-fp8.gguf")
            if let pleHeader = try? Edge0PLEGGUFHeader.read(from: pleURL) {
                let raw = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
                let textRaw = (raw?["text_config"] as? [String: Any]) ?? raw
                if decoded.pleVocabSize == 0 || textRaw?["ple_vocab_size"] == nil {
                    decoded.pleVocabSize = pleHeader.totalRows
                }
                if textRaw?["ple_embedding_dim"] == nil {
                    decoded.pleEmbeddingDim = pleHeader.embedDim
                }
            }
            return try decoded.validated()
        }
        let dict = try synthesizedConfigDictionary(directory: directory, manifest: reader.manifest)
        let encoded = try JSONSerialization.data(withJSONObject: dict)
        return try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: encoded).validated()
    }

    private static func synthesizedConfigDictionary(
        directory: URL,
        manifest: Edge0PackManifest
    ) throws -> [String: Any] {
        let skeleton = try GGUFFile(url: directory.appending(component: "model-skeleton.gguf"))
        let pleHeader = try? Edge0PLEGGUFHeader.read(from: directory.appending(component: "ple-fp8.gguf"))
        let arch = ggufString(skeleton.metadata["general.architecture"]) ?? "qwen4exp"
        let embedTensor = skeleton.tensors.first { $0.name == "token_embd.weight" }
        let vocabFromTensor = embedTensor.flatMap { $0.dims.count >= 2 ? $0.dims[1] : nil }
        let vocab = ggufInt(skeleton.metadata["\(arch).vocab_size"]) ?? vocabFromTensor ?? 151_936
        let heads = ggufInt(skeleton.metadata["\(arch).attention.head_count"]) ?? max(1, manifest.hiddenSize / 128)
        let kvHeads = ggufInt(skeleton.metadata["\(arch).attention.head_count_kv"]) ?? max(1, heads / 4)
        let headDim = ggufInt(skeleton.metadata["\(arch).attention.key_length"]) ?? max(1, manifest.hiddenSize / heads)
        let fullInterval = ggufInt(skeleton.metadata["\(arch).full_attention_interval"]) ?? 4
        let layerTypes = (0 ..< manifest.numLayers).map { idx in
            (idx + 1).isMultiple(of: max(1, fullInterval)) ? "full_attention" : "linear_attention"
        }
        var dict: [String: Any] = [
            "model_type": Qwen4ExpModel.latentModelType,
            "vocab_size": vocab,
            "hidden_size": manifest.hiddenSize,
            "intermediate_size": ggufInt(skeleton.metadata["\(arch).feed_forward_length"]) ?? manifest.moeIntermediateSize,
            "num_hidden_layers": manifest.numLayers,
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "layer_types": layerTypes,
            "num_experts": manifest.expertsPerLayer,
            "num_experts_per_token": ggufInt(skeleton.metadata["\(arch).expert_used_count"]) ?? min(10, manifest.expertsPerLayer),
            "moe_intermediate_size": manifest.moeIntermediateSize,
            "shared_expert_intermediate_size": ggufInt(skeleton.metadata["\(arch).expert_shared_feed_forward_length"]) ?? manifest.moeIntermediateSize,
            "latent_size": manifest.latentSize,
            "latent_groups": manifest.numGroups,
            "ple_layer_idx": ggufInt(skeleton.metadata["\(arch).ple_layer_idx"]) ?? min(2, max(0, manifest.numLayers - 1)),
            "ple_embedding_dim": pleHeader?.embedDim ?? ggufInt(skeleton.metadata["\(arch).ple_embedding_dim"]) ?? 160,
            "ple_vocab_size": pleHeader?.totalRows ?? 0,
            "ple_ngram_size": ggufInt(skeleton.metadata["\(arch).ple_ngram_size"]) ?? 3,
        ]
        if let topK = ggufInt(skeleton.metadata["\(arch).expert_used_count"]) {
            dict["num_experts_per_token"] = topK
        }
        return dict
    }

    private static func ggufInt(_ value: GGUFValue?) -> Int? {
        switch value {
        case .uint(let v): Int(exactly: v)
        case .int(let v): Int(exactly: v)
        default: nil
        }
    }

    private static func ggufString(_ value: GGUFValue?) -> String? {
        if case .string(let s) = value { return s }
        return nil
    }
}

private struct Edge0LLMInputProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let messageGenerator: any MessageGenerator

    func prepare(input: UserInput) throws -> LMInput {
        let messages = messageGenerator.generate(from: input)
        do {
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext
            )
            return LMInput(tokens: MLXArray(tokens))
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            let prompt = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            return LMInput(tokens: MLXArray(tokenizer.encode(text: prompt)))
        }
    }
}
