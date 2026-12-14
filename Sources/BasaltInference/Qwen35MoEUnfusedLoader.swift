import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package enum Qwen35MoEUnfusedLoader {
    static let expertProjections: Set<String> = ["gate_proj", "up_proj", "down_proj"]
    static let expertSuffixes: Set<String> = ["weight", "scales", "biases", "bias", "global_scale"]
    static let supportedModelTypes: Set<String> = [
        "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_6_moe", "qwen3.6_moe", "qwen3_6_moe_text", "qwen3_8_moe", "qwen3.8_moe", "qwen3_8_moe_text", "qwen3.8_moe_text",
    ]
    static let textMoECandidateTypes: Set<String> = [
        "qwen3_5_text", "qwen3_6_text", "qwen3.6_text", "qwen3_8_text", "qwen3.8_text",
    ]

    package struct UnfusedExpertKey: Sendable, Equatable {
        package let prefix: String
        package let expertIndex: Int
        package let projection: String
        package let suffix: String

        package static func parse(_ key: String) -> UnfusedExpertKey? {
            let parts = key.split(separator: ".", omittingEmptySubsequences: false)
            let count = parts.count
            guard count >= 5, parts[count - 4] == "experts" else { return nil }
            let suffix = String(parts[count - 1])
            let projection = String(parts[count - 2])
            guard expertSuffixes.contains(suffix),
                  expertProjections.contains(projection),
                  let index = Int(parts[count - 3]), index >= 0 else {
                return nil
            }
            let prefix = parts[0 ..< (count - 4)].joined(separator: ".")
            guard !prefix.isEmpty else { return nil }
            return UnfusedExpertKey(prefix: prefix, expertIndex: index, projection: projection, suffix: suffix)
        }
    }

    private struct GroupKey: Hashable, Comparable {
        let prefix: String
        let projection: String
        let suffix: String

        static func < (lhs: GroupKey, rhs: GroupKey) -> Bool {
            (lhs.prefix, lhs.projection, lhs.suffix) < (rhs.prefix, rhs.projection, rhs.suffix)
        }
    }

    package static func candidateUnfusedPrefixes(for switchPath: String) -> (prefixes: [String], projection: String)? {
        guard let marker = switchPath.range(of: ".switch_mlp.") else { return nil }
        let stem = String(switchPath[..<marker.lowerBound])
        let projection = String(switchPath[marker.upperBound...])
        guard expertProjections.contains(projection), !stem.isEmpty else { return nil }
        return (LayerPathCandidates.candidates(for: stem), projection)
    }

    package static func stackUnfusedExperts(in weights: inout [String: MLXArray], numExperts: Int? = nil) {
        var groups: [GroupKey: [Int: String]] = [:]
        for key in weights.keys {
            guard let parsed = UnfusedExpertKey.parse(key) else { continue }
            let group = GroupKey(prefix: parsed.prefix, projection: parsed.projection, suffix: parsed.suffix)
            groups[group, default: [:]][parsed.expertIndex] = key
        }
        for group in groups.keys.sorted() {
            guard let members = groups[group] else { continue }
            let count = numExperts ?? (members.keys.max().map { $0 + 1 } ?? 0)
            guard count > 0, (0 ..< count).allSatisfy({ members[$0] != nil }) else { continue }
            var slices: [MLXArray] = []
            slices.reserveCapacity(count)
            for idx in 0 ..< count {
                guard let key = members[idx], let tensor = weights.removeValue(forKey: key) else { return }
                if group.suffix == "global_scale", tensor.ndim == 1, tensor.dim(0) == 1 {
                    slices.append(tensor.reshaped([]))
                } else {
                    slices.append(tensor)
                }
            }
            weights["\(group.prefix).switch_mlp.\(group.projection).\(group.suffix)"] = MLX.stacked(slices, axis: 0)
        }
    }

    package static func isUnsanitizedVLMQwen35Tensor(key: String, shape: [Int]) -> Bool {
        key.hasPrefix("model.language_model.")
            || key.hasPrefix("model.layers.")
            || key.hasPrefix("model.visual.")
            || key.hasPrefix("lm_head.")
            || key.hasSuffix(".experts.gate_up_proj")
            || key.hasSuffix(".experts.down_proj")
            || (key.contains("conv1d.weight") && shape.last != 1)
            || (key.contains("patch_embed.proj.weight") && shape.count == 5 && shape[1] == 3 && shape.last != 3)
    }

    package static func sanitizeForModel(
        _ model: any LanguageModel,
        weights rawWeights: [String: MLXArray],
        metadata: [String: String]
    ) -> [String: MLXArray] {
        var weights = rawWeights
        stackUnfusedExperts(in: &weights)
        if model is Qwen35TextModel {
            weights = normalizeTextModelWeights(weights)
            return model.sanitize(weights: weights, metadata: metadata)
        }
        if model is MLXVLM.Qwen35, metadata["format"]?.lowercased() == "mlx" {
            let needsRemap = weights.contains { isUnsanitizedVLMQwen35Tensor(key: $0.key, shape: $0.value.shape) }
            if needsRemap {
                return model.sanitize(weights: weights)
            }
        }
        return model.sanitize(weights: weights, metadata: metadata)
    }

    private static func normalizeTextModelWeights(_ rawWeights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(rawWeights.count)
        for (rawKey, value) in rawWeights {
            if rawKey.hasPrefix("vision_tower") || rawKey.hasPrefix("model.visual") { continue }
            var key = rawKey
            if key.hasPrefix("model.language_model.") {
                key = "model." + key.dropFirst("model.language_model.".count)
            } else if key.hasPrefix("language_model.") {
                key = String(key.dropFirst("language_model.".count))
            }
            out[key] = value
        }
        for key in Array(out.keys) where key.hasSuffix(".experts.gate_up_proj") {
            guard let gateUp = out.removeValue(forKey: key) else { continue }
            let prefix = String(key.dropLast(".experts.gate_up_proj".count))
            let mid = gateUp.dim(-2) / 2
            out["\(prefix).switch_mlp.gate_proj.weight"] = gateUp[.ellipsis, ..<mid, 0...]
            out["\(prefix).switch_mlp.up_proj.weight"] = gateUp[.ellipsis, mid..., 0...]
            if let down = out.removeValue(forKey: "\(prefix).experts.down_proj") {
                out["\(prefix).switch_mlp.down_proj.weight"] = down
            }
        }
        return out
    }
}

extension Qwen35MoEUnfusedLoader {
    package static func isQwen35MoEConfig(_ json: [String: Any]) -> Bool {
        let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
        if supportedModelTypes.contains(modelType) { return true }
        let textConfig = (json["text_config"] as? [String: Any]) ?? json
        let textType = (textConfig["model_type"] as? String)?.lowercased() ?? ""
        if supportedModelTypes.contains(textType) { return true }
        let numExperts = textConfig["num_experts"] as? Int ?? 0
        return (textMoECandidateTypes.contains(modelType) || textMoECandidateTypes.contains(textType)) && numExperts > 0
    }

    package static func hasUnfusedExperts(in directory: URL) -> Bool {
        guard let urls = try? ExpertStreamingLoader.shardURLs(in: directory), !urls.isEmpty else { return false }
        let fm = FileManager.default
        for url in urls {
            let resolved = url.resolvingSymlinksInPath()
            let size = (try? fm.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else { continue }
            if header.tensors.keys.contains(where: { UnfusedExpertKey.parse($0) != nil }) {
                return true
            }
        }
        return false
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        let configURL = directory.appending(component: "config.json")
        guard let configData = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              isQwen35MoEConfig(json),
              hasUnfusedExperts(in: directory) else {
            return nil
        }
        await MLXInferenceEngine.registerAliases()
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        let model = try await createModel(modelType: base.modelType, configData: configData, directory: directory)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        return try await loadSanitizedContainer(
            from: directory,
            configDirectory: directory,
            model: model,
            base: base,
            quantization: base.perLayerQuantization,
            tokenizerLoader: tokenizerLoader)
    }

    package static func loadSanitizedContainer(
        from weightDirectory: URL,
        configDirectory: URL,
        model: any LanguageModel,
        base: BaseConfiguration,
        quantization: BaseConfiguration.PerLayerQuantization?,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer {
        let shards = try ExpertStreamingLoader.shardURLs(in: weightDirectory)
        guard !shards.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(path: weightDirectory.path, reason: "no safetensors shards found")
        }
        let tokenizer = try await tokenizerLoader.load(from: configDirectory)
        try loadSanitizedWeights(shards: shards, model: model, quantization: quantization)
        let modelConfig = buildModelConfiguration(directory: configDirectory, base: base, model: model)
        let processor = try await buildProcessor(
            directory: configDirectory, model: model, configuration: modelConfig, tokenizer: tokenizer)
        let context = ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
        return ModelContainer(context: context)
    }

    private static func createModel(
        modelType: String,
        configData: Data,
        directory: URL
    ) async throws -> any LanguageModel {
        let hasVisionProcessor = processorConfigURL(in: directory) != nil
        if hasVisionProcessor, await VLMTypeRegistry.shared.contains(modelType) {
            return try await VLMTypeRegistry.shared.createModel(configuration: configData, modelType: modelType)
        }
        if await LLMTypeRegistry.shared.contains(modelType) {
            return try await LLMTypeRegistry.shared.createModel(configuration: configData, modelType: modelType)
        }
        if await VLMTypeRegistry.shared.contains(modelType) {
            return try await VLMTypeRegistry.shared.createModel(configuration: configData, modelType: modelType)
        }
        throw BasaltError.inferenceError("qwen3_5_moe unfused loader: unsupported model_type '\(modelType)'")
    }

    private static func loadSanitizedWeights(
        shards: [URL],
        model: any LanguageModel,
        quantization: BaseConfiguration.PerLayerQuantization?
    ) throws {
        var raw: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in shards {
            let (arrays, meta) = try loadArraysAndMetadata(url: shard)
            raw.merge(arrays) { _, new in new }
            if metadata.isEmpty { metadata = meta }
        }
        let weights = sanitizeForModel(model, weights: raw, metadata: metadata)
        if let quantization {
            try validateGlobalScaleModes(model: model, weights: weights, quantization: quantization)
            ModelDeepCheck.quantizeLikeLoader(model, weights: weights, quantization: quantization)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        try model.prepare()
        eval(model)
    }

    private static func validateGlobalScaleModes(
        model: any LanguageModel,
        weights: [String: MLXArray],
        quantization: BaseConfiguration.PerLayerQuantization
    ) throws {
        for (path, module) in model.leafModules().flattened() where !(module is Quantized) {
            guard weights["\(path).scales"] != nil,
                  weights["\(path).global_scale"] != nil,
                  let spec = quantization.resolvedQuantization(layer: path),
                  spec.mode != .nvfp4 else { continue }
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "global_scale on '\(path)' is only supported for nvfp4 mode, got '\(spec.mode.rawValue)'")
        }
    }
}

extension Qwen35MoEUnfusedLoader {
    fileprivate static func buildModelConfiguration(
        directory: URL,
        base: BaseConfiguration,
        model: any LanguageModel
    ) -> ModelConfiguration {
        var eos = base.effectiveEOSTokenIds
        var stopStrings: Set<String> = []
        let genURL = directory.appending(component: "generation_config.json")
        if let data = try? Data(contentsOf: genURL),
           let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
            if let single = json["eos_token_id"] as? Int {
                eos = [single]
            } else if let list = json["eos_token_id"] as? [Int] {
                eos = Set(list)
            }
            if let stops = json["stop_strings"] as? [String] {
                stopStrings.formUnion(stops)
            }
        }
        return ModelConfiguration(
            directory: directory,
            stopStrings: stopStrings,
            eosTokenIds: eos,
            toolCallFormat: model.toolCallFormat,
            reasoningConfig: model.reasoningConfig)
    }

    fileprivate static func processorConfigURL(in directory: URL) -> URL? {
        for name in ["preprocessor_config.json", "processor_config.json"] {
            let url = directory.appending(component: name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    package static func buildProcessor(
        directory: URL,
        model: any LanguageModel,
        configuration: ModelConfiguration,
        tokenizer: any Tokenizer
    ) async throws -> any UserInputProcessor {
        guard model is any VLMModel else {
            let generator: any MessageGenerator = (model as? LLMModel)?.messageGenerator(tokenizer: tokenizer)
                ?? DefaultMessageGenerator()
            return UnfusedLLMInputProcessor(tokenizer: tokenizer, messageGenerator: generator)
        }
        let resolved = try resolveVLMProcessorConfiguration(directory: directory, model: model)
        return try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: resolved.data, processorType: resolved.processorType, tokenizer: tokenizer)
    }

    private static func resolveVLMProcessorConfiguration(
        directory: URL,
        model: any LanguageModel
    ) throws -> VLMProcessorConfiguration {
        let configData = try? Data(contentsOf: directory.appending(component: "config.json"))
        let modelType = configData
            .flatMap { try? JSONDecoder.json5().decode(BaseConfiguration.self, from: $0).modelType } ?? ""
        let context = VLMProcessorLoadingContext(
            modelId: directory.lastPathComponent, modelType: modelType, configurationData: configData ?? Data())
        guard let url = processorConfigURL(in: directory) else {
            if let fallback = try Qwen3VariantProcessorLoadingResolver().fallbackProcessorConfiguration(for: context)
                ?? Qwen35ProcessorLoadingResolver().fallbackProcessorConfiguration(for: context) {
                return fallback
            }
            throw BasaltError.modelConfigurationInvalid(
                path: directory.path,
                reason: "VLM model requires processor_config.json or preprocessor_config.json")
        }
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: url.path, reason: "invalid processor JSON object")
        }
        let declared = (json["processor_class"] as? String) ?? declaredProcessorClass(in: directory)
        let imageType = json["image_processor_type"] as? String
        let candidate = declared ?? imageType
        let resolverType = try Qwen3VariantProcessorLoadingResolver().processorType(
            for: context, declaredProcessorType: candidate)
        let processorType = resolverType
            ?? ((model is MLXVLM.Qwen35 || imageType?.hasPrefix("Qwen2VLImageProcessor") == true)
                ? "Qwen3VLProcessor" : candidate)
        guard let processorType, !processorType.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: url.path,
                reason: "VLM processor configuration is missing processor_class")
        }
        return VLMProcessorConfiguration(data: data, processorType: processorType)
    }

    private static func declaredProcessorClass(in directory: URL) -> String? {
        let url = directory.appending(component: "processor_config.json")
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return json["processor_class"] as? String
    }
}

private struct UnfusedLLMInputProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let messageGenerator: any MessageGenerator

    func prepare(input: UserInput) throws -> LMInput {
        let messages = messageGenerator.generate(from: input)
        do {
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
            return LMInput(tokens: MLXArray(tokens))
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            let prompt = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            return LMInput(tokens: MLXArray(tokenizer.encode(text: prompt)))
        }
    }
}
