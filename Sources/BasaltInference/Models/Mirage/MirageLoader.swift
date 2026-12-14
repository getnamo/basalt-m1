import BasaltCore
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

struct MirageByteTokenizer: MLXLMCommon.Tokenizer {
    let vocabSize: Int
    let bosId: Int
    let eosId: Int
    let padId: Int

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let cap = max(1, vocabSize)
        let encoded = text.utf8.map { Int($0) % cap }
        guard addSpecialTokens, (0 ..< cap).contains(bosId) else { return encoded }
        return [bosId] + encoded
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let specials: Set<Int> = skipSpecialTokens ? [padId, eosId, bosId] : []
        let bytes = tokenIds.compactMap { id -> UInt8? in
            guard id >= 0, id < max(1, vocabSize), !specials.contains(id) else { return nil }
            return UInt8(id & 0xFF)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        if token == bosToken { return bosId }
        if token == eosToken { return eosId }
        if token == unknownToken { return padId }
        return nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard id >= 0, id < max(1, vocabSize) else { return nil }
        if id == bosId { return bosToken }
        if id == eosId { return eosToken }
        if id == padId { return unknownToken }
        return String(decoding: [UInt8(id & 0xFF)], as: UTF8.self)
    }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { "<pad>" }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let text = messages.compactMap { $0["content"] as? String }.joined(separator: "\n")
        return encode(text: text, addSpecialTokens: true)
    }
}

struct MirageInputProcessor: UserInputProcessor {
    static let imageNetMean: [Float] = [0.485, 0.456, 0.406]
    static let imageNetStd: [Float] = [0.229, 0.224, 0.225]
    static let supportedLanguages: [String] = ["en", "de", "fr", "es", "it", "nl", "pl"]

    let tokenizer: any MLXLMCommon.Tokenizer
    let canvas: Int
    let bosId: Int

    func prepare(input: UserInput) async throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let promptText = messages.compactMap { $0["content"] as? String }.joined(separator: "\n")
        if let firstImage = input.images.first {
            let processed = MediaProcessing.apply(try firstImage.asCIImage(), processing: input.processing)
            let (pixels, frame) = try Self.letterboxCanvas(processed, canvas: canvas)
            let tokenIds = imagePromptTokens(promptText: promptText, messages: messages, input: input)
            return LMInput(
                text: .init(tokens: MLXArray(tokenIds.map(Int32.init))),
                image: .init(pixels: pixels, frames: [frame])
            )
        }
        let tokenIds = try textPromptTokens(messages: messages, input: input)
        return LMInput(tokens: MLXArray(tokenIds.map(Int32.init)))
    }

    static func letterboxCanvas(_ image: CIImage, canvas: Int) throws(BasaltError) -> (pixels: MLXArray, frame: THW) {
        let extent = image.extent.integral
        let width = max(1.0, Double(extent.width))
        let height = max(1.0, Double(extent.height))
        let scale = min(Double(canvas) / width, Double(canvas) / height)
        let newWidth = max(1, min(canvas, Int((width * scale).rounded())))
        let newHeight = max(1, min(canvas, Int((height * scale).rounded())))
        let rgb = try ImageCanvas.rgb(image, width: newWidth, height: newHeight).asType(.float32) / Float(255)
        let normalized = (rgb - MLXArray(imageNetMean)) / MLXArray(imageNetStd)
        let padBottom = canvas - newHeight
        let padRight = canvas - newWidth
        let filled: MLXArray
        if padBottom > 0 || padRight > 0 {
            filled = padded(
                normalized,
                widths: [IntOrPair((0, padBottom)), IntOrPair((0, padRight)), IntOrPair(0)]
            )
        } else {
            filled = normalized
        }
        return (filled.expandedDimensions(axis: 0), THW(1, newHeight, newWidth))
    }

    static func languageCode(from prompt: String, additionalContext: [String: any Sendable]?) -> String {
        if let requested = additionalContext?["language"] as? String {
            let lowered = requested.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if supportedLanguages.contains(lowered) { return lowered }
        }
        for code in supportedLanguages where prompt.contains("<|\(code)|>") {
            return code
        }
        return "en"
    }

    private func imagePromptTokens(
        promptText: String,
        messages: [[String: any Sendable]],
        input: UserInput
    ) -> [Int] {
        let lang = Self.languageCode(from: promptText, additionalContext: input.additionalContext)
        if let langId = tokenizer.convertTokenToId("<|\(lang)|>") {
            return [bosId, langId]
        }
        let fallback = (try? textPromptTokens(messages: messages, input: input)) ?? [bosId]
        return fallback.isEmpty ? [bosId] : fallback
    }

    private func textPromptTokens(messages: [[String: any Sendable]], input: UserInput) throws -> [Int] {
        let tokens: [Int]
        do {
            tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            let prompt = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            tokens = tokenizer.encode(text: prompt, addSpecialTokens: true)
        }
        return tokens.isEmpty ? [bosId] : tokens
    }
}

package enum MirageLoader {
    private static let supportedTypes = Set(MirageConfiguration.supportedModelTypes.map { $0.lowercased() })

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard let rootCfg = ModelCache.config(at: directory),
              let rawType = rootCfg["model_type"] as? String,
              supportedTypes.contains(rawType.lowercased()) else {
            return nil
        }
        let cfgURL = directory.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        let config = try JSONDecoder.json5().decode(MirageConfiguration.self, from: data).validated()
        let model = MirageModel(config)
        let shards = safetensorsFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for mirage")
        }
        let quantized = try installQuantizationIfPresent(in: directory, model: model, shards: shards)
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays = try MLX.loadArrays(url: shard.resolvingSymlinksInPath())
            for (k, v) in arrays { merged[k] = v }
        }
        let sanitized = model.sanitize(weights: merged)
        try model.update(
            parameters: ModuleParameters.unflattened(sanitized),
            verify: quantized ? .noUnusedKeys : .all
        )
        eval(model)
        let tokenizer = try await resolveTokenizer(in: directory, config: config, vocabSize: model.vocabularySize)
        let processor = MirageInputProcessor(
            tokenizer: tokenizer,
            canvas: config.architecture.canvas,
            bosId: config.architecture.bos
        )
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: processor,
            tokenizer: tokenizer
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

    private static func resolveTokenizer(
        in directory: URL,
        config: MirageConfiguration,
        vocabSize: Int
    ) async throws -> any MLXLMCommon.Tokenizer {
        let tokenizerURL = directory.appending(component: "tokenizer.json")
        if FileManager.default.fileExists(atPath: tokenizerURL.path) {
            return try await DefaultTokenizerLoader().load(from: directory)
        }
        if let cactURL = cactFile(in: directory) {
            return try MirageCactTokenizer.loadFromCact(at: cactURL, vocabSize: vocabSize)
        }
        return MirageByteTokenizer(
            vocabSize: vocabSize,
            bosId: config.architecture.bos,
            eosId: config.architecture.eos,
            padId: config.architecture.pad
        )
    }

    static func cactFile(in directory: URL) -> URL? {
        let preferred = directory.appending(component: "mirage.cact")
        if FileManager.default.fileExists(atPath: preferred.path) {
            return preferred
        }
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        guard let first = names.filter({ $0.hasSuffix(".cact") && !$0.hasPrefix(".") }).sorted().first else {
            return nil
        }
        return directory.appending(component: first)
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: MirageModel,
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
