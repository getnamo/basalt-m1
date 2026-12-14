import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class CohereAsrV2Backbone: Module {
    @ModuleInfo(key: "encoder") var encoder: CohereAsrV2Encoder
    @ModuleInfo(key: "decoder") var decoder: CohereAsrV2Decoder

    init(_ configuration: CohereAsrV2Configuration) {
        _encoder.wrappedValue = CohereAsrV2Encoder(configuration.encoder)
        _decoder.wrappedValue = CohereAsrV2Decoder(configuration.decoder, encoderHiddenSize: configuration.encoder.hiddenSize)
    }
}

final class CohereAsrV2Model: Module, LLMModel, SpeechRecognitionModel {
    static let modelType = "cohere_asr_v2"
    static let maxDecodeTokens = 1024

    let configuration: CohereAsrV2Configuration
    @ModuleInfo(key: "model") var model: CohereAsrV2Backbone
    @ModuleInfo(key: "proj_out") var projOut: Linear?

    init(_ configuration: CohereAsrV2Configuration) {
        self.configuration = configuration
        _model.wrappedValue = CohereAsrV2Backbone(configuration)
        _projOut.wrappedValue = configuration.tieWordEmbeddings
            ? nil
            : Linear(configuration.decoder.hiddenSize, configuration.vocabSize, bias: false)
        super.init()
        train(false)
    }

    convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(CohereAsrV2Configuration.self, from: data))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(from: model.decoder(inputs, cross: nil, cache: cache))
    }

    var loraLayers: [Module] { model.decoder.layers }

    func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        model.decoder.layers.map { _ in KVCacheSimple() }
    }

    func logits(from hidden: MLXArray) -> MLXArray {
        projOut.map { $0(hidden) } ?? model.decoder.embedTokens.asLinear(hidden)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let expected = Dictionary(uniqueKeysWithValues: parameters().flattened())
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            if Self.shouldSkipWeight(rawKey, tieWordEmbeddings: configuration.tieWordEmbeddings) { continue }
            let key = Self.remapWeightKey(rawKey)
            var value = rawValue
            let expectsTranspose = rawKey.hasPrefix("encoder.") || (expected[key].map { $0.shape != value.shape } ?? false)
            if expectsTranspose {
                if value.ndim == 4 { value = value.transposed(0, 2, 3, 1) }
                else if value.ndim == 3 { value = value.transposed(0, 2, 1) }
            }
            sanitized[key] = value
        }
        return sanitized
    }

    func encode(_ samples: ArraySlice<Float>, filters: MLXArray, window: MLXArray) -> [CohereAsrV2CrossKV] {
        let mel = CohereAsrV2Audio.logMel(samples, filters: filters, window: window)
        guard mel.dim(0) > 0 else { return [] }
        let encoded = model.encoder(mel.expandedDimensions(axis: 0))
        let cross = model.decoder.crossKeysValues(encoded)
        eval(cross.flatMap { [$0.keys, $0.values] })
        return cross
    }

    func transcribe(
        audio: [Float], tokenizer: any MLXLMCommon.Tokenizer, temperature: Float, language: String?
    ) throws -> String {
        let ranges = CohereAsrV2Audio.chunkRanges(for: audio)
        guard !ranges.isEmpty else { return "" }
        let filters = WhisperAudio.melFilters(count: configuration.encoder.numMelBins, fftSize: CohereAsrV2Audio.nFFT)
        let window = ParakeetAudio.window(length: CohereAsrV2Audio.winLength, fftSize: CohereAsrV2Audio.nFFT)
        let special = CohereAsrV2SpecialTokens(configuration: configuration)
        let prompt = special.prompt(language: language, tokenizer: tokenizer)
        let endOfText = special.endOfText(in: tokenizer)
        var texts: [String] = []
        for range in ranges {
            try Task.checkCancellation()
            let cross = encode(audio[range], filters: filters, window: window)
            guard !cross.isEmpty else { continue }
            let ids = try decode(cross: cross, prompt: prompt, endOfText: endOfText, temperature: temperature)
            let chunk = tokenizer.decode(tokenIds: ids, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
            if !chunk.isEmpty { texts.append(chunk) }
        }
        let separator = ["ja", "zh"].contains(special.resolvedLanguageTag(language)) ? "" : " "
        return texts.joined(separator: separator)
    }

    func decode(cross: [CohereAsrV2CrossKV], prompt: [Int], endOfText: Int, temperature: Float) throws -> [Int] {
        let budget = min(Self.maxDecodeTokens, configuration.decoder.maxPositionEmbeddings - prompt.count)
        guard budget > 0 else { return [] }
        let cache = newCache(parameters: nil)
        let step = { (tokens: MLXArray) in
            self.pick(self.logits(from: self.model.decoder(tokens, cross: cross, cache: cache))[0..., -1, 0...], temperature: temperature)
        }
        var current = step(MLXArray(prompt.map(Int32.init)).reshaped(1, -1))
        var generated: [Int] = []
        while generated.count < budget {
            try Task.checkCancellation()
            let next: MLXArray? = generated.count + 1 < budget ? step(current.reshaped(1, 1)) : nil
            if let next { asyncEval(next) }
            let id = current.item(Int.self)
            guard id != endOfText else { break }
            generated.append(id)
            guard let next else { break }
            current = next
        }
        return generated
    }

    func pick(_ logits: MLXArray, temperature: Float) -> MLXArray {
        let floatLogits = logits.asType(.float32)
        guard temperature > 1e-4, temperature.isFinite else { return argMax(floatLogits, axis: -1) }
        return categorical(floatLogits * (1 / temperature), axis: -1)
    }
}

extension CohereAsrV2Model {
    private static let ignoredPrefixes = [
        "preprocessor.", "aux_ctc.", "word_boundary_head.", "word_timestamp_head.", "alignment_head.",
    ]

    private static let encoderAttnMap = [
        (".self_attn.linear_q.", ".self_attn.q_proj."),
        (".self_attn.linear_k.", ".self_attn.k_proj."),
        (".self_attn.linear_v.", ".self_attn.v_proj."),
        (".self_attn.linear_out.", ".self_attn.o_proj."),
        (".conv.batch_norm.", ".conv.norm."),
    ]

    private static let decoderMap = [
        (".embedding.token_embedding.", ".embed_tokens."),
        (".encoder_bridge.", ".proj."),
        (".final_norm.", ".norm."),
        (".self_norm.", ".input_layernorm."),
        (".self_attention.", ".self_attn."),
        (".cross_norm.", ".post_attention_layernorm."),
        (".cross_attention.", ".encoder_attn."),
        (".ffn_norm.", ".final_layernorm."),
        (".ffn.", ".mlp."),
    ]

    private static func shouldSkipWeight(_ key: String, tieWordEmbeddings: Bool) -> Bool {
        if ignoredPrefixes.contains(where: { key.hasPrefix($0) }) || key.hasSuffix(".num_batches_tracked") { return true }
        if key.hasSuffix(".rotary_emb.inv_freq") { return true }
        return tieWordEmbeddings && key.hasPrefix("proj_out.")
    }

    private static func remapWeightKey(_ rawKey: String) -> String {
        if rawKey.hasPrefix("encoder.") {
            var key = rawKey
                .replacingOccurrences(of: "encoder.pre_encode.conv.", with: "encoder.subsampler.layers.")
                .replacingOccurrences(of: "encoder.pre_encode.out.", with: "encoder.subsampler.linear.")
                .replacingOccurrences(of: "encoder.final_norm.", with: "encoder.out_norm.")
            for (src, dst) in encoderAttnMap { key = key.replacingOccurrences(of: src, with: dst) }
            return "model." + key
        }
        if rawKey.hasPrefix("transf_decoder._decoder.") {
            var key = rawKey.replacingOccurrences(of: "transf_decoder._decoder.", with: "model.decoder.")
            for (src, dst) in decoderMap { key = key.replacingOccurrences(of: src, with: dst) }
            return key
        }
        if rawKey.hasPrefix("model.multi_modal_projector.linear.") {
            return rawKey.replacingOccurrences(of: "model.multi_modal_projector.linear.", with: "model.decoder.proj.")
        }
        return rawKey
    }
}
