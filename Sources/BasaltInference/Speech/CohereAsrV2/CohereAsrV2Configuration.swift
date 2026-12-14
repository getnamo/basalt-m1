import Foundation
import MLXLMCommon

struct CohereAsrV2RoPEParameters: Decodable, Sendable {
    let ropeType: String?
    let ropeTheta: Float?

    enum CodingKeys: String, CodingKey {
        case ropeType = "rope_type"
        case ropeTheta = "rope_theta"
    }
}

struct CohereAsrV2Configuration: Decodable, Sendable {
    typealias RoPEParameters = CohereAsrV2RoPEParameters

    let modelType: String
    let vocabSize: Int
    let tieWordEmbeddings: Bool
    let padTokenId: Int
    let bosTokenId: Int
    let eosTokenId: Int
    let decoderStartTokenId: Int
    let encoder: Encoder
    let decoder: Decoder
    let alignmentHead: AlignmentHead?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case padTokenId = "pad_token_id"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
        case decoderStartTokenId = "decoder_start_token_id"
        case encoder = "encoder_config"
        case decoder = "decoder_config"
        case alignmentHead = "alignment_head_config"
    }

    init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        encoder = try c.decode(Encoder.self, forKey: .encoder)
        let dec = try c.decode(Decoder.self, forKey: .decoder)
        self.decoder = dec
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? CohereAsrV2Model.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? dec.vocabSize
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId) ?? 2
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId) ?? 4
        eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId) ?? 3
        decoderStartTokenId = try c.decodeIfPresent(Int.self, forKey: .decoderStartTokenId) ?? 13_764
        alignmentHead = try c.decodeIfPresent(AlignmentHead.self, forKey: .alignmentHead)
        guard isValid else {
            throw DecodingError.dataCorruptedError(
                forKey: .encoder, in: c,
                debugDescription: "cohere_asr_v2 requires positive encoder/decoder dimensions, even head dims, odd conv kernel, and power-of-two subsampling factor")
        }
    }

    var isValid: Bool {
        vocabSize > 0
            && vocabSize == decoder.vocabSize
            && (decoder.encoderHiddenSize ?? encoder.hiddenSize) == encoder.hiddenSize
            && encoder.isValid
            && decoder.isValid
    }
}

extension CohereAsrV2Configuration {
    struct Encoder: Decodable, Sendable {
        let hiddenSize: Int
        let numHiddenLayers: Int
        let numAttentionHeads: Int
        let headDim: Int
        let intermediateSize: Int
        let attentionBias: Bool
        let attentionOutputBias: Bool
        let mlpBias: Bool
        let rmsNormEps: Float
        let ropeTheta: Float
        let convolutionBias: Bool
        let convKernelSize: Int
        let subsamplingFactor: Int
        let subsamplingConvChannels: Int
        let subsamplingConvKernelSize: Int
        let subsamplingConvStride: Int
        let numMelBins: Int
        let feedForwardResidualScale: Float

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case headDim = "head_dim"
            case intermediateSize = "intermediate_size"
            case attentionBias = "attention_bias"
            case attentionOutputBias = "attention_output_bias"
            case mlpBias = "mlp_bias"
            case rmsNormEps = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
            case convolutionBias = "convolution_bias"
            case convKernelSize = "conv_kernel_size"
            case subsamplingFactor = "subsampling_factor"
            case subsamplingConvChannels = "subsampling_conv_channels"
            case subsamplingConvKernelSize = "subsampling_conv_kernel_size"
            case subsamplingConvStride = "subsampling_conv_stride"
            case numMelBins = "num_mel_bins"
            case feedForwardResidualScale = "feed_forward_residual_scale"
        }

        init(from decoder: any Swift.Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
            numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
            numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
            headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hiddenSize / max(1, numAttentionHeads))
            intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
            attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            attentionOutputBias = try c.decodeIfPresent(Bool.self, forKey: .attentionOutputBias) ?? true
            mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? true
            rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
            let rope = try c.decodeIfPresent(RoPEParameters.self, forKey: .ropeParameters)
            let fallbackTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ropeTheta = rope?.ropeTheta ?? fallbackTheta ?? 10_000.0
            convolutionBias = try c.decodeIfPresent(Bool.self, forKey: .convolutionBias) ?? true
            convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 9
            subsamplingFactor = try c.decodeIfPresent(Int.self, forKey: .subsamplingFactor) ?? 8
            subsamplingConvChannels = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvChannels) ?? 256
            subsamplingConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvKernelSize) ?? 3
            subsamplingConvStride = try c.decodeIfPresent(Int.self, forKey: .subsamplingConvStride) ?? 2
            numMelBins = try c.decodeIfPresent(Int.self, forKey: .numMelBins) ?? 128
            feedForwardResidualScale = try c.decodeIfPresent(Float.self, forKey: .feedForwardResidualScale) ?? 0.5
        }

        var subsamplingStages: Int { subsamplingFactor.trailingZeroBitCount }

        var isValid: Bool {
            let positives = [
                hiddenSize, numHiddenLayers, numAttentionHeads, headDim, intermediateSize,
                convKernelSize, subsamplingConvChannels, subsamplingConvKernelSize, subsamplingConvStride, numMelBins,
            ]
            return positives.allSatisfy { $0 > 0 }
                && hiddenSize % numAttentionHeads == 0
                && headDim % 2 == 0
                && convKernelSize % 2 == 1
                && subsamplingFactor >= 2
                && subsamplingFactor.nonzeroBitCount == 1
        }
    }
}

extension CohereAsrV2Configuration {
    struct Decoder: Decodable, Sendable {
        let vocabSize: Int
        let hiddenSize: Int
        let numHiddenLayers: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int
        let headDim: Int
        let intermediateSize: Int
        let rmsNormEps: Float
        let ropeTheta: Float
        let attentionBias: Bool
        let mlpBias: Bool
        let maxPositionEmbeddings: Int
        let encoderHiddenSize: Int?

        enum CodingKeys: String, CodingKey {
            case vocabSize = "vocab_size"
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case intermediateSize = "intermediate_size"
            case rmsNormEps = "rms_norm_eps"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
            case attentionBias = "attention_bias"
            case mlpBias = "mlp_bias"
            case maxPositionEmbeddings = "max_position_embeddings"
            case encoderHiddenSize = "encoder_hidden_size"
        }

        init(from decoder: any Swift.Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            vocabSize = try c.decode(Int.self, forKey: .vocabSize)
            hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
            numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
            numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
            numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
            headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hiddenSize / max(1, numAttentionHeads))
            intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
            rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
            let rope = try c.decodeIfPresent(RoPEParameters.self, forKey: .ropeParameters)
            let fallbackTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
            ropeTheta = rope?.ropeTheta ?? fallbackTheta ?? 10_000.0
            attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
            maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 4096
            encoderHiddenSize = try c.decodeIfPresent(Int.self, forKey: .encoderHiddenSize)
        }

        var isValid: Bool {
            let positives = [vocabSize, hiddenSize, numHiddenLayers, numAttentionHeads, numKeyValueHeads, headDim, intermediateSize, maxPositionEmbeddings]
            return positives.allSatisfy { $0 > 0 }
                && numAttentionHeads % numKeyValueHeads == 0
                && headDim % 2 == 0
        }
    }

    struct AlignmentHead: Decodable, Sendable {
        let wordTimestampLayer: Int?
        let vocabSize: Int?
        let wordBoundaryLayer: Int?
        let hiddenSize: Int?
        let kernelSize: Int?
        let wordBoundaryDilations: [Int]?

        enum CodingKeys: String, CodingKey {
            case wordTimestampLayer = "word_timestamp_layer"
            case vocabSize = "vocab_size"
            case wordBoundaryLayer = "word_boundary_layer"
            case hiddenSize = "hidden_size"
            case kernelSize = "kernel_size"
            case wordBoundaryDilations = "word_boundary_dilations"
        }
    }
}

struct CohereAsrV2SpecialTokens: Sendable {
    static let supportedLanguages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]

    let configuration: CohereAsrV2Configuration

    func prompt(language: String?, transcriptMode: String = "verbatim", tokenizer: any MLXLMCommon.Tokenizer) -> [Int] {
        let start = clamped(configuration.decoderStartTokenId)
        let langTag = resolvedLanguageTag(language)
        let mode = transcriptMode == "clean" ? "clean" : "verbatim"
        let slots: [(String, Int)] = [
            ("<|startofcontext|>", 7),
            ("<|startoftranscript|>", configuration.bosTokenId),
            ("<|pnc|>", 5),
            ("<|\(mode)|>", mode == "clean" ? 222 : 221),
            ("<|\(langTag)|>", 21),
        ]
        return [start] + slots.map { token, fallback in
            id(of: token, in: tokenizer) ?? clamped(fallback)
        }
    }

    func endOfText(in tokenizer: any MLXLMCommon.Tokenizer) -> Int {
        id(of: "<|endoftext|>", in: tokenizer) ?? clamped(configuration.eosTokenId)
    }

    func resolvedLanguageTag(_ language: String?) -> String {
        guard let raw = language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty, raw != "auto" else {
            return "unklang"
        }
        let primary = raw.split(separator: "-").first.map(String.init) ?? raw
        return Self.supportedLanguages.contains(primary) ? primary : "unklang"
    }

    private func id(of token: String, in tokenizer: any MLXLMCommon.Tokenizer) -> Int? {
        guard let id = tokenizer.convertTokenToId(token), tokenizer.convertIdToToken(id) == token else { return nil }
        return id
    }

    private func clamped(_ tokenId: Int) -> Int {
        min(max(tokenId, 0), configuration.vocabSize - 1)
    }
}
