import Foundation
import MLXLMCommon
import BasaltCore

struct SigLIP2TextConfiguration: Decodable, Sendable, Equatable {
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let maxPositionEmbeddings: Int
    let hiddenAct: String
    let layerNormEps: Float
    let projectionSize: Int?
    let padTokenId: Int?
    let eosTokenId: Int?

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case projectionSize = "projection_size"
        case padTokenId = "pad_token_id"
        case eosTokenId = "eos_token_id"
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 32_000
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3_072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 64
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu_pytorch_tanh"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        projectionSize = try c.decodeIfPresent(Int.self, forKey: .projectionSize)
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId)
        if try !c.contains(.eosTokenId) || c.decodeNil(forKey: .eosTokenId) {
            eosTokenId = nil
        } else if let singleEOS = try? c.decode(Int.self, forKey: .eosTokenId) {
            eosTokenId = singleEOS
        } else {
            eosTokenId = try c.decode([Int].self, forKey: .eosTokenId).first
        }
    }

    var effectiveProjectionSize: Int { projectionSize ?? hiddenSize }

    var activation: VisionActivation {
        (try? VisionActivation.parse(hiddenAct, path: "", field: "text_config.hidden_act")) ?? .geluPytorchTanh
    }

    func validate(path: String) throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text vocab_size, hidden_size, intermediate_size, num_hidden_layers and num_attention_heads must be positive")
        }
        guard maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text max_position_embeddings must be positive")
        }
        guard hiddenSize % numAttentionHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text hidden_size (\(hiddenSize)) must be divisible by num_attention_heads (\(numAttentionHeads))")
        }
        guard layerNormEps.isFinite, layerNormEps > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text layer_norm_eps must be positive and finite")
        }
        if let projectionSize, projectionSize <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text projection_size must be positive")
        }
        if let padTokenId, !(0 ..< vocabSize).contains(padTokenId) {
            throw .modelConfigurationInvalid(path: path, reason: "SigLIP text pad_token_id (\(padTokenId)) must be inside 0 ..< \(vocabSize)")
        }
        _ = try VisionActivation.parse(hiddenAct, path: path, field: "text_config.hidden_act")
    }
}

struct SigLIPTextRuntimeConfig: Sendable, Equatable {
    let maxPositionEmbeddings: Int
    let vocabSize: Int
    let padTokenId: Int
    let useAttentionMask: Bool

    static func resolve(
        textConfig: SigLIP2TextConfiguration,
        kind: VisionEmbeddingModelKind,
        tokenizer: (any MLXLMCommon.Tokenizer)?,
        tokenizerConfigObject: [String: Any]?
    ) -> SigLIPTextRuntimeConfig {
        let vocab = textConfig.vocabSize
        let padName = Self.tokenString(tokenizerConfigObject?["pad_token"])
        let eosName = Self.tokenString(tokenizerConfigObject?["eos_token"])
        let candidates: [Int?] = [
            padName.flatMap { Self.exactTokenId($0, tokenizer: tokenizer) },
            textConfig.padTokenId,
            Self.exactTokenId("<pad>", tokenizer: tokenizer),
            Self.exactTokenId("</s>", tokenizer: tokenizer),
            kind == .siglip ? min(1, max(0, vocab - 1)) : 0,
        ]
        let padId = candidates.compactMap { $0 }.first { (0 ..< vocab).contains($0) } ?? 0
        let eosId = eosName.flatMap { Self.exactTokenId($0, tokenizer: tokenizer) }
            ?? textConfig.eosTokenId.flatMap { (0 ..< vocab).contains($0) ? $0 : nil }
            ?? tokenizer?.eosToken.flatMap { Self.exactTokenId($0, tokenizer: tokenizer) }
        let inputNames = tokenizerConfigObject?["model_input_names"] as? [String]
        let requestsMask = inputNames?.contains("attention_mask") ?? false
        let stickyEOS = eosId != nil && eosId == padId
        return SigLIPTextRuntimeConfig(
            maxPositionEmbeddings: textConfig.maxPositionEmbeddings,
            vocabSize: vocab,
            padTokenId: padId,
            useAttentionMask: requestsMask && !stickyEOS)
    }

    private static func exactTokenId(_ token: String, tokenizer: (any MLXLMCommon.Tokenizer)?) -> Int? {
        guard let tokenizer, let id = tokenizer.convertTokenToId(token) else { return nil }
        if let unk = tokenizer.unknownToken, token != unk, tokenizer.convertTokenToId(unk) == id {
            return nil
        }
        return id
    }

    static func loadTokenizerConfigObject(in directory: URL) -> [String: Any]? {
        let url = directory.appending(path: "tokenizer_config.json")
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }

    private static func tokenString(_ raw: Any?) -> String? {
        if let text = raw as? String { return text }
        if let dict = raw as? [String: Any] { return dict["content"] as? String }
        return nil
    }
}

struct SigLIP2Configuration: Sendable, Equatable {
    let kind: VisionEmbeddingModelKind
    let vision: SigLIP2VisionConfiguration
    let text: SigLIP2TextConfiguration?

    private struct RawRoot: Decodable {
        let modelType: String?
        let visionConfig: SigLIP2VisionConfiguration?
        let textConfig: SigLIP2TextConfiguration?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case visionConfig = "vision_config"
            case textConfig = "text_config"
        }
    }

    static func decode(from data: Data, path: String, kind: VisionEmbeddingModelKind) throws(BasaltError) -> SigLIP2Configuration {
        let root: RawRoot
        do {
            root = try JSONDecoder.json5().decode(RawRoot.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid SigLIP config.json: \(error.localizedDescription)")
        }
        let rawVision: SigLIP2VisionConfiguration
        if let nested = root.visionConfig {
            rawVision = nested
        } else if !kind.isDualEncoder {
            do {
                rawVision = try JSONDecoder.json5().decode(SigLIP2VisionConfiguration.self, from: data)
            } catch {
                throw .modelConfigurationInvalid(path: path, reason: "invalid SigLIP vision config: \(error.localizedDescription)")
            }
        } else {
            throw .modelConfigurationInvalid(path: path, reason: "\(kind.rawValue) config.json requires 'vision_config'")
        }
        let vision = rawVision.resolvingDefaults(for: kind)
        try vision.validate(path: path)
        if kind.isDualEncoder {
            guard let text = root.textConfig else {
                throw .modelConfigurationInvalid(path: path, reason: "\(kind.rawValue) config.json requires 'text_config'")
            }
            try text.validate(path: path)
            guard vision.hiddenSize == text.effectiveProjectionSize else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "SigLIP vision hidden_size (\(vision.hiddenSize)) does not match text projection dimension (\(text.effectiveProjectionSize))")
            }
            return SigLIP2Configuration(kind: kind, vision: vision, text: text)
        }
        return SigLIP2Configuration(kind: kind, vision: vision, text: nil)
    }
}
