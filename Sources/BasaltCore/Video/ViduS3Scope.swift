import Foundation

public enum ViduS3Variant: String, Sendable, Codable, Equatable, CaseIterable {
    case avatarPro = "avatar-pro"
    case avatarMini = "avatar-mini"
    case editingPro = "editing-pro"
    case editingMini = "editing-mini"
}

public struct ViduS3BackboneConfig: Sendable, Codable, Equatable {
    public var hiddenSize: Int
    public var videoChannels: Int
    public var numAttentionHeads: Int
    public var numLayers: Int
    public var ffnHiddenSize: Int
    public var gemmBackend: String
    public var task: String
    public var textDim: Int
    public var captionLength: Int
    public var dacChannels: Int?
    public var ropeInterpolateFactor: Double?
    public var speechChannels: Int?
    public var referenceEmbeddings: Int?
    public var numExperts: Int?
    public var expertHiddenSize: Int?
    public var topK: Int?
    public var conditionFFNHiddenSize: Int?

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case videoChannels = "video_channels"
        case numAttentionHeads = "num_attention_heads"
        case numLayers = "num_layers"
        case ffnHiddenSize = "ffn_hidden_size"
        case gemmBackend = "gemm_backend"
        case task
        case textDim = "text_dim"
        case captionLength = "caption_length"
        case dacChannels = "dac_channels"
        case ropeInterpolateFactor = "rope_interpolate_factor"
        case speechChannels = "speech_channels"
        case referenceEmbeddings = "reference_embeddings"
        case numExperts = "num_experts"
        case expertHiddenSize = "expert_hidden_size"
        case topK = "top_k"
        case conditionFFNHiddenSize = "condition_ffn_hidden_size"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4_096
        self.videoChannels = try c.decodeIfPresent(Int.self, forKey: .videoChannels) ?? 48
        self.numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 32
        self.numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers) ?? 24
        self.ffnHiddenSize = try c.decodeIfPresent(Int.self, forKey: .ffnHiddenSize) ?? 10_880
        self.gemmBackend = try c.decodeIfPresent(String.self, forKey: .gemmBackend) ?? "bf16"
        self.task = try c.decodeIfPresent(String.self, forKey: .task) ?? "avatar"
        self.textDim = try c.decodeIfPresent(Int.self, forKey: .textDim) ?? 3_584
        self.captionLength = try c.decodeIfPresent(Int.self, forKey: .captionLength) ?? 4_096
        self.dacChannels = try c.decodeIfPresent(Int.self, forKey: .dacChannels)
        self.ropeInterpolateFactor = try c.decodeIfPresent(Double.self, forKey: .ropeInterpolateFactor)
        self.speechChannels = try c.decodeIfPresent(Int.self, forKey: .speechChannels)
        self.referenceEmbeddings = try c.decodeIfPresent(Int.self, forKey: .referenceEmbeddings)
        self.numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts)
        self.expertHiddenSize = try c.decodeIfPresent(Int.self, forKey: .expertHiddenSize)
        self.topK = try c.decodeIfPresent(Int.self, forKey: .topK)
        self.conditionFFNHiddenSize = try c.decodeIfPresent(Int.self, forKey: .conditionFFNHiddenSize)
    }

    public var isMoEPro: Bool { (numExperts ?? 0) > 0 }
}

public enum ViduS3Scope {
    public static let modelType = "vidu_s3"
    public static let supportedAliases: Set<String> = [
        "vidu_s3",
        "vidu-s3",
        "vidus3",
        "vidus3pipeline",
        "vidus3avatartask",
        "vidus3editingtask",
    ]
    public static let externalDependencies: [String] = [
        "google/t5gemma-9b-9b-prefixlm-it",
        "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
        "facebook/wav2vec2-base-960h",
        "audio_vae(dac_vae)",
        "lightvae",
    ]

    public static func isViduS3(identifier: String, configJSON: [String: Any]? = nil) -> Bool {
        let modelType = (configJSON?["model_type"] as? String)?.lowercased() ?? ""
        let cls = (configJSON?["_class_name"] as? String)?.lowercased() ?? ""
        let lib = (configJSON?["_library"] as? String)?.lowercased() ?? ""
        let combined = "\(identifier.lowercased()) \(modelType) \(cls) \(lib)"
        return supportedAliases.contains(where: { combined.contains($0) })
    }

    public static func unsupportedReason(identifier: String) -> String {
        let deps = externalDependencies.joined(separator: ", ")
        return "Vidu-S3 ('\(identifier)') is scoped metadata-only (#1254) and cannot execute native MLX inference yet: requires \(deps) and custom dual-stream/256-expert vidu_blocks runtime"
    }

    public static func detectVariant(identifier: String, configJSON: [String: Any]? = nil) -> ViduS3Variant {
        let task = (configJSON?["task"] as? String)?.lowercased() ?? ""
        let lower = identifier.lowercased()
        let isEditing = task == "editing" || lower.contains("editing")
        let isPro = lower.contains("pro") || ((configJSON?["num_experts"] as? Int) ?? 0) > 0
        switch (isEditing, isPro) {
        case (true, true): return .editingPro
        case (true, false): return .editingMini
        case (false, true): return .avatarPro
        case (false, false): return .avatarMini
        }
    }

    public static func parseBackboneConfig(in directory: URL) throws(BasaltError) -> ViduS3BackboneConfig? {
        let candidates = [
            directory.appending(component: "config.json"),
            directory.appending(path: "avatar-mini/backbone/bf16/config.json"),
            directory.appending(path: "avatar-mini/backbone/quantized/config.json"),
            directory.appending(path: "avatar-pro/backbone/bf16/config.json"),
            directory.appending(path: "editing-mini/backbone/bf16/config.json"),
            directory.appending(path: "editing-pro/backbone/bf16/config.json"),
        ]
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            guard let data = try? Data(contentsOf: url) else {
                throw .modelConfigurationInvalid(path: url.path, reason: "unable to read Vidu-S3 config.json")
            }
            guard let decoded = try? JSONDecoder().decode(ViduS3BackboneConfig.self, from: data) else {
                throw .modelConfigurationInvalid(path: url.path, reason: "malformed Vidu-S3 backbone config.json")
            }
            return decoded
        }
        return nil
    }
}
