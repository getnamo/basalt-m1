import Foundation

public enum HFCoverageSnapshotError: Error, Sendable, Equatable, LocalizedError {
    case encodingFailed(String)
    case decodingFailed(String)
    case ioFailed(path: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .encodingFailed(let reason): "Failed to encode HF coverage snapshot: \(reason)"
        case .decodingFailed(let reason): "Failed to decode HF coverage snapshot: \(reason)"
        case .ioFailed(let path, let reason): "HF coverage snapshot I/O failed at '\(path)': \(reason)"
        }
    }
}

public enum HFSupportedModalities: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case textGeneration = "text-generation"
    case imageTextToText = "image-text-to-text"
    case audioTextToText = "audio-text-to-text"
    case featureExtraction = "feature-extraction"
    case textToSpeech = "text-to-speech"
    case automaticSpeechRecognition = "automatic-speech-recognition"
    case textToVideo = "text-to-video"
    case textToImage = "text-to-image"

    public static var allPipelineTags: [String] { allCases.map(\.rawValue) }

    public var displayName: String {
        switch self {
        case .textGeneration: "Text Generation"
        case .imageTextToText: "Vision-Language"
        case .audioTextToText: "Audio-Text / Duplex"
        case .featureExtraction: "Embeddings / Feature Extraction"
        case .textToSpeech: "Text-to-Speech"
        case .automaticSpeechRecognition: "Speech Recognition"
        case .textToVideo: "Text-to-Video"
        case .textToImage: "Text-to-Image"
        }
    }

    public var defaultBasaltSurface: String {
        switch self {
        case .textGeneration, .imageTextToText: "MLXInferenceEngine"
        case .audioTextToText: "MLXInferenceEngine / DuplexSpeech"
        case .featureExtraction: "EmbeddingService / RerankerModelFactory"
        case .textToSpeech: "SpeechSynthesizerLoader"
        case .automaticSpeechRecognition: "SpeechRecognitionModel"
        case .textToVideo: "PhasedVideoRunnerActor"
        case .textToImage: "ImageSynthesizerLoader"
        }
    }

    public static func classify(
        pipelineTag: String?,
        tags: [String] = [],
        modelType: String? = nil
    ) -> HFSupportedModalities? {
        if let raw = pipelineTag?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty {
            return HFSupportedModalities(rawValue: raw) ?? pipelineAliasMap[raw]
        }
        let lowerTags = Set(tags.map { $0.lowercased() })
        for modality in allCases where lowerTags.contains(modality.rawValue) { return modality }
        if lowerTags.contains("sentence-similarity") { return .featureExtraction }
        return modelType.flatMap(inferFromModelType)
    }
}

extension HFSupportedModalities {
    private static let pipelineAliasMap: [String: HFSupportedModalities] = [
        "sentence-similarity": .featureExtraction, "text-ranking": .featureExtraction,
        "visual-question-answering": .imageTextToText, "image-to-text": .imageTextToText,
        "any-to-any": .audioTextToText, "audio-to-audio": .audioTextToText,
    ]

    private static let modelTypeModalityMap: [String: HFSupportedModalities] = [
        "whisper": .automaticSpeechRecognition, "parakeet_tdt": .automaticSpeechRecognition,
        "nemotron_transcribe": .automaticSpeechRecognition, "cohere_asr_v2": .automaticSpeechRecognition,
        "kokoro_82m": .textToSpeech, "zonos3_mini": .textToSpeech, "f5_tts": .textToSpeech,
        "cosyvoice3": .textToSpeech, "qwen3_tts": .textToSpeech, "chatterbox": .textToSpeech,
        "pocket_tts": .textToSpeech, "soprano_80m": .textToSpeech,
        "lfm3_audio": .audioTextToText, "lfm3-audio": .audioTextToText, "lfm3_omni": .audioTextToText,
        "lfm3-omni": .audioTextToText, "lfm25_audio": .audioTextToText, "moshi": .audioTextToText,
        "moshi_7b": .audioTextToText, "moshiko": .audioTextToText, "moshika": .audioTextToText,
        "personaplex": .audioTextToText, "gigachat_audio_mlx": .audioTextToText, "gigachat3_5_omni": .audioTextToText, "gigachat-3.5-omni": .audioTextToText,
        "magenta_realtime_3": .audioTextToText, "magenta-realtime-3": .audioTextToText,
        "bert": .featureExtraction, "roberta": .featureExtraction, "xlm-roberta": .featureExtraction,
        "distilbert": .featureExtraction, "nomic_bert": .featureExtraction, "dinov3_vit": .featureExtraction,
        "dinov3": .featureExtraction, "siglip2": .featureExtraction, "siglip": .featureExtraction,
        "siglip2_vision_model": .featureExtraction, "siglip_vision_model": .featureExtraction,
        "universal_brain": .featureExtraction, "universal_brain_base": .featureExtraction, "universal-brain-base": .featureExtraction,
        "ltx_2_5_av": .textToVideo, "ltx-2.5": .textToVideo, "ltx_2_5": .textToVideo, "ltx2.5": .textToVideo, "ltx-2.5-av": .textToVideo, "ltx_video": .textToVideo, "ltx2_video": .textToVideo, "kandinsky_cross_dit": .textToVideo, "moe_video_dit": .textToVideo, "wan_video_dit": .textToVideo, "video_dit": .textToVideo, "vidu_s3": .textToVideo, "vidu-s3": .textToVideo, "vidus3pipeline": .textToVideo, "hunyuan_video": .textToVideo, "cogvideox": .textToVideo, "mochi_video": .textToVideo, "sana_video": .textToVideo,
        "flux_klein": .textToImage, "flux3_klein": .textToImage, "flux3transformer": .textToImage, "flux3_image_klein": .textToImage, "flux_3_klein": .textToImage, "kandinsky_image_sr_2": .textToImage, "kandinsky-image-sr-2": .textToImage, "kandinsky_image_sr": .textToImage, "kandinskyimagesrbakedtransformer3dmodel": .textToImage, "s3_dit": .textToImage, "z_image_turbo": .textToImage, "pixel_dit": .textToImage, "linear_sana": .textToImage, "fibo_perceiver": .textToImage, "step1x_reason_edit": .textToImage, "seedvr2": .textToImage, "seedvr2_upscaler": .textToImage, "ideogram_4_6": .textToImage, "ideogram-4.6": .textToImage, "ideogram_4_6_dev": .textToImage, "ideogram46": .textToImage, "ideogram46pipeline": .textToImage, "ideogram46transformer2dmodel": .textToImage,
        "qwen2_vl": .imageTextToText, "qwen2_5_vl": .imageTextToText, "qwen3_vl": .imageTextToText,
        "qwen3_vl_moe": .imageTextToText, "lfm2_vl": .imageTextToText, "lfm2-vl": .imageTextToText,
        "lfm3_vl": .imageTextToText, "lfm3-vl": .imageTextToText, "paddleocr_vl": .imageTextToText,
        "deepseekocr": .imageTextToText, "deepseekocr_2": .imageTextToText, "glm_ocr": .imageTextToText,
        "muse_glimmer": .imageTextToText, "gemma3": .imageTextToText, "gemma4": .imageTextToText,
        "gemma4_unified": .imageTextToText, "paligemma": .imageTextToText, "idefics3": .imageTextToText,
        "smolvlm": .imageTextToText, "fastvlm": .imageTextToText, "llava_qwen2": .imageTextToText,
        "pixtral": .imageTextToText, "mistral3": .imageTextToText,
        "granite_docling": .imageTextToText, "granite-docling": .imageTextToText, "granite_docling_v2": .imageTextToText, "deepseek_vl_v2": .imageTextToText, "deepseek-vl-v2": .imageTextToText, "unlimited_svg": .imageTextToText, "unlimited-svg": .imageTextToText, "mirage": .imageTextToText,
        "sam3_video": .featureExtraction, "sam3": .featureExtraction,
        "sam-3d-body": .featureExtraction, "sam3d_body_dinov3": .featureExtraction, "sam_3d_body": .featureExtraction, "sam3d_body": .featureExtraction,
    ]

    public static func inferFromModelType(_ modelType: String) -> HFSupportedModalities? {
        let lower = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return lower.isEmpty ? nil : modelTypeModalityMap[lower]
    }
}

public enum HFReadinessStatus: Sendable, Codable, Equatable, Hashable {
    case go
    case experimental(flag: String)
    case blocked(reason: String)

    enum CodingKeys: String, CodingKey { case status, flag, reason }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let status = try c.decode(String.self, forKey: .status)
        switch status {
        case "go": self = .go
        case "experimental": self = .experimental(flag: try c.decode(String.self, forKey: .flag))
        case "blocked": self = .blocked(reason: try c.decode(String.self, forKey: .reason))
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .status, in: c, debugDescription: "unknown readiness status '\(status)'"
            )
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .go: try c.encode("go", forKey: .status)
        case .experimental(let flag):
            try c.encode("experimental", forKey: .status)
            try c.encode(flag, forKey: .flag)
        case .blocked(let reason):
            try c.encode("blocked", forKey: .status)
            try c.encode(reason, forKey: .reason)
        }
    }

    public var isActionable: Bool { if case .blocked = self { false } else { true } }
    public var isGo: Bool { if case .go = self { true } else { false } }
    public var experimentalFlag: String? { if case .experimental(let flag) = self { flag } else { nil } }
    public var blockedReason: String? { if case .blocked(let reason) = self { reason } else { nil } }

    public var label: String {
        switch self {
        case .go: "GO"
        case .experimental(let flag): "EXPERIMENTAL(\(flag))"
        case .blocked(let reason): "BLOCKED(\(reason))"
        }
    }
}

public struct HFRepoMetadata: Sendable, Codable, Equatable, Hashable {
    public let pipelineTag: String?
    public let modality: HFSupportedModalities?
    public let modelType: String?
    public let lastModified: String?
    public let sha: String?
    public let tags: [String]

    public init(
        pipelineTag: String? = nil,
        modality: HFSupportedModalities? = nil,
        modelType: String? = nil,
        lastModified: String? = nil,
        sha: String? = nil,
        tags: [String] = []
    ) {
        self.pipelineTag = pipelineTag
        self.modality = modality ?? HFSupportedModalities.classify(
            pipelineTag: pipelineTag, tags: tags, modelType: modelType
        )
        self.modelType = modelType
        self.lastModified = lastModified
        self.sha = sha
        self.tags = tags
    }
}

public struct HFRepoSnapshotEntry: Sendable, Codable, Equatable, Hashable {
    public let id: String
    public let downloads: Int
    public let likes: Int
    public let pipelineTag: String?
    public let modality: HFSupportedModalities?
    public let modelType: String?
    public let lastModified: String?
    public let sha: String?
    public let tags: [String]
    public let readiness: HFReadinessStatus

    enum CodingKeys: String, CodingKey {
        case id, downloads, likes, modality, sha, tags, readiness
        case pipelineTag = "pipeline_tag"
        case modelType = "model_type"
        case lastModified = "last_modified"
    }

    public init(
        id: String,
        downloads: Int = 0,
        likes: Int = 0,
        metadata: HFRepoMetadata = HFRepoMetadata(),
        readiness: HFReadinessStatus = .go
    ) {
        self.id = id
        self.downloads = max(0, downloads)
        self.likes = max(0, likes)
        self.pipelineTag = metadata.pipelineTag
        self.modality = metadata.modality
        self.modelType = metadata.modelType
        self.lastModified = metadata.lastModified
        self.sha = metadata.sha
        self.tags = metadata.tags
        self.readiness = readiness
    }

    public var canonicalTags: [String] { Array(Set(tags.map { $0.lowercased() })).sorted() }

    public func hasMetadataChanged(comparedTo previous: HFRepoSnapshotEntry) -> Bool {
        lastModified != previous.lastModified || sha != previous.sha
            || canonicalTags != previous.canonicalTags
            || pipelineTag != previous.pipelineTag || modelType != previous.modelType
    }

    public func withReadiness(_ newReadiness: HFReadinessStatus) -> HFRepoSnapshotEntry {
        replacing(readiness: newReadiness)
    }

    public func withRefreshedMetrics(downloads newDownloads: Int, likes newLikes: Int) -> HFRepoSnapshotEntry {
        replacing(downloads: newDownloads, likes: newLikes)
    }

    private func replacing(
        downloads newDownloads: Int? = nil,
        likes newLikes: Int? = nil,
        readiness newReadiness: HFReadinessStatus? = nil
    ) -> HFRepoSnapshotEntry {
        HFRepoSnapshotEntry(
            id: id,
            downloads: newDownloads ?? downloads,
            likes: newLikes ?? likes,
            metadata: HFRepoMetadata(
                pipelineTag: pipelineTag, modality: modality, modelType: modelType,
                lastModified: lastModified, sha: sha, tags: tags
            ),
            readiness: newReadiness ?? readiness
        )
    }
}

public struct HFModalityCoverageSummary: Sendable, Codable, Equatable {
    public let modality: HFSupportedModalities
    public let totalRepos: Int
    public let goRepos: Int
    public let experimentalRepos: Int
    public let blockedRepos: Int
    public let totalDownloads: Int
    public let actionableDownloads: Int

    public var actionableRepos: Int { goRepos + experimentalRepos }
    public var actionablePercent: Double { totalRepos > 0 ? Double(actionableRepos) / Double(totalRepos) * 100.0 : 0 }
    public var weightedDownloadCoveragePercent: Double {
        totalDownloads > 0 ? Double(actionableDownloads) / Double(totalDownloads) * 100.0 : 0
    }
}

public struct HFCoverageSnapshot: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let author: String
    public let generatedAt: String
    public let entries: [HFRepoSnapshotEntry]

    enum CodingKeys: String, CodingKey {
        case author, entries
        case schemaVersion = "schema_version"
        case generatedAt = "generated_at"
    }

    public init(
        schemaVersion: Int = currentSchemaVersion,
        author: String,
        generatedAt: String = Date.now.ISO8601Format(),
        entries: [HFRepoSnapshotEntry]
    ) {
        self.schemaVersion = schemaVersion
        self.author = author
        self.generatedAt = generatedAt
        let deduped = Dictionary(entries.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        self.entries = deduped.values.sorted { $0.id < $1.id }
    }

    public func entryIndex() -> [String: HFRepoSnapshotEntry] {
        Dictionary(entries.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
    }

    public func topEntries(limit: Int = 20) -> [HFRepoSnapshotEntry] {
        Array(entries.sorted { $0.downloads != $1.downloads ? $0.downloads > $1.downloads : $0.id < $1.id }.prefix(max(0, limit)))
    }

    public func modalitySummaries() -> [HFModalityCoverageSummary] {
        HFSupportedModalities.allCases.map { modality in
            let matching = entries.filter { $0.modality == modality }
            return HFModalityCoverageSummary(
                modality: modality,
                totalRepos: matching.count,
                goRepos: matching.filter { $0.readiness.isGo }.count,
                experimentalRepos: matching.filter { $0.readiness.experimentalFlag != nil }.count,
                blockedRepos: matching.filter { $0.readiness.blockedReason != nil }.count,
                totalDownloads: matching.reduce(0) { $0 + $1.downloads },
                actionableDownloads: matching.filter { $0.readiness.isActionable }.reduce(0) { $0 + $1.downloads }
            )
        }
    }

    public func encodeJSON(prettyPrinted: Bool = true) throws(HFCoverageSnapshotError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        do { return try encoder.encode(self) } catch { throw .encodingFailed(error.localizedDescription) }
    }

    public static func decodeJSON(_ data: Data) throws(HFCoverageSnapshotError) -> HFCoverageSnapshot {
        do {
            let decoded = try JSONDecoder().decode(HFCoverageSnapshot.self, from: data)
            return HFCoverageSnapshot(
                schemaVersion: decoded.schemaVersion, author: decoded.author,
                generatedAt: decoded.generatedAt, entries: decoded.entries
            )
        } catch { throw .decodingFailed(error.localizedDescription) }
    }

    public func save(to url: URL) throws(HFCoverageSnapshotError) {
        let data = try encodeJSON(prettyPrinted: true)
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url, options: [.atomic])
        } catch { throw .ioFailed(path: url.path, reason: error.localizedDescription) }
    }

    public static func load(from url: URL) throws(HFCoverageSnapshotError) -> HFCoverageSnapshot {
        let data: Data
        do { data = try Data(contentsOf: url) } catch { throw .ioFailed(path: url.path, reason: error.localizedDescription) }
        return try decodeJSON(data)
    }
}

public struct HFIncrementalDiff: Sendable, Codable, Equatable {
    public let added: [HFRepoSnapshotEntry]
    public let modified: [HFRepoSnapshotEntry]
    public let unchanged: [HFRepoSnapshotEntry]
    public let removed: [HFRepoSnapshotEntry]

    public var reposNeedingEvaluation: [HFRepoSnapshotEntry] { (added + modified).sorted { $0.id < $1.id } }
    public var isEmpty: Bool { added.isEmpty && modified.isEmpty && removed.isEmpty }

    public static func compute(previous: HFCoverageSnapshot?, current: [HFRepoSnapshotEntry]) -> HFIncrementalDiff {
        let prevMap = previous?.entryIndex() ?? [:]
        let currMap = Dictionary(current.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        var added: [HFRepoSnapshotEntry] = [], modified: [HFRepoSnapshotEntry] = [], unchanged: [HFRepoSnapshotEntry] = []
        for id in currMap.keys.sorted() {
            guard let entry = currMap[id] else { continue }
            if let prior = prevMap[id] {
                if entry.hasMetadataChanged(comparedTo: prior) { modified.append(entry) } else { unchanged.append(entry) }
            } else {
                added.append(entry)
            }
        }
        let removed = prevMap.keys.sorted().compactMap { currMap[$0] == nil ? prevMap[$0] : nil }
        return HFIncrementalDiff(added: added, modified: modified, unchanged: unchanged, removed: removed)
    }

    public func mergedEntries(
        preservingCachedReadinessFrom previous: HFCoverageSnapshot?,
        reevaluated: [String: HFRepoSnapshotEntry] = [:]
    ) -> [HFRepoSnapshotEntry] {
        let prevMap = previous?.entryIndex() ?? [:]
        var merged: [HFRepoSnapshotEntry] = []
        merged.reserveCapacity(added.count + modified.count + unchanged.count)
        for entry in added + modified { merged.append(reevaluated[entry.id] ?? entry) }
        for entry in unchanged {
            let preserved = prevMap[entry.id]?.withRefreshedMetrics(downloads: entry.downloads, likes: entry.likes)
            merged.append(preserved ?? entry)
        }
        return merged.sorted { $0.id < $1.id }
    }
}

public enum HFReadinessClassifier {
    public static let knownGoTypes: Set<String> = [
        "llama", "mistral", "mixtral", "mistral3", "phi", "phi3", "phimoe", "gemma", "gemma2", "gemma3", "gemma3_text",
        "gemma3n", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text", "gemma4_moe", "cellgemma", "cellgemma_e4b", "qwen2", "qwen2_vl", "qwen2_5_vl",
        "qwen3", "qwen3_moe", "qwen3_next", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen3_5_text",
        "qwen3_5_moe_text", "qwen3_6", "qwen3.6", "qwen3_6_text", "qwen3.6_text", "qwen3_6_moe", "qwen3.6_moe",
        "qwen3_6_moe_text", "qwen3.6_moe_text", "qwen3_8", "qwen3.8", "qwen3_8_text", "qwen3.8_text", "qwen3_8_moe",
        "qwen3.8_moe", "qwen3_8_moe_text", "qwen3.8_moe_text", "qwen4", "qwen4_text", "qwen4_moe",
        "qwen4_moe_text", "qwen4_exp", "qwen4_exp_latent", "qwen4_edge", "deepseek", "deepseek_v2", "deepseek-v2",
        "deepseek_v3", "deepseek-v3", "deepseek_v4", "deepseek-v4", "deepseek_v41", "deepseek-v4.1", "gigachat4", "gigachat-4", "gigachat_4", "gigachat3_5_omni", "gigachat-3.5-omni", "gigachat3_5", "glm4", "glm4_moe", "glm4_moe_lite", "glm_ocr", "lfm2", "lfm2_moe", "lfm2_vl",
        "lumine2", "lumine_2", "lumine2_en",
        "lfm2-vl", "lfm3", "lfm-3", "lfm3_moe", "lfm-3-moe", "lfm3_vl", "lfm3-vl", "lfm3_audio", "lfm3-audio",
        "lfm3_omni", "lfm3-omni", "mimo", "mimo_v2_flash", "mimo-v2-flash", "minimax", "minimax_m1", "minimax-m1",
        "minimax_m2", "minimax-m2", "falcon_h1", "falcon-h1", "bitnet", "bitnet_b1_58", "bitnet-b1.58", "smollm3",
        "ernie4_5", "baichuan_m1", "exaone4", "gpt_oss", "ergo", "olmoe", "olmo2", "olmo3", "bailing_moe", "bailing_hybrid",
        "nemotron_h", "nemotron_lightning", "nemotron-lightning", "jamba", "mamba2", "mamba3", "mamba_3", "mamba-3",
        "gdn2", "gated_deltanet_2", "gated-deltanet-2", "rwkv7", "xlstm", "retnet", "flint", "ouro", "huginn_raven",
        "iquestpltcoder", "inkling2", "inkling2_loop", "ricursive", "rcr", "ripple", "muse_glimmer", "muse_glimmer_text",
        "muse-glimmer", "raon1_nano", "raon1_mini", "alice_ai", "alice-ai", "moshi", "moshi_7b", "moshiko", "moshika",
        "personaplex", "paddleocr_vl", "deepseekocr", "deepseekocr_2", "prism_hadamard_qwen35", "granite",
        "granitemoehybrid", "helium", "internlm2", "cohere", "starcoder2", "minicpm", "minicpm5_moe", "minicpm5-moe",
        "minicpm5", "flung", "flung_8b", "flung-8b", "photon", "granite_docling", "granite-docling",
        "granite_docling_v2", "deepseek_vl_v2", "deepseek-vl-v2", "unlimited_svg", "unlimited-svg", "nanbeige",
        "openelm", "acereason", "apertus", "afmoe", "nanochat", "lille-130m", "hunyuan", "hunyuan_mt", "hunyuan-mt",
        "hunyuan_v1_dense", "hy_v3", "paligemma", "idefics3", "smolvlm", "fastvlm", "llava_qwen2", "pixtral", "ttt",
        "titans", "titans_mac", "titans_mag", "titans_mal", "lact", "lact_swiglu", "mhc", "hyper_connection", "ihc",
        "bert", "roberta", "xlm-roberta", "distilbert", "nomic_bert", "dinov3_vit", "dinov3", "siglip2", "siglip",
        "siglip2_vision_model", "siglip_vision_model", "whisper", "parakeet_tdt", "nemotron_transcribe", "cohere_asr_v2", "kokoro_82m",
        "zonos3_mini", "f5_tts", "cosyvoice3", "mirage", "theta", "sam3_video", "sam3", "sam-3d-body", "sam3d_body_dinov3", "sam_3d_body", "sam3d_body", "universal_brain", "universal_brain_base", "universal-brain-base", "flux3_klein", "flux3transformer", "flux3_image_klein", "flux_3_klein", "kandinsky_image_sr_2", "kandinsky-image-sr-2", "kandinsky_image_sr", "kandinskyimagesrbakedtransformer3dmodel", "magenta_realtime_3", "magenta-realtime-3",
    ]

    public static let experimentalFlagByModelType: [String: String] = [
        "llada": "--experimental-dllm", "nemotron_labs_diffusion": "--experimental-dllm",
        "video_dit": "--experimental-video-studio", "wan_video_dit": "--experimental-video-studio",
        "ltx2_video": "--experimental-video-studio", "ltx_2_5_av": "--experimental-video-studio", "ltx-2.5": "--experimental-video-studio", "ltx_2_5": "--experimental-video-studio", "ltx2.5": "--experimental-video-studio", "ltx-2.5-av": "--experimental-video-studio", "ltx_video": "--experimental-video-studio",
        "kandinsky_cross_dit": "--experimental-video-studio", "moe_video_dit": "--experimental-video-studio",
        "hunyuan_video": "--experimental-video-studio", "cogvideox": "--experimental-video-studio",
        "mochi_video": "--experimental-video-studio", "sana_video": "--experimental-video-studio",
        "flux_klein": "--experimental-image-dit", "s3_dit": "--experimental-image-dit",
        "z_image_turbo": "--experimental-image-dit", "pixel_dit": "--experimental-image-dit",
        "linear_sana": "--experimental-image-dit", "fibo_perceiver": "--experimental-image-dit",
        "step1x_reason_edit": "--experimental-image-dit", "seedvr2": "--experimental-image-dit",
        "seedvr2_upscaler": "--experimental-image-dit", "ideogram_4_6": "--experimental-image-dit", "ideogram-4.6": "--experimental-image-dit", "ideogram_4_6_dev": "--experimental-image-dit", "ideogram46": "--experimental-image-dit", "ideogram46pipeline": "--experimental-image-dit", "ideogram46transformer2dmodel": "--experimental-image-dit", "qwen3_tts": "--experimental-tts-scaffold",
        "chatterbox": "--experimental-tts-scaffold", "pocket_tts": "--experimental-tts-scaffold",
        "soprano_80m": "--experimental-tts-scaffold", "lfm25_audio": "--experimental-duplex-audio",
        "ace_step": "--experimental-music-dit", "ace_step_1_5": "--experimental-music-dit",
    ]

    public static let brokenCheckpoints: [String: String] = [
        "mlx-community/gemma-4-26b-a4b-it-4bit": "broken community 4-bit quant produces gibberish output; use google/gemma-4-26B-A4B-it-qat-4bit",
        "mlx-community/qwen3.6-27b-4bit": "broken 4-bit quant produces gibberish output; use PV-MACaQ pack",
    ]

    private static let modalityIDMarkers: [HFSupportedModalities: [String]] = [
        .textToImage: ["flux", "z-image", "sana", "iris-3b", "hidream", "seedvr2", "fibo", "step1x", "bonsai-image", "ideogram", "kandinsky-imagesr", "kandinsky_image_sr"],
        .textToSpeech: ["kokoro", "zonos3", "f5-tts", "cosyvoice3", "cosyvoice-3", "qwen3-tts", "chatterbox", "pocket-tts", "soprano"],
        .automaticSpeechRecognition: ["whisper", "parakeet", "nemotron", "cohere-transcribe"],
        .featureExtraction: ["bge", "minilm", "nomic", "qwen3-embed", "qwen3-rerank", "jina-rerank", "siglip", "dinov3", "universal-brain"],
        .audioTextToText: ["lfm3-audio", "lfm3-omni", "lfm2.5-audio", "moshi", "moshiko", "moshika", "personaplex", "gigachat-audio", "magenta-realtime-3", "magenta-realtime", "mrt3"],
    ]

    public static func checkpointBlocker(for entry: HFRepoSnapshotEntry) -> String? {
        let lowerID = entry.id.lowercased()
        if let reason = brokenCheckpoints[lowerID] { return reason }
        let lowerTags = Set(entry.tags.map { $0.lowercased() })
        if lowerTags.contains("npz"), !lowerTags.contains("safetensors") {
            return "legacy .npz archive; basalt requires safetensors"
        }
        if lowerID == "state-spaces/mamba3-mimo-187m", entry.modelType == nil {
            return "upstream ships pytorch_model.bin without model_type; requires local safetensors pack"
        }
        let lowerType = entry.modelType?.lowercased() ?? ""
        if ["cosyvoice", "cosyvoice1", "cosyvoice_v1", "cosyvoice2", "cosyvoice_v2"].contains(lowerType) {
            return "legacy CosyVoice v1/v2 checkpoint unsupported; use Fun-CosyVoice3"
        }
        if ["zonos", "zonos_v0_1", "zonos2", "zonos_v2"].contains(lowerType) {
            return "legacy Zonos v0.1/v2 checkpoint unsupported; use Zyphra/ZONOS3-Mini-hf"
        }
        if ViduS3Scope.isViduS3(identifier: entry.id, configJSON: entry.modelType.map { ["model_type": $0] }) { return ViduS3Scope.unsupportedReason(identifier: entry.id) }
        return nil
    }

    public static func isSupportedFamily(entry: HFRepoSnapshotEntry, loadableModelTypes: Set<String> = []) -> Bool {
        if ViduS3Scope.isViduS3(identifier: entry.id, configJSON: entry.modelType.map { ["model_type": $0] }) { return false }
        let lowerType = entry.modelType?.lowercased() ?? ""
        if !lowerType.isEmpty {
            let normalizedLoadable = Set(loadableModelTypes.map { $0.lowercased() })
            if normalizedLoadable.contains(lowerType) || knownGoTypes.contains(lowerType) || experimentalFlagByModelType[lowerType] != nil {
                return true
            }
        }
        guard let modality = entry.modality else { return false }
        if modality == .textToVideo { return true }
        let lowerID = entry.id.lowercased()
        return modalityIDMarkers[modality]?.contains(where: { lowerID.contains($0) }) ?? false
    }

    public static func classify(entry: HFRepoSnapshotEntry, loadableModelTypes: Set<String> = []) -> HFReadinessStatus {
        if let blocker = checkpointBlocker(for: entry) { return .blocked(reason: blocker) }
        let lowerType = entry.modelType?.lowercased() ?? ""
        if let flag = experimentalFlagByModelType[lowerType] { return .experimental(flag: flag) }
        if !lowerType.isEmpty {
            let normalizedLoadable = Set(loadableModelTypes.map { $0.lowercased() })
            if normalizedLoadable.contains(lowerType) || knownGoTypes.contains(lowerType) { return .go }
            return .blocked(reason: "unsupported model_type '\(entry.modelType ?? lowerType)'")
        }
        return classifyByModalityFallback(entry)
    }

    private static func classifyByModalityFallback(_ entry: HFRepoSnapshotEntry) -> HFReadinessStatus {
        guard let modality = entry.modality else { return .blocked(reason: "missing model_type and unrecognized pipeline") }
        let lowerID = entry.id.lowercased()
        if modality == .textToVideo { return .experimental(flag: "--experimental-video-studio") }
        let matches = modalityIDMarkers[modality]?.contains(where: { lowerID.contains($0) }) ?? false
        guard matches else { return .blocked(reason: "missing model_type for \(modality.rawValue)") }
        switch modality {
        case .textToImage: return .experimental(flag: "--experimental-image-dit")
        case .textToSpeech:
            let realTTS = ["kokoro", "zonos3", "f5-tts", "cosyvoice3", "cosyvoice-3"].contains { lowerID.contains($0) }
            return realTTS ? .go : .experimental(flag: "--experimental-tts-scaffold")
        case .audioTextToText:
            return lowerID.contains("lfm2.5-audio") ? .experimental(flag: "--experimental-duplex-audio") : .go
        case .automaticSpeechRecognition, .featureExtraction: return .go
        case .textGeneration, .imageTextToText, .textToVideo:
            return .blocked(reason: "missing model_type for \(modality.rawValue)")
        }
    }
}

public struct Top20CoverageAudit: Sendable, Codable, Equatable {
    public struct Item: Sendable, Codable, Equatable {
        public let rank: Int
        public let repoID: String
        public let modality: HFSupportedModalities?
        public let modelType: String?
        public let downloads: Int
        public let isSupportedFamily: Bool
        public let hasCheckpointBlocker: Bool
        public let readiness: HFReadinessStatus
        public let recommendedAction: String
    }

    public let limit: Int
    public let items: [Item]
    public let goCount: Int
    public let experimentalCount: Int
    public let blockedCount: Int
    public let unactionedSupportedNoGoIDs: [String]
    public let actionableCoveragePercent: Double
    public let goCoveragePercent: Double
    public let weightedActionableDownloadPercent: Double

    public var passesSupportedNoGoInvariant: Bool { unactionedSupportedNoGoIDs.isEmpty }

    public static func audit(
        entries: [HFRepoSnapshotEntry],
        loadableModelTypes: Set<String> = [],
        limit: Int = 20
    ) -> Top20CoverageAudit {
        let ranked = entries.sorted { $0.downloads != $1.downloads ? $0.downloads > $1.downloads : $0.id < $1.id }
            .prefix(max(0, limit))
        var items: [Item] = [], unactioned: [String] = []
        var counts = (go: 0, exp: 0, blk: 0, totalDl: 0, actDl: 0)
        for (idx, entry) in ranked.enumerated() {
            let supported = HFReadinessClassifier.isSupportedFamily(entry: entry, loadableModelTypes: loadableModelTypes)
            let hasBlocker = HFReadinessClassifier.checkpointBlocker(for: entry) != nil
            if supported, !hasBlocker, !entry.readiness.isActionable { unactioned.append(entry.id) }
            if entry.readiness.isGo { counts.go += 1 }
            else if entry.readiness.experimentalFlag != nil { counts.exp += 1 }
            else { counts.blk += 1 }
            counts.totalDl += entry.downloads
            if entry.readiness.isActionable { counts.actDl += entry.downloads }
            items.append(Item(
                rank: idx + 1, repoID: entry.id, modality: entry.modality, modelType: entry.modelType,
                downloads: entry.downloads, isSupportedFamily: supported, hasCheckpointBlocker: hasBlocker,
                readiness: entry.readiness, recommendedAction: actionLabel(entry.readiness, isSupported: supported)
            ))
        }
        let denom = Double(max(1, items.count))
        return Top20CoverageAudit(
            limit: limit, items: items, goCount: counts.go, experimentalCount: counts.exp, blockedCount: counts.blk,
            unactionedSupportedNoGoIDs: unactioned,
            actionableCoveragePercent: items.isEmpty ? 0 : Double(counts.go + counts.exp) / denom * 100.0,
            goCoveragePercent: items.isEmpty ? 0 : Double(counts.go) / denom * 100.0,
            weightedActionableDownloadPercent: counts.totalDl > 0 ? Double(counts.actDl) / Double(counts.totalDl) * 100.0 : 0
        )
    }

    public static func remediateSupportedNoGos(_ entries: [HFRepoSnapshotEntry], loadableModelTypes: Set<String> = []) -> [HFRepoSnapshotEntry] {
        entries.map { $0.withReadiness(HFReadinessClassifier.classify(entry: $0, loadableModelTypes: loadableModelTypes)) }
    }

    private static func actionLabel(_ readiness: HFReadinessStatus, isSupported: Bool) -> String {
        switch readiness {
        case .go: "GO (production ready)"
        case .experimental(let flag): "GO behind \(flag)"
        case .blocked(let reason): isSupported ? "REMEDIATE NO-GO: \(reason)" : "BLOCKED: \(reason)"
        }
    }
}
