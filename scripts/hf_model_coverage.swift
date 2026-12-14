#!/usr/bin/env swift
import Foundation

enum ScriptModality: String, Codable, CaseIterable {
    case textGeneration = "text-generation"
    case imageTextToText = "image-text-to-text"
    case audioTextToText = "audio-text-to-text"
    case featureExtraction = "feature-extraction"
    case textToSpeech = "text-to-speech"
    case automaticSpeechRecognition = "automatic-speech-recognition"
    case textToVideo = "text-to-video"
    case textToImage = "text-to-image"
    case imageToImage = "image-to-image"
    case imageSegmentation = "image-segmentation"
    case textToAudio = "text-to-audio"

    static let aliases: [String: ScriptModality] = [
        "sentence-similarity": .featureExtraction, "text-ranking": .featureExtraction,
        "image-feature-extraction": .featureExtraction,
        "visual-question-answering": .imageTextToText, "image-to-text": .imageTextToText,
        "document-question-answering": .imageTextToText, "video-text-to-text": .imageTextToText,
        "any-to-any": .audioTextToText, "image-to-video": .textToVideo,
        "mask-generation": .imageSegmentation, "object-detection": .imageSegmentation,
        "audio-to-audio": .textToAudio, "music-generation": .textToAudio,
    ]

    static func classify(pipelineTag: String?, tags: [String], modelType: String? = nil) -> ScriptModality? {
        if let raw = pipelineTag?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty {
            return ScriptModality(rawValue: raw) ?? aliases[raw]
        }
        let lowerTags = Set(tags.map { $0.lowercased() })
        if let fromTag = allCases.first(where: { lowerTags.contains($0.rawValue) }) { return fromTag }
        if let aliasKey = aliases.keys.first(where: { lowerTags.contains($0) }) { return aliases[aliasKey] }
        guard let lowerType = modelType?.lowercased(), !lowerType.isEmpty else { return nil }
        return modelTypeFallbacks[lowerType]
    }

    private static let modelTypeFallbacks: [String: ScriptModality] = [
        "whisper": .automaticSpeechRecognition, "parakeet_tdt": .automaticSpeechRecognition,
        "nemotron_transcribe": .automaticSpeechRecognition, "cohere_asr_v2": .automaticSpeechRecognition,
        "kokoro_82m": .textToSpeech, "zonos3_mini": .textToSpeech, "f5_tts": .textToSpeech, "cosyvoice3": .textToSpeech,
        "qwen3_tts": .textToSpeech, "chatterbox": .textToSpeech, "pocket_tts": .textToSpeech, "soprano_80m": .textToSpeech,
        "lfm3_audio": .audioTextToText, "lfm3_omni": .audioTextToText, "lfm25_audio": .audioTextToText, "moshi": .audioTextToText,
        "bert": .featureExtraction, "roberta": .featureExtraction, "dinov3_vit": .featureExtraction, "siglip2": .featureExtraction,
        "universal_brain": .featureExtraction, "universal_brain_base": .featureExtraction,
        "ltx_2_5_av": .textToVideo, "kandinsky_cross_dit": .textToVideo, "moe_video_dit": .textToVideo, "wan_video_dit": .textToVideo,
        "flux_klein": .textToImage, "flux3_klein": .textToImage, "s3_dit": .textToImage, "z_image_turbo": .textToImage,
        "ideogram_4_6": .textToImage, "ideogram_4_6_dev": .textToImage,
        "kandinsky_image_sr_2": .imageToImage, "seedvr2": .imageToImage, "seedvr2_upscaler": .imageToImage, "step1x_reason_edit": .imageToImage,
        "sam3": .imageSegmentation, "sam3_video": .imageSegmentation, "sam-3d-body": .imageSegmentation, "sam3d_body_dinov3": .imageSegmentation,
        "magenta_realtime_3": .textToAudio, "magenta-realtime-3": .textToAudio, "ace_step": .textToAudio, "ace_step_1_5": .textToAudio,
        "mirage": .imageTextToText, "theta": .textGeneration, "ergo": .textGeneration, "qwen4": .textGeneration, "qwen4_moe": .textGeneration,
    ]
}

enum ScriptReadiness: Codable, Equatable {
    case go
    case experimental(flag: String)
    case blocked(reason: String)

    enum CodingKeys: String, CodingKey { case status, flag, reason }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try c.decode(String.self, forKey: .status) {
        case "go": self = .go
        case "experimental": self = .experimental(flag: try c.decode(String.self, forKey: .flag))
        case "blocked": self = .blocked(reason: try c.decode(String.self, forKey: .reason))
        case let other: throw DecodingError.dataCorruptedError(forKey: .status, in: c, debugDescription: other)
        }
    }

    func encode(to encoder: any Encoder) throws {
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

    var isActionable: Bool { if case .blocked = self { false } else { true } }
    var isGo: Bool { if case .go = self { true } else { false } }
    var label: String {
        switch self {
        case .go: "GO"
        case .experimental(let flag): "EXPERIMENTAL(\(flag))"
        case .blocked(let reason): "BLOCKED(\(reason))"
        }
    }
}

struct ScriptSnapshotEntry: Codable, Equatable {
    let id: String
    let downloads: Int
    let likes: Int
    let pipelineTag: String?
    let modality: ScriptModality?
    let modelType: String?
    let lastModified: String?
    let sha: String?
    let tags: [String]
    let readiness: ScriptReadiness

    enum CodingKeys: String, CodingKey {
        case id, downloads, likes, modality, sha, tags, readiness
        case pipelineTag = "pipeline_tag"
        case modelType = "model_type"
        case lastModified = "last_modified"
    }

    var canonicalTags: [String] { Array(Set(tags.map { $0.lowercased() })).sorted() }

    func hasMetadataChanged(comparedTo previous: ScriptSnapshotEntry) -> Bool {
        lastModified != previous.lastModified || sha != previous.sha
            || canonicalTags != previous.canonicalTags
            || pipelineTag != previous.pipelineTag || modelType != previous.modelType
    }

    func withReadiness(_ next: ScriptReadiness) -> ScriptSnapshotEntry {
        ScriptSnapshotEntry(
            id: id, downloads: downloads, likes: likes, pipelineTag: pipelineTag,
            modality: modality, modelType: modelType, lastModified: lastModified,
            sha: sha, tags: tags, readiness: next
        )
    }

    func refreshingMetrics(from hubEntry: ScriptSnapshotEntry) -> ScriptSnapshotEntry {
        ScriptSnapshotEntry(
            id: id, downloads: hubEntry.downloads, likes: hubEntry.likes, pipelineTag: pipelineTag,
            modality: modality, modelType: modelType, lastModified: lastModified,
            sha: sha, tags: tags, readiness: readiness
        )
    }
}

struct ScriptSnapshot: Codable {
    let schemaVersion: Int
    let author: String
    let generatedAt: String
    let entries: [ScriptSnapshotEntry]

    enum CodingKeys: String, CodingKey {
        case author, entries
        case schemaVersion = "schema_version"
        case generatedAt = "generated_at"
    }

    static func load(from path: String) throws -> ScriptSnapshot {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        return try JSONDecoder().decode(ScriptSnapshot.self, from: data)
    }

    func save(to path: String) throws {
        let url = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url, options: [.atomic])
    }
}

struct ScriptDiff {
    let added: [ScriptSnapshotEntry]
    let modified: [ScriptSnapshotEntry]
    let unchanged: [ScriptSnapshotEntry]
    let removed: [ScriptSnapshotEntry]

    var needsEvaluation: [ScriptSnapshotEntry] { added + modified }

    static func compute(previous: ScriptSnapshot?, current: [ScriptSnapshotEntry]) -> ScriptDiff {
        let prevMap = Dictionary((previous?.entries ?? []).map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        let currMap = Dictionary(current.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        var added: [ScriptSnapshotEntry] = [], modified: [ScriptSnapshotEntry] = [], unchanged: [ScriptSnapshotEntry] = []
        for id in currMap.keys.sorted() {
            guard let entry = currMap[id] else { continue }
            if let prior = prevMap[id] {
                if entry.hasMetadataChanged(comparedTo: prior) { modified.append(entry) } else { unchanged.append(entry) }
            } else {
                added.append(entry)
            }
        }
        let removed = prevMap.keys.sorted().compactMap { currMap[$0] == nil ? prevMap[$0] : nil }
        return ScriptDiff(added: added, modified: modified, unchanged: unchanged, removed: removed)
    }
}

struct CoverageOptions {
    var author = "mlx-community"
    var basalt = ".build/release/basalt"
    var snapshotPath: String?
    var saveSnapshotPath: String?
    var incremental = false
    var offline = false
    var topCount = 20
    var limit: Int?
    var pipelines: Set<ScriptModality> = Set(ScriptModality.allCases)
    var emitJSON = false
    var showHelp = false

    static func defaultSnapshotPath(for author: String) -> String {
        let slug = author.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" ? $0 : "_" }
        return ".basalt/hf-coverage-\(String(slug)).json"
    }

    var effectiveSnapshotPath: String? {
        snapshotPath ?? (incremental ? Self.defaultSnapshotPath(for: author) : nil)
    }

    var effectiveSaveSnapshotPath: String? {
        saveSnapshotPath ?? (incremental ? effectiveSnapshotPath : nil)
    }

    static func parse(_ args: [String]) -> CoverageOptions {
        var opts = CoverageOptions()
        var index = 0
        while index < args.count {
            let arg = args[index]
            if let handler = flagHandlers[arg] {
                handler(&opts)
            } else if let handler = valueHandlers[arg], index + 1 < args.count {
                index += 1
                handler(args[index], &opts)
            }
            index += 1
        }
        return opts
    }

    private static let flagHandlers: [String: (inout CoverageOptions) -> Void] = [
        "--incremental": { $0.incremental = true },
        "--offline": { $0.offline = true },
        "--json": { $0.emitJSON = true },
        "--help": { $0.showHelp = true },
        "-h": { $0.showHelp = true },
    ]

    private static let valueHandlers: [String: (String, inout CoverageOptions) -> Void] = [
        "--author": { val, opts in opts.author = val },
        "--basalt": { val, opts in opts.basalt = val },
        "--snapshot": { val, opts in opts.snapshotPath = val },
        "--save-snapshot": { val, opts in opts.saveSnapshotPath = val },
        "--top": { val, opts in if let n = Int(val), n > 0 { opts.topCount = n } },
        "--limit": { val, opts in if let n = Int(val), n > 0 { opts.limit = n } },
        "--pipelines": { val, opts in
            let parsed = Set(val.split(separator: ",").compactMap { ScriptModality(rawValue: String($0)) })
            if !parsed.isEmpty { opts.pipelines = parsed }
        },
    ]
}

struct HubRepoDTO: Decodable {
    struct Config: Decodable { let model_type: String? }
    let id: String
    let downloads: Int?
    let likes: Int?
    let pipeline_tag: String?
    let lastModified: String?
    let sha: String?
    let tags: [String]?
    let config: Config?

    func toSnapshotEntry() -> ScriptSnapshotEntry {
        let tagList = tags ?? []
        return ScriptSnapshotEntry(
            id: id,
            downloads: downloads ?? 0,
            likes: likes ?? 0,
            pipelineTag: pipeline_tag,
            modality: ScriptModality.classify(pipelineTag: pipeline_tag, tags: tagList, modelType: config?.model_type),
            modelType: config?.model_type,
            lastModified: lastModified,
            sha: sha,
            tags: tagList,
            readiness: .blocked(reason: "pending evaluation")
        )
    }
}

enum HubClient {
    static func fetchRepos(options: CoverageOptions) async throws -> [ScriptSnapshotEntry] {
        let isGlobal = options.author == "all" || options.author == "*"
        if isGlobal {
            let perPipeline = options.limit ?? max(options.topCount, 50)
            var merged: [String: ScriptSnapshotEntry] = [:]
            for modality in ScriptModality.allCases where options.pipelines.contains(modality) {
                let encoded = modality.rawValue.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? modality.rawValue
                let query = "pipeline_tag=\(encoded)&sort=downloads&direction=-1&limit=\(perPipeline)"
                for item in try await fetchPages(startURL: buildURL(query: query), maxRepos: perPipeline) {
                    if merged[item.id] == nil { merged[item.id] = item }
                }
            }
            return merged.values.sorted { $0.id < $1.id }
        }
        let encodedAuthor = options.author.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? options.author
        let query = "author=\(encodedAuthor)&sort=downloads&direction=-1&limit=1000"
        return try await fetchPages(startURL: buildURL(query: query), maxRepos: options.limit)
    }

    private static func buildURL(query: String) -> URL? {
        let expand = "expand[]=config&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag&expand[]=lastModified&expand[]=sha&expand[]=tags"
        return URL(string: "https://huggingface.co/api/models?\(query)&\(expand)")
    }

    private static func fetchPages(startURL: URL?, maxRepos: Int?) async throws -> [ScriptSnapshotEntry] {
        var repos: [ScriptSnapshotEntry] = []
        var page = startURL
        while let url = page {
            var request = URLRequest(url: url)
            request.setValue("basalt-model-coverage", forHTTPHeaderField: "User-Agent")
            let (data, response) = try await URLSession.shared.data(for: request)
            let batch = try JSONDecoder().decode([HubRepoDTO].self, from: data).map { $0.toSnapshotEntry() }
            repos.append(contentsOf: batch)
            if let maxRepos, repos.count >= maxRepos { return Array(repos.prefix(maxRepos)) }
            page = nextPage(response)
        }
        return repos
    }

    private static func nextPage(_ response: URLResponse) -> URL? {
        guard let link = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Link"),
              let match = link.firstMatch(of: #/<([^>]+)>;\s*rel="next"/#) else { return nil }
        return URL(string: String(match.1))
    }
}

enum ScriptReadinessClassifier {
    static let experimentalFlags: [String: String] = [
        "llada": "--experimental-dllm", "nemotron_labs_diffusion": "--experimental-dllm",
        "video_dit": "--experimental-video-studio", "wan_video_dit": "--experimental-video-studio",
        "ltx2_video": "--experimental-video-studio",
        "kandinsky_cross_dit": "--experimental-video-studio", "moe_video_dit": "--experimental-video-studio",
        "hunyuan_video": "--experimental-video-studio", "cogvideox": "--experimental-video-studio",
        "mochi_video": "--experimental-video-studio", "sana_video": "--experimental-video-studio",
        "flux_klein": "--experimental-image-dit",
        "flux3transformer": "--experimental-image-dit", "s3_dit": "--experimental-image-dit",
        "z_image_turbo": "--experimental-image-dit", "pixel_dit": "--experimental-image-dit",
        "linear_sana": "--experimental-image-dit", "fibo_perceiver": "--experimental-image-dit",
        "step1x_reason_edit": "--experimental-image-dit", "seedvr2": "--experimental-image-dit",
        "seedvr2_upscaler": "--experimental-image-dit", "qwen3_tts": "--experimental-tts-scaffold",
        "chatterbox": "--experimental-tts-scaffold", "pocket_tts": "--experimental-tts-scaffold",
        "soprano_80m": "--experimental-tts-scaffold", "lfm25_audio": "--experimental-duplex-audio",
        "ace_step": "--experimental-music-dit", "ace_step_1_5": "--experimental-music-dit",
    ]

    static let auxiliaryGoTypes: Set<String> = [
        "bert", "roberta", "xlm-roberta", "distilbert", "nomic_bert", "dinov3_vit", "dinov3", "siglip2", "siglip",
        "siglip2_vision_model", "siglip_vision_model", "whisper", "parakeet_tdt", "nemotron_transcribe", "cohere_asr_v2",
        "kokoro_82m", "zonos3_mini", "f5_tts", "cosyvoice3", "ltx_2_5_av", "flux3_klein",
        "ideogram_4_6", "ideogram_4_6_dev", "kandinsky_image_sr_2", "magenta_realtime_3", "magenta-realtime-3",
        "sam3", "sam3_video", "sam-3d-body", "sam3d_body_dinov3", "mirage", "universal_brain", "universal_brain_base", "theta",
    ]

    static let brokenCheckpoints: [String: String] = [
        "mlx-community/gemma-4-26b-a4b-it-4bit": "broken community 4-bit quant produces gibberish output; use google/gemma-4-26B-A4B-it-qat-4bit",
        "mlx-community/qwen3.6-27b-4bit": "broken 4-bit quant produces gibberish output; use PV-MACaQ pack",
    ]

    static func probeLoadableTypes(basaltPath: String, types: [String]) throws -> Set<String> {
        let sortedTypes = Array(Set(types)).sorted()
        guard !sortedTypes.isEmpty else { return [] }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: basaltPath)
        process.arguments = ["models", "types"]
        let input = Pipe(), output = Pipe()
        process.standardInput = input
        process.standardOutput = output
        try process.run()
        input.fileHandleForWriting.write(Data(sortedTypes.joined(separator: "\n").utf8))
        try input.fileHandleForWriting.close()
        let printed = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw NSError(domain: "CoverageScript", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(basaltPath) models types failed"])
        }
        return Set(String(decoding: printed, as: UTF8.self).split(separator: "\n").map { $0.lowercased() })
    }

    static func classify(_ entry: ScriptSnapshotEntry, loadable: Set<String>) -> ScriptReadiness {
        let lowerID = entry.id.lowercased()
        if let reason = brokenCheckpoints[lowerID] { return .blocked(reason: reason) }
        let lowerTags = Set(entry.tags.map { $0.lowercased() })
        if lowerTags.contains("npz"), !lowerTags.contains("safetensors") {
            return .blocked(reason: "legacy .npz archive; basalt requires safetensors")
        }
        if lowerID == "state-spaces/mamba3-mimo-187m", entry.modelType == nil {
            return .blocked(reason: "upstream ships pytorch_model.bin without model_type; requires local safetensors pack")
        }
        let lowerType = entry.modelType?.lowercased() ?? ""
        if let flag = experimentalFlags[lowerType] { return .experimental(flag: flag) }
        if !lowerType.isEmpty {
            if loadable.contains(lowerType) || auxiliaryGoTypes.contains(lowerType) { return .go }
            return .blocked(reason: "unsupported model_type '\(entry.modelType ?? lowerType)'")
        }
        return classifyModalityFallback(entry)
    }

    private static let fallbackGoKeywords: [ScriptModality: [String]] = [
        .textToVideo: ["ltx-2.5"],
        .textToImage: ["ideogram-4.6", "flux.3"],
        .imageToImage: ["kandinsky-imagesr"],
        .imageSegmentation: ["sam3", "sam-3d-body"],
        .textToAudio: ["magenta-realtime"],
        .textToSpeech: ["kokoro", "zonos3", "f5-tts", "cosyvoice3", "cosyvoice-3"],
    ]

    private static let fallbackExperimentalFlags: [ScriptModality: String] = [
        .textToVideo: "--experimental-video-studio",
        .textToImage: "--experimental-image-dit",
        .imageToImage: "--experimental-image-dit",
        .textToAudio: "--experimental-music-dit",
        .textToSpeech: "--experimental-tts-scaffold",
    ]

    private static func classifyModalityFallback(_ entry: ScriptSnapshotEntry) -> ScriptReadiness {
        guard let modality = entry.modality else { return .blocked(reason: "missing model_type and unrecognized pipeline") }
        let lowerID = entry.id.lowercased()
        if modality == .automaticSpeechRecognition || modality == .featureExtraction { return .go }
        if modality == .audioTextToText {
            return lowerID.contains("lfm2.5-audio") ? .experimental(flag: "--experimental-duplex-audio") : .go
        }
        if let keywords = fallbackGoKeywords[modality], keywords.contains(where: { lowerID.contains($0) }) { return .go }
        if let flag = fallbackExperimentalFlags[modality] { return .experimental(flag: flag) }
        return .blocked(reason: "missing model_type for \(modality.rawValue)")
    }
}

enum CoverageReportPrinter {
    static func printAll(
        options: CoverageOptions,
        totalFetched: Int,
        entries: [ScriptSnapshotEntry],
        diff: ScriptDiff?
    ) {
        if options.emitJSON {
            printJSONReport(options: options, entries: entries, diff: diff)
            return
        }
        printLLMAndBadge(author: options.author, totalFetched: totalFetched, entries: entries)
        printModalitySummary(entries: entries, pipelines: options.pipelines)
        if let diff {
            print("incremental diff: added=\(diff.added.count) modified=\(diff.modified.count) unchanged=\(diff.unchanged.count) removed=\(diff.removed.count) re-evaluated=\(diff.needsEvaluation.count)")
        }
        printTopAudit(entries: entries, limit: options.topCount)
    }

    private static func printLLMAndBadge(author: String, totalFetched: Int, entries: [ScriptSnapshotEntry]) {
        let llm = entries.filter { ($0.modality == .textGeneration || $0.modality == .imageTextToText) && $0.modelType != nil }
        let types = Array(Set(llm.compactMap(\.modelType))).sorted()
        let supported = llm.filter { $0.readiness.isActionable }
        let loadableCount = Set(supported.compactMap(\.modelType)).count
        let downloads = llm.reduce(0) { $0 + $1.downloads }
        let supportedDownloads = supported.reduce(0) { $0 + $1.downloads }
        let percent = Int((Double(supported.count) / Double(max(llm.count, 1)) * 100).rounded(.down))
        let weighted = Double(supportedDownloads) / Double(max(downloads, 1)) * 100
        print("\(author): \(totalFetched) repos, \(llm.count) text-generation / image-text-to-text with a model_type, \(types.count) distinct types")
        print("loadable by basalt: \(supported.count) repos (\(percent)%), \(loadableCount) of \(types.count) types, \(String(format: "%.1f", weighted))% of downloads")
        let missing = Dictionary(grouping: llm.filter { !$0.readiness.isActionable }, by: { $0.modelType ?? "" })
            .map { ($0.key, $0.value.count) }.sorted { $0.1 > $1.1 }.prefix(15)
        print("largest unsupported types: " + missing.map { "\($0.0) \($0.1)" }.joined(separator: ", "))
        print("badge: https://img.shields.io/badge/\(author.replacingOccurrences(of: "-", with: "--"))%20LLM%2FVLM-\(percent)%25%20loadable-0A84FF.svg")
    }

    private static func printModalitySummary(entries: [ScriptSnapshotEntry], pipelines: Set<ScriptModality>) {
        var parts: [String] = []
        for modality in ScriptModality.allCases where pipelines.contains(modality) {
            let group = entries.filter { $0.modality == modality }
            let go = group.filter { $0.readiness.isGo }.count
            let exp = group.filter { if case .experimental = $0.readiness { true } else { false } }.count
            let blk = group.count - go - exp
            parts.append("\(modality.rawValue)=\(group.count)(go:\(go),exp:\(exp),blk:\(blk))")
        }
        print("modalities: " + parts.joined(separator: ", "))
    }

    private static func printTopAudit(entries: [ScriptSnapshotEntry], limit: Int) {
        let top = Array(entries.sorted { $0.downloads != $1.downloads ? $0.downloads > $1.downloads : $0.id < $1.id }.prefix(limit))
        let go = top.filter { $0.readiness.isGo }.count
        let exp = top.filter { if case .experimental = $0.readiness { true } else { false } }.count
        let blk = top.count - go - exp
        let actionablePct = top.isEmpty ? 0.0 : Double(go + exp) / Double(top.count) * 100.0
        print("top-\(limit) readiness: go=\(go) experimental=\(exp) blocked=\(blk) actionable=\(String(format: "%.1f", actionablePct))%")
        for (idx, item) in top.enumerated() {
            let mod = item.modality?.rawValue ?? item.pipelineTag ?? "unknown"
            let kind = item.modelType ?? "no-model-type"
            print("  #\(idx + 1) \(item.id) [\(mod) | \(kind)] dl=\(item.downloads) -> \(item.readiness.label)")
        }
    }

    private static func printJSONReport(options: CoverageOptions, entries: [ScriptSnapshotEntry], diff: ScriptDiff?) {
        let top = Array(entries.sorted { $0.downloads != $1.downloads ? $0.downloads > $1.downloads : $0.id < $1.id }.prefix(options.topCount))
        let payload: [String: Any] = [
            "author": options.author,
            "total_entries": entries.count,
            "top_count": top.count,
            "top_go": top.filter { $0.readiness.isGo }.count,
            "top_experimental": top.filter { if case .experimental = $0.readiness { true } else { false } }.count,
            "top_blocked": top.filter { !$0.readiness.isActionable }.count,
            "diff_added": diff?.added.count ?? 0,
            "diff_modified": diff?.modified.count ?? 0,
            "diff_unchanged": diff?.unchanged.count ?? 0,
            "diff_removed": diff?.removed.count ?? 0,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) {
            print(String(decoding: data, as: UTF8.self))
        }
    }
}

enum CoverageScript {
    static func run(arguments: [String]) async {
        let options = CoverageOptions.parse(arguments)
        if options.showHelp { printHelp(); return }
        do {
            let prior = try loadPriorSnapshotIfPresent(options: options)
            let rawFetched: [ScriptSnapshotEntry]
            if options.offline {
                guard let prior else { fail("offline mode requires an existing --snapshot <path>") }
                rawFetched = prior.entries
            } else {
                rawFetched = try await HubClient.fetchRepos(options: options)
            }
            let scoped = rawFetched.filter { entry in
                entry.modality.map(options.pipelines.contains) == true
            }
            let diff = options.incremental || prior != nil ? ScriptDiff.compute(previous: prior, current: scoped) : nil
            let finalEntries = try resolveEntries(options: options, prior: prior, scoped: scoped, diff: diff)
            if let savePath = options.effectiveSaveSnapshotPath {
                let snapshot = ScriptSnapshot(
                    schemaVersion: 1, author: options.author,
                    generatedAt: Date.now.ISO8601Format(), entries: finalEntries
                )
                try snapshot.save(to: savePath)
            }
            CoverageReportPrinter.printAll(options: options, totalFetched: rawFetched.count, entries: finalEntries, diff: diff)
        } catch {
            fail(error.localizedDescription)
        }
    }

    private static func printHelp() {
        let tags = ScriptModality.allCases.map(\.rawValue).joined(separator: ",")
        print("Usage: hf_model_coverage.swift [--author <org|all>] [--basalt <path>] [--incremental] [--snapshot <path>] [--save-snapshot <path>] [--offline] [--pipelines <csv>] [--top <N>] [--limit <N>] [--json] [--help]")
        print("Supported pipelines: \(tags)")
    }

    private static func loadPriorSnapshotIfPresent(options: CoverageOptions) throws -> ScriptSnapshot? {
        guard let path = options.effectiveSnapshotPath else {
            if options.offline { fail("--offline requires --snapshot <path>") }
            return nil
        }
        guard FileManager.default.fileExists(atPath: path) else {
            if options.offline { fail("snapshot not found at '\(path)'") }
            return nil
        }
        return try ScriptSnapshot.load(from: path)
    }

    private static func resolveEntries(
        options: CoverageOptions,
        prior: ScriptSnapshot?,
        scoped: [ScriptSnapshotEntry],
        diff: ScriptDiff?
    ) throws -> [ScriptSnapshotEntry] {
        if options.offline {
            return scoped
        }
        let targets = (options.incremental && prior != nil) ? (diff?.needsEvaluation ?? []) : scoped
        let candidateTypes = targets.compactMap(\.modelType)
        let loadable = try ScriptReadinessClassifier.probeLoadableTypes(basaltPath: options.basalt, types: candidateTypes)
        let evaluated = Dictionary(
            targets.map { ($0.id, $0.withReadiness(ScriptReadinessClassifier.classify($0, loadable: loadable))) },
            uniquingKeysWith: { _, latest in latest }
        )
        if options.incremental, let prior, let diff {
            let priorMap = Dictionary(prior.entries.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
            var merged = diff.needsEvaluation.map { evaluated[$0.id] ?? $0 }
            for item in diff.unchanged {
                merged.append(priorMap[item.id]?.refreshingMetrics(from: item) ?? item)
            }
            return merged.sorted { $0.id < $1.id }
        }
        return scoped.map { evaluated[$0.id] ?? $0 }.sorted { $0.id < $1.id }
    }

    private static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }
}

await CoverageScript.run(arguments: Array(CommandLine.arguments.dropFirst()))
