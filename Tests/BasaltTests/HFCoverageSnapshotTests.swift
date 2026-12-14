import Foundation
import Testing
@testable import BasaltCore

@Suite("HF model coverage snapshot persistence, incremental diffing, 8-modality classification, and Top-20 NO-GO audit (#670)")
struct HFCoverageSnapshotTests {
    static func makeTempFile(_ name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "hf-coverage-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appending(path: name)
    }

    static func entry(
        id: String,
        downloads: Int,
        pipelineTag: String? = "text-generation",
        modelType: String? = "qwen3",
        lastModified: String? = "2026-12-01T00:00:00Z",
        readiness: HFReadinessStatus = .go
    ) -> HFRepoSnapshotEntry {
        HFRepoSnapshotEntry(
            id: id,
            downloads: downloads,
            likes: downloads / 100,
            metadata: HFRepoMetadata(
                pipelineTag: pipelineTag,
                modelType: modelType,
                lastModified: lastModified,
                sha: "sha-\(id)",
                tags: ["mlx", "safetensors"]
            ),
            readiness: readiness
        )
    }

    @Test("Snapshot JSON persistence round-trips all readiness states, metadata, and deterministic ordering")
    func snapshotPersistenceRoundTrip() throws {
        let fileURL = try Self.makeTempFile("coverage.json")
        defer { try? FileManager.default.removeItem(at: fileURL.deletingLastPathComponent()) }
        let entries = [
            Self.entry(id: "org/zeta", downloads: 500, readiness: .blocked(reason: "unsupported model_type 'foo'")),
            Self.entry(id: "org/alpha", downloads: 2_000, readiness: .go),
            Self.entry(id: "org/alpha", downloads: 2_500, readiness: .go),
            Self.entry(id: "org/beta", downloads: 1_200, modelType: "llada", readiness: .experimental(flag: "--experimental-dllm")),
        ]
        let snapshot = HFCoverageSnapshot(author: "mlx-community", generatedAt: "2026-12-08T12:00:00Z", entries: entries)
        try snapshot.save(to: fileURL)
        let loaded = try HFCoverageSnapshot.load(from: fileURL)
        #expect(loaded == snapshot)
        #expect(loaded.schemaVersion == HFCoverageSnapshot.currentSchemaVersion)
        #expect(loaded.entries.map(\.id) == ["org/alpha", "org/beta", "org/zeta"])
        #expect(loaded.entryIndex()["org/alpha"]?.downloads == 2_500)
        #expect(loaded.entryIndex()["org/beta"]?.readiness == .experimental(flag: "--experimental-dllm"))
        #expect(loaded.entryIndex()["org/zeta"]?.readiness == .blocked(reason: "unsupported model_type 'foo'"))
    }

    @Test("Snapshot loader rejects corrupt JSON and missing files with typed HFCoverageSnapshotError")
    func snapshotLoadFailures() throws {
        let missingURL = try Self.makeTempFile("missing.json")
        defer { try? FileManager.default.removeItem(at: missingURL.deletingLastPathComponent()) }
        #expect(throws: HFCoverageSnapshotError.self) {
            _ = try HFCoverageSnapshot.load(from: missingURL)
        }
        do {
            _ = try HFCoverageSnapshot.decodeJSON(Data("not-json".utf8))
            Issue.record("expected decodingFailed error on invalid JSON")
        } catch let error {
            guard case .decodingFailed = error else {
                Issue.record("expected decodingFailed, got \(error)")
                return
            }
        }
    }

    static func makeEntryWithMeta(
        id: String,
        downloads: Int,
        lastModified: String = "2026-12-01T00:00:00Z",
        sha: String? = nil,
        tags: [String] = ["mlx", "safetensors"]
    ) -> HFRepoSnapshotEntry {
        HFRepoSnapshotEntry(
            id: id,
            downloads: downloads,
            metadata: HFRepoMetadata(
                pipelineTag: "text-generation",
                modelType: "qwen3",
                lastModified: lastModified,
                sha: sha ?? "sha-\(id)",
                tags: tags
            ),
            readiness: .blocked(reason: "placeholder")
        )
    }

    @Test("Incremental diff detects added, modified via lastModified/sha/tags, unchanged across tag reordering, and removed repos")
    func incrementalDiffDetectionAndMerge() {
        let previous = HFCoverageSnapshot(
            author: "mlx-community",
            generatedAt: "2026-12-01T00:00:00Z",
            entries: [
                Self.entry(id: "org/unchanged", downloads: 1_000, readiness: .go),
                Self.entry(id: "org/ts-changed", downloads: 900, lastModified: "2026-12-01T00:00:00Z", readiness: .go),
                Self.entry(id: "org/sha-changed", downloads: 800, readiness: .go),
                Self.entry(id: "org/tag-changed", downloads: 700, readiness: .go),
                Self.entry(id: "org/removed", downloads: 600, readiness: .go),
            ]
        )
        let current = [
            Self.makeEntryWithMeta(id: "org/unchanged", downloads: 4_200, tags: ["SAFETENSORS", "MLX"]),
            Self.makeEntryWithMeta(id: "org/ts-changed", downloads: 950, lastModified: "2026-12-08T10:00:00Z"),
            Self.makeEntryWithMeta(id: "org/sha-changed", downloads: 810, sha: "sha-updated"),
            Self.makeEntryWithMeta(id: "org/tag-changed", downloads: 710, tags: ["mlx", "safetensors", "4bit"]),
            Self.entry(id: "org/added", downloads: 500, modelType: "llada", readiness: .blocked(reason: "placeholder")),
        ]
        let diff = HFIncrementalDiff.compute(previous: previous, current: current)
        #expect(diff.added.map(\.id) == ["org/added"])
        #expect(diff.modified.map(\.id) == ["org/sha-changed", "org/tag-changed", "org/ts-changed"])
        #expect(diff.unchanged.map(\.id) == ["org/unchanged"])
        #expect(diff.removed.map(\.id) == ["org/removed"])
        #expect(diff.reposNeedingEvaluation.map(\.id) == ["org/added", "org/sha-changed", "org/tag-changed", "org/ts-changed"])

        let reevaluated = Dictionary(
            diff.reposNeedingEvaluation.map { ($0.id, $0.withReadiness(HFReadinessClassifier.classify(entry: $0))) },
            uniquingKeysWith: { _, latest in latest }
        )
        let merged = diff.mergedEntries(preservingCachedReadinessFrom: previous, reevaluated: reevaluated)
        let byID = Dictionary(merged.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        #expect(byID["org/unchanged"]?.readiness == .go && byID["org/unchanged"]?.downloads == 4_200)
        #expect(byID["org/added"]?.readiness == .experimental(flag: "--experimental-dllm"))
        #expect(byID["org/ts-changed"]?.readiness == .go && byID["org/removed"] == nil)
    }

    @Test("Nil prior snapshot puts all current repos into added bucket")
    func nilPreviousSnapshotDiff() {
        let current = [Self.entry(id: "org/a", downloads: 10), Self.entry(id: "org/b", downloads: 20)]
        let diff = HFIncrementalDiff.compute(previous: nil, current: current)
        #expect(diff.added.map(\.id) == ["org/a", "org/b"])
        #expect(diff.modified.isEmpty && diff.unchanged.isEmpty && diff.removed.isEmpty)
        #expect(!diff.isEmpty)
    }
}

extension HFCoverageSnapshotTests {
    @Test(
        "Multi-modality classification covers all 8 HuggingFace pipeline tags",
        arguments: [
            ("text-generation", HFSupportedModalities.textGeneration),
            ("image-text-to-text", .imageTextToText),
            ("audio-text-to-text", .audioTextToText),
            ("feature-extraction", .featureExtraction),
            ("text-to-speech", .textToSpeech),
            ("automatic-speech-recognition", .automaticSpeechRecognition),
            ("text-to-video", .textToVideo),
            ("text-to-image", .textToImage),
        ]
    )
    func classifiesAllEightPipelineTags(tag: String, expected: HFSupportedModalities) {
        #expect(HFSupportedModalities.allPipelineTags.count == 8)
        #expect(HFSupportedModalities.classify(pipelineTag: tag) == expected)
        #expect(!expected.displayName.isEmpty)
        #expect(!expected.defaultBasaltSurface.isEmpty)
    }

    @Test("Modality classification handles aliases, nil pipelineTag fallback via tags/modelType, and unknown tags")
    func modalityClassificationFallbacksAndAliases() {
        #expect(HFSupportedModalities.classify(pipelineTag: "sentence-similarity") == .featureExtraction)
        #expect(HFSupportedModalities.classify(pipelineTag: "visual-question-answering") == .imageTextToText)
        #expect(HFSupportedModalities.classify(pipelineTag: "tabular-classification") == nil)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, tags: ["mlx", "text-to-speech"]) == .textToSpeech)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "whisper") == .automaticSpeechRecognition)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "kokoro_82m") == .textToSpeech)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "ltx_2_5_av") == .textToVideo)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "flux_klein") == .textToImage)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "dinov3_vit") == .featureExtraction)
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "lfm3_audio") == .audioTextToText)
    }

    @Test("Readiness classifier maps supported families to GO or --experimental-* and blocks only unsupported or broken checkpoints")
    func readinessClassificationMatrix() {
        let cases: [(HFRepoSnapshotEntry, HFReadinessStatus)] = [
            (Self.entry(id: "mlx-community/Qwen2.5-7B-4bit", downloads: 100, modelType: "qwen2"), .go),
            (Self.entry(id: "mlx-community/Qwen2.5-VL-7B", downloads: 95, pipelineTag: "image-text-to-text", modelType: "qwen2_5_vl"), .go),
            (Self.entry(id: "openai/gpt-oss-20b", downloads: 90, modelType: "gpt_oss"), .go),
            (Self.entry(id: "FunAudioLLM/CosyVoice3-0.5B", downloads: 85, pipelineTag: "text-to-speech", modelType: "cosyvoice3"), .go),
            (Self.entry(id: "mlx-community/whisper-large-v3-turbo", downloads: 80, pipelineTag: "automatic-speech-recognition", modelType: "whisper"), .go),
            (Self.entry(id: "BAAI/bge-small-en-v1.5", downloads: 75, pipelineTag: "feature-extraction", modelType: "bert"), .go),
            (Self.entry(id: "LiquidAI/LFM3-Audio-2B-MLX-4bit", downloads: 70, pipelineTag: "audio-text-to-text", modelType: "lfm3_audio"), .go),
            (Self.entry(id: "GSAI-ML/LLaDA-8B-Instruct", downloads: 65, modelType: "llada"), .experimental(flag: "--experimental-dllm")),
            (Self.entry(id: "Lightricks/LTX-2.5-22B-Distilled", downloads: 60, pipelineTag: "text-to-video", modelType: "ltx_2_5_av"), .experimental(flag: "--experimental-video-studio")),
            (Self.entry(id: "black-forest-labs/FLUX.2-klein-4B", downloads: 55, pipelineTag: "text-to-image", modelType: "flux_klein"), .experimental(flag: "--experimental-image-dit")),
            (Self.entry(id: "Qwen/Qwen3-TTS-12Hz-0.6B", downloads: 50, pipelineTag: "text-to-speech", modelType: "qwen3_tts"), .experimental(flag: "--experimental-tts-scaffold")),
            (Self.entry(id: "mlx-community/gemma-4-26b-a4b-it-4bit", downloads: 45, modelType: "gemma4"),
             .blocked(reason: "broken community 4-bit quant produces gibberish output; use google/gemma-4-26B-A4B-it-qat-4bit")),
            (Self.entry(id: "unknown/mystery-arch", downloads: 40, modelType: "alien_transformer_v9"),
             .blocked(reason: "unsupported model_type 'alien_transformer_v9'")),
        ]
        for (repo, expected) in cases {
            #expect(HFReadinessClassifier.classify(entry: repo) == expected)
        }
    }

    @Test("Top-20 audit enforces zero un-actioned NO-GOs on supported families and remediates them to GO or --experimental-*")
    func top20AuditEnforcesNoGoInvariant() {
        let legacyWithNoGos: [HFRepoSnapshotEntry] = (1 ... 17).map { idx in
            Self.entry(id: "org/go-model-\(idx)", downloads: 10_000 - idx * 100, modelType: "qwen3", readiness: .go)
        } + [
            Self.entry(id: "GSAI-ML/LLaDA-8B-Instruct", downloads: 5_000, modelType: "llada", readiness: .blocked(reason: "NO-GO: diffusion")),
            Self.entry(id: "FunAudioLLM/CosyVoice3-0.5B", downloads: 4_500, pipelineTag: "text-to-speech", modelType: "cosyvoice3", readiness: .blocked(reason: "NO-GO: scaffold")),
            Self.entry(id: "unknown/unsupported-top", downloads: 4_000, modelType: "unsupported_v1", readiness: .blocked(reason: "unsupported model_type 'unsupported_v1'")),
        ]
        let beforeAudit = Top20CoverageAudit.audit(entries: legacyWithNoGos, limit: 20)
        #expect(beforeAudit.items.count == 20)
        #expect(!beforeAudit.passesSupportedNoGoInvariant)
        #expect(beforeAudit.unactionedSupportedNoGoIDs == ["GSAI-ML/LLaDA-8B-Instruct", "FunAudioLLM/CosyVoice3-0.5B"])

        let remediated = Top20CoverageAudit.remediateSupportedNoGos(legacyWithNoGos)
        let afterAudit = Top20CoverageAudit.audit(entries: remediated, limit: 20)
        #expect(afterAudit.passesSupportedNoGoInvariant)
        #expect(afterAudit.unactionedSupportedNoGoIDs.isEmpty)
        #expect(afterAudit.goCount == 18)
        #expect(afterAudit.experimentalCount == 1)
        #expect(afterAudit.blockedCount == 1)
        #expect(abs(afterAudit.actionableCoveragePercent - 95.0) < 1e-6)
        #expect(afterAudit.items.first?.repoID == "org/go-model-1")
        #expect(afterAudit.items.last?.repoID == "unknown/unsupported-top")
    }

    @Test("Modality summaries aggregate counts and weighted download percentages accurately")
    func modalitySummaryAggregation() {
        let entries = [
            Self.entry(id: "org/llm-1", downloads: 300, pipelineTag: "text-generation", modelType: "llama", readiness: .go),
            Self.entry(id: "org/llm-2", downloads: 100, pipelineTag: "text-generation", modelType: "bad_type", readiness: .blocked(reason: "unsupported")),
            Self.entry(id: "org/vid-1", downloads: 200, pipelineTag: "text-to-video", modelType: "ltx_2_5_av", readiness: .experimental(flag: "--experimental-video-studio")),
        ]
        let snapshot = HFCoverageSnapshot(author: "org", entries: entries)
        let summaries = Dictionary(snapshot.modalitySummaries().map { ($0.modality, $0) }, uniquingKeysWith: { a, _ in a })
        let textSummary = summaries[.textGeneration]
        #expect(textSummary?.totalRepos == 2)
        #expect(textSummary?.goRepos == 1)
        #expect(textSummary?.blockedRepos == 1)
        #expect(abs((textSummary?.weightedDownloadCoveragePercent ?? 0) - 75.0) < 1e-6)
        let videoSummary = summaries[.textToVideo]
        #expect(videoSummary?.experimentalRepos == 1)
        #expect(abs((videoSummary?.actionablePercent ?? 0) - 100.0) < 1e-6)
    }
}
