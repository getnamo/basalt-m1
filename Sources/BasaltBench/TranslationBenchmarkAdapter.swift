import BasaltCore
import Foundation

public struct TranslationProbeItem: Sendable, Codable, Equatable {
    public var id: String
    public var source: String
    public var reference: String
    public var targetLang: String
    public var targetName: String
    public var targetNative: String
    public var sourceLang: String?
    public var sourceName: String?

    public var effectiveSourceLang: String { sourceLang ?? "en" }
    public var effectiveSourceName: String { sourceName ?? "English" }
    public var langPair: String { "\(effectiveSourceLang)-\(targetLang)" }

    enum CodingKeys: String, CodingKey {
        case id
        case source
        case reference
        case targetLang = "target_lang"
        case targetName = "target_name"
        case targetNative = "target_native"
        case sourceLang = "source_lang"
        case sourceName = "source_name"
    }

    public init(
        id: String,
        source: String,
        reference: String,
        targetLang: String,
        targetName: String,
        targetNative: String
    ) {
        self.id = id
        self.source = source
        self.reference = reference
        self.targetLang = targetLang
        self.targetName = targetName
        self.targetNative = targetNative
        self.sourceLang = nil
        self.sourceName = nil
    }

    public func withSource(lang: String, name: String) -> TranslationProbeItem {
        var copy = self
        copy.sourceLang = lang
        copy.sourceName = name
        return copy
    }
}

public typealias TranslationScore = BasaltCore.TranslationScore
public typealias TranslationMetrics = BasaltCore.TranslationMetrics

public struct TranslationBenchmarkAdapter: BenchmarkAdapter {
    public let id = "basalt:translation"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Pure-Swift translation quality benchmark (chrF++, COMET, MetricX-24, technical Markdown fidelity) with lite and full modes"
    public var defaultSubmissionTarget: SubmissionTarget? { .mtLeaderboard }

    public init() {}

    public static let builtinProbes: [TranslationProbeItem] = [
        TranslationProbeItem(
            id: "tr-ja-1",
            source: "Run `basalt compose up -f docs/examples/compose/translate.yaml` for local translation with zero cloud calls.",
            reference: "`basalt compose up -f docs/examples/compose/translate.yaml` を実行すると、クラウド通信なしでローカル翻訳を利用できます。",
            targetLang: "ja", targetName: "Japanese", targetNative: "日本語"
        ),
        TranslationProbeItem(
            id: "tr-ko-1",
            source: "Run `basalt compose up -f docs/examples/compose/translate.yaml` for local translation with zero cloud calls.",
            reference: "`basalt compose up -f docs/examples/compose/translate.yaml`을 실행하면 클라우드 호출 없이 로컬 번역을 사용할 수 있습니다.",
            targetLang: "ko", targetName: "Korean", targetNative: "한국어"
        ),
        TranslationProbeItem(
            id: "tr-id-1",
            source: "Run `basalt compose up -f docs/examples/compose/translate.yaml` for local translation with zero cloud calls.",
            reference: "Jalankan `basalt compose up -f docs/examples/compose/translate.yaml` untuk terjemahan lokal tanpa panggilan cloud.",
            targetLang: "id", targetName: "Indonesian", targetNative: "Bahasa Indonesia"
        ),
        TranslationProbeItem(
            id: "tr-ru-1",
            source: "Run `basalt compose up -f docs/examples/compose/translate.yaml` for local translation with zero cloud calls.",
            reference: "Запустите `basalt compose up -f docs/examples/compose/translate.yaml` для локального перевода без обращений к облаку.",
            targetLang: "ru", targetName: "Russian", targetNative: "Русский"
        ),
        TranslationProbeItem(
            id: "tr-zh-1",
            source: "Use `basalt fit` to check which MLX models fit your Mac unified memory.",
            reference: "使用 `basalt fit` 检查哪些 MLX 模型适合您的 Mac 统一内存。",
            targetLang: "zh", targetName: "Simplified Chinese", targetNative: "中文"
        ),
        TranslationProbeItem(
            id: "tr-de-1",
            source: "Use `basalt fit` to check which MLX models fit your Mac unified memory.",
            reference: "Verwenden Sie `basalt fit`, um zu prüfen, welche MLX-Modelle in den Unified Memory Ihres Mac passen.",
            targetLang: "de", targetName: "German", targetNative: "Deutsch"
        ),
        TranslationProbeItem(
            id: "tr-es-1",
            source: "Use `basalt fit` to check which MLX models fit your Mac unified memory.",
            reference: "Usa `basalt fit` para comprobar qué modelos MLX caben en la memoria unificada de tu Mac.",
            targetLang: "es", targetName: "Spanish", targetNative: "Español"
        ),
        TranslationProbeItem(
            id: "tr-fr-1",
            source: "Use `basalt fit` to check which MLX models fit your Mac unified memory.",
            reference: "Utilisez `basalt fit` pour vérifier quels modèles MLX tiennent dans la mémoire unifiée de votre Mac.",
            targetLang: "fr", targetName: "French", targetNative: "Français"
        ),
    ]

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let mode = context.task.params["mode"]?.stringValue ?? "lite"
        let isFull = mode == "full"
        let qeMode = context.task.params["qe_mode"]?.stringValue ?? (isFull ? "llm_judge" : "proxy")
        let judgeModel = context.task.params["judge_model"]?.stringValue ?? context.resolvedModelName
        let items = try loadItems(context: context, isFull: isFull)

        var samples: [BenchmarkSampleRecord] = []
        var chrfValues: [Double] = []
        var pairChrf: [String: [Double]] = [:]
        var cometValues: [Double] = []
        var metricXValues: [Double] = []
        var fidelityValues: [Double] = []

        for item in items {
            let outcome = try await translate(item: item, context: context)
            var score = TranslationMetrics.scoreProxy(source: item.source, hypothesis: outcome.hypothesis, reference: item.reference)
            if qeMode == "llm_judge", let judged = try? await judgeQE(item: item, hypothesis: outcome.hypothesis, judgeModel: judgeModel, context: context) {
                score.comet = judged.comet
                score.metricX24 = judged.metricX24
            }
            chrfValues.append(score.chrfPP)
            pairChrf[item.langPair.lowercased(), default: []].append(score.chrfPP)
            cometValues.append(score.comet)
            metricXValues.append(score.metricX24)
            fidelityValues.append(score.techFidelity)
            samples.append(makeSampleRecord(item: item, outcome: outcome, score: score, context: context, mode: mode))
        }

        let count = Double(max(1, samples.count))
        var metrics: [String: Double] = [
            "chrf_pp": chrfValues.reduce(0, +) / count,
            "comet": cometValues.reduce(0, +) / count,
            "metricx24": metricXValues.reduce(0, +) / count,
            "tech_fidelity": fidelityValues.reduce(0, +) / count,
            "accuracy": Double(samples.filter(\.passed).count) / count,
            "p50_ms": BenchmarkStats.percentile(samples.map(\.latencyMs), 0.5),
        ]
        for (pair, values) in pairChrf where !values.isEmpty {
            let key = "chrf_pp_\(pair.replacingOccurrences(of: "-", with: "_"))"
            metrics[key] = values.reduce(0, +) / Double(values.count)
        }
        return BenchmarkAdapterOutput(samples: samples, metrics: metrics)
    }
}

private struct TranslationTurnOutcome {
    let hypothesis: String
    let reply: BenchmarkHTTPResponse
    let promptTokens: Int
    let completionTokens: Int
}

extension TranslationBenchmarkAdapter {
    private func makeSampleRecord(
        item: TranslationProbeItem,
        outcome: TranslationTurnOutcome,
        score: TranslationScore,
        context: BenchmarkTaskContext,
        mode: String
    ) -> BenchmarkSampleRecord {
        var record = BenchmarkSampleRecord(
            id: item.id, adapter: id, model: context.resolvedModelName,
            prompt: item.source, answer: outcome.hypothesis, score: score.chrfPP / 100.0
        )
        record.dataset = context.task.dataset ?? "builtin-\(mode)"
        record.latencyMs = outcome.reply.totalMs
        record.ttftMs = outcome.reply.ttftMs
        record.promptTokens = outcome.promptTokens
        record.completionTokens = outcome.completionTokens
        record.passed = score.chrfPP >= 35.0 && score.techFidelity >= 90.0
        record.metadata["source_lang"] = item.effectiveSourceLang
        record.metadata["target_lang"] = item.targetLang
        record.metadata["lang_pair"] = item.langPair
        record.metadata["reference"] = item.reference
        record.metadata["chrf_pp"] = String(format: "%.2f", score.chrfPP)
        record.metadata["comet"] = String(format: "%.4f", score.comet)
        record.metadata["metricx24"] = String(format: "%.2f", score.metricX24)
        record.metadata["tech_fidelity"] = String(format: "%.1f", score.techFidelity)
        return record
    }

    private func loadItems(context: BenchmarkTaskContext, isFull: Bool) throws -> [TranslationProbeItem] {
        var items: [TranslationProbeItem] = []
        if let path = context.task.dataset, !path.isEmpty {
            let raw: String
            do {
                raw = try String(contentsOfFile: path, encoding: .utf8)
            } catch {
                throw BenchmarkError.invalidResponse("failed to read translation dataset '\(path)': \(error.localizedDescription)")
            }
            let decoder = JSONDecoder()
            for line in raw.split(separator: "\n") {
                if let data = String(line).data(using: .utf8),
                   let decoded = try? decoder.decode(TranslationProbeItem.self, from: data) {
                    items.append(decoded)
                }
            }
            guard !items.isEmpty else {
                throw BenchmarkError.invalidResponse("translation dataset '\(path)' contained no valid JSONL entries")
            }
        } else {
            items = Self.builtinProbes
        }
        if let pairsRaw = context.task.params["pairs"]?.stringValue {
            let allowedPairs = Set(pairsRaw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() }.filter { !$0.isEmpty })
            if !allowedPairs.isEmpty { items = items.filter { allowedPairs.contains($0.langPair.lowercased()) } }
        }
        if let filterRaw = context.task.params["locales"]?.stringValue {
            let allowed = Set(filterRaw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
            if !allowed.isEmpty { items = items.filter { allowed.contains($0.targetLang) } }
        }
        let defaultLimit = isFull ? items.count : min(4, items.count)
        let limit = context.task.params["limit"]?.intValue ?? defaultLimit
        return Array(items.prefix(max(1, limit)))
    }

    private func translate(
        item: TranslationProbeItem,
        context: BenchmarkTaskContext
    ) async throws -> TranslationTurnOutcome {
        let promptStyle = context.task.params["prompt_style"]?.stringValue ?? "markdown"
        let messages: [[String: String]]
        if promptStyle == "hymt3" {
            let content = "Translate the following text into \(item.targetName). Note that you should only output the translated result without any additional explanation:\n\n\(item.source)"
            messages = [["role": "user", "content": content]]
        } else {
            let sys = "Translate \(item.effectiveSourceName) Markdown into natural \(item.targetName) (\(item.targetNative)). Preserve code spans, CLI flags, URLs, and product names verbatim. Output only the translation."
            messages = [
                ["role": "system", "content": sys],
                ["role": "user", "content": item.source],
            ]
        }
        let payload: [String: Any] = [
            "model": context.resolvedModelName,
            "messages": messages,
            "max_tokens": context.task.params["max_tokens"]?.intValue ?? 512,
            "temperature": context.temperature,
            "seed": context.seed,
        ]
        let (json, reply) = try await context.endpoint.postJSON("/v1/chat/completions", payload: payload)
        let usage = BenchmarkStats.extractUsage(json)
        return TranslationTurnOutcome(
            hypothesis: BenchmarkStats.extractChatContent(json),
            reply: reply,
            promptTokens: usage.prompt,
            completionTokens: usage.completion
        )
    }

    private func judgeQE(
        item: TranslationProbeItem,
        hypothesis: String,
        judgeModel: String,
        context: BenchmarkTaskContext
    ) async throws -> (comet: Double, metricX24: Double)? {
        let prompt = """
        Score the translation quality strictly as JSON {"comet": <0.0-1.0 higher is better>, "metricx24": <0.0-25.0 lower is better>}.
        Source (\(item.effectiveSourceLang)): \(item.source)
        Reference (\(item.targetLang)): \(item.reference)
        Hypothesis (\(item.targetLang)): \(hypothesis)
        """
        let payload: [String: Any] = [
            "model": judgeModel,
            "messages": [["role": "user", "content": prompt]],
            "max_tokens": 96,
            "temperature": 0.0,
            "seed": context.seed,
        ]
        let (json, _) = try await context.endpoint.postJSON("/v1/chat/completions", payload: payload)
        return TranslationMetrics.parseJudgeJSON(BenchmarkStats.extractChatContent(json))
    }
}
