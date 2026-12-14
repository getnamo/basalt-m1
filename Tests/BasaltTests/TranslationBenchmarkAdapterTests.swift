import BasaltBench
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Translation benchmark adapter: chrF++, COMET, MetricX-24, lite & full modes (#726)")
struct TranslationBenchmarkAdapterTests {
    @Test("TranslationMetrics computes exact chrF++, techFidelity, proxy COMET/MetricX-24, and judge JSON")
    func metricsMathAndJudgeParsing() {
        let jaRef = "`basalt fit` を実行してモデルを確認します。"
        #expect(abs(TranslationMetrics.chrfPP(hypothesis: jaRef, reference: jaRef) - 100.0) < 1e-6)
        #expect(TranslationMetrics.chrfPP(hypothesis: "zzzz", reference: jaRef) < 5.0)
        #expect(TranslationMetrics.chrfPP(hypothesis: "", reference: jaRef) == 0.0)

        let src = "Run `basalt serve --rest` and open https://bas-alt.vercel.app for docs."
        #expect(TranslationMetrics.techFidelity(source: src, hypothesis: "Запустите `basalt serve --rest` и откройте https://bas-alt.vercel.app") == 100.0)
        #expect(TranslationMetrics.techFidelity(source: src, hypothesis: "Запустите сервер без ссылки") == 0.0)

        let proxy = TranslationMetrics.scoreProxy(source: src, hypothesis: jaRef, reference: jaRef)
        #expect(proxy.chrfPP > 99.0)
        #expect(proxy.comet >= 0.7)
        #expect(proxy.metricX24 <= 7.5)

        let judged = TranslationMetrics.parseJudgeJSON("Result: {\"comet\": 0.91, \"metricx24\": 2.15}")
        #expect(judged?.comet == 0.91)
        #expect(judged?.metricX24 == 2.15)
        #expect(TranslationMetrics.parseJudgeJSON("not json") == nil)
    }

    @Test("TranslationBenchmarkAdapter runs lite mode with built-in probes and full mode with JSONL + LLM QE judge")
    func liteAndFullModesEndToEnd() async throws {
        let yamlURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(path: "docs/examples/compose/translate.yaml")
        let yaml = try String(contentsOf: yamlURL, encoding: .utf8)
        let spec = try ComposeFile.parse(yaml, file: yamlURL.path, context: ComposeContext(memoryGB: 24, chip: "Apple M4 Pro").with(base: yamlURL.path))
        #expect(spec.benchmarks?.suites["lite"] != nil)
        #expect(spec.benchmarks?.suites["full"] != nil)

        let endpoint = BenchmarkEndpoint(baseURL: URL(string: "http://127.0.0.1:8080")!) { req in
            let obj = (req.body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }) ?? [:]
            let msgs = (obj["messages"] as? [[String: Any]]) ?? []
            let prompt = (msgs.last?["content"] as? String) ?? ""
            let replyText: String
            if prompt.contains("Score the translation quality strictly as JSON") {
                replyText = "{\"comet\": 0.88, \"metricx24\": 2.6}"
            } else if prompt.contains("translate.yaml") {
                let sys = (msgs.first?["content"] as? String) ?? ""
                if sys.contains("Japanese") {
                    replyText = TranslationBenchmarkAdapter.builtinProbes[0].reference
                } else if sys.contains("Korean") {
                    replyText = TranslationBenchmarkAdapter.builtinProbes[1].reference
                } else if sys.contains("Indonesian") {
                    replyText = TranslationBenchmarkAdapter.builtinProbes[2].reference
                } else {
                    replyText = TranslationBenchmarkAdapter.builtinProbes[3].reference
                }
            } else {
                replyText = "Запустите `basalt fit`."
            }
            let body = try JSONSerialization.data(withJSONObject: [
                "choices": [["message": ["role": "assistant", "content": replyText]]],
                "usage": ["prompt_tokens": 20, "completion_tokens": 18],
            ])
            return BenchmarkHTTPResponse(body: body, ttftMs: 10, totalMs: 25)
        }

        let adapter = try #require(BenchmarkAdapterRegistry.standard.adapter(for: "basalt:translation"))

        let liteTask = try #require(spec.benchmarks?.suites["lite"]?.tasks.first)
        let liteOut = try await adapter.run(context: BenchmarkTaskContext(
            spec: spec, suiteName: "lite", task: liteTask, defaults: BenchmarkDefaultsSpec(), endpoint: endpoint
        ))
        #expect(liteOut.samples.count == 4)
        #expect((liteOut.metrics["chrf_pp"] ?? 0) > 95.0)
        #expect((liteOut.metrics["tech_fidelity"] ?? 0) == 100.0)
        #expect((liteOut.metrics["comet"] ?? 0) > 0.9)
        #expect((liteOut.metrics["metricx24"] ?? 25) < 2.5)

        let tmp = FileManager.default.temporaryDirectory.appending(path: "tr-full-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let line = try String(decoding: JSONEncoder().encode(TranslationBenchmarkAdapter.builtinProbes[0]), as: UTF8.self)
        try Data((line + "\n").utf8).write(to: tmp)

        var fullTask = try #require(spec.benchmarks?.suites["full"]?.tasks.first)
        fullTask.dataset = tmp.path
        let fullOut = try await adapter.run(context: BenchmarkTaskContext(
            spec: spec, suiteName: "full", task: fullTask, defaults: BenchmarkDefaultsSpec(), endpoint: endpoint
        ))
        #expect(fullOut.samples.count == 1)
        #expect(fullOut.metrics["comet"] == 0.88)
        #expect(fullOut.metrics["metricx24"] == 2.6)
    }

    private static let hyMT3ProbeItems: [TranslationProbeItem] = [
        TranslationProbeItem(
            id: "en-ru-1",
            source: "The weather is clear and cold this morning.",
            reference: "Сегодня утром погода ясная и холодная.",
            targetLang: "ru", targetName: "Russian", targetNative: "Русский"
        ).withSource(lang: "en", name: "English"),
        TranslationProbeItem(
            id: "ru-en-1",
            source: "Поезд прибывает на третий путь через пять минут.",
            reference: "The train arrives at platform three in five minutes.",
            targetLang: "en", targetName: "English", targetNative: "English"
        ).withSource(lang: "ru", name: "Russian"),
        TranslationProbeItem(
            id: "zh-en-1",
            source: "今天天气很好。",
            reference: "The weather is very nice today.",
            targetLang: "en", targetName: "English", targetNative: "English"
        ).withSource(lang: "zh", name: "Chinese"),
        TranslationProbeItem(
            id: "en-fr-skip",
            source: "Good evening.",
            reference: "Bonsoir.",
            targetLang: "fr", targetName: "French", targetNative: "Français"
        ).withSource(lang: "en", name: "English"),
    ]

    @Test("TranslationBenchmarkAdapter supports bidirectional en-ru, ru-en, and zh-en with Hy-MT3 model card prompt and per-pair chrF++ metrics (#920)")
    func bidirectionalHyMT3DirectionsAndMetrics() async throws {
        let items = Self.hyMT3ProbeItems
        let tmp = FileManager.default.temporaryDirectory.appending(path: "hymt3-dirs-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let lines = try items.map { String(decoding: try JSONEncoder().encode($0), as: UTF8.self) }
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: tmp)

        let bySource = Dictionary(uniqueKeysWithValues: items.map { ($0.source, $0.reference) })
        let endpoint = BenchmarkEndpoint(baseURL: URL(string: "http://127.0.0.1:8080")!) { req in
            let obj = (req.body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }) ?? [:]
            let msgs = (obj["messages"] as? [[String: Any]]) ?? []
            #expect(msgs.count == 1)
            let userText = (msgs.first?["content"] as? String) ?? ""
            #expect(userText.contains("Translate the following text into "))
            #expect(userText.contains("without any additional explanation:"))
            let replyText = bySource[userText.components(separatedBy: "\n\n").last ?? ""] ?? ""
            let body = try JSONSerialization.data(withJSONObject: [
                "choices": [["message": ["role": "assistant", "content": replyText]]],
                "usage": ["prompt_tokens": 24, "completion_tokens": 12],
            ])
            return BenchmarkHTTPResponse(body: body, ttftMs: 8, totalMs: 20)
        }

        let yamlURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "docs/examples/compose/translate.yaml")
        let spec = try ComposeFile.parse(
            try String(contentsOf: yamlURL, encoding: .utf8),
            file: yamlURL.path,
            context: ComposeContext(memoryGB: 24, chip: "Apple M4 Pro").with(base: yamlURL.path)
        )
        let task = BenchmarkTaskSpec(
            adapter: "basalt:translation", dataset: tmp.path, target: "model:gemma",
            params: [
                "mode": .string("full"), "qe_mode": .string("proxy"),
                "prompt_style": .string("hymt3"), "pairs": .string("en-ru,ru-en,zh-en"),
            ]
        )
        let adapter = try #require(BenchmarkAdapterRegistry.standard.adapter(for: "basalt:translation"))
        let out = try await adapter.run(context: BenchmarkTaskContext(
            spec: spec, suiteName: "hymt3", task: task, defaults: BenchmarkDefaultsSpec(), endpoint: endpoint
        ))
        #expect(out.samples.count == 3)
        #expect(out.samples.map { $0.metadata["lang_pair"] } == ["en-ru", "ru-en", "zh-en"])
        #expect(out.samples.map { $0.metadata["source_lang"] } == ["en", "ru", "zh"])
        #expect((out.metrics["chrf_pp_en_ru"] ?? 0) > 99.0 && (out.metrics["chrf_pp_ru_en"] ?? 0) > 99.0)
        #expect((out.metrics["chrf_pp_zh_en"] ?? 0) > 99.0 && out.metrics["chrf_pp_en_fr"] == nil)
    }
}

extension TranslationBenchmarkAdapterTests {
    private static let mixedCaseProbeItems: [TranslationProbeItem] = [
        TranslationProbeItem(
            id: "upper-en-ru", source: "The weather is clear and cold this morning.",
            reference: "Сегодня утром погода ясная и холодная.",
            targetLang: "RU", targetName: "Russian", targetNative: "Русский"
        ).withSource(lang: "EN", name: "English"),
        TranslationProbeItem(
            id: "lower-en-ru", source: "Good morning.", reference: "Доброе утро.",
            targetLang: "ru", targetName: "Russian", targetNative: "Русский"
        ).withSource(lang: "en", name: "English"),
        TranslationProbeItem(
            id: "upper-zh-en", source: "今天天气很好。", reference: "The weather is very nice today.",
            targetLang: "EN", targetName: "English", targetNative: "English"
        ).withSource(lang: "ZH", name: "Chinese"),
    ]

    @Test("TranslationBenchmarkAdapter ignores whitespace-only pairs/locales filters and normalizes mixed-case langPair metric keys (#920)")
    func whitespacePairsFilterAndMixedCaseLangPairMetrics() async throws {
        let items = Self.mixedCaseProbeItems
        let tmp = FileManager.default.temporaryDirectory.appending(path: "hymt3-ws-case-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let lines = try items.map { String(decoding: try JSONEncoder().encode($0), as: UTF8.self) }
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: tmp)

        let bySource = Dictionary(uniqueKeysWithValues: items.map { ($0.source, $0.reference) })
        let endpoint = BenchmarkEndpoint(baseURL: URL(string: "http://127.0.0.1:8080")!) { req in
            let obj = (req.body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }) ?? [:]
            let msgs = (obj["messages"] as? [[String: Any]]) ?? []
            let replyText = bySource[(msgs.last?["content"] as? String) ?? ""] ?? ""
            let body = try JSONSerialization.data(withJSONObject: [
                "choices": [["message": ["role": "assistant", "content": replyText]]],
                "usage": ["prompt_tokens": 16, "completion_tokens": 10],
            ])
            return BenchmarkHTTPResponse(body: body, ttftMs: 5, totalMs: 15)
        }

        let yamlURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "docs/examples/compose/translate.yaml")
        let spec = try ComposeFile.parse(
            try String(contentsOf: yamlURL, encoding: .utf8),
            file: yamlURL.path,
            context: ComposeContext(memoryGB: 24, chip: "Apple M4 Pro").with(base: yamlURL.path)
        )
        let task = BenchmarkTaskSpec(
            adapter: "basalt:translation", dataset: tmp.path, target: "model:gemma",
            params: ["mode": .string("full"), "qe_mode": .string("proxy"), "pairs": .string("   "), "locales": .string(" , ")]
        )
        let adapter = try #require(BenchmarkAdapterRegistry.standard.adapter(for: "basalt:translation"))
        let out = try await adapter.run(context: BenchmarkTaskContext(
            spec: spec, suiteName: "hymt3", task: task, defaults: BenchmarkDefaultsSpec(), endpoint: endpoint
        ))
        #expect(out.samples.count == 3)
        #expect((out.metrics["chrf_pp_en_ru"] ?? 0) > 99.0 && (out.metrics["chrf_pp_zh_en"] ?? 0) > 99.0)
        #expect(out.metrics["chrf_pp_EN_RU"] == nil && out.metrics["chrf_pp_ZH_EN"] == nil)
    }
}
