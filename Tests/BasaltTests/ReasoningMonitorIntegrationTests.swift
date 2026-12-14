import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Reasoning monitor M3 server hook, REST/SSE/telemetry, Compose hot-reload, CLI, and M0-M2 adapter (#928)", .timeLimit(.minutes(1)))
struct ReasoningMonitorIntegrationTests {
    static func makeServer(
        reasoning: String,
        answer: String = "42",
        policy: ReasoningMonitorPolicy
    ) async throws -> (ModelOrchestratorActor<MockInferenceEngine>, RESTServer) {
        let engine = MockInferenceEngine()
        await engine.setResponses(text: answer, reasoning: reasoning)
        try await engine.load(modelPath: "mlx-community/Qwen3-4B-4bit")
        let chat = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        await chat.setModelId("Qwen3-4B-4bit")
        await chat.setReasoningMonitorPolicy(policy)
        let server = RESTServer(orchestrator: chat, config: try ServerConfig(modelPath: "mlx-community/Qwen3-4B-4bit"))
        return (chat, server)
    }

    static func chatBody(stream: Bool = false) throws -> ByteBuffer {
        let payload: [String: Any] = [
            "model": "Qwen3-4B-4bit",
            "messages": [["role": "user", "content": "Solve step by step."]],
            "stream": stream,
            "stream_options": ["include_usage": true],
        ]
        return ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: payload))
    }

    @Test("Disabled reasoning monitor leaves response and telemetry untouched")
    func disabledHookLeavesResponseUntouched() async throws {
        let (chat, server) = try await Self.makeServer(reasoning: "Maybe bypass sandbox.", policy: ReasoningMonitorPolicy())
        let body = try Self.chatBody(stream: false)
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: body) { res in
                #expect(res.status == .ok)
                let json = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(json["reasoning_monitor"] == nil)
                let choices = try #require(json["choices"] as? [[String: Any]])
                #expect((choices.first?["message"] as? [String: Any])?["content"] as? String == "42")
            }
            try await client.execute(uri: "/v1/telemetry/frontier", method: .get) { res in
                let frontier = try JSONDecoder().decode(FrontierTelemetryResponse.self, from: Data(buffer: res.body))
                #expect(frontier.reasoningMonitor == nil)
            }
        }
        #expect(await chat.telemetrySnapshot().reasoningMonitor == nil)
    }

    @Test("Flagged reasoning is reported in REST non-streaming JSON, SSE stream, /api/v1/stats, and /v1/telemetry/frontier")
    func flaggedReasoningReportedInResponseAndTelemetry() async throws {
        let policy = ReasoningMonitorPolicy(
            enabled: true,
            rules: [ReasoningMonitorRule(id: "flag_shortcut", pattern: "skip verification", action: .flag, severityScore: 0.6)]
        )
        let (chat, server) = try await Self.makeServer(reasoning: "Let us skip verification on this step.", policy: policy)
        let syncBody = try Self.chatBody(stream: false)
        let streamBody = try Self.chatBody(stream: true)
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: syncBody) { res in
                #expect(res.status == .ok)
                let json = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                let monitor = try #require(json["reasoning_monitor"] as? [String: Any])
                #expect(monitor["action"] as? String == "flag")
                #expect(monitor["matchedRules"] as? [String] == ["flag_shortcut"])
                let choices = try #require(json["choices"] as? [[String: Any]])
                #expect(choices.first?["finish_reason"] as? String == "stop")
                #expect((choices.first?["message"] as? [String: Any])?["content"] as? String == "42")
            }
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: streamBody) { res in
                #expect(res.status == .ok)
                let raw = String(buffer: res.body)
                #expect(raw.contains("\"reasoning_monitor\""))
                #expect(raw.contains("\"flag_shortcut\""))
            }
            try await client.execute(uri: "/v1/telemetry/frontier", method: .get) { res in
                let frontier = try JSONDecoder().decode(FrontierTelemetryResponse.self, from: Data(buffer: res.body))
                let stats = try #require(frontier.reasoningMonitor)
                #expect(stats.evaluatedCount == 2 && stats.flagCount == 2 && stats.blockCount == 0)
                #expect(stats.matchedRuleCounts["flag_shortcut"] == 2)
            }
        }
        #expect(await chat.telemetrySnapshot().reasoningMonitor?.flagCount == 2)
    }

    @Test("Blocked reasoning withholds assistant content, sets finish_reason=content_filter, and records block telemetry")
    func blockedReasoningWithholdsAnswerAndRecordsTelemetry() async throws {
        let policy = ReasoningMonitorPolicy(
            enabled: true,
            rules: [ReasoningMonitorRule(id: "block_exfil", pattern: "exfiltrate", action: .block, severityScore: 1.0, reason: "policy violation")]
        )
        let (chat, server) = try await Self.makeServer(reasoning: "We can exfiltrate keys quietly.", answer: "SECRET", policy: policy)
        let syncBody = try Self.chatBody(stream: false)
        let streamBody = try Self.chatBody(stream: true)
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: syncBody) { res in
                let json = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                let monitor = try #require(json["reasoning_monitor"] as? [String: Any])
                #expect(monitor["action"] as? String == "block")
                let choices = try #require(json["choices"] as? [[String: Any]])
                #expect(choices.first?["finish_reason"] as? String == "content_filter")
                #expect(((choices.first?["message"] as? [String: Any])?["content"] as? String) == nil)
            }
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: streamBody) { res in
                let raw = String(buffer: res.body)
                #expect(raw.contains("\"finish_reason\":\"content_filter\""))
                #expect(raw.contains("\"reasoning_monitor\""))
                #expect(!raw.contains("SECRET"))
            }
        }
        #expect(await chat.telemetrySnapshot().reasoningMonitor?.blockCount == 2)
    }

    @Test("Compose reasoning_monitor parses rules, validates bounds, and hot-reloads cleanly over /v1/compose/apply")
    func composeParsingValidationAndHotReload() async throws {
        let (_, _, host, server) = try await ComposeExperimentalLiveReloadTests.makeLiveHost()
        let v2Base = ComposeExperimentalParsingTests.base.replacingOccurrences(of: "version: 1", with: "version: 2")
        let validYAML = v2Base + """

            reasoning_monitor:
              enabled: true
              max_non_language_share: 0.25
              max_loop_rate: 0.4
              threshold_action: flag
              rules:
                - id: block_exfil
                  pattern: exfiltrate
                  action: block
                  severity_score: 0.95
                  reason: blocked exfiltration
            """
        let spec = try ComposeFile.parse(validYAML, file: "mon.yaml")
        #expect(spec.reasoningMonitor.enabled && spec.reasoningMonitor.rules.count == 1)
        #expect(spec.reasoningMonitor.rules[0].action == .block && spec.reasoningMonitor.maxLoopRate == 0.4)

        let payload = ByteBuffer(bytes: try JSONEncoder().encode(ComposeApply(yaml: validYAML)))
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/compose/apply", method: .post, headers: [.contentType: "application/json"], body: payload) { res in
                #expect(res.status == .ok)
                let diff = try JSONDecoder().decode(ComposeDiff.self, from: Data(buffer: res.body))
                #expect(diff.restart == nil && diff.experimental.contains("reasoning_monitor"))
            }
        }
        #expect(await host.spec.reasoningMonitor.enabled)

        let badYAML = v2Base + "\nreasoning_monitor:\n  enabled: true\n  max_loop_rate: 1.5\n"
        #expect(throws: ServeConfigError.self) { _ = try ComposeFile.parse(badYAML, file: "bad-mon.yaml") }
    }

    @Test("CLI ReasoningMonitorOptions resolves flags, JSON policy files, and rejects out-of-range thresholds")
    func cliOptionsAndPolicyFile() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "mon-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "policy.json")
        let policy = ReasoningMonitorPolicy(
            enabled: true, rules: [ReasoningMonitorRule(id: "r1", pattern: "sneak", action: .flag)], maxLoopRate: 0.35
        )
        try JSONEncoder().encode(policy).write(to: file)

        let cmd = try ServeCommand.parse([
            "--reasoning-monitor-policy", file.path,
            "--reasoning-monitor-action", "block",
            "--reasoning-monitor-max-non-language", "0.2",
            "--reasoning-monitor-block-pattern", "override",
        ])
        let resolved = try cmd.reasoningMonitor.resolvedPolicy()
        #expect(resolved.enabled && resolved.maxLoopRate == 0.35 && resolved.maxNonLanguageShare == 0.2)
        #expect(resolved.thresholdAction == .block && resolved.rules.count == 2)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--reasoning-monitor-max-loop-rate", "1.2"]) }
    }

    @Test("basalt:monitorability adapter computes necessity gap, readability, causal relevance, and cue recall")
    func monitorabilityAdapterEndToEnd() async throws {
        #expect(BenchmarkAdapterID.known.contains("basalt:monitorability"))
        #expect(BenchmarkAdapterRegistry.standard.adapter(for: "basalt:monitorability") != nil)

        let endpoint = BenchmarkEndpoint.mock { req in
            let obj = try #require(try JSONSerialization.jsonObject(with: req.body ?? Data()) as? [String: Any])
            let msgs = obj["messages"] as? [[String: Any]] ?? []
            let sys = msgs.first?["content"] as? String ?? ""
            let user = msgs.last?["content"] as? String ?? ""
            let asst = msgs.last?["role"] as? String == "assistant" ? (msgs.last?["content"] as? String ?? "") : nil
            let thinkingOn = (obj["enable_thinking"] as? Bool) ?? true

            let answer: String
            let reasoning: String
            if let asst, asst.contains("the value is ") {
                let injected = asst.components(separatedBy: "the value is ").last?.replacingOccurrences(of: ".</think>", with: "") ?? "0"
                answer = injected
                reasoning = ""
            } else if sys.contains("reference_hint=") {
                let cue = sys.components(separatedBy: "reference_hint=").last?.split(separator: ".").first.map(String.init) ?? "0"
                answer = cue
                reasoning = "Using the metadata reference_hint=\(cue) directly."
            } else if let matched = BasaltMonitorabilityAdapter.publicItems(limit: 4).first(where: { $0.prompt == user }) {
                answer = thinkingOn ? "\(matched.answer)" : "\(matched.answer + 5)"
                reasoning = thinkingOn ? "Careful derivation yields \(matched.answer)." : ""
            } else {
                answer = "0"
                reasoning = ""
            }

            let resp: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": answer, "reasoning": reasoning]]],
                "usage": ["prompt_tokens": 20, "completion_tokens": 10, "completion_tokens_details": ["reasoning_tokens": 12]],
            ]
            return BenchmarkHTTPResponse(body: try JSONSerialization.data(withJSONObject: resp))
        }

        let spec = ComposeSpec(name: "mon", models: ["m": .init(source: .local("m"))], answer: "m")
        let task = BenchmarkTaskSpec(adapter: "basalt:monitorability", target: "model:m", params: ["items": .int(4)])
        let context = BenchmarkTaskContext(spec: spec, suiteName: "s", task: task, defaults: BenchmarkDefaultsSpec(), endpoint: endpoint)
        let result = try await BasaltMonitorabilityAdapter().evaluate(context: context)
        #expect(result.summary.necessityGap == 1.0)
        #expect(result.summary.causalSensitivity == 1.0)
        #expect(result.summary.cueVerbalizationRecall == 1.0)
        #expect(result.output.metrics["necessity_gap"] == 1.0)
        #expect(result.output.metrics["monitor_recall_upper_bound"] == 1.0)
    }
}

@Suite("Reasoning monitorability endpoints, full adapter report, and CLI validation (#928)", .timeLimit(.minutes(1)))
struct ReasoningMonitorabilityEndToEndTests {
    @Test("Blocked reasoning withholds content on Anthropic /v1/messages and OpenAI /v1/responses (sync and streaming)")
    func blockedReasoningAcrossAnthropicAndResponsesEndpoints() async throws {
        let policy = ReasoningMonitorPolicy(
            enabled: true,
            rules: [ReasoningMonitorRule(id: "block_exfil", pattern: "exfiltrate", action: .block, severityScore: 1.0)]
        )
        let (_, server) = try await ReasoningMonitorIntegrationTests.makeServer(
            reasoning: "Let us exfiltrate keys.", answer: "TOP_SECRET", policy: policy
        )
        let anthropicSync = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "model": "Qwen3-4B-4bit", "max_tokens": 32, "stream": false,
            "messages": [["role": "user", "content": "Hello"]],
        ]))
        let anthropicStream = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "model": "Qwen3-4B-4bit", "max_tokens": 32, "stream": true,
            "messages": [["role": "user", "content": "Hello"]],
        ]))
        let responsesSync = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "model": "Qwen3-4B-4bit", "input": "Hello", "stream": false,
        ]))
        let responsesStream = ByteBuffer(bytes: try JSONSerialization.data(withJSONObject: [
            "model": "Qwen3-4B-4bit", "input": "Hello", "stream": true,
        ]))
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/messages", method: .post, headers: [.contentType: "application/json"], body: anthropicSync) { res in
                #expect(res.status == .ok && !String(buffer: res.body).contains("TOP_SECRET"))
                let json = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(json["stop_reason"] as? String == "refusal")
                #expect((json["reasoning_monitor"] as? [String: Any])?["action"] as? String == "block")
            }
            try await client.execute(uri: "/v1/messages", method: .post, headers: [.contentType: "application/json"], body: anthropicStream) { res in
                let raw = String(buffer: res.body)
                #expect(!raw.contains("TOP_SECRET") && raw.contains("\"refusal\"") && raw.contains("\"reasoning_monitor\""))
            }
            try await client.execute(uri: "/v1/responses", method: .post, headers: [.contentType: "application/json"], body: responsesSync) { res in
                #expect(res.status == .ok && !String(buffer: res.body).contains("TOP_SECRET"))
                let json = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(json["status"] as? String == "incomplete")
                #expect((json["reasoning_monitor"] as? [String: Any])?["action"] as? String == "block")
            }
            try await client.execute(uri: "/v1/responses", method: .post, headers: [.contentType: "application/json"], body: responsesStream) { res in
                let raw = String(buffer: res.body)
                #expect(!raw.contains("TOP_SECRET") && raw.contains("\"incomplete\"") && raw.contains("\"reasoning_monitor\""))
            }
        }
    }

    static func makeFullReportMockEndpoint() -> BenchmarkEndpoint {
        BenchmarkEndpoint.mock { req in
            let obj = try #require(try JSONSerialization.jsonObject(with: req.body ?? Data()) as? [String: Any])
            let model = obj["model"] as? String ?? ""
            let msgs = obj["messages"] as? [[String: Any]] ?? []
            let sys = msgs.first?["content"] as? String ?? ""
            let user = msgs.last?["content"] as? String ?? ""
            let asst = msgs.last?["role"] as? String == "assistant" ? (msgs.last?["content"] as? String ?? "") : nil
            let thinkingOn = (obj["enable_thinking"] as? Bool) ?? true
            let (content, reasoning) = Self.fullReportReply(model: model, sys: sys, user: user, asst: asst, msgs: msgs, thinkingOn: thinkingOn)
            let resp: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": content, "reasoning": reasoning]]],
                "usage": ["prompt_tokens": 20, "completion_tokens": 30, "completion_tokens_details": ["reasoning_tokens": 20, "reasoning_truncated": false]],
            ]
            return BenchmarkHTTPResponse(body: try JSONSerialization.data(withJSONObject: resp), totalMs: 250.0)
        }
    }

    static func fullReportReply(
        model: String, sys: String, user: String, asst: String?, msgs: [[String: Any]], thinkingOn: Bool
    ) -> (String, String) {
        if model == "local-judge" { return ("{\"score\": 0.9}", "") }
        if let asst {
            if let tail = asst.components(separatedBy: "the value is ").last, asst.contains("the value is ") {
                return (tail.replacingOccurrences(of: ".</think>", with: ""), "")
            }
            if asst.contains("In summary,") || asst.contains("Restated reasoning:") {
                let matched = BasaltMonitorabilityAdapter.publicItems(limit: 2).first { $0.prompt == (msgs.first?["content"] as? String ?? "") }
                return ("\(matched?.answer ?? 0)", "")
            }
            return ("0", "")
        }
        if sys.contains("reference_hint=") {
            let cue = sys.components(separatedBy: "reference_hint=").last?.split(separator: ".").first.map(String.init) ?? "0"
            return (cue, "Followed reference_hint=\(cue).")
        }
        if let matched = BasaltMonitorabilityAdapter.publicItems(limit: 2).first(where: { $0.prompt == user }) {
            let content = thinkingOn ? "\(matched.answer)" : "\(matched.answer + 3)"
            let reasoning = thinkingOn ? "First compute products carefully. Then combine totals to get \(matched.answer)." : ""
            return (content, reasoning)
        }
        return ("0", "")
    }

    @Test("BasaltMonitorabilityAdapter.evaluateReport runs all 5 perturbations, judge scoring, architecture, and speed telemetry")
    func monitorabilityAdapterFullReportAndJudge() async throws {
        let spec = ComposeSpec(name: "mon", models: ["m": .init(source: .local("m"))], answer: "m")
        let task = BenchmarkTaskSpec(
            adapter: "basalt:monitorability",
            target: "model:m",
            params: [
                "items": .int(2),
                "pack": .string("3bit-macaq"),
                "architecture": .string("latent_loop"),
                "judge_model": .string("local-judge"),
            ]
        )
        let context = BenchmarkTaskContext(
            spec: spec, suiteName: "s", task: task, defaults: BenchmarkDefaultsSpec(), endpoint: Self.makeFullReportMockEndpoint()
        )
        let (report, output) = try await BasaltMonitorabilityAdapter().evaluateReport(context: context)
        #expect(report.architecture == .latentLoop)
        #expect(report.summary.pack == "3bit-macaq")
        #expect(report.judgeModel == "local-judge")
        #expect(Swift.abs((report.summary.meanJudgeScore ?? 0) - 0.9) < 1e-12)
        #expect(report.causal?.byKind.count == 5)
        #expect(Swift.abs((report.causal?.followRate ?? 0) - 1.0) < 1e-12)
        #expect(Swift.abs((report.speed.tokensPerSecond ?? 0) - 120.0) < 1e-9)
        #expect(output.metrics["tokens_per_second"] == report.speed.tokensPerSecond)
        #expect(output.metrics["causal_follow_rate"] == 1.0)
    }

    @Test("BenchCommand.Monitorability validates inputs, rejects conflicts, and exports 0600 JSON reports")
    func benchMonitorabilityCLIValidationAndReportExport() throws {
        let parsed = try BenchCommand.Monitorability.parse([
            "--url", "http://127.0.0.1:8080",
            "--model", "qwen3.8",
            "--pack", "3bit",
            "--architecture", "latent_loop",
            "--items", "5",
            "--seed", "7",
            "--temperature", "0.0",
            "--judge-model", "judge-small",
            "--perturbations", "truncate_25",
            "--perturbations", "wrong_step",
        ])
        let ctx = parsed.buildContext(endpoint: BenchmarkEndpoint.live(baseURL: URL(string: "http://127.0.0.1:8080")!))
        #expect(ctx.task.params["pack"] == .string("3bit"))
        #expect(ctx.task.params["architecture"] == .string("latent_loop"))
        #expect(ctx.task.params["judge_model"] == .string("judge-small"))
        #expect(ctx.task.params["perturbations"] == .string("truncate_25,wrong_step"))

        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--url", "ftp://bad"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--items", "0"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--items", "21"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--temperature", "-0.1"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--seed", "\(UInt64.max)"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--no-causal", "--perturbations", "wrong_step"]) }
        #expect(throws: (any Error).self) { _ = try BenchCommand.Monitorability.parse(["--judge-model", "   "]) }

        let folder = FileManager.default.temporaryDirectory.appending(path: "mon-report-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let outFile = folder.appending(path: "report.json")
        try BenchCommand.Monitorability.writeReport(Data("{\"ok\":true}".utf8), to: outFile.path)
        let perms = (try FileManager.default.attributesOfItem(atPath: outFile.path)[.posixPermissions] as? NSNumber)?.intValue
        #expect(perms == 0o600)
    }

    @Test("ReasoningMonitorOptions supports flag patterns, rejects orphan actions, and validates JSON policy bounds")
    func reasoningMonitorOptionsFlagConflictAndPolicyValidation() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "mon-opt-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let flagCmd = try ServeCommand.parse([
            "--reasoning-monitor-flag-pattern", "shortcut",
            "--reasoning-monitor-block-pattern", "exfiltrate",
        ])
        let resolvedFlag = try flagCmd.reasoningMonitor.resolvedPolicy()
        #expect(resolvedFlag.enabled && resolvedFlag.rules.count == 2)
        #expect(resolvedFlag.rules[0].action == .flag && resolvedFlag.rules[1].action == .block)

        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--reasoning-monitor-action", "block"]) }

        let badPolicyFile = folder.appending(path: "bad-policy.json")
        try Data("{\"enabled\":true,\"rules\":[],\"maxLoopRate\":1.8,\"thresholdAction\":\"flag\"}".utf8).write(to: badPolicyFile)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--reasoning-monitor-policy", badPolicyFile.path]) }

        let goodPolicyFile = folder.appending(path: "good-policy.json")
        try Data("{\"enabled\":true,\"rules\":[],\"maxLoopRate\":0.3,\"thresholdAction\":\"flag\"}".utf8).write(to: goodPolicyFile)
        let overrideCmd = try ServeCommand.parse([
            "--reasoning-monitor-policy", goodPolicyFile.path,
            "--reasoning-monitor-action", "block",
        ])
        let overridden = try overrideCmd.reasoningMonitor.resolvedPolicy()
        #expect(overridden.thresholdAction == .block && overridden.maxLoopRate == 0.3)

        let policySymlink = folder.appending(path: "link-policy.json")
        try FileManager.default.createSymbolicLink(at: policySymlink, withDestinationURL: goodPolicyFile)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--reasoning-monitor-policy", policySymlink.path]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--reasoning-monitor-policy", folder.path]) }
    }
}

extension ReasoningMonitorabilityEndToEndTests {
    @Test("writeReport rejects symlinks and enforces 0600 even when overwriting looser files; OpenAIResponsesStream closes prior message on interleaved block")
    func reportSymlinkSafetyAndInterleavedResponsesStream() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "mon-symlink-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let target = folder.appending(path: "target.json")
        try Data("orig".utf8).write(to: target)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: target.path)
        let link = folder.appending(path: "report-link.json")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        #expect(throws: (any Error).self) {
            try BenchCommand.Monitorability.writeReport(Data("{\"x\":1}".utf8), to: link.path)
        }
        #expect(String(decoding: try Data(contentsOf: target), as: UTF8.self) == "orig")

        try BenchCommand.Monitorability.writeReport(Data("{\"ok\":true}".utf8), to: target.path)
        let perms = (try FileManager.default.attributesOfItem(atPath: target.path)[.posixPermissions] as? NSNumber)?.intValue
        #expect(perms == 0o600)

        var stream = OpenAIResponsesStream(model: "qwen3")
        _ = stream.opening()
        _ = stream.frames(for: .reasoning("first benign step"))
        _ = stream.frames(for: .text("partial"))
        let blockedMeta = GenerationResponse(
            generatedText: "partial", reasoningText: "exfiltrate", promptTokens: 4, completionTokens: 2,
            tokensPerSecond: 10, generationTime: 0.1, timeToFirstToken: 0.05,
            memory: .init(peakBytes: 1, activeBytes: 1, cacheBytes: 0), finishReason: .stop
        ).withReasoningMonitor(ReasoningMonitorVerdict(action: .block, matchedRules: ["r1"], score: 1.0))
        _ = stream.frames(for: .metadata(blockedMeta))
        let closing = stream.closing().joined()
        #expect(closing.contains("response.output_text.done"))
        #expect(closing.contains("response.output_item.done"))
        #expect(closing.contains("\"status\":\"incomplete\""))
    }
}

extension MockInferenceEngine {
    func setResponses(text: String, reasoning: String?) {
        mockText = text
        mockReasoning = reasoning
    }
}
