import ArgumentParser
import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("SHAP-RM CLI, REST /v1/xray/reward-shap, and MCP reward_shap surfaces (#1179)", .serialized)
struct RewardSHAPSurfaceTests {
    @Test("basalt xray reward-shap CLI parses options, builds valid requests, formats reports, and rejects conflicts")
    func cliParsingConflictsAndFormatter() throws {
        let parsed = try #require(try XrayCommand.parseAsRoot([
            "reward-shap", "org/model",
            "--prompt", "User: Hello.",
            "--response", "First sentence. Second sentence.",
            "--source", "implicit_dpo",
            "--granularity", "span",
            "--estimator", "faith_shap",
            "--baseline", "mask",
            "--samples", "12",
            "--seed", "7",
            "--max-seq-len", "256",
            "--batch-size", "2",
            "--dpo-beta", "0.2",
            "--top-k", "5",
            "--span", "First", "Second",
            "--json",
        ]) as? XrayCommand.RewardSHAP)
        let request = try parsed.buildRequest()
        #expect(request.source == .implicitDPO && request.granularity == .span && request.estimator == .faithSHAP)
        #expect(request.baseline == .mask && request.samples == 12 && request.spans == ["First", "Second"] && parsed.json)

        for invalidArgs in [
            ["reward-shap", "m", "--prompt", "p", "--response", "r", "--source", "implicit_dpo", "--head-path", "/tmp/h"],
            ["reward-shap", "m", "--prompt", "p", "--response", "r", "--source", "reward_head"],
            ["reward-shap", "m", "--prompt", "p", "--response", "r", "--granularity", "sentence", "--span", "r"],
            ["reward-shap", "m", "--prompt", "p", "--response", "r", "--estimator", "paired_kernel", "--samples", "9"],
            ["reward-shap", "m", "--prompt", "p", "--response", "r", "--top-k", "200"],
        ] {
            do {
                _ = try XrayCommand.parseAsRoot(invalidArgs)
                Issue.record("Expected validation error for \(invalidArgs)")
            } catch {
                #expect(XrayCommand.exitCode(for: error) == .validationFailure)
            }
        }

        let sol = ShapleySolution(
            estimator: .faithSHAP, baselineValue: 0.1, fullValue: 1.3, mainEffects: [0.5, 0.4],
            pairwiseInteractions: [ShapleyPairwiseInteraction(first: 0, second: 1, value: 0.3)]
        ).withDiagnostics(efficiencyError: 0, rSquared: 1, coalitionCount: 4)
        let segs = [
            RewardSHAPSegment(index: 0, segment: DialogueSegment(section: .prompt, label: "p0", role: "user", text: "Hello"), tokenRange: 0 ..< 2, shapleyValue: 0.5, rank: 1),
            RewardSHAPSegment(index: 1, segment: DialogueSegment(section: .response, label: "r0", role: "assistant", text: "World"), tokenRange: 2 ..< 4, shapleyValue: 0.4, rank: 2),
        ]
        let report = RewardSHAPReport(
            request: request, solution: sol, tokenSequenceLength: 4, segments: segs,
            interactions: [RewardSHAPInteraction(firstIndex: 0, secondIndex: 1, firstLabel: "p0", secondLabel: "r0", interactionValue: 0.3)],
            topConcepts: [RewardConceptContribution(featureIndex: 4, activation: 1.0, weight: 0.5, contribution: 0.5, label: "helpful")]
        )
        let rendered = XrayFormatter.formatRewardSHAP(report)
        #expect(rendered.contains("SHAP-RM Reward Attribution"))
        #expect(rendered.contains("Top Pairwise Interactions"))
        #expect(rendered.contains("Top Monosemantic Concepts"))
    }

    @Test("REST /v1/xray/reward-shap enforces 401/403 auth, research gating, 413 body cap, 400 validation, and allowedRoots containment")
    func restAuthGatingBodyLimitAndPathPolicy() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let authConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-secret", id: "tenant")])
        )
        let authApp = Application(router: RESTServer(orchestrator: orchestrator, config: authConfig).withResearchTools(true).makeRouter())
        let minimalJSON = #"{"prompt":"User: Hi.","response":"Hello there."}"#

        try await authApp.test(.router) { client in
            for path in ["/v1/xray/reward-shap", "/api/v1/xray/reward-shap"] {
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: minimalJSON)) {
                    #expect($0.status == .unauthorized)
                }
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json", .authorization: "Bearer tenant-secret"], body: ByteBuffer(string: minimalJSON)) {
                    #expect($0.status == .forbidden)
                }
            }
            try await client.execute(uri: "/v1/xray/reward-shap", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"], body: ByteBuffer(string: minimalJSON)) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(RewardSHAPReport.self, from: Data(res.body.readableBytesView))
                #expect(report.source == .implicitDPO && report.efficiencyError < 1e-5)
            }
            let oversized = "{\"prompt\":\"" + String(repeating: "x", count: XrayController.rewardSHAPBodyLimit + 1024) + "\",\"response\":\"ok\"}"
            try await client.execute(uri: "/v1/xray/reward-shap", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"], body: ByteBuffer(string: oversized)) {
                #expect($0.status == .contentTooLarge)
            }
            try await client.execute(uri: "/v1/xray/reward-shap", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"], body: ByteBuffer(string: "{bad json")) {
                #expect($0.status == .badRequest)
            }
            let outsideBody = #"{"prompt":"hi","response":"ok","source":"reward_head","headPath":"/etc/hosts"}"#
            try await client.execute(uri: "/v1/xray/reward-shap", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"], body: ByteBuffer(string: outsideBody)) {
                #expect($0.status == .badRequest)
            }
        }

        let disabledApp = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3")).makeRouter())
        try await disabledApp.test(.router) { client in
            try await client.execute(uri: "/v1/xray/reward-shap", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: minimalJSON)) {
                #expect($0.status == .forbidden)
            }
        }
    }

    @Test("RewardSHAPPathPolicy fails closed on empty allowedRoots, symlinks, and escapes while allowing valid heads inside root")
    func pathPolicyContainmentAndSymlinks() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-policy-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let allowed = scratch.appending(component: "allowed")
        let outside = scratch.appending(component: "outside")
        try FileManager.default.createDirectory(at: allowed, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        let insideHead = allowed.appending(component: "head")
        try FileManager.default.createDirectory(at: insideHead, withIntermediateDirectories: true)
        let linkInside = allowed.appending(component: "link")
        try FileManager.default.createSymbolicLink(at: linkInside, withDestinationURL: outside)

        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPPathPolicy.validateHeadPath(insideHead.path, allowedRoots: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPPathPolicy.validateHeadPath(outside.path, allowedRoots: [allowed])
        }
        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPPathPolicy.validateHeadPath(linkInside.path, allowedRoots: [allowed])
        }
        let validated = try RewardSHAPPathPolicy.validateHeadPath(insideHead.path, allowedRoots: [allowed])
        #expect(validated == insideHead.resolvingSymlinksInPath().standardizedFileURL.path)
    }

    @Test("MCP reward_shap descriptor, argument parser, research-tools gating, and live TinyModel execution")
    func mcpRewardSHAPDispatch() async throws {
        let descriptor = MCPToolCatalog.rewardSHAPDescriptor
        #expect(descriptor.name == "reward_shap")
        #expect(MCPToolCatalog.rewardSHAPToolDefinition.parametersJSON != nil)

        #expect(throws: MCPFailure.self) {
            _ = try RewardSHAPRequest(mcp: ["prompt": "p", "response": "r", "source": "bogus"])
        }
        #expect(throws: MCPFailure.self) {
            _ = try RewardSHAPRequest(mcp: ["prompt": "p", "response": "r", "source": "implicit_dpo", "headPath": "/tmp/x"])
        }

        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)

        let lockedOut = OutputCapturer()
        let lockedServer = MCPServer(orchestrator: orchestrator) { lockedOut.capture($0) }
        await lockedServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"reward_shap","arguments":{"prompt":"User: Hi.","response":"Hello."}}}"#)
        #expect(lockedOut.lines.first?.contains("-32601") == true)

        let openOut = OutputCapturer()
        let openServer = MCPServer(orchestrator: orchestrator) { openOut.capture($0) }.withResearchTools(true)
        await openServer.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"reward_shap","arguments":{"prompt":"User: Hi.","response":"First sentence. Second sentence.","estimator":"exact"}}}"#)
        await openServer.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"reward_shap","arguments":{"prompt":"User: Hi.","response":"Hello.","source":"reward_head","headPath":"/etc/hosts"}}}"#)
        #expect(openOut.lines.count == 2)
        #expect(openOut.lines[0].contains("\"result\"") && openOut.lines[0].contains("efficiencyError"))
        #expect(openOut.lines[1].contains("\"error\""))
    }
}

extension RewardSHAPSurfaceTests {
    @Test("RewardSHAPPathPolicy checks containment before open, expands configuredRoots, and avoids FIFO hang with O_NONBLOCK")
    func containmentBeforeOpenConfiguredRootsAndFIFO() throws {
        let roots = RewardSHAPPathPolicy.configuredRoots(
            environment: ["BASALT_REWARD_HEAD_ROOTS": " ~/heads :  : /tmp/other-heads "]
        )
        #expect(roots.count == 2)
        #expect(roots[0].path == ("~/heads" as NSString).expandingTildeInPath)
        #expect(roots[1].path == "/tmp/other-heads")

        let scratch = FileManager.default.temporaryDirectory.appending(path: "shap-rm-containment-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let allowed = scratch.appending(component: "allowed")
        let outside = scratch.appending(component: "outside")
        try FileManager.default.createDirectory(at: allowed, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)

        let outsideFIFO = outside.appending(component: "pipe")
        let insideFIFO = allowed.appending(component: "pipe")
        #expect(Darwin.mkfifo(outsideFIFO.path, 0o600) == 0)
        #expect(Darwin.mkfifo(insideFIFO.path, 0o600) == 0)

        let outsideMissing = outside.appending(component: "does-not-exist")
        var fifoMessage = ""
        var missingMessage = ""
        do {
            _ = try RewardSHAPPathPolicy.validateHeadPath(outsideFIFO.path, allowedRoots: [allowed])
            Issue.record("Expected containment failure for outside FIFO")
        } catch {
            fifoMessage = error.localizedDescription
        }
        do {
            _ = try RewardSHAPPathPolicy.validateHeadPath(outsideMissing.path, allowedRoots: [allowed])
            Issue.record("Expected containment failure for outside missing path")
        } catch {
            missingMessage = error.localizedDescription
        }
        #expect(fifoMessage == missingMessage)
        #expect(fifoMessage.contains("must reside inside an allowed root"))

        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPPathPolicy.validateHeadPath(insideFIFO.path, allowedRoots: [allowed])
        }
        #expect(throws: BasaltError.self) {
            _ = try RewardSHAPHeadLoader.loadScalarProjectionHead(from: insideFIFO.path, expectedHiddenDim: 64)
        }
    }

    @Test("DialogueSegmenter rejects custom spans that jump backward from response into prompt")
    func outOfOrderCustomSpanRejection() throws {
        let ordered = try DialogueSegmenter.segmentWithContext(
            prompt: "Alpha Beta",
            response: "Gamma Delta",
            granularity: .span,
            customSpans: ["Beta", "Gamma"]
        )
        #expect(ordered.segments.count == 2)
        #expect(ordered.segments[0].section == .prompt && ordered.segments[1].section == .response)

        #expect(throws: BasaltError.self) {
            _ = try DialogueSegmenter.segmentWithContext(
                prompt: "Alpha Beta",
                response: "Gamma Delta",
                granularity: .span,
                customSpans: ["Gamma", "Beta"]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try DialogueSegmenter.segmentWithContext(
                prompt: "Alpha Beta",
                response: "Gamma Delta",
                granularity: .span,
                customSpans: ["Delta", "Gamma"]
            )
        }
    }
}
