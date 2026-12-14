import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("PolySHAP, OddSHAP, ProxySHAP+MSR TinyModel, CLI, REST, and MCP Integration (#1180)", .serialized)
struct ExplainInteractionsIntegrationTests {
    private static func makeInlineBilinearGame() -> InlineCoalitionGameSpec {
        var observations: [CoalitionObservation] = []
        for bits in 0 ..< 8 {
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: 3)
            let x0 = mask.contains(0) ? 1.0 : 0.0
            let x1 = mask.contains(1) ? 1.0 : 0.0
            let x2 = mask.contains(2) ? 1.0 : 0.0
            let val = 0.5 + 1.0 * x0 - 0.5 * x1 + 2.0 * x0 * x1 + 0.75 * x2
            let w = (bits == 0 || bits == 7) ? 0.0 : LogCombinatorics.shapleyKernelWeight(featureCount: 3, size: mask.count)
            observations.append(CoalitionObservation(mask: mask, value: val, weight: w))
        }
        return InlineCoalitionGameSpec(featureCount: 3, featureLabels: ["a", "b", "c"], observations: observations)
    }

    @Test("TinyModel.qwen3 runs PolySHAP, OddSHAP, and ProxySHAP+MSR across objectives deterministically (#228)")
    func tinyQwen3InteractionMethodsAndObjectives() async throws {
        let engine = try await TinyModel.engine(.qwen3)

        var polyReq = InteractionExplainRequest(spans: ["alpha", "beta", "gamma"], method: .polySHAP, index: .faithSHAP, order: 2)
        polyReq.objective = .logitDiff
        polyReq.targetTokenID = 1
        polyReq.foilTokenID = 2
        polyReq.budget = 16
        polyReq.seed = 7
        let polyA = try await engine.explainInteractions(polyReq)
        let polyB = try await engine.explainInteractions(polyReq)
        #expect(polyA == polyB)
        #expect(polyA.isExact)
        #expect(polyA.efficiencyError < 1e-6)
        #expect(polyA.allInteractions.allSatisfy { $0.value.isFinite })

        var oddReq = InteractionExplainRequest(spans: ["alpha", "beta", "gamma"], method: .oddSHAP, index: .shapley, order: 1)
        oddReq.objective = .targetLogProb
        oddReq.budget = 16
        let oddReport = try await engine.explainInteractions(oddReq)
        #expect(oddReport.efficiencyError < 1e-6)
        #expect(oddReport.allInteractions.count == 3)

        var proxyReq = InteractionExplainRequest(spans: ["alpha", "beta", "gamma"], method: .proxySHAP, index: .kSII, order: 2)
        proxyReq.objective = .sequenceLogProb
        proxyReq.completion = "world"
        proxyReq.budget = 16
        proxyReq.msrPolicy = .auto
        let proxyReport = try await engine.explainInteractions(proxyReq)
        #expect(proxyReport.msrReport != nil)
        #expect(proxyReport.efficiencyError < 1e-6)
        #expect(proxyReport.allInteractions.allSatisfy { $0.value.isFinite })
    }

    @Test("TinyModel.raon1Mini computes finite interactions with LMOutput.state threading (#228)")
    func tinyRaon1MiniInteractions() async throws {
        let engine = try await TinyModel.engine(.raon1Mini)
        var req = InteractionExplainRequest(prompt: "the quick fox", method: .polySHAP, index: .faithSHAP, order: 2)
        req.objective = .targetLogProb
        req.targetTokenID = 1
        req.budget = 16
        let report = try await engine.explainInteractions(req)
        #expect(report.featureCount == 3)
        #expect(report.isExact)
        #expect(report.efficiencyError < 1e-6)
        #expect(report.allInteractions.allSatisfy { $0.value.isFinite })
    }

    @Test("CLI xray explain parses options, runs regular --game file, and rejects symlinks, directories, and conflicts")
    func cliParsingRegularGameAndSecurity() throws {
        let parsed = try #require(
            try XrayCommand.parseAsRoot([
                "explain", "org/model", "--prompt", "a b c", "--method", "poly_shap",
                "--index", "faith_shap", "--order", "2", "--budget", "16", "--json",
            ]) as? XrayExplainCommand
        )
        let req = try parsed.buildRequest()
        #expect(req.method == .polySHAP && req.index == .faithSHAP && req.order == 2 && req.budget == 16)

        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "xray-explain-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let gameFile = tmpDir.appending(path: "game.json")
        try JSONEncoder().encode(Self.makeInlineBilinearGame()).write(to: gameFile)
        let symlinkFile = tmpDir.appending(path: "game-link.json")
        try FileManager.default.createSymbolicLink(at: symlinkFile, withDestinationURL: gameFile)

        let gameCmd = try #require(
            try XrayCommand.parseAsRoot(["explain", "--game", gameFile.path, "--method", "poly_shap", "--index", "faith_shap", "--order", "2"]) as? XrayExplainCommand
        )
        let gameReport = try InteractionExplainer.explainInlineGame(try gameCmd.buildRequest())
        #expect(abs((gameReport.allInteractions.first { $0.subset == InteractionSubset([0, 1]) }?.value ?? 0.0) - 2.0) < 1e-9)
        #expect(XrayExplainFormatter.format(gameReport).contains("Interaction Attribution"))

        let symlinkCmd = try #require(try XrayCommand.parseAsRoot(["explain", "--game", symlinkFile.path]) as? XrayExplainCommand)
        #expect(throws: (any Error).self) { _ = try symlinkCmd.buildRequest() }

        let dirCmd = try #require(try XrayCommand.parseAsRoot(["explain", "--game", tmpDir.path]) as? XrayExplainCommand)
        #expect(throws: (any Error).self) { _ = try dirCmd.buildRequest() }

        let conflictOdd = try #require(
            try XrayCommand.parseAsRoot(["explain", "org/model", "--prompt", "a b c", "--method", "odd_shap", "--order", "2"]) as? XrayExplainCommand
        )
        #expect(throws: (any Error).self) { _ = try conflictOdd.buildRequest() }
    }

    @Test("REST /v1/xray/interactions enforces auth 401/403, research gating, 413 2 MiB limit, and 400 validation")
    func restAuthLimitsGatingAndParity() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let gameReq = InteractionExplainRequest(game: Self.makeInlineBilinearGame(), method: .polySHAP, index: .faithSHAP, order: 2)
        let validBody = try JSONEncoder().encode(gameReq)

        let defaultApp = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3")).makeRouter())
        try await defaultApp.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/interactions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: validBody)
            ) { #expect($0.status == .forbidden) }
        }

        let authConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-secret", id: "tenant")])
        )
        let authApp = Application(router: RESTServer(orchestrator: orchestrator, config: authConfig).withResearchTools(true).makeRouter())
        try await authApp.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/interactions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: validBody)
            ) { #expect($0.status == .unauthorized) }
            for path in ["/v1/xray/interactions", "/api/v1/xray/interactions"] {
                try await client.execute(
                    uri: path, method: .post,
                    headers: [.contentType: "application/json", .authorization: "Bearer tenant-secret"],
                    body: ByteBuffer(bytes: validBody)
                ) { #expect($0.status == .forbidden) }
            }
            try await client.execute(
                uri: "/v1/xray/interactions", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: validBody)
            ) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(InteractionExplainReport.self, from: Data(res.body.readableBytesView))
                #expect(report.isExact && report.efficiencyError < 1e-9)
            }
            let oversized = Data(repeating: 0x20, count: XrayController.interactionsBodyLimit + 256)
            try await client.execute(
                uri: "/v1/xray/interactions", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: oversized)
            ) { #expect($0.status == .contentTooLarge) }

            for bad in ["{bad json", "{\"prompt\":\"a b\",\"method\":\"odd_shap\",\"order\":2}"] {
                try await client.execute(
                    uri: "/v1/xray/interactions", method: .post,
                    headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                    body: ByteBuffer(string: bad)
                ) { #expect($0.status == .badRequest) }
            }
        }
    }

    @Test("MCP explain_interactions honors research gating and executes on TinyModel.qwen3 and inline games")
    func mcpExplainInteractionsWire() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let blockedCapturer = OutputCapturer()
        let blockedServer = MCPServer(orchestrator: orchestrator) { blockedCapturer.capture($0) }
        await blockedServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"explain_interactions","arguments":{"prompt":"a b c"}}}"#)
        #expect(blockedCapturer.lines.first?.contains("-32601") == true)

        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }.withResearchTools(true)
        await server.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        await server.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"explain_interactions","arguments":{"spans":["hello","world","moon"],"method":"poly_shap","index":"faith_shap","order":2,"budget":16}}}"#)
        await server.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"explain_interactions","arguments":{"prompt":"a b","method":"odd_shap","order":2}}}"#)

        let lines = capturer.lines
        #expect(lines.count == 3)
        #expect(lines[0].contains("\"explain_interactions\""))
        #expect(lines[1].contains("\"result\"") && lines[1].contains("faith_shap") && !lines[1].contains("\"error\""))
        #expect(lines[2].contains("\"error\""))
    }

    @Test("InteractionExplainRequest rejects empty/duplicate tokens and cross-objective conflicts before weight load")
    func requestRejectsInvalidTokensAndObjectiveConflicts() throws {
        let mutators: [@Sendable (inout InteractionExplainRequest) -> Void] = [
            { $0.targetToken = "" },
            { $0.objective = .logitDiff; $0.targetToken = "yes"; $0.foilToken = "" },
            { $0.objective = .logitDiff; $0.targetToken = "yes"; $0.foilToken = "yes" },
            { $0.objective = .targetLogProb; $0.targetToken = "yes"; $0.foilToken = "no" },
            { $0.objective = .targetLogProb; $0.foilTokenID = 2 },
            { $0.objective = .targetLogProb; $0.completion = "gamma" },
            { $0.objective = .logitDiff; $0.targetToken = "yes"; $0.foilToken = "no"; $0.completion = "gamma" },
            { $0.completion = "gamma"; $0.foilToken = "no" },
            { $0.completion = "gamma"; $0.foilTokenID = 2 },
            { $0.objective = .sequenceLogProb; $0.completion = "gamma"; $0.targetToken = "yes" },
        ]
        for mutate in mutators {
            var req = InteractionExplainRequest(prompt: "alpha beta")
            mutate(&req)
            #expect(throws: BasaltError.self) { try req.validate() }
        }
        let cliCmd = try #require(
            try XrayCommand.parseAsRoot([
                "explain", "nonexistent/model", "--prompt", "alpha beta", "--completion", "gamma", "--foil", "no",
            ]) as? XrayExplainCommand
        )
        #expect(throws: (any Error).self) { _ = try cliCmd.buildRequest() }

        var validLogitDiff = InteractionExplainRequest(prompt: "alpha beta")
        validLogitDiff.targetToken = "yes"
        validLogitDiff.foilToken = "no"
        try validLogitDiff.validate()

        var validSeq = InteractionExplainRequest(prompt: "alpha beta")
        validSeq.completion = "gamma"
        try validSeq.validate()
    }
}
