import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltAdditiveMLX
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("BasaltAdditiveMLX CLI, REST, and MCP Surfaces (#1204)", .serialized)
struct AdditiveNeural1204Tests {
    private static let samplePayload = #"{"method":"gamformer","dataset":{"features":[[0.1,0.2],[0.9,0.1],[0.2,0.8],[0.9,0.9],[0.4,0.4],[0.7,0.6],[0.3,0.7],[0.8,0.2]],"targets":[0.1,0.2,0.3,0.9,0.4,0.6,0.5,0.3]},"config":{"epochs":10,"seed":7}}"#

    @Test("CLI basalt additive neural runs nam & gamformer and enforces symlink guards")
    func cliNeuralAndSymlinkGuards() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-additive-1204-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let outFile = tmp.appendingPathComponent("neural-report.json")
        let gamCmd = try AdditiveCommand1203.Neural.parse(["--request", Self.samplePayload, "--output", outFile.path, "--json"])
        let gamRep = try AdditiveMLXRunner.run(try gamCmd.buildRequest())
        #expect(gamRep.method == .gamformer && gamRep.featureCount == 2)
        try AdditiveCLIHelper1203.writeRegularFile(try AdditiveNeuralCLIFormatter1204.encoder().encode(gamRep), to: outFile.path)

        let namCmd = try AdditiveCommand1203.Neural.parse(["--request", Self.samplePayload, "--method", "nam", "--epochs", "15", "--lr", "0.05", "--seed", "11"])
        let namReq = try namCmd.buildRequest()
        #expect(namReq.method == .nam && namReq.config.epochs == 15 && namReq.config.seed == 11)
        let namRep = try AdditiveMLXRunner.run(namReq)
        #expect(AdditiveNeuralCLIFormatter1204.format(namRep).contains("NeuralAdditive [nam]"))

        let symlink = tmp.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: outFile)
        let badCmd = try AdditiveCommand1203.Neural.parse(["--input", symlink.path])
        #expect(throws: (any Error).self) { _ = try badCmd.buildRequest() }
        #expect(throws: (any Error).self) { try AdditiveCLIHelper1203.writeRegularFile(Data("{}".utf8), to: symlink.path) }
    }

    @Test("REST /v1/additive/neural enforces admin-only 403, research-tools 403, 2 MiB 413, duplicate keys 400, and 200")
    func restNeuralAuthLimitsAndExecution() async throws {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/v1/additive/neural") == AdditiveNeuralController1204.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/additive/neural") == AdditiveNeuralController1204.bodyLimit)

        let vk = VirtualKey(key: "vk-neural-1204", id: "vk1204", maxBudget: 0)
        let config = try ServerConfig(modelPath: "org/model", host: "127.0.0.1", apiKey: "master-neural-1204", access: .init(rateLimitPerMinute: 120, rateBurst: 60, virtualKeys: [vk]))
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let appDisabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(false).makeRouter())
        let appEnabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(true).makeRouter())
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-neural-1204", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-neural-1204", .contentType: "application/json"]
        let body = ByteBuffer(string: Self.samplePayload)

        try await appDisabled.test(.router) { client in
            try await client.execute(uri: "/v1/additive/neural", method: .post, headers: masterHeaders, body: body) { res in
                #expect(res.status == .forbidden)
            }
        }
        try await appEnabled.test(.router) { client in
            try await verifyNeuralRESTEnabled(client: client, vkHeaders: vkHeaders, masterHeaders: masterHeaders, body: body)
        }
    }

    private func verifyNeuralRESTEnabled(
        client: any TestClientProtocol,
        vkHeaders: HTTPFields,
        masterHeaders: HTTPFields,
        body: ByteBuffer
    ) async throws {
        for path in ["/v1/additive/neural", "/api/v1/additive/neural"] {
            try await client.execute(uri: path, method: .post, headers: vkHeaders, body: body) { res in
                #expect(res.status == .forbidden)
            }
        }
        let oversized = ByteBuffer(repeating: UInt8(ascii: " "), count: AdditiveNeuralController1204.bodyLimit + 64)
        try await client.execute(uri: "/v1/additive/neural", method: .post, headers: masterHeaders, body: oversized) { res in
            #expect(res.status == .contentTooLarge)
        }
        let dupBody = ByteBuffer(string: #"{"method":"nam","method":"gamformer","dataset":{"features":[[1.0],[2.0]],"targets":[1.0,2.0]}}"#)
        try await client.execute(uri: "/v1/additive/neural", method: .post, headers: masterHeaders, body: dupBody) { res in
            #expect(res.status == .badRequest)
        }
        try await client.execute(uri: "/v1/additive/neural", method: .post, headers: masterHeaders, body: body) { res in
            #expect(res.status == .ok)
            let rep = try JSONDecoder().decode(NeuralGAMReport.self, from: Data(res.body.readableBytesView))
            #expect(rep.method == .gamformer && rep.predictions.count == 8)
        }
    }

    @Test("MCP additive_neural tool enforces --research-tools gate, duplicate-key rejection, and executes live methods")
    func mcpNeuralGatingAndExecution() async throws {
        #expect(MCPToolCatalog.additiveNeuralToolName == "additive_neural")
        #expect(MCPToolCatalog.additiveNeuralToolDefinition.name == "additive_neural")
        #expect(MCPToolCatalog.catalog(researchTools: true).tools.contains { $0.name == "additive_neural" })
        #expect(!MCPToolCatalog.catalog(researchTools: false).tools.contains { $0.name == "additive_neural" })

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let offLines = MCPLines()
        let offServer = MCPServer(orchestrator: orchestrator, writer: { offLines.append($0) })
        await offServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"additive_neural","arguments":{}}}"#)
        #expect(offLines.all.first?.contains("-32601") == true)

        let onLines = MCPLines()
        let onServer = MCPServer(orchestrator: orchestrator, writer: { onLines.append($0) }).withResearchTools(true)
        await onServer.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"additive_neural","arguments":{"requestJSON":"{\"method\":\"nam\",\"method\":\"nbm\",\"dataset\":{\"features\":[[1.0],[2.0]],\"targets\":[1.0,2.0]}}"}}}"#)
        #expect(onLines.all[0].contains("-32602"))

        await onServer.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"additive_neural","arguments":{"method":"gamformer","dataset":{"features":[[0.1,0.2],[0.5,0.4],[0.9,0.8],[0.2,0.7],[0.6,0.1],[0.8,0.6]],"targets":[0.3,0.9,1.7,0.9,0.7,1.4]}}}}"#)
        let parsed = try onLines.toolText(1)
        #expect(parsed["method"] as? String == "gamformer")
    }
}
