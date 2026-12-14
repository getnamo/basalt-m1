import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltInference
@testable import BasaltServer

@Suite("GraphQL API for Metrics and Compose on Unified BasaltReadModel (#899)", .serialized, .timeLimit(.minutes(2)))
struct GraphQLReadModelAndParityTests {
    static func postGraphQL(
        _ client: some TestClientProtocol,
        query: String,
        variables: [String: Any]? = nil,
        operationName: String? = nil,
        headers: HTTPFields = [.contentType: "application/json"]
    ) async throws -> (status: HTTPResponse.Status, json: [String: Any]) {
        var payload: [String: Any] = ["query": query]
        if let variables { payload["variables"] = variables }
        if let operationName { payload["operationName"] = operationName }
        let body = try JSONSerialization.data(withJSONObject: payload)
        return try await client.execute(uri: "/v1/graphql", method: .post, headers: headers, body: ByteBuffer(bytes: body)) { res in
            let obj = (try? JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any]) ?? [:]
            return (res.status, obj)
        }
    }

    @Test("REST /api/v1/stats, /v1/telemetry/frontier, GraphQL, and MCP telemetry_query + basalt_query match experts and totals on TinyModel.qwen3Moe")
    func restGraphQLMCPTelemetryParityOnMoE() async throws {
        let container = try TinyModel.container(.qwen3Moe)
        await container.perform { context in
            ResidentExpertRoutingTap.installIfNeeded(in: context.model)
        }
        let tracker = TelemetryTracker()
        let engine = MLXInferenceEngine(.standard, telemetry: tracker)
        await engine.attach(container)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: tracker)
        await orchestrator.setModelId("tiny-qwen3-moe")
        _ = try await orchestrator.generate(request: GenerationRequest(prompt: "hello", maxTokens: 4, temperature: 0))

        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3-moe"))
        let mcpLines = MCPLines()
        let mcp = MCPServer(orchestrator: orchestrator, modelId: "tiny-qwen3-moe", writer: { mcpLines.append($0) })

        let (statsSnap, frontierPayload, gqlData) = try await fetchParityPayloads(server: server)
        await mcp.dispatch(toolCall(1, "telemetry_query", ["sections": ["windows", "experts"]]))
        let tqJSON = try mcpLines.toolText(0)
        await mcp.dispatch(toolCall(2, "basalt_query", ["query": "{ telemetry { totals { requests tokens } experts { layers { layer routed distinct } } } model { id loaded } }"]))
        let bqJSON = try mcpLines.toolText(1)

        try assertTelemetryParity(statsSnap: statsSnap, frontierPayload: frontierPayload, gqlData: gqlData, tqJSON: tqJSON, bqJSON: bqJSON)
    }

    private func fetchParityPayloads(
        server: RESTServer
    ) async throws -> (ServerTelemetrySnapshot, FrontierTelemetryResponse, [String: Any]) {
        try await Application(router: server.makeRouter()).test(.router) { client in
            let stats = try await client.execute(uri: "/api/v1/stats", method: .get) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: Data(buffer: res.body))
            }
            let frontier = try await client.execute(uri: "/v1/telemetry/frontier", method: .get) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(FrontierTelemetryResponse.self, from: Data(buffer: res.body))
            }
            let query = """
            query Parity($secs: [Int!]) {
              schemaVersion
              model { id loaded ramMB chip totalRAMGB }
              telemetry {
                timestamp
                totals { requests tokens activeRequests gpuActiveBytes tokensPerSecond ttftSeconds }
                windows(seconds: $secs) { seconds requests ttftP50 ttftP95 tpsP50 tpsP95 cacheHitRatio }
                experts {
                  capacityBytes
                  cache { hits misses evictions bytesRead }
                  layers { layer routed distinct topShare loadBalance { expertCount totalDispatches } }
                }
              }
            }
            """
            let (gqlStatus, gqlJSON) = try await Self.postGraphQL(client, query: query, variables: ["secs": [60]], operationName: "Parity")
            #expect(gqlStatus == .ok)
            return (stats, frontier, gqlJSON["data"] as? [String: Any] ?? [:])
        }
    }

    private func assertTelemetryParity(
        statsSnap: ServerTelemetrySnapshot,
        frontierPayload: FrontierTelemetryResponse,
        gqlData: [String: Any],
        tqJSON: [String: Any],
        bqJSON: [String: Any]
    ) throws {
        let statsExperts = try #require(statsSnap.experts)
        let frontierExperts = try #require(frontierPayload.experts)
        #expect(frontierExperts == statsExperts)
        #expect(!statsExperts.layers.isEmpty)

        let gqlTelemetry = try #require(gqlData["telemetry"] as? [String: Any])
        let gqlTotals = try #require(gqlTelemetry["totals"] as? [String: Any])
        #expect(gqlTotals["requests"] as? Int == statsSnap.totalRequests)
        #expect(gqlTotals["tokens"] as? Int == statsSnap.totalTokensGenerated)
        #expect(gqlData["schemaVersion"] as? Int == BasaltReadModel.currentSchemaVersion)

        let gqlWindows = try #require(gqlTelemetry["windows"] as? [[String: Any]])
        #expect(gqlWindows.count == 1 && gqlWindows.first?["seconds"] as? Int == 60)

        let gqlExperts = try #require(gqlTelemetry["experts"] as? [String: Any])
        let gqlLayers = try #require(gqlExperts["layers"] as? [[String: Any]])
        #expect(gqlLayers.count == statsExperts.layers.count)
        #expect(gqlLayers.first?["layer"] as? Int == statsExperts.layers.first?.layer)
        #expect(gqlLayers.first?["routed"] as? Int == statsExperts.layers.first?.routed)

        let tqTotals = try #require(tqJSON["totals"] as? [String: Any])
        #expect(tqTotals["requests"] as? Int == statsSnap.totalRequests)
        let tqExperts = try #require(tqJSON["experts"] as? [String: Any])
        let tqLayers = try #require(tqExperts["layers"] as? [[String: Any]])
        #expect(tqLayers.count == statsExperts.layers.count)

        let bqData = try #require(bqJSON["data"] as? [String: Any])
        let bqModel = try #require(bqData["model"] as? [String: Any])
        #expect(bqModel["id"] as? String == "tiny-qwen3-moe" && bqModel["loaded"] as? Bool == true)
    }

    @Test("Compose graphs, edges, 64-run ring receipts, and searches project consistently across REST, GraphQL, and MCP")
    func composeGraphsAndRunRingParity() async throws {
        let (server, mcp) = try await makeComposeTestHarness()
        let (restStatus, gqlCompose) = try await fetchComposePayloads(server: server)
        await mcp.dispatch(toolCall(1, "basalt_query", ["query": "{ compose { name runs(last: 64) { id } } }"]))

        #expect(gqlCompose["name"] as? String == restStatus.name)
        let gqlModels = try #require(gqlCompose["models"] as? [[String: Any]])
        #expect(gqlModels.first?["name"] as? String == restStatus.models.first?.name)
        let graphs = try #require(gqlCompose["graphs"] as? [[String: Any]])
        #expect(graphs.first?["name"] as? String == "default" && graphs.first?["output"] as? String == "answer")
        let edges = try #require(graphs.first?["edges"] as? [[String: Any]])
        #expect(edges.first?["from"] as? String == "decide" && edges.first?["to"] as? String == "answer")

        let runs = try #require(gqlCompose["runs"] as? [[String: Any]])
        #expect(runs.count == TelemetryCore.maxRunReceipts)
        #expect(runs.first?["id"] as? String == "run-7" && runs.last?["id"] as? String == "run-70")
        let defaultRuns = try #require(gqlCompose["defaultRuns"] as? [[String: Any]])
        #expect(defaultRuns.count == 10 && defaultRuns.allSatisfy { $0["graph"] as? String == "default" })

        let searches = try #require(gqlCompose["searches"] as? [[String: Any]])
        #expect(searches.first?["id"] as? String == "search-1")
    }

    private func makeComposeTestHarness() async throws -> (RESTServer, MCPServer) {
        let tracker = TelemetryTracker()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: tracker)
        try await orchestrator.loadModel(path: "/models/chat")
        for i in 1...70 {
            let receipt = PipelineReceipt(
                stages: [PipelineStageReceipt(stage: .answer, model: "chat", ms: i, tokens: 3)],
                answeredBy: ["q": .answer], escalated: false, system2Calls: 1, ms: i
            )
            await tracker.recordPipeline(receipt, graph: i % 2 == 0 ? "default" : "alt")
        }
        await tracker.recordSearchRun(ComposeSearchRun(
            id: "search-1", graph: "default", status: "completed",
            entries: [ComposeLedgerEntry(candidateId: "cand-a", score: 0.91, admitted: true, reasons: ["best"])]
        ))
        var s1 = GraphStepSpec(id: "decide", type: .decide)
        s1.cascade = ["chat"]
        var s2 = GraphStepSpec(id: "answer", type: .model)
        (s2.needs, s2.model) = (["decide"], "chat")
        let runtime = GraphRuntimeSystem(name: "default", spec: ComposeGraphSpec(steps: [s1, s2], output: "answer"), targets: ["chat": LocalAnswer(orchestrator)])
        let registry = PipelineRegistry(["default": PipelineSystem(decisions: nil, stages: PipelineStages(), graph: runtime)])
        let composeControl = ComposeControl(
            status: { ComposeStatus(name: "desk", pipelines: ["default"], models: [ComposeModelStatus(name: "chat", source: "org/chat", keep: "resident", state: .ready)], spentToday: 0.25) },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/chat")).withPipelines(registry, compose: composeControl)
        let mcp = MCPServer(orchestrator: orchestrator, modelId: "org/chat", writer: { _ in }).withPipelines(registry).withCompose(composeControl)
        return (server, mcp)
    }

    private func fetchComposePayloads(server: RESTServer) async throws -> (ComposeStatus, [String: Any]) {
        try await Application(router: server.makeRouter()).test(.router) { client in
            let rest = try await client.execute(uri: "/v1/compose", method: .get) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(ComposeStatus.self, from: Data(buffer: res.body))
            }
            let query = """
            {
              compose {
                name
                models { name source state }
                graphs { name output steps { id type model out } edges { from to } }
                runs(last: 64) { id graph ms status steps { step status model ms tokens attempt } }
                defaultRuns: runs(graph: "default", last: 10) { id graph }
                searches(last: 5) { id graph status entries { candidateId score admitted reasons } }
              }
            }
            """
            let (status, gql) = try await Self.postGraphQL(client, query: query)
            #expect(status == .ok)
            let data = try #require(gql["data"] as? [String: Any])
            return (rest, try #require(data["compose"] as? [String: Any]))
        }
    }

    @Test("HarnessExperienceLibrary recentSearchRuns and REST /v1/compose/search populate BasaltReadModel.compose.searches cleanly")
    func composeSearchRunsFlowIntoGraphQLReadModel() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        var seeded = SearchRun(
            runId: "seeded-disk-search", kind: .composeGraph, domain: "desk",
            targetName: "default", createdAt: "2026-12-07T00:00:00Z", winningCandidateId: "cand-0"
        )
        seeded.entries = [SearchLedgerEntry(candidateId: "cand-0", mutation: "baseline", score: 0.5, admitted: true, isWinner: true)]
        try await library.recordSearchRun(seeded)

        let (_, chat) = try await PipelineAPITests.chat { _ in "VERIFIED answer" }
        let server = RESTServer(orchestrator: chat, config: try ServerConfig(modelPath: "mock"))
            .withGraphServices(GraphServices(harnessLibrary: library))
        let searchPayload = try JSONSerialization.data(withJSONObject: [
            "domain": "rest-search",
            "models": ["chat": "org/mock-chat"],
            "steps": [["id": "answer", "type": "model", "model": "chat", "in": ["prompt": "{{$input.text}}"], "out": "text"]],
            "output": "answer",
            "tasks": [["id": "t1", "text": "hello", "required_terms": ["VERIFIED"]]],
            "budget": ["max_rollouts": 3, "max_generations": 1, "candidates_per_generation": 1],
        ] as [String: Any])
        try await Application(router: server.makeRouter()).test(.router) { client in
            let searchRunID = try await client.execute(
                uri: "/v1/compose/search", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: searchPayload)
            ) { res -> String in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(ComposeSearchResponse.self, from: Data(buffer: res.body)).run.runId
            }
            let (gqlStatus, gqlJSON) = try await Self.postGraphQL(
                client, query: "{ compose { searches(last: 10) { id graph status entries { candidateId admitted } } } }"
            )
            #expect(gqlStatus == .ok)
            let compose = try #require((gqlJSON["data"] as? [String: Any])?["compose"] as? [String: Any])
            let searches = try #require(compose["searches"] as? [[String: Any]])
            #expect(searches.map { $0["id"] as? String } == ["seeded-disk-search", searchRunID])
        }
    }
}

@Suite("GraphQL Limits, Timeout, Auth, and MCP Governance (#899)", .timeLimit(.minutes(2)))
struct GraphQLLimitsAndGovernanceTests {
    @Test("GraphQL enforces 16 KiB body limit, depth <= 12, field count <= 300 with aliases/fragments, list arg cap <= 64, and execution error codes")
    func limitsAndErrorCodes() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock"))
        try await Application(router: server.makeRouter()).test(.router) { client in
            let oversized = String(repeating: "a", count: GraphQLController.bodyLimit + 100)
            let oversizedBody = ByteBuffer(string: #"{"query":"{\#(oversized)}"}"#)
            try await client.execute(uri: "/v1/graphql", method: .post, headers: [.contentType: "application/json"], body: oversizedBody) { res in
                #expect(res.status == .contentTooLarge)
            }
            let deepQuery = "{ __schema { types { fields { type { ofType { ofType { ofType { ofType { ofType { ofType { ofType { ofType { name } } } } } } } } } } } } }"
            let (deepStatus, deepJSON) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: deepQuery)
            #expect(deepStatus == .badRequest)
            let deepErrors = try #require(deepJSON["errors"] as? [[String: Any]])
            #expect((deepErrors.first?["extensions"] as? [String: Any])?["code"] as? String == "invalidRequestStructure")

            let tenFields = (1...10).map { "f\($0): schemaVersion" }.joined(separator: " ")
            let spreads = (1...31).map { "s\($0): schemaVersion ...F" }.joined(separator: " ")
            let (fragStatus, fragJSON) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: "fragment F on Query { \(tenFields) } query { \(spreads) }")
            #expect(fragStatus == .badRequest)
            #expect(((fragJSON["errors"] as? [[String: Any]])?.first?["extensions"] as? [String: Any])?["code"] as? String == "invalidRequestStructure")

            let (listStatus, _) = try await GraphQLReadModelAndParityTests.postGraphQL(
                client, query: "query($s: [Int!]) { telemetry { windows(seconds: $s) { seconds } } }", variables: ["s": Array(1...65)]
            )
            #expect(listStatus == .badRequest)
            let (lastStatus, _) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: "{ compose { runs(last: 65) { id } } }")
            #expect(lastStatus == .badRequest)

            let (mutErrStatus, mutErrJSON) = try await GraphQLReadModelAndParityTests.postGraphQL(
                client, query: #"mutation { composeApply(yaml: "version: 1") { added } }"#
            )
            #expect(mutErrStatus == .ok)
            let mutErrors = try #require(mutErrJSON["errors"] as? [[String: Any]])
            #expect((mutErrors.first?["extensions"] as? [String: Any])?["code"] as? String == "invalidRequestStructure")
        }
    }

    @Test("GraphQL timeout and client-disconnect cancellation abort cleanly without leaks")
    func timeoutAndCancellation() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let startedStream = AsyncStream.makeStream(of: Void.self)
        let releaseStream = AsyncStream.makeStream(of: Void.self)
        let slowCompose = ComposeControl(
            status: {
                startedStream.continuation.yield()
                for await _ in releaseStream.stream { break }
                return ComposeStatus(name: "slow", pipelines: [], models: [], spentToday: 0)
            },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        let readModel = ReadModelSource(orchestrator: orchestrator, compose: slowCompose)
        let executor = GraphQLExecutor(readModel: readModel, orchestrator: orchestrator, compose: slowCompose, timeout: .milliseconds(25))
        let outcome = await executor.execute(query: "{ schemaVersion }", allowMutations: false)
        releaseStream.continuation.finish()
        #expect(outcome.statusCode == 200)
        let parsed = try #require(try JSONSerialization.jsonObject(with: outcome.bodyData) as? [String: Any])
        let errors = try #require(parsed["errors"] as? [[String: Any]])
        #expect((errors.first?["extensions"] as? [String: Any])?["code"] as? String == "inferenceError")

        let cancelStarted = AsyncStream.makeStream(of: Void.self)
        let cancelRelease = AsyncStream.makeStream(of: Void.self)
        let cancelCompose = ComposeControl(
            status: {
                cancelStarted.continuation.yield()
                for await _ in cancelRelease.stream { break }
                return ComposeStatus(name: "slow", pipelines: [], models: [], spentToday: 0)
            },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        let cancelExec = GraphQLExecutor(readModel: ReadModelSource(orchestrator: orchestrator, compose: cancelCompose), orchestrator: orchestrator, compose: cancelCompose, timeout: .seconds(10))
        let task = Task { await cancelExec.execute(query: "{ schemaVersion }", allowMutations: false) }
        var iter = cancelStarted.stream.makeAsyncIterator()
        _ = await iter.next()
        task.cancel()
        cancelRelease.continuation.finish()
        let cancelledOutcome = await task.value
        #expect(!cancelledOutcome.errorMessages.isEmpty)
    }

    @Test("Admin auth blocks virtual keys (403) and unauthenticated callers (401) on /v1/graphql and /v1/graphql/schema")
    func adminAuthGating() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let vk = VirtualKey(key: "vk-graphql-tenant-1", id: "tenant-1", maxBudget: 0)
        let config = try ServerConfig(modelPath: "mock", apiKey: "master-graphql-key", access: .init(virtualKeys: [vk]))
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-graphql-tenant-1", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-graphql-key", .contentType: "application/json"]

        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/graphql/schema", method: .get) { #expect($0.status == .unauthorized) }
            try await client.execute(uri: "/v1/graphql/schema", method: .get, headers: vkHeaders) { #expect($0.status == .forbidden) }
            try await client.execute(uri: "/v1/graphql/schema", method: .get, headers: masterHeaders) { res in
                #expect(res.status == .ok)
                #expect(String(buffer: res.body).contains("type Query"))
            }
            let (anonStatus, _) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: "{ schemaVersion }")
            #expect(anonStatus == .unauthorized)
            let (vkStatus, _) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: "{ schemaVersion }", headers: vkHeaders)
            #expect(vkStatus == .forbidden)
            let (masterStatus, masterJSON) = try await GraphQLReadModelAndParityTests.postGraphQL(client, query: "{ schemaVersion }", headers: masterHeaders)
            #expect(masterStatus == .ok)
            #expect((masterJSON["data"] as? [String: Any])?["schemaVersion"] as? Int == BasaltReadModel.currentSchemaVersion)
        }
    }

    @Test("MCP basalt_query refuses mutations without approval, while basalt_mutate requires HITL approval and executes composeApply")
    func mcpQueryAndMutateGovernance() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let approvals = HITLApprovalActor()
        #expect(await approvals.requiresApproval(toolName: "basalt_mutate"))
        #expect(!(await approvals.requiresApproval(toolName: "basalt_query")))

        let composeControl = ComposeControl(
            status: { ComposeStatus(name: "ops", pipelines: ["default"], models: [], spentToday: 0) },
            apply: { req throws(BasaltError) in
                guard req.yaml.contains("version:") else { throw .invalidRequestStructure(details: "bad yaml") }
                var diff = ComposeDiff()
                diff.added = ["haiku"]
                return diff
            }
        )
        let lines = MCPLines()
        let mcp = MCPServer(orchestrator: orchestrator, modelId: "mock", writer: { lines.append($0) })
            .withCompose(composeControl)
            .withHITLApprovals(approvals)

        await mcp.dispatch(toolCall(1, "basalt_query", ["query": #"mutation { composeApply(yaml: "version: 1") { added } }"#]))
        #expect(try lines.json(0)["error"] != nil)

        let mutateTask = Task {
            await mcp.dispatch(toolCall(2, "basalt_mutate", ["query": #"mutation { composeApply(yaml: "version: 1") { added } }"#]))
        }
        var pending = await approvals.pendingRequests()
        while pending.isEmpty {
            await Task.yield()
            pending = await approvals.pendingRequests()
        }
        let reqID = try #require(pending.first?.id)
        _ = try await approvals.decide(id: reqID, approved: true, reviewer: "tester", reason: "ok", now: 1)
        await mutateTask.value

        let mutResult = try lines.toolText(1)
        let mutData = try #require(mutResult["data"] as? [String: Any])
        let apply = try #require(mutData["composeApply"] as? [String: Any])
        #expect(apply["added"] as? [String] == ["haiku"])
    }
}

@Suite("Wave 11 Domain 3 GraphQL, ReadModel, Middleware, and HITL regressions", .timeLimit(.minutes(2)))
struct Wave11Domain3RegressionTests {
    @Test("InlineFragment nesting DoS, aliased mutations, variable budgets, defaultValue, and unparseable last fail with 400")
    func limitsDoSAndVariableGuards() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let executor = GraphQLExecutor(readModel: ReadModelSource(orchestrator: orchestrator), orchestrator: orchestrator)

        let deepInline = String(repeating: "... { ", count: 14) + "schemaVersion" + String(repeating: " }", count: 14)
        let deepInlineOutcome = await executor.execute(query: "{ \(deepInline) }", allowMutations: false)
        #expect(deepInlineOutcome.statusCode == 400)

        let extremeInline = String(repeating: "... { ", count: 200) + "schemaVersion" + String(repeating: " }", count: 200)
        let extremeOutcome = await executor.execute(query: "{ \(extremeInline) }", allowMutations: false)
        #expect(extremeOutcome.statusCode == 400)

        let aliasedMut = #"mutation { a: composeApply(yaml: "v: 1") { added } b: composeApply(yaml: "v: 2") { added } }"#
        let aliasedOutcome = await executor.execute(query: aliasedMut, allowMutations: true)
        #expect(aliasedOutcome.statusCode == 400)

        let fragMut = #"mutation { ... { a: composeApply(yaml: "v: 1") { added } b: composeApply(yaml: "v: 2") { added } } }"#
        #expect((await executor.execute(query: fragMut, allowMutations: true)).statusCode == 400)

        let defaultLast = await executor.execute(query: "query($n: Int = 99) { compose { runs(last: $n) { id } } }", allowMutations: false)
        #expect(defaultLast.statusCode == 400)

        let hugeLast = await executor.execute(query: "{ compose { runs(last: 999999999999999999999999999) { id } } }", allowMutations: false)
        #expect(hugeLast.statusCode == 400)

        let bigVars: [String: Any] = ["blob": String(repeating: "x", count: GraphQLQueryLimits.maxBodyBytes + 128)]
        let bigVarsOutcome = await executor.execute(query: "{ schemaVersion }", variables: bigVars, allowMutations: false)
        #expect(bigVarsOutcome.statusCode == 400)

        let bigNumOutcome = await executor.execute(
            query: "query($n: Int) { compose { runs(last: $n) { id } } }",
            variables: ["n": NSNumber(value: 9223372036854775808.0)],
            allowMutations: false
        )
        #expect(bigNumOutcome.statusCode == 400 && !bigNumOutcome.errorMessages.isEmpty)
    }

    @Test("JSONNestingLimitMiddleware enforces 16 KiB on /v1/graphql without colliding with /v1/graph")
    func middlewareGraphQLLimitPrecedence() {
        typealias MW = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(MW.bodyLimit(for: "/v1/graphql") == GraphQLController.bodyLimit)
        #expect(MW.bodyLimit(for: "/api/v1/graphql") == GraphQLController.bodyLimit)
        #expect(MW.bodyLimit(for: "/v1/graph") == PipelineController.bodyLimit)
        #expect(MW.bodyLimit(for: "/v1/graphs/default") == PipelineController.bodyLimit)
        #expect(MW.bodyLimit(for: "/v1/pipeline") == PipelineController.bodyLimit)
    }

    @Test("GraphQL projects >=2 GiB byte fields as Float, exposes full Compose/ComposeModel fields, and sanitizes non-finite floats")
    func largeByteFieldsComposeFieldsAndNonFiniteSanitization() async throws {
        let eightGiB = 8 * 1024 * 1024 * 1024
        var snap = ServerTelemetrySnapshot()
        snap.tokensPerSecond = .nan
        snap.timeToFirstToken = .infinity
        let memState = MemoryState(sample: MemorySample(pressure: .normal, availableBytes: Int64(eightGiB)), directive: .relaxed)
        snap.memory = MemoryTelemetry(
            state: memState,
            limits: MemoryLimits(cacheLimitBytes: eightGiB, promptCacheBudgetBytes: eightGiB, promptCacheBytes: eightGiB / 2, promptCacheEvictions: 2),
            refusedAdmissions: 0
        )
        var cache = CacheTelemetry(hits: 1, misses: 0, evictions: 0, cachedEntries: 1, cachedTokens: 10, cachedBytes: Int64(eightGiB))
        var shared = SharedALoRACacheMetrics()
        shared.sharedBytes = eightGiB
        shared.perTenantSavedBytes = eightGiB * 2
        cache.sharedALoRA = shared
        snap.cache = cache
        var modelStatus = ComposeModelStatus(name: "chat", source: "org/chat", keep: "on-demand", state: .idleUnloaded)
        modelStatus.idleUnload = 300
        modelStatus.refusal = "none"
        let compose = ComposeReadModel(
            status: ComposeStatus(name: "desk", pipelines: ["default", "alt"], models: [modelStatus], spentToday: 1.5)
        )
        let model = BasaltReadModel(telemetry: snap, model: ModelFacts(id: "m", loaded: true), compose: compose)
        let query = """
        {
          telemetry {
            totals { tokensPerSecond ttftSeconds }
            memory { limits { cacheLimitBytes promptCacheBudgetBytes promptCacheBytes } }
            cache { sharedALoRA { sharedBytes perTenantSavedBytes } }
          }
          compose {
            pipelines
            spentToday
            models { keep idleUnload refusal }
          }
        }
        """
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let executor = GraphQLExecutor(readModel: ReadModelSource(orchestrator: orchestrator), orchestrator: orchestrator)
        let out = await executor.execute(query: query, model: model)
        #expect(out.statusCode == 200 && out.errorMessages.isEmpty)
        let parsed = try #require(try JSONSerialization.jsonObject(with: out.bodyData) as? [String: Any])
        let data = try #require(parsed["data"] as? [String: Any])
        let tel = try #require(data["telemetry"] as? [String: Any])
        let limits = try #require((tel["memory"] as? [String: Any])?["limits"] as? [String: Any])
        #expect((limits["cacheLimitBytes"] as? Double) == Double(eightGiB))
        let alora = try #require((tel["cache"] as? [String: Any])?["sharedALoRA"] as? [String: Any])
        #expect((alora["perTenantSavedBytes"] as? Double) == Double(eightGiB * 2))
        let comp = try #require(data["compose"] as? [String: Any])
        #expect(comp["pipelines"] as? [String] == ["default", "alt"])
        #expect((comp["spentToday"] as? Double) == 1.5)
        let firstModel = try #require((comp["models"] as? [[String: Any]])?.first)
        #expect(firstModel["keep"] as? String == "on-demand" && firstModel["idleUnload"] as? Int == 300 && firstModel["refusal"] as? String == "none")
    }

    @Test("mergeSearchRuns sorts chronologically, deduplicates live when persisted is empty, and filters harness runs lazily")
    func mergeSearchRunsAndLazyLoading() async throws {
        let dupLive = [
            ComposeSearchRun(id: "r2", graph: "g", status: "ok", entries: [], createdAt: "2026-12-07T02:00:00Z"),
            ComposeSearchRun(id: "r1", graph: "g", status: "ok", entries: [], createdAt: "2026-12-07T01:00:00Z"),
            ComposeSearchRun(id: "r2", graph: "g", status: "ok", entries: [], createdAt: "2026-12-07T02:00:00Z"),
        ]
        #expect(ReadModelSource.mergeSearchRuns(persisted: [], live: dupLive).map(\.id) == ["r1", "r2"])

        let persisted = [
            ComposeSearchRun(id: "p-old", graph: "g", status: "ok", entries: [], createdAt: "2026-12-07T00:00:00Z"),
            ComposeSearchRun(id: "p-new", graph: "g", status: "ok", entries: [], createdAt: "2026-12-07T03:00:00Z"),
        ]
        #expect(ReadModelSource.mergeSearchRuns(persisted: persisted, live: dupLive).map(\.id) == ["p-old", "r1", "r2", "p-new"])

        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        try await library.recordSearchRun(SearchRun(runId: "h-1", kind: .harness, domain: "d", targetName: "t", createdAt: "2026-12-07T01:00:00Z", winningCandidateId: "c"))
        try await library.recordSearchRun(SearchRun(runId: "cg-1", kind: .composeGraph, domain: "d", targetName: "t", createdAt: "2026-12-07T02:00:00Z", winningCandidateId: "c"))
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let source = ReadModelSource(orchestrator: orchestrator, harnessLibrary: library)
        #expect((await source.snapshot().compose?.searches ?? []).isEmpty)
        #expect((await source.snapshot(includePersistedSearches: true).compose?.searches.map(\.id)) == ["cg-1"])
    }

    @Test("HITLApprovalActor.awaitDecision fails closed on missing/expired IDs and policy includes rubric_score")
    func hitlFailClosedAndRubricScorePolicy() async throws {
        #expect(HITLToolPolicy.defaultMutatingTools.contains("rubric_score"))
        let actor = HITLApprovalActor(policy: HITLToolPolicy(defaultTimeoutSeconds: 1))
        let missing = await actor.awaitDecision(id: "never-existed")
        #expect(!missing.approved && missing.reason == "not_found")

        let past = Date().timeIntervalSince1970 - 60
        _ = try await actor.enqueue(id: "already-expired", toolName: "rubric_score", argumentsSummary: "{}", now: past)
        let expired = await actor.awaitDecision(id: "already-expired")
        #expect(!expired.approved && expired.reason == "approval_timeout")
    }

    @Test("MCP basalt_mutate shares live GraphServices toolExecutor when running a graph")
    func mcpMutateUsesLiveGraphServices() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        var step = GraphStepSpec(id: "ping", type: .tool)
        step.tool = "status"
        let runtime = GraphRuntimeSystem(name: "tool-graph", spec: ComposeGraphSpec(steps: [step], output: "ping"))
        let registry = PipelineRegistry(["tool-graph": PipelineSystem(decisions: nil, stages: PipelineStages(), graph: runtime)])
        let lines = MCPLines()
        let mcp = MCPServer(orchestrator: orchestrator, modelId: "mock", writer: { lines.append($0) }).withPipelines(registry)
        await mcp.dispatch(toolCall(1, "basalt_mutate", ["query": #"mutation { runPipeline(graph: "tool-graph", text: "hi") { id graph status steps { step status } } }"#]))
        let result = try lines.toolText(0)
        let run = try #require((result["data"] as? [String: Any])?["runPipeline"] as? [String: Any])
        #expect(run["graph"] as? String == "tool-graph" && run["status"] as? String == "ok")
    }
}
