import Foundation
import Hummingbird
import BasaltCore
import BasaltHarness

package struct ComposeSearchStepDTO: Codable, Sendable, Equatable {
    package var id: String
    package var type: GraphStepType
    package var needs: [String]?
    package var model: String?
    package var maxTokens: Int?
    package var temperature: Double?
    package var retry: GraphRetrySpec?
    package var onError: GraphOnError?
    package var inputs: [String: GraphValue]?
    package var out: GraphOutputKind?
    package var store: String?
    package var operation: String?
    package var tool: String?
    package var cascade: [String]?

    enum CodingKeys: String, CodingKey {
        case id, type, needs, model, temperature, retry, out, store, operation, tool, cascade
        case maxTokens = "max_tokens"
        case onError = "on_error"
        case inputs = "in"
    }

    func toSpec() -> GraphStepSpec {
        var step = GraphStepSpec(id: id, type: type)
        step.needs = needs ?? []
        step.model = model
        step.maxTokens = maxTokens
        step.temperature = temperature
        step.retry = retry
        step.onError = onError ?? .fail
        step.inputs = inputs ?? [:]
        step.out = out
        step.store = store
        step.operation = operation
        step.tool = tool
        step.cascade = cascade ?? []
        return step
    }
}

package struct ComposeSearchRequest: Codable, Sendable, Equatable {
    package var graph: String?
    package var models: [String: String]?
    package var steps: [ComposeSearchStepDTO]?
    package var output: String?
    package var tasks: [GraphSearchTask]
    package var budget: GraphSearchBudget?
    package var domain: String?
    package var avoidFailedVariants: Bool?

    enum CodingKeys: String, CodingKey {
        case graph, models, steps, output, tasks, budget, domain
        case avoidFailedVariants = "avoid_failed_variants"
    }
}

package struct ComposeSearchResponse: Codable, Sendable, Equatable {
    package let run: SearchRun
    package let winningGraphYAML: String
    package let improved: Bool
    package let baselineScore: Double
    package let winningScore: Double

    enum CodingKeys: String, CodingKey {
        case run, improved
        case winningGraphYAML = "winning_graph_yaml"
        case baselineScore = "baseline_score"
        case winningScore = "winning_score"
    }
}

package struct ComposeSearchRunsResponse: Codable, Sendable, Equatable {
    package let runs: [SearchRun]
}

struct ComposeSearchController: Sendable {
    static let bodyLimit = 256 << 10

    let orchestrator: any ModelOrchestrating
    let registry: PipelineRegistry
    let services: GraphServices

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/compose/search") { request, _ in await search(request: request) }
        group.get("/compose/search/runs") { request, _ in await recentRuns(request: request) }
    }

    @Sendable
    func search(request: Request) async -> Response {
        let path = "/v1/compose/search"
        do {
            let data = Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView)
            guard let body = try? JSONDecoder().decode(ComposeSearchRequest.self, from: data) else {
                throw BasaltError.invalidRequestStructure(
                    details: "\(path) requires JSON with tasks, optional graph/steps/models/output, and optional budget"
                )
            }
            let target = try await resolveTarget(body)
            let evaluator = makeEvaluator(graphName: target.graphName, baseSystem: target.baseSystem, targets: target.targets)
            let searcher = GraphStructureSearch(evaluator: evaluator, library: services.harnessLibrary)
            let result = try await searcher.search(
                spec: target.spec,
                graphName: target.graphName,
                tasks: body.tasks,
                budget: body.budget ?? GraphSearchBudget(),
                domain: body.domain ?? target.spec.name,
                avoidFailedVariants: body.avoidFailedVariants ?? true
            )
            await orchestrator.telemetry.recordSearchRun(ComposeSearchRun(result.run))
            let response = ComposeSearchResponse(
                run: result.run,
                winningGraphYAML: result.winningGraphYAML,
                improved: result.improved,
                baselineScore: result.baselineScore.meanScore,
                winningScore: result.winningScore.meanScore
            )
            return ComposeController.json(response)
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    @Sendable
    func recentRuns(request: Request) async -> Response {
        let path = "/v1/compose/search/runs"
        do {
            let limit = try parseLimit(from: request)
            guard let library = services.harnessLibrary else {
                return ComposeController.json(ComposeSearchRunsResponse(runs: []))
            }
            let runs = try await library.recentSearchRuns(limit: limit)
            return ComposeController.json(ComposeSearchRunsResponse(runs: runs))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }
}

private extension ComposeSearchController {
    func parseLimit(from request: Request) throws(BasaltError) -> Int {
        guard let raw = request.uri.queryParameters.get("limit") else { return 20 }
        guard let parsed = Int(raw), parsed >= 1 && parsed <= 200 else {
            throw .invalidRequestStructure(details: "limit must be an integer between 1 and 200")
        }
        return parsed
    }

    func resolveTarget(
        _ body: ComposeSearchRequest
    ) async throws(BasaltError) -> (spec: ComposeSpec, graphName: String, baseSystem: GraphRuntimeSystem?, targets: [String: any AnswerTarget]) {
        let graphName = body.graph ?? ComposeSpec.defaultPipeline
        if let stepsDTO = body.steps {
            let output = body.output ?? stepsDTO.last?.id ?? ""
            let graph = ComposeGraphSpec(steps: stepsDTO.map { $0.toSpec() }, output: output)
            let rawModels = body.models ?? ["default": "local"]
            let models = rawModels.mapValues { ComposeSpec.Model(source: ComposeSpec.Source($0)) }
            var spec = ComposeSpec(name: body.domain ?? "search", models: models, answer: models.keys.sorted().first ?? "default")
            spec.version = 3
            spec.hasPipeline = false
            spec.graphs[graphName] = graph
            let gate = ComposeGraphMutator.validate(graph, name: graphName, in: spec)
            if !gate.isValid, let first = gate.reasons.first {
                throw .invalidRequestStructure(details: first)
            }
            let targets = Dictionary(uniqueKeysWithValues: models.keys.map { ($0, LocalAnswer(orchestrator) as any AnswerTarget) })
            return (spec, graphName, nil, targets)
        }
        guard let system = await registry.system(graphName), let runtime = system.graph else {
            throw .invalidRequestStructure(details: "no v3 graph named '\(graphName)' is registered; supply steps inline or register a v3 graph")
        }
        var models: [String: ComposeSpec.Model] = [:]
        for name in runtime.targets.keys.sorted() {
            let isCloud = runtime.targets[name]?.isCloud == true
            models[name] = ComposeSpec.Model(source: isCloud ? .cloud(provider: "openrouter", model: name) : .local(name))
        }
        if models.isEmpty {
            models["default"] = ComposeSpec.Model(source: .local("default"))
        }
        var spec = ComposeSpec(name: body.domain ?? graphName, models: models, answer: models.keys.sorted().first ?? "default")
        spec.version = 3
        spec.hasPipeline = false
        spec.graphs = runtime.allGraphs
        spec.graphs[graphName] = runtime.spec
        return (spec, graphName, runtime, runtime.targets)
    }

    func makeEvaluator(
        graphName: String,
        baseSystem: GraphRuntimeSystem?,
        targets: [String: any AnswerTarget]
    ) -> GraphEvaluator {
        let chat = orchestrator
        let svc = services
        return GraphEvaluator { graph, spec, input in
            var runtime = baseSystem ?? GraphRuntimeSystem(name: graphName, spec: graph, targets: targets)
            runtime.name = graphName
            runtime.spec = graph
            runtime.allGraphs = spec.graphs
            let runner = GraphRunner(chat: chat, system: runtime, services: svc)
            return try await runner.run(
                input,
                origin: RequestOrigin(source: "compose", endpoint: "/v1/compose/search", stream: false),
                sessionId: nil
            )
        }
    }
}
