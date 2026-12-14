import ArgumentParser
import BasaltCloud
import BasaltCore
import BasaltHarness
import BasaltInference
import BasaltServer
import Foundation

extension ComposeCommand {
    struct Search: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "search",
            abstract: "Evolutionary structure search over a Compose v3 step graph against a multi-task evaluation suite (#898)"
        )

        @OptionGroup var source: Source

        @Option(name: .customLong("graph"), help: "Graph name to optimize (default: default)")
        var graphName: String = ComposeSpec.defaultPipeline

        @Option(name: .customLong("tasks"), help: "JSONL file of evaluation tasks")
        var tasksPath: String?

        @Option(name: .customLong("task"), help: "Single evaluation task prompt when --tasks is omitted")
        var singleTask: String?

        @Option(name: .customLong("max-rollouts"), help: "Maximum graph evaluations across all tasks")
        var maxRollouts: Int = 24

        @Option(name: .customLong("max-tokens"), help: "Maximum total tokens across the search")
        var maxTokens: Int = 20_000

        @Option(name: .customLong("max-seconds"), help: "Maximum wall-clock seconds for the search")
        var maxSeconds: Double = 120

        @Option(name: .customLong("usd-max"), help: "Maximum cloud USD spend for the search")
        var usdMax: Double = 0.50

        @Option(name: .customLong("generations"), help: "Maximum evolutionary generations")
        var generations: Int = 4

        @Option(name: .customLong("seed"), help: "Deterministic SplitMix64 seed")
        var seed: UInt64 = 42

        @Option(name: .customLong("endpoint"), help: "Live Basalt REST endpoint (defaults to running compose system if available)")
        var endpoint: String?

        @Option(name: .customLong("library"), help: "Experience Library directory (defaults to ~/.basalt/harness-library)")
        var libraryPath: String?

        @Option(name: .customLong("output"), help: "Write winning compose v3 YAML to this path")
        var outputPath: String?

        @Flag(name: .customLong("no-avoid-failed"), help: "Do not filter out mutations matching previously failed variants in the library")
        var noAvoidFailed = false

        @Flag(name: .customLong("json"), help: "Print the SearchRun ledger as JSON")
        var json = false

        func validate() throws {
            let hasTaskFile = !(tasksPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            let hasSingle = !(singleTask?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            guard hasTaskFile || hasSingle else {
                throw ValidationError("compose search requires --tasks <jsonl> or --task <prompt>")
            }
            _ = try buildBudget().validate()
            if let endpoint {
                guard let url = URL(string: endpoint),
                      let scheme = url.scheme?.lowercased(),
                      ["http", "https"].contains(scheme),
                      let host = url.host,
                      !host.isEmpty else {
                    throw ValidationError("--endpoint must be an http/https URL with a host, got '\(endpoint)'")
                }
            }
        }

        func run() async throws {
            var (spec, _, _, _) = try source.load()
            spec = Self.liftLegacySpecIfNeeded(spec)
            guard spec.graphs[graphName] != nil else {
                throw ValidationError("compose \(spec.name) does not define graph '\(graphName)'")
            }
            let tasks = try resolveTasks()
            let budget = try buildBudget().validate()
            let libRoot = libraryPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true) }
                ?? HarnessExperienceLibrary.defaultRoot
            let library = HarnessExperienceLibrary(rootDirectory: libRoot)
            let (evaluator, cleanup) = try await buildEvaluator(spec: spec, library: library)
            defer { await cleanup() }
            let searcher = GraphStructureSearch(evaluator: evaluator, library: library)
            let result = try await searcher.search(
                spec: spec,
                graphName: graphName,
                tasks: tasks,
                budget: budget,
                domain: spec.name,
                avoidFailedVariants: !noAvoidFailed
            )
            if let outputPath {
                let outSpec = Self.prunedOutputSpec(spec, graphName: graphName, winningGraph: result.winningGraph)
                let yaml = ComposeGraphLifter.liftYAML(outSpec)
                let outURL = URL(fileURLWithPath: (outputPath as NSString).expandingTildeInPath)
                try Data(yaml.utf8).write(to: outURL, options: .atomic)
            }
            try render(result)
        }
    }
}

extension ComposeCommand.Search {
    static func liftLegacySpecIfNeeded(_ spec: ComposeSpec) -> ComposeSpec {
        guard spec.graphs.isEmpty && spec.hasPipeline else { return spec }
        var lifted = spec
        lifted.graphs = ComposeGraphLifter.lift(spec)
        lifted.version = 3
        lifted.hasPipeline = false
        lifted.pipelines = [:]
        return lifted
    }

    static func prunedOutputSpec(
        _ spec: ComposeSpec,
        graphName: String,
        winningGraph: ComposeGraphSpec
    ) -> ComposeSpec {
        var outSpec = spec
        outSpec.graphs[graphName] = winningGraph
        let used = outSpec.searchRetainedModels
        if !used.isEmpty {
            outSpec.models = outSpec.models.filter { used.contains($0.key) }
        }
        return outSpec
    }

    static func buildRemoteBackend(
        url: URL,
        spec: ComposeSpec
    ) async throws -> (primary: any ModelOrchestrating, targets: [String: any AnswerTarget], cleanup: @Sendable () async -> Void) {
        let modelNames = spec.models.keys.sorted()
        let names = modelNames.isEmpty ? ["default"] : modelNames
        var actors: [ModelOrchestratorActor<RemoteRESTInferenceEngine>] = []
        var targets: [String: any AnswerTarget] = [:]
        do {
            for name in names {
                let engine = RemoteRESTInferenceEngine(endpoint: url, modelName: name)
                let actor = ModelOrchestratorActor(engine: engine)
                try await actor.loadModel(path: name)
                actors.append(actor)
                targets[name] = LocalAnswer(actor)
            }
        } catch {
            for actor in actors { await actor.shutdown() }
            throw error
        }
        let primaryName = spec.firstLocalGraphModel ?? names[0]
        let primaryIndex = names.firstIndex(of: primaryName) ?? 0
        let allActors = actors
        return (actors[primaryIndex], targets, {
            for actor in allActors { await actor.shutdown() }
        })
    }

    func buildEvaluator(
        spec: ComposeSpec,
        library: HarnessExperienceLibrary
    ) async throws -> (GraphEvaluator, @Sendable () async -> Void) {
        let orchestrator: any ModelOrchestrating
        let targets: [String: any AnswerTarget]
        let cleanup: @Sendable () async -> Void
        if let url = resolveEndpointURL(spec: spec) {
            (orchestrator, targets, cleanup) = try await Self.buildRemoteBackend(url: url, spec: spec)
        } else {
            guard let primaryName = spec.firstLocalGraphModel ?? spec.models.keys.sorted().first,
                  let source = spec.local(primaryName) else {
                throw ValidationError("compose search needs --endpoint or a cached local model under models:")
            }
            let expanded = (source as NSString).expandingTildeInPath
            let modelPath = FileManager.default.fileExists(atPath: expanded) ? expanded : ModelCache.resolve(repoId: source)?.path
            guard let modelPath else {
                throw ValidationError("Model '\(source)' is not in local cache; pass --endpoint or run `basalt compose pull`")
            }
            let actor = ModelOrchestratorActor(engine: MLXInferenceEngine())
            try await actor.loadModel(path: modelPath)
            orchestrator = actor
            targets = Dictionary(uniqueKeysWithValues: spec.models.keys.sorted().map { ($0, LocalAnswer(actor) as any AnswerTarget) })
            cleanup = { await actor.shutdown() }
        }
        let targetGraph = graphName
        let services = GraphServices(semanticCache: SemanticCacheActor(), harnessLibrary: library)
        let evaluator = GraphEvaluator { graph, candidateSpec, input in
            let runtime = GraphRuntimeSystem(name: targetGraph, spec: graph, allGraphs: candidateSpec.graphs, targets: targets)
            let runner = GraphRunner(chat: orchestrator, system: runtime, services: services)
            return try await runner.run(input, origin: RequestOrigin(source: "compose", endpoint: "search", stream: false), sessionId: nil)
        }
        return (evaluator, cleanup)
    }
}

private extension ComposeCommand.Search {
    func buildBudget() -> GraphSearchBudget {
        GraphSearchBudget(
            maxRollouts: maxRollouts,
            maxTokens: maxTokens,
            maxSeconds: maxSeconds,
            usdMax: usdMax,
            maxGenerations: generations,
            seed: seed
        )
    }

    func resolveTasks() throws -> [GraphSearchTask] {
        if let tasksPath {
            let url = URL(fileURLWithPath: (tasksPath as NSString).expandingTildeInPath)
            return try GraphStructureSearch.loadTasks(fromJSONLAt: url)
        }
        return [GraphSearchTask(id: "task-1", text: singleTask, task: singleTask)]
    }

    func resolveEndpointURL(spec: ComposeSpec) -> URL? {
        if let endpoint { return URL(string: endpoint) }
        if let running = ComposeRecord.running(spec.name) {
            return URL(string: "http://127.0.0.1:\(running.port)")
        }
        return nil
    }

    func render(_ result: GraphStructureSearchResult) throws {
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(result.run)
            print(String(decoding: data, as: UTF8.self))
            return
        }
        let r = result.run
        print(String(format: "compose search %@.%@: winner=%@ score=%.3f (baseline=%.3f) rollouts=%d tokens=%d cost=$%.4f stop=%@",
                     r.domain, r.targetName, r.winningCandidateId, r.winningScore, r.baselineScore, r.rolloutsUsed, r.tokensUsed, r.costUsed, r.stopReason))
        for entry in r.entries {
            let status = entry.isWinner ? "WINNER" : (entry.admitted ? "ADMIT" : "REJECT")
            let reason = entry.reasons.isEmpty ? "" : " (\(entry.reasons.joined(separator: "; ")))"
            print(String(format: "  [%@] %@ gen=%d score=%.3f %@%@", status, entry.candidateId, entry.generation, entry.score, entry.mutation, reason))
        }
    }
}
