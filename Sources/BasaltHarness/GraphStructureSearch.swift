import Foundation
import BasaltCore

public struct GraphEvaluator: Sendable {
    public let run: @Sendable (ComposeGraphSpec, ComposeSpec, GraphInput) async throws -> GraphRunResponse

    public init(run: @escaping @Sendable (ComposeGraphSpec, ComposeSpec, GraphInput) async throws -> GraphRunResponse) {
        self.run = run
    }
}

public struct GraphStructureSearchResult: Sendable, Equatable {
    public let run: SearchRun
    public let winningGraph: ComposeGraphSpec
    public let winningGraphYAML: String
    public let baselineScore: GraphMultiTaskScore
    public let winningScore: GraphMultiTaskScore
    public let improved: Bool
}

public actor GraphStructureSearch {
    private let evaluator: GraphEvaluator
    private let library: HarnessExperienceLibrary?
    private let now: @Sendable () -> Double
    private let logger = BasaltLogger(module: "GraphStructureSearch")
    private var activeRunEpoch: UInt64 = 0

    public init(
        evaluator: GraphEvaluator,
        library: HarnessExperienceLibrary? = nil,
        now: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.evaluator = evaluator
        self.library = library
        self.now = now
    }

    public static func loadTasks(fromJSONLAt url: URL) throws -> [GraphSearchTask] {
        let content = try String(contentsOf: url, encoding: .utf8)
        let decoder = JSONDecoder()
        var tasks: [GraphSearchTask] = []
        for rawLine in content.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
            tasks.append(try decoder.decode(GraphSearchTask.self, from: data))
        }
        guard !tasks.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "compose search: tasks file '\(url.path)' contains zero tasks")
        }
        return tasks
    }

    public func search(
        spec: ComposeSpec,
        graphName: String = ComposeSpec.defaultPipeline,
        tasks: [GraphSearchTask],
        budget: GraphSearchBudget = GraphSearchBudget(),
        domain: String? = nil,
        avoidFailedVariants: Bool = true
    ) async throws -> GraphStructureSearchResult {
        _ = try budget.validate()
        guard spec.graphs[graphName] != nil else {
            throw BasaltError.invalidRequestStructure(details: "compose search: graph '\(graphName)' is not declared")
        }
        let trainTasks = tasks.filter { $0.split == .train }
        let evalTasks = trainTasks.isEmpty ? tasks : trainTasks
        guard !evalTasks.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "compose search: at least one evaluation task is required")
        }
        guard tasks.allSatisfy({ $0.weight.isFinite && $0.weight > 0 }) else {
            throw BasaltError.invalidRequestStructure(details: "compose search: task weights must be finite and > 0")
        }
        activeRunEpoch &+= 1
        let epoch = activeRunEpoch
        let startTime = now()
        let effectiveDomain = domain ?? spec.name
        let avoided = await loadAvoidedSignatures(domain: effectiveDomain, enabled: avoidFailedVariants)
        try ensureActive(epoch: epoch)

        var state = GraphSearchState(
            runId: "graph-search-\(HarnessExperienceLibrary.slugify(effectiveDomain))-\(UUID().uuidString.prefix(8))",
            domain: effectiveDomain,
            graphName: graphName,
            baseSpec: spec,
            budget: budget,
            tasks: evalTasks
        )
        state.avoidedSignatures = avoided
        return try await executeSearchLoop(state: &state, spec: spec, epoch: epoch, startTime: startTime)
    }
}

private extension GraphStructureSearch {
    enum EvalOutcome {
        case complete(GraphMultiTaskScore)
        case budgetExhausted(String, [GraphTaskEvaluation])
    }

    func executeSearchLoop(
        state: inout GraphSearchState,
        spec: ComposeSpec,
        epoch: UInt64,
        startTime: Double
    ) async throws -> GraphStructureSearchResult {
        var rng = SplitMix64(seed: state.budget.seed)
        do {
            let baseline = GraphSearchCandidate(
                id: "baseline",
                parentId: nil,
                generation: 0,
                mutation: "baseline",
                signature: ComposeGraphMutator.signature(of: state.bestGraph),
                graph: state.bestGraph
            )
            let baseStopped = try await evaluateAndRecord(baseline, spec: spec, state: &state, epoch: epoch, startTime: startTime)
            if !baseStopped {
                try await runGenerations(spec: spec, state: &state, rng: &rng, epoch: epoch, startTime: startTime)
            }
            try ensureActive(epoch: epoch)
        } catch let error where Self.isCancellation(error) {
            state.markStopped("cancelled")
            await persistShielded(state: state, startTime: startTime)
            throw CancellationError()
        }
        let run = state.toSearchRun(elapsedSeconds: max(0, now() - startTime), createdAt: ISO8601DateFormatter().string(from: Date()))
        await persistShielded(run: run)
        let emptyScore = GraphSearchScorer.aggregate([])
        let baselineScore = state.baselineScore ?? emptyScore
        let winningScore = state.bestScore ?? baselineScore
        return GraphStructureSearchResult(
            run: run,
            winningGraph: state.bestGraph,
            winningGraphYAML: run.winningGraphYAML ?? "",
            baselineScore: baselineScore,
            winningScore: winningScore,
            improved: state.bestCandidateId != "baseline"
        )
    }

    func runGenerations(
        spec: ComposeSpec,
        state: inout GraphSearchState,
        rng: inout SplitMix64,
        epoch: UInt64,
        startTime: Double
    ) async throws {
        for generation in 1 ... state.budget.maxGenerations {
            if let breach = state.budgetBreach(elapsedSeconds: max(0, now() - startTime)) {
                state.markStopped(breach)
                return
            }
            let parent = state.selectParent(using: &rng)
            var seen = state.seenSignatures
            let proposalContext = GraphProposalContext(
                graphName: state.graphName,
                spec: spec,
                count: state.budget.candidatesPerGeneration,
                avoidedSignatures: state.avoidedSignatures,
                failureHints: state.bestScore?.failureReasons ?? []
            )
            let proposed = ComposeGraphMutator.propose(
                from: parent.graph,
                context: proposalContext,
                seenSignatures: &seen,
                rng: &rng
            )
            for sig in seen { _ = state.registerSeenSignature(sig) }
            for invalid in proposed.rejected {
                let rejID = state.allocateCandidateId(prefix: "rej")
                state.recordStaticRejection(
                    candidateId: rejID,
                    parentId: parent.id,
                    generation: generation,
                    rejected: invalid
                )
            }
            if proposed.proposals.isEmpty {
                state.markStopped("no novel valid mutations")
                return
            }
            for proposal in proposed.proposals {
                let candidate = GraphSearchCandidate(
                    id: state.allocateCandidateId(),
                    parentId: parent.id,
                    generation: generation,
                    mutation: proposal.description,
                    signature: proposal.signature,
                    graph: proposal.graph
                )
                if try await evaluateAndRecord(candidate, spec: spec, state: &state, epoch: epoch, startTime: startTime) {
                    return
                }
            }
        }
    }
}

private extension GraphStructureSearch {
    func evaluateAndRecord(
        _ candidate: GraphSearchCandidate,
        spec: ComposeSpec,
        state: inout GraphSearchState,
        epoch: UInt64,
        startTime: Double
    ) async throws -> Bool {
        let outcome = try await evaluateCandidate(candidate, spec: spec, state: &state, epoch: epoch, startTime: startTime)
        switch outcome {
        case .complete(let score):
            state.recordEvaluation(candidate, score: score)
            if let breach = state.budgetBreach(elapsedSeconds: max(0, now() - startTime)) {
                state.markStopped(breach)
                return true
            }
            return false
        case .budgetExhausted(let reason, let partial):
            state.recordIncompleteCandidate(candidate, partialEvaluations: partial, reason: reason)
            return true
        }
    }

    func evaluateCandidate(
        _ candidate: GraphSearchCandidate,
        spec: ComposeSpec,
        state: inout GraphSearchState,
        epoch: UInt64,
        startTime: Double
    ) async throws -> EvalOutcome {
        var evals: [GraphTaskEvaluation] = []
        do {
            for task in state.tasks {
                try ensureActive(epoch: epoch)
                if let breach = state.budgetBreach(elapsedSeconds: max(0, now() - startTime)) {
                    return .budgetExhausted(breach, evals)
                }
                let input = task.asGraphInput(seed: state.budget.seed)
                let response = try await evaluator.run(candidate.graph, spec, input)
                try ensureActive(epoch: epoch)
                let taskEval = GraphSearchScorer.evaluateTask(task, response: response)
                state.recordRolloutUsage(tokens: taskEval.tokens, cost: taskEval.cost)
                evals.append(taskEval)
            }
            return .complete(GraphSearchScorer.aggregate(evals, weights: state.taskWeights))
        } catch let error where Self.isCancellation(error) {
            state.recordIncompleteCandidate(candidate, partialEvaluations: evals, reason: "cancelled")
            throw CancellationError()
        }
    }

    static func isCancellation(_ error: any Error) -> Bool {
        if error is CancellationError || Task.isCancelled { return true }
        if case BasaltError.inferenceError("Cancelled") = error { return true }
        return false
    }

    func ensureActive(epoch: UInt64) throws {
        if Task.isCancelled || epoch != activeRunEpoch {
            throw CancellationError()
        }
    }

    func loadAvoidedSignatures(domain: String, enabled: Bool) async -> Set<String> {
        guard enabled, let library else { return [] }
        do {
            return try await library.failedVariantSignatures(domain: domain, kind: .composeGraph)
        } catch {
            logger.warn("failed to load avoided variant signatures for domain '\(domain)': \(error)")
            return []
        }
    }

    func persistShielded(state: GraphSearchState, startTime: Double) async {
        let run = state.toSearchRun(elapsedSeconds: max(0, now() - startTime), createdAt: ISO8601DateFormatter().string(from: Date()))
        await persistShielded(run: run)
    }

    func persistShielded(run: SearchRun) async {
        guard let library else { return }
        let log = logger
        await withTaskCancellationShield {
            do {
                _ = try await library.recordSearchRun(run)
            } catch {
                log.warn("failed to persist search run '\(run.runId)': \(error)")
            }
        }
    }
}
