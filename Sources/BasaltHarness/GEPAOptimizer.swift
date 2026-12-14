import BasaltCore
import Foundation

public struct GEPABetterTogetherRow: Codable, Sendable, Equatable {
    public let taskId: String
    public let score: Double
    public let messages: [[String: String]]
}

public struct GEPAOptimizationResult: Codable, Sendable, Equatable {
    public let bestCandidateId: String
    public let meanParetoScore: Double
    public let chosenDelta: [String: String]
    public let chosenTree: HarnessTree
    public let frontier: [GEPACandidateRecord]
    public let bestScoreByTask: [String: Double]
    public let rolloutsUsed: Int
    public let mutationsProposed: Int
    public let minibatchAccepted: Int
    public let mergesAttempted: Int
    public let mergesAccepted: Int
    public let betterTogetherRows: [GEPABetterTogetherRow]
    public let librarySlug: String?
    public let warnings: [String]
}

struct GEPAMutableRunState {
    var pool: GEPAParetoPool
    var rng: SplitMix64
    var rolloutsUsed = 0
    var nextGeneration = 1
    var mutationsProposed = 0
    var minibatchAccepted = 0
    var mergesAttempted = 0
    var mergesAccepted = 0
    var bestDeliverables: [String: [String: String]] = [:]
    var cachedEvals: [String: [String: (score: Double, trace: GEPAInstanceTrace)]] = [:]
    var seenCandidateFiles: Set<[String: String]> = []
    var consecutiveRejectedProposals = 0
    var warnings: [String] = []
    var siblings: [HarnessTree] = []
}

public struct GEPAOptimizer: Sendable {
    public let orchestrator: any ModelOrchestrating
    public let spec: HarnessSurfaceSpec
    public let config: GEPAConfig
    public let library: HarnessExperienceLibrary?

    public init(
        orchestrator: any ModelOrchestrating,
        spec: HarnessSurfaceSpec,
        config: GEPAConfig = GEPAConfig(),
        library: HarnessExperienceLibrary? = nil
    ) {
        self.orchestrator = orchestrator
        self.spec = spec
        self.config = config
        self.library = library
    }

    public static func loadTasks(fromJSONLAt url: URL) throws -> [GEPATask] {
        let content = try String(contentsOf: url, encoding: .utf8)
        let lines = content.split(whereSeparator: \.isNewline).map(String.init)
        var tasks: [GEPATask] = []
        let decoder = JSONDecoder()
        for rawLine in lines {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
            tasks.append(try decoder.decode(GEPATask.self, from: data))
        }
        guard !tasks.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "gepa: tasks file '\(url.path)' contains zero tasks")
        }
        return deduplicateTaskIds(tasks)
    }

    static func deduplicateTaskIds(_ tasks: [GEPATask]) -> [GEPATask] {
        var used: Set<String> = []
        return tasks.map { task in
            var candidate = task.id.isEmpty ? "task" : task.id
            var suffix = 2
            while !used.insert(candidate).inserted {
                candidate = "\(task.id.isEmpty ? "task" : task.id)-\(suffix)"
                suffix += 1
            }
            return candidate == task.id ? task : task.withId(candidate)
        }
    }

    public static func partitionTasks(_ tasks: [GEPATask], seed: UInt64) -> (train: [GEPATask], pareto: [GEPATask]) {
        let explicitTrain = tasks.filter { $0.split == .train }
        let explicitPareto = tasks.filter { $0.split == .pareto }
        if !explicitTrain.isEmpty && !explicitPareto.isEmpty {
            return (explicitTrain, explicitPareto)
        }
        if tasks.count == 1 {
            return (tasks, tasks)
        }
        var rng = SplitMix64(seed: seed)
        var shuffled = tasks
        for i in shuffled.indices.dropLast() {
            let j = i + Int(rng.next() % UInt64(shuffled.count - i))
            if i != j { shuffled.swapAt(i, j) }
        }
        let paretoCount = max(1, shuffled.count / 2)
        let pareto = Array(shuffled.prefix(paretoCount))
        let train = Array(shuffled.dropFirst(paretoCount))
        return (train.isEmpty ? shuffled : train, pareto)
    }

    public func optimize(
        tasks: [GEPATask],
        base: HarnessTree,
        skipped: [HarnessSkippedFile] = []
    ) async throws -> GEPAOptimizationResult {
        _ = try config.validate()
        guard !tasks.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "gepa: tasks array must not be empty")
        }
        try HarnessLeakGuard.assertClean(harness: base)
        let uniqueTasks = Self.deduplicateTaskIds(tasks)
        let baseReport = HarnessValidator.validate(base, spec: spec)
        let partitioned = Self.partitionTasks(uniqueTasks, seed: config.seed)
        var state = GEPAMutableRunState(
            pool: GEPAParetoPool(paretoTaskIds: partitioned.pareto.map(\.id)),
            rng: SplitMix64(seed: config.seed)
        )
        state.warnings += skipped.map { "skipped \($0)" }
        state.siblings.append(base)
        state.seenCandidateFiles.insert(base.files)
        let seedEval = try await evaluateSplit(
            tasks: partitioned.pareto,
            tree: base,
            base: base,
            candidateId: "c0",
            split: .pareto,
            state: &state
        )
        state.pool.admit(GEPACandidateRecord(
            id: "c0",
            parentIDs: [],
            sourceOperation: "seed",
            delta: [:],
            metrics: GEPAEvalMetrics(
                scoresByTask: seedEval.scores,
                totalTokens: seedEval.totalTokens,
                failures: seedEval.traces.filter { !$0.conforms || !$0.delivered || !$0.loopFree || $0.score < 0.99 }
            ),
            generation: 0
        ))
        let libIndex = await GEPAProposalSupport.loadLibraryIndex(library: library, domain: partitioned.train[0].domain, warnings: &state.warnings)
        try await runEvolutionLoop(
            partitioned: partitioned,
            base: base,
            baseReport: baseReport,
            libraryIndex: libIndex,
            state: &state
        )
        return await GEPAProposalSupport.buildFinalResult(
            tasks: uniqueTasks,
            paretoTasks: partitioned.pareto,
            base: base,
            spec: spec,
            library: library,
            state: &state
        )
    }

    private func runEvolutionLoop(
        partitioned: (train: [GEPATask], pareto: [GEPATask]),
        base: HarnessTree,
        baseReport: HarnessValidationReport,
        libraryIndex: String,
        state: inout GEPAMutableRunState
    ) async throws {
        let maxSteps = max(1, config.maxRollouts)
        var step = 0
        while state.rolloutsUsed < config.maxRollouts && step < maxSteps && state.consecutiveRejectedProposals < 3 {
            step += 1
            if step % config.mergeEvery == 0 && state.pool.frontierIds.count >= 2 {
                let progressed = try await attemptMergeStep(
                    partitioned: partitioned, base: base, baseReport: baseReport, libraryIndex: libraryIndex, state: &state
                )
                if progressed { continue }
            }
            let canMutate = try await attemptMutationStep(
                partitioned: partitioned, base: base, baseReport: baseReport, libraryIndex: libraryIndex, state: &state
            )
            if !canMutate { break }
        }
    }
}
