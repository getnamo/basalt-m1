import ArgumentParser
import BasaltCore
import BasaltHarness
import BasaltInference
import Foundation

enum HarnessOptimizeMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case harness2
    case gepa
}

struct HarnessGEPAOptions: ParsableArguments {
    @Option(name: .long, help: "Optimization mode: harness2 | gepa")
    var mode: HarnessOptimizeMode = .harness2

    @Option(name: .long, help: "JSONL tasks file for --mode gepa")
    var tasks: String?

    @Option(name: .customLong("gepa-rollouts"), help: "Maximum rollout evaluations for GEPA")
    var gepaRollouts: Int = 24

    @Option(name: .customLong("gepa-minibatch"), help: "Training minibatch size per GEPA mutation")
    var gepaMinibatch: Int = 3

    @Option(name: .customLong("gepa-merge-every"), help: "Attempt complementary Pareto crossover every N mutations")
    var gepaMergeEvery: Int = 4

    @Option(name: .long, help: "Deterministic SplitMix64 seed for GEPA")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Optional live Basalt REST endpoint (e.g. http://127.0.0.1:8080)")
    var endpoint: String?

    @Option(name: .customLong("pareto-report"), help: "Write GEPA optimization report JSON to this path")
    var paretoReport: String?

    @Option(name: .customLong("then-train"), help: "Export high-scoring GEPA trajectories to SFT JSONL at this path")
    var thenTrain: String?

    func validate(task: String?) throws {
        if mode == .harness2 {
            let trimmed = task?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !trimmed.isEmpty else {
                throw ValidationError("--task is required when --mode harness2")
            }
            return
        }
        guard tasks != nil || !(task?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) else {
            throw ValidationError("--mode gepa requires --tasks <jsonl> or --task")
        }
        guard gepaRollouts >= 1, gepaMinibatch >= 1, gepaMergeEvery >= 1 else {
            throw ValidationError("--gepa-rollouts, --gepa-minibatch, and --gepa-merge-every must be >= 1")
        }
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
}

extension HarnessOptimizeCommand {
    func loadGEPAOrchestrator() async throws -> any ModelOrchestrating {
        if let endpoint = gepaOptions.endpoint, let url = URL(string: endpoint) {
            let engine = RemoteRESTInferenceEngine(endpoint: url, modelName: model)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            try await orchestrator.loadModel(path: model)
            return orchestrator
        }
        let expanded = (model as NSString).expandingTildeInPath
        let modelPath = FileManager.default.fileExists(atPath: expanded) ? expanded : ModelCache.resolve(repoId: model)?.path
        guard let modelPath else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let orchestrator = ModelOrchestratorActor(engine: MLXInferenceEngine())
        try await orchestrator.loadModel(path: modelPath)
        return orchestrator
    }

    func runGEPA(
        spec: HarnessSurfaceSpec,
        loaded: LoadedHarness,
        libraryStore: HarnessExperienceLibrary?
    ) async throws {
        let orchestrator = try await loadGEPAOrchestrator()
        defer { await orchestrator.shutdown() }
        let resolvedTasks: [GEPATask]
        if let tasksPath = gepaOptions.tasks {
            let url = URL(fileURLWithPath: (tasksPath as NSString).expandingTildeInPath)
            resolvedTasks = try GEPAOptimizer.loadTasks(fromJSONLAt: url)
        } else {
            resolvedTasks = [
                GEPATask(
                    id: HarnessExperienceLibrary.slugify(slug ?? String((task ?? "task").prefix(48))),
                    prompt: task ?? "",
                    domain: domain,
                    requiredTerms: requiredTerms
                ).withExtras(expectsJSON: expectsJSON)
            ]
        }
        var config = GEPAConfig(
            maxRollouts: gepaOptions.gepaRollouts,
            minibatchSize: gepaOptions.gepaMinibatch,
            mergeEvery: gepaOptions.gepaMergeEvery,
            seed: gepaOptions.seed
        )
        if let proposerMaxTokens {
            config.maxProposerTokens = proposerMaxTokens
        }
        let result = try await GEPAOptimizer(
            orchestrator: orchestrator,
            spec: spec,
            config: config,
            library: libraryStore
        ).optimize(tasks: resolvedTasks, base: loaded.tree, skipped: loaded.skipped)
        if let reportPath = gepaOptions.paretoReport {
            let outURL = URL(fileURLWithPath: (reportPath as NSString).expandingTildeInPath)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(result).write(to: outURL, options: .atomic)
        }
        if let thenTrainPath = gepaOptions.thenTrain {
            try Self.writeBetterTogetherJSONL(rows: result.betterTogetherRows, to: thenTrainPath)
        }
        try printJSON(result)
    }

    private static func writeBetterTogetherJSONL(rows: [GEPABetterTogetherRow], to rawPath: String) throws {
        let url = URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath)
        var lines: [String] = []
        lines.reserveCapacity(rows.count)
        for row in rows {
            let payload: [String: Any] = ["id": row.taskId, "score": row.score, "messages": row.messages]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
            if let str = String(data: data, encoding: .utf8) {
                lines.append(str)
            }
        }
        let content = lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n")
        try Data(content.utf8).write(to: url, options: .atomic)
    }
}
