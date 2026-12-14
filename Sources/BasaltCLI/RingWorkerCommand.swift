import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct RingWorkerCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "ring-worker",
        abstract: "Internal worker process for distributed Ring Attention (#1000)",
        shouldDisplay: false
    )

    @Option(name: .customLong("model"), help: "Model repo ID or local path")
    var model: String?

    @Option(name: .customLong("model-path"), help: "Explicit local path to model directory")
    var modelPath: String?

    @Option(
        name: [.customLong("experimental-ring-attention"), .customLong("experimental-ring-kv")],
        help: "Number of ring shards (2-64)"
    )
    var shards: Int

    @Option(name: .customLong("experimental-ring-hostfile"), help: "Path to MLX ring JSON hostfile (falls back to MLX_HOSTFILE)")
    var hostfile: String?

    @Option(name: .customLong("experimental-ring-backend"), help: "Distributed backend for Ring Attention (#1000 P3): auto | ring | jaccl (default: auto)")
    var backend: RingTransportBackend = .auto

    @Option(name: .customLong("rank"), help: "Worker rank in 1..<shards (falls back to MLX_RANK)")
    var rank: Int?

    @Option(name: .customLong("connect-attempts"), help: "Ring connection retry rounds while waiting for rank 0")
    var connectAttempts: Int = 12

    func resolveHostfile() throws -> String {
        guard let path = hostfile ?? ProcessInfo.processInfo.environment["MLX_HOSTFILE"], !path.isEmpty else {
            throw ValidationError("ring-worker requires --experimental-ring-hostfile or MLX_HOSTFILE")
        }
        return path
    }

    func resolveRank() throws -> Int {
        if let rank { return rank }
        guard let raw = ProcessInfo.processInfo.environment["MLX_RANK"], let parsed = Int(raw) else {
            throw ValidationError("ring-worker requires --rank or MLX_RANK")
        }
        return parsed
    }

    func resolveModelPath() throws -> String {
        if let modelPath {
            let trimmed = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                return (trimmed as NSString).expandingTildeInPath
            }
        }
        guard let model else {
            throw ValidationError("ring-worker requires --model or --model-path")
        }
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ValidationError("ring-worker requires --model or --model-path")
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) { return expanded }
        if let cached = ModelCache.resolve(repoId: trimmed)?.path { return cached }
        throw ValidationError("model '\(trimmed)' not found locally; pass a local directory or download it first")
    }

    func validate() throws {
        if model != nil, modelPath != nil {
            throw ValidationError("ring-worker accepts either --model or --model-path, not both")
        }
        let chosen = (modelPath ?? model)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !chosen.isEmpty else {
            throw ValidationError("ring-worker requires a non-empty --model or --model-path")
        }
        guard shards >= 2, RingAttentionShards.range.contains(shards) else {
            throw ValidationError("--experimental-ring-attention must be in 2...\(RingAttentionShards.range.upperBound) for ring-worker, got \(shards)")
        }
        let resolvedRank = try resolveRank()
        guard resolvedRank >= 1, resolvedRank < shards else {
            throw ValidationError("ring-worker rank must be in 1..<\(shards), got \(resolvedRank)")
        }
        let resolvedHostfile = try resolveHostfile()
        let parsed = try RingHostfilePlan.loadHostfile(path: resolvedHostfile)
        guard parsed.worldSize == shards else {
            throw ValidationError("hostfile \(resolvedHostfile) defines \(parsed.worldSize) ranks, expected \(shards)")
        }
        guard connectAttempts >= 1 else {
            throw ValidationError("--connect-attempts must be at least 1, got \(connectAttempts)")
        }
    }

    mutating func run() async throws {
        let resolvedHostfile = try resolveHostfile()
        let resolvedRank = try resolveRank()
        let resolvedModel = try resolveModelPath()
        let config = RingWorkerRunner.Config(
            modelPath: resolvedModel,
            shards: shards,
            hostfile: resolvedHostfile,
            rank: resolvedRank,
            backend: backend,
            connectAttempts: connectAttempts
        )
        try await RingWorkerRunner.run(config) { readyLine in
            FileHandle.standardOutput.write(Data((readyLine + "\n").utf8))
        }
    }
}
