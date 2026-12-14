import ArgumentParser
import BasaltCore
import Foundation

extension ClusterCommand {
    public struct RingPlan: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "ring-plan",
            abstract: "Generate an MLX Ring Attention hostfile from paired cluster configuration (#1000 P3)"
        )

        @Option(name: .long, help: "Cluster config path (default: ~/.basalt/cluster.json)")
        var config: String?

        @Option(name: .long, help: "Ring transport backend: auto | ring | jaccl (default: auto)")
        var backend: RingTransportBackend = .auto

        @Option(name: .customLong("base-port"), help: "Base TCP port for rank 0 coordinator; peers get basePort + rank (default: 29500)")
        var basePort: Int = RingHostfilePlan.defaultBasePort

        @Option(name: .long, help: "Write MLX hostfile JSON ([[host:port], ...]) to this path")
        var out: String?

        @Flag(name: .long, help: "Output structured JSON summary")
        var json = false

        public init() {}

        public func validate() throws {
            guard (1 ... 65_535).contains(basePort) else {
                throw ValidationError("--base-port must be in 1...65535, got \(basePort)")
            }
            if let out, out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--out must not be empty")
            }
        }

        public func buildPlan() throws -> RingHostfilePlan {
            let url = ClusterCommand.resolveConfigURL(config)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ValidationError("Cluster config not found at \(url.path). Run 'basalt cluster pair --bind <ip> --peers <host:port>' first.")
            }
            let nodeConfig: ClusterNodeConfig
            do {
                nodeConfig = try ClusterCommand.loadConfig(from: url)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            do {
                return try RingHostfilePlan.generate(from: nodeConfig, backend: backend, basePort: basePort)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        public mutating func run() async throws {
            let plan = try buildPlan()
            let writtenPath = try writeHostfileIfRequested(plan)
            if json {
                try printJSONSummary(plan: plan, outputPath: writtenPath)
            } else {
                try printHumanSummary(plan: plan, outputPath: writtenPath)
            }
        }

        private func writeHostfileIfRequested(_ plan: RingHostfilePlan) throws -> String? {
            guard let out else { return nil }
            let expanded = (out.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).expandingTildeInPath
            let outURL = URL(fileURLWithPath: expanded)
            let parent = outURL.deletingLastPathComponent()
            if !FileManager.default.fileExists(atPath: parent.path) {
                try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
            }
            try plan.hostfileJSONData().write(to: outURL, options: .atomic)
            return outURL.path
        }

        private func printJSONSummary(plan: RingHostfilePlan, outputPath: String?) throws {
            let summary = RingPlanJSONOutput(
                backend: plan.backend,
                basePort: plan.basePort,
                worldSize: plan.worldSize,
                coordinatorAddress: plan.coordinatorAddress,
                ranks: plan.ranks,
                entries: plan.entries,
                outputPath: outputPath
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(summary)
            print(String(decoding: data, as: UTF8.self))
        }

        private func printHumanSummary(plan: RingHostfilePlan, outputPath: String?) throws {
            print("Ring Attention Hostfile Plan (backend=\(plan.backend.rawValue), worldSize=\(plan.worldSize)):")
            for entry in plan.entries {
                let role = entry.isCoordinator ? "coordinator (serve)" : "worker (ring-worker)"
                print("  rank \(entry.rank) [\(entry.peerId)] -> \(entry.address)  [\(role)]")
            }
            if let outputPath {
                print("  Wrote hostfile: \(outputPath)")
            } else {
                print(try plan.hostfileJSONString())
            }
        }
    }
}

private struct RingPlanJSONOutput: Codable, Sendable {
    let backend: RingTransportBackend
    let basePort: Int
    let worldSize: Int
    let coordinatorAddress: String?
    let ranks: [[String]]
    let entries: [RingHostfilePlan.RankEntry]
    let outputPath: String?
}
