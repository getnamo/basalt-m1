import BasaltCore
import Foundation

public struct ContainerSandboxRunner: Sendable {
    public let driver: any ContainerRuntimeDriving

    public init(driver: any ContainerRuntimeDriving = ContainerRuntimeDriver()) {
        self.driver = driver
    }

    public func buildLaunchSpec(
        context: BenchmarkTaskContext,
        rawImage: String,
        resources: SystemProfiler.SystemResources
    ) throws -> ContainerLaunchSpec {
        let composeService = context.task.params["container"]?.stringValue.flatMap { context.spec.containers[$0] }
        let ref = try ContainerImageRef.parse(composeService?.image ?? rawImage)
        if context.task.params["require_pinned"]?.boolValue == true, !ref.isPinnedDigest {
            throw ContainerRegistryError.verificationRequired("Benchmark sandbox requires pinned @sha256:... image, got '\(ref.canonical)'")
        }
        let requestedMB = context.task.params["memory_mb"]?.intValue
            ?? composeService?.memoryGB.map { Int($0 * 1024) }
        let memoryMB = ContainerMemoryBudget.cappedMemoryMB(requestedMB: requestedMB, resources: resources)
        var mounts = (composeService?.readOnlyMounts ?? []).compactMap(Self.parseMount)
        if let dataset = context.task.dataset, !dataset.isEmpty {
            mounts.append(ContainerMount(hostPath: dataset, containerPath: "/workspace/dataset", readOnly: true))
        }
        let cmd = parseCommand(context.task.params["command"]?.stringValue)
        var spec = ContainerLaunchSpec(
            name: "basalt-bench-\(context.suiteName)-\(UUID().uuidString.prefix(8))",
            image: ref,
            command: cmd.isEmpty ? (composeService?.command ?? []) : cmd,
            readOnlyMounts: mounts,
            memoryLimitMB: memoryMB
        )
        spec.cpuCores = max(1, context.task.params["cpus"]?.intValue ?? composeService?.cpus ?? 2)
        if let netRaw = context.task.params["network"]?.stringValue ?? composeService?.network,
           let net = ContainerNetworkPolicy(rawValue: netRaw) {
            spec.network = net
        }
        return spec
    }

    private static func parseMount(_ raw: String) -> ContainerMount? {
        let parts = raw.split(separator: ":", maxSplits: 2, omittingEmptySubsequences: false).map(String.init)
        guard parts.count >= 2 else { return nil }
        return ContainerMount(hostPath: parts[0], containerPath: parts[1], readOnly: parts.count < 3 || parts[2] != "rw")
    }

    public func run(context: BenchmarkTaskContext, rawImage: String) async throws -> BenchmarkAdapterOutput {
        let start = ContinuousClock.now
        let resources = await SystemProfiler().detectResources()
        let spec = try buildLaunchSpec(context: context, rawImage: rawImage, resources: resources)
        let runtime = context.task.params["runtime"]?.stringValue.flatMap(ContainerRuntimeKind.init(rawValue:)) ?? .auto
        let openAIBase = context.endpoint.baseURL.appendingPathComponent("v1").absoluteString
        let env: [String: String] = [
            "OPENAI_API_BASE": openAIBase,
            "BASALT_MODEL": context.resolvedModelName,
            "BASALT_SEED": "\(context.seed)",
        ]
        let result = try await driver.run(spec: spec, environment: env, runtime: runtime)
        let elapsedMs = Double((ContinuousClock.now - start) / .milliseconds(1))
        let passed = result.exitCode == 0
        var sample = BenchmarkSampleRecord(
            id: "\(context.task.adapter)-sandbox-0",
            adapter: context.task.adapter,
            model: context.resolvedModelName,
            prompt: "sandbox:\(spec.image.canonical)",
            answer: result.stdout.trimmingCharacters(in: .whitespacesAndNewlines),
            score: passed ? 1.0 : 0.0
        )
        sample.latencyMs = elapsedMs
        sample.passed = passed
        sample.metadata["container_image"] = spec.image.canonical
        sample.metadata["container_runtime"] = result.runtime.rawValue
        sample.metadata["container_exit_code"] = "\(result.exitCode)"
        return BenchmarkAdapterOutput(
            samples: [sample],
            metrics: ["accuracy": sample.score, "p50_ms": elapsedMs]
        )
    }

    private func parseCommand(_ raw: String?) -> [String] {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        return raw.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
    }
}
