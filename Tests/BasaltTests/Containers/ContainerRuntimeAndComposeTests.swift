import ArgumentParser
import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore

@Suite("ContainerRuntimeDriver, Compose containers: schema & Benchmark Sandboxes (#1122)")
struct ContainerRuntimeAndComposeTests {
    @Test("Runtime detection prefers apple/container -> docker -> podman and respects explicit override")
    func runtimeDetectionPriority() {
        let allAvailable: (String) -> String? = { name in "/usr/local/bin/\(name)" }
        let auto = ContainerRuntimeCommandBuilder.detectExecutable(requested: .auto, lookup: allAvailable)
        #expect(auto?.kind == .appleContainer)
        #expect(auto?.path == "/usr/local/bin/container")

        let onlyDockerAndPodman: (String) -> String? = { name in name == "container" ? nil : "/usr/bin/\(name)" }
        let fallback = ContainerRuntimeCommandBuilder.detectExecutable(requested: .auto, lookup: onlyDockerAndPodman)
        #expect(fallback?.kind == .docker)

        let forcedPodman = ContainerRuntimeCommandBuilder.detectExecutable(requested: .podman, lookup: allAvailable)
        #expect(forcedPodman?.kind == .podman)

        let none = ContainerRuntimeCommandBuilder.detectExecutable(requested: .auto) { _ in nil }
        #expect(none == nil)
    }

    @Test("Command builders pass credentials strictly via stdin, never argv, and apply unified memory + network caps")
    func securityAndCommandBuilders() throws {
        let appleLogin = ContainerRuntimeCommandBuilder.loginArguments(runtime: .appleContainer, registry: "cr.hf.co", username: "hf")
        #expect(appleLogin == ["registry", "login", "cr.hf.co", "--username", "hf", "--password-stdin"])
        #expect(!appleLogin.contains("hf_secret"))

        let dockerLogin = ContainerRuntimeCommandBuilder.loginArguments(runtime: .docker, registry: "cr.hf.co", username: "hf")
        #expect(dockerLogin == ["login", "cr.hf.co", "--username", "hf", "--password-stdin"])

        let ref = try ContainerImageRef.parse("cr.hf.co/eval/swe-bench:v1")
        var spec = ContainerLaunchSpec(
            name: "sandbox-1",
            image: ref,
            command: ["pytest"],
            readOnlyMounts: [ContainerMount(hostPath: "/tmp/ds", containerPath: "/workspace/ds", readOnly: true)],
            memoryLimitMB: 2048
        )
        spec.cpuCores = 4
        let args = ContainerRuntimeCommandBuilder.runArguments(runtime: .appleContainer, spec: spec, environment: ["SEED": "42"])
        #expect(args.contains("--memory"))
        #expect(args.contains("2048m"))
        #expect(args.contains("--network"))
        #expect(args.contains("none"))
        #expect(args.contains("/tmp/ds:/workspace/ds:ro"))
        #expect(args.last == "pytest")
    }

    @Test("ContainerMemoryBudget caps sandbox RAM cleanly against unified memory and MLX Metal budget")
    func unifiedMemoryBudgetCap() {
        let mac24GB = SystemProfiler.SystemResources(
            totalRAM: 24 * 1024 * 1024 * 1024,
            availableRAM: 16 * 1024 * 1024 * 1024,
            cpuCores: 12,
            gpuName: "Apple M4 Pro",
            gpuMemory: 18 * 1024 * 1024 * 1024,
            diskSpace: 100 * 1024 * 1024 * 1024,
            osVersion: "27.0",
            chipModel: "Apple M4 Pro"
        )
        let capped = ContainerMemoryBudget.cappedMemoryMB(requestedMB: 32_768, resources: mac24GB)
        #expect(capped == 6144)
        let reasonable = ContainerMemoryBudget.cappedMemoryMB(requestedMB: 2048, resources: mac24GB)
        #expect(reasonable == 2048)
    }

    @Test("ComposeFile parses containers: service blocks and validates refs, resources, mounts and network")
    func composeContainersSchema() throws {
        let sha = String(repeating: "f", count: 64)
        let yaml = """
        version: 2
        name: sandboxed-agent
        models:
          chat:
            source: mlx-community/Qwen3-4B-4bit
        pipeline:
          answer: chat
        containers:
          eval:
            image: cr.hf.co/evals/terminal-bench@sha256:\(sha)
            command: ["sh", "-c", "pytest"]
            memory_gb: 2.5
            cpus: 2
            network: none
            runtime: auto
            read_only_mounts:
              - ./data:/workspace/data
        """
        let spec = try ComposeFile.parse(yaml, file: "compose.yaml")
        #expect(spec.issues.isEmpty)
        let evalContainer = try #require(spec.containers["eval"])
        #expect(evalContainer.memoryGB == 2.5)
        #expect(evalContainer.cpus == 2)
        #expect(evalContainer.network == "none")

        let invalidYaml = """
        version: 2
        name: bad-sandbox
        models:
          chat:
            source: mlx-community/Qwen3-4B-4bit
        pipeline:
          answer: chat
        containers:
          eval:
            image: cr.hf.co/UPPER/BadRepo
            memory_gb: 0
            cpus: 200
            read_only_mounts:
              - ./data:relative/escape/../bad
        """
        #expect(throws: ServeConfigError.self) {
            _ = try ComposeFile.parse(invalidYaml, file: "bad.yaml")
        }
        var badContainerSpec = ComposeSpec(name: "bad-sandbox", models: ["chat": .init(source: .local("mlx-community/Qwen3-4B-4bit"))], answer: "chat")
        var badContainer = ComposeContainerSpec(image: "cr.hf.co/UPPER/BadRepo", memoryGB: 0, cpus: 200)
        badContainer.readOnlyMounts = ["./data:relative/escape/../bad"]
        badContainerSpec.containers["eval"] = badContainer
        #expect(badContainerSpec.issues.contains { $0.path.contains("containers.eval") })
    }

    @Test("Benchmark ContainerSandboxRunner invokes injected ContainerRuntimeDriver and parses CLI flags safely")
    func benchmarkSandboxRunnerAndCLI() async throws {
        struct StubRuntime: ContainerRuntimeDriving {
            func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult] { [] }
            func login(registry: String, username: String, token: String, runtime: ContainerRuntimeKind) async throws -> ContainerRuntimeKind { .appleContainer }
            func run(spec: ContainerLaunchSpec, environment: [String: String], runtime: ContainerRuntimeKind) async throws -> ContainerExecutionResult {
                ContainerExecutionResult(exitCode: 0, stdout: "ALL_TESTS_PASSED", stderr: "", runtime: .appleContainer)
            }
            func stop(name: String, runtime: ContainerRuntimeKind) async {}
        }

        let runner = ContainerSandboxRunner(driver: StubRuntime())
        let sha = String(repeating: "c", count: 64)
        var taskSpec = BenchmarkTaskSpec(adapter: "terminal-bench")
        taskSpec.params["container_image"] = .string("cr.hf.co/evals/terminal@sha256:\(sha)")
        taskSpec.params["require_pinned"] = .bool(true)
        taskSpec.params["command"] = .string("pytest -q")
        let spec = ComposeSpec(name: "bench", models: ["chat": .init(source: .local("org/m"))], answer: "chat")
        let context = BenchmarkTaskContext(
            spec: spec, suiteName: "swe", task: taskSpec, defaults: BenchmarkDefaultsSpec(),
            endpoint: BenchmarkEndpoint.mock(baseURL: URL(string: "http://127.0.0.1:8080")!) { _ in
                BenchmarkHTTPResponse(body: Data())
            }
        )
        let output = try await runner.run(context: context, rawImage: "cr.hf.co/evals/terminal@sha256:\(sha)")
        #expect(output.metrics["accuracy"] == 1.0)
        #expect(output.samples.first?.answer == "ALL_TESTS_PASSED")
        #expect(output.samples.first?.metadata["container_runtime"] == "apple-container")

        #expect(try ContainersCommand.parseAsRoot(["pull", "cr.hf.co/org/repo:v1", "--xet", "off", "--preserve-digests"]) is ContainersCommand.PullSubcommand)
        #expect(try ServeCommand.parse(["cr.hf.co/org/repo:v1"]).target == "cr.hf.co/org/repo:v1")
        #expect(try PublishSubcommand.parse(["./dir", "--container", "cr.hf.co/org/repo:v1", "--preserve-digests"]).container == "cr.hf.co/org/repo:v1")
    }
}
