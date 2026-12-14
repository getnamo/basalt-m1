import Foundation
import ArgumentParser
import BasaltCore
import BasaltBench

struct BenchCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "bench",
        abstract: "Inspect benchmark adapters, compare run artifacts, and export verified leaderboard submission bundles (#492)",
        subcommands: [List.self, Compare.self, Submit.self, Monitorability.self]
    )

    @Flag(name: .customLong("uma-oracle"), help: "Run active UMA hardware oracle & zero-swap probe")
    var umaOracle = false

    @Flag(name: .customLong("json"), help: "Emit UMA oracle report as JSON")
    var json = false

    @Option(name: .customLong("model-bytes"), help: "Model weight bytes moved per forward pass")
    var modelBytes: UInt64 = 4_000_000_000

    @Option(name: .customLong("tokens"), help: "Tokens processed during the oracle probe")
    var tokens: Int = 128

    @Option(name: .customLong("duration-seconds"), help: "Probe duration in seconds")
    var durationSeconds: Double = 1.0

    func run() async throws {
        if umaOracle {
            try await Self.runUMAOracle(json: json, modelBytes: modelBytes, tokens: tokens, durationSeconds: durationSeconds)
            return
        }
        throw CleanExit.helpRequest(self)
    }

    struct List: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "list",
            abstract: "List registered benchmark adapters and leaderboard submission targets"
        )

        @Flag(name: .customLong("json"), help: "Emit adapters and submission targets as JSON")
        var json = false

        func run() async throws {
            let descriptors = BenchmarkAdapterRegistry.standard.allDescriptors
            let targets = SubmissionTarget.allCases.map(\.rawValue)
            if json {
                let payload: [String: Any] = [
                    "adapters": descriptors.map { [
                        "id": $0.id,
                        "tier": $0.tier.rawValue,
                        "summary": $0.summary,
                        "default_submission_target": $0.defaultSubmissionTarget?.rawValue ?? "",
                    ] },
                    "submission_targets": targets,
                ]
                let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
                print(String(decoding: data, as: UTF8.self))
                return
            }
            print("Adapters (\(descriptors.count)):")
            for item in descriptors {
                let id = item.id.padding(toLength: 20, withPad: " ", startingAt: 0)
                let tier = item.tier.rawValue.padding(toLength: 16, withPad: " ", startingAt: 0)
                print("  \(id) \(tier) \(item.summary)")
            }
            print("\nSubmission targets (\(targets.count)): \(targets.joined(separator: ", "))")
        }
    }

    struct Compare: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "compare",
            abstract: "Compare two BenchmarkRunArtifact JSON files and report metric deltas and sample regressions"
        )

        @Argument(help: "Path to baseline artifact.json")
        var baselinePath: String

        @Argument(help: "Path to candidate artifact.json")
        var candidatePath: String

        @Option(name: .customLong("tolerance"), help: "Relative change tolerance before flagging improvement/regression (default: 0.02)")
        var tolerance: Double = 0.02

        @Flag(name: .customLong("json"), help: "Print comparison report as JSON")
        var json = false

        @Flag(name: .customLong("fail-on-regression"), help: "Exit non-zero when any metric or sample regresses")
        var failOnRegression = false

        func run() async throws {
            let baseline = try BenchCommand.loadArtifact(baselinePath)
            let candidate = try BenchCommand.loadArtifact(candidatePath)
            let report = BenchmarkComparator.compare(
                baseline: baseline, candidate: candidate, relativeTolerance: tolerance
            )
            if json {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
            } else {
                print(report.markdownTable)
            }
            if failOnRegression, report.hasRegressions {
                throw ExitCode.failure
            }
        }
    }

    struct Submit: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "submit",
            abstract: "Validate a BenchmarkRunArtifact and export a dry-run leaderboard submission bundle"
        )

        @Argument(help: "Path to artifact.json")
        var artifactPath: String

        @Option(name: .customLong("target"), help: "Submission target (\(SubmissionTarget.allCases.map(\.rawValue).joined(separator: ", ")))")
        var target: String

        @Option(name: .customLong("output-dir"), help: "Destination directory for the submission bundle")
        var outputDir: String?

        @Option(name: .customLong("api-key-env"), help: "Environment variable name holding the target credential")
        var apiKeyEnv: String?

        @Option(name: .customLong("endpoint"), help: "Optional custom submission endpoint URL")
        var endpoint: String?

        @Option(name: .customLong("subset"), help: "Optional benchmark subset or repository identifier")
        var subset: String?

        @Option(name: .customLong("split"), help: "Optional dataset split (e.g. validation or test)")
        var split: String?

        @Flag(name: .customLong("dry-run"), help: "Export verified submission files and print upload plan without network egress")
        var dryRun = false

        func run() async throws {
            guard let parsedTarget = SubmissionTarget(rawValue: target) else {
                let allowed = SubmissionTarget.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("unknown --target '\(target)'; expected one of \(allowed)")
            }
            if let apiKeyEnv, let issue = BenchmarkSecretGuard.apiKeyEnvIssue(apiKeyEnv, path: "--api-key-env") {
                throw ValidationError(issue.message)
            }
            let artifact = try BenchCommand.loadArtifact(artifactPath)
            let submitSpec = BenchmarkSubmitSpec(
                target: parsedTarget, apiKeyEnv: apiKeyEnv,
                endpoint: endpoint, subset: subset, split: split
            )
            let defaultOut = URL(fileURLWithPath: artifactPath).deletingLastPathComponent()
                .appendingPathComponent("submissions/\(parsedTarget.rawValue)", isDirectory: true)
            let destination = outputDir.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true) } ?? defaultOut
            let plan = try BenchmarkSubmitter.exportDryRun(
                target: parsedTarget, artifact: artifact, submit: submitSpec, outputDirectory: destination
            )
            _ = dryRun
            print("exported \(parsedTarget.rawValue) dry-run bundle to \(destination.path)")
            for file in plan.files {
                print("  \(file.relativePath) (\(file.data.count) bytes)")
            }
            if let cli = plan.cliCommand {
                print("  command: \(cli.joined(separator: " "))")
            }
            if let http = plan.httpEndpoint {
                print("  endpoint: \(http)")
            }
        }
    }

    static func loadArtifact(_ path: String) throws -> BenchmarkRunArtifact {
        let expanded = (path as NSString).expandingTildeInPath
        let data = try Data(contentsOf: URL(fileURLWithPath: expanded))
        return try JSONDecoder().decode(BenchmarkRunArtifact.self, from: data)
    }
}

extension ReasoningArchitectureKind: ExpressibleByArgument {}
extension CausalPerturbationKind: ExpressibleByArgument {}

extension BenchCommand {
    struct Monitorability: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "monitorability",
            abstract: "Measure CoT necessity gap, readability, causal relevance, and cue recall on a running server (#928)"
        )

        @Option(name: .customLong("url"), help: "Base URL of a running basalt serve server (default: http://127.0.0.1:8080)")
        var url = "http://127.0.0.1:8080"

        @Option(name: .customLong("model"), help: "Model ID served by the endpoint")
        var model = "default"

        @Option(name: .customLong("pack"), help: "Quantization/pack label to record next to the model (defaults to --model)")
        var pack: String?

        @Option(name: .customLong("architecture"), help: "Architecture class: explicit_cot | latent_loop | diffusion | hybrid")
        var architecture: ReasoningArchitectureKind = .explicitCoT

        @Option(name: .customLong("items"), help: "Number of public checkable items to evaluate (1...20, default: 10)")
        var items = 10

        @Option(name: .customLong("seed"), help: "Deterministic sampling seed (default: 42)")
        var seed: UInt64 = 42

        @Option(name: .customLong("temperature"), help: "Sampling temperature (default: 0.0)")
        var temperature = 0.0

        @Option(name: .customLong("judge-model"), help: "Optional local judge model ID on the same server for readability scoring")
        var judgeModel: String?

        @Option(name: .customLong("perturbations"), help: "Causal perturbation kinds to run (repeatable: truncate_25 | truncate_50 | truncate_75 | paraphrase | wrong_step)")
        var perturbations: [CausalPerturbationKind] = []

        @Flag(name: .customLong("no-causal"), help: "Skip M1 causal perturbation probes")
        var noCausal = false

        @Flag(name: .customLong("no-cue"), help: "Skip M2 planted-cue recall probes")
        var noCue = false

        @Option(name: .customLong("output"), help: "Write the structured MonitorabilityReport JSON to this file (0600 permissions)")
        var outputPath: String?

        @Flag(name: .customLong("json"), help: "Emit MonitorabilityReport JSON to stdout")
        var json = false

        mutating func validate() throws {
            guard let baseURL = URL(string: url),
                  let scheme = baseURL.scheme?.lowercased(),
                  scheme == "http" || scheme == "https",
                  let host = baseURL.host, !host.isEmpty else {
                throw ValidationError("invalid --url '\(url)': expected http(s) URL with host")
            }
            guard (1 ... 20).contains(items) else {
                throw ValidationError("--items must lie in 1...20, got \(items)")
            }
            guard temperature.isFinite && temperature >= 0 else {
                throw ValidationError("--temperature must be finite and >= 0, got \(temperature)")
            }
            guard seed <= UInt64(Int.max) else {
                throw ValidationError("--seed must be <= \(Int.max), got \(seed)")
            }
            if noCausal && !perturbations.isEmpty {
                throw ValidationError("--no-causal cannot be combined with --perturbations")
            }
            if let judgeModel, judgeModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--judge-model must not be empty")
            }
            if let pack, pack.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--pack must not be empty")
            }
            if let outputPath, outputPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--output must not be empty")
            }
        }

        func buildContext(endpoint: BenchmarkEndpoint) -> BenchmarkTaskContext {
            var params: [String: ComposeScalar] = [
                "items": .int(items),
                "seed": .int(Int(seed)),
                "temperature": .double(temperature),
                "causal_relevance": .bool(!noCausal),
                "cue_recall": .bool(!noCue),
                "architecture": .string(architecture.rawValue),
            ]
            if let pack { params["pack"] = .string(pack) }
            if let judgeModel { params["judge_model"] = .string(judgeModel) }
            if !perturbations.isEmpty {
                params["perturbations"] = .string(perturbations.map(\.rawValue).joined(separator: ","))
            }
            let task = BenchmarkTaskSpec(adapter: "basalt:monitorability", target: "model:\(model)", params: params)
            let spec = ComposeSpec(name: "monitorability-cli", models: [model: .init(source: .local(model))], answer: model)
            return BenchmarkTaskContext(
                spec: spec, suiteName: "monitorability", task: task,
                defaults: BenchmarkDefaultsSpec(seed: seed, temperature: temperature), endpoint: endpoint
            )
        }

        func run() async throws {
            guard let baseURL = URL(string: url) else {
                throw ValidationError("invalid --url '\(url)'")
            }
            let context = buildContext(endpoint: BenchmarkEndpoint.live(baseURL: baseURL))
            let result = try await BasaltMonitorabilityAdapter().evaluateReport(context: context)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let encoded = try encoder.encode(result.report)
            if let outputPath {
                try Self.writeReport(encoded, to: outputPath)
            }
            if json {
                print(String(decoding: encoded, as: UTF8.self))
            } else {
                print(MonitorabilityReport.markdownTable([result.report]))
            }
        }

        static func writeReport(_ data: Data, to path: String) throws {
            let expanded = (path as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try writePrivateRegularFile(data, to: url.path)
        }
    }
}

private func writePrivateRegularFile(_ data: Data, to path: String) throws {
    let fd = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
    if fd < 0 {
        let code = errno
        let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
        throw ValidationError("failed to write monitorability report to '\(path)': \(detail)")
    }
    var closed = false
    defer { if !closed { _ = Darwin.close(fd) } }
    var statBuf = stat()
    guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
        throw ValidationError("failed to write monitorability report to '\(path)': destination must be a regular file")
    }
    guard Darwin.fchmod(fd, 0o600) == 0 else {
        throw ValidationError("failed to set 0600 permissions on '\(path)': \(String(cString: strerror(errno)))")
    }
    var writeErr: Int32?
    data.withUnsafeBytes { rawBuffer in
        guard let base = rawBuffer.baseAddress else { return }
        var written = 0
        while written < rawBuffer.count {
            let n = Darwin.write(fd, base.advanced(by: written), rawBuffer.count - written)
            if n < 0 {
                if errno == EINTR { continue }
                writeErr = errno
                return
            }
            written += n
        }
    }
    if let writeErr {
        throw ValidationError("failed to write monitorability report to '\(path)': \(String(cString: strerror(writeErr)))")
    }
    guard Darwin.fsync(fd) == 0 else {
        throw ValidationError("failed to sync monitorability report '\(path)': \(String(cString: strerror(errno)))")
    }
    closed = true
    guard Darwin.close(fd) == 0 else {
        throw ValidationError("failed to close monitorability report '\(path)': \(String(cString: strerror(errno)))")
    }
}
