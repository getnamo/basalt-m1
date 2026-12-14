import ArgumentParser
import BasaltCore
import Foundation

package enum ExplainOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case text
    case json
}

package struct ExplainCommand: AsyncParsableCommand {
    package static let configuration = CommandConfiguration(
        commandName: "explain",
        abstract: "Inspect checkpoint topology, bound kernels, UMA tiers, quantization, and roofline bounds without loading weights"
    )

    @Argument(help: "Model repo ID in local cache or local checkpoint directory path")
    package var model: String?

    @Option(name: .long, help: "Optional YAML runtime/config profile override file")
    package var profile: String?

    @Option(name: .long, help: "Output format: text or json (default: text)")
    package var format: ExplainOutputFormat = .text

    @Flag(name: .long, help: "Print the SemVer-tagged ExecutionPlanManifest JSON Schema (draft 2020-12) and exit")
    package var schema: Bool = false

    package init() {}

    package mutating func validate() throws {
        if !schema {
            guard let model, !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("Provide a <model> directory or cached repo ID, or pass --schema.")
            }
        }
        if let profile, profile.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--profile path must not be empty.")
        }
    }

    package mutating func run() async throws {
        if schema {
            print(ExecutionPlanManifest.jsonSchemaString())
            return
        }
        guard let model else {
            throw ValidationError("Provide a <model> directory or cached repo ID, or pass --schema.")
        }
        let output = try Self.render(
            model: model,
            profilePath: profile,
            format: format,
            hardware: HardwareProfile.current()
        )
        print(output)
    }

    package static func render(
        model: String,
        profilePath: String? = nil,
        format: ExplainOutputFormat = .text,
        hardware: HardwareProfile = HardwareProfile.current()
    ) throws(BasaltError) -> String {
        let modelURL = try resolveModelDirectory(model)
        let scanner = TensorTopologyScanner()
        let topology: CheckpointTopology
        if let profilePath {
            let expanded = (profilePath as NSString).expandingTildeInPath
            topology = try scanner.scan(directory: modelURL, yamlOverrideURL: URL(fileURLWithPath: expanded))
        } else {
            topology = try scanner.scan(directory: modelURL)
        }
        let options = ExecutionPlanOptions(modelIdentifier: model)
        let overrides = topology.config?.appliedOverrides ?? [:]
        let manifest = try ExecutionPlanBuilder.build(
            topology: topology,
            config: topology.config,
            hardware: hardware,
            profileOverrides: overrides,
            options: options
        )
        switch format {
        case .json:
            return try manifest.canonicalJSON()
        case .text:
            return manifest.formatText()
        }
    }

    package static func resolveModelDirectory(_ identifier: String) throws(BasaltError) -> URL {
        let trimmed = identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .modelNotFound(identifier: identifier)
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") || expanded.hasPrefix(".") || FileManager.default.fileExists(atPath: expanded) {
            return URL(fileURLWithPath: expanded)
        }
        if let cached = ModelCache.resolve(repoId: trimmed) {
            return cached
        }
        throw .modelNotCached(identifier: trimmed)
    }
}
