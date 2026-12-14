import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension XrayCommand {
    struct RewardSARM: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "reward-sarm",
            abstract: "Compute exact linear additive SAE feature attributions and optional counterfactual steering for a SARM reward head"
        )

        @Argument(help: "Local model directory or cached Hugging Face repo ID")
        var model: String

        @Option(name: .customLong("head"), help: "Path to a saved SARM head directory or sarm_head.safetensors")
        var head: String

        @Option(name: .long, help: "Prompt to score and attribute")
        var prompt: String

        @Option(name: .long, help: "Optional completion text appended after prompt")
        var response: String?

        @Option(name: .customLong("top-k"), help: "Number of top contributing SAE features to display (default 16)")
        var topK: Int = 16

        @Option(name: .customLong("override"), help: "Comma-separated counterfactual feature overrides (e.g. 0=1.5,3=0.0)")
        var overrides: String?

        @Option(name: .customLong("max-seq-len"), help: "Maximum sequence length cap (default 1024)")
        var maxSeqLen: Int = 1024

        @Flag(name: .long, help: "Emit JSON instead of a human-readable table")
        var json: Bool = false

        func buildRequest() throws -> SARMAttributeRequest {
            let parsedOverrides = try overrides.map { try SARMFeatureOverrideParser.parse($0, prefix: "sarm") } ?? []
            let request = SARMAttributeRequest(
                prompt: prompt,
                response: response,
                headPath: head,
                topK: topK,
                overrides: parsedOverrides,
                maxSeqLen: maxSeqLen
            )
            do {
                try request.validate(prefix: "sarm")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            return request
        }

        func validate() throws {
            _ = try buildRequest()
        }

        mutating func run() async throws {
            let request = try buildRequest()
            let head = try SARMRewardHead.load(from: request.headPath)
            _ = try SARMFeatureOverrideParser.validate(request.overrides, saeDim: head.saeDim, prefix: "sarm")
            let output: String = try await XrayCommand.withLoadedEngine(model: model) { engine in
                let report = try await engine.runSARMAttribute(request)
                return json ? try XrayFormatter.json(report) : XrayFormatter.formatSARM(report)
            }
            print(output)
        }
    }
}

extension XrayFormatter {
    static func formatSARM(_ report: SARMFeatureAttribution) -> String {
        var lines: [String] = []
        lines.append(String(
            format: "SARM Reward Attribution (reward=%.4f bias=%.4f recon=%.4f err=%.2e active=%d/%d sparsity=%.1f%%)",
            report.reward,
            report.bias,
            report.reconstructedReward,
            report.conservationError,
            report.activeFeatureCount,
            report.saeDim,
            report.sparsityRatio * 100.0
        ))
        lines.append("  feature | activation |   weight | contribution")
        for item in report.topFeatures {
            lines.append(String(
                format: "  %7d | %10.4f | %8.4f | %+12.5f",
                item.featureIndex,
                item.activation,
                item.weight,
                item.contribution
            ))
        }
        return lines.joined(separator: "\n")
    }
}
