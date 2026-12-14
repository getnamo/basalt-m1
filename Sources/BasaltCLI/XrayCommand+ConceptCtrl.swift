import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension XrayCommand {
    struct ConceptCtrl: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "concept-ctrl",
            abstract: "Apply or clear a CB-AE concept controller overlay via GeodesicSteer or rank-1 adapter with quality gating"
        )

        @Argument(help: "Local model directory or cached Hugging Face repo ID")
        var model: String

        @Option(name: .customLong("cbae"), help: "Path to a saved CB-AE directory or cbae.safetensors")
        var cbae: String

        @Option(name: .customLong("set"), help: "Concept delta assignment concept=delta (repeatable or comma-separated)")
        var sets: [String] = []

        @Option(name: .long, help: "Optional prompt for CB-LLM concept logit impact attribution")
        var prompt: String?

        @Option(name: .customLong("held-out"), help: "Held-out prompt for quality gate evaluation (repeatable)")
        var heldOut: [String] = []

        @Option(name: .long, help: "Target decoder layer index (defaults to CB-AE layerIndex)")
        var layer: Int?

        @Option(name: .long, help: "Intervention mode: geodesic or rank_one (default: geodesic)")
        var mode: String = ConceptControlMode.geodesic.rawValue

        @Option(name: .customLong("max-kl"), help: "Quality gate ceiling on mean held-out KL divergence (default: 0.5)")
        var maxKL: Float = 0.5

        @Option(name: .customLong("max-perplexity-rise"), help: "Quality gate ceiling on relative perplexity rise (default: 0.1)")
        var maxPerplexityRise: Float = 0.1

        @Option(name: .customLong("max-anti-steering-rate"), help: "Optional anti-steering rate ceiling in [0, 1]")
        var maxAntiSteeringRate: Float?

        @Option(name: .customLong("clear-overlay"), help: "Overlay ID to undo instead of applying concept deltas")
        var clearOverlay: Int?

        @Option(name: .customLong("top-k"), help: "Number of top active concepts to report (default: 8)")
        var topK: Int = 8

        @Option(name: .customLong("max-seq-len"), help: "Maximum sequence length cap (default: 1024)")
        var maxSeqLen: Int = 1024

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> ConceptControlRequest {
            guard let resolvedMode = ConceptControlMode(rawValue: mode) else {
                let choices = ConceptControlMode.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --mode '\(mode)' (expected one of: \(choices))")
            }
            do {
                let deltas = try ConceptDeltaParser.parse(sets, prefix: "cbae")
                var request = ConceptControlRequest(
                    cbaePath: cbae,
                    deltas: deltas,
                    prompt: prompt,
                    heldOut: heldOut,
                    mode: resolvedMode
                )
                request.layerIndex = layer
                request.maxKL = maxKL
                request.maxPerplexityRise = maxPerplexityRise
                request.maxAntiSteeringRate = maxAntiSteeringRate
                request.clearOverlayId = clearOverlay.map { OverlayID(rawValue: $0) }
                request.topKConcepts = topK
                request.maxSeqLen = maxSeqLen
                try request.validate(prefix: "cbae")
                return request
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        func validate() throws {
            _ = try buildRequest()
        }

        mutating func run() async throws {
            let request = try buildRequest()
            let output: String = try await XrayCommand.withLoadedEngine(model: model) { engine in
                let report = try await engine.runConceptControl(request)
                return json
                    ? try XrayFormatter.conceptControlJSON(report)
                    : XrayFormatter.formatConceptControl(report)
            }
            print(output)
        }
    }
}

extension XrayFormatter {
    static func conceptControlJSON(_ report: ConceptControlReport) throws -> String {
        let data = try ConceptMixMath.encodeJSON(report, pretty: true)
        return String(decoding: data, as: UTF8.self)
    }

    static func formatConceptControl(_ report: ConceptControlReport) -> String {
        var lines: [String] = []
        let status: String
        if report.cleared {
            status = "cleared"
        } else if let overlay = report.overlay {
            status = "overlay=\(overlay.id.rawValue)"
        } else {
            status = "rejected_by_gate"
        }
        lines.append(String(
            format: "Concept Controller (%@, mode=%@, layer=%d, norm=%.4f, ortho=%.4f, epoch=%llu)",
            status,
            report.mode.rawValue,
            report.layerIndex,
            report.mixNorm,
            report.orthogonalityScore,
            report.modelEpoch
        ))
        if let kl = report.klDivergence {
            lines.append(String(format: "  prompt KL=%.5f  top_token=%d -> %d", kl, report.baselineTopTokenId ?? -1, report.steeredTopTokenId ?? -1))
        }
        if let gate = report.gateReport {
            lines.append("  gate=\(gate.passed ? "passed" : "failed") (\(gate.checks.count) checks)")
        }
        if !report.activeConceptsAfter.isEmpty {
            lines.append("  concept | activation | logit_norm | top_token")
            for item in report.activeConceptsAfter {
                lines.append(String(
                    format: "  %@ | %10.4f | %10.4f | %d (%.3f)",
                    item.conceptId,
                    item.activation,
                    item.contributionNorm,
                    item.topTokenId,
                    item.topTokenLogit
                ))
            }
        }
        return lines.joined(separator: "\n")
    }
}
