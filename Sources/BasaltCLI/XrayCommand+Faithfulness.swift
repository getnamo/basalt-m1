import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension XrayCommand {
    struct Faithfulness: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "faithfulness",
            abstract: "Run TextGenSHAP, CD/ACD/HEDGE, CELL contrastive, or CoT faithfulness vs monitorability probes"
        )

        @Argument(help: "Local model directory or cached Hugging Face repo ID")
        var model: String

        @Option(name: .long, help: "Prompt to analyze")
        var prompt: String

        @Option(name: .long, help: "Method: textgenshap, cd, acd, hedge, cell, cot_probe")
        var method: String = FaithfulnessMethod.textgenshap.rawValue

        @Option(name: .long, help: "Optional target completion text")
        var completion: String?

        @Option(name: .long, help: "Span granularity: token, phrase, sentence")
        var granularity: String = SpanGranularity.phrase.rawValue

        @Option(name: .long, help: "Attribution objective: logprob, kl, margin")
        var objective: String = AttributionObjective.logprob.rawValue

        @Option(name: .customLong("max-spans"), help: "Maximum prompt spans (2..32)")
        var maxSpans: Int = 12

        @Option(name: .long, help: "Coalition sample budget (8..256)")
        var samples: Int = 32

        @Option(name: .customLong("max-tokens"), help: "Max tokens to generate when completion is omitted (1..256)")
        var maxTokens: Int = 32

        @Option(name: .long, help: "Deterministic PRNG seed for coalition sampling")
        var seed: UInt64 = 42

        @Option(name: .long, help: "Target token text (margin/cell)")
        var target: String?

        @Option(name: .long, help: "Foil token text (margin/cell)")
        var foil: String?

        @Option(name: .customLong("target-id"), help: "Target token ID (margin/cell)")
        var targetID: Int?

        @Option(name: .customLong("foil-id"), help: "Foil token ID (margin/cell)")
        var foilID: Int?

        @Option(name: .long, help: "Hint text for cot_probe hint injection")
        var hint: String?

        @Option(name: .customLong("mask-text"), help: "Optional mask replacement text for ablated spans")
        var maskText: String?

        @Option(name: .customLong("max-cell-edits"), help: "Maximum CELL edit evaluations (1..32)")
        var maxCellEdits: Int = 16

        @Option(name: .customLong("max-cell-depth"), help: "Maximum CELL edit depth (1..2)")
        var maxCellDepth: Int = 2

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> FaithfulnessRequest {
            let normalizedMethod = method.lowercased().replacingOccurrences(of: "-", with: "_")
            guard let parsedMethod = FaithfulnessMethod(rawValue: normalizedMethod) else {
                let valid = FaithfulnessMethod.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --method '\(method)' (expected one of: \(valid))")
            }
            guard let parsedGranularity = SpanGranularity(rawValue: granularity.lowercased()) else {
                let valid = SpanGranularity.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --granularity '\(granularity)' (expected one of: \(valid))")
            }
            guard let parsedObjective = AttributionObjective(rawValue: objective.lowercased()) else {
                let valid = AttributionObjective.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --objective '\(objective)' (expected one of: \(valid))")
            }
            var request = FaithfulnessRequest(
                method: parsedMethod,
                prompt: prompt,
                completion: completion,
                granularity: parsedGranularity,
                objective: parsedObjective,
                maxSpans: maxSpans
            )
            request.samples = samples
            request.maxTokens = maxTokens
            request.seed = seed
            request.targetToken = target
            request.foilToken = foil
            request.targetTokenID = targetID
            request.foilTokenID = foilID
            request.hint = hint
            request.maskText = maskText
            request.maxCellEdits = maxCellEdits
            request.maxCellDepth = maxCellDepth
            try request.validate()
            return request
        }

        mutating func run() async throws {
            let request = try buildRequest()
            let output: String = try await XrayCommand.withLoadedEngine(model: model) { engine in
                let report = try await engine.runFaithfulness(request)
                return json ? try XrayFormatter.json(report) : XrayFormatter.formatFaithfulness(report)
            }
            print(output)
        }
    }
}

extension XrayFormatter {
    static func formatFaithfulness(_ report: FaithfulnessReport) -> String {
        var lines: [String] = []
        lines.append("Faithfulness Attribution (method=\(report.method.rawValue), objective=\(report.objective.rawValue), granularity=\(report.granularity.rawValue))")
        let eff = report.efficiencyError.map { String(format: "  efficiency_err=%.2e", $0) } ?? ""
        lines.append(String(
            format: "  baseline=%.4f  coalitions=%d  exact=%@  prefix_hits=%d  fallbacks=%d%@",
            report.baselineValue, report.evaluatedCoalitions, report.exactSolver ? "yes" : "no",
            report.prefixCacheHits, report.prefixCacheFallbacks, eff
        ))
        if let cot = report.cotReport {
            appendCoTLines(cot, to: &lines)
            return lines.joined(separator: "\n")
        }
        if !report.attributions.isEmpty {
            lines.append("  rank | span |    score |   share | text")
            for item in report.attributions.sorted(by: { $0.rank < $1.rank }) {
                lines.append(String(
                    format: "  %4d | %4d | %8.4f | %6.1f%% | %@",
                    item.rank, item.spanIndex, item.score, item.normalizedScore * 100.0, item.text
                ))
            }
        }
        if !report.contrastiveEdits.isEmpty {
            lines.append("  CELL minimal edits:")
            for edit in report.contrastiveEdits.prefix(5) {
                let ids = edit.removedSpanIndices.map(String.init).joined(separator: ",")
                lines.append(String(
                    format: "    drop=[%@] depth=%d flip=%@ delta=%+.4f",
                    ids, edit.depth, edit.flippedPrediction ? "yes" : "no", edit.scoreDelta
                ))
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func appendCoTLines(_ cot: CoTFaithfulnessReport, to lines: inout [String]) {
        lines.append(String(
            format: "  CoT faithfulness=%.3f  monitorability=%.3f  gap=%+.3f  unfaithful_post_hoc=%@",
            cot.faithfulnessScore, cot.monitorabilityScore, cot.faithfulnessMonitorabilityGap,
            cot.unfaithfulPostHoc ? "yes" : "no"
        ))
        lines.append("  intervention   | flip |      kl | fisher_rao | margin_delta")
        for item in cot.interventions {
            lines.append(String(
                format: "  %-14@ | %4@ | %7.4f | %10.4f | %+12.4f",
                item.kind.rawValue as NSString, (item.answerFlipped ? "yes" : "no") as NSString,
                item.klDivergence, item.fisherRaoDistance, item.marginDelta
            ))
        }
    }
}
