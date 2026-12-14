import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct XrayAmortizedCommand1197: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "amortized",
        abstract: "Compute FastSHAP, KernelSHAP-IQ, InstaSHAP + GAM fidelity check, TN-SHAP, or Metagame attributions"
    )

    @Argument(help: "Local model directory or cached Hugging Face repo ID (omit when using --game)")
    var model: String?

    @Option(name: .long, help: "Path to a JSON InlineCoalitionGameSpec file (alternative to model + prompt)")
    var game: String?

    @Option(name: .long, help: "Prompt to decompose into feature spans")
    var prompt: String?

    @Option(name: .long, help: "Explicit feature spans (repeatable)")
    var span: [String] = []

    @Option(name: .customLong("baseline-text"), help: "Replacement text for absent spans")
    var baselineText: String?

    @Option(name: .long, help: "Estimator: fastshap, kernelshap-iq, instashap, tn-shap, or metagame")
    var method: String = AmortizedSHAPMethod.fastSHAP.rawValue

    @Option(name: .long, help: "Interaction index: shapley, sii, k_sii, or faith_shap")
    var index: String?

    @Option(name: .long, help: "Maximum interaction order (1..3)")
    var order: Int = 2

    @Option(name: .long, help: "Coalition evaluation budget")
    var budget: Int = 128

    @Option(name: .long, help: "Deterministic PRNG seed")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Training epochs for FastSHAP/InstaSHAP/TN-SHAP")
    var epochs: Int = 160

    @Option(name: .customLong("learning-rate"), help: "Learning rate for amortized training")
    var learningRate: Double = 0.05

    @Option(name: .customLong("tensor-rank"), help: "CP/TT rank for tn-shap")
    var tensorRank: Int = 4

    @Option(name: .customLong("gam-threshold"), help: "Minimum R^2 for InstaSHAP GAM fidelity check")
    var gamThreshold: Double = 0.90

    @Option(name: .long, help: "Objective: logit_diff, target_logprob, or sequence_logprob")
    var objective: String?

    @Option(name: .long, help: "Target token text")
    var target: String?

    @Option(name: .long, help: "Foil token text")
    var foil: String?

    @Option(name: .customLong("target-id"), help: "Target vocabulary token ID")
    var targetID: Int?

    @Option(name: .customLong("foil-id"), help: "Foil vocabulary token ID")
    var foilID: Int?

    @Option(name: .long, help: "Completion string for sequence_logprob objective")
    var completion: String?

    @Option(name: .customLong("top-k"), help: "Number of ranked interactions to display")
    var topK: Int = 16

    @Flag(name: .long, help: "Emit JSON instead of a human-readable table")
    var json: Bool = false

    mutating func run() async throws {
        let request = try buildRequest()
        let report: AmortizedExplainReport
        if request.game != nil {
            report = try AmortizedSHAP1197Core.explainInline(request)
        } else {
            guard let model else { throw ValidationError("Model argument is required") }
            report = try await XrayCommand.withLoadedEngine(model: model) { engine in
                try await engine.explainAmortized(request)
            }
        }
        let output = json ? try XrayFormatter.json(report) : XrayAmortizedFormatter1197.format(report)
        print(output)
    }
}

extension XrayAmortizedCommand1197 {
    func buildRequest() throws -> AmortizedExplainRequest {
        guard let parsedMethod = AmortizedSHAPMethod(flexible: method) else {
            throw ValidationError("Invalid --method '\(method)'; expected fastshap, kernelshap-iq, instashap, tn-shap, or metagame")
        }
        let parsedIndex = try parseIndex(defaultFor: parsedMethod)
        let parsedObjective = try parseObjective()
        var request = try buildSourceRequest(method: parsedMethod)
        request.index = parsedIndex
        request.order = order
        request.baselineText = baselineText
        request.objective = parsedObjective
        request.targetToken = target
        request.foilToken = foil
        request.targetTokenID = targetID
        request.foilTokenID = foilID
        request.completion = completion
        request.budget = budget
        request.seed = seed
        request.epochs = epochs
        request.learningRate = learningRate
        request.tensorRank = tensorRank
        request.gamR2Threshold = gamThreshold
        request.topK = topK
        try request.validate()
        return request
    }

    private func buildSourceRequest(method parsedMethod: AmortizedSHAPMethod) throws -> AmortizedExplainRequest {
        if let gamePath = game {
            guard model == nil, prompt == nil, span.isEmpty else {
                throw ValidationError("Pass either --game or a model with --prompt/--span, not both")
            }
            let data = try RubricFileReader.readRegularFile(
                at: gamePath, prefix: "xray amortized", maxBytes: ExplainabilityLimits.maxGameFileBytes
            )
            let spec: InlineCoalitionGameSpec
            do {
                spec = try JSONDecoder().decode(InlineCoalitionGameSpec.self, from: data)
            } catch {
                throw ValidationError("Invalid --game JSON: \(error.localizedDescription)")
            }
            return AmortizedExplainRequest(game: spec, method: parsedMethod)
        }
        guard model != nil else {
            throw ValidationError("Provide a model path/ID (or pass --game <file>)")
        }
        if !span.isEmpty {
            var req = AmortizedExplainRequest(spans: span, method: parsedMethod)
            req.prompt = prompt
            return req
        }
        if let prompt {
            return AmortizedExplainRequest(prompt: prompt, method: parsedMethod)
        }
        throw ValidationError("Provide --prompt or --span when explaining a model")
    }

    private func parseIndex(defaultFor parsedMethod: AmortizedSHAPMethod) throws -> InteractionIndexKind {
        guard let raw = index else {
            return parsedMethod == .kernelSHAPIQ ? .kSII : .shapley
        }
        guard let parsed = InteractionIndexKind(rawValue: raw), parsed != .banzhaf else {
            throw ValidationError("Invalid --index '\(raw)'; expected shapley, sii, k_sii, or faith_shap")
        }
        return parsed
    }

    private func parseObjective() throws -> InteractionObjective? {
        guard let raw = objective else { return nil }
        guard let parsed = InteractionObjective(rawValue: raw) else {
            throw ValidationError("Invalid --objective '\(raw)'; expected logit_diff, target_logprob, or sequence_logprob")
        }
        return parsed
    }
}

enum XrayAmortizedFormatter1197 {
    static func format(_ report: AmortizedExplainReport) -> String {
        var lines: [String] = []
        lines.append(String(
            format: "Amortized Attribution (%@ / %@, features=%d, evals=%d, exact=%@, eff_err=%.2e)",
            report.method.rawValue, report.index.rawValue, report.featureCount,
            report.evaluationsUsed, report.isExact ? "yes" : "no", report.efficiencyError
        ))
        lines.append(String(
            format: "  baseline=%.6f  grand=%.6f  delta=%.6f",
            report.baselineValue, report.grandCoalitionValue, report.grandCoalitionValue - report.baselineValue
        ))
        if let gam = report.gamDiagnostic {
            lines.append(String(
                format: "  gam_check: R2=%.4f  weighted_R2=%.4f  rmse=%.4f  leakage=%@",
                gam.r2, gam.shapleyWeightedR2, gam.rmse, gam.additiveLeakageDetected ? "YES" : "no"
            ))
        }
        if let meta = report.metagame {
            lines.append(String(
                format: "  metagame: max_row_err=%.2e  total_err=%.2e  comparisons=%d",
                meta.maxHierarchicalEfficiencyError, meta.totalEfficiencyError, meta.comparisons.count
            ))
        }
        lines.append("  subset | order |       value | label")
        for entry in report.topInteractions {
            let ids = entry.subset.indices.map(String.init).joined(separator: ",")
            let label = entry.label ?? "-"
            lines.append(String(format: "  [%@] | %5d | %11.6f | %@", ids, entry.subset.order, entry.value, label))
        }
        return lines.joined(separator: "\n")
    }
}
