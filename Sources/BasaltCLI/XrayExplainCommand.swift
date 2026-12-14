import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct XrayExplainCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "explain",
        abstract: "Compute PolySHAP, OddSHAP, or ProxySHAP+MSR higher-order feature interactions"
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

    @Option(name: .long, help: "Estimator method: poly_shap, odd_shap, or proxy_shap")
    var method: String = InteractionMethod.polySHAP.rawValue

    @Option(name: .long, help: "Interaction index: shapley, sii, k_sii, faith_shap, or banzhaf")
    var index: String?

    @Option(name: .long, help: "Maximum interaction order (1..3; odd_shap allows 1 or 3)")
    var order: Int?

    @Option(name: .long, help: "Coalition kernel: shapley or banzhaf")
    var kernel: String?

    @Option(name: .customLong("banzhaf-p"), help: "Inclusion probability p in (0, 1) for banzhaf kernel")
    var banzhafP: Double?

    @Option(name: .long, help: "Coalition evaluation budget")
    var budget: Int = 128

    @Option(name: .long, help: "Deterministic PRNG seed")
    var seed: UInt64 = 42

    @Option(name: .long, help: "MSR residual correction policy for proxy_shap: disabled, auto, or forced")
    var msr: String = MSRPolicy.auto.rawValue

    @Option(name: .customLong("tree-count"), help: "Number of boosted CART trees for proxy_shap")
    var treeCount: Int = 32

    @Option(name: .customLong("max-tree-depth"), help: "Maximum CART tree depth for proxy_shap")
    var maxTreeDepth: Int = 6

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

    @Flag(name: .customLong("no-paired"), help: "Disable antithetic paired coalition sampling")
    var noPaired: Bool = false

    @Flag(name: .long, help: "Emit JSON instead of a human-readable table")
    var json: Bool = false

    mutating func run() async throws {
        let request = try buildRequest()
        let report: InteractionExplainReport
        if request.game != nil {
            report = try InteractionExplainer.explainInlineGame(request)
        } else {
            guard let model else { throw ValidationError("Model argument is required") }
            report = try await XrayCommand.withLoadedEngine(model: model) { engine in
                try await engine.explainInteractions(request)
            }
        }
        let output = json ? try XrayFormatter.json(report) : XrayExplainFormatter.format(report)
        print(output)
    }
}

extension XrayExplainCommand {
    func buildRequest() throws -> InteractionExplainRequest {
        guard let parsedMethod = InteractionMethod(rawValue: method) else {
            throw ValidationError("Invalid --method '\(method)'; expected poly_shap, odd_shap, or proxy_shap")
        }
        guard let parsedMSR = MSRPolicy(rawValue: msr) else {
            throw ValidationError("Invalid --msr '\(msr)'; expected disabled, auto, or forced")
        }
        let parsedIndex = try parseIndex(defaultFor: parsedMethod)
        let parsedKernel = try parseKernel(defaultFor: parsedIndex)
        let parsedObjective = try parseObjective()
        let resolvedOrder = order ?? (parsedMethod == .oddSHAP ? 1 : 2)
        var request = try buildSourceRequest(method: parsedMethod, index: parsedIndex, order: resolvedOrder)
        request.baselineText = baselineText
        request.objective = parsedObjective
        request.targetToken = target
        request.foilToken = foil
        request.targetTokenID = targetID
        request.foilTokenID = foilID
        request.completion = completion
        request.kernel = parsedKernel
        request.budget = budget
        request.seed = seed
        request.pairedSampling = !noPaired
        request.msrPolicy = parsedMSR
        request.treeCount = treeCount
        request.maxTreeDepth = maxTreeDepth
        request.topK = topK
        try request.validate()
        return request
    }

    private func buildSourceRequest(
        method parsedMethod: InteractionMethod,
        index parsedIndex: InteractionIndexKind,
        order resolvedOrder: Int
    ) throws -> InteractionExplainRequest {
        if let gamePath = game {
            guard model == nil, prompt == nil, span.isEmpty else {
                throw ValidationError("Pass either --game or a model with --prompt/--span, not both")
            }
            let data = try RubricFileReader.readRegularFile(
                at: gamePath, prefix: "xray explain", maxBytes: ExplainabilityLimits.maxGameFileBytes
            )
            let spec: InlineCoalitionGameSpec
            do {
                spec = try JSONDecoder().decode(InlineCoalitionGameSpec.self, from: data)
            } catch {
                throw ValidationError("Invalid --game JSON: \(error.localizedDescription)")
            }
            return InteractionExplainRequest(game: spec, method: parsedMethod, index: parsedIndex, order: resolvedOrder)
        }
        guard model != nil else {
            throw ValidationError("Provide a model path/ID (or pass --game <file>)")
        }
        if !span.isEmpty {
            var req = InteractionExplainRequest(spans: span, method: parsedMethod, index: parsedIndex, order: resolvedOrder)
            req.prompt = prompt
            return req
        }
        if let prompt {
            return InteractionExplainRequest(prompt: prompt, method: parsedMethod, index: parsedIndex, order: resolvedOrder)
        }
        throw ValidationError("Provide --prompt or --span when explaining a model")
    }

    private func parseIndex(defaultFor parsedMethod: InteractionMethod) throws -> InteractionIndexKind {
        guard let raw = index else {
            return parsedMethod == .oddSHAP ? .shapley : .faithSHAP
        }
        guard let parsed = InteractionIndexKind(rawValue: raw) else {
            throw ValidationError("Invalid --index '\(raw)'; expected shapley, sii, k_sii, faith_shap, or banzhaf")
        }
        return parsed
    }

    private func parseKernel(defaultFor parsedIndex: InteractionIndexKind) throws -> CoalitionKernel {
        let raw = kernel ?? (parsedIndex == .banzhaf ? "banzhaf" : "shapley")
        switch raw {
        case "shapley":
            guard banzhafP == nil else {
                throw ValidationError("--banzhaf-p requires --kernel banzhaf")
            }
            return .shapley
        case "banzhaf":
            return .banzhaf(p: banzhafP ?? 0.5)
        default:
            throw ValidationError("Invalid --kernel '\(raw)'; expected shapley or banzhaf")
        }
    }

    private func parseObjective() throws -> InteractionObjective? {
        guard let raw = objective else { return nil }
        guard let parsed = InteractionObjective(rawValue: raw) else {
            throw ValidationError("Invalid --objective '\(raw)'; expected logit_diff, target_logprob, or sequence_logprob")
        }
        return parsed
    }
}

enum XrayExplainFormatter {
    static func format(_ report: InteractionExplainReport) -> String {
        var lines: [String] = []
        lines.append(String(
            format: "Interaction Attribution (%@ / %@, features=%d, evals=%d, exact=%@, eff_err=%.2e)",
            report.method.rawValue, report.index.rawValue, report.featureCount,
            report.evaluationsUsed, report.isExact ? "yes" : "no", report.efficiencyError
        ))
        lines.append(String(
            format: "  baseline=%.6f  grand=%.6f  delta=%.6f",
            report.baselineValue, report.grandCoalitionValue, report.grandCoalitionValue - report.baselineValue
        ))
        if let msr = report.msrReport {
            lines.append("  msr: policy=\(msr.policy.rawValue) applied=\(msr.applied) reason=\(msr.reason)")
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
