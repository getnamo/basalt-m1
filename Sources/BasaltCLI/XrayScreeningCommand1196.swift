import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

package struct XrayScreeningCommand1196: AsyncParsableCommand {
    package static let configuration = CommandConfiguration(
        commandName: "screen",
        abstract: "Compute classical SHAP, TreeSHAP, higher-order indices (SII/STII/Faith-SHAP/k-SII/Archipelago/BII/Faith-Banzhaf), or interaction screening"
    )

    @Argument(help: "Local model directory or cached Hugging Face repo ID (omit when using --game)")
    var model: String?

    @Option(name: .long, help: "Path to a JSON ScreeningAndIndices1196Request file")
    var game: String?

    @Option(name: .long, help: "Prompt to decompose into feature spans")
    var prompt: String?

    @Option(name: .long, help: "Explicit feature spans (repeatable)")
    var span: [String] = []

    @Option(name: .customLong("baseline-text"), help: "Replacement text for absent spans")
    var baselineText: String?

    @Option(name: .long, help: "Index: shapley, kernel_shap, tree_shap, sii, stii, k_sii, faith_shap, banzhaf, bii, faith_banzhaf, archipelago")
    var index: String?

    @Option(name: .long, help: "Screening method: h_statistic, rule_fit, additive_groves, hier_lasso, ifor, siri")
    var screen: String?

    @Option(name: .long, help: "Removal semantics: baseline, marginal, or conditional")
    var semantics: String = RemovalSemantics.baseline.rawValue

    @Option(name: .customLong("tree-mode"), help: "TreeSHAP mode: interventional or path_dependent")
    var treeMode: String = TreeSHAPMode.interventional.rawValue

    @Option(name: .long, help: "Hierarchy constraint for hier_lasso: strong, weak, or none")
    var hierarchy: String = HierarchyConstraint.strong.rawValue

    @Option(name: .long, help: "Maximum interaction order (1..3)")
    var order: Int = 2

    @Option(name: .long, help: "Coalition evaluation budget")
    var budget: Int = 128

    @Option(name: .customLong("banzhaf-p"), help: "Inclusion probability p in (0, 1)")
    var banzhafP: Double = 0.5

    @Option(name: .customLong("top-k"), help: "Number of ranked entries or screened pairs")
    var topK: Int = 16

    @Option(name: .long, help: "Deterministic SplitMix64 seed")
    var seed: UInt64 = 42

    @Flag(name: .customLong("no-paired"), help: "Disable paired antithetic sampling")
    var noPaired: Bool = false

    @Flag(name: .long, help: "Emit JSON instead of text summary")
    var json: Bool = false

    package init() {}

    package mutating func run() async throws {
        let request = try buildRequest()
        let report: ScreeningAndIndices1196Report
        if request.prompt == nil && request.spans == nil {
            report = try ScreeningAndIndices1196Runner.run(request)
        } else {
            guard let model else { throw ValidationError("Model argument is required for --prompt/--span") }
            report = try await XrayCommand.withLoadedEngine(model: model) { engine in
                try await engine.explainScreeningAndIndices1196(request)
            }
        }
        print(json ? try XrayFormatter.json(report) : Self.format(report))
    }

    package func buildRequest() throws -> ScreeningAndIndices1196Request {
        var req: ScreeningAndIndices1196Request
        if let gamePath = game {
            guard model == nil, prompt == nil, span.isEmpty else {
                throw ValidationError("Pass either --game or a model with --prompt/--span, not both")
            }
            let data = try RubricFileReader.readRegularFile(at: gamePath, prefix: "xray screen", maxBytes: ExplainabilityLimits.maxGameFileBytes)
            do {
                req = try JSONDecoder().decode(ScreeningAndIndices1196Request.self, from: data)
            } catch {
                throw ValidationError("Invalid --game JSON: \(error.localizedDescription)")
            }
        } else {
            guard model != nil, (prompt != nil || !span.isEmpty) else {
                throw ValidationError("Provide --game <file> or a model with --prompt/--span")
            }
            req = ScreeningAndIndices1196Request()
            req.prompt = prompt
            req.spans = span.isEmpty ? nil : span
            req.baselineText = baselineText
        }
        try applyOptions(to: &req)
        try req.validate()
        return req
    }

    private func applyOptions(to req: inout ScreeningAndIndices1196Request) throws {
        if let rawIndex = index {
            guard let parsed = ExtendedIndexKind(rawValue: rawIndex) else {
                throw ValidationError("Invalid --index '\(rawIndex)'")
            }
            req.index = parsed
        }
        if let rawScreen = screen {
            guard let parsed = ScreeningMethod(rawValue: rawScreen) else {
                throw ValidationError("Invalid --screen '\(rawScreen)'")
            }
            req.screeningMethod = parsed
        }
        guard let sem = RemovalSemantics(rawValue: semantics) else {
            throw ValidationError("Invalid --semantics '\(semantics)'")
        }
        guard let tMode = TreeSHAPMode(rawValue: treeMode) else {
            throw ValidationError("Invalid --tree-mode '\(treeMode)'")
        }
        guard let hier = HierarchyConstraint(rawValue: hierarchy) else {
            throw ValidationError("Invalid --hierarchy '\(hierarchy)'")
        }
        req.semantics = sem
        req.treeMode = tMode
        req.hierarchy = hier
        req.maxOrder = order
        req.budget = budget
        req.banzhafP = banzhafP
        req.topK = topK
        req.seed = seed
        req.paired = !noPaired
    }

    static func format(_ report: ScreeningAndIndices1196Report) -> String {
        var lines: [String] = []
        lines.append("Screening & Indices Report (features=\(report.featureCount), semantics=\(report.removalSemantics.rawValue), exact=\(report.isExact))")
        if let idx = report.index {
            lines.append(String(format: "  index=%@ baseline=%.6f grand=%.6f eff_err=%.2e", idx.rawValue, report.baselineValue, report.grandCoalitionValue, report.efficiencyError))
            for entry in report.entries {
                let ids = entry.subset.indices.map(String.init).joined(separator: ",")
                lines.append(String(format: "  [%@] | order=%d | value=%.6f", ids, entry.subset.order, entry.value))
            }
        }
        if let method = report.screeningMethod {
            lines.append("  screening=\(method.rawValue)")
            for pair in report.screenedPairs {
                lines.append(String(format: "  (%d, %d) | score=%.6f", pair.first, pair.second, pair.score))
            }
        }
        return lines.joined(separator: "\n")
    }
}
