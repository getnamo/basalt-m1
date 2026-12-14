import BasaltCore
import Foundation

package typealias MCPToolDefinition = ToolDefinition

package enum MCPTool1196: Sendable {
    package static let toolName = "explain_indices_1196"

    static var descriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: toolName,
            description: "Experiment: Classical SHAP (KernelSHAP, TreeSHAP, vBase, vMarg, vCond), higher-order indices (Mobius, SII, STII, Faith-SHAP, k-SII, Archipelago, BII, Faith-Banzhaf), and nonparametric interaction screening (H-statistic, RuleFit, Additive Groves, Hier-LASSO, iFOR, SIRI). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "game": ["type": "object", "description": "Inline coalition game specification"],
                "predictor": ["type": "object", "description": "Tabular predictor (linear, polynomial, or trees)"],
                "treeEnsemble": ["type": "object", "description": "Continuous decision tree ensemble"],
                "sample": ["type": "array", "items": ["type": "number"], "description": "Target sample vector"],
                "baseline": ["type": "array", "items": ["type": "number"], "description": "Baseline feature vector"],
                "background": ["type": "array", "items": ["type": "array"], "description": "Background reference matrix"],
                "dataset": ["type": "object", "description": "Tabular dataset {samples, targets, featureLabels}"],
                "prompt": ["type": "string", "description": "Optional prompt string"],
                "spans": ["type": "array", "items": ["type": "string"], "description": "Optional explicit prompt spans"],
                "baselineText": ["type": "string", "description": "Optional replacement text for absent spans"],
                "completion": ["type": "string", "description": "Completion text for prompt scoring"],
                "index": ["type": "string", "enum": ExtendedIndexKind.allCases.map(\.rawValue), "description": "Attribution or interaction index"],
                "screeningMethod": ["type": "string", "enum": ScreeningMethod.allCases.map(\.rawValue), "description": "Nonparametric screening method"],
                "semantics": ["type": "string", "enum": RemovalSemantics.allCases.map(\.rawValue), "description": "Removal semantics: baseline, marginal, or conditional"],
                "treeMode": ["type": "string", "enum": TreeSHAPMode.allCases.map(\.rawValue), "description": "TreeSHAP mode: interventional or path_dependent"],
                "hierarchy": ["type": "string", "enum": HierarchyConstraint.allCases.map(\.rawValue), "description": "Hier-LASSO hierarchy constraint"],
                "maxOrder": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxOrder, "description": "Maximum interaction order"],
                "budget": ["type": "integer", "minimum": ExplainabilityLimits.minBudget, "maximum": ExplainabilityLimits.maxBudget, "description": "Coalition evaluation budget"],
                "banzhafP": ["type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "description": "Bernoulli p for Banzhaf indices"],
                "paired": ["type": "boolean", "description": "Paired antithetic coalition sampling"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed"],
                "topK": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTopK, "description": "Top ranked entries returned"],
            ], required: [])
        )
    }

    static var descriptors: [MCPToolDescriptor] { [descriptor] }

    package static var tools: [MCPToolDefinition] {
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return [MCPToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)]
    }

    static func call(
        name: String,
        arguments: [String: Any]?,
        orchestrator: any ModelOrchestrating
    ) async throws(MCPFailure) -> ToolResult {
        guard name == toolName else {
            throw .methodNotFound("Unknown tool: \(name)")
        }
        let request = try decodeRequest(arguments)
        do throws(BasaltError) {
            if request.prompt == nil && request.spans == nil {
                return .json(try ScreeningAndIndices1196Runner.run(request))
            }
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await evaluateLivePrompt(request, on: model)
            }
            return .json(report)
        } catch {
            throw MCPFailure(error)
        }
    }

    package static func call(
        name: String,
        argumentsJSON: String?,
        orchestrator: any ModelOrchestrating
    ) async throws(BasaltError) -> String {
        guard name == toolName else {
            throw .invalidRequestStructure(details: "unknown tool '\(name)'")
        }
        let args = parseJSONDict(argumentsJSON)
        let request: ScreeningAndIndices1196Request
        do {
            request = try decodeRequest(args)
        } catch {
            throw .invalidRequestStructure(details: error.message)
        }
        let report: ScreeningAndIndices1196Report
        if request.prompt == nil && request.spans == nil {
            report = try ScreeningAndIndices1196Runner.run(request)
        } else {
            report = try await orchestrator.research { model throws(BasaltError) in
                try await evaluateLivePrompt(request, on: model)
            }
        }
        do {
            let data = try MCPWire.encoder.encode(report)
            return String(decoding: data, as: UTF8.self)
        } catch {
            throw .inferenceError("failed to encode ScreeningAndIndices1196Report: \(error.localizedDescription)")
        }
    }

    static func evaluateLivePrompt(
        _ request: ScreeningAndIndices1196Request,
        on model: any ModelResearch
    ) async throws(BasaltError) -> ScreeningAndIndices1196Report {
        let spans = request.resolvedSpans()
        guard (1 ... ExplainabilityLimits.maxSpans).contains(spans.count) else {
            throw .invalidRequestStructure(details: "resolved span count \(spans.count) out of range")
        }
        let lab = try ResearchCall.lab(model)
        let completionText = request.completion ?? "."
        let index = request.index ?? .faithSHAP
        let kernel: CoalitionKernel = (index == .banzhaf || index == .bii || index == .faithBanzhaf) ? .banzhaf(p: request.banzhafP) : .shapley
        let plan = try CoalitionSampler.sample(featureCount: spans.count, budget: request.budget, kernel: kernel, paired: request.paired, seed: request.seed)
        var observations: [CoalitionObservation] = []
        observations.reserveCapacity(plan.coalitions.count)
        for (mask, weight) in zip(plan.coalitions, plan.weights) {
            let parts = (0 ..< spans.count).compactMap { idx -> String? in
                if mask.contains(idx) { return spans[idx] }
                return request.baselineText
            }
            let text = parts.isEmpty ? " " : parts.joined(separator: " ")
            let scoreReq = ScoreRequest(messages: [["role": "user", "content": text]], completion: [], topLogprobs: 1, completionText: completionText)
            let scoreReport = try await lab.score(scoreReq)
            let val = -(scoreReport.meanNLL ?? 0.0)
            observations.append(CoalitionObservation(mask: mask, value: val, weight: weight))
        }
        let cfg = Indices1196Config(index: index, maxOrder: request.maxOrder, banzhafP: request.banzhafP, archipelagoThreshold: request.archipelagoThreshold, isExact: plan.isExact)
        let solved = try HigherOrderIndices1196Solver.solve(featureCount: spans.count, observations: observations, config: cfg)
        var report = ScreeningAndIndices1196Report(
            index: index, removalSemantics: request.semantics, screeningMethod: nil,
            featureCount: spans.count, featureLabels: spans
        )
        report.populateSolved(
            explanation: solved.explanation, mobiusDividends: solved.mobius,
            archipelago: solved.archipelago, topK: request.topK
        )
        return report
    }

    private static func decodeRequest(_ args: [String: Any]?) throws(MCPFailure) -> ScreeningAndIndices1196Request {
        guard let args, JSONSerialization.isValidJSONObject(args) else {
            throw .invalidParams("\(toolName) requires a JSON object of arguments")
        }
        let request: ScreeningAndIndices1196Request
        do {
            let data = try JSONSerialization.data(withJSONObject: args)
            request = try JSONDecoder().decode(ScreeningAndIndices1196Request.self, from: data)
        } catch {
            throw .invalidParams("\(toolName) invalid arguments: \(error.localizedDescription)")
        }
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        return request
    }

    private static func parseJSONDict(_ raw: String?) -> [String: Any]? {
        guard let raw, let data = raw.data(using: .utf8) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }
}
