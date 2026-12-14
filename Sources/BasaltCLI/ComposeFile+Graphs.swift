import Foundation
import BasaltCore
import Yams

extension ComposeFile.Walk {
    mutating func graphs(_ node: Node?, into spec: inout ComposeSpec) {
        guard let node else { return }
        if node.mapping == nil {
            issue("graphs", node, "must be a mapping of graph name to steps and output")
            return
        }
        for (name, value) in named(node, path: "graphs") {
            let path = "graphs.\(name)"
            if let parsed = graph(value, path: path) {
                spec.graphs[name] = parsed
            }
        }
    }

    mutating func graph(_ node: Node, path: String) -> ComposeGraphSpec? {
        guard let field = fields(node, path: path, section: "graph"),
              included(field["profiles"], path: "\(path).profiles")
        else { return nil }
        let budget = field["budget"].flatMap { graphBudget($0, path: "\(path).budget") }
        let steps = graphSteps(field["steps"], path: "\(path).steps")
        let output = text(field["output"], "\(path).output") ?? ""
        return ComposeGraphSpec(budget: budget, steps: steps, output: output)
    }

    private mutating func graphBudget(_ node: Node, path: String) -> GraphBudgetSpec? {
        guard let field = fields(node, path: path, section: "graph_budget") else { return nil }
        return GraphBudgetSpec(
            maxModelCalls: integer(field["max_model_calls"], "\(path).max_model_calls"),
            maxTokens: integer(field["max_tokens"], "\(path).max_tokens"),
            maxSeconds: number(field["max_seconds"], "\(path).max_seconds"),
            usdMax: number(field["usd_max"], "\(path).usd_max")
        )
    }

    private mutating func graphSteps(_ node: Node?, path: String) -> [GraphStepSpec] {
        guard let node else {
            issue(path, Node.scalar(Node.Scalar("")), "a graph needs steps")
            return []
        }
        guard let items = node.sequence else {
            issue(path, node, "must be a list of steps")
            return []
        }
        var parsed: [GraphStepSpec] = []
        for (index, item) in items.enumerated() {
            if let step = graphStep(item, path: "\(path)[\(index)]") {
                parsed.append(step)
            }
        }
        return parsed
    }

    private mutating func graphStep(_ node: Node, path: String) -> GraphStepSpec? {
        lines[path] = node.mark?.line
        guard let field = fields(node, path: path, section: "graph_step") else { return nil }
        let id = text(field["id"], "\(path).id") ?? ""
        guard let typeRaw = text(field["type"], "\(path).type"),
              let type = GraphStepType(rawValue: typeRaw)
        else {
            let allowed = GraphStepType.allCases.map(\.rawValue).joined(separator: ", ")
            issue("\(path).type", field["type"] ?? node, "must be one of \(allowed)")
            return nil
        }
        var step = GraphStepSpec(id: id, type: type)
        step.needs = list(field["needs"], "\(path).needs")
        if let whenNode = field["when"] { step.when = when(whenNode, path: "\(path).when") }
        if let inNode = field["in"] { step.inputs = graphInputs(inNode, path: "\(path).in") }
        parseStepCommonOptions(field, path: path, into: &step)
        parseStepTypeOptions(field, path: path, into: &step)
        return step
    }
}

private extension ComposeFile.Walk {
    mutating func parseStepCommonOptions(_ field: [String: Node], path: String, into step: inout GraphStepSpec) {
        if let outRaw = text(field["out"], "\(path).out") {
            step.out = GraphOutputKind(rawValue: outRaw)
            if step.out == nil {
                let allowed = GraphOutputKind.allCases.map(\.rawValue).joined(separator: ", ")
                issue("\(path).out", field["out"]!, "must be one of \(allowed)")
            }
        }
        if let timeoutNode = field["timeout"] {
            step.timeoutSeconds = Self.durationSeconds(timeoutNode)
            if step.timeoutSeconds == nil {
                issue("\(path).timeout", timeoutNode, "a duration such as 30s, 5m or 1h")
            }
        }
        if let retryNode = field["retry"], let rf = fields(retryNode, path: "\(path).retry", section: "graph_retry") {
            if let maxVal = integer(rf["max"], "\(path).retry.max") {
                step.retry = GraphRetrySpec(max: maxVal)
            }
        }
        if let onError = text(field["on_error"], "\(path).on_error") {
            step.onError = GraphOnError(rawValue: onError)
        }
    }

    mutating func parseStepTypeOptions(_ field: [String: Node], path: String, into step: inout GraphStepSpec) {
        step.documents = list(field["documents"], "\(path).documents")
        step.audio = list(field["audio"], "\(path).audio")
        step.cascade = list(field["cascade"], "\(path).cascade")
        step.escalateBelow = number(field["escalate_below"], "\(path).escalate_below")
        step.abstainBelow = number(field["abstain_below"], "\(path).abstain_below")
        step.minMargin = number(field["min_margin"], "\(path).min_margin")
        if let epNode = field["epistemic"] { step.epistemic = epistemic(epNode, path: "\(path).epistemic") }
        step.model = text(field["model"], "\(path).model")
        step.adapter = text(field["adapter"], "\(path).adapter")
        if let routesNode = field["routes"] { step.routes = routes(routesNode, path: "\(path).routes") }
        step.maxTokens = integer(field["max_tokens"], "\(path).max_tokens")
        step.temperature = number(field["temperature"], "\(path).temperature")
        step.tool = text(field["tool"], "\(path).tool")
        step.store = text(field["store"], "\(path).store")
        step.operation = text(field["operation"], "\(path).operation")
        step.graph = text(field["graph"], "\(path).graph")
    }

    mutating func graphInputs(_ node: Node, path: String) -> [String: GraphValue] {
        guard let mapping = node.mapping else {
            issue(path, node, "in must be a mapping")
            return [:]
        }
        var out: [String: GraphValue] = [:]
        for (key, value) in mapping {
            guard key.scalar != nil, let name = key.string, !name.isEmpty else {
                issue(path, key, "keys are plain names")
                continue
            }
            lines["\(path).\(name)"] = key.mark?.line
            out[name] = graphValue(value)
        }
        return out
    }

    private static let nullScalars: Set<String> = ["", "null", "Null", "NULL", "~"]

    func graphValue(_ node: Node) -> GraphValue {
        if let mapping = node.mapping {
            var dict: [String: GraphValue] = [:]
            for (k, v) in mapping {
                if let name = k.string { dict[name] = graphValue(v) }
            }
            return .object(dict)
        }
        if let sequence = node.sequence {
            return .array(sequence.map { graphValue($0) })
        }
        if let scalar = node.scalar {
            if scalar.style == .singleQuoted || scalar.style == .doubleQuoted {
                return .string(scalar.string)
            }
            if Self.nullScalars.contains(scalar.string) {
                return .null
            }
            if let b = node.bool { return .bool(b) }
            if let i = node.int { return .int(i) }
            if let d = node.float { return .double(d) }
            return .string(scalar.string)
        }
        return .null
    }

    static func durationSeconds(_ node: Node) -> Double? {
        if let i = node.int { return Double(i) }
        if let f = node.float { return f }
        guard let text = node.scalar?.string, let unit = text.last, let value = Double(text.dropLast()) else { return nil }
        switch unit {
        case "s": return value
        case "m": return value * 60
        case "h": return value * 3600
        default: return nil
        }
    }
}
