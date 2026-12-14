import Foundation

public enum ComposeGraphLifter {
    public static func lift(_ spec: ComposeSpec) -> [String: ComposeGraphSpec] {
        var graphs: [String: ComposeGraphSpec] = [:]
        for (name, view) in spec.views {
            graphs[name] = liftView(view)
        }
        return graphs
    }

    public static func liftView(_ view: ComposeSpec) -> ComposeGraphSpec {
        var steps: [GraphStepSpec] = []
        var perceive = GraphStepSpec(id: "perceive", type: .perceive)
        perceive.documents = view.documents
        perceive.audio = view.audio
        perceive.inputs = ["files": .string("$input.attachments")]
        perceive.out = .text
        steps.append(perceive)

        var answerNeeds = ["perceive"]
        if !view.cascade.isEmpty {
            var decide = GraphStepSpec(id: "decide", type: .decide)
            decide.needs = ["perceive"]
            decide.cascade = view.cascade
            decide.escalateBelow = view.escalateBelow
            decide.abstainBelow = view.abstainBelow
            decide.minMargin = view.minMargin
            decide.epistemic = view.epistemic
            decide.inputs = [
                "state": .string("{{perceive}}\n{{$input.text}}"),
                "questions": .string("$input.questions"),
            ]
            decide.out = .decision
            steps.append(decide)
            answerNeeds.append("decide")
        }

        var answer = GraphStepSpec(id: "answer", type: .model)
        answer.needs = answerNeeds
        answer.model = view.answer
        answer.adapter = view.answerAdapter
        answer.routes = view.routes
        answer.inputs = [
            "prompt": .string("{{perceive}}\n{{$input.text}}\n{{$input.task}}"),
            "questions": .string("$input.questions"),
            "task": .string("$input.task"),
        ]
        answer.out = .text
        steps.append(answer)

        return ComposeGraphSpec(steps: steps, output: "answer")
    }

    public static func liftYAML(_ spec: ComposeSpec) -> String {
        var lines: [String] = [
            "version: 3",
            "name: \(yamlScalar(spec.name))",
        ]
        if spec.memory != .auto {
            lines.append("memory: \(spec.memory.rawValue)")
        }
        if let budget = spec.budget {
            lines.append("budget: { usd_max: \(formatNumber(budget)) }")
        }
        if spec.models.isEmpty {
            lines.append("models: {}")
        } else {
            lines.append("models:")
            for name in spec.models.keys.sorted() {
                if let model = spec.models[name] {
                    lines.append(contentsOf: modelYAML(name: name, model: model))
                }
            }
        }
        if !spec.adapters.isEmpty {
            lines.append("adapters:")
            for name in spec.adapters.keys.sorted() {
                if let adapter = spec.adapters[name] {
                    lines.append(contentsOf: adapterYAML(name: name, adapter: adapter))
                }
            }
        }
        let graphs = spec.graphs.isEmpty ? lift(spec) : spec.graphs
        lines.append("graphs:")
        for name in graphs.keys.sorted() {
            if let graph = graphs[name] {
                lines.append(contentsOf: graphYAML(name: name, graph: graph))
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

extension ComposeGraphLifter {
    static func modelYAML(name: String, model: ComposeSpec.Model) -> [String] {
        var out = ["  \(yamlKey(name)):"]
        let sourceText: String = switch model.source {
        case .local(let s): s
        case .cloud(let provider, let id): "cloud:\(provider)/\(id)"
        }
        out.append("    source: \(yamlScalar(sourceText))")
        if let keep = model.keep { out.append("    keep: \(keep.rawValue)") }
        if let idle = model.idleUnload { out.append("    idle_unload: \(idle)s") }
        if let env = model.apiKeyEnv { out.append("    api_key_env: \(env)") }
        if let data = model.data { out.append("    data: \(data)") }
        if let budget = model.budget { out.append("    budget: { usd_per_day: \(formatNumber(budget)) }") }
        return out
    }

    static func graphYAML(name: String, graph: ComposeGraphSpec) -> [String] {
        var out = ["  \(yamlKey(name)):"]
        if let budget = graph.budget {
            var parts: [String] = []
            if let c = budget.maxModelCalls { parts.append("max_model_calls: \(c)") }
            if let t = budget.maxTokens { parts.append("max_tokens: \(t)") }
            if let s = budget.maxSeconds { parts.append("max_seconds: \(formatNumber(s))") }
            if let u = budget.usdMax { parts.append("usd_max: \(formatNumber(u))") }
            if !parts.isEmpty { out.append("    budget: { \(parts.joined(separator: ", ")) }") }
        }
        out.append("    steps:")
        for step in graph.steps {
            out.append(contentsOf: stepYAML(step))
        }
        out.append("    output: \(graph.output)")
        return out
    }

    static func stepYAML(_ step: GraphStepSpec) -> [String] {
        var out = [
            "      - id: \(step.id)",
            "        type: \(step.type.rawValue)",
        ]
        if !step.needs.isEmpty { out.append("        needs: [\(step.needs.joined(separator: ", "))]") }
        if let when = step.when {
            let parts = whenParts(when)
            if !parts.isEmpty { out.append("        when: { \(parts.joined(separator: ", ")) }") }
        }
        out += stepTypeYAML(step)
        if !step.inputs.isEmpty {
            let pairs = step.inputs.keys.sorted().map { "\(yamlKey($0)): \(graphValueYAML(step.inputs[$0]!))" }
            out.append("        in: { \(pairs.joined(separator: ", ")) }")
        }
        if let outKind = step.out { out.append("        out: \(outKind.rawValue)") }
        if let timeout = step.timeoutSeconds { out.append("        timeout: \(formatNumber(timeout))s") }
        if let retry = step.retry { out.append("        retry: { max: \(retry.max) }") }
        if step.onError != .fail { out.append("        on_error: \(step.onError.rawValue)") }
        return out
    }

    static func stepTypeYAML(_ step: GraphStepSpec) -> [String] {
        perceiveAndDecideYAML(step) + modelAndTargetYAML(step)
    }

    private static func perceiveAndDecideYAML(_ step: GraphStepSpec) -> [String] {
        var out: [String] = []
        if !step.documents.isEmpty { out.append("        documents: [\(step.documents.joined(separator: ", "))]") }
        if !step.audio.isEmpty { out.append("        audio: [\(step.audio.joined(separator: ", "))]") }
        if !step.cascade.isEmpty { out.append("        cascade: [\(step.cascade.joined(separator: ", "))]") }
        if let esc = step.escalateBelow { out.append("        escalate_below: \(formatNumber(esc))") }
        if let abs = step.abstainBelow { out.append("        abstain_below: \(formatNumber(abs))") }
        if let margin = step.minMargin { out.append("        min_margin: \(formatNumber(margin))") }
        if let ep = step.epistemic { out.append(contentsOf: epistemicYAML(ep)) }
        return out
    }

    private static func modelAndTargetYAML(_ step: GraphStepSpec) -> [String] {
        var out: [String] = []
        if let model = step.model { out.append("        model: \(model)") }
        if let adapter = step.adapter { out.append("        adapter: \(adapter)") }
        if !step.routes.isEmpty { out.append(contentsOf: routesYAML(step.routes)) }
        if let maxTokens = step.maxTokens { out.append("        max_tokens: \(maxTokens)") }
        if let temp = step.temperature { out.append("        temperature: \(formatNumber(temp))") }
        if let tool = step.tool { out.append("        tool: \(tool)") }
        if let store = step.store { out.append("        store: \(store)") }
        if let operation = step.operation { out.append("        operation: \(operation)") }
        if let graph = step.graph { out.append("        graph: \(graph)") }
        return out
    }
}

extension ComposeGraphLifter {
    static func epistemicYAML(_ ep: EpistemicGateSpec) -> [String] {
        var out = [
            "        epistemic:",
            "          enabled: \(ep.enabled)",
            "          support_threshold: \(formatNumber(ep.supportThreshold))",
            "          refutation_threshold: \(formatNumber(ep.refutationThreshold))",
            "          tool_threshold: \(formatNumber(ep.toolThreshold))",
            "          on_no_evidence: \(ep.onNoEvidence.rawValue)",
            "          on_conflict: \(ep.onConflict.rawValue)",
        ]
        if let msg = ep.abstainMessage {
            out.append("          abstain_message: \(yamlScalar(msg))")
        }
        return out
    }

    static func routesYAML(_ routes: [AnswerRoute]) -> [String] {
        var out = ["        routes:"]
        for route in routes {
            var line = "          - model: \(route.model)"
            if let adapter = route.adapter { line += ", adapter: \(adapter)" }
            if let fb = route.fallback { line += ", fallback: \(fb)" }
            out.append(line.replacingOccurrences(of: "          - ", with: "          - { ") + routeWhenSuffix(route.when) + " }")
        }
        return out
    }

    static func routeWhenSuffix(_ when: AnswerRoute.When) -> String {
        let parts = whenParts(when)
        return parts.isEmpty ? "" : ", when: { \(parts.joined(separator: ", ")) }"
    }

    static func whenParts(_ when: AnswerRoute.When) -> [String] {
        var parts: [String] = []
        if let mod = when.modality { parts.append("modality: \(mod.rawValue)") }
        if !when.decide.isEmpty {
            let pairs = when.decide.keys.sorted().map { "\(yamlKey($0)): \(yamlScalar(when.decide[$0]!))" }
            parts.append("decide: { \(pairs.joined(separator: ", ")) }")
        }
        if let over = when.promptTokensOver { parts.append("prompt_tokens: { over: \(over) }") }
        if let esc = when.escalated { parts.append("escalated: \(esc)") }
        if let cost = when.costLeft { parts.append("cost_left: \(cost)") }
        return parts
    }

    static func graphValueYAML(_ value: GraphValue) -> String {
        switch value {
        case .null: "null"
        case .bool(let v): v ? "true" : "false"
        case .int(let v): String(v)
        case .double(let v): formatNumber(v)
        case .string(let v): yamlScalar(v)
        case .array(let items): "[\(items.map(graphValueYAML).joined(separator: ", "))]"
        case .object(let map):
            "{ \(map.keys.sorted().map { "\(yamlKey($0)): \(graphValueYAML(map[$0]!))" }.joined(separator: ", ")) }"
        }
    }

    static func yamlKey(_ key: String) -> String {
        isPlainYAMLKey(key) ? key : yamlScalar(key)
    }

    private static let plainKeyStart = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
    private static let plainKeyBody = plainKeyStart.union(CharacterSet(charactersIn: "0123456789-."))
    private static let reservedYAMLKeys: Set<String> = ["true", "false", "null", "yes", "no", "on", "off", "y", "n", "~"]

    private static func isPlainYAMLKey(_ key: String) -> Bool {
        guard !key.isEmpty, !reservedYAMLKeys.contains(key.lowercased()), let first = key.unicodeScalars.first else {
            return false
        }
        return plainKeyStart.contains(first) && key.unicodeScalars.allSatisfy(plainKeyBody.contains)
    }

    static func yamlScalar(_ text: String) -> String {
        var out = "\""
        out.reserveCapacity(text.count + 2)
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x5C: out += "\\\\"
            case 0x22: out += "\\\""
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00 ..< 0x20, 0x7F:
                let hex = String(scalar.value, radix: 16, uppercase: false)
                out += hex.count == 1 ? "\\x0\(hex)" : "\\x\(hex)"
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
        return out
    }

    static func formatNumber(_ value: Double) -> String {
        if value.rounded() == value && abs(value) < 1e9 {
            return String(Int(value))
        }
        return String(value)
    }
}
