import Foundation

public enum ComposeGraphValidator {
    public static let maxGraphDepth = 4
    static let validInputFields: Set<String> = ["text", "attachments", "questions", "task", "pages", "state"]
    static var templatePattern: Regex<(Substring, Substring)> { /\{\{([^}]+)\}\}/ }

    public static func validate(_ spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if spec.version < 3, !spec.graphs.isEmpty {
            issues.append(.init("graphs", "needs version: 3"))
        }
        if spec.version >= 3, !spec.hasPipeline {
            if spec.graphs.isEmpty {
                issues.append(.init("graphs", "a version 3 compose file needs graphs (with a default graph) or a pipeline"))
            } else if spec.graphs[ComposeSpec.defaultPipeline] == nil {
                issues.append(.init("graphs.default", "a version 3 compose file needs a default graph"))
            }
        }
        if spec.hasPipeline, spec.graphs[ComposeSpec.defaultPipeline] != nil {
            issues.append(.init("graphs.default", "default is already defined by pipeline"))
        }
        for name in spec.graphs.keys.sorted() where spec.pipelines[name] != nil {
            issues.append(.init("graphs.\(name)", "\(name) is already defined by pipelines"))
        }
        for name in spec.graphs.keys.sorted() {
            guard let graph = spec.graphs[name] else { continue }
            issues += validateGraph(name: name, graph: graph, spec: spec)
        }
        issues += validateGraphCalls(spec.graphs)
        return issues
    }

    public static func validateGraph(name: String, graph: ComposeGraphSpec, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        let prefix = "graphs.\(name)"
        var issues: [ComposeSpec.Issue] = []
        if name.isEmpty || (name != ComposeSpec.defaultPipeline && !name.allSatisfy({ $0.isLowercase || $0.isNumber || $0 == "-" })) {
            issues.append(.init(prefix, "a graph name uses lowercase letters, digits and -"))
        }
        if let budget = graph.budget {
            issues += validateBudget(budget, prefix: "\(prefix).budget")
        }
        if graph.steps.isEmpty {
            issues.append(.init("\(prefix).steps", "a graph needs at least one step"))
            return issues
        }
        let indexByID = stepIndexMap(graph.steps, prefix: prefix, issues: &issues)
        let ancestorsByIndex = stepAncestors(graph.steps, indexByID: indexByID, prefix: prefix, issues: &issues)
        for (index, step) in graph.steps.enumerated() {
            issues += validateStep(
                step,
                at: index,
                in: graph,
                indexByID: indexByID,
                ancestorsByIndex: ancestorsByIndex,
                prefix: "\(prefix).steps[\(index)]",
                spec: spec
            )
        }
        let fallbackTargets = Set(graph.steps.compactMap(\.onError.fallbackStep))
        if indexByID[graph.output] == nil {
            issues.append(.init("\(prefix).output", "\(graph.output.isEmpty ? "output" : graph.output) is not a step declared in \(prefix).steps"))
        } else if fallbackTargets.contains(graph.output) {
            issues.append(.init("\(prefix).output", "output step '\(graph.output)' is a fallback-only step and cannot be the graph output"))
        }
        return issues
    }

    private static func validateBudget(_ budget: GraphBudgetSpec, prefix: String) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if let calls = budget.maxModelCalls, calls <= 0 {
            issues.append(.init("\(prefix).max_model_calls", "must be positive"))
        }
        if let tokens = budget.maxTokens, tokens <= 0 {
            issues.append(.init("\(prefix).max_tokens", "must be positive"))
        }
        if let seconds = budget.maxSeconds, !seconds.isFinite || seconds <= 0 {
            issues.append(.init("\(prefix).max_seconds", "must be positive"))
        }
        if let usd = budget.usdMax, !usd.isFinite || usd <= 0 {
            issues.append(.init("\(prefix).usd_max", "must be positive"))
        }
        return issues
    }

    private static func stepIndexMap(
        _ steps: [GraphStepSpec],
        prefix: String,
        issues: inout [ComposeSpec.Issue]
    ) -> [String: Int] {
        var map: [String: Int] = [:]
        for (index, step) in steps.enumerated() {
            let path = "\(prefix).steps[\(index)].id"
            guard isValidStepID(step.id) else {
                issues.append(.init(path, "step id must use letters, digits, _ or -"))
                continue
            }
            if map[step.id] != nil {
                issues.append(.init(path, "duplicate step id '\(step.id)'"))
            } else {
                map[step.id] = index
            }
        }
        return map
    }

    private static func isValidStepID(_ id: String) -> Bool {
        !id.isEmpty && !id.hasPrefix("$") && id.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
    }

    private static func stepAncestors(
        _ steps: [GraphStepSpec],
        indexByID: [String: Int],
        prefix: String,
        issues: inout [ComposeSpec.Issue]
    ) -> [Set<String>] {
        var ancestors = Array(repeating: Set<String>(), count: steps.count)
        for (index, step) in steps.enumerated() {
            var seen: Set<String> = []
            for dep in step.needs {
                if !seen.insert(dep).inserted {
                    issues.append(.init("\(prefix).steps[\(index)].needs", "duplicate dependency '\(dep)'"))
                    continue
                }
                guard let depIndex = indexByID[dep] else {
                    issues.append(.init("\(prefix).steps[\(index)].needs", "\(dep) is not a step declared in this graph"))
                    continue
                }
                guard depIndex < index else {
                    issues.append(.init("\(prefix).steps[\(index)].needs", "\(dep) must be an earlier step (index < \(index))"))
                    continue
                }
                ancestors[index].insert(dep)
                ancestors[index].formUnion(ancestors[depIndex])
            }
        }
        return ancestors
    }
}

private extension ComposeGraphValidator {
    static func validateStep(
        _ step: GraphStepSpec,
        at index: Int,
        in graph: ComposeGraphSpec,
        indexByID: [String: Int],
        ancestorsByIndex: [Set<String>],
        prefix: String,
        spec: ComposeSpec
    ) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if let timeout = step.timeoutSeconds, !timeout.isFinite || timeout <= 0 {
            issues.append(.init("\(prefix).timeout", "must be a positive duration"))
        }
        if let retry = step.retry, !(0 ... 10).contains(retry.max) {
            issues.append(.init("\(prefix).retry.max", "must lie between 0 and 10"))
        }
        if let out = step.out, !isCompatibleOutput(out, for: step.type) {
            issues.append(.init("\(prefix).out", "\(out.rawValue) is not valid for step type \(step.type.rawValue)"))
        }
        if let fallback = step.onError.fallbackStep {
            issues += validateFallback(
                fallback,
                fromIndex: index,
                stepID: step.id,
                indexByID: indexByID,
                ancestorsByIndex: ancestorsByIndex,
                prefix: "\(prefix).on_error"
            )
        }
        if let when = step.when {
            issues += validateWhen(when, path: "\(prefix).when")
        }
        for (key, value) in step.inputs.sorted(by: { $0.key < $1.key }) {
            if !isValidMappingKey(key) {
                issues.append(.init("\(prefix).in", "input key '\(key)' must use letters, digits, _, - or ."))
            }
            issues += validateInputValue(value, path: "\(prefix).in.\(key)", stepIndex: index, indexByID: indexByID, ancestors: ancestorsByIndex[index])
        }
        issues += validateStepType(step, prefix: prefix, spec: spec)
        return issues
    }

    static func validateFallback(
        _ fallback: String,
        fromIndex: Int,
        stepID: String,
        indexByID: [String: Int],
        ancestorsByIndex: [Set<String>],
        prefix: String
    ) -> [ComposeSpec.Issue] {
        guard fallback != stepID else {
            return [.init(prefix, "a step cannot name itself as its fallback")]
        }
        guard let targetIndex = indexByID[fallback] else {
            return [.init(prefix, "\(fallback) is not a step declared in this graph")]
        }
        guard targetIndex > fromIndex else {
            return [.init(prefix, "fallback step \(fallback) must appear after \(stepID)")]
        }
        if ancestorsByIndex[targetIndex].contains(stepID) {
            return [.init(prefix, "fallback step \(fallback) cannot depend on \(stepID)")]
        }
        return []
    }

    static func isCompatibleOutput(_ out: GraphOutputKind, for type: GraphStepType) -> Bool {
        switch type {
        case .perceive, .memory: out == .text
        case .decide: out == .decision
        case .model: out == .text || out == .json
        case .tool: out == .json
        case .approve: out == .approval
        case .graph: true
        }
    }

    static func validateInputValue(
        _ value: GraphValue,
        path: String,
        stepIndex: Int,
        indexByID: [String: Int],
        ancestors: Set<String>
    ) -> [ComposeSpec.Issue] {
        switch value {
        case .string(let text):
            return validateTemplateString(text, path: path, stepIndex: stepIndex, indexByID: indexByID, ancestors: ancestors)
        case .array(let items):
            return items.enumerated().flatMap {
                validateInputValue($0.element, path: "\(path)[\($0.offset)]", stepIndex: stepIndex, indexByID: indexByID, ancestors: ancestors)
            }
        case .object(let map):
            return map.sorted(by: { $0.key < $1.key }).flatMap { key, val -> [ComposeSpec.Issue] in
                var sub = isValidMappingKey(key) ? [] : [ComposeSpec.Issue(path, "object key '\(key)' must use letters, digits, _, - or .")]
                sub += validateInputValue(val, path: "\(path).\(key)", stepIndex: stepIndex, indexByID: indexByID, ancestors: ancestors)
                return sub
            }
        case .null, .bool, .int, .double:
            return []
        }
    }

    static func validateTemplateString(
        _ text: String,
        path: String,
        stepIndex: Int,
        indexByID: [String: Int],
        ancestors: Set<String>
    ) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("$input.") {
            let field = String(trimmed.dropFirst("$input.".count))
            if !validInputFields.contains(field) {
                issues.append(.init(path, "unknown input field '$input.\(field)'"))
            }
            return issues
        }
        for match in text.matches(of: templatePattern) {
            let expr = match.1.trimmingCharacters(in: .whitespacesAndNewlines)
            if expr.hasPrefix("$input.") {
                let field = String(expr.dropFirst("$input.".count))
                if !validInputFields.contains(field) {
                    issues.append(.init(path, "unknown input field '$input.\(field)'"))
                }
                continue
            }
            let base = expr.split(separator: ".", maxSplits: 1).first.map(String.init) ?? ""
            guard let refIndex = indexByID[base] else {
                issues.append(.init(path, "template {{\(expr)}} references unknown step '\(base)'"))
                continue
            }
            guard refIndex < stepIndex else {
                issues.append(.init(path, "template {{\(expr)}} must reference an earlier step"))
                continue
            }
            if !ancestors.contains(base) {
                issues.append(.init(path, "template {{\(expr)}} references '\(base)' which must appear in needs"))
            }
        }
        return issues
    }
}

private extension ComposeGraphValidator {
    static func validateStepType(_ step: GraphStepSpec, prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues = strayTypeFieldIssues(step, prefix: prefix)
        switch step.type {
        case .perceive: issues += validatePerceiveStep(step, prefix: prefix, spec: spec)
        case .decide: issues += validateDecideStep(step, prefix: prefix, spec: spec)
        case .model: issues += validateModelStep(step, prefix: prefix, spec: spec)
        case .tool: issues += validateToolStep(step, prefix: prefix)
        case .memory: issues += validateMemoryStep(step, prefix: prefix)
        case .approve: break
        case .graph: issues += validateSubgraphStep(step, prefix: prefix, spec: spec)
        }
        return issues
    }

    static func strayTypeFieldIssues(_ step: GraphStepSpec, prefix: String) -> [ComposeSpec.Issue] {
        let fields: [(String, Bool, GraphStepType)] = [
            ("documents", !step.documents.isEmpty, .perceive),
            ("audio", !step.audio.isEmpty, .perceive),
            ("cascade", !step.cascade.isEmpty, .decide),
            ("escalate_below", step.escalateBelow != nil, .decide),
            ("abstain_below", step.abstainBelow != nil, .decide),
            ("min_margin", step.minMargin != nil, .decide),
            ("epistemic", step.epistemic != nil, .decide),
            ("model", step.model != nil, .model),
            ("adapter", step.adapter != nil, .model),
            ("routes", !step.routes.isEmpty, .model),
            ("max_tokens", step.maxTokens != nil, .model),
            ("temperature", step.temperature != nil, .model),
            ("tool", step.tool != nil, .tool),
            ("store", step.store != nil, .memory),
            ("operation", step.operation != nil, .memory),
            ("graph", step.graph != nil, .graph),
        ]
        return fields.compactMap { name, isSet, owner in
            guard isSet, step.type != owner else { return nil }
            return .init("\(prefix).\(name)", "\(name) is only valid on \(owner.rawValue) steps, not \(step.type.rawValue)")
        }
    }

    static func validatePerceiveStep(_ step: GraphStepSpec, prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        let pairs = [("documents", step.documents, ComposeSpec.appleVision), ("audio", step.audio, ComposeSpec.speechAnalyzer)]
        for (key, names, builtin) in pairs {
            let declared = names.filter { spec.models[$0] != nil }
            for name in names where name != builtin && spec.models[name] == nil {
                issues.append(.init("\(prefix).\(key)", "\(name) is neither a declared model nor \(builtin)"))
            }
            if declared.count > 1 {
                issues.append(.init("\(prefix).\(key)", "one model per modality; \(declared.joined(separator: ", ")) are several"))
            }
            for name in declared where spec.models[name]?.isCloud == true {
                issues.append(.init("\(prefix).\(key)", "\(name) is a cloud model; perceived documents and audio never leave the machine"))
            }
        }
        return issues
    }

    static func validateDecideStep(_ step: GraphStepSpec, prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if step.cascade.isEmpty {
            issues.append(.init("\(prefix).cascade", "a decide step needs a cascade of decision models"))
            return issues
        }
        for name in step.cascade where spec.models[name] == nil {
            issues.append(.init("\(prefix).cascade", "\(name) is not a declared model"))
        }
        if Set(step.cascade).count != step.cascade.count {
            issues.append(.init("\(prefix).cascade", "a model appears twice"))
        }
        if step.cascade.last.flatMap({ spec.models[$0]?.isCloud }) != false {
            issues.append(.init("\(prefix).cascade", "a cascade ends with a local model"))
        } else if step.cascade.count > 4 {
            issues.append(.init("\(prefix).cascade", "a cascade has at most four stages"))
        }
        if step.escalateBelow != nil, step.cascade.count < 2 {
            issues.append(.init("\(prefix).escalate_below", "applies only to a cascade of more than one model"))
        }
        for (key, value) in [("escalate_below", step.escalateBelow), ("abstain_below", step.abstainBelow), ("min_margin", step.minMargin)] {
            if let value, !value.isFinite || !(0 ... 1).contains(value) {
                issues.append(.init("\(prefix).\(key)", "must lie between 0 and 1"))
            }
        }
        if let ep = step.epistemic {
            for (key, value) in [
                ("support_threshold", ep.supportThreshold),
                ("refutation_threshold", ep.refutationThreshold),
                ("tool_threshold", ep.toolThreshold),
            ] where !value.isFinite || !(0 ... 1).contains(value) {
                issues.append(.init("\(prefix).epistemic.\(key)", "must lie between 0 and 1"))
            }
        }
        return issues
    }
}

private extension ComposeGraphValidator {
    static func validateModelStep(_ step: GraphStepSpec, prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if step.model == nil, step.routes.isEmpty {
            issues.append(.init("\(prefix).model", "a model step needs model or routes"))
        }
        if let model = step.model, spec.models[model] == nil {
            issues.append(.init("\(prefix).model", "\(model) is not a model declared under models"))
        }
        if let adapter = step.adapter {
            issues += validateAdapterBinding(adapter, model: step.model, path: "\(prefix).adapter", spec: spec)
        }
        issues += validateModelRoutes(step.routes, prefix: "\(prefix).routes", spec: spec)
        if let maxTokens = step.maxTokens, maxTokens <= 0 {
            issues.append(.init("\(prefix).max_tokens", "must be positive"))
        }
        if let temp = step.temperature, !temp.isFinite || temp < 0 {
            issues.append(.init("\(prefix).temperature", "must be non-negative"))
        }
        return issues
    }

    static func validateAdapterBinding(_ adapter: String, model: String?, path: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        guard let declared = spec.adapters[adapter] else {
            return [.init(path, "\(adapter) is not an adapter declared under adapters")]
        }
        guard let model else {
            return [.init(path, "adapter \(adapter) requires model: \(declared.base)")]
        }
        if declared.base != model {
            return [.init(path, "adapter \(adapter) belongs to base \(declared.base), not \(model)")]
        }
        return []
    }

    static func validateModelRoutes(_ routes: [AnswerRoute], prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        if let last = routes.last, last.when != AnswerRoute.When() {
            issues.append(.init(prefix, "the last route takes every request left: give it no when"))
        }
        for (idx, route) in routes.enumerated() {
            if spec.models[route.model] == nil {
                issues.append(.init("\(prefix)[\(idx)].model", "\(route.model) is not a declared model"))
            }
            if let fb = route.fallback, spec.models[fb] == nil {
                issues.append(.init("\(prefix)[\(idx)].fallback", "\(fb) is not a declared model"))
            }
            if let ad = route.adapter {
                issues += validateAdapterBinding(ad, model: route.model, path: "\(prefix)[\(idx)].adapter", spec: spec)
            }
            issues += validateWhen(route.when, path: "\(prefix)[\(idx)].when")
        }
        return issues
    }

    static func validateWhen(_ when: AnswerRoute.When, path: String) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        for key in when.decide.keys.sorted() where !isValidMappingKey(key) {
            issues.append(.init("\(path).decide", "decide key '\(key)' must use letters, digits, _, - or ."))
        }
        if let over = when.promptTokensOver, over <= 0 {
            issues.append(.init("\(path).prompt_tokens.over", "must be positive"))
        }
        return issues
    }

    private static let mappingKeyStart = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
    private static let mappingKeyBody = mappingKeyStart.union(CharacterSet(charactersIn: "-."))

    static func isValidMappingKey(_ key: String) -> Bool {
        guard !key.isEmpty, key.count <= 128, let first = key.unicodeScalars.first else { return false }
        return mappingKeyStart.contains(first) && key.unicodeScalars.allSatisfy(mappingKeyBody.contains)
    }

    static func validateToolStep(_ step: GraphStepSpec, prefix: String) -> [ComposeSpec.Issue] {
        guard let tool = step.tool?.trimmingCharacters(in: .whitespacesAndNewlines), !tool.isEmpty else {
            return [.init("\(prefix).tool", "a tool step needs a basalt MCP tool name")]
        }
        if tool.contains(":") || tool.contains(where: \.isWhitespace) {
            return [.init("\(prefix).tool", "tool '\(tool)' must be an in-process basalt MCP tool name")]
        }
        return []
    }

    static func validateMemoryStep(_ step: GraphStepSpec, prefix: String) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        guard let store = step.store, GraphMemoryStore(rawValue: store) != nil else {
            let allowed = GraphMemoryStore.allCases.map(\.rawValue).joined(separator: ", ")
            return [.init("\(prefix).store", "must be one of \(allowed)")]
        }
        if let op = step.operation, GraphMemoryOperation(rawValue: op) == nil {
            issues.append(.init("\(prefix).operation", "must be lookup or store"))
        }
        return issues
    }

    static func validateSubgraphStep(_ step: GraphStepSpec, prefix: String, spec: ComposeSpec) -> [ComposeSpec.Issue] {
        guard let target = step.graph, !target.isEmpty else {
            return [.init("\(prefix).graph", "a graph step needs a target graph name")]
        }
        if spec.graphs[target] == nil {
            return [.init("\(prefix).graph", "\(target) is not a graph declared under graphs")]
        }
        return []
    }
}

extension ComposeGraphValidator {
    static func validateGraphCalls(_ graphs: [String: ComposeGraphSpec]) -> [ComposeSpec.Issue] {
        var issues: [ComposeSpec.Issue] = []
        var memoDepth: [String: Int] = [:]
        var active: Set<String> = []
        for name in graphs.keys.sorted() {
            let depth = measureDepth(name, graphs: graphs, active: &active, memo: &memoDepth, issues: &issues)
            if depth > maxGraphDepth {
                issues.append(.init("graphs.\(name)", "graph call depth \(depth) exceeds maximum \(maxGraphDepth)"))
            }
        }
        return issues
    }

    static func measureDepth(
        _ name: String,
        graphs: [String: ComposeGraphSpec],
        active: inout Set<String>,
        memo: inout [String: Int],
        issues: inout [ComposeSpec.Issue]
    ) -> Int {
        if let cached = memo[name] { return cached }
        guard let graph = graphs[name] else { return 0 }
        active.insert(name)
        defer { active.remove(name) }
        var maxChild = 0
        for (idx, step) in graph.steps.enumerated() where step.type == .graph {
            guard let target = step.graph, graphs[target] != nil else { continue }
            if active.contains(target) {
                issues.append(.init("graphs.\(name).steps[\(idx)].graph", "graph call cycle involving '\(target)'"))
                return maxGraphDepth + 1
            }
            maxChild = max(maxChild, measureDepth(target, graphs: graphs, active: &active, memo: &memo, issues: &issues))
        }
        let depth = 1 + maxChild
        memo[name] = depth
        return depth
    }
}
