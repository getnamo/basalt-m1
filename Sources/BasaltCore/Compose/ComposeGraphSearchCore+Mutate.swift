import Foundation

public enum GraphMutationOperator: String, Codable, Sendable, CaseIterable {
    case swapModel = "swap_model"
    case insertStep = "insert_step"
    case removeStep = "remove_step"
    case rewireStep = "rewire_step"
    case addRetry = "add_retry"
    case addFallback = "add_fallback"
    case addWhenBranch = "add_when_branch"
    case tuneTemperature = "tune_temperature"
    case tuneMaxTokens = "tune_max_tokens"
}

public struct GraphMutationProposal: Sendable, Equatable {
    public let graph: ComposeGraphSpec
    public let operatorKind: GraphMutationOperator
    public let description: String
    public let signature: String

    public init(graph: ComposeGraphSpec, operatorKind: GraphMutationOperator, description: String, signature: String) {
        self.graph = graph
        self.operatorKind = operatorKind
        self.description = description
        self.signature = signature
    }
}

public struct GraphValidationGateResult: Sendable, Equatable {
    public let isValid: Bool
    public let reasons: [String]
}

public struct GraphRejectedMutation: Sendable, Equatable {
    public let mutation: String
    public let signature: String
    public let reasons: [String]
}

public struct GraphProposalContext: Sendable {
    public var graphName: String
    public var spec: ComposeSpec
    public var count: Int
    public var avoidedSignatures: Set<String>
    public var failureHints: [String]

    public init(
        graphName: String,
        spec: ComposeSpec,
        count: Int,
        avoidedSignatures: Set<String> = [],
        failureHints: [String] = []
    ) {
        self.graphName = graphName
        self.spec = spec
        self.count = count
        self.avoidedSignatures = avoidedSignatures
        self.failureHints = failureHints
    }
}

public enum ComposeGraphMutator {
    public static func validate(
        _ graph: ComposeGraphSpec,
        name: String,
        in spec: ComposeSpec
    ) -> GraphValidationGateResult {
        var candidateSpec = spec
        candidateSpec.version = max(3, spec.version)
        candidateSpec.graphs[name] = graph
        let issues = ComposeGraphValidator.validateGraph(name: name, graph: graph, spec: candidateSpec)
            + ComposeGraphValidator.validateGraphCalls(candidateSpec.graphs)
        if issues.isEmpty {
            return GraphValidationGateResult(isValid: true, reasons: [])
        }
        return GraphValidationGateResult(
            isValid: false,
            reasons: issues.map { "\($0.path): \($0.message)" }
        )
    }

    public static func signature(of graph: ComposeGraphSpec) -> String {
        let budgetText = graph.budget.map {
            "b:\($0.maxModelCalls.map(String.init) ?? "-"):\($0.maxTokens.map(String.init) ?? "-"):\($0.maxSeconds.map { String(format: "%.2f", $0) } ?? "-"):\($0.usdMax.map { String(format: "%.4f", $0) } ?? "-")"
        } ?? "b:-"
        let stepsText = graph.steps.map(stepSignature).joined(separator: ";")
        return "out=\(graph.output)|\(budgetText)|\(stepsText)"
    }

    public static func propose(
        from parent: ComposeGraphSpec,
        context: GraphProposalContext,
        seenSignatures: inout Set<String>,
        rng: inout SplitMix64
    ) -> (proposals: [GraphMutationProposal], rejected: [GraphRejectedMutation]) {
        let ordered = prioritizedOperators(failureHints: context.failureHints, rng: &rng)
        var proposals: [GraphMutationProposal] = []
        var rejected: [GraphRejectedMutation] = []
        let attemptsLimit = max(context.count * 4, ordered.count * 2)
        var attempt = 0
        while proposals.count < context.count && attempt < attemptsLimit {
            let op = ordered[attempt % ordered.count]
            attempt += 1
            guard let proposal = apply(op, to: parent, spec: context.spec, rng: &rng) else { continue }
            if context.avoidedSignatures.contains(proposal.signature) {
                if seenSignatures.insert("avoided:\(proposal.signature)").inserted {
                    rejected.append(GraphRejectedMutation(
                        mutation: proposal.description,
                        signature: proposal.signature,
                        reasons: ["avoided previously failed variant"]
                    ))
                }
                continue
            }
            guard seenSignatures.insert(proposal.signature).inserted else { continue }
            let gate = validate(proposal.graph, name: context.graphName, in: context.spec)
            if gate.isValid {
                proposals.append(proposal)
            } else {
                rejected.append(GraphRejectedMutation(
                    mutation: proposal.description,
                    signature: proposal.signature,
                    reasons: gate.reasons
                ))
            }
        }
        return (proposals, rejected)
    }

    public static func apply(
        _ op: GraphMutationOperator,
        to graph: ComposeGraphSpec,
        spec: ComposeSpec,
        rng: inout SplitMix64
    ) -> GraphMutationProposal? {
        switch op {
        case .swapModel: mutateSwapModel(graph, spec: spec, rng: &rng)
        case .insertStep: mutateInsertStep(graph, spec: spec, rng: &rng)
        case .removeStep: mutateRemoveStep(graph, rng: &rng)
        case .rewireStep: mutateRewireStep(graph, rng: &rng)
        case .addRetry: mutateAddRetry(graph, rng: &rng)
        case .addFallback: mutateAddFallback(graph, spec: spec, rng: &rng)
        case .addWhenBranch: mutateAddWhenBranch(graph, rng: &rng)
        case .tuneTemperature: mutateTuneTemperature(graph, rng: &rng)
        case .tuneMaxTokens: mutateTuneMaxTokens(graph, rng: &rng)
        }
    }
}

private extension ComposeGraphMutator {
    static func stepSignature(_ step: GraphStepSpec) -> String {
        let needs = step.needs.sorted().joined(separator: ",")
        let cascade = step.cascade.joined(separator: ",")
        let whenText = step.when.map {
            "\($0.modality?.rawValue ?? "")|\($0.escalated.map(String.init) ?? "")|\($0.promptTokensOver.map(String.init) ?? "")|\($0.costLeft.map(String.init) ?? "")|\($0.decide.sorted(by: { $0.key < $1.key }).map { "\($0.key)=\($0.value)" }.joined(separator: ","))"
        } ?? ""
        let inputsText = step.inputs.keys.sorted().map { "\($0)=\(step.inputs[$0]?.asText ?? "")" }.joined(separator: "&")
        return [
            step.id,
            step.type.rawValue,
            needs,
            step.model ?? "",
            cascade,
            step.maxTokens.map(String.init) ?? "",
            step.temperature.map { String(format: "%.2f", $0) } ?? "",
            step.retry.map { String($0.max) } ?? "",
            step.onError.rawValue,
            whenText,
            step.tool ?? "",
            step.store ?? "",
            step.operation ?? "",
            step.graph ?? "",
            inputsText,
        ].joined(separator: ":")
    }

    static func prioritizedOperators(failureHints: [String], rng: inout SplitMix64) -> [GraphMutationOperator] {
        let joined = failureHints.joined(separator: " ").lowercased()
        var preferred: [GraphMutationOperator] = []
        if joined.contains("timeout") || joined.contains("failed") || joined.contains("rate") {
            preferred.append(contentsOf: [.addRetry, .addFallback])
        }
        if joined.contains("mismatch") || joined.contains("missing") || joined.contains("json") || joined.contains("empty") {
            preferred.append(contentsOf: [.swapModel, .insertStep, .tuneTemperature, .tuneMaxTokens])
        }
        var rest = GraphMutationOperator.allCases.filter { !preferred.contains($0) }
        for i in rest.indices.dropLast() {
            let j = i + Int(rng.next() % UInt64(rest.count - i))
            if i != j { rest.swapAt(i, j) }
        }
        return preferred + rest
    }
}
