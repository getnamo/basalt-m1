import Foundation

public enum InteractionMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case polySHAP = "poly_shap"
    case oddSHAP = "odd_shap"
    case proxySHAP = "proxy_shap"
}

public enum InteractionObjective: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case logitDiff = "logit_diff"
    case targetLogProb = "target_logprob"
    case sequenceLogProb = "sequence_logprob"
}

public struct InlineCoalitionGameSpec: Sendable, Equatable, Codable {
    public var featureCount: Int
    public var featureLabels: [String]?
    public var observations: [CoalitionObservation]

    public init(featureCount: Int, featureLabels: [String]? = nil, observations: [CoalitionObservation]) {
        self.featureCount = featureCount
        self.featureLabels = featureLabels
        self.observations = observations
    }

    public func validate() throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxFeatures).contains(featureCount) else {
            throw .invalidRequestStructure(details: "game.featureCount must be in 1...\(ExplainabilityLimits.maxFeatures)")
        }
        guard !observations.isEmpty, observations.count <= ExplainabilityLimits.maxObservations else {
            throw .invalidRequestStructure(details: "game.observations count must be in 1...\(ExplainabilityLimits.maxObservations)")
        }
        if let labels = featureLabels, labels.count != featureCount {
            throw .invalidRequestStructure(details: "game.featureLabels count (\(labels.count)) must match featureCount (\(featureCount))")
        }
        for obs in observations {
            guard obs.mask.featureCount == featureCount else {
                throw .invalidRequestStructure(details: "game observation mask featureCount mismatch")
            }
            guard obs.value.isFinite, obs.weight.isFinite, obs.weight >= 0.0 else {
                throw .invalidRequestStructure(details: "game observation contains non-finite value or negative weight")
            }
        }
    }
}

public struct InteractionExplainRequest: Sendable, Equatable, Codable {
    public var prompt: String?
    public var spans: [String]?
    public var baselineText: String?
    public var objective: InteractionObjective?
    public var targetToken: String?
    public var foilToken: String?
    public var targetTokenID: Int?
    public var foilTokenID: Int?
    public var completion: String?
    public var game: InlineCoalitionGameSpec?

    public var method: InteractionMethod = .polySHAP
    public var index: InteractionIndexKind = .faithSHAP
    public var order: Int = 2
    public var kernel: CoalitionKernel = .shapley
    public var budget: Int = 128
    public var seed: UInt64 = 42
    public var pairedSampling: Bool = true
    public var msrPolicy: MSRPolicy = .auto
    public var treeCount: Int = 32
    public var maxTreeDepth: Int = 6
    public var topK: Int = 32
    public var bipartiteLeft: [Int]?
    public var bipartiteRight: [Int]?
    public var includeMainEffects: Bool = true

    public init(prompt: String, method: InteractionMethod = .polySHAP, index: InteractionIndexKind = .faithSHAP, order: Int = 2) {
        self.prompt = prompt
        self.method = method
        self.index = index
        self.order = order
    }

    public init(spans: [String], method: InteractionMethod = .polySHAP, index: InteractionIndexKind = .faithSHAP, order: Int = 2) {
        self.spans = spans
        self.method = method
        self.index = index
        self.order = order
    }

    public init(game: InlineCoalitionGameSpec, method: InteractionMethod = .polySHAP, index: InteractionIndexKind = .faithSHAP, order: Int = 2) {
        self.game = game
        self.method = method
        self.index = index
        self.order = order
    }

    private enum CodingKeys: String, CodingKey {
        case prompt, spans, baselineText, objective
        case targetToken, foilToken, targetTokenID, foilTokenID, completion, game
        case method, index, order, kernel, budget, seed, pairedSampling
        case msrPolicy, treeCount, maxTreeDepth, topK
        case bipartiteLeft, bipartiteRight, includeMainEffects
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        prompt = try c.decodeIfPresent(String.self, forKey: .prompt)
        spans = try c.decodeIfPresent([String].self, forKey: .spans)
        baselineText = try c.decodeIfPresent(String.self, forKey: .baselineText)
        objective = try c.decodeIfPresent(InteractionObjective.self, forKey: .objective)
        targetToken = try c.decodeIfPresent(String.self, forKey: .targetToken)
        foilToken = try c.decodeIfPresent(String.self, forKey: .foilToken)
        targetTokenID = try c.decodeIfPresent(Int.self, forKey: .targetTokenID)
        foilTokenID = try c.decodeIfPresent(Int.self, forKey: .foilTokenID)
        completion = try c.decodeIfPresent(String.self, forKey: .completion)
        game = try c.decodeIfPresent(InlineCoalitionGameSpec.self, forKey: .game)
        method = try c.decodeIfPresent(InteractionMethod.self, forKey: .method) ?? .polySHAP
        index = try c.decodeIfPresent(InteractionIndexKind.self, forKey: .index) ?? (method == .oddSHAP ? .shapley : .faithSHAP)
        order = try c.decodeIfPresent(Int.self, forKey: .order) ?? (method == .oddSHAP ? 1 : 2)
        kernel = try c.decodeIfPresent(CoalitionKernel.self, forKey: .kernel) ?? (index == .banzhaf ? .banzhaf(p: 0.5) : .shapley)
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 128
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        pairedSampling = try c.decodeIfPresent(Bool.self, forKey: .pairedSampling) ?? true
        msrPolicy = try c.decodeIfPresent(MSRPolicy.self, forKey: .msrPolicy) ?? .auto
        treeCount = try c.decodeIfPresent(Int.self, forKey: .treeCount) ?? 32
        maxTreeDepth = try c.decodeIfPresent(Int.self, forKey: .maxTreeDepth) ?? 6
        topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 32
        bipartiteLeft = try c.decodeIfPresent([Int].self, forKey: .bipartiteLeft)
        bipartiteRight = try c.decodeIfPresent([Int].self, forKey: .bipartiteRight)
        includeMainEffects = try c.decodeIfPresent(Bool.self, forKey: .includeMainEffects) ?? true
    }

    public func resolvedSpans() -> [String] {
        if let spans, !spans.isEmpty { return spans }
        guard let prompt else { return [] }
        return prompt.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    public func resolvedObjective() -> InteractionObjective {
        if let objective { return objective }
        if completion != nil { return .sequenceLogProb }
        if foilToken != nil || foilTokenID != nil { return .logitDiff }
        return .targetLogProb
    }

    public func resolvedFrontier() -> InteractionFrontier {
        if let left = bipartiteLeft, let right = bipartiteRight {
            return .bipartite(left: left, right: right, includeMainEffects: includeMainEffects)
        }
        if method == .oddSHAP {
            return .odd(maxOrder: order)
        }
        return .full(order: order)
    }

    public func validate() throws(BasaltError) {
        try validateSourceMode()
        try validateAlgorithmOptions()
        try validateObjectiveAndTargets()
    }
}

extension InteractionExplainRequest {
    private func validateSourceMode() throws(BasaltError) {
        let hasTextMode = prompt != nil || spans != nil
        let hasGameMode = game != nil
        guard hasTextMode != hasGameMode else {
            throw .invalidRequestStructure(details: "explain_interactions requires exactly one of prompt/spans or game")
        }
        if let game {
            try game.validate()
            let maxBudget = ExplainabilityLimits.maxBudget
            guard (ExplainabilityLimits.minBudget ... maxBudget).contains(budget) else {
                throw .invalidRequestStructure(details: "budget must be in \(ExplainabilityLimits.minBudget)...\(maxBudget)")
            }
            _ = try resolvedFrontier().subsets(featureCount: game.featureCount)
            return
        }
        if let prompt {
            guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "prompt must be non-empty")
            }
            guard prompt.count <= ExplainabilityLimits.maxPromptCharacters else {
                throw .invalidRequestStructure(details: "prompt exceeds \(ExplainabilityLimits.maxPromptCharacters) characters")
            }
        }
        if let spans {
            guard !spans.isEmpty, spans.allSatisfy({ !$0.isEmpty }) else {
                throw .invalidRequestStructure(details: "spans must be non-empty strings")
            }
        }
        let segments = resolvedSpans()
        guard (1 ... ExplainabilityLimits.maxSpans).contains(segments.count) else {
            throw .invalidRequestStructure(details: "resolved span count (\(segments.count)) must be in 1...\(ExplainabilityLimits.maxSpans)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxModelBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "model budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxModelBudget)")
        }
        _ = try resolvedFrontier().subsets(featureCount: segments.count)
    }

    private func validateAlgorithmOptions() throws(BasaltError) {
        try kernel.validate()
        guard (1 ... ExplainabilityLimits.maxOrder).contains(order) else {
            throw .invalidRequestStructure(details: "order must be in 1...\(ExplainabilityLimits.maxOrder)")
        }
        guard (1 ... ExplainabilityLimits.maxTopK).contains(topK) else {
            throw .invalidRequestStructure(details: "topK must be in 1...\(ExplainabilityLimits.maxTopK)")
        }
        guard (1 ... ExplainabilityLimits.maxTreeCount).contains(treeCount) else {
            throw .invalidRequestStructure(details: "treeCount must be in 1...\(ExplainabilityLimits.maxTreeCount)")
        }
        guard (1 ... ExplainabilityLimits.maxTreeDepth).contains(maxTreeDepth) else {
            throw .invalidRequestStructure(details: "maxTreeDepth must be in 1...\(ExplainabilityLimits.maxTreeDepth)")
        }
        if (bipartiteLeft == nil) != (bipartiteRight == nil) {
            throw .invalidRequestStructure(details: "bipartiteLeft and bipartiteRight must both be specified together")
        }
        try validateMethodCompatibility()
    }

    private func validateMethodCompatibility() throws(BasaltError) {
        switch (kernel, index) {
        case (.banzhaf, .banzhaf):
            break
        case (.shapley, .shapley), (.shapley, .sii), (.shapley, .kSII), (.shapley, .faithSHAP):
            break
        default:
            throw .invalidRequestStructure(details: "kernel \(kernel) is incompatible with index \(index.rawValue)")
        }
        if method == .oddSHAP {
            guard order == 1 || order == 3 else {
                throw .invalidRequestStructure(details: "odd_shap requires odd order 1 or 3")
            }
            guard index == .shapley, kernel == .shapley else {
                throw .invalidRequestStructure(details: "odd_shap requires shapley kernel and shapley index")
            }
            guard pairedSampling else {
                throw .invalidRequestStructure(details: "odd_shap requires pairedSampling = true")
            }
            guard bipartiteLeft == nil, bipartiteRight == nil else {
                throw .invalidRequestStructure(details: "odd_shap does not support bipartite frontiers")
            }
        }
    }

    private func validateTokenSpec(text: String?, id: Int?, label: String) throws(BasaltError) {
        if text != nil, id != nil {
            throw .invalidRequestStructure(details: "specify either \(label)Token or \(label)TokenID, not both")
        }
        if let text, text.isEmpty {
            throw .invalidRequestStructure(details: "\(label)Token must be non-empty")
        }
        if let id, id < 0 {
            throw .invalidRequestStructure(details: "\(label)TokenID must be non-negative")
        }
    }

    private func validateObjectiveAndTargets() throws(BasaltError) {
        try validateTokenSpec(text: targetToken, id: targetTokenID, label: "target")
        try validateTokenSpec(text: foilToken, id: foilTokenID, label: "foil")
        if let targetToken, let foilToken, targetToken == foilToken {
            throw .invalidRequestStructure(details: "targetToken and foilToken must be distinct")
        }
        if let targetTokenID, let foilTokenID, targetTokenID == foilTokenID {
            throw .invalidRequestStructure(details: "targetTokenID and foilTokenID must be distinct")
        }
        guard game == nil else { return }
        try validateResolvedObjective()
    }

    private func validateResolvedObjective() throws(BasaltError) {
        let hasTarget = targetToken != nil || targetTokenID != nil
        let hasFoil = foilToken != nil || foilTokenID != nil
        switch resolvedObjective() {
        case .logitDiff:
            guard hasTarget, hasFoil else {
                throw .invalidRequestStructure(details: "logit_diff objective requires both target and foil token/ID")
            }
            guard completion == nil else {
                throw .invalidRequestStructure(details: "logit_diff objective cannot be combined with completion")
            }
        case .sequenceLogProb:
            guard let completion, !completion.isEmpty else {
                throw .invalidRequestStructure(details: "sequence_logprob objective requires non-empty completion")
            }
            guard !hasTarget, !hasFoil else {
                throw .invalidRequestStructure(details: "sequence_logprob objective cannot be combined with target or foil tokens")
            }
        case .targetLogProb:
            guard !hasFoil, completion == nil else {
                throw .invalidRequestStructure(details: "target_logprob objective cannot be combined with foil token or completion")
            }
        }
    }
}

public struct InteractionExplainReport: Sendable, Equatable, Codable {
    public var method: InteractionMethod
    public var index: InteractionIndexKind
    public var featureCount: Int
    public var featureLabels: [String]
    public var baselineValue: Double
    public var grandCoalitionValue: Double
    public var efficiencyError: Double
    public var evaluationsUsed: Int
    public var isExact: Bool
    public var conditionNumberEstimate: Double?
    public var ridgeApplied: Double
    public var msrReport: MSRReport?
    public var topInteractions: [InteractionEntry]
    public var allInteractions: [InteractionEntry]

    public init(
        method: InteractionMethod,
        featureLabels: [String],
        explanation: InteractionExplanation,
        topK: Int = 32
    ) {
        self.method = method
        self.index = explanation.index
        self.featureCount = explanation.featureCount
        self.featureLabels = featureLabels
        self.baselineValue = explanation.baselineValue
        self.grandCoalitionValue = explanation.grandCoalitionValue
        self.efficiencyError = explanation.efficiencyError
        self.evaluationsUsed = explanation.evaluationsUsed
        self.isExact = explanation.isExact
        self.conditionNumberEstimate = explanation.conditionNumberEstimate
        self.ridgeApplied = explanation.ridgeApplied
        self.msrReport = explanation.msrReport
        let labeled = explanation.entries.map { entry in
            let text = entry.subset.indices.map { idx in
                idx < featureLabels.count ? featureLabels[idx] : "f\(idx)"
            }.joined(separator: " & ")
            return InteractionEntry(subset: entry.subset, value: entry.value, label: entry.label ?? text)
        }
        let labeledExplanation = InteractionExplanation(
            featureCount: explanation.featureCount,
            baselineValue: explanation.baselineValue,
            grandCoalitionValue: explanation.grandCoalitionValue,
            index: explanation.index,
            maxOrder: explanation.maxOrder,
            entries: labeled
        )
        self.allInteractions = labeled
        self.topInteractions = labeledExplanation.rankedInteractions(limit: topK)
    }
}
