import Foundation

public enum AmortizedSHAPMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case fastSHAP = "fastshap"
    case kernelSHAPIQ = "kernelshap-iq"
    case instaSHAP = "instashap"
    case tnSHAP = "tn-shap"
    case metagame = "metagame"

    public init?(flexible raw: String) {
        switch raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines) {
        case "fastshap", "fast_shap":
            self = .fastSHAP
        case "kernelshap-iq", "kernelshap_iq", "kernelshapiq":
            self = .kernelSHAPIQ
        case "instashap", "insta_shap":
            self = .instaSHAP
        case "tn-shap", "tn_shap", "tnshap":
            self = .tnSHAP
        case "metagame", "meta_game", "meta-game":
            self = .metagame
        default:
            return nil
        }
    }
}

public struct GAMFidelityDiagnostic: Sendable, Equatable, Codable {
    public var r2: Double
    public var shapleyWeightedR2: Double
    public var rmse: Double
    public var normalizedResidual: Double
    public var threshold: Double
    public var recommendedEscalation: String?

    public var additiveLeakageDetected: Bool { r2 < threshold }

    public init(
        r2: Double,
        shapleyWeightedR2: Double,
        rmse: Double,
        normalizedResidual: Double,
        threshold: Double,
        recommendedEscalation: String?
    ) {
        self.r2 = r2
        self.shapleyWeightedR2 = shapleyWeightedR2
        self.rmse = rmse
        self.normalizedResidual = normalizedResidual
        self.threshold = threshold
        self.recommendedEscalation = recommendedEscalation
    }
}

public struct DirectedMetaInteraction: Sendable, Equatable, Codable {
    public var source: Int
    public var target: Int
    public var value: Double
    public var label: String?

    public init(source: Int, target: Int, value: Double, label: String? = nil) {
        self.source = source
        self.target = target
        self.value = value
        self.label = label
    }
}

public struct MetagameSummary: Sendable, Equatable, Codable {
    public var directedMatrix: [[Double]]
    public var firstOrderValues: [Double]
    public var maxHierarchicalEfficiencyError: Double
    public var totalEfficiencyError: Double
    public var topDirectedInteractions: [DirectedMetaInteraction]
    public var comparisons: [ExplainerPairComparison]

    public init(
        directedMatrix: [[Double]],
        firstOrderValues: [Double],
        maxHierarchicalEfficiencyError: Double,
        totalEfficiencyError: Double,
        topDirectedInteractions: [DirectedMetaInteraction],
        comparisons: [ExplainerPairComparison]
    ) {
        self.directedMatrix = directedMatrix
        self.firstOrderValues = firstOrderValues
        self.maxHierarchicalEfficiencyError = maxHierarchicalEfficiencyError
        self.totalEfficiencyError = totalEfficiencyError
        self.topDirectedInteractions = topDirectedInteractions
        self.comparisons = comparisons
    }
}

public struct AmortizedExplainRequest: Sendable, Equatable, Codable {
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

    public var method: AmortizedSHAPMethod = .fastSHAP
    public var index: InteractionIndexKind = .faithSHAP
    public var order: Int = 2
    public var budget: Int = 128
    public var seed: UInt64 = 42
    public var epochs: Int = 160
    public var learningRate: Double = 0.05
    public var tensorRank: Int = 4
    public var gamR2Threshold: Double = 0.90
    public var topK: Int = 32

    public init(prompt: String, method: AmortizedSHAPMethod = .fastSHAP) {
        self.prompt = prompt
        self.method = method
    }

    public init(spans: [String], method: AmortizedSHAPMethod = .fastSHAP) {
        self.spans = spans
        self.method = method
    }

    public init(game: InlineCoalitionGameSpec, method: AmortizedSHAPMethod = .fastSHAP) {
        self.game = game
        self.method = method
    }

    private enum CodingKeys: String, CodingKey {
        case prompt, spans, baselineText, objective
        case targetToken, foilToken, targetTokenID, foilTokenID, completion, game
        case method, index, order, budget, seed, epochs, learningRate, tensorRank, gamR2Threshold, topK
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
        if let rawMethod = try c.decodeIfPresent(String.self, forKey: .method) {
            guard let parsed = AmortizedSHAPMethod(flexible: rawMethod) else {
                throw DecodingError.dataCorruptedError(forKey: .method, in: c, debugDescription: "invalid amortized SHAP method '\(rawMethod)'")
            }
            method = parsed
        }
        index = try c.decodeIfPresent(InteractionIndexKind.self, forKey: .index) ?? (method == .kernelSHAPIQ ? .kSII : .shapley)
        order = try c.decodeIfPresent(Int.self, forKey: .order) ?? 2
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 128
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        epochs = try c.decodeIfPresent(Int.self, forKey: .epochs) ?? 160
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? 0.05
        tensorRank = try c.decodeIfPresent(Int.self, forKey: .tensorRank) ?? 4
        gamR2Threshold = try c.decodeIfPresent(Double.self, forKey: .gamR2Threshold) ?? 0.90
        topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 32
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

    public func validate() throws(BasaltError) {
        try validateSourceMode()
        try validateOptions()
    }
}

extension AmortizedExplainRequest {
    private func validateSourceMode() throws(BasaltError) {
        let hasText = prompt != nil || spans != nil
        let hasGame = game != nil
        guard hasText != hasGame else {
            throw .invalidRequestStructure(details: "amortized explain requires exactly one of prompt/spans or game")
        }
        if let game {
            try game.validate()
            guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget).contains(budget) else {
                throw .invalidRequestStructure(details: "budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxBudget)")
            }
            return
        }
        if let prompt {
            guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  prompt.count <= ExplainabilityLimits.maxPromptCharacters else {
                throw .invalidRequestStructure(details: "prompt must be non-empty and <= \(ExplainabilityLimits.maxPromptCharacters) characters")
            }
        }
        if let spans {
            guard !spans.isEmpty, spans.allSatisfy({ !$0.isEmpty }) else {
                throw .invalidRequestStructure(details: "spans must be non-empty strings")
            }
        }
        let segments = resolvedSpans()
        guard (1 ... ExplainabilityLimits.maxSpans).contains(segments.count) else {
            throw .invalidRequestStructure(details: "resolved span count must be in 1...\(ExplainabilityLimits.maxSpans)")
        }
        guard (ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxModelBudget).contains(budget) else {
            throw .invalidRequestStructure(details: "model budget must be in \(ExplainabilityLimits.minBudget)...\(ExplainabilityLimits.maxModelBudget)")
        }
    }

    private func validateOptions() throws(BasaltError) {
        guard (1 ... ExplainabilityLimits.maxOrder).contains(order) else {
            throw .invalidRequestStructure(details: "order must be in 1...\(ExplainabilityLimits.maxOrder)")
        }
        guard (1 ... ExplainabilityLimits.maxTopK).contains(topK) else {
            throw .invalidRequestStructure(details: "topK must be in 1...\(ExplainabilityLimits.maxTopK)")
        }
        guard (1 ... 5_000).contains(epochs) else {
            throw .invalidRequestStructure(details: "epochs must be in 1...5000")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 10.0 else {
            throw .invalidRequestStructure(details: "learningRate must be finite and in (0, 10]")
        }
        guard (1 ... 64).contains(tensorRank) else {
            throw .invalidRequestStructure(details: "tensorRank must be in 1...64")
        }
        guard gamR2Threshold.isFinite, gamR2Threshold >= 0.0, gamR2Threshold <= 1.0 else {
            throw .invalidRequestStructure(details: "gamR2Threshold must be in [0, 1]")
        }
    }
}

public struct AmortizedExplainReport: Sendable, Equatable, Codable {
    public var method: AmortizedSHAPMethod
    public var index: InteractionIndexKind
    public var featureCount: Int
    public var featureLabels: [String]
    public var baselineValue: Double
    public var grandCoalitionValue: Double
    public var efficiencyError: Double
    public var evaluationsUsed: Int
    public var isExact: Bool
    public var trainingLossHistory: [Double]
    public var gamDiagnostic: GAMFidelityDiagnostic?
    public var metagame: MetagameSummary?
    public var topInteractions: [InteractionEntry]
    public var allInteractions: [InteractionEntry]

    public init(
        method: AmortizedSHAPMethod,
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
        self.trainingLossHistory = []
        self.gamDiagnostic = nil
        self.metagame = nil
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

    public func withDiagnostics(
        trainingLossHistory: [Double] = [],
        gamDiagnostic: GAMFidelityDiagnostic? = nil,
        metagame: MetagameSummary? = nil
    ) -> AmortizedExplainReport {
        var copy = self
        copy.trainingLossHistory = trainingLossHistory
        copy.gamDiagnostic = gamDiagnostic
        copy.metagame = metagame
        return copy
    }
}

public protocol AmortizedSHAPModelLab: ModelLab {
    func explainAmortized(_ request: AmortizedExplainRequest) async throws(BasaltError) -> AmortizedExplainReport
}

private struct CPTensorCoalitionGame1197: SyncCoalitionGame {
    let surrogate: CPTensorSurrogate1197
    var featureCount: Int { surrogate.featureCount }

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        surrogate.evaluate(coalition)
    }
}

public enum AmortizedSHAP1197Core: Sendable {
    public static func explainInline(_ request: AmortizedExplainRequest) throws(BasaltError) -> AmortizedExplainReport {
        try request.validate()
        guard let spec = request.game else {
            throw .invalidRequestStructure(details: "explainInline requires request.game")
        }
        let labels = spec.featureLabels ?? (0 ..< spec.featureCount).map { "f\($0)" }
        if isCompletePowerSet(spec.observations, featureCount: spec.featureCount) {
            let game = try TabularCoalitionGame(featureCount: spec.featureCount, observations: spec.observations)
            return try explainGame(game, labels: labels, request: request)
        }
        return try solveObservations(spec.observations, featureCount: spec.featureCount, labels: labels, request: request, isExact: false)
    }

    public static func explainGame(
        _ game: some SyncCoalitionGame,
        labels: [String]? = nil,
        request: AmortizedExplainRequest
    ) throws(BasaltError) -> AmortizedExplainReport {
        try request.validate()
        let resolvedLabels = labels ?? (0 ..< game.featureCount).map { "f\($0)" }
        let trainCfg = AmortizedTrainingConfig(
            budget: request.budget, epochs: request.epochs, learningRate: request.learningRate,
            gamR2Threshold: request.gamR2Threshold, seed: request.seed
        )
        switch request.method {
        case .fastSHAP:
            let res = try FastSHAP1197Solver.explain(game: game, config: trainCfg)
            return AmortizedExplainReport(
                method: .fastSHAP, featureLabels: resolvedLabels, explanation: res.explanation, topK: request.topK
            ).withDiagnostics(trainingLossHistory: res.lossHistory)
        case .kernelSHAPIQ:
            let cfg = KernelSHAPIQConfig(
                maxOrder: request.order, index: request.index == .banzhaf ? .kSII : request.index,
                budget: request.budget, paired: true, seed: request.seed
            )
            let exp = try KernelSHAPIQ1197Solver.explain(game: game, config: cfg)
            return AmortizedExplainReport(method: .kernelSHAPIQ, featureLabels: resolvedLabels, explanation: exp, topK: request.topK)
        case .instaSHAP:
            let res = try InstaSHAP1197Solver.explain(game: game, config: trainCfg)
            return AmortizedExplainReport(
                method: .instaSHAP, featureLabels: resolvedLabels, explanation: res.explanation, topK: request.topK
            ).withDiagnostics(trainingLossHistory: res.lossHistory, gamDiagnostic: res.gamDiagnostic)
        case .tnSHAP:
            let tnCfg = TNSHAPConfig1197(
                rank: request.tensorRank, budget: request.budget,
                epochs: min(80, request.epochs), order: request.order, seed: request.seed
            )
            let exp = try TNSHAP1197Solver.explain(game: game, config: tnCfg)
            return AmortizedExplainReport(method: .tnSHAP, featureLabels: resolvedLabels, explanation: exp, topK: request.topK)
        case .metagame:
            return try explainMetagame(game: game, labels: resolvedLabels, request: request)
        }
    }

    public static func solveObservations(
        _ observations: [CoalitionObservation],
        featureCount d: Int,
        labels: [String],
        request: AmortizedExplainRequest,
        isExact: Bool
    ) throws(BasaltError) -> AmortizedExplainReport {
        let trainCfg = AmortizedTrainingConfig(
            budget: request.budget, epochs: request.epochs, learningRate: request.learningRate,
            gamR2Threshold: request.gamR2Threshold, seed: request.seed
        )
        switch request.method {
        case .fastSHAP:
            let res = try FastSHAP1197Solver.solve(featureCount: d, observations: observations, config: trainCfg, isExact: isExact)
            return AmortizedExplainReport(
                method: .fastSHAP, featureLabels: labels, explanation: res.explanation, topK: request.topK
            ).withDiagnostics(trainingLossHistory: res.lossHistory)
        case .kernelSHAPIQ:
            let cfg = KernelSHAPIQConfig(
                maxOrder: request.order, index: request.index == .banzhaf ? .kSII : request.index,
                budget: request.budget, paired: true, seed: request.seed
            )
            let exp = try KernelSHAPIQ1197Solver.solve(featureCount: d, observations: observations, config: cfg, isExact: isExact)
            return AmortizedExplainReport(method: .kernelSHAPIQ, featureLabels: labels, explanation: exp, topK: request.topK)
        case .instaSHAP:
            let res = try InstaSHAP1197Solver.solve(featureCount: d, observations: observations, config: trainCfg, isExact: isExact)
            return AmortizedExplainReport(
                method: .instaSHAP, featureLabels: labels, explanation: res.explanation, topK: request.topK
            ).withDiagnostics(trainingLossHistory: res.lossHistory, gamDiagnostic: res.gamDiagnostic)
        case .tnSHAP:
            let tnCfg = TNSHAPConfig1197(
                rank: request.tensorRank, budget: request.budget,
                epochs: min(80, request.epochs), order: request.order, seed: request.seed
            )
            let exp = try TNSHAP1197Solver.solve(
                featureCount: d, observations: observations, config: tnCfg, isExact: isExact
            )
            return AmortizedExplainReport(method: .tnSHAP, featureLabels: labels, explanation: exp, topK: request.topK)
        case .metagame:
            if isCompletePowerSet(observations, featureCount: d) {
                let game = try TabularCoalitionGame(featureCount: d, observations: observations)
                return try explainMetagame(game: game, labels: labels, request: request)
            }
            let surrogate = try CPTensorALS1197.fit(
                featureCount: d, observations: observations, rank: request.tensorRank,
                epochs: min(80, request.epochs), seed: request.seed
            )
            let game = CPTensorCoalitionGame1197(surrogate: surrogate)
            return try explainMetagame(game: game, labels: labels, request: request)
        }
    }

    private static func explainMetagame(
        game: some SyncCoalitionGame,
        labels: [String],
        request: AmortizedExplainRequest
    ) throws(BasaltError) -> AmortizedExplainReport {
        let d = game.featureCount
        let baseExplainer = ShapleyClosureExplainer1197(game: game, budget: max(32, request.budget / 2), seed: request.seed)
        var summary = try Metagame1197Solver.decompose(
            explainer: baseExplainer, budget: request.budget, seed: request.seed, featureLabels: labels
        )
        let trainCfg = AmortizedTrainingConfig(
            budget: request.budget, epochs: request.epochs, learningRate: request.learningRate,
            gamR2Threshold: request.gamR2Threshold, seed: request.seed
        )
        let fast = try FastSHAP1197Solver.explain(game: game, config: trainCfg)
        let insta = try InstaSHAP1197Solver.explain(game: game, config: trainCfg)
        let tn = try TNSHAP1197Solver.explain(game: game, config: TNSHAPConfig1197(
            rank: request.tensorRank, budget: request.budget, epochs: min(80, request.epochs), order: 1, seed: request.seed
        ))
        summary.comparisons = try buildMetagameComparisons(
            summary: summary, fast: fast.explanation, insta: insta.explanation, tn: tn, topK: min(d, request.topK)
        )
        let entries = (0 ..< d).map { i in
            InteractionEntry(subset: InteractionSubset(validatedSortedUnique: [i]), value: summary.firstOrderValues[i])
        }
        let exp = InteractionExplanation(
            featureCount: d, baselineValue: fast.explanation.baselineValue,
            grandCoalitionValue: fast.explanation.grandCoalitionValue,
            index: .shapley, maxOrder: 2, entries: entries
        ).withDiagnostics(
            efficiencyError: summary.maxHierarchicalEfficiencyError,
            evaluationsUsed: fast.explanation.evaluationsUsed, isExact: fast.explanation.isExact
        )
        return AmortizedExplainReport(
            method: .metagame, featureLabels: labels, explanation: exp, topK: request.topK
        ).withDiagnostics(gamDiagnostic: insta.gamDiagnostic, metagame: summary)
    }

    private static func buildMetagameComparisons(
        summary: MetagameSummary,
        fast: InteractionExplanation,
        insta: InteractionExplanation,
        tn: InteractionExplanation,
        topK: Int
    ) throws(BasaltError) -> [ExplainerPairComparison] {
        let vectors = [
            NamedAttributionVector1197(
                name: "metagame-shapley", values: summary.firstOrderValues,
                baselineValue: fast.baselineValue, grandCoalitionValue: fast.grandCoalitionValue
            ),
            NamedAttributionVector1197(
                name: "fastshap", values: fast.entries.map(\.value),
                baselineValue: fast.baselineValue, grandCoalitionValue: fast.grandCoalitionValue
            ),
            NamedAttributionVector1197(
                name: "instashap", values: insta.entries.map(\.value),
                baselineValue: insta.baselineValue, grandCoalitionValue: insta.grandCoalitionValue
            ),
            NamedAttributionVector1197(
                name: "tn-shap", values: tn.entries.map(\.value),
                baselineValue: tn.baselineValue, grandCoalitionValue: tn.grandCoalitionValue
            ),
        ]
        return try MetagameComparison1197Core.compareAll(vectors, topK: topK)
    }

    private static func isCompletePowerSet(_ observations: [CoalitionObservation], featureCount: Int) -> Bool {
        guard featureCount <= ExplainabilityLimits.exactEnumerationMaxFeatures else { return false }
        let expected = 1 << featureCount
        guard observations.count >= expected else { return false }
        var seen: Set<CoalitionMask> = []
        seen.reserveCapacity(expected)
        for obs in observations { seen.insert(obs.mask) }
        return seen.count == expected
    }
}
