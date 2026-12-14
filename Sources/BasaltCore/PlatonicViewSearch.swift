import Foundation

public enum PlatonicViewStrategyKind: String, Sendable, Codable, Equatable, CaseIterable {
    case structural
    case causal
    case counterfactual
    case multiScale = "multi-scale"

    public var defaultInstruction: String {
        switch self {
        case .structural:
            "Rewrite the passage by decomposing its entities, spatial or relational structure, and invariant properties into concise declarative statements."
        case .causal:
            "Describe the passage in terms of preconditions, underlying mechanisms, state transitions, and observable outcomes."
        case .counterfactual:
            "Restate the passage by contrasting what remains invariant with what would change under a concrete counterfactual perturbation."
        case .multiScale:
            "Summarize the passage across two scales: first fine-grained concrete facts, then the high-level abstract principle."
        }
    }
}

public struct PlatonicViewStrategy: Sendable, Codable, Equatable {
    public var id: String
    public var kind: PlatonicViewStrategyKind?
    public var instruction: String
    public var temperature: Double
    public var maxTokens: Int

    public init(
        id: String,
        kind: PlatonicViewStrategyKind? = nil,
        instruction: String,
        temperature: Double = 0.3,
        maxTokens: Int = 96
    ) {
        self.id = id
        self.kind = kind
        self.instruction = instruction
        self.temperature = temperature
        self.maxTokens = maxTokens
    }

    public static func preset(
        _ kind: PlatonicViewStrategyKind,
        temperature: Double = 0.3,
        maxTokens: Int = 96
    ) -> PlatonicViewStrategy {
        PlatonicViewStrategy(
            id: kind.rawValue,
            kind: kind,
            instruction: kind.defaultInstruction,
            temperature: temperature,
            maxTokens: maxTokens
        )
    }

    public static var defaultStrategies: [PlatonicViewStrategy] {
        PlatonicViewStrategyKind.allCases.map { preset($0) }
    }

    public static func parseList(
        _ spec: String,
        temperature: Double = 0.3,
        maxTokens: Int = 96
    ) throws(BasaltError) -> [PlatonicViewStrategy] {
        let tokens = spec.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !tokens.isEmpty else {
            throw .invalidRequestStructure(details: "pvs: strategies list must not be empty")
        }
        var strategies: [PlatonicViewStrategy] = []
        var seen: Set<String> = []
        for token in tokens {
            let normalized = token.lowercased().replacingOccurrences(of: "_", with: "-")
            guard let kind = PlatonicViewStrategyKind(rawValue: normalized) else {
                let valid = PlatonicViewStrategyKind.allCases.map(\.rawValue).joined(separator: ", ")
                throw .invalidRequestStructure(details: "pvs: unknown strategy '\(token)'; expected one of: \(valid)")
            }
            if seen.insert(kind.rawValue).inserted {
                strategies.append(preset(kind, temperature: temperature, maxTokens: maxTokens))
            }
        }
        return strategies
    }

    public func renderPrompt(for text: String) -> String {
        "\(instruction)\n\nPassage:\n\(text)\n\nView:"
    }

    public func validate(prefix: String = "pvs") throws(BasaltError) {
        let trimmedId = id.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedInstruction = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedId.isEmpty, !trimmedInstruction.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): strategy id and instruction must be non-empty")
        }
        guard temperature.isFinite, (0.0 ... 2.0).contains(temperature) else {
            throw .invalidRequestStructure(details: "\(prefix): strategy temperature must be in [0, 2]")
        }
        guard (4 ... 2048).contains(maxTokens) else {
            throw .invalidRequestStructure(details: "\(prefix): strategy maxTokens must be in 4...2048")
        }
    }
}

public struct PlatonicViewRecipe: Sendable, Codable, Equatable {
    public var id: String
    public var strategies: [PlatonicViewStrategy]
    public var includeOriginal: Bool
    public var samplesPerStrategy: Int

    public init(
        id: String,
        strategies: [PlatonicViewStrategy],
        includeOriginal: Bool = true,
        samplesPerStrategy: Int = 1
    ) {
        self.id = id
        self.strategies = strategies
        self.includeOriginal = includeOriginal
        self.samplesPerStrategy = samplesPerStrategy
    }

    public var viewsPerScene: Int {
        (includeOriginal ? 1 : 0) + strategies.count * samplesPerStrategy
    }

    public func validate(prefix: String = "pvs") throws(BasaltError) {
        guard !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): recipe id must be non-empty")
        }
        guard !strategies.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): recipe '\(id)' must include at least one strategy")
        }
        guard (1 ... 8).contains(samplesPerStrategy) else {
            throw .invalidRequestStructure(details: "\(prefix): samplesPerStrategy must be in 1...8")
        }
        for strategy in strategies {
            try strategy.validate(prefix: prefix)
        }
        guard viewsPerScene >= 2 else {
            throw .invalidRequestStructure(details: "\(prefix): recipe '\(id)' produces \(viewsPerScene) view(s) per scene; at least 2 are required")
        }
    }

    public static func defaultRecipes(
        from strategies: [PlatonicViewStrategy],
        samplesPerStrategy: Int = 1,
        includeOriginal: Bool = true
    ) -> [PlatonicViewRecipe] {
        let minSamples = includeOriginal ? max(1, samplesPerStrategy) : max(2, samplesPerStrategy)
        var recipes = strategies.map {
            PlatonicViewRecipe(
                id: $0.id,
                strategies: [$0],
                includeOriginal: includeOriginal,
                samplesPerStrategy: minSamples
            )
        }
        if strategies.count >= 2 {
            recipes.append(
                PlatonicViewRecipe(
                    id: "ensemble",
                    strategies: strategies,
                    includeOriginal: includeOriginal,
                    samplesPerStrategy: max(1, samplesPerStrategy)
                )
            )
        }
        return recipes
    }
}

public struct PlatonicViewSearchWeights: Sendable, Codable, Equatable {
    public var invarianceWeight: Double = 1.0
    public var eppsPulleyWeight: Double = 0.25
    public var effectiveRankWeight: Double = 1.0
    public var probeCosineWeight: Double = 1.5
    public var probeRecallWeight: Double = 1.0

    public init() {}
}

public struct PlatonicViewSearchRequest: Sendable, Codable, Equatable {
    public var corpusPath: String
    public var outputPath: String?
    public var strategies: [PlatonicViewStrategy] = PlatonicViewStrategy.defaultStrategies
    public var validationScenes: Int = 16
    public var maxCorpusScenes: Int = 256
    public var maxSeqLen: Int = 64
    public var includeOriginal: Bool = true
    public var samplesPerStrategy: Int = 1
    public var sliceCount: Int = 256
    public var seed: UInt64 = 42
    public var isCausal: Bool = false
    public var probeAnchorsPath: String?
    public var probeTextsPath: String?
    public var weights = PlatonicViewSearchWeights()

    public init(corpusPath: String, outputPath: String? = nil) {
        self.corpusPath = corpusPath
        self.outputPath = outputPath
    }
}

public struct PlatonicViewCandidateScore: Sendable, Codable, Equatable {
    public var recipeId: String
    public var strategyIds: [String]
    public var sceneCount: Int
    public var viewsPerScene: Int
    public var invarianceLoss: Double
    public var sigRegLoss: Double
    public var effectiveRank: Double
    public var eppsPulley: Double
    public var normalizedEffectiveRank: Double
    public var probeMeanCosine: Double?
    public var probeRecallAt1: Double?
    public var collapsed: Bool
    public var compositeScore: Double
}

public struct PlatonicViewSearchReport: Sendable, Codable, Equatable {
    public var winningRecipeId: String
    public var winningStrategyIds: [String]
    public var sceneCount: Int
    public var viewsPerScene: Int
    public var outputPath: String?
    public var candidates: [PlatonicViewCandidateScore]

    public init(
        winningRecipeId: String,
        winningStrategyIds: [String],
        sceneCount: Int,
        viewsPerScene: Int,
        outputPath: String?,
        candidates: [PlatonicViewCandidateScore]
    ) {
        self.winningRecipeId = winningRecipeId
        self.winningStrategyIds = winningStrategyIds
        self.sceneCount = sceneCount
        self.viewsPerScene = viewsPerScene
        self.outputPath = outputPath
        self.candidates = candidates
    }
}

public struct PlatonicViewProxyMetrics: Sendable, Codable, Equatable {
    public var sceneCount: Int
    public var dimensions: Int
    public var invarianceLoss: Double
    public var sigRegLoss: Double
    public var effectiveRank: Double
    public var eppsPulley: Double
    public var probeMeanCosine: Double?
    public var probeRecallAt1: Double?

    public init(
        sceneCount: Int,
        dimensions: Int,
        invarianceLoss: Double,
        sigRegLoss: Double,
        effectiveRank: Double,
        eppsPulley: Double
    ) {
        self.sceneCount = sceneCount
        self.dimensions = dimensions
        self.invarianceLoss = invarianceLoss
        self.sigRegLoss = sigRegLoss
        self.effectiveRank = effectiveRank
        self.eppsPulley = eppsPulley
    }
}

public enum PlatonicViewSearchCore {
    public static func validate(_ request: PlatonicViewSearchRequest) throws(BasaltError) {
        guard !request.corpusPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "pvs: corpusPath must not be empty")
        }
        guard !request.strategies.isEmpty else {
            throw .invalidRequestStructure(details: "pvs: at least one strategy is required")
        }
        guard (1 ... 512).contains(request.validationScenes) else {
            throw .invalidRequestStructure(details: "pvs: validationScenes must be in 1...512")
        }
        guard (1 ... 50_000).contains(request.maxCorpusScenes) else {
            throw .invalidRequestStructure(details: "pvs: maxCorpusScenes must be in 1...50000")
        }
        guard (4 ... 512).contains(request.maxSeqLen) else {
            throw .invalidRequestStructure(details: "pvs: maxSeqLen must be in 4...512")
        }
        guard (1 ... 8).contains(request.samplesPerStrategy) else {
            throw .invalidRequestStructure(details: "pvs: samplesPerStrategy must be in 1...8")
        }
        guard (16 ... 4096).contains(request.sliceCount) else {
            throw .invalidRequestStructure(details: "pvs: sliceCount must be in 16...4096")
        }
        let hasProbeAnchors = !(request.probeAnchorsPath ?? "").isEmpty
        let hasProbeTexts = !(request.probeTextsPath ?? "").isEmpty
        guard hasProbeAnchors == hasProbeTexts else {
            throw .invalidRequestStructure(details: "pvs: probeAnchorsPath and probeTextsPath must be provided together")
        }
        for strategy in request.strategies {
            try strategy.validate(prefix: "pvs")
        }
    }

    public static func scoreCandidate(
        recipe: PlatonicViewRecipe,
        metrics: PlatonicViewProxyMetrics,
        weights: PlatonicViewSearchWeights = PlatonicViewSearchWeights()
    ) -> PlatonicViewCandidateScore {
        let totalRows = max(1, metrics.sceneCount * max(1, recipe.viewsPerScene))
        let maxRank = Double(max(1, min(totalRows, max(1, metrics.dimensions))))
        let finiteMetrics = metrics.invarianceLoss.isFinite && metrics.sigRegLoss.isFinite
            && metrics.effectiveRank.isFinite && metrics.eppsPulley.isFinite
        let collapsed = !finiteMetrics || metrics.effectiveRank <= 1.001
        let normalizedRank = finiteMetrics ? min(1.0, max(0.0, metrics.effectiveRank / maxRank)) : 0.0
        let composite: Double
        if collapsed {
            composite = -1_000_000.0
        } else {
            var score = weights.effectiveRankWeight * normalizedRank
            score -= weights.invarianceWeight * max(0.0, metrics.invarianceLoss)
            score -= weights.eppsPulleyWeight * log1p(max(0.0, metrics.eppsPulley))
            if let probeMeanCosine = metrics.probeMeanCosine, probeMeanCosine.isFinite {
                score += weights.probeCosineWeight * probeMeanCosine
            }
            if let probeRecallAt1 = metrics.probeRecallAt1, probeRecallAt1.isFinite {
                score += weights.probeRecallWeight * probeRecallAt1
            }
            composite = score
        }
        return PlatonicViewCandidateScore(
            recipeId: recipe.id,
            strategyIds: recipe.strategies.map(\.id),
            sceneCount: metrics.sceneCount,
            viewsPerScene: recipe.viewsPerScene,
            invarianceLoss: finiteMetrics ? metrics.invarianceLoss : 1_000_000.0,
            sigRegLoss: finiteMetrics ? metrics.sigRegLoss : 1_000_000.0,
            effectiveRank: finiteMetrics ? metrics.effectiveRank : 0.0,
            eppsPulley: finiteMetrics ? metrics.eppsPulley : 1_000_000.0,
            normalizedEffectiveRank: normalizedRank,
            probeMeanCosine: metrics.probeMeanCosine,
            probeRecallAt1: metrics.probeRecallAt1,
            collapsed: collapsed,
            compositeScore: composite
        )
    }

    public static func selectWinner(_ candidates: [PlatonicViewCandidateScore]) -> PlatonicViewCandidateScore? {
        candidates.max { lhs, rhs in
            if lhs.collapsed != rhs.collapsed {
                return lhs.collapsed && !rhs.collapsed
            }
            if lhs.compositeScore != rhs.compositeScore {
                return lhs.compositeScore < rhs.compositeScore
            }
            return lhs.recipeId > rhs.recipeId
        }
    }

    public static func parseCorpus(_ raw: String, pathExtension: String = "txt") throws(BasaltError) -> [String] {
        let lines = raw.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !lines.isEmpty else {
            throw .invalidRequestStructure(details: "pvs: corpus input is empty")
        }
        let ext = pathExtension.lowercased()
        let decoded: [String]
        if ext == "jsonl" {
            decoded = try parseJSONLCorpus(lines)
        } else {
            decoded = lines
        }
        guard !decoded.isEmpty else {
            throw .invalidRequestStructure(details: "pvs: corpus contains no non-empty passages")
        }
        return decoded
    }

    public static func encodeGoodViewJSONL(_ scenes: [[String]]) throws(BasaltError) -> String {
        guard !scenes.isEmpty else {
            throw .invalidRequestStructure(details: "pvs: cannot encode empty scene list")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var encodedLines: [String] = []
        encodedLines.reserveCapacity(scenes.count)
        for (index, views) in scenes.enumerated() {
            let cleaned = views.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            guard cleaned.count >= 2 else {
                throw .invalidRequestStructure(details: "pvs: scene \(index) produced \(cleaned.count) valid view(s); at least 2 are required")
            }
            do {
                let data = try encoder.encode(ViewsLine(views: cleaned))
                encodedLines.append(String(decoding: data, as: UTF8.self))
            } catch {
                throw .invalidRequestStructure(details: "pvs: failed to encode scene \(index): \(error.localizedDescription)")
            }
        }
        return encodedLines.joined(separator: "\n") + "\n"
    }

    private struct ViewsLine: Codable {
        let views: [String]
    }

    private struct CorpusRecord: Decodable {
        let title: String?
        let text: String?
        let passage: String?
        let views: [String]?
    }

    private static func parseJSONLCorpus(_ lines: [String]) throws(BasaltError) -> [String] {
        let decoder = JSONDecoder()
        var out: [String] = []
        out.reserveCapacity(lines.count)
        for (index, line) in lines.enumerated() {
            let data = Data(line.utf8)
            if let text = try? decoder.decode(String.self, from: data) {
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { out.append(trimmed) }
                continue
            }
            if let record = try? decoder.decode(CorpusRecord.self, from: data) {
                let merged = [record.title, record.text ?? record.passage ?? record.views?.first]
                    .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                    .joined(separator: ". ")
                if !merged.isEmpty { out.append(merged) }
                continue
            }
            throw .invalidRequestStructure(details: "pvs: JSONL corpus line \(index + 1) must be a string or object with text/passage/views")
        }
        return out
    }
}
