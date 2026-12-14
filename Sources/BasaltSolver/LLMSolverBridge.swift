import BasaltEnvs
import Foundation

public enum SolverBridgeError: Error, Sendable, Equatable {
    case invalidSpecification(String)
    case noLegalMoves
}

public struct PromptGameSpec: Sendable, Codable, Equatable {
    public let gameId: String
    public let rows: Int
    public let cols: Int
    public var isCube3D: Bool
    public let actionCount: Int
    public var isTwoPlayer: Bool
    public var adapterRank: Int
    public var gumbelSimulations: Int
    public var rulesSummary: String
    public var winCondition: String

    enum CodingKeys: String, CodingKey {
        case rows, cols
        case gameId = "game_id"
        case isCube3D = "is_cube_3d"
        case actionCount = "action_count"
        case isTwoPlayer = "is_two_player"
        case adapterRank = "adapter_rank"
        case gumbelSimulations = "gumbel_simulations"
        case rulesSummary = "rules_summary"
        case winCondition = "win_condition"
    }

    public init(
        gameId: String,
        rows: Int,
        cols: Int,
        actionCount: Int,
        isTwoPlayer: Bool = true,
        isCube3D: Bool = false
    ) {
        self.gameId = gameId
        self.rows = max(1, rows)
        self.cols = max(1, cols)
        self.isCube3D = isCube3D
        self.actionCount = max(1, min(UnifiedSolverToken.actionCount, actionCount))
        self.isTwoPlayer = isTwoPlayer
        self.adapterRank = 8
        self.gumbelSimulations = 16
        self.rulesSummary = ""
        self.winCondition = ""
    }

    public func clamped() -> PromptGameSpec {
        var copy = self
        copy.adapterRank = max(8, min(16, adapterRank))
        copy.gumbelSimulations = max(16, min(32, gumbelSimulations))
        return copy
    }

    public static func parse(fromLLMOutput text: String) throws(SolverBridgeError) -> PromptGameSpec {
        guard let start = text.firstIndex(of: "{"), let end = text.lastIndex(of: "}"), start <= end else {
            throw .invalidSpecification("missing JSON object in LLM prompt game specification")
        }
        let slice = String(text[start ... end])
        guard let data = slice.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(PromptGameSpec.self, from: data)
        else {
            throw .invalidSpecification("failed to decode PromptGameSpec JSON")
        }
        return decoded.clamped()
    }
}

public struct GameActionSpaceMapping: Sendable, Codable, Equatable {
    public let localActionCount: Int
    public let unifiedActionOffset: Int

    public init(localActionCount: Int, unifiedActionOffset: Int = 0) {
        let clampedCount = max(1, min(UnifiedSolverToken.actionCount, localActionCount))
        let maxOffset = max(0, UnifiedSolverToken.actionCount - clampedCount)
        self.localActionCount = clampedCount
        self.unifiedActionOffset = max(0, min(maxOffset, unifiedActionOffset))
    }

    public func toUnified(_ localAction: Int) -> Int? {
        guard localAction >= 0, localAction < localActionCount else { return nil }
        return unifiedActionOffset + localAction
    }

    public func toLocal(_ unifiedAction: Int) -> Int? {
        let local = unifiedAction - unifiedActionOffset
        guard local >= 0, local < localActionCount else { return nil }
        return local
    }

    public func unifiedActionMask(legalLocalActions: [Int]) -> ActionMask {
        var mask = ActionMask()
        for local in legalLocalActions {
            if let unified = toUnified(local) { mask.insert(unified) }
        }
        return mask
    }
}

public struct CompiledPromptGame: Sendable, Equatable {
    public let spec: PromptGameSpec
    public let descriptor: ExternalEnvDescriptor
    public let mapping: GameActionSpaceMapping
    public let gumbelConfig: GumbelMuZeroConfig

    public var adapterRank: Int { spec.adapterRank }
}

public struct LLMSolverTurnInput: Sendable {
    public let legalLocalActions: [Int]
    public let actionLabels: [Int: String]
    public let actionLogits: [Int: Float]
    public let actionValues: [Int: Float]
    public let rootValue: Float

    public init(
        legalLocalActions: [Int],
        actionLabels: [Int: String] = [:],
        actionLogits: [Int: Float] = [:],
        actionValues: [Int: Float] = [:],
        rootValue: Float = 0
    ) {
        self.legalLocalActions = legalLocalActions
        self.actionLabels = actionLabels
        self.actionLogits = actionLogits
        self.actionValues = actionValues
        self.rootValue = rootValue
    }
}

public struct LLMSolverMoveCandidate: Sendable, Codable, Equatable {
    public let localAction: Int
    public let label: String
    public let improvedProbability: Float
    public let completedQ: Float

    enum CodingKeys: String, CodingKey {
        case label
        case localAction = "local_action"
        case improvedProbability = "improved_probability"
        case completedQ = "completed_q"
    }
}

public struct LLMSolverTurnResponse: Sendable, Codable, Equatable {
    public let gameId: String
    public let chosenLocalAction: Int
    public let chosenLabel: String
    public let rootValue: Float
    public let gumbelSimulations: Int
    public let topCandidates: [LLMSolverMoveCandidate]

    enum CodingKeys: String, CodingKey {
        case gameId = "game_id"
        case chosenLocalAction = "chosen_local_action"
        case chosenLabel = "chosen_label"
        case rootValue = "root_value"
        case gumbelSimulations = "gumbel_simulations"
        case topCandidates = "top_candidates"
    }
}

public enum LLMSolverBridge {
    public static func compile(_ spec: PromptGameSpec, actionOffset: Int = 0) -> CompiledPromptGame {
        let clampedSpec = spec.clamped()
        let envSpec = EnvSpec(
            actionCount: UnifiedSolverToken.actionCount,
            observationLength: UnifiedSolverToken.observationLength,
            vocabSize: UnifiedSolverToken.vocabSize,
            goalLength: UnifiedSolverToken.goalLength,
            goalVocabSize: UnifiedSolverToken.goalVocabSize,
            isTwoPlayer: clampedSpec.isTwoPlayer)
        let descriptor = ExternalEnvDescriptor.ludax(gameId: clampedSpec.gameId, spec: envSpec)
        let mapping = GameActionSpaceMapping(localActionCount: clampedSpec.actionCount, unifiedActionOffset: actionOffset)
        let gumbel = GumbelMuZeroConfig(
            maxConsideredActions: min(16, clampedSpec.actionCount),
            numSimulations: clampedSpec.gumbelSimulations)
        return CompiledPromptGame(spec: clampedSpec, descriptor: descriptor, mapping: mapping, gumbelConfig: gumbel)
    }

    public static func solveTurn(
        compiled: CompiledPromptGame,
        input: LLMSolverTurnInput,
        using rng: inout some RandomNumberGenerator
    ) throws(SolverBridgeError) -> LLMSolverTurnResponse {
        guard !input.legalLocalActions.isEmpty else { throw .noLegalMoves }
        let items = input.legalLocalActions.map { local in (local, input.actionLogits[local] ?? 0) }
        let priors = GumbelMuZero.softmax(items)
        var stats = input.legalLocalActions.map { local in
            GumbelActionStats(
                action: local,
                logit: input.actionLogits[local] ?? 0,
                prior: priors[local] ?? 0,
                gumbel: GumbelMuZero.sampleGumbel(using: &rng),
                visits: 1,
                qValue: input.actionValues[local] ?? input.rootValue)
        }
        let considered = GumbelMuZero.rankedConsideredActions(
            stats: stats,
            considered: min(compiled.gumbelConfig.maxConsideredActions, stats.count),
            gumbelScale: compiled.gumbelConfig.gumbelScale)
        let selected = GumbelMuZero.bestGumbelScoreAction(
            rootValue: input.rootValue, candidates: considered, allStats: stats, config: compiled.gumbelConfig)
            ?? input.legalLocalActions[0]
        let completed = GumbelMuZero.completedQValues(rootValue: input.rootValue, stats: stats)
        let improved = GumbelMuZero.improvedPolicy(rootValue: input.rootValue, stats: stats, config: compiled.gumbelConfig)
        stats.sort { (improved[$0.action] ?? 0) > (improved[$1.action] ?? 0) }
        let top = stats.prefix(5).map { entry in
            LLMSolverMoveCandidate(
                localAction: entry.action,
                label: input.actionLabels[entry.action] ?? "action_\(entry.action)",
                improvedProbability: improved[entry.action] ?? 0,
                completedQ: completed[entry.action] ?? 0)
        }
        return LLMSolverTurnResponse(
            gameId: compiled.spec.gameId,
            chosenLocalAction: selected,
            chosenLabel: input.actionLabels[selected] ?? "action_\(selected)",
            rootValue: input.rootValue,
            gumbelSimulations: compiled.gumbelConfig.numSimulations,
            topCandidates: top)
    }
}
