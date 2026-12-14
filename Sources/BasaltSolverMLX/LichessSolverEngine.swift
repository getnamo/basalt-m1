import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public actor LichessSolverMoveSelector: LichessMoveSelector {
    private let actor: SolverLatentActor
    private let depthConfig: DepthRegulatorConfig
    private let modelId: String
    private let maxDepthBinCap: Int
    private var lastVariantIs960: Bool?

    public init(
        actor: SolverLatentActor,
        depthConfig: DepthRegulatorConfig = DepthRegulatorConfig(),
        modelId: String = "goodmai/basalt-ts-v3-solver",
        maxDepthBinCap: Int = 3
    ) {
        self.actor = actor
        self.depthConfig = depthConfig
        self.modelId = modelId
        self.maxDepthBinCap = max(0, min(5, maxDepthBinCap))
    }

    public static func resolveCheckpointDirectory(modelSpec: String) async throws -> URL {
        let expanded = (modelSpec as NSString).expandingTildeInPath
        let localURL = URL(fileURLWithPath: expanded)
        if FileManager.default.fileExists(atPath: localURL.appending(path: "config.json").path) {
            return localURL
        }
        return try await SolverCheckpointLoader.downloadCheckpoint(repoId: modelSpec)
    }

    public static func load(
        modelSpec: String = "goodmai/basalt-ts-v3-solver",
        maxDepthBinCap: Int = 3
    ) async throws -> LichessSolverMoveSelector {
        let dir = try await resolveCheckpointDirectory(modelSpec: modelSpec)
        let (actor, _, depthCfg) = try SolverCheckpointLoader.loadActor(from: dir)
        return LichessSolverMoveSelector(
            actor: actor,
            depthConfig: depthCfg,
            modelId: modelSpec,
            maxDepthBinCap: maxDepthBinCap
        )
    }

    public func releaseResources() async {
        await actor.releaseResources()
    }

    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let start = ContinuousClock.now
        let pos = request.position
        guard !pos.legalMask.isEmpty else {
            throw LichessBotError.invalidPosition("No legal moves in position \(pos.fen)")
        }
        let env = UnifiedBoardEnv(chess: pos)
        if lastVariantIs960 != pos.isChess960 {
            await actor.resetGoal(goalTokens: env.goalTokens(solverToMove: true))
            lastVariantIs960 = pos.isChess960
        }
        let (budget, allocation) = makeBudgetAndAllocation(request: request)
        let pre = ChessPreSearch.preSearch(position: pos, depth: 2, qSearchDepth: 4)
        let picked = try await resolveChoice(
            pos: pos, env: env, pre: pre, budget: budget, allocation: allocation, start: start)
        guard let uci = LichessPositionReconstructor.legalUCI(position: pos, chessAction: picked.action)
            ?? LichessPositionReconstructor.legalUCI(position: pos, chessAction: pre.bestAction)
            ?? pos.legalMovesUCI.first?.uci
        else {
            throw LichessBotError.invalidPosition("Unable to map legal UCI move for \(pos.fen)")
        }
        return LichessMoveChoice(
            uci: uci,
            elapsedMs: elapsedMilliseconds(since: start),
            searchScoreCp: picked.scoreCp,
            depthBin: picked.depthBin,
            usedPreSearchOverride: picked.override
        )
    }

    private func makeBudgetAndAllocation(
        request: LichessMoveRequest
    ) -> (budget: SolverResourceBudget, allocation: RapidMoveAllocation) {
        let cap = min(maxDepthBinCap, 3)
        var budget = SolverResourceBudget(
            maxSteps: 1,
            totalFlops: 500_000,
            flopsBase: 10,
            flopsPerSim: 10,
            maxDepthBin: cap
        )
        let allocation = LichessClockBridge.allocateMove(
            state: request.state,
            clockConfig: request.clockConfig,
            botIsWhite: request.botIsWhite,
            ply: request.ply,
            budget: budget
        )
        budget.maxDepthBin = allocation.hardMilliseconds < 350 ? 0 : min(cap, allocation.maxDepthBin)
        return (budget, allocation)
    }

    private func resolveChoice(
        pos: Chess,
        env: UnifiedBoardEnv,
        pre: ChessPreSearchResult,
        budget initialBudget: SolverResourceBudget,
        allocation: RapidMoveAllocation,
        start: ContinuousClock.Instant
    ) async throws -> (action: Int, scoreCp: Float, depthBin: Int, override: Bool) {
        guard abs(pre.searchScoreCentipawns) < 19_000, allocation.hardMilliseconds >= 150 else {
            return (pre.bestAction, pre.searchScoreCentipawns, 0, false)
        }
        var budget = initialBudget
        var opts = SearchStepOptions(temperature: 0, moveDeadline: allocation.deadline(from: start))
        opts.searchAlgorithm = .auto
        let summary = try await actor.searchMove(
            state: env,
            motivation: MotivationOutput.neutral,
            depthConfig: depthConfig,
            budget: &budget,
            options: opts
        )
        guard let mapped = LichessPositionReconstructor.canonicalToChessAction(
            position: pos,
            canonicalAction: summary.chosenAction
        ) else {
            return (pre.bestAction, pre.searchScoreCentipawns, summary.depthBin, false)
        }
        let check = ChessPreSearch.verifyPUCTChoice(
            position: pos,
            candidateAction: mapped,
            blunderThresholdCp: 150.0,
            preSearchDepth: 2,
            qSearchDepth: 4
        )
        if check.isTacticalBlunder {
            return (check.recommendedAction, check.bestScoreCp, summary.depthBin, true)
        }
        return (mapped, check.candidateScoreCp, summary.depthBin, false)
    }

    private func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Double {
        let elapsed = start.duration(to: .now)
        return Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1_000_000_000_000_000.0
    }
}
