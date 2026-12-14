import BasaltEnvs
import Testing

@Suite("Every task environment honours one contract for observations, masks and steps")
struct EnvContractTests {
    struct Playout: Equatable {
        var actions: [Int] = []
        var turnChanges = 0
        var outcome = EnvOutcome.ongoing
    }

    static func playout<Environment: TaskEnvironment>(_ start: Environment, seed: UInt64, limit: Int) throws -> Playout {
        var environment = start
        var rng = EnvRNG(seed: seed)
        var playout = Playout()
        let spec = Environment.spec
        while playout.actions.count < limit, let action = environment.legalMask.randomAction(using: &rng) {
            let tokens = environment.observation
            try #require(tokens.count == spec.observationLength)
            try #require(tokens.allSatisfy { Int($0) < spec.vocabSize })
            try #require(action < spec.actionCount)
            let result = try environment.step(action)
            playout.actions.append(action)
            playout.turnChanges += result.sideToMoveChanged ? 1 : 0
            playout.outcome = result.outcome
            try #require(result.outcome == environment.outcome)
        }
        return playout
    }

    static func rejectsEveryMaskedAction<Environment: TaskEnvironment>(_ environment: Environment) -> Bool {
        let mask = environment.legalMask
        for action in -1 ... Environment.spec.actionCount where !mask.contains(action) {
            var copy = environment
            guard (try? copy.step(action)) == nil else { return false }
        }
        return true
    }

    @Test("Specs give the action count, observation length, vocabulary and player count of each environment")
    func specsDescribeEachEnvironment() {
        #expect(RubikCube.spec.actionCount == 18)
        #expect(RubikCube.spec.maskWords == 1)
        #expect(!RubikCube.spec.isTwoPlayer)
        #expect(RubikCube2x2.spec.actionCount == 9)
        #expect(RubikCube2x2.spec.observationLength == 24)
        #expect(RubikCube4x4.spec.actionCount == 36)
        #expect(RubikCube4x4.spec.observationLength == 96)
        #expect(RubikCube5x5.spec.actionCount == 36)
        #expect(RubikCube5x5.spec.observationLength == 150)
        #expect(Checkers.spec.actionCount == 128)
        #expect(Checkers.spec.maskWords == 2)
        #expect(Checkers.spec.isTwoPlayer)
        #expect(Draughts100.spec.actionCount == 570)
        #expect(Draughts100.spec.maskWords == 9)
        #expect(Draughts100.spec.observationLength == 53)
        #expect(Draughts100.spec.vocabSize == 67)
        #expect(Draughts100.spec.isTwoPlayer)
        #expect(Chess.spec.actionCount == 4672)
        #expect(Chess.spec.maskWords == ActionMask.wordCount)
        #expect(Chess.spec.observationLength == 71)
        #expect(Checkers.spec.observationLength == 35)
        let custom = EnvSpec(
            actionCount: 2, observationLength: 3, vocabSize: 4,
            goalLength: 4, goalVocabSize: 2, isTwoPlayer: false)
        #expect(custom.maskWords == 1)
    }

    @Test("Goals are at least four tokens long and stay inside the goal vocabulary")
    func goalsAreTokenSequences() {
        for solverToMove in [true, false] {
            let goals = [
                (RubikCube2x2().goalTokens(solverToMove: solverToMove), RubikCube2x2.spec),
                (RubikCube().goalTokens(solverToMove: solverToMove), RubikCube.spec),
                (RubikCube4x4().goalTokens(solverToMove: solverToMove), RubikCube4x4.spec),
                (RubikCube5x5().goalTokens(solverToMove: solverToMove), RubikCube5x5.spec),
                (Checkers().goalTokens(solverToMove: solverToMove), Checkers.spec),
                (Draughts100().goalTokens(solverToMove: solverToMove), Draughts100.spec),
                (Chess().goalTokens(solverToMove: solverToMove), Chess.spec),
            ]
            for (tokens, spec) in goals {
                #expect(tokens.count == spec.goalLength)
                #expect(tokens.count >= 4)
                #expect(tokens.allSatisfy { Int($0) < spec.goalVocabSize })
            }
        }
        #expect(Chess().goalTokens(solverToMove: true) != Chess().goalTokens(solverToMove: false))
    }

    @Test("A random playout only ever takes masked-in actions and reports the outcome the state holds", arguments: [1, 2, 3] as [UInt64])
    func playoutsStayLegal(seed: UInt64) throws {
        var cubeRng = EnvRNG(seed: seed)
        let scrambled2 = RubikCube2x2.scramble(depth: 8, using: &cubeRng).cube
        #expect(try Self.playout(scrambled2, seed: seed, limit: 30).actions.count == 30)
        let scrambled = RubikCube.scramble(depth: 10, using: &cubeRng).cube
        #expect(try Self.playout(scrambled, seed: seed, limit: 60).actions.count == 60)
        let scrambled4 = RubikCube4x4.scramble(depth: 10, using: &cubeRng).cube
        #expect(try Self.playout(scrambled4, seed: seed, limit: 40).actions.count == 40)
        let scrambled5 = RubikCube5x5.scramble(depth: 10, using: &cubeRng).cube
        #expect(try Self.playout(scrambled5, seed: seed, limit: 40).actions.count == 40)
        let checkers = try Self.playout(Checkers(), seed: seed, limit: 600)
        #expect(checkers.outcome != .ongoing)
        #expect(checkers.turnChanges < checkers.actions.count)
        let draughts = try Self.playout(Draughts100(), seed: seed, limit: 1200)
        #expect(draughts.outcome != .ongoing)
        let chess = try Self.playout(Chess(), seed: seed, limit: 1200)
        #expect(chess.outcome != .ongoing)
        #expect(chess.turnChanges == chess.actions.count)
    }

    @Test("The same seed replays the same trajectory and a different seed does not", arguments: [7, 11] as [UInt64])
    func seedsAreDeterministic(seed: UInt64) throws {
        #expect(try Self.playout(Chess(), seed: seed, limit: 80) == Self.playout(Chess(), seed: seed, limit: 80))
        #expect(try Self.playout(Checkers(), seed: seed, limit: 80) == Self.playout(Checkers(), seed: seed, limit: 80))
        #expect(try Self.playout(Draughts100(), seed: seed, limit: 80) == Self.playout(Draughts100(), seed: seed, limit: 80))
        #expect(try Self.playout(Chess(), seed: seed, limit: 80) != Self.playout(Chess(), seed: seed + 1, limit: 80))
    }

    @Test("Stepping an action outside the mask is refused in every environment")
    func maskedActionsAreRefused() throws {
        var rng = EnvRNG(seed: 5)
        #expect(Self.rejectsEveryMaskedAction(RubikCube2x2()))
        #expect(Self.rejectsEveryMaskedAction(RubikCube()))
        #expect(Self.rejectsEveryMaskedAction(RubikCube.scramble(depth: 3, using: &rng).cube))
        #expect(Self.rejectsEveryMaskedAction(RubikCube4x4()))
        #expect(Self.rejectsEveryMaskedAction(RubikCube5x5()))
        var checkers = Checkers()
        var draughts = Draughts100()
        var chess = Chess()
        for _ in 0 ..< 12 {
            #expect(Self.rejectsEveryMaskedAction(checkers))
            #expect(Self.rejectsEveryMaskedAction(draughts))
            #expect(Self.rejectsEveryMaskedAction(chess))
            _ = try checkers.step(try #require(checkers.legalMask.randomAction(using: &rng)))
            _ = try draughts.step(try #require(draughts.legalMask.randomAction(using: &rng)))
            _ = try chess.step(try #require(chess.legalMask.randomAction(using: &rng)))
        }
        #expect(throws: EnvError.illegalAction(570)) { try draughts.step(570) }
        #expect(throws: EnvError.illegalAction(4672)) { try chess.step(4672) }
    }

    @Test("A finished game has an empty mask and refuses further steps")
    func finishedGamesRefuseSteps() throws {
        var solvedCube = RubikCube()
        #expect(solvedCube.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try solvedCube.step(0) }
        var lostCheckers = Checkers(ownMen: 1, ownKings: 0, opponentMen: 0x210, opponentKings: 0)
        #expect(lostCheckers.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try lostCheckers.step(0) }
        var lostDraughts = try Draughts100(pdn: "B:W11,17:B6")
        #expect(lostDraughts.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try lostDraughts.step(0) }
        var mated = try Chess(fen: "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        let result = try mated.step(mated.action(uci: "f7g7"))
        #expect(result.outcome == .sideToMoveLost)
        #expect(mated.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try mated.step(0) }
        var rng = EnvRNG(seed: 1)
        var cubeBatch = EnvBatch([RubikCube(), RubikCube.scramble(depth: 3, using: &rng).cube])
        var cubeMasks: [UInt64] = []
        var cubeResults: [StepResult] = []
        cubeBatch.writeMasks(into: &cubeMasks)
        #expect(cubeMasks[0] == 0)
        #expect(cubeMasks[1].nonzeroBitCount == 18)
        try cubeBatch.step([0, 0], results: &cubeResults)
        #expect(cubeResults[0] == StepResult(outcome: .solved, sideToMoveChanged: false))
    }

    @Test("A batch writes observations and bit masks side by side and steps every environment")
    func batchStepsEveryEnvironment() throws {
        var batch = EnvBatch([Checkers(), Checkers(), Checkers()])
        var tokens: [UInt8] = []
        var masks: [UInt64] = []
        var results: [StepResult] = []
        batch.writeObservations(into: &tokens)
        batch.writeMasks(into: &masks)
        #expect(tokens.count == 3 * Checkers.spec.observationLength)
        #expect(masks.count == 3 * Checkers.spec.maskWords)
        #expect(masks[0].nonzeroBitCount + masks[1].nonzeroBitCount == 7)
        let action = try #require(Checkers().legalMask.action(atRank: 0))
        try batch.step([action, action, action], results: &results)
        #expect(results == Array(repeating: StepResult(outcome: .ongoing, sideToMoveChanged: true), count: 3))
        #expect(throws: EnvError.self) { try batch.step([action], results: &results) }
        let lost = Checkers(ownMen: 1, ownKings: 0, opponentMen: 0x210, opponentKings: 0)
        #expect(lost.outcome == .sideToMoveLost)
        batch.replace(at: 0, with: lost)
        let next = try #require(batch.environments[1].legalMask.action(atRank: 0))
        try batch.step([0, next, next], results: &results)
        #expect(results[0] == StepResult(outcome: .sideToMoveLost, sideToMoveChanged: false))
        #expect(results[1].sideToMoveChanged)
        #expect(batch.environments[0].observation == lost.observation)
        batch.replace(at: 1, with: Checkers())
        #expect(batch.environments[1].observation == Checkers().observation)
    }
}

extension EnvContractTests {
    @Test("Board tokens and each kind of meta token use separate id ranges, so one embedding table can serve them all")
    func tokenRangesDoNotOverlap() throws {
        var checkers = Checkers()
        var draughts100 = Draughts100()
        var chess = Chess()
        var rng = EnvRNG(seed: 21)
        for _ in 0 ..< 60 {
            let draughts = checkers.observation
            #expect(draughts[0 ..< 32].allSatisfy { $0 <= 4 })
            #expect((5 ... 37).contains(draughts[32]))
            #expect((38 ... 46).contains(draughts[33]))
            #expect((47 ... 49).contains(draughts[34]))
            let d100 = draughts100.observation
            #expect(d100[0 ..< 50].allSatisfy { $0 <= 6 })
            #expect((7 ... 57).contains(d100[50]))
            #expect((58 ... 63).contains(d100[51]))
            #expect((64 ... 66).contains(d100[52]))
            let board = chess.observation
            #expect(board[0 ..< 64].allSatisfy { $0 <= 12 })
            #expect(board[64 ..< 68].allSatisfy { $0 == 13 || $0 == 14 })
            #expect((15 ... 23).contains(board[68]))
            #expect((24 ... 33).contains(board[69]))
            #expect((34 ... 36).contains(board[70]))
            guard let first = checkers.legalMask.randomAction(using: &rng),
                let second = chess.legalMask.randomAction(using: &rng)
            else { break }
            _ = try checkers.step(first)
            if let third = draughts100.legalMask.randomAction(using: &rng) {
                _ = try draughts100.step(third)
            }
            _ = try chess.step(second)
        }
    }
}

@Suite("Resource budget and action mask primitives honour bounds and ordering")
struct EnvPrimitiveTests {
    @Test("A resource budget accepts charges up to its limits and refuses the one that would exceed them")
    func budgetRefusesOverspend() {
        var budget = ResourceBudget(maxSteps: 2, maxFlops: 100)
        let charges = [
            budget.charge(steps: 1, flops: 60), budget.charge(flops: 41),
            budget.charge(steps: 1, flops: 40), budget.charge(steps: 1),
            budget.charge(steps: -1), budget.charge(flops: -1), budget.charge(steps: .max),
        ]
        #expect(charges == [true, false, true, false, false, false, false])
        #expect(budget.steps == 2)
        #expect(budget.flops == 100)
        let clamped = ResourceBudget(maxSteps: -5, maxFlops: -10)
        #expect(clamped.maxSteps == 0)
        #expect(clamped.maxFlops == 0)
    }

    @Test("An action mask counts, ranks and iterates its bits in ascending order")
    func maskEnumeratesItsBits() {
        var mask = ActionMask()
        for action in [4671, 0, 64, 130, -1, ActionMask.capacity] { mask.insert(action) }
        var seen: [Int] = []
        mask.forEach { seen.append($0) }
        #expect(seen == [0, 64, 130, 4671])
        #expect(mask.count == 4)
        #expect(mask.action(atRank: 2) == 130)
        #expect(mask.action(atRank: 4) == nil)
        #expect(mask.action(atRank: -1) == nil)
        #expect(ActionMask(first: -1) == ActionMask())
        #expect(!mask.contains(-1))
        #expect(!mask.contains(ActionMask.capacity))
        var rng = EnvRNG(seed: 1)
        #expect(ActionMask().randomAction(using: &rng) == nil)
    }

    @Test("DatasetSplit gives deterministic non-overlapping 80/10/10 partitions and throughput runs")
    func datasetSplitAndEnvThroughput() {
        var counts: [DatasetSplit: Int] = [.train: 0, .validation: 0, .test: 0]
        var rng = EnvRNG(seed: 777)
        for index in 0 ..< 2000 {
            let id = "puzzle_\(index)"
            let split = DatasetSplit.assign(identifier: id)
            #expect(split == DatasetSplit.assign(identifier: id))
            counts[split, default: 0] += 1
            let cube = RubikCube.scramble(depth: (index % 7) + 1, using: &rng).cube
            #expect(DatasetSplit.assign(cubeKey: cube.key) == DatasetSplit.assign(cubeKey: cube.key))
        }
        #expect((counts[.train, default: 0]) > 1450)
        #expect((counts[.validation, default: 0]) > 140)
        #expect((counts[.test, default: 0]) > 140)
        let speed = EnvBatch.measureTransitionsPerSecond(initial: RubikCube(), batchSize: 16, rounds: 5)
        #expect(speed.transitions == 80 && speed.transitionsPerSecond > 0)
    }
}
