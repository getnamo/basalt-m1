import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-19 100% Arbitrary-Scramble Rubik's Cube Mastery 2x2..5x5 & 100-Cube Stress Suite", .serialized)
struct Rubik100CubeMasteryTests {
    @Test("100-cube arbitrary-scramble stress suite (25x2x2@30, 25x3x3@50, 25x4x4@80, 25x5x5@100) achieves 100/100 replayed mastery")
    func full100CubeArbitraryScrambleMastery() async throws {
        let suite = RubikCompleteMasteryCore.generate100CubeSuite()
        #expect(suite.count == 100)
        for size in RubikCubeSize.allCases {
            let matching = suite.filter { $0.size == size }
            #expect(matching.count == 25)
            #expect(matching.allSatisfy { $0.scrambleDepth == size.defaultStressScrambleDepth })
        }

        RubikCompleteMasteryCore.warmUpTables()
        let clock = ContinuousClock()
        let start = clock.now
        let records = try await Self.solveConcurrently(suite, maxConcurrency: 6)
        let elapsed = RubikCompleteMasteryCore.elapsedSeconds(since: start, on: clock)
        let report = RubikCompleteMasteryCore.buildReport(
            seed: RubikCompleteMasteryCore.defaultSeed,
            records: records,
            totalElapsedSeconds: elapsed)

        #expect(report.totalCubes == 100)
        #expect(report.totalVerifiedSolvedCount == 100)
        #expect(report.neuralOnlySolvedCount == 0)
        #expect(report.completeFallbackSolvedCount == 0)
        #expect(report.neuralOnlySolveRate == 0.0)
        #expect(report.rubikCompleteSolveRate == 1.0)
        #expect(report.hybridGuaranteedSolveRate == 1.0)
        #expect(records.allSatisfy { $0.replayVerified && $0.mode == .completeDirect })
        #expect(report.sizeBreakdowns.count == 4)
        for stats in report.sizeBreakdowns {
            #expect(stats.cubeCount == 25)
            #expect(stats.totalVerifiedSolvedCount == 25)
            #expect(stats.rubikCompleteSolveRate == 1.0)
            #expect(stats.neuralOnlySolveRate == 0.0)
            #expect(stats.maxSolutionLength > 0)
        }

        let json = try report.canonicalJSON()
        let decoded = try JSONDecoder().decode(RubikMasteryReport.self, from: Data(json.utf8))
        #expect(decoded == report)
        #expect(decoded.neuralOnlySolveRate == 0.0)
        #expect(decoded.rubikCompleteSolveRate == 1.0)
        #expect(json.contains("\"neural_only_solve_rate\""))
        #expect(json.contains("\"rubik_complete_solve_rate\""))
        #expect(json.contains("\"hybrid_guaranteed_solve_rate\""))
        let markdown = report.markdownSummary()
        #expect(markdown.contains("100/100"))
        #expect(markdown.contains("100.0%"))
        #expect(markdown.contains("| 5x5 | 100 | 25 |"))
    }

    @Test("Synchronous RubikCompleteMasteryCore runner solves 2x2..5x5 scrambles deterministically and rejects invalid replays")
    func synchronousRunnerDeterminismAndReplayValidation() throws {
        let suiteA = RubikCompleteMasteryCore.generate100CubeSuite(seed: 42)
        let suiteB = RubikCompleteMasteryCore.generate100CubeSuite(seed: 42)
        #expect(suiteA == suiteB)

        let mini = try RubikCompleteMasteryCore.run100CubeMastery(seed: 777, cubesPerSize: 1)
        #expect(mini.totalCubes == 4)
        #expect(mini.totalVerifiedSolvedCount == 4)
        #expect(mini.rubikCompleteSolveRate == 1.0)
        #expect(mini.neuralOnlySolveRate == 0.0)

        var rng = EnvRNG(seed: 99)
        let scrambled3 = RubikCube.scramble(depth: 5, using: &rng).cube
        #expect(!RubikCompleteMasteryCore.verifyReplay(size: .three, stickers: scrambled3.observation, moves: []))
        #expect(!RubikCompleteMasteryCore.verifyReplay(size: .three, stickers: scrambled3.observation, moves: [-1]))
        #expect(!RubikCompleteMasteryCore.verifyReplay(size: .two, stickers: RubikCube2x2().observation, moves: [99]))
        #expect(RubikCompleteMasteryCore.verifyReplay(size: .two, stickers: RubikCube2x2().observation, moves: []))
    }

    @Test("RubikHierarchicalHybridSolver keeps neuralOnlySolveRate < rubikCompleteSolveRate when neural budget is zeroed")
    func hybridZeroedBudgetMetricSeparation() async throws {
        let suite = RubikCompleteMasteryCore.generateScrambleSuite(seed: 19, cubesPerSize: 1)
        let actors = RubikHierarchicalHybridSolver.makeActorSet(seed: 1)
        defer {
            await withTaskCancellationShield {
                for actor in actors.values {
                    await actor.releaseResources()
                }
            }
        }
        let outcome = try await RubikHierarchicalHybridSolver.solveSuite(
            suite,
            actors: actors,
            config: .zeroNeural,
            seed: 19)

        #expect(outcome.solvedByNeuralOnly == 0)
        #expect(outcome.solvedByCompleteFallback == 4)
        #expect(outcome.neuralOnlySolveRate == 0.0)
        #expect(outcome.rubikCompleteSolveRate == 1.0)
        #expect(outcome.hybridGuaranteedSolveRate == 1.0)
        #expect(outcome.neuralOnlySolveRate < outcome.rubikCompleteSolveRate)
        #expect(outcome.records.allSatisfy { $0.mode == .completeFallback && $0.neuralSteps == 0 && $0.replayVerified })
    }

    @Test("RubikHierarchicalHybridSolver separates neural-only wins from fallback wins and honors fallback opt-out")
    func hybridMixedNeuralAndFallbackSeparation() async throws {
        var rng = EnvRNG(seed: 2026)
        let (shallow2, shallowMoves) = RubikCube2x2.scramble(depth: 1, using: &rng)
        let (deep2, deepMoves) = RubikCube2x2.scramble(depth: 30, using: &rng)
        let cases = [
            RubikCubeScrambleCase(id: "2x2_d1", size: .two, scrambleDepth: 1, scrambleMoves: shallowMoves, stickers: shallow2.observation),
            RubikCubeScrambleCase(id: "2x2_d30", size: .two, scrambleDepth: 30, scrambleMoves: deepMoves, stickers: deep2.observation),
        ]
        let actors = RubikHierarchicalHybridSolver.makeActorSet(seed: 3)
        defer {
            await withTaskCancellationShield {
                for actor in actors.values {
                    await actor.releaseResources()
                }
            }
        }
        let actor2 = try #require(actors[.two])
        let treeConfig = RubikHybridSolverConfig(
            neuralBudget: RubikNeuralBudgetConfig(maxSteps: 2, totalFlops: 1500, flopsBase: 25, flopsPerSim: 10, maxDepthBin: 5),
            depthBias: 10.0,
            allowCompleteFallback: true)
        let outcome = try await RubikHierarchicalHybridSolver.solveSuite(
            cases,
            actors: [.two: actor2],
            config: treeConfig,
            seed: 2026)

        #expect(outcome.solvedByNeuralOnly == 1)
        #expect(outcome.solvedByCompleteFallback == 1)
        #expect(abs(outcome.neuralOnlySolveRate - 0.5) < 1e-9)
        #expect(abs(outcome.rubikCompleteSolveRate - 1.0) < 1e-9)
        #expect(outcome.neuralOnlySolveRate < outcome.rubikCompleteSolveRate)
        #expect(outcome.records[0].mode == .neuralOnly && outcome.records[0].neuralSteps >= 1 && outcome.records[0].neuralSteps <= 2 && outcome.records[0].completeNodesExpanded == 0)
        #expect(outcome.records[1].mode == .completeFallback && outcome.records[1].neuralSteps == 2 && outcome.records[1].completeNodesExpanded > 0)

        let noFallbackCfg = RubikHybridSolverConfig(
            neuralBudget: RubikNeuralBudgetConfig(maxSteps: 1, totalFlops: 50, flopsBase: 25, flopsPerSim: 10, maxDepthBin: 0),
            depthBias: -10.0,
            allowCompleteFallback: false)
        let failedOutcome = try await RubikHierarchicalHybridSolver.solveSuite(
            [cases[1]],
            actors: [.two: actor2],
            config: noFallbackCfg,
            seed: 2026)
        #expect(failedOutcome.records[0].mode == .failed)
        #expect(!failedOutcome.records[0].replayVerified)
        #expect(failedOutcome.neuralOnlySolveRate == 0.0)
        #expect(failedOutcome.rubikCompleteSolveRate == 0.0)

        let missingCase = RubikCubeScrambleCase(id: "3x3_missing", size: .three, scrambleDepth: 1, scrambleMoves: [0], stickers: RubikCube().observation)
        await #expect(throws: RubikHybridError.missingActor(.three)) {
            _ = try await RubikHierarchicalHybridSolver.solveSuite([missingCase], actors: [.two: actor2])
        }
    }

    private static func solveConcurrently(
        _ cases: [RubikCubeScrambleCase],
        maxConcurrency: Int
    ) async throws -> [RubikCaseSolveRecord] {
        var ordered: [RubikCaseSolveRecord?] = Array(repeating: nil, count: cases.count)
        let width = max(1, maxConcurrency)
        try await withThrowingTaskGroup(of: (Int, RubikCaseSolveRecord).self) { group in
            var nextIndex = 0
            for _ in 0 ..< min(width, cases.count) {
                let idx = nextIndex
                let item = cases[idx]
                nextIndex += 1
                group.addTask { (idx, try RubikCompleteMasteryCore.solveAndVerifyCase(item)) }
            }
            while let (idx, record) = try await group.next() {
                ordered[idx] = record
                if nextIndex < cases.count {
                    let next = nextIndex
                    let item = cases[next]
                    nextIndex += 1
                    group.addTask { (next, try RubikCompleteMasteryCore.solveAndVerifyCase(item)) }
                }
            }
        }
        return ordered.compactMap { $0 }
    }
}
