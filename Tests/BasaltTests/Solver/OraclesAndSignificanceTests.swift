import BasaltCore
import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("TS-06 Significance Stats & TS-07 Oracles, Bellman, and GRPO Advantages (CPU-only)")
struct OraclesAndSignificanceTests {
    @Test("McNemar exact test, sign-flip permutation test, smoothed Elo, and Holm-Bonferroni match analytical bounds")
    func statisticalTestsInvariants() {
        let pMc = PairedTestStatistics.mcnemarExactPValue(wrongToRight: 10, rightToWrong: 0)
        #expect(abs(pMc - 2.0 / 1024.0) < 1e-6)
        #expect(PairedTestStatistics.mcnemarExactPValue(wrongToRight: 5, rightToWrong: 5) == 1.0)

        let strong = Array(repeating: 1.0, count: 16)
        let pPerm = PairedTestStatistics.signFlipPermutationPValue(pairedDeltas: strong, iterations: 10_000, seed: 7)
        #expect(pPerm < 0.005)
        let tied = Array(repeating: 1.0, count: 8) + Array(repeating: -1.0, count: 8)
        let pTied = PairedTestStatistics.signFlipPermutationPValue(pairedDeltas: tied, iterations: 2000, seed: 7)
        #expect(pTied > 0.5)

        let eloMax = PairedTestStatistics.smoothedEloDelta(wins: 100, draws: 0, totalGames: 100)
        let eloMin = PairedTestStatistics.smoothedEloDelta(wins: 0, draws: 0, totalGames: 100)
        #expect(eloMax.isFinite && eloMax > 300 && eloMin.isFinite && eloMin < -300)

        let raw = [0.04, 0.005, 0.03, 0.2]
        let holm = PairedTestStatistics.holmBonferroni(raw)
        #expect(abs(holm[1] - 0.02) < 1e-9)
        #expect(abs(holm[2] - 0.09) < 1e-9)
        #expect(abs(holm[0] - 0.09) < 1e-9)
        #expect(zip(raw, holm).allSatisfy { $1 >= $0 - 1e-12 })
    }

    @Test("DatasetSplit is deterministic & disjoint; ChessMateDefender detects mate-in-1 and refutes non-mates; Bellman handles c=0 vs c=1 & GRPO avoids step bias")
    func oraclesBellmanAndRaoBlackwell() throws {
        let items = (0 ..< 50).map { "id_\($0)" }
        let split1 = SolverDatasetSplit(items: items, testFraction: 0.2, seed: 11) { $0 }
        let split2 = SolverDatasetSplit(items: items, testFraction: 0.2, seed: 11) { $0 }
        #expect(split1.train == split2.train && split1.test == split2.test)
        #expect(Set(split1.train).isDisjoint(with: Set(split1.test)))
        #expect(split1.train.count + split1.test.count == 50)

        let mate1 = try Chess(fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        #expect(ChessMateDefender.mateIn(position: mate1, remainingSolverMoves: 2) == 1)
        #expect(!ChessMateDefender.isForcedMateWin(position: Chess(), maxDefenderPlies: 1))

        let mixed = [
            SolverBellman.ChildEstimate(sideToMoveChanged: true, outcome: .ongoing, dWin: 5, dLoss: 1),
            SolverBellman.ChildEstimate(sideToMoveChanged: false, outcome: .ongoing, dWin: 4, dLoss: 12),
            SolverBellman.ChildEstimate(sideToMoveChanged: true, outcome: .ongoing, dWin: 1, dLoss: 8)
        ]
        let boot = SolverBellman.bootstrapDistances(children: mixed, isTwoPlayer: true, dCap: 32)
        #expect(boot.dWin == 2.0)
        #expect(boot.dLoss == 12.0)

        let cubeWin = SolverBellman.bootstrapDistances(
            children: [.init(sideToMoveChanged: true, outcome: .solved, dWin: 0, dLoss: 0)],
            isTwoPlayer: false)
        #expect(cubeWin.dWin == 1.0)
        #expect(SolverBellman.rubikTeacherValue(distance: 0) == 1.0)
        #expect(SolverBellman.rubikTeacherValue(distance: 20) == -1.0)

        let adv = SolverBellman.raoBlackwellStepAdvantages(
            episodeReturns: [1.0, -1.0],
            stepCostRatios: [[1.0, 4.0], [1.0, 4.0]],
            expectedCostRatios: [[2.0, 2.0], [2.0, 2.0]],
            lambdaComp: 0.1)
        #expect(abs(adv[0][0] - adv[1][0] - 2.0) < 1e-4)
        #expect(adv[0][0] > adv[0][1])

        let ballots = CheckersBallots.standard156()
        #expect(ballots.count == 156)
        #expect(ballots.allSatisfy { $0.actions.count == 3 && $0.start.outcome == .ongoing })
    }
}
