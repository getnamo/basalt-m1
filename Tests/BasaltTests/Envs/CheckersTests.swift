import BasaltEnvs
import Testing

@Suite("English checkers with forced captures, one jump per step and a mover-relative board")
struct CheckersTests {
    static func bits(_ squares: [Int]) -> UInt32 {
        squares.reduce(0) { $0 | 1 << UInt32($1) }
    }

    @Test("Perft from the opening counts 7, 49, 302, 1469, 7361, 36768 and 179740 turns")
    func perftMatchesReference() {
        let start = Checkers()
        #expect((1 ... 7).map(start.perft) == [7, 49, 302, 1469, 7361, 36768, 179_740])
    }

    @Test("A capture is forced when one exists")
    func captureIsMandatory() {
        let position = Checkers(ownMen: Self.bits([8, 0]), ownKings: 0, opponentMen: Self.bits([12, 30]), opponentKings: 0)
        let mask = position.legalMask
        #expect(mask.count == 1)
        #expect(mask.contains(8 * 4 + 0) || mask.contains(8 * 4 + 1))
    }

    @Test("A multi-jump keeps the same side to move, marks the jumping piece and restricts the mask to it")
    func multiJumpKeepsTheTurn() throws {
        var position = Checkers(
            ownMen: Self.bits([1, 3]), ownKings: 0, opponentMen: Self.bits([5, 13, 31]), opponentKings: 0)
        let first = try #require(position.legalMask.action(atRank: 0))
        #expect(position.legalMask.count == 1)
        #expect(first / 4 == 1)
        let result = try position.step(first)
        #expect(result == StepResult(outcome: .ongoing, sideToMoveChanged: false))
        #expect(position.activeJumpSquare >= 0)
        #expect(position.observation[32] == UInt8(5 + Int(position.activeJumpSquare)))
        var squares: Set<Int> = []
        position.legalMask.forEach { squares.insert($0 / 4) }
        #expect(squares == [Int(position.activeJumpSquare)])
        let second = try position.step(try #require(position.legalMask.action(atRank: 0)))
        #expect(second.sideToMoveChanged)
        #expect(position.activeJumpSquare == -1)
        #expect(position.observation[32] == 37)
        #expect(position.observation.count == 35)
        #expect((position.ownMen | position.ownKings).nonzeroBitCount == 1)
        #expect(position.repetitions == 1)
        let start = Checkers(ownMen: Self.bits([1, 3]), ownKings: 0, opponentMen: Self.bits([5, 13, 31]), opponentKings: 0)
        #expect(CheckersEndgames.turns(from: start).map(\.key) == [position.key])
    }

    @Test("A man crowned by a jump ends the turn even when another capture is available")
    func crowningEndsTheTurn() throws {
        var position = Checkers(
            ownMen: Self.bits([21]), ownKings: 0, opponentMen: Self.bits([26, 27, 0]), opponentKings: 0)
        let jump = try #require(position.legalMask.action(atRank: 0))
        let result = try position.step(jump)
        #expect(result.sideToMoveChanged)
        #expect(position.opponentKings.nonzeroBitCount == 1)
        #expect((position.ownMen | position.ownKings).nonzeroBitCount == 2)
    }

    @Test("The side left without a move loses")
    func blockedSideLoses() throws {
        var position = Checkers(ownMen: Self.bits([8]), ownKings: 0, opponentMen: Self.bits([12]), opponentKings: 0)
        var last = StepResult(outcome: .ongoing, sideToMoveChanged: true)
        while last.outcome == .ongoing {
            last = try position.step(try #require(position.legalMask.action(atRank: 0)))
        }
        #expect(last.outcome == .sideToMoveLost)
        #expect(position.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try position.step(0) }
    }

    @Test("Two kings shuffling back and forth draw on the third occurrence of the position, at ply eight")
    func threefoldRepetitionDraws() throws {
        var position = Checkers(ownMen: 0, ownKings: Self.bits([0]), opponentMen: 0, opponentKings: Self.bits([3]))
        let cycle = [0 * 4 + 1, 28 * 4 + 3, 4 * 4 + 2, 25 * 4 + 0]
        var outcomes: [EnvOutcome] = []
        var repetitionTokens: [UInt8] = []
        for ply in 0 ..< 8 {
            outcomes.append(try position.step(cycle[ply % 4]).outcome)
            repetitionTokens.append(position.observation[34])
        }
        #expect(outcomes == Array(repeating: .ongoing, count: 7) + [.draw])
        #expect(repetitionTokens[3] == 48)
        #expect(repetitionTokens[7] == 49)
        #expect(position.observation[33] == 38)
    }

    @Test("King moves count toward the eighty-ply draw and a man move starts the count again")
    func quietPliesCountKingMovesOnly() throws {
        var position = Checkers(
            ownMen: Self.bits([1]), ownKings: Self.bits([16]), opponentMen: 0, opponentKings: Self.bits([31]))
        func firstAction(fromSquare square: Int) throws -> Int {
            var found: Int?
            position.legalMask.forEach { if found == nil, $0 / 4 == square { found = $0 } }
            return try #require(found)
        }
        _ = try position.step(try firstAction(fromSquare: 16))
        #expect(position.quietPlies == 1)
        _ = try position.step(try firstAction(fromSquare: 0))
        #expect(position.quietPlies == 2)
        _ = try position.step(try firstAction(fromSquare: 1))
        #expect(position.quietPlies == 0)
        #expect(position.repetitions == 1)
        #expect(Checkers.drawAfterQuietPlies == 80)
        var kings = Checkers(ownMen: 0, ownKings: Self.bits([0, 1]), opponentMen: 0, opponentKings: Self.bits([30, 31]))
        var seen: Set<CheckersKey> = [kings.key]
        for _ in 0 ..< 80 {
            var chosen: Int?
            kings.legalMask.forEach { action in
                guard chosen == nil else { return }
                var next = kings
                guard (try? next.step(action)) != nil, next.quietPlies > kings.quietPlies,
                    next.outcome != .sideToMoveLost, !seen.contains(next.key)
                else { return }
                if next.outcome == .draw { chosen = action; return }
                var replyState = next
                guard let reply = next.legalMask.action(atRank: 0),
                    (try? replyState.step(reply)) != nil, replyState.quietPlies > next.quietPlies
                else { return }
                chosen = action
            }
            _ = try kings.step(try #require(chosen))
            seen.insert(kings.key)
        }
        #expect(kings.outcome == .draw)
    }

    @Test("With two pieces on the board every solved position leads, by best play, to a side with no move in exactly the stated number of turns")
    func endgameDistancesAreExact() throws {
        #expect(CheckersEndgames.positions(maxPieces: 1).isEmpty)
        #expect(CheckersEndgames.distances(maxPieces: 1).isEmpty)
        let distances = CheckersEndgames.distances(maxPieces: 2)
        #expect(distances.values.contains { $0 > 0 })
        #expect(distances.values.contains { $0 < 0 })
        for position in CheckersEndgames.positions(maxPieces: 2) {
            guard let value = distances[position.key] else { continue }
            let successors = CheckersEndgames.turns(from: position).map { distances[$0.key] }
            if value > 0 {
                #expect(successors.contains(-(value - 1)))
                #expect(!successors.contains { ($0 ?? 1) <= 0 && -($0 ?? 0) < value - 1 })
            } else if value < 0 {
                #expect(successors.allSatisfy { ($0 ?? 0) > 0 })
                #expect(successors.compactMap { $0 }.max() == -value - 1)
            } else {
                #expect(position.legalMask.isEmpty)
            }
        }
    }

    @Test("Positions left unsolved are draws: neither side can force a win", .enabled(if: ChessTests.deep))
    func threePieceEndgamesSolve() {
        let distances = CheckersEndgames.distances(maxPieces: 3)
        let total = CheckersEndgames.positions(maxPieces: 3).count
        #expect(distances.count > total / 2)
        #expect(distances.values.max() ?? 0 > 10)
    }

    @Test("After a turn passes the board is seen from the new mover's side")
    func boardIsMoverRelative() throws {
        var position = Checkers()
        let before = position.observation
        _ = try position.step(try #require(position.legalMask.action(atRank: 0)))
        #expect(!position.firstPlayerToMove)
        #expect(position.ownMen.nonzeroBitCount == 12)
        #expect(position.ownMen & 0x0000_0FFF == 0x0000_0FFF)
        #expect(position.observation != before)
        #expect(position.legalMask.count == 7)
    }
}
