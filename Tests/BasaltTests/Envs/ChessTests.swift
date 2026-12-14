import BasaltEnvs
import Foundation
import Testing

@Suite("Chess under FIDE rules on a mover-relative board with 64 by 73 actions")
struct ChessTests {
    static let kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    static let deep = ProcessInfo.processInfo.environment["BASALT_ENVS_DEEP"] != nil

    static func play(_ moves: String, from fen: String? = nil) throws -> Chess {
        var position = try fen.map { try Chess(fen: $0) } ?? Chess()
        for move in moves.split(separator: " ") { _ = try position.step(try position.action(uci: move)) }
        return position
    }

    @Test("Perft from the opening counts 20, 400, 8902 and 197281 positions")
    func openingPerftMatchesReference() {
        #expect((1 ... 4).map(Chess().perft) == [20, 400, 8902, 197_281])
    }

    @Test("Perft from Kiwipete counts 48, 2039 and 97862 positions")
    func kiwipetePerftMatchesReference() throws {
        let position = try Chess(fen: Self.kiwipete)
        #expect((1 ... 3).map(position.perft) == [48, 2039, 97862])
    }

    @Test("Deep perft counts 4865609 from the opening and 4085603 from Kiwipete", .enabled(if: deep))
    func deepPerftMatchesReference() throws {
        #expect(Chess().perft(5) == 4_865_609)
        #expect(try Chess(fen: Self.kiwipete).perft(4) == 4_085_603)
    }

    @Test(
        "Perft matches the reference on positions built around en passant, promotion and castling",
        arguments: [
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2812),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
            ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 3, 9467),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
        ])
    func tacticalPerftMatchesReference(fen: String, depth: Int, nodes: Int) throws {
        #expect(try Chess(fen: fen).perft(depth) == nodes)
    }

    @Test("Black to move is shown rank-flipped with files kept, so its king still stands on the e-file of the first rank")
    func blackIsRankFlipped() throws {
        let position = try Self.play("e2e4")
        #expect(!position.whiteToMove)
        #expect(position.board[4] == ChessPiece.king)
        #expect(position.board[3] == ChessPiece.queen)
        #expect(position.board[60] == ChessPiece.king + ChessPiece.opponent)
        #expect(position.board[36] == ChessPiece.pawn + ChessPiece.opponent)
        #expect(position.perft(1) == 20)
        #expect(position.enPassantSquare == -1)
        #expect(position.observation[68] == 15)
    }

    @Test("Flipping the colours of a position leaves its perft unchanged")
    func mirroredPositionsHaveEqualPerft() throws {
        let white = try Chess(fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
        let black = try Chess(fen: "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1")
        #expect(white.observation == black.observation)
        #expect(white.perft(2) == black.perft(2))
    }

    @Test("Castling moves the rook and clears the rights shown in the observation")
    func castlingUpdatesRights() throws {
        let position = try Self.play("e1g1", from: Self.kiwipete)
        #expect(position.board[62] == ChessPiece.king + ChessPiece.opponent)
        #expect(position.board[61] == ChessPiece.rook + ChessPiece.opponent)
        #expect(Array(position.observation[64 ..< 68]) == [14, 14, 13, 13])
    }

    @Test("A pawn reaching the last rank offers a queen through the move plane and three underpromotions")
    func promotionsUseSeparatePlanes() throws {
        let position = try Chess(fen: "8/P6k/8/8/8/8/8/K7 w - - 0 1")
        let queen = try position.action(uci: "a7a8q")
        let underpromotions = try ["a7a8n", "a7a8b", "a7a8r"].map { try position.action(uci: $0) }
        #expect(queen == 48 * 73)
        #expect(underpromotions == [48 * 73 + 65, 48 * 73 + 68, 48 * 73 + 71])
        #expect(position.legalMask.count == 4 + 3)
        #expect(try Self.play("a7a8n", from: "8/P6k/8/8/8/8/8/K7 w - - 0 1").board[0] == ChessPiece.knight + ChessPiece.opponent)
    }

    @Test("Fool's mate is a win for the side that delivered it")
    func checkmateIsAWin() throws {
        let position = try Self.play("f2f3 e7e5 g2g4 d8h4")
        #expect(position.outcome == .sideToMoveLost)
        #expect(position.whiteToMove)
    }

    @Test("Stalemate and bare kings are draws")
    func stalemateAndBareKingsDraw() throws {
        #expect(try Chess(fen: "7k/5Q2/5K2/8/8/8/8/8 b - - 0 1").outcome == .draw)
        #expect(try Chess(fen: "7k/8/5K2/8/8/8/8/8 w - - 0 1").outcome == .draw)
        #expect(try Chess(fen: "7k/8/5K2/8/8/8/8/6N1 w - - 0 1").outcome == .draw)
        #expect(try Chess(fen: "7k/8/5K2/8/8/8/8/6R1 w - - 0 1").outcome == .ongoing)
        #expect(try Chess(fen: "7k/8/5K2/8/8/2b5/8/B7 w - - 0 1").outcome == .draw)
        #expect(try Chess(fen: "7k/8/5K2/8/8/1b6/8/B7 w - - 0 1").outcome == .ongoing)
        #expect(try Chess(fen: "7k/8/5K2/8/8/8/8/5NN1 w - - 0 1").outcome == .ongoing)
    }

    @Test("The third occurrence of a position is a draw and the count is visible in the observation")
    func threefoldRepetitionDraws() throws {
        let twice = try Self.play("g1f3 g8f6 f3g1 f6g8")
        #expect(twice.outcome == .ongoing)
        #expect(twice.repetitions == 2)
        #expect(twice.observation[70] == 35)
        let thrice = try Self.play("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8")
        #expect(thrice.outcome == .draw)
    }

    @Test("A pawn move resets the repetition history and the halfmove clock")
    func pawnMoveResetsHistory() throws {
        let position = try Self.play("g1f3 g8f6 f3g1 f6g8 e2e4")
        #expect(position.repetitions == 1)
        #expect(position.halfmoveClock == 0)
    }

    @Test("One hundred halfmoves without a capture or pawn move are a draw")
    func hundredHalfmovesDraw() throws {
        let fen = "7k/8/8/8/8/8/8/KR6 w - - 98 80"
        #expect(try Chess(fen: fen).outcome == .ongoing)
        #expect(try Chess(fen: fen).observation[69] == 24 + 9)
        #expect(try Self.play("b1b2", from: fen).outcome == .ongoing)
        #expect(try Self.play("b1b2 h8g8", from: fen).outcome == .draw)
        #expect(try Self.play("b1b2", from: "7k/8/8/8/8/8/8/KR6 w - - 99 80").outcome == .draw)
        #expect(try Chess(fen: "7k/8/8/8/8/8/8/KR6 w - - 100 80").outcome == .draw)
        #expect(try Chess(fen: "7k/8/8/8/8/8/8/KR6 w - - 255 150").perft(2) > 0)
    }

    @Test("Checkmate delivered on the hundredth halfmove is a win, not a draw by the fifty-move rule")
    func mateOutranksTheHalfmoveDraw() throws {
        let mated = try Self.play("a1a8", from: "7k/8/6K1/8/8/8/8/R7 w - - 99 80")
        #expect(mated.halfmoveClock == 100)
        #expect(mated.outcome == .sideToMoveLost)
    }

    @Test("En passant is offered only on the move after the double push")
    func enPassantExpires() throws {
        let fen = "4k3/8/8/8/1p6/8/P7/4K3 w - - 0 1"
        #expect(try Self.play("a2a4", from: fen).legalMask.contains(try Self.play("a2a4", from: fen).action(uci: "b4a3")))
        let later = try Self.play("a2a4 e8e7 e1e2", from: fen)
        #expect(throws: EnvError.self) { try later.action(uci: "b4a3") }
    }

    @Test("The en passant square exists only while a legal capture does, in the state, the observation and the repetition count")
    func enPassantNeedsALegalCapture() throws {
        let capturable = try Self.play("a2a4", from: "4k3/8/8/8/1p6/8/P7/4K3 w - - 0 1")
        #expect(capturable.enPassantSquare >= 0)
        #expect(capturable.observation[68] == 16)
        let pinned = try Self.play("e2e4", from: "8/8/8/8/k2p3R/8/4P3/4K3 w - - 0 1")
        #expect(pinned.enPassantSquare == -1)
        #expect(throws: EnvError.self) { try pinned.action(uci: "d4e3") }
        #expect(try Chess(fen: "4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1").enPassantSquare == -1)
        let repeated = try Self.play("e2e4 g8f6 g1f3 f6g8 f3g1 g8f6 g1f3 f6g8 f3g1")
        #expect(repeated.repetitions == 3)
        #expect(repeated.outcome == .draw)
    }

    @Test(
        "Malformed FEN and move text are reported, not trapped",
        arguments: [
            "", "8/8 w - -", "9/8/8/8/8/8/8/8 w - - 0 1", "8/8/8/8/8/8/8/8 x - - 0 1",
            "8/8/8/8/8/8/8/8 w - z9 0 1", "4k3/8/8/8/8/8/1P6/4K3 w - a3 0 1",
            "4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1", "4k3/8/4N3/3Pp3/8/8/8/4K3 w - e6 0 1",
            "8/8/4K3/3Pp3/8/8/8/4k3 w - e6 0 1", "4k3/4p3/8/3Pp3/8/8/8/4K3 w - e6 0 1",
            "/8/8/8/8/8/8/8/8 w - - 0 1", "8//8/8/8/8/8/8 w - - 0 1",
            "8/8/8/8/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/4K3 w XYZ - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w KK - 0 1", "4k3/8/8/8/8/8/8/4K3 w - - -5 1",
            "4k3/8/8/8/8/8/8/4K3 w - - abc 1", "4k3/8/8/8/8/8/8/4K3 w - e6xyz 0 1",
        ])
    func malformedFENIsReported(fen: String) throws {
        #expect(throws: EnvError.self) { try Chess(fen: fen) }
        #expect(throws: EnvError.self) { try Chess().action(uci: "e2") }
        #expect(throws: EnvError.self) { try Chess().action(uci: "e2e5") }
        #expect(throws: EnvError.self) { try Chess().action(uci: "e2e4x") }
        #expect(throws: EnvError.self) { try Chess().action(uci: "a7a8qgarbage") }
        let stripped = try Chess(fen: "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")
        #expect(Array(stripped.observation[64 ..< 68]) == [13, 13, 13, 13])
    }
}

@Suite("Lichess forced-mate puzzles give an exact distance to the goal")
struct ChessPuzzleTests {
    @Test("All one hundred fixture puzzles parse, replay legally and end in checkmate after 2n minus 1 plies")
    func fixturePuzzlesEndInMate() throws {
        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        let puzzles = try lines.map { try ChessPuzzle(csvLine: $0) }
        #expect(puzzles.count == 100)
        #expect(Set(puzzles.map(\.mateIn)) == [1, 2, 3, 4, 5])
        for puzzle in puzzles {
            #expect(puzzle.distance == 2 * puzzle.mateIn - 1)
            #expect(puzzle.start.outcome == .ongoing)
            #expect(puzzle.start.legalMask.contains(puzzle.solution[0]))
        }
    }

    @Test("A line tagged with two mate themes is measured by its moves, not by the first tag")
    func doubleTaggedPuzzleUsesItsMoves() throws {
        let line = "5XJQH,8/4p3/R2b2k1/6pp/8/6PK/4r2P/5R2 w - - 2 38,f1f8 g5g4 h3h4 e2h2,993,77,89,377,deflection mate mateIn1 mateIn2 oneMove short"
        let puzzle = try ChessPuzzle(csvLine: line[...])
        #expect(puzzle.mateIn == 2)
        #expect(puzzle.distance == 3)
    }

    @Test("The mateIn5 theme covers longer mates, and the distance follows the move list")
    func longestThemeCoversLongerMates() throws {
        let line = "0CULL,5rk1/pBp2ppp/5n2/5q2/Q3r3/2B4P/PP2nPPK/R3R3 w - - 3 18,b7e4 f6g4 h3g4 f5f4 g2g3 f4f2 e4g2 f2g3 h2h1 g3h4 g2h3 h4h3,2100,80,90,50,mate mateIn5"
        let puzzle = try ChessPuzzle(csvLine: line[...])
        #expect(puzzle.mateIn == 6)
        #expect(puzzle.distance == 11)
    }

    @Test("A puzzle without a mate theme, with a wrong move count or with an illegal move is rejected")
    func brokenPuzzlesAreRejected() {
        let good = "0000H,r4rk1/pp3ppp/8/2bqp2b/3N4/P2Bn2P/1PPN1P2/R1BQ1RK1 w - - 1 15,d1h5 d5g2,1032,78,100,92,mate mateIn1"
        #expect(throws: Never.self) { try ChessPuzzle(csvLine: good[...]) }
        for broken in [
            "x,8/8/8/8/8/8/8/8 w - - 0 1",
            good.replacingOccurrences(of: "mateIn1", with: "fork"),
            good.replacingOccurrences(of: "d1h5 d5g2", with: "d1h5 d5g2 g1g2"),
            good.replacingOccurrences(of: "d5g2", with: "d5d1"),
            good.replacingOccurrences(of: "d5g2", with: "a8a1"),
        ] {
            #expect(throws: EnvError.self) { try ChessPuzzle(csvLine: broken[...]) }
        }
    }

    @Test("ChessMateSolver detects forced mate distance and selects legal defensive replies")
    func alphaBetaMateAndDefender() throws {
        let mateInOne = try Chess(fen: "6k1/5ppp/8/8/8/8/5Q2/4R1K1 w - - 0 1")
        #expect(ChessMateSolver.forcedMateDistance(from: mateInOne, maxMoves: 2) == 1)
        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        var checkedMate2 = 0
        var checkedMate3 = 0
        for line in lines {
            let puzzle = try ChessPuzzle(csvLine: line)
            guard (2 ... 3).contains(puzzle.mateIn) else { continue }
            if puzzle.mateIn == 2 && checkedMate2 >= 2 { continue }
            if puzzle.mateIn == 3 && checkedMate3 >= 2 { continue }
            let found = try #require(ChessMateSolver.forcedMateDistance(from: puzzle.start, maxMoves: puzzle.mateIn))
            #expect(found <= puzzle.distance)
            var afterFirst = puzzle.start
            _ = try afterFirst.step(puzzle.solution[0])
            let reply = try #require(ChessMateSolver.bestDefensiveReply(from: afterFirst, maxDefenderPlies: 2 * puzzle.mateIn - 2))
            #expect(afterFirst.legalMask.contains(reply))
            if puzzle.mateIn == 2 { checkedMate2 += 1 } else { checkedMate3 += 1 }
            if checkedMate2 >= 2 && checkedMate3 >= 2 { break }
        }
        #expect(checkedMate2 == 2 && checkedMate3 == 2)
        #expect(ChessMateSolver.forcedMateDistance(from: Chess(), maxMoves: 2) == nil)
    }
}
