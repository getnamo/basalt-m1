@testable import BasaltArena
import BasaltEnvs
import Foundation
import Testing

@Suite("Chess960 Scharnagl generator, KxR castling, X-FEN/Shredder-FEN, puzzles, and Arena GUI mapping")
struct Chess960Tests {
    @Test("Scharnagl generator produces 960 unique valid back ranks and SP-ID 518 matches standard Chess")
    func scharnaglGeneratorProduces960UniqueValidBackRanks() throws {
        var seen: Set<[UInt8]> = []
        for index in 0 ..< 960 {
            let rank = try Chess.scharnaglBackRank(index: index)
            #expect(rank.count == 8)
            seen.insert(rank)
            let bishops = rank.enumerated().filter { $0.element == ChessPiece.bishop }.map(\.offset)
            #expect(bishops.count == 2)
            #expect(bishops[0] % 2 != bishops[1] % 2)
            #expect(rank.filter { $0 == ChessPiece.queen }.count == 1)
            #expect(rank.filter { $0 == ChessPiece.knight }.count == 2)
            let rooks = rank.enumerated().filter { $0.element == ChessPiece.rook }.map(\.offset)
            let king = try #require(rank.firstIndex(of: ChessPiece.king))
            #expect(rooks.count == 2 && rooks[0] < king && king < rooks[1])
        }
        #expect(seen.count == 960)
        #expect(throws: EnvError.self) { try Chess.scharnaglBackRank(index: -1) }
        #expect(throws: EnvError.self) { try Chess.scharnaglBackRank(index: 960) }

        #expect(try Chess.scharnaglBackRank(index: 0) == [3, 3, 5, 2, 2, 4, 6, 4])
        #expect(try Chess.scharnaglBackRank(index: 284) == [2, 3, 4, 6, 2, 4, 3, 5])
        #expect(try Chess.scharnaglBackRank(index: 518) == [4, 2, 3, 5, 6, 3, 2, 4])
        #expect(try Chess.scharnaglBackRank(index: 959) == [4, 6, 4, 2, 2, 5, 3, 3])

        let sp518 = try Chess(fischerRandomIndex: 518)
        let standard = Chess()
        #expect(sp518.isChess960)
        #expect(sp518.observation == standard.observation)
        #expect(sp518.legalMask == standard.legalMask)
        #expect(sp518.perft(2) == standard.perft(2))
        #expect(sp518.xfen == standard.fen)
    }

    @Test("Chess960 KxR castling swaps adjacent pieces atomically, checks path attacks, and catches post-move pins")
    func chess960CastlingRulesAndCanonicalKxR() throws {
        var swapPos = try Chess(fen: "4k3/8/8/8/8/8/8/5KR1 w G - 0 1", isChess960: true)
        let swapAction = try swapPos.action(uci: "f1g1")
        #expect(!swapPos.isTactical(swapAction))
        _ = try swapPos.step(swapAction)
        #expect(swapPos.halfmoveClock == 1)
        #expect(swapPos.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(swapPos.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)
        #expect(swapPos.castling == 0)

        let blocked = try Chess(fen: "4k3/8/8/8/8/8/8/R1KN4 w A - 0 1", isChess960: true)
        #expect(throws: EnvError.self) { try blocked.action(uci: "c1a1") }

        var stationary = try Chess(fen: "4k3/8/8/8/8/8/8/R1K5 w A - 0 1", isChess960: true)
        _ = try stationary.step(try stationary.action(uci: "c1a1"))
        #expect(stationary.boardPiece(atAbsoluteSquare: 2)?.kind == ChessPiece.king)
        #expect(stationary.boardPiece(atAbsoluteSquare: 3)?.kind == ChessPiece.rook)

        let attackedPath = try Chess(fen: "4k3/8/8/8/8/8/3r4/R3K3 w A - 0 1", isChess960: true)
        #expect(throws: EnvError.self) { try attackedPath.action(uci: "e1a1") }

        let pinnedRook = try Chess(fen: "4k3/8/8/8/8/8/8/rRK5 w B - 0 1", isChess960: true)
        #expect(throws: EnvError.self) { try pinnedRook.action(uci: "c1b1") }

        var blackRookMove = try Chess(fen: "r1k2r2/8/8/8/8/8/8/4K3 b af - 0 1", isChess960: true)
        _ = try blackRookMove.step(try blackRookMove.action(uci: "f8f7"))
        #expect(blackRookMove.fen == "r1k5/5r2/8/8/8/8/8/4K3 w a - 1 1")
    }

    @Test("X-FEN and Shredder-FEN parse strictly and round-trip including inner rooks")
    func xfenAndShredderFENRoundTripAndStrictness() throws {
        let sp0 = try Chess(fischerRandomIndex: 0)
        #expect(sp0.fen == "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1")
        #expect(sp0.xfen == "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1")

        let reparsedShredder = try Chess(fen: sp0.fen)
        let reparsedXFEN = try Chess(fen: sp0.xfen, isChess960: true)
        #expect(reparsedShredder.observation == sp0.observation)
        #expect(reparsedXFEN.observation == sp0.observation)
        #expect(reparsedShredder.legalMask == sp0.legalMask)

        let innerRook = try Chess(fen: "4k3/8/8/8/8/8/8/4KR1R w F - 0 1", isChess960: true)
        #expect(innerRook.xfen == "4k3/8/8/8/8/8/8/4KR1R w F - 0 1")
        #expect(try Chess(fen: innerRook.xfen, isChess960: true).legalMask == innerRook.legalMask)

        #expect(throws: EnvError.self) { try Chess(fen: "4k3/8/8/8/8/8/8/4K3 w AH - 0 1", isChess960: true) }
        #expect(throws: EnvError.self) { try Chess(fen: "4k3/8/8/8/8/8/8/4K2R w KH - 0 1", isChess960: true) }
        #expect(throws: EnvError.self) { try Chess(fen: sp0.fen, isChess960: false) }
    }

    @Test("DatasetSplit.fischerRandomSplit, Chess960 puzzles, and PuzzleCorpusBuilder partition deterministically")
    func chess960PuzzlesDatasetSplitAndCorpusBuilder() throws {
        var counts: [DatasetSplit: Int] = [.train: 0, .validation: 0, .test: 0]
        for index in 0 ..< 960 {
            let s = DatasetSplit.fischerRandomSplit(index: index)
            #expect(s == DatasetSplit.fischerRandomSplit(index: index))
            counts[s, default: 0] += 1
        }
        #expect(counts.values.reduce(0, +) == 960)
        #expect((counts[.train, default: 0]) > 700)
        #expect((counts[.validation, default: 0]) > 60)
        #expect((counts[.test, default: 0]) > 60)

        let p960 = VerifiedChessPuzzle(
            id: "test960",
            mateIn: 1,
            rating: 1300,
            fen: "4rkr1/4p1p1/p7/8/8/8/8/3K3R w H - 0 1",
            solutionUCI: ["d1h1"],
            fischerRandomIndex: 518
        )
        let encoded = try JSONEncoder().encode(p960)
        let decoded = try JSONDecoder().decode(VerifiedChessPuzzle.self, from: encoded)
        #expect(decoded == p960 && decoded.isChess960)
        #expect(Chess.verifyMateLine(fen: p960.fen, solutionUCI: p960.solutionUCI, isChess960: true) == 1)

        let legacyJSON = #"{"id":"std","game":"chess","side_to_move":"white","mate_in":1,"rating":1000,"fen":"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1","solution_uci":["d1d8"],"solution_notation":"d1d8"}"#
        let legacyDecoded = try JSONDecoder().decode(VerifiedChessPuzzle.self, from: Data(legacyJSON.utf8))
        #expect(!legacyDecoded.isChess960 && legacyDecoded.fischerRandomIndex == nil)

        let csv = "p960a,4rkr1/p3p1p1/8/8/8/8/8/3K3R b H - 0 1,a7a6 d1h1,1200,80,90,10,mate mateIn1 chess960"
        let parsed = try ChessPuzzle(csvLine: csv[...])
        #expect(parsed.isChess960 && parsed.mateIn == 1)

        let split = PuzzleCorpusBuilder.buildChess960Split(csvLines: [
            "p960_m2_a,6k1/4rppp/r1p5/p1n2P2/8/2P2N1P/2P3P1/3R2K1 b - - 0 1,e7e5 d1d8 e5e8 d8e8,1200,80,90,10,mate mateIn2 chess960",
            "p960_m2_b,4r1k1/5ppp/1Q6/8/8/8/5PPP/3R2K1 b - - 0 1,e8e7 d1d8 e7e8 d8e8,1200,80,90,10,mate mateIn2 chess960",
        ], evalPerDepth: 1, oneKPerDepth: 1, tenKPerDepth: 1)
        #expect(split.eval1k.count == 1 && split.train1k.count == 1)
        #expect(split.eval1k[0].isChess960 && split.train1k[0].isChess960)
    }

    @Test("ArenaStore maps both KxR and K->kingDest clicks in Chess960 and extracts Chess960 UCI")
    @MainActor
    func arenaChess960GuiMappingAndParser() throws {
        let store = ArenaStore()
        store.selectScharnaglIndex(518)
        #expect(store.game == .chess960 && store.scharnaglIndex == 518)

        store.chess = try Chess(fen: "4k3/8/8/8/8/8/8/4K2R w H - 0 1", isChess960: true)
        let targets = store.legalChessDestinations(from: 4)
        #expect(targets.contains(7))
        #expect(targets.contains(6))

        store.tapChessSquare(4)
        store.tapChessSquare(6)
        #expect(store.moveHistory.last?.notation == "e1h1")
        #expect(store.chess.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(store.chess.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)

        let pos960 = try Chess(fen: "4k3/8/8/8/8/8/8/4K2R w H - 0 1", isChess960: true)
        let mapped = ArenaNotationParser.extractChess960Move(from: "Best move: e1g1", chess: pos960)
        #expect(mapped?.uci == "e1h1")
        let direct = ArenaNotationParser.extractChess960Move(from: "e1h1", chess: pos960)
        #expect(direct?.uci == "e1h1")

        let puzzle960 = VerifiedChessPuzzle(
            id: "gui_960_castle",
            mateIn: 1,
            rating: 1100,
            fen: "4rkr1/4p1p1/p7/8/8/8/8/3K3R w H - 0 1",
            solutionUCI: ["d1h1"],
            fischerRandomIndex: 518
        )
        let verified = ArenaNotationParser.verifyChess960PuzzleResponse("Play d1g1#", puzzle: puzzle960)
        #expect(verified.solved && verified.ucis == ["d1h1"])
    }
}
