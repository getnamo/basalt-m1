import ArgumentParser
import BasaltEnvs
import Foundation

extension PuzzlesCommand.Verify {
    func verifyChessFiles(base: URL, prefix: String, default960: Bool) throws {
        let files = [
            ("1k", "\(prefix)_1k.jsonl", 1000),
            ("10k", "\(prefix)_10k.jsonl", 10_000),
            ("100k", "\(prefix)_100k.jsonl", 100_000),
            ("eval", "\(prefix)_eval_1k.jsonl", 1000),
        ]
        var trainFENs: Set<String> = []
        for (tag, rel, expected) in files {
            let items = try decode(VerifiedChessPuzzle.self, at: base.appending(path: rel))
            guard items.count == expected else {
                throw ValidationError("\(rel): expected \(expected) rows, got \(items.count)")
            }
            for item in items {
                let is960 = item.isChess960 || default960
                guard item.sideToMove == "white", (2 ... 5).contains(item.mateIn),
                      Chess.verifyMateLine(fen: item.fen, solutionUCI: item.solutionUCI, isChess960: is960) == item.mateIn else {
                    throw ValidationError("Invalid chess puzzle \(item.id) in \(rel)")
                }
                if tag == "eval" && trainFENs.contains(item.fen) {
                    throw ValidationError("Overlap detected between eval and train FEN: \(item.fen)")
                }
                if tag != "eval" { trainFENs.insert(item.fen) }
            }
            print("Verified \(rel): \(items.count) valid White mate-in-2..5 puzzles")
        }
    }

    func verifyCheckersFiles(base: URL) throws {
        let checkersFiles = [
            ("1k", "checkers/checkers_win_1k.jsonl", 1000),
            ("10k", "checkers/checkers_win_10k.jsonl", 10_000),
            ("100k", "checkers/checkers_win_100k.jsonl", 100_000),
            ("eval", "checkers/checkers_win_eval_1k.jsonl", 1000),
        ]
        var checkersTrainPDNs: Set<String> = []
        for (tag, rel, expected) in checkersFiles {
            let items = try decode(VerifiedCheckersPuzzle.self, at: base.appending(path: rel))
            guard items.count == expected else {
                throw ValidationError("\(rel): expected \(expected) rows, got \(items.count)")
            }
            for item in items {
                guard VerifiedCheckersPuzzle.verify(pdn: item.pdn, solutionPDN: item.solutionPDN) else {
                    throw ValidationError("Invalid checkers puzzle \(item.id) in \(rel)")
                }
                if tag == "eval" && checkersTrainPDNs.contains(item.pdn) {
                    throw ValidationError("Overlap detected between checkers eval and train PDN: \(item.pdn)")
                }
                if tag != "eval" { checkersTrainPDNs.insert(item.pdn) }
            }
            print("Verified \(rel): \(items.count) valid forced-win Checkers puzzles")
        }
    }

    func decode<T: Decodable>(_ type: T.Type, at url: URL) throws -> [T] {
        let content = try String(contentsOf: url, encoding: .utf8)
        let decoder = JSONDecoder()
        return try content.split(whereSeparator: \.isNewline).map {
            try decoder.decode(T.self, from: Data($0.utf8))
        }
    }
}
