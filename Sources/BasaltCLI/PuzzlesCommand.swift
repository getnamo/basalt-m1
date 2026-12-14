import ArgumentParser
import BasaltEnvs
import Foundation

struct PuzzlesCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "puzzles",
        abstract: "Generate and verify Chess mate-in-2..5 and Checkers forced-win corpora",
        subcommands: [Generate.self, Verify.self]
    )

    struct Generate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Build verified 1K/10K/100K + disjoint eval 1K corpora")

        @Option(name: .long, help: "Input raw Lichess CSV file.")
        var lichessCSV: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/raw/lichess_mate2to5_w.csv").path

        @Option(name: .long, help: "Optional Chess960 Lichess CSV file.")
        var chess960CSV: String?

        @Option(name: .long, help: "Output directory for JSONL corpora.")
        var outputDir: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles").path

        @Option(name: .long, help: "Total unique Checkers puzzles to generate (train 100K + eval 1K).")
        var checkersTotal: Int = 101_000

        @Option(name: .long, help: "Total unique Draughts100 puzzles to generate (train 100K + eval 1K).")
        var draughts100Total: Int = 101_000

        @Option(name: .long, help: "Game corpus: all | chess | checkers | draughts100.")
        var game: String = "all"

        mutating func run() async throws {
            let outURL = URL(fileURLWithPath: outputDir)
            switch game.lowercased() {
            case "all":
                try await runChess(outURL: outURL)
                if let chess960CSV, !chess960CSV.isEmpty {
                    try runChess960(csvPath: chess960CSV, outURL: outURL)
                }
                try await runCheckers(outURL: outURL)
                try await runDraughts100(outURL: outURL)
            case "chess":
                try await runChess(outURL: outURL)
            case "chess960":
                guard let chess960CSV, !chess960CSV.isEmpty else {
                    throw ValidationError("--chess960-csv is required for --game chess960")
                }
                try runChess960(csvPath: chess960CSV, outURL: outURL)
            case "checkers":
                try await runCheckers(outURL: outURL)
            case "draughts100":
                try await runDraughts100(outURL: outURL)
            default:
                throw ValidationError("Unknown --game '\(game)'; expected all | chess | chess960 | checkers | draughts100")
            }
        }

        private func runChess(outURL: URL) async throws {
            let csvURL = URL(fileURLWithPath: lichessCSV)
            let data = try String(contentsOf: csvURL, encoding: .utf8)
            let lines = data.split(whereSeparator: \.isNewline).map(String.init)
            let split = PuzzleCorpusBuilder.buildChessSplit(csvLines: lines)
            try writeChessCorpus(split, to: outURL.appending(path: "chess"), prefix: "chess_mate2to5", label: "Chess")
        }

        private func runChess960(csvPath: String, outURL: URL) throws {
            let data = try String(contentsOf: URL(fileURLWithPath: csvPath), encoding: .utf8)
            let lines = data.split(whereSeparator: \.isNewline).map(String.init)
            let split = PuzzleCorpusBuilder.buildChess960Split(csvLines: lines)
            try writeChessCorpus(split, to: outURL.appending(path: "chess960"), prefix: "chess960_mate2to5", label: "Chess960")
        }

        private func writeChessCorpus(_ split: CorpusSplit<VerifiedChessPuzzle>, to dir: URL, prefix: String, label: String) throws {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try writeJSONL(split.train1k, to: dir.appending(path: "\(prefix)_1k.jsonl"))
            try writeJSONL(split.train10k, to: dir.appending(path: "\(prefix)_10k.jsonl"))
            try writeJSONL(split.train100k, to: dir.appending(path: "\(prefix)_100k.jsonl"))
            try writeJSONL(split.eval1k, to: dir.appending(path: "\(prefix)_eval_1k.jsonl"))
            print("\(label) corpora written: 1k=\(split.train1k.count) 10k=\(split.train10k.count) 100k=\(split.train100k.count) eval=\(split.eval1k.count)")
        }

        private func runCheckers(outURL: URL) async throws {
            var collected: [VerifiedCheckersPuzzle] = []
            var seenPDN: Set<String> = []
            collected.reserveCapacity(checkersTotal)
            for pos in CheckersEndgames.positions(maxPieces: 2) {
                if collected.count >= checkersTotal { break }
                if let puzzle = PuzzleCorpusBuilder.solveCheckersPuzzle(from: pos, id: "chk_2p_\(collected.count)", maxTurns: 9),
                   seenPDN.insert(puzzle.pdn).inserted {
                    collected.append(puzzle)
                }
            }
            let workers = max(2, ProcessInfo.processInfo.activeProcessorCount)
            var wave: UInt64 = 1
            while collected.count < checkersTotal {
                let batchSeedBase = wave * 1000
                let results = await withTaskGroup(of: [VerifiedCheckersPuzzle].self) { group in
                    for w in 0 ..< workers {
                        let seed = batchSeedBase + UInt64(w)
                        group.addTask {
                            let candidates = PuzzleCorpusBuilder.sampleCheckersCandidates(seed: seed, count: 4000)
                            var found: [VerifiedCheckersPuzzle] = []
                            for (idx, pos) in candidates.enumerated() {
                                if let puzzle = PuzzleCorpusBuilder.solveCheckersPuzzle(from: pos, id: "chk_\(seed)_\(idx)", maxTurns: 5) {
                                    found.append(puzzle)
                                }
                            }
                            return found
                        }
                    }
                    var combined: [VerifiedCheckersPuzzle] = []
                    for await part in group { combined.append(contentsOf: part) }
                    return combined
                }
                for item in results where collected.count < checkersTotal {
                    if seenPDN.insert(item.pdn).inserted { collected.append(item) }
                }
                wave += 1
                if wave % 5 == 0 {
                    print("Checkers progress: \(collected.count)/\(checkersTotal)")
                }
            }
            let evalCount = min(1000, collected.count)
            let eval1k = Array(collected.prefix(evalCount))
            let trainPool = Array(collected.dropFirst(evalCount))
            let train1k = Array(trainPool.prefix(1000))
            let train10k = Array(trainPool.prefix(10_000))
            let train100k = Array(trainPool.prefix(100_000))
            let dir = outURL.appending(path: "checkers")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try writeJSONL(train1k, to: dir.appending(path: "checkers_win_1k.jsonl"))
            try writeJSONL(train10k, to: dir.appending(path: "checkers_win_10k.jsonl"))
            try writeJSONL(train100k, to: dir.appending(path: "checkers_win_100k.jsonl"))
            try writeJSONL(eval1k, to: dir.appending(path: "checkers_win_eval_1k.jsonl"))
            print("Checkers corpora written: 1k=\(train1k.count) 10k=\(train10k.count) 100k=\(train100k.count) eval=\(eval1k.count)")
        }

        func writeJSONL<T: Encodable>(_ items: [T], to url: URL) throws {
            let encoder = JSONEncoder()
            var output = Data()
            output.reserveCapacity(items.count * 180)
            for item in items {
                output.append(try encoder.encode(item))
                output.append(0x0A)
            }
            try output.write(to: url, options: .atomic)
        }
    }

    struct Verify: ParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Verify all Chess, Checkers, and Draughts100 JSONL corpora and disjointness")

        @Option(name: .long, help: "Directory containing chess/, checkers/, and draughts100/ JSONL files.")
        var dir: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles").path

        @Option(name: .long, help: "Game corpus: all | chess | checkers | draughts100.")
        var game: String = "all"

        mutating func run() throws {
            let base = URL(fileURLWithPath: dir)
            switch game.lowercased() {
            case "all":
                try verifyChessFiles(base: base, prefix: "chess/chess_mate2to5", default960: false)
                if FileManager.default.fileExists(atPath: base.appending(path: "chess960/chess960_mate2to5_1k.jsonl").path) {
                    try verifyChessFiles(base: base, prefix: "chess960/chess960_mate2to5", default960: true)
                }
                try verifyCheckersFiles(base: base)
                if FileManager.default.fileExists(atPath: base.appending(path: "draughts100").path) {
                    try verifyDraughts100(base: base)
                }
            case "chess":
                try verifyChessFiles(base: base, prefix: "chess/chess_mate2to5", default960: false)
            case "chess960":
                try verifyChessFiles(base: base, prefix: "chess960/chess960_mate2to5", default960: true)
            case "checkers":
                try verifyCheckersFiles(base: base)
            case "draughts100":
                try verifyDraughts100(base: base)
            default:
                throw ValidationError("Unknown --game '\(game)'; expected all | chess | chess960 | checkers | draughts100")
            }
        }
    }
}
