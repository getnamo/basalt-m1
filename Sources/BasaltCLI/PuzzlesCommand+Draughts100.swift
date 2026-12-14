import ArgumentParser
import BasaltEnvs
import Foundation

extension PuzzlesCommand.Generate {
    func runDraughts100(outURL: URL) async throws {
        var collected: [VerifiedDraughts100Puzzle] = []
        var seenPDN: Set<String> = []
        collected.reserveCapacity(draughts100Total)
        for pos in Draughts100Endgames.positions(maxPieces: 2) {
            if collected.count >= draughts100Total { break }
            if let puzzle = PuzzleCorpusBuilder.solveDraughts100Puzzle(from: pos, id: "d100_2p_\(collected.count)", maxTurns: 7),
               seenPDN.insert(puzzle.pdn).inserted {
                collected.append(puzzle)
            }
        }
        let workers = max(2, ProcessInfo.processInfo.activeProcessorCount)
        var wave: UInt64 = 1
        while collected.count < draughts100Total {
            let batchSeedBase = wave * 1000
            let results = await collectDraughts100Batch(seedBase: batchSeedBase, workers: workers)
            for item in results where collected.count < draughts100Total {
                if seenPDN.insert(item.pdn).inserted { collected.append(item) }
            }
            wave += 1
            if wave % 5 == 0 {
                print("Draughts100 progress: \(collected.count)/\(draughts100Total)")
            }
        }
        try writeDraughts100Splits(collected, outURL: outURL)
    }

    private func collectDraughts100Batch(seedBase: UInt64, workers: Int) async -> [VerifiedDraughts100Puzzle] {
        await withTaskGroup(of: [VerifiedDraughts100Puzzle].self) { group in
            for w in 0 ..< workers {
                let seed = seedBase + UInt64(w)
                group.addTask {
                    let candidates = PuzzleCorpusBuilder.sampleDraughts100Candidates(seed: seed, count: 4000)
                    var found: [VerifiedDraughts100Puzzle] = []
                    for (idx, pos) in candidates.enumerated() {
                        if let puzzle = PuzzleCorpusBuilder.solveDraughts100Puzzle(from: pos, id: "d100_\(seed)_\(idx)", maxTurns: 5) {
                            found.append(puzzle)
                        }
                    }
                    return found
                }
            }
            var combined: [VerifiedDraughts100Puzzle] = []
            for await part in group { combined.append(contentsOf: part) }
            return combined
        }
    }

    private func writeDraughts100Splits(_ collected: [VerifiedDraughts100Puzzle], outURL: URL) throws {
        let evalCount = min(1000, collected.count)
        let eval1k = Array(collected.prefix(evalCount))
        let trainPool = Array(collected.dropFirst(evalCount))
        let train1k = Array(trainPool.prefix(1000))
        let train10k = Array(trainPool.prefix(10_000))
        let train100k = Array(trainPool.prefix(100_000))
        let dir = outURL.appending(path: "draughts100")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeJSONL(train1k, to: dir.appending(path: "draughts100_win_1k.jsonl"))
        try writeJSONL(train10k, to: dir.appending(path: "draughts100_win_10k.jsonl"))
        try writeJSONL(train100k, to: dir.appending(path: "draughts100_win_100k.jsonl"))
        try writeJSONL(eval1k, to: dir.appending(path: "draughts100_win_eval_1k.jsonl"))
        print("Draughts100 corpora written: 1k=\(train1k.count) 10k=\(train10k.count) 100k=\(train100k.count) eval=\(eval1k.count)")
    }
}

extension PuzzlesCommand.Verify {
    func verifyDraughts100(base: URL) throws {
        let files = [
            ("1k", "draughts100/draughts100_win_1k.jsonl", 1000),
            ("10k", "draughts100/draughts100_win_10k.jsonl", 10_000),
            ("100k", "draughts100/draughts100_win_100k.jsonl", 100_000),
            ("eval", "draughts100/draughts100_win_eval_1k.jsonl", 1000),
        ]
        var trainPDNs: Set<String> = []
        for (tag, rel, expected) in files {
            let items = try decode(VerifiedDraughts100Puzzle.self, at: base.appending(path: rel))
            guard items.count == expected else {
                throw ValidationError("\(rel): expected \(expected) rows, got \(items.count)")
            }
            for item in items {
                guard VerifiedDraughts100Puzzle.verify(pdn: item.pdn, solutionPDN: item.solutionPDN) else {
                    throw ValidationError("Invalid draughts100 puzzle \(item.id) in \(rel)")
                }
                if tag == "eval" && trainPDNs.contains(item.pdn) {
                    throw ValidationError("Overlap detected between draughts100 eval and train PDN: \(item.pdn)")
                }
                if tag != "eval" { trainPDNs.insert(item.pdn) }
            }
            print("Verified \(rel): \(items.count) valid forced-win Draughts100 puzzles")
        }
    }
}
