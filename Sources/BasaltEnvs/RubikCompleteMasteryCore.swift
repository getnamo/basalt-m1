import Foundation

public enum RubikCubeSize: Int, Sendable, Codable, CaseIterable, Equatable, Hashable, Comparable {
    case two = 2
    case three = 3
    case four = 4
    case five = 5

    public var label: String {
        "\(rawValue)x\(rawValue)"
    }

    public var defaultStressScrambleDepth: Int {
        switch self {
        case .two: 30
        case .three: 50
        case .four: 80
        case .five: 100
        }
    }

    public var defaultStressCount: Int {
        25
    }

    public var spec: EnvSpec {
        switch self {
        case .two: RubikCube2x2.spec
        case .three: RubikCube.spec
        case .four: RubikCube4x4.spec
        case .five: RubikCube5x5.spec
        }
    }

    public static func < (lhs: RubikCubeSize, rhs: RubikCubeSize) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public enum RubikSolveMode: String, Sendable, Codable, Equatable {
    case neuralOnly = "neural_only"
    case completeFallback = "complete_fallback"
    case completeDirect = "complete_direct"
    case failed = "failed"
}

public struct RubikCubeScrambleCase: Sendable, Codable, Equatable {
    public let id: String
    public let size: RubikCubeSize
    public let scrambleDepth: Int
    public let scrambleMoves: [Int]
    public let stickers: [UInt8]

    enum CodingKeys: String, CodingKey {
        case id, size, stickers
        case scrambleDepth = "scramble_depth"
        case scrambleMoves = "scramble_moves"
    }

    public init(
        id: String,
        size: RubikCubeSize,
        scrambleDepth: Int,
        scrambleMoves: [Int],
        stickers: [UInt8]
    ) {
        self.id = id
        self.size = size
        self.scrambleDepth = scrambleDepth
        self.scrambleMoves = scrambleMoves
        self.stickers = stickers
    }
}

public struct RubikSolveMetrics: Sendable, Codable, Equatable {
    public let neuralSteps: Int
    public let neuralNodesExpanded: Int
    public let completeNodesExpanded: Int
    public let elapsedSeconds: Double

    public static let zero = RubikSolveMetrics()

    enum CodingKeys: String, CodingKey {
        case neuralSteps = "neural_steps"
        case neuralNodesExpanded = "neural_nodes_expanded"
        case completeNodesExpanded = "complete_nodes_expanded"
        case elapsedSeconds = "elapsed_seconds"
    }

    public init(
        neuralSteps: Int = 0,
        neuralNodesExpanded: Int = 0,
        completeNodesExpanded: Int = 0,
        elapsedSeconds: Double = 0
    ) {
        self.neuralSteps = max(0, neuralSteps)
        self.neuralNodesExpanded = max(0, neuralNodesExpanded)
        self.completeNodesExpanded = max(0, completeNodesExpanded)
        self.elapsedSeconds = max(0, elapsedSeconds)
    }
}

public struct RubikCaseSolveRecord: Sendable, Codable, Equatable {
    public let id: String
    public let size: RubikCubeSize
    public let scrambleDepth: Int
    public let solutionMoves: [Int]
    public let replayVerified: Bool
    public let mode: RubikSolveMode
    public let neuralSteps: Int
    public let neuralNodesExpanded: Int
    public let completeNodesExpanded: Int
    public let elapsedSeconds: Double

    public var isSolved: Bool { replayVerified }
    public var solvedByNeuralOnly: Bool { replayVerified && mode == .neuralOnly }
    public var solvedByCompleteFallback: Bool { replayVerified && mode == .completeFallback }

    enum CodingKeys: String, CodingKey {
        case id, size, mode
        case scrambleDepth = "scramble_depth"
        case solutionMoves = "solution_moves"
        case replayVerified = "replay_verified"
        case neuralSteps = "neural_steps"
        case neuralNodesExpanded = "neural_nodes_expanded"
        case completeNodesExpanded = "complete_nodes_expanded"
        case elapsedSeconds = "elapsed_seconds"
    }

    public init(
        item: RubikCubeScrambleCase,
        solutionMoves: [Int],
        replayVerified: Bool,
        mode: RubikSolveMode,
        metrics: RubikSolveMetrics = RubikSolveMetrics.zero
    ) {
        self.id = item.id
        self.size = item.size
        self.scrambleDepth = item.scrambleDepth
        self.solutionMoves = solutionMoves
        self.replayVerified = replayVerified
        self.mode = mode
        self.neuralSteps = metrics.neuralSteps
        self.neuralNodesExpanded = metrics.neuralNodesExpanded
        self.completeNodesExpanded = metrics.completeNodesExpanded
        self.elapsedSeconds = metrics.elapsedSeconds
    }
}

public struct RubikSizeMasteryStats: Sendable, Codable, Equatable {
    public let size: RubikCubeSize
    public let label: String
    public let scrambleDepth: Int
    public let cubeCount: Int
    public let neuralOnlySolvedCount: Int
    public let completeFallbackSolvedCount: Int
    public let totalVerifiedSolvedCount: Int
    public let neuralOnlySolveRate: Double
    public let rubikCompleteSolveRate: Double
    public let hybridGuaranteedSolveRate: Double
    public let meanSolutionLength: Double
    public let maxSolutionLength: Int
    public let meanNeuralNodes: Double
    public let meanCompleteNodes: Double
    public let meanMsPerCube: Double

    enum CodingKeys: String, CodingKey {
        case size, label
        case scrambleDepth = "scramble_depth"
        case cubeCount = "cube_count"
        case neuralOnlySolvedCount = "neural_only_solved_count"
        case completeFallbackSolvedCount = "complete_fallback_solved_count"
        case totalVerifiedSolvedCount = "total_verified_solved_count"
        case neuralOnlySolveRate = "neural_only_solve_rate"
        case rubikCompleteSolveRate = "rubik_complete_solve_rate"
        case hybridGuaranteedSolveRate = "hybrid_guaranteed_solve_rate"
        case meanSolutionLength = "mean_solution_length"
        case maxSolutionLength = "max_solution_length"
        case meanNeuralNodes = "mean_neural_nodes"
        case meanCompleteNodes = "mean_complete_nodes"
        case meanMsPerCube = "mean_ms_per_cube"
    }
}

public struct RubikMasteryReport: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let seed: UInt64
    public let totalCubes: Int
    public let neuralOnlySolvedCount: Int
    public let completeFallbackSolvedCount: Int
    public let totalVerifiedSolvedCount: Int
    public let neuralOnlySolveRate: Double
    public let rubikCompleteSolveRate: Double
    public let hybridGuaranteedSolveRate: Double
    public let totalElapsedSeconds: Double
    public let sizeBreakdowns: [RubikSizeMasteryStats]

    enum CodingKeys: String, CodingKey {
        case seed
        case schemaVersion = "schema_version"
        case totalCubes = "total_cubes"
        case neuralOnlySolvedCount = "neural_only_solved_count"
        case completeFallbackSolvedCount = "complete_fallback_solved_count"
        case totalVerifiedSolvedCount = "total_verified_solved_count"
        case neuralOnlySolveRate = "neural_only_solve_rate"
        case rubikCompleteSolveRate = "rubik_complete_solve_rate"
        case hybridGuaranteedSolveRate = "hybrid_guaranteed_solve_rate"
        case totalElapsedSeconds = "total_elapsed_seconds"
        case sizeBreakdowns = "size_breakdowns"
    }
}

extension RubikMasteryReport {
    public func canonicalJSON() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        return String(decoding: data, as: UTF8.self)
    }

    public func markdownSummary() -> String {
        var lines: [String] = [
            "# Rubik Complete Mastery Report (seed=\(seed))",
            "",
            "- Total cubes: \(totalVerifiedSolvedCount)/\(totalCubes)",
            "- Neural-Only solve rate: \(String(format: "%.1f%%", neuralOnlySolveRate * 100.0)) (\(neuralOnlySolvedCount)/\(totalCubes))",
            "- Complete/Hybrid guaranteed solve rate: \(String(format: "%.1f%%", rubikCompleteSolveRate * 100.0)) (\(totalVerifiedSolvedCount)/\(totalCubes))",
            "- Complete fallback solves: \(completeFallbackSolvedCount)",
            "- Elapsed seconds: \(String(format: "%.3f", totalElapsedSeconds))",
            "",
            "| Size | Depth | Cubes | Neural-Only | Complete/Hybrid | Avg Len | Max Len | Avg ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in sizeBreakdowns {
            let nPct = String(format: "%.1f%%", row.neuralOnlySolveRate * 100.0)
            let cPct = String(format: "%.1f%%", row.rubikCompleteSolveRate * 100.0)
            let avgL = String(format: "%.1f", row.meanSolutionLength)
            let avgM = String(format: "%.2f", row.meanMsPerCube)
            lines.append("| \(row.label) | \(row.scrambleDepth) | \(row.cubeCount) | \(nPct) | \(cPct) | \(avgL) | \(row.maxSolutionLength) | \(avgM) |")
        }
        return lines.joined(separator: "\n")
    }
}

public enum RubikCompleteMasteryCore {
    public static let defaultSeed: UInt64 = 20_261_203

    public static func warmUpTables() {
        _ = RubikCube2x2.backwardTableDepthFive
        _ = Cube3x3KociembaTables.shared
        _ = Cube4x4Tables.shared
        _ = Cube5x5Tables.shared
    }

    public static func generateScrambleSuite(
        seed: UInt64 = defaultSeed,
        cubesPerSize: Int = 25
    ) -> [RubikCubeScrambleCase] {
        var rng = EnvRNG(seed: seed)
        let count = max(0, cubesPerSize)
        var cases: [RubikCubeScrambleCase] = []
        cases.reserveCapacity(count * RubikCubeSize.allCases.count)
        for size in RubikCubeSize.allCases {
            let depth = size.defaultStressScrambleDepth
            for idx in 0 ..< count {
                cases.append(makeScrambleCase(size: size, depth: depth, index: idx, using: &rng))
            }
        }
        return cases
    }

    public static func generate100CubeSuite(seed: UInt64 = defaultSeed) -> [RubikCubeScrambleCase] {
        generateScrambleSuite(seed: seed, cubesPerSize: 25)
    }

    public static func solveComplete(
        size: RubikCubeSize,
        stickers: [UInt8]
    ) throws(CubeSearchError) -> CubeSolveResult {
        switch size {
        case .two:
            return try RubikCube2x2(stickers: stickers).solveOptimal(maxDepth: 11, maxNodes: 5_000_000)
        case .three:
            return try RubikCube(stickers: stickers).solveTwoPhase(targetLength: 22, maxNodes: 2_000_000)
        case .four:
            return try solve4x4WithParityFallback(stickers: stickers)
        case .five:
            return try solve5x5WithFallback(stickers: stickers)
        }
    }

    public static func solveAndVerifyCase(
        _ item: RubikCubeScrambleCase
    ) throws(CubeSearchError) -> RubikCaseSolveRecord {
        let clock = ContinuousClock()
        let start = clock.now
        let solved = try solveComplete(size: item.size, stickers: item.stickers)
        let elapsed = elapsedSeconds(since: start, on: clock)
        let verified = verifyReplay(size: item.size, stickers: item.stickers, moves: solved.moves)
        guard verified else {
            throw .verificationFailed("replay verification failed for \(item.id)")
        }
        return RubikCaseSolveRecord(
            item: item,
            solutionMoves: solved.moves,
            replayVerified: verified,
            mode: .completeDirect,
            metrics: RubikSolveMetrics(
                completeNodesExpanded: solved.nodesExpanded,
                elapsedSeconds: elapsed))
    }

    public static func run100CubeMastery(
        seed: UInt64 = defaultSeed,
        cubesPerSize: Int = 25
    ) throws(CubeSearchError) -> RubikMasteryReport {
        warmUpTables()
        let clock = ContinuousClock()
        let start = clock.now
        let cases = generateScrambleSuite(seed: seed, cubesPerSize: cubesPerSize)
        var records: [RubikCaseSolveRecord] = []
        records.reserveCapacity(cases.count)
        for item in cases {
            records.append(try solveAndVerifyCase(item))
        }
        return buildReport(
            seed: seed,
            records: records,
            totalElapsedSeconds: elapsedSeconds(since: start, on: clock))
    }
}

extension RubikCompleteMasteryCore {
    public static func verifyReplay(
        size: RubikCubeSize,
        stickers: [UInt8],
        moves: [Int]
    ) -> Bool {
        switch size {
        case .two:
            guard let cube = try? RubikCube2x2(stickers: stickers) else { return false }
            return replayEnvironment(cube, moves: moves)
        case .three:
            guard let cube = try? RubikCube(stickers: stickers) else { return false }
            return replayEnvironment(cube, moves: moves)
        case .four:
            guard let cube = try? RubikCube4x4(stickers: stickers) else { return false }
            return replayEnvironment(cube, moves: moves)
        case .five:
            guard let cube = try? RubikCube5x5(stickers: stickers) else { return false }
            return replayEnvironment(cube, moves: moves)
        }
    }

    private static func replayEnvironment<Environment: TaskEnvironment>(
        _ initial: Environment,
        moves: [Int]
    ) -> Bool {
        var cursor = initial
        for move in moves {
            guard (try? cursor.step(move)) != nil else { return false }
        }
        return cursor.outcome == .solved
    }

    public static func buildReport(
        seed: UInt64,
        records: [RubikCaseSolveRecord],
        totalElapsedSeconds: Double
    ) -> RubikMasteryReport {
        var breakdowns: [RubikSizeMasteryStats] = []
        for size in RubikCubeSize.allCases {
            let group = records.filter { $0.size == size }
            if group.isEmpty { continue }
            breakdowns.append(aggregateSizeStats(size: size, records: group))
        }
        let total = records.count
        let neuralCount = records.filter(\.solvedByNeuralOnly).count
        let fallbackCount = records.filter(\.solvedByCompleteFallback).count
        let verifiedCount = records.filter(\.replayVerified).count
        let denom = Double(max(1, total))
        let completeRate = Double(verifiedCount) / denom
        return RubikMasteryReport(
            schemaVersion: 1,
            seed: seed,
            totalCubes: total,
            neuralOnlySolvedCount: neuralCount,
            completeFallbackSolvedCount: fallbackCount,
            totalVerifiedSolvedCount: verifiedCount,
            neuralOnlySolveRate: Double(neuralCount) / denom,
            rubikCompleteSolveRate: completeRate,
            hybridGuaranteedSolveRate: completeRate,
            totalElapsedSeconds: max(0, totalElapsedSeconds),
            sizeBreakdowns: breakdowns)
    }

    public static func elapsedSeconds(
        since start: ContinuousClock.Instant,
        on clock: ContinuousClock
    ) -> Double {
        let d = start.duration(to: clock.now)
        return max(0, Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18)
    }
}

extension RubikCompleteMasteryCore {
    private static func makeScrambleCase(
        size: RubikCubeSize,
        depth: Int,
        index: Int,
        using rng: inout EnvRNG
    ) -> RubikCubeScrambleCase {
        let id = "\(size.label)_d\(depth)_\(String(format: "%02d", index))"
        switch size {
        case .two:
            let (cube, moves) = RubikCube2x2.scramble(depth: depth, using: &rng)
            return RubikCubeScrambleCase(id: id, size: size, scrambleDepth: depth, scrambleMoves: moves, stickers: cube.observation)
        case .three:
            let (cube, moves) = RubikCube.scramble(depth: depth, using: &rng)
            return RubikCubeScrambleCase(id: id, size: size, scrambleDepth: depth, scrambleMoves: moves, stickers: cube.observation)
        case .four:
            let (cube, moves) = RubikCube4x4.scramble(depth: depth, using: &rng)
            return RubikCubeScrambleCase(id: id, size: size, scrambleDepth: depth, scrambleMoves: moves, stickers: cube.observation)
        case .five:
            let (cube, moves) = RubikCube5x5.scramble(depth: depth, using: &rng)
            return RubikCubeScrambleCase(id: id, size: size, scrambleDepth: depth, scrambleMoves: moves, stickers: cube.observation)
        }
    }

    private static func solve4x4WithParityFallback(stickers: [UInt8]) throws(CubeSearchError) -> CubeSolveResult {
        let cube = try RubikCube4x4(stickers: stickers)
        return try solveWithShiftRetry(
            primary: { try cube.solveReduction(maxTotalLength: 256) },
            probeNames: ["Rw", "Uw", "Fw", "Rw'", "Uw'", "Fw'"],
            shiftedSolve: { move in
                var shifted = cube
                shifted.apply(move)
                return try? shifted.solveReduction(maxTotalLength: 256)
            })
    }

    private static func solve5x5WithFallback(stickers: [UInt8]) throws(CubeSearchError) -> CubeSolveResult {
        let cube = try RubikCube5x5(stickers: stickers)
        return try solveWithShiftRetry(
            primary: { try cube.solveReduction(maxTotalLength: 250) },
            probeNames: ["U", "R", "F", "Rw", "Uw", "Fw"],
            shiftedSolve: { move in
                var shifted = cube
                shifted.apply(move)
                return try? shifted.solveReduction(maxTotalLength: 250)
            })
    }

    private static func solveWithShiftRetry(
        primary: () throws -> CubeSolveResult,
        probeNames: [String],
        shiftedSolve: (Int) -> CubeSolveResult?
    ) throws(CubeSearchError) -> CubeSolveResult {
        do {
            return try primary()
        } catch CubeSearchError.unsolvableState {
            for name in probeNames {
                guard let move = CubeGeometry.obtmAction(name), let inner = shiftedSolve(move) else { continue }
                let combined = CubeMoveNormalizer.normalizeOBTM([move] + inner.moves)
                return CubeSolveResult(
                    moves: combined,
                    isExactOptimal: false,
                    lowerBound: 0,
                    nodesExpanded: inner.nodesExpanded + 1,
                    elapsedSeconds: inner.elapsedSeconds)
            }
            throw .unsolvableState
        } catch let searchError as CubeSearchError {
            throw searchError
        } catch {
            throw .verificationFailed(error.localizedDescription)
        }
    }

    private static func aggregateSizeStats(
        size: RubikCubeSize,
        records: [RubikCaseSolveRecord]
    ) -> RubikSizeMasteryStats {
        let count = records.count
        let denom = Double(max(1, count))
        let neuralCount = records.filter(\.solvedByNeuralOnly).count
        let fallbackCount = records.filter(\.solvedByCompleteFallback).count
        let verifiedCount = records.filter(\.replayVerified).count
        let solvedLengths = records.filter(\.replayVerified).map { $0.solutionMoves.count }
        let meanLen = solvedLengths.isEmpty ? 0 : Double(solvedLengths.reduce(0, +)) / Double(solvedLengths.count)
        let maxLen = solvedLengths.max() ?? 0
        let meanNeuralNodes = Double(records.reduce(0) { $0 + $1.neuralNodesExpanded }) / denom
        let meanCompleteNodes = Double(records.reduce(0) { $0 + $1.completeNodesExpanded }) / denom
        let meanMs = records.reduce(0.0) { $0 + $1.elapsedSeconds } * 1000.0 / denom
        let completeRate = Double(verifiedCount) / denom
        return RubikSizeMasteryStats(
            size: size,
            label: size.label,
            scrambleDepth: records.first?.scrambleDepth ?? size.defaultStressScrambleDepth,
            cubeCount: count,
            neuralOnlySolvedCount: neuralCount,
            completeFallbackSolvedCount: fallbackCount,
            totalVerifiedSolvedCount: verifiedCount,
            neuralOnlySolveRate: Double(neuralCount) / denom,
            rubikCompleteSolveRate: completeRate,
            hybridGuaranteedSolveRate: completeRate,
            meanSolutionLength: meanLen,
            maxSolutionLength: maxLen,
            meanNeuralNodes: meanNeuralNodes,
            meanCompleteNodes: meanCompleteNodes,
            meanMsPerCube: meanMs)
    }
}
