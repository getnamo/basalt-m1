import Foundation

public enum ExternalBenchmarkSuiteKind: String, CaseIterable, Sendable, Codable {
    case lichessPuzzles = "lichess_puzzles"
    case stockfishSPRT = "stockfish_sprt"
    case openSpielChess = "openspiel_chess"
    case scanDXP = "scan_dxp"
    case ludiiOOD = "ludii_ood"
    case deepCubeA = "deepcubea_3x3"
    case wcaDeepScramble = "wca_deep_scramble"
    case lightZero = "lightzero"
    case pgx = "pgx"
    case aiGamestore = "ai_gamestore"
}

public struct GauntletMetricsExtras: Sendable, Codable, Equatable {
    public var pentanomialCounts: [Int]?
    public var acpl: Double?
    public var meanNodes: Double
    public var meanMsPerMove: Double

    public init(
        pentanomialCounts: [Int]? = nil,
        acpl: Double? = nil,
        meanNodes: Double = 0,
        meanMsPerMove: Double = 0
    ) {
        self.pentanomialCounts = pentanomialCounts
        self.acpl = acpl
        self.meanNodes = meanNodes
        self.meanMsPerMove = meanMsPerMove
    }
}

public struct GauntletScoreRecord: Sendable, Codable, Equatable {
    public let wins: Int
    public let draws: Int
    public let losses: Int
    public let eloDelta: Double
    public let eloError95: Double
    public var extras: GauntletMetricsExtras

    public var totalGames: Int { wins + draws + losses }

    public var scoreRate: Double {
        let total = max(1, totalGames)
        return (Double(wins) + 0.5 * Double(draws)) / Double(total)
    }

    public var ci95Lower: Double { eloDelta - eloError95 }
    public var ci95Upper: Double { eloDelta + eloError95 }

    public init(
        wins: Int,
        draws: Int,
        losses: Int,
        eloDelta: Double,
        eloError95: Double,
        extras: GauntletMetricsExtras = GauntletMetricsExtras()
    ) {
        self.wins = wins
        self.draws = draws
        self.losses = losses
        self.eloDelta = eloDelta
        self.eloError95 = eloError95
        self.extras = extras
    }
}

public struct SPRTConfig: Sendable, Codable, Equatable {
    public let elo0: Double
    public let elo1: Double
    public let alpha: Double
    public let beta: Double
    public let usePentanomial: Bool

    public init(
        elo0: Double = 0.0,
        elo1: Double = 10.0,
        alpha: Double = 0.05,
        beta: Double = 0.05,
        usePentanomial: Bool = true
    ) {
        self.elo0 = elo0
        self.elo1 = elo1
        self.alpha = min(0.49, max(1e-6, alpha))
        self.beta = min(0.49, max(1e-6, beta))
        self.usePentanomial = usePentanomial
    }
}

public enum SPRTStatus: String, Sendable, Codable, Equatable {
    case continueRunning = "continue"
    case acceptedH1 = "H1"
    case rejectedH0 = "H0"
}

public struct SPRTResult: Sendable, Codable, Equatable {
    public let llr: Double
    public let lowerBound: Double
    public let upperBound: Double
    public let status: SPRTStatus
    public let eloDelta: Double
    public let eloError95: Double
    public let ci95Within15: Bool

    public init(
        llr: Double,
        lowerBound: Double,
        upperBound: Double,
        status: SPRTStatus,
        eloDelta: Double,
        eloError95: Double
    ) {
        self.llr = llr
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.status = status
        self.eloDelta = eloDelta
        self.eloError95 = eloError95
        self.ci95Within15 = eloError95 <= 15.0
    }
}

public enum SPRTCalculator {
    public static func logisticScore(eloDelta: Double) -> Double {
        1.0 / (1.0 + pow(10.0, -eloDelta / 400.0))
    }

    public static func eloFromScore(_ score: Double) -> Double {
        let clamped = min(1.0 - 1e-6, max(1e-6, score))
        return -400.0 * log10(1.0 / clamped - 1.0)
    }

    public static func computeACPL(centipawnLosses: [Double], cap: Double = 1000.0) -> Double {
        guard !centipawnLosses.isEmpty else { return 0 }
        let clampedSum = centipawnLosses.reduce(0.0) { acc, v in
            acc + min(cap, max(0.0, v))
        }
        return clampedSum / Double(centipawnLosses.count)
    }

    public static func evaluateTrinomial(
        wins: Int,
        draws: Int,
        losses: Int,
        config: SPRTConfig = SPRTConfig()
    ) -> SPRTResult {
        let n = max(1, wins + draws + losses)
        let w = Double(max(0, wins)) / Double(n)
        let d = Double(max(0, draws)) / Double(n)
        let l = Double(max(0, losses)) / Double(n)
        let score = w + 0.5 * d
        let variance = max(1e-6, w * pow(1.0 - score, 2) + d * pow(0.5 - score, 2) + l * pow(0.0 - score, 2))
        let stdErr = sqrt(variance / Double(n))
        let s0 = logisticScore(eloDelta: config.elo0)
        let s1 = logisticScore(eloDelta: config.elo1)
        let llr = Double(n) * ((score - s0) * (score - s0) - (score - s1) * (score - s1)) / (2.0 * variance)
        return buildResult(llr: llr, score: score, scoreStdErr: stdErr, config: config)
    }

    public static func evaluatePentanomial(
        counts: [Int],
        config: SPRTConfig = SPRTConfig()
    ) -> SPRTResult {
        let normalized = (0 ..< 5).map { Double(max(0, $0 < counts.count ? counts[$0] : 0)) }
        let pairs = max(1.0, normalized.reduce(0, +))
        let vals = [0.0, 0.25, 0.5, 0.75, 1.0]
        var meanScore = 0.0
        for i in 0 ..< 5 { meanScore += (normalized[i] / pairs) * vals[i] }
        var variance = 0.0
        for i in 0 ..< 5 { variance += (normalized[i] / pairs) * pow(vals[i] - meanScore, 2) }
        let safeVar = max(1e-6, variance)
        let stdErr = sqrt(safeVar / pairs)
        let s0 = logisticScore(eloDelta: config.elo0)
        let s1 = logisticScore(eloDelta: config.elo1)
        let llr = pairs * ((meanScore - s0) * (meanScore - s0) - (meanScore - s1) * (meanScore - s1)) / (2.0 * safeVar)
        return buildResult(llr: llr, score: meanScore, scoreStdErr: stdErr, config: config)
    }

    private static func buildResult(
        llr: Double,
        score: Double,
        scoreStdErr: Double,
        config: SPRTConfig
    ) -> SPRTResult {
        let lower = log(config.beta / (1.0 - config.alpha))
        let upper = log((1.0 - config.beta) / config.alpha)
        let status: SPRTStatus = llr >= upper ? .acceptedH1 : (llr <= lower ? .rejectedH0 : .continueRunning)
        let elo = eloFromScore(score)
        let eloHigh = eloFromScore(min(1.0 - 1e-6, score + 1.96 * scoreStdErr))
        let eloLow = eloFromScore(max(1e-6, score - 1.96 * scoreStdErr))
        let halfWidth = 0.5 * (eloHigh - eloLow)
        return SPRTResult(
            llr: llr, lowerBound: lower, upperBound: upper,
            status: status, eloDelta: elo, eloError95: halfWidth)
    }
}

public struct ComputeScalingPoint: Sendable, Codable, Equatable {
    public let simulations: Int
    public let primaryRate: Double
    public var eloEstimate: Double?
    public var eloError95: Double?
    public var acpl: Double?
    public var msPerMove: Double
    public var neuralOnlySolveRate: Double?
    public var verifiedCompleteSolveRate: Double?

    enum CodingKeys: String, CodingKey {
        case simulations, acpl
        case primaryRate = "primary_rate"
        case eloEstimate = "elo_estimate"
        case eloError95 = "elo_error_95"
        case msPerMove = "ms_per_move"
        case neuralOnlySolveRate = "neural_only_solve_rate"
        case verifiedCompleteSolveRate = "verified_complete_solve_rate"
    }

    public init(
        simulations: Int,
        primaryRate: Double,
        msPerMove: Double = 0,
        eloEstimate: Double? = nil,
        eloError95: Double? = nil,
        acpl: Double? = nil
    ) {
        self.simulations = simulations
        self.primaryRate = primaryRate
        self.msPerMove = msPerMove
        self.eloEstimate = eloEstimate
        self.eloError95 = eloError95
        self.acpl = acpl
    }

    public func withRubikRates(neuralOnly: Double, verifiedComplete: Double) -> ComputeScalingPoint {
        var copy = self
        copy.neuralOnlySolveRate = neuralOnly
        copy.verifiedCompleteSolveRate = verifiedComplete
        return copy
    }
}

public struct RubikTrackMetrics: Sendable, Codable, Equatable {
    public static let kociembaDeepCubeABaselineLength = 21.5

    public let mode: String
    public let cubeCount: Int
    public let solvedCount: Int
    public let solveRate: Double
    public let meanLength: Double
    public let lengthVsKociemba: Double
    public let meanExpandedNodes: Double
    public let meanMsPerCube: Double

    enum CodingKeys: String, CodingKey {
        case mode
        case cubeCount = "cube_count"
        case solvedCount = "solved_count"
        case solveRate = "solve_rate"
        case meanLength = "mean_length"
        case lengthVsKociemba = "length_vs_kociemba"
        case meanExpandedNodes = "mean_expanded_nodes"
        case meanMsPerCube = "mean_ms_per_cube"
    }

    public init(
        mode: String,
        cubeCount: Int,
        solvedCount: Int,
        meanLength: Double,
        meanExpandedNodes: Double,
        meanMsPerCube: Double
    ) {
        self.mode = mode
        self.cubeCount = cubeCount
        self.solvedCount = solvedCount
        self.solveRate = cubeCount > 0 ? Double(solvedCount) / Double(cubeCount) : 0
        self.meanLength = meanLength
        self.lengthVsKociemba = meanLength / Self.kociembaDeepCubeABaselineLength
        self.meanExpandedNodes = meanExpandedNodes
        self.meanMsPerCube = meanMsPerCube
    }
}

public struct RubikExternalReport: Sendable, Codable, Equatable {
    public let benchmarkName: String
    public let neuralOnly: RubikTrackMetrics
    public let verifiedComplete: RubikTrackMetrics

    enum CodingKeys: String, CodingKey {
        case benchmarkName = "benchmark_name"
        case neuralOnly = "neural_only"
        case verifiedComplete = "verified_complete"
    }

    public init(benchmarkName: String, neuralOnly: RubikTrackMetrics, verifiedComplete: RubikTrackMetrics) {
        self.benchmarkName = benchmarkName
        self.neuralOnly = neuralOnly
        self.verifiedComplete = verifiedComplete
    }
}

public struct ExternalTrajectoryParityReport: Sendable, Codable, Equatable {
    public let environment: String
    public let referenceEngine: String
    public let totalTrajectories: Int
    public let totalSteps: Int
    public let mismatchedSteps: Int
    public var firstMismatchStep: Int?
    public let passed: Bool

    enum CodingKeys: String, CodingKey {
        case environment, passed
        case referenceEngine = "reference_engine"
        case totalTrajectories = "total_trajectories"
        case totalSteps = "total_steps"
        case mismatchedSteps = "mismatched_steps"
        case firstMismatchStep = "first_mismatch_step"
    }

    public init(
        environment: String,
        referenceEngine: String,
        totalTrajectories: Int,
        totalSteps: Int,
        mismatchedSteps: Int,
        minimumRequiredSteps: Int = 10_000
    ) {
        self.environment = environment
        self.referenceEngine = referenceEngine
        self.totalTrajectories = totalTrajectories
        self.totalSteps = totalSteps
        self.mismatchedSteps = mismatchedSteps
        self.passed = totalSteps >= minimumRequiredSteps && mismatchedSteps == 0
    }
}

public struct ExternalBenchmarkSuiteReport: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let suite: ExternalBenchmarkSuiteKind
    public let trainEvalOverlapCount: Int
    public let scalingCurve: [ComputeScalingPoint]
    public var gauntlet: GauntletScoreRecord?
    public var sprt: SPRTResult?
    public var rubikReport: RubikExternalReport?
    public var parity: ExternalTrajectoryParityReport?
    public let notes: [String]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case suite, gauntlet, sprt, parity, notes
        case trainEvalOverlapCount = "train_eval_overlap_count"
        case scalingCurve = "scaling_curve"
        case rubikReport = "rubik_report"
    }

    public init(
        suite: ExternalBenchmarkSuiteKind,
        trainEvalOverlapCount: Int = 0,
        scalingCurve: [ComputeScalingPoint] = [],
        notes: [String] = []
    ) {
        self.schemaVersion = 1
        self.suite = suite
        self.trainEvalOverlapCount = trainEvalOverlapCount
        self.scalingCurve = scalingCurve
        self.notes = notes
    }
}
