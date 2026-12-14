import BasaltEnvs
import Foundation

public struct ChessCorpusGuardrailConfig: Sendable, Codable, Equatable {
    public var quietThresholdCp: Float
    public var quietFractionRange: ClosedRange<Double>
    public var endgameDistanceRange: ClosedRange<Int>
    public var endgameFractionRange: ClosedRange<Double>
    public var materialInversionThresholdCp: Float
    public var minWinningEvalForInversionCp: Float
    public var minWinningOutcomeForInversion: Float
    public var allowTacticalInValueSplit: Bool
    public var maxQuietAbsEvalCp: Float

    public init(
        quietThresholdCp: Float = 65.0,
        quietFractionRange: ClosedRange<Double> = 0.85 ... 0.90,
        endgameDistanceRange: ClosedRange<Int> = 6 ... 50,
        endgameFractionRange: ClosedRange<Double> = 0.10 ... 0.15,
        materialInversionThresholdCp: Float = 250.0,
        allowTacticalInValueSplit: Bool = false
    ) {
        self.quietThresholdCp = max(0, quietThresholdCp)
        self.quietFractionRange = quietFractionRange
        self.endgameDistanceRange = endgameDistanceRange
        self.endgameFractionRange = endgameFractionRange
        self.materialInversionThresholdCp = max(0, materialInversionThresholdCp)
        self.minWinningEvalForInversionCp = 150.0
        self.minWinningOutcomeForInversion = 0.75
        self.allowTacticalInValueSplit = allowTacticalInValueSplit
        self.maxQuietAbsEvalCp = 5000.0
    }
}

public enum ChessCorpusViolation: String, Sendable, Codable, Equatable, CaseIterable {
    case emptyDataset
    case quietFractionOutOfRange
    case endgameFractionOutOfRange
    case noisyPositionInValueSplit
    case composedMateStudyInValueSplit
    case materialInversionInValueSplit
    case tacticalContaminationInValueSplit
    case endgameMLHOutOfRange
    case endgameSupervisesValueHead
}

public struct ChessCorpusValidationReport: Sendable, Codable, Equatable {
    public let passed: Bool
    public let totalSamples: Int
    public let quietValueCount: Int
    public let endgameMLHCount: Int
    public let tacticalCount: Int
    public let quietFraction: Double
    public let endgameFraction: Double
    public let violations: [ChessCorpusViolation]
}

public struct ChessCorpusCurationResult: Sendable, Equatable {
    public let samples: [TaggedChessTrainingSample]
    public let validation: ChessCorpusValidationReport
    public let rejectedNoisyCount: Int
    public let rejectedComposedMateCount: Int
    public let rejectedMaterialInversionCount: Int
    public let rejectedKnownWinCount: Int
    public let rejectedExcessEndgameCount: Int
}

public enum ChessCorpusGuardrail {
    private enum RecordDisposition {
        case rejectedNoisy
        case rejectedComposed
        case rejectedMaterialInversion
        case rejectedKnownWin
        case quiet(TaggedChessTrainingSample)
        case endgame(TaggedChessTrainingSample)
    }

    public static func isMaterialInverted(
        record: ChessPositionRecord,
        config: ChessCorpusGuardrailConfig = ChessCorpusGuardrailConfig()
    ) -> Bool {
        guard let pos = try? Chess(fen: record.fen, isChess960: nil) else { return false }
        let defenderAdvantage = Float(-pos.materialCentipawns)
        guard defenderAdvantage > config.materialInversionThresholdCp else { return false }
        return record.evalCentipawns >= config.minWinningEvalForInversionCp
            || record.outcomeZ >= config.minWinningOutcomeForInversion
    }

    public static func validate(
        samples: [TaggedChessTrainingSample],
        config: ChessCorpusGuardrailConfig = ChessCorpusGuardrailConfig()
    ) -> ChessCorpusValidationReport {
        guard !samples.isEmpty else {
            return ChessCorpusValidationReport(
                passed: false, totalSamples: 0, quietValueCount: 0, endgameMLHCount: 0,
                tacticalCount: 0, quietFraction: 0, endgameFraction: 0, violations: [.emptyDataset])
        }
        var quietCount = 0
        var endgameCount = 0
        var tacticalCount = 0
        var violations: [ChessCorpusViolation] = []
        for sample in samples {
            validateSample(
                sample, config: config, quietCount: &quietCount,
                endgameCount: &endgameCount, tacticalCount: &tacticalCount, violations: &violations)
        }
        let total = Double(samples.count)
        let quietFraction = Double(quietCount) / total
        let endgameFraction = Double(endgameCount) / total
        if !config.quietFractionRange.contains(quietFraction) {
            appendUnique(.quietFractionOutOfRange, to: &violations)
        }
        if !config.endgameFractionRange.contains(endgameFraction) {
            appendUnique(.endgameFractionOutOfRange, to: &violations)
        }
        return ChessCorpusValidationReport(
            passed: violations.isEmpty,
            totalSamples: samples.count,
            quietValueCount: quietCount,
            endgameMLHCount: endgameCount,
            tacticalCount: tacticalCount,
            quietFraction: quietFraction,
            endgameFraction: endgameFraction,
            violations: violations
        )
    }

    public static func curate(
        _ records: [ChessPositionRecord],
        config: ChessCorpusGuardrailConfig = ChessCorpusGuardrailConfig()
    ) -> ChessCorpusCurationResult {
        var quietSamples: [TaggedChessTrainingSample] = []
        var endgamePool: [TaggedChessTrainingSample] = []
        var rejectedNoisy = 0
        var rejectedComposed = 0
        var rejectedInversion = 0
        var rejectedKnownWin = 0
        for record in records {
            switch classify(record, config: config) {
            case .rejectedNoisy: rejectedNoisy += 1
            case .rejectedComposed: rejectedComposed += 1
            case .rejectedMaterialInversion: rejectedInversion += 1
            case .rejectedKnownWin: rejectedKnownWin += 1
            case .quiet(let sample): quietSamples.append(sample)
            case .endgame(let sample): endgamePool.append(sample)
            }
        }
        let keptEndgameCount = cappedEndgameCount(
            poolCount: endgamePool.count, quietCount: quietSamples.count,
            maxFraction: config.endgameFractionRange.upperBound)
        let keptEndgame = Array(endgamePool.prefix(keptEndgameCount))
        let combined = quietSamples + keptEndgame
        let validation = validate(samples: combined, config: config)
        return ChessCorpusCurationResult(
            samples: combined,
            validation: validation,
            rejectedNoisyCount: rejectedNoisy,
            rejectedComposedMateCount: rejectedComposed,
            rejectedMaterialInversionCount: rejectedInversion,
            rejectedKnownWinCount: rejectedKnownWin,
            rejectedExcessEndgameCount: endgamePool.count - keptEndgame.count
        )
    }
}

extension ChessCorpusGuardrail {
    private static func classify(
        _ record: ChessPositionRecord,
        config: ChessCorpusGuardrailConfig
    ) -> RecordDisposition {
        if record.isComposedMateStudy { return .rejectedComposed }
        guard record.evalCentipawns.isFinite,
              record.qSearchCentipawns.isFinite,
              record.outcomeZ.isFinite else { return .rejectedNoisy }
        if isMaterialInverted(record: record, config: config) { return .rejectedMaterialInversion }
        if let dtz = record.naturalEndgameDistance, config.endgameDistanceRange.contains(dtz) {
            return .endgame(TaggedChessTrainingSample(
                record: record, role: .movesLeftHead, phaseBucket: record.phaseBucket,
                valueWeight: 0.0, mlhWeight: 1.0, mlhTarget: Float(dtz)))
        }
        if record.absEvalQSearchDiff > config.quietThresholdCp { return .rejectedNoisy }
        if abs(record.evalCentipawns) >= config.maxQuietAbsEvalCp { return .rejectedKnownWin }
        return .quiet(TaggedChessTrainingSample(
            record: record, role: .valueAndWDL, phaseBucket: record.phaseBucket,
            valueWeight: 1.0, mlhWeight: 0.0, mlhTarget: 0.0))
    }

    private static func validateSample(
        _ sample: TaggedChessTrainingSample,
        config: ChessCorpusGuardrailConfig,
        quietCount: inout Int,
        endgameCount: inout Int,
        tacticalCount: inout Int,
        violations: inout [ChessCorpusViolation]
    ) {
        switch sample.role {
        case .valueAndWDL:
            quietCount += 1
            validateQuietValueSample(sample, config: config, violations: &violations)
        case .movesLeftHead:
            endgameCount += 1
            validateEndgameSample(sample, config: config, violations: &violations)
        case .tacticalPolicyValue:
            tacticalCount += 1
            if !config.allowTacticalInValueSplit {
                appendUnique(.tacticalContaminationInValueSplit, to: &violations)
            }
        }
    }

    private static func validateQuietValueSample(
        _ sample: TaggedChessTrainingSample,
        config: ChessCorpusGuardrailConfig,
        violations: inout [ChessCorpusViolation]
    ) {
        let rec = sample.record
        if !rec.evalCentipawns.isFinite || !rec.qSearchCentipawns.isFinite
            || !rec.outcomeZ.isFinite || rec.absEvalQSearchDiff > config.quietThresholdCp {
            appendUnique(.noisyPositionInValueSplit, to: &violations)
        }
        if rec.isComposedMateStudy {
            appendUnique(.composedMateStudyInValueSplit, to: &violations)
        }
        if isMaterialInverted(record: rec, config: config) {
            appendUnique(.materialInversionInValueSplit, to: &violations)
        }
    }

    private static func validateEndgameSample(
        _ sample: TaggedChessTrainingSample,
        config: ChessCorpusGuardrailConfig,
        violations: inout [ChessCorpusViolation]
    ) {
        let dtz = sample.record.naturalEndgameDistance ?? Int(sample.mlhTarget.rounded())
        if !config.endgameDistanceRange.contains(dtz) {
            appendUnique(.endgameMLHOutOfRange, to: &violations)
        }
        if sample.valueWeight != 0.0 || sample.mlhWeight <= 0.0 {
            appendUnique(.endgameSupervisesValueHead, to: &violations)
        }
    }

    private static func cappedEndgameCount(poolCount: Int, quietCount: Int, maxFraction: Double) -> Int {
        let clamped = min(0.99, max(0.0, maxFraction))
        guard clamped > 0 else { return 0 }
        guard quietCount > 0 else { return poolCount }
        let limit = Int(floor(Double(quietCount) * (clamped / (1.0 - clamped))))
        return min(poolCount, limit)
    }

    private static func appendUnique(_ violation: ChessCorpusViolation, to list: inout [ChessCorpusViolation]) {
        if !list.contains(violation) { list.append(violation) }
    }
}

public struct ChessSearchGuardrailConfig: Sendable, Codable, Equatable {
    public var minMidgameMaterialCorrelation: Double
    public var midgameBucketRange: ClosedRange<Int>
    public var requirePositiveMateSolveDelta: Bool
    public var requireZobristCycleDetection: Bool
    public var requireZugzwangSuppression: Bool

    public init(
        minMidgameMaterialCorrelation: Double = 0.75,
        midgameBucketRange: ClosedRange<Int> = 2 ... 6,
        requirePositiveMateSolveDelta: Bool = true,
        requireZobristCycleDetection: Bool = true,
        requireZugzwangSuppression: Bool = true
    ) {
        self.minMidgameMaterialCorrelation = min(1.0, max(-1.0, minMidgameMaterialCorrelation))
        self.midgameBucketRange = midgameBucketRange
        self.requirePositiveMateSolveDelta = requirePositiveMateSolveDelta
        self.requireZobristCycleDetection = requireZobristCycleDetection
        self.requireZugzwangSuppression = requireZugzwangSuppression
    }
}

public enum ChessSearchMovePolicy {
    public static func shouldSuppressNullMovePruning(position: Chess) -> Bool {
        position.isZugzwangProne || position.isChecked
    }

    public static func lateMoveReductionPlies(
        position: Chess,
        moveIndex: Int,
        depth: Int,
        givesCheck: Bool,
        isTactical: Bool
    ) -> Int {
        guard !position.isZugzwangProne, !givesCheck, !isTactical, depth >= 3, moveIndex >= 3 else {
            return 0
        }
        return min(depth - 1, 1 + moveIndex / 6)
    }

    public static func shouldRouteToProofNumberSearch(
        position: Chess,
        expectedMatePlies: Int? = nil
    ) -> Bool {
        if position.isZugzwangProne || position.pieceCount <= 12 { return true }
        return (expectedMatePlies ?? 0) >= 12
    }

    public static func detectsZobristCycle(
        position: Chess,
        ancestorHashes: borrowing Set<UInt64>
    ) -> Bool {
        ancestorHashes.contains(position.zobristHash)
    }

    public static func shouldPreserveLeafFromPruning(
        position: Chess,
        treeConfig: ProtocolTreeConfig = ProtocolTreeConfig()
    ) -> Bool {
        treeConfig.zugzwangSafePruning && position.isZugzwangProne
    }
}

public struct ChessMidgameCorrelationReport: Sendable, Codable, Equatable {
    public let environment: String
    public let sampleCount: Int
    public let pearsonRho: Double
    public let signAgreementRate: Double
    public let meanAbsoluteDeltaCp: Double
    public let passed: Bool
}

public struct ChessEndgameSearchDiagnostics: Sendable, Codable, Equatable {
    public let baselineSolveRate: Double
    public let upgradedSolveRate: Double
    public let solveRateDelta: Double
    public let mate6To50Total: Int
    public let mate6To50Solved: Int
    public let totalCyclesDetected: Int
    public let totalZugzwangGuardsTriggered: Int
    public let totalTTHits: Int
    public let nmpSuppressedCases: Int
    public let lmrSuppressedCases: Int
    public let pnsRoutedCases: Int
    public let passed: Bool
}

public struct ChessIssue1115GuardrailReport: Sendable, Codable, Equatable {
    public let corpusValidation: ChessCorpusValidationReport
    public let chessMidgame: ChessMidgameCorrelationReport
    public let chess960Midgame: ChessMidgameCorrelationReport?
    public let searchDiagnostics: ChessEndgameSearchDiagnostics
    public let overallPassed: Bool
}

public enum ChessEndgameGuardrail {
    public static func evaluateMidgameCorrelation(
        positions: [Chess],
        evaluator: ChessHalfKAv2FullThreatsEvaluator = ChessHalfKAv2FullThreatsEvaluator(),
        environment: String = "chess",
        config: ChessSearchGuardrailConfig = ChessSearchGuardrailConfig()
    ) -> ChessMidgameCorrelationReport {
        let pairs = positions.map { ($0, Double(evaluator.evaluateCentipawns(position: $0))) }
        return evaluateMidgameCorrelation(predictions: pairs, environment: environment, config: config)
    }

    public static func evaluateMidgameCorrelation(
        predictions: [(position: Chess, scoreCp: Double)],
        environment: String = "chess",
        config: ChessSearchGuardrailConfig = ChessSearchGuardrailConfig()
    ) -> ChessMidgameCorrelationReport {
        var preds: [Double] = []
        var mats: [Double] = []
        var signMatch = 0
        var absDiffSum = 0.0
        for (pos, predCp) in predictions where config.midgameBucketRange.contains(pos.phaseBucket) {
            let matCp = Double(pos.materialCentipawns)
            preds.append(predCp)
            mats.append(matCp)
            if (predCp >= 0 && matCp >= 0) || (predCp < 0 && matCp < 0) { signMatch += 1 }
            absDiffSum += abs(predCp - matCp)
        }
        let n = preds.count
        let rho = pearsonCorrelation(preds, mats)
        let agreement = n > 0 ? Double(signMatch) / Double(n) : 0.0
        let mae = n > 0 ? absDiffSum / Double(n) : 0.0
        return ChessMidgameCorrelationReport(
            environment: environment,
            sampleCount: n,
            pearsonRho: rho,
            signAgreementRate: agreement,
            meanAbsoluteDeltaCp: mae,
            passed: n >= 2 && rho >= config.minMidgameMaterialCorrelation
        )
    }

    public static func evaluateMidgameReport(
        environment: String,
        sampleCount: Int,
        reportedRho: Double,
        signAgreementRate: Double = 1.0,
        config: ChessSearchGuardrailConfig = ChessSearchGuardrailConfig()
    ) -> ChessMidgameCorrelationReport {
        let passed = sampleCount >= 2
            && reportedRho.isFinite
            && reportedRho >= config.minMidgameMaterialCorrelation
        return ChessMidgameCorrelationReport(
            environment: environment,
            sampleCount: sampleCount,
            pearsonRho: reportedRho,
            signAgreementRate: signAgreementRate,
            meanAbsoluteDeltaCp: 0.0,
            passed: passed
        )
    }

    public static func aggregateSearchDiagnostics(
        cases: [ChessMateBenchmarkCase],
        baseline: ChessMateHarnessSummary,
        upgraded: ChessMateHarnessSummary,
        config: ChessSearchGuardrailConfig = ChessSearchGuardrailConfig()
    ) -> ChessEndgameSearchDiagnostics {
        let tallies = tallySearchCases(cases: cases, upgraded: upgraded)
        let totalTTHits = upgraded.results.reduce(0) { $0 + $1.ttHits }
        let delta = upgraded.solveRate - baseline.solveRate
        let hasZugzwang = cases.contains { $0.isZugzwang }
        let passed = searchChecksPassed(
            delta: delta, upgraded: upgraded, hasZugzwang: hasZugzwang,
            pnsRouted: tallies.pnsRouted, config: config)
        return ChessEndgameSearchDiagnostics(
            baselineSolveRate: baseline.solveRate,
            upgradedSolveRate: upgraded.solveRate,
            solveRateDelta: delta,
            mate6To50Total: tallies.mate6To50Total,
            mate6To50Solved: tallies.mate6To50Solved,
            totalCyclesDetected: upgraded.totalCyclesDetected,
            totalZugzwangGuardsTriggered: upgraded.totalZugzwangGuards,
            totalTTHits: totalTTHits,
            nmpSuppressedCases: tallies.nmpSuppressed,
            lmrSuppressedCases: tallies.lmrSuppressed,
            pnsRoutedCases: tallies.pnsRouted,
            passed: passed
        )
    }

    public static func verify(
        corpus: ChessCorpusValidationReport,
        chessMidgame: ChessMidgameCorrelationReport,
        chess960Midgame: ChessMidgameCorrelationReport? = nil,
        searchDiagnostics: ChessEndgameSearchDiagnostics
    ) -> ChessIssue1115GuardrailReport {
        let chess960Ok = chess960Midgame?.passed ?? true
        let overall = corpus.passed && chessMidgame.passed && chess960Ok && searchDiagnostics.passed
        return ChessIssue1115GuardrailReport(
            corpusValidation: corpus,
            chessMidgame: chessMidgame,
            chess960Midgame: chess960Midgame,
            searchDiagnostics: searchDiagnostics,
            overallPassed: overall
        )
    }
}

extension ChessEndgameGuardrail {
    private struct SearchCaseTallies {
        var mate6To50Total = 0
        var mate6To50Solved = 0
        var nmpSuppressed = 0
        var lmrSuppressed = 0
        var pnsRouted = 0
    }

    private static func tallySearchCases(
        cases: [ChessMateBenchmarkCase],
        upgraded: ChessMateHarnessSummary
    ) -> SearchCaseTallies {
        var tallies = SearchCaseTallies()
        let resultById = Dictionary(uniqueKeysWithValues: upgraded.results.map { ($0.caseId, $0) })
        for item in cases {
            if (6 ... 50).contains(item.expectedMateIn) {
                tallies.mate6To50Total += 1
                if resultById[item.id]?.solved == true { tallies.mate6To50Solved += 1 }
            }
            guard let pos = try? Chess(fen: item.fen, isChess960: item.isChess960 ? true : nil) else { continue }
            if ChessSearchMovePolicy.shouldSuppressNullMovePruning(position: pos) || item.isZugzwang {
                tallies.nmpSuppressed += 1
            }
            let lmr = ChessSearchMovePolicy.lateMoveReductionPlies(
                position: pos, moveIndex: 5, depth: 6, givesCheck: false, isTactical: false)
            if lmr == 0 || item.isZugzwang { tallies.lmrSuppressed += 1 }
            if ChessSearchMovePolicy.shouldRouteToProofNumberSearch(
                position: pos, expectedMatePlies: 2 * item.expectedMateIn) {
                tallies.pnsRouted += 1
            }
        }
        return tallies
    }

    private static func searchChecksPassed(
        delta: Double,
        upgraded: ChessMateHarnessSummary,
        hasZugzwang: Bool,
        pnsRouted: Int,
        config: ChessSearchGuardrailConfig
    ) -> Bool {
        let deltaOk = !config.requirePositiveMateSolveDelta || delta > 0
        let cycleOk = !config.requireZobristCycleDetection || upgraded.totalCyclesDetected > 0
        let zugOk = !config.requireZugzwangSuppression || !hasZugzwang || upgraded.totalZugzwangGuards > 0
        return deltaOk && cycleOk && zugOk && pnsRouted > 0
    }

    private static func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        guard xs.count >= 2, xs.count == ys.count else { return 0 }
        let n = Double(xs.count)
        let mx = xs.reduce(0, +) / n
        let my = ys.reduce(0, +) / n
        var num = 0.0
        var vx = 0.0
        var vy = 0.0
        for (x, y) in zip(xs, ys) {
            let dx = x - mx
            let dy = y - my
            num += dx * dy
            vx += dx * dx
            vy += dy * dy
        }
        let denom = sqrt(vx * vy)
        return denom > 1e-12 ? num / denom : 0.0
    }
}
