import Foundation

public enum DataValuationMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case inRunShapley = "in_run_shapley"
    case betaShapley = "beta_shapley"
    case dataBanzhaf = "data_banzhaf"
    case leaveOneOut = "leave_one_out"
}

public struct GhostLinearShape: Sendable, Equatable {
    public var tokens: Int
    public var inDim: Int
    public var outDim: Int

    public init(tokens: Int, inDim: Int, outDim: Int) {
        self.tokens = tokens
        self.inDim = inDim
        self.outDim = outDim
    }
}

public struct DataValuationEntry: Sendable, Codable, Equatable {
    public var index: Int
    public var score: Double
    public var stepCount: Int
    public var label: String?
    public var pruned: Bool

    public init(
        index: Int,
        score: Double,
        stepCount: Int = 0,
        label: String? = nil,
        pruned: Bool = false
    ) {
        self.index = index
        self.score = score
        self.stepCount = stepCount
        self.label = label
        self.pruned = pruned
    }
}

public struct DataValuationRequest: Sendable, Codable, Equatable {
    public var method: DataValuationMethod = .inRunShapley
    public var datasetPath: String?
    public var validationPath: String?
    public var samples: [String]?
    public var validationSamples: [String]?
    public var pairs: [PreferencePair]?
    public var validationPairs: [PreferencePair]?
    public var game: InlineCoalitionGameSpec?
    public var validationFraction: Double = 0.2
    public var pruneBottomFraction: Double = 0.0
    public var betaAlpha: Double = 4.0
    public var betaBeta: Double = 1.0
    public var iterations: Int = 1
    public var learningRate: Float = 1e-4
    public var maxSeqLen: Int = 512
    public var seed: UInt64 = 42
    public var outputPath: String?
    public var topK: Int?

    public init(
        method: DataValuationMethod = .inRunShapley,
        pruneBottomFraction: Double = 0.0,
        validationFraction: Double = 0.2,
        betaAlpha: Double = 4.0,
        betaBeta: Double = 1.0
    ) {
        self.method = method
        self.pruneBottomFraction = pruneBottomFraction
        self.validationFraction = validationFraction
        self.betaAlpha = betaAlpha
        self.betaBeta = betaBeta
    }

    private enum CodingKeys: String, CodingKey {
        case method, datasetPath, validationPath, samples, validationSamples
        case pairs, validationPairs, game, validationFraction, pruneBottomFraction
        case betaAlpha, betaBeta, iterations, learningRate, maxSeqLen, seed, outputPath, topK
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decodeIfPresent(DataValuationMethod.self, forKey: .method) ?? .inRunShapley
        datasetPath = try c.decodeIfPresent(String.self, forKey: .datasetPath)
        validationPath = try c.decodeIfPresent(String.self, forKey: .validationPath)
        samples = try c.decodeIfPresent([String].self, forKey: .samples)
        validationSamples = try c.decodeIfPresent([String].self, forKey: .validationSamples)
        pairs = try c.decodeIfPresent([PreferencePair].self, forKey: .pairs)
        validationPairs = try c.decodeIfPresent([PreferencePair].self, forKey: .validationPairs)
        game = try c.decodeIfPresent(InlineCoalitionGameSpec.self, forKey: .game)
        validationFraction = try c.decodeIfPresent(Double.self, forKey: .validationFraction) ?? 0.2
        pruneBottomFraction = try c.decodeIfPresent(Double.self, forKey: .pruneBottomFraction) ?? 0.0
        betaAlpha = try c.decodeIfPresent(Double.self, forKey: .betaAlpha) ?? 4.0
        betaBeta = try c.decodeIfPresent(Double.self, forKey: .betaBeta) ?? 1.0
        iterations = try c.decodeIfPresent(Int.self, forKey: .iterations) ?? 1
        learningRate = try c.decodeIfPresent(Float.self, forKey: .learningRate) ?? 1e-4
        maxSeqLen = try c.decodeIfPresent(Int.self, forKey: .maxSeqLen) ?? 512
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        outputPath = try c.decodeIfPresent(String.self, forKey: .outputPath)
        topK = try c.decodeIfPresent(Int.self, forKey: .topK)
    }

    public func validate() throws(BasaltError) {
        try DataValuationCore.validatePruneFraction(pruneBottomFraction)
        guard validationFraction.isFinite, validationFraction > 0.0, validationFraction <= 0.9 else {
            throw .invalidRequestStructure(details: "data_valuation: validationFraction must be finite and in (0, 0.9]")
        }
        guard betaAlpha.isFinite, betaAlpha > 0.0, betaAlpha <= 1000.0 else {
            throw .invalidRequestStructure(details: "data_valuation: betaAlpha must be finite and in (0, 1000]")
        }
        guard betaBeta.isFinite, betaBeta > 0.0, betaBeta <= 1000.0 else {
            throw .invalidRequestStructure(details: "data_valuation: betaBeta must be finite and in (0, 1000]")
        }
        guard (1 ... 1000).contains(iterations) else {
            throw .invalidRequestStructure(details: "data_valuation: iterations must be in 1...1000")
        }
        guard learningRate.isFinite, learningRate > 0, learningRate <= 1.0 else {
            throw .invalidRequestStructure(details: "data_valuation: learningRate must be finite and in (0, 1]")
        }
        guard (16 ... 32_768).contains(maxSeqLen) else {
            throw .invalidRequestStructure(details: "data_valuation: maxSeqLen must be in 16...32768")
        }
        if let topK, !(1 ... 10_000).contains(topK) {
            throw .invalidRequestStructure(details: "data_valuation: topK must be in 1...10000")
        }
        if let game {
            try game.validate()
        }
    }
}

public struct DataValuationReport: Sendable, Codable, Equatable {
    public var method: DataValuationMethod
    public var sampleCount: Int
    public var validationCount: Int
    public var prunedCount: Int
    public var keptIndices: [Int]
    public var prunedIndices: [Int]
    public var entries: [DataValuationEntry]
    public var meanScore: Double
    public var minScore: Double
    public var maxScore: Double
    public var zeroNormSteps: Int
    public var outputPath: String?

    public init(
        method: DataValuationMethod,
        sampleCount: Int,
        validationCount: Int,
        keptIndices: [Int],
        prunedIndices: [Int],
        entries: [DataValuationEntry]
    ) {
        self.method = method
        self.sampleCount = sampleCount
        self.validationCount = validationCount
        self.prunedCount = prunedIndices.count
        self.keptIndices = keptIndices
        self.prunedIndices = prunedIndices
        self.entries = entries
        if entries.isEmpty {
            self.meanScore = 0.0
            self.minScore = 0.0
            self.maxScore = 0.0
        } else {
            let sum = entries.reduce(0.0) { $0 + $1.score }
            self.meanScore = sum / Double(entries.count)
            self.minScore = entries.map(\.score).min() ?? 0.0
            self.maxScore = entries.map(\.score).max() ?? 0.0
        }
        self.zeroNormSteps = 0
        self.outputPath = nil
    }

    public func withMetadata(zeroNormSteps: Int = 0, outputPath: String? = nil) -> DataValuationReport {
        var copy = self
        copy.zeroNormSteps = zeroNormSteps
        copy.outputPath = outputPath
        return copy
    }
}

public struct InRunGradientAccumulator: ~Copyable, Sendable {
    private var scores: UniqueArray<Double>
    private var stepCounts: UniqueArray<Int>
    public let sampleCount: Int
    public private(set) var totalSteps: Int = 0
    public private(set) var zeroNormSteps: Int = 0

    public init(sampleCount: Int) throws(BasaltError) {
        guard sampleCount >= 1 else {
            throw .invalidRequestStructure(details: "data_valuation: sampleCount must be >= 1")
        }
        var initScores = UniqueArray<Double>()
        initScores.reserveCapacity(sampleCount)
        var initCounts = UniqueArray<Int>()
        initCounts.reserveCapacity(sampleCount)
        for _ in 0 ..< sampleCount {
            initScores.append(0.0)
            initCounts.append(0)
        }
        self.sampleCount = sampleCount
        self.scores = initScores
        self.stepCounts = initCounts
    }

    public mutating func recordZeroNormStep() {
        zeroNormSteps += 1
        totalSteps += 1
    }

    public mutating func recordStep(
        sampleIndex: Int,
        dotProduct: Double,
        stepScale: Double = 1.0
    ) throws(BasaltError) {
        guard (0 ..< sampleCount).contains(sampleIndex) else {
            throw .invalidRequestStructure(details: "data_valuation: sampleIndex \(sampleIndex) out of bounds 0..<\(sampleCount)")
        }
        guard dotProduct.isFinite, stepScale.isFinite, stepScale >= 0.0 else {
            throw .invalidRequestStructure(details: "data_valuation: non-finite gradient dot product or negative stepScale")
        }
        var scoreSpan = scores.mutableSpan
        scoreSpan[sampleIndex] += stepScale * dotProduct
        var countSpan = stepCounts.mutableSpan
        countSpan[sampleIndex] += 1
    }

    public mutating func recordBatch(
        sampleIndices: Span<Int>,
        dotProducts: Span<Double>,
        stepScale: Double = 1.0
    ) throws(BasaltError) {
        guard sampleIndices.count == dotProducts.count else {
            throw .invalidRequestStructure(details: "data_valuation: sampleIndices and dotProducts length mismatch")
        }
        for i in 0 ..< sampleIndices.count {
            try recordStep(sampleIndex: sampleIndices[i], dotProduct: dotProducts[i], stepScale: stepScale)
        }
        totalSteps += 1
    }

    public mutating func recordGhostLinearStep(
        sampleIndex: Int,
        sampleInput: Span<Double>,
        sampleGradOutput: Span<Double>,
        valGradWeight: Span<Double>,
        shape: GhostLinearShape,
        stepScale: Double = 1.0
    ) throws(BasaltError) {
        let dot = try DataValuationCore.ghostLinearDotProduct(
            sampleInput: sampleInput,
            sampleGradOutput: sampleGradOutput,
            valGradWeight: valGradWeight,
            shape: shape
        )
        try recordStep(sampleIndex: sampleIndex, dotProduct: dot, stepScale: stepScale)
    }

    public borrowing func withScores<R>(_ body: (Span<Double>) -> R) -> R {
        body(scores.span)
    }

    public borrowing func finalizeEntries(labels: [String]? = nil) throws(BasaltError) -> [DataValuationEntry] {
        if let labels, labels.count != sampleCount {
            throw .invalidRequestStructure(details: "data_valuation: labels count \(labels.count) does not match sampleCount \(sampleCount)")
        }
        let s = scores.span
        let c = stepCounts.span
        var entries: [DataValuationEntry] = []
        entries.reserveCapacity(sampleCount)
        for idx in 0 ..< sampleCount {
            let val = s[idx]
            guard val.isFinite else {
                throw .inferenceError("data_valuation: non-finite score accumulated at sample \(idx)")
            }
            let count = c[idx]
            let avg = count > 0 ? (val / Double(count)) : 0.0
            entries.append(DataValuationEntry(index: idx, score: avg, stepCount: count, label: labels?[idx], pruned: false))
        }
        return entries
    }
}

public enum DataValuationCore: Sendable {
    public static func validatePruneFraction(_ fraction: Double) throws(BasaltError) {
        guard fraction.isFinite, fraction >= 0.0, fraction <= 0.9 else {
            throw .invalidRequestStructure(details: "data_valuation: pruneBottomFraction must be finite and in [0, 0.9]")
        }
    }

    public static func dot(_ lhs: Span<Double>, _ rhs: Span<Double>) -> Double {
        let count = min(lhs.count, rhs.count)
        var sum = 0.0
        for idx in 0 ..< count {
            sum += lhs[idx] * rhs[idx]
        }
        return sum
    }

    public static func dot(_ lhs: Span<Float>, _ rhs: Span<Float>) -> Double {
        let count = min(lhs.count, rhs.count)
        var sum = 0.0
        for idx in 0 ..< count {
            sum += Double(lhs[idx]) * Double(rhs[idx])
        }
        return sum
    }

    public static func ghostLinearDotProduct(
        sampleInput: Span<Double>,
        sampleGradOutput: Span<Double>,
        valGradWeight: Span<Double>,
        shape: GhostLinearShape
    ) throws(BasaltError) -> Double {
        guard shape.tokens > 0, shape.inDim > 0, shape.outDim > 0 else {
            throw .invalidRequestStructure(details: "data_valuation: ghost linear shape dimensions must be positive")
        }
        guard sampleInput.count == shape.tokens * shape.inDim,
              sampleGradOutput.count == shape.tokens * shape.outDim,
              valGradWeight.count == shape.outDim * shape.inDim else {
            throw .invalidRequestStructure(details: "data_valuation: ghost linear tensor buffer sizes do not match shape")
        }
        var total = 0.0
        for t in 0 ..< shape.tokens {
            let xBase = t * shape.inDim
            let gBase = t * shape.outDim
            for o in 0 ..< shape.outDim {
                let go = sampleGradOutput[gBase + o]
                if go == 0.0 { continue }
                let wBase = o * shape.inDim
                var proj = 0.0
                for i in 0 ..< shape.inDim {
                    proj += sampleInput[xBase + i] * valGradWeight[wBase + i]
                }
                total += go * proj
            }
        }
        guard total.isFinite else {
            throw .inferenceError("data_valuation: ghost linear dot product became non-finite")
        }
        return total
    }

    public static func logBeta(_ alpha: Double, _ beta: Double) -> Double {
        guard alpha.isFinite, beta.isFinite, alpha > 0.0, beta > 0.0 else { return -.infinity }
        return Foundation.lgamma(alpha) + Foundation.lgamma(beta) - Foundation.lgamma(alpha + beta)
    }

    public static func betaShapleySubsetWeight(
        sampleCount n: Int,
        subsetSize k: Int,
        alpha: Double,
        beta: Double
    ) -> Double {
        guard n >= 1, k >= 0, k < n, alpha.isFinite, beta.isFinite, alpha > 0.0, beta > 0.0 else {
            return 0.0
        }
        let logNum = logBeta(Double(k) + beta, Double(n - 1 - k) + alpha)
        let logDen = logBeta(alpha, beta)
        let diff = logNum - logDen
        return diff.isFinite ? Foundation.exp(diff) : 0.0
    }

    public static func betaShapleyCardinalityWeight(
        sampleCount n: Int,
        subsetSize k: Int,
        alpha: Double,
        beta: Double
    ) -> Double {
        guard n >= 1, k >= 0, k < n, alpha.isFinite, beta.isFinite, alpha > 0.0, beta > 0.0 else {
            return 0.0
        }
        let logComb = LogCombinatorics.logBinomial(n - 1, k)
        let logNum = logBeta(Double(k) + beta, Double(n - 1 - k) + alpha)
        let logDen = logBeta(alpha, beta)
        let totalLog = logComb + logNum - logDen
        return totalLog.isFinite ? Foundation.exp(totalLog) : 0.0
    }

    public static func rankEntries(_ entries: [DataValuationEntry]) throws(BasaltError) -> [DataValuationEntry] {
        for entry in entries where !entry.score.isFinite {
            throw .inferenceError("data_valuation: cannot rank non-finite score at index \(entry.index)")
        }
        return entries.sorted { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.index < rhs.index
        }
    }

    public static func partitionPruned(
        entries: [DataValuationEntry],
        pruneBottomFraction: Double
    ) throws(BasaltError) -> (keptIndices: [Int], prunedIndices: [Int], entries: [DataValuationEntry]) {
        try validatePruneFraction(pruneBottomFraction)
        var ranked = try rankEntries(entries)
        guard !ranked.isEmpty else {
            return ([], [], [])
        }
        let rawPrune = Int(Foundation.floor(Double(ranked.count) * pruneBottomFraction))
        let pruneCount = min(max(0, rawPrune), max(0, ranked.count - 1))
        let keepCount = ranked.count - pruneCount
        var keptIndices: [Int] = []
        var prunedIndices: [Int] = []
        keptIndices.reserveCapacity(keepCount)
        prunedIndices.reserveCapacity(pruneCount)
        for pos in 0 ..< ranked.count {
            let isPruned = pos >= keepCount
            ranked[pos].pruned = isPruned
            if isPruned {
                prunedIndices.append(ranked[pos].index)
            } else {
                keptIndices.append(ranked[pos].index)
            }
        }
        return (keptIndices, prunedIndices, ranked)
    }

    public static func buildReport(
        entries: [DataValuationEntry],
        request: DataValuationRequest,
        validationCount: Int,
        zeroNormSteps: Int = 0
    ) throws(BasaltError) -> DataValuationReport {
        let (kept, pruned, ranked) = try partitionPruned(entries: entries, pruneBottomFraction: request.pruneBottomFraction)
        let reported = request.topK.map { Array(ranked.prefix($0)) } ?? ranked
        return DataValuationReport(
            method: request.method,
            sampleCount: entries.count,
            validationCount: validationCount,
            keptIndices: kept,
            prunedIndices: pruned,
            entries: reported
        ).withMetadata(zeroNormSteps: zeroNormSteps, outputPath: request.outputPath)
    }
}

extension DataValuationCore {
    public static func evaluateGame(
        game: some SyncCoalitionGame,
        method: DataValuationMethod,
        alpha: Double = 4.0,
        beta: Double = 1.0
    ) throws(BasaltError) -> [Double] {
        let n = game.featureCount
        guard (1 ... ExplainabilityLimits.exactEnumerationMaxFeatures).contains(n) else {
            throw .invalidRequestStructure(details: "data_valuation: exact cooperative game valuation requires featureCount in 1...\(ExplainabilityLimits.exactEnumerationMaxFeatures)")
        }
        guard alpha.isFinite, beta.isFinite, alpha > 0.0, beta > 0.0 else {
            throw .invalidRequestStructure(details: "data_valuation: betaAlpha and betaBeta must be finite and > 0")
        }
        let totalSubsets = 1 << n
        var values = Array(repeating: 0.0, count: totalSubsets)
        for bits in 0 ..< totalSubsets {
            let v = try game.evaluate(CoalitionMask.fromBitmask(UInt64(bits), featureCount: n))
            guard v.isFinite else {
                throw .inferenceError("data_valuation: coalition game returned non-finite value")
            }
            values[bits] = v
        }
        if method == .leaveOneOut {
            let fullBits = totalSubsets - 1
            return (0 ..< n).map { i in values[fullBits] - values[fullBits ^ (1 << i)] }
        }
        return (0 ..< n).map { i in
            scoreCooperativePlayer(i, sampleCount: n, values: values, method: method, alpha: alpha, beta: beta)
        }
    }

    private static func scoreCooperativePlayer(
        _ player: Int,
        sampleCount n: Int,
        values: [Double],
        method: DataValuationMethod,
        alpha: Double,
        beta: Double
    ) -> Double {
        let bit = 1 << player
        let totalSubsets = 1 << n
        let banzhafWeight = Foundation.exp(-Double(n - 1) * Foundation.log(2.0))
        var total = 0.0
        for mask in 0 ..< totalSubsets where (mask & bit) == 0 {
            let marginal = values[mask | bit] - values[mask]
            let size = mask.nonzeroBitCount
            let weight: Double = switch method {
            case .inRunShapley:
                betaShapleySubsetWeight(sampleCount: n, subsetSize: size, alpha: 1.0, beta: 1.0)
            case .betaShapley:
                betaShapleySubsetWeight(sampleCount: n, subsetSize: size, alpha: alpha, beta: beta)
            case .dataBanzhaf:
                banzhafWeight
            case .leaveOneOut:
                0.0
            }
            total += weight * marginal
        }
        return total
    }

    public static func evaluateInlineGame(_ request: DataValuationRequest) throws(BasaltError) -> DataValuationReport {
        try request.validate()
        guard let spec = request.game else {
            throw .invalidRequestStructure(details: "data_valuation: game specification is required")
        }
        let game = try TabularCoalitionGame(featureCount: spec.featureCount, observations: spec.observations)
        let scores = try evaluateGame(
            game: game,
            method: request.method,
            alpha: request.betaAlpha,
            beta: request.betaBeta
        )
        let entries = scores.enumerated().map { idx, score in
            DataValuationEntry(index: idx, score: score, stepCount: 1, label: spec.featureLabels?[idx], pruned: false)
        }
        return try buildReport(
            entries: entries,
            request: request,
            validationCount: spec.observations.count
        )
    }
}
