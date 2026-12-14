import Foundation

public protocol OrderedSequenceGame1202: Sendable {
    var stepCount: Int { get }
    func evaluate(orderedIndices: [Int]) throws(BasaltError) -> Double
}

public struct ClosureOrderedSequenceGame1202: OrderedSequenceGame1202 {
    public let stepCount: Int
    private let evaluator: @Sendable ([Int]) throws(BasaltError) -> Double

    public init(stepCount: Int, evaluator: @escaping @Sendable ([Int]) throws(BasaltError) -> Double) {
        self.stepCount = stepCount
        self.evaluator = evaluator
    }

    public func evaluate(orderedIndices: [Int]) throws(BasaltError) -> Double {
        try evaluator(orderedIndices)
    }
}

public struct OrdShapResult1202: Sendable, Equatable {
    public var attributions: [OrdShapAttribution1202]
    public var baselineValue: Double
    public var fullValue: Double
    public var efficiencyError: Double
    public var lagSensitivity: Double
}

private struct OrdShapAccum1202 {
    var vi, pi, rSum, rSqSum, diffSum, rDiffSum: [Double]

    init(count d: Int) {
        let zeros = Array(repeating: 0.0, count: d)
        (vi, pi, rSum, rSqSum, diffSum, rDiffSum) = (zeros, zeros, zeros, zeros, zeros, zeros)
    }

    mutating func record(item: Int, rc: Double, deltaOrd: Double, deltaDiff: Double) {
        vi[item] += deltaOrd
        pi[item] += deltaDiff
        rSum[item] += rc
        rSqSum[item] += rc * rc
        diffSum[item] += deltaDiff
        rDiffSum[item] += rc * deltaDiff
    }
}

public enum OrdShapSolver1202: Sendable {
    public static func explain(
        game: some OrderedSequenceGame1202,
        labels: [String]? = nil,
        budget: Int = 128,
        seed: UInt64 = 42
    ) throws(BasaltError) -> OrdShapResult1202 {
        let d = game.stepCount
        guard (1 ... 32).contains(d) else { throw .invalidRequestStructure(details: "OrdShap stepCount must be in 1...32") }
        guard budget >= 1 else { throw .invalidRequestStructure(details: "OrdShap budget must be >= 1") }
        let resolvedLabels = labels ?? (0 ..< d).map { "t\($0)" }
        guard resolvedLabels.count == d else { throw .invalidRequestStructure(details: "OrdShap labels count mismatch") }
        let perms = buildPermutations(count: d, budget: budget, seed: seed)
        return try aggregatePermutations(game: game, labels: resolvedLabels, perms: perms)
    }

    private static func buildPermutations(count d: Int, budget: Int, seed: UInt64) -> [[Int]] {
        if d <= 6 {
            let exactCount = (1 ... d).reduce(1, *)
            if exactCount <= max(budget, 720) {
                var out: [[Int]] = []
                out.reserveCapacity(exactCount)
                var current = Array(0 ..< d)
                generatePermutations(start: 0, current: &current, out: &out)
                return out
            }
        }
        var rng = SplitMix64(seed: seed)
        return (0 ..< budget).map { _ in Array(0 ..< d).shuffled(using: &rng) }
    }

    private static func generatePermutations(start: Int, current: inout [Int], out: inout [[Int]]) {
        if start == current.count { out.append(current); return }
        for idx in start ..< current.count {
            current.swapAt(start, idx)
            generatePermutations(start: start + 1, current: &current, out: &out)
            current.swapAt(start, idx)
        }
    }

    private static func aggregatePermutations(
        game: some OrderedSequenceGame1202, labels: [String], perms: [[Int]]
    ) throws(BasaltError) -> OrdShapResult1202 {
        let d = game.stepCount
        var cache: [[Int]: Double] = [:]
        let baseline = try evalCached(game: game, seq: [], cache: &cache)
        let full = try evalCached(game: game, seq: Array(0 ..< d), cache: &cache)
        var acc = OrdShapAccum1202(count: d)
        for perm in perms {
            try accumulateSinglePerm(game: game, perm: perm, baseline: baseline, cache: &cache, acc: &acc)
        }
        return finalizeOrdShap(acc: acc, labels: labels, baseline: baseline, full: full, permCount: perms.count)
    }

    private static func evalCached(
        game: some OrderedSequenceGame1202, seq: [Int], cache: inout [[Int]: Double]
    ) throws(BasaltError) -> Double {
        if let hit = cache[seq] { return hit }
        let val = try game.evaluate(orderedIndices: seq)
        guard val.isFinite else { throw .invalidRequestStructure(details: "OrdShap game returned non-finite value") }
        cache[seq] = val
        return val
    }

    private static func accumulateSinglePerm(
        game: some OrderedSequenceGame1202, perm: [Int], baseline: Double,
        cache: inout [[Int]: Double], acc: inout OrdShapAccum1202
    ) throws(BasaltError) {
        let d = game.stepCount
        let rMean = Double(d - 1) * 0.5
        var prevPerm = baseline
        var prevOrd = baseline
        var prefix: [Int] = []
        prefix.reserveCapacity(d)
        for pos in 0 ..< d {
            let item = perm[pos]
            prefix.append(item)
            let curPerm = try evalCached(game: game, seq: prefix, cache: &cache)
            let curOrd = try evalCached(game: game, seq: prefix.sorted(), cache: &cache)
            acc.record(item: item, rc: Double(pos) - rMean, deltaOrd: curOrd - prevOrd, deltaDiff: (curPerm - prevPerm) - (curOrd - prevOrd))
            prevPerm = curPerm
            prevOrd = curOrd
        }
    }

    private static func finalizeOrdShap(
        acc: OrdShapAccum1202, labels: [String], baseline: Double, full: Double, permCount: Int
    ) -> OrdShapResult1202 {
        let d = labels.count
        let m = Double(permCount)
        var entries: [OrdShapAttribution1202] = []
        var piSq = 0.0
        var slopeSq = 0.0
        for j in 0 ..< d {
            let vImp = acc.vi[j] / m
            let pImp = acc.pi[j] / m
            let denom = acc.rSqSum[j] - (acc.rSum[j] * acc.rSum[j]) / m
            let cov = acc.rDiffSum[j] - (acc.rSum[j] * acc.diffSum[j]) / m
            let slope = denom > 1e-12 ? cov / denom : 0.0
            piSq += pImp * pImp
            slopeSq += slope * slope
            entries.append(OrdShapAttribution1202(index: j, label: labels[j], valueImportance: vImp, positionImportance: pImp, positionSlope: slope))
        }
        let effErr = abs(entries.reduce(0.0) { $0 + $1.valueImportance } - (full - baseline))
        let sensitivity = Foundation.sqrt(piSq / Double(d)) + Foundation.sqrt(slopeSq / Double(d))
        return OrdShapResult1202(attributions: entries, baselineValue: baseline, fullValue: full, efficiencyError: effErr, lagSensitivity: sensitivity)
    }
}

public protocol MultiHorizonSurvivalGame1202: Sendable {
    var featureCount: Int { get }
    var times: [Double] { get }
    func evaluate(coalition: CoalitionMask) throws(BasaltError) -> [Double]
}

public struct ClosureSurvivalGame1202: MultiHorizonSurvivalGame1202 {
    public let featureCount: Int
    public let times: [Double]
    private let evaluator: @Sendable (CoalitionMask) throws(BasaltError) -> [Double]

    public init(featureCount: Int, times: [Double], evaluator: @escaping @Sendable (CoalitionMask) throws(BasaltError) -> [Double]) {
        self.featureCount = featureCount
        self.times = times
        self.evaluator = evaluator
    }

    public func evaluate(coalition: CoalitionMask) throws(BasaltError) -> [Double] {
        try evaluator(coalition)
    }
}

public enum SurvSHAPIQSolver1202: Sendable {
    public static func explain(
        game: some MultiHorizonSurvivalGame1202,
        order: Int = 2,
        index: InteractionIndexKind = .faithSHAP,
        budget: Int = 128,
        seed: UInt64 = 42
    ) throws(BasaltError) -> [SurvSHAPIQHorizon1202] {
        guard !game.times.isEmpty, game.times.count <= SurvivalExplainLimits1202.maxTimeGrid else {
            throw .invalidRequestStructure(details: "SurvSHAP-IQ time grid must be in 1...\(SurvivalExplainLimits1202.maxTimeGrid)")
        }
        let config = PolySHAPConfig(
            frontier: .full(order: min(order, game.featureCount)),
            kernel: .shapley, index: index, budget: budget, paired: true, seed: seed
        )
        let plan = try PolySHAPCore.plan(featureCount: game.featureCount, config: config)
        var matrix: [[Double]] = []
        matrix.reserveCapacity(plan.coalitions.count)
        for mask in plan.coalitions {
            let row = try game.evaluate(coalition: mask)
            guard row.count == game.times.count, row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "SurvSHAP-IQ horizon output count or finiteness mismatch")
            }
            matrix.append(row)
        }
        return try game.times.enumerated().map { hIdx, t throws(BasaltError) in
            let obs = (0 ..< plan.coalitions.count).map { cIdx in
                CoalitionObservation(mask: plan.coalitions[cIdx], value: matrix[cIdx][hIdx], weight: plan.weights[cIdx])
            }
            let exp = try PolySHAPCore.solve(featureCount: game.featureCount, observations: obs, config: config, isExact: plan.isExact)
            return SurvSHAPIQHorizon1202(
                time: t, baselineSurvival: exp.baselineValue, predictedSurvival: exp.grandCoalitionValue,
                efficiencyError: exp.efficiencyError, entries: exp.entries
            )
        }
    }
}

public enum SurvFDSolver1202: Sendable {
    public static func decompose(
        featureLabels: [String],
        horizons: [SurvSHAPIQHorizon1202],
        gridWeights: [Double]? = nil
    ) throws(BasaltError) -> [SurvFDComponent1202] {
        guard !horizons.isEmpty else { throw .invalidRequestStructure(details: "SurvFD requires at least one time horizon") }
        let weights = try resolvedWeights(count: horizons.count, explicit: gridWeights)
        let subsets = horizons[0].entries.map(\.subset)
        let components: [SurvFDComponent1202] = subsets.map { subset in
            let curve = horizons.map { h in h.entries.first { $0.subset == subset }?.value ?? 0.0 }
            var meanVal = 0.0
            var totalSq = 0.0
            for i in 0 ..< curve.count { meanVal += weights[i] * curve[i]; totalSq += weights[i] * curve[i] * curve[i] }
            let varying = curve.map { $0 - meanVal }
            let dynSq = (0 ..< varying.count).reduce(0.0) { $0 + weights[$1] * varying[$1] * varying[$1] }
            let label = subset.indices.map { $0 < featureLabels.count ? featureLabels[$0] : "f\($0)" }.joined(separator: " & ")
            var comp = SurvFDComponent1202(
                subset: subset, label: label, timeInvariantValue: meanVal,
                timeInvariantEnergy: abs(meanVal), timeVaryingEnergy: Foundation.sqrt(max(0.0, dynSq)),
                totalEnergy: Foundation.sqrt(max(0.0, totalSq))
            )
            comp.timeVaryingCurve = varying
            return comp
        }
        return components.sorted { $0.totalEnergy != $1.totalEnergy ? $0.totalEnergy > $1.totalEnergy : $0.subset < $1.subset }
    }

    private static func resolvedWeights(count: Int, explicit: [Double]?) throws(BasaltError) -> [Double] {
        guard let explicit else { return Array(repeating: 1.0 / Double(count), count: count) }
        guard explicit.count == count, explicit.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
            throw .invalidRequestStructure(details: "SurvFD gridWeights must match horizons and be non-negative")
        }
        let sum = explicit.reduce(0.0, +)
        guard sum > 0.0 else { throw .invalidRequestStructure(details: "SurvFD gridWeights sum must be positive") }
        return explicit.map { $0 / sum }
    }
}

public enum SurvivalDataParser1202: Sendable {
    public static func parse(
        data: Data, methodOverride: SurvivalExplainMethod1202? = nil, fileExtension: String? = nil
    ) throws(BasaltError) -> SurvivalExplainRequest1202 {
        let trimmed = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw .invalidRequestStructure(details: "survival input data is empty") }
        if fileExtension?.lowercased() == "csv" || (!trimmed.hasPrefix("{") && !trimmed.hasPrefix("[")) {
            guard let method = methodOverride else { throw .invalidRequestStructure(details: "CSV input requires --method") }
            return try parseCSV(trimmed, method: method)
        }
        do {
            var req = try JSONDecoder().decode(SurvivalExplainRequest1202.self, from: Data(trimmed.utf8))
            if let methodOverride { req.method = methodOverride }
            try req.validate()
            return req
        } catch let err as BasaltError { throw err } catch {
            throw .invalidRequestStructure(details: "invalid survival JSON: \(error.localizedDescription)")
        }
    }

    private static func parseCSV(_ text: String, method: SurvivalExplainMethod1202) throws(BasaltError) -> SurvivalExplainRequest1202 {
        let lines = text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        guard lines.count >= 2 else { throw .invalidRequestStructure(details: "CSV requires header and data rows") }
        let headers = lines[0].split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        let (tCol, eCol, yCol) = (headers.firstIndex { $0.lowercased() == "time" }, headers.firstIndex { $0.lowercased() == "event" }, headers.firstIndex { $0.lowercased() == "target" })
        let featCols = headers.indices.filter { $0 != tCol && $0 != eCol && $0 != yCol }
        guard !featCols.isEmpty else { throw .invalidRequestStructure(details: "CSV requires at least one feature column") }
        var records: [SurvivalRecord1202] = []
        records.reserveCapacity(lines.count - 1)
        for line in lines.dropFirst() {
            let cols = line.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            guard cols.count == headers.count else { throw .invalidRequestStructure(details: "CSV column count mismatch") }
            var feats: [Double] = []
            feats.reserveCapacity(featCols.count)
            for idx in featCols {
                feats.append(try parseFinite(cols[idx], label: "feature"))
            }
            var timeVal: Double?
            if let tCol { timeVal = try parseFinite(cols[tCol], label: "time") }
            var eventVal: Int?
            if let eCol { eventVal = try parseInt(cols[eCol], label: "event") }
            var targetVal: Double?
            if let yCol { targetVal = try parseFinite(cols[yCol], label: "target") }
            records.append(SurvivalRecord1202(features: feats, time: timeVal, event: eventVal, target: targetVal))
        }
        let req = SurvivalExplainRequest1202(method: method, records: records, featureLabels: featCols.map { headers[$0] })
        try req.validate()
        return req
    }

    private static func parseFinite(_ raw: String, label: String) throws(BasaltError) -> Double {
        guard let v = Double(raw), v.isFinite else { throw .invalidRequestStructure(details: "invalid CSV \(label) '\(raw)'") }
        return v
    }

    private static func parseInt(_ raw: String, label: String) throws(BasaltError) -> Int {
        guard let v = Int(raw) else { throw .invalidRequestStructure(details: "invalid CSV \(label) '\(raw)'") }
        return v
    }
}

public enum SurvivalAdditive1202CoreRunner: Sendable {
    public static func run(_ request: SurvivalExplainRequest1202) throws(BasaltError) -> SurvivalExplainReport1202 {
        try request.validate()
        let p = request.records[0].sequence?[0].count ?? request.records[0].features.count
        let labels = request.resolvedFeatureLabels(count: p)
        switch request.method {
        case .survnam, .coxnam: return try runAdditiveCox(request, featureCount: p, labels: labels)
        case .natm, .gatsm: return try runAdditiveTemporal(request, featureCount: p, labels: labels)
        case .ordshap: return try runOrdShap(request, featureCount: p, labels: labels)
        case .survfd, .survshapIQ: return try runSurvivalInteraction(request, featureCount: p, labels: labels)
        }
    }

    private static func fitCoxWeights(_ request: SurvivalExplainRequest1202, featureCount p: Int) throws(BasaltError) -> ([Double], [Double]) {
        let times = request.records.map { $0.time ?? 0.0 }
        let events = request.records.map { $0.event ?? 0 }
        let n = request.records.count
        var weights = Array(repeating: 0.0, count: p)
        var losses: [Double] = []
        let (lr, reg) = (request.trainConfig.learningRate, request.trainConfig.l2Penalty)
        for _ in 0 ..< request.trainConfig.epochs {
            let eta = request.records.map { zip($0.features, weights).reduce(0.0) { $0 + $1.0 * $1.1 } }
            let cox = try CoxSurvivalMath1202.partialLogLikelihood(times: times.span, events: events.span, eta: eta.span)
            losses.append(cox.negativeMeanLogLikelihood)
            var gradW = Array(repeating: 0.0, count: p)
            let invE = 1.0 / Double(max(1, cox.eventCount))
            for i in 0 ..< n {
                let g = -cox.logLikelihoodGradient[i] * invE
                for j in 0 ..< p { gradW[j] += g * request.records[i].features[j] }
            }
            for j in 0 ..< p { weights[j] -= lr * (gradW[j] + reg * weights[j]) }
        }
        return (weights, losses)
    }

    private static func runAdditiveCox(_ request: SurvivalExplainRequest1202, featureCount p: Int, labels: [String]) throws(BasaltError) -> SurvivalExplainReport1202 {
        let (weights, losses) = try fitCoxWeights(request, featureCount: p)
        let times = request.records.map { $0.time ?? 0.0 }
        let events = request.records.map { $0.event ?? 0 }
        let n = request.records.count
        let etas = request.records.map { zip($0.features, weights).reduce(0.0) { $0 + $1.0 * $1.1 } }
        let cox = try CoxSurvivalMath1202.partialLogLikelihood(times: times.span, events: events.span, eta: etas.span)
        let breslow = try BreslowBaseline1202(times: times.span, events: events.span, eta: etas.span)
        let targetEta = etas[request.targetIndex]
        let targetRec = request.records[request.targetIndex]
        var report = SurvivalExplainReport1202(method: request.method, recordCount: n, featureCount: p, featureLabels: labels)
        report.cIndex = CoxSurvivalMath1202.harrellCIndex(times: times.span, events: events.span, riskScores: etas.span)
        report.partialLogLikelihood = cox.logLikelihood
        report.lossHistory = losses
        report.predictedScore = targetEta
        let evalTimes = request.timeGrid ?? breslow.eventTimes
        report.survivalCurve = breslow.survivalCurve(times: evalTimes.span, eta: targetEta)
        report.additiveShapes = (0 ..< p).map { j in
            AdditiveShapeSummary1202(
                featureIndex: j, featureLabel: labels[j],
                contribution: targetRec.features[j] * weights[j],
                meanAbsContribution: request.records.reduce(0.0) { $0 + abs($1.features[j] * weights[j]) } / Double(n)
            )
        }
        return report
    }

    private static func runAdditiveTemporal(_ request: SurvivalExplainRequest1202, featureCount p: Int, labels: [String]) throws(BasaltError) -> SurvivalExplainReport1202 {
        let sequences = request.records.map { $0.sequence ?? [$0.features] }
        let (steps, n, isGated) = (sequences[0].count, request.records.count, request.method == .gatsm)
        var weights = Array(repeating: Array(repeating: 0.0, count: p), count: steps)
        let targets = request.records.map { $0.target ?? ($0.time ?? 0.0) }
        var bias = targets.reduce(0.0, +) / Double(n)
        var losses: [Double] = []
        let lr = request.trainConfig.learningRate
        for _ in 0 ..< request.trainConfig.epochs {
            var preds = Array(repeating: bias, count: n)
            for i in 0 ..< n {
                for l in 0 ..< steps {
                    for j in 0 ..< p {
                        let x = sequences[i][l][j]
                        preds[i] += (isGated ? 1.0 / (1.0 + Foundation.exp(-x)) : 1.0) * weights[l][j] * x
                    }
                }
            }
            var mse = 0.0
            for i in 0 ..< n {
                let d = 2.0 * (preds[i] - targets[i]) / Double(n)
                mse += (preds[i] - targets[i]) * (preds[i] - targets[i])
                bias -= lr * d
                for l in 0 ..< steps {
                    for j in 0 ..< p {
                        let x = sequences[i][l][j]
                        weights[l][j] -= lr * d * (isGated ? 1.0 / (1.0 + Foundation.exp(-x)) : 1.0) * x
                    }
                }
            }
            losses.append(mse / Double(n))
        }
        return buildCoreTemporalReport(request: request, seq: sequences[request.targetIndex], weights: weights, bias: bias, labels: labels, losses: losses)
    }

    private static func buildCoreTemporalReport(
        request: SurvivalExplainRequest1202, seq: [[Double]], weights: [[Double]], bias: Double, labels: [String], losses: [Double]
    ) -> SurvivalExplainReport1202 {
        let (steps, p, isGated) = (seq.count, labels.count, request.method == .gatsm)
        var pred = bias
        let shapes: [AdditiveShapeSummary1202] = (0 ..< p).map { j in
            var gateSum = 0.0
            let lagVals = (0 ..< steps).map { l in
                let x = seq[l][j]
                let g = isGated ? 1.0 / (1.0 + Foundation.exp(-x)) : 1.0
                gateSum += g
                let c = g * weights[l][j] * x
                pred += c
                return c
            }
            let total = lagVals.reduce(0.0, +)
            return AdditiveShapeSummary1202(
                featureIndex: j, featureLabel: labels[j], contribution: total,
                meanAbsContribution: abs(total), gateWeight: isGated ? (gateSum / Double(steps)) : nil, lagContributions: lagVals
            )
        }
        var report = SurvivalExplainReport1202(method: request.method, recordCount: request.records.count, featureCount: p, featureLabels: labels)
        report.lossHistory = losses
        report.predictedScore = pred
        report.additiveShapes = shapes
        return report
    }

    private static func runOrdShap(_ request: SurvivalExplainRequest1202, featureCount p: Int, labels: [String]) throws(BasaltError) -> SurvivalExplainReport1202 {
        let targetSeq = request.records[request.targetIndex].sequence ?? request.records[request.targetIndex].features.map { [$0] }
        let steps = targetSeq.count
        let stepWeights = (0 ..< steps).map { Double($0 + 1) / Double(steps) }
        let game = ClosureOrderedSequenceGame1202(stepCount: steps) { ordered in
            ordered.enumerated().reduce(0.0) { acc, pair in
                let w = stepWeights[min(pair.offset, steps - 1)]
                return acc + targetSeq[pair.element].reduce(0.0) { $0 + w * $1 }
            }
        }
        let res = try OrdShapSolver1202.explain(game: game, labels: (0 ..< steps).map { "lag_\($0)" }, budget: request.budget, seed: request.seed)
        var report = SurvivalExplainReport1202(method: .ordshap, recordCount: request.records.count, featureCount: p, featureLabels: labels)
        report.predictedScore = res.fullValue
        report.ordShap = res.attributions
        report.ordShapEfficiencyError = res.efficiencyError
        report.ordShapLagSensitivity = res.lagSensitivity
        return report
    }

    private static func runSurvivalInteraction(_ request: SurvivalExplainRequest1202, featureCount p: Int, labels: [String]) throws(BasaltError) -> SurvivalExplainReport1202 {
        let (weights, _) = try fitCoxWeights(request, featureCount: p)
        let coxReport = try runAdditiveCox(request, featureCount: p, labels: labels)
        let times = request.records.map { $0.time ?? 0.0 }
        let events = request.records.map { $0.event ?? 0 }
        let etas = request.records.map { zip($0.features, weights).reduce(0.0) { $0 + $1.0 * $1.1 } }
        let breslow = try BreslowBaseline1202(times: times.span, events: events.span, eta: etas.span)
        let grid = request.timeGrid ?? Array(breslow.eventTimes.prefix(min(8, breslow.eventTimes.count)))
        let meanFeats = (0 ..< p).map { j in request.records.reduce(0.0) { $0 + $1.features[j] } / Double(request.records.count) }
        let targetFeats = request.records[request.targetIndex].features
        let game = ClosureSurvivalGame1202(featureCount: p, times: grid) { mask in
            let eta = (0 ..< p).reduce(0.0) { $0 + (mask.contains($1) ? targetFeats[$1] : meanFeats[$1]) * weights[$1] }
            return grid.map { breslow.survivalProbability(at: $0, eta: eta) }
        }
        let horizons = try SurvSHAPIQSolver1202.explain(game: game, order: request.order, index: request.index, budget: request.budget, seed: request.seed)
        var report = coxReport
        report.method = request.method
        report.survSHAPIQ = horizons
        report.survFD = try SurvFDSolver1202.decompose(featureLabels: labels, horizons: horizons)
        return report
    }
}
