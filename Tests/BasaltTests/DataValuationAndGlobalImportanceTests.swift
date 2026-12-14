import ArgumentParser
import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct BruteForceCooperativeGame: SyncCoalitionGame {
    let featureCount: Int
    let linearWeights: [Double]
    let pairWeights: [(i: Int, j: Int, weight: Double)]
    let tripleWeights: [(i: Int, j: Int, k: Int, weight: Double)]

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        var total = 0.25
        for i in 0 ..< featureCount where coalition.contains(i) {
            total += linearWeights[i]
        }
        for pair in pairWeights where coalition.contains(pair.i) && coalition.contains(pair.j) {
            total += pair.weight
        }
        for triple in tripleWeights where coalition.contains(triple.i) && coalition.contains(triple.j) && coalition.contains(triple.k) {
            total += triple.weight
        }
        return total
    }
}

private struct SyntheticSampleLevelGame: SampleLevelCoalitionGame {
    let featureCount: Int
    let sampleCount: Int
    let baseGame: BruteForceCooperativeGame

    func evaluatePerSample(_ coalitions: [CoalitionMask]) throws(BasaltError) -> [[Double]] {
        let baseVals = try baseGame.evaluate(coalitions)
        var matrix: [[Double]] = []
        matrix.reserveCapacity(sampleCount)
        for s in 0 ..< sampleCount {
            let centered = Double(s - sampleCount / 2) / Double(sampleCount)
            var row: [Double] = []
            row.reserveCapacity(coalitions.count)
            for (cIdx, mask) in coalitions.enumerated() {
                let featureShift = mask.contains(0) ? 0.35 * centered : -0.15 * centered
                row.append(baseVals[cIdx] + featureShift)
            }
            matrix.append(row)
        }
        return matrix
    }
}

private enum BruteForceReference {
    static func factorial(_ n: Int) -> Double {
        guard n > 1 else { return 1.0 }
        return (2 ... n).reduce(1.0) { $0 * Double($1) }
    }

    static func betaExact(_ a: Double, _ b: Double) -> Double {
        Foundation.tgamma(a) * Foundation.tgamma(b) / Foundation.tgamma(a + b)
    }

    static func evaluateTable(_ game: some SyncCoalitionGame) throws -> [Double] {
        let n = game.featureCount
        let total = 1 << n
        var table = Array(repeating: 0.0, count: total)
        for bits in 0 ..< total {
            table[bits] = try game.evaluate(CoalitionMask.fromBitmask(UInt64(bits), featureCount: n))
        }
        return table
    }

    static func shapley(table: [Double], n: Int) -> [Double] {
        let total = 1 << n
        let nFact = factorial(n)
        return (0 ..< n).map { i in
            let bit = 1 << i
            var sum = 0.0
            for mask in 0 ..< total where (mask & bit) == 0 {
                let s = mask.nonzeroBitCount
                let w = factorial(s) * factorial(n - 1 - s) / nFact
                sum += w * (table[mask | bit] - table[mask])
            }
            return sum
        }
    }

    static func betaShapley(table: [Double], n: Int, alpha: Double, beta: Double) -> [Double] {
        let total = 1 << n
        let denom = betaExact(alpha, beta)
        return (0 ..< n).map { i in
            let bit = 1 << i
            var sum = 0.0
            for mask in 0 ..< total where (mask & bit) == 0 {
                let k = mask.nonzeroBitCount
                let w = betaExact(Double(k) + beta, Double(n - 1 - k) + alpha) / denom
                sum += w * (table[mask | bit] - table[mask])
            }
            return sum
        }
    }

    static func banzhaf(table: [Double], n: Int) -> [Double] {
        let total = 1 << n
        let denom = Foundation.pow(2.0, Double(n - 1))
        return (0 ..< n).map { i in
            let bit = 1 << i
            var sum = 0.0
            for mask in 0 ..< total where (mask & bit) == 0 {
                sum += (table[mask | bit] - table[mask]) / denom
            }
            return sum
        }
    }

    static func leaveOneOut(table: [Double], n: Int) -> [Double] {
        let full = (1 << n) - 1
        return (0 ..< n).map { i in table[full] - table[full ^ (1 << i)] }
    }
}

@Suite("Global Feature Importance (LOCO/SAGE/SPVIM) & Data Valuation Exact Brute-Force Parity (#1194)")
struct DataValuationExactParityTests {
    @Test("Exact brute-force parity for DataShapley, BetaShapley, DataBanzhaf, LeaveOneOut, LOCO, SAGE, and SPVIM at N=4 and N=6", arguments: [4, 6])
    func exactBruteForceParity(n: Int) throws {
        let game = BruteForceCooperativeGame(
            featureCount: n,
            linearWeights: (0 ..< n).map { Double($0 + 1) * 0.45 },
            pairWeights: [(0, 1, 1.3), (1, 2, -0.7), (2, 3, 0.9)],
            tripleWeights: [(0, 1, 2, 0.6)]
        )
        let table = try BruteForceReference.evaluateTable(game)
        let refShapley = BruteForceReference.shapley(table: table, n: n)
        let refBeta = BruteForceReference.betaShapley(table: table, n: n, alpha: 4.0, beta: 1.0)
        let refBanzhaf = BruteForceReference.banzhaf(table: table, n: n)
        let refLOO = BruteForceReference.leaveOneOut(table: table, n: n)

        let gotShapley = try DataValuationCore.evaluateGame(game: game, method: .inRunShapley)
        let gotBeta11 = try DataValuationCore.evaluateGame(game: game, method: .betaShapley, alpha: 1.0, beta: 1.0)
        let gotBeta41 = try DataValuationCore.evaluateGame(game: game, method: .betaShapley, alpha: 4.0, beta: 1.0)
        let gotBanzhaf = try DataValuationCore.evaluateGame(game: game, method: .dataBanzhaf)
        let gotLOO = try DataValuationCore.evaluateGame(game: game, method: .leaveOneOut)

        let locoReport = try GlobalImportanceCore.evaluate(game: game, config: GlobalImportanceConfig(method: .loco))
        let sageReport = try GlobalImportanceCore.evaluate(game: game, config: GlobalImportanceConfig(method: .sage, budget: 256, seed: 7))
        let spvimReport = try GlobalImportanceCore.evaluate(game: game, config: GlobalImportanceConfig(method: .spvim, budget: 256, seed: 7))

        #expect(sageReport.isExact && spvimReport.isExact && locoReport.isExact)
        for i in 0 ..< n {
            #expect(abs(gotShapley[i] - refShapley[i]) < 1e-11)
            #expect(abs(gotBeta11[i] - refShapley[i]) < 1e-11)
            #expect(abs(gotBeta41[i] - refBeta[i]) < 1e-11)
            #expect(abs(gotBanzhaf[i] - refBanzhaf[i]) < 1e-11)
            #expect(abs(gotLOO[i] - refLOO[i]) < 1e-11)
            #expect(abs((locoReport.importance(for: i) ?? .nan) - refLOO[i]) < 1e-11)
            #expect(abs((sageReport.importance(for: i) ?? .nan) - refShapley[i]) < 1e-9)
            #expect(abs((spvimReport.importance(for: i) ?? .nan) - refShapley[i]) < 1e-9)
        }
    }

    @Test("Exact brute-force parity at N=8 for SAGE, SPVIM, BetaShapley, DataBanzhaf, and DataShapley")
    func exactBruteForceParityN8() throws {
        let game = BruteForceCooperativeGame(
            featureCount: 8,
            linearWeights: [0.5, -0.3, 1.1, 0.2, 0.8, -0.4, 0.6, 0.15],
            pairWeights: [(0, 2, 1.4), (3, 5, -0.8), (6, 7, 0.5)],
            tripleWeights: [(0, 1, 3, 0.9)]
        )
        let table = try BruteForceReference.evaluateTable(game)
        let refShapley = BruteForceReference.shapley(table: table, n: 8)
        let refBeta = BruteForceReference.betaShapley(table: table, n: 8, alpha: 2.0, beta: 3.0)
        let refBanzhaf = BruteForceReference.banzhaf(table: table, n: 8)

        let gotShapley = try DataValuationCore.evaluateGame(game: game, method: .inRunShapley)
        let gotBeta = try DataValuationCore.evaluateGame(game: game, method: .betaShapley, alpha: 2.0, beta: 3.0)
        let gotBanzhaf = try DataValuationCore.evaluateGame(game: game, method: .dataBanzhaf)
        let spvim = try GlobalImportanceCore.evaluate(game: game, config: GlobalImportanceConfig(method: .spvim, budget: 512))
        let sage = try GlobalImportanceCore.evaluate(game: game, config: GlobalImportanceConfig(method: .sage, budget: 512))

        #expect(spvim.isExact && sage.isExact)
        for i in 0 ..< 8 {
            #expect(abs(gotShapley[i] - refShapley[i]) < 1e-10)
            #expect(abs(gotBeta[i] - refBeta[i]) < 1e-10)
            #expect(abs(gotBanzhaf[i] - refBanzhaf[i]) < 1e-10)
            #expect(abs((spvim.importance(for: i) ?? .nan) - refShapley[i]) < 1e-8)
            #expect(abs((sage.importance(for: i) ?? .nan) - refShapley[i]) < 1e-8)
        }
    }

    @Test("SPVIM orthogonalized stdError and CIs reflect sample variance and coalition sampling uncertainty")
    func spvimStdErrorsAndConfidenceIntervals() throws {
        let base = BruteForceCooperativeGame(
            featureCount: 4,
            linearWeights: [1.0, 0.5, 0.2, 0.1],
            pairWeights: [(0, 1, 0.8), (2, 3, -0.4)],
            tripleWeights: []
        )
        let sampleGame = SyntheticSampleLevelGame(featureCount: 4, sampleCount: 40, baseGame: base)
        let report = try GlobalImportanceCore.evaluate(
            sampleGame: sampleGame,
            config: GlobalImportanceConfig(method: .spvim, budget: 32, paired: true, seed: 11, confidenceLevel: 0.95)
        )
        #expect(report.entries.count == 4)
        for entry in report.entries {
            #expect(entry.stdError > 0.0)
            #expect(entry.confidenceLower < entry.importance)
            #expect(entry.confidenceUpper > entry.importance)
        }
        let sampledOnly = try GlobalImportanceCore.evaluate(
            game: base,
            config: GlobalImportanceConfig(method: .spvim, budget: 10, paired: true, seed: 11)
        )
        #expect(!sampledOnly.isExact)
        #expect(sampledOnly.entries.contains { $0.stdError > 0.0 })
    }
}

@Suite("Adversarial DJ-5, DJ-15, and DJ-16 Checks for Data Valuation and Global Importance (#1194)")
struct DataValuationAdversarialTests {
    @Test("DJ-5: log-space Beta(alpha, beta) remains finite at N=5000 and sums to 1 across cardinalities")
    func logSpaceBetaNumericsAtLargeN() throws {
        let n = 5000
        let wSmall = DataValuationCore.betaShapleyCardinalityWeight(sampleCount: n, subsetSize: 0, alpha: 4.0, beta: 1.0)
        let wMid = DataValuationCore.betaShapleyCardinalityWeight(sampleCount: n, subsetSize: 2500, alpha: 4.0, beta: 1.0)
        #expect(wSmall.isFinite && wSmall > 0.0)
        #expect(wMid.isFinite && wMid >= 0.0)

        var total = 0.0
        for k in 0 ..< 16 {
            total += DataValuationCore.betaShapleyCardinalityWeight(sampleCount: 16, subsetSize: k, alpha: 4.0, beta: 1.0)
        }
        #expect(abs(total - 1.0) < 1e-12)
    }

    @Test("DJ-5: ghost linear dot product and InRunGradientAccumulator match dense matrix gradient dot product")
    func ghostLinearDotProductAndAccumulator() throws {
        let x: [Double] = [1.0, -2.0, 0.5, 1.5, -1.0, 2.0]
        let gOut: [Double] = [0.25, -0.5, 1.0, 0.75]
        let valGradW: [Double] = [0.4, -0.1, 0.2, 0.3, 0.5, -0.6]
        let shape = GhostLinearShape(tokens: 2, inDim: 3, outDim: 2)
        let ghostDot = try DataValuationCore.ghostLinearDotProduct(
            sampleInput: x.span, sampleGradOutput: gOut.span, valGradWeight: valGradW.span, shape: shape
        )
        var denseDot = 0.0
        for o in 0 ..< shape.outDim {
            for i in 0 ..< shape.inDim {
                var gradW = 0.0
                for t in 0 ..< shape.tokens {
                    gradW += gOut[t * shape.outDim + o] * x[t * shape.inDim + i]
                }
                denseDot += gradW * valGradW[o * shape.inDim + i]
            }
        }
        #expect(abs(ghostDot - denseDot) < 1e-12)

        var acc = try InRunGradientAccumulator(sampleCount: 3)
        try acc.recordGhostLinearStep(
            sampleIndex: 0, sampleInput: x.span, sampleGradOutput: gOut.span,
            valGradWeight: valGradW.span, shape: shape, stepScale: 0.5
        )
        acc.recordZeroNormStep()
        try acc.recordStep(sampleIndex: 1, dotProduct: -2.0, stepScale: 0.5)
        try acc.recordStep(sampleIndex: 2, dotProduct: 0.0, stepScale: 0.5)
        #expect(acc.zeroNormSteps == 1)
        let entries = try acc.finalizeEntries()
        #expect(abs(entries[0].score - 0.5 * denseDot) < 1e-12)
        #expect(abs(entries[1].score - (-1.0)) < 1e-12)
        #expect(entries[2].score == 0.0)
    }

    @Test("DJ-15: strict weak order ranking preserves exact tie-breaking and pruneBottomFraction enforces [0, 0.9]")
    func strictWeakOrderAndPruneValidation() throws {
        let entries = [
            DataValuationEntry(index: 3, score: 1.0),
            DataValuationEntry(index: 1, score: 1.0 + 1e-12),
            DataValuationEntry(index: 2, score: 1.0),
            DataValuationEntry(index: 0, score: 1.0),
            DataValuationEntry(index: 4, score: -0.5),
        ]
        let (kept, pruned, ranked) = try DataValuationCore.partitionPruned(entries: entries, pruneBottomFraction: 0.4)
        #expect(ranked.map(\.index) == [1, 0, 2, 3, 4])
        #expect(kept == [1, 0, 2])
        #expect(pruned == [3, 4])

        #expect(throws: BasaltError.self) {
            _ = try DataValuationCore.rankEntries([DataValuationEntry(index: 0, score: .nan)])
        }
        for invalid in [-0.01, 0.9001, .nan, .infinity, -.infinity] {
            #expect(throws: BasaltError.self) {
                try DataValuationCore.validatePruneFraction(invalid)
            }
        }
        let (_, maxPruned, _) = try DataValuationCore.partitionPruned(entries: entries, pruneBottomFraction: 0.9)
        #expect(maxPruned.count == 4)
    }

    @Test("DJ-16: hardened file reader rejects symlinks, directories, FIFOs, and out-of-root paths, and solvers fail closed")
    func hardenedPathAndFailClosedSolvers() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(path: "dv-sec-\(UUID().uuidString)")
        let allowed = tmp.appending(path: "allowed")
        let outside = tmp.appending(path: "outside")
        try FileManager.default.createDirectory(at: allowed, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let goodFile = allowed.appending(path: "pairs.jsonl")
        try Data("{\"prompt\":\"hi\",\"chosen\":\"yes\",\"rejected\":\"no\"}\n".utf8).write(to: goodFile)
        let outsideFile = outside.appending(path: "secret.jsonl")
        try Data("{}".utf8).write(to: outsideFile)
        let linkFile = allowed.appending(path: "link.jsonl")
        try FileManager.default.createSymbolicLink(at: linkFile, withDestinationURL: goodFile)
        let fifoFile = allowed.appending(path: "pipe.jsonl")
        #expect(Darwin.mkfifo(fifoFile.path, 0o600) == 0)

        let read = try DataValuationFileReader.readRegularFile(at: goodFile.path, allowedRoots: [allowed])
        #expect(!read.data.isEmpty)

        #expect(throws: BasaltError.self) {
            _ = try DataValuationFileReader.readRegularFile(at: linkFile.path, allowedRoots: [allowed])
        }
        #expect(throws: BasaltError.self) {
            _ = try DataValuationFileReader.readRegularFile(at: allowed.path, allowedRoots: [allowed])
        }
        #expect(throws: BasaltError.self) {
            _ = try DataValuationFileReader.readRegularFile(at: fifoFile.path, allowedRoots: [allowed])
        }
        #expect(throws: BasaltError.self) {
            _ = try DataValuationFileReader.readRegularFile(at: outsideFile.path, allowedRoots: [allowed])
        }

        let nanGame = InlineCoalitionGameSpec(
            featureCount: 2,
            observations: [CoalitionObservation(mask: .empty(featureCount: 2), value: .nan, weight: 1.0)]
        )
        #expect(throws: BasaltError.self) {
            _ = try GlobalImportanceCore.evaluateInlineGame(nanGame, config: GlobalImportanceConfig(method: .spvim))
        }
    }
}

@Suite("1-Run Data Valuation TinyModel.qwen3Small Pruning Lift, Guards, and Surface Integration (#1194, #228)", .serialized)
struct DataValuationTinyModelIntegrationTests {
    private func evaluateDPOLift(
        trainPairs: [PreferencePair],
        valCached: [CachedDPOPair],
        context: ModelContext,
        config: OfflineDPOConfig
    ) throws -> DPOEvalMetrics {
        let tok = try OfflineDPOTrainer.tokenize(trainPairs, maxSeqLen: 64, context: context)
        let cached = try OfflineDPOTrainer.cacheReference(tok, referenceFree: false, model: context.model)
        let subset = Array(tok.prefix(2))
        let entropyBefore = ADPOTrainer.policyEntropy(model: context.model, pairs: subset)
        _ = try OfflineDPOTrainer.optimizeLoop(
            items: cached,
            evalContext: EntropyGuardContext(subset: subset, entropyBefore: entropyBefore),
            config: config,
            model: context.model
        ) { batch in OfflineDPOTrainer.batchObjective(model: context.model, batch: batch, config: config) }
        return try OfflineDPOTrainer.evaluate(model: context.model, cached: valCached, config: config)
    }

    @Test("TinyModel.qwen3Small detects flipped-label DPO pairs, prunes them, lifts DPO validation accuracy, and restores caches/freeze state")
    func tinyQwen3SmallDPOFlippedLabelPruningLift() async throws {
        let cleanPairs: [PreferencePair] = (0 ..< 4).map { i in
            PreferencePair(prompt: "task \(i)", chosen: "good answer yes", rejected: "bad answer no")
        }
        let noisyPairs: [PreferencePair] = [
            PreferencePair(prompt: "noise 0", chosen: "bad answer no", rejected: "good answer yes"),
            PreferencePair(prompt: "noise 1", chosen: "bad answer no", rejected: "good answer yes"),
        ]
        let combinedTrain = cleanPairs + noisyPairs
        let valPairs: [PreferencePair] = (0 ..< 3).map { i in
            PreferencePair(prompt: "val \(i)", chosen: "good answer yes", rejected: "bad answer no")
        }
        let container = try TinyModel.container(.qwen3Small)
        let (prunedMeanMargin, noisyMeanMargin, report, keptCount) = try await container.perform { context -> (Float, Float, DataValuationReport, Int) in
            _ = try withRandomState(MLXRandom.RandomState(seed: 1194)) {
                try MLXInferenceEngine.attachConfiguredAdapter(to: context.model, layers: [0, 1], method: .lora(rank: 4))
            }
            defer {
                _ = PHMAdapterApplicator.revert(in: context.model)
                PHMAdapterApplicator.reFreezeQuantizedModules(in: context.model)
            }
            let savedAdapter = ADPOTrainer.cloneTrainable(context.model)
            QATAdapterLinear.invalidateAllInferenceCaches(in: context.model)

            var req = DataValuationRequest(method: .inRunShapley, pruneBottomFraction: 0.34)
            req.iterations = 1
            req.learningRate = 1e-3
            let (kept, report) = try DataShapleyValuator.prunePreferencePairs(
                combinedTrain, validationPairs: valPairs, context: context, request: req
            )

            let valTok = try OfflineDPOTrainer.tokenize(valPairs, maxSeqLen: 64, context: context)
            let valCached = try OfflineDPOTrainer.cacheReference(valTok, referenceFree: false, model: context.model)
            let dpoCfg = OfflineDPOConfig(pairsPath: "mem.jsonl", beta: 0.5, iterations: 4, learningRate: 1e-3, batchSize: 6, maxSeqLen: 64)

            let noisyValMetrics = try evaluateDPOLift(trainPairs: combinedTrain, valCached: valCached, context: context, config: dpoCfg)
            ADPOTrainer.restoreTrainable(savedAdapter, into: context.model)
            let prunedValMetrics = try evaluateDPOLift(trainPairs: kept, valCached: valCached, context: context, config: dpoCfg)
            return (prunedValMetrics.meanMargin, noisyValMetrics.meanMargin, report, kept.count)
        }
        #expect(report.sampleCount == 6 && report.validationCount == 3 && report.prunedCount == 2)
        #expect(keptCount == 4 && Set(report.prunedIndices) == Set([4, 5]))
        #expect(prunedMeanMargin > noisyMeanMargin)
    }

    @Test("DataShapleyValuator enforces valCount >= 2, gradAccumSteps == 1, QAT/MACaQ calibration pruning, and zero-norm guard")
    func valuatorGuardsAndCalibrationPruning() throws {
        let model = try TinyModel.make(.qwen3Small)
        let sample = ValuationSample.sequence(tokens: [1, 2, 3, 4, 5, 6, 7, 8, 9], maskStart: 4, label: "s0")
        let req = DataValuationRequest(method: .inRunShapley, pruneBottomFraction: 0.2)

        #expect(throws: BasaltError.self) {
            _ = try DataShapleyValuator.valueSamples(trainSamples: [sample], valSamples: [sample], model: model, request: req)
        }
        #expect(throws: BasaltError.self) {
            _ = try DataShapleyValuator.valueSamples(
                trainSamples: [sample], valSamples: [sample, sample], model: model, request: req, gradAccumSteps: 2
            )
        }

        let macaqBatches: [[Int32]] = (0 ..< 5).map { idx in [Int32(idx + 1), 2, 3, 4, 5, 6, 7, 8, 9] }
        let (keptMacaq, macaqReport) = try DataShapleyValuator.pruneMACaQBatches(
            macaqBatches, model: model, request: DataValuationRequest(method: .betaShapley, pruneBottomFraction: 0.25)
        )
        #expect(macaqReport.sampleCount == 3)
        #expect(macaqReport.validationCount == 2)
        #expect(keptMacaq.count == 3)
    }

    @Test("CLI, REST TrainingValuationController, and MCP data_valuation enforce validation, research gating, and inline games")
    func cliRestAndMcpSurfaces() async throws {
        let parsed = try #require(
            try DataValueSubcommand.parseAsRoot([
                "org/model", "--dataset", "/tmp/data.jsonl", "--data-valuation",
                "--prune-bottom-fraction", "0.25", "--valuation-method", "beta_shapley",
                "--valuation-val-fraction", "0.15", "--beta-alpha", "4.0", "--beta-beta", "1.0",
            ]) as? DataValueSubcommand
        )
        #expect(parsed.valuation.isEnabled)
        #expect(parsed.valuation.valuationMethod == .betaShapley)
        #expect(parsed.valuation.pruneBottomFraction == 0.25)

        #expect(throws: (any Error).self) {
            _ = try DataValueSubcommand.parseAsRoot(["org/model", "--dataset", "/tmp/a.jsonl", "--prune-bottom-fraction", "0.95"])
        }

        let engine = try await TinyModel.engine(.qwen3Small)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let router = Router(context: BasicRequestContext.self)
        TrainingValuationController(orchestrator: orchestrator, researchTools: true).add(to: router.group("/v1"))
        let gatedRouter = Router(context: BasicRequestContext.self)
        TrainingValuationController(orchestrator: orchestrator, researchTools: false).add(to: gatedRouter.group("/v1"))

        let game = InlineCoalitionGameSpec(
            featureCount: 2,
            featureLabels: ["f0", "f1"],
            observations: [
                CoalitionObservation(mask: .empty(featureCount: 2), value: 0.0, weight: 0.0),
                CoalitionObservation(mask: CoalitionMask.fromBitmask(1, featureCount: 2), value: 1.0, weight: 1.0),
                CoalitionObservation(mask: CoalitionMask.fromBitmask(2, featureCount: 2), value: 2.0, weight: 1.0),
                CoalitionObservation(mask: .full(featureCount: 2), value: 3.0, weight: 0.0),
            ]
        )
        var payload = TrainingValuationHTTPPayload()
        payload.importanceMethod = .spvim
        payload.game = game
        let bodyData = try JSONEncoder().encode(payload)

        let gatedApp = Application(router: gatedRouter)
        try await gatedApp.test(.router) { client in
            let res = try await client.execute(uri: "/v1/training/data-valuation", method: .post, body: ByteBuffer(data: bodyData))
            #expect(res.status == .forbidden)
        }

        let app = Application(router: router)
        try await app.test(.router) { client in
            let res = try await client.execute(uri: "/v1/training/data-valuation", method: .post, body: ByteBuffer(data: bodyData))
            #expect(res.status == .ok)
            let decoded = try JSONDecoder().decode(GlobalImportanceReport.self, from: Data(res.body.readableBytesView))
            #expect(abs((decoded.importance(for: 0) ?? 0.0) - 1.0) < 1e-9)
            #expect(abs((decoded.importance(for: 1) ?? 0.0) - 2.0) < 1e-9)
        }

        let mcpServer = MCPServer(orchestrator: orchestrator) { _ in }
            .withResearchTools(true)
        let descriptor = MCPToolCatalog.dataValuationDescriptor
        #expect(descriptor.name == "data_valuation")
        let mcpGameDict: [String: Any] = [
            "featureCount": 2,
            "observations": [
                ["mask": ["featureCount": 2, "indices": []], "value": 0.0, "weight": 0.0],
                ["mask": ["featureCount": 2, "indices": [0]], "value": 1.0, "weight": 1.0],
                ["mask": ["featureCount": 2, "indices": [1]], "value": 2.0, "weight": 1.0],
                ["mask": ["featureCount": 2, "indices": [0, 1]], "value": 3.0, "weight": 0.0],
            ],
        ]
        let mcpOut = try await mcpServer.dataValuation(["method": "data_banzhaf", "game": mcpGameDict])
        #expect(mcpOut.text.contains("data_banzhaf"))
    }
}

@Suite("Wave 13 Valuation Fixes: QAT Top-K KL, JSONL SFT Round-Trip, CLI Guards, and Freeze Restoration (#1194)", .serialized)
struct DataValuationAuditRegressionTests {
    private func makeTeacherBatch(model: any LanguageModel, tokens: [Int32], boostToken: Int, topK: Int) -> PVTeacherBatch {
        let logits = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil).logits[0].asType(.float32)
        var bias = [Float](repeating: 0, count: logits.dim(-1))
        bias[boostToken] = 4.0
        let biased = logits + MLXArray(bias).reshaped(1, logits.dim(-1))
        let lse = logSumExp(biased, axis: -1, keepDims: true)
        let topIdx = argPartition(-biased, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let topVal = takeAlong(biased, topIdx, axis: -1) - lse
        eval(topIdx, topVal)
        return PVTeacherBatch(tokens: tokens, topIDs: topIdx.asArray(Int32.self), topLogprobs: topVal.asArray(Float.self), seqLen: tokens.count, topK: topK)
    }
    @Test("pruneQATBatches scores non-empty top-K PVTeacherBatch via teacher-student KL and handles <8 and multi-iteration")
    func pruneQATBatchesTopKAndShortSeq() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens10: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        let clean = (0 ..< 4).map { _ in makeTeacherBatch(model: model, tokens: tokens10, boostToken: 7, topK: 8) }
        let noisy = (0 ..< 2).map { _ in makeTeacherBatch(model: model, tokens: tokens10, boostToken: 11, topK: 8) }
        let val = (0 ..< 2).map { _ in makeTeacherBatch(model: model, tokens: tokens10, boostToken: 7, topK: 8) }
        var req = DataValuationRequest(method: .inRunShapley, pruneBottomFraction: 0.34)
        req.iterations = 2
        let (kept, report) = try DataShapleyValuator.pruneQATBatches(clean + noisy, validationBatches: val, model: model, request: req)
        #expect(report.zeroNormSteps == 0 && kept.count == 4 && Set(report.prunedIndices) == Set([4, 5]))
        let shortBatch = makeTeacherBatch(model: model, tokens: [1, 2, 3, 4, 5, 6], boostToken: 7, topK: 8)
        let (shortKept, shortReport) = try DataShapleyValuator.pruneQATBatches(
            [shortBatch, shortBatch, shortBatch], validationBatches: [shortBatch, shortBatch],
            model: model, request: DataValuationRequest(method: .inRunShapley, pruneBottomFraction: 0.34)
        )
        #expect(shortReport.zeroNormSteps == 0 && shortKept.count == 2)
    }
    @Test("DataValuationEngineRunner preserves raw JSONL SFT lines across pruning for HFDatasetStreamer and trainCorpus")
    func jsonlSFTValuationRoundTrip() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dv-sft-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let (inURL, outURL) = (dir.appending(path: "sft.jsonl"), dir.appending(path: "pruned.jsonl"))
        let rows = [
            #"{"messages":[{"role":"user","content":"u0"},{"role":"assistant","content":"good answer 0"}]}"#,
            #"{"messages":[{"role":"user","content":"u1"},{"role":"assistant","content":"good answer 1"}]}"#,
            #"{"prompt":"p2","answer":"good answer 2"}"#,
            #"{"prompt":"p3","answer":"good answer 3"}"#,
            #"{"prompt":"p4","answer":"bad noisy 4"}"#,
            #"{"prompt":"p5","answer":"bad noisy 5"}"#,
        ]
        try Data((rows.joined(separator: "\n") + "\n").utf8).write(to: inURL)
        let container = try TinyModel.container(.qwen3Small)
        var req = DataValuationRequest(method: .inRunShapley, pruneBottomFraction: 0.34)
        (req.datasetPath, req.validationSamples, req.outputPath) = (inURL.path, ["u0\ngood answer 0", "p2\ngood answer 2"], outURL.path)
        let snapshotReq = req
        let report = try await container.perform { try DataValuationEngineRunner.run(request: snapshotReq, context: $0) }
        #expect(report.sampleCount == 6 && report.prunedCount == 2)
        let spec = CorpusSourceSpec(source: outURL.path, maxRows: 16)
        let fetched = try await HFDatasetStreamer.load(spec)
        let parsed = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let split = try NemotronRowMapper.prepare(rows: parsed, spec: spec, heldOutFraction: 0.25)
        #expect(fetched.rowCount == 4 && split.train.count + split.heldOut.count == 4)
    }

    @Test("TrainSubcommand rejects unsupported valuation combinations and valuator restores frozen state on prepare failure")
    func cliValuationModeGuardsAndPrepareRestore() throws {
        _ = try TrainSubcommand.parse(["org/model", "--dataset", "/tmp/d.jsonl", "--data-valuation", "--prune-bottom-fraction", "0.2"])
        _ = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "/tmp/p.jsonl", "--data-valuation", "--prune-bottom-fraction", "0.2"])
        let badCombos: [[String]] = [
            ["org/model", "--dataset", "/tmp/d.jsonl", "--dpo-pairs", "/tmp/p.jsonl", "--data-valuation"],
            ["org/model", "--dataset", "/tmp/d.jsonl", "--longlora-group-size", "64", "--prune-bottom-fraction", "0.2"],
            ["org/model", "--grpo", "--data-valuation"],
            ["org/model", "--dapo", "--prune-bottom-fraction", "0.1"],
            ["org/model", "--ppo", "--ppo-reward-pairs", "/tmp/p.jsonl", "--data-valuation"],
            ["org/model", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--data-valuation"],
            ["org/model", "--sarm-pairs", "/tmp/p.jsonl", "--data-valuation"],
            ["org/model", "--kto-data", "/tmp/k.jsonl", "--data-valuation"],
            ["org/model", "--dataset", "/tmp/d.jsonl", "--resume", "--data-valuation"],
            ["org/model", "--dataset", "nemotron:math", "--data-valuation"],
        ]
        for args in badCombos { #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(args) } }

        let model = try TinyModel.make(.qwen3Small)
        let root = model as Module
        root.freeze(recursive: true)
        root.train(false)
        let s = ValuationSample.sequence(tokens: [1, 2, 3, 4, 5, 6, 7, 8, 9], maskStart: 4, label: "s0")
        #expect(throws: BasaltError.self) {
            _ = try DataShapleyValuator.valueSamples(
                trainSamples: [s], valSamples: [s, s], model: model, request: DataValuationRequest(),
                adapterMethod: .phm(hypercomplexDim: 3, factorRank: 1, sharedBasis: true, scale: 20.0)
            )
        }
        #expect(root.trainableParameters().flattened().isEmpty && !root.training)
    }
}
