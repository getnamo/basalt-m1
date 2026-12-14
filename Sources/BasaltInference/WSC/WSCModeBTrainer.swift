import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXLMCommon
import BasaltCore
import BasaltWSC

public struct WSCCorpusThreeWaySplit: Sendable, Equatable {
    public let tableCompile: [[Int32]]
    public let train: [[Int32]]
    public let eval: [[Int32]]

    public static func partition(
        _ sequences: [[Int32]],
        tableFraction: Double = 0.70,
        trainFraction: Double = 0.15,
        seed: UInt64 = 42
    ) throws(BasaltError) -> WSCCorpusThreeWaySplit {
        let nonEmpty = sequences.filter { $0.count >= 2 }
        guard nonEmpty.count >= 3 else {
            throw .invalidRequestStructure(
                details: "wsc_residual: 3-way A/B/C split requires at least 3 sequences with >=2 tokens, got \(nonEmpty.count)"
            )
        }
        guard tableFraction > 0, trainFraction > 0, tableFraction + trainFraction < 1 else {
            throw .invalidRequestStructure(
                details: "wsc_residual: invalid 3-way split fractions (\(tableFraction), \(trainFraction))"
            )
        }
        var indices = Array(nonEmpty.indices)
        var rng = SplitMix64(seed: seed)
        for i in stride(from: indices.count - 1, through: 1, by: -1) {
            let j = Int(rng.next() % UInt64(i + 1))
            indices.swapAt(i, j)
        }
        let tableCount = max(1, min(indices.count - 2, Int((Double(indices.count) * tableFraction).rounded(.down))))
        let remaining = indices.count - tableCount
        let trainCount = max(1, min(remaining - 1, Int((Double(indices.count) * trainFraction).rounded(.down))))
        let splitA = indices[0 ..< tableCount].map { nonEmpty[$0] }
        let splitB = indices[tableCount ..< (tableCount + trainCount)].map { nonEmpty[$0] }
        let splitC = indices[(tableCount + trainCount)...].map { nonEmpty[$0] }
        return WSCCorpusThreeWaySplit(tableCompile: splitA, train: splitB, eval: splitC)
    }
}

public struct WSCModeBCorpus: Sendable, Equatable {
    public let domain: [[Int32]]
    public let replay: [[Int32]]
    public let eval: [[Int32]]

    public init(domain: [[Int32]], replay: [[Int32]] = [], eval: [[Int32]] = []) {
        self.domain = domain
        self.replay = replay
        self.eval = eval
    }
}

public enum WSCLookupSource: Sendable {
    case archive(BWSTArchive)
    case lookup(any WSCArchiveLookup)
    case none
}

public struct WSCModeBTrainConfig: Sendable, Equatable {
    public var residualConfig: WSCResidualConfig
    public var iterations: Int
    public var batchSize: Int
    public var learningRate: Float
    public var maxSeqLen: Int
    public var seed: UInt64
    public var optimizerOptions = TrainingOptimizerOptions(kind: .adamw, weightDecay: 0.01)
    public var bwstTokenizerSHA256Hex: String? = nil

    public init(
        residualConfig: WSCResidualConfig = WSCResidualConfig(),
        iterations: Int = 50,
        batchSize: Int = 2,
        learningRate: Float = 1e-4,
        maxSeqLen: Int = 256,
        seed: UInt64 = 42
    ) {
        self.residualConfig = residualConfig
        self.iterations = iterations
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.maxSeqLen = maxSeqLen
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        try residualConfig.validate(prefix: "wsc_residual")
        guard iterations > 0 else {
            throw .invalidRequestStructure(details: "wsc_residual: iterations must be > 0, got \(iterations)")
        }
        guard batchSize > 0 else {
            throw .invalidRequestStructure(details: "wsc_residual: batchSize must be > 0, got \(batchSize)")
        }
        guard learningRate.isFinite, learningRate > 0 else {
            throw .invalidRequestStructure(details: "wsc_residual: learningRate must be positive, got \(learningRate)")
        }
        guard maxSeqLen >= 2 else {
            throw .invalidRequestStructure(details: "wsc_residual: maxSeqLen must be >= 2, got \(maxSeqLen)")
        }
    }
}

public struct WSCModeBTrainResult: Sendable, Codable, Equatable {
    public let embedPath: String
    public let stepsRun: Int
    public let finalLoss: Float
    public let initialEvalLoss: Float?
    public let finalEvalLoss: Float?
    public let finalEmptyTableEvalLoss: Float?
    public let initialGateValue: Float
    public let finalGateValue: Float
    public let replayRowsUsed: Int
    public let domainRowsUsed: Int
    public let savedDirectoryPath: String?
}

struct WSCPreparedSequenceBatch {
    static let minimumTrainingWidth = 8

    let inputs: MLXArray
    let targets: MLXArray
    let mask: MLXArray
    let inputTokens: [[UInt32]]

    static func make(sequences: [[Int32]], maxSeqLen: Int) -> WSCPreparedSequenceBatch {
        let clamped = sequences.map { row -> [Int32] in
            let limit = min(row.count, maxSeqLen + 1)
            return Array(row.prefix(limit))
        }
        let width = max(Self.minimumTrainingWidth, (clamped.map(\.count).max() ?? 2) - 1)
        var inputFlat: [Int32] = []
        var targetFlat: [Int32] = []
        var maskFlat: [Float] = []
        var tokenRows: [[UInt32]] = []
        inputFlat.reserveCapacity(clamped.count * width)
        targetFlat.reserveCapacity(clamped.count * width)
        maskFlat.reserveCapacity(clamped.count * width)
        tokenRows.reserveCapacity(clamped.count)
        for row in clamped {
            var tokenRow: [UInt32] = []
            tokenRow.reserveCapacity(width)
            for pos in 0 ..< width {
                let valid = pos + 1 < row.count
                let inTok = valid ? row[pos] : 0
                let outTok = valid ? row[pos + 1] : 0
                inputFlat.append(inTok)
                targetFlat.append(outTok)
                maskFlat.append(valid ? 1 : 0)
                tokenRow.append(UInt32(max(0, inTok)))
            }
            tokenRows.append(tokenRow)
        }
        let shape = [clamped.count, width]
        return WSCPreparedSequenceBatch(
            inputs: MLXArray(inputFlat, shape),
            targets: MLXArray(targetFlat, shape),
            mask: MLXArray(maskFlat, shape),
            inputTokens: tokenRows
        )
    }
}

struct WSCReplayBatchSchedule {
    private let domainRows: [[Int32]]
    private let replayRows: [[Int32]]
    private let replayFraction: Float
    private var rng: SplitMix64
    private var domainCursor = 0
    private var replayCursor = 0
    private(set) var domainCount = 0
    private(set) var replayCount = 0

    init(domainRows: [[Int32]], replayRows: [[Int32]], replayFraction: Float, seed: UInt64) {
        self.domainRows = domainRows
        self.replayRows = replayRows
        self.replayFraction = replayFraction
        self.rng = SplitMix64(seed: seed ^ 0x5245_504C_4159)
    }

    mutating func nextBatch(size: Int) -> [[Int32]] {
        var batch: [[Int32]] = []
        batch.reserveCapacity(size)
        for _ in 0 ..< size {
            let pickReplay = !replayRows.isEmpty && replayFraction > 0 && nextUnit() < Double(replayFraction)
            if pickReplay {
                batch.append(replayRows[replayCursor % replayRows.count])
                replayCursor += 1
                replayCount += 1
            } else {
                batch.append(domainRows[domainCursor % domainRows.count])
                domainCursor += 1
                domainCount += 1
            }
        }
        return batch
    }

    private mutating func nextUnit() -> Double {
        Double(rng.next() & 0x1F_FFFF_FFFF_FFFF) / Double(1 << 53)
    }
}

public enum WSCModeBTrainer {
    typealias StepGradFn = (Module, [MLXArray]) -> ([MLXArray], ModuleParameters)

    public static func train(
        model: any LanguageModel,
        source: WSCLookupSource,
        corpus: WSCModeBCorpus,
        config: WSCModeBTrainConfig = WSCModeBTrainConfig(),
        saveTo directory: URL? = nil
    ) async throws -> WSCModeBTrainResult {
        try config.validate()
        let usableDomain = corpus.domain.filter { $0.count >= 2 }
        let usableReplay = corpus.replay.filter { $0.count >= 2 }
        let usableEval = corpus.eval.filter { $0.count >= 2 }
        guard !usableDomain.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "wsc_residual: domain training corpus has no sequences with >= 2 tokens"
            )
        }
        let appliedPath = try WSCResidualApplicator.apply(
            to: model,
            config: config.residualConfig,
            seed: config.seed
        )
        guard let active = WSCResidualApplicator.activeLayer(in: model) else {
            throw BasaltError.inferenceError("wsc_residual: adapter layer missing after attach")
        }
        let vocabSize = active.layer.adapter.vocabSize
        let hiddenSize = active.layer.adapter.hiddenSize
        let initialGate = active.layer.adapter.gate.item(Float.self)
        let initialEvalLoss = try await evaluateLoss(
            model: model,
            sequences: usableEval,
            source: source,
            vocabSize: vocabSize,
            config: config
        )
        let loopStats = try await runTrainLoop(
            model: model,
            source: source,
            domain: usableDomain,
            replay: usableReplay,
            vocabSize: vocabSize,
            config: config
        )
        return try await finalizeResult(
            model: model,
            source: source,
            evalSequences: usableEval,
            config: config,
            state: FinalizeContext(
                appliedPath: appliedPath,
                vocabSize: vocabSize,
                hiddenSize: hiddenSize,
                initialGate: initialGate,
                initialEvalLoss: initialEvalLoss,
                lastLoss: loopStats.lastLoss,
                domainRowsUsed: loopStats.domainCount,
                replayRowsUsed: loopStats.replayCount,
                saveDirectory: directory
            )
        )
    }

    private static func runTrainLoop(
        model: any LanguageModel,
        source: WSCLookupSource,
        domain: [[Int32]],
        replay: [[Int32]],
        vocabSize: Int,
        config: WSCModeBTrainConfig
    ) async throws -> (lastLoss: Float, domainCount: Int, replayCount: Int) {
        let stepState = makeTrainingState(model: model, config: config)
        var schedule = WSCReplayBatchSchedule(
            domainRows: domain,
            replayRows: replay,
            replayFraction: config.residualConfig.replayFraction,
            seed: config.seed
        )
        var lastLoss: Float = 0
        for stepIndex in 0 ..< config.iterations {
            try Task.checkCancellation()
            let chosen = schedule.nextBatch(size: config.batchSize)
            let batch = WSCPreparedSequenceBatch.make(sequences: chosen, maxSeqLen: config.maxSeqLen)
            let dropoutSeed = config.seed &+ UInt64(stepIndex) &* 0x9E37_79B9_7F4A_7C15
            let sparse = try await buildSparseBatch(
                tokens: batch.inputTokens,
                source: source,
                vocabSize: vocabSize,
                config: config.residualConfig,
                dropoutSeed: dropoutSeed
            )
            lastLoss = try executeStep(
                model: model,
                batch: batch,
                sparse: sparse,
                optimizer: stepState.optimizer,
                lossGrad: stepState.lossGrad
            )
        }
        return (lastLoss, schedule.domainCount, schedule.replayCount)
    }

    static func makeTrainingState(
        model: any LanguageModel,
        config: WSCModeBTrainConfig
    ) -> (optimizer: TrainingOptimizer, lossGrad: StepGradFn) {
        let optimizer = TrainingOptimizerFactory.make(options: config.optimizerOptions, learningRate: config.learningRate)
        let lossGrad: StepGradFn = valueAndGrad(model: model as Module) { module, arrays in
            guard let lm = module as? any LanguageModel else {
                return [MLXArray(Float(0))]
            }
            return [MLXInferenceEngine.maskedLoss(lm, arrays[0], arrays[1], arrays[2])]
        }
        return (optimizer, lossGrad)
    }

    static func executeStep(
        model: any LanguageModel,
        batch: WSCPreparedSequenceBatch,
        sparse: WSCSparseLookupBatch,
        optimizer: TrainingOptimizer,
        lossGrad: StepGradFn
    ) throws -> Float {
        let stepLoss = MLXInferenceEngine.withTrainingMode(model as Module) {
            WSCResidualContextSlot.withBatch(sparse) {
                let (values, gradients) = lossGrad(model as Module, [batch.inputs, batch.targets, batch.mask])
                optimizer.update(model: model as Module, gradients: gradients)
                eval(model as Module, optimizer, values)
                return values[0].item(Float.self)
            }
        }
        guard stepLoss.isFinite else { throw BasaltError.nonFiniteLogits }
        return stepLoss
    }
}

extension WSCModeBTrainer {
    struct FinalizeContext {
        let appliedPath: String
        let vocabSize: Int
        let hiddenSize: Int
        let initialGate: Float
        let initialEvalLoss: Float?
        let lastLoss: Float
        let domainRowsUsed: Int
        let replayRowsUsed: Int
        let saveDirectory: URL?
    }

    static func evaluateLoss(
        model: any LanguageModel,
        sequences: [[Int32]],
        source: WSCLookupSource,
        vocabSize: Int,
        config: WSCModeBTrainConfig
    ) async throws -> Float? {
        guard !sequences.isEmpty else { return nil }
        var evalConfig = config.residualConfig
        evalConfig.tableDropout = 0
        var totalLoss: Double = 0
        var totalWeight: Double = 0
        for start in stride(from: 0, to: sequences.count, by: config.batchSize) {
            let end = min(sequences.count, start + config.batchSize)
            let batch = WSCPreparedSequenceBatch.make(sequences: Array(sequences[start ..< end]), maxSeqLen: config.maxSeqLen)
            let sparse = try await buildSparseBatch(
                tokens: batch.inputTokens,
                source: source,
                vocabSize: vocabSize,
                config: evalConfig,
                dropoutSeed: nil
            )
            let batchWeight = Double(batch.mask.sum().item(Float.self))
            guard batchWeight > 0 else { continue }
            let batchLoss = Double(evaluateSingleBatch(model: model, batch: batch, sparse: sparse))
            totalLoss += batchLoss * batchWeight
            totalWeight += batchWeight
        }
        return totalWeight > 0 ? Float(totalLoss / totalWeight) : nil
    }

    static func evaluateSingleBatch(
        model: any LanguageModel,
        batch: WSCPreparedSequenceBatch,
        sparse: WSCSparseLookupBatch
    ) -> Float {
        let wasTraining = (model as Module).training
        model.train(false)
        defer { model.train(wasTraining) }
        return WSCResidualContextSlot.withBatch(sparse) {
            let loss = MLXInferenceEngine.maskedLoss(model, batch.inputs, batch.targets, batch.mask)
            eval(loss)
            return loss.item(Float.self)
        }
    }

    static func buildSparseBatch(
        tokens: [[UInt32]],
        source: WSCLookupSource,
        vocabSize: Int,
        config: WSCResidualConfig,
        dropoutSeed: UInt64?
    ) async throws -> WSCSparseLookupBatch {
        switch source {
        case .archive(let archive):
            return try await WSCSparseBatchBuilder.build(
                tokens: tokens,
                archive: archive,
                vocabSize: vocabSize,
                config: config,
                dropoutSeed: dropoutSeed
            )
        case .lookup(let lookup):
            return WSCSparseBatchBuilder.buildSync(
                tokens: tokens,
                lookup: lookup,
                vocabSize: vocabSize,
                config: config,
                dropoutSeed: dropoutSeed
            )
        case .none:
            let seqLen = tokens.map(\.count).max() ?? 0
            return .empty(batchSize: tokens.count, seqLen: seqLen, width: config.topK)
        }
    }
}

extension WSCModeBTrainer {
    static func finalizeResult(
        model: any LanguageModel,
        source: WSCLookupSource,
        evalSequences: [[Int32]],
        config: WSCModeBTrainConfig,
        state: FinalizeContext
    ) async throws -> WSCModeBTrainResult {
        let finalEvalLoss = try await evaluateLoss(
            model: model,
            sequences: evalSequences,
            source: source,
            vocabSize: state.vocabSize,
            config: config
        )
        let finalEmptyEvalLoss = try await evaluateLoss(
            model: model,
            sequences: evalSequences,
            source: .none,
            vocabSize: state.vocabSize,
            config: config
        )
        let finalGate: Float
        if let active = WSCResidualApplicator.activeLayer(in: model) {
            eval(active.layer.adapter.gate)
            finalGate = active.layer.adapter.gate.item(Float.self)
        } else {
            finalGate = 0
        }
        if let dir = state.saveDirectory {
            let adapterConfig = WSCResidualAdapterConfiguration(
                hiddenSize: state.hiddenSize,
                config: config.residualConfig,
                embedPath: state.appliedPath,
                bwstTokenizerSHA256Hex: config.bwstTokenizerSHA256Hex
            )
            try WSCResidualAdapterContainer.save(configuration: adapterConfig, model: model, to: dir)
        }
        return WSCModeBTrainResult(
            embedPath: state.appliedPath,
            stepsRun: config.iterations,
            finalLoss: state.lastLoss,
            initialEvalLoss: state.initialEvalLoss,
            finalEvalLoss: finalEvalLoss,
            finalEmptyTableEvalLoss: finalEmptyEvalLoss,
            initialGateValue: state.initialGate,
            finalGateValue: finalGate,
            replayRowsUsed: state.replayRowsUsed,
            domainRowsUsed: state.domainRowsUsed,
            savedDirectoryPath: state.saveDirectory?.path
        )
    }
}
