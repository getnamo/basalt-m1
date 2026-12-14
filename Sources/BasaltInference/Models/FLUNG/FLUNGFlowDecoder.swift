import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum FLUNGIntegrationMethod: String, Sendable, Equatable, CaseIterable {
    case euler
    case midpoint
}

public enum FLUNGFlowSpace: String, Sendable, Equatable, CaseIterable {
    case probability
    case logit
}

public struct FLUNGFlowRequest: Sendable, Equatable {
    public var promptTokens: [Int]
    public var maxNewTokens: Int
    public var stopTokenIds: Set<Int>
    public var eosTokenId: Int?

    public init(
        promptTokens: [Int],
        maxNewTokens: Int,
        stopTokenIds: Set<Int> = [],
        eosTokenId: Int? = nil
    ) {
        self.promptTokens = promptTokens
        self.maxNewTokens = max(0, maxNewTokens)
        self.stopTokenIds = stopTokenIds
        self.eosTokenId = eosTokenId
    }
}

public struct FLUNGBlockEmission: Sendable, Equatable {
    public let blockIndex: Int
    public let tokens: [Int]
    public let stepsExecuted: Int
    public let stoppedEarly: Bool
    public let hitStopToken: Bool
}

public struct FLUNGFlowResult: Sendable, Equatable {
    public let tokens: [Int]
    public let generatedTokens: [Int]
    public let blocks: [FLUNGBlockEmission]
    public let totalFlowSteps: Int
    public let forwardEvaluations: Int
    public let earlyStoppedBlocks: Int
}

public struct FLUNGFlowStep: Sendable, Equatable {
    public let index: Int
    public let t: Float
    public let nextT: Float

    public var dt: Float { nextT - t }
    public var midpointT: Float { t + 0.5 * dt }

    public static func schedule(steps: Int) -> [FLUNGFlowStep] {
        let count = max(1, steps)
        let inv = Float(1.0) / Float(count)
        return (0 ..< count).map { idx in
            let start = Float(idx) * inv
            let end = (idx + 1 == count) ? Float(1.0) : Float(idx + 1) * inv
            return FLUNGFlowStep(index: idx, t: start, nextT: end)
        }
    }
}

public struct FLUNGStableStopTracker: Sendable, Equatable {
    public let patience: Int
    public private(set) var previousTokens: [Int]?
    public private(set) var consecutiveUnchanged: Int = 0

    public init(patience: Int) {
        self.patience = max(0, patience)
    }

    public mutating func observe(_ tokens: [Int]) -> Bool {
        if let previous = previousTokens, previous == tokens {
            consecutiveUnchanged += 1
        } else {
            previousTokens = tokens
            consecutiveUnchanged = 0
        }
        return patience > 0 && consecutiveUnchanged >= patience
    }
}

public struct FLUNGFlowDecoderConfig: Sendable, Equatable {
    public var blockSize: Int
    public var flowSteps: Int
    public var stableStop: Int
    public var method: FLUNGIntegrationMethod
    public var space: FLUNGFlowSpace
    public var temperature: Float
    public var noiseScale: Float
    public var seed: UInt64?

    public init(
        configuration: FLUNGConfiguration,
        method: FLUNGIntegrationMethod = .euler,
        space: FLUNGFlowSpace = .probability,
        temperature: Float = 1.0,
        noiseScale: Float = 0.0,
        seed: UInt64? = nil
    ) {
        self.blockSize = configuration.blockSize
        self.flowSteps = configuration.flowSteps
        self.stableStop = configuration.stableStop
        self.method = method
        self.space = space
        self.temperature = temperature
        self.noiseScale = noiseScale
        self.seed = seed
    }

    public init(
        blockSize: Int = FLUNGConfiguration.defaultBlockSize,
        flowSteps: Int = FLUNGConfiguration.defaultFlowSteps,
        stableStop: Int = FLUNGConfiguration.defaultStableStop,
        method: FLUNGIntegrationMethod = .euler,
        space: FLUNGFlowSpace = .probability
    ) {
        self.blockSize = blockSize
        self.flowSteps = flowSteps
        self.stableStop = stableStop
        self.method = method
        self.space = space
        self.temperature = 1.0
        self.noiseScale = 0.0
        self.seed = nil
    }

    public func validated() throws(BasaltError) -> FLUNGFlowDecoderConfig {
        guard blockSize >= 1, flowSteps >= 1, stableStop >= 0 else {
            throw .modelConfigurationInvalid(
                path: FLUNGConfiguration.modelType,
                reason: "flung decoder requires blockSize >= 1, flowSteps >= 1, and stableStop >= 0"
            )
        }
        guard temperature.isFinite, temperature >= 0, noiseScale.isFinite, noiseScale >= 0 else {
            throw .modelConfigurationInvalid(
                path: FLUNGConfiguration.modelType,
                reason: "flung decoder requires finite non-negative temperature and noiseScale"
            )
        }
        return self
    }
}

public protocol FLUNGBlockFlowPredictor {
    var vocabularySize: Int { get }
    var blockSize: Int { get }
    func newFlowCache() throws -> [any KVCache]
    func prefillPrefix(tokens: MLXArray, cache: [any KVCache])
    func commitBlock(tokens: MLXArray, cache: [any KVCache])
    func predictBlockLogits(probabilities: MLXArray, timestep: Float, cache: [any KVCache]?) -> MLXArray
}

public struct FLUNGFlowSession<Predictor: FLUNGBlockFlowPredictor> {
    let predictor: Predictor
    let config: FLUNGFlowDecoderConfig
    let cache: [any KVCache]
    let schedule: [FLUNGFlowStep]
    let allStopTokens: Set<Int>
    let promptTokens: [Int]
    var generatedTokens: [Int] = []
    var blocks: [FLUNGBlockEmission] = []
    var remainingTokens: Int
    var prefilled = false
    var finished: Bool
    var totalFlowSteps = 0
    var forwardEvaluations = 0
    var earlyStoppedBlocks = 0

    public init(
        predictor: Predictor,
        request: FLUNGFlowRequest,
        config: FLUNGFlowDecoderConfig
    ) throws {
        let validated = try config.validated()
        self.predictor = predictor
        self.config = validated
        self.cache = try predictor.newFlowCache()
        self.schedule = FLUNGFlowStep.schedule(steps: validated.flowSteps)
        self.allStopTokens = request.stopTokenIds.union(request.eosTokenId.map { [$0] } ?? [])
        self.promptTokens = request.promptTokens
        self.remainingTokens = max(0, request.maxNewTokens)
        self.finished = request.maxNewTokens <= 0
    }

    public var isFinished: Bool { finished }
    public var currentCacheOffset: Int { cache.first?.offset ?? 0 }

    public mutating func prefillIfNeeded() {
        guard !prefilled else { return }
        prefilled = true
        guard !finished, !promptTokens.isEmpty else { return }
        let promptTensor = MLXArray(promptTokens.map(Int32.init))[.newAxis, 0...]
        predictor.prefillPrefix(tokens: promptTensor, cache: cache)
        forwardEvaluations += 1
    }

    public mutating func nextBlock() -> FLUNGBlockEmission? {
        guard !finished else { return nil }
        prefillIfNeeded()
        guard remainingTokens > 0 else {
            finished = true
            return nil
        }
        let activeLength = min(config.blockSize, remainingTokens)
        let blockIndex = blocks.count
        let outcome = solveBlock(length: activeLength, blockIndex: blockIndex)
        let (emitted, hitStop) = applyStopTokens(outcome.tokens)
        generatedTokens.append(contentsOf: emitted)
        remainingTokens = max(0, remainingTokens - emitted.count)
        totalFlowSteps += outcome.stepsExecuted
        if outcome.stoppedEarly { earlyStoppedBlocks += 1 }
        if !hitStop, remainingTokens > 0 {
            let blockTensor = MLXArray(emitted.map(Int32.init))[.newAxis, 0...]
            predictor.commitBlock(tokens: blockTensor, cache: cache)
            forwardEvaluations += 1
        } else {
            finished = true
        }
        let emission = FLUNGBlockEmission(
            blockIndex: blockIndex,
            tokens: emitted,
            stepsExecuted: outcome.stepsExecuted,
            stoppedEarly: outcome.stoppedEarly,
            hitStopToken: hitStop
        )
        blocks.append(emission)
        return emission
    }

    public func buildResult() -> FLUNGFlowResult {
        FLUNGFlowResult(
            tokens: promptTokens + generatedTokens,
            generatedTokens: generatedTokens,
            blocks: blocks,
            totalFlowSteps: totalFlowSteps,
            forwardEvaluations: forwardEvaluations,
            earlyStoppedBlocks: earlyStoppedBlocks
        )
    }
}

extension FLUNGFlowSession {
    private struct BlockSolveOutcome {
        let tokens: [Int]
        let stepsExecuted: Int
        let stoppedEarly: Bool
    }

    private mutating func solveBlock(length: Int, blockIndex: Int) -> BlockSolveOutcome {
        var state = initialFlowState(length: length, blockIndex: blockIndex)
        var tracker = FLUNGStableStopTracker(patience: config.stableStop)
        var stepsExecuted = 0
        var stoppedEarly = false
        var earlyTokens: [Int]?

        for step in schedule {
            stepsExecuted += 1
            let (nextState, candidateIds) = advanceStep(state: state, step: step)
            state = nextState
            eval(state, candidateIds)
            let stepTokens = candidateIds.asArray(Int32.self).map(Int.init)
            if tracker.observe(stepTokens) {
                stoppedEarly = true
                earlyTokens = stepTokens
                break
            }
        }
        if let earlyTokens {
            return BlockSolveOutcome(tokens: earlyTokens, stepsExecuted: stepsExecuted, stoppedEarly: true)
        }
        let finalIds = argMax(state, axis: -1)[0]
        eval(finalIds)
        return BlockSolveOutcome(
            tokens: finalIds.asArray(Int32.self).map(Int.init),
            stepsExecuted: stepsExecuted,
            stoppedEarly: stoppedEarly
        )
    }

    private mutating func advanceStep(state: MLXArray, step: FLUNGFlowStep) -> (MLXArray, MLXArray) {
        let (velocity, firstIds) = evaluateVelocity(state: state, t: step.t)
        if config.method == .euler {
            let next = normalizeState(state + step.dt * velocity)
            return (next, firstIds)
        }
        let midState = normalizeState(state + (0.5 * step.dt) * velocity)
        let (midVelocity, midIds) = evaluateVelocity(state: midState, t: step.midpointT)
        let next = normalizeState(state + step.dt * midVelocity)
        return (next, midIds)
    }

    private mutating func evaluateVelocity(state: MLXArray, t: Float) -> (MLXArray, MLXArray) {
        let probs = config.space == .probability ? state : softmax(state, axis: -1)
        let logits = predictor.predictBlockLogits(probabilities: probs, timestep: t, cache: cache).asType(.float32)
        forwardEvaluations += 1
        let temp = max(config.temperature, Float(1e-4))
        let scaled = logits / temp
        let target = config.space == .probability
            ? softmax(scaled, axis: -1)
            : scaled - logSumExp(scaled, axis: -1, keepDims: true)
        let denom = max(Float(1.0) - t, Float(1e-4))
        let velocity = (target - state) / denom
        return (velocity, argMax(logits, axis: -1)[0])
    }

    private func initialFlowState(length: Int, blockIndex: Int) -> MLXArray {
        let vocab = max(1, predictor.vocabularySize)
        if config.noiseScale > 0 {
            let seed = (config.seed ?? 0) &+ UInt64(blockIndex)
            let noise = withRandomState(MLXRandom.RandomState(seed: seed)) {
                MLXRandom.normal([1, length, vocab], dtype: .float32) * config.noiseScale
            }
            return config.space == .probability ? softmax(noise, axis: -1) : noise
        }
        if config.space == .probability {
            return MLXArray.full([1, length, vocab], values: MLXArray(Float(1.0) / Float(vocab)), dtype: .float32)
        }
        return MLXArray.zeros([1, length, vocab], dtype: .float32)
    }

    private func normalizeState(_ raw: MLXArray) -> MLXArray {
        guard config.space == .probability else { return raw }
        let nonNegative = maximum(raw, MLXArray(Float(0)))
        let total = maximum(sum(nonNegative, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
        return nonNegative / total
    }

    private func applyStopTokens(_ tokens: [Int]) -> (tokens: [Int], hitStop: Bool) {
        guard !allStopTokens.isEmpty, let index = tokens.firstIndex(where: { allStopTokens.contains($0) }) else {
            return (tokens, false)
        }
        return (Array(tokens[...index]), true)
    }
}

public enum FLUNGFlowDecoder {
    public static func generate(
        predictor: some FLUNGBlockFlowPredictor,
        request: FLUNGFlowRequest,
        config: FLUNGFlowDecoderConfig
    ) throws -> FLUNGFlowResult {
        var session = try FLUNGFlowSession(predictor: predictor, request: request, config: config)
        while session.nextBlock() != nil {}
        return session.buildResult()
    }

    public static func generate(
        model: FLUNGModel,
        promptTokens: [Int],
        maxNewTokens: Int,
        config: FLUNGFlowDecoderConfig? = nil
    ) throws -> FLUNGFlowResult {
        let resolvedConfig = config ?? FLUNGFlowDecoderConfig(configuration: model.configuration)
        let request = FLUNGFlowRequest(
            promptTokens: promptTokens,
            maxNewTokens: maxNewTokens,
            eosTokenId: model.configuration.eosTokenId
        )
        return try generate(predictor: model, request: request, config: resolvedConfig)
    }
}
