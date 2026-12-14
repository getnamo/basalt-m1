import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct RingDistributedTokenIterator: TokenIteratorProtocol {
    var evaluatedModel: (any LanguageModel)? { model }
    private let model: any LanguageModel
    private let session: DistributedRingSession
    private let failure: RingFailureAlarm
    private(set) var state: LMOutput.State?
    let cache: [any KVCache]
    private var processor: (any LogitProcessor)?
    private let sampler: any LogitSampler

    var tokenCount = 0
    let maxTokens: Int?
    var promptPrefillTime: TimeInterval = 0
    private var pendingToken: Int?
    private var lastEmitted: Int?
    private let hasDecodeHook: Bool
    private let activeProbe: (any ForwardProbe)?

    init(
        input: LMInput,
        model: any LanguageModel,
        session: DistributedRingSession,
        parameters: GenerateParameters,
        components: GenerationComponents = .init(),
        failure: RingFailureAlarm
    ) throws {
        try components.validate(parameters: parameters)
        self.model = model
        self.session = session
        self.failure = failure
        let resolvedProcessor = components.makeProcessor(parameters: parameters)
        self.processor = resolvedProcessor
        self.sampler = parameters.sampler()
        self.maxTokens = parameters.maxTokens
        self.hasDecodeHook = DecodeHookPipeline.hasHooks(resolvedProcessor)
        self.activeProbe = DecodeHookPipeline.makeProbe(base: currentBasaltForwardProbe, processor: resolvedProcessor)

        let resetStep = try session.sendCommand(.reset)
        self.cache = ShardedKVCache.replacingFullAttention(
            try model.newCache(parameters: parameters),
            shards: session.worldSize,
            localRank: session.rank,
            transport: session.transport)
        session.markStepCompleted(resetStep)

        let started = ContinuousClock.now
        try prefill(input: input, prefill: parameters.prefill)
        self.promptPrefillTime = (ContinuousClock.now - started).inSeconds
    }

    private mutating func prefill(input: LMInput, prefill: PrefillParameters) throws {
        processor?.prompt(input.text.tokens)
        if hasDecodeHook {
            DecodeHookPipeline.prefetchPrompt(&processor, promptTokens: input.text.tokens)
        }
        let tokenIds = input.text.tokens.asType(.int32).asArray(Int32.self)
        guard !tokenIds.isEmpty else { return }

        var ranges: [Range<Int>] = []
        let processed = try prefill.forEachChunk(total: tokenIds.count) { range in
            ranges.append(range)
        }
        if processed < tokenIds.count { ranges.append(processed ..< tokenIds.count) }

        var lastLogits: MLXArray?
        for (index, range) in ranges.enumerated() {
            let isLast = index == ranges.count - 1
            let chunk = Array(tokenIds[range])
            let step = try session.sendCommand(.prefill, tokens: chunk)
            session.beginForwardStep(step)
            try autoreleasepool {
                let output = withBasaltForwardProbe(activeProbe) {
                    model(LMInput.Text(tokens: MLXArray(chunk).reshaped(1, chunk.count)), cache: cache, state: state)
                }
                state = output.state
                if isLast {
                    let tail = output.logits[0..., -1, 0...]
                    try evaluateForward(tail)
                    lastLogits = tail
                } else {
                    try evaluateForward(nil)
                }
            }
            session.markStepCompleted(step)
            prefill.progress?(range.upperBound, tokenIds.count)
        }
        if let logits = lastLogits {
            let token = sampleToken(lastRowLogits: logits)
            try evaluateArray(token)
            pendingToken = token.item(Int.self)
        }
        let summary = ShardedKVCache.fullAttentionSummary(cache)
        BasaltLogger(module: "RingAttention").info(
            "rank \(session.rank)/\(session.worldSize) prefill complete: \(summary.layers) full-attention layers hold \(summary.localTokens)/\(summary.totalTokens) tokens (\(summary.localBytes) bytes local KV)"
        )
    }

    private mutating func sampleToken(lastRowLogits: MLXArray) -> MLXArray {
        let stepLogits = processor?.process(logits: lastRowLogits) ?? lastRowLogits
        let token = sampler.sample(logits: stepLogits)
        processor?.didSample(token: token)
        return token
    }

    private func evaluateForward(_ lastRowLogits: MLXArray?) throws {
        var targets = cache.flatMap { $0.innerState() }
        if let lastRowLogits { targets.append(lastRowLogits) }
        do {
            try withError {
                if !targets.isEmpty { try checkedEval(targets) }
            }
        } catch {
            let detail = error.localizedDescription
            session.poison(detail)
            failure.trip(detail)
            throw BasaltError.inferenceHardwareFailure(reason: "Ring Attention evaluation failed: \(detail)")
        }
        if let reason = session.poisonedReason {
            failure.trip(reason)
            throw BasaltError.inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
        }
    }

    private func evaluateArray(_ array: MLXArray) throws {
        do {
            try withError { try checkedEval(array) }
        } catch {
            let detail = error.localizedDescription
            session.poison(detail)
            failure.trip(detail)
            throw BasaltError.inferenceHardwareFailure(reason: "Ring Attention evaluation failed: \(detail)")
        }
    }

    mutating func next() -> Int? {
        if failure.isTripped || session.isPoisoned {
            if let reason = session.poisonedReason { failure.trip(reason) }
            return nil
        }
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if let first = pendingToken {
            pendingToken = nil
            lastEmitted = first
            tokenCount += 1
            return first
        }
        guard let previous = lastEmitted else { return nil }
        return autoreleasepool {
            do {
                let step = try session.sendCommand(.decode, tokens: [Int32(previous)])
                session.beginForwardStep(step)
                if hasDecodeHook {
                    DecodeHookPipeline.prefetchSingle(&processor, token: previous)
                }
                let output = withBasaltForwardProbe(activeProbe) {
                    model(LMInput.Text(tokens: MLXArray([Int32(previous)]).reshaped(1, 1)), cache: cache, state: state)
                }
                state = output.state
                let tail = output.logits[0..., -1, 0...]
                try evaluateForward(tail)
                session.markStepCompleted(step)
                let sampled = sampleToken(lastRowLogits: tail)
                try evaluateArray(sampled)
                let nextId = sampled.item(Int.self)
                if tokenCount % 256 == 0 { Memory.clearCache() }
                lastEmitted = nextId
                tokenCount += 1
                return nextId
            } catch {
                let detail = session.poisonedReason ?? error.localizedDescription
                session.poison(detail)
                failure.trip(detail)
                return nil
            }
        }
    }
}
