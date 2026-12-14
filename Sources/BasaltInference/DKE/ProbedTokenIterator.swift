import Foundation
import MLX
import MLXLMCommon

package struct ProbedTokenIterator: TokenIteratorProtocol {
    package var evaluatedModel: (any LanguageModel)? { model }
    let model: any LanguageModel
    package private(set) var state: LMOutput.State?
    var y: LMInput.Text
    private(set) var cache: [any KVCache]
    var processor: (any LogitProcessor)?
    let sampler: any LogitSampler
    package var tokenCount = 0
    package let maxTokens: Int?
    package var promptPrefillTime: TimeInterval = 0
    private let kvBits: Int?
    private let kvGroupSize: Int
    private let quantizedKVStart: Int
    private let kvScheme: String?
    private let hasDecodeHook: Bool
    private let activeProbe: (any ForwardProbe)?
    private let patchGraph: CoDesignModelGraph?
    private let patchResiduals: [Int: PatchKVLowRankResidual]
    private let classicPEFT: ClassicPEFTServingRuntime?

    package init(
        input: LMInput,
        model: any LanguageModel,
        cache: [any KVCache]? = nil,
        parameters: GenerateParameters,
        components: GenerationComponents = .init(),
        forwardProbe: (any ForwardProbe)? = nil
    ) throws {
        try components.validate(parameters: parameters)
        let resolvedCache = try cache ?? model.newCache(parameters: parameters)
        let decoding = DecodingSettings(
            processor: components.makeProcessor(parameters: parameters),
            parameters: parameters,
            forwardProbe: forwardProbe)
        try self.init(input: input, model: model, cache: resolvedCache, state: nil, decoding: decoding)
    }

    package init(
        input: LMInput,
        model: any LanguageModel,
        cache: [any KVCache]? = nil,
        state: LMOutput.State? = nil,
        decoding: DecodingSettings,
        classicPEFT: ClassicPEFTServingRuntime? = nil
    ) throws {
        let resolvedCache = try cache ?? model.newCache(parameters: nil)
        self.model = model
        self.state = state
        self.y = input.text
        self.cache = resolvedCache
        self.processor = decoding.processor
        self.sampler = decoding.sampler
        self.maxTokens = decoding.maxTokens
        self.kvBits = decoding.kvBits
        self.kvGroupSize = decoding.kvGroupSize
        self.quantizedKVStart = decoding.quantizedKVStart
        self.kvScheme = decoding.kvScheme
        self.hasDecodeHook = DecodeHookPipeline.hasHooks(decoding.processor)
        self.activeProbe = DecodeHookPipeline.makeProbe(base: decoding.forwardProbe, processor: decoding.processor)
        self.patchGraph = decoding.patchKV?.graph
        self.patchResiduals = decoding.patchKV?.residuals ?? [:]
        self.classicPEFT = classicPEFT
        let started = ContinuousClock.now
        try prepare(input: input, prefill: decoding.prefill, scratch: decoding.prefillScratch)
        self.promptPrefillTime = (ContinuousClock.now - started).inSeconds
    }

    package init(
        prefilledToken: MLXArray,
        model: any LanguageModel,
        cache: [any KVCache],
        state: LMOutput.State?,
        decoding: DecodingSettings
    ) {
        self.model = model
        self.state = state
        self.y = LMInput.Text(tokens: prefilledToken)
        self.cache = cache
        self.processor = decoding.processor
        self.sampler = decoding.sampler
        self.maxTokens = decoding.maxTokens
        self.kvBits = decoding.kvBits
        self.kvGroupSize = decoding.kvGroupSize
        self.quantizedKVStart = decoding.quantizedKVStart
        self.kvScheme = decoding.kvScheme
        self.hasDecodeHook = DecodeHookPipeline.hasHooks(decoding.processor)
        self.activeProbe = DecodeHookPipeline.makeProbe(base: decoding.forwardProbe, processor: decoding.processor)
        self.patchGraph = decoding.patchKV?.graph
        self.patchResiduals = decoding.patchKV?.residuals ?? [:]
        self.classicPEFT = nil
        self.promptPrefillTime = 0
        asyncEval(self.y.tokens)
    }

    private mutating func prepare(
        input: LMInput,
        prefill: PrefillParameters,
        scratch: PrefillAttentionScratch? = nil
    ) throws {
        processor?.prompt(input.text.tokens)
        if hasDecodeHook {
            DecodeHookPipeline.prefetchPrompt(&processor, promptTokens: input.text.tokens)
        }
        if let classicPEFT, classicPEFT.requiresCoDesignForward {
            try prepareCoDesignChunks(tokens: input.text.tokens, prefill: prefill) { chunk, activeCache in
                classicPEFT.forward(tokens: chunk, cache: activeCache)
            }
            return
        }
        if let patchGraph, !patchResiduals.isEmpty {
            let residuals = patchResiduals
            try prepareCoDesignChunks(tokens: input.text.tokens, prefill: prefill) { chunk, activeCache in
                patchGraph.forward(tokens: chunk, cache: activeCache, patchResiduals: residuals)
            }
            return
        }
        var prepareState = state
        let prepared = try Qwen4Model.withPrefillGDNMode(cache) {
            try withBasaltForwardProbe(activeProbe) {
                if let scratch {
                    return try scratch.prepare(
                        model: model, input: input, cache: cache, state: &prepareState, prefill: prefill)
                }
                return try model.prepare(input, cache: cache, state: prepareState, prefill: prefill)
            }
        }
        state = prepareState
        switch prepared {
        case .tokens(let tokens):
            let remaining = tokens.tokens.ndim == 0 ? 0 : tokens.tokens.dim(-1)
            let received = input.text.tokens.ndim == 0 ? 0 : input.text.tokens.dim(-1)
            precondition(
                remaining <= received,
                "LanguageModel.prepare returned more tokens than it received")
            y = tokens
            let token = Qwen4Model.withPrefillGDNMode(cache) { step(previous: y) }
            y = .init(tokens: token)
            asyncEval(y.tokens)
            let total = input.text.tokens.size
            prefill.progress?(total, total)
        case .logits(let result):
            state = result.state
            y = .init(tokens: convertToToken(logits: result.logits))
            asyncEval(y.tokens)
        }
        quantizeCache()
    }

    private mutating func convertToToken(logits: MLXArray) -> MLXArray {
        let last = logits[0..., -1, 0...]
        let processed = processor?.process(logits: last) ?? last
        let token = sampler.sample(logits: processed)
        processor?.didSample(token: token)
        return token
    }

    private mutating func step(previous: LMInput.Text) -> MLXArray {
        let logits = withPreparedCache(cache, lengths: previous.sequenceLengths) {
            forward(previous)
        }
        quantizeCache()
        return convertToToken(logits: logits)
    }

    private mutating func forward(_ input: LMInput.Text) -> MLXArray {
        let activeCache = cache.isEmpty ? nil : cache
        let batched = input.batchedForForward
        if let classicPEFT, classicPEFT.requiresCoDesignForward {
            return classicPEFT.forward(tokens: batched.tokens, cache: activeCache)
        }
        if let patchGraph, !patchResiduals.isEmpty {
            return patchGraph.forward(tokens: batched.tokens, cache: activeCache, patchResiduals: patchResiduals)
        }
        if let probe = activeProbe {
            if state == nil, let probable = model as? any BasaltProbableModel {
                return withBasaltForwardProbe(probe) {
                    probable.forwardWithProbe(batched.tokens, cache: activeCache, probe: probe)
                }
            }
            return withBasaltForwardProbe(probe) {
                let result = model(batched, cache: activeCache, state: state)
                state = result.state
                return result.logits
            }
        }
        let result = model(batched, cache: activeCache, state: state)
        state = result.state
        return result.logits
    }
}

package extension LMInput.Text {
    var batchedForForward: LMInput.Text {
        switch tokens.ndim {
        case 0: LMInput.Text(tokens: tokens.reshaped(1, 1), mask: mask)
        case 1: self[text: .newAxis]
        case 2: self
        default: LMInput.Text(tokens: tokens.reshaped(tokens.dim(0), -1), mask: mask)
        }
    }
}

extension ProbedTokenIterator {
    private mutating func quantizeCache() {
        guard kvBits != nil || kvScheme != nil else { return }
        maybeQuantizeKVCache(
            cache: &cache,
            kvBits: kvBits,
            kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart,
            kvScheme: kvScheme)
    }

    package mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }
        return autoreleasepool {
            let previousY = y
            let prefetchedToken: Int?
            if hasDecodeHook {
                let resolved = previousY.tokens.item(Int.self)
                DecodeHookPipeline.prefetchSingle(&processor, token: resolved)
                prefetchedToken = resolved
            } else {
                prefetchedToken = nil
            }
            let token = step(previous: previousY)
            y = .init(tokens: token)
            asyncEval([token] + cache.flatMap { $0.state })
            if tokenCount % 256 == 0 {
                MLX.Memory.clearCache()
            }
            tokenCount += 1
            return prefetchedToken ?? previousY.tokens.item(Int.self)
        }
    }
}

extension ProbedTokenIterator {
    mutating func prepareCoDesignChunks(
        tokens: MLXArray,
        prefill: PrefillParameters,
        forwardChunk: (MLXArray, [any KVCache]?) -> MLXArray
    ) throws {
        let flat = tokens.ndim > 1 ? tokens : tokens.reshaped(1, tokens.dim(0))
        let total = flat.dim(1)
        let step = Swift.max(1, prefill.stepSize ?? 512)
        var start = 0
        var lastLogits: MLXArray?
        while start < total {
            try Task.checkCancellation()
            let stop = Swift.min(total, start + step)
            let chunk = flat[0..., start ..< stop]
            let activeCache = cache.isEmpty ? nil : cache
            lastLogits = forwardChunk(chunk, activeCache)
            eval(cache.flatMap { $0.state })
            quantizeCache()
            prefill.progress?(stop, total)
            start = stop
        }
        if let lastLogits {
            y = .init(tokens: convertToToken(logits: lastLogits))
            asyncEval(y.tokens)
        }
    }
}
