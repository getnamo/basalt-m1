import Foundation
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

enum KVPhaseMode: String, CaseIterable, Sendable, CustomStringConvertible {
    case fp16
    case uniformQ4 = "uniform-q4"
    case quest16
    case kvarn
    case moba
    case nsa
    case zonedK8V4 = "zoned-k8v4"
    case zonedK8V4Evict50 = "zoned-k8v4-evict50"
    case evict50 = "evict50-fp16"

    var description: String { rawValue }

    func caches(_ model: any LanguageModel) throws -> [any KVCache] {
        let fresh = try model.newCache(parameters: nil)
        let defaults = EngineConfiguration()
        switch self {
        case .fp16, .uniformQ4:
            return fresh
        case .quest16:
            return QuestKVCache.replacingFullAttention(fresh, topK: 16)
        case .kvarn:
            return KVarNKVCache.replacingFullAttention(fresh, useQJL: KVPrecision.kvarn.useQJL)
        case .moba:
            return SageMXKVCache.replacingFullAttention(fresh, mode: .moba(topBlocks: defaults.mobaTopK))
        case .nsa:
            return SageMXKVCache.replacingFullAttention(fresh, mode: .nsa(topBlocks: defaults.mobaTopK, window: defaults.nsaWindow))
        case .zonedK8V4:
            return ZonedKVCache.replacingFullAttention(fresh, zones: .standard, precision: .k8v4)
        case .zonedK8V4Evict50:
            return ZonedKVCache.replacingFullAttention(fresh, zones: KVZones.standard.evicting(0.5), precision: .k8v4)
        case .evict50:
            return EvictingKVCache.replacingFullAttention(fresh, zones: KVZones.standard.evicting(0.5).keepingMiddleFullPrecision())
        }
    }

    func refusal(_ model: any LanguageModel) throws -> String? {
        let throughUpdate = "its full-attention layers read the whole cache through update(), so this cache would be bypassed"
        switch self {
        case .fp16, .uniformQ4:
            return nil
        case .quest16:
            return try QuestKVCache.modelAttendsThroughCache(model) ? nil : throughUpdate
        case .kvarn:
            return try KVarNKVCache.modelAttendsThroughCache(model) ? nil : throughUpdate
        case .moba:
            return try SageMXKVCache.modelAttendsThroughCache(model, mode: .moba(topBlocks: 8)) ? nil : throughUpdate
        case .nsa:
            return try SageMXKVCache.modelAttendsThroughCache(model, mode: .nsa(topBlocks: 8, window: 256)) ? nil : throughUpdate
        case .zonedK8V4:
            return try ZonedKVCache.modelAttendsThroughCache(model)
                ? nil : "\(throughUpdate), or its head dimension has no quantization group"
        case .zonedK8V4Evict50, .evict50:
            return try evictionRefusal(model, throughUpdate: throughUpdate)
        }
    }

    private func evictionRefusal(_ model: any LanguageModel, throughUpdate: String) throws -> String? {
        let uniformKeyNorms = "its full-attention key norm scales are uniform (e.g. Gemma 4 k_norm), so key L2 norms cannot rank tokens"
        let attends = try ZonedKVCache.modelAttendsThroughCache(model)
        if self == .zonedK8V4Evict50, !attends {
            return "\(throughUpdate), or its head dimension has no quantization group"
        }
        if self == .evict50, attends {
            return "its attention goes through the cache, so the engine serves --kv-evict on the zoned cache, not the fp16 evicting one"
        }
        return try LeJEPABackbone.hasUniformKeyNorms(model, caches: model.newCache(parameters: nil)) ? uniformKeyNorms : nil
    }

    func settle(_ caches: inout [any KVCache]) {
        guard self == .uniformQ4 else { return }
        maybeQuantizeKVCache(cache: &caches, kvBits: 4, quantizedKVStart: KVCacheGeometry.defaultQuantizedKVStart)
    }
}

enum KVPhaseHarness {
    struct Run {
        var caches: [any KVCache]
        var updates: [Int] = []
        var migrations: [Int] = []
    }

    struct Measured {
        let rows: MLXArray
        let layout: KVPhaseLayout
        let engaged: Int
    }

    static func migrated(_ caches: [any KVCache]) -> Int? {
        for cache in caches {
            if let zoned = cache as? ZonedKVCache { return zoned.quantizedCount + zoned.evictedCount }
            if let evicting = cache as? EvictingKVCache { return evicting.middleCount + evicting.evictedCount }
        }
        return nil
    }

    static func sageChunks(_ cache: SageMXKVCache) -> KVPhaseChunks {
        let size = SageMXKVCache.blockTokens
        switch cache.mode {
        case .sagemx:
            return KVPhaseChunks(ranges: [])
        case .moba:
            return .grid(size: size, from: size, to: (cache.indexedBlocks - 1) * size)
        case .nsa:
            return .grid(size: size, from: 0, to: cache.indexedBlocks * size)
        }
    }

    static func chunks(_ run: Run) -> KVPhaseChunks {
        for cache in run.caches {
            if let quest = cache as? QuestKVCache {
                return .grid(size: QuestKVCache.blockTokens, from: QuestKVCache.sinkTokens, to: quest.offset - QuestKVCache.windowTokens)
            }
            if let kvarn = cache as? KVarNKVCache { return .grid(size: KVarNKVCache.tileTokens, from: 0, to: kvarn.offset) }
            if let sage = cache as? SageMXKVCache { return sageChunks(sage) }
            if let zoned = cache as? ZonedKVCache { return .migrated(origin: zoned.zones.sinkTokens, totals: run.migrations) }
            if let evicting = cache as? EvictingKVCache { return .migrated(origin: evicting.zones.sinkTokens, totals: run.migrations) }
        }
        return .grid(size: QuestKVCache.blockTokens, from: 0, to: run.updates.reduce(0, +))
    }

    static func engagedSteps(_ cache: any KVCache) -> Int {
        if let quest = cache as? QuestKVCache { return quest.sparseSteps }
        if let kvarn = cache as? KVarNKVCache { return kvarn.compressedSteps }
        if let sage = cache as? SageMXKVCache { return sage.kernelSteps }
        return cache is QuantizedKVCache ? 1 : 0
    }

    static func note(_ count: Int, _ run: inout Run) {
        run.updates.append(count)
        if let total = migrated(run.caches) { run.migrations.append(total) }
    }

    static func prefill(_ model: any LanguageModel, _ prompt: [Int], _ run: inout Run) throws -> Int {
        let parameters = GenerateParameters().prefill
        guard prompt.count > parameters.resolvedStepSize() else { return 0 }
        return try parameters.forEachChunk(total: prompt.count, reserving: 1) { range in
            _ = model(MLXArray(prompt[range].map(Int32.init)).reshaped(1, -1), cache: run.caches)
            eval(run.caches)
            note(range.count, &run)
        }
    }

    static func lastRow(_ model: any LanguageModel, _ tokens: [Int], _ run: inout Run) -> MLXArray {
        let logp = KVHeadClassifier.logProbabilities(
            model, KVHeadClassifier.Probe(context: [], tail: tokens, answerRows: []), run.caches)
        let last = logp[logp.dim(0) - 1]
        eval(last)
        eval(run.caches)
        note(tokens.count, &run)
        return last
    }

    static func measure(_ model: any LanguageModel, prompt: [Int], answer: [Int], mode: KVPhaseMode) throws -> Measured {
        var run = Run(caches: try mode.caches(model))
        let processed = try prefill(model, prompt, &run)
        var feed = Array(prompt[processed...])
        var rows: [MLXArray] = []
        for token in answer {
            rows.append(lastRow(model, feed, &run))
            mode.settle(&run.caches)
            feed = [token]
        }
        let answerRows = stacked(rows, axis: 0)
        eval(answerRows)
        let engaged = run.caches.reduce(run.migrations.last ?? 0) { $0 + engagedSteps($1) }
        return Measured(
            rows: answerRows, layout: KVPhaseLayout(chunks: chunks(run), updates: run.updates, migrations: run.migrations),
            engaged: engaged)
    }

    static func scores(_ rows: MLXArray, answer: [Int]) -> (logProbabilities: [Double], correct: Bool) {
        let targets = MLXArray(answer.map(Int32.init)).reshaped(-1, 1)
        let picked = takeAlong(rows, targets, axis: -1).reshaped(-1).asArray(Float.self)
        let greedy = argMax(rows, axis: -1).asArray(Int32.self)
        return (picked.map { Double($0) }, greedy.map { Int($0) } == answer)
    }
}

extension KVPhaseHarness {
    static func filler(_ tokenizer: any MLXLMCommon.Tokenizer, length: Int, corpus: String?) throws -> (before: [Int], after: [Int]) {
        if let corpus {
            let tokens = tokenizer.encode(text: corpus, addSpecialTokens: false)
            guard tokens.count >= 2 * length else {
                throw KVPhaseFailure(description: "the corpus has \(tokens.count) tokens, a \(length)-token sweep needs \(2 * length)")
            }
            return (Array(tokens[..<length]), Array(tokens[length ..< (2 * length)]))
        }
        let sentences = KVHeadClassifier.filler.map { tokenizer.encode(text: $0 + " ", addSpecialTokens: false) }
        guard sentences.allSatisfy({ !$0.isEmpty }) else { throw KVPhaseFailure(description: "the tokenizer encodes a filler sentence to nothing") }
        var cycle: [Int] = []
        var next = 0
        while cycle.count < length {
            cycle += sentences[next % sentences.count]
            next += 1
        }
        return (cycle, cycle)
    }

    static func makePieces(_ tokenizer: any MLXLMCommon.Tokenizer, key: Int, length: Int, corpus: String?) throws -> KVPhasePieces {
        let needle = tokenizer.encode(text: KVPhaseText.needle(key: key), addSpecialTokens: false)
        let decoy = tokenizer.encode(text: KVPhaseText.needle(key: KVPhaseText.decoy(for: key)), addSpecialTokens: false)
        let question = tokenizer.encode(text: KVPhaseText.question, addSpecialTokens: false)
        let answer = tokenizer.encode(text: KVPhaseText.answer(key: key), addSpecialTokens: false)
        let digitOffset = KVPhasePieces.digitOffset(needle, decoy)
        guard !answer.isEmpty, digitOffset < needle.count else {
            throw KVPhaseFailure(description: "the tokenizer does not separate pass key \(key) from its decoy inside the needle")
        }
        let (before, after) = try filler(tokenizer, length: length, corpus: corpus)
        return KVPhasePieces(
            head: KVPhasePieces.head(withSpecials: tokenizer.encode(text: KVPhaseText.question), plain: question),
            before: before, after: after, needle: needle, digitOffset: digitOffset, question: question, answer: answer)
    }

    static func layout(_ mode: KVPhaseMode, design: KVPhaseDesign, corpus: String?, context: ModelContext) throws -> KVPhaseLayout {
        let pieces = try makePieces(context.tokenizer, key: KVPhaseText.keys[0], length: design.length, corpus: corpus)
        guard let prompt = pieces.prompt(firstDigitAt: design.length / 2, length: design.length) else {
            throw KVPhaseFailure(description: "a \(design.length)-token prompt has no room for the needle and the question")
        }
        let measured = try measure(context.model, prompt: prompt, answer: pieces.answer, mode: mode)
        Memory.clearCache()
        return measured.layout
    }

    static func cell(
        _ spec: KVPhaseCellSpec, mode: KVPhaseMode, design: KVPhaseDesign, corpus: String?, context: ModelContext
    ) throws -> KVPhaseCell {
        let pieces = try makePieces(context.tokenizer, key: spec.key, length: design.length, corpus: corpus)
        guard let prompt = pieces.prompt(firstDigitAt: spec.requested.token, length: design.length),
              let firstDigit = pieces.firstDigit(in: prompt) else {
            throw KVPhaseFailure(description: "the needle does not fit with its first digit at token \(spec.requested.token) of \(design.length)")
        }
        let dense = try measure(context.model, prompt: prompt, answer: pieces.answer, mode: .fp16)
        Memory.clearCache()
        let compressed = try mode == .fp16 ? dense : measure(context.model, prompt: prompt, answer: pieces.answer, mode: mode)
        Memory.clearCache()
        let divergence = (exp(dense.rows) * (dense.rows - compressed.rows)).sum(axis: -1).sum().item(Float.self)
        let reference = scores(dense.rows, answer: pieces.answer)
        let scored = scores(compressed.rows, answer: pieces.answer)
        return KVPhaseCell(
            mode: mode.rawValue, depth: spec.depth, key: spec.key, fold: spec.fold, promptTokens: prompt.count,
            requested: spec.requested, achieved: compressed.layout.chunks.placement(of: firstDigit, bins: design.bins),
            firstDigit: firstDigit, referenceLogProbability: reference.logProbabilities.reduce(0, +),
            logProbability: scored.logProbabilities.reduce(0, +), answerKL: Double(divergence),
            referenceCorrect: reference.correct, correct: scored.correct, engaged: compressed.engaged,
            tokenLogProbabilities: scored.logProbabilities)
    }
}
