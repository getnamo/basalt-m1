import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Synchronization

final class BatchedDecoder: Sendable {
    let slots: Int
    private let mailbox = Mutex(Mailbox())

    init(slots: Int) {
        self.slots = slots
    }

    var admittedRows: Int { mailbox.withLock { $0.admitted } }

    func checkInvariants() -> [String] {
        mailbox.withLock { $0.checkInvariants(slots: slots) }
    }

    func seat(in context: ModelContext, kvBits: Int? = nil, paged: Bool = false) -> BatchSeat? {
        context.batch.flatMap { seat(on: $0, kvBits: kvBits, paged: paged) }
    }

    func seat(on core: BatchCore, kvBits: Int? = nil, paged: Bool = false) -> BatchSeat? {
        guard core.decoder === self else { return nil }
        return mailbox.withLock { $0.seat(within: slots, kvBits: kvBits, paged: paged) }.map { BatchSeat(core: core, id: $0) }
    }

    fileprivate func leave(_ id: Int, from core: BatchCore) {
        guard mailbox.withLock({ $0.leave(id) }) else { return }
        core.model.evaluating {
            if mailbox.withLock({ $0.seated == 0 }) { core.reset() }
        }
    }

    fileprivate func take(_ id: Int, from core: BatchCore, joining arrival: BatchRow?) -> Int? {
        if arrival != nil { mailbox.withLock { $0.open(id) } }
        if mailbox.withLock({ $0.waits(id) }) {
            core.model.evaluating {
                var arrivals = arrival.map { [$0] } ?? []
                while mailbox.withLock({ $0.waits(id) }), advance(core, admitting: arrivals) { arrivals = [] }
            }
        }
        return mailbox.withLock { $0.take(id) }
    }

    private func advance(_ core: BatchCore, admitting arrivals: [BatchRow]) -> Bool {
        let ids = core.ids
        let seated = mailbox.withLock { box in ids.map { box.rows[$0] != nil } }
        let delivered = core.step(keeping: seated, admitting: arrivals)
        mailbox.withLock { box in for row in delivered { box.deliver(row) } }
        return !delivered.isEmpty
    }
}

private struct Mailbox {
    struct Mail {
        var tokens: [Int] = []
        var finished = false
    }

    struct Mode: Equatable {
        var kvBits: Int?
        var paged: Bool
    }

    var seated = 0
    var admitted = 0
    var issued = 0
    var activeMode: Mode?
    var rows: [Int: Mail] = [:]

    mutating func seat(within slots: Int, kvBits: Int?, paged: Bool = false) -> Int? {
        guard seated < slots else { return nil }
        let mode = Mode(kvBits: kvBits, paged: paged)
        if seated == 0 {
            activeMode = mode
        } else if activeMode != mode {
            return nil
        }
        seated += 1
        issued += 1
        return issued
    }

    mutating func leave(_ id: Int) -> Bool {
        seated -= 1
        rows[id] = nil
        if seated == 0 { activeMode = nil }
        return seated == 0
    }

    mutating func open(_ id: Int) {
        rows[id] = Mail()
        admitted += 1
    }

    func waits(_ id: Int) -> Bool {
        rows[id].map { $0.tokens.isEmpty && !$0.finished } ?? false
    }

    mutating func take(_ id: Int) -> Int? {
        guard rows[id]?.tokens.isEmpty == false else { return nil }
        return rows[id]?.tokens.removeFirst()
    }

    mutating func deliver(_ row: BatchDelivery) {
        rows[row.id]?.tokens.append(row.token)
        if row.finished { rows[row.id]?.finished = true }
    }

    func checkInvariants(slots: Int) -> [String] {
        var problems: [String] = []
        if !(0...slots).contains(seated) { problems.append("\(seated) rows seated in \(slots) slots") }
        if rows.count > seated { problems.append("\(rows.count) rows queued for \(seated) seats") }
        if !rows.keys.allSatisfy({ $0 >= 1 && $0 <= issued }) { problems.append("a queued row has no issued seat") }
        if admitted > issued { problems.append("\(admitted) rows admitted from \(issued) seats") }
        return problems
    }
}

typealias BatchDelivery = (id: Int, token: Int, finished: Bool)

final class BatchCore {
    let decoder: BatchedDecoder
    let model: any LanguageModel
    private var rows: [BatchRow] = []
    private var typedLayers: [BatchedLayer] = []
    private var layers: [KVCache] = []
    private var pending: MLXArray?
    private var steps = 0
    private var cachedRoutePaged: Bool?

    init(model: any LanguageModel, slots: Int) {
        self.model = model
        decoder = BatchedDecoder(slots: slots)
    }

    var ids: [Int] { rows.map(\.id) }

    func reset() {
        rows = []
        typedLayers = []
        layers = []
        pending = nil
    }

    func step(keeping seated: [Bool], admitting arrivals: [BatchRow]) -> [BatchDelivery] {
        let kept = rows.indices.filter { seated[$0] && !rows[$0].finished }
        if kept.count < rows.count { retain(kept) }
        if !arrivals.isEmpty { admit(arrivals) }
        guard let feed = pending else { return [] }
        let prefetchedTokens: [Int]?
        if rows.contains(where: \.hasDecodeHook) {
            let resolved = feed.asArray(Int.self)
            for (row, token) in zip(rows, resolved) where row.hasDecodeHook {
                row.prefetchToken(token)
            }
            prefetchedTokens = resolved
        } else {
            prefetchedTokens = nil
        }
        let stepProbe = BatchDecodeForwardProbe.make(rows: rows.map(\.probeInput))
        let logits = forwardStep(feed.reshaped(rows.count, 1), probe: stepProbe)[0..., -1, 0...]
        let next = rows.allSatisfy(\.isPlainGreedy)
            ? argMax(logits, axis: -1)
            : concatenated(rows.indices.map { rows[$0].sample(logits[$0 ..< $0 + 1]) })
        asyncEval([next] + typedLayers.flatMap { $0.innerState() })
        let tokens = prefetchedTokens ?? feed.asArray(Int.self)
        pending = next
        steps += 1
        if steps % 256 == 0 { Memory.clearCache() }
        return zip(rows, tokens).map { ($0.id, $1, $0.deliver($1)) }
    }

    private func forwardStep(_ tokens: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        guard let probe else {
            return model(tokens, cache: layers)
        }
        if let probable = model as? any BasaltProbableModel {
            return withBasaltForwardProbe(probe) {
                probable.forwardWithProbe(tokens, cache: layers, probe: probe)
            }
        }
        return withBasaltForwardProbe(probe) {
            model(tokens, cache: layers)
        }
    }

    private func retain(_ kept: [Int]) {
        rows = kept.map { rows[$0] }
        guard !kept.isEmpty else {
            typedLayers = []
            layers = []
            pending = nil
            return
        }
        let index = MLXArray(kept.map(Int32.init))
        for layer in typedLayers {
            layer.filter(rows: kept, batchIndices: index)
        }
        pending = pending?[index]
    }

    private func admit(_ arrivals: [BatchRow]) {
        if typedLayers.isEmpty {
            let needsPagedProbe = arrivals[0].layers.contains { $0 is PagedKVCache }
            let routePaged = needsPagedProbe ? resolveRoutePaged() : false
            typedLayers = arrivals[0].layers.map { BatchedLayer.make($0, routePaged: routePaged) }
            layers = typedLayers.map(\.raw)
        }
        for (index, layer) in typedLayers.enumerated() { layer.join(arrivals.map { $0.layers[index] }) }
        for row in arrivals { row.layers = [] }
        pending = concatenated((pending.map { [$0] } ?? []) + arrivals.map(\.first))
        rows += arrivals
    }

    private func resolveRoutePaged() -> Bool {
        if let cached = cachedRoutePaged { return cached }
        let attends = (try? BatchPagedKVCache.modelAttendsThroughCache(model)) ?? false
        cachedRoutePaged = attends
        return attends
    }

    static func batchLayer(_ row: KVCache) -> KVCache {
        BatchedLayer.make(row, routePaged: true).raw
    }

    static func join(_ joining: [KVCache], into layer: KVCache) {
        switch layer {
        case let recurrent as ArraysCache:
            for case let row as ArraysCache in joining where row !== recurrent { recurrent.extend(other: row) }
        case let rotating as BatchRotatingKVCache: rotating.append(joining.compactMap { $0 as? RotatingKVCache })
        case let quantized as BatchQuantizedKVCache: quantized.append(joining)
        case let paged as BatchPagedKVCache: paged.append(joining)
        case let batch as BatchKVCache: batch.append(FusedPrefillD512KVCache.unwrapping(joining).compactMap { $0 as? KVCacheSimple })
        default: break
        }
    }
}

private enum BatchedLayer {
    case kv(BatchKVCache)
    case paged(BatchPagedKVCache)
    case quantized(BatchQuantizedKVCache)
    case rotating(BatchRotatingKVCache)
    case recurrent(ArraysCache)

    static func make(_ row: KVCache, routePaged: Bool = true) -> BatchedLayer {
        switch row {
        case let recurrent as ArraysCache: .recurrent(recurrent)
        case let rotating as RotatingKVCache: .rotating(BatchRotatingKVCache(window: rotating.maxSize ?? 0))
        case let quantized as QuantizedKVCache:
            .quantized(BatchQuantizedKVCache(groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode))
        case let paged as PagedKVCache:
            .paged(BatchPagedKVCache(blockTokens: paged.pool.table.blockTokens, requiresAttentionThroughCache: routePaged))
        default: .kv(BatchKVCache())
        }
    }

    var raw: any KVCache {
        switch self {
        case .kv(let cache): cache
        case .paged(let cache): cache
        case .quantized(let cache): cache
        case .rotating(let cache): cache
        case .recurrent(let cache): cache
        }
    }

    func innerState() -> [MLXArray] {
        switch self {
        case .kv(let cache): cache.innerState()
        case .paged(let cache): cache.innerState()
        case .quantized(let cache): cache.innerState()
        case .rotating(let cache): cache.innerState()
        case .recurrent(let cache): cache.innerState()
        }
    }

    func filter(rows kept: [Int], batchIndices: MLXArray) {
        switch self {
        case .kv(let cache): cache.filter(rows: kept)
        case .paged(let cache): cache.filter(rows: kept)
        case .quantized(let cache): cache.filter(rows: kept)
        case .rotating(let cache): cache.filter(rows: kept)
        case .recurrent(let cache): cache.filter(batchIndices: batchIndices)
        }
    }

    func join(_ joining: [KVCache]) {
        switch self {
        case .kv(let cache): cache.append(FusedPrefillD512KVCache.unwrapping(joining).compactMap { $0 as? KVCacheSimple })
        case .paged(let cache): cache.append(joining)
        case .quantized(let cache): cache.append(joining)
        case .rotating(let cache): cache.append(joining.compactMap { $0 as? RotatingKVCache })
        case .recurrent(let cache):
            for case let row as ArraysCache in joining where row !== cache { cache.extend(other: row) }
        }
    }
}

final class BatchSeat {
    fileprivate let core: BatchCore
    fileprivate let id: Int

    fileprivate init(core: BatchCore, id: Int) {
        self.core = core
        self.id = id
    }

    deinit { core.decoder.leave(id, from: core) }
}

final class BatchRow {
    let id: Int
    let first: MLXArray
    var layers: [KVCache]
    var processor: (any LogitProcessor)?
    let sampler: any LogitSampler
    let maxTokens: Int?
    let stopTokens: Set<Int>
    let forwardProbe: (any ForwardProbe)?
    let hasDecodeHook: Bool
    let hiddenObservers: [any DecodeHiddenObserver]
    var produced = 0
    var finished = false

    init(id: Int, first: MLXArray, layers: [KVCache], decoding: DecodingSettings, stopTokens: Set<Int>) {
        self.id = id
        self.first = first
        self.layers = layers
        processor = decoding.processor
        sampler = decoding.sampler
        maxTokens = decoding.maxTokens
        self.stopTokens = stopTokens
        forwardProbe = decoding.forwardProbe
        hasDecodeHook = DecodeHookPipeline.hasHooks(decoding.processor)
        hiddenObservers = DecodeHookPipeline.observers(in: decoding.processor)
    }

    var isPlainGreedy: Bool { processor == nil && !hasDecodeHook && sampler is ArgMaxSampler }

    var probeInput: BatchRowProbeInput {
        BatchRowProbeInput(base: forwardProbe, observers: hiddenObservers)
    }

    func prefetchToken(_ token: Int) {
        DecodeHookPipeline.prefetchSingle(&processor, token: token)
    }

    func sample(_ logits: MLXArray) -> MLXArray {
        let token = sampler.sample(logits: processor?.process(logits: logits) ?? logits)
        processor?.didSample(token: token)
        return token
    }

    func deliver(_ token: Int) -> Bool {
        produced += 1
        finished = stopTokens.contains(token) || maxTokens.map { produced >= $0 } == true
        return finished
    }
}

package struct PatchKVRuntime {
    package let graph: CoDesignModelGraph
    package let residuals: [Int: PatchKVLowRankResidual]
}

package struct DecodingSettings {
    package var processor: (any LogitProcessor)?
    package let sampler: any LogitSampler
    package let prefill: PrefillParameters
    package let maxTokens: Int?
    package var kvBits: Int? = nil
    package var kvGroupSize: Int = 64
    package var quantizedKVStart: Int = 0
    package var kvScheme: String? = nil
    package var forwardProbe: (any ForwardProbe)? = nil
    package var patchKV: PatchKVRuntime? = nil
    package var sampling: SamplingSpecification? = nil
    package var prefillScratch: PrefillAttentionScratch? = nil
}

extension DecodingSettings {
    package init(
        processor: (any LogitProcessor)?,
        parameters: GenerateParameters,
        forwardProbe: (any ForwardProbe)? = nil
    ) {
        self.init(
            processor: processor,
            sampler: parameters.sampler(),
            prefill: parameters.prefill,
            maxTokens: parameters.maxTokens)
        self.kvBits = parameters.kvBits
        self.kvGroupSize = parameters.kvGroupSize
        self.quantizedKVStart = parameters.quantizedKVStart
        self.kvScheme = parameters.kvScheme
        self.forwardProbe = forwardProbe
        self.sampling = SamplingSpecification(parameters: parameters)
    }
}

struct BatchedTokenIterator: SelfSerializingTokenIterator {
    private var seat: BatchSeat?
    private var arrival: BatchRow?
    private var solo: ProbedTokenIterator?
    private var soloStopTokens: Set<Int> = []
    private var soloFinished = false
    private(set) var tokenCount = 0
    let maxTokens: Int?
    let promptPrefillTime: TimeInterval

    var state: LMOutput.State? { solo?.state }

    static func supportsBatchedDecode(_ model: any LanguageModel) -> Bool {
        !(model is MLXVLM.Qwen35
            || model is MLXVLM.Qwen3VL
            || model is MLXVLM.Qwen3VLMoE
            || model is MLXVLM.Qwen25VL
            || model is MLXVLM.Qwen2VL
            || model is MLXVLM.GlmOcr)
    }

    static func batchableLayers(_ cache: [KVCache], for model: (any LanguageModel)? = nil) -> [KVCache]? {
        if let model, !supportsBatchedDecode(model) {
            return nil
        }
        let isAttn: (KVCache) -> Bool = {
            type(of: $0) == KVCacheSimple.self || $0 is FusedPrefillD512KVCache || type(of: $0) == QuantizedKVCache.self || $0 is PagedKVCache
        }
        let batchable = !cache.isEmpty && cache.contains(where: isAttn)
            && cache.allSatisfy { isAttn($0) || $0 is ArraysCache || BatchRotatingKVCache.admits($0) }
        return batchable ? cache : nil
    }

    init(
        input: LMInput, model: any LanguageModel, layers: [KVCache], decoding: DecodingSettings, stopTokens: Set<Int>,
        seat: BatchSeat
    ) throws {
        let started = ContinuousClock.now
        var decoding = decoding
        var layers = layers
        var prefillState: LMOutput.State?
        decoding.processor?.prompt(input.text.tokens)
        DecodeHookPipeline.prefetchPrompt(&decoding.processor, promptTokens: input.text.tokens)
        let prefillProbe = DecodeHookPipeline.makeProbe(base: decoding.forwardProbe, processor: decoding.processor)
        let first = try seat.core.model.evaluating {
            let logits = try Self.prefillLogits(
                input: input, model: model, layers: layers, state: &prefillState, decoding: decoding, probe: prefillProbe)
            layers = FusedPrefillD512KVCache.unwrapping(layers)
            let last = logits[0..., -1, 0...]
            let first = decoding.sampler.sample(logits: decoding.processor?.process(logits: last) ?? last)
            if let kvBits = decoding.kvBits {
                maybeQuantizeKVCache(cache: &layers, kvBits: kvBits, kvGroupSize: decoding.kvGroupSize, quantizedKVStart: 0)
            }
            eval([first] + layers.flatMap { $0.innerState() })
            return first
        }
        decoding.processor?.didSample(token: first)
        if prefillState != nil {
            self.seat = nil
            self.arrival = nil
            self.solo = ProbedTokenIterator(
                prefilledToken: first, model: model, cache: layers, state: prefillState, decoding: decoding)
            self.soloStopTokens = stopTokens
        } else {
            self.seat = seat
            self.arrival = BatchRow(id: seat.id, first: first, layers: layers, decoding: decoding, stopTokens: stopTokens)
            self.solo = nil
        }
        self.maxTokens = decoding.maxTokens
        promptPrefillTime = (ContinuousClock.now - started) / .seconds(1)
    }

    static func prefillLogits(
        input: LMInput, model: any LanguageModel, layers: [KVCache], state: inout LMOutput.State?,
        decoding: DecodingSettings, probe: (any ForwardProbe)?
    ) throws -> MLXArray {
        let prepared = try withBasaltForwardProbe(probe) {
            if let scratch = decoding.prefillScratch {
                return try scratch.prepare(
                    model: model, input: input, cache: layers, state: &state, prefill: decoding.prefill)
            }
            return try model.prepare(input, cache: layers, state: state, prefill: decoding.prefill)
        }
        switch prepared {
        case .tokens(let rest):
            return DecodeHookPipeline.forwardWithProbe(
                model: model, tokens: rest.batchedForForward.tokens, cache: layers, state: &state, probe: probe)
        case .logits(let output):
            state = output.state
            return output.logits
        }
    }

    mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if var iterator = solo {
            guard !soloFinished else { return nil }
            let token = iterator.model.evaluating { iterator.next() }
            solo = iterator
            guard let token else { return nil }
            tokenCount += 1
            if soloStopTokens.contains(token) { soloFinished = true }
            return token
        }
        guard let seat, let token = seat.core.decoder.take(seat.id, from: seat.core, joining: arrival.take()) else { return nil }
        tokenCount += 1
        return token
    }
}
