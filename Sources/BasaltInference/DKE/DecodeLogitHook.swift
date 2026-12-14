import Foundation
import MLX
import MLXLMCommon

public protocol DecodeHiddenObserver: AnyObject {
    var observedLayer: Int { get }
    var preservesSequencePositions: Bool { get }
    func observeResidual(_ hidden: MLXArray)
    func selectSequencePosition(_ index: Int?)
    func clearObservedState()
}

extension DecodeHiddenObserver {
    public var preservesSequencePositions: Bool { false }
    public func selectSequencePosition(_ index: Int?) {}
    public func clearObservedState() {}
}

public enum DecodeHookPlacement: Sendable, Equatable {
    case rawLogits
    case postPenalty
}

public protocol DecodeLogitHook: LogitProcessor {
    var hiddenObserver: (any DecodeHiddenObserver)? { get }
    var bypassesStochasticFilters: Bool { get }
    var hookPlacement: DecodeHookPlacement { get }
    var isDKEEmitting: Bool { get }
    mutating func prefetchTokens(_ tokens: Span<UInt32>)
    mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>)
    mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int)
    mutating func prepareSpeculativeReplay()
    mutating func endSpeculativeRound()
}

extension DecodeLogitHook {
    public var bypassesStochasticFilters: Bool { false }
    public var hookPlacement: DecodeHookPlacement { .postPenalty }
    public var isDKEEmitting: Bool { false }

    public mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>) {
        var fed: [UInt32] = []
        fed.reserveCapacity(1 + draft.count)
        fed.append(last)
        for index in draft.indices {
            fed.append(draft[index])
        }
        prefetchTokens(fed.span)
    }

    public mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int) {}
    public mutating func prepareSpeculativeReplay() {}
    public mutating func endSpeculativeRound() {}
}

private enum BasaltForwardProbeSlot {
    static let key = "basalt.inference.currentForwardProbe"

    static var current: (any ForwardProbe)? {
        Thread.current.threadDictionary[key] as? any ForwardProbe
    }

    static func withValue<R>(_ probe: (any ForwardProbe)?, _ body: () throws -> R) rethrows -> R {
        let dict = Thread.current.threadDictionary
        let previous = dict[key]
        if probe == nil && previous == nil {
            return try body()
        }
        if let probe {
            dict[key] = probe
        } else {
            dict.removeObject(forKey: key)
        }
        defer {
            if let previous {
                dict[key] = previous
            } else {
                dict.removeObject(forKey: key)
            }
        }
        return try body()
    }
}

package func withBasaltForwardProbe<R>(_ probe: (any ForwardProbe)?, _ body: () throws -> R) rethrows -> R {
    try BasaltForwardProbeSlot.withValue(probe) {
        try withForwardProbe(probe, body)
    }
}

package var currentBasaltForwardProbe: (any ForwardProbe)? {
    BasaltForwardProbeSlot.current
}

final class DecodeForwardProbe: ForwardProbe, WSCResidualBatchResolver {
    private let base: (any ForwardProbe)?
    private let observersByLayer: [Int: [any DecodeHiddenObserver]]

    init(base: (any ForwardProbe)?, observers: [any DecodeHiddenObserver]) {
        self.base = base
        var grouped: [Int: [any DecodeHiddenObserver]] = [:]
        for observer in observers {
            grouped[observer.observedLayer, default: []].append(observer)
        }
        self.observersByLayer = grouped
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let current = base?.residual(layer: layer, hidden) ?? hidden
        if let observers = observersByLayer[layer] {
            var lastOnly: MLXArray?
            for observer in observers {
                if observer.preservesSequencePositions || current.ndim != 3 || current.dim(1) <= 1 {
                    observer.observeResidual(current)
                } else {
                    let sliced = lastOnly ?? current[0..., (current.dim(1) - 1)..., 0...]
                    lastOnly = sliced
                    observer.observeResidual(sliced)
                }
            }
        }
        return current
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        base?.attentionWeights(layer: layer, weights)
    }

    func wantsAttention(layer: Int) -> Bool {
        base?.wantsAttention(layer: layer) ?? false
    }

    func headMask(layer: Int) -> MLXArray? {
        base?.headMask(layer: layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {
        base?.routerLogits(layer: layer, logits)
    }

    func expertMask(layer: Int) -> MLXArray? {
        base?.expertMask(layer: layer)
    }

    func headOutputs(layer: Int, _ perHead: MLXArray) {
        base?.headOutputs(layer: layer, perHead)
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        base?.routerTopK(layer: layer, indices: indices, gates: gates)
    }

    func resolveSparseBatch(forTokens tokens: MLXArray, width: Int, n0: Float) -> WSCSparseLookupBatch {
        let batchSize = tokens.dim(0)
        let seqLen = tokens.dim(1)
        guard batchSize == 1,
              let state = observersByLayer[-1]?.compactMap({ $0 as? WSCResidualRuntimeState }).first
        else {
            return .empty(batchSize: batchSize, seqLen: seqLen, width: width)
        }
        let ids = tokens.asType(.uint32).asArray(UInt32.self)
        return state.consumeSparseBatch(forTokens: ids, width: width, n0: n0)
    }
}

struct BatchRowProbeInput {
    let base: (any ForwardProbe)?
    let observers: [any DecodeHiddenObserver]
}

final class BatchDecodeForwardProbe: ForwardProbe, WSCResidualBatchResolver {
    private let rowBases: [(row: Int, probe: any ForwardProbe)]
    private let observersByLayer: [Int: [(row: Int, observer: any DecodeHiddenObserver)]]
    private let rowCount: Int

    init(
        rowCount: Int,
        rowBases: [(row: Int, probe: any ForwardProbe)],
        observersByLayer: [Int: [(row: Int, observer: any DecodeHiddenObserver)]]
    ) {
        self.rowCount = rowCount
        self.rowBases = rowBases
        self.observersByLayer = observersByLayer
    }

    static func make(rows: [BatchRowProbeInput]) -> BatchDecodeForwardProbe? {
        var bases: [(row: Int, probe: any ForwardProbe)] = []
        var grouped: [Int: [(row: Int, observer: any DecodeHiddenObserver)]] = [:]
        for (index, row) in rows.enumerated() {
            if let base = row.base {
                bases.append((index, base))
            }
            for observer in row.observers {
                grouped[observer.observedLayer, default: []].append((index, observer))
            }
        }
        guard !bases.isEmpty || !grouped.isEmpty else { return nil }
        return BatchDecodeForwardProbe(rowCount: rows.count, rowBases: bases, observersByLayer: grouped)
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let canSlice = hidden.ndim >= 1 && hidden.dim(0) == rowCount
        var current = hidden
        if !rowBases.isEmpty {
            current = applyRowBases(layer: layer, hidden: current, canSlice: canSlice)
        }
        if canSlice, let targets = observersByLayer[layer] {
            for (row, observer) in targets {
                let slice = current[row ..< row + 1]
                let observed = slice.ndim == 3 && slice.dim(1) > 1
                    ? slice[0..., (slice.dim(1) - 1)..., 0...]
                    : slice
                observer.observeResidual(observed)
            }
        }
        return current
    }

    private func applyRowBases(layer: Int, hidden: MLXArray, canSlice: Bool) -> MLXArray {
        if rowBases.count == rowCount, rowBases.allSatisfy({ $0.probe === rowBases[0].probe }) {
            return rowBases[0].probe.residual(layer: layer, hidden)
        }
        guard canSlice else { return hidden }
        var baseMap: [Int: any ForwardProbe] = [:]
        for entry in rowBases { baseMap[entry.row] = entry.probe }
        let slices = (0 ..< rowCount).map { row -> MLXArray in
            let slice = hidden[row ..< row + 1]
            return baseMap[row]?.residual(layer: layer, slice) ?? slice
        }
        return concatenated(slices, axis: 0)
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        for entry in rowBases { entry.probe.attentionWeights(layer: layer, weights) }
    }

    func wantsAttention(layer: Int) -> Bool {
        rowBases.contains { $0.probe.wantsAttention(layer: layer) }
    }

    func headMask(layer: Int) -> MLXArray? {
        rowBases.first?.probe.headMask(layer: layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {
        for entry in rowBases { entry.probe.routerLogits(layer: layer, logits) }
    }

    func expertMask(layer: Int) -> MLXArray? {
        rowBases.first?.probe.expertMask(layer: layer)
    }

    func headOutputs(layer: Int, _ perHead: MLXArray) {
        for entry in rowBases { entry.probe.headOutputs(layer: layer, perHead) }
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        for entry in rowBases { entry.probe.routerTopK(layer: layer, indices: indices, gates: gates) }
    }

    func resolveSparseBatch(forTokens tokens: MLXArray, width: Int, n0: Float) -> WSCSparseLookupBatch {
        let batchSize = tokens.dim(0)
        let seqLen = tokens.dim(1)
        guard batchSize == rowCount,
              let rowEntries = observersByLayer[-1],
              !rowEntries.isEmpty
        else {
            return .empty(batchSize: batchSize, seqLen: seqLen, width: width)
        }
        var rowStates: [Int: WSCResidualRuntimeState] = [:]
        for entry in rowEntries {
            if let state = entry.observer as? WSCResidualRuntimeState {
                rowStates[entry.row] = state
            }
        }
        guard !rowStates.isEmpty else {
            return .empty(batchSize: batchSize, seqLen: seqLen, width: width)
        }
        let flatTokens = tokens.asType(.uint32).asArray(UInt32.self)
        let perRow = (0 ..< rowCount).map { row -> WSCSparseLookupBatch in
            guard let state = rowStates[row] else {
                return .empty(batchSize: 1, seqLen: seqLen, width: width)
            }
            let start = row * seqLen
            let rowTokens = Array(flatTokens[start ..< (start + seqLen)])
            return state.consumeSparseBatch(forTokens: rowTokens, width: width, n0: n0)
        }
        return WSCSparseLookupBatch.concatenateRows(perRow, width: width)
    }
}

enum DecodeHookPipeline {
    static func hasHooks(_ processor: (any LogitProcessor)?) -> Bool {
        switch processor {
        case let anchored as PromptAnchoredProcessor:
            anchored.chain.hasDecodeHook
        case let chain as LogitProcessorChain:
            chain.hasDecodeHook
        case is any DecodeLogitHook:
            true
        default:
            false
        }
    }

    static func observers(in processor: (any LogitProcessor)?) -> [any DecodeHiddenObserver] {
        switch processor {
        case let anchored as PromptAnchoredProcessor:
            anchored.chain.hiddenObservers
        case let chain as LogitProcessorChain:
            chain.hiddenObservers
        case let hook as any DecodeLogitHook:
            hook.hiddenObserver.map { [$0] } ?? []
        default:
            []
        }
    }

    static func makeProbe(base: (any ForwardProbe)?, processor: (any LogitProcessor)?) -> (any ForwardProbe)? {
        let found = observers(in: processor)
        guard !found.isEmpty else { return base }
        return DecodeForwardProbe(base: base, observers: found)
    }

    private static func mutateHook(
        _ processor: inout (any LogitProcessor)?,
        _ body: (inout any DecodeLogitHook) -> Void
    ) {
        if let anchored = processor as? PromptAnchoredProcessor {
            var hook: any DecodeLogitHook = anchored
            body(&hook)
            if let updated = hook as? PromptAnchoredProcessor { processor = updated }
        } else if var chain = processor as? LogitProcessorChain {
            chain.mutateDecodeHooks(body)
            processor = chain
        } else if var hook = processor as? any DecodeLogitHook {
            body(&hook)
            processor = hook
        }
    }

    static func prefetch(_ processor: inout (any LogitProcessor)?, tokens: Span<UInt32>) {
        mutateHook(&processor) { hook in
            hook.prefetchTokens(tokens)
        }
    }

    static func prefetchPrompt(_ processor: inout (any LogitProcessor)?, promptTokens: MLXArray) {
        guard hasHooks(processor) else { return }
        if var anchored = processor as? PromptAnchoredProcessor {
            let empty: [UInt32] = []
            anchored.prefetchTokens(empty.span)
            processor = anchored
            return
        }
        let ids = promptTokens.asType(.uint32).asArray(UInt32.self)
        if var chain = processor as? LogitProcessorChain {
            chain.prefetchPrompt(fullTokens: ids, cachedPrefixCount: 0)
            processor = chain
            return
        }
        if var wsc = processor as? WSCResidualPrefetchHook {
            wsc.prefetchPrompt(fullTokens: ids, cachedPrefixCount: 0)
            processor = wsc
            return
        }
        prefetch(&processor, tokens: ids.span)
    }

    static func prefetchSingle(_ processor: inout (any LogitProcessor)?, token: Int) {
        guard hasHooks(processor) else { return }
        let single: InlineArray<1, UInt32> = [UInt32(clamping: token)]
        prefetch(&processor, tokens: single.span)
    }

    static func prefetchTokens(_ processor: inout (any LogitProcessor)?, tokens: [Int]) {
        guard hasHooks(processor), !tokens.isEmpty else { return }
        let ids = tokens.map { UInt32(clamping: $0) }
        prefetch(&processor, tokens: ids.span)
    }

    static func prefetchDraft(_ processor: inout (any LogitProcessor)?, last: Int, draft: [Int]) -> [Int] {
        let fed = [last] + draft
        guard hasHooks(processor) else { return fed }
        let draftIDs = draft.map { UInt32(clamping: $0) }
        mutateHook(&processor) { hook in
            hook.prefetchDraftTokens(last: UInt32(clamping: last), draft: draftIDs.span)
        }
        return fed
    }

    static func advanceSpeculativeStep(_ processor: inout (any LogitProcessor)?, committedToken: Int, position: Int) {
        guard hasHooks(processor) else { return }
        let tokenID = UInt32(clamping: committedToken)
        mutateHook(&processor) { hook in
            hook.advanceSpeculativeStep(committedToken: tokenID, position: position)
        }
    }

    static func prepareSpeculativeReplay(_ processor: inout (any LogitProcessor)?) {
        guard hasHooks(processor) else { return }
        mutateHook(&processor) { hook in
            hook.prepareSpeculativeReplay()
        }
    }

    static func endSpeculativeRound(_ processor: inout (any LogitProcessor)?) {
        guard hasHooks(processor) else { return }
        mutateHook(&processor) { hook in
            hook.endSpeculativeRound()
        }
    }

    static func isDKEEmitting(_ processor: (any LogitProcessor)?) -> Bool {
        switch processor {
        case let anchored as PromptAnchoredProcessor: anchored.isDKEEmitting
        case let chain as LogitProcessorChain: chain.isDKEEmitting
        case let hook as any DecodeLogitHook: hook.isDKEEmitting
        default: false
        }
    }

    static func forwardWithProbe(
        model: any LanguageModel,
        tokens: MLXArray,
        cache: [any KVCache]?,
        state: inout LMOutput.State?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        if let probe, state == nil, let probable = model as? any BasaltProbableModel {
            return withBasaltForwardProbe(probe) {
                probable.forwardWithProbe(tokens, cache: cache, probe: probe)
            }
        }
        return withBasaltForwardProbe(probe) {
            let out = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
            state = out.state
            return out.logits
        }
    }
}
