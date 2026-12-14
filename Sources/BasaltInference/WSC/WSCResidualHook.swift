import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import BasaltWSC

final class WSCResidualRuntimeState: DecodeHiddenObserver {
    let observedLayer = -1

    private let archive: any WSCArchiveLookup
    private let vocabSize: Int
    private let defaultN0: Float
    private let minContextLength: Int
    private let maxContextLength: Int
    private var history: [UInt32]
    private var pendingStartIndex: Int
    private var epoch: UInt64
    private var speculativeBaseCount: Int?
    private var speculativeAcceptedCount = 0

    init(
        archive: any WSCArchiveLookup,
        vocabSize: Int,
        n0: Float,
        history: [UInt32] = [],
        pendingStartIndex: Int = 0,
        epoch: UInt64 = 0
    ) {
        self.archive = archive
        self.vocabSize = max(0, vocabSize)
        self.defaultN0 = n0
        let bounds = WSCSparseBatchBuilder.contextBounds(minOrder: archive.minOrder, maxOrder: archive.maxOrder)
        self.minContextLength = bounds.minLen
        self.maxContextLength = bounds.maxLen
        self.history = history
        self.pendingStartIndex = pendingStartIndex
        self.epoch = epoch
    }

    func observeResidual(_ hidden: MLXArray) {}

    func cloned() -> WSCResidualRuntimeState {
        let copy = WSCResidualRuntimeState(
            archive: archive,
            vocabSize: vocabSize,
            n0: defaultN0,
            history: history,
            pendingStartIndex: pendingStartIndex,
            epoch: epoch
        )
        copy.speculativeBaseCount = speculativeBaseCount
        copy.speculativeAcceptedCount = speculativeAcceptedCount
        return copy
    }

    func resetPrompt(fullTokens: [UInt32], cachedPrefixCount: Int) {
        let clampedCached = min(max(0, cachedPrefixCount), fullTokens.count)
        let retainedPrefix = min(clampedCached, maxContextLength)
        let keepStart = clampedCached - retainedPrefix
        history = Array(fullTokens[keepStart...])
        pendingStartIndex = retainedPrefix
        speculativeBaseCount = nil
        speculativeAcceptedCount = 0
        prefetchRange(startIndex: pendingStartIndex, endIndex: history.count)
    }

    func prefetchDecoded(_ tokens: Span<UInt32>) {
        guard tokens.count > 0 else { return }
        let start = history.count
        for index in 0 ..< tokens.count {
            history.append(tokens[index])
        }
        prefetchRange(startIndex: start, endIndex: history.count)
    }

    func beginSpeculativeRound(last: UInt32, draft: Span<UInt32>) {
        speculativeBaseCount = history.count
        speculativeAcceptedCount = 0
        let start = history.count
        history.append(last)
        for index in 0 ..< draft.count {
            history.append(draft[index])
        }
        prefetchRange(startIndex: start, endIndex: history.count)
    }

    func recordSpeculativeAccepted() {
        guard speculativeBaseCount != nil else { return }
        speculativeAcceptedCount += 1
    }

    func prepareSpeculativeReplay() {
        guard let base = speculativeBaseCount else { return }
        let retained = min(history.count, base + 1 + speculativeAcceptedCount)
        if history.count > retained {
            history.removeSubrange(retained...)
        }
        pendingStartIndex = min(base, history.count)
    }

    func endSpeculativeRound() {
        guard let base = speculativeBaseCount else { return }
        let retained = min(history.count, base + 1 + speculativeAcceptedCount)
        if history.count > retained {
            history.removeSubrange(retained...)
        }
        pendingStartIndex = min(pendingStartIndex, history.count)
        speculativeBaseCount = nil
        speculativeAcceptedCount = 0
        trimConsumedHistoryIfNeeded()
    }

    func consumeSparseBatch(forTokens tokens: [UInt32], width: Int, n0: Float) -> WSCSparseLookupBatch {
        let count = tokens.count
        guard count > 0 else {
            return .empty(batchSize: 1, seqLen: 0, width: width)
        }
        if pendingStartIndex + count <= history.count,
           history[pendingStartIndex ..< (pendingStartIndex + count)].elementsEqual(tokens) {
            let prefixStart = max(0, pendingStartIndex - maxContextLength)
            let prefix = Array(history[prefixStart ..< pendingStartIndex])
            pendingStartIndex += count
            trimConsumedHistoryIfNeeded()
            return WSCSparseBatchBuilder.resolveTailSync(
                historyPrefix: prefix,
                tailTokens: tokens,
                lookup: archive,
                vocabSize: vocabSize,
                width: width,
                n0: n0
            )
        }
        return WSCSparseBatchBuilder.resolveTailSync(
            historyPrefix: Array(history.suffix(maxContextLength)),
            tailTokens: tokens,
            lookup: archive,
            vocabSize: vocabSize,
            width: width,
            n0: n0
        )
    }

    private func prefetchRange(startIndex: Int, endIndex: Int) {
        guard maxContextLength > 0, endIndex > startIndex else { return }
        for index in startIndex ..< endIndex {
            let available = min(index + 1, maxContextLength)
            guard available >= minContextLength else { continue }
            epoch &+= 1
            let suffix = Array(history[(index + 1 - available) ... index])
            archive.prefetch(contextTokens: suffix, epoch: epoch)
        }
    }

    private func trimConsumedHistoryIfNeeded() {
        guard speculativeBaseCount == nil else { return }
        let keepBeforeCursor = max(maxContextLength, 16)
        guard pendingStartIndex > keepBeforeCursor + 64 else { return }
        let drop = pendingStartIndex - keepBeforeCursor
        history.removeFirst(drop)
        pendingStartIndex -= drop
    }
}

struct WSCResidualPrefetchHook: DecodeLogitHook {
    let hookPlacement: DecodeHookPlacement = .rawLogits
    var bypassesStochasticFilters: Bool { false }
    var hiddenObserver: (any DecodeHiddenObserver)? { state }

    private var state: WSCResidualRuntimeState

    init(archive: any WSCArchiveLookup, vocabSize: Int, n0: Float = WSCFusionConfig.defaultN0) {
        self.state = WSCResidualRuntimeState(archive: archive, vocabSize: vocabSize, n0: n0)
    }

    private init(state: WSCResidualRuntimeState) {
        self.state = state
    }

    func copy() -> WSCResidualPrefetchHook {
        WSCResidualPrefetchHook(state: state.cloned())
    }

    mutating func prompt(_ tokens: MLXArray) {
        let full = tokens.asType(.uint32).asArray(UInt32.self)
        state.resetPrompt(fullTokens: full, cachedPrefixCount: 0)
    }

    mutating func prefetchPrompt(fullTokens: [UInt32], cachedPrefixCount: Int) {
        state.resetPrompt(fullTokens: fullTokens, cachedPrefixCount: cachedPrefixCount)
    }

    mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        state.prefetchDecoded(tokens)
    }

    mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>) {
        state.beginSpeculativeRound(last: last, draft: draft)
    }

    mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int) {
        state.recordSpeculativeAccepted()
    }

    mutating func prepareSpeculativeReplay() {
        state.prepareSpeculativeReplay()
    }

    mutating func endSpeculativeRound() {
        state.endSpeculativeRound()
    }

    mutating func didSample(token: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        logits
    }
}
