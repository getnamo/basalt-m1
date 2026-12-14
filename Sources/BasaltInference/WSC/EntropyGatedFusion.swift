import BasaltCore
import BasaltWSC
import Foundation
import MLX
import MLXLMCommon

private struct WSCRowCandidates {
    var ids = InlineArray<32, Int32>(repeating: 0)
    var logProbs = InlineArray<32, Float>(repeating: -.infinity)
    var count = 0
    var kappa: Float = 0
}

private struct WSCPackedBatch {
    let tokenIDs: [Int32]
    let tableLogProbs: [Float]
    let slotActive: [Bool]
    let kappas: [Float]
    let width: Int
}

public enum WSCLogitMixer {
    public static func fuse(
        logits: MLXArray,
        entries: [WSCContextEntry?],
        config: WSCFusionConfig
    ) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0, entries.count == rows,
              config.lambdaMax.isFinite, config.lambdaMax > 0,
              config.tauH.isFinite, config.tauH > 0, config.h0.isFinite
        else {
            return logits
        }
        guard let batch = packBatch(entries: entries, vocabSize: vocab, config: config) else {
            return logits
        }
        return applyMixture(logits: logits, rows: rows, vocab: vocab, batch: batch, config: config)
    }

    private static func packBatch(
        entries: [WSCContextEntry?],
        vocabSize: Int,
        config: WSCFusionConfig
    ) -> WSCPackedBatch? {
        var prepared: [WSCRowCandidates] = []
        prepared.reserveCapacity(entries.count)
        var maxK = 0
        var hasActiveRow = false
        for entry in entries {
            let row = sanitizeEntry(entry, vocabSize: vocabSize, config: config)
            if row.count > maxK { maxK = row.count }
            if row.count > 0 && row.kappa > 0 { hasActiveRow = true }
            prepared.append(row)
        }
        guard hasActiveRow, maxK > 0 else { return nil }
        let total = entries.count * maxK
        var ids = [Int32](repeating: 0, count: total)
        var logProbs = [Float](repeating: -.infinity, count: total)
        var active = [Bool](repeating: false, count: total)
        var kappas = [Float](repeating: 0, count: entries.count)
        for (rowIdx, row) in prepared.enumerated() {
            kappas[rowIdx] = row.kappa
            let base = rowIdx * maxK
            for slot in 0 ..< maxK {
                if slot < row.count {
                    ids[base + slot] = row.ids[slot]
                    logProbs[base + slot] = row.logProbs[slot]
                    active[base + slot] = true
                } else {
                    ids[base + slot] = row.count > 0 ? row.ids[0] : 0
                }
            }
        }
        return WSCPackedBatch(tokenIDs: ids, tableLogProbs: logProbs, slotActive: active, kappas: kappas, width: maxK)
    }

    private static func sanitizeEntry(
        _ entry: WSCContextEntry?,
        vocabSize: Int,
        config: WSCFusionConfig
    ) -> WSCRowCandidates {
        guard let entry, entry.header.contextCount > 0 else { return WSCRowCandidates() }
        let rawCount = min(Int(entry.header.count), BWSTFormat.maxContinuations)
        guard rawCount > 0 else { return WSCRowCandidates() }
        var out = WSCRowCandidates()
        out.kappa = config.kappa(contextCount: entry.header.contextCount)
        guard out.kappa > 0 else { return WSCRowCandidates() }
        for index in 0 ..< rawCount {
            let item = entry.entries[index]
            let tokenInt = Int(item.tokenID)
            let logProb = item.logProb
            guard tokenInt >= 0, tokenInt < vocabSize, logProb.isFinite else { continue }
            let tokenID = Int32(tokenInt)
            if let existing = firstSlot(of: tokenID, in: out) {
                out.logProbs[existing] = logAddExpScalar(out.logProbs[existing], logProb)
            } else if out.count < BWSTFormat.maxContinuations {
                out.ids[out.count] = tokenID
                out.logProbs[out.count] = logProb
                out.count += 1
            }
        }
        return out
    }

    private static func firstSlot(of tokenID: Int32, in row: WSCRowCandidates) -> Int? {
        for index in 0 ..< row.count where row.ids[index] == tokenID {
            return index
        }
        return nil
    }

    private static func logAddExpScalar(_ a: Float, _ b: Float) -> Float {
        let hi = max(a, b)
        let lo = min(a, b)
        return hi + Foundation::log1p(Foundation::exp(lo - hi))
    }

    private static func applyMixture(
        logits: MLXArray,
        rows: Int,
        vocab: Int,
        batch: WSCPackedBatch,
        config: WSCFusionConfig
    ) -> MLXArray {
        let flat = logits.reshaped(rows, vocab)
        let confidence = FusedLogitConfidence.compute(flat)
        let lLLM = flat.asType(.float32)
        let z = confidence.logSumExp.reshaped(rows, 1)
        let h = confidence.entropy.reshaped(rows, 1)

        let idsArray = MLXArray(batch.tokenIDs, [rows, batch.width])
        let activeMask = MLXArray(batch.slotActive, [rows, batch.width])
        let tableLogP = MLXArray(batch.tableLogProbs, [rows, batch.width])
        let gatheredLLM = takeAlong(lLLM, idsArray, axis: -1)
        let validMask = activeMask .&& isFinite(gatheredLLM)

        let safeTableLogP = MLX.where(validMask, tableLogP, MLXArray(-Float.infinity))
        let validTableMass = minimum(exp(safeTableLogP).sum(axis: -1, keepDims: true), MLXArray(Float(1.0)))
        let rowUsable = isFinite(h) .&& isFinite(z) .&& (validTableMass .> Float(0))

        let logMix = computeLogMixWeight(
            entropy: h, validTableMass: validTableMass, rowUsable: rowUsable,
            kappas: MLXArray(batch.kappas, [rows, 1]), config: config)
        let safeZ = MLX.where(isFinite(z), z, MLXArray(Float(0)))
        let safeLLM = MLX.where(validMask, gatheredLLM, MLXArray(Float(0)))
        let applyTerm = validMask .&& logMix.valid
        let tableTerm = MLX.where(applyTerm, safeZ + logMix.weight + safeTableLogP, MLXArray(-Float.infinity))
        let rawFused = logAddExp(safeLLM, tableTerm)
        let safeFused = MLX.where(isFinite(rawFused), rawFused, MLXArray(Float.greatestFiniteMagnitude))
        let updatedK = MLX.where(applyTerm, safeFused, gatheredLLM)
        let scatterValues = MLX.where(activeMask, updatedK, updatedK[0..., 0 ..< 1])
        return putAlong(lLLM, idsArray, values: scatterValues, axis: -1).reshaped(logits.shape)
    }

    private static func computeLogMixWeight(
        entropy: MLXArray,
        validTableMass: MLXArray,
        rowUsable: MLXArray,
        kappas: MLXArray,
        config: WSCFusionConfig
    ) -> (weight: MLXArray, valid: MLXArray) {
        let safeH = MLX.where(isFinite(entropy), entropy, MLXArray(Float(0)))
        let gate = sigmoid((safeH - MLXArray(config.h0)) / MLXArray(config.tauH))
        let lambdaT = MLX.where(rowUsable, MLXArray(config.lambdaMax) * kappas * gate, MLXArray(Float(0)))
        let denom = MLXArray(Float(1.0)) - lambdaT * validTableMass
        let active = rowUsable .&& (lambdaT .> Float(0)) .&& (denom .> Float(0))
        let safeDenom = maximum(denom, MLXArray(Float.leastNormalMagnitude))
        let ratio = lambdaT / safeDenom
        let valid = active .&& isFinite(ratio) .&& (ratio .> Float(0))
        let weight = MLX.where(valid, log(maximum(ratio, MLXArray(Float.leastNormalMagnitude))), MLXArray(-Float.infinity))
        return (weight, valid)
    }
}

extension WSCLogitMixer {
    package static func fuseSingleRow(
        logits: MLXArray,
        vocab: Int,
        entry: WSCContextEntry,
        config: WSCFusionConfig
    ) -> MLXArray {
        guard vocab > 0,
              config.lambdaMax.isFinite, config.lambdaMax > 0,
              config.tauH.isFinite, config.tauH > 0, config.h0.isFinite
        else {
            return logits
        }
        let row = sanitizeEntry(entry, vocabSize: vocab, config: config)
        guard row.count > 0, row.kappa > 0 else { return logits }
        var ids = [Int32](repeating: 0, count: row.count)
        var logProbs = [Float](repeating: -.infinity, count: row.count)
        for slot in 0 ..< row.count {
            ids[slot] = row.ids[slot]
            logProbs[slot] = row.logProbs[slot]
        }
        let flat = logits.reshaped(1, vocab)
        let confidence = FusedLogitConfidence.compute(flat)
        let lLLM = flat.asType(.float32)
        let z = confidence.logSumExp.reshaped(1, 1)
        let h = confidence.entropy.reshaped(1, 1)
        let idsArray = MLXArray(ids, [1, row.count])
        let tableLogP = MLXArray(logProbs, [1, row.count])
        let gatheredLLM = takeAlong(lLLM, idsArray, axis: -1)
        let validMask = isFinite(gatheredLLM)
        let safeTableLogP = MLX.where(validMask, tableLogP, MLXArray(-Float.infinity))
        let validTableMass = minimum(exp(safeTableLogP).sum(axis: -1, keepDims: true), MLXArray(Float(1.0)))
        let rowUsable = isFinite(h) .&& isFinite(z) .&& (validTableMass .> Float(0))
        let logMix = computeLogMixWeight(
            entropy: h, validTableMass: validTableMass, rowUsable: rowUsable,
            kappas: MLXArray([row.kappa], [1, 1]), config: config)
        let safeZ = MLX.where(isFinite(z), z, MLXArray(Float(0)))
        let safeLLM = MLX.where(validMask, gatheredLLM, MLXArray(Float(0)))
        let applyTerm = validMask .&& logMix.valid
        let tableTerm = MLX.where(applyTerm, safeZ + logMix.weight + safeTableLogP, MLXArray(-Float.infinity))
        let rawFused = logAddExp(safeLLM, tableTerm)
        let safeFused = MLX.where(isFinite(rawFused), rawFused, MLXArray(Float.greatestFiniteMagnitude))
        let updatedK = MLX.where(applyTerm, safeFused, gatheredLLM)
        return putAlong(lLLM, idsArray, values: updatedK, axis: -1).reshaped(logits.shape)
    }
}

public struct EntropyGatedFusion: DecodeLogitHook {
    private final class FusionState {
        var history: [UInt32] = []
        var epoch: UInt64 = 0
        var thinking: WSCThinkingTracker
        var pendingPrompt: MLXArray?
        var pendingSampled: [MLXArray] = []

        init(thinking: WSCThinkingTracker) {
            self.thinking = thinking
        }

        func clone() -> FusionState {
            let copy = FusionState(thinking: thinking)
            copy.history = history
            copy.epoch = epoch
            copy.pendingPrompt = pendingPrompt
            copy.pendingSampled = pendingSampled
            return copy
        }
    }

    public let archive: any WSCArchiveLookup
    public let config: WSCFusionConfig
    public let reasoning: WSCReasoningSpec
    public var isDKEEmitting: Bool
    public var dkeEmittingProbe: (() -> Bool)?
    private var state: FusionState

    public init(
        archive: any WSCArchiveLookup,
        config: WSCFusionConfig = WSCFusionConfig(),
        reasoning: WSCReasoningSpec = .empty,
        isDKEEmitting: Bool = false,
        dkeEmittingProbe: (() -> Bool)? = nil
    ) {
        self.archive = archive
        self.config = config
        self.reasoning = reasoning
        self.isDKEEmitting = isDKEEmitting
        self.dkeEmittingProbe = dkeEmittingProbe
        self.state = FusionState(thinking: WSCThinkingTracker(inThinking: config.inThinking, spec: reasoning))
    }

    public var hiddenObserver: (any DecodeHiddenObserver)? { nil }
    public var bypassesStochasticFilters: Bool { false }
    public var hookPlacement: DecodeHookPlacement { .rawLogits }
    public var currentContextTokens: [UInt32] { state.history }
    public var isInsideThinkingBlock: Bool { state.thinking.isInsideThinking }

    public mutating func setDKEEmitting(_ emitting: Bool) {
        isDKEEmitting = emitting
    }

    public mutating func prompt(_ prompt: MLXArray) {
        state.history.removeAll(keepingCapacity: true)
        state.thinking.reset()
        state.pendingSampled.removeAll(keepingCapacity: true)
        state.pendingPrompt = prompt
        state.epoch &+= 1
    }

    public mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        if state.pendingPrompt != nil {
            state.pendingPrompt = nil
        }
        state.pendingSampled.removeAll(keepingCapacity: true)
        ingestCommitted(tokens)
        prefetchWindow()
    }

    public mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>) {
        if let pending = state.pendingPrompt {
            state.pendingPrompt = nil
            let ids = pending.asType(.uint32).asArray(UInt32.self)
            ingestCommitted(ids.span)
        }
        if !state.pendingSampled.isEmpty {
            state.pendingSampled.removeAll(keepingCapacity: true)
            appendCommitted(last)
        }
        prefetchSpeculative(draft: draft)
    }

    public mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int) {
        if !state.pendingSampled.isEmpty {
            state.pendingSampled.removeAll(keepingCapacity: true)
        }
        appendCommitted(committedToken)
    }

    public func process(logits: MLXArray) -> MLXArray {
        process(logits: logits, bypassedByDKE: false)
    }

    package func process(logits: MLXArray, bypassedByDKE: Bool) -> MLXArray {
        drainPendingInputs()
        guard config.lambdaMax > 0 else { return logits }
        guard !bypassedByDKE, !isDKEEmitting, dkeEmittingProbe?() != true else { return logits }
        guard config.inThinking || !state.thinking.isInsideThinking else { return logits }
        guard let entry = lookupBestEntry() else { return logits }
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0 else { return logits }
        if rows == 1 {
            return WSCLogitMixer.fuseSingleRow(logits: logits, vocab: vocab, entry: entry, config: config)
        }
        let rowEntries = [WSCContextEntry?](repeating: entry, count: rows)
        return WSCLogitMixer.fuse(logits: logits, entries: rowEntries, config: config)
    }

    public mutating func didSample(token: MLXArray) {
        if state.pendingPrompt != nil { drainPendingInputs() }
        state.pendingSampled.append(token)
    }

    public func copy() -> EntropyGatedFusion {
        var duplicate = EntropyGatedFusion(
            archive: archive,
            config: config,
            reasoning: reasoning,
            isDKEEmitting: isDKEEmitting,
            dkeEmittingProbe: dkeEmittingProbe)
        duplicate.state = state.clone()
        return duplicate
    }
}

extension EntropyGatedFusion {
    private var maxContextLength: Int { max(0, archive.maxOrder - 1) }
    private var minContextLength: Int { max(1, archive.minOrder - 1) }
    private var retainedHistoryLimit: Int { max(16, maxContextLength) }

    private func drainPendingInputs() {
        if let pending = state.pendingPrompt {
            state.pendingPrompt = nil
            let ids = pending.asType(.uint32).asArray(UInt32.self)
            ingestCommitted(ids.span)
        }
        if !state.pendingSampled.isEmpty {
            let drained = state.pendingSampled
            state.pendingSampled.removeAll(keepingCapacity: true)
            for token in drained {
                appendCommitted(UInt32(clamping: token.item(Int.self)))
            }
        }
    }

    private func ingestCommitted(_ tokens: Span<UInt32>) {
        for index in 0 ..< tokens.count {
            appendCommitted(tokens[index])
        }
    }

    private func appendCommitted(_ token: UInt32) {
        state.history.append(token)
        if state.history.count > retainedHistoryLimit {
            state.history.removeFirst(state.history.count - retainedHistoryLimit)
        }
        state.thinking.observe(tokenID: token)
    }

    private func shouldPrefetch() -> Bool {
        config.lambdaMax > 0
            && !isDKEEmitting
            && dkeEmittingProbe?() != true
            && (config.inThinking || !state.thinking.isInsideThinking)
    }

    private func prefetchWindow() {
        guard shouldPrefetch(), maxContextLength > 0, state.history.count >= minContextLength else { return }
        state.epoch &+= 1
        let suffix = Array(state.history.suffix(min(state.history.count, maxContextLength)))
        archive.prefetch(contextTokens: suffix, epoch: state.epoch)
    }

    private func prefetchSpeculative(draft: Span<UInt32>) {
        guard shouldPrefetch(), maxContextLength > 0 else { return }
        prefetchWindow()
        var scratch = state.history
        for index in 0 ..< draft.count {
            scratch.append(draft[index])
            if scratch.count > retainedHistoryLimit {
                scratch.removeFirst(scratch.count - retainedHistoryLimit)
            }
            guard scratch.count >= minContextLength else { continue }
            state.epoch &+= 1
            let suffix = Array(scratch.suffix(min(scratch.count, maxContextLength)))
            archive.prefetch(contextTokens: suffix, epoch: state.epoch)
        }
    }

    private func lookupBestEntry() -> WSCContextEntry? {
        let history = state.history
        return archive.tryLookupLongestSync(history: history.span)
    }
}

extension MLXInferenceEngine {
    public func configureWSC(_ config: WSCFusionConfig?, archive: (any WSCArchiveLookup)?) {
        wscRuntime = (config, archive)
    }

    func resolvedWSCReasoningSpec(inThinking: Bool) async -> WSCReasoningSpec {
        guard !inThinking else { return .empty }
        if let wscReasoningSpec { return wscReasoningSpec }
        guard let container else { return .empty }
        let epoch = modelEpoch
        let profileMarkers = profile.thinkingMarkers
        let built = await container.perform { context in
            let reasoningConfig = context.configuration.reasoningConfig ?? context.model.reasoningConfig
            return WSCReasoningSpec.from(
                tokenizer: context.tokenizer,
                reasoningConfig: reasoningConfig,
                profileMarkers: profileMarkers)
        }
        if epoch == modelEpoch { wscReasoningSpec = built }
        return built
    }

    func attachingWSCFusion(to components: GenerationComponents) async -> GenerationComponents {
        guard let archive = wscRuntime.archive else { return components }
        var updated = components
        let residualMeta = configuration.experimentalWSCAdapter ? await activeWSCResidualMeta() : nil
        if let config = wscRuntime.config, config.lambdaMax > 0 {
            let spec = await resolvedWSCReasoningSpec(inThinking: config.inThinking)
            updated = updated.appendingBasaltProcessor {
                EntropyGatedFusion(archive: archive, config: config, reasoning: spec)
            }
        }
        if let residualMeta {
            updated = updated.appendingBasaltProcessor {
                WSCResidualPrefetchHook(archive: archive, vocabSize: residualMeta.vocabSize, n0: residualMeta.n0)
            }
        }
        return updated
    }

    private func activeWSCResidualMeta() async -> (vocabSize: Int, n0: Float)? {
        let configuredN0 = (activeServedAdapter?.weights as? WSCResidualAdapterContainer)?.configuration.n0
        guard let container else { return nil }
        return await container.perform { context in
            guard let active = WSCResidualApplicator.activeLayer(in: context.model) else { return nil }
            return (active.layer.adapter.vocabSize, configuredN0 ?? active.layer.residualConfig.n0)
        }
    }
}
