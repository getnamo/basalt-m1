import BasaltCore
import BasaltDKECore
import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

extension VocabRawBytesTable {
    public static func fromTokenizer(
        _ tokenizer: any MLXLMCommon.Tokenizer,
        vocabularySize: Int
    ) -> VocabRawBytesTable {
        let extracted = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
        let total = max(extracted.vocab.count, max(0, vocabularySize))
        var rows: [[UInt8]] = []
        rows.reserveCapacity(total)
        let usesByteLevel = extracted.vocabType == .byteLevel
        for id in 0 ..< total {
            let piece = id < extracted.vocab.count
                ? extracted.vocab[id]
                : (tokenizer.convertIdToToken(id) ?? "")
            rows.append(Self.decodePieceBytes(piece, byteLevel: usesByteLevel))
        }
        return VocabRawBytesTable(tokenBytes: rows)
    }

    private static func decodePieceBytes(_ piece: String, byteLevel: Bool) -> [UInt8] {
        if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"),
           let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16) {
            return [byte]
        }
        let spaced = piece.replacingOccurrences(of: "\u{2581}", with: " ")
        guard byteLevel else { return Array(spaced.utf8) }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(spaced.utf8.count)
        for scalar in spaced.unicodeScalars {
            if let mapped = bpeUnicodeToByte[scalar.value] {
                bytes.append(mapped)
            } else {
                bytes.append(contentsOf: String(scalar).utf8)
            }
        }
        return bytes
    }

    private static let bpeUnicodeToByte: [UInt32: UInt8] = {
        var map: [UInt32: UInt8] = [:]
        map.reserveCapacity(256)
        var extended: UInt32 = 0x100
        for byte in 0 ..< 256 {
            let isIdentity = (byte >= 0x21 && byte <= 0x7E)
                || (byte >= 0xA1 && byte <= 0xAC)
                || (byte >= 0xAE && byte <= 0xFF)
            if isIdentity {
                map[UInt32(byte)] = UInt8(byte)
            } else {
                map[extended] = UInt8(byte)
                extended += 1
            }
        }
        return map
    }()
}

final class DKEResidualObserver: DecodeHiddenObserver {
    let observedLayer: Int
    private let snapshot: CompiledOverlaySnapshot
    private let ruleAnchorRanges: [Range<Int>]
    private let totalAnchors: Int
    private var muArray: MLXArray?
    private var wArrayT: MLXArray?
    private var keysMatrixT: MLXArray?
    private var lastHidden: MLXArray?
    private var selectedPosition: Int?

    init(snapshot: CompiledOverlaySnapshot) {
        self.observedLayer = snapshot.layer
        self.snapshot = snapshot
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(snapshot.rules.count)
        var offset = 0
        for rule in snapshot.rules {
            let count = max(0, rule.anchorThresholds.count)
            ranges.append(offset ..< (offset + count))
            offset += count
        }
        self.ruleAnchorRanges = ranges
        self.totalAnchors = offset
    }

    var preservesSequencePositions: Bool { true }
    var hasSelectedPosition: Bool { selectedPosition != nil }

    func observeResidual(_ hidden: MLXArray) {
        lastHidden = hidden
    }

    func selectSequencePosition(_ index: Int?) {
        selectedPosition = index
    }

    func clearLastHidden() {
        lastHidden = nil
    }

    func clearObservedState() {
        selectedPosition = nil
        lastHidden = nil
    }

    func scoreActiveRules(l0Window: AhoCorasickWindowState) -> [RuleResidualScore] {
        let anchorScores = scoreActiveResidual()
        guard !anchorScores.isEmpty else { return [] }
        var ruleScores: [RuleResidualScore] = []
        ruleScores.reserveCapacity(snapshot.rules.count)
        for (idx, rule) in snapshot.rules.enumerated() where l0Window.isRuleActive(idx) {
            let range = ruleAnchorRanges[idx]
            guard !range.isEmpty, range.upperBound <= anchorScores.count else { continue }
            if range.count == 1 {
                ruleScores.append(RuleResidualScore(ruleIndex: idx, score: anchorScores[range.lowerBound]))
                continue
            }
            var bestMargin = -Double.infinity
            for localIdx in 0 ..< range.count {
                let score = Double(anchorScores[range.lowerBound + localIdx])
                guard score.isFinite else { continue }
                let tau = Double(rule.anchorThresholds[localIdx])
                let margin = score - tau
                if margin > bestMargin { bestMargin = margin }
            }
            guard bestMargin.isFinite else { continue }
            let raw = Float(Double(rule.threshold) + bestMargin)
            let effective = bestMargin >= 0 ? max(raw, rule.threshold) : min(raw, rule.threshold.nextDown)
            ruleScores.append(RuleResidualScore(ruleIndex: idx, score: effective))
        }
        return ruleScores
    }

    func scoreActiveResidual() -> [Float] {
        guard let hidden = lastHidden, totalAnchors > 0, snapshot.hiddenDim > 0 else { return [] }
        ensureTensors()
        guard let muArray, let wArrayT, let keysMatrixT else { return [] }
        guard let lastRow = Self.extractResidualRow(
            from: hidden,
            selectedPosition: selectedPosition,
            hiddenDim: snapshot.hiddenDim) else {
            return []
        }
        let centered = lastRow.asType(.float32) - muArray
        let projected = matmul(centered, wArrayT)
        let norm = MLX.maximum(MLX.sqrt((projected * projected).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
        let unit = (projected / norm).asType(.float16)
        let scores = matmul(unit, keysMatrixT).asType(.float32).reshaped(-1)
        eval(scores)
        return scores.asArray(Float.self)
    }

    private static func extractResidualRow(
        from hidden: MLXArray,
        selectedPosition: Int?,
        hiddenDim: Int
    ) -> MLXArray? {
        guard hidden.ndim >= 1, hidden.dim(-1) == hiddenDim else { return nil }
        if hidden.ndim == 3 {
            guard hidden.dim(0) > 0, hidden.dim(1) > 0 else { return nil }
            let pos = min(max(0, selectedPosition ?? (hidden.dim(1) - 1)), hidden.dim(1) - 1)
            return hidden[0 ..< 1, pos, 0...]
        }
        if hidden.ndim == 2 {
            guard hidden.dim(0) > 0 else { return nil }
            let pos = min(max(0, selectedPosition ?? (hidden.dim(0) - 1)), hidden.dim(0) - 1)
            return hidden[pos ..< pos + 1, 0...]
        }
        guard hidden.size == hiddenDim else { return nil }
        return hidden.reshaped(1, hiddenDim)
    }

    private func ensureTensors() {
        guard muArray == nil,
              totalAnchors > 0,
              snapshot.hiddenDim > 0,
              snapshot.projectedDim > 0,
              snapshot.mu.count == snapshot.hiddenDim,
              snapshot.wWhit.count == snapshot.projectedDim * snapshot.hiddenDim,
              snapshot.keysFP16Bits.count >= totalAnchors * snapshot.projectedDim else {
            return
        }
        muArray = MLXArray(snapshot.mu, [snapshot.hiddenDim])
        wArrayT = MLXArray(snapshot.wWhit, [snapshot.projectedDim, snapshot.hiddenDim]).transposed(1, 0)
        let keyFloats = snapshot.keysFP16Bits.prefix(totalAnchors * snapshot.projectedDim).map { Float16(bitPattern: $0) }
        keysMatrixT = MLXArray(keyFloats, [totalAnchors, snapshot.projectedDim]).transposed(1, 0)
    }
}

private final class DKEHookStateBox {
    var fsm: FactFSM
    var l0Window: AhoCorasickWindowState
    var promptIngested = false
    var lastAction: FactFSM.Action = .none

    init(snapshot: CompiledOverlaySnapshot) {
        self.fsm = FactFSM(rules: snapshot.rules, config: snapshot.interventionConfig)
        self.l0Window = AhoCorasickWindowState(ruleCount: snapshot.rules.count)
    }

    init(copying other: DKEHookStateBox) {
        self.fsm = other.fsm
        self.l0Window = other.l0Window
        self.promptIngested = other.promptIngested
        self.lastAction = other.lastAction
    }
}

public struct DKELogitHook: DecodeLogitHook {
    public let snapshot: CompiledOverlaySnapshot
    public let temperature: Double
    private let observer: DKEResidualObserver
    private let box: DKEHookStateBox

    public init(snapshot: CompiledOverlaySnapshot, temperature: Double) {
        self.snapshot = snapshot
        self.temperature = temperature
        self.observer = DKEResidualObserver(snapshot: snapshot)
        self.box = DKEHookStateBox(snapshot: snapshot)
    }

    private init(snapshot: CompiledOverlaySnapshot, temperature: Double, copying box: DKEHookStateBox) {
        self.snapshot = snapshot
        self.temperature = temperature
        self.observer = DKEResidualObserver(snapshot: snapshot)
        self.box = DKEHookStateBox(copying: box)
    }

    public var hiddenObserver: (any DecodeHiddenObserver)? {
        snapshot.rules.isEmpty ? nil : observer
    }

    public var bypassesStochasticFilters: Bool {
        box.lastAction.bypassesStochasticFilters || box.fsm.isEmitting
    }

    public var hookPlacement: DecodeHookPlacement {
        .postPenalty
    }

    public var isDKEEmitting: Bool {
        box.fsm.isEmitting
    }

    public func copy() -> DKELogitHook {
        DKELogitHook(snapshot: snapshot, temperature: temperature, copying: box)
    }

    public mutating func prompt(_ prompt: MLXArray) {
        box.promptIngested = false
        box.lastAction = .none
        box.fsm.reset()
        box.l0Window.reset()
        observer.clearObservedState()
    }

    public mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        if !box.promptIngested {
            box.promptIngested = true
            box.l0Window.reset()
            box.l0Window.ingestPrompt(tokens: tokens, vocab: snapshot.vocab, gate: snapshot.gate)
            box.fsm.reset()
            box.fsm.ingestPrompt(tokens: tokens, vocab: snapshot.vocab)
            return
        }
        for idx in tokens.indices {
            box.l0Window.advance(tokenID: tokens[idx], vocab: snapshot.vocab, gate: snapshot.gate)
        }
    }

    public mutating func prefetchDraftTokens(last: UInt32, draft: Span<UInt32>) {
        observer.selectSequencePosition(0)
        if !box.promptIngested {
            let single: InlineArray<1, UInt32> = [last]
            prefetchTokens(single.span)
            return
        }
        box.l0Window.advance(tokenID: last, vocab: snapshot.vocab, gate: snapshot.gate)
    }

    public mutating func advanceSpeculativeStep(committedToken: UInt32, position: Int) {
        observer.selectSequencePosition(position)
        box.l0Window.advance(tokenID: committedToken, vocab: snapshot.vocab, gate: snapshot.gate)
    }

    public mutating func endSpeculativeRound() {
        observer.clearObservedState()
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard !snapshot.rules.isEmpty,
              !box.fsm.reasoning.isInsideReasoning,
              logits.ndim >= 1,
              !logits.shape.contains(0) else {
            box.lastAction = .none
            return logits
        }
        let hasActiveL0 = snapshot.rules.indices.contains { box.l0Window.isRuleActive($0) }
        if box.fsm.state == .idle && !hasActiveL0 {
            box.lastAction = .none
            return logits
        }

        var ruleScores: [RuleResidualScore] = []
        if box.fsm.state == .idle {
            ruleScores = observer.scoreActiveRules(l0Window: box.l0Window)
            box.fsm.observeResidual(ruleScores)
            guard box.fsm.hasWinningRule(l0Window: box.l0Window, scores: ruleScores) else {
                box.lastAction = .none
                return logits
            }
        }

        let row = Self.extractTargetRow(from: logits).asType(.float32)
        eval(row)
        var values = row.asArray(Float.self)
        let action = box.fsm.planAction(
            logits: values.span,
            l0Window: box.l0Window,
            scores: ruleScores,
            temperature: temperature)
        box.lastAction = action
        switch action {
        case .none, .suppressTrackingPrefix, .abortedByConstraint:
            return logits
        case .overrideHardMask, .overrideSoftAdd, .suppressHardMask, .suppressSoftSubtract:
            box.fsm.applyAction(action, to: &values)
            return Self.replaceTargetRow(values, in: logits)
        }
    }

    private static func extractTargetRow(from logits: MLXArray) -> MLXArray {
        if logits.ndim >= 3 {
            let seq = logits.dim(-2)
            let vocab = logits.dim(-1)
            let batch = logits.size / (seq * vocab)
            let view3D = logits.ndim == 3 ? logits : logits.reshaped(batch, seq, vocab)
            return view3D[0, -1, 0...]
        }
        if logits.ndim == 2 {
            return logits[0, 0...]
        }
        return logits
    }

    private static func replaceTargetRow(_ values: [Float], in logits: MLXArray) -> MLXArray {
        if logits.ndim >= 3 {
            let seq = logits.dim(-2)
            let vocab = logits.dim(-1)
            let batch = logits.size / (seq * vocab)
            let view3D = logits.ndim == 3 ? logits : logits.reshaped(batch, seq, vocab)
            let patchedSlice = MLXArray(values, [1, 1, vocab]).asType(logits.dtype)
            let patchedRow0 = seq == 1
                ? patchedSlice
                : concatenated([view3D[0 ..< 1, 0 ..< (seq - 1), 0...], patchedSlice], axis: 1)
            let updated3D = batch == 1
                ? patchedRow0
                : concatenated([patchedRow0, view3D[1..., 0..., 0...]], axis: 0)
            return logits.ndim == 3 ? updated3D : updated3D.reshaped(logits.shape)
        }
        if logits.ndim == 2 {
            let vocab = logits.dim(1)
            let patchedRow0 = MLXArray(values, [1, vocab]).asType(logits.dtype)
            return logits.dim(0) == 1
                ? patchedRow0
                : concatenated([patchedRow0, logits[1..., 0...]], axis: 0)
        }
        return MLXArray(values, logits.shape).asType(logits.dtype)
    }

    public mutating func didSample(token: MLXArray) {
        let tokenID = token.item(Int32.self)
        box.fsm.didSample(tokenID: tokenID, executedAction: box.lastAction, vocab: snapshot.vocab)
        box.lastAction = .none
        if !observer.hasSelectedPosition {
            observer.clearLastHidden()
        }
    }
}

extension DKELogitHook: ForcedTokenSource {
    func takeForcedTokens(limit: Int) -> [Int] {
        guard limit > 0, !box.fsm.reasoning.isInsideReasoning else { return [] }
        guard case .emitting(let ruleIndex, let cursor) = box.fsm.state else { return [] }
        guard ruleIndex >= 0, ruleIndex < box.fsm.rules.count else { return [] }
        let targets = box.fsm.rules[ruleIndex].targetTokens
        guard cursor >= 0, cursor < targets.count else { return [] }
        let end = min(targets.count, cursor + limit)
        return targets[cursor ..< end].map(Int.init)
    }

    mutating func didSampleForced(_ token: MLXArray) {
        let tokenID = token.item(Int32.self)
        let action: FactFSM.Action = if case .emitting(let ruleIndex, let cursor) = box.fsm.state {
            .overrideHardMask(ruleIndex: ruleIndex, tokenID: tokenID, cursor: cursor, bypassesStochasticFilters: true)
        } else {
            .none
        }
        box.fsm.didSample(tokenID: tokenID, executedAction: action, vocab: snapshot.vocab)
        box.lastAction = .none
        observer.clearLastHidden()
    }
}
