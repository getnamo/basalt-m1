import Foundation
import MLX
import MLXLMCommon
import BasaltCore

public struct ReasoningLoopDetector: Sendable, Equatable {
    public static let defaultMinReasoningTokens = 128
    public static let defaultWindowSize = 512
    public static let defaultRecentWindowSize = 128
    public static let defaultNGramSize = 4
    public static let defaultConfirmationTokens = 4
    public static let defaultMaxTrailingFreshTokens = 16

    public let threshold: Double
    public let minReasoningTokens: Int
    public let windowSize: Int
    public let recentWindowSize: Int
    public let ngramSize: Int
    public let confirmationTokens: Int
    public private(set) var reasoningTokenCount = 0
    public private(set) var consecutiveAboveThreshold = 0
    public private(set) var trailingFreshTokens = 0
    private var window: [Int] = []

    public init(
        threshold: Double,
        minReasoningTokens: Int = defaultMinReasoningTokens,
        windowSize: Int = defaultWindowSize,
        ngramSize: Int = defaultNGramSize,
        recentWindowSize: Int = defaultRecentWindowSize,
        confirmationTokens: Int = defaultConfirmationTokens
    ) {
        self.threshold = threshold
        self.ngramSize = max(1, ngramSize)
        self.minReasoningTokens = max(1, minReasoningTokens)
        self.windowSize = max(self.ngramSize + 1, windowSize)
        self.recentWindowSize = min(self.windowSize, max(self.ngramSize + 1, recentWindowSize))
        self.confirmationTokens = max(1, confirmationTokens)
    }

    public var currentLoopRate: Double {
        ReasoningTelemetryMath.nGramRepetitionRate(tokens: window, n: ngramSize)
    }

    public var recentLoopRate: Double {
        guard window.count >= recentWindowSize else { return 0.0 }
        return ReasoningTelemetryMath.nGramRepetitionRate(
            tokens: Array(window.suffix(recentWindowSize)),
            n: ngramSize
        )
    }

    public var effectiveLoopRate: Double {
        guard recentWindowSize < window.count else { return currentLoopRate }
        return max(currentLoopRate, recentLoopRate)
    }

    public var isActivelyLooping: Bool {
        trailingFreshTokens <= Self.defaultMaxTrailingFreshTokens
    }

    public var nudgeProgress: Double {
        guard reasoningTokenCount >= minReasoningTokens,
              ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold),
              isActivelyLooping
        else { return 0.0 }
        let onset = threshold * 0.5
        let rate = effectiveLoopRate
        guard rate >= onset else { return 0.0 }
        return min(1.0, (rate - onset) / max(threshold - onset, 1e-9))
    }

    public var shouldTransition: Bool {
        guard reasoningTokenCount >= minReasoningTokens,
              ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold),
              isActivelyLooping,
              consecutiveAboveThreshold >= confirmationTokens
        else { return false }
        return effectiveLoopRate >= threshold
    }

    public mutating func record(_ tokenId: Int) {
        reasoningTokenCount += 1
        window.append(tokenId)
        if window.count > windowSize {
            window.removeFirst(window.count - windowSize)
        }
        let repeatedTail = window.count > ngramSize && latestNGramRepeatedInWindow()
        if window.count > ngramSize {
            trailingFreshTokens = repeatedTail ? 0 : (trailingFreshTokens + 1)
        }
        if ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold),
           isActivelyLooping,
           effectiveLoopRate >= threshold {
            if repeatedTail {
                consecutiveAboveThreshold += 1
            }
        } else {
            consecutiveAboveThreshold = 0
        }
    }

    public mutating func reset() {
        reasoningTokenCount = 0
        consecutiveAboveThreshold = 0
        trailingFreshTokens = 0
        window.removeAll(keepingCapacity: true)
    }

    private func latestNGramRepeatedInWindow() -> Bool {
        let count = window.count
        guard count > ngramSize else { return false }
        let tailStart = count - ngramSize
        let first = window[tailStart]
        for start in 0 ..< tailStart where window[start] == first {
            var matched = true
            for offset in 1 ..< ngramSize where window[start + offset] != window[tailStart + offset] {
                matched = false
                break
            }
            if matched { return true }
        }
        return false
    }
}

public struct ReasoningLoopTransitionProcessor: LogitProcessor {
    public static let defaultClosingNudgeMaxBias: Float = 2.5

    public struct Spec: Sendable, Equatable {
        public let detector: ReasoningLoopDetector
        public let transitionTokenIds: [Int]
        public let startTokenIds: [Int]
        public let endTokenSequences: [[Int]]
        public let startsInReasoning: Bool
        public var repetitionPenalty: IntraReasoningRepetitionPenalty = .disabled
        public var closingNudgeMaxBias: Float = 0

        public func withDampening(
            repetitionPenalty: IntraReasoningRepetitionPenalty = .disabled,
            closingNudgeMaxBias: Float = 0
        ) -> Spec {
            var copy = self
            copy.repetitionPenalty = repetitionPenalty
            copy.closingNudgeMaxBias = max(0, closingNudgeMaxBias.isFinite ? closingNudgeMaxBias : 0)
            return copy
        }
    }

    public enum Phase: Equatable, Sendable {
        case awaitingStart
        case observingReasoning
        case forcing(index: Int)
        case finished
    }

    public let startTokenIds: [Int]
    public let endTokenSequences: [[Int]]
    public let transitionTokenIds: [Int]
    public let startsInReasoning: Bool
    public let closingNudgeMaxBias: Float
    public private(set) var detector: ReasoningLoopDetector
    public private(set) var repetitionPenalty: IntraReasoningRepetitionPenalty
    public private(set) var phase: Phase
    public private(set) var didTriggerTransition = false
    private var pending: [Int] = []
    private var deferredTokens: [MLXArray] = []
    private var recentTokens: [Int] = []

    public init(_ spec: Spec) {
        self.detector = spec.detector
        self.transitionTokenIds = spec.transitionTokenIds
        self.startTokenIds = spec.startTokenIds
        self.endTokenSequences = spec.endTokenSequences.filter { !$0.isEmpty }
        self.startsInReasoning = spec.startsInReasoning
        self.repetitionPenalty = spec.repetitionPenalty
        self.closingNudgeMaxBias = max(0, spec.closingNudgeMaxBias.isFinite ? spec.closingNudgeMaxBias : 0)
        let active = !spec.transitionTokenIds.isEmpty || spec.repetitionPenalty.isEnabled
        self.phase = active ? (spec.startsInReasoning ? .observingReasoning : .awaitingStart) : .finished
    }

    public init(
        detector: ReasoningLoopDetector,
        transitionTokenIds: [Int],
        startTokenIds: [Int] = [],
        endTokenSequences: [[Int]],
        startsInReasoning: Bool = true
    ) {
        self.init(Spec(
            detector: detector,
            transitionTokenIds: transitionTokenIds,
            startTokenIds: startTokenIds,
            endTokenSequences: endTokenSequences,
            startsInReasoning: startsInReasoning
        ))
    }

    public init(
        detector: ReasoningLoopDetector,
        transitionTokenIds: [Int],
        startTokenId: Int? = nil,
        endTokenId: Int,
        startsInReasoning: Bool = true
    ) {
        self.init(Spec(
            detector: detector,
            transitionTokenIds: transitionTokenIds,
            startTokenIds: startTokenId.map { [$0] } ?? [],
            endTokenSequences: [[endTokenId]],
            startsInReasoning: startsInReasoning
        ))
    }

    public static func makeSpec(
        detector: ReasoningLoopDetector,
        reasoning: ReasoningConfig,
        transition: ReasoningBudgetTransition?,
        tokenizer: any MLXLMCommon.Tokenizer,
        repetitionPenalty: Double? = nil,
        closingNudgeMaxBias: Float = defaultClosingNudgeMaxBias
    ) -> Spec? {
        let loopEnabled = ReasoningTelemetryMath.isValidReasoningLoopThreshold(detector.threshold)
        let penaltyEnabled = repetitionPenalty.map(ReasoningTelemetryMath.isValidReasoningRepetitionPenalty) == true
        guard loopEnabled || penaltyEnabled else { return nil }
        let startIds = tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false)
        var endSequences: [[Int]] = []
        for delimiter in [reasoning.endDelimiter] + reasoning.implicitEndDelimiters {
            let ids = tokenizer.encode(text: delimiter, addSpecialTokens: false)
            if !ids.isEmpty, !endSequences.contains(ids) { endSequences.append(ids) }
        }
        guard !endSequences.isEmpty else { return nil }
        var transitionIds: [Int] = []
        if loopEnabled {
            guard let transition else { return nil }
            let forcedText = transition.beforeEndDelimiter + reasoning.endDelimiter + transition.afterEndDelimiter
            transitionIds = tokenizer.encode(text: forcedText, addSpecialTokens: false)
            guard !transitionIds.isEmpty, transitionIds.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) }) else { return nil }
        }
        let protected = Set(startIds + endSequences.flatMap { $0 })
        let penaltyState = repetitionPenalty.map {
            IntraReasoningRepetitionPenalty(penalty: $0, protectedTokenIds: protected)
        } ?? .disabled
        return Spec(
            detector: detector,
            transitionTokenIds: transitionIds,
            startTokenIds: startIds,
            endTokenSequences: endSequences,
            startsInReasoning: false
        ).withDampening(
            repetitionPenalty: penaltyState,
            closingNudgeMaxBias: loopEnabled ? closingNudgeMaxBias : 0
        )
    }

    public static func make(
        detector: ReasoningLoopDetector,
        reasoning: ReasoningConfig,
        transition: ReasoningBudgetTransition?,
        tokenizer: any MLXLMCommon.Tokenizer,
        repetitionPenalty: Double? = nil,
        closingNudgeMaxBias: Float = defaultClosingNudgeMaxBias
    ) -> ReasoningLoopTransitionProcessor? {
        makeSpec(
            detector: detector,
            reasoning: reasoning,
            transition: transition,
            tokenizer: tokenizer,
            repetitionPenalty: repetitionPenalty,
            closingNudgeMaxBias: closingNudgeMaxBias
        ).map(ReasoningLoopTransitionProcessor.init)
    }

    public func copy() -> ReasoningLoopTransitionProcessor {
        self
    }

    public mutating func prompt(_ prompt: MLXArray) {
        detector.reset()
        repetitionPenalty.reset()
        pending.removeAll(keepingCapacity: true)
        deferredTokens.removeAll(keepingCapacity: true)
        recentTokens.removeAll(keepingCapacity: true)
        didTriggerTransition = false
        guard !transitionTokenIds.isEmpty || repetitionPenalty.isEnabled else {
            phase = .finished
            return
        }
        var inside = startsInReasoning
        for tokenId in prompt.asArray(Int.self) {
            advanceBoundary(tokenId, inside: &inside)
        }
        pending.removeAll(keepingCapacity: true)
        phase = inside ? .observingReasoning : .awaitingStart
    }

    public func process(logits: MLXArray) -> MLXArray {
        switch phase {
        case .forcing(let index) where index < transitionTokenIds.count:
            return Self.constrain(logits, to: transitionTokenIds[index])
        case .observingReasoning:
            var adjusted = repetitionPenalty.apply(to: logits)
            if closingNudgeMaxBias > 0, let closerId = singleTokenCloserId {
                let progress = detector.nudgeProgress
                if progress > 0 {
                    adjusted = Self.addBias(to: adjusted, tokenId: closerId, bias: closingNudgeMaxBias * Float(progress))
                }
            }
            return adjusted
        case .awaitingStart, .forcing, .finished:
            return logits
        }
    }

    public mutating func didSample(token: MLXArray) {
        guard phase != .finished else { return }
        deferredTokens.append(token)
        drainDeferred(keep: needsImmediateTracking ? 0 : 1)
    }
}

extension ReasoningLoopTransitionProcessor {
    private var needsImmediateTracking: Bool {
        if case .forcing = phase { return true }
        if repetitionPenalty.isEnabled { return true }
        return phase == .observingReasoning
            && closingNudgeMaxBias > 0
            && singleTokenCloserId != nil
            && detector.nudgeProgress > 0
    }

    private var singleTokenCloserId: Int? {
        endTokenSequences.first(where: { $0.count == 1 })?.first
    }

    private mutating func drainDeferred(keep: Int) {
        var triggerPending = false
        while deferredTokens.count > keep {
            let batch = deferredTokens.removeFirst()
            for tokenId in batch.asArray(Int.self) {
                consume(tokenId, triggerPending: &triggerPending)
                if phase == .finished {
                    deferredTokens.removeAll(keepingCapacity: true)
                    return
                }
            }
            if triggerPending { break }
        }
        if !triggerPending, keep > 0, needsImmediateTracking, !deferredTokens.isEmpty {
            drainDeferred(keep: 0)
            return
        }
        if triggerPending {
            engageTransition()
        }
    }

    private mutating func consume(_ tokenId: Int, triggerPending: inout Bool) {
        switch phase {
        case .finished:
            return
        case .forcing(let index):
            guard index < transitionTokenIds.count, tokenId == transitionTokenIds[index] else {
                phase = .finished
                return
            }
            let nextIndex = index + 1
            phase = nextIndex < transitionTokenIds.count ? .forcing(index: nextIndex) : .finished
        case .awaitingStart:
            var inside = false
            advanceBoundary(tokenId, inside: &inside)
            if inside { phase = .observingReasoning }
        case .observingReasoning:
            observeReasoning(tokenId)
            if phase == .observingReasoning, pending.isEmpty, !transitionTokenIds.isEmpty, detector.shouldTransition {
                triggerPending = true
            }
        }
    }

    private mutating func observeReasoning(_ tokenId: Int) {
        pending.append(tokenId)
        if matchesEndSequence(pending) {
            pending.removeAll(keepingCapacity: true)
            repetitionPenalty.reset()
            phase = .finished
            return
        }
        let held = Self.longestSuffixProperPrefix(of: pending, matching: endTokenSequences)
        let committedCount = pending.count - held.count
        for index in 0 ..< committedCount {
            let committed = pending[index]
            detector.record(committed)
            repetitionPenalty.record(committed)
            recordRecent(committed)
        }
        pending = held
    }

    private mutating func engageTransition() {
        while !deferredTokens.isEmpty {
            let batch = deferredTokens.removeFirst()
            for tokenId in batch.asArray(Int.self) {
                observeReasoning(tokenId)
                if phase == .finished {
                    deferredTokens.removeAll(keepingCapacity: true)
                    return
                }
            }
        }
        guard phase == .observingReasoning, pending.isEmpty, !transitionTokenIds.isEmpty, detector.shouldTransition else { return }
        repetitionPenalty.reset()
        let matched = matchedTransitionPrefixLength()
        if matched >= transitionTokenIds.count {
            phase = .finished
        } else {
            phase = .forcing(index: matched)
            didTriggerTransition = true
        }
    }

    private mutating func recordRecent(_ tokenId: Int) {
        guard !transitionTokenIds.isEmpty else { return }
        recentTokens.append(tokenId)
        if recentTokens.count > transitionTokenIds.count {
            recentTokens.removeFirst(recentTokens.count - transitionTokenIds.count)
        }
    }

    private func matchedTransitionPrefixLength() -> Int {
        let upper = min(recentTokens.count, transitionTokenIds.count)
        guard upper > 0 else { return 0 }
        for length in stride(from: upper, through: 1, by: -1) {
            if recentTokens.suffix(length).elementsEqual(transitionTokenIds.prefix(length)) {
                return length
            }
        }
        return 0
    }
}

extension ReasoningLoopTransitionProcessor {
    private func matchesEndSequence(_ buffer: [Int]) -> Bool {
        endTokenSequences.contains { buffer.count >= $0.count && buffer.suffix($0.count).elementsEqual($0) }
    }

    private mutating func advanceBoundary(_ tokenId: Int, inside: inout Bool) {
        pending.append(tokenId)
        if inside {
            if matchesEndSequence(pending) {
                pending.removeAll(keepingCapacity: true)
                inside = false
            } else {
                pending = Self.longestSuffixProperPrefix(of: pending, matching: endTokenSequences)
            }
        } else if !startTokenIds.isEmpty {
            if pending == startTokenIds {
                pending.removeAll(keepingCapacity: true)
                inside = true
            } else {
                pending = Self.longestSuffixProperPrefix(of: pending, matching: [startTokenIds])
            }
        } else {
            pending.removeAll(keepingCapacity: true)
        }
    }

    private static func longestSuffixProperPrefix(of buffer: [Int], matching sequences: [[Int]]) -> [Int] {
        let maxLength = sequences.map(\.count).max() ?? 0
        let upperBound = min(buffer.count, max(0, maxLength - 1))
        guard upperBound > 0 else { return [] }
        for length in stride(from: upperBound, through: 1, by: -1) {
            let suffix = Array(buffer.suffix(length))
            if sequences.contains(where: { $0.count > length && $0.starts(with: suffix) }) {
                return suffix
            }
        }
        return []
    }

    private static func constrain(_ logits: MLXArray, to tokenId: Int) -> MLXArray {
        guard logits.ndim >= 1 else { return logits }
        let vocabularySize = logits.dim(-1)
        guard tokenId >= 0, tokenId < vocabularySize else { return logits }
        let indexShape = Array(logits.shape.dropLast()) + [1]
        let indices = MLXArray.full(indexShape, values: MLXArray(Int32(tokenId)), dtype: .int32)
        let masked = MLXArray.full(
            logits.shape, values: MLXArray.maskFill(for: logits.dtype), dtype: logits.dtype)
        let allowed = MLXArray.zeros(indexShape, dtype: logits.dtype)
        return putAlong(masked, indices, values: allowed, axis: -1)
    }

    private static func addBias(to logits: MLXArray, tokenId: Int, bias: Float) -> MLXArray {
        guard logits.ndim >= 1, bias.isFinite, bias != 0 else { return logits }
        let vocabularySize = logits.dim(-1)
        guard tokenId >= 0, tokenId < vocabularySize else { return logits }
        let indexShape = Array(logits.shape.dropLast()) + [1]
        let indices = MLXArray.full(indexShape, values: MLXArray(Int32(tokenId)), dtype: .int32)
        let current = takeAlong(logits, indices, axis: -1).asType(.float32)
        let boosted = (current + MLXArray(bias, dtype: .float32)).asType(logits.dtype)
        return putAlong(logits, indices, values: boosted, axis: -1)
    }
}
