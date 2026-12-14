import BasaltCore
import Foundation

public struct ReasoningStreamTracker: Sendable {
    public let answerOnly: Bool
    public private(set) var isInsideReasoning: Bool = false
    private let openerTokenIDs: Set<Int32>
    private let closerTokenIDs: Set<Int32>
    private let openerByteSuffixes: [[UInt8]]
    private let closerByteSuffixes: [[UInt8]]
    private let maxTailBytes: Int
    private var tailBytes: [UInt8] = []

    public init(config: DKEInterventionConfig) {
        self.answerOnly = config.answerOnly
        self.openerTokenIDs = config.openerTokenIDs
        self.closerTokenIDs = config.closerTokenIDs
        self.openerByteSuffixes = config.thinkingMarkers.open.filter { !$0.isEmpty }.map { Array($0.utf8) }
        self.closerByteSuffixes = config.thinkingMarkers.close.filter { !$0.isEmpty }.map { Array($0.utf8) }
        let maxLen = (openerByteSuffixes + closerByteSuffixes).map(\.count).max() ?? 0
        self.maxTailBytes = max(maxLen, 16)
    }

    public mutating func reset() {
        isInsideReasoning = false
        tailBytes.removeAll(keepingCapacity: true)
    }

    public mutating func observe(tokenID: Int32, vocab: VocabRawBytesTable?) {
        guard answerOnly else { return }
        if !isInsideReasoning, openerTokenIDs.contains(tokenID) {
            isInsideReasoning = true
            tailBytes.removeAll(keepingCapacity: true)
            return
        }
        if isInsideReasoning, closerTokenIDs.contains(tokenID) {
            isInsideReasoning = false
            tailBytes.removeAll(keepingCapacity: true)
            return
        }
        guard let vocab else { return }
        vocab.withBytes(for: UInt32(bitPattern: tokenID)) { span in
            for idx in span.indices {
                tailBytes.append(span[idx])
            }
        }
        if tailBytes.count > maxTailBytes {
            tailBytes.removeFirst(tailBytes.count - maxTailBytes)
        }
        if !isInsideReasoning, openerByteSuffixes.contains(where: { tailBytes.hasSuffix($0) }) {
            isInsideReasoning = true
            tailBytes.removeAll(keepingCapacity: true)
        } else if isInsideReasoning, closerByteSuffixes.contains(where: { tailBytes.hasSuffix($0) }) {
            isInsideReasoning = false
            tailBytes.removeAll(keepingCapacity: true)
        }
    }

    public mutating func ingestPrompt(tokens: Span<UInt32>, vocab: VocabRawBytesTable?) {
        reset()
        guard answerOnly else { return }
        for index in tokens.indices {
            observe(tokenID: Int32(bitPattern: tokens[index]), vocab: vocab)
        }
    }
}

private extension Array where Element == UInt8 {
    func hasSuffix(_ suffix: [UInt8]) -> Bool {
        guard count >= suffix.count, !suffix.isEmpty else { return false }
        let start = count - suffix.count
        for idx in 0 ..< suffix.count {
            if self[start + idx] != suffix[idx] { return false }
        }
        return true
    }
}

public enum FactLogitMath {
    public static func maxOtherAndLogZMinusV(
        logits: Span<Float>,
        excludedToken: Int,
        temperature: Double
    ) -> (maxOther: Double, logZ: Double, finiteOtherCount: Int) {
        var maxOther = -Double.infinity
        var finiteOtherCount = 0
        for idx in logits.indices where idx != excludedToken {
            let value = Double(logits[idx])
            if value.isFinite {
                if value > maxOther { maxOther = value }
                finiteOtherCount += 1
            }
        }
        guard finiteOtherCount > 0 else { return (-.infinity, -.infinity, 0) }
        guard temperature > 1e-6 else { return (maxOther, -.infinity, finiteOtherCount) }

        let invT = 1.0 / temperature
        var expSum = 0.0
        for idx in logits.indices where idx != excludedToken {
            let value = Double(logits[idx])
            if value.isFinite {
                expSum += exp((value - maxOther) * invT)
            }
        }
        let logZ = maxOther * invT + log(max(expSum, 1e-300))
        return (maxOther, logZ, finiteOtherCount)
    }

    public static func overrideDelta(
        logits: Span<Float>,
        targetToken: Int,
        temperature: Double,
        config: SoftInterventionConfig
    ) -> Float {
        guard targetToken >= 0, targetToken < logits.count else { return 0 }
        let vLogit = Double(logits[targetToken])
        guard vLogit.isFinite else { return 0 }
        let stats = maxOtherAndLogZMinusV(logits: logits, excludedToken: targetToken, temperature: temperature)
        guard stats.finiteOtherCount > 0 else { return 0 }
        if temperature <= 1e-6 {
            return Float(max(0.0, (stats.maxOther - vLogit) + config.minMarginDelta))
        }
        let pStar = min(max(config.targetProbability, 1e-6), 1.0 - 1e-6)
        let logitP = log(pStar / (1.0 - pStar))
        return Float(max(0.0, temperature * (logitP + stats.logZ) - vLogit))
    }

    public static func suppressDelta(
        logits: Span<Float>,
        targetToken: Int,
        temperature: Double,
        config: SoftInterventionConfig
    ) -> Float {
        guard targetToken >= 0, targetToken < logits.count else { return 0 }
        let vLogit = Double(logits[targetToken])
        guard vLogit.isFinite else { return 0 }
        let stats = maxOtherAndLogZMinusV(logits: logits, excludedToken: targetToken, temperature: temperature)
        guard stats.finiteOtherCount > 0 else { return 0 }
        if temperature <= 1e-6 {
            return Float(max(0.0, (vLogit - stats.maxOther) + config.minMarginDelta))
        }
        let pSup = min(max(config.targetProbability, 1e-6), 1.0 - 1e-6)
        let logitP = log(pSup / (1.0 - pSup))
        return Float(max(0.0, vLogit - temperature * (logitP + stats.logZ)))
    }
}

public struct FactFSM: Sendable {
    public enum State: Equatable, Sendable {
        case idle
        case emitting(ruleIndex: Int, cursor: Int)
        case suppressTracking(ruleIndex: Int, matchedPrefixCount: Int)
        case cooldown(remaining: Int)
    }

    public enum Action: Equatable, Sendable {
        case none
        case overrideHardMask(ruleIndex: Int, tokenID: Int32, cursor: Int, bypassesStochasticFilters: Bool)
        case overrideSoftAdd(ruleIndex: Int, tokenID: Int32, delta: Float)
        case suppressHardMask(ruleIndex: Int, tokenID: Int32, matchedPrefixCount: Int)
        case suppressSoftSubtract(ruleIndex: Int, tokenID: Int32, delta: Float, matchedPrefixCount: Int)
        case suppressTrackingPrefix(ruleIndex: Int, expectedTokenID: Int32, matchedPrefixCount: Int)
        case abortedByConstraint(ruleIndex: Int, reason: String)

        public var bypassesStochasticFilters: Bool {
            if case .overrideHardMask(_, _, _, let bypasses) = self { return bypasses }
            return false
        }
    }

    public let rules: [CompiledFactRule]
    public let config: DKEInterventionConfig
    public private(set) var state: State = .idle
    public private(set) var reasoning: ReasoningStreamTracker
    public private(set) var lastObservedScores: [RuleResidualScore] = []

    public var isEmitting: Bool {
        if case .emitting = state { return true }
        return false
    }

    public init(rules: [CompiledFactRule], config: DKEInterventionConfig = DKEInterventionConfig()) {
        self.rules = Self.resolveActiveOverlay(rules)
        self.config = config
        self.reasoning = ReasoningStreamTracker(config: config)
    }

    public func makeAhoCorasickGate() -> AhoCorasickGate {
        AhoCorasickGate(ruleAliases: rules.map(\.rule.subjectAliases))
    }

    public static func resolveActiveOverlay(_ rawRules: [CompiledFactRule]) -> [CompiledFactRule] {
        var replacedIDs = Set<UUID>()
        let sorted = rawRules.enumerated().sorted { lhs, rhs in
            if lhs.element.precedence != rhs.element.precedence {
                return lhs.element.precedence > rhs.element.precedence
            }
            return lhs.offset > rhs.offset
        }.map(\.element)
        var kept: [CompiledFactRule] = []
        for entry in sorted {
            if let old = entry.rule.replacesRuleID { replacedIDs.insert(old) }
            guard !entry.rule.tombstone, !replacedIDs.contains(entry.rule.id) else {
                replacedIDs.insert(entry.rule.id)
                continue
            }
            kept.append(entry)
        }
        return kept.reversed()
    }

    public mutating func reset() {
        state = .idle
        reasoning.reset()
        lastObservedScores.removeAll(keepingCapacity: true)
    }

    public mutating func ingestPrompt(tokens: Span<UInt32>, vocab: VocabRawBytesTable?) {
        reasoning.ingestPrompt(tokens: tokens, vocab: vocab)
    }

    public mutating func observeResidual(_ scores: [RuleResidualScore]) {
        lastObservedScores = scores
    }

    public func hasWinningRule(
        l0Window: AhoCorasickWindowState?,
        scores: [RuleResidualScore]
    ) -> Bool {
        winningRuleIndex(l0Window: l0Window, scores: scores) != nil
    }

    public func planAction(
        logits: Span<Float>,
        l0Window: AhoCorasickWindowState?,
        scores: [RuleResidualScore],
        temperature: Double,
        isTokenAllowed: (Int32) -> Bool = { _ in true }
    ) -> Action {
        guard !reasoning.isInsideReasoning else { return .none }
        switch state {
        case .cooldown:
            return .none
        case .emitting(let ruleIndex, let cursor):
            return planOverrideStep(ruleIndex: ruleIndex, cursor: cursor, logits: logits, temperature: temperature, isTokenAllowed: isTokenAllowed)
        case .suppressTracking(let ruleIndex, let matchedCount):
            return planSuppressStep(ruleIndex: ruleIndex, matchedCount: matchedCount, logits: logits, temperature: temperature, isTokenAllowed: isTokenAllowed)
        case .idle:
            guard let winnerIndex = winningRuleIndex(l0Window: l0Window, scores: scores) else { return .none }
            switch rules[winnerIndex].rule.mode {
            case .override:
                return planOverrideStep(ruleIndex: winnerIndex, cursor: 0, logits: logits, temperature: temperature, isTokenAllowed: isTokenAllowed)
            case .suppress:
                return planSuppressStep(ruleIndex: winnerIndex, matchedCount: 0, logits: logits, temperature: temperature, isTokenAllowed: isTokenAllowed)
            }
        }
    }

    public func applyAction(_ action: Action, to logits: inout [Float]) {
        switch action {
        case .overrideHardMask(_, let tokenID, _, _):
            let keep = Int(tokenID)
            guard keep >= 0, keep < logits.count else { break }
            for idx in logits.indices where idx != keep {
                logits[idx] = -.infinity
            }
        case .overrideSoftAdd(_, let tokenID, let delta):
            let idx = Int(tokenID)
            if idx >= 0, idx < logits.count, logits[idx].isFinite {
                logits[idx] += delta
            }
        case .suppressHardMask(_, let tokenID, _):
            let idx = Int(tokenID)
            if idx >= 0, idx < logits.count {
                logits[idx] = -.infinity
            }
        case .suppressSoftSubtract(_, let tokenID, let delta, _):
            let idx = Int(tokenID)
            if idx >= 0, idx < logits.count, logits[idx].isFinite {
                logits[idx] -= delta
            }
        case .none, .suppressTrackingPrefix, .abortedByConstraint:
            break
        }
    }

    public mutating func didSample(
        tokenID: Int32,
        executedAction action: Action,
        vocab: VocabRawBytesTable? = nil
    ) {
        let wasReasoning = reasoning.isInsideReasoning
        reasoning.observe(tokenID: tokenID, vocab: vocab)
        if !wasReasoning, reasoning.isInsideReasoning {
            if case .emitting(let ruleIndex, _) = state {
                state = nextCooldownState(ruleIndex: ruleIndex)
            } else if case .suppressTracking(let ruleIndex, _) = state {
                state = nextCooldownState(ruleIndex: ruleIndex)
            }
            return
        }
        if wasReasoning { return }

        if case .abortedByConstraint(let ruleIndex, _) = action {
            state = nextCooldownState(ruleIndex: ruleIndex)
            return
        }
        advanceStateAfterAnswerSample(tokenID: tokenID, action: action)
    }
}

extension FactFSM {
    private func winningRuleIndex(l0Window: AhoCorasickWindowState?, scores: [RuleResidualScore]) -> Int? {
        var bestIndex: Int?
        var bestMargin = -Double.infinity
        for entry in scores {
            let idx = entry.ruleIndex
            guard idx >= 0, idx < rules.count, !rules[idx].targetTokens.isEmpty else { continue }
            if let l0Window, !l0Window.isRuleActive(idx) { continue }
            let threshold = rules[idx].threshold
            guard entry.score.isFinite, entry.score >= threshold else { continue }
            let margin = Double(entry.score) - Double(threshold)
            guard let current = bestIndex else {
                bestIndex = idx
                bestMargin = margin
                continue
            }
            if isHigherPriority(candidate: idx, candidateMargin: margin, than: current, currentMargin: bestMargin) {
                bestIndex = idx
                bestMargin = margin
            }
        }
        return bestIndex
    }

    private func isHigherPriority(
        candidate: Int,
        candidateMargin: Double,
        than incumbent: Int,
        currentMargin: Double
    ) -> Bool {
        let candPrec = rules[candidate].precedence
        let curPrec = rules[incumbent].precedence
        if candPrec != curPrec { return candPrec > curPrec }
        if candidateMargin != currentMargin { return candidateMargin > currentMargin }
        return rules[candidate].rule.id.uuidString < rules[incumbent].rule.id.uuidString
    }

    private func planOverrideStep(
        ruleIndex: Int,
        cursor: Int,
        logits: Span<Float>,
        temperature: Double,
        isTokenAllowed: (Int32) -> Bool
    ) -> Action {
        let targets = rules[ruleIndex].targetTokens
        guard cursor >= 0, cursor < targets.count else { return .none }
        let tokenID = targets[cursor]
        let idx = Int(tokenID)
        guard idx >= 0, idx < logits.count, isTokenAllowed(tokenID), logits[idx].isFinite else {
            return .abortedByConstraint(ruleIndex: ruleIndex, reason: "target token \(tokenID) blocked by constraint")
        }
        if cursor == 0, config.softOverride.softModeAtCursorZero {
            let delta = FactLogitMath.overrideDelta(
                logits: logits, targetToken: idx, temperature: temperature, config: config.softOverride)
            return .overrideSoftAdd(ruleIndex: ruleIndex, tokenID: tokenID, delta: delta)
        }
        return .overrideHardMask(
            ruleIndex: ruleIndex, tokenID: tokenID, cursor: cursor, bypassesStochasticFilters: true)
    }

    private func planSuppressStep(
        ruleIndex: Int,
        matchedCount: Int,
        logits: Span<Float>,
        temperature: Double,
        isTokenAllowed: (Int32) -> Bool
    ) -> Action {
        let targets = rules[ruleIndex].targetTokens
        guard matchedCount >= 0, matchedCount < targets.count else { return .none }
        let tokenID = targets[matchedCount]
        if matchedCount < targets.count - 1 {
            return .suppressTrackingPrefix(
                ruleIndex: ruleIndex, expectedTokenID: tokenID, matchedPrefixCount: matchedCount)
        }
        let idx = Int(tokenID)
        guard idx >= 0, idx < logits.count, isTokenAllowed(tokenID), logits[idx].isFinite else {
            return .none
        }
        let stats = FactLogitMath.maxOtherAndLogZMinusV(logits: logits, excludedToken: idx, temperature: temperature)
        guard stats.finiteOtherCount > 0 else {
            return .abortedByConstraint(ruleIndex: ruleIndex, reason: "suppress token \(tokenID) is only allowed token")
        }
        if config.softSuppress.softModeAtCursorZero {
            let delta = FactLogitMath.suppressDelta(
                logits: logits, targetToken: idx, temperature: temperature, config: config.softSuppress)
            return .suppressSoftSubtract(
                ruleIndex: ruleIndex, tokenID: tokenID, delta: delta, matchedPrefixCount: matchedCount)
        }
        return .suppressHardMask(ruleIndex: ruleIndex, tokenID: tokenID, matchedPrefixCount: matchedCount)
    }

    private mutating func advanceStateAfterAnswerSample(tokenID: Int32, action: Action) {
        switch state {
        case .cooldown(let remaining):
            state = remaining <= 1 ? .idle : .cooldown(remaining: remaining - 1)
        case .emitting(let ruleIndex, let cursor):
            let targets = rules[ruleIndex].targetTokens
            if cursor < targets.count, tokenID == targets[cursor] {
                let nextCursor = cursor + 1
                state = nextCursor >= targets.count
                    ? nextCooldownState(ruleIndex: ruleIndex)
                    : .emitting(ruleIndex: ruleIndex, cursor: nextCursor)
            } else {
                state = nextCooldownState(ruleIndex: ruleIndex)
            }
        case .suppressTracking(let ruleIndex, let matchedCount):
            let targets = rules[ruleIndex].targetTokens
            if matchedCount < targets.count - 1 {
                state = tokenID == targets[matchedCount]
                    ? .suppressTracking(ruleIndex: ruleIndex, matchedPrefixCount: matchedCount + 1)
                    : nextCooldownState(ruleIndex: ruleIndex)
            } else {
                state = nextCooldownState(ruleIndex: ruleIndex)
            }
        case .idle:
            advanceFromIdle(tokenID: tokenID, action: action)
        }
    }

    private mutating func advanceFromIdle(tokenID: Int32, action: Action) {
        switch action {
        case .overrideHardMask(let rIdx, let expected, _, _), .overrideSoftAdd(let rIdx, let expected, _):
            let targets = rules[rIdx].targetTokens
            guard tokenID == expected else { return }
            state = targets.count <= 1 ? nextCooldownState(ruleIndex: rIdx) : .emitting(ruleIndex: rIdx, cursor: 1)
        case .suppressTrackingPrefix(let rIdx, let expected, _):
            if tokenID == expected {
                state = .suppressTracking(ruleIndex: rIdx, matchedPrefixCount: 1)
            }
        case .suppressHardMask(let rIdx, _, _), .suppressSoftSubtract(let rIdx, _, _, _):
            state = nextCooldownState(ruleIndex: rIdx)
        case .abortedByConstraint(let rIdx, _):
            state = nextCooldownState(ruleIndex: rIdx)
        case .none:
            break
        }
    }

    private func nextCooldownState(ruleIndex: Int) -> State {
        let n = rules[ruleIndex].rule.cooldownTokens
        return n > 0 ? .cooldown(remaining: n) : .idle
    }
}
