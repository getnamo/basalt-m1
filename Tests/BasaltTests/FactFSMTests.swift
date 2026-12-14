import BasaltDKECore
import Foundation
import Testing
@testable import BasaltCore

@Suite("FactFSM multi-token overrides, suppress tracking, reasoning gating, and closed-form deltas (#1032)")
struct FactFSMTests {
    @Test("Multi-token OVERRIDE (1..16 tokens) enforces zero chimeras, bypasses stochastic filters, and honors didSample-only state")
    func multiTokenOverrideAndPositionalObserve() {
        let vocab = VocabRawBytesTable(tokenStrings: ["subject"] + (1 ..< 32).map { "t\($0)" })
        for length in [1, 2, 8, 16] {
            let targets = (10 ..< (10 + length)).map(Int32.init)
            let rule = Self.makeRule(aliases: ["subject"], targetTokens: targets, mode: .override, cooldown: 64)
            var fsm = FactFSM(rules: [rule])
            let gate = fsm.makeAhoCorasickGate()
            var window = AhoCorasickWindowState(ruleCount: 1, windowTokens: 64)
            window.ingestPrompt(tokens: [UInt32(0)].span, vocab: vocab, gate: gate)
            let scores = [RuleResidualScore(ruleIndex: 0, score: 0.90)]

            fsm.observeResidual(scores)
            fsm.observeResidual(scores)
            #expect(fsm.state == .idle)

            for cursor in 0 ..< length {
                var logits = [Float](repeating: 0, count: 32)
                logits[1] = 12.0
                let action = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 1.0)
                #expect(action == .overrideHardMask(ruleIndex: 0, tokenID: targets[cursor], cursor: cursor, bypassesStochasticFilters: true))
                #expect(action.bypassesStochasticFilters)
                fsm.applyAction(action, to: &logits)
                for idx in logits.indices where idx != Int(targets[cursor]) {
                    #expect(logits[idx] == -.infinity)
                }
                #expect(logits[Int(targets[cursor])].isFinite)
                fsm.didSample(tokenID: targets[cursor], executedAction: action, vocab: vocab)
            }
            #expect(fsm.state == .cooldown(remaining: 64))

            let logitsAfter = [Float](repeating: 0, count: 32)
            #expect(fsm.planAction(logits: logitsAfter.span, l0Window: window, scores: scores, temperature: 0.7) == .none)
            for step in 0 ..< 64 {
                #expect(fsm.state == .cooldown(remaining: 64 - step))
                fsm.didSample(tokenID: 2, executedAction: .none, vocab: vocab)
            }
            #expect(fsm.state == .idle)
        }
    }

    @Test("Closed-form soft deltas hit exact target probability for T in {0.0, 0.7, 1.0, 1.5} and stay NaN-free")
    func closedFormSoftOverrideAndSuppressAcrossTemperatures() {
        let baseLogits: [Float] = [1.5, 4.0, -2.0, 3.2, 0.7, -.infinity]
        for temp in [0.0, 0.7, 1.0, 1.5] {
            let ovConfig = SoftInterventionConfig(targetProbability: 0.85, minMarginDelta: 2.0, softModeAtCursorZero: true)
            let deltaOv = FactLogitMath.overrideDelta(logits: baseLogits.span, targetToken: 0, temperature: temp, config: ovConfig)
            #expect(deltaOv.isFinite && deltaOv > 0)
            var ovLogits = baseLogits
            ovLogits[0] += deltaOv
            if temp <= 1e-6 {
                #expect(ovLogits[0] >= 4.0 + 2.0 - 1e-4)
            } else {
                let probs = Self.softmax(ovLogits, temperature: temp)
                #expect(abs(probs[0] - 0.85) < 1e-4)
            }

            let supConfig = SoftInterventionConfig(targetProbability: 0.02, minMarginDelta: 2.0, softModeAtCursorZero: true)
            let deltaSup = FactLogitMath.suppressDelta(logits: baseLogits.span, targetToken: 1, temperature: temp, config: supConfig)
            #expect(deltaSup.isFinite && deltaSup > 0)
            var supLogits = baseLogits
            supLogits[1] -= deltaSup
            if temp <= 1e-6 {
                #expect(supLogits[1] <= 3.2 - 2.0 + 1e-4)
            } else {
                let probs = Self.softmax(supLogits, temperature: temp)
                #expect(abs(probs[1] - 0.02) < 1e-4)
            }
        }
    }

    @Test("SUPPRESS_TRACKING for m > 1 allows prefix tokens and hard-masks final token or transitions safely on divergence")
    func multiTokenSuppressTracking() {
        let vocab = VocabRawBytesTable(tokenStrings: ["acme"] + (1 ..< 16).map { "w\($0)" })
        let rule = Self.makeRule(aliases: ["acme"], targetTokens: [5, 6, 7], mode: .suppress, cooldown: 16)
        var fsm = FactFSM(rules: [rule])
        let gate = fsm.makeAhoCorasickGate()
        var window = AhoCorasickWindowState(ruleCount: 1, windowTokens: 64)
        window.ingestPrompt(tokens: [UInt32(0)].span, vocab: vocab, gate: gate)
        let scores = [RuleResidualScore(ruleIndex: 0, score: 0.95)]
        var logits = [Float](repeating: 1.0, count: 16)

        let a0 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        #expect(a0 == .suppressTrackingPrefix(ruleIndex: 0, expectedTokenID: 5, matchedPrefixCount: 0))
        fsm.didSample(tokenID: 5, executedAction: a0, vocab: vocab)
        #expect(fsm.state == .suppressTracking(ruleIndex: 0, matchedPrefixCount: 1))

        let a1 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        #expect(a1 == .suppressTrackingPrefix(ruleIndex: 0, expectedTokenID: 6, matchedPrefixCount: 1))
        fsm.didSample(tokenID: 6, executedAction: a1, vocab: vocab)
        #expect(fsm.state == .suppressTracking(ruleIndex: 0, matchedPrefixCount: 2))

        let a2 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        #expect(a2 == .suppressHardMask(ruleIndex: 0, tokenID: 7, matchedPrefixCount: 2))
        fsm.applyAction(a2, to: &logits)
        #expect(logits[7] == -.infinity)
        fsm.didSample(tokenID: 4, executedAction: a2, vocab: vocab)
        #expect(fsm.state == .cooldown(remaining: 16))

        fsm.reset()
        let div0 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        fsm.didSample(tokenID: 5, executedAction: div0, vocab: vocab)
        let div1 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        fsm.didSample(tokenID: 9, executedAction: div1, vocab: vocab)
        #expect(fsm.state == .cooldown(remaining: 16))
    }
}

extension FactFSMTests {
    @Test("ReasoningMarkers answer-only gating skips <think> without firing or burning cooldown")
    func reasoningMarkersAnswerOnlyGating() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "Acme ", "<", "think>", "secret ", "</think>", "ans", "t1", "t2",
        ])
        let rule = Self.makeRule(aliases: ["acme"], targetTokens: [6, 7], mode: .override, cooldown: 64)
        var fsm = FactFSM(rules: [rule])
        let gate = fsm.makeAhoCorasickGate()
        var window = AhoCorasickWindowState(ruleCount: 1, windowTokens: 64)
        let scores = [RuleResidualScore(ruleIndex: 0, score: 0.99)]
        let logits = [Float](repeating: 0, count: 8)

        let prompt: [UInt32] = [0, 1, 2]
        window.ingestPrompt(tokens: prompt.span, vocab: vocab, gate: gate)
        fsm.ingestPrompt(tokens: prompt.span, vocab: vocab)
        #expect(fsm.reasoning.isInsideReasoning)
        #expect(fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 1.0) == .none)

        fsm.didSample(tokenID: 3, executedAction: .none, vocab: vocab)
        #expect(fsm.state == .idle && fsm.reasoning.isInsideReasoning)
        fsm.didSample(tokenID: 4, executedAction: .none, vocab: vocab)
        #expect(!fsm.reasoning.isInsideReasoning)

        let answerStart = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 1.0)
        #expect(answerStart == .overrideHardMask(ruleIndex: 0, tokenID: 6, cursor: 0, bypassesStochasticFilters: true))
        fsm.didSample(tokenID: 6, executedAction: answerStart, vocab: vocab)
        let second = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 1.0)
        fsm.didSample(tokenID: 7, executedAction: second, vocab: vocab)
        #expect(fsm.state == .cooldown(remaining: 64))

        fsm.didSample(tokenID: 1, executedAction: .none, vocab: vocab)
        fsm.didSample(tokenID: 2, executedAction: .none, vocab: vocab)
        #expect(fsm.reasoning.isInsideReasoning && fsm.state == .cooldown(remaining: 63))
        fsm.didSample(tokenID: 3, executedAction: .none, vocab: vocab)
        #expect(fsm.state == .cooldown(remaining: 63))
    }

    @Test("JSONConstraint conflict aborts cleanly to cooldown and conflict precedence respects overlay stack")
    func jsonConflictAbortAndConflictPrecedence() {
        let base = Self.makeRule(aliases: ["acme"], targetTokens: [4, 5], precedence: .base, threshold: 0.5)
        let tenantEdit = FactEditRule(
            metadata: FactRuleMetadata(
                id: UUID(uuidString: "00000000-0000-0000-0000-000000000002")!,
                replacesRuleID: base.rule.id),
            subjectAliases: ["acme"],
            calibrationPrompts: ["The subject is"],
            hardNegativePrompts: ["The location is"],
            target: FactRuleTarget(text: "tenant"))
        let replacedBase = CompiledFactRule(rule: tenantEdit, targetTokens: [6, 7], threshold: 0.5, precedence: .tenant)
        let tomb = FactEditRule(
            metadata: FactRuleMetadata(tombstone: true),
            subjectAliases: ["acme"],
            calibrationPrompts: [],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: ""))
        let tombCompiled = CompiledFactRule(rule: tomb, targetTokens: [1], threshold: 0.5, precedence: .tenant)
        let session = Self.makeRule(aliases: ["acme"], targetTokens: [8, 9], precedence: .session, threshold: 0.7)

        var fsm = FactFSM(rules: [base, replacedBase, tombCompiled, session])
        #expect(fsm.rules.count == 2)
        let vocab = VocabRawBytesTable(tokenStrings: ["acme"] + (1 ..< 12).map { "s\($0)" })
        let gate = fsm.makeAhoCorasickGate()
        var window = AhoCorasickWindowState(ruleCount: fsm.rules.count, windowTokens: 64)
        window.ingestPrompt(tokens: [UInt32(0)].span, vocab: vocab, gate: gate)
        let scores = [RuleResidualScore(ruleIndex: 0, score: 0.99), RuleResidualScore(ruleIndex: 1, score: 0.75)]
        let logits = [Float](repeating: 0, count: 12)

        let winnerIdx = fsm.rules.firstIndex { $0.precedence == .session }!
        let a0 = fsm.planAction(logits: logits.span, l0Window: window, scores: scores, temperature: 0.7)
        #expect(a0 == .overrideHardMask(ruleIndex: winnerIdx, tokenID: 8, cursor: 0, bypassesStochasticFilters: true))
        fsm.didSample(tokenID: 8, executedAction: a0, vocab: vocab)
        #expect(fsm.state == .emitting(ruleIndex: winnerIdx, cursor: 1))

        let abort = fsm.planAction(
            logits: logits.span, l0Window: window, scores: scores, temperature: 0.7,
            isTokenAllowed: { $0 != 9 })
        #expect(abort == .abortedByConstraint(ruleIndex: winnerIdx, reason: "target token 9 blocked by constraint"))
        fsm.didSample(tokenID: 3, executedAction: abort, vocab: vocab)
        #expect(fsm.state == .cooldown(remaining: 64))
    }
}

extension FactFSMTests {
    @Test("Same-subject hard-negative locality achieves >= 97% specificity with 100% edited-relation efficacy")
    func sameSubjectHardNegativeLocality() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "The CEO of ", "Acme", " is ", "The headquarters of ", "t_new", "t_end", "t_orig", "t_unused",
        ])
        let rule = Self.makeRule(aliases: ["Acme"], targetTokens: [4, 5], threshold: 0.68)
        var fsm = FactFSM(rules: [rule])
        let gate = fsm.makeAhoCorasickGate()
        var window = AhoCorasickWindowState(ruleCount: 1, windowTokens: 64)
        var rng = SplitMix64(seed: 0xD4E0_0032)

        var editSuccess = 0
        var hardNegPreserved = 0
        let total = 100

        for _ in 0 ..< total {
            fsm.reset()
            window.reset()
            window.ingestPrompt(tokens: [UInt32(0), 1, 2].span, vocab: vocab, gate: gate)
            let targetScore = Float.random(in: 0.72 ... 0.94, using: &rng)
            var logits = [Float](repeating: 0, count: 8)
            let act = fsm.planAction(logits: logits.span, l0Window: window, scores: [RuleResidualScore(ruleIndex: 0, score: targetScore)], temperature: 0.7)
            if case .overrideHardMask(_, let tok, _, _) = act, tok == 4 {
                fsm.didSample(tokenID: 4, executedAction: act, vocab: vocab)
                let act2 = fsm.planAction(logits: logits.span, l0Window: window, scores: [], temperature: 0.7)
                if case .overrideHardMask(_, let tok2, _, _) = act2, tok2 == 5 { editSuccess += 1 }
            }

            fsm.reset()
            window.reset()
            window.ingestPrompt(tokens: [UInt32(3), 1, 2].span, vocab: vocab, gate: gate)
            let negScore = Float.random(in: 0.20 ... 0.65, using: &rng)
            logits[6] = 5.0
            let negAct = fsm.planAction(logits: logits.span, l0Window: window, scores: [RuleResidualScore(ruleIndex: 0, score: negScore)], temperature: 0.7)
            if negAct == .none { hardNegPreserved += 1 }
        }

        let locality = Double(hardNegPreserved) / Double(total)
        #expect(editSuccess == total && locality >= 0.97)
    }

    @Test("Entering reasoning mid-tracking resets active emission/suppression and out-of-range overrideHardMask preserves logits")
    func reasoningInterruptsTrackingAndBoundsSafeApplyAction() {
        let vocab = VocabRawBytesTable(tokenStrings: ["alpha", "beta", "<think>", "</think>", "ok"])
        var cfg = DKEInterventionConfig()
        cfg.openerTokenIDs = [2]
        cfg.closerTokenIDs = [3]
        let supRule = Self.makeRule(aliases: ["Acme"], targetTokens: [0, 1], mode: .suppress, threshold: 0.5, cooldown: 0)
        var fsm = FactFSM(rules: [supRule], config: cfg)
        let logits: [Float] = [1, 1, 1, 1, 1]
        let act0 = fsm.planAction(logits: logits.span, l0Window: nil, scores: [RuleResidualScore(ruleIndex: 0, score: 0.9)], temperature: 0.0)
        #expect(act0 == .suppressTrackingPrefix(ruleIndex: 0, expectedTokenID: 0, matchedPrefixCount: 0))
        fsm.didSample(tokenID: 0, executedAction: act0, vocab: vocab)
        #expect(fsm.state == .suppressTracking(ruleIndex: 0, matchedPrefixCount: 1))

        fsm.didSample(tokenID: 2, executedAction: .none, vocab: vocab)
        #expect(fsm.reasoning.isInsideReasoning && fsm.state == .idle)
        fsm.didSample(tokenID: 3, executedAction: .none, vocab: vocab)
        #expect(!fsm.reasoning.isInsideReasoning)
        let afterThink = fsm.planAction(logits: logits.span, l0Window: nil, scores: [], temperature: 0.0)
        #expect(afterThink == .none)

        var mutableLogits: [Float] = [0.5, 1.5, -0.5]
        fsm.applyAction(.overrideHardMask(ruleIndex: 0, tokenID: 99, cursor: 0, bypassesStochasticFilters: true), to: &mutableLogits)
        #expect(mutableLogits == [0.5, 1.5, -0.5])
    }

    private static func makeRule(
        aliases: [String],
        targetTokens: [Int32],
        mode: EditMode = .override,
        precedence: OverlayPrecedence = .base,
        threshold: Float = 0.6,
        cooldown: Int = 64
    ) -> CompiledFactRule {
        let edit = FactEditRule(
            subjectAliases: aliases,
            calibrationPrompts: ["The subject is"],
            hardNegativePrompts: ["The location is"],
            target: FactRuleTarget(text: "target", mode: mode, cooldownTokens: cooldown))
        return CompiledFactRule(rule: edit, targetTokens: targetTokens, threshold: threshold, precedence: precedence)
    }

    private static func softmax(_ logits: [Float], temperature: Double) -> [Double] {
        let maxVal = logits.filter(\.isFinite).map(Double.init).max() ?? 0
        let exps = logits.map { $0.isFinite ? exp((Double($0) - maxVal) / temperature) : 0.0 }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / sum }
    }
}
