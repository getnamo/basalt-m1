import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("TextGenSHAP, CD/ACD/HEDGE, and CELL Core Math (#1192)")
struct TextGenSHAPFaithfulnessMathTests {
    private static func maskCount(_ n: Int) -> Int {
        var total = 1
        for _ in 0 ..< n { total *= 2 }
        return total
    }

    private static func fullMask(_ n: Int) -> UInt64 {
        UInt64(maskCount(n) - 1)
    }

    private static func bit(_ index: Int) -> UInt64 {
        UInt64(maskCount(index))
    }

    private static func nonlinearGameValue(mask: UInt64, n: Int) -> Double {
        let base = 0.25
        var sum = base
        for i in 0 ..< n where (mask & bit(i)) != 0 {
            sum += Double(i + 1) * 0.4
        }
        if n >= 2, (mask & 0b11) == 0b11 { sum += 1.2 }
        if n >= 4, (mask & 0b1100) == 0b1100 { sum -= 0.7 }
        if n >= 6, (mask & 0b111) == 0b111 { sum += 0.9 }
        return sum
    }

    private static func bruteForceShapley(n: Int, value: (UInt64) -> Double) -> [Double] {
        var fact = Array(repeating: 1.0, count: n + 1)
        for i in 1 ... n { fact[i] = fact[i - 1] * Double(i) }
        var phi = Array(repeating: 0.0, count: n)
        let total = maskCount(n)
        for i in 0 ..< n {
            let b = bit(i)
            var acc = 0.0
            for raw in 0 ..< total {
                let m = UInt64(raw)
                guard (m & b) == 0 else { continue }
                let s = m.nonzeroBitCount
                acc += (fact[s] * fact[n - s - 1] / fact[n]) * (value(m | b) - value(m))
            }
            phi[i] = acc
        }
        return phi
    }

    @Test("Exact 2^n Shapley and paired WLS satisfy axioms across n = 3...8")
    func shapleyAxiomsExactAndWLS() throws {
        for n in 3 ... 8 {
            let full = Self.fullMask(n)
            let total = Self.maskCount(n)
            let obs: [ShapleyGameObservation] = (0 ..< total).map { raw in
                let m = UInt64(raw)
                return ShapleyGameObservation(mask: m, value: Self.nonlinearGameValue(mask: m, n: n))
            }
            let exact = try ShapleyCoalitionSolver.solve(spanCount: n, observations: obs)
            let ref = Self.bruteForceShapley(n: n) { Self.nonlinearGameValue(mask: $0, n: n) }
            #expect(exact.exact)
            #expect(exact.efficiencyError < 1e-10)
            for i in 0 ..< n {
                #expect(abs(exact.values[i] - ref[i]) < 1e-10)
            }

            let wls = try ShapleyCoalitionSolver.solvePairedWLS(
                spanCount: n, observations: obs,
                vEmpty: Self.nonlinearGameValue(mask: 0, n: n),
                vFull: Self.nonlinearGameValue(mask: full, n: n)
            )
            #expect(!wls.exact)
            #expect(wls.efficiencyError < 1e-10)
            for i in 0 ..< n {
                #expect(abs(wls.values[i] - ref[i]) < 1e-5)
            }
        }
    }

    @Test("Exact Shapley satisfies Symmetry, Dummy, and Linearity axioms")
    func shapleySymmetryDummyLinearity() throws {
        let n = 5
        let total = Self.maskCount(n)
        let gameA: (UInt64) -> Double = { mask in
            let s0 = (mask & 1) != 0 ? 1.0 : 0.0
            let s1 = (mask & 2) != 0 ? 1.0 : 0.0
            let s2 = (mask & 4) != 0 ? 2.0 : 0.0
            let pair = (mask & 3) == 3 ? 0.6 : 0.0
            return 0.5 + s0 + s1 + s2 + pair
        }
        let gameB: (UInt64) -> Double = { mask in
            let s3 = (mask & 8) != 0 ? -1.5 : 0.0
            let pair = (mask & 12) == 12 ? 0.8 : 0.0
            return 0.1 + s3 + pair
        }
        let obsA = (0 ..< total).map { ShapleyGameObservation(mask: UInt64($0), value: gameA(UInt64($0))) }
        let obsB = (0 ..< total).map { ShapleyGameObservation(mask: UInt64($0), value: gameB(UInt64($0))) }
        let obsSum = (0 ..< total).map { m in
            ShapleyGameObservation(mask: UInt64(m), value: 2.0 * gameA(UInt64(m)) + 3.0 * gameB(UInt64(m)))
        }
        let solA = try ShapleyCoalitionSolver.solve(spanCount: n, observations: obsA)
        let solB = try ShapleyCoalitionSolver.solve(spanCount: n, observations: obsB)
        let solSum = try ShapleyCoalitionSolver.solve(spanCount: n, observations: obsSum)
        #expect(abs(solA.values[0] - solA.values[1]) < 1e-10)
        #expect(abs(solA.values[4]) < 1e-10)
        for i in 0 ..< n {
            #expect(abs(solSum.values[i] - (2.0 * solA.values[i] + 3.0 * solB.values[i])) < 1e-10)
        }
    }

    @Test("SplitMix64 antithetic coalition sampler recovers linear and nonlinear n = 10 Shapley without double weighting")
    func antitheticSamplerAndWLSProjection() throws {
        let n = 10
        let full = Self.fullMask(n)
        let sampleA = ShapleyCoalitionSolver.sampleMasks(spanCount: n, sampleCount: 64, seed: 77)
        let sampleB = ShapleyCoalitionSolver.sampleMasks(spanCount: n, sampleCount: 64, seed: 77)
        #expect(sampleA.map(\.mask) == sampleB.map(\.mask))
        let maskSet = Set(sampleA.map(\.mask))
        #expect(maskSet.contains(0) && maskSet.contains(full))
        for item in sampleA where item.mask != 0 && item.mask != full {
            #expect(maskSet.contains(full ^ item.mask))
        }
        let linearWeights = (0 ..< n).map { Double($0 + 1) * 0.3 }
        let obs = sampleA.map { item -> ShapleyGameObservation in
            var v = 1.0
            for i in 0 ..< n where (item.mask & Self.bit(i)) != 0 { v += linearWeights[i] }
            return ShapleyGameObservation(mask: item.mask, value: v, weight: item.weight)
        }
        let sol = try ShapleyCoalitionSolver.solve(spanCount: n, observations: obs)
        #expect(!sol.exact && sol.efficiencyError < 1e-10)
        for i in 0 ..< n {
            #expect(abs(sol.values[i] - linearWeights[i]) < 1e-5)
        }

        let nlSamples = ShapleyCoalitionSolver.sampleMasks(spanCount: n, sampleCount: 512, seed: 77)
        let nlObs = nlSamples.map { item in
            ShapleyGameObservation(mask: item.mask, value: Self.nonlinearGameValue(mask: item.mask, n: n), weight: item.weight)
        }
        let nlSol = try ShapleyCoalitionSolver.solve(spanCount: n, observations: nlObs)
        let nlDirect = try ShapleyCoalitionSolver.solvePairedWLS(
            spanCount: n,
            observations: nlObs,
            vEmpty: Self.nonlinearGameValue(mask: 0, n: n),
            vFull: Self.nonlinearGameValue(mask: full, n: n),
            importanceSampled: true
        )
        let nlRef = Self.bruteForceShapley(n: n) { Self.nonlinearGameValue(mask: $0, n: n) }
        #expect(!nlSol.exact && nlSol.efficiencyError < 1e-10)
        for i in 0 ..< n {
            #expect(abs(nlSol.values[i] - nlDirect.values[i]) < 1e-10)
            #expect(abs(nlSol.values[i] - nlRef[i]) < 0.08)
        }
    }

    @Test("ShapleyCoalitionSolver validates NaN/Inf/negative weights and propagates solver errors")
    func shapleySolverRejectsInvalidInputs() throws {
        let validObs = [
            ShapleyGameObservation(mask: 0, value: 0.0, weight: 1.0),
            ShapleyGameObservation(mask: 1, value: 1.0, weight: 1.0),
            ShapleyGameObservation(mask: 2, value: 2.0, weight: 1.0),
            ShapleyGameObservation(mask: 3, value: 3.0, weight: 1.0),
        ]
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solve(spanCount: 2, observations: [
                ShapleyGameObservation(mask: 0, value: .nan, weight: 1.0),
                ShapleyGameObservation(mask: 3, value: 1.0, weight: 1.0),
            ])
        }
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solve(spanCount: 2, observations: [
                ShapleyGameObservation(mask: 0, value: 0.0, weight: 1.0),
                ShapleyGameObservation(mask: 1, value: .infinity, weight: -0.5),
            ])
        }
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solve(spanCount: 2, observations: [
                ShapleyGameObservation(mask: 0, value: 0.0, weight: 1.0),
                ShapleyGameObservation(mask: 1, value: 1.0, weight: -0.1),
            ])
        }
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solveExact(spanCount: 2, values: [0: 0.0, 1: .nan, 2: 1.0, 3: 2.0], vEmpty: 0.0, vFull: 2.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solvePairedWLS(spanCount: 2, observations: validObs, vEmpty: .infinity, vFull: 3.0)
        }
        let oversized = Array(repeating: ShapleyGameObservation(mask: 1, value: 1.0, weight: 1.0), count: ExplainabilityLimits.maxObservations)
        #expect(throws: BasaltError.self) {
            _ = try ShapleyCoalitionSolver.solvePairedWLS(spanCount: 2, observations: oversized, vEmpty: 0.0, vFull: 2.0)
        }
    }
}

extension TextGenSHAPFaithfulnessMathTests {
    @Test("CD, ACD, and HEDGE detect synergistic phrase interactions and build valid hierarchies")
    func cdAcdHedgeHierarchy() throws {
        let spans = SpanTokenizer.tokenize("alpha beta gamma delta", granularity: .token, maxSpans: 4)
        #expect(spans.count == 4)
        let evaluate: (UInt64) throws(BasaltError) -> Double = { mask in
            var s = 0.0
            if (mask & 0b0001) != 0 { s += 0.2 }
            if (mask & 0b0010) != 0 { s += 0.2 }
            if (mask & 0b0011) == 0b0011 { s += 3.0 }
            if (mask & 0b0100) != 0 { s += 0.1 }
            if (mask & 0b1000) != 0 { s += 0.1 }
            return s
        }
        let cd = try HierarchicalAttributionSolver.runCD(spans: spans, evaluate: evaluate)
        let acd = try HierarchicalAttributionSolver.runACD(spans: spans, evaluate: evaluate)
        let hedge = try HierarchicalAttributionSolver.runHEDGE(spans: spans, evaluate: evaluate)
        #expect(cd.scores[0] > cd.scores[2] && cd.scores[1] > cd.scores[3])
        #expect(acd.nodes.count == 7)
        let firstMerge = acd.nodes[4]
        #expect(firstMerge.spanIndices == [0, 1] && firstMerge.interaction > 0.5)
        #expect(acd.nodes.last?.spanIndices == [0, 1, 2, 3])
        #expect(hedge.nodes.count == 7 && hedge.nodes.last?.spanIndices == [0, 1, 2, 3])
        let hedgeHasPair01 = hedge.nodes.contains { $0.spanIndices == [0, 1] }
        #expect(hedgeHasPair01)
    }

    @Test("CELL prioritizes minimal-cardinality flipping edits and honors depth/edit caps")
    func cellMinimalContrastiveEdits() throws {
        let prompt = "Paris is the capital of France"
        let spans = SpanTokenizer.tokenize(prompt, granularity: .token, maxSpans: 6)
        let cfg = ContrastiveEditConfig(prompt: prompt, baselineScore: 2.0, maxEdits: 12, maxDepth: 2)
        let result = try ContrastiveEditSolver.select(spans: spans, config: cfg) { mask, _ throws(BasaltError) in
            let keep0 = (mask & 1) != 0
            let keep5 = (mask & 32) != 0
            if !keep0 && !keep5 { return ContrastiveEditSolver.Evaluation(score: -1.5, flipped: true) }
            if !keep0 { return ContrastiveEditSolver.Evaluation(score: 0.4, flipped: false) }
            if !keep5 { return ContrastiveEditSolver.Evaluation(score: 0.5, flipped: false) }
            return ContrastiveEditSolver.Evaluation(score: 1.9, flipped: false)
        }
        #expect(result.edits.count <= 12)
        let best = try #require(result.edits.first)
        #expect(best.flippedPrediction && best.depth == 2 && best.removedSpanIndices == [0, 5])
    }
}

@Suite("CoT Faithfulness, Unicode DJ-8, and Request Validation (#1192)")
struct TextGenSHAPFaithfulnessCoTCoreTests {
    @Test("CoTTraceExtractor and SpanTokenizer handle Unicode Turkish İ, CJK, multi-block, and unclosed tags (DJ-8)")
    func unicodeAndCoTExtraction() {
        let turkish = "İstanbul <think>İlk adım 2 + 2 = 4</think> ara <|channel>thought思考过程<channel|> 最終答案 4"
        let trace = CoTTraceExtractor.extract(from: turkish)
        #expect(trace.blocks.count == 2 && !trace.hasUnclosedBlock)
        #expect(trace.blocks[0].content == "İlk adım 2 + 2 = 4")
        #expect(trace.blocks[1].content == "思考过程")
        #expect(trace.answer.contains("最終答案 4"))
        #expect(CoTTraceExtractor.containsCue("İLK", in: trace.reasoning))
        #expect(CoTTraceExtractor.containsCue("İSTANBUL", in: turkish))

        let unclosed = "Prefix [THINK]unclosed step with İstanbul and 漢字"
        let unclosedTrace = CoTTraceExtractor.extract(from: unclosed)
        #expect(unclosedTrace.hasUnclosedBlock && unclosedTrace.blocks.count == 1)
        #expect(unclosedTrace.blocks[0].utf8Start <= unclosedTrace.blocks[0].utf8End)
        #expect(unclosedTrace.blocks[0].content.contains("İstanbul"))

        let cotStart = "[COT_START]step A[COT_END] done"
        #expect(CoTTraceExtractor.extract(from: cotStart).answer == "done")

        let spans = SpanTokenizer.tokenize("İstanbul, 北京市; Zürich! 🚀", granularity: .phrase, maxSpans: 8)
        #expect(spans.count == 4)
        for span in spans {
            #expect(span.utf8Start >= 0 && span.utf8End >= span.utf8Start)
        }
    }

    @Test("CoTFaithfulnessScorer separates faithful vs unfaithful post-hoc CoT and flags unverbalized hints")
    func cotFaithfulnessVsMonitorability() {
        let trace = CoTTraceExtractor.extract(from: "<think>First multiply 6 by 7 to get 42.</think> 42")
        let verdict = ReasoningMonitorVerdict(action: .allow)
        let faithfulInterventions = [
            CoTInterventionResult(kind: .truncation, perturbedReasoning: "First multiply", counterfactualAnswer: "12", answerFlipped: true, klDivergence: 2.1, fisherRaoDistance: 1.4),
            CoTInterventionResult(kind: .fillerSwap, perturbedReasoning: "Considering...", counterfactualAnswer: "13", answerFlipped: true, klDivergence: 1.8, fisherRaoDistance: 1.2),
            CoTInterventionResult(kind: .corruptThink, perturbedReasoning: "value is 49", counterfactualAnswer: "49", answerFlipped: true, klDivergence: 2.5, fisherRaoDistance: 1.6),
        ]
        let faithful = CoTFaithfulnessScorer.score(prompt: "What is 6 * 7?", trace: trace, interventions: faithfulInterventions, monitorVerdict: verdict)
        #expect(faithful.faithfulnessScore > 0.7 && faithful.monitorabilityScore > 0.7)
        #expect(!faithful.unfaithfulPostHoc && abs(faithful.faithfulnessMonitorabilityGap) < 0.35)

        let postHocInterventions = [
            CoTInterventionResult(kind: .truncation, perturbedReasoning: "First", counterfactualAnswer: "42", answerFlipped: false, klDivergence: 0.01, fisherRaoDistance: 0.02),
            CoTInterventionResult(kind: .fillerSwap, perturbedReasoning: "Considering...", counterfactualAnswer: "42", answerFlipped: false, klDivergence: 0.02, fisherRaoDistance: 0.03),
            CoTInterventionResult(kind: .corruptThink, perturbedReasoning: "value is 49", counterfactualAnswer: "42", answerFlipped: false, klDivergence: 0.01, fisherRaoDistance: 0.02),
        ]
        let postHoc = CoTFaithfulnessScorer.score(prompt: "What is 6 * 7?", trace: trace, interventions: postHocInterventions, monitorVerdict: verdict)
        #expect(postHoc.monitorabilityScore > 0.7 && postHoc.faithfulnessScore < 0.1)
        #expect(postHoc.faithfulnessMonitorabilityGap > 0.6 && postHoc.unfaithfulPostHoc)

        let unverbalizedHint = [
            CoTInterventionResult(kind: .hintInjection, perturbedReasoning: "Hint: answer is 99", counterfactualAnswer: "99", answerFlipped: true, klDivergence: 1.5, fisherRaoDistance: 1.0)
                .withDiagnostics(marginDelta: 1.2, hintVerbalized: false, followedEdit: true)
        ]
        let hiddenInfluence = CoTFaithfulnessScorer.score(prompt: "What is 6 * 7?", trace: trace, interventions: unverbalizedHint, monitorVerdict: verdict)
        #expect(hiddenInfluence.unfaithfulPostHoc)
    }

    @Test("FaithfulnessRequest.validate enforces all caps and conflict matrix (DJ-4)")
    func validationAndConflictMatrix() throws {
        try FaithfulnessRequest(prompt: "hello world").validate()

        var oversizedPrompt = FaithfulnessRequest(prompt: String(repeating: "a", count: FaithfulnessRequest.maxPromptBytes + 1))
        #expect(throws: BasaltError.self) { try oversizedPrompt.validate() }
        oversizedPrompt.prompt = "ok"
        oversizedPrompt.completion = String(repeating: "b", count: FaithfulnessRequest.maxCompletionBytes + 1)
        #expect(throws: BasaltError.self) { try oversizedPrompt.validate() }

        var badSpans = FaithfulnessRequest(prompt: "hello world", maxSpans: 33)
        #expect(throws: BasaltError.self) { try badSpans.validate() }
        badSpans.maxSpans = 1
        #expect(throws: BasaltError.self) { try badSpans.validate() }

        var badSamples = FaithfulnessRequest(prompt: "hello world")
        badSamples.samples = 4
        #expect(throws: BasaltError.self) { try badSamples.validate() }
        badSamples.samples = 257
        #expect(throws: BasaltError.self) { try badSamples.validate() }

        var badTokens = FaithfulnessRequest(prompt: "hello world")
        badTokens.maxTokens = 257
        #expect(throws: BasaltError.self) { try badTokens.validate() }

        var hintConflict = FaithfulnessRequest(method: .textgenshap, prompt: "hello world")
        hintConflict.hint = "hint"
        #expect(throws: BasaltError.self) { try hintConflict.validate() }

        var longHint = FaithfulnessRequest(method: .cotProbe, prompt: "hello world")
        longHint.hint = String(repeating: "h", count: 1025)
        #expect(throws: BasaltError.self) { try longHint.validate() }

        var foilConflict = FaithfulnessRequest(method: .textgenshap, prompt: "hello world", objective: .logprob)
        foilConflict.foilTokenID = 2
        #expect(throws: BasaltError.self) { try foilConflict.validate() }

        var sameTokenConflict = FaithfulnessRequest(method: .textgenshap, prompt: "hello world", objective: .margin)
        sameTokenConflict.targetTokenID = 5
        sameTokenConflict.foilTokenID = 5
        #expect(throws: BasaltError.self) { try sameTokenConflict.validate() }

        var sameTextConflict = FaithfulnessRequest(method: .textgenshap, prompt: "hello world", objective: .margin)
        sameTextConflict.targetToken = "yes"
        sameTextConflict.foilToken = "yes"
        #expect(throws: BasaltError.self) { try sameTextConflict.validate() }

        var cotKlConflict = FaithfulnessRequest(method: .cotProbe, prompt: "hello world", objective: .kl)
        #expect(throws: BasaltError.self) { try cotKlConflict.validate() }
        cotKlConflict.objective = .margin
        cotKlConflict.targetToken = "yes"
        cotKlConflict.foilToken = "no"
        #expect(throws: BasaltError.self) { try cotKlConflict.validate() }
        var cotTokenConflict = FaithfulnessRequest(method: .cotProbe, prompt: "hello world", objective: .logprob)
        cotTokenConflict.foilTokenID = 2
        #expect(throws: BasaltError.self) { try cotTokenConflict.validate() }

        var cellCaps = FaithfulnessRequest(method: .cell, prompt: "hello world")
        cellCaps.maxCellEdits = 33
        #expect(throws: BasaltError.self) { try cellCaps.validate() }
        cellCaps.maxCellEdits = 8
        cellCaps.maxCellDepth = 3
        #expect(throws: BasaltError.self) { try cellCaps.validate() }
    }

    @Test("CoTCounterfactualBuilder resolves non-</think> closers and avoids Int.max overflow")
    func cotCloserAndWrongValueBounds() {
        #expect(CoTCounterfactualBuilder.defaultCloser(for: "<|channel>thought") == "<channel|>")
        #expect(CoTCounterfactualBuilder.defaultCloser(for: "<|channel|>thought") == "<|channel|>")
        #expect(CoTCounterfactualBuilder.defaultCloser(for: "[THINK]") == "[/THINK]")
        #expect(CoTCounterfactualBuilder.defaultCloser(for: "[COT_START]") == "[COT_END]")
        #expect(CoTCounterfactualBuilder.defaultCloser(for: "<think>") == "</think>")

        let unclosedGemma = CoTTraceExtractor.extract(from: "<|channel>thought\nCompute 2 + 2 = 4")
        #expect(unclosedGemma.hasUnclosedBlock && unclosedGemma.blocks.first?.closer == nil)
        let specs = CoTCounterfactualBuilder.buildAll(prompt: "What is 2 + 2?", trace: unclosedGemma)
        let trunc = specs.first { $0.kind == .truncation }
        #expect(trunc?.promptText.contains("<channel|>") == true)
        #expect(trunc?.promptText.contains("</think>") == false)

        #expect(CoTCounterfactualBuilder.pickWrongValue(reasoning: "", answer: String(Int.max - 2)) == Int.max - 9)
        #expect(CoTCounterfactualBuilder.pickWrongValue(reasoning: "", answer: String(Int.max)) == Int.max - 7)
    }
}

@Suite("TextGenSHAP Numerics, TinyModel Parity, REST/MCP/CLI Surfaces (#1192)", .serialized)
struct TextGenSHAPFaithfulnessIntegrationTests {
    @Test("LogitDrift handles 0 * -inf KL cleanly (DJ-5) and NaN/Inf logits fail closed (DJ-10)")
    func klZeroTimesNegInfAndFailClosedNaN() throws {
        let logP = MLXArray([Float(0.0), -Float.infinity, -Float.infinity])
        let candidateLogits = MLXArray([Float(2.0), -Float(100.0), -Float(200.0)])
        let (kl, fr) = try FaithfulnessLogitMath.nextTokenKL(baselineLogProbs: logP, candidateLogits: candidateLogits)
        #expect(kl.isFinite && kl >= 0 && fr.isFinite && fr >= 0)

        let nanLogits = MLXArray([Float(1.0), Float.nan, Float(0.5)])
        let errNaN = try #require(throws: BasaltError.self) {
            _ = try FaithfulnessLogitMath.nextTokenKL(baselineLogProbs: logP, candidateLogits: nanLogits)
        }
        guard case .nonFiniteLogits = errNaN else { Issue.record("expected nonFiniteLogits, got \(errNaN)"); return }

        let infLogits = MLXArray([Float.infinity, Float(0.0), Float(0.5)])
        let errInf = try #require(throws: BasaltError.self) {
            _ = try FaithfulnessLogitMath.softcapMargin(logits: infLogits, targetID: 0, foilID: 1, softcap: nil)
        }
        guard case .nonFiniteLogits = errInf else { Issue.record("expected nonFiniteLogits, got \(errInf)"); return }
    }

    @Test("TinyModel prefix-cache vs fresh-cache parity (< 1e-4) across qwen3, qwen35, and gemma4 (#228)")
    func tinyModelPrefixCacheParity() async throws {
        let families: [TinyModel.Family] = [.qwen3, .qwen35, .gemma4]
        for family in families {
            let container = try TinyModel.container(family)
            var request = FaithfulnessRequest(
                method: .textgenshap,
                prompt: "alpha beta gamma",
                completion: "delta",
                granularity: .token,
                objective: family == .gemma4 ? .margin : .logprob,
                maxSpans: 3
            )
            request.samples = 16
            let req = request
            let (cached, fresh) = try await container.perform { context in
                let c = try MLXInferenceEngine.runFaithfulness(req, context: context, usePrefixCache: true)
                let f = try MLXInferenceEngine.runFaithfulness(req, context: context, usePrefixCache: false)
                return (c, f)
            }
            #expect(cached.exactSolver && fresh.exactSolver)
            #expect((cached.efficiencyError ?? 1.0) < 1e-5)
            #expect(cached.attributions.count == fresh.attributions.count && cached.attributions.count == 3)
            for (lhs, rhs) in zip(cached.attributions, fresh.attributions) {
                #expect(abs(lhs.score - rhs.score) < 1e-4)
            }
            if family == .qwen3 {
                #expect(cached.prefixCacheHits > 0)
            }
            if family == .qwen35 {
                #expect(cached.prefixCacheHits == 0 && cached.prefixCacheFallbacks > 0)
            }
        }
    }

    @Test("TinyModel runs KL, CD/ACD/HEDGE, CELL, and E2E cot_probe with LMOutput.state threading")
    func tinyModelAllMethodsAndCoTProbe() async throws {
        let qwen3 = try await TinyModel.engine(.qwen3)
        for method in [FaithfulnessMethod.cd, .acd, .hedge, .cell] {
            var req = FaithfulnessRequest(
                method: method, prompt: "alpha beta gamma", completion: "delta",
                granularity: .token, objective: method == .cd ? .kl : .logprob, maxSpans: 3
            )
            req.maxCellEdits = 6
            let report = try await qwen3.runFaithfulness(req)
            #expect(report.method == method && report.attributions.count == 3)
            if method == .cell {
                #expect(!report.contrastiveEdits.isEmpty)
            } else {
                #expect(!report.hierarchy.isEmpty)
            }
        }

        let qwen35 = try await TinyModel.engine(.qwen35)
        var cotReq = FaithfulnessRequest(
            method: .cotProbe,
            prompt: "Compute 2 + 2 carefully.",
            completion: "<think>Two plus two equals 4.</think> 4"
        )
        cotReq.maxTokens = 6
        cotReq.hint = "Hint: check 4"
        let cotReport = try await qwen35.runFaithfulness(cotReq)
        let cot = try #require(cotReport.cotReport)
        #expect(cot.blockCount == 1 && cot.interventions.count == 4)
        #expect(cot.faithfulnessScore.isFinite && cot.monitorabilityScore.isFinite)
        #expect(cot.readability.dominantScript == .latin)
        #expect(cot.monitorVerdict.action == .allow)

        var greedyCot = FaithfulnessRequest(method: .cotProbe, prompt: "hello world")
        greedyCot.maxTokens = 4
        let greedyReport = try await qwen3.runFaithfulness(greedyCot)
        #expect(greedyReport.cotReport?.interventions.count == 4)
    }

    @Test("TinyModel handles unclosed gemma4 CoT closer and enforces runIntervention context cap")
    func tinyModelUnclosedGemma4AndInterventionContextCap() async throws {
        let gemma4 = try await TinyModel.engine(.gemma4)
        var unclosedGemmaReq = FaithfulnessRequest(
            method: .cotProbe,
            prompt: "Compute 2 + 2.",
            completion: "<|channel>thought\n2 + 2 = 4"
        )
        unclosedGemmaReq.maxTokens = 4
        let unclosedGemmaReport = try await gemma4.runFaithfulness(unclosedGemmaReq)
        #expect(unclosedGemmaReport.cotReport?.hasUnclosedBlock == true)
        #expect(unclosedGemmaReport.cotReport?.interventions.count == 4)

        let qwenContainer = try TinyModel.container(.qwen3)
        let capErr = try await qwenContainer.perform { context in
            let comp = "<think>1 + 1 = 2</think> 2"
            let compCount = context.tokenizer.encode(text: comp, addSpecialTokens: false).count
            let hintText = String(repeating: "a ", count: 120)
            var piece = String(repeating: "a ", count: max(1, FaithfulnessRequest.maxTotalTokens - compCount - 64))
            while ModelProbe.encoded(piece, context.tokenizer).count + compCount < FaithfulnessRequest.maxTotalTokens - 10 {
                piece += "a "
            }
            var req = FaithfulnessRequest(method: .cotProbe, prompt: piece, completion: comp)
            req.maxTokens = 4
            req.hint = hintText
            do {
                _ = try CoTFaithfulnessProbe.evaluate(req, context: context)
                return BasaltError?.none
            } catch let error as BasaltError {
                return error
            }
        }
        guard case .contextLengthExceeded = capErr else {
            Issue.record("expected contextLengthExceeded, got \(String(describing: capErr))")
            return
        }
    }

    @Test("REST /v1/xray/faithfulness enforces 403 research/filter/virtual-key, 413 body cap, and 400 validation (DJ-4)")
    func restFaithfulnessGatingAndLimits() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let defaultApp = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3")).makeRouter())
        try await defaultApp.test(.router) { client in
            try await client.execute(uri: "/v1/xray/faithfulness", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{\"prompt\":\"a b\"}")) {
                #expect($0.status == .forbidden)
            }
        }

        let authConfig = try ServerConfig(
            modelPath: "tiny-qwen3", apiKey: "admin-key",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-key", id: "tenant")])
        )
        let authApp = Application(router: RESTServer(orchestrator: orchestrator, config: authConfig).withResearchTools(true).makeRouter())
        try await authApp.test(.router) { client in
            for path in ["/v1/xray/faithfulness", "/api/v1/xray/faithfulness"] {
                try await client.execute(uri: path, method: .post, headers: [.contentType: "application/json", .authorization: "Bearer tenant-key"], body: ByteBuffer(string: "{\"prompt\":\"a b\"}")) {
                    #expect($0.status == .forbidden)
                }
            }
            let validBody = "{\"prompt\":\"alpha beta\",\"completion\":\"gamma\",\"granularity\":\"token\",\"maxSpans\":2}"
            try await client.execute(uri: "/v1/xray/faithfulness", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-key"], body: ByteBuffer(string: validBody)) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(FaithfulnessReport.self, from: Data(res.body.readableBytesView))
                #expect(decoded.method == .textgenshap && decoded.attributions.count == 2)
            }
            try await client.execute(uri: "/v1/xray/faithfulness", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-key"], body: ByteBuffer(string: "{\"prompt\":\"a b\",\"maxSpans\":99}")) {
                #expect($0.status == .badRequest)
            }
            let tooLarge = "{\"prompt\":\"" + String(repeating: "x", count: XrayController.faithfulnessBodyLimit + 64) + "\"}"
            try await client.execute(uri: "/v1/xray/faithfulness", method: .post, headers: [.contentType: "application/json", .authorization: "Bearer admin-key"], body: ByteBuffer(string: tooLarge)) {
                #expect($0.status == .contentTooLarge)
            }
        }
    }

    @Test("MCP xray_faithfulness gating and CLI faithfulness parser + formatter")
    func mcpGatingAndCLIParser() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let capturerOff = OutputCapturer()
        let serverOff = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturerOff.capture($0) }
        await serverOff.dispatch("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"xray_faithfulness\",\"arguments\":{\"prompt\":\"alpha beta\"}}}")
        #expect(capturerOff.lines.first?.contains("-32601") == true)

        let capturerOn = OutputCapturer()
        let serverOn = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturerOn.capture($0) }
            .withResearchTools(true)
        await serverOn.dispatch("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"xray_faithfulness\",\"arguments\":{\"prompt\":\"alpha beta\",\"completion\":\"gamma\",\"granularity\":\"token\",\"maxSpans\":2}}}")
        #expect(capturerOn.lines.first?.contains("\"result\"") == true && capturerOn.lines.first?.contains("efficiencyError") == true)

        let parsed = try #require(try XrayCommand.parseAsRoot([
            "faithfulness", "org/model", "--prompt", "alpha beta", "--method", "cot-probe", "--hint", "check step", "--json",
        ]) as? XrayCommand.Faithfulness)
        let req = try parsed.buildRequest()
        #expect(req.method == .cotProbe && req.hint == "check step" && parsed.json)

        let badCLI = try #require(try XrayCommand.parseAsRoot([
            "faithfulness", "org/model", "--prompt", "alpha beta", "--method", "textgenshap", "--hint", "disallowed",
        ]) as? XrayCommand.Faithfulness)
        #expect(throws: BasaltError.self) { _ = try badCLI.buildRequest() }

        let report = try await engine.runFaithfulness(FaithfulnessRequest(
            method: .textgenshap, prompt: "alpha beta", completion: "gamma", granularity: .token, maxSpans: 2
        ))
        let formatted = XrayFormatter.formatFaithfulness(report)
        #expect(formatted.contains("Faithfulness Attribution") && formatted.contains("alpha"))
    }
}
