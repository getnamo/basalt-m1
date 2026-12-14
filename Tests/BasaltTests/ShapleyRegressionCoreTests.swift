import BasaltCore
import Foundation
import Testing

@Suite("ShapleyRegressionCore exact, paired KernelSHAP, OddSHAP, Faith-SHAP2, and RewardSHAPCore validation (#1179)")
struct ShapleyRegressionCoreTests {
    private static func maskValues(featureCount d: Int, game: (UInt64) -> Double) -> [UInt64: Double] {
        var map: [UInt64: Double] = [:]
        for raw in 0 ..< (1 << d) {
            let mask = UInt64(raw)
            map[mask] = game(mask)
        }
        return map
    }

    @Test("Exact 2^d, exhaustive paired KernelSHAP, and exhaustive OddSHAP match within 1e-5 and satisfy Shapley axioms")
    func exactParityAndAxioms() throws {
        let d = 5
        let gameU: (UInt64) -> Double = { mask in
            let x0 = (mask & 1) != 0 ? 1.0 : 0.0
            let x1 = (mask & 2) != 0 ? 1.0 : 0.0
            let x2 = (mask & 4) != 0 ? 1.0 : 0.0
            let x3 = (mask & 8) != 0 ? 1.0 : 0.0
            return 0.5 + 1.2 * x0 - 0.8 * x1 + 0.6 * x2 + 0.6 * x3 + 1.5 * x0 * x1 - 0.9 * x2 * x3 + 0.4 * x0 * x2 * x3
        }
        let valuesU = Self.maskValues(featureCount: d, game: gameU)

        let exactPlan = try ShapleyRegressionCore.buildPlan(featureCount: d, estimator: .exact, samples: 64, seed: 7)
        let exactSol = try ShapleyRegressionCore.solve(plan: exactPlan, valuesByMask: valuesU)

        let pairedPlan = try ShapleyRegressionCore.buildPlan(featureCount: d, estimator: .pairedKernel, samples: 64, seed: 7)
        let pairedSol = try ShapleyRegressionCore.solve(plan: pairedPlan, valuesByMask: valuesU)

        let oddPlan = try ShapleyRegressionCore.buildPlan(featureCount: d, estimator: .oddSHAP, samples: 64, seed: 7)
        let oddSol = try ShapleyRegressionCore.solve(plan: oddPlan, valuesByMask: valuesU)

        #expect(exactSol.efficiencyError < 1e-12)
        #expect(pairedSol.efficiencyError < 1e-12)
        #expect(oddSol.efficiencyError < 1e-12)
        #expect(abs(exactSol.mainEffects[4]) < 1e-12)
        #expect(abs(exactSol.mainEffects[2] - exactSol.mainEffects[3]) < 1e-12)
        for i in 0 ..< d {
            #expect(abs(exactSol.mainEffects[i] - pairedSol.mainEffects[i]) < 1e-5)
            #expect(abs(exactSol.mainEffects[i] - oddSol.mainEffects[i]) < 1e-5)
        }

        let gameW: (UInt64) -> Double = { mask in
            let x0 = (mask & 1) != 0 ? 1.0 : 0.0
            let x1 = (mask & 2) != 0 ? 1.0 : 0.0
            let x4 = (mask & 16) != 0 ? 1.0 : 0.0
            return -0.3 + 0.5 * x0 + 2.0 * x4 - 0.7 * x1 * x4
        }
        let valuesW = Self.maskValues(featureCount: d, game: gameW)
        let valuesLin = Dictionary(uniqueKeysWithValues: valuesU.map { ($0.key, 2.5 * $0.value - 1.5 * (valuesW[$0.key] ?? 0)) })
        let solW = try ShapleyRegressionCore.solve(plan: exactPlan, valuesByMask: valuesW)
        let solLin = try ShapleyRegressionCore.solve(plan: exactPlan, valuesByMask: valuesLin)
        for i in 0 ..< d {
            let expected = 2.5 * exactSol.mainEffects[i] - 1.5 * solW.mainEffects[i]
            #expect(abs(solLin.mainEffects[i] - expected) < 1e-10)
        }
    }

    @Test("2nd-order Faith-SHAP recovers exact quadratic main effects, pairwise interactions, and generalized efficiency")
    func faithSHAPSecondOrderRecovery() throws {
        let d = 4
        let game: (UInt64) -> Double = { mask in
            let b = (0 ..< d).map { (mask & (UInt64(1) << UInt64($0))) != 0 ? 1.0 : 0.0 }
            return -0.25 + 1.1 * b[0] - 0.7 * b[1] + 0.4 * b[2] + 0.9 * b[3]
                + 2.2 * b[0] * b[1] - 1.3 * b[1] * b[3] + 0.65 * b[0] * b[2]
        }
        let values = Self.maskValues(featureCount: d, game: game)
        let plan = try ShapleyRegressionCore.buildPlan(featureCount: d, estimator: .faithSHAP, samples: 64, seed: 11)
        let sol = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: values)

        #expect(sol.efficiencyError < 1e-11)
        #expect(abs(sol.rSquared - 1.0) < 1e-11)
        let expectedMain = [1.1, -0.7, 0.4, 0.9]
        for i in 0 ..< d {
            #expect(abs(sol.mainEffects[i] - expectedMain[i]) < 1e-10)
        }
        let pairMap = Dictionary(uniqueKeysWithValues: sol.pairwiseInteractions.map { ("\($0.first)-\($0.second)", $0.value) })
        #expect(abs((pairMap["0-1"] ?? 99) - 2.2) < 1e-10)
        #expect(abs((pairMap["1-3"] ?? 99) - (-1.3)) < 1e-10)
        #expect(abs((pairMap["0-2"] ?? 99) - 0.65) < 1e-10)
        #expect(abs(pairMap["2-3"] ?? 99) < 1e-10)
        #expect(sol.pairwiseInteractions.first?.first == 0 && sol.pairwiseInteractions.first?.second == 1)
    }

    @Test("OddSHAP is strictly invariant to arbitrary even game perturbations under both exhaustive and stochastic plans")
    func oddSHAPEvenGameInvariance() throws {
        let d = 12
        let baseGame: (UInt64) -> Double = { mask in
            var acc = 0.2
            for i in 0 ..< d where (mask & (UInt64(1) << UInt64(i))) != 0 {
                acc += Double(i + 1) * (i % 2 == 0 ? 0.3 : -0.2)
            }
            if (mask & 3) == 3 { acc += 0.9 }
            if (mask & 28) == 28 { acc -= 0.7 }
            return acc
        }
        let evenPerturbation: (UInt64) -> Double = { mask in
            let centered = Double(mask.nonzeroBitCount) - Double(d) / 2.0
            let parityBonus = (mask.nonzeroBitCount % 2 == 0) ? 3.5 : -3.5
            return 12.0 * centered * centered + parityBonus
        }

        let plan = try ShapleyRegressionCore.buildPlan(featureCount: d, estimator: .oddSHAP, samples: 64, seed: 99)
        #expect(!plan.isExhaustive)
        var baseMap: [UInt64: Double] = [:]
        var perturbedMap: [UInt64: Double] = [:]
        for coalition in plan.uniqueCoalitions {
            let v = baseGame(coalition.mask)
            baseMap[coalition.mask] = v
            perturbedMap[coalition.mask] = v + evenPerturbation(coalition.mask)
        }
        let baseSol = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: baseMap)
        let perturbedSol = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: perturbedMap)
        #expect(baseSol.efficiencyError < 1e-11)
        #expect(perturbedSol.efficiencyError < 1e-11)
        for i in 0 ..< d {
            #expect(abs(baseSol.mainEffects[i] - perturbedSol.mainEffects[i]) < 1e-10)
        }
    }

    @Test("Explicit d=1 path, fail-closed NaN/Inf rejection, and strict weak total-order ranking (DJ-5/DJ-10/DJ-15)")
    func singleFeatureAndFailClosedAndRanking() throws {
        for mode in ShapleyEstimatorMode.allCases {
            let plan = try ShapleyRegressionCore.buildPlan(featureCount: 1, estimator: mode, samples: 8, seed: 1)
            let sol = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: [0: 0.25, 1: 1.75])
            #expect(sol.mainEffects == [1.5])
            #expect(sol.efficiencyError == 0)
            #expect(sol.rSquared == 1)
            #expect(sol.topFeatureOrder == [0])
        }

        let plan = try ShapleyRegressionCore.buildPlan(featureCount: 2, estimator: .exact, samples: 4, seed: 1)
        #expect(throws: BasaltError.self) {
            _ = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: [0: .nan, 1: 1, 2: 2, 3: 3])
        }
        #expect(throws: BasaltError.self) {
            _ = try ShapleyRegressionCore.solve(plan: plan, valuesByMask: [0: 0, 1: .infinity, 2: 2, 3: 3])
        }

        let ranked = ShapleyRegressionCore.rankFeatures([-2.0, 2.0, 2.0, -2.0, 0.5])
        #expect(ranked == [1, 2, 0, 3, 4])

        let pairs = ShapleyRegressionCore.rankInteractions([
            ShapleyPairwiseInteraction(first: 1, second: 2, value: -1.0),
            ShapleyPairwiseInteraction(first: 0, second: 3, value: 1.0),
            ShapleyPairwiseInteraction(first: 0, second: 1, value: 1.0),
        ])
        #expect(pairs.map { "\($0.first)-\($0.second)" } == ["0-1", "0-3", "1-2"])
    }
}

@Suite("RewardSHAPRequest validation and Unicode-safe DialogueSegmenter (#1179)")
struct ShapleyRegressionCoreDialogueTests {
    @Test("RewardSHAPRequest enforces byte, sequence, sample, feature, conflict, and compute budget caps")
    func requestValidationMatrix() throws {
        let valid = RewardSHAPRequest(prompt: "User: hi", response: "Hello there.")
        try valid.validate()

        var oversizedPrompt = valid
        oversizedPrompt.prompt = String(repeating: "a", count: RewardSHAPRequest.maxPromptBytes + 1)
        #expect(throws: BasaltError.self) { try oversizedPrompt.validate() }

        var oversizedResponse = valid
        oversizedResponse.response = String(repeating: "b", count: RewardSHAPRequest.maxResponseBytes + 1)
        #expect(throws: BasaltError.self) { try oversizedResponse.validate() }

        var badSeq = valid
        badSeq.maxSeqLen = 15
        #expect(throws: BasaltError.self) { try badSeq.validate() }
        badSeq.maxSeqLen = 4097
        #expect(throws: BasaltError.self) { try badSeq.validate() }

        var oddSamples = valid
        oddSamples.estimator = .pairedKernel
        oddSamples.samples = 15
        #expect(throws: BasaltError.self) { try oddSamples.validate() }
        oddSamples.estimator = .oddSHAP
        #expect(throws: BasaltError.self) { try oddSamples.validate() }
        oddSamples.estimator = .faithSHAP
        try oddSamples.validate()

        var badHead = valid
        badHead.source = .implicitDPO
        badHead.headPath = "/tmp/head"
        #expect(throws: BasaltError.self) { try badHead.validate() }

        badHead.source = .rewardHead
        badHead.headPath = nil
        #expect(throws: BasaltError.self) { try badHead.validate() }

        var badSpans = valid
        badSpans.granularity = .sentence
        badSpans.spans = ["hi"]
        #expect(throws: BasaltError.self) { try badSpans.validate() }

        var exactReq = valid
        exactReq.estimator = .exact
        try exactReq.validateFeatureCount(10)
        #expect(throws: BasaltError.self) { try exactReq.validateFeatureCount(11) }

        var faithReq = valid
        faithReq.estimator = .faithSHAP
        try faithReq.validateFeatureCount(16)
        #expect(throws: BasaltError.self) { try faithReq.validateFeatureCount(17) }

        try valid.validateComputeBudget(plannedEvaluations: 256, tokenSeqLen: 1024)
        #expect(throws: BasaltError.self) {
            try valid.validateComputeBudget(plannedEvaluations: 257, tokenSeqLen: 1024)
        }
        #expect(throws: BasaltError.self) {
            try valid.validateComputeBudget(plannedEvaluations: Int.max, tokenSeqLen: 2)
        }
    }

    @Test("DialogueSegmenter is Unicode-safe with Turkish İ, German ß, CJK, and emoji (DJ-8)")
    func unicodeSafeDialogueSegmentation() throws {
        let prompt = "İSTANBUL: Merhaba!\nUSER: Explain Straße and 你好。\nASSISTANT: Sure 🚀👨‍👩‍👧‍👦."
        let response = "Here is café\u{0301} info! 世界很好。"

        let turns = try DialogueSegmenter.segment(prompt: prompt, response: response, granularity: .turn)
        #expect(turns.count == 4)
        #expect(turns[0].text.contains("İSTANBUL"))
        #expect(turns[1].role == "user" && turns[1].text.contains("Straße"))
        #expect(turns[2].role == "assistant" && turns[2].text.contains("👨‍👩‍👧‍👦"))
        #expect(turns[3].section == .response && turns[3].text.contains("世界很好"))

        let sentences = try DialogueSegmenter.segment(prompt: prompt, response: response, granularity: .sentence)
        #expect(sentences.count >= 5)
        #expect(sentences.contains { $0.text.contains("你好。") })
        #expect(sentences.contains { $0.text.contains("世界很好。") })

        let custom = try DialogueSegmenter.segmentWithContext(
            prompt: "İnfo about Straße.",
            response: "Answer: 🚀 works well.",
            granularity: .span,
            customSpans: ["Straße", "🚀"]
        )
        #expect(custom.segments.count == 2)
        #expect(custom.segments[0].text == "Straße" && custom.segments[0].section == .prompt)
        #expect(custom.segments[1].text == "🚀" && custom.segments[1].section == .response)
        #expect(custom.pieces.filter { $0.section == .prompt }.map(\.text).joined() == "İnfo about Straße.")
        #expect(custom.pieces.filter { $0.section == .response }.map(\.text).joined() == "Answer: 🚀 works well.")

        #expect(throws: BasaltError.self) {
            _ = try DialogueSegmenter.segmentWithContext(
                prompt: "Hello", response: "World", granularity: .span, customSpans: ["missing"]
            )
        }
    }
}
