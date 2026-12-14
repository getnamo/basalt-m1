import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltDKECore
@testable import BasaltInference

private struct BOSRequiredTokenizer: MLXLMCommon.Tokenizer {
    let bosID: Int

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map { Int($0) + 10 }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            if id == bosID { return nil }
            let raw = id - 10
            guard (0 ... 255).contains(raw) else { return nil }
            return UInt8(raw)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        token == "<bos>" ? bosID : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        if id == bosID { return "<bos>" }
        let raw = id - 10
        guard (0 ... 255).contains(raw) else { return nil }
        return String(bytes: [UInt8(raw)], encoding: .utf8)
    }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
    }
}

private final class CountingPartialRunner: PartialForwardCapable {
    let inner: PartialForwardRunner
    private(set) var callCount: Int = 0
    private(set) var lastBatchSize: Int = 0
    private(set) var lastFirstTokens: [Int32] = []

    init(model: any LanguageModel) {
        self.inner = PartialForwardRunner(model: model)
    }

    func partialForwardHiddenStates(tokens: MLXArray, throughLayer maxLayerIndex: Int) throws -> [Int: MLXArray] {
        callCount += 1
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        lastBatchSize = batch.dim(0)
        eval(batch)
        lastFirstTokens = (0 ..< batch.dim(0)).map { batch[$0, 0].item(Int32.self) }
        return try inner.partialForwardHiddenStates(tokens: batch, throughLayer: maxLayerIndex)
    }
}

@Suite("DKE BOS Perplexity, Paraphrase Generalization & Latency Regressions (#1033)", .serialized)
struct DKELocalityAndCalibrationRegressionTests {
    @Test("encodeWithBOS prepends bosToken ID when absent, avoids duplicate BOS, and skips when bosToken is nil")
    func encodeWithBOSBehavior() {
        let bosTok = BOSRequiredTokenizer(bosID: 2)
        let encoded = WhiteningCalibrator.encodeWithBOS("Hello", tokenizer: bosTok)
        #expect(encoded.first == 2)
        #expect(encoded.count == 6)

        let rawTok = ByteTokenizer()
        let rawEncoded = WhiteningCalibrator.encodeWithBOS("Hello", tokenizer: rawTok)
        #expect(rawEncoded.count == 5)

        let docs = WhiteningCalibrator.tokenizeDocuments(["Hi", "Bye"], tokenizer: bosTok, maxTokens: 16)
        #expect(docs.first == 2)
        #expect(docs.filter { $0 == 2 }.count == 2)
    }

    @Test("scoreFP16BankFast matches EVTThresholdEngine.scoreFP16Vectors across multi-chunk FP16 banks")
    func fastFP16ScoringMatchesReference() {
        let dim = 64
        let count = 5_000
        var rng = SplitMix64(seed: 0x1033_BEEF)
        let keyBits: [UInt16] = (0 ..< dim).map { _ in
            Float16(Float.random(in: -0.5 ... 0.5, using: &rng)).bitPattern
        }
        let bankBits: [UInt16] = (0 ..< count * dim).map { _ in
            Float16(Float.random(in: -0.5 ... 0.5, using: &rng)).bitPattern
        }
        let fast = WhiteningCalibrator.scoreFP16BankFast(keyBits: keyBits, bankBits: bankBits, dimension: dim, count: count)
        let ref = EVTThresholdEngine.scoreFP16Vectors(keyBits: keyBits, bankBits: bankBits, dimension: dim, count: count)
        #expect(fast.count == ref.count)
        var maxDiff: Float = 0
        for idx in 0 ..< count {
            maxDiff = max(maxDiff, abs(fast[idx] - ref[idx]))
        }
        #expect(maxDiff < 1e-4)
    }

    @Test("Batched right-padded partial forward matches sequential capture across qwen3, qwen35, gemma4, and flint")
    func batchedRightPaddedPartialForwardParity() throws {
        let families: [TinyModel.Family] = [.qwen3, .qwen35, .gemma4, .flint]
        let sequences = [
            [2, 20, 21, 22],
            [2, 30, 31, 32, 33, 34, 35],
            [2, 40, 41],
        ]
        for family in families {
            let model = try TinyModel.make(family)
            let runner = PartialForwardRunner(model: model)
            let layer = 1
            let maxLen = sequences.map(\.count).max() ?? 0
            var flat = [Int32](repeating: 2, count: sequences.count * maxLen)
            for (r, seq) in sequences.enumerated() {
                for (c, tok) in seq.enumerated() { flat[r * maxLen + c] = Int32(tok) }
            }
            let batchHidden = try runner.partialForwardHiddenStates(
                tokens: MLXArray(flat, [sequences.count, maxLen]), throughLayer: layer
            )[layer]
            let tensor = try #require(batchHidden)
            eval(tensor)

            for (r, seq) in sequences.enumerated() {
                let single = try PartialForwardRunner.captureLastTokenResidual(runner: runner, tokens: seq, layer: layer)
                let batchedRow = tensor[r, seq.count - 1, 0...].asType(.float32)
                eval(batchedRow)
                let batched = batchedRow.asArray(Float.self)
                #expect(single.count == batched.count)
                let maxDiff = zip(single, batched).map { abs($0 - $1) }.max() ?? 0
                #expect(maxDiff < 1e-4)
            }
        }
    }

    @Test("DKERuleCompiler.appendRule on new overlay compiles once via batched BOS partial forward without double compilation")
    func appendRuleSinglePassAndBOS() throws {
        let model = try TinyModel.make(.qwen3)
        let tokenizer = BOSRequiredTokenizer(bosID: 2)
        let tokens = (0 ..< 128).map { Int32(($0 % 200) + 10) }
        let batches = WhiteningCalibrator.packTokenBatches(tokens, batchTokens: 32)
        let (calib, _) = try WhiteningCalibrator.calibrate(
            model: model,
            tokenizer: tokenizer,
            tokenBatches: batches,
            config: WhiteningCalibrationConfig(layer: 2, projectedDim: 16, minTokens: 64, negBankSize: 64, batchTokens: 32))
        let calibSHA = try DKERuleCompiler.sha256Hex(of: calib)
        let compiler = DKERuleCompiler(
            calibration: calib,
            calibSHA256: calibSHA,
            modelFP: calib.metadata.modelFP,
            tokSHA256: calib.metadata.tokSHA256)
        let spy = CountingPartialRunner(model: model)
        let rule = FactEditRule(
            subjectAliases: ["Eiffel Tower", "Tour Eiffel"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: ["The iron lattice Eiffel Tower height is"],
            target: FactRuleTarget(text: "Lyon", boundaryPolicy: .autoSpace))

        let (artifact, _) = try compiler.appendRule(rule, to: nil, runner: spy, tokenizer: tokenizer)
        #expect(spy.callCount == 1)
        #expect(spy.lastBatchSize >= 3)
        #expect(spy.lastFirstTokens.allSatisfy { $0 == 2 })
        #expect(artifact.rules.count == 1)
        #expect(artifact.cacheHit(
            modelFP: compiler.modelFP,
            tokSHA256: compiler.tokSHA256,
            calibSHA256: calibSHA,
            layer: calib.layer,
            projectedDim: calib.projectedDim))
    }

    @Test("Paraphrase templates, discriminative hard-negative orthogonalization, and bounded-sphere threshold prevent 0.992 lock-in")
    func paraphraseTemplatesDiscriminativeKeyAndBoundedThreshold() throws {
        let rule = FactEditRule(
            subjectAliases: ["Atlantia", "Республика Атлантия"],
            calibrationPrompts: ["The capital of Atlantia is"],
            hardNegativePrompts: ["The currency of Atlantia is"],
            target: FactRuleTarget(text: "New Atlantis"))
        let templates = DKERuleCompiler.expandedSyntheticTemplates(for: rule)
        #expect(templates.contains("The capital of Республика Атлантия is"))
        #expect(templates.contains("Atlantia's capital is"))
        #expect(templates.contains("Atlantia's seat of government is"))
        #expect(templates.contains("What is the capital of Atlantia?"))
        #expect(templates.contains("В Республике Атлантия главным городом является"))

        let dim = 8
        let explicit = [normalize([0.7, 0.7, 0.1, 0, 0, 0, 0, 0])]
        let paraphrase = normalize([0.7, 0.55, -0.1, 0.2, 0, 0, 0, 0])
        let hardNeg = normalize([0.7, -0.1, 0.65, 0, 0, 0, 0, 0])
        let discKey = try DKERuleCompiler.buildDiscriminativeKey(
            explicit: explicit,
            templates: [paraphrase],
            hardNegatives: [hardNeg],
            dimension: dim)
        let rawHardDot = dot(explicit[0], hardNeg)
        let discHardDot = dot(discKey, hardNeg)
        let discParaDot = dot(discKey, paraphrase)
        let discExpDot = dot(discKey, explicit[0])
        #expect(discHardDot < rawHardDot - 0.15)
        #expect(discExpDot >= 0.72)
        #expect(discParaDot > discHardDot + 0.25)

        let explodedEvt = DKEThresholdEstimate(
            threshold: 1.42,
            evtQuantileUCL: 1.42,
            evtPointEstimate: 1.05,
            hardNegativeMax: discHardDot,
            exceedanceThresholdU: 0.25,
            xi: 0.35,
            sigma: 0.08,
            usedFallback: false)
        let tau = DKERuleCompiler.calibratedThreshold(
            estimate: explodedEvt,
            empiricalBackgroundMax: 0.38,
            explicitVecs: explicit,
            unitKey: discKey,
            config: DKEThresholdConfig())
        #expect(tau < 0.50)
        #expect(Double(tau) >= 0.38 + 0.05 - 1e-5)
        #expect(Double(tau) >= discHardDot + 0.02 - 1e-5)
        #expect(discParaDot > Double(tau))
    }

    private func normalize(_ values: [Float]) -> [Float] {
        let norm = values.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        return values.map { Float(Double($0) / norm) }
    }

    private func dot(_ lhs: [Float], _ rhs: [Float]) -> Double {
        zip(lhs, rhs).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
    }
}
