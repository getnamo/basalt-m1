import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Hy-MT3 Popovic 2017 chrF++ evaluator math, CJK/Latin/Cyrillic tokenization, directional reports, and finite guards (#920)")
struct HyMT3ChrFPPEvaluatorTests {
    private static func referenceNGramPR(_ hyp: [String], _ ref: [String], n: Int) -> (matched: Int, hypTotal: Int, refTotal: Int) {
        guard hyp.count >= n, ref.count >= n else {
            return (0, max(0, hyp.count - n + 1), max(0, ref.count - n + 1))
        }
        var hc: [[String]: Int] = [:]
        var rc: [[String]: Int] = [:]
        for i in 0 ... (hyp.count - n) { hc[Array(hyp[i ..< (i + n)]), default: 0] += 1 }
        for i in 0 ... (ref.count - n) { rc[Array(ref[i ..< (i + n)]), default: 0] += 1 }
        var m = 0
        for (g, c) in hc { m += min(c, rc[g] ?? 0) }
        return (m, hyp.count - n + 1, ref.count - n + 1)
    }

    private static func referenceSegmentScore(
        hypChars: [String],
        refChars: [String],
        hypWords: [String],
        refWords: [String],
        beta: Double = 2.0
    ) -> Double {
        var orders: [(Int, Int, Int)] = []
        for n in 1 ... 6 { orders.append(referenceNGramPR(hypChars, refChars, n: n)) }
        for n in 1 ... 2 { orders.append(referenceNGramPR(hypWords, refWords, n: n)) }
        var pSum = 0.0
        var rSum = 0.0
        var eff = 0
        for (m, ht, rt) in orders where ht > 0 || rt > 0 {
            pSum += ht > 0 ? Double(m) / Double(ht) : 0.0
            rSum += rt > 0 ? Double(m) / Double(rt) : 0.0
            eff += 1
        }
        guard eff > 0 else { return 0.0 }
        let avgP = pSum / Double(eff)
        let avgR = rSum / Double(eff)
        let b2 = beta * beta
        return avgP + avgR > 0 ? 100.0 * (1.0 + b2) * avgP * avgR / (b2 * avgP + avgR) : 0.0
    }

    @Test("Identical strings score 100.0, disjoint or empty strings score 0.0, and character n-grams ignore whitespace")
    func identicalDisjointEmptyAndWhitespace() throws {
        let eval = ChrFPPEvaluator.popovic2017
        let samples = [
            "The weather is clear and cold this morning.",
            "Сегодня утром погода ясная и холодная.",
            "今天天气很好。",
            "Hi",
        ]
        for text in samples {
            let score = try eval.chrfPP(hypothesis: text, reference: text)
            #expect(abs(score - 100.0) < 1e-9)
        }
        #expect(try eval.chrfPP(hypothesis: "abc def", reference: "xyz uvw") == 0.0)
        #expect(try eval.chrfPP(hypothesis: "", reference: "hello") == 0.0)
        #expect(try eval.chrfPP(hypothesis: "hello", reference: "") == 0.0)
        #expect(try eval.chrfPP(hypothesis: "", reference: "") == 0.0)

        let charOnly = try ChrFPPEvaluator(charOrder: 6, wordOrder: 0, beta: 2.0)
        #expect(abs(try charOnly.chrfPP(hypothesis: "ab cd ef", reference: "abcdef") - 100.0) < 1e-9)
    }

    @Test("CJK-aware word tokenization segments Han and Kana characters individually while preserving Latin and Cyrillic words")
    func cjkAndMultilingualTokenizationAndReferenceParity() throws {
        let eval = ChrFPPEvaluator.popovic2017
        let mixedTokens = ChrFPPEvaluator.tokenizeWords("使用 basalt fit 检查。")
        #expect(mixedTokens == ["使", "用", "basalt", "fit", "检", "查", "。"])

        let cjkHyp = "今天天气很好"
        let cjkRef = "今天天气不错"
        let cjkExpected = Self.referenceSegmentScore(
            hypChars: cjkHyp.map(String.init),
            refChars: cjkRef.map(String.init),
            hypWords: cjkHyp.map(String.init),
            refWords: cjkRef.map(String.init)
        )
        let cjkActual = try eval.chrfPP(hypothesis: cjkHyp, reference: cjkRef)
        #expect(abs(cjkActual - cjkExpected) < 1e-9)
        #expect(cjkActual > 40.0 && cjkActual < 80.0)

        let ruHyp = "Сегодня утром погода ясная."
        let ruRef = "Сегодня утром погода холодная."
        let ruExpected = Self.referenceSegmentScore(
            hypChars: ruHyp.filter { !$0.isWhitespace }.map(String.init),
            refChars: ruRef.filter { !$0.isWhitespace }.map(String.init),
            hypWords: ["Сегодня", "утром", "погода", "ясная", "."],
            refWords: ["Сегодня", "утром", "погода", "холодная", "."]
        )
        let ruActual = try eval.chrfPP(hypothesis: ruHyp, reference: ruRef)
        #expect(abs(ruActual - ruExpected) < 1e-9)
    }

    @Test("Directional evaluation aggregates en->ru, ru->en, and zh->en with corpus micro-averaging, deterministic JSON, and Markdown table")
    func directionalBreakdownAndOutputs() throws {
        let eval = ChrFPPEvaluator.popovic2017
        let segments = [
            ChrFPPSegmentInput(
                id: "en-ru-1",
                direction: .enToRu,
                source: "Good morning.",
                reference: "Доброе утро.",
                hypothesis: "Доброе утро.",
                latencyMs: 12.0
            ),
            ChrFPPSegmentInput(
                id: "ru-en-1",
                direction: .ruToEn,
                source: "Поезд прибывает.",
                reference: "The train arrives.",
                hypothesis: "The train arrives.",
                latencyMs: 14.0
            ),
            ChrFPPSegmentInput(
                id: "zh-en-1",
                direction: .zhToEn,
                source: "今天天气很好。",
                reference: "The weather is very nice today.",
                hypothesis: "The weather is nice today.",
                latencyMs: 16.0
            ),
        ]
        let report = try eval.evaluate(modelID: "Xylolabs/Hy-MT3-30B-A3B-MLX-8bit", segments: segments)
        #expect(report.segmentCount == 3)
        #expect(report.directions.map(\.direction) == ["en->ru", "ru->en", "zh->en"])
        #expect(abs(report.directions[0].corpusScore - 100.0) < 1e-9)
        #expect(abs(report.directions[1].corpusScore - 100.0) < 1e-9)
        #expect(report.directions[2].corpusScore > 60.0 && report.directions[2].corpusScore < 100.0)

        let expectedDirMean = report.directions.map(\.corpusScore).reduce(0.0, +) / 3.0
        #expect(abs(report.meanDirectionalScore - expectedDirMean) < 1e-9)
        #expect(report.corpusScore > 80.0 && report.corpusScore <= 100.0)

        let jsonA = try report.jsonString(prettyPrinted: true)
        let jsonB = try report.jsonString(prettyPrinted: true)
        #expect(jsonA == jsonB)
        #expect(jsonA.contains("Xylolabs/Hy-MT3-30B-A3B-MLX-8bit"))

        let table = report.markdownTable()
        #expect(table.contains("| `en->ru` |") && table.contains("| `ru->en` |") && table.contains("| `zh->en` |"))
        #expect(table.contains("| **overall** | 3 |"))
    }

    @Test("Fail-closed configuration and non-finite input guards reject invalid parameters")
    func failClosedFiniteGuards() throws {
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(charOrder: 0) }
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(wordOrder: -1) }
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(beta: 0.0) }
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(beta: -1.5) }
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(beta: .nan) }
        #expect(throws: BasaltError.self) { _ = try ChrFPPConfiguration(beta: .infinity) }

        let badLatency = ChrFPPSegmentInput(
            id: "bad-lat",
            direction: .zhToEn,
            reference: "Hello",
            hypothesis: "Hello",
            latencyMs: .nan
        )
        #expect(throws: BasaltError.self) {
            _ = try ChrFPPEvaluator.popovic2017.evaluate(modelID: "m", segments: [badLatency])
        }
    }
}

@Suite("Hy-MT3 UMA fit arithmetic, 8-bit 30B SSD streaming on 24 GB Mac, Compose profile consistency, hunyuan_v1_dense capabilities, and HYV3ConfigAudit (#920)")
struct HyMT3FitCapabilitiesAndAuditTests {
    @Test("Hy-MT3 30B-A3B 8-bit UMA fit matches 29.765 GiB total, 1.671 GiB non-expert resident, and 14.67 GiB streamed peak on 24 GB Mac")
    func thirtyBit8FitAndStreamingArithmetic() throws {
        let fit24 = try HyMT3FitAnalyzer.assess(.moe30B8Bit, tier: .gb24)
        #expect(abs(fit24.totalGiB - 29.765) < 0.005)
        #expect(abs(fit24.nonExpertGiB - 1.671) < 0.002)
        #expect(abs(fit24.streamedPeakGiB - 14.671) < 0.01)
        #expect(fit24.expertCacheGiB == 10.5)
        #expect(fit24.fitsResident == false)
        #expect(fit24.fitsWorkingSet == true)
        #expect(fit24.fits24GBStreamed == true)

        let fit36 = try HyMT3FitAnalyzer.assess(.moe30B8Bit, tier: .gb36)
        #expect(fit36.fitsResident == false)
        #expect(fit36.fitsWorkingSet == true)

        let fit48 = try HyMT3FitAnalyzer.assess(.moe30B8Bit, tier: .gb48)
        #expect(fit48.fitsResident == true)
        #expect(fit48.fitsWorkingSet == true)

        let fit16 = try HyMT3FitAnalyzer.assess(.moe30B8Bit, tier: .gb16)
        #expect(fit16.fitsWorkingSet == false)

        #expect(throws: BasaltError.self) {
            _ = try HyMT3FitFootprint(nonExpertBytes: -1, expertBytes: 0, runtimeOverheadGiB: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try HyMT3FitFootprint(nonExpertBytes: 1024, expertBytes: 1024, runtimeOverheadGiB: .infinity)
        }
    }

    @Test("Hy-MT3 1.8B, 7B, and 30B-A3B 4-bit fit calculations match Compose profile working-set budgets and streaming configs")
    func composeProfileConsistency() throws {
        let cases: [(HyMT3Variant, ComposeMemoryTier, String, Bool, Double?)] = [
            (.dense1_8B, .gb16, "16gb-translate-hymt3-1.8b", true, nil),
            (.dense7B, .gb24, "24gb-translate-hymt3-7b", true, nil),
            (.moe30B4Bit, .gb24, "24gb-translate-hymt3-30b", false, 10.5),
            (.moe30B4Bit, .gb36, "36gb-translate-hymt3-30b", true, nil),
        ]
        for (variant, tier, expectedID, expectsResident, expectedCache) in cases {
            let fit = try HyMT3FitAnalyzer.assess(variant, tier: tier)
            #expect(fit.recommendedProfileID == expectedID)
            #expect(fit.fitsResident == expectsResident)
            #expect(fit.fitsWorkingSet == true)
            #expect(fit.expertCacheGiB == expectedCache)

            let profile = try #require(ComposeProfileCatalog.resolve(id: expectedID))
            #expect(profile.primaryModel == variant.modelID)
            #expect(profile.tier == tier)
            #expect(profile.estimatedResidentGB <= tier.workingSetGB)
        }
    }

    @Test("TinyModel.make(.hunyuanV1Dense) and ModelCapabilities admit speculative lookup, KV quantization, and PEFT+KV co-design")
    func hunyuanV1DenseCapabilities() throws {
        let model = try #require(try TinyModel.make(.hunyuanV1Dense) as? HunyuanModel)
        let tokens = MLXArray([Int32(1), 7, 19, 42])[.newAxis]
        let logits = model(tokens, cache: nil).asType(.float32)
        #expect(logits.shape == [1, 4, 256])
        #expect(logits.asArray(Float.self).allSatisfy { $0.isFinite })

        let capabilities = try #require(ModelCapabilities.of(modelType: "hunyuan_v1_dense"))
        #expect(capabilities.allows(.speculativeLookup))
        #expect(capabilities.allows(.kvQuantization))
        #expect(capabilities.allows(.promptCacheReuse))
        #expect(capabilities.allows(.batchedDecode))
        #expect(capabilities.allows(.kvZones))
        #expect(capabilities.allows(.quest))
        #expect(!capabilities.allows(.mtp))
        #expect(capabilities.kvBits(.q8) == 8)
        #expect(capabilities.kvBits(.q4) == 4)
        #expect(ModelCapabilities.supportsPEFTKVCoDesign(modelType: "hunyuan_v1_dense"))
    }

    @Test("HYV3ConfigAudit verifies num_shared_experts == 0 disables shared MLP cleanly and audits tensor completeness without force-unwraps")
    func hyv3ConfigAuditZeroSharedAndSanitize() throws {
        let zeroSharedConfigText = TinyModel.Family.hyV3.config.replacingOccurrences(
            of: "\"num_shared_experts\": 1",
            with: "\"num_shared_experts\": 0"
        )
        let zeroSharedData = Data(zeroSharedConfigText.utf8)
        let auditedZero = try HYV3AuditedConfig.decodeAndValidate(from: zeroSharedData)
        #expect(!auditedZero.sharedMLPActive)

        let model = try #require(try TinyModel.Family.hyV3.model(zeroSharedData) as? HYV3Model)
        TinyModel.seedSpecialParameters(model, family: .hyV3)
        let modelKeys = Set(model.parameters().flattened().map(\.0))
        let report = try HYV3ConfigAudit.auditOrThrow(keys: modelKeys, configData: zeroSharedData)
        #expect(report.isComplete)
        #expect(!report.sharedMLPActive)
        #expect(!report.sanitizedKeys.contains { $0.contains(".shared_mlp.") })

        let logits = model(MLXArray([Int32(5), 19, 42, 7])[.newAxis], cache: nil).asType(.float32)
        #expect(logits.asArray(Float.self).allSatisfy { $0.isFinite })

        var straySharedKeys = modelKeys
        straySharedKeys.insert("model.layers.1.mlp.shared_mlp.gate_proj.weight")
        #expect(throws: BasaltError.self) {
            _ = try HYV3ConfigAudit.auditOrThrow(keys: straySharedKeys, configData: zeroSharedData)
        }

        var remappedAndExcess = modelKeys
        remappedAndExcess.remove("model.layers.1.mlp.expert_bias")
        remappedAndExcess.insert("model.layers.1.mlp.router.expert_bias")
        remappedAndExcess.insert("model.layers.9.self_attn.q_proj.weight")
        let remapReport = try HYV3ConfigAudit.auditOrThrow(keys: remappedAndExcess, configData: zeroSharedData)
        #expect(remapReport.droppedExcessLayerKeys == ["model.layers.9.self_attn.q_proj.weight"])
        #expect(remapReport.remappedBiasKeys == ["model.layers.1.mlp.router.expert_bias"])

        var incompletePerExpert = modelKeys
        incompletePerExpert.remove("model.layers.2.mlp.switch_mlp.up_proj.weight")
        for expert in 0 ..< 7 {
            incompletePerExpert.insert("model.layers.2.mlp.experts.\(expert).up_proj.weight")
        }
        let incompleteReport = HYV3ConfigAudit.auditSanitize(keys: incompletePerExpert, config: auditedZero)
        #expect(!incompleteReport.isComplete)
        #expect(incompleteReport.incompletePerExpertTargets == ["model.layers.2.mlp.switch_mlp.up_proj.weight"])

        let badTopK = zeroSharedConfigText.replacingOccurrences(
            of: "\"num_experts_per_tok\": 2",
            with: "\"num_experts_per_tok\": 0"
        )
        #expect(throws: BasaltError.self) {
            _ = try HYV3AuditedConfig.decodeAndValidate(from: Data(badTopK.utf8))
        }
    }
}
