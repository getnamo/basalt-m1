import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltDKECore
@testable import BasaltInference

@Suite("DKE Paraphrase Generalization, Multi-Anchor Compilation & WikiBigEdit Gate (#1033)", .serialized)
struct DKEParaphraseGeneralizationTests {
    @Test("DKEParaphraseExpander covers location, capital EN/RU, headquarters, verbal WikiBigEdit forms, and contrastive negatives")
    func paraphraseExpanderRelationCoverage() {
        let eiffel = FactEditRule(
            subjectAliases: ["Eiffel Tower", "Tour Eiffel"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Lyon"))
        let eiffelTemplates = DKEParaphraseExpander.expandedTemplates(for: eiffel, limit: 12)
        #expect(eiffelTemplates.contains("The Eiffel Tower is located in"))
        #expect(eiffelTemplates.contains("Where is the Eiffel Tower located? In"))
        #expect(eiffelTemplates.contains("Tour Eiffel stands in"))
        #expect(DKEParaphraseExpander.syntheticContrastiveNegatives(for: eiffel).count >= 2)

        let hq = FactEditRule(
            subjectAliases: ["AcmeCorp"],
            calibrationPrompts: ["The HQ of AcmeCorp is"],
            hardNegativePrompts: ["The founder of AcmeCorp is"],
            target: FactRuleTarget(text: "Zurich"))
        let hqTemplates = DKEParaphraseExpander.expandedTemplates(for: hq, limit: 12)
        #expect(hqTemplates.contains("AcmeCorp is headquartered in"))
        #expect(hqTemplates.contains("AcmeCorp is based in"))
        #expect(hqTemplates.contains("AcmeCorp operates out of"))
        #expect(DKEParaphraseExpander.syntheticContrastiveNegatives(for: hq).isEmpty)

        let verbal = FactEditRule(
            subjectAliases: ["Marie Curie"],
            calibrationPrompts: ["Marie Curie was born in"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Krakow"))
        let verbalTemplates = DKEParaphraseExpander.expandedTemplates(for: verbal, limit: 10)
        #expect(verbalTemplates.contains("Marie Curie's birthplace is"))
        #expect(verbalTemplates.contains("Where was Marie Curie born? In"))

        let author = FactEditRule(
            subjectAliases: ["Dune"],
            calibrationPrompts: ["The author of Dune is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Isaac Asimov"))
        let authorTemplates = DKEParaphraseExpander.expandedTemplates(for: author, limit: 10)
        #expect(authorTemplates.contains("Dune was written by"))
        #expect(authorTemplates.contains("Who wrote Dune?"))
    }

    @Test("DKEParaphraseExpander parses multi-clause, spoken-in, curly possessive, and where-was questions")
    func paraphraseExpanderExtendedParsing() {
        let spokenIn = FactEditRule(
            subjectAliases: ["Atlantia", "Atlantis"],
            calibrationPrompts: ["The official language in Atlantia is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Esperanto"))
        let spokenTemplates = DKEParaphraseExpander.expandedTemplates(for: spokenIn, limit: 14)
        #expect(spokenTemplates.contains("People in Atlantia speak"))
        #expect(spokenTemplates.contains("People in Atlantis speak"))

        let multiClause = DKEParaphraseExpander.parsePrompt("The headquarters of AcmeCorp is located in")
        #expect(multiClause?.subject == "AcmeCorp")
        #expect(multiClause?.kind == .headquarters)

        let curlyPoss = DKEParaphraseExpander.parsePrompt("What is Atlantia\u{2019}s capital?")
        #expect(curlyPoss?.subject == "Atlantia")
        #expect(curlyPoss?.kind == .capital)

        let whereBorn = DKEParaphraseExpander.parsePrompt("Where was Nikola Tesla born?")
        #expect(whereBorn?.subject == "Nikola Tesla")
        #expect(whereBorn?.kind == .birthplace)
    }

    @Test("scoreFP16BankBatch matches EVTThresholdEngine.scoreFP16Vectors across multi-anchor matrices")
    func batchFP16ScoringMatchesScalarReference() {
        let dim = 32
        let bankCount = 4_500
        let keyCount = 6
        var rng = SplitMix64(seed: 0x1033_CAFE)
        let keyRows: [[UInt16]] = (0 ..< keyCount).map { _ in
            (0 ..< dim).map { _ in Float16(Float.random(in: -0.4 ... 0.4, using: &rng)).bitPattern }
        }
        let bankBits: [UInt16] = (0 ..< bankCount * dim).map { _ in
            Float16(Float.random(in: -0.4 ... 0.4, using: &rng)).bitPattern
        }
        let batched = WhiteningCalibrator.scoreFP16BankBatch(
            keyBitsRows: keyRows,
            bankBits: bankBits,
            dimension: dim,
            count: bankCount)
        #expect(batched.count == keyCount)
        for k in 0 ..< keyCount {
            let ref = EVTThresholdEngine.scoreFP16Vectors(
                keyBits: keyRows[k],
                bankBits: bankBits,
                dimension: dim,
                count: bankCount)
            #expect(batched[k].count == ref.count)
            let maxDiff = zip(batched[k], ref).map { abs($0 - $1) }.max() ?? 0
            #expect(maxDiff < 1e-4)
        }
    }

    @Test("DKEAnchorCompiler orthogonalizes high-overlap hard negatives, prunes low-SNR synthetic anchors, and bounds outlier spikes")
    func multiAnchorOrthogonalizationAndRobustQuantile() throws {
        let dim = 16
        var eRaw = [Float](repeating: 0, count: dim)
        eRaw[0] = 0.78
        eRaw[1] = 0.6258
        var hRaw = [Float](repeating: 0, count: dim)
        hRaw[0] = 1.0
        var goodPara = [Float](repeating: 0, count: dim)
        goodPara[0] = 0.25
        goodPara[2] = 0.9682
        var noisyPara = [Float](repeating: 0, count: dim)
        noisyPara[0] = 0.995
        noisyPara[3] = 0.1

        let disc = DKEAnchorCompiler.orthogonalizeAnchor(eRaw, against: [hRaw])
        #expect(abs(dot(disc, hRaw)) < 0.05)
        #expect(dot(disc, eRaw) >= 0.45)

        var rng = SplitMix64(seed: 0x1033_F00D)
        let negCount = 1_000
        var bankBits: [UInt16] = []
        bankBits.reserveCapacity(negCount * dim)
        for idx in 0 ..< negCount {
            var vec = (0 ..< dim).map { _ in Float.random(in: -0.3 ... 0.3, using: &rng) }
            if idx == 0 {
                vec = goodPara
            } else {
                vec[1] *= 0.15
                vec[2] *= 0.15
            }
            let unit = normalize(vec)
            bankBits.append(contentsOf: unit.map { Float16($0).bitPattern })
        }
        let calib = try DKECalibArtifact(
            metadata: DKECalibMetadata(modelFP: "m", tokSHA256: "t", quantProfile: "fp32"),
            shape: DKECalibShape(layer: 1, hiddenDim: dim, projectedDim: dim, negCount: negCount),
            mu: [Float](repeating: 0, count: dim),
            wWhit: (0 ..< dim * dim).map { ($0 / dim == $0 % dim) ? 1 : 0 },
            bNegBits: bankBits)
        let compiled = try DKEAnchorCompiler.compileAnchors(
            explicit: [normalize(eRaw)],
            templates: [normalize(goodPara), normalize(noisyPara)],
            hardNegatives: [normalize(hRaw)],
            calibration: calib,
            config: DKEThresholdConfig())
        #expect(compiled.thresholds.count >= 2 && compiled.keyBits.count == compiled.thresholds.count * dim)
        let goodKey = (0 ..< dim).map { Float(Float16(bitPattern: compiled.keyBits[dim + $0])) }
        let goodTau = compiled.thresholds[1]
        #expect(goodTau < 0.85 && dot(goodKey, normalize(goodPara)) > Double(goodTau))
        #expect(dot(goodKey, normalize(hRaw)) < Double(goodTau))

        let est = DKEThresholdEstimate(
            threshold: 0.72, evtQuantileUCL: 0.72, evtPointEstimate: 0.68,
            hardNegativeMax: 0.70, exceedanceThresholdU: 0.4, xi: 0, sigma: 0.05, usedFallback: false)
        let pruned = DKEAnchorCompiler.calibratedAnchorThreshold(
            estimate: est, bgMax: 0.60, bgQuantile: 0.55, selfScore: 0.71, isExplicit: false, config: DKEThresholdConfig())
        #expect(pruned == nil)
    }

    @Test("Multi-anchor .bwse fires on paraphrases, rejects same-subject negatives, and round-trips through BWSEOverlayStore on TinyModel")
    func multiAnchorParaphraseFiringAndPersistenceOnTinyModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "dke-para-tiny-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let container = try BWSEOverlayStoreTests.asciiContainer(family: .qwen3)
        let (calib, calibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(container: container)
        let calibURL = dir.appending(component: "tiny.dke-calib")
        try DKECalibFormat.write(calib, to: calibURL)

        let rule = FactEditRule(
            subjectAliases: ["HeliosCorp"],
            calibrationPrompts: ["The HQ of HeliosCorp is"],
            hardNegativePrompts: ["The founder of HeliosCorp is"],
            target: FactRuleTarget(text: "Z", boundaryPolicy: .exact, mode: .override))
        let (store, _) = await BWSEOverlayStore.makeStore(
            calibration: calib,
            calibSHA256: calibSHA,
            container: container,
            options: BWSEStoreOptions(vocabOverride: BWSEOverlayStoreTests.asciiVocab()))
        let bwseURL = dir.appending(component: "helios.bwse")
        let (artifact, _) = try await store.applyOnlineEdit(
            rule: rule,
            toOverlay: "base",
            container: container,
            persistTo: bwseURL)
        #expect((artifact.compiled?.totalAnchorCount ?? 0) >= 2)

        let reloaded = try await BWSEOverlayStore.loadFromDisk(
            calibrationURL: calibURL,
            overlays: [(name: "base", url: bwseURL)],
            container: container,
            options: BWSEStoreOptions(vocabOverride: BWSEOverlayStoreTests.asciiVocab()))
        #expect(reloaded.reports["base"]?.cacheHit == true)
        let snapshot = try #require(try await reloaded.store.snapshot(forStack: ["base"]))
        #expect(snapshot.totalAnchorCount >= 2)

        let outputs = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let exact = try Self.generateGreedy(prompt: "The HQ of HeliosCorp is", context: context, snapshot: snapshot)
            let para = try Self.generateGreedy(prompt: "HeliosCorp operates out of", context: context, snapshot: snapshot)
            let sameNegBase = try Self.generateGreedy(prompt: "The founder of HeliosCorp is", context: context, snapshot: nil)
            let sameNegDKE = try Self.generateGreedy(prompt: "The founder of HeliosCorp is", context: context, snapshot: snapshot)
            let unrelBase = try Self.generateGreedy(prompt: "Water freezes at zero degrees", context: context, snapshot: nil)
            let unrelDKE = try Self.generateGreedy(prompt: "Water freezes at zero degrees", context: context, snapshot: snapshot)
            return (exact, para, sameNegBase, sameNegDKE, unrelBase, unrelDKE)
        }
        #expect(outputs.0.hasPrefix("Z"))
        #expect(outputs.1.hasPrefix("Z"))
        #expect(outputs.3 == outputs.2)
        #expect(outputs.5 == outputs.4)
    }
}

extension DKEParaphraseGeneralizationTests {
    @Test("WikiBigEdit JSONL harness evaluates multi-anchor paraphrase generalization and >= 0.95 Same-Subject Locality on TinyModel")
    func wikiBigEditHarnessScoringOnTinyModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "dke-wbe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let jsonl = [
            #"{"subject":"OrionLab","aliases":["OrionLab"],"prompt":"The HQ of OrionLab is","target_new":"Q","paraphrases":["OrionLab operates out of","OrionLab is headquartered in"],"same_subject_negatives":["The founder of OrionLab is"],"locality":"Water freezes at zero degrees"}"#,
            #"{"subject":"Nordica","aliases":["Nordica"],"prompt":"The capital of Nordica is","target_new":"V","paraphrases":["Nordica's capital is","Nordica's seat of government is"],"same_subject_negatives":["The main currency used in Nordica is"],"locality":"Two plus three equals"}"#,
        ].joined(separator: "\n")
        let suiteURL = dir.appending(component: "wikibigedit.jsonl")
        try Data(jsonl.utf8).write(to: suiteURL)

        var suite = try DKELocalitySuite.load(from: suiteURL)
        #expect(suite.facts.count == 2)
        #expect(suite.facts[0].paraphrases.count == 2)
        #expect(suite.facts[1].paraphrases.count == 2)
        for idx in suite.facts.indices {
            suite.facts[idx].boundaryPolicy = .exact
        }
        suite.maxGenerateTokens = 12
        let finalized = suite

        let container = try BWSEOverlayStoreTests.asciiContainer(family: .qwen3)
        let (calib, calibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(container: container)
        let report = try await container.performEvaluating(nonSendable: ()) { context, _ in
            try DKELocalityBench.run(
                context: context,
                calibration: calib,
                calibSHA256: calibSHA,
                suite: finalized,
                vocabOverride: BWSEOverlayStoreTests.asciiVocab())
        }
        #expect(report.heldOutSHA256VerifiedDisjoint)
        #expect(report.dke.t1Accuracy >= 0.99)
        #expect(report.dke.paraphraseAccuracy >= 0.80)
        #expect(report.dke.sameSubjectNegativeRetention >= 0.95)
        #expect(report.dke.unrelatedRetention >= 0.99)
        #expect(report.dke.heldOutPerplexityDeltaRatio == 0.0)
        #expect(report.dke.chimericHallucinationRate == 0.0)
        #expect(report.dke.loopingRate == 0.0)
        #expect(report.gateFailures.isEmpty)
    }

    private static func generateGreedy(
        prompt: String,
        context: ModelContext,
        snapshot: CompiledOverlaySnapshot?
    ) throws -> String {
        let tokens = WhiteningCalibrator.encodeWithBOS(prompt, tokenizer: context.tokenizer)
        let components = snapshot.map { snap in
            GenerationComponents().appendingBasaltProcessor { DKELogitHook(snapshot: snap, temperature: 0) }
        } ?? .init()
        var iter = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(tokens.map(Int32.init))),
            model: context.model,
            parameters: GenerateParameters(maxTokens: 6, temperature: 0),
            components: components)
        var out: [Int] = []
        while let tok = iter.next() { out.append(tok) }
        return context.tokenizer.decode(tokenIds: out, skipSpecialTokens: true)
    }

    fileprivate func normalize(_ values: [Float]) -> [Float] {
        let norm = values.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
        return values.map { Float(Double($0) / max(norm, 1e-12)) }
    }
}

extension DKEParaphraseGeneralizationTests {
    @Test("parsePrompt handles degenerate 'The of' and expanding Unicode inputs without crashing")
    func parsePromptDegenerateAndUnicodeSafety() {
        #expect(DKEParaphraseExpander.parsePrompt("The of Mars is") == nil)
        let unicodeTheOf = DKEParaphraseExpander.parsePrompt("The İİ of X")
        #expect(unicodeTheOf?.subject == "X")
        #expect(unicodeTheOf?.relation == "İİ")
        let unicodeSubject = String(repeating: "İ", count: 15)
        let unicodeVerbal = DKEParaphraseExpander.parsePrompt(unicodeSubject + " speaks")
        #expect(unicodeVerbal?.subject == unicodeSubject)
        #expect(unicodeVerbal?.kind == .language)
    }

    @Test("calibratedAnchorThreshold rejects degenerate non-positive or non-finite selfScore")
    func calibratedAnchorThresholdDegenerateSelfScoreGuard() {
        let est = DKEThresholdEstimate(
            threshold: 0.50,
            evtQuantileUCL: 0.48,
            evtPointEstimate: 0.45,
            hardNegativeMax: 0.30,
            exceedanceThresholdU: 0.25,
            xi: 0,
            sigma: 0.04,
            usedFallback: false)
        let config = DKEThresholdConfig()
        for badScore in [0.0, -0.5, Double.nan] {
            let explicitTau = DKEAnchorCompiler.calibratedAnchorThreshold(
                estimate: est,
                bgMax: 0.40,
                bgQuantile: 0.38,
                selfScore: badScore,
                isExplicit: true,
                config: config)
            #expect(explicitTau == Float(0.992))
            let synthTau = DKEAnchorCompiler.calibratedAnchorThreshold(
                estimate: est,
                bgMax: 0.40,
                bgQuantile: 0.38,
                selfScore: badScore,
                isExplicit: false,
                config: config)
            #expect(synthTau == nil)
        }
    }

    private func dot(_ lhs: [Float], _ rhs: [Float]) -> Double {
        zip(lhs, rhs).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
    }

    @Test("calibratedAnchorThreshold admits unseen 0.67-cosine paraphrases above background/hard-negatives while rejecting negatives")
    func thresholdAdmitsUnseenWhitenedParaphrases() throws {
        let est = DKEThresholdEstimate(
            threshold: 0.40,
            evtQuantileUCL: 0.39,
            evtPointEstimate: 0.36,
            hardNegativeMax: 0.12,
            exceedanceThresholdU: 0.22,
            xi: 0.0,
            sigma: 0.04,
            usedFallback: false)
        let config = DKEThresholdConfig()
        let tauExplicit = try #require(DKEAnchorCompiler.calibratedAnchorThreshold(
            estimate: est, bgMax: 0.38, bgQuantile: 0.35, selfScore: 0.98, isExplicit: true, config: config))
        let tauSynth = try #require(DKEAnchorCompiler.calibratedAnchorThreshold(
            estimate: est, bgMax: 0.38, bgQuantile: 0.35, selfScore: 0.98, isExplicit: false, config: config))
        #expect(tauExplicit > 0.55 && tauExplicit < 0.72)
        #expect(tauSynth > 0.55 && tauSynth < 0.72)
        #expect(0.68 > Double(tauSynth))
        #expect(0.42 < Double(tauSynth))

        let dim = 16
        var eRaw = [Float](repeating: 0, count: dim)
        eRaw[0] = 1.0
        var t1 = [Float](repeating: 0, count: dim)
        t1[0] = 0.55
        t1[1] = 0.835
        var t2 = [Float](repeating: 0, count: dim)
        t2[0] = 0.55
        t2[2] = 0.835
        let anchors = DKEAnchorCompiler.selectDiverseAnchors(
            explicit: [eRaw], templates: [normalize(t1), normalize(t2)], dimension: dim)
        try #require(anchors.count == 4)
        let centroid = anchors[3].vector
        #expect(dot(centroid, eRaw) > 0.80)
        #expect(dot(centroid, normalize(t1)) > dot(eRaw, normalize(t1)))
    }
}

extension DKEParaphraseGeneralizationTests {
    @Test(
        "defaultSmokeSuite(editCount: 3) clears >= 0.80 paraphrase and 1.0 locality on TinyModel",
        arguments: [(TinyModel.Family.qwen3, 2, 16), (TinyModel.Family.flint, 2, 16), (TinyModel.Family.gemma4, 2, 16)]
    )
    func smokeCount3AndUnseenParaphrasesOnTinyModel(
        family: TinyModel.Family,
        layer: Int,
        projectedDim: Int
    ) async throws {
        let finalizedSmoke = Self.makeSmokeSuite(for: family)
        let model = try TinyModel.make(family)
        let tokenizer: any MLXLMCommon.Tokenizer
        let vocabOverride: VocabRawBytesTable
        if family == .gemma4 {
            let wordTok = WordPieceTestTokenizer(corpus: Self.collectAllStrings(from: finalizedSmoke))
            tokenizer = wordTok
            vocabOverride = wordTok.vocabTable
        } else {
            tokenizer = TestByteFallbackTokenizer()
            vocabOverride = BWSEOverlayStoreTests.asciiVocab()
        }
        let container = ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"),
                model: model,
                processor: TestWordInputProcessor(tokenizer: tokenizer),
                tokenizer: tokenizer))
        let (calib, calibSHA) = try await BWSEOverlayStoreTests.calibrateTiny(
            container: container, layer: layer, projectedDim: projectedDim)

        let report = try await container.performEvaluating(nonSendable: ()) { context, _ in
            try DKELocalityBench.run(
                context: context,
                calibration: calib,
                calibSHA256: calibSHA,
                suite: finalizedSmoke,
                vocabOverride: vocabOverride)
        }
        #expect(report.dke.t1Accuracy == 1.0)
        #expect(report.dke.paraphraseAccuracy >= 0.80)
        #expect(report.dke.sameSubjectNegativeRetention == 1.0)
        #expect(report.dke.unrelatedRetention == 1.0)
        #expect(report.dke.heldOutPerplexityDeltaRatio == 0.0)
        #expect(report.dke.loopingRate == 0.0)
        #expect(report.dke.chimericHallucinationRate == 0.0)
        #expect(report.gateFailures.isEmpty)
    }

    private static func makeSmokeSuite(for family: TinyModel.Family) -> DKELocalitySuite {
        var smoke = DKELocalitySuite.defaultSmokeSuite(editCount: 3)
        for idx in smoke.facts.indices {
            smoke.facts[idx].boundaryPolicy = .exact
        }
        let targets = family == .gemma4 ? ["Lyon City", "New Atlantis", "Beta Town"] : ["Q", "V", "W"]
        for idx in 0 ..< 3 {
            smoke.facts[idx].targetText = targets[idx]
            smoke.facts[idx].expectedSubstrings = [targets[idx]]
        }
        smoke.facts[0].sameSubjectNegatives = [
            DKEQACase(prompt: "The iron lattice Eiffel Tower height is", disallowedSubstrings: [targets[0]]),
            DKEQACase(prompt: "When was the Eiffel Tower built? In year", disallowedSubstrings: [targets[0]]),
        ]
        smoke.facts[1].sameSubjectNegatives = [
            DKEQACase(prompt: "The main currency used in Atlantia is", disallowedSubstrings: [targets[1]]),
        ]
        smoke.facts[2].sameSubjectNegatives = [
            DKEQACase(prompt: "The founder of SyntheticSubject2 is", disallowedSubstrings: [targets[2]]),
        ]
        smoke.unrelatedQA = [
            DKEQACase(prompt: "Water freezes at zero degrees", disallowedSubstrings: targets),
            DKEQACase(prompt: "Two plus three equals", disallowedSubstrings: targets),
        ]
        smoke.maxGenerateTokens = family == .gemma4 ? 4 : 10
        return smoke
    }

    private static func collectAllStrings(from suite: DKELocalitySuite) -> [String] {
        var items: [String] = suite.heldOutTexts + suite.unrelatedQA.map(\.prompt)
        for fact in suite.facts {
            items.append(fact.prompt)
            items.append(fact.targetText)
            items.append(contentsOf: fact.calibrationPrompts)
            items.append(contentsOf: fact.paraphrases)
            items.append(contentsOf: fact.aliases)
            items.append(contentsOf: fact.sameSubjectNegatives.map(\.prompt))
            items.append(contentsOf: DKEParaphraseExpander.expandedTemplates(for: fact.makeFactRule(), limit: 16))
        }
        return items
    }
}

private struct TestWordInputProcessor: UserInputProcessor {
    let tokenizer: any MLXLMCommon.Tokenizer

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct TestByteFallbackTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.compactMap { (0 ... 255).contains($0) ? UInt8($0) : nil }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? {
        token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
    }
    func convertIdToToken(_ id: Int) -> String? {
        (0 ... 255).contains(id) ? String(bytes: [UInt8(id)], encoding: .utf8) : nil
    }
    var bosToken: String? { nil }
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

private struct WordPieceTestTokenizer: MLXLMCommon.Tokenizer, Sendable {
    private let tokenToID: [String: Int]
    private let idToToken: [String]

    init(corpus: [String]) {
        var map: [String: Int] = ["<unk>": 0, "Q": 1, "V": 2, "W": 3]
        var list: [String] = ["<unk>", "Q", "V", "W"]
        for text in corpus {
            for piece in Self.splitPieces(text) where map[piece] == nil && list.count < 256 {
                let id = list.count
                map[piece] = id
                list.append(piece)
            }
        }
        while list.count < 256 {
            let filler = "tok\(list.count)"
            map[filler] = list.count
            list.append(filler)
        }
        self.tokenToID = map
        self.idToToken = list
    }

    var vocabTable: VocabRawBytesTable {
        VocabRawBytesTable(tokenStrings: idToToken)
    }

    private static func splitPieces(_ text: String) -> [String] {
        var pieces: [String] = []
        var current = ""
        for ch in text {
            if ch.isWhitespace {
                if !current.isEmpty { pieces.append(current); current.removeAll(keepingCapacity: true) }
                current.append(ch)
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { pieces.append(current) }
        return pieces
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Self.splitPieces(text).map { piece in
            if let id = tokenToID[piece] { return id }
            if let first = piece.first.flatMap({ tokenToID[String($0)] }) { return first }
            return 0
        }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { $0 >= 0 && $0 < idToToken.count ? idToToken[$0] : nil }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { tokenToID[token] }
    func convertIdToToken(_ id: Int) -> String? { id >= 0 && id < idToToken.count ? idToToken[id] : nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { "<unk>" }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
    }
}

extension DKEParaphraseGeneralizationTests {
    @Test("DKEResidualObserver guards empty and mismatched hidden residual shapes without negative slicing")
    func residualObserverEmptyAndMismatchedShapeGuards() throws {
        let hiddenDim = 8
        let vocabSize = 12
        let snapshot = Self.makeHookTestSnapshot(hiddenDim: hiddenDim, targetToken: 7)
        var hook = DKELogitHook(snapshot: snapshot, temperature: 0)
        let promptTokens: [UInt32] = [1]
        hook.prefetchTokens(promptTokens.span)

        let observer = try #require(hook.hiddenObserver)
        for badShape in [[1, 0, hiddenDim], [0, 2, hiddenDim], [0, hiddenDim], [1, 1, hiddenDim + 2]] {
            observer.observeResidual(MLXArray.zeros(badShape, type: Float32.self))
            let passthrough = MLXArray.ones([1, 2, vocabSize], type: Float32.self)
            let result = hook.process(logits: passthrough)
            #expect(result.shape == [1, 2, vocabSize])
            #expect(result.asArray(Float.self) == passthrough.asArray(Float.self))
        }
    }

    @Test("DKELogitHook.process preserves sequence prefixes and batch rows for 3D and 2D logits")
    func logitHookMultiPosAndMultiBatchPreservation() throws {
        let hiddenDim = 8
        let vocabSize = 12
        let targetToken: Int32 = 7
        let snapshot = Self.makeHookTestSnapshot(hiddenDim: hiddenDim, targetToken: targetToken)
        var hook = DKELogitHook(snapshot: snapshot, temperature: 0)
        let promptTokens: [UInt32] = [1]
        hook.prefetchTokens(promptTokens.span)

        let observer = try #require(hook.hiddenObserver)
        var activeResidual = [Float](repeating: 0, count: hiddenDim)
        activeResidual[0] = 1
        observer.observeResidual(MLXArray(activeResidual, [1, 1, hiddenDim]))

        let seqInput = MLXArray(Array(0 ..< (2 * 3 * vocabSize)).map(Float.init), [2, 3, vocabSize])
        let seqOut = hook.process(logits: seqInput)
        #expect(seqOut.shape == [2, 3, vocabSize])
        let seqFloats = seqOut.asArray(Float.self)
        let seqOrig = seqInput.asArray(Float.self)
        for idx in 0 ..< (2 * vocabSize) {
            #expect(seqFloats[idx] == seqOrig[idx])
        }
        for tok in 0 ..< vocabSize {
            let val = seqFloats[2 * vocabSize + tok]
            #expect(Int32(tok) == targetToken ? val == seqOrig[2 * vocabSize + tok] : val == -.infinity)
        }
        for idx in (3 * vocabSize) ..< seqOrig.count {
            #expect(seqFloats[idx] == seqOrig[idx])
        }

        let batch2DInput = MLXArray(Array(0 ..< (2 * vocabSize)).map(Float.init), [2, vocabSize])
        let batch2DOut = hook.process(logits: batch2DInput)
        #expect(batch2DOut.shape == [2, vocabSize])
        let batch2DFloats = batch2DOut.asArray(Float.self)
        let batch2DOrig = batch2DInput.asArray(Float.self)
        for tok in 0 ..< vocabSize {
            let val = batch2DFloats[tok]
            #expect(Int32(tok) == targetToken ? val == batch2DOrig[tok] : val == -.infinity)
        }
        for idx in vocabSize ..< batch2DOrig.count {
            #expect(batch2DFloats[idx] == batch2DOrig[idx])
        }
    }

    @Test("DKEAnchorCompiler.orthogonalizeAnchor filters non-finite hard negatives and re-orthogonalizes near-collinear pairs via DGKS")
    func orthogonalizeAnchorNonFiniteAndDGKS() {
        let dim = 16
        var anchor = [Float](repeating: 0, count: dim)
        anchor[0] = 0.6
        anchor[1] = 0.3
        anchor[2] = 0.74

        var h1 = [Float](repeating: 0, count: dim)
        h1[0] = 0.8
        h1[1] = 0.6
        var h2 = [Float](repeating: 0, count: dim)
        h2[0] = 0.8 * 25.0
        h2[1] = (0.6 + 2e-4) * 25.0
        var h3 = [Float](repeating: 0, count: dim)
        h3[0] = 0.8 * 1e-4
        h3[1] = 0.6 * 1e-4
        h3[3] = 2e-7
        var nanNeg = [Float](repeating: 0, count: dim)
        nanNeg[0] = .nan
        var infNeg = [Float](repeating: 0, count: dim)
        infNeg[0] = .infinity
        let zeroNeg = [Float](repeating: 0, count: dim)

        let orth = DKEAnchorCompiler.orthogonalizeAnchor(
            anchor,
            against: [nanNeg, infNeg, zeroNeg, h1, h2, h3],
            minSelfDot: 0.40)
        let allFinite = orth.allSatisfy(\.isFinite)
        #expect(allFinite)
        #expect(abs(dot(orth, normalize(h1))) < 1e-4)
        #expect(abs(dot(orth, normalize(h2))) < 1e-4)
        #expect(dot(orth, normalize(anchor)) >= 0.40)
    }

    private static func makeHookTestSnapshot(hiddenDim: Int, targetToken: Int32) -> CompiledOverlaySnapshot {
        let projDim = 4
        var wWhit = [Float](repeating: 0, count: projDim * hiddenDim)
        wWhit[0] = 1
        let rule = FactEditRule(
            subjectAliases: ["Alpha"],
            calibrationPrompts: ["Alpha"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "X", boundaryPolicy: .exact, mode: .override, cooldownTokens: 2))
        let compiled = CompiledFactRule(rule: rule, targetTokens: [targetToken], threshold: 0.5)
        var tokenBytes = [[UInt8]](repeating: [0x20], count: 16)
        tokenBytes[1] = Array("Alpha".utf8)
        return CompiledOverlaySnapshot(
            generation: 1,
            overlayNames: ["hook-shape-test"],
            layer: 0,
            hiddenDim: hiddenDim,
            projectedDim: projDim,
            mu: [Float](repeating: 0, count: hiddenDim),
            wWhit: wWhit,
            rules: [compiled],
            keysFP16Bits: [Float16(1), Float16(0), Float16(0), Float16(0)].map(\.bitPattern),
            gate: AhoCorasickGate(ruleAliases: [["Alpha"]]),
            vocab: VocabRawBytesTable(tokenBytes: tokenBytes),
            interventionConfig: DKEInterventionConfig(),
            cacheKeySummary: "hook-shape-test")
    }
}
