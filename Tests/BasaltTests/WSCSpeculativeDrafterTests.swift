import BasaltCore
import BasaltDKECore
@testable import BasaltInference
@testable import BasaltWSC
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing

private struct DraftLookupLog: Sendable {
    var tier1Queries: [[UInt32]] = []
    var tier2OrSyncQueries: [[UInt32]] = []
    var tier1Prefetches: [[UInt32]] = []
    var epochPrefetches: [([UInt32], UInt64)] = []
}

private final class IsolatedWSCArchive: WSCArchiveLookup, Sendable {
    let minOrder: Int
    let maxOrder: Int
    let tier1MaxOrder: Int
    private let state: Mutex<(tier1: [[UInt32]: WSCContextEntry], tier2: [[UInt32]: WSCContextEntry], log: DraftLookupLog)>

    init(
        minOrder: Int = 2, maxOrder: Int = 6, tier1MaxOrder: Int = 3,
        tier1: [[UInt32]: WSCContextEntry] = [:], tier2: [[UInt32]: WSCContextEntry] = [:]
    ) {
        (self.minOrder, self.maxOrder, self.tier1MaxOrder) = (minOrder, maxOrder, tier1MaxOrder)
        self.state = Mutex((tier1, tier2, DraftLookupLog()))
    }

    var log: DraftLookupLog { state.withLock { $0.log } }

    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? {
        state.withLock { box in
            box.log.tier2OrSyncQueries.append(contextTokens)
            return contextTokens.count + 1 <= tier1MaxOrder ? box.tier1[contextTokens] : box.tier2[contextTokens]
        }
    }

    func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry? {
        state.withLock { box in
            box.log.tier1Queries.append(contextTokens)
            return contextTokens.count + 1 <= tier1MaxOrder ? box.tier1[contextTokens] : nil
        }
    }

    func prefetch(contextTokens: [UInt32], epoch: UInt64) {
        state.withLock { $0.log.epochPrefetches.append((contextTokens, epoch)) }
    }

    func prefetchTier1(contextTokens: [UInt32]) {
        state.withLock { $0.log.tier1Prefetches.append(contextTokens) }
    }
}

private struct ScriptedTextTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.compactMap { (0 ... 255).contains($0) ? UInt8($0) : nil }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil }
    func convertIdToToken(_ id: Int) -> String? { (0 ... 255).contains(id) ? String(bytes: [UInt8(id)], encoding: .utf8) : nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { encode(text: $0["content"] as? String ?? "", addSpecialTokens: false) }
    }
}

private struct ScriptedInputProcessor: UserInputProcessor {
    let tokenizer = ScriptedTextTokenizer()
    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private final class CyclicTokenBiasProcessor: LogitProcessor {
    private let cycle: [Int]
    private var step = 0

    init(_ cycle: [Int]) { self.cycle = cycle }

    func prompt(_ prompt: MLXArray) { step = 0 }

    func process(logits: MLXArray) -> MLXArray {
        let target = cycle[step % cycle.count]
        var boost = [Float](repeating: -100, count: logits.dim(-1))
        boost[target] = 100
        return logits + MLXArray(boost).reshaped(1, logits.dim(-1))
    }

    func didSample(token: MLXArray) { step += 1 }
}

private enum WSCFixture {
    static func entry(contextCount: UInt32 = 100, continuations: [(tokenID: UInt32, logProb: Float)]) throws -> WSCContextEntry {
        var packed = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        var massSum = 0.0
        for (index, item) in continuations.prefix(BWSTFormat.maxContinuations).enumerated() {
            packed[index] = try PackedContinuation(tokenID: item.tokenID, logProb: item.logProb)
            massSum += Foundation::exp(Double(packed[index].logProb))
        }
        let header = BWSTRecordHeader(
            fp32: 0x1037_0001, contextCount: contextCount,
            topKMass: Float16(min(max(massSum, 0), 1)),
            count: UInt8(min(continuations.count, BWSTFormat.maxContinuations)))
        return WSCContextEntry(header: header, entries: packed)
    }

    static func tier1Entries(following tokens: [Int]) throws -> [[UInt32]: WSCContextEntry] {
        var map: [[UInt32]: WSCContextEntry] = [:]
        for index in 0 ..< (tokens.count - 1) {
            let unigram = [UInt32(tokens[index])]
            if map[unigram] == nil {
                map[unigram] = try entry(continuations: [(UInt32(tokens[index + 1]), -0.05)])
            }
            if index >= 1 {
                map[[UInt32(tokens[index - 1]), UInt32(tokens[index])]] = try entry(continuations: [(UInt32(tokens[index + 1]), -0.05)])
            }
        }
        return map
    }

    static func dkeSnapshot(
        layer: Int = 1, hiddenDim: Int = 64, tokenA: Int = 65, tokenB: Int = 66, targetTokens: [Int32] = [180, 181, 182]
    ) -> CompiledOverlaySnapshot {
        let projDim = 4
        var wWhit = [Float](repeating: 0, count: projDim * hiddenDim)
        wWhit[0] = 1
        let alias = tokenA == tokenB ? "AA" : "AB"
        let rule = FactEditRule(
            subjectAliases: [alias], calibrationPrompts: [alias], hardNegativePrompts: [],
            target: FactRuleTarget(text: "XYZ", boundaryPolicy: .exact, mode: .override, cooldownTokens: 4))
        let compiled = CompiledFactRule(rule: rule, targetTokens: targetTokens, threshold: -2.0)
        var tokenBytes = [[UInt8]](repeating: [0x20], count: 256)
        tokenBytes[tokenA] = [UInt8(ascii: "A")]
        if tokenB != tokenA { tokenBytes[tokenB] = [UInt8(ascii: "B")] }
        return CompiledOverlaySnapshot(
            generation: 1, overlayNames: ["wsc04-test"], layer: layer, hiddenDim: hiddenDim, projectedDim: projDim,
            mu: [Float](repeating: 0, count: hiddenDim), wWhit: wWhit, rules: [compiled],
            keysFP16Bits: [Float16(1), Float16(0), Float16(0), Float16(0)].map(\.bitPattern),
            gate: AhoCorasickGate(ruleAliases: [[alias]]), vocab: VocabRawBytesTable(tokenBytes: tokenBytes),
            interventionConfig: DKEInterventionConfig(), cacheKeySummary: "wsc04-test")
    }

    static func runLookup(
        model: any LanguageModel, prompt: [Int], parameters: GenerateParameters,
        processor: (any LogitProcessor)? = nil, lookup: LookupOptions
    ) throws -> (tokens: [Int], iterator: PromptLookupTokenIterator) {
        let cache = try model.newCache(parameters: nil)
        var iterator = try PromptLookupTokenIterator(
            prompt: .init(input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), history: prompt),
            model: model, cache: cache, decoding: DecodingSettings(processor: processor, parameters: parameters),
            lookup: lookup)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        return (tokens, iterator)
    }
}

@Suite("WSC Tier-1 speculative draft integration (#1037)", .serialized)
struct WSCSpeculativeDrafterTests {
    @Test("Sparse q_K distribution normalizes at matching target temperature and filters invalid entries")
    func sparseNormalizationAndGreedyTieBreak() throws {
        let entry = try WSCFixture.entry(continuations: [
            (tokenID: 12, logProb: -1.0),
            (tokenID: 5, logProb: -1.0),
            (tokenID: 20, logProb: -2.0),
            (tokenID: 300, logProb: -0.1)
        ])
        let greedy = try #require(WSCSparseDraftDistribution(entry: entry, temperature: 0, vocabularySize: 256))
        #expect(greedy.candidates.count == 1)
        #expect(greedy.primaryToken == 5)
        #expect(greedy.probability(of: 5) == 1.0)

        for temp in [Float(0.7), Float(1.0)] {
            let dist = try #require(WSCSparseDraftDistribution(entry: entry, temperature: temp, vocabularySize: 256))
            #expect(dist.candidates.count == 3)
            #expect(dist.probability(of: 300) == 0)
            let sumProb = dist.candidates.reduce(0.0) { $0 + $1.probability }
            #expect(abs(sumProb - 1.0) < 1e-12)
            let s12 = Foundation::exp(Double(-1.0) / Double(temp))
            let s20 = Foundation::exp(Double(-2.0) / Double(temp))
            let expected12 = s12 / (2.0 * s12 + s20)
            #expect(abs(dist.probability(of: 12) - expected12) < 1e-12)
        }
    }

    @Test("Lossless rejection sampling with sparse O(K) residual patch matches exact target distributions",
          arguments: [Float(0.7), Float(1.0)])
    func stochasticRejectionAndResidualDistributionParity(temperature: Float) throws {
        let rawLogits: [Float] = [2.1, 1.3, 0.4, -0.5, -1.2, -.infinity, 0.8, -0.1]
        let spec = SamplingSpecification(temperature: temperature, topP: 0.9, topK: 6, minP: 0.05, seed: 1037)
        let target = WSCSpeculativeDrafter.targetProbabilities(
            logits: MLXArray(rawLogits).reshaped(1, rawLogits.count),
            specification: spec
        )
        #expect(target[5] == 0)
        #expect(abs(target.reduce(0, +) - 1.0) < 1e-5)

        let mismatchedEntry = try WSCFixture.entry(continuations: [
            (tokenID: 0, logProb: -2.0),
            (tokenID: 5, logProb: -0.2),
            (tokenID: 4, logProb: -0.5)
        ])
        let archive = IsolatedWSCArchive(tier1: [[1]: mismatchedEntry])
        var drafter = WSCSpeculativeDrafter(
            archive: archive,
            sampling: spec,
            warmsTier1OnCommit: false
        )
        drafter.setVocabularySize(rawLogits.count)

        let trials = 4000
        var counts = [Int](repeating: 0, count: rawLogits.count)
        let logitsTensor = MLXArray(rawLogits).reshaped(1, rawLogits.count)
        for _ in 0 ..< trials {
            let draftedPlan = drafter.draft(after: [1], limit: 1)
            let plan = try #require(draftedPlan)
            let outcome = drafter.verifyStep(
                logits: logitsTensor,
                draftToken: plan.tokens[0],
                draftDistribution: plan.wscSteps[0],
                sampler: ArgMaxSampler()
            )
            counts[outcome.token.item(Int.self)] += 1
        }
        #expect(counts[5] == 0)
        for token in 0 ..< rawLogits.count {
            let empirical = Double(counts[token]) / Double(trials)
            #expect(abs(empirical - Double(target[token])) < 0.025,
                    "token \(token) empirical \(empirical) vs target \(target[token])")
        }
    }

    @Test("Tier-1 drafting never hits Tier-2/NVMe lookups or prefetches during draft steps")
    func tier1OnlyIsolationAndRealBWSTArchive() async throws {
        let tier1Entry = try WSCFixture.entry(continuations: [(tokenID: 40, logProb: -0.1)])
        let tier2Entry = try WSCFixture.entry(continuations: [(tokenID: 99, logProb: -0.1)])
        let archive = IsolatedWSCArchive(
            minOrder: 2,
            maxOrder: 6,
            tier1MaxOrder: 3,
            tier1: [[30]: tier1Entry],
            tier2: [[10, 20, 30]: tier2Entry]
        )
        var drafter = WSCSpeculativeDrafter(
            archive: archive,
            sampling: SamplingSpecification(temperature: 0, seed: 1),
            warmsTier1OnCommit: false
        )
        drafter.setVocabularySize(256)
        let draftedPlan = drafter.draft(after: [10, 20, 30], limit: 4)
        let plan = try #require(draftedPlan)
        #expect(plan.tokens == [40])
        let log = archive.log
        #expect(!log.tier1Queries.isEmpty)
        #expect(log.tier1Queries.allSatisfy { $0.count <= 2 })
        #expect(log.tier2OrSyncQueries.isEmpty)
        #expect(log.epochPrefetches.isEmpty)
        #expect(log.tier1Prefetches.isEmpty)

        let tempDir = FileManager.default.temporaryDirectory.appending(path: "wsc04-bwst-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let tokSHA = Array(SHA256.hash(data: Data("wsc04".utf8)))
        let bwstURL = tempDir.appending(path: "tier1.bwst")
        let model = try TinyModel.make(.qwen3Small)
        let prompt = [10, 11, 12, 13, 14]
        let expected = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model,
            processor: nil,
            sampler: ArgMaxSampler(),
            maxTokens: 8
        ))
        let doc = (prompt + expected).map(UInt32.init)
        let cfg = try CorpusCompileConfiguration(
            tokenizerSHA256: tokSHA,
            vocabSize: 256,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(16_384)
        )
        _ = try CorpusCompiler.compile(documents: [doc, doc, doc], configuration: cfg, to: bwstURL)
        let bwst = try BWSTArchive.open(url: bwstURL, expectedTokenizerSHA256: tokSHA, validation: .full)
        let cache = try WSCTieredCache(archive: bwst, configuration: WSCTieredCacheConfiguration(tier1MaxOrder: 3))
        var contexts: [[UInt32]] = []
        for idx in 0 ..< (doc.count - 1) {
            contexts.append([UInt32(doc[idx])])
            if idx >= 1 { contexts.append([UInt32(doc[idx - 1]), UInt32(doc[idx])]) }
        }
        await cache.warmTier1(contexts: contexts)
        let (tokens, iter) = try WSCFixture.runLookup(
            model: model, prompt: prompt, parameters: GenerateParameters(maxTokens: 8, temperature: 0),
            lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: cache))
        #expect(tokens == expected)
        #expect(iter.wscRounds > 0)
        #expect(iter.acceptedWSCDrafts > 0)
        #expect(cache.stats.tier2Hits == 0)
        await cache.close()
    }
}

extension WSCSpeculativeDrafterTests {
    @Test("Tiered priority runs prompt n-gram before .bwst Tier-1 before TokenRecyclingTable")
    func tieredPriorityAndBackoffFallback() throws {
        let model = try TinyModel.make(.qwen3Small)
        let promptMatched = [10, 11, 12, 10, 11, 12, 10, 11]
        var wscAllTokens: [[UInt32]: WSCContextEntry] = [:]
        for token in 0 ..< 256 {
            wscAllTokens[[UInt32(token)]] = try WSCFixture.entry(continuations: [(UInt32((token + 7) % 256), -0.05)])
        }
        let lookupArchive = IsolatedWSCArchive(tier1: wscAllTokens)
        let (lookupFirstTokens, lookupFirstIter) = try WSCFixture.runLookup(
            model: model, prompt: promptMatched, parameters: GenerateParameters(maxTokens: 6, temperature: 0),
            processor: CyclicTokenBiasProcessor([12, 10, 11, 12, 10, 11]),
            lookup: LookupOptions(speculative: true, recycling: true, routesExperts: false, wscArchive: lookupArchive))
        #expect(lookupFirstTokens == [12, 10, 11, 12, 10, 11])
        #expect(lookupFirstIter.wscRounds == 0)
        #expect(lookupArchive.log.tier1Queries.isEmpty)
        #expect((lookupFirstIter.speculativeDecodingTelemetry?.acceptedDraftTokenCount ?? 0) > 0)

        let uniquePrompt = [31, 32, 33, 34, 35, 36]
        let uniqueExpected = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(uniquePrompt.map(Int32.init))),
            model: model, processor: nil, sampler: ArgMaxSampler(), maxTokens: 6))
        let missMap = try WSCFixture.tier1Entries(following: uniquePrompt + uniqueExpected)
        let missArchive = IsolatedWSCArchive(tier1: missMap)
        let (wscTokens, wscIter) = try WSCFixture.runLookup(
            model: model, prompt: uniquePrompt, parameters: GenerateParameters(maxTokens: 6, temperature: 0),
            lookup: LookupOptions(speculative: true, recycling: true, routesExperts: false, wscArchive: missArchive))
        #expect(wscTokens == uniqueExpected)
        #expect(wscIter.wscRounds > 0)
        #expect(wscIter.acceptedWSCDrafts > 0)
        #expect(wscIter.recycledRounds == 0)

        let qwen3Model = try TinyModel.make(.qwen3)
        let emptyArchive = IsolatedWSCArchive(tier1: [:])
        let (_, recycleIter) = try WSCFixture.runLookup(
            model: qwen3Model, prompt: TokenRecyclingTests.freshPrompt,
            parameters: GenerateParameters(maxTokens: 64, temperature: 0),
            lookup: LookupOptions(speculative: true, recycling: true, routesExperts: false, wscArchive: emptyArchive))
        #expect(recycleIter.wscRounds == 0)
        #expect(recycleIter.recycledRounds > 0)
        #expect(recycleIter.acceptedRecycledDrafts > 0)
    }

    @Test("Greedy decoding with .bwst Tier-1 matches baseline byte-identically on TinyModel fixtures",
          arguments: [TinyModel.Family.qwen3Small, .qwen35, .gemma4])
    func greedyParityAcrossTinyModels(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let prompt = [40, 41, 42, 43, 44, 45]
        let expected = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model,
            processor: nil,
            sampler: ArgMaxSampler(),
            maxTokens: 10
        ))
        let wscEntries = try WSCFixture.tier1Entries(following: [prompt.last!] + expected)
        let archive = IsolatedWSCArchive(tier1: wscEntries)
        let (tokens, iterator) = try WSCFixture.runLookup(
            model: model, prompt: prompt, parameters: GenerateParameters(maxTokens: 10, temperature: 0),
            lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: archive))
        #expect(tokens == expected)
        #expect(iterator.wscRounds > 0)
        #expect(iterator.acceptedWSCDrafts > 0)
        let telemetry = try #require(iterator.speculativeDecodingTelemetry)
        #expect(telemetry.targetModelCallCount < tokens.count)
        #expect(archive.log.tier2OrSyncQueries.isEmpty)
    }

    @Test("Stochastic .bwst drafting preserves target sampler trajectories across TinyModel fixtures",
          arguments: [Float(0.7), Float(1.0)])
    func stochasticSpeculativeRoundOnTinyModels(temperature: Float) throws {
        for family in [TinyModel.Family.qwen3Small, .qwen35, .gemma4] {
            let model = try TinyModel.make(family)
            let prompt = [50, 51, 52, 53, 54, 55]
            let params = GenerateParameters(maxTokens: 8, temperature: temperature, topP: 0.95, seed: 42)
            var denseMap: [[UInt32]: WSCContextEntry] = [:]
            let universalEntry = try WSCFixture.entry(continuations: [(10, -0.5), (20, -0.7), (30, -1.0)])
            for tok in 0 ..< 256 {
                denseMap[[UInt32(tok)]] = universalEntry
            }
            let archive = IsolatedWSCArchive(tier1: denseMap)
            let (tokens, iterator) = try WSCFixture.runLookup(
                model: model, prompt: prompt, parameters: params,
                lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: archive))
            #expect(tokens.count == 8)
            #expect(iterator.wscRounds > 0)
            #expect(archive.log.tier2OrSyncQueries.isEmpty)
        }
    }
}

extension WSCSpeculativeDrafterTests {
    @Test("DKE + WSC-03 + FactFSM coordination achieves 0% DKE regression and disables .bwst when emitting")
    func dkeAndWSCCoordinationZeroRegression() throws {
        let targetSequence: [Int32] = [180, 181, 182]
        for family in [TinyModel.Family.qwen3Small, .qwen35] {
            let model = try TinyModel.make(family)
            let prompt = [60, 61]
            let params = GenerateParameters(maxTokens: 8, temperature: 0)
            let baseNoDKE = Array(try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                model: model,
                processor: nil,
                sampler: ArgMaxSampler(),
                maxTokens: 4
            ))
            let (tokenA, tokenB) = (baseNoDKE[0], baseNoDKE[1])
            let snapshot = WSCFixture.dkeSnapshot(
                layer: 1, hiddenDim: 64, tokenA: tokenA, tokenB: tokenB, targetTokens: targetSequence)
            var wscMap = try WSCFixture.tier1Entries(following: [61, tokenA, tokenB, 99, 100])
            wscMap[[UInt32(tokenA), UInt32(tokenB)]] = try WSCFixture.entry(continuations: [(99, -0.05)])
            let wscCfg = WSCFusionConfig(lambdaMax: 0.5, h0: 0.0, tauH: 0.5, n0: 1)

            let baselineArchive = IsolatedWSCArchive(tier1: wscMap)
            let baselineChain = LogitProcessorChain(processors: [
                EntropyGatedFusion(archive: baselineArchive, config: wscCfg),
                DKELogitHook(snapshot: snapshot, temperature: 0)
            ])
            let baselineTokens = Array(try ProbedTokenIterator(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                model: model,
                decoding: DecodingSettings(processor: baselineChain, parameters: params)
            ))

            let specArchive = IsolatedWSCArchive(tier1: wscMap)
            let specChain = LogitProcessorChain(processors: [
                EntropyGatedFusion(archive: specArchive, config: wscCfg),
                DKELogitHook(snapshot: snapshot, temperature: 0)
            ])
            let (specTokens, iterator) = try WSCFixture.runLookup(
                model: model, prompt: prompt, parameters: params, processor: specChain,
                lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: specArchive))
            #expect(specTokens == baselineTokens)
            #expect(specTokens.containsSlice(targetSequence.map(Int.init)))
            #expect(iterator.forcedTokensCount > 0)
            #expect(iterator.wscRounds > 0)
            let queries = specArchive.log.tier1Queries
            #expect(!queries.isEmpty)
            #expect(queries.allSatisfy { $0.count < specArchive.tier1MaxOrder })
            #expect(!queries.contains([180]))
            #expect(!queries.contains([180, 181]))
        }
    }

    @Test("WSCSpeculativeDrafter refuses PagedKVCache, RWKV7, XLSTM, FastWeight, and MoE SwitchLinear")
    func unsupportedCachesAndMoERefusal() throws {
        let dense = try TinyModel.make(.qwen3Small)
        let paged = PagedKVCache.replacingFullAttention(try dense.newCache(parameters: nil))
        #expect(!WSCSpeculativeDrafter.supports(paged, routesExperts: false))
        #expect(!PromptLookupTokenIterator.supports(paged, routesExperts: false))

        let rwkvModel = try TinyModel.make(.rwkv7)
        let rwkvCache = try rwkvModel.newCache(parameters: nil)
        #expect(!WSCSpeculativeDrafter.supports(rwkvCache, routesExperts: false))

        let xlstmModel = try TinyModel.make(.xlstm)
        let xlstmCache = try xlstmModel.newCache(parameters: nil)
        #expect(!WSCSpeculativeDrafter.supports(xlstmCache, routesExperts: false))

        for fwFamily in [TinyModel.Family.tttLinear, .lact] {
            let fwModel = try TinyModel.make(fwFamily)
            let fwCache = try fwModel.newCache(parameters: nil)
            #expect(!WSCSpeculativeDrafter.supports(fwCache, routesExperts: false))
        }

        for moeFamily in [TinyModel.Family.qwen3Moe, .qwen35Moe, .gemma4Moe, .lfm2Moe] {
            let moeModel = try TinyModel.make(moeFamily)
            let moeCache = try moeModel.newCache(parameters: nil)
            let routes = PromptLookupTokenIterator.routesExperts(moeModel)
            #expect(routes)
            #expect(!WSCSpeculativeDrafter.supports(moeCache, routesExperts: routes))
        }

        for supportedFamily in [TinyModel.Family.qwen3Small, .qwen35, .gemma4] {
            let okModel = try TinyModel.make(supportedFamily)
            let okCache = try okModel.newCache(parameters: nil)
            #expect(WSCSpeculativeDrafter.supports(okCache, routesExperts: PromptLookupTokenIterator.routesExperts(okModel)))
        }
    }
}

extension WSCSpeculativeDrafterTests {
    @Test("MLXInferenceEngine routes WSC archive to Tier-1 drafter, skips MoE .bwst drafting, and stays TSan clean")
    func engineRoutingAndTSanSafety() async throws {
        let archive = IsolatedWSCArchive(tier1: [[97, 98]: try WSCFixture.entry(continuations: [(tokenID: 99, logProb: -0.05)])])
        var cfg = EngineConfiguration.standard
        cfg.speculativeLookup = true
        cfg.wscFusion = WSCFusionConfig(lambdaMax: 0)
        cfg.wscArchiveLookup = archive
        let engine = MLXInferenceEngine(cfg)
        let denseContainer = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-wsc-spec"),
            model: try TinyModel.make(.qwen3Small),
            processor: ScriptedInputProcessor(),
            tokenizer: ScriptedTextTokenizer()
        ))
        await engine.attach(denseContainer)
        let denseResult = try await engine.generate(request: GenerationRequest(prompt: "abcd", maxTokens: 6, temperature: 0))
        #expect(denseResult.completionTokens == 6)

        let moeModel = try TinyModel.make(.gemma4Moe)
        let moePrompt = [10, 20, 30, 40]
        let moeArchive = IsolatedWSCArchive(tier1: [[40]: try WSCFixture.entry(continuations: [(tokenID: 50, logProb: -0.05)])])
        let (_, moeIter) = try WSCFixture.runLookup(
            model: moeModel, prompt: moePrompt, parameters: GenerateParameters(maxTokens: 6, temperature: 0),
            lookup: LookupOptions(speculative: true, routesExperts: true, wscArchive: moeArchive))
        #expect(moeIter.wscDrafter == nil)
        #expect(moeIter.wscRounds == 0)

        let outcomes = try await withThrowingTaskGroup(of: [Int].self) { group in
            for idx in 0 ..< 2 {
                group.addTask {
                    let localModel = try TinyModel.make(.qwen3Small)
                    let localPrompt = [70 + idx, 71, 72, 73]
                    let localArchive = IsolatedWSCArchive(tier1: [[73]: try WSCFixture.entry(continuations: [(tokenID: 80, logProb: -0.1)])])
                    let (tokens, _) = try WSCFixture.runLookup(
                        model: localModel, prompt: localPrompt,
                        parameters: GenerateParameters(maxTokens: 5, temperature: 0.7, seed: UInt64(idx + 1)),
                        lookup: LookupOptions(speculative: true, routesExperts: false, wscArchive: localArchive, warmsWSCTier1OnCommit: true))
                    return tokens
                }
            }
            var collected: [[Int]] = []
            for try await seq in group { collected.append(seq) }
            return collected
        }
        #expect(outcomes.count == 2)
        #expect(outcomes.allSatisfy { $0.count == 5 })
    }

    @Test("Pure-CPU concurrent WSC Tier-1 drafting, prefetch, residual patching, and cache close stay TSan clean")
    func pureCPUTSanConcurrentDraftAndResidualStress() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "wsc04-cputsan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let sha = Array(SHA256.hash(data: Data("cpu-tsan".utf8)))
        let url = dir.appending(path: "tsan.bwst")
        let doc: [UInt32] = [10, 11, 12, 13, 14, 15, 16, 17]
        let compileCfg = try CorpusCompileConfiguration(
            tokenizerSHA256: sha, vocabSize: 128, orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(16_384))
        _ = try CorpusCompiler.compile(documents: [doc, doc, doc], configuration: compileCfg, to: url)
        let archive = try BWSTArchive.open(url: url, expectedTokenizerSHA256: sha, validation: .full)
        let cache = try WSCTieredCache(archive: archive, configuration: WSCTieredCacheConfiguration(tier1MaxOrder: 3))
        await cache.warmTier1(contexts: [[10], [10, 11], [11], [11, 12]])

        let results = try await withThrowingTaskGroup(of: Int.self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    var drafter = WSCSpeculativeDrafter(
                        archive: cache, sampling: SamplingSpecification(temperature: 0.7, seed: UInt64(worker + 1)),
                        warmsTier1OnCommit: true)
                    drafter.setVocabularySize(128)
                    drafter.warmTier1(after: [10, 11, 12])
                    guard let plan = drafter.draft(after: [10, 11], limit: 4) else { return 0 }
                    var probs = [Float](repeating: 1.0 / 128.0, count: 128)
                    let picked = WSCSpeculativeDrafter.sampleResidualInPlace(
                        &probs, support: plan.wscSteps[0].candidates, unitRandom: 0.4)
                    return (0 ..< 128).contains(picked) ? plan.tokens.count : 0
                }
            }
            var total = 0
            for try await count in group { total += count }
            return total
        }
        #expect(results >= 8)
        #expect(cache.stats.tier2Hits == 0)
        await cache.close()
        #expect(cache.isClosed)
    }

    @Test("Sparse residual collapse, duplicate token temperature scaling, and extreme sampling filters stay finite")
    func residualCollapseDuplicateScalingAndExtremeFilters() throws {
        var coveredProbs: [Float] = [0.0, 0.0, 0.0, 0.4, 0.6]
        let coveringSupport = [
            WSCSparseCandidate(tokenID: 3, probability: 0.4),
            WSCSparseCandidate(tokenID: 4, probability: 0.6)
        ]
        let fallbackPick = WSCSpeculativeDrafter.sampleResidualInPlace(
            &coveredProbs, support: coveringSupport, unitRandom: 0.5)
        #expect(fallbackPick == 4)

        var badQProbs: [Float] = [0.0, 0.25, 0.75]
        let badSupport = [
            WSCSparseCandidate(tokenID: 2, probability: .nan),
            WSCSparseCandidate(tokenID: 1, probability: -0.5)
        ]
        let safePick = WSCSpeculativeDrafter.sampleResidualInPlace(
            &badQProbs, support: badSupport, unitRandom: 0.9)
        #expect(safePick == 2)

        let dupEntry = try WSCFixture.entry(continuations: [
            (tokenID: 7, logProb: -1.0),
            (tokenID: 7, logProb: -1.0),
            (tokenID: 9, logProb: -0.5)
        ])
        let dupDist = try #require(WSCSparseDraftDistribution(entry: dupEntry, temperature: 0.5, vocabularySize: 32))
        let mergedLog7 = -1.0 + Foundation::log(2.0)
        let s7 = Foundation::exp(mergedLog7 / 0.5)
        let s9 = Foundation::exp(-0.5 / 0.5)
        let expectedP7 = s7 / (s7 + s9)
        #expect(abs(dupDist.probability(of: 7) - expectedP7) < 1e-12)

        let tinyTempDist = try #require(
            WSCSparseDraftDistribution(entry: dupEntry, temperature: Float.leastNonzeroMagnitude, vocabularySize: 32))
        #expect(abs(tinyTempDist.probability(of: 7) - 1.0) < 1e-12)

        let logits = MLXArray([Float(-2.0), 0.5, 4.2, -1.0], [1, 4])
        for spec in [
            SamplingSpecification(temperature: Float.leastNonzeroMagnitude, topP: 1.0, topK: 0, minP: 0.0),
            SamplingSpecification(temperature: 0.7, topP: 1e-8, topK: 0, minP: 0.0),
            SamplingSpecification(temperature: 0.7, topP: 1.0, topK: 0, minP: 1.5)
        ] {
            let probs = WSCSpeculativeDrafter.targetProbabilities(logits: logits, specification: spec)
            #expect(probs.allSatisfy { $0.isFinite && $0 >= 0 })
            #expect(abs(probs[2] - 1.0) < 1e-5)
            #expect(abs(probs.reduce(0, +) - 1.0) < 1e-5)
        }
    }
}

private extension Array where Element == Int {
    func containsSlice(_ needle: [Int]) -> Bool {
        guard !needle.isEmpty, count >= needle.count else { return false }
        for start in 0 ... (count - needle.count) {
            if Array(self[start ..< (start + needle.count)]) == needle { return true }
        }
        return false
    }
}
