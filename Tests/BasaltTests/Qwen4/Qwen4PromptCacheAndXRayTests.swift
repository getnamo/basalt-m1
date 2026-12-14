import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class Qwen4PassiveProbe: ForwardProbe {
    var residualLayers: [Int] = []
    var headOutputLayers: [Int] = []
    var attentionLayers: [Int] = []
    var routerLogitLayers: [Int] = []
    var routerTopKLayers: [Int] = []
    let captureAttention: Bool
    var headMasks: [Int: MLXArray] = [:]
    var expertMasks: [Int: MLXArray] = [:]

    init(captureAttention: Bool = false) {
        self.captureAttention = captureAttention
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        residualLayers.append(layer)
        return hidden
    }

    func wantsAttention(layer: Int) -> Bool { captureAttention }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        attentionLayers.append(layer)
    }

    func headMask(layer: Int) -> MLXArray? { headMasks[layer] }

    func headOutputs(layer: Int, _ perHead: MLXArray) {
        headOutputLayers.append(layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {
        routerLogitLayers.append(layer)
    }

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        routerTopKLayers.append(layer)
    }

    func expertMask(layer: Int) -> MLXArray? { expertMasks[layer] }
}

private enum Qwen4TestFixtures {
    static let moeVLConfig = """
        {"model_type": "qwen4_moe", "language_model_only": false,
         "text_config": \(TinyModel.Family.qwen4MoeConfig),
         "vision_config": {"depth": 1, "hidden_size": 16, "intermediate_size": 32,
          "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
          "temporal_patch_size": 2, "num_position_embeddings": 16}}
        """

    static let denseVLConfig = """
        {"model_type": "qwen4",
         "text_config": \(TinyModel.Family.qwen4.config),
         "vision_config": {"depth": 1, "hidden_size": 16, "intermediate_size": 32,
          "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
          "temporal_patch_size": 2, "num_position_embeddings": 16}}
        """

    static func makeMoeVL() throws -> Qwen4MoeVLModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: 12841)) {
            try Qwen4MoeVLModel(configurationData: Data(moeVLConfig.utf8))
        }
        eval(model)
        return model
    }

    static func makeDenseVL() throws -> Qwen4VLModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: 12842)) {
            try Qwen4VLModel(configurationData: Data(denseVLConfig.utf8))
        }
        eval(model)
        return model
    }

    static func engine(for model: any LanguageModel, id: String, promptCacheBytes: Int? = 1 << 26) async -> MLXInferenceEngine {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: id),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer())))
        return engine
    }
}

@Suite("Qwen4 PromptCache reuse and byte accounting on Qwen4GDNCache and Qwen4QSACache (#1284)", .serialized)
struct Qwen4PromptCacheTests {

    @Test("Qwen4MoE caches are recognized as hybrid and recurrent with Qwen4GDNCache and Qwen4QSACache")
    func qwen4CacheLayoutIsHybridAndRecurrent() async throws {
        let model = try TinyModel.make(.qwen4Moe)
        let layers = try model.newCache(parameters: nil)
        let cache = PromptCache(layers)
        #expect(layers.filter { $0 is Qwen4GDNCache }.count == 3)
        #expect(layers.filter { $0 is Qwen4QSACache }.count == 1)
        #expect(cache.isHybrid)
        #expect(!cache.isSharable)

        let engine = try await TinyModel.engine(.qwen4Moe, promptCacheBytes: 1 << 26)
        let container = try #require(await engine.container)
        let epoch = await engine.modelEpoch
        let hybrid = await engine.cacheIsHybrid(container, epoch: epoch)
        let recurrent = await engine.modelHasRecurrentState
        #expect(hybrid)
        #expect(recurrent == true)
    }

    @Test("Restoring a Qwen4MoE snapshot past QSA sparse budget and Engram PLE matches uncached full prefill logits")
    func qwen4SnapshotRestoresExactLogitsAndRejectsUnrestoredControl() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let first = TinyModel.tokens(Conversation.firstTurn)
        let second = TinyModel.tokens(Conversation.afterToolCall)
        let boundary = first.count - 1
        #expect(boundary > 20)

        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(first.map(Int32.init)),
            into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(boundary: boundary),
            model: model,
            prefill: PrefillParameters(stepSize: 16)
        )
        let kept = try #require(head.kept)
        #expect(kept.tokenCount == boundary)
        #expect(kept.isSnapshot(of: boundary))

        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.checkedStore("qwen4", tokens: Array(first.prefix(boundary)), cache: kept)
        #expect(tree.byteCount > 0)
        #expect(tree.leaves().count == 1)
        #expect(tree.checkInvariants(leases: 0) == [])

        let scratch = PromptCache(try model.newCache(parameters: nil))
        _ = try HybridPrefixSnapshot.prefillHead(
            MLXArray(second.map(Int32.init)),
            into: scratch,
            plan: CachedPrompt(boundary: boundary),
            model: model,
            prefill: PrefillParameters(stepSize: 16)
        )
        let tailTokens = TinyHybrid.row(Array(second[boundary...]))
        let expectedSameCut = model(tailTokens, cache: scratch.layers)
        let full = model(TinyHybrid.row(second), cache: try model.newCache(parameters: nil))
        let expectedFull = full[0..., boundary..., 0...]

        let lease = try tree.required("qwen4", for: second)
        #expect(lease.reusedTokens == boundary)
        #expect(lease.cache.layers.allSatisfy { $0.offset == boundary })
        let tail = model(tailTokens, cache: lease.cache.layers)
        eval(tail, expectedSameCut, expectedFull)
        _ = consume lease
        #expect(tail.shape == expectedSameCut.shape)
        let sameCutDiff = MLX.abs(tail.asType(.float32) - expectedSameCut.asType(.float32)).max().item(Float.self)
        #expect(sameCutDiff == 0)
        #expect(arrayEqual(argMax(tail, axis: -1), argMax(expectedFull, axis: -1)).item(Bool.self))

        let again = try tree.required("qwen4", for: second)
        let unrestored = again.cache.layers.map { $0 is Qwen4GDNCache ? Qwen4GDNCache() : $0 }
        let control = model(tailTokens, cache: unrestored)
        eval(control)
        _ = consume again
        #expect(!allClose(control, expectedSameCut, rtol: 1e-4, atol: 1e-3).item(Bool.self))
        #expect(tree.checkInvariants(leases: 0) == [])
    }

    @Test("On MLXInferenceEngine, short multi-turn Qwen4MoE generations populate kv_inspect and achieve Turn-2 hit with exact greedy parity")
    func engineMultiTurnCacheHitAndGreedyParity() async throws {
        let cached = try await TinyModel.engine(.qwen4Moe, promptCacheBytes: 1 << 26)
        let fresh = try await TinyModel.engine(.qwen4Moe)
        let first = TinyModel.tokens(Conversation.firstTurn)
        #expect(first.count < 128)

        let turn1 = try await cached.generate(request: greedy(Conversation.firstTurn, key: "chat"))
        #expect(turn1.cachedPromptTokens == 0)

        let reportAfterTurn1 = await cached.promptCacheReport(namespace: nil)
        #expect(reportAfterTurn1.bytes > 0)
        #expect(reportAfterTurn1.namespaces.count == 1)
        #expect(reportAfterTurn1.namespaces[0].nodes >= 1)
        #expect(reportAfterTurn1.namespaces[0].snapshots >= 1)
        #expect(reportAfterTurn1.namespaces[0].tokens == first.count - 1)

        let turn2 = try await cached.generate(request: greedy(Conversation.afterToolCall, key: "chat"))
        let plain2 = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(turn2.cachedPromptTokens == first.count - 1)
        #expect(turn2.generatedText == plain2.generatedText)

        let turn3 = try await cached.generate(request: greedy(Conversation.afterToolCall, key: "chat"))
        #expect(turn3.cachedPromptTokens == TinyModel.tokens(Conversation.afterToolCall).count - 1)
        #expect(turn3.generatedText == plain2.generatedText)
        #expect(await cached.checkInvariants(idle: true) == [])
    }

    @Test("Qwen4MoeVLModel reuses PromptCache across turns with exact greedy parity and non-zero kv_inspect bytes")
    func moeVLMultiTurnPromptCacheParity() async throws {
        let cached = await Qwen4TestFixtures.engine(for: try Qwen4TestFixtures.makeMoeVL(), id: "tiny-qwen4-moe-vl")
        let fresh = await Qwen4TestFixtures.engine(for: try Qwen4TestFixtures.makeMoeVL(), id: "tiny-qwen4-moe-vl-fresh", promptCacheBytes: nil)
        let first = TinyModel.tokens(Conversation.firstTurn)

        let turn1 = try await cached.generate(request: greedy(Conversation.firstTurn, key: "vl"))
        #expect(turn1.cachedPromptTokens == 0)
        let report = await cached.promptCacheReport(namespace: nil)
        #expect(report.bytes > 0)
        #expect(report.namespaces.count == 1)

        let turn2 = try await cached.generate(request: greedy(Conversation.afterToolCall, key: "vl"))
        let plain2 = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(turn2.cachedPromptTokens == first.count - 1)
        #expect(turn2.generatedText == plain2.generatedText)
        #expect(await cached.checkInvariants(idle: true) == [])
    }
}

@Suite("Qwen4 X-ray trace_run and ForwardProbe reporting (#1284)", .serialized)
struct Qwen4XRayForwardProbeTests {
    static let prompt = "the cat sat on the mat by the door"

    @Test("trace_run reports every layer, logit lens matching final top-k, MoE router choices, and QSA attention on Qwen4MoE")
    func traceRunReportsAllQwen4MoeSignals() async throws {
        let engine = try await TinyModel.engine(.qwen4Moe)
        let report = try await engine.trace(TraceRequest(prompt: Self.prompt))
        let tokens = ByteTokenizer().encode(text: Self.prompt, addSpecialTokens: true)
        #expect(tokens.count > 10)
        #expect(report.tokens.count == tokens.count)
        #expect(report.position == tokens.count - 1)
        #expect(report.layers.map(\.index) == [0, 1, 2, 3])
        #expect(report.final.count == 10)
        #expect(report.layers.allSatisfy { $0.hiddenNorm.isFinite && $0.hiddenNorm > 0 })

        let lenses = report.layers.compactMap(\.lens)
        #expect(lenses.count == 4)
        for row in [report.final] + lenses {
            #expect(row.map(\.probability).reduce(0, +) <= 1 + 1e-4)
        }
        let lastLens = try #require(report.layers.last?.lens)
        #expect(lastLens.map(\.id) == report.final.map(\.id))
        #expect(zip(lastLens, report.final).allSatisfy { abs($0.probability - $1.probability) < 1e-4 })

        let moeLayerIndices = Set(report.layers.filter { $0.experts != nil }.map(\.index))
        #expect(moeLayerIndices == Set([0, 1, 2, 3]))
        for layer in report.layers {
            let experts = try #require(layer.experts)
            #expect(!experts.isEmpty)
            #expect(experts.allSatisfy { (0 ..< 8).contains($0.expert) && $0.weight >= 0 && $0.weight.isFinite })
        }

        let qsaAttention = try #require(report.layers[3].attention)
        #expect(qsaAttention.count == 4)
        #expect(qsaAttention.allSatisfy { $0.entropy.isFinite && $0.top.allSatisfy { (0 ..< tokens.count).contains($0.position) } })
    }

    @Test("trace_run works on dense Qwen4, latent MoE Qwen4ExpLatent, Qwen4MoeVLModel, and Qwen4VLModel")
    func traceRunWorksAcrossQwen4Variants() async throws {
        for (family, expectedMoE) in [(.qwen4, Set<Int>()), (.qwen4ExpLatent, Set([0, 1, 2, 3]))] as [(TinyModel.Family, Set<Int>)] {
            let engine = try await TinyModel.engine(family)
            let report = try await engine.trace(TraceRequest(prompt: "hi there", topK: 4))
            #expect(report.layers.map(\.index) == [0, 1, 2, 3])
            #expect(report.layers.compactMap(\.lens).count == 4)
            #expect(Set(report.layers.filter { $0.experts != nil }.map(\.index)) == expectedMoE)
            let lastLens = try #require(report.layers.last?.lens)
            #expect(lastLens.map(\.id) == report.final.map(\.id))
        }

        let moeVLEngine = await Qwen4TestFixtures.engine(for: try Qwen4TestFixtures.makeMoeVL(), id: "tiny-qwen4-moe-vl-trace")
        let moeVLReport = try await moeVLEngine.trace(TraceRequest(prompt: Self.prompt, topK: 4))
        #expect(moeVLReport.layers.map(\.index) == [0, 1, 2, 3])
        #expect(moeVLReport.layers.compactMap(\.lens).count == 4)
        #expect(Set(moeVLReport.layers.filter { $0.experts != nil }.map(\.index)) == Set([0, 1, 2, 3]))

        let denseVLEngine = await Qwen4TestFixtures.engine(for: try Qwen4TestFixtures.makeDenseVL(), id: "tiny-qwen4-vl-trace")
        let denseVLReport = try await denseVLEngine.trace(TraceRequest(prompt: "hi there", topK: 4))
        #expect(denseVLReport.layers.map(\.index) == [0, 1, 2, 3])
        #expect(denseVLReport.layers.compactMap(\.lens).count == 4)
    }

    @Test("TokenTrace and ForwardProbe interventions capture GDN headOutputs, QSA attention, MoE routerTopK, and masks with unprobed parity")
    func tokenTraceAndProbeInterventionsOnQwen4Moe() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let tokens = MLXArray([Int32](1 ... 12)).reshaped(1, 12)
        let baseline = model(tokens, cache: try model.newCache(parameters: nil))

        let passive = Qwen4PassiveProbe(captureAttention: true)
        let probed = withBasaltForwardProbe(passive) {
            model(tokens, cache: try? model.newCache(parameters: nil))
        }
        eval(baseline, probed)
        #expect(passive.residualLayers == [0, 1, 2, 3])
        #expect(passive.headOutputLayers == [0, 1, 2, 3])
        #expect(passive.attentionLayers == [3])
        #expect(passive.routerLogitLayers == [0, 1, 2, 3])
        #expect(passive.routerTopKLayers == [0, 1, 2, 3])
        #expect(allClose(baseline, probed, rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let masked = Qwen4PassiveProbe(captureAttention: false)
        masked.headMasks[0] = MLXArray([Float](repeating: 0, count: 4))
        masked.headMasks[3] = MLXArray([Float](repeating: 0, count: 4))
        masked.expertMasks[1] = MLXArray([Float(1), 1, 0, 0, 0, 0, 0, 0])
        let edited = withBasaltForwardProbe(masked) {
            model(tokens, cache: try? model.newCache(parameters: nil))
        }
        eval(edited)
        #expect(!allClose(baseline, edited, rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen4-token-trace"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )
        let anatomy = AnatomyScan(model: model, caches: try model.newCache(parameters: nil)).anatomy(config: [:])
        var request = TokenTraceRequest(prompt: Self.prompt, maxTokens: 2)
        request.heads = true
        request.attentionEntropy = true
        request.experts = true
        request.lensTopK = 3
        let run = try MLXInferenceEngine.tokenTrace(request, anatomy: anatomy, interventions: [], context: context)
        #expect(run.table.tokens == run.ids.count)
        #expect(run.table.layout.floats.contains { $0.field == .heads && $0.layer == 0 })
        #expect(run.table.layout.floats.contains { $0.field == .attentionEntropy && $0.layer == 3 })
        #expect(run.table.layout.ints.contains { $0.field == .experts && $0.layer == 0 })
        #expect(run.table.layout.ints.contains { $0.field == .lens && $0.layer == 3 })
    }
}
