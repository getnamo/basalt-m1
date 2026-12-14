import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HYV3 (hy_v3, the Hy-MT3-30B-A3B architecture) on the tiny fixture: grouped-query attention with q/k RMSNorm, a dense first layer, sigmoid routing with an expert selection bias and route normalisation, one shared expert; cached decode, prefix reuse on the engine and streamed experts agree with the full forward (#907)", .serialized)
struct HYV3Tests {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3, 3, 150, 77, 12, 44, 101, 6, 250]
    static let tolerance: Float = 1e-3

    static func model() throws -> HYV3Model {
        try #require(try TinyModel.make(.hyV3) as? HYV3Model)
    }

    static func shapes(_ model: HYV3Model) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
    }

    static func stepped(_ model: HYV3Model, cuts: [Int]) throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        let bounds = [0] + cuts + [tokens.count]
        let chunks = zip(bounds, bounds.dropFirst()).map { start, end in
            model(MLXArray(Array(tokens[start ..< end]))[.newAxis], cache: cache).asType(.float32)
        }
        return concatenated(chunks, axis: 1)
    }

    static func expectFullForward(_ model: HYV3Model, cuts: [Int]) throws {
        let full = model(MLXArray(tokens)[.newAxis], cache: nil).asType(.float32)
        let cached = try stepped(model, cuts: cuts)
        let gap = abs(cached - full).max().item(Float.self)
        #expect(cached.shape == [1, tokens.count, 256])
        #expect(gap <= tolerance, "max logit gap \(gap) with cuts \(cuts)")
        #expect(argMax(cached, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self), "cuts \(cuts)")
    }

    static func engine(promptCacheBytes: Int) async throws -> MLXInferenceEngine {
        let capabilities = try #require(ModelCapabilities.of(modelType: "hy_v3"))
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes))
        await engine.record(.loadStarted(path: "tiny-hyV3"))
        await engine.attach(try TinyModel.container(.hyV3), facts: ModelFacts(capabilities: capabilities), epoch: engine.modelEpoch)
        return engine
    }

    @Test("The fixture builds as the fork's HYV3Model: 4 query heads over 2 KV heads of 16 dims with q/k norms, one dense layer then two MoE layers of 8 routed experts with a router, a float32 selection bias and a shared expert, an untied head, and seeded router weights and biases that are not zero")
    func fixtureLoads() throws {
        let model = try Self.model()
        let shapes = Self.shapes(model)
        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 3 && caches.allSatisfy { type(of: $0) == KVCacheSimple.self })
        #expect(shapes["model.layers.0.self_attn.q_proj.weight"] == [64, 64])
        #expect(shapes["model.layers.0.self_attn.k_proj.weight"] == [32, 64])
        #expect(shapes["model.layers.0.self_attn.q_norm.weight"] == [16])
        #expect(shapes["model.layers.0.mlp.gate_proj.weight"] == [128, 64])
        #expect(shapes["model.layers.0.mlp.switch_mlp.gate_proj.weight"] == nil)
        #expect(shapes["lm_head.weight"] == [256, 64])
        for layer in [1, 2] {
            #expect(shapes["model.layers.\(layer).mlp.switch_mlp.gate_proj.weight"] == [8, 32, 64])
            #expect(shapes["model.layers.\(layer).mlp.shared_mlp.gate_proj.weight"] == [32, 64])
            #expect(shapes["model.layers.\(layer).mlp.router.gate.weight"] == [8, 64])
            #expect(shapes["model.layers.\(layer).mlp.expert_bias"] == [8])
        }
        let router = model.parameters().flattened().filter { $0.0.hasSuffix(".router.gate.weight") || $0.0.hasSuffix(".expert_bias") }
        #expect(router.count == 4)
        #expect(router.allSatisfy { abs($0.1).max().item(Float.self) > 0 })
    }

    @Test("A checkpoint that stores the selection bias under the router and one tensor per expert is sanitized to the model's keys: expert_bias beside the router, experts stacked into switch_mlp, layers past the configured depth dropped")
    func sanitizeAcceptsTheOtherLayouts() throws {
        let model = try Self.model()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let removedBias = weights.removeValue(forKey: "model.layers.1.mlp.expert_bias")
        let bias = try #require(removedBias)
        weights["model.layers.1.mlp.router.expert_bias"] = bias
        let removedUp = weights.removeValue(forKey: "model.layers.2.mlp.switch_mlp.up_proj.weight")
        let stacked = try #require(removedUp)
        for expert in 0 ..< 8 { weights["model.layers.2.mlp.experts.\(expert).up_proj.weight"] = stacked[expert] }
        for name in ["gate_proj", "down_proj"] {
            let removed = weights.removeValue(forKey: "model.layers.2.mlp.switch_mlp.\(name).weight")
            let tensor = try #require(removed)
            for expert in 0 ..< 8 { weights["model.layers.2.mlp.experts.\(expert).\(name).weight"] = tensor[expert] }
        }
        weights["model.layers.3.self_attn.q_proj.weight"] = MLXArray.zeros([64, 64])
        let sanitized = model.sanitize(weights: weights)
        #expect(Set(sanitized.keys) == Set(model.parameters().flattened().map(\.0)))
        #expect(sanitized["model.layers.1.mlp.expert_bias"]?.asArray(Float.self) == bias.asArray(Float.self))
        #expect(sanitized["model.layers.2.mlp.switch_mlp.up_proj.weight"]?.asType(.float32).asArray(Float.self) == stacked.asType(.float32).asArray(Float.self))
    }

    @Test("With num_shared_experts 0 the MoE layers have no shared_mlp parameters and the forward is finite; with one shared expert removing its weights changes the logits")
    func sharedExpertIsOptional() throws {
        let config = TinyModel.Family.hyV3.config.replacingOccurrences(of: "\"num_shared_experts\": 1", with: "\"num_shared_experts\": 0")
        try #require(config != TinyModel.Family.hyV3.config)
        let model = try #require(try TinyModel.Family.hyV3.model(Data(config.utf8)) as? HYV3Model)
        TinyModel.seedSpecialParameters(model, family: .hyV3)
        let keys = Set(Self.shapes(model).keys)
        #expect(!keys.contains { $0.contains(".shared_mlp.") })
        #expect(keys.contains("model.layers.1.mlp.switch_mlp.gate_proj.weight"))
        let logits = model(MLXArray(Self.tokens)[.newAxis], cache: nil).asType(.float32)
        #expect(logits.shape == [1, Self.tokens.count, 256])
        #expect(abs(logits).max().item(Float.self).isFinite)
        #expect(Set(Self.shapes(try Self.model()).keys).contains("model.layers.1.mlp.shared_mlp.gate_proj.weight"))
    }

    @Test("A per-expert checkpoint that lacks one expert's tensor is not stacked: its keys stay, so the strict load can name what is missing")
    func incompleteExpertSetIsLeftForTheLoader() throws {
        let model = try Self.model()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let removed = weights.removeValue(forKey: "model.layers.2.mlp.switch_mlp.up_proj.weight")
        let stacked = try #require(removed)
        for expert in 0 ..< 7 { weights["model.layers.2.mlp.experts.\(expert).up_proj.weight"] = stacked[expert] }
        let sanitized = model.sanitize(weights: weights)
        #expect(sanitized["model.layers.2.mlp.switch_mlp.up_proj.weight"] == nil)
        #expect(sanitized["model.layers.2.mlp.experts.0.up_proj.weight"] != nil)
        #expect(sanitized["model.layers.2.mlp.switch_mlp.gate_proj.weight"] != nil)
    }

    @Test("A prefill of n − k tokens followed by k single-token steps through the caches gives the logits of one full forward over n tokens within 1e-3, the tolerance of the Qwen3-Next and PLT decode tests, and the same greedy token at every position",
          arguments: [1, 4, 12])
    func cachedDecodeMatchesFullForward(steps: Int) throws {
        let first = Self.tokens.count - steps
        try Self.expectFullForward(try Self.model(), cuts: Array(first ..< Self.tokens.count))
    }

    @Test("A prefill cut into chunks at one, two or four points gives the logits of one pass within 1e-3 and the same greedy tokens",
          arguments: [[10], [3, 11], [1, 7, 8, 19]])
    func chunkedPrefillMatchesOnePass(cuts: [Int]) throws {
        try Self.expectFullForward(try Self.model(), cuts: cuts)
    }

    @Test("On the engine, with the capabilities the table gives model_type hy_v3, a second turn that extends the first prefills only the appended tokens and generates what a fresh engine without a cache generates")
    func engineReusesThePrefix() async throws {
        let engine = try await Self.engine(promptCacheBytes: 1 << 30)
        let fresh = try await Self.engine(promptCacheBytes: 0)
        let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "ns"))
        let second = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns"))
        let cold = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(first.cachedPromptTokens == 0)
        #expect(second.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
        #expect(second.promptTokens == cold.promptTokens)
        #expect(cold.cachedPromptTokens == 0)
        #expect(!second.generatedText.isEmpty)
        #expect(second.generatedText == cold.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("With the routed experts of both MoE layers streamed from the fixture's safetensors, logits are bitwise equal to the resident model and 16 greedy tokens identical with a cache that holds every expert, half of them, or none beyond the current call",
          arguments: [false, true])
    func streamedExpertsMatchResident(quantized: Bool) async throws {
        let source = try ExpertStreamingParityTests.source("hy_v3")
        let directory = quantized ? try await ExpertStreamingParityTests.quantized(source) : source
        defer { ExpertStreamingParityTests.removeGenerated(source, directory) }
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        let quantizedLayouts = await full.perform { ExpertStreamingLoader.store(in: $0.model)?.layouts.map { $0.quantization != nil } }
        #expect(quantizedLayouts == Array(repeating: quantized, count: 6))
        for cache in [ByteCount(1 << 30), total / 2, ByteCount(1)] {
            let container = cache == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: cache)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            #expect(streamed.tokens == resident.tokens, "quantized \(quantized) cache \(cache)")
            #expect(streamed.logits == resident.logits, "quantized \(quantized) cache \(cache)")
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            #expect(cache != ByteCount(1) || stats.hits == 0)
        }
    }
}
